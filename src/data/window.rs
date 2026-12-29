//! 运行时多周期窗口聚合器(引擎内).
//!
//! 把基础 bar 流按 (symbol, freq) 聚合成更高周期的窗口 bar。窗口 bar **不进 feed、
//! 不成为 Event**, 只写历史缓冲并交给策略阶段派发。
//!
//! 有会话解析器([`WindowAggregator::set_resolver`])时:
//! - 日内窗口(`Nmin`/`Nh`)按(交易日, 交易块)分组, 不跨块、标签不超过块结束。
//!   股票、基金、期权的内置时段表从块内连续竞价起点起算, 开盘集合竞价并入首个窗口
//!   (A 股 1h: 10:30、11:30、14:00、15:00); 其余时段表的标签 = 本地时钟 ceil 到周期
//!   (股指期货 1h: 10:00、11:00、11:30、14:00、15:00)。
//! - 日线窗口按交易日分组(夜盘 bar 归下一交易日), 标签 = 该交易日收盘,
//!   `interval_start` = 前一交易日收盘。
//! - 基础 bar 归属按区间内一点 `ts - 1` 判断。
//!
//! - 周、月窗口(`1w`/`1mon`)按交易日所在的自然周(周一起)、自然月分组, 标签 = 该周/月
//!   最后一个交易日的收盘, `interval_start` = 上一周/月最后一个交易日的收盘。夜盘 bar
//!   随所属交易日归组(周五夜盘归下一周)。
//!
//! 没有解析器(或解析出错, 如日历越界)时退回本地时钟: 日内按 ceil 标签, 日线按
//! 本地日期、标签取当日最后一根基础 bar 的时间戳; 周、月按本地日期所在的周/月分组,
//! 标签跟随最后一根基础 bar, 等下一周/月的第一根 bar 到达才闭合。
//!
//! 即时闭合: 基础周期已知(`base_interval_min`)或 bar 带 `interval_start` 时, bar 的
//! 区间终点到达窗口标签即闭合; 否则等下一根落入新窗口的 bar 到达才闭合。
use chrono::{Datelike, Duration, NaiveDate, NaiveDateTime, NaiveTime};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::calendar::clock::LocalClock;
use crate::calendar::resolver::{SessionResolver, TradingBlock};
use crate::model::{AssetType, Bar, BarExtra};

const NS_PER_SEC: i64 = 1_000_000_000;

/// "bar 落在时段表之外"告警全局最多逐条输出的品种数, 其余在 flush 时汇总。
const OUT_OF_BLOCK_WARN_LIMIT: usize = 20;

/// 预热日线账本每个品种最多保留的根数(超出时丢最早的)。
const SEED_LEDGER_LIMIT: usize = 10_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowFreq {
    Minutes(u32),
    Hours(u32),
    Day,
    Week,
    Month,
}

/// 日历周期的单位: 长度不固定, 按交易日所在的自然周/月分组。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CalendarUnit {
    Week,
    Month,
}

impl CalendarUnit {
    /// `day` 所在周期的首日(周一 / 当月 1 日), 作分组键。
    fn start_of(self, day: NaiveDate) -> NaiveDate {
        match self {
            Self::Week => day - Duration::days(i64::from(day.weekday().num_days_from_monday())),
            Self::Month => day.with_day(1).unwrap_or(day),
        }
    }

    fn slot(self) -> usize {
        match self {
            Self::Week => 0,
            Self::Month => 1,
        }
    }
}

impl WindowFreq {
    /// 解析 `"5min"` / `"1h"` / `"1d"` / `"1w"` / `"1mon"`(大小写不敏感)。
    pub fn parse(text: &str) -> Result<Self, String> {
        let s = text.trim().to_ascii_lowercase();
        let split = s.find(|c: char| !c.is_ascii_digit()).ok_or_else(|| {
            format!("freq={text:?} 缺少单位, 仅支持 '5min' / '1h' / '1d' / '1w' / '1mon' 形式")
        })?;
        let (num, unit) = s.split_at(split);
        let n: u32 = num.parse().map_err(|_| format!("freq={text:?} 数值无效"))?;
        if n == 0 {
            return Err(format!("freq={text:?} 数值必须为正"));
        }
        match unit {
            "min" => Ok(Self::Minutes(n)),
            "h" => Ok(Self::Hours(n)),
            "d" if n == 1 => Ok(Self::Day),
            "d" => Err(format!("freq={text:?}: 日周期仅支持 '1d'")),
            "w" if n == 1 => Ok(Self::Week),
            "w" => Err(format!("freq={text:?}: 周周期仅支持 '1w'")),
            "mon" if n == 1 => Ok(Self::Month),
            "mon" => Err(format!("freq={text:?}: 月周期仅支持 '1mon'")),
            _ => Err(format!(
                "freq={text:?} 单位无效: 仅支持整数分钟 'Nmin'、整数小时 'Nh'、日线 '1d'、\
                 周线 '1w' 与月线 '1mon'(月不能写成 m); 秒级请用 akquant.feed_adapter 的 \
                 resample()"
            )),
        }
    }

    pub fn total_minutes(self) -> u32 {
        match self {
            Self::Minutes(n) => n,
            Self::Hours(n) => n * 60,
            Self::Day => 1440,
            // 名义长度, 只用于同一步闭合的多根窗口排序与周期高低比较。
            Self::Week => 7 * 1440,
            Self::Month => 31 * 1440,
        }
    }

    fn calendar_unit(self) -> Option<CalendarUnit> {
        match self {
            Self::Week => Some(CalendarUnit::Week),
            Self::Month => Some(CalendarUnit::Month),
            _ => None,
        }
    }

    fn period_seconds(self) -> Option<i64> {
        match self {
            Self::Minutes(n) => Some(i64::from(n) * 60),
            Self::Hours(n) => Some(i64::from(n) * 3600),
            Self::Day | Self::Week | Self::Month => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct WindowSubscription {
    /// `None` = 覆盖全部标的。
    pub symbol: Option<String>,
    pub freq: WindowFreq,
    /// 规范化标签(小写), 写进 `Bar.freq` 与历史桶键。
    pub freq_label: String,
    /// 手写本地交易时段(按用户给定顺序); 给定则覆盖时段表。`end < start` 表示跨午夜。
    pub sessions: Vec<(NaiveTime, NaiveTime)>,
    /// "最后一段"在 `sessions` 中的下标: 不跨午夜的段中结束最晚者, 全部跨午夜时取
    /// 最后一项。日线窗口在这一段结束时即时闭合。
    last_session: Option<usize>,
}

impl WindowSubscription {
    pub fn parse(
        symbol: Option<String>,
        freq: &str,
        sessions: Option<Vec<(String, String)>>,
    ) -> Result<Self, String> {
        let parsed = WindowFreq::parse(freq)?;
        let mut parsed_sessions = Vec::new();
        for (start, end) in sessions.unwrap_or_default() {
            let s = NaiveTime::parse_from_str(start.trim(), "%H:%M")
                .map_err(|_| format!("session_windows 起点 {start:?} 不是 HH:MM"))?;
            let e = NaiveTime::parse_from_str(end.trim(), "%H:%M")
                .map_err(|_| format!("session_windows 终点 {end:?} 不是 HH:MM"))?;
            if e == s {
                return Err(format!(
                    "session_windows ({start}, {end}) 起点与终点相同, 时段长度为 0; \
                     跨午夜时段请把终点写得早于起点, 如 (\"21:00\", \"02:30\")"
                ));
            }
            parsed_sessions.push((s, e));
        }
        let last_session = Self::last_session_of(&parsed_sessions);
        Ok(Self {
            symbol,
            freq: parsed,
            freq_label: freq.trim().to_ascii_lowercase(),
            sessions: parsed_sessions,
            last_session,
        })
    }

    fn last_session_of(sessions: &[(NaiveTime, NaiveTime)]) -> Option<usize> {
        let mut best: Option<usize> = None;
        for (i, (s, e)) in sessions.iter().enumerate() {
            if e > s && best.is_none_or(|b| *e > sessions[b].1) {
                best = Some(i);
            }
        }
        best.or_else(|| sessions.len().checked_sub(1))
    }

    fn matches(&self, symbol: &str) -> bool {
        self.symbol.as_deref().is_none_or(|s| s == symbol)
    }

    /// 本地时刻 `local`(基础 bar 区间内一点)所在的手写时段: (序号, 段起点, 段终点),
    /// 起止为本地时间(跨午夜段的终点在次日)。段外返回 `None`。
    fn session_at(&self, local: NaiveDateTime) -> Option<(i32, NaiveDateTime, NaiveDateTime)> {
        let t = local.time();
        let date = local.date();
        self.sessions.iter().enumerate().find_map(|(i, &(s, e))| {
            if s < e {
                (s <= t && t < e).then(|| (date.and_time(s), date.and_time(e)))
            } else if t >= s {
                Some((date.and_time(s), (date + Duration::days(1)).and_time(e)))
            } else if t < e {
                Some(((date - Duration::days(1)).and_time(s), date.and_time(e)))
            } else {
                None
            }
            .map(|(a, b)| (i as i32, a, b))
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowStateSnapshot {
    pub symbol: String,
    pub freq_label: String,
    pub label_ns: i64,
    /// 日内窗口的分组键 (交易日, 交易块序号或手写时段序号; 段外 -1)。
    /// 0.3.71 及更早的存档里是 (本地日期, 手写时段序号)。
    pub session_key: Option<(NaiveDate, i32)>,
    /// 日线窗口的分组键: 交易日(无解析器时为本地日期; 旧存档为本地日期)。
    /// 周、月窗口为所在周期的首日(周一 / 当月 1 日)。
    pub local_date: NaiveDate,
    pub open: Decimal,
    pub high: Decimal,
    pub low: Decimal,
    pub close: Decimal,
    pub volume: Decimal,
    // 以下字段只能追加在末尾并带 `#[serde(default)]`(旧存档缺省)。
    /// 分组键里的块序号(与 `session_key` 第二项相同)。
    #[serde(default)]
    pub block_index: Option<i32>,
    /// 由会话解析器求得的交易日; 旧存档与无解析器时为 `None`。周、月窗口为该周期的
    /// 最后一个交易日。
    #[serde(default)]
    pub trading_day: Option<NaiveDate>,
    /// 窗口区间起点(UTC 纳秒)。
    #[serde(default)]
    pub interval_start: Option<i64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WindowAggregatorSnapshot {
    pub states: Vec<WindowStateSnapshot>,
}

#[derive(Debug, Clone)]
struct WindowState {
    /// 缓存周期(避免 `flush` 每次都重新 `WindowFreq::parse(&freq_label)`);
    /// 从 `restore()` 恢复时若 snapshot 里的 `freq_label` 无法解析(数据损坏/
    /// 来自未来版本), 退化为 `Minutes(0)` —— 只影响 `flush()` 的排序, 不影响
    /// 已缓存的 OHLCV 数据本身。
    freq: WindowFreq,
    label_ns: i64,
    session_key: Option<(NaiveDate, i32)>,
    local_date: NaiveDate,
    trading_day: Option<NaiveDate>,
    interval_start: Option<i64>,
    open: Decimal,
    high: Decimal,
    low: Decimal,
    close: Decimal,
    volume: Decimal,
}

impl WindowState {
    fn open_from(bar: &Bar, freq: WindowFreq, place: &Placement) -> Self {
        Self {
            freq,
            label_ns: place.label,
            session_key: place.session_key,
            local_date: place.date,
            trading_day: place.trading_day,
            interval_start: place.interval_start,
            open: bar.open,
            high: bar.high,
            low: bar.low,
            close: bar.close,
            volume: bar.volume,
        }
    }

    fn merge(&mut self, bar: &Bar) {
        if bar.high > self.high {
            self.high = bar.high;
        }
        if bar.low < self.low {
            self.low = bar.low;
        }
        self.close = bar.close;
        self.volume += bar.volume;
    }

    fn to_bar(&self, symbol: &str, freq_label: &str) -> Bar {
        Bar {
            timestamp: self.label_ns,
            open: self.open,
            high: self.high,
            low: self.low,
            close: self.close,
            volume: self.volume,
            symbol: symbol.to_string(),
            extra: BarExtra::default(),
            freq: Some(freq_label.to_string()),
            interval_start: self.interval_start,
        }
    }
}

/// 基础 bar 在某条订阅下的归属。
struct Placement {
    label: i64,
    session_key: Option<(NaiveDate, i32)>,
    /// 日线分组键(交易日或本地日期); 日内窗口仅记录。
    date: NaiveDate,
    trading_day: Option<NaiveDate>,
    interval_start: Option<i64>,
    /// 区间终点到达该时刻即闭合(`None` = 不即时闭合)。
    close_at: Option<i64>,
}

/// 品种所在交易日的区间缓存: 交易日 D 覆盖 `(lower, close]`。
#[derive(Debug, Clone, Copy)]
struct DaySpan {
    day: NaiveDate,
    lower: i64,
    close: i64,
    /// 日线窗口标签: 收盘时刻; 收盘恰为次日本地 0 点(如 ALWAYS_OPEN)时减 1ns,
    /// 与只有日期的日线改写(`_date_only_close_ns`)同口径, 标签仍落在交易日当天。
    label: i64,
    /// 前一交易日的窗口标签(同上规则), 作本交易日窗口的 `interval_start`。
    prev_label: Option<i64>,
}

/// 品种所在周/月的区间缓存。
#[derive(Debug, Clone, Copy)]
struct PeriodSpan {
    /// 分组键: 周期首日。
    start: NaiveDate,
    /// 周期内最后一个交易日。
    last_day: NaiveDate,
    /// 窗口标签: 最后一个交易日的日线标签。
    label: i64,
    /// 上一周期最后一个交易日的日线标签, 作本周期窗口的 `interval_start`。
    prev_label: Option<i64>,
}

/// 会话解析器句柄(`SessionResolver` 没有实现 `Debug`)。
#[derive(Clone)]
struct ResolverHandle(Arc<SessionResolver>);

impl std::fmt::Debug for ResolverHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SessionResolver")
    }
}

#[derive(Debug, Default)]
pub struct WindowAggregator {
    subscriptions: Vec<WindowSubscription>,
    base_interval_min: Option<u32>,
    clock: LocalClock,
    /// (symbol, freq_label) -> 在形成窗口
    states: HashMap<(String, String), WindowState>,
    resolver: Option<ResolverHandle>,
    asset_types: HashMap<String, AssetType>,
    /// 按品种缓存上一次命中的交易块。
    block_cache: HashMap<String, TradingBlock>,
    /// 按品种缓存上一次命中的交易日区间。
    day_cache: HashMap<String, DaySpan>,
    /// 按品种缓存上一次命中的周、月区间(下标见 [`CalendarUnit::slot`])。
    period_cache: HashMap<String, [Option<PeriodSpan>; 2]>,
    /// bar 落在品种时段表全部交易块之外时是否告警(策略侧 `BarGenerator` 与离线
    /// replay 打开; 引擎另有闭市时段告警, 不重复)。
    warn_out_of_block: bool,
    /// 已告警过"落在时段表之外"的品种(每个品种只告警一次)。
    out_of_block_warned: HashSet<String>,
    /// 上次 flush 汇总时的受影响品种数(同一批不重复汇总)。
    out_of_block_summarized: usize,
    /// 基础周期未知且 bar 不带区间(只能延迟闭合)时是否告警一次(引擎打开)。
    warn_deferred_close: bool,
    deferred_close_warned: bool,
    /// 本次 `update_in_day` 由引擎指定的归属交易日(只在该调用期间有值)。
    forced_day: Option<NaiveDate>,
    /// 本次 `update` 喂入的是预热日线(只在 [`Self::update_seed`] 调用期间为真):
    /// 只喂日线、周线、月线订阅, 且按基础周期已知处理(一根日线就是完整的一天)。
    seed_mode: bool,
    /// 是否保留预热日线账本(实盘会话打开): 历史被整体替换时窗口历史要重建, 靠它
    /// 找回基础数据覆盖不到的那段日线。
    keep_seed_ledger: bool,
    /// 预热日线账本: 品种 -> 归一后的日线(升序)。预热时写入, 之后每个交易日由基础
    /// bar 攒出的日线接着追加。只有做过预热的品种才有。
    seed_ledger: HashMap<String, Vec<Bar>>,
    /// 账本里正在形成的那一天(由基础 bar 攒出, 换日时并入账本)。
    ledger_forming: HashMap<String, Bar>,
    /// 品种 -> 预热日线已覆盖到的时刻: 时间戳不晚于它的基础 bar 不再并入日线、周线、
    /// 月线窗口与账本(那些交易日以预热日线为准)。基础历史从盘中开始时, 第一天的
    /// 日线由预热日线提供, 不用残缺的基础 bar 攒。
    seed_floor: HashMap<String, i64>,
}

/// bar 区间终点: 旧口径的终点戳 bar 打在边界前 1ns(`ts + 1` 是整秒, 如旧存档),
/// 其区间终点为 `ts + 1`; 其余 bar(含 `BarAggregator` 按右闭区间合成、
/// `ts` 恰为边界的 bar, 以及区间未知的)为 `ts`。
fn bar_end(bar: &Bar) -> i64 {
    match bar.interval_start {
        Some(start) if start < bar.timestamp && (bar.timestamp + 1).rem_euclid(NS_PER_SEC) == 0 => {
            bar.timestamp + 1
        }
        _ => bar.timestamp,
    }
}

impl WindowAggregator {
    pub fn with_clock(tz_name: Option<&str>, offset_secs: i32) -> Self {
        Self {
            clock: LocalClock::new(tz_name, offset_secs),
            ..Self::default()
        }
    }

    /// 用给定本地时钟新建(与会话解析器共用同一时区)。
    pub(crate) fn with_local_clock(clock: LocalClock) -> Self {
        Self {
            clock,
            ..Self::default()
        }
    }

    pub fn set_clock(&mut self, tz_name: Option<&str>, offset_secs: i32) {
        self.clock = LocalClock::new(tz_name, offset_secs);
        self.block_cache.clear();
        self.day_cache.clear();
        self.period_cache.clear();
    }

    /// 设置会话解析器与各品种资产类型(决定时段表)。`None` 退回本地时钟切分。
    pub fn set_resolver(
        &mut self,
        resolver: Option<Arc<SessionResolver>>,
        asset_types: HashMap<String, AssetType>,
    ) {
        self.resolver = resolver.map(ResolverHandle);
        self.asset_types = asset_types;
        self.block_cache.clear();
        self.day_cache.clear();
        self.period_cache.clear();
    }

    /// 运行中补登记(或改写)单个品种的资产类型, 只作废该品种的区间缓存。
    pub fn set_asset_type(&mut self, symbol: &str, asset_type: AssetType) {
        if self.asset_types.get(symbol) == Some(&asset_type) {
            return;
        }
        self.asset_types.insert(symbol.to_string(), asset_type);
        self.block_cache.remove(symbol);
        self.day_cache.remove(symbol);
        self.period_cache.remove(symbol);
    }

    /// 品种是否已登记资产类型。
    pub fn has_asset_type(&self, symbol: &str) -> bool {
        self.asset_types.contains_key(symbol)
    }

    /// 已登记的品种资产类型。
    pub fn asset_types(&self) -> &HashMap<String, AssetType> {
        &self.asset_types
    }

    /// 打开"基础周期未知且 bar 不带 interval_start、窗口只能延迟闭合"告警(一次)。
    pub fn set_warn_deferred_close(&mut self, enabled: bool) {
        self.warn_deferred_close = enabled;
    }

    /// 打开"bar 落在时段表之外"告警(每个品种一次)。
    pub fn set_warn_out_of_block(&mut self, enabled: bool) {
        self.warn_out_of_block = enabled;
    }

    /// bar 落在品种时段表全部交易块之外(且有订阅按时段表切分)时告警一次。
    fn check_out_of_block(&mut self, symbol: &str, point: i64, ts: i64) {
        // 引擎指定归属交易日的 bar(实盘收盘宽限期内)本就在收盘后, 不告警。
        if !self.warn_out_of_block
            || self.forced_day.is_some()
            || self.out_of_block_warned.contains(symbol)
        {
            return;
        }
        let uses_schedule = self
            .subscriptions
            .iter()
            .any(|s| s.matches(symbol) && s.sessions.is_empty());
        if uses_schedule && matches!(self.block_for(symbol, point), Some(None)) {
            self.out_of_block_warned.insert(symbol.to_string());
            // 全局最多逐条告警 OUT_OF_BLOCK_WARN_LIMIT 个品种, 其余只记入集合,
            // 由 flush 汇总一条(多品种不刷屏)。
            if self.out_of_block_warned.len() <= OUT_OF_BLOCK_WARN_LIMIT {
                log::warn!(
                    "标的 {symbol} 的 bar 落在时段表之外，窗口按时钟切分（首次：{}）；期货/期权请传 asset_type= 或 sessions=（如 {{\"rb\": \"CN_FUTURES_NIGHT_23\"}}），手写时段可用 session_windows=",
                    self.clock.to_local(ts).format("%Y-%m-%d %H:%M:%S")
                );
            }
        }
    }

    /// 替换订阅表。**不清空**仍被订阅的在形成窗口(checkpoint 恢复后再配置时要保留),
    /// 只丢掉不再订阅的周期。
    ///
    /// 同一 `freq_label` 下, 两条订阅的 symbol 范围若有重叠(`None` 与任何范围
    /// 重叠; 两个 `Some` 仅在相等时重叠), 会共享同一个 `(symbol, freq_label)`
    /// state key: `update()` 会对匹配到的每条订阅各跑一次 merge/session 判断,
    /// 重叠但配置不同(sessions 或 symbol 范围不完全一致)时会重复 merge 或用
    /// 不同的 `session_key` 互相打架, 产生错误数据 —— 因此完全相同(scope +
    /// sessions 都一致)的订阅静默去重, 其余重叠一律拒绝。
    pub fn configure(
        &mut self,
        subs: Vec<WindowSubscription>,
        base_interval_min: Option<u32>,
    ) -> Result<(), String> {
        let deduped = Self::dedup_and_validate(subs)?;
        self.subscriptions = deduped;
        self.base_interval_min = base_interval_min;
        let keep: Vec<String> = self
            .subscriptions
            .iter()
            .map(|s| s.freq_label.clone())
            .collect();
        self.states.retain(|(_, f), _| keep.contains(f));
        Ok(())
    }

    /// 见 [`Self::configure`] 的重叠规则说明。
    fn dedup_and_validate(
        subs: Vec<WindowSubscription>,
    ) -> Result<Vec<WindowSubscription>, String> {
        let mut kept: Vec<WindowSubscription> = Vec::with_capacity(subs.len());
        for sub in subs {
            let mut is_duplicate = false;
            for existing in &kept {
                if existing.freq_label != sub.freq_label {
                    continue;
                }
                if existing.symbol == sub.symbol && existing.sessions == sub.sessions {
                    is_duplicate = true;
                    break;
                }
                if Self::scopes_overlap(&existing.symbol, &sub.symbol) {
                    return Err(format!(
                        "订阅冲突: freq={:?} 的 symbol 范围重叠(已有 symbol={:?}, 新增 \
                         symbol={:?})但配置不一致(session_windows 或 symbol 范围不完全相同); \
                         请让重叠的订阅保持完全一致(session_windows 须逐项相同且顺序相同), 或改成互斥的 symbol 范围",
                        sub.freq_label, existing.symbol, sub.symbol
                    ));
                }
            }
            if !is_duplicate {
                kept.push(sub);
            }
        }
        Ok(kept)
    }

    /// `None` 覆盖全部标的, 与任何范围都重叠; 两个 `Some` 仅在标的相等时重叠。
    fn scopes_overlap(a: &Option<String>, b: &Option<String>) -> bool {
        match (a, b) {
            (None, _) | (_, None) => true,
            (Some(x), Some(y)) => x == y,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.subscriptions.is_empty()
    }

    pub fn subscribed_freqs(&self) -> Vec<String> {
        let mut v: Vec<String> = self
            .subscriptions
            .iter()
            .map(|s| s.freq_label.clone())
            .collect();
        v.sort();
        v.dedup();
        v
    }

    /// `point` 所在的交易块(按品种缓存)。外层 `None` = 无解析器或解析出错(退回本地
    /// 时钟), 内层 `None` = 落在块外(午休、闭市)。
    fn block_for(&mut self, symbol: &str, point: i64) -> Option<Option<TradingBlock>> {
        if let Some(b) = self.block_cache.get(symbol)
            && b.start <= point
            && point < b.end
        {
            return Some(Some(*b));
        }
        let resolver = &self.resolver.as_ref()?.0;
        let asset_type = self.asset_types.get(symbol).copied();
        let block = resolver.block_at(symbol, asset_type, point).ok()?;
        if let Some(b) = block {
            self.block_cache.insert(symbol.to_string(), b);
        }
        Some(block)
    }

    /// `point` 所属的交易日区间(按品种缓存); 无解析器或解析出错返回 `None`。
    /// 引擎指定了归属交易日(实盘收盘宽限期内的 bar, 见 [`Self::update_in_day`])时
    /// 取该交易日的区间, 不查也不写缓存。
    fn day_for(&mut self, symbol: &str, point: i64) -> Option<DaySpan> {
        if self.forced_day.is_none()
            && let Some(s) = self.day_cache.get(symbol)
            && s.lower < point
            && point <= s.close
        {
            return Some(*s);
        }
        let resolver = &self.resolver.as_ref()?.0;
        let asset_type = self.asset_types.get(symbol).copied();
        let day = match self.forced_day {
            Some(day) => day,
            None => {
                resolver
                    .resolve_instant(symbol, asset_type, point)
                    .ok()?
                    .trading_day
            }
        };
        let (open, close) = resolver.day_bounds(symbol, asset_type, day).ok()?;
        let prev = resolver
            .previous_trading_day(symbol, asset_type, day)
            .ok()
            .and_then(|prev| {
                resolver
                    .day_bounds(symbol, asset_type, prev)
                    .ok()
                    .map(|(_, c)| (prev, c))
            });
        let span = DaySpan {
            day,
            // 前一交易日未知(日历首日)时只缓存开盘后的部分
            lower: prev.map_or(open - 1, |(_, c)| c),
            close,
            label: self.day_label(day, close),
            prev_label: prev.map(|(d, c)| self.day_label(d, c)),
        };
        if self.forced_day.is_none() {
            self.day_cache.insert(symbol.to_string(), span);
        }
        Some(span)
    }

    /// 交易日 `day` 的日线窗口标签: 收盘恰为次日本地 0 点时取前 1ns。
    fn day_label(&self, day: NaiveDate, close: i64) -> i64 {
        let next_midnight = (day + Duration::days(1))
            .and_hms_opt(0, 0, 0)
            .map(|t| self.clock.from_local(t));
        if next_midnight == Some(close) {
            close - 1
        } else {
            close
        }
    }

    /// 日内窗口(`period` 秒)的归属。
    fn place_intraday(
        &mut self,
        sub_idx: usize,
        symbol: &str,
        point: i64,
        local_ts: NaiveDateTime,
        period: i64,
    ) -> Placement {
        let period_ns = period * NS_PER_SEC;
        let clock_label = self.clock.ceil_label(local_ts, period);
        if self.subscriptions[sub_idx].sessions.is_empty() {
            match self.block_for(symbol, point) {
                Some(Some(block)) => {
                    if let Some((label, start)) = block.bucket(point + 1, period_ns) {
                        return Placement {
                            label,
                            session_key: Some((block.trading_day, block.index as i32)),
                            date: block.trading_day,
                            trading_day: Some(block.trading_day),
                            interval_start: Some(start),
                            close_at: Some(label),
                        };
                    }
                    return Placement {
                        label: clock_label.min(block.end),
                        session_key: Some((block.trading_day, block.index as i32)),
                        date: block.trading_day,
                        trading_day: Some(block.trading_day),
                        interval_start: Some((clock_label - period_ns).max(block.start)),
                        close_at: Some(clock_label.min(block.end)),
                    };
                }
                Some(None) => {
                    if let Some(span) = self.day_for(symbol, point) {
                        return Placement {
                            label: clock_label,
                            session_key: Some((span.day, -1)),
                            date: span.day,
                            trading_day: Some(span.day),
                            interval_start: Some(clock_label - period_ns),
                            close_at: Some(clock_label),
                        };
                    }
                }
                None => {}
            }
            return Placement {
                label: clock_label,
                session_key: None,
                date: local_ts.date(),
                trading_day: None,
                interval_start: Some(clock_label - period_ns),
                close_at: Some(clock_label),
            };
        }
        // 手写时段: 序号按用户列表, 交易日由解析器求(没有时取时段起点的本地日期)。
        let local_point = self.clock.to_local(point);
        let hit = self.subscriptions[sub_idx].session_at(local_point);
        let span = self.day_for(symbol, point);
        match hit {
            Some((idx, start, end)) => {
                let start_ns = self.clock.from_local(start);
                let end_ns = self.clock.from_local(end);
                let day = span.map_or(start.date(), |s| s.day);
                let label = clock_label.min(end_ns);
                Placement {
                    label,
                    session_key: Some((day, idx)),
                    date: day,
                    trading_day: span.map(|s| s.day),
                    interval_start: Some((clock_label - period_ns).max(start_ns)),
                    close_at: Some(label),
                }
            }
            None => {
                let day = span.map_or(local_point.date(), |s| s.day);
                Placement {
                    label: clock_label,
                    session_key: Some((day, -1)),
                    date: day,
                    trading_day: span.map(|s| s.day),
                    interval_start: Some(clock_label - period_ns),
                    close_at: Some(clock_label),
                }
            }
        }
    }

    /// 交易日 `day` 所在周/月的区间(按品种缓存); 无解析器、解析出错或周期的最后一个
    /// 交易日超出日历范围时返回 `None`。
    fn period_for(
        &mut self,
        symbol: &str,
        unit: CalendarUnit,
        day: NaiveDate,
    ) -> Option<PeriodSpan> {
        let start = unit.start_of(day);
        if let Some(p) = self
            .period_cache
            .get(symbol)
            .and_then(|slots| slots[unit.slot()])
            && p.start == start
        {
            return Some(p);
        }
        let resolver = &self.resolver.as_ref()?.0;
        let asset_type = self.asset_types.get(symbol).copied();
        let mut last_day = day;
        loop {
            let next = resolver
                .next_trading_day(symbol, asset_type, last_day)
                .ok()?;
            if unit.start_of(next) != start {
                break;
            }
            last_day = next;
        }
        let mut first_day = day;
        let prev_day = loop {
            match resolver.previous_trading_day(symbol, asset_type, first_day) {
                Ok(prev) if unit.start_of(prev) == start => first_day = prev,
                Ok(prev) => break Some(prev),
                // 日历首日之前没有交易日: 起点未知
                Err(_) => break None,
            }
        };
        let (_, close) = resolver.day_bounds(symbol, asset_type, last_day).ok()?;
        let prev_label = prev_day.and_then(|prev| {
            resolver
                .day_bounds(symbol, asset_type, prev)
                .ok()
                .map(|(_, c)| self.day_label(prev, c))
        });
        let span = PeriodSpan {
            start,
            last_day,
            label: self.day_label(last_day, close),
            prev_label,
        };
        self.period_cache.entry(symbol.to_string()).or_default()[unit.slot()] = Some(span);
        Some(span)
    }

    /// 手写时段下日线(及周、月)窗口的闭合时刻: 外层 `None` = 没有手写时段; 内层为 bar
    /// 落在"最后一段"内时该段这一次的结束时刻, 否则 `None`。段终点按段起点所在日期
    /// 换算(跨午夜段的终点在起点次日), 不按交易日 D 的日期。
    fn manual_day_close(&self, sub_idx: usize, point: i64) -> Option<Option<i64>> {
        let sub = &self.subscriptions[sub_idx];
        sub.last_session.map(|last| {
            sub.session_at(self.clock.to_local(point))
                .filter(|(idx, _, _)| *idx as usize == last)
                .map(|(_, _, end)| self.clock.from_local(end))
        })
    }

    /// 周、月窗口的归属。
    fn place_calendar(
        &mut self,
        sub_idx: usize,
        bar: &Bar,
        point: i64,
        local_ts: NaiveDateTime,
        unit: CalendarUnit,
    ) -> Placement {
        let span = self.day_for(&bar.symbol, point);
        // 无解析器时按 bar 时间戳的本地日期所在的周/月分组。
        let day = span.map_or(local_ts.date(), |s| s.day);
        let period = span.and_then(|_| self.period_for(&bar.symbol, unit, day));
        match (span, period) {
            (Some(s), Some(p)) => {
                // 只在周期的最后一个交易日收盘时即时闭合。
                let close_at = (s.day == p.last_day)
                    .then(|| {
                        self.manual_day_close(sub_idx, point)
                            .unwrap_or(Some(s.close))
                    })
                    .flatten();
                Placement {
                    label: p.label,
                    session_key: None,
                    date: p.start,
                    trading_day: Some(p.last_day),
                    interval_start: p.prev_label,
                    close_at,
                }
            }
            // 不知道周期的最后一个交易日: 标签跟随最后一根 bar(有交易日时取其收盘),
            // 等下一周期的第一根 bar 到达才闭合。
            _ => Placement {
                label: span.map_or(bar.timestamp, |s| s.label),
                session_key: None,
                date: unit.start_of(day),
                trading_day: None,
                interval_start: None,
                close_at: None,
            },
        }
    }

    /// 日线窗口的归属。
    fn place_daily(
        &mut self,
        sub_idx: usize,
        bar: &Bar,
        point: i64,
        local_ts: NaiveDateTime,
    ) -> Placement {
        let span = self.day_for(&bar.symbol, point);
        // 无解析器时按 bar 时间戳的本地日期分组(旧行为)。
        let date = span.map_or(local_ts.date(), |s| s.day);
        // 手写时段: bar 落在"最后一段"内时, 在该段这一次的结束时刻闭合。
        let manual = self.manual_day_close(sub_idx, point);
        match span {
            Some(s) => Placement {
                label: s.label,
                session_key: None,
                date,
                trading_day: Some(s.day),
                interval_start: s.prev_label,
                // 闭合判据用收盘本身(不是减 1ns 的标签), 次日 0 点那根 bar 也能闭合。
                close_at: manual.unwrap_or(Some(s.close)),
            },
            // 无解析器: 本地日期分组, 标签 = 当日最后一根基础 bar 的时间戳(旧行为)。
            None => Placement {
                label: bar.timestamp,
                session_key: None,
                date,
                trading_day: None,
                interval_start: None,
                close_at: manual.flatten(),
            },
        }
    }

    /// 喂入一根基础 bar, 归属交易日由引擎给定: `Some(D)` 时(实盘收盘宽限期内归
    /// 当日的 bar)按交易日 D 分组, 否则同 [`Self::update`]。
    pub fn update_in_day(&mut self, bar: &Bar, day: Option<NaiveDate>) -> Vec<Bar> {
        self.forced_day = day;
        let closed = self.update(bar);
        self.forced_day = None;
        closed
    }

    /// 把一根预热日线归一到所属交易日: 时间戳改为该交易日的日线标签(收盘时刻),
    /// `interval_start` 为前一交易日的标签。只有日期(本地 0 点)的按该日期归属, 其余
    /// 按时间戳前 1ns 所在的交易日归属。没有解析器、解析出错或只有日期的那天不是
    /// 交易日时返回 `None`。
    pub fn normalize_daily_seed(&mut self, bar: &Bar) -> Option<Bar> {
        let local = self.clock.to_local(bar.timestamp);
        let span = if local.time() == NaiveTime::MIN {
            let day = local.date();
            let asset_type = self.asset_types.get(&bar.symbol).copied();
            let is_trading_day =
                self.resolver
                    .as_ref()?
                    .0
                    .is_trading_day_for(&bar.symbol, asset_type, day);
            if !is_trading_day {
                return None;
            }
            self.forced_day = Some(day);
            let span = self.day_for(&bar.symbol, bar.timestamp);
            self.forced_day = None;
            span
        } else {
            self.day_for(&bar.symbol, bar.timestamp.saturating_sub(1))
        }?;
        let mut out = bar.clone();
        out.timestamp = span.label;
        out.interval_start = span.prev_label;
        out.freq = None;
        Some(out)
    }

    /// 一根已归一的预热日线是否该采用。`first`、`last` 是随后要喂入的基础数据的首、
    /// 末时间戳(`last` 未知为 `None`)。早于 `first` 的采用; 基础数据第一根 bar 所在
    /// 的那个交易日, 在基础数据已走完这一天(`last` 不早于该日收盘)时也采用 —— 基础
    /// 数据常从盘中开始, 这一天以日线为准, 调用方须随后 [`Self::set_seed_floor`]。
    pub fn seed_admitted(seed: &Bar, first: i64, last: Option<i64>) -> bool {
        seed.timestamp < first
            || (last.is_some_and(|l| l >= seed.timestamp)
                && seed.interval_start.is_none_or(|start| start < first))
    }

    /// 记下预热日线已覆盖到的时刻(见 `seed_floor` 字段)。
    pub fn set_seed_floor(&mut self, symbol: &str, timestamp: i64) {
        self.seed_floor.insert(symbol.to_string(), timestamp);
    }

    /// 打开预热日线账本(只开不关): 之后 [`Self::record_seed`] 才真正记账。
    pub fn enable_seed_ledger(&mut self) {
        self.keep_seed_ledger = true;
    }

    /// 把一根已归一的预热日线记入账本(未打开账本时不做事)。
    pub fn record_seed(&mut self, seed: &Bar) {
        if !self.keep_seed_ledger {
            return;
        }
        let ledger = self.seed_ledger.entry(seed.symbol.clone()).or_default();
        if ledger
            .last()
            .is_none_or(|last| last.timestamp < seed.timestamp)
        {
            ledger.push(seed.clone());
            if ledger.len() > SEED_LEDGER_LIMIT {
                let excess = ledger.len() - SEED_LEDGER_LIMIT;
                ledger.drain(..excess);
            }
        }
    }

    /// 基础 bar 并入账本里正在形成的那一天; 换日时把上一天记入账本。
    fn track_ledger(&mut self, bar: &Bar, point: i64) {
        let Some(span) = self.day_for(&bar.symbol, point) else {
            return;
        };
        if let Some(forming) = self.ledger_forming.get_mut(&bar.symbol)
            && forming.timestamp == span.label
        {
            if bar.high > forming.high {
                forming.high = bar.high;
            }
            if bar.low < forming.low {
                forming.low = bar.low;
            }
            forming.close = bar.close;
            forming.volume += bar.volume;
            return;
        }
        let day = Bar {
            timestamp: span.label,
            open: bar.open,
            high: bar.high,
            low: bar.low,
            close: bar.close,
            volume: bar.volume,
            symbol: bar.symbol.clone(),
            extra: BarExtra::default(),
            freq: None,
            interval_start: span.prev_label,
        };
        if let Some(done) = self.ledger_forming.insert(bar.symbol.clone(), day) {
            self.record_seed(&done);
        }
    }

    /// 历史被整体替换后, 用账本重建某品种的日线、周线、月线窗口: 返回闭合的窗口 bar。
    ///
    /// 须在该品种的窗口历史已清空、在形成窗口已丢弃之后, 新的基础 bar 喂入之前调用。
    /// `boundary`、`through` 是新基础数据首、末两根 bar 的时间戳: 账本里按
    /// [`Self::seed_admitted`] 不采用的日线丢弃(那些交易日由新基础数据聚合)。`fresh`
    /// 给出时先用它整体换掉该品种的账本(重新拉取的日线, 复权口径与新基础数据一致)。
    /// 该品种没做过预热且没给 `fresh` 时返回空。
    pub fn reseed(
        &mut self,
        symbol: &str,
        boundary: i64,
        through: i64,
        fresh: Option<Vec<Bar>>,
    ) -> Vec<Bar> {
        self.seed_floor.remove(symbol);
        if let Some(mut fresh) = fresh {
            self.ledger_forming.remove(symbol);
            fresh.sort_by_key(|b| b.timestamp);
            let mut ledger: Vec<Bar> = Vec::with_capacity(fresh.len());
            for bar in &fresh {
                if let Some(seed) = self.normalize_daily_seed(bar)
                    && ledger
                        .last()
                        .is_none_or(|last| last.timestamp < seed.timestamp)
                {
                    ledger.push(seed);
                }
            }
            self.keep_seed_ledger = true;
            self.seed_ledger.insert(symbol.to_string(), ledger);
        } else if let Some(done) = self.ledger_forming.remove(symbol) {
            self.record_seed(&done);
        }
        let Some(ledger) = self.seed_ledger.get_mut(symbol) else {
            return Vec::new();
        };
        ledger.retain(|b| Self::seed_admitted(b, boundary, Some(through)));
        let seeds = ledger.clone();
        if let Some(last) = seeds.last()
            && last.timestamp >= boundary
        {
            self.seed_floor.insert(symbol.to_string(), last.timestamp);
        }
        let mut closed = Vec::new();
        for seed in &seeds {
            closed.extend(self.update_seed(seed));
        }
        closed
    }

    /// 喂入一根预热日线(须先经 [`Self::normalize_daily_seed`] 归一, 同一品种按时间
    /// 升序), 返回闭合的窗口 bar。只喂日线、周线、月线订阅: 日线推不出日内窗口。
    /// 末尾在形成的周、月窗口留在聚合器里, 由随后的基础 bar 接着并入。
    pub fn update_seed(&mut self, bar: &Bar) -> Vec<Bar> {
        self.seed_mode = true;
        let closed = self.update(bar);
        self.seed_mode = false;
        closed
    }

    /// 喂入一根基础 bar, 返回本步闭合的窗口 bar(按周期从小到大)。
    pub fn update(&mut self, bar: &Bar) -> Vec<Bar> {
        if self.subscriptions.is_empty() {
            return Vec::new();
        }
        let local_ts = self.clock.to_local(bar.timestamp);
        // 区间内一点: 终点戳 bar 的 ts 是区间右端, 归属看 ts 前 1ns。
        let point = bar.timestamp.saturating_sub(1);
        let end = bar_end(bar);
        let base_known =
            self.seed_mode || self.base_interval_min.is_some() || bar.interval_start.is_some();
        let covered = !self.seed_mode
            && self
                .seed_floor
                .get(&bar.symbol)
                .is_some_and(|floor| bar.timestamp <= *floor);
        if !self.seed_mode {
            self.check_out_of_block(&bar.symbol, point, bar.timestamp);
            if !covered && self.keep_seed_ledger && self.seed_ledger.contains_key(&bar.symbol) {
                self.track_ledger(bar, point);
            }
        }
        if !base_known && self.warn_deferred_close && !self.deferred_close_warned {
            self.deferred_close_warned = true;
            log::warn!(
                "已订阅窗口周期 {:?} 但基础数据周期未知(self.freq=None)且 bar 不带 interval_start(标的 {}): 窗口将在下一根落入新窗口的 bar 到达时才闭合(晚一根基础 bar)。回测请传 run_backtest(freq=), 实盘请让行情网关声明 metadata['freq'] 或给 bar 带上 interval_start",
                self.subscribed_freqs(),
                bar.symbol
            );
        }
        // (总分钟数, freq_label, bar); label 作 tie-break, 保证 "1h" 与 "60min"
        // 这类分钟数相同但标签不同的周期有确定顺序(否则顺序依赖 HashMap 迭代,
        // 对 golden baseline 是隐患)。
        let mut closed: Vec<(u32, String, Bar)> = Vec::new();

        for idx in 0..self.subscriptions.len() {
            if !self.subscriptions[idx].matches(&bar.symbol) {
                continue;
            }
            let freq = self.subscriptions[idx].freq;
            if self.seed_mode && freq.period_seconds().is_some() {
                continue;
            }
            if covered && freq.period_seconds().is_none() {
                continue;
            }
            let freq_label = self.subscriptions[idx].freq_label.clone();
            let daily = freq.period_seconds().is_none();
            let place = match (freq.period_seconds(), freq.calendar_unit()) {
                (Some(period), _) => self.place_intraday(idx, &bar.symbol, point, local_ts, period),
                (None, Some(unit)) => self.place_calendar(idx, bar, point, local_ts, unit),
                (None, None) => self.place_daily(idx, bar, point, local_ts),
            };
            let key = (bar.symbol.clone(), freq_label.clone());
            if let Some(st) = self.states.get(&key) {
                // 日内窗口按 (交易日, 标签) 判断是否换窗: 块内标签不超出块且块互不重叠,
                // 不同块的标签必然不同; 块外 bar(时段表与数据不符, 如期货用了股票表)
                // 按时钟标签并入同标签的块内窗口, 不会出两根同标签窗口。
                let changed = if daily {
                    st.local_date != place.date
                } else {
                    st.label_ns != place.label
                        || st.session_key.map(|k| k.0) != place.session_key.map(|k| k.0)
                };
                if changed {
                    closed.push((
                        freq.total_minutes(),
                        freq_label.clone(),
                        st.to_bar(&bar.symbol, &freq_label),
                    ));
                    self.states.remove(&key);
                }
            }
            let st = self
                .states
                .entry(key.clone())
                .and_modify(|s| {
                    s.merge(bar);
                    if daily {
                        // 日线标签与起点随交易日确定; 无解析器时标签跟随最后一根 bar。
                        s.label_ns = place.label;
                        s.interval_start = place.interval_start;
                        if freq.calendar_unit().is_some() {
                            // 周、月: 最后交易日随解析结果更新(日终闭合的判据)。
                            s.trading_day = place.trading_day;
                        }
                    } else {
                        // 块外与块内 bar 合并时: 起点取两者较早者, 分组键取块内的。
                        if let (Some(a), Some(b)) = (s.interval_start, place.interval_start) {
                            s.interval_start = Some(a.min(b));
                        }
                        if s.session_key.is_some_and(|k| k.1 < 0)
                            && place.session_key.is_some_and(|k| k.1 >= 0)
                        {
                            s.session_key = place.session_key;
                        }
                    }
                })
                .or_insert_with(|| WindowState::open_from(bar, freq, &place));
            // 即时闭合: bar 区间 (point, end] 到达闭合时刻。日线手写时段且无解析器时,
            // 要求区间覆盖闭合时刻, 免得同一本地日期收盘后的 bar 一来就闭合。
            let reaches = place.close_at.is_some_and(|c| end >= c && point < c);
            if base_known && reaches {
                closed.push((
                    freq.total_minutes(),
                    freq_label.clone(),
                    st.to_bar(&bar.symbol, &freq_label),
                ));
                self.states.remove(&key);
            }
        }
        closed.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        closed.into_iter().map(|(_, _, b)| b).collect()
    }

    /// 闭合全部在形成窗口(会话结束)。按 (symbol, 周期, freq_label) 排序;
    /// freq_label 作 tie-break 原因同 [`Self::update`]。
    pub fn flush(&mut self) -> Vec<Bar> {
        let affected = self.out_of_block_warned.len();
        if affected > OUT_OF_BLOCK_WARN_LIMIT && affected != self.out_of_block_summarized {
            self.out_of_block_summarized = affected;
            log::warn!(
                "时段表之外的 bar 汇总：共 {affected} 个标的的 bar 落在时段表之外，窗口按时钟切分；只逐一告警了前 {OUT_OF_BLOCK_WARN_LIMIT} 个标的，其余 {} 个未逐一告警。改法见上面的告警（传 asset_type= 或 sessions=，或用 session_windows= 手写时段）",
                affected - OUT_OF_BLOCK_WARN_LIMIT
            );
        }
        let mut out: Vec<(String, u32, String, Bar)> = Vec::new();
        for ((symbol, label), st) in self.states.drain() {
            out.push((
                symbol.clone(),
                st.freq.total_minutes(),
                label.clone(),
                st.to_bar(&symbol, &label),
            ));
        }
        out.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        out.into_iter().map(|(_, _, _, b)| b).collect()
    }

    /// 交易日 `day` 日终(收盘 `close_ts`)时闭合已结束的在形成窗口: 标签不晚于收盘的
    /// 日内窗口(所在块已结束), 以及交易日不晚于 `day` 的日线窗口。收盘时刻的 bar
    /// 缺失时, 这些窗口不必等到下一交易日第一根 bar 才闭合。排序同 [`Self::flush`]。
    pub fn close_through_day(&mut self, day: NaiveDate, close_ts: i64) -> Vec<Bar> {
        let ended: Vec<(String, String)> = self
            .states
            .iter()
            .filter(|(_, st)| match st.freq {
                // 周、月窗口的 `trading_day` 是该周期的最后一个交易日。
                WindowFreq::Day | WindowFreq::Week | WindowFreq::Month => {
                    st.trading_day.is_some_and(|d| d <= day)
                }
                // 标签晚于收盘、但归 `day` 的日内窗口(实盘收盘宽限期内的 bar)同样闭合。
                _ => st.label_ns <= close_ts || st.trading_day.is_some_and(|d| d <= day),
            })
            .map(|(k, _)| k.clone())
            .collect();
        let mut out: Vec<(String, u32, String, Bar)> = Vec::with_capacity(ended.len());
        for key in ended {
            if let Some(st) = self.states.remove(&key) {
                let (symbol, label) = key;
                let bar = st.to_bar(&symbol, &label);
                out.push((symbol, st.freq.total_minutes(), label, bar));
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        out.into_iter().map(|(_, _, _, b)| b).collect()
    }

    /// 丢弃某标的全部在形成窗口(不闭合、不产出窗口 bar); 其他标的不动。
    /// 该标的的历史被整体替换时用: 旧数据攒出的半截窗口不能与新数据拼在一起。
    pub fn discard_forming(&mut self, symbol: &str) {
        self.states.retain(|(s, _), _| s != symbol);
    }

    /// 品种在 `freq` 上是否有正在形成的窗口(不克隆快照)。
    pub fn is_forming(&self, symbol: &str, freq: &str) -> bool {
        self.states
            .contains_key(&(symbol.to_string(), freq.trim().to_ascii_lowercase()))
    }

    pub fn current(&self, symbol: &str, freq: &str) -> Option<Bar> {
        let label = freq.trim().to_ascii_lowercase();
        self.states
            .get(&(symbol.to_string(), label.clone()))
            .map(|st| st.to_bar(symbol, &label))
    }

    pub fn snapshot(&self) -> WindowAggregatorSnapshot {
        let mut states: Vec<WindowStateSnapshot> = self
            .states
            .iter()
            .map(|((symbol, freq_label), st)| WindowStateSnapshot {
                symbol: symbol.clone(),
                freq_label: freq_label.clone(),
                label_ns: st.label_ns,
                session_key: st.session_key,
                local_date: st.local_date,
                open: st.open,
                high: st.high,
                low: st.low,
                close: st.close,
                volume: st.volume,
                block_index: st.session_key.map(|k| k.1),
                trading_day: st.trading_day,
                interval_start: st.interval_start,
            })
            .collect();
        states.sort_by(|a, b| {
            a.symbol
                .cmp(&b.symbol)
                .then(a.freq_label.cmp(&b.freq_label))
        });
        WindowAggregatorSnapshot { states }
    }

    /// 恢复在形成窗口。旧存档(无 `trading_day`)的分组键按原样恢复: 与新规则下的键
    /// 不一致时, 该窗口在下一根 bar 到达时闭合(不报错)。
    pub fn restore(&mut self, snapshot: WindowAggregatorSnapshot) {
        self.states.clear();
        for s in snapshot.states {
            // 正常情况下 freq_label 一定是我们自己 `snapshot()` 时写入的合法值,
            // 解析失败(数据损坏/来自未来版本)时退化为 Minutes(0), 只影响
            // `flush()` 的排序, 不影响已恢复的 OHLCV 数据。
            let freq = WindowFreq::parse(&s.freq_label).unwrap_or(WindowFreq::Minutes(0));
            self.states.insert(
                (s.symbol, s.freq_label),
                WindowState {
                    freq,
                    label_ns: s.label_ns,
                    session_key: s.session_key,
                    local_date: s.local_date,
                    trading_day: s.trading_day,
                    interval_start: s.interval_start,
                    open: s.open,
                    high: s.high,
                    low: s.low,
                    close: s.close,
                    volume: s.volume,
                },
            );
        }
    }
}

#[cfg(test)]
mod tests;
