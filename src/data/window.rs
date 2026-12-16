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
mod tests {
    use super::*;
    use chrono::TimeZone;
    use rust_decimal::Decimal;
    use std::collections::HashMap;

    fn ns(y: i32, mo: u32, d: u32, h: u32, mi: u32) -> i64 {
        chrono_tz::Asia::Shanghai
            .with_ymd_and_hms(y, mo, d, h, mi, 0)
            .unwrap()
            .timestamp_nanos_opt()
            .unwrap()
    }

    fn bar(ts: i64, close: i64, symbol: &str) -> Bar {
        let mut extra = HashMap::new();
        extra.insert("factor".to_string(), 1.0);
        Bar {
            timestamp: ts,
            open: Decimal::from(close),
            high: Decimal::from(close + 1),
            low: Decimal::from(close - 1),
            close: Decimal::from(close),
            volume: Decimal::from(10),
            symbol: symbol.to_string(),
            extra: extra.into(),
            freq: None,
            interval_start: None,
        }
    }

    fn agg(subs: &[(&str, Option<Vec<(String, String)>>)], base: Option<u32>) -> WindowAggregator {
        let mut a = WindowAggregator::with_clock(Some("Asia/Shanghai"), 28800);
        let parsed = subs
            .iter()
            .map(|(f, s)| WindowSubscription::parse(None, f, s.clone()).unwrap())
            .collect();
        a.configure(parsed, base).unwrap();
        a
    }

    #[test]
    fn parse_accepts_min_hour_day_and_rejects_others() {
        assert_eq!(WindowFreq::parse("5min").unwrap(), WindowFreq::Minutes(5));
        assert_eq!(WindowFreq::parse("1H").unwrap(), WindowFreq::Hours(1));
        assert_eq!(WindowFreq::parse("1d").unwrap(), WindowFreq::Day);
        assert!(WindowFreq::parse("30s").is_err());
        assert!(WindowFreq::parse("2d").is_err());
        assert!(WindowFreq::parse("1q").is_err());
        assert!(WindowFreq::parse("0min").is_err());
    }

    #[test]
    fn parse_accepts_week_and_month_only_as_single_period() {
        assert_eq!(WindowFreq::parse("1w").unwrap(), WindowFreq::Week);
        assert_eq!(WindowFreq::parse("1MON").unwrap(), WindowFreq::Month);
        assert!(WindowFreq::parse("2w").is_err());
        assert!(WindowFreq::parse("3mon").is_err());
        assert!(WindowFreq::parse("1m").is_err());
        assert!(WindowFreq::parse("1q").is_err());
    }

    /// 喂入各日 15:00 的日线 bar(收盘价 = 日期号), 返回闭合窗口。
    fn feed_days(a: &mut WindowAggregator, symbol: &str, days: &[(i32, u32, u32)]) -> Vec<Bar> {
        let mut out = Vec::new();
        for &(y, m, d) in days {
            out.extend(a.update(&bar(ns(y, m, d, 15, 0), i64::from(d), symbol)));
        }
        out
    }

    #[test]
    fn week_window_closes_at_last_trading_day_close() {
        let mut a = resolved_agg(&[("1w", None)], vec![], "S", AssetType::Stock);
        // 2024-01-01 元旦休市: 当周交易日为 01-02 ～ 01-05
        let closed = feed_days(&mut a, "S", &[(2024, 1, 2), (2024, 1, 3), (2024, 1, 4)]);
        assert!(closed.is_empty());
        let cur = a.current("S", "1w").unwrap();
        assert_eq!(
            cur.timestamp,
            ns(2024, 1, 5, 15, 0),
            "标签为当周最后交易日收盘"
        );
        let closed = feed_days(&mut a, "S", &[(2024, 1, 5)]);
        assert_eq!(closed.len(), 1, "周五收盘那根即时闭合");
        let w = &closed[0];
        assert_eq!(w.freq.as_deref(), Some("1w"));
        assert_eq!(w.timestamp, ns(2024, 1, 5, 15, 0));
        assert_eq!(w.interval_start, Some(ns(2023, 12, 29, 15, 0)));
        assert_eq!(w.open, Decimal::from(2));
        assert_eq!(w.high, Decimal::from(6));
        assert_eq!(w.low, Decimal::from(1));
        assert_eq!(w.close, Decimal::from(5));
        assert_eq!(w.volume, Decimal::from(40));
        assert!(a.current("S", "1w").is_none());
    }

    #[test]
    fn week_window_closes_early_before_holiday() {
        // 2024-04-04(周四)、04-05(周五)清明休市: 当周在周三 04-03 收盘
        let mut a = resolved_agg(&[("1w", None)], vec![], "S", AssetType::Stock);
        let closed = feed_days(&mut a, "S", &[(2024, 4, 1), (2024, 4, 2), (2024, 4, 3)]);
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0].timestamp, ns(2024, 4, 3, 15, 0));
        assert_eq!(closed[0].interval_start, Some(ns(2024, 3, 29, 15, 0)));
    }

    #[test]
    fn month_window_from_minute_bars() {
        let mut a = resolved_agg(&[("1mon", None)], vec![], "S", AssetType::Stock);
        assert!(a.update(&bar(ns(2024, 1, 2, 9, 31), 10, "S")).is_empty());
        assert!(a.update(&bar(ns(2024, 1, 30, 14, 59), 12, "S")).is_empty());
        assert!(a.update(&bar(ns(2024, 1, 31, 14, 59), 11, "S")).is_empty());
        assert_eq!(
            a.current("S", "1mon").unwrap().timestamp,
            ns(2024, 1, 31, 15, 0)
        );
        let closed = a.update(&bar(ns(2024, 1, 31, 15, 0), 13, "S"));
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0].timestamp, ns(2024, 1, 31, 15, 0));
        assert_eq!(closed[0].interval_start, Some(ns(2023, 12, 29, 15, 0)));
        assert_eq!(closed[0].volume, Decimal::from(40));
        // 02-01 开新的月窗口, 标签为 02-29 收盘
        assert!(a.update(&bar(ns(2024, 2, 1, 9, 31), 14, "S")).is_empty());
        assert_eq!(
            a.current("S", "1mon").unwrap().timestamp,
            ns(2024, 2, 29, 15, 0)
        );
    }

    #[test]
    fn friday_night_session_belongs_to_next_week() {
        let mut a = resolved_agg(
            &[("1w", None)],
            vec![("au", "CN_FUTURES_NIGHT_0230")],
            "au2406",
            AssetType::Futures,
        );
        assert!(
            a.update(&bar(ns(2024, 1, 5, 14, 59), 10, "au2406"))
                .is_empty()
        );
        let closed = a.update(&bar(ns(2024, 1, 5, 15, 0), 11, "au2406"));
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0].timestamp, ns(2024, 1, 5, 15, 0));
        // 周五夜盘归下一交易日 01-08, 属于下一周
        assert!(
            a.update(&bar(ns(2024, 1, 5, 21, 1), 12, "au2406"))
                .is_empty()
        );
        let cur = a.current("au2406", "1w").unwrap();
        assert_eq!(cur.timestamp, ns(2024, 1, 12, 15, 0));
        assert_eq!(cur.interval_start, Some(ns(2024, 1, 5, 15, 0)));
    }

    #[test]
    fn close_through_day_closes_week_only_on_its_last_trading_day() {
        let mut a = resolved_agg(&[("1w", None)], vec![], "S", AssetType::Stock);
        // 数据止于周五 14:56(收盘 bar 缺失)
        a.update(&bar(ns(2024, 1, 4, 15, 0), 10, "S"));
        a.update(&bar(ns(2024, 1, 5, 14, 56), 11, "S"));
        let thu = NaiveDate::from_ymd_opt(2024, 1, 4).unwrap();
        let fri = NaiveDate::from_ymd_opt(2024, 1, 5).unwrap();
        assert!(
            a.close_through_day(thu, ns(2024, 1, 4, 15, 0)).is_empty(),
            "周四日终不闭合周窗口"
        );
        let closed = a.close_through_day(fri, ns(2024, 1, 5, 15, 0));
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0].timestamp, ns(2024, 1, 5, 15, 0));
        assert_eq!(closed[0].volume, Decimal::from(20));
        assert!(a.flush().is_empty());
    }

    #[test]
    fn week_window_without_resolver_closes_on_first_bar_of_next_week() {
        let mut a = agg(&[("1w", None)], Some(1440));
        let closed = feed_days(&mut a, "S", &[(2024, 1, 2), (2024, 1, 5)]);
        assert!(closed.is_empty(), "无解析器不知道哪天是当周最后交易日");
        let closed = feed_days(&mut a, "S", &[(2024, 1, 8)]);
        assert_eq!(closed.len(), 1);
        assert_eq!(
            closed[0].timestamp,
            ns(2024, 1, 5, 15, 0),
            "标签为当周最后一根 bar"
        );
        assert_eq!(closed[0].volume, Decimal::from(20));
        assert!(a.current("S", "1w").is_some());
    }

    #[test]
    fn day_week_month_closing_on_same_bar_are_ordered_by_period() {
        // 2024-05-31 是周五, 也是当月最后交易日
        let mut a = resolved_agg(
            &[("1mon", None), ("1w", None), ("1d", None)],
            vec![],
            "S",
            AssetType::Stock,
        );
        a.update(&bar(ns(2024, 5, 31, 14, 59), 10, "S"));
        let closed = a.update(&bar(ns(2024, 5, 31, 15, 0), 11, "S"));
        let got: Vec<Option<&str>> = closed.iter().map(|b| b.freq.as_deref()).collect();
        assert_eq!(got, vec![Some("1d"), Some("1w"), Some("1mon")]);
        assert!(closed.iter().all(|b| b.timestamp == ns(2024, 5, 31, 15, 0)));
    }

    #[test]
    fn daily_seed_feeds_day_week_month_but_not_intraday() {
        let mut a = resolved_agg(
            &[("1h", None), ("1d", None), ("1w", None), ("1mon", None)],
            vec![],
            "S",
            AssetType::Stock,
        );
        let midnight = |d: u32| {
            chrono_tz::Asia::Shanghai
                .with_ymd_and_hms(2024, 1, d, 0, 0, 0)
                .unwrap()
                .timestamp_nanos_opt()
                .unwrap()
        };
        // 只有日期的 01-06(周六)不是交易日
        assert!(a.normalize_daily_seed(&bar(midnight(6), 1, "S")).is_none());
        let mut closed = Vec::new();
        // 01-04 只有日期, 01-05 打在 15:00, 01-08 打在 09:00(按前 1ns 归 01-08)
        for (ts, px) in [
            (midnight(4), 4),
            (ns(2024, 1, 5, 15, 0), 5),
            (ns(2024, 1, 8, 9, 0), 8),
        ] {
            let seed = a.normalize_daily_seed(&bar(ts, px, "S")).unwrap();
            closed.extend(a.update_seed(&seed));
        }
        let got: Vec<(Option<&str>, i64)> = closed
            .iter()
            .map(|b| (b.freq.as_deref(), b.timestamp))
            .collect();
        assert_eq!(
            got,
            vec![
                (Some("1d"), ns(2024, 1, 4, 15, 0)),
                (Some("1d"), ns(2024, 1, 5, 15, 0)),
                (Some("1w"), ns(2024, 1, 5, 15, 0)),
                (Some("1d"), ns(2024, 1, 8, 15, 0)),
            ]
        );
        assert_eq!(closed[0].interval_start, Some(ns(2024, 1, 3, 15, 0)));
        assert!(a.current("S", "1h").is_none(), "日线不喂日内窗口");
        assert!(a.current("S", "1d").is_none(), "日线窗口当根闭合");
        // 衔接: 01-09 起的分钟线接着并入在形成的周、月窗口
        assert!(a.update(&bar(ns(2024, 1, 9, 9, 31), 9, "S")).is_empty());
        let week = a.current("S", "1w").unwrap();
        assert_eq!(week.open, Decimal::from(8));
        assert_eq!(week.volume, Decimal::from(20));
        assert_eq!(week.timestamp, ns(2024, 1, 12, 15, 0));
        let month = a.current("S", "1mon").unwrap();
        assert_eq!(month.open, Decimal::from(4));
        assert_eq!(month.volume, Decimal::from(40));
    }

    #[test]
    fn reseed_rebuilds_windows_from_ledger_and_tracked_days() {
        let mut a = resolved_agg(&[("1d", None), ("1w", None)], vec![], "S", AssetType::Stock);
        a.enable_seed_ledger();
        // 预热日线 01-02 ～ 01-04
        for d in [2, 3, 4] {
            let seed = a
                .normalize_daily_seed(&bar(ns(2024, 1, d, 15, 0), i64::from(d), "S"))
                .unwrap();
            a.record_seed(&seed);
            a.update_seed(&seed);
        }
        // 运行中: 01-05、01-08 的分钟线(账本接着记这两天)
        a.update(&bar(ns(2024, 1, 5, 9, 31), 50, "S"));
        a.update(&bar(ns(2024, 1, 5, 15, 0), 51, "S"));
        a.update(&bar(ns(2024, 1, 8, 9, 31), 80, "S"));
        // 历史整体替换: 新基础数据从 01-08 09:31 起
        a.discard_forming("S");
        let closed = a.reseed("S", ns(2024, 1, 8, 9, 31), ns(2024, 1, 8, 9, 31), None);
        let got: Vec<(Option<&str>, i64, Decimal)> = closed
            .iter()
            .map(|b| (b.freq.as_deref(), b.timestamp, b.close))
            .collect();
        assert_eq!(
            got,
            vec![
                (Some("1d"), ns(2024, 1, 2, 15, 0), Decimal::from(2)),
                (Some("1d"), ns(2024, 1, 3, 15, 0), Decimal::from(3)),
                (Some("1d"), ns(2024, 1, 4, 15, 0), Decimal::from(4)),
                (Some("1d"), ns(2024, 1, 5, 15, 0), Decimal::from(51)),
                (Some("1w"), ns(2024, 1, 5, 15, 0), Decimal::from(51)),
            ],
            "01-05 来自账本里由分钟线攒出的日线, 01-08 不早于新数据起点被丢弃"
        );
        assert_eq!(closed[3].volume, Decimal::from(20));
        // 没做过预热的品种不重建
        assert!(
            a.reseed("T", ns(2024, 1, 8, 9, 31), ns(2024, 1, 8, 9, 31), None)
                .is_empty()
        );
        // 重新拉取的日线整体换掉账本
        a.discard_forming("S");
        let fresh = vec![bar(ns(2024, 1, 5, 15, 0), 500, "S")];
        let closed = a.reseed(
            "S",
            ns(2024, 1, 8, 9, 31),
            ns(2024, 1, 8, 9, 31),
            Some(fresh),
        );
        assert_eq!(closed.len(), 2);
        assert_eq!(closed[0].close, Decimal::from(500));
    }

    #[test]
    fn seed_covers_first_base_day_when_base_starts_mid_day() {
        let mut a = resolved_agg(&[("1d", None), ("1h", None)], vec![], "S", AssetType::Stock);
        // 基础数据从 01-03 14:59 起、走到 01-04: 01-03 这一天以日线为准
        let first = ns(2024, 1, 3, 14, 59);
        let last = ns(2024, 1, 4, 9, 31);
        let mut closed = Vec::new();
        for d in [2, 3, 4] {
            let seed = a
                .normalize_daily_seed(&bar(ns(2024, 1, d, 15, 0), i64::from(d), "S"))
                .unwrap();
            if WindowAggregator::seed_admitted(&seed, first, Some(last)) {
                a.set_seed_floor("S", seed.timestamp);
                closed.extend(a.update_seed(&seed));
            }
        }
        let days: Vec<i64> = closed.iter().map(|b| b.timestamp).collect();
        assert_eq!(
            days,
            vec![ns(2024, 1, 2, 15, 0), ns(2024, 1, 3, 15, 0)],
            "01-04 未走完, 不采用它的日线"
        );
        // 01-03 的基础 bar 不再并入日线窗口, 但照常聚合小时线
        let mut later = Vec::new();
        later.extend(a.update(&bar(first, 30, "S")));
        later.extend(a.update(&bar(ns(2024, 1, 3, 15, 0), 31, "S")));
        later.extend(a.update(&bar(ns(2024, 1, 4, 9, 31), 40, "S")));
        later.extend(a.update(&bar(ns(2024, 1, 5, 9, 31), 50, "S")));
        let daily: Vec<(i64, Decimal)> = later
            .iter()
            .filter(|b| b.freq.as_deref() == Some("1d"))
            .map(|b| (b.timestamp, b.open))
            .collect();
        assert_eq!(daily, vec![(ns(2024, 1, 4, 15, 0), Decimal::from(40))]);
        assert!(later.iter().any(|b| b.freq.as_deref() == Some("1h")));
        // 基础数据没走完第一天: 那一天的日线不采用
        let seed = a
            .normalize_daily_seed(&bar(ns(2024, 1, 3, 15, 0), 3, "S"))
            .unwrap();
        assert!(!WindowAggregator::seed_admitted(&seed, first, Some(first)));
        assert!(!WindowAggregator::seed_admitted(&seed, first, None));
    }

    #[test]
    fn week_snapshot_restore_keeps_forming_window() {
        let mut a = resolved_agg(&[("1w", None)], vec![], "S", AssetType::Stock);
        feed_days(&mut a, "S", &[(2024, 1, 2), (2024, 1, 3)]);
        let snap = a.snapshot();
        let mut b = resolved_agg(&[("1w", None)], vec![], "S", AssetType::Stock);
        b.restore(snap);
        let closed = feed_days(&mut b, "S", &[(2024, 1, 4), (2024, 1, 5)]);
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0].volume, Decimal::from(40));
        assert_eq!(closed[0].open, Decimal::from(2));
    }

    #[test]
    fn five_minute_window_closes_immediately_when_base_known() {
        // 1min bar 打右缘: 09:31..09:35 五根 → 一根 5min, 标签 09:35, 在 09:35 那步闭合
        let mut a = agg(&[("5min", None)], Some(1));
        let mut out = Vec::new();
        for (i, m) in (31..=35).enumerate() {
            let closed = a.update(&bar(ns(2024, 1, 2, 9, m), 10 + i as i64, "X"));
            if m < 35 {
                assert!(closed.is_empty(), "minute {m} must not close");
            } else {
                out = closed;
            }
        }
        assert_eq!(out.len(), 1);
        let w = &out[0];
        assert_eq!(w.timestamp, ns(2024, 1, 2, 9, 35));
        assert_eq!(w.freq.as_deref(), Some("5min"));
        assert_eq!(w.open, Decimal::from(10));
        assert_eq!(w.high, Decimal::from(15));
        assert_eq!(w.low, Decimal::from(9));
        assert_eq!(w.close, Decimal::from(14));
        assert_eq!(w.volume, Decimal::from(50));
        assert!(w.extra.is_empty(), "extra 不聚合");
        assert!(a.current("X", "5min").is_none(), "闭合后不应残留在形成窗口");
    }

    #[test]
    fn deferred_close_when_base_unknown() {
        let mut a = agg(&[("5min", None)], None);
        for m in 31..=35 {
            assert!(a.update(&bar(ns(2024, 1, 2, 9, m), 10, "X")).is_empty());
        }
        // 09:36 落入下一窗口才闭合上一窗口
        let closed = a.update(&bar(ns(2024, 1, 2, 9, 36), 10, "X"));
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0].timestamp, ns(2024, 1, 2, 9, 35));
    }

    #[test]
    fn hour_and_day_labels() {
        let mut a = agg(&[("1h", None), ("1d", None)], Some(1));
        let mut hours = Vec::new();
        let mut days = Vec::new();
        for (h, m) in [(9, 31), (9, 59), (10, 0), (10, 30), (11, 0)] {
            for b in a.update(&bar(ns(2024, 1, 2, h, m), 10, "X")) {
                match b.freq.as_deref() {
                    Some("1h") => hours.push(b.timestamp),
                    Some("1d") => days.push(b.timestamp),
                    _ => panic!(),
                }
            }
        }
        assert_eq!(hours, vec![ns(2024, 1, 2, 10, 0), ns(2024, 1, 2, 11, 0)]);
        assert!(days.is_empty(), "日线未跨日不闭合");
        // 跨日: 日线标签 = 当日最后一根基础 bar 时间戳(11:00), 不是次日零点
        let closed = a.update(&bar(ns(2024, 1, 3, 9, 31), 10, "X"));
        let day = closed
            .iter()
            .find(|b| b.freq.as_deref() == Some("1d"))
            .unwrap();
        assert_eq!(day.timestamp, ns(2024, 1, 2, 11, 0));
    }

    #[test]
    fn day_closes_immediately_at_last_session_end_when_sessions_given() {
        let sessions = Some(vec![
            ("09:30".to_string(), "11:30".to_string()),
            ("13:00".to_string(), "15:00".to_string()),
        ]);
        let mut a = agg(&[("1d", sessions)], Some(1));
        assert!(a.update(&bar(ns(2024, 1, 2, 14, 59), 10, "X")).is_empty());
        let closed = a.update(&bar(ns(2024, 1, 2, 15, 0), 11, "X"));
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0].timestamp, ns(2024, 1, 2, 15, 0));
        assert_eq!(closed[0].close, Decimal::from(11));
    }

    #[test]
    fn session_windows_split_across_lunch_but_clock_only_merges() {
        let sessions = Some(vec![
            ("09:30".to_string(), "11:30".to_string()),
            ("13:00".to_string(), "15:00".to_string()),
        ]);
        // 11:29, 11:30 在上午段; 13:01 在下午段。用 4h 窗口(以本地零点为锚: 边界
        // 0/4/8/12/16/20)不行——12:00 本就是 4h 网格线, 11:29(→12:00)与 13:01
        // (→16:00)天然落在不同桶, 不管有没有 sessions 都会闭合, 测不出 sessions
        // 单独的分裂效果(已用脚本核实: ((41340+14399)//14400)*14400=43200=12:00,
        // ((46860+14399)//14400)*14400=57600=16:00, 二者不同)。改用 5h 窗口:
        // 边界 0/5/10/15/20 不含 12:00, 11:29 与 13:01 同属 ceil(5h)=15:00 桶
        // (((41340+17999)//18000)*18000=54000=15:00, ((46860+17999)//18000)*18000
        // =54000=15:00, 二者相同), 无 sessions 会合并; 有 sessions 则因跨时段
        // (上午段 idx0 → 下午段 idx1)在 13:01 处闭合上午窗口。
        let mut with = agg(&[("5h", sessions)], Some(1));
        with.update(&bar(ns(2024, 1, 2, 11, 29), 10, "X"));
        let closed = with.update(&bar(ns(2024, 1, 2, 13, 1), 20, "X"));
        assert_eq!(closed.len(), 1, "跨时段必须闭合");
        assert_eq!(closed[0].close, Decimal::from(10));

        let mut without = agg(&[("5h", None)], Some(1));
        without.update(&bar(ns(2024, 1, 2, 11, 29), 10, "X"));
        assert!(
            without
                .update(&bar(ns(2024, 1, 2, 13, 1), 20, "X"))
                .is_empty()
        );
    }

    #[test]
    fn flush_emits_all_partial_windows_sorted_by_period() {
        let mut a = agg(&[("1d", None), ("5min", None)], Some(1));
        a.update(&bar(ns(2024, 1, 2, 9, 31), 10, "X"));
        let out = a.flush();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].freq.as_deref(), Some("5min"));
        assert_eq!(out[1].freq.as_deref(), Some("1d"));
        assert!(a.flush().is_empty());
    }

    #[test]
    fn symbols_are_independent_and_symbol_filter_applies() {
        let mut a = WindowAggregator::with_clock(Some("Asia/Shanghai"), 28800);
        a.configure(
            vec![WindowSubscription::parse(Some("X".to_string()), "5min", None).unwrap()],
            Some(1),
        )
        .unwrap();
        for m in 31..=35 {
            a.update(&bar(ns(2024, 1, 2, 9, m), 10, "Y")); // 未订阅, 应忽略
            let closed = a.update(&bar(ns(2024, 1, 2, 9, m), 20, "X"));
            if m == 35 {
                assert_eq!(closed.len(), 1);
                assert_eq!(closed[0].symbol, "X");
            }
        }
        assert!(a.current("Y", "5min").is_none());
    }

    #[test]
    fn current_returns_partial_without_side_effects() {
        let mut a = agg(&[("5min", None)], Some(1));
        a.update(&bar(ns(2024, 1, 2, 9, 31), 10, "X"));
        a.update(&bar(ns(2024, 1, 2, 9, 32), 12, "X"));
        let cur = a.current("X", "5min").unwrap();
        assert_eq!(cur.timestamp, ns(2024, 1, 2, 9, 35));
        assert_eq!(cur.close, Decimal::from(12));
        assert_eq!(cur.freq.as_deref(), Some("5min"));
        assert!(a.current("X", "5min").is_some(), "current 不触发闭合");
    }

    #[test]
    fn snapshot_roundtrip_restores_partial_window() {
        let mut a = agg(&[("5min", None)], Some(1));
        a.update(&bar(ns(2024, 1, 2, 9, 31), 10, "X"));
        let snap = a.snapshot();
        let bytes = rmp_serde::to_vec(&snap).unwrap();
        let decoded: WindowAggregatorSnapshot = rmp_serde::from_slice(&bytes).unwrap();
        let mut b = agg(&[("5min", None)], Some(1));
        b.restore(decoded);
        let closed = b.update(&bar(ns(2024, 1, 2, 9, 35), 14, "X"));
        assert_eq!(closed.len(), 1);
        assert_eq!(
            closed[0].open,
            Decimal::from(10),
            "恢复的窗口应保留 09:31 的 open"
        );
    }

    #[test]
    fn configure_drops_states_of_unsubscribed_freqs_but_keeps_others() {
        let mut a = agg(&[("5min", None), ("1h", None)], Some(1));
        a.update(&bar(ns(2024, 1, 2, 9, 31), 10, "X"));
        a.configure(
            vec![WindowSubscription::parse(None, "1h", None).unwrap()],
            Some(1),
        )
        .unwrap();
        assert!(a.current("X", "5min").is_none());
        assert!(a.current("X", "1h").is_some());
    }

    #[test]
    fn utc_clock_changes_day_boundary() {
        // 北京 07:00 = UTC 前一日 23:00: 用 UTC 时钟时, 08:00 已跨 UTC 日
        let mut a = WindowAggregator::with_clock(Some("UTC"), 0);
        a.configure(
            vec![WindowSubscription::parse(None, "1d", None).unwrap()],
            Some(60),
        )
        .unwrap();
        assert!(a.update(&bar(ns(2024, 1, 2, 7, 0), 10, "X")).is_empty());
        let closed = a.update(&bar(ns(2024, 1, 2, 8, 0), 11, "X"));
        assert_eq!(closed.len(), 1, "UTC 日界在北京 08:00");
    }

    #[test]
    fn dst_gap_label_does_not_panic_and_lands_after_gap() {
        // 美东 2024-03-10 因夏令时"春季跳变", 当地 02:00-02:59:59 整体不存在
        // (01:59:59 EST 直接跳到 03:00:00 EDT)。1h 窗口在本地 01:59 输入后,
        // ceil 到的标签正是不存在的 02:00 —— 曾经会在这里 panic。
        let mut a = WindowAggregator::with_clock(Some("America/New_York"), 0);
        a.configure(
            vec![WindowSubscription::parse(None, "1h", None).unwrap()],
            Some(1),
        )
        .unwrap();
        let ts = chrono_tz::America::New_York
            .with_ymd_and_hms(2024, 3, 10, 1, 59, 0)
            .unwrap()
            .timestamp_nanos_opt()
            .unwrap();
        let closed = a.update(&bar(ts, 10, "X"));
        assert!(closed.is_empty(), "不应 panic, 且尚未闭合");
        let expected_label = chrono_tz::America::New_York
            .with_ymd_and_hms(2024, 3, 10, 3, 0, 0)
            .unwrap()
            .timestamp_nanos_opt()
            .unwrap();
        assert_eq!(
            a.current("X", "1h").unwrap().timestamp,
            expected_label,
            "缺口后应落在缺口结束的第一个合法瞬间(本地 03:00)"
        );
    }

    #[test]
    fn configure_rejects_overlapping_same_label_with_different_sessions() {
        let sessions = Some(vec![("09:30".to_string(), "11:30".to_string())]);
        let mut a = WindowAggregator::with_clock(Some("Asia/Shanghai"), 28800);
        let err = a
            .configure(
                vec![
                    WindowSubscription::parse(None, "5min", None).unwrap(),
                    WindowSubscription::parse(Some("X".to_string()), "5min", sessions).unwrap(),
                ],
                Some(1),
            )
            .unwrap_err();
        assert!(err.contains("5min"), "错误信息应指出冲突的 freq: {err}");
    }

    #[test]
    fn configure_collapses_identical_duplicates() {
        let mut a = agg(&[("5min", None), ("5min", None)], Some(1));
        assert_eq!(a.subscribed_freqs(), vec!["5min".to_string()]);
        let mut out = Vec::new();
        for m in 31..=35 {
            out = a.update(&bar(ns(2024, 1, 2, 9, m), 10, "X"));
        }
        assert_eq!(out.len(), 1, "重复订阅去重后只应闭合一根窗口 bar");
    }

    fn resolved_agg(
        subs: &[(&str, Option<Vec<(String, String)>>)],
        sessions: Vec<(&str, &str)>,
        symbol: &str,
        asset_type: AssetType,
    ) -> WindowAggregator {
        let mut a = agg(subs, Some(1));
        let clock = LocalClock::new(Some("Asia/Shanghai"), 28800);
        let sessions = sessions
            .into_iter()
            .map(|(k, t)| {
                (
                    k.to_string(),
                    crate::calendar::schedule::template(t).unwrap(),
                )
            })
            .collect();
        let resolver = SessionResolver::new(clock, None, sessions).unwrap();
        let mut types = HashMap::new();
        types.insert(symbol.to_string(), asset_type);
        a.set_resolver(Some(Arc::new(resolver)), types);
        a
    }

    #[test]
    fn stock_hour_window_clamps_at_lunch_and_closes_immediately() {
        let mut a = resolved_agg(&[("1h", None)], vec![], "S", AssetType::Stock);
        assert!(a.update(&bar(ns(2024, 1, 2, 11, 1), 10, "S")).is_empty());
        // 10:31～11:30 的窗口在 11:30 那根即时闭合, 不等午休后
        let closed = a.update(&bar(ns(2024, 1, 2, 11, 30), 11, "S"));
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0].timestamp, ns(2024, 1, 2, 11, 30));
        assert_eq!(closed[0].interval_start, Some(ns(2024, 1, 2, 10, 30)));
        // 下午块: 13:01 开新窗口, 起点为块起点 13:00
        assert!(a.update(&bar(ns(2024, 1, 2, 13, 1), 12, "S")).is_empty());
        let cur = a.current("S", "1h").unwrap();
        assert_eq!(cur.timestamp, ns(2024, 1, 2, 14, 0));
        assert_eq!(cur.interval_start, Some(ns(2024, 1, 2, 13, 0)));
    }

    /// 喂入 `times` (时, 分) 的 1 分钟 bar, 返回闭合窗口的 (标签, 起点, 量)。
    fn feed_minutes(
        a: &mut WindowAggregator,
        symbol: &str,
        times: &[(u32, u32)],
    ) -> Vec<(i64, Option<i64>, Decimal)> {
        let mut out = Vec::new();
        for &(h, m) in times {
            for b in a.update(&bar(ns(2024, 1, 2, h, m), 10, symbol)) {
                out.push((b.timestamp, b.interval_start, b.volume));
            }
        }
        out
    }

    #[test]
    fn stock_hour_windows_anchor_at_continuous_session_start() {
        // A 股 1h 从 09:30 / 13:00 起算: 10:30、11:30、14:00、15:00, 一天 4 根
        let mut a = resolved_agg(&[("1h", None)], vec![], "S", AssetType::Stock);
        let closed = feed_minutes(
            &mut a,
            "S",
            &[
                (9, 31),
                (10, 0),
                (10, 30),
                (10, 31),
                (11, 30),
                (13, 1),
                (14, 0),
                (14, 1),
                (15, 0),
            ],
        );
        let t = |h, m| ns(2024, 1, 2, h, m);
        assert_eq!(
            closed
                .iter()
                .map(|c| (c.0, c.1))
                .collect::<Vec<(i64, Option<i64>)>>(),
            vec![
                (t(10, 30), Some(t(9, 30))),
                (t(11, 30), Some(t(10, 30))),
                (t(14, 0), Some(t(13, 0))),
                (t(15, 0), Some(t(14, 0))),
            ]
        );
    }

    #[test]
    fn stock_opening_auction_bar_merges_into_first_window() {
        // 打在 09:30 的开盘集合竞价 bar 并入首个窗口, 不单独成一根 09:30 的窗口
        let mut a = resolved_agg(&[("5min", None)], vec![], "S", AssetType::Stock);
        let closed = feed_minutes(
            &mut a,
            "S",
            &[(9, 30), (9, 31), (9, 32), (9, 33), (9, 34), (9, 35)],
        );
        assert_eq!(
            closed,
            vec![(
                ns(2024, 1, 2, 9, 35),
                Some(ns(2024, 1, 2, 9, 30)),
                Decimal::from(60)
            )]
        );
    }

    #[test]
    fn futures_hour_windows_keep_clock_alignment() {
        // 期货时段表不按时段起点起算: 股指期货 1h 仍是 10:00、11:00、11:30
        let mut a = resolved_agg(
            &[("1h", None)],
            vec![("if", "CN_FUTURES_CFFEX_STOCK_INDEX_DAY")],
            "IF2401",
            AssetType::Futures,
        );
        let closed = feed_minutes(
            &mut a,
            "IF2401",
            &[(9, 31), (10, 0), (10, 1), (11, 0), (11, 1), (11, 30)],
        );
        let t = |h, m| ns(2024, 1, 2, h, m);
        assert_eq!(
            closed.iter().map(|c| c.0).collect::<Vec<i64>>(),
            vec![t(10, 0), t(11, 0), t(11, 30)]
        );
    }

    #[test]
    fn night_futures_windows_group_by_trading_day_across_midnight() {
        let mut a = resolved_agg(
            &[("1d", None), ("1h", None)],
            vec![("au", "CN_FUTURES_NIGHT_0230")],
            "au2406",
            AssetType::Futures,
        );
        // 周五日盘收盘: 日线(交易日 01-05)在 15:00 即时闭合
        let closed = a.update(&bar(ns(2024, 1, 5, 15, 0), 10, "au2406"));
        let day = closed
            .iter()
            .find(|b| b.freq.as_deref() == Some("1d"))
            .unwrap();
        assert_eq!(day.timestamp, ns(2024, 1, 5, 15, 0));
        assert_eq!(day.interval_start, Some(ns(2024, 1, 4, 15, 0)));
        // 周五夜盘跨午夜到周六 02:30: 同一块, 1h 窗口在 00:00 闭合, 不因换自然日断开
        a.update(&bar(ns(2024, 1, 5, 23, 30), 11, "au2406"));
        let closed = a.update(&bar(ns(2024, 1, 6, 0, 0), 12, "au2406"));
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0].freq.as_deref(), Some("1h"));
        a.update(&bar(ns(2024, 1, 6, 2, 30), 13, "au2406"));
        // 周一日盘: 与周五夜盘同属交易日 01-08, 日线不在此处闭合
        let closed = a.update(&bar(ns(2024, 1, 8, 9, 1), 14, "au2406"));
        assert!(closed.iter().all(|b| b.freq.as_deref() != Some("1d")));
        let closed = a.update(&bar(ns(2024, 1, 8, 15, 0), 15, "au2406"));
        let day = closed
            .iter()
            .find(|b| b.freq.as_deref() == Some("1d"))
            .unwrap();
        assert_eq!(day.timestamp, ns(2024, 1, 8, 15, 0));
        assert_eq!(day.interval_start, Some(ns(2024, 1, 5, 15, 0)));
        assert_eq!(day.open, Decimal::from(11), "开盘取周五夜盘第一根");
        assert_eq!(day.close, Decimal::from(15));
    }

    #[test]
    fn tick_synthesized_bar_closes_window_at_boundary() {
        // 旧口径（旧存档/外部数据）的终点戳 bar: ts = 边界 - 1ns, interval_start =
        // 起点 - 1ns; 基础周期未配置时也按 bar 区间即时闭合。
        let mut a = agg(&[("5min", None)], None);
        let mut synth = |m: u32| {
            let mut b = bar(ns(2024, 1, 2, 9, m) - 1, 10, "X");
            b.interval_start = Some(ns(2024, 1, 2, 9, m - 1) - 1);
            a.update(&b)
        };
        // synth(m) = 区间 [m-1, m) 的合成 bar; 09:30～09:35 窗口含 synth(31..=35)
        for m in 31..=34 {
            assert!(synth(m).is_empty(), "minute {m} must not close");
        }
        let closed = synth(35);
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0].timestamp, ns(2024, 1, 2, 9, 35));
        assert_eq!(closed[0].volume, Decimal::from(50));
    }

    #[test]
    fn right_closed_aggregator_bar_closes_window_at_boundary() {
        // BarAggregator 现行口径: 右闭区间 (S, E], ts = E(整分), interval_start = S;
        // bar_end 取 ts 本身, 窗口在边界即时闭合且不把 E 那根归入下一窗口。
        let mut a = agg(&[("5min", None)], None);
        let mut synth = |m: u32| {
            let mut b = bar(ns(2024, 1, 2, 9, m), 10, "X");
            b.interval_start = Some(ns(2024, 1, 2, 9, m - 1));
            a.update(&b)
        };
        for m in 31..=34 {
            assert!(synth(m).is_empty(), "minute {m} must not close");
        }
        let closed = synth(35);
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0].timestamp, ns(2024, 1, 2, 9, 35));
        assert_eq!(closed[0].interval_start, Some(ns(2024, 1, 2, 9, 30)));
        assert_eq!(closed[0].volume, Decimal::from(50));
        assert!(synth(36).is_empty(), "09:36 属于下一窗口");
    }

    #[test]
    fn manual_sessions_accept_cross_midnight_and_pick_last_session() {
        let sessions = vec![
            ("21:00".to_string(), "02:30".to_string()),
            ("09:00".to_string(), "10:15".to_string()),
            ("13:30".to_string(), "15:00".to_string()),
            ("10:30".to_string(), "11:30".to_string()),
        ];
        let sub = WindowSubscription::parse(None, "1d", Some(sessions)).unwrap();
        assert_eq!(sub.last_session, Some(2), "不跨午夜的段中结束最晚者");
        let err = WindowSubscription::parse(
            None,
            "1d",
            Some(vec![("09:00".to_string(), "09:00".to_string())]),
        )
        .unwrap_err();
        assert!(err.contains("长度为 0"), "{err}");
        let only_night = WindowSubscription::parse(
            None,
            "1d",
            Some(vec![("21:00".to_string(), "02:30".to_string())]),
        )
        .unwrap();
        assert_eq!(only_night.last_session, Some(0));
        // 跨午夜段: 00:30 归入前一日 21:00 起的那一段
        let local = NaiveDate::from_ymd_opt(2024, 1, 6)
            .unwrap()
            .and_hms_opt(0, 30, 0)
            .unwrap();
        let (idx, start, end) = sub.session_at(local).unwrap();
        assert_eq!(idx, 0);
        assert_eq!(start.date(), NaiveDate::from_ymd_opt(2024, 1, 5).unwrap());
        assert_eq!(end.date(), NaiveDate::from_ymd_opt(2024, 1, 6).unwrap());
    }

    #[test]
    fn legacy_snapshot_without_new_fields_restores_and_closes_on_key_change() {
        // 0.3.71 存档的窗口状态只有前 11 个字段(rmp_serde 按数组编码)
        #[derive(Serialize)]
        struct LegacyState {
            symbol: String,
            freq_label: String,
            label_ns: i64,
            session_key: Option<(NaiveDate, i32)>,
            local_date: NaiveDate,
            open: Decimal,
            high: Decimal,
            low: Decimal,
            close: Decimal,
            volume: Decimal,
        }
        #[derive(Serialize)]
        struct LegacySnapshot {
            states: Vec<LegacyState>,
        }
        let legacy = LegacySnapshot {
            states: vec![LegacyState {
                symbol: "S".to_string(),
                freq_label: "5min".to_string(),
                label_ns: ns(2024, 1, 2, 9, 35),
                session_key: None,
                local_date: NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(),
                open: Decimal::from(7),
                high: Decimal::from(8),
                low: Decimal::from(6),
                close: Decimal::from(7),
                volume: Decimal::from(10),
            }],
        };
        let bytes = rmp_serde::to_vec(&legacy).unwrap();
        let decoded: WindowAggregatorSnapshot = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(decoded.states[0].trading_day, None);
        assert_eq!(decoded.states[0].interval_start, None);
        let mut a = resolved_agg(&[("5min", None)], vec![], "S", AssetType::Stock);
        a.restore(decoded);
        // 新键为 (交易日, 块 0), 与旧键 None 不一致: 下一根 bar 到达时闭合旧窗口, 不报错
        let closed = a.update(&bar(ns(2024, 1, 2, 9, 33), 10, "S"));
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0].open, Decimal::from(7));
        assert_eq!(closed[0].timestamp, ns(2024, 1, 2, 9, 35));
        // 新窗口带新键, 快照往返保留新字段
        let snap = a.snapshot();
        assert_eq!(
            snap.states[0].trading_day,
            NaiveDate::from_ymd_opt(2024, 1, 2)
        );
        assert_eq!(snap.states[0].block_index, Some(0));
        assert_eq!(snap.states[0].interval_start, Some(ns(2024, 1, 2, 9, 30)));
    }

    #[test]
    fn all_cross_midnight_manual_daily_closes_at_segment_end_after_start_date() {
        // 只有夜盘一段: 交易日 01-08(周一)的夜盘从周五 21:00 到周六 02:30,
        // 闭合时刻按段起点日期换算为周六 02:30, 而不是交易日 D(周一)的 02:30。
        let night = Some(vec![("21:00".to_string(), "02:30".to_string())]);
        let mut a = resolved_agg(
            &[("1d", night)],
            vec![("au", "CN_FUTURES_NIGHT_0230")],
            "au2406",
            AssetType::Futures,
        );
        assert!(
            a.update(&bar(ns(2024, 1, 5, 21, 30), 10, "au2406"))
                .is_empty()
        );
        let closed = a.update(&bar(ns(2024, 1, 6, 2, 30), 11, "au2406"));
        assert_eq!(closed.len(), 1, "周六 02:30 夜盘结束即闭合");
        assert_eq!(closed[0].timestamp, ns(2024, 1, 8, 15, 0));
        assert_eq!(closed[0].close, Decimal::from(11));
    }

    #[test]
    fn always_open_daily_label_is_one_ns_before_next_midnight() {
        let mut a = WindowAggregator::with_clock(Some("America/New_York"), 0);
        a.configure(
            vec![WindowSubscription::parse(None, "1d", None).unwrap()],
            Some(1),
        )
        .unwrap();
        let clock = LocalClock::new(Some("America/New_York"), 0);
        let ny = |d: u32, h: u32, m: u32| {
            chrono_tz::America::New_York
                .with_ymd_and_hms(2024, 1, d, h, m, 0)
                .unwrap()
                .timestamp_nanos_opt()
                .unwrap()
        };
        let resolver = SessionResolver::new(
            clock,
            None,
            crate::calendar::resolver::effective_sessions(None, Some("America/New_York"), 0),
        )
        .unwrap();
        a.set_resolver(Some(Arc::new(resolver)), HashMap::new());
        assert!(a.update(&bar(ny(2, 15, 0), 10, "AAPL")).is_empty());
        // 00:00 那根 bar 的区间终点恰为收盘(次日 0 点): 按收盘判据即时闭合
        let closed = a.update(&bar(ny(3, 0, 0), 11, "AAPL"));
        assert_eq!(closed.len(), 1);
        assert_eq!(
            closed[0].timestamp,
            ny(3, 0, 0) - 1,
            "标签 = 01-02 23:59:59.999999999"
        );
        assert_eq!(closed[0].interval_start, Some(ny(2, 0, 0) - 1));
        assert_eq!(closed[0].close, Decimal::from(11));
    }

    #[test]
    fn out_of_block_bars_merge_with_same_label_in_block_window() {
        // 期货 rb2405 误用股票时段表: 09:01～09:15 落在块外(块 0 = 09:15 起), 按时钟
        // 标签出一根 09:30 窗口; 09:16～09:30 在块内连续竞价之前, 归首个窗口(10:00)。
        let mut a = resolved_agg(&[("30min", None)], vec![], "rb2405", AssetType::Stock);
        let mut out = Vec::new();
        for m in 1..=30 {
            out.extend(a.update(&bar(ns(2024, 1, 2, 9, m), 10, "rb2405")));
        }
        assert_eq!(out.len(), 1, "同标签不得出两根窗口: {out:?}");
        assert_eq!(out[0].timestamp, ns(2024, 1, 2, 9, 30));
        assert_eq!(out[0].volume, Decimal::from(150));
        let forming = a.current("rb2405", "30min").unwrap();
        assert_eq!(forming.timestamp, ns(2024, 1, 2, 10, 0));
        assert_eq!(forming.volume, Decimal::from(150));
        // 5min: 块外 09:05/09:10/09:15 各一根; 块内 09:16～09:30 都在形成中的 09:35 窗口
        let mut a = resolved_agg(&[("5min", None)], vec![], "rb2405", AssetType::Stock);
        let mut labels = Vec::new();
        for m in 1..=30 {
            labels.extend(
                a.update(&bar(ns(2024, 1, 2, 9, m), 10, "rb2405"))
                    .into_iter()
                    .map(|b| b.timestamp),
            );
        }
        let expected: Vec<i64> = (1..=3).map(|k| ns(2024, 1, 2, 9, 5 * k)).collect();
        assert_eq!(labels, expected);
        assert_eq!(
            a.current("rb2405", "5min").unwrap().timestamp,
            ns(2024, 1, 2, 9, 35)
        );
    }

    #[test]
    fn close_through_day_closes_only_ended_windows() {
        let mut a = resolved_agg(
            &[("5min", None), ("1d", None)],
            vec![("au", "CN_FUTURES_NIGHT_0230")],
            "au2406",
            AssetType::Futures,
        );
        // 交易日 01-05 止于 14:56(收盘 bar 缺失)
        a.update(&bar(ns(2024, 1, 5, 14, 56), 10, "au2406"));
        let day = NaiveDate::from_ymd_opt(2024, 1, 5).unwrap();
        let closed = a.close_through_day(day, ns(2024, 1, 5, 15, 0));
        let got: Vec<(Option<&str>, i64)> = closed
            .iter()
            .map(|b| (b.freq.as_deref(), b.timestamp))
            .collect();
        assert_eq!(
            got,
            vec![
                (Some("5min"), ns(2024, 1, 5, 15, 0)),
                (Some("1d"), ns(2024, 1, 5, 15, 0)),
            ]
        );
        assert!(a.flush().is_empty(), "已闭合的窗口不再由 flush 重复产出");
        // 下一交易日(01-08)的夜盘窗口不受 01-05 日终影响
        a.update(&bar(ns(2024, 1, 5, 21, 1), 11, "au2406"));
        assert!(a.close_through_day(day, ns(2024, 1, 5, 15, 0)).is_empty());
        assert!(a.current("au2406", "5min").is_some());
        assert!(a.current("au2406", "1d").is_some());
    }

    #[test]
    fn grace_bar_in_forced_day_joins_that_days_windows() {
        let mut a = resolved_agg(
            &[("5min", None), ("1d", None)],
            vec![],
            "S",
            AssetType::Stock,
        );
        let day = NaiveDate::from_ymd_opt(2024, 1, 2).unwrap();
        let close = ns(2024, 1, 2, 15, 0);
        assert!(a.update(&bar(ns(2024, 1, 2, 14, 58), 10, "S")).is_empty());
        // 实盘收盘宽限期内的 bar 由引擎指定归 01-02: 并入当日日线, 不开 01-03 的窗口
        let grace = bar(close + 30 * NS_PER_SEC, 12, "S");
        let closed = a.update_in_day(&grace, Some(day));
        assert!(closed.iter().all(|b| b.freq.as_deref() != Some("1d")));
        let daily = a.current("S", "1d").unwrap();
        assert_eq!(daily.volume, Decimal::from(20));
        assert_eq!(daily.close, Decimal::from(12));
        // 当日日终闭合全部归当日的窗口(含标签晚于收盘的日内窗口)
        let closed = a.close_through_day(day, close);
        let got: Vec<Option<&str>> = closed.iter().map(|b| b.freq.as_deref()).collect();
        assert_eq!(got, vec![Some("5min"), Some("1d")]);
        assert_eq!(closed[1].timestamp, close);
        assert_eq!(closed[1].volume, Decimal::from(20));
        assert!(a.flush().is_empty());
        // 不指定时按日历归下一交易日: 当日日线在这根 bar 处闭合
        let mut b = resolved_agg(&[("1d", None)], vec![], "S", AssetType::Stock);
        b.update(&bar(ns(2024, 1, 2, 14, 58), 10, "S"));
        let closed = b.update(&grace);
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0].volume, Decimal::from(10));
    }

    #[test]
    fn flush_order_is_deterministic_for_equal_periods() {
        let mut a = agg(&[("1h", None), ("60min", None)], Some(1));
        a.update(&bar(ns(2024, 1, 2, 9, 31), 10, "X"));
        let out_a = a.flush();
        let mut b = agg(&[("1h", None), ("60min", None)], Some(1));
        b.update(&bar(ns(2024, 1, 2, 9, 31), 10, "X"));
        let out_b = b.flush();
        let labels_a: Vec<&str> = out_a
            .iter()
            .map(|bar| bar.freq.as_deref().unwrap())
            .collect();
        let labels_b: Vec<&str> = out_b
            .iter()
            .map(|bar| bar.freq.as_deref().unwrap())
            .collect();
        assert_eq!(labels_a, labels_b, "相同周期数量下顺序必须确定");
        assert_eq!(
            labels_a,
            vec!["1h", "60min"],
            "按 freq_label 字典序 tie-break"
        );
    }
}
