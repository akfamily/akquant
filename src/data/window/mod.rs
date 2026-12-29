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

mod config;
mod placement;
mod update;

#[cfg(test)]
mod tests;
