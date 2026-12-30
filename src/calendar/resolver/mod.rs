//! 把时间点或 bar 区间解析为 (交易日, 时段)。

use super::clock::LocalClock;
use super::schedule::{
    Anchor, CustomSegment, FallbackCalendar, SessionSchedule, TEMPLATE_NAMES, schedule_from_custom,
    template,
};
use super::trading_calendar::{CalendarError, TradingCalendar};
use crate::model::{AssetType, TradingSession};
use chrono::{Duration, NaiveDate};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// 解析结果。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Resolution {
    pub trading_day: NaiveDate,
    pub session: TradingSession,
}

/// 交易块：交易日内首尾相接的非 `Break`/`Closed` 段合并成的连续交易区间 `[start, end)`
/// （UTC 纳秒）。`index` 为该交易日内按时间顺序的序号，从 0 起。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TradingBlock {
    pub trading_day: NaiveDate,
    pub index: usize,
    pub start: i64,
    pub end: i64,
    /// 块内第一个连续竞价段的起点；时段表不按时段起点起算 K 线时为 `None`。
    pub anchor: Option<i64>,
}

impl TradingBlock {
    /// 终点为 `end` 的数据（bar 的区间终点或 tick 时刻）所属 K 线的 `(终点, 起点)`。
    ///
    /// 桶从 [`Self::anchor`] 起每 `period_ns` 一个，右闭，末桶截到块结束；锚点之前的
    /// 数据（开盘集合竞价）归首桶。块没有锚点时返回 `None`，由调用方按本地时钟取整。
    pub fn bucket(&self, end: i64, period_ns: i64) -> Option<(i64, i64)> {
        let anchor = self.anchor?;
        let index = if end <= anchor {
            0
        } else {
            (end - anchor - 1).div_euclid(period_ns)
        };
        let start = anchor + index * period_ns;
        Some(((start + period_ns).min(self.end), start))
    }

    /// 时刻 `ts` 的 tick 所属 K 线的 `(终点, 起点)`, 同 [`Self::bucket`]; 例外: 周期
    /// 不超过 1 分钟时, 锚点之前的 tick（开盘集合竞价）单独成一根终点为锚点的 bar
    /// （与行情服务的 1 分钟线一致）。
    pub fn tick_bucket(&self, ts: i64, period_ns: i64) -> Option<(i64, i64)> {
        let anchor = self.anchor?;
        if ts <= anchor && period_ns <= NS_PER_MIN {
            return Some((anchor, self.start));
        }
        self.bucket(ts, period_ns)
    }
}

const NS_PER_MIN: i64 = 60 * 1_000_000_000;

/// 按绝对时间取整的右闭桶 `(终点, 起点)`: 终点为不小于 `ts` 的最小周期整数倍。
pub fn epoch_bucket(ts: i64, period_ns: i64) -> (i64, i64) {
    let end = ((ts - 1).div_euclid(period_ns) + 1) * period_ns;
    (end, end - period_ns)
}

/// 一个交易日展开成绝对时间（UTC 纳秒）后的时段。
#[derive(Debug)]
struct DayWindow {
    start: i64,
    end: i64,
    segments: Vec<(i64, i64, TradingSession)>,
    /// 锚定前一交易日的（夜盘）时段是否已展开。日历首日没有前一交易日时为 false，
    /// 此时 segments 只含锚定当日的时段。
    night_known: bool,
}

/// 交易日查找的最多迭代次数（按交易日计；正常 1-3 次即可命中）。
const MAX_DAY_STEPS: usize = 8;
/// 跨交易日的 bar（周线等）最多覆盖的交易日数。
const MAX_SPAN_DAYS: usize = 400;

/// 中国时区：按资产类型取默认时段表；其他时区默认全天连续（用户决定的规则 B）。
/// 与 Python ``rules.market.CHINA_MARKET_TIMEZONES`` 保持一致。
const CHINA_TZ_NAMES: &[&str] = &[
    "Asia/Shanghai",
    "Asia/Chongqing",
    "Asia/Chungking",
    "Asia/Harbin",
    "Asia/Urumqi",
    "PRC",
];

pub fn is_china_timezone(tz_name: Option<&str>, offset_secs: i32) -> bool {
    match tz_name {
        Some(name) => CHINA_TZ_NAMES
            .iter()
            .any(|n| n.eq_ignore_ascii_case(name.trim())),
        None => offset_secs == 8 * 3600,
    }
}

/// 规则 B：非中国时区且未给 "default" 时补 `default = ALWAYS_OPEN`。
pub fn effective_sessions(
    user: Option<Vec<(String, SessionSchedule)>>,
    tz_name: Option<&str>,
    offset_secs: i32,
) -> Vec<(String, SessionSchedule)> {
    let mut sessions = user.unwrap_or_default();
    let has_default = sessions
        .iter()
        .any(|(k, _)| k.trim().eq_ignore_ascii_case("default"));
    if !has_default && !is_china_timezone(tz_name, offset_secs) {
        sessions.push((
            "default".to_string(),
            template("ALWAYS_OPEN").expect("内置模板"),
        ));
    }
    sessions
}

/// `sessions` 的一项取值：内置模板名或自定义段序列。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionSpec {
    Template(String),
    Custom(Vec<CustomSegment>),
}

/// 把用户的 `sessions` 配置构造成时段表：键 `trim().lower()` 后不得为空或重复，
/// 模板名须为内置模板，自定义段序列按 [`schedule_from_custom`] 校验。
///
/// 返回的键已规范化；顺序按规范化键排序（结果与输入顺序无关）。
pub fn build_sessions(
    specs: Vec<(String, SessionSpec)>,
) -> Result<Vec<(String, SessionSchedule)>, String> {
    let mut specs = specs;
    specs.sort_by(|a, b| a.0.cmp(&b.0));
    let mut seen: HashMap<String, String> = HashMap::new();
    let mut out = Vec::with_capacity(specs.len());
    for (raw_key, spec) in specs {
        let key = raw_key.trim().to_ascii_lowercase();
        if key.is_empty() {
            return Err(format!(
                "sessions 的键不能为空（收到 {raw_key:?}）：键是代码前缀，如 \"rb\"、\"600\"，\
                 或 \"default\" 表示全局默认"
            ));
        }
        if let Some(prev) = seen.get(&key) {
            return Err(format!(
                "sessions 的键 {prev:?} 与 {raw_key:?} 去空格、转小写后重复，请只保留一个"
            ));
        }
        seen.insert(key.clone(), raw_key.clone());
        let schedule = match spec {
            SessionSpec::Template(name) => template(&name).ok_or_else(|| {
                format!(
                    "未知时段模板 {name:?}（键 {raw_key:?}），可选：{}",
                    TEMPLATE_NAMES.join(" / ")
                )
            })?,
            SessionSpec::Custom(segs) => schedule_from_custom(raw_key.trim(), &segs)?,
        };
        out.push((key, schedule));
    }
    Ok(out)
}

/// 时段优先级（多个时段并存时取最高者）。
pub(crate) fn rank(s: TradingSession) -> u8 {
    match s {
        TradingSession::Continuous => 7,
        TradingSession::ClosingAuction => 6,
        TradingSession::OpeningAuction => 5,
        TradingSession::AuctionHold => 4,
        TradingSession::Break => 3,
        TradingSession::PostClose => 2,
        TradingSession::Closed => 0,
    }
}

/// 按 (时段表指针, 日期) 索引的窗口缓存。
type WindowCache = HashMap<(usize, NaiveDate), Arc<DayWindow>>;
/// 按 (时段表指针, 日期) 索引的交易块缓存。
type BlockCache = HashMap<(usize, NaiveDate), Arc<Vec<TradingBlock>>>;
/// 按时刻解析的缓存：(时刻, [(时段表指针, 结果)])。
type InstantCache = (i64, Vec<(usize, Option<TradingSession>)>);

pub struct SessionResolver {
    clock: LocalClock,
    calendar: Option<TradingCalendar>,
    weekdays: TradingCalendar,
    all_days: TradingCalendar,
    explicit_default: Option<Arc<SessionSchedule>>,
    /// (小写前缀, 时段表)，按前缀长度降序。
    by_prefix: Vec<(String, Arc<SessionSchedule>)>,
    stock_default: Arc<SessionSchedule>,
    futures_default: Arc<SessionSchedule>,
    option_default: Arc<SessionSchedule>,
    always_open: Arc<SessionSchedule>,
    windows: Mutex<WindowCache>,
    /// 交易块缓存，键同 `windows`。
    blocks: Mutex<BlockCache>,
    /// 在用时段表（按 Arc 指针去重）；空表示未调用 set_active。
    active: Vec<Arc<SessionSchedule>>,
    /// 最近一次 set_active 的标的列表（映射变化时据此重算 `active`）。
    active_symbols: Vec<(String, Option<AssetType>)>,
    /// 已登记标的的资产类型（键 `trim().lower()`），来自 set_active。
    asset_types: HashMap<String, AssetType>,
    /// 期权 → 标的代码（键与值均 `trim().lower()`）；标的登记为期货时期权跟随标的的时段表。
    option_underlyings: HashMap<String, String>,
    /// 按时刻解析的缓存（见 [`Self::session_at_instant`]）：(时刻, [(时段表指针, 结果)])，
    /// 时刻变化时整体作废。
    instant_cache: Mutex<InstantCache>,
    /// 按时刻解析实际计算的次数（缓存未命中），供单测验证缓存。
    #[cfg(test)]
    instant_resolves: std::sync::atomic::AtomicUsize,
}

/// 复制配置与在用标的；缓存从空开始（缓存键含时段表指针，克隆体共享同一批 `Arc`
/// 时段表，重新计算的结果与原值一致）。
impl Clone for SessionResolver {
    fn clone(&self) -> Self {
        Self {
            clock: self.clock.clone(),
            calendar: self.calendar.clone(),
            weekdays: self.weekdays.clone(),
            all_days: self.all_days.clone(),
            explicit_default: self.explicit_default.clone(),
            by_prefix: self.by_prefix.clone(),
            stock_default: self.stock_default.clone(),
            futures_default: self.futures_default.clone(),
            option_default: self.option_default.clone(),
            always_open: self.always_open.clone(),
            windows: Mutex::new(HashMap::new()),
            blocks: Mutex::new(HashMap::new()),
            active: self.active.clone(),
            active_symbols: self.active_symbols.clone(),
            asset_types: self.asset_types.clone(),
            option_underlyings: self.option_underlyings.clone(),
            instant_cache: Mutex::new((i64::MIN, Vec::new())),
            #[cfg(test)]
            instant_resolves: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

mod blocks;
mod calendar;
mod instant;

#[cfg(test)]
mod tests;
