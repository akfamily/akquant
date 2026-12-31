use crate::account::{AccountMetrics, calculate_account_metrics};
#[cfg(test)]
use chrono::NaiveTime;
use chrono::{DateTime, NaiveDate, TimeZone, Timelike, Utc};
use chrono_tz::Tz;
use indicatif::ProgressBar;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3_stub_gen::derive::*;
use rust_decimal::prelude::*;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use uuid::Uuid;

// use crate::analysis::{BacktestResult, PositionSnapshot};
use crate::clock::Clock;
use crate::context::ContextHandle;
use crate::context::ExpiryEvent;
use crate::event::Event;
use crate::event_manager::EventManager;
use crate::execution::{ExecutionClient, SimulatedExecutionClient};
use crate::history::HistoryBuffer;
use crate::market::corporate_action::CorporateActionManager;
use crate::market::manager::MarketManager;
use crate::model::{Bar, ExecutionPolicyCore, Instrument, Order, OrderSide, Timer, Trade};
use crate::pipeline::PipelineRunner;
use crate::pipeline::stages::{
    ChannelProcessor, CleanupProcessor, DataProcessor, ExecutionPhase, ExecutionProcessor,
    StatisticsProcessor, StrategyProcessor,
};
use crate::risk::RiskManager;
use crate::settlement::SettlementManager;
use crate::statistics::StatisticsManager;

use super::state::SharedState;
use super::strategy_handler::{StrategyCallback, StrategyHandle};

/// 一次时段解析的结果跨度：`(区间起点, 区间终点, 时段)`（UTC 纳秒）。
pub(crate) type SessionSpan = (i64, i64, crate::model::TradingSession);

/// 跨多段区间解析缓存的键：`(时段表指针, 区间起点, 时刻)`。
pub(crate) type IntervalSessionKey = (usize, Option<i64>, i64);

/// 策略回调返回的 OCO 组：`(组 ID, 订单 A ID, 订单 B ID)`。
pub type OcoGroupSpec = (String, String, String);

/// 策略回调返回的 bracket 计划：
/// `(入场订单 ID, 止损触发价, 止盈价, 有效期, 止损标签, 止盈标签)`。
pub type BracketPlanSpec = (
    String,
    Option<f64>,
    Option<f64>,
    Option<crate::model::TimeInForce>,
    Option<String>,
    Option<String>,
);

/// “行情落在闭市时段”逐品种告警的全局上限；超出的品种在回测结束时汇总一条。
pub(crate) const CLOSED_SESSION_WARN_LIMIT: usize = 20;

/// 行情源交易日与推算交易日相差超过该天数时视为行情源异常，不修正缺省日历。
pub(crate) const SOURCE_TRADING_DAY_MAX_GAP_DAYS: i64 = 31;

/// 用户配置的交易时段表与交易日历（`configure_sessions` 写入，随存档保存）。
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SessionConfig {
    /// 模板项：(键, 模板名)。
    pub sessions: Option<Vec<(String, String)>>,
    pub trading_calendar: Option<Vec<NaiveDate>>,
    /// 自定义时段表项：(键, 段序列)。存档字段只能追加在末尾：旧存档缺此项时为 None。
    #[serde(default)]
    pub custom_sessions: Option<Vec<(String, Vec<crate::calendar::schedule::CustomSegment>)>>,
    /// 缺省日历（未传 `trading_calendar`）的修正量：实盘来自行情源交易日（见
    /// `Engine::apply_source_trading_day`），回测来自数据里出现过行情的日期（见
    /// `Engine::set_calendar_adjustments`）。存档字段只能追加在末尾：旧存档缺此项时为空。
    #[serde(default)]
    pub calendar_overrides: crate::calendar::trading_calendar::CalendarOverrides,
}

/// 实盘启动时，内置交易所日历剩余覆盖天数不足该值即告警。
pub(crate) const BUILTIN_CALENDAR_WARN_DAYS: i64 = 30;

/// 内置交易所日历（覆盖到 `last`）在 `today` 是否需要到期告警；需要时返回告警文本。
pub(crate) fn builtin_calendar_expiry_warning(today: NaiveDate, last: NaiveDate) -> Option<String> {
    let left = (last - today).num_days();
    if left >= BUILTIN_CALENDAR_WARN_DAYS {
        return None;
    }
    let state = if left < 0 {
        "已过期".to_string()
    } else {
        format!("还剩 {left} 天")
    };
    Some(format!(
        "内置交易所日历只覆盖到 {last}（{state}），之后的日期按工作日推算，节假日会被当作交易日（照常开日、结算并触发 on_pre_open / on_before_trading / on_after_trading 等钩子）。请升级 AKQuant（每年随交易所公布的休市安排更新），或用 trading_calendar= 传入交易所日历，如 ak.tool_trade_date_hist_sina()[\"trade_date\"]（AKShare）"
    ))
}

impl SessionConfig {
    /// 合并模板项与自定义项；两者都未配置时为 None。
    pub(crate) fn session_specs(
        &self,
    ) -> Option<Vec<(String, crate::calendar::resolver::SessionSpec)>> {
        use crate::calendar::resolver::SessionSpec;
        if self.sessions.is_none() && self.custom_sessions.is_none() {
            return None;
        }
        let mut specs: Vec<(String, SessionSpec)> = Vec::new();
        for (k, name) in self.sessions.iter().flatten() {
            specs.push((k.clone(), SessionSpec::Template(name.clone())));
        }
        for (k, segs) in self.custom_sessions.iter().flatten() {
            specs.push((k.clone(), SessionSpec::Custom(segs.clone())));
        }
        Some(specs)
    }
}

#[derive(Debug, Clone)]
pub struct StrategySlot {
    pub(crate) strategy_id: String,
}

/// 各交易日生命周期钩子是否有策略重写（见 `Engine::lifecycle_hooks_dispatch`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LifecycleHooksDispatch {
    pub(crate) pre_open: bool,
    pub(crate) before_trading: bool,
    pub(crate) after_trading: bool,
}

impl Default for LifecycleHooksDispatch {
    /// 直接驱动引擎（不经框架入口）时全部派发。
    fn default() -> Self {
        Self {
            pre_open: true,
            before_trading: true,
            after_trading: true,
        }
    }
}

/// `ts` 是否在交易日 `day`（会话收盘 `close`）的收盘宽限内：`close < ts <= close +
/// delay_ns`，且早于下一交易日的首段起点（全天连续时段表收盘即次日 0 点，其后的
/// 时刻已属下一交易日）。下一交易日取不到（日历到尽头）时只看前一条件。
pub(crate) fn in_close_grace(
    resolver: &crate::calendar::resolver::SessionResolver,
    day: NaiveDate,
    close: i64,
    ts: i64,
    delay_ns: i64,
) -> bool {
    if ts <= close || ts > close.saturating_add(delay_ns) {
        return false;
    }
    match resolver
        .next_session_day(day)
        .and_then(|next| resolver.session_day_first_start(next))
    {
        Ok(start) => ts < start,
        Err(_) => true,
    }
}

/// replay 数据结束收尾状态（见 `Engine::live_replay_close`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LiveReplayClose {
    /// 最后一个回放事件所属交易日（需在结束前结算的交易日）。
    pub(crate) day: NaiveDate,
    /// 最后一个回放事件的时间戳（纳秒）。
    pub(crate) last_event_ns: i64,
    /// 是否已取到时间戳不早于 `last_event_ns` 的行情事件。
    pub(crate) last_event_seen: bool,
    /// 最后事件处理完、行情已取空后的墙钟等待截止时刻（纳秒）。
    pub(crate) deadline_ns: Option<i64>,
    /// `day` 已结算（含派发 on_after_trading），下一轮主循环结束会话。
    pub(crate) settled: bool,
}

impl LiveReplayClose {
    /// 最后事件处理完后等待该日结算的墙钟上限（5 秒）。
    pub(crate) const WAIT_NS: i64 = 5_000_000_000;

    pub(crate) fn new(day: NaiveDate, last_event_ns: i64) -> Self {
        Self {
            day,
            last_event_ns,
            last_event_seen: false,
            deadline_ns: None,
            settled: false,
        }
    }
}

/// 主回测引擎.
///
/// :ivar feed: 数据源
/// :ivar portfolio: 投资组合
/// :ivar orders: 订单列表
/// :ivar trades: 成交列表
#[cfg_attr(feature = "python", gen_stub_pyclass)]
#[cfg_attr(feature = "python", pyclass)]
pub struct Engine {
    pub(crate) state: SharedState,
    /// 每 bar 交给 StrategyContext 的价格表。用 Arc<RwLock<..>> 而非每 bar
    /// 克隆:该表从不暴露给 Python(无 getter,Python 侧另有 strategy._last_prices),
    /// 消费者仅在回调期间做键查找,故共享活视图与逐 bar 快照取值等价。
    ///
    /// 锁纪律(真实机制,而非"guard 不跨 Python"这种过于乐观的表述):
    /// 读锁**确实会**跨越到 Python 里去——`pipeline/stages/{channel,execution,
    /// data}.rs` 里构造 EngineContext 时持有的读锁,会经
    /// `execution_model.on_event` / `finalize_timestamp` 一路调进
    /// `SimulatedExecutionClient` 再到用户通过 `register_custom_matcher`
    /// 注册的自定义撮合器(`PyExecutionMatcher::match_order` 内部
    /// `Python::attach` + `call_method1`),届时读锁是跨 Python 调用存活的。
    /// 真正兜底的是:写锁只有 3 处(本文件 Bar/Tick 分支的 get-or-insert 快
    /// 路径、python.rs 快照恢复),而这 3 处全部要求 `&mut Engine`——
    /// `run(&mut self, ...)` 执行期间 Engine 的 PyCell 处于可变借用中,任何
    /// 从自定义撮合器的 Python 代码再入 Engine 的 pymethod 都会触发
    /// `PyBorrowMutError` 而不是被挂起,所以今天不会死锁。这条防线依赖
    /// **不存在任何 `&self` 可达的 Python API 会去拿写锁**——`StrategyContext`
    /// 目前也只有读路径(`get_buying_power`),同线程嵌套读在无写者排队时
    /// 是安全的。一旦未来出现"以 `&self` 暴露、内部却写 last_prices"的
    /// pymethod,或 StrategyContext 长出写路径,或撮合器路径上加了
    /// `py.detach()`/`allow_threads`,这条防线就会失效并造成永久死锁
    /// (std 的 RwLock 写锁请求会排队等待,不可重入)。
    pub(crate) last_prices: Arc<RwLock<HashMap<String, Decimal>>>,
    /// `last_prices` 的修订号: **每个写 `last_prices` 的地方都要 `bump`**, 账户指标
    /// 缓存([`AccountMetricsMemo`])靠它判断价格表有没有变。漏掉一处, 缓存就会
    /// 返回旧价格下的权益。
    pub(crate) prices_revision: crate::revision::Revision,
    /// 最近一次算出的账户指标及其输入, 见 [`AccountMetricsMemo`]。
    pub(crate) account_metrics_memo: Option<AccountMetricsMemo>,
    /// 只在 `run()` 驱动管线期间为 true: 期间合约表、风控配置不会变(改它们的
    /// pymethod 都要 `&mut Engine`, 而 `run()` 占着这个借用), 账户指标缓存才成立。
    pub(crate) account_metrics_memo_enabled: bool,
    /// 上一次建好的持仓均价表及其输入, 见 [`EntryPriceTable`]。
    pub(crate) entry_price_table: Option<EntryPriceTable>,
    /// 合约表的共享快照, 只在 `run()` 驱动管线期间存在(与
    /// `account_metrics_memo_enabled` 同进同出)。期间合约表不变, 上下文可以拿它在
    /// 回调里按需计算(冻结资金), 不必每根 bar 复制合约表。
    pub(crate) run_instruments: Option<Arc<HashMap<String, Instrument>>>,
    pub(crate) instruments: HashMap<String, Instrument>,
    /// 会话级时段解析器；`run()` 开始时按 `session_config` 与时区构造（见
    /// [`Engine::ensure_session_resolver`]），配置或时区变化时置 `None` 以便重建。
    /// 包在 `Arc` 里供 `StrategyContext` 廉价共享（解析器内部缓存用 `Mutex`）。
    pub(crate) session_resolver: Option<Arc<crate::calendar::resolver::SessionResolver>>,
    /// 当前所处的会话交易日（最近一个已开日的交易日）。
    pub(crate) current_trading_day: Option<NaiveDate>,
    /// `current_trading_day` 覆盖的时间区间 `(上一交易日收盘, 本交易日收盘]`（纳秒）。
    pub(crate) current_day_span: Option<(i64, i64)>,
    /// 本次运行实际开过的交易日及其收盘时刻 `(交易日, 收盘纳秒)`，按开日顺序追加。
    /// 日收益/日权益按它把权益点归入交易日（夜盘点属下一交易日）；不入存档，
    /// 续跑结果只覆盖续跑段开过（含续跑时重建跨度）的交易日。
    pub(crate) trading_day_ends: Vec<(NaiveDate, i64)>,
    /// 最近一个已完成日终结算的交易日。
    pub(crate) last_settled_trading_day: Option<NaiveDate>,
    /// 当前交易日最后一个已处理行情事件的时间戳（Day 单豁免判据）。
    pub(crate) last_event_ts_in_day: Option<i64>,
    /// 已登记收盘定时器的交易日（避免重复登记）。
    pub(crate) scheduled_day_close: Option<NaiveDate>,
    /// 已排程生命周期定时器（pre_open / before_trading）的最晚交易日（避免重复排程；
    /// 不入存档，续跑时 `run()` 按存档时刻重新排程并跳过已过时刻）。
    pub(crate) lifecycle_scheduled_for: Option<NaiveDate>,
    /// 实盘生命周期串联因交易日历到尽头失败时是否已告警（只告警一次）。
    pub(crate) lifecycle_chain_warned: bool,
    /// 实盘日终结算定时器相对会话收盘的宽限（纳秒），默认
    /// [`LIVE_DAY_CLOSE_GRACE_NS`](crate::model::timer::LIVE_DAY_CLOSE_GRACE_NS)。
    /// 运行参数：由 `run_live(day_close_delay=)` 在 `run()` 之前经
    /// `_set_live_day_close_delay_ns` 每次下发，不入存档；回测不用它（收盘 + 1ns）。
    pub(crate) live_day_close_delay_ns: i64,
    /// 实盘收盘宽限期内首个归当日的行情到达前的最新价 `(交易日, 价格表)`：该日结算
    /// （到期、日终、收盘快照）按它计价，结算价仍为收盘时刻（不晚于收盘）的最新价，
    /// 不含宽限期内的行情（见 [`Engine::live_grace_day`]）。通过校验的收盘钳制 bar
    /// 到达时也会建立并写入其收盘价标记；宽限期内没有行情时由实盘结算按当时最新价
    /// 补建。结算后保留到下一交易日，供结果期末点计价
    /// （[`Engine::terminal_result_point`]）。运行状态，不入存档。
    pub(crate) day_close_prices: Option<(NaiveDate, HashMap<String, Decimal>)>,
    /// 实盘生命周期锚点（纳秒）：replay 回放历史行情时由 runner 按首个回放事件
    /// （首个事件 - 1ns）经 `_set_live_lifecycle_anchor` 下发；`run()` 用
    /// `min(墙钟, 锚点)` 代替墙钟排程生命周期，且锚点所属交易日早于锚点的时点照常
    /// 登记（首个事件之前触发该日 pre_open / before_trading，同回测）。真实实盘不设。
    /// 运行参数，不入存档。
    pub(crate) live_lifecycle_anchor_ns: Option<i64>,
    /// replay 数据结束时的收尾状态（`_set_live_replay_end` 判定最后事件已到所属
    /// 交易日收盘时才设）：最后事件处理完后等该日收盘定时器结算并派发
    /// on_after_trading 再结束会话；等待超过
    /// [`LiveReplayClose::WAIT_NS`] 告警并结束。运行参数，不入存档。
    pub(crate) live_replay_close: Option<LiveReplayClose>,
    /// 行情源交易日与引擎推算不一致时已告警过的 (推算 C, 行情源 H)，每对只告警一次。
    /// 运行状态，不入存档。
    pub(crate) source_trading_day_warned: HashSet<(NaiveDate, NaiveDate)>,
    /// 缺省日历已按回测数据修正（见 `set_calendar_adjustments`）：不再发缺省日历告警。
    /// 运行状态，不入存档。
    pub(crate) calendar_from_data: bool,
    /// 当前行情事件是通过结构校验的聚合器收盘钳制 bar 时，其收盘价标记
    /// （`extra["__akq_close_price"]`，见数据阶段 `check_close_marker`）；否则为 `None`。
    /// 数据阶段每个行情事件重置，统计阶段据此按结算价快照记权益点。运行状态，不入存档。
    pub(crate) trusted_close_marker: Option<Decimal>,
    /// 当前行情事件（实盘）归属的交易日已经结算（晚到的收盘前行情）：不再写结算价
    /// 快照、不记权益点。数据阶段每个行情事件重置。运行状态，不入存档。
    pub(crate) current_event_day_settled: bool,
    /// 收盘价标记被忽略时已告警过的 (品种, 原因)，每对只告警一次。运行状态，不入存档。
    pub(crate) close_marker_warned: HashSet<(String, &'static str)>,
    /// 各生命周期钩子（on_pre_open / on_before_trading / on_after_trading）是否有策略
    /// （含槽位）重写，由 Python 在 run 开始时经 `set_lifecycle_hooks_dispatch` 告知
    /// （直接驱动引擎时缺省全为真）。未重写的盘前/开始交易事件只在引擎内消费（实盘
    /// 串联仍依赖开始交易），不派发给策略；收盘后事件未重写时只在有过期单或到期事件
    /// 要送达时派发。
    pub(crate) lifecycle_hooks_dispatch: LifecycleHooksDispatch,
    /// 公司行动已处理到的日期(含)。开日时处理 (该日期, 当日交易日] 内的全部行动。
    pub(crate) last_corp_action_date: Option<NaiveDate>,
    pub(crate) market_manager: MarketManager,
    pub(crate) corporate_action_manager: CorporateActionManager,
    pub(crate) execution_model: Box<dyn ExecutionClient>,
    pub(crate) execution_policy_core_state: ExecutionPolicyCore,
    pub(crate) clock: Clock,
    pub(crate) timers: BinaryHeap<Timer>, // Min-Heap via Timer's Ord implementation
    /// 当前时间片各品种的时段（行情事件按 bar 区间解析）；时间戳推进时清空。
    /// 修改走 `Arc::make_mut`；`StrategyContext` 只持 `Weak`，不会迫使逐事件复制整表。
    pub(crate) slice_sessions: Arc<HashMap<String, crate::model::TradingSession>>,
    /// 各品种最近一次解析所在的时段区间 `[start, end)` 与时段（`event_session` 缓存）；
    /// 解析器重建时清空。
    pub(crate) session_span_cache: HashMap<String, SessionSpan>,
    /// 跨多段区间的解析缓存：最近一次 ((时段表指针, interval_start, ts), 时段)；
    /// 时段表指针来自当前解析器，解析器重建时清空。
    pub(crate) last_interval_session: Option<(IntervalSessionKey, crate::model::TradingSession)>,
    /// 在非连续竞价时段创建的在途订单 → 创建时间片的品种时段（日终 Day 单豁免用；
    /// 日终结算后只保留仍在途的订单）。
    pub(crate) order_creation_sessions: HashMap<String, crate::model::TradingSession>,
    /// 出现过“行情落在闭市时段”的品种。每个品种最多告警一次，全局最多
    /// [`CLOSED_SESSION_WARN_LIMIT`] 条，其余在回测结束时汇总一条。
    pub(crate) closed_session_warned: HashSet<String>,
    /// 落在闭市时段的行情事件总数（回测结束汇总用）。
    pub(crate) closed_session_event_count: u64,
    pub risk_manager: RiskManager,
    pub(crate) timezone_offset: i32,
    pub(crate) timezone_name: Option<String>,
    /// 年化天数因子。传统市场 252，数字货币 24/7 用 365。
    pub(crate) days_per_year: f64,
    /// 年化无风险利率，默认 0.0。
    pub(crate) risk_free_rate: f64,
    pub(crate) history_buffer: Arc<RwLock<HistoryBuffer>>,
    /// 多周期窗口聚合器(策略 subscribe_bars 声明的订阅), 见 src/data/window.rs。
    /// 与 history_buffer 同样以 Arc<RwLock> 共享给 StrategyContext(供 current_window
    /// 在回调里读), 引擎自身只在数据阶段/预加载/收尾/时区 setter 拿写锁。
    pub(crate) window_aggregator: Arc<RwLock<crate::data::WindowAggregator>>,
    /// 本时间步闭合、尚未派发给策略的窗口 bar。DataProcessor 写入, StrategyProcessor
    /// 在基础事件回调之后取走派发。
    pub(crate) pending_window_bars: Vec<Bar>,
    /// 策略回调撤的、引擎此刻还不认识的订单号(见 [`Engine::request_strategy_cancel`])。
    ///
    /// 回测下单经事件队列送达, 要到回调之后的 `ChannelProcessor` 过完风控才登记为
    /// 挂单; 同一次回调里撤这张单时它还在队列里。这里先记下, 由 `ChannelProcessor`
    /// 在订单通过风控时立即撤掉、被风控拒掉时静默作罢、事件处理完仍不认识时按原样
    /// 告警并清空。每次策略回调之后紧跟一个 `ChannelProcessor`, 因此它只在一步之内
    /// 存在, 步与步之间恒为空, 不进存档。
    pub(crate) deferred_cancels: HashSet<String>,
    pub(crate) initial_cash: Decimal,
    pub active_start_time_ns: Option<i64>,
    // Components
    pub(crate) event_manager: EventManager,
    pub(crate) statistics_manager: StatisticsManager,
    pub(crate) settlement_manager: SettlementManager,
    // Pipeline state
    pub(crate) current_event: Option<Event>,
    pub(crate) bar_count: usize,
    /// 用户显式传入 `symbols` 时的标的白名单。
    ///
    /// 三态语义（不能用空集合兼表「不过滤」）:
    /// - `None` = 未设置 ⇒ 放行全部（不传 `symbols` 时的现有行为）
    /// - `Some(非空)` = 只放行集合内的标的
    /// - `Some(空)` 不应出现: Python 侧在参数解析阶段即拒绝空 `symbols`,
    ///   FFI setter 亦把空列表折叠成 `None`, 避免静默跑出零事件回测。
    pub(crate) symbol_whitelist: Option<std::collections::HashSet<String>>,
    /// 回测用 K 线模拟 tick: 数据阶段在每根 K 线之前排出四个模拟 tick。打开时
    /// 行情源里不允许有真实 tick, 于是"当前事件是 tick"即"当前事件是模拟 tick"
    /// (见 [`Engine::on_simulated_tick`])。不进存档。
    pub(crate) simulate_ticks: bool,
    /// 当前交易日内创建的订单遇到零量 bar 不拒单, 留到该标的下一根有量的 bar 撮合;
    /// 更早交易日留下的订单照旧拒单。缺省关闭, 零量 bar 一律按停牌拒单。不进存档。
    pub(crate) keep_orders_on_zero_volume: bool,
    /// simulate_ticks: 在模拟 tick 上创建、终态尚未派发给策略的订单(tick 通道里
    /// 未了结的事)。为空时模拟 tick 步不派发订单回调(spec S8, 见
    /// [`Engine::hold_order_events_on_step`])。不进存档。
    pub(crate) sim_tick_open_orders: HashSet<String>,
    /// 因不在 `symbol_whitelist` 内而被 `pipeline/stages/data.rs` 丢弃的事件数.
    ///
    /// 只计数、不逐事件打日志(那会淹没输出) —— 由 `Engine::run` 在会话结束时
    /// 汇总报一条 `log::info!`, 让白名单丢事件不再是完全静默的。
    pub(crate) whitelist_filtered_event_count: u64,
    pub(crate) progress_total_steps: usize,
    pub(crate) progress_bar: Option<ProgressBar>,
    /// 各槽位持有的策略上下文句柄（Python 侧 `PyStrategyContext` 包装同一个 Arc，
    /// 由 `PyStrategy` 按句柄地址缓存）。
    pub(crate) strategy_contexts: Vec<Option<ContextHandle>>,
    /// 各槽位绑定的策略; `None` 表示该槽位用 `run()` 传入的主策略。
    pub(crate) strategy_slot_strategies: Vec<Option<StrategyHandle>>,
    pub(crate) strategy_slots: Vec<StrategySlot>,
    /// 各策略槽的订单账本(按槽位策略 id), 与该槽的上下文共享同一个 Arc;
    /// 随存档保存(见 `crate::order_ledger`)。
    pub(crate) order_ledgers: HashMap<String, Arc<Mutex<crate::order_ledger::OrderLedger>>>,
    pub(crate) active_strategy_slot: usize,
    pub(crate) default_strategy_id: Option<String>,
    /// 已告警过的“所属策略不在任何槽位”的定时器 owner(每个 owner 只告警一次)。
    pub(crate) warned_orphan_timer_owners: HashSet<String>,
    pub(crate) strategy_priorities: HashMap<String, i32>,
    pub(crate) strategy_risk_budget_limits: HashMap<String, Decimal>,
    pub(crate) portfolio_risk_budget_limit: Option<Decimal>,
    pub(crate) strategy_risk_budget_used: HashMap<String, Decimal>,
    pub(crate) portfolio_risk_budget_used: Decimal,
    pub(crate) risk_budget_mode: String,
    pub(crate) risk_budget_reset_daily: bool,
    /// 实时会话的墙钟截止时刻(纳秒, UTC epoch)。到点则主循环自行结束。
    ///
    /// 存在的原因: live 循环在行情通道空时会一直 `FeedAction::Wait`, 而
    /// `duration` 此前是靠 patch `on_bar`/`on_tick` 抛 `KeyboardInterrupt` 实现的
    /// —— 行情一停就再也不被调用, 于是会话挂死。把时限下沉到等待循环本身才是
    /// 真正的墙钟兜底(见 512f74ed:docs/zh/meta/signal-ingestion-rfc.md 4.6)。
    pub(crate) session_deadline_ns: Option<i64>,
    /// 可编程停止标志(`run_live(stop_flag=...)` / `Engine.set_stop_flag`)。
    ///
    /// 与 `session_deadline_ns` 同理下沉到行情等待之前检查: 置位后会话按正常
    /// 收尾路径结束, 不依赖下一个行情事件。`None` 表示不启用, 行为与之前一致。
    pub(crate) stop_flag: Option<Arc<AtomicBool>>,
    pub(crate) risk_budget_usage_day: Option<NaiveDate>,
    pub(crate) strategy_max_order_value_limits: HashMap<String, Decimal>,
    pub(crate) strategy_max_order_size_limits: HashMap<String, Decimal>,
    pub(crate) strategy_max_position_size_limits: HashMap<String, Decimal>,
    pub(crate) strategy_max_daily_loss_limits: HashMap<String, Decimal>,
    pub(crate) strategy_max_drawdown_limits: HashMap<String, Decimal>,
    pub(crate) strategy_risk_cooldown_bars: HashMap<String, usize>,
    pub(crate) strategy_risk_cooldown_until_bar: HashMap<String, usize>,
    pub(crate) strategy_reduce_only_after_risk: HashSet<String>,
    pub(crate) strategy_positions: HashMap<String, HashMap<String, Decimal>>,
    pub(crate) strategy_cashflows: HashMap<String, Decimal>,
    pub(crate) strategy_daily_loss_day: HashMap<String, NaiveDate>,
    pub(crate) strategy_daily_loss_baseline_pnl: HashMap<String, Decimal>,
    pub(crate) strategy_last_pnl: HashMap<String, Decimal>,
    pub(crate) strategy_peak_pnl: HashMap<String, Decimal>,
    pub(crate) strategy_reduce_only_active: HashSet<String>,
    pub(crate) margin_accrued_interest: Decimal,
    pub(crate) margin_daily_interest: Decimal,
    pub(crate) recent_expiry_events: Vec<ExpiryEvent>,
    pub(crate) snapshot_time: i64,
    /// 流事件的接收端; `None` 表示未安装流回调, 所有流事件早退。
    pub(crate) stream_sink: Option<Arc<dyn stream::StreamSink>>,
    /// 缺省日历被行情源交易日提示修正后的回调 `callback(added, removed)`。
    #[cfg(feature = "python")]
    pub(crate) calendar_override_callback: Option<Py<PyAny>>,
    pub(crate) stream_run_id: Option<String>,
    pub(crate) stream_seq: u64,
    pub(crate) stream_progress_interval: usize,
    pub(crate) stream_equity_interval: usize,
    pub(crate) stream_batch_size: usize,
    pub(crate) stream_max_buffer: usize,
    pub(crate) stream_buffer: Vec<PendingStreamEvent>,
    pub(crate) stream_fail_fast_on_callback_error: bool,
    pub(crate) stream_callback_error_count: u64,
    pub(crate) stream_callback_last_error: Option<String>,
    pub(crate) stream_fatal_error: Option<String>,
    pub(crate) stream_dropped_event_count: u64,
    pub(crate) stream_dropped_event_count_by_type: HashMap<String, u64>,
    pub(crate) stream_mode: String,
    pub(crate) stream_sampling_enabled: bool,
    pub(crate) stream_drop_non_critical: bool,
    /// 实盘行情等待策略: 核心默认直接阻塞(`BlockingWait`), Python 入口设为
    /// `PyWaitPolicy`(等待期间释放 GIL)。见 `crate::data::feed::WaitPolicy`。
    pub(crate) wait_policy: Arc<dyn crate::data::feed::WaitPolicy>,
    pub(crate) session_config: SessionConfig,
}

pub(crate) struct PendingStreamEvent {
    pub(crate) event_type: String,
    pub(crate) symbol: Option<String>,
    pub(crate) level: String,
    pub(crate) payload: Vec<(String, String)>,
}

/// 策略回调返回的待注册引擎级计划(OCO 组 / bracket 计划)。
/// 常态为 None,避免每 bar 对策略对象做两次 getattr。
pub struct PendingEnginePlans {
    pub oco_groups: Vec<OcoGroupSpec>,
    pub bracket_plans: Vec<BracketPlanSpec>,
}

/// 账户指标缓存: 一根 bar 上账户指标要取好几次(回调前、回调时、记权益点), 而两次
/// 之间多数时候什么都没变。输入全部相同就直接复用上次的结果, 不再把持仓遍历一遍。
///
/// 输入的判等办法:
/// - 现金: 按值比较;
/// - 持仓表: 缓存自己握着一份 `Arc`, 指针相同即内容相同(有别的持有者时
///   `Arc::make_mut` 一定另起一份, 不会原地改);
/// - 最新价、持仓批次(期货浮动盈亏): 各自的修订号;
/// - 合约表、风控配置: 只在 `run()` 期间启用缓存, 期间它们不变。
pub(crate) struct AccountMetricsMemo {
    cash: Decimal,
    positions: Arc<HashMap<String, Decimal>>,
    prices_revision: crate::revision::Revision,
    inventory_revision: crate::revision::Revision,
    metrics: AccountMetrics,
}

/// 持仓均价表缓存: 均价只由持仓表(哪些标的有仓)和持仓批次决定, 两者都没变就复用
/// 上次建好的表。判等办法同 [`AccountMetricsMemo`]。
pub(crate) struct EntryPriceTable {
    positions: Arc<HashMap<String, Decimal>>,
    inventory_revision: crate::revision::Revision,
    table: Arc<HashMap<String, Decimal>>,
}

/// 原生（非 Python）调用方入口与核心构造。
impl Engine {
    /// 核心构造：与 Python 侧 `Engine::new` 同一份初始状态，但等待策略用核心默认的
    /// [`BlockingWait`](crate::data::feed::BlockingWait)；Python 入口构造后再覆盖为
    /// `PyWaitPolicy`。
    pub(crate) fn new_core() -> Self {
        let initial_cash = Decimal::from(100_000);
        Engine {
            state: SharedState::new(initial_cash),
            last_prices: Arc::new(RwLock::new(HashMap::new())),
            prices_revision: crate::revision::Revision::fresh(),
            account_metrics_memo: None,
            account_metrics_memo_enabled: false,
            entry_price_table: None,
            run_instruments: None,
            instruments: HashMap::new(),
            session_resolver: None,
            current_trading_day: None,
            current_day_span: None,
            trading_day_ends: Vec::new(),
            last_settled_trading_day: None,
            last_event_ts_in_day: None,
            scheduled_day_close: None,
            lifecycle_scheduled_for: None,
            lifecycle_chain_warned: false,
            live_day_close_delay_ns: crate::model::timer::LIVE_DAY_CLOSE_GRACE_NS,
            day_close_prices: None,
            live_lifecycle_anchor_ns: None,
            live_replay_close: None,
            source_trading_day_warned: HashSet::new(),
            calendar_from_data: false,
            trusted_close_marker: None,
            current_event_day_settled: false,
            close_marker_warned: HashSet::new(),
            lifecycle_hooks_dispatch: Default::default(),
            last_corp_action_date: None,
            market_manager: MarketManager::new(),
            corporate_action_manager: CorporateActionManager::new(),
            execution_model: Box::new(SimulatedExecutionClient::new()),
            execution_policy_core_state: ExecutionPolicyCore::default(),
            clock: Clock::new(),
            timers: BinaryHeap::new(),
            slice_sessions: Arc::default(),
            session_span_cache: HashMap::new(),
            last_interval_session: None,
            order_creation_sessions: HashMap::new(),
            closed_session_warned: HashSet::new(),
            closed_session_event_count: 0,
            risk_manager: RiskManager::new(),
            timezone_offset: 28800, // Default UTC+8
            timezone_name: Some("Asia/Shanghai".to_string()),
            days_per_year: 252.0,
            risk_free_rate: 0.0,
            // 默认只留 1 行: 用作"该标的有没有 bar / tick 序列"的标记(双流判断、停牌补 bar)。
            // MAE / MFE 由持仓记录边走边算, 不依赖历史长度; 策略要取历史时按
            // history_depth / warmup_period 扩容。
            history_buffer: Arc::new(RwLock::new(HistoryBuffer::new(1))),
            window_aggregator: Arc::new(RwLock::new(crate::data::WindowAggregator::with_clock(
                Some("Asia/Shanghai"),
                28800,
            ))),
            pending_window_bars: Vec::new(),
            deferred_cancels: HashSet::new(),
            initial_cash,
            active_start_time_ns: None,
            event_manager: EventManager::new(),
            statistics_manager: StatisticsManager::new(),
            settlement_manager: SettlementManager::new(),
            current_event: None,
            bar_count: 0,
            symbol_whitelist: None,
            simulate_ticks: false,
            keep_orders_on_zero_volume: false,
            sim_tick_open_orders: HashSet::new(),
            whitelist_filtered_event_count: 0,
            progress_total_steps: 0,
            progress_bar: None,
            strategy_contexts: vec![None],
            strategy_slot_strategies: vec![None],
            order_ledgers: HashMap::new(),
            strategy_slots: vec![StrategySlot {
                strategy_id: "_default".to_string(),
            }],
            active_strategy_slot: 0,
            default_strategy_id: Some("_default".to_string()),
            warned_orphan_timer_owners: HashSet::new(),
            strategy_priorities: HashMap::new(),
            strategy_risk_budget_limits: HashMap::new(),
            portfolio_risk_budget_limit: None,
            strategy_risk_budget_used: HashMap::new(),
            portfolio_risk_budget_used: Decimal::ZERO,
            risk_budget_mode: "order_notional".to_string(),
            risk_budget_reset_daily: false,
            session_deadline_ns: None,
            stop_flag: None,
            risk_budget_usage_day: None,
            strategy_max_order_value_limits: HashMap::new(),
            strategy_max_order_size_limits: HashMap::new(),
            strategy_max_position_size_limits: HashMap::new(),
            strategy_max_daily_loss_limits: HashMap::new(),
            strategy_max_drawdown_limits: HashMap::new(),
            strategy_risk_cooldown_bars: HashMap::new(),
            strategy_risk_cooldown_until_bar: HashMap::new(),
            strategy_reduce_only_after_risk: std::collections::HashSet::new(),
            strategy_positions: HashMap::new(),
            strategy_cashflows: HashMap::new(),
            strategy_daily_loss_day: HashMap::new(),
            strategy_daily_loss_baseline_pnl: HashMap::new(),
            strategy_last_pnl: HashMap::new(),
            strategy_peak_pnl: HashMap::new(),
            strategy_reduce_only_active: std::collections::HashSet::new(),
            margin_accrued_interest: Decimal::ZERO,
            margin_daily_interest: Decimal::ZERO,
            recent_expiry_events: Vec::new(),
            snapshot_time: 0,
            stream_sink: None,
            #[cfg(feature = "python")]
            calendar_override_callback: None,
            stream_run_id: None,
            stream_seq: 0,
            stream_progress_interval: 1,
            stream_equity_interval: 1,
            stream_batch_size: 1,
            stream_max_buffer: 1024,
            stream_buffer: Vec::new(),
            stream_fail_fast_on_callback_error: false,
            stream_callback_error_count: 0,
            stream_callback_last_error: None,
            stream_fatal_error: None,
            stream_dropped_event_count: 0,
            stream_dropped_event_count_by_type: HashMap::new(),
            stream_mode: "observability".to_string(),
            stream_sampling_enabled: true,
            stream_drop_non_critical: true,
            wait_policy: Arc::new(crate::data::feed::BlockingWait),
            session_config: SessionConfig::default(),
        }
    }

    /// 无 Python 构建的默认构造（Python 构建由 `#[pymethods]` 里的 `Engine::new` 提供）。
    #[cfg(not(feature = "python"))]
    pub fn new() -> Self {
        Self::new_core()
    }

    /// 原生调用方入口：注入一份行情源。
    pub fn set_feed(&mut self, feed: crate::data::feed::DataFeed) {
        self.state.feed = feed;
    }

    /// 原生调用方入口：注册一个标的（与 Python 侧 `add_instrument` 同一实现）。
    pub fn register_instrument(&mut self, instrument: crate::model::Instrument) {
        self.instruments
            .insert(instrument.symbol().to_string(), instrument);
        // 在用时段表随标的集合变化，下次 run() 重建解析器。
        self.invalidate_session_resolver();
    }
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

// Internal implementation of Engine (not exposed to Python)
impl Engine {
    /// 按最新价算的账户指标。`run()` 期间输入没变时复用上次结果。
    pub(crate) fn current_account_metrics(&mut self) -> AccountMetrics {
        let inventory_revision = self.state.order_manager.trade_tracker.inventory_revision();
        if self.account_metrics_memo_enabled
            && let Some(memo) = &self.account_metrics_memo
            && memo.cash == self.state.portfolio.cash
            && Arc::ptr_eq(&memo.positions, &self.state.portfolio.positions)
            && memo.prices_revision == self.prices_revision
            && memo.inventory_revision == inventory_revision
        {
            debug_assert_eq!(
                memo.metrics,
                self.compute_account_metrics(),
                "账户指标缓存与重算结果不一致: 有改动输入的地方没更新修订号"
            );
            return memo.metrics;
        }
        let metrics = self.compute_account_metrics();
        if self.account_metrics_memo_enabled {
            self.account_metrics_memo = Some(AccountMetricsMemo {
                cash: self.state.portfolio.cash,
                positions: Arc::clone(&self.state.portfolio.positions),
                prices_revision: self.prices_revision,
                inventory_revision,
                metrics,
            });
        }
        metrics
    }

    fn compute_account_metrics(&self) -> AccountMetrics {
        let prices = self.last_prices.read().expect("last_prices 读锁被污染");
        calculate_account_metrics(
            &self.state.portfolio,
            &prices,
            &self.instruments,
            &self.state.order_manager.trade_tracker,
            &self.risk_manager.config,
        )
    }

    /// Cash/margin reserved by open (non-terminal) orders. Reported as the
    /// account's `frozen_cash`, computed in Rust so it cannot drift from the
    /// engine's own margin accounting (the Python re-implementation was removed).
    /// 口径见 `crate::account::frozen_cash`。
    pub(crate) fn current_frozen_cash(&self, active_orders: &[Order]) -> Decimal {
        let stock_ratio_override =
            crate::account::stock_margin_ratio_override(&self.risk_manager.config);
        let prices = self.last_prices.read().expect("last_prices 读锁被污染");
        crate::account::frozen_cash(
            &self.state.portfolio.positions,
            active_orders,
            &prices,
            &self.instruments,
            stock_ratio_override,
            self.risk_manager.config.option_portfolio_margin,
        )
    }

    /// 交给策略上下文的冻结资金。
    ///
    /// 多数策略回调并不读它, 而有在途订单时算一次要把每笔在途订单投影一遍。`run()`
    /// 驱动管线期间(合约表、风控配置不变, 见 `run_instruments`)只把输入交给上下文,
    /// 策略真读到时再算; 其余时候(以及没有占用资金的在途订单时)当场给出数值。
    fn frozen_cash_for_context(&self, active_orders: &[Order]) -> crate::context::FrozenCash {
        use crate::context::{FrozenCash, FrozenCashInputs};
        if !active_orders
            .iter()
            .any(crate::account::order_reserves_cash)
        {
            return FrozenCash::Known(0.0);
        }
        let Some(instruments) = self.run_instruments.as_ref() else {
            return FrozenCash::Known(
                self.current_frozen_cash(active_orders)
                    .to_f64()
                    .unwrap_or_default(),
            );
        };
        FrozenCash::Deferred(FrozenCashInputs {
            instruments: Arc::clone(instruments),
            stock_margin_ratio_override: crate::account::stock_margin_ratio_override(
                &self.risk_manager.config,
            ),
            option_portfolio_margin: self.risk_manager.config.option_portfolio_margin,
            #[cfg(debug_assertions)]
            expected: self
                .current_frozen_cash(active_orders)
                .to_f64()
                .unwrap_or_default(),
        })
    }

    pub(crate) fn build_position_entry_prices(&mut self) -> Arc<HashMap<String, Decimal>> {
        let inventory_revision = self.state.order_manager.trade_tracker.inventory_revision();
        if let Some(cached) = &self.entry_price_table
            && Arc::ptr_eq(&cached.positions, &self.state.portfolio.positions)
            && cached.inventory_revision == inventory_revision
        {
            debug_assert_eq!(
                *cached.table,
                *self.compute_position_entry_prices(),
                "持仓均价表缓存与重算结果不一致: 有改动持仓批次的地方没更新修订号"
            );
            return Arc::clone(&cached.table);
        }
        let table = self.compute_position_entry_prices();
        self.entry_price_table = Some(EntryPriceTable {
            positions: Arc::clone(&self.state.portfolio.positions),
            inventory_revision,
            table: Arc::clone(&table),
        });
        table
    }

    fn compute_position_entry_prices(&self) -> Arc<HashMap<String, Decimal>> {
        let mut entry_prices = HashMap::new();
        for (symbol, quantity) in self.state.portfolio.positions.iter() {
            if quantity.is_zero() {
                continue;
            }
            let average_price = self
                .state
                .order_manager
                .trade_tracker
                .get_average_price(symbol);
            entry_prices.insert(symbol.clone(), average_price);
        }
        Arc::new(entry_prices)
    }

    /// 处理行情源报告的交易日（live feed 事件 `TradingDayHint`，与行情同序）。
    ///
    /// 按当前时段表与日历求 `ts` 所属交易日 C，与行情源的 H 比较：
    /// - C == H，或 H 是已收盘的会话交易日而 `ts` 在其收盘之后（行情源在收盘到下一
    ///   交易日开始之间仍报告刚结束的交易日，与日历不矛盾）：无动作。
    /// - 用户显式传了 `trading_calendar`：以日历为准，每个 (C, H) 告警一次。
    /// - 缺省日历且 C 已开日：只告警。
    /// - 缺省日历且 C 未开日：H 不在日历则补入，C < H 时剔除 [C, H) 内的推算交易日；
    ///   重建解析器，删除被剔除日的生命周期与收盘定时器，实盘按墙钟（replay 设了锚点时
    ///   按 `ts`）重排生命周期，告警一次。
    pub(crate) fn apply_source_trading_day(
        &mut self,
        ts: i64,
        hinted: NaiveDate,
        source: &str,
    ) -> crate::error::Result<()> {
        self.ensure_session_resolver()?;
        let resolver = self.session_resolver.clone().expect("已构造");
        let computed = match resolver.session_trading_day(ts) {
            Ok(day) => day,
            Err(e) => {
                log::debug!("行情源 {source} 的交易日 {hinted} 无法与日历核对：{e}");
                return Ok(());
            }
        };
        if computed == hinted {
            return Ok(());
        }
        let at = self.local_datetime_text(ts);
        let explicit = self
            .session_config
            .trading_calendar
            .as_ref()
            .is_some_and(|days| !days.is_empty());
        // 报告时刻已过 H 的收盘：行情源报告的是已结束的交易日。H 在日历内时与日历
        // 不矛盾（收盘到下一交易日开始之间仍报告刚结束的交易日），不告警；H 不在日历
        // 内时只告警，不回溯补入（已过去的日子不会再开日或结算；显式日历走下面的
        // “以 trading_calendar 为准”告警）。
        if hinted < computed && resolver.session_day_end(hinted).is_ok_and(|end| ts > end) {
            if resolver.is_session_day(hinted) {
                return Ok(());
            }
            if !explicit {
                if self.source_trading_day_warned.insert((computed, hinted)) {
                    log::warn!(
                        "行情源 {source} 报告 {at} 属交易日 {hinted}，按工作日推算为 {computed}；{hinted} 不在缺省日历内且已收盘，不回溯修正日历。请用 trading_calendar= 传入交易所日历"
                    );
                }
                return Ok(());
            }
        }
        if explicit {
            if self.source_trading_day_warned.insert((computed, hinted)) {
                log::warn!(
                    "行情源 {source} 报告 {at} 属交易日 {hinted}，按 trading_calendar 推算为 {computed}；以 trading_calendar 为准，请核对日历"
                );
            }
            return Ok(());
        }
        if self.current_trading_day.is_some_and(|cur| cur >= computed) {
            if self.source_trading_day_warned.insert((computed, hinted)) {
                log::warn!(
                    "行情源 {source} 报告 {at} 属交易日 {hinted}，按工作日推算为 {computed}；交易日 {computed} 已开日，不再修正缺省日历。请用 trading_calendar= 传入交易所日历"
                );
            }
            return Ok(());
        }
        // 相差超过一个月的报告视为行情源异常（长假也不到半个月），不据此改日历。
        if (hinted - computed).num_days().abs() > SOURCE_TRADING_DAY_MAX_GAP_DAYS {
            if self.source_trading_day_warned.insert((computed, hinted)) {
                log::warn!(
                    "行情源 {source} 报告 {at} 属交易日 {hinted}，按工作日推算为 {computed}，两者相差超过 {SOURCE_TRADING_DAY_MAX_GAP_DAYS} 天，疑为行情源异常，未修正缺省日历。请核对行情源，或用 trading_calendar= 传入交易所日历"
                );
            }
            return Ok(());
        }
        let mut overrides = self.session_config.calendar_overrides.clone();
        let mut added: Vec<NaiveDate> = Vec::new();
        let mut removed: Vec<NaiveDate> = Vec::new();
        if !resolver.is_session_day(hinted) && overrides.add(hinted) {
            added.push(hinted);
        }
        let mut day = computed;
        while day < hinted {
            if resolver.is_session_day(day) && overrides.remove(day) {
                removed.push(day);
            }
            day = day.succ_opt().expect("日期未溢出");
        }
        if added.is_empty() && removed.is_empty() {
            return Ok(());
        }
        #[cfg(feature = "python")]
        let added_dates = overrides.added.clone();
        #[cfg(feature = "python")]
        let removed_dates = overrides.removed.clone();
        self.session_config.calendar_overrides = overrides;
        self.invalidate_session_resolver();
        self.ensure_session_resolver()?;
        // 通知已注册的回调(实盘用它把日历修正同步给行情网关的收盘钳制解析器),
        // 传累计修正量: 回调方在基准解析器上叠加即可得到与引擎一致的日历。
        #[cfg(feature = "python")]
        if let Some(callback) = self.calendar_override_callback.as_ref() {
            Python::attach(|py| {
                if let Err(err) = callback.bind(py).call1((added_dates, removed_dates)) {
                    log::warn!("日历修正回调执行失败：{err}");
                }
            });
        }
        // 被剔除日的收盘定时器作废；最早受影响日及其后的生命周期定时器全部作废，
        // 由下面的重排按新日历重新串联（补入的 H 早于已排程日时也补排 H 的盘前/开始
        // 交易；后续交易日的盘前时刻依赖上一交易日收盘，一并重排）。
        let earliest = added
            .iter()
            .chain(removed.iter())
            .min()
            .copied()
            .expect("至少一项修正");
        let removed_set: HashSet<NaiveDate> = removed.iter().copied().collect();
        let close_keys: HashSet<String> = removed
            .iter()
            .map(|d| format!("{}{d}", crate::model::timer::DAY_CLOSE_TIMER_PREFIX))
            .collect();
        self.timers.retain(|t| {
            if t.lifecycle().is_some_and(|(_, d)| d >= earliest) {
                return false;
            }
            !close_keys.contains(&t.payload)
        });
        if self
            .scheduled_day_close
            .is_some_and(|d| removed_set.contains(&d))
        {
            self.scheduled_day_close = None;
        }
        if self.lifecycle_scheduled_for.is_some_and(|d| d >= earliest) {
            self.lifecycle_scheduled_for = self
                .timers
                .iter()
                .filter_map(|t| t.lifecycle().map(|(_, d)| d))
                .max()
                .or(self.current_trading_day);
        }
        let fmt_days = |days: &[NaiveDate]| {
            if days.is_empty() {
                "无".to_string()
            } else {
                days.iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join("、")
            }
        };
        log::warn!(
            "行情源 {source} 报告 {at} 属交易日 {hinted}，按工作日推算为 {computed}；已按行情源修正缺省交易日历：补入 {}，剔除 {}。工作日推算不含节假日，建议用 trading_calendar= 传入交易所日历",
            fmt_days(&added),
            fmt_days(&removed)
        );
        // 实盘按修正后的日历重排生命周期：真实实盘按墙钟；replay 设了锚点（锚点早于
        // 墙钟，生命周期按回放事件时间线排程）时以本事件时刻为当前时刻。
        if self.state.feed.is_live() {
            let wall = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
            let now = match self.live_lifecycle_anchor_ns {
                Some(anchor) if anchor < wall => ts,
                _ => wall,
            };
            self.schedule_live_lifecycle(now)?;
        }
        Ok(())
    }

    pub(crate) fn execution_policy_core(&self) -> ExecutionPolicyCore {
        self.execution_policy_core_state
    }

    pub(crate) fn set_execution_policy_core(&mut self, policy: ExecutionPolicyCore) {
        self.execution_policy_core_state = policy;
    }

    pub(crate) fn normalized_order_strategy_id(order: &Order) -> Option<String> {
        order
            .owner_strategy_id
            .as_ref()
            .map(|value| value.trim())
            .filter(|value| !value.is_empty())
            .map(ToOwned::to_owned)
    }

    /// 该槽位策略的订单账本, 没有就新建。
    pub(crate) fn order_ledger_for(
        &mut self,
        strategy_id: &str,
    ) -> Arc<Mutex<crate::order_ledger::OrderLedger>> {
        self.order_ledgers
            .entry(strategy_id.to_string())
            .or_default()
            .clone()
    }

    /// 该槽位的订单 / 成交归属规则; 只有一个槽位时为 None(不过滤)。
    pub(crate) fn slot_ownership(
        &self,
        slot_index: usize,
    ) -> Option<crate::order_ledger::SlotOwnership> {
        let mine = self.strategy_slots.get(slot_index)?.strategy_id.clone();
        let default_id = self
            .default_strategy_id
            .clone()
            .filter(|id| !id.trim().is_empty())
            .or_else(|| self.strategy_slots.first().map(|s| s.strategy_id.clone()))?;
        let slot_ids = self
            .strategy_slots
            .iter()
            .map(|s| s.strategy_id.clone())
            .collect();
        crate::order_ledger::SlotOwnership::new(mine, default_id, slot_ids)
    }

    pub(crate) fn ensure_strategy_slot_exists(&mut self) {
        if self.strategy_slots.is_empty() {
            let strategy_id = self
                .default_strategy_id
                .clone()
                .unwrap_or_else(|| "_default".to_string());
            self.strategy_slots.push(StrategySlot { strategy_id });
        }
        if self.active_strategy_slot >= self.strategy_slots.len() {
            self.active_strategy_slot = 0;
        }
    }

    pub(crate) fn strategy_priority_for_order(&self, order: &Order) -> i32 {
        let strategy_id =
            Self::normalized_order_strategy_id(order).unwrap_or_else(|| "_default".to_string());
        self.strategy_priorities
            .get(&strategy_id)
            .copied()
            .unwrap_or(0)
    }

    /// 当前事件是否为交易日生命周期事件（盘前/开始交易/收盘后）。它们本身就是一个
    /// 时点，时段按事件时刻本身求（收盘后事件为闭市），而不是像行情与普通定时器那样
    /// 取前 1ns（`ctx.session`、`session_of`、订单创建时段同此口径）。
    pub(crate) fn lifecycle_event_at_instant(&self) -> bool {
        matches!(self.current_event.as_ref(), Some(Event::Timer(t)) if t.is_lifecycle())
    }

    /// 生命周期事件 `kind` 是否要派发给策略：有策略重写了对应钩子时派发；收盘后
    /// 事件未重写时，有待送达的过期单或到期事件也派发（它们在日终结算后送达，不必
    /// 等到下一交易日的首个行情事件）。
    pub(crate) fn should_dispatch_lifecycle(&self, kind: &str) -> bool {
        use crate::model::timer::{
            LIFECYCLE_AFTER_TRADING, LIFECYCLE_BEFORE_TRADING, LIFECYCLE_PRE_OPEN,
        };
        let hooks = self.lifecycle_hooks_dispatch;
        match kind {
            LIFECYCLE_PRE_OPEN => return hooks.pre_open,
            LIFECYCLE_BEFORE_TRADING => return hooks.before_trading,
            LIFECYCLE_AFTER_TRADING if hooks.after_trading => return true,
            LIFECYCLE_AFTER_TRADING => {}
            _ => return true,
        }
        !self
            .state
            .order_manager
            .current_step_expired_orders
            .is_empty()
            || !self.recent_expiry_events.is_empty()
    }

    pub(crate) fn datetime_from_ns(timestamp: i64) -> DateTime<Utc> {
        let secs = timestamp.div_euclid(1_000_000_000);
        let nanos = timestamp.rem_euclid(1_000_000_000) as u32;
        Utc.timestamp_opt(secs, nanos)
            .single()
            .expect("Invalid timestamp")
    }

    /// 闭市告警的夜盘模板提示：仅当 `symbol` 是期货、所用时段表没有夜盘、且行情本地时刻
    /// 落在 20:55～02:30（夜盘可能的时间）时返回提示文案。
    pub(crate) fn futures_night_hint(&self, symbol: &str, timestamp: i64) -> Option<String> {
        let instrument = self.instruments.get(symbol)?;
        if instrument.asset_type() != crate::model::AssetType::Futures {
            return None;
        }
        let resolver = self.session_resolver.as_ref()?;
        if resolver
            .schedule_for(symbol, Some(crate::model::AssetType::Futures))
            .has_night()
        {
            return None;
        }
        let local = resolver.clock().to_local(timestamp).time();
        let secs = local.num_seconds_from_midnight();
        let in_night = secs >= 20 * 3600 + 55 * 60 || secs <= 2 * 3600 + 30 * 60;
        if !in_night {
            return None;
        }
        let key = futures_product_key(symbol);
        Some(format!(
            "该期货所用时段表没有夜盘，而这条行情的本地时刻 {} 在夜盘时间（20:55～02:30）内。如该品种有夜盘，请按夜盘收盘时刻选模板：CN_FUTURES_NIGHT_23（23:00 收）、CN_FUTURES_NIGHT_01（01:00 收）或 CN_FUTURES_NIGHT_0230（02:30 收），例如 run_backtest(sessions={{\"{key}\": \"CN_FUTURES_NIGHT_0230\"}})（键是代码前缀，实盘 run_live 同名参数）",
            local.format("%H:%M")
        ))
    }

    fn parsed_timezone(&self) -> Option<Tz> {
        self.timezone_name
            .as_deref()
            .and_then(|name| name.parse::<Tz>().ok())
    }

    /// 引擎时区下的本地时刻(时段改由解析器求后只剩单测使用)。
    #[cfg(test)]
    pub(crate) fn local_time_from_ns(&self, timestamp: i64) -> NaiveTime {
        let utc_dt = Self::datetime_from_ns(timestamp);
        if let Some(tz) = self.parsed_timezone() {
            return utc_dt.with_timezone(&tz).time();
        }
        Self::local_datetime_from_ns(timestamp, self.timezone_offset).time()
    }

    /// 引擎时区下的本地日期时间文本(告警文案用)。
    pub(crate) fn local_datetime_text(&self, timestamp: i64) -> String {
        let utc_dt = Self::datetime_from_ns(timestamp);
        if let Some(tz) = self.parsed_timezone() {
            return utc_dt
                .with_timezone(&tz)
                .format("%Y-%m-%d %H:%M:%S")
                .to_string();
        }
        Self::local_datetime_from_ns(timestamp, self.timezone_offset)
            .format("%Y-%m-%d %H:%M:%S")
            .to_string()
    }

    pub(crate) fn local_date_from_ns(&self, timestamp: i64) -> NaiveDate {
        let utc_dt = Self::datetime_from_ns(timestamp);
        if let Some(tz) = self.parsed_timezone() {
            return utc_dt.with_timezone(&tz).date_naive();
        }
        Self::local_datetime_from_ns(timestamp, self.timezone_offset).date_naive()
    }

    pub(crate) fn local_datetime_from_ns(timestamp: i64, offset_secs: i32) -> DateTime<Utc> {
        let offset_ns = i64::from(offset_secs) * 1_000_000_000;
        Self::datetime_from_ns(timestamp + offset_ns)
    }

    /// 可编程停止标志是否已置位(未设置标志时恒为 false)。
    ///
    /// 读取不依赖 GIL: 标志是 `Arc<AtomicBool>`, 可从任意线程置位。
    pub(crate) fn stop_requested(&self) -> bool {
        self.stop_flag
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    }

    pub(crate) fn build_pipeline(&self) -> PipelineRunner {
        let mut pipeline = PipelineRunner::new();
        // 1. Process events from previous iteration (or init)
        pipeline.add_processor(Box::new(ChannelProcessor));

        // 2. Fetch new Data Event
        pipeline.add_processor(Box::new(DataProcessor::new()));

        // 3. Pre-Strategy Execution (Match Pending Orders)
        // For NextOpen/NextClose/NextAverage: Matches orders generated in previous bar against current bar.
        pipeline.add_processor(Box::new(ExecutionProcessor::new(
            ExecutionPhase::PreStrategy,
        )));

        // 4. Process Fills from Pre-Execution immediately (Update Portfolio before Strategy)
        pipeline.add_processor(Box::new(ChannelProcessor));

        // 5. Run Strategy
        pipeline.add_processor(Box::new(StrategyProcessor));

        // 6. Process Order Requests from Strategy immediately (Validate -> Pending)
        pipeline.add_processor(Box::new(ChannelProcessor));

        // 7. Post-Strategy Execution
        // For CurrentClose: Matches orders generated in current bar against current bar.
        pipeline.add_processor(Box::new(ExecutionProcessor::new(
            ExecutionPhase::PostStrategy,
        )));

        // 8. Process Fills from Post-Execution
        pipeline.add_processor(Box::new(ChannelProcessor));

        // 9. Statistics & Cleanup
        pipeline.add_processor(Box::new(StatisticsProcessor));
        pipeline.add_processor(Box::new(CleanupProcessor));

        pipeline
    }
}

/// 缓存的时段区间 `span = [start, end)` 是否覆盖行情事件：bar 区间 `(interval_start, ts]`
/// 整个落在其中；无区间时按 `ts - 1` 这一时刻落在其中。间隙（`Closed`）区间的起点
/// 恰是上一段的结束，`resolve_instant` 把该时刻归入上一段（收盘那一笔），不算覆盖。
fn span_covers_event(
    span: (i64, i64, crate::model::TradingSession),
    interval_start: Option<i64>,
    ts: i64,
) -> bool {
    let (start, end, session) = span;
    match interval_start {
        Some(lo) => lo < ts && start <= lo && ts <= end,
        None => {
            let point = ts.saturating_sub(1);
            point < end
                && (start < point
                    || (start == point && session != crate::model::TradingSession::Closed))
        }
    }
}

/// 夜盘提示里 `sessions` 示例键：覆盖该品种全部合约的代码前缀（小写）。
///
/// `sessions` 按完整代码前缀匹配，键取代码开头的字母（`au2406` → `au`、
/// `au2406.SHFE` → `au`）；交易所在前的写法保留交易所再取品种字母
/// （`SHFE.au2406` → `shfe.au`，只取 `shfe` 会覆盖整个交易所，只取 `au` 又匹配不上）。
/// 取不到品种字母时用完整代码。
fn futures_product_key(symbol: &str) -> String {
    fn leading_alpha(s: &str) -> &str {
        let end = s
            .find(|c: char| !c.is_ascii_alphabetic())
            .unwrap_or(s.len());
        &s[..end]
    }
    let code = symbol.trim().to_ascii_lowercase();
    let head = leading_alpha(&code);
    if head.is_empty() {
        return code;
    }
    if let Some(rest) = code[head.len()..].strip_prefix('.') {
        let product = leading_alpha(rest);
        return if product.is_empty() {
            code.clone()
        } else {
            format!("{head}.{product}")
        };
    }
    head.to_string()
}

mod context;
mod dispatch;
mod risk;
mod run;
mod session;
pub(crate) mod stream;

#[cfg(test)]
mod futures_product_key_tests;

#[cfg(test)]
mod span_cache_tests;

#[cfg(test)]
mod context_sessions_tests;

#[cfg(test)]
mod lifecycle_tests;
