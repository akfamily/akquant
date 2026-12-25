use crate::analysis::{AppendLog, ClosedTrade, TradeTracker};
use crate::event::Event;
use crate::history::{HistoryBuffer, HistoryView};
use crate::market::MarketModel;
use crate::model::market_data::extract_decimal;
use crate::model::{
    AssetType, Bar, ExecutionMode, ExecutionPolicyCore, Instrument, Order, OrderSide, OrderType,
    PositionEffect, TimeInForce, Timer, Trade, TradingSession,
};
use crate::portfolio::Portfolio;
use crate::risk::RiskConfig;
use crossbeam_channel::Sender;
use numpy::PyArray1;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_stub_gen::derive::*;
use rust_decimal::Decimal;
use rust_decimal::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};
use uuid::Uuid;

/// 下单前检查拒单却没给出原因时登记的原因文字。
const PRE_REJECT_DEFAULT_REASON: &str = "Rejected by pre-trade check";

/// 引擎上下文 (Engine Context)
/// 用于在 Rust 内部组件之间传递共享状态
pub struct EngineContext<'a> {
    pub instruments: &'a HashMap<String, Instrument>,
    pub portfolio: &'a Portfolio,
    pub last_prices: &'a HashMap<String, Decimal>,
    pub trade_tracker: &'a TradeTracker,
    pub market_model: &'a dyn MarketModel,
    pub execution_policy_core: ExecutionPolicyCore,
    pub bar_index: usize,
    pub current_time: i64,
    pub session: TradingSession,
    pub active_orders: &'a [Order],
    pub risk_config: &'a RiskConfig,
    pub timezone_name: Option<&'a str>,
    pub timezone_offset: i32,
    pub trading_day: Option<chrono::NaiveDate>,
    /// 撮合按品种取时段（见 [`SessionView`]）。
    pub sessions: SessionView<'a>,
}

impl EngineContext<'_> {
    /// 成交日(按日期查费率用): 时间戳在引擎时区下的自然日。撮合、成交入账与
    /// 下单前的费用预估都用这一口径(不用交易日: 夜盘的交易日是下一个交易日)。
    pub fn trade_date(&self, timestamp: i64) -> Option<chrono::NaiveDate> {
        crate::market::core::local_trade_date(timestamp, self.timezone_name, self.timezone_offset)
    }
}

/// 撮合按品种取时段的视图（回测与实盘同口径）。
#[derive(Clone, Copy)]
pub struct SessionView<'a> {
    pub slice: Option<&'a HashMap<String, TradingSession>>,
    pub resolver: Option<&'a crate::calendar::resolver::SessionResolver>,
    pub instruments: Option<&'a HashMap<String, Instrument>>,
}

impl<'a> SessionView<'a> {
    /// 一律连续竞价（无时段信息的调用方、单测）。
    #[must_use]
    pub fn continuous() -> Self {
        Self {
            slice: None,
            resolver: None,
            instruments: None,
        }
    }

    /// 品种在时刻 `ts` 的时段：本时间片已解析的优先（含 bar 区间信息），
    /// 否则按时刻解析（定时器触发的撮合）；解析失败或无解析器时按连续竞价。
    pub fn session_for(&self, symbol: &str, ts: i64) -> TradingSession {
        self.session_for_interval(symbol, None, ts)
    }

    /// 同 [`Self::session_for`]，但本时间片未命中时按区间 `(interval_start, ts]`
    /// 解析（与 `Engine::event_session` 同口径，`resolve_bar`）；`interval_start`
    /// 为空或不早于 `ts` 时按时刻。策略在 bar 回调里查询其他品种时用当前 bar 的区间
    /// （假定同周期），否则只有日期的日线会按 15:00 前 1ns 得到收盘集合竞价。
    pub fn session_for_interval(
        &self,
        symbol: &str,
        interval_start: Option<i64>,
        ts: i64,
    ) -> TradingSession {
        if let Some(s) = self.slice.and_then(|m| m.get(symbol)) {
            return *s;
        }
        let Some(resolver) = self.resolver else {
            return TradingSession::Continuous;
        };
        let asset_type = self
            .instruments
            .and_then(|m| m.get(symbol))
            .map(|i| i.asset_type());
        if let Some(start) = interval_start.filter(|s| *s < ts) {
            return resolver
                .resolve_bar(symbol, asset_type, Some(start), ts)
                .map(|r| r.session)
                .unwrap_or(TradingSession::Continuous);
        }
        // 解析出错（时刻超出交易日历等）按连续竞价：日历缺口不应阻断撮合，数据层的
        // 闭市/日历告警已提示用户；定时器的 ctx.session（session_level_instant）同此口径。
        resolver
            .session_at_instant(symbol, asset_type, ts.saturating_sub(1))
            .unwrap_or(TradingSession::Continuous)
    }

    /// 品种恰在时刻 `point` 的时段（不取前 1ns）：本时间片表优先，否则解析器按该
    /// 时刻求。用于交易日生命周期事件——它们本身就是一个时点，如收盘后事件
    /// （收盘 + 1ns）应为闭市，而不是按收盘那一刻得收盘竞价/连续竞价。
    pub fn session_at_point(&self, symbol: &str, point: i64) -> TradingSession {
        self.session_for_interval(symbol, None, point.saturating_add(1))
    }
}

/// 交给策略上下文的冻结资金(在途订单预占的资金)。
pub enum FrozenCash {
    /// 数值已定。
    Known(f64),
    /// 策略读到时再算(多数回调不读它), 结果与当场算相同: 用到的持仓表、在途订单
    /// 是上下文本次更新拿到的快照, 价格表在回调期间不变。
    Deferred(FrozenCashInputs),
}

/// 延后计算冻结资金所需、上下文自己没有的输入。
pub struct FrozenCashInputs {
    /// 引擎本次 `run()` 的合约表快照。
    pub instruments: Arc<HashMap<String, Instrument>>,
    pub stock_margin_ratio_override: Option<Decimal>,
    pub option_portfolio_margin: bool,
    /// debug 构建: 引擎当场算出的值, 取值时核对。
    #[cfg(debug_assertions)]
    pub expected: f64,
}

impl FrozenCash {
    fn into_state(self) -> (Option<FrozenCashInputs>, OnceLock<f64>) {
        match self {
            FrozenCash::Known(value) => (None, OnceLock::from(value)),
            FrozenCash::Deferred(inputs) => (Some(inputs), OnceLock::new()),
        }
    }
}

pub struct ContextInit {
    pub cash: Decimal,
    pub previous_cash: Decimal,
    pub positions: Arc<HashMap<String, Decimal>>,
    pub available_positions: Arc<HashMap<String, Decimal>>,
    pub position_entry_prices: Arc<HashMap<String, Decimal>>,
    pub session: TradingSession,
    pub current_time: i64,
    pub active_orders: Arc<Vec<Order>>,
    pub closed_trades: AppendLog<ClosedTrade>,
    pub recent_trades: Vec<Trade>,
    pub recent_rejected_orders: Vec<Order>,
    pub recent_expired_orders: Vec<Order>,
    pub recent_finalized_orders: Vec<Order>,
    pub recent_expiry_events: Vec<ExpiryEvent>,
    pub history_buffer: Option<Arc<RwLock<HistoryBuffer>>>,
    pub window_aggregator: Option<Arc<RwLock<crate::data::WindowAggregator>>>,
    pub event_tx: Option<Sender<Event>>,
    pub risk_config: RiskConfig,
    pub strategy_id: Option<String>,
    pub account_equity: f64,
    pub account_market_value: f64,
    pub account_notional_value: f64,
    pub account_used_margin: f64,
    pub account_unrealized_pnl: f64,
    pub account_maintenance_ratio: f64,
    pub account_short_market_value: f64,
    pub account_frozen_cash: FrozenCash,
    pub previous_account_equity: f64,
    pub previous_account_market_value: f64,
    pub previous_account_notional_value: f64,
    pub previous_account_used_margin: f64,
    pub previous_account_unrealized_pnl: f64,
    pub previous_account_maintenance_ratio: f64,
    pub margin_accrued_interest: f64,
    pub margin_daily_interest: f64,
    pub instruments: Arc<HashMap<String, Instrument>>,
    pub last_prices: Arc<RwLock<HashMap<String, Decimal>>>,
    pub sessions: ContextSessions,
    /// 运行时统计状态（见 [`StrategyContext::strategy_stats`]）。
    pub stats_state: crate::analysis::StatsState,
    /// 当前账户权益（Decimal，统计用，避免经 f64 的 account_equity 损失精度）。
    pub stats_equity: Decimal,
    /// 本槽订单账本(与引擎共享); None 时新建一本(Python 直接构造上下文、单测)。
    pub order_ledger: Option<Arc<Mutex<crate::order_ledger::OrderLedger>>>,
    /// 多槽位归属规则; None 表示不过滤。
    pub slot_ownership: Option<crate::order_ledger::SlotOwnership>,
}

/// 策略查询交易日与时段所需的状态（见 [`StrategyContext::session_of`]）。
#[derive(Clone, Default)]
pub struct ContextSessions {
    /// 当前时刻所属交易日（风控口径 `Engine::risk_trading_day`，不开日）。
    pub trading_day: Option<chrono::NaiveDate>,
    pub session_resolver: Option<Arc<crate::calendar::resolver::SessionResolver>>,
    /// 引擎本时间片时段表的弱引用：引擎修改它走 `Arc::make_mut`，持强引用会让
    /// 每个行情事件都复制整表。回调期间引擎不改表，升级必然成功；失效时按空表处理。
    pub slice_sessions: Weak<HashMap<String, TradingSession>>,
    /// 当前行情事件为 bar 时其区间起点（`session_of` 查其他品种时按同一区间解析）；
    /// tick、定时器等为空，按时刻解析。
    pub event_interval_start: Option<i64>,
    /// 当前事件是交易日生命周期事件：`session_of` 按事件时刻本身解析（见
    /// [`SessionView::session_at_point`]），而不是前 1ns。
    pub event_at_instant: bool,
}

pub struct ContextUpdate {
    pub cash: Decimal,
    pub previous_cash: Decimal,
    pub positions: Arc<HashMap<String, Decimal>>,
    pub available_positions: Arc<HashMap<String, Decimal>>,
    pub position_entry_prices: Arc<HashMap<String, Decimal>>,
    pub session: TradingSession,
    pub current_time: i64,
    pub active_orders: Arc<Vec<Order>>,
    pub closed_trades: AppendLog<ClosedTrade>,
    pub recent_trades: Vec<Trade>,
    pub recent_rejected_orders: Vec<Order>,
    pub recent_expired_orders: Vec<Order>,
    pub recent_finalized_orders: Vec<Order>,
    pub recent_expiry_events: Vec<ExpiryEvent>,
    pub account_equity: f64,
    pub account_market_value: f64,
    pub account_notional_value: f64,
    pub account_used_margin: f64,
    pub account_unrealized_pnl: f64,
    pub account_maintenance_ratio: f64,
    pub account_short_market_value: f64,
    pub account_frozen_cash: FrozenCash,
    pub previous_account_equity: f64,
    pub previous_account_market_value: f64,
    pub previous_account_notional_value: f64,
    pub previous_account_used_margin: f64,
    pub previous_account_unrealized_pnl: f64,
    pub previous_account_maintenance_ratio: f64,
    pub margin_accrued_interest: f64,
    pub margin_daily_interest: f64,
    pub last_prices: Arc<RwLock<HashMap<String, Decimal>>>,
    pub sessions: ContextSessions,
    /// 运行时统计状态（见 [`StrategyContext::strategy_stats`]）。
    pub stats_state: crate::analysis::StatsState,
    /// 当前账户权益（Decimal，统计用，避免经 f64 的 account_equity 损失精度）。
    pub stats_equity: Decimal,
}

#[gen_stub_pyclass]
#[pyclass(from_py_object)]
#[derive(Debug, Clone)]
pub struct ExpiryEvent {
    #[pyo3(get)]
    pub symbol: String,
    #[pyo3(get)]
    pub asset_type: AssetType,
    #[pyo3(get)]
    pub trading_date: String,
    #[pyo3(get)]
    pub expiry_date: Option<u32>,
    #[pyo3(get)]
    pub quantity_before: f64,
    #[pyo3(get)]
    pub quantity_closed: f64,
    #[pyo3(get)]
    pub cash_flow: f64,
    /// 结算费用(期权行权结算费)。账户实际入账 = cash_flow - fee
    #[pyo3(get)]
    pub fee: f64,
    #[pyo3(get)]
    pub settlement_type: Option<String>,
    #[pyo3(get)]
    pub settlement_price: Option<f64>,
    /// 实物交割的标的合约(未交割时为 None)
    #[pyo3(get)]
    pub delivery_symbol: Option<String>,
    /// 实物交割的标的数量(带符号: 正=买入开多, 负=卖出开空)
    #[pyo3(get)]
    pub delivery_quantity: Option<f64>,
    /// 实物交割价(期权行权价)
    #[pyo3(get)]
    pub delivery_price: Option<f64>,
    #[pyo3(get)]
    pub reason: String,
    #[pyo3(get)]
    pub description: String,
}

#[gen_stub_pymethods]
#[pymethods]
impl ExpiryEvent {
    #[new]
    #[pyo3(signature = (
        symbol,
        asset_type,
        trading_date,
        expiry_date,
        quantity_before,
        quantity_closed,
        cash_flow,
        settlement_type,
        settlement_price,
        reason,
        description,
        fee = 0.0,
        delivery_symbol = None,
        delivery_quantity = None,
        delivery_price = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        symbol: String,
        asset_type: AssetType,
        trading_date: String,
        expiry_date: Option<u32>,
        quantity_before: f64,
        quantity_closed: f64,
        cash_flow: f64,
        settlement_type: Option<String>,
        settlement_price: Option<f64>,
        reason: String,
        description: String,
        fee: f64,
        delivery_symbol: Option<String>,
        delivery_quantity: Option<f64>,
        delivery_price: Option<f64>,
    ) -> Self {
        Self {
            symbol,
            asset_type,
            trading_date,
            expiry_date,
            quantity_before,
            quantity_closed,
            cash_flow,
            fee,
            settlement_type,
            settlement_price,
            delivery_symbol,
            delivery_quantity,
            delivery_price,
            reason,
            description,
        }
    }
}

impl ExpiryEvent {
    pub(crate) fn from_executed(event: &crate::settlement::manager::ExecutedExpiryEvent) -> Self {
        Self {
            symbol: event.symbol.clone(),
            asset_type: event.asset_type,
            trading_date: event.trading_date.to_string(),
            expiry_date: event.expiry_date,
            quantity_before: event.quantity_before.to_f64().unwrap_or_default(),
            quantity_closed: event.quantity_closed.to_f64().unwrap_or_default(),
            cash_flow: event.cash_flow.to_f64().unwrap_or_default(),
            fee: event.fee.to_f64().unwrap_or_default(),
            settlement_type: event.settlement_type.clone(),
            settlement_price: event.settlement_price.and_then(|v| v.to_f64()),
            delivery_symbol: event.delivery_symbol.clone(),
            delivery_quantity: event.delivery_quantity.and_then(|v| v.to_f64()),
            delivery_price: event.delivery_price.and_then(|v| v.to_f64()),
            reason: event.reason.clone(),
            description: event.description.clone(),
        }
    }
}

fn parse_order_fill_policy_override(
    fill_mode: Option<ExecutionMode>,
    fill_timer_timing: Option<String>,
) -> PyResult<Option<ExecutionPolicyCore>> {
    let Some(mode) = fill_mode else {
        return Ok(None);
    };
    let timing = fill_timer_timing.unwrap_or_else(|| "same_cycle".to_string());
    let timing = timing.trim().to_ascii_lowercase();
    if timing != "same_cycle" && timing != "next_event" {
        return Err(PyValueError::new_err(
            "fill_timer_timing must be one of: same_cycle, next_event",
        ));
    }
    Ok(Some(ExecutionPolicyCore::from_legacy(mode, &timing)))
}

fn parse_order_slippage_override(
    slippage_type: Option<String>,
    slippage_value: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Option<String>, Option<Decimal>)> {
    if slippage_type.is_none() && slippage_value.is_none() {
        return Ok((None, None));
    }
    let raw_type = slippage_type
        .unwrap_or_else(|| "percent".to_string())
        .trim()
        .to_ascii_lowercase();
    if raw_type != "percent" && raw_type != "fixed" {
        return Err(PyValueError::new_err(
            "slippage.type must be one of: percent, fixed",
        ));
    }
    let value = match slippage_value {
        Some(v) => extract_decimal(v)?,
        None => Decimal::ZERO,
    };
    if value < Decimal::ZERO {
        return Err(PyValueError::new_err("slippage.value must be >= 0"));
    }
    Ok((Some(raw_type), Some(value)))
}

fn parse_order_commission_override(
    commission_type: Option<String>,
    commission_value: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Option<String>, Option<Decimal>)> {
    if commission_type.is_none() && commission_value.is_none() {
        return Ok((None, None));
    }
    let raw_type = commission_type
        .unwrap_or_else(|| "percent".to_string())
        .trim()
        .to_ascii_lowercase();
    if raw_type != "percent" && raw_type != "fixed" && raw_type != "per_unit" {
        return Err(PyValueError::new_err(
            "commission.type must be one of: percent, fixed, per_unit",
        ));
    }
    let value = match commission_value {
        Some(v) => extract_decimal(v)?,
        None => Decimal::ZERO,
    };
    if value < Decimal::ZERO {
        return Err(PyValueError::new_err("commission.value must be >= 0"));
    }
    Ok((Some(raw_type), Some(value)))
}

impl StrategyContext {
    pub fn update_state(&mut self, update: ContextUpdate) {
        self.cash = update.cash;
        self.previous_cash = update.previous_cash;
        self.positions = update.positions;
        self.available_positions = update.available_positions;
        self.position_entry_prices = update.position_entry_prices;
        self.last_prices = update.last_prices;
        self.session = update.session;
        self.current_time = update.current_time;
        self.active_orders_arc = update.active_orders.clone();
        self.closed_trades = update.closed_trades;

        self.recent_trades = update.recent_trades;
        self.recent_rejected_orders = update.recent_rejected_orders;
        self.recent_expired_orders = update.recent_expired_orders;
        self.recent_finalized_orders = update.recent_finalized_orders;
        self.recent_expiry_events = update.recent_expiry_events;
        self.account_equity = update.account_equity;
        self.account_market_value = update.account_market_value;
        self.account_notional_value = update.account_notional_value;
        self.account_used_margin = update.account_used_margin;
        self.account_unrealized_pnl = update.account_unrealized_pnl;
        self.account_maintenance_ratio = update.account_maintenance_ratio;
        self.account_short_market_value = update.account_short_market_value;
        (self.frozen_cash_inputs, self.frozen_cash_value) = update.account_frozen_cash.into_state();
        self.previous_account_equity = update.previous_account_equity;
        self.previous_account_market_value = update.previous_account_market_value;
        self.previous_account_notional_value = update.previous_account_notional_value;
        self.previous_account_used_margin = update.previous_account_used_margin;
        self.previous_account_unrealized_pnl = update.previous_account_unrealized_pnl;
        self.previous_account_maintenance_ratio = update.previous_account_maintenance_ratio;
        self.margin_accrued_interest = update.margin_accrued_interest;
        self.margin_daily_interest = update.margin_daily_interest;
        self.trading_day = update.sessions.trading_day;
        self.sessions = update.sessions;
        self.stats_state = update.stats_state;
        self.stats_equity = update.stats_equity;

        self.hold_order_events = false;

        // Reset accumulators
        self.orders.clear();
        self.canceled_order_ids.clear();
        self.noted_oco_pairs.clear();
        self.pre_rejected_order_ids.clear();
        self.timers.clear();

        // Reset Arc accumulators (internal mutability)
        if let Ok(mut orders) = self.orders_arc.write() {
            orders.clear();
        }
        if let Ok(mut canceled) = self.canceled_order_ids_arc.write() {
            canceled.clear();
        }
        if let Ok(mut timers) = self.timers_arc.write() {
            timers.clear();
        }
    }
}

#[gen_stub_pyclass]
#[pyclass]
/// 策略上下文.
///
/// :ivar orders: 订单列表 (内部使用)
/// :ivar cash: 当前现金
/// :ivar positions: 当前持仓
/// :ivar available_positions: 可用持仓
/// :ivar session: 当前交易时段
pub struct StrategyContext {
    #[pyo3(get)]
    pub orders: Vec<Order>, // Accumulated orders (new)
    #[pyo3(get)]
    pub canceled_order_ids: Vec<String>, // Accumulated cancellations
    /// 本次回调里刚登记、引擎还没写组号的 OCO 订单对(见 `note_oco_group`)
    pub noted_oco_pairs: Vec<(String, String)>,
    /// 本回调里被下单前检查拒掉的订单号: 提交时命运已定(不会成交), 不算在途单
    pub pre_rejected_order_ids: Vec<String>,
    #[pyo3(get)]
    pub timers: Vec<Timer>, // Accumulated timers

    // Internal thread-safe storage
    pub orders_arc: Arc<RwLock<Vec<Order>>>,
    pub canceled_order_ids_arc: Arc<RwLock<Vec<String>>>,
    pub active_orders_arc: Arc<Vec<Order>>,
    pub timers_arc: Arc<RwLock<Vec<Timer>>>,

    // Snapshots for buying-power computation (set at construction / each bar).
    pub instruments: Arc<HashMap<String, Instrument>>,
    pub last_prices: Arc<RwLock<HashMap<String, Decimal>>>,

    pub cash: Decimal,
    pub previous_cash: Decimal,
    pub positions: Arc<HashMap<String, Decimal>>,
    pub available_positions: Arc<HashMap<String, Decimal>>,
    pub position_entry_prices: Arc<HashMap<String, Decimal>>,
    #[pyo3(get)]
    pub session: TradingSession,
    #[pyo3(get)]
    pub current_time: i64,
    // Do NOT expose closed_trades as a direct getter to avoid expensive cloning on every access
    pub closed_trades: AppendLog<ClosedTrade>,
    // Recent trades generated in the last step
    #[pyo3(get)]
    pub recent_trades: Vec<Trade>,
    // Recent rejected orders generated in the last step
    #[pyo3(get)]
    pub recent_rejected_orders: Vec<Order>,
    // Day orders expired by the latest day-close settlement (delivered as on_order Expired)
    #[pyo3(get)]
    pub recent_expired_orders: Vec<Order>,
    // Orders that left the active book in the last step without a fill
    // (cancelled/expired/rejected), terminal snapshots
    #[pyo3(get)]
    pub recent_finalized_orders: Vec<Order>,
    // Recent expiry events generated in the last step
    #[pyo3(get)]
    pub recent_expiry_events: Vec<ExpiryEvent>,
    // History Buffer (Shared with Engine)
    pub history_buffer: Option<Arc<RwLock<HistoryBuffer>>>,
    /// 多周期窗口聚合器(与 Engine 共享): 供 `current_window` 看在形成窗口;
    /// 只有 `replace_bar_history` 会写它(丢弃并重建被替换标的的在形成窗口)。
    pub(crate) window_aggregator: Option<Arc<RwLock<crate::data::WindowAggregator>>>,
    // Event Channel (Optional, for async order submission)
    pub event_tx: Option<Sender<Event>>,
    #[pyo3(get)]
    pub risk_config: RiskConfig,
    #[pyo3(get)]
    pub strategy_id: Option<String>,
    #[pyo3(get)]
    pub account_equity: f64,
    #[pyo3(get)]
    pub account_market_value: f64,
    #[pyo3(get)]
    pub account_notional_value: f64,
    #[pyo3(get)]
    pub account_used_margin: f64,
    #[pyo3(get)]
    pub account_unrealized_pnl: f64,
    #[pyo3(get)]
    pub account_maintenance_ratio: f64,
    #[pyo3(get)]
    pub account_short_market_value: f64,
    /// 冻结资金: 延后计算时的输入(`None` 表示数值已定)与算出的数值, 见
    /// [`FrozenCash`] 与 `account_frozen_cash` 取值器。
    frozen_cash_inputs: Option<FrozenCashInputs>,
    frozen_cash_value: OnceLock<f64>,
    #[pyo3(get)]
    pub previous_account_equity: f64,
    #[pyo3(get)]
    pub previous_account_market_value: f64,
    #[pyo3(get)]
    pub previous_account_notional_value: f64,
    #[pyo3(get)]
    pub previous_account_used_margin: f64,
    #[pyo3(get)]
    pub previous_account_unrealized_pnl: f64,
    #[pyo3(get)]
    pub previous_account_maintenance_ratio: f64,
    #[pyo3(get)]
    pub margin_accrued_interest: f64,
    #[pyo3(get)]
    pub margin_daily_interest: f64,
    /// 当前时刻所属交易日（夜盘属下一交易日；收盘后至下一交易日开盘前属下一交易日，
    /// 与风控口径一致；首个交易日开日前按解析器求）；无上下文时刻时为 None。
    #[pyo3(get)]
    pub trading_day: Option<chrono::NaiveDate>,
    pub(crate) sessions: ContextSessions,
    /// 运行时统计状态（引擎每次回调前推入）。
    pub stats_state: crate::analysis::StatsState,
    /// 当前账户权益（Decimal），与 stats_state 配套。
    pub stats_equity: Decimal,
    /// 本槽订单账本(与引擎共享), 见 [`StrategyContext::order_events`]。
    pub(crate) order_ledger: Arc<Mutex<crate::order_ledger::OrderLedger>>,
    pub(crate) slot_ownership: Option<crate::order_ledger::SlotOwnership>,
    /// simulate_ticks: 本步是模拟 tick 且 tick 通道没有未了结的订单, 订单回调留到
    /// 下一步(spec S8)。本步回调里下了单时照常派发。每次 `update_state` 复位为 false。
    pub(crate) hold_order_events: bool,
}

impl StrategyContext {
    pub fn new(init: ContextInit) -> Self {
        let (frozen_cash_inputs, frozen_cash_value) = init.account_frozen_cash.into_state();
        StrategyContext {
            orders: Vec::new(),
            canceled_order_ids: Vec::new(),
            noted_oco_pairs: Vec::new(),
            pre_rejected_order_ids: Vec::new(),
            timers: Vec::new(),
            orders_arc: Arc::new(RwLock::new(Vec::new())),
            canceled_order_ids_arc: Arc::new(RwLock::new(Vec::new())),
            active_orders_arc: init.active_orders,
            timers_arc: Arc::new(RwLock::new(Vec::new())),
            cash: init.cash,
            previous_cash: init.previous_cash,
            positions: init.positions,
            available_positions: init.available_positions,
            position_entry_prices: init.position_entry_prices,
            session: init.session,
            current_time: init.current_time,
            closed_trades: init.closed_trades,
            recent_trades: init.recent_trades,
            recent_rejected_orders: init.recent_rejected_orders,
            recent_expired_orders: init.recent_expired_orders,
            recent_finalized_orders: init.recent_finalized_orders,
            recent_expiry_events: init.recent_expiry_events,
            history_buffer: init.history_buffer,
            window_aggregator: init.window_aggregator,
            event_tx: init.event_tx,
            risk_config: init.risk_config,
            strategy_id: init.strategy_id,
            account_equity: init.account_equity,
            account_market_value: init.account_market_value,
            account_notional_value: init.account_notional_value,
            account_used_margin: init.account_used_margin,
            account_unrealized_pnl: init.account_unrealized_pnl,
            account_maintenance_ratio: init.account_maintenance_ratio,
            account_short_market_value: init.account_short_market_value,
            frozen_cash_inputs,
            frozen_cash_value,
            previous_account_equity: init.previous_account_equity,
            previous_account_market_value: init.previous_account_market_value,
            previous_account_notional_value: init.previous_account_notional_value,
            previous_account_used_margin: init.previous_account_used_margin,
            previous_account_unrealized_pnl: init.previous_account_unrealized_pnl,
            previous_account_maintenance_ratio: init.previous_account_maintenance_ratio,
            margin_accrued_interest: init.margin_accrued_interest,
            margin_daily_interest: init.margin_daily_interest,
            instruments: init.instruments,
            last_prices: init.last_prices,
            trading_day: init.sessions.trading_day,
            sessions: init.sessions,
            stats_state: init.stats_state,
            stats_equity: init.stats_equity,
            order_ledger: init.order_ledger.unwrap_or_default(),
            slot_ownership: init.slot_ownership,
            hold_order_events: false,
        }
    }

    /// 提交一张已构造好的订单: 记入本回调的 `orders`, 再交给引擎(回测走事件通道,
    /// 无通道时进 `orders_arc` 由引擎在回调返回后收走)。
    ///
    /// 这是下单的纯 Rust 入口, Python 的 `buy` / `sell` 在解析参数后也走这里。
    pub fn submit_order(&mut self, order: Order) {
        self.orders.push(order.clone());
        if let Some(tx) = &self.event_tx {
            let _ = tx.send(Event::OrderRequest(order));
        } else if let Ok(mut orders) = self.orders_arc.write() {
            orders.push(order);
        }
    }

    /// 提交一张下单前检查已经拒掉的订单: 交给引擎的那一份带着拒单原因, 引擎见到
    /// 即按拒单处理、不再跑风控规则(见 `ChannelProcessor`)。记入本回调 `orders`
    /// 的那一份不带原因, 与随后被内置风控拒掉的订单在本回调内的样子相同。
    pub fn submit_pre_rejected_order(&mut self, mut order: Order, reason: String) {
        self.orders.push(order.clone());
        self.pre_rejected_order_ids.push(order.id.clone());
        order.reject_reason = if reason.is_empty() {
            PRE_REJECT_DEFAULT_REASON.to_string()
        } else {
            reason
        };
        if let Some(tx) = &self.event_tx {
            let _ = tx.send(Event::OrderRequest(order));
        } else if let Ok(mut orders) = self.orders_arc.write() {
            orders.push(order);
        }
    }

    fn submit_new_order(&mut self, order: Order, pre_reject_reason: Option<String>) {
        match pre_reject_reason {
            Some(reason) => self.submit_pre_rejected_order(order, reason),
            None => self.submit_order(order),
        }
    }

    /// 撮合同口径的时段视图（本时间片表 → 解析器按时刻），供 `session_of` 使用。
    fn with_session_view<R>(&self, f: impl FnOnce(SessionView<'_>) -> R) -> R {
        let slice = self.sessions.slice_sessions.upgrade();
        f(SessionView {
            slice: slice.as_deref(),
            resolver: self.sessions.session_resolver.as_deref(),
            instruments: Some(&self.instruments),
        })
    }

    /// 把在途订单投影进持仓,返回预期持仓。
    ///
    /// 合并 `active_orders`(往期挂单)与 `orders`(本回调已提交),口径对齐
    /// `EngineCore::current_frozen_cash`:只认非终态(`New`/`Submitted`/
    /// `PartiallyFilled`),按 `remaining = quantity - filled_quantity` 折算。
    ///
    /// `reducing_only=true` 只投影**减仓**方向的在途单(平仓/`reduce_only`),
    /// 用于 auto 拆腿判定"还能平多少";`false` 投影全部在途单(按各自
    /// `position_effect`),用于目标仓位算 delta 判定"仓位将落在哪"。
    fn project_pending_position(
        &self,
        symbol: &str,
        reducing_only: bool,
        skip_bracket_exits: bool,
    ) -> Decimal {
        self.project_pending_position_excluding(symbol, reducing_only, skip_bracket_exits, &[])
    }

    /// 同 `project_pending_position`, 另外不计 `excluded` 里列出的在途单(按订单号):
    /// 用来在真正撤单之前预估"撤掉这些单之后"的投影持仓。
    fn project_pending_position_excluding(
        &self,
        symbol: &str,
        reducing_only: bool,
        skip_bracket_exits: bool,
        excluded: &[String],
    ) -> Decimal {
        let mut projected = self.positions.get(symbol).copied().unwrap_or(Decimal::ZERO);
        let pending: Vec<&Order> = self
            .active_orders_arc
            .iter()
            .chain(self.orders.iter())
            .filter(|order| {
                order.symbol == symbol
                    && matches!(
                        order.status,
                        crate::model::OrderStatus::New
                            | crate::model::OrderStatus::Submitted
                            | crate::model::OrderStatus::PartiallyFilled
                    )
                    && (!reducing_only || crate::model::is_position_reducing_order(order))
                    && order.quantity - order.filled_quantity > Decimal::ZERO
                    // 本次回调里已请求撤单的在途单不再计入(与 get_open_orders 同口径):
                    // 撤单在回调返回后、新订单过风控之前生效, 先撤后下才能按撤单后的
                    // 仓位算差额。
                    && !self.canceled_order_ids.contains(&order.id)
                    && !self.pre_rejected_order_ids.contains(&order.id)
                    && !excluded.contains(&order.id)
                    && !(skip_bracket_exits && order.is_bracket_exit())
            })
            .collect();
        // 本回调里刚登记的 OCO 对(引擎尚未写组号): 同品种同方向时只留剩余量大的一张。
        // 只用于投影持仓; 可平持仓(auto 拆腿)保持原口径。
        let mut pending = pending;
        if !reducing_only {
            for (first, second) in &self.noted_oco_pairs {
                let a = pending.iter().position(|order| &order.id == first);
                let b = pending.iter().position(|order| &order.id == second);
                if let (Some(a), Some(b)) = (a, b)
                    && pending[a].side == pending[b].side
                    && pending[a].oco_group_key().is_none()
                    && pending[b].oco_group_key().is_none()
                {
                    let drop = if crate::model::larger_remaining(pending[b], pending[a]) {
                        a
                    } else {
                        b
                    };
                    pending.remove(drop);
                }
            }
        }
        // 同一 OCO 组(如 bracket 的止损止盈)只会成交一条腿, 按一组投影一次
        for order in crate::model::dedup_oco_legs(pending, crate::model::larger_remaining) {
            let reducing = crate::model::is_position_reducing_order(order);
            let remaining = order.quantity - order.filled_quantity;
            // 减仓单统一按 Close 语义投影:`project_position_after` 已对平仓量
            // 做 `min(remaining, |pos|)` 封顶,等价于 vn.py 的 `min(frozen, pos)`。
            // 净仓模型下 CloseToday / CloseYesterday 与 Close 同效。
            let effect = if reducing {
                crate::model::PositionEffect::Close
            } else {
                order.position_effect
            };
            projected =
                crate::model::project_position_after(order.side, effect, projected, remaining);
        }
        projected
    }
}

/// 按 `freq` 决定历史查询该走 bar、tick 还是窗口容器.
///
/// `freq` 缺省(`None`)时若同一 symbol 的 bar 与 tick 历史序列同时非空,说明策略
/// 同时挂了 `on_bar` 与 `on_tick`,取哪一条无法从调用点本身推断——这里选择显式
/// 报错而不是悄悄挑一条(比如固定优先 tick 或优先 bar):静默选错会让返回值悄悄
/// 混入另一条流的数据且完全没有报错信号,比报错危险得多。未识别的 `freq` 取值
/// (例如将来的 "1min"/"5min")同样显式报错,不兜底成 bar。
///
/// 注意:此 helper 同时被 `history()` / `history_fields()` / `history_timestamps()`
/// (以及它们背后更多的 Python 侧入口,如 `get_history_df`/`get_history_timestamps`/
/// `get_rolling_data`)调用,报错文案里不写具体的方法名——写死一个方法名会在从
/// 另一个入口触发时指错调用者实际调用的 API。
/// 历史序列来源。
enum HistorySource {
    Bar,
    Tick,
    /// 引擎聚合出的窗口序列, 值为周期标签(如 "5min")。
    Window(String),
}

/// `freq` 解析规则:
/// - `"bar"` / `"tick"` 显式选桶;
/// - `None` 只在 bar / tick 之间解析(窗口序列是 opt-in 且有名字, 永不被隐式选中);
///   二者并存则报错, 文案列出该 symbol 现有的**全部**序列;
/// - 其他取值若能被 `WindowFreq::parse` 接受, 视为窗口周期(是否订阅由 Python 侧
///   在调用前校验); 否则报错。
///
/// 注意:此 helper 同时被 `history()` 与 `history_fields()`(以及它们背后更多的
/// Python 侧入口,如 `get_history_df`/`get_rolling_data`)调用,报错文案里不写
/// 具体的方法名——写死一个方法名会在从另一个入口触发时指错调用者实际调用的 API。
fn resolve_history_source(
    buffer: &HistoryBuffer,
    symbol: &str,
    freq: Option<&str>,
) -> PyResult<HistorySource> {
    match freq {
        Some("tick") => Ok(HistorySource::Tick),
        Some("bar") => Ok(HistorySource::Bar),
        None => {
            let has_bar = buffer.has_bar_history(symbol);
            let has_tick = buffer.has_tick_history(symbol);
            if has_bar && has_tick {
                let mut series = vec!["bar".to_string(), "tick".to_string()];
                series.extend(buffer.window_freqs(symbol));
                return Err(PyValueError::new_err(format!(
                    "symbol {symbol} 同时存在多条历史序列 {series:?}, 无法判断该取哪条; \
                     请在取历史数据时显式指定 freq(如 'bar' / 'tick' / '5min')"
                )));
            }
            Ok(if has_tick {
                HistorySource::Tick
            } else {
                HistorySource::Bar
            })
        }
        Some(other) => match crate::data::window::WindowFreq::parse(other) {
            Ok(_) => Ok(HistorySource::Window(other.trim().to_ascii_lowercase())),
            Err(_) => Err(PyValueError::new_err(format!(
                "不支持的 freq={other:?}; 当前支持 'tick' / 'bar' / 已订阅的窗口周期(如 '5min' / '1h' / '1d' / '1w' / '1mon')"
            ))),
        },
    }
}

/// 一次历史查询解析出的只读切片.
///
/// 各粒度和 `history()` / `history_fields()` / `history_timestamps()` 共用同一份
/// 来源、可见性(previous_view + cutoff)与尾部 `count` 截断结果, 避免数值列和时间戳
/// 列各自复制一套规则后悄悄错位.
struct HistorySlice<'a> {
    view: HistoryView<'a>,
    start: usize,
    /// 可见行的右开区间终点(不含 cutoff 及之后的行).
    end: usize,
    use_tick: bool,
}

/// 一次历史查询的解析结果.
///
/// 区分「该标的没有任何历史记录」与「标的已有记录但这条序列尚未建立」以及
/// 「序列存在但当前无可见行」, 让 FFI 调用方只在真正未登记标的时告警, 同时避免把
/// 未闭合窗口的正常预热误报为缺失.
enum HistoryResolution<'a> {
    MissingSymbol,
    MissingSeries,
    Empty,
    Slice(HistorySlice<'a>),
}

/// 解析历史查询, 完整区分缺失序列、无可见行与可读切片.
///
/// `freq` 不合法或双流歧义时与 `resolve_history_source` 一样报错.
fn resolve_history<'a>(
    buffer: &'a HistoryBuffer,
    symbol: &str,
    count: usize,
    end_before_ns: Option<i64>,
    freq: Option<&str>,
) -> PyResult<HistoryResolution<'a>> {
    let source = resolve_history_source(buffer, symbol, freq)?;
    let use_tick = matches!(source, HistorySource::Tick);
    let current = match &source {
        HistorySource::Tick => buffer.get_tick_history(symbol),
        HistorySource::Bar => buffer.get_history(symbol),
        HistorySource::Window(label) => buffer.get_window_history(symbol, label),
    };
    let Some(history) = current else {
        let symbol_known = buffer.has_bar_history(symbol)
            || buffer.has_tick_history(symbol)
            || !buffer.window_freqs(symbol).is_empty();
        return Ok(if symbol_known {
            HistoryResolution::MissingSeries
        } else {
            HistoryResolution::MissingSymbol
        });
    };
    // 截止时刻不早于最新一行时改用上一视图(最近一次写入之前的序列):
    // 环形缓冲刚挤掉最老的一行, 上一视图还保留着它, 取够 count 行。
    let view = match end_before_ns {
        Some(cutoff)
            if history
                .timestamps
                .back()
                .is_some_and(|timestamp| *timestamp >= cutoff) =>
        {
            history.previous_view().unwrap_or_else(|| history.view())
        }
        _ => history.view(),
    };
    let len = match end_before_ns {
        Some(cutoff) => view
            .timestamps()
            .take_while(|timestamp| *timestamp < cutoff)
            .count(),
        None => view.len(),
    };
    if len == 0 {
        return Ok(HistoryResolution::Empty);
    }
    Ok(HistoryResolution::Slice(HistorySlice {
        view,
        start: len.saturating_sub(count),
        end: len,
        use_tick,
    }))
}

#[cfg(test)]
/// 测试用便捷包装: 无记录或 cutoff 过滤后没有可见行时返回 None.
fn resolve_history_slice<'a>(
    buffer: &'a HistoryBuffer,
    symbol: &str,
    count: usize,
    end_before_ns: Option<i64>,
    freq: Option<&str>,
) -> PyResult<Option<HistorySlice<'a>>> {
    match resolve_history(buffer, symbol, count, end_before_ns, freq)? {
        HistoryResolution::Slice(slice) => Ok(Some(slice)),
        HistoryResolution::MissingSymbol
        | HistoryResolution::MissingSeries
        | HistoryResolution::Empty => Ok(None),
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl StrategyContext {
    /// 从 Python 端创建 StrategyContext (通常由内部调用).
    ///
    /// :param cash: 初始资金
    /// :param positions: 初始持仓 {symbol: quantity}
    /// :param available_positions: 初始可用持仓 {symbol: quantity}
    /// :param position_entry_prices: 初始持仓均价 {symbol: entry_price}
    /// :param session: 当前交易时段
    /// :param current_time: 当前时间戳 (纳秒)
    /// :param active_orders: 当前活跃订单列表
    /// :param closed_trades: 已平仓交易列表
    /// :param recent_trades: 最近成交列表
    /// :param recent_expiry_events: 最近到期事件列表
    /// :param risk_config: 风控配置
    #[new]
    #[allow(clippy::too_many_arguments)]
    pub fn py_new(
        cash: &Bound<'_, PyAny>,
        previous_cash: Option<&Bound<'_, PyAny>>,
        positions: HashMap<String, f64>,
        available_positions: HashMap<String, f64>,
        position_entry_prices: Option<HashMap<String, f64>>,
        session: Option<TradingSession>,
        current_time: Option<i64>,
        active_orders: Option<Vec<Order>>,
        closed_trades: Option<Vec<ClosedTrade>>,
        recent_trades: Option<Vec<Trade>>,
        recent_expiry_events: Option<Vec<ExpiryEvent>>,
        risk_config: Option<RiskConfig>,
        strategy_id: Option<String>,
        account_equity: Option<f64>,
        account_market_value: Option<f64>,
        account_notional_value: Option<f64>,
        account_used_margin: Option<f64>,
        account_unrealized_pnl: Option<f64>,
        account_maintenance_ratio: Option<f64>,
        previous_account_equity: Option<f64>,
        previous_account_market_value: Option<f64>,
        previous_account_notional_value: Option<f64>,
        previous_account_used_margin: Option<f64>,
        previous_account_unrealized_pnl: Option<f64>,
        previous_account_maintenance_ratio: Option<f64>,
        margin_accrued_interest: Option<f64>,
        margin_daily_interest: Option<f64>,
    ) -> PyResult<Self> {
        let pos_dec: HashMap<String, Decimal> = positions
            .into_iter()
            .map(|(k, v)| (k, Decimal::from_f64(v).unwrap_or(Decimal::ZERO)))
            .collect();
        let avail_dec: HashMap<String, Decimal> = available_positions
            .into_iter()
            .map(|(k, v)| (k, Decimal::from_f64(v).unwrap_or(Decimal::ZERO)))
            .collect();
        let entry_price_dec: HashMap<String, Decimal> = position_entry_prices
            .unwrap_or_default()
            .into_iter()
            .map(|(k, v)| (k, Decimal::from_f64(v).unwrap_or(Decimal::ZERO)))
            .collect();

        Ok(StrategyContext {
            orders: Vec::new(),
            canceled_order_ids: Vec::new(),
            noted_oco_pairs: Vec::new(),
            pre_rejected_order_ids: Vec::new(),
            timers: Vec::new(),
            orders_arc: Arc::new(RwLock::new(Vec::new())),
            canceled_order_ids_arc: Arc::new(RwLock::new(Vec::new())),
            active_orders_arc: Arc::new(active_orders.unwrap_or_default()),
            timers_arc: Arc::new(RwLock::new(Vec::new())),
            cash: extract_decimal(cash)?,
            previous_cash: extract_decimal(previous_cash.unwrap_or(cash))?,
            positions: Arc::new(pos_dec),
            available_positions: Arc::new(avail_dec),
            position_entry_prices: Arc::new(entry_price_dec),
            session: session.unwrap_or(TradingSession::Continuous),
            current_time: current_time.unwrap_or(0),
            closed_trades: closed_trades.unwrap_or_default().into(),
            recent_trades: recent_trades.unwrap_or_default(),
            recent_rejected_orders: Vec::new(),
            recent_expired_orders: Vec::new(),
            recent_finalized_orders: Vec::new(),
            recent_expiry_events: recent_expiry_events.unwrap_or_default(),
            history_buffer: None,
            window_aggregator: None,
            event_tx: None,
            risk_config: risk_config.unwrap_or_default(),
            strategy_id,
            account_equity: account_equity.unwrap_or(0.0),
            account_market_value: account_market_value.unwrap_or(0.0),
            account_notional_value: account_notional_value.unwrap_or(0.0),
            account_used_margin: account_used_margin.unwrap_or(0.0),
            account_unrealized_pnl: account_unrealized_pnl.unwrap_or(0.0),
            account_maintenance_ratio: account_maintenance_ratio.unwrap_or(0.0),
            account_short_market_value: 0.0,
            frozen_cash_inputs: None,
            frozen_cash_value: OnceLock::from(0.0),
            previous_account_equity: previous_account_equity.unwrap_or(0.0),
            previous_account_market_value: previous_account_market_value.unwrap_or(0.0),
            previous_account_notional_value: previous_account_notional_value.unwrap_or(0.0),
            previous_account_used_margin: previous_account_used_margin.unwrap_or(0.0),
            previous_account_unrealized_pnl: previous_account_unrealized_pnl.unwrap_or(0.0),
            previous_account_maintenance_ratio: previous_account_maintenance_ratio.unwrap_or(0.0),
            margin_accrued_interest: margin_accrued_interest.unwrap_or(0.0),
            margin_daily_interest: margin_daily_interest.unwrap_or(0.0),
            instruments: Arc::new(HashMap::new()),
            last_prices: Arc::new(RwLock::new(HashMap::new())),
            trading_day: None,
            sessions: ContextSessions::default(),
            stats_state: Default::default(),
            stats_equity: Decimal::ZERO,
            order_ledger: Arc::default(),
            slot_ownership: None,
            hold_order_events: false,
        })
    }

    /// 本次订单事件检查要通知策略的回调(框架内部使用).
    ///
    /// ``stage=0`` 处理主动撤单 / 拒单 / 过期; 这一段没有要通知的订单时, 在同一次
    /// 调用里接着处理新单 / 在途变化 / 离开在途 / 成交并返回 ``done=True``。
    /// ``stage=1`` 处理后一段(此时读本轮新单, 含第一段回调里下的单)。
    ///
    /// :param stage: 0 或 1
    /// :param finalized_limit: 终态留档上限
    /// :param trade_limit: 成交去重上限
    /// :return: None(无事件) 或 (``[(order, fire_reject), ...]``, ``[trade, ...]``, done)
    #[allow(clippy::type_complexity)]
    fn order_events(
        &self,
        stage: u8,
        finalized_limit: usize,
        trade_limit: usize,
    ) -> PyResult<Option<(Vec<(Order, bool)>, Vec<Trade>, bool)>> {
        use crate::order_ledger::{LedgerLimits, StageAInput, StageBInput};
        // simulate_ticks 的模拟 tick 步: 待派发的内容原样留到下一步(引擎不清空每步列表)。
        if self.hold_order_events && self.orders.is_empty() {
            return Ok(None);
        }
        let limits = LedgerLimits {
            finalized: finalized_limit,
            trade: trade_limit,
        };
        let ownership = self.slot_ownership.as_ref();
        let mut ledger = self.order_ledger.lock().expect("order_ledger 锁被污染");
        let stage_b = |ledger: &mut crate::order_ledger::OrderLedger| {
            ledger.stage_b(
                StageBInput {
                    new_orders: &self.orders,
                    active: &self.active_orders_arc,
                    trades: &self.recent_trades,
                    finalized: &self.recent_finalized_orders,
                },
                ownership,
                limits,
            )
        };
        let pack = |events: Vec<crate::order_ledger::OrderEvent>| {
            events
                .into_iter()
                .map(|e| (e.order, e.fire_reject))
                .collect::<Vec<_>>()
        };
        match stage {
            0 => {
                let first = ledger.stage_a(
                    StageAInput {
                        canceled_ids: &self.canceled_order_ids,
                        active: &self.active_orders_arc,
                        rejected: &self.recent_rejected_orders,
                        expired: &self.recent_expired_orders,
                    },
                    ownership,
                    limits,
                );
                if !first.is_empty() {
                    return Ok(Some((pack(first), Vec::new(), false)));
                }
                let (events, trades) = stage_b(&mut ledger);
                if events.is_empty() && trades.is_empty() {
                    return Ok(None);
                }
                Ok(Some((pack(events), trades, true)))
            }
            1 => {
                let (events, trades) = stage_b(&mut ledger);
                if events.is_empty() && trades.is_empty() {
                    return Ok(None);
                }
                Ok(Some((pack(events), trades, true)))
            }
            other => Err(pyo3::exceptions::PyValueError::new_err(format!(
                "order_events 的 stage 只能是 0 或 1, 收到 {other}"
            ))),
        }
    }

    /// 按订单号查订单(本槽账本在途 → 上下文在途 → 终态留档).
    ///
    /// :param order_id: 订单号
    /// :return: 订单快照, 查不到为 None
    fn find_order(&self, order_id: &str) -> Option<Order> {
        self.order_ledger
            .lock()
            .expect("order_ledger 锁被污染")
            .find(order_id, &self.active_orders_arc)
    }

    /// 把历史缓冲区的保留长度加到至少 ``capacity``(只增不减, 已有数据保留).
    ///
    /// 策略取的历史比保留的多时由框架调用; 多个策略共用一份缓冲区, 别的策略已经
    /// 加长过时这里什么也不做。
    ///
    /// :param capacity: 需要保留的行数
    /// :return: 是否真的加长了(此前保留的不够)
    fn ensure_history_capacity(&self, capacity: usize) -> bool {
        match &self.history_buffer {
            Some(buffer) => buffer
                .write()
                .expect("history_buffer 写锁被污染")
                .ensure_capacity(capacity),
            None => false,
        }
    }

    /// 整体替换若干标的的 K 线历史, 返回回放序列.
    ///
    /// 对 ``bars`` 里出现的每个标的: 清除基础周期历史、全部窗口历史与正在形成的
    /// 窗口, 再按 ``bars`` 重灌(窗口历史与在形成窗口由新数据重新聚合)。新数据比
    /// 当前保留长度长时加长(只增不减)。tick 历史与其他标的不动; 不触发策略回调、
    /// 不撮合、不动账户与持仓。
    ///
    /// 放在 ctx 上而非 Engine 上: 引擎 run() 期间独占可变借用, 回调里再入 Engine
    /// 的方法会 "Already borrowed"; 历史缓冲与窗口聚合器以 Arc<RwLock> 与引擎共享,
    /// 引擎只在写入时短暂持锁, 派发策略回调期间不持有。
    ///
    /// 与 ``Engine.preload_history`` 的差别: 不更新持仓的最大浮盈、浮亏统计(已按
    /// 旧历史统计过的部分不重算)。
    ///
    /// 之后到达的、时间戳不晚于新历史末尾的基础 bar 视为已在历史里: 引擎不再把它
    /// 写入历史、也不再喂窗口聚合器(策略回调照常), 直到该标的出现更晚的 bar。
    ///
    /// 做过日线预热的标的(见 ``Engine.preload_window_history``): 新数据之前的那段
    /// 日线、周线、月线窗口历史由预热日线账本重建, 回放序列里排在该批基础 bar 之前。
    ///
    /// :param bars: 新的历史 K 线, 须已按 (symbol, timestamp) 升序
    /// :param window_seed: 重新拉取的日线(可选): 给出的标的先用它换掉账本再重建,
    ///     复权口径与新数据一致; 不给则沿用账本里已有的日线
    /// :return: ``(回放序列, 被换掉的旧序列)``。回放序列里每根基础 bar 之后紧跟它
    ///     闭合出的窗口 bar(``freq`` 为窗口周期), 与实盘 on_bar 先于 on_window_bar
    ///     的顺序一致。旧序列每条一项 ``(标的, 周期或 None, 旧末尾时间戳, 旧序列里
    ///     晚于新序列末尾的行数)``, 按标的排序、基础序列在前。
    /// :raises RuntimeError: 上下文未绑定引擎的历史缓冲(如开跑前的只读视图)
    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (bars, window_seed=None))]
    fn replace_bar_history(
        &self,
        bars: Vec<Bar>,
        window_seed: Option<Vec<Bar>>,
    ) -> PyResult<(Vec<Bar>, Vec<(String, Option<String>, i64, usize)>)> {
        let (Some(buffer_lock), Some(aggregator_lock)) =
            (&self.history_buffer, &self.window_aggregator)
        else {
            return Err(PyRuntimeError::new_err(
                "replace_bar_history: 上下文未绑定引擎的历史缓冲",
            ));
        };
        let mut depth_by_symbol: HashMap<&str, usize> = HashMap::new();
        let mut first_ts: HashMap<String, i64> = HashMap::new();
        let mut last_ts: HashMap<String, i64> = HashMap::new();
        for bar in &bars {
            *depth_by_symbol.entry(bar.symbol.as_str()).or_insert(0) += 1;
            last_ts
                .entry(bar.symbol.clone())
                .and_modify(|ts| *ts = (*ts).max(bar.timestamp))
                .or_insert(bar.timestamp);
            first_ts
                .entry(bar.symbol.clone())
                .and_modify(|ts| *ts = (*ts).min(bar.timestamp))
                .or_insert(bar.timestamp);
        }
        let mut fresh_seed: HashMap<String, Vec<Bar>> = HashMap::new();
        for bar in window_seed.unwrap_or_default() {
            fresh_seed.entry(bar.symbol.clone()).or_default().push(bar);
        }
        let depth = depth_by_symbol.values().copied().max().unwrap_or(0);
        // 加锁顺序与引擎写入路径一致: 先历史缓冲, 后窗口聚合器。
        let mut buffer = buffer_lock.write().expect("history_buffer 写锁被污染");
        let mut aggregator = aggregator_lock
            .write()
            .expect("window_aggregator 写锁被污染");
        buffer.ensure_capacity(depth);
        let mut symbols: Vec<String> = depth_by_symbol.keys().map(|s| s.to_string()).collect();
        symbols.sort();
        drop(depth_by_symbol);
        let mut taken = Vec::new();
        for symbol in &symbols {
            for (freq, timestamps) in buffer.take_bar_history(symbol) {
                taken.push((symbol.clone(), freq, timestamps));
            }
            aggregator.discard_forming(symbol);
        }
        // 做过日线预热的标的: 先由账本重建新数据之前的日线、周线、月线窗口。
        let mut events = Vec::new();
        for symbol in &symbols {
            let boundary = first_ts.get(symbol).copied().unwrap_or(i64::MAX);
            let through = last_ts.get(symbol).copied().unwrap_or(boundary);
            for window_bar in
                aggregator.reseed(symbol, boundary, through, fresh_seed.remove(symbol))
            {
                buffer.update_window(&window_bar);
                events.push(window_bar);
            }
        }
        events.extend(crate::history::feed_bars(
            &mut buffer,
            &mut aggregator,
            bars,
            |_, _, _, _| {},
        ));
        let mut tails: HashMap<(&str, Option<&str>), i64> = HashMap::new();
        for event in &events {
            tails.insert(
                (event.symbol.as_str(), event.freq.as_deref()),
                event.timestamp,
            );
        }
        for symbol in &symbols {
            if let Some(&tail) = tails.get(&(symbol.as_str(), None)) {
                buffer.mark_replaced(symbol, tail);
            }
        }
        let previous = taken
            .into_iter()
            .map(|(symbol, freq, timestamps)| {
                let last = timestamps.back().copied().unwrap_or(i64::MIN);
                let dropped = match tails.get(&(symbol.as_str(), freq.as_deref())) {
                    Some(&tail) => timestamps.iter().filter(|ts| **ts > tail).count(),
                    None => timestamps.len(),
                };
                (symbol, freq, last, dropped)
            })
            .collect();
        Ok((events, previous))
    }

    /// 某个标的基础周期 K 线历史的全部时间戳(纳秒, 升序).
    ///
    /// 与 ``history(symbol, field, count, None, "bar")`` 取到的行一一对应(同为当前
    /// 序列、不做可见性截断), 供实盘会话按时间戳把内存里的历史与重新拉取的历史对齐。
    ///
    /// :param symbol: 标的代码
    /// :return: 时间戳列表; 该标的没有基础周期 K 线历史(或上下文未绑定历史缓冲)时为 None
    fn bar_history_timestamps(&self, symbol: &str) -> Option<Vec<i64>> {
        let buffer = self.history_buffer.as_ref()?.read().unwrap();
        let history = buffer.get_history(symbol)?;
        Some(history.view().timestamps().collect())
    }

    /// 获取历史数据.
    ///
    /// :param symbol: 标的代码
    /// :param field: 字段名 (open, high, low, close, volume)
    /// :param count: 获取的数据长度
    /// :param end_before_ns: 可选,历史可见性截断时间戳 (纳秒)
    /// :param freq: 序列来源,`"tick"` / `"bar"` / 已订阅的窗口周期(如 `"5min"` / `"1h"` /
    ///     `"1d"`) / `None`(缺省时只在 bar/tick 之间解析,若双流序列并存则报错;窗口序列
    ///     永不被隐式选中;其他未识别取值也会报错,不会兜底成 bar)
    /// :return: numpy array; symbol 在历史缓冲中没有任何记录时为 None, 序列尚未
    ///     建立或当前无可见行时为空数组(左侧补齐由 Python 层处理)
    fn history<'py>(
        &self,
        py: Python<'py>,
        symbol: String,
        field: String,
        count: usize,
        end_before_ns: Option<i64>,
        freq: Option<&str>,
    ) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        if let Some(ref buffer_lock) = self.history_buffer {
            let buffer = buffer_lock.read().unwrap();
            let slice = match resolve_history(&buffer, &symbol, count, end_before_ns, freq)? {
                HistoryResolution::MissingSymbol => return Ok(None),
                HistoryResolution::MissingSeries | HistoryResolution::Empty => {
                    return Ok(Some(PyArray1::from_iter(py, std::iter::empty::<f64>())));
                }
                HistoryResolution::Slice(slice) => slice,
            };
            // "price" 是 tick 的自然字段名, 语义 = tick 容器的 close(成交价)。
            // bar 没有 price 概念, 故仅在实际取的是 tick 容器时放行——
            // 否则按 extra 列查, 查不到报 Invalid field, 与此前的报错行为一致。
            let column = match field.as_str() {
                "price" if slice.use_tick => "close",
                other => other,
            };
            let Some(series) = slice.view.field(column) else {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Invalid field: '{}'. Available extra fields: {:?}",
                    field,
                    slice.view.extra_keys()
                )));
            };
            let py_array = PyArray1::from_iter(
                py,
                series
                    .skip(slice.start)
                    .take(slice.end.saturating_sub(slice.start)),
            );
            return Ok(Some(py_array));
        }
        Ok(None)
    }

    /// 批量获取多个字段的历史数据 (一次跨界返回).
    ///
    /// 语义与逐字段调用 `history` 完全一致(同一份 cutoff/上一交易日快照解析),
    /// 但只锁一次缓冲、只跨一次 FFI 边界,供 `get_history_df` / `get_rolling_data`
    /// 复用以减少调用开销。左侧不足的填充交由 Python 层处理(与 `history` 相同)。
    ///
    /// :param symbol: 标的代码
    /// :param fields: 字段名列表 (open/high/low/close/volume 或额外数值字段)
    /// :param count: 获取的数据长度
    /// :param end_before_ns: 可选,历史可见性截断时间戳 (纳秒)
    /// :param freq: 序列来源,`"tick"` / `"bar"` / 已订阅的窗口周期(如 `"5min"` / `"1h"` /
    ///     `"1d"`) / `None`(缺省时只在 bar/tick 之间解析,若双流序列并存则报错;窗口序列
    ///     永不被隐式选中;其他未识别取值也会报错,不会兜底成 bar)
    /// :return: {field: numpy array}; symbol 在历史缓冲中没有任何记录时为 None,
    ///     序列尚未建立或当前无可见行时各字段为空数组
    fn history_fields<'py>(
        &self,
        py: Python<'py>,
        symbol: String,
        fields: Vec<String>,
        count: usize,
        end_before_ns: Option<i64>,
        freq: Option<&str>,
    ) -> PyResult<Option<HashMap<String, Bound<'py, PyArray1<f64>>>>> {
        if let Some(ref buffer_lock) = self.history_buffer {
            let buffer = buffer_lock.read().unwrap();
            let slice = match resolve_history(&buffer, &symbol, count, end_before_ns, freq)? {
                HistoryResolution::MissingSymbol => return Ok(None),
                HistoryResolution::MissingSeries | HistoryResolution::Empty => {
                    let mut out: HashMap<String, Bound<'py, PyArray1<f64>>> =
                        HashMap::with_capacity(fields.len());
                    for field in fields {
                        out.insert(field, PyArray1::from_iter(py, std::iter::empty::<f64>()));
                    }
                    return Ok(Some(out));
                }
                HistoryResolution::Slice(slice) => slice,
            };
            let mut out: HashMap<String, Bound<'py, PyArray1<f64>>> =
                HashMap::with_capacity(fields.len());
            for field in fields {
                // 与 history() 保持一致: "price" 仅在实际取的是 tick 容器时
                // 等价于 close; bar 路径按 extra 列查, 查不到报 Invalid field。
                let column = match field.as_str() {
                    "price" if slice.use_tick => "close",
                    other => other,
                };
                let Some(series) = slice.view.field(column) else {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "Invalid field: '{}'. Available extra fields: {:?}",
                        field,
                        slice.view.extra_keys()
                    )));
                };
                let py_array = PyArray1::from_iter(
                    py,
                    series
                        .skip(slice.start)
                        .take(slice.end.saturating_sub(slice.start)),
                );
                out.insert(field, py_array);
            }
            return Ok(Some(out));
        }
        Ok(None)
    }

    /// 获取与历史数值逐行对齐的原始时间戳 (纳秒, UTC 基准).
    ///
    /// 与 `history` / `history_fields` 共用 `freq` 来源解析、`end_before_ns` 可见性
    /// 截断(含 previous_view)与尾部 `count` 截断, 因此第 i 个时间戳严格对应同一
    /// 查询下数值数组的第 i 行。未做左侧补齐; 该 symbol 没有任何历史记录时返回
    /// None; 已有记录但请求序列尚未建立(如窗口未闭合)或当前无可见行时返回空数组.
    ///
    /// :param symbol: 标的代码
    /// :param count: 获取的数据长度
    /// :param end_before_ns: 可选, 历史可见性截断时间戳 (纳秒)
    /// :param freq: 序列来源, 同 `history`
    /// :return: int64 numpy array or None
    fn history_timestamps<'py>(
        &self,
        py: Python<'py>,
        symbol: String,
        count: usize,
        end_before_ns: Option<i64>,
        freq: Option<&str>,
    ) -> PyResult<Option<Bound<'py, PyArray1<i64>>>> {
        if let Some(ref buffer_lock) = self.history_buffer {
            let buffer = buffer_lock.read().unwrap();
            match resolve_history(&buffer, &symbol, count, end_before_ns, freq)? {
                HistoryResolution::MissingSymbol => Ok(None),
                HistoryResolution::MissingSeries | HistoryResolution::Empty => {
                    Ok(Some(PyArray1::from_iter(py, std::iter::empty::<i64>())))
                }
                HistoryResolution::Slice(slice) => Ok(Some(PyArray1::from_iter(
                    py,
                    slice
                        .view
                        .timestamps()
                        .skip(slice.start)
                        .take(slice.end.saturating_sub(slice.start)),
                ))),
            }
        } else {
            Ok(None)
        }
    }

    #[getter]
    fn get_last_closed_trade(&self) -> Option<ClosedTrade> {
        self.closed_trades.last().cloned()
    }

    /// 某标的某周期正在形成、尚未闭合的窗口快照; 无则 None。不触发回调。
    ///
    /// 放在 ctx 上而非 Engine 上: 引擎 run() 期间独占可变借用, 回调里再入 Engine
    /// pymethod 会 "Already borrowed"; ctx 走共享的 Arc<RwLock> 读锁即可。
    ///
    /// :param symbol: 标的代码
    /// :param freq: 已订阅的窗口周期(如 "5min" / "1h" / "1d" / "1w")
    /// :return: 在形成窗口的 Bar 快照, 无则 None
    pub fn current_window(&self, symbol: &str, freq: &str) -> Option<Bar> {
        let lock = self.window_aggregator.as_ref()?;
        let aggregator = lock.read().ok()?;
        aggregator.current(symbol, freq)
    }

    /// 运行时绩效统计（口径同 result.metrics，回撤含“当前时刻、当前权益”这一点）。
    ///
    /// 回调期间引擎被 run() 独占借用，不能从回调里调用 Engine 的方法，所以统计状态随
    /// ctx 推过来。unrealized_pnl 取账户浮动盈亏（account_unrealized_pnl）。
    ///
    /// :return: dict，键见 akquant.strategy_stats.StrategyStats
    fn strategy_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::analysis::compute_strategy_stats(
            &self.stats_state,
            Some(self.current_time),
            self.stats_equity,
            self.account_unrealized_pnl,
        )
        .to_pydict(py)
    }

    #[getter]
    fn get_closed_trades(&self) -> Vec<ClosedTrade> {
        self.closed_trades.to_vec()
    }

    /// 当前在途订单快照(往期挂单)。每次读取都从共享 `Arc` 重新克隆成 Python 列表,
    /// 引擎内部不再每根 bar 维护一份 `Vec<Order>` 副本。
    #[getter]
    fn get_active_orders(&self) -> Vec<Order> {
        self.active_orders_arc.as_ref().clone()
    }

    /// 在途订单预占的资金。延后计算的情形下第一次读取时算出并记住。
    #[getter]
    fn get_account_frozen_cash(&self) -> f64 {
        *self.frozen_cash_value.get_or_init(|| {
            let Some(inputs) = &self.frozen_cash_inputs else {
                return 0.0;
            };
            let prices = self.last_prices.read().expect("last_prices 读锁被污染");
            let value = crate::account::frozen_cash(
                &self.positions,
                &self.active_orders_arc,
                &prices,
                &inputs.instruments,
                inputs.stock_margin_ratio_override,
                inputs.option_portfolio_margin,
            )
            .to_f64()
            .unwrap_or_default();
            #[cfg(debug_assertions)]
            debug_assert_eq!(
                value, inputs.expected,
                "延后计算的冻结资金与引擎当场算出的不一致"
            );
            value
        })
    }

    #[getter]
    fn get_cash(&self) -> f64 {
        self.cash.to_f64().unwrap_or_default()
    }

    /// 可用买入力:现金 + 本回调及既有挂单的净预期回笼,投影后按风控口径
    /// 计算 free_margin × (1 - safety_margin)。用于在同一 on_bar 内、卖出后
    /// 为买单定量(卖出资金当日可复用)。
    #[getter]
    fn get_buying_power(&self) -> f64 {
        let portfolio = crate::portfolio::Portfolio {
            cash: self.cash,
            positions: self.positions.clone(),
            available_positions: self.available_positions.clone(),
        };
        let mut pending: Vec<Order> =
            Vec::with_capacity(self.active_orders_arc.len() + self.orders.len());
        pending.extend(self.active_orders_arc.iter().cloned());
        // 被下单前检查拒掉的订单不会成交, 不占买入力
        pending.extend(
            self.orders
                .iter()
                .filter(|order| !self.pre_rejected_order_ids.contains(&order.id))
                .cloned(),
        );
        let prices = self.last_prices.read().expect("last_prices 读锁被污染");
        let projected = crate::risk::common::project_active_orders_into(
            &portfolio,
            &pending,
            &prices,
            &self.instruments,
        );
        let stock_ratio_override = if self.risk_config.is_margin_account() {
            Some(self.risk_config.stock_initial_margin_ratio())
        } else {
            None
        };
        // 保证金账户里已有的期货持仓只计浮动盈亏, 不计名义市值(与 get_account 同口径)
        let futures_notional = crate::account::futures_margin_notional(
            &self.positions,
            &prices,
            &self.instruments,
            &self.risk_config,
        );
        let futures_correction = if self.risk_config.is_margin_account() {
            Decimal::from_f64(self.account_unrealized_pnl).unwrap_or(Decimal::ZERO)
                - futures_notional
        } else {
            Decimal::ZERO
        };
        let free_margin = projected.calculate_free_margin_with_stock_ratio(
            &prices,
            &self.instruments,
            stock_ratio_override,
        ) + futures_correction;
        let safety = Decimal::from_f64(self.risk_config.safety_margin).unwrap_or(Decimal::ZERO);
        let factor = (Decimal::ONE - safety).max(Decimal::ZERO);
        free_margin
            .checked_mul(factor)
            .unwrap_or(Decimal::ZERO)
            .max(Decimal::ZERO)
            .to_f64()
            .unwrap_or_default()
    }

    #[getter]
    fn get_previous_cash(&self) -> f64 {
        self.previous_cash.to_f64().unwrap_or_default()
    }

    #[getter]
    fn get_positions(&self) -> HashMap<String, f64> {
        self.positions
            .iter()
            .filter(|(_, v)| !v.is_zero())
            .map(|(k, v)| (k.clone(), v.to_f64().unwrap_or_default()))
            .collect()
    }

    #[getter]
    fn get_available_positions(&self) -> HashMap<String, f64> {
        self.available_positions
            .iter()
            .filter(|(_, v)| !v.is_zero())
            .map(|(k, v)| (k.clone(), v.to_f64().unwrap_or_default()))
            .collect()
    }

    #[getter]
    fn get_position_entry_prices(&self) -> HashMap<String, f64> {
        self.position_entry_prices
            .iter()
            .map(|(k, v)| (k.clone(), v.to_f64().unwrap_or_default()))
            .collect()
    }

    /// 注册定时器.
    ///
    /// :param timestamp: 触发时间戳 (纳秒)
    /// :param payload: 携带的数据 (如回调函数名)
    fn schedule(&mut self, timestamp: i64, payload: String) -> PyResult<()> {
        crate::model::timer::check_user_timer_payload(&payload)?;
        let normalized = if timestamp.abs() < 1_000_000_000_000 {
            timestamp * 1_000_000_000
        } else {
            timestamp
        };
        if let Ok(mut timers) = self.timers_arc.write() {
            timers.push(Timer {
                timestamp: normalized,
                payload,
                owner: self.strategy_id.clone(),
            });
        }
        Ok(())
    }

    /// 记下一组刚登记的 OCO 订单, 让本次回调里的投影持仓立即按一组计算.
    ///
    /// 引擎要等回调返回后才登记 OCO 组并给成员写组号; 在那之前同一回调里接着调用
    /// ``close_position`` / ``order_target*`` 会把两张互斥的单各算一次。只记在本
    /// 上下文里、只影响投影持仓(可平持仓与 auto 拆腿不变), 下一次回调起以引擎
    /// 写入的组号为准。
    ///
    /// :param first_order_id: 第一张订单 ID
    /// :param second_order_id: 第二张订单 ID
    fn note_oco_group(&mut self, first_order_id: String, second_order_id: String) {
        self.noted_oco_pairs.push((first_order_id, second_order_id));
    }

    /// 取消订单.
    ///
    /// :param order_id: 订单 ID
    fn cancel_order(&mut self, order_id: String) {
        if !self
            .canceled_order_ids
            .iter()
            .any(|existing| existing == &order_id)
        {
            self.canceled_order_ids.push(order_id.clone());
        }
        if let Ok(mut canceled) = self.canceled_order_ids_arc.write() {
            if !canceled.iter().any(|existing| existing == &order_id) {
                canceled.push(order_id);
            }
        }
    }

    /// 买入下单.
    ///
    /// :param symbol: 标的代码
    /// :param quantity: 买入数量 (正数)
    /// :param price: 限价 (可选, 默认为 Market 单)
    /// :param time_in_force: 订单有效期 (可选, 默认 GTC)
    /// :param trigger_price: 触发价格 (可选, 用于止损/止盈单)
    /// :param tag: 订单标签 (可选)
    /// :param pre_reject_reason: 下单前检查给出的拒单原因 (可选); 给了则这张订单
    ///     直接登记为拒单, 不过风控、不撮合
    /// :return: 订单 ID
    #[pyo3(signature = (symbol, quantity, price=None, time_in_force=None, trigger_price=None, tag=None, order_type=None, trail_offset=None, trail_reference_price=None, fill_mode=None, fill_timer_timing=None, fill_slippage_type=None, fill_slippage_value=None, fill_commission_type=None, fill_commission_value=None, allow_quantity_auto_resize=false, position_effect=None, reduce_only=false, pre_reject_reason=None))]
    #[allow(clippy::too_many_arguments)]
    fn buy(
        &mut self,
        symbol: String,
        quantity: &Bound<'_, PyAny>,
        price: Option<&Bound<'_, PyAny>>,
        time_in_force: Option<TimeInForce>,
        trigger_price: Option<&Bound<'_, PyAny>>,
        tag: Option<String>,
        order_type: Option<OrderType>,
        trail_offset: Option<&Bound<'_, PyAny>>,
        trail_reference_price: Option<&Bound<'_, PyAny>>,
        fill_mode: Option<ExecutionMode>,
        fill_timer_timing: Option<String>,
        fill_slippage_type: Option<String>,
        fill_slippage_value: Option<&Bound<'_, PyAny>>,
        fill_commission_type: Option<String>,
        fill_commission_value: Option<&Bound<'_, PyAny>>,
        allow_quantity_auto_resize: bool,
        position_effect: Option<PositionEffect>,
        reduce_only: bool,
        pre_reject_reason: Option<String>,
    ) -> PyResult<String> {
        let qty_decimal = extract_decimal(quantity)?;
        let price_decimal = if let Some(p) = price {
            Some(extract_decimal(p)?)
        } else {
            None
        };
        let trigger_decimal = if let Some(t) = trigger_price {
            Some(extract_decimal(t)?)
        } else {
            None
        };
        let trail_offset_decimal = if let Some(v) = trail_offset {
            Some(extract_decimal(v)?)
        } else {
            None
        };
        let trail_reference_decimal = if let Some(v) = trail_reference_price {
            Some(extract_decimal(v)?)
        } else {
            None
        };
        let resolved_order_type =
            order_type.unwrap_or(match (price.is_some(), trigger_price.is_some()) {
                (true, true) => OrderType::StopLimit,
                (false, true) => OrderType::StopMarket,
                (true, false) => OrderType::Limit,
                (false, false) => OrderType::Market,
            });
        let fill_policy_override = parse_order_fill_policy_override(fill_mode, fill_timer_timing)?;
        let (slippage_type_override, slippage_value_override) =
            parse_order_slippage_override(fill_slippage_type, fill_slippage_value)?;
        let (commission_type_override, commission_value_override) =
            parse_order_commission_override(fill_commission_type, fill_commission_value)?;

        let id = Uuid::new_v4().to_string();
        let order = Order {
            id: id.clone(),
            symbol,
            side: OrderSide::Buy,
            order_type: resolved_order_type,
            quantity: qty_decimal,
            price: price_decimal,
            time_in_force: time_in_force.unwrap_or(TimeInForce::GTC),
            trigger_price: trigger_decimal,
            trail_offset: trail_offset_decimal,
            trail_reference_price: trail_reference_decimal,
            fill_policy_override,
            slippage_type_override,
            slippage_value_override,
            commission_type_override,
            commission_value_override,
            graph_id: None,
            parent_order_id: None,
            order_role: crate::model::OrderRole::Standalone,
            position_effect: position_effect.unwrap_or_default(),
            status: crate::model::OrderStatus::New,
            filled_quantity: Decimal::ZERO,
            average_filled_price: None,
            created_at: self.current_time,
            updated_at: self.current_time,
            commission: Decimal::ZERO,
            tag: tag.unwrap_or_default(),
            reject_reason: String::new(),
            owner_strategy_id: self.strategy_id.clone(),
            allow_quantity_auto_resize,
            reduce_only,
        };
        self.submit_new_order(order, pre_reject_reason);
        Ok(id)
    }

    /// 卖出下单.
    ///
    /// :param symbol: 标的代码
    /// :param quantity: 卖出数量 (正数)
    /// :param price: 限价 (可选, 默认为 Market 单)
    /// :param time_in_force: 订单有效期 (可选, 默认 GTC)
    /// :param trigger_price: 触发价格 (可选, 用于止损/止盈单)
    /// :param tag: 订单标签 (可选)
    /// :param pre_reject_reason: 下单前检查给出的拒单原因 (可选); 给了则这张订单
    ///     直接登记为拒单, 不过风控、不撮合
    /// :return: 订单 ID
    #[pyo3(signature = (symbol, quantity, price=None, time_in_force=None, trigger_price=None, tag=None, order_type=None, trail_offset=None, trail_reference_price=None, fill_mode=None, fill_timer_timing=None, fill_slippage_type=None, fill_slippage_value=None, fill_commission_type=None, fill_commission_value=None, position_effect=None, reduce_only=false, pre_reject_reason=None))]
    #[allow(clippy::too_many_arguments)]
    fn sell(
        &mut self,
        symbol: String,
        quantity: &Bound<'_, PyAny>,
        price: Option<&Bound<'_, PyAny>>,
        time_in_force: Option<TimeInForce>,
        trigger_price: Option<&Bound<'_, PyAny>>,
        tag: Option<String>,
        order_type: Option<OrderType>,
        trail_offset: Option<&Bound<'_, PyAny>>,
        trail_reference_price: Option<&Bound<'_, PyAny>>,
        fill_mode: Option<ExecutionMode>,
        fill_timer_timing: Option<String>,
        fill_slippage_type: Option<String>,
        fill_slippage_value: Option<&Bound<'_, PyAny>>,
        fill_commission_type: Option<String>,
        fill_commission_value: Option<&Bound<'_, PyAny>>,
        position_effect: Option<PositionEffect>,
        reduce_only: bool,
        pre_reject_reason: Option<String>,
    ) -> PyResult<String> {
        let qty_decimal = extract_decimal(quantity)?;
        let price_decimal = if let Some(p) = price {
            Some(extract_decimal(p)?)
        } else {
            None
        };
        let trigger_decimal = if let Some(t) = trigger_price {
            Some(extract_decimal(t)?)
        } else {
            None
        };
        let trail_offset_decimal = if let Some(v) = trail_offset {
            Some(extract_decimal(v)?)
        } else {
            None
        };
        let trail_reference_decimal = if let Some(v) = trail_reference_price {
            Some(extract_decimal(v)?)
        } else {
            None
        };
        let resolved_order_type =
            order_type.unwrap_or(match (price.is_some(), trigger_price.is_some()) {
                (true, true) => OrderType::StopLimit,
                (false, true) => OrderType::StopMarket,
                (true, false) => OrderType::Limit,
                (false, false) => OrderType::Market,
            });
        let fill_policy_override = parse_order_fill_policy_override(fill_mode, fill_timer_timing)?;
        let (slippage_type_override, slippage_value_override) =
            parse_order_slippage_override(fill_slippage_type, fill_slippage_value)?;
        let (commission_type_override, commission_value_override) =
            parse_order_commission_override(fill_commission_type, fill_commission_value)?;

        let id = Uuid::new_v4().to_string();
        let order = Order {
            id: id.clone(),
            symbol,
            side: OrderSide::Sell,
            order_type: resolved_order_type,
            quantity: qty_decimal,
            price: price_decimal,
            time_in_force: time_in_force.unwrap_or(TimeInForce::GTC),
            trigger_price: trigger_decimal,
            trail_offset: trail_offset_decimal,
            trail_reference_price: trail_reference_decimal,
            fill_policy_override,
            slippage_type_override,
            slippage_value_override,
            commission_type_override,
            commission_value_override,
            graph_id: None,
            parent_order_id: None,
            order_role: crate::model::OrderRole::Standalone,
            position_effect: position_effect.unwrap_or_default(),
            status: crate::model::OrderStatus::New,
            filled_quantity: Decimal::ZERO,
            average_filled_price: None,
            created_at: self.current_time,
            updated_at: self.current_time,
            commission: Decimal::ZERO,
            tag: tag.unwrap_or_default(),
            reject_reason: String::new(),
            owner_strategy_id: self.strategy_id.clone(),
            allow_quantity_auto_resize: false,
            reduce_only,
        };
        self.submit_new_order(order, pre_reject_reason);
        Ok(id)
    }

    /// 获取当前持仓数量.
    ///
    /// :param symbol: 标的代码
    /// :return: 持仓数量 (Long为正, Short为负)
    fn get_position(&self, symbol: String) -> f64 {
        self.positions
            .get(&symbol)
            .unwrap_or(&Decimal::ZERO)
            .to_f64()
            .unwrap_or_default()
    }

    /// 获取可平持仓:结算仓扣除在途**平仓/减仓**单占用后的剩余可平量.
    ///
    /// 用于 `buy()` / `sell()` 在 ``position_effect="auto"`` 下拆开平腿。结算仓
    /// 不含同一 on_bar 内已提交、未成交的在途单,直接用它拆腿会把"先平后开"的
    /// 反手第二腿误判成平仓(issue #361)。本方法是 :meth:`get_buying_power`
    /// 的持仓镜像:同样合并 ``active_orders``(往期挂单)+ ``orders``(本回调已提交)。
    ///
    /// **只**投影减仓方向的在途单,不投影在途开仓单——与 vn.py
    /// ``OffsetConverter`` / RQAlpha ``closable`` 一致。在途开仓单未必成交,不投
    /// 影它可使 auto 拆腿偏向判为开仓,即偏向**多预留**保证金(安全侧)。
    ///
    /// :param symbol: 标的代码
    /// :return: 可平方向的剩余持仓 (Long为正, Short为负)
    fn get_closable_position(&self, symbol: String) -> f64 {
        self.project_pending_position(&symbol, true, false)
            .to_f64()
            .unwrap_or_default()
    }

    /// 获取投影持仓:结算仓叠加**全部**在途单的预期效果.
    ///
    /// 用于 ``order_target*`` / ``close_position`` 等目标仓位语义算 delta:它们问
    /// 的是"仓位最终会落在哪",故开仓与平仓在途单都要计入,否则同一 on_bar 内
    /// 连续调用会按同一个结算仓重复下单(如先 ``close_position`` 再
    /// ``order_target_percent`` 会在全平单之外再补一笔卖单,形成超卖)。
    ///
    /// 与 :meth:`get_closable_position` 的取舍不同:那里刻意不投影在途开仓单以
    /// 偏向安全侧;这里必须投影,否则目标仓位不收敛。
    ///
    /// :param symbol: 标的代码
    /// :return: 投影后的持仓数量 (Long为正, Short为负)
    fn get_projected_position(&self, symbol: String) -> f64 {
        self.project_pending_position(&symbol, false, false)
            .to_f64()
            .unwrap_or_default()
    }

    /// 投影持仓, 但不计给定订单号的在途单: 等于"先撤掉这些单"之后的投影持仓.
    ///
    /// 供框架在撤单之前预估平仓数量(先过下单前检查, 通过后才撤保护单)。
    ///
    /// :param symbol: 标的代码
    /// :param order_ids: 不计入的在途单订单号
    /// :return: 投影后的持仓数量 (Long为正, Short为负)
    fn get_projected_position_excluding(&self, symbol: String, order_ids: Vec<String>) -> f64 {
        self.project_pending_position_excluding(&symbol, false, false, &order_ids)
            .to_f64()
            .unwrap_or_default()
    }

    /// 目标仓位(目标不为 0)算差额用的持仓: 投影持仓, 但不计 bracket 止损止盈子单.
    ///
    /// bracket 出场子单只减仓、随持仓了结自动撤销, 它们是对现有持仓的保护, 不是
    /// "已经决定要卖出"的量。按含它们的投影持仓算差额, 持仓 100、子单各 100 时
    /// ``order_target(symbol, 50)`` 会得出"还差 50"而去买入。
    ///
    /// :param symbol: 标的代码
    /// :return: 不计 bracket 出场子单的投影持仓 (Long为正, Short为负)
    fn get_target_base_position(&self, symbol: String) -> f64 {
        self.project_pending_position(&symbol, false, true)
            .to_f64()
            .unwrap_or_default()
    }

    /// 获取当前可用持仓数量.
    ///
    /// :param symbol: 标的代码
    /// :return: 可用持仓数量
    fn get_available_position(&self, symbol: String) -> f64 {
        self.available_positions
            .get(&symbol)
            .unwrap_or(&Decimal::ZERO)
            .to_f64()
            .unwrap_or_default()
    }

    /// 获取当前持仓均价.
    ///
    /// :param symbol: 标的代码
    /// :return: 持仓均价
    fn get_position_entry_price(&self, symbol: String) -> f64 {
        self.position_entry_prices
            .get(&symbol)
            .unwrap_or(&Decimal::ZERO)
            .to_f64()
            .unwrap_or_default()
    }

    /// 品种此刻的交易时段，与撮合同口径：本时间片已解析的优先（含 bar 区间信息）；
    /// 否则当前事件为 bar 时按其区间解析（假定同周期），其他事件按当前时刻解析；
    /// 解析失败或无解析器时为 Continuous。
    ///
    /// :param symbol: 标的代码
    /// :return: 交易时段
    pub fn session_of(&self, symbol: &str) -> TradingSession {
        self.with_session_view(|view| {
            if self.sessions.event_at_instant {
                return view.session_at_point(symbol, self.current_time);
            }
            view.session_for_interval(
                symbol,
                self.sessions.event_interval_start,
                self.current_time,
            )
        })
    }

    /// 是否为会话交易日历上的交易日（无解析器时为 False）。
    ///
    /// :param day: 日期
    pub fn is_trading_day(&self, day: chrono::NaiveDate) -> bool {
        self.sessions
            .session_resolver
            .as_deref()
            .is_some_and(|r| r.is_session_day(day))
    }

    /// 会话交易日历上 ``day`` 之后的下一个交易日；超出日历范围或无解析器时为 None。
    ///
    /// :param day: 日期
    pub fn next_trading_day(&self, day: chrono::NaiveDate) -> Option<chrono::NaiveDate> {
        self.sessions
            .session_resolver
            .as_deref()
            .and_then(|r| r.next_session_day(day).ok())
    }

    /// 引擎切分多周期窗口用的会话解析器与各品种资产类型，供策略内的 ``BarGenerator``
    /// 沿用（与 ``subscribe_bars`` 同一时段表）；无解析器时为 None。
    ///
    /// :return: ``(SessionResolver, {symbol: AssetType})`` 或 None
    #[pyo3(name = "_window_session_context")]
    pub fn window_session_context(
        &self,
    ) -> Option<(
        crate::calendar::python::PySessionResolver,
        HashMap<String, AssetType>,
    )> {
        let resolver = self.sessions.session_resolver.clone()?;
        let asset_types = self
            .window_aggregator
            .as_ref()
            .and_then(|lock| lock.read().ok().map(|a| a.asset_types().clone()))
            .unwrap_or_default();
        Some((
            crate::calendar::python::PySessionResolver::from_arc(resolver),
            asset_types,
        ))
    }

    /// 会话日历是否为全日历兜底（未传 ``trading_calendar`` 且在用时段表全是
    /// ALWAYS_OPEN 这类每天都开的表，周末也算交易日）；无解析器时为 False。
    pub fn uses_all_days_calendar(&self) -> bool {
        self.sessions
            .session_resolver
            .as_deref()
            .is_some_and(|r| r.uses_all_days_fallback())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::BarExtra;

    #[test]
    fn session_view_prefers_slice_then_resolver() {
        let mut slice = HashMap::new();
        slice.insert("A".to_string(), TradingSession::ClosingAuction);
        let view = SessionView {
            slice: Some(&slice),
            resolver: None,
            instruments: None,
        };
        assert_eq!(view.session_for("A", 0), TradingSession::ClosingAuction);
        // 无解析器、不在时间片表中：按连续竞价（兼容无时段信息的单测与旧路径）
        assert_eq!(view.session_for("B", 0), TradingSession::Continuous);
        assert_eq!(
            SessionView::continuous().session_for("X", 0),
            TradingSession::Continuous
        );
    }

    fn ctx_with(sessions: ContextSessions, current_time: i64) -> StrategyContext {
        StrategyContext::new(ContextInit {
            cash: Decimal::ZERO,
            previous_cash: Decimal::ZERO,
            positions: Arc::default(),
            available_positions: Arc::default(),
            position_entry_prices: Arc::default(),
            session: TradingSession::Continuous,
            current_time,
            active_orders: Arc::default(),
            closed_trades: AppendLog::default(),
            recent_trades: Vec::new(),
            recent_rejected_orders: Vec::new(),
            recent_expired_orders: Vec::new(),
            recent_finalized_orders: Vec::new(),
            recent_expiry_events: Vec::new(),
            history_buffer: None,
            window_aggregator: None,
            event_tx: None,
            risk_config: RiskConfig::default(),
            strategy_id: None,
            account_equity: 0.0,
            account_market_value: 0.0,
            account_notional_value: 0.0,
            account_used_margin: 0.0,
            account_unrealized_pnl: 0.0,
            account_maintenance_ratio: 0.0,
            account_short_market_value: 0.0,
            account_frozen_cash: FrozenCash::Known(0.0),
            previous_account_equity: 0.0,
            previous_account_market_value: 0.0,
            previous_account_notional_value: 0.0,
            previous_account_used_margin: 0.0,
            previous_account_unrealized_pnl: 0.0,
            previous_account_maintenance_ratio: 0.0,
            margin_accrued_interest: 0.0,
            margin_daily_interest: 0.0,
            instruments: Arc::default(),
            last_prices: Arc::default(),
            sessions,
            stats_state: Default::default(),
            stats_equity: Decimal::ZERO,
            order_ledger: None,
            slot_ownership: None,
        })
    }

    fn day(y: i32, m: u32, d: u32) -> chrono::NaiveDate {
        chrono::NaiveDate::from_ymd_opt(y, m, d).unwrap()
    }

    fn sh() -> crate::calendar::clock::LocalClock {
        crate::calendar::clock::LocalClock::new(Some("Asia/Shanghai"), 8 * 3600)
    }

    /// 上海本地时间 → UTC 纳秒。
    fn at(d: chrono::NaiveDate, h: u32, mi: u32) -> i64 {
        sh().from_local(d.and_hms_opt(h, mi, 0).unwrap())
    }

    fn futures_resolver(
        calendar: Option<crate::calendar::trading_calendar::TradingCalendar>,
    ) -> Arc<crate::calendar::resolver::SessionResolver> {
        let sessions = vec![(
            "rb".to_string(),
            crate::calendar::schedule::template("CN_FUTURES_DAY").unwrap(),
        )];
        Arc::new(crate::calendar::resolver::SessionResolver::new(sh(), calendar, sessions).unwrap())
    }

    #[test]
    fn session_of_prefers_slice_then_resolver_before_now() {
        let resolver = futures_resolver(None);
        let mut slice = HashMap::new();
        slice.insert("rb2405".to_string(), TradingSession::ClosingAuction);
        let slice = Arc::new(slice);
        let sessions = ContextSessions {
            trading_day: Some(day(2024, 1, 2)),
            session_resolver: Some(resolver.clone()),
            slice_sessions: Arc::downgrade(&slice),
            event_interval_start: None,
            event_at_instant: false,
        };
        let now = at(day(2024, 1, 2), 10, 20);
        let ctx = ctx_with(sessions.clone(), now);
        // 本时间片表优先
        assert_eq!(ctx.session_of("rb2405"), TradingSession::ClosingAuction);
        // 不在表中：解析器按当前时刻（10:15～10:30 休息）
        assert_eq!(ctx.session_of("rb2410"), TradingSession::Break);
        assert_eq!(ctx.trading_day, Some(day(2024, 1, 2)));
        // 按 current_time 前 1ns：恰在 10:15 时仍属上一段连续竞价
        let edge = ctx_with(sessions.clone(), at(day(2024, 1, 2), 10, 15));
        assert_eq!(edge.session_of("rb2410"), TradingSession::Continuous);
        // 当前事件是 bar：未命中时按其区间解析（10:00～10:20 含连续竞价段）
        let bar_ctx = ctx_with(
            ContextSessions {
                event_interval_start: Some(at(day(2024, 1, 2), 10, 0)),
                ..sessions.clone()
            },
            now,
        );
        assert_eq!(bar_ctx.session_of("rb2410"), TradingSession::Continuous);
        assert_eq!(bar_ctx.session_of("rb2405"), TradingSession::ClosingAuction);
        // 区间整段落在休息内时仍是 Break
        let in_break = ctx_with(
            ContextSessions {
                event_interval_start: Some(at(day(2024, 1, 2), 10, 16)),
                ..sessions
            },
            now,
        );
        assert_eq!(in_break.session_of("rb2410"), TradingSession::Break);
        // 表被引擎替换（弱引用失效）后按空表处理
        drop(slice);
        assert_eq!(ctx.session_of("rb2405"), TradingSession::Break);
        // 无解析器
        let bare = ctx_with(ContextSessions::default(), now);
        assert_eq!(bare.session_of("rb2410"), TradingSession::Continuous);
        assert_eq!(bare.trading_day, None);
    }

    #[test]
    fn session_of_at_event_instant_for_lifecycle_events() {
        let resolver = futures_resolver(None);
        let slice = Arc::new(HashMap::new());
        let sessions = ContextSessions {
            session_resolver: Some(resolver),
            slice_sessions: Arc::downgrade(&slice),
            ..ContextSessions::default()
        };
        // 收盘后事件：收盘 15:00 + 1ns
        let after_close = at(day(2024, 1, 2), 15, 0) + 1;
        // 普通定时器口径（前 1ns）恰在收盘那一刻，仍属连续竞价
        let timer_ctx = ctx_with(sessions.clone(), after_close);
        assert_eq!(timer_ctx.session_of("rb2410"), TradingSession::Continuous);
        // 生命周期事件按事件时刻本身：闭市
        let lifecycle_ctx = ctx_with(
            ContextSessions {
                event_at_instant: true,
                ..sessions.clone()
            },
            after_close,
        );
        assert_eq!(lifecycle_ctx.session_of("rb2410"), TradingSession::Closed);
        // 开始交易事件（连续竞价开始 + 1ns）两种口径都是连续竞价
        let before_trading = at(day(2024, 1, 2), 9, 0) + 1;
        let lifecycle_open = ctx_with(
            ContextSessions {
                event_at_instant: true,
                ..sessions
            },
            before_trading,
        );
        assert_eq!(
            lifecycle_open.session_of("rb2410"),
            TradingSession::Continuous
        );
    }

    #[test]
    fn trading_day_queries_use_session_calendar() {
        let cal = crate::calendar::trading_calendar::TradingCalendar::explicit([
            day(2024, 1, 2),
            day(2024, 1, 3),
            day(2024, 1, 5),
        ])
        .unwrap();
        let ctx = ctx_with(
            ContextSessions {
                session_resolver: Some(futures_resolver(Some(cal))),
                ..ContextSessions::default()
            },
            0,
        );
        assert!(ctx.is_trading_day(day(2024, 1, 3)));
        assert!(!ctx.is_trading_day(day(2024, 1, 4)));
        assert_eq!(ctx.next_trading_day(day(2024, 1, 3)), Some(day(2024, 1, 5)));
        assert_eq!(ctx.next_trading_day(day(2024, 1, 4)), Some(day(2024, 1, 5)));
        assert_eq!(ctx.next_trading_day(day(2024, 1, 5)), None);
        let bare = ctx_with(ContextSessions::default(), 0);
        assert!(!bare.is_trading_day(day(2024, 1, 3)));
        assert_eq!(bare.next_trading_day(day(2024, 1, 3)), None);
    }

    const REPLACE_BASE: i64 = 1_704_159_060_000_000_000; // 2024-01-02 09:31:00 +08:00
    const REPLACE_MINUTE: i64 = 60_000_000_000;

    fn replace_bar(symbol: &str, minute: i64, close: i64) -> Bar {
        Bar {
            timestamp: REPLACE_BASE + minute * REPLACE_MINUTE,
            open: Decimal::from(close),
            high: Decimal::from(close),
            low: Decimal::from(close),
            close: Decimal::from(close),
            volume: Decimal::from(1),
            symbol: symbol.to_string(),
            extra: BarExtra::default(),
            freq: None,
            interval_start: None,
        }
    }

    /// 带历史缓冲(容量 `capacity`)与 5 分钟窗口订阅的上下文, 已灌入 X、Y 各 7 根
    /// (09:31～09:37, X 收盘 10～16, Y 收盘 50～56)与 X 的一个 tick。
    fn replace_ctx(capacity: usize) -> StrategyContext {
        let mut ctx = ctx_with(ContextSessions::default(), 0);
        let mut buffer = HistoryBuffer::new(capacity);
        let mut aggregator = crate::data::WindowAggregator::with_clock(None, 8 * 3600);
        aggregator
            .configure(
                vec![crate::data::WindowSubscription::parse(None, "5min", None).unwrap()],
                Some(1),
            )
            .unwrap();
        let bars: Vec<Bar> = (0..7)
            .flat_map(|i| [replace_bar("X", i, 10 + i), replace_bar("Y", i, 50 + i)])
            .collect();
        crate::history::feed_bars(&mut buffer, &mut aggregator, bars, |_, _, _, _| {});
        buffer.update_tick(&crate::model::Tick {
            timestamp: REPLACE_BASE,
            price: Decimal::from(9),
            volume: Decimal::from(1),
            symbol: "X".to_string(),
            book: Default::default(),
        });
        ctx.history_buffer = Some(Arc::new(RwLock::new(buffer)));
        ctx.window_aggregator = Some(Arc::new(RwLock::new(aggregator)));
        ctx
    }

    fn closes(ctx: &StrategyContext, symbol: &str) -> Vec<f64> {
        let buffer = ctx.history_buffer.as_ref().unwrap().read().unwrap();
        buffer
            .get_history(symbol)
            .map(|h| h.closes.iter().copied().collect())
            .unwrap_or_default()
    }

    fn window_closes(ctx: &StrategyContext, symbol: &str) -> Vec<f64> {
        let buffer = ctx.history_buffer.as_ref().unwrap().read().unwrap();
        buffer
            .get_window_history(symbol, "5min")
            .map(|h| h.closes.iter().copied().collect())
            .unwrap_or_default()
    }

    #[test]
    fn replace_bar_history_swaps_base_window_and_forming_of_given_symbols_only() {
        let ctx = replace_ctx(100);
        assert_eq!(window_closes(&ctx, "X"), vec![14.0]);
        assert_eq!(
            ctx.current_window("X", "5min").unwrap().close,
            Decimal::from(16)
        );

        // 新数据: 09:31～09:42 共 12 根, 收盘 100～111
        let bars: Vec<Bar> = (0..12).map(|i| replace_bar("X", i, 100 + i)).collect();
        let (events, previous) = ctx.replace_bar_history(bars, None).unwrap();
        // 旧序列的末尾: 基础 09:37、5 分钟窗口 09:35; 新数据都覆盖到了, 没有丢行
        assert_eq!(
            previous,
            vec![
                ("X".to_string(), None, REPLACE_BASE + 6 * REPLACE_MINUTE, 0),
                (
                    "X".to_string(),
                    Some("5min".to_string()),
                    REPLACE_BASE + 4 * REPLACE_MINUTE,
                    0
                ),
            ]
        );
        // 新历史末尾(09:42)之前的基础 bar 之后再到达时视为已有
        {
            let mut buffer = ctx.history_buffer.as_ref().unwrap().write().unwrap();
            assert!(buffer.covered_by_replacement("X", REPLACE_BASE + 11 * REPLACE_MINUTE));
            assert!(!buffer.covered_by_replacement("Y", REPLACE_BASE));
        }

        // 回放序列: 基础 bar 之后紧跟它闭合出的窗口 bar(09:35、09:40 各一根)
        let window_at: Vec<usize> = events
            .iter()
            .enumerate()
            .filter(|(_, b)| b.freq.is_some())
            .map(|(i, _)| i)
            .collect();
        assert_eq!(events.len(), 14);
        assert_eq!(window_at, vec![5, 11]);

        let expected: Vec<f64> = (0..12).map(|i| (100 + i) as f64).collect();
        assert_eq!(closes(&ctx, "X"), expected);
        // 窗口历史由新数据聚合得到, 在形成窗口(09:41、09:42)被重建
        assert_eq!(window_closes(&ctx, "X"), vec![104.0, 109.0]);
        let forming = ctx.current_window("X", "5min").unwrap();
        assert_eq!(forming.open, Decimal::from(110));
        assert_eq!(forming.close, Decimal::from(111));
        assert_eq!(forming.volume, Decimal::from(2));

        // 其他标的不变: 基础历史、窗口历史、在形成窗口
        let y: Vec<f64> = (0..7).map(|i| (50 + i) as f64).collect();
        assert_eq!(closes(&ctx, "Y"), y);
        assert_eq!(window_closes(&ctx, "Y"), vec![54.0]);
        assert_eq!(
            ctx.current_window("Y", "5min").unwrap().close,
            Decimal::from(56)
        );
        // tick 历史不变
        let buffer = ctx.history_buffer.as_ref().unwrap().read().unwrap();
        let ticks = buffer.get_tick_history("X").unwrap();
        assert_eq!(ticks.closes.iter().copied().collect::<Vec<_>>(), vec![9.0]);
    }

    #[test]
    fn replace_bar_history_drops_stale_forming_window_when_new_data_ends_on_boundary() {
        let ctx = replace_ctx(100);
        assert!(ctx.current_window("X", "5min").is_some());
        // 新数据止于 09:35, 恰好闭合一根窗口: 旧的在形成窗口(09:36、09:37)不得残留
        let bars: Vec<Bar> = (0..5).map(|i| replace_bar("X", i, 100 + i)).collect();
        let (_, previous) = ctx.replace_bar_history(bars, None).unwrap();
        assert!(ctx.current_window("X", "5min").is_none());
        assert_eq!(window_closes(&ctx, "X"), vec![104.0]);
        // 旧基础序列止于 09:37, 新数据止于 09:35: 丢了 2 根; 窗口序列没有丢
        assert_eq!(
            previous,
            vec![
                ("X".to_string(), None, REPLACE_BASE + 6 * REPLACE_MINUTE, 2),
                (
                    "X".to_string(),
                    Some("5min".to_string()),
                    REPLACE_BASE + 4 * REPLACE_MINUTE,
                    0
                ),
            ]
        );
    }

    #[test]
    fn replace_bar_history_grows_capacity_but_never_shrinks_it() {
        let ctx = replace_ctx(8);
        let capacity = |ctx: &StrategyContext| {
            ctx.history_buffer
                .as_ref()
                .unwrap()
                .read()
                .unwrap()
                .default_capacity
        };
        // 新数据 12 根 > 容量 8: 加长到 12, 一根不丢; 其他标的不被清空
        let bars: Vec<Bar> = (0..12).map(|i| replace_bar("X", i, 100 + i)).collect();
        ctx.replace_bar_history(bars, None).unwrap();
        assert_eq!(capacity(&ctx), 12);
        assert_eq!(closes(&ctx, "X").len(), 12);
        assert_eq!(closes(&ctx, "Y").len(), 7);
        // 再换成更短的数据: 容量不缩
        let bars: Vec<Bar> = (0..3).map(|i| replace_bar("X", i, 200 + i)).collect();
        ctx.replace_bar_history(bars, None).unwrap();
        assert_eq!(capacity(&ctx), 12);
        assert_eq!(closes(&ctx, "X"), vec![200.0, 201.0, 202.0]);
    }

    #[test]
    fn bar_history_timestamps_lists_the_base_series_in_order() {
        let ctx = replace_ctx(100);
        let expected: Vec<i64> = (0..7).map(|i| REPLACE_BASE + i * REPLACE_MINUTE).collect();
        assert_eq!(ctx.bar_history_timestamps("X"), Some(expected));
        // 只有 tick、没有 K 线历史的标的与未知标的: None
        assert_eq!(ctx.bar_history_timestamps("Z"), None);
        let bare = ctx_with(ContextSessions::default(), 0);
        assert_eq!(bare.bar_history_timestamps("X"), None);
    }

    #[test]
    fn history_slices_align_base_window_tick_and_cutoff_timestamps() {
        let ctx = replace_ctx(3);
        let buffer = ctx.history_buffer.as_ref().unwrap().read().unwrap();
        let stamps = |slice: &HistorySlice<'_>| -> Vec<i64> {
            slice
                .view
                .timestamps()
                .skip(slice.start)
                .take(slice.end - slice.start)
                .collect()
        };
        let closes = |slice: &HistorySlice<'_>| -> Vec<f64> {
            slice
                .view
                .field("close")
                .unwrap()
                .skip(slice.start)
                .take(slice.end - slice.start)
                .collect()
        };

        // 基础 bar: 容量 3 已把最早的 4 根挤掉, 返回最后 3 根; 数值与时间戳同切片。
        let base = resolve_history_slice(&buffer, "X", 3, None, Some("bar"))
            .unwrap()
            .unwrap();
        let base_stamps: Vec<i64> = (4..7).map(|i| REPLACE_BASE + i * REPLACE_MINUTE).collect();
        assert_eq!(stamps(&base), base_stamps);
        assert_eq!(closes(&base), vec![14.0, 15.0, 16.0]);

        // tick 与窗口序列走各自容器, 返回各自的时间戳与数值。
        let tick = resolve_history_slice(&buffer, "X", 3, None, Some("tick"))
            .unwrap()
            .unwrap();
        assert_eq!(stamps(&tick), vec![REPLACE_BASE]);
        assert_eq!(closes(&tick), vec![9.0]);
        let window = resolve_history_slice(&buffer, "X", 3, None, Some("5min"))
            .unwrap()
            .unwrap();
        assert_eq!(stamps(&window), vec![REPLACE_BASE + 4 * REPLACE_MINUTE]);
        assert_eq!(closes(&window), vec![14.0]);

        // cutoff 落在最新一根之前时改用上一视图: 刚被挤掉的 09:34 行仍在,
        // 09:37 不可见, 返回 [09:34, 09:35, 09:36], 数值 [13, 14, 15]。
        let cutoff = REPLACE_BASE + 6 * REPLACE_MINUTE;
        let previous = resolve_history_slice(&buffer, "X", 3, Some(cutoff), Some("bar"))
            .unwrap()
            .unwrap();
        assert_eq!(
            stamps(&previous),
            (3..6)
                .map(|i| REPLACE_BASE + i * REPLACE_MINUTE)
                .collect::<Vec<_>>()
        );
        assert_eq!(closes(&previous), vec![13.0, 14.0, 15.0]);

        // 可见行不足 count 时只返回已有行(左侧补齐在 Python 层), 不混入不可见行。
        let mid_cutoff = REPLACE_BASE + 5 * REPLACE_MINUTE;
        let short = resolve_history_slice(&buffer, "X", 3, Some(mid_cutoff), Some("bar"))
            .unwrap()
            .unwrap();
        assert_eq!(
            stamps(&short),
            (3..5)
                .map(|i| REPLACE_BASE + i * REPLACE_MINUTE)
                .collect::<Vec<_>>()
        );
        assert_eq!(closes(&short), vec![13.0, 14.0]);

        // 无记录、无可见行: None(与 history/history_fields 的 FFI 返回值一致)。
        assert!(
            resolve_history_slice(&buffer, "Z", 3, None, Some("bar"))
                .unwrap()
                .is_none()
        );
        assert!(
            resolve_history_slice(&buffer, "X", 3, Some(REPLACE_BASE), Some("bar"))
                .unwrap()
                .is_none()
        );
        assert!(
            resolve_history_slice(&buffer, "X", 3, None, Some("1h"))
                .unwrap()
                .is_none()
        );
        // 区分三类空结果: symbol 完全无记录是 MissingSymbol(FFI 返回 None);
        // 标的已有记录但请求窗口尚未建立是 MissingSeries(返回空数组, 正常预热);
        // 序列存在但被 cutoff 隐藏全部行是 Empty(返回空数组, 不误报缺失)。
        assert!(matches!(
            resolve_history(&buffer, "Z", 3, None, Some("bar")).unwrap(),
            HistoryResolution::MissingSymbol
        ));
        assert!(matches!(
            resolve_history(&buffer, "Z", 3, None, Some("1w")).unwrap(),
            HistoryResolution::MissingSymbol
        ));
        assert!(matches!(
            resolve_history(&buffer, "X", 3, Some(REPLACE_BASE), Some("bar")).unwrap(),
            HistoryResolution::Empty
        ));
        assert!(matches!(
            resolve_history(&buffer, "X", 3, None, Some("1h")).unwrap(),
            HistoryResolution::MissingSeries
        ));
    }

    #[test]
    fn replace_bar_history_requires_engine_bound_context() {
        let ctx = ctx_with(ContextSessions::default(), 0);
        assert!(
            ctx.replace_bar_history(vec![replace_bar("X", 0, 1)], None)
                .is_err()
        );
    }

    #[test]
    fn projected_position_excluding_ignores_only_the_listed_orders() {
        use rust_decimal_macros::dec;
        let sell = |id: &str, qty: Decimal| {
            Order::test_new(id, "X", OrderSide::Sell, OrderType::Market, qty)
        };
        let ctx_holding = |orders: Vec<Order>| {
            let mut ctx = ctx_with(ContextSessions::default(), 0);
            ctx.positions = Arc::new(HashMap::from([("X".to_string(), dec!(100))]));
            ctx.active_orders_arc = Arc::new(orders);
            ctx
        };
        let x = || "X".to_string();

        let both = ctx_holding(vec![sell("a", dec!(30)), sell("b", dec!(50))]);
        let only_b = ctx_holding(vec![sell("b", dec!(50))]);
        assert_eq!(both.get_projected_position(x()), 20.0);
        assert_eq!(only_b.get_projected_position(x()), 50.0);

        // 不排除: 与 get_projected_position 相同
        assert_eq!(
            both.get_projected_position_excluding(x(), Vec::new()),
            both.get_projected_position(x())
        );
        // 排除 a: 等于 a 不存在时的投影持仓
        assert_eq!(
            both.get_projected_position_excluding(x(), vec!["a".to_string()]),
            only_b.get_projected_position(x())
        );
        // 不认识的订单号不影响结果
        assert_eq!(
            both.get_projected_position_excluding(x(), vec!["zzz".to_string()]),
            both.get_projected_position(x())
        );
    }

    #[test]
    fn pre_rejected_order_is_not_projected_as_pending() {
        use rust_decimal_macros::dec;
        let mut ctx = ctx_with(ContextSessions::default(), 0);
        ctx.positions = Arc::new(HashMap::from([("X".to_string(), dec!(0))]));
        let rejected = Order::test_new("r", "X", OrderSide::Buy, OrderType::Market, dec!(10));
        ctx.submit_pre_rejected_order(rejected, "too big".to_string());
        // 拒单在提交时命运已定: 不计入投影持仓
        assert_eq!(ctx.get_projected_position("X".to_string()), 0.0);
        // 同一回调里正常提交的委托照常计入
        let normal = Order::test_new("n", "X", OrderSide::Buy, OrderType::Market, dec!(10));
        ctx.orders.push(normal);
        assert_eq!(ctx.get_projected_position("X".to_string()), 10.0);
    }
}
