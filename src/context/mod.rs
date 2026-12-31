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

mod core;
mod history;
#[cfg(feature = "python")]
mod py;
mod state;

#[cfg(test)]
mod tests;
