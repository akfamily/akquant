use chrono::{NaiveDate, Offset, Utc};
use chrono_tz::Tz;
use indicatif::{ProgressBar, ProgressStyle};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};
use pyo3_stub_gen::derive::*;
use rust_decimal::prelude::*;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::{Arc, RwLock};

use crate::account::calculate_account_metrics;
use crate::analysis::{BacktestResult, PositionSnapshot};
use crate::clock::Clock;
use crate::data::DataFeed;
use crate::event_manager::EventManager;
use crate::execution::{RealtimeExecutionClient, SimulatedExecutionClient};
use crate::history::HistoryBuffer;
use crate::market::corporate_action::CorporateActionManager;
use crate::market::manager::MarketManager;
use crate::model::{
    Bar, ExecutionMode, ExecutionPolicyCore, Instrument, Order, PriceBasis, Timer, Trade,
    corporate_action::CorporateAction,
};
use crate::portfolio::Portfolio;
use crate::risk::{RiskConfig, RiskManager};
use crate::settlement::SettlementManager;
use crate::statistics::StatisticsManager;

use super::core::{Engine, StrategySlot};
use super::state::SharedState;
use super::stop_flag::StopFlag;
use super::strategy_handler::{PyStrategy, StrategyHandle};

#[gen_stub_pymethods]
#[pymethods]
impl Engine {
    /// 获取订单列表
    #[getter]
    fn get_orders(&self) -> Vec<Order> {
        self.state.order_manager.get_all_orders()
    }

    /// 获取成交列表
    #[getter]
    fn get_trades(&self) -> Vec<Trade> {
        self.state.order_manager.trades.clone()
    }

    /// 获取投资组合
    #[getter]
    fn get_portfolio(&self) -> Portfolio {
        self.state.portfolio.clone()
    }

    /// 开跑前的账户视图.
    ///
    /// 按引擎此刻的资金、持仓生成一份只读上下文, 供策略在 on_start 里读账户
    /// (此时第一个行情事件还没到, 策略上没有绑定上下文)。调用不改变引擎状态。
    ///
    /// :return: 只用于读取的 StrategyContext
    fn prestart_context(
        &mut self,
        py: Python<'_>,
    ) -> PyResult<Py<crate::context::StrategyContext>> {
        let ctx = self.build_prestart_context();
        Py::new(py, ctx)
    }

    fn get_account_metrics(&self) -> (f64, f64, f64, f64, f64, f64) {
        let prices = self.last_prices.read().expect("last_prices 读锁被污染");
        let metrics = calculate_account_metrics(
            &self.state.portfolio,
            &prices,
            &self.instruments,
            &self.state.order_manager.trade_tracker,
            &self.risk_manager.config,
        );
        (
            metrics.equity.to_f64().unwrap_or_default(),
            metrics.market_value.to_f64().unwrap_or_default(),
            metrics.notional_value.to_f64().unwrap_or_default(),
            metrics.used_margin.to_f64().unwrap_or_default(),
            metrics.unrealized_pnl.to_f64().unwrap_or_default(),
            metrics.maintenance_ratio.to_f64().unwrap_or_default(),
        )
    }

    /// 获取数据源
    #[getter]
    fn get_feed(&self) -> DataFeed {
        self.state.feed.clone()
    }

    /// 获取持仓快照历史
    #[getter]
    fn get_snapshots(&self) -> Vec<(i64, Vec<PositionSnapshot>)> {
        self.statistics_manager.snapshots.clone()
    }

    /// 设置风控配置
    ///
    /// 由于 PyO3 对嵌套结构体的属性访问可能返回副本，
    /// 提供此方法以显式更新风控配置。
    ///
    /// :param config: 新的风控配置
    fn set_risk_config(&mut self, config: RiskConfig) {
        self.risk_manager.config = config;
    }

    fn set_stream_callback(&mut self, callback: Py<PyAny>) {
        self.set_stream_callback_internal(Some(callback));
    }

    fn clear_stream_callback(&mut self) {
        self.set_stream_callback_internal(None);
    }

    /// 注册缺省日历被行情源交易日提示修正时的回调 ``callback(added, removed)``.
    ///
    /// ``added`` / ``removed`` 为累计修正日期列表; 回调在引擎事件处理线程上调用,
    /// 异常只记告警不影响引擎运行。供实盘把日历修正同步给行情网关的收盘钳制解析器。
    fn set_calendar_override_callback(&mut self, callback: Py<PyAny>) {
        self.calendar_override_callback = Some(callback);
    }

    /// 清除日历修正回调。
    fn clear_calendar_override_callback(&mut self) {
        self.calendar_override_callback = None;
    }

    fn emit_stream_event_py(
        &mut self,
        py: Python<'_>,
        event_type: &str,
        symbol: Option<String>,
        level: &str,
        payload: HashMap<String, String>,
    ) {
        super::core::Engine::emit_stream_event_owned(self, py, event_type, symbol, level, payload);
    }

    fn add_timer(&mut self, timestamp: i64, payload: String) -> PyResult<()> {
        crate::model::timer::check_user_timer_payload(&payload)?;
        self.timers.push(Timer {
            timestamp,
            payload,
            owner: None,
        });
        Ok(())
    }

    fn set_stream_options(
        &mut self,
        progress_interval: usize,
        equity_interval: usize,
        batch_size: usize,
        max_buffer: usize,
        error_mode: &str,
        stream_mode: &str,
    ) {
        self.set_stream_options_internal(
            progress_interval,
            equity_interval,
            batch_size,
            max_buffer,
            error_mode,
            stream_mode,
        );
    }

    fn set_default_strategy_id(&mut self, strategy_id: Option<String>) {
        let effective_id = strategy_id.unwrap_or_else(|| "_default".to_string());
        self.default_strategy_id = Some(effective_id.clone());
        self.ensure_strategy_slot_exists();
        self.active_strategy_slot = 0;
        if let Some(slot) = self.strategy_slots.get_mut(0) {
            slot.strategy_id = effective_id;
        }
        self.ensure_strategy_context_capacity();
        if let Some(slot_ctx) = self.strategy_contexts.get_mut(0) {
            *slot_ctx = None;
        }
    }

    fn get_default_strategy_id(&self) -> Option<String> {
        self.default_strategy_id.clone()
    }

    fn register_oco_group(
        &mut self,
        group_id: String,
        first_order_id: String,
        second_order_id: String,
    ) {
        self.state
            .order_manager
            .register_oco_group(group_id, first_order_id, second_order_id);
    }

    #[allow(clippy::too_many_arguments)]
    fn register_bracket_plan(
        &mut self,
        entry_order_id: String,
        stop_trigger_price: Option<f64>,
        take_profit_price: Option<f64>,
        time_in_force: Option<crate::model::TimeInForce>,
        stop_tag: Option<String>,
        take_profit_tag: Option<String>,
    ) {
        let stop_trigger_decimal = stop_trigger_price.and_then(rust_decimal::Decimal::from_f64);
        let take_profit_decimal = take_profit_price.and_then(rust_decimal::Decimal::from_f64);
        self.state.order_manager.register_bracket_plan(
            entry_order_id,
            stop_trigger_decimal,
            take_profit_decimal,
            time_in_force.unwrap_or(crate::model::TimeInForce::GTC),
            stop_tag,
            take_profit_tag,
        );
    }

    fn get_strategy_slot_ids(&self) -> Vec<String> {
        self.strategy_slots
            .iter()
            .map(|slot| slot.strategy_id.clone())
            .collect()
    }

    fn get_strategy_slots(&self) -> Vec<String> {
        self.get_strategy_slot_ids()
    }

    fn get_active_strategy_slot(&self) -> usize {
        self.active_strategy_slot
    }

    fn set_strategy_slots(&mut self, slot_ids: Vec<String>) -> PyResult<()> {
        if slot_ids.is_empty() {
            return Err(PyValueError::new_err("slot_ids cannot be empty"));
        }
        let mut normalized = Vec::with_capacity(slot_ids.len());
        for id in slot_ids {
            let trimmed = id.trim();
            if trimmed.is_empty() {
                return Err(PyValueError::new_err("slot id cannot be empty"));
            }
            if normalized.iter().any(|v: &String| v == trimmed) {
                return Err(PyValueError::new_err(format!(
                    "duplicated slot id: {}",
                    trimmed
                )));
            }
            normalized.push(trimmed.to_string());
        }
        self.strategy_slots = normalized
            .into_iter()
            .map(|strategy_id| StrategySlot { strategy_id })
            .collect();
        self.active_strategy_slot = 0;
        self.default_strategy_id = self
            .strategy_slots
            .first()
            .map(|slot| slot.strategy_id.clone());
        self.strategy_contexts = (0..self.strategy_slots.len()).map(|_| None).collect();
        self.strategy_slot_strategies = (0..self.strategy_slots.len()).map(|_| None).collect();
        Ok(())
    }

    fn set_strategy_for_slot(&mut self, slot_index: usize, strategy: Py<PyAny>) -> PyResult<()> {
        self.ensure_strategy_context_capacity();
        if slot_index >= self.strategy_slots.len() {
            return Err(PyValueError::new_err(format!(
                "slot_index out of range: {}",
                slot_index
            )));
        }
        self.strategy_slot_strategies[slot_index] = Some(PyStrategy::handle(strategy));
        self.strategy_contexts[slot_index] = None;
        Ok(())
    }

    fn clear_strategy_for_slot(&mut self, slot_index: usize) -> PyResult<()> {
        self.ensure_strategy_context_capacity();
        if slot_index >= self.strategy_slots.len() {
            return Err(PyValueError::new_err(format!(
                "slot_index out of range: {}",
                slot_index
            )));
        }
        self.strategy_slot_strategies[slot_index] = None;
        self.strategy_contexts[slot_index] = None;
        Ok(())
    }

    fn set_strategy_max_order_value_limits(
        &mut self,
        limits: HashMap<String, f64>,
    ) -> PyResult<()> {
        let mut normalized = HashMap::new();
        for (strategy_id, value) in limits {
            let trimmed = strategy_id.trim();
            if trimmed.is_empty() {
                return Err(PyValueError::new_err("strategy id cannot be empty"));
            }
            if !value.is_finite() || value < 0.0 {
                return Err(PyValueError::new_err(format!(
                    "invalid max order value for strategy {}: {}",
                    trimmed, value
                )));
            }
            let Some(decimal_value) = Decimal::from_f64(value) else {
                return Err(PyValueError::new_err(format!(
                    "invalid max order value for strategy {}: {}",
                    trimmed, value
                )));
            };
            normalized.insert(trimmed.to_string(), decimal_value);
        }
        self.strategy_max_order_value_limits = normalized;
        Ok(())
    }

    fn set_strategy_max_order_size_limits(&mut self, limits: HashMap<String, f64>) -> PyResult<()> {
        let mut normalized = HashMap::new();
        for (strategy_id, value) in limits {
            let trimmed = strategy_id.trim();
            if trimmed.is_empty() {
                return Err(PyValueError::new_err("strategy id cannot be empty"));
            }
            if !value.is_finite() || value < 0.0 {
                return Err(PyValueError::new_err(format!(
                    "invalid max order size for strategy {}: {}",
                    trimmed, value
                )));
            }
            let Some(decimal_value) = Decimal::from_f64(value) else {
                return Err(PyValueError::new_err(format!(
                    "invalid max order size for strategy {}: {}",
                    trimmed, value
                )));
            };
            normalized.insert(trimmed.to_string(), decimal_value);
        }
        self.strategy_max_order_size_limits = normalized;
        Ok(())
    }

    fn set_strategy_max_position_size_limits(
        &mut self,
        limits: HashMap<String, f64>,
    ) -> PyResult<()> {
        let mut normalized = HashMap::new();
        for (strategy_id, value) in limits {
            let trimmed = strategy_id.trim();
            if trimmed.is_empty() {
                return Err(PyValueError::new_err("strategy id cannot be empty"));
            }
            if !value.is_finite() || value < 0.0 {
                return Err(PyValueError::new_err(format!(
                    "invalid max position size for strategy {}: {}",
                    trimmed, value
                )));
            }
            let Some(decimal_value) = Decimal::from_f64(value) else {
                return Err(PyValueError::new_err(format!(
                    "invalid max position size for strategy {}: {}",
                    trimmed, value
                )));
            };
            normalized.insert(trimmed.to_string(), decimal_value);
        }
        self.strategy_max_position_size_limits = normalized;
        Ok(())
    }

    fn set_strategy_max_daily_loss_limits(&mut self, limits: HashMap<String, f64>) -> PyResult<()> {
        let mut normalized = HashMap::new();
        for (strategy_id, value) in limits {
            let trimmed = strategy_id.trim();
            if trimmed.is_empty() {
                return Err(PyValueError::new_err("strategy id cannot be empty"));
            }
            if !value.is_finite() || value < 0.0 {
                return Err(PyValueError::new_err(format!(
                    "invalid max daily loss for strategy {}: {}",
                    trimmed, value
                )));
            }
            let Some(decimal_value) = Decimal::from_f64(value) else {
                return Err(PyValueError::new_err(format!(
                    "invalid max daily loss for strategy {}: {}",
                    trimmed, value
                )));
            };
            normalized.insert(trimmed.to_string(), decimal_value);
        }
        self.strategy_max_daily_loss_limits = normalized;
        Ok(())
    }

    fn set_strategy_max_drawdown_limits(&mut self, limits: HashMap<String, f64>) -> PyResult<()> {
        let mut normalized = HashMap::new();
        for (strategy_id, value) in limits {
            let trimmed = strategy_id.trim();
            if trimmed.is_empty() {
                return Err(PyValueError::new_err("strategy id cannot be empty"));
            }
            if !value.is_finite() || value < 0.0 {
                return Err(PyValueError::new_err(format!(
                    "invalid max drawdown for strategy {}: {}",
                    trimmed, value
                )));
            }
            let Some(decimal_value) = Decimal::from_f64(value) else {
                return Err(PyValueError::new_err(format!(
                    "invalid max drawdown for strategy {}: {}",
                    trimmed, value
                )));
            };
            normalized.insert(trimmed.to_string(), decimal_value);
        }
        self.strategy_max_drawdown_limits = normalized;
        Ok(())
    }

    fn set_strategy_reduce_only_after_risk(
        &mut self,
        flags: HashMap<String, bool>,
    ) -> PyResult<()> {
        let mut enabled = std::collections::HashSet::new();
        for (strategy_id, flag) in flags {
            let trimmed = strategy_id.trim();
            if trimmed.is_empty() {
                return Err(PyValueError::new_err("strategy id cannot be empty"));
            }
            if flag {
                enabled.insert(trimmed.to_string());
            }
        }
        self.strategy_reduce_only_after_risk = enabled;
        Ok(())
    }

    fn set_strategy_risk_cooldown_bars(&mut self, bars: HashMap<String, usize>) -> PyResult<()> {
        let mut normalized = HashMap::new();
        for (strategy_id, cooldown_bars) in bars {
            let trimmed = strategy_id.trim();
            if trimmed.is_empty() {
                return Err(PyValueError::new_err("strategy id cannot be empty"));
            }
            normalized.insert(trimmed.to_string(), cooldown_bars);
        }
        self.strategy_risk_cooldown_bars = normalized;
        Ok(())
    }

    fn set_strategy_priorities(&mut self, priorities: HashMap<String, i32>) -> PyResult<()> {
        let mut normalized = HashMap::new();
        for (strategy_id, priority) in priorities {
            let trimmed = strategy_id.trim();
            if trimmed.is_empty() {
                return Err(PyValueError::new_err("strategy id cannot be empty"));
            }
            normalized.insert(trimmed.to_string(), priority);
        }
        self.strategy_priorities = normalized;
        Ok(())
    }

    fn set_strategy_risk_budget_limits(&mut self, limits: HashMap<String, f64>) -> PyResult<()> {
        let mut normalized = HashMap::new();
        for (strategy_id, value) in limits {
            let trimmed = strategy_id.trim();
            if trimmed.is_empty() {
                return Err(PyValueError::new_err("strategy id cannot be empty"));
            }
            if !value.is_finite() || value < 0.0 {
                return Err(PyValueError::new_err(format!(
                    "invalid risk budget for strategy {}: {}",
                    trimmed, value
                )));
            }
            let Some(decimal_value) = Decimal::from_f64(value) else {
                return Err(PyValueError::new_err(format!(
                    "invalid risk budget for strategy {}: {}",
                    trimmed, value
                )));
            };
            normalized.insert(trimmed.to_string(), decimal_value);
        }
        self.strategy_risk_budget_limits = normalized;
        Ok(())
    }

    fn set_portfolio_risk_budget_limit(&mut self, limit: Option<f64>) -> PyResult<()> {
        if let Some(value) = limit {
            if !value.is_finite() || value < 0.0 {
                return Err(PyValueError::new_err(format!(
                    "invalid portfolio risk budget: {}",
                    value
                )));
            }
            let Some(decimal_value) = Decimal::from_f64(value) else {
                return Err(PyValueError::new_err(format!(
                    "invalid portfolio risk budget: {}",
                    value
                )));
            };
            self.portfolio_risk_budget_limit = Some(decimal_value);
            return Ok(());
        }
        self.portfolio_risk_budget_limit = None;
        Ok(())
    }

    fn set_risk_budget_mode(&mut self, mode: &str) -> PyResult<()> {
        let normalized = mode.trim().to_ascii_lowercase();
        if normalized != "order_notional" && normalized != "trade_notional" {
            return Err(PyValueError::new_err(
                "risk budget mode must be order_notional or trade_notional",
            ));
        }
        self.risk_budget_mode = normalized;
        Ok(())
    }

    fn set_risk_budget_reset_daily(&mut self, enabled: bool) {
        self.risk_budget_reset_daily = enabled;
    }

    /// 设置实时会话的墙钟截止时刻(纳秒 UTC epoch); None 表示不限
    ///
    /// 到点后主循环**自行结束**, 不依赖行情事件到达 —— 这是真正的墙钟兜底。
    /// 只影响 live 会话; 回测由数据长度决定终点, 不受此影响。
    fn set_session_deadline_ns(&mut self, deadline_ns: Option<i64>) {
        self.session_deadline_ns = deadline_ns.filter(|value| *value > 0);
    }

    /// 设置可编程停止标志(``StopFlag``); None 表示不启用
    ///
    /// 任意线程对标志调用 ``set()`` 后, 会话在主循环的下一次管线步进时按正常
    /// 路径结束(行情停摆时最多等一个等待超时, 约 1 秒), 不抛异常。
    /// ``run_live(stop_flag=...)`` 在 ``run()`` 之前调用本方法。
    fn set_stop_flag(&mut self, stop_flag: Option<&StopFlag>) {
        self.stop_flag = stop_flag.map(StopFlag::shared);
    }

    /// 设置实盘日终结算定时器相对会话收盘的宽限(纳秒, 默认 60 秒)
    ///
    /// 框架内部接口: `run_live(day_close_delay=)` 在 `run()` 之前下发。只影响实盘
    /// (live feed); 回测的收盘定时器恒为收盘 + 1ns。不入存档, 每次会话重新下发。
    ///
    /// :param delay_ns: 宽限纳秒数, 须 >= 0
    /// :raises ValueError: 宽限为负
    #[pyo3(name = "_set_live_day_close_delay_ns")]
    fn set_live_day_close_delay_ns(&mut self, delay_ns: i64) -> PyResult<()> {
        if delay_ns < 0 {
            return Err(PyValueError::new_err(format!(
                "实盘日终结算宽限 day_close_delay 不能为负（收到 {delay_ns} 纳秒），请传入 >= 0 的秒数，如 day_close_delay=60.0"
            )));
        }
        self.live_day_close_delay_ns = delay_ns;
        Ok(())
    }

    /// 设置实盘生命周期锚点(框架内部接口, replay 用)
    ///
    /// `run_live(broker="replay")` 在 `run()` 之前按首个回放事件下发(首个事件 - 1ns)。
    /// 设置后 `run()` 用 `min(墙钟, 锚点)` 代替墙钟排程交易日生命周期, 且锚点所属
    /// 交易日早于锚点的 pre_open / before_trading 照常登记(在首个事件之前触发,
    /// 同回测)。真实实盘不设, 仍按墙钟。不入存档, 每次会话重新下发。
    ///
    /// :param ts_ns: 锚点(纳秒, UTC epoch); ``None`` 清除
    #[pyo3(name = "_set_live_lifecycle_anchor")]
    #[pyo3(signature = (ts_ns))]
    fn set_live_lifecycle_anchor(&mut self, ts_ns: Option<i64>) {
        self.live_lifecycle_anchor_ns = ts_ns;
    }

    /// 声明 replay 最后一个事件的时刻并判定数据结束时是否收尾结算(框架内部接口)
    ///
    /// 最后事件已到其所属交易日的会话收盘时返回 ``True``: 引擎在最后事件处理完后
    /// 等该日收盘定时器结算并派发 on_after_trading, 然后自行结束会话(行情已取空后
    /// 等待超过 5 秒则告警并结束); 调用方不应再在最后事件后中断会话。否则返回
    /// ``False``, 不改变行为(与回测相同, 数据在盘中结束的末日不结算)。须在
    /// `configure_sessions` 之后、`run()` 之前调用。
    ///
    /// :param last_event_ns: 最后一个回放事件的时间戳(纳秒); ``None`` 清除
    /// :return: 是否等待末日结算后结束
    #[pyo3(name = "_set_live_replay_end")]
    #[pyo3(signature = (last_event_ns))]
    pub(crate) fn set_live_replay_end(&mut self, last_event_ns: Option<i64>) -> PyResult<bool> {
        self.live_replay_close = None;
        let Some(last) = last_event_ns else {
            return Ok(false);
        };
        self.ensure_session_resolver()?;
        let resolver = self.session_resolver.clone().expect("已构造");
        let Ok(mut day) = resolver.session_trading_day(last) else {
            return Ok(false);
        };
        // 最后事件在上一交易日的收盘宽限内时归上一交易日（与数据阶段一致）：等它的
        // 收盘定时器结算后再结束，收尾判定不因宽限期内的行情提前。
        if let Ok(prev) = resolver.session_calendar_before(day)
            && let Ok(prev_close) = resolver.session_day_end(prev)
            && super::core::in_close_grace(
                &resolver,
                prev,
                prev_close,
                last,
                self.live_day_close_delay_ns,
            )
        {
            day = prev;
        }
        let Ok(end) = resolver.session_day_end(day) else {
            return Ok(false);
        };
        if last >= end {
            self.live_replay_close = Some(super::core::LiveReplayClose::new(day, last));
            return Ok(true);
        }
        Ok(false)
    }

    /// 取一个运行中合约登记端口
    ///
    /// **必须在 `run()` 之前调用**(同 `signal_port`): 取到的是 channel sender 的
    /// 克隆, 之后即与引擎对象解耦, 可安全交给任意线程。会话中经它投递的合约在引擎
    /// 排空事件通道时登记, 先于同一通道里随后到达的委托; 同名合约按新参数覆盖。
    ///
    /// :return: InstrumentPort 实例
    fn instrument_port(&self) -> crate::instrument_port::InstrumentPort {
        crate::instrument_port::InstrumentPort::new(self.event_manager.sender())
    }

    /// 取一个外部信号注入端口(paper 模式)
    ///
    /// **必须在 `run()` 之前调用**: 取到的是 channel sender 的克隆, 之后即与引擎
    /// 对象解耦, 可安全交给任意线程。会话开始后再调会撞
    /// `RuntimeError: Already borrowed`(`run(&mut self)` 独占借用引擎)。
    ///
    /// 仅适用于 `trading_mode='paper'`: broker_live 下 `RealtimeExecutionClient`
    /// 不报柜台, 经此注入的订单会过风控进 `active_orders` 但永不成交。
    ///
    /// :param strategy_id: 归属策略 id, 风控限额按它路由(缺省 ``_default``)
    /// :return: SignalPort 实例
    #[pyo3(signature = (strategy_id=None))]
    fn signal_port(&self, strategy_id: Option<&str>) -> crate::signal_port::SignalPort {
        let owner = strategy_id
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or("_default")
            .to_string();
        crate::signal_port::SignalPort::new(self.event_manager.sender(), owner)
    }

    /// 初始化回测引擎.
    ///
    /// :return: Engine 实例
    #[new]
    pub fn new() -> Self {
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
            stream_callback: None,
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
            session_config: crate::engine::core::SessionConfig::default(),
        }
    }

    /// 当前交易日（会话级）；尚未开日时为 None。
    #[getter]
    fn current_trading_day(&self) -> Option<NaiveDate> {
        self.current_trading_day
    }

    /// 已完成日终结算的最后交易日；尚未结算时为 None。
    #[getter]
    fn last_settled_trading_day(&self) -> Option<NaiveDate> {
        self.last_settled_trading_day
    }

    /// 当前交易时段配置 ``(sessions, trading_calendar)``；未配置的一项为 None。
    ///
    /// ``sessions`` 的值为模板名，或自定义段列表 ``[(start, end, session[, anchor]), ...]``。
    /// 随存档保存，``run_from_checkpoint`` 未传对应参数时沿用。
    #[getter]
    fn session_config<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Option<Bound<'py, PyDict>>, Option<Vec<NaiveDate>>)> {
        let cfg = &self.session_config;
        let sessions = if cfg.sessions.is_none() && cfg.custom_sessions.is_none() {
            None
        } else {
            let dict = PyDict::new(py);
            for (k, name) in cfg.sessions.iter().flatten() {
                dict.set_item(k, name)?;
            }
            for (k, segs) in cfg.custom_sessions.iter().flatten() {
                let list = PyList::empty(py);
                for seg in segs {
                    let item = match &seg.anchor {
                        Some(a) => PyTuple::new(py, [&seg.start, &seg.end, &seg.session, a])?,
                        None => PyTuple::new(py, [&seg.start, &seg.end, &seg.session])?,
                    };
                    list.append(item)?;
                }
                dict.set_item(k, list)?;
            }
            Some(dict)
        };
        Ok((sessions, cfg.trading_calendar.clone()))
    }

    /// 导出当前状态为二进制数据
    pub(crate) fn get_state_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let history_state = Some(crate::history::HistoryBufferSnapshot::from(
            &*self.history_buffer.read().unwrap(),
        ));
        let snapshot = crate::engine::state::EngineSnapshot {
            current_time: self.clock.timestamp().unwrap_or(0),
            portfolio: self.state.portfolio.clone(),
            order_manager: self.state.order_manager.clone(),
            last_prices: self
                .last_prices
                .read()
                .expect("last_prices 读锁被污染")
                .clone(),
            instruments: self.instruments.clone(),
            initial_cash: Some(self.initial_cash),
            margin_accrued_interest: self.margin_accrued_interest,
            margin_daily_interest: self.margin_daily_interest,
            history_state,
            window_aggregator_state: Some(
                self.window_aggregator
                    .read()
                    .expect("window_aggregator 读锁被污染")
                    .snapshot(),
            ),
            strategy_risk_state: crate::engine::state::StrategyRiskStateSnapshot {
                default_strategy_id: self.default_strategy_id.clone(),
                strategy_slots: self
                    .strategy_slots
                    .iter()
                    .map(|slot| slot.strategy_id.clone())
                    .collect(),
                active_strategy_slot: self.active_strategy_slot,
                strategy_priorities: self.strategy_priorities.clone(),
                strategy_risk_budget_limits: self.strategy_risk_budget_limits.clone(),
                portfolio_risk_budget_limit: self.portfolio_risk_budget_limit,
                strategy_risk_budget_used: self.strategy_risk_budget_used.clone(),
                portfolio_risk_budget_used: self.portfolio_risk_budget_used,
                risk_budget_mode: self.risk_budget_mode.clone(),
                risk_budget_reset_daily: self.risk_budget_reset_daily,
                risk_budget_usage_day: self.risk_budget_usage_day,
                strategy_max_order_value_limits: self.strategy_max_order_value_limits.clone(),
                strategy_max_order_size_limits: self.strategy_max_order_size_limits.clone(),
                strategy_max_position_size_limits: self.strategy_max_position_size_limits.clone(),
                strategy_max_daily_loss_limits: self.strategy_max_daily_loss_limits.clone(),
                strategy_max_drawdown_limits: self.strategy_max_drawdown_limits.clone(),
                strategy_risk_cooldown_bars: self.strategy_risk_cooldown_bars.clone(),
                strategy_risk_cooldown_until_bar: self.strategy_risk_cooldown_until_bar.clone(),
                strategy_reduce_only_after_risk: self.strategy_reduce_only_after_risk.clone(),
                strategy_positions: self.strategy_positions.clone(),
                strategy_cashflows: self.strategy_cashflows.clone(),
                strategy_daily_loss_day: self.strategy_daily_loss_day.clone(),
                strategy_daily_loss_baseline_pnl: self.strategy_daily_loss_baseline_pnl.clone(),
                strategy_last_pnl: self.strategy_last_pnl.clone(),
                strategy_peak_pnl: self.strategy_peak_pnl.clone(),
                strategy_reduce_only_active: self.strategy_reduce_only_active.clone(),
            },
            current_trading_day: self.current_trading_day,
            last_settled_trading_day: self.last_settled_trading_day,
            last_corp_action_date: self.last_corp_action_date,
            session_config: self.session_config.clone(),
            last_event_ts_in_day: self.last_event_ts_in_day,
            order_ledgers: self
                .order_ledgers
                .iter()
                .map(|(id, ledger)| {
                    (
                        id.clone(),
                        ledger.lock().expect("order_ledger 锁被污染").snapshot(),
                    )
                })
                .collect(),
        };
        let bytes =
            crate::engine::state::encode_engine_state(&snapshot).map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// 从二进制数据加载状态
    pub(crate) fn load_state_bytes(&mut self, data: &Bound<'_, PyBytes>) -> PyResult<()> {
        let bytes = data.as_bytes();
        let snapshot = crate::engine::state::decode_engine_state(bytes)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        self.state.portfolio = snapshot.portfolio;
        self.state.order_manager = snapshot.order_manager;
        // 旧快照缺 TradeTracker 的汇总字段，按平仓明细重建
        self.state
            .order_manager
            .trade_tracker
            .rebuild_summary_fields();
        *self.last_prices.write().expect("last_prices 写锁被污染") = snapshot.last_prices;
        self.prices_revision.bump();
        self.instruments = snapshot.instruments;
        self.invalidate_session_resolver();
        self.initial_cash = snapshot.initial_cash.unwrap_or(self.state.portfolio.cash);
        self.margin_accrued_interest = snapshot.margin_accrued_interest;
        self.margin_daily_interest = snapshot.margin_daily_interest;
        let history_buffer = snapshot
            .history_state
            .map(crate::history::HistoryBuffer::from);
        if let Some(buffer) = history_buffer {
            self.history_buffer = Arc::new(RwLock::new(buffer));
        }
        if let Some(window_state) = snapshot.window_aggregator_state {
            self.window_aggregator
                .write()
                .expect("window_aggregator 写锁被污染")
                .restore(window_state);
        }
        self.snapshot_time = snapshot.current_time;
        // 交易日进度：续跑时首个事件若仍在 current_trading_day 内则不再开日；
        // 收盘定时器与跨度由首个事件按当日重新登记。
        self.current_trading_day = snapshot.current_trading_day;
        self.last_settled_trading_day = snapshot.last_settled_trading_day;
        self.last_corp_action_date = snapshot.last_corp_action_date;
        self.session_config = snapshot.session_config;
        self.current_day_span = None;
        self.scheduled_day_close = None;
        self.lifecycle_scheduled_for = None;
        // 当日最后一个已处理行情事件的时间：续跑后的首个事件若开新交易日，上一日结算的
        // Day 单过期豁免（NextOpen 单是否建于最后一个事件）依赖它，置空会让
        // 存档前的 Day 单一律被豁免而在新的一天成交。旧存档无此字段，退回 current_time。
        self.last_event_ts_in_day = snapshot
            .last_event_ts_in_day
            .or((snapshot.current_time > 0).then_some(snapshot.current_time));
        for ledger in self.order_ledgers.values() {
            *ledger.lock().expect("order_ledger 锁被污染") =
                crate::order_ledger::OrderLedger::default();
        }
        for (id, ledger) in snapshot.order_ledgers {
            *self
                .order_ledger_for(&id)
                .lock()
                .expect("order_ledger 锁被污染") =
                crate::order_ledger::OrderLedger::restore(ledger);
        }
        self.default_strategy_id = snapshot.strategy_risk_state.default_strategy_id;
        self.strategy_slots = snapshot
            .strategy_risk_state
            .strategy_slots
            .into_iter()
            .map(|strategy_id| StrategySlot { strategy_id })
            .collect();
        self.active_strategy_slot = snapshot.strategy_risk_state.active_strategy_slot;
        self.strategy_priorities = snapshot.strategy_risk_state.strategy_priorities;
        self.strategy_risk_budget_limits = snapshot.strategy_risk_state.strategy_risk_budget_limits;
        self.portfolio_risk_budget_limit = snapshot.strategy_risk_state.portfolio_risk_budget_limit;
        self.strategy_risk_budget_used = snapshot.strategy_risk_state.strategy_risk_budget_used;
        self.portfolio_risk_budget_used = snapshot.strategy_risk_state.portfolio_risk_budget_used;
        self.risk_budget_mode = snapshot.strategy_risk_state.risk_budget_mode;
        self.risk_budget_reset_daily = snapshot.strategy_risk_state.risk_budget_reset_daily;
        self.risk_budget_usage_day = snapshot.strategy_risk_state.risk_budget_usage_day;
        self.strategy_max_order_value_limits =
            snapshot.strategy_risk_state.strategy_max_order_value_limits;
        self.strategy_max_order_size_limits =
            snapshot.strategy_risk_state.strategy_max_order_size_limits;
        self.strategy_max_position_size_limits = snapshot
            .strategy_risk_state
            .strategy_max_position_size_limits;
        self.strategy_max_daily_loss_limits =
            snapshot.strategy_risk_state.strategy_max_daily_loss_limits;
        self.strategy_max_drawdown_limits =
            snapshot.strategy_risk_state.strategy_max_drawdown_limits;
        self.strategy_risk_cooldown_bars = snapshot.strategy_risk_state.strategy_risk_cooldown_bars;
        self.strategy_risk_cooldown_until_bar = snapshot
            .strategy_risk_state
            .strategy_risk_cooldown_until_bar;
        self.strategy_reduce_only_after_risk =
            snapshot.strategy_risk_state.strategy_reduce_only_after_risk;
        self.strategy_positions = snapshot.strategy_risk_state.strategy_positions;
        self.strategy_cashflows = snapshot.strategy_risk_state.strategy_cashflows;
        self.strategy_daily_loss_day = snapshot.strategy_risk_state.strategy_daily_loss_day;
        self.strategy_daily_loss_baseline_pnl = snapshot
            .strategy_risk_state
            .strategy_daily_loss_baseline_pnl;
        self.strategy_last_pnl = snapshot.strategy_risk_state.strategy_last_pnl;
        self.strategy_peak_pnl = snapshot.strategy_risk_state.strategy_peak_pnl;
        self.strategy_reduce_only_active = snapshot.strategy_risk_state.strategy_reduce_only_active;
        self.ensure_strategy_slot_exists();

        Ok(())
    }

    /// 设置历史数据长度
    ///
    /// :param depth: 历史数据长度
    fn set_history_depth(&mut self, depth: usize) {
        self.history_buffer.write().unwrap().set_capacity(depth);
    }

    pub fn configure_history_depth(&mut self, depth: usize) {
        self.history_buffer
            .write()
            .unwrap()
            .set_capacity_preserve_existing(depth);
    }

    /// 批量灌入历史 K 线, 只写历史缓冲, 不进 pipeline.
    ///
    /// 与行情事件路径的唯一共同点是最终都落到 `HistoryBuffer::update`:
    /// **不触发策略回调、不撮合、不动账户与结算**。用于实盘会话启动时补历史
    /// 窗口(见 docs/superpowers/specs/2026-08-27-live-history-preload-design.md)。
    ///
    /// 调用方须保证 bars 已按 (symbol, timestamp) 升序: 缓冲不排序,
    /// 推入顺序即历史顺序。
    ///
    /// **前置条件**:
    /// 1. 必须在 `set_history_depth()` 之后调用。后者会调 `HistoryBuffer::set_capacity`
    ///    (src/history.rs:179), 执行 `data.clear()` 将已灌入的所有历史数据清空, 且无任何日志。
    ///    安全的做法是调 `configure_history_depth()`, 它调 `set_capacity_preserve_existing`,
    ///    不会清空现有数据。
    /// 2. 容量不能为 0。缓冲容量为 0 时 `HistoryBuffer::update` (src/history.rs:229)
    ///    直接返回, 预热数据会被整批丢弃且同样无声。
    ///
    /// 3. 同时喂窗口聚合器: 须在 `configure_window_subscriptions()` **之后**调用,
    ///    否则预加载期间不会产生任何窗口历史(订阅表为空时聚合器直接返回)。
    ///
    /// 返回回放序列: 每根基础 bar 之后紧跟它闭合出的窗口 bar(`freq` 为窗口周期),
    /// 与实盘 `on_bar` 先于 `on_window_bar` 的派发顺序一致。Python 侧据此在策略
    /// `on_start` 之后逐根回放声明式指标(含 `freq=` 窗口指标), 让历史段与实时段
    /// 由同一批指标实例连续算出。
    ///
    /// :param bars: 历史 K 线列表
    /// :return: 回放序列(基础 bar 与窗口 bar 交错)
    pub fn preload_history(&mut self, bars: Vec<Bar>) -> Vec<Bar> {
        // 窗口按交易日/交易块切分需要会话解析器; 构造失败(配置错误)时只告警,
        // 窗口退回本地时钟切分, 错误会在 run() 开始时报出。
        if let Err(e) = self.ensure_session_resolver() {
            log::warn!(
                "预加载历史: 会话解析器构造失败({e}), 多周期窗口退回按本地时钟切分; 请检查 sessions / trading_calendar 配置"
            );
        }
        let mut buffer = self.history_buffer.write().unwrap();
        let mut aggregator = self
            .window_aggregator
            .write()
            .expect("window_aggregator 写锁被污染");
        // 预加载也要喂窗口聚合器, 否则启动时窗口历史为空、按周期注册的指标要
        // 重新预热(规格 7.2)。闭合出的窗口 bar 只写历史, 不派发回调。
        let trade_tracker = &mut self.state.order_manager.trade_tracker;
        crate::history::feed_bars(&mut buffer, &mut aggregator, bars, |bar, ts, high, low| {
            trade_tracker.observe_history_row(
                &bar.symbol,
                crate::analysis::HistorySeries::Bar,
                ts,
                high,
                low,
            );
        })
    }

    /// 用现成的日线给日线、周线、月线窗口预热, 只写窗口历史与聚合器, 不进 pipeline.
    ///
    /// 每根日线先归一到所属交易日(时间戳改为该日收盘时刻), 再喂给不细于日线的窗口
    /// 订阅: 日线窗口当根闭合, 周、月窗口照常聚合; 末尾在形成的周、月窗口留在聚合器
    /// 里, 由随后的基础 bar 接着并入。**不写基础周期历史、不触发策略回调、不撮合、
    /// 不动账户**。
    ///
    /// 须在 `configure_window_subscriptions()`、`add_data()` 与历史容量设置之后、
    /// `run()` 之前调用。行情源不是实盘数据源时, 时间戳不早于行情源第一个事件的
    /// 日线丢弃(那一天由基础数据自己聚合, 不能算两遍)。
    ///
    /// :param bars: 日线列表(各品种可交错, 内部按时间排序)
    /// :param before: 品种 -> 截止时间戳(UTC 纳秒): 该品种不早于它的日线丢弃。给出的
    ///     品种以它为准, 其余品种按行情源第一个事件(实盘数据源不截断)
    /// :param keep_ledger: 保留预热日线账本, 供会话中 `replace_bar_history` 重建
    ///     窗口历史(实盘会话传 True)
    /// :param through: 品种 -> 随后要灌入的基础历史的末尾时间戳。给出时, `before`
    ///     所在的那个交易日若已被基础历史走完, 该日的日线也采用, 并且该日的基础 bar
    ///     不再并入日线、周线、月线窗口(基础历史常从盘中开始, 这一天以日线为准)
    /// :return: `(闭合的窗口 bar 序列, 因不早于基础数据而丢弃的根数, 因不是交易日、
    ///     无法归属或同品种时间不递增而跳过的根数)`
    /// :raises ValueError: 会话解析器构造失败(sessions / trading_calendar 配置错误)
    #[pyo3(signature = (bars, before=None, keep_ledger=false, through=None))]
    pub fn preload_window_history(
        &mut self,
        mut bars: Vec<Bar>,
        before: Option<HashMap<String, i64>>,
        keep_ledger: bool,
        through: Option<HashMap<String, i64>>,
    ) -> PyResult<(Vec<Bar>, usize, usize)> {
        self.ensure_session_resolver()?;
        let before = before.unwrap_or_default();
        let through = through.unwrap_or_default();
        let boundary = if self.state.feed.is_live() {
            None
        } else {
            self.state.feed.peek_timestamp()
        };
        bars.sort_by(|a, b| {
            a.timestamp
                .cmp(&b.timestamp)
                .then_with(|| a.symbol.cmp(&b.symbol))
        });
        let mut buffer = self.history_buffer.write().unwrap();
        let mut aggregator = self
            .window_aggregator
            .write()
            .expect("window_aggregator 写锁被污染");
        if keep_ledger {
            aggregator.enable_seed_ledger();
        }
        let mut last_seen: HashMap<String, i64> = HashMap::new();
        let mut events = Vec::new();
        let (mut clipped, mut skipped) = (0usize, 0usize);
        for bar in &bars {
            let Some(seed) = aggregator.normalize_daily_seed(bar) else {
                skipped += 1;
                continue;
            };
            let limit = before.get(&seed.symbol).copied().or(boundary);
            if let Some(first) = limit {
                let last = through.get(&seed.symbol).copied();
                if !crate::data::WindowAggregator::seed_admitted(&seed, first, last) {
                    clipped += 1;
                    continue;
                }
                if seed.timestamp >= first {
                    aggregator.set_seed_floor(&seed.symbol, seed.timestamp);
                }
            }
            if last_seen
                .get(&seed.symbol)
                .is_some_and(|last| seed.timestamp <= *last)
            {
                skipped += 1;
                continue;
            }
            last_seen.insert(seed.symbol.clone(), seed.timestamp);
            aggregator.record_seed(&seed);
            for window_bar in aggregator.update_seed(&seed) {
                buffer.update_window(&window_bar);
                events.push(window_bar);
            }
        }
        Ok((events, clipped, skipped))
    }

    /// 配置多周期窗口订阅(由 Python 侧 `Strategy.subscribe_bars` 收集后下发)。
    ///
    /// :param specs: `(symbol 或 None=全部, freq, session_windows 或 None)` 列表
    /// :param base_interval_min: 基础数据周期(分钟); 已知时窗口在标签时刻即时闭合,
    ///     未知时退到「下一根落入新窗口的 bar 到达才闭合」。
    /// 不清空仍被订阅周期的在形成窗口(checkpoint 恢复后再配置时要保留)。
    ///
    /// **必须在 `run()` 之前调用**: `run()` 期间 Rust 持有 Engine 的可变借用,
    /// 从策略回调里再入本方法会 `Already borrowed`。
    #[pyo3(signature = (specs, base_interval_min=None))]
    pub fn configure_window_subscriptions(
        &mut self,
        specs: Vec<(Option<String>, String, Option<Vec<(String, String)>>)>,
        base_interval_min: Option<u32>,
    ) -> PyResult<()> {
        let mut subs = Vec::with_capacity(specs.len());
        for (symbol, freq, sessions) in specs {
            subs.push(
                crate::data::WindowSubscription::parse(symbol, &freq, sessions)
                    .map_err(PyValueError::new_err)?,
            );
        }
        let mut aggregator = self
            .window_aggregator
            .write()
            .expect("window_aggregator 写锁被污染");
        aggregator
            .configure(subs, base_interval_min)
            .map_err(PyValueError::new_err)?;
        // 基础周期未知时, 第一根不带 interval_start 的 bar 到达才告警(带区间的 bar
        // 照样即时闭合, 不该报)。
        aggregator.set_warn_deferred_close(true);
        Ok(())
    }

    /// 设置标的白名单: 只有集合内的标的会被分发给策略。
    ///
    /// 空列表折叠为「未设置」(放行全部) —— Python 侧已在参数解析阶段拒绝空
    /// `symbols`, 此处是防御, 不能让空集合变成「什么都不放行」的静默空回测。
    ///
    /// :param symbols: 白名单标的列表
    fn set_symbol_whitelist(&mut self, symbols: Vec<String>) {
        self.symbol_whitelist = if symbols.is_empty() {
            None
        } else {
            Some(symbols.into_iter().collect())
        };
    }

    /// 回测用 K 线模拟 tick 的开关.
    ///
    /// 打开后, 数据阶段在每根 K 线之前排出四个模拟 tick(开、两个极值、收)驱动
    /// ``on_tick``。只用于回测, 行情源里不得有真实 tick。
    ///
    /// :param enabled: 是否打开
    /// :raises RuntimeError: 行情源是实盘数据源
    fn set_simulate_ticks(&mut self, enabled: bool) -> PyResult<()> {
        if enabled && self.state.feed.is_live() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "simulate_ticks 只用于回测: 行情源是实盘数据源时不能打开",
            ));
        }
        self.simulate_ticks = enabled;
        self.execution_model.set_simulated_ticks(enabled);
        Ok(())
    }

    /// 零量 bar 上排队的订单是否继续挂着.
    ///
    /// 缺省(关闭)按停牌处理: 下一根 bar 成交的订单遇到该标的的零量 bar 被拒。
    /// 打开后, 当前交易日内创建的订单留到下一根有量的 bar 撮合; 更早交易日留下的
    /// 订单照旧拒单。该标的完全没有行情的时间片不受影响, 仍然拒单。
    ///
    /// :param enabled: 是否继续挂着
    fn set_keep_orders_on_zero_volume(&mut self, enabled: bool) {
        self.keep_orders_on_zero_volume = enabled;
    }

    /// 设置时区偏移 (秒)
    ///
    /// :param offset: 偏移秒数 (例如 UTC+8 为 28800)
    pub fn set_timezone(&mut self, offset: i32) {
        self.timezone_offset = offset;
        self.timezone_name = None;
        self.invalidate_session_resolver();
        self.window_aggregator
            .write()
            .expect("window_aggregator 写锁被污染")
            .set_clock(self.timezone_name.as_deref(), self.timezone_offset);
    }

    /// 配置交易时段表与交易日历。
    ///
    /// :param sessions: 代码前缀 → 时段模板名或自定义段列表
    ///     ``[(start, end, session[, anchor]), ...]``；"default" 为全局默认。不传按规则 B
    ///     （中国时区按资产类型取默认，其他时区全天连续）。
    /// :param trading_calendar: 交易日列表；不传时中国时区用内置交易所日历，其他时区的
    ///     非全天候时段表按工作日推算。
    #[pyo3(signature = (sessions=None, trading_calendar=None))]
    fn configure_sessions(
        &mut self,
        sessions: Option<Bound<'_, PyAny>>,
        trading_calendar: Option<Vec<NaiveDate>>,
    ) -> PyResult<()> {
        let specs = match sessions.as_ref().filter(|s| !s.is_none()) {
            Some(obj) => Some(crate::calendar::python::extract_session_specs(obj)?),
            None => None,
        };
        if let Some(specs) = &specs {
            // 只做校验（未知模板名、非法自定义段、重复键）；解析器在 run() 时构造。
            crate::calendar::resolver::build_sessions(specs.clone())
                .map_err(PyValueError::new_err)?;
        }
        if let Some(days) = &trading_calendar
            && days.is_empty()
        {
            return Err(PyValueError::new_err("trading_calendar 不能为空"));
        }
        let (templates, custom) = match specs {
            None => (None, None),
            Some(specs) => {
                let mut templates = Vec::new();
                let mut custom = Vec::new();
                for (key, spec) in specs {
                    match spec {
                        crate::calendar::resolver::SessionSpec::Template(name) => {
                            templates.push((key, name))
                        }
                        crate::calendar::resolver::SessionSpec::Custom(segs) => {
                            custom.push((key, segs))
                        }
                    }
                }
                templates.sort();
                custom.sort_by(|a, b| a.0.cmp(&b.0));
                // 只有自定义项时模板项仍记为 Some(空)，表示用户给了 sessions。
                (Some(templates), (!custom.is_empty()).then_some(custom))
            }
        };
        // 行情源对缺省日历的修正量保留（续跑时由存档载入后再次 configure_sessions）；
        // 只作用于缺省日历，显式日历不受影响。
        let calendar_overrides = std::mem::take(&mut self.session_config.calendar_overrides);
        self.session_config = crate::engine::core::SessionConfig {
            sessions: templates,
            trading_calendar,
            custom_sessions: custom,
            calendar_overrides,
        };
        self.invalidate_session_resolver();
        Ok(())
    }

    /// 按回测数据修正缺省日历.
    ///
    /// 在 :meth:`configure_sessions` 之后、``run()`` 之前调用：``added`` 并入交易日，
    /// ``removed`` 从交易日中剔除，叠加在缺省日历（内置交易所日历或工作日）上，并随
    /// 存档保存。传了 ``trading_calendar`` 时不生效（显式日历以用户为准）。调用后本次
    /// 运行不再发“按工作日推算交易日”的告警。
    ///
    /// :param added: 数据里有行情、缺省日历却不是交易日的日期
    /// :param removed: 缺省日历按工作日推算、数据里所有标的都没有行情的日期
    pub fn set_calendar_adjustments(&mut self, added: Vec<NaiveDate>, removed: Vec<NaiveDate>) {
        let overrides = &mut self.session_config.calendar_overrides;
        for day in removed {
            overrides.remove(day);
        }
        for day in added {
            overrides.add(day);
        }
        self.calendar_from_data = true;
        self.invalidate_session_resolver();
    }

    /// 时刻所属的交易日.
    ///
    /// 按当前时段表与交易日历（含行情源对缺省日历的修正）求 ``timestamp_ns`` 所属的
    /// 会话交易日：收盘之后的时刻属于下一交易日。只读，可在 ``run()`` 之前或之后调用。
    /// 纯日历查询：不考虑实盘收盘宽限（宽限期内的行情在运行中仍归当日，见
    /// ``run_live(day_close_delay=)``；此处按日历属下一交易日）。
    ///
    /// :param timestamp_ns: 时刻（UTC 纳秒）
    /// :return: 所属交易日
    /// :raises ValueError: 时段配置非法，或时刻超出 ``trading_calendar`` 覆盖范围
    fn trading_day_at(&mut self, timestamp_ns: i64) -> PyResult<NaiveDate> {
        self.ensure_session_resolver()?;
        self.session_resolver
            .as_ref()
            .expect("已构造")
            .session_trading_day(timestamp_ns)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// 设置时区名称.
    ///
    /// :param timezone: IANA 时区名称 (例如 "Asia/Shanghai", "UTC", "US/Eastern")
    pub fn set_timezone_name(&mut self, timezone: &str) -> PyResult<()> {
        let tz_name = timezone.trim();
        let tz: Tz = tz_name
            .parse()
            .map_err(|_| PyValueError::new_err(format!("Invalid timezone: {}", timezone)))?;
        self.timezone_offset = Utc::now()
            .with_timezone(&tz)
            .offset()
            .fix()
            .local_minus_utc();
        self.timezone_name = Some(tz_name.to_string());
        self.invalidate_session_resolver();
        self.window_aggregator
            .write()
            .expect("window_aggregator 写锁被污染")
            .set_clock(self.timezone_name.as_deref(), self.timezone_offset);
        Ok(())
    }

    /// 设置年化天数因子.
    ///
    /// :param days: 年化使用的天数。A 股等传统市场用 252，数字货币 24/7 市场用 365。
    pub fn set_days_per_year(&mut self, days: f64) {
        self.days_per_year = days;
    }

    /// 设置年化无风险利率.
    ///
    /// :param rate: 年化无风险利率 (例如 0.02 表示 2%)。默认 0.0。
    pub fn set_risk_free_rate(&mut self, rate: f64) {
        self.risk_free_rate = rate;
    }

    /// 启用模拟执行 (回测模式)
    ///
    /// 默认模式。在内存中撮合订单。
    fn use_simulated_execution(&mut self) {
        self.execution_model = Box::new(SimulatedExecutionClient::new());
        // 换撮合器不丢 simulate_ticks 开关
        self.execution_model
            .set_simulated_ticks(self.simulate_ticks);
    }

    /// 启用实盘执行 (CTP/Broker 模式)
    ///
    /// 模拟对接 CTP 或其他 Broker API。
    /// 在此模式下，订单会被标记为 Submitted 并等待回调 (目前仅模拟发送)。
    fn use_realtime_execution(&mut self) {
        self.execution_model = Box::new(RealtimeExecutionClient::new());
        self.execution_model
            .set_simulated_ticks(self.simulate_ticks);
    }

    /// 注册自定义撮合器 (Python)
    ///
    /// :param asset_type: 资产类型
    /// :param matcher: Python 撮合器对象 (需实现 match 方法)
    fn register_custom_matcher(&mut self, asset_type: crate::model::AssetType, matcher: Py<PyAny>) {
        use crate::execution::PyExecutionMatcher;
        let py_matcher = Box::new(PyExecutionMatcher::new(matcher));
        self.execution_model
            .register_matcher(asset_type, py_matcher);
    }

    fn set_fill_mode(&mut self, mode: ExecutionMode, timer_timing: &str) -> PyResult<()> {
        let timing = timer_timing.trim().to_ascii_lowercase();
        if timing != "same_cycle" && timing != "next_event" {
            return Err(PyValueError::new_err(
                "timer_timing must be one of: same_cycle, next_event",
            ));
        }
        self.set_execution_policy_core(ExecutionPolicyCore::from_legacy(mode, &timing));
        Ok(())
    }

    fn get_fill_policy(&self) -> (String, u8, String) {
        let policy = self.execution_policy_core();
        let basis = match policy.price_basis {
            PriceBasis::Open => "open",
            PriceBasis::Close => "close",
            PriceBasis::Ohlc4 => "ohlc4",
            PriceBasis::Hl2 => "hl2",
        }
        .to_string();
        (
            basis,
            policy.bar_offset,
            policy.temporal_as_str().to_string(),
        )
    }

    /// 启用 SimpleMarket (7x24小时, T+0, 无税, 简单佣金)
    ///
    /// :param commission_rate: 佣金率
    fn use_simple_market(&mut self, commission_rate: f64) {
        self.market_manager.use_simple_market(commission_rate);
    }

    fn use_simple_market_policy(&mut self, commission_type: String, commission_value: f64) {
        self.market_manager
            .use_simple_market_policy(commission_type, commission_value);
    }

    /// 启用 ChinaMarket (支持 T+1/T+0, 印花税, 过户费, 交易时段等)
    fn use_china_market(&mut self) {
        self.market_manager.use_china_market();
    }

    /// 启用/禁用 T+1 交易规则 (仅针对 ChinaMarket)
    ///
    /// :param enabled: 是否启用 T+1
    /// :type enabled: bool
    /// 各交易日生命周期事件是否派发给策略（框架在 run 开始时按是否有策略重写了
    /// 对应钩子设置，缺省全为 True）。
    ///
    /// 为 False 的盘前/开始交易事件只在引擎内部消费；收盘后事件为 False 时只在有
    /// 过期单或到期事件要送达时派发。
    ///
    /// :param pre_open: 是否派发盘前事件（on_pre_open）
    /// :param before_trading: 是否派发开始交易事件（on_before_trading）
    /// :param after_trading: 是否派发收盘后事件（on_after_trading）
    fn set_lifecycle_hooks_dispatch(
        &mut self,
        pre_open: bool,
        before_trading: bool,
        after_trading: bool,
    ) {
        self.lifecycle_hooks_dispatch = super::core::LifecycleHooksDispatch {
            pre_open,
            before_trading,
            after_trading,
        };
    }

    /// 添加公司行为 (除权除息)
    ///
    /// :param action: 公司行为对象
    fn add_corporate_action(&mut self, action: CorporateAction) {
        self.corporate_action_manager.add(action);
    }

    /// 启用中国期货市场默认配置
    /// - 切换到 ChinaMarket
    /// - 设置 T+0
    fn use_china_futures_market(&mut self) {
        self.market_manager.use_china_futures_market();
    }

    fn process_option_expiry(&mut self, _local_date: NaiveDate) {
        // Deprecated: logic moved to SettlementManager
    }

    /// 设置股票费率规则 (按交易金额比例)
    ///
    /// :param commission_rate: 佣金率 (如 0.0003)
    /// :param stamp_tax: 印花税率 (如 0.001)
    /// :param transfer_fee: 过户费率 (如 0.00002)
    /// :param min_commission: 最低佣金 (如 5.0)
    pub fn set_stock_fee_rules(
        &mut self,
        commission_rate: f64,
        stamp_tax: f64,
        transfer_fee: f64,
        min_commission: f64,
    ) {
        self.market_manager.set_stock_fee_rules(
            commission_rate,
            stamp_tax,
            transfer_fee,
            min_commission,
        );
    }

    pub fn set_stock_fee_policy(
        &mut self,
        commission_type: String,
        commission_value: f64,
        stamp_tax: f64,
        transfer_fee: f64,
        min_commission: f64,
    ) {
        self.market_manager.set_stock_fee_policy(
            commission_type,
            commission_value,
            stamp_tax,
            transfer_fee,
            min_commission,
        );
    }

    /// 设置股票印花税时间表
    ///
    /// 按成交日(引擎时区下的日期)取税率: 取生效日不晚于成交日的最后一项, 早于
    /// 第一项的取第一项。空表即只用 ``set_stock_fee_rules`` 给的固定税率。须在
    /// ``use_china_market`` / ``use_simple_market`` 之后调用(切换市场会重置)。
    ///
    /// :param schedule: ``(生效日, 税率)`` 列表, 顺序不限
    pub fn set_stock_stamp_tax_schedule(&mut self, schedule: Vec<(NaiveDate, f64)>) {
        self.market_manager.set_stock_stamp_tax_schedule(schedule);
    }

    /// 设置期货费率规则.
    ///
    /// :param commission_rate: 佣金数值: ``percent`` 时为费率(如 0.0001),
    ///                         ``fixed`` 时为每笔固定金额(元),
    ///                         ``per_unit`` 时为每手固定金额(元/手)
    /// :param commission_type: 佣金口径: "percent"(按成交额, 缺省) /
    ///                         "fixed"(每笔) / "per_unit"(按手)
    #[pyo3(signature = (commission_rate, commission_type=None))]
    pub fn set_futures_fee_rules(&mut self, commission_rate: f64, commission_type: Option<String>) {
        self.market_manager.set_futures_fee_rules(
            commission_rate,
            commission_type.unwrap_or_else(|| "percent".to_string()),
        );
    }

    /// 设置期货品种前缀费率规则.
    ///
    /// :param symbol_prefix: 品种前缀 (如 RB, IF)
    /// :param commission_rate: 佣金数值, 含义同 ``set_futures_fee_rules``
    /// :param commission_type: 佣金口径, 含义同 ``set_futures_fee_rules``
    #[pyo3(signature = (symbol_prefix, commission_rate, commission_type=None))]
    pub fn set_futures_fee_rules_by_prefix(
        &mut self,
        symbol_prefix: String,
        commission_rate: f64,
        commission_type: Option<String>,
    ) {
        self.market_manager.set_futures_fee_rules_by_prefix(
            symbol_prefix,
            commission_rate,
            commission_type.unwrap_or_else(|| "percent".to_string()),
        );
    }

    /// 设置股票/基金含滑点成交价的边界
    ///
    /// :param clamp_to_bar: 为真时 bar 撮合的成交价钳在当根 ``[最低价, 最高价]`` 内
    fn set_stock_slippage_price_bounds(&mut self, clamp_to_bar: bool) {
        self.execution_model
            .set_stock_slippage_price_bounds(clamp_to_bar);
    }

    /// 设置涨跌停撮合拦截
    ///
    /// :param enabled: 是否启用; 启用后从 bar 的自定义数值列读取涨跌停价
    /// :param mode: ``"strict"`` 触板即拦(缺省) / ``"one_word"`` 一字板才拦
    /// :param limit_up_key: 涨停价在 bar 自定义字段里的列名
    /// :param limit_down_key: 跌停价在 bar 自定义字段里的列名
    fn set_stock_price_limit_options(
        &mut self,
        enabled: bool,
        mode: &str,
        limit_up_key: &str,
        limit_down_key: &str,
    ) {
        self.execution_model.set_stock_price_limit_options(
            enabled,
            mode,
            limit_up_key,
            limit_down_key,
        );
    }

    /// 设置基金费率规则
    ///
    /// :param commission_rate: 佣金率
    /// :param transfer_fee: 过户费率
    /// :param min_commission: 最低佣金
    fn set_fund_fee_rules(&mut self, commission_rate: f64, transfer_fee: f64, min_commission: f64) {
        self.market_manager
            .set_fund_fee_rules(commission_rate, transfer_fee, min_commission);
    }

    /// 设置基金费率策略(佣金口径同 ``set_stock_fee_policy``)
    ///
    /// 只作用于中国市场配置; 简单市场下所有资产共用一份费率。基金印花税不变。
    ///
    /// :param commission_type: 佣金口径: "percent"(按成交额) / "fixed"(每笔) / "per_unit"(按数量)
    /// :param commission_value: 佣金数值
    /// :param transfer_fee: 过户费率
    /// :param min_commission: 最低佣金
    fn set_fund_fee_policy(
        &mut self,
        commission_type: String,
        commission_value: f64,
        transfer_fee: f64,
        min_commission: f64,
    ) {
        self.market_manager.set_fund_fee_policy(
            commission_type,
            commission_value,
            transfer_fee,
            min_commission,
        );
    }

    /// 设置单个标的的费用覆盖(对应 InstrumentConfig 的四个费用字段), 未传的项沿用市场配置
    ///
    /// :param symbol: 标的代码
    /// :param commission_rate: 佣金率
    /// :param min_commission: 最低佣金
    /// :param stamp_tax_rate: 印花税率(卖出)
    /// :param transfer_fee_rate: 过户费率
    #[pyo3(signature = (symbol, commission_rate=None, min_commission=None, stamp_tax_rate=None, transfer_fee_rate=None))]
    fn set_instrument_fee_override(
        &mut self,
        symbol: String,
        commission_rate: Option<f64>,
        min_commission: Option<f64>,
        stamp_tax_rate: Option<f64>,
        transfer_fee_rate: Option<f64>,
    ) {
        let d = |v: Option<f64>| v.and_then(Decimal::from_f64);
        self.market_manager.set_instrument_fee_override(
            &symbol,
            crate::market::fee_override::FeeOverride {
                commission_rate: d(commission_rate),
                min_commission: d(min_commission),
                stamp_tax: d(stamp_tax_rate),
                transfer_fee: d(transfer_fee_rate),
            },
        );
    }

    /// 设置期权费率规则(元/张)
    ///
    /// :param commission_per_contract: 券商佣金
    /// :param exchange_fee_per_contract: 交易经手费
    /// :param clearing_fee_per_contract: 交易结算费
    /// :param exercise_fee_per_contract: 行权结算费
    /// :param sell_open_exempt: 卖出开仓是否免收经手费与结算费
    fn set_option_fee_rules(
        &mut self,
        commission_per_contract: f64,
        exchange_fee_per_contract: f64,
        clearing_fee_per_contract: f64,
        exercise_fee_per_contract: f64,
        sell_open_exempt: bool,
    ) {
        self.market_manager
            .set_option_fee_rules(crate::market::manager::option_fee_config(
                commission_per_contract,
                exchange_fee_per_contract,
                clearing_fee_per_contract,
                exercise_fee_per_contract,
                sell_open_exempt,
            ));
    }

    /// 设置按品种前缀的期权费率规则(元/张), 参数含义同 set_option_fee_rules
    #[allow(clippy::too_many_arguments)]
    fn set_options_fee_rules_by_prefix(
        &mut self,
        symbol_prefix: String,
        commission_per_contract: f64,
        exchange_fee_per_contract: f64,
        clearing_fee_per_contract: f64,
        exercise_fee_per_contract: f64,
        sell_open_exempt: bool,
    ) {
        self.market_manager.set_options_fee_rules_by_prefix(
            symbol_prefix,
            crate::market::manager::option_fee_config(
                commission_per_contract,
                exchange_fee_per_contract,
                clearing_fee_per_contract,
                exercise_fee_per_contract,
                sell_open_exempt,
            ),
        );
    }

    /// 设置加密货币费率规则 (按金额比例)
    ///
    /// :param commission_rate: 佣金率 (如 0.001)
    fn set_crypto_fee_rules(&mut self, commission_rate: f64) {
        // Crypto fees are usually percentage based, similar to Stock/Future
        // For now, reuse stock fee rules logic or future logic?
        // Let's assume simple percentage fee for now.
        // Actually, we should probably add specific methods in MarketManager.
        // For now, let's map it to stock rules but with zero tax/transfer fee.
        self.market_manager
            .set_stock_fee_rules(commission_rate, 0.0, 0.0, 0.0);
    }

    /// 设置外汇费率规则 (按金额比例)
    ///
    /// :param commission_rate: 佣金率 (如 0.00005)
    fn set_forex_fee_rules(&mut self, commission_rate: f64) {
        self.market_manager
            .set_stock_fee_rules(commission_rate, 0.0, 0.0, 0.0);
    }

    /// 设置滑点模型
    ///
    /// :param type: 滑点类型 ("fixed"、"percent"、"ticks" 或 "zero")
    /// :param value: 滑点值 (固定金额、比例如 0.001、或跳数; "ticks" 按各标的
    ///               自己的 tick_size 换算)
    fn set_slippage(&mut self, type_: String, value: f64) -> PyResult<()> {
        let val = Decimal::from_f64(value).unwrap_or(Decimal::ZERO);
        match type_.as_str() {
            "fixed" => {
                self.execution_model
                    .set_slippage_model(Box::new(crate::execution::FixedSlippage { delta: val }));
            }
            "percent" => {
                self.execution_model
                    .set_slippage_model(Box::new(crate::execution::PercentSlippage { rate: val }));
            }
            "ticks" => {
                self.execution_model
                    .set_slippage_model(Box::new(crate::execution::TickSlippage { ticks: val }));
            }
            "zero" | "none" => {
                self.execution_model
                    .set_slippage_model(Box::new(crate::execution::ZeroSlippage));
            }
            _ => {
                return Err(PyValueError::new_err(
                    "Invalid slippage type. Use 'fixed', 'percent', 'ticks', or 'zero'",
                ));
            }
        }
        Ok(())
    }

    /// 设置成交量限制
    ///
    /// :param limit: 限制比例 (0.0-1.0), 0.0 为不限制
    fn set_volume_limit(&mut self, limit: f64) {
        self.execution_model.set_volume_limit(limit);
    }

    /// 添加交易标的
    ///
    /// :param instrument: 交易标的对象
    /// :type instrument: Instrument
    pub fn add_instrument(&mut self, instrument: Instrument) {
        self.instruments
            .insert(instrument.symbol().to_string(), instrument);
        // 在用时段表随标的集合变化，下次 run() 重建解析器。
        self.invalidate_session_resolver();
    }

    /// 设置初始资金
    ///
    /// :param cash: 初始资金数额
    /// :type cash: float
    pub fn set_cash(&mut self, cash: f64) {
        let val = Decimal::from_f64(cash).unwrap_or(Decimal::ZERO);
        self.state.portfolio.cash = val;
        self.initial_cash = val;
    }

    /// 设置绩效统计使用的初始基线资金，不修改当前组合现金
    ///
    /// :param cash: 作为绩效基线的初始权益
    /// :type cash: float
    pub fn set_initial_cash_reference(&mut self, cash: f64) {
        self.initial_cash = Decimal::from_f64(cash).unwrap_or(Decimal::ZERO);
    }

    /// 添加数据源
    ///
    /// :param feed: 数据源对象
    /// :type feed: DataFeed
    fn add_data(&mut self, feed: DataFeed) {
        self.state.feed = feed;
    }

    /// 批量添加 K 线数据
    ///
    /// :param bars: K 线列表
    fn add_bars(&mut self, bars: Vec<Bar>) -> PyResult<()> {
        self.state.feed.add_bars(bars)
    }

    /// 运行回测
    ///
    /// :param strategy: 策略对象
    /// :param show_progress: 是否显示进度条
    /// :type strategy: object
    /// :type show_progress: bool
    /// :return: 回测结果摘要
    /// :rtype: str
    fn run(
        &mut self,
        py: Python<'_>,
        strategy: &Bound<'_, PyAny>,
        show_progress: bool,
    ) -> PyResult<String> {
        let handle = PyStrategy::handle(strategy.clone().unbind());
        self.run_with_strategy(py, &handle, show_progress)
    }

    /// 运行时绩效统计；用于 run() 返回之后（如 on_stop）。期末点的补法与 get_results 相同。
    ///
    /// :return: dict，键见 akquant.strategy_stats.StrategyStats
    fn strategy_stats<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (terminal, close_prices) = self.terminal_result_point();
        // 读锁与 &mut self.statistics_manager 是不相交的字段借用，不必复制价格表。
        let latest = self.last_prices.read().expect("last_prices 读锁被污染");
        let prices = close_prices.as_ref().unwrap_or(&*latest);
        self.statistics_manager
            .stats_snapshot(
                &self.state.portfolio,
                &self.instruments,
                prices,
                &self.state.order_manager,
                &self.risk_manager.config,
                self.initial_cash,
                terminal,
            )
            .to_pydict(py)
    }

    /// 获取回测结果
    ///
    /// :return: BacktestResult
    fn get_results(&self) -> BacktestResult {
        // 实盘会话在收盘后结束时, 期末点钳到收盘并按收盘时刻的最新价计价。
        let (terminal, close_prices) = self.terminal_result_point();
        let latest = self.last_prices.read().expect("last_prices 读锁被污染");
        let prices = close_prices.as_ref().unwrap_or(&*latest);
        self.statistics_manager.generate_backtest_result(
            &self.state.portfolio,
            &self.instruments,
            prices,
            &self.state.order_manager,
            &self.risk_manager.config,
            self.initial_cash,
            terminal,
            self.timezone_name.clone(),
            self.timezone_offset,
            self.days_per_year,
            self.risk_free_rate,
            self.trading_day_ends.clone(),
        )
    }
}

impl Engine {
    /// 主策略与全部槽位策略的 `on_start` 都执行完之后, 把共享历史缓冲区加到它们
    /// 要求的最大深度(只增不减, 已有数据保留)。
    ///
    /// 开跑前那次 `configure_history_depth` 只读主策略、且早于主策略的 `on_start`:
    /// 实盘里主策略的 `on_start` 在 `run()` 内触发, 槽位策略的 `on_start` 由 Python
    /// 侧在 `run()` 之前调, 直接用 `Engine.run` 时同理 —— 这些地方设的深度都要靠
    /// 这里补上, 否则缓冲区停在默认容量(1 行)。回测的 `on_start` 早在 `run()`
    /// 之前、各策略深度已统一下发, 这里不会再加长。读法与开跑前那次相同。
    fn ensure_history_depth_after_start(&mut self, py: Python<'_>, strategy: &StrategyHandle) {
        let depth = std::iter::once(strategy.history_depth(py))
            .chain(
                self.strategy_slot_strategies
                    .iter()
                    .flatten()
                    .map(|slot_strategy| slot_strategy.history_depth(py)),
            )
            .flatten()
            .max();
        if let Some(depth) = depth {
            self.history_buffer
                .write()
                .expect("history_buffer 写锁被污染")
                .ensure_capacity(depth);
        }
    }

    /// 用给定策略跑完一次会话(回测或实盘)。Python 的 `Engine.run` 是它的薄包装;
    /// Rust 侧可直接传入任意 [`StrategyHandler`](super::strategy_handler::StrategyHandler) 实现。
    pub(crate) fn run_with_strategy(
        &mut self,
        py: Python<'_>,
        strategy: &StrategyHandle,
        show_progress: bool,
    ) -> PyResult<String> {
        // 延迟撤单只在一步之内存在: 上一次 run() 若因异常中途退出可能留有残余,
        // 这些订单号属于已结束的会话, 丢弃而不是带进本次运行。
        self.deferred_cancels.clear();
        // 会话解析器（交易日归属、收盘时刻）在数据循环前构造，配置错误在这里报出。
        self.ensure_session_resolver()?;
        // 每次运行一次：未传交易日历、按工作日推算时告警（节假日会被当作交易日）。
        self.warn_if_default_calendar();

        // 续跑：存档里的在途订单只恢复进了订单管理器，撮合器是新建的、没有它们，
        // 这里按提交顺序补登记，否则这些订单续跑后永远不会成交。
        // 普通回测开始时 active_orders 为空，这里什么也不做。
        let mut unregistered: Vec<crate::model::Order> = self
            .state
            .order_manager
            .active_orders
            .iter()
            .filter(|o| !self.execution_model.knows_order(&o.id))
            .cloned()
            .collect();
        unregistered.sort_by_key(|o| o.created_at);
        for order in unregistered {
            self.execution_model.on_order(order);
        }

        // 交易日生命周期（on_pre_open / on_before_trading）排程。回测：首个行情事件
        // （有预热窗口时取不早于正式开始时刻）所属交易日，此后每个交易日结算后按下一个
        // 行情事件串联；续跑时存档时刻及之前的已触发过，跳过。实盘：按墙钟排当日
        // （或下一交易日），此后每次 before_trading 触发时排下一交易日；replay 设了
        // 锚点时按锚点（首个回放事件）所属交易日排，该日全部时点照常登记。
        //
        // 续跑时存档所在交易日尚未结算(数据在盘中结束): 先补登记该日收盘定时器,
        // 使它在续跑段的下一交易日盘前之前按收盘时刻结算并触发 on_after_trading,
        // 与连续跑一致; 否则要等下一交易日首个事件开日时才补结算。续跑段仍在
        // 该日内时, 首个事件不再重复登记(scheduled_day_close)。
        self.schedule_resumed_day_close()?;
        if self.state.feed.is_live() {
            let wall = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
            // replay 锚定首个回放事件(见 `_set_live_lifecycle_anchor`); 真实实盘按墙钟。
            match self.live_lifecycle_anchor_ns {
                Some(anchor) if anchor < wall => self.schedule_live_lifecycle_anchored(anchor)?,
                _ => self.schedule_live_lifecycle(wall)?,
            }
        } else if let Some(first_ts) = self.state.feed.peek_timestamp() {
            let anchor = self
                .active_start_time_ns
                .map_or(first_ts, |start| first_ts.max(start));
            self.schedule_lifecycle_for_event(anchor, self.snapshot_time)?;
        }

        // 策略要求的历史缓冲深度(Python 策略的 `_history_depth`)。
        if let Some(depth) = strategy.history_depth(py) {
            self.configure_history_depth(depth);
        }

        strategy.on_start(py)?;
        self.ensure_history_depth_after_start(py, strategy);

        // Progress Bar Initialization
        // 传入 symbol_whitelist: 过滤生效后被丢弃标的独占的时间戳不该计入
        // total, 否则进度条会永远跑不满(见 `DataClient::progress_len_hint`
        // 文档)。此时 `set_symbol_whitelist` 已在 `engine.run()` 之前调用过
        // (Python 侧 engine.py 的两个下发点都在 `engine.run()` 之前), 这里
        // 读到的是最终生效的白名单。
        let total_progress_steps = self
            .state
            .feed
            .progress_len_hint(self.symbol_whitelist.as_ref())
            .unwrap_or(0);
        let pb = if show_progress {
            let pb = if total_progress_steps > 0 {
                let pb = ProgressBar::new(total_progress_steps as u64);
                pb.set_style(
                    ProgressStyle::default_bar()
                        .template(
                            "{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} ({eta})",
                        )
                        .unwrap()
                        .progress_chars("#>-"),
                );
                pb
            } else {
                let pb = ProgressBar::new_spinner();
                pb.set_style(
                    ProgressStyle::default_spinner()
                        .template("{spinner:.green} [{elapsed_precise}] {pos} events processed")
                        .unwrap(),
                );
                pb
            };
            Some(pb)
        } else {
            None
        };
        self.progress_bar = pb;
        self.progress_total_steps = total_progress_steps;
        self.start_stream_run(py, Some(total_progress_steps));

        // Record initial equity
        if self.state.feed.peek_timestamp().is_some() {
            let prices = self.last_prices.read().expect("last_prices 读锁被污染");
            let _equity = self
                .state
                .portfolio
                .calculate_equity(&prices, &self.instruments);
        }

        // Initialize Pipeline
        let mut pipeline = self.build_pipeline();

        // Run Pipeline
        // 账户指标缓存只在管线运行期间启用(见字段说明); 进出都清掉, 不带旧值。
        self.account_metrics_memo = None;
        self.account_metrics_memo_enabled = true;
        let run_instruments = Arc::new(self.instruments.clone());
        // 策略上下文在首次回调时创建并跨 run() 复用, 其中的合约表与风控配置是创建时
        // 的快照; 两次 run() 之间它们可能被改过(add_instrument / set_risk_config),
        // 这里给已有的上下文换成当前的。
        for ctx in self.strategy_contexts.iter().flatten() {
            let mut ctx = ctx.borrow_mut(py);
            ctx.instruments = Arc::clone(&run_instruments);
            ctx.risk_config = self.risk_manager.config.clone();
        }
        self.run_instruments = Some(run_instruments);
        let pipeline_result = pipeline.run(self, py, strategy);
        self.execution_model.flush_run_summary();
        self.run_instruments = None;
        self.account_metrics_memo_enabled = false;
        self.account_metrics_memo = None;
        if let Err(e) = pipeline_result {
            // `KeyboardInterrupt` 是 live 会话的正常优雅停止路径(见
            // `_runner.py::_apply_bounded_event_limit` 文档): Ctrl+C、SIGTERM
            // (`_termination_signal_guard`)、`duration` 到期、以及
            // `bounded_event_total`(replay 等有限行情源结束 live 会话的唯一机制)
            // 都是从策略回调内部抛出 `PyErr`, 沿 `PipelineRunner::run()` 早退
            // 冒泡到这里。这类"错误"其实是收尾信号, 因此在把它继续向上传播
            // (让 `_runner.py` 的 `except KeyboardInterrupt` 走既有 live 清理)
            // 之前, 要先补上正常路径本该做的尾部窗口 flush, 否则尾部未满窗口
            // 会静默丢失。其它异常类型维持原样, 不做 flush、立即返回。
            if e.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py)
                && let Err(flush_err) = self.flush_window_tail(py, strategy)
            {
                return Err(flush_err);
            }
            let mut payload: HashMap<String, String> = HashMap::new();
            payload.insert("message".to_string(), e.to_string());
            super::core::Engine::emit_stream_event_owned(self, py, "error", None, "error", payload);
            self.finish_stream_run(py, "failed", Some(&e.to_string()));
            // Clean up pb if error
            self.progress_bar = None;
            return Err(e);
        }

        // 会话结束: 闭合全部尾部未满窗口并派发(规格 5.3)。写历史与派发顺序同数据阶段。
        // 注意: flush 之后在形成窗口为空, 随后 save_checkpoint 存下的聚合器状态也为空;
        // 续跑时尾部区间会重新形成一根同标签窗口(文档写明, 见 Task 8)。
        self.flush_window_tail(py, strategy)?;

        self.flush_terminal_pending_order_events(py, strategy)?;

        // Final cleanup
        self.state.order_manager.cleanup_finished_orders();

        // 会话收尾。日终结算(含到期)挂在交易日收盘定时器上: 回测里最后一个交易日的
        // 数据走到收盘时, 收盘定时器在数据耗尽后照常触发, 结算已完成, 这里只需把那次
        // 结算产生的到期事件派发给策略(收尾时已没有下一个回调入口; Python 侧按事件键去重)。
        //
        // 当前交易日尚未结算(回测数据在盘中结束、实盘/paper 在收盘前停止)时保持原收尾
        // 逻辑: 补做到期结算 ——
        // 结算平时在交易日收盘时触发, 会话在收盘前结束就等不到那一刻。
        // 判据是 execution_model.is_live()
        // (仅 RealtimeExecutionClient 对接 broker 时为 true): broker 实盘不做——实盘到期
        // 由柜台处理; run_live 的 paper/replay 走 SimulatedExecutionClient, is_live()
        // 为 false, 会话结束时同样补结算(若在到期日当天停止, 用的是当时已知的最新价而非
        // 真正的到期日收盘价)。补结算与日常路径一致: 记合成成交、发 `expiry` 流事件、
        // 派发 on_expiry。
        let current_day_unsettled = self.current_day_unsettled();
        if current_day_unsettled
            && !self.execution_model.is_live()
            && let Some(last_date) = self.current_trading_day
            && let Some(next_date) = last_date.succ_opt()
        {
            let prices = self
                .last_prices
                .read()
                .expect("last_prices 读锁被污染")
                .clone();
            let expiry_timestamp = self.terminal_result_timestamp().unwrap_or(0);
            let settlement = self.settlement_manager.settle_expiries(
                next_date,
                &mut self.state.portfolio,
                &mut self.state.order_manager.trade_tracker,
                &self.instruments,
                &prices,
                &self.market_manager,
                &self.risk_manager.config,
                expiry_timestamp,
                self.bar_count,
            );
            for event in &settlement.events {
                log::info!(
                    target: "akquant::settlement",
                    "回测结束时补结算到期持仓: {} 数量 {} 现金流 {} 费用 {}",
                    event.symbol,
                    event.quantity_closed,
                    event.cash_flow,
                    event.fee
                );
            }
            if !settlement.deferred.is_empty() {
                log::warn!(
                    target: "akquant::settlement",
                    "回测结束时仍有 {} 个到期期权因缺少标的价格未能结算: {}",
                    settlement.deferred.len(),
                    settlement.deferred.join(", ")
                );
            }
            // 收尾时已没有下一根 bar 来触发常规回调入口, 这里直接发流事件并派发 on_expiry。
            self.recent_expiry_events = settlement
                .events
                .iter()
                .map(crate::context::ExpiryEvent::from_executed)
                .collect();
            self.emit_expiry_stream_events(py);
            self.flush_terminal_expiry_events(py, strategy)?;
        } else {
            self.flush_terminal_expiry_events(py, strategy)?;
        }

        // 最终快照只在当前交易日未结算时记; 已结算则当日收盘快照已存在。实盘在
        // 收盘宽限期内结束时记在收盘、按收盘时刻的最新价(见 terminal_result_point)。
        if current_day_unsettled
            && let (Some(timestamp), close_prices) = self.terminal_result_point()
        {
            let latest = self.last_prices.read().expect("last_prices 读锁被污染");
            let prices = close_prices.as_ref().unwrap_or(&*latest);
            self.statistics_manager.record_snapshot(
                timestamp,
                &self.state.portfolio,
                &self.instruments,
                prices,
                &self.state.order_manager.trade_tracker,
                &self.risk_manager.config,
            );
        }

        if let Some(pb) = &self.progress_bar {
            pb.finish_with_message("Backtest completed");
        }

        // 白名单在事件分发时丢弃标的外事件全程无声(见 `whitelist_filtered_
        // event_count` 字段文档) —— 会话结束时补一条汇总 info, 不逐事件打印。
        // `DataFeed` 对象输入下 Python 前置过滤覆盖不到, 这是用户唯一能看到
        // "引擎丢了多少事件"的地方。
        if self.whitelist_filtered_event_count > 0 {
            log::info!(
                target: "akquant::engine::symbol_whitelist",
                "symbol_whitelist 已在引擎层丢弃 {} 个不在白名单内的行情事件",
                self.whitelist_filtered_event_count
            );
        }

        // 闭市时段告警全局限 CLOSED_SESSION_WARN_LIMIT 条(见 data.rs), 超出的在这里汇总。
        let closed_symbols = self.closed_session_warned.len();
        if closed_symbols > super::core::CLOSED_SESSION_WARN_LIMIT {
            log::warn!(
                "闭市时段行情汇总：本次回测共 {} 个标的、{} 条行情落在闭市时段，期间不会撮合成交；只逐一告警了前 {} 个标的，其余 {} 个未逐一告警。原因与改法见上面的闭市时段告警（检查时间戳时区，或用 sessions= 指定时段模板）",
                closed_symbols,
                self.closed_session_event_count,
                super::core::CLOSED_SESSION_WARN_LIMIT,
                closed_symbols - super::core::CLOSED_SESSION_WARN_LIMIT
            );
        }

        let count = self.bar_count;
        self.finish_stream_run(py, "completed", None);
        self.progress_bar = None;

        Ok(format!(
            "Backtest finished. Processed {} events. Total Trades: {}",
            count,
            self.state.order_manager.trades.len()
        ))
    }
}
