use super::*;
use crate::context::StrategyContext;

impl Engine {
    pub(crate) fn ensure_strategy_context_capacity(&mut self) {
        self.ensure_strategy_slot_exists();
        while self.strategy_contexts.len() < self.strategy_slots.len() {
            self.strategy_contexts.push(None);
        }
        #[cfg(feature = "python")]
        while self.strategy_context_py.len() < self.strategy_slots.len() {
            self.strategy_context_py.push(None);
        }
        while self.strategy_slot_strategies.len() < self.strategy_slots.len() {
            self.strategy_slot_strategies.push(None);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn get_or_create_strategy_context(
        &mut self,
        slot_index: usize,
        active_orders: Arc<Vec<Order>>,
        step_trades: Vec<Trade>,
        step_rejected_orders: Vec<Order>,
        previous_cash: Decimal,
        previous_account_metrics: AccountMetrics,
    ) -> ContextHandle {
        self.ensure_strategy_context_capacity();
        let sessions = self.context_sessions();
        let account_metrics = self.current_account_metrics();
        let stats_state = crate::analysis::StatsState {
            trades: self.state.order_manager.trade_tracker.summary(),
            drawdown: self.statistics_manager.drawdown_state(self.initial_cash),
            initial_cash: self.initial_cash,
        };
        let position_entry_prices = self.build_position_entry_prices();
        let frozen_cash = self.frozen_cash_for_context(&active_orders);
        if let Some(handle) = self
            .strategy_contexts
            .get(slot_index)
            .and_then(|ctx| ctx.clone())
        {
            handle
                .lock()
                .expect("strategy context 锁被污染")
                .update_state(crate::context::ContextUpdate {
                    cash: self.state.portfolio.cash,
                    previous_cash,
                    positions: self.state.portfolio.positions.clone(),
                    available_positions: self.state.portfolio.available_positions.clone(),
                    position_entry_prices,
                    session: self.clock.session,
                    current_time: self.context_timestamp(),
                    active_orders,
                    closed_trades: self.state.order_manager.trade_tracker.closed_trades.clone(),
                    recent_trades: step_trades,
                    recent_rejected_orders: step_rejected_orders,
                    recent_expired_orders: self
                        .state
                        .order_manager
                        .current_step_expired_orders
                        .clone(),
                    recent_finalized_orders: self
                        .state
                        .order_manager
                        .current_step_finalized_orders
                        .clone(),
                    recent_expiry_events: self.recent_expiry_events.clone(),
                    account_equity: account_metrics.equity.to_f64().unwrap_or_default(),
                    account_market_value: account_metrics.market_value.to_f64().unwrap_or_default(),
                    account_notional_value: account_metrics
                        .notional_value
                        .to_f64()
                        .unwrap_or_default(),
                    account_used_margin: account_metrics.used_margin.to_f64().unwrap_or_default(),
                    account_unrealized_pnl: account_metrics
                        .unrealized_pnl
                        .to_f64()
                        .unwrap_or_default(),
                    account_maintenance_ratio: account_metrics
                        .maintenance_ratio
                        .to_f64()
                        .unwrap_or_default(),
                    account_short_market_value: account_metrics
                        .short_market_value
                        .to_f64()
                        .unwrap_or_default(),
                    account_frozen_cash: frozen_cash,
                    previous_account_equity: previous_account_metrics
                        .equity
                        .to_f64()
                        .unwrap_or_default(),
                    previous_account_market_value: previous_account_metrics
                        .market_value
                        .to_f64()
                        .unwrap_or_default(),
                    previous_account_notional_value: previous_account_metrics
                        .notional_value
                        .to_f64()
                        .unwrap_or_default(),
                    previous_account_used_margin: previous_account_metrics
                        .used_margin
                        .to_f64()
                        .unwrap_or_default(),
                    previous_account_unrealized_pnl: previous_account_metrics
                        .unrealized_pnl
                        .to_f64()
                        .unwrap_or_default(),
                    previous_account_maintenance_ratio: previous_account_metrics
                        .maintenance_ratio
                        .to_f64()
                        .unwrap_or_default(),
                    margin_accrued_interest: self
                        .margin_accrued_interest
                        .to_f64()
                        .unwrap_or_default(),
                    margin_daily_interest: self.margin_daily_interest.to_f64().unwrap_or_default(),
                    last_prices: Arc::clone(&self.last_prices),
                    sessions,
                    stats_state,
                    stats_equity: account_metrics.equity,
                });
            return handle;
        }

        let strategy_id = self
            .strategy_slots
            .get(slot_index)
            .map(|slot| slot.strategy_id.clone());
        let ledger_key = strategy_id
            .clone()
            .unwrap_or_else(|| "_default".to_string());
        let order_ledger = self.order_ledger_for(&ledger_key);
        let slot_ownership = self.slot_ownership(slot_index);
        let ctx = self.create_context(
            active_orders,
            step_trades,
            step_rejected_orders,
            strategy_id,
            previous_cash,
            previous_account_metrics,
            sessions,
            order_ledger,
            slot_ownership,
        );
        let handle: ContextHandle = Arc::new(Mutex::new(ctx));
        if let Some(slot_ctx) = self.strategy_contexts.get_mut(slot_index) {
            *slot_ctx = Some(handle.clone());
        }
        handle
    }

    /// 取(或新建)该槽位缓存的 Python 侧上下文对象, 与 `handle` 是同一个底层 Arc。
    ///
    /// Python 策略把回调传入的 ctx 存进 `self.ctx`, 跨回调要拿到同一个对象, 所以按
    /// 槽位缓存; 若缓存的句柄与当前 `handle` 不是同一个 Arc(槽位被重置后重建),
    /// 则新建并替换缓存。
    #[cfg(feature = "python")]
    pub(crate) fn py_strategy_context(
        &mut self,
        py: Python<'_>,
        slot_index: usize,
        handle: &ContextHandle,
    ) -> PyResult<Py<PyStrategyContext>> {
        self.ensure_strategy_context_capacity();
        if let Some(Some(existing)) = self.strategy_context_py.get(slot_index) {
            let same = Arc::ptr_eq(&existing.borrow(py).inner, handle);
            if same {
                return Ok(existing.clone_ref(py));
            }
        }
        let py_ctx = Py::new(py, PyStrategyContext::new(handle.clone()))?;
        if let Some(slot) = self.strategy_context_py.get_mut(slot_index) {
            *slot = Some(py_ctx.clone_ref(py));
        }
        Ok(py_ctx)
    }

    /// 开跑前的账户视图: 按引擎此刻的账户状态生成一份上下文, 供策略在 `on_start`
    /// (以及恢复时的 `on_resume`)里读资金与持仓。那时第一个行情事件还没到,
    /// 策略上没有绑定上下文。
    ///
    /// 只读: 不建槽位、不登记订单台账、不解析交易日, 调用前后引擎状态不变
    /// (账户指标缓存除外)。它不绑定到策略的 `ctx`, 下单仍要等行情回调。
    pub(crate) fn build_prestart_context(&mut self) -> StrategyContext {
        let active_orders = Arc::new(self.state.order_manager.active_orders.clone());
        let previous_cash = self.state.portfolio.cash;
        let previous_account_metrics = self.current_account_metrics();
        let sessions = crate::context::ContextSessions {
            trading_day: None,
            session_resolver: self.session_resolver.clone(),
            slice_sessions: Arc::downgrade(&self.slice_sessions),
            event_interval_start: None,
            event_at_instant: false,
        };
        let ledger_key = self
            .default_strategy_id
            .clone()
            .filter(|id| !id.trim().is_empty())
            .unwrap_or_else(|| "_default".to_string());
        // 台账只查不建: 开跑前还没有在途委托, 没有就给一份空的。
        let order_ledger = self
            .order_ledgers
            .get(&ledger_key)
            .cloned()
            .unwrap_or_default();
        self.create_context(
            active_orders,
            Vec::new(),
            Vec::new(),
            None,
            previous_cash,
            previous_account_metrics,
            sessions,
            order_ledger,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_context(
        &mut self,
        active_orders: Arc<Vec<Order>>,
        step_trades: Vec<Trade>,
        step_rejected_orders: Vec<Order>,
        strategy_id: Option<String>,
        previous_cash: Decimal,
        previous_account_metrics: AccountMetrics,
        sessions: crate::context::ContextSessions,
        order_ledger: Arc<Mutex<crate::order_ledger::OrderLedger>>,
        slot_ownership: Option<crate::order_ledger::SlotOwnership>,
    ) -> StrategyContext {
        let account_metrics = self.current_account_metrics();
        let stats_state = crate::analysis::StatsState {
            trades: self.state.order_manager.trade_tracker.summary(),
            drawdown: self.statistics_manager.drawdown_state(self.initial_cash),
            initial_cash: self.initial_cash,
        };
        let position_entry_prices = self.build_position_entry_prices();
        let frozen_cash = self.frozen_cash_for_context(&active_orders);
        // Create a temporary context for the strategy to use
        StrategyContext::new(crate::context::ContextInit {
            cash: self.state.portfolio.cash,
            previous_cash,
            positions: self.state.portfolio.positions.clone(),
            available_positions: self.state.portfolio.available_positions.clone(),
            position_entry_prices,
            session: self.clock.session,
            current_time: self.context_timestamp(),
            active_orders,
            closed_trades: self.state.order_manager.trade_tracker.closed_trades.clone(),
            recent_trades: step_trades,
            recent_rejected_orders: step_rejected_orders,
            recent_expired_orders: self.state.order_manager.current_step_expired_orders.clone(),
            recent_finalized_orders: self
                .state
                .order_manager
                .current_step_finalized_orders
                .clone(),
            recent_expiry_events: self.recent_expiry_events.clone(),
            history_buffer: Some(self.history_buffer.clone()),
            window_aggregator: Some(self.window_aggregator.clone()),
            event_tx: Some(self.event_manager.sender()),
            risk_config: self.risk_manager.config.clone(),
            strategy_id,
            account_equity: account_metrics.equity.to_f64().unwrap_or_default(),
            account_market_value: account_metrics.market_value.to_f64().unwrap_or_default(),
            account_notional_value: account_metrics.notional_value.to_f64().unwrap_or_default(),
            account_used_margin: account_metrics.used_margin.to_f64().unwrap_or_default(),
            account_unrealized_pnl: account_metrics.unrealized_pnl.to_f64().unwrap_or_default(),
            account_maintenance_ratio: account_metrics
                .maintenance_ratio
                .to_f64()
                .unwrap_or_default(),
            account_short_market_value: account_metrics
                .short_market_value
                .to_f64()
                .unwrap_or_default(),
            account_frozen_cash: frozen_cash,
            previous_account_equity: previous_account_metrics.equity.to_f64().unwrap_or_default(),
            previous_account_market_value: previous_account_metrics
                .market_value
                .to_f64()
                .unwrap_or_default(),
            previous_account_notional_value: previous_account_metrics
                .notional_value
                .to_f64()
                .unwrap_or_default(),
            previous_account_used_margin: previous_account_metrics
                .used_margin
                .to_f64()
                .unwrap_or_default(),
            previous_account_unrealized_pnl: previous_account_metrics
                .unrealized_pnl
                .to_f64()
                .unwrap_or_default(),
            previous_account_maintenance_ratio: previous_account_metrics
                .maintenance_ratio
                .to_f64()
                .unwrap_or_default(),
            margin_accrued_interest: self.margin_accrued_interest.to_f64().unwrap_or_default(),
            margin_daily_interest: self.margin_daily_interest.to_f64().unwrap_or_default(),
            instruments: Arc::new(self.instruments.clone()),
            last_prices: Arc::clone(&self.last_prices),
            sessions,
            stats_state,
            stats_equity: account_metrics.equity,
            order_ledger: Some(order_ledger),
            slot_ownership,
        })
    }

    /// 交给策略上下文的交易日与时段状态：交易日按上下文时刻取风控口径（不开日），
    /// 解析器与本时间片时段表与撮合共用同一份（`Arc` 克隆 / `Weak` 引用）。
    pub(crate) fn context_sessions(&mut self) -> crate::context::ContextSessions {
        let now = self.context_timestamp();
        let trading_day = if self.current_trading_day.is_some() {
            // 已开过日：风控口径（收盘后至下一交易日开日前属下一交易日）。
            self.risk_trading_day(now)
        } else if self
            .terminal_result_timestamp()
            .or_else(|| self.clock.timestamp())
            .is_some()
        {
            // 首个交易日开日前（首日盘前定时器等）：按解析器求当前时刻所属交易日。
            // run() 开始时已构造解析器，这里只为直接驱动的调用方补建。
            let _ = self.ensure_session_resolver();
            self.session_resolver
                .as_ref()
                .and_then(|r| r.session_trading_day(now).ok())
        } else {
            None
        };
        let event_interval_start = match self.current_event.as_ref() {
            Some(Event::Bar(bar)) => bar.interval_start,
            _ => None,
        };
        // 无解析器时 session_of 按连续竞价，与撮合 SessionView 一致。
        crate::context::ContextSessions {
            trading_day,
            session_resolver: self.session_resolver.clone(),
            slice_sessions: Arc::downgrade(&self.slice_sessions),
            event_interval_start,
            event_at_instant: self.lifecycle_event_at_instant(),
        }
    }
}
