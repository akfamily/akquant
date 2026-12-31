use super::*;

/// 时段配置 getter 的返回：`(模板名映射, 交易日历)`，未配置的一项为 `None`。
type SessionConfigPair<'py> = (Option<Bound<'py, PyDict>>, Option<Vec<NaiveDate>>);

#[gen_stub_pymethods]
#[pymethods]
impl Engine {
    /// 风控管理器。
    #[getter]
    fn get_risk_manager(&self) -> RiskManager {
        self.risk_manager.clone()
    }

    #[setter]
    fn set_risk_manager(&mut self, risk_manager: RiskManager) {
        self.risk_manager = risk_manager;
    }

    /// 策略正式开始接收行情的时间戳（纳秒），`None` 表示不限制。
    #[getter]
    fn get_active_start_time_ns(&self) -> Option<i64> {
        self.active_start_time_ns
    }

    #[setter]
    fn set_active_start_time_ns(&mut self, value: Option<i64>) {
        self.active_start_time_ns = value;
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
            stream_sink: None,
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
            wait_policy: Arc::new(crate::data::python_wait::PyWaitPolicy),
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
    fn session_config<'py>(&self, py: Python<'py>) -> PyResult<SessionConfigPair<'py>> {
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
            &*self.history_buffer.read().expect("history_buffer 读锁被污染"),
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
}
