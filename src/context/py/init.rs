use super::*;

#[gen_stub_pymethods]
#[pymethods]
impl PyStrategyContext {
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

        Ok(PyStrategyContext::new(Arc::new(Mutex::new(
            StrategyContext {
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
                previous_account_maintenance_ratio: previous_account_maintenance_ratio
                    .unwrap_or(0.0),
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
            },
        ))))
    }
}
