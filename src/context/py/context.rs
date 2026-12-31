use super::*;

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

    // 原先字段上的 `#[pyo3(get)]`: pyo3 的字段属性不能写在 `cfg_attr` 里
    // (pyclass 宏看不到 cfg_attr 内的 pyo3 选项), 而 `#[pyclass]` 本身在无 python
    // feature 时被门控掉, 所以改为 pymethods 里的 getter —— Python 侧属性名与行为不变。
    #[getter]
    fn get_symbol(&self) -> String {
        self.symbol.clone()
    }

    #[getter]
    fn get_asset_type(&self) -> AssetType {
        self.asset_type
    }

    #[getter]
    fn get_trading_date(&self) -> String {
        self.trading_date.clone()
    }

    #[getter]
    fn get_expiry_date(&self) -> Option<u32> {
        self.expiry_date
    }

    #[getter]
    fn get_quantity_before(&self) -> f64 {
        self.quantity_before
    }

    #[getter]
    fn get_quantity_closed(&self) -> f64 {
        self.quantity_closed
    }

    #[getter]
    fn get_cash_flow(&self) -> f64 {
        self.cash_flow
    }

    #[getter]
    fn get_fee(&self) -> f64 {
        self.fee
    }

    #[getter]
    fn get_settlement_type(&self) -> Option<String> {
        self.settlement_type.clone()
    }

    #[getter]
    fn get_settlement_price(&self) -> Option<f64> {
        self.settlement_price
    }

    #[getter]
    fn get_delivery_symbol(&self) -> Option<String> {
        self.delivery_symbol.clone()
    }

    #[getter]
    fn get_delivery_quantity(&self) -> Option<f64> {
        self.delivery_quantity
    }

    #[getter]
    fn get_delivery_price(&self) -> Option<f64> {
        self.delivery_price
    }

    #[getter]
    fn get_reason(&self) -> String {
        self.reason.clone()
    }

    #[getter]
    fn get_description(&self) -> String {
        self.description.clone()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyStrategyContext {
    // 原先字段上的 `#[pyo3(get)]` 改为 getter (原因同上, 见 `ExpiryEvent`)。
    // 方法体一律经 `self.with(..)` 在上下文锁内读取核心 `StrategyContext`。
    #[getter]
    fn get_orders(&self) -> Vec<Order> {
        self.with(|ctx| ctx.orders.clone())
    }

    #[getter]
    fn get_canceled_order_ids(&self) -> Vec<String> {
        self.with(|ctx| ctx.canceled_order_ids.clone())
    }

    #[getter]
    fn get_timers(&self) -> Vec<Timer> {
        self.with(|ctx| ctx.timers.clone())
    }

    #[getter]
    fn get_session(&self) -> TradingSession {
        self.with(|ctx| ctx.session)
    }

    #[getter]
    fn get_current_time(&self) -> i64 {
        self.with(|ctx| ctx.current_time)
    }

    #[getter]
    fn get_recent_trades(&self) -> Vec<Trade> {
        self.with(|ctx| ctx.recent_trades.clone())
    }

    #[getter]
    fn get_recent_rejected_orders(&self) -> Vec<Order> {
        self.with(|ctx| ctx.recent_rejected_orders.clone())
    }

    #[getter]
    fn get_recent_expired_orders(&self) -> Vec<Order> {
        self.with(|ctx| ctx.recent_expired_orders.clone())
    }

    #[getter]
    fn get_recent_finalized_orders(&self) -> Vec<Order> {
        self.with(|ctx| ctx.recent_finalized_orders.clone())
    }

    #[getter]
    fn get_recent_expiry_events(&self) -> Vec<ExpiryEvent> {
        self.with(|ctx| ctx.recent_expiry_events.clone())
    }

    #[getter]
    fn get_risk_config(&self) -> RiskConfig {
        self.with(|ctx| ctx.risk_config.clone())
    }

    #[getter]
    fn get_strategy_id(&self) -> Option<String> {
        self.with(|ctx| ctx.strategy_id.clone())
    }

    #[getter]
    fn get_account_equity(&self) -> f64 {
        self.with(|ctx| ctx.account_equity)
    }

    #[getter]
    fn get_account_market_value(&self) -> f64 {
        self.with(|ctx| ctx.account_market_value)
    }

    #[getter]
    fn get_account_notional_value(&self) -> f64 {
        self.with(|ctx| ctx.account_notional_value)
    }

    #[getter]
    fn get_account_used_margin(&self) -> f64 {
        self.with(|ctx| ctx.account_used_margin)
    }

    #[getter]
    fn get_account_unrealized_pnl(&self) -> f64 {
        self.with(|ctx| ctx.account_unrealized_pnl)
    }

    #[getter]
    fn get_account_maintenance_ratio(&self) -> f64 {
        self.with(|ctx| ctx.account_maintenance_ratio)
    }

    #[getter]
    fn get_account_short_market_value(&self) -> f64 {
        self.with(|ctx| ctx.account_short_market_value)
    }

    #[getter]
    fn get_previous_account_equity(&self) -> f64 {
        self.with(|ctx| ctx.previous_account_equity)
    }

    #[getter]
    fn get_previous_account_market_value(&self) -> f64 {
        self.with(|ctx| ctx.previous_account_market_value)
    }

    #[getter]
    fn get_previous_account_notional_value(&self) -> f64 {
        self.with(|ctx| ctx.previous_account_notional_value)
    }

    #[getter]
    fn get_previous_account_used_margin(&self) -> f64 {
        self.with(|ctx| ctx.previous_account_used_margin)
    }

    #[getter]
    fn get_previous_account_unrealized_pnl(&self) -> f64 {
        self.with(|ctx| ctx.previous_account_unrealized_pnl)
    }

    #[getter]
    fn get_previous_account_maintenance_ratio(&self) -> f64 {
        self.with(|ctx| ctx.previous_account_maintenance_ratio)
    }

    #[getter]
    fn get_margin_accrued_interest(&self) -> f64 {
        self.with(|ctx| ctx.margin_accrued_interest)
    }

    #[getter]
    fn get_margin_daily_interest(&self) -> f64 {
        self.with(|ctx| ctx.margin_daily_interest)
    }

    #[getter]
    fn get_trading_day(&self) -> Option<chrono::NaiveDate> {
        self.with(|ctx| ctx.trading_day)
    }
}
