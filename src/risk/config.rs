#[cfg(feature = "python")]
use crate::model::market_data::extract_decimal;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3_stub_gen::derive::*;
use rust_decimal::Decimal;
use rust_decimal::prelude::*;

#[cfg_attr(feature = "python", gen_stub_pyclass)]
#[cfg_attr(feature = "python", pyclass(from_py_object))]
#[derive(Debug, Clone)]
// NOTE: `Default` is hand-written (see `impl Default` below) to delegate to
// `new()`, NOT derived. A derived `Default` would zero-value `check_cash` to
// `false`, silently disabling cash/margin checks — the opposite of the safe
// default `new()` guarantees. Keeping both in sync via a single source of
// truth avoids that footgun (see #280 follow-up).
/// 风控配置.
pub struct RiskConfig {
    pub max_order_size: Option<Decimal>,
    pub max_order_value: Option<Decimal>,
    pub max_position_size: Option<Decimal>,
    pub restricted_list: Vec<String>,
    pub active: bool,
    pub check_cash: bool,
    pub safety_margin: f64,
    pub account_mode: String,
    pub enable_short_sell: bool,
    pub initial_margin_ratio: f64,
    pub maintenance_margin_ratio: f64,
    pub financing_rate_annual: f64,
    pub borrow_rate_annual: f64,
    pub allow_force_liquidation: bool,
    pub liquidation_priority: String,
    /// 期权组合保证金开关(缺省关闭): 开启后同标的同到期日的期权按组合策略合并计保证金
    pub option_portfolio_margin: bool,
}

impl Default for RiskConfig {
    /// Delegate to `new()` so `default()` and `new()` never diverge — in
    /// particular `check_cash` stays `true`. Do not replace with a derived
    /// `Default`.
    fn default() -> Self {
        Self::new()
    }
}

impl RiskConfig {
    pub fn new() -> Self {
        Self {
            max_order_size: None,
            max_order_value: None,
            max_position_size: None,
            restricted_list: Vec::new(),
            active: true,
            check_cash: true,
            safety_margin: 0.0001,
            account_mode: "cash".to_string(),
            enable_short_sell: false,
            initial_margin_ratio: 1.0,
            maintenance_margin_ratio: 0.3,
            financing_rate_annual: 0.08,
            borrow_rate_annual: 0.10,
            allow_force_liquidation: true,
            liquidation_priority: "short_first".to_string(),
            option_portfolio_margin: false,
        }
    }
}

#[cfg(feature = "python")]
#[gen_stub_pymethods]
#[pymethods]
impl RiskConfig {
    #[new]
    pub fn py_new() -> Self {
        Self::new()
    }

    #[getter]
    pub fn get_max_order_size(&self) -> Option<f64> {
        self.max_order_size.map(|d| d.to_f64().unwrap_or_default())
    }

    #[setter]
    pub fn set_max_order_size(&mut self, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.max_order_size = match value {
            Some(v) => Some(extract_decimal(v)?),
            None => None,
        };
        Ok(())
    }

    #[getter]
    pub fn get_max_order_value(&self) -> Option<f64> {
        self.max_order_value.map(|d| d.to_f64().unwrap_or_default())
    }

    #[setter]
    pub fn set_max_order_value(&mut self, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.max_order_value = match value {
            Some(v) => Some(extract_decimal(v)?),
            None => None,
        };
        Ok(())
    }

    #[getter]
    pub fn get_max_position_size(&self) -> Option<f64> {
        self.max_position_size
            .map(|d| d.to_f64().unwrap_or_default())
    }

    #[setter]
    pub fn set_max_position_size(&mut self, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.max_position_size = match value {
            Some(v) => Some(extract_decimal(v)?),
            None => None,
        };
        Ok(())
    }

    #[getter]
    pub fn get_restricted_list(&self) -> Vec<String> {
        self.restricted_list.clone()
    }

    #[setter]
    pub fn set_restricted_list(&mut self, value: Vec<String>) {
        self.restricted_list = value;
    }

    #[getter]
    pub fn get_active(&self) -> bool {
        self.active
    }

    #[setter]
    pub fn set_active(&mut self, value: bool) {
        self.active = value;
    }

    #[getter]
    pub fn get_check_cash(&self) -> bool {
        self.check_cash
    }

    #[setter]
    pub fn set_check_cash(&mut self, value: bool) {
        self.check_cash = value;
    }

    #[getter]
    pub fn get_safety_margin(&self) -> f64 {
        self.safety_margin
    }

    #[setter]
    pub fn set_safety_margin(&mut self, value: f64) {
        self.safety_margin = value;
    }

    #[getter]
    pub fn get_account_mode(&self) -> String {
        self.account_mode.clone()
    }

    #[setter]
    pub fn set_account_mode(&mut self, value: String) {
        self.account_mode = value;
    }

    #[getter]
    pub fn get_enable_short_sell(&self) -> bool {
        self.enable_short_sell
    }

    #[setter]
    pub fn set_enable_short_sell(&mut self, value: bool) {
        self.enable_short_sell = value;
    }

    #[getter]
    pub fn get_initial_margin_ratio(&self) -> f64 {
        self.initial_margin_ratio
    }

    #[setter]
    pub fn set_initial_margin_ratio(&mut self, value: f64) {
        self.initial_margin_ratio = value;
    }

    #[getter]
    pub fn get_maintenance_margin_ratio(&self) -> f64 {
        self.maintenance_margin_ratio
    }

    #[setter]
    pub fn set_maintenance_margin_ratio(&mut self, value: f64) {
        self.maintenance_margin_ratio = value;
    }

    #[getter]
    pub fn get_financing_rate_annual(&self) -> f64 {
        self.financing_rate_annual
    }

    #[setter]
    pub fn set_financing_rate_annual(&mut self, value: f64) {
        self.financing_rate_annual = value;
    }

    #[getter]
    pub fn get_borrow_rate_annual(&self) -> f64 {
        self.borrow_rate_annual
    }

    #[setter]
    pub fn set_borrow_rate_annual(&mut self, value: f64) {
        self.borrow_rate_annual = value;
    }

    #[getter]
    pub fn get_allow_force_liquidation(&self) -> bool {
        self.allow_force_liquidation
    }

    #[setter]
    pub fn set_allow_force_liquidation(&mut self, value: bool) {
        self.allow_force_liquidation = value;
    }

    #[getter]
    pub fn get_liquidation_priority(&self) -> String {
        self.liquidation_priority.clone()
    }

    #[setter]
    pub fn set_liquidation_priority(&mut self, value: String) {
        self.liquidation_priority = value;
    }

    #[getter]
    pub fn get_option_portfolio_margin(&self) -> bool {
        self.option_portfolio_margin
    }

    #[setter]
    pub fn set_option_portfolio_margin(&mut self, value: bool) {
        self.option_portfolio_margin = value;
    }
}

impl RiskConfig {
    pub fn is_margin_account(&self) -> bool {
        self.account_mode.eq_ignore_ascii_case("margin")
    }

    pub fn stock_initial_margin_ratio(&self) -> Decimal {
        Decimal::from_f64(self.initial_margin_ratio).unwrap_or(Decimal::ONE)
    }

    pub fn maintenance_margin_ratio_decimal(&self) -> Decimal {
        Decimal::from_f64(self.maintenance_margin_ratio).unwrap_or(Decimal::ZERO)
    }

    pub fn liquidation_short_first(&self) -> bool {
        !self.liquidation_priority.eq_ignore_ascii_case("long_first")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_matches_new_and_keeps_check_cash_enabled() {
        // Guards against re-deriving `Default` (which would zero-value
        // `check_cash` to `false` and silently disable cash/margin checks).
        let default = RiskConfig::default();
        let new = RiskConfig::new();
        assert!(default.check_cash, "default() must keep check_cash enabled");
        assert_eq!(default.check_cash, new.check_cash);
        assert_eq!(default.safety_margin, new.safety_margin);
        assert_eq!(default.account_mode, new.account_mode);
    }
}
