use super::*;

#[gen_stub_pymethods]
#[pymethods]
impl Engine {
    /// 设置风控配置
    ///
    /// 由于 PyO3 对嵌套结构体的属性访问可能返回副本，
    /// 提供此方法以显式更新风控配置。
    ///
    /// :param config: 新的风控配置
    fn set_risk_config(&mut self, config: RiskConfig) {
        self.risk_manager.config = config;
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
}
