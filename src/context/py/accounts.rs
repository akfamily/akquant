use super::*;

#[gen_stub_pymethods]
#[pymethods]
impl StrategyContext {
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
    pub(in crate::context) fn get_projected_position(&self, symbol: String) -> f64 {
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
    pub(in crate::context) fn get_projected_position_excluding(
        &self,
        symbol: String,
        order_ids: Vec<String>,
    ) -> f64 {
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
}
