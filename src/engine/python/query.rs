use super::*;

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
    ) -> PyResult<Py<crate::context::PyStrategyContext>> {
        let ctx = self.build_prestart_context();
        Py::new(
            py,
            crate::context::PyStrategyContext::new(Arc::new(Mutex::new(ctx))),
        )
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
}
