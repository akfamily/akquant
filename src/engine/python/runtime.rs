use super::*;

#[gen_stub_pymethods]
#[pymethods]
impl Engine {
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
        self.lifecycle_hooks_dispatch = crate::engine::core::LifecycleHooksDispatch {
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
