use super::*;

#[gen_stub_pymethods]
#[pymethods]
impl StrategyContext {
    /// 品种此刻的交易时段，与撮合同口径：本时间片已解析的优先（含 bar 区间信息）；
    /// 否则当前事件为 bar 时按其区间解析（假定同周期），其他事件按当前时刻解析；
    /// 解析失败或无解析器时为 Continuous。
    ///
    /// :param symbol: 标的代码
    /// :return: 交易时段
    pub fn session_of(&self, symbol: &str) -> TradingSession {
        self.with_session_view(|view| {
            if self.sessions.event_at_instant {
                return view.session_at_point(symbol, self.current_time);
            }
            view.session_for_interval(
                symbol,
                self.sessions.event_interval_start,
                self.current_time,
            )
        })
    }

    /// 是否为会话交易日历上的交易日（无解析器时为 False）。
    ///
    /// :param day: 日期
    pub fn is_trading_day(&self, day: chrono::NaiveDate) -> bool {
        self.sessions
            .session_resolver
            .as_deref()
            .is_some_and(|r| r.is_session_day(day))
    }

    /// 会话交易日历上 ``day`` 之后的下一个交易日；超出日历范围或无解析器时为 None。
    ///
    /// :param day: 日期
    pub fn next_trading_day(&self, day: chrono::NaiveDate) -> Option<chrono::NaiveDate> {
        self.sessions
            .session_resolver
            .as_deref()
            .and_then(|r| r.next_session_day(day).ok())
    }

    /// 引擎切分多周期窗口用的会话解析器与各品种资产类型，供策略内的 ``BarGenerator``
    /// 沿用（与 ``subscribe_bars`` 同一时段表）；无解析器时为 None。
    ///
    /// :return: ``(SessionResolver, {symbol: AssetType})`` 或 None
    #[pyo3(name = "_window_session_context")]
    pub fn window_session_context(
        &self,
    ) -> Option<(
        crate::calendar::python::PySessionResolver,
        HashMap<String, AssetType>,
    )> {
        let resolver = self.sessions.session_resolver.clone()?;
        let asset_types = self
            .window_aggregator
            .as_ref()
            .and_then(|lock| lock.read().ok().map(|a| a.asset_types().clone()))
            .unwrap_or_default();
        Some((
            crate::calendar::python::PySessionResolver::from_arc(resolver),
            asset_types,
        ))
    }

    /// 会话日历是否为全日历兜底（未传 ``trading_calendar`` 且在用时段表全是
    /// ALWAYS_OPEN 这类每天都开的表，周末也算交易日）；无解析器时为 False。
    pub fn uses_all_days_calendar(&self) -> bool {
        self.sessions
            .session_resolver
            .as_deref()
            .is_some_and(|r| r.uses_all_days_fallback())
    }
}
