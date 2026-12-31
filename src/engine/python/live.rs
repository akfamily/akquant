use super::*;

#[gen_stub_pymethods]
#[pymethods]
impl Engine {
    fn set_stream_callback(&mut self, callback: Py<PyAny>) {
        self.set_stream_callback_internal(Some(callback));
    }

    fn clear_stream_callback(&mut self) {
        self.set_stream_callback_internal(None);
    }

    /// 注册缺省日历被行情源交易日提示修正时的回调 ``callback(added, removed)``.
    ///
    /// ``added`` / ``removed`` 为累计修正日期列表; 回调在引擎事件处理线程上调用,
    /// 异常只记告警不影响引擎运行。供实盘把日历修正同步给行情网关的收盘钳制解析器。
    fn set_calendar_override_callback(&mut self, callback: Py<PyAny>) {
        self.calendar_override_callback = Some(callback);
    }

    /// 清除日历修正回调。
    fn clear_calendar_override_callback(&mut self) {
        self.calendar_override_callback = None;
    }

    fn emit_stream_event_py(
        &mut self,
        py: Python<'_>,
        event_type: &str,
        symbol: Option<String>,
        level: &str,
        payload: HashMap<String, String>,
    ) {
        crate::engine::core::Engine::emit_stream_event_owned(
            self, py, event_type, symbol, level, payload,
        );
    }

    fn add_timer(&mut self, timestamp: i64, payload: String) -> PyResult<()> {
        crate::model::timer::check_user_timer_payload(&payload)?;
        self.timers.push(Timer {
            timestamp,
            payload,
            owner: None,
        });
        Ok(())
    }

    fn set_stream_options(
        &mut self,
        progress_interval: usize,
        equity_interval: usize,
        batch_size: usize,
        max_buffer: usize,
        error_mode: &str,
        stream_mode: &str,
    ) {
        self.set_stream_options_internal(
            progress_interval,
            equity_interval,
            batch_size,
            max_buffer,
            error_mode,
            stream_mode,
        );
    }

    fn set_default_strategy_id(&mut self, strategy_id: Option<String>) {
        let effective_id = strategy_id.unwrap_or_else(|| "_default".to_string());
        self.default_strategy_id = Some(effective_id.clone());
        self.ensure_strategy_slot_exists();
        self.active_strategy_slot = 0;
        if let Some(slot) = self.strategy_slots.get_mut(0) {
            slot.strategy_id = effective_id;
        }
        self.ensure_strategy_context_capacity();
        if let Some(slot_ctx) = self.strategy_contexts.get_mut(0) {
            *slot_ctx = None;
        }
        if let Some(slot_py) = self.strategy_context_py.get_mut(0) {
            *slot_py = None;
        }
    }

    /// 设置实时会话的墙钟截止时刻(纳秒 UTC epoch); None 表示不限
    ///
    /// 到点后主循环**自行结束**, 不依赖行情事件到达 —— 这是真正的墙钟兜底。
    /// 只影响 live 会话; 回测由数据长度决定终点, 不受此影响。
    fn set_session_deadline_ns(&mut self, deadline_ns: Option<i64>) {
        self.session_deadline_ns = deadline_ns.filter(|value| *value > 0);
    }

    /// 设置可编程停止标志(``StopFlag``); None 表示不启用
    ///
    /// 任意线程对标志调用 ``set()`` 后, 会话在主循环的下一次管线步进时按正常
    /// 路径结束(行情停摆时最多等一个等待超时, 约 1 秒), 不抛异常。
    /// ``run_live(stop_flag=...)`` 在 ``run()`` 之前调用本方法。
    fn set_stop_flag(&mut self, stop_flag: Option<&StopFlag>) {
        self.stop_flag = stop_flag.map(StopFlag::shared);
    }

    /// 设置实盘日终结算定时器相对会话收盘的宽限(纳秒, 默认 60 秒)
    ///
    /// 框架内部接口: `run_live(day_close_delay=)` 在 `run()` 之前下发。只影响实盘
    /// (live feed); 回测的收盘定时器恒为收盘 + 1ns。不入存档, 每次会话重新下发。
    ///
    /// :param delay_ns: 宽限纳秒数, 须 >= 0
    /// :raises ValueError: 宽限为负
    #[pyo3(name = "_set_live_day_close_delay_ns")]
    fn set_live_day_close_delay_ns(&mut self, delay_ns: i64) -> PyResult<()> {
        if delay_ns < 0 {
            return Err(PyValueError::new_err(format!(
                "实盘日终结算宽限 day_close_delay 不能为负（收到 {delay_ns} 纳秒），请传入 >= 0 的秒数，如 day_close_delay=60.0"
            )));
        }
        self.live_day_close_delay_ns = delay_ns;
        Ok(())
    }

    /// 设置实盘生命周期锚点(框架内部接口, replay 用)
    ///
    /// `run_live(broker="replay")` 在 `run()` 之前按首个回放事件下发(首个事件 - 1ns)。
    /// 设置后 `run()` 用 `min(墙钟, 锚点)` 代替墙钟排程交易日生命周期, 且锚点所属
    /// 交易日早于锚点的 pre_open / before_trading 照常登记(在首个事件之前触发,
    /// 同回测)。真实实盘不设, 仍按墙钟。不入存档, 每次会话重新下发。
    ///
    /// :param ts_ns: 锚点(纳秒, UTC epoch); ``None`` 清除
    #[pyo3(name = "_set_live_lifecycle_anchor")]
    #[pyo3(signature = (ts_ns))]
    fn set_live_lifecycle_anchor(&mut self, ts_ns: Option<i64>) {
        self.live_lifecycle_anchor_ns = ts_ns;
    }

    /// 声明 replay 最后一个事件的时刻并判定数据结束时是否收尾结算(框架内部接口)
    ///
    /// 最后事件已到其所属交易日的会话收盘时返回 ``True``: 引擎在最后事件处理完后
    /// 等该日收盘定时器结算并派发 on_after_trading, 然后自行结束会话(行情已取空后
    /// 等待超过 5 秒则告警并结束); 调用方不应再在最后事件后中断会话。否则返回
    /// ``False``, 不改变行为(与回测相同, 数据在盘中结束的末日不结算)。须在
    /// `configure_sessions` 之后、`run()` 之前调用。
    ///
    /// :param last_event_ns: 最后一个回放事件的时间戳(纳秒); ``None`` 清除
    /// :return: 是否等待末日结算后结束
    #[pyo3(name = "_set_live_replay_end")]
    #[pyo3(signature = (last_event_ns))]
    pub(crate) fn set_live_replay_end(&mut self, last_event_ns: Option<i64>) -> PyResult<bool> {
        self.live_replay_close = None;
        let Some(last) = last_event_ns else {
            return Ok(false);
        };
        self.ensure_session_resolver()?;
        let resolver = self.session_resolver.clone().expect("已构造");
        let Ok(mut day) = resolver.session_trading_day(last) else {
            return Ok(false);
        };
        // 最后事件在上一交易日的收盘宽限内时归上一交易日（与数据阶段一致）：等它的
        // 收盘定时器结算后再结束，收尾判定不因宽限期内的行情提前。
        if let Ok(prev) = resolver.session_calendar_before(day)
            && let Ok(prev_close) = resolver.session_day_end(prev)
            && crate::engine::core::in_close_grace(
                &resolver,
                prev,
                prev_close,
                last,
                self.live_day_close_delay_ns,
            )
        {
            day = prev;
        }
        let Ok(end) = resolver.session_day_end(day) else {
            return Ok(false);
        };
        if last >= end {
            self.live_replay_close = Some(crate::engine::core::LiveReplayClose::new(day, last));
            return Ok(true);
        }
        Ok(false)
    }

    /// 取一个运行中合约登记端口
    ///
    /// **必须在 `run()` 之前调用**(同 `signal_port`): 取到的是 channel sender 的
    /// 克隆, 之后即与引擎对象解耦, 可安全交给任意线程。会话中经它投递的合约在引擎
    /// 排空事件通道时登记, 先于同一通道里随后到达的委托; 同名合约按新参数覆盖。
    ///
    /// :return: InstrumentPort 实例
    fn instrument_port(&self) -> crate::instrument_port::InstrumentPort {
        crate::instrument_port::InstrumentPort::new(self.event_manager.sender())
    }

    /// 取一个外部信号注入端口(paper 模式)
    ///
    /// **必须在 `run()` 之前调用**: 取到的是 channel sender 的克隆, 之后即与引擎
    /// 对象解耦, 可安全交给任意线程。会话开始后再调会撞
    /// `RuntimeError: Already borrowed`(`run(&mut self)` 独占借用引擎)。
    ///
    /// 仅适用于 `trading_mode='paper'`: broker_live 下 `RealtimeExecutionClient`
    /// 不报柜台, 经此注入的订单会过风控进 `active_orders` 但永不成交。
    ///
    /// :param strategy_id: 归属策略 id, 风控限额按它路由(缺省 ``_default``)
    /// :return: SignalPort 实例
    #[pyo3(signature = (strategy_id=None))]
    fn signal_port(&self, strategy_id: Option<&str>) -> crate::signal_port::SignalPort {
        let owner = strategy_id
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or("_default")
            .to_string();
        crate::signal_port::SignalPort::new(self.event_manager.sender(), owner)
    }
}
