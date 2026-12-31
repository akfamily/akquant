use super::*;
use indicatif::ProgressStyle;

impl Engine {
    /// 主策略与全部槽位策略的 `on_start` 都执行完之后, 把共享历史缓冲区加到它们
    /// 要求的最大深度(只增不减, 已有数据保留)。
    ///
    /// 开跑前那次 `configure_history_depth` 只读主策略、且早于主策略的 `on_start`:
    /// 实盘里主策略的 `on_start` 在 `run()` 内触发, 槽位策略的 `on_start` 由 Python
    /// 侧在 `run()` 之前调, 直接用 `Engine.run` 时同理 —— 这些地方设的深度都要靠
    /// 这里补上, 否则缓冲区停在默认容量(1 行)。回测的 `on_start` 早在 `run()`
    /// 之前、各策略深度已统一下发, 这里不会再加长。读法与开跑前那次相同。
    fn ensure_history_depth_after_start(&mut self, strategy: &StrategyHandle) {
        let depth = std::iter::once(strategy.history_depth())
            .chain(
                self.strategy_slot_strategies
                    .iter()
                    .flatten()
                    .map(|slot_strategy| slot_strategy.history_depth()),
            )
            .flatten()
            .max();
        if let Some(depth) = depth {
            self.history_buffer
                .write()
                .expect("history_buffer 写锁被污染")
                .ensure_capacity(depth);
        }
    }

    /// 用给定策略跑完一次会话(回测或实盘)。Python 的 `Engine.run` 是它的薄包装;
    /// Rust 侧可直接传入任意 [`StrategyHandler`](crate::engine::strategy_handler::StrategyHandler) 实现。
    pub(crate) fn run_with_strategy(
        &mut self,
        strategy: &StrategyHandle,
        show_progress: bool,
    ) -> crate::error::Result<String> {
        // 延迟撤单只在一步之内存在: 上一次 run() 若因异常中途退出可能留有残余,
        // 这些订单号属于已结束的会话, 丢弃而不是带进本次运行。
        self.deferred_cancels.clear();
        // 会话解析器（交易日归属、收盘时刻）在数据循环前构造，配置错误在这里报出。
        // 下面这些 `PyResult` 调用一律经 `map_py_result_bridged` 转成核心错误: 解释器
        // 未初始化的纯 Rust 调用方拿到的不能是惰性 `PyErr`(见该函数文档)。
        Self::map_py_result_bridged(self.ensure_session_resolver())?;
        // 每次运行一次：未传交易日历、按工作日推算时告警（节假日会被当作交易日）。
        self.warn_if_default_calendar();

        // 续跑：存档里的在途订单只恢复进了订单管理器，撮合器是新建的、没有它们，
        // 这里按提交顺序补登记，否则这些订单续跑后永远不会成交。
        // 普通回测开始时 active_orders 为空，这里什么也不做。
        let mut unregistered: Vec<crate::model::Order> = self
            .state
            .order_manager
            .active_orders
            .iter()
            .filter(|o| !self.execution_model.knows_order(&o.id))
            .cloned()
            .collect();
        unregistered.sort_by_key(|o| o.created_at);
        for order in unregistered {
            self.execution_model.on_order(order);
        }

        // 交易日生命周期（on_pre_open / on_before_trading）排程。回测：首个行情事件
        // （有预热窗口时取不早于正式开始时刻）所属交易日，此后每个交易日结算后按下一个
        // 行情事件串联；续跑时存档时刻及之前的已触发过，跳过。实盘：按墙钟排当日
        // （或下一交易日），此后每次 before_trading 触发时排下一交易日；replay 设了
        // 锚点时按锚点（首个回放事件）所属交易日排，该日全部时点照常登记。
        //
        // 续跑时存档所在交易日尚未结算(数据在盘中结束): 先补登记该日收盘定时器,
        // 使它在续跑段的下一交易日盘前之前按收盘时刻结算并触发 on_after_trading,
        // 与连续跑一致; 否则要等下一交易日首个事件开日时才补结算。续跑段仍在
        // 该日内时, 首个事件不再重复登记(scheduled_day_close)。
        Self::map_py_result_bridged(self.schedule_resumed_day_close())?;
        if self.state.feed.is_live() {
            let wall = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
            // replay 锚定首个回放事件(见 `_set_live_lifecycle_anchor`); 真实实盘按墙钟。
            match self.live_lifecycle_anchor_ns {
                Some(anchor) if anchor < wall => {
                    Self::map_py_result_bridged(self.schedule_live_lifecycle_anchored(anchor))?;
                }
                _ => Self::map_py_result_bridged(self.schedule_live_lifecycle(wall))?,
            }
        } else if let Some(first_ts) = self.state.feed.peek_timestamp() {
            let anchor = self
                .active_start_time_ns
                .map_or(first_ts, |start| first_ts.max(start));
            Self::map_py_result_bridged(
                self.schedule_lifecycle_for_event(anchor, self.snapshot_time),
            )?;
        }

        // 策略要求的历史缓冲深度(Python 策略的 `_history_depth`)。
        if let Some(depth) = strategy.history_depth() {
            self.configure_history_depth(depth);
        }

        // `on_start` 的上下文是开跑前的只读账户视图(与 `prestart_context` 同源):
        // 主策略的绑定上下文要到第一个行情回调才建立, 这里不绑定到 `self.ctx`。
        let prestart = Arc::new(Mutex::new(self.build_prestart_context()));
        strategy.on_start(&prestart)?;
        self.ensure_history_depth_after_start(strategy);

        // Progress Bar Initialization
        // 传入 symbol_whitelist: 过滤生效后被丢弃标的独占的时间戳不该计入
        // total, 否则进度条会永远跑不满(见 `DataClient::progress_len_hint`
        // 文档)。此时 `set_symbol_whitelist` 已在 `engine.run()` 之前调用过
        // (Python 侧 engine.py 的两个下发点都在 `engine.run()` 之前), 这里
        // 读到的是最终生效的白名单。
        let total_progress_steps = self
            .state
            .feed
            .progress_len_hint(self.symbol_whitelist.as_ref())
            .unwrap_or(0);
        let pb = if show_progress {
            let pb = if total_progress_steps > 0 {
                let pb = ProgressBar::new(total_progress_steps as u64);
                pb.set_style(
                    ProgressStyle::default_bar()
                        .template(
                            "{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} ({eta})",
                        )
                        .expect("进度条模板为常量")
                        .progress_chars("#>-"),
                );
                pb
            } else {
                let pb = ProgressBar::new_spinner();
                pb.set_style(
                    ProgressStyle::default_spinner()
                        .template("{spinner:.green} [{elapsed_precise}] {pos} events processed")
                        .expect("进度条模板为常量"),
                );
                pb
            };
            Some(pb)
        } else {
            None
        };
        self.progress_bar = pb;
        self.progress_total_steps = total_progress_steps;
        self.start_stream_run(Some(total_progress_steps));

        // Record initial equity
        if self.state.feed.peek_timestamp().is_some() {
            let prices = self.last_prices.read().expect("last_prices 读锁被污染");
            let _equity = self
                .state
                .portfolio
                .calculate_equity(&prices, &self.instruments);
        }

        // Run Pipeline
        // 账户指标缓存只在管线运行期间启用(见字段说明); 进出都清掉, 不带旧值。
        self.account_metrics_memo = None;
        self.account_metrics_memo_enabled = true;
        let run_instruments = Arc::new(self.instruments.clone());
        // 策略上下文在首次回调时创建并跨 run() 复用, 其中的合约表与风控配置是创建时
        // 的快照; 两次 run() 之间它们可能被改过(add_instrument / set_risk_config),
        // 这里给已有的上下文换成当前的。
        for ctx in self.strategy_contexts.iter().flatten() {
            let mut ctx = ctx.lock().expect("strategy context 锁被污染");
            ctx.instruments = Arc::clone(&run_instruments);
            ctx.risk_config = self.risk_manager.config.clone();
        }
        self.run_instruments = Some(run_instruments);
        let mut pipeline = self.build_pipeline();
        let pipeline_result = pipeline.run(self, strategy);
        self.execution_model.flush_run_summary();
        self.run_instruments = None;
        self.account_metrics_memo_enabled = false;
        self.account_metrics_memo = None;
        if let Err(e) = pipeline_result {
            // `KeyboardInterrupt` 是 live 会话的正常优雅停止路径(见
            // `_runner.py::_apply_bounded_event_limit` 文档): Ctrl+C、SIGTERM
            // (`_termination_signal_guard`)、`duration` 到期、以及
            // `bounded_event_total`(replay 等有限行情源结束 live 会话的唯一机制)
            // 都是从策略回调内部抛出 `PyErr`, 沿 `PipelineRunner::run()` 早退
            // 冒泡到这里。这类"错误"其实是收尾信号, 因此在把它继续向上传播
            // (让 `_runner.py` 的 `except KeyboardInterrupt` 走既有 live 清理)
            // 之前, 要先补上正常路径本该做的尾部窗口 flush, 否则尾部未满窗口
            // 会静默丢失。其它异常类型维持原样, 不做 flush、立即返回。
            if Self::is_keyboard_interrupt_bridged(&e)
                && let Err(flush_err) = self.flush_window_tail(strategy)
            {
                return Err(flush_err);
            }
            // 错误文本经桥接格式化: 解释器未初始化时 `PythonError` 的 `Display` 会
            // 调用 `Python::attach` 而 panic(见 `error_message_bridged`)。
            let message = Self::error_message_bridged(&e);
            let mut payload: HashMap<String, String> = HashMap::new();
            payload.insert("message".to_string(), message.clone());
            self.emit_stream_event_owned("error", None, "error", payload);
            self.finish_stream_run("failed", Some(&message));
            // Clean up pb if error
            self.progress_bar = None;
            return Err(e);
        }

        // 会话结束: 闭合全部尾部未满窗口并派发(规格 5.3)。写历史与派发顺序同数据阶段。
        // 注意: flush 之后在形成窗口为空, 随后 save_checkpoint 存下的聚合器状态也为空;
        // 续跑时尾部区间会重新形成一根同标签窗口(文档写明, 见 Task 8)。
        self.flush_window_tail(strategy)?;

        self.flush_terminal_pending_order_events(strategy)?;

        // Final cleanup
        self.state.order_manager.cleanup_finished_orders();

        // 会话收尾。日终结算(含到期)挂在交易日收盘定时器上: 回测里最后一个交易日的
        // 数据走到收盘时, 收盘定时器在数据耗尽后照常触发, 结算已完成, 这里只需把那次
        // 结算产生的到期事件派发给策略(收尾时已没有下一个回调入口; Python 侧按事件键去重)。
        //
        // 当前交易日尚未结算(回测数据在盘中结束、实盘/paper 在收盘前停止)时保持原收尾
        // 逻辑: 补做到期结算 ——
        // 结算平时在交易日收盘时触发, 会话在收盘前结束就等不到那一刻。
        // 判据是 execution_model.is_live()
        // (仅 RealtimeExecutionClient 对接 broker 时为 true): broker 实盘不做——实盘到期
        // 由柜台处理; run_live 的 paper/replay 走 SimulatedExecutionClient, is_live()
        // 为 false, 会话结束时同样补结算(若在到期日当天停止, 用的是当时已知的最新价而非
        // 真正的到期日收盘价)。补结算与日常路径一致: 记合成成交、发 `expiry` 流事件、
        // 派发 on_expiry。
        let current_day_unsettled = self.current_day_unsettled();
        if current_day_unsettled
            && !self.execution_model.is_live()
            && let Some(last_date) = self.current_trading_day
            && let Some(next_date) = last_date.succ_opt()
        {
            let prices = self
                .last_prices
                .read()
                .expect("last_prices 读锁被污染")
                .clone();
            let expiry_timestamp = self.terminal_result_timestamp().unwrap_or(0);
            let settlement = self.settlement_manager.settle_expiries(
                next_date,
                &mut self.state.portfolio,
                &mut self.state.order_manager.trade_tracker,
                &self.instruments,
                &prices,
                &self.market_manager,
                &self.risk_manager.config,
                expiry_timestamp,
                self.bar_count,
            );
            for event in &settlement.events {
                log::info!(
                    target: "akquant::settlement",
                    "回测结束时补结算到期持仓: {} 数量 {} 现金流 {} 费用 {}",
                    event.symbol,
                    event.quantity_closed,
                    event.cash_flow,
                    event.fee
                );
            }
            if !settlement.deferred.is_empty() {
                log::warn!(
                    target: "akquant::settlement",
                    "回测结束时仍有 {} 个到期期权因缺少标的价格未能结算: {}",
                    settlement.deferred.len(),
                    settlement.deferred.join(", ")
                );
            }
            // 收尾时已没有下一根 bar 来触发常规回调入口, 这里直接发流事件并派发 on_expiry。
            self.recent_expiry_events = settlement
                .events
                .iter()
                .map(crate::context::ExpiryEvent::from_executed)
                .collect();
            self.emit_expiry_stream_events();
            self.flush_terminal_expiry_events(strategy)?;
        } else {
            self.flush_terminal_expiry_events(strategy)?;
        }

        // 最终快照只在当前交易日未结算时记; 已结算则当日收盘快照已存在。实盘在
        // 收盘宽限期内结束时记在收盘、按收盘时刻的最新价(见 terminal_result_point)。
        if current_day_unsettled
            && let (Some(timestamp), close_prices) = self.terminal_result_point()
        {
            let latest = self.last_prices.read().expect("last_prices 读锁被污染");
            let prices = close_prices.as_ref().unwrap_or(&*latest);
            self.statistics_manager.record_snapshot(
                timestamp,
                &self.state.portfolio,
                &self.instruments,
                prices,
                &self.state.order_manager.trade_tracker,
                &self.risk_manager.config,
            );
        }

        if let Some(pb) = &self.progress_bar {
            pb.finish_with_message("Backtest completed");
        }

        // 白名单在事件分发时丢弃标的外事件全程无声(见 `whitelist_filtered_
        // event_count` 字段文档) —— 会话结束时补一条汇总 info, 不逐事件打印。
        // `DataFeed` 对象输入下 Python 前置过滤覆盖不到, 这是用户唯一能看到
        // "引擎丢了多少事件"的地方。
        if self.whitelist_filtered_event_count > 0 {
            log::info!(
                target: "akquant::engine::symbol_whitelist",
                "symbol_whitelist 已在引擎层丢弃 {} 个不在白名单内的行情事件",
                self.whitelist_filtered_event_count
            );
        }

        // 闭市时段告警全局限 CLOSED_SESSION_WARN_LIMIT 条(见 data.rs), 超出的在这里汇总。
        let closed_symbols = self.closed_session_warned.len();
        if closed_symbols > crate::engine::core::CLOSED_SESSION_WARN_LIMIT {
            log::warn!(target: "akquant.engine.python",
                "闭市时段行情汇总：本次回测共 {} 个标的、{} 条行情落在闭市时段，期间不会撮合成交；只逐一告警了前 {} 个标的，其余 {} 个未逐一告警。原因与改法见上面的闭市时段告警（检查时间戳时区，或用 sessions= 指定时段模板）",
                closed_symbols,
                self.closed_session_event_count,
                crate::engine::core::CLOSED_SESSION_WARN_LIMIT,
                closed_symbols - crate::engine::core::CLOSED_SESSION_WARN_LIMIT
            );
        }

        let count = self.bar_count;
        self.finish_stream_run("completed", None);
        self.progress_bar = None;

        Ok(format!(
            "Backtest finished. Processed {} events. Total Trades: {}",
            count,
            self.state.order_manager.trades.len()
        ))
    }
}

/// 无 Python 构建下的占位实现: 解释器不存在, 不可能是 `KeyboardInterrupt`;
/// `map_py_result_bridged` 的入参已是核心错误, 直接透传。
#[cfg(not(feature = "python"))]
impl Engine {
    pub(crate) fn is_keyboard_interrupt_bridged(_err: &crate::error::AkQuantError) -> bool {
        false
    }

    pub(crate) fn map_py_result_bridged<T>(
        result: crate::error::Result<T>,
    ) -> crate::error::Result<T> {
        result
    }

    pub(crate) fn error_message_bridged(err: &crate::error::AkQuantError) -> String {
        err.to_string()
    }
}

/// Python 构建下的桥接辅助: 部分引擎方法(会话解析、生命周期排程)仍返回 `PyResult`。
///
/// 把可能携带惰性 `PyErr` 的结果转成核心错误。解释器已初始化时保留 `PyErr`
/// (`PythonError`); 未初始化时(纯 Rust 调用方)换成固定的非 Python 错误文案 ——
/// `PyErr::new`/`PyValueError::new_err` 不需要 GIL, 惰性 `PyErr` 的 `Display`/
/// `Debug` 却会调用 `Python::attach`(未初始化时 panic), 而未初始化时也拿不到
/// GIL-free 的异常消息。
#[cfg(feature = "python")]
impl Engine {
    pub(crate) fn map_py_result_bridged<T>(result: PyResult<T>) -> crate::error::Result<T> {
        match result {
            Ok(value) => Ok(value),
            Err(py_err) => {
                if Python::try_attach(|_| ()).is_some() {
                    Err(crate::error::AkQuantError::PythonError(py_err))
                } else {
                    Err(crate::error::AkQuantError::ExecutionError(
                        "运行失败: Python 解释器未初始化, 无法读取异常详情".to_string(),
                    ))
                }
            }
        }
    }

    /// 错误的可格式化文本。`PythonError` 只在解释器可用时走 `Display`(内部调用
    /// `Python::attach`), 未初始化时给固定文案, 保证 `to_string()` 不 panic。
    pub(crate) fn error_message_bridged(err: &crate::error::AkQuantError) -> String {
        match err {
            crate::error::AkQuantError::PythonError(py_err) => {
                Python::try_attach(|_| py_err.to_string())
                    .unwrap_or_else(|| "Python 异常(解释器未初始化, 无法读取异常详情)".to_string())
            }
            other => other.to_string(),
        }
    }

    /// 管线返回的错误是不是 `KeyboardInterrupt`(实盘会话的优雅停止信号)。
    ///
    /// 解释器未初始化时(纯 Rust 调用方)不可能是 `KeyboardInterrupt`, 且
    /// `Python::attach` 会 panic, 所以用 `try_attach` 并在未初始化时返回 false。
    pub(crate) fn is_keyboard_interrupt_bridged(err: &crate::error::AkQuantError) -> bool {
        match err {
            crate::error::AkQuantError::PythonError(py_err) => Python::try_attach(|py| {
                py_err.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py)
            })
            .unwrap_or(false),
            _ => false,
        }
    }
}
