use super::*;

/// 单次策略回调的返回值：(新订单、新定时器、取消的 OCO 组 ID、引擎级计划)。
type StrategyCallbackOutput = (
    Vec<Order>,
    Vec<Timer>,
    Vec<String>,
    Option<PendingEnginePlans>,
);

impl Engine {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn call_strategy_for_slot(
        &mut self,
        py: Python<'_>,
        strategy: &StrategyHandle,
        event: &Event,
        slot_index: usize,
        active_orders: Arc<Vec<Order>>,
        step_trades: Vec<Trade>,
        step_rejected_orders: Vec<Order>,
        deliver_timer: bool,
    ) -> PyResult<StrategyCallbackOutput> {
        self.active_strategy_slot = slot_index;
        let (callback, price_update) = match event {
            Event::Bar(b) => (StrategyCallback::Bar(b), Some((&b.symbol, b.close))),
            Event::Tick(t) => (StrategyCallback::Tick(t), Some((&t.symbol, t.price))),
            Event::Timer(timer) => (
                StrategyCallback::Timer {
                    payload: timer.payload.as_str(),
                    deliver: deliver_timer,
                },
                None,
            ),
            Event::OrderRequest(_)
            | Event::OrderValidated(_)
            | Event::ExecutionReport(_, _)
            | Event::TradingDayHint { .. }
            | Event::FormingBar(_)
            | Event::RegisterInstruments(_) => {
                return Ok((Vec::new(), Vec::new(), Vec::new(), None));
            }
        };
        // previous_cash / 账户指标取更新最新价之前的口径。
        let previous_cash = self.state.portfolio.cash;
        let previous_account_metrics = self.current_account_metrics();
        if let Some((symbol, price)) = price_update {
            // 快路径:symbol 通常已存在于 last_prices,get_mut 命中即可原地更新,
            // 避免每次都为 insert 克隆一次 String。写锁显式限定在本块内,
            // 在调用 get_or_create_strategy_context / 策略之前释放。
            let mut prices = self.last_prices.write().expect("last_prices 写锁被污染");
            match prices.get_mut(symbol) {
                // 价格没变就不算改动, 账户指标缓存继续有效。
                Some(slot) if *slot == price => {}
                Some(slot) => {
                    *slot = price;
                    self.prices_revision.bump();
                }
                None => {
                    prices.insert(symbol.clone(), price);
                    self.prices_revision.bump();
                }
            }
        }
        let handle = self.get_or_create_strategy_context(
            slot_index,
            active_orders,
            step_trades,
            step_rejected_orders,
            previous_cash,
            previous_account_metrics,
        );
        if self.hold_order_events_on_step() {
            // 订单回调与到期回调都留到下一步(每步列表由 StrategyProcessor 保留);
            // 到期事件在引擎侧保留到下次日终结算, 下一步照常送达(Python 侧按键去重)。
            // 锁在本块末尾释放, 调用策略之前不持上下文锁。
            let mut ctx_mut = handle.lock().expect("strategy context 锁被污染");
            ctx_mut.hold_order_events = true;
            ctx_mut.recent_expiry_events.clear();
        }
        let py_ctx = self.py_strategy_context(py, slot_index, &handle)?;
        let pending_plans = strategy.invoke(py, callback, &py_ctx)?;
        let (new_orders, new_timers, canceled_ids) = Self::take_context_outputs(&handle);
        Ok((new_orders, new_timers, canceled_ids, pending_plans))
    }

    /// 槽位绑定的策略; 未绑定时用主策略 `fallback`。
    pub(crate) fn strategy_for_slot(
        &self,
        slot_index: usize,
        fallback: &StrategyHandle,
    ) -> StrategyHandle {
        self.strategy_slot_strategies
            .get(slot_index)
            .and_then(Option::as_ref)
            .unwrap_or(fallback)
            .clone()
    }

    /// 读出策略回调在上下文里留下的订单 / 定时器 / 撤单(引擎随后投递)。
    fn take_context_outputs(
        handle: &crate::context::ContextHandle,
    ) -> (Vec<Order>, Vec<Timer>, Vec<String>) {
        let ctx = handle.lock().expect("strategy context 锁被污染");
        let mut orders = Vec::new();
        let mut timers = Vec::new();
        let mut canceled = Vec::new();
        if let Ok(o) = ctx.orders_arc.read() {
            orders.extend(o.clone());
        }
        if let Ok(t) = ctx.timers_arc.read() {
            timers.extend(t.clone());
        }
        if let Ok(c) = ctx.canceled_order_ids_arc.read() {
            canceled.extend(c.clone());
        }
        (orders, timers, canceled)
    }

    /// 把未收盘 K 线交给各策略槽做指标试算([`StrategyHandler::on_forming_bar`])。
    ///
    /// 不是行情事件: 不取策略上下文、不更新 last_prices、不收订单, 调用前后引擎
    /// 状态不变。
    pub(crate) fn dispatch_forming_bar(
        &mut self,
        py: Python<'_>,
        strategy: &StrategyHandle,
        bar: &Bar,
    ) -> PyResult<()> {
        self.ensure_strategy_slot_exists();
        for slot_index in 0..self.strategy_slots.len() {
            self.strategy_for_slot(slot_index, strategy)
                .on_forming_bar(py, bar)?;
        }
        Ok(())
    }

    /// 把闭合的窗口 bar 逐个派发给各策略槽([`StrategyCallback::WindowBar`])。
    ///
    /// 与 `StrategyProcessor` 对基础事件的处理同构(取 ctx → 调策略 → 收订单/
    /// timer/撤单/OCO 计划 → 投递), 但**不更新 last_prices**: 窗口 bar 不是行情事件。
    /// 每个槽是否真的订阅了该 (symbol, freq) 由策略侧过滤。
    pub(crate) fn dispatch_window_bars(
        &mut self,
        py: Python<'_>,
        strategy: &StrategyHandle,
        bars: Vec<Bar>,
    ) -> PyResult<()> {
        if bars.is_empty() {
            return Ok(());
        }
        self.ensure_strategy_slot_exists();
        self.ensure_strategy_context_capacity();
        let slot_count = self.strategy_slots.len();
        for bar in bars {
            // 与 StrategyProcessor 对基础事件的处理同构(见 strategy.rs 顶部注释):
            // 本步内已知的挂单要在 slot 间累加, 否则多策略下 slot 1 看不到 slot 0
            // 在同一根窗口 bar 上刚提交的单。
            let mut cycle_orders = self.state.order_manager.active_orders.clone();
            let mut active_orders = Arc::new(cycle_orders.clone());
            let step_trades = self.state.order_manager.current_step_trades.clone();
            let step_rejected_orders = self
                .state
                .order_manager
                .current_step_rejected_orders
                .clone();
            for slot_index in 0..slot_count {
                self.active_strategy_slot = slot_index;
                let previous_cash = self.state.portfolio.cash;
                let previous_account_metrics = self.current_account_metrics();
                let handle = self.get_or_create_strategy_context(
                    slot_index,
                    active_orders.clone(),
                    step_trades.clone(),
                    step_rejected_orders.clone(),
                    previous_cash,
                    previous_account_metrics,
                );
                let target = self.strategy_for_slot(slot_index, strategy);
                if !target.handles_window_bars(py)? {
                    continue;
                }
                let py_ctx = self.py_strategy_context(py, slot_index, &handle)?;
                let pending_plans =
                    target.invoke(py, StrategyCallback::WindowBar(&bar), &py_ctx)?;
                let (new_orders, new_timers, canceled_ids) = Self::take_context_outputs(&handle);
                crate::pipeline::stages::strategy::apply_pending_engine_plans(self, pending_plans);
                for id in canceled_ids {
                    self.request_strategy_cancel(id);
                }
                // 只有多策略才需要在 slot 间累加(单策略下无后续 slot 会读它)。
                // 取本 slot Context 的 `orders` 而非上面的 `new_orders`: 原因同
                // strategy.rs 的同名累加块——`orders_arc` 在带 `event_tx` 的场景下
                // 恒空, 而 `StrategyContext::buy/sell` 总会先 push 进 `orders`。
                if slot_count > 1 {
                    if let Some(Some(slot_ctx)) = self.strategy_contexts.get(slot_index) {
                        let ctx_ref = slot_ctx.lock().expect("strategy context 锁被污染");
                        cycle_orders.extend(ctx_ref.orders.iter().cloned());
                    }
                    active_orders = Arc::new(cycle_orders.clone());
                }
                for order in new_orders {
                    let _ = self.event_manager.send(Event::OrderRequest(order));
                }
                for t in new_timers {
                    self.timers.push(t);
                }
            }
        }
        Ok(())
    }

    /// 撤掉一张已登记在挂单里的订单: 通知撮合器、改订单状态、发撤单回报。
    /// 订单不在 `active_orders` 里时什么也不做, 返回 `false`。
    fn cancel_registered_order(&mut self, order_id: &str) -> bool {
        if !self
            .state
            .order_manager
            .active_orders
            .iter()
            .any(|o| o.id == order_id)
        {
            return false;
        }
        self.execution_model.on_cancel(order_id);
        if let Some(cancelled) = self
            .state
            .order_manager
            .cancel_active_order(order_id, self.clock.timestamp().unwrap_or(0))
        {
            let _ = self
                .event_manager
                .send(Event::ExecutionReport(cancelled, None));
        }
        true
    }

    /// 处理策略回调里的一笔撤单(基础事件与窗口 bar 两条派发路径共用)。
    ///
    /// 订单已是挂单时立即撤; 否则多半是同一次回调里刚下、还在事件队列里的单
    /// (issue #440), 记入 [`Engine::deferred_cancels`], 由 `ChannelProcessor` 在它
    /// 通过风控时撤掉。此时不告警: 真不认识的订单号要等事件处理完才能断定。
    pub(crate) fn request_strategy_cancel(&mut self, order_id: String) {
        if !self.cancel_registered_order(&order_id) {
            self.deferred_cancels.insert(order_id);
        }
    }

    /// 订单刚通过风控、登记为挂单: 若策略在同一次回调里已撤它, 立即撤掉(撮合之前)。
    pub(crate) fn apply_deferred_cancel(&mut self, order_id: &str) {
        if self.deferred_cancels.remove(order_id) {
            self.cancel_registered_order(order_id);
        }
    }

    /// 事件处理完仍未出现的订单号: 按修复前的方式交给撮合器(它照旧告警
    /// unknown / non-cancellable), 然后清空。
    pub(crate) fn flush_deferred_cancels(&mut self) {
        if self.deferred_cancels.is_empty() {
            return;
        }
        let mut ids: Vec<String> = self.deferred_cancels.drain().collect();
        ids.sort_unstable();
        for id in ids {
            self.execution_model.on_cancel(&id);
        }
    }

    /// 会话结束时闭合全部尾部未满窗口并派发(规格 5.3)。
    ///
    /// 供 `python.rs::run()` 的正常收尾路径与 `KeyboardInterrupt` 收尾路径共用,
    /// 避免两处各写一份同样的 flush 逻辑。写历史与派发顺序同数据阶段
    /// (`update_window` 先于 `dispatch_window_bars`)。
    pub(crate) fn flush_window_tail(
        &mut self,
        py: Python<'_>,
        strategy: &StrategyHandle,
    ) -> PyResult<()> {
        // `pending_window_bars` 只在"同一基础事件里某窗口已即时闭合、写入
        // pending_window_bars, 但 StrategyProcessor 派发那一段还没来得及跑"时
        // 非空——典型场景是 KeyboardInterrupt 在同一步的 on_bar 回调之后、
        // dispatch_window_bars 之前把 Rust 调用栈中断展开(见
        // pipeline/stages/strategy.rs)。正常的 FeedAction::End 收尾路径里,
        // 每个事件的 dispatch_window_bars 都已经在原地跑完, 这里恒为空, 该路径
        // 行为不变。这些 bar 已经被 DataProcessor 写入过 history(见
        // pipeline/stages/data.rs), 不能再 update_window 一次, 否则会重复写入。
        let mut bars = std::mem::take(&mut self.pending_window_bars);

        let tail = self
            .window_aggregator
            .write()
            .expect("window_aggregator 写锁被污染")
            .flush();
        if !tail.is_empty()
            && let Ok(mut buffer) = self.history_buffer.write()
        {
            for bar in &tail {
                buffer.update_window(bar);
            }
        }
        // 派发顺序 = pending 在前(它们更早闭合), tail 在后, 且只派发一次。
        bars.extend(tail);
        // 空列表时 dispatch_window_bars 直接返回 Ok。
        let result = self.dispatch_window_bars(py, strategy, bars);
        // 收尾之后不再有 ChannelProcessor: 收尾派发里下的单不会进引擎, 撤单按原样
        // 告警; 中断(KeyboardInterrupt)时上一步回调留下的延迟撤单也在这里清掉。
        // 无论有没有窗口要派发都要清。
        self.flush_deferred_cancels();
        result
    }

    /// 把 recent_expiry_events 逐条发成 `expiry` 流事件(日常路径与收尾补结算共用)。
    pub(crate) fn emit_expiry_stream_events(&mut self, py: Python<'_>) {
        let recent_expiry_events = self.recent_expiry_events.clone();
        for expiry_event in recent_expiry_events {
            let expiry_symbol = expiry_event.symbol.clone();
            let mut expiry_payload = HashMap::new();
            expiry_payload.insert("symbol", expiry_symbol.clone());
            expiry_payload.insert(
                "asset_type",
                format!("{:?}", expiry_event.asset_type).to_ascii_uppercase(),
            );
            expiry_payload.insert("trading_date", expiry_event.trading_date.clone());
            if let Some(expiry_date) = expiry_event.expiry_date {
                expiry_payload.insert("expiry_date", expiry_date.to_string());
            }
            expiry_payload.insert("quantity_before", expiry_event.quantity_before.to_string());
            expiry_payload.insert("quantity_closed", expiry_event.quantity_closed.to_string());
            expiry_payload.insert("cash_flow", expiry_event.cash_flow.to_string());
            if let Some(ref settlement_type) = expiry_event.settlement_type {
                expiry_payload.insert("settlement_type", settlement_type.clone());
            }
            if let Some(settlement_price) = expiry_event.settlement_price {
                expiry_payload.insert("settlement_price", settlement_price.to_string());
            }
            if let Some(ref delivery_symbol) = expiry_event.delivery_symbol {
                expiry_payload.insert("delivery_symbol", delivery_symbol.clone());
            }
            if let Some(delivery_quantity) = expiry_event.delivery_quantity {
                expiry_payload.insert("delivery_quantity", delivery_quantity.to_string());
            }
            if let Some(delivery_price) = expiry_event.delivery_price {
                expiry_payload.insert("delivery_price", delivery_price.to_string());
            }
            expiry_payload.insert("reason", expiry_event.reason.clone());
            expiry_payload.insert("description", expiry_event.description.clone());
            if let Some(owner_strategy_id) = self
                .default_strategy_id
                .clone()
                .filter(|text| !text.trim().is_empty())
            {
                expiry_payload.insert("owner_strategy_id", owner_strategy_id);
            }
            self.emit_stream_event(
                py,
                "expiry",
                Some(expiry_symbol.as_str()),
                "info",
                expiry_payload,
            );
        }
    }

    /// 收尾补结算之后, 逐个策略槽位派发 on_expiry(日常路径靠下一根 bar 的回调入口派发,
    /// 收尾时已没有下一根 bar)。
    pub(crate) fn flush_terminal_expiry_events(
        &mut self,
        py: Python<'_>,
        strategy: &StrategyHandle,
    ) -> PyResult<()> {
        if self.recent_expiry_events.is_empty() {
            return Ok(());
        }

        self.ensure_strategy_slot_exists();
        self.ensure_strategy_context_capacity();
        let slot_count = self.strategy_slots.len();
        let active_orders = Arc::new(self.state.order_manager.active_orders.clone());
        // 不清空 step 列表: 这里只派发到期回调, 订单/成交回调归 flush_terminal_pending_order_events。
        let step_trades = self.state.order_manager.current_step_trades.clone();
        let step_rejected_orders = self
            .state
            .order_manager
            .current_step_rejected_orders
            .clone();
        let previous_cash = self.state.portfolio.cash;
        let previous_account_metrics = self.current_account_metrics();

        for slot_index in 0..slot_count {
            self.active_strategy_slot = slot_index;
            let handle = self.get_or_create_strategy_context(
                slot_index,
                active_orders.clone(),
                step_trades.clone(),
                step_rejected_orders.clone(),
                previous_cash,
                previous_account_metrics,
            );
            let py_ctx = self.py_strategy_context(py, slot_index, &handle)?;
            self.strategy_for_slot(slot_index, strategy).invoke(
                py,
                StrategyCallback::TerminalExpiry,
                &py_ctx,
            )?;
        }
        Ok(())
    }

    pub(crate) fn flush_terminal_pending_order_events(
        &mut self,
        py: Python<'_>,
        strategy: &StrategyHandle,
    ) -> PyResult<()> {
        // 日终过期的 Day 单也在这里派发: 最后一个交易日收盘结算之后已没有下一个
        // 策略事件来触发常规回调入口。
        if self.state.order_manager.current_step_trades.is_empty()
            && self
                .state
                .order_manager
                .current_step_rejected_orders
                .is_empty()
            && self
                .state
                .order_manager
                .current_step_expired_orders
                .is_empty()
            && self
                .state
                .order_manager
                .current_step_finalized_orders
                .is_empty()
        {
            return Ok(());
        }

        self.ensure_strategy_slot_exists();
        self.ensure_strategy_context_capacity();
        let slot_count = self.strategy_slots.len();
        let active_orders = Arc::new(self.state.order_manager.active_orders.clone());
        let step_trades = self.state.order_manager.current_step_trades.clone();
        let step_rejected_orders = self
            .state
            .order_manager
            .current_step_rejected_orders
            .clone();
        let previous_cash = self.state.portfolio.cash;
        let previous_account_metrics = self.current_account_metrics();

        for slot_index in 0..slot_count {
            self.active_strategy_slot = slot_index;
            let handle = self.get_or_create_strategy_context(
                slot_index,
                active_orders.clone(),
                step_trades.clone(),
                step_rejected_orders.clone(),
                previous_cash,
                previous_account_metrics,
            );
            let py_ctx = self.py_strategy_context(py, slot_index, &handle)?;
            self.strategy_for_slot(slot_index, strategy).invoke(
                py,
                StrategyCallback::TerminalOrderEvents,
                &py_ctx,
            )?;
        }

        self.state.order_manager.current_step_trades.clear();
        self.state
            .order_manager
            .current_step_rejected_orders
            .clear();
        self.state.order_manager.current_step_expired_orders.clear();
        self.state
            .order_manager
            .current_step_finalized_orders
            .clear();
        Ok(())
    }
}
