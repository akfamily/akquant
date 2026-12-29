use super::*;

impl StrategyContext {
    pub fn new(init: ContextInit) -> Self {
        let (frozen_cash_inputs, frozen_cash_value) = init.account_frozen_cash.into_state();
        StrategyContext {
            orders: Vec::new(),
            canceled_order_ids: Vec::new(),
            noted_oco_pairs: Vec::new(),
            pre_rejected_order_ids: Vec::new(),
            timers: Vec::new(),
            orders_arc: Arc::new(RwLock::new(Vec::new())),
            canceled_order_ids_arc: Arc::new(RwLock::new(Vec::new())),
            active_orders_arc: init.active_orders,
            timers_arc: Arc::new(RwLock::new(Vec::new())),
            cash: init.cash,
            previous_cash: init.previous_cash,
            positions: init.positions,
            available_positions: init.available_positions,
            position_entry_prices: init.position_entry_prices,
            session: init.session,
            current_time: init.current_time,
            closed_trades: init.closed_trades,
            recent_trades: init.recent_trades,
            recent_rejected_orders: init.recent_rejected_orders,
            recent_expired_orders: init.recent_expired_orders,
            recent_finalized_orders: init.recent_finalized_orders,
            recent_expiry_events: init.recent_expiry_events,
            history_buffer: init.history_buffer,
            window_aggregator: init.window_aggregator,
            event_tx: init.event_tx,
            risk_config: init.risk_config,
            strategy_id: init.strategy_id,
            account_equity: init.account_equity,
            account_market_value: init.account_market_value,
            account_notional_value: init.account_notional_value,
            account_used_margin: init.account_used_margin,
            account_unrealized_pnl: init.account_unrealized_pnl,
            account_maintenance_ratio: init.account_maintenance_ratio,
            account_short_market_value: init.account_short_market_value,
            frozen_cash_inputs,
            frozen_cash_value,
            previous_account_equity: init.previous_account_equity,
            previous_account_market_value: init.previous_account_market_value,
            previous_account_notional_value: init.previous_account_notional_value,
            previous_account_used_margin: init.previous_account_used_margin,
            previous_account_unrealized_pnl: init.previous_account_unrealized_pnl,
            previous_account_maintenance_ratio: init.previous_account_maintenance_ratio,
            margin_accrued_interest: init.margin_accrued_interest,
            margin_daily_interest: init.margin_daily_interest,
            instruments: init.instruments,
            last_prices: init.last_prices,
            trading_day: init.sessions.trading_day,
            sessions: init.sessions,
            stats_state: init.stats_state,
            stats_equity: init.stats_equity,
            order_ledger: init.order_ledger.unwrap_or_default(),
            slot_ownership: init.slot_ownership,
            hold_order_events: false,
        }
    }

    /// 提交一张已构造好的订单: 记入本回调的 `orders`, 再交给引擎(回测走事件通道,
    /// 无通道时进 `orders_arc` 由引擎在回调返回后收走)。
    ///
    /// 这是下单的纯 Rust 入口, Python 的 `buy` / `sell` 在解析参数后也走这里。
    pub fn submit_order(&mut self, order: Order) {
        self.orders.push(order.clone());
        if let Some(tx) = &self.event_tx {
            let _ = tx.send(Event::OrderRequest(order));
        } else if let Ok(mut orders) = self.orders_arc.write() {
            orders.push(order);
        }
    }

    /// 提交一张下单前检查已经拒掉的订单: 交给引擎的那一份带着拒单原因, 引擎见到
    /// 即按拒单处理、不再跑风控规则(见 `ChannelProcessor`)。记入本回调 `orders`
    /// 的那一份不带原因, 与随后被内置风控拒掉的订单在本回调内的样子相同。
    pub fn submit_pre_rejected_order(&mut self, mut order: Order, reason: String) {
        self.orders.push(order.clone());
        self.pre_rejected_order_ids.push(order.id.clone());
        order.reject_reason = if reason.is_empty() {
            PRE_REJECT_DEFAULT_REASON.to_string()
        } else {
            reason
        };
        if let Some(tx) = &self.event_tx {
            let _ = tx.send(Event::OrderRequest(order));
        } else if let Ok(mut orders) = self.orders_arc.write() {
            orders.push(order);
        }
    }

    pub(super) fn submit_new_order(&mut self, order: Order, pre_reject_reason: Option<String>) {
        match pre_reject_reason {
            Some(reason) => self.submit_pre_rejected_order(order, reason),
            None => self.submit_order(order),
        }
    }

    /// 撮合同口径的时段视图（本时间片表 → 解析器按时刻），供 `session_of` 使用。
    pub(super) fn with_session_view<R>(&self, f: impl FnOnce(SessionView<'_>) -> R) -> R {
        let slice = self.sessions.slice_sessions.upgrade();
        f(SessionView {
            slice: slice.as_deref(),
            resolver: self.sessions.session_resolver.as_deref(),
            instruments: Some(&self.instruments),
        })
    }

    /// 把在途订单投影进持仓,返回预期持仓。
    ///
    /// 合并 `active_orders`(往期挂单)与 `orders`(本回调已提交),口径对齐
    /// `EngineCore::current_frozen_cash`:只认非终态(`New`/`Submitted`/
    /// `PartiallyFilled`),按 `remaining = quantity - filled_quantity` 折算。
    ///
    /// `reducing_only=true` 只投影**减仓**方向的在途单(平仓/`reduce_only`),
    /// 用于 auto 拆腿判定"还能平多少";`false` 投影全部在途单(按各自
    /// `position_effect`),用于目标仓位算 delta 判定"仓位将落在哪"。
    pub(super) fn project_pending_position(
        &self,
        symbol: &str,
        reducing_only: bool,
        skip_bracket_exits: bool,
    ) -> Decimal {
        self.project_pending_position_excluding(symbol, reducing_only, skip_bracket_exits, &[])
    }

    /// 同 `project_pending_position`, 另外不计 `excluded` 里列出的在途单(按订单号):
    /// 用来在真正撤单之前预估"撤掉这些单之后"的投影持仓。
    pub(super) fn project_pending_position_excluding(
        &self,
        symbol: &str,
        reducing_only: bool,
        skip_bracket_exits: bool,
        excluded: &[String],
    ) -> Decimal {
        let mut projected = self.positions.get(symbol).copied().unwrap_or(Decimal::ZERO);
        let pending: Vec<&Order> = self
            .active_orders_arc
            .iter()
            .chain(self.orders.iter())
            .filter(|order| {
                order.symbol == symbol
                    && matches!(
                        order.status,
                        crate::model::OrderStatus::New
                            | crate::model::OrderStatus::Submitted
                            | crate::model::OrderStatus::PartiallyFilled
                    )
                    && (!reducing_only || crate::model::is_position_reducing_order(order))
                    && order.quantity - order.filled_quantity > Decimal::ZERO
                    // 本次回调里已请求撤单的在途单不再计入(与 get_open_orders 同口径):
                    // 撤单在回调返回后、新订单过风控之前生效, 先撤后下才能按撤单后的
                    // 仓位算差额。
                    && !self.canceled_order_ids.contains(&order.id)
                    && !self.pre_rejected_order_ids.contains(&order.id)
                    && !excluded.contains(&order.id)
                    && !(skip_bracket_exits && order.is_bracket_exit())
            })
            .collect();
        // 本回调里刚登记的 OCO 对(引擎尚未写组号): 同品种同方向时只留剩余量大的一张。
        // 只用于投影持仓; 可平持仓(auto 拆腿)保持原口径。
        let mut pending = pending;
        if !reducing_only {
            for (first, second) in &self.noted_oco_pairs {
                let a = pending.iter().position(|order| &order.id == first);
                let b = pending.iter().position(|order| &order.id == second);
                if let (Some(a), Some(b)) = (a, b)
                    && pending[a].side == pending[b].side
                    && pending[a].oco_group_key().is_none()
                    && pending[b].oco_group_key().is_none()
                {
                    let drop = if crate::model::larger_remaining(pending[b], pending[a]) {
                        a
                    } else {
                        b
                    };
                    pending.remove(drop);
                }
            }
        }
        // 同一 OCO 组(如 bracket 的止损止盈)只会成交一条腿, 按一组投影一次
        for order in crate::model::dedup_oco_legs(pending, crate::model::larger_remaining) {
            let reducing = crate::model::is_position_reducing_order(order);
            let remaining = order.quantity - order.filled_quantity;
            // 减仓单统一按 Close 语义投影:`project_position_after` 已对平仓量
            // 做 `min(remaining, |pos|)` 封顶,等价于 vn.py 的 `min(frozen, pos)`。
            // 净仓模型下 CloseToday / CloseYesterday 与 Close 同效。
            let effect = if reducing {
                crate::model::PositionEffect::Close
            } else {
                order.position_effect
            };
            projected =
                crate::model::project_position_after(order.side, effect, projected, remaining);
        }
        projected
    }
}
