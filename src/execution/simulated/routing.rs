use super::*;

impl SimulatedExecutionClient {
    pub(super) fn prepare_slice_tracking(&mut self, timestamp: i64) {
        if self.slice_tracking_timestamp == Some(timestamp) {
            return;
        }
        self.slice_tracking_timestamp = Some(timestamp);
        self.attempted_same_cycle_order_ids.clear();
        self.deferred_same_cycle_order_ids.clear();
    }

    pub(super) fn clear_slice_tracking(&mut self) {
        self.attempted_same_cycle_order_ids.clear();
        self.deferred_same_cycle_order_ids.clear();
        self.slice_tracking_timestamp = None;
    }

    pub(super) fn event_symbol(event: &Event) -> Option<&str> {
        match event {
            Event::Bar(bar) => Some(bar.symbol.as_str()),
            Event::Tick(tick) => Some(tick.symbol.as_str()),
            _ => None,
        }
    }

    /// 同刻带区间 bar 不得撮合该单: bar 的 `interval_start < timestamp`、与订单
    /// 同品种、`timestamp == created_at`, 且订单是在 tick/定时器回调里下的(在这根
    /// bar 之前处理)。`on_bar` 里下的单不受影响; 留给后续事件(含本时间片的 tick)。
    pub(super) fn skips_same_time_interval_bar(&self, order: &Order, event: &Event) -> bool {
        matches!(
            event,
            Event::Bar(bar)
                if bar.symbol == order.symbol
                    && bar.timestamp == order.created_at
                    && bar.interval_start.is_some_and(|s| s < bar.timestamp)
        ) && self.created_off_bar_ids.contains(&order.id)
    }

    /// 两条互不相交的撮合通道(simulate_ticks): 模拟 tick 上创建的订单只由 tick
    /// 事件撮合, 其余订单只由非 tick 事件(K 线、定时器、集合竞价统一撮合的合成
    /// 事件)撮合。返回 true 表示该事件不得撮合该订单。开关关闭时恒为 false。
    pub(super) fn in_other_lane(&self, order: &Order, event: &Event) -> bool {
        self.simulated_ticks
            && (matches!(event, Event::Tick(_)) != self.sim_tick_order_ids.contains(&order.id))
    }

    pub(super) fn event_timestamp(event: &Event) -> Option<i64> {
        match event {
            Event::Bar(bar) => Some(bar.timestamp),
            Event::Tick(tick) => Some(tick.timestamp),
            _ => None,
        }
    }

    pub(super) fn is_order_active(order: &Order) -> bool {
        !matches!(
            order.status,
            OrderStatus::Cancelled
                | OrderStatus::Filled
                | OrderStatus::Rejected
                | OrderStatus::Expired
        )
    }

    pub(super) fn effective_policy(
        order: &Order,
        ctx: &crate::context::EngineContext,
    ) -> ExecutionPolicyCore {
        order
            .fill_policy_override
            .unwrap_or(ctx.execution_policy_core)
    }

    pub(super) fn is_same_cycle_close_policy(policy: ExecutionPolicyCore) -> bool {
        policy.price_basis == PriceBasis::Close
            && policy.bar_offset == 0
            && matches!(policy.temporal, TemporalPolicy::SameCycle)
    }

    pub(super) fn is_same_cycle_close_order(
        &self,
        order: &Order,
        ctx: &crate::context::EngineContext,
    ) -> bool {
        Self::is_same_cycle_close_policy(Self::effective_policy(order, ctx))
    }

    /// Whether the order is scheduled to attempt its fill during the current
    /// timestamp. Same-cycle-close orders fill at the close of their creation
    /// bar (created_at == now); next-open orders fill at the open of the first
    /// bar after submission (created_at < now while still active).
    pub(super) fn fills_current_cycle(
        &self,
        order: &Order,
        ctx: &crate::context::EngineContext,
    ) -> bool {
        let policy = Self::effective_policy(order, ctx);
        if Self::is_same_cycle_close_policy(policy) {
            order.created_at == ctx.current_time
        } else {
            order.created_at < ctx.current_time
        }
    }

    /// A co-submitted (same created_at) cross-symbol reduce/close order that
    /// also fills this cycle — its proceeds should fund `order` before it fills.
    pub(super) fn has_cosubmitted_cross_symbol_reduce_pending(
        &self,
        order: &Order,
        ctx: &crate::context::EngineContext,
    ) -> bool {
        self.orders.values().any(|candidate| {
            Self::is_order_active(candidate)
                && candidate.symbol != order.symbol
                && candidate.created_at == order.created_at
                && self.fills_current_cycle(candidate, ctx)
                && crate::model::is_reduce_first_order(candidate.side, candidate.position_effect)
        })
    }

    pub(super) fn should_defer_order_on_current_event(
        &self,
        order: &Order,
        event: &Event,
        ctx: &crate::context::EngineContext,
    ) -> bool {
        if !self.fills_current_cycle(order, ctx) {
            return false;
        }
        if crate::model::is_reduce_first_order(order.side, order.position_effect) {
            return false;
        }
        Self::event_symbol(event)
            .map(|symbol| order.symbol == symbol)
            .unwrap_or(false)
            && self.has_cosubmitted_cross_symbol_reduce_pending(order, ctx)
    }

    pub(super) fn should_finalize_order(
        &self,
        order: &Order,
        ctx: &crate::context::EngineContext,
    ) -> bool {
        // bracket 止损止盈子单在进场单按收盘价成交之后才生成, 这根 K 线的区间
        // 已经走完, 不能再拿它撮合子单(否则进场前出现过的最低价会当场触发止损)。
        // 子单从下一根 K 线开始撮合, 与下一根成交的模式一致。
        Self::is_order_active(order)
            && (self.deferred_same_cycle_order_ids.contains(&order.id)
                || (order.created_at == ctx.current_time
                    && !order.is_bracket_exit()
                    && self.is_same_cycle_close_order(order, ctx)
                    && !self.attempted_same_cycle_order_ids.contains(&order.id)))
    }

    pub(super) fn sorted_queue(&self) -> Vec<String> {
        let mut queue: Vec<String> = self.order_queue.clone();
        queue.sort_by_key(|order_id| {
            self.orders
                .get(order_id)
                .map(|order| match order.side {
                    crate::model::OrderSide::Sell => 0_u8,
                    crate::model::OrderSide::Buy => 1_u8,
                })
                .unwrap_or(2_u8)
        });
        queue
    }

    /// 单个品种的在途订单队列, 排序口径与 [`Self::sorted_queue`] 相同。
    /// `match_with_events` 的 Bar/Tick 事件只可能撮合同品种订单, 按事件品种取
    /// 候选即可; 顺序(先卖后买, 同方向按提交顺序)与全量队列里的相对顺序一致。
    pub(super) fn sorted_symbol_queue(&self, symbol: &str) -> Vec<String> {
        let mut queue: Vec<String> = match self.symbol_orders.get(symbol) {
            Some(ids) => ids.clone(),
            None => return Vec::new(),
        };
        queue.sort_by_key(|order_id| {
            self.orders
                .get(order_id)
                .map(|order| match order.side {
                    crate::model::OrderSide::Sell => 0_u8,
                    crate::model::OrderSide::Buy => 1_u8,
                })
                .unwrap_or(2_u8)
        });
        queue
    }

    pub(super) fn sync_order_from_report(&mut self, report: &Event) {
        if let Event::ExecutionReport(updated_order, _) = report
            && let Some(existing) = self.orders.get_mut(&updated_order.id)
        {
            existing.status = updated_order.status;
            // 成交时缩量会改写订单数量
            existing.quantity = updated_order.quantity;
            existing.filled_quantity = updated_order.filled_quantity;
            existing.average_filled_price = updated_order.average_filled_price;
            existing.commission = updated_order.commission;
            existing.updated_at = updated_order.updated_at;
        }
    }

    pub(super) fn cleanup_finished_orders(&mut self) {
        let mut finished_ids = Vec::new();
        for id in &self.order_queue {
            if let Some(order) = self.orders.get(id) {
                if !Self::is_order_active(order) {
                    finished_ids.push(id.clone());
                }
            } else {
                finished_ids.push(id.clone());
            }
        }
        for id in finished_ids {
            if let Some(order) = self.orders.remove(&id) {
                let mut empty = false;
                if let Some(ids) = self.symbol_orders.get_mut(&order.symbol) {
                    ids.retain(|queued| queued != &id);
                    empty = ids.is_empty();
                }
                if empty {
                    self.symbol_orders.remove(&order.symbol);
                }
            }
            self.created_off_bar_ids.remove(&id);
            // 只有打开 simulate_ticks 时才登记过(关闭时不多做一次集合删除)
            if self.simulated_ticks {
                self.sim_tick_order_ids.remove(&id);
            }
        }
        self.order_queue.retain(|id| self.orders.contains_key(id));
    }
}
