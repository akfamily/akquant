use crate::event::Event;
use crate::execution::matcher::{MatchContext, PriceLimitMode};
use crate::log_context::{execution_order_context_from_event, render_log_message};
use crate::model::{
    Order, OrderSide, OrderStatus, OrderType, PositionEffect, PriceBasis, TimeInForce, Timer,
    Trade,
};
use rust_decimal::Decimal;
use uuid::Uuid;

/// 通用撮合逻辑
pub struct CommonMatcher;

impl CommonMatcher {
    fn effective_timer_execution_timestamp(timer: &Timer) -> i64 {
        timer
            .payload
            .strip_prefix("__framework_cross_section__|")
            .and_then(|payload| payload.rsplit('|').next())
            .and_then(|value| value.parse::<i64>().ok())
            .unwrap_or(timer.timestamp)
    }

    fn cancelled_unfilled_ioc_fok_warning(order: &Order, event: &Event) -> String {
        render_log_message(
            format!(
                "Cancelled {:?} order because it was not filled on current event",
                order.time_in_force
            ),
            execution_order_context_from_event(order, event),
        )
    }

    fn deferred_triggered_stop_limit_warning(
        order: &Order,
        event: &Event,
        trigger_price: Decimal,
        limit_price: Decimal,
    ) -> String {
        render_log_message(
            format!(
                "Deferred triggered stop-limit order because trigger price {trigger_price} breached limit price {limit_price} during in-bar activation"
            ),
            execution_order_context_from_event(order, event),
        )
    }

    /// 按订单覆盖或引擎滑点模型计算成交价; 开启 `round_fill_price` 时按标的
    /// `tick_size` 向不利方向取整(买向上、卖向下), 否则不按 tick 取整。
    ///
    /// 卖出价有下限: 基准价为正时, 滑点后不低于 `min(基准价, 1 个 tick)`,
    /// 避免滑点大于价格时出现 0 或负的成交价; 基准价本身低于 1 跳时不抬高卖价。
    /// 基准价不为正(如负价期货)时不设下限。
    fn apply_slippage(order: &Order, base_price: Decimal, ctx: &MatchContext) -> Decimal {
        let tick_size = ctx.instrument.tick_size();
        let slipped = Self::slipped_price(order, base_price, ctx, tick_size);
        let slipped = if ctx.round_fill_price
            && slipped != base_price
            && tick_size > Decimal::ZERO
        {
            Self::round_price_adverse(slipped, order.side, tick_size)
        } else {
            slipped
        };
        if order.side == OrderSide::Sell && base_price > Decimal::ZERO {
            slipped.max(base_price.min(tick_size))
        } else {
            slipped
        }
    }

    /// 按 `tick_size` 向不利方向取整: 买价向上、卖价向下。
    fn round_price_adverse(price: Decimal, side: OrderSide, tick_size: Decimal) -> Decimal {
        let ticks = price / tick_size;
        let rounded = match side {
            OrderSide::Buy => ticks.ceil(),
            OrderSide::Sell => ticks.floor(),
        };
        rounded * tick_size
    }

    /// 滑点/取整后的成交价是否越过限价单的委托限价(买高于限价、卖低于限价)。
    /// 只在开启 `round_fill_price` 时用于判定不成交。
    fn slipped_violates_limit(order: &Order, price: Decimal) -> bool {
        match (order.order_type, order.price) {
            (OrderType::Limit, Some(limit)) => match order.side {
                OrderSide::Buy => price > limit,
                OrderSide::Sell => price < limit,
            },
            _ => false,
        }
    }

    fn slipped_price(
        order: &Order,
        base_price: Decimal,
        ctx: &MatchContext,
        tick_size: Decimal,
    ) -> Decimal {
        let override_type = order
            .slippage_type_override
            .as_ref()
            .map(|v| v.trim().to_ascii_lowercase());
        let override_value = order.slippage_value_override;
        match (override_type.as_deref(), override_value) {
            (Some("fixed"), Some(delta)) => match order.side {
                OrderSide::Buy => base_price + delta,
                OrderSide::Sell => base_price - delta,
            },
            (Some("percent"), Some(rate)) => match order.side {
                OrderSide::Buy => base_price * (Decimal::ONE + rate),
                OrderSide::Sell => base_price * (Decimal::ONE - rate),
            },
            _ => ctx
                .slippage
                .calculate_price(base_price, order.quantity, order.side, tick_size),
        }
    }

    /// 按配置把含滑点的成交价钳在当根 `[最低价, 最高价]` 内: 滑点只能把价格推到
    /// 当根出现过的最不利价, 不产生当根没有成交过的价格。最高最低价不合法
    /// (最低价高于最高价)时不钳。
    fn clamp_to_bar_range(bar: &crate::model::Bar, price: Decimal, ctx: &MatchContext) -> Decimal {
        if !ctx.clamp_slippage_to_bar || bar.low > bar.high {
            return price;
        }
        price.clamp(bar.low, bar.high)
    }

    /// 涨跌停撮合: 返回钳制到板内的成交价, 本根 bar 不允许该方向成交时返回 `None`。
    ///
    /// 先按买卖方向把成交价钳回 `[跌停价, 涨停价]`(滑点不应产生板外成交价),
    /// 再按模式判定是否被板拦住: `Strict` 看成交价是否触板(半 tick 容差),
    /// `OneWord` 看整根 bar 是否贴板(买盘要求最低价仍在涨停, 卖盘要求最高价仍在
    /// 跌停)。该方向的涨跌停价缺失(数据没有这一列)时不拦。
    fn apply_price_limit(
        order: &Order,
        bar: &crate::model::Bar,
        price: Decimal,
        ctx: &MatchContext,
    ) -> Option<Decimal> {
        let Some(spec) = ctx.price_limit else {
            return Some(price);
        };
        let half_tick = ctx.instrument.tick_size() / Decimal::from(2);
        let (clamped, blocked) = match order.side {
            OrderSide::Buy => match spec.limit_up {
                Some(limit_up) => {
                    let clamped = price.min(limit_up);
                    let blocked = match spec.mode {
                        PriceLimitMode::Strict => clamped >= limit_up - half_tick,
                        PriceLimitMode::OneWord => bar.low >= limit_up - half_tick,
                    };
                    (clamped, blocked)
                }
                None => (price, false),
            },
            OrderSide::Sell => match spec.limit_down {
                Some(limit_down) => {
                    let clamped = price.max(limit_down);
                    let blocked = match spec.mode {
                        PriceLimitMode::Strict => clamped <= limit_down + half_tick,
                        PriceLimitMode::OneWord => bar.high <= limit_down + half_tick,
                    };
                    (clamped, blocked)
                }
                None => (price, false),
            },
        };
        (!blocked).then_some(clamped)
    }

    fn update_trailing_trigger_with_bar(order: &mut Order, high: Decimal, low: Decimal) {
        let Some(offset) = order.trail_offset else {
            return;
        };
        if offset <= Decimal::ZERO {
            return;
        }
        match order.side {
            OrderSide::Sell => {
                let prev = order.trail_reference_price.unwrap_or(high);
                let next = prev.max(high);
                order.trail_reference_price = Some(next);
                order.trigger_price = Some(next - offset);
            }
            OrderSide::Buy => {
                let prev = order.trail_reference_price.unwrap_or(low);
                let next = prev.min(low);
                order.trail_reference_price = Some(next);
                order.trigger_price = Some(next + offset);
            }
        }
    }

    fn update_trailing_trigger_with_tick(order: &mut Order, price: Decimal) {
        let Some(offset) = order.trail_offset else {
            return;
        };
        if offset <= Decimal::ZERO {
            return;
        }
        match order.side {
            OrderSide::Sell => {
                let prev = order.trail_reference_price.unwrap_or(price);
                let next = prev.max(price);
                order.trail_reference_price = Some(next);
                order.trigger_price = Some(next - offset);
            }
            OrderSide::Buy => {
                let prev = order.trail_reference_price.unwrap_or(price);
                let next = prev.min(price);
                order.trail_reference_price = Some(next);
                order.trigger_price = Some(next + offset);
            }
        }
    }

    fn promote_triggered_order_type(order: &mut Order) {
        match order.order_type {
            OrderType::StopMarket | OrderType::StopTrail => order.order_type = OrderType::Market,
            OrderType::StopLimit | OrderType::StopTrailLimit => order.order_type = OrderType::Limit,
            _ => {}
        }
    }

    /// 数量规则校验(买入与显式开仓卖单): 违反时返回拒单原因.
    ///
    /// 未设置 min_quantity / quantity_step 时两者均回落到 lot_size, 退化为旧的
    /// "lot_size 整除"校验并保留原拒单文案。Python 预检
    /// (``order_rules.quantity_rule_violation``) 与本函数共用
    /// ``tests/rule_check_vectors.json`` 的对拍用例。
    pub(crate) fn quantity_rule_reject_reason(
        quantity: Decimal,
        min_qty: Decimal,
        step: Decimal,
        lot_size: Decimal,
    ) -> Option<String> {
        // 两个新字段都未显式设置时回落到 lot_size: 完整保留旧的"lot_size 整除"
        // 校验(含小于一手的情形)与原拒单文案。
        let legacy = min_qty == lot_size && step == lot_size;
        if legacy {
            if lot_size > Decimal::ZERO && quantity % lot_size != Decimal::ZERO {
                return Some(format!(
                    "Quantity {} is not a multiple of lot size {}",
                    quantity, lot_size
                ));
            }
            return None;
        }
        if min_qty > Decimal::ZERO && quantity < min_qty {
            return Some(format!(
                "Quantity {} violates quantity rule: below minimum quantity {}",
                quantity, min_qty
            ));
        }
        if step > Decimal::ZERO && (quantity - min_qty.max(Decimal::ZERO)) % step != Decimal::ZERO {
            return Some(format!(
                "Quantity {} violates quantity rule: not aligned to quantity step {} from minimum quantity {}",
                quantity,
                step,
                min_qty.max(Decimal::ZERO)
            ));
        }
        None
    }

    /// 核心撮合逻辑 (支持穿透检查、Bar内止损、价格改善)
    ///
    /// :param order: 订单
    /// :param ctx: 撮合上下文
    /// :param check_lot_size: 是否检查最小交易单位 (针对股票买入等场景)
    pub fn match_order(
        order: &mut Order,
        ctx: &MatchContext,
        check_lot_size: bool,
    ) -> Option<Event> {
        let event = ctx.event;
        let instrument = ctx.instrument;
        let execution_policy = ctx.execution_policy_core;
        let volume_limit_pct = ctx.volume_limit_pct;
        let bar_index = ctx.bar_index;

        // 0. 检查数量规则: 买入与显式开仓卖单须 >= 最低买入量, 且 (数量 - 最低买入量)
        // 为递增单位的整数倍; 减仓卖出(含零股清仓)不在此校验。
        // 未设置 min_quantity / quantity_step 时两者均回落到 lot_size, 退化为旧的
        // "lot_size 整除"校验并保留原拒单文案。
        let is_opening_order = order.side == OrderSide::Buy
            || (order.side == OrderSide::Sell
                && order.position_effect == PositionEffect::Open);
        if check_lot_size && is_opening_order {
            let reject_reason = Self::quantity_rule_reject_reason(
                order.quantity,
                instrument.min_quantity(),
                instrument.quantity_step(),
                instrument.lot_size(),
            );
            if let Some(reason) = reject_reason {
                order.status = OrderStatus::Rejected;
                order.reject_reason = reason;
                match event {
                    Event::Bar(b) => order.updated_at = b.timestamp,
                    Event::Tick(t) => order.updated_at = t.timestamp,
                    Event::Timer(t) => {
                        order.updated_at = Self::effective_timer_execution_timestamp(t)
                    }
                    _ => {}
                }
                log::warn!(
                    "{}",
                    render_log_message(
                        format!("Rejected order because {}", order.reject_reason),
                        execution_order_context_from_event(order, event),
                    )
                );
                return Some(Event::ExecutionReport(order.clone(), None));
            }
        }

        match event {
            Event::Bar(bar) => {
                if order.symbol != bar.symbol {
                    return None;
                }

                // 执行时交易状态复核: 该标的在这根 bar 不可交易, 本根不成交;
                // 订单保留, IOC/FOK 仍按原有效期撤销。
                if ctx.trade_state_blocked {
                    if order.time_in_force == TimeInForce::IOC
                        || order.time_in_force == TimeInForce::FOK
                    {
                        order.status = OrderStatus::Cancelled;
                        order.updated_at = bar.timestamp;
                        log::warn!(
                            "{}",
                            Self::cancelled_unfilled_ioc_fok_warning(order, event)
                        );
                        return Some(Event::ExecutionReport(order.clone(), None));
                    }
                    return None;
                }

                if matches!(
                    order.order_type,
                    OrderType::StopTrail | OrderType::StopTrailLimit
                ) {
                    Self::update_trailing_trigger_with_bar(order, bar.high, bar.low);
                }

                // 1. Volume Check (Suspension)
                if !ctx.ignore_volume && bar.volume <= Decimal::ZERO {
                    return None;
                }

                // 2. Check Stop Trigger
                let mut is_triggered_now = false;
                let mut trigger_price_val = None;

                if let Some(trigger_price) = order.trigger_price {
                    // Check Gap (Open vs Trigger)
                    let gap_triggered = match order.side {
                        OrderSide::Buy => bar.open >= trigger_price,
                        OrderSide::Sell => bar.open <= trigger_price,
                    };

                    // Check In-Bar (High/Low vs Trigger)
                    let in_bar_triggered = if !gap_triggered {
                        match order.side {
                            OrderSide::Buy => bar.high >= trigger_price,
                            OrderSide::Sell => bar.low <= trigger_price,
                        }
                    } else {
                        false
                    };

                    if gap_triggered || in_bar_triggered {
                        is_triggered_now = true;
                        trigger_price_val = Some(trigger_price);
                        order.trigger_price = None; // Clear trigger

                        // Update Order Type
                        Self::promote_triggered_order_type(order);
                    } else {
                        return None; // Not triggered
                    }
                }

                // 3. Execution Logic
                let mut execute_price: Option<Decimal> = None;

                // Determine Market Base Price
                let market_price = match (execution_policy.price_basis, execution_policy.bar_offset)
                {
                    (PriceBasis::Open, 1) => bar.open,
                    (PriceBasis::Close, 0) => bar.close,
                    (PriceBasis::Close, 1) => bar.close,
                    (PriceBasis::Ohlc4, 1) => {
                        (bar.open + bar.high + bar.low + bar.close) / Decimal::from(4)
                    }
                    (PriceBasis::Hl2, 1) => (bar.high + bar.low) / Decimal::from(2),
                    (PriceBasis::Open, _) => bar.open,
                    (PriceBasis::Close, _) => bar.close,
                    (PriceBasis::Ohlc4, _) => {
                        (bar.open + bar.high + bar.low + bar.close) / Decimal::from(4)
                    }
                    (PriceBasis::Hl2, _) => (bar.high + bar.low) / Decimal::from(2),
                };

                match order.order_type {
                    OrderType::Market => {
                        // Special handling for Stop-Market triggered IN-BAR
                        if is_triggered_now {
                            if let Some(tp) = trigger_price_val {
                                // Re-check gap to decide price
                                let is_gap = match order.side {
                                    OrderSide::Buy => bar.open >= tp,
                                    OrderSide::Sell => bar.open <= tp,
                                };

                                if is_gap {
                                    execute_price = Some(bar.open);
                                } else {
                                    // In-bar trigger: execute at trigger price
                                    execute_price = Some(tp);
                                }
                            } else {
                                execute_price = Some(market_price);
                            }
                        } else {
                            // Standard Market Order
                            execute_price = Some(market_price);
                        }
                    }
                    OrderType::Limit => {
                        if let Some(limit_price) = order.price {
                            // 3.1 Check Executability (Low/High Penetration)
                            let can_execute = match order.side {
                                OrderSide::Buy => bar.low <= limit_price,
                                OrderSide::Sell => bar.high >= limit_price,
                            };

                            if can_execute {
                                // 3.2 Determine Fill Price
                                let mut final_fill_price = limit_price;

                                if execution_policy.price_basis == PriceBasis::Open {
                                    match order.side {
                                        OrderSide::Buy => {
                                            if bar.open < limit_price {
                                                final_fill_price = bar.open;
                                            }
                                        }
                                        OrderSide::Sell => {
                                            if bar.open > limit_price {
                                                final_fill_price = bar.open;
                                            }
                                        }
                                    }
                                }

                                // 3.3 Apply Stop-Limit Constraints (In-Bar Trigger)
                                if is_triggered_now && let Some(tp) = trigger_price_val {
                                    let is_gap = match order.side {
                                        OrderSide::Buy => bar.open >= tp,
                                        OrderSide::Sell => bar.open <= tp,
                                    };

                                    if !is_gap {
                                        // Triggered In-Bar.
                                        match order.side {
                                            OrderSide::Buy => {
                                                if final_fill_price < tp {
                                                    final_fill_price = tp;
                                                }
                                                if final_fill_price > limit_price {
                                                    log::warn!(
                                                        "{}",
                                                        Self::deferred_triggered_stop_limit_warning(
                                                            order,
                                                            event,
                                                            tp,
                                                            limit_price,
                                                        )
                                                    );
                                                    return None;
                                                }
                                            }
                                            OrderSide::Sell => {
                                                if final_fill_price > tp {
                                                    final_fill_price = tp;
                                                }
                                                if final_fill_price < limit_price {
                                                    log::warn!(
                                                        "{}",
                                                        Self::deferred_triggered_stop_limit_warning(
                                                            order,
                                                            event,
                                                            tp,
                                                            limit_price,
                                                        )
                                                    );
                                                    return None;
                                                }
                                            }
                                        }
                                    }
                                }
                                execute_price = Some(final_fill_price);
                            }
                        }
                    }
                    _ => {}
                }

                // 4. 涨跌停拦截: 先把滑点后的成交价钳制回板内, 再判定是否被板拦住。
                //    被拦住时不拒单、不成交, 订单保留(下方按 TIF 撤销 IOC/FOK)。
                let raw_price = execute_price;
                let execute_price = execute_price.and_then(|price| {
                    let slipped = Self::apply_slippage(order, price, ctx);
                    if ctx.round_fill_price {
                        // 取整后校验委托限价与启用的 bar_hl 边界: 越过即本根不成交,
                        // 不把取整后的价格钳回去(否则等于取消取整)。
                        if Self::slipped_violates_limit(order, slipped) {
                            return None;
                        }
                        if ctx.clamp_slippage_to_bar
                            && bar.low <= bar.high
                            && (slipped < bar.low || slipped > bar.high)
                        {
                            return None;
                        }
                    }
                    let slipped = Self::clamp_to_bar_range(bar, slipped, ctx);
                    Self::apply_price_limit(order, bar, slipped, ctx)
                });

                // 5. Create Trade if executed
                if let Some(final_price) = execute_price {
                    // Check Volume Limit
                    // 乘法溢出(量极大或比例 > 1)按不限制处理, 不 panic。
                    // 量限是整根 bar 共用的: raw = 成交量 * 比例 - 这根 bar 上先撮合的
                    // 委托已用掉的量(不小于 0)。剩余量不超过 raw 时整笔一次成交
                    // (可能是零股); 否则按最小交易单位向下取整(#409), 股票不出零股、
                    // 期货不出小数手。取整后为 0 时本根不成交: 普通订单继续挂着,
                    // IOC/FOK 在下方按未成交撤销。FOK 成交不完就一股不成交; IOC 成交
                    // 能成交的部分, 剩余量随即撤销。
                    let remaining = order.quantity - order.filled_quantity;
                    let max_qty = if !ctx.ignore_volume && volume_limit_pct > Decimal::ZERO {
                        match bar
                            .volume
                            .checked_mul(volume_limit_pct)
                            .map(|cap| (cap - ctx.volume_used).max(Decimal::ZERO))
                        {
                            Some(raw) if remaining <= raw => remaining,
                            Some(raw) => {
                                if order.side == OrderSide::Buy {
                                    // 买单按数量规则取到不超过 raw 的最大合法量;
                                    // 不足最低买入量时本根不成交。
                                    let min_q = instrument.min_quantity();
                                    let step = instrument.quantity_step();
                                    let min_q = if min_q > Decimal::ZERO {
                                        min_q
                                    } else {
                                        Decimal::ZERO
                                    };
                                    let step = if step > Decimal::ZERO {
                                        step
                                    } else {
                                        Decimal::ONE
                                    };
                                    if raw < min_q {
                                        Decimal::ZERO
                                    } else {
                                        let steps = ((raw - min_q) / step).floor();
                                        (min_q + steps * step).min(raw)
                                    }
                                } else {
                                    let lot = instrument.lot_size();
                                    let lot = if lot > Decimal::ZERO {
                                        lot
                                    } else {
                                        Decimal::ONE
                                    };
                                    raw.checked_div(lot)
                                        .map(|lots| lots.floor() * lot)
                                        .unwrap_or(raw)
                                }
                            }
                            None => Decimal::MAX,
                        }
                    } else {
                        Decimal::MAX
                    };

                    let mut trade_qty = remaining.min(max_qty);
                    if order.time_in_force == TimeInForce::FOK && trade_qty < remaining {
                        // FOK: 成交不完就整笔不成交, 走下方的撤销分支
                        trade_qty = Decimal::ZERO;
                    }

                    if trade_qty > Decimal::ZERO {
                        order.status = OrderStatus::Filled;
                        order.updated_at = bar.timestamp;

                        // Check partial fill
                        if trade_qty < order.quantity - order.filled_quantity {
                            // IOC: 成交能成交的部分, 剩余量随这笔成交一起撤销
                            order.status = if order.time_in_force == TimeInForce::IOC {
                                OrderStatus::Cancelled
                            } else {
                                OrderStatus::PartiallyFilled
                            };
                        }

                        order.filled_quantity += trade_qty;

                        // Update Average Price
                        let current_filled = order.filled_quantity;
                        let prev_filled = current_filled - trade_qty;
                        let prev_avg = order.average_filled_price.unwrap_or(Decimal::ZERO);
                        let new_avg =
                            (prev_avg * prev_filled + final_price * trade_qty) / current_filled;
                        order.average_filled_price = Some(new_avg);

                        let trade = Trade {
                            id: Uuid::new_v4().to_string(),
                            order_id: order.id.clone(),
                            symbol: order.symbol.clone(),
                            side: order.side,
                            position_effect: order.position_effect,
                            quantity: trade_qty,
                            price: final_price,
                            commission: Decimal::ZERO,
                            timestamp: bar.timestamp,
                            bar_index,
                            owner_strategy_id: order.owner_strategy_id.clone(),
                            raw_price,
                        };
                        return Some(Event::ExecutionReport(order.clone(), Some(trade)));
                    }
                }

                // 走到这里说明本根没有成交: 未触发/未满足价格, 或截断量取整为 0。
                if order.time_in_force == TimeInForce::IOC
                    || order.time_in_force == TimeInForce::FOK
                {
                    // Cancel IOC/FOK if not filled
                    order.status = OrderStatus::Cancelled;
                    order.updated_at = bar.timestamp;
                    log::warn!("{}", Self::cancelled_unfilled_ioc_fok_warning(order, event));
                    return Some(Event::ExecutionReport(order.clone(), None));
                }
            }
            Event::Tick(tick) => {
                if order.symbol != tick.symbol {
                    return None;
                }

                if matches!(
                    order.order_type,
                    OrderType::StopTrail | OrderType::StopTrailLimit
                ) {
                    Self::update_trailing_trigger_with_tick(order, tick.price);
                }

                // 1. Check Trigger
                // 本 tick 刚由止损触发: 转成的限价单不算"之前挂着的", 见下面限价口径。
                let triggered_now = order.trigger_price.is_some();
                if let Some(trigger_price) = order.trigger_price {
                    let triggered = match order.side {
                        OrderSide::Buy => tick.price >= trigger_price,
                        OrderSide::Sell => tick.price <= trigger_price,
                    };
                    if !triggered {
                        return None;
                    }
                    order.trigger_price = None;
                    Self::promote_triggered_order_type(order);
                }

                // 2. Execute
                let mut execute_price = None;
                match order.order_type {
                    OrderType::Market => execute_price = Some(tick.price),
                    OrderType::Limit => {
                        if let Some(limit) = order.price {
                            match order.side {
                                OrderSide::Buy => {
                                    if tick.price <= limit {
                                        execute_price = Some(limit)
                                    }
                                }
                                OrderSide::Sell => {
                                    if tick.price >= limit {
                                        execute_price = Some(limit)
                                    }
                                }
                            }
                            if execute_price.is_some() {
                                // 真实 tick 按成交价成交。模拟 tick 上: 本 tick 刚下
                                // 的、或本 tick 刚由止损触发转成的可成交限价单按 tick
                                // 价; 之前就挂着的限价单被越过, 按限价。
                                let resting = ctx.simulated_ticks
                                    && !triggered_now
                                    && order.created_at < tick.timestamp;
                                if !resting {
                                    execute_price = Some(tick.price);
                                }
                            }
                        }
                    }
                    _ => {}
                }

                let execute_price = execute_price.and_then(|price| {
                    let slipped = Self::apply_slippage(order, price, ctx);
                    if ctx.round_fill_price && Self::slipped_violates_limit(order, slipped) {
                        None
                    } else {
                        Some((price, slipped))
                    }
                });

                if let Some((price, final_price)) = execute_price {
                    let trade_qty = order.quantity - order.filled_quantity;

                    if trade_qty > Decimal::ZERO {
                        order.status = OrderStatus::Filled;
                        order.updated_at = tick.timestamp;
                        // 按成交量加权(此前可能已有部分成交, 如集合竞价受量限制)
                        let prev_filled = order.filled_quantity;
                        let prev_avg = order.average_filled_price.unwrap_or(Decimal::ZERO);
                        order.filled_quantity += trade_qty;
                        order.average_filled_price = Some(
                            (prev_avg * prev_filled + final_price * trade_qty)
                                / order.filled_quantity,
                        );
                        let trade = Trade {
                            id: Uuid::new_v4().to_string(),
                            order_id: order.id.clone(),
                            symbol: order.symbol.clone(),
                            side: order.side,
                            position_effect: order.position_effect,
                            quantity: trade_qty,
                            price: final_price,
                            commission: Decimal::ZERO,
                            timestamp: tick.timestamp,
                            bar_index,
                            owner_strategy_id: order.owner_strategy_id.clone(),
                            raw_price: Some(price),
                        };
                        return Some(Event::ExecutionReport(order.clone(), Some(trade)));
                    }
                } else if order.time_in_force == TimeInForce::IOC
                    || order.time_in_force == TimeInForce::FOK
                {
                    order.status = OrderStatus::Cancelled;
                    order.updated_at = tick.timestamp;
                    log::warn!("{}", Self::cancelled_unfilled_ioc_fok_warning(order, event));
                    return Some(Event::ExecutionReport(order.clone(), None));
                }
            }
            Event::Timer(timer) => {
                let execution_timestamp = Self::effective_timer_execution_timestamp(timer);
                if !matches!(
                    (execution_policy.price_basis, execution_policy.bar_offset),
                    (PriceBasis::Close, 0)
                ) {
                    return None;
                }
                let reference_price = ctx.last_price?;

                if matches!(
                    order.order_type,
                    OrderType::StopTrail | OrderType::StopTrailLimit
                ) {
                    Self::update_trailing_trigger_with_tick(order, reference_price);
                }

                if let Some(trigger_price) = order.trigger_price {
                    let triggered = match order.side {
                        OrderSide::Buy => reference_price >= trigger_price,
                        OrderSide::Sell => reference_price <= trigger_price,
                    };
                    if !triggered {
                        return None;
                    }
                    order.trigger_price = None;
                    Self::promote_triggered_order_type(order);
                }

                let mut execute_price = None;
                match order.order_type {
                    OrderType::Market => execute_price = Some(reference_price),
                    OrderType::Limit => {
                        if let Some(limit) = order.price {
                            let can_execute = match order.side {
                                OrderSide::Buy => reference_price <= limit,
                                OrderSide::Sell => reference_price >= limit,
                            };
                            if can_execute {
                                execute_price = Some(reference_price);
                            }
                        }
                    }
                    _ => {}
                }

                let execute_price = execute_price.and_then(|price| {
                    let slipped = Self::apply_slippage(order, price, ctx);
                    if ctx.round_fill_price && Self::slipped_violates_limit(order, slipped) {
                        None
                    } else {
                        Some((price, slipped))
                    }
                });

                if let Some((price, final_price)) = execute_price {
                    let trade_qty = order.quantity - order.filled_quantity;
                    if trade_qty > Decimal::ZERO {
                        order.status = OrderStatus::Filled;
                        order.updated_at = execution_timestamp;
                        order.filled_quantity += trade_qty;
                        order.average_filled_price = Some(final_price);
                        let trade = Trade {
                            id: Uuid::new_v4().to_string(),
                            order_id: order.id.clone(),
                            symbol: order.symbol.clone(),
                            side: order.side,
                            position_effect: order.position_effect,
                            quantity: trade_qty,
                            price: final_price,
                            commission: Decimal::ZERO,
                            timestamp: execution_timestamp,
                            bar_index,
                            owner_strategy_id: order.owner_strategy_id.clone(),
                            raw_price: Some(price),
                        };
                        return Some(Event::ExecutionReport(order.clone(), Some(trade)));
                    }
                } else if order.time_in_force == TimeInForce::IOC
                    || order.time_in_force == TimeInForce::FOK
                {
                    order.status = OrderStatus::Cancelled;
                    order.updated_at = execution_timestamp;
                    log::warn!("{}", Self::cancelled_unfilled_ioc_fok_warning(order, event));
                    return Some(Event::ExecutionReport(order.clone(), None));
                }
            }
            _ => {}
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal::Decimal;
    use std::str::FromStr;

    #[derive(serde::Deserialize)]
    struct QuantityRuleVector {
        name: String,
        min_quantity: Option<String>,
        quantity_step: Option<String>,
        lot_size: String,
        side: String,
        position_effect: String,
        quantity: String,
        violation: bool,
    }

    #[derive(serde::Deserialize)]
    struct VectorFile {
        quantity_rule: Vec<QuantityRuleVector>,
    }

    /// 与 Python 预检 (order_rules.quantity_rule_violation) 共用同一批向量:
    /// tests/test_rule_check_parity.py 与这里的断言结论须一致。
    #[test]
    fn quantity_rule_matches_shared_python_vectors() {
        let raw = include_str!("../../tests/rule_check_vectors.json");
        let file: VectorFile = serde_json::from_str(raw).expect("parse rule vectors");
        assert!(!file.quantity_rule.is_empty());
        for v in &file.quantity_rule {
            let is_opening = v.side == "buy" || (v.side == "sell" && v.position_effect == "open");
            assert!(is_opening, "{}: vectors must be opening orders", v.name);
            let lot = Decimal::from_str(&v.lot_size).unwrap();
            let min_qty = v
                .min_quantity
                .as_deref()
                .map(|s| Decimal::from_str(s).unwrap())
                .unwrap_or(lot);
            let step = v
                .quantity_step
                .as_deref()
                .map(|s| Decimal::from_str(s).unwrap())
                .unwrap_or(lot);
            let qty = Decimal::from_str(&v.quantity).unwrap();
            let reason = CommonMatcher::quantity_rule_reject_reason(qty, min_qty, step, lot);
            assert_eq!(
                reason.is_some(),
                v.violation,
                "{}: qty={} min={:?} step={:?} lot={} -> {:?}",
                v.name,
                v.quantity,
                v.min_quantity,
                v.quantity_step,
                v.lot_size,
                reason
            );
        }
    }
}
