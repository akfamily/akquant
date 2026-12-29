use super::*;

impl SimulatedExecutionClient {
    pub(super) fn match_with_events<F>(
        &mut self,
        events: &[Event],
        ctx: &crate::context::EngineContext,
        mut order_filter: F,
        defer_cross_symbol_increase: bool,
        uncrosses: &[Uncross],
    ) -> Vec<Event>
    where
        F: FnMut(&Order, &Event) -> bool,
    {
        // 没有在途订单: 下面的资金推演(复制可用持仓表、算一遍账户指标)只为撮合服务,
        // 直接返回。绝大多数行情事件都走这里。
        if self.order_queue.is_empty() {
            return Vec::new();
        }
        let mut reports = Vec::new();
        let mut projected_portfolio = ctx.portfolio.clone();
        // Fill-time mirror of `portfolio.available_positions`, advanced by each
        // fill in this slice so cumulative sells cannot oversell a position
        // whose submission-time check was deferred (issue #391).
        //
        // 这份镜像和下面的可用保证金只在有订单撮合出成交时才用得上, 而多数事件上
        // 在途订单都不成交(别的品种的行情、未到价的限价单), 所以推迟到第一笔成交
        // 出现时再建(见 `funds_projection_ready`)。在那之前 `projected_portfolio`
        // 没被改过, 建出来的值与进函数时就建完全相同。
        let mut projected_available_positions: HashMap<String, Decimal> = HashMap::new();
        // 本次撮合里各品种、各方向已由减仓单(bracket 出场子单、平仓单、reduce_only)
        // 平掉的数量; 只用于给同一次撮合里排在后面的平仓单封顶。
        let mut closed_in_match: HashMap<(String, crate::model::OrderSide), Decimal> =
            HashMap::new();
        let mut current_free_margin = Decimal::ZERO;
        let mut funds_projection_ready = false;

        // 集合竞价统一撮合的合成事件排在真实事件之前, 与之共享同一份资金推演
        // (projected_portfolio / current_free_margin), 不会超额成交。
        let passes = uncrosses
            .iter()
            .map(|u| (&u.event, Some(u)))
            .chain(events.iter().map(|e| (e, None)));
        for (event, uncross) in passes {
            // Bar/Tick 事件只撮合同品种订单(集合竞价统一撮合也只选本品种), 按事件
            // 品种取候选即可; 定时器等无品种事件、或注册过自定义撮合器时仍遍历
            // 全量队列。排序口径不变(先卖后买, 同方向按提交顺序)。
            let queue = match uncross {
                Some(u) => self.sorted_symbol_queue(&u.symbol),
                None => match Self::event_symbol(event) {
                    Some(symbol) if !self.has_custom_matcher => self.sorted_symbol_queue(symbol),
                    _ => self.sorted_queue(),
                },
            };
            for order_id in &queue {
                let mut synced_report: Option<Event> = None;
                // 先按引用做只读筛选, 过了筛选再克隆快照: 多数订单在这里就被跳过
                // (别的品种的竞价撮合、未到可成交时点), 不必为它们复制整个订单。
                let Some(order_ref) = self.orders.get(order_id) else {
                    continue;
                };
                let selected = match uncross {
                    Some(u) => order_ref.symbol == u.symbol && order_ref.created_at < u.cutoff,
                    None => order_filter(order_ref, event),
                };
                if !Self::is_order_active(order_ref) || !selected {
                    continue;
                }

                if uncross.is_none() && self.skips_same_time_interval_bar(order_ref, event) {
                    continue;
                }
                // 统一撮合的合成事件也要查通道: 它属于 K 线通道, 不撮合 tick 通道的单。
                if self.in_other_lane(order_ref, event) {
                    continue;
                }
                let order_snapshot = order_ref.clone();

                // A next-open (bar_offset>=1) order must not fill on any event at or
                // before its submission timestamp — including a same-timestamp bar of a
                // different symbol processed after the order was queued (e.g. a strategy
                // that submits a cross-symbol order inside another symbol's bar callback).
                // Without this, such an order fills on its own creation-timestamp bar
                // instead of the next one, skewing cross-symbol switch timing (#307).
                let order_policy = Self::effective_policy(&order_snapshot, ctx);
                if order_policy.bar_offset >= 1
                    && Self::event_timestamp(event)
                        .map(|ts| ts <= order_snapshot.created_at)
                        .unwrap_or(false)
                {
                    continue;
                }

                // 非连续竞价时段(竞价、午休、闭市、盘后): 订单排队, 等下一可成交时段
                // (竞价时段的统一撮合见集合竞价撮合)。只对本品种的行情与定时器判断;
                // 其他品种的行情撮合器本就不会让它成交, 不必查时段。
                // 统一撮合的合成事件上该品种视为连续竞价。
                let own_event = uncross.is_none()
                    && Self::event_symbol(event)
                        .is_none_or(|symbol| symbol == order_snapshot.symbol);
                if own_event {
                    let event_ts = Self::event_timestamp(event).unwrap_or(ctx.current_time);
                    if ctx.sessions.session_for(&order_snapshot.symbol, event_ts)
                        != TradingSession::Continuous
                    {
                        continue;
                    }
                }

                let defer_current = uncross.is_none()
                    && defer_cross_symbol_increase
                    && self.should_defer_order_on_current_event(&order_snapshot, event, ctx);
                let mark_attempted = order_snapshot.created_at == ctx.current_time
                    && self.is_same_cycle_close_order(&order_snapshot, ctx)
                    && Self::event_symbol(event)
                        .map(|symbol| order_snapshot.symbol == symbol)
                        .unwrap_or(false);

                if defer_current {
                    let event_time = Self::event_timestamp(event).unwrap_or(ctx.current_time);
                    let first_defer = self
                        .deferred_same_cycle_order_ids
                        .insert(order_snapshot.id.clone());
                    self.attempted_same_cycle_order_ids
                        .insert(order_snapshot.id.clone());
                    if first_defer {
                        self.deferred_same_cycle_total += 1;
                        let message =
                            Self::deferred_same_cycle_order_warning(&order_snapshot, event_time);
                        if self.deferred_same_cycle_total == 1 {
                            log::warn!(target: "akquant.execution.simulated", "{message}");
                        } else {
                            log::debug!(target: "akquant.execution.simulated", "{message}");
                        }
                    }
                    continue;
                }

                if mark_attempted {
                    self.attempted_same_cycle_order_ids
                        .insert(order_snapshot.id.clone());
                }

                if let Some(order) = self.orders.get_mut(order_id) {
                    if let Some(instrument) = ctx.instruments.get(&order.symbol)
                        && let Some(matcher) = self.matchers.get(&instrument.asset_type())
                    {
                        let match_ctx = MatchContext {
                            event,
                            instrument,
                            execution_policy_core: Self::effective_policy(order, ctx),
                            slippage: self.slippage_model.as_ref(),
                            volume_limit_pct: self.volume_limit_pct,
                            volume_used: match event {
                                Event::Bar(bar) => self
                                    .bar_volume_used
                                    .get(&bar.symbol)
                                    .filter(|(timestamp, _)| *timestamp == bar.timestamp)
                                    .map_or(Decimal::ZERO, |(_, used)| *used),
                                _ => Decimal::ZERO,
                            },
                            ignore_volume: uncross.is_some_and(|u| u.ignore_volume),
                            bar_index: ctx.bar_index,
                            last_price: ctx.last_prices.get(&order.symbol).copied(),
                            simulated_ticks: self.simulated_ticks
                                && matches!(event, Event::Tick(_)),
                            // 涨跌停拦截须品种级 validation.price_limit 为真, 且行情
                            // bar 带涨跌停列(limit_up / limit_down); 股票、基金与期货
                            // 一致生效, 期权等不拦(期权撮合本就不做 tick 校验)。
                            price_limit: match event {
                                Event::Bar(bar)
                                    if instrument.validation().price_limit
                                        && matches!(
                                            instrument.asset_type(),
                                            AssetType::Stock | AssetType::Fund | AssetType::Futures
                                        ) =>
                                {
                                    Self::price_limit_spec(&self.stock_price_limit, bar)
                                }
                                _ => None,
                            },
                            clamp_slippage_to_bar: self.stock_clamp_slippage_to_bar
                                && matches!(
                                    instrument.asset_type(),
                                    AssetType::Stock | AssetType::Fund | AssetType::Futures
                                ),
                        };
                        let report_opt = matcher.match_order(order, &match_ctx);
                        if let Some(mut report) = report_opt {
                            let mut replacement_report: Option<Event> = None;
                            let mut hold_until_sellable = false;
                            if let Event::ExecutionReport(
                                ref mut report_order,
                                Some(ref mut trade),
                            ) = report
                            {
                                if !funds_projection_ready {
                                    projected_available_positions =
                                        ctx.portfolio.available_positions.as_ref().clone();
                                    current_free_margin = calculate_free_margin(
                                        &projected_portfolio,
                                        ctx.last_prices,
                                        ctx.instruments,
                                        ctx.trade_tracker,
                                        ctx.risk_config,
                                    );
                                    funds_projection_ready = true;
                                }

                                // bracket 出场子单只减仓(股票、期货同一口径): 成交量不超过
                                // 本次撮合推演到此刻的总持仓里它能平的那部分, 余量随订单
                                // 了结; 已无持仓可平(为 0 或已反向)时撤销、不成交。看的是
                                // 总持仓而非当日可卖数量: T+1 当日可卖为 0 的仍由下面的
                                // 可用持仓校验拒掉。
                                //
                                // 普通的平仓单(开平标志为平仓, 或 reduce_only): 同一次撮合里
                                // 排在前面的减仓单(如止损)已经平掉一部分时, 它只能平撮合
                                // 开始时的持仓里还没被平掉的那部分, 无仓可平则拒掉——否则
                                // 同一份持仓被平两次, 开出反向仓位。只在本次撮合里前面确有
                                // 减仓成交时才封顶: 开仓方向的成交(如反手的开仓腿先成交)
                                // 不扣减可平量, 其余情形与以前相同。股票类按可用持仓校验的
                                // 品种不走这里, 仍由下面的校验整单拒绝。
                                let stock_available_checked = matches!(
                                    instrument.asset_type(),
                                    AssetType::Stock | AssetType::Fund
                                ) && ctx.risk_config.active
                                    && !(ctx.risk_config.is_margin_account()
                                        && ctx.risk_config.enable_short_sell);
                                let is_bracket_exit = order_snapshot.is_bracket_exit();
                                let closed_before = closed_in_match
                                    .get(&(trade.symbol.clone(), trade.side))
                                    .copied();
                                let capped_plain_close = !is_bracket_exit
                                    && !stock_available_checked
                                    && closed_before.is_some()
                                    && crate::model::is_position_reducing_order(&order_snapshot);
                                if is_bracket_exit || capped_plain_close {
                                    let closable = if is_bracket_exit {
                                        order_snapshot.closable_quantity(
                                            projected_portfolio
                                                .positions
                                                .get(&trade.symbol)
                                                .copied()
                                                .unwrap_or(Decimal::ZERO),
                                        )
                                    } else {
                                        order_snapshot.closable_quantity(
                                            ctx.portfolio
                                                .positions
                                                .get(&trade.symbol)
                                                .copied()
                                                .unwrap_or(Decimal::ZERO),
                                        ) - closed_before.unwrap_or(Decimal::ZERO)
                                    };
                                    if closable <= Decimal::ZERO {
                                        let closed = if is_bracket_exit {
                                            Self::bracket_exit_cancellation(
                                                &order_snapshot,
                                                ctx.current_time,
                                            )
                                        } else {
                                            Self::execution_time_rejection(
                                                &order_snapshot,
                                                format!(
                                                    "Risk: No position left to close for {} at execution",
                                                    trade.symbol
                                                ),
                                                ctx.current_time,
                                            )
                                        };
                                        replacement_report =
                                            Some(Event::ExecutionReport(closed, None));
                                    } else if trade.quantity > closable {
                                        // 与成交时按资金缩量同样按快照重算回报, 订单数量
                                        // 收为实际成交总量
                                        trade.quantity = closable;
                                        let prev_filled = order_snapshot.filled_quantity;
                                        let filled = prev_filled + closable;
                                        let prev_avg = order_snapshot
                                            .average_filled_price
                                            .unwrap_or(Decimal::ZERO);
                                        report_order.quantity = filled;
                                        report_order.filled_quantity = filled;
                                        report_order.average_filled_price = Some(
                                            (prev_avg * prev_filled + trade.price * closable)
                                                / filled,
                                        );
                                        report_order.status = crate::model::OrderStatus::Filled;
                                    }
                                }

                                let mut prices_for_margin = ctx.last_prices.clone();
                                prices_for_margin.insert(trade.symbol.clone(), trade.price);

                                let commission = ctx.market_model.calculate_commission_on(
                                    instrument,
                                    trade.side,
                                    trade.price,
                                    trade.quantity,
                                    projected_portfolio
                                        .positions
                                        .get(&trade.symbol)
                                        .copied()
                                        .unwrap_or(Decimal::ZERO),
                                    ctx.trade_date(trade.timestamp),
                                );

                                let base_used_margin = projected_portfolio
                                    .calculate_used_margin_with_risk_config(
                                        &prices_for_margin,
                                        ctx.instruments,
                                        ctx.risk_config,
                                    );
                                let mut margin_projection = projected_portfolio.clone();
                                let current_pos = margin_projection
                                    .positions
                                    .get(&trade.symbol)
                                    .copied()
                                    .unwrap_or(Decimal::ZERO);
                                let next_pos = crate::model::project_position_after(
                                    trade.side,
                                    trade.position_effect,
                                    current_pos,
                                    trade.quantity,
                                );
                                margin_projection
                                    .adjust_position(&trade.symbol, next_pos - current_pos);
                                let next_used_margin = margin_projection
                                    .calculate_used_margin_with_risk_config(
                                        &prices_for_margin,
                                        ctx.instruments,
                                        ctx.risk_config,
                                    );
                                // Signed: negative when this fill releases margin.
                                // Clamping it here instead of the sum would drop
                                // the released funds and leave a reduce-only sell
                                // demanding its commission in cash up front —
                                // rejecting sells in a fully-invested account
                                // (#400). Mirrors risk::common::check_affordability.
                                let margin_required = next_used_margin - base_used_margin;
                                let total_required =
                                    (margin_required + commission).max(Decimal::ZERO);

                                // Execution-time affordability intentionally does
                                // NOT reuse risk::common::check_affordability: it
                                // gates on `current_free_margin` derived from
                                // calculate_account_metrics (equity incl. futures
                                // unrealized PnL, futures-accurate) at the real
                                // fill price with no safety haircut. The submission
                                // gate uses portfolio free margin at the last/limit
                                // price with a safety buffer — a deliberate
                                // forecast-vs-actual split, not duplicated logic.
                                //
                                // When check_cash is disabled the account owner has
                                // opted into overdrafting (negative cash/margin) so
                                // the backtest can run to completion — the submission
                                // gate already skips its check (risk::common /
                                // risk::futures), so this execution gate must skip
                                // too. Both auto-resize and rejection are bypassed:
                                // there is no affordability budget to size against,
                                // so the order fills in full (#280).
                                //
                                // `total_required > 0` is load-bearing, not
                                // decoration: free margin can legitimately be
                                // negative (an underwater margin account), and
                                // without this guard EVERY zero-cost order —
                                // including the reduce-only sells that are the
                                // account's only way out — is rejected with the
                                // nonsensical `Required: 0, Available: -20007`
                                // and the account stays frozen forever (#400).
                                if replacement_report.is_none()
                                    && ctx.risk_config.check_cash
                                    && total_required > Decimal::ZERO
                                    && total_required > current_free_margin
                                {
                                    if report_order.allow_quantity_auto_resize {
                                        let lot_size = instrument.lot_size();
                                        let safety_factor =
                                            Decimal::from_f64(0.9999).unwrap_or(Decimal::ONE);
                                        let mut new_qty = if total_required > Decimal::ZERO
                                            && current_free_margin > Decimal::ZERO
                                        {
                                            (trade.quantity * current_free_margin * safety_factor
                                                / total_required)
                                                .floor()
                                        } else {
                                            Decimal::ZERO
                                        };
                                        if lot_size > Decimal::ZERO {
                                            new_qty = new_qty - (new_qty % lot_size);
                                        }
                                        if new_qty >= trade.quantity && lot_size > Decimal::ZERO {
                                            new_qty -= lot_size;
                                        }

                                        while new_qty > Decimal::ZERO {
                                            let new_comm =
                                                ctx.market_model.calculate_commission_on(
                                                    instrument,
                                                    trade.side,
                                                    trade.price,
                                                    new_qty,
                                                    projected_portfolio
                                                        .positions
                                                        .get(&trade.symbol)
                                                        .copied()
                                                        .unwrap_or(Decimal::ZERO),
                                                    ctx.trade_date(trade.timestamp),
                                                );
                                            let mut resized_projection =
                                                projected_portfolio.clone();
                                            let current_pos = resized_projection
                                                .positions
                                                .get(&trade.symbol)
                                                .copied()
                                                .unwrap_or(Decimal::ZERO);
                                            let next_pos = crate::model::project_position_after(
                                                trade.side,
                                                trade.position_effect,
                                                current_pos,
                                                new_qty,
                                            );
                                            resized_projection.adjust_position(
                                                &trade.symbol,
                                                next_pos - current_pos,
                                            );
                                            let resized_used_margin = resized_projection
                                                .calculate_used_margin_with_risk_config(
                                                    &prices_for_margin,
                                                    ctx.instruments,
                                                    ctx.risk_config,
                                                );
                                            let resized_required = (resized_used_margin
                                                - base_used_margin)
                                                .max(Decimal::ZERO);
                                            if resized_required + new_comm <= current_free_margin {
                                                break;
                                            }
                                            if new_qty >= lot_size && lot_size > Decimal::ZERO {
                                                new_qty -= lot_size;
                                            } else {
                                                new_qty = Decimal::ZERO;
                                            }
                                        }

                                        trade.quantity = new_qty;
                                        if new_qty > Decimal::ZERO {
                                            // 撮合器按缩量前的成交量累加过 report_order,
                                            // 按快照重算; 订单数量随之收为实际成交总量,
                                            // 与下单时缩量改写数量的口径一致。
                                            let prev_filled = order_snapshot.filled_quantity;
                                            let filled = prev_filled + new_qty;
                                            let prev_avg = order_snapshot
                                                .average_filled_price
                                                .unwrap_or(Decimal::ZERO);
                                            report_order.quantity = filled;
                                            report_order.filled_quantity = filled;
                                            report_order.average_filled_price = Some(
                                                (prev_avg * prev_filled + trade.price * new_qty)
                                                    / filled,
                                            );
                                            report_order.status = crate::model::OrderStatus::Filled;
                                        }
                                    }
                                    // 缩到 0 与不允许缩量同样按拒单处理: 若只丢弃回报,
                                    // 执行端的订单已被撮合器原地记成成交而被清理,
                                    // 订单管理器却永远收不到终态。
                                    if !report_order.allow_quantity_auto_resize
                                        || trade.quantity <= Decimal::ZERO
                                    {
                                        let rejected_order = Self::execution_time_rejection(
                                            &order_snapshot,
                                            format!(
                                                "Risk: Insufficient margin at execution. Required: {total_required}, Available: {current_free_margin}"
                                            ),
                                            ctx.current_time,
                                        );
                                        log::warn!(target: "akquant.execution.simulated",
                                            "{}",
                                            Self::insufficient_margin_warning(
                                                &rejected_order,
                                                ctx.current_time,
                                                total_required,
                                                current_free_margin,
                                            )
                                        );
                                        replacement_report =
                                            Some(Event::ExecutionReport(rejected_order, None));
                                    }
                                }
                            }

                            // Fill-time counterpart of StockAvailablePositionRule,
                            // which the channel stage defers for delayed orders
                            // (issue #391). Availability is read from the
                            // slice-local projection, so settlement has already
                            // unlocked T+1 positions here.
                            if replacement_report.is_none()
                                && let Event::ExecutionReport(_, Some(trade)) = &report
                                && trade.quantity > Decimal::ZERO
                                && trade.side == crate::model::OrderSide::Sell
                                && matches!(
                                    instrument.asset_type(),
                                    AssetType::Stock | AssetType::Fund
                                )
                                && ctx.risk_config.active
                                && !(ctx.risk_config.is_margin_account()
                                    && ctx.risk_config.enable_short_sell)
                            {
                                let available = projected_available_positions
                                    .get(&trade.symbol)
                                    .copied()
                                    .unwrap_or(Decimal::ZERO);
                                if available < trade.quantity && order_snapshot.is_bracket_exit() {
                                    // bracket 止损止盈保护的是当日买入、当日还不能卖的持仓
                                    // (T+1): 不拒单, 订单恢复到撮合前的状态继续挂着, 之后
                                    // 每次撮合按价格重新判断, 可卖时成交。拒掉的话当日
                                    // 触及止损后持仓就只剩止盈一侧。
                                    hold_until_sellable = true;
                                } else if available < trade.quantity {
                                    let t1_hint = if instrument.sellable_after_days() >= 1 {
                                        " (T+1: shares bought today become sellable on the next trading day)"
                                    } else {
                                        ""
                                    };
                                    let rejected_order = Self::execution_time_rejection(
                                        &order_snapshot,
                                        format!(
                                            "Risk: Insufficient available position for {} at execution. Available: {}, Required: {}{}",
                                            trade.symbol, available, trade.quantity, t1_hint
                                        ),
                                        ctx.current_time,
                                    );
                                    log::warn!(target: "akquant.execution.simulated",
                                        "{}",
                                        render_log_message(
                                            format!(
                                                "Rejected order: {}",
                                                rejected_order.reject_reason
                                            ),
                                            Self::order_log_context(
                                                &rejected_order,
                                                ctx.current_time,
                                            ),
                                        )
                                    );
                                    replacement_report =
                                        Some(Event::ExecutionReport(rejected_order, None));
                                }
                            }

                            if hold_until_sellable {
                                *order = order_snapshot.clone();
                                continue;
                            }

                            if let Some(new_report) = replacement_report {
                                report = new_report;
                            }

                            if let Event::ExecutionReport(_, Some(ref trade)) = report
                                && trade.quantity > Decimal::ZERO
                            {
                                debug_assert!(
                                    funds_projection_ready,
                                    "带成交的回报必先经过上面的资金检查分支"
                                );
                                if order_snapshot.is_bracket_exit()
                                    || crate::model::is_position_reducing_order(&order_snapshot)
                                {
                                    *closed_in_match
                                        .entry((trade.symbol.clone(), trade.side))
                                        .or_insert(Decimal::ZERO) += trade.quantity;
                                }
                                // 记入这根 bar 的已成交量(成交时缩量后的实际成交量)
                                if let Event::Bar(bar) = event {
                                    let used = self
                                        .bar_volume_used
                                        .entry(bar.symbol.clone())
                                        .or_insert((bar.timestamp, Decimal::ZERO));
                                    if used.0 != bar.timestamp {
                                        *used = (bar.timestamp, Decimal::ZERO);
                                    }
                                    used.1 += trade.quantity;
                                }
                                if matches!(
                                    instrument.asset_type(),
                                    AssetType::Stock | AssetType::Fund
                                ) {
                                    ctx.market_model.update_available_position(
                                        &mut projected_available_positions,
                                        instrument,
                                        trade.quantity,
                                        trade.side,
                                    );
                                }
                                let mut prices_for_margin = ctx.last_prices.clone();
                                prices_for_margin.insert(trade.symbol.clone(), trade.price);
                                let commission = ctx.market_model.calculate_commission_on(
                                    instrument,
                                    trade.side,
                                    trade.price,
                                    trade.quantity,
                                    projected_portfolio
                                        .positions
                                        .get(&trade.symbol)
                                        .copied()
                                        .unwrap_or(Decimal::ZERO),
                                    ctx.trade_date(trade.timestamp),
                                );
                                projected_portfolio.adjust_cash(-commission);
                                if is_futures_margin_account(instrument, ctx.risk_config) {
                                    let realized = estimate_futures_realized_pnl(
                                        ctx.trade_tracker,
                                        &trade.symbol,
                                        trade.side,
                                        trade.quantity,
                                        trade.price,
                                        instrument.multiplier(),
                                    );
                                    projected_portfolio.adjust_cash(realized);
                                } else {
                                    let cost =
                                        trade.price * trade.quantity * instrument.multiplier();
                                    if trade.side == crate::model::OrderSide::Buy {
                                        projected_portfolio.adjust_cash(-cost);
                                    } else {
                                        projected_portfolio.adjust_cash(cost);
                                    }
                                }
                                let current_pos = projected_portfolio
                                    .positions
                                    .get(&trade.symbol)
                                    .copied()
                                    .unwrap_or(Decimal::ZERO);
                                let next_pos = crate::model::project_position_after(
                                    trade.side,
                                    trade.position_effect,
                                    current_pos,
                                    trade.quantity,
                                );
                                projected_portfolio
                                    .adjust_position(&trade.symbol, next_pos - current_pos);
                                current_free_margin = calculate_free_margin(
                                    &projected_portfolio,
                                    &prices_for_margin,
                                    ctx.instruments,
                                    ctx.trade_tracker,
                                    ctx.risk_config,
                                );
                            }

                            let keep_report = !matches!(
                                &report,
                                Event::ExecutionReport(_, Some(trade))
                                    if trade.quantity <= Decimal::ZERO
                            );
                            if keep_report {
                                synced_report = Some(report);
                            }
                        }
                    }
                }
                if let Some(report) = synced_report {
                    self.sync_order_from_report(&report);
                    reports.push(report);
                }
            }
        }

        self.cleanup_finished_orders();
        reports
    }
}
