use super::*;

impl Default for SimulatedExecutionClient {
    fn default() -> Self {
        Self::new()
    }
}

impl ExecutionClient for SimulatedExecutionClient {
    fn set_slippage_model(&mut self, model: Box<dyn SlippageModel>) {
        self.slippage_model = model;
    }

    fn set_volume_limit(&mut self, limit: f64) {
        self.volume_limit_pct = Decimal::from_f64(limit).unwrap_or_else(|| {
            log::warn!(target: "akquant.execution.simulated",
                "{}",
                render_log_message(
                    format!("Invalid volume limit {limit}, defaulting to 0.0"),
                    AkqLogContext::new().phase("execution"),
                )
            );
            Decimal::ZERO
        });
    }

    fn register_matcher(&mut self, asset_type: AssetType, matcher: Box<dyn ExecutionMatcher>) {
        self.matchers.insert(asset_type, matcher);
        self.has_custom_matcher = true;
    }

    fn set_stock_slippage_price_bounds(&mut self, clamp_to_bar: bool) {
        self.stock_clamp_slippage_to_bar = clamp_to_bar;
    }

    fn set_stock_auction_options(&mut self, strict_zero_volume: bool) {
        self.strict_zero_volume_auction = strict_zero_volume;
    }

    fn set_round_fill_price(&mut self, round: bool) {
        self.round_fill_price = round;
    }

    fn set_round_fill_price_overrides(&mut self, overrides: HashMap<String, bool>) {
        self.round_fill_price_overrides = overrides;
    }

    fn set_volume_limit_overrides(&mut self, overrides: HashMap<String, f64>) {
        self.volume_limit_overrides = overrides
            .into_iter()
            .map(|(symbol, limit)| {
                let pct = Decimal::from_f64(limit).unwrap_or_else(|| {
                    log::warn!(target: "akquant.execution.simulated",
                        "{}",
                        render_log_message(
                            format!(
                                "Invalid volume limit {limit} for {symbol}, defaulting to 0.0"
                            ),
                            AkqLogContext::new().phase("execution"),
                        )
                    );
                    Decimal::ZERO
                });
                (symbol, pct)
            })
            .collect();
    }

    fn set_execution_trade_state_blocks(&mut self, blocks: HashMap<String, HashSet<i64>>) {
        self.execution_trade_state_blocks = blocks;
    }

    #[cfg(feature = "python")]
    fn set_execution_trade_state_check_callback(&mut self, callback: Option<Py<PyAny>>) {
        self.execution_trade_state_check_callback = callback;
    }

    fn set_stock_price_limit_options(
        &mut self,
        enabled: bool,
        mode: &str,
        limit_up_key: &str,
        limit_down_key: &str,
    ) {
        let mode = match mode.trim().to_ascii_lowercase().as_str() {
            "strict" => PriceLimitMode::Strict,
            "one_word" | "oneword" | "one-word" => PriceLimitMode::OneWord,
            other => {
                log::warn!(target: "akquant.execution.simulated", "未知的涨跌停撮合模式 '{other}', 按 strict 处理");
                PriceLimitMode::Strict
            }
        };
        let key_or_default = |key: &str, default: &str| {
            let trimmed = key.trim();
            if trimmed.is_empty() {
                default.to_string()
            } else {
                trimmed.to_string()
            }
        };
        self.stock_price_limit = StockPriceLimitConfig {
            enabled,
            mode,
            limit_up_key: key_or_default(limit_up_key, "limit_up"),
            limit_down_key: key_or_default(limit_down_key, "limit_down"),
        };
    }

    fn on_order(&mut self, order: Order) {
        // 模拟交易所接收订单
        let mut order = order;
        if order.status == OrderStatus::New {
            order.status = OrderStatus::Submitted;
        }
        let id = order.id.clone();
        let symbol = order.symbol.clone();
        self.orders.insert(id.clone(), order);
        self.order_queue.push(id.clone());
        self.symbol_orders.entry(symbol).or_default().push(id);
    }

    fn knows_order(&self, order_id: &str) -> bool {
        self.orders.contains_key(order_id)
    }

    fn mark_created_off_bar(&mut self, order_id: &str) {
        let Some(order) = self.orders.get(order_id) else {
            return;
        };
        // 同品种同刻的 bar 已在下单前处理: 它之后不会再出现, 无需跳过
        if self.last_interval_bar_ts.get(&order.symbol) == Some(&order.created_at) {
            return;
        }
        self.created_off_bar_ids.insert(order_id.to_string());
    }

    fn set_simulated_ticks(&mut self, enabled: bool) {
        self.simulated_ticks = enabled;
    }

    fn mark_created_on_sim_tick(&mut self, order_id: &str) {
        self.sim_tick_order_ids.insert(order_id.to_string());
    }

    fn on_cancel(&mut self, order_id: &str) {
        match self.orders.get_mut(order_id) {
            Some(order)
                if order.status == OrderStatus::Submitted
                    || order.status == OrderStatus::PartiallyFilled
                    || order.status == OrderStatus::New =>
            {
                order.status = OrderStatus::Cancelled;
            }
            Some(order) => {
                log::warn!(target: "akquant.execution.simulated", "{}", Self::ignored_non_cancellable_cancel_warning(order));
            }
            None => {
                log::warn!(target: "akquant.execution.simulated", "{}", Self::ignored_unknown_cancel_warning(order_id));
            }
        }
    }

    fn flush_run_summary(&mut self) {
        let total = std::mem::take(&mut self.deferred_same_cycle_total);
        if total > 1 {
            log::warn!(target: "akquant.execution.simulated", "{}", Self::deferred_same_cycle_summary(total));
        }
    }

    fn on_event(&mut self, event: &Event, ctx: &crate::context::EngineContext) -> Vec<Event> {
        self.prepare_slice_tracking(ctx.current_time);
        if let Event::Bar(bar) = event
            && bar.interval_start.is_some_and(|s| s < bar.timestamp)
        {
            self.last_interval_bar_ts
                .insert(bar.symbol.clone(), bar.timestamp);
        }
        // 集合竞价: 竞价时段只记价; 开盘竞价在首个连续竞价事件上、收盘竞价在结束它的
        // 事件上按竞价价统一撮合(与本事件的常规撮合同一次调用, 排在它之前)。
        // 模拟 tick 只在连续竞价时段生成, 不参与竞价: 结束开盘竞价的仍是随后的
        // K 线(与关闭开关时同一时刻), 否则 K 线通道的竞价单会在模拟 tick 的时刻成交。
        // 这一行为 S15 不变量而设: golden 场景 stock_minute_auction 在"开关打开、
        // on_tick 为空"下, 09:25 竞价价的统一撮合须落在 09:31 的 K 线上(而不是其前
        // 4 秒的模拟 tick 上)。
        let quote = match event {
            Event::Bar(b) => Some((b.symbol.as_str(), b.timestamp, b.close, b.volume, false)),
            Event::Tick(_) if self.simulated_ticks => None,
            Event::Tick(t) => Some((t.symbol.as_str(), t.timestamp, t.price, t.volume, true)),
            _ => None,
        };
        let uncross = quote.and_then(|(symbol, ts, price, volume, from_tick)| {
            self.auction_action(symbol, ts, price, volume, from_tick, ctx)
        });
        // 时段按订单品种在 match_with_events 里判断(非连续竞价时段排队), 统一撮合
        // 之后对本事件的常规撮合不会让竞价时段的订单重复成交;
        // Day 单只在日终结算过期, 不因闭市时段的行情作废。
        self.match_with_events(
            std::slice::from_ref(event),
            ctx,
            |_order, _event| true,
            true,
            uncross.as_slice(),
        )
    }

    fn finalize_closing_auctions(&mut self, ctx: &crate::context::EngineContext) -> Vec<Event> {
        // 当日收盘竞价有行情但没有结束它的事件(缺收盘时刻的 bar/tick):
        // 按最后一个收盘竞价事件的价格在收盘时刻(ctx.current_time)统一撮合。
        let mut pending: Vec<(String, AuctionQuote)> = self
            .auctions
            .iter_mut()
            .filter(|(_, s)| s.trading_day == ctx.trading_day && !s.closing_done)
            .filter_map(|(sym, s)| {
                s.closing.map(|q| {
                    s.closing_done = true;
                    (sym.clone(), q)
                })
            })
            .collect();
        // HashMap 迭代无序: 按品种排序, 撮合顺序可复现
        pending.sort_by(|a, b| a.0.cmp(&b.0));
        let close_ts = ctx.current_time;
        let uncrosses: Vec<Uncross> = pending
            .iter()
            .filter_map(|(sym, q)| self.build_uncross(sym, close_ts, close_ts, q))
            .collect();
        if uncrosses.is_empty() {
            return Vec::new();
        }
        // 所有品种的合成事件一次撮合, 共享资金推演
        self.match_with_events(&[], ctx, |_order, _event| false, false, &uncrosses)
    }

    fn finalize_timestamp(
        &mut self,
        events: &[Event],
        ctx: &crate::context::EngineContext,
    ) -> Vec<Event> {
        if events.is_empty() {
            self.clear_slice_tracking();
            return Vec::new();
        }
        self.prepare_slice_tracking(ctx.current_time);
        let mut ordered_events: Vec<Event> = events.to_vec();
        let reduce_symbols: HashSet<String> = self
            .orders
            .values()
            .filter(|order| {
                Self::is_order_active(order)
                    && order.created_at == ctx.current_time
                    && self.is_same_cycle_close_order(order, ctx)
                    && crate::model::is_reduce_first_order(order.side, order.position_effect)
            })
            .map(|order| order.symbol.clone())
            .collect();
        ordered_events.sort_by_key(|event| {
            let symbol = Self::event_symbol(event).unwrap_or_default().to_string();
            (
                if reduce_symbols.contains(&symbol) {
                    0_u8
                } else {
                    1_u8
                },
                symbol,
            )
        });
        let finalize_ids: HashSet<String> = self
            .orders
            .values()
            .filter(|order| self.should_finalize_order(order, ctx))
            .map(|order| order.id.clone())
            .collect();
        let reports = self.match_with_events(
            &ordered_events,
            ctx,
            |order, _event| finalize_ids.contains(&order.id),
            false,
            &[],
        );
        self.clear_slice_tracking();
        reports
    }
}
