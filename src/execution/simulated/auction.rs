use super::*;

impl SimulatedExecutionClient {
    /// 价格全为竞价价的合成 bar: 复用 match_order 的手续费、滑点、保证金、成交量限制。
    pub(super) fn auction_event(symbol: &str, ts: i64, quote: &AuctionQuote) -> Event {
        Event::Bar(crate::model::Bar {
            timestamp: ts,
            open: quote.price,
            high: quote.price,
            low: quote.price,
            close: quote.price,
            volume: quote.volume,
            symbol: symbol.to_string(),
            extra: BarExtra::default(),
            freq: None,
            interval_start: None,
        })
    }

    /// 在 `ts` 按 `quote` 对 `symbol` 在 `cutoff` 之前下的订单统一撮合; 没有这样的
    /// 在途订单时返回 None(不必构造合成事件、不跑撮合)。
    pub(super) fn build_uncross(
        &mut self,
        symbol: &str,
        ts: i64,
        cutoff: i64,
        quote: &AuctionQuote,
    ) -> Option<Uncross> {
        let has_candidates = self.orders.values().any(|order| {
            Self::is_order_active(order) && order.symbol == symbol && order.created_at < cutoff
        });
        if !has_candidates {
            return None;
        }
        if !quote.from_tick && quote.volume <= Decimal::ZERO {
            if self.strict_zero_volume_auction {
                // 严格模式: bar 来源的竞价期行情明确零量, 不统一撮合。在途订单
                // 保留, 由原 TIF 与收盘撤单规则处理, 不释放资金。
                if self.zero_volume_auction_warned.insert(symbol.to_string()) {
                    log::warn!(target: "akquant.execution.simulated",
                        "标的 {symbol} 竞价期行情成交量为 0，严格模式跳过统一撮合（同一标的不再提示）"
                    );
                }
                return None;
            }
            if self.zero_volume_auction_warned.insert(symbol.to_string()) {
                log::warn!(target: "akquant.execution.simulated",
                    "标的 {symbol} 竞价期行情成交量为 0，按竞价价统一撮合且不受成交量限制（同一标的不再提示）"
                );
            }
        }
        Some(Uncross {
            event: Self::auction_event(symbol, ts, quote),
            symbol: symbol.to_string(),
            cutoff,
            ignore_volume: quote.ignores_volume(),
        })
    }

    /// 记录本事件的竞价行情, 返回本事件要做的统一撮合。
    pub(super) fn auction_action(
        &mut self,
        symbol: &str,
        ts: i64,
        price: Decimal,
        volume: Decimal,
        from_tick: bool,
        ctx: &crate::context::EngineContext,
    ) -> Option<Uncross> {
        let session = ctx.sessions.session_for(symbol, ts);
        if !matches!(
            session,
            TradingSession::OpeningAuction
                | TradingSession::AuctionHold
                | TradingSession::ClosingAuction
                | TradingSession::Continuous
        ) {
            return None;
        }
        // 收盘竞价是否在本事件结束(15:00 bar / 15:00 tick): 终点戳事件取 ts - 1
        // 所在段, 本事件到达段终点即结束。
        let closing_ends_here = session == TradingSession::ClosingAuction
            && ctx
                .sessions
                .resolver
                .and_then(|r| {
                    let asset_type = ctx
                        .sessions
                        .instruments
                        .and_then(|m| m.get(symbol))
                        .map(|i| i.asset_type());
                    r.segment_span_at(symbol, asset_type, ts.saturating_sub(1))
                        .ok()
                })
                .is_some_and(|(_, end, _)| ts >= end);
        // 每个事件都会走到这里: 命中时不为键分配 String, 只在首次出现时插入。
        if !self.auctions.contains_key(symbol) {
            self.auctions
                .insert(symbol.to_string(), AuctionState::default());
        }
        let state = self.auctions.get_mut(symbol).expect("上面已插入");
        if state.trading_day != ctx.trading_day {
            *state = AuctionState {
                trading_day: ctx.trading_day,
                ..Default::default()
            };
        }
        // (报价, 只纳入此前下的单的截止时刻)
        let pending: Option<(AuctionQuote, i64)> = match session {
            TradingSession::OpeningAuction => {
                state.opening = Some(AuctionQuote::updated(
                    state.opening,
                    price,
                    volume,
                    ts,
                    from_tick,
                ));
                None
            }
            TradingSession::AuctionHold => {
                // 09:25～09:30 不形成新价: 只在尚无竞价价时设定(Ruling S3-T3-3)
                if state.opening.is_none() {
                    state.opening = Some(AuctionQuote::updated(None, price, volume, ts, from_tick));
                }
                None
            }
            TradingSession::ClosingAuction => {
                let quote = AuctionQuote::updated(state.closing, price, volume, ts, from_tick);
                state.closing = Some(quote);
                if closing_ends_here && !state.closing_done {
                    state.closing_done = true;
                    // 结束收盘竞价的事件上新下的单不参加(Ruling S3-5)
                    Some((quote, ts))
                } else {
                    None
                }
            }
            _ => {
                // 连续竞价: 首个连续竞价事件结束开盘竞价。只在观察到竞价期行情时统一
                // 撮合(Ruling S3-1); 没有竞价期行情时, 本事件上的常规撮合即来源 ②。
                // 竞价价已知后下的单进入连续竞价(Ruling S3-T3-3)。
                if state.opening_done {
                    None
                } else {
                    state.opening_done = true;
                    state.opening.map(|q| (q, q.ts))
                }
            }
        };
        pending.and_then(|(quote, cutoff)| self.build_uncross(symbol, ts, cutoff, &quote))
    }
}
