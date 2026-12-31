use super::*;

impl TradeTracker {
    pub fn new() -> Self {
        Self {
            long_inventory: HashMap::new(),
            short_inventory: HashMap::new(),
            closed_trades: AppendLog::new(),
            closed_trades_stats: Vec::new(),
            total_pnl: Decimal::ZERO,
            total_commission: Decimal::ZERO,
            won_count: 0,
            lost_count: 0,
            won_pnl: Decimal::ZERO,
            lost_pnl: Decimal::ZERO,
            max_wins: 0,
            max_losses: 0,
            current_wins: 0,
            current_losses: 0,
            sum_closed_pnl: Decimal::ZERO,
            largest_win: Decimal::ZERO,
            largest_loss: Decimal::ZERO,
            inventory_revision: crate::revision::Revision::fresh(),
        }
    }

    /// 持仓批次的修订号, 见字段说明。
    pub fn inventory_revision(&self) -> crate::revision::Revision {
        self.inventory_revision
    }

    /// 该标的的 bar / tick 序列写入了一行: 更新它所有未平持仓的累计极值。
    ///
    /// 只吸收时间戳不早于开仓时刻的行(与改造前按开仓时刻截取历史一致)。
    pub fn observe_history_row(
        &mut self,
        symbol: &str,
        series: HistorySeries,
        timestamp: i64,
        high: f64,
        low: f64,
    ) {
        for (inventory, long) in [
            (self.long_inventory.get_mut(symbol), true),
            (self.short_inventory.get_mut(symbol), false),
        ] {
            let Some(queue) = inventory else {
                continue;
            };
            for entry in queue.iter_mut() {
                if timestamp < entry.timestamp {
                    continue;
                }
                let state = match series {
                    HistorySeries::Bar => entry.bar_excursion.as_mut(),
                    HistorySeries::Tick => entry.tick_excursion.as_mut(),
                };
                if let Some(state) = state {
                    state.observe(long, high, low);
                }
            }
        }
    }

    pub fn on_split(&mut self, symbol: &str, ratio: Decimal) {
        let safe_ratio = ratio.abs();
        if safe_ratio <= Decimal::ZERO {
            return;
        }
        self.inventory_revision.bump();
        let ratio_f64 = safe_ratio.to_f64().unwrap_or(0.0);
        for queue in [
            self.long_inventory.get_mut(symbol),
            self.short_inventory.get_mut(symbol),
        ]
        .into_iter()
        .flatten()
        {
            for entry in queue.iter_mut() {
                for state in [entry.bar_excursion.as_mut(), entry.tick_excursion.as_mut()]
                    .into_iter()
                    .flatten()
                {
                    state.rescale(ratio_f64);
                }
            }
        }

        if let Some(queue) = self.long_inventory.get_mut(symbol) {
            for entry in queue.iter_mut() {
                entry.quantity = entry
                    .quantity
                    .checked_mul(safe_ratio)
                    .unwrap_or(Decimal::MAX);
                entry.price = entry.price.checked_div(safe_ratio).unwrap_or(Decimal::ZERO);
            }
        }

        if let Some(queue) = self.short_inventory.get_mut(symbol) {
            for entry in queue.iter_mut() {
                entry.quantity = entry
                    .quantity
                    .checked_mul(safe_ratio)
                    .unwrap_or(Decimal::MAX);
                entry.price = entry.price.checked_div(safe_ratio).unwrap_or(Decimal::ZERO);
            }
        }
    }

    pub fn process_trade(
        &mut self,
        trade: &Trade,
        multiplier: Decimal,
        order_tag: Option<&str>,
        histories: Option<ExcursionHistories<'_>>,
        portfolio_value: Decimal,
    ) {
        let symbol = trade.symbol.clone();
        let side = trade.side;
        let qty = trade.quantity;
        let price = trade.price;
        let comm = trade.commission;
        let bar_idx = trade.bar_index;
        let timestamp = trade.timestamp;
        let tag = order_tag.unwrap_or("").to_string();

        self.inventory_revision.bump();
        self.total_commission += comm;

        let mut remaining_qty = qty;

        match side {
            OrderSide::Buy => {
                // Try to cover shorts
                if let Some(inventory) = self.short_inventory.get_mut(&symbol) {
                    while remaining_qty > Decimal::ZERO && !inventory.is_empty() {
                        let match_entry = inventory.front_mut().expect("循环条件已确认 inventory 非空");
                        let covered_qty = remaining_qty.min(match_entry.quantity);

                        // Short PnL = (Entry Price - Exit Price) * Qty
                        let pnl =
                            (match_entry.price - price) * covered_qty * match_entry.multiplier;
                        self.total_pnl += pnl;

                        let entry_val = match_entry.price * covered_qty * match_entry.multiplier;
                        let ret_pct = if !entry_val.is_zero() {
                            pnl / entry_val
                        } else {
                            Decimal::ZERO
                        };
                        let bars = if bar_idx >= match_entry.bar_idx {
                            Decimal::from((bar_idx - match_entry.bar_idx) as i64)
                        } else {
                            Decimal::ZERO
                        };

                        // Pro-rate commission for entry and exit
                        // Entry comm (partial)
                        let entry_comm_part = if match_entry.quantity > Decimal::ZERO {
                            match_entry.commission * (covered_qty / match_entry.quantity)
                        } else {
                            Decimal::ZERO
                        };
                        // Exit comm (partial of current trade)
                        let exit_comm_part = if qty > Decimal::ZERO {
                            comm * (covered_qty / qty)
                        } else {
                            Decimal::ZERO
                        };
                        let total_trade_comm = entry_comm_part + exit_comm_part;

                        let to_f64 = |d: Decimal| d.to_f64().unwrap_or_default();

                        // Calculate MAE/MFE and Max Drawdown
                        // MAE / MFE / 持仓内最大回撤: 用持仓期间边走边算的极值
                        let (mae, mfe, max_dd_pct) = closing_excursion(
                            match_entry,
                            histories.as_ref(),
                            false,
                            to_f64(price),
                        );

                        self.closed_trades.push(ClosedTrade {
                            symbol: symbol.clone(),
                            entry_time: match_entry.timestamp,
                            exit_time: timestamp,
                            entry_price: to_f64(match_entry.price),
                            exit_price: to_f64(price),
                            quantity: to_f64(covered_qty),
                            side: "Short".to_string(),
                            pnl: to_f64(pnl),
                            net_pnl: to_f64(pnl - total_trade_comm),
                            return_pct: to_f64(ret_pct) * 100.0,
                            commission: to_f64(total_trade_comm),
                            duration_bars: bars.to_usize().unwrap_or(0),
                            duration: ((timestamp as i128) - (match_entry.timestamp as i128))
                                as u64,
                            mae,
                            mfe,
                            entry_tag: match_entry.tag.clone(),
                            exit_tag: tag.clone(),
                            entry_portfolio_value: to_f64(match_entry.entry_portfolio_value),
                            max_drawdown_pct: max_dd_pct,
                        });

                        record_close!(self, pnl, ret_pct, bars);

                        remaining_qty -= covered_qty;
                        match_entry.quantity -= covered_qty;
                        // Reduce remaining commission in inventory proportionally
                        match_entry.commission -= entry_comm_part;

                        if match_entry.quantity <= Decimal::new(1, 6) {
                            inventory.pop_front();
                        }
                    }
                }

                if remaining_qty > Decimal::ZERO {
                    // Calculate remaining commission for this part
                    let remaining_comm = if qty > Decimal::ZERO {
                        comm * (remaining_qty / qty)
                    } else {
                        Decimal::ZERO
                    };
                    self.long_inventory
                        .entry(symbol.clone())
                        .or_default()
                        .push_back(TradeEntry {
                            quantity: remaining_qty,
                            price,
                            multiplier,
                            commission: remaining_comm,
                            bar_idx,
                            timestamp,
                            tag: tag.clone(),
                            entry_portfolio_value: portfolio_value,
                            bar_excursion: Some(opening_excursion(
                                histories.as_ref().and_then(|h| h.bar),
                                true,
                                price.to_f64().unwrap_or_default(),
                                timestamp,
                            )),
                            tick_excursion: Some(opening_excursion(
                                histories.as_ref().and_then(|h| h.tick),
                                true,
                                price.to_f64().unwrap_or_default(),
                                timestamp,
                            )),
                        });
                }
            }
            OrderSide::Sell => {
                // Try to close longs
                if let Some(inventory) = self.long_inventory.get_mut(&symbol) {
                    while remaining_qty > Decimal::ZERO && !inventory.is_empty() {
                        let match_entry = inventory.front_mut().expect("循环条件已确认 inventory 非空");
                        let covered_qty = remaining_qty.min(match_entry.quantity);

                        // Long PnL = (Exit Price - Entry Price) * Qty
                        let pnl =
                            (price - match_entry.price) * covered_qty * match_entry.multiplier;
                        self.total_pnl += pnl;

                        let entry_val = match_entry.price * covered_qty * match_entry.multiplier;
                        let ret_pct = if !entry_val.is_zero() {
                            pnl / entry_val
                        } else {
                            Decimal::ZERO
                        };
                        let bars = if bar_idx >= match_entry.bar_idx {
                            Decimal::from((bar_idx - match_entry.bar_idx) as i64)
                        } else {
                            Decimal::ZERO
                        };

                        // Pro-rate commission
                        let entry_comm_part = if match_entry.quantity > Decimal::ZERO {
                            match_entry.commission * (covered_qty / match_entry.quantity)
                        } else {
                            Decimal::ZERO
                        };
                        let exit_comm_part = if qty > Decimal::ZERO {
                            comm * (covered_qty / qty)
                        } else {
                            Decimal::ZERO
                        };
                        let total_trade_comm = entry_comm_part + exit_comm_part;

                        let to_f64 = |d: Decimal| d.to_f64().unwrap_or_default();

                        // Calculate MAE/MFE
                        // MAE / MFE / 持仓内最大回撤: 用持仓期间边走边算的极值
                        let (mae, mfe, max_dd_pct) =
                            closing_excursion(match_entry, histories.as_ref(), true, to_f64(price));

                        self.closed_trades.push(ClosedTrade {
                            symbol: symbol.clone(),
                            entry_time: match_entry.timestamp,
                            exit_time: timestamp,
                            entry_price: to_f64(match_entry.price),
                            exit_price: to_f64(price),
                            quantity: to_f64(covered_qty),
                            side: "Long".to_string(),
                            pnl: to_f64(pnl),
                            net_pnl: to_f64(pnl - total_trade_comm),
                            return_pct: to_f64(ret_pct) * 100.0,
                            commission: to_f64(total_trade_comm),
                            duration_bars: bars.to_usize().unwrap_or(0),
                            duration: ((timestamp as i128) - (match_entry.timestamp as i128))
                                as u64,
                            mae,
                            mfe,
                            entry_tag: match_entry.tag.clone(),
                            exit_tag: tag.clone(),
                            entry_portfolio_value: to_f64(match_entry.entry_portfolio_value),
                            max_drawdown_pct: max_dd_pct,
                        });

                        record_close!(self, pnl, ret_pct, bars);

                        remaining_qty -= covered_qty;
                        match_entry.quantity -= covered_qty;
                        match_entry.commission -= entry_comm_part;

                        if match_entry.quantity <= Decimal::new(1, 6) {
                            inventory.pop_front();
                        }
                    }
                }

                if remaining_qty > Decimal::ZERO {
                    let remaining_comm = if qty > Decimal::ZERO {
                        comm * (remaining_qty / qty)
                    } else {
                        Decimal::ZERO
                    };
                    self.short_inventory
                        .entry(symbol.clone())
                        .or_default()
                        .push_back(TradeEntry {
                            quantity: remaining_qty,
                            price,
                            multiplier,
                            commission: remaining_comm,
                            bar_idx,
                            timestamp,
                            tag: tag.clone(),
                            entry_portfolio_value: portfolio_value,
                            bar_excursion: Some(opening_excursion(
                                histories.as_ref().and_then(|h| h.bar),
                                false,
                                price.to_f64().unwrap_or_default(),
                                timestamp,
                            )),
                            tick_excursion: Some(opening_excursion(
                                histories.as_ref().and_then(|h| h.tick),
                                false,
                                price.to_f64().unwrap_or_default(),
                                timestamp,
                            )),
                        });
                }
            }
        }
    }
}
