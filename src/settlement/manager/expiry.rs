use super::*;

impl SettlementManager {
    /// 执行到期结算(期权 + 期货/股票), 返回已执行的到期事件与延后结算的期权。
    ///
    /// `date` 是"正在进入的交易日": 到期日严格小于它的持仓才会结算。回测收尾时
    /// 传最后交易日的次日, 以结算恰好在最后一天到期的持仓。
    ///
    /// 每笔到期平仓都记为一笔合成平仓成交(`id = "expiry:<symbol>:<date>"`,
    /// tag `__expiry__`)写入 `trade_tracker`, 使其进入 `trades_df` / 交易统计;
    /// 期权行权费计入该成交的 commission。保证金账户的期货到期只入账平仓盈亏。
    #[allow(clippy::too_many_arguments)]
    pub fn settle_expiries(
        &self,
        date: NaiveDate,
        portfolio: &mut Portfolio,
        trade_tracker: &mut TradeTracker,
        instruments: &HashMap<String, Instrument>,
        last_prices: &HashMap<String, Decimal>,
        market_manager: &MarketManager,
        risk_config: &RiskConfig,
        timestamp: i64,
        bar_index: usize,
    ) -> ExpirySettlement {
        let (mut tasks, deferred) =
            self.option_handler
                .check_with_deferred(date, portfolio, instruments, last_prices);
        for symbol in self.note_deferred(&deferred) {
            log::warn!(
                target: "akquant::settlement",
                "期权 {symbol} 已到期, 但拿不到有效的标的结算价(未配置正的 settlement_price, \
                 也没有标的任何价格), 暂不结算、持仓保留, 之后每个交易日重试。请把标的行情一起放进回测数据。"
            );
        }
        tasks.extend(self.expiry_handler.check_settlement(
            date,
            portfolio,
            instruments,
            last_prices,
        ));
        for task in &mut tasks {
            // 行权结算费只向行权方收取: 实值(现金流 > 0)的多头。虚值放弃与被指派的空头都不收。
            if task.asset_type == crate::model::types::AssetType::Option
                && task.quantity > Decimal::ZERO
                && task.cash_flow > Decimal::ZERO
            {
                task.fee =
                    task.quantity * market_manager.option_exercise_fee_per_contract(&task.symbol);
            }
        }
        let mut expiry_events = Vec::new();
        for task in tasks {
            let quantity_before = portfolio
                .positions
                .get(&task.symbol)
                .copied()
                .unwrap_or(Decimal::ZERO);
            // Execute settlement task
            // 1. Adjust Cash
            let instr = instruments.get(&task.symbol);
            let multiplier = instr.map_or(Decimal::ONE, |i| i.multiplier());
            let close_qty = task.quantity.abs();
            // 多头到期 = 卖出平仓, 空头到期 = 买入平仓
            let side = if task.quantity > Decimal::ZERO {
                OrderSide::Sell
            } else {
                OrderSide::Buy
            };
            // 合成成交价: 期权取每单位内在价值(cash_flow 已是 qty×payoff×乘数), 其余取结算价
            let close_price = if task.asset_type == crate::model::types::AssetType::Option {
                if close_qty.is_zero() || multiplier.is_zero() {
                    Decimal::ZERO
                } else {
                    (task.cash_flow / (task.quantity * multiplier)).abs()
                }
            } else {
                task.settlement_price.unwrap_or(Decimal::ZERO)
            };
            // 实物交割(settlement_type=physical 的期权): 实值持仓按行权价转成标的持仓。
            // 期权腿不产生现金流入——行权内在价值体现在按行权价交付的标的持仓里, 只扣
            // 行权费; 标的合约未登记时退回现金结算并告警。
            let is_physical_option = task.asset_type == crate::model::types::AssetType::Option
                && task.settlement_type.as_deref() == Some("physical");
            let mut delivery: Option<PhysicalDelivery> = None;
            let mut physical_falls_back_to_cash = false;
            if is_physical_option && !task.cash_flow.is_zero() {
                let strike = instr
                    .and_then(|i| i.strike_price())
                    .unwrap_or(Decimal::ZERO);
                let underlying_symbol = instr.and_then(|i| i.underlying_symbol()).cloned();
                let underlying_instr = underlying_symbol
                    .as_deref()
                    .and_then(|us| instruments.get(us));
                match (underlying_symbol.clone(), underlying_instr) {
                    (Some(usym), Some(uinstr)) if uinstr.multiplier() > Decimal::ZERO => {
                        let call = matches!(
                            instr.and_then(|i| i.option_type()),
                            Some(crate::model::OptionType::Call)
                        );
                        // 认购多头/认沽空头转多, 认沽多头/认购空头转空
                        let long_sign = if task.quantity > Decimal::ZERO {
                            Decimal::ONE
                        } else {
                            -Decimal::ONE
                        };
                        let direction = if call { long_sign } else { -long_sign };
                        let qty = close_qty * multiplier / uinstr.multiplier() * direction;
                        delivery = Some(PhysicalDelivery {
                            symbol: usym,
                            quantity: qty,
                            price: strike,
                            multiplier: uinstr.multiplier(),
                        });
                    }
                    _ => {
                        physical_falls_back_to_cash = true;
                        log::warn!(
                            target: "akquant::settlement",
                            "期权 {} 配置为实物交割, 但标的合约 {} 未登记(或乘数无效), 退回现金结算",
                            task.symbol,
                            underlying_symbol.as_deref().unwrap_or("<未配置>")
                        );
                    }
                }
            }
            let cash_settles = !is_physical_option || physical_falls_back_to_cash;
            // 保证金账户期货只入账平仓盈亏; 必须在 process_trade 之前算(它读库存)
            let margin_futures =
                instr.is_some_and(|i| crate::account::is_futures_margin_account(i, risk_config));
            let cash_flow = if !cash_settles {
                // 实物交割: 期权腿不产生现金流入(只扣行权费)
                Decimal::ZERO
            } else if margin_futures {
                estimate_futures_realized_pnl(
                    trade_tracker,
                    &task.symbol,
                    side,
                    close_qty,
                    close_price,
                    multiplier,
                )
            } else {
                task.cash_flow
            };
            let net = cash_flow - task.fee;
            if !net.is_zero() {
                portfolio.cash += net;
            }

            // 2. Close Position
            // Remove from total positions
            {
                let positions = Arc::make_mut(&mut portfolio.positions);
                if let Some(qty) = positions.get_mut(&task.symbol) {
                    *qty -= task.quantity;
                    if qty.is_zero() {
                        positions.remove(&task.symbol);
                    }
                }
            }

            // Remove from available positions
            // 到期结算先于 on_day_close(T+1 释放) 执行: T+1 标的当天买入的部分此时仍锁定,
            // 可用仓可能小于到期数量。直接相减会留下负可用仓, 而持仓已删, on_day_close
            // 再也不会覆盖它 —— 所以持仓清零时一并删可用仓, 否则夹在 [0, 剩余持仓] 内。
            {
                let remaining = portfolio.positions.get(&task.symbol).copied();
                let avail_pos = Arc::make_mut(&mut portfolio.available_positions);
                if let Some(qty) = avail_pos.get_mut(&task.symbol) {
                    *qty -= task.quantity;
                    match remaining {
                        None => {
                            avail_pos.remove(&task.symbol);
                        }
                        Some(rem) => {
                            *qty = if rem > Decimal::ZERO {
                                (*qty).clamp(Decimal::ZERO, rem)
                            } else {
                                (*qty).clamp(rem, Decimal::ZERO)
                            };
                            if qty.is_zero() {
                                avail_pos.remove(&task.symbol);
                            }
                        }
                    }
                }
            }

            // 3. 记合成平仓成交, 使到期平仓进入 trades_df / 交易统计
            let trade_id = format!("expiry:{}:{}", task.symbol, date);
            let trade = Trade {
                id: trade_id.clone(),
                order_id: trade_id,
                symbol: task.symbol.clone(),
                side,
                position_effect: PositionEffect::Close,
                quantity: close_qty,
                price: close_price,
                commission: task.fee,
                timestamp,
                bar_index,
                owner_strategy_id: None,
                raw_price: None,
            };
            let portfolio_value = calculate_account_metrics(
                portfolio,
                last_prices,
                instruments,
                trade_tracker,
                risk_config,
            )
            .equity;
            trade_tracker.process_trade(
                &trade,
                multiplier,
                Some("__expiry__"),
                None,
                portfolio_value,
            );

            // 4. 实物交割: 按行权价在标的合约上记一笔开仓(不收手续费), 与正常成交同一口径
            let mut delivery_symbol = None;
            let mut delivery_quantity = None;
            let mut delivery_price = None;
            if let Some(plan) = delivery.as_ref()
                && let Some(uinstr) = instruments.get(&plan.symbol)
            {
                let qty_abs = plan.quantity.abs();
                let delivery_side = if plan.quantity > Decimal::ZERO {
                    OrderSide::Buy
                } else {
                    OrderSide::Sell
                };
                if crate::account::is_futures_margin_account(uinstr, risk_config) {
                    let realized = estimate_futures_realized_pnl(
                        trade_tracker,
                        &plan.symbol,
                        delivery_side,
                        qty_abs,
                        plan.price,
                        plan.multiplier,
                    );
                    if !realized.is_zero() {
                        portfolio.cash += realized;
                    }
                    let signed_qty = if delivery_side == OrderSide::Buy {
                        qty_abs
                    } else {
                        -qty_abs
                    };
                    portfolio.adjust_position(&plan.symbol, signed_qty);
                } else {
                    let cost = plan.price * qty_abs * plan.multiplier;
                    if delivery_side == OrderSide::Buy {
                        portfolio.cash -= cost;
                        portfolio.adjust_position(&plan.symbol, qty_abs);
                    } else {
                        portfolio.cash += cost;
                        portfolio.adjust_position(&plan.symbol, -qty_abs);
                    }
                }
                crate::market::core::update_available_position_by_rule(
                    Arc::make_mut(&mut portfolio.available_positions),
                    uinstr,
                    qty_abs,
                    delivery_side,
                );
                let delivery_trade_id = format!("exercise:{}:{}", task.symbol, date);
                let delivery_trade = Trade {
                    id: delivery_trade_id.clone(),
                    order_id: delivery_trade_id,
                    symbol: plan.symbol.clone(),
                    side: delivery_side,
                    position_effect: PositionEffect::Open,
                    quantity: qty_abs,
                    price: plan.price,
                    commission: Decimal::ZERO,
                    timestamp,
                    bar_index,
                    owner_strategy_id: None,
                    raw_price: None,
                };
                let portfolio_value = calculate_account_metrics(
                    portfolio,
                    last_prices,
                    instruments,
                    trade_tracker,
                    risk_config,
                )
                .equity;
                trade_tracker.process_trade(
                    &delivery_trade,
                    plan.multiplier,
                    Some("__exercise__"),
                    None,
                    portfolio_value,
                );
                delivery_symbol = Some(plan.symbol.clone());
                delivery_quantity = Some(plan.quantity);
                delivery_price = Some(plan.price);
            }

            expiry_events.push(ExecutedExpiryEvent {
                symbol: task.symbol.clone(),
                asset_type: task.asset_type,
                trading_date: date,
                expiry_date: task.expiry_date,
                quantity_before,
                quantity_closed: task.quantity,
                cash_flow,
                fee: task.fee,
                settlement_type: task.settlement_type.clone(),
                settlement_price: task.settlement_price,
                delivery_symbol,
                delivery_quantity,
                delivery_price,
                reason: task.reason.clone(),
                description: task.description.clone(),
            });
        }
        ExpirySettlement {
            events: expiry_events,
            deferred,
        }
    }
}
