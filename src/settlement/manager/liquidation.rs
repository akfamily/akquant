use super::*;

impl SettlementManager {
    pub(super) fn process_margin_interest_and_liquidation(
        &self,
        portfolio: &mut Portfolio,
        ctx: &SettlementContext,
    ) -> SettlementOutcome {
        let mut outcome = SettlementOutcome::default();
        if !ctx.risk_config.is_margin_account() {
            return outcome;
        }

        let borrowed_cash = (-portfolio.cash).max(Decimal::ZERO);
        let pre_interest_metrics = calculate_account_metrics(
            portfolio,
            ctx.last_prices,
            ctx.instruments,
            ctx.trade_tracker,
            ctx.risk_config,
        );
        let financing_rate =
            Decimal::from_f64(ctx.risk_config.financing_rate_annual).unwrap_or(Decimal::ZERO);
        let borrow_rate =
            Decimal::from_f64(ctx.risk_config.borrow_rate_annual).unwrap_or(Decimal::ZERO);
        let day_divisor = Decimal::from(365);
        let days = Decimal::from(ctx.accrual_days.max(1));
        let financing_interest = borrowed_cash * financing_rate * days / day_divisor;
        let borrow_interest =
            pre_interest_metrics.short_market_value * borrow_rate * days / day_divisor;
        let total_interest = (financing_interest + borrow_interest).max(Decimal::ZERO);
        if total_interest > Decimal::ZERO {
            portfolio.cash -= total_interest;
            outcome.daily_interest = total_interest;
        }

        if !ctx.risk_config.allow_force_liquidation {
            return outcome;
        }

        let required_maintenance = ctx.risk_config.maintenance_margin_ratio_decimal();
        let mut simulated_portfolio = portfolio.clone();
        let mut simulated_trade_tracker = ctx.trade_tracker.clone();
        let account_metrics = calculate_account_metrics(
            &simulated_portfolio,
            ctx.last_prices,
            ctx.instruments,
            &simulated_trade_tracker,
            ctx.risk_config,
        );
        if account_metrics.used_margin <= Decimal::ZERO {
            return outcome;
        }
        if account_metrics.maintenance_ratio >= required_maintenance {
            return outcome;
        }

        let mut symbols_to_close: Vec<(String, Decimal)> = portfolio
            .positions
            .iter()
            .filter_map(|(symbol, qty)| {
                if qty.is_zero() {
                    return None;
                }
                let price = ctx.last_prices.get(symbol).copied()?;
                if price <= Decimal::ZERO {
                    return None;
                }
                let multiplier = ctx
                    .instruments
                    .get(symbol)
                    .map(|i| i.multiplier())
                    .unwrap_or(Decimal::ONE);
                Some((symbol.clone(), qty.abs() * price * multiplier))
            })
            .collect();
        let short_first = ctx.risk_config.liquidation_short_first();
        symbols_to_close.sort_by(
            |(left_symbol, left_exposure), (right_symbol, right_exposure)| {
                let left_qty = portfolio
                    .positions
                    .get(left_symbol)
                    .copied()
                    .unwrap_or(Decimal::ZERO);
                let right_qty = portfolio
                    .positions
                    .get(right_symbol)
                    .copied()
                    .unwrap_or(Decimal::ZERO);
                let left_rank = if short_first {
                    if left_qty < Decimal::ZERO { 0 } else { 1 }
                } else if left_qty > Decimal::ZERO {
                    0
                } else {
                    1
                };
                let right_rank = if short_first {
                    if right_qty < Decimal::ZERO { 0 } else { 1 }
                } else if right_qty > Decimal::ZERO {
                    0
                } else {
                    1
                };
                left_rank
                    .cmp(&right_rank)
                    .then_with(|| right_exposure.cmp(left_exposure))
            },
        );

        let symbols_to_close: Vec<String> = symbols_to_close
            .into_iter()
            .map(|(symbol, _)| symbol)
            .collect();
        for symbol in symbols_to_close {
            let qty = simulated_portfolio
                .positions
                .get(&symbol)
                .copied()
                .unwrap_or(Decimal::ZERO);
            if qty.is_zero() {
                continue;
            }
            let Some(price) = ctx.last_prices.get(&symbol).copied() else {
                continue;
            };
            let side = if qty > Decimal::ZERO {
                OrderSide::Sell
            } else {
                OrderSide::Buy
            };
            let quantity = qty.abs();
            let order_id = Uuid::new_v4().to_string();
            let trade_id = Uuid::new_v4().to_string();
            let owner_strategy_id = normalized_strategy_id(ctx.default_strategy_id.clone());
            let mut filled_order = forced_liquidation_order(
                order_id.clone(),
                symbol.clone(),
                side,
                quantity,
                price,
                ctx.timestamp,
                owner_strategy_id.clone(),
            );
            filled_order.status = OrderStatus::Filled;
            filled_order.filled_quantity = quantity;
            filled_order.average_filled_price = Some(price);
            filled_order.updated_at = ctx.timestamp;
            let trade = Trade {
                id: trade_id,
                order_id,
                symbol: symbol.clone(),
                side,
                position_effect: PositionEffect::Close,
                quantity,
                price,
                commission: Decimal::ZERO,
                timestamp: ctx.timestamp,
                bar_index: ctx.bar_index,
                owner_strategy_id,
                raw_price: None,
            };
            outcome
                .forced_liquidation_events
                .push(Event::ExecutionReport(filled_order, Some(trade.clone())));

            apply_liquidation_trade_simulation(
                &mut simulated_portfolio,
                &mut simulated_trade_tracker,
                &trade,
                ctx.instruments,
                ctx.last_prices,
                ctx.risk_config,
            );
            outcome.liquidated_symbols.push(symbol.clone());

            let next_metrics = calculate_account_metrics(
                &simulated_portfolio,
                ctx.last_prices,
                ctx.instruments,
                &simulated_trade_tracker,
                ctx.risk_config,
            );
            if next_metrics.used_margin <= Decimal::ZERO {
                break;
            }
            if next_metrics.maintenance_ratio >= required_maintenance {
                break;
            }
        }
        outcome.forced_liquidation = !outcome.forced_liquidation_events.is_empty();
        outcome
    }
}

fn normalized_strategy_id(value: Option<String>) -> Option<String> {
    value
        .map(|text| text.trim().to_string())
        .filter(|text| !text.is_empty())
}

fn forced_liquidation_order(
    id: String,
    symbol: String,
    side: OrderSide,
    quantity: Decimal,
    price: Decimal,
    timestamp: i64,
    owner_strategy_id: Option<String>,
) -> Order {
    Order {
        id,
        symbol,
        side,
        order_type: OrderType::Market,
        quantity,
        price: Some(price),
        time_in_force: TimeInForce::Day,
        trigger_price: None,
        trail_offset: None,
        trail_reference_price: None,
        fill_policy_override: None,
        slippage_type_override: None,
        slippage_value_override: None,
        commission_type_override: None,
        commission_value_override: None,
        graph_id: None,
        parent_order_id: None,
        order_role: OrderRole::Standalone,
        position_effect: PositionEffect::Close,
        status: OrderStatus::New,
        filled_quantity: Decimal::ZERO,
        average_filled_price: None,
        created_at: timestamp,
        updated_at: timestamp,
        commission: Decimal::ZERO,
        tag: "__forced_liquidation__".to_string(),
        reject_reason: String::new(),
        owner_strategy_id,
        allow_quantity_auto_resize: false,
        reduce_only: true,
    }
}

fn apply_liquidation_trade_simulation(
    portfolio: &mut Portfolio,
    trade_tracker: &mut TradeTracker,
    trade: &Trade,
    instruments: &HashMap<String, Instrument>,
    prices: &HashMap<String, Decimal>,
    risk_config: &RiskConfig,
) {
    let Some(instr) = instruments.get(&trade.symbol) else {
        return;
    };
    let multiplier = instr.multiplier();

    if crate::account::is_futures_margin_account(instr, risk_config) {
        let realized = estimate_futures_realized_pnl(
            trade_tracker,
            &trade.symbol,
            trade.side,
            trade.quantity,
            trade.price,
            multiplier,
        );
        portfolio.adjust_cash(realized);
        if trade.side == OrderSide::Buy {
            portfolio.adjust_position(&trade.symbol, trade.quantity);
        } else {
            portfolio.adjust_position(&trade.symbol, -trade.quantity);
        }
    } else {
        let notional = trade.price * trade.quantity * multiplier;
        if trade.side == OrderSide::Buy {
            portfolio.adjust_cash(-notional);
            portfolio.adjust_position(&trade.symbol, trade.quantity);
        } else {
            portfolio.adjust_cash(notional);
            portfolio.adjust_position(&trade.symbol, -trade.quantity);
        }
    }

    let portfolio_value =
        calculate_account_metrics(portfolio, prices, instruments, trade_tracker, risk_config)
            .equity;
    trade_tracker.process_trade(
        trade,
        multiplier,
        Some("__forced_liquidation__"),
        None,
        portfolio_value,
    );
}
