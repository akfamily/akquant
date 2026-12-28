use crate::account::{calculate_account_metrics, estimate_futures_realized_pnl};
use crate::analysis::TradeTracker;
use crate::event::Event;
use crate::market::manager::MarketManager;
use crate::model::{
    Instrument, Order, OrderRole, OrderSide, OrderStatus, OrderType, PositionEffect, TimeInForce,
    Trade,
};
use crate::portfolio::Portfolio;
use crate::risk::RiskConfig;
use chrono::NaiveDate;
use rust_decimal::Decimal;
use rust_decimal::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use uuid::Uuid;

use super::expiry::ExpirySettlementHandler;
use super::handler::SettlementHandler;
use super::option::OptionSettlementHandler;

/// Settlement Context
pub struct SettlementContext<'a> {
    pub date: NaiveDate,
    pub instruments: &'a HashMap<String, Instrument>,
    pub last_prices: &'a HashMap<String, Decimal>,
    pub market_manager: &'a MarketManager,
    pub trade_tracker: &'a TradeTracker,
    pub risk_config: &'a RiskConfig,
    pub timestamp: i64,
    pub bar_index: usize,
    pub default_strategy_id: Option<String>,
    /// 本次结算豁免过期的 Day 单 ID：NextOpen（bar_offset == 1）且创建于本交易日
    /// 最后一个已处理行情事件之后——它们唯一的撮合机会是下一交易日的第一个事件。
    /// 由调用方（掌握执行策略与事件时间）计算。
    pub exempt_day_orders: &'a HashSet<String>,
    /// 本次结算计提利息的自然日天数（两次结算之间；首次为 1）。
    pub accrual_days: i64,
}

#[derive(Debug, Clone)]
pub struct ExecutedExpiryEvent {
    pub symbol: String,
    pub asset_type: crate::model::types::AssetType,
    pub trading_date: NaiveDate,
    pub expiry_date: Option<u32>,
    pub quantity_before: Decimal,
    pub quantity_closed: Decimal,
    pub cash_flow: Decimal,
    /// 结算费用(期权行权结算费)。账户实际入账 = cash_flow - fee
    pub fee: Decimal,
    pub settlement_type: Option<String>,
    pub settlement_price: Option<Decimal>,
    /// 实物交割的标的合约(未交割时为 None)
    pub delivery_symbol: Option<String>,
    /// 实物交割的标的数量(带符号: 正=买入开多, 负=卖出开空)
    pub delivery_quantity: Option<Decimal>,
    /// 实物交割价(期权行权价)
    pub delivery_price: Option<Decimal>,
    pub reason: String,
    pub description: String,
}

/// 期权实物交割的执行计划: 按行权价在标的合约上开一笔带方向的持仓。
struct PhysicalDelivery {
    symbol: String,
    quantity: Decimal,
    price: Decimal,
    multiplier: Decimal,
}

#[derive(Debug, Clone, Default)]
pub struct SettlementOutcome {
    pub daily_interest: Decimal,
    pub forced_liquidation: bool,
    pub liquidated_symbols: Vec<String>,
    pub expiry_events: Vec<ExecutedExpiryEvent>,
    pub forced_liquidation_events: Vec<Event>,
}

/// 一次到期结算的结果。
#[derive(Debug, Clone, Default)]
pub struct ExpirySettlement {
    pub events: Vec<ExecutedExpiryEvent>,
    /// 已到期但拿不到标的价格而延后结算的期权 symbol
    pub deferred: Vec<String>,
}

/// Settlement Manager
/// Centralizes daily settlement logic including T+1 settlement, option expiry, and order expiration.
pub struct SettlementManager {
    option_handler: OptionSettlementHandler,
    expiry_handler: ExpirySettlementHandler,
    /// 已告警过的延后结算期权 symbol(每个只告警一次)
    deferred_warned: Mutex<HashSet<String>>,
}

impl SettlementManager {
    #[must_use]
    pub fn new() -> Self {
        Self {
            option_handler: OptionSettlementHandler,
            expiry_handler: ExpirySettlementHandler,
            deferred_warned: Mutex::new(HashSet::new()),
        }
    }

    /// 记录延后结算的 symbol, 返回其中首次出现的(调用方只对这些打告警)。
    pub fn note_deferred(&self, symbols: &[String]) -> Vec<String> {
        let mut warned = self
            .deferred_warned
            .lock()
            .expect("deferred_warned 锁被污染");
        symbols
            .iter()
            .filter(|s| warned.insert((*s).clone()))
            .cloned()
            .collect()
    }

    /// Process daily settlement routine
    /// 1. T+1 Settlement (`MarketManager`)
    /// 2. Order Expiration (Day orders)
    ///
    /// 到期结算(期权/期货/股票)不在这里做: 它要写 `TradeTracker`(合成平仓成交),
    /// 而 `SettlementContext` 只持有只读引用, 调用方需在本函数**之前**另行调用
    /// [`Self::settle_expiries`] —— 强平选仓必须看到到期后的组合, 否则排队的强平
    /// 成交会对已到期平掉的持仓再平一次。
    /// 返回值的 `expiry_events` 恒为空。
    pub fn process_daily_settlement(
        &self,
        portfolio: &mut Portfolio,
        active_orders: &mut Vec<Order>,
        expired_orders_out: &mut Vec<Order>,
        ctx: &SettlementContext,
    ) -> SettlementOutcome {
        let outcome = self.process_margin_interest_and_liquidation(portfolio, ctx);

        // 1. Market Settlement (T+1 logic)
        // Note: MarketManager::on_day_close handles T+1 by moving positions from 'positions' to 'available_positions'
        // But wait, `portfolio.positions` is T+0/Total, `available_positions` is Sellable.
        // `on_day_close` updates `available_positions`.
        ctx.market_manager.on_day_close(
            &portfolio.positions,
            Arc::make_mut(&mut portfolio.available_positions),
            ctx.instruments,
        );

        // 2. Order Expiration (Day Orders)
        // Partition orders into expired and kept. A Day order is expired at
        // settlement UNLESS it is in `exempt_day_orders` — next-open orders
        // created at/after the trading day's last processed market event, whose
        // only fill chance is the next trading day's first event. Expiring those
        // before their only fill chance meant on_cross_section +
        // TimeInForce.Day never traded.
        let (expired, kept): (Vec<Order>, Vec<Order>) = active_orders.drain(..).partition(|o| {
            o.time_in_force == TimeInForce::Day && !ctx.exempt_day_orders.contains(&o.id)
        });

        *active_orders = kept;

        for mut o in expired {
            o.status = OrderStatus::Expired;
            // 过期时刻 = 本次日终结算时刻(交易日收盘)。
            o.updated_at = ctx.timestamp;
            expired_orders_out.push(o);
        }
        outcome
    }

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

    fn process_margin_interest_and_liquidation(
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

impl Default for SettlementManager {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::TradeTracker;
    use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
    use crate::model::types::AssetType;

    /// Shared empty exemption set for settlement tests that carry no Day orders.
    fn empty_pending() -> &'static HashSet<String> {
        static EMPTY: std::sync::OnceLock<HashSet<String>> = std::sync::OnceLock::new();
        EMPTY.get_or_init(HashSet::new)
    }
    use std::str::FromStr;

    fn stock_instrument(symbol: &str) -> Instrument {
        Instrument {
            core: InstrumentCore {
                symbol: symbol.to_string(),
                asset_type: AssetType::Stock,
                market: None,
                board: None,
                multiplier: Decimal::ONE,
                margin_ratio: Decimal::ONE,
                tick_size: Decimal::new(1, 2),
                lot_size: Decimal::ONE,
                min_quantity: None,
                quantity_step: None,
                sellable_after_days: Some(1),
                validation: ValidationFlags::default(),
            },
            kind: InstrumentKind::Stock {
                expiry_date: None,
            },
        }
    }

    #[test]
    fn test_margin_interest_is_deducted_daily() {
        let mut portfolio = Portfolio {
            cash: Decimal::from(-5000),
            positions: Arc::new(HashMap::new()),
            available_positions: Arc::new(HashMap::new()),
        };
        let mut instruments = HashMap::new();
        instruments.insert("AAA".to_string(), stock_instrument("AAA"));
        let mut prices = HashMap::new();
        prices.insert("AAA".to_string(), Decimal::from(100));
        let mut risk = RiskConfig::new();
        risk.account_mode = "margin".to_string();
        risk.financing_rate_annual = 36.5;
        risk.borrow_rate_annual = 0.0;
        risk.allow_force_liquidation = false;
        let market_manager = MarketManager::new();
        let tracker = TradeTracker::new();

        let ctx = SettlementContext {
            date: NaiveDate::from_ymd_opt(2024, 1, 2).expect("valid date"),
            instruments: &instruments,
            last_prices: &prices,
            market_manager: &market_manager,
            trade_tracker: &tracker,
            risk_config: &risk,
            timestamp: 0,
            bar_index: 0,
            default_strategy_id: None,
            exempt_day_orders: empty_pending(),
            accrual_days: 1,
        };
        let outcome = SettlementManager::new().process_daily_settlement(
            &mut portfolio,
            &mut Vec::new(),
            &mut Vec::new(),
            &ctx,
        );
        assert_eq!(portfolio.cash, Decimal::from(-5500));
        assert_eq!(outcome.daily_interest, Decimal::from(500));
        assert!(!outcome.forced_liquidation);
    }

    #[test]
    fn interest_scales_with_accrual_days() {
        let run = |days: i64| {
            let mut portfolio = Portfolio {
                cash: Decimal::from(-5000),
                positions: Arc::new(HashMap::new()),
                available_positions: Arc::new(HashMap::new()),
            };
            let mut instruments = HashMap::new();
            instruments.insert("AAA".to_string(), stock_instrument("AAA"));
            let mut prices = HashMap::new();
            prices.insert("AAA".to_string(), Decimal::from(100));
            let mut risk = RiskConfig::new();
            risk.account_mode = "margin".to_string();
            risk.financing_rate_annual = 36.5;
            risk.borrow_rate_annual = 0.0;
            risk.allow_force_liquidation = false;
            let market_manager = MarketManager::new();
            let tracker = TradeTracker::new();
            let ctx = SettlementContext {
                date: NaiveDate::from_ymd_opt(2024, 1, 2).expect("valid date"),
                instruments: &instruments,
                last_prices: &prices,
                market_manager: &market_manager,
                trade_tracker: &tracker,
                risk_config: &risk,
                timestamp: 0,
                bar_index: 0,
                default_strategy_id: None,
                exempt_day_orders: empty_pending(),
                accrual_days: days,
            };
            SettlementManager::new()
                .process_daily_settlement(&mut portfolio, &mut Vec::new(), &mut Vec::new(), &ctx)
                .daily_interest
        };
        assert_eq!(run(1), Decimal::from(500));
        assert_eq!(run(3), run(1) * Decimal::from(3));
    }

    #[test]
    fn day_order_expiry_spares_exempt_orders_and_stamps_close_time() {
        let make = |id: &str, tif: TimeInForce| {
            let mut order = Order::test_new(
                id,
                "AAA",
                OrderSide::Buy,
                OrderType::Limit,
                Decimal::from(100),
            );
            order.price = Some(Decimal::ONE);
            order.time_in_force = tif;
            order.created_at = 5;
            order.updated_at = 5;
            order
        };
        let mut active = vec![
            make("day-expire", TimeInForce::Day),
            make("day-exempt", TimeInForce::Day),
            make("gtc", TimeInForce::GTC),
        ];
        let exempt: HashSet<String> = ["day-exempt".to_string()].into_iter().collect();
        let instruments = HashMap::new();
        let prices = HashMap::new();
        let risk = RiskConfig::new();
        let market_manager = MarketManager::new();
        let tracker = TradeTracker::new();
        let ctx = SettlementContext {
            date: NaiveDate::from_ymd_opt(2024, 1, 2).expect("valid date"),
            instruments: &instruments,
            last_prices: &prices,
            market_manager: &market_manager,
            trade_tracker: &tracker,
            risk_config: &risk,
            timestamp: 1_000,
            bar_index: 0,
            default_strategy_id: None,
            exempt_day_orders: &exempt,
            accrual_days: 1,
        };
        let mut portfolio = Portfolio {
            cash: Decimal::from(1000),
            positions: Arc::new(HashMap::new()),
            available_positions: Arc::new(HashMap::new()),
        };
        let mut expired = Vec::new();
        SettlementManager::new().process_daily_settlement(
            &mut portfolio,
            &mut active,
            &mut expired,
            &ctx,
        );
        let kept: Vec<&str> = active.iter().map(|o| o.id.as_str()).collect();
        assert_eq!(kept, vec!["day-exempt", "gtc"]);
        assert_eq!(expired.len(), 1);
        assert_eq!(expired[0].id, "day-expire");
        assert_eq!(expired[0].status, OrderStatus::Expired);
        assert_eq!(expired[0].updated_at, 1_000);
    }

    #[test]
    fn test_margin_liquidation_closes_positions_when_maintenance_breached() {
        let mut pos = HashMap::new();
        pos.insert(
            "AAA".to_string(),
            Decimal::from_str("150").expect("decimal"),
        );
        let mut portfolio = Portfolio {
            cash: Decimal::from(-5000),
            positions: Arc::new(pos),
            available_positions: Arc::new(HashMap::new()),
        };
        let mut instruments = HashMap::new();
        instruments.insert("AAA".to_string(), stock_instrument("AAA"));
        let mut prices = HashMap::new();
        prices.insert("AAA".to_string(), Decimal::from(20));
        let mut risk = RiskConfig::new();
        risk.account_mode = "margin".to_string();
        risk.financing_rate_annual = 0.0;
        risk.borrow_rate_annual = 0.0;
        risk.allow_force_liquidation = true;
        risk.maintenance_margin_ratio = 0.5;
        let market_manager = MarketManager::new();
        let tracker = TradeTracker::new();

        let ctx = SettlementContext {
            date: NaiveDate::from_ymd_opt(2024, 1, 2).expect("valid date"),
            instruments: &instruments,
            last_prices: &prices,
            market_manager: &market_manager,
            trade_tracker: &tracker,
            risk_config: &risk,
            timestamp: 0,
            bar_index: 0,
            default_strategy_id: None,
            exempt_day_orders: empty_pending(),
            accrual_days: 1,
        };
        let outcome = SettlementManager::new().process_daily_settlement(
            &mut portfolio,
            &mut Vec::new(),
            &mut Vec::new(),
            &ctx,
        );
        assert!(outcome.forced_liquidation);
        assert_eq!(outcome.liquidated_symbols, vec!["AAA".to_string()]);
        assert_eq!(outcome.forced_liquidation_events.len(), 1);
    }

    #[test]
    fn test_liquidation_priority_controls_close_order() {
        let mut positions = HashMap::new();
        positions.insert("LONG".to_string(), Decimal::from(100));
        positions.insert("SHORT".to_string(), Decimal::from(-50));

        let mut instruments = HashMap::new();
        instruments.insert("LONG".to_string(), stock_instrument("LONG"));
        instruments.insert("SHORT".to_string(), stock_instrument("SHORT"));

        let mut prices = HashMap::new();
        prices.insert("LONG".to_string(), Decimal::from(100));
        prices.insert("SHORT".to_string(), Decimal::from(100));

        let mut risk_short_first = RiskConfig::new();
        risk_short_first.account_mode = "margin".to_string();
        risk_short_first.allow_force_liquidation = true;
        risk_short_first.financing_rate_annual = 0.0;
        risk_short_first.borrow_rate_annual = 0.0;
        risk_short_first.maintenance_margin_ratio = 0.5;
        risk_short_first.liquidation_priority = "short_first".to_string();

        let mut risk_long_first = risk_short_first.clone();
        risk_long_first.liquidation_priority = "long_first".to_string();

        let market_manager = MarketManager::new();
        let date = NaiveDate::from_ymd_opt(2024, 1, 2).expect("valid date");
        let tracker_short = TradeTracker::new();
        let tracker_long = TradeTracker::new();

        let mut portfolio_short_first = Portfolio {
            cash: Decimal::from(-1000),
            positions: Arc::new(positions.clone()),
            available_positions: Arc::new(HashMap::new()),
        };
        let ctx_short_first = SettlementContext {
            date,
            instruments: &instruments,
            last_prices: &prices,
            market_manager: &market_manager,
            trade_tracker: &tracker_short,
            risk_config: &risk_short_first,
            timestamp: 0,
            bar_index: 0,
            default_strategy_id: None,
            exempt_day_orders: empty_pending(),
            accrual_days: 1,
        };
        let outcome_short_first = SettlementManager::new().process_daily_settlement(
            &mut portfolio_short_first,
            &mut Vec::new(),
            &mut Vec::new(),
            &ctx_short_first,
        );
        assert!(outcome_short_first.forced_liquidation);
        assert_eq!(
            outcome_short_first.liquidated_symbols.first(),
            Some(&"SHORT".to_string())
        );

        let mut portfolio_long_first = Portfolio {
            cash: Decimal::from(-1000),
            positions: Arc::new(positions),
            available_positions: Arc::new(HashMap::new()),
        };
        let ctx_long_first = SettlementContext {
            date,
            instruments: &instruments,
            last_prices: &prices,
            market_manager: &market_manager,
            trade_tracker: &tracker_long,
            risk_config: &risk_long_first,
            timestamp: 0,
            bar_index: 0,
            default_strategy_id: None,
            exempt_day_orders: empty_pending(),
            accrual_days: 1,
        };
        let outcome_long_first = SettlementManager::new().process_daily_settlement(
            &mut portfolio_long_first,
            &mut Vec::new(),
            &mut Vec::new(),
            &ctx_long_first,
        );
        assert!(outcome_long_first.forced_liquidation);
        assert_eq!(
            outcome_long_first.liquidated_symbols.first(),
            Some(&"LONG".to_string())
        );
    }

    #[test]
    fn note_deferred_reports_each_symbol_once() {
        let manager = SettlementManager::new();
        assert_eq!(
            manager.note_deferred(&["A".to_string()]),
            vec!["A".to_string()]
        );
        assert!(manager.note_deferred(&["A".to_string()]).is_empty());
        assert_eq!(
            manager.note_deferred(&["A".to_string(), "B".to_string()]),
            vec!["B".to_string()]
        );
    }

    #[test]
    fn exercise_fee_charged_only_on_itm_long() {
        use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
        use crate::model::types::{AssetType, OptionType};
        use rust_decimal_macros::dec;

        let make = |symbol: &str, option_type: OptionType| Instrument {
            core: InstrumentCore {
                symbol: symbol.to_string(),
                asset_type: AssetType::Option,
                market: None,
                board: None,
                multiplier: dec!(100),
                margin_ratio: dec!(0.2),
                tick_size: dec!(0.0001),
                lot_size: Decimal::ONE,
                min_quantity: None,
                quantity_step: None,
                sellable_after_days: Some(0),
                validation: ValidationFlags::default(),
            },
            kind: InstrumentKind::Option {
                option_margin_model: crate::model::OptionMarginModel::ChinaSingleLeg,
                option_type: option_type,
                strike_price: dec!(100),
                expiry_date: Some(20240101),
                underlying_symbol: "UL".to_string(),
                settlement_type: None,
                settlement_price: None,
                implied_volatility: None,
                reference_volatility: None,
            },
        };
        let mut instruments = HashMap::new();
        instruments.insert("ITM_LONG".to_string(), make("ITM_LONG", OptionType::Call));
        instruments.insert("ITM_SHORT".to_string(), make("ITM_SHORT", OptionType::Call));
        instruments.insert("OTM_LONG".to_string(), make("OTM_LONG", OptionType::Put));
        let mut positions = HashMap::new();
        positions.insert("ITM_LONG".to_string(), dec!(3));
        positions.insert("ITM_SHORT".to_string(), dec!(-2));
        positions.insert("OTM_LONG".to_string(), dec!(4));
        let mut portfolio = Portfolio {
            cash: dec!(0),
            positions: Arc::new(positions),
            available_positions: Arc::new(HashMap::new()),
        };
        let mut last_prices = HashMap::new();
        last_prices.insert("UL".to_string(), dec!(110));

        let settlement = SettlementManager::new().settle_expiries(
            NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(),
            &mut portfolio,
            &mut TradeTracker::new(),
            &instruments,
            &last_prices,
            &MarketManager::new(),
            &RiskConfig::new(),
            0,
            0,
        );
        let fee_of = |s: &str| {
            settlement
                .events
                .iter()
                .find(|e| e.symbol == s)
                .unwrap()
                .fee
        };
        assert_eq!(fee_of("ITM_LONG"), dec!(1.8)); // 3 张 × 0.6
        assert_eq!(fee_of("ITM_SHORT"), dec!(0)); // 义务方不收
        assert_eq!(fee_of("OTM_LONG"), dec!(0)); // 虚值放弃不收
        // 现金 = 3×10×100 - 1.8 - 2×10×100
        assert_eq!(portfolio.cash, dec!(998.2));
    }

    #[test]
    fn margin_futures_expiry_books_realized_pnl_not_notional() {
        use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
        use rust_decimal_macros::dec;

        let mut instruments = HashMap::new();
        instruments.insert(
            "F".to_string(),
            Instrument {
                core: InstrumentCore {
                    symbol: "F".to_string(),
                    asset_type: AssetType::Futures,
                    market: None,
                    board: None,
                    multiplier: dec!(10),
                    margin_ratio: dec!(0.1),
                    tick_size: dec!(1),
                    lot_size: Decimal::ONE,
                    min_quantity: None,
                    quantity_step: None,
                    sellable_after_days: Some(0),
                    validation: ValidationFlags::default(),
                },
                kind: InstrumentKind::Futures {
                    expiry_date: Some(20260130),
                    settlement_type: None,
                    settlement_price: None,
                },
            },
        );
        let mut tracker = TradeTracker::new();
        let open = Trade {
            id: "t1".into(),
            order_id: "o1".into(),
            symbol: "F".into(),
            side: OrderSide::Buy,
            position_effect: PositionEffect::Open,
            quantity: dec!(1),
            price: dec!(110),
            commission: dec!(0),
            timestamp: 0,
            bar_index: 0,
            owner_strategy_id: None,
            raw_price: None,
        };
        tracker.process_trade(&open, dec!(10), None, None, dec!(100000));
        let mut positions = HashMap::new();
        positions.insert("F".to_string(), dec!(1));
        let mut portfolio = Portfolio {
            cash: dec!(100000),
            positions: Arc::new(positions),
            available_positions: Arc::new(HashMap::new()),
        };
        let mut prices = HashMap::new();
        prices.insert("F".to_string(), dec!(120));
        let mut risk = RiskConfig::new();
        risk.account_mode = "margin".to_string();
        let settlement = SettlementManager::new().settle_expiries(
            NaiveDate::from_ymd_opt(2026, 2, 2).unwrap(),
            &mut portfolio,
            &mut tracker,
            &instruments,
            &prices,
            &MarketManager::new(),
            &risk,
            0,
            0,
        );
        assert_eq!(portfolio.cash, dec!(100100)); // (120-110)*10
        assert_eq!(settlement.events[0].cash_flow, dec!(100));
        assert_eq!(tracker.closed_trades.len(), 1);
    }

    /// T+1 标的当天买入、当天到期(可用仓尚未在 on_day_close 释放): 结算后持仓与
    /// 可用仓都应消失, 可用仓不能残留负数。
    #[test]
    fn expiry_of_locked_t_plus_one_position_leaves_no_negative_available() {
        use rust_decimal_macros::dec;

        let mut instruments = HashMap::new();
        instruments.insert(
            "STK".to_string(),
            Instrument {
                core: InstrumentCore {
                    symbol: "STK".to_string(),
                    asset_type: AssetType::Stock,
                    market: None,
                    board: None,
                    multiplier: Decimal::ONE,
                    margin_ratio: Decimal::ONE,
                    tick_size: dec!(0.01),
                    lot_size: Decimal::ONE,
                    min_quantity: None,
                    quantity_step: None,
                    sellable_after_days: Some(1),
                    validation: ValidationFlags::default(),
                },
                kind: InstrumentKind::Stock {
                    expiry_date: Some(20231201),
                },
            },
        );
        let mut positions = HashMap::new();
        positions.insert("STK".to_string(), dec!(100));
        let mut available = HashMap::new();
        available.insert("STK".to_string(), dec!(0));
        let mut portfolio = Portfolio {
            cash: dec!(0),
            positions: Arc::new(positions),
            available_positions: Arc::new(available),
        };
        let mut prices = HashMap::new();
        prices.insert("STK".to_string(), dec!(10));
        let settlement = SettlementManager::new().settle_expiries(
            NaiveDate::from_ymd_opt(2023, 12, 4).unwrap(),
            &mut portfolio,
            &mut TradeTracker::new(),
            &instruments,
            &prices,
            &MarketManager::new(),
            &RiskConfig::new(),
            0,
            0,
        );
        assert_eq!(settlement.events.len(), 1);
        assert!(!portfolio.positions.contains_key("STK"));
        assert!(
            !portfolio.available_positions.contains_key("STK"),
            "available_positions = {:?}",
            portfolio.available_positions
        );
    }
}
