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
}

impl Default for SettlementManager {
    fn default() -> Self {
        Self::new()
    }
}

mod expiry;
mod liquidation;
#[cfg(test)]
mod tests;
