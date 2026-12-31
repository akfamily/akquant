use crate::error::AkQuantError;
use crate::model::{Order, OrderSide, OrderStatus};
use rust_decimal::Decimal;

use super::rule::{RiskCheckContext, RiskRule};

/// Check available position for selling (T+1 rule usually implied by `available_positions`)
#[derive(Debug, Clone)]
pub struct StockAvailablePositionRule;

impl RiskRule for StockAvailablePositionRule {
    fn name(&self) -> &'static str {
        "StockAvailablePositionRule"
    }

    fn defer_for_delayed_execution(&self) -> bool {
        true
    }

    fn check(&self, order: &Order, ctx: &RiskCheckContext) -> Result<(), AkQuantError> {
        if order.side == OrderSide::Sell {
            if ctx.config.is_margin_account() && ctx.config.enable_short_sell {
                return Ok(());
            }
            let available = ctx
                .portfolio
                .available_positions
                .get(&order.symbol)
                .copied()
                .unwrap_or(Decimal::ZERO);

            let pending: Vec<&Order> = ctx
                .active_orders
                .iter()
                .filter(|o| o.symbol == order.symbol && o.side == OrderSide::Sell)
                // bracket 止损止盈只减仓: 成交量以当时的持仓为上限、持仓了结即撤销,
                // 不占用可卖数量(否则挂着它们时手动减仓、平仓在提交时就被拒)
                .filter(|o| !o.is_bracket_exit())
                .filter(|o| {
                    o.status == OrderStatus::New
                        || o.status == OrderStatus::Submitted
                        || o.status == OrderStatus::PartiallyFilled
                })
                .collect();
            // 同一 OCO 组(如 bracket 的止损止盈)只会成交一条腿, 按一组算一次
            let pending_sell: Decimal = crate::model::dedup_oco_legs(
                pending,
                crate::model::larger_remaining,
            )
            .into_iter()
            .map(|o| o.quantity - o.filled_quantity)
            .sum();

            if available - pending_sell < order.quantity {
                let instrument = ctx
                    .instruments
                    .get(&order.symbol)
                    .unwrap_or(ctx.instrument);
                let t1_hint = if instrument.sellable_after_days() >= 1 {
                    " (T+1: shares bought today become sellable on the next trading day)"
                } else {
                    ""
                };
                return Err(AkQuantError::OrderError(format!(
                    "Risk: Insufficient available position for {}. Available: {}, Pending Sell: {}, Required: {}{}",
                    order.symbol, available, pending_sell, order.quantity, t1_hint
                )));
            }
        }
        Ok(())
    }

    fn clone_box(&self) -> Box<dyn RiskRule> {
        Box::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
    use crate::model::{AssetType, Instrument, OrderRole, OrderType, TimeInForce};
    use crate::portfolio::Portfolio;
    use crate::risk::RiskConfig;
    use std::collections::HashMap;
    use std::sync::Arc;

    fn make_order(
        id: &str,
        symbol: &str,
        side: OrderSide,
        qty: Decimal,
        status: OrderStatus,
    ) -> Order {
        let mut order = Order::test_new(id, symbol, side, OrderType::Limit, qty);
        order.price = Some(Decimal::from(10));
        order.time_in_force = TimeInForce::IOC;
        order.order_role = OrderRole::Standalone;
        order.status = status;
        order
    }

    fn test_market_model() -> &'static dyn crate::market::MarketModel {
        use crate::market::{SimpleMarket, SimpleMarketConfig};
        Box::leak(Box::new(SimpleMarket::from_config(
            SimpleMarketConfig::default(),
        )))
    }

    fn make_context<'a>(
        portfolio: &'a Portfolio,
        instrument: &'a Instrument,
        instruments: &'a HashMap<String, Instrument>,
        active_orders: &'a [Order],
        current_prices: &'a HashMap<String, Decimal>,
        trade_tracker: &'a crate::analysis::TradeTracker,
        config: &'a RiskConfig,
    ) -> super::super::rule::RiskCheckContext<'a> {
        super::super::rule::RiskCheckContext {
            portfolio,
            instrument,
            instruments,
            active_orders,
            current_prices,
            trade_tracker,
            market_model: test_market_model(),
            current_time: 0,
            config,
            timezone_name: None,
            timezone_offset: 0,
            trading_day: None,
        }
    }

    #[test]
    fn test_cancelled_ioc_sell_not_counted_as_pending() {
        let symbol = "sz300274".to_string();
        let mut available_positions = HashMap::new();
        available_positions.insert(symbol.clone(), Decimal::from(68900));

        let portfolio = Portfolio {
            cash: Decimal::from(1_000_000),
            positions: Arc::new(HashMap::new()),
            available_positions: Arc::new(available_positions),
        };

        let instrument = Instrument {
            core: InstrumentCore {
                symbol: symbol.clone(),
                asset_type: AssetType::Stock,
                market: None,
                board: None,
                multiplier: Decimal::ONE,
                margin_ratio: Decimal::ONE,
                tick_size: Decimal::new(1, 2),
                lot_size: Decimal::from(100),
                min_quantity: None,
                quantity_step: None,
                sellable_after_days: Some(1),
                validation: ValidationFlags::default(),
                round_fill_price: None,
                volume_limit_pct: None,
            },
            kind: InstrumentKind::Stock {
                expiry_date: None,
            },
        };

        let mut instruments = HashMap::new();
        instruments.insert(symbol.clone(), instrument.clone());
        let current_prices = HashMap::new();
        let config = RiskConfig::new();
        let tracker = crate::analysis::TradeTracker::new();

        let cancelled_ioc = make_order(
            "o1",
            &symbol,
            OrderSide::Sell,
            Decimal::from(68900),
            OrderStatus::Cancelled,
        );
        let active_orders = vec![cancelled_ioc];
        let ctx = make_context(
            &portfolio,
            &instrument,
            &instruments,
            &active_orders,
            &current_prices,
            &tracker,
            &config,
        );

        let new_sell = make_order(
            "o2",
            &symbol,
            OrderSide::Sell,
            Decimal::from(68900),
            OrderStatus::New,
        );
        let rule = StockAvailablePositionRule;
        let result = rule.check(&new_sell, &ctx);
        assert!(result.is_ok());
    }

    #[test]
    fn test_submitted_sell_still_counted_as_pending() {
        let symbol = "sz300274".to_string();
        let mut available_positions = HashMap::new();
        available_positions.insert(symbol.clone(), Decimal::from(68900));

        let portfolio = Portfolio {
            cash: Decimal::from(1_000_000),
            positions: Arc::new(HashMap::new()),
            available_positions: Arc::new(available_positions),
        };

        let instrument = Instrument {
            core: InstrumentCore {
                symbol: symbol.clone(),
                asset_type: AssetType::Stock,
                market: None,
                board: None,
                multiplier: Decimal::ONE,
                margin_ratio: Decimal::ONE,
                tick_size: Decimal::new(1, 2),
                lot_size: Decimal::from(100),
                min_quantity: None,
                quantity_step: None,
                sellable_after_days: Some(1),
                validation: ValidationFlags::default(),
                round_fill_price: None,
                volume_limit_pct: None,
            },
            kind: InstrumentKind::Stock {
                expiry_date: None,
            },
        };

        let mut instruments = HashMap::new();
        instruments.insert(symbol.clone(), instrument.clone());
        let current_prices = HashMap::new();
        let config = RiskConfig::new();
        let tracker = crate::analysis::TradeTracker::new();

        let submitted_sell = make_order(
            "o1",
            &symbol,
            OrderSide::Sell,
            Decimal::from(68900),
            OrderStatus::Submitted,
        );
        let active_orders = vec![submitted_sell];
        let ctx = make_context(
            &portfolio,
            &instrument,
            &instruments,
            &active_orders,
            &current_prices,
            &tracker,
            &config,
        );

        let new_sell = make_order(
            "o2",
            &symbol,
            OrderSide::Sell,
            Decimal::from(100),
            OrderStatus::New,
        );
        let rule = StockAvailablePositionRule;
        let result = rule.check(&new_sell, &ctx);
        assert!(result.is_err());
    }

    #[test]
    fn test_margin_account_can_short_sell_without_available_position() {
        let symbol = "sz300274".to_string();
        let portfolio = Portfolio {
            cash: Decimal::from(1_000_000),
            positions: Arc::new(HashMap::new()),
            available_positions: Arc::new(HashMap::new()),
        };

        let instrument = Instrument {
            core: InstrumentCore {
                symbol: symbol.clone(),
                asset_type: AssetType::Stock,
                market: None,
                board: None,
                multiplier: Decimal::ONE,
                margin_ratio: Decimal::ONE,
                tick_size: Decimal::new(1, 2),
                lot_size: Decimal::from(100),
                min_quantity: None,
                quantity_step: None,
                sellable_after_days: Some(1),
                validation: ValidationFlags::default(),
                round_fill_price: None,
                volume_limit_pct: None,
            },
            kind: InstrumentKind::Stock {
                expiry_date: None,
            },
        };

        let mut instruments = HashMap::new();
        instruments.insert(symbol.clone(), instrument.clone());
        let current_prices = HashMap::new();
        let mut config = RiskConfig::new();
        config.account_mode = "margin".to_string();
        config.enable_short_sell = true;
        let tracker = crate::analysis::TradeTracker::new();

        let active_orders: Vec<Order> = vec![];
        let ctx = make_context(
            &portfolio,
            &instrument,
            &instruments,
            &active_orders,
            &current_prices,
            &tracker,
            &config,
        );

        let new_sell = make_order(
            "o2",
            &symbol,
            OrderSide::Sell,
            Decimal::from(100),
            OrderStatus::New,
        );
        let rule = StockAvailablePositionRule;
        let result = rule.check(&new_sell, &ctx);
        assert!(result.is_ok());
    }
}
