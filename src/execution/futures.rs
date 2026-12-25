use crate::event::Event;
use crate::execution::common::CommonMatcher;
use crate::execution::matcher::{ExecutionMatcher, MatchContext};
use crate::execution::validation::{is_multiple, reject_order, validate_tick_size};
use crate::model::Order;
use rust_decimal::Decimal;

pub struct FuturesMatcher;

impl FuturesMatcher {
    fn validate_order(&self, order: &mut Order, ctx: &MatchContext) -> Option<Event> {
        let validation = ctx.instrument.validation();
        let lot_size = ctx.instrument.lot_size();
        if validation.lot_size && lot_size > Decimal::ZERO && !is_multiple(order.quantity, lot_size)
        {
            return reject_order(
                order,
                ctx,
                format!(
                    "Quantity {} is not a multiple of lot size {}",
                    order.quantity, lot_size
                ),
                "futures",
            );
        }

        if !validation.tick_size {
            return None;
        }
        if let Some(reason) = validate_tick_size(order, ctx.instrument.tick_size()) {
            return reject_order(order, ctx, reason, "futures");
        }
        None
    }
}

impl ExecutionMatcher for FuturesMatcher {
    fn match_order(&self, order: &mut Order, ctx: &MatchContext) -> Option<Event> {
        if let Some(report) = self.validate_order(order, ctx) {
            return Some(report);
        }
        CommonMatcher::match_order(order, ctx, false)
    }
}

impl Default for FuturesMatcher {
    fn default() -> Self {
        Self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        ExecutionPolicyCore, Instrument, OrderRole, OrderSide, OrderStatus, OrderType, TimeInForce,
    };
    use rust_decimal::prelude::FromStr;
    use rust_decimal_macros::dec;

    fn create_futures_instrument() -> Instrument {
        crate::model::instrument::test_support::futures("RB2310")
    }

    fn create_order(side: OrderSide) -> Order {
        let mut order = Order::test_new("1", "RB2310", side, OrderType::Limit, dec!(1));
        order.price = Some(dec!(3500.0));
        order.time_in_force = TimeInForce::Day;
        order.status = OrderStatus::New;
        order.order_role = OrderRole::Standalone;
        order
    }

    fn create_context<'a>(
        event: &'a Event,
        instrument: &'a Instrument,
    ) -> crate::execution::matcher::MatchContext<'a> {
        crate::execution::matcher::MatchContext {
            event,
            instrument,
            execution_policy_core: ExecutionPolicyCore::default(),
            slippage: &crate::execution::slippage::ZeroSlippage,
            volume_limit_pct: Decimal::ZERO,
            volume_used: Decimal::ZERO,
            ignore_volume: false,
            bar_index: 0,
            last_price: None,
            simulated_ticks: false,
            price_limit: None,
            clamp_slippage_to_bar: false,
        }
    }

    #[test]
    fn test_futures_reject_non_multiple_lot_size_for_sell() {
        let matcher = FuturesMatcher::default();
        let mut order = create_order(OrderSide::Sell);
        order.quantity = Decimal::from_str("1.5").unwrap();
        let instrument = create_futures_instrument();
        let bar = crate::model::Bar {
            timestamp: 100,
            symbol: "RB2310".to_string(),
            open: dec!(3500.0),
            high: dec!(3510.0),
            low: dec!(3490.0),
            close: dec!(3505.0),
            volume: dec!(1000),
            extra: Default::default(),
            freq: None,
            interval_start: None,
        };
        let event = Event::Bar(bar);
        let ctx = create_context(&event, &instrument);
        let res = matcher.match_order(&mut order, &ctx);
        assert!(res.is_some());
        assert_eq!(order.status, OrderStatus::Rejected);
        assert!(order.reject_reason.contains("lot size"));
    }

    #[test]
    fn test_futures_reject_non_tick_aligned_limit_price() {
        let matcher = FuturesMatcher::default();
        let mut order = create_order(OrderSide::Buy);
        order.price = Some(dec!(3500.1));
        let instrument = create_futures_instrument();
        let tick = crate::model::Tick {
            timestamp: 100,
            price: dec!(3500.0),
            volume: dec!(10),
            symbol: "RB2310".to_string(),
            book: Default::default(),
        };
        let event = Event::Tick(tick);
        let ctx = create_context(&event, &instrument);
        let res = matcher.match_order(&mut order, &ctx);
        assert!(res.is_some());
        assert_eq!(order.status, OrderStatus::Rejected);
        assert!(order.reject_reason.contains("tick size"));
    }

    #[test]
    fn test_validation_reject_warning_includes_order_context_for_lot_size() {
        let mut order = create_order(OrderSide::Sell);
        order.quantity = Decimal::from_str("1.5").unwrap();
        order.owner_strategy_id = Some("fut-alpha".to_string());
        let instrument = create_futures_instrument();
        let bar = crate::model::Bar {
            timestamp: 2_000_000_000,
            symbol: "RB2310".to_string(),
            open: dec!(3500.0),
            high: dec!(3510.0),
            low: dec!(3490.0),
            close: dec!(3505.0),
            volume: dec!(1000),
            extra: Default::default(),
            freq: None,
            interval_start: None,
        };
        let event = Event::Bar(bar);
        let ctx = create_context(&event, &instrument);

        let rendered = crate::execution::validation::render_reject_warning(
            &order,
            &ctx,
            "Quantity 1.5 is not a multiple of lot size 1",
            "futures",
        );

        assert!(rendered.contains("Rejected futures order because Quantity 1.5"));
        assert!(rendered.contains("\"phase\":\"execution\""));
        assert!(rendered.contains("\"symbol\":\"RB2310\""));
        assert!(rendered.contains(&format!("\"order_id\":\"{}\"", order.id)));
        assert!(rendered.contains("\"strategy_id\":\"fut-alpha\""));
        assert!(rendered.contains("\"slot\":\"fut-alpha\""));
        assert!(rendered.contains("\"event_time_iso\":\"1970-01-01T00:00:02Z\""));
    }

    #[test]
    fn test_validation_reject_warning_includes_tick_context() {
        let mut order = create_order(OrderSide::Buy);
        order.price = Some(dec!(3500.1));
        let instrument = create_futures_instrument();
        let tick = crate::model::Tick {
            timestamp: 3_000_000_000,
            price: dec!(3500.0),
            volume: dec!(10),
            symbol: "RB2310".to_string(),
            book: Default::default(),
        };
        let event = Event::Tick(tick);
        let ctx = create_context(&event, &instrument);

        let rendered = crate::execution::validation::render_reject_warning(
            &order,
            &ctx,
            "price 3500.1 is not aligned with tick size 0.2",
            "futures",
        );

        assert!(rendered.contains("Rejected futures order because price 3500.1"));
        assert!(rendered.contains("\"phase\":\"execution\""));
        assert!(rendered.contains("\"symbol\":\"RB2310\""));
        assert!(rendered.contains(&format!("\"order_id\":\"{}\"", order.id)));
        assert!(rendered.contains("\"event_time_iso\":\"1970-01-01T00:00:03Z\""));
    }

    #[test]
    fn test_futures_accept_tick_aligned_prices() {
        let matcher = FuturesMatcher::default();
        let mut order = create_order(OrderSide::Buy);
        order.order_type = OrderType::StopLimit;
        order.price = Some(dec!(3500.2));
        order.trigger_price = Some(dec!(3501.0));
        let instrument = create_futures_instrument();
        let bar = crate::model::Bar {
            timestamp: 100,
            symbol: "RB2310".to_string(),
            open: dec!(3501.0),
            high: dec!(3510.0),
            low: dec!(3490.0),
            close: dec!(3505.0),
            volume: dec!(1000),
            extra: Default::default(),
            freq: None,
            interval_start: None,
        };
        let event = Event::Bar(bar);
        let ctx = create_context(&event, &instrument);
        let _ = matcher.match_order(&mut order, &ctx);
        assert_ne!(order.status, OrderStatus::Rejected);
    }

    #[test]
    fn test_futures_can_disable_tick_validation() {
        let matcher = FuturesMatcher::default();
        let mut order = create_order(OrderSide::Buy);
        order.price = Some(dec!(3500.1));
        let mut instrument = create_futures_instrument();
        instrument.core.validation.tick_size = false;
        let tick = crate::model::Tick {
            timestamp: 100,
            price: dec!(3500.0),
            volume: dec!(10),
            symbol: "RB2310".to_string(),
            book: Default::default(),
        };
        let event = Event::Tick(tick);
        let ctx = create_context(&event, &instrument);
        let _ = matcher.match_order(&mut order, &ctx);
        assert_ne!(order.status, OrderStatus::Rejected);
    }

    #[test]
    fn test_futures_can_disable_lot_validation() {
        let matcher = FuturesMatcher::default();
        let mut order = create_order(OrderSide::Sell);
        order.quantity = Decimal::from_str("1.5").unwrap();
        let mut instrument = create_futures_instrument();
        instrument.core.validation.lot_size = false;
        let bar = crate::model::Bar {
            timestamp: 100,
            symbol: "RB2310".to_string(),
            open: dec!(3500.0),
            high: dec!(3510.0),
            low: dec!(3490.0),
            close: dec!(3505.0),
            volume: dec!(1000),
            extra: Default::default(),
            freq: None,
            interval_start: None,
        };
        let event = Event::Bar(bar);
        let ctx = create_context(&event, &instrument);
        let _ = matcher.match_order(&mut order, &ctx);
        assert_ne!(order.status, OrderStatus::Rejected);
    }

    #[test]
    fn test_futures_per_instrument_flags_override_validation() {
        let matcher = FuturesMatcher::default();
        let mut order = create_order(OrderSide::Sell);
        order.quantity = Decimal::from_str("1.5").unwrap();
        order.price = Some(dec!(3500.1));
        let mut instrument = create_futures_instrument();
        instrument.core.validation.tick_size = false;
        instrument.core.validation.lot_size = false;
        let bar = crate::model::Bar {
            timestamp: 100,
            symbol: "RB2310".to_string(),
            open: dec!(3500.0),
            high: dec!(3510.0),
            low: dec!(3490.0),
            close: dec!(3505.0),
            volume: dec!(1000),
            extra: Default::default(),
            freq: None,
            interval_start: None,
        };
        let event = Event::Bar(bar);
        let ctx = create_context(&event, &instrument);
        let _ = matcher.match_order(&mut order, &ctx);
        assert_ne!(order.status, OrderStatus::Rejected);
    }

    #[test]
    fn test_futures_volume_limit_floors_to_whole_contracts() {
        // 0.25 * 7 = 1.75 手, 期货 lot_size=1, 只能成交 1 手 (#409)
        let matcher = FuturesMatcher::default();
        let mut order = create_order(OrderSide::Buy);
        order.quantity = dec!(3);
        let instrument = create_futures_instrument();
        let bar = crate::model::Bar {
            timestamp: 100,
            symbol: "RB2310".to_string(),
            open: dec!(3500.0),
            high: dec!(3510.0),
            low: dec!(3490.0),
            close: dec!(3505.0),
            volume: dec!(7),
            extra: Default::default(),
            freq: None,
            interval_start: None,
        };
        let event = Event::Bar(bar);
        let mut ctx = create_context(&event, &instrument);
        ctx.volume_limit_pct = dec!(0.25);
        matcher.match_order(&mut order, &ctx);
        assert_eq!(order.filled_quantity, dec!(1));
    }
}
