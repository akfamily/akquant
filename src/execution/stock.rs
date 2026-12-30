use crate::event::Event;
use crate::execution::common::CommonMatcher;
use crate::execution::matcher::{ExecutionMatcher, MatchContext};
use crate::execution::validation::{reject_order, validate_tick_size};
use crate::model::Order;

/// A 股/基金撮合器。
///
/// 最小变动价位与手数校验是否执行由品种级 `Instrument.validation()` 决定；
/// `Instrument` 的缺省 tick 已按 asset_type 分流（见 model/instrument.rs），
/// 不会出现 Lean 那种"元数据缺失就默认 0.01 导致误拒"的情况。
pub struct StockMatcher;

impl Default for StockMatcher {
    fn default() -> Self {
        Self
    }
}

impl ExecutionMatcher for StockMatcher {
    fn match_order(&self, order: &mut Order, ctx: &MatchContext) -> Option<Event> {
        let validation = ctx.instrument.validation();
        if validation.tick_size {
            let tick_size = ctx.instrument.tick_size();
            if let Some(reason) = validate_tick_size(order, tick_size) {
                return reject_order(order, ctx, reason, "stock");
            }
        }
        // Stock: Check Lot Size for Buy orders (e.g. A-Share 100 shares)
        CommonMatcher::match_order(order, ctx, validation.lot_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        ExecutionPolicyCore, Instrument, OrderSide, OrderStatus, OrderType, PositionEffect,
        PriceBasis, TemporalPolicy, TimeInForce,
    };
    use rust_decimal::Decimal;
    use rust_decimal_macros::dec;

    fn create_order(
        side: OrderSide,
        type_: OrderType,
        price: Option<Decimal>,
        stop: Option<Decimal>,
    ) -> Order {
        let mut order = Order::test_new("1", "AAPL", side, type_, dec!(100));
        order.price = price;
        order.trigger_price = stop;
        order.time_in_force = TimeInForce::Day;
        order.status = OrderStatus::New;
        order
    }

    fn create_instrument() -> Instrument {
        crate::model::instrument::test_support::stock("AAPL")
    }

    fn create_tick(price: Decimal, timestamp: i64) -> crate::model::Tick {
        crate::model::Tick {
            timestamp,
            price,
            volume: dec!(100),
            symbol: "AAPL".to_string(),
            book: Default::default(),
        }
    }

    fn default_policy_core() -> ExecutionPolicyCore {
        ExecutionPolicyCore::default()
    }

    fn tick_ctx<'a>(event: &'a Event, instr: &'a crate::model::Instrument) -> MatchContext<'a> {
        MatchContext {
            event,
            instrument: instr,
            execution_policy_core: default_policy_core(),
            slippage: &crate::execution::slippage::ZeroSlippage,
            volume_limit_pct: Decimal::ZERO,
            volume_used: Decimal::ZERO,
            ignore_volume: false,
            bar_index: 0,
            last_price: None,
            simulated_ticks: false,
            price_limit: None,
            clamp_slippage_to_bar: false,
            round_fill_price: false,
            trade_state_blocked: false,
        }
    }

    #[test]
    fn test_stock_rejects_price_not_aligned_with_tick() {
        let matcher = StockMatcher;
        let mut order = create_order(OrderSide::Buy, OrderType::Limit, Some(dec!(2.8314)), None);
        let instr = create_instrument(); // tick_size = 0.01
        let event = Event::Tick(create_tick(dec!(2.83), 100));
        let ctx = tick_ctx(&event, &instr);
        let result = matcher.match_order(&mut order, &ctx);
        assert!(result.is_some());
        assert_eq!(order.status, OrderStatus::Rejected);
        assert!(order.reject_reason.contains("tick size"));
    }

    #[test]
    fn test_stock_accepts_aligned_price() {
        let matcher = StockMatcher;
        let mut order = create_order(OrderSide::Buy, OrderType::Limit, Some(dec!(2.83)), None);
        let instr = create_instrument();
        let event = Event::Tick(create_tick(dec!(2.83), 100));
        let ctx = tick_ctx(&event, &instr);
        matcher.match_order(&mut order, &ctx);
        assert_ne!(order.status, OrderStatus::Rejected);
    }

    #[test]
    fn test_stock_skips_tick_check_when_disabled() {
        let matcher = StockMatcher;
        let mut order = create_order(OrderSide::Buy, OrderType::Limit, Some(dec!(2.8314)), None);
        let mut instr = create_instrument();
        instr.core.validation.tick_size = false;
        let event = Event::Tick(create_tick(dec!(2.83), 100));
        let ctx = tick_ctx(&event, &instr);
        matcher.match_order(&mut order, &ctx);
        assert_ne!(order.status, OrderStatus::Rejected);
    }

    #[test]
    fn test_stock_tick_validation_follows_instrument_flags() {
        let matcher = StockMatcher;
        let event = Event::Tick(create_tick(dec!(2.83), 100));

        let mut relaxed = create_instrument();
        relaxed.core.validation.tick_size = false;
        let mut order = create_order(OrderSide::Buy, OrderType::Limit, Some(dec!(2.8314)), None);
        let ctx = tick_ctx(&event, &relaxed);
        matcher.match_order(&mut order, &ctx);
        assert_ne!(order.status, OrderStatus::Rejected);

        let strict = create_instrument();
        let mut order2 = create_order(OrderSide::Buy, OrderType::Limit, Some(dec!(2.8314)), None);
        let ctx2 = tick_ctx(&event, &strict);
        matcher.match_order(&mut order2, &ctx2);
        assert_eq!(order2.status, OrderStatus::Rejected);
    }

    #[test]
    fn test_stock_lot_validation_skipped_when_flag_off() {
        let matcher = StockMatcher;
        let mut instr = create_instrument();
        instr.core.validation.lot_size = false;
        let mut order = create_order(OrderSide::Buy, OrderType::Limit, Some(dec!(2.83)), None);
        order.quantity = dec!(50);
        let event = Event::Tick(create_tick(dec!(2.83), 100));
        let ctx = tick_ctx(&event, &instr);
        matcher.match_order(&mut order, &ctx);
        assert_ne!(order.status, OrderStatus::Rejected);
    }

    #[test]
    fn test_open_sell_rejects_quantity_below_lot_size() {
        let matcher = StockMatcher;
        let instr = create_instrument();
        let mut order = create_order(OrderSide::Sell, OrderType::Limit, Some(dec!(2.83)), None);
        order.position_effect = PositionEffect::Open;
        order.quantity = dec!(50);
        let event = Event::Tick(create_tick(dec!(2.83), 100));
        let ctx = tick_ctx(&event, &instr);
        matcher.match_order(&mut order, &ctx);
        assert_eq!(order.status, OrderStatus::Rejected);
        assert!(order.reject_reason.contains("multiple of lot size"));
    }

    #[test]
    fn test_open_sell_accepts_aligned_quantity() {
        let matcher = StockMatcher;
        let instr = create_instrument();
        let mut order = create_order(OrderSide::Sell, OrderType::Limit, Some(dec!(2.83)), None);
        order.position_effect = PositionEffect::Open;
        order.quantity = dec!(100);
        let event = Event::Tick(create_tick(dec!(2.83), 100));
        let ctx = tick_ctx(&event, &instr);
        matcher.match_order(&mut order, &ctx);
        assert_ne!(order.status, OrderStatus::Rejected);
    }

    #[test]
    fn test_reducing_sell_skips_quantity_rule() {
        let matcher = StockMatcher;
        let instr = create_instrument();
        for effect in [PositionEffect::Auto, PositionEffect::Close] {
            let mut order =
                create_order(OrderSide::Sell, OrderType::Limit, Some(dec!(2.83)), None);
            order.position_effect = effect;
            order.quantity = dec!(50);
            let event = Event::Tick(create_tick(dec!(2.83), 100));
            let ctx = tick_ctx(&event, &instr);
            matcher.match_order(&mut order, &ctx);
            assert_ne!(order.status, OrderStatus::Rejected);
        }
    }

    #[test]
    fn test_open_sell_rejects_below_explicit_min_quantity() {
        let matcher = StockMatcher;
        let mut instr = create_instrument();
        instr.core.min_quantity = Some(dec!(200));
        instr.core.quantity_step = Some(dec!(1));
        let mut order = create_order(OrderSide::Sell, OrderType::Limit, Some(dec!(2.83)), None);
        order.position_effect = PositionEffect::Open;
        order.quantity = dec!(100);
        let event = Event::Tick(create_tick(dec!(2.83), 100));
        let ctx = tick_ctx(&event, &instr);
        matcher.match_order(&mut order, &ctx);
        assert_eq!(order.status, OrderStatus::Rejected);
        assert!(order.reject_reason.contains("below minimum quantity"));
    }

    #[test]
    fn test_buy_stop_in_bar() {
        let matcher = StockMatcher;
        let mut order = create_order(OrderSide::Buy, OrderType::StopMarket, None, Some(dec!(105)));
        let instr = create_instrument();

        let bar = crate::model::Bar {
            timestamp: 100,
            symbol: "AAPL".to_string(),
            open: dec!(100),
            high: dec!(110),
            low: dec!(90),
            close: dec!(108),
            volume: dec!(1000),
            extra: Default::default(),
            freq: None,
            interval_start: None,
        };

        let event = Event::Bar(bar);
        let ctx = MatchContext {
            event: &event,
            instrument: &instr,
            execution_policy_core: default_policy_core(),
            slippage: &crate::execution::slippage::ZeroSlippage,
            volume_limit_pct: Decimal::ZERO,
            volume_used: Decimal::ZERO,
            ignore_volume: false,
            bar_index: 0,
            last_price: None,
            simulated_ticks: false,
            price_limit: None,
            clamp_slippage_to_bar: false,
            round_fill_price: false,
            trade_state_blocked: false,
        };
        let res = matcher.match_order(&mut order, &ctx);

        assert!(res.is_some());
        if let Some(Event::ExecutionReport(o, Some(t))) = res {
            assert_eq!(o.status, OrderStatus::Filled);
            assert_eq!(t.price, dec!(105)); // Executed at Trigger
        } else {
            panic!("Unexpected result");
        }
    }

    #[test]
    fn test_buy_limit_check_low() {
        let matcher = StockMatcher;
        let mut order = create_order(OrderSide::Buy, OrderType::Limit, Some(dec!(90)), None);
        let instr = create_instrument();

        // Bar Low is 95. Limit is 90. Should NOT fill.
        let bar = crate::model::Bar {
            timestamp: 100,
            symbol: "AAPL".to_string(),
            open: dec!(100),
            high: dec!(110),
            low: dec!(95),
            close: dec!(98),
            volume: dec!(1000),
            extra: Default::default(),
            freq: None,
            interval_start: None,
        };

        let event = Event::Bar(bar);
        let ctx = MatchContext {
            event: &event,
            instrument: &instr,
            execution_policy_core: default_policy_core(),
            slippage: &crate::execution::slippage::ZeroSlippage,
            volume_limit_pct: Decimal::ZERO,
            volume_used: Decimal::ZERO,
            ignore_volume: false,
            bar_index: 0,
            last_price: None,
            simulated_ticks: false,
            price_limit: None,
            clamp_slippage_to_bar: false,
            round_fill_price: false,
            trade_state_blocked: false,
        };
        let res = matcher.match_order(&mut order, &ctx);

        assert!(res.is_none());
    }

    #[test]
    fn test_sell_limit_uses_open_price_improvement_under_open_policy() {
        let matcher = StockMatcher;
        let mut order = create_order(OrderSide::Sell, OrderType::Limit, Some(dec!(108)), None);
        let instr = create_instrument();

        let bar = crate::model::Bar {
            timestamp: 100,
            symbol: "AAPL".to_string(),
            open: dec!(110),
            high: dec!(112),
            low: dec!(105),
            close: dec!(107),
            volume: dec!(1000),
            extra: Default::default(),
            freq: None,
            interval_start: None,
        };

        let event = Event::Bar(bar);
        let ctx = MatchContext {
            event: &event,
            instrument: &instr,
            execution_policy_core: default_policy_core(),
            slippage: &crate::execution::slippage::ZeroSlippage,
            volume_limit_pct: Decimal::ZERO,
            volume_used: Decimal::ZERO,
            ignore_volume: false,
            bar_index: 0,
            last_price: None,
            simulated_ticks: false,
            price_limit: None,
            clamp_slippage_to_bar: false,
            round_fill_price: false,
            trade_state_blocked: false,
        };
        let res = matcher.match_order(&mut order, &ctx);

        if let Some(Event::ExecutionReport(o, Some(t))) = res {
            assert_eq!(o.status, OrderStatus::Filled);
            assert_eq!(t.price, dec!(110));
        } else {
            panic!("Unexpected result");
        }
    }

    #[test]
    fn test_sell_limit_does_not_use_open_price_improvement_under_close_policy() {
        let matcher = StockMatcher;
        let mut order = create_order(OrderSide::Sell, OrderType::Limit, Some(dec!(108)), None);
        let instr = create_instrument();

        let bar = crate::model::Bar {
            timestamp: 100,
            symbol: "AAPL".to_string(),
            open: dec!(110),
            high: dec!(112),
            low: dec!(105),
            close: dec!(107),
            volume: dec!(1000),
            extra: Default::default(),
            freq: None,
            interval_start: None,
        };

        let event = Event::Bar(bar);
        let ctx = MatchContext {
            event: &event,
            instrument: &instr,
            execution_policy_core: ExecutionPolicyCore {
                price_basis: PriceBasis::Close,
                bar_offset: 0,
                temporal: TemporalPolicy::NextEvent,
            },
            slippage: &crate::execution::slippage::ZeroSlippage,
            volume_limit_pct: Decimal::ZERO,
            volume_used: Decimal::ZERO,
            ignore_volume: false,
            bar_index: 0,
            last_price: None,
            simulated_ticks: false,
            price_limit: None,
            clamp_slippage_to_bar: false,
            round_fill_price: false,
            trade_state_blocked: false,
        };
        let res = matcher.match_order(&mut order, &ctx);

        if let Some(Event::ExecutionReport(o, Some(t))) = res {
            assert_eq!(o.status, OrderStatus::Filled);
            assert_eq!(t.price, dec!(108));
        } else {
            panic!("Unexpected result");
        }
    }

    #[test]
    fn test_sell_stop_trail_updates_and_triggers_on_bar() {
        let matcher = StockMatcher;
        let mut order = create_order(OrderSide::Sell, OrderType::StopTrail, None, Some(dec!(95)));
        order.trail_offset = Some(dec!(5));
        let instr = create_instrument();

        let first_bar = crate::model::Bar {
            timestamp: 100,
            symbol: "AAPL".to_string(),
            open: dec!(108),
            high: dec!(110),
            low: dec!(106),
            close: dec!(109),
            volume: dec!(1000),
            extra: Default::default(),
            freq: None,
            interval_start: None,
        };
        let first_event = Event::Bar(first_bar);
        let first_ctx = MatchContext {
            event: &first_event,
            instrument: &instr,
            execution_policy_core: default_policy_core(),
            slippage: &crate::execution::slippage::ZeroSlippage,
            volume_limit_pct: Decimal::ZERO,
            volume_used: Decimal::ZERO,
            ignore_volume: false,
            bar_index: 0,
            last_price: None,
            simulated_ticks: false,
            price_limit: None,
            clamp_slippage_to_bar: false,
            round_fill_price: false,
            trade_state_blocked: false,
        };
        let first_res = matcher.match_order(&mut order, &first_ctx);
        assert!(first_res.is_none());
        assert_eq!(order.trail_reference_price, Some(dec!(110)));
        assert_eq!(order.trigger_price, Some(dec!(105)));

        let second_bar = crate::model::Bar {
            timestamp: 200,
            symbol: "AAPL".to_string(),
            open: dec!(110),
            high: dec!(111),
            low: dec!(106),
            close: dec!(107),
            volume: dec!(1000),
            extra: Default::default(),
            freq: None,
            interval_start: None,
        };
        let second_event = Event::Bar(second_bar);
        let second_ctx = MatchContext {
            event: &second_event,
            instrument: &instr,
            execution_policy_core: default_policy_core(),
            slippage: &crate::execution::slippage::ZeroSlippage,
            volume_limit_pct: Decimal::ZERO,
            volume_used: Decimal::ZERO,
            ignore_volume: false,
            bar_index: 1,
            last_price: None,
            simulated_ticks: false,
            price_limit: None,
            clamp_slippage_to_bar: false,
            round_fill_price: false,
            trade_state_blocked: false,
        };
        let second_res = matcher.match_order(&mut order, &second_ctx);
        assert!(second_res.is_some());
        if let Some(Event::ExecutionReport(o, Some(t))) = second_res {
            assert_eq!(o.status, OrderStatus::Filled);
            assert_eq!(t.price, dec!(106));
        } else {
            panic!("Unexpected result");
        }
    }

    #[test]
    fn test_buy_stop_trail_limit_updates_and_triggers_on_tick() {
        let matcher = StockMatcher;
        let mut order = create_order(
            OrderSide::Buy,
            OrderType::StopTrailLimit,
            Some(dec!(101)),
            None,
        );
        order.trail_offset = Some(dec!(2));
        let instr = create_instrument();

        let first_tick_event = Event::Tick(create_tick(dec!(100), 100));
        let first_ctx = MatchContext {
            event: &first_tick_event,
            instrument: &instr,
            execution_policy_core: default_policy_core(),
            slippage: &crate::execution::slippage::ZeroSlippage,
            volume_limit_pct: Decimal::ZERO,
            volume_used: Decimal::ZERO,
            ignore_volume: false,
            bar_index: 0,
            last_price: None,
            simulated_ticks: false,
            price_limit: None,
            clamp_slippage_to_bar: false,
            round_fill_price: false,
            trade_state_blocked: false,
        };
        let first_res = matcher.match_order(&mut order, &first_ctx);
        assert!(first_res.is_none());
        assert_eq!(order.trail_reference_price, Some(dec!(100)));
        assert_eq!(order.trigger_price, Some(dec!(102)));

        let second_tick_event = Event::Tick(create_tick(dec!(98), 200));
        let second_ctx = MatchContext {
            event: &second_tick_event,
            instrument: &instr,
            execution_policy_core: default_policy_core(),
            slippage: &crate::execution::slippage::ZeroSlippage,
            volume_limit_pct: Decimal::ZERO,
            volume_used: Decimal::ZERO,
            ignore_volume: false,
            bar_index: 1,
            last_price: None,
            simulated_ticks: false,
            price_limit: None,
            clamp_slippage_to_bar: false,
            round_fill_price: false,
            trade_state_blocked: false,
        };
        let second_res = matcher.match_order(&mut order, &second_ctx);
        assert!(second_res.is_none());
        assert_eq!(order.trail_reference_price, Some(dec!(98)));
        assert_eq!(order.trigger_price, Some(dec!(100)));

        let third_tick_event = Event::Tick(create_tick(dec!(100), 300));
        let third_ctx = MatchContext {
            event: &third_tick_event,
            instrument: &instr,
            execution_policy_core: default_policy_core(),
            slippage: &crate::execution::slippage::ZeroSlippage,
            volume_limit_pct: Decimal::ZERO,
            volume_used: Decimal::ZERO,
            ignore_volume: false,
            bar_index: 2,
            last_price: None,
            simulated_ticks: false,
            price_limit: None,
            clamp_slippage_to_bar: false,
            round_fill_price: false,
            trade_state_blocked: false,
        };
        let third_res = matcher.match_order(&mut order, &third_ctx);
        assert!(third_res.is_some());
        if let Some(Event::ExecutionReport(o, Some(t))) = third_res {
            assert_eq!(o.status, OrderStatus::Filled);
            assert_eq!(o.order_type, OrderType::Limit);
            assert_eq!(t.price, dec!(100));
        } else {
            panic!("Unexpected result");
        }
    }

    fn bar_event(volume: Decimal) -> Event {
        Event::Bar(crate::model::Bar {
            timestamp: 100,
            symbol: "AAPL".to_string(),
            open: dec!(10.0),
            high: dec!(10.2),
            low: dec!(9.8),
            close: dec!(10.0),
            volume,
            extra: Default::default(),
            freq: None,
            interval_start: None,
        })
    }

    #[test]
    fn test_volume_limit_caps_fill_to_whole_lots() {
        // 0.2499 * 10000 = 2499 股, 按 lot_size=100 向下取整为 2400 (#409)
        let matcher = StockMatcher;
        let mut order = create_order(OrderSide::Buy, OrderType::Limit, Some(dec!(10.5)), None);
        order.quantity = dec!(3000);
        let instr = create_instrument();
        let event = bar_event(dec!(10000));
        let mut ctx = tick_ctx(&event, &instr);
        ctx.volume_limit_pct = dec!(0.2499);
        let report = matcher.match_order(&mut order, &ctx);
        assert!(report.is_some());
        assert_eq!(order.filled_quantity, dec!(2400));
        assert_eq!(order.status, OrderStatus::PartiallyFilled);
    }

    #[test]
    fn test_volume_limit_below_one_lot_fills_nothing() {
        // 0.25 * 300 = 75 股, 不足一手: 本根不成交, 订单继续挂着
        let matcher = StockMatcher;
        let mut order = create_order(OrderSide::Buy, OrderType::Limit, Some(dec!(10.5)), None);
        order.quantity = dec!(1000);
        let instr = create_instrument();
        let event = bar_event(dec!(300));
        let mut ctx = tick_ctx(&event, &instr);
        ctx.volume_limit_pct = dec!(0.25);
        let report = matcher.match_order(&mut order, &ctx);
        assert!(report.is_none());
        assert_eq!(order.filled_quantity, Decimal::ZERO);
        // 订单仍挂着, 状态不变(未成交也未撤销)
        assert_eq!(order.status, OrderStatus::New);
    }

    #[test]
    fn test_volume_limit_odd_lot_remainder_fills_in_one_piece() {
        // 剩余 50 股(零股) <= 截断上限 0.25 * 300 = 75, 整笔一次成交; 不能因为
        // 75 向下取整到 0 手而卡住(#409)
        let matcher = StockMatcher;
        let mut order = create_order(OrderSide::Sell, OrderType::Limit, Some(dec!(9.5)), None);
        order.quantity = dec!(50);
        let instr = create_instrument();
        let event = bar_event(dec!(300));
        let mut ctx = tick_ctx(&event, &instr);
        ctx.volume_limit_pct = dec!(0.25);
        let report = matcher.match_order(&mut order, &ctx);
        assert!(report.is_some());
        assert_eq!(order.filled_quantity, dec!(50));
        assert_eq!(order.status, OrderStatus::Filled);
    }

    /// 限价买 `quantity` 股、成交量 10000、比例 0.25(整根上限 2500)下撮合一次。
    fn match_with_limit(
        quantity: Decimal,
        time_in_force: TimeInForce,
        volume_used: Decimal,
    ) -> (Order, Option<Event>) {
        let matcher = StockMatcher;
        let mut order = create_order(OrderSide::Buy, OrderType::Limit, Some(dec!(10.5)), None);
        order.quantity = quantity;
        order.time_in_force = time_in_force;
        let instr = create_instrument();
        let event = bar_event(dec!(10000));
        let mut ctx = tick_ctx(&event, &instr);
        ctx.volume_limit_pct = dec!(0.25);
        ctx.volume_used = volume_used;
        let report = matcher.match_order(&mut order, &ctx);
        (order, report)
    }

    #[test]
    fn test_volume_limit_subtracts_volume_used_by_earlier_orders() {
        // 整根上限 2500, 先撮合的委托已用 1500: 本笔最多成交 1000
        let (order, report) = match_with_limit(dec!(2000), TimeInForce::GTC, dec!(1500));
        assert!(report.is_some());
        assert_eq!(order.filled_quantity, dec!(1000));
        assert_eq!(order.status, OrderStatus::PartiallyFilled);
        // 上限已用完: 本根不成交, 继续挂着
        let (order, report) = match_with_limit(dec!(2000), TimeInForce::GTC, dec!(2500));
        assert!(report.is_none());
        assert_eq!(order.status, OrderStatus::New);
        // 已用量超过上限(成交时缩量前记多了也不会出负数)
        let (order, report) = match_with_limit(dec!(2000), TimeInForce::GTC, dec!(9999));
        assert!(report.is_none());
        assert_eq!(order.filled_quantity, Decimal::ZERO);
    }

    #[test]
    fn test_fok_does_not_fill_partially() {
        // FOK 3000 股、上限 2500: 一股不成交, 整笔撤销
        let (order, report) = match_with_limit(dec!(3000), TimeInForce::FOK, Decimal::ZERO);
        assert!(matches!(report, Some(Event::ExecutionReport(_, None))));
        assert_eq!(order.status, OrderStatus::Cancelled);
        assert_eq!(order.filled_quantity, Decimal::ZERO);
        // 成交得完则正常成交
        let (order, report) = match_with_limit(dec!(2500), TimeInForce::FOK, Decimal::ZERO);
        assert!(matches!(report, Some(Event::ExecutionReport(_, Some(_)))));
        assert_eq!(order.status, OrderStatus::Filled);
    }

    #[test]
    fn test_ioc_fills_available_volume_and_cancels_remainder() {
        // IOC 3000 股、上限 2500: 成交 2500, 剩余随这笔成交一起撤销
        let (order, report) = match_with_limit(dec!(3000), TimeInForce::IOC, Decimal::ZERO);
        let Some(Event::ExecutionReport(_, Some(trade))) = report else {
            panic!("应带成交回报");
        };
        assert_eq!(trade.quantity, dec!(2500));
        assert_eq!(order.filled_quantity, dec!(2500));
        assert_eq!(order.status, OrderStatus::Cancelled);
        // 成交得完则状态为已成交
        let (order, _) = match_with_limit(dec!(2000), TimeInForce::IOC, Decimal::ZERO);
        assert_eq!(order.status, OrderStatus::Filled);
    }

    #[test]
    fn test_volume_limit_below_one_lot_cancels_ioc() {
        // 截断上限取整为 0 手时, IOC 当根撤销, 不能继续挂着
        let matcher = StockMatcher;
        let mut order = create_order(OrderSide::Buy, OrderType::Limit, Some(dec!(10.5)), None);
        order.quantity = dec!(1000);
        order.time_in_force = TimeInForce::IOC;
        let instr = create_instrument();
        let event = bar_event(dec!(300));
        let mut ctx = tick_ctx(&event, &instr);
        ctx.volume_limit_pct = dec!(0.25);
        let report = matcher.match_order(&mut order, &ctx);
        assert!(matches!(report, Some(Event::ExecutionReport(_, None))));
        assert_eq!(order.status, OrderStatus::Cancelled);
        assert_eq!(order.filled_quantity, Decimal::ZERO);
    }

    // --- 涨跌停撮合拦截(#504) ---

    use crate::execution::matcher::{PriceLimitMode, PriceLimitSpec};
    use crate::execution::slippage::{FixedSlippage, PercentSlippage};

    fn price_bar(open: Decimal, high: Decimal, low: Decimal, close: Decimal) -> Event {
        Event::Bar(crate::model::Bar {
            timestamp: 100,
            symbol: "AAPL".to_string(),
            open,
            high,
            low,
            close,
            volume: dec!(1000),
            extra: Default::default(),
            freq: None,
            interval_start: None,
        })
    }

    /// 按收盘价成交的撮合上下文(`PriceBasis::Close`, 与下一事件撮合一致),
    /// 便于把"成交价"直接写成 bar.close。
    fn close_ctx<'a>(
        event: &'a Event,
        instr: &'a crate::model::Instrument,
        spec: Option<PriceLimitSpec>,
    ) -> MatchContext<'a> {
        let mut ctx = tick_ctx(event, instr);
        ctx.execution_policy_core = ExecutionPolicyCore {
            price_basis: PriceBasis::Close,
            bar_offset: 0,
            temporal: TemporalPolicy::NextEvent,
        };
        ctx.price_limit = spec;
        ctx
    }

    fn strict_limits(up: Decimal, down: Decimal) -> Option<PriceLimitSpec> {
        Some(PriceLimitSpec {
            mode: PriceLimitMode::Strict,
            limit_up: Some(up),
            limit_down: Some(down),
        })
    }

    fn one_word_limits(up: Decimal, down: Decimal) -> Option<PriceLimitSpec> {
        Some(PriceLimitSpec {
            mode: PriceLimitMode::OneWord,
            limit_up: Some(up),
            limit_down: Some(down),
        })
    }

    fn market_order(side: OrderSide) -> Order {
        create_order(side, OrderType::Market, None, None)
    }

    #[test]
    fn test_strict_mode_blocks_buy_at_limit_up() {
        // 收盘价贴涨停: 买单不成交, 订单保留(不拒单)
        let matcher = StockMatcher;
        let mut order = market_order(OrderSide::Buy);
        let instr = create_instrument();
        let event = price_bar(dec!(109), dec!(110), dec!(108), dec!(110));
        let ctx = close_ctx(&event, &instr, strict_limits(dec!(110), dec!(99)));
        let res = matcher.match_order(&mut order, &ctx);
        assert!(res.is_none());
        assert_eq!(order.status, OrderStatus::New);
        assert_eq!(order.filled_quantity, Decimal::ZERO);
    }

    #[test]
    fn test_strict_mode_blocks_sell_at_limit_down() {
        let matcher = StockMatcher;
        let mut order = market_order(OrderSide::Sell);
        let instr = create_instrument();
        let event = price_bar(dec!(91), dec!(92), dec!(90), dec!(90));
        let ctx = close_ctx(&event, &instr, strict_limits(dec!(101), dec!(90)));
        let res = matcher.match_order(&mut order, &ctx);
        assert!(res.is_none());
        assert_eq!(order.status, OrderStatus::New);
    }

    #[test]
    fn test_strict_mode_allows_fill_away_from_limit() {
        // 盘中最高价摸过涨停但收盘价低于板: 按收盘价成交, 不拦
        let matcher = StockMatcher;
        let mut order = market_order(OrderSide::Buy);
        let instr = create_instrument();
        let event = price_bar(dec!(108), dec!(110), dec!(107), dec!(109));
        let ctx = close_ctx(&event, &instr, strict_limits(dec!(110), dec!(99)));
        let res = matcher.match_order(&mut order, &ctx);
        let Some(Event::ExecutionReport(o, Some(t))) = res else {
            panic!("远离涨停价应可成交");
        };
        assert_eq!(o.status, OrderStatus::Filled);
        assert_eq!(t.price, dec!(109));
    }

    #[test]
    fn test_strict_mode_ignores_missing_limit_side() {
        // 数据没有涨停价(缺列): 该方向不拦
        let matcher = StockMatcher;
        let mut order = market_order(OrderSide::Buy);
        let instr = create_instrument();
        let event = price_bar(dec!(109), dec!(110), dec!(108), dec!(110));
        let spec = Some(PriceLimitSpec {
            mode: PriceLimitMode::Strict,
            limit_up: None,
            limit_down: Some(dec!(99)),
        });
        let ctx = close_ctx(&event, &instr, spec);
        let res = matcher.match_order(&mut order, &ctx);
        assert!(matches!(res, Some(Event::ExecutionReport(_, Some(_)))));
    }

    #[test]
    fn test_one_word_mode_blocks_buy_on_one_word_limit_up_bar() {
        // 一字板: 开盘/最高/最低/收盘全在涨停
        let matcher = StockMatcher;
        let mut order = market_order(OrderSide::Buy);
        let instr = create_instrument();
        let event = price_bar(dec!(110), dec!(110), dec!(110), dec!(110));
        let ctx = close_ctx(&event, &instr, one_word_limits(dec!(110), dec!(99)));
        let res = matcher.match_order(&mut order, &ctx);
        assert!(res.is_none());
        assert_eq!(order.status, OrderStatus::New);
    }

    #[test]
    fn test_one_word_mode_allows_buy_when_bar_leaves_board() {
        // 盘中打开过板(最低价 108): 一字板口径放行, 与 strict 相反
        let matcher = StockMatcher;
        let mut order = market_order(OrderSide::Buy);
        let instr = create_instrument();
        let event = price_bar(dec!(110), dec!(110), dec!(108), dec!(110));
        let ctx = close_ctx(&event, &instr, one_word_limits(dec!(110), dec!(99)));
        let res = matcher.match_order(&mut order, &ctx);
        assert!(matches!(res, Some(Event::ExecutionReport(_, Some(_)))));
    }

    #[test]
    fn test_one_word_mode_blocks_sell_on_one_word_limit_down_bar() {
        let matcher = StockMatcher;
        let mut order = market_order(OrderSide::Sell);
        let instr = create_instrument();
        let event = price_bar(dec!(90), dec!(90), dec!(90), dec!(90));
        let ctx = close_ctx(&event, &instr, one_word_limits(dec!(101), dec!(90)));
        let res = matcher.match_order(&mut order, &ctx);
        assert!(res.is_none());
        assert_eq!(order.status, OrderStatus::New);
    }

    #[test]
    fn test_slippage_is_clamped_to_limit_up() {
        // 1% 百分比滑点把 109.5 推到 110.595: 钳制回涨停 110 成交
        let matcher = StockMatcher;
        let mut order = market_order(OrderSide::Buy);
        let instr = create_instrument();
        let event = price_bar(dec!(109.5), dec!(110), dec!(108), dec!(109.5));
        let mut ctx = close_ctx(&event, &instr, one_word_limits(dec!(110), dec!(99)));
        let slippage = PercentSlippage { rate: dec!(0.01) };
        ctx.slippage = &slippage;
        let res = matcher.match_order(&mut order, &ctx);
        let Some(Event::ExecutionReport(_, Some(t))) = res else {
            panic!("一字板以外的 bar 应可成交");
        };
        assert_eq!(t.price, dec!(110));
    }

    #[test]
    fn test_sell_slippage_is_floored_at_one_tick() {
        // 固定价差 1 元作用在 0.5 元的卖单上: 不出现 0 或负价, 下限为 1 个最小变动价位
        let matcher = StockMatcher;
        let mut order = market_order(OrderSide::Sell);
        let instr = create_instrument();
        let event = price_bar(dec!(0.5), dec!(0.5), dec!(0.5), dec!(0.5));
        let mut ctx = close_ctx(&event, &instr, None);
        let slippage = FixedSlippage { delta: dec!(1) };
        ctx.slippage = &slippage;
        let res = matcher.match_order(&mut order, &ctx);
        let Some(Event::ExecutionReport(_, Some(t))) = res else {
            panic!("卖单应成交");
        };
        assert_eq!(t.price, dec!(0.01));
    }

    #[test]
    fn test_sell_floor_never_raises_price_above_base() {
        // 成交基准价本身低于 1 跳(0.005 < 0.01)时, 下限取基准价, 不把卖价抬高
        let matcher = StockMatcher;
        let mut order = market_order(OrderSide::Sell);
        let instr = create_instrument();
        let event = price_bar(dec!(0.005), dec!(0.005), dec!(0.005), dec!(0.005));
        let mut ctx = close_ctx(&event, &instr, None);
        let slippage = FixedSlippage { delta: dec!(1) };
        ctx.slippage = &slippage;
        let res = matcher.match_order(&mut order, &ctx);
        let Some(Event::ExecutionReport(_, Some(t))) = res else {
            panic!("卖单应成交");
        };
        assert_eq!(t.price, dec!(0.005));
    }

    #[test]
    fn test_strict_mode_blocks_when_slippage_crosses_limit_up() {
        // 滑点把成交价推到板上, strict 口径按触板拦下
        let matcher = StockMatcher;
        let mut order = market_order(OrderSide::Buy);
        let instr = create_instrument();
        let event = price_bar(dec!(109.5), dec!(110), dec!(108), dec!(109.5));
        let mut ctx = close_ctx(&event, &instr, strict_limits(dec!(110), dec!(99)));
        let slippage = PercentSlippage { rate: dec!(0.01) };
        ctx.slippage = &slippage;
        let res = matcher.match_order(&mut order, &ctx);
        assert!(res.is_none());
    }

    #[test]
    fn test_price_limit_does_not_apply_to_tick_events() {
        // 涨跌停信息只随 bar 提供, tick 撮合不拦
        let matcher = StockMatcher;
        let mut order = market_order(OrderSide::Buy);
        let instr = create_instrument();
        let event = Event::Tick(create_tick(dec!(110), 100));
        let mut ctx = tick_ctx(&event, &instr);
        ctx.price_limit = strict_limits(dec!(110), dec!(99));
        let res = matcher.match_order(&mut order, &ctx);
        assert!(matches!(res, Some(Event::ExecutionReport(_, Some(_)))));
    }

    #[test]
    fn test_blocked_by_price_limit_cancels_ioc() {
        // 被板拦住时 IOC 当根撤销, 不留下挂单
        let matcher = StockMatcher;
        let mut order = market_order(OrderSide::Buy);
        order.time_in_force = TimeInForce::IOC;
        let instr = create_instrument();
        let event = price_bar(dec!(110), dec!(110), dec!(109), dec!(110));
        let ctx = close_ctx(&event, &instr, strict_limits(dec!(110), dec!(99)));
        let res = matcher.match_order(&mut order, &ctx);
        assert!(matches!(res, Some(Event::ExecutionReport(_, None))));
        assert_eq!(order.status, OrderStatus::Cancelled);
    }
}
