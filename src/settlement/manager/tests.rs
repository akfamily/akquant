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
            round_fill_price: None,
            volume_limit_pct: None,
        },
        kind: InstrumentKind::Stock { expiry_date: None },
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
            round_fill_price: None,
            volume_limit_pct: None,
        },
        kind: InstrumentKind::Option {
            option_margin_model: crate::model::OptionMarginModel::ChinaSingleLeg,
            option_type,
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
                round_fill_price: None,
                volume_limit_pct: None,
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
                round_fill_price: None,
                volume_limit_pct: None,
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
