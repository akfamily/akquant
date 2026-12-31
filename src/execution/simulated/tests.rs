use super::*;
use crate::model::{
    AssetType, Bar, ExecutionPolicyCore, Instrument, PriceBasis, TemporalPolicy, TimeInForce,
};
use std::collections::HashMap;

fn create_test_instruments() -> HashMap<String, Instrument> {
    let mut map = HashMap::new();
    map.insert(
        "AAPL".to_string(),
        crate::model::instrument::test_support::stock("AAPL"),
    );
    map
}

fn create_two_stock_instruments() -> HashMap<String, Instrument> {
    let mut map = create_test_instruments();
    map.insert(
        "MSFT".to_string(),
        crate::model::instrument::test_support::stock("MSFT"),
    );
    map
}

fn create_test_order(
    symbol: &str,
    side: crate::model::OrderSide,
    order_type: crate::model::OrderType,
    quantity: Decimal,
    price: Option<Decimal>,
) -> Order {
    use uuid::Uuid;
    let mut order = Order::test_new(
        &Uuid::new_v4().to_string(),
        symbol,
        side,
        order_type,
        quantity,
    );
    order.price = price;
    order.time_in_force = TimeInForce::Day;
    order.status = OrderStatus::New;
    order
}

fn create_test_bar(
    symbol: &str,
    open: Decimal,
    high: Decimal,
    low: Decimal,
    close: Decimal,
) -> Bar {
    Bar {
        symbol: symbol.to_string(),
        timestamp: 1000,
        open,
        high,
        low,
        close,
        volume: Decimal::from(1000),
        extra: BarExtra::default(),
        freq: None,
        interval_start: None,
    }
}

#[test]
fn test_execution_market_order() {
    let mut sim = SimulatedExecutionClient::new();
    let instruments = create_test_instruments();
    let order = create_test_order(
        "AAPL",
        crate::model::OrderSide::Buy,
        crate::model::OrderType::Market,
        Decimal::from(100),
        None,
    );
    sim.on_order(order);

    let bar = create_test_bar(
        "AAPL",
        Decimal::from(100),
        Decimal::from(105),
        Decimal::from(95),
        Decimal::from(102),
    );
    let event = Event::Bar(bar);

    let portfolio = crate::portfolio::Portfolio {
        cash: Decimal::from(100000),
        positions: HashMap::new().into(),
        available_positions: HashMap::new().into(),
    };
    let last_prices = HashMap::new();
    let risk_manager = crate::risk::RiskManager::new();
    let trade_tracker = crate::analysis::TradeTracker::new();

    let china_config = crate::market::ChinaMarketConfig {
        stock: Some(crate::market::stock::StockConfig::default()),
        option: Some(crate::market::option::OptionConfig::default()),
        ..Default::default()
    };
    let market_config = crate::market::MarketConfig::China(china_config);

    let market_model = market_config.create_model();

    let ctx = crate::context::EngineContext {
        instruments: &instruments,
        portfolio: &portfolio,
        last_prices: &last_prices,
        trade_tracker: &trade_tracker,
        market_model: market_model.as_ref(),
        execution_policy_core: ExecutionPolicyCore::default(),
        bar_index: 0,
        current_time: 0,
        session: TradingSession::Continuous,
        active_orders: &[],
        risk_config: &risk_manager.config,
        timezone_name: None,
        timezone_offset: 0,
        trading_day: None,
        sessions: crate::context::SessionView::continuous(),
    };

    let events = sim.on_event(&event, &ctx);

    let trades: Vec<crate::model::Trade> = events
        .iter()
        .filter_map(|e| {
            if let Event::ExecutionReport(_, Some(trade)) = e {
                Some(trade.clone())
            } else {
                None
            }
        })
        .collect();

    assert_eq!(trades.len(), 1);
    assert_eq!(trades[0].price, Decimal::from(100)); // Open price

    let _last_order = events
        .iter()
        .filter_map(|e| {
            if let Event::ExecutionReport(o, _) = e {
                Some(o)
            } else {
                None
            }
        })
        .next_back()
        .unwrap();
}

#[test]
fn test_execution_market_order_next_close() {
    let mut sim = SimulatedExecutionClient::new();
    let instruments = create_test_instruments();
    let order = create_test_order(
        "AAPL",
        crate::model::OrderSide::Buy,
        crate::model::OrderType::Market,
        Decimal::from(100),
        None,
    );
    sim.on_order(order);

    let bar = create_test_bar(
        "AAPL",
        Decimal::from(100),
        Decimal::from(105),
        Decimal::from(95),
        Decimal::from(102),
    );
    let event = Event::Bar(bar);

    let portfolio = crate::portfolio::Portfolio {
        cash: Decimal::from(100000),
        positions: HashMap::new().into(),
        available_positions: HashMap::new().into(),
    };
    let last_prices = HashMap::new();
    let risk_manager = crate::risk::RiskManager::new();
    let trade_tracker = crate::analysis::TradeTracker::new();

    let china_config = crate::market::ChinaMarketConfig {
        stock: Some(crate::market::stock::StockConfig::default()),
        option: Some(crate::market::option::OptionConfig::default()),
        ..Default::default()
    };
    let market_config = crate::market::MarketConfig::China(china_config);
    let market_model = market_config.create_model();

    let ctx = crate::context::EngineContext {
        instruments: &instruments,
        portfolio: &portfolio,
        last_prices: &last_prices,
        trade_tracker: &trade_tracker,
        market_model: market_model.as_ref(),
        execution_policy_core: ExecutionPolicyCore {
            price_basis: PriceBasis::Close,
            bar_offset: 1,
            temporal: TemporalPolicy::SameCycle,
        },
        bar_index: 0,
        current_time: 0,
        session: TradingSession::Continuous,
        active_orders: &[],
        risk_config: &risk_manager.config,
        timezone_name: None,
        timezone_offset: 0,
        trading_day: None,
        sessions: crate::context::SessionView::continuous(),
    };

    let events = sim.on_event(&event, &ctx);
    let trades: Vec<crate::model::Trade> = events
        .iter()
        .filter_map(|e| {
            if let Event::ExecutionReport(_, Some(trade)) = e {
                Some(trade.clone())
            } else {
                None
            }
        })
        .collect();

    assert_eq!(trades.len(), 1);
    assert_eq!(trades[0].price, Decimal::from(102));
}

#[test]
fn test_execution_limit_buy() {
    let mut sim = SimulatedExecutionClient::new();
    let instruments = create_test_instruments();
    // Buy Limit @ 99.0
    let order = create_test_order(
        "AAPL",
        crate::model::OrderSide::Buy,
        crate::model::OrderType::Limit,
        Decimal::from(100),
        Some(Decimal::from(99)),
    );
    sim.on_order(order);

    let bar = create_test_bar(
        "AAPL",
        Decimal::from(100),
        Decimal::from(105),
        Decimal::from(95),
        Decimal::from(102),
    );
    let event = Event::Bar(bar);

    let portfolio = crate::portfolio::Portfolio {
        cash: Decimal::from(100000),
        positions: HashMap::new().into(),
        available_positions: HashMap::new().into(),
    };
    let last_prices = HashMap::new();
    let risk_manager = crate::risk::RiskManager::new();
    let trade_tracker = crate::analysis::TradeTracker::new();

    let china_config = crate::market::ChinaMarketConfig {
        stock: Some(crate::market::stock::StockConfig::default()),
        option: Some(crate::market::option::OptionConfig::default()),
        ..Default::default()
    };
    let market_config = crate::market::MarketConfig::China(china_config);

    let market_model = market_config.create_model();

    let ctx = crate::context::EngineContext {
        instruments: &instruments,
        portfolio: &portfolio,
        last_prices: &last_prices,
        trade_tracker: &trade_tracker,
        market_model: market_model.as_ref(),
        execution_policy_core: ExecutionPolicyCore::default(),
        bar_index: 0,
        current_time: 0,
        session: TradingSession::Continuous,
        active_orders: &[],
        risk_config: &risk_manager.config,
        timezone_name: None,
        timezone_offset: 0,
        trading_day: None,
        sessions: crate::context::SessionView::continuous(),
    };

    let events = sim.on_event(&event, &ctx);

    // Should be filled at Limit Price (99)
    let trades: Vec<_> = events
        .iter()
        .filter_map(|e| {
            if let Event::ExecutionReport(_, Some(t)) = e {
                Some(t)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(trades.len(), 1);
    assert_eq!(trades[0].price, Decimal::from(99));
}

#[test]
fn test_execution_limit_buy_no_fill() {
    let mut sim = SimulatedExecutionClient::new();
    let instruments = create_test_instruments();
    // Buy Limit @ 90.0 (Below Low 95)
    let order = create_test_order(
        "AAPL",
        crate::model::OrderSide::Buy,
        crate::model::OrderType::Limit,
        Decimal::from(100),
        Some(Decimal::from(90)),
    );
    sim.on_order(order);

    let bar = create_test_bar(
        "AAPL",
        Decimal::from(100),
        Decimal::from(105),
        Decimal::from(95),
        Decimal::from(102),
    );
    let event = Event::Bar(bar);

    let portfolio = crate::portfolio::Portfolio {
        cash: Decimal::from(100000),
        positions: HashMap::new().into(),
        available_positions: HashMap::new().into(),
    };
    let last_prices = HashMap::new();
    let risk_manager = crate::risk::RiskManager::new();
    let trade_tracker = crate::analysis::TradeTracker::new();

    let china_config = crate::market::ChinaMarketConfig {
        stock: Some(crate::market::stock::StockConfig::default()),
        ..Default::default()
    };
    let market_config = crate::market::MarketConfig::China(china_config);

    let market_model = market_config.create_model();

    let ctx = crate::context::EngineContext {
        instruments: &instruments,
        portfolio: &portfolio,
        last_prices: &last_prices,
        trade_tracker: &trade_tracker,
        market_model: market_model.as_ref(),
        execution_policy_core: ExecutionPolicyCore::default(),
        bar_index: 0,
        current_time: 0,
        session: TradingSession::Continuous,
        active_orders: &[],
        risk_config: &risk_manager.config,
        timezone_name: None,
        timezone_offset: 0,
        trading_day: None,
        sessions: crate::context::SessionView::continuous(),
    };

    let events = sim.on_event(&event, &ctx);

    let trades: Vec<_> = events
        .iter()
        .filter_map(|e| {
            if let Event::ExecutionReport(_, Some(t)) = e {
                Some(t)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(trades.len(), 0);
}

#[test]
fn test_dynamic_position_sizing() {
    let mut sim = SimulatedExecutionClient::new();
    let instruments = create_test_instruments();

    // Buy 1000 shares @ 100 = 100,000 value.
    // But cash is only 50,000.
    let order = create_test_order(
        "AAPL",
        crate::model::OrderSide::Buy,
        crate::model::OrderType::Market,
        Decimal::from(1000),
        None,
    );
    let mut order = order;
    order.allow_quantity_auto_resize = true;
    sim.on_order(order);

    let bar = create_test_bar(
        "AAPL",
        Decimal::from(100),
        Decimal::from(105),
        Decimal::from(95),
        Decimal::from(102),
    );
    let event = Event::Bar(bar);

    let portfolio = crate::portfolio::Portfolio {
        cash: Decimal::from(50000), // Only 50k
        positions: HashMap::new().into(),
        available_positions: HashMap::new().into(),
    };
    let last_prices = HashMap::new();
    let risk_manager = crate::risk::RiskManager::new();
    let trade_tracker = crate::analysis::TradeTracker::new();

    let china_config = crate::market::ChinaMarketConfig {
        stock: Some(crate::market::stock::StockConfig::default()),
        ..Default::default()
    };
    let market_config = crate::market::MarketConfig::China(china_config);

    let market_model = market_config.create_model();

    let ctx = crate::context::EngineContext {
        instruments: &instruments,
        portfolio: &portfolio,
        last_prices: &last_prices,
        trade_tracker: &trade_tracker,
        market_model: market_model.as_ref(),
        execution_policy_core: ExecutionPolicyCore::default(),
        bar_index: 0,
        current_time: 0,
        session: TradingSession::Continuous,
        active_orders: &[],
        risk_config: &risk_manager.config,
        timezone_name: None,
        timezone_offset: 0,
        trading_day: None,
        sessions: crate::context::SessionView::continuous(),
    };

    let events = sim.on_event(&event, &ctx);

    let trades: Vec<_> = events
        .iter()
        .filter_map(|e| {
            if let Event::ExecutionReport(_, Some(t)) = e {
                Some(t)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(trades.len(), 1);

    // Should be reduced to approx 400 shares (due to lot size 100 and safety margin)
    // 50000 / 100 = 500. 500 * 0.9999 = 499.95 -> floor to 400 (lot size 100)
    assert_eq!(trades[0].quantity, Decimal::from(400));
}

#[test]
fn test_dynamic_position_sizing_for_short_option_margin() {
    use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
    use crate::model::{OptionMarginModel, OptionType};
    use rust_decimal_macros::dec;

    let mut sim = SimulatedExecutionClient::new();
    let mut instruments = HashMap::new();
    instruments.insert(
        "OPT_P".to_string(),
        Instrument {
            core: InstrumentCore {
                symbol: "OPT_P".to_string(),
                asset_type: AssetType::Option,
                market: None,
                board: None,
                multiplier: dec!(100),
                margin_ratio: dec!(0.2),
                tick_size: dec!(0.01),
                lot_size: Decimal::ONE,
                min_quantity: None,
                quantity_step: None,
                sellable_after_days: Some(0),
                validation: ValidationFlags::default(),
                round_fill_price: None,
                volume_limit_pct: None,
            },
            kind: InstrumentKind::Option {
                option_margin_model: OptionMarginModel::USBrokerSingleLegVolAdjusted,
                option_type: OptionType::Put,
                strike_price: dec!(100),
                expiry_date: Some(20260101),
                underlying_symbol: "UL".to_string(),
                settlement_type: None,
                settlement_price: None,
                implied_volatility: Some(dec!(0.3)),
                reference_volatility: Some(dec!(0.2)),
            },
        },
    );
    instruments.insert(
        "UL".to_string(),
        Instrument {
            core: InstrumentCore {
                symbol: "UL".to_string(),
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
            kind: InstrumentKind::Stock { expiry_date: None },
        },
    );

    let mut order = create_test_order(
        "OPT_P",
        crate::model::OrderSide::Sell,
        crate::model::OrderType::Market,
        Decimal::from(2),
        None,
    );
    order.allow_quantity_auto_resize = true;
    sim.on_order(order);

    let bar = create_test_bar(
        "OPT_P",
        Decimal::from(4),
        Decimal::from(4),
        Decimal::from(4),
        Decimal::from(4),
    );
    let event = Event::Bar(bar);

    let portfolio = crate::portfolio::Portfolio {
        cash: Decimal::from(6000),
        positions: HashMap::new().into(),
        available_positions: HashMap::new().into(),
    };
    let mut last_prices = HashMap::new();
    last_prices.insert("UL".to_string(), Decimal::from(95));
    let risk_manager = crate::risk::RiskManager::new();
    let trade_tracker = crate::analysis::TradeTracker::new();

    let china_config = crate::market::ChinaMarketConfig {
        stock: Some(crate::market::stock::StockConfig::default()),
        option: Some(crate::market::option::OptionConfig::default()),
        ..Default::default()
    };
    let market_config = crate::market::MarketConfig::China(china_config);
    let market_model = market_config.create_model();

    let ctx = crate::context::EngineContext {
        instruments: &instruments,
        portfolio: &portfolio,
        last_prices: &last_prices,
        trade_tracker: &trade_tracker,
        market_model: market_model.as_ref(),
        execution_policy_core: ExecutionPolicyCore::default(),
        bar_index: 0,
        current_time: 0,
        session: TradingSession::Continuous,
        active_orders: &[],
        risk_config: &risk_manager.config,
        timezone_name: None,
        timezone_offset: 0,
        trading_day: None,
        sessions: crate::context::SessionView::continuous(),
    };

    let events = sim.on_event(&event, &ctx);

    let trades: Vec<_> = events
        .iter()
        .filter_map(|e| {
            if let Event::ExecutionReport(_, Some(t)) = e {
                Some(t)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(trades.len(), 1);
    assert_eq!(trades[0].quantity, Decimal::ONE);
    assert_eq!(trades[0].price, Decimal::from(4));
}

#[test]
fn test_short_option_rejected_when_margin_insufficient_without_resize() {
    use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
    use crate::model::{OptionMarginModel, OptionType};
    use rust_decimal_macros::dec;

    let mut sim = SimulatedExecutionClient::new();
    let mut instruments = HashMap::new();
    instruments.insert(
        "OPT_P".to_string(),
        Instrument {
            core: InstrumentCore {
                symbol: "OPT_P".to_string(),
                asset_type: AssetType::Option,
                market: None,
                board: None,
                multiplier: dec!(100),
                margin_ratio: dec!(0.2),
                tick_size: dec!(0.01),
                lot_size: Decimal::ONE,
                min_quantity: None,
                quantity_step: None,
                sellable_after_days: Some(0),
                validation: ValidationFlags::default(),
                round_fill_price: None,
                volume_limit_pct: None,
            },
            kind: InstrumentKind::Option {
                option_margin_model: OptionMarginModel::USBrokerSingleLegVolAdjusted,
                option_type: OptionType::Put,
                strike_price: dec!(100),
                expiry_date: Some(20260101),
                underlying_symbol: "UL".to_string(),
                settlement_type: None,
                settlement_price: None,
                implied_volatility: Some(dec!(0.3)),
                reference_volatility: Some(dec!(0.2)),
            },
        },
    );
    instruments.insert(
        "UL".to_string(),
        Instrument {
            core: InstrumentCore {
                symbol: "UL".to_string(),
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
            kind: InstrumentKind::Stock { expiry_date: None },
        },
    );

    let order = create_test_order(
        "OPT_P",
        crate::model::OrderSide::Sell,
        crate::model::OrderType::Market,
        Decimal::from(2),
        None,
    );
    sim.on_order(order);

    let bar = create_test_bar(
        "OPT_P",
        Decimal::from(4),
        Decimal::from(4),
        Decimal::from(4),
        Decimal::from(4),
    );
    let event = Event::Bar(bar);

    let portfolio = crate::portfolio::Portfolio {
        cash: Decimal::from(6000),
        positions: HashMap::new().into(),
        available_positions: HashMap::new().into(),
    };
    let mut last_prices = HashMap::new();
    last_prices.insert("UL".to_string(), Decimal::from(95));
    let risk_manager = crate::risk::RiskManager::new();
    let trade_tracker = crate::analysis::TradeTracker::new();

    let china_config = crate::market::ChinaMarketConfig {
        stock: Some(crate::market::stock::StockConfig::default()),
        option: Some(crate::market::option::OptionConfig::default()),
        ..Default::default()
    };
    let market_config = crate::market::MarketConfig::China(china_config);
    let market_model = market_config.create_model();

    let ctx = crate::context::EngineContext {
        instruments: &instruments,
        portfolio: &portfolio,
        last_prices: &last_prices,
        trade_tracker: &trade_tracker,
        market_model: market_model.as_ref(),
        execution_policy_core: ExecutionPolicyCore::default(),
        bar_index: 0,
        current_time: 0,
        session: TradingSession::Continuous,
        active_orders: &[],
        risk_config: &risk_manager.config,
        timezone_name: None,
        timezone_offset: 0,
        trading_day: None,
        sessions: crate::context::SessionView::continuous(),
    };

    let events = sim.on_event(&event, &ctx);

    let reports: Vec<_> = events
        .iter()
        .filter_map(|e| {
            if let Event::ExecutionReport(order, trade) = e {
                Some((order, trade))
            } else {
                None
            }
        })
        .collect();
    assert_eq!(reports.len(), 1);
    assert!(reports[0].1.is_none());
    assert_eq!(reports[0].0.status, OrderStatus::Rejected);
    assert!(
        reports[0]
            .0
            .reject_reason
            .contains("Insufficient margin at execution")
    );
}

#[test]
fn test_short_option_fills_when_check_cash_disabled_despite_insufficient_margin() {
    // #280: with check_cash=false the account owner opts into overdrafting,
    // so the execution-time margin gate must not reject — the order fills in
    // full and cash/margin is allowed to go negative. Mirrors the rejection
    // test above but flips check_cash off.
    use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
    use crate::model::{OptionMarginModel, OptionType};
    use rust_decimal_macros::dec;

    let mut sim = SimulatedExecutionClient::new();
    let mut instruments = HashMap::new();
    instruments.insert(
        "OPT_P".to_string(),
        Instrument {
            core: InstrumentCore {
                symbol: "OPT_P".to_string(),
                asset_type: AssetType::Option,
                market: None,
                board: None,
                multiplier: dec!(100),
                margin_ratio: dec!(0.2),
                tick_size: dec!(0.01),
                lot_size: Decimal::ONE,
                min_quantity: None,
                quantity_step: None,
                sellable_after_days: Some(0),
                validation: ValidationFlags::default(),
                round_fill_price: None,
                volume_limit_pct: None,
            },
            kind: InstrumentKind::Option {
                option_margin_model: OptionMarginModel::USBrokerSingleLegVolAdjusted,
                option_type: OptionType::Put,
                strike_price: dec!(100),
                expiry_date: Some(20260101),
                underlying_symbol: "UL".to_string(),
                settlement_type: None,
                settlement_price: None,
                implied_volatility: Some(dec!(0.3)),
                reference_volatility: Some(dec!(0.2)),
            },
        },
    );
    instruments.insert(
        "UL".to_string(),
        Instrument {
            core: InstrumentCore {
                symbol: "UL".to_string(),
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
            kind: InstrumentKind::Stock { expiry_date: None },
        },
    );

    let order = create_test_order(
        "OPT_P",
        crate::model::OrderSide::Sell,
        crate::model::OrderType::Market,
        Decimal::from(2),
        None,
    );
    sim.on_order(order);

    let bar = create_test_bar(
        "OPT_P",
        Decimal::from(4),
        Decimal::from(4),
        Decimal::from(4),
        Decimal::from(4),
    );
    let event = Event::Bar(bar);

    let portfolio = crate::portfolio::Portfolio {
        cash: Decimal::from(6000),
        positions: HashMap::new().into(),
        available_positions: HashMap::new().into(),
    };
    let mut last_prices = HashMap::new();
    last_prices.insert("UL".to_string(), Decimal::from(95));
    let mut risk_manager = crate::risk::RiskManager::new();
    risk_manager.config.check_cash = false;
    let trade_tracker = crate::analysis::TradeTracker::new();

    let china_config = crate::market::ChinaMarketConfig {
        stock: Some(crate::market::stock::StockConfig::default()),
        option: Some(crate::market::option::OptionConfig::default()),
        ..Default::default()
    };
    let market_config = crate::market::MarketConfig::China(china_config);
    let market_model = market_config.create_model();

    let ctx = crate::context::EngineContext {
        instruments: &instruments,
        portfolio: &portfolio,
        last_prices: &last_prices,
        trade_tracker: &trade_tracker,
        market_model: market_model.as_ref(),
        execution_policy_core: ExecutionPolicyCore::default(),
        bar_index: 0,
        current_time: 0,
        session: TradingSession::Continuous,
        active_orders: &[],
        risk_config: &risk_manager.config,
        timezone_name: None,
        timezone_offset: 0,
        trading_day: None,
        sessions: crate::context::SessionView::continuous(),
    };

    let events = sim.on_event(&event, &ctx);

    let reports: Vec<_> = events
        .iter()
        .filter_map(|e| {
            if let Event::ExecutionReport(order, trade) = e {
                Some((order, trade))
            } else {
                None
            }
        })
        .collect();
    assert_eq!(reports.len(), 1);
    // Order fills in full (quantity 2), not rejected, not resized.
    let (_, trade) = &reports[0];
    let trade = trade.as_ref().expect("order should fill, not reject");
    assert_eq!(trade.quantity, Decimal::from(2));
    assert_eq!(trade.price, Decimal::from(4));
}

#[test]
fn test_insufficient_margin_warning_includes_order_context() {
    let mut order = create_test_order(
        "OPT_P",
        crate::model::OrderSide::Sell,
        crate::model::OrderType::Market,
        Decimal::from(2),
        None,
    );
    order.owner_strategy_id = Some("alpha".to_string());

    let rendered = SimulatedExecutionClient::insufficient_margin_warning(
        &order,
        1_000_000_000,
        Decimal::from(7000),
        Decimal::from(6000),
    );

    assert!(rendered.contains("Rejected order due to insufficient margin during execution"));
    assert!(rendered.contains("\"phase\":\"execution\""));
    assert!(rendered.contains("\"symbol\":\"OPT_P\""));
    assert!(rendered.contains(&format!("\"order_id\":\"{}\"", order.id)));
    assert!(rendered.contains("\"strategy_id\":\"alpha\""));
    assert!(rendered.contains("\"slot\":\"alpha\""));
    assert!(rendered.contains("\"event_time_iso\":\"1970-01-01T00:00:01Z\""));
}

/// 以给定的本时间片品种时段跑一次 `on_event`(AAPL 开盘 100 的 bar)。
fn on_event_in_session(
    sim: &mut SimulatedExecutionClient,
    session: Option<TradingSession>,
) -> Vec<Event> {
    let instruments = create_test_instruments();
    let event = Event::Bar(create_test_bar(
        "AAPL",
        Decimal::from(100),
        Decimal::from(105),
        Decimal::from(95),
        Decimal::from(102),
    ));
    let portfolio = crate::portfolio::Portfolio {
        cash: Decimal::from(100000),
        positions: HashMap::new().into(),
        available_positions: HashMap::new().into(),
    };
    let last_prices = HashMap::new();
    let risk_manager = crate::risk::RiskManager::new();
    let trade_tracker = crate::analysis::TradeTracker::new();
    let market_model = crate::market::MarketConfig::China(crate::market::ChinaMarketConfig {
        stock: Some(crate::market::stock::StockConfig::default()),
        ..Default::default()
    })
    .create_model();
    let mut slice = HashMap::new();
    if let Some(s) = session {
        slice.insert("AAPL".to_string(), s);
    }
    let ctx = crate::context::EngineContext {
        instruments: &instruments,
        portfolio: &portfolio,
        last_prices: &last_prices,
        trade_tracker: &trade_tracker,
        market_model: market_model.as_ref(),
        execution_policy_core: ExecutionPolicyCore::default(),
        bar_index: 0,
        current_time: 1000,
        session: TradingSession::Continuous,
        active_orders: &[],
        risk_config: &risk_manager.config,
        timezone_name: None,
        timezone_offset: 0,
        trading_day: None,
        sessions: crate::context::SessionView {
            slice: Some(&slice),
            resolver: None,
            instruments: Some(&instruments),
        },
    };
    sim.on_event(&event, &ctx)
}

fn fills(events: &[Event]) -> Vec<Decimal> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::ExecutionReport(_, Some(trade)) => Some(trade.price),
            _ => None,
        })
        .collect()
}

#[test]
fn non_continuous_session_queues_order_until_continuous() {
    let mut sim = SimulatedExecutionClient::new();
    sim.on_order(create_test_order(
        "AAPL",
        crate::model::OrderSide::Buy,
        crate::model::OrderType::Market,
        Decimal::from(100),
        None,
    ));
    for session in [
        TradingSession::Break,
        TradingSession::ClosingAuction,
        TradingSession::OpeningAuction,
        TradingSession::PostClose,
    ] {
        let events = on_event_in_session(&mut sim, Some(session));
        assert!(events.is_empty(), "{session:?} 时段不应成交: {events:?}");
    }
    // 途经开盘竞价时段的 bar(收盘 102): 首个连续竞价事件上按竞价价统一成交
    let events = on_event_in_session(&mut sim, Some(TradingSession::Continuous));
    assert_eq!(fills(&events), vec![Decimal::from(102)]);
}

#[test]
fn closed_session_event_does_not_expire_day_order() {
    let mut sim = SimulatedExecutionClient::new();
    let order = create_test_order(
        "AAPL",
        crate::model::OrderSide::Buy,
        crate::model::OrderType::Market,
        Decimal::from(100),
        None,
    );
    assert_eq!(order.time_in_force, TimeInForce::Day);
    sim.on_order(order);
    let events = on_event_in_session(&mut sim, Some(TradingSession::Closed));
    assert!(events.is_empty(), "闭市时段不作废 Day 单: {events:?}");
    // 仍在队列中, 下一连续竞价事件成交
    let events = on_event_in_session(&mut sim, None);
    assert_eq!(fills(&events), vec![Decimal::from(100)]);
}

fn day(d: u32) -> Option<chrono::NaiveDate> {
    chrono::NaiveDate::from_ymd_opt(2024, 1, d)
}

fn auction_bar(ts: i64, open: i64, close: i64) -> Event {
    let mut bar = create_test_bar(
        "AAPL",
        Decimal::from(open),
        Decimal::from(open.max(close)),
        Decimal::from(open.min(close)),
        Decimal::from(close),
    );
    bar.timestamp = ts;
    Event::Bar(bar)
}

fn market_buy_at(created_at: i64) -> Order {
    let mut order = create_test_order(
        "AAPL",
        crate::model::OrderSide::Buy,
        crate::model::OrderType::Market,
        Decimal::from(100),
        None,
    );
    order.created_at = created_at;
    order
}

/// 以给定时段与交易日跑 `on_event`(`finalize` 为真时改调 `finalize_closing_auctions`)。
fn run_auction_step(
    sim: &mut SimulatedExecutionClient,
    event: &Event,
    session: TradingSession,
    trading_day: Option<chrono::NaiveDate>,
    finalize: bool,
) -> Vec<Event> {
    let instruments = create_test_instruments();
    let portfolio = crate::portfolio::Portfolio {
        cash: Decimal::from(100000),
        positions: HashMap::new().into(),
        available_positions: HashMap::new().into(),
    };
    let last_prices = HashMap::new();
    let risk_manager = crate::risk::RiskManager::new();
    let trade_tracker = crate::analysis::TradeTracker::new();
    let market_model = crate::market::MarketConfig::China(crate::market::ChinaMarketConfig {
        stock: Some(crate::market::stock::StockConfig::default()),
        ..Default::default()
    })
    .create_model();
    let mut slice = HashMap::new();
    slice.insert("AAPL".to_string(), session);
    let ctx = crate::context::EngineContext {
        instruments: &instruments,
        portfolio: &portfolio,
        last_prices: &last_prices,
        trade_tracker: &trade_tracker,
        market_model: market_model.as_ref(),
        execution_policy_core: ExecutionPolicyCore::default(),
        bar_index: 0,
        current_time: SimulatedExecutionClient::event_timestamp(event).unwrap_or(0),
        session,
        active_orders: &[],
        risk_config: &risk_manager.config,
        timezone_name: None,
        timezone_offset: 0,
        trading_day,
        sessions: crate::context::SessionView {
            slice: Some(&slice),
            resolver: None,
            instruments: Some(&instruments),
        },
    };
    if finalize {
        sim.finalize_closing_auctions(&ctx)
    } else {
        sim.on_event(event, &ctx)
    }
}

fn fill_points(events: &[Event]) -> Vec<(i64, Decimal)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::ExecutionReport(_, Some(trade)) => Some((trade.timestamp, trade.price)),
            _ => None,
        })
        .collect()
}

#[test]
fn opening_auction_records_price_and_uncrosses_on_first_continuous_event() {
    let mut sim = SimulatedExecutionClient::new();
    sim.on_order(market_buy_at(500));
    // 竞价时段事件只记价(收盘价 50), 不成交
    let events = run_auction_step(
        &mut sim,
        &auction_bar(1000, 48, 50),
        TradingSession::OpeningAuction,
        day(2),
        false,
    );
    assert!(events.is_empty(), "竞价时段不成交: {events:?}");
    // 首个连续竞价事件(开盘 100)上按记录的竞价价 50 统一成交, 时间戳为该事件
    let events = run_auction_step(
        &mut sim,
        &auction_bar(2000, 100, 101),
        TradingSession::Continuous,
        day(2),
        false,
    );
    assert_eq!(fill_points(&events), vec![(2000, Decimal::from(50))]);
}

#[test]
fn opening_auction_uncrosses_only_once_per_trading_day() {
    let mut sim = SimulatedExecutionClient::new();
    sim.on_order(market_buy_at(500));
    run_auction_step(
        &mut sim,
        &auction_bar(1000, 48, 50),
        TradingSession::OpeningAuction,
        day(2),
        false,
    );
    let events = run_auction_step(
        &mut sim,
        &auction_bar(2000, 100, 101),
        TradingSession::Continuous,
        day(2),
        false,
    );
    assert_eq!(fills(&events), vec![Decimal::from(50)]);
    // 同一交易日再来一段竞价时段行情(脏数据)与连续竞价事件: 不再统一撮合,
    // 新单按连续竞价事件的开盘价成交
    sim.on_order(market_buy_at(2500));
    run_auction_step(
        &mut sim,
        &auction_bar(3000, 58, 60),
        TradingSession::OpeningAuction,
        day(2),
        false,
    );
    let events = run_auction_step(
        &mut sim,
        &auction_bar(4000, 100, 101),
        TradingSession::Continuous,
        day(2),
        false,
    );
    assert_eq!(fills(&events), vec![Decimal::from(100)]);
}

#[test]
fn auction_state_resets_when_trading_day_changes() {
    let mut sim = SimulatedExecutionClient::new();
    // 01-02 只有竞价时段行情(开盘竞价未结束)
    run_auction_step(
        &mut sim,
        &auction_bar(1000, 48, 50),
        TradingSession::OpeningAuction,
        day(2),
        false,
    );
    sim.on_order(market_buy_at(1500));
    // 01-03 的首个连续竞价事件: 昨天的竞价价不用于今天, 按本事件开盘价成交
    let events = run_auction_step(
        &mut sim,
        &auction_bar(2000, 100, 101),
        TradingSession::Continuous,
        day(3),
        false,
    );
    assert_eq!(fills(&events), vec![Decimal::from(100)]);
}

fn bar_with_volume(ts: i64, close: i64, volume: i64) -> Event {
    let mut event = auction_bar(ts, close, close);
    if let Event::Bar(ref mut b) = event {
        b.volume = Decimal::from(volume);
    }
    event
}

#[test]
fn zero_volume_auction_event_keeps_recorded_volume() {
    let mut sim = SimulatedExecutionClient::new();
    sim.on_order(market_buy_at(500));
    let session = TradingSession::OpeningAuction;
    run_auction_step(
        &mut sim,
        &bar_with_volume(1000, 50, 1000),
        session,
        day(2),
        false,
    );
    // 末笔零量快照: 价格更新为 51, 量沿用 1000(否则合成事件零量按停牌不成交)
    run_auction_step(
        &mut sim,
        &bar_with_volume(1100, 51, 0),
        session,
        day(2),
        false,
    );
    let quote = sim.auctions["AAPL"].opening.expect("已记录竞价价");
    assert_eq!(
        (quote.price, quote.volume, quote.ts),
        (Decimal::from(51), Decimal::from(1000), 1100)
    );
    let events = run_auction_step(
        &mut sim,
        &auction_bar(2000, 100, 101),
        TradingSession::Continuous,
        day(2),
        false,
    );
    assert_eq!(fills(&events), vec![Decimal::from(51)]);
}

#[test]
fn auction_hold_sets_price_only_when_none_recorded() {
    let mut sim = SimulatedExecutionClient::new();
    run_auction_step(
        &mut sim,
        &auction_bar(1000, 50, 50),
        TradingSession::OpeningAuction,
        day(2),
        false,
    );
    run_auction_step(
        &mut sim,
        &auction_bar(1100, 55, 55),
        TradingSession::AuctionHold,
        day(2),
        false,
    );
    let quote = sim.auctions["AAPL"].opening.expect("已记录竞价价");
    assert_eq!((quote.price, quote.ts), (Decimal::from(50), 1000));
    // 只见到 AuctionHold 行情时由它设定
    let mut sim = SimulatedExecutionClient::new();
    run_auction_step(
        &mut sim,
        &auction_bar(1100, 55, 55),
        TradingSession::AuctionHold,
        day(2),
        false,
    );
    let quote = sim.auctions["AAPL"].opening.expect("已记录竞价价");
    assert_eq!((quote.price, quote.ts), (Decimal::from(55), 1100));
}

#[test]
fn opening_uncross_excludes_orders_placed_after_auction_price_known() {
    let mut sim = SimulatedExecutionClient::new();
    run_auction_step(
        &mut sim,
        &auction_bar(1000, 50, 50),
        TradingSession::OpeningAuction,
        day(2),
        false,
    );
    // 竞价价(1000 时刻)已知后下的单: 进入连续竞价, 按首个连续事件开盘价 100 成交
    sim.on_order(market_buy_at(1000));
    let events = run_auction_step(
        &mut sim,
        &auction_bar(2000, 100, 101),
        TradingSession::Continuous,
        day(2),
        false,
    );
    assert_eq!(fills(&events), vec![Decimal::from(100)]);
}

#[test]
fn tick_fill_after_partial_fill_uses_weighted_average_price() {
    let mut sim = SimulatedExecutionClient::new();
    let mut order = market_buy_at(500);
    order.status = OrderStatus::PartiallyFilled;
    order.filled_quantity = Decimal::from(30);
    order.average_filled_price = Some(Decimal::from(10));
    let id = order.id.clone();
    sim.on_order(order);
    let tick = Event::Tick(crate::model::Tick {
        timestamp: 1000,
        price: Decimal::new(105, 1),
        volume: Decimal::from(1000),
        symbol: "AAPL".to_string(),
        book: Default::default(),
    });
    let events = run_auction_step(&mut sim, &tick, TradingSession::Continuous, day(2), false);
    let avg = events.iter().find_map(|e| match e {
        Event::ExecutionReport(o, Some(_)) if o.id == id => o.average_filled_price,
        _ => None,
    });
    // (30 x 10.0 + 70 x 10.5) / 100
    assert_eq!(avg, Some(Decimal::new(1035, 2)));
}

/// 两个同品种市价单, 第一个登记为在模拟 tick 上创建; 返回 (登记的, 未登记的) 订单号。
fn two_lane_orders(sim: &mut SimulatedExecutionClient) -> (String, String) {
    let on_tick = market_buy_at(500);
    let on_bar = market_buy_at(500);
    let ids = (on_tick.id.clone(), on_bar.id.clone());
    sim.on_order(on_tick);
    sim.on_order(on_bar);
    sim.mark_created_on_sim_tick(&ids.0);
    ids
}

fn sim_tick_at(ts: i64) -> Event {
    Event::Tick(crate::model::Tick {
        timestamp: ts,
        price: Decimal::new(105, 1),
        volume: Decimal::from(1000),
        symbol: "AAPL".to_string(),
        book: Default::default(),
    })
}

fn filled_ids(events: &[Event]) -> Vec<String> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::ExecutionReport(o, Some(_)) => Some(o.id.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn simulated_tick_lane_only_matches_orders_created_on_ticks() {
    let mut sim = SimulatedExecutionClient::new();
    sim.set_simulated_ticks(true);
    let (on_tick, on_bar) = two_lane_orders(&mut sim);

    let tick = sim_tick_at(1000);
    let events = run_auction_step(&mut sim, &tick, TradingSession::Continuous, day(2), false);
    assert_eq!(filled_ids(&events), vec![on_tick.clone()]);

    let bar = auction_bar(2000, 10, 10);
    let events = run_auction_step(&mut sim, &bar, TradingSession::Continuous, day(2), false);
    assert_eq!(filled_ids(&events), vec![on_bar]);
    // 已结束的订单连同通道登记一并清理
    assert!(!sim.sim_tick_order_ids.contains(&on_tick));
}

#[test]
fn lanes_are_inactive_when_switch_is_off() {
    let mut sim = SimulatedExecutionClient::new();
    let (on_tick, on_bar) = two_lane_orders(&mut sim);

    let tick = sim_tick_at(1000);
    let events = run_auction_step(&mut sim, &tick, TradingSession::Continuous, day(2), false);
    let mut ids = filled_ids(&events);
    ids.sort();
    let mut expected = vec![on_tick, on_bar];
    expected.sort();
    assert_eq!(ids, expected);
}

#[test]
fn simulated_tick_does_not_end_opening_auction() {
    let mut sim = SimulatedExecutionClient::new();
    sim.set_simulated_ticks(true);
    sim.on_order(market_buy_at(500));
    run_auction_step(
        &mut sim,
        &auction_bar(1000, 48, 50),
        TradingSession::OpeningAuction,
        day(2),
        false,
    );
    // 首根连续竞价 K 线之前的模拟 tick: 不结束开盘竞价, K 线通道的单不成交
    let tick = sim_tick_at(1996);
    let events = run_auction_step(&mut sim, &tick, TradingSession::Continuous, day(2), false);
    assert!(events.is_empty(), "模拟 tick 不做统一撮合: {events:?}");
    // 与关闭开关时相同: 在 K 线上按竞价价 50 统一成交, 时间戳为 K 线
    let events = run_auction_step(
        &mut sim,
        &auction_bar(2000, 100, 101),
        TradingSession::Continuous,
        day(2),
        false,
    );
    assert_eq!(fill_points(&events), vec![(2000, Decimal::from(50))]);
}

#[test]
fn closing_uncross_skips_orders_created_on_simulated_ticks() {
    let mut sim = SimulatedExecutionClient::new();
    sim.set_simulated_ticks(true);
    let (on_tick, on_bar) = two_lane_orders(&mut sim);
    run_auction_step(
        &mut sim,
        &auction_bar(1000, 69, 70),
        TradingSession::ClosingAuction,
        day(2),
        false,
    );
    let close = auction_bar(1500, 0, 0);
    let events = run_auction_step(&mut sim, &close, TradingSession::Closed, day(2), true);
    // 统一撮合属于 K 线通道: 只成交 K 线通道的单
    assert_eq!(filled_ids(&events), vec![on_bar]);
    assert!(sim.orders.contains_key(&on_tick));
}

#[test]
fn finalize_closing_auctions_handles_only_todays_unfinished_auction() {
    let mut sim = SimulatedExecutionClient::new();
    sim.on_order(market_buy_at(500));
    // 收盘竞价时段行情(无解析器 → 判不出结束于本事件), 只记价 70
    let events = run_auction_step(
        &mut sim,
        &auction_bar(1000, 69, 70),
        TradingSession::ClosingAuction,
        day(2),
        false,
    );
    assert!(events.is_empty(), "收盘竞价期间不成交: {events:?}");
    // 别的交易日收尾: 不处理
    let close_next_day = auction_bar(9000, 0, 0);
    let events = run_auction_step(
        &mut sim,
        &close_next_day,
        TradingSession::Closed,
        day(3),
        true,
    );
    assert!(events.is_empty(), "非当日收盘竞价不收尾: {events:?}");
    // 当日收尾: 收盘时刻按最后一个收盘竞价价成交
    let close = auction_bar(1500, 0, 0);
    let events = run_auction_step(&mut sim, &close, TradingSession::Closed, day(2), true);
    assert_eq!(fill_points(&events), vec![(1500, Decimal::from(70))]);
    // 已完成: 再次收尾不重复撮合
    sim.on_order(market_buy_at(1200));
    let events = run_auction_step(&mut sim, &close, TradingSession::Closed, day(2), true);
    assert!(events.is_empty(), "收盘竞价只收尾一次: {events:?}");
}

#[test]
fn test_ignored_unknown_cancel_warning_includes_order_id() {
    let rendered = SimulatedExecutionClient::ignored_unknown_cancel_warning("ghost-order");

    assert!(rendered.contains("Ignored cancel request for unknown order"));
    assert!(rendered.contains("\"phase\":\"execution\""));
    assert!(rendered.contains("\"order_id\":\"ghost-order\""));
}

#[test]
fn test_ignored_non_cancellable_cancel_warning_includes_order_context() {
    let mut order = create_test_order(
        "AAPL",
        crate::model::OrderSide::Buy,
        crate::model::OrderType::Limit,
        Decimal::from(100),
        Some(Decimal::from(10)),
    );
    order.owner_strategy_id = Some("gamma".to_string());
    order.status = OrderStatus::Filled;
    order.updated_at = 3_000_000_000;

    let rendered = SimulatedExecutionClient::ignored_non_cancellable_cancel_warning(&order);

    assert!(
        rendered
            .contains("Ignored cancel request because order is not cancellable in status Filled")
    );
    assert!(rendered.contains("\"phase\":\"execution\""));
    assert!(rendered.contains("\"symbol\":\"AAPL\""));
    assert!(rendered.contains(&format!("\"order_id\":\"{}\"", order.id)));
    assert!(rendered.contains("\"strategy_id\":\"gamma\""));
    assert!(rendered.contains("\"slot\":\"gamma\""));
    assert!(rendered.contains("\"event_time_iso\":\"1970-01-01T00:00:03Z\""));
}

#[test]
fn test_flush_run_summary_resets_deferred_counter() {
    // 同一个撮合客户端可跨多次 run() 复用: 汇总后计数清零, 下一次运行重新从首笔
    // 告警起算。
    let mut sim = SimulatedExecutionClient::new();
    sim.deferred_same_cycle_total = 5;
    sim.flush_run_summary();
    assert_eq!(sim.deferred_same_cycle_total, 0);
    assert!(
        SimulatedExecutionClient::deferred_same_cycle_summary(5)
            .starts_with("Deferred 5 same-cycle orders in this run")
    );
}

#[test]
fn test_deferred_same_cycle_order_warning_includes_order_context() {
    let mut order = create_test_order(
        "MSFT",
        crate::model::OrderSide::Buy,
        crate::model::OrderType::Limit,
        Decimal::from(50),
        Some(Decimal::from(20)),
    );
    order.owner_strategy_id = Some("delta".to_string());

    let rendered =
        SimulatedExecutionClient::deferred_same_cycle_order_warning(&order, 4_000_000_000);

    assert!(rendered.contains(
        "Deferred same-cycle order until cross-symbol reduce-first orders finish in current slice"
    ));
    assert!(rendered.contains("\"phase\":\"execution\""));
    assert!(rendered.contains("\"symbol\":\"MSFT\""));
    assert!(rendered.contains(&format!("\"order_id\":\"{}\"", order.id)));
    assert!(rendered.contains("\"strategy_id\":\"delta\""));
    assert!(rendered.contains("\"slot\":\"delta\""));
    assert!(rendered.contains("\"event_time_iso\":\"1970-01-01T00:00:04Z\""));
}

/// 带一笔「此前已部分成交」的订单(1000 股, 已成交 300 股, 均价 90),
/// 在 AAPL 开盘 100 的 bar 上跑一次撮合。
fn run_after_prior_fill(
    side: crate::model::OrderSide,
    allow_resize: bool,
    cash: Decimal,
    position: Decimal,
    available: Decimal,
) -> (SimulatedExecutionClient, Vec<Event>) {
    let mut order = create_test_order(
        "AAPL",
        side,
        crate::model::OrderType::Market,
        Decimal::from(1000),
        None,
    );
    order.status = OrderStatus::PartiallyFilled;
    order.filled_quantity = Decimal::from(300);
    order.average_filled_price = Some(Decimal::from(90));
    order.commission = Decimal::from(5);
    order.allow_quantity_auto_resize = allow_resize;
    run_stock_order_at_100(order, cash, position, available)
}

fn run_stock_order_at_100(
    order: Order,
    cash: Decimal,
    position: Decimal,
    available: Decimal,
) -> (SimulatedExecutionClient, Vec<Event>) {
    let mut sim = SimulatedExecutionClient::new();
    let instruments = create_test_instruments();
    sim.on_order(order);

    let bar = create_test_bar(
        "AAPL",
        Decimal::from(100),
        Decimal::from(100),
        Decimal::from(100),
        Decimal::from(100),
    );
    let mut positions = HashMap::new();
    let mut available_positions = HashMap::new();
    if position > Decimal::ZERO {
        positions.insert("AAPL".to_string(), position);
        available_positions.insert("AAPL".to_string(), available);
    }
    let portfolio = crate::portfolio::Portfolio {
        cash,
        positions: positions.into(),
        available_positions: available_positions.into(),
    };
    let last_prices = HashMap::new();
    let risk_manager = crate::risk::RiskManager::new();
    let trade_tracker = crate::analysis::TradeTracker::new();
    let market_model = crate::market::MarketConfig::China(crate::market::ChinaMarketConfig {
        stock: Some(crate::market::stock::StockConfig::default()),
        ..Default::default()
    })
    .create_model();
    let ctx = crate::context::EngineContext {
        instruments: &instruments,
        portfolio: &portfolio,
        last_prices: &last_prices,
        trade_tracker: &trade_tracker,
        market_model: market_model.as_ref(),
        execution_policy_core: ExecutionPolicyCore::default(),
        bar_index: 0,
        current_time: 0,
        session: TradingSession::Continuous,
        active_orders: &[],
        risk_config: &risk_manager.config,
        timezone_name: None,
        timezone_offset: 0,
        trading_day: None,
        sessions: crate::context::SessionView::continuous(),
    };
    let events = sim.on_event(&Event::Bar(bar), &ctx);
    (sim, events)
}

fn single_report(events: &[Event]) -> (&Order, Option<&crate::model::Trade>) {
    assert_eq!(events.len(), 1, "expected exactly one report: {events:?}");
    match &events[0] {
        Event::ExecutionReport(order, trade) => (order, trade.as_ref()),
        other => panic!("unexpected event {other:?}"),
    }
}

#[test]
fn test_margin_reject_after_partial_fill_keeps_filled_quantity() {
    // 剩余 700 股 @100 需 70000, 只有 50000: 剩余部分被拒,
    // 但此前已成交的 300 股(均价 90)必须保留, 状态为撤销而非拒单。
    let (sim, events) = run_after_prior_fill(
        crate::model::OrderSide::Buy,
        false,
        Decimal::from(50000),
        Decimal::ZERO,
        Decimal::ZERO,
    );
    let (order, trade) = single_report(&events);
    assert!(trade.is_none());
    assert_eq!(order.status, OrderStatus::Cancelled);
    assert_eq!(order.filled_quantity, Decimal::from(300));
    assert_eq!(order.average_filled_price, Some(Decimal::from(90)));
    assert_eq!(order.commission, Decimal::from(5));
    assert!(
        order
            .reject_reason
            .contains("Insufficient margin at execution")
    );
    assert!(sim.orders.is_empty());
}

#[test]
fn test_position_reject_after_partial_fill_keeps_filled_quantity() {
    // 剩余 700 股要卖, 可用只有 200: 同上, 保留已成交的 300 股。
    let (sim, events) = run_after_prior_fill(
        crate::model::OrderSide::Sell,
        false,
        Decimal::from(50000),
        Decimal::from(700),
        Decimal::from(200),
    );
    let (order, trade) = single_report(&events);
    assert!(trade.is_none());
    assert_eq!(order.status, OrderStatus::Cancelled);
    assert_eq!(order.filled_quantity, Decimal::from(300));
    assert_eq!(order.average_filled_price, Some(Decimal::from(90)));
    assert!(
        order
            .reject_reason
            .contains("Insufficient available position")
    );
    assert!(sim.orders.is_empty());
}

#[test]
fn test_terminal_order_in_queue_is_skipped_and_dropped() {
    // 队列里已终结的订单(同一次撮合里前一个事件刚成交/被撤、尚未清理)不能再撮合:
    // 没有回报, 调用结束后被清出队列。
    for status in [
        OrderStatus::Cancelled,
        OrderStatus::Filled,
        OrderStatus::Rejected,
        OrderStatus::Expired,
    ] {
        let mut order = create_test_order(
            "AAPL",
            crate::model::OrderSide::Buy,
            crate::model::OrderType::Market,
            Decimal::from(100),
            None,
        );
        order.status = status;
        let (sim, events) =
            run_stock_order_at_100(order, Decimal::from(50000), Decimal::ZERO, Decimal::ZERO);
        assert!(events.is_empty(), "{status:?}: {events:?}");
        assert!(sim.orders.is_empty(), "{status:?}");
        assert!(sim.order_queue.is_empty(), "{status:?}");
    }
}

#[test]
fn test_symbol_index_isolates_pending_orders() {
    // 按品种索引后, 某一品种的行情事件只撮合它自己的在途订单; 别的品种订单
    // 原样留在队列与索引里。成交清理后索引同步收缩。
    let mut sim = SimulatedExecutionClient::new();
    let instruments = create_two_stock_instruments();
    let aapl = create_test_order(
        "AAPL",
        crate::model::OrderSide::Buy,
        crate::model::OrderType::Market,
        Decimal::from(100),
        None,
    );
    let msft = create_test_order(
        "MSFT",
        crate::model::OrderSide::Buy,
        crate::model::OrderType::Market,
        Decimal::from(100),
        None,
    );
    let aapl_id = aapl.id.clone();
    let msft_id = msft.id.clone();
    sim.on_order(aapl);
    sim.on_order(msft);
    assert_eq!(sim.symbol_orders.get("AAPL"), Some(&vec![aapl_id.clone()]));
    assert_eq!(sim.symbol_orders.get("MSFT"), Some(&vec![msft_id.clone()]));

    let portfolio = crate::portfolio::Portfolio {
        cash: Decimal::from(100000),
        positions: HashMap::new().into(),
        available_positions: HashMap::new().into(),
    };
    let last_prices = HashMap::new();
    let risk_manager = crate::risk::RiskManager::new();
    let trade_tracker = crate::analysis::TradeTracker::new();
    let market_model = crate::market::MarketConfig::China(crate::market::ChinaMarketConfig {
        stock: Some(crate::market::stock::StockConfig::default()),
        ..Default::default()
    })
    .create_model();
    let ctx = crate::context::EngineContext {
        instruments: &instruments,
        portfolio: &portfolio,
        last_prices: &last_prices,
        trade_tracker: &trade_tracker,
        market_model: market_model.as_ref(),
        execution_policy_core: ExecutionPolicyCore::default(),
        bar_index: 0,
        current_time: 0,
        session: TradingSession::Continuous,
        active_orders: &[],
        risk_config: &risk_manager.config,
        timezone_name: None,
        timezone_offset: 0,
        trading_day: None,
        sessions: crate::context::SessionView::continuous(),
    };

    // MSFT 的行情只成交 MSFT
    let msft_bar = create_test_bar(
        "MSFT",
        Decimal::from(100),
        Decimal::from(100),
        Decimal::from(100),
        Decimal::from(100),
    );
    let events = sim.on_event(&Event::Bar(msft_bar), &ctx);
    assert_eq!(events.len(), 1, "{events:?}");
    match &events[0] {
        Event::ExecutionReport(order, Some(trade)) => {
            assert_eq!(order.symbol, "MSFT");
            assert_eq!(trade.symbol, "MSFT");
        }
        other => panic!("unexpected event {other:?}"),
    }
    assert!(sim.orders.contains_key(&aapl_id));
    assert!(!sim.orders.contains_key(&msft_id));
    assert_eq!(sim.order_queue, vec![aapl_id.clone()]);
    assert!(!sim.symbol_orders.contains_key("MSFT"));
    assert_eq!(sim.symbol_orders.get("AAPL"), Some(&vec![aapl_id.clone()]));

    // 随后 AAPL 的行情成交 AAPL, 索引与队列一起清空
    let aapl_bar = create_test_bar(
        "AAPL",
        Decimal::from(100),
        Decimal::from(100),
        Decimal::from(100),
        Decimal::from(100),
    );
    let events = sim.on_event(&Event::Bar(aapl_bar), &ctx);
    assert_eq!(events.len(), 1, "{events:?}");
    match &events[0] {
        Event::ExecutionReport(order, Some(trade)) => {
            assert_eq!(order.symbol, "AAPL");
            assert_eq!(trade.symbol, "AAPL");
        }
        other => panic!("unexpected event {other:?}"),
    }
    assert!(sim.orders.is_empty());
    assert!(sim.order_queue.is_empty());
    assert!(sim.symbol_orders.is_empty());
}

#[test]
fn test_timer_event_scans_all_symbols() {
    // 定时器没有品种, 仍须遍历全部在途订单: 两个品种的市价单都在定时器上成交。
    let mut sim = SimulatedExecutionClient::new();
    let instruments = create_two_stock_instruments();
    let aapl = create_test_order(
        "AAPL",
        crate::model::OrderSide::Buy,
        crate::model::OrderType::Market,
        Decimal::from(100),
        None,
    );
    let msft = create_test_order(
        "MSFT",
        crate::model::OrderSide::Buy,
        crate::model::OrderType::Market,
        Decimal::from(100),
        None,
    );
    sim.on_order(aapl);
    sim.on_order(msft);

    let portfolio = crate::portfolio::Portfolio {
        cash: Decimal::from(1000000),
        positions: HashMap::new().into(),
        available_positions: HashMap::new().into(),
    };
    let mut last_prices = HashMap::new();
    last_prices.insert("AAPL".to_string(), Decimal::from(100));
    last_prices.insert("MSFT".to_string(), Decimal::from(200));
    let risk_manager = crate::risk::RiskManager::new();
    let trade_tracker = crate::analysis::TradeTracker::new();
    let market_model = crate::market::MarketConfig::China(crate::market::ChinaMarketConfig {
        stock: Some(crate::market::stock::StockConfig::default()),
        ..Default::default()
    })
    .create_model();
    let ctx = crate::context::EngineContext {
        instruments: &instruments,
        portfolio: &portfolio,
        last_prices: &last_prices,
        trade_tracker: &trade_tracker,
        market_model: market_model.as_ref(),
        execution_policy_core: ExecutionPolicyCore {
            price_basis: PriceBasis::Close,
            bar_offset: 0,
            temporal: TemporalPolicy::SameCycle,
        },
        bar_index: 0,
        current_time: 0,
        session: TradingSession::Continuous,
        active_orders: &[],
        risk_config: &risk_manager.config,
        timezone_name: None,
        timezone_offset: 0,
        trading_day: None,
        sessions: crate::context::SessionView::continuous(),
    };
    let timer = crate::model::Timer {
        timestamp: 0,
        payload: String::new(),
        owner: None,
    };
    let events = sim.on_event(&Event::Timer(timer), &ctx);
    let filled_symbols: Vec<String> = events
        .iter()
        .filter_map(|e| match e {
            Event::ExecutionReport(order, Some(_)) => Some(order.symbol.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(filled_symbols, vec!["AAPL".to_string(), "MSFT".to_string()]);
    assert!(sim.orders.is_empty());
    assert!(sim.order_queue.is_empty());
    assert!(sim.symbol_orders.is_empty());
}

#[test]
fn test_sell_within_available_position_fills() {
    // 可用持仓够卖: 成交。撮合里的可用持仓镜像是首笔成交出现时才从组合复制的,
    // 没复制到的话这里会被当成可用为 0 而拒单。
    let order = create_test_order(
        "AAPL",
        crate::model::OrderSide::Sell,
        crate::model::OrderType::Market,
        Decimal::from(100),
        None,
    );
    let (_, events) = run_stock_order_at_100(
        order,
        Decimal::from(50000),
        Decimal::from(100),
        Decimal::from(100),
    );
    let (order, trade) = single_report(&events);
    assert_eq!(order.status, OrderStatus::Filled);
    assert_eq!(
        trade.map(|t| t.quantity),
        Some(Decimal::from(100)),
        "reject_reason={}",
        order.reject_reason
    );
}

#[test]
fn test_margin_reject_without_prior_fill_stays_rejected() {
    let order = create_test_order(
        "AAPL",
        crate::model::OrderSide::Buy,
        crate::model::OrderType::Market,
        Decimal::from(1000),
        None,
    );
    let (_, events) =
        run_stock_order_at_100(order, Decimal::from(50000), Decimal::ZERO, Decimal::ZERO);
    let (order, trade) = single_report(&events);
    assert!(trade.is_none());
    assert_eq!(order.status, OrderStatus::Rejected);
    assert_eq!(order.filled_quantity, Decimal::ZERO);
    assert_eq!(order.average_filled_price, None);
}

#[test]
fn test_resize_after_partial_fill_reports_consistent_order() {
    // 剩余 700 股只买得起 400 股: 订单数量收为 300 + 400, 成交量与成交记录一致。
    let (sim, events) = run_after_prior_fill(
        crate::model::OrderSide::Buy,
        true,
        Decimal::from(50000),
        Decimal::ZERO,
        Decimal::ZERO,
    );
    let (order, trade) = single_report(&events);
    let trade = trade.expect("resized order should still fill");
    assert_eq!(trade.quantity, Decimal::from(400));
    assert_eq!(order.status, OrderStatus::Filled);
    assert_eq!(order.quantity, Decimal::from(700));
    assert_eq!(order.filled_quantity, Decimal::from(700));
    let expected_avg = (Decimal::from(300) * Decimal::from(90)
        + Decimal::from(400) * Decimal::from(100))
        / Decimal::from(700);
    assert_eq!(order.average_filled_price, Some(expected_avg));
    assert!(sim.orders.is_empty());
}

#[test]
fn test_resize_to_zero_after_partial_fill_reports_cancel() {
    // 一手都买不起: 不能静默丢掉回报(订单会从执行端消失, 订单管理器却永远收不到终态)。
    let (sim, events) = run_after_prior_fill(
        crate::model::OrderSide::Buy,
        true,
        Decimal::from(50),
        Decimal::ZERO,
        Decimal::ZERO,
    );
    let (order, trade) = single_report(&events);
    assert!(trade.is_none());
    assert_eq!(order.status, OrderStatus::Cancelled);
    assert_eq!(order.filled_quantity, Decimal::from(300));
    assert_eq!(order.average_filled_price, Some(Decimal::from(90)));
    assert!(
        order
            .reject_reason
            .contains("Insufficient margin at execution")
    );
    assert!(sim.orders.is_empty());
}

/// 1000 股的卖出单, 标成 bracket 止损子单或普通卖单。
fn sell_1000(bracket_exit: bool) -> Order {
    let mut order = create_test_order(
        "AAPL",
        crate::model::OrderSide::Sell,
        crate::model::OrderType::Market,
        Decimal::from(1000),
        None,
    );
    if bracket_exit {
        order.parent_order_id = Some("entry".to_string());
        order.graph_id = Some("bracket-entry".to_string());
        order.order_role = crate::model::OrderRole::StopLoss;
    }
    order
}

#[test]
fn test_bracket_exit_fill_is_capped_at_position() {
    // 持仓 400(可卖 400)、子单 1000: 按持仓成交 400, 订单数量收为 400; 普通卖单
    // 照旧整单被拒。
    let (sim, events) = run_stock_order_at_100(
        sell_1000(true),
        Decimal::from(50000),
        Decimal::from(400),
        Decimal::from(400),
    );
    let (order, trade) = single_report(&events);
    assert_eq!(trade.map(|t| t.quantity), Some(Decimal::from(400)));
    assert_eq!(order.status, OrderStatus::Filled);
    assert_eq!(order.quantity, Decimal::from(400));
    assert_eq!(order.filled_quantity, Decimal::from(400));
    assert_eq!(order.average_filled_price, Some(Decimal::from(100)));
    assert!(sim.orders.is_empty());

    let (_, events) = run_stock_order_at_100(
        sell_1000(false),
        Decimal::from(50000),
        Decimal::from(400),
        Decimal::from(400),
    );
    let (order, trade) = single_report(&events);
    assert!(trade.is_none());
    assert_eq!(order.status, OrderStatus::Rejected);
}

#[test]
fn test_bracket_exit_without_position_is_cancelled_not_filled() {
    // 已无持仓可平: 撤销、不成交, 原因写明持仓已了结。
    let (sim, events) = run_stock_order_at_100(
        sell_1000(true),
        Decimal::from(50000),
        Decimal::ZERO,
        Decimal::ZERO,
    );
    let (order, trade) = single_report(&events);
    assert!(trade.is_none());
    assert_eq!(order.status, OrderStatus::Cancelled);
    assert_eq!(order.filled_quantity, Decimal::ZERO);
    assert_eq!(
        order.reject_reason,
        crate::model::BRACKET_EXIT_POSITION_CLOSED
    );
    assert!(sim.orders.is_empty());
}

#[test]
fn test_bracket_exit_t1_unavailable_position_stays_working() {
    // 总持仓 1000 但当日可卖 0(T+1): 不成交、不拒单, 订单按撮合前的状态继续挂着;
    // 普通卖单照旧被拒。
    let (sim, events) = run_stock_order_at_100(
        sell_1000(true),
        Decimal::from(50000),
        Decimal::from(1000),
        Decimal::ZERO,
    );
    assert!(events.is_empty());
    assert_eq!(sim.orders.len(), 1);
    let order = sim.orders.values().next().expect("订单仍在簿上");
    assert_eq!(order.status, OrderStatus::Submitted);
    assert_eq!(order.filled_quantity, Decimal::ZERO);

    let (_, events) = run_stock_order_at_100(
        sell_1000(false),
        Decimal::from(50000),
        Decimal::from(1000),
        Decimal::ZERO,
    );
    let (order, trade) = single_report(&events);
    assert!(trade.is_none());
    assert_eq!(order.status, OrderStatus::Rejected);
    assert!(
        order
            .reject_reason
            .contains("Insufficient available position")
    );
}

/// 在 `symbol` 的一根 bar 上撮合 `quantity` 手、限价 `price` 的买单,
/// 已启用 strict 口径的涨跌停拦截。
fn run_limit_buy_on_bar(
    symbol: &str,
    quantity: Decimal,
    instruments: &HashMap<String, Instrument>,
    bar: Bar,
    price: Decimal,
) -> (SimulatedExecutionClient, Vec<Event>) {
    let mut sim = SimulatedExecutionClient::new();
    sim.set_stock_price_limit_options(true, "strict", "limit_up", "limit_down");
    let order = create_test_order(
        symbol,
        crate::model::OrderSide::Buy,
        crate::model::OrderType::Limit,
        quantity,
        Some(price),
    );
    sim.on_order(order);

    let portfolio = crate::portfolio::Portfolio {
        cash: Decimal::from(100_000),
        positions: HashMap::new().into(),
        available_positions: HashMap::new().into(),
    };
    let last_prices = HashMap::new();
    let risk_manager = crate::risk::RiskManager::new();
    let trade_tracker = crate::analysis::TradeTracker::new();
    let market_model = crate::market::MarketConfig::China(crate::market::ChinaMarketConfig {
        stock: Some(crate::market::stock::StockConfig::default()),
        futures: Some(crate::market::futures::FuturesConfig::default()),
        ..Default::default()
    })
    .create_model();
    let ctx = crate::context::EngineContext {
        instruments,
        portfolio: &portfolio,
        last_prices: &last_prices,
        trade_tracker: &trade_tracker,
        market_model: market_model.as_ref(),
        execution_policy_core: ExecutionPolicyCore::default(),
        bar_index: 0,
        current_time: 0,
        session: TradingSession::Continuous,
        active_orders: &[],
        risk_config: &risk_manager.config,
        timezone_name: None,
        timezone_offset: 0,
        trading_day: None,
        sessions: crate::context::SessionView::continuous(),
    };
    let events = sim.on_event(&Event::Bar(bar), &ctx);
    (sim, events)
}

#[test]
fn test_price_limit_requires_instrument_validation_flag() {
    // 涨跌停拦截只在品种级 validation.price_limit 为真时生效: 同一根一字涨停
    // bar 上, 开关开着买单不成交, 关掉则正常成交。
    use rust_decimal_macros::dec;

    let mut bar = create_test_bar("600000.SH", dec!(11.0), dec!(11.0), dec!(11.0), dec!(11.0));
    bar.extra.insert("limit_up".to_string(), 11.0);
    bar.extra.insert("limit_down".to_string(), 9.0);

    let mut blocked = crate::model::instrument::test_support::stock("600000.SH");
    blocked.core.validation.price_limit = true;
    let mut blocked_instruments = HashMap::new();
    blocked_instruments.insert("600000.SH".to_string(), blocked);
    let (sim, events) = run_limit_buy_on_bar(
        "600000.SH",
        Decimal::from(100),
        &blocked_instruments,
        bar.clone(),
        dec!(11.0),
    );
    assert!(events.is_empty(), "{events:?}");
    let order = sim.orders.values().next().expect("被板拦住, 订单应仍挂着");
    assert_ne!(order.status, OrderStatus::Filled);
    assert_eq!(order.status, OrderStatus::Submitted);
    assert_eq!(order.filled_quantity, Decimal::ZERO);

    let mut relaxed = crate::model::instrument::test_support::stock("600000.SH");
    relaxed.core.validation.price_limit = false;
    let mut relaxed_instruments = HashMap::new();
    relaxed_instruments.insert("600000.SH".to_string(), relaxed);
    let (sim, events) = run_limit_buy_on_bar(
        "600000.SH",
        Decimal::from(100),
        &relaxed_instruments,
        bar,
        dec!(11.0),
    );
    let (order, trade) = single_report(&events);
    assert_eq!(order.status, OrderStatus::Filled);
    assert_eq!(trade.map(|t| t.quantity), Some(Decimal::from(100)));
    assert!(sim.orders.is_empty());
}

#[test]
fn test_price_limit_applies_to_futures() {
    // 期货与股票/基金同口径: 品种级 validation.price_limit 为真且 bar 带涨跌停
    // 列时, 一字涨停价上的限价买单不成交; 关掉开关则正常成交。
    use rust_decimal_macros::dec;

    let mut bar = create_test_bar(
        "RB2310",
        dec!(3500.0),
        dec!(3500.0),
        dec!(3500.0),
        dec!(3500.0),
    );
    bar.extra.insert("limit_up".to_string(), 3500.0);
    bar.extra.insert("limit_down".to_string(), 3000.0);

    let futures = crate::model::instrument::test_support::futures("RB2310");
    let mut blocked_instruments = HashMap::new();
    blocked_instruments.insert("RB2310".to_string(), futures);
    let (sim, events) = run_limit_buy_on_bar(
        "RB2310",
        Decimal::from(10),
        &blocked_instruments,
        bar.clone(),
        dec!(3500.0),
    );
    assert!(events.is_empty(), "{events:?}");
    let order = sim.orders.values().next().expect("被板拦住, 订单应仍挂着");
    assert_ne!(order.status, OrderStatus::Filled);
    assert_eq!(order.status, OrderStatus::Submitted);

    let mut relaxed = crate::model::instrument::test_support::futures("RB2310");
    relaxed.core.validation.price_limit = false;
    let mut relaxed_instruments = HashMap::new();
    relaxed_instruments.insert("RB2310".to_string(), relaxed);
    let (sim, events) = run_limit_buy_on_bar(
        "RB2310",
        Decimal::from(10),
        &relaxed_instruments,
        bar,
        dec!(3500.0),
    );
    let (order, trade) = single_report(&events);
    assert_eq!(order.status, OrderStatus::Filled);
    assert_eq!(trade.map(|t| t.quantity), Some(Decimal::from(10)));
    assert!(sim.orders.is_empty());
}
