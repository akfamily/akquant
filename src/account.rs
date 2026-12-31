use crate::analysis::TradeTracker;
use crate::model::{AssetType, Instrument, Order, OrderSide, OrderStatus};
use crate::portfolio::Portfolio;
use crate::risk::RiskConfig;
use rust_decimal::Decimal;
use std::collections::HashMap;
use std::sync::Arc;

/// 该订单是否还占用资金: 未终结且有未成交数量。
pub fn order_reserves_cash(order: &Order) -> bool {
    matches!(
        order.status,
        OrderStatus::New | OrderStatus::Submitted | OrderStatus::PartiallyFilled
    ) && order.quantity - order.filled_quantity > Decimal::ZERO
}

/// 在途订单冻结的资金: 逐笔把未成交部分投影进持仓, 累计每笔**多占**的保证金。
///
/// - 每笔按它自己的委托价估算(限价单用限价, 没有委托价的用最新价), 与柜台按委托价
///   冻结一致; 该标的投影前后的保证金用同一个价格算, 差值只反映这笔订单。
/// - 只累计增加占用的部分: 减仓、平仓单不占资金, 也不会把别的订单冻结的资金放出来。
/// - 按提交顺序投影: "先平后开"的反手, 平仓腿把持仓投影到 0 之后, 开仓腿才算得出占用。
///
/// 现金账户里股票的保证金就是全额市值, 所以买单冻结的是 委托价 × 数量。不含手续费。
pub fn frozen_cash(
    positions: &Arc<HashMap<String, Decimal>>,
    active_orders: &[Order],
    prices: &HashMap<String, Decimal>,
    instruments: &HashMap<String, Instrument>,
    stock_margin_ratio_override: Option<Decimal>,
    option_portfolio_margin: bool,
) -> Decimal {
    let mut frozen = Decimal::ZERO;
    // 只记被在途订单改动过的标的的投影持仓, 其余直接读当前持仓。
    let mut projected: HashMap<&str, Decimal> = HashMap::new();
    // 组合保证金下占用与组内其他腿相关, 要按整张持仓表算, 打开开关时才复制。
    let mut projected_full: HashMap<String, Decimal> = if option_portfolio_margin {
        positions
            .iter()
            .filter(|(_, qty)| !qty.is_zero())
            .map(|(sym, qty)| (sym.clone(), *qty))
            .collect()
    } else {
        HashMap::new()
    };
    // 同一 OCO 组(如两张互斥的限价买单)只会成交一条腿, 只冻结占用较大的那条
    let occupation = |order: &Order| {
        order
            .price
            .or_else(|| prices.get(&order.symbol).copied())
            .unwrap_or(Decimal::ZERO)
            * (order.quantity - order.filled_quantity)
    };
    let reserving: Vec<&Order> = active_orders
        .iter()
        .filter(|order| order_reserves_cash(order))
        .collect();
    for order in crate::model::dedup_oco_legs(reserving, |candidate, current| {
        occupation(candidate) > occupation(current)
    }) {
        let symbol = order.symbol.as_str();
        let current_pos = projected
            .get(symbol)
            .copied()
            .or_else(|| positions.get(symbol).copied())
            .unwrap_or(Decimal::ZERO);
        let next_pos = crate::model::project_position_after(
            order.side,
            order.position_effect,
            current_pos,
            order.quantity - order.filled_quantity,
        );
        projected.insert(symbol, next_pos);
        if option_portfolio_margin {
            // 与账户口径同一组合保证金函数: 整组重算前后占用, 取本次委托带来的增量。
            // 该标的按委托价估算(限价单用限价, 否则用最新价)。
            let mut limit_prices;
            let estimator_prices = if let Some(limit) = order.price {
                limit_prices = prices.clone();
                limit_prices.insert(symbol.to_string(), limit);
                &limit_prices
            } else {
                prices
            };
            let margin_before = crate::margin::MarginEngine::used_margin_with_options(
                &projected_full,
                estimator_prices,
                instruments,
                stock_margin_ratio_override,
                true,
            );
            if next_pos.is_zero() {
                projected_full.remove(symbol);
            } else {
                projected_full.insert(symbol.to_string(), next_pos);
            }
            let margin_after = crate::margin::MarginEngine::used_margin_with_options(
                &projected_full,
                estimator_prices,
                instruments,
                stock_margin_ratio_override,
                true,
            );
            let added = margin_after - margin_before;
            if added > Decimal::ZERO {
                frozen += added;
            }
            continue;
        }
        let (Some(instrument), Some(price)) = (
            instruments.get(symbol),
            order.price.or_else(|| prices.get(symbol).copied()),
        ) else {
            continue;
        };
        let margin_at = |quantity: Decimal| {
            crate::margin::MarginEngine::position_margin(
                quantity,
                price,
                instrument,
                prices,
                instruments,
                stock_margin_ratio_override,
            )
        };
        let added = margin_at(next_pos) - margin_at(current_pos);
        if added > Decimal::ZERO {
            frozen += added;
        }
    }
    frozen
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AccountMetrics {
    pub equity: Decimal,
    pub market_value: Decimal,
    pub notional_value: Decimal,
    pub used_margin: Decimal,
    pub unrealized_pnl: Decimal,
    pub short_market_value: Decimal,
    pub maintenance_ratio: Decimal,
}

pub fn is_futures_margin_account(instrument: &Instrument, risk_config: &RiskConfig) -> bool {
    risk_config.is_margin_account() && instrument.asset_type() == AssetType::Futures
}

pub fn stock_margin_ratio_override(risk_config: &RiskConfig) -> Option<Decimal> {
    if risk_config.is_margin_account() {
        Some(risk_config.stock_initial_margin_ratio())
    } else {
        None
    }
}

pub fn estimate_futures_realized_pnl(
    trade_tracker: &TradeTracker,
    symbol: &str,
    side: OrderSide,
    quantity: Decimal,
    price: Decimal,
    multiplier: Decimal,
) -> Decimal {
    let mut realized = Decimal::ZERO;
    let mut remaining = quantity;
    match side {
        OrderSide::Buy => {
            if let Some(inventory) = trade_tracker.short_inventory.get(symbol) {
                for entry in inventory {
                    if remaining <= Decimal::ZERO {
                        break;
                    }
                    let covered_qty = remaining.min(entry.quantity);
                    realized += (entry.price - price) * covered_qty * multiplier;
                    remaining -= covered_qty;
                }
            }
        }
        OrderSide::Sell => {
            if let Some(inventory) = trade_tracker.long_inventory.get(symbol) {
                for entry in inventory {
                    if remaining <= Decimal::ZERO {
                        break;
                    }
                    let covered_qty = remaining.min(entry.quantity);
                    realized += (price - entry.price) * covered_qty * multiplier;
                    remaining -= covered_qty;
                }
            }
        }
    }
    realized
}

/// 账户口径的权益: 保证金账户里期货持仓只计浮动盈亏, 不计名义市值。
///
/// [`Portfolio::calculate_equity`] 是“现金 + 持仓名义市值”, 只在持仓都按全额入账
/// 时才等于权益; 保证金账户开期货仓不扣名义额, 用它会把多头名义额加进权益、把空头
/// 名义额减出权益。风控规则、可用资金一律用本函数的口径。
pub fn account_equity(
    portfolio: &Portfolio,
    prices: &HashMap<String, Decimal>,
    instruments: &HashMap<String, Instrument>,
    trade_tracker: &TradeTracker,
    risk_config: &RiskConfig,
) -> Decimal {
    if !risk_config.is_margin_account() {
        return portfolio.calculate_equity(prices, instruments);
    }
    calculate_account_metrics(portfolio, prices, instruments, trade_tracker, risk_config).equity
}

/// 保证金账户里期货持仓的带符号名义市值之和(非保证金账户为 0)。
pub fn futures_margin_notional(
    positions: &HashMap<String, Decimal>,
    prices: &HashMap<String, Decimal>,
    instruments: &HashMap<String, Instrument>,
    risk_config: &RiskConfig,
) -> Decimal {
    if !risk_config.is_margin_account() {
        return Decimal::ZERO;
    }
    let mut notional = Decimal::ZERO;
    for (symbol, quantity) in positions.iter() {
        if quantity.is_zero() {
            continue;
        }
        let (Some(price), Some(instrument)) = (prices.get(symbol), instruments.get(symbol)) else {
            continue;
        };
        if is_futures_margin_account(instrument, risk_config) {
            notional += *quantity * *price * instrument.multiplier();
        }
    }
    notional
}

/// “现金 + 持仓名义市值”口径相对账户口径权益的修正额(加到前者上得到后者)。
///
/// 用于在投影了挂单的组合上算可用资金: 投影按全额名义价调现金与持仓, 两者相抵,
/// 需要修正的只有**已有**期货持仓——它们开仓时没扣名义额。
pub fn futures_margin_equity_correction(
    portfolio: &Portfolio,
    prices: &HashMap<String, Decimal>,
    instruments: &HashMap<String, Instrument>,
    trade_tracker: &TradeTracker,
    risk_config: &RiskConfig,
) -> Decimal {
    if !risk_config.is_margin_account() {
        return Decimal::ZERO;
    }
    account_equity(portfolio, prices, instruments, trade_tracker, risk_config)
        - portfolio.calculate_equity(prices, instruments)
}

pub fn calculate_account_metrics(
    portfolio: &Portfolio,
    prices: &HashMap<String, Decimal>,
    instruments: &HashMap<String, Instrument>,
    trade_tracker: &TradeTracker,
    risk_config: &RiskConfig,
) -> AccountMetrics {
    let stock_ratio_override = stock_margin_ratio_override(risk_config);
    let margin_account = risk_config.is_margin_account();
    let option_portfolio_margin = risk_config.option_portfolio_margin;
    // 保证金与其余指标合并在一趟遍历里算(以前先单独遍历一遍算保证金): 两者累加
    // 都按 `positions.iter()` 的顺序逐项进行, 每项元素的加数与原实现相同, Decimal
    // 结果逐位一致。保证金累加保持原来 `MarginEngine::used_margin` 的溢出封顶口径。
    let mut used_margin = Decimal::ZERO;
    let mut used_margin_capped = false;
    let mut metrics = AccountMetrics {
        equity: portfolio.cash,
        ..AccountMetrics::default()
    };

    let mut maintenance_denominator = Decimal::ZERO;
    // 股票类多头敞口(正值)；market_value 是带符号净值，不能直接当分母。
    let mut long_market_value = Decimal::ZERO;
    let mut futures_margin_component = Decimal::ZERO;

    for (symbol, quantity) in portfolio.positions.iter() {
        if quantity.is_zero() {
            continue;
        }
        let Some(price) = prices.get(symbol).copied() else {
            continue;
        };
        let Some(instrument) = instruments.get(symbol) else {
            let exposure = *quantity * price;
            metrics.market_value += exposure;
            metrics.equity += exposure;
            if *quantity < Decimal::ZERO {
                metrics.short_market_value += quantity.abs() * price;
            } else {
                long_market_value += exposure;
            }
            continue;
        };

        let margin = crate::margin::MarginEngine::position_margin(
            *quantity,
            price,
            instrument,
            prices,
            instruments,
            stock_ratio_override,
        );
        if !option_portfolio_margin && !used_margin_capped {
            used_margin = used_margin.checked_add(margin).unwrap_or(Decimal::MAX);
            if used_margin == Decimal::MAX {
                used_margin_capped = true;
            }
        }

        let multiplier = instrument.multiplier();
        // 乘数为 1(股票/基金等)时跳过乘法: `x * 1` 在 Decimal 里值、位数都相同。
        let with_multiplier = |value: Decimal| -> Decimal {
            if multiplier == Decimal::ONE {
                value
            } else {
                value * multiplier
            }
        };
        if margin_account && instrument.asset_type() == AssetType::Futures {
            let notional = with_multiplier(quantity.abs() * price);
            let unrealized = trade_tracker.get_unrealized_pnl(symbol, price);
            metrics.notional_value += notional;
            metrics.unrealized_pnl += unrealized;
            metrics.equity += unrealized;
            futures_margin_component += margin;
            continue;
        }

        let exposure = with_multiplier(*quantity * price);
        metrics.market_value += exposure;
        metrics.equity += exposure;
        if *quantity < Decimal::ZERO {
            metrics.short_market_value += with_multiplier(quantity.abs() * price);
        } else {
            long_market_value += exposure;
        }
    }
    metrics.used_margin = if option_portfolio_margin {
        // 组合保证金须按整组持仓汇总, 不能逐持仓累加
        crate::margin::MarginEngine::used_margin_with_options(
            &portfolio.positions,
            prices,
            instruments,
            stock_ratio_override,
            true,
        )
    } else {
        used_margin
    };

    // 分母 = 多头敞口 + 空头敞口(总敞口)；market_value 为净值，空头会与 short_market_value 抵消。
    maintenance_denominator += long_market_value + metrics.short_market_value;
    maintenance_denominator += futures_margin_component;
    if maintenance_denominator > Decimal::ZERO {
        metrics.maintenance_ratio = metrics.equity / maintenance_denominator;
    }

    metrics
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
    use std::sync::Arc;

    fn stock(symbol: &str) -> Instrument {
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
                sellable_after_days: Some(0),
                validation: ValidationFlags::default(),
                round_fill_price: None,
                volume_limit_pct: None,
            },
            kind: InstrumentKind::Stock {
                expiry_date: None,
            },
        }
    }

    fn metrics_for(cash: i64, positions: &[(&str, i64)]) -> AccountMetrics {
        let mut pos = HashMap::new();
        let mut prices = HashMap::new();
        let mut instruments = HashMap::new();
        for (sym, qty) in positions {
            pos.insert(sym.to_string(), Decimal::from(*qty));
            prices.insert(sym.to_string(), Decimal::from(100));
            instruments.insert(sym.to_string(), stock(sym));
        }
        let portfolio = Portfolio {
            cash: Decimal::from(cash),
            positions: Arc::new(pos),
            available_positions: Arc::new(HashMap::new()),
        };
        let mut config = RiskConfig::new();
        config.account_mode = "margin".to_string();
        calculate_account_metrics(
            &portfolio,
            &prices,
            &instruments,
            &TradeTracker::new(),
            &config,
        )
    }

    fn futures(symbol: &str) -> Instrument {
        use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
        Instrument {
            core: InstrumentCore {
                symbol: symbol.to_string(),
                asset_type: AssetType::Futures,
                market: None,
                board: None,
                multiplier: Decimal::from(10),
                margin_ratio: Decimal::new(1, 1),
                tick_size: Decimal::ONE,
                lot_size: Decimal::ONE,
                min_quantity: None,
                quantity_step: None,
                sellable_after_days: Some(0),
                validation: ValidationFlags::default(),
                round_fill_price: None,
                volume_limit_pct: None,
            },
            kind: InstrumentKind::Futures {
                expiry_date: None,
                settlement_type: None,
                settlement_price: None,
            },
        }
    }

    /// 保证金账户持有 `quantity` 手期货(价格 4000、乘数 10)、现金 50 万、无浮动盈亏。
    fn futures_account(quantity: i64, mode: &str) -> (Portfolio, RiskConfig) {
        let mut positions = HashMap::new();
        positions.insert("RB".to_string(), Decimal::from(quantity));
        let portfolio = Portfolio {
            cash: Decimal::from(500_000),
            positions: Arc::new(positions),
            available_positions: Arc::new(HashMap::new()),
        };
        let mut config = RiskConfig::new();
        config.account_mode = mode.to_string();
        (portfolio, config)
    }

    fn futures_market() -> (HashMap<String, Decimal>, HashMap<String, Instrument>) {
        let mut prices = HashMap::new();
        prices.insert("RB".to_string(), Decimal::from(4000));
        let mut instruments = HashMap::new();
        instruments.insert("RB".to_string(), futures("RB"));
        (prices, instruments)
    }

    #[test]
    fn account_equity_excludes_futures_notional_in_margin_account() {
        let (prices, instruments) = futures_market();
        let tracker = TradeTracker::new();
        for quantity in [5, -5] {
            let (portfolio, config) = futures_account(quantity, "margin");
            // 多头不把名义额 20 万加进权益, 空头也不减出去: 无浮动盈亏时权益就是现金
            assert_eq!(
                account_equity(&portfolio, &prices, &instruments, &tracker, &config),
                Decimal::from(500_000)
            );
            let notional = Decimal::from(quantity * 40_000);
            assert_eq!(
                futures_margin_notional(&portfolio.positions, &prices, &instruments, &config),
                notional
            );
            assert_eq!(
                futures_margin_equity_correction(
                    &portfolio,
                    &prices,
                    &instruments,
                    &tracker,
                    &config
                ),
                -notional
            );
        }
    }

    #[test]
    fn account_equity_matches_cash_plus_notional_in_cash_account() {
        // 现金账户里期货按全额名义价入账, 现金 + 名义市值就是权益, 不做修正
        let (prices, instruments) = futures_market();
        let tracker = TradeTracker::new();
        let (portfolio, config) = futures_account(5, "cash");
        assert_eq!(
            account_equity(&portfolio, &prices, &instruments, &tracker, &config),
            Decimal::from(700_000)
        );
        assert_eq!(
            futures_margin_notional(&portfolio.positions, &prices, &instruments, &config),
            Decimal::ZERO
        );
        assert_eq!(
            futures_margin_equity_correction(&portfolio, &prices, &instruments, &tracker, &config),
            Decimal::ZERO
        );
    }

    fn pending(id: &str, symbol: &str, side: OrderSide, quantity: i64) -> Order {
        use crate::model::OrderType;
        let mut order =
            Order::test_new(id, symbol, side, OrderType::Limit, Decimal::from(quantity));
        order.status = OrderStatus::Submitted;
        order
    }

    fn priced(mut order: Order, price: i64) -> Order {
        order.price = Some(Decimal::from(price));
        order
    }

    /// 持有 `quantity` 股 AAA(最新价 10)时, 这些在途订单冻结的资金。
    fn stock_frozen(quantity: i64, orders: &[Order]) -> Decimal {
        let positions = Arc::new(HashMap::from([(
            "AAA".to_string(),
            Decimal::from(quantity),
        )]));
        let prices = HashMap::from([("AAA".to_string(), Decimal::from(10))]);
        let instruments = HashMap::from([("AAA".to_string(), stock("AAA"))]);
        frozen_cash(&positions, orders, &prices, &instruments, None, false)
    }

    /// 持有 `quantity` 手 RB(最新价 4000、乘数 10、保证金率 0.1)时冻结的资金。
    fn futures_frozen(quantity: i64, orders: &[Order]) -> Decimal {
        let (portfolio, _) = futures_account(quantity, "margin");
        let (prices, instruments) = futures_market();
        frozen_cash(&portfolio.positions, orders, &prices, &instruments, None, false)
    }

    #[test]
    fn frozen_cash_hands_underlying_instrument_to_the_option_model() {
        use crate::margin::option_model::test_support::{
            ModelOverride, UNDERLYING_FUTURES, UnderlyingFuturesModel,
        };
        use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
        use crate::model::{OptionMarginModel, OptionType};

        let _guard = ModelOverride::install(&UNDERLYING_FUTURES);
        let option = Instrument {
            core: InstrumentCore {
                symbol: "OPT".to_string(),
                asset_type: AssetType::Option,
                market: None,
                board: None,
                multiplier: Decimal::from(100),
                margin_ratio: Decimal::new(2, 1),
                tick_size: Decimal::new(1, 2),
                lot_size: Decimal::ONE,
                min_quantity: None,
                quantity_step: None,
                sellable_after_days: Some(0),
                validation: ValidationFlags::default(),
                round_fill_price: None,
                volume_limit_pct: None,
            },
            kind: InstrumentKind::Option {
                option_margin_model: OptionMarginModel::ChinaSingleLeg,
                option_type: OptionType::Call,
                strike_price: Decimal::from(4000),
                expiry_date: Some(20260101),
                underlying_symbol: "RB".to_string(),
                settlement_type: None,
                settlement_price: None,
                implied_volatility: None,
                reference_volatility: None,
            },
        };
        let positions = Arc::new(HashMap::new());
        let (mut prices, mut instruments) = futures_market();
        prices.insert("OPT".to_string(), Decimal::from(3));
        instruments.insert("OPT".to_string(), option);
        let sell = priced(pending("s", "OPT", OrderSide::Sell, 2), 3);

        // 模型只看标的合约: 标的价 4000 × 标的乘数 10 × 标的保证金率 0.1 = 4000, 卖出 2 张
        assert_eq!(
            frozen_cash(
                &positions,
                std::slice::from_ref(&sell),
                &prices,
                &instruments,
                None,
                false
            ),
            Decimal::from(8000)
        );
        // 标的合约没登记时模型拿到的是空
        instruments.remove("RB");
        assert_eq!(
            frozen_cash(&positions, &[sell], &prices, &instruments, None, false),
            UnderlyingFuturesModel::WITHOUT_UNDERLYING * Decimal::from(2)
        );
    }

    #[test]
    fn frozen_cash_values_limit_order_at_its_own_price() {
        // 最新价 10, 限价 9 买 2000 股: 冻结 18000, 不是按最新价的 20000
        let buy = priced(pending("b", "AAA", OrderSide::Buy, 2000), 9);
        assert_eq!(stock_frozen(1000, &[buy]), Decimal::from(18_000));
        // 期货限价 3900 开 10 手: 10 * 3900 * 10 * 0.1
        let open = priced(pending("o", "RB", OrderSide::Buy, 10), 3900);
        assert_eq!(futures_frozen(5, &[open]), Decimal::from(39_000));
    }

    #[test]
    fn frozen_cash_values_unpriced_order_at_last_price() {
        let market = pending("m", "RB", OrderSide::Buy, 3);
        assert_eq!(futures_frozen(5, &[market]), Decimal::from(12_000));
    }

    #[test]
    fn frozen_cash_is_not_released_by_a_pending_sell() {
        // 挂着的卖单不占资金, 也不会把买单冻结的资金放出来
        let buy = priced(pending("b", "AAA", OrderSide::Buy, 2000), 9);
        let sell = priced(pending("s", "AAA", OrderSide::Sell, 500), 12);
        assert_eq!(
            stock_frozen(1000, std::slice::from_ref(&sell)),
            Decimal::ZERO
        );
        assert_eq!(
            stock_frozen(1000, &[buy.clone(), sell.clone()]),
            Decimal::from(18_000)
        );
        assert_eq!(stock_frozen(1000, &[sell, buy]), Decimal::from(18_000));
    }

    #[test]
    fn frozen_cash_counts_the_opening_leg_of_a_reversal() {
        // 多 10 手: 先平 10 手不占资金, 再开空 5 手占 5 * 4000 * 10 * 0.1
        let mut close = pending("c", "RB", OrderSide::Sell, 10);
        close.position_effect = crate::model::PositionEffect::Close;
        let mut open = pending("o", "RB", OrderSide::Sell, 5);
        open.position_effect = crate::model::PositionEffect::Open;
        assert_eq!(futures_frozen(10, &[close.clone()]), Decimal::ZERO);
        assert_eq!(futures_frozen(10, &[close, open]), Decimal::from(20_000));
    }

    #[test]
    fn maintenance_ratio_pure_short_uses_short_exposure() {
        let m = metrics_for(20000, &[("AAA", -100)]);
        assert_eq!(m.equity, Decimal::from(10000));
        assert_eq!(m.maintenance_ratio, Decimal::ONE);
        assert_eq!(m.market_value, Decimal::from(-10000));
    }

    #[test]
    fn maintenance_ratio_mixed_uses_gross_exposure() {
        // 权益 = 5000 + 10000 - 5000 = 10000，总敞口 15000
        let m = metrics_for(5000, &[("AAA", 100), ("BBB", -50)]);
        assert_eq!(m.equity, Decimal::from(10000));
        assert_eq!(m.market_value, Decimal::from(5000));
        assert_eq!(
            m.maintenance_ratio,
            Decimal::from(10000) / Decimal::from(15000)
        );
    }

    #[test]
    fn maintenance_ratio_long_only_unchanged() {
        let m = metrics_for(5000, &[("AAA", 100)]);
        assert_eq!(
            m.maintenance_ratio,
            Decimal::from(15000) / Decimal::from(10000)
        );
    }
}
