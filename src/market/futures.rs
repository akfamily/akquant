use crate::model::{Instrument, OrderSide};
use rust_decimal::Decimal;
use rust_decimal::prelude::*;
use std::collections::HashMap;

use super::stock::CommissionMode;

#[derive(Clone, Debug)]
pub struct FuturesConfig {
    /// 佣金口径: `Percent` 按成交额比例, `Fixed` 每笔固定金额,
    /// `PerUnit` 按数量(期货数量单位是手, 即元/手).
    pub commission_mode: CommissionMode,
    /// 佣金数值, 含义随 `commission_mode` 变化.
    pub commission_rate: Decimal,
}

impl Default for FuturesConfig {
    fn default() -> Self {
        Self {
            commission_mode: CommissionMode::Percent,
            commission_rate: Decimal::from_str("0.000023").expect("字面量费率可解析"),
        }
    }
}

/// 计算期货交易费用
///
/// `Percent`: 成交额(价格 × 数量 × 乘数) × 费率; `Fixed`: 每笔固定金额;
/// `PerUnit`: 数量 × 费率(期货按手计, 即每手固定金额, 元/手).
pub fn calculate_commission(
    config: &FuturesConfig,
    _instrument: &Instrument,
    _side: OrderSide,
    price: Decimal,
    quantity: Decimal,
    multiplier: Decimal,
) -> Decimal {
    match config.commission_mode {
        CommissionMode::Percent => price * quantity * multiplier * config.commission_rate,
        CommissionMode::Fixed => config.commission_rate,
        CommissionMode::PerUnit => quantity * config.commission_rate,
    }
}

/// 更新期货可用持仓 (T+0)
pub fn update_available_position(
    _config: &FuturesConfig,
    available_positions: &mut HashMap<String, Decimal>,
    symbol: &str,
    quantity: Decimal,
    side: OrderSide,
) {
    match side {
        OrderSide::Buy => {
            available_positions
                .entry(symbol.to_string())
                .or_insert(Decimal::ZERO);
            if let Some(pos) = available_positions.get_mut(symbol) {
                *pos += quantity;
            }
        }
        OrderSide::Sell => {
            available_positions
                .entry(symbol.to_string())
                .or_insert(Decimal::ZERO);
            if let Some(pos) = available_positions.get_mut(symbol) {
                *pos -= quantity;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{AssetType, Instrument};

    fn create_future_instrument(symbol: &str) -> Instrument {
        use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
        Instrument {
            core: InstrumentCore {
                symbol: symbol.to_string(),
                asset_type: AssetType::Futures,
                market: None,
                board: None,
                multiplier: Decimal::from(300),
                margin_ratio: Decimal::from_str("0.1").unwrap(),
                tick_size: Decimal::from_str("0.2").unwrap(),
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

    #[test]
    fn test_futures_t_plus_zero() {
        let config = FuturesConfig::default();
        let instr = create_future_instrument("IF2206");
        let mut available = HashMap::new();

        // Buy 1. T+0 means available increases immediately.
        update_available_position(
            &config,
            &mut available,
            instr.symbol(),
            Decimal::from(1),
            OrderSide::Buy,
        );
        assert_eq!(*available.get("IF2206").unwrap(), Decimal::from(1));
    }

    #[test]
    fn test_futures_commission_percent_mode_default() {
        let config = FuturesConfig::default();
        let instr = create_future_instrument("IF2206");
        // 3500 × 2 × 10 × 0.000023 = 1.61
        let fee = calculate_commission(
            &config,
            &instr,
            OrderSide::Buy,
            Decimal::from(3500),
            Decimal::from(2),
            Decimal::from(10),
        );
        assert_eq!(fee, Decimal::from_str("1.61").unwrap());
    }

    #[test]
    fn test_futures_commission_per_unit_mode_charges_per_lot() {
        let config = FuturesConfig {
            commission_mode: CommissionMode::PerUnit,
            commission_rate: Decimal::from_str("1.5").unwrap(),
        };
        let instr = create_future_instrument("IF2206");
        // 每手 1.5 元 × 2 手 = 3 元, 与价格、乘数无关; 开平仓同口径
        for side in [OrderSide::Buy, OrderSide::Sell] {
            let fee = calculate_commission(
                &config,
                &instr,
                side,
                Decimal::from(3500),
                Decimal::from(2),
                Decimal::from(300),
            );
            assert_eq!(fee, Decimal::from_str("3.0").unwrap());
        }
    }

    #[test]
    fn test_futures_commission_fixed_mode_charges_per_fill() {
        let config = FuturesConfig {
            commission_mode: CommissionMode::Fixed,
            commission_rate: Decimal::from(10),
        };
        let instr = create_future_instrument("IF2206");
        let fee = calculate_commission(
            &config,
            &instr,
            OrderSide::Buy,
            Decimal::from(3500),
            Decimal::from(3),
            Decimal::from(10),
        );
        assert_eq!(fee, Decimal::from(10));
    }
}
