use crate::model::{Instrument, OrderSide};
use rust_decimal::Decimal;
use rust_decimal::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;

use super::core::MarketModel;
use super::fee_override::FeeOverride;
use super::stock::CommissionMode;

/// 简单市场配置
#[derive(Clone, Debug)]
pub struct SimpleMarketConfig {
    pub commission_mode: CommissionMode,
    pub commission_rate: Decimal,
    pub stamp_tax: Decimal,
    /// 印花税时间表 `(生效日, 税率)`, 按生效日升序; 口径同 `StockConfig`。
    pub stamp_tax_schedule: Vec<(chrono::NaiveDate, Decimal)>,
    pub transfer_fee: Decimal,
    pub min_commission: Decimal,
    /// 按品种费用覆盖, 键为归一化后的 symbol
    pub fee_overrides: HashMap<String, FeeOverride>,
}

impl Default for SimpleMarketConfig {
    fn default() -> Self {
        Self {
            commission_mode: CommissionMode::Percent,
            commission_rate: Decimal::from_str("0.0003").expect("字面量费率可解析"),
            stamp_tax: Decimal::ZERO,
            stamp_tax_schedule: Vec::new(),
            transfer_fee: Decimal::ZERO,
            min_commission: Decimal::ZERO,
            fee_overrides: HashMap::new(),
        }
    }
}

/// 简单市场模型 (如加密货币/外汇)
pub struct SimpleMarket {
    pub config: SimpleMarketConfig,
}

impl SimpleMarket {
    pub fn from_config(config: SimpleMarketConfig) -> Self {
        Self { config }
    }
}

impl MarketModel for SimpleMarket {
    fn brokerage_floor(
        &self,
        instrument: &Instrument,
        price: Decimal,
        quantity: Decimal,
    ) -> Option<(Decimal, Decimal)> {
        let cfg: Cow<'_, SimpleMarketConfig> =
            match self.config.fee_overrides.get(instrument.symbol()) {
                Some(o) => Cow::Owned(o.apply_simple(&self.config)),
                None => Cow::Borrowed(&self.config),
            };
        let raw = match cfg.commission_mode {
            CommissionMode::Percent => {
                price * quantity * instrument.multiplier() * cfg.commission_rate
            }
            CommissionMode::Fixed => cfg.commission_rate,
            CommissionMode::PerUnit => quantity * cfg.commission_rate,
        };
        Some((raw, cfg.min_commission))
    }

    fn calculate_commission(
        &self,
        instrument: &Instrument,
        side: OrderSide,
        price: Decimal,
        quantity: Decimal,
        position_before: Decimal,
    ) -> Decimal {
        self.calculate_commission_on(instrument, side, price, quantity, position_before, None)
    }

    fn calculate_commission_on(
        &self,
        instrument: &Instrument,
        side: OrderSide,
        price: Decimal,
        quantity: Decimal,
        _position_before: Decimal,
        trade_date: Option<chrono::NaiveDate>,
    ) -> Decimal {
        let cfg: Cow<'_, SimpleMarketConfig> =
            match self.config.fee_overrides.get(instrument.symbol()) {
                Some(o) => Cow::Owned(o.apply_simple(&self.config)),
                None => Cow::Borrowed(&self.config),
            };
        let turnover = price * quantity * instrument.multiplier();
        let mut commission = match cfg.commission_mode {
            CommissionMode::Percent => turnover * cfg.commission_rate,
            CommissionMode::Fixed => cfg.commission_rate,
            CommissionMode::PerUnit => quantity * cfg.commission_rate,
        };
        if commission < cfg.min_commission {
            commission = cfg.min_commission;
        }
        let tax = if side == OrderSide::Sell {
            turnover
                * super::stock::stamp_tax_rate_on(&cfg.stamp_tax_schedule, cfg.stamp_tax, trade_date)
        } else {
            Decimal::ZERO
        };
        let transfer = turnover * cfg.transfer_fee;
        commission + tax + transfer
    }

    fn update_available_position(
        &self,
        available_positions: &mut HashMap<String, Decimal>,
        instrument: &Instrument,
        quantity: Decimal,
        side: OrderSide,
    ) {
        super::core::update_available_position_by_rule(
            available_positions,
            instrument,
            quantity,
            side,
        );
    }

    fn on_day_close(
        &self,
        positions: &HashMap<String, Decimal>,
        available_positions: &mut HashMap<String, Decimal>,
        instruments: &HashMap<String, Instrument>,
    ) {
        super::core::release_locked_positions_on_day_close(
            positions,
            available_positions,
            instruments,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stock_instrument(symbol: &str, sellable_after_days: u32) -> Instrument {
        use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
        Instrument {
            core: InstrumentCore {
                symbol: symbol.to_string(),
                asset_type: crate::model::AssetType::Stock,
                market: None,
                board: None,
                multiplier: Decimal::ONE,
                margin_ratio: Decimal::ONE,
                tick_size: Decimal::from_str("0.01").unwrap(),
                lot_size: Decimal::from(100),
                min_quantity: None,
                quantity_step: None,
                sellable_after_days: Some(sellable_after_days),
                validation: ValidationFlags::default(),
                round_fill_price: None,
                volume_limit_pct: None,
            },
            kind: InstrumentKind::Stock {
                expiry_date: None,
            },
        }
    }

    #[test]
    fn simple_market_honors_per_instrument_sellable_after_days() {
        let market = SimpleMarket::from_config(SimpleMarketConfig::default());
        let mut available = HashMap::new();
        let t0 = stock_instrument("T0", 0);
        let t1 = stock_instrument("T1", 1);
        market.update_available_position(&mut available, &t0, Decimal::from(100), OrderSide::Buy);
        market.update_available_position(&mut available, &t1, Decimal::from(100), OrderSide::Buy);
        assert_eq!(available.get("T0"), Some(&Decimal::from(100)));
        assert_eq!(available.get("T1"), Some(&Decimal::from(0)));

        let positions = HashMap::from([
            ("T0".to_string(), Decimal::from(100)),
            ("T1".to_string(), Decimal::from(100)),
        ]);
        let instruments = HashMap::from([
            ("T0".to_string(), t0),
            ("T1".to_string(), t1),
        ]);
        market.on_day_close(&positions, &mut available, &instruments);
        assert_eq!(available.get("T1"), Some(&Decimal::from(100)));
        assert_eq!(available.get("T0"), Some(&Decimal::from(100)));
    }

    #[test]
    fn day_close_releases_frozen_long_positions_only() {
        let market = SimpleMarket::from_config(SimpleMarketConfig::default());
        let positions = HashMap::from([
            ("FROZEN".to_string(), Decimal::from(100)),
            ("PARTIAL".to_string(), Decimal::from(300)),
            ("FREE".to_string(), Decimal::from(200)),
            ("SHORT".to_string(), Decimal::from(-50)),
        ]);
        let mut available = HashMap::from([
            ("PARTIAL".to_string(), Decimal::from(100)),
            ("FREE".to_string(), Decimal::from(200)),
        ]);
        market.on_day_close(&positions, &mut available, &HashMap::new());
        assert_eq!(available.get("FROZEN"), Some(&Decimal::from(100)));
        assert_eq!(available.get("PARTIAL"), Some(&Decimal::from(300)));
        assert_eq!(available.get("FREE"), Some(&Decimal::from(200)));
        assert!(!available.contains_key("SHORT"));
    }
}
