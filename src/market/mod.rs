pub mod china;
pub mod core;
pub mod corporate_action;
pub mod fee_override;
pub mod fund;
pub mod futures;
pub mod manager;
pub mod option;
pub mod simple;
pub mod stock;

pub use china::{ChinaMarket, ChinaMarketConfig};
pub use core::{MarketConfig, MarketModel};
pub use simple::{SimpleMarket, SimpleMarketConfig};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{AssetType, Instrument, OrderSide};
    use rust_decimal::Decimal;
    use rust_decimal::prelude::*;

    #[test]
    #[should_panic(expected = "Futures market configuration not found")]
    fn test_china_market_missing_config_panic() {
        // Create config with only Stock enabled
        let config = ChinaMarketConfig {
            stock: Some(stock::StockConfig::default()),
            ..Default::default()
        };
        // futures is None by default

        let market = ChinaMarket::from_config(config);

        // Create a Futures instrument
        use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
        let instr = Instrument {
            core: InstrumentCore {
                symbol: "IF2206".to_string(),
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
        };

        // This should panic because futures config is missing
        market.calculate_commission(
            &instr,
            OrderSide::Buy,
            Decimal::from(4000),
            Decimal::from(1),
            Decimal::ZERO,
        );
    }

    #[test]
    fn test_china_market_futures_fee_by_prefix() {
        let mut config = ChinaMarketConfig {
            futures: Some(futures::FuturesConfig::default()),
            ..Default::default()
        };
        config.futures_fee_by_prefix.push((
            "RB".to_string(),
            futures::FuturesConfig {
                commission_mode: stock::CommissionMode::Percent,
                commission_rate: Decimal::from_str("0.0005").unwrap(),
            },
        ));

        let market = ChinaMarket::from_config(config);
        use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
        let instr = Instrument {
            core: InstrumentCore {
                symbol: "RB2310".to_string(),
                asset_type: AssetType::Futures,
                market: None,
                board: None,
                multiplier: Decimal::from(10),
                margin_ratio: Decimal::from_str("0.1").unwrap(),
                tick_size: Decimal::from_str("1").unwrap(),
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
        };

        let commission = market.calculate_commission(
            &instr,
            OrderSide::Buy,
            Decimal::from(3500),
            Decimal::from(2),
            Decimal::ZERO,
        );
        assert_eq!(commission, Decimal::from_str("35").unwrap());
    }

    #[test]
    fn test_china_market_options_fee_by_prefix() {
        let mut config = ChinaMarketConfig {
            option: Some(option::OptionConfig::default()),
            ..Default::default()
        };
        config.options_fee_by_prefix.push((
            "OPT".to_string(),
            option::OptionConfig {
                commission_per_contract: Decimal::from(12),
                ..Default::default()
            },
        ));

        let market = ChinaMarket::from_config(config);
        use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
        let instr = Instrument {
            core: InstrumentCore {
                symbol: "OPT_510050_C_202601".to_string(),
                asset_type: AssetType::Option,
                market: None,
                board: None,
                multiplier: Decimal::from(1),
                margin_ratio: Decimal::from_str("0.2").unwrap(),
                tick_size: Decimal::from_str("0.0001").unwrap(),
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
                option_type: crate::model::OptionType::Call,
                strike_price: Decimal::from(2),
                expiry_date: Some(20260131),
                underlying_symbol: "510050.SH".to_string(),
                settlement_type: None,
                settlement_price: None,
                implied_volatility: None,
                reference_volatility: None,
            },
        };

        let commission = market.calculate_commission(
            &instr,
            OrderSide::Buy,
            Decimal::from_str("0.1234").unwrap(),
            Decimal::from(3),
            Decimal::ZERO,
        );
        assert_eq!(commission, Decimal::from_str("40.8").unwrap());
    }
}
