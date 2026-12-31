use super::option_model::{
    OptionMarginContext, OptionShortMarginModel, RATIO, short_margin_model_for,
};
use crate::model::Instrument;
use rust_decimal::Decimal;

pub(super) fn checked_mul_or_cap(lhs: Decimal, rhs: Decimal) -> Decimal {
    lhs.checked_mul(rhs).unwrap_or(Decimal::MAX)
}

pub(super) fn checked_add_or_cap(lhs: Decimal, rhs: Decimal) -> Decimal {
    lhs.checked_add(rhs).unwrap_or(Decimal::MAX)
}

pub(super) fn checked_sub_or_zero(lhs: Decimal, rhs: Decimal) -> Decimal {
    lhs.checked_sub(rhs)
        .unwrap_or(Decimal::ZERO)
        .max(Decimal::ZERO)
}

/// Trait for calculating margin requirements for a position.
pub trait MarginCalculator: Send + Sync {
    /// Calculate the margin required for a position.
    ///
    /// # Arguments
    /// * `quantity` - The position quantity (positive for long, negative for short).
    /// * `price` - The current price of the instrument.
    /// * `instrument` - The instrument details.
    /// * `underlying_price` - The price of the underlying asset (optional, for derivatives).
    ///
    /// # Returns
    /// The required margin amount (always non-negative).
    fn calculate_margin(
        &self,
        quantity: Decimal,
        price: Decimal,
        instrument: &Instrument,
        underlying_price: Option<Decimal>,
    ) -> Decimal;
}

/// Default calculator for linear instruments (Stocks, Funds).
/// Margin = Quantity * Price * Multiplier * MarginRatio
#[derive(Debug, Clone, Copy, Default)]
pub struct LinearMarginCalculator;

impl MarginCalculator for LinearMarginCalculator {
    fn calculate_margin(
        &self,
        quantity: Decimal,
        price: Decimal,
        instrument: &Instrument,
        _underlying_price: Option<Decimal>,
    ) -> Decimal {
        let multiplier = instrument.multiplier().abs();
        let margin_ratio = instrument.margin_ratio().abs();
        let notional = checked_mul_or_cap(quantity.abs(), price.abs());
        let gross = checked_mul_or_cap(notional, multiplier);
        checked_mul_or_cap(gross, margin_ratio)
    }
}

/// Calculator for Futures.
/// Same as Linear, but conceptually distinct for potential future complexity (e.g. spread margin).
#[derive(Debug, Clone, Copy, Default)]
pub struct FuturesMarginCalculator;

impl MarginCalculator for FuturesMarginCalculator {
    fn calculate_margin(
        &self,
        quantity: Decimal,
        price: Decimal,
        instrument: &Instrument,
        _underlying_price: Option<Decimal>,
    ) -> Decimal {
        let multiplier = instrument.multiplier().abs();
        let margin_ratio = instrument.margin_ratio().abs();
        let notional = checked_mul_or_cap(quantity.abs(), price.abs());
        let gross = checked_mul_or_cap(notional, multiplier);
        checked_mul_or_cap(gross, margin_ratio)
    }
}

/// Calculator for Options.
///
/// - Long (the buyer): the full premium, `price * multiplier * quantity`. The
///   buyer pays it up front, so it is held exactly like a stock bought in a cash
///   account: opening a long needs the premium in available funds, a resting buy
///   freezes it, and a held long's market value is not free funds for new orders.
/// - Short (the writer): the per-contract margin of the instrument's
///   [`OptionShortMarginModel`], times the quantity. When the instrument is not an
///   option or the underlying has no price, the `RATIO` model is used whatever
///   model the instrument selects.
#[derive(Debug, Clone, Copy, Default)]
pub struct OptionMarginCalculator;

impl OptionMarginCalculator {
    /// Same as [`MarginCalculator::calculate_margin`], with the underlying
    /// instrument (if it is known) handed on to the short margin model.
    pub fn calculate_margin_with_underlying(
        &self,
        quantity: Decimal,
        price: Decimal,
        instrument: &Instrument,
        underlying_price: Option<Decimal>,
        underlying: Option<&Instrument>,
    ) -> Decimal {
        if quantity > Decimal::ZERO {
            let premium = checked_mul_or_cap(quantity, price.abs());
            return checked_mul_or_cap(premium, instrument.multiplier().abs());
        }

        let ctx = OptionMarginContext {
            option: instrument,
            option_price: price.abs(),
            underlying_price: underlying_price.map(|value| value.abs()),
            underlying,
        };
        let model: &dyn OptionShortMarginModel =
            if instrument.option_type().is_none() || ctx.underlying_price.is_none() {
                &RATIO
            } else {
                short_margin_model_for(instrument)
            };
        checked_mul_or_cap(model.margin_per_contract(&ctx), quantity.abs())
    }
}

impl MarginCalculator for OptionMarginCalculator {
    fn calculate_margin(
        &self,
        quantity: Decimal,
        price: Decimal,
        instrument: &Instrument,
        underlying_price: Option<Decimal>,
    ) -> Decimal {
        self.calculate_margin_with_underlying(quantity, price, instrument, underlying_price, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
    use crate::model::types::{AssetType, OptionMarginModel, OptionType};
    use rust_decimal_macros::dec;

    #[test]
    fn linear_margin_caps_on_overflow() {
        let instrument = Instrument {
            core: InstrumentCore {
                symbol: "FUT".to_string(),
                asset_type: AssetType::Futures,
                market: None,
                board: None,
                multiplier: Decimal::MAX,
                margin_ratio: Decimal::MAX,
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
        };

        let calc = LinearMarginCalculator;
        let margin = calc.calculate_margin(Decimal::MAX, Decimal::MAX, &instrument, None);
        assert_eq!(margin, Decimal::MAX);
    }

    #[test]
    fn option_margin_caps_on_overflow() {
        let instrument = Instrument {
            core: InstrumentCore {
                symbol: "OPT".to_string(),
                asset_type: AssetType::Option,
                market: None,
                board: None,
                multiplier: Decimal::MAX,
                margin_ratio: Decimal::MAX,
                tick_size: Decimal::ONE,
                lot_size: Decimal::ONE,
                min_quantity: None,
                quantity_step: None,
                sellable_after_days: Some(0),
                validation: ValidationFlags::default(),
                round_fill_price: None,
                volume_limit_pct: None,
            },
            kind: InstrumentKind::Option {
                option_margin_model: OptionMarginModel::Ratio,
                option_type: OptionType::Call,
                strike_price: Decimal::ZERO,
                expiry_date: Some(0),
                underlying_symbol: "UL".to_string(),
                settlement_type: None,
                settlement_price: None,
                implied_volatility: None,
                reference_volatility: None,
            },
        };

        let calc = OptionMarginCalculator;
        let margin = calc.calculate_margin(
            Decimal::NEGATIVE_ONE,
            Decimal::MAX,
            &instrument,
            Some(Decimal::MAX),
        );
        assert_eq!(margin, Decimal::MAX);
    }

    #[test]
    fn option_margin_uses_china_single_leg_formula() {
        let instrument = Instrument {
            core: InstrumentCore {
                symbol: "OPT".to_string(),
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
                option_margin_model: OptionMarginModel::ChinaSingleLeg,
                option_type: OptionType::Call,
                strike_price: dec!(105),
                expiry_date: Some(20260101),
                underlying_symbol: "UL".to_string(),
                settlement_type: None,
                settlement_price: None,
                implied_volatility: None,
                reference_volatility: None,
            },
        };

        let calc = OptionMarginCalculator;
        let margin = calc.calculate_margin(dec!(-2), dec!(3), &instrument, Some(dec!(100)));
        assert_eq!(margin, dec!(2000));
    }

    #[test]
    fn option_margin_uses_china_single_leg_put_floor() {
        let instrument = Instrument {
            core: InstrumentCore {
                symbol: "OPT".to_string(),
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
                option_margin_model: OptionMarginModel::ChinaSingleLeg,
                option_type: OptionType::Put,
                strike_price: dec!(100),
                expiry_date: Some(20260101),
                underlying_symbol: "UL".to_string(),
                settlement_type: None,
                settlement_price: None,
                implied_volatility: None,
                reference_volatility: None,
            },
        };

        let calc = OptionMarginCalculator;
        let margin = calc.calculate_margin(dec!(-1), dec!(4), &instrument, Some(dec!(110)));
        assert_eq!(margin, dec!(1100));
    }

    #[test]
    fn option_margin_uses_us_broker_vol_adjusted_formula() {
        let instrument = Instrument {
            core: InstrumentCore {
                symbol: "OPT".to_string(),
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
        };

        let calc = OptionMarginCalculator;
        let margin = calc.calculate_margin(dec!(-1), dec!(4), &instrument, Some(dec!(95)));
        assert_eq!(margin, dec!(5750));
    }

    #[test]
    fn option_margin_vol_adjustment_grows_with_implied_volatility() {
        let base_core = InstrumentCore {
            symbol: "OPT".to_string(),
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
        };
        let base_option = InstrumentKind::Option {
            option_margin_model: OptionMarginModel::USBrokerSingleLegVolAdjusted,
            option_type: OptionType::Call,
            strike_price: dec!(105),
            expiry_date: Some(20260101),
            underlying_symbol: "UL".to_string(),
            settlement_type: None,
            settlement_price: None,
            implied_volatility: Some(dec!(0.1)),
            reference_volatility: Some(dec!(0.2)),
        };
        let low_vol_instrument = Instrument {
            core: base_core.clone(),
            kind: base_option.clone(),
        };
        let mut high_vol_option = base_option;
        if let InstrumentKind::Option {
            implied_volatility, ..
        } = &mut high_vol_option
        {
            *implied_volatility = Some(dec!(0.4));
        }
        let high_vol_instrument = Instrument {
            core: base_core,
            kind: high_vol_option,
        };

        let calc = OptionMarginCalculator;
        let low_margin =
            calc.calculate_margin(dec!(-1), dec!(3), &low_vol_instrument, Some(dec!(100)));
        let high_margin =
            calc.calculate_margin(dec!(-1), dec!(3), &high_vol_instrument, Some(dec!(100)));

        assert_eq!(low_margin, dec!(2700));
        assert_eq!(high_margin, dec!(5400));
        assert!(high_margin > low_margin);
    }

    #[test]
    fn long_option_margin_is_full_premium_under_every_model() {
        for model in [
            OptionMarginModel::Ratio,
            OptionMarginModel::ChinaSingleLeg,
            OptionMarginModel::USBrokerSingleLeg,
            OptionMarginModel::USBrokerSingleLegVolAdjusted,
        ] {
            let instrument = Instrument {
                core: InstrumentCore {
                    symbol: "OPT".to_string(),
                    asset_type: AssetType::Option,
                    market: None,
                    board: None,
                    multiplier: dec!(10000),
                    margin_ratio: dec!(0.35),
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
                    option_margin_model: model,
                    option_type: OptionType::Call,
                    strike_price: dec!(3),
                    expiry_date: Some(20260101),
                    underlying_symbol: "UL".to_string(),
                    settlement_type: None,
                    settlement_price: None,
                    implied_volatility: Some(dec!(0.3)),
                    reference_volatility: Some(dec!(0.2)),
                },
            };
            let calc = OptionMarginCalculator;
            // 权利金 0.1 × 乘数 10000 × 5 张, 与标的价格、保证金模型无关
            for underlying in [None, Some(dec!(3.2))] {
                assert_eq!(
                    calc.calculate_margin(dec!(5), dec!(0.1), &instrument, underlying),
                    dec!(5000)
                );
            }
        }
    }
}
