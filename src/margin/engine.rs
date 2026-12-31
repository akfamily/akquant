use crate::margin::{
    FuturesMarginCalculator, LinearMarginCalculator, MarginCalculator, OptionMarginCalculator,
};
use crate::model::{AssetType, Instrument};
use rust_decimal::Decimal;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, Default)]
pub struct MarginEngine;

impl MarginEngine {
    fn stock_margin_ratio_override(
        instrument: &Instrument,
        stock_margin_ratio_override: Option<Decimal>,
    ) -> Option<Decimal> {
        if matches!(instrument.asset_type(), AssetType::Stock | AssetType::Fund) {
            return stock_margin_ratio_override;
        }
        None
    }

    fn calculate_linear_margin(
        quantity: Decimal,
        price: Decimal,
        instrument: &Instrument,
        stock_margin_ratio_override: Option<Decimal>,
    ) -> Decimal {
        if let Some(override_ratio) =
            Self::stock_margin_ratio_override(instrument, stock_margin_ratio_override)
        {
            return quantity.abs()
                * price.abs()
                * instrument.multiplier().abs()
                * override_ratio.abs();
        }
        // 股票/基金默认乘数与保证金比例都是 1: 与 LinearMarginCalculator 的
        // `checked_mul_or_cap(|q|,|p|)` 再连乘两次 1 逐位一致, 省两次查算。
        if instrument.multiplier() == Decimal::ONE && instrument.margin_ratio() == Decimal::ONE {
            return quantity
                .abs()
                .checked_mul(price.abs())
                .unwrap_or(Decimal::MAX);
        }
        LinearMarginCalculator.calculate_margin(quantity, price, instrument, None)
    }

    /// 一个标的上 `quantity` 持仓占用的保证金。
    ///
    /// `instruments` 是合约表: 期权据此找到标的合约交给卖方保证金模型, 查不到时
    /// 模型拿到的标的合约为空。
    pub fn position_margin(
        quantity: Decimal,
        price: Decimal,
        instrument: &Instrument,
        prices: &HashMap<String, Decimal>,
        instruments: &HashMap<String, Instrument>,
        stock_margin_ratio_override: Option<Decimal>,
    ) -> Decimal {
        match instrument.asset_type() {
            AssetType::Option => {
                let underlying_symbol = instrument.underlying_symbol();
                let underlying_price =
                    underlying_symbol.and_then(|symbol| prices.get(symbol.as_str()).copied());
                let underlying =
                    underlying_symbol.and_then(|symbol| instruments.get(symbol.as_str()));
                OptionMarginCalculator.calculate_margin_with_underlying(
                    quantity,
                    price,
                    instrument,
                    underlying_price,
                    underlying,
                )
            }
            AssetType::Futures => {
                FuturesMarginCalculator.calculate_margin(quantity, price, instrument, None)
            }
            AssetType::Stock | AssetType::Fund => Self::calculate_linear_margin(
                quantity,
                price,
                instrument,
                stock_margin_ratio_override,
            ),
            _ => LinearMarginCalculator.calculate_margin(quantity, price, instrument, None),
        }
    }

    pub fn used_margin(
        positions: &HashMap<String, Decimal>,
        prices: &HashMap<String, Decimal>,
        instruments: &HashMap<String, Instrument>,
        stock_margin_ratio_override: Option<Decimal>,
    ) -> Decimal {
        let mut used_margin = Decimal::ZERO;
        for (symbol, quantity) in positions {
            if quantity.is_zero() {
                continue;
            }
            let Some(price) = prices.get(symbol) else {
                continue;
            };
            let Some(instrument) = instruments.get(symbol) else {
                continue;
            };
            let margin = Self::position_margin(
                *quantity,
                *price,
                instrument,
                prices,
                instruments,
                stock_margin_ratio_override,
            );
            used_margin = used_margin.checked_add(margin).unwrap_or(Decimal::MAX);
            if used_margin == Decimal::MAX {
                break;
            }
        }
        used_margin
    }

    /// 占用保证金汇总: `option_portfolio_margin` 为 true 时期权按同标的、同到期日
    /// 做组合保证金识别(见 [`super::combo`]); 为 false 时与原单腿口径逐位一致。
    pub fn used_margin_with_options(
        positions: &HashMap<String, Decimal>,
        prices: &HashMap<String, Decimal>,
        instruments: &HashMap<String, Instrument>,
        stock_margin_ratio_override: Option<Decimal>,
        option_portfolio_margin: bool,
    ) -> Decimal {
        if option_portfolio_margin {
            super::combo::used_margin_with_combo(
                positions,
                prices,
                instruments,
                stock_margin_ratio_override,
            )
        } else {
            Self::used_margin(positions, prices, instruments, stock_margin_ratio_override)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::margin::option_model::test_support::{
        ModelOverride, UNDERLYING_FUTURES, UnderlyingFuturesModel,
    };
    use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
    use crate::model::{OptionMarginModel, OptionType};
    use rust_decimal_macros::dec;

    fn short_call_on(underlying_symbol: &str) -> Instrument {
        Instrument {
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
                strike_price: dec!(100),
                expiry_date: Some(20260101),
                underlying_symbol: underlying_symbol.to_string(),
                settlement_type: None,
                settlement_price: None,
                implied_volatility: None,
                reference_volatility: None,
            },
        }
    }

    fn futures(symbol: &str) -> Instrument {
        Instrument {
            core: InstrumentCore {
                symbol: symbol.to_string(),
                asset_type: AssetType::Futures,
                market: None,
                board: None,
                multiplier: dec!(10),
                margin_ratio: dec!(0.1),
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

    /// 卖出 2 张 OPT(标的 UL, 标的价 50)。
    fn short_option_book() -> (HashMap<String, Decimal>, HashMap<String, Decimal>) {
        let positions = HashMap::from([("OPT".to_string(), dec!(-2))]);
        let prices = HashMap::from([("OPT".to_string(), dec!(3)), ("UL".to_string(), dec!(50))]);
        (positions, prices)
    }

    #[test]
    fn used_margin_hands_underlying_instrument_to_the_option_model() {
        let _guard = ModelOverride::install(&UNDERLYING_FUTURES);
        let (positions, prices) = short_option_book();
        let instruments = HashMap::from([
            ("OPT".to_string(), short_call_on("UL")),
            ("UL".to_string(), futures("UL")),
        ]);
        // 模型只看标的合约: 标的价 50 × 标的乘数 10 × 标的保证金率 0.1 = 50, 卖出 2 张
        assert_eq!(
            MarginEngine::used_margin(&positions, &prices, &instruments, None),
            dec!(100)
        );
        assert_eq!(
            MarginEngine::position_margin(
                dec!(-2),
                dec!(3),
                &instruments["OPT"],
                &prices,
                &instruments,
                None
            ),
            dec!(100)
        );
    }

    #[test]
    fn option_model_gets_no_underlying_instrument_when_it_is_not_registered() {
        let _guard = ModelOverride::install(&UNDERLYING_FUTURES);
        let (positions, prices) = short_option_book();
        // 标的有行情但没登记合约
        let instruments = HashMap::from([("OPT".to_string(), short_call_on("UL"))]);
        assert_eq!(
            MarginEngine::used_margin(&positions, &prices, &instruments, None),
            UnderlyingFuturesModel::WITHOUT_UNDERLYING * dec!(2)
        );
    }

    #[test]
    fn builtin_models_ignore_the_underlying_instrument() {
        let (positions, prices) = short_option_book();
        let with_underlying = HashMap::from([
            ("OPT".to_string(), short_call_on("UL")),
            ("UL".to_string(), futures("UL")),
        ]);
        let without_underlying = HashMap::from([("OPT".to_string(), short_call_on("UL"))]);
        // 深度虚值认购: (3 + max(50 × 0.12 − 50, 50 × 0.07)) × 100 × 2
        for instruments in [&with_underlying, &without_underlying] {
            assert_eq!(
                MarginEngine::used_margin(&positions, &prices, instruments, None),
                dec!(1300)
            );
        }
    }
}
