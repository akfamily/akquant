//! 期权组合保证金(阶段 1): 同一标的、同一到期日的期权持仓按交易所组合策略合并计保证金。
//!
//! 覆盖沪深 ETF 期权与中金所股指期权的组合策略:
//!
//! - 垂直价差(认购牛市/熊市价差、认沽牛市/熊市价差): 风险保证金 = 行权价差 × 乘数,
//!   能由长腿完全覆盖的价差(认购牛市、认沽熊市)为 0;
//! - 跨式空头(同到期、同行权价的卖认购 + 卖认沽)与宽跨式空头(卖高行权价认购 +
//!   卖低行权价认沽): `max(认购单腿保证金, 认沽单腿保证金) + 保证金较低的成分合约
//!   权利金 × 乘数`。
//!
//! 多头腿始终按权利金市值占用保证金——与单腿口径(`OptionMarginCalculator` 的多头
//! 分支)一致, 组合优惠只作用于卖方风险保证金。自动识别顺序: 先同类型垂直价差(用长腿
//! 对冲同类型短腿), 再对剩余空头配跨式/宽跨式, 仍剩余的退回单腿卖方保证金。
//!
//! 参考: 上交所/中国结算《股票期权组合策略业务指引》、中金所股指期权组合保证金规则。
//! 权利金取当前期权价(引擎不保存昨结算价)。

use super::calculator::OptionMarginCalculator;
use super::engine::MarginEngine;
use crate::model::{AssetType, Instrument, OptionType};
use rust_decimal::Decimal;
use std::collections::HashMap;

/// 期权组合分组键: (标的代码, 到期日 YYYYMMDD)。
type GroupKey = (String, u32);

struct OptionLeg {
    symbol: String,
    option_type: OptionType,
    strike: Decimal,
    multiplier: Decimal,
    /// 带符号持仓: 正=多头, 负=空头
    quantity: Decimal,
    /// 期权价格(取绝对值)
    price: Decimal,
    /// 卖出一张的单腿保证金(含标的合约与标的价格上下文)
    short_margin_per_contract: Decimal,
    /// 尚未配对的数量(绝对值)
    remaining: Decimal,
}

fn checked_add(a: Decimal, b: Decimal) -> Decimal {
    a.checked_add(b).unwrap_or(Decimal::MAX)
}

fn checked_mul(a: Decimal, b: Decimal) -> Decimal {
    a.checked_mul(b).unwrap_or(Decimal::MAX)
}

/// 打开组合保证金开关后, 一组持仓的占用保证金: 非期权与信息不全的期权按单腿原口径,
/// 其余按同标的、同到期日分组做组合识别。
pub(crate) fn used_margin_with_combo(
    positions: &HashMap<String, Decimal>,
    prices: &HashMap<String, Decimal>,
    instruments: &HashMap<String, Instrument>,
    stock_margin_ratio_override: Option<Decimal>,
) -> Decimal {
    let mut used = Decimal::ZERO;
    let mut groups: HashMap<GroupKey, Vec<OptionLeg>> = HashMap::new();

    for (symbol, quantity) in positions.iter() {
        if quantity.is_zero() {
            continue;
        }
        let Some(price) = prices.get(symbol).copied() else {
            continue;
        };
        let Some(instrument) = instruments.get(symbol) else {
            continue;
        };

        let group_key = if instrument.asset_type() == AssetType::Option {
            match (
                instrument.underlying_symbol(),
                instrument.expiry_date(),
                instrument.option_type(),
            ) {
                (Some(underlying), Some(expiry), Some(_)) if !underlying.is_empty() => {
                    Some((underlying.clone(), expiry))
                }
                _ => None,
            }
        } else {
            None
        };

        let Some(key) = group_key else {
            // 非期权或信息不全的期权: 按单腿口径累加
            let margin = MarginEngine::position_margin(
                *quantity,
                price,
                instrument,
                prices,
                instruments,
                stock_margin_ratio_override,
            );
            used = checked_add(used, margin);
            if used == Decimal::MAX {
                return used;
            }
            continue;
        };

        let underlying_price = instrument
            .underlying_symbol()
            .and_then(|us| prices.get(us.as_str()).copied());
        let underlying = instrument
            .underlying_symbol()
            .and_then(|us| instruments.get(us.as_str()));
        let short_margin_per_contract = OptionMarginCalculator.calculate_margin_with_underlying(
            -Decimal::ONE,
            price,
            instrument,
            underlying_price,
            underlying,
        );
        let leg = OptionLeg {
            symbol: symbol.clone(),
            option_type: instrument
                .option_type()
                .expect("上面已确认是带期权类型的期权"),
            strike: instrument.strike_price().unwrap_or(Decimal::ZERO),
            multiplier: instrument.multiplier().abs(),
            quantity: *quantity,
            price: price.abs(),
            short_margin_per_contract,
            remaining: quantity.abs(),
        };
        groups.entry(key).or_default().push(leg);
    }

    for mut legs in groups.into_values() {
        let margin = group_margin(&mut legs);
        used = checked_add(used, margin);
        if used == Decimal::MAX {
            return used;
        }
    }
    used
}

fn group_margin(legs: &mut [OptionLeg]) -> Decimal {
    let mut total = Decimal::ZERO;
    // 多头腿始终按权利金市值占用保证金(与单腿口径一致)
    for leg in legs.iter() {
        if leg.quantity > Decimal::ZERO {
            let premium = checked_mul(
                checked_mul(leg.quantity, leg.price),
                leg.multiplier,
            );
            total = checked_add(total, premium);
        }
    }
    // 1. 垂直价差: 认购、认沽分别用长腿对冲同类短腿
    total = checked_add(total, match_vertical(legs, OptionType::Call));
    total = checked_add(total, match_vertical(legs, OptionType::Put));
    // 2. 剩余空头: 跨式/宽跨式
    total = checked_add(total, match_short_straddles(legs));
    // 3. 仍未配对的空头: 单腿卖方保证金
    for leg in legs.iter() {
        if leg.quantity < Decimal::ZERO && leg.remaining > Decimal::ZERO {
            total = checked_add(
                total,
                checked_mul(leg.remaining, leg.short_margin_per_contract),
            );
        }
    }
    total
}

/// 同类型(认购/认沽)长腿与短腿配垂直价差, 返回这部分的风险保证金。
///
/// 配对总是为每一张短腿挑最优的长腿: 认购优先选行权价不高于短腿的最大长腿行权价
/// (零成本), 否则选价差最窄的; 认沽镜像(优先选行权价不低于短腿的最小长腿行权价)。
fn match_vertical(legs: &mut [OptionLeg], option_type: OptionType) -> Decimal {
    let mut risk = Decimal::ZERO;
    let mut short_indices: Vec<usize> = (0..legs.len())
        .filter(|&i| legs[i].option_type == option_type && legs[i].quantity < Decimal::ZERO)
        .collect();
    short_indices.sort_by(|&a, &b| {
        legs[a]
            .strike
            .cmp(&legs[b].strike)
            .then_with(|| legs[a].symbol.cmp(&legs[b].symbol))
    });
    for si in short_indices {
        while legs[si].remaining > Decimal::ZERO {
            let short_strike = legs[si].strike;
            let candidate = (0..legs.len())
                .filter(|&i| {
                    legs[i].option_type == option_type
                        && legs[i].quantity > Decimal::ZERO
                        && legs[i].remaining > Decimal::ZERO
                })
                .min_by(|&a, &b| {
                    let rank = |li: usize| -> (u8, Decimal) {
                        let long_strike = legs[li].strike;
                        match option_type {
                            OptionType::Call => {
                                if long_strike <= short_strike {
                                    (0, -long_strike)
                                } else {
                                    (1, long_strike)
                                }
                            }
                            OptionType::Put => {
                                if long_strike >= short_strike {
                                    (0, long_strike)
                                } else {
                                    (1, -long_strike)
                                }
                            }
                        }
                    };
                    rank(a)
                        .cmp(&rank(b))
                        .then_with(|| legs[a].symbol.cmp(&legs[b].symbol))
                });
            let Some(li) = candidate else {
                break;
            };
            let matched = legs[si].remaining.min(legs[li].remaining);
            let width = match option_type {
                OptionType::Call => (legs[li].strike - short_strike).max(Decimal::ZERO),
                OptionType::Put => (short_strike - legs[li].strike).max(Decimal::ZERO),
            };
            let pair_margin = checked_mul(width, legs[si].multiplier);
            risk = checked_add(risk, checked_mul(pair_margin, matched));
            legs[si].remaining -= matched;
            legs[li].remaining -= matched;
        }
    }
    risk
}

/// 剩余空头认购与空头认沽配跨式/宽跨式, 返回这部分的风险保证金。
///
/// 宽跨式要求卖认购行权价 >= 卖认沽行权价(相等即跨式); 每张卖认购优先配行权价
/// 最接近(不高于它)的剩余卖认沽。
fn match_short_straddles(legs: &mut [OptionLeg]) -> Decimal {
    let mut risk = Decimal::ZERO;
    let mut call_indices: Vec<usize> = (0..legs.len())
        .filter(|&i| legs[i].option_type == OptionType::Call && legs[i].quantity < Decimal::ZERO)
        .collect();
    call_indices.sort_by(|&a, &b| {
        legs[a]
            .strike
            .cmp(&legs[b].strike)
            .then_with(|| legs[a].symbol.cmp(&legs[b].symbol))
    });
    for ci in call_indices {
        while legs[ci].remaining > Decimal::ZERO {
            let call_strike = legs[ci].strike;
            let candidate = (0..legs.len())
                .filter(|&i| {
                    legs[i].option_type == OptionType::Put
                        && legs[i].quantity < Decimal::ZERO
                        && legs[i].remaining > Decimal::ZERO
                        && legs[i].strike <= call_strike
                })
                .max_by(|&a, &b| {
                    legs[a]
                        .strike
                        .cmp(&legs[b].strike)
                        .then_with(|| legs[b].symbol.cmp(&legs[a].symbol))
                });
            let Some(pi) = candidate else {
                break;
            };
            let matched = legs[ci].remaining.min(legs[pi].remaining);
            let call_margin = legs[ci].short_margin_per_contract;
            let put_margin = legs[pi].short_margin_per_contract;
            let multiplier = legs[ci].multiplier;
            let pair_margin = if call_margin > put_margin {
                // 保证金较高的是认购, 加计保证金较低的认沽权利金
                checked_add(call_margin, checked_mul(legs[pi].price, multiplier))
            } else if put_margin > call_margin {
                checked_add(put_margin, checked_mul(legs[ci].price, multiplier))
            } else {
                // 两腿单腿保证金相等: 取较低的一腿权利金加计
                checked_add(
                    call_margin,
                    checked_mul(legs[ci].price.min(legs[pi].price), multiplier),
                )
            };
            risk = checked_add(risk, checked_mul(pair_margin, matched));
            legs[ci].remaining -= matched;
            legs[pi].remaining -= matched;
        }
    }
    risk
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
    use crate::model::OptionMarginModel;
    use rust_decimal_macros::dec;

    fn option(
        symbol: &str,
        option_type: OptionType,
        strike: Decimal,
        expiry: u32,
    ) -> Instrument {
        Instrument {
            core: InstrumentCore {
                symbol: symbol.to_string(),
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
                option_type,
                strike_price: strike,
                expiry_date: Some(expiry),
                underlying_symbol: "UL".to_string(),
                settlement_type: None,
                settlement_price: None,
                implied_volatility: None,
                reference_volatility: None,
            },
        }
    }

    fn underlying() -> Instrument {
        Instrument {
            core: InstrumentCore {
                symbol: "UL".to_string(),
                asset_type: AssetType::Stock,
                market: None,
                board: None,
                multiplier: Decimal::ONE,
                margin_ratio: Decimal::ONE,
                tick_size: dec!(0.01),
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

    /// 建一组合约与持仓: legs = [(symbol, CALL/PUT, strike, price, qty)].
    fn book(
        legs: &[(&str, OptionType, Decimal, Decimal, Decimal)],
    ) -> (
        HashMap<String, Decimal>,
        HashMap<String, Decimal>,
        HashMap<String, Instrument>,
    ) {
        let mut positions = HashMap::new();
        let mut prices = HashMap::from([("UL".to_string(), dec!(100))]);
        let mut instruments = HashMap::from([("UL".to_string(), underlying())]);
        for (symbol, option_type, strike, price, qty) in legs {
            positions.insert((*symbol).to_string(), *qty);
            prices.insert((*symbol).to_string(), *price);
            instruments.insert(
                (*symbol).to_string(),
                option(symbol, *option_type, *strike, 20231215),
            );
        }
        (positions, prices, instruments)
    }

    fn combo_margin(
        legs: &[(&str, OptionType, Decimal, Decimal, Decimal)],
    ) -> Decimal {
        let (positions, prices, instruments) = book(legs);
        used_margin_with_combo(&positions, &prices, &instruments, None)
    }

    fn single_margin(
        legs: &[(&str, OptionType, Decimal, Decimal, Decimal)],
    ) -> Decimal {
        let (positions, prices, instruments) = book(legs);
        MarginEngine::used_margin(&positions, &prices, &instruments, None)
    }

    #[test]
    fn disabled_path_matches_single_leg_sum() {
        let legs = [
            ("C", OptionType::Call, dec!(100), dec!(3), dec!(-1)),
            ("P", OptionType::Put, dec!(100), dec!(2), dec!(-1)),
        ];
        let (positions, prices, instruments) = book(&legs);
        assert_eq!(
            MarginEngine::used_margin_with_options(&positions, &prices, &instruments, None, false),
            MarginEngine::used_margin(&positions, &prices, &instruments, None)
        );
        assert_eq!(single_margin(&legs), dec!(2900));
    }

    #[test]
    fn short_straddle_uses_max_margin_plus_lower_margin_leg_premium() {
        let legs = [
            ("C", OptionType::Call, dec!(100), dec!(3), dec!(-1)),
            ("P", OptionType::Put, dec!(100), dec!(2), dec!(-1)),
        ];
        // 卖购 1500, 卖沽 1400 -> max 1500 + 认沽权利金 2×100
        assert_eq!(combo_margin(&legs), dec!(1700));
    }

    #[test]
    fn short_strangle_requires_call_strike_at_or_above_put_strike() {
        let legs = [
            ("C", OptionType::Call, dec!(105), dec!(2), dec!(-1)),
            ("P", OptionType::Put, dec!(95), dec!(1), dec!(-1)),
        ];
        // 卖购 900, 卖沽 800 -> max 900 + 认沽权利金 1×100
        assert_eq!(combo_margin(&legs), dec!(1000));
        // 反向(卖购行权价低于卖认沽): 不构成宽跨式, 退回单腿相加
        let reversed = [
            ("C", OptionType::Call, dec!(95), dec!(3), dec!(-1)),
            ("P", OptionType::Put, dec!(105), dec!(3), dec!(-1)),
        ];
        assert_eq!(combo_margin(&reversed), single_margin(&reversed));
    }

    #[test]
    fn vertical_spreads() {
        // 认购牛市价差: 买 95 + 卖 105 -> 风险保证金 0 + 长腿权利金 400
        let bull_call = [
            ("C1", OptionType::Call, dec!(95), dec!(4), dec!(1)),
            ("C2", OptionType::Call, dec!(105), dec!(2), dec!(-1)),
        ];
        assert_eq!(combo_margin(&bull_call), dec!(400));
        // 认购熊市价差: 卖 95 + 买 105 -> (105-95)×100 + 长腿 100
        let bear_call = [
            ("C1", OptionType::Call, dec!(95), dec!(3), dec!(-1)),
            ("C2", OptionType::Call, dec!(105), dec!(1), dec!(1)),
        ];
        assert_eq!(combo_margin(&bear_call), dec!(1100));
        // 认沽牛市价差: 卖 105 + 买 95 -> (105-95)×100 + 长腿 100
        let bull_put = [
            ("P1", OptionType::Put, dec!(105), dec!(3), dec!(-1)),
            ("P2", OptionType::Put, dec!(95), dec!(1), dec!(1)),
        ];
        assert_eq!(combo_margin(&bull_put), dec!(1100));
        // 认沽熊市价差: 买 105 + 卖 95 -> 0 + 长腿权利金 300
        let bear_put = [
            ("P1", OptionType::Put, dec!(105), dec!(3), dec!(1)),
            ("P2", OptionType::Put, dec!(95), dec!(0.5), dec!(-1)),
        ];
        assert_eq!(combo_margin(&bear_put), dec!(300));
    }

    #[test]
    fn unmatched_shorts_fall_back_to_single_leg() {
        let legs = [
            ("C1", OptionType::Call, dec!(95), dec!(3), dec!(-2)),
            ("C2", OptionType::Call, dec!(105), dec!(1), dec!(1)),
        ];
        // 1 对熊市价差 1000 + 剩 1 张卖购单腿 1500 + 长腿权利金 100
        assert_eq!(combo_margin(&legs), dec!(2600));
    }

    #[test]
    fn legs_differing_in_expiry_or_underlying_are_not_combined() {
        let (positions, prices, mut instruments) = book(&[
            ("C", OptionType::Call, dec!(100), dec!(3), dec!(-1)),
            ("P", OptionType::Put, dec!(100), dec!(2), dec!(-1)),
        ]);
        if let InstrumentKind::Option { expiry_date, .. } = &mut instruments.get_mut("P").unwrap().kind {
            *expiry_date = Some(20231222);
        }
        assert_eq!(
            used_margin_with_combo(&positions, &prices, &instruments, None),
            dec!(2900)
        );
        // 同一到期但标的不同也不组合
        let (positions2, mut prices2, mut instruments2) = book(&[
            ("C", OptionType::Call, dec!(100), dec!(3), dec!(-1)),
            ("P", OptionType::Put, dec!(100), dec!(2), dec!(-1)),
        ]);
        if let InstrumentKind::Option { underlying_symbol, .. } = &mut instruments2.get_mut("P").unwrap().kind {
            *underlying_symbol = "UL2".to_string();
        }
        prices2.insert("UL2".to_string(), dec!(100));
        assert_eq!(
            used_margin_with_combo(&positions2, &prices2, &instruments2, None),
            dec!(2900)
        );
    }

    #[test]
    fn non_option_positions_are_counted_in_the_same_pass() {
        let (mut positions, prices, mut instruments) = book(&[
            ("C", OptionType::Call, dec!(100), dec!(3), dec!(-1)),
            ("P", OptionType::Put, dec!(100), dec!(2), dec!(-1)),
        ]);
        positions.insert("UL".to_string(), dec!(10));
        instruments.insert("FUT".to_string(), underlying());
        // UL 标的持仓(现金口径全额市值): 10 × 100 = 1000, 加跨式组合 1700
        assert_eq!(
            used_margin_with_combo(&positions, &prices, &instruments, None),
            dec!(2700)
        );
    }
}
