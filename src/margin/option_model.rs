//! 期权卖方保证金模型。
//!
//! 期权**卖方**一张合约要占多少保证金, 由一个 [`OptionShortMarginModel`] 决定。
//! 买方恒为全额权利金、数量相乘、溢出封顶、以及“不是期权或没有标的价格时退回
//! 比例口径”都由 [`OptionMarginCalculator`](super::OptionMarginCalculator)
//! 统一处理, 不经过模型。
//!
//! # 新增一个模型要改哪些地方
//!
//! 1. **实现**: 在本文件写一个单元结构体并实现 [`OptionShortMarginModel`]
//!    (`name` 用全大写下划线写法; `margin_per_contract` 返回一张的金额)。
//! 2. **登记**: 把它的静态实例加进本文件的 [`BUILTIN_MODELS`]。
//! 3. **枚举与名字的映射**: 给 `crate::model::types::OptionMarginModel` 加一个
//!    枚举值, 并在本文件的 `OptionMarginModel::short_margin_model` 里映射到第 1
//!    步的实例。
//! 4. **Python 侧的名字**: 合约上存的是这个枚举, 所以把名字解析成枚举的地方都要
//!    同步加上新名字——在 `python/akquant` 下搜索一个已有的名字(例如
//!    `CHINA_SINGLE_LEG`)即可找全:
//!    - `config.py`: 类型标注里的取值、同名的字符串枚举、取值校验集合;
//!    - `backtest/engine.py`: `_option_margin_model_to_upper_name` 与两处同名的
//!      `_parse_option_margin_model`;
//!    - `strategy.py` 里的名字列表、`akquant.pyi`。
//! 5. **文档**: 中英文 `reference/api.md` 的取值说明。
//!
//! 模型的结果一旦对外发布就属于回测规则: 改动已有模型的公式、系数或回退方式
//! 都要升规则版本。

use super::calculator::{checked_add_or_cap, checked_mul_or_cap, checked_sub_or_zero};
use crate::model::{Instrument, OptionMarginModel, OptionType};
use rust_decimal::Decimal;

/// 交给保证金模型的只读输入。
#[derive(Debug, Clone, Copy)]
pub struct OptionMarginContext<'a> {
    /// 要算保证金的合约。经由计算器调用时, 除 `RATIO` 外的模型拿到的一定是期权;
    /// `RATIO` 还充当回退口径, 可能拿到不是期权的合约。
    pub option: &'a Instrument,
    /// 期权价格(已取绝对值)。
    pub option_price: Decimal,
    /// 标的价格(已取绝对值); 行情里没有标的时为 `None`。经由计算器调用时,
    /// 除 `RATIO` 外的模型拿到的一定是 `Some`。
    pub underlying_price: Option<Decimal>,
    /// 标的合约; 合约表里查不到时为 `None`, 由模型自行决定怎样回退。
    pub underlying: Option<&'a Instrument>,
}

/// 期权卖方保证金模型: 卖出**一张**要占多少保证金。
pub trait OptionShortMarginModel: Send + Sync {
    /// 模型名(全大写下划线写法), 与合约配置里 `option_margin_model` 的取值一致。
    fn name(&self) -> &'static str;

    /// 卖方一张合约的保证金: 金额, **已乘合约乘数**, 不含数量(数量由计算器乘)。
    ///
    /// 返回值应当非负; 中间结果溢出时按 `Decimal::MAX` 封顶, 不得 panic。
    fn margin_per_contract(&self, ctx: &OptionMarginContext<'_>) -> Decimal;
}

/// 比例口径的一张保证金: 有标的价格时为 `(期权价 + 标的价 × 保证金率) × 乘数`,
/// 没有(或为 0)时为 `期权价 × (1 + 保证金率) × 乘数`。
fn ratio_margin_per_contract(ctx: &OptionMarginContext<'_>) -> Decimal {
    let multiplier = ctx.option.multiplier().abs();
    let margin_ratio = ctx.option.margin_ratio().abs();
    let underlying_price = ctx.underlying_price.unwrap_or(Decimal::ZERO).abs();
    let margin_per_unit = if underlying_price > Decimal::ZERO {
        checked_add_or_cap(
            ctx.option_price,
            checked_mul_or_cap(underlying_price, margin_ratio),
        )
    } else {
        checked_mul_or_cap(
            ctx.option_price,
            checked_add_or_cap(Decimal::ONE, margin_ratio),
        )
    };
    checked_mul_or_cap(margin_per_unit, multiplier)
}

fn calculate_single_leg_margin_per_unit(
    option_type: OptionType,
    option_price: Decimal,
    strike_price: Decimal,
    underlying_price: Decimal,
    exposure_ratio: Decimal,
    floor_ratio: Decimal,
) -> Decimal {
    let otm = match option_type {
        OptionType::Call => checked_sub_or_zero(strike_price, underlying_price),
        OptionType::Put => checked_sub_or_zero(underlying_price, strike_price),
    };
    let exposure_component =
        checked_sub_or_zero(checked_mul_or_cap(underlying_price, exposure_ratio), otm);
    let floor_base = match option_type {
        OptionType::Call => underlying_price,
        OptionType::Put => strike_price,
    };
    let floor_component = checked_mul_or_cap(floor_base, floor_ratio);
    checked_add_or_cap(option_price, exposure_component.max(floor_component))
}

/// 单腿公式的每单位保证金(未乘合约乘数):
/// `期权价 + max(标的价 × exposure_ratio − 虚值额, 保底基数 × floor_ratio)`,
/// 保底基数认购取标的价、认沽取行权价。
///
/// 合约不是期权或没有标的价格时返回 `None`。经由计算器调用时不会出现这两种
/// 情况(计算器已先退回比例口径); 模型被直接调用时由调用方按 `None` 处理。
fn single_leg_margin_per_unit(
    ctx: &OptionMarginContext<'_>,
    exposure_ratio: Decimal,
    floor_ratio: Decimal,
) -> Option<Decimal> {
    let option_type = ctx.option.option_type()?;
    let underlying_price = ctx.underlying_price?;
    let strike_price = ctx.option.strike_price().unwrap_or(Decimal::ZERO).abs();
    Some(calculate_single_leg_margin_per_unit(
        option_type,
        ctx.option_price,
        strike_price,
        underlying_price,
        exposure_ratio,
        floor_ratio,
    ))
}

/// `RATIO`: 比例口径, 见 [`ratio_margin_per_contract`]。同时是回退口径。
#[derive(Debug, Clone, Copy, Default)]
pub struct RatioModel;

impl OptionShortMarginModel for RatioModel {
    fn name(&self) -> &'static str {
        "RATIO"
    }

    fn margin_per_contract(&self, ctx: &OptionMarginContext<'_>) -> Decimal {
        ratio_margin_per_contract(ctx)
    }
}

/// `CHINA_SINGLE_LEG`: 沪深 ETF 期权单腿卖方口径, 敞口 12%、保底 7%。缺省模型。
#[derive(Debug, Clone, Copy, Default)]
pub struct ChinaSingleLegModel;

impl OptionShortMarginModel for ChinaSingleLegModel {
    fn name(&self) -> &'static str {
        "CHINA_SINGLE_LEG"
    }

    fn margin_per_contract(&self, ctx: &OptionMarginContext<'_>) -> Decimal {
        match single_leg_margin_per_unit(ctx, Decimal::new(12, 2), Decimal::new(7, 2)) {
            Some(margin_per_unit) => {
                checked_mul_or_cap(margin_per_unit, ctx.option.multiplier().abs())
            }
            None => ratio_margin_per_contract(ctx),
        }
    }
}

/// `US_BROKER_SINGLE_LEG`: 美股券商单腿卖方口径, 敞口 20%、保底 10%。
#[derive(Debug, Clone, Copy, Default)]
pub struct USBrokerSingleLegModel;

impl OptionShortMarginModel for USBrokerSingleLegModel {
    fn name(&self) -> &'static str {
        "US_BROKER_SINGLE_LEG"
    }

    fn margin_per_contract(&self, ctx: &OptionMarginContext<'_>) -> Decimal {
        match single_leg_margin_per_unit(ctx, Decimal::new(20, 2), Decimal::new(10, 2)) {
            Some(margin_per_unit) => {
                checked_mul_or_cap(margin_per_unit, ctx.option.multiplier().abs())
            }
            None => ratio_margin_per_contract(ctx),
        }
    }
}

/// `US_BROKER_SINGLE_LEG_VOL_ADJUSTED`: 在 `US_BROKER_SINGLE_LEG` 的每单位保证金上
/// 乘 `1 + 隐含波动率 / 参考波动率`; 两个波动率缺一个、或参考波动率不为正时不调整。
#[derive(Debug, Clone, Copy, Default)]
pub struct USBrokerSingleLegVolAdjustedModel;

impl OptionShortMarginModel for USBrokerSingleLegVolAdjustedModel {
    fn name(&self) -> &'static str {
        "US_BROKER_SINGLE_LEG_VOL_ADJUSTED"
    }

    fn margin_per_contract(&self, ctx: &OptionMarginContext<'_>) -> Decimal {
        let Some(base_margin) =
            single_leg_margin_per_unit(ctx, Decimal::new(20, 2), Decimal::new(10, 2))
        else {
            return ratio_margin_per_contract(ctx);
        };
        let volatility_factor = match (
            ctx.option.implied_volatility(),
            ctx.option.reference_volatility(),
        ) {
            (Some(implied), Some(reference)) if reference > Decimal::ZERO => checked_add_or_cap(
                Decimal::ONE,
                checked_mul_or_cap(implied.abs(), Decimal::ONE / reference.abs()),
            ),
            _ => Decimal::ONE,
        };
        let adjusted_margin = checked_mul_or_cap(base_margin, volatility_factor);
        checked_mul_or_cap(adjusted_margin, ctx.option.multiplier().abs())
    }
}

pub static RATIO: RatioModel = RatioModel;
pub static CHINA_SINGLE_LEG: ChinaSingleLegModel = ChinaSingleLegModel;
pub static US_BROKER_SINGLE_LEG: USBrokerSingleLegModel = USBrokerSingleLegModel;
pub static US_BROKER_SINGLE_LEG_VOL_ADJUSTED: USBrokerSingleLegVolAdjustedModel =
    USBrokerSingleLegVolAdjustedModel;

/// 内置模型表。按名字查用 [`builtin_option_margin_model`]。
pub static BUILTIN_MODELS: [&dyn OptionShortMarginModel; 4] = [
    &RATIO,
    &CHINA_SINGLE_LEG,
    &US_BROKER_SINGLE_LEG,
    &US_BROKER_SINGLE_LEG_VOL_ADJUSTED,
];

/// 按名字查内置模型(名字区分大小写, 须为全大写下划线写法); 没有这个名字时为 `None`。
///
/// 这是逐项比较字符串的查找, 用在解析配置这类一次性的地方; 计算保证金的路径
/// 上走 [`OptionMarginModel::short_margin_model`], 不比较字符串。
pub fn builtin_option_margin_model(name: &str) -> Option<&'static dyn OptionShortMarginModel> {
    BUILTIN_MODELS
        .iter()
        .copied()
        .find(|model| model.name() == name)
}

impl OptionMarginModel {
    /// 枚举值对应的同名内置模型。
    pub fn short_margin_model(self) -> &'static dyn OptionShortMarginModel {
        match self {
            OptionMarginModel::Ratio => &RATIO,
            OptionMarginModel::ChinaSingleLeg => &CHINA_SINGLE_LEG,
            OptionMarginModel::USBrokerSingleLeg => &US_BROKER_SINGLE_LEG,
            OptionMarginModel::USBrokerSingleLegVolAdjusted => &US_BROKER_SINGLE_LEG_VOL_ADJUSTED,
        }
    }
}

/// 合约选用的卖方保证金模型: 合约上的枚举值对应的内置模型, 不是期权时取缺省。
pub(super) fn short_margin_model_for(
    instrument: &Instrument,
) -> &'static dyn OptionShortMarginModel {
    #[cfg(test)]
    if let Some(model) = test_support::overridden_model() {
        return model;
    }
    instrument
        .option_margin_model()
        .unwrap_or_default()
        .short_margin_model()
}

/// 仅测试用: 在当前线程里把所有期权的卖方模型临时换成指定模型。
#[cfg(test)]
pub(crate) mod test_support {
    use super::{OptionMarginContext, OptionShortMarginModel};
    use rust_decimal::Decimal;
    use std::cell::Cell;

    thread_local! {
        static OVERRIDE: Cell<Option<&'static dyn OptionShortMarginModel>> =
            const { Cell::new(None) };
    }

    pub(super) fn overridden_model() -> Option<&'static dyn OptionShortMarginModel> {
        OVERRIDE.with(|slot| slot.get())
    }

    /// 存活期间替换生效, 析构时恢复。
    pub(crate) struct ModelOverride(());

    impl ModelOverride {
        pub(crate) fn install(model: &'static dyn OptionShortMarginModel) -> Self {
            OVERRIDE.with(|slot| slot.set(Some(model)));
            ModelOverride(())
        }
    }

    impl Drop for ModelOverride {
        fn drop(&mut self) {
            OVERRIDE.with(|slot| slot.set(None));
        }
    }

    /// 只看标的合约的模型: 一张 = 标的价 × 标的乘数 × 标的保证金率; 拿不到标的
    /// 合约时返回 [`UnderlyingFuturesModel::WITHOUT_UNDERLYING`]。
    pub(crate) struct UnderlyingFuturesModel;

    impl UnderlyingFuturesModel {
        pub(crate) const WITHOUT_UNDERLYING: Decimal = Decimal::from_parts(7, 0, 0, false, 0);
    }

    impl OptionShortMarginModel for UnderlyingFuturesModel {
        fn name(&self) -> &'static str {
            "TEST_UNDERLYING_FUTURES"
        }

        fn margin_per_contract(&self, ctx: &OptionMarginContext<'_>) -> Decimal {
            let Some(underlying) = ctx.underlying else {
                return Self::WITHOUT_UNDERLYING;
            };
            ctx.underlying_price.unwrap_or(Decimal::ZERO)
                * underlying.multiplier()
                * underlying.margin_ratio()
        }
    }

    pub(crate) static UNDERLYING_FUTURES: UnderlyingFuturesModel = UnderlyingFuturesModel;
}

#[cfg(test)]
mod tests {
    use super::test_support::{ModelOverride, UNDERLYING_FUTURES, UnderlyingFuturesModel};
    use super::*;
    use crate::margin::OptionMarginCalculator;
    use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
    use crate::model::types::AssetType;
    use rust_decimal_macros::dec;

    const ALL_KINDS: [(OptionMarginModel, &str); 4] = [
        (OptionMarginModel::Ratio, "RATIO"),
        (OptionMarginModel::ChinaSingleLeg, "CHINA_SINGLE_LEG"),
        (OptionMarginModel::USBrokerSingleLeg, "US_BROKER_SINGLE_LEG"),
        (
            OptionMarginModel::USBrokerSingleLegVolAdjusted,
            "US_BROKER_SINGLE_LEG_VOL_ADJUSTED",
        ),
    ];

    fn short_call(model: OptionMarginModel) -> Instrument {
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
                option_margin_model: model,
                option_type: OptionType::Call,
                strike_price: dec!(100),
                expiry_date: Some(20260101),
                underlying_symbol: "UL".to_string(),
                settlement_type: None,
                settlement_price: None,
                implied_volatility: Some(dec!(0.3)),
                reference_volatility: Some(dec!(0.2)),
            },
        }
    }

    fn underlying_futures() -> Instrument {
        Instrument {
            core: InstrumentCore {
                symbol: "UL".to_string(),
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

    #[test]
    fn enum_maps_to_builtin_model_of_the_same_name() {
        for (kind, name) in ALL_KINDS {
            assert_eq!(kind.short_margin_model().name(), name);
        }
        assert_eq!(
            OptionMarginModel::default().short_margin_model().name(),
            "CHINA_SINGLE_LEG"
        );
    }

    #[test]
    fn builtin_table_is_looked_up_by_name() {
        assert_eq!(BUILTIN_MODELS.len(), ALL_KINDS.len());
        let option = short_call(OptionMarginModel::Ratio);
        let ctx = OptionMarginContext {
            option: &option,
            option_price: dec!(3),
            underlying_price: Some(dec!(90)),
            underlying: None,
        };
        // 四个模型在这组输入下结果互不相同, 按名字查到的必须与枚举映射到的一致
        let expected = [dec!(2100), dec!(930), dec!(1200), dec!(3000)];
        for ((kind, name), expected) in ALL_KINDS.into_iter().zip(expected) {
            let by_name = builtin_option_margin_model(name).expect("内置模型应当能按名字查到");
            assert_eq!(by_name.name(), name);
            assert_eq!(by_name.margin_per_contract(&ctx), expected, "{name}");
            assert_eq!(
                kind.short_margin_model().margin_per_contract(&ctx),
                expected,
                "{name}"
            );
        }
    }

    #[test]
    fn unknown_or_differently_cased_name_is_not_found() {
        assert!(builtin_option_margin_model("BROKER_MAGIC").is_none());
        assert!(builtin_option_margin_model("china_single_leg").is_none());
        assert!(builtin_option_margin_model("").is_none());
    }

    #[test]
    fn single_leg_models_called_directly_without_underlying_price_use_ratio_formula() {
        let option = short_call(OptionMarginModel::ChinaSingleLeg);
        let ctx = OptionMarginContext {
            option: &option,
            option_price: dec!(3),
            underlying_price: None,
            underlying: None,
        };
        for model in BUILTIN_MODELS {
            assert_eq!(
                model.margin_per_contract(&ctx),
                dec!(360),
                "{}",
                model.name()
            );
        }
    }

    #[test]
    fn calculator_hands_underlying_instrument_to_the_model() {
        let _guard = ModelOverride::install(&UNDERLYING_FUTURES);
        let option = short_call(OptionMarginModel::ChinaSingleLeg);
        let underlying = underlying_futures();
        // 标的价 50 × 标的乘数 10 × 标的保证金率 0.1 = 50, 卖出 2 张
        assert_eq!(
            OptionMarginCalculator.calculate_margin_with_underlying(
                dec!(-2),
                dec!(3),
                &option,
                Some(dec!(50)),
                Some(&underlying),
            ),
            dec!(100)
        );
        assert_eq!(
            OptionMarginCalculator.calculate_margin_with_underlying(
                dec!(-2),
                dec!(3),
                &option,
                Some(dec!(50)),
                None,
            ),
            UnderlyingFuturesModel::WITHOUT_UNDERLYING * dec!(2)
        );
    }

    #[test]
    fn calculator_keeps_buyer_and_fallback_rules_whatever_the_model() {
        let _guard = ModelOverride::install(&UNDERLYING_FUTURES);
        let option = short_call(OptionMarginModel::ChinaSingleLeg);
        let underlying = underlying_futures();
        // 买方: 全额权利金 3 × 100 × 2, 不经模型
        assert_eq!(
            OptionMarginCalculator.calculate_margin_with_underlying(
                dec!(2),
                dec!(3),
                &option,
                Some(dec!(50)),
                Some(&underlying),
            ),
            dec!(600)
        );
        // 没有标的价格: 退回比例口径 3 × 1.2 × 100 × 2, 不经模型
        assert_eq!(
            OptionMarginCalculator.calculate_margin_with_underlying(
                dec!(-2),
                dec!(3),
                &option,
                None,
                Some(&underlying),
            ),
            dec!(720)
        );
        // 不是期权: 退回比例口径 (3 + 50 × 0.1) × 10 × 2, 不经模型
        assert_eq!(
            OptionMarginCalculator.calculate_margin_with_underlying(
                dec!(-2),
                dec!(3),
                &underlying,
                Some(dec!(50)),
                Some(&underlying),
            ),
            dec!(160)
        );
    }

    #[test]
    fn model_override_is_removed_when_guard_drops() {
        let option = short_call(OptionMarginModel::ChinaSingleLeg);
        {
            let _guard = ModelOverride::install(&UNDERLYING_FUTURES);
            assert_eq!(
                short_margin_model_for(&option).name(),
                "TEST_UNDERLYING_FUTURES"
            );
        }
        assert_eq!(short_margin_model_for(&option).name(), "CHINA_SINGLE_LEG");
    }
}
