//! 期权保证金四种模型的固化结果。
//!
//! 期望值是改写为模型接口之前的实现算出来的, 以字面量写死在表里(按
//! `Decimal` 的字符串形式比较, 连小数位数一起锁住)。改动期权保证金的任何
//! 代码后这里都必须原样通过; 确实要改变某个模型的结果时, 属于行为变更,
//! 需要升规则版本并逐条更新这里的期望值。

use super::{MarginCalculator, OptionMarginCalculator};
use crate::model::Instrument;
use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
use crate::model::types::{AssetType, OptionMarginModel, OptionType};
use rust_decimal::Decimal;
use std::str::FromStr;

/// 期望值的列顺序。
const MODELS: [OptionMarginModel; 4] = [
    OptionMarginModel::Ratio,
    OptionMarginModel::ChinaSingleLeg,
    OptionMarginModel::USBrokerSingleLeg,
    OptionMarginModel::USBrokerSingleLegVolAdjusted,
];

fn d(text: &str) -> Decimal {
    match text {
        "MAX" => Decimal::MAX,
        "-MAX" => Decimal::MIN,
        other => Decimal::from_str(other).expect("测试表里的数值写错了"),
    }
}

/// 一行输入 + 四种模型各自的期望值(顺序同 [`MODELS`])。
struct Row {
    name: &'static str,
    option_type: OptionType,
    strike: &'static str,
    multiplier: &'static str,
    margin_ratio: &'static str,
    implied_volatility: Option<&'static str>,
    reference_volatility: Option<&'static str>,
    quantity: &'static str,
    price: &'static str,
    underlying: Option<&'static str>,
    expected: [&'static str; 4],
}

/// 缺省输入: 行权价 100、乘数 100、保证金率 0.2、卖出 2 张、期权价 3。
const BASE: Row = Row {
    name: "",
    option_type: OptionType::Call,
    strike: "100",
    multiplier: "100",
    margin_ratio: "0.2",
    implied_volatility: None,
    reference_volatility: None,
    quantity: "-2",
    price: "3",
    underlying: Some("100"),
    expected: ["", "", "", ""],
};

const PUT: OptionType = OptionType::Put;

#[rustfmt::skip]
const ROWS: &[Row] = &[
    // 认购: 实值 / 平值 / 虚值 / 深度虚值(保底项生效)
    Row { name: "call_itm", underlying: Some("110"), expected: ["5000.0", "3240.00", "5000.00", "5000.00"], ..BASE },
    Row { name: "call_atm", underlying: Some("100"), expected: ["4600.0", "3000.00", "4600.00", "4600.00"], ..BASE },
    Row { name: "call_otm", underlying: Some("90"), expected: ["4200.0", "1860.00", "2400.00", "2400.00"], ..BASE },
    Row { name: "call_deep_otm", underlying: Some("60"), expected: ["3000.0", "1440.00", "1800.00", "1800.00"], ..BASE },
    // 认沽: 实值 / 平值 / 虚值 / 深度虚值
    Row { name: "put_itm", option_type: PUT, underlying: Some("90"), expected: ["4200.0", "2760.00", "4200.00", "4200.00"], ..BASE },
    Row { name: "put_atm", option_type: PUT, underlying: Some("100"), expected: ["4600.0", "3000.00", "4600.00", "4600.00"], ..BASE },
    Row { name: "put_otm", option_type: PUT, underlying: Some("110"), expected: ["5000.0", "2000.00", "3000.00", "3000.00"], ..BASE },
    Row { name: "put_deep_otm", option_type: PUT, underlying: Some("160"), expected: ["7000.0", "2000.00", "2600.00", "2600.00"], ..BASE },
    // 标的价格缺失、为 0
    Row { name: "call_underlying_missing", underlying: None, expected: ["720.0", "720.0", "720.0", "720.0"], ..BASE },
    Row { name: "put_underlying_missing", option_type: PUT, underlying: None, expected: ["720.0", "720.0", "720.0", "720.0"], ..BASE },
    Row { name: "call_underlying_zero", underlying: Some("0"), expected: ["720.0", "600", "600", "600"], ..BASE },
    Row { name: "put_underlying_zero", option_type: PUT, underlying: Some("0"), expected: ["720.0", "2000.00", "2600.00", "2600.00"], ..BASE },
    // 负的价格按绝对值处理
    Row { name: "call_negative_prices", price: "-3", underlying: Some("-110"), expected: ["5000.0", "3240.00", "5000.00", "5000.00"], ..BASE },
    // 负的行权价、乘数、保证金率同样按绝对值处理
    Row { name: "put_negative_strike", option_type: PUT, strike: "-100", underlying: Some("110"), expected: ["5000.0", "2000.00", "3000.00", "3000.00"], ..BASE },
    Row { name: "call_negative_multiplier", multiplier: "-100", underlying: Some("90"), expected: ["4200.0", "1860.00", "2400.00", "2400.00"], ..BASE },
    Row { name: "call_negative_margin_ratio", margin_ratio: "-0.2", underlying: Some("90"), expected: ["4200.0", "1860.00", "2400.00", "2400.00"], ..BASE },
    Row { name: "call_negative_margin_ratio_underlying_missing", margin_ratio: "-0.2", underlying: None, expected: ["720.0", "720.0", "720.0", "720.0"], ..BASE },
    // 买方(数量为正): 全额权利金, 与模型、标的价格无关
    Row { name: "buyer", quantity: "3", underlying: Some("110"), expected: ["900", "900", "900", "900"], ..BASE },
    Row { name: "buyer_underlying_missing", quantity: "3", underlying: None, expected: ["900", "900", "900", "900"], ..BASE },
    Row { name: "buyer_negative_price", quantity: "3", price: "-3", expected: ["900", "900", "900", "900"], ..BASE },
    // 数量为 0
    Row { name: "zero_quantity", quantity: "0", expected: ["0", "0", "0", "0"], ..BASE },
    Row { name: "zero_quantity_underlying_missing", quantity: "0", underlying: None, expected: ["0", "0", "0", "0"], ..BASE },
    // 小数数量与 ETF 期权量级的参数
    Row { name: "etf_call_fractional", strike: "3.2", multiplier: "10000", margin_ratio: "0.35", quantity: "-0.5", price: "0.1234", underlying: Some("3.217"), expected: ["6246.750000", "2547.200000", "3834.000000", "3834.000000"], ..BASE },
    Row { name: "etf_put_fractional", option_type: PUT, strike: "3.2", multiplier: "10000", margin_ratio: "0.35", quantity: "-0.5", price: "0.1234", underlying: Some("3.217"), expected: ["6246.750000", "2462.200000", "3749.000000", "3749.000000"], ..BASE },
    // 行权价缺失: 构造合约时不给行权价即为 0
    Row { name: "call_strike_zero", strike: "0", expected: ["4600.0", "3000.00", "4600.00", "4600.00"], ..BASE },
    Row { name: "put_strike_zero", option_type: PUT, strike: "0", expected: ["4600.0", "600", "600", "600"], ..BASE },
    // 保证金率为 0
    Row { name: "call_margin_ratio_zero", margin_ratio: "0", expected: ["600", "3000.00", "4600.00", "4600.00"], ..BASE },
    Row { name: "call_margin_ratio_zero_underlying_missing", margin_ratio: "0", underlying: None, expected: ["600", "600", "600", "600"], ..BASE },
    // 波动率字段: 两个都有 / 除不尽 / 只有一个 / 参考波动率为 0 或为负 / 隐含波动率为负
    Row { name: "vol_both", option_type: PUT, implied_volatility: Some("0.3"), reference_volatility: Some("0.2"), quantity: "-1", price: "4", underlying: Some("95"), expected: ["2300.0", "1540.00", "2300.00", "5750.0000"], ..BASE },
    Row { name: "vol_both_non_terminating", implied_volatility: Some("0.25"), reference_volatility: Some("0.3"), expected: ["4600.0", "3000.00", "4600.00", "8433.333333333333333333333333"], ..BASE },
    Row { name: "vol_both_underlying_missing", implied_volatility: Some("0.3"), reference_volatility: Some("0.2"), underlying: None, expected: ["720.0", "720.0", "720.0", "720.0"], ..BASE },
    Row { name: "vol_implied_only", implied_volatility: Some("0.3"), expected: ["4600.0", "3000.00", "4600.00", "4600.00"], ..BASE },
    Row { name: "vol_reference_only", reference_volatility: Some("0.2"), expected: ["4600.0", "3000.00", "4600.00", "4600.00"], ..BASE },
    Row { name: "vol_reference_zero", implied_volatility: Some("0.3"), reference_volatility: Some("0"), expected: ["4600.0", "3000.00", "4600.00", "4600.00"], ..BASE },
    Row { name: "vol_reference_negative", implied_volatility: Some("0.3"), reference_volatility: Some("-0.2"), expected: ["4600.0", "3000.00", "4600.00", "4600.00"], ..BASE },
    Row { name: "vol_implied_negative", implied_volatility: Some("-0.3"), reference_volatility: Some("0.2"), expected: ["4600.0", "3000.00", "4600.00", "11500.0000"], ..BASE },
    Row { name: "vol_implied_zero", implied_volatility: Some("0"), reference_volatility: Some("0.2"), expected: ["4600.0", "3000.00", "4600.00", "4600.00"], ..BASE },
    // 极大数值: 溢出封顶
    Row { name: "overflow_everything", strike: "0", multiplier: "MAX", margin_ratio: "MAX", quantity: "-1", price: "MAX", underlying: Some("MAX"), expected: ["79228162514264337593543950335", "79228162514264337593543950335", "79228162514264337593543950335", "79228162514264337593543950335"], ..BASE },
    Row { name: "overflow_price", multiplier: "1", quantity: "-1", price: "MAX", expected: ["79228162514264337593543950335", "79228162514264337593543950335", "79228162514264337593543950335", "79228162514264337593543950335"], ..BASE },
    Row { name: "overflow_price_underlying_missing", multiplier: "1", quantity: "-1", price: "MAX", underlying: None, expected: ["79228162514264337593543950335", "79228162514264337593543950335", "79228162514264337593543950335", "79228162514264337593543950335"], ..BASE },
    Row { name: "overflow_multiplier", multiplier: "MAX", quantity: "-1", expected: ["79228162514264337593543950335", "79228162514264337593543950335", "79228162514264337593543950335", "79228162514264337593543950335"], ..BASE },
    Row { name: "overflow_quantity", quantity: "-MAX", expected: ["79228162514264337593543950335", "79228162514264337593543950335", "79228162514264337593543950335", "79228162514264337593543950335"], ..BASE },
    Row { name: "overflow_strike_put", option_type: PUT, strike: "MAX", multiplier: "1", quantity: "-1", expected: ["23.0", "5545971375998503631548076526.4", "7922816251426433759354395036", "7922816251426433759354395036"], ..BASE },
    Row { name: "huge_underlying_call", multiplier: "1", quantity: "-1", underlying: Some("MAX"), expected: ["15845632502852867518708790070", "9507379501711720511225274043", "15845632502852867518708790070", "15845632502852867518708790070"], ..BASE },
    Row { name: "huge_underlying_put", option_type: PUT, multiplier: "1", quantity: "-1", underlying: Some("MAX"), expected: ["15845632502852867518708790070", "10.00", "13.00", "13.00"], ..BASE },
    Row { name: "overflow_vol_factor", implied_volatility: Some("MAX"), reference_volatility: Some("0.0000000001"), expected: ["4600.0", "3000.00", "4600.00", "79228162514264337593543950335"], ..BASE },
    Row { name: "overflow_buyer", quantity: "MAX", price: "MAX", expected: ["79228162514264337593543950335", "79228162514264337593543950335", "79228162514264337593543950335", "79228162514264337593543950335"], ..BASE },
];

fn option_instrument(row: &Row, model: OptionMarginModel) -> Instrument {
    Instrument {
        core: InstrumentCore {
            symbol: "OPT".to_string(),
            asset_type: AssetType::Option,
            market: None,
            board: None,
            multiplier: d(row.multiplier),
            margin_ratio: d(row.margin_ratio),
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
            option_margin_model: model,
            option_type: row.option_type,
            strike_price: d(row.strike),
            expiry_date: Some(20260101),
            underlying_symbol: "UL".to_string(),
            settlement_type: None,
            settlement_price: None,
            implied_volatility: row.implied_volatility.map(d),
            reference_volatility: row.reference_volatility.map(d),
        },
    }
}

#[test]
fn option_margin_matches_pinned_values_for_every_model() {
    let mut failures = Vec::new();
    for row in ROWS {
        for (model, expected) in MODELS.iter().zip(row.expected) {
            let instrument = option_instrument(row, *model);
            let actual = OptionMarginCalculator
                .calculate_margin(
                    d(row.quantity),
                    d(row.price),
                    &instrument,
                    row.underlying.map(d),
                )
                .to_string();
            if actual != expected {
                failures.push(format!(
                    "{} / {:?}: 期望 {}, 实际 {}",
                    row.name, model, expected, actual
                ));
            }
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// 没有期权类型的合约(不是期权)被交给期权计算器时走比例口径。
#[test]
fn option_margin_without_option_type_matches_pinned_values() {
    let futures = Instrument {
        core: InstrumentCore {
            symbol: "FUT".to_string(),
            asset_type: AssetType::Futures,
            market: None,
            board: None,
            multiplier: d("10"),
            margin_ratio: d("0.1"),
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
    let stock = Instrument {
        core: InstrumentCore {
            symbol: "STK".to_string(),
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
        kind: InstrumentKind::Stock {
            expiry_date: None,
        },
    };
    // (名称, 合约, 数量, 价格, 标的价格, 期望)
    #[rustfmt::skip]
    #[allow(clippy::type_complexity)]
    let rows: [(&str, &Instrument, &str, &str, Option<&str>, &str); 9] = [
        ("futures_short_with_underlying", &futures, "-2", "3", Some("50"), "160.0"),
        ("futures_short_negative_underlying", &futures, "-2", "-3", Some("-50"), "160.0"),
        ("futures_short_underlying_missing", &futures, "-2", "3", None, "66.0"),
        ("futures_short_underlying_zero", &futures, "-2", "3", Some("0"), "66.0"),
        ("futures_zero_quantity", &futures, "0", "3", Some("50"), "0"),
        ("futures_long", &futures, "2", "3", Some("50"), "60"),
        ("futures_short_overflow", &futures, "-MAX", "MAX", Some("MAX"), "79228162514264337593543950335"),
        ("stock_short_with_underlying", &stock, "-2", "3", Some("50"), "106"),
        ("stock_short_underlying_missing", &stock, "-2", "3", None, "12"),
    ];
    let mut failures = Vec::new();
    for (name, instrument, quantity, price, underlying, expected) in rows {
        let actual = OptionMarginCalculator
            .calculate_margin(d(quantity), d(price), instrument, underlying.map(d))
            .to_string();
        if actual != expected {
            failures.push(format!("{name}: 期望 {expected}, 实际 {actual}"));
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}
