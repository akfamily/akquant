use super::market_data::extract_decimal;
use super::types::{AssetType, OptionMarginModel, OptionType, SettlementType};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;
use rust_decimal::Decimal;
use rust_decimal::prelude::*;
use serde::{Deserialize, Serialize};

const INSTRUMENT_VALIDATION_PREFIX: &str = "AKQ-INSTRUMENT-VALIDATION";

/// 把标的属性读回成浮点数, 保证"传入什么浮点数, 读回就是什么"。
///
/// 浮点入参经 `Decimal::from_f64_retain` 保留了二进制展开(0.001 存成
/// 0.001000000000000000020816...), 而 `Decimal::to_f64` 不是就近舍入, 读回来是
/// 0.0010000000000000002。策略拿这个带尾差的最小变动价位去对齐委托价, 得到的
/// 3.1690000000000005 会被柜台按"不符合最小变动单位 0.001"拒单。
/// 十进制写法交给标准库解析是就近舍入, 能还原出原来的浮点数。
fn decimal_to_f64_nearest(value: Decimal) -> Option<f64> {
    value
        .to_string()
        .parse::<f64>()
        .ok()
        .or_else(|| value.to_f64())
}

fn validation_err(message: &str) -> PyErr {
    PyValueError::new_err(format!("[{INSTRUMENT_VALIDATION_PREFIX}] {message}"))
}

fn ensure_positive(value: Decimal, field: &str) -> PyResult<()> {
    if value <= Decimal::ZERO {
        return Err(validation_err(&format!("{field} must be > 0")));
    }
    Ok(())
}

fn ensure_non_negative(value: Decimal, field: &str) -> PyResult<()> {
    if value < Decimal::ZERO {
        return Err(validation_err(&format!("{field} must be >= 0")));
    }
    Ok(())
}

fn validate_instrument_inputs(
    symbol: &str,
    asset_type: AssetType,
    multiplier: Decimal,
    margin_ratio: Decimal,
    tick_size: Decimal,
    lot_size: Decimal,
    strike_price: Option<Decimal>,
    underlying_symbol: Option<&str>,
    settlement_price: Option<Decimal>,
    reference_volatility: Option<Decimal>,
) -> PyResult<()> {
    if symbol.trim().is_empty() {
        return Err(validation_err("symbol must not be empty"));
    }
    ensure_positive(tick_size, "tick_size")?;
    ensure_positive(lot_size, "lot_size")?;
    ensure_positive(multiplier, "multiplier")?;
    ensure_non_negative(margin_ratio, "margin_ratio")?;
    if let Some(v) = settlement_price {
        ensure_positive(v, "settlement_price")?;
    }
    if let Some(v) = reference_volatility {
        ensure_positive(v, "reference_volatility")?;
    }
    if asset_type == AssetType::Option {
        if let Some(v) = strike_price {
            ensure_non_negative(v, "strike_price")?;
        }
        if let Some(us) = underlying_symbol {
            if us.trim().is_empty() {
                return Err(validation_err(
                    "underlying_symbol must not be empty for option",
                ));
            }
        } else {
            return Err(validation_err(
                "underlying_symbol must not be empty for option",
            ));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StockInstrument {
    pub symbol: String,
    pub lot_size: Decimal,
    pub tick_size: Decimal,
    pub expiry_date: Option<u32>,
    /// 买入份额需 N 个交易日后可卖(0=T+0,1=T+1); None 表示未设置, 按 T+0。
    #[serde(default)]
    pub sellable_after_days: Option<u32>,
    // 以下字段必须保持在末尾: rmp_serde 按位置数组编码, 旧存档缺尾部字段时取默认值。
    /// 单笔委托最小数量; None 时回落到 lot_size。
    #[serde(default)]
    pub min_quantity: Option<Decimal>,
    /// 数量递增单位(可为小数); None 时回落到 lot_size。
    #[serde(default)]
    pub quantity_step: Option<Decimal>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FundInstrument {
    pub symbol: String,
    pub lot_size: Decimal,
    pub tick_size: Decimal,
    /// 买入份额需 N 个交易日后可卖(0=T+0,1=T+1); None 表示未设置, 按 T+0。
    #[serde(default)]
    pub sellable_after_days: Option<u32>,
    // 以下字段必须保持在末尾(同 StockInstrument, 兼容按位置编码的旧存档)。
    /// 单笔委托最小数量; None 时回落到 lot_size。
    #[serde(default)]
    pub min_quantity: Option<Decimal>,
    /// 数量递增单位(可为小数); None 时回落到 lot_size。
    #[serde(default)]
    pub quantity_step: Option<Decimal>,
    // Add other fund-specific fields if needed
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FuturesInstrument {
    pub symbol: String,
    pub multiplier: Decimal,
    pub margin_ratio: Decimal,
    pub tick_size: Decimal,
    pub expiry_date: Option<u32>,
    pub settlement_type: Option<SettlementType>,
    pub settlement_price: Option<Decimal>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptionInstrument {
    pub symbol: String,
    pub multiplier: Decimal,
    pub margin_ratio: Decimal,
    pub tick_size: Decimal,
    pub option_margin_model: OptionMarginModel,
    pub option_type: OptionType,
    pub strike_price: Decimal,
    pub expiry_date: u32,
    pub underlying_symbol: String,
    pub settlement_type: Option<SettlementType>,
    /// 到期日标的结算价。配置了就优先于标的最近成交价用于到期结算。
    #[serde(default)]
    pub settlement_price: Option<Decimal>,
    pub implied_volatility: Option<Decimal>,
    pub reference_volatility: Option<Decimal>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CryptoInstrument {
    pub symbol: String,
    pub lot_size: Decimal, // Usually small (e.g. 0.0001)
    pub tick_size: Decimal,
    pub multiplier: Decimal, // Usually 1.0 for Spot, but contract size for futures
    // 以下字段必须保持在末尾(兼容按位置编码的旧存档)。
    /// 单笔委托最小数量; None 时回落到 lot_size。
    #[serde(default)]
    pub min_quantity: Option<Decimal>,
    /// 数量递增单位(可为小数); None 时回落到 lot_size。
    #[serde(default)]
    pub quantity_step: Option<Decimal>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForexInstrument {
    pub symbol: String,
    pub lot_size: Decimal,   // Standard lot is 100,000 units
    pub tick_size: Decimal,  // Pip size (e.g. 0.0001)
    pub multiplier: Decimal, // Usually 1.0
    // 以下字段必须保持在末尾(兼容按位置编码的旧存档)。
    /// 单笔委托最小数量; None 时回落到 lot_size。
    #[serde(default)]
    pub min_quantity: Option<Decimal>,
    /// 数量递增单位(可为小数); None 时回落到 lot_size。
    #[serde(default)]
    pub quantity_step: Option<Decimal>,
}

#[gen_stub_pyclass]
#[pyclass(from_py_object)]
#[derive(Debug, Clone, Serialize, Deserialize)]
/// 交易标的
///
/// :ivar symbol: 代码
/// :ivar asset_type: 资产类型
/// :ivar multiplier: 合约乘数
/// :ivar margin_ratio: 保证金比率
/// :ivar tick_size: 最小变动价位
pub struct Instrument {
    #[pyo3(get)]
    pub asset_type: AssetType,
    pub inner: InstrumentEnum,
    /// 市场归属: CN / HK / US / OTHER; None 表示未设置, 由 Python 解析层推断。
    #[serde(default)]
    pub market: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum InstrumentEnum {
    Stock(StockInstrument),
    Fund(FundInstrument),
    Futures(FuturesInstrument),
    Option(OptionInstrument),
    Crypto(CryptoInstrument),
    Forex(ForexInstrument),
}

/// 把 `CODE.sh` 这类小写交易所后缀归一成 `CODE.SH`。
///
/// **只动最后一个 `.` 之后的后缀**：期货合约代码本身含有意义的小写
/// (`ag2612` / `rb2601`，柜台大小写敏感)，对整个 symbol 做大写会把它改坏。
/// 无 `.` 的写法原样返回。
///
/// 归一化放在构造期(与既有的 `symbol.trim()` 同属输入清洗)，因为
/// `instruments` 是所有下游的唯一源头：实盘订阅集、标的快照字典、撮合层的
/// 合约登记都从它派生。上游用小写登记时，这三处会各自以不同面貌失败
/// (回报被静默丢弃 / `get_instrument` KeyError / `Instrument not found` 拒单)，
/// 在源头收敛比在三个下游各打一个补丁便宜得多。
pub(crate) fn normalize_symbol_suffix(symbol: &str) -> String {
    match symbol.rsplit_once('.') {
        Some((code, suffix)) if suffix.chars().any(|c| c.is_ascii_lowercase()) => {
            let normalized = format!("{}.{}", code, suffix.to_ascii_uppercase());
            log::warn!(
                "instrument symbol 的交易所后缀已归一化: {:?} -> {:?}。\
                 请在上游统一用大写后缀, 否则订阅集/合约登记/回报过滤会按不同写法分裂\
                 (实盘表现为该标的所有订单被 Instrument not found 拒单、\
                 order/trade 回报收不到)",
                symbol,
                normalized
            );
            normalized
        }
        _ => symbol.to_string(),
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl Instrument {
    /// 创建交易标的
    ///
    /// :param symbol: 代码
    /// :param asset_type: 资产类型
    /// :param multiplier: 合约乘数
    /// :param margin_ratio: 保证金比率
    /// :param tick_size: 最小变动价位
    /// :param option_type: 期权类型 (可选)
    /// :param strike_price: 行权价 (可选)
    /// :param expiry_date: 到期日 (可选)
    /// :param lot_size: 最小交易单位 (可选, 默认为1)
    /// :param underlying_symbol: 标的代码 (可选)
    /// :param settlement_type: 结算方式 (可选)
    /// :param market: 市场归属 CN/HK/US/OTHER (可选)
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (symbol, asset_type, multiplier=None, margin_ratio=None, tick_size=None, option_type=None, strike_price=None, expiry_date=None, lot_size=None, underlying_symbol=None, settlement_type=None, settlement_price=None, option_margin_model=None, implied_volatility=None, reference_volatility=None, sellable_after_days=None, min_quantity=None, quantity_step=None, market=None))]
    pub fn new(
        symbol: String,
        asset_type: AssetType,
        multiplier: Option<&Bound<'_, PyAny>>,
        margin_ratio: Option<&Bound<'_, PyAny>>,
        tick_size: Option<&Bound<'_, PyAny>>,
        option_type: Option<OptionType>,
        strike_price: Option<&Bound<'_, PyAny>>,
        expiry_date: Option<u32>,
        lot_size: Option<&Bound<'_, PyAny>>,
        underlying_symbol: Option<String>,
        settlement_type: Option<SettlementType>,
        settlement_price: Option<&Bound<'_, PyAny>>,
        option_margin_model: Option<OptionMarginModel>,
        implied_volatility: Option<&Bound<'_, PyAny>>,
        reference_volatility: Option<&Bound<'_, PyAny>>,
        sellable_after_days: Option<u32>,
        min_quantity: Option<&Bound<'_, PyAny>>,
        quantity_step: Option<&Bound<'_, PyAny>>,
        market: Option<String>,
    ) -> PyResult<Self> {
        let clean_symbol = normalize_symbol_suffix(symbol.trim());
        let market_val = match market {
            Some(raw) => {
                let normalized = raw.trim().to_ascii_uppercase();
                if normalized.is_empty() {
                    None
                } else if matches!(normalized.as_str(), "CN" | "HK" | "US" | "OTHER") {
                    Some(normalized)
                } else {
                    return Err(validation_err(&format!(
                        "unsupported market: {raw:?}; expected CN/HK/US/OTHER"
                    )));
                }
            }
            None => None,
        };
        let multiplier_val = multiplier
            .map(extract_decimal)
            .transpose()?
            .unwrap_or(Decimal::ONE);
        let margin_val = margin_ratio
            .map(extract_decimal)
            .transpose()?
            .unwrap_or(Decimal::ONE);
        // 缺省最小变动价位按资产类型分流: 基金/债券(含可转债)是 0.001，股票是
        // 0.01。一律用 0.01 会让 ETF 的合法委托被 tick 校验误拒——QuantConnect
        // Lean 正因"元数据查不到就默认 0.01"出过止损单被取整到入场价之上的事故。
        let default_tick = match asset_type {
            AssetType::Fund => Decimal::new(1, 3),
            _ => Decimal::new(1, 2),
        };
        let tick_val = tick_size
            .map(extract_decimal)
            .transpose()?
            .unwrap_or(default_tick);
        let lot_val = lot_size
            .map(extract_decimal)
            .transpose()?
            .unwrap_or(Decimal::ONE);
        let min_quantity_val = min_quantity.map(extract_decimal).transpose()?;
        let quantity_step_val = quantity_step.map(extract_decimal).transpose()?;
        if let Some(v) = min_quantity_val {
            ensure_positive(v, "min_quantity")?;
        }
        if let Some(v) = quantity_step_val {
            ensure_positive(v, "quantity_step")?;
        }
        let settlement_price_val = settlement_price.map(extract_decimal).transpose()?;
        let strike_price_val = strike_price.map(extract_decimal).transpose()?;
        let implied_volatility_val = implied_volatility.map(extract_decimal).transpose()?;
        let reference_volatility_val = reference_volatility.map(extract_decimal).transpose()?;
        let underlying_symbol_value = underlying_symbol.as_deref();
        validate_instrument_inputs(
            &clean_symbol,
            asset_type,
            multiplier_val,
            margin_val,
            tick_val,
            lot_val,
            strike_price_val,
            underlying_symbol_value,
            settlement_price_val,
            reference_volatility_val,
        )?;

        let inner = match asset_type {
            AssetType::Stock => InstrumentEnum::Stock(StockInstrument {
                symbol: clean_symbol.clone(),
                lot_size: lot_val,
                tick_size: tick_val,
                expiry_date,
                sellable_after_days,
                min_quantity: min_quantity_val,
                quantity_step: quantity_step_val,
            }),
            AssetType::Fund => InstrumentEnum::Fund(FundInstrument {
                symbol: clean_symbol.clone(),
                lot_size: lot_val,
                tick_size: tick_val,
                sellable_after_days,
                min_quantity: min_quantity_val,
                quantity_step: quantity_step_val,
            }),
            AssetType::Futures => InstrumentEnum::Futures(FuturesInstrument {
                symbol: clean_symbol.clone(),
                multiplier: multiplier_val,
                margin_ratio: margin_val,
                tick_size: tick_val,
                expiry_date,
                settlement_type,
                settlement_price: settlement_price_val,
            }),
            AssetType::Option => InstrumentEnum::Option(OptionInstrument {
                symbol: clean_symbol.clone(),
                multiplier: multiplier_val,
                margin_ratio: margin_val,
                tick_size: tick_val,
                option_margin_model: option_margin_model.unwrap_or_default(),
                option_type: option_type.unwrap_or(OptionType::Call),
                strike_price: strike_price_val.unwrap_or(Decimal::ZERO),
                expiry_date: expiry_date.unwrap_or(0),
                underlying_symbol: underlying_symbol.unwrap_or_default(),
                settlement_type,
                settlement_price: settlement_price_val,
                implied_volatility: implied_volatility_val,
                reference_volatility: reference_volatility_val,
            }),
            AssetType::Crypto => InstrumentEnum::Crypto(CryptoInstrument {
                symbol: clean_symbol.clone(),
                lot_size: lot_val,
                tick_size: tick_val,
                multiplier: multiplier_val,
                min_quantity: min_quantity_val,
                quantity_step: quantity_step_val,
            }),
            AssetType::Forex => InstrumentEnum::Forex(ForexInstrument {
                symbol: clean_symbol.clone(),
                lot_size: lot_val,
                tick_size: tick_val,
                multiplier: multiplier_val,
                min_quantity: min_quantity_val,
                quantity_step: quantity_step_val,
            }),
        };

        Ok(Instrument {
            asset_type,
            inner,
            market: market_val,
        })
    }

    #[getter]
    pub fn get_symbol(&self) -> String {
        self.symbol().to_string()
    }

    /// 显式设置的 T+N 规则; 未设置时为 None(由 Python 解析层按 market/默认推导)。
    #[getter]
    pub fn get_sellable_after_days(&self) -> Option<u32> {
        match &self.inner {
            InstrumentEnum::Stock(s) => s.sellable_after_days,
            InstrumentEnum::Fund(f) => f.sellable_after_days,
            _ => Some(0),
        }
    }

    /// 是否显式设置了 sellable_after_days。
    #[getter]
    pub fn get_sellable_after_days_explicit(&self) -> bool {
        match &self.inner {
            InstrumentEnum::Stock(s) => s.sellable_after_days.is_some(),
            InstrumentEnum::Fund(f) => f.sellable_after_days.is_some(),
            _ => true,
        }
    }

    /// 市场归属 CN/HK/US/OTHER; 未设置时为 None。
    #[getter]
    pub fn get_market(&self) -> Option<String> {
        self.market.clone()
    }

    /// 返回带已解析 sellable_after_days 的副本(不修改原对象)。
    pub fn with_sellable_after_days(&self, sellable_after_days: u32) -> Instrument {
        let mut cloned = self.clone();
        match &mut cloned.inner {
            InstrumentEnum::Stock(s) => {
                s.sellable_after_days = Some(sellable_after_days);
            }
            InstrumentEnum::Fund(f) => {
                f.sellable_after_days = Some(sellable_after_days);
            }
            _ => {}
        }
        cloned
    }

    #[getter]
    pub fn get_multiplier(&self) -> f64 {
        decimal_to_f64_nearest(self.multiplier()).unwrap_or(1.0)
    }

    #[getter]
    pub fn get_margin_ratio(&self) -> f64 {
        decimal_to_f64_nearest(self.margin_ratio()).unwrap_or(1.0)
    }

    #[getter]
    pub fn get_lot_size(&self) -> f64 {
        decimal_to_f64_nearest(self.lot_size()).unwrap_or(1.0)
    }

    /// 显式设置的单笔委托最小数量; 未设置时为 None(调用方自行回落到 lot_size)。
    #[getter]
    pub fn get_min_quantity(&self) -> Option<f64> {
        self.explicit_min_quantity()
            .and_then(decimal_to_f64_nearest)
    }

    /// 显式设置的数量递增单位; 未设置时为 None(调用方自行回落到 lot_size)。
    #[getter]
    pub fn get_quantity_step(&self) -> Option<f64> {
        self.explicit_quantity_step()
            .and_then(decimal_to_f64_nearest)
    }

    #[getter]
    pub fn get_tick_size(&self) -> f64 {
        decimal_to_f64_nearest(self.tick_size()).unwrap_or(0.01)
    }

    #[getter]
    pub fn get_option_margin_model(&self) -> Option<OptionMarginModel> {
        self.option_margin_model()
    }

    #[getter]
    pub fn get_implied_volatility(&self) -> Option<f64> {
        self.implied_volatility().and_then(|v| v.to_f64())
    }

    #[getter]
    pub fn get_reference_volatility(&self) -> Option<f64> {
        self.reference_volatility().and_then(|v| v.to_f64())
    }

    /// 期权的标的代码；非期权为 None。
    #[getter]
    pub fn get_underlying_symbol(&self) -> Option<String> {
        self.underlying_symbol().cloned()
    }

    /// 期权类型；非期权为 None。
    #[getter]
    pub fn get_option_type(&self) -> Option<OptionType> {
        self.option_type()
    }

    /// 行权价；非期权为 None。
    #[getter]
    pub fn get_strike_price(&self) -> Option<f64> {
        self.strike_price().and_then(decimal_to_f64_nearest)
    }

    /// 到期日（YYYYMMDD）；未配置为 None。
    #[getter]
    pub fn get_expiry_date(&self) -> Option<u32> {
        self.expiry_date()
    }
}

// Add public accessors for internal Rust usage to avoid breaking changes everywhere immediately
impl Instrument {
    pub fn symbol(&self) -> &str {
        match &self.inner {
            InstrumentEnum::Stock(s) => &s.symbol,
            InstrumentEnum::Fund(f) => &f.symbol,
            InstrumentEnum::Futures(f) => &f.symbol,
            InstrumentEnum::Option(o) => &o.symbol,
            InstrumentEnum::Crypto(c) => &c.symbol,
            InstrumentEnum::Forex(f) => &f.symbol,
        }
    }

    pub fn multiplier(&self) -> Decimal {
        match &self.inner {
            InstrumentEnum::Futures(f) => f.multiplier,
            InstrumentEnum::Option(o) => o.multiplier,
            InstrumentEnum::Crypto(c) => c.multiplier,
            InstrumentEnum::Forex(f) => f.multiplier,
            _ => Decimal::ONE,
        }
    }

    pub fn margin_ratio(&self) -> Decimal {
        match &self.inner {
            InstrumentEnum::Futures(f) => f.margin_ratio,
            InstrumentEnum::Option(o) => o.margin_ratio,
            InstrumentEnum::Forex(_) => Decimal::new(1, 2), // 0.01 default for Forex
            _ => Decimal::ONE,
        }
    }

    pub fn lot_size(&self) -> Decimal {
        match &self.inner {
            InstrumentEnum::Stock(s) => s.lot_size,
            InstrumentEnum::Fund(f) => f.lot_size,
            InstrumentEnum::Crypto(c) => c.lot_size,
            InstrumentEnum::Forex(f) => f.lot_size,
            _ => Decimal::ONE,
        }
    }

    fn explicit_min_quantity(&self) -> Option<Decimal> {
        match &self.inner {
            InstrumentEnum::Stock(s) => s.min_quantity,
            InstrumentEnum::Fund(f) => f.min_quantity,
            InstrumentEnum::Crypto(c) => c.min_quantity,
            InstrumentEnum::Forex(f) => f.min_quantity,
            _ => None,
        }
    }

    fn explicit_quantity_step(&self) -> Option<Decimal> {
        match &self.inner {
            InstrumentEnum::Stock(s) => s.quantity_step,
            InstrumentEnum::Fund(f) => f.quantity_step,
            InstrumentEnum::Crypto(c) => c.quantity_step,
            InstrumentEnum::Forex(f) => f.quantity_step,
            _ => None,
        }
    }

    /// 单笔委托最小数量; 未显式设置时回落到 ``lot_size``。
    pub fn min_quantity(&self) -> Decimal {
        self.explicit_min_quantity()
            .unwrap_or_else(|| self.lot_size())
    }

    /// 数量递增单位; 未显式设置时回落到 ``lot_size``。
    pub fn quantity_step(&self) -> Decimal {
        self.explicit_quantity_step()
            .unwrap_or_else(|| self.lot_size())
    }

    pub fn tick_size(&self) -> Decimal {
        match &self.inner {
            InstrumentEnum::Stock(s) => s.tick_size,
            InstrumentEnum::Fund(f) => f.tick_size,
            InstrumentEnum::Futures(f) => f.tick_size,
            InstrumentEnum::Option(o) => o.tick_size,
            InstrumentEnum::Crypto(c) => c.tick_size,
            InstrumentEnum::Forex(f) => f.tick_size,
        }
    }

    pub fn expiry_date(&self) -> Option<u32> {
        match &self.inner {
            InstrumentEnum::Stock(s) => s.expiry_date,
            InstrumentEnum::Futures(f) => f.expiry_date,
            // 0 表示未配置到期日, 视为不到期
            InstrumentEnum::Option(o) => (o.expiry_date != 0).then_some(o.expiry_date),
            _ => None,
        }
    }

    pub fn underlying_symbol(&self) -> Option<&String> {
        match &self.inner {
            InstrumentEnum::Option(o) => Some(&o.underlying_symbol),
            _ => None,
        }
    }

    pub fn strike_price(&self) -> Option<Decimal> {
        match &self.inner {
            InstrumentEnum::Option(o) => Some(o.strike_price),
            _ => None,
        }
    }

    pub fn option_type(&self) -> Option<OptionType> {
        match &self.inner {
            InstrumentEnum::Option(o) => Some(o.option_type),
            _ => None,
        }
    }

    pub fn option_margin_model(&self) -> Option<OptionMarginModel> {
        match &self.inner {
            InstrumentEnum::Option(o) => Some(o.option_margin_model),
            _ => None,
        }
    }

    pub fn implied_volatility(&self) -> Option<Decimal> {
        match &self.inner {
            InstrumentEnum::Option(o) => o.implied_volatility,
            _ => None,
        }
    }

    pub fn reference_volatility(&self) -> Option<Decimal> {
        match &self.inner {
            InstrumentEnum::Option(o) => o.reference_volatility,
            _ => None,
        }
    }

    pub fn settlement_type(&self) -> Option<SettlementType> {
        match &self.inner {
            InstrumentEnum::Futures(f) => f.settlement_type,
            InstrumentEnum::Option(o) => o.settlement_type,
            _ => None,
        }
    }

    pub fn settlement_price(&self) -> Option<Decimal> {
        match &self.inner {
            InstrumentEnum::Futures(f) => f.settlement_price,
            InstrumentEnum::Option(o) => o.settlement_price,
            _ => None,
        }
    }

    /// 买入份额需 N 个交易日后可卖(0=T+0,1=T+1)。未设置或非股票/基金返回 0(T+0)。
    pub fn sellable_after_days(&self) -> u32 {
        match &self.inner {
            InstrumentEnum::Stock(s) => s.sellable_after_days.unwrap_or(0),
            InstrumentEnum::Fund(f) => f.sellable_after_days.unwrap_or(0),
            _ => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decimal_to_f64_nearest_round_trips_float_inputs() {
        // 0.001 是实测出错的值: to_f64 读回 0.0010000000000000002。
        for value in [0.001_f64, 0.01, 0.0001, 0.005, 0.2, 3.169, 10000.0, 0.12] {
            let stored = Decimal::from_f64_retain(value).unwrap();
            assert_eq!(decimal_to_f64_nearest(stored), Some(value), "{value}");
        }
        assert_eq!(decimal_to_f64_nearest(Decimal::new(1, 3)), Some(0.001));
    }

    fn stock_instrument(
        lot_size: Decimal,
        min_quantity: Option<Decimal>,
        quantity_step: Option<Decimal>,
    ) -> Instrument {
        Instrument {
            asset_type: AssetType::Stock,
            market: None,
            inner: InstrumentEnum::Stock(StockInstrument {
                symbol: "600000.SH".to_string(),
                lot_size,
                tick_size: Decimal::new(1, 2),
                expiry_date: None,
                sellable_after_days: Some(1),
                min_quantity,
                quantity_step,
            }),
        }
    }

    #[test]
    fn test_unset_sellable_after_days_defaults_to_t0() {
        let inst = Instrument::new(
            "X".to_string(),
            AssetType::Stock,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .expect("instrument should build");
        assert_eq!(inst.get_sellable_after_days(), None);
        assert!(!inst.get_sellable_after_days_explicit());
        assert_eq!(inst.sellable_after_days(), 0);

        let resolved = inst.with_sellable_after_days(1);
        assert_eq!(resolved.get_sellable_after_days(), Some(1));
        assert_eq!(resolved.sellable_after_days(), 1);
    }

    #[test]
    fn test_min_quantity_and_step_fallback_to_lot_size() {
        let inst = stock_instrument(Decimal::new(100, 0), None, None);
        assert_eq!(inst.min_quantity(), Decimal::new(100, 0));
        assert_eq!(inst.quantity_step(), Decimal::new(100, 0));
        assert!(inst.explicit_min_quantity().is_none());
        assert!(inst.explicit_quantity_step().is_none());
    }

    #[test]
    fn test_explicit_min_quantity_and_step_override_lot_size() {
        let inst = stock_instrument(
            Decimal::new(100, 0),
            Some(Decimal::new(200, 0)),
            Some(Decimal::ONE),
        );
        assert_eq!(inst.min_quantity(), Decimal::new(200, 0));
        assert_eq!(inst.quantity_step(), Decimal::ONE);
        assert_eq!(inst.lot_size(), Decimal::new(100, 0));
        // 只设一项时另一项仍回落到 lot_size
        let step_only = stock_instrument(Decimal::new(100, 0), None, Some(Decimal::ONE));
        assert_eq!(step_only.min_quantity(), Decimal::new(100, 0));
        assert_eq!(step_only.quantity_step(), Decimal::ONE);
    }

    #[test]
    fn test_instrument_new_rejects_empty_symbol() {
        let result = validate_instrument_inputs(
            "   ",
            AssetType::Stock,
            Decimal::ONE,
            Decimal::ONE,
            Decimal::new(1, 2),
            Decimal::ONE,
            None,
            None,
            None,
            None,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_instrument_new_rejects_non_positive_tick_size() {
        let result = validate_instrument_inputs(
            "AAPL",
            AssetType::Stock,
            Decimal::ONE,
            Decimal::ONE,
            Decimal::ZERO,
            Decimal::ONE,
            None,
            None,
            None,
            None,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_instrument_new_rejects_option_without_underlying() {
        let result = Instrument::new(
            "OPT".to_string(),
            AssetType::Option,
            None,
            None,
            None,
            None,
            None,
            Some(20260101),
            None,
            Some("".to_string()),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        );
        assert!(result.is_err());
    }
}
