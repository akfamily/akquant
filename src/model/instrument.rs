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

#[allow(clippy::too_many_arguments)]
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

/// 品种级校验开关; 三项均默认开启。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationFlags {
    pub tick_size: bool,
    pub lot_size: bool,
    pub price_limit: bool,
}

impl Default for ValidationFlags {
    fn default() -> Self {
        Self {
            tick_size: true,
            lot_size: true,
            price_limit: true,
        }
    }
}

/// 所有品种共有的合约属性。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstrumentCore {
    pub symbol: String,
    pub asset_type: AssetType,
    /// 市场归属: CN / HK / US / OTHER; None 表示未设置, 由 Python 解析层推断。
    pub market: Option<String>,
    /// 板块(小写); None 表示未设置。
    pub board: Option<String>,
    pub multiplier: Decimal,
    pub margin_ratio: Decimal,
    pub tick_size: Decimal,
    pub lot_size: Decimal,
    pub min_quantity: Option<Decimal>,
    pub quantity_step: Option<Decimal>,
    /// 买入份额需 N 个交易日后可卖(0=T+0,1=T+1); None 表示未设置, 按 T+0。
    pub sellable_after_days: Option<u32>,
    /// 滑点后成交价是否按 tick_size 向不利方向取整; None 表示未设置(沿用全局开关)。
    ///
    /// 不入存档: 引擎快照用紧凑 msgpack 数组编码, 增删字段会破坏既有存档布局;
    /// 这两个字段只供 Python 解析层读取, 续跑时由规则规格重新下发覆盖。
    #[serde(skip)]
    pub round_fill_price: Option<bool>,
    /// 成交量限制比例覆盖(0 = 不限制); None 表示未设置(沿用全局开关)。
    #[serde(skip)]
    pub volume_limit_pct: Option<f64>,
    pub validation: ValidationFlags,
}

/// 按品种区分的合约属性。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum InstrumentKind {
    Stock {
        expiry_date: Option<u32>,
    },
    Fund,
    Futures {
        expiry_date: Option<u32>,
        settlement_type: Option<SettlementType>,
        settlement_price: Option<Decimal>,
    },
    Option {
        option_margin_model: OptionMarginModel,
        option_type: OptionType,
        strike_price: Decimal,
        expiry_date: Option<u32>,
        underlying_symbol: String,
        settlement_type: Option<SettlementType>,
        /// 到期日标的结算价。配置了就优先于标的最近成交价用于到期结算。
        settlement_price: Option<Decimal>,
        implied_volatility: Option<Decimal>,
        reference_volatility: Option<Decimal>,
    },
    Crypto,
    Forex,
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
/// :ivar board: 板块
/// :ivar enforce_tick_size: 是否执行最小变动价位校验
/// :ivar enforce_lot_size: 是否执行最小交易单位校验
/// :ivar enforce_price_limit: 是否执行涨跌停校验
pub struct Instrument {
    pub core: InstrumentCore,
    pub kind: InstrumentKind,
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
    /// :param board: 板块 (可选, 会去除首尾空白并转为小写)
    /// :param enforce_tick_size: 是否执行最小变动价位校验 (可选, 默认 true)
    /// :param enforce_lot_size: 是否执行最小交易单位校验 (可选, 默认 true)
    /// :param enforce_price_limit: 是否执行涨跌停校验 (可选, 默认 true)
    /// :param round_fill_price: 滑点后成交价是否按 tick_size 向不利方向取整
    ///     (可选, 未设置时沿用全局开关)
    /// :param volume_limit_pct: 成交量限制比例覆盖 (可选, 0 表示不限制,
    ///     未设置时沿用全局开关)
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (symbol, asset_type, multiplier=None, margin_ratio=None, tick_size=None, option_type=None, strike_price=None, expiry_date=None, lot_size=None, underlying_symbol=None, settlement_type=None, settlement_price=None, option_margin_model=None, implied_volatility=None, reference_volatility=None, sellable_after_days=None, min_quantity=None, quantity_step=None, market=None, board=None, enforce_tick_size=None, enforce_lot_size=None, enforce_price_limit=None, round_fill_price=None, volume_limit_pct=None))]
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
        board: Option<String>,
        enforce_tick_size: Option<bool>,
        enforce_lot_size: Option<bool>,
        enforce_price_limit: Option<bool>,
        round_fill_price: Option<bool>,
        volume_limit_pct: Option<f64>,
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
        // 板块不做白名单校验, 合法性由 Python 解析层保证。
        let board_val = board.and_then(|raw| {
            let normalized = raw.trim().to_ascii_lowercase();
            (!normalized.is_empty()).then_some(normalized)
        });
        let validation = ValidationFlags {
            tick_size: enforce_tick_size.unwrap_or(true),
            lot_size: enforce_lot_size.unwrap_or(true),
            price_limit: enforce_price_limit.unwrap_or(true),
        };
        let multiplier_val = multiplier
            .map(extract_decimal)
            .transpose()?
            .unwrap_or(Decimal::ONE);
        let margin_val = margin_ratio
            .map(extract_decimal)
            .transpose()?
            .unwrap_or(Decimal::ONE);
        // 缺省最小变动价位按资产类型分流(与 Python ``rules.market.default_tick_size``
        // 保持一致): 期权 0.0001、基金/债券(含可转债) 0.001、其余 0.01。一律用 0.01
        // 会让 ETF 的合法委托被 tick 校验误拒——QuantConnect Lean 正因"元数据查不到
        // 就默认 0.01"出过止损单被取整到入场价之上的事故。
        let default_tick = match asset_type {
            AssetType::Fund => Decimal::new(1, 3),
            AssetType::Option => Decimal::new(1, 4),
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
        if let Some(v) = volume_limit_pct {
            if !v.is_finite() || v < 0.0 {
                return Err(validation_err(&format!(
                    "volume_limit_pct must be a finite number >= 0, got {v:?}"
                )));
            }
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

        let (core_multiplier, core_margin_ratio, core_lot_size, core_min_quantity, core_quantity_step, core_sellable_after_days) =
            match asset_type {
                AssetType::Stock | AssetType::Fund => (
                    Decimal::ONE,
                    Decimal::ONE,
                    lot_val,
                    min_quantity_val,
                    quantity_step_val,
                    sellable_after_days,
                ),
                AssetType::Futures | AssetType::Option => (
                    multiplier_val,
                    margin_val,
                    Decimal::ONE,
                    None,
                    None,
                    Some(0),
                ),
                AssetType::Crypto => (
                    multiplier_val,
                    Decimal::ONE,
                    lot_val,
                    min_quantity_val,
                    quantity_step_val,
                    Some(0),
                ),
                AssetType::Forex => (
                    multiplier_val,
                    Decimal::new(1, 2),
                    lot_val,
                    min_quantity_val,
                    quantity_step_val,
                    Some(0),
                ),
            };
        let kind = match asset_type {
            AssetType::Stock => InstrumentKind::Stock { expiry_date },
            AssetType::Fund => InstrumentKind::Fund,
            AssetType::Futures => InstrumentKind::Futures {
                expiry_date,
                settlement_type,
                settlement_price: settlement_price_val,
            },
            AssetType::Option => InstrumentKind::Option {
                option_margin_model: option_margin_model.unwrap_or_default(),
                option_type: option_type.unwrap_or(OptionType::Call),
                strike_price: strike_price_val.unwrap_or(Decimal::ZERO),
                expiry_date,
                underlying_symbol: underlying_symbol.unwrap_or_default(),
                settlement_type,
                settlement_price: settlement_price_val,
                implied_volatility: implied_volatility_val,
                reference_volatility: reference_volatility_val,
            },
            AssetType::Crypto => InstrumentKind::Crypto,
            AssetType::Forex => InstrumentKind::Forex,
        };

        Ok(Instrument {
            core: InstrumentCore {
                symbol: clean_symbol,
                asset_type,
                market: market_val,
                board: board_val,
                multiplier: core_multiplier,
                margin_ratio: core_margin_ratio,
                tick_size: tick_val,
                lot_size: core_lot_size,
                min_quantity: core_min_quantity,
                quantity_step: core_quantity_step,
                sellable_after_days: core_sellable_after_days,
                round_fill_price,
                volume_limit_pct,
                validation,
            },
            kind,
        })
    }

    #[getter]
    pub fn get_symbol(&self) -> String {
        self.symbol().to_string()
    }

    #[getter]
    pub fn get_asset_type(&self) -> AssetType {
        self.core.asset_type
    }

    /// 显式设置的 T+N 规则; 未设置时为 None(由 Python 解析层按 market/默认推导)。
    #[getter]
    pub fn get_sellable_after_days(&self) -> Option<u32> {
        self.core.sellable_after_days
    }

    /// 是否显式设置了 sellable_after_days。
    #[getter]
    pub fn get_sellable_after_days_explicit(&self) -> bool {
        self.core.sellable_after_days.is_some()
    }

    /// 市场归属 CN/HK/US/OTHER; 未设置时为 None。
    #[getter]
    pub fn get_market(&self) -> Option<String> {
        self.core.market.clone()
    }

    /// 板块; 未设置时为 None。
    #[getter]
    pub fn get_board(&self) -> Option<String> {
        self.core.board.clone()
    }

    /// 是否执行最小变动价位校验。
    #[getter]
    pub fn get_enforce_tick_size(&self) -> bool {
        self.core.validation.tick_size
    }

    /// 是否执行最小交易单位校验。
    #[getter]
    pub fn get_enforce_lot_size(&self) -> bool {
        self.core.validation.lot_size
    }

    /// 是否执行涨跌停校验。
    #[getter]
    pub fn get_enforce_price_limit(&self) -> bool {
        self.core.validation.price_limit
    }

    /// 显式设置的滑点后成交价取整开关; 未设置时为 None(沿用全局开关)。
    #[getter]
    pub fn get_round_fill_price(&self) -> Option<bool> {
        self.core.round_fill_price
    }

    /// 显式设置的成交量限制比例覆盖; 未设置时为 None(沿用全局开关)。
    #[getter]
    pub fn get_volume_limit_pct(&self) -> Option<f64> {
        self.core.volume_limit_pct
    }

    /// 返回带已解析 sellable_after_days 的副本(不修改原对象)。
    pub fn with_sellable_after_days(&self, sellable_after_days: u32) -> Instrument {
        let mut cloned = self.clone();
        if matches!(
            cloned.kind,
            InstrumentKind::Stock { .. } | InstrumentKind::Fund
        ) {
            cloned.core.sellable_after_days = Some(sellable_after_days);
        }
        cloned
    }

    /// 返回带已解析校验开关与板块的副本(不修改原对象).
    ///
    /// ``board`` 与构造函数同样归一化: 去除首尾空白并转小写, 空串视为 ``None``。
    pub fn with_validation_flags(
        &self,
        tick_size: bool,
        lot_size: bool,
        price_limit: bool,
        board: Option<String>,
    ) -> Instrument {
        let mut cloned = self.clone();
        cloned.core.validation = ValidationFlags {
            tick_size,
            lot_size,
            price_limit,
        };
        cloned.core.board = board.and_then(|raw| {
            let normalized = raw.trim().to_ascii_lowercase();
            (!normalized.is_empty()).then_some(normalized)
        });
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

impl Instrument {
    pub fn symbol(&self) -> &str {
        &self.core.symbol
    }

    pub fn asset_type(&self) -> AssetType {
        self.core.asset_type
    }

    pub fn market(&self) -> Option<&str> {
        self.core.market.as_deref()
    }

    pub fn board(&self) -> Option<&str> {
        self.core.board.as_deref()
    }

    pub fn validation(&self) -> ValidationFlags {
        self.core.validation
    }

    pub fn multiplier(&self) -> Decimal {
        self.core.multiplier
    }

    pub fn margin_ratio(&self) -> Decimal {
        self.core.margin_ratio
    }

    pub fn lot_size(&self) -> Decimal {
        self.core.lot_size
    }

    fn explicit_min_quantity(&self) -> Option<Decimal> {
        self.core.min_quantity
    }

    fn explicit_quantity_step(&self) -> Option<Decimal> {
        self.core.quantity_step
    }

    /// 单笔委托最小数量; 未显式设置时回落到 ``lot_size``。
    pub fn min_quantity(&self) -> Decimal {
        self.explicit_min_quantity().unwrap_or_else(|| self.lot_size())
    }

    /// 数量递增单位; 未显式设置时回落到 ``lot_size``。
    pub fn quantity_step(&self) -> Decimal {
        self.explicit_quantity_step().unwrap_or_else(|| self.lot_size())
    }

    pub fn tick_size(&self) -> Decimal {
        self.core.tick_size
    }

    pub fn expiry_date(&self) -> Option<u32> {
        match &self.kind {
            InstrumentKind::Stock { expiry_date } => *expiry_date,
            InstrumentKind::Futures { expiry_date, .. } => *expiry_date,
            // 0 表示未配置到期日, 视为不到期
            InstrumentKind::Option { expiry_date, .. } => {
                expiry_date.and_then(|d| (d != 0).then_some(d))
            }
            _ => None,
        }
    }

    pub fn underlying_symbol(&self) -> Option<&String> {
        match &self.kind {
            InstrumentKind::Option {
                underlying_symbol, ..
            } => Some(underlying_symbol),
            _ => None,
        }
    }

    pub fn strike_price(&self) -> Option<Decimal> {
        match &self.kind {
            InstrumentKind::Option { strike_price, .. } => Some(*strike_price),
            _ => None,
        }
    }

    pub fn option_type(&self) -> Option<OptionType> {
        match &self.kind {
            InstrumentKind::Option { option_type, .. } => Some(*option_type),
            _ => None,
        }
    }

    pub fn option_margin_model(&self) -> Option<OptionMarginModel> {
        match &self.kind {
            InstrumentKind::Option {
                option_margin_model,
                ..
            } => Some(*option_margin_model),
            _ => None,
        }
    }

    pub fn implied_volatility(&self) -> Option<Decimal> {
        match &self.kind {
            InstrumentKind::Option {
                implied_volatility, ..
            } => *implied_volatility,
            _ => None,
        }
    }

    pub fn reference_volatility(&self) -> Option<Decimal> {
        match &self.kind {
            InstrumentKind::Option {
                reference_volatility,
                ..
            } => *reference_volatility,
            _ => None,
        }
    }

    pub fn settlement_type(&self) -> Option<SettlementType> {
        match &self.kind {
            InstrumentKind::Futures {
                settlement_type, ..
            }
            | InstrumentKind::Option {
                settlement_type, ..
            } => *settlement_type,
            _ => None,
        }
    }

    pub fn settlement_price(&self) -> Option<Decimal> {
        match &self.kind {
            InstrumentKind::Futures {
                settlement_price, ..
            }
            | InstrumentKind::Option {
                settlement_price, ..
            } => *settlement_price,
            _ => None,
        }
    }

    /// 买入份额需 N 个交易日后可卖(0=T+0,1=T+1)。未设置或非股票/基金返回 0(T+0)。
    pub fn sellable_after_days(&self) -> u32 {
        self.core.sellable_after_days.unwrap_or(0)
    }
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) mod test_support {
    use super::*;

    fn stock_core(symbol: &str) -> InstrumentCore {
        InstrumentCore {
            symbol: symbol.to_string(),
            asset_type: AssetType::Stock,
            market: None,
            board: None,
            multiplier: Decimal::ONE,
            margin_ratio: Decimal::ONE,
            tick_size: Decimal::new(1, 2),
            lot_size: Decimal::from(100),
            min_quantity: None,
            quantity_step: None,
            sellable_after_days: Some(1),
            validation: ValidationFlags::default(),
            round_fill_price: None,
            volume_limit_pct: None,
        }
    }

    pub fn stock(symbol: &str) -> Instrument {
        Instrument {
            core: stock_core(symbol),
            kind: InstrumentKind::Stock { expiry_date: None },
        }
    }

    pub fn fund(symbol: &str) -> Instrument {
        Instrument {
            core: InstrumentCore {
                symbol: symbol.to_string(),
                asset_type: AssetType::Fund,
                market: None,
                board: None,
                multiplier: Decimal::ONE,
                margin_ratio: Decimal::ONE,
                tick_size: Decimal::new(1, 3),
                lot_size: Decimal::from(100),
                min_quantity: None,
                quantity_step: None,
                sellable_after_days: Some(1),
                validation: ValidationFlags::default(),
                round_fill_price: None,
                volume_limit_pct: None,
            },
            kind: InstrumentKind::Fund,
        }
    }

    pub fn futures(symbol: &str) -> Instrument {
        Instrument {
            core: InstrumentCore {
                symbol: symbol.to_string(),
                asset_type: AssetType::Futures,
                market: None,
                board: None,
                multiplier: Decimal::from(10),
                margin_ratio: Decimal::new(1, 1),
                tick_size: Decimal::new(2, 1),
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

    pub fn option(symbol: &str) -> Instrument {
        Instrument {
            core: InstrumentCore {
                symbol: symbol.to_string(),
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
                option_margin_model: OptionMarginModel::default(),
                option_type: OptionType::Call,
                strike_price: Decimal::from(100),
                expiry_date: Some(20260101),
                underlying_symbol: "UNDERLYING".to_string(),
                settlement_type: None,
                settlement_price: None,
                implied_volatility: None,
                reference_volatility: None,
            },
        }
    }

    pub fn crypto(symbol: &str) -> Instrument {
        Instrument {
            core: InstrumentCore {
                symbol: symbol.to_string(),
                asset_type: AssetType::Crypto,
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
            kind: InstrumentKind::Crypto,
        }
    }

    pub fn forex(symbol: &str) -> Instrument {
        Instrument {
            core: InstrumentCore {
                symbol: symbol.to_string(),
                asset_type: AssetType::Forex,
                market: None,
                board: None,
                multiplier: Decimal::ONE,
                margin_ratio: Decimal::new(1, 2),
                tick_size: Decimal::new(1, 4),
                lot_size: Decimal::from(100_000),
                min_quantity: None,
                quantity_step: None,
                sellable_after_days: Some(0),
                validation: ValidationFlags::default(),
                round_fill_price: None,
                volume_limit_pct: None,
            },
            kind: InstrumentKind::Forex,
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

    fn new_default(asset_type: AssetType) -> Instrument {
        Instrument::new(
            "X".to_string(),
            asset_type,
            None, None, None, None, None, None, None, None, None, None, None, None,
            None, None, None, None, None, None, None, None, None,
            None,
            None,
        )
        .expect("instrument should build")
    }

    #[test]
    fn test_new_defaults_validation_flags_enabled() {
        let inst = new_default(AssetType::Stock);
        assert_eq!(inst.asset_type(), AssetType::Stock);
        assert_eq!(inst.validation(), ValidationFlags::default());
        assert!(inst.validation().tick_size);
        assert!(inst.validation().lot_size);
        assert!(inst.validation().price_limit);
        assert_eq!(inst.board(), None);
    }

    #[test]
    fn test_new_sets_board_and_validation_flags() {
        pyo3::Python::initialize();
        let inst = pyo3::Python::attach(|py| {
            let lot_size = pyo3::types::PyFloat::new(py, 200.0);
            Instrument::new(
                "688001.SH".to_string(),
                AssetType::Stock,
                None, None, None, None, None, None, Some(lot_size.as_any()), None, None, None,
                None, None, None, Some(1), None, None, Some("CN".to_string()),
                Some(" STAR ".to_string()), Some(false), Some(true), Some(false),
                None,
                None,
            )
        })
        .expect("instrument should build");
        assert_eq!(inst.core.market.as_deref(), Some("CN"));
        assert_eq!(inst.core.board.as_deref(), Some("star"));
        assert!(!inst.validation().tick_size);
        assert!(inst.validation().lot_size);
        assert!(!inst.validation().price_limit);
        assert!(!inst.get_enforce_tick_size());
        assert!(inst.get_enforce_lot_size());
        assert!(!inst.get_enforce_price_limit());
        assert_eq!(inst.get_board().as_deref(), Some("star"));
    }

    #[test]
    fn test_new_stores_asset_specific_core_defaults() {
        let stock = new_default(AssetType::Stock);
        assert_eq!(stock.multiplier(), Decimal::ONE);
        assert_eq!(stock.margin_ratio(), Decimal::ONE);
        assert_eq!(stock.lot_size(), Decimal::ONE);
        assert_eq!(stock.tick_size(), Decimal::new(1, 2));
        assert_eq!(stock.sellable_after_days(), 0);
        assert_eq!(stock.get_sellable_after_days(), None);
        assert!(!stock.get_sellable_after_days_explicit());

        let fund = new_default(AssetType::Fund);
        assert_eq!(fund.tick_size(), Decimal::new(1, 3));

        let futures = new_default(AssetType::Futures);
        assert_eq!(futures.lot_size(), Decimal::ONE);
        assert_eq!(futures.tick_size(), Decimal::new(1, 2));
        assert!(futures.explicit_min_quantity().is_none());
        assert_eq!(futures.get_sellable_after_days(), Some(0));
        assert!(futures.get_sellable_after_days_explicit());

        let forex = new_default(AssetType::Forex);
        assert_eq!(forex.margin_ratio(), Decimal::new(1, 2));
    }

    #[test]
    fn test_new_option_default_tick_is_one_ten_thousandth() {
        pyo3::Python::initialize();
        let inst = pyo3::Python::attach(|py| {
            let strike_price = pyo3::types::PyFloat::new(py, 100.0);
            Instrument::new(
                "OPT".to_string(),
                AssetType::Option,
                None,
                None,
                None,
                Some(OptionType::Call),
                Some(strike_price.as_any()),
                None,
                None,
                Some("UNDERLYING".to_string()),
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
        })
        .expect("instrument should build");
        assert_eq!(inst.tick_size(), Decimal::new(1, 4));
    }

    #[test]
    fn test_new_option_expiry_zero_maps_to_none() {
        pyo3::Python::initialize();
        let inst = pyo3::Python::attach(|py| {
            let strike_price = pyo3::types::PyFloat::new(py, 100.0);
            Instrument::new(
                "OPT".to_string(),
                AssetType::Option,
                None, None, None, Some(OptionType::Call), Some(strike_price.as_any()), Some(0),
                None, Some("UNDERLYING".to_string()), None, None, None, None, None, None, None,
                None, None, None, None, None, None,
                None,
                None,
            )
        })
        .expect("instrument should build");
        assert_eq!(inst.expiry_date(), None);
        assert_eq!(inst.strike_price(), Some(Decimal::new(100, 0)));
    }

    #[test]
    fn test_with_sellable_after_days_only_affects_stock_and_fund() {
        let stock = stock_instrument(Decimal::new(100, 0), None, None);
        let resolved = stock.with_sellable_after_days(0);
        assert_eq!(resolved.sellable_after_days(), 0);
        assert_eq!(stock.sellable_after_days(), 1);

        let mut futures = new_default(AssetType::Futures);
        futures.core.sellable_after_days = None;
        let same = futures.with_sellable_after_days(1);
        assert_eq!(same.sellable_after_days(), 0);
    }

    #[test]
    fn test_with_validation_flags_sets_flags_and_normalizes_board() {
        let stock = stock_instrument(Decimal::new(100, 0), None, None);
        let resolved =
            stock.with_validation_flags(false, true, false, Some(" STAR ".to_string()));
        assert!(!resolved.validation().tick_size);
        assert!(resolved.validation().lot_size);
        assert!(!resolved.validation().price_limit);
        assert_eq!(resolved.board(), Some("star"));
        // 原对象不受影响
        assert!(stock.validation().tick_size);
        assert_eq!(stock.board(), None);
        // 空白板块视为 None
        let blank = stock.with_validation_flags(true, true, true, Some("   ".to_string()));
        assert_eq!(blank.board(), None);
    }

    fn stock_instrument(
        lot_size: Decimal,
        min_quantity: Option<Decimal>,
        quantity_step: Option<Decimal>,
    ) -> Instrument {
        Instrument {
            core: InstrumentCore {
                symbol: "600000.SH".to_string(),
                asset_type: AssetType::Stock,
                market: None,
                board: None,
                multiplier: Decimal::ONE,
                margin_ratio: Decimal::ONE,
                tick_size: Decimal::new(1, 2),
                lot_size,
                min_quantity,
                quantity_step,
                sellable_after_days: Some(1),
                validation: ValidationFlags::default(),
                round_fill_price: None,
                volume_limit_pct: None,
            },
            kind: InstrumentKind::Stock { expiry_date: None },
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
