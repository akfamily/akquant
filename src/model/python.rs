//! `model` 模块的 Python 绑定（仅 `python` feature 下编译）。
//!
//! 核心结构（[`Instrument`]、[`CorporateAction`]、[`Timer`]）在各自模块里只保留
//! 纯 Rust 方法与 `crate::error::Result` 返回；这里的 `#[pymethods]` 包装保持 Python
//! 可见的类名、属性名与异常类型不变。

use super::corporate_action::{CorporateAction, CorporateActionType, validate_corporate_action_value};
use super::instrument::{Instrument, decimal_to_f64_nearest};
use super::market_data::extract_decimal;
use super::timer::Timer;
use super::types::{AssetType, OptionMarginModel, OptionType, SettlementType};
use chrono::NaiveDate;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;
use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;

#[gen_stub_pymethods]
#[pymethods]
impl Instrument {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (symbol, asset_type, multiplier=None, margin_ratio=None, tick_size=None, option_type=None, strike_price=None, expiry_date=None, lot_size=None, underlying_symbol=None, settlement_type=None, settlement_price=None, option_margin_model=None, implied_volatility=None, reference_volatility=None, sellable_after_days=None, min_quantity=None, quantity_step=None, market=None, board=None, enforce_tick_size=None, enforce_lot_size=None, enforce_price_limit=None, round_fill_price=None, volume_limit_pct=None))]
    pub fn py_new(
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
        let multiplier = multiplier.map(extract_decimal).transpose()?;
        let margin_ratio = margin_ratio.map(extract_decimal).transpose()?;
        let tick_size = tick_size.map(extract_decimal).transpose()?;
        let strike_price = strike_price.map(extract_decimal).transpose()?;
        let lot_size = lot_size.map(extract_decimal).transpose()?;
        let settlement_price = settlement_price.map(extract_decimal).transpose()?;
        let implied_volatility = implied_volatility.map(extract_decimal).transpose()?;
        let reference_volatility = reference_volatility.map(extract_decimal).transpose()?;
        let min_quantity = min_quantity.map(extract_decimal).transpose()?;
        let quantity_step = quantity_step.map(extract_decimal).transpose()?;
        Instrument::new(
            symbol,
            asset_type,
            multiplier,
            margin_ratio,
            tick_size,
            option_type,
            strike_price,
            expiry_date,
            lot_size,
            underlying_symbol,
            settlement_type,
            settlement_price,
            option_margin_model,
            implied_volatility,
            reference_volatility,
            sellable_after_days,
            min_quantity,
            quantity_step,
            market,
            board,
            enforce_tick_size,
            enforce_lot_size,
            enforce_price_limit,
            round_fill_price,
            volume_limit_pct,
        )
        .map_err(Into::into)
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

    /// 返回带已解析 sellable_after_days 的副本(不修改原对象)。
    #[pyo3(name = "with_sellable_after_days")]
    pub fn py_with_sellable_after_days(&self, sellable_after_days: u32) -> Instrument {
        self.with_sellable_after_days(sellable_after_days)
    }

    /// 返回带已解析校验开关与板块的副本(不修改原对象).
    ///
    /// ``board`` 与构造函数同样归一化: 去除首尾空白并转小写, 空串视为 ``None``。
    #[pyo3(name = "with_validation_flags")]
    pub fn py_with_validation_flags(
        &self,
        tick_size: bool,
        lot_size: bool,
        price_limit: bool,
        board: Option<String>,
    ) -> Instrument {
        self.with_validation_flags(tick_size, lot_size, price_limit, board)
    }
}


#[gen_stub_pymethods]
#[pymethods]
impl CorporateAction {
    #[new]
    pub fn py_new(
        symbol: String,
        date: NaiveDate,
        action_type: CorporateActionType,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let val = extract_action_value(value)?;
        let symbol = symbol.trim().to_string();
        validate_corporate_action_value(&symbol, action_type.clone(), val)?;
        Ok(Self {
            symbol,
            date,
            action_type,
            value: val,
        })
    }

    #[getter]
    fn get_symbol(&self) -> String {
        self.symbol.clone()
    }

    #[setter]
    fn set_symbol(&mut self, value: String) {
        self.symbol = value;
    }

    #[getter]
    fn get_date(&self) -> NaiveDate {
        self.date
    }

    #[setter]
    fn set_date(&mut self, value: NaiveDate) {
        self.date = value;
    }

    #[getter]
    fn get_action_type(&self) -> CorporateActionType {
        self.action_type.clone()
    }

    #[setter]
    fn set_action_type(&mut self, value: CorporateActionType) {
        self.action_type = value;
    }

    #[getter]
    fn get_value(&self) -> f64 {
        use rust_decimal::prelude::ToPrimitive;
        self.value.to_f64().unwrap_or(0.0)
    }

    #[setter]
    fn set_value(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let val = extract_action_value(value)?;
        validate_corporate_action_value(&self.symbol, self.action_type.clone(), val)?;
        self.value = val;
        Ok(())
    }
}

/// 公司行动的数值(拆股比例、每股分红): 浮点数按十进制写法取值, 其余同 `extract_decimal`。
fn extract_action_value(value: &Bound<'_, PyAny>) -> PyResult<Decimal> {
    if let Ok(float_value) = value.extract::<f64>() {
        return crate::model::corporate_action::decimal_from_f64_shortest(float_value)
            .ok_or_else(|| PyValueError::new_err("Invalid float"));
    }
    crate::model::market_data::extract_decimal(value)
}

#[gen_stub_pymethods]
#[pymethods]
impl Timer {
    #[getter]
    fn get_timestamp(&self) -> i64 {
        self.timestamp
    }

    #[setter]
    fn set_timestamp(&mut self, value: i64) {
        self.timestamp = value;
    }

    #[getter]
    fn get_payload(&self) -> String {
        self.payload.clone()
    }

    #[setter]
    fn set_payload(&mut self, value: String) {
        self.payload = value;
    }

    #[getter]
    fn get_owner(&self) -> Option<String> {
        self.owner.clone()
    }
}
