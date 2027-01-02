#[cfg(feature = "python")]
use chrono::{NaiveDate, NaiveDateTime, SecondsFormat, TimeZone, Utc};
#[cfg(feature = "python")]
use pyo3::exceptions::{PyTypeError, PyValueError};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyBytes;
#[cfg(feature = "python")]
use pyo3_stub_gen::derive::*;
use rust_decimal::Decimal;
#[cfg(feature = "python")]
use rust_decimal::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

/// `Bar.extra` 的存储: 跨 bar 共享的键名 + 本行数值.
///
/// 列式数据逐根重构 bar 时键名完全相同, 每根都建 `HashMap` 要复制每个键字符串并
/// 重新哈希; 派发与流水线暂存还会各自深拷贝一份 (实测 8 列时每 bar 约 5 微秒,
/// 接近无 extra 时的一半). 这里把键名共享成一个 `Arc`, 数值只存本行切片, 克隆仅
/// 加引用计数; 需要字典形态时 (`bar.extra` / pickle) 再物化.
#[derive(Debug, Clone, Default)]
pub struct BarExtra(Option<Arc<ExtraRow>>);

#[derive(Debug, Clone)]
struct ExtraRow {
    keys: Arc<Vec<String>>,
    values: Box<[f64]>,
}

impl BarExtra {
    /// 空 extra.
    pub fn new() -> Self {
        Self(None)
    }

    /// 由字典构建 (Python 传参、聚合器逐根拼装的路径).
    pub fn from_map(map: HashMap<String, f64>) -> Self {
        if map.is_empty() {
            return Self(None);
        }
        let (keys, values): (Vec<String>, Vec<f64>) = map.into_iter().unzip();
        Self::from_parts(Arc::new(keys), values)
    }

    /// 由列式数据第 `row` 行构建; `keys` 由各 bar 共享, 只复制数值.
    pub fn from_columns(keys: &Arc<Vec<String>>, columns: &HashMap<String, Vec<f64>>, row: usize) -> Self {
        if keys.is_empty() {
            return Self(None);
        }
        let values: Vec<f64> = keys
            .iter()
            .map(|k| columns.get(k).and_then(|col| col.get(row)).copied().unwrap_or(f64::NAN))
            .collect();
        Self::from_parts(Arc::clone(keys), values)
    }

    fn from_parts(keys: Arc<Vec<String>>, values: Vec<f64>) -> Self {
        if keys.is_empty() {
            return Self(None);
        }
        debug_assert_eq!(keys.len(), values.len(), "extra 键与值数量不一致");
        Self(Some(Arc::new(ExtraRow {
            keys,
            values: values.into_boxed_slice(),
        })))
    }

    /// 字段数.
    pub fn len(&self) -> usize {
        self.0.as_ref().map_or(0, |row| row.values.len())
    }

    /// 是否没有自定义字段.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 按键取值.
    pub fn get(&self, key: &str) -> Option<&f64> {
        let row = self.0.as_ref()?;
        row.keys
            .iter()
            .position(|k| k == key)
            .map(|i| &row.values[i])
    }

    /// 逐项遍历 `(键, 值)`.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &f64)> {
        self.0
            .iter()
            .flat_map(|row| row.keys.iter().map(String::as_str).zip(row.values.iter()))
    }

    /// 写入一个字段 (键名列表是共享的, 需要时按写时复制展开).
    pub fn insert(&mut self, key: String, value: f64) {
        let Some(arc) = self.0.as_mut() else {
            *self = Self::from_map(HashMap::from([(key, value)]));
            return;
        };
        let row = Arc::make_mut(arc);
        let keys = Arc::make_mut(&mut row.keys);
        if let Some(i) = keys.iter().position(|k| *k == key) {
            row.values[i] = value;
            return;
        }
        keys.push(key);
        let mut values = row.values.to_vec();
        values.push(value);
        row.values = values.into_boxed_slice();
    }

    /// 物化为字典 (Python `bar.extra` 的返回形态).
    pub fn to_map(&self) -> HashMap<String, f64> {
        let mut map = HashMap::with_capacity(self.len());
        for (k, v) in self.iter() {
            map.insert(k.to_string(), *v);
        }
        map
    }
}

impl From<HashMap<String, f64>> for BarExtra {
    fn from(map: HashMap<String, f64>) -> Self {
        Self::from_map(map)
    }
}

/// 序列化为普通映射: 与历史上的 `HashMap<String, f64>` 线格式一致 (pickle/检查点).
impl Serialize for BarExtra {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(self.len()))?;
        for (k, v) in self.iter() {
            map.serialize_entry(k, v)?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for BarExtra {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let map = HashMap::<String, f64>::deserialize(deserializer)?;
        Ok(Self::from_map(map))
    }
}

#[cfg(feature = "python")]
fn format_timestamp_iso(timestamp: i64) -> String {
    let secs = timestamp.div_euclid(1_000_000_000);
    let nanos = timestamp.rem_euclid(1_000_000_000) as u32;

    if let Some(dt) = Utc.timestamp_opt(secs, nanos).single() {
        dt.to_rfc3339_opts(SecondsFormat::AutoSi, true)
    } else {
        timestamp.to_string()
    }
}

#[cfg_attr(feature = "python", gen_stub_pyclass)]
#[cfg_attr(feature = "python", pyclass(from_py_object))]
#[derive(Debug, Clone, Serialize, Deserialize)]
/// K 线数据结构.
///
/// :ivar timestamp: Unix 时间戳 (纳秒)
/// :ivar open: 开盘价
/// :ivar high: 最高价
/// :ivar low: 最低价
/// :ivar close: 收盘价
/// :ivar volume: 成交量
/// :ivar symbol: 标的代码
pub struct Bar {
    pub timestamp: i64, // Unix 时间戳 (纳秒)
    pub open: Decimal,
    pub high: Decimal,
    pub low: Decimal,
    pub close: Decimal,
    pub volume: Decimal,
    pub symbol: String, // 标的代码
    pub extra: BarExtra, // 自定义字段
    /// 该 bar 所属周期。基础输入 bar 为 `None`; 引擎 `WindowAggregator` 聚合出的
    /// 窗口 bar 带 `"5min"` / `"1h"` / `"1d"` 之类的标签, 供共用回调分流。
    #[serde(default)]
    pub freq: Option<String>,
    /// 区间起点（UTC 纳秒，不含）：bar 覆盖 `(interval_start, timestamp]`。
    /// `None` 表示未知，按“时间戳前 1ns”判断时段。由数据入口填写。
    #[serde(default)]
    pub interval_start: Option<i64>,
}

/// pickle 还原函数: 由 `Bar.__reduce__` 引用.
#[cfg(feature = "python")]
#[pyfunction]
pub fn _restore_bar(data: &[u8]) -> PyResult<Bar> {
    rmp_serde::from_slice(data).map_err(|e| PyValueError::new_err(format!("Bar 反序列化失败: {e}")))
}

#[cfg(feature = "python")]
#[gen_stub_pymethods]
#[pymethods]
impl Bar {
    // 字段上的 `#[pyo3(get, set)]` 改为 getter/setter 方法: pyo3 字段属性不能写在
    // `cfg_attr` 里, 而 `#[pyclass]` 在无 python feature 时被门控掉。Python 侧属性
    // 名与行为不变。
    #[getter]
    fn get_timestamp(&self) -> i64 {
        self.timestamp
    }

    #[setter]
    fn set_timestamp(&mut self, value: i64) {
        self.timestamp = value;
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
    fn get_freq(&self) -> Option<String> {
        self.freq.clone()
    }

    #[setter]
    fn set_freq(&mut self, value: Option<String>) {
        self.freq = value;
    }

    #[getter]
    fn get_interval_start(&self) -> Option<i64> {
        self.interval_start
    }

    #[setter]
    fn set_interval_start(&mut self, value: Option<i64>) {
        self.interval_start = value;
    }

    /// pickle 支持: 以具名 MessagePack 编码还原.
    fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, (Py<PyBytes>,))> {
        let data = rmp_serde::to_vec_named(self)
            .map_err(|e| PyValueError::new_err(format!("Bar 序列化失败: {e}")))?;
        let restore = py
            .import("akquant.akquant")?
            .getattr("_restore_bar")?
            .unbind();
        Ok((restore, (PyBytes::new(py, &data).unbind(),)))
    }

    /// 创建 Bar 对象.
    ///
    /// :param timestamp: Unix 时间戳 (纳秒)
    /// :param open: 开盘价
    /// :param high: 最高价
    /// :param low: 最低价
    /// :param close: 收盘价
    /// :param volume: 成交量
    /// :param symbol: 标的代码
    /// :param extra: 自定义字段 (可选)
    /// :param freq: 周期标签 (可选, 引擎聚合出的窗口 bar 才带)
    /// :param interval_start: 区间起点 (UTC 纳秒, 可选)
    #[new]
    #[pyo3(signature = (timestamp, open, high, low, close, volume, symbol, extra=None, freq=None, interval_start=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        timestamp: &Bound<'_, PyAny>,
        open: &Bound<'_, PyAny>,
        high: &Bound<'_, PyAny>,
        low: &Bound<'_, PyAny>,
        close: &Bound<'_, PyAny>,
        volume: &Bound<'_, PyAny>,
        symbol: String,
        extra: Option<HashMap<String, f64>>,
        freq: Option<String>,
        interval_start: Option<i64>,
    ) -> PyResult<Self> {
        let ts_val = extract_timestamp(timestamp)?;
        let open_val = extract_decimal(open)?;
        let high_val = extract_decimal(high)?;
        let low_val = extract_decimal(low)?;
        let close_val = extract_decimal(close)?;
        let volume_val = extract_decimal(volume)?;

        Ok(Bar {
            timestamp: ts_val,
            open: open_val,
            high: high_val,
            low: low_val,
            close: close_val,
            volume: volume_val,
            symbol,
            extra: BarExtra::from_map(extra.unwrap_or_default()),
            freq,
            interval_start,
        })
    }

    #[getter]
    fn get_open(&self) -> f64 {
        self.open.to_f64().unwrap_or_default()
    }

    #[setter]
    fn set_open(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.open = extract_decimal(value)?;
        Ok(())
    }

    #[getter]
    fn get_high(&self) -> f64 {
        self.high.to_f64().unwrap_or_default()
    }

    #[setter]
    fn set_high(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.high = extract_decimal(value)?;
        Ok(())
    }

    #[getter]
    fn get_low(&self) -> f64 {
        self.low.to_f64().unwrap_or_default()
    }

    #[setter]
    fn set_low(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.low = extract_decimal(value)?;
        Ok(())
    }

    #[getter]
    fn get_close(&self) -> f64 {
        self.close.to_f64().unwrap_or_default()
    }

    #[setter]
    fn set_close(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.close = extract_decimal(value)?;
        Ok(())
    }

    #[getter]
    fn get_volume(&self) -> f64 {
        self.volume.to_f64().unwrap_or_default()
    }

    #[setter]
    fn set_volume(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.volume = extract_decimal(value)?;
        Ok(())
    }

    /// 获取格式化的时间 ISO 8601 字符串 (UTC).
    #[getter]
    pub fn timestamp_iso(&self) -> String {
        format_timestamp_iso(self.timestamp)
    }

    /// 自定义字段字典 (每次读取返回一份新的 dict).
    #[getter]
    fn get_extra(&self) -> HashMap<String, f64> {
        self.extra.to_map()
    }

    #[setter]
    fn set_extra(&mut self, value: HashMap<String, f64>) {
        self.extra = BarExtra::from_map(value);
    }

    pub fn __repr__(&self) -> String {
        match &self.freq {
            Some(freq) => format!(
                "Bar(symbol={}, time={}, close={}, freq={})",
                self.symbol, self.timestamp, self.close, freq
            ),
            None => format!(
                "Bar(symbol={}, time={}, close={})",
                self.symbol, self.timestamp, self.close
            ),
        }
    }
}

#[cfg_attr(feature = "python", gen_stub_pyclass)]
#[cfg_attr(feature = "python", pyclass(from_py_object))]
#[derive(Debug, Clone, Serialize, Deserialize)]
/// Tick 数据结构.
///
/// :ivar timestamp: Unix 时间戳 (纳秒)
/// :ivar price: 最新价
/// :ivar volume: 成交量
/// :ivar symbol: 标的代码
/// :ivar bid_price: 买一价, 无报价为 None
/// :ivar ask_price: 卖一价, 无报价为 None
/// :ivar bid_volume: 买一量, 无报价为 None
/// :ivar ask_volume: 卖一量, 无报价为 None
pub struct Tick {
    pub timestamp: i64,
    pub price: Decimal,
    pub volume: Decimal,
    pub symbol: String,
    /// 一档盘口; 旧版序列化数据没有该字段, 还原为无报价
    #[serde(default)]
    pub book: TopOfBook,
}

/// 一档盘口: 买一、卖一的价格与挂单量, 无报价的一侧为 None.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TopOfBook {
    pub bid_price: Option<Decimal>,
    pub ask_price: Option<Decimal>,
    pub bid_volume: Option<Decimal>,
    pub ask_volume: Option<Decimal>,
}

#[cfg(feature = "python")]
fn optional_decimal(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Decimal>> {
    match value {
        Some(v) if !v.is_none() => extract_decimal(v).map(Some),
        _ => Ok(None),
    }
}

#[cfg(feature = "python")]
fn optional_f64(value: Option<Decimal>) -> Option<f64> {
    value.and_then(|v| v.to_f64())
}

/// pickle 还原函数: 由 `Tick.__reduce__` 引用.
#[cfg(feature = "python")]
#[pyfunction]
pub fn _restore_tick(data: &[u8]) -> PyResult<Tick> {
    rmp_serde::from_slice(data)
        .map_err(|e| PyValueError::new_err(format!("Tick 反序列化失败: {e}")))
}

#[cfg(feature = "python")]
#[gen_stub_pymethods]
#[pymethods]
impl Tick {
    // 字段上的 `#[pyo3(get, set)]` 改为 getter/setter 方法, 原因同 `Bar`。
    #[getter]
    fn get_timestamp(&self) -> i64 {
        self.timestamp
    }

    #[setter]
    fn set_timestamp(&mut self, value: i64) {
        self.timestamp = value;
    }

    #[getter]
    fn get_symbol(&self) -> String {
        self.symbol.clone()
    }

    #[setter]
    fn set_symbol(&mut self, value: String) {
        self.symbol = value;
    }

    /// pickle 支持: 以具名 MessagePack 编码还原.
    fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, (Py<PyBytes>,))> {
        let data = rmp_serde::to_vec_named(self)
            .map_err(|e| PyValueError::new_err(format!("Tick 序列化失败: {e}")))?;
        let restore = py
            .import("akquant.akquant")?
            .getattr("_restore_tick")?
            .unbind();
        Ok((restore, (PyBytes::new(py, &data).unbind(),)))
    }

    /// 创建 Tick 对象.
    ///
    /// :param timestamp: Unix 时间戳 (纳秒, int) 或 日期字符串 (str, "YYYY-MM-DD" / "YYYY-MM-DD HH:MM:SS")
    /// :param price: 最新价
    /// :param volume: 成交量
    /// :param symbol: 标的代码
    /// :param bid_price: 买一价 (可选, 无报价不传或传 None)
    /// :param ask_price: 卖一价 (可选)
    /// :param bid_volume: 买一量 (可选)
    /// :param ask_volume: 卖一量 (可选)
    #[new]
    #[pyo3(signature = (timestamp, price, volume, symbol, bid_price=None, ask_price=None, bid_volume=None, ask_volume=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        timestamp: &Bound<'_, PyAny>,
        price: &Bound<'_, PyAny>,
        volume: &Bound<'_, PyAny>,
        symbol: String,
        bid_price: Option<&Bound<'_, PyAny>>,
        ask_price: Option<&Bound<'_, PyAny>>,
        bid_volume: Option<&Bound<'_, PyAny>>,
        ask_volume: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let ts_val = extract_timestamp(timestamp)?;
        let price_val = extract_decimal(price)?;
        let volume_val = extract_decimal(volume)?;

        Ok(Tick {
            timestamp: ts_val,
            price: price_val,
            volume: volume_val,
            symbol,
            book: TopOfBook {
                bid_price: optional_decimal(bid_price)?,
                ask_price: optional_decimal(ask_price)?,
                bid_volume: optional_decimal(bid_volume)?,
                ask_volume: optional_decimal(ask_volume)?,
            },
        })
    }

    #[getter]
    fn get_price(&self) -> f64 {
        self.price.to_f64().unwrap_or_default()
    }

    #[setter]
    fn set_price(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.price = extract_decimal(value)?;
        Ok(())
    }

    #[getter]
    fn get_volume(&self) -> f64 {
        self.volume.to_f64().unwrap_or_default()
    }

    #[setter]
    fn set_volume(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.volume = extract_decimal(value)?;
        Ok(())
    }

    /// 获取格式化的时间 ISO 8601 字符串 (UTC).
    #[getter]
    pub fn timestamp_iso(&self) -> String {
        format_timestamp_iso(self.timestamp)
    }

    /// 买一价, 无报价为 None.
    #[getter]
    fn get_bid_price(&self) -> Option<f64> {
        optional_f64(self.book.bid_price)
    }

    #[setter]
    fn set_bid_price(&mut self, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.book.bid_price = optional_decimal(value)?;
        Ok(())
    }

    /// 卖一价, 无报价为 None.
    #[getter]
    fn get_ask_price(&self) -> Option<f64> {
        optional_f64(self.book.ask_price)
    }

    #[setter]
    fn set_ask_price(&mut self, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.book.ask_price = optional_decimal(value)?;
        Ok(())
    }

    /// 买一量, 无报价为 None.
    #[getter]
    fn get_bid_volume(&self) -> Option<f64> {
        optional_f64(self.book.bid_volume)
    }

    #[setter]
    fn set_bid_volume(&mut self, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.book.bid_volume = optional_decimal(value)?;
        Ok(())
    }

    /// 卖一量, 无报价为 None.
    #[getter]
    fn get_ask_volume(&self) -> Option<f64> {
        optional_f64(self.book.ask_volume)
    }

    #[setter]
    fn set_ask_volume(&mut self, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.book.ask_volume = optional_decimal(value)?;
        Ok(())
    }

    pub fn __repr__(&self) -> String {
        format!(
            "Tick(symbol={}, time={}, price={})",
            self.symbol, self.timestamp, self.price
        )
    }
}

// Helper functions
#[cfg(feature = "python")]
pub fn extract_timestamp(timestamp: &Bound<'_, PyAny>) -> PyResult<i64> {
    if let Ok(val) = timestamp.extract::<i64>() {
        let normalized = if val.abs() < 1_000_000_000_000 {
            val * 1_000_000_000
        } else {
            val
        };
        Ok(normalized)
    } else if let Ok(s) = timestamp.extract::<String>() {
        // Try YYYY-MM-DD HH:MM:SS
        if let Ok(dt) = NaiveDateTime::parse_from_str(&s, "%Y-%m-%d %H:%M:%S") {
            Ok(dt
                .and_utc()
                .timestamp_nanos_opt()
                .unwrap_or(dt.and_utc().timestamp() * 1_000_000_000))
        } else if let Ok(date) = NaiveDate::parse_from_str(&s, "%Y-%m-%d") {
            // Default to 00:00:00 UTC
            let dt = date.and_hms_opt(0, 0, 0).expect("00:00:00 是合法时刻").and_utc();
            Ok(dt
                .timestamp_nanos_opt()
                .unwrap_or(dt.timestamp() * 1_000_000_000))
        } else {
            Err(PyValueError::new_err(format!(
                "Invalid date format: {}. Expected YYYY-MM-DD or YYYY-MM-DD HH:MM:SS",
                s
            )))
        }
    } else {
        Err(PyTypeError::new_err(
            "timestamp must be int (unix timestamp) or str (YYYY-MM-DD or YYYY-MM-DD HH:MM:SS)",
        ))
    }
}

#[cfg(feature = "python")]
pub fn extract_decimal(value: &Bound<'_, PyAny>) -> PyResult<Decimal> {
    if let Ok(f) = value.extract::<f64>() {
        Decimal::from_f64_retain(f).ok_or_else(|| PyValueError::new_err("Invalid float"))
    } else if let Ok(s) = value.extract::<String>() {
        Decimal::from_str(&s).map_err(|e| PyValueError::new_err(e.to_string()))
    } else if let Ok(i) = value.extract::<i64>() {
        Ok(Decimal::from(i))
    } else {
        Err(PyTypeError::new_err("Value must be float, str or int"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::aggregator::BAR_CLOSE_PRICE_KEY;

    /// 加入一档盘口之前的 Tick 序列化格式.
    #[derive(Serialize)]
    struct TickBeforeBook {
        timestamp: i64,
        price: Decimal,
        volume: Decimal,
        symbol: String,
    }

    #[test]
    fn tick_serialized_before_book_restores_without_quotes() {
        let old = TickBeforeBook {
            timestamp: 1,
            price: Decimal::from(10),
            volume: Decimal::from(2),
            symbol: "X".to_string(),
        };
        let bytes = rmp_serde::to_vec_named(&old).unwrap();
        let tick: Tick = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(tick.price, Decimal::from(10));
        assert_eq!(tick.book, TopOfBook::default());
    }

    fn sample_extra() -> HashMap<String, f64> {
        HashMap::from([
            ("factor".to_string(), 1.5),
            ("amount".to_string(), 2.5),
            (BAR_CLOSE_PRICE_KEY.to_string(), 10.5),
        ])
    }

    #[test]
    fn bar_extra_serde_wire_format_is_plain_map() {
        // 新格式写出的字节要能被旧的 `HashMap<String, f64>` 读回 (pickle 兼容)
        let extra = BarExtra::from_map(sample_extra());
        let bytes = rmp_serde::to_vec_named(&extra).unwrap();
        let as_map: HashMap<String, f64> = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(as_map, sample_extra());

        // 旧格式 (普通 map) 写出的字节要能被新类型读回
        let map_bytes = rmp_serde::to_vec_named(&sample_extra()).unwrap();
        let restored: BarExtra = rmp_serde::from_slice(&map_bytes).unwrap();
        assert_eq!(restored.to_map(), sample_extra());
        assert_eq!(restored.len(), 3);
    }

    #[test]
    fn bar_extra_roundtrips_through_bar_serde() {
        let bar = Bar {
            timestamp: 7,
            open: Decimal::from(1),
            high: Decimal::from(2),
            low: Decimal::from(1),
            close: Decimal::from(2),
            volume: Decimal::from(3),
            symbol: "A".to_string(),
            extra: BarExtra::from_map(sample_extra()),
            freq: Some("5min".to_string()),
            interval_start: Some(0),
        };
        let bytes = rmp_serde::to_vec_named(&bar).unwrap();
        let back: Bar = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(back.extra.to_map(), sample_extra());
        assert_eq!(back.extra.get("factor"), Some(&1.5));
        assert_eq!(back.extra.get("missing"), None);
    }

    #[test]
    fn bar_extra_insert_is_copy_on_write() {
        let keys = Arc::new(vec!["factor".to_string()]);
        let columns = HashMap::from([("factor".to_string(), vec![1.0, 2.0])]);
        let mut first = BarExtra::from_columns(&keys, &columns, 0);
        let second = first.clone();
        first.insert("factor".to_string(), 9.0);
        first.insert("new".to_string(), 3.0);
        assert_eq!(first.get("factor"), Some(&9.0));
        assert_eq!(first.get("new"), Some(&3.0));
        // 克隆出去的那份不受影响
        assert_eq!(second.get("factor"), Some(&1.0));
        assert_eq!(second.get("new"), None);
        assert_eq!(second.len(), 1);
    }

    #[test]
    fn bar_extra_from_columns_copies_row_values() {
        let keys = Arc::new(vec!["a".to_string(), "b".to_string()]);
        let columns = HashMap::from([
            ("a".to_string(), vec![1.0, 2.0]),
            ("b".to_string(), vec![10.0, 20.0]),
        ]);
        let e0 = BarExtra::from_columns(&keys, &columns, 0);
        let e1 = BarExtra::from_columns(&keys, &columns, 1);
        assert_eq!(e0.to_map(), HashMap::from([("a".into(), 1.0), ("b".into(), 10.0)]));
        assert_eq!(e1.to_map(), HashMap::from([("a".into(), 2.0), ("b".into(), 20.0)]));
        assert!(BarExtra::from_columns(&Arc::new(Vec::new()), &HashMap::new(), 0).is_empty());
    }
}
