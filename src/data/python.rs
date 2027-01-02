//! `data` 模块的 Python 绑定（仅 `python` feature 下编译）。
//!
//! 核心结构（[`DataFeed`]、[`BarAggregator`]、[`BarColumns`]）在各自模块里只保留
//! 纯 Rust 方法与 `crate::error::Result` 返回；这里的 `#[pymethods]` 包装保持 Python
//! 可见的类名、方法名与异常类型不变。

use super::aggregator::BarAggregator;
use super::columns::BarColumns;
use super::feed::DataFeed;
use crate::calendar::python::PySessionResolver;
use chrono::NaiveDate;
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;
use std::collections::HashMap;
use std::sync::Arc;

#[gen_stub_pymethods]
#[pymethods]
impl DataFeed {
    /// 创建空的数据源.
    #[new]
    pub fn py_new() -> Self {
        DataFeed::new()
    }

    /// 从 CSV 文件创建数据源.
    ///
    /// :param path: CSV 文件路径
    /// :param symbol: 标的代码
    /// :return: DataFeed 实例
    #[staticmethod]
    #[pyo3(name = "from_csv")]
    pub fn py_from_csv(path: &str, symbol: &str) -> PyResult<Self> {
        DataFeed::from_csv(path, symbol).map_err(Into::into)
    }

    /// 从 Parquet 文件创建**流式(out-of-core)**数据源.
    ///
    /// 有界内存: 按 chunk_size 行分块经 polars 读取, 内存与文件总量无关。
    /// 要求 parquet 已按 `timestamp` (i64 纳秒 UTC) 升序, 规范列
    /// `timestamp/open/high/low/close/volume` (+ 可选 `symbol`)。
    ///
    /// :param path: Parquet 文件路径
    /// :param symbol: 无 symbol 列时使用的默认标的代码
    /// :param chunk_size: 每次读取的行数 (默认 65536)
    /// :return: DataFeed 实例
    #[staticmethod]
    #[pyo3(name = "from_parquet", signature = (path, symbol=None, chunk_size=None))]
    pub fn py_from_parquet(
        path: &str,
        symbol: Option<String>,
        chunk_size: Option<usize>,
    ) -> PyResult<Self> {
        DataFeed::from_parquet(path, symbol, chunk_size).map_err(Into::into)
    }

    /// 创建实时数据源 (Channel 模式).
    ///
    /// 适用于 CTP 等实时接口推送数据。
    ///
    /// :return: DataFeed 实例
    #[staticmethod]
    #[pyo3(name = "create_live")]
    pub fn py_create_live() -> Self {
        DataFeed::create_live()
    }

    /// 添加 Bar 数据.
    ///
    /// :param bar: K 线数据
    #[pyo3(name = "add_bar")]
    pub fn py_add_bar(&mut self, bar: crate::model::Bar) -> PyResult<()> {
        self.add_bar(bar).map_err(Into::into)
    }

    /// 批量添加 Bar 数据.
    ///
    /// :param bars: K 线数据列表
    #[pyo3(name = "add_bars")]
    pub fn py_add_bars(&mut self, bars: Vec<crate::model::Bar>) -> PyResult<()> {
        self.add_bars(bars).map_err(Into::into)
    }

    /// 从数组批量添加 Bar 数据 (高性能优化 - Zero Copy).
    ///
    /// :param timestamps: 时间戳数组 (int64, 纳秒)
    /// :param opens: 开盘价数组 (float64)
    /// :param highs: 最高价数组 (float64)
    /// :param lows: 最低价数组 (float64)
    /// :param closes: 收盘价数组 (float64)
    /// :param volumes: 成交量数组 (float64)
    /// :param symbol: 标的代码 (可选，单一标的)
    /// :param symbols: 标的代码数组 (可选，多标的，长度需与数据一致)
    /// :param extra: 额外数据字典 {name: array} (可选)
    /// :param interval_starts: bar 区间起点数组 (int64 纳秒, 可选; int64 最小值表示该行未知)
    #[allow(clippy::too_many_arguments)]
    #[pyo3(name = "add_arrays", signature = (timestamps, opens, highs, lows, closes, volumes, symbol=None, symbols=None, extra=None, interval_starts=None))]
    pub fn py_add_arrays(
        &mut self,
        timestamps: &Bound<'_, PyAny>,
        opens: &Bound<'_, PyAny>,
        highs: &Bound<'_, PyAny>,
        lows: &Bound<'_, PyAny>,
        closes: &Bound<'_, PyAny>,
        volumes: &Bound<'_, PyAny>,
        symbol: Option<String>,
        symbols: Option<Vec<String>>,
        extra: Option<HashMap<String, Py<PyAny>>>,
        interval_starts: Option<&Bound<'_, PyAny>>,
        py: Python<'_>,
    ) -> PyResult<()> {
        let columns = BarColumns::from_py_arrays(
            timestamps,
            opens,
            highs,
            lows,
            closes,
            volumes,
            symbol,
            symbols,
            extra,
            interval_starts,
            py,
        )?;
        if self.live_sender.is_some() {
            // 实时模式: 重构为 Bar 事件逐个发送
            self.add_bars(columns.to_bars())
                .map_err(|e| PyValueError::new_err(e.to_string()))
        } else {
            let mut provider = self.provider.lock().expect("provider 锁被污染");
            provider
                .add_bar_columns(columns)
                .map_err(|e| PyValueError::new_err(e.to_string()))
        }
    }

    /// 尚未投递的 K 线的索引.
    ///
    /// 返回 ``(时间戳, 标的编号, 标的名列表, 区间起点)``: 前三项逐行对应(标的编号
    /// 指向标的名列表), 区间起点为 int64 最小值表示该行未知。行序为 ``add_arrays``
    /// 装入的在前、``add_bar`` / ``add_bars`` 装入的在后。流式文件与实时数据源
    /// 无法枚举, 返回 ``None``。
    #[allow(clippy::type_complexity)]
    pub fn pending_bar_index<'py>(
        &self,
        py: Python<'py>,
    ) -> Option<(
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<u32>>,
        Vec<String>,
        Bound<'py, PyArray1<i64>>,
    )> {
        let index = self.provider.lock().expect("provider 锁被污染").pending_bar_index()?;
        Some((
            PyArray1::from_vec(py, index.ts),
            PyArray1::from_vec(py, index.codes),
            index.names,
            PyArray1::from_vec(py, index.starts),
        ))
    }

    /// 按 ``pending_bar_index`` 的行序给区间未知的 K 线补区间起点.
    ///
    /// :param starts: 区间起点数组 (int64 纳秒); int64 最小值表示该行不补
    /// :return: 补上的行数; 已有区间的行不覆盖
    /// :raises ValueError: 行数与尚未投递的 K 线数不一致, 或起点不早于时间戳
    #[pyo3(name = "fill_interval_starts")]
    pub fn py_fill_interval_starts(&self, starts: PyReadonlyArray1<i64>) -> PyResult<usize> {
        let view = starts.as_array();
        let owned;
        let slice = match view.as_slice() {
            Some(slice) => slice,
            None => {
                owned = view.to_vec();
                owned.as_slice()
            }
        };
        self.fill_interval_starts(slice)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// 尚未投递的 Bar / Tick 是否已按时间戳不降序排列.
    ///
    /// 流式文件与实时数据源无法枚举, 视为有序。
    #[pyo3(name = "is_sorted")]
    pub fn py_is_sorted(&self) -> bool {
        self.is_sorted()
    }

    /// 对数据源进行排序 (按时间戳).
    #[pyo3(name = "sort")]
    pub fn py_sort(&self) {
        self.sort();
    }

    /// 添加 Tick 数据.
    ///
    /// :param tick: Tick 数据
    #[pyo3(name = "add_tick")]
    pub fn py_add_tick(&mut self, tick: crate::model::Tick) -> PyResult<()> {
        self.add_tick(tick).map_err(Into::into)
    }

    /// 推送行情源报告的交易日（仅实盘）.
    ///
    /// 行情源（如 CTP 的 ``TradingDay``）报告时刻 ``timestamp_ns`` 属于交易日
    /// ``trading_day``。该事件与行情同序进入引擎：用户传了 ``trading_calendar=`` 时
    /// 不一致只告警；未传（按工作日推算）且所涉交易日尚未开日时，按它修正缺省日历。
    ///
    /// :param timestamp_ns: 报告时刻（UTC 纳秒，与行情时间戳同口径）
    /// :param trading_day: 行情源报告的交易日
    /// :param source: 行情源名称（出现在告警里，如 ``"ctp"``）
    /// :raises RuntimeError: 在回测数据源上调用
    #[pyo3(name = "add_trading_day_hint")]
    pub fn py_add_trading_day_hint(
        &mut self,
        timestamp_ns: i64,
        trading_day: NaiveDate,
        source: String,
    ) -> PyResult<()> {
        self.add_trading_day_hint(timestamp_ns, trading_day, source)
            .map_err(|e| match e {
                crate::error::AkQuantError::ExecutionError(msg) => PyRuntimeError::new_err(msg),
                other => PyValueError::new_err(other.to_string()),
            })
    }

    /// 推送一根未收盘的 K 线（仅实盘）.
    ///
    /// 只用于给声明了 ``intrabar=True`` 的基础周期指标试算临时值；不触发 ``on_bar``，
    /// 不撮合，不进历史。``bar.timestamp`` 须等于这一桶将来收盘 bar 的时间戳；
    /// 该标的此前的收盘 bar 须都已 ``add_bar``。同一桶可重复推送，后到的覆盖先到的。
    ///
    /// :param bar: 未收盘的 K 线
    /// :raises RuntimeError: 在回测数据源上调用
    #[pyo3(name = "add_forming_bar")]
    pub fn py_add_forming_bar(&mut self, bar: crate::model::Bar) -> PyResult<()> {
        self.add_forming_bar(bar).map_err(|e| match e {
            crate::error::AkQuantError::ExecutionError(msg) => PyRuntimeError::new_err(msg),
            other => PyValueError::new_err(other.to_string()),
        })
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl BarAggregator {
    /// 创建 K 线合成器.
    ///
    /// :param feed: 数据源 (合成的 Bar 将添加到此数据源)
    /// :param interval_min: K 线周期 (分钟, 默认 1 分钟)
    /// :param volume_is_cumulative: `on_tick` 的 `volume` 是否为累计量
    ///     (默认 True, 对应 CTP 的日累计 Volume)。回测喂单笔量时传 False。
    /// :param stamp_bar_at_interval_end: 已废弃, 仅为兼容旧调用保留。封闭 bar
    ///     恒用区间终点戳; 传 True 静默接受, 传 False 报错。
    #[new]
    #[pyo3(signature = (feed, interval_min=None, volume_is_cumulative=true, stamp_bar_at_interval_end=None))]
    pub fn py_new(
        feed: DataFeed,
        interval_min: Option<i64>,
        volume_is_cumulative: bool,
        stamp_bar_at_interval_end: Option<bool>,
    ) -> PyResult<Self> {
        if stamp_bar_at_interval_end == Some(false) {
            return Err(PyValueError::new_err(
                "实盘与回测统一用区间终点戳，已不支持起点戳；去掉该参数即可",
            ));
        }
        Ok(Self::new(feed, interval_min, volume_is_cumulative))
    }

    /// 处理新的 Tick 数据
    ///
    /// 所属区间已被封闭推出(例如已由 `flush_due` 补发)的迟到 tick 不参与
    /// OHLC, 其量计入下一根 bar(日累计量守恒), 并计入 `late_tick_count`。
    ///
    /// :param symbol: 标的代码
    /// :param price: 最新价
    /// :param volume: 成交量。`volume_is_cumulative=True` 时为累计成交量
    ///     (TotalVolume); 为 False 时为本笔成交量。
    /// :param timestamp_ns: 时间戳 (纳秒)
    #[pyo3(name = "on_tick")]
    pub fn py_on_tick(
        &mut self,
        symbol: String,
        price: f64,
        volume: f64,
        timestamp_ns: i64,
    ) -> PyResult<()> {
        self.on_tick(symbol, price, volume, timestamp_ns)
            .map_err(Into::into)
    }

    /// 封闭已到期的在形成 bar 并推入数据源.
    ///
    /// 区间终点 `E` + `grace_ns` ≤ `now_ns` 的 bar 被封闭推出(时间戳同 `on_tick`
    /// 封闭的 bar, 即 `E`)。用于实盘: 某品种下一区间迟迟没有 tick 时, 本区间的
    /// bar 也能按时发出。之后到达的同区间 tick(含恰在 `E` 的)视为迟到: 不参与
    /// OHLC, 量计入下一根。
    ///
    /// :param now_ns: 当前时刻 (纳秒)
    /// :param grace_ns: 区间结束后的宽限期 (纳秒, 默认 2 秒)
    /// :return: 本次推出的 bar 根数
    #[pyo3(name = "flush_due", signature = (now_ns, grace_ns=2_000_000_000))]
    pub fn py_flush_due(&mut self, now_ns: i64, grace_ns: i64) -> PyResult<usize> {
        self.flush_due(now_ns, grace_ns).map_err(Into::into)
    }

    /// 开启收盘宽限钳制(实盘).
    ///
    /// tick 时间戳落在其品种所属交易日 D 的 `(收盘(D), 收盘(D) + grace_ns]` 内、且
    /// 早于下一交易日首段起点时, 计入以收盘(D) 结尾的那根 bar(OHLC 与量都含它);
    /// 该 bar 推迟到 `收盘(D) + grace_ns` 再加 `flush_due` 的补发宽限之后才推出,
    /// 并在 `extra["__akq_close_price"]` 写入不晚于收盘的最后一笔价格(引擎按它
    /// 记当日结算价; 引擎只在结构上是钳制收盘 bar 时采用: 实盘、带 `interval_start`、
    /// 时间戳恰为该品种交易日收盘、当日未结算)。收盘按品种自己的时段表取; 午休
    /// 不钳, ALWAYS_OPEN 不钳。
    /// 默认关闭, 由实盘 runner 经行情网关的 `configure_session_clamp` 钩子开启。
    ///
    /// :param resolver: 与引擎同配置的时段解析器(须已 `set_active` 全部合约)
    /// :param grace_ns: 收盘后宽限 (纳秒, 不能为负)
    #[pyo3(name = "set_session_clamp")]
    pub fn py_set_session_clamp(
        &mut self,
        resolver: PyRef<'_, PySessionResolver>,
        grace_ns: i64,
    ) -> PyResult<()> {
        self.set_session_clamp_arc(resolver.arc(), grace_ns)
            .map_err(PyValueError::new_err)
    }

    /// 接入时段解析器, 之后的 tick 按交易时段分桶.
    ///
    /// 股票、基金、期权的内置时段表从交易块的连续竞价起点起算(A 股 60 分钟:
    /// 10:30、11:30、14:00、15:00), 开盘集合竞价的 tick 归首根, 1 分钟周期下单独成
    /// 一根终点为 09:30 的 bar; 块外的 tick 与其余时段表仍按绝对时间取整。须在喂入
    /// tick 之前调用。`set_session_clamp` 也会接入其解析器。
    ///
    /// :param resolver: 与引擎同配置的时段解析器(须已 `set_active` 全部合约)
    #[pyo3(name = "set_session_resolver")]
    pub fn py_set_session_resolver(&mut self, resolver: PyRef<'_, PySessionResolver>) {
        self.set_session_resolver_arc(resolver.arc());
    }

    /// 关闭收盘宽限钳制.
    #[pyo3(name = "clear_session_clamp")]
    pub fn py_clear_session_clamp(&mut self) {
        self.clear_session_clamp();
    }

    /// 某品种的迟到 tick 数(所属区间已封闭推出, 量已计入下一根).
    ///
    /// :param symbol: 标的代码
    /// :return: 迟到 tick 数
    #[pyo3(name = "late_tick_count")]
    pub fn py_late_tick_count(&self, symbol: &str) -> usize {
        self.late_tick_count(symbol)
    }
}

impl BarColumns {

    /// 从 Python numpy 数组批量构建列式存储 (等价于 `from_arrays` 的取数与校验).
    #[allow(clippy::too_many_arguments)]
    pub fn from_py_arrays(
        timestamps: &Bound<'_, PyAny>,
        opens: &Bound<'_, PyAny>,
        highs: &Bound<'_, PyAny>,
        lows: &Bound<'_, PyAny>,
        closes: &Bound<'_, PyAny>,
        volumes: &Bound<'_, PyAny>,
        symbol: Option<String>,
        symbols: Option<Vec<String>>,
        extra: Option<HashMap<String, Py<PyAny>>>,
        interval_starts: Option<&Bound<'_, PyAny>>,
        py: Python<'_>,
    ) -> PyResult<Self> {
        let timestamps: PyReadonlyArray1<i64> = timestamps.extract()?;
        let opens: PyReadonlyArray1<f64> = opens.extract()?;
        let highs: PyReadonlyArray1<f64> = highs.extract()?;
        let lows: PyReadonlyArray1<f64> = lows.extract()?;
        let closes: PyReadonlyArray1<f64> = closes.extract()?;
        let volumes: PyReadonlyArray1<f64> = volumes.extract()?;

        let ts_view = timestamps.as_array();
        let open_view = opens.as_array();
        let high_view = highs.as_array();
        let low_view = lows.as_array();
        let close_view = closes.as_array();
        let volume_view = volumes.as_array();

        let len = ts_view.len();
        if open_view.len() != len
            || high_view.len() != len
            || low_view.len() != len
            || close_view.len() != len
            || volume_view.len() != len
        {
            return Err(PyValueError::new_err(
                "All arrays must have the same length",
            ));
        }

        if let Some(ref syms) = symbols
            && syms.len() != len
        {
            return Err(PyValueError::new_err(
                "symbols array must have the same length as other arrays",
            ));
        }

        let interval_start = match interval_starts {
            Some(arr) if !arr.is_none() => {
                let arr: PyReadonlyArray1<i64> = arr.extract()?;
                let view = arr.as_array();
                if view.len() != len {
                    return Err(PyValueError::new_err(format!(
                        "interval_starts 长度 {} 与行数 {} 不一致",
                        view.len(),
                        len
                    )));
                }
                Some(view.to_vec())
            }
            _ => None,
        };

        // extra 列: 校验长度并拷贝为 owned 列
        let mut extra_map: HashMap<String, Vec<f64>> = HashMap::new();
        if let Some(ref extra_data) = extra {
            for (key, val) in extra_data {
                let arr: PyReadonlyArray1<f64> = val.extract(py)?;
                let view = arr.as_array();
                if view.len() != len {
                    return Err(PyValueError::new_err(format!(
                        "Extra array '{}' must have the same length as other arrays",
                        key
                    )));
                }
                extra_map.insert(key.clone(), view.to_vec());
            }
        }

        // 逐行解析 symbol (与 from_arrays 相同优先级: symbols[i] > symbol > "UNKNOWN")
        let mut sym_vec: Vec<String> = Vec::with_capacity(len);
        for i in 0..len {
            let sym = if let Some(ref syms) = symbols {
                syms[i].clone()
            } else if let Some(ref s) = symbol {
                s.clone()
            } else {
                "UNKNOWN".to_string()
            };
            sym_vec.push(sym);
        }

        Ok(BarColumns {
            ts: ts_view.to_vec(),
            open: open_view.to_vec(),
            high: high_view.to_vec(),
            low: low_view.to_vec(),
            close: close_view.to_vec(),
            volume: volume_view.to_vec(),
            symbols: sym_vec,
            extra_keys: Arc::new(extra_map.keys().cloned().collect()),
            extra: extra_map,
            interval_start,
        })
    }
}
