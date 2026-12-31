use super::*;

#[gen_stub_pymethods]
#[pymethods]
impl StrategyContext {
    /// 按订单号查订单(本槽账本在途 → 上下文在途 → 终态留档).
    ///
    /// :param order_id: 订单号
    /// :return: 订单快照, 查不到为 None
    fn find_order(&self, order_id: &str) -> Option<Order> {
        self.order_ledger
            .lock()
            .expect("order_ledger 锁被污染")
            .find(order_id, &self.active_orders_arc)
    }

    /// 把历史缓冲区的保留长度加到至少 ``capacity``(只增不减, 已有数据保留).
    ///
    /// 策略取的历史比保留的多时由框架调用; 多个策略共用一份缓冲区, 别的策略已经
    /// 加长过时这里什么也不做。
    ///
    /// :param capacity: 需要保留的行数
    /// :return: 是否真的加长了(此前保留的不够)
    fn ensure_history_capacity(&self, capacity: usize) -> bool {
        match &self.history_buffer {
            Some(buffer) => buffer
                .write()
                .expect("history_buffer 写锁被污染")
                .ensure_capacity(capacity),
            None => false,
        }
    }

    /// 整体替换若干标的的 K 线历史, 返回回放序列.
    ///
    /// 对 ``bars`` 里出现的每个标的: 清除基础周期历史、全部窗口历史与正在形成的
    /// 窗口, 再按 ``bars`` 重灌(窗口历史与在形成窗口由新数据重新聚合)。新数据比
    /// 当前保留长度长时加长(只增不减)。tick 历史与其他标的不动; 不触发策略回调、
    /// 不撮合、不动账户与持仓。
    ///
    /// 放在 ctx 上而非 Engine 上: 引擎 run() 期间独占可变借用, 回调里再入 Engine
    /// 的方法会 "Already borrowed"; 历史缓冲与窗口聚合器以 Arc<RwLock> 与引擎共享,
    /// 引擎只在写入时短暂持锁, 派发策略回调期间不持有。
    ///
    /// 与 ``Engine.preload_history`` 的差别: 不更新持仓的最大浮盈、浮亏统计(已按
    /// 旧历史统计过的部分不重算)。
    ///
    /// 之后到达的、时间戳不晚于新历史末尾的基础 bar 视为已在历史里: 引擎不再把它
    /// 写入历史、也不再喂窗口聚合器(策略回调照常), 直到该标的出现更晚的 bar。
    ///
    /// 做过日线预热的标的(见 ``Engine.preload_window_history``): 新数据之前的那段
    /// 日线、周线、月线窗口历史由预热日线账本重建, 回放序列里排在该批基础 bar 之前。
    ///
    /// :param bars: 新的历史 K 线, 须已按 (symbol, timestamp) 升序
    /// :param window_seed: 重新拉取的日线(可选): 给出的标的先用它换掉账本再重建,
    ///     复权口径与新数据一致; 不给则沿用账本里已有的日线
    /// :return: ``(回放序列, 被换掉的旧序列)``。回放序列里每根基础 bar 之后紧跟它
    ///     闭合出的窗口 bar(``freq`` 为窗口周期), 与实盘 on_bar 先于 on_window_bar
    ///     的顺序一致。旧序列每条一项 ``(标的, 周期或 None, 旧末尾时间戳, 旧序列里
    ///     晚于新序列末尾的行数)``, 按标的排序、基础序列在前。
    /// :raises RuntimeError: 上下文未绑定引擎的历史缓冲(如开跑前的只读视图)
    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (bars, window_seed=None))]
    pub(in crate::context) fn replace_bar_history(
        &self,
        bars: Vec<Bar>,
        window_seed: Option<Vec<Bar>>,
    ) -> PyResult<(Vec<Bar>, Vec<(String, Option<String>, i64, usize)>)> {
        let (Some(buffer_lock), Some(aggregator_lock)) =
            (&self.history_buffer, &self.window_aggregator)
        else {
            return Err(PyRuntimeError::new_err(
                "replace_bar_history: 上下文未绑定引擎的历史缓冲",
            ));
        };
        let mut depth_by_symbol: HashMap<&str, usize> = HashMap::new();
        let mut first_ts: HashMap<String, i64> = HashMap::new();
        let mut last_ts: HashMap<String, i64> = HashMap::new();
        for bar in &bars {
            *depth_by_symbol.entry(bar.symbol.as_str()).or_insert(0) += 1;
            last_ts
                .entry(bar.symbol.clone())
                .and_modify(|ts| *ts = (*ts).max(bar.timestamp))
                .or_insert(bar.timestamp);
            first_ts
                .entry(bar.symbol.clone())
                .and_modify(|ts| *ts = (*ts).min(bar.timestamp))
                .or_insert(bar.timestamp);
        }
        let mut fresh_seed: HashMap<String, Vec<Bar>> = HashMap::new();
        for bar in window_seed.unwrap_or_default() {
            fresh_seed.entry(bar.symbol.clone()).or_default().push(bar);
        }
        let depth = depth_by_symbol.values().copied().max().unwrap_or(0);
        // 加锁顺序与引擎写入路径一致: 先历史缓冲, 后窗口聚合器。
        let mut buffer = buffer_lock.write().expect("history_buffer 写锁被污染");
        let mut aggregator = aggregator_lock
            .write()
            .expect("window_aggregator 写锁被污染");
        buffer.ensure_capacity(depth);
        let mut symbols: Vec<String> = depth_by_symbol.keys().map(|s| s.to_string()).collect();
        symbols.sort();
        drop(depth_by_symbol);
        let mut taken = Vec::new();
        for symbol in &symbols {
            for (freq, timestamps) in buffer.take_bar_history(symbol) {
                taken.push((symbol.clone(), freq, timestamps));
            }
            aggregator.discard_forming(symbol);
        }
        // 做过日线预热的标的: 先由账本重建新数据之前的日线、周线、月线窗口。
        let mut events = Vec::new();
        for symbol in &symbols {
            let boundary = first_ts.get(symbol).copied().unwrap_or(i64::MAX);
            let through = last_ts.get(symbol).copied().unwrap_or(boundary);
            for window_bar in
                aggregator.reseed(symbol, boundary, through, fresh_seed.remove(symbol))
            {
                buffer.update_window(&window_bar);
                events.push(window_bar);
            }
        }
        events.extend(crate::history::feed_bars(
            &mut buffer,
            &mut aggregator,
            bars,
            |_, _, _, _| {},
        ));
        let mut tails: HashMap<(&str, Option<&str>), i64> = HashMap::new();
        for event in &events {
            tails.insert(
                (event.symbol.as_str(), event.freq.as_deref()),
                event.timestamp,
            );
        }
        for symbol in &symbols {
            if let Some(&tail) = tails.get(&(symbol.as_str(), None)) {
                buffer.mark_replaced(symbol, tail);
            }
        }
        let previous = taken
            .into_iter()
            .map(|(symbol, freq, timestamps)| {
                let last = timestamps.back().copied().unwrap_or(i64::MIN);
                let dropped = match tails.get(&(symbol.as_str(), freq.as_deref())) {
                    Some(&tail) => timestamps.iter().filter(|ts| **ts > tail).count(),
                    None => timestamps.len(),
                };
                (symbol, freq, last, dropped)
            })
            .collect();
        Ok((events, previous))
    }

    /// 某个标的基础周期 K 线历史的全部时间戳(纳秒, 升序).
    ///
    /// 与 ``history(symbol, field, count, None, "bar")`` 取到的行一一对应(同为当前
    /// 序列、不做可见性截断), 供实盘会话按时间戳把内存里的历史与重新拉取的历史对齐。
    ///
    /// :param symbol: 标的代码
    /// :return: 时间戳列表; 该标的没有基础周期 K 线历史(或上下文未绑定历史缓冲)时为 None
    pub(in crate::context) fn bar_history_timestamps(&self, symbol: &str) -> Option<Vec<i64>> {
        let buffer = self.history_buffer.as_ref()?.read().expect("history_buffer 读锁被污染");
        let history = buffer.get_history(symbol)?;
        Some(history.view().timestamps().collect())
    }

    /// 获取历史数据.
    ///
    /// :param symbol: 标的代码
    /// :param field: 字段名 (open, high, low, close, volume)
    /// :param count: 获取的数据长度
    /// :param end_before_ns: 可选,历史可见性截断时间戳 (纳秒)
    /// :param freq: 序列来源,`"tick"` / `"bar"` / 已订阅的窗口周期(如 `"5min"` / `"1h"` /
    ///     `"1d"`) / `None`(缺省时只在 bar/tick 之间解析,若双流序列并存则报错;窗口序列
    ///     永不被隐式选中;其他未识别取值也会报错,不会兜底成 bar)
    /// :return: numpy array; symbol 在历史缓冲中没有任何记录时为 None, 序列尚未
    ///     建立或当前无可见行时为空数组(左侧补齐由 Python 层处理)
    fn history<'py>(
        &self,
        py: Python<'py>,
        symbol: String,
        field: String,
        count: usize,
        end_before_ns: Option<i64>,
        freq: Option<&str>,
    ) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        if let Some(ref buffer_lock) = self.history_buffer {
            let buffer = buffer_lock.read().expect("history_buffer 读锁被污染");
            let slice = match resolve_history(&buffer, &symbol, count, end_before_ns, freq)? {
                HistoryResolution::MissingSymbol => return Ok(None),
                HistoryResolution::MissingSeries | HistoryResolution::Empty => {
                    return Ok(Some(PyArray1::from_iter(py, std::iter::empty::<f64>())));
                }
                HistoryResolution::Slice(slice) => slice,
            };
            // "price" 是 tick 的自然字段名, 语义 = tick 容器的 close(成交价)。
            // bar 没有 price 概念, 故仅在实际取的是 tick 容器时放行——
            // 否则按 extra 列查, 查不到报 Invalid field, 与此前的报错行为一致。
            let column = match field.as_str() {
                "price" if slice.use_tick => "close",
                other => other,
            };
            let Some(series) = slice.view.field(column) else {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Invalid field: '{}'. Available extra fields: {:?}",
                    field,
                    slice.view.extra_keys()
                )));
            };
            let py_array = PyArray1::from_iter(
                py,
                series
                    .skip(slice.start)
                    .take(slice.end.saturating_sub(slice.start)),
            );
            return Ok(Some(py_array));
        }
        Ok(None)
    }

    /// 批量获取多个字段的历史数据 (一次跨界返回).
    ///
    /// 语义与逐字段调用 `history` 完全一致(同一份 cutoff/上一交易日快照解析),
    /// 但只锁一次缓冲、只跨一次 FFI 边界,供 `get_history_df` / `get_rolling_data`
    /// 复用以减少调用开销。左侧不足的填充交由 Python 层处理(与 `history` 相同)。
    ///
    /// :param symbol: 标的代码
    /// :param fields: 字段名列表 (open/high/low/close/volume 或额外数值字段)
    /// :param count: 获取的数据长度
    /// :param end_before_ns: 可选,历史可见性截断时间戳 (纳秒)
    /// :param freq: 序列来源,`"tick"` / `"bar"` / 已订阅的窗口周期(如 `"5min"` / `"1h"` /
    ///     `"1d"`) / `None`(缺省时只在 bar/tick 之间解析,若双流序列并存则报错;窗口序列
    ///     永不被隐式选中;其他未识别取值也会报错,不会兜底成 bar)
    /// :return: {field: numpy array}; symbol 在历史缓冲中没有任何记录时为 None,
    ///     序列尚未建立或当前无可见行时各字段为空数组
    fn history_fields<'py>(
        &self,
        py: Python<'py>,
        symbol: String,
        fields: Vec<String>,
        count: usize,
        end_before_ns: Option<i64>,
        freq: Option<&str>,
    ) -> PyResult<Option<HashMap<String, Bound<'py, PyArray1<f64>>>>> {
        if let Some(ref buffer_lock) = self.history_buffer {
            let buffer = buffer_lock.read().expect("history_buffer 读锁被污染");
            let slice = match resolve_history(&buffer, &symbol, count, end_before_ns, freq)? {
                HistoryResolution::MissingSymbol => return Ok(None),
                HistoryResolution::MissingSeries | HistoryResolution::Empty => {
                    let mut out: HashMap<String, Bound<'py, PyArray1<f64>>> =
                        HashMap::with_capacity(fields.len());
                    for field in fields {
                        out.insert(field, PyArray1::from_iter(py, std::iter::empty::<f64>()));
                    }
                    return Ok(Some(out));
                }
                HistoryResolution::Slice(slice) => slice,
            };
            let mut out: HashMap<String, Bound<'py, PyArray1<f64>>> =
                HashMap::with_capacity(fields.len());
            for field in fields {
                // 与 history() 保持一致: "price" 仅在实际取的是 tick 容器时
                // 等价于 close; bar 路径按 extra 列查, 查不到报 Invalid field。
                let column = match field.as_str() {
                    "price" if slice.use_tick => "close",
                    other => other,
                };
                let Some(series) = slice.view.field(column) else {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "Invalid field: '{}'. Available extra fields: {:?}",
                        field,
                        slice.view.extra_keys()
                    )));
                };
                let py_array = PyArray1::from_iter(
                    py,
                    series
                        .skip(slice.start)
                        .take(slice.end.saturating_sub(slice.start)),
                );
                out.insert(field, py_array);
            }
            return Ok(Some(out));
        }
        Ok(None)
    }

    /// 获取与历史数值逐行对齐的原始时间戳 (纳秒, UTC 基准).
    ///
    /// 与 `history` / `history_fields` 共用 `freq` 来源解析、`end_before_ns` 可见性
    /// 截断(含 previous_view)与尾部 `count` 截断, 因此第 i 个时间戳严格对应同一
    /// 查询下数值数组的第 i 行。未做左侧补齐; 该 symbol 没有任何历史记录时返回
    /// None; 已有记录但请求序列尚未建立(如窗口未闭合)或当前无可见行时返回空数组.
    ///
    /// :param symbol: 标的代码
    /// :param count: 获取的数据长度
    /// :param end_before_ns: 可选, 历史可见性截断时间戳 (纳秒)
    /// :param freq: 序列来源, 同 `history`
    /// :return: int64 numpy array or None
    fn history_timestamps<'py>(
        &self,
        py: Python<'py>,
        symbol: String,
        count: usize,
        end_before_ns: Option<i64>,
        freq: Option<&str>,
    ) -> PyResult<Option<Bound<'py, PyArray1<i64>>>> {
        if let Some(ref buffer_lock) = self.history_buffer {
            let buffer = buffer_lock.read().expect("history_buffer 读锁被污染");
            match resolve_history(&buffer, &symbol, count, end_before_ns, freq)? {
                HistoryResolution::MissingSymbol => Ok(None),
                HistoryResolution::MissingSeries | HistoryResolution::Empty => {
                    Ok(Some(PyArray1::from_iter(py, std::iter::empty::<i64>())))
                }
                HistoryResolution::Slice(slice) => Ok(Some(PyArray1::from_iter(
                    py,
                    slice
                        .view
                        .timestamps()
                        .skip(slice.start)
                        .take(slice.end.saturating_sub(slice.start)),
                ))),
            }
        } else {
            Ok(None)
        }
    }

    #[getter]
    fn get_last_closed_trade(&self) -> Option<ClosedTrade> {
        self.closed_trades.last().cloned()
    }

    /// 某标的某周期正在形成、尚未闭合的窗口快照; 无则 None。不触发回调。
    ///
    /// 放在 ctx 上而非 Engine 上: 引擎 run() 期间独占可变借用, 回调里再入 Engine
    /// pymethod 会 "Already borrowed"; ctx 走共享的 Arc<RwLock> 读锁即可。
    ///
    /// :param symbol: 标的代码
    /// :param freq: 已订阅的窗口周期(如 "5min" / "1h" / "1d" / "1w")
    /// :return: 在形成窗口的 Bar 快照, 无则 None
    pub fn current_window(&self, symbol: &str, freq: &str) -> Option<Bar> {
        let lock = self.window_aggregator.as_ref()?;
        let aggregator = lock.read().ok()?;
        aggregator.current(symbol, freq)
    }
}
