use crate::data::columns::BarColumns;
use crate::error::AkQuantError;
use crate::event::Event;
use crate::log_context::{AkqLogContext, format_event_time_nanos, render_log_message};
use crate::model::{Bar, BarExtra};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rust_decimal::prelude::*;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use crossbeam_channel::{Receiver, Select, Sender, unbounded};
use std::time::Duration;

#[inline]
fn normalize_timestamp(ts: i64) -> i64 {
    let abs_ts = ts.abs();
    if abs_ts < 100_000_000_000 {
        // Seconds (< 10^11, up to year ~5138)
        ts * 1_000_000_000
    } else if abs_ts < 100_000_000_000_000 {
        // Milliseconds (< 10^14, up to year ~5138)
        ts * 1_000_000
    } else if abs_ts < 100_000_000_000_000_000 {
        // Microseconds (< 10^17, up to year ~5138)
        ts * 1_000
    } else {
        // Nanoseconds
        ts
    }
}

/// 提取事件时间戳 (无时间戳的事件回退为 0).
#[inline]
fn event_timestamp(event: &Event) -> i64 {
    match event {
        Event::Bar(b) => b.timestamp,
        Event::Tick(t) => t.timestamp,
        Event::ExecutionReport(_, Some(trade)) => trade.timestamp,
        Event::TradingDayHint { timestamp, .. } => *timestamp,
        _ => 0,
    }
}

/// 提取事件标的 (用于排序时的二级键, issue #211).
#[inline]
fn event_symbol(event: &Event) -> &str {
    match event {
        Event::Bar(b) => &b.symbol,
        Event::Tick(t) => &t.symbol,
        _ => "",
    }
}

/// Data Client Trait for streaming or in-memory data
pub trait DataClient: Send {
    fn peek_timestamp(&mut self) -> Option<i64>;
    fn next(&mut self) -> Option<Event>;
    fn add(&mut self, event: Event) -> Result<(), AkQuantError>;
    fn sort(&mut self);
    fn len_hint(&self) -> Option<usize>;
    /// 进度条 total 的估算步数(通常是不重复时间戳数)。
    ///
    /// `whitelist` 非 `None` 时应只统计"至少有一个白名单内标的事件"的时间戳
    /// ——否则白名单外标的独占的时间戳会被引擎层过滤丢弃(见
    /// `pipeline/stages/data.rs` 的 `whitelist_filtered_event_count`), 但仍被
    /// 计入 total, 导致进度条永远跑不满(issue: symbols 过滤下进度条 total 未
    /// 扣除被过滤标的)。默认实现忽略 `whitelist`, 退化为 `len_hint()`——只有
    /// [`SimulatedDataClient`] 这个承载 symbols 过滤主场景的实现给出精确值,
    /// 其余数据源(CSV/Realtime/Parquet 流式)本就很少与 `symbols` 白名单同时
    /// 使用, 维持现状不做过度工程。
    fn progress_len_hint(&self, whitelist: Option<&HashSet<String>>) -> Option<usize> {
        let _ = whitelist;
        self.len_hint()
    }

    /// 批量添加列式 Bar 数据. 默认逐行重构为 Bar 后调用 [`DataClient::add`];
    /// 支持列式存储的实现可覆盖以直接保存 (见 [`SimulatedDataClient`]).
    fn add_bar_columns(&mut self, columns: BarColumns) -> Result<(), AkQuantError> {
        for i in 0..columns.len() {
            self.add(Event::Bar(columns.reconstruct_bar(i)))?;
        }
        Ok(())
    }

    /// 尚未投递的 Bar / Tick 是否已按时间戳不降序排列。无法枚举内容的数据源
    /// (流式文件、实时通道)视为有序。
    fn is_time_ordered(&self) -> bool {
        true
    }

    /// 尚未投递的 bar 的索引(时间戳、标的、区间起点)。无法枚举内容的数据源
    /// (流式文件、实时通道)返回 `None`。
    fn pending_bar_index(&self) -> Option<PendingBarIndex> {
        None
    }

    /// 按 [`DataClient::pending_bar_index`] 的行序给区间未知的 bar 补区间起点,
    /// 返回补上的行数。`starts` 里 `i64::MIN` 表示该行不补; 已有区间的行不覆盖。
    /// 行数对不上、起点不早于时间戳时报错。不支持的数据源什么都不做。
    fn fill_pending_interval_starts(&mut self, starts: &[i64]) -> Result<usize, AkQuantError> {
        let _ = starts;
        Ok(0)
    }

    /// 是否为实时数据源
    fn is_live(&self) -> bool {
        false
    }

    /// 阻塞等待下一个事件的时间戳 (用于实时模式)
    fn wait_peek(&mut self, _timeout: Duration) -> Option<i64> {
        self.peek_timestamp()
    }

    /// 阻塞等待行情事件, 但可被 `wakeup` 通道打断 (用于实时模式)
    ///
    /// `wakeup` 通常是引擎内部事件通道的接收端: 外部线程注入
    /// `Event::OrderRequest` 后, 本方法立即返回 [`WaitOutcome::Wakeup`],
    /// 使主循环不必等满 timeout 就能回到 `ChannelProcessor` 处理该指令。
    ///
    /// **不消费** `wakeup` 上的事件——只探测就绪, 消费仍由 `ChannelProcessor` 负责。
    ///
    /// 默认实现忽略 `wakeup`, 退化为 [`DataClient::wait_peek`]; 只有实时数据源
    /// 需要覆盖它。
    fn wait_peek_with_wakeup(
        &mut self,
        timeout: Duration,
        _wakeup: Option<&Receiver<Event>>,
    ) -> WaitOutcome {
        match self.wait_peek(timeout) {
            Some(ts) => WaitOutcome::Event(ts),
            None => WaitOutcome::Timeout,
        }
    }
}

/// 尚未投递的 bar 的索引: 逐行的时间戳、标的编号(指向 `names`)与区间起点
/// (`i64::MIN` 表示未知)。行序为列式 bar 在前、事件队列里的 bar 在后。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PendingBarIndex {
    pub ts: Vec<i64>,
    pub codes: Vec<u32>,
    pub names: Vec<String>,
    pub starts: Vec<i64>,
}

impl PendingBarIndex {
    fn push(
        &mut self,
        lookup: &mut HashMap<String, u32>,
        ts: i64,
        symbol: &str,
        start: Option<i64>,
    ) {
        let code = match lookup.get(symbol) {
            Some(&code) => code,
            None => {
                let code = self.names.len() as u32;
                self.names.push(symbol.to_string());
                lookup.insert(symbol.to_string(), code);
                code
            }
        };
        self.ts.push(ts);
        self.codes.push(code);
        self.starts.push(start.unwrap_or(i64::MIN));
    }
}

/// [`DataClient::wait_peek_with_wakeup`] 的返回:等到了什么。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitOutcome {
    /// 行情通道有事件, 携带其时间戳
    Event(i64),
    /// 唤醒通道就绪(有待处理的引擎内部事件, 如外部注入的订单请求)
    Wakeup,
    /// 超时, 两个通道都没动静
    Timeout,
}

/// Simulated Data Client (In-Memory).
///
/// Bar 数据以列式 [`BarColumns`] 存储 (来自 `add_arrays`), 其余事件 (Tick /
/// `List[Bar]` 等) 存于 `events`; 迭代时按时间戳流式归并两者。
pub struct SimulatedDataClient {
    pub bars: BarColumns,
    pub bar_cursor: usize,
    pub events: VecDeque<Event>,
}

impl SimulatedDataClient {
    pub fn new() -> Self {
        Self {
            bars: BarColumns::default(),
            bar_cursor: 0,
            events: VecDeque::new(),
        }
    }

    /// 当前列式游标处的 Bar 时间戳 (已消费完则为 None).
    #[inline]
    fn peek_bar_timestamp(&self) -> Option<i64> {
        if self.bar_cursor < self.bars.len() {
            Some(self.bars.timestamp_at(self.bar_cursor))
        } else {
            None
        }
    }
}

impl DataClient for SimulatedDataClient {
    fn peek_timestamp(&mut self) -> Option<i64> {
        match (self.peek_bar_timestamp(), self.events.front().map(event_timestamp)) {
            (Some(b), Some(e)) => Some(b.min(e)),
            (Some(b), None) => Some(b),
            (None, Some(e)) => Some(e),
            (None, None) => None,
        }
    }

    fn next(&mut self) -> Option<Event> {
        let bar_ts = self.peek_bar_timestamp();
        let evt_ts = self.events.front().map(event_timestamp);
        // 列式 Bar 与事件按时间戳归并; 相等时列式 Bar 优先 (确定性 tie-break).
        let take_bar = match (bar_ts, evt_ts) {
            (Some(b), Some(e)) => b <= e,
            (Some(_), None) => true,
            _ => false,
        };
        if take_bar {
            let bar = self.bars.reconstruct_bar(self.bar_cursor);
            self.bar_cursor += 1;
            Some(Event::Bar(bar))
        } else {
            self.events.pop_front()
        }
    }

    fn add(&mut self, event: Event) -> Result<(), AkQuantError> {
        self.events.push_back(event);
        Ok(())
    }

    fn add_bar_columns(&mut self, columns: BarColumns) -> Result<(), AkQuantError> {
        self.bars.append(columns);
        Ok(())
    }

    fn is_time_ordered(&self) -> bool {
        // 列式 bar 与事件队列各自有序即可: 投递时两者按时间戳归并。
        // 事件队列只看 Bar / Tick, 其余事件没有可比的时间戳。
        let columns_ordered = self.bars.ts[self.bar_cursor..]
            .windows(2)
            .all(|pair| pair[0] <= pair[1]);
        let mut market = self.events.iter().filter_map(|event| match event {
            Event::Bar(bar) => Some(bar.timestamp),
            Event::Tick(tick) => Some(tick.timestamp),
            _ => None,
        });
        let mut last = i64::MIN;
        columns_ordered
            && market.all(|ts| {
                let ordered = ts >= last;
                last = ts;
                ordered
            })
    }

    fn pending_bar_index(&self) -> Option<PendingBarIndex> {
        let mut index = PendingBarIndex::default();
        let mut lookup: HashMap<String, u32> = HashMap::new();
        let known = self.bars.interval_start.as_ref();
        for i in self.bar_cursor..self.bars.len() {
            let start = known.and_then(|col| (col[i] != i64::MIN).then_some(col[i]));
            index.push(&mut lookup, self.bars.ts[i], &self.bars.symbols[i], start);
        }
        for event in &self.events {
            if let Event::Bar(bar) = event {
                index.push(&mut lookup, bar.timestamp, &bar.symbol, bar.interval_start);
            }
        }
        Some(index)
    }

    fn fill_pending_interval_starts(&mut self, starts: &[i64]) -> Result<usize, AkQuantError> {
        let cursor = self.bar_cursor;
        let total = self.bars.len();
        let column_rows = total - cursor;
        let event_rows = self
            .events
            .iter()
            .filter(|e| matches!(e, Event::Bar(_)))
            .count();
        if starts.len() != column_rows + event_rows {
            return Err(AkQuantError::DataError(format!(
                "区间起点行数 {} 与尚未投递的 bar 数 {} 不一致",
                starts.len(),
                column_rows + event_rows
            )));
        }
        let (column_starts, event_starts) = starts.split_at(column_rows);
        let event_ts = self.events.iter().filter_map(|e| match e {
            Event::Bar(bar) => Some(bar.timestamp),
            _ => None,
        });
        let all_ts = self.bars.ts[cursor..].iter().copied().chain(event_ts);
        if let Some((ts, start)) = all_ts
            .zip(starts.iter().copied())
            .find(|&(ts, start)| start != i64::MIN && start >= ts)
        {
            return Err(AkQuantError::DataError(format!(
                "区间起点 {start} 不早于 bar 时间戳 {ts}"
            )));
        }
        let mut filled = 0;
        if column_starts.iter().any(|&s| s != i64::MIN) {
            let column = self
                .bars
                .interval_start
                .get_or_insert_with(|| vec![i64::MIN; total]);
            for (slot, &start) in column[cursor..].iter_mut().zip(column_starts) {
                if start != i64::MIN && *slot == i64::MIN {
                    *slot = start;
                    filled += 1;
                }
            }
        }
        let bars = self.events.iter_mut().filter_map(|e| match e {
            Event::Bar(bar) => Some(bar),
            _ => None,
        });
        for (bar, &start) in bars.zip(event_starts) {
            if start != i64::MIN && bar.interval_start.is_none() {
                bar.interval_start = Some(start);
                filled += 1;
            }
        }
        Ok(filled)
    }

    fn sort(&mut self) {
        self.bars.sort_by_timestamp();
        // 时间戳相等时按 symbol 排序，确保确定性（issue #211）
        self.events.make_contiguous().sort_by(|a, b| {
            event_timestamp(a)
                .cmp(&event_timestamp(b))
                .then_with(|| event_symbol(a).cmp(event_symbol(b)))
        });
    }

    fn len_hint(&self) -> Option<usize> {
        Some((self.bars.len() - self.bar_cursor) + self.events.len())
    }

    fn progress_len_hint(&self, whitelist: Option<&HashSet<String>>) -> Option<usize> {
        let mut timestamps = HashSet::new();
        for i in self.bar_cursor..self.bars.len() {
            if let Some(wl) = whitelist
                && !wl.contains(&self.bars.symbols[i])
            {
                continue;
            }
            let ts = self.bars.timestamp_at(i);
            if ts > 0 {
                timestamps.insert(ts);
            }
        }
        for event in &self.events {
            if let Some(wl) = whitelist {
                let event_symbol = match event {
                    Event::Bar(b) => Some(b.symbol.as_str()),
                    Event::Tick(t) => Some(t.symbol.as_str()),
                    _ => None,
                };
                if let Some(symbol) = event_symbol
                    && !wl.contains(symbol)
                {
                    continue;
                }
            }
            let ts = event_timestamp(event);
            if ts > 0 {
                timestamps.insert(ts);
            }
        }
        Some(timestamps.len())
    }
}

/// CSV Data Client (Streaming)
pub struct CsvDataClient {
    reader: csv::Reader<File>,
    current: Option<Event>,
    symbol: String,
}

impl CsvDataClient {
    pub fn new(path: &str, symbol: &str) -> PyResult<Self> {
        let file = File::open(path).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let reader = csv::ReaderBuilder::new()
            .has_headers(true)
            .from_reader(file);

        Ok(Self {
            reader,
            current: None,
            symbol: symbol.to_string(),
        })
    }

    fn read_next(&mut self) -> Option<Event> {
        fn warn_invalid_numeric(field_name: &str, value: f64, symbol: &str, timestamp_ns: i64) {
            log::warn!(
                "{}",
                render_log_message(
                    format!("Invalid {field_name} {value}, defaulting to 0.0"),
                    AkqLogContext::new()
                        .phase("data")
                        .symbol(symbol)
                        .event_time(timestamp_ns)
                        .event_time_iso(format_event_time_nanos(timestamp_ns)),
                )
            );
        }

        // Assume CSV columns: timestamp, open, high, low, close, volume
        // Or using serde with a struct.
        // Let's use string records and parse manually for flexibility or define a struct.
        // Defining a struct is better.

        // Internal struct for CSV row
        #[derive(serde::Deserialize)]
        struct CsvRow {
            timestamp: i64,
            open: f64,
            high: f64,
            low: f64,
            close: f64,
            volume: f64,
        }

        let mut record = csv::StringRecord::new();
        if self.reader.read_record(&mut record).ok()? {
            // Deserialize
            let row: CsvRow = record.deserialize(self.reader.headers().ok()).ok()?;

            let normalized_timestamp = normalize_timestamp(row.timestamp);
            let bar = Bar {
                timestamp: normalized_timestamp,
                open: Decimal::from_f64(row.open).unwrap_or_else(|| {
                    warn_invalid_numeric(
                        "open price",
                        row.open,
                        self.symbol.as_str(),
                        normalized_timestamp,
                    );
                    Decimal::ZERO
                }),
                high: Decimal::from_f64(row.high).unwrap_or_else(|| {
                    warn_invalid_numeric(
                        "high price",
                        row.high,
                        self.symbol.as_str(),
                        normalized_timestamp,
                    );
                    Decimal::ZERO
                }),
                low: Decimal::from_f64(row.low).unwrap_or_else(|| {
                    warn_invalid_numeric(
                        "low price",
                        row.low,
                        self.symbol.as_str(),
                        normalized_timestamp,
                    );
                    Decimal::ZERO
                }),
                close: Decimal::from_f64(row.close).unwrap_or_else(|| {
                    warn_invalid_numeric(
                        "close price",
                        row.close,
                        self.symbol.as_str(),
                        normalized_timestamp,
                    );
                    Decimal::ZERO
                }),
                volume: Decimal::from_f64(row.volume).unwrap_or_else(|| {
                    warn_invalid_numeric(
                        "volume",
                        row.volume,
                        self.symbol.as_str(),
                        normalized_timestamp,
                    );
                    Decimal::ZERO
                }),
                symbol: self.symbol.clone(),
                extra: BarExtra::default(),
                freq: None,
                interval_start: None,
            };
            Some(Event::Bar(bar))
        } else {
            None
        }
    }
}

impl DataClient for CsvDataClient {
    fn peek_timestamp(&mut self) -> Option<i64> {
        if self.current.is_none() {
            self.current = self.read_next();
        }

        self.current.as_ref().map(event_timestamp)
    }

    fn next(&mut self) -> Option<Event> {
        if self.current.is_none() {
            self.current = self.read_next();
        }
        self.current.take()
    }

    fn add(&mut self, _event: Event) -> Result<(), AkQuantError> {
        Err(AkQuantError::DataError(
            "Cannot add data to a streaming CSV provider".to_string(),
        ))
    }

    fn sort(&mut self) {
        // Assume CSV is sorted or ignore
    }

    fn len_hint(&self) -> Option<usize> {
        None
    }
}

/// Realtime Data Client (Channel)
/// 适用于 CTP 等实时数据推送场景
///
/// 用 crossbeam 而非 `std::sync::mpsc`: ① 其 `Sender` 是 `Sync`, 故 `DataFeed`
/// 不必再用 `Arc<Mutex<Sender>>` 包一层锁; ② 可用 `Select` 与引擎内部事件通道
/// (`EventManager`, 同为 crossbeam)一起多路等待, 让外部注入的指令能立刻打断
/// 行情等待(见 [`DataClient::wait_peek_with_wakeup`])。
pub struct RealtimeDataClient {
    rx: Receiver<Event>,
    sender: Sender<Event>, // Keep sender to clone for external use
    current: Option<Event>,
}

impl RealtimeDataClient {
    pub fn new() -> Self {
        let (tx, rx) = unbounded();
        Self {
            rx,
            sender: tx,
            current: None,
        }
    }

    pub fn get_sender(&self) -> Sender<Event> {
        self.sender.clone()
    }
}

impl DataClient for RealtimeDataClient {
    fn peek_timestamp(&mut self) -> Option<i64> {
        // Try to read from channel non-blocking
        if self.current.is_none() {
            match self.rx.try_recv() {
                Ok(event) => self.current = Some(event),
                Err(_) => return None, // Empty or Disconnected
            }
        }

        self.current.as_ref().map(event_timestamp)
    }

    fn next(&mut self) -> Option<Event> {
        if self.current.is_some() {
            return self.current.take();
        }
        self.rx.try_recv().ok()
    }

    fn add(&mut self, event: Event) -> Result<(), AkQuantError> {
        self.sender
            .send(event)
            .map_err(|e| AkQuantError::DataError(e.to_string()))
    }

    fn sort(&mut self) {
        // Live data cannot be sorted
    }

    fn len_hint(&self) -> Option<usize> {
        None
    }

    fn is_live(&self) -> bool {
        true
    }

    fn wait_peek(&mut self, timeout: Duration) -> Option<i64> {
        if self.current.is_some() {
            return self.peek_timestamp();
        }
        match self.rx.recv_timeout(timeout) {
            Ok(event) => {
                self.current = Some(event);
                self.peek_timestamp()
            }
            Err(_) => None,
        }
    }

    fn wait_peek_with_wakeup(
        &mut self,
        timeout: Duration,
        wakeup: Option<&Receiver<Event>>,
    ) -> WaitOutcome {
        if self.current.is_some() {
            return match self.peek_timestamp() {
                Some(ts) => WaitOutcome::Event(ts),
                None => WaitOutcome::Timeout,
            };
        }
        let Some(wakeup) = wakeup else {
            return match self.wait_peek(timeout) {
                Some(ts) => WaitOutcome::Event(ts),
                None => WaitOutcome::Timeout,
            };
        };
        // 先探一次唤醒通道: 指令可能在上一轮循环末尾就已入队, 此时不该再去等行情。
        if !wakeup.is_empty() {
            return WaitOutcome::Wakeup;
        }

        let mut sel = Select::new();
        let market_idx = sel.recv(&self.rx);
        let wakeup_idx = sel.recv(wakeup);
        // `ready_timeout` 只探测就绪、不取走事件 —— 唤醒通道的事件必须留给
        // ChannelProcessor 消费。行情侧则由下面的 try_recv 立即取走。
        match sel.ready_timeout(timeout) {
            Ok(idx) if idx == market_idx => match self.rx.try_recv() {
                Ok(event) => {
                    self.current = Some(event);
                    match self.peek_timestamp() {
                        Some(ts) => WaitOutcome::Event(ts),
                        None => WaitOutcome::Timeout,
                    }
                }
                Err(_) => WaitOutcome::Timeout,
            },
            Ok(idx) if idx == wakeup_idx => WaitOutcome::Wakeup,
            Ok(_) => WaitOutcome::Timeout,
            Err(_) => WaitOutcome::Timeout,
        }
    }
}

pub enum FeedAction {
    Event(Box<Event>),
    Timer(i64),
    Wait,
    End,
}

#[cfg(test)]
mod pending_bar_index_tests {
    use super::*;

    fn bar(ts: i64, symbol: &str, start: Option<i64>) -> Bar {
        Bar {
            timestamp: ts,
            symbol: symbol.to_string(),
            open: Decimal::ONE,
            high: Decimal::ONE,
            low: Decimal::ONE,
            close: Decimal::ONE,
            volume: Decimal::ONE,
            extra: BarExtra::default(),
            freq: None,
            interval_start: start,
        }
    }

    fn columns(rows: &[(i64, &str)], starts: Option<Vec<i64>>) -> BarColumns {
        BarColumns {
            ts: rows.iter().map(|r| r.0).collect(),
            open: vec![1.0; rows.len()],
            high: vec![1.0; rows.len()],
            low: vec![1.0; rows.len()],
            close: vec![1.0; rows.len()],
            volume: vec![1.0; rows.len()],
            symbols: rows.iter().map(|r| r.1.to_string()).collect(),
            extra: HashMap::new(),
            extra_keys: Default::default(),
            interval_start: starts,
        }
    }

    #[test]
    fn is_time_ordered_checks_columns_and_event_queue() {
        assert!(SimulatedDataClient::new().is_time_ordered());
        assert!(client().is_time_ordered());

        // 逐标的装入的列式 bar: 标的在前、时间在后
        let mut by_symbol = SimulatedDataClient::new();
        by_symbol
            .add_bar_columns(columns(&[(100, "A"), (300, "A")], None))
            .unwrap();
        by_symbol
            .add_bar_columns(columns(&[(100, "B"), (300, "B")], None))
            .unwrap();
        assert!(!by_symbol.is_time_ordered());
        by_symbol.sort();
        assert!(by_symbol.is_time_ordered());

        // 事件队列里的 bar 乱序
        let mut queued = SimulatedDataClient::new();
        queued.add(Event::Bar(bar(300, "A", None))).unwrap();
        queued.add(Event::Bar(bar(100, "B", None))).unwrap();
        assert!(!queued.is_time_ordered());
        queued.sort();
        assert!(queued.is_time_ordered());

        // 时间戳相同不算乱序
        let mut ties = SimulatedDataClient::new();
        ties.add_bar_columns(columns(&[(100, "B"), (100, "A")], None))
            .unwrap();
        assert!(ties.is_time_ordered());
    }

    fn client() -> SimulatedDataClient {
        let mut client = SimulatedDataClient::new();
        client
            .add_bar_columns(columns(&[(100, "A"), (200, "B"), (300, "A")], None))
            .unwrap();
        client.add(Event::Bar(bar(400, "B", None))).unwrap();
        client.add(Event::Bar(bar(500, "C", Some(450)))).unwrap();
        client
    }

    #[test]
    fn index_lists_column_bars_then_event_bars() {
        let index = client().pending_bar_index().unwrap();
        assert_eq!(index.ts, vec![100, 200, 300, 400, 500]);
        assert_eq!(index.names, vec!["A", "B", "C"]);
        assert_eq!(index.codes, vec![0, 1, 0, 1, 2]);
        assert_eq!(
            index.starts,
            vec![i64::MIN, i64::MIN, i64::MIN, i64::MIN, 450]
        );
    }

    #[test]
    fn fill_sets_unknown_rows_only_and_reaches_delivered_bars() {
        let mut client = client();
        let filled = client
            .fill_pending_interval_starts(&[50, i64::MIN, 250, 350, 499])
            .unwrap();
        // 第 2 行不补; 最后一行已有区间, 不覆盖
        assert_eq!(filled, 3);
        let mut seen = Vec::new();
        while let Some(Event::Bar(b)) = client.next() {
            seen.push((b.timestamp, b.interval_start));
        }
        assert_eq!(
            seen,
            vec![
                (100, Some(50)),
                (200, None),
                (300, Some(250)),
                (400, Some(350)),
                (500, Some(450)),
            ]
        );
    }

    #[test]
    fn fill_skips_already_delivered_column_bars() {
        let mut client = client();
        client.next();
        let index = client.pending_bar_index().unwrap();
        assert_eq!(index.ts, vec![200, 300, 400, 500]);
        let filled = client
            .fill_pending_interval_starts(&[150, i64::MIN, i64::MIN, i64::MIN])
            .unwrap();
        assert_eq!(filled, 1);
        assert!(matches!(client.next(), Some(Event::Bar(b)) if b.interval_start == Some(150)));
    }

    #[test]
    fn fill_rejects_wrong_length_and_non_positive_interval() {
        let mut client = client();
        assert!(client.fill_pending_interval_starts(&[1, 2]).is_err());
        let late = [100, i64::MIN, i64::MIN, i64::MIN, i64::MIN];
        assert!(client.fill_pending_interval_starts(&late).is_err());
        // 报错时不留下半截改动
        assert!(client.bars.interval_start.is_none());
    }

    #[test]
    fn sources_that_cannot_enumerate_return_none() {
        let mut live = RealtimeDataClient::new();
        assert!(live.pending_bar_index().is_none());
        assert_eq!(live.fill_pending_interval_starts(&[1]).unwrap(), 0);
    }
}
