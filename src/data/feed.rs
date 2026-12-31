use crate::event::Event;
use crate::log_context::{AkqLogContext, format_event_time_nanos, render_log_message};
use crate::model::{Bar, Tick};
use chrono::NaiveDate;
use chrono::Utc;
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;
use std::collections::{HashMap, HashSet};
use crossbeam_channel::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::client::{
    CsvDataClient, DataClient, FeedAction, RealtimeDataClient, SimulatedDataClient, WaitOutcome,
};
use super::columns::BarColumns;
use super::parquet_stream::{DEFAULT_CHUNK_ROWS, ParquetStreamClient};

fn clock_fallback_context(next_timer_ts: Option<i64>) -> AkqLogContext {
    let mut context = AkqLogContext::new().phase("data");
    if let Some(timer_ts) = next_timer_ts {
        context = context
            .event_time(timer_ts)
            .event_time_iso(format_event_time_nanos(timer_ts));
    }
    context
}

fn warn_clock_fallback(next_timer_ts: Option<i64>) {
    log::warn!(
        "{}",
        render_log_message(
            "Failed to get current timestamp, defaulting to 0",
            clock_fallback_context(next_timer_ts),
        )
    );
}

/// 数据源管理器.
///
/// 负责管理历史数据和实时数据流。
/// 支持 CSV 文件读取、数组批量加载和实时数据推送。
#[gen_stub_pyclass]
#[pyclass(from_py_object)]
#[derive(Clone)]
pub struct DataFeed {
    pub provider: Arc<Mutex<Box<dyn DataClient>>>,
    /// 实时模式的推送端。crossbeam 的 `Sender` 本身 `Send + Sync + Clone`,
    /// 故无需 `Arc<Mutex<_>>` 包裹(std mpsc 的 Sender 非 Sync 才需要那层锁)。
    pub live_sender: Option<Sender<Event>>,
}

#[pymethods]
impl DataFeed {
    /// 创建空的数据源.
    #[new]
    pub fn new() -> Self {
        DataFeed {
            provider: Arc::new(Mutex::new(Box::new(SimulatedDataClient::new()))),
            live_sender: None,
        }
    }

    /// 从 CSV 文件创建数据源.
    ///
    /// :param path: CSV 文件路径
    /// :param symbol: 标的代码
    /// :return: DataFeed 实例
    #[staticmethod]
    pub fn from_csv(path: &str, symbol: &str) -> PyResult<Self> {
        let provider = CsvDataClient::new(path, symbol)?;
        Ok(DataFeed {
            provider: Arc::new(Mutex::new(Box::new(provider))),
            live_sender: None,
        })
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
    #[pyo3(signature = (path, symbol=None, chunk_size=None))]
    pub fn from_parquet(
        path: &str,
        symbol: Option<String>,
        chunk_size: Option<usize>,
    ) -> PyResult<Self> {
        let provider = ParquetStreamClient::new(
            path,
            symbol.unwrap_or_else(|| "UNKNOWN".to_string()),
            chunk_size.unwrap_or(DEFAULT_CHUNK_ROWS),
        );
        Ok(DataFeed {
            provider: Arc::new(Mutex::new(Box::new(provider))),
            live_sender: None,
        })
    }

    /// 创建实时数据源 (Channel 模式).
    ///
    /// 适用于 CTP 等实时接口推送数据。
    ///
    /// :return: DataFeed 实例
    #[staticmethod]
    pub fn create_live() -> Self {
        let provider = RealtimeDataClient::new();
        let sender = provider.get_sender();
        DataFeed {
            provider: Arc::new(Mutex::new(Box::new(provider))),
            live_sender: Some(sender),
        }
    }

    /// 添加 Bar 数据.
    ///
    /// :param bar: K 线数据
    pub fn add_bar(&mut self, bar: Bar) -> PyResult<()> {
        if let Some(sender) = &self.live_sender {
            sender
                .send(Event::Bar(bar))
                .map_err(|e| PyValueError::new_err(e.to_string()))
        } else {
            let mut provider = self.provider.lock().expect("provider 锁被污染");
            provider.add(Event::Bar(bar))?;
            Ok(())
        }
    }

    /// 批量添加 Bar 数据.
    ///
    /// :param bars: K 线数据列表
    pub fn add_bars(&mut self, bars: Vec<Bar>) -> PyResult<()> {
        if let Some(sender) = &self.live_sender {
            for bar in bars {
                sender
                    .send(Event::Bar(bar))
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
            }
            Ok(())
        } else {
            let mut provider = self.provider.lock().expect("provider 锁被污染");
            for bar in bars {
                provider.add(Event::Bar(bar))?;
            }
            Ok(())
        }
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
    #[pyo3(signature = (timestamps, opens, highs, lows, closes, volumes, symbol=None, symbols=None, extra=None, interval_starts=None))]
    pub fn add_arrays(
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
    pub fn fill_interval_starts(&self, starts: PyReadonlyArray1<i64>) -> PyResult<usize> {
        let view = starts.as_array();
        let owned;
        let slice = match view.as_slice() {
            Some(slice) => slice,
            None => {
                owned = view.to_vec();
                owned.as_slice()
            }
        };
        self.provider
            .lock()
            .expect("provider 锁被污染")
            .fill_pending_interval_starts(slice)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// 尚未投递的 Bar / Tick 是否已按时间戳不降序排列.
    ///
    /// 流式文件与实时数据源无法枚举, 视为有序。
    pub fn is_sorted(&self) -> bool {
        self.provider.lock().expect("provider 锁被污染").is_time_ordered()
    }

    /// 对数据源进行排序 (按时间戳).
    pub fn sort(&self) {
        let mut provider = self.provider.lock().expect("provider 锁被污染");
        provider.sort();
    }

    /// 添加 Tick 数据.
    ///
    /// :param tick: Tick 数据
    pub fn add_tick(&mut self, tick: Tick) -> PyResult<()> {
        if let Some(sender) = &self.live_sender {
            sender
                .send(Event::Tick(tick))
                .map_err(|e| PyValueError::new_err(e.to_string()))
        } else {
            let mut provider = self.provider.lock().expect("provider 锁被污染");
            provider.add(Event::Tick(tick))?;
            Ok(())
        }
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
    pub fn add_trading_day_hint(
        &mut self,
        timestamp_ns: i64,
        trading_day: NaiveDate,
        source: String,
    ) -> PyResult<()> {
        let Some(sender) = &self.live_sender else {
            return Err(PyRuntimeError::new_err(
                "add_trading_day_hint 仅实盘数据源可用（DataFeed.create_live() 创建的 feed）；回测请用 trading_calendar= 指定交易日历",
            ));
        };
        sender
            .send(Event::TradingDayHint {
                timestamp: timestamp_ns,
                trading_day,
                source,
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// 推送一根未收盘的 K 线（仅实盘）.
    ///
    /// 只用于给声明了 ``intrabar=True`` 的基础周期指标试算临时值；不触发 ``on_bar``，
    /// 不撮合，不进历史。``bar.timestamp`` 须等于这一桶将来收盘 bar 的时间戳；
    /// 该标的此前的收盘 bar 须都已 ``add_bar``。同一桶可重复推送，后到的覆盖先到的。
    ///
    /// :param bar: 未收盘的 K 线
    /// :raises RuntimeError: 在回测数据源上调用
    pub fn add_forming_bar(&mut self, bar: Bar) -> PyResult<()> {
        let Some(sender) = &self.live_sender else {
            return Err(PyRuntimeError::new_err(
                "add_forming_bar 仅实盘数据源可用（DataFeed.create_live() 创建的 feed）；回测没有未收盘的 K 线",
            ));
        };
        sender
            .send(Event::FormingBar(bar))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

/// 实盘行情等待策略。
///
/// `DataFeed::next_action` 在实时模式等待下一笔行情(或定时器到点/内部指令唤醒)时,
/// 把阻塞等待委托给该策略, 从而让核心不再依赖 `Python` 令牌。核心默认用
/// [`BlockingWait`] 直接阻塞; Python 侧用 `PyWaitPolicy` 在等待期间释放 GIL。
pub trait WaitPolicy: Send + Sync {
    /// 阻塞至行情到达、`timeout` 到期或 `wakeup` 通道就绪。
    fn wait(
        &self,
        feed: &DataFeed,
        timeout: Duration,
        wakeup: Option<&crossbeam_channel::Receiver<Event>>,
    ) -> WaitOutcome;
}

/// 核心默认等待策略: 直接在当前线程阻塞等待行情。
///
/// 当前唯一的 `Engine` 构造入口是 Python 侧的 `Engine::new`, 它会覆盖为
/// `PyWaitPolicy`(等待期间释放 GIL); 无 Python 构造入口使用本默认, 故此处暂
/// 无调用点。
#[allow(dead_code)]
pub struct BlockingWait;

impl WaitPolicy for BlockingWait {
    fn wait(
        &self,
        feed: &DataFeed,
        timeout: Duration,
        wakeup: Option<&Receiver<Event>>,
    ) -> WaitOutcome {
        feed.wait_peek_with_wakeup(timeout, wakeup)
    }
}

// Helper method for Engine
impl DataFeed {
    pub fn peek_timestamp(&self) -> Option<i64> {
        let mut provider = self.provider.lock().expect("provider 锁被污染");
        provider.peek_timestamp()
    }

    pub fn next(&self) -> Option<Event> {
        let mut provider = self.provider.lock().expect("provider 锁被污染");
        provider.next()
    }

    /// 测试读取口: 取出当前排队的全部事件, 只返回其中的 bar。
    #[cfg(test)]
    pub fn drain_bars_for_test(&self) -> Vec<Bar> {
        let mut bars = Vec::new();
        while let Some(event) = self.next() {
            if let Event::Bar(bar) = event {
                bars.push(bar);
            }
        }
        bars
    }

    pub fn progress_len_hint(&self, whitelist: Option<&HashSet<String>>) -> Option<usize> {
        let provider = self.provider.lock().expect("provider 锁被污染");
        provider.progress_len_hint(whitelist)
    }

    pub(crate) fn wait_peek_with_wakeup(
        &self,
        timeout: Duration,
        wakeup: Option<&Receiver<Event>>,
    ) -> WaitOutcome {
        let mut provider = self.provider.lock().expect("provider 锁被污染");
        provider.wait_peek_with_wakeup(timeout, wakeup)
    }

    pub fn is_live(&self) -> bool {
        let provider = self.provider.lock().expect("provider 锁被污染");
        provider.is_live()
    }

    /// 获取下一个动作 (事件或定时器)
    ///
    /// `wakeup` 是引擎内部事件通道的接收端(仅实时模式有意义): 外部线程注入
    /// `Event::OrderRequest` 后, 行情等待会被立即打断并返回 [`FeedAction::Wait`],
    /// 使主循环重回 `ChannelProcessor` 处理该指令, 而不必等满 1 秒 timeout。
    pub fn next_action(
        &self,
        next_timer_ts: Option<i64>,
        wait: &dyn WaitPolicy,
        wakeup: Option<&Receiver<Event>>,
    ) -> FeedAction {
        if !self.is_live() {
            let peek_ts = self.peek_timestamp();

            // Backtest logic
            match (peek_ts, next_timer_ts) {
                (Some(et), Some(tt)) => {
                    if tt <= et {
                        FeedAction::Timer
                    } else {
                        FeedAction::Event(Box::new(self.next().expect("peek 已确认有事件但 next() 返回 None")))
                    }
                }
                (Some(_), None) => FeedAction::Event(Box::new(self.next().expect("peek 已确认有事件但 next() 返回 None"))),
                (None, Some(_)) => FeedAction::Timer,
                (None, None) => FeedAction::End,
            }
        } else {
            // Live logic
            // Calculate timeout
            let now = Utc::now().timestamp_nanos_opt().unwrap_or_else(|| {
                warn_clock_fallback(next_timer_ts);
                0
            });
            let timeout = if let Some(tt) = next_timer_ts {
                if tt > now {
                    let diff_ms = (tt - now) / 1_000_000;
                    Duration::from_millis(std::cmp::min(diff_ms as u64, 1000))
                } else {
                    Duration::ZERO
                }
            } else {
                Duration::from_secs(1)
            };

            let next_ts_opt = if timeout > Duration::ZERO {
                // 等待期间是否释放 GIL 由策略决定(Python 侧释放)。
                // wakeup 让注入的指令能立刻打断本次等待;
                // 它只被探测就绪、不被取走, 消费仍由 ChannelProcessor 完成。
                let outcome = wait.wait(self, timeout, wakeup);
                match outcome {
                    WaitOutcome::Event(ts) => Some(ts),
                    // 有待处理的内部事件 → 立即让主循环转一圈回到 ChannelProcessor。
                    WaitOutcome::Wakeup => return FeedAction::Wait,
                    WaitOutcome::Timeout => None,
                }
            } else {
                self.peek_timestamp()
            };

            match next_ts_opt {
                Some(et) => {
                    // Event available
                    if let Some(tt) = next_timer_ts {
                        if tt <= et {
                            // Timer is earlier than event (and we are here so timer might be due or close?)
                            // In Live, check if timer is actually DUE (<= now).
                            if tt <= now {
                                FeedAction::Timer
                            } else {
                                // Timer not due, but event is here.
                                FeedAction::Event(Box::new(self.next().expect("peek 已确认有事件但 next() 返回 None")))
                            }
                        } else {
                            // Event is earlier than timer
                            FeedAction::Event(Box::new(self.next().expect("peek 已确认有事件但 next() 返回 None")))
                        }
                    } else {
                        FeedAction::Event(Box::new(self.next().expect("peek 已确认有事件但 next() 返回 None")))
                    }
                }
                None => {
                    // Timeout (No event)
                    if let Some(tt) = next_timer_ts
                        && tt <= now
                    {
                        return FeedAction::Timer;
                    }
                    FeedAction::Wait
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::BarExtra;

    #[test]
    fn clock_fallback_context_uses_next_timer_timestamp_as_event_time() {
        let rendered = render_log_message(
            "clock-fallback",
            clock_fallback_context(Some(1_000_000_000)),
        );

        assert!(rendered.contains("\"phase\":\"data\""));
        assert!(rendered.contains("\"event_time_iso\":\"1970-01-01T00:00:01Z\""));
    }

    #[test]
    fn clock_fallback_context_omits_event_time_without_timer() {
        let rendered = render_log_message("clock-fallback", clock_fallback_context(None));

        assert!(rendered.contains("\"phase\":\"data\""));
        assert!(!rendered.contains("event_time_iso"));
    }

    fn forming_test_bar() -> Bar {
        Bar {
            timestamp: 1_704_160_800_000_000_000,
            symbol: "A".to_string(),
            open: rust_decimal::Decimal::ONE,
            high: rust_decimal::Decimal::ONE,
            low: rust_decimal::Decimal::ONE,
            close: rust_decimal::Decimal::ONE,
            volume: rust_decimal::Decimal::ONE,
            extra: BarExtra::default(),
            freq: None,
            interval_start: None,
        }
    }

    #[test]
    fn add_forming_bar_enqueues_forming_event_on_live_feed() {
        let mut feed = DataFeed::create_live();
        feed.add_forming_bar(forming_test_bar()).unwrap();

        assert!(matches!(feed.next(), Some(Event::FormingBar(bar)) if bar.symbol == "A"));
        assert!(feed.next().is_none());
    }

    #[test]
    fn add_forming_bar_is_rejected_on_backtest_feed() {
        Python::initialize();
        let mut feed = DataFeed::new();

        assert!(feed.add_forming_bar(forming_test_bar()).is_err());
        assert!(feed.next().is_none());
    }

    #[test]
    fn live_next_action_returns_event_via_blocking_wait() {
        let feed = DataFeed::create_live();
        feed.live_sender
            .as_ref()
            .expect("create_live 应带 live_sender")
            .send(Event::Bar(forming_test_bar()))
            .expect("行情通道应可用");

        let action = feed.next_action(None, &BlockingWait, None);

        match action {
            FeedAction::Event(event) => {
                assert!(matches!(&*event, Event::Bar(bar) if bar.symbol == "A"));
            }
            _ => panic!("有行情入队时应返回 Event"),
        }
    }

    #[test]
    fn live_next_action_returns_wait_when_wakeup_ready() {
        let feed = DataFeed::create_live();
        let (tx, rx) = crossbeam_channel::unbounded();
        tx.send(Event::Bar(forming_test_bar()))
            .expect("唤醒通道应可用");

        let action = feed.next_action(None, &BlockingWait, Some(&rx));

        assert!(matches!(action, FeedAction::Wait));
        // 唤醒事件只被探测就绪、不被取走, 留给 ChannelProcessor 消费。
        assert!(rx.try_recv().is_ok());
    }

    #[test]
    fn live_next_action_times_out_to_wait_without_market_data() {
        let feed = DataFeed::create_live();
        let now = Utc::now()
            .timestamp_nanos_opt()
            .expect("系统时钟应可转为纳秒");

        // 定时器 20ms 后到点 → 本次等待 timeout=20ms, 无行情时超时返回 Wait。
        let action = feed.next_action(Some(now + 20_000_000), &BlockingWait, None);

        assert!(matches!(action, FeedAction::Wait));
    }
}
