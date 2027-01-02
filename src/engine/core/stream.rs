use super::*;

/// 一条带信封(运行 id、序号、时间戳)的流事件, 交给 [`StreamSink::emit`]。
///
/// 引擎在 flush 时为每条缓冲事件定稿信封: `seq` 从 1 起按发送顺序递增, `ts` 取
/// flush 时引擎时钟的时刻(尚无时刻时为 0), `run_id` 为本次运行的 id。
pub struct StreamEvent {
    pub run_id: String,
    pub seq: u64,
    pub ts: i64,
    pub event_type: String,
    pub symbol: Option<String>,
    pub level: String,
    pub payload: Vec<(String, String)>,
}

/// 流事件的接收端。引擎只依赖本 trait, 不接触 Python; Python 回调由
/// `PyStreamSink` 适配。
///
/// `emit` 在引擎线程上同步调用, 此时引擎已被独占借用, 实现不得重入引擎。
pub trait StreamSink: Send + Sync {
    fn emit(&self, event: &StreamEvent) -> Result<(), String>;
}

impl Engine {
    /// 清空一次运行的流状态(无流回调时 `start_stream_run` / `finish_stream_run` 的复位)。
    pub(crate) fn reset_stream_run_state(&mut self) {
        self.stream_run_id = None;
        self.stream_seq = 0;
        self.stream_buffer.clear();
        self.stream_callback_error_count = 0;
        self.stream_callback_last_error = None;
        self.stream_fatal_error = None;
        self.stream_dropped_event_count = 0;
        self.stream_dropped_event_count_by_type.clear();
    }

    /// 安装/清除 Python 流回调(经 [`PyStreamSink`] 适配), 并复位一次运行的流状态。
    #[cfg(feature = "python")]
    pub(crate) fn set_stream_callback_internal(&mut self, callback: Option<Py<PyAny>>) {
        self.stream_sink = callback.map(|callback| {
            Arc::new(crate::engine::python::stream::PyStreamSink { callback })
                as Arc<dyn StreamSink>
        });
        self.reset_stream_run_state();
    }

    pub(crate) fn set_stream_options_internal(
        &mut self,
        progress_interval: usize,
        equity_interval: usize,
        batch_size: usize,
        max_buffer: usize,
        error_mode: &str,
        stream_mode: &str,
    ) {
        self.stream_progress_interval = progress_interval.max(1);
        self.stream_equity_interval = equity_interval.max(1);
        self.stream_batch_size = batch_size.max(1);
        self.stream_max_buffer = max_buffer.max(1);
        self.stream_fail_fast_on_callback_error = error_mode == "fail_fast";
        if stream_mode == "audit" {
            self.stream_mode = "audit".to_string();
            self.stream_sampling_enabled = false;
            self.stream_drop_non_critical = false;
        } else {
            self.stream_mode = "observability".to_string();
            self.stream_sampling_enabled = true;
            self.stream_drop_non_critical = true;
        }
    }

    pub(crate) fn start_stream_run(&mut self, total_events: Option<usize>) {
        if self.stream_sink.is_none() {
            self.reset_stream_run_state();
            return;
        }
        self.stream_seq = 0;
        self.stream_run_id = Some(Uuid::new_v4().to_string());
        self.stream_callback_error_count = 0;
        self.stream_callback_last_error = None;
        self.stream_fatal_error = None;
        self.stream_dropped_event_count = 0;
        self.stream_dropped_event_count_by_type.clear();

        let mut payload = HashMap::new();
        payload.insert("total_events", total_events.unwrap_or(0).to_string());
        payload.insert(
            "fill_policy_price_basis",
            format!("{:?}", self.execution_policy_core_state.price_basis),
        );
        payload.insert(
            "fill_policy_bar_offset",
            self.execution_policy_core_state.bar_offset.to_string(),
        );
        payload.insert(
            "fill_policy_temporal",
            self.execution_policy_core_state
                .temporal_as_str()
                .to_string(),
        );
        self.emit_stream_event("started", None, "info", payload);
    }

    pub(crate) fn emit_stream_event(
        &mut self,
        event_type: &str,
        symbol: Option<&str>,
        level: &str,
        payload: HashMap<&str, String>,
    ) {
        let (Some(_), Some(_)) = (&self.stream_sink, &self.stream_run_id) else {
            return;
        };

        if self.stream_sampling_enabled
            && event_type == "progress"
            && !self.bar_count.is_multiple_of(self.stream_progress_interval)
        {
            return;
        }
        if self.stream_sampling_enabled
            && event_type == "equity"
            && !self.bar_count.is_multiple_of(self.stream_equity_interval)
        {
            return;
        }

        let is_critical = matches!(
            event_type,
            "started" | "order" | "trade" | "risk" | "error" | "finished"
        );
        if self.stream_buffer.len() >= self.stream_max_buffer {
            if is_critical || !self.stream_drop_non_critical {
                self.flush_stream_events();
            } else {
                self.record_dropped_stream_event(event_type);
                return;
            }
        }

        let mut payload_vec = Vec::new();
        for (k, v) in payload {
            payload_vec.push((k.to_string(), v));
        }
        self.stream_buffer.push(PendingStreamEvent {
            event_type: event_type.to_string(),
            symbol: symbol.map(str::to_string),
            level: level.to_string(),
            payload: payload_vec,
        });

        if is_critical || self.stream_buffer.len() >= self.stream_batch_size {
            self.flush_stream_events();
        }
    }

    pub(crate) fn emit_stream_event_owned(
        &mut self,
        event_type: &str,
        symbol: Option<String>,
        level: &str,
        payload: HashMap<String, String>,
    ) {
        let payload_ref: HashMap<&str, String> = payload
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect();
        self.emit_stream_event(event_type, symbol.as_deref(), level, payload_ref);
    }

    pub(crate) fn flush_stream_events(&mut self) {
        let (Some(sink_ref), Some(run_id_ref)) = (&self.stream_sink, &self.stream_run_id) else {
            self.stream_buffer.clear();
            return;
        };
        if self.stream_buffer.is_empty() {
            return;
        }
        let sink = Arc::clone(sink_ref);
        let run_id = run_id_ref.clone();
        let ts = self.clock.timestamp().unwrap_or(0);

        let pending_events = std::mem::take(&mut self.stream_buffer);
        for pending in pending_events {
            self.stream_seq = self.stream_seq.saturating_add(1);
            let event = StreamEvent {
                run_id: run_id.clone(),
                seq: self.stream_seq,
                ts,
                event_type: pending.event_type,
                symbol: pending.symbol,
                level: pending.level,
                payload: pending.payload,
            };
            if let Err(err) = sink.emit(&event) {
                self.stream_callback_error_count =
                    self.stream_callback_error_count.saturating_add(1);
                let message = err;
                self.stream_callback_last_error = Some(message.clone());
                if self.stream_fail_fast_on_callback_error {
                    self.stream_fatal_error = Some(format!(
                        "stream callback failed in fail_fast mode: {}",
                        message
                    ));
                    break;
                }
            }
        }
    }

    pub(crate) fn finish_stream_run(&mut self, status: &str, reason: Option<&str>) {
        if self.stream_sink.is_none() {
            self.reset_stream_run_state();
            return;
        }

        let mut payload = HashMap::new();
        payload.insert("status", status.to_string());
        payload.insert("processed_events", self.bar_count.to_string());
        payload.insert(
            "total_trades",
            self.state.order_manager.trades.len().to_string(),
        );
        payload.insert(
            "callback_error_count",
            self.stream_callback_error_count.to_string(),
        );
        payload.insert(
            "dropped_event_count",
            self.stream_dropped_event_count.to_string(),
        );
        payload.insert(
            "dropped_event_count_by_type",
            self.format_stream_dropped_event_counts(),
        );
        payload.insert("stream_mode", self.stream_mode.clone());
        payload.insert("sampling_enabled", self.stream_sampling_enabled.to_string());
        payload.insert(
            "backpressure_policy",
            if self.stream_drop_non_critical {
                "drop_non_critical".to_string()
            } else {
                "block".to_string()
            },
        );
        if let Some(message) = reason {
            payload.insert("reason", message.to_string());
        }
        if let Some(message) = &self.stream_callback_last_error {
            payload.insert("last_callback_error", message.clone());
        }
        self.emit_stream_event("finished", None, "info", payload);
        self.flush_stream_events();
        self.stream_run_id = None;
        self.stream_buffer.clear();
    }

    pub(crate) fn record_dropped_stream_event(&mut self, event_type: &str) {
        self.stream_dropped_event_count = self.stream_dropped_event_count.saturating_add(1);
        let counter = self
            .stream_dropped_event_count_by_type
            .entry(event_type.to_string())
            .or_insert(0);
        *counter = counter.saturating_add(1);
    }

    pub(crate) fn format_stream_dropped_event_counts(&self) -> String {
        if self.stream_dropped_event_count_by_type.is_empty() {
            return String::new();
        }
        let mut entries: Vec<(&String, &u64)> =
            self.stream_dropped_event_count_by_type.iter().collect();
        entries.sort_by_key(|(left, _)| *left);
        entries
            .into_iter()
            .map(|(event_type, count)| format!("{}={}", event_type, count))
            .collect::<Vec<String>>()
            .join(",")
    }

    pub(crate) fn raise_stream_fatal_error_if_any(&mut self) -> crate::error::Result<()> {
        if let Some(message) = self.stream_fatal_error.take() {
            return Err(crate::error::AkQuantError::ExecutionError(message));
        }
        Ok(())
    }
}

#[cfg(test)]
#[cfg(feature = "python")]
mod tests {
    use super::*;

    #[derive(Debug, Clone, PartialEq)]
    struct RecordedEvent {
        run_id: String,
        seq: u64,
        ts: i64,
        event_type: String,
        symbol: Option<String>,
        level: String,
        payload: Vec<(String, String)>,
    }

    #[derive(Default)]
    struct RecordingSink {
        events: Mutex<Vec<RecordedEvent>>,
        fail: bool,
    }

    impl RecordingSink {
        fn failing() -> Self {
            Self {
                events: Mutex::new(Vec::new()),
                fail: true,
            }
        }

        fn take(&self) -> Vec<RecordedEvent> {
            std::mem::take(&mut *self.events.lock().expect("events 锁被污染"))
        }
    }

    impl StreamSink for RecordingSink {
        fn emit(&self, event: &StreamEvent) -> Result<(), String> {
            if self.fail {
                return Err("boom".to_string());
            }
            self.events.lock().expect("events 锁被污染").push(RecordedEvent {
                run_id: event.run_id.clone(),
                seq: event.seq,
                ts: event.ts,
                event_type: event.event_type.clone(),
                symbol: event.symbol.clone(),
                level: event.level.clone(),
                payload: event.payload.clone(),
            });
            Ok(())
        }
    }

    fn bar_payload() -> HashMap<&'static str, String> {
        HashMap::from([("close", "10.5".to_string())])
    }

    #[test]
    fn stream_sink_absent_is_noop() {
        let mut engine = Engine::new();
        engine.start_stream_run(Some(1));
        engine.emit_stream_event("order", Some("600000.SH"), "info", bar_payload());
        engine.finish_stream_run("completed", None);
        assert!(engine.stream_buffer.is_empty());
        assert!(engine.stream_run_id.is_none());
        assert_eq!(engine.stream_callback_error_count, 0);
    }

    #[test]
    fn stream_sink_batches_by_batch_size_and_assigns_envelope() {
        let mut engine = Engine::new();
        let sink = Arc::new(RecordingSink::default());
        engine.stream_sink = Some(sink.clone());
        // audit 模式关闭采样与丢弃, batch_size = 2。
        engine.set_stream_options_internal(1, 1, 2, 8, "ignore", "audit");
        engine.start_stream_run(Some(3));
        // started 是 critical 事件, 立即发出。
        let events = sink.take();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event_type, "started");
        assert_eq!(events[0].seq, 1);
        assert_eq!(events[0].symbol, None);
        let run_id = events[0].run_id.clone();
        assert!(!run_id.is_empty());
        let started_payload: HashMap<String, String> = events[0].payload.iter().cloned().collect();
        assert_eq!(started_payload.len(), 4);
        assert_eq!(
            started_payload.get("fill_policy_bar_offset").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            started_payload.get("fill_policy_price_basis").map(String::as_str),
            Some("Open")
        );
        assert_eq!(
            started_payload.get("fill_policy_temporal").map(String::as_str),
            Some("same_cycle")
        );
        assert_eq!(
            started_payload.get("total_events").map(String::as_str),
            Some("3")
        );

        // 第 1 条 bar 缓冲, 第 2 条凑满 batch 后一起发出。
        engine.emit_stream_event("bar", Some("A"), "info", bar_payload());
        assert!(sink.take().is_empty());
        engine.emit_stream_event("bar", Some("A"), "info", bar_payload());
        let events = sink.take();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].seq, 2);
        assert_eq!(events[1].seq, 3);
        assert_eq!(events[0].run_id, run_id);
        assert_eq!(events[1].run_id, run_id);
        assert_eq!(events[0].symbol.as_deref(), Some("A"));
        assert_eq!(events[0].level, "info");
        assert_eq!(
            events[0].payload,
            vec![("close".to_string(), "10.5".to_string())]
        );

        engine.finish_stream_run("completed", Some("done"));
        let events = sink.take();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event_type, "finished");
        assert_eq!(events[0].seq, 4);
        let payload: HashMap<String, String> = events[0].payload.iter().cloned().collect();
        assert_eq!(payload.get("status").map(String::as_str), Some("completed"));
        assert_eq!(payload.get("reason").map(String::as_str), Some("done"));
        assert_eq!(
            payload.get("callback_error_count").map(String::as_str),
            Some("0")
        );
        assert!(engine.stream_run_id.is_none());
    }

    #[test]
    fn stream_sink_errors_are_counted_and_fail_fast_sets_fatal() {
        let mut engine = Engine::new();
        let sink = Arc::new(RecordingSink::failing());
        engine.stream_sink = Some(sink);
        engine.set_stream_options_internal(1, 1, 1, 8, "fail_fast", "audit");
        engine.start_stream_run(None);
        assert_eq!(engine.stream_callback_error_count, 1);
        assert_eq!(
            engine.stream_callback_last_error.as_deref(),
            Some("boom")
        );
        assert_eq!(
            engine.stream_fatal_error.as_deref(),
            Some("stream callback failed in fail_fast mode: boom")
        );
    }

    #[test]
    fn stream_sink_sampling_skips_progress_outside_interval() {
        let mut engine = Engine::new();
        let sink = Arc::new(RecordingSink::default());
        engine.stream_sink = Some(sink.clone());
        // observability 模式: 采样开启, progress 间隔 2。
        engine.set_stream_options_internal(2, 1, 1, 8, "ignore", "observability");
        engine.start_stream_run(None);
        sink.take();
        let payload = HashMap::from([("processed", "1".to_string())]);
        engine.bar_count = 1;
        engine.emit_stream_event("progress", None, "info", payload.clone());
        assert!(sink.take().is_empty());
        engine.bar_count = 2;
        engine.emit_stream_event("progress", None, "info", payload);
        assert_eq!(sink.take().len(), 1);
    }
}
