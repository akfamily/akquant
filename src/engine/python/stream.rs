//! Python 流回调对 [`StreamSink`] 的适配器。

use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::engine::core::stream::{StreamEvent, StreamSink};

/// 把 [`StreamEvent`] 还原成原实现的 dict 形态并调用 Python 回调。
///
/// 只在解释器已初始化时存在(由 `set_stream_callback` 经 `set_stream_callback_internal`
/// 构造), 因此 `emit` 里的 `Python::attach` 不会撞上未初始化检查。
pub struct PyStreamSink {
    pub callback: Py<PyAny>,
}

impl StreamSink for PyStreamSink {
    fn emit(&self, event: &StreamEvent) -> Result<(), String> {
        Python::attach(|py| -> Result<(), String> {
            let dict = PyDict::new(py);
            // 与原实现一致: 信封字段写入失败时静默跳过该事件(不计入错误计数)。
            if dict.set_item("run_id", event.run_id.as_str()).is_err()
                || dict.set_item("seq", event.seq).is_err()
                || dict.set_item("ts", event.ts).is_err()
                || dict.set_item("event_type", event.event_type.as_str()).is_err()
                || dict.set_item("symbol", event.symbol.as_deref()).is_err()
                || dict.set_item("level", event.level.as_str()).is_err()
            {
                return Ok(());
            }

            let payload_dict = PyDict::new(py);
            for (key, value) in &event.payload {
                if payload_dict.set_item(key, value).is_err() {
                    continue;
                }
            }
            if dict.set_item("payload", payload_dict).is_err() {
                return Ok(());
            }

            match self.callback.bind(py).call1((dict,)) {
                Ok(_) => Ok(()),
                Err(err) => Err(err.to_string()),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::types::PyList;

    fn sample_event() -> StreamEvent {
        StreamEvent {
            run_id: "run-1".to_string(),
            seq: 7,
            ts: 123,
            event_type: "bar".to_string(),
            symbol: Some("600000.SH".to_string()),
            level: "info".to_string(),
            payload: vec![("close".to_string(), "10.5".to_string())],
        }
    }

    #[test]
    fn py_stream_sink_emits_legacy_dict_shape() {
        Python::initialize();
        Python::attach(|py| {
            let received = PyList::empty(py);
            let sink = PyStreamSink {
                callback: received.getattr("append").unwrap().unbind(),
            };
            sink.emit(&sample_event()).unwrap();
            assert_eq!(received.len(), 1);
            let dict = received.get_item(0).unwrap();
            let dict = dict.cast::<PyDict>().unwrap();
            let mut keys: Vec<String> = dict
                .keys()
                .iter()
                .map(|key| key.extract::<String>().unwrap())
                .collect();
            keys.sort();
            assert_eq!(
                keys,
                vec![
                    "event_type",
                    "level",
                    "payload",
                    "run_id",
                    "seq",
                    "symbol",
                    "ts"
                ]
            );
            assert_eq!(
                dict.get_item("run_id")
                    .unwrap()
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "run-1"
            );
            assert_eq!(
                dict.get_item("seq")
                    .unwrap()
                    .unwrap()
                    .extract::<u64>()
                    .unwrap(),
                7
            );
            assert_eq!(
                dict.get_item("ts")
                    .unwrap()
                    .unwrap()
                    .extract::<i64>()
                    .unwrap(),
                123
            );
            assert_eq!(
                dict.get_item("event_type")
                    .unwrap()
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "bar"
            );
            assert_eq!(
                dict.get_item("symbol")
                    .unwrap()
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "600000.SH"
            );
            assert_eq!(
                dict.get_item("level")
                    .unwrap()
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "info"
            );
            let payload = dict.get_item("payload").unwrap().unwrap();
            let payload = payload.cast::<PyDict>().unwrap();
            assert_eq!(
                payload
                    .get_item("close")
                    .unwrap()
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "10.5"
            );
        });
    }

    #[test]
    fn py_stream_sink_maps_missing_symbol_to_none_and_reports_errors() {
        Python::initialize();
        Python::attach(|py| {
            let received = PyList::empty(py);
            let sink = PyStreamSink {
                callback: received.getattr("append").unwrap().unbind(),
            };
            let mut event = sample_event();
            event.symbol = None;
            sink.emit(&event).unwrap();
            let dict = received.get_item(0).unwrap();
            let dict = dict.cast::<PyDict>().unwrap();
            assert!(dict.get_item("symbol").unwrap().unwrap().is_none());
        });

        // 回调抛异常: 返回 Err, 文本与原实现 `err.to_string()` 一致。
        Python::attach(|py| {
            let module = pyo3::types::PyModule::from_code(
                py,
                c"def boom(ev):\n    raise ValueError('bad callback')\n",
                c"stream_test.py",
                c"stream_test",
            )
            .unwrap();
            let callback = module.getattr("boom").unwrap().unbind();
            let sink = PyStreamSink { callback };
            assert_eq!(
                sink.emit(&sample_event()),
                Err("ValueError: bad callback".to_string())
            );
        });
    }
}
