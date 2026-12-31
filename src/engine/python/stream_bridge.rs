//! `core/run.rs` 里仍需 Python 令牌的调用点(过渡态桥接)。
//!
//! `Engine::run_with_strategy` 已经不持有 `Python<'_>` 令牌, 但流事件
//! (`emit_stream_event` 等, Task 8 改为 `StreamSink`)与管线阶段
//! (`Processor::process`, Task 10 去掉令牌)暂时还带 `py` 形参。这里按"确实需要
//! 时才取 GIL"包一层: 无流回调时原实现根本不碰任何 pyo3 API, 所以先判空再
//! `Python::attach` —— 纯 Rust 调用方(解释器未初始化)因此不会撞上 `attach` 的
//! 初始化检查。

use super::*;

impl Engine {
    pub(crate) fn start_stream_run_bridged(&mut self, total_events: Option<usize>) {
        if self.stream_callback.is_none() {
            self.reset_stream_run_state();
            return;
        }
        Python::attach(|py| self.start_stream_run(py, total_events));
    }

    pub(crate) fn emit_stream_event_owned_bridged(
        &mut self,
        event_type: &str,
        symbol: Option<String>,
        level: &str,
        payload: HashMap<String, String>,
    ) {
        if self.stream_callback.is_none() || self.stream_run_id.is_none() {
            return;
        }
        Python::attach(|py| {
            self.emit_stream_event_owned(py, event_type, symbol, level, payload);
        });
    }

    pub(crate) fn finish_stream_run_bridged(&mut self, status: &str, reason: Option<&str>) {
        if self.stream_callback.is_none() {
            self.reset_stream_run_state();
            return;
        }
        Python::attach(|py| self.finish_stream_run(py, status, reason));
    }

    pub(crate) fn emit_expiry_stream_events_bridged(&mut self) {
        if self.stream_callback.is_none() || self.stream_run_id.is_none() {
            return;
        }
        Python::attach(|py| self.emit_expiry_stream_events(py));
    }

    /// 用给定策略跑完主循环管线(Task 10 之前管线阶段仍带 `py` 形参)。
    pub(crate) fn run_pipeline_bridged(
        &mut self,
        strategy: &StrategyHandle,
    ) -> crate::error::Result<()> {
        let mut pipeline = self.build_pipeline();
        if let Some(result) = Python::try_attach(|py| pipeline.run(self, py, strategy)) {
            return result.map_err(Into::into);
        }
        // 解释器未初始化: 纯 Rust 调用方。能安全走到这里的前提是管线内部不会真正
        // 调用任何 pyo3 API —— 无流回调(流事件全部早退)、非实盘行情源
        // (`next_action` 的非实盘分支不用令牌)。任何用得到 Python 的路径(流回调、
        // 实盘、Python 策略)都要求解释器已初始化, 届时上面的 `try_attach` 命中。
        // 令牌只是占位透传给 Task 10 移除形参之前的各 stage。
        if self.stream_callback.is_some() || self.state.feed.is_live() {
            return Err(crate::error::AkQuantError::ConfigError(
                "Python 解释器未初始化, 但会话需要 Python 流回调或实盘行情等待".to_string(),
            ));
        }
        // SAFETY: 解释器未初始化、当前线程未 attach; 该令牌不调用任何 pyo3 API,
        // 仅作为形参透传(见上)。Task 10 去掉 `Processor::process` 的 `py` 后删除。
        let py = unsafe { Python::assume_attached() };
        pipeline.run(self, py, strategy).map_err(Into::into)
    }

    /// 管线返回的错误是不是 `KeyboardInterrupt`(实盘会话的优雅停止信号)。
    pub(crate) fn is_keyboard_interrupt_bridged(err: &crate::error::AkQuantError) -> bool {
        match err {
            crate::error::AkQuantError::PythonError(py_err) => {
                // 能持有 PyErr 说明解释器已初始化。
                Python::attach(|py| {
                    py_err.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py)
                })
            }
            _ => false,
        }
    }
}
