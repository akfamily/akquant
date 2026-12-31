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
        // 错误不能以惰性 `PyErr` 的 `PythonError` 形态流出(见 `map_py_result_bridged`)。
        Self::map_py_result_bridged(pipeline.run(self, py, strategy))
    }

    /// 把可能携带惰性 `PyErr` 的结果转成核心错误。解释器已初始化时保留 `PyErr`
    /// (`PythonError`); 未初始化时(纯 Rust 调用方)换成固定的非 Python 错误文案 ——
    /// `PyErr::new`/`PyValueError::new_err` 不需要 GIL, 惰性 `PyErr` 的 `Display`/
    /// `Debug` 却会调用 `Python::attach`(未初始化时 panic), 而未初始化时也拿不到
    /// GIL-free 的异常消息。
    pub(crate) fn map_py_result_bridged<T>(result: PyResult<T>) -> crate::error::Result<T> {
        match result {
            Ok(value) => Ok(value),
            Err(py_err) => {
                if Python::try_attach(|_| ()).is_some() {
                    Err(crate::error::AkQuantError::PythonError(py_err))
                } else {
                    Err(crate::error::AkQuantError::ExecutionError(
                        "运行失败: Python 解释器未初始化, 无法读取异常详情".to_string(),
                    ))
                }
            }
        }
    }

    /// 错误的可格式化文本。`PythonError` 只在解释器可用时走 `Display`(内部调用
    /// `Python::attach`), 未初始化时给固定文案, 保证 `to_string()` 不 panic。
    pub(crate) fn error_message_bridged(err: &crate::error::AkQuantError) -> String {
        match err {
            crate::error::AkQuantError::PythonError(py_err) => {
                Python::try_attach(|_| py_err.to_string())
                    .unwrap_or_else(|| "Python 异常(解释器未初始化, 无法读取异常详情)".to_string())
            }
            other => other.to_string(),
        }
    }

    /// 管线返回的错误是不是 `KeyboardInterrupt`(实盘会话的优雅停止信号)。
    ///
    /// 解释器未初始化时(纯 Rust 调用方)不可能是 `KeyboardInterrupt`, 且
    /// `Python::attach` 会 panic, 所以用 `try_attach` 并在未初始化时返回 false。
    pub(crate) fn is_keyboard_interrupt_bridged(err: &crate::error::AkQuantError) -> bool {
        match err {
            crate::error::AkQuantError::PythonError(py_err) => Python::try_attach(|py| {
                py_err.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py)
            })
            .unwrap_or(false),
            _ => false,
        }
    }
}
