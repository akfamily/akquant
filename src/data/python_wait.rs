//! 实盘行情等待的 Python 适配: 等待期间释放 GIL, 让其他 Python 线程得以运行。

use super::client::WaitOutcome;
use super::feed::{DataFeed, WaitPolicy};
use crate::event::Event;
use crossbeam_channel::Receiver;
use pyo3::prelude::*;
use std::time::Duration;

/// Python 侧等待策略: 经 `Python::attach` + `py.detach` 释放 GIL 后再阻塞等待行情。
pub struct PyWaitPolicy;

impl WaitPolicy for PyWaitPolicy {
    fn wait(
        &self,
        feed: &DataFeed,
        timeout: Duration,
        wakeup: Option<&Receiver<Event>>,
    ) -> WaitOutcome {
        Python::attach(|py| py.detach(|| feed.wait_peek_with_wakeup(timeout, wakeup)))
    }
}
