//! 跨线程停止标志：任意线程 `set()`，引擎在管线步进与行情等待前检查。
//!
//! 实盘会话此前的结束手段只有进程信号（SIGTERM / SIGBREAK 转
//! `KeyboardInterrupt`）与 `duration` 的墙钟兜底。两者都无法表达"现在就停"：
//! 信号是进程级的，嵌入方（进程内多会话、网关守护线程）没法按会话单独触发；
//! `duration` 只能给定未来时刻。`StopFlag` 补上可编程、可跨线程置位的入口，
//! 由 `DataProcessor` 在行情等待前读取，命中后走与 `duration` 相同的正常收尾。

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

/// 可从任意线程置位的停止标志。
///
/// 交给 ``run_live(stop_flag=...)``（或 ``Engine.set_stop_flag``）后，任意
/// 线程调用 ``set()``，引擎会在下一次管线步进时结束会话——行情停摆时最多等
/// 一个等待超时（约 1 秒）。会话按正常路径收尾：flush 尾部窗口、触发
/// ``on_stop``，不抛异常。
///
/// 一个标志只能停下交给它的那次会话；再次运行请新建标志，避免上一轮的停止
/// 请求误伤新会话。
#[cfg_attr(feature = "python", gen_stub_pyclass)]
#[cfg_attr(feature = "python", pyclass(module = "akquant.akquant"))]
#[derive(Clone, Default)]
pub struct StopFlag {
    flag: Arc<AtomicBool>,
}

impl StopFlag {
    pub fn new() -> Self {
        Self::default()
    }

    /// 置位停止标志；重复调用幂等。
    pub fn set(&self) {
        self.flag.store(true, Ordering::Release);
    }

    /// 当前是否已置位。
    pub fn is_set(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }

    /// 复制出共享的原子标志：引擎持有它，读取不依赖 GIL。
    pub(crate) fn shared(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.flag)
    }
}

#[cfg(feature = "python")]
#[gen_stub_pymethods]
#[pymethods]
impl StopFlag {
    #[new]
    fn py_new() -> Self {
        Self::new()
    }

    /// 置位停止标志；重复调用幂等。
    #[pyo3(name = "set")]
    fn py_set(&self) {
        self.set();
    }

    /// 当前是否已置位。
    #[pyo3(name = "is_set")]
    fn py_is_set(&self) -> bool {
        self.is_set()
    }
}
