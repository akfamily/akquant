use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

use crate::context::{ContextHandle, StrategyContext};

/// 策略上下文（Python 侧句柄）.
///
/// 包装引擎持有的 [`ContextHandle`]（`Arc<Mutex<StrategyContext>>`），每个 pymethod
/// 先锁句柄再调用 `StrategyContext` 上的核心方法。同一上下文句柄跨回调拿到的是同一个
/// Python 对象（`PyStrategy` 按句柄地址缓存 `Py<PyStrategyContext>`），因此 `self.ctx` 身份稳定。
///
/// :ivar orders: 订单列表 (内部使用)
/// :ivar cash: 当前现金
/// :ivar positions: 当前持仓
/// :ivar available_positions: 可用持仓
/// :ivar session: 当前交易时段
#[gen_stub_pyclass]
#[pyclass(name = "StrategyContext", from_py_object)]
#[derive(Clone)]
pub struct PyStrategyContext {
    pub(crate) inner: ContextHandle,
}

impl PyStrategyContext {
    pub fn new(inner: ContextHandle) -> Self {
        Self { inner }
    }

    pub(crate) fn with<R>(&self, f: impl FnOnce(&StrategyContext) -> R) -> R {
        let guard = self.inner.lock().expect("strategy context 锁被污染");
        f(&guard)
    }

    pub(crate) fn with_mut<R>(&self, f: impl FnOnce(&mut StrategyContext) -> R) -> R {
        let mut guard = self.inner.lock().expect("strategy context 锁被污染");
        f(&mut guard)
    }
}
