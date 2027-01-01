//! Python 策略对象(`akquant.Strategy` 子类实例)对 [`StrategyHandler`] 的实现。
//!
//! 引擎只持有 [`StrategyHandler`] 句柄, 不传 `Python<'_>` 令牌; 这里每个入口自己
//! `Python::attach` 取 GIL(已在 GIL 内时是廉价的重入), 并把 `&ContextHandle`
//! 包装成 Python 侧看到的 [`PyStrategyContext`]。
//!
//! 同一个上下文句柄(按 `Arc` 地址)映射到同一个 `PyStrategyContext` 对象并缓存,
//! 保证 Python 策略跨回调拿到的 `self.ctx` 是同一个对象。缓存项持有句柄的克隆,
//! 旧句柄在缓存存活期间不会被释放, 其地址不会被新句柄复用, 所以地址作键是稳定的。

use std::sync::{Arc, Mutex};

use pyo3::prelude::*;

use crate::context::{ContextHandle, PyStrategyContext};
use crate::engine::core::PendingEnginePlans;
use crate::engine::strategy_handler::{StrategyCallback, StrategyHandle, StrategyHandler};
use crate::model::Bar;

/// Python 策略对象(`akquant.Strategy` 子类实例)。
///
/// 回调方法名是 Python 侧 `Strategy` 的内部入口, 每个入口把用户回调与订单事件
/// 收尾合并成一次跨界调用, 并返回待注册计划。
pub struct PyStrategy {
    obj: Py<PyAny>,
    /// 上下文句柄地址(`Arc::as_ptr(ctx) as usize`)→ Python 侧上下文对象。
    ctx_cache: Mutex<Vec<(usize, Py<PyStrategyContext>)>>,
}

impl PyStrategy {
    pub fn new(obj: Py<PyAny>) -> Self {
        Self {
            obj,
            ctx_cache: Mutex::new(Vec::new()),
        }
    }

    pub fn handle(obj: Py<PyAny>) -> StrategyHandle {
        Arc::new(Self::new(obj))
    }

    /// 取(或新建)该上下文句柄对应的 Python 侧上下文对象。
    ///
    /// 缓存锁只护住查找与入表, 不跨 `Py::new` 持有; 并发首次创建同一句柄时,
    /// 后入表者以先入表的那个为准。
    fn py_ctx(&self, py: Python<'_>, ctx: &ContextHandle) -> PyResult<Py<PyStrategyContext>> {
        let key = Arc::as_ptr(ctx) as usize;
        let cached = self
            .ctx_cache
            .lock()
            .expect("ctx_cache 锁被污染")
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, existing)| existing.clone_ref(py));
        if let Some(existing) = cached {
            return Ok(existing);
        }
        let handle = Py::new(py, PyStrategyContext::new(ctx.clone()))?;
        let mut cache = self.ctx_cache.lock().expect("ctx_cache 锁被污染");
        if let Some((_, existing)) = cache.iter().find(|(k, _)| *k == key) {
            return Ok(existing.clone_ref(py));
        }
        cache.push((key, handle.clone_ref(py)));
        Ok(handle)
    }
}

impl StrategyHandler for PyStrategy {
    fn on_start(&self, _ctx: &ContextHandle) -> crate::error::Result<()> {
        Python::attach(|py| -> PyResult<()> {
            let strategy = self.obj.bind(py);
            if strategy.hasattr("_on_start_internal")? {
                strategy.call_method0("_on_start_internal")?;
            } else {
                strategy.call_method0("on_start")?;
            }
            Ok(())
        })
        .map_err(Into::into)
    }

    fn history_depth(&self) -> Option<usize> {
        Python::attach(|py| {
            let depth = self
                .obj
                .bind(py)
                .getattr("_history_depth")
                .ok()?
                .extract::<usize>()
                .ok()?;
            (depth > 0).then_some(depth)
        })
    }

    fn handles_window_bars(&self) -> crate::error::Result<bool> {
        Python::attach(|py| self.obj.bind(py).hasattr("_on_window_bar_event_and_flush"))
            .map_err(Into::into)
    }

    fn invoke(
        &self,
        callback: StrategyCallback<'_>,
        ctx: &ContextHandle,
    ) -> crate::error::Result<Option<PendingEnginePlans>> {
        Python::attach(|py| -> PyResult<Option<PendingEnginePlans>> {
            let strategy = self.obj.bind(py);
            let py_ctx = self.py_ctx(py, ctx)?;
            let terminal = callback.is_terminal();
            let ret = match callback {
                StrategyCallback::Bar(bar) => {
                    strategy.call_method1("_on_bar_event_and_flush", (bar.clone(), py_ctx))?
                }
                StrategyCallback::Tick(tick) => {
                    strategy.call_method1("_on_tick_event_and_flush", (tick.clone(), py_ctx))?
                }
                StrategyCallback::Timer { payload, deliver } => {
                    let method = if deliver {
                        "_on_timer_event_and_flush"
                    } else {
                        "_on_foreign_timer_event_and_flush"
                    };
                    strategy.call_method1(method, (payload, py_ctx))?
                }
                StrategyCallback::WindowBar(bar) => {
                    strategy.call_method1("_on_window_bar_event_and_flush", (bar.clone(), py_ctx))?
                }
                StrategyCallback::TerminalExpiry => {
                    strategy.call_method1("_flush_terminal_expiry_events", (py_ctx,))?
                }
                StrategyCallback::TerminalOrderEvents => {
                    strategy.call_method1("_flush_pending_order_events", (py_ctx,))?
                }
            };
            if terminal || ret.is_none() {
                return Ok(None);
            }
            let (oco_groups, bracket_plans) = ret.extract()?;
            Ok(Some(PendingEnginePlans {
                oco_groups,
                bracket_plans,
            }))
        })
        .map_err(Into::into)
    }

    fn on_forming_bar(&self, bar: &Bar) -> crate::error::Result<()> {
        Python::attach(|py| -> PyResult<()> {
            let strategy = self.obj.bind(py);
            if strategy.hasattr("_on_forming_bar_event")? {
                strategy.call_method1("_on_forming_bar_event", (bar.clone(),))?;
            }
            Ok(())
        })
        .map_err(Into::into)
    }
}
