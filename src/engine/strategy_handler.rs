//! 引擎与策略之间的派发边界。
//!
//! 引擎只通过 [`StrategyHandler`] 调用策略, 不直接知道 Python 方法名;
//! Python 策略(`PyStrategy`, 在 `engine::python::strategy`)只是它的一种实现。
//! 这是核心与 Python 解耦的第一步: 派发点从散落在引擎各处的 `call_method1("...")`
//! 收敛到本文件。trait 本身不带 `Python<'_>` 令牌, 上下文以 [`ContextHandle`]
//! (`Arc<Mutex<StrategyContext>>`) 传入; Python 实现自己取 GIL, 并把句柄包成
//! `PyStrategyContext` 按句柄地址缓存。

use std::sync::Arc;

#[cfg(feature = "python")]
pub use crate::engine::python::strategy::PyStrategy;

use super::core::PendingEnginePlans;
use crate::context::ContextHandle;
use crate::model::{Bar, Tick};

/// 引擎派发给策略的一次回调。
pub enum StrategyCallback<'a> {
    /// 基础周期 bar。
    Bar(&'a Bar),
    /// 逐笔行情。
    Tick(&'a Tick),
    /// 定时器。`deliver` 为 false 表示定时器属于别的槽位: 不调本槽位的
    /// `on_timer`, 只刷本步的订单/成交等回调。
    Timer { payload: &'a str, deliver: bool },
    /// 闭合的多周期窗口 bar。
    WindowBar(&'a Bar),
    /// 会话收尾: 派发收尾结算产生的到期事件。
    TerminalExpiry,
    /// 会话收尾: 派发最后一步的订单/成交/过期回调。
    TerminalOrderEvents,
}

impl StrategyCallback<'_> {
    /// 收尾回调不产生待注册计划, 返回值被忽略。
    pub(crate) fn is_terminal(&self) -> bool {
        matches!(self, Self::TerminalExpiry | Self::TerminalOrderEvents)
    }
}

/// 引擎眼中的策略。
///
/// 回调内下的单、注册的定时器、撤单都写进 `ctx`, 由引擎在回调返回后收走;
/// 返回值只承载需要引擎登记的 OCO 组 / bracket 计划(常态为 `None`)。
pub trait StrategyHandler: Send + Sync {
    /// 会话开始(数据循环之前)。`ctx` 是开跑前的账户视图(只读), 主策略的
    /// 绑定上下文在第一个行情回调时才建立, 这里不绑定到策略的 `self.ctx`。
    fn on_start(&self, ctx: &ContextHandle) -> crate::error::Result<()>;

    /// 策略要求的历史缓冲深度; `None` 表示不要求。
    fn history_depth(&self) -> Option<usize>;

    /// 是否接收窗口 bar。不接收时引擎跳过 [`StrategyCallback::WindowBar`]。
    fn handles_window_bars(&self) -> crate::error::Result<bool>;

    /// 派发一次回调。
    fn invoke(
        &self,
        callback: StrategyCallback<'_>,
        ctx: &ContextHandle,
    ) -> crate::error::Result<Option<PendingEnginePlans>>;

    /// 行情源推来的未收盘 K 线: 只供指标试算。不产生订单、定时器或待注册计划,
    /// 也不需要策略上下文, 故不经 [`StrategyHandler::invoke`]。缺省什么都不做。
    fn on_forming_bar(&self, _bar: &Bar) -> crate::error::Result<()> {
        Ok(())
    }
}

/// 引擎持有的策略句柄(多个槽位、流水线各阶段共享)。
pub type StrategyHandle = Arc<dyn StrategyHandler>;

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use rust_decimal::Decimal;
    use rust_decimal_macros::dec;

    use super::*;
    use crate::engine::Engine;
    use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
    use crate::model::{AssetType, BarExtra, Instrument, Order, OrderSide, OrderType};

    /// 纯 Rust 策略: 首根 bar 市价买入 100 股, 记录收到的回调。
    #[derive(Default)]
    struct BuyOnFirstBar {
        log: Mutex<Vec<String>>,
    }

    impl StrategyHandler for BuyOnFirstBar {
        fn on_start(&self, _ctx: &ContextHandle) -> crate::error::Result<()> {
            self.log.lock().unwrap().push("start".to_string());
            Ok(())
        }

        fn history_depth(&self) -> Option<usize> {
            None
        }

        fn handles_window_bars(&self) -> crate::error::Result<bool> {
            Ok(false)
        }

        fn invoke(
            &self,
            callback: StrategyCallback<'_>,
            ctx: &ContextHandle,
        ) -> crate::error::Result<Option<PendingEnginePlans>> {
            let mut log = self.log.lock().unwrap();
            match callback {
                StrategyCallback::Bar(bar) => {
                    let first = !log.iter().any(|entry| entry.starts_with("bar"));
                    log.push(format!("bar {}", bar.close));
                    if first {
                        let mut order = Order::test_new(
                            "native-1",
                            &bar.symbol,
                            OrderSide::Buy,
                            OrderType::Market,
                            dec!(100),
                        );
                        order.created_at = bar.timestamp;
                        order.updated_at = bar.timestamp;
                        let mut guard = ctx.lock().expect("strategy context 锁被污染");
                        order.owner_strategy_id = guard.strategy_id.clone();
                        guard.submit_order(order);
                    }
                }
                StrategyCallback::TerminalOrderEvents => log.push("terminal".to_string()),
                _ => {}
            }
            Ok(None)
        }
    }

    fn stock(symbol: &str) -> Instrument {
        Instrument {
            core: InstrumentCore {
                symbol: symbol.to_string(),
                asset_type: AssetType::Stock,
                market: None,
                board: None,
                multiplier: Decimal::ONE,
                margin_ratio: Decimal::ONE,
                tick_size: dec!(0.01),
                lot_size: dec!(100),
                min_quantity: None,
                quantity_step: None,
                sellable_after_days: Some(1),
                validation: ValidationFlags::default(),
                round_fill_price: None,
                volume_limit_pct: None,
            },
            kind: InstrumentKind::Stock {
                expiry_date: None,
            },
        }
    }

    /// 不经任何 Python 策略对象, 用纯 Rust 策略跑完整个引擎会话。
    #[test]
    fn native_strategy_runs_full_session_without_python_strategy() {
        let mut engine = Engine::new();
        engine.add_instrument(stock("A"));
        // 2024-01-02 ~ 04 每天 10:00 (+08:00) 一根 bar, 均在连续竞价时段内。
        let day0 = 1_704_160_800_000_000_000_i64;
        let day_ns = 86_400_000_000_000_i64;
        for (i, px) in [dec!(10), dec!(11), dec!(12)].into_iter().enumerate() {
            engine
                .state
                .feed
                .add_bar(Bar {
                    timestamp: day0 + i as i64 * day_ns,
                    symbol: "A".to_string(),
                    open: px,
                    high: px,
                    low: px,
                    close: px,
                    volume: dec!(100000),
                    extra: BarExtra::default(),
                    freq: None,
                    interval_start: None,
                })
                .unwrap();
        }

        let native = Arc::new(BuyOnFirstBar::default());
        let handle: StrategyHandle = native.clone();
        engine.run_with_strategy(&handle, false).unwrap();

        let log = native.log.lock().unwrap().clone();
        assert_eq!(log.first().map(String::as_str), Some("start"));
        assert_eq!(
            log.iter().filter(|e| e.starts_with("bar")).count(),
            3,
            "{log:?}"
        );
        // 默认撮合: 次根 bar 开盘价成交。
        let trades = &engine.state.order_manager.trades;
        assert_eq!(trades.len(), 1, "{log:?}");
        assert_eq!(trades[0].price, dec!(11));
        assert_eq!(
            engine.state.portfolio.positions.get("A").copied(),
            Some(Decimal::from(100))
        );
    }

    /// 纯 Rust 策略: 首次回调就返回 `Err`, 用于验证错误路径不依赖 Python 解释器。
    struct FailingOnInvoke;

    impl StrategyHandler for FailingOnInvoke {
        fn on_start(&self, _ctx: &ContextHandle) -> crate::error::Result<()> {
            Ok(())
        }

        fn history_depth(&self) -> Option<usize> {
            None
        }

        fn handles_window_bars(&self) -> crate::error::Result<bool> {
            Ok(false)
        }

        fn invoke(
            &self,
            _callback: StrategyCallback<'_>,
            _ctx: &ContextHandle,
        ) -> crate::error::Result<Option<PendingEnginePlans>> {
            Err(crate::error::AkQuantError::ConfigError(
                "native strategy boom".to_string(),
            ))
        }
    }

    /// 2024-01-02 10:00 (+08:00) 的一根 bar(连续竞价时段内)。
    fn single_bar(px: Decimal) -> Bar {
        Bar {
            timestamp: 1_704_160_800_000_000_000_i64,
            symbol: "A".to_string(),
            open: px,
            high: px,
            low: px,
            close: px,
            volume: dec!(100000),
            extra: BarExtra::default(),
            freq: None,
            interval_start: None,
        }
    }

    /// 解释器未初始化时, 返回的错误不能是惰性 `PyErr`(其 `Display`/`Debug` 会调用
    /// `Python::attach`); 已初始化(例如同一进程里别的测试调过 `Python::initialize`)
    /// 时保留 `PythonError` 也能安全格式化, 只要求能格式化为非空文本。
    fn assert_no_lazy_python_error(err: &crate::error::AkQuantError, msg: &str) {
        #[cfg(feature = "python")]
        if pyo3::Python::try_attach(|_| ()).is_none() {
            assert!(
                !matches!(err, crate::error::AkQuantError::PythonError(_)),
                "解释器未初始化时不应返回惰性 PyErr: {msg}"
            );
        }
        #[cfg(not(feature = "python"))]
        let _ = (err, msg);
    }

    /// 未初始化 Python 解释器的纯 Rust 调用方: 策略回调报错时 `run_with_strategy`
    /// 必须返回 `Err`, 且错误不能是惰性 `PyErr`(其 `Display`/`Debug` 会调用
    /// `Python::attach`, 未初始化时 panic)。单独跑本测试即可命中未初始化分支。
    #[test]
    fn native_strategy_error_returns_err_without_python_interpreter() {
        let mut engine = Engine::new();
        engine.add_instrument(stock("A"));
        engine.state.feed.add_bar(single_bar(dec!(10))).unwrap();
        let handle: StrategyHandle = Arc::new(FailingOnInvoke);
        let err = engine
            .run_with_strategy(&handle, false)
            .expect_err("策略回调报错应返回 Err");
        // 格式化错误本身不能 panic。
        let msg = err.to_string();
        // 管线直接返回核心错误, 不再被压成"解释器未初始化"的固定文案。
        assert!(msg.contains("native strategy boom"), "{msg}");
        assert_no_lazy_python_error(&err, &msg);
    }

    /// 未初始化 Python 解释器时, 会话配置错误(`ensure_session_resolver` 里的
    /// `PyValueError`)同样不能以惰性 `PythonError` 形态流出。
    #[test]
    fn invalid_session_config_returns_err_without_python_interpreter() {
        let mut engine = Engine::new();
        engine.add_instrument(stock("A"));
        engine.session_config.sessions = Some(vec![(
            "default".to_string(),
            "no-such-template".to_string(),
        )]);
        let handle: StrategyHandle = Arc::new(BuyOnFirstBar::default());
        let err = engine
            .run_with_strategy(&handle, false)
            .expect_err("未知时段模板应返回 Err");
        let msg = err.to_string();
        assert!(!msg.is_empty());
        assert_no_lazy_python_error(&err, &msg);
        #[cfg(feature = "python")]
        if pyo3::Python::try_attach(|_| ()).is_none() {
            assert!(msg.contains("解释器未初始化"), "{msg}");
        }
    }
}
