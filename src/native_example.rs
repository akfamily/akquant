//! 原生（无 Python）调用方共用的示例策略与测试标的构造。
//!
//! 独立二进制 `akquant_backtest` 与 `tests/native_backtest.rs` 共用这里的实现；
//! 不属于稳定对外 API，通过 `akquant::native` 门面再导出。

use std::sync::atomic::{AtomicUsize, Ordering};

use rust_decimal::Decimal;

use crate::context::ContextHandle;
use crate::engine::core::PendingEnginePlans;
use crate::engine::strategy_handler::StrategyCallback;
use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
use crate::model::{AssetType, Instrument, Order, OrderSide};

/// 测试用 A 股标的（T+1、100 股一手、0.01 最小变动）。
pub fn stock_for_test(symbol: &str) -> Instrument {
    Instrument {
        core: InstrumentCore {
            symbol: symbol.to_string(),
            asset_type: AssetType::Stock,
            market: None,
            board: None,
            multiplier: Decimal::ONE,
            margin_ratio: Decimal::ONE,
            tick_size: Decimal::new(1, 2),
            lot_size: Decimal::from(100),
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

/// 最小纯 Rust 策略: 收到首根 bar 时市价买入 100 股, 并记录收到的 bar 数。
#[derive(Default)]
pub struct BuyOnFirstBar {
    bars: AtomicUsize,
}

impl BuyOnFirstBar {
    /// 已收到的 bar 数量。
    pub fn bars_seen(&self) -> usize {
        self.bars.load(Ordering::Relaxed)
    }
}

impl crate::engine::strategy_handler::StrategyHandler for BuyOnFirstBar {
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
        callback: StrategyCallback<'_>,
        ctx: &ContextHandle,
    ) -> crate::error::Result<Option<PendingEnginePlans>> {
        if let StrategyCallback::Bar(bar) = callback {
            let n = self.bars.fetch_add(1, Ordering::Relaxed);
            if n == 0 {
                let mut order = Order::market_order(
                    "native-1",
                    &bar.symbol,
                    OrderSide::Buy,
                    Decimal::from(100),
                    bar.timestamp,
                );
                let mut guard = ctx.lock().expect("strategy context 锁被污染");
                order.owner_strategy_id = guard.strategy_id.clone();
                guard.submit_order(order);
            }
        }
        Ok(None)
    }
}
