#![cfg(not(feature = "python"))]

use std::sync::{Arc, Mutex};

use akquant::model::{Bar, BarExtra};
use akquant::native::{ContextHandle, Engine, Order, StrategyCallback, StrategyHandler, StrategyHandle};
use rust_decimal::Decimal;

#[derive(Default)]
struct BuyOnFirstBar {
    bars: Mutex<usize>,
}

impl StrategyHandler for BuyOnFirstBar {
    fn on_start(&self, _ctx: &ContextHandle) -> akquant::native::Result<()> {
        Ok(())
    }
    fn history_depth(&self) -> Option<usize> {
        None
    }
    fn handles_window_bars(&self) -> akquant::native::Result<bool> {
        Ok(false)
    }
    fn invoke(
        &self,
        callback: StrategyCallback<'_>,
        ctx: &ContextHandle,
    ) -> akquant::native::Result<Option<akquant::native::PendingEnginePlans>> {
        if let StrategyCallback::Bar(bar) = callback {
            let mut n = self.bars.lock().expect("bars 锁被污染");
            *n += 1;
            if *n == 1 {
                let order = Order::market_order(
                    "native-1",
                    &bar.symbol,
                    akquant::model::OrderSide::Buy,
                    Decimal::from(100),
                    bar.timestamp,
                );
                ctx.lock().expect("ctx 锁被污染").submit_order(order);
            }
        }
        Ok(None)
    }
}

#[test]
fn native_backtest_without_python_runs_to_completion() {
    let mut engine = Engine::new();
    engine.register_instrument(akquant::native::stock_for_test("A"));
    let mut feed = akquant::native::Feed::default();
    let day0 = 1_704_160_800_000_000_000_i64;
    let day_ns = 86_400_000_000_000_i64;
    for (i, px) in [Decimal::from(10), Decimal::from(11), Decimal::from(12)]
        .into_iter()
        .enumerate()
    {
        feed.add_bar(Bar {
            timestamp: day0 + i as i64 * day_ns,
            symbol: "A".to_string(),
            open: px,
            high: px,
            low: px,
            close: px,
            volume: Decimal::from(100000),
            extra: BarExtra::default(),
            freq: None,
            interval_start: None,
        })
        .expect("add_bar 失败");
    }
    engine.set_feed(feed);
    let strategy = Arc::new(BuyOnFirstBar::default());
    let handle: StrategyHandle = strategy.clone();
    let summary = engine.run_with_strategy(&handle, false).expect("回测失败");
    assert_eq!(*strategy.bars.lock().expect("bars 锁被污染"), 3);
    assert!(summary.contains("Total Trades: 1"), "{summary}");
}

#[test]
fn native_backtest_reads_parquet_feed() {
    let fixture = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/native_bars.parquet");
    let feed = akquant::native::Feed::from_parquet(fixture, None, None).expect("读取 parquet 失败");
    let mut engine = Engine::new();
    engine.register_instrument(akquant::native::stock_for_test("A"));
    engine.set_feed(feed);
    let strategy = Arc::new(BuyOnFirstBar::default());
    let handle: StrategyHandle = strategy.clone();
    let summary = engine.run_with_strategy(&handle, false).expect("回测失败");
    assert_eq!(*strategy.bars.lock().expect("bars 锁被污染"), 3);
    assert!(summary.contains("Total Trades: 1"), "{summary}");
}
