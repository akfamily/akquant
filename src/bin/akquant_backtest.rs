//! 不依赖 Python 的独立回测二进制。
//!
//! 用法: `akquant_backtest <canonical.parquet> [symbol]`
//!
//! 读入规范 parquet（`timestamp` 纳秒 UTC + `open/high/low/close/volume` + 可选
//! `symbol`），注册标的（缺省 `A`），用示例策略 [`BuyOnFirstBar`] 跑一遍回测并
//! 打印摘要。通过 `akquant::native` 门面调用核心，不链接 libpython。

use std::sync::Arc;

use akquant::native::{BuyOnFirstBar, Engine, Feed, StrategyHandle};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("用法: akquant_backtest <canonical.parquet> [symbol]")?;
    let symbol = args.next().unwrap_or_else(|| "A".to_string());

    let feed = Feed::from_parquet(&path, None, None)?;
    let mut engine = Engine::new();
    engine.register_instrument(akquant::native::stock_for_test(&symbol));
    engine.set_feed(feed);

    let strategy: StrategyHandle = Arc::new(BuyOnFirstBar::default());
    let summary = engine.run_with_strategy(&strategy, false)?;
    println!("{summary}");
    Ok(())
}
