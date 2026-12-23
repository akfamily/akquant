# Chapter 4: Event-Driven Backtesting Principles

This chapter is currently maintained in Chinese first.

- Chinese chapter: [第 4 章：事件驱动回测原理 (Event-Driven Architecture)](../../zh/textbook/04_backtest_engine.md)
- Fill mode note: `fill_policy=<FillMode>` (one of `CurrentClose()`, `NextOpen()`, `NextClose()`, `NextAverage()`, `NextHighLowMid()`) is now the recommended public style.
- Configuration layering note (highest to lowest): order-level > strategy-map level (`strategy_*`) > run-level > market defaults.
- Commission layering note: `commission_policy` is now the recommended run-level entry for `percent`, `fixed`, and `per_unit`; legacy `commission_rate` remains as a percent-only shorthand.
- T+1 scope note: `default_sellable_after_days` is the run-level global default, not a per-strategy layered setting; per-instrument rules use `InstrumentConfig.sellable_after_days` (0 = T+0, 1 = T+1). Priority: explicit instrument setting > `run_backtest(default_sellable_after_days=...)` > market/asset-class default (STOCK/FUND in the CN market (explicit `market="CN"`, `.SH`/`.SZ`/`.BJ` suffix, or China-timezone fallback) are T+1; everything else is T+0). One backtest can mix T+0 and T+1 instruments, and `SimpleMarket` and `ChinaMarket` share the same freeze/unfreeze settlement.
- Time ordering note:
  - The event loop orders and advances time in UTC.
  - Structured fields such as `event_time_iso`, `bar.timestamp_iso`, and `trade.timestamp_iso` are intentionally UTC ISO 8601 strings.
  - Local timezone conversion is a display concern, handled by helpers like `self.now`, `self.to_local_time(...)`, and `self.format_time(...)`.
  - In short: UTC keeps the engine correct; local time keeps the output readable.
- Bar timestamp note: a bar is stamped at the end of its interval and carries `interval_start`; ticks aggregated with `freq=` are bucketed right-closed `(S, E]` and stamped at `E` (a tick at exactly 09:31:00 belongs to the 09:30-09:31 bar). Live aggregation also uses end stamps and `flush_due` emits an overdue bar 2 seconds after its end, except the closing bar: ticks within `day_close_delay − 5` seconds after the close are merged into it and it is emitted 2 seconds after that window ends (with the default 60 seconds, ticks up to 15:00:55 count and the bar is emitted at 15:00:57); a backtest whose data stops mid-interval does not flush the last partial bar.
- Textbook home: [Chinese textbook index](../../zh/textbook/index.md)
- Practice links:
  - Primary example: [examples/textbook/ch04_comparison.py](https://github.com/akfamily/akquant/blob/main/examples/textbook/ch04_comparison.py)
  - Extended example: [examples/25_streaming_backtest_demo.py](https://github.com/akfamily/akquant/blob/main/examples/25_streaming_backtest_demo.py)
  - Functional twin example: [examples/textbook/ch04_comparison_functional.py](https://github.com/akfamily/akquant/blob/main/examples/textbook/ch04_comparison_functional.py)
  - Guide: [Data Guide](../guide/data.md)
