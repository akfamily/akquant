# API Reference

This API documentation covers the core classes and methods of AKQuant.

Quick links:

*   [run_live broker selection and connection settings](#live-broker-options)
*   [run_live broker-live semantics](#live-broker-semantics)
*   [run_live live history preload](#live-preload-history)
*   [run_live live timezone, sessions and post-close grace](#live-timezone-sessions)
*   [SessionResolver trading-session resolver](#akquant-session-resolver)

## 1. High-Level API

### `akquant.run_backtest`

The most commonly used backtest entry function, encapsulating the initialization and configuration process of the engine.

```python
def run_backtest(
    data: Optional[BacktestDataInput] = None,
    freq: Optional[str] = None,
    strategy: Union[Type[Strategy], Strategy, Callable[[Any, Bar], None], None] = None,
    strategy_source: Optional[Union[str, bytes, os.PathLike[str]]] = None,
    strategy_loader: Optional[str] = None,
    strategy_loader_options: Optional[Dict[str, Any]] = None,
    symbols: Optional[Union[str, List[str], Tuple[str, ...], set[str]]] = None,
    initial_cash: Optional[float] = None,
    commission_policy: Optional[CommissionPolicy] = None,
    commission_rate: Optional[float] = None,
    stamp_tax_rate: Optional[float] = None,
    stamp_tax_schedule: Optional[Sequence[Tuple[Any, float]]] = None,
    transfer_fee_rate: Optional[float] = None,
    min_commission: Optional[float] = None,
    slippage: SlippageInput = None,
    volume_limit_pct: Optional[float] = None,
    timezone: Optional[str] = None,
    sessions: Optional[SessionsArg] = None,
    trading_calendar: Optional[Iterable[Any]] = None,
    default_sellable_after_days: Optional[int] = None,
    initialize: Optional[Callable[[Any], None]] = None,
    on_start: Optional[Callable[[Any], None]] = None,
    on_resume: Optional[Callable[[Any], None]] = None,
    on_train_signal: Optional[Callable[[Any], None]] = None,
    on_stop: Optional[Callable[[Any], None]] = None,
    on_tick: Optional[Callable[[Any, Any], None]] = None,
    on_order: Optional[Callable[[Any, Any], None]] = None,
    on_trade: Optional[Callable[[Any, Any], None]] = None,
    on_reject: Optional[Callable[[Any, Any], None]] = None,
    on_before_trading: Optional[Callable[[Any, Any, int], None]] = None,
    on_after_trading: Optional[Callable[[Any, Any, int], None]] = None,
    on_cross_section: Optional[Callable[[Any, Any, int], None]] = None,
    on_portfolio_update: Optional[Callable[[Any, Dict[str, Any]], None]] = None,
    on_error: Optional[Callable[[Any, Exception, str, Any], None]] = None,
    on_expiry: Optional[Callable[[Any, Dict[str, Any]], None]] = None,
    on_pre_open: Optional[Callable[[Any, Dict[str, Any]], None]] = None,
    on_timer: Optional[Callable[[Any, str], None]] = None,
    on_bars: Optional[Callable[[Any, Any], None]] = None,
    context: Optional[Dict[str, Any]] = None,
    history_depth: Optional[int] = None,
    warmup_period: int = 0,
    lot_size: Union[int, Dict[str, int], None] = None,
    show_progress: Optional[bool] = None,
    start_time: Optional[Union[str, Any]] = None,
    end_time: Optional[Union[str, Any]] = None,
    catalog_path: Optional[str] = None,
    config: Optional[BacktestConfig] = None,
    custom_matchers: Optional[Dict[AssetType, Any]] = None,
    risk_config: Optional[Union[Dict[str, Any], RiskConfig]] = None,
    strategy_runtime_config: Optional[Union[StrategyRuntimeConfig, Dict[str, Any]]] = None,
    runtime_config_override: bool = True,
    strategy_id: Optional[str] = None,
    strategies_by_slot: Optional[Dict[str, Union[Type[Strategy], Strategy, Callable[[Any, Bar], None]]]] = None,
    indicators: Optional[Sequence[Union[Type[Indicator], Indicator]]] = None,
    strategy_max_order_value: Optional[Dict[str, float]] = None,
    strategy_max_order_size: Optional[Dict[str, float]] = None,
    strategy_max_position_size: Optional[Dict[str, float]] = None,
    strategy_max_daily_loss: Optional[Dict[str, float]] = None,
    strategy_max_drawdown: Optional[Dict[str, float]] = None,
    strategy_reduce_only_after_risk: Optional[Dict[str, bool]] = None,
    strategy_risk_cooldown_bars: Optional[Dict[str, int]] = None,
    strategy_priority: Optional[Dict[str, int]] = None,
    strategy_risk_budget: Optional[Dict[str, float]] = None,
    strategy_fill_policy: Optional[Dict[str, FillMode]] = None,
    strategy_slippage: Optional[Dict[str, SlippageInput]] = None,
    strategy_commission: Optional[Dict[str, CommissionPolicy]] = None,
    portfolio_risk_budget: Optional[float] = None,
    risk_budget_mode: str = "order_notional",
    risk_budget_reset_daily: bool = False,
    analyzer_plugins: Optional[Sequence[AnalyzerPlugin]] = None,
    on_event: Optional[Callable[[BacktestStreamEvent], None]] = None,
    indicator_recorder: Optional[IndicatorSink] = None,
    broker_profile: Optional[Union[str, BrokerProfile]] = None,
    fill_policy: Optional[FillMode] = None,
    strict_strategy_params: bool = True,
    simulate_ticks: bool = False,
    zero_volume_orders: Literal["reject", "keep_intraday"] = "reject",
    run_info: Optional[Mapping[str, Any]] = None,
    pre_trade_checks: Optional[Sequence[PreTradeCheck]] = None,
    market_rules: Optional[MarketRulesConfig] = None,
    window_preload: Optional[Union[Mapping[str, Any], Callable[[List[str], str, int], Any]]] = None,
    stop_flag: Optional[StopFlag] = None,
    **kwargs: Any,
) -> BacktestResult
```

**Key Parameters:**

*   `data`: Backtest data. Supports a single DataFrame, a `{symbol: DataFrame}` dictionary, `List[Bar]`, `DataFeed`, or any object implementing `DataFeedAdapter.load(request)`. Date-only data (local midnight) is rewritten to the trading day's close only for DataFrame and Bar-list input; a `DataFeed` keeps its timestamps, and `freq` only sets `self.freq` for it without filling period-based bar intervals (calendar periods included): when period-based intervals are needed pass a DataFrame or a list of Bars instead, or give `interval_start` when building `Bar`s / `add_arrays(interval_starts=...)`. The one automatic step is the recognition described under `freq` below: daily bars in a `DataFeed` stamped at a time of day such as 15:00 and carrying no interval also get a "timestamp − 24h" interval, and bars with their own interval are left untouched. Call `feed.sort()` after loading a self-built `DataFeed`; if it is not in time order, `run_backtest` sorts it and logs a warning once (`feed.is_sorted()` lets you check).
*   `strategy`: Strategy class or instance. Also supports passing an `on_bar` function (functional style).
*   `strategy_source` / `strategy_loader` / `strategy_loader_options`: Dynamic strategy loading entry points. When `strategy=None`, the framework can build the strategy from source, a path, or a custom loader.
*   `initialize` / `on_start` / `on_resume` / `on_stop`: Functional-strategy lifecycle callbacks for initialization, start, resume, and stop stages.
*   `on_tick` / `on_order` / `on_trade` / `on_reject` / `on_before_trading` / `on_after_trading` / `on_cross_section` / `on_bars` / `on_portfolio_update` / `on_error` / `on_expiry` / `on_pre_open` / `on_timer` / `on_train_signal`: Functional event callbacks. `on_expiry(ctx, event)` fires only after the engine actually executes expiry settlement/removal; `on_pre_open(ctx, event)` fires 1ns before the trading day's first session segment starts (before the 09:15 opening call auction for A-shares) and suits "pre-open decision, current open fill". For the full timing of the trading-day hooks see [`akquant.Strategy`](#akquantstrategy) below.
*   `symbols`: Symbol or list of symbols. Defaults to `None` (**not passed explicitly**): whatever symbols show up in the data are treated as the ones to run ("data is subscription"), and behavior is identical to before this parameter existed. **Passing it explicitly** — even a value that only lists symbols already present in the data — changes the semantics to "run only these symbols": symbols outside the whitelist are filtered out up front, never enter the engine, and never participate in matching or statistics (backtest results on multi-symbol input can therefore change). Passing an explicit empty collection raises an error rather than degrading to "no filtering". The whitelist is actually the union of `symbols` ∪ `config.instruments` ∪ the symbols already subscribed via `self.subscribe()` during `__init__`; once `symbols` is passed explicitly, calling `subscribe()` on a symbol outside the whitelist inside `on_start` raises `ValueError` (see the `on_start` notes in the "Strategy Lifecycle" section of the [Strategy Guide](../guide/strategy.md)). This validation only applies to backtests: live trading (`run_live`) never ships a whitelist, so `subscribe()` is unconstrained there.
    *   **Special case for `run_from_checkpoint`**: the third term of the whitelist union isn't limited to the `subscribe()` calls made during this call's own `__init__` — a warm-started strategy instance carries `_subscriptions` **restored from the pickled snapshot** (i.e. every subscription accumulated during the previous run, including ones added inside `on_start`), and those are folded into the whitelist too. In other words, if stage one's strategy subscribed to a symbol, stage two's whitelist still includes that symbol as long as stage two passes `symbols` — even if stage two never calls `subscribe()` on it again. This is part of the warm start's overall "carry over previous state" semantics, and is **not** fully symmetric with the "`__init__`-stage subscriptions" rule that feeds `run_backtest`'s whitelist; don't assume `run_from_checkpoint`'s effective filtering matches what `run_backtest`'s whitelist rule would predict.
    *   **Migration note (legacy `symbols="BENCHMARK"` usage)**: before this change, the signature default for `symbol`/`symbols` was literally the string `"BENCHMARK"` (some warm-start examples in this repo used to pass it explicitly, too). After the upgrade, any explicitly passed value is always treated as a real filter — it is no longer equivalent to "not passed" — and different data shapes now fail in **opposite** directions: with `List[Bar]` / `DataFeed` input, since no symbol in the data literally equals `"BENCHMARK"`, the whitelist admits nothing and the backtest runs empty (with just one WARNING and otherwise silent); with `DataFrame` / `Dict[str, DataFrame]` input, `"BENCHMARK"` instead short-circuits the existing pre-filter check and disables filtering entirely. The fix is simple: **remove** the explicit `symbols="BENCHMARK"` (omit the parameter) rather than migrating it to some other literal.
*   `initial_cash`: Initial cash. If omitted, it falls back to `StrategyConfig.initial_cash`, whose default is `100000.0`.
*   `commission_policy`: Run-level default commission policy. Supported modes:
    *   `{"type": "percent", "value": 0.0003}`: commission as a percentage of turnover.
    *   `{"type": "fixed", "value": 3.0}`: a fixed amount charged on each fill.
    *   `{"type": "per_unit", "value": 0.01}`: charged linearly by filled quantity, i.e. `fill_quantity * 0.01`.
    *   When explicitly provided, it takes precedence over `commission_rate`; `commission_rate` remains as a backward-compatible shorthand for percent mode.
*   **Fee scope**: `commission_policy` / `commission_rate` / `transfer_fee_rate` / `min_commission` apply to both stocks and funds (ETFs). Stocks, funds, futures and options use ChinaMarket by default, where `stamp_tax_rate` is charged on stock sells only and funds pay no stamp tax; only Crypto/Forex (SimpleMarket) share one fee schedule across all assets. Without `CNFuturesRules`, the global `commission_policy` applies to futures as-is (`percent` of turnover / `fixed` per fill / `per_unit` per lot in CNY); options fees are configured separately (`market_rules=MarketRulesConfig(rule_tables=(CNOptionsRules(...),))`). Use `InstrumentConfig.commission_rate` and related fields for per-instrument fees.
*   `stamp_tax_schedule`: Stamp tax schedule `[(effective_date, rate), ...]`, default `None`. Each fill uses the last entry whose effective date is not later than its trade date (the date in the backtest timezone); trades before the first entry use the first entry. Effective dates may be `"YYYY-MM-DD"` strings, `date` or `pd.Timestamp`, in any order. For A-shares use `aq.CN_STOCK_STAMP_TAX_SCHEDULE` (0.1% from 2008-09-19, 0.05% from 2023-08-28, sell side only); the three A-share `broker_profile` templates carry it by default. Precedence: explicit schedule > explicit `stamp_tax_rate` (fixed for the whole run, no lookup) > the template's schedule; passing both `stamp_tax_rate` and `stamp_tax_schedule` raises an error. With a schedule in force the strategy's `self.stamp_tax_rate` is the latest entry. `InstrumentConfig.stamp_tax_rate` remains a fixed per-instrument rate. `run_from_checkpoint` keeps the schedule stored in the checkpoint unless a new one is passed.
*   Legacy price-basis parameter: Removed.
*   Legacy timer-temporal parameter: Removed.
*   `fill_policy`: A `FillMode` object expressing unified fill semantics. One of five named modes:
    *   `NextOpen()`: fill at the next bar's open (default; no look-ahead).
    *   `NextClose()`: fill at the next bar's close.
    *   `NextAverage()`: fill at the next bar's OHLC4 average.
    *   `NextHighLowMid()`: fill at the next bar's HL2 (high-low) midpoint.
    *   `CurrentClose()`: fill at the current bar's close. Pass `CurrentClose(timer_fill_timing="deferred")` to defer timer-triggered fills to the next event (default `"immediate"`).
    *   The old dict form (`{"price_basis": ..., "bar_offset": ..., "temporal": ...}`) and `make_fill_policy(...)` are removed and now raise `TypeError`.
*   `legacy_execution_policy_compat` (via `**kwargs`): Removed.
*   Migration hint: legacy execution parameters and the `fill_policy` dict are no longer accepted; pass a `FillMode` object.
*   `simulate_ticks`: When the backtest data has bars only, split every bar into four simulated ticks (open, the two extremes, close) to drive `on_tick`. Default `False`. Orders placed in `on_tick` are matched by simulated ticks: market orders fill on that tick at its price; a resting limit order fills at its limit price when crossed, a stop order at the price of the tick that triggers it. Orders placed in `on_bar` / `on_timer` are still matched by bars, with the same results as when the switch is off. Cannot be combined with real tick data, and is for backtests only; `run_from_checkpoint` does not accept it. See "Backtesting `on_tick` with Bars Only" in the [Strategy Guide](../guide/strategy.md#simulate-ticks).
*   `zero_volume_orders`: What happens to an order that fills on the next bar when that bar has zero volume for its symbol, default `"reject"` (treated as a suspension). With `"keep_intraday"` the order stays working within the trading day it was created on and is matched on the next bar that has volume — use it for minute data where individual minutes have no trades; a custom matcher that returns `None` on the zero-volume bar is called again on the next bar. If the first bar of the next trading day still has zero volume the order is rejected, so a suspension on daily bars is still rejected. An order that never sees a bar with volume that day follows its time in force: `TimeInForce.Day` expires at the close, GTC (the default) carries over to the next trading day. A time slice with no data at all for the symbol rejects the order under both values. The value is stored in checkpoints and re-applied by `run_from_checkpoint`; a value passed on resume takes precedence.
*   `window_preload`: Warm up `subscribe_bars("1d" / "1w" / "1mon")` windows from ready-made daily bars, default `None`. Written as `{"1d": daily_data}`, where the data is a DataFrame (long table with a symbol column; without one, `symbols` must name exactly one symbol), `{symbol: DataFrame}` or `List[Bar]`; the only accepted key is `"1d"`. Daily bars before the first base bar are written to the daily window history and aggregated into weekly and monthly windows, and drive `self.I(..., freq=)` indicators; daily bars not earlier than the first base bar are dropped, and the weekly and monthly windows still forming at the seam are continued by base bars. No callbacks, no matching, no base-interval history. A function `f(symbols, freq, count)` is also accepted for on-demand fetching: it is called once, and only when a strategy subscribes to those windows (`freq` is always `"1d"`, `count` is the suggested number of daily bars), and returns the daily bars before the base data; exceptions it raises propagate. See "Warming up daily, weekly and monthly windows from daily bars" in [Multi-Timeframe Strategies](../advanced/multi_timeframe_feed_api.md).
*   `run_info`: Run information, default `None` (the strategy sees an empty mapping). Passed by the caller and read by the strategy through the read-only property `self.run_info`; it hands information about "this run" to the strategy — for example, a host that starts the run can put in the identity of whoever is running it, and the strategy decides for itself whether to run (see "Run Information" in the [Strategy Guide](../guide/strategy.md#run-info)). The framework does not interpret the keys.
    *   Keys must be strings; values may only be `str` / `int` / `float` / `bool` / `None` (the built-in types themselves, not their subclasses or NumPy scalars) and `list` / `tuple` / `dict` built from them. Other types raise `TypeError`, NaN and infinity raise `ValueError`, both before any data is loaded. This keeps it picklable for grid-search workers and JSON-serialisable.
    *   The strategy sees a deep copy and the whole structure is read-only: nested dicts cannot be changed either, lists become `tuple`s, and `self.run_info = ...` raises `AttributeError`. Later changes to the caller's own dict do not reach the strategy.
    *   Available from `on_start` on; in a strategy class's `__init__` the strategy has not been handed to the engine yet and sees an empty mapping. Function-style strategies use `ctx.run_info`, also inside `initialize`. The main strategy, every `strategies_by_slot` slot and every `indicators` script see the same mapping.
    *   Independent of `context`: `context` sets each key as a writable strategy attribute and is meant for strategy parameters; `run_info` is read-only and lives in its own namespace. `context` cannot contain a `run_info` key (raises `AttributeError`), and a strategy class (including mixins it inherits from) cannot define its own `run_info` (raises `TypeError` at class definition).
    *   Not checkpointed: `save_checkpoint` does not store it, and `run_from_checkpoint` uses the value passed to that call — an empty mapping when none is passed.
*   `pre_trade_checks`: Pre-trade checks, default `None` (no checks; behaviour is exactly the same as not passing it). A sequence of callables, each of the form `check(order, strategy)`: return `None` to let the order through, return a string to reject it. Applies to every strategy of the run (including each `strategies_by_slot` slot) and runs before the strategy-level limits and the built-in risk rules. A non-callable element raises `TypeError` before any data is loaded. See [Pre-Trade Checks](#pre-trade-checks) for usage, how a rejection shows up, and which orders are not checked.
*   `stop_flag`: Programmatic stop flag (`aq.StopFlag`), default `None`. Once passed, any thread can call its `set()` and the engine ends the run before the next timestamp slice, through the normal wind-down path (flushing trailing windows, firing `on_stop`); the return value is the result up to the stop point and no exception is raised. A flag stops only the single run it was passed to, so create a fresh one per run. This is what the parameter-optimization `timeout` uses to actually stop a timed-out combination instead of leaving a thread running.
*   `strict_strategy_params`: Whether to strictly validate strategy constructor parameters (default `True`).
*   `**kwargs`: A few engine options are read from it (`multiplier`, `margin_ratio`, `tick_size`, `asset_type`, `instruments`, ...); everything else is treated as a strategy parameter. With a strategy class it must be a declared parameter field; a strategy instance or a functional strategy accepts no other arguments. Unrecognized arguments raise `TypeError` when `strict_strategy_params=True`, and are ignored with a warning when it is `False`. Instrument configs do not go here: use `config=BacktestConfig(instruments_config=...)`.
    *   Raises immediately if unsupported constructor parameters are provided.
    *   Recommended to keep enabled to avoid silent parameter mismatch and distorted backtest results.
*   `freq`: Data frequency, default `None`. When `data` is a list containing `Tick`, it is the tick aggregation period (whole minutes only, e.g. `"1min"`): ticks are aggregated into bars and `on_bar` fires as well. Bar data (DataFrame, `List[Bar]`, catalog) may pass it too, to declare the bar period and fill each bar's interval start (`interval_start = timestamp − period`); write it as "positive integer + unit" with unit `min` / `h` / `d` (or `day`), e.g. `"1min"`, `"5min"`, `"1h"`, `"1d"`. Weekly, monthly, quarterly and yearly bars are written `"1w"`, `"1mon"`, `"1q"`, `"1y"` (units `w` / `mon` / `q` / `y`; the full words `week` / `month` / `quarter` / `year` are accepted too, case-insensitive, with an optional multiple such as `"2w"`; month is never `m` / `M`, which would clash with minutes). These periods have no fixed length, so each bar's interval runs from the timestamp of the previous bar of the same symbol to its own timestamp; the first bar of a symbol uses a nominal length (week 7 days, month 31, quarter 92, year 366), and a missing bar (e.g. a whole week suspended) simply makes the next interval longer. With these forms, weekly and monthly bars stamped at 15:00 are matched in the continuous session (market orders fill at the next bar's open, resting orders are compared with the high and low, `is_market_open()` is true, `simulate_ticks` generates four simulated ticks per bar); without `freq` the engine likewise fills a "timestamp − 24h" interval for such bars (continuous session, matching identical to an explicit period) and logs a warning once. When the base data is weekly, monthly, quarterly or yearly, window periods via `subscribe_bars` / `I(freq=...)` are not supported (an error is raised). On `run_from_checkpoint`, the interval of the first resumed bar of a symbol starts at the last bar before the checkpoint only if the resumed data includes that bar; otherwise it falls back to the nominal length. Date-only daily bars (local midnight) need no `freq`: they are rewritten to the trading day's close automatically. Daily bars stamped at a non-midnight time of day such as 15:00 need no `freq` either: the engine recognizes them and fills a "timestamp − 24h" interval, so matching is identical to `freq="1d"` and a warning is logged once; data it cannot recognize (a single row, rows at local midnight or at intraday times mixed in) is still matched in the session of that time (15:00 is classified by "1ns before the timestamp", i.e. 14:59:59.999…, as the closing call auction) and orders are queued to the next bar. The strategy's `self.freq` is this value.
*   `sessions`: Symbol prefix → session template name or custom session table (`"default"` is the global default), default `None`. When omitted, China time zones use per-asset defaults (stocks/funds `CN_STOCK`, futures `CN_FUTURES_DAY`, options `CN_OPTION`, other assets `ALWAYS_OPEN`); other time zones trade continuously all day (`ALWAYS_OPEN`). List the templates with `aq.SessionResolver.templates()`. A custom table is a sequence of `(start, end, session[, anchor])` segments, e.g. `[("21:00", "02:30", "continuous"), ("09:00", "15:00", "continuous")]`; anything outside the segments is closed, segments with `start >= "18:00"` anchor to the previous trading day (night session) unless a 4th item `"prev"` / `"day"` says otherwise, and keys match by the longest symbol prefix. Full rules in [Chapter 7](../textbook/07_futures.md).
*   `trading_calendar`: List of trading days (`date` / string / `Timestamp`), default `None`. When omitted: China time zones use the built-in exchange calendar (the holiday schedule of the Chinese stock and futures exchanges, updated with each release; see `SessionResolver.builtin_calendar_range()` for its coverage), so holidays are not trading days; backtests additionally treat every date that has data as a trading day. For dates beyond the built-in coverage, and for custom session tables outside China time zones, backtests follow the data (a weekday on which no symbol has data is not a trading day), while live mode infers trading days from weekdays and warns once. `ALWAYS_OPEN` counts every day. When a calendar is given it takes precedence, and data timestamps outside the range it covers raise `ValueError`.
*   `default_sellable_after_days`: Run-level default T+N rule (0 = T+0, 1 = T+1). Applies only to STOCK/FUND that do not set `InstrumentConfig.sellable_after_days` explicitly; when omitted, STOCK/FUND in the CN market (explicit `market="CN"`, `.SH`/`.SZ`/`.BJ` suffix, or China-timezone fallback) default to T+1, while HK/US/OTHER and futures/options default to T+0. It is only a default and does not change the market model (stocks/funds/futures/options use ChinaMarket by default; Crypto/Forex use SimpleMarket).
*   `slippage`: Global slippage (Default `None`, i.e. no slippage). Must be an explicit policy dict, e.g. `{"type": "percent", "value": 0.0001}` for 1bp (0.01%) percent slippage, `{"type": "fixed", "value": 0.2}` for a fixed price offset, or `{"type": "ticks", "value": 1}` for one minimum price increment (converted with each filled instrument's own `tick_size`, so a portfolio mixing stocks and ETFs works without a shared `tick_size`). Slippage applies per fill: buys pay more, sells receive less, so a round trip costs twice the setting. The slipped price is not rounded to `tick_size`; a sell price never drops below one `tick_size` (or below the base price if that is already lower), so slippage larger than the price cannot produce a zero or negative fill. Bare numbers (including `0`) are no longer accepted and raise `TypeError`. To disable slippage, including overriding a `broker_profile` template, pass `{"type": "zero"}`; omitting it or passing `None` means no override (the template's slippage applies if a `broker_profile` is set, otherwise there is no slippage).
*   `volume_limit_pct`: Max participation rate, default `None` (unlimited, same as 0). With 0.25 a single bar fills at most 25% of its volume, and **that cap is shared by all orders for the symbol on the same bar** (both sides, all strategy slots): orders draw it down in matching order (sells first, then buys, each in submission order), and once it is used up the rest wait for later bars. The capped quantity is rounded down to whole lots; if that is less than one lot the bar fills nothing and the order stays open. An order whose remaining quantity is at most what is left of the cap still fills in one piece (this may be an odd lot, e.g. selling the last 50 shares). A `FOK` order that cannot fill in full on the bar fills nothing and is cancelled; an `IOC` order fills what it can and the remainder is cancelled at once (final status `Cancelled`, with `filled_quantity` showing the filled part). **Bar volume must use the same unit as order quantity**: AKShare's Eastmoney `stock_zh_a_hist_em` reports volume in lots (100 shares), multiply by 100 before enabling the limit; the Sina `stock_zh_a_hist_sina` already reports shares. The limit applies to bar matching only; tick-driven matching is not subject to it. For instruments with fractional quantities (crypto, forex), set `lot_size` (default 1), otherwise the capped quantity is floored to whole units.
*   `warmup_period`: Strategy warmup period. Specifies the length of historical data (number of Bars) to preload for indicator calculation.
*   `start_time` / `end_time`: Backtest start/end time. Naive strings or `Timestamp` values are interpreted in the current `timezone` before being converted to UTC for filtering.
    *   **`start_time` is the evaluation start**: `on_bar`, matching, the equity curve and all performance statistics begin there. What happens to earlier data depends on `history_depth`: when it is greater than 0 the earlier bars are kept and only fill the history buffer and indicators (`get_history` and `I()` have values on the first `on_bar`), without calling `on_bar`, matching or recording equity; when it is 0 they are dropped.
    *   When you feed extra bars to warm up rolling indicators, declare the evaluation start with `start_time` and the number of bars to keep with `history_depth`. Feeding extra data without `start_time` puts the flat warm-up days into the equity curve and dilutes annualised return and volatility.
*   `catalog_path`: When `data` is omitted, load data from this directory using `ParquetDataCatalog` rules.
*   `config`: `BacktestConfig` object for centralized configuration.
*   `custom_matchers`: Custom matchers keyed by `AssetType`. A matcher implements `match(order, event, instrument, bar_index)`: returning a `Trade` means a fill, returning `None` means no fill this time. The engine updates the order's filled quantity, average fill price and status from the returned trade, so the matcher does not need to modify the order; after a partial fill the order stays working (`PartiallyFilled`) and is passed to `match` again later. A trade whose order id, symbol or side does not match the order, or whose quantity is not positive or exceeds the order's remaining quantity, is ignored (nothing is booked and the order is unchanged) and an error is logged. Commission is recomputed by the engine from the fee settings when the fill is booked; the `commission` set on the `Trade` is not used.
*   `risk_config`: Risk configuration. Supports dict (e.g., `{"max_position_pct": 0.1}`) or `RiskConfig` object. Overrides fields in `config.strategy_config.risk` if both are provided.
*   `strategy_runtime_config` / `runtime_config_override`: Runtime behavior injection and conflict-resolution controls. Accepts `StrategyRuntimeConfig` or `dict`.
*   `strategy_id`: Primary strategy ownership id. Default `_default`.
*   `strategies_by_slot`: Optional multi-strategy mapping. Keys are slot ids and values are strategy class/instance/functional callback used by slot-iterative execution.
*   `indicators`: Optional list of indicator scripts (`aq.Indicator` subclasses or instances). Each becomes its own slot keyed by its class-line `id` (default: snake_case class name). A key colliding with `strategy_id` or an existing slot raises `ValueError`; a non-`aq.Indicator` item raises `TypeError`. `run_live(indicators=...)` behaves the same. See [`akquant.Indicator`](#akquant-indicator).
*   `strategy_max_order_size` / `strategy_max_order_value` / `strategy_max_position_size`: Optional strategy-level risk maps keyed by strategy id.
*   `strategy_max_daily_loss` / `strategy_max_drawdown`: Optional strategy-level stop maps keyed by strategy id.
*   `strategy_reduce_only_after_risk` / `strategy_risk_cooldown_bars`: Optional post-risk behavior maps keyed by strategy id.
*   `strategy_priority` / `strategy_risk_budget` / `portfolio_risk_budget`: Optional scheduling/budget controls.
*   `strategy_fill_policy`: Optional strategy-level default `FillMode` map keyed by strategy id.
    Resolution order at submit time: order-level `fill_mode` > `strategy_fill_policy[strategy_id]` > run-level `fill_policy`.
*   `strategy_slippage`: Optional strategy-level default slippage map keyed by strategy id.
    Resolution order at submit time: order-level `slippage` > `strategy_slippage[strategy_id]` > run-level `slippage`.
*   `strategy_commission`: Optional strategy-level default commission map keyed by strategy id.
    Resolution order at submit time: order-level `commission` > `strategy_commission[strategy_id]` > run-level commission model.
*   `commission` / `strategy_commission` use the same `CommissionPolicy` payload as run-level `commission_policy`:

```python
{"type": "percent" | "fixed" | "per_unit", "value": non_negative_number}
```

    *   `percent`: percentage of turnover.
    *   `fixed`: fixed amount per fill.
    *   `per_unit`: linear by filled quantity, suitable for per-share / per-lot / per-unit fee models; for futures the quantity unit is lots, so `per_unit` means a fixed CNY amount per lot.
*   Configuration layers (recommended mental model):
    1) order-level (`buy/sell/submit_order` args);
    2) strategy-map level (`strategy_*`, keyed by `strategy_id/slot`);
    3) run-level (`run_backtest` args);
    4) market defaults (built-in market-model defaults).
*   T+1 scope note: `default_sellable_after_days` is the run-level global default; per-instrument rules use `InstrumentConfig.sellable_after_days` (0 = T+0, 1 = T+1). Priority: explicit instrument setting > `run_backtest(default_sellable_after_days=...)` > market/asset-class default (STOCK/FUND in the CN market (explicit `market="CN"`, `.SH`/`.SZ`/`.BJ` suffix, or China-timezone fallback) are T+1; everything else is T+0). It is still not a per-`strategy_id` layered setting. The parsed per-instrument rules are reported in `resolved_config["instrument_rules"]` with their source (structure: see the [Runtime Config Guide](../advanced/runtime_config.md)).
*   `risk_budget_mode` / `risk_budget_reset_daily`: Risk budget accounting mode and reset policy.
*   `analyzer_plugins`: Optional analyzer plugin list. Plugins receive `on_start/on_bar/on_trade/on_finish` callbacks and final outputs are stored in `result.analyzer_outputs`.
*   `on_event`: Optional stream callback. When omitted, an internal no-op callback keeps legacy blocking return semantics; when provided, runtime events are emitted.
*   `broker_profile`: Optional broker cost/execution template for quick defaults (fees/slippage/minimum commission/lot size); explicit arguments take precedence (for slippage too: to override the template's slippage you must pass an explicit `slippage={"type": "zero"}` or another policy dict; omitting it or passing `None` leaves the template's slippage in effect). Built-in names: `cn_stock_standard`, `cn_stock_t1_low_fee`, `cn_stock_sim_high_slippage`; a `BrokerProfile(...)` object is also accepted. Templates carry no market rules (T+1 is resolved by market/asset class) and dict templates are no longer accepted (passing a dict raises `TypeError`).
*   `market_rules`: run-level `MarketRulesConfig` (`enforce_tick_size` / `enforce_lot_size` / `enforce_price_limit` / `price_limit_mode` / `price_limit_missing` / `limit_up_key` / `limit_down_key` / `slippage_price_bounds` / `auction_zero_volume` / `state_provider` / `state_provider_strict` / `state_provider_execution_check` / `rule_tables` / `price_limit_table`); see `akquant.MarketRulesConfig` below and the [Runtime Config Guide](../advanced/runtime_config.md).

**Recommended fill_policy examples (primary path):**

```python
# Next bar close fill
result = aq.run_backtest(
    data=data,
    strategy=MyStrategy,
    symbols="000001",
    fill_policy=aq.NextClose(),
)

# Current-close price, deferring timer-triggered fills to the next event
result = aq.run_backtest(
    data=data,
    strategy=MyStrategy,
    symbols="000001",
    fill_policy=aq.CurrentClose(timer_fill_timing="deferred"),
)
```

**Execution semantics quick map:**

| Scenario | `fill_policy` |
| :--- | :--- |
| Next-open style fill | `aq.NextOpen()` |
| Current-close style fill | `aq.CurrentClose()` |
| Next-bar close fill | `aq.NextClose()` |
| Next-bar OHLC average fill | `aq.NextAverage()` |
| Next-bar HL2 fill | `aq.NextHighLowMid()` |

Notes:
* `NextOpen`, `NextAverage`, and `NextHighLowMid` always fill on the next bar; there is no current-bar variant.
* `NextClose()` fills at the next bar's close; `CurrentClose()` fills at the current bar's close.
* `timer_fill_timing` is meaningful only for `CurrentClose`: it controls whether an `on_timer`-triggered fill happens in the same cycle (`"immediate"`, default) or defers to the next event (`"deferred"`). It has no effect on plain bar orders.
* Order-level fills use the `fill_mode=` argument on `buy`/`sell`; run-level fills use the `fill_policy=` argument on `run_backtest`.

### `akquant.run_grid_search`

Grid-search entry for batch backtesting and metric-based parameter ranking.

```python
def run_grid_search(
    strategy: Type[Strategy],
    param_grid: Mapping[str, Sequence[Any]],
    data: Any = None,
    max_workers: Optional[int] = None,
    sort_by: Union[str, List[str]] = "sharpe_ratio",
    ascending: Union[bool, List[bool]] = False,
    return_df: bool = True,
    warmup_calc: Optional[Any] = None,
    constraint: Optional[Any] = None,
    result_filter: Optional[Any] = None,
    timeout: Optional[float] = None,
    max_tasks_per_child: Optional[int] = None,
    db_path: Optional[str] = None,
    forward_worker_logs: bool = False,
    raise_on_all_failed: bool = True,
    run_info: Optional[Mapping[str, Any]] = None,
    **kwargs: Any,
) -> Union[pd.DataFrame, List[OptimizationResult]]
```

**Key parameter notes:**

*   `forward_worker_logs`: Whether to forward worker-process strategy logs to the main process during parallel optimization.
    *   `False`: throughput-first; worker logs may be invisible in main-process output.
    *   `True`: enables log aggregation for debugging.
*   `strict_strategy_params`: Passed via `**kwargs` into `run_backtest` (defaulted to `True` inside `run_grid_search`).
    *   Enforces strict match between `param_grid` keys and strategy constructor parameters.
    *   Fails fast on mismatch to avoid silent fallback.
*   `run_info`: same as `run_backtest(run_info=)`. Validated before any task is dispatched; every parameter combination's backtest (including those in worker processes) receives the same mapping.

### `akquant.run_walk_forward`

Walk-forward entry. Executes rolling "in-sample optimization + out-of-sample validation" and concatenates OOS equity curves.

```python
def run_walk_forward(
    strategy: Type[Strategy],
    param_grid: Mapping[str, Sequence[Any]],
    data: pd.DataFrame,
    train_period: int,
    test_period: int,
    metric: Union[str, List[str]] = "sharpe_ratio",
    ascending: Union[bool, List[bool]] = False,
    initial_cash: float = 100_000.0,
    warmup_period: int = 0,
    warmup_calc: Optional[Any] = None,
    constraint: Optional[Any] = None,
    result_filter: Optional[Any] = None,
    compounding: bool = False,
    timeout: Optional[float] = None,
    max_tasks_per_child: Optional[int] = None,
    run_info: Optional[Mapping[str, Any]] = None,
    **kwargs: Any,
) -> pd.DataFrame
```

**Key parameter notes:**

*   `**kwargs` are forwarded to both `run_grid_search` (in-sample optimization) and `run_backtest` (out-of-sample validation).
*   Therefore, `forward_worker_logs` controls worker-log forwarding during in-sample parallel optimization.
*   `strict_strategy_params` stays effective across optimization and validation phases (strict by default).
*   `run_info`: same as `run_backtest(run_info=)`; both the in-sample grid search and the out-of-sample backtests receive the same mapping.

### `akquant.run_from_checkpoint`

Resume a backtest from snapshot state and continue execution.

```python
def run_from_checkpoint(
    checkpoint_path: str,
    data: Optional[BacktestDataInput] = None,
    show_progress: bool = True,
    symbols: Optional[Union[str, List[str], Tuple[str, ...], set[str]]] = None,
    commission_policy: Optional[CommissionPolicy] = None,
    strategy_runtime_config: Optional[Union[StrategyRuntimeConfig, Dict[str, Any]]] = None,
    runtime_config_override: bool = True,
    strategy_id: Optional[str] = None,
    strategies_by_slot: Optional[Dict[str, Union[Type[Strategy], Strategy, Callable[[Any, Bar], None]]]] = None,
    strategy_max_order_value: Optional[Dict[str, float]] = None,
    strategy_max_order_size: Optional[Dict[str, float]] = None,
    strategy_max_position_size: Optional[Dict[str, float]] = None,
    strategy_max_daily_loss: Optional[Dict[str, float]] = None,
    strategy_max_drawdown: Optional[Dict[str, float]] = None,
    strategy_reduce_only_after_risk: Optional[Dict[str, bool]] = None,
    strategy_risk_cooldown_bars: Optional[Dict[str, int]] = None,
    strategy_priority: Optional[Dict[str, int]] = None,
    strategy_risk_budget: Optional[Dict[str, float]] = None,
    strategy_fill_policy: Optional[Dict[str, FillMode]] = None,
    strategy_slippage: Optional[Dict[str, SlippageInput]] = None,
    strategy_commission: Optional[Dict[str, CommissionPolicy]] = None,
    portfolio_risk_budget: Optional[float] = None,
    risk_budget_mode: str = "order_notional",
    risk_budget_reset_daily: bool = False,
    on_event: Optional[Callable[[BacktestStreamEvent], None]] = None,
    indicator_recorder: Optional[IndicatorSink] = None,
    config: Optional[BacktestConfig] = None,
    market_rules: Optional[MarketRulesConfig] = None,
    broker_profile: Optional[Union[str, BrokerProfile]] = None,
    sessions: Optional[SessionsArg] = None,
    trading_calendar: Optional[Iterable[Any]] = None,
    run_info: Optional[Mapping[str, Any]] = None,
    pre_trade_checks: Optional[Sequence[PreTradeCheck]] = None,
    stop_flag: Optional[StopFlag] = None,
    **kwargs: Any,
) -> BacktestResult
```

`run_from_checkpoint` uses the same strategy-slot, strategy-level risk, and strategy-level execution defaults as `run_backtest`.
For these fields, priority is:

1. explicit function arguments
2. `config.strategy_config`
3. restored/default values

`sessions` / `trading_calendar` mean the same as in `run_backtest`. The checkpoint stores both, so a resumed run that omits them keeps the stored configuration; values that are passed and differ from the checkpoint win, with a warning.

`run_from_checkpoint` does not accept `simulate_ticks`: simulated ticks do not support checkpoint resume. Passing the parameter (whether true or false), or resuming a checkpoint taken from a `simulate_ticks=True` backtest, raises `ValueError`.

`run_info` means the same as in `run_backtest`, but the checkpoint does not store it: a resumed run uses the value passed to this call, and the strategy sees an empty mapping when none is passed — never the value from the run before the checkpoint.

`market_rules` / `broker_profile` priority: explicit argument > `config.market_rules` / `config.broker_profile` > resolved configuration stored in the checkpoint > rule tables/defaults. The checkpoint schema is now v3 (`CHECKPOINT_SCHEMA_VERSION = 3`): snapshots write `schema_version`, `instrument_specs`, `market_rules` and `broker_profile`, and engine state bytes carry an `AKQS` magic + u32 little-endian schema version header; v2-or-earlier (or headerless) checkpoints are rejected with `ValueError` — read them with the old version or rerun the backtest to regenerate. `save_checkpoint(engine, strategy, path, config=result)` requires `config=result` (or a `resolved_config` dict containing `instrument_rules`) and raises `ValueError` otherwise.

`pre_trade_checks` ([Pre-Trade Checks](#pre-trade-checks)) means the same as in `run_backtest` and is not stored in the checkpoint either: pass it again when resuming; without it the resumed segment has no checks.

**DataFeedAdapter Usage (Multi-Timeframe):**

```python
import akquant as aq

base = aq.CSVFeedAdapter(path_template="/data/{symbol}.csv")

feed_15m = base.resample(freq="15min", emit_partial=False)  # engine window aggregation, same as subscribe_bars
feed_replay = base.replay(
    freq="1h",
    align="session",            # session (engine windows) | global (pandas wall clock)
    emit_partial=False,
    session_windows=[("09:30", "11:30"), ("13:00", "15:00")],  # session only
)

result = aq.run_backtest(
    data=feed_replay,
    strategy=MyStrategy,
    symbols="000001",
    show_progress=False,
)
```

*   `resample` and `align="session"` use the engine window aggregator (same implementation as `subscribe_bars`): intraday windows are split by trading day and trading block, day/week/month windows by trading day; `freq` accepts `Nmin`/`Nh`/`1d`/`1w`/`1mon` (also `1D`/`1W`/`1ME`) and is fixed to right-closed, right-labelled windows; `session_windows` overrides the session table.
*   `align="global"`: Aggregate on the pandas wall clock in the request timezone without trading-day/session partitioning; accepts any pandas frequency and `label`/`closed`, and rejects session-related options.
*   Parameter recommendation: always use `symbols`. `run_backtest`/`run_from_checkpoint` no longer accept `symbol`.
*   Migration status: `symbol` has been removed from `run_backtest`/`run_from_checkpoint`; migrate all calls to `symbols`.

**Compatibility & Migration Notes:**

*   Prefer migrating realtime UI/logging/alerting to `run_backtest(..., on_event=...)`.
*   Stream use cases are unified under `run_backtest(..., on_event=...)`.
*   Legacy execution policy compatibility gate has been removed.
*   Legacy execution parameters and `legacy_execution_policy_compat` are no longer accepted.
*   Use `fill_policy` for all public execution configuration.
*   Since Phase 5, runtime rollback flags are removed; use release-level rollback when needed.

**Phase-5 Migration FAQ:**

*   Is `run_backtest` renamed? No, the public entry name stays unchanged.
*   Can `run_backtest` still be called without `on_event`? Yes, and result-return semantics stay the same.
*   How do we roll back in production? Use release-level rollback; `_engine_mode` runtime fallback is removed.
*   Can we still use `symbol`? No. Migrate to `symbols`.

### `akquant.merge_results`

```python
def merge_results(
    *results: BacktestResult,
    drop_expired_instruments: bool = True,
    dedupe_boundary: bool = True,
) -> MergedResult
```

Merges multiple `BacktestResult` segments produced by staged
`run_from_checkpoint` runs into one time-ordered `MergedResult`, exposing the
same read-only views as `BacktestResult` (`equity_curve` / `cash_curve` /
`margin_curve` / `orders_df` / `trades_df` / `executions_df` / `positions_df` /
`daily_returns` / `to_quantstats`).

**Behavior:**

*   Curves and order/trade/execution/position frames are concatenated by
    timestamp; `dedupe_boundary=True` drops overlapping boundary timestamps
    (same-ts keeps the later segment, matching the engine upsert semantics).
*   Segments must be **time-increasing and non-overlapping** (gaps allowed);
    overlapping segments raise `ValueError`.
*   `drop_expired_instruments=True` removes position rows for instruments past
    their snapshot `expiry_date`, preventing asset blow-up over long ranges.

**Metrics are a core subset:** `MergedResult.metrics` / `metrics_df` only
recompute metrics unambiguously derivable from the merged equity curve + trades
(`total_return_pct` / `max_drawdown` / `sharpe_ratio` / `sortino_ratio` /
`calmar_ratio` / `volatility` / `annualized_return` / `win_rate` /
`profit_factor` / `end_market_value`, matching the single-run definitions). Fields that
depend on engine-internal state are not provided and raise `AttributeError`; read
the full 60-field metrics from a single-run `BacktestResult`.

### Stream Parameters & Events (`run_backtest`)

**Key Parameters:**

*   `on_event`: Optional stream callback receiving `BacktestStreamEvent`; if omitted, an internal no-op callback is used.
*   `stream_progress_interval`: Sampling interval for `progress` events (positive int).
*   `stream_equity_interval`: Sampling interval for `equity` events (positive int).
*   `stream_batch_size`: Flush threshold for buffered events (positive int).
*   `stream_max_buffer`: Maximum buffered events (positive int).
*   `stream_error_mode`: Callback exception handling policy.
    *   `"continue"`: Continue backtest on callback errors and report summary in
        final `finished` event.
    *   `"fail_fast"`: Stop immediately and raise once callback throws.
*   `stream_mode`: Stream mode.
    *   `"observability"`: observability-oriented mode with sampling and non-critical dropping under backpressure.
    *   `"audit"`: audit-oriented mode with sampling disabled and blocking backpressure for non-critical events.
*   `strategy_id` (forwarded via `**kwargs`): Tags trading events and results with strategy ownership. Default is `_default`.

**Event Schema (`BacktestStreamEvent`):**

*   `run_id`: Stream run id.
*   `seq`: Monotonic event sequence.
*   `ts`: Event timestamp in nanoseconds.
*   `event_type`: Event type.
*   `symbol`: Related symbol (nullable for some events).
*   `level`: Event level (e.g., `info`, `warn`, `error`).
*   `payload`: Event payload as string key-value map.

**Common `event_type` values:**

*   Lifecycle: `started`, `finished`
*   Sampling: `progress`, `equity`
*   Trading: `order`, `trade`, `risk`, `expiry`
*   Runtime exceptions: `error`
*   Market data: `tick`
*   User messages: `user_event` (emitted by `Strategy.notify`, see `notify` under [`akquant.Strategy`](#akquantstrategy); the `payload` carries `key`, `text`, `data` and `owner_strategy_id`, and the top-level `level` is `info` / `warn` / `error`). To consume it, `akquant.to_user_message(event)` normalizes the event into the same envelope the rest of the stream uses (`channel="user"`, `type="event"`, message body under `message`, `data` already decoded) and returns `None` for any other event; `akquant.is_user_stream_event(event)` only answers yes/no.

**Common trading payload fields (`order`/`trade`/`risk`/`expiry`):**

*   `owner_strategy_id`: Strategy ownership id (default `_default`).
*   `order_id`: Order id (`order`/`trade`/`risk`).
*   `symbol`: Symbol (`order`/`risk`).
*   `status`: Order status (`order`).
*   `filled_qty`: Filled quantity (`order`).
*   `trade_id`: Trade id (`trade`).
*   `price`: Fill price (`trade`).
*   `quantity`: Fill quantity (`trade`).
*   `reason`: Risk rejection reason (`risk`).
*   `expiry_date`: Expiry date in `YYYYMMDD` form (`expiry`).
*   `quantity_before`: Position quantity before expiry settlement (`expiry`).
*   `quantity_closed`: Quantity closed by expiry settlement (`expiry`).
*   `cash_flow`: Cash flow generated by expiry settlement (`expiry`).
*   `settlement_type`: Expiry settlement mode such as `cash`, `settlement_price`, or `force_close`; `physical` for option physical delivery (`expiry`).
*   `settlement_price`: Effective settlement price when available (`expiry`).
*   `delivery_symbol` / `delivery_quantity` / `delivery_price`: Underlying symbol, signed quantity (in underlying contract units) and strike price of an option physical delivery (`expiry`; only for in-the-money delivery with `settlement_type="physical"`).
*   The streamed `expiry` payload has no `fee` field; the option exercise fee is only in the `on_expiry` event dict (`fee`).

**Common `finished.payload` fields:**

*   `status`: `completed` or `failed`
*   `processed_events`: Number of processed events
*   `total_trades`: Number of trades
*   `callback_error_count`: Total callback errors
*   `dropped_event_count`: Total number of events dropped under backpressure
*   `dropped_event_count_by_type`: Dropped count grouped by event type (`event=count` comma-separated)
*   `stream_mode`: Effective stream mode (`observability` or `audit`)
*   `sampling_enabled`: Whether sampling is enabled (`true`/`false`)
*   `backpressure_policy`: Backpressure policy (`drop_non_critical` or `block`)
*   `last_callback_error`: Latest callback error message (when present)
*   `reason`: Failure reason (when present)

### `akquant.BacktestConfig`

Data class for centralized backtest configuration.

```python
@dataclass
class BacktestConfig:
    strategy_config: StrategyConfig
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    instruments: Optional[List[str]] = None
    instruments_config: Optional[Union[List[InstrumentConfig], Dict[str, InstrumentConfig]]] = None
    market_rules: Optional[MarketRulesConfig] = None
    broker_profile: Optional[Union[str, BrokerProfile]] = None
    benchmark: Optional[str] = None
    timezone: str = "Asia/Shanghai"
    show_progress: bool = True
    history_depth: int = 0

    # Analysis & Bootstrap
    bootstrap_samples: int = 1000
    bootstrap_sample_size: Optional[int] = None
    analysis_config: Optional[Dict[str, Any]] = None
```

### `akquant.StrategyConfig`

Configuration at the strategy level, including capital, fees, and risk.

```python
@dataclass
class StrategyConfig:
    initial_cash: float = 100000.0
    commission_rate: float = 0.0
    commission_policy: Optional[Dict[str, Any]] = None
    stamp_tax_rate: float = 0.0
    transfer_fee_rate: float = 0.0
    min_commission: float = 0.0

    # Execution
    enable_fractional_shares: bool = False
    round_fill_price: bool = False
    slippage: Optional[Dict[str, Any]] = None
    volume_limit_pct: float = 0.0
    exit_on_last_bar: bool = True

    # Position Sizing
    max_long_positions: Optional[int] = None
    max_short_positions: Optional[int] = None

    risk: Optional[RiskConfig] = None

    # Multi-strategy topology & strategy-level controls
    strategy_id: Optional[str] = None
    strategies_by_slot: Optional[Dict[str, Any]] = None
    strategy_source: Optional[str] = None
    strategy_loader: Optional[str] = None
    strategy_loader_options: Optional[Dict[str, Any]] = None
    strategy_max_order_value: Optional[Dict[str, float]] = None
    strategy_max_order_size: Optional[Dict[str, float]] = None
    strategy_max_position_size: Optional[Dict[str, float]] = None
    strategy_max_daily_loss: Optional[Dict[str, float]] = None
    strategy_max_drawdown: Optional[Dict[str, float]] = None
    strategy_reduce_only_after_risk: Optional[Dict[str, bool]] = None
    strategy_risk_cooldown_bars: Optional[Dict[str, int]] = None
    strategy_priority: Optional[Dict[str, int]] = None
    strategy_risk_budget: Optional[Dict[str, float]] = None
    strategy_fill_policy: Optional[Dict[str, Dict[str, Any]]] = None
    strategy_slippage: Optional[Dict[str, Dict[str, Any]]] = None
    strategy_commission: Optional[Dict[str, Dict[str, Any]]] = None
    portfolio_risk_budget: Optional[float] = None
```

### `akquant.InstrumentConfig`

A data class used to configure the properties of a single instrument.

```python
@dataclass
class InstrumentConfig:
    symbol: str
    asset_type: Any = UNSET   # "STOCK"/"FUTURES"/"FUND"/"OPTION" or preset "ETF_OPTION"/"CONVERTIBLE_BOND"
    multiplier: Any = UNSET
    margin_ratio: Any = UNSET
    tick_size: Any = UNSET
    lot_size: Any = UNSET
    min_quantity: Any = UNSET
    quantity_step: Any = UNSET

    # Costs & Execution (Asset Specific; override global rates; options unaffected under ChinaMarket)
    commission_rate: Any = UNSET
    min_commission: Any = UNSET
    stamp_tax_rate: Any = UNSET
    transfer_fee_rate: Any = UNSET
    slippage: Any = UNSET
    volume_limit_pct: Any = UNSET   # per-instrument volume limit ratio (0 = no limit); overrides StrategyConfig.volume_limit_pct
    round_fill_price: Any = UNSET   # whether to round the slippage-adjusted fill price to tick_size against the order; overrides StrategyConfig.round_fill_price

    # Option specific
    option_type: Optional[InstrumentOptionTypeInput] = None
    strike_price: Optional[float] = None
    expiry_date: Optional[Union[int, date, datetime]] = None
    underlying_symbol: Optional[str] = None
    option_margin_model: Optional[InstrumentOptionMarginModelInput] = None
    implied_volatility: Optional[float] = None
    reference_volatility: Optional[float] = None
    settlement_type: Optional[InstrumentSettlementTypeInput] = None
    settlement_price: Optional[float] = None  # options: underlying settlement price on expiry day
    sellable_after_days: Any = UNSET
    market: Any = UNSET
    board: Any = UNSET
    price_limit_pct: Any = UNSET
    enforce_tick_size: Any = UNSET
    enforce_lot_size: Any = UNSET
    enforce_price_limit: Any = UNSET
    static_attrs: Dict[str, Union[str, int, float, bool]] = field(default_factory=dict)

    # Filled by __post_init__, not constructor arguments
    product_preset: Optional[str]      # preset name before expansion, None if unused
```

`InstrumentConfig` is a **pure override object**: every optional field defaults to `UNSET` (`akquant.rules.UNSET`), construction validates only explicitly passed values, and product presets plus framework defaults are expanded at resolution time by `InstrumentRuleResolver` (`product_preset` records the preset name; there is no `defaulted_fields` any more).

`sellable_after_days` declares the number of trading days after a buy before shares become sellable: `0` for T+0 (sellable the same day), `1` for T+1 (sellable on the next trading day); only these two values are allowed. Setting `1` on `FUTURES` / `OPTION` raises `ValueError` when constructing `InstrumentConfig` (setting `0` is allowed); `STOCK` / `FUND` support T+1. When omitted (`None`), the run-level default applies (`run_backtest(default_sellable_after_days=...)` > market/asset-class default: STOCK/FUND in the CN market (explicit `market="CN"`, `.SH`/`.SZ`/`.BJ` suffix, or China-timezone fallback) are T+1; HK/US/OTHER and futures/options are T+0). `market` is an optional market classification (`"CN"` / `"HK"` / `"US"` / `"OTHER"`) resolved as explicit `market` > symbol suffix > timezone fallback; it decides default trading rules and is not the same as an exchange. `board` is an optional board override with values `"main"` / `"star"` / `"chinext"` / `"bse"` / `"fund"` / `"bond"` / `"other"`; when omitted it is inferred from the A-share symbol prefix (e.g. `688`/`689` -> `star`, `300`/`301` -> `chinext`, `920` and 6-digit codes starting with 4/8 -> `bse`, `600`/`601`/`603`/`605`/`000`/`001`/`002`/`003` -> `main`). `price_limit_pct` overrides the daily price-limit ratio and must be in `[0, 1)` (e.g. `0.10` for the main board, `0.20` for STAR / ChiNext after registration reform); explicit `0` disables price limits for the instrument, and when omitted the effective-date board rule table is queried using the first trading day. Priority: explicit `price_limit_pct` > the day's `TradeState.price_limit_pct` > effective-date board rule table. `enforce_tick_size` / `enforce_lot_size` / `enforce_price_limit` are per-instrument validation switches: they are resolved into `trading.validation` and carried on the `Instrument` into the matching layer (backtest, resume and live paper all enforce them per instrument); the run-level `MarketRulesConfig.enforce_*` switches are upper bounds, so a per-instrument switch cannot turn validation back on when the global switch is off. Explicit `enforce_price_limit=False` also suppresses price-limit derivation, missing-column handling and matching-level interception. Futures validation priority: explicit `InstrumentConfig` > futures template / prefix `FuturesValidationRule` > `CNFuturesRules.enforce_*` table-level default > `True` (applies only to the tick/quantity switches `enforce_tick_size` / `enforce_lot_size`, not to `enforce_price_limit`). `trading.validation.price_limit` means "this instrument may gate on limit prices": an instrument with `price_limit_pct=None` (e.g. a fund with no built-in ratio) can still be gated by `limit_up` / `limit_down` columns in the data; only an explicit or day-state `price_limit_pct=0` disables interception. The audit's `trading.validation` records the resolved effective switches. `run_backtest` / `run_from_checkpoint` write the resolved rules to `resolved_config["instrument_rules"]` (per-instrument full spec: `identity` / `contract` / `trading` / `cost` / `execution` / `sources` / `rule_ids` / `rule_version` / `explicit_switches`; see the [Runtime Config Guide](../advanced/runtime_config.md)), and resume reuses them by default; strategies can read `self.get_instrument(symbol).sellable_after_days`. `SimpleMarket` and `ChinaMarket` share the same freeze/unfreeze settlement logic.

Product presets (explicitly passed fields always win):

| Field | `ETF_OPTION` | `CONVERTIBLE_BOND` |
|---|---|---|
| underlying asset_type | OPTION | FUND |
| multiplier | 10000 | 1 (price per bond) |
| tick_size | 0.0001 | 0.001 |
| lot_size | 1 | 10 |
| sellable_after_days | 0 | 0 |
| option_margin_model | CHINA_SINGLE_LEG | — |

Fund sub-type presets (all expand to `FUND`, `tick_size=0.001`, `lot_size=100`; convertible bonds use `lot_size=10`):

| Preset | Applies to | `sellable_after_days` |
|---|---|---|
| `STOCK_ETF` | Equity ETF / LOF | 1 |
| `BOND_ETF` / `GOLD_ETF` / `CROSS_BORDER_ETF` / `MONEY_ETF` | Bond / gold / cross-border / money-market ETF | 0 |
| `CONVERTIBLE_BOND` | China convertible bonds | 0 |

Generic `FUND` defaults to equity-ETF behaviour (T+1 in CN); use the matching preset or set `sellable_after_days=0` explicitly for bond, gold, cross-border and money-market ETFs.

`commission_rate` / `min_commission` / `stamp_tax_rate` / `transfer_fee_rate` override market rates per symbol in `run_backtest` and `run_from_checkpoint` (ChinaMarket: all four for stocks/funds, only `commission_rate` for futures; SimpleMarket: all four for every asset). Under ChinaMarket, options are charged per contract and unaffected by these fields; but with an explicit `use_china_market=False` (SimpleMarket), the overrides apply to options too, same as any other asset. `slippage` is honored during matching; resolution order: order-level `slippage=` > per-instrument `InstrumentConfig.slippage` > strategy-level `strategy_slippage` > global `StrategyConfig.slippage`; `run_from_checkpoint` resolves it the same way. On resume, rule priority is: explicit new config (`market_rules` / `broker_profile` / `config`) > checkpoint-saved rules (`instrument_specs`, `market_rules`, `broker_profile`) > rule tables/defaults; an explicitly passed new `broker_profile` overrides the saved template and re-resolves global fees/slippage/volume limit and per-instrument cost, while without re-passing config the saved per-instrument fee overrides and slippage are still re-dispatched to the engine; option per-contract fees (`CNOptionsRules`), futures prefix templates/fees/validation (`CNFuturesRules`) and per-instrument fee / slippage overrides are all re-applied from the checkpoint (`sessions` / `trading_calendar` are saved and reused when not passed). Known limitation: if the second phase call passes no `instruments` at all, an option re-registered from stage-one data keys is misclassified as STOCK. Checkpoint schema is v3; older checkpoints (v2 or earlier) raise `ValueError` on read, telling you to read them with an older version or regenerate them.

Option fees (`CNOptionsRules` in `MarketRulesConfig.rule_tables`, CNY per contract): `commission_per_contract=5.0` (renamed from `fee_per_contract`), `exchange_fee_per_contract=1.3`, `clearing_fee_per_contract=0.3`, `exercise_fee_per_contract=0.6` (ITM long only, reported in `ExpiryEvent.fee` and included in `total_commission`), `sell_open_exempt=True` (sell-to-open pays commission only). These defaults are the SSE/SZSE ETF-option schedule only; commodity futures options / index options (e.g. RB, MO, IO) use different rates — set them explicitly via `fee_by_symbol_prefix` (`OptionsFeeRule` entries). Any option instrument in a backtest selects ChinaMarket unless `CNOptionsRules(use_china_market=False)`; in the same backtest, futures keep the user's percent commission rate (a non-percent commission policy cannot be applied to ChinaMarket futures and falls back to the futures default rate, with a warning logged). Expiry settles in the end-of-day settlement at the close of the expiry day, using the expiry-day close; see the Chinese API reference and textbook chapter 8 for details.

Expiry settlement is recorded as a synthetic closing trade in `trades_df` (`order_tag="__expiry__"`, `order_id="expiry:<symbol>:<trading_date>"`); fill price is per-unit intrinsic value for options and the settlement price otherwise, and the fee is the exercise fee. Win rate and other trade metrics therefore include expiry closes, but that row's `mae`/`mfe` are always `0` (no price history is replayed for it). The synthetic trade does **not** appear in `orders_df` / `executions` — it isn't an order. For margin-account futures, `ExpiryEvent.cash_flow` is the realized close-out P&L (matching what is actually booked); cash-account futures, stocks, and options still book the gross expiry cash flow (`cash_flow - fee`).

Common enums (available directly from top-level `akquant`):

- `InstrumentAssetTypeEnum`: `STOCK` / `FUTURES` / `FUND` / `OPTION`
- `InstrumentOptionMarginModelEnum`: `RATIO` / `CHINA_SINGLE_LEG` / `US_BROKER_SINGLE_LEG` / `US_BROKER_SINGLE_LEG_VOL_ADJUSTED` (the short-option margin model. These four are the models built in today; inside the engine each model is a separate implementation registered by name, so adding another one does not change the results of the existing values)
- `InstrumentOptionTypeEnum`: `CALL` / `PUT`
- `InstrumentSettlementTypeEnum`: `CASH` / `SETTLEMENT_PRICE` / `FORCE_CLOSE` / `PHYSICAL` (`PHYSICAL` is options-only; cash settlement stays the default)

Example:

```python
conf = akquant.InstrumentConfig(
    symbol="IF2506",
    asset_type=akquant.InstrumentAssetTypeEnum.FUTURES,
    settlement_type=akquant.InstrumentSettlementTypeEnum.CASH,
)
```

### `akquant.InstrumentSnapshot`

Static instrument metadata snapshot available to strategies (injected by engine; usually accessed via `Strategy.get_instrument*` APIs).

```python
@dataclass(frozen=True)
class InstrumentSnapshot:
    symbol: str
    asset_type: Literal["STOCK", "FUTURES", "FUND", "OPTION"]
    multiplier: float
    margin_ratio: float
    tick_size: float
    lot_size: float
    option_margin_model: Optional[Literal["RATIO", "CHINA_SINGLE_LEG", "US_BROKER_SINGLE_LEG", "US_BROKER_SINGLE_LEG_VOL_ADJUSTED"]] = None
    option_type: Optional[Literal["CALL", "PUT"]] = None
    strike_price: Optional[float] = None
    expiry_date: Optional[int] = None  # YYYYMMDD
    underlying_symbol: Optional[str] = None
    implied_volatility: Optional[float] = None
    reference_volatility: Optional[float] = None
    settlement_type: Optional[Literal["CASH", "SETTLEMENT_PRICE", "FORCE_CLOSE", "PHYSICAL"]] = None
    settlement_price: Optional[float] = None
    static_attrs: Dict[str, Union[str, int, float, bool]] = field(default_factory=dict)
```

Notes:

*   `expiry_date` uses `int(YYYYMMDD)` semantics.
*   Snapshot data is available in `on_start`.
*   Prefer `get_instrument` / `get_instrument_config` / `get_instrument_field` in strategy code.
*   **Field coverage differs between backtest and live.** Backtest snapshots are populated from `InstrumentConfig` and carry every field. Live (`run_live`) only accepts `Instrument` objects, whose readable fields fill the snapshot: `symbol` / `asset_type` / `multiplier` / `margin_ratio` / `tick_size` / `lot_size` / `option_margin_model` / `option_type` / `strike_price` / `expiry_date` / `underlying_symbol` / `implied_volatility` / `reference_volatility`. `settlement_type` / `settlement_price` / `static_attrs` are still `None` (or empty) in live snapshots. Option strategies that depend on those three must pass them in via strategy params or `context`.

### `akquant.MarketRulesConfig`

Run-level market rules configuration (`run_backtest(market_rules=...)` / `BacktestConfig.market_rules` / `run_live` / `run_from_checkpoint`). It carries no per-instrument values, only switches, providers and rule-table entry points.

```python
@dataclass(frozen=True)
class MarketRulesConfig:
    enforce_tick_size: bool = True
    enforce_lot_size: bool = True
    enforce_price_limit: bool = True
    price_limit_mode: str = "strict"          # "strict" | "one_word"
    price_limit_missing: str = "warn"         # "allow" | "warn" | "error"
    limit_up_key: str = "limit_up"
    limit_down_key: str = "limit_down"
    slippage_price_bounds: str = "limit_only" # "limit_only" | "bar_hl"
    auction_zero_volume: str = "ignore_volume" # "ignore_volume" | "no_fill"
    state_provider: Any = None                # fn(symbol, timestamp) -> TradeState | None
    state_provider_strict: bool = False
    state_provider_execution_check: bool = False
    rule_tables: Tuple[Any, ...] = ()         # CNStockRules / CNFuturesRules / CNOptionsRules / custom
    price_limit_table: Any = CNStockPriceLimitTable()
```

Invalid enum values, an empty column name, a non-callable `state_provider`, or non-bool switches raise `ValueError` at construction. `rule_tables` is empty by default (no board-level quantity rules). With `auction_zero_volume="no_fill"`, a zero-volume bar inside an auction session does not match resting orders (orders stay open and follow their TIF); the default `"ignore_volume"` keeps the compatible behaviour of not applying the volume limit there. With `state_provider_execution_check=True`, backtest/resume calls `state_provider` once per bar at the execution event timestamp and skips matching on non-tradeable bars (pre-resolved into a timestamp table in backtests; live paper checks it per bar at match time). `policy_dict()` / `to_dict()` return the serializable policy (without `state_provider`); `from_policy_dict(payload, state_provider=..., rule_tables=...)` rebuilds it on resume.

### `akquant.BrokerProfile`

Broker/cost template (`broker_profile=BrokerProfile(...)` or a built-in template name) carrying cost and execution defaults only, never market rules.

```python
@dataclass(frozen=True)
class BrokerProfile:
    name: str
    commission_rate: Optional[float] = None
    stamp_tax_rate: Optional[float] = None
    transfer_fee_rate: Optional[float] = None
    stamp_tax_schedule: Tuple[Tuple[str, float], ...] = ()
    min_commission: Optional[float] = None
    slippage: Optional[Mapping[str, Any]] = None
    volume_limit_pct: Optional[float] = None
    lot_size: Optional[int] = None
```

Built-in templates: `cn_stock_standard`, `cn_stock_t1_low_fee`, `cn_stock_sim_high_slippage` (`BUILTIN_BROKER_PROFILES`). `broker_profile` no longer accepts dicts (raises `TypeError`); the old name `cn_stock_miniqmt` raises `ValueError` pointing to `cn_stock_standard`. `BrokerProfile.lot_size` currently only serves as the run-level `lot_size` fallback in backtests/resume for instruments without an explicit lot size (source `broker_profile`); live resolution uses `Instrument.lot_size`, and it is not dispatched to matching on its own. Live paper matching shares the same execution-parameter resolution as backtest and resume (`resolve_execution_params`): explicit `run_live(commission_rate=..., slippage=...)` arguments win, then an explicit `broker_profile` template, then `strategy_config`, and zero cost when none is given.

### `akquant.CNStockRules`

A-share board order-quantity rule table (no daily state), passed in `MarketRulesConfig.rule_tables`:

```python
@dataclass(frozen=True)
class CNStockRules:
    price_limit_table: CNStockPriceLimitTable = CNStockPriceLimitTable()
    overrides: Mapping[str, InstrumentRule] = {}
    version: str = "2026-12-24"

    def resolve_rule(self, symbol: str, timestamp: Any = None) -> Optional[InstrumentRule]: ...
```

Defaults: main board / ChiNext minimum 100 shares, step 100; STAR Market (`688`/`689`) minimum 200 shares, step 1; BSE (`920` and legacy codes starting with 4/8) minimum 100 shares, step 1. `overrides` overrides per symbol. `to_dict()` / `from_dict()` are used by checkpoints.

### `akquant.CNFuturesRules`

China futures rule table (prefix templates, fees and validation switches), passed in `MarketRulesConfig.rule_tables`:

```python
@dataclass(frozen=True)
class CNFuturesRules:
    instrument_templates_by_symbol_prefix: Tuple[FuturesInstrumentTemplate, ...] = ()
    fee_by_symbol_prefix: Tuple[FuturesFeeRule, ...] = ()
    validation_by_symbol_prefix: Tuple[FuturesValidationRule, ...] = ()
    enforce_tick_size: bool = True
    enforce_lot_size: bool = True
    use_china_futures_market: bool = True
    version: str = "2026-12-24"
```

Prefixes merge templates, fees and validation switches by longest match; duplicate prefixes within one list raise `ValueError`. When the run-level `MarketRulesConfig.enforce_*` is off, per-instrument/prefix switches cannot turn it back on.

- `FuturesInstrumentTemplate(symbol_prefix, multiplier=None, margin_ratio=None, tick_size=None, lot_size=None, commission_rate=None, commission_type=None, enforce_tick_size=None, enforce_lot_size=None)`: prefix template; numeric fields must be positive, `commission_rate >= 0`, `commission_type` defaults to `percent`, `symbol_prefix` is stripped/uppercased and must be non-empty.
- `FuturesFeeRule(symbol_prefix, commission_rate, commission_type="percent")`: per-prefix fee rule; `commission_type` is `percent` (share of turnover), `fixed` (fixed amount per fill) or `per_unit` (per unit; for futures one unit is one lot, i.e. CNY per lot).
- `FuturesValidationRule(symbol_prefix, enforce_tick_size=None, enforce_lot_size=None)`: at least one switch must be set.

### `akquant.CNOptionsRules`

China option fee table (CNY per contract), passed in `MarketRulesConfig.rule_tables`:

```python
@dataclass(frozen=True)
class CNOptionsRules:
    commission_per_contract: float = 5.0
    exchange_fee_per_contract: float = 1.3
    clearing_fee_per_contract: float = 0.3
    exercise_fee_per_contract: float = 0.6
    sell_open_exempt: bool = True
    fee_by_symbol_prefix: Tuple[OptionsFeeRule, ...] = ()
    use_china_market: bool = True
    version: str = "2026-12-24"

@dataclass(frozen=True)
class OptionsFeeRule:
    symbol_prefix: str
    commission_per_contract: float
    exchange_fee_per_contract: float = 1.3
    clearing_fee_per_contract: float = 0.3
    exercise_fee_per_contract: float = 0.6
    sell_open_exempt: bool = True
```

Prefixes override the global fees by longest match; duplicate prefixes raise `ValueError`, non-`OptionsFeeRule` items raise `TypeError`.

### `akquant.MarketRulesResolver`

Resolver combining `MarketRulesConfig`'s daily state and quantity rule tables (also exported from `akquant.rules`):

```python
class MarketRulesResolver:
    def __init__(self, market_rules: MarketRulesConfig) -> None: ...
    def resolve_trade_state(self, symbol: str, timestamp: Any = None) -> Optional[TradeState]: ...
    def resolve_rule(self, symbol: str, timestamp: Any = None) -> Optional[InstrumentRule]: ...
```

`resolve_trade_state` calls `state_provider` first, then asks each rule table's `resolve_trade_state` / `resolve_rule().trade_state`; with `state_provider_strict=True` a missing state means non-tradeable. `resolve_rule` returns the quantity rule merged with the day's trade state, or `None` when nothing matches.

### Removed legacy config classes (migration)

`ChinaStockConfig`, `ChinaFuturesConfig`, `ChinaFuturesInstrumentTemplateConfig`, `ChinaFuturesFeeConfig`, `ChinaFuturesValidationConfig`, `ChinaOptionsConfig` and `ChinaOptionsFeeConfig` have been removed; accessing them from `akquant` / `akquant.config` raises `TypeError` with a migration hint. `BacktestConfig.china_stock` / `china_futures` / `china_options` and the `board_rules` argument of `run_backtest` / `run_from_checkpoint` / `run_live` raise `TypeError` as well. `Strategy.board_rules`, `order_rules.CNStockBoardRules` and `order_rules.resolve_board_rules` are deleted outright with no compatibility alias (accessing them raises `AttributeError` / importing them raises `ImportError`). Migration map:

| Old | New |
|---|---|
| `ChinaStockConfig(...)` | `MarketRulesConfig(...)` |
| `ChinaFuturesConfig(...)` | `MarketRulesConfig(rule_tables=(CNFuturesRules(...),))` |
| `ChinaFuturesInstrumentTemplateConfig(...)` | `FuturesInstrumentTemplate(...)` |
| `ChinaFuturesFeeConfig(...)` | `FuturesFeeRule(...)` |
| `ChinaFuturesValidationConfig(...)` | `FuturesValidationRule(...)` |
| `ChinaOptionsConfig(...)` | `MarketRulesConfig(rule_tables=(CNOptionsRules(...),))` |
| `ChinaOptionsFeeConfig(...)` | `OptionsFeeRule(...)` |
| `board_rules="cn_stock"` | `MarketRulesConfig(rule_tables=(CNStockRules(),))` |
| `CNStockBoardRules(state_provider=fn, strict=True)` | `MarketRulesConfig(state_provider=fn, state_provider_strict=True)` |
| `broker_profile={...}` | `BrokerProfile(name=..., ...)` |

See section 15 of the [Runtime Config Guide](../advanced/runtime_config.md).

### Configuration System Explained

AKQuant provides a flexible configuration system that allows users to set backtest parameters in multiple ways.

#### 1. Hierarchy

Configuration objects are organized in a tree structure, with `BacktestConfig` as the top-level entry point:

```text
BacktestConfig (Simulation Scenario)
├── StrategyConfig (Strategy & Account)
│   ├── initial_cash
│   ├── commission_policy / commission_rate (Default commission)
│   ├── slippage (Default)
│   └── RiskConfig (Risk Rules)
│       ├── safety_margin
│       └── max_position_pct
└── InstrumentConfig (Asset Properties)
    ├── multiplier
    └── commission_rate (Asset-specific override)
```

#### 2. Priority

Parameter resolution in `run_backtest` follows this priority order (highest to lowest):

1.  **Explicit Arguments**:
    *   Parameters passed directly to `run_backtest` have the highest priority.
    *   Example: `run_backtest(start_time="2022-01-01")` overrides `config.start_time`.
2.  **Configuration Objects**:
    *   If explicit arguments are `None`, values are read from `config` (`BacktestConfig`).
    *   Multi-strategy fields can be centralized in `config.strategy_config`
        (`strategy_id`, `strategies_by_slot`, `strategy_max_*`, `strategy_priority`,
        `strategy_risk_budget`, `portfolio_risk_budget`).
3.  **Defaults**:
    *   If neither provides a value, system defaults are used.

#### 3. Risk Config Merging

The `risk_config` parameter has special handling logic designed to support a "Baseline + Override" pattern:

*   **Baseline**: First loads `config.strategy_config.risk` (if it exists).
*   **Override**: If `risk_config` parameter (dict or object) is provided, it overrides fields in the baseline configuration.
    *   This allows you to quickly adjust risk parameters for testing without modifying the main Config object, e.g., `run_backtest(..., risk_config={"max_position_pct": 0.5})`.

#### 4. Strategy Runtime Config Injection

`run_backtest` and `run_from_checkpoint` support `strategy_runtime_config`:

*   Accepted formats: `StrategyRuntimeConfig` or `dict`.
*   Purpose: Inject runtime behavior switches without modifying strategy class code.
*   Example: `run_backtest(..., strategy_runtime_config={"error_mode": "continue"})`.
*   Validation: Unknown keys and invalid values fail fast with field-level errors.
*   Conflict handling: `runtime_config_override=True` applies external config; `False` keeps strategy-side config.
*   The same conflict rules apply consistently to both `run_backtest` and `run_from_checkpoint`.
*   Conflict warnings are deduplicated per strategy instance for identical conflict payloads.
*   Priority rule: explicit `strategy_runtime_config` parameter has higher priority than forwarded config maps.
*   Troubleshooting quick lookup: see [Runtime Config Guide](../advanced/runtime_config.md).

```python
from akquant import StrategyRuntimeConfig, run_backtest

result = run_backtest(
    data=data,
    strategy=MyStrategy,
    strategy_runtime_config=StrategyRuntimeConfig(
        error_mode="continue",
        portfolio_update_eps=1.0,
    ),
)
```

#### 5. Best Practices

*   **Simple Scripts**: Use flat parameters of `run_backtest` directly (e.g., `initial_cash`, `start_time`).
*   **Production/Complex Strategies**: Build a complete `BacktestConfig` object for version control and reuse.
*   **UI-Driven Parameter Input**: Declare parameter fields inline on the strategy class (e.g. `fast_period = IntParam(10, ge=2, le=200)`, accessed at runtime via `self.params.fast_period`) and use `get_strategy_param_schema` / `validate_strategy_params` for frontend-backend parameter consistency.
*   **Parameter Tuning**: When using `run_grid_search`, modify the Config object or pass override parameters as needed.

### Logging API

AKQuant stays quiet by default when imported as a library; until explicitly configured, the `akquant` root logger only carries a `NullHandler`.

#### `akquant.LogConfig`

Advanced logging config object used by `configure_logging(...)`.

Core fields:

*   `level`: global fallback level.
*   `console`: whether to enable the console handler.
*   `console_level` / `file_level`: per-handler level overrides.
*   `console_format` / `file_format`: text formatter overrides.
*   `console_show_context` / `file_show_context`: whether human-readable output should append structured context.
*   `console_json` / `file_json`: whether the corresponding handler should emit JSON lines.
*   `filename`: target log file path.
*   `file_mode`: file open mode, default `a`.
*   `file_max_bytes` / `file_backup_count`: size-based rotation threshold and retention count.
*   `profile`: preset profile, one of `research`, `optimize`, or `live`.
*   `reset_handlers`: whether to reset AKQuant-managed handlers.
*   `propagate`: whether records should propagate to parent loggers.
*   `mask_sensitive`: redact sensitive fields (default `True`). Credential-class keys (`password`/`token`/`api_key`, …) are fully masked and account-class keys (`user_id`/`account`, …) keep only their last 4 chars. Masking runs at the handler layer, so a caller can never leak a secret by forgetting to mask it.
*   `order_audit_file`: path to a dedicated JSON file for live order auditing. When set, every order submit/update/fill/cancel/reject under `broker_live` is additionally written as a JSON line (the `akquant.audit.order` namespace) for later reconciliation and post-mortem.
*   `order_audit_level`: level for the audit file, default `INFO`.
*   `order_audit_max_bytes` / `order_audit_backup_count`: size-based rotation threshold and retention count for the audit file (default keeps 5 backups).
*   `language`: **console** audit message language, `"en"` (default) / `"zh"`. It only re-renders the console order-audit line; files and JSON stay the english canonical, and structured fields (`event`/`side`/`price`, …) never change — so grep/alerting/reconciliation never fork by language.

#### `akquant.configure_logging`

```python
def configure_logging(config: LogConfig) -> logging.Logger
```

Initializes or reconfigures the `akquant` logging system through a structured config.

Recommended example:

```python
import akquant

akquant.configure_logging(
    akquant.LogConfig(
        profile="live",
        level="INFO",
        console=True,
        console_json=False,
        filename="logs/live.log",
        file_level="DEBUG",
        file_json=True,
        file_max_bytes=10_000_000,
        file_backup_count=5,
    )
)
```

Behavior notes:

*   `profile` only fills unspecified fields; explicit config values always win.
*   `profile="optimize"` uses a process-aware default text format so worker output is easier to distinguish.
*   `profile="live"` is the natural place to enable structured context and/or JSON output.
*   Rust-side runtime warnings under `akquant.*` are also bridged into Python `logging` and restored into the same structured field model whenever possible.
*   For example, execution-path warnings such as insufficient-margin rejects, session-close expiry, unknown cancel requests, or same-slice `same-cycle` deferrals carry `phase="execution"` and may also include `symbol`, `order_id`, `strategy_id`, `slot`, and `event_time_iso`.

#### `akquant.register_logger`

```python
def register_logger(
    filename: Optional[str] = None,
    console: bool = True,
    level: str = "INFO",
) -> None
```

Compatibility helper for quickly enabling logging without exposing advanced fields. Internally this maps to `configure_logging(LogConfig(...))`.

#### `akquant.get_logger`

```python
def get_logger(name: Optional[str] = None) -> logging.Logger
```

Fetches a logger under the `akquant` namespace:

*   `get_logger()` -> `akquant`
*   `get_logger("strategy")` -> `akquant.strategy`
*   `get_logger("gateway.live")` -> `akquant.gateway.live`

#### `akquant.set_log_level`

```python
def set_log_level(level: Union[str, int]) -> None
```

Updates the current `akquant` root logger level.

#### Boundary Guidance

*   `self.log(...)` is the primary human-readable strategy logging path.
*   `run_backtest(..., on_event=...)` is the machine-consumable event stream and is better suited for realtime UI, alerting, and audit sinks.
*   Inside `on_order` / `on_trade` / `on_reject`, `self.log(...)` automatically carries structured fields such as `order_id` and `client_order_id`.
*   Rust execution/data warnings do not require manual user wiring; once an `akquant` logger handler is configured, they flow through the same text or JSON logging pipeline.

### `akquant.RiskConfig`

Configuration for risk management.

```python
@dataclass
class RiskConfig:
    active: bool = True
    check_cash: bool = True
    safety_margin: float = 0.0001
    max_order_size: Optional[float] = None
    max_order_value: Optional[float] = None
    max_position_size: Optional[float] = None
    restricted_list: Optional[List[str]] = None
    max_position_pct: Optional[float] = None
    sector_concentration: Optional[Union[float, tuple]] = None

    # Account Level Risk
    max_account_drawdown: Optional[float] = None
    max_daily_loss: Optional[float] = None
    stop_loss_threshold: Optional[float] = None
    account_mode: str = "cash"
    enable_short_sell: bool = False
    initial_margin_ratio: float = 1.0
    maintenance_margin_ratio: float = 0.3
    financing_rate_annual: float = 0.08
    borrow_rate_annual: float = 0.10
    allow_force_liquidation: bool = True
    liquidation_priority: str = "short_first"
    option_portfolio_margin: bool = False
```

## 2. Strategy Development (Strategy)

### `akquant.Strategy`

Strategy base class. Users should inherit from this class and override callback methods.

**Callback Methods:**

*   `on_start()`: Triggered when the strategy starts. Used for subscription (`subscribe`) and indicator registration.
*   `on_bar(bar: Bar)`: Triggered when a Bar closes.
*   `on_tick(tick: Tick)`: Triggered when a Tick arrives.
*   `on_forming_bar(bar: Bar)`: Triggered on every update of the forming (unclosed) bar in live sessions (server-side bars arrive about once per second). Display only: `self.current_bar` stays on the last closed bar; for base-period indicators with `intrabar` on (the default when omitted in `aq.Indicator`; write `intrabar=True` in `aq.Strategy`), `self.I(...)[0]` is the forming bar's provisional value (other indicators still read the last closed bar); and placing orders raises `RuntimeError`. Drawings made here are provisional and are rolled back automatically at bar close (per symbol in multi-symbol sessions), then `on_bar` draws the confirmed objects. Not triggered in backtests, `replay`, or history replay. See the [custom indicator guide](../guide/custom_indicator.md#realtime-values-intrabar-on-the-forming-window).
*   `on_order(order)`: Triggered when order state changes.
*   `on_trade(trade)`: Triggered when trade report arrives.
*   `on_reject(order)`: Triggered once when an order becomes `Rejected`. In live trading (`broker_live`), orders explicitly rejected by the broker are also reported through this callback — `buy()`/`sell()`/`order_target_*` **do not raise**. If the order's outcome is unknown because of a timeout or disconnect, the framework instead calls `on_error(error, "order_submit", request)` rather than faking a rejection.
*   `on_expiry(event: Dict[str, Any])`: Triggered after an `expiry_date` driven settlement/removal is actually executed. Portfolio state is already updated when the callback runs. See `examples/49_on_expiry_demo.py` for a runnable example.
*   `on_before_trading(trading_date, timestamp)`: Fires 1ns after the trading day's earliest continuous-auction segment starts, at most once per trading day (backtests fire it only for trading days with market data, live sessions for every day in the trading calendar; just after 09:30:00 for A-shares; for futures with a night session the trading day starts with the previous trading day's night session, so Monday's trading day fires on Friday at 21:00; a trading day without a continuous-auction segment does not fire it). This callback follows a "previous trading day / previous snapshot only" visibility model.
*   `on_pre_open(event: Dict[str, Any])`: Fires 1ns before the trading day's first session segment starts, once per trading day (before 09:15 for A-shares, i.e. 09:14:59.999…; for futures with a night session, before the previous trading day's 20:55 night auction), never earlier than the previous trading day's end-of-day settlement; same in backtest and live. Within one trading day it always precedes `on_before_trading`. Use it for "pre-open decision, current open fill" workflows; default order semantics resolve to `NextOpen()`, and such orders join the opening call-auction match (matching happens when continuous trading starts, the fill price is the auction price, and the fill time is the first continuous-trading event). `event["expected_open_at"]` is the trigger time of this call, not the opening time. See `examples/52_pre_open_demo.py`.
*   `on_bars(batch: BarBatch)`: Batch callback (experimental). Fires once per time slice after all bars sharing that timestamp have arrived; `batch` holds them (`batch.bars` sorted by symbol, `batch["600000"]` by symbol, `batch.missing` lists symbols seen earlier that have no bar in this slice, `batch.flush_reason` tells why it fired). In backtests it fires when the slice ends, before the next one starts, and orders placed in it fill like orders placed in the last `on_bar` of the slice. In live trading it fires as soon as every previously seen symbol has arrived, otherwise at slice time + `bars_deadline_seconds` (class attribute, default 5 s). When `on_bar` is also overridden, `on_bar` runs for each bar first. Base-frequency bars only. See the [strategy guide](../guide/strategy.md#on-bars).
*   `on_cross_section(trading_date, timestamp)`: Cross-sectional same-cycle rebalance hook that runs after the first complete cross-symbol bar slice of the trading day, at most once per trading day. Unlike `on_before_trading`, it can see the current day's bar history and current account snapshot, and is intended for same-cycle close-style rebalances. Rebalance cadence (daily/weekly/monthly) is decided with a calendar check inside the hook.
*   `on_after_trading(trading_date, timestamp)`: Fires after end-of-day settlement completes, once per trading day. T+1 positions are unlocked and the day's Day orders have expired by then; orders submitted inside it belong to the next trading day. Backtests fire it at the close; live sessions at close + `day_close_delay` (see [run_live live timezone and sessions](#live-timezone-sessions)). If backtest data ends intraday and the day is not settled, it does not fire, and stopping does not flush it.
*   `on_portfolio_update(snapshot)`: Triggered when cash/equity/position snapshot changes.
*   `on_error(error, source, payload=None)`: Triggered when a user callback raises. Whether the
    original exception is re-raised after `on_error` depends on `error_mode`/`re_raise_on_error`
    (re-raise by default) — this rule covers ordinary callback exceptions dispatched through the
    framework (`on_bar`/`on_tick`, etc.), and behaves the same in backtest and live (`broker_live`).
    However, `on_error` calls triggered by a **broker communication failure** under `broker_live` —
    unknown order-submit outcome (`source="order_submit"`), local stop-order retry failure
    (`"stop_trigger"`), cancel failure (`"order_cancel"`/`"order_cancel_all"`), and **exceptions
    raised by synchronously dispatched `on_order`/`on_reject`/`on_trade` callbacks** (source
    `"on_order"`/`"on_reject"`/`"on_trade"`) — are always swallowed after calling `on_error`,
    **regardless of `re_raise_on_error`, and never propagate further** (implementations located in
    `python/akquant/gateway/order_submitter.py::_dispatch_reject_order`,
    `python/akquant/gateway/broker_execution.py::_notify_error`/`_notify_stop_error`/`_handle_cancel_failure`,
    `python/akquant/live/_runner.py::_safe_strategy_callback`).
*   `on_timer(payload: str)`: Triggered by timer.
*   `on_stop()`: Triggered when the strategy stops.
*   `on_train_signal(context)`: Triggered by rolling training signal (ML mode).

Recommended `on_pre_open` pattern:

```python
def on_pre_open(self, event: Dict[str, Any]) -> None:
    signal = self.compute_pre_open_signal()
    if signal > 0:
        self.buy("000001", quantity=100)
```

Note: if you do not pass an explicit `fill_mode` here, the framework defaults to `NextOpen()` order semantics.

**Properties & Shortcuts:**

*   `self.symbol`: The symbol currently being processed.
*   `self.close`, `self.open`, `self.high`, `self.low`, `self.volume`: Current Bar/Tick price and volume.
*   `self.position`: Position object for current symbol, with `size` and `available` properties.
*   `self.now`: Current backtest time (`pd.Timestamp`).
*   `self.runtime_config`: Runtime behavior config object (`StrategyRuntimeConfig`).
*   `self.trading_day -> Optional[datetime.date]`: Trading day of the current moment. Intraday belongs to the current trading day, night sessions to the next one (Friday 21:30 belongs to the following Monday); from the close until the next trading day's open belongs to the next trading day; market data arriving within the live post-close grace window still belongs to the current day; `None` when there is no context yet (e.g. in `on_start`).
*   `self.session_of(symbol=None) -> TradingSession`: Session of the symbol at this moment, consistent with matching; without `symbol` it is the current event's session `ctx.session`. Only callable while running.
*   `self.is_market_open(symbol=None, include_auction=False) -> bool`: Whether the symbol is in continuous trading right now; with `include_auction=True`, `OpeningAuction` / `AuctionHold` / `ClosingAuction` also count as open.
*   `self.portfolio_update_eps`: Snapshot threshold; changes below it skip `on_portfolio_update` (default `0.0`).
*   `self.error_mode`: Error handling mode, `"raise"` or `"continue"` (default `"raise"`).
*   `self.re_raise_on_error`: Whether to re-raise a user callback exception after `on_error`
    (default `True`); only applies to ordinary callback exceptions dispatched through the
    framework (see the scoping note under `on_error` above). `on_error` calls triggered by a
    broker communication failure under `broker_live` (`order_submit`/`stop_trigger`/
    `order_cancel`/`order_cancel_all`, etc.) ignore this setting and are never re-raised.
*   `self.ctx`: Strategy context (`StrategyContext`) giving low-level API access. Read-only fields related to sessions and terminal order states:
    *   `ctx.session`: Session of the current event (`TradingSession`, 7 values: `Closed`, `OpeningAuction`, `AuctionHold`, `Continuous`, `Break`, `ClosingAuction`, `PostClose`).
    *   `ctx.trading_day`: Trading day of the current moment (same as `self.trading_day`).
    *   `ctx.recent_rejected_orders`: Orders rejected in this step (the framework uses them to deliver `on_reject`).
    *   `ctx.recent_expired_orders`: Day orders set to `Expired` by the most recent end-of-day settlement.
    *   `ctx.recent_finalized_orders`: Terminal snapshots of orders that left the in-flight book in this step without filling (cancelled, expired, rejected).

**Trading Methods:**

*   `buy(symbol=None, quantity=None, price=None, trigger_price=None, ...)`: Buy (open long / close short).
    *   Market order if `price` is not specified.
    *   Limit order if `price` is specified.
    *   Stop order (Stop Market) if `trigger_price` is specified.
    *   Omitting `symbol` uses the current bar/tick symbol; callbacks without market context (e.g. `on_start`) must pass it explicitly.
    *   Omitting `quantity` sizes the order via `self.sizer` (defaults to `FixedSize(100)`, replaceable with `set_sizer()`); the sized quantity is rounded down to the instrument's `lot_size`, and nothing is submitted if it is below one lot. With `lot_size` 1 no rounding is applied (fractional quantities pass through). An explicit `quantity` is never rounded.
    *   Built-in sizers (`from akquant import FixedSize, PercentSizer, AllInSizer`):
        *   `FixedSize(size)`: a fixed quantity every time.
        *   `PercentSizer(percents)`: commits `percents`% of the available funds as the capital this opening order occupies; quantity = funds × `percents`% ÷ capital per unit.
        *   `AllInSizer()`: all available funds, i.e. `PercentSizer(100)`.
        *   Capital per unit: futures use price × contract multiplier × margin ratio (the same margin the engine checks funds against at submission); options use price × contract multiplier, i.e. the full premium (option writer margin is model-based and not handled by the built-in sizers; it is also sized on the full premium); stocks and funds (including ETFs and convertible bonds) use the price, and a stock margin account counts in full as well, not scaled by the initial margin ratio. Fees and the safety margin are not included; when `AllInSizer` comes out slightly too large because of them, the engine shrinks the order to what the available funds cover (bought options included: the engine checks the premium plus fees and shrinks to the contracts that can be afforded).
        *   Available funds: for futures, `get_account()["available_cash"]` (equity − margin in use − frozen cash); for everything else, `ctx.cash`. Multiple strategy slots share one account. Under `broker_live` it is always the broker-reported cash `get_cash()` (brokers do not reliably report available funds); capital per unit is still computed from the instruments registered with `run_live(instruments=...)`.
        *   Custom sizers: subclass `Sizer` and implement `get_size(price, cash, context, symbol)`; `price` is the reference price (the limit price for limit orders, the last price for market orders) and `cash` is as described above. If `get_size` additionally declares an explicit `unit_cost=None` parameter, the order entry point passes the capital per unit as a keyword argument (on stocks that is simply the price); a bare `**kwargs` does not receive it. A custom sizer that already has a parameter named `unit_cost` with a different meaning will have it overwritten by this value — rename it.
*   `sell(symbol=None, quantity=None, price=None, trigger_price=None, ...)`: Sell (close long / open short). Same parameters as above, except that **omitting `quantity` does not use the sizer — it closes the whole position**: total position in backtest, available position under `broker_live` (China A-share T+1 freezes same-day buys, so sizing off the total gets the whole order rejected by the broker).
*   When the resolved quantity is `<= 0`, no order is placed and an empty receipt is returned (`len(receipt) == 0`, `receipt.primary == ""`).
*   `receipt.failure` (read-only, `None` / `"rejected"` / `"unknown"`): distinguishes the three causes of an empty receipt.
    *   `None`: no trade was needed (e.g. resolved quantity `<= 0`) — not a failure.
    *   `"rejected"`: the counterparty explicitly rejected the order; the order **definitely does not exist**, so retrying is safe.
    *   `"unknown"`: submission hit a timeout/disconnect; the order status is **unknowable** (the request may have already reached the counterparty). Callers **must not** assume the order doesn't exist and resubmit — if it was in fact accepted, resubmitting creates a real duplicate order. Wait for the next `sync_open_orders` reconciliation to surface the true state instead.
*   `short(symbol, quantity, price=None, ...)`: Short sell.
*   `cover(symbol, quantity, price=None, ...)`: Buy to cover.
*   `submit_order(..., order_type="StopTrail", trail_offset=..., trail_reference_price=None)`: Submit a trailing stop order. `trail_offset` must be greater than 0.
*   `submit_order(..., order_type="StopTrailLimit", price=..., trail_offset=..., trail_reference_price=None)`: Submit a trailing stop-limit order. `price` and `trail_offset` are required.
*   `submit_order(..., broker_options={...})`: Optional broker extension fields passthrough (backtest currently records them on `order.broker_options` for debugging/audit).
*   `place_trailing_stop(symbol, quantity, trail_offset, side="Sell", trail_reference_price=None, ...) -> str`: Helper for trailing stop orders, promoted to market order when triggered.
*   `place_trailing_stop_limit(symbol, quantity, price, trail_offset, side="Sell", trail_reference_price=None, ...) -> str`: Helper for trailing stop-limit orders, promoted to limit order when triggered.
*   `order_target_value(target_value, symbol, price=None)`: Adjust position to target value.
*   `order_target_percent(target_percent, symbol, price=None)`: Adjust position to target account percentage.
    *   The target value is notional value (quantity × price × contract multiplier), also for `rebalance_weights`.
    *   Buys from `order_target_value`, `order_target_percent` and `rebalance_weights` are resized when funds are short (backtest and paper): the quantity is derived from a value at the reference price, so when the safety margin, commission or a fill price above the reference price make it unaffordable, it is shrunk to the largest whole-lot quantity that can be afforded instead of being rejected. Pass `allow_quantity_auto_resize=False` to keep the all-or-nothing check. Quantity-based `order_target` and `rebalance_positions` are not resized unless called with `allow_quantity_auto_resize=True`.
*   `rebalance_weights(target_weights, price_map=None, liquidate_unmentioned=False, allow_leverage=False, rebalance_tolerance=0.0, ...)`: Rebalance a multi-asset portfolio by target weights.
    *   `target_weights` is `{symbol: weight}` and by default requires total weight `<= 1.0`.
    *   `liquidate_unmentioned=True` sets all existing non-mentioned positions to target `0`.
    *   Orders are submitted in sell-first then buy-second order to reduce cash-lock conflicts.
    *   `rebalance_tolerance` skips tiny drifts by portfolio-value ratio to reduce churn.
*   `close_position(symbol)`: Close position for a specific instrument. The quantity is computed from the projected position, which includes resting orders (orders whose cancellation was requested in the same callback are not counted). In backtest and paper trading, the stop-loss/take-profit of a `place_bracket` still working on the symbol are cancelled first, so the whole position is closed; other resting orders are left alone and still count. If a long position cannot be sold in full yet (bought today under T+1), the exits are kept and only the part of the position beyond their quantity is sold (nothing is placed when they cover all of it). Returns the order id, or `None` when nothing needs to be traded.
*   `cancel_order(order_id: str | OrderReceipt | Order)`: Cancel a specific order. Accepts an order id, the `OrderReceipt` returned when placing the order (first leg), or an order object (its `id`); any other type raises `TypeError`.
*   `cancel_group(group_id: str | OrderReceipt)`: Cancel every leg of one logical order. Passing an order object raises `TypeError`; use `cancel_order` for a single order.
*   `cancel_all_orders(symbol)`: Cancel all pending orders for a specific instrument. If `symbol` is omitted, cancels all orders.
*   `place_oco(first_order_id, second_order_id, group_id=None) -> str`: Create an OCO order group. Once one order is filled, the peer order is canceled automatically. Since only one of the two can fill, pending-quantity statistics (the submission-time available-position check, the projected position used by `order_target*` / `close_position`, buying power, frozen cash) count the two orders once when they are on the same symbol and side, using the one with the larger remaining quantity; the closable position only counts close orders, and two close orders in one group are likewise counted once. In backtests the two orders get `graph_id = "oco:<group id>"` once registered (previously empty), or `"oco:<slot>:<group id>"` with multiple strategy slots, so the same group id in two slots (including the default `oco-1`) names two different groups; an order that already has a `graph_id` keeps it, and such a group is counted per order. Calling `close_position` / `order_target*` right after `place_oco` in the same callback also counts the two orders once in the projected position.
*   `place_bracket(symbol, quantity, entry_price=None, stop_trigger_price=None, take_profit_price=None, ...) -> str`: Create a bracket order. The entry order is submitted first, then stop-loss/take-profit exits are submitted after entry fill; if both exits exist, they are linked as OCO automatically and counted once in pending-quantity statistics (as with `place_oco`; the exits copy the entry's open/close flag, which is open, so they never count toward the closable position). The exits are reduce-only (backtest and paper trading, `trading_mode="paper"`): a fill never exceeds the position held at that moment (with a position of 100 and 50 sold manually, the stop fills 50) and never opens a reverse position; once the symbol's position is flat or reversed (manual sell, another bracket's stop, expiry, ...) the working exits are cancelled automatically with the reason `Bracket exit cancelled: position closed (flat or reversed)`. The check uses the account's total position in the symbol. The exits do not reserve sellable quantity, so a manual `sell` that reduces or closes the position while they are working is not rejected for "pending sell". `close_position`, and `order_target*` / `rebalance_*` with a zero target, first cancel this strategy's exits on the symbol and then place the closing order; with a non-zero target the exits are kept and the difference is computed from the position without them (position 100, target 50 → sell 50). T+1: a stop hit on the entry day stays working, is re-evaluated against price afterwards and fills once the shares are sellable; while a long position cannot be sold in full yet, `close_position` does not cancel the exits and only sells the part beyond their quantity (placing nothing and returning `None` when they cover the whole position). Groups registered manually with `place_oco` get none of this protection. On the broker path (`broker_live`) nothing is cancelled automatically, before a close or otherwise: a cancel only takes effect once the broker confirms it, so cancel the exits yourself and close after the cancel is confirmed.

**Data & Utilities:**

*   `get_history(count, symbol, field="close", freq=None) -> np.ndarray`: Get history data array (a safe snapshot copy of the rolling buffer, not zero-copy). Supports `open/high/low/close/volume` and any numeric extra fields (e.g., `adj_close`, `adj_factor`).
*   `get_history_fields(count, symbol, fields=("open","high","low","close","volume"), freq=None) -> Dict[str, np.ndarray]`: Fetch multiple fields in a single FFI crossing; identical in behavior to per-field `get_history`, and used internally by `get_history_df`.
*   `get_history_symbols(count, symbols, field="close", freq=None) -> Dict[str, np.ndarray]`: Fetch history for multiple symbols (one field each).
*   `get_history_timestamps(count, symbol=None, freq=None) -> pd.DatetimeIndex`: Return timestamps aligned row by row with history values for every source supported by `get_history` (base bars, ticks and all subscribed window periods). The result always has length `count`, uses the strategy timezone (`strategy.timezone`, `Asia/Shanghai` by default), and is left-padded with `NaT` during warmup. `freq`, `symbol`, callback-based auto-resolution and day-boundary cutoffs follow `get_history` exactly. A timestamp is each bar/tick's label time (the same instant as converting `bar.timestamp` / `tick.timestamp` to local time); weekly/monthly windows carry the last trading day's close label, including partially formed tail windows closed at session end. Tick has no OHLC, but that restriction does not apply here: `freq='tick'` (or omitting `freq` in a ticks-only session) works.
*   `get_history_df(count, symbol=None, freq=None, *, include_timestamp=False) -> pd.DataFrame`: By default returns the five OHLCV columns with a `RangeIndex`, exactly as before. With `include_timestamp=True` a `timestamp` column (strategy timezone, same values and row order as `get_history_timestamps`) is inserted first while the `RangeIndex` is kept. The column is named `timestamp`, matching `Bar.timestamp` and the history buffers; `date`/`time`/`datetime` are only accepted input-column aliases.
*   The `freq` parameter (supported by `get_history` / `get_history_fields` / `get_history_timestamps` / `get_history_df` / `get_rolling_data`): takes `'tick'` / `'bar'` / `None`, or a window period already subscribed with `subscribe_bars` (`Nmin` / `Nh` / `1d` / `1w` / `1mon`).
    *   `None` (default): if the symbol only has a bar series, you get bars; if it only has a tick series, you get ticks (single-stream behavior is unchanged). **In a dual-stream session (the symbol has both a bar and a tick series at once), `None` resolves by the callback you are currently in**: inside `on_bar` it is equivalent to `freq='bar'`, inside `on_tick` to `freq='tick'`. Note that the tick series is written unconditionally by the engine, **whether or not your strategy overrides `on_tick`** — so a strategy with only `on_bar` is still in a dual-stream session once ticks are subscribed, and it relies on exactly this inference. **Outside the market-data callbacks** (`on_timer`, `on_before_trading`, your own threads), there is nothing to infer from, so a dual-stream session still raises `ValueError` and requires you to pass `freq='bar'` or `freq='tick'` explicitly — it will not silently pick one for you. An unrecognized value also raises rather than falling back to `'bar'`.
    *   With `freq='tick'`, `field` only supports `price`/`close`/`volume`: a tick has no open/high/low, so requesting those raises `ValueError` (previously this silently returned a degenerate OHLC with `price` standing in for `high` — this is a breaking change). `get_history_df` / `get_rolling_data` always pull the full OHLCV set, so they necessarily raise under an explicit `freq='tick'`; use `get_history(freq='tick', field='price')` for trade prices and `get_history_timestamps(freq='tick')` for per-tick times. In a ticks-only session, omitting `freq` keeps the existing single-stream tick path, and `get_history_df(..., include_timestamp=True)` attaches the per-tick time column there as well.
    *   To make `on_bar` and `on_tick` both fire in a backtest: `run_backtest(data=[Tick, ...], freq="1min")` (with a list containing `Tick`, `freq` is the aggregation period; bar data may also pass `freq`, including `"1d"`, to declare its period — it only fills the bar interval start and produces no ticks). The live-trading equivalent is `gateway_options={"emit_ticks": True, "emit_bars": True}` (supported by both the klinedata and CTP gateways; `use_aggregator` is kept as a compatibility alias). Both gateways handle `emit_ticks`/`emit_bars` the same way — falling back per-parameter (passing only one explicitly does not silently turn off the other), and raising rather than silently emitting nothing if both end up `False` after fallback. `broker="ctp"` goes through `run_live(..., gateway_options=...)` → builder forwarding; this path used to silently drop both keys (`on_tick` never fired, with no error at all) and has since been fixed to forward them as-is to the underlying `CTPMarketGateway`. klinedata has one more parameter, `drive`, that you normally leave unset: it becomes `"tick"` when ticks are requested and `"bar"` otherwise; an explicit `drive="bar"` together with ticks **raises** (bar drive never emits ticks). In dual-stream mode the gateway builds bars locally from ticks, so klinedata rejects `period` `D1` / `W1` — for daily bars plus ticks use `period="M1"` and `self.subscribe_bars("1d")` in the strategy. CTP has no `drive` layer.
*   `get_position(symbol) -> float`: Get current position size. This still returns a numeric quantity, not an object.
*   `get_available_position(symbol) -> float`: Get available position size.
*   `get_projected_position(symbol=None) -> float`: Get the projected position (settled position plus open orders and the orders just submitted in the current callback). See [Options access](#strategy-option).
*   `get_position_detail(symbol) -> PositionDetail`: Get position detail. `quantity` and `available` are signed, same as `get_position()` and `get_available_position()`; it also carries `avg_price`, `market_value`, `unrealized_pnl`, `margin`, plus the long and short sides as `detail.long` and `detail.short` (non-negative quantities, available, cost, today/yesterday split, frozen quantity, last price). Items that are not available are `None`: backtests have no today/yesterday split, frozen quantity or per-symbol margin; in live trading it depends on what the broker reports.
*   `positions -> Dict[str, float]`: Get all positions by symbol (read-only property).
*   `self.position.entry_price -> float`: Get the current symbol's average entry price via the `Position` helper.
*   `self.position.avg_price -> float`: Alias of `entry_price`.
*   `ctx.get_position_entry_price(symbol) -> float`: Get the current average entry price for one symbol.
*   `ctx.get_position_entry_prices() -> Dict[str, float]`: Get current average entry prices for all symbols.
*   `cash -> float`: Get the current cash balance (read-only property). In futures margin accounts opening a position does not deduct cash; read `get_account()["available_cash"]` for available funds.
*   `freq -> Optional[str]`: The data frequency (read-only property), expressed in backtest vocabulary — `"1min"` / `"5min"` / `"1d"` / `"1w"`, etc., exactly as passed in.
    *   Injected from `run_backtest(freq=)` for backtests (the tick aggregation period, or the period declared for bar data), and declared by the market-data gateway for live trading (klinedata converts its own `period="M1"` into `"1min"`; `broker="replay"` accepts `gateway_options={"freq": "1min"}`). Both sides use the backtest vocabulary, so the same strategy reads the same value in a backtest and live, with no broker-specific branching.
    *   **`None` when the frequency is unknown**: a bar-only backtest that did not pass `freq`, tick-only gateways such as CTP, trader-only brokers (no market-data channel), and klinedata's weekly period (the plugin does not declare a weekly frequency yet). The framework deliberately **does not infer** the frequency from the data — timestamp deltas between adjacent bars are misled by suspensions, day rollovers and lunch breaks, and a wrong frequency is more dangerous than an unknown one. Handle `None` explicitly.
    *   Read-only; assigning to it raises `AttributeError`, since the data granularity is decided by the data source and writing this attribute would not actually change it.
*   `is_live -> bool`: Whether the strategy is running inside a live session (read-only property). `True` in a session started by `run_live`: paper trading (`trading_mode="paper"`, including replayed market data with `broker="replay"`) and trading through a broker (`trading_mode="broker_live"`) both count, and the property does not tell them apart; `False` in `run_backtest` / `run_grid_search` / `run_walk_forward` / `run_from_checkpoint`. Use it to branch in strategy code shared by backtests and live sessions, for example around [`replace_history`](#replace-history), which may only be called in a live session: `if self.is_live: self.replace_history(...)`.
    *   It holds the value of the current run from `on_start` through the end of `on_stop` (still `True` inside the `on_stop` of a live session); the main strategy, the `strategies_by_slot` strategies and the `indicators=` scripts all agree. Function-style strategies use `ctx.is_live`, which is readable in `initialize` too.
    *   `False` inside a strategy class's `__init__` (the strategy has not been handed to an entry point yet) and again after `run_live` returns; it is not pickled, so a restored instance reads `False` until it is passed to `run_live` again.
    *   Read-only: assigning to it raises `AttributeError`, and so does an `is_live` key in `context`. When a strategy class (or a mixin) defines an attribute or method with the same name, the strategy's definition wins and the framework never overwrites it; what you read is then no longer the framework's value.
*   `run_info -> Mapping[str, Any]`: Run information for this run (read-only property): a deep copy of the `run_info=` argument of `run_backtest` / `run_live` / `run_grid_search` / `run_walk_forward` / `run_from_checkpoint`, an empty mapping when none was passed. The whole structure is read-only (nested dicts too, lists become `tuple`s) and assigning to it raises `AttributeError`. Available from `on_start` on; empty inside `__init__`. The framework does not interpret the keys. See the [Strategy Guide](../guide/strategy.md#run-info).
*   `get_account() -> AccountSnapshot`: Get an account snapshot (a dict) with identical keys in backtest and live trading: `cash`, `equity`, `market_value`, `notional_value`, `margin`, `frozen_cash`, `available_cash`, `unrealized_pnl`, `borrowed_cash`, `short_market_value`, `maintenance_ratio`, `account_mode`, `accrued_interest`, `daily_interest`, and `account_id`.
    *   `account_id`: the broker account. When trading through a broker (`trading_mode="broker_live"`) it is the account reported by the broker's account report (`UnifiedAccount.account_id`, e.g. CTP's AccountID); it is the broker-side account identifier whose format is up to the trading gateway and is not necessarily a bare fund account (some gateways report a composite of broker, account and account type) — to compare against a fixed account, use a value the host passes in through `run_info`. Backtests and paper sessions have no broker and give an empty string. It may also be empty before the broker's first account report (e.g. in `on_start`); if you need the account in `on_start`, have the program that starts the run pass it in `run_info`.
    *   The three figures satisfy `equity == margin + frozen_cash + available_cash`: total equity = margin held by positions + funds reserved by working orders + available funds. This holds exactly in backtests; in live trading each figure is taken from the broker.
    *   `margin` is the margin held by open positions; stocks in a cash account count at full market value, and long options at the full market value of their premium. `frozen_cash` is the funds reserved by working orders: each order is estimated at its own price (the last price when it has none), only orders that increase the reservation count, and resting sell or close orders neither reserve funds nor release what buy orders reserve. Commission is not included. An OCO group (e.g. two mutually exclusive limit buys) reserves only the larger of the two.
    *   In cash / spot-style accounts, `market_value` usually represents marked position value.
    *   In futures margin accounts, `equity` is account equity, `margin` is margin in use, `notional_value` is futures notional exposure, and `unrealized_pnl` is marked floating PnL. Futures trades do not deduct full notional from `cash` the way spot buys do, and notional exposure is not mirrored into `market_value` as if it were spot inventory.
    *   `cash` is the cash balance; `available_cash` is the amount actually available to open new positions and is close to the `Available` value shown in the rejection log (which is additionally reduced by `safety_margin`). In futures margin accounts, opening a position does not deduct margin from `cash`, so `cash` is usually larger than `available_cash`; in stock cash accounts the two are equal when there are no working orders. `available_cash` is negative when equity no longer covers margin and reserved funds.
    *   Inside strategy callbacks, prefer `equity` when you only need current total equity; it is aligned with `get_account()["equity"]`.
*   `list_broker_extensions() -> tuple[str, ...]`: Return the extension names declared by the current broker gateway. Non-empty only in live broker mode (`trading_mode="broker_live"`); always empty in backtests and `paper` runs, and for legacy gateways that do not implement the extension channel. See [Adding a Broker](../advanced/adding_a_broker.md).
*   `get_broker_extension(name: str) -> Any`: Return the broker-specific service object registered under `name` (e.g. IPO subscription, reverse repo, after-hours fixed-price trading; the type and fields are defined by the plugin and opaque to the core). Only available in `broker_live`: backtest/`paper` raises `RuntimeError`; an undeclared `name` (or a gateway returning `None`) raises `ValueError` listing the available extensions. Prefer guarding with `if "xxx" in self.list_broker_extensions():`.
*   `get_order(order_id) -> Order`: Get details of a specific order.
*   `get_open_orders(symbol) -> List[Order]`: Get list of open orders.
*   `subscribe(instrument_id: str)`: Subscribe to market data. Must be called explicitly for multi-asset backtesting or live trading to receive `on_tick`/`on_bar` callbacks.
*   `log(msg: str, level: int)`: Log with timestamp.
*   `notify(key, text, *, level="info", symbol=None, data=None)`: Emit a user-defined message. It lands in the indicator stream events and in `result.user_messages`. AKQuant itself never makes an external request: in a live session the message is emitted on the indicator stream, while persistence, WS broadcast and page display come with the companion live_server release (shipped separately from AKQuant; until that version is deployed they are unavailable), and forwarding to a group bot is the client's job.
    *   `key`: message identifier, at most 64 characters (measured after stripping), used for grouping, deduplication and throttling.
    *   `text`: body, at most 4000 characters.
    *   `level`: `info` / `warn` / `error`; `warning` is normalized to `warn`.
    *   `symbol`: the symbol; defaults to the current bar/tick symbol, and stays empty when there is neither.
    *   `data`: optional dict, at most 8192 bytes after JSON serialization; a non-dict or an unserializable value raises `TypeError`.
    *   An empty or over-long `key` / `text`, a `data` payload over the byte limit, or an unknown `level` raises `ValueError`. With no message sink attached (e.g. a strategy constructed outside a run entry point) the call is a silent no-op rather than an error.
    *   A live session needs a message outlet: `run_live` must be given `on_event=`, or an `indicator_recorder=` that provides `emit_user_event`. With neither, no message outlet is attached and `notify` is a silent no-op, as above.
    *   In a backtest the message reaches `result.user_messages` (a DataFrame) and `on_event` as `user_event`; no bot is pushed.

    ```python
    class Breakout(aq.Strategy):
        def on_start(self):
            self.ma = self.I(aq.SMA(20), name="ma20")

        def on_bar(self, bar):
            if self.ma.is_ready and bar.close > self.ma[0]:
                self.notify("signal.buy", f"breakout {bar.close:.2f}", symbol=bar.symbol)
    ```
*   `schedule(trigger_time, payload)`: Register a one-time timer task.
*   `schedule_daily(time_str, payload)`: Register a daily timer task (fires on every trading day of the trading calendar; same in backtest and live).
*   `schedule_weekly(time_str, payload)`: Fires on the first trading day of each week (per the trading calendar, rolling over holidays; same in backtest and live).
*   `schedule_monthly(time_str, payload)`: Fires on the first trading day of each month (per the trading calendar, rolling over holidays; same in backtest and live).
    *   In backtests these three timers are registered day by day from the trading-day list derived from the data. DataFrames, `List[Bar]` and a `DataFeed` filled with `add_arrays` / `add_bars` all work; a streaming `DataFeed.from_csv` / `from_parquet` cannot be enumerated and raises `RuntimeError` on registration.
*   `trading_days -> List[pd.Timestamp]`: Read-only trading-day sequence, for custom cadences via `schedule`.
*   `nth_trading_day_of_month(n)` / `nth_last_trading_day_of_month(n)` / `nth_trading_day_of_week(n)`: Calendar helpers returning the n-th (or n-th-from-last) trading day of each month/week.

**Instrument Metadata APIs (Recommended):**

*   `get_instrument(symbol) -> InstrumentSnapshot`: Return static metadata snapshot for one symbol.
*   `get_instruments(symbols=None) -> Dict[str, InstrumentSnapshot]`: Return snapshot dict for multiple symbols; returns all when `symbols=None`.
*   `get_instrument_field(symbol, field) -> Any`: Return one metadata field value.
*   `get_instrument_config(symbol, fields=None) -> Union[Any, Dict[str, Any], InstrumentSnapshot]`: Compatibility API for full object, single field, or multi-field access.

Notes:

*   These APIs are available in `on_start` (snapshots are injected before start callbacks).
*   Prefer these APIs for static metadata access instead of relying on `bar.extra`.

**Strategy Drawings and Runtime Stats:**

*   `draw`: The drawing entry bound to the strategy (`DrawingApi`), with `line` / `box` / `label` / `polyline` / `fib` / `table` / `delete` / `clear`. The first argument is a non-empty `id`; calling again with the same `(owner, symbol, id)` overwrites the whole object and emits nothing if the content is unchanged; a kind cannot reuse another kind's id (`ValueError`); colors accept only `#RRGGBB` / `#RRGGBBAA`. The shape methods (all but `table`) accept `pane` (`0` main chart, `>=1` a sub pane number local to the script, same meaning as `self.I(pane=)`); when omitted, an `aq.Indicator` script with `overlay=False` gets `1` and everything else gets `0`. `aq.Indicator` inherits the same entry. See the [visualization guide](../guide/visualization.md#strategy-drawings-and-stats-tables) for parameters and limits.
*   `max_drawings_per_kind`: Class attribute, default `500`; maximum alive objects per `(owner, symbol, kind)`. When exceeded, the earliest created object is evicted and one `warning` is logged.
*   `stats -> StrategyStats`: Runtime performance snapshot, recomputed on each access; same definitions as `result.metrics` (fields in `on_stop` are exactly equal), account level. Reading it outside callbacks and `on_stop` raises `RuntimeError`; with a real broker in live trading (`broker_live`) it is driven by the broker's fills; see the [visualization guide](../guide/visualization.md#runtime-stats-selfstats) for definitions and limitations.

**Machine Learning Support:**

*   `set_rolling_window(train_window, step)`: Set rolling training window.
*   `get_rolling_data(count=None, symbol=None, freq=None) -> pd.DataFrame`: Get rolling training data (an OHLCV DataFrame). `count` defaults to the `train_window` set by `set_rolling_window`; `freq` has the same semantics and limits as the `get_history` family above (it's built on `get_history_df` internally).
*   `prepare_features(df, mode)`: (Override required) Feature engineering and label generation.

**Script metadata and plotting:**

*   `class MyStrategy(aq.Strategy, title="Trend", id="trend")`: `title` is a display name (defaults to the class name); `id` is the machine id. When `id` is given it is the `strategy_id`; a different `run_backtest/run_live(strategy_id=...)` raises `ValueError`. Without `id`, `strategy_id` still defaults to `"_default"`. Strategies do not accept `overlay=` (`TypeError`).
*   `self.I(...)` does **not** plot by default inside a strategy; pass `plot=True` to draw. Chart arguments such as `pane` / `color` / `label` no longer imply `plot=True`.
*   `record_indicator(name, value, ..., freq=None)`: Report one hand-written indicator point. `freq` is the period driving the indicator: `None` (default) means the base feed interval, otherwise a `subscribe_bars` label (`"1d"`, `"5min"`, ...). It lands in the `freq` column of `indicator_definitions` and the `freq` field of the indicator stream (indicators declared with `self.I(freq=)` carry it automatically). A label is only stripped and lower-cased, and a non-string raises `TypeError`; `"60min"` and `"1h"` are different labels, and monthly bars are `"1mon"` (`"1M"` becomes `"1m"`). One `(owner, key)` keeps its first non-empty period; a different one given later is ignored with a single warning. See "Driving period" in the [custom indicator guide](../guide/custom_indicator.md).
*   The binding returned by `self.I(...)`: `ind[0]` / `ind[n]` read the callback's symbol inside `on_bar` / `on_tick` / window callbacks; `ind.of(symbol)` returns a view pinned to one symbol that works in any callback (with `[n]`, `len()`, components and `is_ready`) and raises `ValueError` for a symbol outside the declared `symbols=`. In other callbacks a bare read of a multi-symbol indicator raises `ValueError`. A `factory=` is called once at declaration to detect the type. See the [Custom Indicator Guide](../guide/custom_indicator.md#indicator-of-symbol).

### `akquant.Indicator` {: #akquant-indicator }

Indicator-script base class, mirroring Pine v5's `indicator()`: it declares indicators and never trades. Attach scripts with `run_backtest/run_live(indicators=[...])`.

```python
class DualMA(aq.Indicator, title="Dual MA", overlay=True, id="dual_ma"):
    def on_start(self):
        self.fast = self.I(aq.EMA(10), name="ema_fast")
```

*   `title`: display name only; defaults to the class name.
*   `overlay`: `True` draws on the main pane, `False` (default) on a sub-pane. `self.I` plots by default: default `pane=0` with `overlay=True`, otherwise `pane=1` (pane numbers are local to the script); `plot=False` turns a line off.
*   `id`: machine id (the indicator points' `owner_strategy_id`); defaults to the snake_case class name.
*   `replaces_price`: `True` means the script replaces the price candles (e.g. Heikin-Ashi). It is only a frontend hint; hiding the original candles is up to the frontend (the built-in review page offers `result.viz.review(hide_price=)` and an in-page button). Requires `overlay=True` (otherwise `ValueError`), must be a `bool` (otherwise `TypeError`), is inherited by subclasses, defaults to `False`. `X.resolve_replaces_price()` returns the effective value. Writing it on `aq.Strategy` raises `TypeError`.
*   Every trading API (`buy` / `sell` / `submit_order` / `place_*` / `order_target*` / `rebalance_*` / `close_position` / `cancel_*`) raises `akquant.IndicatorCannotTradeError`.
*   See the [custom indicator guide](../guide/custom_indicator.md).

### `akquant.PrecomputedIndicator`

Vectorized precomputed indicator: `PrecomputedIndicator(name, fn)`, where `fn(df) -> pd.Series` computes over one symbol's full `DataFrame` at once; declare it with `self.I(PrecomputedIndicator(...))` (multi-symbol by nature: no `factory=` needed, and one is treated as precomputed). Backtest only; it does not support tick input, `freq=` or `warmup_bars=`.

### `akquant.HeikinAshi`

Built-in Rust incremental indicator: Heikin-Ashi candles.

```python
ha = aq.HeikinAshi()
ha.update(open, high, low, close)  # -> (ha_open, ha_high, ha_low, ha_close), ready from the first bar
```

*   Formula: `ha_close = (O+H+L+C)/4`; `ha_open` is `(O+C)/2` on the first bar, then the previous bar's `(ha_open+ha_close)/2`; `ha_high = max(H, ha_open, ha_close)`; `ha_low = min(L, ha_open, ha_close)`.
*   Also provides a `value` property and the batch method `update_many_ohlc`; works with `clone_indicator` and `intrabar=True`. There is no `akquant.talib` batch function.
*   Draw it as candles: `self.I(aq.HeikinAshi(), name="ha", input_mode="ohlc", outputs=("open", "high", "low", "close"), render_type="candle")`. The four components (`ha.open`, ...) carry `group="ha"` and a `role`; LWC and plotly draw one candle series, d3Kline degrades to the close line. See the [custom indicator guide](../guide/custom_indicator.md).

### `akquant.StrategyStats`

The frozen dataclass snapshot returned by `Strategy.stats`. Fields (all `Optional`): `total_return_pct`, `total_pnl`, `unrealized_pnl`, `total_commission`, `max_drawdown`, `max_drawdown_pct`, `max_drawdown_value`, `win_rate`, `loss_rate`, `winning_trades`, `losing_trades`, `profit_factor`, `avg_pnl`, `avg_profit`, `avg_loss`, `largest_win`, `largest_loss`, `max_wins`, `max_losses`, plus `trade_count`, `current_drawdown_pct` and `equity`.

*   `as_rows(fields=None, labels=None) -> list[list[dict]]`: Converts to a 2-D cell list that goes straight into `self.draw.table(rows=...)` (name and value columns). Default fields are `total_return_pct` / `max_drawdown_pct` / `win_rate` / `profit_factor` / `trade_count` / `total_pnl` with Chinese labels; `labels` overrides labels, an unknown field name raises `ValueError`.

### `akquant.is_drawing_stream_event` / `akquant.to_drawing_message`

```python
def is_drawing_stream_event(event) -> bool
def to_drawing_message(event) -> Optional[dict]
```

Entry points for the drawing message added in stream schema 1.7. `is_drawing_stream_event` tells whether an event is `indicator_drawing`; `to_drawing_message` converts it to the frontend message `{"channel": "indicator", "type": "drawing", "schema_version": "1.12", "op": "upsert" | "delete", "drawing": {...}, "run_id", "seq", "ts", "symbol", "level"}`. With `op="delete"` `drawing` carries only the identity fields. It returns `None` for non-drawing events or an invalid `op`. `is_indicator_stream_event` / `to_indicator_message` are unchanged and never receive drawing messages.

### `akquant.inspect_strategy`

```python
def inspect_strategy(source: Union[str, os.PathLike[str]]) -> InspectResult
```

Static inspection of a strategy / indicator-script file or source string: parsed with `ast` only, never imported or executed; plaintext only (UTF-8, BOM allowed). Returns `InspectResult` (`classes`, `error`; `to_dict()` is JSON-serializable). Each class reports `kind` (`"indicator"` / `"strategy"` / `"unknown"`), `title`, `id`, `overlay`, `replaces_price` (`None` for strategies, `False` by default for indicators), `draws_indicators`, and each `self.I` line's `name` / `pane` / `plot` / `outputs` / `label`. Values that cannot be determined statically are `None` and listed in `dynamic`. Both `akquant` and `qmfquant` imports are recognized. A non-existent path ending in `.py` raises `FileNotFoundError`, a wrong argument type raises `TypeError`; everything else is reported through `error` / `dynamic`.

### `akquant.Bar`

Bar data object.

*   `timestamp`: Unix timestamp (nanoseconds), the bar's **interval end** (right-closed interval `(interval_start, timestamp]`). Date-only daily bars are rewritten to the trading day's close.
*   `interval_start`: Interval start (UTC nanoseconds, exclusive); `None` means unknown. Bars aggregated from ticks, bar data with a declared `freq`, date-only daily bars and engine-aggregated window bars all carry it; when unknown, the engine classifies the session by "1ns before the timestamp". It can be passed at construction: `Bar(..., interval_start=...)`.
*   `open`, `high`, `low`, `close`, `volume`: OHLCV data.
*   `symbol`: Instrument symbol.
*   `extra`: Extra data dict (`Dict[str, float]`).
*   `freq`: Period label; `None` for base bars, `"5min"` etc. for window bars aggregated by the engine.
*   `timestamp_iso`: UTC ISO 8601 time string.

### `akquant.Tick`

Tick data object.

*   `timestamp`: Unix timestamp (nanoseconds).
*   `price`: Latest trade price.
*   `volume`: Trade volume. **Per-trade volume** (matching backtest semantics), not a running total.
    *   The `Tick.volume` that live gateways (CTP, klinedata) hand to `on_tick` / `add_tick` is the volume of that single trade. The counterparty/upstream feed originally pushes the **cumulative volume for the day**; the gateway diffs it per symbol internally before exposing per-trade volume.
    *   In contrast, the `BarAggregator` the gateway uses internally for `freq` aggregation (synthesizing bars from ticks) consumes the **raw cumulative volume** (constructed with `volume_is_cumulative=True`, and the aggregator does its own diff-and-sum). This split is intentional — don't "fix" it into per-trade volume, or the aggregated volume will be cut in half.
    *   **Known trade-off**: when a process starts mid-session, the first frame received for a symbol has no prior cumulative value to diff against, so the real per-trade volume can't be derived; `Tick.volume` is recorded as `0` in that case (meaning "unknown", not the cumulative value masquerading as per-trade). If a strategy has defensive logic like "skip if `volume == 0`", it will also skip each symbol's very first tick.
*   `symbol`: Instrument symbol.
*   `bid_price` / `ask_price` / `bid_volume` / `ask_volume`: top of book (best bid/ask price and size); `None` on a side without a quote. Pass them as keyword arguments of the same names when constructing; omitted means no quote. The CTP gateway fills them from `BidPrice1` / `AskPrice1` / `BidVolume1` / `AskVolume1`; CTP marks a missing quote with DBL_MAX or 0, which becomes `None` under the same rule as the last price (above 1e7 or not positive). Other gateways do not fill them yet.

### `akquant.run_live` (choosing a broker and its connection settings) {: #live-broker-options }

`broker` has **no default**: pass either `broker` (one broker supplying both market data and trading) or the `market_broker` / `trader_broker` pair. Passing none raises `ValueError` listing the registered names.

Broker-specific connection settings always go into `gateway_options`; `run_live` has no broker-specific top-level arguments. Keys of the built-in `ctp` broker:

| Key | Meaning | Required |
| :--- | :--- | :--- |
| `md_front` | Market-data front address | Yes |
| `td_front` | Trading front address | The six trading keys: give none (market data only) or all |
| `broker_id` | Futures company code (BrokerID) | Same |
| `user_id` | Investor account | Same |
| `password` | Password | Same |
| `app_id` | AppID for terminal authentication | Same |
| `auth_code` | Terminal authentication code | Same |

```python
run_live(
    strategy_cls=MyStrategy,
    instruments=instruments,
    broker="ctp",
    trading_mode="broker_live",
    gateway_options={
        "md_front": "tcp://...",
        "td_front": "tcp://...",
        "broker_id": "9999",
        "user_id": "YOUR_USER_ID",
        "password": "YOUR_PASSWORD",
        "app_id": "simnow_client_test",
        "auth_code": "0000000000000000",
    },
)
```

Giving only some of the six trading keys raises `ValueError` naming the missing ones: SimNow defaults are not filled in for you, and the trading channel is never silently skipped.

### `akquant.run_live` (broker live semantics) {: #live-broker-semantics }

For live broker routing, `run_live` accepts broker-specific options through `gateway_options`.

```python
from akquant import run_live

run_live(
    strategy_cls=on_bar,
    instruments=instruments,
    broker="ctp",
    trading_mode="broker_live",
    gateway_options={"execution_semantics_mode": "strict"},
)
```

`gateway_options.execution_semantics_mode`:

| Value | Default | Behavior | Recommended |
| :--- | :--- | :--- | :--- |
| `strict` | Yes | Terminal states (`Cancelled` / `Rejected` / `Filled`) are finalized by broker order callbacks (`OnRtnOrder`). Error callbacks cache reject reasons and merge them into subsequent order callbacks. | Production live trading |
| `compatible` | No | Allows immediate local terminal-state transitions for selected error/cancel paths to keep legacy behavior. | Migration / temporary compatibility |

Strict-mode notes:

*   Cancel request sent does not imply `Cancelled`; wait for `OnRtnOrder(Cancelled)`.
*   Error callback received does not imply `Rejected`; final status is confirmed by order callback.

### `akquant.run_live(preload_history=...)` (live history preload) {: #live-preload-history }

```python
run_live(..., preload_history=history)
```

*   `preload_history`: `pd.DataFrame` / `dict[str, pd.DataFrame]` / `list[Bar]` / `None` (default). Same shapes and columns as `run_backtest(data=)`. The framework ships no data source; supply bars ending at the last closed bar.
*   **Does**: fills the history buffer (the strategy's `_history_depth` is lifted to the preload depth, never lowered); feeds the `subscribe_bars` window aggregator; counts toward per-symbol `warmup_period`; replays `self.I()` indicators bar by bar after the main strategy's and every slot's (indicator scripts included) `on_start` (window `freq=` indicators included), streaming plot points with `phase="preload"`.
*   **Does not**: drive `on_bar`, match orders or touch the account.
*   **Validation**: missing required columns, or no symbol matching `instruments`, raises `ValueError`; partially unmatched symbols, rows later than session start and empty input are warned about and skipped; a first live bar not newer than the preload tail is warned about but still dispatched.
*   **Warm start**: a strategy restored from a checkpoint skips the indicator replay; the history buffer is still filled.
*   `preload_bars`: `int` / `None` (default). Applies when the market broker offers a history fetcher on `GatewayBundle.history_provider` (e.g. `klinedata`) and `preload_history` is not given; fetched bars take the same path as `preload_history`. `None` = auto: `min(10000, max(3 * inferred warmup, 500, warmup_period, history depth))` bars per symbol (each term the maximum over the main strategy and all slots), off for tick-driven sources; `0` = off; `N > 0` = N bars (clamped to 10000, tick-driven sources included); negative or non-integer values raise `ValueError`. An explicit `preload_history` wins and the source is not called. A provider exception is warned about and the session still starts; an empty result is logged as INFO.
*   `GatewayBundle.history_provider`: `Callable[[Sequence[str], int], list[Bar]] | None` (default `None`). Optional for broker plugins: fetch the latest `count` closed bars per symbol, sorted by `(timestamp, symbol)`, at the source's own period; fetch per symbol so one failing symbol is skipped with a warning instead of failing the whole call.
*   `window_preload`: `dict` / `None` (default). Warm up `subscribe_bars("1d" / "1w" / "1mon")` windows from ready-made daily bars, written as `{"1d": daily_data}` with the same data shapes as `run_backtest(window_preload=)`. When omitted and the market broker offers `GatewayBundle.period_history_provider` while a strategy subscribes to those windows, daily bars are fetched automatically: `min(10000, ceil(max(30, 1.5 * indicator period) * trading days per coarsest subscribed period))` per symbol (a week counts as 5 trading days, a month as 23); `preload_bars=0` turns it off. Only daily bars earlier than each symbol's first preloaded base bar are used (the day of that bar is also taken from the daily bar when the base history runs through its close); symbols without base history use daily bars earlier than the current time. This window history is rebuilt when history is replaced during the session. See the [multi-timeframe guide](../advanced/multi_timeframe_feed_api.md).
*   `GatewayBundle.period_history_provider`: `Callable[[Sequence[str], str, int], list[Bar]] | None` (default `None`). Optional for broker plugins: fetch the latest `count` closed bars of the given period per symbol (arguments: symbols, period, count), sorted by `(timestamp, symbol)`. The framework currently calls it with `"1d"` only; price adjustment must match the live bars, and unsupported periods should raise.
*   See the "Live history preload" section of the [custom indicator guide](../guide/custom_indicator.md).

### `Strategy.replace_history` (replace history in a running live session) {: #replace-history }

```python
def replace_history(self, data) -> None
```

*   `data`: `dict[str, pd.DataFrame]` / a `pd.DataFrame` with a symbol column / `list[Bar]`; same shapes and normalization as `run_live(preload_history=)`: symbols outside the session's instruments are warned about and ignored, rows later than the current time are clipped.
*   **Does**: for every symbol in `data`, clears and refills the base-period history, re-aggregates window history (`subscribe_bars`) and the forming window from the new bars (for daily, weekly and monthly windows warmed up from daily bars at startup, the part before the new data is rebuilt from the daily bars kept by the session), and grows the history capacity when needed (never shrinks); in every strategy instance of the session (main strategy, slots, `indicators=` scripts) the `self.I()` indicators following the symbol are swapped for fresh instances and advanced over the new history, with replayed points marked `phase="preload"`; the `warmup_period` count becomes the number of new base bars. `get_history` / `current_window` return the new data right after the call. Strategies restored from a checkpoint are rebuilt too.
*   **Does not**: fire `on_bar` / `on_tick` / `on_bars` / `on_window_bar`, match orders, touch the account, positions or orders, or re-run `on_start`; other symbols and tick history are unchanged; excursions already tracked for open positions are not recomputed.
*   **Errors**: `RuntimeError` when called in a backtest or without an engine context (`__init__`, `on_start`); `ValueError` when no symbol matches or nothing usable is left; `RuntimeError`, raised before anything changes, when an indicator declared with a shared instance has no initial state to rebuild from (a custom indicator that cannot be copied, or a restored strategy declaring it in `__init__`) — use `self.I(factory=...)`. An exception in the middle of the rebuild is not rolled back.
*   **Indicator stream**: before the rebuild, one `to_indicator_message` message with `type="reset"` per replaced symbol (stream schema 1.8): `{"channel": "indicator", "type": "reset", "symbol", "reason": "replace_history", "series_keys": [...], "series": [{"owner_strategy_id", "indicator_key", "series_key"}, ...], "run_id", "seq", "ts", "level", "schema_version"}`, meaning the earlier points of those series for that symbol are void. `IndicatorRecorder` drops them as well; a custom `IndicatorSink` may implement the optional `reset_series(*, symbol, series, reason, timestamp)`.
*   **New data vs. bars already received**: when the new data ends before the latest bar already received for a symbol, the bars in between disappear from history and indicators and a WARNING is logged; a bar in the new data whose timestamp is not later than the current time but which has not been delivered yet counts as already present when it arrives (not written to history, windows, indicators or the `warmup_period` count; `on_bar` still fires; a window it closes does not fire `on_window_bar`); when called in the callback of the bar that closes a window, the following `on_window_bar` still receives the old window bar.
*   `on_pre_open` is the recommended place; intraday calls make indicators jump at that moment. Not meant for backward-adjusted prices; with ticks and bars both enabled only the bar side is replaced. See the [custom indicator guide](../guide/custom_indicator.md#replace-history).

### `akquant.run_live(history_refresh=...)` (automatic history refresh before the open) {: #live-history-refresh }

```python
run_live(..., history_refresh="pre_open")
```

*   `history_refresh`: `None` (default) / `"off"` disables it; `"pre_open"` enables it. Any other value raises `ValueError` before any gateway is connected. `run_live` only; the backtest entry points have no such parameter.
*   **When**: once per trading day, at the pre-open instant (the same instant as `on_pre_open`), before the `on_pre_open` of every strategy instance in the session; it does not depend on whether a strategy overrides lifecycle hooks, and indicator scripts are covered too. A session started intraday does not catch up on that day; it takes effect from the next trading day.
*   **What it does**: calls the market source's `GatewayBundle.history_provider(symbols, count)` for the symbols that have base-frequency bar history in the session (`count` is the largest current history length among them, capped at 10000), then per symbol compares open, high, low and close on the rows whose timestamps overlap with the history in memory: a relative difference above `1e-4` in any price of any row (denominator: the larger of the two absolute values) means the symbol was re-adjusted; volume is not compared; a symbol with no overlapping row is not judged. Rows are aligned by symbol and timestamp, so the bars returned by `history_provider` must use exactly the same symbol spelling and timestamp convention as the live bars. A re-adjusted symbol whose new data ends before the latest bar in memory is not replaced that day (WARNING; the next trading day tries again). Only the remaining re-adjusted symbols go through the same replacement and indicator rebuild as [`Strategy.replace_history`](#replace-history), with `reason` `"history_refresh"` on the stream reset marker; when nothing changed, nothing is replaced and no marker is sent.
*   **Logging**: one INFO line per trading day (how many symbols were compared, which were replaced and with how many bars; also written when everything matched); re-adjusted symbols come with the number of overlapping rows, the number of differing rows, the largest relative difference and the time and field of the first difference; symbols that were not returned and symbols without a common timestamp are named separately, and the line becomes a WARNING when no symbol could be compared.
*   **Failures never stop the session**: without a `history_provider` one warning is logged at startup and nothing is refreshed; when `history_provider` raises, returns nothing, returns unusable data (including bars carrying a `freq`) or does not return within `history_refresh_timeout` seconds (a `run_live` parameter, 20 by default) a WARNING is logged, that day is skipped and the next trading day tries again (a timed-out call that is still running at the next pre-open makes that day skip too); an unexpected error in the middle of a replacement is logged as an ERROR, history and indicators may then be inconsistent and restarting the session is recommended; when an indicator declared by passing an instance has no initial state (the case in which a manual call raises `RuntimeError`) a WARNING is logged and that day is skipped. A tick-driven session without bar history is not refreshed.
*   **Limitations**: the check runs once at the pre-open instant, so a factor published later is not picked up that day (call `replace_history` yourself when needed); the pre-open instant is just before the earliest trading session of the day, so a tick or dual-stream session gets auction quotes right after it, and the session processes no events during the refresh (`history_provider` runs on a worker thread, waited for at most 20 seconds); with the switch on, the pre-open event is dispatched every trading day and `on_portfolio_update`, order and expiry callbacks get one more delivery point; symbols only subscribed in `on_start` are not covered; the number of bars re-fetched every day equals the history length in memory. See the [custom indicator guide](../guide/custom_indicator.md#history-refresh).

### `akquant.run_live(timezone=..., sessions=...)` (live timezone and sessions) {: #live-timezone-sessions }

```python
run_live(
    ...,
    timezone="Asia/Shanghai",
    sessions={"rb": "CN_FUTURES_NIGHT_23"},
    trading_calendar=trading_days,  # exchange trading-day list
    day_close_delay=60.0,
)
```

*   `timezone`: IANA timezone name, default `"Asia/Shanghai"`; `None` means the default, an invalid name raises `ValueError`. Same meaning as `run_backtest(timezone=)`: the engine uses it to split trading days, time the end-of-day settlement and Day-order expiry, and pick the default session tables (continuous all day outside Chinese time zones); naive timestamps in `preload_history` / replay DataFrames are localized to it; the strategy's `self.timezone` is set to it.
*   **Must match the exchange timezone**: for Chinese markets (e.g. `klinedata` market data, `middleware` trading) keep the default rather than the local machine's or server's timezone; otherwise trading days, end-of-day settlement and Day-order expiry are split by the wrong timezone.
*   `sessions` / `trading_calendar`: same as in `run_backtest` (template names or custom schedules); see the session notes in [Chapter 7](../textbook/07_futures.md).
*   **Session-aware matching only in paper/replay**: under simulated matching, orders submitted while the session is closed, on break or in a call auction are queued and not filled as continuous trading. Under `broker_live` orders go straight to the broker counter without session queueing; the session table only determines `ctx.session`, `is_market_open()`, the trading-day split, and the timing of end-of-day settlement and the trading-day hooks. Futures without `sessions` use the `CN_FUTURES_DAY` day-session table, so night-session data is classified as closed (under paper, orders are queued until the day session); symbols with a night session must pass `sessions=` (e.g. `{"rb": "CN_FUTURES_NIGHT_23"}`).
*   **Trading calendar in live sessions**: Live sessions without `trading_calendar=` use the built-in exchange calendar, so holidays are neither opened nor settled. The built-in calendar is updated with each release; if it expires within 30 days (or has expired) a warning is logged once at startup — upgrade AKQuant or pass `trading_calendar=`. Custom session tables outside China time zones have no built-in calendar: long-running sessions must pass one, otherwise trading days are inferred from weekdays and holidays are opened and settled (a warning is logged once at startup). When the market-data source reports the trading day (e.g. CTP's `TradingDay`), it can only correct the default calendar before the affected trading day is opened. Since live_server 0.12.0, klinedata sessions fetch the SSE/SZSE trading calendar from the market-data service and pass it in automatically (when that service is deployed in jwt mode it requires `X-QMF-Session`, which live_server does not send, so the calendar cannot be fetched and the built-in exchange calendar is used). **`broker="replay"` goes through the live entry point and does not adjust the calendar from data**: replay data that falls on a non-trading day (weekends or holidays, e.g. hand-made data starting on 2024-01-01) is closed all day and orders do not fill; put the data on real trading days, or list those dates in `trading_calendar=`.
*   `day_close_delay`: `float`, default `60.0` (seconds), range 0–86400; out-of-range or non-finite values raise `ValueError`, non-numbers raise `TypeError`. Live end-of-day settlement (Day-order expiry, T+1 unlock, closing snapshot) and `on_after_trading` run at "session close + `day_close_delay`", while the closing snapshot is still stamped at the close; settlement is scheduled from the trading calendar, so it happens even on days without any market data. Backtests are unaffected (they settle at the close).
*   **Post-close grace**: in live trading (including replay), market data arriving within `day_close_delay` seconds after the close and before the next trading day's first session segment still belongs to the current day. The grace never crosses the next trading day's open, so session tables such as `ALWAYS_OPEN`, where the close is immediately followed by the next open, effectively have no grace unless an explicit calendar leaves a gap; `day_close_delay=0` also disables it. In the grace window `ctx.trading_day` is the current day and the session is `Closed` (`PostClose` if the custom table has a post-close segment); nothing is matched, no equity point is produced, and the next trading day is not opened early; Day orders submitted in the grace window still belong to the next trading day. The settlement time does not change, and the settlement price is the latest price at the close (only raw market data stamped no later than the close counts). When the gateway aggregates bars from ticks, ticks within `day_close_delay − 5` seconds after the close are merged into the closing bar, which is emitted 2 seconds after that clamping window ends (with `day_close_delay` under 5 seconds nothing is merged). `Engine.trading_day_at` is a pure calendar query and ignores the grace.
    *   Known limitations: when a checkpoint is taken during the grace window and resumed, that day's settlement price is the latest price at checkpoint time; if a symbol has no tick before the close and only grace-window ticks, its settlement price equals the grace price; a closing bar that arrives after settlement is still dispatched to `on_bar`; with dual streams the symbol's grace ticks are pushed before the closing bar, so timestamps step back once; with several session tables the grace window follows the session-level close (the latest one), so data for an earlier-closing symbol between its own close and the session close is not grace data: it counts toward the day and its settlement price as usual and triggers a one-time "closed session" warning.
*   `akquant.live.StreamingIndicatorSink(on_event, *, run_id="live")`: Streaming indicator recorder for live sessions; each indicator point is sent to `on_event` immediately and nothing accumulates in memory. `run_live` uses it by default when `on_event` is passed without `indicator_recorder`; import it from `akquant.live` to compose your own.

### `akquant.run_live(commission_rate=..., slippage=..., volume_limit_pct=...)` (paper execution parameters) {: #live-paper-execution }

```python
run_live(
    ...,
    trading_mode="paper",
    commission_policy={"type": "percent", "value": 0.0001},
    stamp_tax_schedule=[("2008-09-19", 0.001), ("2023-08-28", 0.0005)],
    min_commission=5.0,
    slippage={"type": "percent", "value": 0.0005},
    volume_limit_pct=0.25,
    strategy_config=StrategyConfig(commission_rate=0.0001),
)
```

*   **Only for `trading_mode="paper"`**: paper sessions are matched by AKQuant itself, with the same matcher as backtests, and these parameters have the same names and meaning as in `run_backtest`, so a paper session can fill on the same terms as the backtest. Under `broker_live` the broker does the matching and reports fill price, quantity and fees, so passing any of them (including `strategy_config`) raises `ValueError`.
*   **Shared resolution**: paper and `run_backtest` / `run_from_checkpoint` use the same resolver, with precedence explicit arguments > explicit `broker_profile` > `strategy_config` > default zero cost (matching `run_backtest`). `strategy_config` only contributes its fee, stamp-tax, slippage and volume-limit fields (`commission_policy`, `commission_rate`, `stamp_tax_rate`, `stamp_tax_schedule`, `transfer_fee_rate`, `min_commission`, `slippage`, `volume_limit_pct`, `round_fill_price`); its other fields do not affect the live session.
*   `commission_policy` / `commission_rate` / `transfer_fee_rate` / `min_commission` apply to stocks and funds (ETFs); `commission_policy` supports `percent`, `fixed` and `per_unit` (as in `run_backtest`); `stamp_tax_rate` is charged on stock sells only. Passing no fee parameters and no `broker_profile` means zero cost; passing `broker_profile` applies the template's fees, slippage, volume limit and stamp-tax schedule, with explicit arguments taking precedence over the template (an explicit `stamp_tax_rate` disables the schedule). Passing fee parameters to a session with only futures/options instruments raises `ValueError`, and a mixed session logs a warning once.
*   `stamp_tax_schedule`: stamp-tax schedule `[(effective_date, rate), ...]` looked up by each sell's trade date (same format as `run_backtest(stamp_tax_schedule=)`); passing it together with `stamp_tax_rate` raises `ValueError`.
*   `slippage`: same format as `run_backtest(slippage=)`, `{"type": "percent" | "fixed" | "ticks" | "zero", "value": ...}`; bare numbers are rejected; `ticks` is converted with each instrument's own `tick_size`. Omitted means no slippage.
*   `volume_limit_pct`: a bar fills at most this fraction of its volume, the capped quantity is rounded down to whole lots and the rest carries over to later bars; omitted or `0` means no limit. The data source's volume unit must match the order quantity unit (some AKShare endpoints report volume in lots).
*   `round_fill_price`: `strategy_config.round_fill_price` controls whether the slippage-adjusted fill price is rounded to the instrument's `tick_size` against the order (buys up, sells down); off by default (same as backtests).
*   **Per-instrument overrides**: `Instrument(volume_limit_pct=..., round_fill_price=...)` overrides the global values per symbol (same meaning as the same-named `InstrumentConfig` fields in backtests); instruments without the field fall back to the global switches.
*   **Execution-time trade-state check**: with `market_rules=MarketRulesConfig(state_provider=..., state_provider_execution_check=True)`, paper matching calls `state_provider` once per bar at the bar timestamp before matching and does not fill resting orders on non-tradeable bars (orders stay open and follow their TIF, same as backtests); off by default.
*   Values must be finite and non-negative; invalid values raise before any gateway connects.

### `akquant.run_live(run_info=...)` (run information) {: #live-run-info }

```python
run_live(
    ...,
    run_info={"user_id": "user-001", "account": "A-001"},
)
```

*   Same name and meaning as `run_backtest(run_info=)`: the strategy reads it through the read-only `self.run_info`; the main strategy, every slot and every indicator script see the same mapping, in paper and `broker_live` alike.
*   Invalid values raise `TypeError` / `ValueError` before any gateway connects.
*   Raising in `on_start` aborts the session: `run_live` does not re-raise the exception but logs it at CRITICAL with its traceback; `on_bar` and the other callbacks no longer fire, and `on_stop` is still called.

### `akquant.run_live(pre_trade_checks=...)` (pre-trade checks) {: #live-pre-trade-checks }

```python
run_live(..., pre_trade_checks=[max_order_quantity])
```

*   Same name and meaning as `run_backtest(pre_trade_checks=)`. It applies in paper trading (`trading_mode="paper"`) and when trading through a broker (`trading_mode="broker_live"`), to the main strategy and every slot alike. The full description is in [Pre-Trade Checks](#pre-trade-checks).
*   A non-callable element raises `TypeError` before any gateway connects.
*   Two differences from backtests: a check that raises or returns a value of the wrong type **does not abort the session** — that order is rejected and an ERROR is logged; and under `broker_live` a rejected order is never sent to the broker, the order receipt is empty with `failure="rejected"`. Stop orders (with `trigger_price`) are checked once at submission as in backtests, and the stop-loss / take-profit child orders of `place_bracket` are not checked.
*   The checks do not stay on the strategy instance after the session ends (the same holds after a backtest); if the same instance is handed to another entry point, that call's checks apply.

### `akquant.run_live(state_store=...)` (saving and restoring live strategy state) {: #live-state-store }

```python
class MyStrategy(Strategy):
    state_variables = ("phase", "entry_count")

    def on_start(self):
        self.phase = "idle"       # initial value; replaced after on_start if a saved value exists
        self.entry_count = 0


run_live(strategy_cls=MyStrategy, ..., state_store="state/my_strategy.json")
```

When a live process restarts, the strategy's own variables (phase flags, counters, signals already acted on) start from scratch by default. List the attributes to keep in `state_variables` on the strategy class and pass `state_store` to `run_live`; those attributes then carry over between sessions.

*   `Strategy.state_variables`: a tuple or list of attribute names, `()` by default. A bare string, or an invalid or repeated name, raises `ValueError` before any gateway connects.
*   `state_store`: `None` (default: nothing is saved or restored), a path to a state file (`str` / `os.PathLike`, using the built-in `akquant.JsonFileStateStore`), or any object with `load()` and `save(data)` methods (the `akquant.StateStore` protocol, e.g. backed by a database or object storage). Anything else raises `TypeError` before any gateway connects. `run_live` only; the backtest entry points do not take it.
*   **What is saved**: only the attributes listed in `state_variables`. Positions, cash and orders come from the broker (the engine in paper trading) and indicators are recomputed by the history preload, so none of them is saved here.
*   **When state is restored**: after each strategy instance's `on_start` returns (after the history-preload replay, before the first market-data callback). Values assigned in `on_start` are initial values and are replaced when the store holds a variable of the same name; variables missing from the store (for example ones added in a newer version of the strategy) keep their initial values. State saved for that slot by a different strategy class is not restored, and a warning is logged.
*   **When state is saved**: after each batch of trade callbacks (`on_trade`), when the session ends (after `on_stop`), and when the strategy calls `self.save_state()`. `save_state()` returns whether the state was saved; in backtests and in sessions without `state_store` it returns `False` and does nothing.
*   **Values that can be saved**: numbers, strings, booleans, `None`, and lists and string-keyed dicts made of them. Dicts with integer keys, tuples, `NaN`, timestamps, sets, numpy scalars and enums change type or value after a JSON round trip, and the framework does not convert them silently: if an initial value does not qualify, the session does not start; if a value does not qualify at a later save, that save is skipped, an ERROR is logged and the store keeps its previous content.
*   **A failed check at startup stops the session**: when a declared variable is assigned in neither `__init__` nor `on_start`, when an initial value cannot be saved without loss, or when the state file is not valid JSON, the session logs a CRITICAL, ends with `ABORTED ON ERROR` and processes no market data. A corrupt state file is left as it is, not treated as missing and overwritten. A session whose `on_start` raises does not save on the way out either, so the previous state is not replaced by initial values.
*   **A failing store does not stop the session**: when `save()` raises, an ERROR is logged and the session carries on. The built-in file store writes a temporary file in the same directory, calls `fsync`, then atomically replaces the target, so the existing file stays intact if power is lost or the process is killed mid-write.
*   **Multiple slots**: each slot's variables are saved separately in the same store; slots that are in the store but not in the current session are kept as they are.
*   **Stored format**: `{"version": 1, "saved_at": "...", "slots": {"<slot>": {"strategy": "<class name>", "variables": {...}}}}`. A custom store's `save(data)` receives this dict and `load()` must return it unchanged (`None` if nothing was ever saved).
*   **Limitations**:
    *   State variables and the broker's actual positions are two separate records, and the framework does not keep them consistent. If the process crashes after an order is sent and before its fill is reported, the state may not yet say "order sent" while the order is live at the broker. Call `self.save_state()` right after placing the order when it has to be on disk immediately; after a restart, compare the state with `self.get_position()` in `on_start` or the first market-data callback and trust the broker's position.
    *   Saving runs synchronously on the thread that triggers it (the engine thread in paper trading, the broker callback thread for broker fills), so a slow store slows the callback down.
    *   Do not share one store between two sessions running at the same time: the later save overwrites the earlier one for slots of the same name.

## 3. Core Engine

### `akquant.Engine`

The main entry point for the backtesting engine (usually used implicitly via `run_backtest`).

**Configuration Methods:**

*   `set_timezone_name(timezone: str)`: Set an IANA timezone name such as `Asia/Shanghai`, `UTC`, or `US/Eastern`. This is the recommended API because it preserves DST and historical timezone rules.
*   `set_timezone(offset: int)`: Set a fixed timezone offset in seconds. Kept only as a compatibility fallback and does not preserve DST or historical timezone rules.
*   `use_simulated_execution()` / `use_realtime_execution()`: Set execution environment.
*   `set_fill_mode(mode, timer_timing)`: Set the execution fill mode, where `mode` is an `akquant.ExecutionMode` value (`CurrentClose`, `NextOpen`, `NextClose`, `NextAverage`, `NextHighLowMid`) and `timer_timing` is `"same_cycle"` or `"next_event"` (recommended).
*   `get_fill_policy()`: Get the current execution policy as an internal `(price_basis, bar_offset, temporal)` triple.
*   `set_history_depth(depth)`: Set history data cache length.
*   `configure_sessions(sessions=None, trading_calendar=None)`: Configure session tables and the trading calendar, same format as `run_backtest(sessions=, trading_calendar=)`. A low-level `Engine` (including `use_simple_market()`) also matches by session table and no longer implies round-the-clock trading: without this call, China time zones use the per-asset default tables; pass `sessions={"default": "ALWAYS_OPEN"}` for no session constraint.
*   `session_config`: The effective `(sessions, trading_calendar)`, stored in checkpoints.
*   `trading_day_at(timestamp_ns) -> datetime.date`: Trading day of a moment (after the close belongs to the next trading day). A pure calendar query that ignores the live post-close grace; read-only and callable before or after `run()`; moments outside the `trading_calendar` range raise `ValueError`.
*   `current_trading_day` / `last_settled_trading_day`: The current trading day / the last trading day whose end-of-day settlement has completed; `None` when not yet available.

**Market & Fee Configuration:**

*   `use_simple_market()`: Enable simple market (legacy percent-commission shorthand).
*   `use_simple_market_policy(type, value)`: Enable simple market with an explicit commission mode.
*   `use_china_market()`: Enable China market.
*   `set_stock_fee_rules(commission, stamp_tax, transfer_fee, min_commission)`: Set fee rules.
*   `set_stock_fee_policy(type, value, stamp_tax, transfer_fee, min_commission)`: Set stock commission mode and fee rules.

### `akquant.DataFeed`

`DataFeed` is the engine-facing event source abstraction. Use it when you want explicit control over how data enters the engine.

**Constructors & factories:**

*   `DataFeed()`: Create an empty historical feed.
*   `DataFeed.from_csv(path, symbol)`: Create a feed directly from a CSV file; useful when you want Rust-side row iteration to drive the event stream.
*   `DataFeed.create_live()`: Create a live feed suitable for gateway / market data push scenarios.

**Input methods:**

*   `add_bar(bar)`: Append one `Bar` to the feed.
*   `add_bars(bars)`: Append a batch of `Bar` objects.
*   `add_tick(tick)`: Append one `Tick` to a live feed.
*   `add_arrays(timestamps, opens, highs, lows, closes, volumes, symbol)`: Build bars from arrays and inject them into the feed efficiently; optional `interval_starts=` passes an interval-start column.
*   `add_trading_day_hint(timestamp_ns, trading_day, source)`: Push the trading day reported by the market-data source (live feeds only; calling it on a backtest feed raises `RuntimeError`); it enters the engine in order with the market data. With `trading_calendar=` a mismatch only warns; without it the hint corrects the default calendar (built-in exchange calendar or weekdays) before the affected trading day is opened. Replay can simulate it with `gateway_options={"trading_day_hints": [(ts_ns, date), ...]}`.
*   `add_forming_bar(bar)`: Push a bar that is still forming (live feeds only; raises `RuntimeError` on a backtest feed). It is only used to peek provisional values of base-period indicators declared with `intrabar=True`; it never triggers `on_bar`, matching or history writes. `bar.timestamp` must equal the timestamp of the bucket's future closed bar, and all earlier closed bars of the symbol must already have been pushed with `add_bar`.
*   `sort()`: Sort the current historical feed by event time.

**When to use it:**

*   For normal backtests, prefer `run_backtest(data=...)` with a `DataFrame`, `List[Bar]`, or `DataFeedAdapter`.
*   Use `DataFeed` when you want to reuse the same feed object, switch explicitly between historical and live modes, or wire data into `Engine.add_data(feed)` yourself.
*   If `from_csv(...)` or `add_arrays(...)` encounters invalid floating-point values, Rust emits warnings that flow into AKQuant's Python `logging` pipeline, such as `akquant.data.client` and `akquant.data.batch`.

### `akquant.SessionResolver` {: #akquant-session-resolver }

Trading-session resolver using the same rules as the engine: resolves a moment or a bar interval into `(trading day, session)`. Useful for session and trading-day calculations outside a strategy (e.g. your own data preprocessing).

```python
SessionResolver(
    sessions: Optional[Mapping[str, Union[str, Sequence[Sequence[str]]]]] = None,
    trading_calendar: Optional[List[datetime.date]] = None,
    timezone: str = "Asia/Shanghai",
)
```

*   `sessions` / `trading_calendar`: same as in `run_backtest`; unmatched prefixes use the per-asset defaults (stocks/funds `CN_STOCK`, futures `CN_FUTURES_DAY`, options `CN_OPTION`, others `ALWAYS_OPEN`).
*   `resolve_instant(symbol, timestamp, asset_type=None) -> (date, TradingSession)`: Resolve a moment (tick).
*   `resolve_bar(symbol, timestamp, interval_start=None, asset_type=None) -> (date, TradingSession)`: Resolve a bar interval `(interval_start, timestamp]`; with `interval_start=None` it uses 1ns before the timestamp.
*   `day_bounds(symbol, trading_day, asset_type=None) -> (start_ns, end_ns)`: Trading-day window (start of the first segment, end of the last segment).
*   `trading_blocks(symbol, trading_day, asset_type=None)`: Trading blocks `[(start, end), ...]` (contiguous runs of adjoining segments that are neither break nor closed, e.g. 09:15–11:30 and 13:00–15:00 for A-shares); `block_at(symbol, timestamp, asset_type=None)` returns the block containing a moment.
*   `set_active([(symbol, asset_type), ...])`: Register the symbols in use; the session-level close is the latest close among their tables. `set_option_underlyings({option: underlying})`: options whose underlying is a registered future follow that future's table.
*   `session_day_end(trading_day)`, `session_trading_day(timestamp)`, `is_session_day(day)`, `next_session_day(day)`: Session-level close time, trading day of a moment (night sessions belong to the next trading day), whether a day is a trading day, and the next trading day.
*   `templates()` (static method): Built-in template names. `uses_fallback_calendar`: whether the default calendar is in use (no `trading_calendar` given). `uses_all_days_fallback`: no calendar given and every table in use trades daily (e.g. `ALWAYS_OPEN`), so weekends count as trading days too.
*   All moments are UTC nanoseconds.

```python
import pandas as pd

import akquant as aq

resolver = aq.SessionResolver(sessions={"rb": "CN_FUTURES_NIGHT_23"})
ts = pd.Timestamp("2024-01-05 21:30", tz="Asia/Shanghai").value  # Friday night session
day, session = resolver.resolve_instant("rb2405", ts, aq.AssetType.Futures)
print(day, session)  # 2024-01-08 TradingSession.Continuous (belongs to Monday)
```

### `akquant.WindowAggregator` {: #akquant-window-aggregator }

Single-frequency window aggregator: aggregates a base bar stream into `freq` window bars with the same rules as the engine's `subscribe_bars` (intraday windows split by trading day and trading block, labels never past the block end; daily windows split by trading day and labelled with the trading day's close; weekly `"1w"` and monthly `"1mon"` windows group trading days by calendar week and month and are labelled with the close of the last trading day of that week or month). Useful for reusing the same aggregation rules outside the engine.

```python
WindowAggregator(
    freq: str,
    session_windows: Optional[List[Tuple[str, str]]] = None,
    base_interval_min: Optional[int] = None,
    resolver: Optional[SessionResolver] = None,
    timezone: Optional[str] = None,
    asset_types: Optional[Dict[str, AssetType]] = None,
)
```

*   `freq`: Window period, `"Nmin"` / `"Nh"` / `"1d"` / `"1w"` / `"1mon"`.
*   `session_windows`: Hand-written local trading windows; overrides the session table when given. Usually not needed.
*   `base_interval_min`: Base bar period (minutes); when given, windows close immediately by bar interval.
*   `resolver` / `timezone`: without `resolver`, a default resolver is created for `timezone` (default `"Asia/Shanghai"`); mismatched time zones between the two raise an error.
*   `asset_types`: Symbol → asset type; can also be set one by one with `set_asset_type(symbol, asset_type)`.
*   `update(bar) -> List[Bar]`: Feed one base bar and return the window bars closed by it; `flush()` closes all forming windows; `current(symbol)` shows the forming window.
*   `update_arrays(...)`: Feed a batch of base-bar columns for one symbol and return `(window bars, row → window index)`; `flush=True` closes the forming windows of every symbol in this aggregator, so use a separate aggregator per symbol when mixing it with `update()`.
*   When a bar falls outside every trading block of its symbol's table (e.g. futures with the stock table), a warning is logged once per symbol.

### `akquant.gateway` Custom Broker Registry

You can plug in a custom broker by name through the registry without editing built-in factory branches.

**Registry APIs:**

*   `register_broker(name, builder)`: Register a broker builder.
*   `unregister_broker(name)`: Unregister a broker.
*   `get_broker_builder(name)`: Resolve a broker builder.
*   `list_registered_brokers()`: List currently registered brokers.

**Builder signature:**

```python
def builder(
    feed: DataFeed,
    symbols: Sequence[str],
    use_aggregator: bool,
    **kwargs: Any,
) -> GatewayBundle:
    ...
```

**Example:**

```python
from akquant import DataFeed
from akquant.gateway import create_gateway_bundle, register_broker

register_broker("demo", demo_builder)
bundle = create_gateway_bundle(
    broker="demo",
    feed=DataFeed(),
    symbols=["000001.SZ"],
)
```

## 4. Trading Objects

### `akquant.Order`

*   `id`: Order ID.
*   `symbol`: Instrument symbol.
*   `side`: `OrderSide.Buy` / `OrderSide.Sell`.
*   `order_type`: `OrderType.Market` / `OrderType.Limit` etc.
*   `status`: `OrderStatus.New` / `Filled` / `Cancelled` etc.
*   `quantity` / `filled_quantity`: Order / Filled quantity.
*   `average_filled_price`: Average filled price.

### `akquant.Instrument`

Contract definition (used by the low-level backtest engine and `run_live(instruments=[...])`; in most cases it is built by resolving an `InstrumentConfig`).

```python
Instrument(
    symbol="600000.SH",
    asset_type=AssetType.Stock,
    multiplier=1.0,
    margin_ratio=1.0,
    tick_size=0.01,
    lot_size=100,
    ...
    market=None,                 # "CN" / "HK" / "US" / "OTHER"
    board=None,                  # "main" / "star" / "chinext" / "bse" / "fund" / "bond" / "other"
    enforce_tick_size=None,      # None means True
    enforce_lot_size=None,       # None means True
    enforce_price_limit=None,    # None means True
)
```

Read-only properties:

*   `board`: board name; stripped and lower-cased on construction, blank becomes `None`.
*   `enforce_tick_size` / `enforce_lot_size` / `enforce_price_limit`: the per-instrument validation switches read by the matching layer (all default to `True`); passing `None` to the constructor means `True`, and an explicit `False` disables that validation for the instrument (still bounded by the run-level `MarketRulesConfig.enforce_*` switches).
*   Other common read-only properties: `symbol` / `asset_type` / `multiplier` / `margin_ratio` / `tick_size` / `lot_size` / `min_quantity` / `quantity_step` / `sellable_after_days` / `sellable_after_days_explicit` / `market`.

Methods:

*   `with_sellable_after_days(sellable_after_days) -> Instrument`: return a copy with the resolved T+N rule (the original object is unchanged; applies to stocks/funds only).
*   `with_validation_flags(tick_size, lot_size, price_limit, board) -> Instrument`: return a copy with the resolved validation switches and board (the original object is unchanged); `board` may be `None` and is normalized the same way as in the constructor, with blank treated as `None`.

## 5. Portfolio & Risk

### `akquant.RiskConfig`

Risk configuration.

```python
@dataclass
class RiskConfig:
    active: bool = True
    safety_margin: float = 0.0001
    max_order_size: Optional[float] = None
    max_order_value: Optional[float] = None
    max_position_size: Optional[float] = None
    restricted_list: Optional[List[str]] = None
    max_position_pct: Optional[float] = None
    sector_concentration: Optional[Union[float, tuple]] = None

    # Account Level Risk
    max_account_drawdown: Optional[float] = None
    max_daily_loss: Optional[float] = None
    stop_loss_threshold: Optional[float] = None
```

Account-level field semantics:

*   `max_account_drawdown`: Maximum drawdown limit in 0~1 ratio. Drawdown is measured against historical peak equity; once breached, new order requests are rejected.
*   `max_daily_loss`: Daily loss limit in 0~1 ratio. Loss is measured against equity at the first risk check of the trading day; once breached, new order requests are rejected.
*   `stop_loss_threshold`: Equity stop-loss threshold in 0~1 ratio. If current equity falls below `baseline_equity_at_rule_activation * threshold`, new order requests are rejected.

These three rules, together with the position-percent (`max_position_pct`), total-leverage and sector-concentration rules, share two conventions:

*   **Equity basis**: the same as `get_account()["equity"]`. In a cash account it is cash plus position market value; in a margin account (`account_mode="margin"`) futures positions contribute only their unrealized PnL, not their notional value, since opening a futures position only ties up margin.
*   **Once a rule is breached only risk-increasing orders are rejected; reducing orders pass**: an order on the opposite side of the current position with quantity not exceeding it (closing or trimming a long or short) goes through, otherwise a breached rule would make the position impossible to close. An order larger than the position is split into a closing leg (passes) and an opening leg (rejected). The rules never liquidate by themselves; the strategy has to reduce the position in `on_reject` or a later callback.

Funds-check fields:

*   `option_portfolio_margin`: option portfolio-margin switch, default `False`. When enabled, account margin usage, the pre-order check and resting-order freezing all use the same portfolio formulas: on the same underlying and expiry, bull call spreads, bear put spreads, bear call spreads, bull put spreads, short straddles and short strangles (ETF options and CFFEX index options) are combined by the exchange portfolio formulas, long legs always count at premium market value, and unmatched shorts stay on the single-leg model; resting orders join portfolio recognition at their order price. With the default off, results are identical to the single-leg method.
*   `check_cash`: enable cash/margin checks (default `True`). It controls both the submission gate and the execution gate; `False` lets the account overdraw.
*   `safety_margin`: buffer for the submission gate (default `0.0001`), applied as `available × (1 − safety_margin)`. The execution gate uses no buffer.
*   Buying an option to open (the holder side) ties up the full premium, exactly like buying a stock in a cash account: required funds = premium × contract multiplier × quantity + fees; the order is rejected when available funds fall short, and an order carrying the auto-resize flag is shrunk to the most contracts it can afford. A margin account also requires the full premium (the stock initial margin ratio does not apply). Once held, the premium paid is no longer counted as available funds, and a resting option buy reserves limit price × multiplier × quantity. Writing an option (sell to open) uses the option margin model; buying back a written option releases its margin and needs no extra funds.
*   The submission gate prices the order at a **reference price**: the limit price for limit orders, the last price for market orders. Under `fill_policy=NextOpen()` the last price is the previous bar's close while the real fill is the next bar's open, so when the next bar opens below the previous close (or even flat), a full-size market buy sized at the open is rejected at submission, because the reference price is above the fill price and available funds are also reduced by the safety margin (`Insufficient margin`, with `Required = quantity × reference price + commission` and `Available = available funds × (1 − safety_margin)`). The execution gate checks again at the real fill price. Workarounds: use a limit order priced at the highest price you accept; call `buy(symbol, quantity=None)` so the sizer computes the quantity and the engine shrinks it to whole lots it can afford when funds are short (at both gates; buys with an explicit `quantity` are never resized); use `order_target_value` / `order_target_percent` / `rebalance_weights`, whose buys are resized the same way, so a fully invested rebalance is no longer rejected outright; or size with `reference price × (1 + headroom)` yourself.

Rejection reasons are available in `orders_df.reject_reason`. Execution-time rejections carry an `at execution` marker. If the order was already partially filled (e.g. across several bars under `volume_limit_pct`), only the remainder is rejected: the status becomes `cancelled`, `filled_quantity` and `avg_price` keep the filled part, and the reason is still in `reject_reason`.

### Pre-trade checks: `pre_trade_checks` and `akquant.PreTradeOrder` {: #pre-trade-checks }

Insert your own checks before an order reaches the built-in risk rules (per-order size caps, order rate, self-trade prevention, number of entries, ...). A check is a callable registered through `run_backtest(pre_trade_checks=[...])` or `run_live(pre_trade_checks=[...])`; backtests, paper trading and broker live trading share the same logic.

```python
from typing import Optional

import pandas as pd
from akquant import PreTradeOrder, Strategy, run_backtest


def max_order_quantity(order: PreTradeOrder, strategy: Strategy) -> Optional[str]:
    """At most 500 shares per order: None lets it through, a string rejects it."""
    if order.quantity > 500:
        return f"{order.quantity:g} shares in one order, above the 500 cap"
    return None


class Demo(Strategy):
    def on_bar(self, bar):
        if self.get_position(bar.symbol) == 0 and not self.get_open_orders(bar.symbol):
            self.buy(bar.symbol, 300)  # passes
            self.buy(bar.symbol, 1000)  # rejected by max_order_quantity

    def on_reject(self, order):
        print("rejected:", order.reject_reason)


dates = pd.date_range("2024-01-02", periods=5, freq="B")
data = pd.DataFrame(
    {
        "date": dates,
        "open": 10.0,
        "high": 10.2,
        "low": 9.8,
        "close": 10.0,
        "volume": 1_000_000.0,
        "symbol": "600000.SH",
    }
)
result = run_backtest(
    strategy=Demo,
    data=data,
    symbols="600000.SH",
    pre_trade_checks=[max_order_quantity],
    show_progress=False,
)
print(result.orders_df[["status", "quantity", "reject_reason"]])
```

**Signature of a check**: `check(order, strategy) -> Optional[str]`.

*   `order` is a read-only `PreTradeOrder` (a frozen dataclass; assigning to a field raises). **A check cannot modify the order** — it can only let it through or reject it. To shrink the quantity to fit a limit, do it in the sizer or in the strategy.
*   `strategy` is the strategy instance that placed the order; use its public API to read positions, cash, indicators and open orders (e.g. `strategy.get_position(order.symbol)`, `strategy.get_open_orders()`).
*   Return `None` to let the order through; return a string to reject it. The order's `reject_reason` becomes `"<check name>: <returned string>"`, where the check name is the function name (the class name for other callables).

**Fields of `PreTradeOrder`**:

| Field | Meaning |
| :--- | :--- |
| `symbol` | Symbol |
| `side` | `"buy"` or `"sell"` |
| `quantity` | The resolved quantity (positive). When the order was placed without a quantity: a buy uses the value computed by the sizer; a sell uses the current position in backtests and paper trading, and the available position under broker live trading |
| `price` | The limit price given with the order; `None` when none was given (market orders, stop orders without a limit price) |
| `reference_price` | Reference price: `price` when a limit price was given, otherwise the latest price of the symbol; `None` before any market data has arrived |
| `order_type` | `"market"` / `"limit"` / `"stop_market"` / `"stop_limit"` / `"stop_trail"` / `"stop_trail_limit"` |
| `position_effect` | `"auto"` / `"open"` / `"close"` / `"close_today"` / `"close_yesterday"` |
| `reduce_only` | Whether the order may only reduce the position |
| `tag` | Order tag, an empty string when none was given |
| `owner_strategy_id` | Id of the strategy placing the order: `"_default"` or the explicit `strategy_id` for a single strategy, the slot id for each slot |

**When and in which order checks run**:

*   At the point where the quantity has been resolved and the order has not yet been split into open/close legs, once per logical order as submitted by the user: a reversal that will be split into a close leg and an open leg is seen as one order with the whole quantity (and is a single row in the order table when rejected). `buy` / `sell` / `short` / `cover` / `submit_order` / `order_target*` / `close_position` / `rebalance_*` and the entry order of `place_bracket` all go through the checks.
*   In list order, stopping at the first rejection; later checks are not called.
*   Custom checks run before the strategy-level limits (`strategy_max_*`) and the built-in risk rules. An order rejected by a custom check never reaches them; an order that passes is still subject to them.
*   The fill mode does not change the timing: orders that fill at the next open, and orders placed in `on_tick` under `simulate_ticks`, are checked when submitted.
*   With no checks (not passed, or an empty list) nothing is checked, and behaviour and results are identical to not using the feature.

**How a rejection shows up** (same as a built-in risk rejection):

| Mode | Order | Callbacks | Return value of the order call |
| :--- | :--- | :--- | :--- |
| Backtest, paper | Recorded in the order table with status Rejected and `reject_reason` set to the reason; a `risk` stream event is emitted; one record for the whole order, not split into legs | `on_order` (New), `on_order` (Rejected), `on_reject` | `buy` / `sell` / `submit_order` return a receipt carrying that order id; `order_target*` return that order id |
| Broker live (`broker_live`) | Not sent to the broker; written to the order audit log | `on_order` (Rejected), `on_reject` | An empty receipt with `failure="rejected"`; `order_target*` return `None` |

**When a check fails** (raises, or returns something other than `None` / a string):

*   Backtest: the exception propagates as is (a wrong return type raises `TypeError`) and the backtest stops — configuration and code errors should surface early. If the strategy sets `error_mode` to `"continue"`, exceptions in callbacks are handled per that setting and the order is not placed.
*   Paper and broker live: the session keeps running and that order is rejected, with a reason such as `"<check name>: 检查出错 (ZeroDivisionError: ...)"`, and an ERROR with the traceback is logged — better not to trade than to let orders through while a check is broken.

**Orders that are not checked** (the same in all three modes unless noted):

*   The stop-loss / take-profit child orders of `place_bracket`: in backtests and paper trading the engine generates them after the entry fills; under broker live trading the framework submits them on your behalf after the entry fills. Neither is checked. The entry order is checked.
*   Forced liquidation and expiry handling (generated by the engine in backtests and paper trading).
*   Under broker live trading, the order sent to the broker when a local stop order triggers: the stop order itself was already checked when submitted (see below), so the triggered order is not checked again.
*   In paper mode, orders injected straight into the engine through the external signal channel (`SignalPort`). Under `broker_live`, external signals that are sent to the broker are checked: the check is called on the signal thread, and the `strategy` it receives is the strategy instance the signal channel submits through (the main strategy in a single-strategy session); `order_type` is reported as given by the signal and is `"market"` when the signal gives none (it is not inferred from the price even if one is given).
*   Cancellations.

**Stop orders** (orders with `trigger_price`, trailing stops): in all three modes they are checked once, **when submitted**, and the check sees the stop order itself (`order_type` is `"stop_market"` / `"stop_limit"` etc., `price` is the limit price given with the order); nothing is checked when the stop triggers. Under broker live trading stop orders are kept locally and only sent to the broker when triggered: if rejected at submission the stop is not registered, the strategy receives `on_order` + `on_reject` once, and the receipt is empty with `failure="rejected"`.

**Reducing and closing orders are checked too**:

*   Checks apply to every direction: `close_position`, selling to close and buying to cover are all checked, and a rejection means the position is not closed. A check meant to limit entries should let reducing orders through itself, for example by reading `strategy.get_position(order.symbol)` first and returning `None` for a sell while long or a buy while short (with `position_effect` `"auto"` the order does not say whether it opens or closes, so use the position).
*   Before flattening a position, `close_position` / `order_target*(…, 0)` cancel the symbol's bracket stop-loss / take-profit child orders. With checks registered, the closing order is checked first: if it is rejected the child orders are not cancelled and keep protecting the position; only after it passes are they cancelled and the order placed, and that order is checked only once.

**When writing a check**:

*   Checks should be stateless. The same check object is shared by every strategy of the run (including each slot); with `run_grid_search` / `run_walk_forward` it is also shared across the backtests in single-process mode, while each process has its own copy in multi-process mode. If you do need counters, key them by `order.owner_strategy_id` and keep that sharing in mind.
*   Checks run synchronously in the call stack of the order call, so their run time adds to it; do not place orders from inside a check. Under broker live trading, orders from external signals call the checks on the signal thread, so a stateful check must be thread-safe.
*   These are checks injected at the run entry point for orders submitted through the strategy's public order API (`buy` / `sell` / `submit_order` / `order_target*` and so on); they are not a security boundary against the strategy code itself, and code that bypasses the public API is not constrained.
*   For an order that states `order_type="Market"` and also gives a `price`, the check sees `order_type` `"market"` and `price` set to the given price (the same in every mode); when a strategy order gives no `order_type` it is inferred from whether `price` / `trigger_price` were given (orders from external signals are the exception, see above).

**Notes**:

*   Within the same callback, a rejected order still counts as pending until the callback returns (same as a built-in risk rejection): an `order_target*` call right after it treats it as pending quantity. To place a replacement order, do it in `on_reject` or in the next callback.
*   The checks belong to "this run": they are not checkpointed and do not stay on the strategy instance after the run ends. When resuming with `run_from_checkpoint`, pass `pre_trade_checks` again; without it the resumed segment has no checks. `run_grid_search` / `run_walk_forward` forward it through `**kwargs` to every backtest; with multiple processes (`max_workers > 1`) the checks must be picklable (module-level functions, not lambdas or closures), otherwise a `TypeError` is raised before any task is dispatched.
*   A check written as a lambda shows up as `<lambda>` in the reject reason; prefer a named function.

### Options access and pricing: `self.option` {: #strategy-option }

`self.option` is the strategy's option entry point. It is created on first access, and a strategy that never touches it keeps no per-tick quote cache. Besides reading contracts and positions it provides implied volatility, Greeks, contract selection and delta hedging; backtests, paper sessions and broker-live sessions behave the same way.

Pricing takes the forward price as input: when the underlying is registered with asset type `"FUTURES"` (commodity options) the futures last price is used; for index and ETF options the forward is backed out of same-expiry call and put prices through put-call parity, separately for each expiry. The time to expiry runs from the current market time to 15:00 on the expiry date over a 365-day year; a naive time is treated as UTC. The configuration lives on `self.option`, can be set in `on_start` or any callback, only affects later calls, and invalidates the cache when changed:

*   `self.option.rate`: risk-free rate (continuous compounding, annualised; must be finite), default 0.03.
*   `self.option.price_source`: `"last"` (default, last price) or `"mid"` (bid-ask midpoint; only computed when both the bid and the ask are positive and the bid is not above the ask; needs tick quotes, use `"last"` for pure K-line backtests).
*   `self.option.model`: `"black76"` (default, European) or `"baw"` (American commodity option approximation; computed contract by contract in Python and therefore slow).
*   `self.option.refresh_interval`: interval of the batch computation in seconds of market time, default 1. The first call within the interval prices every registered underlying's chain once and later calls reuse the result; set it to 0 to price only the requested underlyings from the current quotes on every call.

*   `option.expiries(underlying) -> List[int]`: expiry dates (YYYYMMDD) of the registered options on that underlying, ascending and de-duplicated.
*   `option.contracts(underlying, expiry=None, option_type=None) -> List[InstrumentSnapshot]`: registered option contracts of the underlying, optionally filtered by expiry and by `"CALL"` / `"PUT"` (case-insensitive). Sorted by expiry, strike, calls first. Returns an empty list when the underlying has no options; an invalid `option_type` raises `ValueError`. The underlying code is matched exactly as given (case-sensitive, suffix included).
*   `option.chain(underlying, expiry=None) -> pandas.DataFrame`: one row per contract. The original columns are `symbol`, `option_type`, `strike`, `expiry`, `days_to_expiry`, `multiplier`, `last_price`, `position`, `projected_position`, followed by `implied_vol`, `delta`, `gamma`, `vega`, `theta`. Contracts that cannot be priced (no quote, no midpoint under `"mid"`, expired, price not above intrinsic value and so on) have NaN in these columns; use `greeks` for the reason of a single contract.
*   `option.greeks(symbol) -> Dict[str, float]`: returns `delta`, `gamma`, `vega`, `theta`, `rho`, `price`, `implied_vol`. `price` is the price used for pricing (see `price_source`); the Greeks are raw partial derivatives with the same convention as `akquant.option.black76_greeks`. Raises `ValueError` with `<symbol>: <reason>` when it cannot be computed.
*   `option.select(underlying, expiry, delta=None, atm=None, option_type=None) -> InstrumentSnapshot`: exactly one of `delta` and `atm` must be given. With `delta` it picks the contract whose actual delta is closest in absolute difference; with `atm` it picks by strike: `atm=0` is the strike closest to the forward, `atm=1` / `atm=-1` the next higher / lower strike. When a strike has both a call and a put, the call is returned; `option_type` restricts the candidates to `"CALL"` or `"PUT"`.
*   `option.portfolio_greeks(underlying=None) -> Dict[str, float]`: returns `delta`, `gamma`, `vega`, `theta`, `net_position_value`. `delta` includes futures positions (quantity × multiplier) and option positions (quantity × multiplier × option delta); `gamma` / `vega` / `theta` come from options only; `net_position_value` is the net market value of the option positions (quantity × multiplier × pricing price). Positions are projected (settled quantity plus open orders and orders submitted in the current callback). With `underlying` only that underlying is aggregated, otherwise every option and futures position; a scoped aggregation does not include cross-underlying hedges (such as ETF options hedged with index futures), use the unscoped call for that. Raises `ValueError` listing the first five failing contracts when any held option cannot be priced.
*   `option.hedge_delta(symbol, target_delta=0, hedge_symbol=None, hedge_ratio=None) -> int`: aggregates the delta of the option positions of the option's underlying plus the existing position of the hedge symbol (both projected) and returns the quantity to trade (a multiple of `lot_size`, negative means sell); `target_delta=0` hedges to delta neutral. `hedge_symbol` defaults to the option's `underlying_symbol`. Hedging across instruments quoted in different units (for example ETF options with index futures) requires `hedge_ratio`: how many quote units the option underlying moves when the hedge instrument moves 1.0 quote unit (about 0.00064 for 510050.SH near 2.5 and IF near 3900); without it a `ValueError` is raised. An unregistered hedge symbol raises `KeyError`.
*   `option.positions(underlying=None) -> Dict[str, float]`: option positions currently held (non-zero quantity), optionally for one underlying.
*   `option.days_to_expiry(symbol) -> int`: calendar days from the current trading day to expiry, negative once expired; in backtests it follows backtest time. Raises `KeyError` for an unregistered contract and `ValueError` for a non-option.

Also available: `Strategy.get_projected_position(symbol=None) -> float`, the settled position plus open orders and the orders just submitted in the current callback, i.e. where the position will end up. It works for stocks and futures too.

```python
from akquant import Strategy


class OptionChainDemo(Strategy):
    def on_start(self):
        self.option.rate = 0.02
        self.option.price_source = "last"

    def on_bar(self, bar):
        chain = self.option.chain("m2701", expiry=20240228)
        print(chain[["symbol", "implied_vol", "delta", "gamma", "vega", "theta"]])
        call = self.option.select("m2701", 20240228, atm=0)
        print(self.option.greeks(call.symbol))
        print(self.option.portfolio_greeks("m2701"))
        lots = self.option.hedge_delta(call.symbol)
        if lots > 0:
            self.buy("m2701", lots)
        elif lots < 0:
            self.short("m2701", -lots)
```

Notes:

*   In a backtest the registry inside `on_start` is still the preliminary snapshot, so option contracts are only fully readable from the first market callback; there is also no market time yet, so the new `chain` columns and `greeks` cannot be computed there.
*   In live sessions the contract snapshots come from `run_live(instruments=[...])`; option type, strike, expiry and underlying are read from the `Instrument` objects you pass. Contract snapshots are read afresh on every call; pricing results are cached according to `refresh_interval`.

### Option pricing: `akquant.option` {: #option-pricing }

`akquant.option` provides strategy-independent option pricing that can be called from inside or outside a strategy. Every price takes the forward price `forward` as input: for commodity options use the underlying futures price; for index and ETF options back it out of same-expiry call and put prices through put-call parity (`implied_forward`). Arguments accept scalars or broadcastable arrays; all-scalar input returns a `float`, otherwise an `ndarray`. `option_type` accepts `"CALL"` / `"PUT"` / `"C"` / `"P"` (case-insensitive); anything else raises `ValueError`.

*   `black76_price(forward, strike, t, rate, sigma, option_type)`: Black-76 European option price. `t` is the time to expiry in years, `rate` the continuously compounded annual rate, `sigma` the annualised volatility (0.2 means 20%). With `t<=0` or `sigma<=0` it is the discounted intrinsic value; any NaN input gives NaN.
*   `black76_greeks(forward, strike, t, rate, sigma, option_type) -> Dict[str, ...]`: returns `delta`, `gamma`, `vega`, `theta`, `rho`, differentiated with respect to the forward price. All are raw partial derivatives with no per-1% or per-day scaling: `vega` is the price change for a σ change of 1.0 (divide by 100 for per 1%), `theta` runs in natural time, per year (divide by 365 for per day). With `t<=0` or `sigma<=0` only the expiry `delta` is given (±discount factor when in the money, otherwise 0) and the rest are 0; any NaN input makes all five NaN.
*   `implied_vol(price, forward, strike, t, rate, option_type, model="black76", tol=1e-8, max_iter=100)`: implied volatility from an option price, solved within `[1e-6, 5.0]`. It returns `nan` when `t<=0`, forward or strike is not positive, the price is not finite, the time value (price minus the price at volatility 1e-6) does not exceed `tol`, the price is not below the price at 500% volatility, or the solver does not converge within `max_iter`. `model="baw"` inverts the American approximation instead. `max_iter` must be a positive integer, otherwise `ValueError` is raised.
*   `baw_price(forward, strike, t, rate, sigma, option_type)`: American futures option price (Barone-Adesi-Whaley approximation), never below the Black-76 price or the intrinsic value of the same inputs; with `rate<=0` early exercise has no value and it equals `max(Black-76 price, intrinsic value)`. BAW is an approximation; against a high-step binomial tree the deviation is measured at roughly -0.1% to +1.6%. **It is computed contract by contract in Python and is far slower than Black-76**; `implied_vol(model="baw")` prices every contract repeatedly, so estimate the cost before passing large arrays.
*   `implied_forward(strikes, call_prices, put_prices, t, rate) -> float`: takes the strike K where the absolute call-put difference is smallest and returns `F = K + exp(rate*t) * (C - P)`. Strikes whose call or put price is not above 0 are skipped. Raises `ValueError` when there is no valid call/put pair.
*   `year_fraction(start, end) -> float`: time between two `datetime` values in years on a 365-day calendar basis, floored at 0. Naive and aware `datetime` values cannot be mixed.
*   `parse_option_symbol(symbol) -> Optional[OptionSymbol]`: parses futures-exchange option codes (DCE, CZCE, SHFE, INE, GFEX, CFFEX), such as `m2701-C-3100`, `SR701C5700`, `cu2612P94000`. Returns `OptionSymbol(underlying, option_type, strike)`, or `None` when the code is not recognised (numeric ETF option codes, futures codes, and so on). The code carries no expiry date; take it from the contract information.

Black-76 prices, Greeks and implied volatilities are computed in batches in Rust, releasing the GIL, with multiple threads for long arrays.

```python
import datetime as dt

from akquant.option import (
    black76_greeks,
    black76_price,
    implied_vol,
    parse_option_symbol,
    year_fraction,
)

t = year_fraction(dt.datetime(2026, 12, 1, 15), dt.datetime(2027, 1, 15, 15))
price = black76_price(3000.0, 3100.0, t, 0.02, 0.22, "CALL")
iv = implied_vol(price, 3000.0, 3100.0, t, 0.02, "CALL")
greeks = black76_greeks(3000.0, 3100.0, t, 0.02, iv, "CALL")
print(round(iv, 6), round(greeks["delta"], 4))
print(parse_option_symbol("m2701-C-3100"))
```

## 6. Analysis

### `akquant.BacktestResult`

Backtest result object.

**Properties:**

*   `metrics_df`: Performance metrics DataFrame. Core trade-state fields include `closed_trade_count`, `execution_count`, and `open_position_count`.
*   `trades_df`: Trade history DataFrame.
*   `orders_df`: Order history DataFrame. Includes `position_effect`, `reduce_only`, and `created_at_iso` / `updated_at_iso` (UTC ISO strings).
*   `executions_df`: Execution fills DataFrame (prefers Rust IPC/dict fast export path). Includes `position_effect` and `timestamp_iso`; `raw_price` is the matching reference price before slippage, price-limit and `bar_hl` clamping, so `price - raw_price` is the slippage of that fill. It is NaN for fills from a custom matcher that does not provide it and for delivery/expiry fills.

!!! tip "Position effect (`position_effect`)"
    Values are `auto` / `open` / `close` / `close_today` / `close_yesterday` —
    the **same vocabulary** accepted by order submission, so it can be filtered
    directly (e.g. `df[df.position_effect == "close_today"]`).

    With the default `position_effect="auto"`, `buy()` / `sell()` split into
    close and open legs automatically: a flip emits the `close` leg first, then
    the `open` leg. These columns are where that split is visible — in the order
    table at submission time, in the execution table after the fill.
*   `positions_df`: Daily position details.
*   `equity_curve`: Equity curve.
*   `cash_curve`: Cash curve.
*   `margin_curve`: Margin curve (used margin over time).
*   `equity_curve_daily`: Daily end-of-day equity curve.
*   `cash_curve_daily`: Daily end-of-day cash curve.
*   `margin_curve_daily`: Daily end-of-day margin curve.
*   `user_messages`: User-message table (`Strategy.notify`) with the columns `seq` / `ts` / `timestamp_ms` / `symbol` / `key` / `text` / `level` / `data` / `owner_strategy_id`, sorted by the in-session message sequence. `data` is a JSON string, empty when the message carries no fields. With no messages it is an empty table with the same columns as a populated one: `seq` / `ts` / `timestamp_ms` are always `Int64`, while the string columns (`symbol` / `key` / `text` / `level` / `data` / `owner_strategy_id`) are `object` in an empty table.

*   `drawings`: List of strategy drawing objects still alive when the backtest ends (`list[dict]`; structure in the [visualization guide](../guide/visualization.md#strategy-drawings-and-stats-tables)).
*   `drawings_df()`: Drawing objects as a table; `points` / `style` / `table` stay nested. `export_indicators()` output carries `drawings`, and `viz.review(include_drawings=True)` (default) renders them on the review page.
*   `indicator_definitions`: Indicator definition table keyed by `(owner_strategy_id, indicator_key)`. Its last column `freq` is the driving period: `None` means the base feed interval, otherwise the `subscribe_bars` label (e.g. `"1d"`).
*   `viz.review(market_data, ..., indicator_freqs=None, indicator_filter=None)`: Interactive candlestick review page. `indicator_freqs` draws only the indicators whose driving period is in the given collection; its items are `freq` values of the definition table: pass `("1d",)` for a daily review, `(None,)` for base-interval indicators only, `()` for none. It must be a sequence; a bare string (`"1d"`) raises `TypeError`. `indicator_filter` is a predicate that receives the definition row dict and returns whether to draw it; when both are given, both must hold. Neither is passed by default, so everything is drawn. `akquant.lwc.plot_kline_review` / `build_review_payload` take the same arguments.

**Analysis Methods:**

*   `exposure_df(freq="D")`: Portfolio exposure decomposition (net/gross/leverage).
*   `attribution_df(by="symbol", use_net=True, top_n=None)`: Grouped attribution by symbol/tag.
*   `capacity_df(freq="D")`: Capacity proxy metrics (order count, fill rates, turnover).
*   `benchmark_analysis(benchmark=None, curve_freq="raw")`: Return a structured benchmark analysis payload for frontends and APIs.
*   `export_benchmark_analysis(path, benchmark=None, format="json", curve_freq="raw")`: Persist benchmark analysis as JSON or parquet artifacts.
*   `top_reject_reason_types(top_n=10)`: Aggregate reject counts by normalized reject type and include a sample detail row.
*   `orders_by_strategy()`: Strategy-ownership order aggregation by `owner_strategy_id`.
*   `executions_by_strategy()`: Strategy-ownership execution aggregation by `owner_strategy_id`.
*   `get_event_stats()`: Unified stream summary stats (for example `processed_events`, `dropped_event_count`, `callback_error_count`, `backpressure_policy`, `stream_mode`).
*   `report(..., curve_freq="D" | "raw")`: Generate HTML report with daily end-of-day curves by default, or switch back to raw frequency.

```python
orders_by_strategy = result.orders_by_strategy()
executions_by_strategy = result.executions_by_strategy()
benchmark_analysis = result.benchmark_analysis(
    benchmark=benchmark_returns,
    curve_freq="D",
)

# Common benchmark_analysis fields:
# - schema_version, available, reason
# - benchmark.label
# - summary.total_excess / annual_excess / tracking_error (decimals, ×100 for %)
# - summary.information_ratio / beta (dimensionless, no scaling)
# - summary.alpha (decimal, ×100 for %)
# - series[*].date / strategy_return / benchmark_return / excess_return (decimals)
# - series[*].strategy_cum_return / benchmark_cum_return / excess_cum_return (decimals)

# Common columns
# orders_by_strategy:
# - owner_strategy_id, order_count, filled_order_count,
#   ordered_quantity, filled_quantity, ordered_value, filled_value,
#   fill_rate_qty, fill_rate_value
#
# executions_by_strategy:
# - owner_strategy_id, execution_count, total_quantity,
#   total_notional, total_commission, avg_fill_price

event_stats = result.get_event_stats()
# Common fields:
# - processed_events, dropped_event_count, callback_error_count,
#   backpressure_policy, stream_mode, reason
```

---

## 7. Data I/O & Vectorized Compute

### 7.1 `run_backtest` data input types

`run_backtest(data=...)` accepts several inputs, normalized uniformly before entering the engine:

*   `pandas.DataFrame` / `Dict[str, pandas.DataFrame]`
*   `polars.DataFrame` / `polars.LazyFrame` / `pyarrow.Table` (first-class inputs, coerced onto the pandas path at no cost; `polars` is optional: `pip install "akquant[factor]"`)
*   `List[Bar]`
*   `DataFeed` (including the streaming `DataFeed.from_parquet`, see 7.3) / `DataFeedAdapter`

### 7.2 `akquant.write_canonical_parquet`

```python
def write_canonical_parquet(source, path, *, symbol=None) -> Path: ...
```

Normalizes any source (pandas / polars / pyarrow / path / `List[Bar]`) and writes a **streamable (out-of-core)** Parquet: a `timestamp` column (int64 nanoseconds UTC) + `open/high/low/close/volume` (float64) + `symbol` (str), sorted ascending by `timestamp`, zstd-compressed. The output can be streamed with bounded memory by `DataFeed.from_parquet`.

### 7.3 `akquant.DataFeed.from_parquet`

```python
@staticmethod
def from_parquet(path, symbol=None, chunk_size=None) -> DataFeed: ...
```

Creates a **bounded-memory (out-of-core)** streaming feed from a canonical Parquet: data is read from disk in `chunk_size`-row blocks (default 65536), so backtest peak memory is independent of total data size. The Parquet must be sorted ascending by `timestamp`; a `symbol` column enables multi-symbol. See "Data Guide · 2.6".

### 7.4 Vectorized column compute `akquant.vec_*`

Zero-copy, vectorized batch column primitives over `numpy` arrays (complementary to incremental per-bar indicators; suited for evaluating a whole column at once):

| Function | Description |
| :--- | :--- |
| `vec_sma(values, period)` | Simple moving average |
| `vec_ema(values, period)` | Exponential moving average |
| `vec_wma(values, period)` | Weighted moving average |
| `vec_rolling_sum/min/max(values, period)` | Rolling sum / min / max |
| `vec_rolling_std(values, period)` | Rolling sample std (ddof=1) |
| `vec_zscore(values, period)` | Rolling z-score |
| `vec_returns(values)` / `vec_log_returns(values)` | Simple / log returns |
| `vec_cumsum(values)` | Cumulative sum |

Semantics align with pandas (matching NaN positions, `rolling_std` is sample std).

```python
import numpy as np
import akquant as aq

close = np.array([10.0, 11.0, 12.0, 11.0, 13.0])
ma = aq.vec_sma(close, 3)     # first period-1 values are NaN
z = aq.vec_zscore(close, 3)
```
