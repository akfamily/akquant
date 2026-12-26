# Multi-Timeframe Strategies: Three Paths

AKQuant currently offers three independent multi-timeframe paths, each covering a
different scenario and none replacing the others:

1. **`subscribe_bars` (recommended)**: engine-native — Rust aggregates windows
   directly from base bars; the same code works for both backtest and live.
2. **`BarGenerator`**: an in-strategy Python runtime helper you feed bar-by-bar.
3. **`feed.resample` / `feed.replay`**: offline data orchestration — the
   multi-frequency feeds are prepared before they are ever handed to
   `run_backtest`.

## Which One to Use

| Path | Fits | Backtest | Live | Feeds `get_history`/indicators | Daily label convention |
| --- | --- | --- | --- | --- | --- |
| `subscribe_bars` (recommended) | Declarative in-strategy multi-timeframe subscription | Yes | Yes | Yes, via `get_history(freq=)` / `self.I(freq=)` | Trading-day close |
| `BarGenerator` | In-strategy manual aggregation, no engine configuration needed | Yes | Yes | No — only the bar delivered to the callback is available | Trading-day close (same aggregator as `subscribe_bars`) |
| `feed.resample` / `feed.replay` | Offline data orchestration before `run_backtest` | Backtest only | No | Requires a synthetic symbol; timestamps are user-defined | User-defined |

## `subscribe_bars` Usage

Declare the subscription inside the strategy's `__init__` (subscriptions are
only accepted there; the table is frozen once the engine starts):

```python
from akquant import Bar, Strategy


class FiveMinuteTrend(Strategy):
    """Print the last 3 closes on every 5-minute window close."""

    def __init__(self) -> None:
        super().__init__()
        # No session_windows: split by the symbol's session-table trading blocks
        self.subscribe_bars("5min")
        self.count = 0

    def on_start(self) -> None:
        self.set_history_depth(50)
        print(f"base freq self.freq = {self.freq!r}")

    def on_window_bar(self, bar: Bar) -> None:
        self.count += 1
        closes = self.get_history(3, bar.symbol, "close")  # auto-resolves to 5min
        print(
            f"[5min] {self.format_time(bar.timestamp)} "
            f"C={bar.close:.2f} last3={closes.round(2).tolist()}"
        )

    def on_stop(self) -> None:
        print(f"received {self.count} 5-minute window bars")
```

A full runnable example is available at
[examples/71_native_multi_timeframe_live.py](https://github.com/akfamily/akquant/blob/main/examples/71_native_multi_timeframe_live.py)
(live/replay) and
[examples/14_multi_frequency.py](https://github.com/akfamily/akquant/blob/main/examples/14_multi_frequency.py)
(backtest).

Key API:

- `subscribe_bars(freq, callback=None, symbols=None, *, session_windows=None)`:
  declares a subscription. `freq` accepts integer minutes (`"Nmin"`), integer
  hours (`"Nh"`), daily (`"1d"`), weekly (`"1w"`), or monthly (`"1mon"`). `symbols=None` means all symbols. Without
  `session_windows` (recommended), windows are split by the trading blocks of
  the symbol's session table: the opening call auction joins the morning block
  (A-shares 09:15–11:30) and the closing call auction shares the afternoon
  continuous block (13:00–15:00); intraday windows never span blocks: the built-in stock, fund and option session tables count from the start of continuous trading in each block and merge the opening call auction into the first window (A-share 1h: 10:30, 11:30, 14:00, 15:00, as charting software does); other session tables (futures, custom) label by the local clock ceiled to the period, never past the block end (index futures 1h: 10:00, 11:00, 11:30, 14:00, 15:00); daily windows
  are split by trading day (night sessions belong to the next trading day) and
  labelled with the trading day's close; weekly and monthly windows group
  trading days by calendar week (starting Monday) and calendar month and are
  labelled with the close of the last trading day of that week or month (a
  holiday-shortened week is labelled on its last trading day), and a Friday
  night session follows its trading day into the next week. Hand-write `session_windows` only to
  override the session table.
- `callback`: when omitted, closed window bars are routed to the strategy's
  `on_window_bar(bar)`; passing a specific function (as in example 14's
  `on_daily`) routes that subscription there instead and `on_window_bar` is
  not triggered for it.
- `on_window_bar(bar)`: the default window callback; `bar.freq` carries the
  window's period label (e.g. `"5min"`, `"1d"`).
- `current_window(symbol, freq)`: peeks at the in-progress, not-yet-closed
  window snapshot for a symbol (callable only from inside a market data
  callback); it never fires a callback.
- `get_history(count, symbol, field, freq=)` / `get_history_multi(...)` /
  `self.I(..., freq=)`: pass an already-subscribed
  window period label as `freq` to read that period's history; inside a
  window callback `freq` can be omitted (it resolves to the current callback's
  period automatically).

## Close Timing: Immediate vs. Delayed

When a window closes depends on whether the **base data frequency**
(`self.freq`) is known:

- **Base frequency known** (backtest passes `run_backtest(freq=...)`, or a
  live/replay market gateway declares `metadata["freq"]`, see example 71): the
  window closes and dispatches in the **same step**, right after the `on_bar`
  call of the base bar that closes it (zero delay).
- **Base frequency unknown** (e.g. a backtest fed a plain bar `DataFrame`
  without `freq=` and not a `list[Tick]` input): the engine cannot tell
  whether the next base bar has already crossed into a new window, so the
  window only closes once the **next base bar that falls into a new window**
  arrives (one bar late), and a one-time `WARNING` is logged at configuration
  time. The trading day's last windows (the daily window and the intraday
  windows of the block containing the close) do not wait for the next day:
  they close before end-of-day settlement and are dispatched before
  `on_after_trading`. Session splitting only gets trading-block boundaries
  right — it does not make a window close immediately; immediate closing
  depends solely on whether the base frequency is known. Example 14 passes
  `run_backtest(freq="1min")`, so its windows close immediately.

## Warming up daily, weekly and monthly windows from daily bars

By default window history can only be aggregated from base bars while running: with 1-minute base data, a 20-period indicator on monthly bars needs 20 months of minute data before it has a value. A backtest can supply that history from ready-made daily bars instead:

```python
run_backtest(
    data=minute_data,            # only needs to cover the backtest range
    freq="1min",
    strategy=MyStrategy,
    window_preload={"1d": daily_data},   # daily bars before the backtest range
)
```

- The only accepted key is `"1d"`. Daily bars can produce weekly and monthly bars; weekly bars cannot produce monthly ones (a week may span two months), and intraday windows such as hourly need little history, so warm those up with base data (pass base data from before `start_time`).
- Data shapes: a long table with a symbol column, `{symbol: DataFrame}` or `List[Bar]`; a single DataFrame without a symbol column requires `symbols` to name exactly one symbol. Date-only daily bars are treated as stamped at that trading day's close; other stamps are assigned to the trading day they fall in.
- Effect: writes `"1d"` window history, aggregates `"1w"` and `"1mon"` windows into history, and drives `self.I(..., freq=)` indicators. It fires no `on_bar` / `on_window_bar` callbacks, matches no orders, writes no base-interval history and does not count toward `warmup_period`.
- Seam: daily bars not earlier than the first base bar are dropped; those trading days are aggregated from base data and are never counted twice. The weekly and monthly windows still forming at the seam are kept and continued by base bars. For example, with daily bars through Tuesday and minute bars from Wednesday, the weekly bar closing on Friday covers all five days.
- With several symbols the cut is made at the earliest base bar across all of them: a symbol whose base data starts later does not get the daily bars in between.
- Missing trading days between the daily bars and the base data raise no error; the window history simply lacks those days.
- Price adjustment and units must match the base data; the framework does not check.
- Date-only bars on non-trading days and bars outside the trading calendar are skipped with a warning.
- `run_from_checkpoint` does not support this.

When the caller cannot know in advance whether the strategy subscribes to these windows (a backtest platform, for example), `window_preload` can be a function that fetches on demand:

```python
def fetch_daily(symbols, freq, count):
    # freq is always "1d"; count is the suggested number of daily bars
    return load_daily(symbols, end=backtest_start, limit=count)

run_backtest(data=minute_data, freq="1min", strategy=MyStrategy, window_preload=fetch_daily)
```

- It is called once, and only when a strategy subscribes to `"1d"`, `"1w"` or `"1mon"` windows; otherwise nothing is fetched.
- `symbols` are the symbols of this run (`symbols=` when given, otherwise the symbols in the data). `count` is computed the same way as the live automatic warm-up described below.
- The return value takes the same shapes as the value of `{"1d": ...}`: a long table with a symbol column, `{symbol: DataFrame}` or `List[Bar]`. It may hold more or fewer bars; bars not earlier than the first base bar are dropped as usual.
- Exceptions raised by the function propagate, so a backtest never continues silently without the warm-up; to degrade, catch inside the function and return an empty list.
- `run_grid_search` accepts it too: before dispatching, a strategy instance is built for each of the first 64 parameter combinations; if none subscribes to these windows nothing is fetched, otherwise the function is called once with the largest suggested count and the daily bars are shared by all combinations. The function is never sent to worker processes and need not be picklable; when the strategy is not a `Strategy` subclass (functional strategies) no warm-up happens and a warning is logged.
- The "indicator period" in the suggested count also comes from feeding a fresh copy of each declared indicator until it is ready, so periods taken from strategy parameters (such as `SMA(self.params.n)`) are covered.

In live sessions (`run_live`) you do not have to prepare daily bars yourself: when the market source offers a per-period history fetcher on `GatewayBundle.period_history_provider` and any strategy subscribes to `"1d"`, `"1w"` or `"1mon"` windows, daily bars are fetched from it at startup.

- Count: `min(10000, ceil(max(30, 1.5 * indicator period) * trading days per coarsest subscribed period))` per symbol, counting a week as 5 and a month as 23 trading days. The indicator period is the maximum of each strategy's inferred warmup and the number of bars the `self.I(..., freq=)` indicators declared in `__init__` need to become ready (found by feeding a fresh copy). Subscribing to monthly bars with a 20-period indicator fetches `30 * 23 = 690` daily bars.
- `preload_bars=0` turns the automatic warm-up off; `run_live(window_preload={"1d": daily_data})` supplies the daily bars directly and the source is not called.
- Alongside base-interval preload (`preload_history` / `history_provider`): for each symbol only daily bars earlier than its first preloaded base bar are used. Base history usually starts in the middle of a trading day; when the base history runs through the end of that day, the day is taken from the daily bar instead of being built from a partial set of base bars. Symbols without base history use daily bars earlier than the current time.
- When history is replaced during the session (`replace_history`, `history_refresh="pre_open"`), the daily, weekly and monthly windows before the new data are rebuilt from the daily bars kept by the session. The automatic refresh refetches daily bars as well so that price adjustment matches the new history; if that fails, or the daily bars came from `window_preload`, the old ones are reused with a warning.
- A failed fetch only logs a warning; the session starts and windows build up from live bars.

## Limits

- `freq` only accepts integer minutes (`"Nmin"`), integer hours (`"Nh"`),
  daily (`"1d"`), weekly (`"1w"`), and monthly (`"1mon"`) — no seconds,
  multi-week, multi-month, quarterly, or yearly periods; use `feed.resample`
  for those. Month cannot be written as `"1m"` or `"1M"`.
- Weekly and monthly windows rely on the trading calendar to know the last
  trading day of the week or month: they close immediately at that day's close
  (or at that day's end-of-day when data stops before the close). Without a
  usable calendar (e.g. beyond calendar coverage) they fall back to grouping
  by the local date's week or month, labelled with the close of the trading
  day of the last base bar, and close only when the first bar of the next week
  or month arrives.
- An unfinished weekly or monthly window force-closed at the end of a backtest
  or session keeps the label of the last trading day of that week or month,
  which may be later than the last base bar.
- When the base data itself is weekly, monthly, quarterly, or yearly
  (`run_backtest(freq="1w")` etc.), window periods cannot be declared.
- The window period must be strictly greater than the base data frequency, or
  `subscribe_bars` raises `ValueError` at engine configuration time.
- Multiple subscriptions of the same period with overlapping symbol scopes
  must use identical `session_windows`, or a `ValueError` is raised (the same
  period + same `session_windows` with one all-symbols generic subscription
  plus one symbol-specific subscription is fine — both callbacks fire).
- `extra` fields are not aggregated into window bars.
- Window bars are **never** used by the matching engine for fills — they are
  informational only; the strategy still needs to place orders from
  `on_bar` (or other base market data callbacks).
- Closed bars are always stamped at the interval end E and carry
  `interval_start = S`, bucketed right-closed `(S, E]` (backtest tick
  aggregation and bars synthesized by the CTP/klinedata gateways follow the
  same rule), so multi-timeframe aggregation is never misaligned by the
  timestamp convention.
- Replay's `gateway_options={"freq": ...}` only declares the base frequency
  (`self.freq` and immediate window closing); it does not fill
  `interval_start` on replayed bars. Supply it yourself via
  `Bar(..., interval_start=...)` if you need the interval start.
- When one symbol is fed external bars of two periods at the same moment
  (e.g. 1min and 5min), an order submitted on the 1min bar may be matched by
  the same-moment 5min bar against its earlier interval. Feed only one base
  period and aggregate higher periods with `subscribe_bars`.
- At session end (backtest completion, or live/replay session termination),
  the engine flushes any still-open tail window and fires one callback for
  it; orders placed there have no further chance to fill in a backtest. If a
  `save_checkpoint()` taken after that flush is later resumed via
  `run_from_checkpoint()`, the tail interval re-forms as a new window bar with
  the same label (the history series will show two bars with the same label —
  this is known, deliberate behavior, not a bug).

## Migrating Off the Synthetic-Symbol Pattern

Before engine-native multi-timeframe shipped,
[examples/14_multi_frequency.py](https://github.com/akfamily/akquant/blob/main/examples/14_multi_frequency.py)
stitched together a daily series with a "synthetic symbol": it manually
`resample`d the same minute data into daily bars, gave them a fake code like
`000001.SZ_1D`, and had the strategy branch on `bar.symbol` to separate the
two series — plus a manual +15 hour timestamp shift to avoid colliding with
the minute data's timestamps. Now:

```python
self.subscribe_bars("1d", callback=self.on_daily)
self.daily_sma = self.I(
    aq.SMA(self.ma_window), name="daily_sma", source="close", freq="1d"
)
```

No more synthetic symbol, no more manual resample/timestamp shifting — the
daily window is aggregated directly from base bars by the Rust engine and
dispatched through the `on_daily` callback. See example 14's module docstring
and git history for the full before/after comparison.

## Offline Data Orchestration: `feed.resample` / `feed.replay`

`feed.resample`/`feed.replay` is an **offline** approach: multi-frequency
feeds are constructed ahead of time at the backtest data layer and then
passed to `run_backtest(data=...)` — essentially multi-feed orchestration
specific to backtesting. **Live trading is not supported.** It fits scenarios
where multi-frequency data must be fully prepared before it reaches the
engine.

### API

```python
resampled = feed.resample(
    freq="15min",
    agg={"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"},
    label="right",
    closed="right",
)

replayed = feed.replay(
    freq="1h",
    align="session",
    day_mode="trading",
    emit_partial=False,
)
```

Prefer omitting `session_windows`: windows are then split by the symbol's session-table trading blocks, matching `subscribe_bars` bar for bar; hand-written `session_windows` use the previous implementation and are not aligned with engine windows.

### Current Minimal Delivery

- `BasePandasFeedAdapter` supports:
  - `resample(freq, agg=None, label="right", closed="right", emit_partial=True, sessions=None, trading_calendar=None, asset_type=None, base_interval_min=None)`
  - `replay(freq, align="session", emit_partial=False, agg=None, label="right", closed="right", session_windows=None, sessions=None, trading_calendar=None, asset_type=None, base_interval_min=None)`
- Both return adapter objects that can be passed directly to `run_backtest(data=...)`.
- By default `resample` buckets on the pandas `resample` wall clock (converted to the request timezone and back to the source timezone), with no trading-session partitioning; passing any of `sessions`/`trading_calendar`/`asset_type`/`base_interval_min` routes it through the same window aggregator as `replay(align="session")` (split by trading day and trading block, parameters mean the same as in `run_backtest`). Leaving them all unset keeps the previous behavior.
- `replay(align="global")` buckets timezone-aware input in the request timezone, matching `resample` (no longer in the source's own timezone).
- `replay(align="session")` (without `session_windows`) and `replay(align="day", day_mode="trading")` use the same window aggregator as the engine's `subscribe_bars`, so for the same data and session table they produce the same windows as `subscribe_bars` and `BarGenerator`:
  - Intraday windows (`Nmin`/`Nh`) are split by (trading day, trading block): the built-in stock, fund and option session tables count from the start of continuous trading in each block and merge the opening call auction into the first window (A-share 1h: 10:30, 11:30, 14:00, 15:00, as charting software does); other session tables (futures, custom) label by the local clock ceiled to the period, never past the block end (index futures 1h: 10:00, 11:00, 11:30, 14:00, 15:00).
  - Daily windows (`1D`) are split by trading day (night session belongs to the next trading day) and labelled at the trading-day close.
  - `sessions`, `trading_calendar` and `asset_type` mean the same as in `run_backtest` (default: stock); `base_interval_min` is the source bar period in minutes, inferred from the modal timestamp spacing when omitted.
  - OHLCV comes from the aggregator; other `agg` columns (or columns whose default aggregation is overridden) are grouped by the window the aggregator assigned to each row.
  - With `emit_partial=False`, a window whose data does not reach its label is dropped when it is the last window of its trading day (or of the data).
  - The default `align="session"` cuts by the A-share block table in China timezone (the request `timezone` defaults to `Asia/Shanghai`), so lunch-break and after-close rows are not merged into trading-hour windows. For non-China markets or 24h data, pass `FeedSlice(timezone=...)` explicitly, plus `sessions=` / `asset_type=` as needed (e.g. night futures: `sessions={"au": "CN_FUTURES_NIGHT_0230"}, asset_type="futures"`).
  - Rows with NaN in any of open/high/low/close are dropped before aggregation; NaN volume counts as 0.
- Block clamping only applies to the default `label="right", closed="right"` with `freq` of `Nmin`/`Nh`/`1D`; anything else keeps the previous pandas `resample` implementation (partitioned by local date).
- `session_windows` hand-writes intraday sessions (for example, before/after lunch break); an end earlier than the start means the session crosses midnight (e.g. `("21:00", "02:30")`). Manual sessions use the previous implementation and are not aligned bar-for-bar with engine windows.
- `align` currently supports:
  - `session`: partition by trading day and trading block, or by manual `session_windows`.
  - `day`: partition by day without `session_windows`, with configurable `day_mode`.
  - `global`: aggregate on the full timeline without day/session partitioning.
- `day_mode` currently supports:
  - `trading`: partition by the symbol's trading day (night session belongs to the next trading day).
  - `calendar`: partition by UTC calendar day.

### Semantics

#### resample

- Input: the raw `Bar`/`Tick` stream.
- Output: a bar stream aggregated at the target frequency.
- Default aggregation:
  - `open=first`
  - `high=max`
  - `low=min`
  - `close=last`
  - `volume=sum`
- Boundary: defaults to `label=right, closed=right`.

#### replay

- Input: high-frequency data.
- Output: an event stream replayed at the low-frequency clock.
- `align=session`: aligned to trading-session boundaries.
- `emit_partial=False`: unfinished windows are not emitted.

### Event Alignment Strategy

- Unified timezone: internally UTC, converted to local timezone for display.
- Session-first: day boundaries and lunch breaks follow the market session.
- Gap handling:
  - Price columns follow "no fill for no trade".
  - Volume defaults to 0.

### Consistency Checks

- Compared against pandas `resample` with matching parameters.
- Alignment tolerance is limited to floating-point precision.
- Backtest and live streams share the same aggregation implementation.

## Runtime Aggregation (BarGenerator)

`BarGenerator` is a **runtime** approach: the aggregation logic lives inside
the strategy and is fed bar-by-bar as a stream, with no offline data
orchestration involved. Backtest and live trading call the exact same
`update_bar` — strategy code doesn't need to distinguish which mode it's
running under.

Under the hood `BarGenerator` wraps the same Rust window aggregator used by the
engine's `subscribe_bars` (also available directly as
`akquant.WindowAggregator`), so it produces identical windows for the same data
and session table: intraday windows are split by (trading day, trading block); the built-in stock, fund and option session tables count from the start of continuous trading in each block and merge the opening call auction into the first window (A-share 1h: 10:30, 11:30, 14:00, 15:00, as charting software does); other session tables (futures, custom) label by the local clock ceiled to the period, never past the block end (index futures 1h: 10:00, 11:00, 11:30, 14:00, 15:00); daily windows are split by
trading day (night session belongs to the next trading day) and labelled with
the trading-day close. Window bars carry `freq` and `interval_start`.

The key difference from `subscribe_bars`: bars aggregated by `BarGenerator`
**never** enter the `get_history`/incremental-indicator system — only the bar
delivered to the callback is available.

Minimal usage:

```python
from akquant import BarGenerator, Strategy


class MyStrategy(Strategy):
    def __init__(self):
        super().__init__()
        # Aggregate 1-minute bars into 5-minute bars, callback on close
        self.bg = BarGenerator(self.on_5m, 5, "minute")

    def on_bar(self, bar):
        # Same call for both backtest and live
        self.bg.update_bar(bar)

    def on_5m(self, bar):
        # Received the aggregated 5-minute bar; write your signal logic here
        ...

    def on_stop(self):
        # Force-close the trailing partial window on shutdown, otherwise
        # the last incomplete window is dropped
        self.bg.flush()
```

- `window`/`interval` combine to form the target period (e.g.
  `BarGenerator(cb, 15, "minute")`, `BarGenerator(cb, 1, "hour")`,
  `BarGenerator(cb, 1, "day")`); `"day"` only supports `window=1`.
- `timezone` (default `"Asia/Shanghai"`), `sessions`, `trading_calendar` and
  `asset_type` (default stock; a `{symbol: asset_type}` mapping keyed by the
  full symbol is also accepted) mean the same as in `run_backtest` and decide
  each symbol's session table and trading days. For non-China markets (US
  stocks, crypto, ...) pass `timezone` explicitly (e.g. `"America/New_York"`,
  `"UTC"`); otherwise windows are cut by the A-share session table. Non-China
  timezones default to all-day continuous trading.
- `base_interval_min` is the period (minutes) of the bars you feed. When given,
  a window closes as soon as a bar's interval end reaches the window label
  (e.g. the 11:30 one-minute bar closes the 11:30 window); otherwise it closes
  only when the next bar falling into a new window arrives.
- `session_windows` hand-writes trading sessions that override the session
  table; usually not needed, since the default splits by the symbol's
  session-table trading blocks. For example `session_windows=[("09:30", "11:30"), ("13:00", "15:00")]`; an end
  earlier than its start means the session crosses midnight.
- `current(symbol)` peeks at the in-progress, not-yet-closed window snapshot
  for a symbol without triggering a callback — useful for intraday display.
- Multiple symbols aggregate independently of each other.

A full runnable example is available at
[examples/65_bar_generator.py](https://github.com/akfamily/akquant/blob/main/examples/65_bar_generator.py).
