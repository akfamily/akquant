# Data Preparation and Loading Guide

Data is the cornerstone of quantitative backtesting. As a high-performance backtesting framework, AKQuant has specific requirements for data format and quality. This document details how to prepare, clean, and load data to ensure smooth backtesting.

## 1. Data Format Standard

AKQuant's core engine (Rust) and Python interface layer primarily interact via `pandas.DataFrame` or `List[Bar]`. The most recommended way is to use **Pandas DataFrame**.

Besides pandas, `run_backtest(data=...)` also accepts **`polars.DataFrame` / `polars.LazyFrame` / `pyarrow.Table`** as first-class inputs (internally coerced onto the pandas data path at no cost), so you do not need to call `.to_pandas()` yourself. Polars is an optional dependency: install it with `pip install "akquant[factor]"` (or `pip install polars`); without it only polars inputs and the factor engine are unavailable:

```python
import polars as pl
from akquant import run_backtest

pldf = pl.read_parquet("000001.parquet")
result = run_backtest(data=pldf, strategy=MyStrategy, symbols="000001.SZ")
```

### 1.1 Required Columns

Your DataFrame **must** contain the following columns (column names are case-insensitive but are converted to lowercase internally):

| Column Name | Type | Description |
| :--- | :--- | :--- |
| `date` / `time` / `datetime` | `datetime64[ns]` | Timestamp index. Must be Pandas datetime type. The timestamp is the bar's **interval end** (e.g. the 09:31 minute bar covers (09:30, 09:31]). |
| `open` | `float` | Open price |
| `high` | `float` | High price |
| `low` | `float` | Low price |
| `close` | `float` | Close price |
| `volume` | `float` | Trading volume |
| `symbol` | `str` | Ticker symbol (e.g., "000001", "AAPL") |

**Note:**

1.  **Column Standardization**: It is recommended to rename columns to lowercase English (e.g., `open`, `close`) before passing them in.
2.  **Daily timestamps**: Date-only daily bars (local midnight) are rewritten to that trading day's close (15:00 for A-shares), the bar interval covers the whole trading day, and no `freq` is needed. If the dates include non-trading days (e.g. weekends), a warning is logged once; such a row is assigned to the next trading day after the rewrite, its session is closed and nothing is matched on it, so pending orders fill on the next trading day's bar. This rewrite applies only to DataFrame and Bar-list input; a `DataFeed` is used as-is, so for date-only data pass a DataFrame or a list of Bars instead, or stamp each bar at the trading day's close and pass `freq="1d"`. Daily bars stamped at a non-midnight time of day such as 15:00 are recognized even without `freq`: the engine fills a "timestamp − 24h" bar interval (the same convention as date-only data), so the session is continuous trading and a market order fills at the next bar's open, identical to `freq="1d"`; a warning is logged once recommending an explicit period. The criteria are at least 2 rows per symbol, adjacent timestamps at least 20 hours apart, no row at local midnight, and every time of day that occurs lying outside the continuous session (15:00 in the futures day session does not trigger); the bars need not share one time of day, so data with early closes on half-day sessions is recognized too. A single row, or data mixed with local-midnight or intraday-time rows, is not recognized and is still classified by "1ns before the timestamp". Timestamps are not rewritten: daily bars stamped at a non-close time such as 08:00 or 16:00 also get the interval and fill at the next bar's open (previously they fell in a closed session and orders never filled). Such bars in a caller-built `DataFeed` that carry no interval are recognized and filled the same way; bars with their own `interval_start` are left untouched.
3.  **Minute bars and other periods**: Pass `run_backtest(freq="1min")` etc. to declare the period; the engine then fills each bar's interval start `interval_start`, and `subscribe_bars` windows can close immediately.
4.  **Weekly, monthly, quarterly and yearly bars**: No need to resample first; pass `run_backtest(freq="1w")` (`"1mon"`, `"1q"`, `"1y"` for month, quarter, year). Stamp each bar at the close of the last trading day of its period (e.g. Friday 15:00; for a week cut short by a holiday, the last trading day of that week); date-only data is rewritten to the close first, as above. Each bar's interval runs from the timestamp of the previous bar of the same symbol to its own timestamp, with a nominal length for the first bar (week 7 days, month 31, quarter 92, year 366), so the whole bar is matched in the continuous session: market orders fill at the next bar's open and resting orders are compared with the high and low. Without `freq`, weekly and monthly bars stamped at 15:00 are likewise recognized and get a "timestamp − 24h" interval: the session is continuous trading, market orders fill at the next bar's open and resting orders are compared with the high and low, identical to an explicit period (the engine logs a warning once); the interval length is not the real period, though, so pass `freq` explicitly when the true weekly or monthly span matters. Window periods via `subscribe_bars` are not supported on such data.
5.  **Symbol Column**: **Multi-symbol data must carry a symbol column**, otherwise every symbol's bars are collapsed into a single time series (both indicators and matching results become wrong). The column may be named `symbol`, `股票代码`, `code`, or `ticker` (AKShare's native `股票代码` works as-is, no renaming needed); `symbol` is the recommended choice. When no symbol column is recognized but multiple rows share the same timestamp, the backtest logs a `WARNING` about the degradation to single-symbol. Single-symbol data may omit the column entirely (the engine treats it as one asset and does not warn).

### 1.2 Index

*   The DataFrame index can be a default integer index or a `DatetimeIndex`.
*   If using `DatetimeIndex`, AKQuant automatically treats it as the time column.
*   **Sorting**: Data must be sorted by time in **ascending** order (Old -> New).

---

## 2. Data Loading Examples

### 2.1 Loading from CSV

This is the most common method. Assume you have a `data.csv` file.

```python
import pandas as pd
from akquant import run_backtest

# 1. Read CSV
df = pd.read_csv("data.csv")

# 2. Convert Time Column
# Ensure the time column is datetime type, not string
df['date'] = pd.to_datetime(df['date'])

# 3. Ensure Correct Column Names
# Assume CSV columns are "Date", "Open", ...
df.columns = [c.lower() for c in df.columns]

# 4. Add Symbol Column (if not in CSV)
if 'symbol' not in df.columns:
    df['symbol'] = "DEMO_TICKER"

# 5. Sort
df = df.sort_values('date').reset_index(drop=True)

# 6. Pass to Backtest
# result = run_backtest(data=df, ...)
```

### 2.2 Using AKShare (China A-Shares)

[AKShare](https://github.com/akfamily/akshare) is a powerful open-source financial data interface library.

```python
import akshare as ak
import pandas as pd

# 1. Download Data (Example: Forward Adjusted)
# Sina source, symbol needs a market prefix (sh/sz/bj); adjust="qfq" (forward adjusted)
# Returns English columns date/open/high/low/close/volume/...; volume is in shares
df = ak.stock_zh_a_hist_sina(symbol="sz000001", start_date="20200101", end_date="20231231", adjust="qfq")

# 2. Type Conversion
df['date'] = pd.to_datetime(df['date'])
df['symbol'] = "000001"

# 3. Filter Columns
df = df[["date", "open", "high", "low", "close", "volume", "symbol"]]
```

### 2.3 Using yfinance (US Stocks)

```python
import yfinance as yf

# 1. Download Data
df = yf.download("AAPL", start="2020-01-01", end="2023-12-31")

# yfinance returns MultiIndex columns (if multiple tickers) or Capitalized columns
# Simplified here for single stock
df.columns = [c.lower() for c in df.columns]
df = df.reset_index() # Turn Date index into column
df = df.rename(columns={"date": "date"}) # Ensure it is date

df['symbol'] = "AAPL"
```

### 2.4 Using DataFeedAdapter with Multi-Timeframe Aggregation

If you want a single entry that combines data loading and timeframe transformation, use `DataFeedAdapter` directly:

```python
import akquant as aq

base = aq.CSVFeedAdapter(path_template="/data/{symbol}.csv")

feed_15m = base.resample(freq="15min", emit_partial=False)  # engine window aggregation, same as subscribe_bars
feed_1h = base.replay(
    freq="1h",
    align="session",            # session (engine windows) | global (pandas wall clock)
    emit_partial=False,
    # No session_windows: split by the symbol's session-table trading blocks, same as subscribe_bars
)

result = aq.run_backtest(
    data=feed_1h,
    strategy=MyStrategy,
    symbols="000001",
    show_progress=False,
)
```

Parameter semantics:

*   `resample` and `align="session"` use the engine window aggregator (the same implementation as `subscribe_bars` and `BarGenerator`): intraday windows are split by trading day and trading block, day/week/month windows by trading day; `freq` accepts `Nmin`/`Nh`/`1d`/`1w`/`1mon` (also `1D`/`1W`/`1ME`) and is fixed to right-closed, right-labelled windows.
*   `align="session"`: Partition by trading day and trading block (by the symbol's session table by default); hand-written `session_windows` are also passed to the engine aggregator (overriding the session table).
*   `align="global"`: Aggregate on the pandas wall clock in the request timezone without trading-day/session partitioning; accepts any pandas frequency and `label`/`closed`, and rejects session-related options.

### 2.5 Using `DataFeed` Directly

If you want explicit control over how data enters the engine, you can work with `DataFeed` directly instead of normalizing everything into a `DataFrame` first:

```python
import akquant as aq

feed = aq.DataFeed.from_csv("/data/000001.csv", "000001.SZ")

result = aq.run_backtest(
    data=feed,
    strategy=MyStrategy,
    symbols="000001.SZ",
    show_progress=False,
)
```

For live scenarios, create a writable live feed:

```python
import akquant as aq

feed = aq.DataFeed.create_live()
feed.add_tick(aq.Tick(...))
```

Notes:

*   `DataFeed.from_csv(...)` is a good fit when you want AKQuant to read a CSV-backed event stream directly.
*   `DataFeed.from_parquet(...)` fits **bounded-memory (out-of-core) streaming backtests over very large datasets** (see 2.6).
*   `add_bar(...)`, `add_bars(...)`, and `add_arrays(...)` fit cases where you already have normalized market objects or arrays on the Python side.
*   If CSV or array inputs contain invalid floating-point values, Rust emits warnings that are forwarded into AKQuant's Python `logging` pipeline instead of failing silently.

### 2.6 Very Large Datasets: Out-of-Core Streaming Backtests

When the data is too large to fit in memory at once (e.g. years of whole-market minute bars), use a **streaming Parquet feed**: data is read from disk in chunks, and the backtest's **peak memory is independent of total data size** (bounded memory).

First, use `write_canonical_parquet` to normalize any source (pandas / polars / pyarrow / `List[Bar]`) into a streamable Parquet (a `timestamp` column of int64 nanoseconds UTC, sorted ascending, zstd-compressed; a `symbol` column enables multi-symbol naturally):

```python
import akquant as aq

# any source -> canonical parquet (multi-symbol, single file globally sorted by time)
aq.write_canonical_parquet(df, "market.parquet")
```

Then feed it to the backtest via `DataFeed.from_parquet`:

```python
import akquant as aq

feed = aq.DataFeed.from_parquet("market.parquet", chunk_size=65536)
result = aq.run_backtest(
    data=feed,
    strategy=MyStrategy,
    symbols=["000001.SZ", "600000.SH"],  # multi-symbol
    show_progress=False,
)
```

Notes:

*   The canonical Parquet must be **sorted ascending by `timestamp`**; `write_canonical_parquet` sorts it for you.
*   `chunk_size` controls how many rows are read at a time (default 65536) — roughly the memory ceiling.
*   Multi-symbol just means one file sorted by time with a `symbol` column; the streaming source emits bars across symbols in time order.
*   In streaming mode **results still accumulate in memory** (equity curve, trades, etc.); the data side is bounded, while engine throughput is a separate optimization dimension.
*   `scripts/stress_out_of_core.py` in the repo measures peak memory empirically.

---

### 2.7 Tick Input

Besides a list of `Bar`, `run_backtest(data=...)` accepts three more shapes:

*   **Bars only**: `data=[Bar, Bar, ...]` (the existing usage).
*   **Ticks only**: `data=[Tick, Tick, ...]`.
*   **Mixed list**: `data=[Bar, Tick, ...]` in any order — AKQuant splits them and sorts each group by timestamp before feeding the engine.

```python
import akquant as aq

# Timestamps must be real nanoseconds. The Bar/Tick constructors multiply any
# timestamp below 1e10 by 1e9, so a small integer like 100 is silently rewritten.
ticks = [
    aq.Tick(timestamp=1704164400_000000000, price=10.00, volume=100, symbol="600000"),
    aq.Tick(timestamp=1704164403_000000000, price=10.02, volume=200, symbol="600000"),
    aq.Tick(timestamp=1704164407_000000000, price=10.01, volume=150, symbol="600000"),
]


class TickStrategy(aq.Strategy):
    def on_start(self):
        self.set_history_depth(5)

    def on_tick(self, tick):
        prices = self.get_history(2, tick.symbol, "close")
        print(tick.symbol, tick.price, prices)


result = aq.run_backtest(
    data=ticks,
    strategy=TickStrategy(),
    symbols=["600000"],
    show_progress=False,
)
```

**What ticks-only mode can and cannot do:**

*   `on_tick` fires; `on_bar` does **not**.
*   `get_history` / `get_history_fields` / `get_history_timestamps` / `get_history_df` / `get_rolling_data` all work and return a **series of trade prices**: ticks now live in their own history series (no longer sharing a buffer with bars), so omitting `freq` — unambiguous in a ticks-only session, so it is not required — is equivalent to the `freq='tick'` read path; `get_history(count, symbol, "close")` gives you the most recent trade prices. `get_history_timestamps(freq='tick')` (or omitting `freq` in a ticks-only session) gives the per-tick times; in a ticks-only session `get_history_df(..., include_timestamp=True)` with `freq` omitted also attaches the per-tick time column.
    That series is still stored internally as a degenerate bar (`open=high=low=close=price` — a storage-layer holdover from once sharing the bar layout), but `field` is only validated in Python when you pass `freq='tick'` explicitly: requesting `open`/`high`/`low` then raises `ValueError` (a tick has no real high/low/open — the usable fields are `price`/`close`/`volume`). `get_history_df` / `get_rolling_data` always pull the full OHLCV set, so calling them with an explicit `freq='tick'` always raises; in a ticks-only session, omit `freq` instead, or use `get_history(freq='tick', field='price')`. If the symbol also has a bar source (see the `freq` aggregation below, or the dual-stream notes for `get_history` under `akquant.Strategy` in the [API reference](../reference/api.md)), omitting `freq` resolves by the callback you are currently in (bars inside `on_bar`, ticks inside `on_tick`); outside the market-data callbacks (e.g. `on_timer`) it raises because both series coexist — pass `freq='tick'` / `freq='bar'` explicitly.
*   Incremental indicators (any object with `update()` passed to `self.I(...)`, e.g. `self.I(aq.SMA(20), ...)`) work in **single-value** mode: `source` of `open`/`high`/`low`/`close` all return the trade price, `volume` returns the per-trade volume; `close_volume` mode works too.
*   When an incremental indicator's `input_mode` is `"hl"` / `"hlc"` / `"ohlc"`, a tick's high and low are both the trade price, so ATR, range, and similar H/L-dependent indicators would be permanently 0 on such data. If that symbol **also** has a bar source (mixed input, or `freq` aggregation below), those indicators are driven by the bars and work normally while ticks are silently skipped for them. Only when a symbol has **nothing but ticks for the entire session** does AKQuant raise `StrategyConfigurationError` (a `ValueError` subclass) at session end — that is the case where the result really would be a misleading constant 0, so it fails loudly instead. The exception propagates to the `run_backtest` caller; it is not swallowed into a log.
*   Any input containing a `Tick` (**ticks-only or mixed alike**) combined with a **declared vectorized precomputed indicator** (i.e. `self.I(PrecomputedIndicator(...))`) raises `ValueError`: normalized tick input flows through the `DataFeed` branch, which does not build the DataFrame precomputed indicators need. The guard has two conditions and both must hold: "is there a tick" (independent of whether bars are present too) and "was a vectorized precomputed indicator actually declared" (strategies that only pass incremental indicators are unaffected). Use incremental indicators instead — the error message points at `self.I(aq.SMA(20), ...)` — or aggregate with `freq`.

**Aggregating ticks into bars with `freq`:**

```python
result = aq.run_backtest(
    data=ticks,
    freq="1min",
    strategy=MyStrategy(),
    symbols=["600000"],
    show_progress=False,
)
```

With `freq`, the raw ticks still reach `on_tick` as usual, and the aggregated bars additionally reach `on_bar` — giving you full OHLC semantics and every indicator, including H/L-dependent ones like ATR. Key points:

*   The vocabulary matches `feed_adapter.resample(freq=...)`, but tick aggregation only supports **whole minutes** (`"1min"` / `"5min"` / `"1h"`). Sub-minute or non-integer periods such as `"30s"` raise `ValueError` and point you at `feed_adapter.replay(freq=..., align="global")` — no silent rounding. (For bar data, `freq` declares the period and also accepts `"1d"` as well as `"1w"`, `"1mon"`, `"1q"`, `"1y"`; see Section 1.1 of this page.)
*   The adapter declares **per-trade** volume semantics (each `Tick.volume` is that single trade's volume, not a running total), and the aggregator sums every tick's volume in the interval directly into the synthesized bar's `volume`.
*   Buckets are right-closed: the interval is `(S, E]`, so a tick exactly on the minute `E` belongs to the bar ending there (a 09:31:00 tick belongs to the 09:30–09:31 bar). Bucket edges follow trading sessions: stocks, funds and options count from the start of continuous trading (09:30, 13:00) and never span the lunch break, so `freq="60min"` yields 10:30, 11:30, 14:00 and 15:00 — the same bars as `subscribe_bars("1h")` and the live gateways. Opening call auction ticks join the first bar; with `freq="1min"` they form their own bar stamped 09:30. Futures, custom session tables and ticks outside trading sessions are bucketed on the clock. A synthesized bar is stamped at the **interval end E** and carries `interval_start = S`, not at the start. Backtests put synthesized bars and their source ticks into the same feed and then sort by timestamp; with an interval-start stamp the bar would sort **ahead of** the ticks that formed it, and the strategy would read high/low/close values from trades that had not happened yet. Stamping at the interval end guarantees the bar is never earlier than any of its source ticks.
*   In a backtest whose data ends mid-interval, trailing ticks that do not complete a full period produce no bar (backtests do no final flush). When a live gateway sees no tick of the next interval for a while, it emits the bar 2 seconds after the interval end; the closing bar is the exception: it also takes ticks within `day_close_delay − 5` seconds after the close and is emitted 2 seconds after that window ends (see the [API Reference](../reference/api.md#live-timezone-sessions)). With dual tick + bar streams, the symbol's grace ticks reach the strategy before this closing bar, so the closing bar (stamped at the close) arrives after ticks with later timestamps and callback timestamps step back once.

See [examples/68_backtest_tick_demo.py](https://github.com/akfamily/akquant/blob/main/examples/68_backtest_tick_demo.py) for a runnable comparison of both modes.

---

## 3. Multi-Symbol Data

If you need to backtest multiple stocks simultaneously (e.g., a market-wide selection strategy), there are two ways to pass data:

### Method A: Single DataFrame (Recommended)

Concatenate data for all stocks into one large DataFrame.

```python
# Assume df_a, df_b are data for two stocks
df_all = pd.concat([df_a, df_b])

# Must sort by time! AKQuant is an event-driven engine that pushes data by time flow
df_all = df_all.sort_values(['date', 'symbol'])

# run_backtest(data=df_all, ...)
```

### Method B: Dictionary (Dict of DataFrames)

```python
data_map = {
    "AAPL": df_aapl,
    "MSFT": df_msft
}

# run_backtest(data=data_map, ...)
# The engine internally merges and sorts them automatically
```

---

## 4. Advanced Topics

### 4.1 Warmup Period

When calculating technical indicators (e.g., MA60, MACD), the `warmup_period` mechanism allows the strategy to "digest" a portion of historical data before official trading begins.

*   **Issue**: If a strategy needs to calculate MA60 on the first day but receives data starting exactly from the backtest start date, the first 59 days cannot produce indicator values.
*   **Solution**: Ensure the provided data starts earlier than `start_time`.
*   **Configuration**: Set `warmup_period = 60` in the strategy. The engine lets **each symbol accumulate its own** 60 bars solely for updating indicators, without triggering `on_bar` trading logic during that window.
*   **Multi-symbol**: the threshold is counted **independently per symbol** — symbol A starts trading as soon as it has accumulated 60 bars on its own, without waiting for symbol B. Because of this, set `warmup_period` directly from the indicator window (e.g. `self.warmup_period = self.params.long_window + 1`); it does **not** need to be multiplied by the number of symbols.

### 4.2 Fetching History (`get_history`)

In a strategy, you can fetch historical market data for the past N days at any time.

*   `self.get_history(n, symbol, field)`: Returns a `numpy.ndarray` — a **safe snapshot copy** of the Rust rolling buffer (not zero-copy: the underlying store is a mutable ring buffer, so a view would dangle after the next Bar; it is returned as a copy). The window is usually small, so the copy cost is negligible.
*   `self.get_history_fields(n, symbol, fields)` / `self.get_history_df(n, symbol)`: Fetch multiple fields in a single FFI crossing, avoiding the per-field call overhead; behavior is identical to calling `get_history` per field.
*   `self.get_history_df(n, symbol)`: Returns a `pd.DataFrame`, convenient for Pandas calculations.
*   `self.get_history_timestamps(count, symbol=None, freq=None)`: Returns a timezone-aware `pd.DatetimeIndex` aligned row by row with history values; supports bars, ticks and all subscribed window periods (`Nmin`/`Nh`/`1d`/`1w`/`1mon`), with the same `freq` semantics as `get_history`.
*   `self.get_history_df(n, symbol, *, include_timestamp=False)`: Returns a `pd.DataFrame`, convenient for Pandas calculations. By default it is the unchanged five-column OHLCV frame with a `RangeIndex`; `include_timestamp=True` inserts a strategy-timezone `timestamp` column first and keeps the `RangeIndex`.

**Note**: `get_history` fetches data **prior to the current moment**, excluding the current Bar (to avoid look-ahead bias). If you need the current Bar's data for calculation, append it manually.

Fetching timestamps and a DataFrame with a timestamp column (weekly windows require `subscribe_bars("1w")` first):

```python
class WeeklyLabelStrategy(Strategy):
    def on_start(self) -> None:
        self.subscribe_bars("1w")

    def on_bar(self, bar: Bar) -> None:
        # Aligned row by row with get_history; left-padded with NaT during warmup
        labels = self.get_history_timestamps(3, bar.symbol, freq="1w")
        closes = self.get_history(3, bar.symbol, "close", freq="1w")
        # Equivalent: put the timestamp column first in the DataFrame
        df = self.get_history_df(3, bar.symbol, freq="1w", include_timestamp=True)
        if len(df) and df["timestamp"].iloc[-1] == labels[-1]:
            print(df, closes[-1])
```

### 4.3 Timezone

AKQuant internally uses UTC timestamps uniformly.
If your data is in local time (e.g., Beijing Time), please specify `timezone="Asia/Shanghai"` in `run_backtest`.
If you call `ParquetDataCatalog.read(start_time=..., end_time=...)` directly, naive boundary values and a naive stored index both follow the same `timezone` rule and default to `Asia/Shanghai` when not provided explicitly.
For more details, refer to the [Timezone Handling Guide](../advanced/timezone.md).

### 4.4 Joining External Data by Availability Time (Point-in-Time Join)

External data such as sentiment scores, filings, earnings or ratings carries two times: the **date it describes** and the **moment it was actually obtained**. Joining it to bars by date can attach a record that appeared after the close to that day's bar, so the backtest uses information that was not yet known (look-ahead bias).

Join by availability time instead: each bar matches only the latest record obtained **before the bar ends**. You need two things:

*   **The bar's end time**: a daily bar's timestamp is only a date, so add a timezone-aware column yourself (e.g. 15:00 local time for China A-share daily bars).
*   **The record's observation time**: stamp each record when it is captured (UTC recommended), append-only, never rewritten. A provider's reporting date or aggregation window is not an availability time and must not be used for the join.

```python
import pandas as pd

# bars: timestamp/open/high/low/close/volume/symbol
bars["bar_end"] = (
    (bars["timestamp"] + pd.Timedelta(hours=15))
    .dt.tz_localize("Asia/Shanghai")
    .dt.tz_convert("UTC")
)

# snapshots: symbol / observed_at (UTC capture time) / sentiment (nullable)
joined = pd.merge_asof(
    bars.sort_values("bar_end"),
    snapshots.sort_values("observed_at")[["symbol", "observed_at", "sentiment"]],
    left_on="bar_end",
    right_on="observed_at",
    by="symbol",                      # match per symbol
    direction="backward",             # look back only
    allow_exact_matches=False,        # observed strictly before the bar ends
    tolerance=pd.Timedelta(days=3),   # stop carrying stale records forward
)

# The backtest only needs OHLCV plus numeric columns; drop the join helpers
data = joined.drop(columns=["bar_end", "observed_at"]).sort_values(
    ["symbol", "timestamp"]
)
```

Rules of thumb:

*   A record captured at 15:05 does not match that day's bar closing at 15:00; it takes effect from the next bar.
*   Unmatched bars, and bars matched to a record with no score, are both `NaN`; a measured `0` stays `0`. Do not merge the two with `fillna(0)`.
*   `merge_asof` requires both sides sorted ascending by the join key, in the same timezone.

The joined numeric columns travel with each bar into the engine and are read from `bar.extra` in the strategy:

```python
import math

def on_bar(self, bar):
    score = bar.extra.get("sentiment", float("nan"))
    if math.isnan(score):
        return  # no usable score for this bar
    ...
```

Orders placed in `on_bar` on that basis fill on the next bar under the default matching rules, so the timeline stays consistent. A complete runnable comparison, including the join-by-date counterexample, is in [82_point_in_time_join.py](https://github.com/akfamily/akquant/blob/main/examples/82_point_in_time_join.py).
