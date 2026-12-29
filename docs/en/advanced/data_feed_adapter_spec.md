# Data Feed Adapters (DataFeedAdapter)

A data feed adapter wraps "load data for one symbol and time range" in an object that you pass straight to `run_backtest(data=...)`, so you don't have to assemble one big DataFrame first. The backtest calls its `load()` once per symbol in `symbols`.

Two built-in adapters read CSV/Parquet files from a path template; you can also implement the protocol yourself to read from a database or an API. For resampling and replay (`resample` / `replay`), see the "offline data orchestration" section of [Multi-Timeframe Feed API](multi_timeframe_feed_api.md).

## Minimal example

One CSV file per symbol, with `{symbol}` as the placeholder:

```python
import akquant as aq

feed = aq.CSVFeedAdapter(path_template="/data/{symbol}.csv")

result = aq.run_backtest(
    data=feed,
    strategy=MyStrategy,
    symbols=["600000", "000001"],
    start_time="2024-01-02 10:00",
    end_time="2024-01-02 11:00",
)
```

`run_backtest` calls `feed.load(...)` once for each symbol in `symbols`, passing `start_time` / `end_time` in the request, and merges the returned frames into multi-symbol data. The built-in adapters clip to that range (both ends inclusive).

## Protocol

```python
from dataclasses import dataclass
import pandas as pd

@dataclass(frozen=True)
class FeedSlice:
    symbol: str
    start_time: pd.Timestamp | None = None
    end_time: pd.Timestamp | None = None
    timezone: str | None = None

class DataFeedAdapter(Protocol):
    name: str
    def load(self, request: FeedSlice) -> pd.DataFrame: ...
```

- `run_backtest` only checks for a callable `load` method; any object that has one is treated as an adapter.
- `FeedSlice.start_time` / `end_time` come from the `run_backtest` arguments of the same name (`None` if not given); `timezone` comes from `run_backtest(timezone=...)` (`None` if not given, treated as `Asia/Shanghai`).
- **Clipping is the adapter's job**: the engine does not filter adapter output by `start_time` / `end_time` again. If a custom adapter ignores those fields, everything it returns is backtested.
- `load()` must return a `pandas.DataFrame`, otherwise `TypeError` is raised; an empty frame skips that symbol.

## Returned data

- **Time**: a `DatetimeIndex`; the built-in adapters promote one of the `date`, `timestamp`, `datetime`, `time` columns to the index. Naive timestamps are interpreted in the run's timezone.
- **Required columns**: `open`, `high`, `low`, `close`, `volume`; a missing column raises `ValueError`.
- **Symbol column**: optional. Without a `symbol` column the whole frame belongs to the requested symbol; with one, rows are grouped by it.
- **Unrequested symbols**: when `symbols` is given explicitly, symbols in the returned data that are not in `symbols` are dropped with a warning, so they cannot bypass the symbol whitelist.

## Built-in adapters

| Class | Reads with | Arguments |
|---|---|---|
| `CSVFeedAdapter` | `pd.read_csv` | `path_template` (containing `{symbol}`), `read_kwargs` (passed to the reader) |
| `ParquetFeedAdapter` | `pd.read_parquet` | same |

Both normalise columns and time, and clip to the `FeedSlice` range. You can call `load()` on its own to inspect the data:

```python
df = feed.load(aq.FeedSlice(symbol="600000"))
```

## Custom adapters

Subclass `BasePandasFeedAdapter` to reuse column normalisation (`normalize`), time clipping with the same timezone rules as the built-ins (`_clip_time_range`), and `resample` / `replay`:

```python
import pandas as pd
import akquant as aq
from akquant.feed_adapter import BasePandasFeedAdapter

class MyDbAdapter(BasePandasFeedAdapter):
    name = "my_db"

    def __init__(self, conn):
        self.conn = conn

    def load(self, request: aq.FeedSlice) -> pd.DataFrame:
        frame = pd.read_sql(
            "SELECT date, open, high, low, close, volume FROM bars WHERE code = %s",
            self.conn,
            params=(request.symbol,),
        )
        data = self.normalize(frame, request.symbol)
        return self._clip_time_range(
            data, request.start_time, request.end_time, request.timezone
        )
```

Subclassing is optional: any object with a `name` attribute and a `load()` following the rules above works.

### US daily bars from an HTTP API

An API may accept **dates** even when a `FeedSlice` ends partway through a session.
This example requests the dates in New York, labels each bar at 16:00 local time,
then clips to the exact bounds. A slice ending at 15:59 excludes that day's close.
The label is conservative on early closes. Use an exchange calendar if you need
the actual close time.

The example uses `requests` and the [SoSoValue candles API](https://sosovalue.com/developer/docs/reference/v3-candles).
Set `SOSO_API_KEY` in your environment using a key with daily candle access from
[SoSoValue Develop](https://sosovalue.com/developer). Each `load` makes one request
per page. Prices are adjusted for splits and retain cash dividend gaps. The adapter
stops on provisional bars or warnings so a backtest cannot silently use a preliminary close.

<!-- --8<-- [start:daily-feed] -->
```python
import math
import os
import re
from datetime import date

import pandas as pd
import requests
from akquant.feed_adapter import BasePandasFeedAdapter, FeedSlice

NY = "America/New_York"


def local_time(t):
    return t.tz_localize(NY) if t.tz is None else t.tz_convert(NY)


class DailyFeed(BasePandasFeedAdapter):
    name = "sosovalue_daily"

    def load(self, request: FeedSlice) -> pd.DataFrame:
        if request.timezone != NY or request.start_time is None or request.end_time is None:
            raise ValueError("Set the New York timezone and both time bounds")
        start, end = local_time(request.start_time), local_time(request.end_time)
        if not start <= end or not re.fullmatch(r"[A-Z][A-Z0-9]*(?:[.-][A-Z])?", request.symbol):
            raise ValueError("Use an ascending range and a US ticker such as AAPL")
        url = f"https://openapi.sosovalue.com/openapi/v3/instruments/{request.symbol}.US/candles"
        key = os.environ["SOSO_API_KEY"].strip()
        if not key or not key.isascii() or not key.isprintable():
            raise ValueError("Invalid SOSO_API_KEY")
        first, last = start.date(), end.date()
        rows = {}
        while True:
            response = requests.get(
                url, headers={"x-soso-api-key": key},
                params={
                    "interval": "1d", "order": "asc", "from": first, "to": last,
                    "price_type": "official_close", "adjust": "back", "adjust_scope": "split",
                },
                timeout=15, allow_redirects=False,
            )
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}")
            page = response.json()
            if str(page.get("code")) != "0" or page.get("warnings"):
                raise ValueError("Check data coverage and adjustment warnings")
            candles = page["data"]["candles"]
            if not isinstance(candles, list):
                raise ValueError("Invalid candle list")
            for bar in candles:
                day = date.fromisoformat(bar["trade_date"])
                if bar.get("provisional", False) is not False:
                    raise ValueError("Retry after the session is final")
                if not first <= day <= last or day in rows:
                    raise ValueError("Unexpected or duplicate session")
                values = [float(bar[c]) for c in self.required_columns]
                open_, high, low, close, volume = values
                if not all(map(math.isfinite, values)) or volume < 0:
                    raise ValueError("Invalid OHLCV")
                if not (0 < low <= open_ <= high and low <= close <= high):
                    raise ValueError("Inconsistent OHLC range")
                rows[day] = values
            paging = page.get("pagination") or {}
            if not paging.get("next_cursor"):
                if paging.get("has_more"):
                    raise ValueError("Missing date cursor")
                break
            cursor = date.fromisoformat(paging["next_cursor"])
            if not candles or not max(rows) < cursor <= last:
                raise ValueError("Invalid date cursor")
            first = cursor

        index = pd.DatetimeIndex([pd.Timestamp(d).replace(hour=16) for d in rows], tz=NY)
        frame = pd.DataFrame(rows.values(), index=index, columns=self.required_columns)
        data = self.normalize(frame.sort_index(), request.symbol)
        return self._clip_time_range(data, start, end, NY)


feed = DailyFeed()
window = FeedSlice("AAPL", pd.Timestamp("2025-03-03"), pd.Timestamp("2025-03-14 16:00"), NY)
bars = feed.load(window)
print(bars.tail())
```
<!-- --8<-- [end:daily-feed] -->

Use `trade_date` for the session label. Converting the daily UTC midnight anchor
to New York time would put the bar on the previous date. In ascending order,
the date cursor is already the next inclusive `from` value.

To reuse the feed in `run_backtest`, pass `data=feed`, `symbols=["AAPL"]`,
`freq="1d"`, `timezone=NY` and both time bounds. Set `end_time` to 16:00 or later
to include the last session.

## Limitations

- **English column names only**: the built-in normalisation does not recognise Chinese column names such as `日期` or `开盘`. For data with Chinese column names (e.g. from AKShare), rename them in `load()`, or pass a DataFrame to `run_backtest` directly (the DataFrame path does recognise them).
- **No caching**: the source is read again on every backtest.
- **Errors propagate as-is**: a missing file raises `FileNotFoundError` without extra hints.
- **Backtest only**: `run_live` does not accept adapters; live market data comes from market gateways.
- **Extra columns are passed through, not used**: numeric columns beyond OHLCV (e.g. `adj_factor`) appear in `bar.extra`, but the engine does not use them for price adjustment; adjust prices in your data source.
