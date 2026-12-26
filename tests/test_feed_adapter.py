from typing import Any, cast

import akquant
import pandas as pd
import pytest
from akquant.feed_adapter import BasePandasFeedAdapter


class InMemoryFeedAdapter(BasePandasFeedAdapter):
    """In-memory adapter for feed adapter tests."""

    name = "memory"

    def __init__(self, frame: pd.DataFrame) -> None:
        """Store source frame."""
        self.frame = frame.copy()

    def load(self, request: akquant.FeedSlice) -> pd.DataFrame:
        """Return sliced data by symbol and time range."""
        frame = self.frame[
            self.frame["symbol"].astype(str) == str(request.symbol)
        ].copy()
        normalized = self.normalize(frame, str(request.symbol))
        return self._clip_time_range(
            normalized, request.start_time, request.end_time, request.timezone
        )


class OneShotBuyStrategy(akquant.Strategy):
    """Submit a single buy order on first bar."""

    def __init__(self) -> None:
        """Initialize state."""
        self._submitted = False

    def on_bar(self, bar: akquant.Bar) -> None:
        """Submit order once."""
        if self._submitted:
            return
        self.buy(symbol=bar.symbol, quantity=1)
        self._submitted = True


def _make_minute_frame(symbol: str = "TEST") -> pd.DataFrame:
    """Build deterministic minute-level frame."""
    times = pd.date_range("2024-01-01 09:31:00", periods=6, freq="min", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": times,
            "open": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
            "high": [10.5, 11.5, 12.5, 13.5, 14.5, 15.5],
            "low": [9.5, 10.5, 11.5, 12.5, 13.5, 14.5],
            "close": [10.2, 11.2, 12.2, 13.2, 14.2, 15.2],
            "volume": [100, 110, 120, 130, 140, 150],
            "symbol": [symbol] * 6,
        }
    )


def test_feed_resample_aggregates_ohlcv() -> None:
    """Resample should aggregate OHLCV with default rules."""
    adapter = InMemoryFeedAdapter(_make_minute_frame("RES"))
    resampled = adapter.resample(freq="5min", emit_partial=False)
    result = resampled.load(akquant.FeedSlice(symbol="RES"))

    assert len(result) == 1
    row = result.iloc[0]
    assert float(row["open"]) == 10.0
    assert float(row["high"]) == 14.5
    assert float(row["low"]) == 9.5
    assert float(row["close"]) == 14.2
    assert float(row["volume"]) == 600.0
    assert str(row["symbol"]) == "RES"


def test_feed_replay_defaults_drop_partial_tail() -> None:
    """Replay should default to non-partial output."""
    adapter = InMemoryFeedAdapter(_make_minute_frame("REP"))
    replayed = adapter.replay(freq="5min")
    result = replayed.load(akquant.FeedSlice(symbol="REP"))

    assert len(result) == 1
    assert float(result.iloc[0]["close"]) == 14.2


def test_feed_replay_session_align_drops_partial_each_day() -> None:
    """Replay session alignment should drop partial tail for each session."""
    day1 = _make_minute_frame("S1")
    day2 = _make_minute_frame("S1").copy()
    day2["timestamp"] = day2["timestamp"] + pd.Timedelta(days=1)
    data = pd.concat([day1, day2], axis=0, ignore_index=True)

    adapter = InMemoryFeedAdapter(data)
    replayed = adapter.replay(freq="5min", align="session", emit_partial=False)
    result = replayed.load(akquant.FeedSlice(symbol="S1"))

    assert len(result) == 2
    assert float(result.iloc[0]["volume"]) == 600.0
    assert float(result.iloc[1]["volume"]) == 600.0


def test_feed_replay_session_windows_override_session_table() -> None:
    """Manual session_windows are passed to the engine window aggregator."""
    morning_times = pd.date_range(
        "2024-01-01 11:10:00",
        periods=20,
        freq="min",
        tz="Asia/Shanghai",
    )
    afternoon_times = pd.date_range(
        "2024-01-01 13:00:00",
        periods=10,
        freq="min",
        tz="Asia/Shanghai",
    )
    timestamps = list(morning_times) + list(afternoon_times)
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": [10.0 + i * 0.1 for i in range(len(timestamps))],
            "high": [10.2 + i * 0.1 for i in range(len(timestamps))],
            "low": [9.8 + i * 0.1 for i in range(len(timestamps))],
            "close": [10.1 + i * 0.1 for i in range(len(timestamps))],
            "volume": [100.0] * len(timestamps),
            "symbol": ["SH"] * len(timestamps),
        }
    )
    adapter = InMemoryFeedAdapter(frame)
    request = akquant.FeedSlice(symbol="SH", timezone="Asia/Shanghai")

    replay_default = adapter.replay(freq="15min", align="session", emit_partial=False)
    default_result = replay_default.load(request)

    replay_split = adapter.replay(
        freq="15min",
        align="session",
        emit_partial=False,
        session_windows=[("09:30", "11:30"), ("13:00", "15:00")],
    )
    split_result = replay_split.load(request)

    replay_merged = adapter.replay(
        freq="1h",
        align="session",
        emit_partial=False,
        session_windows=[("09:30", "15:00")],
    )
    merged_result = replay_merged.load(request)

    assert list(pd.DatetimeIndex(default_result.index).strftime("%H:%M")) == [
        "11:15",
        "11:30",
        "13:00",
    ]
    assert split_result.equals(default_result)
    # 手写时段覆盖时段表：午休不再切块，11 点后的数据并入 12:00 窗口
    merged_labels = pd.DatetimeIndex(merged_result.index).strftime("%H:%M")
    assert list(merged_labels) == ["12:00", "13:00"]


def test_feed_replay_session_windows_naive_data_defaults_to_shanghai() -> None:
    """Naive replay input should follow Shanghai like `load_bar_from_df`."""
    morning_times = pd.date_range("2024-01-01 11:10:00", periods=20, freq="min")
    afternoon_times = pd.date_range("2024-01-01 13:00:00", periods=10, freq="min")
    timestamps = list(morning_times) + list(afternoon_times)
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": [10.0 + i * 0.1 for i in range(len(timestamps))],
            "high": [10.2 + i * 0.1 for i in range(len(timestamps))],
            "low": [9.8 + i * 0.1 for i in range(len(timestamps))],
            "close": [10.1 + i * 0.1 for i in range(len(timestamps))],
            "volume": [100.0] * len(timestamps),
            "symbol": ["SH_NAIVE"] * len(timestamps),
        }
    )
    adapter = InMemoryFeedAdapter(frame)

    replayed = adapter.replay(
        freq="15min",
        align="session",
        emit_partial=False,
        session_windows=[("09:30", "11:30"), ("13:00", "15:00")],
    )
    result = replayed.load(
        akquant.FeedSlice(symbol="SH_NAIVE", timezone="Asia/Shanghai")
    )

    labels = pd.DatetimeIndex(result.index).strftime("%H:%M")
    assert list(labels) == ["11:15", "11:30", "13:00"]


def test_feed_slice_time_range_respects_request_timezone_on_naive_input() -> None:
    """Naive source timestamps should honor `FeedSlice` request timezone."""
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2024-01-02 12:00:00", "2024-01-02 13:00:00", "2024-01-02 14:00:00"]
            ),
            "open": [10.0, 11.0, 12.0],
            "high": [10.5, 11.5, 12.5],
            "low": [9.5, 10.5, 11.5],
            "close": [10.2, 11.2, 12.2],
            "volume": [100.0, 100.0, 100.0],
            "symbol": ["UTC_BOUNDARY"] * 3,
        }
    )
    adapter = InMemoryFeedAdapter(frame)

    result = adapter.load(
        akquant.FeedSlice(
            symbol="UTC_BOUNDARY",
            start_time=pd.Timestamp("2024-01-02 13:00:00", tz="UTC"),
            timezone="UTC",
        )
    )

    assert len(result) == 2
    assert list(result.index) == [
        pd.Timestamp("2024-01-02 13:00:00"),
        pd.Timestamp("2024-01-02 14:00:00"),
    ]


def test_feed_replay_global_align_keeps_cross_session_bins() -> None:
    """Global align should aggregate across intraday session boundaries."""
    morning_times = pd.date_range(
        "2024-01-01 11:10:00",
        periods=20,
        freq="min",
        tz="Asia/Shanghai",
    )
    afternoon_times = pd.date_range(
        "2024-01-01 13:00:00",
        periods=10,
        freq="min",
        tz="Asia/Shanghai",
    )
    timestamps = list(morning_times) + list(afternoon_times)
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": [10.0 + i * 0.1 for i in range(len(timestamps))],
            "high": [10.2 + i * 0.1 for i in range(len(timestamps))],
            "low": [9.8 + i * 0.1 for i in range(len(timestamps))],
            "close": [10.1 + i * 0.1 for i in range(len(timestamps))],
            "volume": [100.0] * len(timestamps),
            "symbol": ["GLB"] * len(timestamps),
        }
    )
    adapter = InMemoryFeedAdapter(frame)
    replayed = adapter.replay(freq="15min", align="global", emit_partial=False)
    result = replayed.load(akquant.FeedSlice(symbol="GLB", timezone="Asia/Shanghai"))

    assert len(result) == 3


def test_feed_replay_rejects_session_windows_when_align_not_session() -> None:
    """Replay should reject session windows unless align is session."""
    adapter = InMemoryFeedAdapter(_make_minute_frame("BAD"))
    with pytest.raises(ValueError, match="session_windows"):
        adapter.replay(
            freq="5min",
            align="global",
            session_windows=[("09:30", "11:30")],
        )


def test_feed_trading_day_vs_global_calendar_day() -> None:
    """Trading-day resample vs global clock day (replay align='global')."""
    # 日盘 14:00 与夜盘 21:30（北京时间）同属自然日 1 月 2 日，但夜盘归下一交易日。
    timestamps = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-01-02 14:00:00", tz="Asia/Shanghai"),
            pd.Timestamp("2024-01-02 21:30:00", tz="Asia/Shanghai"),
        ]
    )
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": [10.0, 11.0],
            "high": [10.2, 11.2],
            "low": [9.8, 10.8],
            "close": [10.1, 11.1],
            "volume": [100.0, 120.0],
            "symbol": ["DAY"] * 2,
        }
    )
    adapter = InMemoryFeedAdapter(frame)
    request = akquant.FeedSlice(symbol="DAY", timezone="Asia/Shanghai")

    trading_result = adapter.resample(
        freq="1D",
        emit_partial=True,
        sessions={"DAY": "CN_FUTURES_NIGHT_0230"},
        asset_type="futures",
    ).load(request)
    calendar_result = adapter.replay(
        freq="1D",
        align="global",
        emit_partial=True,
    ).load(request)

    trading_labels = pd.DatetimeIndex(trading_result.index).strftime("%m-%d %H:%M")
    assert list(trading_labels) == [
        "01-02 15:00",
        "01-03 15:00",
    ]
    assert len(calendar_result) == 1
    assert calendar_result.index[0].strftime("%m-%d %H:%M") == "01-03 00:00"


def test_feed_replay_rejects_removed_day_align() -> None:
    """align='day' was removed: trading day is align='session', calendar day global."""
    adapter = InMemoryFeedAdapter(_make_minute_frame("BAD_DAY"))
    with pytest.raises(ValueError, match="align"):
        adapter.replay(freq="5min", align=cast(Any, "day"))


def test_run_backtest_accepts_resampled_adapter() -> None:
    """run_backtest should run with resampled adapter input."""
    adapter = InMemoryFeedAdapter(_make_minute_frame("RBK")).resample(
        freq="5min",
        emit_partial=False,
    )
    result = akquant.run_backtest(
        data=adapter,
        strategy=OneShotBuyStrategy,
        symbols="RBK",
        fill_policy=akquant.CurrentClose(),
        initial_cash=100000.0,
        commission_rate=0.0,
        stamp_tax_rate=0.0,
        transfer_fee_rate=0.0,
        min_commission=0.0,
        lot_size=1,
        show_progress=False,
    )

    assert not result.orders_df.empty
    assert set(result.orders_df["symbol"].astype(str)) == {"RBK"}


def test_feed_replay_naive_input_follows_request_timezone() -> None:
    """Session replay localizes naive input in the request timezone (New York)."""
    times = pd.to_datetime(
        [
            "2024-01-02 20:00:00",
            "2024-01-02 23:00:00",
            "2024-01-03 02:00:00",
            "2024-01-03 03:00:00",
        ]
    )
    frame = pd.DataFrame(
        {
            "timestamp": times,
            "open": 1.0,
            "high": 1.0,
            "low": 1.0,
            "close": 1.0,
            "volume": 1.0,
            "symbol": "NY",
        }
    )
    replay = InMemoryFeedAdapter(frame).replay(
        freq="1D", align="session", emit_partial=True
    )
    out = replay.load(akquant.FeedSlice(symbol="NY", timezone="America/New_York"))
    assert out["volume"].tolist() == [2.0, 2.0]


def test_feed_replay_global_align_respects_request_timezone() -> None:
    """Global align should bucket tz-aware input in the request timezone."""
    # UTC 1 月 1 日 17:00 与 1 月 2 日 15:00 分属两个 UTC 日, 但同属上海 1 月 2 日。
    times = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-01-01 17:00:00", tz="UTC"),
            pd.Timestamp("2024-01-02 15:00:00", tz="UTC"),
        ]
    )
    frame = pd.DataFrame(
        {
            "timestamp": times,
            "open": [10.0, 11.0],
            "high": [10.5, 11.5],
            "low": [9.5, 10.5],
            "close": [10.2, 11.2],
            "volume": [100.0, 200.0],
            "symbol": ["GLB_TZ", "GLB_TZ"],
        }
    )
    request = akquant.FeedSlice(symbol="GLB_TZ", timezone="Asia/Shanghai")
    adapter = InMemoryFeedAdapter(frame)

    replayed = adapter.replay(freq="1D", align="global", emit_partial=True).load(
        request
    )
    session_result = adapter.resample(freq="1D", emit_partial=True).load(request)

    # 全局时钟按请求时区的自然日分桶：上海 1 月 2 日 01:00 与 23:00 同桶，
    # 标签 1 月 3 日 00:00
    assert len(replayed) == 1
    assert str(replayed.index[0].tz) == "UTC"
    assert replayed.index[0] == pd.Timestamp("2024-01-02 16:00:00", tz="UTC")
    assert float(replayed.iloc[0]["volume"]) == 300.0
    # resample 走引擎交易日切分（非交易时段的数据按引擎口径归属），口径不同
    assert session_result["volume"].tolist() == [100.0, 200.0]


def test_feed_resample_uses_engine_session_aggregation() -> None:
    """Resample always aggregates on engine session windows (same as replay session)."""
    morning = pd.date_range(
        "2024-01-02 09:31:00", periods=60, freq="min", tz="Asia/Shanghai"
    )
    afternoon = pd.date_range(
        "2024-01-02 13:01:00", periods=60, freq="min", tz="Asia/Shanghai"
    )
    timestamps = list(morning) + list(afternoon)
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": 1.0,
            "high": 1.0,
            "low": 1.0,
            "close": 1.0,
            "volume": 1.0,
            "symbol": ["600000"] * len(timestamps),
        }
    )
    adapter = InMemoryFeedAdapter(frame)
    request = akquant.FeedSlice(symbol="600000", timezone="Asia/Shanghai")

    resampled = adapter.resample(
        freq="1h",
        emit_partial=False,
        sessions={"600000": "CN_STOCK"},
        asset_type="stock",
    ).load(request)
    replayed = adapter.replay(
        freq="1h",
        align="session",
        emit_partial=False,
        sessions={"600000": "CN_STOCK"},
        asset_type="stock",
    ).load(request)
    plain = adapter.resample(freq="1h", emit_partial=False).load(request)
    global_clock = adapter.replay(freq="1h", align="global", emit_partial=False).load(
        request
    )

    assert resampled.equals(replayed)
    assert plain.equals(resampled)
    assert list(resampled.index) == [
        pd.Timestamp("2024-01-02 10:30:00", tz="Asia/Shanghai"),
        pd.Timestamp("2024-01-02 14:00:00", tz="Asia/Shanghai"),
    ]
    assert list(global_clock.index) == [
        pd.Timestamp("2024-01-02 10:00:00", tz="Asia/Shanghai"),
        pd.Timestamp("2024-01-02 11:00:00", tz="Asia/Shanghai"),
        pd.Timestamp("2024-01-02 14:00:00", tz="Asia/Shanghai"),
    ]


def test_feed_resample_rejects_non_positive_base_interval_min() -> None:
    """base_interval_min must be positive like replay."""
    adapter = InMemoryFeedAdapter(_make_minute_frame("BAD_INT"))
    with pytest.raises(ValueError, match="base_interval_min"):
        adapter.resample(freq="5min", base_interval_min=0)


def test_feed_resample_supports_week_and_month() -> None:
    """Resample maps pandas week/month frequencies onto engine windows."""
    days = pd.bdate_range("2024-01-02", periods=15, tz="Asia/Shanghai")
    timestamps = [
        ts
        for day in days
        for ts in pd.date_range(
            day + pd.Timedelta(hours=9, minutes=31), periods=120, freq="min"
        )
    ]
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": 1.0,
            "high": 1.0,
            "low": 1.0,
            "close": 1.0,
            "volume": 1.0,
            "symbol": ["600000"] * len(timestamps),
        }
    )
    adapter = InMemoryFeedAdapter(frame)
    request = akquant.FeedSlice(symbol="600000", timezone="Asia/Shanghai")

    weekly = adapter.resample(freq="1W", emit_partial=True).load(request)
    monthly = adapter.resample(freq="1ME", emit_partial=True).load(request)

    weekly_labels = pd.DatetimeIndex(weekly.index).strftime("%m-%d %H:%M")
    assert list(weekly_labels) == [
        "01-05 15:00",
        "01-12 15:00",
        "01-19 15:00",
        "01-26 15:00",
    ]
    assert list(weekly["volume"]) == [480.0, 600.0, 600.0, 120.0]
    monthly_labels = pd.DatetimeIndex(monthly.index).strftime("%m-%d %H:%M")
    assert list(monthly_labels) == ["01-31 15:00"]
    assert float(monthly.iloc[0]["volume"]) == 1800.0


def test_feed_session_aggregation_rejects_unsupported_combos() -> None:
    """Session aggregation rejects unsupported freq/label/closed; points to global."""
    adapter = InMemoryFeedAdapter(_make_minute_frame("REJ"))
    with pytest.raises(ValueError, match="align='global'"):
        adapter.resample(freq="30s")
    with pytest.raises(ValueError, match="align='global'"):
        adapter.resample(freq="2D")
    with pytest.raises(ValueError, match="align='global'"):
        adapter.resample(freq="5min", label="left")
    with pytest.raises(ValueError, match="align='global'"):
        adapter.resample(freq="5min", closed="left")
    with pytest.raises(ValueError, match="align='global'"):
        adapter.replay(freq="5min", align="session", label="left")

    global_result = adapter.replay(
        freq="30s",
        align="global",
        label="left",
        closed="left",
        emit_partial=False,
    ).load(akquant.FeedSlice(symbol="REJ"))
    global_labels = pd.DatetimeIndex(global_result.index).strftime("%H:%M:%S")
    assert list(global_labels) == [
        "09:31:00",
        "09:32:00",
        "09:33:00",
        "09:34:00",
        "09:35:00",
    ]


def test_feed_replay_global_rejects_session_params() -> None:
    """Global alignment is a pure clock resample and rejects session options."""
    adapter = InMemoryFeedAdapter(_make_minute_frame("GLB_SESS"))
    with pytest.raises(ValueError, match="sessions"):
        adapter.replay(freq="5min", align="global", sessions={"GLB_SESS": "CN_STOCK"})
    with pytest.raises(ValueError, match="base_interval_min"):
        adapter.replay(freq="5min", align="global", base_interval_min=1)
    with pytest.raises(ValueError, match="session_windows"):
        adapter.replay(
            freq="5min",
            align="global",
            session_windows=[("09:30", "11:30")],
        )
