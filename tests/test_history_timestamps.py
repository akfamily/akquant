"""get_history_timestamps / get_history_df(include_timestamp=True) 的公开语义.

覆盖基础 bar、tick、全部窗口频率族(Nmin/Nh/1d/1w/1mon)、自动定档、预热 NaT、
自动扩容、盘前 cutoff、策略时区与默认输出兼容性。
"""

import logging
from typing import Any

import numpy as np
import pandas as pd
import pytest
from akquant import (
    Bar,
    BarAggregator,
    DataFeed,
    Strategy,
    Tick,
    run_backtest,
)
from akquant.strategy import history as strategy_history

TZ = "Asia/Shanghai"
OHLCV = ["open", "high", "low", "close", "volume"]
TIMESTAMP_COLUMNS = ["timestamp", *OHLCV]


def _local(ns: int, tz: str = TZ) -> pd.Timestamp:
    return pd.Timestamp(int(ns), unit="ns", tz="UTC").tz_convert(tz)


def _all_nat(index: pd.DatetimeIndex) -> bool:
    """判断索引是否全部为 NaT."""
    return bool(np.asarray(index.isna(), dtype=bool).all())


def _any_nat(index: pd.DatetimeIndex) -> bool:
    """判断索引是否含有 NaT."""
    return bool(np.asarray(index.isna(), dtype=bool).any())


def _minute_frame(days: list[str]) -> pd.DataFrame:
    """各交易日 09:31～11:30、13:01～15:00 的 1 分钟线, 收盘价逐根递增."""
    stamps: list[pd.Timestamp] = []
    for day in days:
        stamps += list(pd.date_range(f"{day} 09:31", f"{day} 11:30", freq="1min"))
        stamps += list(pd.date_range(f"{day} 13:01", f"{day} 15:00", freq="1min"))
    idx = pd.DatetimeIndex(stamps).tz_localize(TZ)
    close = np.arange(len(idx), dtype=float) + 10.0
    return pd.DataFrame(
        {
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.full(len(idx), 100.0),
        },
        index=idx,
    )


def _daily_frame(start: str, end: str) -> pd.DataFrame:
    """工作日日线(只有日期), 引擎会改写为当日收盘标签."""
    idx = pd.bdate_range(start, end)
    close = np.arange(len(idx), dtype=float) + 10.0
    return pd.DataFrame(
        {
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.full(len(idx), 100.0),
        },
        index=idx,
    )


def _full_history_strategy(
    captured: dict[str, Any], when: str = "last"
) -> type[Strategy]:
    """在最后一根(或第一根)基础 bar 上采集历史接口结果."""

    class Probe(Strategy):
        def on_start(self) -> None:
            self.set_history_depth(20)
            self._bars = 0

        def on_bar(self, bar: Bar) -> None:
            self._bars += 1
            captured.setdefault("bar_stamps", []).append(int(bar.timestamp))
            is_target = self._bars == 5 if when == "last" else self._bars == 1
            if not is_target:
                return
            captured["count"] = 5 if when == "last" else 3
            captured["timestamps"] = self.get_history_timestamps(captured["count"])
            captured["closes"] = self.get_history(captured["count"], field="close")
            captured["df"] = self.get_history_df(
                captured["count"], include_timestamp=True
            )
            captured["plain"] = self.get_history_df(captured["count"])

    return Probe


def test_base_bar_timestamps_align_with_history_and_dataframe() -> None:
    """基础 bar: 第一根左侧补 NaT, 后续逐行对齐数值; 默认 DataFrame 输出不变."""
    frame = _minute_frame(["2024-01-02"]).iloc[:5]
    captured: dict[str, Any] = {}

    # 另起一个第一根就采集的探针, 验证预热不足的 NaT 补齐与缺失 symbol。
    early: dict[str, Any] = {}

    class Early(Strategy):
        def on_start(self) -> None:
            self.set_history_depth(10)

        def on_bar(self, bar: Bar) -> None:
            early["timestamps"] = self.get_history_timestamps(3)
            late = self.get_history_timestamps(4, symbol="NOT_REGISTERED")
            early["missing"] = late
            late_again = self.get_history_timestamps(4, symbol="NOT_REGISTERED")
            early["missing_again"] = late_again

    result = run_backtest(
        data=frame,
        strategy=_full_history_strategy(captured),
        symbols="X",
        show_progress=False,
    )
    run_backtest(
        data=frame.iloc[:1],
        strategy=Early(),
        symbols="X",
        show_progress=False,
    )

    assert result.strategy is not None
    stamp_ns = [int(ts.value) for ts in pd.DatetimeIndex(frame.index)]
    expected = pd.DatetimeIndex([_local(ns) for ns in stamp_ns[:5]], name=None)
    got: pd.DatetimeIndex = captured["timestamps"]
    assert isinstance(got, pd.DatetimeIndex)
    assert str(got.tz) == TZ
    assert str(got.dtype) == f"datetime64[ns, {TZ}]"
    assert got.equals(expected)

    df: pd.DataFrame = captured["df"]
    assert df.columns.tolist() == TIMESTAMP_COLUMNS
    assert isinstance(df.index, pd.RangeIndex)
    assert str(df["timestamp"].dtype) == f"datetime64[ns, {TZ}]"
    assert df["timestamp"].tolist() == list(expected)
    np.testing.assert_allclose(
        captured["closes"], df["close"].to_numpy(), equal_nan=True
    )
    np.testing.assert_allclose(
        df["close"].to_numpy(), frame["close"].to_numpy(), equal_nan=True
    )

    # 默认输出与改动前完全一致: 五列 OHLCV + RangeIndex, 无 timestamp 列。
    plain: pd.DataFrame = captured["plain"]
    assert plain.columns.tolist() == OHLCV
    assert isinstance(plain.index, pd.RangeIndex)
    pd.testing.assert_frame_equal(plain, pd.DataFrame({c: df[c] for c in OHLCV}))

    # 第一根 bar: 只有最后一行有时间戳, 前两行 NaT。
    early_ts: pd.DatetimeIndex = early["timestamps"]
    assert len(early_ts) == 3
    assert str(early_ts.dtype) == f"datetime64[ns, {TZ}]"
    assert _all_nat(early_ts[:2])
    assert early_ts[2] == _local(stamp_ns[0])
    # 未登记 symbol 返回全 NaT, 重复调用不重复告警(去重), 长度与调用方一致。
    for key in ("missing", "missing_again"):
        missing: pd.DatetimeIndex = early[key]
        assert isinstance(missing, pd.DatetimeIndex)
        assert len(missing) == 4 and _all_nat(missing)
        assert str(missing.tz) == TZ
        assert str(missing.dtype) == f"datetime64[ns, {TZ}]"


def test_tick_only_timestamps_and_include_timestamp_dataframe() -> None:
    """单流 tick: 省略 freq 与显式 tick 都返回逐笔时间; 显式 tick 的 OHLCV 仍报错."""
    stamps = pd.date_range("2024-01-02 09:30:01", periods=5, freq="1s", tz=TZ)
    ticks = [
        Tick(
            timestamp=int(ts.value),
            price=10.0 + i,
            volume=100.0,
            symbol="X",
        )
        for i, ts in enumerate(stamps)
    ]
    captured: dict[str, Any] = {}

    class Probe(Strategy):
        def on_start(self) -> None:
            self.set_history_depth(10)
            self._ticks = 0

        def on_tick(self, tick: Tick) -> None:
            self._ticks += 1
            if self._ticks != 5:
                return
            captured["auto"] = self.get_history_timestamps(3)
            captured["explicit"] = self.get_history_timestamps(3, freq="tick")
            captured["df"] = self.get_history_df(3, include_timestamp=True)
            captured["plain"] = self.get_history_df(3)
            captured["prices"] = self.get_history(3, field="price", freq="tick")
            try:
                self.get_history_df(3, freq="tick", include_timestamp=True)
            except ValueError as exc:
                captured["explicit_error"] = str(exc)

    run_backtest(data=ticks, strategy=Probe(), symbols="X", show_progress=False)

    expected = pd.DatetimeIndex([_local(int(ts.value)) for ts in stamps[-3:]])
    assert captured["auto"].equals(expected)
    assert captured["explicit"].equals(expected)

    df: pd.DataFrame = captured["df"]
    assert df.columns.tolist() == TIMESTAMP_COLUMNS
    assert df["timestamp"].tolist() == list(expected)
    # 存储层退化 OHLC 的既有行为保持不变, 时间戳独立可见。
    np.testing.assert_allclose(
        captured["prices"], captured["plain"]["close"].to_numpy()
    )
    assert captured["plain"].columns.tolist() == OHLCV
    assert "freq='tick'" in captured.get("explicit_error", "")
    assert "open/high/low" in captured.get("explicit_error", "")


def test_unsubscribed_window_freq_raises_before_reading_history() -> None:
    """显式请求未订阅窗口周期同样给出订阅提示, 不返回一列全 NaT."""

    class Probe(Strategy):
        def on_start(self) -> None:
            self.set_history_depth(5)

        def on_bar(self, bar: Bar) -> None:
            self.get_history_timestamps(2, freq="5min")

    with pytest.raises(ValueError, match="subscribe_bars\\('5min'\\)"):
        run_backtest(
            data=_minute_frame(["2024-01-02"]).iloc[:2],
            strategy=Probe(),
            symbols="X",
            freq="1min",
            show_progress=False,
        )


def _dual_stream_feed() -> DataFeed:
    """每分钟 4 个 tick + 1 根合成 bar(与 test_strategy_history_dual_stream 同构)."""
    start = pd.Timestamp("2024-01-02 09:30:00", tz=TZ).value
    feed = DataFeed()
    aggregator = BarAggregator(
        feed, 1, volume_is_cumulative=False, stamp_bar_at_interval_end=True
    )
    for i in range(20):
        timestamp = int(start) + 1_000_000_000 + 15_000_000_000 * i
        price = float((i // 4 + 1) * 10 + (i % 4))
        aggregator.on_tick("X", price, 10.0, timestamp)
        feed.add_tick(Tick(timestamp=timestamp, price=price, volume=10.0, symbol="X"))
    return feed


def test_dual_stream_timestamps_follow_callback_inference() -> None:
    """双流下 on_bar / on_tick 各自省略 freq 都取到自己那条序列的时间戳."""
    captured: dict[str, Any] = {}

    class Probe(Strategy):
        def on_start(self) -> None:
            self.set_history_depth(20)
            self._bars = 0
            self._ticks = 0

        def on_bar(self, bar: Bar) -> None:
            self._bars += 1
            if self._bars != 3:
                return
            captured["bar_ts"] = self.get_history_timestamps(3)
            captured["bar_df"] = self.get_history_df(3, include_timestamp=True)
            captured["bar_now"] = int(bar.timestamp)
            captured["tick_ts"] = self.get_history_timestamps(3, freq="tick")

        def on_tick(self, tick: Tick) -> None:
            self._ticks += 1
            if self._ticks != 13:
                return
            captured["tick_now"] = int(tick.timestamp)
            captured["tick_auto"] = self.get_history_timestamps(2)
            captured["tick_df"] = self.get_history_df(2, include_timestamp=True)

    run_backtest(
        strategy=Probe(),
        data=_dual_stream_feed(),
        symbols=["X"],
        initial_cash=1e5,
        show_progress=False,
    )

    assert captured["bar_ts"][-1] == _local(captured["bar_now"])
    assert captured["bar_df"]["timestamp"].tolist() == list(captured["bar_ts"])
    # 显式 tick 序列与 bar 序列时间戳不同; on_tick 里省略 freq 取 tick 序列。
    assert len(captured["tick_ts"]) == 3 and not captured["tick_ts"].isna().any()
    assert captured["tick_ts"][-1] != captured["bar_ts"][-1]
    assert captured["tick_auto"][-1] == _local(captured["tick_now"])
    assert captured["tick_df"]["timestamp"].tolist() == list(captured["tick_auto"])


class _WindowHistoryProbe(Strategy):
    """订阅给定周期, 在每个窗口回调里取 3 行历史(省略/显式 freq 各一份)."""

    freqs: tuple[str, ...] = ()

    def __init__(self) -> None:
        super().__init__()
        self.observed: dict[str, list[tuple[int, float]]] = {
            freq: [] for freq in self.freqs
        }
        self.records: list[dict[str, Any]] = []
        for freq in self.freqs:
            self.subscribe_bars(freq)

    def on_start(self) -> None:
        self.set_history_depth(100)

    def on_window_bar(self, bar: Bar) -> None:
        freq = str(bar.freq)
        self.observed[freq].append((int(bar.timestamp), float(bar.close)))
        self.records.append(
            {
                "freq": freq,
                "bar_stamp": int(bar.timestamp),
                "auto_ts": self.get_history_timestamps(3).copy(),
                "auto_df": self.get_history_df(3, include_timestamp=True),
                "closes": self.get_history(3, field="close").copy(),
                "explicit_ts": self.get_history_timestamps(3, freq=freq).copy(),
                "explicit_df": self.get_history_df(
                    3, freq=freq, include_timestamp=True
                ),
            }
        )


def _window_probe(freqs: tuple[str, ...]) -> _WindowHistoryProbe:
    """构造只订阅指定周期的探针(不用自定义构造参数, 避免参数声明告警)."""

    class Probe(_WindowHistoryProbe):
        pass

    Probe.freqs = freqs
    return Probe()


def _assert_window_records(probe: _WindowHistoryProbe, freqs: tuple[str, ...]) -> None:
    for freq in freqs:
        records = [r for r in probe.records if r["freq"] == freq]
        observed = probe.observed[freq]
        assert len(records) >= 3, f"{freq} 仅收到 {len(records)} 根窗口 bar"
        for index, record in enumerate(records):
            assert record["bar_stamp"] == observed[index][0]
            tail = observed[max(0, index - 2) : index + 1]
            expected_ts = pd.DatetimeIndex([_local(ts) for ts, _ in tail])
            expected_closes = [close for _, close in tail]
            got_ts: pd.DatetimeIndex = record["auto_ts"]
            assert len(got_ts) == 3
            assert str(got_ts.tz) == TZ
            pad = 3 - len(tail)
            if pad:
                assert _all_nat(got_ts[:pad])
            assert got_ts[pad:].equals(expected_ts)
            assert record["explicit_ts"].equals(got_ts)
            assert got_ts[-1] == _local(record["bar_stamp"])
            expected_values = [np.nan] * pad + expected_closes
            np.testing.assert_allclose(
                record["closes"], expected_values, equal_nan=True
            )
            for key in ("auto_df", "explicit_df"):
                df: pd.DataFrame = record[key]
                assert df.columns.tolist() == TIMESTAMP_COLUMNS
                assert isinstance(df.index, pd.RangeIndex)
                assert df["timestamp"].tolist() == list(got_ts)
                np.testing.assert_allclose(
                    df["close"].to_numpy(), expected_values, equal_nan=True
                )


def test_minute_and_hour_windows_return_their_label_timestamps() -> None:
    """分钟/小时/日窗口: Nmin、Nh、1d 都由窗口标签出时间."""
    freqs = ("5min", "15min", "1h", "2h", "1d")
    probe = _window_probe(freqs)
    run_backtest(
        data=_minute_frame(["2024-01-02", "2024-01-03", "2024-01-04"]),
        strategy=probe,
        symbols="X",
        freq="1min",
        show_progress=False,
    )
    _assert_window_records(probe, freqs)


def test_day_week_month_windows_return_period_end_timestamps() -> None:
    """日线聚合的周/月窗口: 标签为周期最后交易日收盘, 部分尾窗也用周期标签."""
    freqs = ("1w", "1mon")
    probe = _window_probe(freqs)
    run_backtest(
        data=_daily_frame("2024-01-02", "2024-03-08"),
        strategy=probe,
        symbols="X",
        freq="1d",
        show_progress=False,
    )
    _assert_window_records(probe, freqs)
    # 周/月末标签为 15:00 的交易日收盘; 月窗口至少跨两个月。
    assert len(probe.observed["1w"]) >= 8
    assert len(probe.observed["1mon"]) >= 3
    assert all(
        _local(ts).strftime("%H:%M") == "15:00" for ts, _ in probe.observed["1w"]
    )
    assert all(
        _local(ts).strftime("%H:%M") == "15:00" for ts, _ in probe.observed["1mon"]
    )


def test_preloaded_window_history_timestamps_are_available() -> None:
    """window_preload 写入的周/月窗口历史同样能取到与数值对齐的标签时间."""
    daily = _daily_frame("2024-03-11", "2024-04-26")
    captured: dict[str, Any] = {}

    class Probe(Strategy):
        def __init__(self) -> None:
            super().__init__()
            self.subscribe_bars("1w")
            self.subscribe_bars("1mon")

        def on_start(self) -> None:
            self.set_history_depth(100)

        def on_bar(self, bar: Bar) -> None:
            if captured:
                return
            captured["week_ts"] = self.get_history_timestamps(5, freq="1w")
            captured["week_close"] = self.get_history(5, freq="1w", field="close")
            captured["week_df"] = self.get_history_df(
                5, freq="1w", include_timestamp=True
            )
            captured["month_ts"] = self.get_history_timestamps(3, freq="1mon")
            captured["month_close"] = self.get_history(3, freq="1mon", field="close")

    run_backtest(
        data=_minute_frame(["2024-04-29"]),
        strategy=Probe(),
        symbols="X",
        freq="1min",
        window_preload={"1d": daily},
        show_progress=False,
    )

    # 4 月 4～5 日清明休市: 该周标签落在最后一个交易日 4 月 3 日收盘。
    week_days = ["2024-03-29", "2024-04-03", "2024-04-12", "2024-04-19", "2024-04-26"]
    week_expected = pd.DatetimeIndex(
        [pd.Timestamp(f"{day} 15:00", tz=TZ) for day in week_days]
    )
    assert captured["week_ts"].equals(week_expected)
    week_df: pd.DataFrame = captured["week_df"]
    assert week_df["timestamp"].tolist() == list(week_expected)
    np.testing.assert_allclose(week_df["close"], captured["week_close"])
    assert captured["week_close"][-1] == float(daily["close"].iloc[-1])

    # 3 月已闭合进入历史; 4 月仍在形成, 首根分钟线时还看不到, 左侧补 NaT。
    month_ts: pd.DatetimeIndex = captured["month_ts"]
    assert _all_nat(month_ts[:2])
    assert month_ts[2] == pd.Timestamp("2024-03-29 15:00", tz=TZ)
    assert np.isnan(captured["month_close"]).sum() == 2


def test_calendar_base_bars_can_return_their_labels() -> None:
    """基础序列本身是周线等日历周期时, get_history_timestamps 同样可用."""
    week_ends = ["2025-03-07", "2025-03-14", "2025-03-21", "2025-03-28", "2025-04-03"]
    idx = pd.DatetimeIndex([f"{day} 15:00" for day in week_ends]).tz_localize(TZ)
    frame = pd.DataFrame(
        {
            "open": 10.0,
            "high": 11.0,
            "low": 9.0,
            "close": 10.0,
            "volume": 100.0,
        },
        index=idx,
    )
    captured: dict[str, Any] = {}
    run_backtest(
        data=frame,
        strategy=_full_history_strategy(captured),
        symbols="600000.SH",
        freq="1w",
        show_progress=False,
    )
    expected = pd.DatetimeIndex(idx[:5])
    assert captured["timestamps"].equals(expected)
    assert captured["df"]["timestamp"].tolist() == list(expected)
    assert captured["plain"].columns.tolist() == OHLCV


def test_before_trading_cutoff_hides_current_day_for_values_and_timestamps() -> None:
    """日边界 cutoff: 数值与时间戳同时隐藏当日, 左侧 NaT 与 NaN 位置一致."""
    frame = _daily_frame("2024-01-02", "2024-01-08")
    captured: dict[str, Any] = {}

    class Probe(Strategy):
        def on_start(self) -> None:
            self.set_history_depth(10)
            self._days = 0

        def on_before_trading(self, trading_date: Any, timestamp: int) -> None:
            self._days += 1
            if self._days != 4:
                return
            captured["ts"] = self.get_history_timestamps(5, symbol="X")
            captured["closes"] = self.get_history(5, symbol="X", field="close")
            captured["df"] = self.get_history_df(5, symbol="X", include_timestamp=True)
            captured["today"] = timestamp

    run_backtest(
        data=frame,
        strategy=Probe(),
        symbols="X",
        freq="1d",
        show_progress=False,
    )

    # 第 4 个交易日盘前: 仅前 3 天可见, 当日 40.0 尚未出现; 前 2 行左侧补齐。
    visible = pd.DatetimeIndex(frame.index[:3]).tz_localize(TZ) + pd.Timedelta(hours=15)
    ts: pd.DatetimeIndex = captured["ts"]
    assert _all_nat(ts[:2])
    assert ts[2:].equals(pd.DatetimeIndex(visible))
    np.testing.assert_allclose(
        captured["closes"], [np.nan, np.nan, 10.0, 11.0, 12.0], equal_nan=True
    )
    df: pd.DataFrame = captured["df"]
    assert df["timestamp"].tolist() == list(ts)
    np.testing.assert_allclose(
        df["close"].to_numpy(), captured["closes"], equal_nan=True
    )
    assert (
        _local(int(captured["today"]), "Asia/Shanghai").date().isoformat()
        == "2024-01-05"
    )


def test_timestamp_ffi_previous_view_cutoff_and_empty_visibility() -> None:
    """真实 FFI 路径: cutoff 落在最新行之前走上一视图, 全部不可见返回空数组."""
    frame = _daily_frame("2024-01-02", "2024-01-10")
    captured: dict[str, Any] = {}

    class Probe(Strategy):
        def on_start(self) -> None:
            self.set_history_depth(5)
            self._bars = 0
            self._first_ts = 0

        def on_bar(self, bar: Bar) -> None:
            self._bars += 1
            if self._bars == 1:
                self._first_ts = int(bar.timestamp)
                return
            ctx = self.ctx
            if self._bars != 7 or ctx is None:
                return
            now = int(bar.timestamp)
            prev_ts = ctx.history_timestamps("X", 3, now, "bar")
            prev_vals = ctx.history("X", "close", 3, now, "bar")
            assert prev_ts is not None and prev_vals is not None
            captured["prev_ts"] = prev_ts.copy()
            captured["prev_vals"] = prev_vals.copy()
            empty_ts = ctx.history_timestamps("X", 3, self._first_ts, "bar")
            empty_vals = ctx.history("X", "close", 3, self._first_ts, "bar")
            assert empty_ts is not None and empty_vals is not None
            captured["empty_ts"] = empty_ts.copy()
            captured["empty_vals"] = empty_vals.copy()
            captured["empty_multi"] = ctx.history_fields(
                "X", ["close", "open"], 3, self._first_ts, "bar"
            )

    run_backtest(
        data=frame,
        strategy=Probe(),
        symbols="X",
        freq="1d",
        show_progress=False,
    )

    # 第 7 根时容量 5 的上一视图是第 2～6 根; cutoff=第 7 根时刻, 取最后 3 根可见行。
    expected_ts = [
        int(pd.Timestamp(f"{day} 15:00", tz=TZ).value)
        for day in ["2024-01-05", "2024-01-08", "2024-01-09"]
    ]
    assert captured["prev_ts"].tolist() == expected_ts
    np.testing.assert_allclose(captured["prev_vals"], [13.0, 14.0, 15.0])

    # cutoff=首根时间: 上一视图中所有行都不可见, 返回空数组而非 None/误告警。
    for key in ("empty_ts", "empty_vals"):
        assert captured[key] is not None
        assert len(captured[key]) == 0
    empty_multi: dict[str, np.ndarray] = captured["empty_multi"]
    assert set(empty_multi) == {"close", "open"}
    assert all(len(arr) == 0 for arr in empty_multi.values())


def test_history_timestamps_use_strategy_timezone() -> None:
    """时间戳按 strategy.timezone 转换, 不固定东八区."""
    frame = _minute_frame(["2024-07-01"]).iloc[:3]
    captured: dict[str, Any] = {}
    Probe = _full_history_strategy(captured, when="first")
    run_backtest(
        data=frame,
        strategy=Probe(),
        symbols="X",
        freq="1min",
        timezone="America/New_York",
        show_progress=False,
    )
    first_local = pd.Timestamp(frame.index[0]).tz_convert("America/New_York")
    ts: pd.DatetimeIndex = captured["timestamps"]
    assert str(ts.tz) == "America/New_York"
    # 第一根时只取到 1 根真实历史(其余为 NaT), 但时区仍按策略时区。
    assert _all_nat(ts[:2])
    assert ts[2] == first_local


def test_history_timestamps_auto_grow_history_depth() -> None:
    """Count 超过保留长度时与 get_history 一样自动扩长, 告警只发一次."""
    frame = _daily_frame("2024-01-02", "2024-01-16")
    captured: dict[str, Any] = {}

    class Probe(Strategy):
        def on_start(self) -> None:
            self.set_history_depth(3)
            self._bars = 0
            self.seen: list[int] = []

        def on_bar(self, bar: Bar) -> None:
            self._bars += 1
            self.seen.append(int(bar.timestamp))
            if self._bars in (5, 8):
                captured[f"at{self._bars}"] = {
                    "ts": self.get_history_timestamps(6),
                    "closes": self.get_history(6, field="close"),
                    "df": self.get_history_df(6, include_timestamp=True),
                }

    result = run_backtest(
        data=frame,
        strategy=Probe(),
        symbols="X",
        freq="1d",
        show_progress=False,
    )
    assert result.strategy is not None
    seen: list[int] = result.strategy.seen
    assert len(seen) == len(frame) == 11
    # 第 5 根时刚扩到 6 但旧数据只剩最近 3 根: 左侧 3 个 NaT。
    at5 = captured["at5"]
    assert _all_nat(at5["ts"][:3])
    expected5 = pd.DatetimeIndex([_local(ns) for ns in seen[2:5]])
    assert at5["ts"][3:].equals(expected5)
    assert at5["df"]["timestamp"].tolist() == list(at5["ts"])
    np.testing.assert_allclose(
        at5["closes"],
        [np.nan, np.nan, np.nan, *frame["close"].to_numpy()[2:5]],
        equal_nan=True,
    )
    # 扩长后再积累到第 8 根(原 3、4、5 + 6、7、8 共 6 根), 历史完整。
    at8 = captured["at8"]
    expected = pd.DatetimeIndex([_local(ns) for ns in seen[2:8]])
    assert at8["ts"].equals(expected)
    assert not _any_nat(at8["ts"])
    assert at8["df"]["timestamp"].tolist() == list(at8["ts"])
    assert len(at8["ts"]) == 6
    np.testing.assert_allclose(at8["closes"], frame["close"].to_numpy()[2:8])


def test_unclosed_subscribed_window_warmup_does_not_warn_missing_symbol(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """已订阅窗口尚未闭合时只是正常预热, 不能按未登记标的发生 WARNING."""
    captured: dict[str, Any] = {}

    class Probe(Strategy):
        def __init__(self) -> None:
            super().__init__()
            self.subscribe_bars("1w")

        def on_start(self) -> None:
            self.set_history_depth(10)

        def on_bar(self, bar: Bar) -> None:
            if captured:
                return
            captured["ts"] = self.get_history_timestamps(3, freq="1w")
            captured["df"] = self.get_history_df(3, freq="1w", include_timestamp=True)
            captured["vals"] = self.get_history(3, freq="1w", field="close")

    with caplog.at_level(logging.WARNING, logger="akquant.strategy"):
        run_backtest(
            data=_daily_frame("2024-01-02", "2024-01-05"),
            strategy=Probe(),
            symbols="X",
            freq="1d",
            show_progress=False,
        )
    ts: pd.DatetimeIndex = captured["ts"]
    assert len(ts) == 3 and _all_nat(ts)
    assert str(ts.dtype) == f"datetime64[ns, {TZ}]"
    df: pd.DataFrame = captured["df"]
    assert df.columns.tolist() == TIMESTAMP_COLUMNS
    assert len(df) == 3 and bool(df["timestamp"].isna().all())
    assert str(df["timestamp"].dtype) == f"datetime64[ns, {TZ}]"
    assert np.isnan(captured["vals"]).all()
    warnings = [
        record
        for record in caplog.records
        if record.name == "akquant.strategy" and "历史查询" in record.getMessage()
    ]
    assert warnings == []


def test_truly_missing_symbol_with_window_freq_still_warns_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """订阅窗口不会让拼错的 symbol 静默: 真正无任何记录仍按未登记标的告警."""
    captured: dict[str, Any] = {}

    class Probe(Strategy):
        def __init__(self) -> None:
            super().__init__()
            self.subscribe_bars("1w")

        def on_start(self) -> None:
            self.set_history_depth(10)

        def on_bar(self, bar: Bar) -> None:
            if captured:
                return
            captured["ts"] = self.get_history_timestamps(2, symbol="TYPO", freq="1w")

    with caplog.at_level(logging.WARNING, logger="akquant.strategy"):
        run_backtest(
            data=_daily_frame("2024-01-02", "2024-01-05"),
            strategy=Probe(),
            symbols="X",
            freq="1d",
            show_progress=False,
        )
    ts: pd.DatetimeIndex = captured["ts"]
    assert len(ts) == 2 and _all_nat(ts)
    assert str(ts.dtype) == f"datetime64[ns, {TZ}]"
    alerts = [
        record
        for record in caplog.records
        if record.name == "akquant.strategy"
        and "历史查询" in record.getMessage()
        and "TYPO" in record.getMessage()
    ]
    assert len(alerts) == 1
    assert "全 NaT" in alerts[0].getMessage()


class _FakeTimestampsCtx:
    """最小 ctx 替身: 直接返回预设的历史时间戳数组."""

    def __init__(self, raw: Any) -> None:
        self.raw = raw

    def history_timestamps(
        self,
        symbol: str,
        count: int,
        end_before_ns: Any,
        freq: Any,
    ) -> Any:
        return self.raw


class _FakeTimestampsStrategy:
    """最小策略替身: 只提供 strategy.history 时间戳函数依赖的属性."""

    def __init__(self, raw: Any) -> None:
        self.ctx = _FakeTimestampsCtx(raw)
        self._history_depth = 5
        self.timezone = TZ

    def _resolve_symbol(self, symbol: Any) -> str:
        return str(symbol or "X")


def test_timestamp_empty_visibility_does_not_warn_but_missing_symbol_does(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """空数组表示有记录但当前无可见行/序列未建立; 仅 None(无任何记录)告警一次."""
    empty = _FakeTimestampsStrategy(np.array([], dtype=np.int64))
    with caplog.at_level(logging.DEBUG, logger="akquant.strategy"):
        empty_ts = strategy_history.get_history_timestamps(empty, 3, symbol="X")
    assert _all_nat(empty_ts)
    assert str(empty_ts.dtype) == f"datetime64[ns, {TZ}]"
    assert not [
        record for record in caplog.records if "历史查询" in record.getMessage()
    ]

    caplog.clear()
    missing = _FakeTimestampsStrategy(None)
    with caplog.at_level(logging.DEBUG, logger="akquant.strategy"):
        missing_ts = strategy_history.get_history_timestamps(missing, 3, symbol="X")
    assert _all_nat(missing_ts)
    assert str(missing_ts.dtype) == f"datetime64[ns, {TZ}]"
    alerts = [record for record in caplog.records if "历史查询" in record.getMessage()]
    assert len(alerts) == 1
    assert alerts[0].levelno == logging.WARNING
    assert "全 NaT" in alerts[0].getMessage()
