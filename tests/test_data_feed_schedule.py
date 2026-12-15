"""调用方自建的 DataFeed 下 schedule_* 与 on_cross_section 和 DataFrame 输入一致."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import akquant as aq
import numpy as np
import pandas as pd
import pytest
from akquant import Bar, DataFeed, Strategy, Tick, run_backtest
from akquant.checkpoint import save_checkpoint

TZ = "Asia/Shanghai"
A = "600000.SH"
B = "000001.SZ"
# 2024-03-01（周五）到 04-12，跨清明休市（04-04、04-05）与一次换月
_DAYS = [
    day
    for day in pd.bdate_range("2024-03-01", "2024-04-12")
    if day.strftime("%Y-%m-%d") not in ("2024-04-04", "2024-04-05")
]


def _frame(base: float, days: List[pd.Timestamp]) -> pd.DataFrame:
    idx = pd.DatetimeIndex(days).tz_localize(TZ) + pd.Timedelta(hours=15)
    opens = base + np.arange(len(idx)) * 0.1
    return pd.DataFrame(
        {
            "open": opens,
            "high": opens + 0.2,
            "low": opens - 0.2,
            "close": opens,
            "volume": 1e6,
        },
        index=idx,
    )


def _frames(days: List[pd.Timestamp] = _DAYS) -> Dict[str, pd.DataFrame]:
    """B 晚三个交易日上市: 两个标的的首根 bar 不在同一天."""
    return {A: _frame(10.0, days), B: _frame(20.0, days[3:])}


def _stamps_ns(df: pd.DataFrame) -> np.ndarray:
    index = pd.DatetimeIndex(df.index).as_unit("ns")
    return np.asarray(index.astype(np.int64), dtype=np.int64)


def _feed(frames: Dict[str, pd.DataFrame], *, sort: bool = True) -> DataFeed:
    feed = DataFeed()
    for sym, df in frames.items():
        feed.add_arrays(
            _stamps_ns(df),
            df["open"].to_numpy(dtype=np.float64),
            df["high"].to_numpy(dtype=np.float64),
            df["low"].to_numpy(dtype=np.float64),
            df["close"].to_numpy(dtype=np.float64),
            df["volume"].to_numpy(dtype=np.float64),
            symbol=sym,
        )
    if sort:
        feed.sort()
    return feed


class _Scheduled(Strategy):
    """登记日/周/月定时任务, 记录每次触发的 (payload, 本地时刻)."""

    def __init__(self) -> None:
        super().__init__()
        self.fired: List[Tuple[str, str]] = []
        self.sections: List[Tuple[str, str]] = []

    def on_start(self) -> None:
        self.schedule_daily("14:50:00", "d")
        self.schedule_weekly("09:35:00", "w")
        self.schedule_monthly("09:40:00", "m")

    def _now(self) -> str:
        ctx: Any = self.ctx
        stamp = pd.Timestamp(int(ctx.current_time), tz="UTC").tz_convert(TZ)
        return stamp.strftime("%Y-%m-%d %H:%M")

    def on_timer(self, payload: str) -> None:
        self.fired.append((payload, self._now()))

    def on_cross_section(self, trading_date: Any, timestamp: int) -> None:
        self.sections.append((str(trading_date), self._now()))

    def on_bar(self, bar: Bar) -> None:
        pass


def _run(data: Any, **kwargs: Any) -> _Scheduled:
    strategy = _Scheduled()
    run_backtest(
        data=data,
        strategy=strategy,
        symbols=[A, B],
        initial_cash=1_000_000.0,
        freq="1d",
        show_progress=False,
        **kwargs,
    )
    return strategy


def test_native_feed_fires_timers_like_dataframes() -> None:
    """自建 DataFeed: 日/周/月定时任务逐次与 DataFrame 输入一致."""
    expected = _run(_frames())
    actual = _run(_feed(_frames()))

    kinds = {payload for payload, _ in expected.fired}
    assert kinds == {"d", "w", "m"}
    assert actual.fired == expected.fired
    # 休市日不触发, 数据区间内无数据的交易日照常触发
    days = {when[:10] for payload, when in actual.fired if payload == "d"}
    assert "2024-04-04" not in days and "2024-04-05" not in days
    assert ("m", "2024-04-01 09:40") in actual.fired


def test_native_feed_cross_section_like_dataframes() -> None:
    """自建 DataFeed: on_cross_section 的触发日与时刻和 DataFrame 输入一致."""
    expected = _run(_frames())
    actual = _run(_feed(_frames()))

    assert len(expected.sections) == len(_DAYS)
    assert actual.sections == expected.sections


def test_unsorted_native_feed_fires_timers() -> None:
    """没排序的自建 DataFeed(先自动排序)同样能推出交易日."""
    expected = _run(_frames())
    actual = _run(_feed(_frames(), sort=False))

    assert actual.fired == expected.fired
    assert actual.sections == expected.sections


def test_bar_and_tick_list_fires_timers() -> None:
    """含 Tick 的列表(内部归一成 DataFeed)也能登记定时任务."""
    frames = {A: _frame(10.0, _DAYS[:6])}
    stamps = _stamps_ns(frames[A])
    bars = [
        Bar(
            timestamp=int(ts),
            open=float(row["open"]),
            high=float(row["high"]),
            low=float(row["low"]),
            close=float(row["close"]),
            volume=float(row["volume"]),
            symbol=A,
        )
        for ts, row in zip(stamps.tolist(), frames[A].to_dict("records"))
    ]
    tick = Tick(
        timestamp=int(stamps[1]) - 3_600_000_000_000, price=10.0, volume=100.0, symbol=A
    )
    strategy = _Scheduled()
    run_backtest(
        data=[*bars, tick],
        strategy=strategy,
        symbols=[A],
        initial_cash=1_000_000.0,
        show_progress=False,
    )

    daily = [when for payload, when in strategy.fired if payload == "d"]
    assert daily == [f"{day:%Y-%m-%d} 14:50" for day in _DAYS[1:6]]


def test_resume_with_native_feed_fires_timers(tmp_path: Path) -> None:
    """续跑段传自建 DataFeed: 定时任务与续跑段传 DataFrame 一致."""
    head = _frames(_DAYS[:8])
    tail = {sym: df.iloc[len(head[sym]) :] for sym, df in _frames().items()}

    def resumed(data: Any) -> _Scheduled:
        first: Any = run_backtest(
            data=head,
            strategy=_Scheduled,
            symbols=[A, B],
            initial_cash=1_000_000.0,
            freq="1d",
            show_progress=False,
        )
        path = tmp_path / "ckpt.pkl"
        save_checkpoint(first.engine, first.strategy, str(path), config=first)
        result: Any = aq.run_from_checkpoint(
            str(path), data=data, symbols=[A, B], show_progress=False
        )
        strategy: _Scheduled = result.strategy
        return strategy

    expected = resumed(tail)
    actual = resumed(_feed(tail))

    assert actual.sections == expected.sections
    assert actual.fired == expected.fired
    assert len(actual.sections) > 8
    resume_day = f"{_DAYS[8]:%Y-%m-%d}"
    assert any(when[:10] > resume_day for payload, when in actual.fired)


def test_streaming_feed_schedule_raises(tmp_path: Path) -> None:
    """流式文件 DataFeed 无法枚举: 登记定时任务时报错, 不再静默不触发."""
    frame = _frame(10.0, _DAYS[:6])
    frame.insert(0, "timestamp", _stamps_ns(frame))
    path = tmp_path / "bars.csv"
    frame.to_csv(path, index=False)

    with pytest.raises(RuntimeError, match="无法枚举"):
        run_backtest(
            data=DataFeed.from_csv(str(path), A),
            strategy=_Scheduled(),
            symbols=[A],
            initial_cash=1_000_000.0,
            show_progress=False,
        )
