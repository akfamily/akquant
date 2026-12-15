"""调用方自建的 DataFeed 没按时间排序时，run_backtest 自动排序并告警."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple, cast

import akquant as aq
import numpy as np
import pandas as pd
import pytest
from akquant import Bar, DataFeed, Strategy, run_backtest
from akquant.checkpoint import save_checkpoint

TZ = "Asia/Shanghai"
A = "600000.SH"
B = "000001.SZ"
DAYS = ["2025-03-03", "2025-03-04", "2025-03-05", "2025-03-06"]
_WARNING = "没有按时间戳排序"


def _frame(base: float, days: List[str] = DAYS) -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.to_datetime([f"{d} 15:00" for d in days]))
    opens = [base + i for i in range(len(days))]
    return pd.DataFrame(
        {
            "open": opens,
            "high": [o + 3 for o in opens],
            "low": [o - 3 for o in opens],
            "close": [o + 1 for o in opens],
            "volume": [1e6] * len(days),
        },
        index=idx.tz_localize(TZ),
    )


def _stamps_ns(df: pd.DataFrame) -> np.ndarray:
    index = pd.DatetimeIndex(df.index).as_unit("ns")
    return np.asarray(index.astype(np.int64), dtype=np.int64)


def _feed(
    frames: Dict[str, pd.DataFrame], *, how: str = "arrays", sort: bool = False
) -> DataFeed:
    """逐个标的装入：不排序时是“标的在前、时间在后”的顺序."""
    feed = DataFeed()
    for sym, df in frames.items():
        stamps = _stamps_ns(df)
        if how == "arrays":
            feed.add_arrays(
                stamps,
                df["open"].to_numpy(dtype=np.float64),
                df["high"].to_numpy(dtype=np.float64),
                df["low"].to_numpy(dtype=np.float64),
                df["close"].to_numpy(dtype=np.float64),
                df["volume"].to_numpy(dtype=np.float64),
                symbol=sym,
            )
            continue
        feed.add_bars(
            [
                Bar(
                    timestamp=int(ts),
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row["volume"]),
                    symbol=sym,
                )
                for ts, row in zip(stamps.tolist(), df.to_dict("records"))
            ]
        )
    if sort:
        feed.sort()
    return feed


class _BuyFirst(Strategy):
    """记录 bar 到达顺序，并在每个标的的第一根上买入 100 股."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: List[Tuple[int, str]] = []

    def on_bar(self, bar: Bar) -> None:
        if not any(sym == bar.symbol for _, sym in self.seen):
            self.buy(bar.symbol, 100)
        self.seen.append((int(bar.timestamp), str(bar.symbol)))


def _run(data: Any, **kwargs: Any) -> Any:
    kwargs.setdefault("symbols", [A, B])
    return run_backtest(
        data=data,
        strategy=_BuyFirst,
        initial_cash=1e6,
        fill_policy=aq.NextOpen(),
        show_progress=False,
        **kwargs,
    )


def _fills(result: Any) -> List[Tuple[str, int, float]]:
    orders = result.orders_df.sort_values(["updated_at", "symbol"])
    return [
        (str(row.symbol), int(pd.Timestamp(row.updated_at).value), float(row.avg_price))
        for row in orders.itertuples()
        if float(row.filled_quantity) > 0
    ]


def _frames() -> Dict[str, pd.DataFrame]:
    return {A: _frame(10.0), B: _frame(20.0)}


def test_is_sorted_reports_time_order() -> None:
    """``is_sorted``：逐标的装入为乱序，``sort`` 之后有序；单标的本来就有序."""
    assert DataFeed().is_sorted()
    assert _feed({A: _frame(10.0)}).is_sorted()
    for how in ("arrays", "bars"):
        feed = _feed(_frames(), how=how)
        assert not feed.is_sorted()
        feed.sort()
        assert feed.is_sorted()


@pytest.mark.parametrize("how", ["arrays", "bars"])
def test_unsorted_feed_is_sorted_with_one_warning(
    how: str, caplog: pytest.LogCaptureFixture
) -> None:
    """乱序 feed：告警一次，bar 按时间到达，结果与先排好序的 feed 相同."""
    expected = _run(_feed(_frames(), how=how, sort=True))
    with caplog.at_level(logging.WARNING, logger="akquant"):
        result = _run(_feed(_frames(), how=how))
    seen = result.strategy.seen
    assert seen == sorted(seen)
    assert seen == expected.strategy.seen
    assert _fills(result) == _fills(expected)
    assert len(_fills(result)) == 2
    assert result.equity_curve.tolist() == expected.equity_curve.tolist()
    assert len([r for r in caplog.records if _WARNING in r.getMessage()]) == 1


def test_sorted_feed_does_not_warn(caplog: pytest.LogCaptureFixture) -> None:
    """已排序的 feed 不告警."""
    with caplog.at_level(logging.WARNING, logger="akquant"):
        _run(_feed(_frames(), sort=True))
    assert not [r for r in caplog.records if _WARNING in r.getMessage()]


def test_resume_unsorted_feed_is_sorted(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """续跑：续接的乱序 feed 同样排序并告警."""
    more = ["2025-03-07", "2025-03-10"]
    first = _run(_feed(_frames(), sort=True))
    ckpt = tmp_path / "ckpt.pkl"
    save_checkpoint(first.engine, first.strategy, str(ckpt), config=first)
    tail = {A: _frame(14.0, more), B: _frame(24.0, more)}
    with caplog.at_level(logging.WARNING, logger="akquant"):
        resumed = aq.run_from_checkpoint(str(ckpt), data=_feed(tail), symbols=[A, B])
    assert [r for r in caplog.records if _WARNING in r.getMessage()]
    new_seen = cast(Any, resumed.strategy).seen[len(first.strategy.seen) :]
    assert len(new_seen) == 4
    assert new_seen == sorted(new_seen)
