"""``start_time`` 是考核起点: 更早的数据只做预热, 不进权益曲线(issue #529)."""

from __future__ import annotations

from typing import Any, List

import numpy as np
import pandas as pd
import pytest
from akquant import Strategy, run_backtest

SYMBOL = "600000.SH"
START = "2024-02-01"


def _frame() -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-02", periods=40)
    close = np.linspace(10.0, 14.0, len(idx))
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 0.1,
            "low": close - 0.1,
            "close": close,
            "volume": 1e6,
            "symbol": SYMBOL,
        },
        index=idx,
    )


class _Recorder(Strategy):
    def __init__(self) -> None:
        super().__init__()
        self.days: List[str] = []
        self.first_history = -1

    def on_bar(self, bar: Any) -> None:
        stamp = pd.Timestamp(bar.timestamp, unit="ns", tz="Asia/Shanghai")
        if not self.days:
            try:
                closes = self.get_history(10, bar.symbol, "close")
            except RuntimeError:  # history_depth=0: 没有历史缓冲
                self.first_history = 0
            else:
                self.first_history = int(np.count_nonzero(~np.isnan(closes)))
            self.buy(bar.symbol, 100)
        self.days.append(stamp.strftime("%Y-%m-%d"))


@pytest.mark.parametrize("depth", [0, 10])
def test_start_time_bounds_callbacks_equity_and_fills(depth: int) -> None:
    """on_bar、成交、权益曲线都从 start_time 开始, 不论是否保留更早的历史."""
    strategy = _Recorder()
    result = run_backtest(
        data=_frame(),
        strategy=strategy,
        symbols=SYMBOL,
        start_time=START,
        history_depth=depth,
        initial_cash=100_000.0,
        show_progress=False,
    )

    all_days = pd.DatetimeIndex(_frame().index).strftime("%Y-%m-%d")
    days_from_start = [day for day in all_days if day >= START]
    assert strategy.days == days_from_start
    equity = result.equity_curve
    assert equity.index[0].strftime("%Y-%m-%d") == START
    assert len(equity) == len(days_from_start)
    assert result.executions_df["timestamp"].min().strftime("%Y-%m-%d") > START


def test_history_depth_keeps_earlier_bars_for_warmup() -> None:
    """history_depth > 0: 更早的 K 线进历史缓冲, 第一根 on_bar 就能取到."""
    strategy = _Recorder()
    run_backtest(
        data=_frame(),
        strategy=strategy,
        symbols=SYMBOL,
        start_time=START,
        history_depth=10,
        initial_cash=100_000.0,
        show_progress=False,
    )
    assert strategy.first_history == 10
