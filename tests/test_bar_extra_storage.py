"""`Bar.extra` 的对外契约: 读写、pickle 往返、回测逐 bar 可见."""

from __future__ import annotations

import pickle
from typing import Dict, List

import pandas as pd
from akquant import Bar, Strategy, run_backtest


def _make_bar(extra: Dict[str, float] | None = None) -> Bar:
    return Bar(
        timestamp=1_700_000_000_000_000_000,
        open=10.0,
        high=11.0,
        low=9.5,
        close=10.5,
        volume=1000.0,
        symbol="600000.SH",
        extra=extra,
    )


def test_bar_extra_defaults_to_empty_dict() -> None:
    """未传 extra 时读到空 dict，且每次读取都是新对象."""
    bar = _make_bar()
    assert bar.extra == {}
    first = bar.extra
    first["x"] = 1.0
    # 修改返回的 dict 不影响 Bar 本身
    assert bar.extra == {}


def test_bar_extra_assignment_roundtrip() -> None:
    """`bar.extra = {...}` 整体替换后能原样读回."""
    bar = _make_bar()
    bar.extra = {"factor": 1.5, "amount": 20_000.0}
    assert bar.extra == {"factor": 1.5, "amount": 20_000.0}
    bar.extra = {}
    assert bar.extra == {}


def test_bar_extra_pickle_roundtrip() -> None:
    """多列 extra 与框架保留键都能随 Bar pickle 往返."""
    extra = {"factor": 1.5, "amount": 20_000.0, "__akq_close_price": 10.5}
    bar = _make_bar(extra=dict(extra))
    restored = pickle.loads(pickle.dumps(bar))
    assert restored.extra == extra
    assert restored.close == bar.close
    assert restored.symbol == bar.symbol


def test_bar_extra_empty_pickle_roundtrip() -> None:
    """空 extra 的 Bar 也能 pickle 往返."""
    restored = pickle.loads(pickle.dumps(_make_bar()))
    assert restored.extra == {}


class _ExtraRecorder(Strategy):
    """记录每根 bar 的 extra 与收盘价，验证逐 bar 数据未串行."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: List[Dict[str, float]] = []

    def on_bar(self, bar: Bar) -> None:
        """按收盘价记录两根 extra 列."""
        self.seen.append({"factor": bar.extra["factor"], "amount": bar.extra["amount"]})


def _frame_with_extra() -> pd.DataFrame:
    index = pd.to_datetime(
        ["2024-01-02 09:31:00", "2024-01-02 09:32:00", "2024-01-02 09:33:00"]
    ).tz_localize("Asia/Shanghai")
    return pd.DataFrame(
        {
            "timestamp": index,
            "symbol": "600000.SH",
            "open": [10.0, 10.1, 10.2],
            "high": [10.2, 10.3, 10.4],
            "low": [9.9, 10.0, 10.1],
            "close": [10.1, 10.2, 10.3],
            "volume": [1e6, 1e6, 1e6],
            "factor": [1.0, 2.0, 3.0],
            "amount": [100.0, 200.0, 300.0],
        }
    )


def test_backtest_delivers_extra_columns_per_bar() -> None:
    """回测里每根 bar 的 extra 列与输入逐行对应."""
    strategy = _ExtraRecorder()
    run_backtest(data=_frame_with_extra(), strategy=strategy, initial_cash=100_000.0)
    assert strategy.seen == [
        {"factor": 1.0, "amount": 100.0},
        {"factor": 2.0, "amount": 200.0},
        {"factor": 3.0, "amount": 300.0},
    ]
