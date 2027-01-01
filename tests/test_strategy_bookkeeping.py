# -*- coding: utf-8 -*-
"""策略逐 bar 簿记(Rust ``_StrategyBookkeeping``)的语义与存档兼容性.

持仓 bar 计数(``_hold_bars``)、上一根持仓方向(``_last_position_signs``)、
per-symbol warmup 计数(``_symbol_bar_counts``)与全局 bar 计数(``_bar_count``)
的状态存在 Rust 对象 ``_bookkeeping`` 里, Python 侧保留同名只读快照属性与
``_bar_count`` 读写属性。本文件锁住三件事:
1. Rust 对象的计数语义与旧 Python 实现逐项一致(含多空反转、NaN、缺键);
2. 存档仍写旧格式的四个键(不含 ``_bookkeeping``), 新旧存档互相可读;
3. ``Strategy`` 上的快照属性是副本(改副本不影响簿记), 缺键按 0 返回。
"""

from __future__ import annotations

import math
import pickle
from collections import defaultdict
from typing import cast

import pandas as pd
from akquant import Bar, Strategy, run_backtest
from akquant.akquant import _StrategyBookkeeping


def _df(closes: list[float], symbol: str) -> pd.DataFrame:
    """构造单标的日线 DataFrame, 时间戳与 close 一一对应."""
    dates = pd.date_range(
        "2024-01-01", periods=len(closes), freq="D", tz="Asia/Shanghai"
    )
    return pd.DataFrame(
        {
            "date": dates,
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [1000.0] * len(closes),
            "symbol": [symbol] * len(closes),
        }
    )


def test_update_holding_bars_increments_and_resets_on_flat() -> None:
    """空仓记 0, 建仓从 1 起逐 bar 递增, 平仓归 0 后再建仓重新从 1 起算."""
    bk = _StrategyBookkeeping()
    assert bk.holding_bars("A") == 0

    bk.update_holding_bars("A", 0.0)
    assert bk.holding_bars("A") == 0

    bk.update_holding_bars("A", 100.0)
    assert bk.holding_bars("A") == 1
    bk.update_holding_bars("A", 100.0)
    assert bk.holding_bars("A") == 2

    bk.update_holding_bars("A", 0.0)
    assert bk.holding_bars("A") == 0
    bk.update_holding_bars("A", 100.0)
    assert bk.holding_bars("A") == 1


def test_update_holding_bars_flip_resets_to_one() -> None:
    """多空反转的那根 bar 记 1, 之后同向继续递增."""
    bk = _StrategyBookkeeping()
    bk.update_holding_bars("A", 100.0)
    bk.update_holding_bars("A", 100.0)
    assert bk.holding_bars("A") == 2

    bk.update_holding_bars("A", -100.0)
    assert bk.holding_bars("A") == 1
    bk.update_holding_bars("A", -50.0)
    assert bk.holding_bars("A") == 2
    bk.update_holding_bars("A", 100.0)
    assert bk.holding_bars("A") == 1


def test_update_holding_bars_nan_resets_each_bar() -> None:
    """NaN 持仓的方向按 np.sign(NaN)=NaN 处理: NaN != NaN, 每根都记 1."""
    bk = _StrategyBookkeeping()
    bk.update_holding_bars("A", 100.0)
    bk.update_holding_bars("A", 100.0)
    bk.update_holding_bars("A", float("nan"))
    assert bk.holding_bars("A") == 1
    bk.update_holding_bars("A", float("nan"))
    assert bk.holding_bars("A") == 1
    assert math.isnan(bk.last_position_signs_snapshot()["A"])


def test_update_holding_bars_is_per_symbol() -> None:
    """各标的独立计数; 没出现过的标的缺键返回 0."""
    bk = _StrategyBookkeeping()
    bk.update_holding_bars("A", 100.0)
    bk.update_holding_bars("B", 100.0)
    bk.update_holding_bars("A", 100.0)
    assert bk.holding_bars("A") == 2
    assert bk.holding_bars("B") == 1
    assert bk.holding_bars("UNKNOWN") == 0


def test_count_bar_global_and_per_symbol() -> None:
    """count_bar 恒推全局计数; count_for_symbol=False 时该标的不计但缺键插入 0."""
    bk = _StrategyBookkeeping()
    assert bk.count_bar("A", True) == 1
    assert bk.count_bar("B", True) == 1
    assert bk.count_bar("A", True) == 2
    assert bk.count_bar("A", False) == 2
    assert bk.bar_count == 4
    assert bk.count_bar("C", False) == 0
    assert bk.has_symbol_bar_count("C") is True
    assert bk.has_symbol_bar_count("D") is False


def test_bar_count_getter_setter_and_mutators() -> None:
    """bar_count 属性可读写; inc/bump/set/symbol_bar_count 行为与旧 dict 一致."""
    bk = _StrategyBookkeeping()
    assert bk.bar_count == 0
    bk.bar_count = 7
    assert bk.bar_count == 7
    bk.inc_bar_count()
    assert bk.bar_count == 8
    assert bk.bump_symbol_bar_count("A") == 1
    assert bk.bump_symbol_bar_count("A") == 2
    bk.set_symbol_bar_count("A", 10)
    assert bk.symbol_bar_count("A") == 10
    assert bk.symbol_bar_count("MISSING") == 0


def test_from_snapshot_roundtrip_and_defaults() -> None:
    """from_snapshot 还原全部字段; 不传参得到空簿记."""
    bk = _StrategyBookkeeping()
    bk.update_holding_bars("A", 100.0)
    bk.update_holding_bars("A", 100.0)
    bk.count_bar("A", True)
    bk.count_bar("A", True)

    restored = _StrategyBookkeeping.from_snapshot(
        hold_bars=bk.hold_bars_snapshot(),
        last_position_signs=bk.last_position_signs_snapshot(),
        symbol_bar_counts=bk.symbol_bar_counts_snapshot(),
        bar_count=bk.bar_count,
    )
    assert restored.holding_bars("A") == 2
    assert restored.symbol_bar_count("A") == 2
    assert restored.bar_count == 2
    assert restored.last_position_signs_snapshot() == {"A": 1.0}

    empty = _StrategyBookkeeping.from_snapshot()
    assert empty.bar_count == 0
    assert empty.holding_bars("A") == 0
    assert empty.symbol_bar_count("A") == 0
    assert empty.symbol_bar_counts_snapshot() == {}


def test_strategy_initializes_empty_bookkeeping() -> None:
    """新策略实例带空簿记; 四个旧字段的视图都是初始值."""
    strategy = Strategy()
    assert isinstance(strategy._bookkeeping, _StrategyBookkeeping)
    assert strategy._bar_count == 0
    assert dict(strategy._hold_bars) == {}
    assert dict(strategy._last_position_signs) == {}
    assert dict(strategy._symbol_bar_counts) == {}
    assert strategy._symbol_bar_counts_needs_history_backfill is False


def test_strategy_snapshot_properties_are_copies() -> None:
    """快照属性每次返回新副本: 改副本不影响簿记, 缺键按 0/0.0 返回."""
    strategy = Strategy()
    strategy._bookkeeping.update_holding_bars("A", 100.0)
    strategy._bookkeeping.set_symbol_bar_count("A", 3)

    counts = strategy._symbol_bar_counts
    assert counts["A"] == 3
    assert counts["MISSING"] == 0
    counts["A"] = 99
    assert strategy._symbol_bar_counts["A"] == 3

    holds = strategy._hold_bars
    assert holds["A"] == 1
    holds["A"] = 5
    assert strategy._hold_bars["A"] == 1

    signs = strategy._last_position_signs
    assert signs["A"] == 1.0
    assert signs["MISSING"] == 0.0


def test_strategy_bar_count_property_roundtrip() -> None:
    """_bar_count 是簿记 bar_count 的读写代理."""
    strategy = Strategy()
    strategy._bar_count = 9
    assert strategy._bookkeeping.bar_count == 9
    assert strategy._bar_count == 9
    strategy._bookkeeping.inc_bar_count()
    assert strategy._bar_count == 10


def test_getstate_writes_legacy_keys_and_pickle_roundtrip() -> None:
    """存档写旧四键且不含 _bookkeeping; pickle 往返后簿记完整恢复."""
    strategy = Strategy()
    strategy._bookkeeping.update_holding_bars("A", 100.0)
    strategy._bookkeeping.update_holding_bars("A", 100.0)
    strategy._bookkeeping.count_bar("A", True)
    strategy._bookkeeping.set_symbol_bar_count("A", 5)
    strategy._bar_count = 9

    state = strategy.__getstate__()
    assert "_bookkeeping" not in state
    assert state["_hold_bars"] == {"A": 2}
    assert state["_last_position_signs"] == {"A": 1.0}
    assert state["_symbol_bar_counts"] == {"A": 5}
    assert state["_bar_count"] == 9
    # 旧版 akquant 依赖缺键自动补 0/0.0: 写回的必须是 defaultdict.
    assert isinstance(state["_hold_bars"], defaultdict)
    assert isinstance(state["_last_position_signs"], defaultdict)
    assert isinstance(state["_symbol_bar_counts"], defaultdict)
    assert state["_hold_bars"]["MISSING"] == 0
    assert state["_last_position_signs"]["MISSING"] == 0.0
    assert state["_symbol_bar_counts"]["MISSING"] == 0

    restored = pickle.loads(pickle.dumps(strategy))
    assert restored._hold_bars["A"] == 2
    assert restored._symbol_bar_counts["A"] == 5
    assert restored._bar_count == 9
    assert restored._symbol_bar_counts_needs_history_backfill is False
    assert isinstance(restored._bookkeeping, _StrategyBookkeeping)


def test_setstate_migrates_legacy_state_with_all_keys() -> None:
    """旧格式 state(四个键都是普通 dict)恢复进簿记, 且不残留旧键."""
    legacy_state = {
        "_hold_bars": {"A": 4},
        "_last_position_signs": {"A": 1.0},
        "_symbol_bar_counts": {"A": 4},
        "_bar_count": 12,
    }
    restored = Strategy.__new__(Strategy)
    restored.__setstate__(legacy_state)

    assert restored._symbol_bar_counts_needs_history_backfill is False
    assert restored._bar_count == 12
    assert restored._hold_bars["A"] == 4
    assert restored._symbol_bar_counts["A"] == 4
    for legacy_key in (
        "_hold_bars",
        "_last_position_signs",
        "_symbol_bar_counts",
        "_bar_count",
    ):
        assert legacy_key not in restored.__dict__
    assert "_bookkeeping" in restored.__dict__


def test_setstate_flags_old_snapshot_for_backfill() -> None:
    """缺 _symbol_bar_counts 的旧存档仍被识别, 置位 warmup 回填标记."""
    legacy_state = {
        "_hold_bars": {"A": 4},
        "_last_position_signs": {"A": 1.0},
        "_bar_count": 12,
    }
    restored = Strategy.__new__(Strategy)
    restored.__setstate__(legacy_state)

    assert restored._symbol_bar_counts_needs_history_backfill is True
    assert restored._bar_count == 12
    assert restored._hold_bars["A"] == 4
    assert restored._bookkeeping.has_symbol_bar_count("A") is False


class _BarCountRecorder(Strategy):
    """在 on_bar 里记录每次看到的 _bar_count."""

    def on_start(self) -> None:
        """重置观测列表."""
        self.seen_bar_counts: list[int] = []

    def on_bar(self, bar: Bar) -> None:
        """记录当前 _bar_count."""
        self.seen_bar_counts.append(int(self._bar_count))


def test_backtest_populates_bookkeeping_views() -> None:
    """回测后全局计数与 per-symbol 计数与旧视图一致; on_bar 看到的是 +1 之后的值."""
    data = {
        "X": _df([10.0, 11.0, 12.0, 13.0, 14.0], "X"),
        "Y": _df([100.0, 101.0, 102.0, 103.0, 104.0], "Y"),
    }
    result = run_backtest(
        data=data,
        strategy=_BarCountRecorder,
        symbols=["X", "Y"],
        initial_cash=1e5,
        show_progress=False,
    )
    strategy = cast(_BarCountRecorder, result.strategy)
    assert strategy._bar_count == 10
    assert dict(strategy._symbol_bar_counts) == {"X": 5, "Y": 5}
    assert strategy.seen_bar_counts == list(range(1, 11))
    assert strategy.get_holding_bars("X") == 0
