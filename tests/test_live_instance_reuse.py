"""实盘会话结束后, 策略实例上不留会话期间装上去的回调包装.

``run_live`` 为了在事件边界处停下、在回调后冲刷指标快照、把拒单转给信号源, 会把
策略实例上的若干回调换成包装函数。这些包装只属于那一次会话: 留在实例上的话,
同一个实例再交给 ``run_live`` 只处理一根 bar 就结束(旧计数器已数满), 交给
``run_backtest`` 则直接抛 ``KeyboardInterrupt``。
"""

from __future__ import annotations

from typing import Any, List

import akquant as aq
import pandas as pd
import pytest
from akquant import AssetType, Bar, Instrument, Strategy, run_backtest
from akquant.live._runner import LiveRunner

SYM = "600000.SH"
WRAPPED_NAMES = (
    "on_bar",
    "on_tick",
    "on_reject",
    "_on_bar_event_and_flush",
    "_on_tick_event_and_flush",
)


def _instrument() -> Instrument:
    return Instrument(
        symbol=SYM,
        asset_type=AssetType.Stock,
        multiplier=1.0,
        margin_ratio=1.0,
        tick_size=0.01,
        lot_size=1,
        option_type=None,
        strike_price=None,
        expiry_date=None,
    )


def _minute_bars(count: int = 15) -> List[Bar]:
    """分钟线, 末根不在收盘时刻: 有界会话数满后靠中断结束(不等日终)."""
    base = pd.Timestamp("2024-01-02 10:00", tz="Asia/Shanghai")
    return [
        Bar(
            timestamp=int((base + pd.Timedelta(minutes=i + 1)).value),
            open=10.0,
            high=10.0,
            low=10.0,
            close=10.0,
            volume=1000.0,
            symbol=SYM,
        )
        for i in range(count)
    ]


def _frame(count: int = 4) -> pd.DataFrame:
    index = pd.date_range("2024-01-02", periods=count, freq="B")
    return pd.DataFrame(
        {
            "date": index,
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": 1e7,
            "symbol": SYM,
        }
    )


def _live(strategy: Any, **kwargs: Any) -> Any:
    aq.run_live(
        strategy_cls=strategy,
        instruments=[_instrument()],
        broker="replay",
        trading_mode="paper",
        gateway_options={"bars": _minute_bars(), "freq": "1min"},
        cash=1_000_000.0,
        show_progress=False,
        **kwargs,
    )
    return strategy


class _Counter(Strategy):
    def __init__(self) -> None:
        self.count = 0

    def on_bar(self, bar: Bar) -> None:
        self.count += 1


class _Plotting(_Counter):
    def on_start(self) -> None:
        self.ma = self.I(aq.SMA(3), name="ma3", plot=True)


def _leftovers(strategy: Any) -> List[str]:
    return sorted(name for name in WRAPPED_NAMES if name in vars(strategy))


@pytest.mark.parametrize(
    "kwargs", [{}, {"duration": "60s"}], ids=["bounded", "duration"]
)
def test_no_callback_wrapper_is_left_on_the_instance(kwargs: Any) -> None:
    """会话结束后实例上不留包装: 回调重新解析到策略类自己的方法."""
    strategy = _live(_Counter(), **kwargs)
    assert strategy.count == 15
    assert _leftovers(strategy) == []
    assert strategy.on_bar.__func__ is _Counter.on_bar


@pytest.mark.parametrize(
    "kwargs", [{}, {"duration": "60s"}], ids=["bounded", "duration"]
)
def test_same_instance_runs_a_second_live_session_in_full(kwargs: Any) -> None:
    """同一个实例再跑一次实盘: 仍处理全部 15 根, 而不是一根就结束."""
    strategy = _live(_Counter(), **kwargs)
    strategy.count = 0
    _live(strategy, **kwargs)
    assert strategy.count == 15


@pytest.mark.parametrize(
    "kwargs", [{}, {"duration": "60s"}], ids=["bounded", "duration"]
)
def test_same_instance_backtests_after_a_live_session(kwargs: Any) -> None:
    """同一个实例实盘后再回测: 正常跑完, 不被残留的包装中断."""
    strategy = _live(_Counter(), **kwargs)
    strategy.count = 0
    run_backtest(strategy=strategy, data=_frame(), symbols=SYM, show_progress=False)
    assert strategy.count == 4


def test_snapshot_flush_wrapper_is_removed_too() -> None:
    """接了指标流的会话会包 on_bar 做快照冲刷: 同样不留, 再跑时事件数不翻倍."""
    first: List[Any] = []
    strategy = _live(_Plotting(), on_event=first.append)
    assert strategy.count == 15
    assert _leftovers(strategy) == []

    second: List[Any] = []
    strategy.count = 0
    _live(strategy, on_event=second.append)
    assert strategy.count == 15
    assert _leftovers(strategy) == []


def test_main_and_slot_instances_are_both_restored() -> None:
    """多槽位: 主策略与槽位策略都恢复, 再跑一次两者都处理全部 bar."""
    main = _Counter()
    slot = _Counter()
    _live(main, strategies_by_slot={"other": slot})
    assert (main.count, slot.count) == (15, 15)
    assert _leftovers(main) == [] and _leftovers(slot) == []

    main.count = slot.count = 0
    _live(main, strategies_by_slot={"other": slot})
    assert (main.count, slot.count) == (15, 15)


def test_callback_assigned_on_the_instance_by_the_user_survives() -> None:
    """用户自己挂在实例上的回调不是框架的包装: 会话后原样还在."""
    seen: List[float] = []

    def custom(bar: Bar) -> None:
        seen.append(bar.close)

    strategy = _Counter()
    strategy.on_bar = custom  # type: ignore[method-assign]
    # 带时限的会话会包 on_bar: 还原时要放回用户的值, 而不是一删了之
    _live(strategy, duration="60s")
    assert len(seen) == 15
    assert vars(strategy)["on_bar"] is custom
    assert _leftovers(strategy) == ["on_bar"]


def test_wrappers_are_removed_when_the_session_fails_to_start() -> None:
    """会话起不来(槽位 on_start 抛错)时, 已装上的包装也要摘掉."""

    class _Boom(Strategy):
        def on_start(self) -> None:
            raise ValueError("slot refuses to start")

    main = _Counter()
    slot = _Boom()
    with pytest.raises(ValueError, match="slot refuses to start"):
        _live(main, on_event=lambda event: None, strategies_by_slot={"other": slot})
    assert _leftovers(main) == [] and _leftovers(slot) == []


def test_signal_reject_hook_is_removed_with_the_other_wrappers() -> None:
    """信号源的拒单钩子同样登记在案, 随会话结束摘掉."""

    class _Dispatcher:
        def __init__(self) -> None:
            self.rejected: List[Any] = []

        def handle_reject(self, order: Any) -> None:
            self.rejected.append(order)

    runner = LiveRunner.__new__(LiveRunner)
    dispatcher = _Dispatcher()
    strategy = _Counter()
    runner._bind_signal_reject_hook([strategy], dispatcher)
    strategy.on_reject("order-1")
    assert dispatcher.rejected == ["order-1"]
    assert _leftovers(strategy) == ["on_reject"]

    runner._restore_wrapped_callbacks()
    assert _leftovers(strategy) == []
    strategy.on_reject("order-2")
    assert dispatcher.rejected == ["order-1"]
