# -*- coding: utf-8 -*-
"""未覆写 ``on_tick`` 时跳过逐 tick 的用户回调派发.

判定口径必须与原有 ``getattr(strategy, "on_tick")`` 派发一致: 类上覆写、
继承自用户基类、函数式包装器提供了回调、以及实例级赋值
(``strategy.on_tick = fn``) 都必须照常派发; 只有真正沿用框架基类空实现时才跳过。
"""

from typing import Any, List

from akquant import Strategy, run_backtest
from akquant.akquant import Tick
from akquant.backtest.engine import FunctionalStrategy
from akquant.backtest.fill_mode import CurrentClose
from akquant.strategy_framework_hooks import wants_tick_callback

SYMBOL = "TK_SKIP"
_BASE_NS = 1_672_707_000_000_000_000
_MINUTE_NS = 60_000_000_000


def _tick(minutes: int, price: float = 10.0) -> Tick:
    """构造一个 tick."""
    return Tick(
        timestamp=_BASE_NS + minutes * _MINUTE_NS,
        price=price,
        volume=100.0,
        symbol=SYMBOL,
    )


def _run(strategy: Any, ticks: List[Any]) -> Any:
    """跑一次 tick 回测."""
    run_backtest(
        data=ticks,
        strategy=strategy,
        symbols=[SYMBOL],
        initial_cash=100_000.0,
        show_progress=False,
        fill_policy=CurrentClose(),
    )
    return strategy


class _Plain(Strategy):
    """不重写 on_tick."""

    def on_start(self) -> None:
        """订阅标的."""
        self.subscribe(SYMBOL)


class _Overrides(Strategy):
    """类上重写 on_tick."""

    def on_tick(self, tick: Any) -> None:
        pass


class _Inherited(_Overrides):
    """通过用户基类继承 on_tick, 子类自身不定义."""


def test_plain_strategy_skips_tick_dispatch() -> None:
    """沿用基类空实现时跳过逐 tick 派发."""
    assert wants_tick_callback(_Plain()) is False


def test_overridden_tick_callback_is_dispatched() -> None:
    """类上覆写 on_tick 时照常派发."""
    assert wants_tick_callback(_Overrides()) is True


def test_inherited_override_counts() -> None:
    """通过用户基类继承 on_tick 也算已覆写."""
    assert wants_tick_callback(_Inherited()) is True


def test_instance_level_assignment_counts() -> None:
    """实例级赋值 on_tick 时照常派发."""
    strategy = _Plain()
    strategy.on_tick = lambda tick: None  # type: ignore[method-assign]
    assert wants_tick_callback(strategy) is True


def test_instance_assignment_after_cached_check_is_seen() -> None:
    """缓存按类判定, 但实例级赋值发生在其后也必须被看到."""
    strategy = _Plain()
    assert wants_tick_callback(strategy) is False
    strategy.on_tick = lambda tick: None  # type: ignore[method-assign]
    assert wants_tick_callback(strategy) is True


def test_functional_wrapper_without_tick_callback_skips() -> None:
    """函数式策略未提供 on_tick 时跳过."""
    strategy = FunctionalStrategy(initialize=None, on_bar=None, on_tick=None)
    assert wants_tick_callback(strategy) is False


def test_functional_wrapper_with_tick_callback_dispatches() -> None:
    """函数式策略提供了 on_tick 时照常派发."""
    strategy = FunctionalStrategy(
        initialize=None, on_bar=None, on_tick=lambda ctx, tick: None
    )
    assert wants_tick_callback(strategy) is True


def test_plain_strategy_does_not_enter_user_callback_node(monkeypatch: Any) -> None:
    """未覆写 on_tick 时不再走用户回调节点(其余 per-tick 记账保持不变)."""
    import akquant.strategy_events as events

    tick_calls: List[Any] = []
    original = events.call_user_callback

    def counting(strategy: Any, name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "on_tick":
            tick_calls.append(name)
        return original(strategy, name, *args, **kwargs)

    monkeypatch.setattr(events, "call_user_callback", counting)
    _run(_Plain(), [_tick(1), _tick(2), _tick(3)])
    assert tick_calls == []


def test_instance_assigned_on_tick_still_receives_every_tick() -> None:
    """实例级赋值在真实回测里也逐 tick 收到回调."""
    seen: List[int] = []
    strategy = _Plain()
    strategy.on_tick = lambda tick: seen.append(int(tick.timestamp))  # type: ignore[method-assign]
    _run(strategy, [_tick(1), _tick(2), _tick(3)])
    assert len(seen) == 3
