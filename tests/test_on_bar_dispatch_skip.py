# -*- coding: utf-8 -*-
"""未覆写 ``on_bar`` 时跳过逐 bar 的用户回调派发.

判定口径必须与原有 ``getattr(strategy, "on_bar")`` 派发一致: 类上覆写、
继承自用户基类、函数式包装器提供了回调、以及**实例级赋值**
(``strategy.on_bar = fn``, 见 test_live_instance_reuse 等) 都必须照常派发;
只有真正沿用框架基类空实现时才跳过。
"""

from typing import Any

import akquant as aq
import pandas as pd
from akquant import Strategy
from akquant.backtest.engine import FunctionalStrategy
from akquant.strategy_framework_hooks import wants_bar_callback


class _Plain(Strategy):
    """只重写 on_bars, 不重写 on_bar."""

    def on_bars(self, batch: Any) -> None:
        pass


class _Overrides(Strategy):
    def on_bar(self, bar: Any) -> None:
        pass


class _Inherited(_Overrides):
    """通过用户基类继承 on_bar, 子类自身不定义."""


def test_plain_strategy_skips_bar_dispatch() -> None:
    """沿用基类空实现时跳过逐 bar 派发."""
    assert wants_bar_callback(_Plain()) is False


def test_overridden_bar_callback_is_dispatched() -> None:
    """类上覆写 on_bar 时照常派发."""
    assert wants_bar_callback(_Overrides()) is True


def test_inherited_override_counts() -> None:
    """通过用户基类继承 on_bar 也算已覆写."""
    assert wants_bar_callback(_Inherited()) is True


def test_instance_level_assignment_counts() -> None:
    """实例级赋值 on_bar 时照常派发."""
    strategy = _Plain()
    strategy.on_bar = lambda bar: None  # type: ignore[method-assign]
    assert wants_bar_callback(strategy) is True


def test_instance_assignment_after_cached_check_is_seen() -> None:
    """缓存按类判定, 但实例级赋值发生在其后也必须被看到."""
    strategy = _Plain()
    assert wants_bar_callback(strategy) is False
    strategy.on_bar = lambda bar: None  # type: ignore[method-assign]
    assert wants_bar_callback(strategy) is True


def test_functional_wrapper_without_bar_callback_skips() -> None:
    """函数式策略未提供 on_bar 时跳过."""
    strategy = FunctionalStrategy(initialize=None, on_bar=None)
    assert wants_bar_callback(strategy) is False


def test_functional_wrapper_with_bar_callback_dispatches() -> None:
    """函数式策略提供了 on_bar 时照常派发."""
    strategy = FunctionalStrategy(initialize=None, on_bar=lambda ctx, bar: None)
    assert wants_bar_callback(strategy) is True


def _data() -> dict[str, pd.DataFrame]:
    ts = pd.date_range("2024-01-02 09:31", periods=3, freq="1min", tz="Asia/Shanghai")
    return {
        "A": pd.DataFrame(
            {
                "date": ts,
                "open": [10.0, 10.1, 10.2],
                "high": [10.5, 10.6, 10.7],
                "low": [9.5, 9.6, 9.7],
                "close": [10.0, 10.1, 10.2],
                "volume": [1e6, 1e6, 1e6],
                "symbol": "A",
            }
        )
    }


def test_plain_strategy_does_not_enter_user_callback_node(monkeypatch: Any) -> None:
    """未覆写 on_bar 时不再走用户回调节点(其余 per-bar 记账保持不变)."""
    import akquant.strategy_events as events

    bar_calls: list[Any] = []
    original = events.call_user_callback

    def counting(strategy: Any, name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "on_bar":
            bar_calls.append(name)
        return original(strategy, name, *args, **kwargs)

    monkeypatch.setattr(events, "call_user_callback", counting)
    aq.run_backtest(
        data=_data(), strategy=_Plain(), initial_cash=1e6, show_progress=False
    )
    assert bar_calls == []


def test_instance_assigned_on_bar_still_receives_every_bar() -> None:
    """实例级赋值在真实回测里也逐 bar 收到回调."""
    seen: list[int] = []
    strategy = _Plain()
    strategy.on_bar = lambda bar: seen.append(int(bar.timestamp))  # type: ignore[method-assign]
    aq.run_backtest(
        data=_data(), strategy=strategy, initial_cash=1e6, show_progress=False
    )
    assert len(seen) == 3
