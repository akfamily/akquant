"""``run_backtest`` 收到用不上的关键字参数时不再静默丢弃.

传策略类时, 未声明的参数一直会报错; 传策略实例或函数式策略时, 多余的参数过去
被直接丢掉: 参数名拼错、或把只能经 ``config`` 传入的配置直接传进来, 回测照常
跑完但配置没有生效。现在三种写法口径一致:

1. 引擎自己经 ``**kwargs`` 读取的参数(``multiplier``、``lot_size`` 等)照常生效,
   三种写法都不报错;
2. 其余参数: 严格模式(默认)抛 ``TypeError``, 非严格模式告警后忽略;
3. ``instruments_config`` 直接传入时, 报错里指出正确传法。
"""

import logging
from typing import Any, List

import akquant as aq
import numpy as np
import pandas as pd
import pytest

SYMBOL = "600000.SH"


def _data() -> pd.DataFrame:
    index = pd.date_range(
        "2024-09-18 09:31", periods=10, freq="1min", tz="Asia/Shanghai"
    )
    close = 10.0 + np.arange(len(index)) * 0.01
    return pd.DataFrame(
        {
            "symbol": SYMBOL,
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": 1e5,
        },
        index=index,
    )


class _Probe(aq.Strategy):
    """记下第一根 bar 上的合约乘数与静态属性."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: List[Any] = []

    def on_bar(self, bar: aq.Bar) -> None:
        if not self.seen:
            snapshot = self.get_instrument(bar.symbol)
            self.seen.append((snapshot.multiplier, dict(snapshot.static_attrs)))


def _on_bar(ctx: Any, bar: aq.Bar) -> None:
    """函数式策略: 什么都不做."""


def _run(strategy: Any, **kwargs: Any) -> Any:
    return aq.run_backtest(
        data=_data(),
        strategy=strategy,
        symbols=SYMBOL,
        freq="1min",
        show_progress=False,
        **kwargs,
    )


@pytest.mark.parametrize("make", [_Probe, lambda: _Probe, lambda: _on_bar])
def test_unknown_kwarg_raises_for_every_strategy_form(make: Any) -> None:
    """策略实例、策略类、函数式策略: 拼错的参数名都报错."""
    with pytest.raises(TypeError, match="comission_rate"):
        _run(make(), comission_rate=0.001)


@pytest.mark.parametrize("make", [_Probe, lambda: _Probe, lambda: _on_bar])
def test_engine_kwargs_are_not_rejected(make: Any) -> None:
    """引擎经 kwargs 读取的参数不算未知参数, 传策略类时也一样."""
    result = _run(make(), multiplier=7.0, margin_ratio=1.0, tick_size=0.01)
    assert result is not None


def test_message_points_to_the_right_place_for_each_form() -> None:
    """报错给出各自的正确做法: 实例在构造时给, 函数式策略走 context."""
    with pytest.raises(TypeError, match="构造实例时给出"):
        _run(_Probe(), fast=5)
    with pytest.raises(TypeError, match=r"context=\{"):
        _run(_on_bar, fast=5)

    # 函数式策略经 context 传值: 不报错, 值能读到
    seen: List[Any] = []

    def on_bar(ctx: Any, bar: aq.Bar) -> None:
        if not seen:
            seen.append(ctx.fast)

    _run(on_bar, context={"fast": 5})
    assert seen == [5]


def test_engine_kwarg_still_takes_effect_with_instance() -> None:
    """引擎参数照常生效."""
    strategy = _Probe()
    _run(strategy, multiplier=7.0)
    assert strategy.seen == [(7.0, {})]


def test_misplaced_instruments_config_names_the_right_entry() -> None:
    """``instruments_config`` 直接传入: 报错并指出要放进 BacktestConfig."""
    configs = [aq.InstrumentConfig(symbol=SYMBOL, static_attrs={"is_st": True})]
    for strategy in (_Probe(), _Probe, _on_bar):
        with pytest.raises(TypeError, match=r"BacktestConfig\(instruments_config="):
            _run(strategy, instruments_config=configs)

    # 正确传法: 配置生效
    strategy = _Probe()
    _run(
        strategy,
        config=aq.BacktestConfig(
            strategy_config=aq.StrategyConfig(), instruments_config=configs
        ),
    )
    assert strategy.seen == [(1.0, {"is_st": True})]


def test_non_strict_mode_warns_and_ignores(caplog: pytest.LogCaptureFixture) -> None:
    """非严格模式: 告警后忽略, 回测照常完成."""
    strategy = _Probe()
    with caplog.at_level(logging.WARNING):
        result = _run(strategy, strict_strategy_params=False, comission_rate=0.001)
    assert result is not None
    assert strategy.seen == [(1.0, {})]
    assert any(
        "comission_rate" in record.getMessage() and "已忽略" in record.getMessage()
        for record in caplog.records
    )


def test_declared_strategy_param_with_engine_name_is_still_injected() -> None:
    """策略自己声明了与引擎参数同名的字段时, 值照样注入策略."""

    class _Declared(aq.Strategy):
        multiplier = aq.FloatParam(1.0)
        captured: List[float] = []

        def on_bar(self, bar: aq.Bar) -> None:
            if not _Declared.captured:
                _Declared.captured.append(float(self.params.multiplier))

    _run(_Declared, multiplier=3.0)
    assert _Declared.captured == [3.0]
