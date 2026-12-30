"""滑点后按标的 ``tick_size`` 向不利方向取整(issue #558).

开启 ``StrategyConfig.round_fill_price`` 后, 百分比滑点算出的成交价按最小价格
单位向不利方向取整(买向上、卖向下), 取整后再校验委托限价、严格涨跌停与启用的
``bar_hl`` 边界, 无法满足时本根不成交。缺省关闭, 成交价保持连续值。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Tuple

import akquant as aq
import pandas as pd
from akquant import MarketRulesConfig, Strategy, run_backtest
from akquant.checkpoint import save_checkpoint
from akquant.config import BacktestConfig, InstrumentConfig, StrategyConfig
from akquant.rules.models import ExecutionPolicy

SYMBOL = "600008.SH"
SLIPPAGE = {"type": "percent", "value": 0.002}

# 第 2 根开盘 10.50: 买入滑点 10.50*1.002=10.521(取整 10.53),
# 卖出滑点 10.50*0.998=10.479(取整 10.47)。
_WIDE = [
    (10.50, 10.80, 10.20, 10.50),
    (10.50, 10.80, 10.20, 10.50),
    (10.50, 10.80, 10.20, 10.50),
]


class _BuyThenSell(Strategy):
    """第一根 bar 买入, 第二根 bar 卖出(下一根 bar 开盘成交)."""

    def on_bar(self, bar: Any) -> None:
        if not getattr(self, "_bought", False):
            self._bought = True
            self.buy(bar.symbol, 100)
        elif not getattr(self, "_sold", False):
            self._sold = True
            self.sell(bar.symbol, 100)


class _BuyOnce(Strategy):
    """第一根 bar 市价买入一次."""

    def on_bar(self, bar: Any) -> None:
        if not getattr(self, "_sent", False):
            self._sent = True
            self.buy(bar.symbol, 100)


class _BuyLimit(Strategy):
    """第一根 bar 按 ``self.limit_price`` 挂限价买单."""

    limit_price: float = 0.0

    def on_bar(self, bar: Any) -> None:
        if not getattr(self, "_sent", False):
            self._sent = True
            self.buy(bar.symbol, 100, price=float(self.limit_price))


def _buy_limit(price: float) -> _BuyLimit:
    strategy = _BuyLimit()
    strategy.limit_price = price
    return strategy


def _frame(
    bars: List[Tuple[float, float, float, float]],
    *,
    limits: Optional[Tuple[float, float]] = None,
    first_day: int = 5,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    f"2026-01-{day:02d}"
                    for day in range(first_day, first_day + len(bars))
                ]
            ),
            "open": [bar[0] for bar in bars],
            "high": [bar[1] for bar in bars],
            "low": [bar[2] for bar in bars],
            "close": [bar[3] for bar in bars],
            "volume": 1_000_000.0,
            "symbol": SYMBOL,
        }
    )
    if limits is not None:
        frame["limit_up"], frame["limit_down"] = limits
    return frame


def _run(
    *,
    round_fill_price: bool = False,
    bars: List[Tuple[float, float, float, float]] = _WIDE,
    limits: Optional[Tuple[float, float]] = None,
    market_rules: Optional[MarketRulesConfig] = None,
    strategy: Any = _BuyThenSell,
    tick_size: float = 0.01,
) -> Any:
    config = BacktestConfig(
        strategy_config=StrategyConfig(
            initial_cash=100_000.0,
            commission_rate=0.0,
            round_fill_price=round_fill_price,
        ),
        instruments_config=[
            InstrumentConfig(symbol=SYMBOL, asset_type="STOCK", tick_size=tick_size)
        ],
        market_rules=market_rules,
    )
    return run_backtest(
        data=_frame(bars, limits=limits),
        strategy=strategy,
        config=config,
        slippage=SLIPPAGE,
        show_progress=False,
    )


def _prices(result: Any) -> List[float]:
    executions = result.executions_df
    if executions.empty:
        return []
    return [round(float(v), 6) for v in executions["price"]]


def test_default_is_off_and_keeps_continuous_price() -> None:
    """缺省不取整: 成交价仍是滑点后的连续值."""
    assert StrategyConfig().round_fill_price is False
    assert ExecutionPolicy().round_fill_price is False
    assert _prices(_run()) == [10.521, 10.479]


def test_round_fill_price_rounds_adverse() -> None:
    """开启后: 买向上到 10.53, 卖向下到 10.47; raw_price 保留滑点前基准价."""
    result = _run(round_fill_price=True)
    executions = result.executions_df
    assert _prices(result) == [10.53, 10.47]
    assert [round(float(v), 6) for v in executions["raw_price"]] == [10.5, 10.5]


def test_rounded_price_above_limit_does_not_fill() -> None:
    """限价买单: 取整后 10.53 高于限价 10.52, 不成交; 未取整时按 10.521 成交."""
    assert _prices(_run(strategy=_buy_limit(10.52))) == [10.521]
    result = _run(round_fill_price=True, strategy=_buy_limit(10.52))
    assert _prices(result) == []


def test_rounded_price_outside_bar_hl_does_not_fill() -> None:
    """bar_hl: 取整后越过当根最高价时不成交(不把取整后的价格钳回去)."""
    narrow = [
        (10.50, 10.52, 10.49, 10.50),
        (10.50, 10.52, 10.49, 10.50),
        (10.50, 10.52, 10.49, 10.50),
    ]
    bar_hl = MarketRulesConfig(slippage_price_bounds="bar_hl")
    assert _prices(_run(bars=narrow, market_rules=bar_hl)) == [10.52, 10.49]
    assert _prices(_run(bars=narrow, market_rules=bar_hl, round_fill_price=True)) == []


def test_rounded_price_at_strict_limit_up_does_not_fill() -> None:
    """严格涨跌停: 取整后 10.53 触板不成交; 未取整时 10.521 未触板可成交."""
    strict = MarketRulesConfig(enforce_price_limit=True, price_limit_mode="strict")
    limits = (10.53, 9.0)
    assert _prices(_run(limits=limits, market_rules=strict, strategy=_BuyOnce)) == [
        10.521
    ]
    result = _run(
        round_fill_price=True,
        limits=limits,
        market_rules=strict,
        strategy=_BuyOnce,
    )
    assert _prices(result) == []


class _BuyThenSellFromThird(Strategy):
    """第 3 根 bar 买入、第 4 根卖出; 序号随策略实例存进存档, 续跑接着数."""

    def __init__(self) -> None:
        super().__init__()
        self.index = 0

    def on_bar(self, bar: Any) -> None:
        if self.index == 2:
            self.buy(bar.symbol, 100)
        elif self.index == 3:
            self.sell(bar.symbol, 100)
        self.index += 1


def test_resume_keeps_round_fill_price(tmp_path: Path) -> None:
    """存档里的 round_fill_price 续跑后仍生效."""
    config = BacktestConfig(
        strategy_config=StrategyConfig(
            initial_cash=100_000.0, commission_rate=0.0, round_fill_price=True
        ),
        instruments_config=[
            InstrumentConfig(symbol=SYMBOL, asset_type="STOCK", tick_size=0.01)
        ],
    )
    first: Any = run_backtest(
        data=_frame(_WIDE[:2]),
        strategy=_BuyThenSellFromThird,
        config=config,
        slippage=SLIPPAGE,
        show_progress=False,
    )
    path = tmp_path / "ckpt.pkl"
    save_checkpoint(first.engine, first.strategy, str(path), config=first)
    resumed = aq.run_from_checkpoint(
        str(path), data=_frame(_WIDE, first_day=7), symbols=SYMBOL
    )
    assert _prices(resumed) == [10.53, 10.47]
