"""含滑点成交价的边界 ``MarketRulesConfig.slippage_price_bounds``(issue #530).

窄幅 bar(开盘价等于最高价或最低价)上滑点会把成交价推出当根 ``[最低价, 最高价]``。
缺省 ``"limit_only"`` 保持这一行为; ``"bar_hl"`` 把成交价钳回当根范围内。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Tuple

import akquant as aq
import pandas as pd
import pytest
from akquant import MarketRulesConfig, Strategy, run_backtest
from akquant.checkpoint import save_checkpoint
from akquant.config import (
    BacktestConfig,
    InstrumentConfig,
    StrategyConfig,
)

SYMBOL = "600008.SH"
SLIPPAGE = {"type": "percent", "value": 0.01}

# 第 2 根: 开盘价 = 最高价 10.0, 买入滑点后 10.1 高于最高价。
# 第 3 根: 开盘价 = 最低价 9.9, 卖出滑点后 9.801 低于最低价。
_NARROW = [
    (10.0, 10.2, 9.9, 10.0),
    (10.0, 10.0, 9.8, 9.9),
    (9.9, 10.1, 9.9, 10.0),
]
# 滑点后的价格仍在当根范围内。
_WIDE = [
    (10.0, 10.2, 9.9, 10.0),
    (10.0, 10.5, 9.5, 10.0),
    (10.0, 10.5, 9.5, 10.0),
]


class _BuyThenSell(Strategy):
    """第一根 bar 买入, 第二根 bar 卖出(都在下一根 bar 的开盘成交)."""

    def on_bar(self, bar: Any) -> None:
        if not getattr(self, "_bought", False):
            self._bought = True
            self.buy(bar.symbol, 100)
        elif not getattr(self, "_sold", False):
            self._sold = True
            self.sell(bar.symbol, 100)


def _feed(bars: List[Tuple[float, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [f"2026-01-{day:02d}" for day in range(5, 5 + len(bars))]
            ),
            "open": [bar[0] for bar in bars],
            "high": [bar[1] for bar in bars],
            "low": [bar[2] for bar in bars],
            "close": [bar[3] for bar in bars],
            "volume": 1_000_000.0,
            "symbol": SYMBOL,
        }
    )


def _prices(
    bars: List[Tuple[float, float, float, float]],
    stock: MarketRulesConfig,
    *,
    asset_type: Any = "STOCK",
) -> List[float]:
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=100_000.0, commission_rate=0.0),
        instruments_config=[
            InstrumentConfig(symbol=SYMBOL, asset_type=asset_type, tick_size=0.001)
        ],
        market_rules=stock,
    )
    result = run_backtest(
        data=_feed(bars),
        strategy=_BuyThenSell,
        config=config,
        slippage=SLIPPAGE,
        show_progress=False,
    )
    return [round(float(price), 6) for price in result.executions_df["price"]]


def test_default_lets_slippage_leave_bar_range() -> None:
    """缺省 limit_only: 成交价可以越过当根最高、最低价(行为不变)."""
    assert _prices(_NARROW, MarketRulesConfig()) == [10.1, 9.801]


@pytest.mark.parametrize("asset_type", ["STOCK", "FUND"])
def test_bar_hl_clamps_fill_price_into_bar_range(asset_type: Any) -> None:
    """bar_hl: 买入不高于当根最高价, 卖出不低于当根最低价; 股票与基金都生效."""
    stock = MarketRulesConfig(slippage_price_bounds="bar_hl")
    assert _prices(_NARROW, stock, asset_type=asset_type) == [10.0, 9.9]


def test_bar_hl_keeps_slippage_inside_bar_range() -> None:
    """bar_hl: 滑点后的价格本来就在当根范围内时不改."""
    stock = MarketRulesConfig(slippage_price_bounds="bar_hl")
    assert _prices(_WIDE, stock) == [10.1, 9.9]
    assert _prices(_WIDE, MarketRulesConfig()) == [10.1, 9.9]


def test_invalid_bounds_value_is_rejected() -> None:
    """非法取值在构造配置时报错."""
    with pytest.raises(ValueError, match="slippage_price_bounds"):
        MarketRulesConfig(slippage_price_bounds="bar")


# --------------------------------------------------------------------------- #
# 续跑: MarketRulesConfig 的撮合开关在续跑段同样生效
# --------------------------------------------------------------------------- #

_FILLER = (10.0, 10.2, 9.9, 10.0)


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


def _dated(
    bars: List[Tuple[float, float, float, float]],
    first_day: int,
    limits: Optional[Tuple[float, float]] = None,
) -> pd.DataFrame:
    frame = _feed(bars)
    frame["timestamp"] = pd.to_datetime(
        [f"2026-01-{day:02d}" for day in range(first_day, first_day + len(bars))]
    )
    if limits is not None:
        frame["limit_up"], frame["limit_down"] = limits
    return frame


def _checkpoint(tmp_path: Path, stock: Optional[MarketRulesConfig]) -> str:
    """第一段两根 bar、不下单, 存档."""
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=100_000.0, commission_rate=0.0),
        instruments_config=[
            InstrumentConfig(symbol=SYMBOL, asset_type="STOCK", tick_size=0.001)
        ],
        market_rules=stock,
    )
    first: Any = run_backtest(
        data=_dated([_FILLER, _FILLER], 5),
        strategy=_BuyThenSellFromThird,
        config=config,
        slippage=SLIPPAGE,
        show_progress=False,
    )
    path = tmp_path / "ckpt.pkl"
    save_checkpoint(first.engine, first.strategy, str(path), config=first)
    return str(path)


def _resumed_prices(checkpoint: str, data: pd.DataFrame, **kwargs: Any) -> List[float]:
    resumed = aq.run_from_checkpoint(checkpoint, data=data, symbols=SYMBOL, **kwargs)
    executions = resumed.executions_df
    if executions.empty:
        return []
    return [round(float(price), 6) for price in executions["price"]]


# 续跑段: 第 3 根买入, 在第 4 根(开盘价 = 最高价)成交; 第 4 根卖出, 在第 5 根
# (开盘价 = 最低价)成交。
_RESUME_NARROW = [_FILLER, _NARROW[1], _NARROW[2]]


def test_resume_keeps_bar_hl_from_checkpoint(tmp_path: Path) -> None:
    """第一段配了 bar_hl: 续跑不再传配置, 续跑段仍然钳价."""
    checkpoint = _checkpoint(
        tmp_path, MarketRulesConfig(slippage_price_bounds="bar_hl")
    )
    assert _resumed_prices(checkpoint, _dated(_RESUME_NARROW, 7)) == [10.0, 9.9]


def test_resume_without_stock_config_keeps_default(tmp_path: Path) -> None:
    """第一段没配: 续跑段保持缺省, 成交价可以越过当根范围."""
    checkpoint = _checkpoint(tmp_path, None)
    assert _resumed_prices(checkpoint, _dated(_RESUME_NARROW, 7)) == [10.1, 9.801]


def test_resume_config_overrides_checkpoint(tmp_path: Path) -> None:
    """续跑时传入的 market_rules 优先于存档."""
    checkpoint = _checkpoint(tmp_path, None)
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=100_000.0, commission_rate=0.0),
        market_rules=MarketRulesConfig(slippage_price_bounds="bar_hl"),
    )
    prices = _resumed_prices(checkpoint, _dated(_RESUME_NARROW, 7), config=config)
    assert prices == [10.0, 9.9]


def test_resume_keeps_price_limit_from_checkpoint(tmp_path: Path) -> None:
    """第一段开了涨跌停拦截: 续跑段的一字涨停板上买单不成交; 关闭则成交."""
    one_word = [_FILLER, (11.0, 11.0, 11.0, 11.0), (11.0, 11.0, 11.0, 11.0)]
    data = _dated(one_word, 7, limits=(11.0, 9.0))
    blocked = _checkpoint(tmp_path, MarketRulesConfig(enforce_price_limit=True))
    assert _resumed_prices(blocked, data) == []
    (tmp_path / "plain").mkdir()
    plain = _checkpoint(
        tmp_path / "plain", MarketRulesConfig(enforce_price_limit=False)
    )
    assert len(_resumed_prices(plain, data)) >= 1
