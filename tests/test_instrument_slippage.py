"""InstrumentConfig.slippage 生效, 优先级: 订单 > 品种 > 策略 > 全局."""

from typing import Any, Optional

import akquant
import pandas as pd
import pytest
from akquant import Bar, Strategy


def _bars() -> pd.DataFrame:
    ts = pd.date_range("2024-01-02 10:00", periods=3, freq="1min")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": 100.0,
            "high": 100.0,
            "low": 100.0,
            "close": 100.0,
            "volume": 100000,
            "symbol": "A",
        }
    )


class _BuyOnce(Strategy):
    order_slippage: Optional[dict[str, Any]]

    def on_bar(self, bar: Bar) -> None:
        if self.get_position("A") == 0 and not self.get_open_orders("A"):
            if self.order_slippage is None:
                self.buy(symbol="A", quantity=100)
            else:
                self.buy(symbol="A", quantity=100, slippage=self.order_slippage)


def _fill_price(
    instrument_slippage: Any = None,
    strategy_slippage: Any = None,
    order_slippage: Optional[dict[str, Any]] = None,
) -> float:
    strat = _BuyOnce()
    strat.order_slippage = order_slippage
    kwargs: dict[str, Any] = {}
    if strategy_slippage is not None:
        kwargs["strategy_slippage"] = {"_default": strategy_slippage}
    config = akquant.BacktestConfig(
        strategy_config=akquant.StrategyConfig(initial_cash=1_000_000.0),
        instruments_config=[
            akquant.InstrumentConfig(symbol="A", slippage=instrument_slippage)
        ],
    )
    result = akquant.run_backtest(
        data=_bars(), strategy=strat, config=config, show_progress=False, **kwargs
    )
    filled = result.orders_df[result.orders_df["filled_quantity"] > 0]
    return float(filled["avg_price"].iloc[0])


def test_instrument_slippage_applies() -> None:
    """全局滑点为 0 时, 品种级 InstrumentConfig.slippage 生效于成交价."""
    assert _fill_price({"type": "fixed", "value": 0.5}) == pytest.approx(100.5)


def test_instrument_beats_strategy_slippage() -> None:
    """品种级滑点优先于策略级 strategy_slippage."""
    price = _fill_price(
        {"type": "fixed", "value": 0.5},
        strategy_slippage={"type": "fixed", "value": 0.1},
    )
    assert price == pytest.approx(100.5)


def test_order_slippage_beats_instrument() -> None:
    """订单级显式 slippage 优先于品种级滑点."""
    price = _fill_price(
        {"type": "fixed", "value": 0.5}, order_slippage={"type": "fixed", "value": 0.2}
    )
    assert price == pytest.approx(100.2)


def test_ticks_slippage_uses_instrument_tick() -> None:
    """Ticks 类型品种滑点按该标的 tick_size 换算(股票 tick 0.01, 3 跳 = 0.03)."""
    assert _fill_price({"type": "ticks", "value": 3}) == pytest.approx(100.03)


class _BuyEachOnce(Strategy):
    def on_bar(self, bar: Bar) -> None:
        if self.get_position(bar.symbol) == 0 and not self.get_open_orders(bar.symbol):
            self.buy(symbol=bar.symbol, quantity=100)


def test_global_ticks_slippage_uses_each_instrument_tick() -> None:
    """全局 ticks 滑点按各标的自己的 tick_size 换算, 混合股票(0.01)与 ETF(0.001)."""
    data = pd.concat([_bars(), _bars().assign(symbol="B")], ignore_index=True)
    config = akquant.BacktestConfig(
        strategy_config=akquant.StrategyConfig(initial_cash=1_000_000.0),
        instruments_config=[
            akquant.InstrumentConfig(symbol="A", asset_type="STOCK", tick_size=0.01),
            akquant.InstrumentConfig(symbol="B", asset_type="FUND", tick_size=0.001),
        ],
    )
    result = akquant.run_backtest(
        data=data,
        strategy=_BuyEachOnce,
        config=config,
        slippage={"type": "ticks", "value": 2},
        show_progress=False,
    )
    filled = result.orders_df[result.orders_df["filled_quantity"] > 0]
    prices = filled.groupby("symbol")["avg_price"].first()
    assert float(prices["A"]) == pytest.approx(100.02)
    assert float(prices["B"]) == pytest.approx(100.002)


class _BuyThenSellWithSlippage(Strategy):
    def on_bar(self, bar: Bar) -> None:
        if self.get_open_orders(bar.symbol):
            return
        if self.get_position(bar.symbol) == 0:
            if not getattr(self, "_bought", False):
                self._bought = True
                self.buy(symbol=bar.symbol, quantity=100)
            return
        self.sell(
            symbol=bar.symbol, quantity=100, slippage={"type": "fixed", "value": 1.0}
        )


def test_sell_slippage_is_floored_at_one_tick() -> None:
    """滑点大于价格时卖出价不为 0 或负数, 下限是 1 个 tick(股票 0.01)."""
    ts = pd.date_range("2024-01-02", periods=4, freq="D", tz="Asia/Shanghai")
    data = pd.DataFrame(
        {
            "timestamp": ts,
            "open": 0.5,
            "high": 0.5,
            "low": 0.5,
            "close": 0.5,
            "volume": 100000,
            "symbol": "A",
        }
    )
    result = akquant.run_backtest(
        data=data, strategy=_BuyThenSellWithSlippage, show_progress=False
    )
    filled = result.orders_df[result.orders_df["filled_quantity"] > 0]
    sells = filled[filled["side"].astype(str).str.lower() == "sell"]
    assert len(sells) == 1
    assert float(sells["avg_price"].iloc[0]) == pytest.approx(0.01)
