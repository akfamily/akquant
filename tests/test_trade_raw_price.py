"""成交记录的 ``raw_price``: 滑点前的撮合基准价(issue #530)."""

from __future__ import annotations

import math
import pickle
from typing import Any, List, Optional, Tuple

import pandas as pd
import pytest
from akquant import (
    AssetType,
    MarketRulesConfig,
    OrderSide,
    Strategy,
    Trade,
    run_backtest,
)
from akquant.config import (
    BacktestConfig,
    InstrumentConfig,
    StrategyConfig,
)

SYMBOL = "600008.SH"
SLIPPAGE = {"type": "percent", "value": 0.01}
# 第 2 根开盘价 = 最高价 10.0(买入滑点后 10.1 越界);
# 第 3 根开盘价 = 最低价 9.9(卖出滑点后 9.801 越界)。
_NARROW = [
    (10.0, 10.2, 9.9, 10.0, 1e6),
    (10.0, 10.0, 9.8, 9.9, 1e6),
    (9.9, 10.1, 9.9, 10.0, 1e6),
]


class _BuyThenSell(Strategy):
    """第一根 bar 买入, 第二根 bar 卖出; 记下 on_trade 收到的成交."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: List[Tuple[float, Optional[float]]] = []
        self._step = 0

    def on_bar(self, bar: Any) -> None:
        self._step += 1
        if self._step == 1:
            self.buy(bar.symbol, 100)
        elif self._step == 2:
            self.sell(bar.symbol, 100)

    def on_trade(self, trade: Any) -> None:
        self.seen.append((round(float(trade.price), 6), trade.raw_price))


class _BuyOnce(Strategy):
    def on_bar(self, bar: Any) -> None:
        if not getattr(self, "_sent", False):
            self._sent = True
            self.buy(bar.symbol, 100)


def _frame(bars: List[Tuple[float, float, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [f"2026-01-{day:02d}" for day in range(5, 5 + len(bars))]
            ),
            "open": [bar[0] for bar in bars],
            "high": [bar[1] for bar in bars],
            "low": [bar[2] for bar in bars],
            "close": [bar[3] for bar in bars],
            "volume": [bar[4] for bar in bars],
            "symbol": SYMBOL,
        }
    )


def _run(
    stock: Optional[MarketRulesConfig] = None,
    *,
    strategy: Any = _BuyThenSell,
    bars: List[Tuple[float, float, float, float, float]] = _NARROW,
    **kwargs: Any,
) -> Any:
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=100_000.0, commission_rate=0.0),
        instruments_config=[
            InstrumentConfig(symbol=SYMBOL, asset_type="STOCK", tick_size=0.001)
        ],
        market_rules=stock,
    )
    return run_backtest(
        data=_frame(bars),
        strategy=strategy,
        config=config,
        slippage=SLIPPAGE,
        show_progress=False,
        **kwargs,
    )


def _columns(result: Any) -> Tuple[List[float], List[float]]:
    executions = result.executions_df
    return (
        [round(float(v), 6) for v in executions["price"]],
        [round(float(v), 6) for v in executions["raw_price"]],
    )


def test_raw_price_is_the_price_before_slippage() -> None:
    """缺省: price 含滑点, raw_price 是滑点前的开盘价."""
    assert _columns(_run()) == ([10.1, 9.801], [10.0, 9.9])


def test_raw_price_unchanged_by_bar_clamp() -> None:
    """bar_hl 把成交价钳回当根范围, raw_price 仍是基准价."""
    result = _run(MarketRulesConfig(slippage_price_bounds="bar_hl"))
    assert _columns(result) == ([10.0, 9.9], [10.0, 9.9])


def test_raw_price_on_trade_object() -> None:
    """on_trade 收到的 Trade 也带 raw_price."""
    strategy = _BuyThenSell()
    _run(strategy=strategy)
    assert strategy.seen == [(10.1, 10.0), (9.801, 9.9)]


def test_trade_constructor_and_pickle_keep_raw_price() -> None:
    """raw_price 可不传(None); 传了能读回, pickle 往返不丢."""
    plain = Trade("t1", "o1", SYMBOL, OrderSide.Buy, 100, 10.1, 0.0, 0, 0)
    assert plain.raw_price is None
    assert pickle.loads(pickle.dumps(plain)).raw_price is None

    priced = Trade(
        "t2", "o2", SYMBOL, OrderSide.Buy, 100, 10.1, 0.0, 0, 0, raw_price=10.0
    )
    assert priced.raw_price == pytest.approx(10.0)
    assert pickle.loads(pickle.dumps(priced)).raw_price == pytest.approx(10.0)


class _OpenPriceMatcher:
    """自定义撮合器: 按开盘价成交, 不给 raw_price."""

    def match(
        self, order: Any, event: Any, _instrument: Any, bar_index: int
    ) -> Optional[Trade]:
        return Trade(
            f"t{bar_index}",
            str(order.id),
            str(order.symbol),
            order.side,
            float(order.quantity),
            float(event.open),
            0.0,
            int(event.timestamp),
            int(bar_index),
        )


def test_custom_matcher_without_raw_price_gives_nan() -> None:
    """自定义撮合器没给基准价: 成交表里列还在, 值为 NaN."""
    result = _run(
        strategy=_BuyOnce, custom_matchers={AssetType.Stock: _OpenPriceMatcher()}
    )
    executions = result.executions_df
    assert [float(v) for v in executions["price"]] == [10.0]
    assert math.isnan(float(executions.iloc[0]["raw_price"]))
