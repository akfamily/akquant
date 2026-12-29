"""涨跌停撮合拦截(issue #504)的端到端行为(经 run_backtest).

涨跌停价来自行情 DataFrame 里的数值列(默认 ``limit_up`` / ``limit_down``),
经 ``dataframe_to_arrays`` 的 extra 通道进入 ``Bar.extra``; 撮合层按
``MarketRulesConfig.enforce_price_limit`` 开关与 ``price_limit_mode`` 拦截。
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd
import pytest
from akquant import MarketRulesConfig, Strategy, run_backtest
from akquant.config import (
    BacktestConfig,
    InstrumentConfig,
    StrategyConfig,
)

SYMBOL = "600008.SH"


class _BuyOnce(Strategy):
    """第一根 bar 上买入 100 股, 其余 bar 不再下单."""

    def on_bar(self, bar: Any) -> None:
        _ = bar
        if getattr(self, "_done", False):
            return
        self._done = True
        self.buy(SYMBOL, 100)


class _BuyThenSell(Strategy):
    """第一根 bar 买入, 第二根 bar 卖出(卖单在下一根 bar 撮合)."""

    def on_bar(self, bar: Any) -> None:
        _ = bar
        if not getattr(self, "_bought", False):
            self._bought = True
            self.buy(SYMBOL, 100)
        elif not getattr(self, "_sold", False):
            self._sold = True
            self.sell(SYMBOL, 100)


def _feed(
    bars: list[tuple[float, float, float, float]],
    limits: Optional[tuple[float, float]] = None,
    keys: tuple[str, str] = ("limit_up", "limit_down"),
) -> pd.DataFrame:
    """构造日线行情; ``limits=(涨停, 跌停)`` 时按 ``keys`` 追加两列自定义字段."""
    frame = pd.DataFrame(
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
    if limits is not None:
        frame[keys[0]] = limits[0]
        frame[keys[1]] = limits[1]
    return frame


def _config(stock: MarketRulesConfig) -> BacktestConfig:
    return BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=100_000.0, commission_rate=0.0),
        instruments_config=[
            InstrumentConfig(symbol=SYMBOL, asset_type="STOCK", tick_size=0.01)
        ],
        market_rules=stock,
    )


_ONE_WORD_LIMIT_UP = [
    (10.0, 10.2, 9.9, 10.0),
    (11.0, 11.0, 11.0, 11.0),
    (11.0, 11.0, 11.0, 11.0),
]


def test_buy_blocked_when_next_bar_opens_at_limit_up() -> None:
    """买单在涨停板上撮合不成交, 订单保留到数据结束仍无成交."""
    result = run_backtest(
        data=_feed(_ONE_WORD_LIMIT_UP, limits=(11.0, 9.0)),
        strategy=_BuyOnce,
        show_progress=False,
        config=_config(MarketRulesConfig(enforce_price_limit=True)),
    )
    assert result.executions_df.empty


def test_buy_fills_when_price_limit_disabled() -> None:
    """同一份数据, 不开启拦截时正常成交(证明拦截来自配置而非数据)."""
    result = run_backtest(
        data=_feed(_ONE_WORD_LIMIT_UP, limits=(11.0, 9.0)),
        strategy=_BuyOnce,
        show_progress=False,
        config=_config(MarketRulesConfig(enforce_price_limit=False)),
    )
    prices = [float(price) for price in result.executions_df["price"]]
    assert prices == [11.0]


def test_buy_fills_when_bar_opens_below_limit_up() -> None:
    """成交价低于涨停价(盘中摸过板)不拦, 按成交价成交."""
    data = _feed(
        [(10.0, 10.2, 9.9, 10.0), (10.5, 11.0, 10.4, 11.0)],
        limits=(11.0, 9.0),
    )
    result = run_backtest(
        data=data,
        strategy=_BuyOnce,
        show_progress=False,
        config=_config(MarketRulesConfig(enforce_price_limit=True)),
    )
    prices = [float(price) for price in result.executions_df["price"]]
    assert prices == [10.5]


def test_price_limit_mode_switches_between_strict_and_one_word() -> None:
    """同一份"盘中打开过板"的行情: strict 触板即拦, one_word 放行."""
    data = _feed(
        [(10.0, 10.2, 9.9, 10.0), (11.0, 11.0, 10.4, 11.0)],
        limits=(11.0, 9.0),
    )
    strict = run_backtest(
        data=data,
        strategy=_BuyOnce,
        show_progress=False,
        config=_config(MarketRulesConfig(enforce_price_limit=True)),
    )
    assert strict.executions_df.empty

    one_word = run_backtest(
        data=data,
        strategy=_BuyOnce,
        show_progress=False,
        config=_config(
            MarketRulesConfig(enforce_price_limit=True, price_limit_mode="one_word")
        ),
    )
    prices = [float(price) for price in one_word.executions_df["price"]]
    assert prices == [11.0]


def test_sell_blocked_at_limit_down() -> None:
    """卖单在跌停板上不成交: 只留下前面的买入成交."""
    data = _feed(
        [
            (10.0, 10.2, 9.9, 10.0),
            (10.0, 10.2, 9.9, 10.0),
            (9.0, 9.0, 9.0, 9.0),
            (9.0, 9.0, 9.0, 9.0),
        ],
        limits=(11.0, 9.0),
    )
    result = run_backtest(
        data=data,
        strategy=_BuyThenSell,
        show_progress=False,
        config=_config(MarketRulesConfig(enforce_price_limit=True)),
    )
    fills = result.executions_df.to_dict("records")
    assert len(fills) == 1
    assert float(fills[0]["price"]) == 10.0


def test_missing_limit_columns_pass_through() -> None:
    """行情没有涨跌停列时放行, 不因缺数据卡住撮合."""
    data = _feed(_ONE_WORD_LIMIT_UP)
    result = run_backtest(
        data=data,
        strategy=_BuyOnce,
        show_progress=False,
        config=_config(MarketRulesConfig(enforce_price_limit=True)),
    )
    assert not result.executions_df.empty


def test_custom_limit_column_names() -> None:
    """按配置的列名读取涨跌停价."""
    data = _feed(_ONE_WORD_LIMIT_UP, limits=(11.0, 9.0), keys=("upper", "lower"))
    blocked = run_backtest(
        data=data,
        strategy=_BuyOnce,
        show_progress=False,
        config=_config(
            MarketRulesConfig(
                enforce_price_limit=True,
                limit_up_key="upper",
                limit_down_key="lower",
            )
        ),
    )
    assert blocked.executions_df.empty

    default_keys = run_backtest(
        data=data,
        strategy=_BuyOnce,
        show_progress=False,
        config=_config(MarketRulesConfig(enforce_price_limit=True)),
    )
    assert not default_keys.executions_df.empty


def test_invalid_price_limit_mode_raises() -> None:
    """未知模式直接报错, 不静默落到某个口径."""
    with pytest.raises(ValueError):
        MarketRulesConfig(price_limit_mode="touch")


def test_blank_limit_key_raises() -> None:
    """空列名报错, 避免静默读不到涨跌停价."""
    with pytest.raises(ValueError):
        MarketRulesConfig(limit_up_key="  ")


def test_price_limit_applies_to_futures() -> None:
    """期货行情带涨跌停列且品种校验开关开启时同样拦截."""
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=1_000_000.0, commission_rate=0.0),
        instruments_config=[
            InstrumentConfig(
                symbol=SYMBOL,
                asset_type="FUTURES",
                tick_size=0.01,
                multiplier=1.0,
                margin_ratio=1.0,
            )
        ],
        market_rules=MarketRulesConfig(enforce_price_limit=True),
    )
    result = run_backtest(
        data=_feed(_ONE_WORD_LIMIT_UP, limits=(11.0, 9.0)),
        strategy=_BuyOnce,
        show_progress=False,
        config=config,
    )
    assert result.executions_df.empty


def test_price_limit_skips_options() -> None:
    """期权不做涨跌停拦截: 行情带同名列仍按正常撮合成交."""
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=1_000_000.0, commission_rate=0.0),
        instruments_config=[
            InstrumentConfig(
                symbol=SYMBOL,
                asset_type="OPTION",
                option_type="CALL",
                strike_price=10.0,
                expiry_date=20991231,
                underlying_symbol="600010.SH",
                multiplier=1.0,
                tick_size=0.01,
                lot_size=1,
            ),
            InstrumentConfig(symbol="600010.SH", asset_type="FUND"),
        ],
        market_rules=MarketRulesConfig(enforce_price_limit=True),
    )
    result = run_backtest(
        data=_feed(_ONE_WORD_LIMIT_UP, limits=(11.0, 9.0)),
        strategy=_BuyOnce,
        show_progress=False,
        config=config,
    )
    assert not result.executions_df.empty
