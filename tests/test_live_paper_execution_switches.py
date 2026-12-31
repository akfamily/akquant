"""run_live paper 与回测的执行开关对称性(2026-12-31 复查 P1).

回测已下发的 ``round_fill_price``(全局 + 逐品种)、逐品种 ``volume_limit_pct``
与 ``state_provider_execution_check`` 在 live paper 也必须生效, 且走同一套下发
口径(见 :mod:`akquant.execution_switches`): 同一策略 ``run_backtest`` 与
``run_live(trading_mode="paper")`` 在这些开关上的行为一致。
"""

from __future__ import annotations

from typing import Any, List, Optional

import pandas as pd
import pytest
from akquant import AssetType, Instrument, MarketRulesConfig, Strategy, run_live
from akquant.akquant import Bar
from akquant.config import StrategyConfig
from akquant.order_rules import TradeState

_SYMBOL = "PAPER_A"
_STAMPS = ["2023-01-03 09:31:00", "2023-01-03 09:32:00", "2023-01-03 09:33:00"]


def _instrument(symbol: str = _SYMBOL, **kwargs: Any) -> Instrument:
    """构造一个整股可交易的股票标的; 额外字段(取整/量限)按需传入."""
    return Instrument(
        symbol=symbol,
        asset_type=AssetType.Stock,
        multiplier=1.0,
        margin_ratio=1.0,
        tick_size=0.01,
        lot_size=1,
        **kwargs,
    )


def _bars(
    symbol: str = _SYMBOL,
    stamps: Optional[List[str]] = None,
    prices: Optional[List[float]] = None,
    volume: float = 1e9,
) -> List[Bar]:
    """按时间戳与价格构造 bar 序列(价格缺省恒为 10)."""
    stamps = stamps or _STAMPS
    prices = prices or [10.0] * len(stamps)
    return [
        Bar(
            timestamp=int(pd.Timestamp(text, tz="Asia/Shanghai").value),
            open=price,
            high=price,
            low=price,
            close=price,
            volume=volume,
            symbol=symbol,
        )
        for text, price in zip(stamps, prices)
    ]


class _BuyOnce(Strategy):
    """每个标的首根 bar 买入 100 股, 记录成交."""

    def __init__(self) -> None:
        """记录成交与已下单标的."""
        self.qty = 100.0
        self.trades: List[Any] = []
        self._bought: set = set()

    def on_bar(self, bar: Bar) -> None:
        """每个标的只买一次."""
        if bar.symbol not in self._bought:
            self._bought.add(bar.symbol)
            self.buy(bar.symbol, self.qty)

    def on_trade(self, trade: Any) -> None:
        """记录成交."""
        self.trades.append(trade)


def _run(
    instruments: Optional[List[Instrument]] = None,
    *,
    strategy: Optional[_BuyOnce] = None,
    bars: Optional[List[Bar]] = None,
    **kwargs: Any,
) -> _BuyOnce:
    """跑一个 replay paper 会话, 返回带成交记录的策略实例."""
    strat = strategy or _BuyOnce()
    run_live(
        strategy_cls=strat,
        instruments=instruments or [_instrument()],
        broker="replay",
        trading_mode="paper",
        gateway_options={"bars": bars or _bars()},
        cash=10_000_000.0,
        show_progress=False,
        duration="60s",
        **kwargs,
    )
    assert strat.trades, "paper 会话未产生成交"
    return strat


def test_round_fill_price_global_from_strategy_config() -> None:
    """round_fill_price 经 StrategyConfig 在 paper 会话生效: 滑点价按 tick 取整."""
    slippage = {"type": "fixed", "value": 0.003}
    default = _run(slippage=slippage).trades[0]
    rounded = _run(
        slippage=slippage,
        strategy_config=StrategyConfig(
            initial_cash=10_000_000.0, round_fill_price=True
        ),
    ).trades[0]

    assert float(default.price) == pytest.approx(10.003)
    assert float(rounded.price) == pytest.approx(10.01)


def test_round_fill_price_default_off() -> None:
    """缺省不取整, 与此前行为一致."""
    trade = _run(slippage={"type": "fixed", "value": 0.003}).trades[0]

    assert float(trade.price) == pytest.approx(10.003)


def test_instrument_round_fill_price_overrides_global() -> None:
    """Instrument.round_fill_price 按品种覆盖全局开关(显式 False 也生效)."""
    bars = sorted(
        _bars("PAPER_A") + _bars("PAPER_B"),
        key=lambda b: (b.timestamp, b.symbol),
    )
    strat = _run(
        instruments=[
            _instrument("PAPER_A", round_fill_price=True),
            _instrument("PAPER_B", round_fill_price=False),
        ],
        bars=bars,
        slippage={"type": "fixed", "value": 0.003},
        strategy_config=StrategyConfig(
            initial_cash=10_000_000.0, round_fill_price=True
        ),
    )
    prices = {t.symbol: float(t.price) for t in strat.trades}
    assert prices == pytest.approx({"PAPER_A": 10.01, "PAPER_B": 10.003})


def test_instrument_volume_limit_overrides_global() -> None:
    """Instrument.volume_limit_pct 按品种覆盖全局量限, 未设置的回落到全局."""
    bars = sorted(
        _bars("PAPER_A", volume=100.0) + _bars("PAPER_B", volume=100.0),
        key=lambda b: (b.timestamp, b.symbol),
    )
    strat = _run(
        instruments=[
            _instrument("PAPER_A", volume_limit_pct=0.25),
            _instrument("PAPER_B"),
        ],
        bars=bars,
    )
    quantities = {t.symbol: float(t.quantity) for t in strat.trades}
    # PAPER_A 被量限截断到 25%; PAPER_B 未设置且全局为 0(不限制)
    assert quantities == pytest.approx({"PAPER_A": 25.0, "PAPER_B": 100.0})


def test_instrument_execution_fields_validate() -> None:
    """Instrument 的逐品种执行字段拒绝非法取值."""
    with pytest.raises(ValueError):
        _instrument(volume_limit_pct=-0.1)
    with pytest.raises(ValueError):
        _instrument(volume_limit_pct=float("nan"))


def _halt_minute_32() -> Any:
    """09:32 停牌的 state_provider, 记录被调用时的时间戳."""
    seen: List[Any] = []

    def provider(symbol: str, timestamp: Any) -> TradeState:
        seen.append(timestamp)
        t = pd.Timestamp(timestamp)
        ok = t.minute != 32
        return TradeState(tradeable=ok, reason="" if ok else "halt", board="main")

    provider.seen = seen  # type: ignore[attr-defined]
    return provider


def test_state_provider_execution_check_blocks_halted_bar_in_paper() -> None:
    """开启后: 09:32 停牌不成交, 09:33 恢复后按 12.0 成交."""
    provider = _halt_minute_32()
    rules = MarketRulesConfig(
        state_provider=provider,
        state_provider_execution_check=True,
    )
    strat = _run(
        bars=_bars(prices=[10.0, 11.0, 12.0]),
        market_rules=rules,
    )

    assert float(strat.trades[0].price) == pytest.approx(12.0)
    # 回调按策略时区的 Timestamp 调用了 provider, 覆盖 09:32
    minutes = {pd.Timestamp(ts).minute for ts in provider.seen}  # type: ignore[attr-defined]
    assert 32 in minutes


def test_state_provider_execution_check_default_off_fills_on_halted_bar() -> None:
    """缺省关闭: 09:32 停牌也照常按 11.0 成交(与此前行为一致)."""
    provider = _halt_minute_32()
    rules = MarketRulesConfig(state_provider=provider)
    strat = _run(
        bars=_bars(prices=[10.0, 11.0, 12.0]),
        market_rules=rules,
    )

    assert float(strat.trades[0].price) == pytest.approx(11.0)
