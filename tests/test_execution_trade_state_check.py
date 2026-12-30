"""执行时按 state_provider 复核交易资格(issue #556).

``MarketRulesConfig.state_provider_execution_check=True`` 时, 回测启动按每根
bar 的执行事件时间戳预解析可交易标记; 在途委托遇到不可交易的 bar 不成交、
订单保留, 其余单按原 TIF 处理。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

import akquant as aq
import pandas as pd
from akquant import MarketRulesConfig, Strategy, TimeInForce, run_backtest
from akquant.checkpoint import save_checkpoint
from akquant.config import BacktestConfig, InstrumentConfig, StrategyConfig
from akquant.order_rules import TradeState

SYMBOL = "000001.SZ"


class _Once(Strategy):
    """第一根 bar 市价买入 25000 股(下一根 bar 开盘成交)."""

    time_in_force: Any = None

    def on_bar(self, bar: Any) -> None:
        if not getattr(self, "_sent", False):
            self._sent = True
            self.buy(bar.symbol, 25000, time_in_force=self.time_in_force)


def _frame(opens: List[float]) -> pd.DataFrame:
    idx = pd.date_range(
        "2025-01-02 09:31", periods=len(opens), freq="min", tz="Asia/Shanghai"
    )
    highs = [o + 0.2 if i == 1 else o for i, o in enumerate(opens)]
    lows = [o - 0.1 if i == 1 else o for i, o in enumerate(opens)]
    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": opens,
            "volume": [100_000.0] * len(opens),
            "amount": [1_000_000.0] * len(opens),
            "limit_up": [11.0] * len(opens),
            "limit_down": [9.0] * len(opens),
        },
        index=idx,
    )


def _run(
    *,
    check: bool,
    state_provider: Any,
    opens: Optional[List[float]] = None,
    strategy: Any = None,
    strict: bool = False,
    data: Optional[Any] = None,
    **kwargs: Any,
) -> Any:
    rules = MarketRulesConfig(
        enforce_price_limit=True,
        price_limit_mode="strict",
        state_provider=state_provider,
        state_provider_strict=strict,
        state_provider_execution_check=check,
        rule_tables=(aq.CNStockRules(),),
    )
    frame = _frame(opens or [10.0, 10.0, 10.5])
    return run_backtest(
        data=data if data is not None else {SYMBOL: frame},
        symbols=[SYMBOL],
        strategy=strategy if strategy is not None else _Once(),
        freq="1min",
        timezone="Asia/Shanghai",
        trading_calendar=["2025-01-02"],
        initial_cash=1_000_000.0,
        fill_policy=aq.NextOpen(),
        zero_volume_orders="keep_intraday",
        volume_limit_pct=0.25,
        market_rules=rules,
        slippage={"type": "percent", "value": 0.0},
        show_progress=False,
        **kwargs,
    )


def _halt_minute_32() -> Any:
    seen: List[Any] = []

    def provider(symbol: str, timestamp: Any) -> TradeState:
        seen.append(timestamp)
        t = pd.Timestamp(timestamp)
        ok = t.minute != 32
        return TradeState(tradeable=ok, reason="" if ok else "halt", board="main")

    provider.seen = seen  # type: ignore[attr-defined]
    return provider


def _fills(result: Any) -> List[Any]:
    executions = result.executions_df
    if executions.empty:
        return []
    return [
        (round(float(price), 6), float(qty))
        for price, qty in zip(executions["price"], executions["quantity"])
    ]


def test_default_off_fills_on_halted_bar() -> None:
    """缺省关闭: 09:32 停牌也照常成交(与旧行为一致)."""
    provider = _halt_minute_32()
    result = _run(check=False, state_provider=provider)
    assert _fills(result) == [(10.0, 25000.0)]


def test_execution_check_blocks_halted_bar_and_fills_when_resumed() -> None:
    """开启后: 09:32 不成交, 09:33 恢复交易后成交."""
    provider = _halt_minute_32()
    result = _run(check=True, state_provider=provider)
    assert _fills(result) == [(10.5, 25000.0)]
    # 预解析确实按 bar 执行事件时间戳调用过 provider, 且覆盖 09:32
    minutes = {pd.Timestamp(ts).minute for ts in provider.seen}  # type: ignore[attr-defined]
    assert 32 in minutes


def test_execution_check_ioc_still_cancels_on_halted_bar() -> None:
    """IOC 遇不可交易 bar 不成交, 但仍按原 TIF 在该 bar 撤销."""
    strategy = _Once()
    strategy.time_in_force = TimeInForce.IOC
    result = _run(check=True, state_provider=_halt_minute_32(), strategy=strategy)
    assert _fills(result) == []
    assert result.orders_df["status"].str.lower().tolist() == ["cancelled"]


def test_execution_check_strict_missing_state_blocks_all() -> None:
    """state_provider_strict 下 provider 返回 None 视为不可交易, 全部不成交."""
    result = _run(
        check=True,
        state_provider=lambda symbol, timestamp: None,
        strict=True,
    )
    assert _fills(result) == []


def test_execution_check_without_provider_keeps_old_behavior() -> None:
    """没有 state_provider 时无从判定, 照常成交."""
    result = _run(check=True, state_provider=None)
    assert _fills(result) == [(10.0, 25000.0)]


def test_policy_dict_round_trips_execution_check() -> None:
    """state_provider_execution_check 随 policy_dict 往返."""
    rules = MarketRulesConfig(state_provider_execution_check=True)
    assert rules.policy_dict()["state_provider_execution_check"] is True
    restored = MarketRulesConfig.from_policy_dict(rules.policy_dict())
    assert restored.state_provider_execution_check is True
    assert MarketRulesConfig().state_provider_execution_check is False


def _halt_minute_34(symbol: str, timestamp: Any) -> TradeState:
    """模块级提供者(可 pickle 进存档): 09:34 不可交易."""
    ok = pd.Timestamp(timestamp).minute != 34
    return TradeState(tradeable=ok, reason="" if ok else "halt")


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


def test_resume_keeps_execution_check(tmp_path: Path) -> None:
    """存档开着执行时复核: 续跑段在不可交易 bar 不成交, 下一根恢复后成交."""
    idx = pd.date_range("2025-01-02 09:31", periods=4, freq="min", tz="Asia/Shanghai")
    frame = pd.DataFrame(
        {
            "open": [10.0, 10.0, 10.0, 10.5],
            "high": [10.0, 10.0, 10.0, 10.5],
            "low": [10.0, 10.0, 10.0, 10.5],
            "close": [10.0, 10.0, 10.0, 10.5],
            "volume": [100_000.0] * 4,
            "limit_up": [11.0] * 4,
            "limit_down": [9.0] * 4,
        },
        index=idx,
    )
    rules = MarketRulesConfig(
        state_provider=_halt_minute_34,
        state_provider_execution_check=True,
        rule_tables=(aq.CNStockRules(),),
    )
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=100_000.0, commission_rate=0.0),
        instruments_config=[
            InstrumentConfig(symbol=SYMBOL, asset_type="STOCK", tick_size=0.01)
        ],
        market_rules=rules,
    )
    first: Any = run_backtest(
        data={SYMBOL: frame.iloc[:2]},
        symbols=[SYMBOL],
        strategy=_BuyThenSellFromThird(),
        freq="1min",
        timezone="Asia/Shanghai",
        trading_calendar=["2025-01-02"],
        config=config,
        show_progress=False,
    )
    path = tmp_path / "ckpt.pkl"
    save_checkpoint(first.engine, first.strategy, str(path), config=first)
    resumed = aq.run_from_checkpoint(
        str(path), data={SYMBOL: frame.iloc[2:]}, symbols=[SYMBOL]
    )
    executions = resumed.executions_df
    assert [round(float(v), 6) for v in executions["price"]] == [10.5]
