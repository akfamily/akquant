"""InstrumentConfig 逐品种 round_fill_price 与 volume_limit_pct.

混合品种回测里同一策略可对不同标的分别设置执行开关: 显式 InstrumentConfig
字段覆盖 StrategyConfig / 运行级全局默认, 未设置的品种沿用全局值; 续跑保留。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import akquant as aq
import pandas as pd
import pytest
from akquant import Strategy, run_backtest
from akquant.checkpoint import save_checkpoint
from akquant.config import BacktestConfig, InstrumentConfig, StrategyConfig

SYM_A = "600008.SH"
SYM_B = "600009.SH"
SLIPPAGE = {"type": "percent", "value": 0.002}
# 第 2 根开盘 10.50: 买入滑点 10.50*1.002=10.521(取整 10.53),
# 卖出滑点 10.50*0.998=10.479(取整 10.47)。
OPEN = 10.50
ROUNDED = 10.53
UNROUNDED = 10.521


class _BuyBoth(Strategy):
    """第一根 bar 对每个标的各市价买入一次(下一根 bar 开盘成交)."""

    quantity: int = 100

    def on_bar(self, bar: Any) -> None:
        sent = getattr(self, "_sent", None)
        if sent is None:
            sent = set()
            self._sent = sent
        if bar.symbol not in sent:
            sent.add(bar.symbol)
            self.buy(bar.symbol, int(self.quantity))


def _frame(opens: List[float], volumes: Optional[List[float]] = None) -> pd.DataFrame:
    idx = pd.date_range(
        "2025-01-02 09:31", periods=len(opens), freq="min", tz="Asia/Shanghai"
    )
    vols = volumes if volumes is not None else [1200.0] * len(opens)
    return pd.DataFrame(
        {
            "open": opens,
            "high": [o + 0.5 for o in opens],
            "low": [o - 0.5 for o in opens],
            "close": opens,
            "volume": vols,
        },
        index=idx,
    )


def _run(
    *,
    instruments: List[InstrumentConfig],
    round_fill_price: bool = False,
    volume_limit_pct: Optional[float] = None,
    quantity: int = 100,
    bars: int = 2,
) -> Any:
    config = BacktestConfig(
        strategy_config=StrategyConfig(
            initial_cash=1_000_000.0,
            commission_rate=0.0,
            round_fill_price=round_fill_price,
        ),
        instruments_config=instruments,
    )
    strategy = _BuyBoth()
    strategy.quantity = quantity
    opens = [OPEN] * bars
    return run_backtest(
        data={SYM_A: _frame(opens), SYM_B: _frame(opens)},
        symbols=[SYM_A, SYM_B],
        strategy=strategy,
        config=config,
        freq="1min",
        timezone="Asia/Shanghai",
        trading_calendar=["2025-01-02"],
        fill_policy=aq.NextOpen(),
        slippage=SLIPPAGE,
        volume_limit_pct=volume_limit_pct,
        show_progress=False,
    )


def _by_symbol(result: Any, column: str) -> Dict[str, List[float]]:
    executions = result.executions_df
    out: Dict[str, List[float]] = {}
    for symbol in (SYM_A, SYM_B):
        rows = executions[executions["symbol"] == symbol]
        out[symbol] = [round(float(v), 6) for v in rows[column]]
    return out


def _prices(result: Any) -> Dict[str, List[float]]:
    return _by_symbol(result, "price")


def test_instrument_round_fill_price_overrides_global_false() -> None:
    """全局关、仅 A 品种开启: A 取整到 10.53, B 保持连续值 10.521."""
    result = _run(
        instruments=[
            InstrumentConfig(
                symbol=SYM_A, asset_type="STOCK", tick_size=0.01, round_fill_price=True
            ),
            InstrumentConfig(symbol=SYM_B, asset_type="STOCK", tick_size=0.01),
        ]
    )
    assert _prices(result) == {SYM_A: [ROUNDED], SYM_B: [UNROUNDED]}


def test_instrument_round_fill_price_can_disable_global_true() -> None:
    """全局开、仅 A 品种显式关闭: A 保持 10.521, B 取整到 10.53."""
    result = _run(
        instruments=[
            InstrumentConfig(
                symbol=SYM_A, asset_type="STOCK", tick_size=0.01, round_fill_price=False
            ),
            InstrumentConfig(symbol=SYM_B, asset_type="STOCK", tick_size=0.01),
        ],
        round_fill_price=True,
    )
    assert _prices(result) == {SYM_A: [UNROUNDED], SYM_B: [ROUNDED]}


def test_instrument_volume_limit_pct_overrides_global_zero() -> None:
    """全局不限量、仅 A 设 0.25: bar 量 1200, A 只成交 300, B 成交 1000."""
    result = _run(
        instruments=[
            InstrumentConfig(symbol=SYM_A, asset_type="STOCK", volume_limit_pct=0.25),
            InstrumentConfig(symbol=SYM_B, asset_type="STOCK"),
        ],
        quantity=1000,
    )
    assert _by_symbol(result, "quantity") == {SYM_A: [300.0], SYM_B: [1000.0]}


def test_instrument_volume_limit_pct_zero_can_lift_global_limit() -> None:
    """全局 0.25、A 显式设 0 不限量: A 成交 1000, B 只成交 300."""
    result = _run(
        instruments=[
            InstrumentConfig(symbol=SYM_A, asset_type="STOCK", volume_limit_pct=0.0),
            InstrumentConfig(symbol=SYM_B, asset_type="STOCK"),
        ],
        volume_limit_pct=0.25,
        quantity=1000,
    )
    assert _by_symbol(result, "quantity") == {SYM_A: [1000.0], SYM_B: [300.0]}


class _BuyAFromThird(Strategy):
    """第 3 根 bar 买入 SYM_A; 序号随策略实例存进存档, 续跑接着数."""

    def __init__(self) -> None:
        super().__init__()
        self.index = 0

    def on_bar(self, bar: Any) -> None:
        if self.index == 2:
            self.buy(SYM_A, 100)
        self.index += 1


def test_resume_keeps_instrument_round_fill_price(tmp_path: Path) -> None:
    """品种级 round_fill_price 写进存档, 续跑后仍按品种生效."""
    config = BacktestConfig(
        strategy_config=StrategyConfig(
            initial_cash=1_000_000.0, commission_rate=0.0, round_fill_price=False
        ),
        instruments_config=[
            InstrumentConfig(
                symbol=SYM_A, asset_type="STOCK", tick_size=0.01, round_fill_price=True
            )
        ],
    )
    opens = [OPEN] * 5
    first: Any = run_backtest(
        data={SYM_A: _frame(opens[:2])},
        symbols=[SYM_A],
        strategy=_BuyAFromThird(),
        config=config,
        freq="1min",
        timezone="Asia/Shanghai",
        trading_calendar=["2025-01-02"],
        fill_policy=aq.NextOpen(),
        slippage=SLIPPAGE,
        show_progress=False,
    )
    path = tmp_path / "ckpt.pkl"
    save_checkpoint(first.engine, first.strategy, str(path), config=first)
    resumed = aq.run_from_checkpoint(
        str(path),
        data={SYM_A: _frame(opens)},
        symbols=SYM_A,
    )
    executions = resumed.executions_df
    assert [round(float(v), 6) for v in executions["price"]] == [ROUNDED]


def test_instrument_config_validates_execution_fields() -> None:
    """InstrumentConfig 显式校验两个字段的类型与取值范围."""
    assert (
        InstrumentConfig(symbol=SYM_A, round_fill_price=True).round_fill_price is True
    )
    assert InstrumentConfig(symbol=SYM_A, volume_limit_pct=0.0).volume_limit_pct == 0.0
    with pytest.raises(ValueError, match="round_fill_price"):
        InstrumentConfig(symbol=SYM_A, round_fill_price=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="volume_limit_pct"):
        InstrumentConfig(symbol=SYM_A, volume_limit_pct=-0.1)
    with pytest.raises(ValueError, match="volume_limit_pct"):
        InstrumentConfig(symbol=SYM_A, volume_limit_pct=float("nan"))
