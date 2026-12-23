"""`StrategyConfig` 的执行配置字段：印花税时间表、零量 bar 下单策略.

12/15 遗留项：这两项原先只能经 `run_backtest(...)` 参数传入，配置对象里没有对应
字段；平台侧按配置对象组织回测时无法表达。另含一条成交日口径测试：印花税按成交
时戳的**自然日**查表，不是按交易日。
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pandas as pd
from akquant import (
    BacktestConfig,
    Bar,
    CurrentClose,
    Strategy,
    StrategyConfig,
    run_backtest,
)

SYMBOL = "600000.SH"
PRICE = 100.0
QTY = 100
# 2023-08-28(周一)印花税减半生效; 08-26、08-27 是周末。
DAYS = ["2023-08-23", "2023-08-24", "2023-08-25", "2023-08-28", "2023-08-29"]
# 市价单在下一根 bar 的开盘成交: 卖单分别落在 08-25(减半前)与 08-29(减半后)。
PLAN = {0: "buy", 1: "sell", 2: "buy", 3: "sell"}
SCHEDULE = [("2008-09-19", 0.001), ("2023-08-28", 0.0005)]


def _frame(days: List[str] = DAYS) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(days),
            "open": PRICE,
            "high": PRICE,
            "low": PRICE,
            "close": PRICE,
            "volume": 1_000_000.0,
            "symbol": SYMBOL,
        }
    )


class _Planned(Strategy):
    """按 bar 序号执行 ``PLAN``."""

    def __init__(self) -> None:
        super().__init__()
        self.index = 0
        self.plan: Dict[int, str] = dict(PLAN)

    def on_bar(self, bar: Bar) -> None:
        action = self.plan.get(self.index)
        self.index += 1
        if action == "buy":
            self.buy(bar.symbol, QTY)
        elif action == "sell":
            self.sell(bar.symbol, QTY)


def _stamp_rates(result: Any) -> List[Tuple[str, float]]:
    """从已成交卖单费用里反推印花税率（佣金/过户费为 0）: ``(成交日, 税率)``."""
    orders = result.orders_df
    sells = orders[(orders["side"] == "sell") & (orders["filled_quantity"] > 0)]
    out: List[Tuple[str, float]] = []
    for row in sells.sort_values("updated_at").itertuples():
        day = pd.Timestamp(row.updated_at).tz_convert("Asia/Shanghai").date()
        turnover = float(row.avg_price) * float(row.filled_quantity)
        out.append((day.isoformat(), round(float(row.commission) / turnover, 6)))
    return out


def _zero_fee_strategy_config(**overrides: Any) -> StrategyConfig:
    base: Dict[str, Any] = {
        "commission_rate": 0.0,
        "min_commission": 0.0,
        "transfer_fee_rate": 0.0,
    }
    base.update(overrides)
    return StrategyConfig(**base)


def _run(**kwargs: Any) -> Any:
    kwargs.setdefault("initial_cash", 1_000_000.0)
    kwargs.setdefault("strategy", _Planned)
    kwargs.setdefault("symbols", SYMBOL)
    kwargs.setdefault("show_progress", False)
    return run_backtest(data=_frame(), **kwargs)


def test_config_stamp_tax_schedule_drives_rates() -> None:
    """经配置对象给时间表，卖出按成交日查表."""
    config = BacktestConfig(
        strategy_config=_zero_fee_strategy_config(stamp_tax_schedule=SCHEDULE)
    )
    result = _run(config=config)
    assert _stamp_rates(result) == [("2023-08-25", 0.001), ("2023-08-29", 0.0005)]
    assert result.resolved_config["stamp_tax_schedule"] == [
        ["2008-09-19", 0.001],
        ["2023-08-28", 0.0005],
    ]


def test_explicit_rate_param_overrides_config_schedule() -> None:
    """显式传 ``stamp_tax_rate`` 时全程固定税率，配置里的时间表不生效."""
    config = BacktestConfig(
        strategy_config=_zero_fee_strategy_config(stamp_tax_schedule=SCHEDULE)
    )
    result = _run(config=config, stamp_tax_rate=0.002)
    assert _stamp_rates(result) == [("2023-08-25", 0.002), ("2023-08-29", 0.002)]
    assert result.resolved_config["stamp_tax_schedule"] == []


class _RateRecorder(Strategy):
    """记录 ``on_start`` 与每根 bar 读到的 ``self.stamp_tax_rate``."""

    def __init__(self) -> None:
        super().__init__()
        self.start_rate: float | None = None
        self.rates: List[float] = []

    def on_start(self) -> None:
        self.start_rate = self.stamp_tax_rate

    def on_bar(self, bar: Bar) -> None:
        self.rates.append(self.stamp_tax_rate)


def test_strategy_stamp_tax_rate_follows_trade_date() -> None:
    """查表时 ``self.stamp_tax_rate`` 随成交日变化；开跑前读到最新一档."""
    result = _run(
        strategy=_RateRecorder,
        stamp_tax_schedule=SCHEDULE,
        commission_rate=0.0,
        min_commission=0.0,
        transfer_fee_rate=0.0,
    )
    strategy = result.strategy
    assert strategy.start_rate == 0.0005
    # DAYS: 08-23、08-24、08-25 在减半前，08-28、08-29 在之后
    assert strategy.rates == [0.001, 0.001, 0.001, 0.0005, 0.0005]


# --- 零量 bar 下单策略 -------------------------------------------------------

A = "510300.SH"
_GAP = [
    ("2026-01-05 13:10", 4.70, 50_000.0),
    ("2026-01-05 13:11", 4.70, 0.0),
    ("2026-01-05 13:12", 4.72, 83_200.0),
    ("2026-01-05 13:13", 4.73, 60_000.0),
]


class _BuyOnFirstBar(Strategy):
    def on_bar(self, bar: Bar) -> None:
        if not getattr(self, "_sent", False):
            self._sent = True
            self.buy(A, 100)


def _gap_frame() -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.to_datetime([row[0] for row in _GAP])).tz_localize(
        "Asia/Shanghai"
    )
    opens = [row[1] for row in _GAP]
    return pd.DataFrame(
        {
            "open": opens,
            "high": [o + 0.01 for o in opens],
            "low": [o - 0.01 for o in opens],
            "close": opens,
            "volume": [row[2] for row in _GAP],
        },
        index=idx,
    )


def _run_gap(**kwargs: Any) -> Any:
    kwargs.setdefault("initial_cash", 1_000_000.0)
    kwargs.setdefault("strategy", _BuyOnFirstBar)
    kwargs.setdefault("symbols", [A])
    kwargs.setdefault("show_progress", False)
    return run_backtest(data=_gap_frame(), **kwargs)


def test_config_zero_volume_orders_keeps_order() -> None:
    """配置对象里给 ``keep_intraday``，零量 bar 不再按停牌拒单."""
    config = BacktestConfig(
        strategy_config=StrategyConfig(zero_volume_orders="keep_intraday")
    )
    result = _run_gap(config=config)
    assert (result.orders_df["filled_quantity"] > 0).any()


def test_param_reject_overrides_config_keep_intraday() -> None:
    """显式传 ``reject`` 时覆盖配置里的 ``keep_intraday``."""
    config = BacktestConfig(
        strategy_config=StrategyConfig(zero_volume_orders="keep_intraday")
    )
    result = _run_gap(config=config, zero_volume_orders="reject")
    assert not (result.orders_df["filled_quantity"] > 0).any()


# --- 成交日口径：自然日而非交易日 -------------------------------------------

_NIGHT_BARS = [
    # (本地时刻, 动作)；夜盘 21:00～23:00 属于**下一个交易日**，自然日仍是当天。
    ("2024-01-02 10:00", "buy"),
    ("2024-01-02 22:00", "sell"),
    ("2024-01-02 22:01", "buy"),
    ("2024-01-03 10:00", "sell"),
]


class _NightPlanned(Strategy):
    def __init__(self) -> None:
        super().__init__()
        self.index = 0
        self.plan = {i: action for i, (_, action) in enumerate(_NIGHT_BARS)}

    def on_bar(self, bar: Bar) -> None:
        action = self.plan.get(self.index)
        self.index += 1
        if action == "buy":
            self.buy(bar.symbol, QTY)
        elif action == "sell":
            self.sell(bar.symbol, QTY)


def _night_frame() -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.to_datetime([ts for ts, _ in _NIGHT_BARS])).tz_localize(
        "Asia/Shanghai"
    )
    return pd.DataFrame(
        {
            "open": [PRICE] * len(idx),
            "high": [PRICE] * len(idx),
            "low": [PRICE] * len(idx),
            "close": [PRICE] * len(idx),
            "volume": [1_000_000.0] * len(idx),
        },
        index=idx,
    )


def test_stamp_tax_uses_natural_date_not_trading_day() -> None:
    """夜盘 22:00 的成交按自然日（01-02）查表，虽然它属于 01-03 这个交易日."""
    night_schedule = [("2008-09-19", 0.001), ("2024-01-03", 0.0005)]
    result = run_backtest(
        data=_night_frame(),
        strategy=_NightPlanned,
        symbols=SYMBOL,
        initial_cash=1_000_000.0,
        show_progress=False,
        # 夜盘 21:00～23:00 落到下一个交易日, 用来区分自然日与交易日
        sessions={"default": "CN_FUTURES_NIGHT_23"},
        fill_policy=CurrentClose(),
        default_sellable_after_days=0,
        stamp_tax_schedule=night_schedule,
        commission_rate=0.0,
        min_commission=0.0,
        transfer_fee_rate=0.0,
    )
    assert _stamp_rates(result) == [("2024-01-02", 0.001), ("2024-01-03", 0.0005)]
