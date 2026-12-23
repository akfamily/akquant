"""印花税按成交日查时间表(issue #527).

A 股 broker_profile 模板默认带 ``CN_STOCK_STAMP_TAX_SCHEDULE``: 2023-08-28 之前的
卖出按 0.1%, 之后按 0.05%。显式传 ``stamp_tax_rate`` 时全程固定、不查表。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import akquant as aq
import pandas as pd
import pytest
from akquant import Bar, Strategy, run_backtest
from akquant.backtest.engine import _normalize_stamp_tax_schedule
from akquant.checkpoint import save_checkpoint

SYMBOL = "600000.SH"
# 2023-08-28(周一)印花税减半生效; 08-26、08-27 是周末。
DAYS = ["2023-08-23", "2023-08-24", "2023-08-25", "2023-08-28", "2023-08-29"]
# 第 i 根 bar 上的动作; 市价单在下一根 bar 的开盘成交。
# 卖单分别在 08-25(减半前)与 08-29(减半后)成交。
PLAN = {0: "buy", 1: "sell", 2: "buy", 3: "sell"}
PRICE = 100.0
QTY = 100


def _frame(days: List[str]) -> pd.DataFrame:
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
    """按 bar 序号执行 ``plan``; 序号随策略实例存进存档, 续跑接着数."""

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


def _run(days: List[str] = DAYS, **kwargs: Any) -> Any:
    kwargs.setdefault("initial_cash", 1_000_000.0)
    return run_backtest(
        data=_frame(days),
        strategy=_Planned,
        symbols=SYMBOL,
        show_progress=False,
        **kwargs,
    )


def _sells(result: Any) -> List[Tuple[str, float, float]]:
    """已成交卖单: ``(成交日, 成交额, 费用)``, 按成交时间排序."""
    orders = result.orders_df
    sells = orders[(orders["side"] == "sell") & (orders["filled_quantity"] > 0)]
    out = []
    for row in sells.sort_values("updated_at").itertuples():
        day = pd.Timestamp(row.updated_at).tz_convert("Asia/Shanghai").date()
        out.append(
            (
                day.isoformat(),
                float(row.avg_price) * float(row.filled_quantity),
                float(row.commission),
            )
        )
    return out


def _stamp_rates(result: Any, *, other_fees: Any = lambda turnover: 0.0) -> List[Any]:
    """从卖单费用里反推印花税率: ``(成交日, 税率)``."""
    return [
        (day, round((fee - other_fees(turnover)) / turnover, 6))
        for day, turnover, fee in _sells(result)
    ]


_NO_OTHER_FEES: Dict[str, Any] = {
    "commission_rate": 0.0,
    "min_commission": 0.0,
    "transfer_fee_rate": 0.0,
}


def test_cn_stock_profile_uses_schedule_by_trade_date() -> None:
    """模板默认查表: 08-25 的卖出 0.1%, 08-29 的卖出 0.05%."""
    result = _run(broker_profile="cn_stock_standard")
    # 模板: 佣金 0.03% 不足 5 元收 5 元, 过户费 0.001%
    rates = _stamp_rates(result, other_fees=lambda turnover: 5.0 + turnover * 0.00001)
    assert rates == [("2023-08-25", 0.001), ("2023-08-29", 0.0005)]
    # 策略读到的固定税率是时间表最新一档
    assert result.strategy.stamp_tax_rate == 0.0005
    assert result.resolved_config["stamp_tax_schedule"] == [
        ["2008-09-19", 0.001],
        ["2023-08-28", 0.0005],
    ]


@pytest.mark.parametrize(
    "profile", sorted(aq.backtest.engine._BROKER_PROFILE_TEMPLATES)
)
def test_every_cn_stock_profile_carries_the_schedule(profile: str) -> None:
    """三个 A 股模板都带时间表."""
    template = aq.backtest.engine._BROKER_PROFILE_TEMPLATES[profile]
    assert template["stamp_tax_schedule"] == aq.CN_STOCK_STAMP_TAX_SCHEDULE
    assert template["stamp_tax_rate"] == aq.CN_STOCK_STAMP_TAX_SCHEDULE[-1][1]


def test_explicit_rate_overrides_profile_schedule() -> None:
    """显式传固定税率: 全程用它, 不查模板的时间表."""
    result = _run(broker_profile="cn_stock_standard", stamp_tax_rate=0.0005)
    rates = _stamp_rates(result, other_fees=lambda turnover: 5.0 + turnover * 0.00001)
    assert rates == [("2023-08-25", 0.0005), ("2023-08-29", 0.0005)]
    assert result.resolved_config["stamp_tax_schedule"] == []


def test_without_profile_or_schedule_rate_stays_fixed() -> None:
    """不传模板也不传时间表: 行为不变, 固定税率."""
    result = _run(stamp_tax_rate=0.001, default_sellable_after_days=1, **_NO_OTHER_FEES)
    assert _stamp_rates(result) == [("2023-08-25", 0.001), ("2023-08-29", 0.001)]


@pytest.mark.parametrize("default_days", [0, 1])
def test_explicit_schedule_applies_with_either_default_rule(
    default_days: int,
) -> None:
    """显式时间表: 默认 T+0 或 T+1 都按成交日查表."""
    result = _run(
        stamp_tax_schedule=[("2023-08-28", 0.0005), ("2008-09-19", 0.001)],
        default_sellable_after_days=default_days,
        **_NO_OTHER_FEES,
    )
    assert _stamp_rates(result) == [("2023-08-25", 0.001), ("2023-08-29", 0.0005)]
    assert result.strategy.stamp_tax_rate == 0.0005


def test_trade_before_first_entry_uses_first_entry() -> None:
    """成交日早于时间表第一项: 取第一项的税率."""
    result = _run(
        stamp_tax_schedule=[("2023-08-28", 0.002), ("2023-08-29", 0.003)],
        default_sellable_after_days=1,
        **_NO_OTHER_FEES,
    )
    assert _stamp_rates(result) == [("2023-08-25", 0.002), ("2023-08-29", 0.003)]


def test_schedule_accepts_date_objects() -> None:
    """生效日可以是 date / Timestamp."""
    result = _run(
        stamp_tax_schedule=[
            (pd.Timestamp("2008-09-19").date(), 0.001),
            (pd.Timestamp("2023-08-28"), 0.0005),
        ],
        default_sellable_after_days=1,
        **_NO_OTHER_FEES,
    )
    assert _stamp_rates(result) == [("2023-08-25", 0.001), ("2023-08-29", 0.0005)]


def test_instrument_stamp_tax_override_stays_fixed() -> None:
    """按品种配置的印花税是固定税率, 不受时间表影响."""
    config = aq.BacktestConfig(
        strategy_config=aq.StrategyConfig(initial_cash=1_000_000.0),
        instruments_config=[aq.InstrumentConfig(symbol=SYMBOL, stamp_tax_rate=0.002)],
    )
    result = _run(
        config=config,
        stamp_tax_schedule=aq.CN_STOCK_STAMP_TAX_SCHEDULE,
        default_sellable_after_days=1,
        **_NO_OTHER_FEES,
    )
    assert _stamp_rates(result) == [("2023-08-25", 0.002), ("2023-08-29", 0.002)]


def test_rate_and_schedule_together_are_rejected() -> None:
    """固定税率与时间表同时显式传入: 报错."""
    with pytest.raises(ValueError, match="不能同时传"):
        _run(stamp_tax_rate=0.001, stamp_tax_schedule=aq.CN_STOCK_STAMP_TAX_SCHEDULE)


@pytest.mark.parametrize(
    "schedule",
    [
        [("2023-08-28", -0.001)],
        [("2023-08-28", float("nan"))],
        [("not-a-date", 0.001)],
        [("2023-08-28", 0.001), ("2023-08-28", 0.0005)],
        [("2023-08-28",)],
    ],
)
def test_invalid_schedule_is_rejected(schedule: Any) -> None:
    """非法时间表: 负税率、NaN、无效日期、重复生效日、缺项."""
    with pytest.raises(ValueError):
        _normalize_stamp_tax_schedule(schedule)


def test_schedule_is_normalized_and_sorted() -> None:
    """整理结果按生效日升序."""
    entries = _normalize_stamp_tax_schedule(
        [("2023-08-28", 0.0005), ("2008-09-19", 0.001)]
    )
    assert [(day.isoformat(), rate) for day, rate in entries] == [
        ("2008-09-19", 0.001),
        ("2023-08-28", 0.0005),
    ]


def _first_segment(tmp_path: Path) -> Path:
    """第一段: 08-21 买入(08-22 成交), 存档时持仓 100 股."""
    first: Any = run_backtest(
        data=_frame(["2023-08-21", "2023-08-22", "2023-08-23"]),
        strategy=_ResumePlanned,
        symbols=SYMBOL,
        initial_cash=1_000_000.0,
        broker_profile="cn_stock_standard",
        show_progress=False,
    )
    ckpt = tmp_path / "ckpt.pkl"
    save_checkpoint(first.engine, first.strategy, str(ckpt), config=first)
    return ckpt


class _ResumePlanned(_Planned):
    """第一段只买入; 续跑段 08-24 卖(08-25 成交)、08-25 买、08-28 卖(08-29 成交)."""

    def __init__(self) -> None:
        super().__init__()
        self.plan = {0: "buy", 3: "sell", 4: "buy", 5: "sell"}


_RESUME_DAYS = ["2023-08-24", "2023-08-25", "2023-08-28", "2023-08-29"]


def test_resume_keeps_schedule_from_checkpoint(tmp_path: Path) -> None:
    """续跑不再传模板: 时间表取自存档, 续跑段仍按成交日查表."""
    resumed = aq.run_from_checkpoint(
        str(_first_segment(tmp_path)), data=_frame(_RESUME_DAYS), symbols=SYMBOL
    )
    rates = _stamp_rates(resumed, other_fees=lambda turnover: 5.0 + turnover * 0.00001)
    assert rates == [("2023-08-25", 0.001), ("2023-08-29", 0.0005)]


def test_resume_explicit_rate_disables_schedule(tmp_path: Path) -> None:
    """续跑时显式传固定税率: 不再查存档里的时间表."""
    resumed = aq.run_from_checkpoint(
        str(_first_segment(tmp_path)),
        data=_frame(_RESUME_DAYS),
        symbols=SYMBOL,
        stamp_tax_rate=0.002,
    )
    rates = _stamp_rates(resumed, other_fees=lambda turnover: 5.0 + turnover * 0.00001)
    assert rates == [("2023-08-25", 0.002), ("2023-08-29", 0.002)]
