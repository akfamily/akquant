"""零量 bar 上排队订单的处理 ``run_backtest(zero_volume_orders=...)``(issue #530).

缺省 ``"reject"``: 下一根 bar 成交的订单遇到该标的的零量 bar 按停牌拒单。
``"keep_intraday"``: 订单创建的那个交易日内继续挂着, 留到下一根有量的 bar 撮合;
到下一交易日的第一根 bar 仍是零量时拒单(日线停牌的行为不变)。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import akquant as aq
import pandas as pd
import pytest
from akquant import AssetType, Strategy, TimeInForce, Trade, run_backtest
from akquant.checkpoint import save_checkpoint

TZ = "Asia/Shanghai"
A = "510300.SH"
B = "510500.SH"


def _minutes(rows: List[Tuple[str, float, float]]) -> pd.DataFrame:
    """``(本地时刻, 开盘价, 成交量)`` 的 1 分钟 K 线."""
    idx = pd.DatetimeIndex(pd.to_datetime([row[0] for row in rows])).tz_localize(TZ)
    opens = [row[1] for row in rows]
    return pd.DataFrame(
        {
            "open": opens,
            "high": [o + 0.01 for o in opens],
            "low": [o - 0.01 for o in opens],
            "close": opens,
            "volume": [row[2] for row in rows],
        },
        index=idx,
    )


# 13:10 下单; 13:11 零量; 13:12 恢复成交。
_GAP = [
    ("2026-01-05 13:10", 4.70, 50_000.0),
    ("2026-01-05 13:11", 4.70, 0.0),
    ("2026-01-05 13:12", 4.72, 83_200.0),
    ("2026-01-05 13:13", 4.73, 60_000.0),
]
# 14:40 下单; 当日余下的 bar 都是零量(避开 14:57 起的收盘集合竞价: 竞价时段的
# 零量 bar 本来就不算停牌); 次日开盘恢复成交。
_DRY_CLOSE = [
    ("2026-01-05 14:40", 4.70, 50_000.0),
    ("2026-01-05 14:41", 4.70, 0.0),
    ("2026-01-05 14:42", 4.70, 0.0),
    ("2026-01-06 09:31", 4.80, 90_000.0),
    ("2026-01-06 09:32", 4.81, 90_000.0),
]


class _BuyOnFirstBar(Strategy):
    def on_bar(self, bar: Any) -> None:
        if not getattr(self, "_sent", False):
            self._sent = True
            self.buy(A, 100)


class _BuyFromThirdBar(Strategy):
    """前两根 bar 不动(第一段), 第三根 bar 买入."""

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def on_bar(self, bar: Any) -> None:
        self.count += 1
        if self.count == 3:
            self.buy(A, 100)


def _run(data: Any, **kwargs: Any) -> Any:
    kwargs.setdefault("strategy", _BuyOnFirstBar)
    kwargs.setdefault("symbols", [A])
    kwargs.setdefault("freq", "1min")
    return run_backtest(
        data=data,
        initial_cash=100_000.0,
        commission_rate=0.0,
        min_commission=0.0,
        stamp_tax_rate=0.0,
        transfer_fee_rate=0.0,
        show_progress=False,
        **kwargs,
    )


def _fills(result: Any) -> List[Tuple[str, float]]:
    executions = result.executions_df
    if executions.empty:
        return []
    return [
        (stamp.strftime("%m-%d %H:%M"), round(float(price), 4))
        for stamp, price in zip(executions["timestamp"], executions["price"])
    ]


def test_default_rejects_on_zero_volume_bar() -> None:
    """缺省: 零量 bar 上按停牌拒单(行为不变)."""
    result = _run({A: _minutes(_GAP)})

    order = result.orders_df.iloc[0]
    assert order["status"] == "rejected"
    assert "zero volume" in order["reject_reason"]
    assert _fills(result) == []


def test_keep_fills_on_next_bar_with_volume() -> None:
    """keep: 零量那一分钟不成交也不拒, 下一根有量的 bar 按开盘价成交."""
    result = _run({A: _minutes(_GAP)}, zero_volume_orders="keep_intraday")

    assert result.orders_df.iloc[0]["status"] == "filled"
    assert _fills(result) == [("01-05 13:12", 4.72)]


class _BuyDayOrderOnFirstBar(Strategy):
    def on_bar(self, bar: Any) -> None:
        if not getattr(self, "_sent", False):
            self._sent = True
            self.buy(A, 100, time_in_force=TimeInForce.Day)


def test_keep_day_order_expires_at_close() -> None:
    """当日余下的 bar 都是零量: Day 单收盘过期, 不拖到次日成交."""
    result = _run(
        {A: _minutes(_DRY_CLOSE)},
        strategy=_BuyDayOrderOnFirstBar,
        zero_volume_orders="keep_intraday",
    )

    assert result.orders_df.iloc[0]["status"] == "expired"
    assert _fills(result) == []


def test_keep_gtc_order_fills_at_next_day_open() -> None:
    """当日余下的 bar 都是零量: GTC 单(缺省)留到次日第一根有量的 bar 成交."""
    result = _run({A: _minutes(_DRY_CLOSE)}, zero_volume_orders="keep_intraday")

    assert _fills(result) == [("01-06 09:31", 4.8)]


def test_keep_rejects_when_next_day_still_has_no_volume() -> None:
    """次日第一根 bar 仍是零量: 拒单, 订单不会无限期挂着."""
    rows = list(_DRY_CLOSE)
    rows[3] = ("2026-01-06 09:31", 4.80, 0.0)
    result = _run({A: _minutes(rows)}, zero_volume_orders="keep_intraday")

    order = result.orders_df.iloc[0]
    assert order["status"] == "rejected"
    assert "zero volume" in order["reject_reason"]
    assert order["updated_at"].strftime("%m-%d %H:%M") == "01-06 09:31"


def test_keep_daily_suspension_still_rejects() -> None:
    """日线: 下单次日停牌(零量 bar)仍然拒单, 与缺省一致."""
    idx = pd.DatetimeIndex(
        pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"])
    ).tz_localize(TZ)
    daily = pd.DataFrame(
        {
            "open": [4.7, 4.7, 4.8],
            "high": [4.8, 4.7, 4.9],
            "low": [4.6, 4.7, 4.7],
            "close": [4.7, 4.7, 4.8],
            "volume": [1e6, 0.0, 1e6],
        },
        index=idx,
    )
    for mode in ("reject", "keep_intraday"):
        result = _run({A: daily}, freq="1d", zero_volume_orders=mode)
        order = result.orders_df.iloc[0]
        assert order["status"] == "rejected", mode
        assert "zero volume" in order["reject_reason"]


def test_keep_still_rejects_when_symbol_has_no_bar() -> None:
    """keep: 该标的在时间片里完全没有行情时仍然拒单."""
    other = _minutes(_GAP)
    target = _minutes([_GAP[0], _GAP[2], _GAP[3]])  # 13:11 没有 A 的 bar
    result = _run(
        {A: target, B: other}, symbols=[A, B], zero_volume_orders="keep_intraday"
    )

    order = result.orders_df.iloc[0]
    assert order["status"] == "rejected"
    assert "Missing market data" in order["reject_reason"]


class _SkipZeroVolume:
    """自定义撮合器: 零量 bar 返回 None, 有量时按开盘价成交."""

    def __init__(self) -> None:
        self.volumes: List[float] = []

    def match(
        self, order: Any, event: Any, _instrument: Any, bar_index: int
    ) -> Optional[Trade]:
        self.volumes.append(float(event.volume))
        if float(event.volume) == 0.0:
            return None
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


def test_keep_lets_custom_matcher_carry_order_over_zero_volume_bar() -> None:
    """Keep + 自定义撮合器: 零量 bar 返回 None 后, 下一根 bar 再次撮合并成交."""
    matcher = _SkipZeroVolume()
    result = _run(
        {A: _minutes(_GAP)},
        zero_volume_orders="keep_intraday",
        custom_matchers={AssetType.Stock: matcher},
    )

    assert matcher.volumes == [0.0, 83_200.0]
    assert _fills(result) == [("01-05 13:12", 4.72)]


def test_invalid_value_raises() -> None:
    """取值写错时报错."""
    with pytest.raises(ValueError, match="zero_volume_orders"):
        _run({A: _minutes(_GAP)}, zero_volume_orders="hold")


def _resumed(tmp_path: Path, first_kwargs: Dict[str, Any], **kwargs: Any) -> Any:
    head = [("2026-01-05 13:08", 4.70, 50_000.0), ("2026-01-05 13:09", 4.70, 50_000.0)]
    first: Any = _run({A: _minutes(head)}, strategy=_BuyFromThirdBar, **first_kwargs)
    path = tmp_path / "ckpt.pkl"
    save_checkpoint(first.engine, first.strategy, str(path), config=first)
    return aq.run_from_checkpoint(
        str(path), data={A: _minutes(_GAP)}, symbols=[A], show_progress=False, **kwargs
    )


def test_resume_keeps_setting_from_checkpoint(tmp_path: Path) -> None:
    """第一段传了 keep: 续跑不再传, 续跑段仍然不拒单."""
    result = _resumed(tmp_path, {"zero_volume_orders": "keep_intraday"})
    assert _fills(result) == [("01-05 13:12", 4.72)]


def test_resume_argument_overrides_checkpoint(tmp_path: Path) -> None:
    """续跑时显式传入的取值优先于存档."""
    result = _resumed(tmp_path, {}, zero_volume_orders="keep_intraday")
    assert _fills(result) == [("01-05 13:12", 4.72)]
    rejected = _resumed(
        tmp_path, {"zero_volume_orders": "keep_intraday"}, zero_volume_orders="reject"
    )
    assert _fills(rejected) == []
