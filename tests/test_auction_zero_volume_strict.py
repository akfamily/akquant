"""集合竞价零量严格模式(issue #559)的契约测试."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
from akquant import Bar, MarketRulesConfig, Strategy, run_backtest

TZ = "Asia/Shanghai"


class _Once(Strategy):
    """第一根 bar 上下一笔买单, 之后不再下单."""

    def __init__(self) -> None:
        super().__init__()
        self.sent = False

    def on_bar(self, bar: Bar) -> None:
        if not self.sent:
            self.sent = True
            self.buy(bar.symbol, 300)


def _frame(start: str, periods: int, volumes: list[float]) -> pd.DataFrame:
    idx = pd.date_range(f"2025-01-02 {start}", periods=periods, freq="min", tz=TZ)
    df = pd.DataFrame(
        {
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": volumes,
        },
        index=idx,
    )
    df["amount"] = df["volume"] * 10.0
    return df


def _run(volumes: list[float], start: str = "14:56", **rules: Any) -> Any:
    df = _frame(start, len(volumes), volumes)
    return run_backtest(
        data={"000001.SZ": df},
        symbols=["000001.SZ"],
        strategy=_Once(),
        freq="1min",
        timezone=TZ,
        trading_calendar=["2025-01-02"],
        initial_cash=100000.0,
        fill_policy=_next_open(),
        zero_volume_orders="keep_intraday",
        market_rules=MarketRulesConfig(
            enforce_price_limit=True, price_limit_mode="strict", **rules
        ),
        volume_limit_pct=0.25,
        show_progress=False,
    )


def _next_open() -> Any:
    import akquant as aq

    return aq.NextOpen()


def test_default_zero_volume_closing_auction_still_fills() -> None:
    """默认 ignore_volume: 收盘竞价全零量时照常按竞价价成交(兼容行为不变)."""
    r = _run([10000.0, 0.0, 0.0, 0.0, 0.0])
    assert list(r.orders_df["filled_quantity"]) == [300]


def test_strict_zero_volume_closing_auction_does_not_fill() -> None:
    """no_fill: 收盘竞价 14:57~15:00 全零量时不成交, 余单按原 TIF 处理."""
    r = _run([10000.0, 0.0, 0.0, 0.0, 0.0], auction_zero_volume="no_fill")
    assert list(r.orders_df["filled_quantity"]) == [0]
    assert list(r.orders_df["status"].astype(str).str.lower()) != ["filled"]


def test_strict_zero_volume_auction_with_real_volume_still_limits() -> None:
    """no_fill: 竞价末分钟有真实成交量时照常按参与率上限成交."""
    r = _run([10000.0, 0.0, 0.0, 0.0, 400.0], auction_zero_volume="no_fill")
    assert list(r.orders_df["filled_quantity"]) == [100]


def test_strict_zero_volume_opening_auction_waits_for_continuous() -> None:
    """no_fill: 开盘竞价全零量不统一撮合, 订单保留到连续竞价时段成交."""
    idx = pd.to_datetime(
        [
            "2025-01-02 09:20",
            "2025-01-02 09:25",
            "2025-01-02 09:30",
            "2025-01-02 09:31",
        ]
    ).tz_localize(TZ)
    df = pd.DataFrame(
        {
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": [0.0, 0.0, 0.0, 1e6],
        },
        index=idx,
    )
    df["amount"] = df["volume"] * 10.0
    r = run_backtest(
        data={"000001.SZ": df},
        symbols=["000001.SZ"],
        strategy=_Once(),
        freq="1min",
        timezone=TZ,
        trading_calendar=["2025-01-02"],
        initial_cash=100000.0,
        fill_policy=_next_open(),
        zero_volume_orders="keep_intraday",
        market_rules=MarketRulesConfig(
            enforce_price_limit=True,
            price_limit_mode="strict",
            auction_zero_volume="no_fill",
        ),
        volume_limit_pct=0.25,
        show_progress=False,
    )
    # 09:20 下单 → 09:25 开盘竞价零量跳过 → 09:31 连续竞价按量限成交
    orders = r.orders_df
    assert list(orders["filled_quantity"]) == [300]
    filled_at = pd.Timestamp(orders["updated_at"].iloc[0]).tz_convert(TZ)
    assert filled_at.strftime("%H:%M") == "09:31"


def test_auction_zero_volume_rejects_unknown_value() -> None:
    """auction_zero_volume 只接受 ignore_volume / no_fill."""
    with pytest.raises(ValueError, match="auction_zero_volume"):
        MarketRulesConfig(auction_zero_volume="bogus")


def test_auction_zero_volume_policy_roundtrip() -> None:
    """policy_dict / from_policy_dict 保留 auction_zero_volume."""
    cfg = MarketRulesConfig(auction_zero_volume="no_fill")
    payload = cfg.policy_dict()
    assert payload["auction_zero_volume"] == "no_fill"
    rebuilt = MarketRulesConfig.from_policy_dict(payload)
    assert rebuilt.auction_zero_volume == "no_fill"
