from datetime import datetime
from typing import Optional

from akquant.rules.models import TradeState
from akquant.rules.price_limits import derive_price_limits


class _StateResolver:
    def __init__(self, states: dict) -> None:
        self.states = states

    def resolve_trade_state(
        self, symbol: str, timestamp: Optional[datetime] = None
    ) -> Optional[TradeState]:
        return self.states.get(timestamp)


def test_minute_bars_use_previous_trading_day_close() -> None:
    """分钟线按上一交易日最后一根收盘价推导涨跌停价."""
    day1 = [
        datetime(2025, 1, 2, 10, 0),
        datetime(2025, 1, 2, 14, 0),
    ]
    day2 = [
        datetime(2025, 1, 3, 10, 0),
        datetime(2025, 1, 3, 14, 0),
    ]
    timestamps = day1 + day2
    closes = [10.0, 11.0, 11.5, 12.0]
    resolver = _StateResolver(
        {ts: TradeState(price_limit_pct=0.10) for ts in timestamps}
    )
    up, down = derive_price_limits(
        closes, timestamps, resolver, "600000.SH", tick_size=0.01
    )
    assert up[0] is None and down[0] is None
    assert up[1] is None and down[1] is None
    assert up[2] == 12.10
    assert down[2] == 9.90


def test_prev_close_override_takes_priority() -> None:
    """显式传入的前收盘价优先于按 bar 推导."""
    timestamps = [datetime(2025, 1, 2, 10, 0), datetime(2025, 1, 3, 10, 0)]
    closes = [10.0, 10.5]
    resolver = _StateResolver(
        {ts: TradeState(price_limit_pct=0.10) for ts in timestamps}
    )
    up, down = derive_price_limits(
        closes,
        timestamps,
        resolver,
        "600000.SH",
        tick_size=0.01,
        prev_closes=[None, 20.0],
    )
    assert up[1] == 22.00
    assert down[1] == 18.00


def test_zero_pct_means_no_limit() -> None:
    """涨跌幅比例为 0 表示无涨跌停."""
    timestamps = [datetime(2025, 1, 2, 10, 0), datetime(2025, 1, 3, 10, 0)]
    resolver = _StateResolver({ts: TradeState(price_limit_pct=0) for ts in timestamps})
    up, down = derive_price_limits(
        [10.0, 10.0], timestamps, resolver, "688981.SH", tick_size=0.01
    )
    assert up == [None, None]
    assert down == [None, None]


def test_static_pct_fallback_when_state_missing() -> None:
    """解析器缺失时回退到静态涨跌幅比例."""
    timestamps = [datetime(2025, 1, 2, 10, 0), datetime(2025, 1, 3, 10, 0)]
    up, down = derive_price_limits(
        [10.0, 10.0],
        timestamps,
        None,
        "600000.SH",
        tick_size=0.01,
        static_price_limit_pct=0.10,
    )
    assert up[1] == 11.00
    assert down[1] == 9.00


def test_round_half_up_to_tick() -> None:
    """涨跌停价按最小价位四舍五入."""
    timestamps = [datetime(2025, 1, 2, 10, 0), datetime(2025, 1, 3, 10, 0)]
    resolver = _StateResolver(
        {ts: TradeState(price_limit_pct=0.10) for ts in timestamps}
    )
    up, down = derive_price_limits(
        [10.05, 10.05], timestamps, resolver, "600000.SH", tick_size=0.01
    )
    assert up[1] == 11.06
    assert down[1] == 9.05
