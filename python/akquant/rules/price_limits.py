from __future__ import annotations

from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from .state import resolve_trade_state


def _to_decimal(value: Any) -> Optional[Decimal]:
    if value is None:
        return None
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return result if result.is_finite() else None


def _round_to_tick(value: Decimal, tick: Decimal) -> Decimal:
    return (value / tick).quantize(Decimal("1"), rounding=ROUND_HALF_UP) * tick


def _trading_date(ts: Any) -> Optional[date]:
    if isinstance(ts, datetime):
        return ts.date()
    if isinstance(ts, date):
        return ts
    if hasattr(ts, "date"):
        value = ts.date()
        if isinstance(value, date):
            return value
    if isinstance(ts, str):
        try:
            return date.fromisoformat(ts[:10])
        except ValueError:
            return None
    return None


def _previous_close_by_date(
    closes: Sequence[Optional[float]], timestamps: Sequence[Any]
) -> Dict[date, Optional[float]]:
    last_close: Dict[date, float] = {}
    for close, ts in zip(closes, timestamps):
        day = _trading_date(ts)
        if day is None or close is None:
            continue
        last_close[day] = float(close)
    result: Dict[date, Optional[float]] = {}
    previous: Optional[float] = None
    for day in sorted(last_close):
        result[day] = previous
        previous = last_close[day]
    return result


def derive_price_limits(
    closes: Sequence[Optional[float]],
    timestamps: Sequence[Any],
    resolver: Any,
    symbol: str,
    *,
    tick_size: float = 0.01,
    prev_closes: Optional[Sequence[Optional[float]]] = None,
    static_price_limit_pct: Optional[
        Union[float, Callable[[Any], Optional[float]]]
    ] = None,
) -> Tuple[List[Optional[float]], List[Optional[float]]]:
    """按交易日与前收盘价推导逐 bar 的涨停价与跌停价."""
    tick = _to_decimal(tick_size)
    if tick is None or tick <= 0:
        raise ValueError(f"tick_size must be > 0, got {tick_size}")
    count = len(closes)
    limit_up: List[Optional[float]] = [None] * count
    limit_down: List[Optional[float]] = [None] * count
    prev_by_date = _previous_close_by_date(closes, timestamps)
    for index in range(count):
        if prev_closes is not None:
            prev_raw = prev_closes[index]
        else:
            day = _trading_date(timestamps[index])
            prev_raw = prev_by_date.get(day) if day is not None else None
        prev_close = _to_decimal(prev_raw)
        if prev_close is None or prev_close <= 0:
            continue
        state = resolve_trade_state(resolver, symbol, timestamps[index])
        static_pct = (
            static_price_limit_pct(timestamps[index])
            if callable(static_price_limit_pct)
            else static_price_limit_pct
        )
        raw_pct = (
            state.price_limit_pct
            if state is not None and state.price_limit_pct is not None
            else static_pct
        )
        if raw_pct is None:
            continue
        pct = _to_decimal(raw_pct)
        if pct is None or pct < 0:
            continue
        if pct == 0:
            continue
        one = Decimal(1)
        limit_up[index] = float(_round_to_tick(prev_close * (one + pct), tick))
        limit_down[index] = float(_round_to_tick(prev_close * (one - pct), tick))
    return limit_up, limit_down
