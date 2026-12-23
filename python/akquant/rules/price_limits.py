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


def _is_missing_timestamp(ts: Any) -> bool:
    """判断时间戳是否为空值（``None`` / ``NaN`` / ``pd.NaT``），不依赖 pandas."""
    if ts is None:
        return True
    try:
        return bool(ts != ts)
    except Exception:
        return False


def _trading_date(ts: Any) -> Optional[date]:
    if _is_missing_timestamp(ts):
        return None
    if isinstance(ts, datetime):
        return ts.date()
    if isinstance(ts, date):
        return ts
    if hasattr(ts, "date"):
        try:
            value = ts.date()
        except (ValueError, TypeError):
            return None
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
        close_dec = _to_decimal(close)
        if day is None or close_dec is None:
            continue
        last_close[day] = float(close_dec)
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
    explicit_price_limit_pct: Optional[
        Union[float, Callable[[Any], Optional[float]]]
    ] = None,
    static_price_limit_pct: Optional[
        Union[float, Callable[[Any], Optional[float]]]
    ] = None,
) -> Tuple[List[Optional[float]], List[Optional[float]]]:
    """按交易日与前收盘价推导逐 bar 的涨停价与跌停价.

    比例优先级：``explicit_price_limit_pct``（含 ``0``，显式关闭）>
    当日 ``TradeState.price_limit_pct`` > ``static_price_limit_pct``（规则表/默认）。
    前收盘价按行优先取 ``prev_closes``，该行缺失时回落到上一交易日最后一根收盘价。
    """
    tick = _to_decimal(tick_size)
    if tick is None or tick <= 0:
        raise ValueError(f"tick_size must be > 0, got {tick_size}")
    count = len(closes)
    limit_up: List[Optional[float]] = [None] * count
    limit_down: List[Optional[float]] = [None] * count
    prev_by_date = _previous_close_by_date(closes, timestamps)
    for index in range(count):
        prev_close: Optional[Decimal] = None
        if prev_closes is not None:
            prev_close = _to_decimal(prev_closes[index])
        if prev_close is None:
            day = _trading_date(timestamps[index])
            if day is not None:
                prev_close = _to_decimal(prev_by_date.get(day))
        if prev_close is None or prev_close <= 0:
            continue
        explicit_pct = (
            explicit_price_limit_pct(timestamps[index])
            if callable(explicit_price_limit_pct)
            else explicit_price_limit_pct
        )
        if explicit_pct is not None:
            raw_pct: Any = explicit_pct
        else:
            state = resolve_trade_state(resolver, symbol, timestamps[index])
            if state is not None and state.price_limit_pct is not None:
                raw_pct = state.price_limit_pct
            else:
                raw_pct = (
                    static_price_limit_pct(timestamps[index])
                    if callable(static_price_limit_pct)
                    else static_price_limit_pct
                )
        if raw_pct is None:
            continue
        pct = _to_decimal(raw_pct)
        if pct is None or pct <= 0:
            continue
        one = Decimal(1)
        limit_up[index] = float(_round_to_tick(prev_close * (one + pct), tick))
        limit_down[index] = float(_round_to_tick(prev_close * (one - pct), tick))
    return limit_up, limit_down
