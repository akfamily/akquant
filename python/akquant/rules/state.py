from __future__ import annotations

from typing import Any, Optional, cast

from .models import TradeState


def resolve_trade_state(
    resolver: Any, symbol: str, timestamp: Any = None
) -> Optional[TradeState]:
    """从解析器取得某标的当日交易状态."""
    if resolver is None:
        return None
    state_fn = getattr(resolver, "resolve_trade_state", None)
    if callable(state_fn):
        return cast(Optional[TradeState], state_fn(symbol, timestamp))
    rule = resolver.resolve_rule(symbol, timestamp)
    return cast(Optional[TradeState], getattr(rule, "trade_state", None))


def trade_state_reject_reason(state: Optional[TradeState]) -> Optional[str]:
    """返回不可交易状态对应的拒单原因; 可交易或未知状态返回 ``None``."""
    if state is None or state.tradeable:
        return None
    detail = f": {state.reason}" if state.reason else ""
    return f"Order rejected by trade state: trading halted{detail}"
