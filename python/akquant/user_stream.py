"""Helpers for bridging user-message events to frontend-friendly messages.

``Strategy.notify`` emits ``event_type="user_event"`` stream events from both
backtest and live runs (see ``python/akquant/strategy_notify.py``). This module
is the user-channel counterpart of :mod:`akquant.trade_stream`: it normalizes
those raw events into the same envelope the other bridges use, under the
``message`` key, so a single frontend consumer can render strategy-authored
notifications (and the notifications of third-party services relayed through
``akquant.strategy_notify``) alongside orders, trades and indicators.

Envelope keys (shared with the other bridges): ``channel``, ``type``,
``run_id``, ``seq``, ``ts``, ``symbol``, ``level``, ``schema_version``.
User-specific payload lives under ``message``: ``key``, ``text``, ``data``,
``owner_strategy_id`` and a millisecond ``timestamp_ms`` ready for display.
"""

import json
from typing import Any, Optional

from .backtest import BacktestStreamEvent
from .stream_schema import STREAM_SCHEMA_VERSION

_USER_EVENT_TYPE = "user_event"


def _to_int(value: Any, default: int = 0) -> int:
    """Convert values into integers with a safe fallback."""
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return default


def _normalize_symbol(value: Any) -> Optional[str]:
    """Normalize unknown or empty symbols into None."""
    if value in (None, "", "_unknown"):
        return None
    return str(value)


def _json_loads_or_text(value: Any) -> Any:
    """Decode a JSON payload string, keeping unparseable values as text."""
    if value in (None, ""):
        return None
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(str(value))
    except (TypeError, ValueError):
        return str(value)


def _timestamp_ms(payload: dict[str, Any], timestamp_ns: int) -> int:
    """Millisecond timestamp, falling back to the event ns ts.

    ``Strategy.notify`` always emits ``timestamp_ms``, but events captured from
    older code (or rebuilt by hand) may carry an empty string; in that case
    derive the value from the event's nanosecond ``ts`` instead of reporting 0.
    Same rule as :func:`akquant.indicator_stream._timestamp_ms`.
    """
    if payload.get("timestamp_ms") not in (None, ""):
        return _to_int(payload.get("timestamp_ms"), timestamp_ns // 1_000_000)
    return timestamp_ns // 1_000_000


def is_user_stream_event(event: BacktestStreamEvent) -> bool:
    """Return whether the event is a user-message stream event.

    非映射事件(第三方把哨兵对象当事件传进来)按"不是用户消息"处理, 而不是抛
    ``AttributeError``——这个判断在实盘 worker 的每条流事件上都会跑。
    """
    if not isinstance(event, dict):
        return False
    return str(event.get("event_type", "")) == _USER_EVENT_TYPE


def to_user_message(event: BacktestStreamEvent) -> Optional[dict[str, Any]]:
    """Convert one user-message event into a frontend-friendly message.

    :param event: A backtest stream event.
    :return: A normalized message dict, or ``None`` if the event is not a
        ``user_event``.
    """
    if not is_user_stream_event(event):
        return None
    # 加一道守卫并只在这里做: 真实事件由引擎组出, 但实盘/回放路径上的事件可能来自
    # 别处, ``payload`` 为 None 时让整个信封降级为空字段, 而不是抛 AttributeError。
    raw_payload = event.get("payload", {})
    payload: dict[str, Any] = raw_payload if isinstance(raw_payload, dict) else {}
    ts = _to_int(event.get("ts", 0))
    timestamp_ms = _timestamp_ms(payload, ts)
    return {
        "channel": "user",
        "type": "event",
        "run_id": str(event.get("run_id", "")),
        "seq": _to_int(event.get("seq", 0)),
        "ts": ts,
        "symbol": _normalize_symbol(event.get("symbol")),
        "level": str(event.get("level", "info")),
        "schema_version": STREAM_SCHEMA_VERSION,
        "message": {
            "key": str(payload.get("key", "")),
            "text": str(payload.get("text", "")),
            "data": _json_loads_or_text(payload.get("data")),
            "owner_strategy_id": str(payload.get("owner_strategy_id", "")),
            "timestamp_ms": timestamp_ms,
        },
    }
