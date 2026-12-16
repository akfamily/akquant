"""用户自定义消息（``Strategy.notify``）的实现."""

from __future__ import annotations

import json
import time
from typing import Any, Optional

from .strategy_time import current_timestamp as _current_timestamp

_MAX_KEY_CHARS = 64
_MAX_TEXT_CHARS = 4000
_MAX_DATA_BYTES = 8192
_LEVEL_ALIASES = {
    "info": "info",
    "warn": "warn",
    "warning": "warn",
    "error": "error",
}


def _current_symbol(strategy: Any) -> Optional[str]:
    """先取当前 bar 的标的；bar 没有可用标的时回落 current_tick，都没有返回 None."""
    for attr in ("current_bar", "current_tick"):
        payload = getattr(strategy, attr, None)
        if payload is None:
            continue
        symbol = str(getattr(payload, "symbol", "") or "").strip()
        if symbol:
            return symbol
    return None


def notify(
    strategy: Any,
    key: str,
    text: str,
    *,
    level: str = "info",
    symbol: Optional[str] = None,
    data: Optional[dict[str, Any]] = None,
) -> None:
    """发一条用户自定义消息；没有 emitter 时静默 no-op."""
    key_text = str(key or "").strip()
    if not key_text:
        raise ValueError("notify key 不能为空")
    if len(key_text) > _MAX_KEY_CHARS:
        raise ValueError(
            f"notify key 最长 {_MAX_KEY_CHARS} 个字符，实际 {len(key_text)}"
        )
    body = str(text or "")
    if not body.strip():
        raise ValueError("notify text 不能为空")
    if len(body) > _MAX_TEXT_CHARS:
        raise ValueError(f"notify text 最长 {_MAX_TEXT_CHARS} 个字符，实际 {len(body)}")
    normalized_level = _LEVEL_ALIASES.get(str(level or "").strip().lower())
    if normalized_level is None:
        raise ValueError("notify level 只支持 info / warn（warning 同义）/ error")

    data_json = ""
    if data is not None:
        if not isinstance(data, dict):
            raise TypeError("notify data 必须是 dict 或 None")
        try:
            # allow_nan=False: NaN/Infinity 不是合法 JSON, 严格客户端(JSON.parse)
            # 会整条拒收, 与"发不出去就别发"的契约相比宁可当场报错。
            data_json = json.dumps(data, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"notify data 无法 JSON 序列化: {exc}") from exc
        if len(data_json.encode("utf-8")) > _MAX_DATA_BYTES:
            raise ValueError(f"notify data 序列化后最长 {_MAX_DATA_BYTES} 字节")

    timestamp = _current_timestamp(strategy)
    if timestamp is None:
        timestamp = time.time_ns()
    owner = (
        str(getattr(strategy, "_owner_strategy_id", "_default") or "_default").strip()
        or "_default"
    )
    target_symbol: Optional[str] = str(symbol).strip() if symbol is not None else ""
    if not target_symbol:
        target_symbol = _current_symbol(strategy)

    payload = {
        "key": key_text,
        "text": body,
        "level": normalized_level,
        "owner_strategy_id": owner,
        "timestamp": str(int(timestamp)),
        "timestamp_ms": str(int(timestamp) // 1_000_000),
        "data": data_json,
    }
    emitter = getattr(strategy, "_notify_emitter", None)
    if emitter is None:
        return
    emitter(target_symbol, normalized_level, payload)
