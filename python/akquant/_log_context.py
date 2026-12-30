"""日志结构化上下文：字段表、Rust 上下文恢复与 record 工厂.

从 ``akquant/log.py`` 拆出：根 logger 名、上下文字段表与审计命名空间前缀等常量，
上下文值归一化，Rust 侧追加的 `` [akq_ctx=...]`` 载荷解析与字段恢复，以及把恢复逻辑
装进 ``logging.setLogRecordFactory`` 的记录工厂。
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


ROOT_LOGGER_NAME = "akquant"


RUST_CONTEXT_MARKER = " [akq_ctx="


CONTEXT_FIELDS = (
    "phase",
    "event_time",
    "event_time_iso",
    "strategy_id",
    "slot",
    "symbol",
    "order_id",
    "client_order_id",
    # Correlation id spanning signal→submit→update→fill for one logical order
    # (RFC G5). In broker_live this is the group/root client_order_id.
    "trace_id",
    # Order-lifecycle audit dimensions (RFC G1). Present on every record but
    # only populated by build_order_audit_extra; None elsewhere (JSON skips it).
    "event",
    "side",
    "price",
    "quantity",
    "order_status",
    "order_type",
    "trade_id",
    "reason",
    # 拒单来源(RFC G1): "local"=本地校验/风控拒的, "broker"=柜台回绝的。
    # 两者的处置完全不同(本地拒单意味着单没发出去, 柜台拒单意味着发出去被回绝),
    # 对账时必须能分开筛。
    "origin",
)


# Records under this namespace carry self-contained human-readable messages, so
# the text console formatter omits the (redundant) structured context suffix.
AUDIT_NAME_PREFIX = f"{ROOT_LOGGER_NAME}.audit."


def _normalize_context_value(value: Any) -> Optional[str]:
    """Normalize structured logging context values to trimmed strings."""
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _parse_rust_context_message(message: str) -> tuple[str, dict[str, Any] | None]:
    """Parse an AKQuant Rust log payload appended to the rendered message."""
    marker_index = message.rfind(RUST_CONTEXT_MARKER)
    if marker_index < 0 or not message.endswith("]"):
        return message, None
    payload_text = message[marker_index + len(RUST_CONTEXT_MARKER) : -1]
    try:
        payload = json.loads(payload_text)
    except json.JSONDecodeError:
        return message, None
    if not isinstance(payload, dict):
        return message, None
    return message[:marker_index], payload


def _extract_rust_context(record: logging.LogRecord) -> None:
    """Lift AKQuant Rust log context payloads into structured LogRecord fields."""
    if getattr(record, "_akquant_rust_context_parsed", False):
        return
    record._akquant_rust_context_parsed = True
    if not str(getattr(record, "name", "") or "").startswith(ROOT_LOGGER_NAME):
        return
    rendered_message = record.getMessage()
    stripped_message, payload = _parse_rust_context_message(rendered_message)
    if payload is None:
        return
    record.msg = stripped_message
    record.args = ()
    for field_name in CONTEXT_FIELDS:
        if field_name in payload:
            value = payload[field_name]
            if field_name == "event_time":
                setattr(record, field_name, value)
            else:
                setattr(record, field_name, _normalize_context_value(value))
        elif not hasattr(record, field_name):
            setattr(record, field_name, None)


def _install_log_record_factory() -> None:
    """Install a LogRecord factory that restores Rust logging context early."""
    current_factory = logging.getLogRecordFactory()
    if getattr(current_factory, "_akquant_rust_context_factory", False):
        return

    def akquant_record_factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
        record = current_factory(*args, **kwargs)
        _extract_rust_context(record)
        return record

    akquant_record_factory._akquant_rust_context_factory = True  # type: ignore[attr-defined]
    logging.setLogRecordFactory(akquant_record_factory)
