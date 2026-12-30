"""AKQuant 日志格式化器（文本与 JSON）.

从 ``akquant/log.py`` 拆出：控制台/文件文本格式化器 ``AKQuantFormatter``（可选附加
结构化上下文后缀、按语言重渲染审计行）、JSON 行格式化器 ``AKQuantJsonFormatter``
及其上下文补全与 JSON 可序列化转换辅助。
"""

from __future__ import annotations

import json
import logging
from typing import Any

from ._log_audit import render_audit_message
from ._log_context import (
    AUDIT_NAME_PREFIX,
    CONTEXT_FIELDS,
    DATE_FORMAT,
    _extract_rust_context,
)


class AKQuantFormatter(logging.Formatter):
    """Formatter that can safely render AKQuant logging context."""

    def __init__(
        self,
        fmt: str,
        *,
        datefmt: str = DATE_FORMAT,
        include_context: bool = False,
        language: str = "en",
    ) -> None:
        """Initialize a formatter with optional AKQuant context rendering."""
        super().__init__(fmt, datefmt=datefmt)
        self.include_context = include_context
        self.language = language

    def format(self, record: logging.LogRecord) -> str:
        """Format a log record and optionally append structured context text."""
        for field_name in CONTEXT_FIELDS:
            if not hasattr(record, field_name):
                setattr(record, field_name, None)

        is_audit = str(record.name).startswith(AUDIT_NAME_PREFIX)
        # Localized console rendering (RFC G6): rebuild the audit line from the
        # structured fields in the target language, then RESTORE the canonical
        # english msg so other handlers (file/JSON) still emit english.
        event = getattr(record, "event", None)
        if is_audit and self.language != "en" and event:
            original_msg, original_args = record.msg, record.args
            record.msg = render_audit_message(event, record.__dict__, self.language)
            record.args = ()
            try:
                return super().format(record)
            finally:
                record.msg, record.args = original_msg, original_args

        rendered = super().format(record)
        if not self.include_context:
            return rendered
        # Audit records are self-contained (message already carries the key
        # fields), so skip the redundant structured suffix in the console text.
        if is_audit:
            return rendered

        context_parts: list[str] = []
        for field_name in (
            "phase",
            "strategy_id",
            "slot",
            "symbol",
            "order_id",
            "client_order_id",
            "trace_id",
            "event_time_iso",
        ):
            value = getattr(record, field_name, None)
            if value is None or value == "":
                continue
            context_parts.append(f"{field_name}={value}")
        if not context_parts:
            return rendered
        return f"{rendered} | {' '.join(context_parts)}"


def _ensure_context_fields(record: logging.LogRecord) -> None:
    """Populate missing AKQuant context fields on a log record."""
    _extract_rust_context(record)
    for field_name in CONTEXT_FIELDS:
        if not hasattr(record, field_name):
            setattr(record, field_name, None)


def _to_jsonable(value: Any) -> Any:
    """Convert log values into JSON-safe payloads."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(item) for item in value]
    isoformat = getattr(value, "isoformat", None)
    if callable(isoformat):
        try:
            return isoformat()
        except Exception:
            return str(value)
    return str(value)


class AKQuantJsonFormatter(logging.Formatter):
    """Formatter that renders AKQuant log records as JSON lines."""

    def __init__(self, *, datefmt: str = DATE_FORMAT) -> None:
        """Initialize a JSON formatter with the configured timestamp format."""
        super().__init__(datefmt=datefmt)

    def format(self, record: logging.LogRecord) -> str:
        """Format a log record as one JSON object per line."""
        _ensure_context_fields(record)
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "pid": record.process,
            "process_name": record.processName,
        }
        for field_name in CONTEXT_FIELDS:
            value = getattr(record, field_name, None)
            if value is None or value == "":
                continue
            payload[field_name] = _to_jsonable(value)
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)
