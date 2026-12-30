"""AKQuant 日志配置与格式化入口.

负责根 logger 单例与 handler 管理（``Logger`` / ``LogConfig``）、公开配置函数
（``get_logger`` / ``set_log_level`` / ``configure_logging`` / ``register_logger``）、
日志等级归一化、结构化 extra 构造与 ``has_configured_handler``。

实现按职责拆入四个私有模块：``_log_context``（上下文字段、Rust 上下文恢复与 record
工厂）、``_log_masking``（敏感字段脱敏与 ``SensitiveFilter``）、``_log_audit``
（订单审计 extra 与消息渲染）、``_log_formatters``（文本/JSON 格式化器）；本模块
再导出原有全部模块级名字，导入路径保持不变。
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from typing import Any, Optional, Union

from ._log_audit import (
    _AUDIT_MESSAGE_TEMPLATES,
    _MARKET_PRICE_TEXT,
    SUPPORTED_LANGUAGES,
    _coerce_number,
    _compact_number,
    build_order_audit_extra,
    render_audit_message,
)
from ._log_context import (
    AUDIT_NAME_PREFIX,
    CONTEXT_FIELDS,
    DATE_FORMAT,
    ROOT_LOGGER_NAME,
    RUST_CONTEXT_MARKER,
    _extract_rust_context,
    _install_log_record_factory,
    _normalize_context_value,
    _parse_rust_context_message,
)
from ._log_formatters import (
    AKQuantFormatter,
    AKQuantJsonFormatter,
    _ensure_context_fields,
    _to_jsonable,
)
from ._log_masking import (
    _FULL_MASK,
    _INLINE_SENSITIVE_RE,
    _MASK_TAIL_KEEP,
    FULL_MASK_KEYS,
    TAIL_MASK_KEYS,
    SensitiveFilter,
    _mask_tail,
    mask_sensitive_text,
    mask_sensitive_value,
)

# Default format: Time | Level | Logger | Message
DEFAULT_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


OPTIMIZE_FORMAT = (
    "%(asctime)s | %(levelname)s | %(processName)s | %(name)s | %(message)s"
)


# The dedicated order-audit logger namespace (child of the root logger).
ORDER_AUDIT_LOGGER_NAME = "audit.order"


PROFILE_DEFAULTS: dict[str, dict[str, Any]] = {
    "research": {
        "console_format": DEFAULT_FORMAT,
        "file_format": DEFAULT_FORMAT,
        "console_show_context": False,
        "file_show_context": True,
    },
    "optimize": {
        "console_format": OPTIMIZE_FORMAT,
        "file_format": OPTIMIZE_FORMAT,
        "console_show_context": False,
        "file_show_context": True,
    },
    "live": {
        "console_format": DEFAULT_FORMAT,
        "file_format": DEFAULT_FORMAT,
        "console_show_context": True,
        "file_show_context": True,
    },
}


def _normalize_level(level: Union[str, int]) -> int:
    """Normalize a logging level into its integer form."""
    if isinstance(level, int):
        return level
    normalized_name = level.strip().upper()
    if normalized_name == "WARN":
        normalized_name = "WARNING"
    normalized = getattr(logging, normalized_name, None)
    if isinstance(normalized, int):
        return normalized
    raise ValueError(f"Unknown log level: {level}")


def build_log_extra(
    *,
    phase: Optional[str] = None,
    event_time: Any = None,
    event_time_iso: Optional[str] = None,
    strategy_id: Optional[str] = None,
    slot: Optional[str] = None,
    symbol: Optional[str] = None,
    order_id: Optional[str] = None,
    client_order_id: Optional[str] = None,
    trace_id: Optional[str] = None,
) -> dict[str, Any]:
    """Build a normalized AKQuant structured logging payload."""
    return {
        "phase": _normalize_context_value(phase),
        "event_time": event_time,
        "event_time_iso": _normalize_context_value(event_time_iso),
        "strategy_id": _normalize_context_value(strategy_id),
        "slot": _normalize_context_value(slot),
        "symbol": _normalize_context_value(symbol),
        "order_id": _normalize_context_value(order_id),
        "client_order_id": _normalize_context_value(client_order_id),
        "trace_id": _normalize_context_value(trace_id),
    }


_install_log_record_factory()


def has_configured_handler(
    name: Optional[str] = None, *, namespace_only: bool = False
) -> bool:
    """Return True when the logger hierarchy has a visible handler configured."""
    current: Optional[logging.Logger] = logging.getLogger(
        ROOT_LOGGER_NAME if name is None else name
    )
    while current is not None:
        if any(
            not isinstance(handler, logging.NullHandler) for handler in current.handlers
        ):
            return True
        if namespace_only and current.name == ROOT_LOGGER_NAME:
            return False
        if not current.propagate:
            return False
        parent = current.parent
        current = parent if isinstance(parent, logging.Logger) else None
    return False


@dataclass
class LogConfig:
    """Advanced logging configuration for AKQuant."""

    level: Union[str, int] = "INFO"
    console: bool = True
    console_level: Optional[Union[str, int]] = None
    console_format: Optional[str] = None
    console_show_context: Optional[bool] = None
    console_json: Optional[bool] = None
    filename: Optional[str] = None
    file_level: Optional[Union[str, int]] = None
    file_format: Optional[str] = None
    file_show_context: Optional[bool] = None
    file_json: Optional[bool] = None
    file_mode: str = "a"
    file_max_bytes: Optional[int] = None
    file_backup_count: int = 3
    profile: Optional[str] = None
    reset_handlers: bool = True
    propagate: bool = True
    mask_sensitive: bool = True
    # Console message language (RFC G6). English is always the canonical stored
    # message (files/JSON); this only re-renders the *console* audit line. Files
    # and JSON stay english regardless, so grep/alerting never fork by language.
    language: str = "en"
    # Dedicated order-lifecycle audit stream (RFC G1). When set, order audit
    # records are additionally written as JSON lines to this rotating file.
    order_audit_file: Optional[str] = None
    order_audit_level: Union[str, int] = "INFO"
    order_audit_max_bytes: Optional[int] = None
    order_audit_backup_count: int = 5


class Logger:
    r"""
    akquant 日志封装.

    :description: 提供控制台与文件日志的快捷配置
    """

    _instance = None

    def __init__(self) -> None:
        """Initialize the Logger."""
        self._logger = logging.getLogger(ROOT_LOGGER_NAME)
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = True
        self._handlers: dict[str, logging.Handler] = {}  # key -> handler
        self._sensitive_filter = SensitiveFilter()
        self._order_audit_handler: Optional[logging.Handler] = None

        self._sync_handlers()
        if not self._logger.handlers:
            self._ensure_null_handler()

    @classmethod
    def get_logger(cls) -> logging.Logger:
        """Get the singleton logger instance."""
        if cls._instance is None:
            cls._instance = Logger()
        return cls._instance._logger

    def set_level(self, level: Union[str, int]) -> None:
        r"""
        设置日志等级.

        :param level: 日志等级字符串或整数 (DEBUG/INFO/WARNING/ERROR/CRITICAL)
        :type level: str | int
        """
        self._logger.setLevel(level)

    def _sync_handlers(self) -> None:
        """同步内部 handler 索引，移除已脱离 logger 的引用."""
        active_handlers = set(self._logger.handlers)
        stale_keys = [
            key
            for key, handler in self._handlers.items()
            if handler not in active_handlers
        ]
        for key in stale_keys:
            del self._handlers[key]

    def _ensure_null_handler(self) -> None:
        """Attach a NullHandler when no other handler is configured."""
        self._sync_handlers()
        if self._logger.handlers:
            return
        handler = logging.NullHandler()
        self._logger.addHandler(handler)
        self._handlers["null"] = handler

    def _remove_handler(self, key: str) -> None:
        """Remove a managed handler by key if present."""
        self._sync_handlers()
        handler = self._handlers.pop(key, None)
        if handler is None:
            return
        self._logger.removeHandler(handler)
        handler.close()

    def _apply_sensitive_filter(self, handler: logging.Handler, enabled: bool) -> None:
        """Attach or detach the shared sensitive-data filter on a handler."""
        if enabled:
            if self._sensitive_filter not in handler.filters:
                handler.addFilter(self._sensitive_filter)
        elif self._sensitive_filter in handler.filters:
            handler.removeFilter(self._sensitive_filter)

    def _remove_null_handler(self) -> None:
        """Remove the fallback NullHandler before enabling visible handlers."""
        self._remove_handler("null")

    def reset_managed_handlers(self) -> None:
        """Remove all AKQuant-managed handlers while preserving external ones."""
        self._sync_handlers()
        for key in list(self._handlers):
            self._remove_handler(key)
        self.disable_order_audit_file()

    def _order_audit_logger(self) -> logging.Logger:
        """Return the dedicated order-audit child logger."""
        return logging.getLogger(f"{ROOT_LOGGER_NAME}.{ORDER_AUDIT_LOGGER_NAME}")

    def enable_order_audit_file(
        self,
        filename: str,
        *,
        level: Union[str, int] = "INFO",
        max_bytes: Optional[int] = None,
        backup_count: int = 5,
        mask_sensitive: bool = True,
    ) -> None:
        """Attach a dedicated JSON audit file to the order-audit logger (RFC G1)."""
        self.disable_order_audit_file()
        max_bytes_value = int(max_bytes) if max_bytes is not None else 0
        if max_bytes_value > 0:
            handler: logging.Handler = RotatingFileHandler(
                filename=filename,
                mode="a",
                maxBytes=max_bytes_value,
                backupCount=max(int(backup_count), 1),
                encoding="utf-8",
            )
        else:
            handler = logging.FileHandler(filename, mode="a", encoding="utf-8")
        handler.setFormatter(AKQuantJsonFormatter(datefmt=DATE_FORMAT))
        handler.setLevel(_normalize_level(level))
        if mask_sensitive:
            handler.addFilter(self._sensitive_filter)
        audit_logger = self._order_audit_logger()
        audit_logger.addHandler(handler)
        audit_logger.setLevel(_normalize_level(level))
        self._order_audit_handler = handler

    def disable_order_audit_file(self) -> None:
        """Detach and close the dedicated order-audit file handler if present."""
        if self._order_audit_handler is None:
            return
        self._order_audit_logger().removeHandler(self._order_audit_handler)
        self._order_audit_handler.close()
        self._order_audit_handler = None

    def enable_console(
        self,
        format_str: str = DEFAULT_FORMAT,
        level: Optional[Union[str, int]] = None,
        show_context: bool = False,
        json_output: bool = False,
        mask_sensitive: bool = True,
        language: str = "en",
    ) -> None:
        r"""
        启用控制台日志.

        :param format_str: 日志格式字符串
        :type format_str: str
        :param level: 控制台日志等级，为 None 时不修改
        :type level: str | int, optional
        :param language: 控制台审计消息语言（"en"/"zh"）；文件/JSON 恒英文
        :type language: str
        """
        self._sync_handlers()
        self._remove_null_handler()
        handler = self._handlers.get("console")
        if handler is None:
            handler = logging.StreamHandler(sys.stdout)
            self._logger.addHandler(handler)
            self._handlers["console"] = handler
        self._apply_sensitive_filter(handler, mask_sensitive)
        handler.setFormatter(
            AKQuantJsonFormatter(datefmt=DATE_FORMAT)
            if json_output
            else AKQuantFormatter(
                format_str,
                datefmt=DATE_FORMAT,
                include_context=show_context,
                language=language,
            )
        )
        if level is not None:
            handler.setLevel(_normalize_level(level))

    def disable_console(self) -> None:
        r"""禁用控制台日志."""
        self._remove_handler("console")
        self._ensure_null_handler()

    def enable_file(
        self,
        filename: str,
        format_str: str = DEFAULT_FORMAT,
        mode: str = "a",
        level: Optional[Union[str, int]] = None,
        show_context: bool = False,
        max_bytes: Optional[int] = None,
        backup_count: int = 3,
        json_output: bool = False,
        mask_sensitive: bool = True,
    ) -> None:
        r"""
        启用文件日志.

        :param filename: 日志文件路径
        :type filename: str
        :param format_str: 日志格式字符串
        :type format_str: str
        :param mode: 文件打开模式 ('a' 追加 或 'w' 覆写)
        :type mode: str
        :param level: 文件日志等级，为 None 时不修改
        :type level: str | int, optional
        """
        self._sync_handlers()
        self._remove_null_handler()
        key = f"file_{filename}"
        handler = self._handlers.get(key)
        max_bytes_value = int(max_bytes) if max_bytes is not None else 0
        rotation_enabled = max_bytes_value > 0
        needs_rotating_handler = rotation_enabled
        if handler is not None and needs_rotating_handler != isinstance(
            handler, RotatingFileHandler
        ):
            self._remove_handler(key)
            handler = None
        if handler is None:
            if rotation_enabled:
                handler = RotatingFileHandler(
                    filename=filename,
                    mode=mode,
                    maxBytes=max_bytes_value,
                    backupCount=max(int(backup_count), 1),
                    encoding="utf-8",
                )
            else:
                handler = logging.FileHandler(filename, mode=mode, encoding="utf-8")
            self._logger.addHandler(handler)
            self._handlers[key] = handler
        self._apply_sensitive_filter(handler, mask_sensitive)
        handler.setFormatter(
            AKQuantJsonFormatter(datefmt=DATE_FORMAT)
            if json_output
            else AKQuantFormatter(
                format_str,
                datefmt=DATE_FORMAT,
                include_context=show_context,
            )
        )
        if level is not None:
            handler.setLevel(_normalize_level(level))

    def disable_file(self, filename: Optional[str] = None) -> None:
        """禁用一个或全部文件日志."""
        self._sync_handlers()
        file_keys = [
            key
            for key in self._handlers
            if key.startswith("file_")
            and (filename is None or key == f"file_{filename}")
        ]
        for key in file_keys:
            self._remove_handler(key)
        self._ensure_null_handler()

    def apply_config(self, config: LogConfig) -> logging.Logger:
        """Apply a structured logging configuration to the root logger."""
        if config.reset_handlers:
            self.reset_managed_handlers()

        self._logger.propagate = bool(config.propagate)
        profile_defaults = PROFILE_DEFAULTS.get(str(config.profile or "").strip())
        console_format = (
            config.console_format
            if config.console_format is not None
            else profile_defaults.get("console_format", DEFAULT_FORMAT)
            if profile_defaults
            else DEFAULT_FORMAT
        )
        file_format = (
            config.file_format
            if config.file_format is not None
            else profile_defaults.get("file_format", DEFAULT_FORMAT)
            if profile_defaults
            else DEFAULT_FORMAT
        )
        console_show_context = (
            config.console_show_context
            if config.console_show_context is not None
            else profile_defaults.get("console_show_context", False)
            if profile_defaults
            else False
        )
        file_show_context = (
            config.file_show_context
            if config.file_show_context is not None
            else profile_defaults.get("file_show_context", True)
            if profile_defaults
            else True
        )
        console_json = (
            bool(config.console_json) if config.console_json is not None else False
        )
        file_json = bool(config.file_json) if config.file_json is not None else False

        effective_levels: list[int] = []
        if config.console:
            console_level = config.console_level or config.level
            self.enable_console(
                format_str=console_format,
                level=console_level,
                show_context=console_show_context,
                json_output=console_json,
                mask_sensitive=config.mask_sensitive,
                language=config.language,
            )
            effective_levels.append(_normalize_level(console_level))
        else:
            self.disable_console()

        if config.filename:
            file_level = config.file_level or config.level
            self.disable_file()
            self.enable_file(
                filename=config.filename,
                format_str=file_format,
                mode=config.file_mode,
                level=file_level,
                show_context=file_show_context,
                max_bytes=config.file_max_bytes,
                backup_count=config.file_backup_count,
                json_output=file_json,
                mask_sensitive=config.mask_sensitive,
            )
            effective_levels.append(_normalize_level(file_level))
        else:
            self.disable_file()

        if config.order_audit_file:
            self.enable_order_audit_file(
                filename=config.order_audit_file,
                level=config.order_audit_level,
                max_bytes=config.order_audit_max_bytes,
                backup_count=config.order_audit_backup_count,
                mask_sensitive=config.mask_sensitive,
            )
        else:
            self.disable_order_audit_file()

        if effective_levels:
            self._logger.setLevel(min(effective_levels))
            self._remove_null_handler()
        else:
            self._logger.setLevel(_normalize_level(config.level))
            self._ensure_null_handler()

        return self._logger


def get_logger(name: Optional[str] = None) -> logging.Logger:
    r"""
    获取 AKQuant logger 实例.

    :param name: 子 logger 名称；不传时返回根 logger
    :type name: str, optional
    :return: 已初始化的 logger
    :rtype: logging.Logger
    """
    logger = Logger.get_logger()
    if not name or name == ROOT_LOGGER_NAME:
        return logger
    full_name = (
        name
        if name.startswith(f"{ROOT_LOGGER_NAME}.")
        else f"{ROOT_LOGGER_NAME}.{name}"
    )
    return logging.getLogger(full_name)


def set_log_level(level: Union[str, int]) -> None:
    r"""
    设置全局日志等级.

    :param level: 日志等级字符串或整数
    :type level: str | int
    """
    Logger.get_logger().setLevel(level)


def configure_logging(config: LogConfig) -> logging.Logger:
    """Configure the AKQuant root logger via a structured config."""
    logger_manager = Logger._instance or Logger()
    Logger._instance = logger_manager
    return logger_manager.apply_config(config)


def register_logger(
    filename: Optional[str] = None, console: bool = True, level: str = "INFO"
) -> None:
    r"""
    日志一体化配置.

    :param filename: 日志文件路径，提供则写入文件
    :type filename: str, optional
    :param console: 是否输出到控制台
    :type console: bool
    :param level: 日志等级 ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
    :type level: str
    """
    configure_logging(
        LogConfig(
            level=level.upper(),
            console=console,
            filename=filename,
            file_max_bytes=None,
            reset_handlers=True,
        )
    )


__all__ = [
    "AKQuantFormatter",
    "AKQuantJsonFormatter",
    "AUDIT_NAME_PREFIX",
    "CONTEXT_FIELDS",
    "DATE_FORMAT",
    "DEFAULT_FORMAT",
    "FULL_MASK_KEYS",
    "LogConfig",
    "Logger",
    "OPTIMIZE_FORMAT",
    "ORDER_AUDIT_LOGGER_NAME",
    "PROFILE_DEFAULTS",
    "ROOT_LOGGER_NAME",
    "RUST_CONTEXT_MARKER",
    "SUPPORTED_LANGUAGES",
    "SensitiveFilter",
    "TAIL_MASK_KEYS",
    "_AUDIT_MESSAGE_TEMPLATES",
    "_FULL_MASK",
    "_INLINE_SENSITIVE_RE",
    "_MARKET_PRICE_TEXT",
    "_MASK_TAIL_KEEP",
    "_coerce_number",
    "_compact_number",
    "_ensure_context_fields",
    "_extract_rust_context",
    "_install_log_record_factory",
    "_mask_tail",
    "_normalize_context_value",
    "_normalize_level",
    "_parse_rust_context_message",
    "_to_jsonable",
    "build_log_extra",
    "build_order_audit_extra",
    "configure_logging",
    "get_logger",
    "has_configured_handler",
    "mask_sensitive_text",
    "mask_sensitive_value",
    "register_logger",
    "render_audit_message",
    "set_log_level",
]
