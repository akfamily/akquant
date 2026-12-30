"""敏感字段脱敏与日志过滤器.

从 ``akquant/log.py`` 拆出：密钥/账号类字段的整值或尾号脱敏
（``mask_sensitive_value``）、渲染消息里 ``key=value`` 敏感对的就地脱敏
（``mask_sensitive_text``）以及挂在 handler 层统一生效的 ``SensitiveFilter``。
"""

from __future__ import annotations

import logging
import re
from typing import Any

# Sensitive field masking (G2): keys whose values must never appear verbatim.
# FULL_MASK keys (secrets/credentials) are replaced wholesale; TAIL_MASK keys
# (account identifiers) keep only their last 4 chars for reconciliation.
FULL_MASK_KEYS = frozenset(
    {
        "password",
        "passwd",
        "pwd",
        "secret",
        "token",
        "access_token",
        "refresh_token",
        "api_key",
        "apikey",
        "app_key",
        "appkey",
        "app_secret",
        "auth_code",
        "authcode",
        "private_key",
    }
)


TAIL_MASK_KEYS = frozenset(
    {
        "user_id",
        "userid",
        "account",
        "account_id",
        "investor_id",
        "broker_id",
        "brokerid",
    }
)


_FULL_MASK = "****"


_MASK_TAIL_KEEP = 4


# Match `key=value`, `key: value`, `key="value"` in rendered messages. Value runs
# until whitespace, comma, or a closing quote — enough for id/secret tokens.
_INLINE_SENSITIVE_RE = re.compile(
    r"(?P<key>[A-Za-z_][A-Za-z0-9_]*)"
    r"(?P<sep>\s*[=:]\s*)"
    r"(?P<quote>[\"']?)"
    r"(?P<value>[^\s,;\"']+)"
    r"(?P=quote)"
)


def _mask_tail(value: str) -> str:
    """Mask a value keeping only its last few characters."""
    if len(value) <= _MASK_TAIL_KEEP:
        return _FULL_MASK
    return f"{_FULL_MASK}{value[-_MASK_TAIL_KEEP:]}"


def mask_sensitive_value(key: str, value: Any) -> Any:
    """Mask a single value when its key is sensitive; else return unchanged."""
    lowered = key.strip().lower()
    if lowered in FULL_MASK_KEYS:
        return _FULL_MASK
    if lowered in TAIL_MASK_KEYS:
        text = str(value).strip()
        return _mask_tail(text) if text else value
    return value


def mask_sensitive_text(message: str) -> str:
    """Mask inline `key=value` sensitive pairs embedded in a rendered message."""
    if not message:
        return message

    def _replace(match: "re.Match[str]") -> str:
        key = match.group("key")
        masked = mask_sensitive_value(key, match.group("value"))
        if masked == match.group("value"):
            return match.group(0)
        quote = match.group("quote")
        return f"{key}{match.group('sep')}{quote}{masked}{quote}"

    return _INLINE_SENSITIVE_RE.sub(_replace, message)


class SensitiveFilter(logging.Filter):
    """Redact sensitive credentials/account ids from records before emission.

    Masking runs at the handler layer so every log statement is covered by
    default — callers cannot leak a secret by forgetting to mask it themselves.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Mask sensitive structured extras and inline message pairs in place."""
        for key, value in list(vars(record).items()):
            if value is None:
                continue
            masked = mask_sensitive_value(key, value)
            if masked is not value and masked != value:
                setattr(record, key, masked)
        message = record.getMessage()
        redacted = mask_sensitive_text(message)
        if redacted != message:
            record.msg = redacted
            record.args = ()
        return True
