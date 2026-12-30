"""订单生命周期审计的扩展字段构造与消息渲染.

从 ``akquant/log.py`` 拆出：``build_order_audit_extra`` 构造结构化审计载荷，
``render_audit_message`` 按语言模板把同一组字段渲染成可读消息（英文为规范、
中文仅作控制台呈现），以及中英文模板表与数值紧凑格式化。
"""

from __future__ import annotations

from typing import Any, Optional

from ._log_context import _normalize_context_value

# --- Order-audit message rendering (RFC G6) -------------------------------
# The audit *record* is language-neutral (english `event` code + structured
# fields). The human-readable message is a *rendering* concern: english is the
# canonical (files/JSON/grep), and a localized console renderer can rebuild the
# line from the same structured fields. This mirrors structlog's "swap the
# final renderer" and nautilus_trader's english-only structured logs — we never
# fork message prose across the business code.
SUPPORTED_LANGUAGES = ("en", "zh")


_AUDIT_MESSAGE_TEMPLATES: dict[str, dict[str, str]] = {
    "en": {
        "order_submit": "submit {side} {quantity} {symbol} {price} "
        "[{client_order_id}->{order_id}]",
        "order_fill": "fill {side} {quantity} {symbol} {price} "
        "[{client_order_id}->{order_id} {trade_id}]",
        "order_reject": "reject {symbol} [{client_order_id}] reason: {reason}",
        "order_cancel": "cancel {symbol} [{order_id}]",
        "order_update": "update {symbol} status={order_status} "
        "filled={quantity} [{client_order_id}->{order_id}]",
        "order_submit_unknown": "submit-unknown {side} {quantity} {symbol} "
        "{price} [{client_order_id}] reason: {reason}",
        "order_cancel_failed": "cancel-failed {symbol} [{order_id}] reason: {reason}",
    },
    "zh": {
        "order_submit": "下单 {side} {quantity} {symbol} {price} "
        "[{client_order_id}→{order_id}]",
        "order_fill": "成交 {side} {quantity} {symbol} {price} "
        "[{client_order_id}→{order_id} {trade_id}]",
        "order_reject": "拒单 {symbol} [{client_order_id}] 原因: {reason}",
        "order_cancel": "撤单请求 {symbol} [{order_id}]",
        "order_update": "订单更新 {symbol} 状态={order_status} "
        "已成={quantity} [{client_order_id}→{order_id}]",
        "order_submit_unknown": "报单状态未知 {side} {quantity} {symbol} "
        "{price} [{client_order_id}] 原因: {reason}",
        "order_cancel_failed": "撤单失败 {symbol} [{order_id}] 原因: {reason}",
    },
}


_MARKET_PRICE_TEXT = {"en": "market", "zh": "市价"}


def _coerce_number(value: Any) -> Any:
    """Keep numeric audit values numeric; drop empty/None; else stringify."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return text


def build_order_audit_extra(
    *,
    event: str,
    strategy_id: Optional[str] = None,
    slot: Optional[str] = None,
    symbol: Optional[str] = None,
    side: Optional[str] = None,
    price: Any = None,
    quantity: Any = None,
    client_order_id: Optional[str] = None,
    order_id: Optional[str] = None,
    trace_id: Optional[str] = None,
    order_status: Optional[str] = None,
    order_type: Optional[str] = None,
    trade_id: Optional[str] = None,
    reason: Optional[str] = None,
    origin: Optional[str] = None,
) -> dict[str, Any]:
    """Build a structured order-lifecycle audit payload (RFC G1).

    `order_id` carries the broker order id, matching the existing convention in
    the gateway event bridge. `trace_id` is the logical-order correlation id
    (group/root client_order_id) shared across a leg's submit→update→fill.
    Numeric fields (price/quantity) stay numeric so the JSON audit line is
    machine-parseable for reconciliation.
    """
    return {
        "phase": "gateway",
        "event": _normalize_context_value(event),
        "strategy_id": _normalize_context_value(strategy_id),
        "slot": _normalize_context_value(slot),
        "symbol": _normalize_context_value(symbol),
        "side": _normalize_context_value(side),
        "price": _coerce_number(price),
        "quantity": _coerce_number(quantity),
        "client_order_id": _normalize_context_value(client_order_id),
        "order_id": _normalize_context_value(order_id),
        "trace_id": _normalize_context_value(trace_id),
        "order_status": _normalize_context_value(order_status),
        "order_type": _normalize_context_value(order_type),
        "trade_id": _normalize_context_value(trade_id),
        "reason": _normalize_context_value(reason),
        "origin": _normalize_context_value(origin),
    }


def _compact_number(value: Any) -> str:
    """Render a numeric audit value compactly (drop trailing .0)."""
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def render_audit_message(
    event: Optional[str],
    fields: Any,
    language: str = "en",
) -> str:
    """Render one order-audit line from structured fields in the given language.

    `fields` is any mapping/record-dict carrying the audit fields (side, price,
    symbol, ids, …) — typically the `build_order_audit_extra` payload or a
    LogRecord's ``__dict__``. English is the canonical; other languages are a
    pure presentation over the same fields.
    """
    lang = language if language in _AUDIT_MESSAGE_TEMPLATES else "en"
    template = _AUDIT_MESSAGE_TEMPLATES[lang].get(str(event or ""))
    if template is None:
        return str(event or "")

    def _get(name: str) -> Any:
        if isinstance(fields, dict):
            return fields.get(name)
        return getattr(fields, name, None)

    price = _get("price")
    if str(event) in ("order_submit", "order_submit_unknown") and price in (None, ""):
        price_display = _MARKET_PRICE_TEXT[lang]
    elif price in (None, ""):
        price_display = ""
    else:
        price_display = f"@{_compact_number(price)}"

    display = {
        "side": _get("side") or "",
        "quantity": _compact_number(_get("quantity")),
        "symbol": _get("symbol") or "",
        "price": price_display,
        "client_order_id": _get("client_order_id") or "?",
        "order_id": _get("order_id") or "?",
        "trade_id": _get("trade_id") or "",
        "order_status": _get("order_status") or "?",
        "reason": _get("reason") or "",
    }
    text = template.format_map(display)
    # An "update" carrying a reject reason appends it (kept out of the template
    # so the common no-reason path stays clean).
    if str(event) == "order_update" and display["reason"]:
        suffix = "原因" if lang == "zh" else "reason"
        text = f"{text} {suffix}: {display['reason']}"
    # Collapse the double spaces left by empty optional fields.
    return " ".join(text.split())
