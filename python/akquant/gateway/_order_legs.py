"""网关报单开平腿与客户端委托号解析.

从 ``gateway/order_submitter.py`` 拆出: 按持仓与柜台能力把一份逻辑委托拆成
开平腿(含平今/平昨与 auto 反手), 生成并校验各腿的客户端委托号。纯函数, 不持有状态。
"""

from typing import Any, Callable

from ..log import build_log_extra, get_logger
from .broker_models import (
    BrokerCapability,
)
from .order_audit import record_reject

logger = get_logger("gateway.live")


def find_live_close_position(
    positions: Any,
    symbol: str,
    side: str,
    payload_field: Callable[[Any, str], Any],
) -> Any | None:
    """Find the position that should be reduced by the given order side."""
    target_symbol = str(symbol).strip()
    normalized_side = str(side).strip().lower()
    for position in positions or ():
        position_symbol = str(payload_field(position, "symbol")).strip()
        if position_symbol != target_symbol:
            continue
        position_direction = str(payload_field(position, "direction")).strip().lower()
        position_quantity = float(payload_field(position, "quantity") or 0.0)
        # 方向写明时以方向为准: 有的柜台空头行数量恒正, 只看正负会把空头当成多头。
        # 方向为空(股票净持仓)才按数量正负判断。
        if position_direction in {"buy", "long"}:
            is_long = True
        elif position_direction in {"sell", "short"}:
            is_long = False
        elif position_quantity != 0:
            is_long = position_quantity > 0
        else:
            continue
        if normalized_side == "sell" and is_long:
            return position
        if normalized_side == "buy" and not is_long:
            return position
    return None


class PositionEffectUnresolved(RuntimeError):
    """``auto`` 委托定不出开平: 柜台要求明确的开平标志, 而持仓查不到.

    下单器把它作为本地拒单回吐给策略(``on_reject``), 不向柜台报单。猜成开仓可能
    在已有反向持仓时开出锁仓, 猜成平仓又可能被柜台拒绝, 所以不猜。
    """


def _closable_quantity(
    position: Any, payload_field: Callable[[Any, str], Any]
) -> float:
    """持仓行的可平数量.

    柜台报了可用量时优先用今昨可用量之和, 其次 ``available_quantity``(即便为 0 也
    不回退: 全部被平仓挂单冻结就是不可平); 完全不提供可用量字段时才用持仓数量。
    """
    raw_today = payload_field(position, "available_today_quantity")
    raw_yesterday = payload_field(position, "available_yesterday_quantity")
    raw_available = payload_field(position, "available_quantity")
    if all(value is None for value in (raw_today, raw_yesterday, raw_available)):
        return abs(float(payload_field(position, "quantity") or 0.0))
    available_split = max(0.0, float(raw_today or 0.0)) + max(
        0.0, float(raw_yesterday or 0.0)
    )
    if available_split > 0:
        return available_split
    return max(0.0, float(raw_available or 0.0))


def _resolve_explicit_auto_legs(
    trader_gateway: Any,
    capability: BrokerCapability,
    symbol: str,
    side: str,
    quantity: float,
    reduce_only: bool,
    supported_effects: set[str],
    payload_field: Callable[[Any, str], Any],
) -> list[tuple[str, float]]:
    """柜台不认 ``auto`` 时把它定成明确的腿: 先平到可平数量, 余量开仓.

    与回测 ``auto`` 的口径相同(可平数量以内平仓, 超出部分开仓)。持仓只查一次。
    查不到持仓时抛 :class:`PositionEffectUnresolved`。
    """
    query_positions = getattr(trader_gateway, "query_positions", None)
    if not callable(query_positions):
        raise PositionEffectUnresolved(
            f"{symbol} 的 auto 委托无法确定开平: 交易网关不提供持仓查询"
        )
    try:
        positions = query_positions()
    except Exception as exc:  # noqa: BLE001 查询失败不猜开平, 转成本地拒单
        raise PositionEffectUnresolved(
            f"{symbol} 的 auto 委托无法确定开平: 持仓查询失败({exc})"
        ) from exc
    target = find_live_close_position(positions, symbol, side, payload_field)
    closable = _closable_quantity(target, payload_field) if target is not None else 0.0
    close_qty = min(quantity, closable)
    legs: list[tuple[str, float]] = []
    if close_qty > 0:
        legs.extend(
            _split_today_yesterday(target, close_qty, capability, supported_effects)
        )
    if quantity > close_qty and not reduce_only:
        legs.append(("open", quantity - close_qty))
    if not legs:
        raise PositionEffectUnresolved(f"{symbol} 的只减仓委托没有可平持仓")
    return legs


def _split_close_legs(
    trader_gateway: Any,
    capability: BrokerCapability,
    symbol: str,
    side: str,
    quantity: float,
    supported_effects: set[str],
    payload_field: Callable[[Any, str], Any],
) -> list[tuple[str, float]]:
    """把一段平仓量拆成 close_today/close_yesterday；能力不足则整段 close."""
    if not capability.position_details:
        return [("close", quantity)]
    if (
        "close_today" not in supported_effects
        or "close_yesterday" not in supported_effects
    ):
        return [("close", quantity)]
    query_positions = getattr(trader_gateway, "query_positions", None)
    if not callable(query_positions):
        return [("close", quantity)]
    try:
        positions = query_positions()
    except Exception:
        return [("close", quantity)]
    target_position = find_live_close_position(positions, symbol, side, payload_field)
    return _split_today_yesterday(
        target_position, quantity, capability, supported_effects
    )


def _split_today_yesterday(
    target_position: Any,
    quantity: float,
    capability: BrokerCapability,
    supported_effects: set[str],
) -> list[tuple[str, float]]:
    """按已查到的持仓行把平仓量拆成平今、平昨; 拆不了时整段 close."""
    if (
        target_position is None
        or not capability.position_details
        or "close_today" not in supported_effects
        or "close_yesterday" not in supported_effects
    ):
        return [("close", quantity)]
    available_today = max(
        0.0, float(getattr(target_position, "available_today_quantity", 0.0) or 0.0)
    )
    available_yesterday = max(
        0.0, float(getattr(target_position, "available_yesterday_quantity", 0.0) or 0.0)
    )
    split_quantity = min(quantity, available_today + available_yesterday)
    legs: list[tuple[str, float]] = []
    close_today_quantity = min(split_quantity, available_today)
    if close_today_quantity > 0:
        legs.append(("close_today", close_today_quantity))
    remaining_quantity = max(split_quantity - close_today_quantity, 0.0)
    close_yesterday_quantity = min(remaining_quantity, available_yesterday)
    if close_yesterday_quantity > 0:
        legs.append(("close_yesterday", close_yesterday_quantity))
    unresolved_quantity = max(quantity - split_quantity, 0.0)
    if unresolved_quantity > 0 or not legs:
        legs.append(
            ("close", unresolved_quantity if unresolved_quantity > 0 else quantity)
        )
    return legs


def resolve_live_order_legs(
    trader_gateway: Any,
    capability: BrokerCapability,
    symbol: str,
    side: str,
    quantity: float,
    position_effect: str,
    reduce_only: bool,
    payload_field: Callable[[Any, str], Any],
) -> list[tuple[str, float]]:
    """Resolve close orders into close_today/close_yesterday legs when supported.

    Also resolves `auto` reversal orders (sell/buy quantity exceeding the opposite
    position) into close leg(s) plus a trailing `open` leg, unless the broker
    declares it handles reversal itself via `"auto_reverse" in capability.features`.
    """
    normalized_effect = str(position_effect).strip().lower()
    supported_effects = {
        str(item).strip().lower() for item in capability.supported_position_effects
    }
    # 柜台的报单必须带明确的开平标志(如 CTP 把 auto 当开仓): auto 由核心定开平。
    # 不这样做的话, 委托量在可平数量以内时 auto 原样传下去, 平仓变成反向开仓。
    if (
        quantity > 0
        and normalized_effect == "auto"
        and "explicit_offset" in capability.features
    ):
        return _resolve_explicit_auto_legs(
            trader_gateway,
            capability,
            symbol,
            side,
            quantity,
            reduce_only,
            supported_effects,
            payload_field,
        )
    if quantity <= 0 or reduce_only:
        return [(normalized_effect, quantity)]

    # 反手：auto 单卖出量超过反向持仓可用量时，核心拆成 平仓 + 开仓。
    # broker 若声明自身会反手(auto_reverse)，则不拆。
    if normalized_effect == "auto":
        if "auto_reverse" in capability.features:
            return [(normalized_effect, quantity)]
        if "open" not in supported_effects or "close" not in supported_effects:
            return [(normalized_effect, quantity)]
        query_positions = getattr(trader_gateway, "query_positions", None)
        if not callable(query_positions):
            return [(normalized_effect, quantity)]
        try:
            positions = query_positions()
        except Exception:
            return [(normalized_effect, quantity)]
        target = find_live_close_position(positions, symbol, side, payload_field)
        if target is None:
            return [(normalized_effect, quantity)]
        # 全冻结(可平为 0)时退回单腿 auto, 交给柜台。
        closable = _closable_quantity(target, payload_field)
        if closable <= 0 or quantity <= closable:
            return [(normalized_effect, quantity)]
        close_qty = closable
        open_qty = quantity - closable
        legs = _split_close_legs(
            trader_gateway,
            capability,
            symbol,
            side,
            close_qty,
            supported_effects,
            payload_field,
        )
        legs.append(("open", open_qty))
        return legs

    if normalized_effect != "close":
        return [(normalized_effect, quantity)]

    return _split_close_legs(
        trader_gateway,
        capability,
        symbol,
        side,
        quantity,
        supported_effects,
        payload_field,
    )


def build_live_order_client_ids(
    request_client_order_id: str, order_legs: list[tuple[str, float]]
) -> list[str]:
    """Build per-leg client order ids while keeping the first leg stable."""
    if len(order_legs) <= 1:
        return [request_client_order_id]
    client_order_ids = [request_client_order_id]
    for leg_index, (position_effect, _) in enumerate(order_legs[1:], start=2):
        suffix = str(position_effect).replace("_", "-")
        client_order_ids.append(f"{request_client_order_id}-{suffix}-{leg_index}")
    return client_order_ids


def validate_live_order_client_ids(
    strategy: Any,
    client_order_ids: list[str],
    symbol: str,
    side: str,
    quantity: float,
    can_submit_client_order: Callable[[str], bool],
    notify_strategy_error: Callable[[Any, Exception, str, Any], None],
    group_id: str | None = None,
) -> None:
    """Ensure all generated client order ids are available before submit."""
    owner_strategy_id = str(getattr(strategy, "_owner_strategy_id", "_default")).strip()
    owner_strategy_id = owner_strategy_id or "_default"
    for client_order_id in client_order_ids:
        if can_submit_client_order(client_order_id):
            continue
        exc = RuntimeError(f"duplicate active client_order_id: {client_order_id}")
        logger.warning(
            "Rejected live submit_order because client_order_id is already active",
            extra=build_log_extra(
                phase="gateway",
                strategy_id=owner_strategy_id,
                slot=owner_strategy_id if owner_strategy_id != "_default" else None,
                symbol=symbol,
                client_order_id=client_order_id,
            ),
        )
        record_reject(
            strategy_id=owner_strategy_id,
            symbol=symbol,
            client_order_id=client_order_id,
            reason="duplicate active client_order_id",
            side=side,
            quantity=quantity,
            trace_id=group_id,
        )
        notify_strategy_error(
            strategy,
            exc,
            "submit_order",
            {
                "client_order_id": client_order_id,
                "symbol": symbol,
                "side": side,
                "quantity": quantity,
            },
        )
        raise exc
