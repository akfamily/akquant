"""交易 API 共享订单原语.

从 ``strategy/trading_api.py`` 拆出: 订单类型/方向/数量效果归一化、回执转换、
成交模式与手续费/滑点归一化, 以及合约乘数; 供下单、目标仓位与撤单实现复用。
"""

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union, cast

from ..akquant import (
    OrderType,
    PositionEffect,
)
from ..config import bare_slippage_error

if TYPE_CHECKING:
    from ..backtest.fill_mode import FillMode
from ..execution.receipt import OrderLeg, OrderReceipt
from ..log import get_logger

logger = get_logger("trading")

OrderFillPolicy = Dict[str, Any]
OrderSlippage = Dict[str, Any]
OrderCommission = Dict[str, Any]


def _reject_legacy_fill_mode(fill_mode: Any) -> None:
    """公开下单入口的硬切断:``fill_mode`` 仅接受 :class:`FillMode`,dict → TypeError.

    内部 dict 注入路径(pre-open / strategy map)不经此关卡,继续以 dict 流转。
    """
    from ..backtest.fill_mode import FillMode

    if fill_mode is not None and not isinstance(fill_mode, FillMode):
        from ..backtest.engine import _LEGACY_FILL_POLICY_DICT_MSG

        raise TypeError(_LEGACY_FILL_POLICY_DICT_MSG)


def _normalize_position_effect(
    position_effect: Union[PositionEffect, str, None], default: str = "auto"
) -> str:
    if position_effect is None:
        return default
    if isinstance(position_effect, str):
        value = position_effect.strip().lower()
    else:
        value = str(position_effect).split(".")[-1].strip().lower()
    if value not in {"auto", "open", "close", "close_today", "close_yesterday"}:
        raise ValueError(
            "position_effect must be one of: auto, open, close, "
            "close_today, close_yesterday"
        )
    return value


def _orders_to_receipt(order_ids: List[str], position_effect: str) -> OrderReceipt:
    """将回测拆腿产生的全部订单 id 封装为 OrderReceipt（每 id 一腿）."""
    ids = tuple(str(o) for o in order_ids if o)
    legs = tuple(
        OrderLeg(
            position_effect=position_effect,
            quantity=0.0,
            client_order_id=oid,
            broker_order_id=oid,
        )
        for oid in ids
    )
    return OrderReceipt(
        group_id=ids[0] if ids else "",
        order_ids=ids,
        legs=legs,
    )


def _position_effect_enum(position_effect: str) -> PositionEffect:
    mapping = {
        "auto": PositionEffect.Auto,
        "open": PositionEffect.Open,
        "close": PositionEffect.Close,
        "close_today": PositionEffect.CloseToday,
        "close_yesterday": PositionEffect.CloseYesterday,
    }
    return mapping[str(position_effect).strip().lower()]


def _resolve_auto_position_effect_legs(
    side: str,
    current_position: float,
    quantity: float,
    reduce_only: bool,
) -> List[Tuple[str, float, bool]]:
    if quantity <= 0:
        return []
    normalized_side = str(side).strip().lower()
    legs: List[Tuple[str, float, bool]] = []
    if normalized_side == "buy":
        close_qty = (
            min(quantity, abs(current_position)) if current_position < 0 else 0.0
        )
    else:
        close_qty = min(quantity, current_position) if current_position > 0 else 0.0
    if close_qty > 0:
        legs.append(("close", float(close_qty), reduce_only))
    open_qty = float(max(quantity - close_qty, 0.0))
    if open_qty > 0 and not reduce_only:
        legs.append(("open", open_qty, False))
    return legs


def _parse_order_type(order_type: Optional[str]) -> Tuple[Optional[str], Optional[Any]]:
    if order_type is None:
        return None, None
    key = str(order_type).strip().lower()
    mapping: Dict[str, str] = {
        "market": "Market",
        "limit": "Limit",
        "stop": "StopMarket",
        "stopmarket": "StopMarket",
        "stop_limit": "StopLimit",
        "stoplimit": "StopLimit",
        "stoptrail": "StopTrail",
        "stoptraillimit": "StopTrailLimit",
    }
    if key not in mapping:
        raise RuntimeError(
            f"order_type {order_type!r} is not supported in current execution mode"
        )
    attr_name = mapping[key]
    return key, getattr(OrderType, attr_name, None)


def _fill_mode_to_dict(fill_mode: Optional["FillMode"]) -> Optional[OrderFillPolicy]:
    """把公开传入的 ``FillMode`` 转为内部 dict,与内部注入 dict 统一流转.

    ``None`` 透传(交由 ``_resolve_effective_order_fill_policy`` 决定 pre-open /
    strategy map 注入)。硬切断(dict → TypeError)已在公开入口
    :func:`_reject_legacy_fill_mode` 完成,此处仅翻译 FillMode。
    """
    if fill_mode is None:
        return None
    price_basis, bar_offset, temporal = fill_mode._to_core()
    return {
        "price_basis": price_basis,
        "bar_offset": bar_offset,
        "temporal": temporal,
    }


def _normalize_order_fill_policy(
    fill_policy: Optional[OrderFillPolicy],
) -> Tuple[Optional[Any], Optional[str]]:
    """内部 dict → ``(ExecutionMode, timer_timing)`` 的唯一收口.

    内部注入路径(pre-open / strategy map)与公开 ``fill_mode`` 翻译后的 dict
    在此统一。合法性由 :func:`fill_mode_from_core` 在枚举层保证(非法三元组不可
    表达),故此处不再重复 ``open|ohlc4|hl2 requires bar_offset=1`` 校验。
    """
    if fill_policy is None:
        return None, None
    if not isinstance(fill_policy, dict):
        raise TypeError("internal: fill_policy must be a dict when provided")
    from ..backtest.fill_mode import fill_mode_from_core

    raw_basis = str(fill_policy.get("price_basis", "open")).strip().lower()
    raw_offset = int(fill_policy.get("bar_offset", 0 if raw_basis == "close" else 1))
    raw_temporal = str(fill_policy.get("temporal", "same_cycle")).strip().lower()
    mode = fill_mode_from_core(raw_basis, raw_offset, raw_temporal)
    mode_enum, timer_timing = mode.to_execution_mode()
    return mode_enum, timer_timing


def _normalize_order_slippage(
    strategy: Any,
    symbol: str,
    slippage: Optional[OrderSlippage],
) -> Tuple[Optional[str], Optional[float]]:
    if slippage is None:
        return None, None
    if isinstance(slippage, (int, float)):
        raise bare_slippage_error("Order", slippage)
    if not isinstance(slippage, dict):
        raise TypeError("slippage must be a dict when provided")
    raw_type = str(slippage.get("type", "percent")).strip().lower()
    raw_value = slippage.get("value", 0.0)
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        raise ValueError("slippage.value must be a number >= 0") from None
    if value < 0:
        raise ValueError("slippage.value must be >= 0")
    if raw_type in {"percent", "fixed"}:
        return raw_type, value
    if raw_type == "zero":
        return "fixed", 0.0
    if raw_type == "ticks":
        tick_size = float(strategy.get_instrument(symbol).tick_size)
        if tick_size <= 0:
            raise ValueError("slippage.type='ticks' requires tick_size > 0")
        return "fixed", value * tick_size
    raise ValueError("slippage.type must be one of: percent, fixed, ticks, zero")


def _normalize_order_commission(
    commission: Optional[OrderCommission],
) -> Tuple[Optional[str], Optional[float]]:
    if commission is None:
        return None, None
    if not isinstance(commission, dict):
        raise TypeError("commission must be a dict when provided")
    raw_type = str(commission.get("type", "percent")).strip().lower()
    if raw_type not in {"percent", "fixed", "per_unit"}:
        raise ValueError("commission.type must be one of: percent, fixed, per_unit")
    raw_value = commission.get("value", 0.0)
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        raise ValueError("commission.value must be a number >= 0") from None
    if value < 0:
        raise ValueError("commission.value must be >= 0")
    return raw_type, value


def _resolve_effective_order_fill_policy(
    strategy: Any, fill_policy: Optional[OrderFillPolicy]
) -> Optional[OrderFillPolicy]:
    if fill_policy is not None:
        return fill_policy
    if bool(getattr(strategy, "_framework_in_pre_open_phase", False)):
        return {
            "price_basis": "open",
            "bar_offset": 1,
            "temporal": "same_cycle",
        }
    owner_strategy_id = str(getattr(strategy, "_owner_strategy_id", "") or "").strip()
    if not owner_strategy_id:
        owner_strategy_id = "_default"
    policy_map = cast(
        Optional[Dict[str, OrderFillPolicy]],
        getattr(strategy, "_strategy_fill_policy_map", None),
    )
    if not policy_map:
        return None
    policy = policy_map.get(owner_strategy_id)
    if policy is None and owner_strategy_id != "_default":
        policy = policy_map.get("_default")
    if policy is None:
        return None
    return dict(policy)


def _resolve_effective_order_slippage(
    strategy: Any, symbol: str, slippage: Optional[OrderSlippage]
) -> Optional[OrderSlippage]:
    # 优先级: 订单显式 > 品种(InstrumentConfig.slippage) > 策略级映射 > 引擎全局
    if slippage is not None:
        return slippage
    instrument_map = cast(
        Optional[Dict[str, OrderSlippage]],
        getattr(strategy, "_instrument_slippage_map", None),
    )
    if instrument_map and symbol in instrument_map:
        return dict(instrument_map[symbol])
    owner_strategy_id = str(getattr(strategy, "_owner_strategy_id", "") or "").strip()
    if not owner_strategy_id:
        owner_strategy_id = "_default"
    slippage_map = cast(
        Optional[Dict[str, OrderSlippage]],
        getattr(strategy, "_strategy_slippage_map", None),
    )
    if not slippage_map:
        return None
    resolved = slippage_map.get(owner_strategy_id)
    if resolved is None and owner_strategy_id != "_default":
        resolved = slippage_map.get("_default")
    if resolved is None:
        return None
    return dict(resolved)


def _resolve_effective_order_commission(
    strategy: Any, commission: Optional[OrderCommission]
) -> Optional[OrderCommission]:
    if commission is not None:
        return commission
    owner_strategy_id = str(getattr(strategy, "_owner_strategy_id", "") or "").strip()
    if not owner_strategy_id:
        owner_strategy_id = "_default"
    commission_map = cast(
        Optional[Dict[str, OrderCommission]],
        getattr(strategy, "_strategy_commission_map", None),
    )
    if not commission_map:
        return None
    resolved = commission_map.get(owner_strategy_id)
    if resolved is None and owner_strategy_id != "_default":
        resolved = commission_map.get("_default")
    if resolved is None:
        return None
    return dict(resolved)


def _position_from_execution(strategy: Any, symbol: str, method: str) -> float:
    """按名取执行后端的持仓口径，缺失则退回 ``get_position``.

    ``get_closable_position`` / ``get_projected_position`` 是 #361 新增到
    :class:`ExecutionBackend` 协议上的方法。协议是公开且 ``runtime_checkable``
    的，第三方自定义后端不会有这两个方法，故此处降级而非抛错——代价是这类后端
    维持旧行为（结算仓口径），需自行实现新方法才能获得修复。
    """
    execution = strategy.execution
    getter = getattr(execution, method, None)
    if callable(getter):
        return float(getter(symbol))
    return float(execution.get_position(symbol))


def _contract_multiplier(strategy: Any, symbol: str) -> float:
    """标的的合约乘数(未登记或非正时为 1): 市值 = 数量 × 价格 × 合约乘数."""
    snapshot = (getattr(strategy, "_instrument_snapshots", None) or {}).get(symbol)
    try:
        multiplier = float(getattr(snapshot, "multiplier", 1.0) or 1.0)
    except (TypeError, ValueError):
        return 1.0
    return multiplier if multiplier > 0 else 1.0
