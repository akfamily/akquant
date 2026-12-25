import functools
import inspect
import math
from collections import deque
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple, Union, cast

from .akquant import (
    Order,
    OrderRole,
    OrderStatus,
    OrderType,
    PositionEffect,
    TimeInForce,
)
from .config import bare_slippage_error

if TYPE_CHECKING:
    from .backtest.fill_mode import FillMode
from .execution.asset_type import normalize_asset_type
from .execution.base import AccountSnapshot, PositionDetail, PositionLeg
from .execution.receipt import OrderLeg, OrderReceipt
from .log import get_logger
from .order_rules import (
    InstrumentRule,
    normalize_order_side,
    normalize_position_effect,
    quantity_rule_from_snapshot,
    quantity_rule_violation,
    resolve_legal_quantity,
    resolve_trade_state,
    trade_state_reject_reason,
)
from .pre_trade import (
    evaluate_pre_trade_checks,
    pre_trade_verdict,
    take_pre_trade_exemption,
    take_pre_trade_verdict,
)

logger = get_logger("trading")

OrderFillPolicy = Dict[str, Any]
OrderSlippage = Dict[str, Any]
OrderCommission = Dict[str, Any]


def _reject_legacy_fill_mode(fill_mode: Any) -> None:
    """公开下单入口的硬切断:``fill_mode`` 仅接受 :class:`FillMode`,dict → TypeError.

    内部 dict 注入路径(pre-open / strategy map)不经此关卡,继续以 dict 流转。
    """
    from .backtest.fill_mode import FillMode

    if fill_mode is not None and not isinstance(fill_mode, FillMode):
        from .backtest.engine import _LEGACY_FILL_POLICY_DICT_MSG

        raise TypeError(_LEGACY_FILL_POLICY_DICT_MSG)


def resolve_symbol(strategy: Any, symbol: Optional[str]) -> str:
    """解析标的代码，默认使用当前处理的 bar/tick 标的."""
    if symbol is None:
        if strategy._last_event_type == "tick" and strategy.current_tick:
            symbol = strategy.current_tick.symbol
        elif strategy._last_event_type == "bar" and strategy.current_bar:
            symbol = strategy.current_bar.symbol
        elif strategy.current_bar:
            symbol = strategy.current_bar.symbol
        elif strategy.current_tick:
            symbol = strategy.current_tick.symbol
        else:
            raise ValueError("Symbol must be provided")
    return symbol


def get_position(strategy: Any, symbol: Optional[str] = None) -> float:
    """获取指定标的持仓（经执行后端）."""
    return float(strategy.execution.get_position(symbol))


def get_available_position(strategy: Any, symbol: Optional[str] = None) -> float:
    """获取可用持仓（经执行后端）."""
    return float(strategy.execution.get_available_position(symbol))


def get_holding_bars(strategy: Any, symbol: Optional[str] = None) -> int:
    """获取持仓持有 Bar 数（经执行后端）."""
    return int(strategy.execution.hold_bar(symbol))


def get_positions(strategy: Any) -> Dict[str, float]:
    """获取所有持仓（经执行后端）."""
    return cast(Dict[str, float], strategy.execution.get_positions())


def get_last_target_positions_plan(strategy: Any) -> Dict[str, Any]:
    """获取最近一次 rebalance_positions() 生成的调仓计划."""
    plan = getattr(strategy, "_last_target_positions_plan", None)
    if isinstance(plan, dict):
        return cast(Dict[str, Any], plan)
    return {}


def get_open_orders(strategy: Any, symbol: Optional[str] = None) -> List[Any]:
    """获取当前未完成的订单（经执行后端）."""
    return cast(List[Any], strategy.execution.get_open_orders(symbol=symbol))


def get_order(strategy: Any, order_id: str) -> Optional[Any]:
    """获取指定订单详情(本槽账本在途 → 上下文在途 → 终态留档)."""
    ctx = getattr(strategy, "ctx", None)
    find_order = getattr(ctx, "find_order", None)
    if find_order is None:
        return None
    order = find_order(str(order_id))
    if order is None:
        return None
    canceled_order_ids = {
        str(oid) for oid in getattr(ctx, "canceled_order_ids", []) if oid
    }
    pending_canceled_ids: Set[str] = getattr(
        strategy, "_pending_canceled_order_ids", set()
    )
    if not isinstance(pending_canceled_ids, set):
        pending_canceled_ids = set()
        setattr(strategy, "_pending_canceled_order_ids", pending_canceled_ids)
    canceled_order_ids.update(str(oid) for oid in pending_canceled_ids if oid)
    # 已请求撤单只改显示未完成的单; 已成交/已撤/已拒/已过期的终态单原样返回。
    if str(order_id) in canceled_order_ids and getattr(order, "status", None) in (
        OrderStatus.New,
        OrderStatus.Submitted,
        OrderStatus.PartiallyFilled,
    ):
        try:
            order.status = OrderStatus.Cancelled
        except Exception:
            pass
    _attach_broker_options(strategy, order_id, order)
    return order


def _record_broker_options(
    strategy: Any,
    order_ids: Optional[Union[str, List[str]]],
    broker_options: Optional[Dict[str, Any]],
) -> None:
    if not order_ids or not broker_options:
        return
    if not isinstance(broker_options, dict):
        raise TypeError("broker_options must be a dict when provided")
    normalized_order_ids: List[str]
    if isinstance(order_ids, list):
        normalized_order_ids = [str(order_id) for order_id in order_ids if order_id]
    else:
        normalized_order_ids = [str(order_ids)]
    if not normalized_order_ids:
        return
    store = getattr(strategy, "_broker_options_by_order_id", None)
    if not isinstance(store, dict):
        store = {}
        setattr(strategy, "_broker_options_by_order_id", store)
    normalized = dict(broker_options)
    for order_id in normalized_order_ids:
        store[order_id] = dict(normalized)
        order = get_order(strategy, order_id)
        if order is not None:
            _attach_broker_options(strategy, order_id, order)


def _attach_broker_options(strategy: Any, order_id: str, order: Any) -> None:
    store = getattr(strategy, "_broker_options_by_order_id", None)
    if not isinstance(store, dict):
        return
    options = store.get(str(order_id))
    if not isinstance(options, dict):
        return
    try:
        setattr(order, "broker_options", dict(options))
    except Exception:
        return


def _resolve_cancel_order_id(order_id: Any) -> str:
    """把 cancel_order 的入参换成订单号.

    认不出的类型报错: 以前一律 ``str()``, 订单对象会变成一串描述文字被当成订单号
    去撤, 引擎找不到这个号也不提示, 订单一直挂着。
    """
    if isinstance(order_id, str):
        return order_id
    if isinstance(order_id, OrderReceipt):
        return order_id.primary
    if isinstance(order_id, Order):
        return str(order_id.id)
    raise TypeError(
        "cancel_order 接受订单号(str)、下单回执(OrderReceipt)或订单对象(Order), "
        f"收到 {type(order_id).__name__}"
    )


def cancel_order(strategy: Any, order_id: Any) -> None:
    """取消指定订单（经执行后端）.

    order_id 可为订单号、OrderReceipt（取 .primary）或 Order 对象（取 .id）。
    """
    strategy.execution.cancel_order(_resolve_cancel_order_id(order_id))


def cancel_group(strategy: Any, group_id: Any) -> None:
    """按 group_id（或 OrderReceipt）撤销一个逻辑委托的全部腿（经执行后端）."""
    execution = strategy.execution
    if isinstance(group_id, str):
        gid = group_id
    elif isinstance(group_id, OrderReceipt):
        gid = group_id.group_id
    elif isinstance(group_id, Order):
        raise TypeError(
            "cancel_group 接受 group_id(str) 或下单回执(OrderReceipt); "
            "订单对象不带 group_id, 撤单笔订单请用 cancel_order(order)"
        )
    else:
        raise TypeError(
            "cancel_group 接受 group_id(str) 或下单回执(OrderReceipt), "
            f"收到 {type(group_id).__name__}"
        )
    cancel_group_method = getattr(execution, "cancel_group", None)
    if callable(cancel_group_method):
        cancel_group_method(gid)
        return
    # 回测后端没有 cancel_group: 逐笔撤组内订单。以前把组号直接当订单号去撤,
    # place_oco 返回的组号在引擎里查不到, 只留一条“忽略未知订单”的日志, 两条腿
    # 都还挂着。
    members = getattr(strategy, "_order_group_members", None)
    order_ids: Any = members.pop(gid, None) if isinstance(members, dict) else None
    if order_ids is None:
        if isinstance(group_id, OrderReceipt) and group_id.order_ids:
            order_ids = group_id.order_ids  # 拆腿回执: 每条腿一个订单号
        else:
            order_ids = (gid,)
    for order_id in order_ids:
        execution.cancel_order(order_id)


def cancel_all_orders(strategy: Any, symbol: Optional[str] = None) -> None:
    """取消所有未完成订单（经执行后端）."""
    strategy.execution.cancel_all_orders(symbol=symbol)


def buy(
    strategy: Any,
    symbol: Optional[str] = None,
    quantity: Optional[float] = None,
    price: Optional[float] = None,
    time_in_force: Optional[TimeInForce] = None,
    trigger_price: Optional[float] = None,
    tag: Optional[str] = None,
    order_type: Optional[str] = None,
    trail_offset: Optional[float] = None,
    trail_reference_price: Optional[float] = None,
    fill_mode: Optional["FillMode"] = None,
    slippage: Optional[OrderSlippage] = None,
    commission: Optional[OrderCommission] = None,
    position_effect: Union[PositionEffect, str, None] = None,
    reduce_only: bool = False,
) -> OrderReceipt:
    """买入下单."""
    _reject_legacy_fill_mode(fill_mode)
    submit_order_method = getattr(strategy, "submit_order", None)
    if callable(submit_order_method):
        return cast(
            OrderReceipt,
            submit_order_method(
                symbol=symbol,
                side="Buy",
                quantity=quantity,
                price=price,
                time_in_force=time_in_force,
                trigger_price=trigger_price,
                tag=tag,
                order_type=order_type,
                trail_offset=trail_offset,
                trail_reference_price=trail_reference_price,
                fill_mode=fill_mode,
                slippage=slippage,
                commission=commission,
                position_effect=_normalize_position_effect(position_effect, "auto"),
                reduce_only=reduce_only,
            ),
        )
    order_type_enum = _parse_order_type(order_type)
    return _submit_buy_side(
        strategy=strategy,
        symbol=symbol,
        quantity=quantity,
        price=price,
        time_in_force=time_in_force,
        trigger_price=trigger_price,
        tag=tag,
        order_type=order_type_enum,
        trail_offset=trail_offset,
        trail_reference_price=trail_reference_price,
        fill_mode=fill_mode,
        slippage=slippage,
        commission=commission,
        position_effect=_normalize_position_effect(position_effect, "auto"),
        reduce_only=reduce_only,
    )


def sell(
    strategy: Any,
    symbol: Optional[str] = None,
    quantity: Optional[float] = None,
    price: Optional[float] = None,
    time_in_force: Optional[TimeInForce] = None,
    trigger_price: Optional[float] = None,
    tag: Optional[str] = None,
    order_type: Optional[str] = None,
    trail_offset: Optional[float] = None,
    trail_reference_price: Optional[float] = None,
    fill_mode: Optional["FillMode"] = None,
    slippage: Optional[OrderSlippage] = None,
    commission: Optional[OrderCommission] = None,
    position_effect: Union[PositionEffect, str, None] = None,
    reduce_only: bool = False,
) -> OrderReceipt:
    """卖出下单."""
    _reject_legacy_fill_mode(fill_mode)
    submit_order_method = getattr(strategy, "submit_order", None)
    if callable(submit_order_method):
        return cast(
            OrderReceipt,
            submit_order_method(
                symbol=symbol,
                side="Sell",
                quantity=quantity,
                price=price,
                time_in_force=time_in_force,
                trigger_price=trigger_price,
                tag=tag,
                order_type=order_type,
                trail_offset=trail_offset,
                trail_reference_price=trail_reference_price,
                fill_mode=fill_mode,
                slippage=slippage,
                commission=commission,
                position_effect=_normalize_position_effect(position_effect, "auto"),
                reduce_only=reduce_only,
            ),
        )
    order_type_enum = _parse_order_type(order_type)
    return _submit_sell_side(
        strategy=strategy,
        symbol=symbol,
        quantity=quantity,
        price=price,
        time_in_force=time_in_force,
        trigger_price=trigger_price,
        tag=tag,
        order_type=order_type_enum,
        trail_offset=trail_offset,
        trail_reference_price=trail_reference_price,
        fill_mode=fill_mode,
        slippage=slippage,
        commission=commission,
        position_effect=_normalize_position_effect(position_effect, "auto"),
        reduce_only=reduce_only,
    )


def _submit_buy_side(
    strategy: Any,
    symbol: Optional[str],
    quantity: Optional[float],
    price: Optional[float],
    time_in_force: Optional[TimeInForce],
    trigger_price: Optional[float],
    tag: Optional[str],
    order_type: Optional[Any] = None,
    trail_offset: Optional[float] = None,
    trail_reference_price: Optional[float] = None,
    fill_mode: Optional["FillMode"] = None,
    slippage: Optional[OrderSlippage] = None,
    commission: Optional[OrderCommission] = None,
    position_effect: str = "auto",
    reduce_only: bool = False,
) -> OrderReceipt:
    return _orders_to_receipt(
        _submit_buy_side_orders(
            strategy=strategy,
            symbol=symbol,
            quantity=quantity,
            price=price,
            time_in_force=time_in_force,
            trigger_price=trigger_price,
            tag=tag,
            order_type=order_type,
            trail_offset=trail_offset,
            trail_reference_price=trail_reference_price,
            fill_mode=fill_mode,
            slippage=slippage,
            commission=commission,
            position_effect=position_effect,
            reduce_only=reduce_only,
        ),
        position_effect=position_effect,
    )


def _submit_buy_side_orders(
    strategy: Any,
    symbol: Optional[str],
    quantity: Optional[float],
    price: Optional[float],
    time_in_force: Optional[TimeInForce],
    trigger_price: Optional[float],
    tag: Optional[str],
    order_type: Optional[Any] = None,
    trail_offset: Optional[float] = None,
    trail_reference_price: Optional[float] = None,
    fill_mode: Optional["FillMode"] = None,
    slippage: Optional[OrderSlippage] = None,
    commission: Optional[OrderCommission] = None,
    position_effect: str = "auto",
    reduce_only: bool = False,
    allow_quantity_auto_resize: Optional[bool] = None,
    pre_trade_checked: bool = False,
) -> List[str]:
    if strategy.ctx is None:
        raise RuntimeError("Context not ready")

    symbol = resolve_symbol(strategy, symbol)

    ref_price = price
    if ref_price is None:
        ref_price = strategy._last_prices.get(symbol, 0.0)

    # 只由公开入口按 quantity is None 判定; 拆腿递归时数量已由 sizer 算出,
    # 须显式传下去, 否则缩量能力随拆腿丢失。
    if allow_quantity_auto_resize is None:
        # 目标金额类入口(order_target_value 等)经 buy() 下单, 数量是按参考价换算的,
        # 由 _target_to_orders 在调用期间给出缩量开关; 其余按"数量是否由 sizer 算出"。
        override = getattr(strategy, "_target_buy_auto_resize", None)
        allow_quantity_auto_resize = (
            quantity is None if override is None else bool(override)
        )
    if quantity is None:
        quantity = _sim_sizer_quantity(strategy, symbol, ref_price)
    if quantity <= 0:
        return []

    # 下单前检查: 数量已定、尚未拆腿; 拆腿递归带 pre_trade_checked=True 不再检查。
    if not pre_trade_checked:
        pre_reject_reason = _sim_pre_trade_reject_reason(
            strategy,
            "buy",
            symbol,
            quantity,
            price,
            trigger_price,
            order_type,
            position_effect,
            reduce_only,
            tag,
        )
        if pre_reject_reason is not None:
            return [
                _sim_submit_pre_rejected_order(
                    strategy,
                    "buy",
                    symbol,
                    quantity,
                    price,
                    time_in_force,
                    trigger_price,
                    tag,
                    order_type,
                    trail_offset,
                    trail_reference_price,
                    position_effect,
                    reduce_only,
                    pre_reject_reason,
                )
            ]

    if position_effect == "auto":
        # 用可平持仓而非结算仓：同一 on_bar 内已提交未成交的平仓单必须扣除，
        # 否则"先平后开"的反手第二腿会被误判成平仓（#361）。这里刻意不投影在途
        # 开仓单，偏向判为开仓即偏向多预留保证金（与 vn.py / RQAlpha 一致）。
        current_position = _position_from_execution(
            strategy, symbol, "get_closable_position"
        )
        legs = _resolve_auto_position_effect_legs(
            "buy", current_position, float(quantity), reduce_only
        )
        order_ids: List[str] = []
        for leg_effect, leg_quantity, leg_reduce_only in legs:
            order_ids.extend(
                _submit_buy_side_orders(
                    strategy=strategy,
                    symbol=symbol,
                    quantity=leg_quantity,
                    price=price,
                    time_in_force=time_in_force,
                    trigger_price=trigger_price,
                    tag=tag,
                    order_type=order_type,
                    trail_offset=trail_offset,
                    trail_reference_price=trail_reference_price,
                    fill_mode=fill_mode,
                    slippage=slippage,
                    commission=commission,
                    position_effect=leg_effect,
                    reduce_only=leg_reduce_only,
                    # 缩量只针对开仓腿: 它按可用资金定量; 平仓腿的数量由持仓决定,
                    # 缩它会留下本该平掉的仓位。
                    allow_quantity_auto_resize=(
                        allow_quantity_auto_resize and leg_effect == "open"
                    ),
                    pre_trade_checked=True,
                )
            )
        return order_ids

    explicit_fill_dict = _fill_mode_to_dict(fill_mode)
    effective_fill_policy = _resolve_effective_order_fill_policy(
        strategy, explicit_fill_dict
    )
    fill_mode_enum, fill_timer_timing = _normalize_order_fill_policy(
        effective_fill_policy
    )
    effective_slippage = _resolve_effective_order_slippage(strategy, symbol, slippage)
    fill_slippage_type, fill_slippage_value = _normalize_order_slippage(
        strategy,
        symbol,
        effective_slippage,
    )
    effective_commission = _resolve_effective_order_commission(strategy, commission)
    fill_commission_type, fill_commission_value = _normalize_order_commission(
        effective_commission
    )
    if (
        order_type is None
        and trail_offset is None
        and trail_reference_price is None
        and effective_fill_policy is None
        and effective_slippage is None
        and effective_commission is None
    ):
        return [
            cast(
                str,
                strategy.ctx.buy(
                    symbol,
                    quantity,
                    price,
                    time_in_force,
                    trigger_price,
                    tag or "",
                    position_effect=_position_effect_enum(position_effect),
                    reduce_only=reduce_only,
                    allow_quantity_auto_resize=allow_quantity_auto_resize,
                ),
            )
        ]
    return [
        cast(
            str,
            strategy.ctx.buy(
                symbol,
                quantity,
                price,
                time_in_force,
                trigger_price,
                tag or "",
                order_type,
                trail_offset,
                trail_reference_price,
                fill_mode_enum,
                fill_timer_timing,
                fill_slippage_type,
                fill_slippage_value,
                fill_commission_type,
                fill_commission_value,
                allow_quantity_auto_resize,
                _position_effect_enum(position_effect),
                reduce_only,
            ),
        )
    ]


def _submit_sell_side(
    strategy: Any,
    symbol: Optional[str],
    quantity: Optional[float],
    price: Optional[float],
    time_in_force: Optional[TimeInForce],
    trigger_price: Optional[float],
    tag: Optional[str],
    order_type: Optional[Any] = None,
    trail_offset: Optional[float] = None,
    trail_reference_price: Optional[float] = None,
    fill_mode: Optional["FillMode"] = None,
    slippage: Optional[OrderSlippage] = None,
    commission: Optional[OrderCommission] = None,
    position_effect: str = "auto",
    reduce_only: bool = False,
) -> OrderReceipt:
    return _orders_to_receipt(
        _submit_sell_side_orders(
            strategy=strategy,
            symbol=symbol,
            quantity=quantity,
            price=price,
            time_in_force=time_in_force,
            trigger_price=trigger_price,
            tag=tag,
            order_type=order_type,
            trail_offset=trail_offset,
            trail_reference_price=trail_reference_price,
            fill_mode=fill_mode,
            slippage=slippage,
            commission=commission,
            position_effect=position_effect,
            reduce_only=reduce_only,
        ),
        position_effect=position_effect,
    )


def _submit_sell_side_orders(
    strategy: Any,
    symbol: Optional[str],
    quantity: Optional[float],
    price: Optional[float],
    time_in_force: Optional[TimeInForce],
    trigger_price: Optional[float],
    tag: Optional[str],
    order_type: Optional[Any] = None,
    trail_offset: Optional[float] = None,
    trail_reference_price: Optional[float] = None,
    fill_mode: Optional["FillMode"] = None,
    slippage: Optional[OrderSlippage] = None,
    commission: Optional[OrderCommission] = None,
    position_effect: str = "auto",
    reduce_only: bool = False,
    pre_trade_checked: bool = False,
) -> List[str]:
    if strategy.ctx is None:
        raise RuntimeError("Context not ready")

    symbol = resolve_symbol(strategy, symbol)

    if quantity is None:
        pos = strategy.ctx.get_position(symbol)
        if pos > 0:
            quantity = pos
        else:
            return []
    if quantity <= 0:
        return []

    # 下单前检查: 与 buy 侧对称(数量已定、尚未拆腿, 拆腿递归不再检查)。
    if not pre_trade_checked:
        pre_reject_reason = _sim_pre_trade_reject_reason(
            strategy,
            "sell",
            symbol,
            quantity,
            price,
            trigger_price,
            order_type,
            position_effect,
            reduce_only,
            tag,
        )
        if pre_reject_reason is not None:
            return [
                _sim_submit_pre_rejected_order(
                    strategy,
                    "sell",
                    symbol,
                    quantity,
                    price,
                    time_in_force,
                    trigger_price,
                    tag,
                    order_type,
                    trail_offset,
                    trail_reference_price,
                    position_effect,
                    reduce_only,
                    pre_reject_reason,
                )
            ]

    if position_effect == "auto":
        # 与 buy 侧对称：可平持仓已扣除在途平仓单，避免反手第二腿误判（#361）。
        current_position = _position_from_execution(
            strategy, symbol, "get_closable_position"
        )
        legs = _resolve_auto_position_effect_legs(
            "sell", current_position, float(quantity), reduce_only
        )
        order_ids: List[str] = []
        for leg_effect, leg_quantity, leg_reduce_only in legs:
            order_ids.extend(
                _submit_sell_side_orders(
                    strategy=strategy,
                    symbol=symbol,
                    quantity=leg_quantity,
                    price=price,
                    time_in_force=time_in_force,
                    trigger_price=trigger_price,
                    tag=tag,
                    order_type=order_type,
                    trail_offset=trail_offset,
                    trail_reference_price=trail_reference_price,
                    fill_mode=fill_mode,
                    slippage=slippage,
                    commission=commission,
                    position_effect=leg_effect,
                    reduce_only=leg_reduce_only,
                    pre_trade_checked=True,
                )
            )
        return order_ids

    explicit_fill_dict = _fill_mode_to_dict(fill_mode)
    effective_fill_policy = _resolve_effective_order_fill_policy(
        strategy, explicit_fill_dict
    )
    fill_mode_enum, fill_timer_timing = _normalize_order_fill_policy(
        effective_fill_policy
    )
    effective_slippage = _resolve_effective_order_slippage(strategy, symbol, slippage)
    fill_slippage_type, fill_slippage_value = _normalize_order_slippage(
        strategy,
        symbol,
        effective_slippage,
    )
    effective_commission = _resolve_effective_order_commission(strategy, commission)
    fill_commission_type, fill_commission_value = _normalize_order_commission(
        effective_commission
    )
    if (
        order_type is None
        and trail_offset is None
        and trail_reference_price is None
        and effective_fill_policy is None
        and effective_slippage is None
        and effective_commission is None
    ):
        return [
            cast(
                str,
                strategy.ctx.sell(
                    symbol,
                    quantity,
                    price,
                    time_in_force,
                    trigger_price,
                    tag or "",
                    position_effect=_position_effect_enum(position_effect),
                    reduce_only=reduce_only,
                ),
            )
        ]
    return [
        cast(
            str,
            strategy.ctx.sell(
                symbol,
                quantity,
                price,
                time_in_force,
                trigger_price,
                tag or "",
                order_type,
                trail_offset,
                trail_reference_price,
                fill_mode_enum,
                fill_timer_timing,
                fill_slippage_type,
                fill_slippage_value,
                fill_commission_type,
                fill_commission_value,
                _position_effect_enum(position_effect),
                reduce_only,
            ),
        )
    ]


def _sim_pre_trade_reject_reason(
    strategy: Any,
    side: str,
    symbol: str,
    quantity: float,
    price: Optional[float],
    trigger_price: Optional[float],
    order_type: Optional[Any],
    position_effect: str,
    reduce_only: bool,
    tag: Optional[str],
) -> Optional[str]:
    """回测与模拟盘路径的下单前检查: 返回拒单原因, 放行或没有检查时为 ``None``.

    没有检查(不传 ``pre_trade_checks`` 或传空列表)时只读一次属性就返回。检查出错时
    回测抛出、模拟盘按拒单处理(见 ``pre_trade.run_pre_trade_checks``)。
    """
    state_reason = _trade_state_reject_reason(strategy, symbol)
    if state_reason is not None:
        return state_reason
    rule_reason = quantity_rule_reject_reason(
        strategy, side, symbol, quantity, position_effect=position_effect
    )
    if rule_reason is not None:
        return rule_reason
    checks = getattr(strategy, "_framework_pre_trade_checks", None)
    if not checks:
        return None
    # 框架代为提交的委托(bracket 止损止盈子单)不经过检查
    if take_pre_trade_exemption():
        return None
    # 这笔委托已经检查过(平仓前先检查、通过后才撤保护单): 直接采用那次的结论
    decided, decided_reason = take_pre_trade_verdict(strategy, side, symbol, quantity)
    if decided:
        return decided_reason
    return evaluate_pre_trade_checks(
        strategy,
        checks,
        symbol=symbol,
        side=side,
        quantity=quantity,
        price=price,
        trigger_price=trigger_price,
        order_type=order_type,
        position_effect=position_effect,
        reduce_only=reduce_only,
        tag=tag,
        raise_on_error=not bool(getattr(strategy, "_framework_is_live", False)),
    )


def _sim_submit_pre_rejected_order(
    strategy: Any,
    side: str,
    symbol: str,
    quantity: float,
    price: Optional[float],
    time_in_force: Optional[TimeInForce],
    trigger_price: Optional[float],
    tag: Optional[str],
    order_type: Optional[Any],
    trail_offset: Optional[float],
    trail_reference_price: Optional[float],
    position_effect: str,
    reduce_only: bool,
    reason: str,
) -> str:
    """把被下单前检查拒掉的那一笔逻辑委托整笔登记为拒单(不拆腿), 返回订单号.

    带着拒单原因提交: 引擎直接按拒单处理(不过策略级限额与内置风控、不撮合), 之后
    与内置风控拒单走同一条链路(``risk`` 流事件、``on_order`` + ``on_reject``、
    委托表状态 Rejected)。
    """
    submit = strategy.ctx.buy if side == "buy" else strategy.ctx.sell
    return cast(
        str,
        submit(
            symbol,
            quantity,
            price,
            time_in_force,
            trigger_price,
            tag or "",
            order_type,
            trail_offset,
            trail_reference_price,
            position_effect=_position_effect_enum(position_effect),
            reduce_only=reduce_only,
            pre_reject_reason=reason,
        ),
    )


def get_execution_capabilities(strategy: Any) -> Dict[str, Any]:
    """获取当前执行环境能力描述（经执行后端）."""
    execution = getattr(strategy, "execution", None)
    if execution is not None:
        return cast(Dict[str, Any], execution.capabilities())
    return _sim_capabilities(strategy)


def _require_execution_ready(strategy: Any) -> None:
    """Fail fast when neither a backtest ctx nor a live broker backend is ready.

    broker_live binds a ready BrokerExecution while ctx stays None, so only
    raise when ctx is None AND the backend is not broker_live-capable — this
    preserves the old "Context not ready" fail-fast for backtest strategies
    that call sizing helpers before the engine binds ctx (e.g. in __init__).
    """
    if getattr(strategy, "ctx", None) is None and not get_execution_capabilities(
        strategy
    ).get("broker_live"):
        raise RuntimeError("Context not ready")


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


def submit_order(strategy: Any, **kwargs: Any) -> OrderReceipt:
    """统一下单接口（经执行后端）."""
    if getattr(strategy, "_forming_bar_active", False):
        raise RuntimeError(
            "on_forming_bar 里不能下单: 这个回调每收到一帧未收盘 K 线就执行一次, "
            "订单会被重复提交; 需要交易请把逻辑放到 on_bar 里"
        )
    return cast(OrderReceipt, strategy.execution.submit_order(**kwargs))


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
    from .backtest.fill_mode import fill_mode_from_core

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


def get_portfolio_value(strategy: Any) -> float:
    """计算当前投资组合总价值 (现金 + 持仓市值)（经执行后端）."""
    return float(strategy.execution.get_portfolio_value())


def _resolve_mark_price(strategy: Any, symbol: str) -> float:
    price = float(strategy._last_prices.get(symbol, 0.0))
    if price > 0.0:
        return price
    if strategy.current_bar and strategy.current_bar.symbol == symbol:
        return float(strategy.current_bar.close)
    if strategy.current_tick and strategy.current_tick.symbol == symbol:
        return float(strategy.current_tick.price)
    return 0.0


def _account_view(strategy: Any) -> Any:
    """读账户与持仓用的上下文.

    行情回调里是引擎绑定的 ``strategy.ctx``。``on_start``(以及恢复时的
    ``on_resume``)早于第一个行情事件, 那时 ``ctx`` 还没绑定, 退到运行入口挂上
    的开跑前账户视图: 初始资金, 或恢复出来的资金与持仓。两者都没有时返回
    ``None``, 即策略实例还没进入任何一次运行。

    只给读数用: 下单仍只认 ``strategy.ctx``。
    """
    ctx = strategy.ctx
    if ctx is not None:
        return ctx
    return getattr(strategy, "_framework_prestart_ctx", None)


def _is_margin_account(strategy: Any) -> bool:
    ctx = _account_view(strategy)
    if ctx is None:
        return False
    risk_config = getattr(ctx, "risk_config", None)
    account_mode = str(getattr(risk_config, "account_mode", "cash")).strip().lower()
    return account_mode == "margin"


def _supports_short_targets(
    strategy: Any, capabilities: Optional[Dict[str, Any]] = None
) -> bool:
    capability_map = (
        capabilities
        if capabilities is not None
        else get_execution_capabilities(strategy)
    )
    if bool(capability_map.get("supports_short_sell", False)):
        return True
    account_mode = str(capability_map.get("account_mode", "")).strip().lower()
    if account_mode:
        return account_mode == "margin" and bool(
            capability_map.get("supports_short_sell", False)
        )
    if strategy.ctx is None:
        return False
    risk_config = getattr(strategy.ctx, "risk_config", None)
    return bool(getattr(risk_config, "enable_short_sell", False))


def get_account(strategy: Any) -> AccountSnapshot:
    """获取账户资金详情快照（经执行后端）."""
    return cast(AccountSnapshot, strategy.execution.get_account())


def _lot_size_from_strategy(strategy: Any, symbol: str) -> int:
    """读策略属性 ``self.lot_size``(int 或 ``Dict[str, int]``), 缺省 1."""
    lot_size = getattr(strategy, "lot_size", 1)
    if isinstance(lot_size, dict):
        value = lot_size.get(symbol, lot_size.get("DEFAULT", 1))
    else:
        value = lot_size
    if value is None:
        return 1
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 1


def _lot_size_from_instrument(strategy: Any, symbol: str) -> int:
    """读标的登记值 ``Instrument.lot_size``, 取不到返回 0(表示"无登记值")."""
    snapshots = getattr(strategy, "_instrument_snapshots", None) or {}
    snapshot = snapshots.get(symbol)
    if snapshot is None:
        return 0
    try:
        return int(float(getattr(snapshot, "lot_size", 0) or 0))
    except (TypeError, ValueError):
        return 0


def _resolve_lot_size(strategy: Any, symbol: str) -> int:
    """解析下单取整用的最小交易单位.

    **口径必须与撮合层校验一致**: Rust 侧按 ``Instrument.lot_size`` 校验买单
    (``execution/common.rs``), 下单侧若按别的粒度取整, 算出的数量会被自己的风控以
    ``Quantity X is not a multiple of lot size Y`` 拒掉。此前这里只读策略属性
    ``self.lot_size``(缺省 **1**), 于是登记了 ``lot_size=100`` 的 A 股标的按 1 股
    取整 —— 实盘尤其无解, ``run_live`` 没有 ``lot_size`` 参数, 除了手写
    ``self.lot_size = 100`` 没有任何途径让取整逻辑知道登记值。

    优先级:

    1. 标的**未登记** lot_size(拿不到或 <=0): 用 ``self.lot_size``, 保持既有行为;
    2. ``self.lot_size`` 比登记值**更粗且是其整数倍**(如登记 100 而策略要按 200
       下单): 尊重策略的显式意图 —— 200 的倍数必然也是 100 的倍数, 不会被拒;
    3. 其余情况(含缺省的 1、以及与登记值不成倍数的值): 用登记值, 避免下出必然
       被自己风控拒掉的单。

    :param strategy: 策略实例。
    :param symbol: 标的代码。
    :return: 用于取整的最小交易单位(>=1 时才生效)。
    """
    explicit = _lot_size_from_strategy(strategy, symbol)
    registered = _lot_size_from_instrument(strategy, symbol)
    if registered <= 0:
        return explicit
    if explicit > registered and explicit % registered == 0:
        return explicit
    return registered


def resolve_quantity_rule(strategy: Any, symbol: str) -> Optional[Tuple[float, float]]:
    """解析标的的申报数量规则, 返回 ``(min_quantity, quantity_step)``.

    标的未显式设置 ``min_quantity`` / ``quantity_step`` 两个字段时返回 ``None``
    (保持旧的 ``lot_size`` 行为)。只设置其中一个时, 另一个回落到
    ``_resolve_lot_size`` 解析出的最小交易单位。
    """
    snapshot = (getattr(strategy, "_instrument_snapshots", None) or {}).get(symbol)
    return quantity_rule_from_snapshot(
        snapshot, lot_size=float(_resolve_lot_size(strategy, symbol) or 1)
    )


def _snapshot_lot_size(strategy: Any, symbol: str) -> float:
    """读取标的快照的最小交易单位; 无快照时回落 1."""
    snapshot = (getattr(strategy, "_instrument_snapshots", None) or {}).get(symbol)
    return float(getattr(snapshot, "lot_size", 1.0) or 1.0)


def _instrument_rule_for_snapshot(
    strategy: Any, symbol: str, rule: Tuple[float, float]
) -> InstrumentRule:
    """把快照里的数量规则(含零股豁免标记)组成 :class:`InstrumentRule`."""
    snapshot = (getattr(strategy, "_instrument_snapshots", None) or {}).get(symbol)
    return InstrumentRule(
        min_quantity=rule[0],
        quantity_step=rule[1],
        sell_odd_lot_exempt=bool(getattr(snapshot, "sell_odd_lot_exempt", True)),
    )


def _closable_position_for_rule(strategy: Any, symbol: str) -> Optional[float]:
    """读取可平持仓; 缺少可平口径时退回 ``get_position``, 都拿不到返回 ``None``."""
    execution = getattr(strategy, "execution", None)
    getter = getattr(execution, "get_closable_position", None)
    if not callable(getter):
        getter = getattr(execution, "get_position", None)
    if not callable(getter):
        return None
    try:
        value = float(getter(symbol))
    except Exception:  # noqa: BLE001 — 未知持仓交给柜台裁决, 不在此拦截
        logger.warning(
            "读取可平持仓失败, 零股卖出按未知持仓处理",
            exc_info=True,
        )
        return None
    return value if math.isfinite(value) else None


def quantity_rule_reject_reason(
    strategy: Any,
    side: str,
    symbol: str,
    quantity: float,
    *,
    position_effect: str = "auto",
) -> Optional[str]:
    """下单前按标的分板块数量规则检查; 未设置规则或合法时返回 ``None``."""
    normalized_side = normalize_order_side(side)
    effect = normalize_position_effect(position_effect)
    rule = resolve_quantity_rule(strategy, symbol)
    if rule is None:
        return None
    instrument_rule = _instrument_rule_for_snapshot(strategy, symbol, rule)
    closable: Optional[float] = None
    if (
        normalized_side == "sell"
        and effect != "open"
        and instrument_rule.sell_odd_lot_exempt
    ):
        closable = _closable_position_for_rule(strategy, symbol)
    return quantity_rule_violation(
        instrument_rule,
        normalized_side,
        quantity,
        lot_size=_snapshot_lot_size(strategy, symbol),
        closable_quantity=closable,
        position_effect=effect,
    )


def _trade_state_reject_reason(strategy: Any, symbol: str) -> Optional[str]:
    """下单前按当日交易状态检查(停牌等); 无规则、无约束或可交易时返回 ``None``.

    规则对象经 ``strategy.market_rules_resolver`` 读取, 按当前行情时间解析,
    因此同一标的在不同交易日可得到不同结论.
    """
    resolver = getattr(strategy, "market_rules_resolver", None)
    if resolver is None:
        return None
    now = getattr(strategy, "now", None)
    try:
        state = resolve_trade_state(resolver, symbol, now)
    except Exception:
        if not bool(getattr(strategy, "_framework_is_live", False)):
            raise
        logger.warning(
            "按当日交易状态预检时解析失败, 本笔按拒单处理",
            exc_info=True,
        )
        return "Order rejected by trade state: state resolution failed"
    return trade_state_reject_reason(state)


def round_sizer_quantity(strategy: Any, symbol: str, quantity: float) -> float:
    """把 sizer 算出的数量按最小交易单位向下取整.

    ``PercentSizer`` / ``AllInSizer`` 等只按资金折算股数, 不知道手数; A 股、港股
    登记了 ``lot_size`` 时, 非整手的买单会被撮合层整单拒掉。取整口径与
    ``order_target_*`` 相同(:func:`_resolve_lot_size`), 自定义 sizer 一并覆盖。
    最小交易单位为 1 时不取整: 加密货币等小数数量照常下单。显式给的 quantity
    不经过这里, 原样提交。
    """
    if quantity <= 0:
        return quantity
    rule = resolve_quantity_rule(strategy, symbol)
    if rule is not None:
        return resolve_legal_quantity(
            _instrument_rule_for_snapshot(strategy, symbol, rule),
            "buy",
            quantity,
            lot_size=_snapshot_lot_size(strategy, symbol),
        )
    lot_size = _resolve_lot_size(strategy, symbol)
    if lot_size <= 1:
        return quantity
    return float((quantity // lot_size) * lot_size)


def _instrument_asset_type(strategy: Any, symbol: str) -> str:
    """合约快照里的品种类型(``STOCK`` / ``FUND`` / ``FUTURES`` / ``OPTION``).

    没有快照时为空串。
    """
    snapshot = (getattr(strategy, "_instrument_snapshots", None) or {}).get(symbol)
    return str(getattr(snapshot, "asset_type", "") or "").strip().upper()


def _is_futures_type(strategy: Any, symbol: str) -> bool:
    """期货类品种: 持仓按保证金率占用资金.

    与引擎一致: 只有 ``AssetType::Futures`` 按 价格 × 乘数 × 保证金率 计占用
    (``FuturesMarginCalculator``); 可转债、ETF 登记为基金, 不在此列。
    """
    return _instrument_asset_type(strategy, symbol) == "FUTURES"


def _futures_margin_ratio(strategy: Any, symbol: str) -> float:
    """期货保证金率(取绝对值, 同引擎); 未登记或不为正时按 1(全额)."""
    snapshot = (getattr(strategy, "_instrument_snapshots", None) or {}).get(symbol)
    try:
        ratio = abs(float(getattr(snapshot, "margin_ratio", 1.0)))
    except (TypeError, ValueError):
        return 1.0
    return ratio if ratio > 0 else 1.0


def _fee_notional_per_unit(strategy: Any, symbol: str, price: float) -> float:
    """每单位的成交金额(手续费按它计): 期货、期权乘合约乘数, 股票、基金就是价格.

    引擎对股票、基金不看合约乘数(``Instrument.multiplier()`` 恒为 1), 这里同样不看。
    """
    if _instrument_asset_type(strategy, symbol) in ("FUTURES", "OPTION"):
        return float(price) * _contract_multiplier(strategy, symbol)
    return float(price)


def sizer_unit_cost(strategy: Any, symbol: str, price: float) -> float:
    """开仓时每单位占用的资金, 内置 sizer 用它把资金折算成数量.

    - 期货: 价格 × 合约乘数 × 保证金率, 与引擎下单时校验可用资金所用的保证金
      (``FuturesMarginCalculator``)相同;
    - 期权: 价格 × 合约乘数, 即全额权利金。期权卖方的保证金按模型计算, 这里不
      处理, 同样按全额权利金算;
    - 股票、基金(含 ETF、可转债)以及没有合约快照的标的: 价格。股票融资账户也
      按全额, 不随初始保证金率放大。

    手续费与安全垫不计入: 按全部资金算出的数量若因此超出, 由引擎的资金不足缩量
    去掉零头, 股票上原本也是如此。
    """
    if _is_futures_type(strategy, symbol):
        return _fee_notional_per_unit(strategy, symbol, price) * _futures_margin_ratio(
            strategy, symbol
        )
    return _fee_notional_per_unit(strategy, symbol, price)


@functools.lru_cache(maxsize=256)
def _function_takes_unit_cost(func: Any) -> bool:
    try:
        parameter = inspect.signature(func).parameters.get("unit_cost")
    except (TypeError, ValueError):
        return False
    return parameter is not None and parameter.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _sizer_takes_unit_cost(get_size: Any) -> bool:
    """``get_size`` 是否显式声明了 ``unit_cost`` 参数(只有 ``**kwargs`` 不算)."""
    func = getattr(get_size, "__func__", get_size)
    try:
        return _function_takes_unit_cost(func)
    except TypeError:  # 不可哈希的可调用对象, 不缓存
        return bool(_function_takes_unit_cost.__wrapped__(func))


def call_sizer(
    sizer: Any, strategy: Any, symbol: str, price: float, cash: float, context: Any
) -> Any:
    """调用 ``sizer.get_size(price, cash, context, symbol)``.

    ``get_size`` 声明了 ``unit_cost`` 参数时(内置的 ``PercentSizer`` /
    ``AllInSizer``)再按关键字传入 :func:`sizer_unit_cost`; 只实现四参数的自定义
    sizer 不受影响, 收到的 ``price`` 仍是价格。
    """
    get_size = sizer.get_size
    if _sizer_takes_unit_cost(get_size):
        return get_size(
            price,
            cash,
            context,
            symbol,
            unit_cost=sizer_unit_cost(strategy, symbol, price),
        )
    return get_size(price, cash, context, symbol)


def _sizer_cash(strategy: Any, symbol: str) -> float:
    """回测与 paper 下传给 sizer 的资金.

    期货: 可用资金(权益 − 占用保证金 − 冻结资金, 同 ``get_account()`` 的
    ``available_cash``)。``ctx.cash`` 在现金账户里按名义市值扣减、保证金账户里
    不扣保证金, 有持仓后都不是还能用来开仓的钱。取当前值, 不取框架回调里
    ``get_account()`` 可能给出的上一期快照, 与原先读 ``ctx.cash`` 一致。

    其余品种: ``ctx.cash``, 与原先相同。
    """
    if not _is_futures_type(strategy, symbol):
        return float(strategy.ctx.cash)
    previous = getattr(strategy, "_framework_use_previous_account_snapshot", False)
    strategy._framework_use_previous_account_snapshot = False
    try:
        return float(_sim_get_account(strategy)["available_cash"])
    finally:
        strategy._framework_use_previous_account_snapshot = previous


def _sim_sizer_quantity(strategy: Any, symbol: str, ref_price: float) -> float:
    """回测与 paper 下不给数量时由 sizer 算出、按最小交易单位取整后的数量."""
    return round_sizer_quantity(
        strategy,
        symbol,
        call_sizer(
            strategy.sizer,
            strategy,
            symbol,
            ref_price,
            _sizer_cash(strategy, symbol),
            strategy.ctx,
        ),
    )


def calculate_max_buy_qty(
    strategy: Any, symbol: str, price: float, cash: float
) -> float:
    """计算考虑费率后的最大可买数量.

    每单位占用资金同 :func:`sizer_unit_cost`(期货按保证金), 手续费按成交金额计;
    期货的 ``cash`` 应传可用资金。股票、基金的结果与按价格计算时相同。
    """
    if price <= 0 or cash <= 0:
        return 0.0

    total_rate = float(strategy.commission_rate) + float(strategy.transfer_fee_rate)

    safety_margin = 0.0001
    if strategy.ctx and hasattr(strategy.ctx, "risk_config"):
        safety_margin = float(strategy.ctx.risk_config.safety_margin)

    unit_cost = sizer_unit_cost(strategy, symbol, price)
    notional = _fee_notional_per_unit(strategy, symbol, price)
    # 手续费按成交金额收, 折到每单位占用资金上; 股票、基金两者相等, 比例为 1,
    # 算式与按价格计算时逐位相同
    fee_scale = notional / unit_cost

    safe_cash = float(cash) * (1.0 - float(safety_margin))
    est_qty = safe_cash / (unit_cost * (1 + float(total_rate) * fee_scale))
    est_commission = est_qty * notional * float(strategy.commission_rate)

    if est_commission < float(strategy.min_commission):
        remaining_cash = safe_cash - float(strategy.min_commission)
        if remaining_cash <= 0:
            return 0.0
        est_qty = remaining_cash / (
            unit_cost * (1 + float(strategy.transfer_fee_rate) * fee_scale)
        )

    rule = resolve_quantity_rule(strategy, symbol)
    if rule is not None:
        return resolve_legal_quantity(
            _instrument_rule_for_snapshot(strategy, symbol, rule),
            "buy",
            est_qty,
            lot_size=_snapshot_lot_size(strategy, symbol),
        )
    current_lot_size = _resolve_lot_size(strategy, symbol)

    if current_lot_size > 0:
        est_qty = (est_qty // current_lot_size) * current_lot_size

    return float(est_qty)


def order_target(
    strategy: Any,
    symbol: Optional[str] = None,
    target: Optional[float] = None,
    price: Optional[float] = None,
    **kwargs: Any,
) -> Optional[str]:
    """调整仓位到目标数量.

    Returns:
        本次调仓产生的订单 ID; 若无需交易 (已在目标) 则返回 None.
    """
    return _target_to_orders(strategy, symbol, target, price, **kwargs)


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


def _cancel_bracket_exits_before_flatten(strategy: Any, symbol: str) -> None:
    """把仓位平到 0 之前，撤掉该品种上本策略挂着的 bracket 止损止盈子单.

    子单覆盖着持仓时投影持仓为 0，不先撤就不会下平仓单。撤单在本次回调返回后、
    平仓单过提交时的风控之前生效，投影持仓也不再计入已请求撤单的订单。只撤
    ``place_bracket`` 生成的子单：普通在途单、手工 ``place_oco`` 的组、其他品种、
    其他策略槽位的订单都不动。柜台路径（broker_live）撤单要等回报，不在此处理。
    """
    exits = _bracket_exits_before_flatten(strategy, symbol)
    if not exits:
        return
    cancel_order_method = strategy.execution.cancel_order
    for order in exits:
        cancel_order_method(order.id)


def _bracket_exits_before_flatten(strategy: Any, symbol: str) -> List[Any]:
    """把仓位平到 0 之前要撤的 bracket 止损止盈子单(只挑出来, 不撤)."""
    execution = getattr(strategy, "execution", None)
    get_open_orders_method = getattr(execution, "get_open_orders", None)
    capabilities_method = getattr(execution, "capabilities", None)
    cancel_order_method = getattr(execution, "cancel_order", None)
    # 不提供这几个方法的精简后端没有 bracket 子单可撤
    if not (
        callable(get_open_orders_method)
        and callable(capabilities_method)
        and callable(cancel_order_method)
    ):
        return []
    if capabilities_method().get("broker_live"):
        return []
    # 多头持仓当日还不能全部卖出(T+1 当日买入): 平仓单会被拒, 这时撤掉子单只会让
    # 持仓失去保护, 所以不撤——子单照旧占着这部分持仓, 可卖之后再平。
    get_position_method = getattr(execution, "get_position", None)
    get_available_method = getattr(execution, "get_available_position", None)
    if callable(get_position_method) and callable(get_available_method):
        position = float(get_position_method(symbol))
        if position > 0 and float(get_available_method(symbol)) < position:
            return []
    owner = str(getattr(strategy, "_owner_strategy_id", "") or "_default")
    exits: List[Any] = []
    for order in get_open_orders_method(symbol=symbol):
        if getattr(order, "parent_order_id", None) is None:
            continue
        if getattr(order, "order_role", None) not in (
            OrderRole.StopLoss,
            OrderRole.TakeProfit,
        ):
            continue
        if str(getattr(order, "owner_strategy_id", None) or "_default") != owner:
            continue
        exits.append(order)
    return exits


def _round_target_delta(
    strategy: Any,
    symbol: str,
    target_qty: float,
    delta_qty: float,
    round_to_lot: bool,
    *,
    position_effect: str = "auto",
    closable_quantity: Optional[float] = None,
) -> float:
    """目标持仓的差额按手数取整(``round_to_lot`` 为假时原样返回)."""
    if round_to_lot:
        rule = resolve_quantity_rule(strategy, symbol)
        if rule is not None:
            instrument_rule = _instrument_rule_for_snapshot(strategy, symbol, rule)
            lot = _snapshot_lot_size(strategy, symbol)
            if delta_qty > 0:
                return resolve_legal_quantity(
                    instrument_rule, "buy", delta_qty, lot_size=lot
                )
            if delta_qty < 0:
                if target_qty == 0:
                    return -abs(delta_qty)
                legal = resolve_legal_quantity(
                    instrument_rule,
                    "sell",
                    abs(delta_qty),
                    lot_size=lot,
                    closable_quantity=closable_quantity,
                    position_effect=position_effect,
                )
                return -legal if legal > 0 else 0.0
            return delta_qty
        current_lot_size = _resolve_lot_size(strategy, symbol)
        if current_lot_size > 0:
            if delta_qty > 0:
                delta_qty = (delta_qty // current_lot_size) * current_lot_size
            elif delta_qty < 0:
                if target_qty == 0:
                    # A full liquidation may sell the remaining odd-lot shares.
                    delta_qty = -abs(delta_qty)
                else:
                    delta_qty = -(
                        (abs(delta_qty) // current_lot_size) * current_lot_size
                    )
    return delta_qty


def _submit_target_delta(
    strategy: Any,
    symbol: str,
    delta_qty: float,
    price: Optional[float],
    allow_auto_resize: Optional[bool],
    kwargs: Dict[str, Any],
) -> Optional[str]:
    """按差额下单: 正数买入、负数卖出, 返回订单号(无需交易或空回执为 ``None``)."""
    # buy()/sell() 现返回 OrderReceipt；order_target 系列对外仍以 str 订单号
    # 为契约（不属于 Task 7 变更范围），故在此边界取 .primary 落地为字符串。
    # 空回执(前置风控/柜台拒单/状态未知)返回 None。
    if delta_qty > 0:
        previous = getattr(strategy, "_target_buy_auto_resize", None)
        strategy._target_buy_auto_resize = allow_auto_resize
        try:
            receipt = buy(strategy, symbol, delta_qty, price, **kwargs)
        finally:
            strategy._target_buy_auto_resize = previous
        return str(getattr(receipt, "primary", receipt)) or None
    elif delta_qty < 0:
        receipt = sell(strategy, symbol, abs(delta_qty), price, **kwargs)
        return str(getattr(receipt, "primary", receipt)) or None
    return None


def _pre_check_flatten_before_cancelling_exits(
    strategy: Any,
    symbol: str,
    price: Optional[float],
    round_to_lot: bool,
    kwargs: Dict[str, Any],
) -> Optional[Tuple[str, float, Optional[str]]]:
    """有下单前检查时, 先对平仓委托跑检查, 再决定撤不撤 bracket 止损止盈子单.

    平到 0 之前要先撤子单(见 ``_cancel_bracket_exits_before_flatten``); 检查若放在
    撤单之后, 平仓委托被拒时子单已经撤了, 持仓既没平掉也失去保护。这里按"撤掉
    这些子单之后"的投影持仓预估平仓委托并检查, 返回 ``(买卖, 数量, 结论)``: 结论为
    拒单原因时调用方不撤子单、把这笔委托登记为拒单; 为 ``None`` 时照常撤单下单,
    那一笔不再重复检查。没有要撤的子单、或无需交易时返回 ``None``(走原有路径)。
    """
    exits = _bracket_exits_before_flatten(strategy, symbol)
    if not exits:
        return None
    projected_without = getattr(
        getattr(strategy, "ctx", None), "get_projected_position_excluding", None
    )
    if not callable(projected_without):
        return None
    current_qty = float(projected_without(symbol, [str(order.id) for order in exits]))
    delta_qty = _round_target_delta(
        strategy, symbol, 0.0, 0.0 - current_qty, round_to_lot
    )
    if delta_qty == 0:
        return None
    side = "buy" if delta_qty > 0 else "sell"
    quantity = abs(delta_qty)
    reason = _sim_pre_trade_reject_reason(
        strategy,
        side,
        symbol,
        quantity,
        price,
        kwargs.get("trigger_price"),
        _parse_order_type(kwargs.get("order_type"))[1],
        _normalize_position_effect(kwargs.get("position_effect"), "auto"),
        bool(kwargs.get("reduce_only", False)),
        kwargs.get("tag"),
    )
    return side, quantity, reason


def _target_to_orders(
    strategy: Any,
    symbol: Optional[str] = None,
    target_qty: Optional[float] = None,
    price: Optional[float] = None,
    round_to_lot: bool = True,
    **kwargs: Any,
) -> Optional[str]:
    """目标持仓 → 下单的共享核心：按 lot_size 取整 delta（可关闭）.

    不撤普通在途单；目标为 0 时先撤该品种上本策略挂着的 bracket 止损止盈
    （见 ``_cancel_bracket_exits_before_flatten``）。
    """
    if target_qty is None:
        raise ValueError("target requires a target quantity (目标持仓数量)")
    # 买入方向资金不足时是否缩量(回测与 paper): None 为不缩量(数量由调用方给定);
    # 按金额换算数量的入口缺省传 True。不是 buy() 的参数, 在这里取走。
    allow_auto_resize = kwargs.pop("allow_quantity_auto_resize", None)
    symbol = resolve_symbol(strategy, symbol)
    checked: Optional[Tuple[str, float, Optional[str]]] = None
    if target_qty == 0:
        if getattr(strategy, "_framework_pre_trade_checks", None):
            checked = _pre_check_flatten_before_cancelling_exits(
                strategy, symbol, price, round_to_lot, kwargs
            )
            if checked is not None and checked[2] is not None:
                # 平仓委托被检查拒掉: 不撤子单, 这笔委托整笔登记为拒单
                side, quantity, _ = checked
                with pre_trade_verdict(strategy, side, symbol, quantity, checked[2]):
                    return _submit_target_delta(
                        strategy,
                        symbol,
                        quantity if side == "buy" else -quantity,
                        price,
                        allow_auto_resize,
                        kwargs,
                    )
        _cancel_bracket_exits_before_flatten(strategy, symbol)
    # 目标仓位问的是"仓位最终会落在哪"，故按投影持仓（含全部在途单）算 delta。
    # 用结算仓会让同一 on_bar 内的连续调用按同一基准重复下单——例如先
    # close_position 再 order_target_percent，会在全平单之外再补一笔卖单造成
    # 超卖（与 #361 同源，均是"结算仓不含在途单"）。
    current_qty = _position_from_execution(strategy, symbol, "get_projected_position")
    if target_qty != 0:
        # 目标不为 0 时子单不撤: 它们只减仓, 是对持仓的保护而不是"将要卖出"的量,
        # 差额按不含它们的持仓算(持仓 100、子单各 100、目标 50 → 卖出 50)。
        ctx = getattr(strategy, "ctx", None)
        base_getter = getattr(ctx, "get_target_base_position", None)
        if callable(base_getter) and not get_execution_capabilities(strategy).get(
            "broker_live"
        ):
            current_qty = float(base_getter(symbol))
    target_effect = _normalize_position_effect(kwargs.get("position_effect"), "auto")
    target_closable = (
        _closable_position_for_rule(strategy, symbol) if target_qty != 0 else None
    )
    delta_qty = _round_target_delta(
        strategy,
        symbol,
        target_qty,
        target_qty - current_qty,
        round_to_lot,
        position_effect=target_effect,
        closable_quantity=target_closable,
    )
    if checked is None:
        return _submit_target_delta(
            strategy, symbol, delta_qty, price, allow_auto_resize, kwargs
        )
    # 这笔平仓委托在撤子单之前已经检查通过: 与当时预估的是同一笔时不再重复检查
    # (买卖或数量对不上时照常检查)。
    with pre_trade_verdict(strategy, checked[0], symbol, checked[1], None):
        return _submit_target_delta(
            strategy, symbol, delta_qty, price, allow_auto_resize, kwargs
        )


def _contract_multiplier(strategy: Any, symbol: str) -> float:
    """标的的合约乘数(未登记或非正时为 1): 市值 = 数量 × 价格 × 合约乘数."""
    snapshot = (getattr(strategy, "_instrument_snapshots", None) or {}).get(symbol)
    try:
        multiplier = float(getattr(snapshot, "multiplier", 1.0) or 1.0)
    except (TypeError, ValueError):
        return 1.0
    return multiplier if multiplier > 0 else 1.0


def order_target_value(
    strategy: Any,
    symbol: Optional[str] = None,
    target_value: Optional[float] = None,
    price: Optional[float] = None,
    **kwargs: Any,
) -> Optional[str]:
    """调整仓位到目标价值.

    Returns:
        本次调仓产生的订单 ID; 若无需交易或无法定价则返回 None.
    """
    if target_value is None:
        raise ValueError("order_target_value requires 'target_value' (目标持仓价值)")
    symbol = resolve_symbol(strategy, symbol)

    if price is not None:
        current_price = price
    else:
        current_price = strategy._last_prices.get(symbol, 0.0)

    if current_price == 0.0:
        if strategy.current_bar and strategy.current_bar.symbol == symbol:
            current_price = strategy.current_bar.close
        elif strategy.current_tick and strategy.current_tick.symbol == symbol:
            current_price = strategy.current_tick.price
        else:
            logger.warning(
                "Cannot determine price for %s, skipping order_target_value", symbol
            )
            return None

    # 目标价值是名义市值(数量 × 价格 × 合约乘数): 期货等乘数不为 1 的品种要除以乘数,
    # 否则下出的手数是目标的"乘数"倍。
    target_qty = target_value / (current_price * _contract_multiplier(strategy, symbol))
    # 数量是按参考价由金额换算出来的: 买入方向资金不足(安全垫、费用、成交价高于
    # 参考价)时缩到买得起的最大数量, 而不是整单被拒; 调用方显式传值时以其为准。
    kwargs.setdefault("allow_quantity_auto_resize", True)
    return _target_to_orders(strategy, symbol, target_qty, price, **kwargs)


def order_target_percent(
    strategy: Any,
    symbol: Optional[str] = None,
    target_percent: Optional[float] = None,
    price: Optional[float] = None,
    **kwargs: Any,
) -> Optional[str]:
    """调整仓位到目标百分比.

    Returns:
        本次调仓产生的订单 ID; 若无需交易则返回 None.
    """
    if target_percent is None:
        raise ValueError(
            "order_target_percent requires 'target_percent' (目标持仓比例)"
        )
    portfolio_value = strategy.execution.get_portfolio_value()
    target_value = portfolio_value * float(target_percent)
    return order_target_value(strategy, symbol, target_value, price, **kwargs)


def rebalance_weights(
    strategy: Any,
    target_weights: Dict[str, float],
    price_map: Optional[Dict[str, float]] = None,
    liquidate_unmentioned: bool = False,
    allow_leverage: bool = False,
    rebalance_tolerance: float = 0.0,
    **kwargs: Any,
) -> List[str]:
    """按多标的目标权重调仓.

    Returns:
        本次调仓产生的所有订单 ID 列表 (无交易时为空列表).
    """
    _require_execution_ready(strategy)
    if rebalance_tolerance < 0:
        raise ValueError("rebalance_tolerance must be >= 0")

    normalized_weights: Dict[str, float] = {}
    for symbol, weight in target_weights.items():
        if not symbol:
            raise ValueError("symbol in target_weights must be non-empty")
        normalized_weight = float(weight)
        if normalized_weight < 0:
            raise ValueError(f"target weight for {symbol} must be >= 0")
        normalized_weights[symbol] = normalized_weight

    total_weight = sum(normalized_weights.values())
    if not allow_leverage and total_weight > 1.0 + 1e-8:
        raise ValueError(
            f"sum of target_weights ({total_weight:.6f}) exceeds 1.0; "
            "set allow_leverage=True to permit this"
        )

    if liquidate_unmentioned:
        for symbol, qty in strategy.execution.get_positions().items():
            if float(qty) != 0.0 and symbol not in normalized_weights:
                normalized_weights[symbol] = 0.0

    if not normalized_weights:
        return []

    portfolio_value = strategy.execution.get_portfolio_value()
    abs_tolerance_value = abs(float(portfolio_value)) * float(rebalance_tolerance)
    planned: List[Tuple[str, float, float]] = []

    for symbol, weight in normalized_weights.items():
        target_value = float(portfolio_value) * float(weight)
        current_qty = float(strategy.execution.get_position(symbol))

        current_price = strategy._last_prices.get(symbol, 0.0)
        if current_price == 0.0:
            if strategy.current_bar and strategy.current_bar.symbol == symbol:
                current_price = strategy.current_bar.close
            elif strategy.current_tick and strategy.current_tick.symbol == symbol:
                current_price = strategy.current_tick.price

        current_value = (
            current_qty * float(current_price) * _contract_multiplier(strategy, symbol)
        )
        delta_value = target_value - current_value
        if abs(delta_value) <= abs_tolerance_value:
            continue
        planned.append((symbol, target_value, delta_value))

    if not planned:
        return []

    sell_legs = [item for item in planned if item[2] < 0]
    buy_legs = [item for item in planned if item[2] >= 0]

    order_ids: List[str] = []
    for symbol, target_value, _ in sorted(
        sell_legs,
        key=lambda item: (float(item[2]), str(item[0])),
    ):
        leg_price = price_map.get(symbol) if price_map else None
        oid = order_target_value(strategy, symbol, target_value, leg_price, **kwargs)
        if oid is not None:
            order_ids.append(oid)

    for symbol, target_value, _ in sorted(
        buy_legs,
        key=lambda item: (-float(item[2]), str(item[0])),
    ):
        leg_price = price_map.get(symbol) if price_map else None
        oid = order_target_value(strategy, symbol, target_value, leg_price, **kwargs)
        if oid is not None:
            order_ids.append(oid)

    return order_ids


def rebalance_positions(
    strategy: Any,
    target_positions: Dict[str, float],
    price_map: Optional[Dict[str, float]] = None,
    liquidate_unmentioned: bool = False,
    rebalance_tolerance: float = 0.0,
    allow_short: Optional[bool] = None,
    strict_short_capability: bool = True,
    missing_price_mode: str = "ignore",
    **kwargs: Any,
) -> List[str]:
    """按多标的目标持仓数量调仓，支持正负目标仓位.

    Returns:
        本次调仓产生的所有订单 ID 列表 (无交易时为空列表).
    """
    _require_execution_ready(strategy)
    if rebalance_tolerance < 0:
        raise ValueError("rebalance_tolerance must be >= 0")
    normalized_missing_price_mode = str(missing_price_mode).strip().lower()
    if normalized_missing_price_mode not in {"ignore", "skip", "fail"}:
        raise ValueError("missing_price_mode must be one of: ignore, skip, fail")

    normalized_targets: Dict[str, float] = {}
    for symbol, target_qty in target_positions.items():
        if not symbol:
            raise ValueError("symbol in target_positions must be non-empty")
        normalized_targets[str(symbol)] = float(target_qty)

    has_short_target = any(
        float(target_qty) < 0.0 for target_qty in normalized_targets.values()
    )
    plan: Dict[str, Any] = {
        "requested_targets": dict(normalized_targets),
        "liquidate_unmentioned": bool(liquidate_unmentioned),
        "rebalance_tolerance": float(rebalance_tolerance),
        "allow_short": allow_short,
        "strict_short_capability": bool(strict_short_capability),
        "missing_price_mode": normalized_missing_price_mode,
        "reduce_legs": [],
        "increase_legs": [],
        "skipped_legs": [],
        "submitted_legs": [],
    }
    setattr(strategy, "_last_target_positions_plan", plan)
    if has_short_target:
        capabilities = get_execution_capabilities(strategy)
        plan["execution_capabilities"] = dict(capabilities)
        inferred_allow_short = _supports_short_targets(strategy, capabilities)
        effective_allow_short = (
            inferred_allow_short if allow_short is None else bool(allow_short)
        )
        if not effective_allow_short:
            reject_reason = (
                "negative target positions require allow_short=True "
                "and a short-enabled execution environment"
            )
            plan["status"] = "rejected"
            plan["reject_reason"] = reject_reason
            raise ValueError(reject_reason)
        if strict_short_capability and not inferred_allow_short:
            broker_name = str(capabilities.get("broker_name", "")).strip()
            broker_hint = f" for broker '{broker_name}'" if broker_name else ""
            plan["status"] = "rejected"
            plan["reject_reason"] = (
                "current execution environment does not advertise short-sell support"
                f"{broker_hint}"
            )
            raise RuntimeError(
                "current execution environment does not advertise short-sell support"
                f"{broker_hint}"
            )

    if liquidate_unmentioned:
        for symbol, qty in strategy.execution.get_positions().items():
            if float(qty) != 0.0 and symbol not in normalized_targets:
                normalized_targets[str(symbol)] = 0.0

    if not normalized_targets:
        plan["status"] = "noop"
        return []

    reduce_legs: List[Tuple[str, float, float]] = []
    increase_legs: List[Tuple[str, float, float]] = []

    for symbol, target_qty in normalized_targets.items():
        current_qty = float(strategy.execution.get_position(symbol))
        delta_qty = float(target_qty) - current_qty
        if abs(delta_qty) <= float(rebalance_tolerance):
            continue
        is_reduction_or_reversal = current_qty != 0.0 and (
            float(target_qty) == 0.0
            or current_qty * float(target_qty) < 0.0
            or abs(float(target_qty)) < abs(current_qty)
        )
        if is_reduction_or_reversal:
            reduce_legs.append((symbol, target_qty, abs(delta_qty)))
        else:
            increase_legs.append((symbol, target_qty, abs(delta_qty)))

    plan["reduce_legs"] = [
        {
            "symbol": symbol,
            "target_quantity": float(target_qty),
            "delta_quantity": float(target_qty)
            - float(strategy.execution.get_position(symbol)),
            "phase": "reduce",
        }
        for symbol, target_qty, _ in reduce_legs
    ]
    plan["increase_legs"] = [
        {
            "symbol": symbol,
            "target_quantity": float(target_qty),
            "delta_quantity": float(target_qty)
            - float(strategy.execution.get_position(symbol)),
            "phase": "increase",
        }
        for symbol, target_qty, _ in increase_legs
    ]

    if not reduce_legs and not increase_legs:
        plan["status"] = "noop"
        return []

    order_ids: List[str] = []
    for symbol, target_qty, _ in sorted(
        reduce_legs,
        key=lambda item: (float(item[2]), str(item[0])),
        reverse=True,
    ):
        if price_map is not None and symbol not in price_map:
            if normalized_missing_price_mode == "skip":
                plan["skipped_legs"].append(
                    {
                        "symbol": symbol,
                        "target_quantity": float(target_qty),
                        "reason": "missing_price_map",
                        "phase": "reduce",
                    }
                )
                continue
            if normalized_missing_price_mode == "fail":
                missing_price_error = (
                    f"missing price_map entry for symbol '{symbol}' "
                    "in rebalance_positions"
                )
                plan["status"] = "rejected"
                plan["reject_reason"] = missing_price_error
                raise RuntimeError(missing_price_error)
        leg_price = price_map.get(symbol) if price_map else None
        oid = _target_to_orders(strategy, symbol, target_qty, leg_price, **kwargs)
        plan["submitted_legs"].append(
            {
                "symbol": symbol,
                "target_quantity": float(target_qty),
                "price": leg_price,
                "phase": "reduce",
                "order_id": oid,
            }
        )
        if oid is not None:
            order_ids.append(oid)

    for symbol, target_qty, _ in sorted(
        increase_legs,
        key=lambda item: (float(item[2]), str(item[0])),
        reverse=True,
    ):
        if price_map is not None and symbol not in price_map:
            if normalized_missing_price_mode == "skip":
                plan["skipped_legs"].append(
                    {
                        "symbol": symbol,
                        "target_quantity": float(target_qty),
                        "reason": "missing_price_map",
                        "phase": "increase",
                    }
                )
                continue
            if normalized_missing_price_mode == "fail":
                missing_price_error = (
                    f"missing price_map entry for symbol '{symbol}' "
                    "in rebalance_positions"
                )
                plan["status"] = "rejected"
                plan["reject_reason"] = missing_price_error
                raise RuntimeError(missing_price_error)
        leg_price = price_map.get(symbol) if price_map else None
        oid = _target_to_orders(strategy, symbol, target_qty, leg_price, **kwargs)
        plan["submitted_legs"].append(
            {
                "symbol": symbol,
                "target_quantity": float(target_qty),
                "price": leg_price,
                "phase": "increase",
                "order_id": oid,
            }
        )
        if oid is not None:
            order_ids.append(oid)
    plan["status"] = "submitted"
    return order_ids


def close_position(strategy: Any, symbol: Optional[str] = None) -> Optional[str]:
    """平掉当前持仓（全平，含 A 股零股；不按手数取整）.

    :return: 平仓单的订单号; 当前无持仓(无需交易)时返回 ``None``。返回类型与
        同层的 ``order_target*`` 对齐(它们共用 ``_target_to_orders``) —— 此前
        这里丢弃了返回值, 调用方拿不到 order id, 既查不了也撤不了。
    """
    symbol = resolve_symbol(strategy, symbol)
    return _target_to_orders(strategy, symbol=symbol, target_qty=0, round_to_lot=False)


def short(
    strategy: Any,
    symbol: Optional[str] = None,
    quantity: Optional[float] = None,
    price: Optional[float] = None,
    time_in_force: Optional[TimeInForce] = None,
    trigger_price: Optional[float] = None,
    tag: Optional[str] = None,
    fill_mode: Optional["FillMode"] = None,
    slippage: Optional[OrderSlippage] = None,
    commission: Optional[OrderCommission] = None,
    reduce_only: bool = False,
) -> Optional[OrderReceipt]:
    """卖出开空 (Short Sell).

    :return: 委托回执; 当 ``quantity`` 经 sizer 计算后不为正(没有单可下)时返回
        ``None``。返回类型与同层的 :func:`buy` / :func:`sell` 对齐 —— 此前这里
        丢弃了下层的返回值, 调用方拿不到 order id, 既查不了也撤不了。
    """
    _reject_legacy_fill_mode(fill_mode)
    submit_order_method = getattr(strategy, "submit_order", None)
    if callable(submit_order_method):
        return cast(
            OrderReceipt,
            submit_order_method(
                symbol=symbol,
                side="Sell",
                quantity=quantity,
                price=price,
                time_in_force=time_in_force,
                trigger_price=trigger_price,
                tag=tag,
                fill_mode=fill_mode,
                slippage=slippage,
                commission=commission,
                position_effect="open",
                reduce_only=reduce_only,
            ),
        )
    if strategy.ctx is None:
        raise RuntimeError("Context not ready")

    symbol = resolve_symbol(strategy, symbol)

    ref_price = price
    if ref_price is None:
        if strategy.current_bar:
            ref_price = strategy.current_bar.close
        elif strategy.current_tick:
            ref_price = strategy.current_tick.price
        else:
            ref_price = 0.0

    if quantity is None:
        quantity = _sim_sizer_quantity(strategy, symbol, ref_price)

    if quantity > 0:
        return _submit_sell_side(
            strategy=strategy,
            symbol=symbol,
            quantity=quantity,
            price=price,
            time_in_force=time_in_force,
            trigger_price=trigger_price,
            tag=tag,
            fill_mode=fill_mode,
            slippage=slippage,
            commission=commission,
            position_effect="open",
            reduce_only=reduce_only,
        )
    return None


def cover(
    strategy: Any,
    symbol: Optional[str] = None,
    quantity: Optional[float] = None,
    price: Optional[float] = None,
    time_in_force: Optional[TimeInForce] = None,
    trigger_price: Optional[float] = None,
    tag: Optional[str] = None,
    fill_mode: Optional["FillMode"] = None,
    slippage: Optional[OrderSlippage] = None,
    commission: Optional[OrderCommission] = None,
    reduce_only: bool = False,
) -> Optional[OrderReceipt]:
    """买入平空 (Buy to Cover).

    :return: 委托回执; 当前无空头持仓、或 ``quantity`` 不为正(没有单可下)时返回
        ``None``。返回类型与同层的 :func:`buy` / :func:`sell` 对齐 —— 此前这里
        丢弃了下层的返回值, 调用方拿不到 order id, 既查不了也撤不了。
    """
    _reject_legacy_fill_mode(fill_mode)
    submit_order_method = getattr(strategy, "submit_order", None)
    if callable(submit_order_method):
        return cast(
            OrderReceipt,
            submit_order_method(
                symbol=symbol,
                side="Buy",
                quantity=quantity,
                price=price,
                time_in_force=time_in_force,
                trigger_price=trigger_price,
                tag=tag,
                fill_mode=fill_mode,
                slippage=slippage,
                commission=commission,
                position_effect="close",
                reduce_only=reduce_only,
            ),
        )
    if strategy.ctx is None:
        raise RuntimeError("Context not ready")

    symbol = resolve_symbol(strategy, symbol)

    if quantity is None:
        pos = strategy.execution.get_position(symbol)
        if pos < 0:
            quantity = abs(pos)
        else:
            return None

    if quantity > 0:
        return _submit_buy_side(
            strategy=strategy,
            symbol=symbol,
            quantity=quantity,
            price=price,
            time_in_force=time_in_force,
            trigger_price=trigger_price,
            tag=tag,
            fill_mode=fill_mode,
            slippage=slippage,
            commission=commission,
            position_effect="close",
            reduce_only=reduce_only,
        )
    return None


def get_cash(strategy: Any) -> float:
    """获取现金（经执行后端）."""
    return float(strategy.execution.get_cash())


def get_buying_power(strategy: Any) -> float:
    """获取可用买入力（经执行后端）."""
    return float(strategy.execution.get_buying_power())


# --- SimExecution 后端原语（Task 1 引入；Task 3/4 让公共函数 delegate 到 execution）---
def _sim_get_position(strategy: Any, symbol: Optional[str] = None) -> float:
    ctx = _account_view(strategy)
    if ctx is None:
        return 0.0
    return float(ctx.get_position(resolve_symbol(strategy, symbol)))


def _sim_get_available_position(strategy: Any, symbol: Optional[str] = None) -> float:
    ctx = _account_view(strategy)
    if ctx is None:
        return 0.0
    return float(ctx.get_available_position(resolve_symbol(strategy, symbol)))


def _sim_get_closable_position(strategy: Any, symbol: Optional[str] = None) -> float:
    """可平持仓：结算仓 − 在途平仓/减仓单占用（auto 拆腿用，见 #361）."""
    ctx = _account_view(strategy)
    if ctx is None:
        return 0.0
    return float(ctx.get_closable_position(resolve_symbol(strategy, symbol)))


def _sim_get_projected_position(strategy: Any, symbol: Optional[str] = None) -> float:
    """投影持仓：结算仓 + 全部在途单效果（目标仓位算 delta 用）."""
    ctx = _account_view(strategy)
    if ctx is None:
        return 0.0
    return float(ctx.get_projected_position(resolve_symbol(strategy, symbol)))


def _sim_get_positions(strategy: Any) -> Dict[str, float]:
    ctx = _account_view(strategy)
    if ctx is None:
        raise RuntimeError("Context not ready")
    return cast(Dict[str, float], ctx.positions)


def _sim_get_position_detail(
    strategy: Any, symbol: Optional[str] = None
) -> PositionDetail:
    """回测持仓明细: 只有净持仓一边; 市值与浮动盈亏按最新价、合约乘数现算.

    今昨仓、冻结量、逐标的保证金回测没有, 留 ``None``。
    """
    resolved = resolve_symbol(strategy, symbol)
    ctx = _account_view(strategy)
    if ctx is None:
        return PositionDetail(symbol=resolved)
    quantity = float(ctx.get_position(resolved))
    available = float(ctx.get_available_position(resolved))
    if quantity == 0:
        return PositionDetail(symbol=resolved, available=available)

    entry = float(ctx.get_position_entry_price(resolved))
    avg_price = entry if entry else None
    last = (getattr(strategy, "_last_prices", None) or {}).get(resolved)
    snapshot = (getattr(strategy, "_instrument_snapshots", None) or {}).get(resolved)
    multiplier = float(getattr(snapshot, "multiplier", 1.0) or 1.0)
    market_value = unrealized = None
    if last is not None:
        market_value = quantity * float(last) * multiplier
        if avg_price is not None:
            unrealized = (float(last) - avg_price) * quantity * multiplier
    leg = PositionLeg(
        quantity=abs(quantity),
        available=abs(available),
        avg_price=avg_price,
        last_price=float(last) if last is not None else None,
        market_value=abs(market_value) if market_value is not None else None,
        unrealized_pnl=unrealized,
    )
    return PositionDetail(
        symbol=resolved,
        quantity=quantity,
        available=available,
        avg_price=avg_price,
        market_value=market_value,
        unrealized_pnl=unrealized,
        long=leg if quantity > 0 else PositionLeg(),
        short=leg if quantity < 0 else PositionLeg(),
    )


def get_position_detail(strategy: Any, symbol: Optional[str] = None) -> PositionDetail:
    """获取持仓明细（经执行后端）.

    自定义执行后端没有实现 ``get_position_detail`` 时, 用它的净持仓与可用持仓拼一个
    只有数量的明细, 不抛错。
    """
    execution = strategy.execution
    getter = getattr(execution, "get_position_detail", None)
    if callable(getter):
        return cast(PositionDetail, getter(symbol))
    resolved = resolve_symbol(strategy, symbol)
    quantity = float(execution.get_position(resolved))
    available = float(execution.get_available_position(resolved))
    leg = PositionLeg(quantity=abs(quantity), available=abs(available))
    return PositionDetail(
        symbol=resolved,
        quantity=quantity,
        available=available,
        long=leg if quantity > 0 else PositionLeg(),
        short=leg if quantity < 0 else PositionLeg(),
    )


def _sim_get_holding_bars(strategy: Any, symbol: Optional[str] = None) -> int:
    if strategy.ctx is None:
        return 0
    return int(strategy._hold_bars[resolve_symbol(strategy, symbol)])


def _sim_get_cash(strategy: Any) -> float:
    ctx = _account_view(strategy)
    if ctx is None:
        return 0.0
    return float(ctx.cash)


def _sim_get_buying_power(strategy: Any) -> float:
    ctx = _account_view(strategy)
    if ctx is None:
        return 0.0
    return float(ctx.buying_power)


def _sim_get_open_orders(strategy: Any, symbol: Optional[str] = None) -> List[Any]:
    """获取当前未完成的订单（_sim_ 原语，复制自 get_open_orders，逻辑一字不改）."""
    if strategy.ctx is None:
        return []

    canceled_order_ids = {
        str(order_id)
        for order_id in getattr(strategy.ctx, "canceled_order_ids", [])
        if order_id
    }
    pending_canceled_ids: Set[str] = getattr(
        strategy, "_pending_canceled_order_ids", set()
    )
    if not isinstance(pending_canceled_ids, set):
        pending_canceled_ids = set()
        setattr(strategy, "_pending_canceled_order_ids", pending_canceled_ids)
    canceled_order_ids.update(
        str(order_id) for order_id in pending_canceled_ids if order_id
    )

    orders = [
        o
        for o in strategy.ctx.active_orders
        if getattr(o, "id", "") not in canceled_order_ids
        if o.status
        in (OrderStatus.New, OrderStatus.Submitted, OrderStatus.PartiallyFilled)
    ]
    if symbol:
        return [o for o in orders if o.symbol == symbol]
    return orders


def _sim_get_portfolio_value(strategy: Any) -> float:
    """计算组合总价值（_sim_ 原语，复制自 get_portfolio_value，逻辑一字不改）."""
    ctx = _account_view(strategy)
    if ctx is None:
        return 0.0
    use_previous_snapshot = bool(
        getattr(strategy, "_framework_use_previous_account_snapshot", False)
    )
    ctx_equity = (
        getattr(ctx, "previous_account_equity", None)
        if use_previous_snapshot
        else getattr(ctx, "account_equity", None)
    )
    if isinstance(ctx_equity, (int, float)):
        return float(ctx_equity)
    engine = getattr(strategy, "_engine", None)
    get_metrics = getattr(engine, "get_account_metrics", None)
    if callable(get_metrics):
        equity, _, _, _, _, _ = get_metrics()
        return float(equity)

    total_value = float(ctx.cash)
    for sym, qty in ctx.positions.items():
        if qty == 0:
            continue

        price = strategy._last_prices.get(sym, 0.0)
        if price == 0.0:
            if strategy.current_bar and strategy.current_bar.symbol == sym:
                price = strategy.current_bar.close
            elif strategy.current_tick and strategy.current_tick.symbol == sym:
                price = strategy.current_tick.price

        total_value += float(qty) * price
    return total_value


def _sim_get_account(strategy: Any) -> AccountSnapshot:
    """获取账户资金详情快照（_sim_ 原语，复制自 get_account，逻辑一字不改）."""
    ctx = _account_view(strategy)
    if ctx is None:
        raise RuntimeError("Context not ready")

    use_previous_snapshot = bool(
        getattr(strategy, "_framework_use_previous_account_snapshot", False)
    )
    cash_source = (
        getattr(ctx, "previous_cash", ctx.cash) if use_previous_snapshot else ctx.cash
    )
    cash = float(cash_source)
    prefix = "previous_account_" if use_previous_snapshot else "account_"
    ctx_market_value = getattr(ctx, f"{prefix}market_value", None)
    ctx_notional_value = getattr(ctx, f"{prefix}notional_value", None)
    ctx_used_margin = getattr(ctx, f"{prefix}used_margin", None)
    ctx_unrealized_pnl = getattr(ctx, f"{prefix}unrealized_pnl", None)
    ctx_maintenance_ratio = getattr(ctx, f"{prefix}maintenance_ratio", None)
    ctx_equity = getattr(ctx, f"{prefix}equity", None)
    engine = getattr(strategy, "_engine", None)
    get_metrics = getattr(engine, "get_account_metrics", None)
    notional_value = (
        float(ctx_notional_value) if ctx_notional_value is not None else 0.0
    )
    unrealized_pnl = (
        float(ctx_unrealized_pnl) if ctx_unrealized_pnl is not None else 0.0
    )
    if isinstance(ctx_equity, (int, float)):
        equity = float(ctx_equity)
        market_value = (
            float(ctx_market_value)
            if isinstance(ctx_market_value, (int, float))
            else equity - cash
        )
        margin = (
            float(ctx_used_margin) if isinstance(ctx_used_margin, (int, float)) else 0.0
        )
        maintenance_ratio = (
            float(ctx_maintenance_ratio)
            if isinstance(ctx_maintenance_ratio, (int, float))
            else 0.0
        )
    elif callable(get_metrics):
        (
            equity,
            market_value,
            notional_value,
            margin,
            unrealized_pnl,
            maintenance_ratio,
        ) = get_metrics()
        equity = float(equity)
        market_value = float(market_value)
        margin = float(margin)
        maintenance_ratio = float(maintenance_ratio)
    else:
        equity = float(strategy.equity)
        market_value = float(equity - cash)
        margin = float(getattr(ctx, "account_used_margin", 0.0) or 0.0)
        maintenance_ratio = 0.0
    previous_details = (
        getattr(strategy, "_framework_previous_account_details", None)
        if use_previous_snapshot
        else None
    )
    # frozen_cash / short_market_value are authoritative Rust values on the
    # StrategyContext. On the previous-snapshot path they are read from the
    # framework cache (which was populated from those same Rust values one
    # period earlier); the Python re-implementations were removed.
    if isinstance(previous_details, dict):
        frozen_cash = float(previous_details.get("frozen_cash", 0.0))
        short_market_value = float(previous_details.get("short_market_value", 0.0))
    else:
        frozen_cash = float(getattr(ctx, "account_frozen_cash", 0.0))
        short_market_value = float(getattr(ctx, "account_short_market_value", 0.0))
    borrowed_cash = float(max(-cash, 0.0))
    if ctx_equity is None and not callable(get_metrics):
        denominator = market_value + short_market_value
        maintenance_ratio = float(equity / denominator) if denominator > 0.0 else 0.0
    account_mode = "margin" if _is_margin_account(strategy) else "cash"
    if isinstance(previous_details, dict):
        accrued_interest = float(previous_details.get("margin_accrued_interest", 0.0))
        daily_interest = float(previous_details.get("margin_daily_interest", 0.0))
    else:
        accrued_interest = float(getattr(ctx, "margin_accrued_interest", 0.0))
        daily_interest = float(getattr(ctx, "margin_daily_interest", 0.0))
    # 可用资金 = 总权益 - 持仓占用 - 挂单冻结, 即 equity == margin + frozen_cash +
    # available_cash。期货保证金账户下 cash 只是现金余额(开仓不扣保证金), 真正可用于
    # 新开仓的是它。
    available_cash = equity - margin - frozen_cash
    snapshot: AccountSnapshot = {
        "cash": cash,
        "equity": equity,
        "market_value": market_value,
        "notional_value": float(notional_value),
        "margin": margin,
        "frozen_cash": frozen_cash,
        "available_cash": available_cash,
        "unrealized_pnl": float(unrealized_pnl),
        "borrowed_cash": borrowed_cash,
        "short_market_value": float(short_market_value),
        "maintenance_ratio": maintenance_ratio,
        "account_mode": account_mode,
        "accrued_interest": accrued_interest,
        "daily_interest": daily_interest,
        # 回测与模拟盘由 AKQuant 撮合, 没有柜台账号
        "account_id": "",
    }
    return snapshot


def _sim_capabilities(strategy: Any) -> Dict[str, Any]:
    risk_config = getattr(getattr(strategy, "ctx", None), "risk_config", None)
    account_mode = str(getattr(risk_config, "account_mode", "cash")).strip().lower()
    supports_short_sell = bool(getattr(risk_config, "enable_short_sell", False))
    return {
        "broker_live": False,
        "client_order_id": False,
        "order_type": True,
        "time_in_force_str": False,
        "position_effect": True,
        "reduce_only": True,
        "position_details": False,
        "account_mode": account_mode,
        "supports_short_sell": supports_short_sell,
        "broker_extra_fields": [],
    }


def _remember_pending_cancel(strategy: Any, order_id: str) -> None:
    """记录撤单意图, 按 FIFO 淘汰(同订单账本的成交去重).

    ``ctx.canceled_order_ids`` 只是当拍增量, 该集合负责让撤单意图跨拍生效;
    paper 模式走 SimExecution 且可长跑, 因此必须有上限。
    """
    pending: Set[str] = getattr(strategy, "_pending_canceled_order_ids", set())
    if not isinstance(pending, set):
        pending = set()
        setattr(strategy, "_pending_canceled_order_ids", pending)
    order_ids = getattr(strategy, "_pending_canceled_order_id_queue", None)
    if not isinstance(order_ids, deque):
        order_ids = deque()
        setattr(strategy, "_pending_canceled_order_id_queue", order_ids)

    if order_id not in pending:
        pending.add(order_id)
        order_ids.append(order_id)

    raw_limit = getattr(strategy, "pending_cancel_cache_size", 50000)
    try:
        limit = max(1, int(raw_limit))
    except (TypeError, ValueError):
        limit = 50000
    while len(order_ids) > limit:
        oldest = order_ids.popleft()
        pending.discard(oldest)


def _sim_cancel_order(strategy: Any, order_id: str) -> None:
    """取消指定订单（_sim_ 原语）.

    撤单意图记到 ``_pending_canceled_order_ids`` 后即透传引擎。不再尝试直接改写
    ``ctx.active_orders`` 里的 ``status``: 该字段是 Rust 侧 ``Vec<Order>`` 经
    ``#[pyo3(get)]`` 暴露的, 每次访问都克隆出新的 Python 包装对象, 写入不落回引擎
    (下次读到的仍是撤单前状态)。状态呈现由 get_order / get_open_orders 按撤单意图
    集合裁定。
    """
    if strategy.ctx:
        _remember_pending_cancel(strategy, order_id)
        strategy.ctx.cancel_order(order_id)


def _sim_submit_order(
    strategy: Any,
    symbol: Optional[str] = None,
    side: str = "Buy",
    quantity: Optional[float] = None,
    price: Optional[float] = None,
    time_in_force: Optional[TimeInForce | str] = None,
    trigger_price: Optional[float] = None,
    tag: Optional[str] = None,
    client_order_id: Optional[str] = None,
    order_type: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
    broker_options: Optional[Dict[str, Any]] = None,
    trail_offset: Optional[float] = None,
    trail_reference_price: Optional[float] = None,
    fill_mode: Optional["FillMode"] = None,
    slippage: Optional[OrderSlippage] = None,
    commission: Optional[OrderCommission] = None,
    position_effect: Union[PositionEffect, str, None] = None,
    reduce_only: bool = False,
    asset_type: str = "stock",
) -> OrderReceipt:
    """统一下单接口（_sim_ 原语，复制自 submit_order:755-845，逻辑一字不改）."""
    _reject_legacy_fill_mode(fill_mode)
    capabilities = get_execution_capabilities(strategy)
    if client_order_id and not bool(capabilities.get("client_order_id", False)):
        raise RuntimeError("client_order_id is not supported in current execution mode")
    if extra:
        raise RuntimeError(
            "extra broker fields require broker_live mode "
            "(not available in simulated/backtest execution)"
        )
    if normalize_asset_type(asset_type) != "stock":
        raise RuntimeError(
            "non-stock asset_type requires broker_live mode "
            "(not available in simulated/backtest execution)"
        )
    order_type_key, order_type_enum = _parse_order_type(order_type)
    if time_in_force is not None and not isinstance(time_in_force, TimeInForce):
        raise RuntimeError(
            "time_in_force string is not supported in current execution mode"
        )
    if order_type_key in {"stoptrail", "stoptraillimit"}:
        if trail_offset is None or trail_offset <= 0:
            raise RuntimeError("trail_offset must be > 0 for trailing orders")
    if order_type_key == "stoptraillimit" and price is None:
        raise RuntimeError("price must be provided for StopTrailLimit order")
    if order_type_key in {"stoptrail", "stoptraillimit"} and order_type_enum is None:
        raise RuntimeError("trailing order requires runtime with StopTrail support")

    side_text = side.strip().lower()
    normalized_position_effect = _normalize_position_effect(position_effect, "auto")
    if side_text == "buy":
        order_ids = _submit_buy_side_orders(
            strategy=strategy,
            symbol=symbol,
            quantity=quantity,
            price=price,
            time_in_force=time_in_force,
            trigger_price=trigger_price,
            tag=tag,
            order_type=order_type_enum,
            trail_offset=trail_offset,
            trail_reference_price=trail_reference_price,
            fill_mode=fill_mode,
            slippage=slippage,
            commission=commission,
            position_effect=normalized_position_effect,
            reduce_only=reduce_only,
        )
        _record_broker_options(strategy, order_ids, broker_options)
        return _orders_to_receipt(order_ids, position_effect=normalized_position_effect)
    if side_text == "sell":
        order_ids = _submit_sell_side_orders(
            strategy=strategy,
            symbol=symbol,
            quantity=quantity,
            price=price,
            time_in_force=time_in_force,
            trigger_price=trigger_price,
            tag=tag,
            order_type=order_type_enum,
            trail_offset=trail_offset,
            trail_reference_price=trail_reference_price,
            fill_mode=fill_mode,
            slippage=slippage,
            commission=commission,
            position_effect=normalized_position_effect,
            reduce_only=reduce_only,
        )
        _record_broker_options(strategy, order_ids, broker_options)
        return _orders_to_receipt(order_ids, position_effect=normalized_position_effect)
    raise ValueError(f"Unsupported side: {side}")
