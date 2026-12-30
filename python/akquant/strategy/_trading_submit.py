"""交易 API 下单.

从 ``strategy/trading_api.py`` 拆出: ``buy`` / ``sell`` / ``short`` / ``cover`` /
``submit_order`` 及买卖腿提交、预检拒单与 SimExecution 下单原语。
"""

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union, cast

from ..akquant import (
    PositionEffect,
    TimeInForce,
)

if TYPE_CHECKING:
    from ..backtest.fill_mode import FillMode
from ..execution.asset_type import normalize_asset_type
from ..execution.receipt import OrderReceipt
from ..log import get_logger
from ..pre_trade import (
    evaluate_pre_trade_checks,
    take_pre_trade_exemption,
    take_pre_trade_verdict,
)
from ._trading_account import (
    _record_broker_options,
    get_execution_capabilities,
    resolve_symbol,
)
from ._trading_common import (
    OrderCommission,
    OrderSlippage,
    _fill_mode_to_dict,
    _normalize_order_commission,
    _normalize_order_fill_policy,
    _normalize_order_slippage,
    _normalize_position_effect,
    _orders_to_receipt,
    _parse_order_type,
    _position_effect_enum,
    _position_from_execution,
    _reject_legacy_fill_mode,
    _resolve_auto_position_effect_legs,
    _resolve_effective_order_commission,
    _resolve_effective_order_fill_policy,
    _resolve_effective_order_slippage,
)
from ._trading_sizer import (
    _sim_sizer_quantity,
    _trade_state_reject_reason,
    quantity_rule_reject_reason,
)

logger = get_logger("trading")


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


def submit_order(strategy: Any, **kwargs: Any) -> OrderReceipt:
    """统一下单接口（经执行后端）."""
    if getattr(strategy, "_forming_bar_active", False):
        raise RuntimeError(
            "on_forming_bar 里不能下单: 这个回调每收到一帧未收盘 K 线就执行一次, "
            "订单会被重复提交; 需要交易请把逻辑放到 on_bar 里"
        )
    return cast(OrderReceipt, strategy.execution.submit_order(**kwargs))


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
