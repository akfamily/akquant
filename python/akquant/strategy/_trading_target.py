"""交易 API 目标仓位与调仓.

从 ``strategy/trading_api.py`` 拆出: ``order_target`` / ``order_target_value`` /
``order_target_percent`` / ``rebalance_weights`` / ``rebalance_positions`` /
``close_position`` 及目标差额换算与 Bracket 出场腿处理。
"""

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from ..akquant import (
    OrderRole,
)

if TYPE_CHECKING:
    pass
from ..log import get_logger
from ..order_rules import (
    resolve_legal_quantity,
)
from ..pre_trade import (
    pre_trade_verdict,
)
from ._trading_account import (
    _supports_short_targets,
    get_execution_capabilities,
    resolve_symbol,
)
from ._trading_common import (
    _contract_multiplier,
    _normalize_position_effect,
    _parse_order_type,
    _position_from_execution,
)
from ._trading_sizer import (
    _closable_position_for_rule,
    _instrument_rule_for_snapshot,
    _resolve_lot_size,
    _snapshot_lot_size,
    resolve_quantity_rule,
)
from ._trading_submit import _sim_pre_trade_reject_reason, buy, sell

logger = get_logger("trading")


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
