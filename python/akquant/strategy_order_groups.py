"""OCO / Bracket 订单组的登记、推进与撤组实现.

从 :class:`akquant.strategy.Strategy` 抽出的订单组方法；``Strategy`` 上的同名方法
保留原签名与文档字符串并委托到这里，外部（含测试）对 ``Strategy`` 私有方法的调用
保持不变。
"""

from typing import Any, Optional, Union, cast

from .akquant import TimeInForce
from .execution.receipt import OrderReceipt
from .pre_trade import exempt_next_order_from_pre_trade_checks


def _engine_oco_group_key(strategy: Any, group_key: str) -> str:
    """引擎 OCO 组表里的组号: 多策略槽位下加上所属策略, 形如 ``<槽位>:<组号>``."""
    owner = str(getattr(strategy, "_owner_strategy_id", "") or "").strip()
    if not owner or owner == "_default":
        return group_key
    return f"{owner}:{group_key}"


def place_oco(
    strategy: Any,
    first_order_id: Union[str, OrderReceipt],
    second_order_id: Union[str, OrderReceipt],
    group_id: Optional[str] = None,
) -> str:
    """
    创建 OCO 订单组.

    当组内任一订单成交时，自动撤销另一订单。

    Args:
        first_order_id: 订单 ID，接受 str | OrderReceipt
            （传 OrderReceipt 时取 .primary）
        second_order_id: 同上
    """
    # first_order_id/second_order_id 现可能是 buy()/sell() 返回的 OrderReceipt
    # （回测拆腿产生多个 id 时）；取其 .primary（首腿 broker_order_id）落地为
    # 引擎/OCO 簿实际使用的单一订单号字符串。
    first = str(getattr(first_order_id, "primary", first_order_id)).strip()
    second = str(getattr(second_order_id, "primary", second_order_id)).strip()
    if not first or not second:
        raise ValueError("OCO order ids cannot be empty")
    if first == second:
        raise ValueError("OCO order ids must be different")

    with strategy._order_group_lock:
        if group_id is None or not str(group_id).strip():
            strategy._order_group_seq += 1
            group_id = f"oco-{strategy._order_group_seq}"
        group_key = str(group_id).strip()
        # 组号 → 组内订单号, 供回测下 cancel_group 按组撤单: 组关系登记在引擎
        # 里时 Python 侧的 _oco_groups 是空的, 拿组号查不到成员。
        strategy._order_group_members[group_key] = (first, second)

        engine = getattr(strategy, "_engine", None)
        register_oco = getattr(engine, "register_oco_group", None)
        if callable(register_oco):
            # 引擎里所有策略槽位共用一张 OCO 组表, 组号按槽位各自计数(每个槽位
            # 第一组都叫 oco-1), 用户也可能给两个槽位传同一个组号: 登记时带上
            # 所属策略, 不同槽位的同名组才是不同的组(不互相覆盖、不误撤对方
            # 的单、在途量不合并)。单策略(所属为空或 _default)照旧用原组号。
            # 返回值与 cancel_group 用的仍是原组号。
            engine_key = strategy._engine_oco_group_key(group_key)
            # 引擎在回调返回后才登记: 先让本回调里的持仓投影按一组计算, 否则
            # 紧接着的 close_position / order_target* 会把两张单各算一次。
            note_oco = getattr(getattr(strategy, "ctx", None), "note_oco_group", None)
            if callable(note_oco):
                note_oco(first, second)
            try:
                register_oco(engine_key, first, second)
                strategy._use_engine_oco = True
                return group_key
            except Exception:
                strategy._pending_engine_oco_groups.append((engine_key, first, second))
                strategy._use_engine_oco = True
                return group_key

        strategy._detach_oco_order(first)
        strategy._detach_oco_order(second)

        strategy._oco_groups[group_key] = {first, second}
        strategy._oco_order_to_group[first] = group_key
        strategy._oco_order_to_group[second] = group_key
        return group_key


def place_bracket(
    strategy: Any,
    symbol: str,
    quantity: float,
    entry_price: Optional[float] = None,
    stop_trigger_price: Optional[float] = None,
    take_profit_price: Optional[float] = None,
    time_in_force: Optional[TimeInForce] = None,
    entry_tag: Optional[str] = None,
    stop_tag: Optional[str] = None,
    take_profit_tag: Optional[str] = None,
) -> str:
    """
    创建 Bracket 订单.

    先提交进场单，待进场成交后自动挂出止损/止盈，并绑定 OCO。
    """
    if quantity <= 0:
        raise ValueError("quantity must be > 0")
    if stop_trigger_price is None and take_profit_price is None:
        raise ValueError("stop_trigger_price or take_profit_price must be provided")

    entry_receipt = strategy.buy(
        symbol=symbol,
        quantity=quantity,
        price=entry_price,
        time_in_force=time_in_force,
        tag=entry_tag,
    )
    if not entry_receipt:
        raise RuntimeError("failed to submit bracket entry order")
    # strategy.buy() 现返回 OrderReceipt（回测拆腿产生多个 id 时）；取其
    # .primary（首腿 broker_order_id）落地为下方引擎登记/挂起字典使用的
    # 单一订单号字符串，与 trade.order_id（Rust 侧始终为 str）保持可比对。
    entry_order_id: str = str(getattr(entry_receipt, "primary", entry_receipt))

    # strategy.buy(入场单) 在锁外提交; 仅 bracket 记账/引擎登记在锁内(与协调器互斥).
    with strategy._order_group_lock:
        engine = getattr(strategy, "_engine", None)
        register_bracket = getattr(engine, "register_bracket_plan", None)
        if callable(register_bracket):
            try:
                register_bracket(
                    entry_order_id,
                    stop_trigger_price,
                    take_profit_price,
                    time_in_force,
                    stop_tag,
                    take_profit_tag,
                )
                strategy._use_engine_bracket = True
                return entry_order_id
            except Exception:
                strategy._pending_engine_bracket_plans.append(
                    (
                        entry_order_id,
                        stop_trigger_price,
                        take_profit_price,
                        time_in_force,
                        stop_tag,
                        take_profit_tag,
                    )
                )
                strategy._use_engine_bracket = True
                return entry_order_id

        strategy._pending_brackets[entry_order_id] = {
            "symbol": symbol,
            "quantity": float(quantity),
            "stop_trigger_price": stop_trigger_price,
            "take_profit_price": take_profit_price,
            "time_in_force": time_in_force,
            "stop_tag": stop_tag,
            "take_profit_tag": take_profit_tag,
        }
        return entry_order_id


def _process_order_groups(strategy: Any, trade: Any) -> None:
    """成交回报到达后推进挂起的 bracket 子单与 OCO 组（持锁调用）."""
    with strategy._order_group_lock:
        strategy._process_pending_bracket(trade)
        strategy._process_oco_trade(trade)


def _process_pending_bracket(strategy: Any, trade: Any) -> None:
    """进场单成交后挂出 bracket 的止损/止盈子单并绑定 OCO."""
    if strategy._use_engine_bracket:
        return
    order_id = str(getattr(trade, "order_id", "") or "")
    if not order_id:
        return

    bracket = strategy._pending_brackets.pop(order_id, None)
    if bracket is None:
        return

    trade_symbol = getattr(trade, "symbol", None)
    symbol = str(trade_symbol) if trade_symbol else str(bracket["symbol"])

    trade_qty = getattr(trade, "quantity", None)
    if trade_qty is None:
        quantity = float(bracket["quantity"])
    else:
        quantity = float(trade_qty)

    stop_order_id = ""
    take_order_id = ""
    stop_trigger_price = bracket["stop_trigger_price"]
    take_profit_price = bracket["take_profit_price"]
    time_in_force = cast(Optional[TimeInForce], bracket["time_in_force"])

    # 止损止盈子单由框架代为提交, 不经过下单前检查(与引擎生成子单的回测一致);
    # 进场单在 place_bracket 里已经检查过。
    if stop_trigger_price is not None:
        # strategy.sell() 现返回 OrderReceipt；取其 .primary 落地为下方 place_oco
        # 使用的单一订单号字符串（与 place_bracket 的规整方式一致）。
        with exempt_next_order_from_pre_trade_checks():
            stop_receipt = strategy.sell(
                symbol=symbol,
                quantity=quantity,
                trigger_price=float(stop_trigger_price),
                time_in_force=time_in_force,
                tag=cast(Optional[str], bracket["stop_tag"]),
            )
        stop_order_id = str(getattr(stop_receipt, "primary", stop_receipt))

    if take_profit_price is not None:
        with exempt_next_order_from_pre_trade_checks():
            take_receipt = strategy.sell(
                symbol=symbol,
                quantity=quantity,
                price=float(take_profit_price),
                time_in_force=time_in_force,
                tag=cast(Optional[str], bracket["take_profit_tag"]),
            )
        take_order_id = str(getattr(take_receipt, "primary", take_receipt))

    if stop_order_id and take_order_id:
        strategy.place_oco(stop_order_id, take_order_id)


def _process_oco_trade(strategy: Any, trade: Any) -> None:
    """OCO 组内一腿成交后撤销同组其余订单."""
    if strategy._use_engine_oco:
        return
    order_id = str(getattr(trade, "order_id", "") or "")
    if not order_id:
        return

    group_id = strategy._oco_order_to_group.get(order_id)
    if not group_id:
        return

    group_orders = strategy._oco_groups.get(group_id, set())
    peer_orders = [oid for oid in group_orders if oid != order_id]
    for peer_order_id in peer_orders:
        strategy.cancel_order(peer_order_id)

    strategy._remove_oco_group(group_id)


def _detach_oco_order(strategy: Any, order_id: str) -> None:
    """把订单从旧 OCO 组中摘除；组内不足两单时解散该组."""
    old_group = strategy._oco_order_to_group.get(order_id)
    if not old_group:
        return
    group_orders = strategy._oco_groups.get(old_group)
    if group_orders is not None:
        group_orders.discard(order_id)
        if len(group_orders) <= 1:
            strategy._remove_oco_group(old_group)
    strategy._oco_order_to_group.pop(order_id, None)


def _remove_oco_group(strategy: Any, group_id: str) -> None:
    """解散一个 OCO 组并清掉成员到组的反向索引."""
    group_orders = strategy._oco_groups.pop(group_id, set())
    for oid in group_orders:
        strategy._oco_order_to_group.pop(oid, None)
