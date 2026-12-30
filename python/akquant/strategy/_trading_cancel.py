"""交易 API 撤单.

从 ``strategy/trading_api.py`` 拆出: 单笔/组/全部撤单、撤单 ID 解析、
已撤订单 ID 上限记录与 SimExecution 撤单原语。
"""

from collections import deque
from typing import TYPE_CHECKING, Any, Optional, Set

from ..akquant import (
    Order,
)

if TYPE_CHECKING:
    pass
from ..execution.receipt import OrderReceipt
from ..log import get_logger

logger = get_logger("trading")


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
