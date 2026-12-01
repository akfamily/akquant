"""下单前检查: ``run_backtest(pre_trade_checks=)`` / ``run_live(pre_trade_checks=)``.

一条检查是一个可调用对象 ``check(order, strategy)``: 返回 ``None`` 放行, 返回字符串
拒单(字符串即原因)。检查在数量已经定出(sizer、可用持仓)、还没有拆成开平腿的
那一刻执行, 回测、模拟盘与实盘柜台三条路径都经 :func:`evaluate_pre_trade_checks`。

框架把本次运行的检查列表写在策略实例的 ``_framework_pre_trade_checks`` 上(每次
运行都写, 不入存档); 没有检查时是空元组, 下单路径只多一次属性读取。
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional, Sequence, Tuple

from .log import get_logger

logger = get_logger("pre_trade")

_ORDER_TYPE_NAMES = {
    "market": "market",
    "limit": "limit",
    "stop": "stop_market",
    "stopmarket": "stop_market",
    "stop_market": "stop_market",
    "stoplimit": "stop_limit",
    "stop_limit": "stop_limit",
    "stoptrail": "stop_trail",
    "stop_trail": "stop_trail",
    "stoptraillimit": "stop_trail_limit",
    "stop_trail_limit": "stop_trail_limit",
}


@dataclass(frozen=True)
class PreTradeOrder:
    """下单前检查看到的一笔委托(只读).

    是策略提交的那一笔逻辑委托: 一笔会拆成平仓加开仓两条腿的反手单在这里仍是
    一笔, ``quantity`` 是整笔数量。检查不能修改委托, 只能放行或拒绝。

    :param symbol: 标的代码
    :param side: ``"buy"`` 或 ``"sell"``
    :param quantity: 已定出的数量(正数)。下单时没给数量的: 买入是 sizer 算出的值;
        卖出在回测与模拟盘取当前持仓, 实盘柜台取可用持仓
    :param price: 下单时给出的限价; 没给(市价单、不带限价的止损单)为 ``None``
    :param reference_price: 参考价: 给了限价即 ``price``, 否则取该标的最新价;
        还没有收到过行情时为 ``None``
    :param order_type: ``"market"`` / ``"limit"`` / ``"stop_market"`` /
        ``"stop_limit"`` / ``"stop_trail"`` / ``"stop_trail_limit"``
    :param position_effect: ``"auto"`` / ``"open"`` / ``"close"`` /
        ``"close_today"`` / ``"close_yesterday"``
    :param reduce_only: 是否只减仓
    :param tag: 订单标签(未给时为空字符串)
    :param owner_strategy_id: 下单策略的 id(单策略为 ``"_default"`` 或显式传入的
        ``strategy_id``, 多槽位为各自的槽位 id)
    """

    symbol: str
    side: str
    quantity: float
    price: Optional[float]
    reference_price: Optional[float]
    order_type: str
    position_effect: str
    reduce_only: bool
    tag: str
    owner_strategy_id: str


#: 一条下单前检查: ``check(order, strategy) -> Optional[str]``
PreTradeCheck = Callable[[PreTradeOrder, Any], Optional[str]]

# 框架内部在同一线程里向下单路径传话用(不经任何下单接口的参数, 策略代码传不进来):
# - exempt: 框架代为提交的下一笔委托不经过检查(bracket 止损止盈子单、本地止损单
#   触发后的转报);
# - verdict: 这笔委托已经检查过, 下单路径直接采用给定的结论(平仓前先检查、通过后
#   才撤保护单的场合)。
_handoff = threading.local()


@contextmanager
def exempt_next_order_from_pre_trade_checks() -> Iterator[None]:
    """在此上下文里由本线程提交的下一笔委托不经过下单前检查(只免一笔).

    下单路径一进来就取走这个标记, 所以这笔委托在处理过程中同步触发的策略回调
    (例如拒单回调)里再下的单照常检查。
    """
    _handoff.exempt = True
    try:
        yield
    finally:
        _handoff.exempt = False


def take_pre_trade_exemption() -> bool:
    """取走"下一笔委托免检"的标记(有则返回 ``True`` 并清除)."""
    if getattr(_handoff, "exempt", False):
        _handoff.exempt = False
        return True
    return False


@contextmanager
def pre_trade_verdict(
    strategy: Any, side: str, symbol: str, quantity: float, reason: Optional[str]
) -> Iterator[None]:
    """在此上下文里, 该策略这一笔(买卖、标的、数量都相同的)委托直接采用给定结论.

    :param reason: 已得出的检查结论: ``None`` 为放行, 字符串为拒单原因
    """
    _handoff.verdict = (strategy, side, symbol, float(quantity), reason)
    try:
        yield
    finally:
        _handoff.verdict = None


def take_pre_trade_verdict(
    strategy: Any, side: str, symbol: str, quantity: float
) -> Tuple[bool, Optional[str]]:
    """取走与这笔委托对得上的已有结论: 返回 ``(是否对上, 拒单原因或 None)``.

    对不上(不同策略、买卖、标的或数量)时结论原样留着, 这笔委托照常检查。
    """
    verdict = getattr(_handoff, "verdict", None)
    if verdict is None:
        return False, None
    owner, v_side, v_symbol, v_quantity, reason = verdict
    if (
        owner is strategy
        and v_side == side
        and v_symbol == symbol
        and v_quantity == float(quantity)
    ):
        _handoff.verdict = None
        return True, reason
    return False, None


def validate_pre_trade_checks(checks: Any) -> Tuple[PreTradeCheck, ...]:
    """校验运行入口收到的 ``pre_trade_checks``, 返回元组(不传或空为空元组).

    :param checks: 可调用对象的序列, 或 ``None``
    :raises TypeError: 不是序列, 或其中某个元素不可调用(写明第几个)
    """
    if checks is None:
        return ()
    if isinstance(checks, (str, bytes)) or callable(checks):
        raise TypeError(
            "pre_trade_checks 须为可调用对象的序列(只有一条检查时也用列表包起来), "
            f"收到 {type(checks).__name__}"
        )
    try:
        items = tuple(checks)
    except TypeError:
        raise TypeError(
            f"pre_trade_checks 须为可调用对象的序列, 收到 {type(checks).__name__}"
        ) from None
    for index, check in enumerate(items):
        if not callable(check):
            raise TypeError(
                f"pre_trade_checks 的第 {index + 1} 个元素不可调用: {check!r}"
            )
    return items


def pre_trade_check_name(check: Any) -> str:
    """检查的名字(写进拒单原因与日志): 函数取函数名, 其余取类名."""
    name = getattr(check, "__name__", None)
    if isinstance(name, str) and name:
        return name
    wrapped = getattr(check, "func", None)  # functools.partial
    name = getattr(wrapped, "__name__", None)
    if isinstance(name, str) and name:
        return name
    return type(check).__name__


def normalize_pre_trade_order_type(
    order_type: Any, price: Optional[float], trigger_price: Optional[float]
) -> str:
    """把各路径上的委托类型(字符串、枚举或未指定)归成 ``PreTradeOrder.order_type``.

    未指定时与引擎同口径按 ``price`` / ``trigger_price`` 是否给出推断。
    """
    if isinstance(order_type, tuple):
        order_type = order_type[-1] if order_type else None
    if order_type is None:
        if trigger_price is not None:
            return "stop_limit" if price is not None else "stop_market"
        return "limit" if price is not None else "market"
    key = str(order_type).split(".")[-1].strip().lower()
    return _ORDER_TYPE_NAMES.get(key, key)


def run_pre_trade_checks(
    strategy: Any,
    order: PreTradeOrder,
    checks: Sequence[PreTradeCheck],
    *,
    raise_on_error: bool,
) -> Optional[str]:
    """按顺序执行检查, 返回第一条拒单的原因; 全部放行返回 ``None``.

    拒单原因的格式是 ``"<检查名>: <检查返回的原因>"``。

    检查抛异常、或返回值不是 ``None`` / 字符串:

    - ``raise_on_error=True`` (回测): 抛出(异常原样抛出, 返回值类型不对抛
      ``TypeError``), 回测终止;
    - ``raise_on_error=False`` (模拟盘、实盘): 记日志并按拒单处理, 原因写明是哪条
      检查出错 —— 检查失效时不放行。

    :param strategy: 下单的策略实例, 原样交给检查
    :param order: 本笔委托
    :param checks: 检查列表
    :param raise_on_error: 检查出错时是否抛出
    """
    for check in checks:
        name = pre_trade_check_name(check)
        try:
            result = check(order, strategy)
        except Exception as exc:
            if raise_on_error:
                raise
            logger.error(
                "下单前检查 %s 抛出异常, 本笔委托按拒单处理: %s %s %s",
                name,
                order.side,
                order.quantity,
                order.symbol,
                exc_info=True,
            )
            return f"{name}: 检查出错 ({type(exc).__name__}: {exc})"
        if result is None:
            continue
        if isinstance(result, str):
            return f"{name}: {result.strip() or '未给出原因'}"
        problem = f"返回值须为 None 或 str, 收到 {type(result).__name__}"
        if raise_on_error:
            raise TypeError(f"下单前检查 {name} 的{problem}")
        logger.error(
            "下单前检查 %s 的%s, 本笔委托按拒单处理: %s %s %s",
            name,
            problem,
            order.side,
            order.quantity,
            order.symbol,
        )
        return f"{name}: 检查出错 ({problem})"
    return None


def evaluate_pre_trade_checks(
    strategy: Any,
    checks: Sequence[PreTradeCheck],
    *,
    symbol: str,
    side: str,
    quantity: float,
    price: Optional[float],
    trigger_price: Optional[float],
    order_type: Any,
    position_effect: str,
    reduce_only: bool,
    tag: Optional[str],
    raise_on_error: bool,
) -> Optional[str]:
    """由下单路径调用: 组出 :class:`PreTradeOrder` 并执行检查, 返回拒单原因或 ``None``.

    参数是下单路径上已经解析好的值(标的已定、数量为正)。
    """
    normalized_type = normalize_pre_trade_order_type(order_type, price, trigger_price)
    limit_price = None if price is None else float(price)
    reference_price = limit_price
    if reference_price is None:
        last_prices = getattr(strategy, "_last_prices", None) or {}
        try:
            last = float(last_prices.get(symbol) or 0.0)
        except (TypeError, ValueError):
            last = 0.0
        reference_price = last if last > 0 else None
    order = PreTradeOrder(
        symbol=str(symbol),
        side=str(getattr(side, "name", side)).split(".")[-1].strip().lower(),
        quantity=float(quantity),
        price=limit_price,
        reference_price=reference_price,
        order_type=normalized_type,
        position_effect=str(position_effect or "auto").strip().lower(),
        reduce_only=bool(reduce_only),
        tag=str(tag or ""),
        owner_strategy_id=str(
            getattr(strategy, "_owner_strategy_id", None) or "_default"
        ),
    )
    return run_pre_trade_checks(strategy, order, checks, raise_on_error=raise_on_error)
