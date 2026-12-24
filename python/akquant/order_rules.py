"""申报数量规则: 最低买入量与递增单位分离, 以及 A 股分板块预设.

规则按 ``resolve_rule(symbol, timestamp)`` 协议解析, 返回 :class:`InstrumentRule`.
回测通过 ``market_rules=MarketRulesConfig(rule_tables=(CNStockRules(),))``
按证券代码套用交易所竞价买入数量约束, 并写入标的的 ``min_quantity`` /
``quantity_step`` (下单取整与撮合校验共用); 也接受实现了 ``resolve_rule`` 的
自定义规则对象。未启用时保持旧的 ``lot_size`` 整除行为。
``CNStockBoardRules`` / ``resolve_board_rules`` 仅保留给实盘旧路径，已废弃。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from decimal import ROUND_FLOOR, Decimal, InvalidOperation
from typing import Any, Callable, Mapping, Optional, Tuple, Union, cast

from .rules.config import MarketRulesConfig
from .rules.market import infer_board
from .rules.models import InstrumentRule, TradeState
from .rules.price_limits import derive_price_limits
from .rules.state import resolve_trade_state, trade_state_reject_reason

__all__ = [
    "InstrumentRule",
    "TradeState",
    # deprecated: 仅保留给实盘旧路径，Task 9 迁移完成后删除
    "CNStockBoardRules",
    "resolve_board_rules",
    "MarketRulesResolver",
    "resolve_trade_state",
    "trade_state_reject_reason",
    "derive_price_limits",
    "normalize_order_side",
    "normalize_position_effect",
    "quantity_rule_violation",
    "quantity_rule_from_snapshot",
    "resolve_legal_quantity",
]

_VALID_ORDER_SIDES = ("buy", "sell")
_VALID_POSITION_EFFECTS = ("auto", "open", "close", "close_today", "close_yesterday")


def quantity_rule_from_snapshot(
    snapshot: Any, *, lot_size: float
) -> Optional[Tuple[float, float]]:
    """从标的快照解析 ``(min_quantity, quantity_step)``.

    两个字段都未设置时返回 ``None``(保持旧的 ``lot_size`` 整除行为); 只设置
    其中一个时, 另一个回落到 ``lot_size``. 回测与实盘预检共用这一处解析.
    """
    if snapshot is None:
        return None
    min_raw = getattr(snapshot, "min_quantity", None)
    step_raw = getattr(snapshot, "quantity_step", None)
    if min_raw is None and step_raw is None:
        return None
    lot = float(lot_size or 1.0)
    min_q = float(min_raw) if min_raw is not None else lot
    step = float(step_raw) if step_raw is not None else lot
    return (min_q if min_q > 0 else lot), (step if step > 0 else lot)


def _to_decimal(value: Optional[Union[float, Decimal]]) -> Optional[Decimal]:
    """把浮点数量转成十进制; 非法值返回 ``None``."""
    if value is None:
        return None
    try:
        decimal_value = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    if not decimal_value.is_finite():
        return None
    return decimal_value


def normalize_order_side(side: Any) -> str:
    """把买卖方向归一为规范小写 ``"buy"`` / ``"sell"``.

    兼容 ``"Buy"`` / ``"Sell"``、``OrderSide`` 枚举; 其他值抛 ``ValueError``,
    不再把未知方向静默当成买入.
    """
    if isinstance(side, str):
        value = side.strip().lower()
    else:
        value = str(side).split(".")[-1].strip().lower()
    if value not in _VALID_ORDER_SIDES:
        raise ValueError(f"side must be one of {_VALID_ORDER_SIDES}, got {side!r}")
    return value


def normalize_position_effect(position_effect: Any) -> str:
    """把仓位效应归一为规范小写; ``None`` 视为 ``"auto"``."""
    if position_effect is None:
        return "auto"
    if isinstance(position_effect, str):
        value = position_effect.strip().lower()
    else:
        value = str(position_effect).split(".")[-1].strip().lower()
    if value not in _VALID_POSITION_EFFECTS:
        raise ValueError(
            f"position_effect must be one of {_VALID_POSITION_EFFECTS}, "
            f"got {position_effect!r}"
        )
    return value


def _quantity_bounds(
    rule: InstrumentRule,
    side: str,
    position_effect: str,
    fallback: Optional[Decimal],
) -> Tuple[Optional[Decimal], Optional[Decimal], bool]:
    """解析生效的最低量、步长与是否适用零股豁免(返回 ``(min_q, step, allow)``)."""
    # 买入与显式开仓卖单走严格口径; 减仓卖出按 sell_odd_lot_exempt 决定是否豁免
    opening = side == "buy" or position_effect == "open"
    if opening:
        min_q = _to_decimal(rule.min_quantity) or fallback
        step = _to_decimal(rule.quantity_step) or fallback
        return min_q, step, False
    allow = bool(rule.sell_odd_lot_exempt)
    min_q = None if allow else (_to_decimal(rule.min_quantity) or fallback)
    step = _to_decimal(rule.quantity_step)
    if min_q is not None and step is None:
        step = min_q
    return min_q, step, allow


def _odd_lot_close_allowed(
    step: Optional[Decimal], qty: Decimal, closable: Optional[float]
) -> bool:
    """卖出零股余额是否合法: 剩余持仓为 0 或整手.

    仅适用于整数股与整数步长; 可平持仓未知(``None`` / 非法值)时交给柜台裁决,
    不在这里拦截.
    """
    if step is None or step <= Decimal(1) or step != step.to_integral_value():
        return False
    if qty <= 0 or qty != qty.to_integral_value():
        return False
    if closable is None:
        return True
    position = _to_decimal(closable)
    if position is None:
        return True
    return qty <= position and (position - qty) % step == 0


def quantity_rule_violation(
    rule: InstrumentRule,
    side: str,
    quantity: float,
    *,
    lot_size: Optional[float] = None,
    closable_quantity: Optional[float] = None,
    position_effect: str = "auto",
) -> Optional[str]:
    """检查一笔委托是否违反数量规则, 违反时返回拒单原因(含 ``quantity rule``).

    买入与显式开仓卖单: 数量不得小于 ``min_quantity``, 且 ``(数量 - min_quantity)``
    须为 ``quantity_step`` 的整数倍. 减仓卖出(``auto`` / ``close`` 等): 默认豁免
    最低数量; 已知可平持仓时, 可一次卖出全部零股, 使剩余持仓为零或整手.
    未设置的字段回落到 ``lot_size``; 两者都拿不到时不做校验.

    :param rule: 数量规则.
    :param side: ``"buy"`` 或 ``"sell"`` (兼容 ``"Buy"`` / ``"Sell"`` 与枚举).
    :param quantity: 委托数量(正数).
    :param lot_size: 缺省回落用的最小交易单位.
    :param closable_quantity: 可平持仓(扣除在途减仓单); ``None`` 表示未知, 零股
        卖单交给柜台裁决.
    :param position_effect: ``"auto"`` / ``"open"`` / ``"close"`` 等仓位效应.
    :return: 拒单原因; 合法时为 ``None``.
    """
    normalized_side = normalize_order_side(side)
    effect = normalize_position_effect(position_effect)
    qty = _to_decimal(quantity)
    if qty is None:
        return f"Order quantity {quantity} violates quantity rule: invalid quantity"
    fallback = _to_decimal(lot_size) if lot_size is not None else None
    min_q, step, allow = _quantity_bounds(rule, normalized_side, effect, fallback)
    if min_q is not None and qty < min_q:
        return (
            f"Order quantity {quantity} violates quantity rule: "
            f"below minimum quantity {min_q:f}"
        )
    if step is not None and step > 0:
        base = min_q if min_q is not None else Decimal(0)
        remainder = (qty - base) % step
        if remainder != 0:
            if allow and _odd_lot_close_allowed(step, qty, closable_quantity):
                return None
            return (
                f"Order quantity {quantity} violates quantity rule: "
                f"not aligned to quantity step {step:f} "
                f"from minimum quantity {base:f}"
            )
    return None


@dataclass(frozen=True)
class CNStockBoardRules:
    """A 股分板块竞价买入数量预设（已废弃，改用 ``CNStockRules``）.

    沪深主板、创业板 100 股起、步长 100; 科创板(688/689) 200 股起、步长 1;
    北交所(920 及旧 4/8 开头代码) 100 股起、步长 1. ``overrides`` 可按完整代码
    覆盖单个标的.

    ``state_provider`` 可选, 由下游按交易日注入交易状态表:
    ``state_provider(symbol, timestamp) -> TradeState | None``(``timestamp`` 为
    下单时的行情时间, 回测为当根 bar 时间, 无则 ``None``). 框架不内置历史 ST /
    停复牌数据. 非严格模式(默认)下提供者返回 ``None`` 视为无约束; ``strict=True``
    时提供者返回 ``None`` 视为不可交易.
    """

    overrides: Mapping[str, InstrumentRule] = field(default_factory=dict)
    state_provider: Optional[Callable[[str, Any], Optional[TradeState]]] = None
    strict: bool = False

    def resolve_trade_state(
        self, symbol: str, timestamp: Any = None
    ) -> Optional[TradeState]:
        """按交易日解析交易状态; 未配置提供者返回 ``None``."""
        if self.state_provider is None:
            if self.strict:
                return TradeState(
                    tradeable=False, reason="trade state provider is not configured"
                )
            return None
        state = self.state_provider(symbol, timestamp)
        if state is not None and not isinstance(state, TradeState):
            raise TypeError(
                "state_provider must return TradeState or None, got "
                f"{type(state).__name__}"
            )
        if state is None and self.strict:
            return TradeState(
                tradeable=False, reason="trade state unavailable for this trading day"
            )
        return state

    def resolve_rule(
        self, symbol: str, timestamp: Any = None
    ) -> Optional[InstrumentRule]:
        """按证券代码与交易时间解析行情数量规则与当日交易状态."""
        override = self.overrides.get(symbol)
        if override is not None:
            base = override
        else:
            board = infer_board(symbol, "CN")
            if board is None:
                return None
            if board == "star":
                base = InstrumentRule(min_quantity=200, quantity_step=1)
            elif board == "bse":
                base = InstrumentRule(min_quantity=100, quantity_step=1)
            else:
                base = InstrumentRule(min_quantity=100, quantity_step=100)
        if base.trade_state is not None or (
            self.state_provider is None and not self.strict
        ):
            return base
        state = self.resolve_trade_state(symbol, timestamp)
        if state is None:
            return base
        return replace(base, trade_state=state)


# 已废弃：保留给实盘/续跑旧路径，Task 9 迁移完成后删除。
_BUILTIN_BOARD_RULES = {
    "cn_stock": CNStockBoardRules,
}


def resolve_board_rules(board_rules: Any) -> Any:
    """把 ``board_rules`` 入参归一成规则对象, 未传返回 ``None``（已废弃）.

    :param board_rules: ``None`` / 内置预设名字符串 / 实现了 ``resolve_rule`` 的对象.
    :raises ValueError: 未知的预设名或不满足协议的对象.
    """
    if board_rules is None:
        return None
    if isinstance(board_rules, str):
        key = board_rules.strip().lower()
        factory = _BUILTIN_BOARD_RULES.get(key)
        if factory is None:
            available = ", ".join(sorted(_BUILTIN_BOARD_RULES))
            raise ValueError(
                f"Unsupported board_rules: {board_rules!r}; available: {available}"
            )
        return factory()
    resolver = getattr(board_rules, "resolve_rule", None)
    if not callable(resolver):
        raise ValueError(
            "board_rules must be a preset name or an object with resolve_rule(symbol, "
            f"timestamp), got {type(board_rules).__name__}"
        )
    return board_rules


class MarketRulesResolver:
    """组合 ``MarketRulesConfig`` 的每日状态与数量规则表."""

    def __init__(self, market_rules: MarketRulesConfig) -> None:
        """保存运行级市场规则配置."""
        self.market_rules = market_rules

    def resolve_trade_state(
        self, symbol: str, timestamp: Any = None
    ) -> Optional[TradeState]:
        """按提供者与规则表顺序解析当日交易状态."""
        provider = self.market_rules.state_provider
        if provider is not None:
            state = cast(Optional[TradeState], provider(symbol, timestamp))
            if state is not None and not isinstance(state, TradeState):
                raise TypeError(
                    "state_provider must return TradeState or None, got "
                    f"{type(state).__name__}"
                )
            if state is None and self.market_rules.state_provider_strict:
                return TradeState(
                    tradeable=False,
                    reason="trade state unavailable for this trading day",
                )
            return state
        for table in self.market_rules.rule_tables:
            state_fn = getattr(table, "resolve_trade_state", None)
            if callable(state_fn):
                state = cast(Optional[TradeState], state_fn(symbol, timestamp))
                if state is not None:
                    return state
        for table in self.market_rules.rule_tables:
            rule_fn = getattr(table, "resolve_rule", None)
            if callable(rule_fn):
                candidate = cast(Optional[InstrumentRule], rule_fn(symbol, timestamp))
                state = cast(
                    Optional[TradeState],
                    getattr(candidate, "trade_state", None),
                )
                if state is not None:
                    return state
        if self.market_rules.state_provider_strict:
            return TradeState(
                tradeable=False, reason="trade state provider is not configured"
            )
        return None

    def resolve_rule(
        self, symbol: str, timestamp: Any = None
    ) -> Optional[InstrumentRule]:
        """解析数量规则并合并当日交易状态; 均无结果时返回 ``None``."""
        quantity: Optional[InstrumentRule] = None
        for table in self.market_rules.rule_tables:
            rule_fn = getattr(table, "resolve_rule", None)
            if callable(rule_fn):
                candidate = rule_fn(symbol, timestamp)
                if candidate is not None:
                    quantity = candidate
                    break
        if quantity is not None and quantity.trade_state is not None:
            return quantity
        state = self.resolve_trade_state(symbol, timestamp)
        if quantity is None and state is None:
            return None
        if quantity is None:
            quantity = InstrumentRule()
        if state is None:
            return quantity
        return replace(quantity, trade_state=state)


def resolve_legal_quantity(
    rule: InstrumentRule,
    side: str,
    desired: float,
    *,
    lot_size: Optional[float] = None,
    closable_quantity: Optional[float] = None,
    position_effect: str = "auto",
) -> float:
    """返回不超过 ``desired`` 的最大合法数量(无合法数量时返回 0).

    与 :func:`quantity_rule_violation` 共用同一判定: 数量本身就是合法零股卖出时
    原样返回, 否则按最低量 / 步长向下取整.
    """
    normalized_side = normalize_order_side(side)
    effect = normalize_position_effect(position_effect)
    qty = _to_decimal(desired)
    if qty is None or qty <= 0:
        return 0.0
    fallback = _to_decimal(lot_size) if lot_size is not None else None
    min_q, step, allow = _quantity_bounds(rule, normalized_side, effect, fallback)
    if step is not None and step <= 0:
        step = None
    if min_q is not None and qty < min_q:
        return 0.0
    if step is None:
        return float(qty)
    base = min_q if min_q is not None else Decimal(0)
    if (qty - base) % step == 0:
        return float(qty)
    if allow and _odd_lot_close_allowed(step, qty, closable_quantity):
        return float(qty)
    steps = ((qty - base) / step).to_integral_value(rounding=ROUND_FLOOR)
    if steps <= 0:
        return float(base) if base > 0 and qty >= base else 0.0
    return float(base + steps * step)
