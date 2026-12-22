"""申报数量规则: 最低买入量与递增单位分离, 以及 A 股分板块预设.

规则按 ``resolve_rule(symbol, timestamp)`` 协议解析, 返回 :class:`InstrumentRule`.
``run_backtest(board_rules="cn_stock")`` 时按证券代码套用交易所竞价买入数量约束,
并写入标的的 ``min_quantity`` / ``quantity_step`` (下单取整与撮合校验共用);
也接受实现了 ``resolve_rule`` 的自定义规则对象。未启用时保持旧的 ``lot_size``
整除行为。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple, Union, cast

__all__ = [
    "InstrumentRule",
    "TradeState",
    "CNStockBoardRules",
    "resolve_board_rules",
    "resolve_trade_state",
    "trade_state_reject_reason",
    "derive_price_limits",
    "quantity_rule_violation",
    "quantity_rule_from_snapshot",
]


@dataclass(frozen=True)
class TradeState:
    """标的在某个交易日的交易状态(由数据侧按日提供).

    :param tradeable: ``False`` 表示当日停牌, 不可新申报.
    :param price_limit_mode: 涨跌幅规则标记(如 ``"main"`` / ``"st"`` / ``"star"``),
        仅作记录, 框架不据此拦截.
    :param price_limit_pct: 当日涨跌幅限制比例(小数, 如 ``0.10``; 也接受
        ``Decimal``), 仅作记录.
    :param board: 板块标记(如 ``"main"`` / ``"star"`` / ``"bse"``).
    :param reason: 不可交易时的说明(写入拒单原因).
    """

    tradeable: bool = True
    price_limit_mode: Optional[str] = None
    price_limit_pct: Optional[Union[float, Decimal]] = None
    board: Optional[str] = None
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        """校验涨跌幅比例必须为正数."""
        if self.price_limit_pct is not None and float(self.price_limit_pct) <= 0:
            raise ValueError(f"price_limit_pct must be > 0, got {self.price_limit_pct}")


@dataclass(frozen=True)
class InstrumentRule:
    """标的的数量规则.

    :param min_quantity: 单笔委托最小数量(买入侧生效); ``None`` 表示未设置.
    :param quantity_step: 数量递增单位(可为小数); ``None`` 表示未设置.
    :param sell_odd_lot_exempt: 卖出是否豁免最低数量约束(默认豁免, 剩余零股可一次性
        卖出).
    :param trade_state: 该标的当日的交易状态; ``None`` 表示无状态约束.
    """

    min_quantity: Optional[float] = None
    quantity_step: Optional[float] = None
    sell_odd_lot_exempt: bool = True
    trade_state: Optional[TradeState] = None

    def __post_init__(self) -> None:
        """校验数量字段必须为正数."""
        for name in ("min_quantity", "quantity_step"):
            value = getattr(self, name)
            if value is not None and float(value) <= 0:
                raise ValueError(f"{name} must be > 0, got {value}")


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


def quantity_rule_violation(
    rule: InstrumentRule,
    side: str,
    quantity: float,
    *,
    lot_size: Optional[float] = None,
    position_quantity: Optional[float] = None,
) -> Optional[str]:
    """检查一笔委托是否违反数量规则, 违反时返回拒单原因(含 ``quantity rule``).

    买入: 数量不得小于 ``min_quantity``, 且 ``(数量 - min_quantity)`` 须为
    ``quantity_step`` 的整数倍. 卖出: 默认豁免最低数量(零股一次性卖出), 只检查
    递增单位. 已知可平持仓时, 可一次卖出全部零股, 使剩余持仓为零或整手.
    未设置的字段回落到 ``lot_size``; 两者都拿不到时不做校验.

    :param rule: 数量规则.
    :param side: ``"buy"`` 或 ``"sell"``.
    :param quantity: 委托数量(正数).
    :param position_quantity: 可平多头持仓, 未提供时仍严格检查步长.
    :param lot_size: 缺省回落用的最小交易单位.
    :return: 拒单原因; 合法时为 ``None``.
    """
    qty = _to_decimal(quantity)
    if qty is None:
        return f"Order quantity {quantity} violates quantity rule: invalid quantity"
    fallback = _to_decimal(lot_size) if lot_size is not None else None
    if side == "sell":
        # 卖出不施加最低买入量; 剩余零股可一次性卖出, 只在显式设置步长时校验递增单位
        if rule.sell_odd_lot_exempt:
            min_q = None
        else:
            min_q = _to_decimal(rule.min_quantity) or fallback
        step = _to_decimal(rule.quantity_step)
    else:
        min_q = _to_decimal(rule.min_quantity) or fallback
        step = _to_decimal(rule.quantity_step) or fallback
    if min_q is not None and qty < min_q:
        return (
            f"Order quantity {quantity} violates quantity rule: "
            f"below minimum quantity {min_q:f}"
        )
    if step is not None and step > 0:
        base = min_q if min_q is not None else Decimal(0)
        remainder = (qty - base) % step
        if remainder != 0:
            # 仅对整数股一次卖完零股余额的情形豁免, 不放宽小数单位的精度限制.
            if (
                side == "sell"
                and rule.sell_odd_lot_exempt
                and step > 1
                and step == step.to_integral_value()
                and qty > 0
                and qty == qty.to_integral_value()
            ):
                position = _to_decimal(position_quantity)
                if (
                    position is not None
                    and qty <= position
                    and (position - qty) % step == 0
                ):
                    return None
            return (
                f"Order quantity {quantity} violates quantity rule: "
                f"not aligned to quantity step {step:f} "
                f"from minimum quantity {base:f}"
            )
    return None


@dataclass(frozen=True)
class CNStockBoardRules:
    """A 股分板块竞价买入数量预设.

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

    def resolve_rule(self, symbol: str, timestamp: Any = None) -> InstrumentRule:
        """按证券代码与交易时间解析行情数量规则与当日交易状态."""
        override = self.overrides.get(symbol)
        if override is not None:
            base = override
        else:
            code = str(symbol).split(".")[0].strip()
            if code.startswith(("688", "689")):
                base = InstrumentRule(min_quantity=200, quantity_step=1)
            elif code.startswith("920") or (
                len(code) == 6 and code[0] in ("4", "8") and code.isdigit()
            ):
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
        return InstrumentRule(
            min_quantity=base.min_quantity,
            quantity_step=base.quantity_step,
            sell_odd_lot_exempt=base.sell_odd_lot_exempt,
            trade_state=state,
        )


_BUILTIN_BOARD_RULES = {
    "cn_stock": CNStockBoardRules,
}


def resolve_trade_state(
    resolver: Any, symbol: str, timestamp: Any = None
) -> Optional[TradeState]:
    """从规则对象解析某标的在 ``timestamp`` 的交易状态; 无规则或无约束返回 ``None``.

    优先调用 ``resolve_trade_state``; 只实现 ``resolve_rule`` 的自定义规则对象
    则读取返回值的 ``trade_state`` 属性.
    """
    if resolver is None:
        return None
    state_fn = getattr(resolver, "resolve_trade_state", None)
    if callable(state_fn):
        return cast(Optional[TradeState], state_fn(symbol, timestamp))
    rule = resolver.resolve_rule(symbol, timestamp)
    return cast(Optional[TradeState], getattr(rule, "trade_state", None))


def trade_state_reject_reason(state: Optional[TradeState]) -> Optional[str]:
    """交易状态不可交易时返回拒单原因(含 ``trade state``), 否则返回 ``None``."""
    if state is None or state.tradeable:
        return None
    detail = f": {state.reason}" if state.reason else ""
    return f"Order rejected by trade state: trading halted{detail}"


def resolve_board_rules(board_rules: Any) -> Any:
    """把 ``board_rules`` 入参归一成规则对象, 未传返回 ``None``.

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


def round_quantity_to_rule(
    quantity: float,
    min_quantity: Optional[float],
    quantity_step: Optional[float],
    *,
    side: str = "buy",
    sell_odd_lot_exempt: bool = True,
) -> float:
    """把数量向下取整到规则允许的最大合法值(不足最低量时返回 0).

    口径与 :func:`quantity_rule_violation` 一致: 买入合法数量为
    ``min + k * step``; 卖出在豁免最低量时按 ``step`` 向下取整.
    """
    qty = _to_decimal(quantity)
    if qty is None or qty <= 0:
        return 0.0
    min_q = _to_decimal(min_quantity)
    step = _to_decimal(quantity_step)
    if step is not None and step <= 0:
        step = None
    if side == "sell" and sell_odd_lot_exempt:
        min_q = None
    if min_q is not None and step is None:
        step = min_q
    if step is None:
        return float(qty) if min_q is None else 0.0
    if min_q is not None:
        if qty < min_q:
            return 0.0
        steps = ((qty - min_q) / step).to_integral_value(rounding=ROUND_FLOOR)
        return float(min_q + steps * step)
    steps = (qty / step).to_integral_value(rounding=ROUND_FLOOR)
    return float(steps * step)


def _round_to_tick(value: Decimal, tick_size: Decimal) -> Decimal:
    """按最小变动价位四舍五入(ROUND_HALF_UP, 与交易所涨跌停价取整口径一致)."""
    return (value / tick_size).quantize(
        Decimal("1"), rounding=ROUND_HALF_UP
    ) * tick_size


def derive_price_limits(
    closes: Sequence[Optional[float]],
    timestamps: Sequence[Any],
    resolver: Any,
    symbol: str,
    *,
    tick_size: float = 0.01,
) -> Tuple[list[Optional[float]], list[Optional[float]]]:
    """按前收盘价与当日 ``TradeState.price_limit_pct`` 推导每行涨跌停价.

    口径: ``limit_up = round(prev_close * (1 + pct))``,
    ``limit_down = round(prev_close * (1 - pct))``, 按 ``tick_size`` 四舍五入.
    第 0 行没有前收盘价, 或当日状态缺失 / 未给出 ``price_limit_pct``, 或前收盘价
    无效时, 对应涨跌停价为 ``None``(撮合层对缺失的一侧放行).

    :param closes: 与 ``timestamps`` 等长的收盘价序列(按时间升序).
    :param timestamps: 每行的行情时间, 原样传给 ``resolve_trade_state``.
    :param resolver: 规则对象(``resolve_trade_state`` 或 ``resolve_rule`` 协议).
    :param symbol: 标的代码.
    :param tick_size: 最小变动价位, 必须为正数.
    :return: ``(limit_up, limit_down)`` 两个与输入等长的列表.
    """
    tick = _to_decimal(tick_size)
    if tick is None or tick <= 0:
        raise ValueError(f"tick_size must be > 0, got {tick_size}")
    count = len(closes)
    limit_up: list[Optional[float]] = [None] * count
    limit_down: list[Optional[float]] = [None] * count
    for index in range(1, count):
        prev_raw = closes[index - 1]
        if prev_raw is None:
            continue
        prev_close = _to_decimal(prev_raw)
        if prev_close is None or prev_close <= 0:
            continue
        state = resolve_trade_state(resolver, symbol, timestamps[index])
        if state is None or state.price_limit_pct is None:
            continue
        pct = _to_decimal(state.price_limit_pct)
        if pct is None or pct <= 0:
            continue
        one = Decimal(1)
        limit_up[index] = float(_round_to_tick(prev_close * (one + pct), tick))
        limit_down[index] = float(_round_to_tick(prev_close * (one - pct), tick))
    return limit_up, limit_down
