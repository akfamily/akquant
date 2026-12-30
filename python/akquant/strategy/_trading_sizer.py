"""交易 API 数量规则与仓位计算.

从 ``strategy/trading_api.py`` 拆出: 手数解析、数量规则校验与拒单原因、
sizer 调用与单位成本估算、最大可买数量计算。
"""

import functools
import inspect
import math
from typing import TYPE_CHECKING, Any, Optional, Tuple

if TYPE_CHECKING:
    pass
from ..log import get_logger
from ..order_rules import (
    InstrumentRule,
    normalize_order_side,
    normalize_position_effect,
    quantity_rule_from_snapshot,
    quantity_rule_violation,
    resolve_legal_quantity,
    resolve_trade_state,
    trade_state_reject_reason,
)
from ._trading_account import _sim_get_account
from ._trading_common import _contract_multiplier

logger = get_logger("trading")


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
