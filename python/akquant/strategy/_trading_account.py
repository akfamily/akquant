"""交易 API 账户与持仓读取.

从 ``strategy/trading_api.py`` 拆出: 策略侧 ``get_*`` 读数、账户视图与执行
能力查询, 以及 SimExecution 后端的持仓/账户读取原语。
"""

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Union, cast

from ..akquant import (
    OrderStatus,
)

if TYPE_CHECKING:
    pass
from ..execution.base import AccountSnapshot, PositionDetail, PositionLeg
from ..log import get_logger

logger = get_logger("trading")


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


def get_execution_capabilities(strategy: Any) -> Dict[str, Any]:
    """获取当前执行环境能力描述（经执行后端）."""
    execution = getattr(strategy, "execution", None)
    if execution is not None:
        return cast(Dict[str, Any], execution.capabilities())
    return _sim_capabilities(strategy)


def list_broker_extensions(strategy: Any) -> tuple[str, ...]:
    """返回当前券商网关声明的扩展名（经执行后端；回测/paper 为空）."""
    execution = getattr(strategy, "execution", None)
    if execution is not None:
        return tuple(execution.list_broker_extensions())
    return ()


def get_broker_extension(strategy: Any, name: str) -> Any:
    """按名取券商专有服务对象（仅 broker_live 可用，经执行后端）."""
    execution = getattr(strategy, "execution", None)
    if execution is not None:
        return execution.get_broker_extension(name)
    raise RuntimeError(f"券商扩展 {name!r} 仅在 broker_live 下可用；当前为模拟执行")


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
    resolved = resolve_symbol(strategy, symbol)
    bookkeeping = getattr(strategy, "_bookkeeping", None)
    if bookkeeping is not None:
        return int(bookkeeping.holding_bars(resolved))
    # 测试里的假策略对象只有普通 dict 属性, 没有簿记对象。
    return int(strategy._hold_bars[resolved])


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
    if engine is not None:
        equity, _, _, _, _, _ = engine.get_account_metrics()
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
    get_metrics = engine.get_account_metrics if engine is not None else None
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
