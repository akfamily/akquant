from decimal import Decimal
from typing import Any, Callable, Optional, cast

from ..akquant import OrderStatus, check_strategy_limits
from ..log import build_log_extra, get_logger
from ..order_rules import resolve_trade_state, trade_state_reject_reason
from ..pre_trade import evaluate_pre_trade_checks, take_pre_trade_exemption
from ..utils.price import round_to_tick
from .broker_event_adapter import StrategyOrder
from .broker_models import (
    BrokerCapability,
    UnifiedOrderRequest,
    normalize_asset_type,
    validate_broker_extra,
    validate_execution_semantics,
)
from .broker_strategy_api import _resolve_symbol
from .order_audit import record_reject, record_submit, record_submit_unknown
from .order_errors import classify_gateway_error, is_definite_reject
from .order_receipt import OrderLeg, OrderReceipt

logger = get_logger("gateway.live")

# 这几类资产回测/paper 撮合侧真的会做 tick 校验: `execution/stock.rs`
# (STOCK/FUND) 与 `execution/futures.rs`(FUTURES) 都对非 tick 倍数的限价单
# 拒单。`execution/option.rs` 根本不做 tick 校验, 且 `Instrument` 对 Option
# 的缺省 tick 是 0.0001 而 SSE/SZSE ETF 期权实际还分档, crypto/forex 同样
# 没有可信缺省——对这些资产做本地 tick 校验只会误拒回测能成交的单, 且没有
# 软开关可关, 干脆跳过, 交给柜台自己校验。
#
# 注意: `InstrumentSnapshot.asset_type`(`strategy.get_instrument()` 的返回值)
# 是纯 Python dataclass 字段, 类型是大写字符串字面量("STOCK"/"FUND"/
# "OPTION"/"FUTURES", 见 strategy.py::InstrumentAssetTypeName), 并不是
# `Instrument`(Rust pyclass) 构造参数用的 `akquant.AssetType` 枚举——两者是
# 不同的类型, 拿枚举成员去比对字符串永远不相等, 会让这里的校验对谁都不生效。
_TICK_VALIDATED_ASSET_TYPES = frozenset({"STOCK", "FUND", "FUTURES"})

# `is_multiple` 判定容差, 必须与 Rust `execution::validation::is_multiple`
# (src/execution/validation.rs) 逐字一致——见下方 `_is_multiple` 的说明。
_TICK_TOLERANCE = Decimal("0.000001")


def _is_multiple(value: Decimal, step: Decimal) -> bool:
    """判断 ``value`` 是否为 ``step`` 的整数倍, 与 Rust `is_multiple` 同口径.

    两侧校验的是同一个用户输入(Python float 价格), 若判定规则有一丝出入,
    同一笔委托就会出现"回测过、实盘拒"或反之的分裂。这里刻意不用精确取模:
    委托价在 Rust 侧经 `extract_decimal`(`Decimal::from_f64_retain`) 转换,
    保留了 f64 二进制展开的全部有效位, 例如 `0.1+0.2` 的 f64 值并非精确的
    `0.3`。改用"商与最近整数的偏差是否小于 1e-6"来判断对齐, 真正的错位
    (如偏差 0.01 级别)远大于该容差, 不会被放过。
    """
    if step <= 0:
        return True
    quotient = value / step
    nearest = quotient.to_integral_value()
    return abs(quotient - nearest) <= _TICK_TOLERANCE


def _validate_price_tick(
    strategy: Any, symbol: str, price: float | None
) -> float | None:
    """报单前校验委托价是否为最小变动价位的整数倍, 返回应报给柜台的价格.

    与回测口径一致: `FuturesMatcher`/`StockMatcher` 对非对齐价格是 reject 而
    非 round, 实盘若改成"悄悄取整"就会出现同一笔单回测拒、实盘成交的分裂。

    校验(不合规则抛 ``ValueError``)只对 stock/fund 生效(见
    `_TICK_VALIDATED_ASSET_TYPES`); 拿不到 tick(标的未登记 / tick<=0)时
    跳过并原样返回——柜台自己也会校验, 总比让没配 instruments 的用户完全下
    不了单好。

    容差内对齐的价格落回 tick 网格后返回: `_is_multiple` 按 1e-6 容差放行
    `3.1690000000000005` 这类带 f64 尾差的价格, 而柜台/中间件按 Decimal 精确
    取模, 原样发出会被判成不符合最小变动单位。这一步只去掉尾差(偏移不超过
    tick 的百万分之一), 不是取整; 对所有登记了 tick 的品种生效。真正未对齐
    的价格不改: 校验品种拒单, 其余品种原样交给柜台。
    """
    if price is None:
        return None
    try:
        instrument = strategy.get_instrument(symbol)
        tick = float(instrument.tick_size)
    except (KeyError, AttributeError):
        return price
    if tick <= 0:
        return price
    if _is_multiple(Decimal(str(price)), Decimal(str(tick))):
        return round_to_tick(price, tick, "nearest")
    if getattr(instrument, "asset_type", None) not in _TICK_VALIDATED_ASSET_TYPES:
        return price
    raise ValueError(
        f"委托价 {price} 不是 {symbol} 最小变动价位 {tick} 的整数倍, 已本地拒单; "
        f"买入可用 {round_to_tick(price, tick, 'down')}, "
        f"卖出可用 {round_to_tick(price, tick, 'up')}; "
        f"或调用 self.round_to_tick('{symbol}', price, 'down'/'up') 自行对齐"
    )


def find_live_close_position(
    positions: Any,
    symbol: str,
    side: str,
    payload_field: Callable[[Any, str], Any],
) -> Any | None:
    """Find the position that should be reduced by the given order side."""
    target_symbol = str(symbol).strip()
    normalized_side = str(side).strip().lower()
    for position in positions or ():
        position_symbol = str(payload_field(position, "symbol")).strip()
        if position_symbol != target_symbol:
            continue
        position_direction = str(payload_field(position, "direction")).strip().lower()
        position_quantity = float(payload_field(position, "quantity") or 0.0)
        # 方向写明时以方向为准: 有的柜台空头行数量恒正, 只看正负会把空头当成多头。
        # 方向为空(股票净持仓)才按数量正负判断。
        if position_direction in {"buy", "long"}:
            is_long = True
        elif position_direction in {"sell", "short"}:
            is_long = False
        elif position_quantity != 0:
            is_long = position_quantity > 0
        else:
            continue
        if normalized_side == "sell" and is_long:
            return position
        if normalized_side == "buy" and not is_long:
            return position
    return None


class PositionEffectUnresolved(RuntimeError):
    """``auto`` 委托定不出开平: 柜台要求明确的开平标志, 而持仓查不到.

    下单器把它作为本地拒单回吐给策略(``on_reject``), 不向柜台报单。猜成开仓可能
    在已有反向持仓时开出锁仓, 猜成平仓又可能被柜台拒绝, 所以不猜。
    """


def _closable_quantity(
    position: Any, payload_field: Callable[[Any, str], Any]
) -> float:
    """持仓行的可平数量.

    柜台报了可用量时优先用今昨可用量之和, 其次 ``available_quantity``(即便为 0 也
    不回退: 全部被平仓挂单冻结就是不可平); 完全不提供可用量字段时才用持仓数量。
    """
    raw_today = payload_field(position, "available_today_quantity")
    raw_yesterday = payload_field(position, "available_yesterday_quantity")
    raw_available = payload_field(position, "available_quantity")
    if all(value is None for value in (raw_today, raw_yesterday, raw_available)):
        return abs(float(payload_field(position, "quantity") or 0.0))
    available_split = max(0.0, float(raw_today or 0.0)) + max(
        0.0, float(raw_yesterday or 0.0)
    )
    if available_split > 0:
        return available_split
    return max(0.0, float(raw_available or 0.0))


def _resolve_explicit_auto_legs(
    trader_gateway: Any,
    capability: BrokerCapability,
    symbol: str,
    side: str,
    quantity: float,
    reduce_only: bool,
    supported_effects: set[str],
    payload_field: Callable[[Any, str], Any],
) -> list[tuple[str, float]]:
    """柜台不认 ``auto`` 时把它定成明确的腿: 先平到可平数量, 余量开仓.

    与回测 ``auto`` 的口径相同(可平数量以内平仓, 超出部分开仓)。持仓只查一次。
    查不到持仓时抛 :class:`PositionEffectUnresolved`。
    """
    query_positions = getattr(trader_gateway, "query_positions", None)
    if not callable(query_positions):
        raise PositionEffectUnresolved(
            f"{symbol} 的 auto 委托无法确定开平: 交易网关不提供持仓查询"
        )
    try:
        positions = query_positions()
    except Exception as exc:  # noqa: BLE001 查询失败不猜开平, 转成本地拒单
        raise PositionEffectUnresolved(
            f"{symbol} 的 auto 委托无法确定开平: 持仓查询失败({exc})"
        ) from exc
    target = find_live_close_position(positions, symbol, side, payload_field)
    closable = _closable_quantity(target, payload_field) if target is not None else 0.0
    close_qty = min(quantity, closable)
    legs: list[tuple[str, float]] = []
    if close_qty > 0:
        legs.extend(
            _split_today_yesterday(target, close_qty, capability, supported_effects)
        )
    if quantity > close_qty and not reduce_only:
        legs.append(("open", quantity - close_qty))
    if not legs:
        raise PositionEffectUnresolved(f"{symbol} 的只减仓委托没有可平持仓")
    return legs


def _split_close_legs(
    trader_gateway: Any,
    capability: BrokerCapability,
    symbol: str,
    side: str,
    quantity: float,
    supported_effects: set[str],
    payload_field: Callable[[Any, str], Any],
) -> list[tuple[str, float]]:
    """把一段平仓量拆成 close_today/close_yesterday；能力不足则整段 close."""
    if not capability.position_details:
        return [("close", quantity)]
    if (
        "close_today" not in supported_effects
        or "close_yesterday" not in supported_effects
    ):
        return [("close", quantity)]
    query_positions = getattr(trader_gateway, "query_positions", None)
    if not callable(query_positions):
        return [("close", quantity)]
    try:
        positions = query_positions()
    except Exception:
        return [("close", quantity)]
    target_position = find_live_close_position(positions, symbol, side, payload_field)
    return _split_today_yesterday(
        target_position, quantity, capability, supported_effects
    )


def _split_today_yesterday(
    target_position: Any,
    quantity: float,
    capability: BrokerCapability,
    supported_effects: set[str],
) -> list[tuple[str, float]]:
    """按已查到的持仓行把平仓量拆成平今、平昨; 拆不了时整段 close."""
    if (
        target_position is None
        or not capability.position_details
        or "close_today" not in supported_effects
        or "close_yesterday" not in supported_effects
    ):
        return [("close", quantity)]
    available_today = max(
        0.0, float(getattr(target_position, "available_today_quantity", 0.0) or 0.0)
    )
    available_yesterday = max(
        0.0, float(getattr(target_position, "available_yesterday_quantity", 0.0) or 0.0)
    )
    split_quantity = min(quantity, available_today + available_yesterday)
    legs: list[tuple[str, float]] = []
    close_today_quantity = min(split_quantity, available_today)
    if close_today_quantity > 0:
        legs.append(("close_today", close_today_quantity))
    remaining_quantity = max(split_quantity - close_today_quantity, 0.0)
    close_yesterday_quantity = min(remaining_quantity, available_yesterday)
    if close_yesterday_quantity > 0:
        legs.append(("close_yesterday", close_yesterday_quantity))
    unresolved_quantity = max(quantity - split_quantity, 0.0)
    if unresolved_quantity > 0 or not legs:
        legs.append(
            ("close", unresolved_quantity if unresolved_quantity > 0 else quantity)
        )
    return legs


def resolve_live_order_legs(
    trader_gateway: Any,
    capability: BrokerCapability,
    symbol: str,
    side: str,
    quantity: float,
    position_effect: str,
    reduce_only: bool,
    payload_field: Callable[[Any, str], Any],
) -> list[tuple[str, float]]:
    """Resolve close orders into close_today/close_yesterday legs when supported.

    Also resolves `auto` reversal orders (sell/buy quantity exceeding the opposite
    position) into close leg(s) plus a trailing `open` leg, unless the broker
    declares it handles reversal itself via `"auto_reverse" in capability.features`.
    """
    normalized_effect = str(position_effect).strip().lower()
    supported_effects = {
        str(item).strip().lower() for item in capability.supported_position_effects
    }
    # 柜台的报单必须带明确的开平标志(如 CTP 把 auto 当开仓): auto 由核心定开平。
    # 不这样做的话, 委托量在可平数量以内时 auto 原样传下去, 平仓变成反向开仓。
    if (
        quantity > 0
        and normalized_effect == "auto"
        and "explicit_offset" in capability.features
    ):
        return _resolve_explicit_auto_legs(
            trader_gateway,
            capability,
            symbol,
            side,
            quantity,
            reduce_only,
            supported_effects,
            payload_field,
        )
    if quantity <= 0 or reduce_only:
        return [(normalized_effect, quantity)]

    # 反手：auto 单卖出量超过反向持仓可用量时，核心拆成 平仓 + 开仓。
    # broker 若声明自身会反手(auto_reverse)，则不拆。
    if normalized_effect == "auto":
        if "auto_reverse" in capability.features:
            return [(normalized_effect, quantity)]
        if "open" not in supported_effects or "close" not in supported_effects:
            return [(normalized_effect, quantity)]
        query_positions = getattr(trader_gateway, "query_positions", None)
        if not callable(query_positions):
            return [(normalized_effect, quantity)]
        try:
            positions = query_positions()
        except Exception:
            return [(normalized_effect, quantity)]
        target = find_live_close_position(positions, symbol, side, payload_field)
        if target is None:
            return [(normalized_effect, quantity)]
        # 全冻结(可平为 0)时退回单腿 auto, 交给柜台。
        closable = _closable_quantity(target, payload_field)
        if closable <= 0 or quantity <= closable:
            return [(normalized_effect, quantity)]
        close_qty = closable
        open_qty = quantity - closable
        legs = _split_close_legs(
            trader_gateway,
            capability,
            symbol,
            side,
            close_qty,
            supported_effects,
            payload_field,
        )
        legs.append(("open", open_qty))
        return legs

    if normalized_effect != "close":
        return [(normalized_effect, quantity)]

    return _split_close_legs(
        trader_gateway,
        capability,
        symbol,
        side,
        quantity,
        supported_effects,
        payload_field,
    )


def build_live_order_client_ids(
    request_client_order_id: str, order_legs: list[tuple[str, float]]
) -> list[str]:
    """Build per-leg client order ids while keeping the first leg stable."""
    if len(order_legs) <= 1:
        return [request_client_order_id]
    client_order_ids = [request_client_order_id]
    for leg_index, (position_effect, _) in enumerate(order_legs[1:], start=2):
        suffix = str(position_effect).replace("_", "-")
        client_order_ids.append(f"{request_client_order_id}-{suffix}-{leg_index}")
    return client_order_ids


def validate_live_order_client_ids(
    strategy: Any,
    client_order_ids: list[str],
    symbol: str,
    side: str,
    quantity: float,
    can_submit_client_order: Callable[[str], bool],
    notify_strategy_error: Callable[[Any, Exception, str, Any], None],
    group_id: str | None = None,
) -> None:
    """Ensure all generated client order ids are available before submit."""
    owner_strategy_id = str(getattr(strategy, "_owner_strategy_id", "_default")).strip()
    owner_strategy_id = owner_strategy_id or "_default"
    for client_order_id in client_order_ids:
        if can_submit_client_order(client_order_id):
            continue
        exc = RuntimeError(f"duplicate active client_order_id: {client_order_id}")
        logger.warning(
            "Rejected live submit_order because client_order_id is already active",
            extra=build_log_extra(
                phase="gateway",
                strategy_id=owner_strategy_id,
                slot=owner_strategy_id if owner_strategy_id != "_default" else None,
                symbol=symbol,
                client_order_id=client_order_id,
            ),
        )
        record_reject(
            strategy_id=owner_strategy_id,
            symbol=symbol,
            client_order_id=client_order_id,
            reason="duplicate active client_order_id",
            side=side,
            quantity=quantity,
            trace_id=group_id,
        )
        notify_strategy_error(
            strategy,
            exc,
            "submit_order",
            {
                "client_order_id": client_order_id,
                "symbol": symbol,
                "side": side,
                "quantity": quantity,
            },
        )
        raise exc


class BrokerOrderSubmitter:
    """Inject broker-live submit_order helpers into a strategy instance."""

    def __init__(
        self,
        *,
        trader_gateway: Any,
        strategy: Any,
        resolve_trader_capabilities: Callable[[Any], BrokerCapability],
        next_client_order_id: Callable[[], str],
        can_submit_client_order: Callable[[str], bool],
        sync_order_id_mapping: Callable[[str, str], None],
        bind_order_owner: Callable[[str, str, str], None],
        notify_strategy_error: Callable[[Any, Exception, str, Any], None],
        payload_field: Callable[[Any, str], Any],
        get_execution_capabilities: Callable[[], dict[str, Any]],
        record_order_request: Callable[[str, Any], None],
        sync_group_mapping: Callable[[str, str], None] = lambda _c, _g: None,
        strategy_limits: dict[str, dict[str, float]] | None = None,
    ) -> None:
        """Bind strategy injection hooks, id mapping and capability callbacks.

        ``strategy_limits`` 形如 ``{"max_order_value": {"_default": 500.0}, ...}``,
        用于报单前的策略级限额前置风控(见 :meth:`_check_risk`)。省略则不做该校验
        —— 生产 broker_live 必须传入, 否则 `strategy_max_*` 在实盘静默失效
        (见 512f74ed:docs/zh/meta/signal-ingestion-rfc.md 3.3)。

        这里刻意收的是**限额快照而非 engine 引用**: 报单在策略回调内发生, 那一刻
        引擎正被 `run(&mut self)` 独占借用, 持有并调用 engine 必然
        `RuntimeError: Already borrowed`。
        """
        self._trader_gateway = trader_gateway
        self._strategy = strategy
        self._strategy_limits = strategy_limits or {}
        self._risk_reject_seq = 0
        self._broker_reject_seq = 0
        self._resolve_trader_capabilities = resolve_trader_capabilities
        self._next_client_order_id = next_client_order_id
        self._can_submit_client_order = can_submit_client_order
        self._sync_order_id_mapping = sync_order_id_mapping
        self._bind_order_owner = bind_order_owner
        self._notify_strategy_error = notify_strategy_error
        self._payload_field = payload_field
        self._get_execution_capabilities = get_execution_capabilities
        self._record_order_request = record_order_request
        self._sync_group_mapping = sync_group_mapping
        self._warned_ignored_params: set[str] = set()

    def _resolve_quantity(
        self,
        symbol: str,
        side: str,
        price: float | None,
        quantity: float | None,
    ) -> float:
        """把 ``quantity=None`` 解析为具体下单量, 对齐回测的缺省量语义.

        回测两侧口径不同(见 `strategy.trading_api`):
        买入侧 (`_submit_buy_side_orders`) 走 `sizer.get_size(...)`;
        卖出侧 (`_submit_sell_side_orders`) 不走 sizer, 而是全平当前持仓。
        broker_live 此前完全不做这一步, `quantity=None` 直接透传到
        `resolve_live_order_legs`, 在 `quantity <= 0` 处以 TypeError 崩掉
        —— 等价于 `set_sizer()` 在实盘静默失效。

        与回测的一处有意偏离: 卖出全平取**可用**持仓而非总持仓。A 股 T+1
        下总持仓含当日不可卖部分, 按总量报单会被柜台整单拒绝(硬失败),
        取可用量则退化为部分卖出(软降级), 更贴近用户意图。
        """
        if quantity is not None:
            return float(quantity)

        execution = getattr(self._strategy, "execution", None)
        if str(side).strip().lower() == "sell":
            if execution is None:
                raise RuntimeError(
                    "quantity 未指定且执行后端未就绪, 无法按持仓推断卖出量"
                )
            return float(execution.get_available_position(symbol) or 0.0)

        sizer = getattr(self._strategy, "sizer", None)
        if sizer is None:
            raise RuntimeError("quantity 未指定且策略未配置 sizer, 无法推断买入量")
        ref_price = price
        if ref_price is None:
            last_prices = getattr(self._strategy, "_last_prices", None) or {}
            ref_price = float(last_prices.get(symbol, 0.0) or 0.0)
        # 资金取柜台现金, 期货也不改成可用资金: 柜台未回报可用资金时该字段记 0, 与
        # "可用资金为 0" 分不开, 账户缓存也只在回报后刷新。每单位占用资金只依赖合约
        # 快照, 与回测同口径(内置 sizer 期货按保证金折算)。
        cash = float(execution.get_cash()) if execution is not None else 0.0
        # 延迟导入: strategy.trading_api 依赖 gateway 包。
        from ..strategy.trading_api import call_sizer, round_sizer_quantity

        # 实盘无回测 ctx(为 None); 自定义 sizer 若依赖 context 需自行兼容。
        size = call_sizer(
            sizer,
            self._strategy,
            symbol,
            float(ref_price),
            cash,
            getattr(self._strategy, "ctx", None),
        )
        if size is None:
            raise RuntimeError(
                f"sizer {type(sizer).__name__}.get_size() 返回 None "
                "(get_size 是否漏了 return?)"
            )
        # 与回测同口径按手数取整

        return round_sizer_quantity(self._strategy, symbol, float(size))

    def _contract_multiplier(self, symbol: str) -> float:
        """合约乘数(名义额 = 价格 × 数量 × 乘数); 标的未登记或取不到时按 1."""
        try:
            value = float(self._strategy.get_instrument(symbol).multiplier)
        except (KeyError, AttributeError, TypeError, ValueError):
            return 1.0
        return value if value > 0 else 1.0

    def _check_risk(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float | None,
        owner_strategy_id: str,
    ) -> str | None:
        """报单前校验策略级限额, 返回拒单原因(None 表示通过).

        broker_live 的订单不经 `ChannelProcessor`, 故 `strategy_max_*` 这组限额
        此前在实盘完全不生效(见 512f74ed:docs/zh/meta/signal-ingestion-rfc.md 3.3)。

        **为何不直接调 engine**: 报单发生在策略回调内, 那一刻
        `Engine::run(&mut self)` 正独占借用引擎对象, 任何经 Python 侧触达 `Engine`
        的调用都会 `RuntimeError: Already borrowed`。故改用无状态的
        `check_strategy_limits` —— 它与 `Engine::check_strategy_*_limit` 共用同一批
        Rust 自由函数, 拒单文案逐字一致, 不产生第二套规则。

        **覆盖范围**: 只含 order_value / order_size / position_size 三项(不依赖引擎
        运行态)。daily_loss / drawdown / risk_budget 依赖引擎累计盈亏与预算用量,
        无法在此校验, 仍是 broker_live 的缺口。
        """
        limits = self._strategy_limits
        if not limits:
            return None
        key = owner_strategy_id or "_default"
        max_order_value = limits.get("max_order_value", {}).get(key)
        max_order_size = limits.get("max_order_size", {}).get(key)
        max_position_size = limits.get("max_position_size", {}).get(key)
        if (
            max_order_value is None
            and max_order_size is None
            and max_position_size is None
        ):
            return None

        positions: dict[str, float] = {}
        if max_position_size is not None:
            execution = getattr(self._strategy, "execution", None)
            get_positions = getattr(execution, "get_positions", None)
            if callable(get_positions):
                try:
                    positions = {
                        str(k): float(v) for k, v in (get_positions() or {}).items()
                    }
                except Exception:  # noqa: BLE001 — 拿不到持仓不应阻断下单
                    logger.warning(
                        "前置风控读取持仓失败, 本笔跳过持仓上限校验",
                        exc_info=True,
                        extra=build_log_extra(phase="gateway"),
                    )
                    positions = {}

        try:
            return cast(
                Optional[str],
                check_strategy_limits(
                    strategy_id=key,
                    symbol=symbol,
                    side=str(side),
                    quantity=float(quantity),
                    price=price,
                    current_positions=positions,
                    max_order_value=max_order_value,
                    max_order_size=max_order_size,
                    max_position_size=max_position_size,
                    multiplier=self._contract_multiplier(symbol),
                ),
            )
        except Exception:  # noqa: BLE001 — 风控自身异常不应吞掉下单能力
            logger.warning(
                "前置风控校验异常, 本笔跳过策略级限额",
                exc_info=True,
                extra=build_log_extra(phase="gateway"),
            )
            return None

    def _trade_state_reject_reason(self, symbol: str) -> str | None:
        """按当日交易状态(停牌等)预检, 可交易或无规则时返回 None."""
        resolver = getattr(self._strategy, "market_rules_resolver", None)
        if resolver is None:
            return None
        try:
            now = self._strategy.now
        except Exception:
            now = None
        try:
            state = resolve_trade_state(resolver, symbol, now)
        except Exception:
            logger.warning(
                "按当日交易状态预检时解析失败, 本笔按拒单处理",
                exc_info=True,
                extra=build_log_extra(phase="gateway"),
            )
            return "Order rejected by trade state: state resolution failed"
        return trade_state_reject_reason(state)

    def _quantity_rule_reject_reason(
        self,
        side: str,
        symbol: str,
        quantity: float,
        *,
        position_effect: str = "auto",
    ) -> str | None:
        """按标的的申报数量规则(min_quantity / quantity_step)预检, 合法返回 None."""
        from ..strategy.trading_api import quantity_rule_reject_reason

        return quantity_rule_reject_reason(
            self._strategy,
            side,
            symbol,
            quantity,
            position_effect=position_effect,
        )

    def _run_pre_trade_checks(
        self,
        *,
        symbol: str,
        side: str,
        quantity: float,
        price: float | None,
        trigger_price: float | None,
        order_type: str | None,
        position_effect: str,
        reduce_only: bool,
        tag: str | None,
    ) -> str | None:
        """执行本次会话的下单前检查, 返回拒单原因(None 表示通过或没有检查).

        检查列表由 ``run_live(pre_trade_checks=)`` 写在策略实例上。与回测、模拟盘
        共用 ``pre_trade.evaluate_pre_trade_checks``; 实盘里检查抛异常或返回值类型
        不对时按拒单处理(原因写明是哪条检查出错), 不放行。

        ``order_type`` 是策略下单时写的委托类型(没写为 ``None``): 与回测同口径,
        没写时按是否给了 ``price`` / ``trigger_price`` 推断, 写了就照写的报给检查。
        """
        state_reason = self._trade_state_reject_reason(symbol)
        if state_reason is not None:
            return state_reason
        rule_reason = self._quantity_rule_reject_reason(
            side, symbol, quantity, position_effect=position_effect
        )
        if rule_reason is not None:
            return rule_reason
        checks = getattr(self._strategy, "_framework_pre_trade_checks", None)
        if not checks:
            return None
        return evaluate_pre_trade_checks(
            self._strategy,
            checks,
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=price,
            trigger_price=trigger_price,
            order_type=order_type or None,
            position_effect=position_effect,
            reduce_only=reduce_only,
            tag=tag,
            raise_on_error=False,
        )

    def reject_stop_order_by_pre_trade_checks(
        self,
        *,
        symbol: str,
        side: str,
        quantity: float,
        price: float | None,
        trigger_price: float | None,
        order_type: str | None,
        position_effect: str,
        reduce_only: bool,
        tag: str | None,
    ) -> OrderReceipt | None:
        """止损单登记进本地簿之前跑下单前检查: 被拒返回拒单回执, 通过返回 None.

        与回测同口径: 止损单在提交时检查一次(检查看到的是止损单本身的委托类型与
        触发前的价格), 触发后转成市价或限价单报给柜台时不再检查。被拒时与其他
        本地拒单一样记审计、回给策略 ``on_order`` + ``on_reject``。
        """
        reason = self._run_pre_trade_checks(
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=price,
            trigger_price=trigger_price,
            order_type=order_type,
            position_effect=position_effect,
            reduce_only=reduce_only,
            tag=tag,
        )
        if reason is None:
            return None
        owner_strategy_id = str(
            getattr(self._strategy, "_owner_strategy_id", "_default")
        )
        record_reject(
            strategy_id=owner_strategy_id,
            symbol=symbol,
            side=side,
            quantity=quantity,
            client_order_id="",
            reason=reason,
        )
        self._emit_risk_reject(
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=price,
            owner_strategy_id=owner_strategy_id,
            reason=reason,
        )
        return OrderReceipt(group_id="", order_ids=(), legs=(), failure="rejected")

    def _emit_risk_reject(
        self,
        *,
        symbol: str,
        side: str,
        quantity: float,
        price: float | None,
        owner_strategy_id: str,
        reason: str,
    ) -> None:
        """把前置风控拒单以 `Rejected` 委托事件回吐给策略.

        走 `on_order` + `on_reject` 而非错误回调: 与回测同口径——回测的风控拒单
        经 `Event::ExecutionReport(Rejected)` 由 Rust 订单账本产出 on_order +
        on_reject(`src/order_ledger.rs`), 策略靠
        `on_reject` 感知。实盘若改用 `on_error`, 同一份策略代码就得写两套感知逻辑。
        """
        self._risk_reject_seq += 1
        order = StrategyOrder(
            id=f"RISKREJ-{self._risk_reject_seq}",
            symbol=symbol,
            status=OrderStatus.Rejected,
            filled_quantity=0.0,
            average_filled_price=None,
            reject_reason=reason,
            updated_at=0,
            position_effect=None,
            side=side,
            quantity=float(quantity),
            price=price,
            owner_strategy_id=owner_strategy_id or "_default",
        )
        self._dispatch_reject_order(order)

    def _dispatch_reject_order(self, order: StrategyOrder) -> None:
        """把一笔 Rejected 委托派发给 on_order + on_reject.

        broker_live 的事件桥直调 `on_order`(broker_event_bridge.py), 不走回测那套
        订单账本的 Rejected→on_reject 级联, 故这里显式派发两者。
        """
        for callback_name in ("on_order", "on_reject"):
            callback = getattr(self._strategy, callback_name, None)
            if not callable(callback):
                continue
            try:
                callback(order)
            except Exception as exc:  # noqa: BLE001 用户回调异常不改变拒单结果
                self._notify_strategy_error(self._strategy, exc, callback_name, order)

    def _emit_broker_reject(
        self,
        *,
        request: UnifiedOrderRequest,
        owner_strategy_id: str,
        reason: str,
    ) -> None:
        """把柜台明确回绝的报单以 `Rejected` 委托事件回吐给策略."""
        self._broker_reject_seq += 1
        order = StrategyOrder(
            id=f"BRKREJ-{self._broker_reject_seq}",
            symbol=request.symbol,
            status=OrderStatus.Rejected,
            filled_quantity=0.0,
            average_filled_price=None,
            reject_reason=reason,
            updated_at=0,
            position_effect=request.position_effect,
            side=request.side,
            quantity=float(request.quantity),
            price=request.price,
            owner_strategy_id=owner_strategy_id or "_default",
            client_order_id=request.client_order_id,
        )
        self._dispatch_reject_order(order)

    def _handle_place_order_failure(
        self,
        *,
        exc: Exception,
        request: UnifiedOrderRequest,
        owner_strategy_id: str,
        trace_id: str,
    ) -> str:
        """柜台报单失败的统一处置: 明确拒单落 Rejected, 状态未知只报错不谎报.

        状态未知**绝不**回吐 Rejected: 超时往往发生在报文已发出之后, 单可能真的
        在柜台里, 谎报会诱导策略重下单。真相交给 `broker_recovery` 每轮的
        `sync_open_orders` 对账浮出来。

        :return: ``"rejected"``(订单确定不存在) 或 ``"unknown"``(是否已到柜台不可知)。
            调用方据此标注回执——``"unknown"`` 的消费方**不得**假设订单不存在而重发。
        """
        reason = f"{type(exc).__name__}: {exc}"
        if is_definite_reject(classify_gateway_error(self._trader_gateway, exc)):
            logger.warning(
                "柜台拒单 %s %s %s: %s",
                request.side,
                request.quantity,
                request.symbol,
                reason,
                extra=build_log_extra(phase="gateway"),
            )
            record_reject(
                strategy_id=owner_strategy_id,
                symbol=request.symbol,
                side=request.side,
                quantity=request.quantity,
                client_order_id=request.client_order_id,
                reason=reason,
                trace_id=trace_id,
                origin="broker",
            )
            self._emit_broker_reject(
                request=request,
                owner_strategy_id=owner_strategy_id,
                reason=reason,
            )
            return "rejected"
        # 系统级: 这笔单是否已进柜台不可知, 需人工/对账介入。CRITICAL + traceback
        # 是唯一可见性——`on_error` 若被策略忽略, 这条日志就是最后一道。
        logger.critical(
            "报单状态未知(报文可能已到柜台) %s %s %s: %s",
            request.side,
            request.quantity,
            request.symbol,
            reason,
            exc_info=True,
            extra=build_log_extra(phase="gateway"),
        )
        record_submit_unknown(
            strategy_id=owner_strategy_id,
            symbol=request.symbol,
            side=request.side,
            quantity=request.quantity,
            price=request.price,
            client_order_id=request.client_order_id,
            reason=reason,
            trace_id=trace_id,
        )
        self._notify_strategy_error(self._strategy, exc, "order_submit", request)
        return "unknown"

    def install(self) -> None:
        """No-op: install now happens via `strategy.execution = BrokerExecution(...)`.

        Kept for call-site compatibility (`BrokerRuntime.install_submitter` still
        calls it) and as an extension point should submitter-only setup be
        needed again without touching the strategy object directly.
        """

    def _reject_pre_submit(
        self,
        *,
        symbol: str,
        side: str,
        quantity: float,
        price: float | None,
        owner_strategy_id: str,
        reason: str,
    ) -> OrderReceipt:
        """报单前本地拒单: 记审计 + 触发 on_reject + 返回失败空回执."""
        record_reject(
            strategy_id=owner_strategy_id,
            symbol=symbol,
            side=side,
            quantity=quantity,
            client_order_id="",
            reason=reason,
        )
        self._emit_risk_reject(
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=price,
            owner_strategy_id=owner_strategy_id,
            reason=reason,
        )
        return OrderReceipt(group_id="", order_ids=(), legs=(), failure="rejected")

    def _warn_ignored_sim_params(
        self,
        *,
        fill_mode: Any,
        slippage: Any,
        commission: Any,
        broker_options: dict[str, Any] | None,
    ) -> None:
        """首次出现时告警 broker_live 会忽略的回测模拟参数(每个参数只告警一次)."""
        for _name, _val in (
            ("fill_mode", fill_mode),
            ("slippage", slippage),
            ("commission", commission),
            ("broker_options", broker_options),
        ):
            if _val is not None and _name not in self._warned_ignored_params:
                self._warned_ignored_params.add(_name)
                logger.warning(
                    "broker_live 忽略回测模拟参数 %s",
                    _name,
                    extra=build_log_extra(phase="gateway"),
                )

    def _normalize_submit_order_type(
        self,
        order_type: str | None,
        trigger_price: float | None,
        trail_offset: float | None,
    ) -> str:
        """归一委托类型, 并拦截 broker_live 尚不支持的触发单/追踪止损单."""
        normalized = order_type or "Market"  # buy()/sell() 缺省传 None → 用签名默认
        if trigger_price is not None:
            raise RuntimeError("broker_live 暂不支持条件/止损触发单(trigger_price)")
        if trail_offset is not None or str(normalized).strip().lower() in {
            "stoptrail",
            "stoptraillimit",
        }:
            raise RuntimeError("broker_live 暂不支持追踪止损单(trail_offset/StopTrail)")
        return normalized

    def _resolve_pre_submit_reject_reason(
        self,
        *,
        symbol: str,
        side: str,
        quantity: float,
        price: float | None,
        requested_order_type: str | None,
        position_effect: str,
        reduce_only: bool,
        tag: str | None,
        pre_trade_exempt: bool,
        owner_strategy_id: str,
    ) -> str | None:
        """前置风控 + 内置策略级限额; 通过返回 None, 否则返回拒单原因."""
        reject_reason = (
            None
            if pre_trade_exempt
            else self._run_pre_trade_checks(
                symbol=symbol,
                side=side,
                quantity=quantity,
                price=price,
                trigger_price=None,
                order_type=requested_order_type,
                position_effect=position_effect,
                reduce_only=reduce_only,
                tag=tag,
            )
        )
        if reject_reason is None:
            reject_reason = self._check_risk(
                symbol=symbol,
                side=side,
                quantity=quantity,
                price=price,
                owner_strategy_id=owner_strategy_id,
            )
        return reject_reason

    def _submit_order_legs(
        self,
        *,
        order_legs: list[tuple[str, float]],
        client_order_ids: list[str],
        symbol: str,
        side: str,
        price: float | None,
        order_type: str,
        time_in_force: str,
        reduce_only: bool,
        asset_type: str,
        extra: dict[str, Any] | None,
        owner_strategy_id: str,
        request_client_order_id: str,
    ) -> tuple[list[str], list[OrderLeg], str]:
        """逐腿报单并登记映射, 返回 ``(已报 id, 腿, 失败类型)``.

        中途失败不回滚已发出的腿, 只 break 并回吐已成功的部分回执.
        """
        broker_order_ids: list[str] = []
        legs: list[OrderLeg] = []
        # 多腿单中途失败**不回滚已发出的腿**: 反手单的第一腿是平仓, 自动撤回反而
        # 把风险敲回来; 且撤单确认是异步的, 那一腿可能已经成交,"回滚"并不真的能
        # 回滚。改为 break 并返回带已成功腿的部分回执, 由策略自行决定撤还是留。
        #
        # `failure_kind` 的初值只在「循环一次都没进」这种理论上不可达的情形下被
        # 用到(`resolve_live_order_legs` 保证 `quantity > 0` 时至少一腿); 取
        # "rejected" 是保守选择——见 Task 2 的分流表, "rejected" 会重试, 宁可
        # 多试也不静默丢弃。
        failure_kind = "rejected"
        for leg_index, (leg_position_effect, leg_quantity) in enumerate(order_legs):
            request = UnifiedOrderRequest(
                client_order_id=client_order_ids[leg_index],
                symbol=symbol,
                side=side,
                quantity=leg_quantity,
                price=price,
                order_type=order_type,
                time_in_force=time_in_force,
                position_effect=leg_position_effect,
                reduce_only=reduce_only,
                asset_type=asset_type,
                extra=dict(extra or {}),
            )
            try:
                broker_order_id = str(self._trader_gateway.place_order(request))
            except Exception as exc:  # noqa: BLE001 柜台交互失败落成拒单/未知, 不炸策略
                failure_kind = self._handle_place_order_failure(
                    exc=exc,
                    request=request,
                    owner_strategy_id=owner_strategy_id,
                    trace_id=request_client_order_id,
                )
                break
            broker_order_ids.append(broker_order_id)
            record_submit(
                strategy_id=owner_strategy_id,
                symbol=symbol,
                side=side,
                quantity=leg_quantity,
                price=price,
                client_order_id=request.client_order_id,
                broker_order_id=broker_order_id,
                order_type=order_type,
                trace_id=request_client_order_id,
            )
            self._sync_order_id_mapping(request.client_order_id, broker_order_id)
            self._record_order_request(request.client_order_id, request)
            self._bind_order_owner(
                request.client_order_id, broker_order_id, owner_strategy_id
            )
            self._sync_group_mapping(request.client_order_id, request_client_order_id)
            legs.append(
                OrderLeg(
                    position_effect=leg_position_effect,
                    quantity=leg_quantity,
                    client_order_id=request.client_order_id,
                    broker_order_id=broker_order_id,
                )
            )
        return broker_order_ids, legs, failure_kind

    def submit_order(
        self,
        symbol: str | None = None,
        side: str = "Buy",
        quantity: float | None = None,
        price: float | None = None,
        client_order_id: str | None = None,
        order_type: str = "Market",
        time_in_force: str = "GTC",
        trigger_price: float | None = None,
        tag: str | None = None,
        position_effect: str = "auto",
        reduce_only: bool = False,
        extra: dict[str, Any] | None = None,
        asset_type: str = "stock",
        fill_mode: Any = None,
        slippage: Any = None,
        commission: Any = None,
        trail_offset: float | None = None,
        trail_reference_price: float | None = None,
        broker_options: dict[str, Any] | None = None,
    ) -> OrderReceipt:
        """Submit a live broker order using the unified strategy-facing signature.

        Returns an `OrderReceipt`, not a single id string: a logical order can be
        split into multiple legs (e.g. close_today/close_yesterday, or a reversal's
        close+open legs), each with its own client/broker order id. `receipt.primary`
        is the *first leg's* `broker_order_id` (the value production call sites use
        as "the" order id); `str(receipt)` is the `group_id` (client order id) and is
        a *different* id space in production brokers — do not use them
        interchangeably.

        `symbol=None` / `quantity=None` 按回测同口径解析(见
        :meth:`_resolve_quantity`): symbol 取当前 bar/tick, 买入量走
        `strategy.sizer`, 卖出量取可用持仓。解析后 `quantity <= 0` 返回空回执,
        不向柜台报单。
        """
        # 框架代为提交的委托(bracket 止盈子单、本地止损单触发后的转报)不经过下单前
        # 检查。标记一进来就取走: 本笔处理过程中同步触发的策略回调里再下的单照常检查。
        pre_trade_exempt = take_pre_trade_exemption()
        # 策略下单时写的委托类型(没写为 None), 交给下单前检查用
        requested_order_type = order_type
        if not getattr(self._strategy, "broker_ready", True):
            raise RuntimeError(
                "broker 尚未就绪，请在 broker_ready=True"
                "(on_broker_connected 之后)再下单"
            )
        # tag 是元数据: 不报给柜台, 只交给下单前检查
        _ = trail_reference_price  # 仅随 trail_offset 生效；下方已拦截追踪单
        order_type = self._normalize_submit_order_type(
            order_type, trigger_price, trail_offset
        )
        self._warn_ignored_sim_params(
            fill_mode=fill_mode,
            slippage=slippage,
            commission=commission,
            broker_options=broker_options,
        )
        capability = self._resolve_trader_capabilities(self._trader_gateway)
        validate_broker_extra(capability, extra)
        # symbol/quantity 的缺省解析: 回测在 strategy.trading_api 内完成,
        # broker_live 此前整条缺失(仅本地止损路径解析过 symbol), 这里补齐。
        symbol = _resolve_symbol(self._strategy, symbol)
        quantity = self._resolve_quantity(
            symbol=symbol, side=side, price=price, quantity=quantity
        )
        if quantity <= 0:
            # 回测对 quantity<=0 返回空单(不报单); 此前实盘会把 0 手单发给柜台。
            return OrderReceipt(group_id="", order_ids=(), legs=())
        normalized_asset_type = normalize_asset_type(asset_type)
        normalized_position_effect = validate_execution_semantics(
            capability,
            position_effect,
            reduce_only,
            side=side,
        )
        owner_strategy_id = str(
            getattr(self._strategy, "_owner_strategy_id", "_default")
        )
        try:
            # 返回值已去掉 f64 尾差, 后续风控、报单与审计流水都用它。
            price = _validate_price_tick(self._strategy, symbol, price)
        except ValueError as exc:
            # 与下方前置风控拒单同口径(record_reject + _emit_risk_reject + 空
            # 回执), 不能让 ValueError 直接从 submit_order/self.buy() 里炸出去
            # ——否则这笔拒单既进不了审计流水, 也不触发 on_reject, 与回测里
            # tick 拒单落地为 Rejected ExecutionReport 的软拒单语义脱节。
            return self._reject_pre_submit(
                symbol=symbol,
                side=side,
                quantity=quantity,
                price=price,
                owner_strategy_id=owner_strategy_id,
                reason=str(exc),
            )
        # 前置风控: 在拆腿与报单之前。放这里而非拆腿之后, 是因为限额语义针对的是
        # 用户提交的那一笔逻辑委托(名义/数量), 而非拆出的每条腿——按腿校验会让
        # 一笔超限单因拆成两腿而各自"合规"从而整体漏过。
        # 自定义的下单前检查(run_live(pre_trade_checks=))先于内置限额; 被它拒掉的
        # 委托不再进内置限额。
        reject_reason = self._resolve_pre_submit_reject_reason(
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=price,
            requested_order_type=requested_order_type,
            position_effect=normalized_position_effect,
            reduce_only=reduce_only,
            tag=tag,
            pre_trade_exempt=pre_trade_exempt,
            owner_strategy_id=owner_strategy_id,
        )
        if reject_reason is not None:
            return self._reject_pre_submit(
                symbol=symbol,
                side=side,
                quantity=quantity,
                price=price,
                owner_strategy_id=owner_strategy_id,
                reason=reject_reason,
            )
        try:
            order_legs = resolve_live_order_legs(
                trader_gateway=self._trader_gateway,
                capability=capability,
                symbol=symbol,
                side=side,
                quantity=quantity,
                position_effect=normalized_position_effect,
                reduce_only=reduce_only,
                payload_field=self._payload_field,
            )
        except PositionEffectUnresolved as exc:
            # 定不出开平: 作为本地拒单回吐给策略, 不向柜台报单
            return self._reject_pre_submit(
                symbol=symbol,
                side=side,
                quantity=quantity,
                price=price,
                owner_strategy_id=owner_strategy_id,
                reason=str(exc),
            )
        request_client_order_id = client_order_id or self._next_client_order_id()
        client_order_ids = build_live_order_client_ids(
            request_client_order_id=request_client_order_id,
            order_legs=order_legs,
        )
        validate_live_order_client_ids(
            strategy=self._strategy,
            client_order_ids=client_order_ids,
            symbol=symbol,
            side=side,
            quantity=quantity,
            can_submit_client_order=self._can_submit_client_order,
            notify_strategy_error=self._notify_strategy_error,
            group_id=request_client_order_id,
        )
        broker_order_ids, legs, failure_kind = self._submit_order_legs(
            order_legs=order_legs,
            client_order_ids=client_order_ids,
            symbol=symbol,
            side=side,
            price=price,
            order_type=order_type,
            time_in_force=time_in_force,
            reduce_only=reduce_only,
            asset_type=normalized_asset_type,
            extra=extra,
            owner_strategy_id=owner_strategy_id,
            request_client_order_id=request_client_order_id,
        )
        if not broker_order_ids:
            # 一条腿都没报出去: 与风控/tick 拒单同口径返回空回执。
            return OrderReceipt(
                group_id="", order_ids=(), legs=(), failure=failure_kind
            )
        return OrderReceipt(
            group_id=request_client_order_id,
            order_ids=tuple(broker_order_ids),
            legs=tuple(legs),
        )
