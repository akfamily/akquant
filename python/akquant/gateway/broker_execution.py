"""BrokerExecution：实盘执行后端，读/撤单走柜台，submit 走 submitter."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, cast

from ..execution.base import AccountSnapshot, PositionDetail, PositionLeg
from ..log import build_log_extra, get_logger
from ..pre_trade import (
    exempt_next_order_from_pre_trade_checks,
    take_pre_trade_exemption,
)
from .broker_event_adapter import map_local_stop, map_order_snapshot
from .broker_state_cache import BrokerStateCache, is_short_row
from .broker_strategy_api import _account_to_dict, _resolve_symbol
from .local_stop_book import (
    LocalStopBook,
    LocalStopOrder,
    is_stop_order_type,
    underlying_order_type,
)
from .order_audit import record_cancel, record_cancel_failed
from .order_receipt import OrderReceipt

if TYPE_CHECKING:
    from .broker_stats import BrokerTradeStats

logger = get_logger("gateway.live")

MAX_STOP_SUBMIT_ATTEMPTS = 3


def _sum_reported(values: list[float | None]) -> float | None:
    """合计柜台给出的值; 没有持仓或有一边没给时返回 None."""
    if not values or any(value is None for value in values):
        return None
    return float(sum(value for value in values if value is not None))


def _leg_from_rows(rows: list[Any]) -> PositionLeg:
    """把同一方向的持仓行(通常只有一行)合并成一个 PositionLeg, 数量取非负."""
    if not rows:
        return PositionLeg()

    def total(name: str) -> float:
        return float(sum(abs(float(getattr(r, name, 0.0) or 0.0)) for r in rows))

    def reported(name: str) -> float | None:
        return _sum_reported([getattr(r, name, None) for r in rows])

    quantity = total("quantity")
    cost = sum(
        abs(float(r.quantity or 0.0)) * float(getattr(r, "avg_price", 0.0) or 0.0)
        for r in rows
    )
    avg_price = cost / quantity if quantity and cost else None
    today, yesterday = total("today_quantity"), total("yesterday_quantity")
    # 今昨仓两项都是 0 而总量不为 0: 柜台没给拆分, 记 None 而不是 0。
    has_split = bool(today or yesterday) or not quantity
    last_prices = [getattr(r, "last_price", None) for r in rows]
    return PositionLeg(
        quantity=quantity,
        available=total("available_quantity"),
        avg_price=avg_price,
        today_quantity=today if has_split else None,
        yesterday_quantity=yesterday if has_split else None,
        frozen_quantity=reported("frozen_quantity"),
        last_price=next((float(p) for p in last_prices if p is not None), None),
        market_value=reported("market_value"),
        unrealized_pnl=reported("unrealized_pnl"),
        margin=reported("margin"),
    )


class BrokerExecution:
    """broker_live 后端：柜台为唯一真相."""

    #: 持仓以柜台为准(引擎上下文里的持仓不记柜台成交)。框架里按持仓做判断的地方
    #: 据此改读本后端, 见 ``strategy.events._position_for_holding_bars``。
    tracks_broker_positions = True

    def __init__(
        self,
        strategy: Any,
        trader_gateway: Any,
        state_cache: BrokerStateCache,
        submitter: Any,
        record_stop_remap: Any = None,
        group_broker_ids: Any = None,
    ) -> None:
        """绑定策略实例、柜台网关、状态缓存、下单器、止损 remap 与 group 反查回调."""
        self._s = strategy
        self._gw = trader_gateway
        self._cache = state_cache
        self._submitter = submitter
        self._record_stop_remap = record_stop_remap
        self._group_broker_ids = group_broker_ids
        self._stop_book = LocalStopBook()
        self._stop_seq = 0
        # 会话级交易统计器(BrokerRuntime.install_submitter 挂上, 所有 slot 共用);
        # self.stats 与每 bar 的权益采样经它取数, 见 strategy.stats/strategy.events。
        self.trade_stats: Optional[BrokerTradeStats] = None

    def _owner_strategy_id(self) -> str | None:
        """本地止损/委托适配对象的归属策略 id(无则 None)."""
        return getattr(self._s, "strategy_id", None)

    def get_position(self, symbol: str | None = None) -> float:
        """获取指定标的持仓数量."""
        return self._cache.positions().get(_resolve_symbol(self._s, symbol), 0.0)

    def get_available_position(self, symbol: str | None = None) -> float:
        """获取指定标的可用持仓数量."""
        return self._cache.available_positions().get(
            _resolve_symbol(self._s, symbol), 0.0
        )

    def get_closable_position(self, symbol: str | None = None) -> float:
        """获取可平持仓: 柜台持仓扣掉本策略在途的平仓/减仓单."""
        return self._cache.projected_position(
            _resolve_symbol(self._s, symbol), reducing_only=True
        )

    def get_projected_position(self, symbol: str | None = None) -> float:
        """获取投影持仓: 柜台持仓叠加本策略全部在途单的预期效果.

        与回测同口径, 供 ``order_target*`` / ``close_position`` 算 delta、auto 拆腿
        判断开平: 同一根 bar 内连续下单不会按同一个持仓重复报单。

        只计**本策略经本会话报出**的委托(下单时登记, 成交时扣减, 终态时移除)。
        柜台上的其他挂单(手工单、其他策略或会话的单)不计入; 本地止损单未报到
        柜台, 也不计入。下单结果不可知(超时)的委托没有回执, 同样不计入。
        """
        return self._cache.projected_position(
            _resolve_symbol(self._s, symbol), reducing_only=False
        )

    def get_positions(self) -> dict[str, float]:
        """获取所有持仓信息."""
        return dict(self._cache.positions())

    def get_position_detail(self, symbol: str | None = None) -> PositionDetail:
        """获取持仓明细: 净持仓取自本后端的持仓口径, 多空两边取自柜台持仓行.

        净数量与 ``get_position()`` 同值(成交后立即更新); 多空两边来自最近一次
        持仓查询, 成交后下次读取时重查柜台。
        """
        resolved = _resolve_symbol(self._s, symbol)
        rows = self._cache.position_rows(resolved)
        long_leg = _leg_from_rows([r for r in rows if not is_short_row(r)])
        short_leg = _leg_from_rows([r for r in rows if is_short_row(r)])
        quantity = self._cache.positions().get(resolved, 0.0)
        net_leg = long_leg if quantity > 0 else short_leg if quantity < 0 else None
        held = [leg for leg in (long_leg, short_leg) if leg.quantity]
        return PositionDetail(
            symbol=resolved,
            quantity=quantity,
            available=self._cache.available_positions().get(resolved, 0.0),
            avg_price=net_leg.avg_price if net_leg is not None else None,
            market_value=_sum_reported([leg.market_value for leg in held]),
            unrealized_pnl=_sum_reported([leg.unrealized_pnl for leg in held]),
            margin=_sum_reported([leg.margin for leg in held]),
            long=long_leg,
            short=short_leg,
        )

    def hold_bar(self, symbol: str | None = None) -> int:
        """获取当前持仓持有的 Bar 数量.

        柜台不提供持有 Bar 数, 由本会话按柜台持仓逐 bar 累计(``on_bar_event``):
        持仓从无到有或多空反转的那根 bar 记 1, 之后每根 bar 加 1, 空仓记 0。
        只统计本会话收到的 bar: 会话开始前就有的持仓从第一根 bar 起算, 重启后重新计。
        """
        resolved = _resolve_symbol(self._s, symbol)
        bookkeeping = getattr(self._s, "_bookkeeping", None)
        if bookkeeping is not None:
            return int(bookkeeping.holding_bars(resolved))
        hold_bars = getattr(self._s, "_hold_bars", None)
        if hold_bars is None:
            return 0
        return int(hold_bars.get(resolved, 0))

    def get_open_orders(self, symbol: str | None = None) -> list[Any]:
        """获取未完成订单列表(含本地止损).

        经 broker_event_adapter 适配为与回测 Order 同形状的 StrategyOrder
        (有 `.id`、status 为 OrderStatus 枚举), 以保证策略读路径两模式一致。
        """
        owner = self._owner_strategy_id()
        snaps = self._cache.open_orders()
        if symbol is not None:
            snaps = [o for o in snaps if getattr(o, "symbol", None) == symbol]
        orders = [map_order_snapshot(s, owner_strategy_id=owner) for s in snaps]
        stops = [
            map_local_stop(o, owner_strategy_id=owner)
            for o in self._stop_book.open_orders(symbol)
        ]
        return orders + stops

    def get_order(self, order_id: str) -> Any | None:
        """按订单号获取订单(适配为与回测同形状的 StrategyOrder).

        查找顺序: 本地止损簿(LSTOP-* id) → 柜台未完成委托(broker_order_id) →
        柜台回查已完成委托(query_order, 对齐回测能取到已成交/已撤单)。
        """
        oid = str(order_id)
        owner = self._owner_strategy_id()
        for stop in self._stop_book.open_orders():
            if stop.local_id == oid:
                return map_local_stop(stop, owner_strategy_id=owner)
        for snap in self._cache.open_orders():
            if getattr(snap, "broker_order_id", None) == oid:
                return map_order_snapshot(snap, owner_strategy_id=owner)
        query_order = getattr(self._gw, "query_order", None)
        if callable(query_order):
            try:
                snap = query_order(oid)
            except Exception:  # noqa: BLE001 柜台回查失败 → 视为查无此单
                snap = None
            if snap is not None:
                return map_order_snapshot(snap, owner_strategy_id=owner)
        return None

    def get_account(self) -> AccountSnapshot:
        """获取账户信息."""
        return _account_to_dict(self._cache.account())

    def get_portfolio_value(self) -> float:
        """获取组合总市值."""
        return float(getattr(self._cache.account(), "equity", 0.0) or 0.0)

    def get_cash(self) -> float:
        """获取现金."""
        return float(getattr(self._cache.account(), "cash", 0.0) or 0.0)

    def get_buying_power(self) -> float:
        """获取可用买入力（实盘暂以可用现金近似）."""
        return self.get_cash()

    def submit_order(self, **kwargs: Any) -> OrderReceipt:
        """提交订单，返回下单回执（OrderReceipt，含全部腿 id）.

        条件/止损单（trigger_price/trail_offset 或止损类 order_type）拦截入
        本地簿，不下发柜台；柜台不支持这类原生条件单——本地止损单只有单一
        本地 id，封装为单腿 OrderReceipt 以保持返回类型与柜台下单一致。

        time_in_force=None（Strategy.submit_order 的缺省值）会显式覆盖
        submitter.submit_order 签名默认值 "GTC"；这里丢弃 None，
        保留旧 broker_live 行为：未指定 TIF 时默认为 "GTC"。
        """
        if (
            kwargs.get("trigger_price") is not None
            or kwargs.get("trail_offset") is not None
            or is_stop_order_type(kwargs.get("order_type"))
        ):
            if not self._resolve_local_stop_quantity(kwargs):
                return OrderReceipt(group_id="", order_ids=(), legs=())
            # 止损单在提交(登记进本地簿)时过一次下单前检查, 触发转报时不再检查;
            # 框架代为提交的 bracket 止损子单不检查。
            if not take_pre_trade_exemption():
                rejected = self._reject_local_stop_by_pre_trade_checks(kwargs)
                if rejected is not None:
                    return rejected
            local_id = self._register_local_stop(**kwargs)
            return OrderReceipt.single(
                group_id=local_id,
                broker_order_id=local_id,
                position_effect=str(kwargs.get("position_effect") or "auto"),
                client_order_id=local_id,
            )
        if kwargs.get("time_in_force") is None:
            kwargs.pop("time_in_force", None)
        receipt = cast(OrderReceipt, self._submitter.submit_order(**kwargs))
        self._track_pending_legs(receipt, kwargs)
        return receipt

    def _resolve_local_stop_quantity(self, kwargs: dict[str, Any]) -> bool:
        """登记前把止损单的数量定下来(写回 kwargs), 返回这张单是否值得登记.

        没给数量时与普通单同口径推断(卖出取可用持仓, 买入走 sizer), 对齐回测里
        “不给数量的卖出止损按持仓挂出”的行为; 此前这类单以数量 0 登记, 触发时
        报不出任何委托, 等于没有止损。数量不为正的单不登记(回测同样返回空单)。
        """
        quantity = kwargs.get("quantity")
        if quantity is None:
            resolver = getattr(self._submitter, "_resolve_quantity", None)
            if callable(resolver):
                quantity = resolver(
                    symbol=_resolve_symbol(self._s, kwargs.get("symbol")),
                    side=str(kwargs.get("side", "Buy")),
                    price=kwargs.get("price"),
                    quantity=None,
                )
                kwargs["quantity"] = quantity
        if float(quantity or 0.0) > 0:
            return True
        logger.warning(
            "止损单数量不为正, 未登记: symbol=%s side=%s quantity=%s"
            "(未指定数量的卖出止损按可用持仓推断, 当前可用持仓为 0)",
            kwargs.get("symbol"),
            kwargs.get("side", "Buy"),
            quantity,
        )
        return False

    def _reject_local_stop_by_pre_trade_checks(
        self, kwargs: dict[str, Any]
    ) -> OrderReceipt | None:
        """本地止损单登记之前跑下单前检查: 被拒返回拒单回执(不登记), 否则 None.

        数量已由 :meth:`_resolve_local_stop_quantity` 定下, 到这里一定为正。
        """
        checker = getattr(
            self._submitter, "reject_stop_order_by_pre_trade_checks", None
        )
        if not callable(checker):
            return None
        quantity = float(kwargs.get("quantity") or 0.0)
        if quantity <= 0:
            return None
        return cast(
            Optional[OrderReceipt],
            checker(
                symbol=_resolve_symbol(self._s, kwargs.get("symbol")),
                side=str(kwargs.get("side", "Buy")),
                quantity=quantity,
                price=kwargs.get("price"),
                trigger_price=kwargs.get("trigger_price"),
                order_type=kwargs.get("order_type"),
                position_effect=str(kwargs.get("position_effect") or "auto"),
                reduce_only=bool(kwargs.get("reduce_only", False)),
                tag=kwargs.get("tag"),
            ),
        )

    def _track_pending_legs(self, receipt: Any, kwargs: dict[str, Any]) -> None:
        """把刚报出的每条腿登记为在途单(在途量投影用); 登记出错不影响下单结果."""
        try:
            legs = getattr(receipt, "legs", None) or ()
            if not legs:
                return
            symbol = _resolve_symbol(self._s, kwargs.get("symbol"))
            side = kwargs.get("side", "Buy")
            side_text = str(getattr(side, "name", side)).split(".")[-1]
            for leg in legs:
                self._cache.track_pending_order(
                    leg.broker_order_id,
                    symbol,
                    side_text,
                    leg.quantity,
                    position_effect=leg.position_effect,
                    reduce_only=bool(kwargs.get("reduce_only", False)),
                )
        except Exception:  # noqa: BLE001 单已报出, 不能因登记失败向策略抛错
            logger.warning(
                "broker_live 在途单登记失败, 投影持仓可能偏小", exc_info=True
            )

    def _next_local_stop_id(self) -> str:
        self._stop_seq += 1
        return f"LSTOP-{self._stop_seq}"

    def _register_local_stop(self, **kwargs: Any) -> str:
        local_id = self._next_local_stop_id()
        symbol = _resolve_symbol(self._s, kwargs.get("symbol"))
        known = {
            "symbol",
            "side",
            "quantity",
            "price",
            "order_type",
            "trigger_price",
            "trail_offset",
            "trail_reference_price",
            "time_in_force",
        }
        extra = {k: v for k, v in kwargs.items() if k not in known}
        self._stop_book.register(
            LocalStopOrder(
                local_id=local_id,
                symbol=symbol,
                side=str(kwargs.get("side", "Buy")),
                quantity=float(kwargs.get("quantity") or 0.0),
                order_type=str(kwargs.get("order_type") or "stopmarket")
                .strip()
                .lower(),
                trigger_price=kwargs.get("trigger_price"),
                price=kwargs.get("price"),
                trail_offset=kwargs.get("trail_offset"),
                trail_reference_price=kwargs.get("trail_reference_price"),
                time_in_force=kwargs.get("time_in_force"),
                extra=extra,
            )
        )
        return local_id

    def check_stop_triggers(
        self,
        symbol: str,
        last: float,
        high: float | None = None,
        low: float | None = None,
    ) -> None:
        """盯价触发本地止损; 命中提交底层单; 失败重试(上限)+on_error, 成功记 remap."""
        for order in self._stop_book.check(symbol, last, high, low):
            ut = underlying_order_type(order.order_type)
            kwargs: dict[str, Any] = dict(
                symbol=order.symbol,
                side=order.side,
                quantity=order.quantity,
                price=order.price if ut == "Limit" else None,
                order_type=ut,
                **order.extra,
            )
            if order.time_in_force is not None:
                kwargs["time_in_force"] = order.time_in_force
            try:
                # 止损单在登记时已经过下单前检查, 触发后的转报不再检查
                with exempt_next_order_from_pre_trade_checks():
                    receipt = self._submitter.submit_order(**kwargs)
            except Exception as exc:  # noqa: BLE001 — 参数/能力校验等仍会在此抛出
                # 异常穿透路径: 前置校验失败(broker_ready/参数错误等), 订单确定未
                # 到柜台, 重试安全。柜台通信失败已在 submit_order 内被捕获并返回
                # 空回执(failure="unknown"), 不会走到这里。
                self._handle_stop_submit_failure(order, exc, failure_type="rejected")
                continue
            if not receipt.primary:
                # submit_order 对可分类的柜台失败已不再抛异常(见
                # order_submitter._handle_place_order_failure), 改回吐空回执并在
                # `failure` 上标明成因。失败分类直接透传给 _handle_stop_submit_failure:
                #   "rejected" —— 订单确定不存在, 重试安全;
                #   "unknown"  —— 报文可能已到柜台, 重试就是重复委托, 必须放弃;
                #   None       —— 无需交易(quantity<=0), 保守不重试。
                if receipt.failure == "unknown":
                    logger.critical(
                        "止损单提交状态未知, 放弃该单(不重试以免重复委托) "
                        "local_id=%s symbol=%s side=%s quantity=%s",
                        order.local_id,
                        order.symbol,
                        order.side,
                        order.quantity,
                    )
                self._handle_stop_submit_failure(
                    order,
                    RuntimeError(f"止损单提交失败: {receipt.failure or '回执为空'}"),
                    failure_type=receipt.failure,
                )
                continue
            broker_order_id = str(receipt.primary)
            if self._record_stop_remap is not None:
                try:
                    self._record_stop_remap(order.local_id, broker_order_id)
                except Exception:  # noqa: BLE001
                    pass  # remap 记录失败不影响触发/不中断 run

    def _handle_stop_submit_failure(
        self, order: Any, exc: Exception, *, failure_type: str | None = None
    ) -> None:
        """止损单提交失败的统一处置: 通知策略, 并按失败分类决定是否重入簿.

        :param order: 本地止损单对象
        :param exc: 异常对象(用于 on_error payload)
        :param failure_type: 失败分类(``receipt.failure``): ``"rejected"`` /
            ``"unknown"`` / ``None``。``"rejected"`` 表示订单确定不存在, 重试安全;
            ``"unknown"`` 表示状态不可知(报文可能已到柜台), 重试即重复委托, 必须放弃;
            ``None`` 用于异常穿透路径(前置校验等), 保守不重试。

        旧参数 ``retry: bool`` 已废弃, 由 ``failure_type`` 取代——按失败分类决策
        比按调用点手工传 bool 更清晰且不易错。每次重试调用 ``_next_client_order_id()``
        生成新 ID, 柜台无从去重, 状态未知时重试即真实的重复委托。
        """
        order.submit_attempts += 1
        # 只有明确拒单("rejected")时才重试; 状态未知/None 一律放弃
        allow_retry = failure_type == "rejected"
        if allow_retry and order.submit_attempts < MAX_STOP_SUBMIT_ATTEMPTS:
            self._stop_book.register(order)  # 重入簿, 下 tick 重试
        self._notify_stop_error(exc, order)

    def _notify_error(self, exc: Exception, source: str, payload: Any) -> None:
        """通知策略 on_error(可选实现); 回调自身异常吞掉, 不影响主流程."""
        on_error = getattr(self._s, "on_error", None)
        if callable(on_error):
            try:
                on_error(exc, source, payload)
            except Exception:  # noqa: BLE001
                logger.error(
                    "on_error 回调自身抛出异常 (source=%s)",
                    source,
                    exc_info=True,
                    extra=build_log_extra(phase="strategy"),
                )

    def _notify_stop_error(self, exc: Exception, order: Any) -> None:
        """止损提交失败通知策略 on_error(可选实现), 异常吞掉不影响主流程."""
        self._notify_error(exc, "stop_trigger", order)

    def _handle_cancel_failure(
        self, broker_order_id: str, exc: Exception, symbol: str | None = None
    ) -> None:
        """撤单失败的统一处置: 留结果审计 + on_error, 不抛.

        **不做**「柜台拒绝即该单已终态、可当幂等成功」的推断: 核心无从判断这个
        400 是"已经撤过了"还是"这单不允许撤"。撤不掉的单会在下一轮 recovery 的
        `sync_open_orders` 里继续出现, 本身可自愈。

        ``symbol`` 可选: `cancel_order(order_id)` 单笔路径只有 order_id, 拿不到
        symbol, 不传即可(不为凑字段去反查); `cancel_all_orders` 有挂单快照,
        必须传, 与配对的 `record_cancel` 意图记录口径一致, 否则同一笔撤单两条
        审计记录里 symbol 一个有值一个恒为 None, 复盘时按 symbol 统计会漏数据。
        """
        reason = f"{type(exc).__name__}: {exc}"
        logger.warning(
            "撤单失败 [%s]: %s",
            broker_order_id,
            reason,
            exc_info=True,
        )
        record_cancel_failed(
            broker_order_id=broker_order_id,
            symbol=symbol,
            strategy_id=self._owner_strategy_id(),
            reason=reason,
        )
        self._notify_error(exc, "order_cancel", broker_order_id)

    def cancel_order(self, order_id: str) -> None:
        """取消指定订单(本地止损优先, 否则走柜台)."""
        if self._stop_book.cancel(str(order_id)):
            return
        # 意图记录留在调用前: 撤单失败时"我们尝试过"本身是审计要的信息,
        # 挪到调用后就丢了。结果由 _handle_cancel_failure 补一条。
        record_cancel(
            broker_order_id=str(order_id),
            strategy_id=self._owner_strategy_id(),
        )
        try:
            self._gw.cancel_order(str(order_id))
        except Exception as exc:  # noqa: BLE001 撤单失败不炸策略, 见 _handle_cancel_failure
            self._handle_cancel_failure(str(order_id), exc)

    def cancel_group(self, group_id: str) -> None:
        """撤销一个逻辑委托的全部腿（按 group_id）."""
        gid = str(group_id)
        if self._group_broker_ids is None:
            return
        for broker_order_id in self._group_broker_ids(gid):
            if broker_order_id:
                self.cancel_order(str(broker_order_id))

    def cancel_all_orders(self, symbol: str | None = None) -> None:
        """取消所有未完成订单(含本地止损); 单笔失败不中断整轮."""
        for order in self._stop_book.open_orders(symbol):
            self._stop_book.cancel(order.local_id)
        try:
            open_orders = list(self._gw.sync_open_orders())
        except Exception as exc:  # noqa: BLE001 查挂单失败不炸策略
            logger.warning("cancel_all_orders 查挂单失败: %s", exc, exc_info=True)
            self._notify_error(exc, "order_cancel_all", symbol)
            return
        attempted = 0
        failed = 0
        for order in open_orders:
            bid = getattr(order, "broker_order_id", "")
            order_symbol = getattr(order, "symbol", None)
            if symbol is not None and order_symbol != symbol:
                continue
            if not bid:
                continue
            attempted += 1
            record_cancel(
                broker_order_id=str(bid),
                symbol=order_symbol,
                strategy_id=self._owner_strategy_id(),
            )
            try:
                self._gw.cancel_order(str(bid))
            except Exception as exc:  # noqa: BLE001 逐单隔离: 一单失败不影响其余
                failed += 1
                self._handle_cancel_failure(str(bid), exc, symbol=order_symbol)
        if failed:
            logger.warning(
                "cancel_all_orders: 尝试撤销 %s 单, %s 单失败", attempted, failed
            )

    def capabilities(self) -> dict[str, Any]:
        """返回当前执行后端支持的能力标记."""
        return dict(self._submitter._get_execution_capabilities())

    def list_broker_extensions(self) -> tuple[str, ...]:
        """返回券商网关声明的扩展名（旧式网关未实现时为空）."""
        lister = getattr(self._gw, "list_broker_extensions", None)
        if not callable(lister):
            return ()
        return tuple(str(name) for name in lister())

    def get_broker_extension(self, name: str) -> Any:
        """按名取券商专有服务对象，经网关可选方法委托."""
        available = self.list_broker_extensions()
        getter = getattr(self._gw, "get_broker_extension", None)
        if not callable(getter) or name not in available:
            raise ValueError(f"券商扩展 {name!r} 不可用；可用扩展: {list(available)}")
        extension = getter(name)
        if extension is None:
            raise ValueError(f"券商扩展 {name!r} 返回空值；可用扩展: {list(available)}")
        return extension

    @property
    def state_cache(self) -> BrokerStateCache:
        """暴露底层状态缓存，便于测试/上层复用."""
        return self._cache
