"""网关报单提交 mixin.

从 ``gateway/order_submitter.py`` 拆出, 由 :class:`BrokerOrderSubmitter` 继承:
缺省数量解析、回测模拟参数告警、委托类型归一, 以及逐腿报单与 ``submit_order``
主流程(前置校验 → 风控/下单前检查 → 拆腿 → 逐腿报单与映射登记)。
"""

from typing import TYPE_CHECKING, Any, Callable

from ..log import build_log_extra, get_logger
from ..pre_trade import take_pre_trade_exemption
from ._order_legs import (
    PositionEffectUnresolved,
    build_live_order_client_ids,
    resolve_live_order_legs,
    validate_live_order_client_ids,
)
from ._order_validation import _validate_price_tick
from .broker_models import (
    BrokerCapability,
    UnifiedOrderRequest,
    normalize_asset_type,
    validate_broker_extra,
    validate_execution_semantics,
)
from .broker_strategy_api import _resolve_symbol
from .order_audit import record_submit
from .order_receipt import OrderLeg, OrderReceipt

logger = get_logger("gateway.live")


class _OrderSubmitMixin:
    """报单解析、拆腿与逐腿提交(由 BrokerOrderSubmitter 继承)."""

    if TYPE_CHECKING:
        _bind_order_owner: Callable[[str, str, str], None]
        _can_submit_client_order: Callable[[str], bool]
        _next_client_order_id: Callable[[], str]
        _notify_strategy_error: Callable[[Any, Exception, str, Any], None]
        _payload_field: Callable[[Any, str], Any]
        _record_order_request: Callable[[str, Any], None]
        _resolve_trader_capabilities: Callable[[Any], BrokerCapability]
        _strategy: Any
        _sync_group_mapping: Callable[[str, str], None]
        _sync_order_id_mapping: Callable[[str, str], None]
        _trader_gateway: Any
        _warned_ignored_params: set[str]

        def _handle_place_order_failure(
            self,
            *,
            exc: Exception,
            request: UnifiedOrderRequest,
            owner_strategy_id: str,
            trace_id: str,
        ) -> str: ...

        def _reject_pre_submit(
            self,
            *,
            symbol: str,
            side: str,
            quantity: float,
            price: float | None,
            owner_strategy_id: str,
            reason: str,
        ) -> OrderReceipt: ...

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
        ) -> str | None: ...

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
