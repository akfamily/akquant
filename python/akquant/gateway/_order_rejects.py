"""网关报单拒单派发与失败处置 mixin.

从 ``gateway/order_submitter.py`` 拆出, 由 :class:`BrokerOrderSubmitter` 继承:
风控/本地拒单与柜台拒单向策略派发 ``on_order`` + ``on_reject``, 以及柜台
报单失败时按明确拒单/状态未知分流处置。
"""

from typing import TYPE_CHECKING, Any, Callable

from ..akquant import OrderStatus
from ..log import build_log_extra, get_logger
from .broker_event_adapter import StrategyOrder
from .broker_models import (
    UnifiedOrderRequest,
)
from .order_audit import record_reject, record_submit_unknown
from .order_errors import classify_gateway_error, is_definite_reject
from .order_receipt import OrderReceipt

logger = get_logger("gateway.live")


class _OrderRejectsMixin:
    """拒单事件派发与报单失败处置(由 BrokerOrderSubmitter 继承)."""

    if TYPE_CHECKING:
        _broker_reject_seq: int
        _notify_strategy_error: Callable[[Any, Exception, str, Any], None]
        _risk_reject_seq: int
        _strategy: Any
        _trader_gateway: Any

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
