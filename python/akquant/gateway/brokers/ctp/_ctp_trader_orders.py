"""CTP 交易网关报单、撤单与回报回调 mixin.

从 ``gateway/brokers/ctp/native.py`` 拆出, 由 :class:`CTPTraderGateway` 继承:
``insert_order`` / ``cancel_order``、异常分类, 以及委托与成交回报回调。
"""

import time
from typing import TYPE_CHECKING, Any, Callable

from ._ctp_api import tdapi


class _TraderOrderMixin:
    """CTP 交易网关报单、撤单与回报回调(由 CTPTraderGateway 继承)."""

    if TYPE_CHECKING:
        api: Any
        broker_id: str
        error_callback: Callable[[dict[str, Any]], None] | None
        front_id: int
        order_callback: Callable[[dict[str, Any]], None] | None
        order_ref: int
        order_ref_to_client_order_id: dict[str, str]
        order_ref_to_symbol: dict[str, str]
        req_id: int
        session_id: int
        trade_callback: Callable[[dict[str, Any]], None] | None
        user_id: str

        def can_trade(self) -> bool: ...

        def _make_broker_order_id(
            self, *, front_id: int, session_id: int, order_ref: str, order_sys_id: str
        ) -> str: ...

        def _map_ctp_offset_to_position_effect(self, raw_offset: Any) -> str: ...

        def _map_direction(self, raw_direction: Any) -> str: ...

        def _map_order_status(self, raw_status: Any) -> str: ...

        def _map_position_effect_to_ctp_offset(self, position_effect: str) -> Any: ...

        def _normalize_position_effect(self, position_effect: str | None) -> str: ...

        def _parse_broker_order_id(self, broker_order_id: str) -> dict[str, Any]: ...

        def _to_text(self, value: Any) -> str: ...

        def _trade_payload_from_ctp_trade(self, trade: Any) -> dict[str, Any]: ...

    def insert_order(
        self,
        *,
        client_order_id: str,
        symbol: str,
        side: str,
        quantity: float,
        price: float | None,
        order_type: str,
        time_in_force: str,
        position_effect: str = "auto",
    ) -> dict[str, Any]:
        """Send CTP order insert request."""
        if not self.can_trade():
            raise RuntimeError("CTP trader is not ready for trading")
        if self.api is None:
            raise RuntimeError("CTP trader API is not initialized")

        order_ref_text = str(self.order_ref)
        self.order_ref += 1
        self.order_ref_to_client_order_id[order_ref_text] = client_order_id
        self.order_ref_to_symbol[order_ref_text] = symbol

        request = tdapi.CThostFtdcInputOrderField()
        request.BrokerID = self.broker_id
        request.InvestorID = self.user_id
        request.ExchangeID = ""
        request.InstrumentID = symbol
        request.OrderRef = order_ref_text
        request.UserID = self.user_id
        request.Direction = (
            tdapi.THOST_FTDC_D_Buy
            if str(side).strip().lower() == "buy"
            else tdapi.THOST_FTDC_D_Sell
        )
        normalized_effect = self._normalize_position_effect(position_effect)
        request.CombOffsetFlag = self._map_position_effect_to_ctp_offset(
            normalized_effect
        )
        request.CombHedgeFlag = tdapi.THOST_FTDC_HF_Speculation
        request.VolumeTotalOriginal = int(max(1, round(quantity)))

        order_type_key = str(order_type).strip().lower()
        tif_key = str(time_in_force).strip().upper()
        if order_type_key == "market":
            request.OrderPriceType = tdapi.THOST_FTDC_OPT_AnyPrice
            request.LimitPrice = 0.0
            request.TimeCondition = tdapi.THOST_FTDC_TC_IOC
            request.VolumeCondition = tdapi.THOST_FTDC_VC_AV
        else:
            if price is None or price <= 0:
                raise ValueError("limit price must be positive for non-market orders")
            request.OrderPriceType = tdapi.THOST_FTDC_OPT_LimitPrice
            request.LimitPrice = float(price)
            if tif_key in {"IOC", "FAK", "FOK"}:
                request.TimeCondition = tdapi.THOST_FTDC_TC_IOC
                if tif_key == "FOK":
                    request.VolumeCondition = tdapi.THOST_FTDC_VC_CV
                else:
                    request.VolumeCondition = tdapi.THOST_FTDC_VC_AV
            else:
                request.TimeCondition = tdapi.THOST_FTDC_TC_GFD
                request.VolumeCondition = tdapi.THOST_FTDC_VC_AV

        request.MinVolume = 1
        request.ContingentCondition = tdapi.THOST_FTDC_CC_Immediately
        request.ForceCloseReason = tdapi.THOST_FTDC_FCC_NotForceClose
        request.IsAutoSuspend = 0
        request.UserForceClose = 0

        self.req_id += 1
        ret = self.api.ReqOrderInsert(request, self.req_id)
        if ret != 0:
            self.order_ref_to_client_order_id.pop(order_ref_text, None)
            self.order_ref_to_symbol.pop(order_ref_text, None)
            raise RuntimeError(f"ReqOrderInsert failed with code={ret}")
        return {
            "broker_order_id": self._make_broker_order_id(
                front_id=self.front_id,
                session_id=self.session_id,
                order_ref=order_ref_text,
                order_sys_id="",
            ),
            "order_ref": order_ref_text,
            "front_id": self.front_id,
            "session_id": self.session_id,
            "timestamp_ns": time.time_ns(),
        }

    def cancel_order(self, broker_order_id: str) -> None:
        """Send CTP cancel order request."""
        if not self.can_trade():
            raise RuntimeError("CTP trader is not ready for cancel requests")
        if self.api is None:
            raise RuntimeError("CTP trader API is not initialized")
        parsed = self._parse_broker_order_id(broker_order_id)
        order_ref = parsed.get("order_ref", "")
        if not order_ref:
            raise ValueError(f"invalid broker_order_id={broker_order_id}")
        request = tdapi.CThostFtdcInputOrderActionField()
        request.BrokerID = self.broker_id
        request.InvestorID = self.user_id
        request.OrderRef = order_ref
        request.FrontID = int(parsed.get("front_id") or self.front_id)
        request.SessionID = int(parsed.get("session_id") or self.session_id)
        request.ActionFlag = tdapi.THOST_FTDC_AF_Delete
        request.InstrumentID = self.order_ref_to_symbol.get(order_ref, "")
        self.req_id += 1
        ret = self.api.ReqOrderAction(request, self.req_id)
        if ret != 0:
            raise RuntimeError(f"ReqOrderAction failed with code={ret}")

    def classify_order_error(self, exc: BaseException) -> str:
        """将 CTP 异常分类为统一的失败类型.

        CTP 的所有 ``insert_order``/``cancel_order`` 异常都是**本地错误**,
        报文从未离开进程: CTP 真正的柜台拒单走 ``OnRspOrderInsert`` 异步回报,
        不经异常通道。因此这里的所有异常都归类为 ``NON_RETRYABLE``(明确拒单),
        而非 ``RETRYABLE``(状态未知)——报文确定没出去, 不会造成重复委托。

        常见错误码(``ReqOrderInsert``/``ReqOrderAction`` 返回值):
          - ``-2``: 未处理请求超过许可数(流控, 高频场景的常态)
          - ``-3``: 每秒发送请求数超过许可数(流控)
          - ``-1``: 网络连接失败(本地判定, 报文未出)
          - 其他: API 未就绪/参数错误等

        这是 ``gateway.order_errors.classify_gateway_error`` 探测的可选方法,
        用 ``getattr`` 调用, CTP 不实现它时会保守归入状态未知并打 CRITICAL,
        流控场景下会造成告警风暴——本方法消除该风暴。

        :param exc: ``insert_order``/``cancel_order`` 抛出的异常
        :return: ``"NON_RETRYABLE"``(确定拒单) 或 ``"RETRYABLE"``(状态未知,
            本实现不返回该值, 保留以兼容协议)
        """
        from ...broker_models import UnifiedErrorType

        # CTP 的异常都是本地错误, 全部归为明确拒单
        return UnifiedErrorType.NON_RETRYABLE.value

    def OnRspOrderInsert(
        self, pInputOrder: Any, pRspInfo: Any, nRequestID: int, bIsLast: bool
    ) -> None:
        """Handle order insert response."""
        if pRspInfo is None or pRspInfo.ErrorID == 0:
            return
        self._emit_rejected_order(
            input_order=pInputOrder,
            error_id=getattr(pRspInfo, "ErrorID", 0),
            error_msg=self._to_text(getattr(pRspInfo, "ErrorMsg", "")),
            source="OnRspOrderInsert",
        )

    def OnErrRtnOrderInsert(self, pInputOrder: Any, pRspInfo: Any) -> None:
        """Handle asynchronous order insert reject."""
        self._emit_rejected_order(
            input_order=pInputOrder,
            error_id=getattr(pRspInfo, "ErrorID", 0),
            error_msg=self._to_text(getattr(pRspInfo, "ErrorMsg", "")),
            source="OnErrRtnOrderInsert",
        )

    def OnRtnOrder(self, pOrder: Any) -> None:
        """Handle order return event."""
        order_ref = self._to_text(getattr(pOrder, "OrderRef", ""))
        order_sys_id = self._to_text(getattr(pOrder, "OrderSysID", "")).strip()
        front_id = int(getattr(pOrder, "FrontID", 0) or self.front_id)
        session_id = int(getattr(pOrder, "SessionID", 0) or self.session_id)
        payload = {
            "client_order_id": self.order_ref_to_client_order_id.get(order_ref, ""),
            "broker_order_id": self._make_broker_order_id(
                front_id=front_id,
                session_id=session_id,
                order_ref=order_ref,
                order_sys_id=order_sys_id,
            ),
            "symbol": self._to_text(getattr(pOrder, "InstrumentID", "")),
            "status": self._map_order_status(getattr(pOrder, "OrderStatus", "")),
            "filled_quantity": float(getattr(pOrder, "VolumeTraded", 0.0) or 0.0),
            "avg_fill_price": float(getattr(pOrder, "LimitPrice", 0.0) or 0.0),
            "reject_reason": self._to_text(getattr(pOrder, "StatusMsg", "")),
            "timestamp_ns": time.time_ns(),
            "order_ref": order_ref,
            "position_effect": self._map_ctp_offset_to_position_effect(
                getattr(pOrder, "CombOffsetFlag", "")
            ),
        }
        # 委托本身的方向/数量/价格: 回报里有才带(策略读挂单时用), 0 价(市价单)不带。
        direction = getattr(pOrder, "Direction", None)
        if direction not in (None, ""):
            payload["side"] = self._map_direction(direction)
        volume = float(getattr(pOrder, "VolumeTotalOriginal", 0.0) or 0.0)
        if volume > 0:
            payload["quantity"] = volume
        limit_price = float(getattr(pOrder, "LimitPrice", 0.0) or 0.0)
        if limit_price > 0:
            payload["price"] = limit_price
        if self.order_callback is not None:
            self.order_callback(payload)

    def OnRtnTrade(self, pTrade: Any) -> None:
        """Handle trade return event."""
        payload = self._trade_payload_from_ctp_trade(pTrade)
        if self.trade_callback is not None:
            self.trade_callback(payload)

    def _emit_rejected_order(
        self,
        *,
        input_order: Any,
        error_id: Any,
        error_msg: str,
        source: str,
    ) -> None:
        order_ref = self._to_text(getattr(input_order, "OrderRef", ""))
        broker_order_id = self._make_broker_order_id(
            front_id=self.front_id,
            session_id=self.session_id,
            order_ref=order_ref,
            order_sys_id="",
        )
        payload = {
            "client_order_id": self.order_ref_to_client_order_id.get(order_ref, ""),
            "broker_order_id": broker_order_id,
            "symbol": self._to_text(getattr(input_order, "InstrumentID", "")),
            "status": "rejected",
            "filled_quantity": 0.0,
            "avg_fill_price": float(getattr(input_order, "LimitPrice", 0.0) or 0.0),
            "reject_reason": error_msg,
            "timestamp_ns": time.time_ns(),
            "order_ref": order_ref,
            "error_code": str(error_id),
            "position_effect": self._map_ctp_offset_to_position_effect(
                getattr(input_order, "CombOffsetFlag", "")
            ),
        }
        if self.order_callback is not None:
            self.order_callback(payload)
        if self.error_callback is not None:
            self.error_callback(
                {
                    "event_type": "order_reject",
                    "source": source,
                    "broker_order_id": broker_order_id,
                    "client_order_id": payload["client_order_id"],
                    "symbol": payload["symbol"],
                    "error_code": str(error_id),
                    "error_message": error_msg,
                    "timestamp_ns": payload["timestamp_ns"],
                    "order_ref": order_ref,
                }
            )
