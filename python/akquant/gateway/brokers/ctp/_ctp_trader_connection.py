"""CTP 交易网关连接与登录回调 mixin.

从 ``gateway/brokers/ctp/native.py`` 拆出, 由 :class:`CTPTraderGateway` 继承:
前置连接、认证、登录、结算确认与断线回调, 以及 ``start`` 启动入口。
"""

from typing import TYPE_CHECKING, Any

from ....log import get_logger
from ._ctp_api import tdapi

logger = get_logger("gateway.ctp_native")


class _TraderConnectionMixin:
    """CTP 交易网关连接与登录回调(由 CTPTraderGateway 继承)."""

    if TYPE_CHECKING:
        api: Any
        app_id: str
        auth_code: str
        authenticated: bool
        broker_id: str
        connected: bool
        front_id: int
        front_url: str
        login_status: bool
        order_ref: int
        password: str
        ready_to_trade: bool
        req_id: int
        session_id: int
        user_id: str

        def _log_extra(self, *, symbol: str | None = None) -> dict[str, Any]: ...

    def start(self) -> None:
        """Start the CTP Trader API in a blocking way (should be run in a thread)."""
        logger.info(
            "Connecting native CTP trader gateway to %s",
            self.front_url,
            extra=self._log_extra(),
        )
        try:
            self.api = tdapi.CThostFtdcTraderApi.CreateFtdcTraderApi()
            self.api.RegisterFront(self.front_url)
            self.api.RegisterSpi(self)
            self.api.SubscribePrivateTopic(tdapi.THOST_TERT_QUICK)
            self.api.SubscribePublicTopic(tdapi.THOST_TERT_QUICK)
            self.api.Init()
            logger.info(
                "Native CTP trader API initialized; joining event loop",
                extra=self._log_extra(),
            )
            self.api.Join()
        except Exception:
            logger.exception(
                "Failed to start native CTP trader gateway",
                extra=self._log_extra(),
            )

    def OnFrontConnected(self) -> None:
        """Handle front connection event."""
        logger.info(
            "CTP trader front connected: %s",
            self.front_url,
            extra=self._log_extra(),
        )
        self.connected = True

        self.req_id += 1
        req = tdapi.CThostFtdcReqAuthenticateField()
        req.BrokerID = self.broker_id
        req.UserID = self.user_id
        req.AppID = self.app_id
        req.AuthCode = self.auth_code
        logger.info(
            "Requesting CTP trader authentication (req_id=%s)",
            self.req_id,
            extra=self._log_extra(),
        )
        if self.api:
            self.api.ReqAuthenticate(req, self.req_id)

    def OnRspAuthenticate(
        self,
        pRspAuthenticateField: Any,
        pRspInfo: Any,
        nRequestID: int,
        bIsLast: bool,
    ) -> None:
        """Handle authentication response."""
        if pRspInfo is not None and pRspInfo.ErrorID != 0:
            logger.error(
                "CTP trader authentication failed: error_id=%s msg=%s",
                pRspInfo.ErrorID,
                pRspInfo.ErrorMsg,
                extra=self._log_extra(),
            )
        else:
            logger.info(
                "CTP trader authentication succeeded",
                extra=self._log_extra(),
            )

        self.authenticated = True

        self.req_id += 1
        req = tdapi.CThostFtdcReqUserLoginField()
        req.BrokerID = self.broker_id
        req.UserID = self.user_id
        req.Password = self.password
        logger.info(
            "Requesting CTP trader user login (req_id=%s)",
            self.req_id,
            extra=self._log_extra(),
        )
        if self.api:
            self.api.ReqUserLogin(req, self.req_id)

    def OnRspUserLogin(
        self, pRspUserLogin: Any, pRspInfo: Any, nRequestID: int, bIsLast: bool
    ) -> None:
        """Handle login response."""
        if pRspInfo is not None and pRspInfo.ErrorID != 0:
            logger.error(
                "CTP trader login failed: error_id=%s msg=%s",
                pRspInfo.ErrorID,
                pRspInfo.ErrorMsg,
                extra=self._log_extra(),
            )
            return

        logger.info(
            "CTP trader login succeeded: trading_day=%s broker_id=%s user_id=%s",
            pRspUserLogin.TradingDay,
            pRspUserLogin.BrokerID,
            pRspUserLogin.UserID,
            extra=self._log_extra(),
        )
        self.login_status = True
        self.front_id = int(getattr(pRspUserLogin, "FrontID", 0) or 0)
        self.session_id = int(getattr(pRspUserLogin, "SessionID", 0) or 0)
        max_order_ref = str(getattr(pRspUserLogin, "MaxOrderRef", "")).strip()
        if max_order_ref.isdigit():
            self.order_ref = int(max_order_ref) + 1

        self.req_id += 1
        req = tdapi.CThostFtdcSettlementInfoConfirmField()
        req.BrokerID = self.broker_id
        req.InvestorID = self.user_id
        logger.info(
            "Confirming CTP settlement info",
            extra=self._log_extra(),
        )
        if self.api:
            self.api.ReqSettlementInfoConfirm(req, self.req_id)

    def OnRspSettlementInfoConfirm(
        self,
        pSettlementInfoConfirm: Any,
        pRspInfo: Any,
        nRequestID: int,
        bIsLast: bool,
    ) -> None:
        """Handle settlement info confirmation response."""
        if pRspInfo is not None and pRspInfo.ErrorID != 0:
            logger.error(
                "CTP settlement confirmation failed: %s",
                pRspInfo.ErrorMsg,
                extra=self._log_extra(),
            )
            self.ready_to_trade = False
        else:
            logger.info(
                "CTP settlement info confirmed",
                extra=self._log_extra(),
            )
            self.ready_to_trade = True

    def OnFrontDisconnected(self, nReason: int) -> None:
        """Handle front disconnection event."""
        # 系统级致命: 交易前置断开后无法下单/撤单, 实盘失去执行能力, 需人工立即介入
        # (CTP 会自动重连, 但重连成功前的委托意图无法送达)。
        logger.critical(
            "CTP trader front disconnected: reason=%s",
            nReason,
            extra=self._log_extra(),
        )
        self.connected = False
        self.login_status = False
        self.ready_to_trade = False
