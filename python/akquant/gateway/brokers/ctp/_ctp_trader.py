"""CTP 交易网关.

原 ``gateway/brokers/ctp/native.py`` 的 ``CTPTraderGateway`` 保留 ``__init__`` 与
基础访问器; 连接/登录回调、报单与回报、同步查询、字段映射拆入
``_ctp_trader_connection`` / ``_ctp_trader_orders`` / ``_ctp_trader_queries`` /
``_ctp_trader_mapping`` 四个 mixin。mixin 排在 SWIG 基类
``tdapi.CThostFtdcTraderSpi`` 之前, 回调方法覆盖基类的空桩。
"""

import threading
from typing import Any, Callable

from ....log import build_log_extra
from ._ctp_api import HAS_OPENCTP, tdapi
from ._ctp_trader_connection import _TraderConnectionMixin
from ._ctp_trader_mapping import _TraderMappingMixin
from ._ctp_trader_orders import _TraderOrderMixin
from ._ctp_trader_queries import _TraderQueryMixin


class CTPTraderGateway(
    _TraderConnectionMixin,
    _TraderOrderMixin,
    _TraderQueryMixin,
    _TraderMappingMixin,
    tdapi.CThostFtdcTraderSpi,
):  # type: ignore
    """
    CTP Trading Gateway.

    Handles connection, authentication, login, and settlement confirmation.
    """

    def __init__(
        self,
        front_url: str,
        broker_id: str = "9999",
        user_id: str = "",
        password: str = "",
        auth_code: str = "0000000000000000",
        app_id: str = "simnow_client_test",
    ):
        """
        Initialize the CTP Trader Gateway.

        :param front_url: CTP Front URL
        :param broker_id: Broker ID
        :param user_id: User ID
        :param password: Password
        :param auth_code: Authentication Code
        :param app_id: App ID
        """
        if not HAS_OPENCTP:
            raise ImportError(
                "openctp-ctp is not installed. Please run `pip install openctp-ctp`."
            )

        tdapi.CThostFtdcTraderSpi.__init__(self)
        self.front_url = front_url
        self.broker_id = broker_id
        self.user_id = user_id
        self.password = password
        self.auth_code = auth_code
        self.app_id = app_id

        self.api: Any = None
        self.req_id = 0
        self.connected = False
        self.authenticated = False
        self.login_status = False
        self.ready_to_trade = False
        self.front_id = 0
        self.session_id = 0
        self.order_ref = 1
        self.order_callback: Callable[[dict[str, Any]], None] | None = None
        self.trade_callback: Callable[[dict[str, Any]], None] | None = None
        self.error_callback: Callable[[dict[str, Any]], None] | None = None
        self.order_ref_to_client_order_id: dict[str, str] = {}
        self.order_ref_to_symbol: dict[str, str] = {}
        self._account_query_timeout_sec = 2.0
        self._account_query_event = threading.Event()
        self._account_query_result: dict[str, Any] | None = None
        self._account_query_error = ""
        self._position_query_timeout_sec = 2.0
        self._position_query_event = threading.Event()
        self._position_query_results: dict[tuple[str, str], dict[str, Any]] = {}
        self._position_query_error = ""
        self._trade_query_timeout_sec = 2.0
        self._trade_query_event = threading.Event()
        self._trade_query_results: list[dict[str, Any]] = []
        self._trade_query_error = ""
        # 查询串行: 恢复线程与策略线程都会查询, 而每类查询的结果字段只有一份, 且
        # CTP 查询每秒限 1 次。同一时刻只允许一个查询在途(从发出到收完回报)。
        self._query_lock = threading.Lock()
        self._query_retry_interval_sec = 1.0

    def _log_extra(self, *, symbol: str | None = None) -> dict[str, Any]:
        return build_log_extra(phase="gateway", symbol=symbol)

    def set_order_handler(self, callback: Callable[[dict[str, Any]], None]) -> None:
        """Set native order event handler."""
        self.order_callback = callback

    def set_trade_handler(self, callback: Callable[[dict[str, Any]], None]) -> None:
        """Set native trade event handler."""
        self.trade_callback = callback

    def set_error_handler(self, callback: Callable[[dict[str, Any]], None]) -> None:
        """Set native error event handler."""
        self.error_callback = callback

    def can_trade(self) -> bool:
        """Return whether the trader channel is ready for order requests."""
        return self.connected and self.login_status and self.ready_to_trade
