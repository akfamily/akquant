"""CTP 交易网关同步查询与查询回报 mixin.

从 ``gateway/brokers/ctp/native.py`` 拆出, 由 :class:`CTPTraderGateway` 继承:
账户 / 持仓 / 当日成交的同步查询(含流控重发与查询串行锁)及其回报回调。
"""

import time
from typing import TYPE_CHECKING, Any

from ._ctp_api import tdapi

#: CTP 查询请求函数的流控返回码: 遇到时等待后重发(查询每秒限 1 次)
QUERY_FLOW_CONTROL_CODES = {
    -2: "未处理请求超过许可数",
    -3: "每秒发送请求数超过许可数",
}
#: 一次查询最多发送的次数(含首次)
QUERY_MAX_ATTEMPTS = 5


class _TraderQueryMixin:
    """CTP 交易网关同步查询与查询回报(由 CTPTraderGateway 继承)."""

    if TYPE_CHECKING:
        api: Any
        broker_id: str
        req_id: int
        user_id: str
        _account_query_error: str
        _account_query_event: Any
        _account_query_result: dict[str, Any] | None
        _account_query_timeout_sec: float
        _position_query_error: str
        _position_query_event: Any
        _position_query_results: dict[tuple[str, str], dict[str, Any]]
        _position_query_timeout_sec: float
        _query_lock: Any
        _query_retry_interval_sec: float
        _trade_query_error: str
        _trade_query_event: Any
        _trade_query_results: list[dict[str, Any]]
        _trade_query_timeout_sec: float

        def can_trade(self) -> bool: ...

        def _map_position_date(self, raw_position_date: Any) -> str: ...

        def _map_position_direction(self, raw_direction: Any) -> str: ...

        def _to_text(self, value: Any) -> str: ...

        def _trade_payload_from_ctp_trade(self, trade: Any) -> dict[str, Any]: ...

    def query_account(self) -> dict[str, Any] | None:
        """Query the CTP trading account snapshot synchronously."""
        if not self.can_trade():
            raise RuntimeError("CTP trader is not ready for account queries")
        if self.api is None:
            raise RuntimeError("CTP trader API is not initialized")

        with self._query_lock:
            self._account_query_result = None
            self._account_query_error = ""
            self._account_query_event.clear()

            request = tdapi.CThostFtdcQryTradingAccountField()
            request.BrokerID = self.broker_id
            request.InvestorID = self.user_id

            self._send_query("ReqQryTradingAccount", request)
            if not self._account_query_event.wait(
                timeout=self._account_query_timeout_sec
            ):
                raise RuntimeError("CTP trading account query timed out")
            if self._account_query_error:
                raise RuntimeError(self._account_query_error)
            return self._account_query_result

    def query_positions(self, instrument_id: str | None = None) -> list[dict[str, Any]]:
        """Query and aggregate CTP investor positions synchronously."""
        if not self.can_trade():
            raise RuntimeError("CTP trader is not ready for position queries")
        if self.api is None:
            raise RuntimeError("CTP trader API is not initialized")

        with self._query_lock:
            self._position_query_results = {}
            self._position_query_error = ""
            self._position_query_event.clear()

            request = tdapi.CThostFtdcQryInvestorPositionField()
            request.BrokerID = self.broker_id
            request.InvestorID = self.user_id
            if instrument_id:
                request.InstrumentID = instrument_id

            self._send_query("ReqQryInvestorPosition", request)
            if not self._position_query_event.wait(
                timeout=self._position_query_timeout_sec
            ):
                raise RuntimeError("CTP investor position query timed out")
            if self._position_query_error:
                raise RuntimeError(self._position_query_error)
            return list(self._position_query_results.values())

    def query_trades_today(
        self, instrument_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Query today's trade fills from CTP synchronously."""
        if not self.can_trade():
            raise RuntimeError("CTP trader is not ready for trade queries")
        if self.api is None:
            raise RuntimeError("CTP trader API is not initialized")

        with self._query_lock:
            self._trade_query_results = []
            self._trade_query_error = ""
            self._trade_query_event.clear()

            request = tdapi.CThostFtdcQryTradeField()
            request.BrokerID = self.broker_id
            request.InvestorID = self.user_id
            if instrument_id:
                request.InstrumentID = instrument_id

            self._send_query("ReqQryTrade", request)
            if not self._trade_query_event.wait(timeout=self._trade_query_timeout_sec):
                raise RuntimeError("CTP trade query timed out")
            if self._trade_query_error:
                raise RuntimeError(self._trade_query_error)
            return list(self._trade_query_results)

    def _send_query(self, method: str, request: Any) -> None:
        """发出一个查询请求; 遇到流控返回码时等待后重发.

        CTP 查询每秒限 1 次, 超出时请求函数返回 ``-3``(未处理的请求过多时返回
        ``-2``), 报文没有发出, 重发是安全的。每隔 ``_query_retry_interval_sec`` 秒
        重发一次, 共发 ``QUERY_MAX_ATTEMPTS`` 次仍被流控则抛出; 其他非 0 返回码
        不重发, 立即抛出。调用方须持有 ``_query_lock``。

        :param method: 请求函数名, 如 ``"ReqQryInvestorPosition"``
        :param request: 请求结构体
        :raises RuntimeError: 请求没有发出
        """
        for attempt in range(1, QUERY_MAX_ATTEMPTS + 1):
            self.req_id += 1
            ret = getattr(self.api, method)(request, self.req_id)
            if ret == 0:
                return
            reason = QUERY_FLOW_CONTROL_CODES.get(ret)
            if reason is None:
                raise RuntimeError(f"{method} failed with code={ret}")
            if attempt == QUERY_MAX_ATTEMPTS:
                raise RuntimeError(
                    f"{method} failed with code={ret}({reason}), "
                    f"已发送 {QUERY_MAX_ATTEMPTS} 次"
                )
            time.sleep(self._query_retry_interval_sec)

    def OnRspQryTradingAccount(
        self,
        pTradingAccount: Any,
        pRspInfo: Any,
        nRequestID: int,
        bIsLast: bool,
    ) -> None:
        """Handle trading account query response."""
        _ = nRequestID
        error_id = (
            int(getattr(pRspInfo, "ErrorID", 0) or 0) if pRspInfo is not None else 0
        )
        if error_id:
            error_msg = self._to_text(getattr(pRspInfo, "ErrorMsg", ""))
            self._account_query_error = (
                f"CTP trading account query failed: {error_id} {error_msg}".strip()
            )
        if pTradingAccount is not None:
            self._account_query_result = {
                "account_id": self._to_text(
                    getattr(pTradingAccount, "AccountID", self.user_id)
                )
                or self.user_id,
                "equity": float(getattr(pTradingAccount, "Balance", 0.0) or 0.0),
                "cash": float(getattr(pTradingAccount, "Balance", 0.0) or 0.0),
                "available_cash": float(
                    getattr(pTradingAccount, "Available", 0.0) or 0.0
                ),
                "margin": float(getattr(pTradingAccount, "CurrMargin", 0.0) or 0.0),
                # 挂单冻结: 冻结保证金 + 冻结资金(期权权利金等) + 冻结手续费
                "frozen_cash": sum(
                    float(getattr(pTradingAccount, name, 0.0) or 0.0)
                    for name in ("FrozenMargin", "FrozenCash", "FrozenCommission")
                ),
                "unrealized_pnl": float(
                    getattr(pTradingAccount, "PositionProfit", 0.0) or 0.0
                ),
                "timestamp_ns": time.time_ns(),
            }
        if bIsLast:
            self._account_query_event.set()

    def OnRspQryInvestorPosition(
        self,
        pInvestorPosition: Any,
        pRspInfo: Any,
        nRequestID: int,
        bIsLast: bool,
    ) -> None:
        """Handle investor position query response."""
        _ = nRequestID
        error_id = (
            int(getattr(pRspInfo, "ErrorID", 0) or 0) if pRspInfo is not None else 0
        )
        if error_id:
            error_msg = self._to_text(getattr(pRspInfo, "ErrorMsg", ""))
            self._position_query_error = (
                f"CTP investor position query failed: {error_id} {error_msg}".strip()
            )
        if pInvestorPosition is not None:
            self._accumulate_position_query_row(pInvestorPosition)
        if bIsLast:
            self._position_query_event.set()

    def OnRspQryTrade(
        self,
        pTrade: Any,
        pRspInfo: Any,
        nRequestID: int,
        bIsLast: bool,
    ) -> None:
        """Handle trade query response."""
        _ = nRequestID
        error_id = (
            int(getattr(pRspInfo, "ErrorID", 0) or 0) if pRspInfo is not None else 0
        )
        if error_id:
            error_msg = self._to_text(getattr(pRspInfo, "ErrorMsg", ""))
            self._trade_query_error = (
                f"CTP trade query failed: {error_id} {error_msg}".strip()
            )
        if pTrade is not None:
            self._trade_query_results.append(self._trade_payload_from_ctp_trade(pTrade))
        if bIsLast:
            self._trade_query_event.set()

    def _accumulate_position_query_row(self, position: Any) -> None:
        symbol = self._to_text(getattr(position, "InstrumentID", ""))
        direction = self._map_position_direction(getattr(position, "PosiDirection", ""))
        if not symbol:
            return

        key = (symbol, direction)
        snapshot = self._position_query_results.get(
            key,
            {
                "symbol": symbol,
                "direction": direction,
                "quantity": 0.0,
                "available_quantity": 0.0,
                "today_quantity": 0.0,
                "yesterday_quantity": 0.0,
                "available_today_quantity": 0.0,
                "available_yesterday_quantity": 0.0,
                "avg_price": 0.0,
                "timestamp_ns": time.time_ns(),
            },
        )

        position_qty = float(getattr(position, "Position", 0.0) or 0.0)
        today_qty = float(getattr(position, "TodayPosition", 0.0) or 0.0)
        # YdPosition 是上日持仓, 当天平掉昨仓后不减少, 不能当作当前昨仓。当前昨仓 =
        # Position − TodayPosition: 今昨合并成一行的交易所直接成立; 今昨分行的
        # (上期所、能源中心)昨仓行 TodayPosition 为 0, 得到该行的 Position。
        # 行里今仓、上日持仓都没有时, 按 PositionDate 判断整行是不是今仓。
        previous_day_qty = float(getattr(position, "YdPosition", 0.0) or 0.0)
        if today_qty <= 0.0 and previous_day_qty <= 0.0:
            position_date = self._map_position_date(
                getattr(position, "PositionDate", "")
            )
            if position_date == "today":
                today_qty = position_qty
        yesterday_qty = max(position_qty - today_qty, 0.0)

        direction_frozen = float(
            getattr(
                position,
                "ShortFrozen" if direction == "Buy" else "LongFrozen",
                0.0,
            )
            or 0.0
        )
        today_frozen = float(getattr(position, "TodayFrozen", 0.0) or 0.0)
        yesterday_frozen = float(getattr(position, "YdFrozen", 0.0) or 0.0)
        if today_frozen <= 0.0 and yesterday_frozen <= 0.0 and direction_frozen > 0.0:
            allocated_yesterday_frozen = min(yesterday_qty, direction_frozen)
            allocated_today_frozen = min(
                today_qty,
                max(direction_frozen - allocated_yesterday_frozen, 0.0),
            )
            yesterday_frozen = allocated_yesterday_frozen
            today_frozen = allocated_today_frozen

        snapshot["quantity"] += position_qty
        snapshot["today_quantity"] += today_qty
        snapshot["yesterday_quantity"] += yesterday_qty
        snapshot["available_today_quantity"] += max(today_qty - today_frozen, 0.0)
        snapshot["available_yesterday_quantity"] += max(
            yesterday_qty - yesterday_frozen, 0.0
        )
        snapshot["available_quantity"] = (
            snapshot["available_today_quantity"]
            + snapshot["available_yesterday_quantity"]
        )

        price_candidates = (
            getattr(position, "PositionPrice", 0.0),
            getattr(position, "OpenPrice", 0.0),
            getattr(position, "SettlementPrice", 0.0),
        )
        for candidate in price_candidates:
            price_value = float(candidate or 0.0)
            if price_value > 0.0:
                snapshot["avg_price"] = price_value
                break

        # 占用保证金、持仓盈亏: 行里有才累加(今仓行、昨仓行各报各的), 没有就不设键。
        for field, attr in (
            ("margin", "UseMargin"),
            ("unrealized_pnl", "PositionProfit"),
        ):
            raw_value = getattr(position, attr, None)
            if raw_value is not None:
                snapshot[field] = float(snapshot.get(field, 0.0)) + float(raw_value)

        snapshot["timestamp_ns"] = time.time_ns()
        self._position_query_results[key] = snapshot
