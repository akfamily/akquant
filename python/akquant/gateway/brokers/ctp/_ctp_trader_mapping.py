"""CTP 交易网关字段映射 mixin.

从 ``gateway/brokers/ctp/native.py`` 拆出, 由 :class:`CTPTraderGateway` 继承:
委托号与券商委托号互转, 订单状态、方向、开平、今昨仓的码表映射与成交负载构造。
"""

import time
from typing import TYPE_CHECKING, Any

from ._ctp_api import tdapi


class _TraderMappingMixin:
    """CTP 字段映射与委托号辅助(由 CTPTraderGateway 继承)."""

    if TYPE_CHECKING:
        front_id: int
        order_ref_to_client_order_id: dict[str, str]
        session_id: int

    def _make_broker_order_id(
        self,
        *,
        front_id: int,
        session_id: int,
        order_ref: str,
        order_sys_id: str,
    ) -> str:
        base = f"ctp-{front_id}-{session_id}-{order_ref}"
        if order_sys_id:
            return f"{base}-{order_sys_id}"
        return base

    def _parse_broker_order_id(self, broker_order_id: str) -> dict[str, Any]:
        text = str(broker_order_id).strip()
        parts = text.split("-")
        if len(parts) < 4 or parts[0] != "ctp":
            return {}
        return {
            "front_id": int(parts[1]) if parts[1].isdigit() else self.front_id,
            "session_id": int(parts[2]) if parts[2].isdigit() else self.session_id,
            "order_ref": parts[3],
            "order_sys_id": "-".join(parts[4:]) if len(parts) > 4 else "",
        }

    def _map_order_status(self, raw_status: Any) -> str:
        key = self._to_text(raw_status)
        status_map = {
            "0": "filled",
            "1": "partially_filled",
            "2": "partially_filled",
            "3": "submitted",
            "4": "submitted",
            "5": "cancelled",
            "a": "submitted",
            "b": "submitted",
            "c": "submitted",
        }
        if key in status_map:
            return status_map[key]
        return key.lower() if key else "submitted"

    def _map_direction(self, raw_direction: Any) -> str:
        key = self._to_text(raw_direction)
        if key in {"0", "buy", "b"}:
            return "Buy"
        if key in {"1", "sell", "s"}:
            return "Sell"
        return str(raw_direction)

    def _map_position_direction(self, raw_direction: Any) -> str:
        key = self._to_text(raw_direction).lower()
        long_key = self._to_text(getattr(tdapi, "THOST_FTDC_PD_Long", "2")).lower()
        short_key = self._to_text(getattr(tdapi, "THOST_FTDC_PD_Short", "3")).lower()
        if key in {long_key, "2", "long", "buy"}:
            return "Buy"
        if key in {short_key, "3", "short", "sell"}:
            return "Sell"
        return self._map_direction(raw_direction)

    def _map_position_date(self, raw_position_date: Any) -> str:
        key = self._to_text(raw_position_date).lower()
        today_key = self._to_text(getattr(tdapi, "THOST_FTDC_PSD_Today", "1")).lower()
        history_key = self._to_text(
            getattr(tdapi, "THOST_FTDC_PSD_History", "2")
        ).lower()
        if key in {today_key, "1", "today"}:
            return "today"
        if key in {history_key, "2", "history", "yesterday"}:
            return "yesterday"
        return ""

    def _trade_payload_from_ctp_trade(self, trade: Any) -> dict[str, Any]:
        order_ref = self._to_text(getattr(trade, "OrderRef", ""))
        order_sys_id = self._to_text(getattr(trade, "OrderSysID", "")).strip()
        front_id = int(getattr(trade, "FrontID", 0) or self.front_id)
        session_id = int(getattr(trade, "SessionID", 0) or self.session_id)
        return {
            "trade_id": self._to_text(getattr(trade, "TradeID", "")),
            "broker_order_id": self._make_broker_order_id(
                front_id=front_id,
                session_id=session_id,
                order_ref=order_ref,
                order_sys_id=order_sys_id,
            ),
            "client_order_id": self.order_ref_to_client_order_id.get(order_ref, ""),
            "symbol": self._to_text(getattr(trade, "InstrumentID", "")),
            "side": self._map_direction(getattr(trade, "Direction", "")),
            "quantity": float(getattr(trade, "Volume", 0.0) or 0.0),
            "price": float(getattr(trade, "Price", 0.0) or 0.0),
            "timestamp_ns": time.time_ns(),
            "order_ref": order_ref,
            "position_effect": self._map_ctp_offset_to_position_effect(
                getattr(trade, "OffsetFlag", "")
            ),
        }

    def _normalize_position_effect(self, position_effect: str | None) -> str:
        normalized = str(position_effect or "auto").strip().lower()
        if normalized not in {
            "auto",
            "open",
            "close",
            "close_today",
            "close_yesterday",
        }:
            raise ValueError(
                "position_effect must be one of: auto, open, close, "
                "close_today, close_yesterday"
            )
        return normalized

    def _map_position_effect_to_ctp_offset(self, position_effect: str) -> Any:
        mapping = {
            "auto": getattr(tdapi, "THOST_FTDC_OF_Open", "0"),
            "open": getattr(tdapi, "THOST_FTDC_OF_Open", "0"),
            "close": getattr(tdapi, "THOST_FTDC_OF_Close", "1"),
            "close_today": getattr(tdapi, "THOST_FTDC_OF_CloseToday", "3"),
            "close_yesterday": getattr(tdapi, "THOST_FTDC_OF_CloseYesterday", "4"),
        }
        return mapping[position_effect]

    def _map_ctp_offset_to_position_effect(self, raw_offset: Any) -> str:
        key = self._to_text(raw_offset)
        mapping = {
            self._to_text(getattr(tdapi, "THOST_FTDC_OF_Open", "0")): "open",
            self._to_text(getattr(tdapi, "THOST_FTDC_OF_Close", "1")): "close",
            self._to_text(
                getattr(tdapi, "THOST_FTDC_OF_CloseToday", "3")
            ): "close_today",
            self._to_text(
                getattr(tdapi, "THOST_FTDC_OF_CloseYesterday", "4")
            ): "close_yesterday",
            "open": "open",
            "close": "close",
            "closetoday": "close_today",
            "close_today": "close_today",
            "closeyesterday": "close_yesterday",
            "close_yesterday": "close_yesterday",
        }
        return mapping.get(key.lower(), "auto")

    def _to_text(self, value: Any) -> str:
        if isinstance(value, bytes):
            try:
                return value.decode("gbk", errors="ignore").strip()
            except Exception:
                return value.decode("utf-8", errors="ignore").strip()
        return str(value).strip()
