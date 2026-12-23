"""把解析后的 ``InstrumentSpec`` 转为策略侧 ``InstrumentSnapshot``."""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any, Mapping, Optional, cast

from .models import InstrumentSpec


def _upper_name(value: Any) -> Optional[str]:
    if value is None:
        return None
    raw = value.value if isinstance(value, Enum) else value
    text = str(raw).split(".")[-1].strip().upper()
    if not text:
        return None
    if "_" in text:
        return text
    # pyo3 枚举的 ``str`` 形如 ``OptionMarginModel.ChinaSingleLeg``, 不含下划线.
    if "VOL" in text and "ADJUST" in text:
        return "US_BROKER_SINGLE_LEG_VOL_ADJUSTED"
    if "US" in text and "BROKER" in text:
        return "US_BROKER_SINGLE_LEG"
    if "CHINA" in text and "SINGLE" in text:
        return "CHINA_SINGLE_LEG"
    if "RATIO" in text:
        return "RATIO"
    if "CALL" in text:
        return "CALL"
    if "PUT" in text:
        return "PUT"
    if "FORCE" in text and "CLOSE" in text:
        return "FORCE_CLOSE"
    if "SETTLEMENT" in text and "PRICE" in text:
        return "SETTLEMENT_PRICE"
    if "CASH" in text:
        return "CASH"
    return text


def _expiry_yyyymmdd(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        return value.year * 10000 + value.month * 100 + value.day
    if isinstance(value, date):
        return value.year * 10000 + value.month * 100 + value.day
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def instrument_snapshot_from_spec(
    spec: InstrumentSpec,
    *,
    static_attrs: Optional[Mapping[str, Any]] = None,
    sell_odd_lot_exempt: bool = True,
    extra: Optional[Mapping[str, Any]] = None,
) -> Any:
    """把 ``InstrumentSpec`` 转为策略侧 ``InstrumentSnapshot``（回测/实盘共用）."""
    from ..strategy import InstrumentSnapshot

    option = dict(spec.contract.option or {})
    if extra:
        option.update(extra)
    return InstrumentSnapshot(
        symbol=spec.identity.symbol,
        asset_type=cast(Any, spec.identity.asset_type),
        multiplier=float(spec.contract.multiplier),
        margin_ratio=float(spec.trading.margin_ratio),
        tick_size=float(spec.contract.tick_size),
        lot_size=float(spec.contract.lot_size),
        min_quantity=spec.contract.min_quantity,
        quantity_step=spec.contract.quantity_step,
        sellable_after_days=int(spec.trading.sellable_after_days),
        option_margin_model=cast(Any, _upper_name(option.get("option_margin_model"))),
        option_type=cast(Any, _upper_name(option.get("option_type"))),
        strike_price=(
            float(option["strike_price"])
            if option.get("strike_price") is not None
            else None
        ),
        expiry_date=_expiry_yyyymmdd(option.get("expiry_date")),
        underlying_symbol=(
            str(option["underlying_symbol"])
            if option.get("underlying_symbol") is not None
            else None
        ),
        implied_volatility=(
            float(option["implied_volatility"])
            if option.get("implied_volatility") is not None
            else None
        ),
        reference_volatility=(
            float(option["reference_volatility"])
            if option.get("reference_volatility") is not None
            else None
        ),
        settlement_type=cast(Any, _upper_name(option.get("settlement_type"))),
        settlement_price=(
            float(option["settlement_price"])
            if option.get("settlement_price") is not None
            else None
        ),
        static_attrs=dict(static_attrs or {}),
        sell_odd_lot_exempt=sell_odd_lot_exempt,
    )
