"""资产类型与期权字段的解析与规范化辅助.

从 :mod:`akquant.backtest.engine` 抽出的纯函数：把期权字段规范成可序列化、可被
规则解析器接受的形态，以及把字符串/枚举解析成引擎可用的枚举值。``engine`` 继续
以原名导出这些符号，外部导入与行为不变。
"""

import datetime as dt_module
from typing import Any, Dict, Optional, Tuple, Union

import pandas as pd

from ..akquant import AssetType, OptionMarginModel, SettlementType
from ..rules.models import UNSET
from ..sessions_config import parse_asset_type_name
from ..strategy import (
    InstrumentAssetTypeName,
    InstrumentOptionMarginModelName,
    InstrumentOptionTypeName,
    InstrumentSettlementMode,
)

_parse_asset_type_name = parse_asset_type_name


_ASSET_TYPE_ENUMS = {
    "stock": AssetType.Stock,
    "futures": AssetType.Futures,
    "fund": AssetType.Fund,
    "option": AssetType.Option,
}


def _parse_asset_type_enum(value: Any) -> AssetType:
    """把字符串或 ``AssetType`` 解析成枚举；无法识别时报 ValueError."""
    if isinstance(value, AssetType):
        return value
    return _ASSET_TYPE_ENUMS[parse_asset_type_name(value)]


def _normalize_expiry_date_yyyymmdd(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError("expiry_date does not support bool")
    if isinstance(value, int):
        yyyymmdd = value
    elif isinstance(value, pd.Timestamp):
        if pd.isna(value):
            raise ValueError("expiry_date timestamp is NaT")
        yyyymmdd = int(value.strftime("%Y%m%d"))
    elif isinstance(value, dt_module.datetime):
        yyyymmdd = int(value.date().strftime("%Y%m%d"))
    elif isinstance(value, dt_module.date):
        yyyymmdd = int(value.strftime("%Y%m%d"))
    elif isinstance(value, str):
        raise TypeError(
            "expiry_date no longer supports str, please use date/datetime/"
            "Timestamp/int(YYYYMMDD)"
        )
    else:
        raise TypeError(
            "expiry_date must be date/datetime/pandas.Timestamp/int(YYYYMMDD)"
        )
    text = str(yyyymmdd)
    if len(text) != 8 or not text.isdigit():
        raise ValueError(f"expiry_date must be YYYYMMDD, got: {value}")
    year = int(text[0:4])
    month = int(text[4:6])
    day = int(text[6:8])
    dt_module.date(year, month, day)
    return yyyymmdd


def _asset_type_to_upper_name(
    value: Union[str, AssetType],
) -> InstrumentAssetTypeName:
    parsed = _parse_asset_type_name(value)
    if parsed == "futures":
        return "FUTURES"
    if parsed == "fund":
        return "FUND"
    if parsed == "option":
        return "OPTION"
    return "STOCK"


def _option_type_to_upper_name(value: Any) -> Optional[InstrumentOptionTypeName]:
    if value is None:
        return None
    text = str(value).upper()
    if "CALL" in text:
        return "CALL"
    if "PUT" in text:
        return "PUT"
    raise ValueError(f"Unsupported option_type: {value}")


def _option_margin_model_to_upper_name(
    value: Any,
) -> Optional[InstrumentOptionMarginModelName]:
    if value is None:
        return None
    text = str(value).upper()
    if "VOL" in text and "ADJUST" in text:
        return "US_BROKER_SINGLE_LEG_VOL_ADJUSTED"
    if "US" in text and "BROKER" in text:
        return "US_BROKER_SINGLE_LEG"
    if "CHINA" in text and "SINGLE" in text:
        return "CHINA_SINGLE_LEG"
    if "RATIO" in text:
        return "RATIO"
    raise ValueError(f"Unsupported option_margin_model: {value}")


def _settlement_type_to_upper_name(value: Any) -> Optional[InstrumentSettlementMode]:
    if value is None:
        return None
    text = str(value).upper()
    if "FORCE" in text and "CLOSE" in text:
        return "FORCE_CLOSE"
    if "SETTLEMENT_PRICE" in text:
        return "SETTLEMENT_PRICE"
    if "PHYSICAL" in text:
        return "PHYSICAL"
    if "CASH" in text:
        return "CASH"
    raise ValueError(f"Unsupported settlement_type: {value}")


def _parse_option_type(val: Any) -> Any:
    """解析 ``option_type``: 接受 ``OptionType`` 枚举或 CALL/PUT 字符串."""
    if val is None:
        return None
    # OptionType might not be available in current binary
    try:
        from ..akquant import OptionType  # type: ignore

        if isinstance(val, str):
            normalized = val.strip().lower()
            if normalized == "call":
                return OptionType.Call
            if normalized == "put":
                return OptionType.Put
            raise ValueError(f"Unsupported option_type: {val}")
        if str(val).endswith(".Call"):
            return OptionType.Call
        if str(val).endswith(".Put"):
            return OptionType.Put
    except ImportError:
        pass
    if isinstance(val, str):
        normalized = val.strip().upper()
        if normalized == "CALL":
            return "CALL"
        if normalized == "PUT":
            return "PUT"
        raise ValueError(f"Unsupported option_type: {val}")
    text = str(val)
    if text.endswith(".Call"):
        return "CALL"
    if text.endswith(".Put"):
        return "PUT"
    return val


def _parse_option_margin_model(val: Any) -> Any:
    """解析 ``option_margin_model``: 返回 ``OptionMarginModel`` 枚举."""
    if val is None:
        return None
    if isinstance(val, OptionMarginModel):
        return val
    if isinstance(val, str):
        normalized = val.strip().upper()
        if normalized == "RATIO":
            return OptionMarginModel.Ratio
        if normalized == "CHINA_SINGLE_LEG":
            return OptionMarginModel.ChinaSingleLeg
        if normalized == "US_BROKER_SINGLE_LEG":
            return OptionMarginModel.USBrokerSingleLeg
        if normalized == "US_BROKER_SINGLE_LEG_VOL_ADJUSTED":
            return OptionMarginModel.USBrokerSingleLegVolAdjusted
    raise ValueError(f"Unsupported option_margin_model: {val}")


def _parse_settlement_type(
    val: Any,
) -> Tuple[Any, Optional[InstrumentSettlementMode]]:
    """解析 ``settlement_type``: 返回 ``(SettlementType, 模式名)``."""
    if val is None:
        return None, None
    if isinstance(val, SettlementType):
        return val, _settlement_type_to_upper_name(val)
    if isinstance(val, str):
        key = val.strip().lower()
        if key == "physical":
            return SettlementType.Physical, "PHYSICAL"
        if key in {"cash", "cash_last_price"}:
            return SettlementType.Cash, "CASH"
        if key in {"settlement_price", "cash_settlement_price"}:
            return SettlementType.Cash, "SETTLEMENT_PRICE"
        if key in {"force_close", "forceclose"}:
            return SettlementType.ForceClose, "FORCE_CLOSE"
        raise ValueError(f"Unsupported settlement_type: {val}")
    raise TypeError("settlement_type must be SettlementType or str")


def _normalize_option_for_spec(
    *,
    option_type: Any = UNSET,
    option_margin_model: Any = UNSET,
    strike_price: Any = UNSET,
    expiry_date: Any = UNSET,
    underlying_symbol: Any = UNSET,
    implied_volatility: Any = UNSET,
    reference_volatility: Any = UNSET,
    settlement_type: Any = UNSET,
    settlement_price: Any = UNSET,
) -> Dict[str, Any]:
    """把期权字段规范成可序列化、可被解析器接受的形态."""
    payload: Dict[str, Any] = {}
    if option_type is not UNSET and option_type is not None:
        payload["option_type"] = _option_type_to_upper_name(option_type)
    if option_margin_model is not UNSET and option_margin_model is not None:
        payload["option_margin_model"] = _option_margin_model_to_upper_name(
            option_margin_model
        )
    if strike_price is not UNSET and strike_price is not None:
        payload["strike_price"] = float(strike_price)
    if expiry_date is not UNSET and expiry_date is not None:
        payload["expiry_date"] = _normalize_expiry_date_yyyymmdd(expiry_date)
    if underlying_symbol is not UNSET and underlying_symbol is not None:
        payload["underlying_symbol"] = str(underlying_symbol)
    if implied_volatility is not UNSET and implied_volatility is not None:
        payload["implied_volatility"] = float(implied_volatility)
    if reference_volatility is not UNSET and reference_volatility is not None:
        payload["reference_volatility"] = float(reference_volatility)
    if settlement_type is not UNSET and settlement_type is not None:
        payload["settlement_type"] = _settlement_type_to_upper_name(settlement_type)
    if settlement_price is not UNSET and settlement_price is not None:
        payload["settlement_price"] = float(settlement_price)
    return payload
