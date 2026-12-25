from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

from ..execution.asset_type import normalize_asset_type as _normalize_asset_type

T1_SUPPORTED_ASSET_TYPES = frozenset({"STOCK", "FUND"})
#: 中国市场时区(IANA 名与别名), 与 Rust ``CHINA_TZ_NAMES`` 保持一致。
CHINA_MARKET_TIMEZONES = frozenset(
    {
        "Asia/Shanghai",
        "Asia/Chongqing",
        "Asia/Chungking",
        "Asia/Harbin",
        "Asia/Urumqi",
        "PRC",
    }
)
#: 缺省最小变动价位: 按规范化资产类型覆盖, 未列出的用 ``0.01``。
DEFAULT_TICK_SIZE = 0.01
DEFAULT_TICK_SIZE_BY_ASSET: Mapping[str, float] = {
    "FUND": 0.001,
    "OPTION": 0.0001,
}
VALID_MARKETS = frozenset({"CN", "HK", "US", "OTHER"})
SYMBOL_SUFFIX_MARKETS: Mapping[str, str] = {
    ".SH": "CN",
    ".SS": "CN",
    ".SZ": "CN",
    ".BJ": "CN",
    ".HK": "HK",
    ".US": "US",
}
VALID_BOARDS = frozenset({"main", "star", "chinext", "bse", "fund", "bond", "other"})
MARKET_SOURCE_EXPLICIT = "explicit_market"
MARKET_SOURCE_SYMBOL_SUFFIX = "symbol_suffix"
MARKET_SOURCE_TIMEZONE_FALLBACK = "timezone_fallback"
BOARD_SOURCE_EXPLICIT = "explicit_board"
BOARD_SOURCE_SYMBOL_PREFIX = "symbol_prefix"
BOARD_SOURCE_NONE = "none"


def normalize_asset_type(value: Any) -> str:
    """规范化资产类型为 CANONICAL 大写名，未知值回退为 STOCK."""
    name = _normalize_asset_type(value)
    if name == "future":
        return "FUTURES"
    if name == "fund":
        return "FUND"
    if name == "option":
        return "OPTION"
    if name == "stock":
        return "STOCK"
    return "STOCK"


def default_tick_size(asset_type: Any) -> float:
    """按规范化资产类型返回缺省最小变动价位(单一来源)."""
    return DEFAULT_TICK_SIZE_BY_ASSET.get(
        normalize_asset_type(asset_type), DEFAULT_TICK_SIZE
    )


def normalize_market(value: Any) -> Optional[str]:
    """规范化市场代码，空值返回 None，非法值抛 ValueError."""
    if value is None:
        return None
    text = str(value).strip().upper()
    if not text:
        return None
    if text not in VALID_MARKETS:
        available = ", ".join(sorted(VALID_MARKETS))
        raise ValueError(f"Unsupported market: {value!r}; expected one of: {available}")
    return text


def infer_market_from_symbol(symbol: str) -> Optional[str]:
    """按标的代码后缀推断市场."""
    text = str(symbol or "").strip().upper()
    if "." not in text:
        return None
    suffix = "." + text.rsplit(".", 1)[-1]
    return SYMBOL_SUFFIX_MARKETS.get(suffix)


def is_china_market_timezone(timezone: Optional[str]) -> bool:
    """判断时区是否属于中国市场时区."""
    return str(timezone or "").strip() in CHINA_MARKET_TIMEZONES


def resolve_market(
    explicit_market: Any, symbol: str, timezone: Optional[str]
) -> Tuple[str, str]:
    """按显式市场、代码后缀、时区的优先级解析市场及来源."""
    market = normalize_market(explicit_market)
    if market is not None:
        return market, MARKET_SOURCE_EXPLICIT
    inferred = infer_market_from_symbol(symbol)
    if inferred is not None:
        return inferred, MARKET_SOURCE_SYMBOL_SUFFIX
    if is_china_market_timezone(timezone):
        return "CN", MARKET_SOURCE_TIMEZONE_FALLBACK
    return "OTHER", MARKET_SOURCE_TIMEZONE_FALLBACK


def normalize_board(value: Any) -> Optional[str]:
    """规范化板块名称，空值返回 None，非法值抛 ValueError."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    if text not in VALID_BOARDS:
        available = ", ".join(sorted(VALID_BOARDS))
        raise ValueError(f"Unsupported board: {value!r}; expected one of: {available}")
    return text


def infer_board(symbol: str, market: str) -> Optional[str]:
    """按 A 股代码前缀推断板块."""
    if normalize_market(market) != "CN":
        return None
    code = str(symbol).split(".")[0].strip()
    if not code.isdigit():
        return None
    if code.startswith(("688", "689")):
        return "star"
    if code.startswith(("300", "301")):
        return "chinext"
    if code.startswith("920") or (len(code) == 6 and code[0] in ("4", "8")):
        return "bse"
    if code.startswith(("600", "601", "603", "605", "000", "001", "002", "003")):
        return "main"
    if code.startswith("5") or code.startswith(("15", "16", "18")):
        return "fund"
    if code.startswith(("11", "12", "13")):
        return "bond"
    return None


def resolve_board(
    explicit_board: Any, symbol: str, market: str
) -> Tuple[Optional[str], str]:
    """按显式板块优先于代码前缀的规则解析板块及来源."""
    board = normalize_board(explicit_board)
    if board is not None:
        return board, BOARD_SOURCE_EXPLICIT
    inferred = infer_board(symbol, market)
    if inferred is not None:
        return inferred, BOARD_SOURCE_SYMBOL_PREFIX
    return None, BOARD_SOURCE_NONE


def infer_asset_type(symbol: str, market: str, board: Optional[str]) -> Optional[str]:
    """按板块/市场推断资产类型；无法判断返回 None.

    ``market="OTHER"`` 可能是时区兜底结果（代码没有可识别的交易所后缀），
    无法据此确定资产类型，因此只有明确的 HK/US 市场才推断为 STOCK。
    """
    if board in {"fund", "bond"}:
        return "FUND"
    if board in {"main", "star", "chinext", "bse"}:
        return "STOCK"
    if normalize_market(market) in {"HK", "US"}:
        return "STOCK"
    return None


def infer_exchange(symbol: str, market: str) -> Optional[str]:
    """按代码后缀或市场推断交易所."""
    text = str(symbol or "").strip().upper()
    suffix = "." + text.rsplit(".", 1)[-1] if "." in text else ""
    if suffix in {".SH", ".SS"}:
        return "SSE"
    if suffix == ".SZ":
        return "SZSE"
    if suffix == ".BJ":
        return "BSE"
    if suffix == ".HK" or normalize_market(market) == "HK":
        return "HKEX"
    return None


def market_default_sellable_after_days(asset_type: Any, market: str) -> int:
    """返回资产类型与市场的默认卖出后可卖天数."""
    asset = normalize_asset_type(asset_type)
    if asset not in T1_SUPPORTED_ASSET_TYPES:
        return 0
    normalized_market = normalize_market(market) or "OTHER"
    return 1 if normalized_market == "CN" else 0


def validate_sellable_after_days(
    asset_type: Any, value: Any, *, symbol: str = ""
) -> int:
    """校验品种级 sellable_after_days 配置并返回合法值."""
    asset = normalize_asset_type(asset_type)
    suffix = f" (symbol={symbol})" if symbol else ""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            "InstrumentConfig.sellable_after_days must be int 0 (T+0) or 1 (T+1)"
            f"{suffix}; got {value!r}"
        )
    if value not in (0, 1):
        raise ValueError(
            "InstrumentConfig.sellable_after_days must be 0 (T+0) or 1 (T+1)"
            f"{suffix}; got {value} (T+2+ not yet supported)"
        )
    if asset not in T1_SUPPORTED_ASSET_TYPES and value != 0:
        raise ValueError(
            "InstrumentConfig.sellable_after_days=1 is only supported for "
            f"STOCK/FUND{suffix}; asset_type={asset} is always T+0"
        )
    return value


def validate_default_sellable_after_days(value: Any) -> int:
    """校验全局默认 default_sellable_after_days 配置并返回合法值."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"default_sellable_after_days must be int 0 (T+0) or 1 (T+1); got {value!r}"
        )
    if value not in (0, 1):
        raise ValueError(
            "default_sellable_after_days must be 0 (T+0) or 1 (T+1); "
            f"got {value} (T+2+ not yet supported)"
        )
    return value
