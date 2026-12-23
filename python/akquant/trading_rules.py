"""品种级交易规则 (T+1/T+0) 的统一解析.

规则唯一来源是 ``InstrumentConfig.sellable_after_days`` (或预构建
``Instrument.sellable_after_days``). 解析优先级:

1. 品种显式配置: ``InstrumentConfig.sellable_after_days`` / 预构建 ``Instrument``
2. 运行级默认覆盖: ``run_backtest(default_sellable_after_days=...)``
3. 市场与资产类别默认: 中国内地市场 (CN) 的 STOCK/FUND 为 T+1, 其余市场与
   资产类别默认 T+0; 市场优先取显式 ``market``, 其次代码后缀, 最后才按时区兜底

``broker_profile`` 只负责费率与执行成本, 不再携带交易制度开关.
市场模型 (ChinaMarket / SimpleMarket) 与 T+1 解耦: 两者都按解析后的品种规则
执行可用持仓冻结/解冻, 市场模型只决定费率与品种规则口径。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional

# 只有股票与基金(含 ETF/可转债)支持 T+N; 期货/期权等恒为 T+0。
T1_SUPPORTED_ASSET_TYPES = frozenset({"STOCK", "FUND"})

# 中国内地交易所所在时区: 仅在既没有显式 market 也没有代码后缀时作为兜底。
CHINA_MARKET_TIMEZONES = frozenset(
    {"Asia/Shanghai", "Asia/Chongqing", "Asia/Harbin", "Asia/Urumqi", "PRC"}
)

# 市场归属: 决定默认交易制度 (T+1/T+0), 不等同于交易所。
VALID_MARKETS = frozenset({"CN", "HK", "US", "OTHER"})

# 代码后缀 -> 市场归属。
SYMBOL_SUFFIX_MARKETS: Mapping[str, str] = {
    ".SH": "CN",
    ".SS": "CN",
    ".SZ": "CN",
    ".BJ": "CN",
    ".HK": "HK",
    ".US": "US",
}

# 市场来源 (仅用于审计).
MARKET_SOURCE_EXPLICIT = "explicit_market"
MARKET_SOURCE_SYMBOL_SUFFIX = "symbol_suffix"
MARKET_SOURCE_TIMEZONE_FALLBACK = "timezone_fallback"

# 规则来源.
SOURCE_INSTRUMENT_CONFIG = "instrument_config"
SOURCE_INSTRUMENT_OBJECT = "instrument_object"
SOURCE_EXPLICIT_DEFAULT = "explicit_default"
SOURCE_MARKET_DEFAULT = "market_default"
SOURCE_TIMEZONE_FALLBACK = "timezone_fallback"
SOURCE_CHECKPOINT = "checkpoint"
# 兼容旧调用方: 旧的资产类别默认现在由市场默认承担。


def normalize_asset_type(value: Any) -> str:
    """把 AssetType 或字符串归一为 STOCK/FUTURES/FUND/OPTION."""
    if value is None:
        return "STOCK"
    if isinstance(value, str):
        text = value.strip().upper()
    else:
        name = getattr(value, "name", None)
        raw = name if isinstance(name, str) else getattr(value, "value", value)
        text = str(raw).strip().upper()
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    if text in {"FUTURE", "FUTURES"}:
        return "FUTURES"
    if text == "FUND":
        return "FUND"
    if text == "OPTION":
        return "OPTION"
    return "STOCK"


def normalize_market(value: Any) -> Optional[str]:
    """校验并归一化市场归属; ``None``/空串返回 ``None``, 非法值报错."""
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
    """按代码后缀推断市场归属 (如 ``600000.SH`` -> CN, ``00700.HK`` -> HK)."""
    text = str(symbol or "").strip().upper()
    if "." not in text:
        return None
    suffix = "." + text.rsplit(".", 1)[-1]
    return SYMBOL_SUFFIX_MARKETS.get(suffix)


def is_china_market_timezone(timezone: Optional[str]) -> bool:
    """是否为中国内地交易所时区 (仅在无显式 market/代码后缀时兜底)."""
    return str(timezone or "").strip() in CHINA_MARKET_TIMEZONES


def resolve_market(
    explicit_market: Any, symbol: str, timezone: Optional[str]
) -> tuple[str, str]:
    """解析市场归属, 返回 ``(market, market_source)``.

    优先级: 显式 ``market`` > 代码后缀 > 时区兜底 (中国时区 -> CN, 其余 OTHER).
    """
    market = normalize_market(explicit_market)
    if market is not None:
        return market, MARKET_SOURCE_EXPLICIT
    inferred = infer_market_from_symbol(symbol)
    if inferred is not None:
        return inferred, MARKET_SOURCE_SYMBOL_SUFFIX
    if is_china_market_timezone(timezone):
        return "CN", MARKET_SOURCE_TIMEZONE_FALLBACK
    return "OTHER", MARKET_SOURCE_TIMEZONE_FALLBACK


def market_default_sellable_after_days(asset_type: Any, market: str) -> int:
    """市场 + 资产类别默认规则: CN 的 STOCK/FUND 为 T+1, 其余一律 T+0."""
    asset = normalize_asset_type(asset_type)
    if asset not in T1_SUPPORTED_ASSET_TYPES:
        return 0
    normalized_market = normalize_market(market) or "OTHER"
    return 1 if normalized_market == "CN" else 0


def asset_class_default_sellable_after_days(
    asset_type: Any, timezone: Optional[str]
) -> int:
    """按代码后缀缺失时的时区兜底推导资产类别默认 (兼容旧调用)."""
    market, _ = resolve_market(None, "", timezone)
    return market_default_sellable_after_days(asset_type, market)


def _symbol_suffix(symbol: str) -> str:
    return f" (symbol={symbol})" if symbol else ""


def validate_sellable_after_days(
    asset_type: Any, value: Any, *, symbol: str = ""
) -> int:
    """校验 ``sellable_after_days``: 仅 0/1, 且只有 STOCK/FUND 支持 T+1."""
    asset = normalize_asset_type(asset_type)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            "InstrumentConfig.sellable_after_days must be int 0 (T+0) or 1 (T+1)"
            f"{_symbol_suffix(symbol)}; got {value!r}"
        )
    if value not in (0, 1):
        raise ValueError(
            "InstrumentConfig.sellable_after_days must be 0 (T+0) or 1 (T+1)"
            f"{_symbol_suffix(symbol)}; got {value} (T+2+ not yet supported)"
        )
    if asset not in T1_SUPPORTED_ASSET_TYPES and value != 0:
        raise ValueError(
            "InstrumentConfig.sellable_after_days=1 is only supported for "
            f"STOCK/FUND{_symbol_suffix(symbol)}; asset_type={asset} is always T+0"
        )
    return value


def validate_default_sellable_after_days(value: Any) -> int:
    """校验运行级默认 ``default_sellable_after_days``: 仅允许 int 0/1."""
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


@dataclass(frozen=True)
class InstrumentTradingRule:
    """单个品种解析后的交易规则."""

    symbol: str
    asset_type: str
    market: str
    market_source: str
    sellable_after_days: int
    source: str

    def to_dict(self) -> Dict[str, Any]:
        """序列化为可写入 ``resolved_config`` / checkpoint 的普通字典."""
        return {
            "symbol": self.symbol,
            "asset_type": self.asset_type,
            "market": self.market,
            "market_source": self.market_source,
            "sellable_after_days": self.sellable_after_days,
            "source": self.source,
        }


@dataclass(frozen=True)
class ResolvedInstrumentRules:
    """一次运行解析后的品种级交易规则集合 (不可变视图)."""

    default_sellable_after_days: Optional[int]
    default_source: str
    rules: Mapping[str, InstrumentTradingRule]

    def get(self, symbol: str) -> Optional[InstrumentTradingRule]:
        """取指定品种的已解析规则; 未登记返回 ``None``."""
        return self.rules.get(symbol)

    def sellable_after_days(
        self,
        symbol: str,
        asset_type: Any = "STOCK",
        *,
        market: Optional[str] = None,
        timezone: Optional[str] = None,
    ) -> int:
        """取指定品种的 ``sellable_after_days``; 未登记时按市场/默认解析."""
        rule = self.rules.get(symbol)
        if rule is not None:
            return rule.sellable_after_days
        return resolve_instrument_rule(
            symbol,
            asset_type,
            explicit=None,
            market=market,
            default_override=self.default_sellable_after_days,
            timezone=timezone,
        ).sellable_after_days

    def as_dict(self) -> Dict[str, Dict[str, Any]]:
        """按 symbol 序列化已解析规则."""
        return {sym: rule.to_dict() for sym, rule in self.rules.items()}

    def to_config_dict(self) -> Dict[str, Any]:
        """序列化为 ``resolved_config["instrument_rules"]`` 的形态."""
        return {
            "default_sellable_after_days": self.default_sellable_after_days,
            "default_source": self.default_source,
            "instruments": self.as_dict(),
        }


def resolve_instrument_rule(
    symbol: str,
    asset_type: Any,
    *,
    explicit: Optional[int] = None,
    market: Optional[str] = None,
    default_override: Optional[int] = None,
    timezone: Optional[str] = None,
    explicit_source: str = SOURCE_INSTRUMENT_CONFIG,
) -> InstrumentTradingRule:
    """解析单个品种的规则, 保留市场与来源以便审计与续跑.

    优先级: 显式 ``sellable_after_days`` > 运行级 ``default_override`` >
    市场/资产类别默认。
    """
    asset = normalize_asset_type(asset_type)
    resolved_market, market_source = resolve_market(market, symbol, timezone)
    if explicit is not None:
        days = validate_sellable_after_days(asset, explicit, symbol=symbol)
        source = explicit_source
    elif default_override is not None:
        value = validate_default_sellable_after_days(default_override)
        days = 0 if asset not in T1_SUPPORTED_ASSET_TYPES else value
        source = SOURCE_EXPLICIT_DEFAULT
    else:
        days = market_default_sellable_after_days(asset, resolved_market)
        source = (
            SOURCE_TIMEZONE_FALLBACK
            if market_source == MARKET_SOURCE_TIMEZONE_FALLBACK
            else SOURCE_MARKET_DEFAULT
        )
    return InstrumentTradingRule(
        symbol=symbol,
        asset_type=asset,
        market=resolved_market,
        market_source=market_source,
        sellable_after_days=days,
        source=source,
    )


def build_resolved_rules(
    rules: Iterable[InstrumentTradingRule],
    *,
    default_sellable_after_days: Optional[int],
    default_source: str,
) -> ResolvedInstrumentRules:
    """把逐品种规则汇总为不可变的 ``ResolvedInstrumentRules``."""
    return ResolvedInstrumentRules(
        default_sellable_after_days=(
            int(default_sellable_after_days)
            if default_sellable_after_days is not None
            else None
        ),
        default_source=default_source,
        rules={rule.symbol: rule for rule in rules},
    )
