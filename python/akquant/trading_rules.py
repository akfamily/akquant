"""品种级交易规则兼容出口; 新代码请使用 ``akquant.rules``.

本模块保留旧的扁平导入路径（``InstrumentTradingRule`` /
``ResolvedInstrumentRules`` / ``resolve_instrument_rule`` 等），旧代码无需改动
即可继续导入使用；新代码请直接从 ``akquant.rules`` 导入 ``InstrumentSpec``、
``InstrumentRuleResolver``、``resolve_instrument_spec``、``resolve_trade_state``、
``CNStockPriceLimitTable`` 等核心符号。``resolve_instrument_rule`` 是
``resolve_instrument_spec`` 的薄封装：委托其解析 T+N 规则，再把结果映射回
旧的 ``InstrumentTradingRule`` 结构。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional

from .rules.market import (
    CHINA_MARKET_TIMEZONES as CHINA_MARKET_TIMEZONES,
)
from .rules.market import (
    MARKET_SOURCE_EXPLICIT as MARKET_SOURCE_EXPLICIT,
)
from .rules.market import (
    MARKET_SOURCE_SYMBOL_SUFFIX as MARKET_SOURCE_SYMBOL_SUFFIX,
)
from .rules.market import (
    MARKET_SOURCE_TIMEZONE_FALLBACK as MARKET_SOURCE_TIMEZONE_FALLBACK,
)
from .rules.market import (
    SYMBOL_SUFFIX_MARKETS as SYMBOL_SUFFIX_MARKETS,
)
from .rules.market import (
    T1_SUPPORTED_ASSET_TYPES as T1_SUPPORTED_ASSET_TYPES,
)
from .rules.market import (
    VALID_MARKETS as VALID_MARKETS,
)
from .rules.market import (
    infer_market_from_symbol as infer_market_from_symbol,
)
from .rules.market import (
    is_china_market_timezone as is_china_market_timezone,
)
from .rules.market import (
    market_default_sellable_after_days,
    resolve_market,
)
from .rules.market import (
    normalize_asset_type as normalize_asset_type,
)
from .rules.market import (
    normalize_market as normalize_market,
)
from .rules.market import (
    validate_default_sellable_after_days as validate_default_sellable_after_days,
)
from .rules.market import (
    validate_sellable_after_days as validate_sellable_after_days,
)
from .rules.models import RuleSource
from .rules.resolver import resolve_instrument_spec

SOURCE_INSTRUMENT_CONFIG = RuleSource.INSTRUMENT_CONFIG.value
SOURCE_INSTRUMENT_OBJECT = RuleSource.INSTRUMENT_OBJECT.value
SOURCE_EXPLICIT_DEFAULT = RuleSource.EXPLICIT_DEFAULT.value
SOURCE_MARKET_DEFAULT = RuleSource.MARKET_DEFAULT.value
SOURCE_TIMEZONE_FALLBACK = RuleSource.TIMEZONE_FALLBACK.value
SOURCE_CHECKPOINT = RuleSource.CHECKPOINT.value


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


def asset_class_default_sellable_after_days(
    asset_type: Any, timezone: Optional[str]
) -> int:
    """按代码后缀缺失时的时区兜底推导资产类别默认 (兼容旧调用)."""
    market, _ = resolve_market(None, "", timezone)
    return market_default_sellable_after_days(asset_type, market)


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
    """解析单个品种的规则, 保留市场与来源以便审计与续跑."""
    spec = resolve_instrument_spec(
        symbol,
        asset_type,
        market=market,
        sellable_after_days=(explicit if explicit is not None else None),
        default_sellable_after_days=default_override,
        timezone=timezone,
        explicit_sellable_source=explicit_source,
    )
    return InstrumentTradingRule(
        symbol=symbol,
        asset_type=spec.identity.asset_type,
        market=spec.identity.market,
        market_source=spec.sources["market"],
        sellable_after_days=spec.trading.sellable_after_days,
        source=spec.sources["sellable_after_days"],
    )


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
