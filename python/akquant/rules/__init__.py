"""品种级交易规则解析包.

核心符号集中从这里导出：``InstrumentSpec``、``TradeState``、
``InstrumentRuleResolver``、``resolve_instrument_spec``、``resolve_trade_state``、
``CNStockPriceLimitTable`` 等；旧导入 ``akquant.trading_rules`` 仍保留兼容。
"""

from __future__ import annotations

from typing import Any

from .config import (
    BUILTIN_BROKER_PROFILES,
    BrokerProfile,
    MarketRulesConfig,
    find_rule_table,
    resolve_broker_profile,
)
from .market import (
    CHINA_MARKET_TIMEZONES,
    DEFAULT_TICK_SIZE,
    DEFAULT_TICK_SIZE_BY_ASSET,
    default_tick_size,
)
from .models import (
    UNSET,
    ContractSpec,
    CostSpec,
    ExecutionPolicy,
    InstrumentIdentity,
    InstrumentRule,
    InstrumentSpec,
    RuleEntry,
    RuleScope,
    RuleSource,
    TradeState,
    TradingRuleSpec,
    ValidationFlags,
)
from .presets import PRODUCT_PRESETS
from .price_limits import derive_price_limits
from .resolver import (
    InstrumentRuleResolver,
    resolve_instrument_config,
    resolve_instrument_spec,
    validate_price_limit_pct,
)
from .state import resolve_trade_state, trade_state_reject_reason
from .tables.cn_futures import (
    CNFuturesRules,
    FuturesFeeRule,
    FuturesInstrumentTemplate,
    FuturesValidationRule,
)
from .tables.cn_options import CNOptionsRules, OptionsFeeRule
from .tables.cn_stock import (
    CNStockPriceLimitTable,
    CNStockRules,
    PriceLimitRule,
)

__all__ = [
    "UNSET",
    "BUILTIN_BROKER_PROFILES",
    "BrokerProfile",
    "CNFuturesRules",
    "CNOptionsRules",
    "CNStockPriceLimitTable",
    "CNStockRules",
    "CHINA_MARKET_TIMEZONES",
    "ContractSpec",
    "CostSpec",
    "DEFAULT_TICK_SIZE",
    "DEFAULT_TICK_SIZE_BY_ASSET",
    "ExecutionPolicy",
    "FuturesFeeRule",
    "FuturesInstrumentTemplate",
    "FuturesValidationRule",
    "InstrumentIdentity",
    "InstrumentRule",
    "InstrumentRuleResolver",
    "InstrumentSpec",
    "MarketRulesConfig",
    "MarketRulesResolver",
    "OptionsFeeRule",
    "PRODUCT_PRESETS",
    "PriceLimitRule",
    "RuleEntry",
    "RuleScope",
    "RuleSource",
    "TradeState",
    "TradingRuleSpec",
    "ValidationFlags",
    "default_tick_size",
    "derive_price_limits",
    "find_rule_table",
    "resolve_broker_profile",
    "resolve_instrument_config",
    "resolve_instrument_spec",
    "resolve_trade_state",
    "trade_state_reject_reason",
    "validate_price_limit_pct",
]


def __getattr__(name: str) -> Any:
    """按需导出 ``MarketRulesResolver``，避免 ``rules`` 与 ``order_rules`` 循环导入."""
    if name == "MarketRulesResolver":
        from ..order_rules import MarketRulesResolver

        globals()[name] = MarketRulesResolver
        return MarketRulesResolver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
