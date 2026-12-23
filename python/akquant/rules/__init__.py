"""品种级交易规则解析包.

核心符号集中从这里导出：``InstrumentSpec``、``TradeState``、
``InstrumentRuleResolver``、``resolve_instrument_spec``、``resolve_trade_state``、
``CNStockPriceLimitTable`` 等；旧导入 ``akquant.trading_rules`` 仍保留兼容。
"""

from __future__ import annotations

from .models import (
    UNSET,
    ContractSpec,
    CostSpec,
    ExecutionPolicy,
    InstrumentIdentity,
    InstrumentSpec,
    RuleEntry,
    RuleScope,
    RuleSource,
    TradeState,
    TradingRuleSpec,
    ValidationFlags,
)
from .price_limits import derive_price_limits
from .resolver import (
    InstrumentRuleResolver,
    resolve_instrument_spec,
    validate_price_limit_pct,
)
from .state import resolve_trade_state, trade_state_reject_reason
from .tables.cn_stock import (
    CNStockPriceLimitTable,
    PriceLimitRule,
)

__all__ = [
    "UNSET",
    "CNStockPriceLimitTable",
    "ContractSpec",
    "CostSpec",
    "ExecutionPolicy",
    "InstrumentIdentity",
    "InstrumentRuleResolver",
    "InstrumentSpec",
    "PriceLimitRule",
    "RuleEntry",
    "RuleScope",
    "RuleSource",
    "TradeState",
    "TradingRuleSpec",
    "ValidationFlags",
    "derive_price_limits",
    "resolve_instrument_spec",
    "resolve_trade_state",
    "trade_state_reject_reason",
    "validate_price_limit_pct",
]
