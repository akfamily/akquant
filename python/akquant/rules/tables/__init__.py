"""内置生效日期规则表."""

from typing import Any, Mapping

from .cn_futures import (
    CN_FUTURES_RULES_VERSION,
    CNFuturesRules,
    FuturesFeeRule,
    FuturesInstrumentTemplate,
    FuturesValidationRule,
)
from .cn_options import CN_OPTIONS_RULES_VERSION, CNOptionsRules, OptionsFeeRule
from .cn_stock import (
    CNStockPriceLimitTable,
    CNStockRules,
    PriceLimitRule,
)


def rule_table_from_dict(payload: Mapping[str, Any]) -> Any:
    """从 ``to_dict`` 结果重建内置规则表."""
    if not isinstance(payload, Mapping):
        raise TypeError(
            f"rule table payload must be a mapping, got {type(payload).__name__}"
        )
    table_type = str(payload.get("type", "")).strip()
    if table_type == "cn_stock":
        return CNStockRules.from_dict(payload)
    if table_type == "cn_futures":
        return CNFuturesRules.from_dict(payload)
    if table_type == "cn_options":
        return CNOptionsRules.from_dict(payload)
    raise ValueError(f"Unknown rule table type: {table_type!r}")


__all__ = [
    "CN_FUTURES_RULES_VERSION",
    "CN_OPTIONS_RULES_VERSION",
    "CNFuturesRules",
    "CNOptionsRules",
    "CNStockPriceLimitTable",
    "CNStockRules",
    "FuturesFeeRule",
    "FuturesInstrumentTemplate",
    "FuturesValidationRule",
    "OptionsFeeRule",
    "PriceLimitRule",
    "rule_table_from_dict",
]
