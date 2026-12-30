"""回测配置与费率/规则下发辅助.

从 :mod:`akquant.backtest.engine` 抽出的配置覆盖、费率解析与规则下发函数；``engine``
继续以原名导出这些符号，外部导入与行为不变。

实现按职责拆入三个私有模块：``_rule_checkpoint``（检查点规格合并与来源标注）、
``_rule_strategy_config``（策略配置覆盖与策略级参数归一化）、``_rule_fee_risk``
（引擎费率/市场/品种覆盖与策略风控限额下发）；本模块保留日志上下文辅助
（``_extract_strategy_log_context`` / ``_build_backtest_log_extra``）并再导出原有
全部模块级名字，导入路径保持不变。
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

from ..log import build_log_extra
from ._rule_checkpoint import (
    _CHECKPOINT_DISPATCH_FIELDS,
    _CHECKPOINT_EXPLICIT_SOURCES,
    _apply_checkpoint_spec,
    _restored_checkpoint_source,
)
from ._rule_fee_risk import (
    _apply_fund_fee_rules,
    _apply_futures_global_fee_policy,
    _apply_instrument_overrides,
    _apply_option_fee_rules,
    _apply_option_market_rules,
    _apply_strategy_risk_limits_to_engine,
)
from ._rule_strategy_config import (
    FillPolicy,
    _apply_strategy_config_overrides,
    _normalize_strategy_commission_map,
    _normalize_strategy_fill_policy_map,
    _normalize_strategy_slippage_map,
    _validate_strategy_risk_inputs,
)


def _extract_strategy_log_context(
    strategy: Any,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Extract stable strategy identity fields for structured logs."""
    strategy_id = str(getattr(strategy, "_owner_strategy_id", "") or "").strip() or None
    symbol = None
    current_bar = getattr(strategy, "current_bar", None)
    current_tick = getattr(strategy, "current_tick", None)
    if current_bar is not None:
        symbol = str(getattr(current_bar, "symbol", "") or "").strip() or None
    elif current_tick is not None:
        symbol = str(getattr(current_tick, "symbol", "") or "").strip() or None
    return strategy_id, strategy_id, symbol


def _build_backtest_log_extra(
    *,
    phase: str,
    strategy: Optional[Any] = None,
    strategy_id: Optional[str] = None,
    slot: Optional[str] = None,
    symbol: Optional[str] = None,
) -> dict[str, Any]:
    """Build structured logging context for backtest/runtime log records."""
    if strategy is not None:
        (
            strategy_id_from_strategy,
            slot_from_strategy,
            symbol_from_strategy,
        ) = _extract_strategy_log_context(strategy)
        if strategy_id is None:
            strategy_id = strategy_id_from_strategy
        if slot is None:
            slot = slot_from_strategy
        if symbol is None:
            symbol = symbol_from_strategy
    return build_log_extra(
        phase=phase,
        strategy_id=strategy_id,
        slot=slot,
        symbol=symbol,
    )


__all__ = [
    "FillPolicy",
    "_CHECKPOINT_DISPATCH_FIELDS",
    "_CHECKPOINT_EXPLICIT_SOURCES",
    "_apply_checkpoint_spec",
    "_apply_fund_fee_rules",
    "_apply_futures_global_fee_policy",
    "_apply_instrument_overrides",
    "_apply_option_fee_rules",
    "_apply_option_market_rules",
    "_apply_strategy_config_overrides",
    "_apply_strategy_risk_limits_to_engine",
    "_build_backtest_log_extra",
    "_extract_strategy_log_context",
    "_normalize_strategy_commission_map",
    "_normalize_strategy_fill_policy_map",
    "_normalize_strategy_slippage_map",
    "_restored_checkpoint_source",
    "_validate_strategy_risk_inputs",
]
