"""回测检查点(checkpoint)规格合并与来源标注.

从 ``backtest/_rule_dispatch.py`` 拆出：续跑时把存档的 ``InstrumentSpec`` 与显式
配置合并（显式字段优先，其余字段沿用存档值并标 ``checkpoint`` 来源），含来源字段表
与显式来源集合。
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, Optional

from ..rules import MarketRulesConfig
from ..rules.models import InstrumentSpec, RuleSource, ValidationFlags
from ._instrument_helpers import _EXPLICIT_OR_CHECKPOINT_SOURCES

_CHECKPOINT_DISPATCH_FIELDS = frozenset(
    {
        "commission_rate",
        "min_commission",
        "stamp_tax_rate",
        "transfer_fee_rate",
        "stamp_tax_schedule",
        "slippage",
        "volume_limit_pct",
        "round_fill_price",
    }
)


_CHECKPOINT_EXPLICIT_SOURCES = frozenset(
    {
        RuleSource.INSTRUMENT_CONFIG.value,
        RuleSource.INSTRUMENT_OBJECT.value,
        RuleSource.CHECKPOINT.value,
    }
)


def _restored_checkpoint_source(field_name: str, cp_source: Optional[str]) -> str:
    """存档字段的来源标签：品种级显式成本/滑点/执行开关仍标 checkpoint 以便续跑下发."""
    if field_name in _CHECKPOINT_DISPATCH_FIELDS:
        if cp_source in _CHECKPOINT_EXPLICIT_SOURCES:
            return RuleSource.CHECKPOINT.value
        return cp_source or RuleSource.CHECKPOINT.value
    return RuleSource.CHECKPOINT.value


def _apply_checkpoint_spec(
    explicit_spec: Optional[InstrumentSpec],
    checkpoint_spec: Optional[InstrumentSpec],
    market_rules: MarketRulesConfig,
    *,
    keep_broker_profile: bool = False,
    override_fields: Optional[set[str]] = None,
) -> Optional[InstrumentSpec]:
    """合并 checkpoint 规格：显式配置字段优先，其余字段用存档值并标 checkpoint."""
    override_fields_set = set(override_fields or ())
    if checkpoint_spec is None:
        return explicit_spec
    explicit_keep = {
        RuleSource.INSTRUMENT_CONFIG.value,
        RuleSource.INSTRUMENT_OBJECT.value,
    }
    if keep_broker_profile:
        explicit_keep.add(RuleSource.BROKER_PROFILE.value)
    if explicit_spec is None:
        cp_sources = checkpoint_spec.sources
        cp_validation = checkpoint_spec.trading.validation
        cp_pct = checkpoint_spec.trading.price_limit_pct
        cp_explicit_price_off = (
            cp_sources.get("enforce_price_limit") in _EXPLICIT_OR_CHECKPOINT_SOURCES
            and checkpoint_spec.explicit_switches.get("price_limit") is False
        )
        cp_explicit_tick_off = (
            cp_sources.get("enforce_tick_size") in _EXPLICIT_OR_CHECKPOINT_SOURCES
            and checkpoint_spec.explicit_switches.get("tick_size") is False
        )
        cp_explicit_lot_off = (
            cp_sources.get("enforce_lot_size") in _EXPLICIT_OR_CHECKPOINT_SOURCES
            and checkpoint_spec.explicit_switches.get("lot_size") is False
        )
        merged = replace(
            checkpoint_spec,
            trading=replace(
                checkpoint_spec.trading,
                validation=ValidationFlags(
                    tick_size=(
                        False
                        if cp_explicit_tick_off
                        else (
                            cp_validation.tick_size
                            if cp_sources.get("enforce_tick_size") in explicit_keep
                            else bool(market_rules.enforce_tick_size)
                        )
                    ),
                    lot_size=(
                        False
                        if cp_explicit_lot_off
                        else (
                            cp_validation.lot_size
                            if cp_sources.get("enforce_lot_size") in explicit_keep
                            else bool(market_rules.enforce_lot_size)
                        )
                    ),
                    price_limit=bool(
                        not cp_explicit_price_off
                        and market_rules.enforce_price_limit
                        and not (cp_pct is not None and cp_pct <= 0)
                    ),
                ),
            ),
            sources={
                key: (
                    value
                    if key in ("identity", "board", "market", "asset_type")
                    else _restored_checkpoint_source(key, value)
                )
                for key, value in cp_sources.items()
            },
        )
    else:
        sources = dict(explicit_spec.sources)
        contract = explicit_spec.contract
        trading = explicit_spec.trading
        cost = explicit_spec.cost
        execution = explicit_spec.execution
        contract_updates: Dict[str, Any] = {}
        trading_updates: Dict[str, Any] = {}
        cost_updates: Dict[str, Any] = {}
        execution_updates: Dict[str, Any] = {}
        cp_contract = checkpoint_spec.contract
        cp_trading = checkpoint_spec.trading
        cp_cost = checkpoint_spec.cost
        cp_execution = checkpoint_spec.execution
        mapping = (
            ("multiplier", contract_updates, cp_contract, "multiplier"),
            ("tick_size", contract_updates, cp_contract, "tick_size"),
            ("lot_size", contract_updates, cp_contract, "lot_size"),
            ("min_quantity", contract_updates, cp_contract, "min_quantity"),
            ("quantity_step", contract_updates, cp_contract, "quantity_step"),
            ("sellable_after_days", trading_updates, cp_trading, "sellable_after_days"),
            ("price_limit_pct", trading_updates, cp_trading, "price_limit_pct"),
            ("margin_ratio", trading_updates, cp_trading, "margin_ratio"),
            ("commission_rate", cost_updates, cp_cost, "commission_rate"),
            ("min_commission", cost_updates, cp_cost, "min_commission"),
            ("stamp_tax_rate", cost_updates, cp_cost, "stamp_tax_rate"),
            ("transfer_fee_rate", cost_updates, cp_cost, "transfer_fee_rate"),
            ("stamp_tax_schedule", cost_updates, cp_cost, "stamp_tax_schedule"),
            ("slippage", execution_updates, cp_execution, "slippage"),
            ("volume_limit_pct", execution_updates, cp_execution, "volume_limit_pct"),
            ("round_fill_price", execution_updates, cp_execution, "round_fill_price"),
        )
        for field_name, updates, cp_obj, attr in mapping:
            if (
                field_name in override_fields_set
                or sources.get(field_name) in explicit_keep
            ):
                continue
            cp_value = getattr(cp_obj, attr)
            updates[attr] = cp_value
            sources[field_name] = _restored_checkpoint_source(
                field_name, checkpoint_spec.sources.get(field_name)
            )
        validation = trading.validation
        new_pct = trading_updates.get("price_limit_pct", trading.price_limit_pct)
        cp_explicit_pl_off = (
            checkpoint_spec.sources.get("enforce_price_limit")
            in _EXPLICIT_OR_CHECKPOINT_SOURCES
            and checkpoint_spec.explicit_switches.get("price_limit") is False
        )
        cp_explicit_tick_off = (
            checkpoint_spec.sources.get("enforce_tick_size")
            in _EXPLICIT_OR_CHECKPOINT_SOURCES
            and checkpoint_spec.explicit_switches.get("tick_size") is False
        )
        cp_explicit_lot_off = (
            checkpoint_spec.sources.get("enforce_lot_size")
            in _EXPLICIT_OR_CHECKPOINT_SOURCES
            and checkpoint_spec.explicit_switches.get("lot_size") is False
        )
        current_pl_source = sources.get("enforce_price_limit")
        current_pct_explicit = sources.get("price_limit_pct") in explicit_keep
        explicit_pl_off = (
            current_pl_source in explicit_keep
            and explicit_spec.explicit_switches.get("price_limit") is False
        ) or (
            cp_explicit_pl_off
            and current_pl_source not in explicit_keep
            and not current_pct_explicit
        )
        switches = dict(explicit_spec.explicit_switches)
        if (
            cp_explicit_pl_off
            and current_pl_source not in explicit_keep
            and not current_pct_explicit
        ):
            # 二次续跑时仍要识别出“存档显式关闭”这一来源.
            sources["enforce_price_limit"] = RuleSource.CHECKPOINT.value
            switches["price_limit"] = False
        current_tick_source = sources.get("enforce_tick_size")
        current_lot_source = sources.get("enforce_lot_size")
        restore_tick_off = (
            cp_explicit_tick_off
            and current_tick_source not in explicit_keep
            and explicit_spec.explicit_switches.get("tick_size") is not True
        )
        restore_lot_off = (
            cp_explicit_lot_off
            and current_lot_source not in explicit_keep
            and explicit_spec.explicit_switches.get("lot_size") is not True
        )
        if restore_tick_off:
            # 二次续跑时仍要识别出“存档显式关闭”这一来源.
            sources["enforce_tick_size"] = RuleSource.CHECKPOINT.value
            switches["tick_size"] = False
        if restore_lot_off:
            sources["enforce_lot_size"] = RuleSource.CHECKPOINT.value
            switches["lot_size"] = False
        if "price_limit_pct" in trading_updates or cp_explicit_pl_off:
            price_flag = bool(
                not explicit_pl_off and not (new_pct is not None and new_pct <= 0)
            )
        else:
            price_flag = validation.price_limit
        # tick/lot 开关不直接取存档的生效值(否则存档保存时被全局关闭压掉的 False
        # 无法被当前显式开关重开); 但存档的显式关闭(explicit_switches 为 False
        # 且来源为显式/checkpoint)要恢复, 与 price_limit 对称。
        trading_updates["validation"] = ValidationFlags(
            tick_size=False if restore_tick_off else validation.tick_size,
            lot_size=False if restore_lot_off else validation.lot_size,
            price_limit=price_flag,
        )
        merged = replace(
            explicit_spec,
            contract=(
                replace(contract, **contract_updates) if contract_updates else contract
            ),
            trading=(
                replace(trading, **trading_updates) if trading_updates else trading
            ),
            cost=replace(cost, **cost_updates) if cost_updates else cost,
            execution=(
                replace(execution, **execution_updates)
                if execution_updates
                else execution
            ),
            sources=sources,
            explicit_switches=switches,
        )
    # 全局开关关闭时品种级开关不能单独打开
    merged_validation = merged.trading.validation
    merged_pct = merged.trading.price_limit_pct
    return replace(
        merged,
        trading=replace(
            merged.trading,
            validation=ValidationFlags(
                tick_size=bool(
                    market_rules.enforce_tick_size and merged_validation.tick_size
                ),
                lot_size=bool(
                    market_rules.enforce_lot_size and merged_validation.lot_size
                ),
                price_limit=bool(
                    market_rules.enforce_price_limit
                    and merged_validation.price_limit
                    and not (merged_pct is not None and merged_pct <= 0)
                ),
            ),
        ),
    )
