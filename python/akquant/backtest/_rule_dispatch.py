"""回测配置与费率/规则下发辅助.

从 :mod:`akquant.backtest.engine` 抽出的配置覆盖、费率解析与规则下发函数；``engine``
继续以原名导出这些符号，外部导入与行为不变。
"""

import datetime as dt_module
import logging
import os
from dataclasses import replace
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
    TypedDict,
    Union,
    cast,
)

import numpy as np
import pandas as pd

from ..akquant import Bar
from ..config import bare_slippage_error
from ..log import build_log_extra
from ..rules import CNFuturesRules, CNOptionsRules, MarketRulesConfig
from ..rules.models import InstrumentSpec, RuleSource, ValidationFlags
from ..strategy import Strategy, StrategyRuntimeConfig
from ._instrument_helpers import _EXPLICIT_OR_CHECKPOINT_SOURCES
from .fill_mode import FillMode


class FillPolicy(TypedDict, total=False):
    """Unified fill semantics for price basis and temporal policy."""

    price_basis: str
    temporal: str
    bar_offset: int


class SlippagePolicy(TypedDict, total=False):
    """Per-order slippage semantics."""

    type: str
    value: float


SlippageInput = Union[SlippagePolicy, Dict[str, Any], None]


class CommissionPolicy(TypedDict, total=False):
    """Per-order commission semantics."""

    type: str
    value: float


def _normalize_commission_policy(
    commission_policy: Optional[Dict[str, Any]],
    *,
    scope: str,
) -> Optional[CommissionPolicy]:
    if commission_policy is None:
        return None
    if not isinstance(commission_policy, dict):
        raise TypeError(f"{scope} must be a dict when provided")
    raw_type = str(commission_policy.get("type", "percent")).strip().lower()
    if raw_type not in {"percent", "fixed", "per_unit"}:
        raise ValueError(f"{scope}.type must be one of: percent, fixed, per_unit")
    raw_value = commission_policy.get("value", 0.0)
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        raise ValueError(f"{scope}.value must be a number >= 0") from None
    if value < 0:
        raise ValueError(f"{scope}.value must be >= 0")
    return {"type": raw_type, "value": value}


def _restored_checkpoint_source(field_name: str, cp_source: Optional[str]) -> str:
    """存档字段的来源标签：品种级显式成本/滑点仍标 checkpoint 以便续跑下发."""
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


def _normalize_stamp_tax_schedule(
    schedule: Any,
) -> List[Tuple[dt_module.date, float]]:
    """把印花税时间表整理成按生效日升序的 ``(date, 税率)`` 列表.

    每项是 ``(生效日, 税率)``; 生效日接受 ``"YYYY-MM-DD"`` 字符串、``date``、
    ``datetime`` 或 ``pd.Timestamp``。生效日重复、税率为负或不是有限数时报错。
    """
    entries: List[Tuple[dt_module.date, float]] = []
    try:
        items = list(schedule)
    except TypeError:
        raise TypeError(
            "stamp_tax_schedule 应为 (生效日, 税率) 的列表，如 "
            '[("2008-09-19", 0.001), ("2023-08-28", 0.0005)]'
        ) from None
    for item in items:
        try:
            effective, rate = item
            day = pd.Timestamp(effective).date()
            value = float(rate)
        except (TypeError, ValueError):
            raise ValueError(
                f"stamp_tax_schedule 的每一项应为 (生效日, 税率)，收到 {item!r}"
            ) from None
        if pd.isna(pd.Timestamp(effective)) or not np.isfinite(value) or value < 0:
            raise ValueError(
                f"stamp_tax_schedule 的生效日须为有效日期、税率须为非负有限数，"
                f"收到 {item!r}"
            )
        entries.append((day, value))
    days = [day for day, _ in entries]
    if len(set(days)) != len(days):
        raise ValueError("stamp_tax_schedule 里有重复的生效日")
    return sorted(entries)


def _resolve_stamp_tax_schedule(
    schedule: Any,
    *,
    rate_explicit: bool,
    broker_profile_values: Dict[str, Any],
) -> List[Tuple[dt_module.date, float]]:
    """决定本次回测用的印花税时间表; 返回空列表表示全程用固定税率.

    优先级: 显式传入的时间表 > 显式传入的固定税率(不查表) > broker_profile 模板
    的时间表。固定税率与时间表同时显式传入时报错(两者含义冲突)。
    """
    if schedule is not None:
        if rate_explicit:
            raise ValueError(
                "stamp_tax_rate 与 stamp_tax_schedule 不能同时传：前者是全程固定"
                "税率，后者按成交日查表，请只保留一个"
            )
        return _normalize_stamp_tax_schedule(schedule)
    if rate_explicit:
        return []
    return _normalize_stamp_tax_schedule(
        broker_profile_values.get("stamp_tax_schedule") or ()
    )


def _resolve_stock_fee_rules(
    *,
    commission_policy: Optional[CommissionPolicy],
    commission_rate: Optional[float],
    stamp_tax_rate: Optional[float],
    transfer_fee_rate: Optional[float],
    min_commission: Optional[float],
    broker_profile_values: Dict[str, Any],
    strategy_config: Optional[Any],
) -> Tuple[CommissionPolicy, float, float, float]:
    resolved_commission_policy = _normalize_commission_policy(
        cast(Optional[Dict[str, Any]], commission_policy),
        scope="commission_policy",
    )
    if resolved_commission_policy is None and commission_rate is not None:
        resolved_commission_policy = {
            "type": "percent",
            "value": float(commission_rate),
        }
    resolved_stamp_tax_rate = stamp_tax_rate
    resolved_transfer_fee_rate = transfer_fee_rate
    resolved_min_commission = min_commission

    if resolved_commission_policy is None:
        profile_commission_rate = cast(
            Optional[float], broker_profile_values.get("commission_rate")
        )
        if profile_commission_rate is not None:
            resolved_commission_policy = {
                "type": "percent",
                "value": float(profile_commission_rate),
            }
    if resolved_stamp_tax_rate is None:
        resolved_stamp_tax_rate = cast(
            Optional[float], broker_profile_values.get("stamp_tax_rate")
        )
    if resolved_transfer_fee_rate is None:
        resolved_transfer_fee_rate = cast(
            Optional[float], broker_profile_values.get("transfer_fee_rate")
        )
    if resolved_min_commission is None:
        resolved_min_commission = cast(
            Optional[float], broker_profile_values.get("min_commission")
        )

    if strategy_config is not None:
        if resolved_commission_policy is None:
            resolved_commission_policy = _normalize_commission_policy(
                cast(
                    Optional[Dict[str, Any]],
                    getattr(strategy_config, "commission_policy", None),
                ),
                scope="strategy_config.commission_policy",
            )
        if resolved_commission_policy is None:
            config_commission_rate = cast(
                Optional[float], getattr(strategy_config, "commission_rate", None)
            )
            if config_commission_rate is not None:
                resolved_commission_policy = {
                    "type": "percent",
                    "value": float(config_commission_rate),
                }
        if resolved_stamp_tax_rate is None:
            resolved_stamp_tax_rate = cast(
                Optional[float], getattr(strategy_config, "stamp_tax_rate", None)
            )
        if resolved_transfer_fee_rate is None:
            resolved_transfer_fee_rate = cast(
                Optional[float], getattr(strategy_config, "transfer_fee_rate", None)
            )
        if resolved_min_commission is None:
            resolved_min_commission = cast(
                Optional[float], getattr(strategy_config, "min_commission", None)
            )

    if resolved_commission_policy is None:
        resolved_commission_policy = {"type": "percent", "value": 0.0}

    return (
        resolved_commission_policy,
        float(resolved_stamp_tax_rate if resolved_stamp_tax_rate is not None else 0.0),
        float(resolved_transfer_fee_rate or 0.0),
        float(resolved_min_commission or 0.0),
    )


def _apply_strategy_config_overrides(
    *,
    strategy_config: Optional[Any],
    strategy_id: Optional[str],
    strategies_by_slot: Optional[
        Dict[str, Union[Type[Strategy], Strategy, Callable[[Any, Bar], None]]]
    ],
    strategy_max_order_value: Optional[Dict[str, float]],
    strategy_max_order_size: Optional[Dict[str, float]],
    strategy_max_position_size: Optional[Dict[str, float]],
    strategy_max_daily_loss: Optional[Dict[str, float]],
    strategy_max_drawdown: Optional[Dict[str, float]],
    strategy_reduce_only_after_risk: Optional[Dict[str, bool]],
    strategy_risk_cooldown_bars: Optional[Dict[str, int]],
    strategy_priority: Optional[Dict[str, int]],
    strategy_risk_budget: Optional[Dict[str, float]],
    strategy_fill_policy: Optional[Dict[str, FillMode]],
    strategy_slippage: Optional[Dict[str, SlippageInput]],
    strategy_commission: Optional[Dict[str, CommissionPolicy]],
    portfolio_risk_budget: Optional[float],
    strategy_runtime_config: Optional[Union[StrategyRuntimeConfig, Dict[str, Any]]],
    strategy_source: Optional[Union[str, bytes, os.PathLike[str]]],
    strategy_loader: Optional[str],
    strategy_loader_options: Optional[Dict[str, Any]],
) -> Tuple[
    Optional[str],
    Optional[Dict[str, Union[Type[Strategy], Strategy, Callable[[Any, Bar], None]]]],
    Optional[Dict[str, float]],
    Optional[Dict[str, float]],
    Optional[Dict[str, float]],
    Optional[Dict[str, float]],
    Optional[Dict[str, float]],
    Optional[Dict[str, bool]],
    Optional[Dict[str, int]],
    Optional[Dict[str, int]],
    Optional[Dict[str, float]],
    Optional[Dict[str, FillMode]],
    Optional[Dict[str, SlippageInput]],
    Optional[Dict[str, CommissionPolicy]],
    Optional[float],
    Optional[Union[StrategyRuntimeConfig, Dict[str, Any]]],
    Optional[Union[str, bytes, os.PathLike[str]]],
    Optional[str],
    Optional[Dict[str, Any]],
]:
    if strategy_config is None:
        return (
            strategy_id,
            strategies_by_slot,
            strategy_max_order_value,
            strategy_max_order_size,
            strategy_max_position_size,
            strategy_max_daily_loss,
            strategy_max_drawdown,
            strategy_reduce_only_after_risk,
            strategy_risk_cooldown_bars,
            strategy_priority,
            strategy_risk_budget,
            strategy_fill_policy,
            strategy_slippage,
            strategy_commission,
            portfolio_risk_budget,
            strategy_runtime_config,
            strategy_source,
            strategy_loader,
            strategy_loader_options,
        )

    if strategy_id is None:
        strategy_id = cast(Optional[str], getattr(strategy_config, "strategy_id", None))
    if strategies_by_slot is None:
        strategies_by_slot = cast(
            Optional[
                Dict[str, Union[Type[Strategy], Strategy, Callable[[Any, Bar], None]]]
            ],
            getattr(strategy_config, "strategies_by_slot", None),
        )
    if strategy_max_order_value is None:
        strategy_max_order_value = cast(
            Optional[Dict[str, float]],
            getattr(strategy_config, "strategy_max_order_value", None),
        )
    if strategy_max_order_size is None:
        strategy_max_order_size = cast(
            Optional[Dict[str, float]],
            getattr(strategy_config, "strategy_max_order_size", None),
        )
    if strategy_max_position_size is None:
        strategy_max_position_size = cast(
            Optional[Dict[str, float]],
            getattr(strategy_config, "strategy_max_position_size", None),
        )
    if strategy_max_daily_loss is None:
        strategy_max_daily_loss = cast(
            Optional[Dict[str, float]],
            getattr(strategy_config, "strategy_max_daily_loss", None),
        )
    if strategy_max_drawdown is None:
        strategy_max_drawdown = cast(
            Optional[Dict[str, float]],
            getattr(strategy_config, "strategy_max_drawdown", None),
        )
    if strategy_reduce_only_after_risk is None:
        strategy_reduce_only_after_risk = cast(
            Optional[Dict[str, bool]],
            getattr(strategy_config, "strategy_reduce_only_after_risk", None),
        )
    if strategy_risk_cooldown_bars is None:
        strategy_risk_cooldown_bars = cast(
            Optional[Dict[str, int]],
            getattr(strategy_config, "strategy_risk_cooldown_bars", None),
        )
    if strategy_priority is None:
        strategy_priority = cast(
            Optional[Dict[str, int]],
            getattr(strategy_config, "strategy_priority", None),
        )
    if strategy_risk_budget is None:
        strategy_risk_budget = cast(
            Optional[Dict[str, float]],
            getattr(strategy_config, "strategy_risk_budget", None),
        )
    if strategy_fill_policy is None:
        strategy_fill_policy = cast(
            Optional[Dict[str, FillMode]],
            getattr(strategy_config, "strategy_fill_policy", None),
        )
    if strategy_slippage is None:
        strategy_slippage = cast(
            Optional[Dict[str, SlippageInput]],
            getattr(strategy_config, "strategy_slippage", None),
        )
    if strategy_commission is None:
        strategy_commission = cast(
            Optional[Dict[str, CommissionPolicy]],
            getattr(strategy_config, "strategy_commission", None),
        )
    if portfolio_risk_budget is None:
        portfolio_risk_budget = cast(
            Optional[float],
            getattr(strategy_config, "portfolio_risk_budget", None),
        )
    if strategy_source is None:
        strategy_source = cast(
            Optional[Union[str, bytes, os.PathLike[str]]],
            getattr(strategy_config, "strategy_source", None),
        )
    if strategy_loader is None:
        strategy_loader = cast(
            Optional[str],
            getattr(strategy_config, "strategy_loader", None),
        )
    if strategy_loader_options is None:
        strategy_loader_options = cast(
            Optional[Dict[str, Any]],
            getattr(strategy_config, "strategy_loader_options", None),
        )

    return (
        strategy_id,
        strategies_by_slot,
        strategy_max_order_value,
        strategy_max_order_size,
        strategy_max_position_size,
        strategy_max_daily_loss,
        strategy_max_drawdown,
        strategy_reduce_only_after_risk,
        strategy_risk_cooldown_bars,
        strategy_priority,
        strategy_risk_budget,
        strategy_fill_policy,
        strategy_slippage,
        strategy_commission,
        portfolio_risk_budget,
        strategy_runtime_config,
        strategy_source,
        strategy_loader,
        strategy_loader_options,
    )


def _validate_strategy_risk_inputs(
    *,
    strategies_by_slot: Optional[
        Dict[str, Union[Type[Strategy], Strategy, Callable[[Any, Bar], None]]]
    ],
    strategy_max_order_value: Optional[Dict[str, float]],
    strategy_max_order_size: Optional[Dict[str, float]],
    strategy_max_position_size: Optional[Dict[str, float]],
    strategy_max_daily_loss: Optional[Dict[str, float]],
    strategy_max_drawdown: Optional[Dict[str, float]],
    strategy_reduce_only_after_risk: Optional[Dict[str, bool]],
    strategy_risk_cooldown_bars: Optional[Dict[str, int]],
    strategy_priority: Optional[Dict[str, int]],
    strategy_risk_budget: Optional[Dict[str, float]],
    portfolio_risk_budget: Optional[float],
    risk_budget_mode: str,
) -> Tuple[Optional[float], str]:
    if strategies_by_slot is not None and not isinstance(strategies_by_slot, dict):
        raise TypeError("strategies_by_slot must be a dict when provided")
    if strategy_max_order_value is not None and not isinstance(
        strategy_max_order_value, dict
    ):
        raise TypeError("strategy_max_order_value must be a dict when provided")
    if strategy_max_order_size is not None and not isinstance(
        strategy_max_order_size, dict
    ):
        raise TypeError("strategy_max_order_size must be a dict when provided")
    if strategy_max_position_size is not None and not isinstance(
        strategy_max_position_size, dict
    ):
        raise TypeError("strategy_max_position_size must be a dict when provided")
    if strategy_max_daily_loss is not None and not isinstance(
        strategy_max_daily_loss, dict
    ):
        raise TypeError("strategy_max_daily_loss must be a dict when provided")
    if strategy_max_drawdown is not None and not isinstance(
        strategy_max_drawdown, dict
    ):
        raise TypeError("strategy_max_drawdown must be a dict when provided")
    if strategy_reduce_only_after_risk is not None and not isinstance(
        strategy_reduce_only_after_risk, dict
    ):
        raise TypeError("strategy_reduce_only_after_risk must be a dict when provided")
    if strategy_risk_cooldown_bars is not None and not isinstance(
        strategy_risk_cooldown_bars, dict
    ):
        raise TypeError("strategy_risk_cooldown_bars must be a dict when provided")
    if strategy_priority is not None and not isinstance(strategy_priority, dict):
        raise TypeError("strategy_priority must be a dict when provided")
    if strategy_risk_budget is not None and not isinstance(strategy_risk_budget, dict):
        raise TypeError("strategy_risk_budget must be a dict when provided")
    if portfolio_risk_budget is not None:
        portfolio_risk_budget = float(portfolio_risk_budget)
        if not pd.notna(portfolio_risk_budget) or portfolio_risk_budget < 0.0:
            raise ValueError("portfolio_risk_budget must be >= 0")
    normalized_mode = str(risk_budget_mode).strip().lower()
    if normalized_mode not in {"order_notional", "trade_notional"}:
        raise ValueError(
            "risk_budget_mode must be 'order_notional' or 'trade_notional'"
        )
    return portfolio_risk_budget, normalized_mode


def _normalize_strategy_fill_policy_map(
    strategy_fill_policy: Optional[Dict[str, FillMode]],
    configured_slot_ids: Sequence[str],
    logger: logging.Logger,
) -> Optional[Dict[str, FillPolicy]]:
    if not strategy_fill_policy:
        return None
    if not isinstance(strategy_fill_policy, dict):
        raise TypeError("strategy_fill_policy must be a dict when provided")
    normalized: Dict[str, FillPolicy] = {}
    for strategy_key, raw_policy in strategy_fill_policy.items():
        strategy_key_str = str(strategy_key).strip()
        if not strategy_key_str:
            raise ValueError("strategy_fill_policy contains empty strategy id")
        if not isinstance(raw_policy, FillMode):
            raise TypeError(
                f"strategy_fill_policy[{strategy_key_str}] must be a FillMode "
                "(NextOpen(), CurrentClose(...), ...)"
            )
        price_basis, bar_offset, temporal = raw_policy._to_core()
        normalized[strategy_key_str] = {
            "price_basis": price_basis,
            "bar_offset": int(bar_offset),
            "temporal": temporal,
        }
    unknown_keys = sorted(set(normalized.keys()).difference(set(configured_slot_ids)))
    if unknown_keys:
        raise ValueError(
            "strategy_fill_policy contains unknown strategy id(s): "
            + ",".join(unknown_keys)
        )
    return normalized


def _normalize_strategy_slippage_map(
    strategy_slippage: Optional[Dict[str, SlippageInput]],
    configured_slot_ids: Sequence[str],
    logger: logging.Logger,
) -> Optional[Dict[str, SlippagePolicy]]:
    if not strategy_slippage:
        return None
    if not isinstance(strategy_slippage, dict):
        raise TypeError("strategy_slippage must be a dict when provided")
    normalized: Dict[str, SlippagePolicy] = {}
    for strategy_key, raw_slippage in strategy_slippage.items():
        strategy_key_str = str(strategy_key).strip()
        if not strategy_key_str:
            raise ValueError("strategy_slippage contains empty strategy id")
        normalized[strategy_key_str] = _normalize_slippage_policy(
            raw_slippage,
            logger=logger,
            scope=f"strategy_slippage[{strategy_key_str}]",
        )
    unknown_keys = sorted(set(normalized.keys()).difference(set(configured_slot_ids)))
    if unknown_keys:
        raise ValueError(
            "strategy_slippage contains unknown strategy id(s): "
            + ",".join(unknown_keys)
        )
    return normalized


def _apply_fund_fee_rules(
    engine: Any,
    *,
    commission_policy: CommissionPolicy,
    transfer_fee_rate: float,
    min_commission: float,
    kwargs: Dict[str, Any],
) -> None:
    """全局费率同样作用于基金; ``fund_commission`` 系列参数单独给基金设置时优先.

    只影响 ChinaMarket(SimpleMarket 所有资产共用一份费率, 引擎侧对其不做处理)。
    印花税不作用于基金: 场内基金不收印花税, 基金配置的印花税保持 0。
    此前基金一直按引擎默认(万三 + 过户费 + 最低 5 元)收费, 全局费率参数不生效。
    """
    if hasattr(engine, "set_fund_fee_policy"):
        engine.set_fund_fee_policy(
            commission_policy["type"],
            float(commission_policy["value"]),
            float(transfer_fee_rate),
            float(min_commission),
        )
    if "fund_commission" in kwargs:
        engine.set_fund_fee_rules(
            kwargs["fund_commission"],
            kwargs.get("fund_transfer_fee", 0.0),
            kwargs.get("fund_min_commission", 0.0),
        )


def _apply_option_market_rules(
    engine: Any,
    *,
    options_rules: Optional[CNOptionsRules],
    has_futures_instruments: bool,
    commission_policy: CommissionPolicy,
    logger: logging.Logger,
) -> bool:
    """含期权标的(且未走期货市场)时的市场选择; 返回是否选了 ChinaMarket.

    run_backtest 与 run_from_checkpoint 共用, 保证冷热启动口径一致。
    """
    # 同 run_backtest 的 commission_rate 推导(DEFAULT_COMMISSION_RATE = 0.0)。
    commission_rate = (
        float(commission_policy["value"])
        if commission_policy["type"] == "percent"
        else 0.0
    )
    # 期权按张计费、行权结算费都只在 ChinaMarket 里实现; SimpleMarket 会按成交额
    # 百分比收期权费用, 口径完全不对。只有显式 use_china_market=False 才走 Simple。
    if options_rules is None or options_rules.use_china_market:
        engine.use_china_market()
        return True
    if hasattr(engine, "use_simple_market_policy"):
        cast(Any, engine).use_simple_market_policy(
            commission_policy["type"], float(commission_policy["value"])
        )
    else:
        engine.use_simple_market(commission_rate)
    return False


def _apply_futures_global_fee_policy(
    engine: Any,
    *,
    futures_rules: Optional[CNFuturesRules],
    has_futures_instruments: bool,
    commission_policy: CommissionPolicy,
    logger: logging.Logger,
) -> None:
    """ChinaMarket 下未配置 ``CNFuturesRules`` 时, 把全局费率下发到期货.

    市场模型与 T+1 解耦后, 期货默认也走 ChinaMarket(与股票/基金同一市场配置)。
    ChinaMarket 的期货费率只支持按成交额百分比; 没有 ``CNFuturesRules`` 时
    用全局 ``commission_policy`` 的百分比费率, 否则沿用 ``FuturesConfig`` 缺省。
    """
    if not has_futures_instruments or futures_rules is not None:
        return
    if commission_policy["type"] == "percent":
        engine.set_futures_fee_rules(float(commission_policy["value"]))
    else:
        logger.warning(
            "ChinaMarket futures fees only support a percent rate; "
            "commission_policy type %r cannot be applied to futures, "
            "which fall back to the default futures rate. Configure "
            "CNFuturesRules.fee_by_symbol_prefix or "
            "InstrumentConfig.commission_rate for futures explicitly.",
            commission_policy["type"],
        )


def _apply_option_fee_rules(
    engine: Any,
    options_rules: Optional[CNOptionsRules],
    logger: logging.Logger,
    *,
    log_strategy_id: Optional[str] = None,
) -> None:
    """下发全局期权费率与按品种前缀的期权费率规则(调用方保证含期权标的)."""
    option_fees = options_rules or CNOptionsRules()
    engine.set_option_fee_rules(
        float(option_fees.commission_per_contract),
        float(option_fees.exchange_fee_per_contract),
        float(option_fees.clearing_fee_per_contract),
        float(option_fees.exercise_fee_per_contract),
        bool(option_fees.sell_open_exempt),
    )
    for option_fee_rule in option_fees.fee_by_symbol_prefix:
        prefix = option_fee_rule.symbol_prefix.strip().upper()
        if not prefix:
            continue
        if hasattr(engine, "set_options_fee_rules_by_prefix"):
            cast(Any, engine).set_options_fee_rules_by_prefix(
                prefix,
                float(option_fee_rule.commission_per_contract),
                float(option_fee_rule.exchange_fee_per_contract),
                float(option_fee_rule.clearing_fee_per_contract),
                float(option_fee_rule.exercise_fee_per_contract),
                bool(option_fee_rule.sell_open_exempt),
            )
        else:
            logger.warning(
                "set_options_fee_rules_by_prefix is not available "
                "in current engine binary",
                extra=_build_backtest_log_extra(
                    phase="risk",
                    strategy_id=log_strategy_id,
                    slot=log_strategy_id,
                ),
            )
            break


def _apply_instrument_overrides(
    engine: Any,
    strategies: Sequence[Any],
    instrument_specs: Mapping[str, InstrumentSpec],
    logger: logging.Logger,
) -> None:
    """按解析后的 InstrumentSpec 下发品种级费用覆盖与滑点映射."""
    # InstrumentConfig 上的四个费用字段按品种覆盖市场费率。必须在市场选择与全局费率
    # 设置之后调用(Rust 侧整体替换市场配置时会带上已有覆盖, 但先设全局再设覆盖更直观)。
    # 品种级费用/滑点下发的来源: 显式配置与从存档继承的规格(续跑不重传配置
    # 时 checkpoint 来源同样必须下发，否则审计生效但引擎丢失覆盖)。
    dispatch_sources = (
        RuleSource.INSTRUMENT_CONFIG.value,
        RuleSource.CHECKPOINT.value,
    )
    for conf_symbol, spec in instrument_specs.items():
        cost_sources = {
            "commission_rate": spec.sources.get("commission_rate"),
            "min_commission": spec.sources.get("min_commission"),
            "stamp_tax_rate": spec.sources.get("stamp_tax_rate"),
            "transfer_fee_rate": spec.sources.get("transfer_fee_rate"),
        }
        if any(source in dispatch_sources for source in cost_sources.values()):
            engine.set_instrument_fee_override(
                str(conf_symbol),
                commission_rate=(
                    float(spec.cost.commission_rate)
                    if cost_sources["commission_rate"] in dispatch_sources
                    else None
                ),
                min_commission=(
                    float(spec.cost.min_commission)
                    if cost_sources["min_commission"] in dispatch_sources
                    else None
                ),
                stamp_tax_rate=(
                    float(spec.cost.stamp_tax_rate)
                    if cost_sources["stamp_tax_rate"] in dispatch_sources
                    else None
                ),
                transfer_fee_rate=(
                    float(spec.cost.transfer_fee_rate)
                    if cost_sources["transfer_fee_rate"] in dispatch_sources
                    else None
                ),
            )

    # InstrumentConfig.slippage 按品种生效, 优先于策略级/全局滑点(见设计 A)。
    instrument_slippage_map: Dict[str, Any] = {}
    for conf_symbol, spec in instrument_specs.items():
        if (
            spec.sources.get("slippage") in dispatch_sources
            and spec.execution.slippage is not None
        ):
            instrument_slippage_map[str(conf_symbol)] = _normalize_slippage_policy(
                cast(Any, spec.execution.slippage),
                logger=logger,
                scope=f"InstrumentConfig[{conf_symbol}].slippage",
            )
    for current_strategy in strategies:
        setattr(
            current_strategy,
            "_instrument_slippage_map",
            dict(instrument_slippage_map) if instrument_slippage_map else None,
        )


def _normalize_strategy_commission_map(
    strategy_commission: Optional[Dict[str, CommissionPolicy]],
    configured_slot_ids: Sequence[str],
) -> Optional[Dict[str, CommissionPolicy]]:
    if not strategy_commission:
        return None
    if not isinstance(strategy_commission, dict):
        raise TypeError("strategy_commission must be a dict when provided")
    normalized: Dict[str, CommissionPolicy] = {}
    for strategy_key, raw_commission in strategy_commission.items():
        strategy_key_str = str(strategy_key).strip()
        if not strategy_key_str:
            raise ValueError("strategy_commission contains empty strategy id")
        if not isinstance(raw_commission, dict):
            raise TypeError(
                f"strategy_commission[{strategy_key_str}] must be a dict "
                "CommissionPolicy"
            )
        normalized_commission = _normalize_commission_policy(
            cast(Dict[str, Any], raw_commission),
            scope=f"strategy_commission[{strategy_key_str}]",
        )
        if normalized_commission is None:
            raise ValueError(
                f"strategy_commission[{strategy_key_str}] must not be empty"
            )
        normalized[strategy_key_str] = normalized_commission
    unknown_keys = sorted(set(normalized.keys()).difference(set(configured_slot_ids)))
    if unknown_keys:
        raise ValueError(
            "strategy_commission contains unknown strategy id(s): "
            + ",".join(unknown_keys)
        )
    return normalized


def _normalize_slippage_policy(
    slippage: SlippageInput,
    *,
    logger: Optional[logging.Logger] = None,
    scope: str = "Global",
) -> SlippagePolicy:
    """校验并归一滑点配置.

    ``ticks`` 原样保留, 由引擎按每个成交标的自己的 tick_size 换算(订单级在下单时
    按该标的换算), 不要求组合内各标的 tick_size 相同。
    """
    if slippage is None:
        return {"type": "zero", "value": 0.0}
    if isinstance(slippage, (int, float)):
        raise bare_slippage_error(scope, slippage)
    if not isinstance(slippage, dict):
        raise TypeError(f"{scope} slippage must be a dict when provided")
    raw_type = str(slippage.get("type", "percent")).strip().lower()
    raw_value = slippage.get("value", 0.0)
    if raw_type == "zero":
        return {"type": "zero", "value": 0.0}
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        raise ValueError(f"{scope} slippage.value must be a number >= 0") from None
    if value < 0:
        raise ValueError(f"{scope} slippage.value must be >= 0")
    if raw_type in {"percent", "fixed", "ticks"}:
        return {"type": raw_type, "value": value}
    raise ValueError(
        f"{scope} slippage.type must be one of: percent, fixed, ticks, zero"
    )


def _apply_strategy_risk_limits_to_engine(
    engine: Any,
    *,
    configured_slot_ids: Sequence[str],
    strategy_priority: Optional[Dict[str, int]],
    strategy_risk_budget: Optional[Dict[str, float]],
    portfolio_risk_budget: Optional[float],
    risk_budget_mode: str,
    risk_budget_reset_daily: bool,
    strategy_max_order_value: Optional[Dict[str, float]],
    strategy_max_order_size: Optional[Dict[str, float]],
    strategy_max_position_size: Optional[Dict[str, float]],
    strategy_max_daily_loss: Optional[Dict[str, float]],
    strategy_max_drawdown: Optional[Dict[str, float]],
    strategy_reduce_only_after_risk: Optional[Dict[str, bool]],
    strategy_risk_cooldown_bars: Optional[Dict[str, int]],
) -> None:
    """把策略级优先级、风险预算与限额下发到引擎 (回测与续跑共用)."""
    if strategy_priority and hasattr(engine, "set_strategy_priorities"):
        normalized_strategy_priority: Dict[str, int] = {}
        for strategy_key, raw_priority in strategy_priority.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError("strategy_priority contains empty strategy id")
            priority_value = int(raw_priority)
            normalized_strategy_priority[strategy_key_str] = priority_value
        unknown_keys = sorted(
            set(normalized_strategy_priority.keys()).difference(
                set(configured_slot_ids)
            )
        )
        if unknown_keys:
            raise ValueError(
                "strategy_priority contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_priorities(normalized_strategy_priority)
    if strategy_risk_budget and hasattr(engine, "set_strategy_risk_budget_limits"):
        normalized_strategy_risk_budget: Dict[str, float] = {}
        for strategy_key, raw_budget in strategy_risk_budget.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError("strategy_risk_budget contains empty strategy id")
            budget_value = float(raw_budget)
            if not pd.notna(budget_value) or budget_value < 0.0:
                raise ValueError(
                    f"strategy_risk_budget for {strategy_key_str} must be >= 0"
                )
            normalized_strategy_risk_budget[strategy_key_str] = budget_value
        unknown_keys = sorted(
            set(normalized_strategy_risk_budget.keys()).difference(
                set(configured_slot_ids)
            )
        )
        if unknown_keys:
            raise ValueError(
                "strategy_risk_budget contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_risk_budget_limits(
            normalized_strategy_risk_budget
        )
    if hasattr(engine, "set_portfolio_risk_budget_limit"):
        cast(Any, engine).set_portfolio_risk_budget_limit(portfolio_risk_budget)
    if hasattr(engine, "set_risk_budget_mode"):
        cast(Any, engine).set_risk_budget_mode(risk_budget_mode)
    if hasattr(engine, "set_risk_budget_reset_daily"):
        cast(Any, engine).set_risk_budget_reset_daily(risk_budget_reset_daily)
    if strategy_max_order_value and hasattr(
        engine, "set_strategy_max_order_value_limits"
    ):
        normalized_limits: Dict[str, float] = {}
        for strategy_key, raw_limit in strategy_max_order_value.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError("strategy_max_order_value contains empty strategy id")
            limit_value = float(raw_limit)
            if not pd.notna(limit_value) or limit_value < 0.0:
                raise ValueError(
                    f"strategy_max_order_value for {strategy_key_str} must be >= 0"
                )
            normalized_limits[strategy_key_str] = limit_value
        unknown_keys = sorted(
            set(normalized_limits.keys()).difference(set(configured_slot_ids))
        )
        if unknown_keys:
            raise ValueError(
                "strategy_max_order_value contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_max_order_value_limits(normalized_limits)
    if strategy_max_order_size and hasattr(
        engine, "set_strategy_max_order_size_limits"
    ):
        normalized_limits_by_size: Dict[str, float] = {}
        for strategy_key, raw_limit in strategy_max_order_size.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError("strategy_max_order_size contains empty strategy id")
            limit_value = float(raw_limit)
            if not pd.notna(limit_value) or limit_value < 0.0:
                raise ValueError(
                    f"strategy_max_order_size for {strategy_key_str} must be >= 0"
                )
            normalized_limits_by_size[strategy_key_str] = limit_value
        unknown_keys = sorted(
            set(normalized_limits_by_size.keys()).difference(set(configured_slot_ids))
        )
        if unknown_keys:
            raise ValueError(
                "strategy_max_order_size contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_max_order_size_limits(normalized_limits_by_size)
    if strategy_max_position_size and hasattr(
        engine, "set_strategy_max_position_size_limits"
    ):
        normalized_position_limits: Dict[str, float] = {}
        for strategy_key, raw_limit in strategy_max_position_size.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError(
                    "strategy_max_position_size contains empty strategy id"
                )
            limit_value = float(raw_limit)
            if not pd.notna(limit_value) or limit_value < 0.0:
                raise ValueError(
                    f"strategy_max_position_size for {strategy_key_str} must be >= 0"
                )
            normalized_position_limits[strategy_key_str] = limit_value
        unknown_keys = sorted(
            set(normalized_position_limits.keys()).difference(set(configured_slot_ids))
        )
        if unknown_keys:
            raise ValueError(
                "strategy_max_position_size contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_max_position_size_limits(
            normalized_position_limits
        )
    if strategy_max_daily_loss and hasattr(
        engine, "set_strategy_max_daily_loss_limits"
    ):
        normalized_daily_loss_limits: Dict[str, float] = {}
        for strategy_key, raw_limit in strategy_max_daily_loss.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError("strategy_max_daily_loss contains empty strategy id")
            limit_value = float(raw_limit)
            if not pd.notna(limit_value) or limit_value < 0.0:
                raise ValueError(
                    f"strategy_max_daily_loss for {strategy_key_str} must be >= 0"
                )
            normalized_daily_loss_limits[strategy_key_str] = limit_value
        unknown_keys = sorted(
            set(normalized_daily_loss_limits.keys()).difference(
                set(configured_slot_ids)
            )
        )
        if unknown_keys:
            raise ValueError(
                "strategy_max_daily_loss contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_max_daily_loss_limits(
            normalized_daily_loss_limits
        )
    if strategy_max_drawdown and hasattr(engine, "set_strategy_max_drawdown_limits"):
        normalized_drawdown_limits: Dict[str, float] = {}
        for strategy_key, raw_limit in strategy_max_drawdown.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError("strategy_max_drawdown contains empty strategy id")
            limit_value = float(raw_limit)
            if not pd.notna(limit_value) or limit_value < 0.0:
                raise ValueError(
                    f"strategy_max_drawdown for {strategy_key_str} must be >= 0"
                )
            normalized_drawdown_limits[strategy_key_str] = limit_value
        unknown_keys = sorted(
            set(normalized_drawdown_limits.keys()).difference(set(configured_slot_ids))
        )
        if unknown_keys:
            raise ValueError(
                "strategy_max_drawdown contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_max_drawdown_limits(normalized_drawdown_limits)
    if strategy_reduce_only_after_risk and hasattr(
        engine, "set_strategy_reduce_only_after_risk"
    ):
        normalized_reduce_only_flags: Dict[str, bool] = {}
        for strategy_key, raw_flag in strategy_reduce_only_after_risk.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError(
                    "strategy_reduce_only_after_risk contains empty strategy id"
                )
            normalized_reduce_only_flags[strategy_key_str] = bool(raw_flag)
        unknown_keys = sorted(
            set(normalized_reduce_only_flags.keys()).difference(
                set(configured_slot_ids)
            )
        )
        if unknown_keys:
            raise ValueError(
                "strategy_reduce_only_after_risk contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_reduce_only_after_risk(
            normalized_reduce_only_flags
        )
    if strategy_risk_cooldown_bars and hasattr(
        engine, "set_strategy_risk_cooldown_bars"
    ):
        normalized_cooldown_bars: Dict[str, int] = {}
        for strategy_key, raw_bars in strategy_risk_cooldown_bars.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError(
                    "strategy_risk_cooldown_bars contains empty strategy id"
                )
            cooldown_bars = int(raw_bars)
            if cooldown_bars < 0:
                raise ValueError(
                    f"strategy_risk_cooldown_bars for {strategy_key_str} must be >= 0"
                )
            normalized_cooldown_bars[strategy_key_str] = cooldown_bars
        unknown_keys = sorted(
            set(normalized_cooldown_bars.keys()).difference(set(configured_slot_ids))
        )
        if unknown_keys:
            raise ValueError(
                "strategy_risk_cooldown_bars contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_risk_cooldown_bars(normalized_cooldown_bars)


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


_CHECKPOINT_DISPATCH_FIELDS = frozenset(
    {
        "commission_rate",
        "min_commission",
        "stamp_tax_rate",
        "transfer_fee_rate",
        "stamp_tax_schedule",
        "slippage",
    }
)


_CHECKPOINT_EXPLICIT_SOURCES = frozenset(
    {
        RuleSource.INSTRUMENT_CONFIG.value,
        RuleSource.INSTRUMENT_OBJECT.value,
        RuleSource.CHECKPOINT.value,
    }
)
