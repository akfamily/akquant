"""引擎侧费率/市场选择/品种覆盖与策略级风控限额下发.

从 ``backtest/_rule_dispatch.py`` 拆出：全局费率向基金/期权/期货适配、期权标的的
市场选择、品种级费用覆盖与滑点映射下发，以及策略优先级、风险预算与各类策略限额
到引擎的下发（回测与续跑共用）。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional, Sequence, cast

import pandas as pd

from ..execution_params import CommissionPolicy, _normalize_slippage_policy
from ..rules import CNFuturesRules, CNOptionsRules
from ..rules.models import InstrumentSpec, RuleSource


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
) -> bool:
    """含期权标的(且未走期货市场)时的市场选择; 返回是否选了 ChinaMarket.

    run_backtest 与 run_from_checkpoint 共用, 保证冷热启动口径一致。
    """
    # 期权按张计费、行权结算费都只在 ChinaMarket 里实现; SimpleMarket 会按成交额
    # 百分比收期权费用, 口径完全不对。只有显式 use_china_market=False 才走 Simple。
    if options_rules is None or options_rules.use_china_market:
        engine.use_china_market()
        return True
    cast(Any, engine).use_simple_market_policy(
        commission_policy["type"], float(commission_policy["value"])
    )
    return False


def _apply_futures_global_fee_policy(
    engine: Any,
    *,
    futures_rules: Optional[CNFuturesRules],
    has_futures_instruments: bool,
    commission_policy: CommissionPolicy,
) -> None:
    """ChinaMarket 下未配置 ``CNFuturesRules`` 时, 把全局费率下发到期货.

    市场模型与 T+1 解耦后, 期货默认也走 ChinaMarket(与股票/基金同一市场配置)。
    没有 ``CNFuturesRules`` 时沿用全局 ``commission_policy``: 类型与数值原样
    下发到期货(``per_unit`` 即元/手, ``fixed`` 每笔固定金额, ``percent`` 按
    成交额比例); 有 ``CNFuturesRules`` 时期货费率由前缀规则/模板决定。
    """
    if not has_futures_instruments or futures_rules is not None:
        return
    engine.set_futures_fee_rules(
        float(commission_policy["value"]), commission_policy["type"]
    )


def _apply_option_fee_rules(
    engine: Any,
    options_rules: Optional[CNOptionsRules],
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
        cast(Any, engine).set_options_fee_rules_by_prefix(
            prefix,
            float(option_fee_rule.commission_per_contract),
            float(option_fee_rule.exchange_fee_per_contract),
            float(option_fee_rule.clearing_fee_per_contract),
            float(option_fee_rule.exercise_fee_per_contract),
            bool(option_fee_rule.sell_open_exempt),
        )


def _apply_instrument_overrides(
    engine: Any,
    strategies: Sequence[Any],
    instrument_specs: Mapping[str, InstrumentSpec],
    logger: logging.Logger,
) -> None:
    """按解析后的 InstrumentSpec 下发品种级费用覆盖、滑点映射与执行开关."""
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

    # InstrumentConfig.volume_limit_pct / round_fill_price 按品种生效: 显式覆盖
    # 整表下发, 未覆盖的品种在引擎里回落到全局开关(StrategyConfig / 运行级入参)。
    instrument_round_fill_overrides: Dict[str, bool] = {}
    instrument_volume_limit_overrides: Dict[str, float] = {}
    for conf_symbol, spec in instrument_specs.items():
        if spec.sources.get("round_fill_price") in dispatch_sources:
            instrument_round_fill_overrides[str(conf_symbol)] = bool(
                spec.execution.round_fill_price
            )
        if spec.sources.get("volume_limit_pct") in dispatch_sources:
            instrument_volume_limit_overrides[str(conf_symbol)] = float(
                spec.execution.volume_limit_pct
            )
    cast(Any, engine).set_round_fill_price_overrides(instrument_round_fill_overrides)
    cast(Any, engine).set_volume_limit_overrides(instrument_volume_limit_overrides)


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
    if strategy_priority:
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
    if strategy_risk_budget:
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
    cast(Any, engine).set_portfolio_risk_budget_limit(portfolio_risk_budget)
    cast(Any, engine).set_risk_budget_mode(risk_budget_mode)
    cast(Any, engine).set_risk_budget_reset_daily(risk_budget_reset_daily)
    if strategy_max_order_value:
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
    if strategy_max_order_size:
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
    if strategy_max_position_size:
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
    if strategy_max_daily_loss:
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
    if strategy_max_drawdown:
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
    if strategy_reduce_only_after_risk:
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
    if strategy_risk_cooldown_bars:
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
