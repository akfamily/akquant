"""引擎市场模型与费率/滑点/量限下发辅助：回测与续跑共用."""

from __future__ import annotations

import logging
from typing import Any, Optional, cast

from ..rules import MarketRulesConfig
from ._config_helpers import _apply_futures_rules_config
from ._rule_dispatch import (
    _apply_fund_fee_rules,
    _apply_futures_global_fee_policy,
    _apply_option_fee_rules,
    _apply_option_market_rules,
)


def _select_market_model(
    engine: Any,
    *,
    commission_policy: Any,
    futures_rules: Any,
    options_rules: Any,
    has_simple_only_instruments: bool,
    has_futures_instruments: bool,
    has_options_instruments: bool,
    has_non_futures_instruments: bool,
    logger: logging.Logger,
) -> bool:
    """按资产类别选择市场模型，返回是否走中国市场模型.

    市场模型只按资产类别/显式配置选择, 与 T+1 解耦: STOCK/FUND/FUTURES/OPTION
    走 ChinaMarket(费率口径与品种规则), 只有 Crypto/Forex 走 SimpleMarket。
    T+1 规则由各 Instrument 的 sellable_after_days 在撮合/日终结算中执行,
    两个市场模型共用同一套冻结/解冻逻辑。
    """
    market_model_is_china = False
    if has_simple_only_instruments:
        if hasattr(engine, "use_simple_market_policy"):
            cast(Any, engine).use_simple_market_policy(
                commission_policy["type"], float(commission_policy["value"])
            )
        else:
            commission = (
                float(commission_policy["value"])
                if commission_policy["type"] == "percent"
                else 0.0
            )
            engine.use_simple_market(commission)
    elif futures_rules and has_futures_instruments:
        if not futures_rules.use_china_futures_market or has_non_futures_instruments:
            engine.use_china_market()
        else:
            engine.use_china_futures_market()
        market_model_is_china = True
    elif has_options_instruments:
        market_model_is_china = _apply_option_market_rules(
            engine,
            options_rules=options_rules,
            has_futures_instruments=has_futures_instruments,
            commission_policy=commission_policy,
            logger=logger,
        )
    else:
        engine.use_china_market()
        market_model_is_china = True
    return market_model_is_china


def _apply_stock_fee_policy(
    engine: Any,
    *,
    commission_policy: Any,
    stamp_tax_rate: float,
    transfer_fee_rate: float,
    min_commission: float,
    stamp_tax_schedule: Any,
    logger: logging.Logger,
    log_resume: bool = False,
) -> None:
    """下发股票费率策略与印花税时间表(须在选定市场之后)."""
    if hasattr(engine, "set_stock_fee_policy"):
        cast(Any, engine).set_stock_fee_policy(
            commission_policy["type"],
            float(commission_policy["value"]),
            stamp_tax_rate,
            transfer_fee_rate,
            min_commission,
        )
        if log_resume:
            logger.info(
                "Re-configured market fees: commission_policy=%s, stamp=%s",
                commission_policy,
                stamp_tax_rate,
            )
    elif hasattr(engine, "set_stock_fee_rules"):
        commission = (
            float(commission_policy["value"])
            if commission_policy["type"] == "percent"
            else 0.0
        )
        engine.set_stock_fee_rules(
            commission, stamp_tax_rate, transfer_fee_rate, min_commission
        )
        if log_resume:
            logger.info(
                "Re-configured market fees: comm=%s, stamp=%s",
                commission,
                stamp_tax_rate,
            )
    if stamp_tax_schedule:
        # 须在选定市场与下发固定费率之后: 切换市场会重置股票费率配置
        cast(Any, engine).set_stock_stamp_tax_schedule(stamp_tax_schedule)


def _apply_slippage_policy(
    engine: Any,
    normalized_global_slippage: Any,
    logger: logging.Logger,
) -> None:
    """下发全局滑点策略; 零滑点不下发."""
    if (
        normalized_global_slippage["type"] != "zero"
        and normalized_global_slippage["value"] > 0
    ):
        if hasattr(engine, "set_slippage"):
            engine.set_slippage(
                normalized_global_slippage["type"],
                normalized_global_slippage["value"],
            )
        else:
            logger.warning(
                "Slippage policy %s set but not supported by Engine.",
                normalized_global_slippage,
            )


def _apply_volume_limit(
    engine: Any,
    volume_limit_pct: float,
    logger: logging.Logger,
    *,
    warn_if_unsupported: bool = True,
) -> None:
    """下发成交量限制; 0 表示不限制, 任何解析出来的值都下发 (#409)."""
    if hasattr(engine, "set_volume_limit"):
        engine.set_volume_limit(float(volume_limit_pct))
    elif warn_if_unsupported:
        logger.warning(
            f"Volume limit {volume_limit_pct} set but not supported by Engine."
        )


def _apply_global_fee_rules(
    engine: Any,
    *,
    commission_policy: Any,
    futures_rules: Any,
    options_rules: Any,
    market_rules: MarketRulesConfig,
    has_futures_instruments: bool,
    has_options_instruments: bool,
    market_model_is_china: bool,
    transfer_fee_rate: float,
    min_commission: float,
    kwargs: Any,
    logger: logging.Logger,
    log_strategy_id: Optional[str] = None,
) -> None:
    """下发基金/期货/期权全局费率与期货品种规则(须在市场选择与股票费率之后)."""
    _apply_fund_fee_rules(
        engine,
        commission_policy=commission_policy,
        transfer_fee_rate=transfer_fee_rate,
        min_commission=min_commission,
        kwargs=kwargs,
    )
    if market_model_is_china:
        _apply_futures_global_fee_policy(
            engine,
            futures_rules=futures_rules,
            has_futures_instruments=has_futures_instruments,
            commission_policy=commission_policy,
            logger=logger,
        )
    if has_options_instruments:
        # 全局期权费率 + 前缀规则(前缀规则原在下方 sessions 块内, 其间只有期货
        # 校验/费率/时段设置, 不重置期权费率, 提前到此处等价)。
        _apply_option_fee_rules(
            engine,
            options_rules,
            logger,
            log_strategy_id=log_strategy_id,
        )
    _apply_futures_rules_config(
        engine,
        futures_rules=futures_rules,
        market_rules=market_rules,
        has_futures_instruments=has_futures_instruments,
        logger=logger,
    )
