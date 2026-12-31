"""引擎市场模型与费率/滑点下发辅助：回测与续跑共用."""

from __future__ import annotations

import logging
from typing import Any, Iterable, NamedTuple, Optional, Sequence, cast

from ..execution_switches import apply_execution_switches
from ..rules import MarketRulesConfig
from ._config_helpers import _apply_futures_rules_config
from ._rule_dispatch import (
    _apply_fund_fee_rules,
    _apply_futures_global_fee_policy,
    _apply_option_fee_rules,
    _apply_option_market_rules,
)


class _MarketModelFlags(NamedTuple):
    """市场模型选择所需的资产类别标志."""

    has_simple_only_instruments: bool
    has_futures_instruments: bool
    has_options_instruments: bool
    has_non_futures_instruments: bool


def _derive_market_model_flags(
    *,
    configured_asset_names: Sequence[str],
    snapshot_asset_types: Iterable[str] = (),
    default_asset_name: Optional[str] = None,
    has_futures_templates: bool = False,
    simple_only_asset_names: Iterable[str] = (),
) -> _MarketModelFlags:
    """从配置的资产类型名与合约快照推导市场模型选择标志(回测与续跑共用).

    ``configured_asset_names`` 为小写资产类型名(``"futures"`` / ``"option"`` /
    ``"stock"`` 等), 未设置资产类型的配置传空串; ``snapshot_asset_types`` 为大写
    字符串(``"FUTURES"`` / ``"OPTION"`` / ``"CRYPTO"`` 等)。``default_asset_name``
    只在配置未显式给出期货/期权时补齐(与 ``asset_type=`` 缺省口径一致);
    ``simple_only_asset_names`` 是预构建合约上的资产类型(大小写不敏感), 含
    Crypto/Forex 时走 SimpleMarket。
    """
    names = [str(name) for name in configured_asset_names]
    snapshots = {str(asset).strip().upper() for asset in snapshot_asset_types if asset}
    simple_only = {
        str(asset).strip().upper() for asset in simple_only_asset_names if asset
    }
    has_futures = "futures" in names or "FUTURES" in snapshots
    has_options = "option" in names or "OPTION" in snapshots
    if default_asset_name is not None:
        if not has_futures:
            has_futures = default_asset_name == "futures"
        if not has_options:
            has_options = default_asset_name == "option"
    if has_futures_templates:
        has_futures = True
    has_non_futures = any(name != "futures" for name in names) or any(
        asset != "FUTURES" for asset in snapshots
    )
    has_simple_only = bool(simple_only & {"CRYPTO", "FOREX"}) or any(
        asset in {"CRYPTO", "FOREX"} for asset in snapshots
    )
    return _MarketModelFlags(
        has_simple_only_instruments=has_simple_only,
        has_futures_instruments=has_futures,
        has_options_instruments=has_options,
        has_non_futures_instruments=has_non_futures,
    )


def _apply_runtime_fee_config(
    engine: Any,
    *,
    commission_policy: Any,
    futures_rules: Any,
    options_rules: Any,
    market_rules: MarketRulesConfig,
    flags: _MarketModelFlags,
    stamp_tax_rate: float,
    transfer_fee_rate: float,
    min_commission: float,
    stamp_tax_schedule: Any,
    normalized_global_slippage: Any,
    round_fill_price: bool,
    volume_limit_pct: float,
    kwargs: Any,
    logger: logging.Logger,
    log_resume: bool = False,
) -> bool:
    """选市场模型并下发股票/基金/期货/期权费率、滑点与全局执行开关.

    回测与续跑共用: 顺序为 选市场 → 股票费率 → 全局费率 → 滑点 → 执行开关;
    返回是否走中国市场模型。品种级覆盖由调用方在之后用 ``_apply_instrument_overrides``
    下发(与全局开关互不覆盖)。
    """
    market_model_is_china = _select_market_model(
        engine,
        commission_policy=commission_policy,
        futures_rules=futures_rules,
        options_rules=options_rules,
        has_simple_only_instruments=flags.has_simple_only_instruments,
        has_futures_instruments=flags.has_futures_instruments,
        has_options_instruments=flags.has_options_instruments,
        has_non_futures_instruments=flags.has_non_futures_instruments,
    )
    _apply_stock_fee_policy(
        engine,
        commission_policy=commission_policy,
        stamp_tax_rate=stamp_tax_rate,
        transfer_fee_rate=transfer_fee_rate,
        min_commission=min_commission,
        stamp_tax_schedule=stamp_tax_schedule,
        logger=logger,
        log_resume=log_resume,
    )
    _apply_global_fee_rules(
        engine,
        commission_policy=commission_policy,
        futures_rules=futures_rules,
        options_rules=options_rules,
        market_rules=market_rules,
        has_futures_instruments=flags.has_futures_instruments,
        has_options_instruments=flags.has_options_instruments,
        market_model_is_china=market_model_is_china,
        transfer_fee_rate=transfer_fee_rate,
        min_commission=min_commission,
        kwargs=kwargs,
    )
    _apply_slippage_policy(engine, normalized_global_slippage)
    apply_execution_switches(
        engine,
        round_fill_price=round_fill_price,
        volume_limit_pct=volume_limit_pct,
    )
    return market_model_is_china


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
) -> bool:
    """按资产类别选择市场模型，返回是否走中国市场模型.

    市场模型只按资产类别/显式配置选择, 与 T+1 解耦: STOCK/FUND/FUTURES/OPTION
    走 ChinaMarket(费率口径与品种规则), 只有 Crypto/Forex 走 SimpleMarket。
    T+1 规则由各 Instrument 的 sellable_after_days 在撮合/日终结算中执行,
    两个市场模型共用同一套冻结/解冻逻辑。
    """
    market_model_is_china = False
    if has_simple_only_instruments:
        cast(Any, engine).use_simple_market_policy(
            commission_policy["type"], float(commission_policy["value"])
        )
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
    if stamp_tax_schedule:
        # 须在选定市场与下发固定费率之后: 切换市场会重置股票费率配置
        cast(Any, engine).set_stock_stamp_tax_schedule(stamp_tax_schedule)


def _apply_slippage_policy(
    engine: Any,
    normalized_global_slippage: Any,
) -> None:
    """下发全局滑点策略; 零滑点不下发."""
    if (
        normalized_global_slippage["type"] != "zero"
        and normalized_global_slippage["value"] > 0
    ):
        engine.set_slippage(
            normalized_global_slippage["type"],
            normalized_global_slippage["value"],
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
        )
    if has_options_instruments:
        # 全局期权费率 + 前缀规则(前缀规则原在下方 sessions 块内, 其间只有期货
        # 校验/费率/时段设置, 不重置期权费率, 提前到此处等价)。
        _apply_option_fee_rules(engine, options_rules)
    _apply_futures_rules_config(
        engine,
        futures_rules=futures_rules,
        market_rules=market_rules,
        has_futures_instruments=has_futures_instruments,
    )
