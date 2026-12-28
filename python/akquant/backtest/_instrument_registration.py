"""品种规格注册辅助：回测与续跑共用的 Instrument 构建循环."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from ..akquant import AssetType, Instrument
from ..rules.models import UNSET, InstrumentSpec, RuleSource
from ..rules.resolver import InstrumentRuleResolver
from ..rules.snapshot import instrument_snapshot_from_spec
from ..strategy import InstrumentSnapshot
from ._config_helpers import _explicit_false_validation_switch
from ._instrument_helpers import _default_tick_size_for_asset_type
from ._option_helpers import (
    _asset_type_to_upper_name,
    _normalize_expiry_date_yyyymmdd,
    _normalize_option_for_spec,
    _parse_asset_type_enum,
    _parse_option_margin_model,
    _parse_option_type,
    _parse_settlement_type,
)
from ._rule_dispatch import _apply_checkpoint_spec
from ._runtime_helpers import _resolve_config_spec, _sell_odd_lot_exempt_for


def _instrument_defaults_from_kwargs(kwargs: Mapping[str, Any]) -> Dict[str, Any]:
    """从 run_backtest / run_from_checkpoint 的 kwargs 提取品种默认值."""
    default_asset_type = kwargs.get("asset_type", AssetType.Stock)
    return {
        "multiplier": kwargs.get("multiplier", 1.0),
        "margin_ratio": kwargs.get("margin_ratio", 1.0),
        "asset_type": default_asset_type,
        # tick_size 缺省值按 asset_type 分流(基金 0.001, 其余 0.01), 显式传入的
        # tick_size 仍优先——见 _default_tick_size_for_asset_type。
        "tick_size": kwargs.get(
            "tick_size", _default_tick_size_for_asset_type(default_asset_type)
        ),
        "option_type": kwargs.get("option_type", None),
        "option_margin_model": kwargs.get("option_margin_model", None),
        "strike_price": kwargs.get("strike_price", None),
        "expiry_date": _normalize_expiry_date_yyyymmdd(kwargs.get("expiry_date", None)),
        "implied_volatility": kwargs.get("implied_volatility", None),
        "reference_volatility": kwargs.get("reference_volatility", None),
        "settlement_type": kwargs.get("settlement_type", None),
        "settlement_price": kwargs.get("settlement_price", None),
    }


def _register_instrument_specs(
    engine: Any,
    symbols: Iterable[str],
    *,
    prebuilt_instruments: Mapping[str, Any],
    inst_conf_map: Mapping[str, Any],
    resolver: InstrumentRuleResolver,
    market_rule_resolver: Any,
    futures_rules: Any,
    defaults: Mapping[str, Any],
    lot_size: Any,
    lot_size_default_source: str,
    run_trading_date: Any,
    restored_spec_map: Optional[Mapping[str, InstrumentSpec]] = None,
    resume_market_rules: Any = None,
    keep_broker_profile: bool = False,
    override_fields: Optional[set[str]] = None,
    logger: Any = None,
    log_checkpoint: bool = False,
    include_market: bool = False,
) -> Tuple[Dict[str, InstrumentSpec], Dict[str, InstrumentSnapshot]]:
    """解析每个标的的规格并注册到引擎，返回 (规格映射, 策略侧快照映射).

    优先级: 预构建 Instrument > InstrumentConfig > 运行级默认。
    ``restored_spec_map`` 不为 None 时走续跑合并(``_apply_checkpoint_spec``):
    显式配置字段优先, 其余字段沿用存档值。``include_market`` 控制构造
    ``Instrument`` 时是否写入解析出的 ``spec.identity.market`` (续跑路径写入,
    首次回测路径保持不写)。``log_checkpoint`` 为 True 时逐标的记录续跑注册日志。
    """
    default_multiplier = defaults["multiplier"]
    default_margin_ratio = defaults["margin_ratio"]
    default_asset_type = defaults["asset_type"]
    default_tick_size = defaults["tick_size"]
    default_option_type = defaults["option_type"]
    default_option_margin_model = defaults["option_margin_model"]
    default_strike_price = defaults["strike_price"]
    default_expiry_date = defaults["expiry_date"]
    default_implied_volatility = defaults["implied_volatility"]
    default_reference_volatility = defaults["reference_volatility"]
    default_settlement_type = defaults["settlement_type"]
    default_settlement_price = defaults["settlement_price"]

    instrument_specs: Dict[str, InstrumentSpec] = {}
    instrument_snapshots: Dict[str, InstrumentSnapshot] = {}

    for sym in symbols:
        # Priority: Pre-built Instrument > Config > Default
        if sym in prebuilt_instruments:
            prebuilt = prebuilt_instruments[sym]
            prebuilt_asset = _asset_type_to_upper_name(
                getattr(prebuilt, "asset_type", "")
            )
            raw_sellable = getattr(prebuilt, "sellable_after_days", UNSET)
            if raw_sellable is None:
                raw_sellable = UNSET
            raw_price_limit = getattr(prebuilt, "price_limit_pct", UNSET)
            if raw_price_limit is None:
                raw_price_limit = UNSET
            spec = resolver.resolve(
                sym,
                prebuilt_asset,
                market=getattr(prebuilt, "market", UNSET),
                board=getattr(prebuilt, "board", UNSET),
                tick_size=getattr(prebuilt, "tick_size", UNSET),
                lot_size=getattr(prebuilt, "lot_size", UNSET),
                multiplier=getattr(prebuilt, "multiplier", UNSET),
                margin_ratio=getattr(prebuilt, "margin_ratio", UNSET),
                min_quantity=getattr(prebuilt, "min_quantity", UNSET),
                quantity_step=getattr(prebuilt, "quantity_step", UNSET),
                sellable_after_days=raw_sellable,
                price_limit_pct=raw_price_limit,
                enforce_tick_size=_explicit_false_validation_switch(
                    prebuilt, "enforce_tick_size"
                ),
                enforce_lot_size=_explicit_false_validation_switch(
                    prebuilt, "enforce_lot_size"
                ),
                enforce_price_limit=_explicit_false_validation_switch(
                    prebuilt, "enforce_price_limit"
                ),
                option_margin_model=getattr(prebuilt, "option_margin_model", UNSET),
                option_type=getattr(prebuilt, "option_type", UNSET),
                strike_price=getattr(prebuilt, "strike_price", UNSET),
                expiry_date=getattr(prebuilt, "expiry_date", UNSET),
                underlying_symbol=getattr(prebuilt, "underlying_symbol", UNSET),
                implied_volatility=getattr(prebuilt, "implied_volatility", UNSET),
                reference_volatility=getattr(prebuilt, "reference_volatility", UNSET),
                settlement_type=getattr(prebuilt, "settlement_type", UNSET),
                settlement_price=getattr(prebuilt, "settlement_price", UNSET),
                trading_date=run_trading_date,
                contract_source=RuleSource.INSTRUMENT_OBJECT.value,
                explicit_sellable_source=RuleSource.INSTRUMENT_OBJECT.value,
            )
            if restored_spec_map is not None:
                merged_spec = _apply_checkpoint_spec(
                    spec,
                    restored_spec_map.get(sym),
                    resume_market_rules,
                    keep_broker_profile=keep_broker_profile,
                    override_fields=override_fields,
                )
                if merged_spec is not None:
                    spec = merged_spec
            instrument_specs[sym] = spec
            resolved_prebuilt = prebuilt
            if hasattr(prebuilt, "with_sellable_after_days"):
                resolved_prebuilt = prebuilt.with_sellable_after_days(
                    spec.trading.sellable_after_days
                )
            if hasattr(resolved_prebuilt, "with_validation_flags"):
                resolved_prebuilt = resolved_prebuilt.with_validation_flags(
                    spec.trading.validation.tick_size,
                    spec.trading.validation.lot_size,
                    spec.trading.validation.price_limit,
                    spec.identity.board,
                )
            engine.add_instrument(resolved_prebuilt)
            instrument_snapshots[sym] = instrument_snapshot_from_spec(
                spec,
                sell_odd_lot_exempt=_sell_odd_lot_exempt_for(market_rule_resolver, sym),
            )
            if log_checkpoint:
                logger.info(
                    "Re-registered configured instrument for checkpoint resume: %s",
                    sym,
                )
            continue

        # Determine lot_size for this symbol
        current_lot_size: Optional[float] = None
        if isinstance(lot_size, int):
            current_lot_size = float(lot_size)
        elif isinstance(lot_size, dict):
            raw_lot_size = lot_size.get(sym)
            if raw_lot_size is not None:
                current_lot_size = float(raw_lot_size)
        fallback_lot_size = float(current_lot_size or 1.0)
        fallback_lot_source = (
            lot_size_default_source
            if current_lot_size is not None
            else RuleSource.FRAMEWORK_DEFAULT.value
        )

        # Check specific config
        i_conf = inst_conf_map.get(sym)
        if i_conf is not None:
            option_overrides = _normalize_option_for_spec(
                option_type=i_conf.option_type,
                option_margin_model=i_conf.option_margin_model,
                strike_price=i_conf.strike_price,
                expiry_date=i_conf.expiry_date,
                underlying_symbol=i_conf.underlying_symbol,
                implied_volatility=i_conf.implied_volatility,
                reference_volatility=i_conf.reference_volatility,
                settlement_type=i_conf.settlement_type,
                settlement_price=i_conf.settlement_price,
            )
            spec = _resolve_config_spec(
                resolver,
                i_conf,
                default_asset_type,
                trading_date=run_trading_date,
                fallback_lot_size=fallback_lot_size,
                fallback_lot_source=fallback_lot_source,
                extra_overrides=option_overrides,
            )
            static_attrs = getattr(i_conf, "static_attrs", {})
            if static_attrs is None:
                static_attrs = {}
            if not isinstance(static_attrs, dict):
                raise TypeError(
                    "InstrumentConfig.static_attrs must be Dict[str, scalar]"
                )
        else:
            option_overrides = _normalize_option_for_spec(
                option_type=default_option_type,
                option_margin_model=default_option_margin_model,
                strike_price=default_strike_price,
                expiry_date=default_expiry_date,
                underlying_symbol=None,
                implied_volatility=default_implied_volatility,
                reference_volatility=default_reference_volatility,
                settlement_type=default_settlement_type,
                settlement_price=default_settlement_price,
            )
            futures_match = (
                futures_rules.match_template(sym) if futures_rules is not None else None
            )
            spec = resolver.resolve(
                sym,
                "FUTURES" if futures_match is not None else default_asset_type,
                tick_size=(
                    UNSET
                    if futures_match is not None and futures_match.tick_size is not None
                    else default_tick_size
                ),
                default_lot_size=fallback_lot_size,
                default_lot_source=fallback_lot_source,
                multiplier=(
                    UNSET
                    if futures_match is not None
                    and futures_match.multiplier is not None
                    else default_multiplier
                ),
                margin_ratio=(
                    UNSET
                    if futures_match is not None
                    and futures_match.margin_ratio is not None
                    else default_margin_ratio
                ),
                trading_date=run_trading_date,
                contract_source=RuleSource.FRAMEWORK_DEFAULT.value,
                **option_overrides,
            )
            static_attrs = {}
        if restored_spec_map is not None:
            merged_spec = _apply_checkpoint_spec(
                spec,
                restored_spec_map.get(sym),
                resume_market_rules,
                keep_broker_profile=keep_broker_profile,
                override_fields=override_fields,
            )
            if merged_spec is not None:
                spec = merged_spec
        instrument_specs[sym] = spec

        p_asset_type = _parse_asset_type_enum(spec.identity.asset_type)
        p_multiplier = float(spec.contract.multiplier)
        p_margin = float(spec.trading.margin_ratio)
        p_tick = float(spec.contract.tick_size)
        p_lot = float(spec.contract.lot_size)
        p_min_quantity = spec.contract.min_quantity
        p_quantity_step = spec.contract.quantity_step
        p_sellable_after_days = spec.trading.sellable_after_days

        option_meta = dict(spec.contract.option or {})
        p_opt_type = _parse_option_type(option_meta.get("option_type"))
        p_option_margin_model = _parse_option_margin_model(
            option_meta.get("option_margin_model")
        )
        p_strike = option_meta.get("strike_price")
        p_expiry = _normalize_expiry_date_yyyymmdd(option_meta.get("expiry_date"))
        p_underlying = option_meta.get("underlying_symbol")
        p_implied_volatility = option_meta.get("implied_volatility")
        p_reference_volatility = option_meta.get("reference_volatility")
        p_settlement_type, p_settlement_mode = _parse_settlement_type(
            option_meta.get("settlement_type")
        )
        p_settlement_price = option_meta.get("settlement_price")

        if p_asset_type not in (AssetType.Futures, AssetType.Option):
            p_settlement_type = None
            p_settlement_mode = None
            # 期权的 settlement_price 表示"到期日标的结算价", 到期结算时优先使用
            if p_asset_type != AssetType.Option:
                p_settlement_price = None
        if p_asset_type != AssetType.Option:
            p_option_margin_model = None
            p_implied_volatility = None
            p_reference_volatility = None
        if (
            p_settlement_mode == "SETTLEMENT_PRICE"
            and p_settlement_price is None
            and p_asset_type == AssetType.Futures
        ):
            raise ValueError(
                "settlement_price is required for "
                f"settlement_type=settlement_price ({sym})"
            )

        instrument_kwargs: Dict[str, Any] = {
            "symbol": sym,
            "asset_type": p_asset_type,
            "multiplier": p_multiplier,
            "margin_ratio": p_margin,
            "tick_size": p_tick,
            "option_type": p_opt_type,
            "strike_price": p_strike,
            "expiry_date": p_expiry,
            "lot_size": p_lot,
            "underlying_symbol": p_underlying,
            "settlement_type": p_settlement_type,
            "settlement_price": p_settlement_price,
            "option_margin_model": p_option_margin_model,
            "implied_volatility": p_implied_volatility,
            "reference_volatility": p_reference_volatility,
            "sellable_after_days": p_sellable_after_days,
            "min_quantity": p_min_quantity,
            "quantity_step": p_quantity_step,
            "board": spec.identity.board,
            "enforce_tick_size": spec.trading.validation.tick_size,
            "enforce_lot_size": spec.trading.validation.lot_size,
            "enforce_price_limit": spec.trading.validation.price_limit,
        }
        if include_market:
            instrument_kwargs["market"] = spec.identity.market
        engine.add_instrument(Instrument(**instrument_kwargs))
        instrument_snapshots[sym] = instrument_snapshot_from_spec(
            spec,
            static_attrs=static_attrs,
            sell_odd_lot_exempt=_sell_odd_lot_exempt_for(market_rule_resolver, sym),
        )
        if log_checkpoint:
            logger.info(
                "Re-registered configured instrument for checkpoint resume: %s",
                sym,
            )

    return instrument_specs, instrument_snapshots
