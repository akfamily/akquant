from __future__ import annotations

import inspect
from datetime import date, datetime
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .config import BrokerProfile, MarketRulesConfig, resolve_broker_profile
from .market import (
    MARKET_SOURCE_TIMEZONE_FALLBACK,
    T1_SUPPORTED_ASSET_TYPES,
    infer_asset_type,
    infer_exchange,
    market_default_sellable_after_days,
    normalize_asset_type,
    resolve_board,
    resolve_market,
    validate_default_sellable_after_days,
    validate_sellable_after_days,
)
from .models import (
    UNSET,
    ContractSpec,
    CostSpec,
    ExecutionPolicy,
    InstrumentIdentity,
    InstrumentSpec,
    RuleSource,
    TradeState,
    TradingRuleSpec,
    ValidationFlags,
)
from .presets import PRODUCT_PRESETS, expand_product_preset, resolve_product_preset
from .tables.cn_stock import CNStockPriceLimitTable

_PRESET_SOURCE = "preset"
_MARKET_RULES_SOURCE = "market_rules"


def validate_price_limit_pct(value: Any, *, symbol: str = "") -> Optional[float]:
    """校验涨跌幅比例并返回 float; None 原样返回, 非法值抛 ValueError."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        suffix = f" ({symbol})" if symbol else ""
        raise ValueError(
            f"price_limit_pct must be a number in [0, 1){suffix}; got {value!r}"
        )
    pct = float(value)
    if pct < 0 or pct >= 1:
        raise ValueError(f"price_limit_pct must be in [0, 1); got {value!r}")
    return pct


def _normalize_schedule(
    schedule: Sequence[Tuple[Any, float]],
) -> Tuple[Tuple[date, float], ...]:
    """把生效日期时间表归一为 ``(date, float)`` 元组，不依赖 pandas."""
    result: list[Tuple[date, float]] = []
    for day, rate in schedule:
        if isinstance(day, datetime):
            day_value = day.date()
        elif isinstance(day, date):
            day_value = day
        else:
            day_value = date.fromisoformat(str(day))
        result.append((day_value, float(rate)))
    return tuple(result)


def _first_set(*values: Any) -> Any:
    """返回第一个既不是 ``UNSET`` 也不是 ``None`` 的值."""
    for value in values:
        if value is not UNSET and value is not None:
            return value
    return None


def _call_rule_resolver(rule_fn: Any, symbol: str) -> Any:
    """按公共协议 ``resolve_rule(symbol, timestamp)`` 调用规则表查询.

    规则表查询不依赖"当前日期", 这里时间戳传 ``None``。为兼容只接受一个参数的
    旧式自定义规则表, 先用 ``inspect.signature`` 判断参数个数再决定调用形式,
    不通过捕获 ``TypeError`` 回退(那会吞掉规则表内部的类型错误)。
    """
    try:
        sig = inspect.signature(rule_fn)
    except (TypeError, ValueError):
        return rule_fn(symbol, None)
    has_varargs = False
    positional_count = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            has_varargs = True
        elif param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional_count += 1
    if has_varargs or positional_count >= 2:
        return rule_fn(symbol, None)
    return rule_fn(symbol)


def _resolve_layered_value(
    explicit: Any,
    *,
    explicit_source: str,
    profile_value: Any,
    table_value: Any = None,
    table_source: str = RuleSource.RULE_TABLE.value,
    explicit_default: Any = None,
    default: Any,
    default_source: str,
    sources: Dict[str, str],
    field: str,
) -> Any:
    """按 显式 > 显式运行级入参 > BrokerProfile > 规则表 > 全局默认 解析并记录来源."""
    if explicit is not UNSET and explicit is not None:
        sources[field] = explicit_source
        return explicit
    if explicit_default is not None:
        sources[field] = RuleSource.EXPLICIT_DEFAULT.value
        return explicit_default
    if profile_value is not None:
        sources[field] = RuleSource.BROKER_PROFILE.value
        return profile_value
    if table_value is not None:
        sources[field] = table_source
        return table_value
    sources[field] = default_source
    return default


def _resolve_contract_field(
    explicit: Any,
    *,
    preset_value: Any,
    template_value: Any,
    default: float,
    field: str,
    explicit_source: str,
    sources: Dict[str, str],
    default_source: str = RuleSource.FRAMEWORK_DEFAULT.value,
) -> Tuple[float, str]:
    """按 显式 > 预设 > 期货模板 > 默认 解析合约数值字段并记录来源."""
    if explicit is not UNSET and explicit is not None:
        resolved = float(explicit)
        if resolved <= 0:
            raise ValueError(f"{field} must be > 0, got {explicit!r}")
        sources[field] = explicit_source
        return resolved, "explicit"
    if preset_value is not None:
        resolved = float(preset_value)
        if resolved <= 0:
            raise ValueError(f"{field} must be > 0, got {preset_value!r}")
        sources[field] = _PRESET_SOURCE
        return resolved, "preset"
    if template_value is not None:
        resolved = float(template_value)
        if resolved <= 0:
            raise ValueError(f"{field} must be > 0, got {template_value!r}")
        sources[field] = RuleSource.RULE_TABLE.value
        return resolved, "template"
    sources[field] = default_source
    return default, "default"


def _resolve_margin_ratio(
    explicit: Any,
    *,
    preset_value: Any,
    state: Optional[TradeState],
    template_value: Any,
    default: float,
    explicit_source: str,
    sources: Dict[str, str],
) -> Tuple[float, str]:
    """按 显式 > 预设 > 当日状态 > 期货模板 > 框架默认 解析保证金比例."""
    if explicit is not UNSET and explicit is not None:
        resolved = float(explicit)
        if resolved <= 0:
            raise ValueError(f"margin_ratio must be > 0, got {explicit!r}")
        sources["margin_ratio"] = explicit_source
        return resolved, "explicit"
    if preset_value is not None:
        resolved = float(preset_value)
        if resolved <= 0:
            raise ValueError(f"margin_ratio must be > 0, got {preset_value!r}")
        sources["margin_ratio"] = _PRESET_SOURCE
        return resolved, "preset"
    if state is not None and state.margin_ratio is not None:
        resolved = float(state.margin_ratio)
        if resolved <= 0:
            raise ValueError(f"margin_ratio must be > 0, got {state.margin_ratio!r}")
        sources["margin_ratio"] = RuleSource.DAILY_STATE.value
        return resolved, "state"
    if template_value is not None:
        resolved = float(template_value)
        if resolved <= 0:
            raise ValueError(f"margin_ratio must be > 0, got {template_value!r}")
        sources["margin_ratio"] = RuleSource.RULE_TABLE.value
        return resolved, "template"
    sources["margin_ratio"] = RuleSource.FRAMEWORK_DEFAULT.value
    return default, "default"


def _validation_source(
    explicit: Any,
    *,
    template_value: Any,
    market_rules: Optional[MarketRulesConfig],
    explicit_source: str,
) -> str:
    """记录校验开关的来源：显式 > 期货模板 > 运行级 market_rules > 市场默认."""
    if explicit is not UNSET and explicit is not None:
        return explicit_source
    if template_value is not None:
        return RuleSource.RULE_TABLE.value
    if market_rules is not None:
        return _MARKET_RULES_SOURCE
    return RuleSource.MARKET_DEFAULT.value


def resolve_instrument_spec(
    symbol: str,
    asset_type: Any = UNSET,
    *,
    preset: Any = UNSET,
    market: Any = UNSET,
    board: Any = UNSET,
    tick_size: Any = UNSET,
    lot_size: Any = UNSET,
    min_quantity: Any = UNSET,
    quantity_step: Any = UNSET,
    multiplier: Any = UNSET,
    margin_ratio: Any = UNSET,
    sellable_after_days: Any = UNSET,
    price_limit_pct: Any = UNSET,
    commission_rate: Any = UNSET,
    min_commission: Any = UNSET,
    stamp_tax_rate: Any = UNSET,
    transfer_fee_rate: Any = UNSET,
    slippage: Any = UNSET,
    volume_limit_pct: Any = UNSET,
    round_fill_price: Any = UNSET,
    enforce_tick_size: Any = UNSET,
    enforce_lot_size: Any = UNSET,
    enforce_price_limit: Any = UNSET,
    session_template: Any = UNSET,
    option_margin_model: Any = UNSET,
    option_type: Any = UNSET,
    strike_price: Any = UNSET,
    expiry_date: Any = UNSET,
    underlying_symbol: Any = UNSET,
    implied_volatility: Any = UNSET,
    reference_volatility: Any = UNSET,
    settlement_type: Any = UNSET,
    settlement_price: Any = UNSET,
    default_sellable_after_days: Optional[int] = None,
    timezone: Optional[str] = None,
    trading_date: Optional[date] = None,
    state: Optional[TradeState] = None,
    price_limit_table: Optional[CNStockPriceLimitTable] = None,
    contract_source: str = RuleSource.INSTRUMENT_CONFIG.value,
    explicit_sellable_source: str = RuleSource.INSTRUMENT_CONFIG.value,
    market_rules: Optional[MarketRulesConfig] = None,
    broker_profile: Optional[BrokerProfile] = None,
    explicit_defaults: Optional[Mapping[str, Any]] = None,
    default_commission_rate: float = 0.0,
    default_min_commission: float = 0.0,
    default_stamp_tax_rate: float = 0.0,
    default_transfer_fee_rate: float = 0.0,
    default_stamp_tax_schedule: Sequence[Tuple[Any, float]] = (),
    default_slippage: Optional[Mapping[str, Any]] = None,
    default_volume_limit_pct: float = 0.0,
    default_round_fill_price: bool = True,
    default_sources: Optional[Mapping[str, str]] = None,
    default_lot_size: Optional[float] = None,
    default_lot_source: Optional[str] = None,
) -> InstrumentSpec:
    """按显式配置、运行级入参、券商模板、当日状态、规则表与默认值解析品种规则."""
    explicit_defaults_map: Dict[str, Any] = dict(explicit_defaults or {})
    default_sources_map: Dict[str, str] = dict(default_sources or {})
    profile = resolve_broker_profile(broker_profile)

    preset_name = resolve_product_preset(preset)
    if preset is not UNSET and preset is not None and preset_name is None:
        available = ", ".join(sorted(PRODUCT_PRESETS))
        raise ValueError(f"Unknown product preset: {preset!r}; available: {available}")
    if preset_name is None:
        preset_name = resolve_product_preset(asset_type)
    preset_values: Dict[str, Any] = {}
    if preset_name is not None:
        preset_values = expand_product_preset(preset_name)

    preset_used: set[str] = set()
    merged: Dict[str, Any] = {
        "sellable_after_days": sellable_after_days,
        "option_margin_model": option_margin_model,
    }
    for field_name in list(merged):
        value = merged[field_name]
        if (value is UNSET or value is None) and field_name in preset_values:
            merged[field_name] = preset_values[field_name]
            preset_used.add(field_name)
    sellable_after_days = merged["sellable_after_days"]
    option_margin_model = merged["option_margin_model"]

    asset_from_preset = False
    if preset_name is not None and (
        asset_type is UNSET
        or asset_type is None
        or resolve_product_preset(asset_type) is not None
    ):
        if "asset_type" in preset_values:
            asset_type = preset_values["asset_type"]
            asset_from_preset = True

    explicit_market = None if market is UNSET else market
    resolved_market, market_source = resolve_market(explicit_market, symbol, timezone)
    resolved_board, board_source = resolve_board(
        None if board is UNSET else board, symbol, resolved_market
    )
    if asset_type is not UNSET and asset_type is not None:
        asset = normalize_asset_type(asset_type)
        asset_source = (
            _PRESET_SOURCE if asset_from_preset else RuleSource.INSTRUMENT_CONFIG.value
        )
    else:
        inferred = infer_asset_type(symbol, resolved_market, resolved_board)
        if inferred is None:
            raise ValueError(
                f"无法推断 {symbol} 的 asset_type：请显式设置 asset_type 或 board"
            )
        asset = inferred
        asset_source = RuleSource.MARKET_DEFAULT.value
    sources: Dict[str, str] = {
        "asset_type": asset_source,
        "market": market_source,
        "board": board_source,
    }

    futures_template = None
    futures_table = None
    if market_rules is not None and asset == "FUTURES":
        for table in market_rules.rule_tables:
            match = getattr(table, "match_template", None)
            if callable(match):
                futures_table = table
                futures_template = match(symbol)
                if futures_template is not None:
                    break

    template_used = False
    default_tick = 0.001 if asset == "FUND" else 0.01
    resolved_tick, tick_kind = _resolve_contract_field(
        tick_size,
        preset_value=preset_values.get("tick_size"),
        template_value=getattr(futures_template, "tick_size", None),
        default=default_tick,
        field="tick_size",
        explicit_source=contract_source,
        sources=sources,
    )
    template_used = template_used or tick_kind == "template"
    if default_lot_size is not None:
        default_lot_value = float(default_lot_size)
        if default_lot_value <= 0:
            raise ValueError(f"lot_size must be > 0, got {default_lot_size!r}")
        default_lot_default_source = (
            default_lot_source or RuleSource.FRAMEWORK_DEFAULT.value
        )
    else:
        default_lot_value = 1.0
        default_lot_default_source = RuleSource.FRAMEWORK_DEFAULT.value
    resolved_lot, lot_kind = _resolve_contract_field(
        lot_size,
        preset_value=preset_values.get("lot_size"),
        template_value=getattr(futures_template, "lot_size", None),
        default=default_lot_value,
        field="lot_size",
        explicit_source=contract_source,
        sources=sources,
        default_source=default_lot_default_source,
    )
    template_used = template_used or lot_kind == "template"
    resolved_multiplier, multiplier_kind = _resolve_contract_field(
        multiplier,
        preset_value=preset_values.get("multiplier"),
        template_value=getattr(futures_template, "multiplier", None),
        default=1.0,
        field="multiplier",
        explicit_source=contract_source,
        sources=sources,
    )
    template_used = template_used or multiplier_kind == "template"
    resolved_margin, margin_kind = _resolve_margin_ratio(
        margin_ratio,
        preset_value=preset_values.get("margin_ratio"),
        state=state,
        template_value=getattr(futures_template, "margin_ratio", None),
        default=1.0,
        explicit_source=contract_source,
        sources=sources,
    )
    template_used = template_used or margin_kind == "template"

    if sellable_after_days is not UNSET and sellable_after_days is not None:
        days = validate_sellable_after_days(asset, sellable_after_days, symbol=symbol)
        sellable_source = (
            _PRESET_SOURCE
            if "sellable_after_days" in preset_used
            else explicit_sellable_source
        )
    elif default_sellable_after_days is not None:
        value = validate_default_sellable_after_days(default_sellable_after_days)
        days = 0 if asset not in T1_SUPPORTED_ASSET_TYPES else value
        sellable_source = RuleSource.EXPLICIT_DEFAULT.value
    else:
        days = market_default_sellable_after_days(asset, resolved_market)
        sellable_source = (
            RuleSource.TIMEZONE_FALLBACK.value
            if market_source == MARKET_SOURCE_TIMEZONE_FALLBACK
            else RuleSource.MARKET_DEFAULT.value
        )
    sources["sellable_after_days"] = sellable_source

    rule_ids: Dict[str, str] = {}
    if price_limit_pct is not UNSET and price_limit_pct is not None:
        pct = validate_price_limit_pct(price_limit_pct, symbol=symbol)
        price_source = RuleSource.INSTRUMENT_CONFIG.value
    elif state is not None and state.price_limit_pct is not None:
        pct = validate_price_limit_pct(state.price_limit_pct, symbol=symbol)
        price_source = RuleSource.DAILY_STATE.value
    elif (
        resolved_board is not None
        and trading_date is not None
        and price_limit_table is not None
    ):
        entry = price_limit_table.lookup(resolved_board, trading_date)
        if entry is None:
            pct = None
            price_source = RuleSource.NONE.value
        else:
            pct = entry.pct
            price_source = RuleSource.RULE_TABLE.value
            rule_ids["price_limit_pct"] = entry.rule_id
    else:
        pct = None
        price_source = RuleSource.NONE.value
    sources["price_limit_pct"] = price_source

    table_rule = None
    if market_rules is not None:
        for table in market_rules.rule_tables:
            rule_fn = getattr(table, "resolve_rule", None)
            if callable(rule_fn):
                candidate = _call_rule_resolver(rule_fn, symbol)
                if candidate is not None:
                    table_rule = candidate
                    break

    if min_quantity is not UNSET and min_quantity is not None:
        resolved_min_quantity: Any = min_quantity
        sources["min_quantity"] = contract_source
    elif (
        table_rule is not None and getattr(table_rule, "min_quantity", None) is not None
    ):
        resolved_min_quantity = table_rule.min_quantity
        sources["min_quantity"] = RuleSource.RULE_TABLE.value
    else:
        resolved_min_quantity = None
        sources["min_quantity"] = RuleSource.FRAMEWORK_DEFAULT.value
    if quantity_step is not UNSET and quantity_step is not None:
        resolved_quantity_step: Any = quantity_step
        sources["quantity_step"] = contract_source
    elif (
        table_rule is not None
        and getattr(table_rule, "quantity_step", None) is not None
    ):
        resolved_quantity_step = table_rule.quantity_step
        sources["quantity_step"] = RuleSource.RULE_TABLE.value
    else:
        resolved_quantity_step = None
        sources["quantity_step"] = RuleSource.FRAMEWORK_DEFAULT.value

    resolved_commission = _resolve_layered_value(
        commission_rate,
        explicit_source=contract_source,
        profile_value=getattr(profile, "commission_rate", None),
        table_value=getattr(futures_template, "commission_rate", None),
        explicit_default=explicit_defaults_map.get("commission_rate"),
        default=float(default_commission_rate),
        default_source=default_sources_map.get(
            "commission_rate", RuleSource.STRATEGY_DEFAULT.value
        ),
        sources=sources,
        field="commission_rate",
    )
    if (
        sources["commission_rate"] == RuleSource.RULE_TABLE.value
        and getattr(futures_template, "commission_rate", None) is not None
    ):
        template_used = True
    resolved_min_commission = _resolve_layered_value(
        min_commission,
        explicit_source=contract_source,
        profile_value=getattr(profile, "min_commission", None),
        explicit_default=explicit_defaults_map.get("min_commission"),
        default=float(default_min_commission),
        default_source=default_sources_map.get(
            "min_commission", RuleSource.STRATEGY_DEFAULT.value
        ),
        sources=sources,
        field="min_commission",
    )
    resolved_stamp_tax = _resolve_layered_value(
        stamp_tax_rate,
        explicit_source=contract_source,
        profile_value=getattr(profile, "stamp_tax_rate", None),
        explicit_default=explicit_defaults_map.get("stamp_tax_rate"),
        default=float(default_stamp_tax_rate),
        default_source=default_sources_map.get(
            "stamp_tax_rate", RuleSource.STRATEGY_DEFAULT.value
        ),
        sources=sources,
        field="stamp_tax_rate",
    )
    resolved_transfer_fee = _resolve_layered_value(
        transfer_fee_rate,
        explicit_source=contract_source,
        profile_value=getattr(profile, "transfer_fee_rate", None),
        explicit_default=explicit_defaults_map.get("transfer_fee_rate"),
        default=float(default_transfer_fee_rate),
        default_source=default_sources_map.get(
            "transfer_fee_rate", RuleSource.STRATEGY_DEFAULT.value
        ),
        sources=sources,
        field="transfer_fee_rate",
    )

    explicit_schedule = tuple(explicit_defaults_map.get("stamp_tax_schedule") or ())
    profile_schedule = tuple(getattr(profile, "stamp_tax_schedule", ()) or ())
    if explicit_schedule:
        schedule = explicit_schedule
        sources["stamp_tax_schedule"] = RuleSource.EXPLICIT_DEFAULT.value
    elif profile_schedule:
        schedule = profile_schedule
        sources["stamp_tax_schedule"] = RuleSource.BROKER_PROFILE.value
    else:
        schedule = tuple(default_stamp_tax_schedule or ())
        sources["stamp_tax_schedule"] = default_sources_map.get(
            "stamp_tax_schedule", RuleSource.STRATEGY_DEFAULT.value
        )
    normalized_schedule = _normalize_schedule(schedule)

    resolved_slippage_value = _resolve_layered_value(
        slippage,
        explicit_source=contract_source,
        profile_value=getattr(profile, "slippage", None),
        explicit_default=explicit_defaults_map.get("slippage"),
        default=default_slippage,
        default_source=default_sources_map.get(
            "slippage", RuleSource.STRATEGY_DEFAULT.value
        ),
        sources=sources,
        field="slippage",
    )
    if resolved_slippage_value is None:
        resolved_slippage: Optional[Dict[str, Any]] = None
    elif isinstance(resolved_slippage_value, Mapping):
        resolved_slippage = dict(resolved_slippage_value)
    else:
        # 保留非法形态（如裸数字），由回测/引擎层按既有口径报迁移错误。
        resolved_slippage = resolved_slippage_value
    resolved_volume_limit = _resolve_layered_value(
        volume_limit_pct,
        explicit_source=contract_source,
        profile_value=getattr(profile, "volume_limit_pct", None),
        explicit_default=explicit_defaults_map.get("volume_limit_pct"),
        default=float(default_volume_limit_pct),
        default_source=default_sources_map.get(
            "volume_limit_pct", RuleSource.STRATEGY_DEFAULT.value
        ),
        sources=sources,
        field="volume_limit_pct",
    )
    resolved_round_fill = _resolve_layered_value(
        round_fill_price,
        explicit_source=contract_source,
        profile_value=None,
        explicit_default=explicit_defaults_map.get("round_fill_price"),
        default=bool(default_round_fill_price),
        default_source=default_sources_map.get(
            "round_fill_price", RuleSource.STRATEGY_DEFAULT.value
        ),
        sources=sources,
        field="round_fill_price",
    )

    global_tick = market_rules.enforce_tick_size if market_rules is not None else True
    global_lot = market_rules.enforce_lot_size if market_rules is not None else True
    global_pl = market_rules.enforce_price_limit if market_rules is not None else True
    template_tick = getattr(futures_template, "enforce_tick_size", None)
    template_lot = getattr(futures_template, "enforce_lot_size", None)
    table_tick = (
        getattr(futures_table, "enforce_tick_size", None)
        if futures_table is not None
        else None
    )
    table_lot = (
        getattr(futures_table, "enforce_lot_size", None)
        if futures_table is not None
        else None
    )
    inst_tick = _first_set(enforce_tick_size, template_tick, table_tick, True)
    inst_lot = _first_set(enforce_lot_size, template_lot, table_lot, True)
    inst_pl = _first_set(enforce_price_limit, True, True)
    price_limit_disabled = pct is not None and pct <= 0
    validation = ValidationFlags(
        tick_size=bool(global_tick and inst_tick),
        lot_size=bool(global_lot and inst_lot),
        price_limit=bool(global_pl and inst_pl and not price_limit_disabled),
    )
    sources["enforce_tick_size"] = _validation_source(
        enforce_tick_size,
        template_value=template_tick if template_tick is not None else table_tick,
        market_rules=market_rules,
        explicit_source=contract_source,
    )
    sources["enforce_lot_size"] = _validation_source(
        enforce_lot_size,
        template_value=template_lot if template_lot is not None else table_lot,
        market_rules=market_rules,
        explicit_source=contract_source,
    )
    sources["enforce_price_limit"] = _validation_source(
        enforce_price_limit,
        template_value=None,
        market_rules=market_rules,
        explicit_source=contract_source,
    )
    if session_template is not UNSET and session_template is not None:
        resolved_session: Optional[str] = str(session_template)
        sources["session_template"] = contract_source
    else:
        resolved_session = None
        sources["session_template"] = RuleSource.NONE.value

    if template_used and futures_template is not None:
        rule_ids["contract"] = (
            f"cn_futures:template:{getattr(futures_template, 'symbol_prefix', '')}"
        )

    option_payload: Dict[str, Any] = {}
    for key, value in {
        "option_type": option_type,
        "strike_price": strike_price,
        "expiry_date": expiry_date,
        "underlying_symbol": underlying_symbol,
        "option_margin_model": option_margin_model,
        "implied_volatility": implied_volatility,
        "reference_volatility": reference_volatility,
        "settlement_type": settlement_type,
        "settlement_price": settlement_price,
    }.items():
        if value is not UNSET and value is not None:
            option_payload[key] = value
    if asset == "OPTION" and "option_margin_model" not in option_payload:
        option_payload["option_margin_model"] = "CHINA_SINGLE_LEG"
    option_spec = option_payload or None
    explicit_switches: Dict[str, bool] = {}
    for switch_key, raw_switch in (
        ("tick_size", enforce_tick_size),
        ("lot_size", enforce_lot_size),
        ("price_limit", enforce_price_limit),
    ):
        if raw_switch is not UNSET and raw_switch is not None:
            explicit_switches[switch_key] = bool(raw_switch)

    spec = InstrumentSpec(
        identity=InstrumentIdentity(
            symbol=symbol,
            asset_type=asset,
            market=resolved_market,
            exchange=infer_exchange(symbol, resolved_market),
            board=resolved_board,
            currency=None,
            timezone=timezone,
        ),
        contract=ContractSpec(
            multiplier=resolved_multiplier,
            tick_size=resolved_tick,
            lot_size=resolved_lot,
            min_quantity=resolved_min_quantity,
            quantity_step=resolved_quantity_step,
            expiry_date=None,
            option=option_spec,
        ),
        trading=TradingRuleSpec(
            sellable_after_days=days,
            price_limit_pct=pct,
            margin_ratio=resolved_margin,
            session_template=resolved_session,
            short_selling=False,
            validation=validation,
        ),
        cost=CostSpec(
            commission_rate=float(resolved_commission),
            min_commission=float(resolved_min_commission),
            stamp_tax_rate=float(resolved_stamp_tax),
            transfer_fee_rate=float(resolved_transfer_fee),
            stamp_tax_schedule=normalized_schedule,
        ),
        execution=ExecutionPolicy(
            slippage=resolved_slippage,
            volume_limit_pct=float(resolved_volume_limit),
            round_fill_price=bool(resolved_round_fill),
        ),
        sources=sources,
        rule_ids=rule_ids,
        rule_version=(
            price_limit_table.version if price_limit_table is not None else "none"
        ),
        explicit_switches=explicit_switches,
    )
    return spec


_INSTRUMENT_CONFIG_FIELDS = (
    "asset_type",
    "market",
    "board",
    "tick_size",
    "lot_size",
    "min_quantity",
    "quantity_step",
    "multiplier",
    "margin_ratio",
    "sellable_after_days",
    "price_limit_pct",
    "commission_rate",
    "min_commission",
    "stamp_tax_rate",
    "transfer_fee_rate",
    "slippage",
    "volume_limit_pct",
    "round_fill_price",
    "enforce_tick_size",
    "enforce_lot_size",
    "enforce_price_limit",
    "session_template",
)
_OPTION_CONFIG_FIELDS = (
    "option_type",
    "strike_price",
    "expiry_date",
    "underlying_symbol",
    "option_margin_model",
    "implied_volatility",
    "reference_volatility",
    "settlement_type",
    "settlement_price",
)


def _explicit_value(config: Any, name: str) -> Any:
    """读取配置对象上的显式值；UNSET/None 视为未设置."""
    value = getattr(config, name, UNSET)
    return UNSET if value is UNSET or value is None else value


def resolve_instrument_config(
    config: Any,
    *,
    symbol: Optional[str] = None,
    **kwargs: Any,
) -> InstrumentSpec:
    """从 InstrumentConfig（鸭子类型）读取显式覆盖并解析品种规格."""
    sym = symbol if symbol is not None else str(getattr(config, "symbol", None) or "")
    if not sym:
        raise ValueError("symbol is required to resolve InstrumentConfig")
    options: Dict[str, Any] = {}
    for name in _INSTRUMENT_CONFIG_FIELDS:
        value = _explicit_value(config, name)
        if value is not UNSET:
            options[name] = value
    for name in _OPTION_CONFIG_FIELDS:
        value = _explicit_value(config, name)
        if value is not UNSET:
            options[name] = value
    preset_name = getattr(config, "product_preset", None)
    if preset_name is not None:
        options["preset"] = preset_name
    options.setdefault("contract_source", RuleSource.INSTRUMENT_CONFIG.value)
    options.setdefault("explicit_sellable_source", RuleSource.INSTRUMENT_CONFIG.value)
    options.update(kwargs)
    return resolve_instrument_spec(sym, options.pop("asset_type", UNSET), **options)


class InstrumentRuleResolver:
    """按字段类别合并覆盖、状态、规则表与默认值的解析器封装.

    实例上持有可选的默认规则表、运行级 T+1 默认值、市场时区、运行级
    市场规则配置、券商模板与全局默认字典；:meth:`resolve` / :meth:`resolve_config`
    的显式关键字参数覆盖实例默认值后委托解析函数。
    """

    def __init__(
        self,
        *,
        price_limit_table: Optional[CNStockPriceLimitTable] = None,
        default_sellable_after_days: Optional[int] = None,
        timezone: Optional[str] = None,
        market_rules: Optional[MarketRulesConfig] = None,
        broker_profile: Optional[BrokerProfile] = None,
        defaults: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """保存默认规则表、运行级默认 T+N、市场时区、运行级配置与全局默认."""
        self.price_limit_table = price_limit_table
        self.default_sellable_after_days = default_sellable_after_days
        self.timezone = timezone
        self.market_rules = market_rules
        self.broker_profile = broker_profile
        self.defaults = dict(defaults or {})

    def _options(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """合并实例默认值与本次调用的显式 kwargs（后者优先）."""
        options: Dict[str, Any] = {
            "default_sellable_after_days": self.default_sellable_after_days,
            "timezone": self.timezone,
            "price_limit_table": self.price_limit_table,
            "market_rules": self.market_rules,
            "broker_profile": self.broker_profile,
        }
        options.update(self.defaults)
        options.update(kwargs)
        return options

    def resolve(
        self,
        symbol: str,
        asset_type: Any = UNSET,
        **kwargs: Any,
    ) -> InstrumentSpec:
        """解析单个品种的规则规格, 显式 kwargs 覆盖实例默认值."""
        return resolve_instrument_spec(symbol, asset_type, **self._options(kwargs))

    def resolve_config(self, config: Any, **kwargs: Any) -> InstrumentSpec:
        """从配置对象解析规则规格, 显式 kwargs 覆盖实例默认值."""
        return resolve_instrument_config(config, **self._options(kwargs))
