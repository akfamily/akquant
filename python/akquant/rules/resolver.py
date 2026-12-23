from __future__ import annotations

from datetime import date
from typing import Any, Dict, Optional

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


def _resolve_contract_value(
    value: Any, default: float, source: str, sources: Dict[str, str], field: str
) -> float:
    if value is not UNSET and value is not None:
        resolved = float(value)
        if resolved <= 0:
            raise ValueError(f"{field} must be > 0, got {value!r}")
        sources[field] = source
        return resolved
    sources[field] = RuleSource.FRAMEWORK_DEFAULT.value
    return default


def _resolve_explicit_number(
    value: Any, default: float, source: str, sources: Dict[str, str], field: str
) -> float:
    if value is not UNSET and value is not None:
        sources[field] = source
        return float(value)
    sources[field] = RuleSource.FRAMEWORK_DEFAULT.value
    return default


def _resolve_explicit_bool(
    value: Any, default: bool, source: str, sources: Dict[str, str], field: str
) -> bool:
    if value is not UNSET and value is not None:
        sources[field] = source
        return bool(value)
    sources[field] = RuleSource.FRAMEWORK_DEFAULT.value
    return default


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
) -> InstrumentSpec:
    """按显式配置、当日状态、规则表与市场默认值解析品种级交易规则."""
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
        "multiplier": multiplier,
        "tick_size": tick_size,
        "lot_size": lot_size,
        "sellable_after_days": sellable_after_days,
        "option_margin_model": option_margin_model,
    }
    for field_name in list(merged):
        value = merged[field_name]
        if (value is UNSET or value is None) and field_name in preset_values:
            merged[field_name] = preset_values[field_name]
            preset_used.add(field_name)
    multiplier = merged["multiplier"]
    tick_size = merged["tick_size"]
    lot_size = merged["lot_size"]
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

    default_tick = 0.001 if asset == "FUND" else 0.01
    resolved_tick = _resolve_contract_value(
        tick_size,
        default_tick,
        _PRESET_SOURCE if "tick_size" in preset_used else contract_source,
        sources,
        "tick_size",
    )
    resolved_lot = _resolve_contract_value(
        lot_size,
        1.0,
        _PRESET_SOURCE if "lot_size" in preset_used else contract_source,
        sources,
        "lot_size",
    )
    resolved_multiplier = _resolve_contract_value(
        multiplier,
        1.0,
        _PRESET_SOURCE if "multiplier" in preset_used else contract_source,
        sources,
        "multiplier",
    )
    resolved_margin = _resolve_contract_value(
        margin_ratio, 1.0, contract_source, sources, "margin_ratio"
    )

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

    resolved_commission = _resolve_explicit_number(
        commission_rate, 0.0, contract_source, sources, "commission_rate"
    )
    resolved_min_commission = _resolve_explicit_number(
        min_commission, 0.0, contract_source, sources, "min_commission"
    )
    resolved_stamp_tax = _resolve_explicit_number(
        stamp_tax_rate, 0.0, contract_source, sources, "stamp_tax_rate"
    )
    resolved_transfer_fee = _resolve_explicit_number(
        transfer_fee_rate, 0.0, contract_source, sources, "transfer_fee_rate"
    )
    if slippage is not UNSET and slippage is not None:
        resolved_slippage: Optional[Dict[str, Any]] = dict(slippage)
        sources["slippage"] = contract_source
    else:
        resolved_slippage = None
        sources["slippage"] = RuleSource.FRAMEWORK_DEFAULT.value

    resolved_enforce_tick = _resolve_explicit_bool(
        enforce_tick_size, True, contract_source, sources, "enforce_tick_size"
    )
    resolved_enforce_lot = _resolve_explicit_bool(
        enforce_lot_size, True, contract_source, sources, "enforce_lot_size"
    )
    resolved_enforce_price_limit = _resolve_explicit_bool(
        enforce_price_limit, True, contract_source, sources, "enforce_price_limit"
    )
    if session_template is not UNSET and session_template is not None:
        resolved_session: Optional[str] = str(session_template)
        sources["session_template"] = contract_source
    else:
        resolved_session = None
        sources["session_template"] = RuleSource.NONE.value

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
            min_quantity=None if min_quantity is UNSET else min_quantity,
            quantity_step=None if quantity_step is UNSET else quantity_step,
            expiry_date=None,
            option=option_spec,
        ),
        trading=TradingRuleSpec(
            sellable_after_days=days,
            price_limit_pct=pct,
            margin_ratio=resolved_margin,
            session_template=resolved_session,
            short_selling=False,
            validation=ValidationFlags(
                tick_size=resolved_enforce_tick,
                lot_size=resolved_enforce_lot,
                price_limit=(
                    resolved_enforce_price_limit and pct is not None and pct > 0
                ),
            ),
        ),
        cost=CostSpec(
            commission_rate=resolved_commission,
            min_commission=resolved_min_commission,
            stamp_tax_rate=resolved_stamp_tax,
            transfer_fee_rate=resolved_transfer_fee,
        ),
        execution=ExecutionPolicy(slippage=resolved_slippage),
        sources=sources,
        rule_ids=rule_ids,
        rule_version=(
            price_limit_table.version if price_limit_table is not None else "none"
        ),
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

    实例上持有可选的默认规则表、运行级 T+1 默认值与市场时区；
    :meth:`resolve` 的显式关键字参数覆盖实例默认值后委托
    :func:`resolve_instrument_spec`。
    """

    def __init__(
        self,
        *,
        price_limit_table: Optional[CNStockPriceLimitTable] = None,
        default_sellable_after_days: Optional[int] = None,
        timezone: Optional[str] = None,
    ) -> None:
        """保存默认规则表、运行级默认 T+N 与市场时区."""
        self.price_limit_table = price_limit_table
        self.default_sellable_after_days = default_sellable_after_days
        self.timezone = timezone

    def resolve(
        self,
        symbol: str,
        asset_type: Any = UNSET,
        **kwargs: Any,
    ) -> InstrumentSpec:
        """解析单个品种的规则规格, 显式 kwargs 覆盖实例默认值."""
        options: Dict[str, Any] = {
            "default_sellable_after_days": self.default_sellable_after_days,
            "timezone": self.timezone,
            "price_limit_table": self.price_limit_table,
        }
        options.update(kwargs)
        return resolve_instrument_spec(symbol, asset_type, **options)
