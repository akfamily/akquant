from __future__ import annotations

from datetime import date
from typing import Any, Dict, Optional

from .market import (
    MARKET_SOURCE_TIMEZONE_FALLBACK,
    T1_SUPPORTED_ASSET_TYPES,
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
from .tables.cn_stock import CNStockPriceLimitTable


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


def resolve_instrument_spec(
    symbol: str,
    asset_type: Any = UNSET,
    *,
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
    default_sellable_after_days: Optional[int] = None,
    timezone: Optional[str] = None,
    trading_date: Optional[date] = None,
    state: Optional[TradeState] = None,
    price_limit_table: Optional[CNStockPriceLimitTable] = None,
    contract_source: str = RuleSource.INSTRUMENT_CONFIG.value,
    explicit_sellable_source: str = RuleSource.INSTRUMENT_CONFIG.value,
) -> InstrumentSpec:
    """按显式配置、当日状态、规则表与市场默认值解析品种级交易规则."""
    asset = normalize_asset_type("STOCK" if asset_type is UNSET else asset_type)
    explicit_market = None if market is UNSET else market
    resolved_market, market_source = resolve_market(explicit_market, symbol, timezone)
    resolved_board, board_source = resolve_board(
        None if board is UNSET else board, symbol, resolved_market
    )
    sources: Dict[str, str] = {
        "market": market_source,
        "board": board_source,
    }

    default_tick = 0.001 if asset == "FUND" else 0.01
    resolved_tick = _resolve_contract_value(
        tick_size, default_tick, contract_source, sources, "tick_size"
    )
    resolved_lot = _resolve_contract_value(
        lot_size, 1.0, contract_source, sources, "lot_size"
    )
    resolved_multiplier = _resolve_contract_value(
        multiplier, 1.0, contract_source, sources, "multiplier"
    )
    resolved_margin = _resolve_contract_value(
        margin_ratio, 1.0, contract_source, sources, "margin_ratio"
    )

    if sellable_after_days is not UNSET and sellable_after_days is not None:
        days = validate_sellable_after_days(asset, sellable_after_days, symbol=symbol)
        sellable_source = explicit_sellable_source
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
            option=None,
        ),
        trading=TradingRuleSpec(
            sellable_after_days=days,
            price_limit_pct=pct,
            margin_ratio=resolved_margin,
            session_template=None,
            short_selling=False,
            validation=ValidationFlags(
                tick_size=True,
                lot_size=True,
                price_limit=pct is not None and pct > 0,
            ),
        ),
        cost=CostSpec(),
        execution=ExecutionPolicy(),
        sources=sources,
        rule_ids=rule_ids,
        rule_version=(
            price_limit_table.version if price_limit_table is not None else "none"
        ),
    )
    return spec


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
