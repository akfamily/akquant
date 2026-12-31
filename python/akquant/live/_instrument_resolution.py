"""实盘标的规则解析 helper.

从 ``live/_runner.py`` 拆出: 构造期解析实盘标的规格、生成策略侧标的快照,
以及给引擎用的 Instrument 副本补上解析后的数量规则与校验开关。纯函数, 不持有
runner 状态。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from ..akquant import Instrument
from ..order_rules import MarketRulesResolver
from ..rules import (
    UNSET,
    BrokerProfile,
    InstrumentRuleResolver,
    InstrumentSpec,
    MarketRulesConfig,
    RuleSource,
)
from ..rules.snapshot import instrument_snapshot_from_spec
from ..strategy import InstrumentSnapshot


def _explicit_or_unset(value: Any) -> Any:
    """``None`` 视为未设置(回落到规则表/默认)."""
    return UNSET if value is None else value


def _explicit_false_switch(value: Any) -> Any:
    """显式关闭的校验开关作为解析输入; 默认 True 视为未设置."""
    return False if value is False else UNSET


def _apply_market_rules_to_instrument(
    inst: Instrument, spec: InstrumentSpec
) -> Instrument:
    """给引擎用的标的副本补上解析后的数量规则与校验开关(不改调用方传入的 Instrument).

    replay/paper 的本地撮合由引擎按 Instrument 校验数量与价格; 解析后的
    ``min_quantity`` / ``quantity_step``、板块与校验开关写入副本, 其余字段原样复制。
    """
    return Instrument(
        symbol=str(inst.symbol),
        asset_type=inst.asset_type,
        multiplier=float(inst.multiplier),
        margin_ratio=float(inst.margin_ratio),
        tick_size=float(inst.tick_size),
        option_type=getattr(inst, "option_type", None),
        strike_price=getattr(inst, "strike_price", None),
        expiry_date=getattr(inst, "expiry_date", None),
        lot_size=float(inst.lot_size),
        underlying_symbol=getattr(inst, "underlying_symbol", None),
        settlement_type=getattr(inst, "settlement_type", None),
        settlement_price=getattr(inst, "settlement_price", None),
        option_margin_model=getattr(inst, "option_margin_model", None),
        implied_volatility=getattr(inst, "implied_volatility", None),
        reference_volatility=getattr(inst, "reference_volatility", None),
        sellable_after_days=getattr(inst, "sellable_after_days", None),
        min_quantity=spec.contract.min_quantity,
        quantity_step=spec.contract.quantity_step,
        market=getattr(inst, "market", None),
        board=spec.identity.board,
        enforce_tick_size=spec.trading.validation.tick_size,
        enforce_lot_size=spec.trading.validation.lot_size,
        enforce_price_limit=spec.trading.validation.price_limit,
        round_fill_price=getattr(inst, "round_fill_price", None),
        volume_limit_pct=getattr(inst, "volume_limit_pct", None),
    )


def _resolve_live_instrument_specs(
    instruments: Sequence[Instrument],
    *,
    market_rules: MarketRulesConfig,
    broker_profile: Optional[BrokerProfile] = None,
    timezone: Optional[str] = None,
) -> Dict[str, InstrumentSpec]:
    """按与回测相同的解析器解析实盘标的规格; 解析失败直接抛错."""
    resolver = InstrumentRuleResolver(
        market_rules=market_rules,
        broker_profile=broker_profile,
        price_limit_table=market_rules.price_limit_table,
        timezone=timezone,
    )
    specs: Dict[str, InstrumentSpec] = {}
    for inst in instruments or []:
        symbol = str(inst.symbol)
        specs[symbol] = resolver.resolve(
            symbol,
            getattr(inst, "asset_type", UNSET),
            market=_explicit_or_unset(getattr(inst, "market", None)),
            board=_explicit_or_unset(getattr(inst, "board", None)),
            tick_size=_explicit_or_unset(getattr(inst, "tick_size", None)),
            lot_size=_explicit_or_unset(getattr(inst, "lot_size", None)),
            multiplier=_explicit_or_unset(getattr(inst, "multiplier", None)),
            margin_ratio=_explicit_or_unset(getattr(inst, "margin_ratio", None)),
            min_quantity=_explicit_or_unset(getattr(inst, "min_quantity", None)),
            quantity_step=_explicit_or_unset(getattr(inst, "quantity_step", None)),
            sellable_after_days=_explicit_or_unset(
                getattr(inst, "sellable_after_days", None)
            ),
            price_limit_pct=_explicit_or_unset(getattr(inst, "price_limit_pct", None)),
            enforce_tick_size=_explicit_false_switch(
                getattr(inst, "enforce_tick_size", True)
            ),
            enforce_lot_size=_explicit_false_switch(
                getattr(inst, "enforce_lot_size", True)
            ),
            enforce_price_limit=_explicit_false_switch(
                getattr(inst, "enforce_price_limit", True)
            ),
            option_margin_model=_explicit_or_unset(
                getattr(inst, "option_margin_model", None)
            ),
            option_type=_explicit_or_unset(getattr(inst, "option_type", None)),
            strike_price=_explicit_or_unset(getattr(inst, "strike_price", None)),
            expiry_date=_explicit_or_unset(getattr(inst, "expiry_date", None)),
            underlying_symbol=_explicit_or_unset(
                getattr(inst, "underlying_symbol", None)
            ),
            implied_volatility=_explicit_or_unset(
                getattr(inst, "implied_volatility", None)
            ),
            reference_volatility=_explicit_or_unset(
                getattr(inst, "reference_volatility", None)
            ),
            settlement_type=_explicit_or_unset(getattr(inst, "settlement_type", None)),
            settlement_price=_explicit_or_unset(
                getattr(inst, "settlement_price", None)
            ),
            volume_limit_pct=_explicit_or_unset(
                getattr(inst, "volume_limit_pct", None)
            ),
            round_fill_price=_explicit_or_unset(
                getattr(inst, "round_fill_price", None)
            ),
            contract_source=RuleSource.INSTRUMENT_OBJECT.value,
            explicit_sellable_source=RuleSource.INSTRUMENT_OBJECT.value,
        )
    return specs


def _instruments_to_snapshots(
    instruments: Sequence[Instrument],
    *,
    market_rules: Optional[MarketRulesConfig] = None,
    broker_profile: Optional[BrokerProfile] = None,
    timezone: Optional[str] = None,
) -> Dict[str, InstrumentSnapshot]:
    """把 live 的 ``Instrument`` 列表转成策略侧可读的标的快照.

    与回测共用 ``InstrumentRuleResolver`` + ``instrument_snapshot_from_spec``：
    未显式配置的标的同样按市场/板块/规则表解析 ``sellable_after_days``、
    数量规则与期权元数据。
    """
    rules = market_rules or MarketRulesConfig()
    specs = _resolve_live_instrument_specs(
        instruments,
        market_rules=rules,
        broker_profile=broker_profile,
        timezone=timezone,
    )
    resolver = MarketRulesResolver(rules)
    snapshots: Dict[str, InstrumentSnapshot] = {}
    for symbol, spec in specs.items():
        rule = resolver.resolve_rule(symbol, None)
        snapshots[symbol] = instrument_snapshot_from_spec(
            spec,
            sell_odd_lot_exempt=(
                bool(rule.sell_odd_lot_exempt) if rule is not None else True
            ),
        )
    return snapshots
