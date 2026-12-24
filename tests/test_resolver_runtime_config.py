from datetime import date

import pytest
from akquant import CNFuturesRules, InstrumentConfig
from akquant.rules import (
    BUILTIN_BROKER_PROFILES,
    BrokerProfile,
    InstrumentRuleResolver,
    MarketRulesConfig,
    TradeState,
    resolve_instrument_config,
    resolve_instrument_spec,
)


def test_cost_priority_explicit_over_profile_over_default() -> None:
    """成本优先级：显式品种配置 > BrokerProfile > 全局默认."""
    profile = BrokerProfile(
        name="p",
        commission_rate=0.0003,
        min_commission=5.0,
        stamp_tax_rate=0.0005,
        transfer_fee_rate=0.00001,
    )
    spec = resolve_instrument_spec(
        "600000.SH",
        "STOCK",
        commission_rate=0.0001,
        broker_profile=profile,
        default_commission_rate=0.0008,
        default_min_commission=1.0,
        default_stamp_tax_rate=0.001,
        default_transfer_fee_rate=0.00002,
    )
    assert spec.cost.commission_rate == 0.0001
    assert spec.sources["commission_rate"] == "instrument_config"
    assert spec.cost.min_commission == 5.0
    assert spec.sources["min_commission"] == "broker_profile"
    assert spec.cost.stamp_tax_rate == 0.0005
    assert spec.sources["stamp_tax_rate"] == "broker_profile"
    assert spec.cost.transfer_fee_rate == 0.00001
    assert spec.sources["transfer_fee_rate"] == "broker_profile"


def test_cost_falls_back_to_global_defaults_with_sources() -> None:
    """成本缺省回落到全局默认并保留 default_sources 指定的来源."""
    spec = resolve_instrument_spec(
        "600000.SH",
        "STOCK",
        default_commission_rate=0.0002,
        default_min_commission=2.0,
        default_stamp_tax_rate=0.0005,
        default_transfer_fee_rate=0.00001,
        default_sources={"commission_rate": "explicit_default"},
    )
    assert spec.cost.commission_rate == 0.0002
    assert spec.sources["commission_rate"] == "explicit_default"
    assert spec.cost.min_commission == 2.0
    assert spec.sources["min_commission"] == "strategy_default"
    assert spec.cost.stamp_tax_rate == 0.0005
    assert spec.cost.transfer_fee_rate == 0.00001


def test_stamp_tax_schedule_from_profile_and_default() -> None:
    """印花税时间表优先取券商模板，其次取全局默认并归一日期."""
    profile = BrokerProfile(
        name="p",
        stamp_tax_schedule=(("2008-09-19", 0.001), ("2023-08-28", 0.0005)),
    )
    spec = resolve_instrument_spec("600000.SH", "STOCK", broker_profile=profile)
    assert spec.cost.stamp_tax_schedule == (
        (date(2008, 9, 19), 0.001),
        (date(2023, 8, 28), 0.0005),
    )
    assert spec.sources["stamp_tax_schedule"] == "broker_profile"
    spec2 = resolve_instrument_spec(
        "600000.SH",
        "STOCK",
        default_stamp_tax_schedule=[("2023-08-28", 0.0005)],
    )
    assert spec2.cost.stamp_tax_schedule == ((date(2023, 8, 28), 0.0005),)
    assert spec2.sources["stamp_tax_schedule"] == "strategy_default"


def test_execution_priority_explicit_over_profile_over_default() -> None:
    """执行策略优先级：显式品种配置 > BrokerProfile > 全局默认."""
    profile = BrokerProfile(
        name="p",
        slippage={"type": "percent", "value": 0.0002},
        volume_limit_pct=0.2,
    )
    spec = resolve_instrument_spec(
        "600000.SH",
        "STOCK",
        slippage={"type": "fixed", "value": 0.1},
        broker_profile=profile,
        default_volume_limit_pct=0.3,
        default_slippage={"type": "percent", "value": 0.001},
    )
    assert spec.execution.slippage == {"type": "fixed", "value": 0.1}
    assert spec.sources["slippage"] == "instrument_config"
    assert spec.execution.volume_limit_pct == 0.2
    assert spec.sources["volume_limit_pct"] == "broker_profile"


def test_validation_flags_respect_global_switches() -> None:
    """运行级 market_rules 关闭的校验开关会关闭品种级校验."""
    rules = MarketRulesConfig(
        enforce_tick_size=False,
        enforce_lot_size=True,
        enforce_price_limit=True,
    )
    spec = resolve_instrument_spec(
        "600000.SH",
        "STOCK",
        price_limit_pct=0.1,
        market_rules=rules,
    )
    assert spec.trading.validation.tick_size is False
    assert spec.trading.validation.lot_size is True
    assert spec.trading.validation.price_limit is True
    assert spec.sources["enforce_tick_size"] == "market_rules"


def test_instrument_cannot_enable_disabled_global_switch() -> None:
    """全局关闭的校验开关不能被品种级显式配置单独打开."""
    rules = MarketRulesConfig(enforce_price_limit=False)
    spec = resolve_instrument_spec(
        "600000.SH",
        "STOCK",
        price_limit_pct=0.1,
        enforce_price_limit=True,
        market_rules=rules,
    )
    assert spec.trading.validation.price_limit is False
    assert spec.sources["enforce_price_limit"] == "instrument_config"


def test_price_limit_zero_disables_validation() -> None:
    """涨跌停比例为 0 时关闭涨跌停校验."""
    spec = resolve_instrument_spec("600000.SH", "STOCK", price_limit_pct=0)
    assert spec.trading.price_limit_pct == 0.0
    assert spec.trading.validation.price_limit is False


def test_missing_price_limit_pct_keeps_price_limit_validation_enabled() -> None:
    """无内置涨跌停比例(如基金)时仍允许按行情列拦截."""
    spec = resolve_instrument_spec("510300.SH", "FUND", market="CN")
    assert spec.trading.price_limit_pct is None
    assert spec.trading.validation.price_limit is True


def test_futures_table_level_enforce_tick_size_false_disables_validation() -> None:
    """CNFuturesRules 表级 enforce_tick_size=False 折入品种解析结果."""
    rules = MarketRulesConfig(rule_tables=(CNFuturesRules(enforce_tick_size=False),))
    spec = resolve_instrument_spec("RB2401", "FUTURES", market_rules=rules)
    assert spec.trading.validation.tick_size is False
    assert spec.sources["enforce_tick_size"] == "rule_table"


def test_state_margin_ratio_overrides_default_but_not_explicit() -> None:
    """当日状态保证金比例覆盖默认值，但显式品种配置优先."""
    state = TradeState(margin_ratio=0.15, price_limit_pct=0.05)
    spec = resolve_instrument_spec("600000.SH", "STOCK", state=state)
    assert spec.trading.margin_ratio == 0.15
    assert spec.sources["margin_ratio"] == "daily_state"
    assert spec.trading.price_limit_pct == 0.05
    assert spec.sources["price_limit_pct"] == "daily_state"
    spec2 = resolve_instrument_spec(
        "600000.SH", "STOCK", state=state, margin_ratio=0.2, price_limit_pct=0.1
    )
    assert spec2.trading.margin_ratio == 0.2
    assert spec2.sources["margin_ratio"] == "instrument_config"
    assert spec2.trading.price_limit_pct == 0.1
    assert spec2.sources["price_limit_pct"] == "instrument_config"


def test_resolver_holds_market_rules_and_broker_profile() -> None:
    """InstrumentRuleResolver 持有运行级 market_rules 与券商模板."""
    profile = BrokerProfile(name="p", commission_rate=0.0001)
    rules = MarketRulesConfig(enforce_lot_size=False)
    resolver = InstrumentRuleResolver(market_rules=rules, broker_profile=profile)
    spec = resolver.resolve_config(
        InstrumentConfig(symbol="600000.SH", asset_type="STOCK")
    )
    assert spec.cost.commission_rate == 0.0001
    assert spec.sources["commission_rate"] == "broker_profile"
    assert spec.trading.validation.lot_size is False


def test_resolve_instrument_config_passes_option_metadata() -> None:
    """resolve_instrument_config 透传期权元数据并填充默认保证金模型."""
    conf = InstrumentConfig(
        symbol="10007000.SH",
        asset_type="ETF_OPTION",
        option_type="CALL",
        strike_price=3.0,
        expiry_date=20991231,
        underlying_symbol="510050.SH",
    )
    spec = resolve_instrument_config(conf)
    assert spec.contract.option is not None
    assert spec.contract.option["option_type"] == "CALL"
    assert spec.contract.option["strike_price"] == 3.0
    assert spec.contract.option["expiry_date"] == 20991231
    assert spec.contract.option["underlying_symbol"] == "510050.SH"
    assert spec.contract.option["option_margin_model"] == "CHINA_SINGLE_LEG"


class _FakeFuturesTemplate:
    symbol_prefix = "RB"
    multiplier = 10.0
    tick_size = 1.0
    lot_size = 1.0
    margin_ratio = 0.1
    commission_rate = 0.0005
    enforce_tick_size = True
    enforce_lot_size = None


class _FakeFuturesTable:
    def match_template(self, symbol: str) -> _FakeFuturesTemplate | None:
        """仅匹配 RB 前缀的期货模板."""
        return _FakeFuturesTemplate() if symbol.startswith("RB") else None


class _FakeQtyRule:
    min_quantity = 200
    quantity_step = 1


class _FakeQtyTable:
    def resolve_rule(self, symbol: str) -> _FakeQtyRule | None:
        """仅匹配 688 前缀的数量规则."""
        return _FakeQtyRule() if symbol.startswith("688") else None


def test_futures_template_fills_contract_and_commission() -> None:
    """期货模板提供合约与费率默认值并记录 rule_table 来源."""
    rules = MarketRulesConfig(rule_tables=(_FakeFuturesTable(),))
    spec = resolve_instrument_spec("RB2401", "FUTURES", market_rules=rules)
    assert spec.contract.multiplier == 10.0
    assert spec.contract.tick_size == 1.0
    assert spec.contract.lot_size == 1.0
    assert spec.trading.margin_ratio == 0.1
    assert spec.cost.commission_rate == 0.0005
    for field in ("multiplier", "tick_size", "lot_size", "margin_ratio"):
        assert spec.sources[field] == "rule_table"
    assert spec.sources["commission_rate"] == "rule_table"
    assert spec.rule_ids["contract"] == "cn_futures:template:RB"
    assert spec.trading.validation.tick_size is True
    assert spec.sources["enforce_tick_size"] == "rule_table"


def test_explicit_and_state_beat_futures_template() -> None:
    """显式品种配置与当日状态优先于期货模板."""
    rules = MarketRulesConfig(rule_tables=(_FakeFuturesTable(),))
    spec = resolve_instrument_spec(
        "RB2401",
        "FUTURES",
        market_rules=rules,
        multiplier=2.0,
        state=TradeState(margin_ratio=0.15),
    )
    assert spec.contract.multiplier == 2.0
    assert spec.sources["multiplier"] == "instrument_config"
    assert spec.trading.margin_ratio == 0.15
    assert spec.sources["margin_ratio"] == "daily_state"


def test_rule_table_supplies_min_quantity_and_quantity_step() -> None:
    """数量规则由规则表 resolve_rule 提供，显式配置优先."""
    rules = MarketRulesConfig(rule_tables=(_FakeQtyTable(),))
    spec = resolve_instrument_spec("688001.SH", "STOCK", market_rules=rules)
    assert spec.contract.min_quantity == 200
    assert spec.contract.quantity_step == 1
    assert spec.sources["min_quantity"] == "rule_table"
    assert spec.sources["quantity_step"] == "rule_table"
    explicit = resolve_instrument_spec(
        "688001.SH",
        "STOCK",
        market_rules=rules,
        min_quantity=100,
        quantity_step=100,
    )
    assert explicit.contract.min_quantity == 100
    assert explicit.contract.quantity_step == 100
    assert explicit.sources["min_quantity"] == "instrument_config"


def test_explicit_defaults_sit_between_instrument_and_profile() -> None:
    """运行级显式入参优先于券商模板，但低于品种显式配置."""
    profile = BrokerProfile(
        name="p",
        commission_rate=0.0003,
        min_commission=5.0,
        slippage={"type": "percent", "value": 0.0002},
        volume_limit_pct=0.2,
    )
    defaults = {
        "commission_rate": 0.0008,
        "min_commission": 1.0,
        "slippage": {"type": "fixed", "value": 0.2},
        "volume_limit_pct": 0.1,
        "stamp_tax_schedule": [("2023-08-28", 0.0005)],
    }
    spec = resolve_instrument_spec(
        "600000.SH",
        "STOCK",
        broker_profile=profile,
        explicit_defaults=defaults,
    )
    assert spec.cost.commission_rate == 0.0008
    assert spec.sources["commission_rate"] == "explicit_default"
    assert spec.cost.min_commission == 1.0
    assert spec.sources["min_commission"] == "explicit_default"
    assert spec.execution.slippage == {"type": "fixed", "value": 0.2}
    assert spec.sources["slippage"] == "explicit_default"
    assert spec.execution.volume_limit_pct == 0.1
    assert spec.sources["volume_limit_pct"] == "explicit_default"
    assert spec.cost.stamp_tax_schedule == ((date(2023, 8, 28), 0.0005),)
    assert spec.sources["stamp_tax_schedule"] == "explicit_default"
    explicit = resolve_instrument_spec(
        "600000.SH",
        "STOCK",
        commission_rate=0.0001,
        broker_profile=profile,
        explicit_defaults=defaults,
    )
    assert explicit.cost.commission_rate == 0.0001
    assert explicit.sources["commission_rate"] == "instrument_config"


def test_execution_defaults_and_explicit_round_fill_price() -> None:
    """执行默认值来自 default_*，显式 round_fill_price 覆盖默认."""
    spec = resolve_instrument_spec(
        "600000.SH",
        "STOCK",
        default_round_fill_price=False,
        default_volume_limit_pct=0.25,
        default_slippage={"type": "percent", "value": 0.0003},
    )
    assert spec.execution.round_fill_price is False
    assert spec.sources["round_fill_price"] == "strategy_default"
    assert spec.execution.volume_limit_pct == 0.25
    assert spec.execution.slippage == {"type": "percent", "value": 0.0003}
    explicit = resolve_instrument_spec(
        "600000.SH",
        "STOCK",
        round_fill_price=True,
        volume_limit_pct=0.0,
    )
    assert explicit.execution.round_fill_price is True
    assert explicit.sources["round_fill_price"] == "instrument_config"
    assert explicit.execution.volume_limit_pct == 0.0
    assert explicit.sources["volume_limit_pct"] == "instrument_config"


def test_builtin_broker_profile_flows_into_spec() -> None:
    """内置券商模板的成本与执行默认值进入解析结果."""
    profile = BUILTIN_BROKER_PROFILES["cn_stock_standard"]
    spec = resolve_instrument_spec("600000.SH", "STOCK", broker_profile=profile)
    assert spec.cost.commission_rate == 0.0003
    assert spec.sources["commission_rate"] == "broker_profile"
    assert spec.execution.slippage == {"type": "percent", "value": 0.0002}


def test_default_lot_size_layer_and_validation() -> None:
    """default_lot_size 作为回退层并记录来源; 非正数抛 ValueError."""
    spec = resolve_instrument_spec(
        "600000.SH",
        "STOCK",
        default_lot_size=100.0,
        default_lot_source="explicit_default",
    )
    assert spec.contract.lot_size == 100.0
    assert spec.sources["lot_size"] == "explicit_default"

    defaulted = resolve_instrument_spec("600000.SH", "STOCK")
    assert defaulted.contract.lot_size == 1.0
    assert defaulted.sources["lot_size"] == "framework_default"

    with pytest.raises(ValueError, match="lot_size"):
        resolve_instrument_spec("600000.SH", "STOCK", default_lot_size=0)
