from dataclasses import FrozenInstanceError
from typing import Any

import pytest
from akquant.rules import (
    BUILTIN_BROKER_PROFILES,
    BrokerProfile,
    MarketRulesConfig,
    resolve_broker_profile,
)
from akquant.rules.config import find_rule_table


def test_market_rules_defaults() -> None:
    """MarketRulesConfig 默认值与内置涨跌停规则表版本."""
    rules = MarketRulesConfig()
    assert rules.enforce_tick_size is True
    assert rules.enforce_lot_size is True
    assert rules.enforce_price_limit is True
    assert rules.price_limit_mode == "strict"
    assert rules.price_limit_missing == "warn"
    assert rules.limit_up_key == "limit_up"
    assert rules.limit_down_key == "limit_down"
    assert rules.slippage_price_bounds == "limit_only"
    assert rules.state_provider is None
    assert rules.state_provider_strict is False
    assert rules.rule_tables == ()
    assert rules.price_limit_table is not None
    assert rules.price_limit_table.version == "2026-12-24"


def test_market_rules_validation_errors() -> None:
    """MarketRulesConfig 枚举与键名校验."""
    with pytest.raises(ValueError, match="price_limit_mode"):
        MarketRulesConfig(price_limit_mode="bad")
    with pytest.raises(ValueError, match="price_limit_missing"):
        MarketRulesConfig(price_limit_missing="ignore")
    with pytest.raises(ValueError, match="slippage_price_bounds"):
        MarketRulesConfig(slippage_price_bounds="bar")
    with pytest.raises(ValueError, match="limit_up_key"):
        MarketRulesConfig(limit_up_key=" ")


def test_market_rules_is_frozen() -> None:
    """MarketRulesConfig 为不可变冻结对象."""
    rules = MarketRulesConfig()
    with pytest.raises(FrozenInstanceError):
        rules.enforce_price_limit = False  # type: ignore[misc]


def test_market_rules_policy_roundtrip() -> None:
    """policy_dict 与 from_policy_dict 往返不含 state_provider."""
    rules = MarketRulesConfig(
        enforce_price_limit=False,
        price_limit_missing="error",
        state_provider_strict=True,
    )
    payload = rules.policy_dict()
    assert payload["enforce_price_limit"] is False
    assert payload["price_limit_missing"] == "error"
    assert payload["state_provider_strict"] is True
    assert "state_provider" not in payload
    restored = MarketRulesConfig.from_policy_dict(payload)
    assert restored.enforce_price_limit is False
    assert restored.price_limit_missing == "error"
    assert restored.state_provider is None
    assert restored.state_provider_strict is True


def test_market_rules_from_policy_dict_accepts_state_provider_and_tables() -> None:
    """from_policy_dict 接受外部提供者与规则表."""

    def provider(symbol: str, timestamp: Any) -> None:
        return None

    tables = [object()]
    restored = MarketRulesConfig.from_policy_dict(
        {"enforce_tick_size": False},
        state_provider=provider,
        rule_tables=tables,
    )
    assert restored.state_provider is provider
    assert restored.rule_tables == tuple(tables)


def test_builtin_broker_profiles_match_legacy_templates() -> None:
    """内置 BrokerProfile 与旧成本模板参数一致."""
    standard = BUILTIN_BROKER_PROFILES["cn_stock_standard"]
    assert standard.commission_rate == 0.0003
    assert standard.min_commission == 5.0
    assert standard.transfer_fee_rate == 0.00001
    assert standard.stamp_tax_schedule[-1] == ("2023-08-28", 0.0005)
    assert standard.slippage == {"type": "percent", "value": 0.0002}
    assert standard.volume_limit_pct == 0.2
    assert standard.lot_size == 100
    low_fee = BUILTIN_BROKER_PROFILES["cn_stock_t1_low_fee"]
    assert low_fee.commission_rate == 0.0002
    assert low_fee.min_commission == 3.0
    high_slip = BUILTIN_BROKER_PROFILES["cn_stock_sim_high_slippage"]
    assert high_slip.slippage == {"type": "percent", "value": 0.001}
    assert high_slip.volume_limit_pct == 0.1


def test_resolve_broker_profile_accepts_none_str_and_object() -> None:
    """resolve_broker_profile 接受 None、名称与对象."""
    assert resolve_broker_profile(None) is None
    assert resolve_broker_profile("") is None
    by_name = resolve_broker_profile("cn_stock_standard")
    assert isinstance(by_name, BrokerProfile)
    assert by_name is BUILTIN_BROKER_PROFILES["cn_stock_standard"]
    custom = BrokerProfile(name="custom", commission_rate=0.001)
    assert resolve_broker_profile(custom) is custom


def test_resolve_broker_profile_rejects_dict_with_migration_hint() -> None:
    """字典模板报错并提示改用 BrokerProfile."""
    with pytest.raises(TypeError, match="BrokerProfile"):
        resolve_broker_profile({"commission_rate": 0.0003})


def test_resolve_broker_profile_rejects_legacy_name_and_unknown() -> None:
    """旧名称与未知名称报错."""
    with pytest.raises(ValueError, match="cn_stock_standard"):
        resolve_broker_profile("cn_stock_miniqmt")
    with pytest.raises(ValueError, match="Unknown broker_profile"):
        resolve_broker_profile("no_such_profile")


def test_broker_profile_roundtrip_and_validation() -> None:
    """BrokerProfile 序列化往返与字段校验."""
    profile = BrokerProfile(
        name="custom",
        commission_rate=0.001,
        stamp_tax_schedule=(("2023-08-28", 0.0005),),
    )
    restored = BrokerProfile.from_dict(profile.to_dict())
    assert restored == profile
    with pytest.raises(ValueError, match="name"):
        BrokerProfile(name=" ")
    with pytest.raises(ValueError, match="commission_rate"):
        BrokerProfile(name="x", commission_rate=-0.1)
    with pytest.raises(ValueError, match="volume_limit_pct"):
        BrokerProfile(name="x", volume_limit_pct=1.5)


def test_find_rule_table() -> None:
    """find_rule_table 按类型返回首个匹配表."""

    class _Table:
        pass

    table = _Table()
    rules = MarketRulesConfig(rule_tables=(table,))
    assert find_rule_table(rules, _Table) is table
    assert find_rule_table(rules, int) is None
    assert find_rule_table(None, _Table) is None
