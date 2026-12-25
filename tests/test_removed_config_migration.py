"""已删除的 China*Config 旧配置类与 run_from_checkpoint 旧参数给出迁移报错."""

import akquant
import akquant.config as config_module
import pytest


@pytest.mark.parametrize(
    ("name", "hint"),
    [
        ("ChinaStockConfig", "market_rules"),
        ("ChinaFuturesConfig", "CNFuturesRules"),
        ("ChinaFuturesFeeConfig", "FuturesFeeRule"),
        ("ChinaFuturesValidationConfig", "FuturesValidationRule"),
        ("ChinaFuturesInstrumentTemplateConfig", "FuturesInstrumentTemplate"),
        ("ChinaOptionsConfig", "CNOptionsRules"),
        ("ChinaOptionsFeeConfig", "OptionsFeeRule"),
    ],
)
def test_removed_config_classes_raise_type_error(name: str, hint: str) -> None:
    """访问旧配置类即抛 TypeError, 并给出对应新类的迁移提示."""
    with pytest.raises(TypeError, match=hint):
        getattr(akquant, name)
    with pytest.raises(TypeError, match=hint):
        getattr(config_module, name)
    assert name not in akquant.__all__


def test_unknown_attribute_still_attribute_error() -> None:
    """未知属性仍保持默认的 AttributeError."""
    with pytest.raises(AttributeError):
        akquant.NoSuchThingAtAll  # noqa: B018


def test_new_rule_types_exported() -> None:
    """新的市场规则类型全部从顶层导出."""
    for name in (
        "MarketRulesConfig",
        "BrokerProfile",
        "BUILTIN_BROKER_PROFILES",
        "resolve_broker_profile",
        "MarketRulesResolver",
        "CNStockRules",
        "CNFuturesRules",
        "CNOptionsRules",
        "FuturesInstrumentTemplate",
        "FuturesFeeRule",
        "FuturesValidationRule",
        "OptionsFeeRule",
    ):
        assert hasattr(akquant, name), name
        assert name in akquant.__all__, name


def test_run_from_checkpoint_rejects_board_rules_kwarg() -> None:
    """run_from_checkpoint 不再接受 board_rules 形参."""
    from akquant import run_from_checkpoint

    with pytest.raises(TypeError, match="market_rules"):
        run_from_checkpoint("unused.pkl", board_rules="cn_stock")
