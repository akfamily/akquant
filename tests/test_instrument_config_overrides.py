"""InstrumentConfig 纯覆盖语义与解析期预设展开."""

import copy
import pickle

import pytest
from akquant import InstrumentConfig
from akquant.rules import UNSET, resolve_instrument_config, resolve_instrument_spec


def test_instrument_config_defaults_are_unset() -> None:
    """InstrumentConfig 规则字段缺省全部为 UNSET，不再有 defaulted_fields."""
    conf = InstrumentConfig(symbol="600000.SH")
    assert conf.asset_type is UNSET
    assert conf.multiplier is UNSET
    assert conf.margin_ratio is UNSET
    assert conf.tick_size is UNSET
    assert conf.lot_size is UNSET
    assert conf.sellable_after_days is UNSET
    assert conf.price_limit_pct is UNSET
    assert conf.market is UNSET
    assert conf.board is UNSET
    assert conf.product_preset is None
    assert not hasattr(conf, "defaulted_fields")


def test_instrument_config_keeps_explicit_values() -> None:
    """显式传入的规则字段原样保留."""
    conf = InstrumentConfig(
        symbol="600000.SH",
        asset_type="STOCK",
        multiplier=1.0,
        tick_size=0.01,
        price_limit_pct=0,
        sellable_after_days=0,
    )
    assert conf.asset_type == "STOCK"
    assert conf.multiplier == 1.0
    assert conf.price_limit_pct == 0
    assert conf.sellable_after_days == 0


def test_instrument_config_preset_is_not_expanded_at_construction() -> None:
    """预设名在构造期只记录 product_preset，不展开字段."""
    conf = InstrumentConfig(
        symbol="10007000.SH",
        asset_type="ETF_OPTION",
        option_type="CALL",
        strike_price=3.0,
        expiry_date=20991231,
        underlying_symbol="510050.SH",
    )
    assert conf.product_preset == "ETF_OPTION"
    assert conf.asset_type is UNSET
    assert conf.multiplier is UNSET
    assert conf.tick_size is UNSET
    assert conf.lot_size is UNSET
    assert conf.sellable_after_days is UNSET
    assert conf.option_margin_model is None


def test_instrument_config_validates_only_explicit_values() -> None:
    """构造期只校验显式设置的值."""
    with pytest.raises(ValueError, match="price_limit_pct"):
        InstrumentConfig(symbol="600000.SH", price_limit_pct=1.5)
    with pytest.raises(ValueError, match="lot_size"):
        InstrumentConfig(symbol="600000.SH", lot_size=0)
    with pytest.raises(ValueError, match="market"):
        InstrumentConfig(symbol="600000.SH", market="XX")
    with pytest.raises(ValueError, match="board"):
        InstrumentConfig(symbol="600000.SH", board="nope")
    with pytest.raises(ValueError, match="sellable_after_days"):
        InstrumentConfig(symbol="600000.SH", sellable_after_days=2)
    with pytest.raises(ValueError, match="enforce_tick_size"):
        InstrumentConfig(symbol="600000.SH", enforce_tick_size="yes")  # type: ignore[arg-type]


def test_sellable_validation_allows_unknown_asset_within_range() -> None:
    """asset_type 未设置时 sellable_after_days 只校验取值范围."""
    conf = InstrumentConfig(symbol="600000.SH", sellable_after_days=1)
    assert conf.sellable_after_days == 1


def test_resolve_spec_infers_asset_type_from_board() -> None:
    """asset_type 缺省时按板块推断资产类型与默认 tick."""
    stock = resolve_instrument_spec("600000.SH", trading_date=None)
    assert stock.identity.asset_type == "STOCK"
    assert stock.identity.board == "main"
    fund = resolve_instrument_spec("510300.SH")
    assert fund.identity.asset_type == "FUND"
    assert fund.contract.tick_size == 0.001


def test_resolve_spec_rejects_unknown_asset_type() -> None:
    """无法从板块或市场推断资产类型时抛 ValueError."""
    with pytest.raises(ValueError, match="asset_type"):
        resolve_instrument_spec("AAPL")


def test_resolve_spec_expands_preset_and_explicit_overrides() -> None:
    """预设展开后可被显式字段覆盖，并记录各自来源."""
    spec = resolve_instrument_spec(
        "113050.SH",
        preset="CONVERTIBLE_BOND",
        lot_size=1,
        sellable_after_days=1,
    )
    assert spec.identity.asset_type == "FUND"
    assert spec.contract.multiplier == 1.0
    assert spec.contract.tick_size == 0.001
    assert spec.contract.lot_size == 1.0
    assert spec.trading.sellable_after_days == 1
    assert spec.sources["sellable_after_days"] == "instrument_config"


def test_resolve_spec_accepts_preset_as_asset_type() -> None:
    """asset_type 位置参数传入预设名时按预设展开."""
    spec = resolve_instrument_spec("10007000.SH", "ETF_OPTION")
    assert spec.identity.asset_type == "OPTION"
    assert spec.contract.multiplier == 10000.0
    assert spec.contract.tick_size == 0.0001
    assert spec.trading.sellable_after_days == 0
    assert spec.contract.option is not None
    assert spec.contract.option["option_margin_model"] == "CHINA_SINGLE_LEG"


def test_resolve_instrument_config_uses_explicit_values_only() -> None:
    """resolve_instrument_config 只下发显式覆盖，其余回落框架默认."""
    conf = InstrumentConfig(
        symbol="600000.SH",
        asset_type="STOCK",
        tick_size=0.02,
        commission_rate=0.0001,
    )
    spec = resolve_instrument_config(conf)
    assert spec.contract.tick_size == 0.02
    assert spec.contract.lot_size == 1.0
    assert spec.cost.commission_rate == 0.0001
    assert spec.sources["tick_size"] == "instrument_config"
    assert spec.sources["commission_rate"] == "instrument_config"
    assert spec.sources["lot_size"] == "framework_default"


def test_resolve_instrument_config_expands_preset() -> None:
    """resolve_instrument_config 在解析期展开产品预设."""
    conf = InstrumentConfig(symbol="510300.SH", asset_type="STOCK_ETF")
    spec = resolve_instrument_config(conf)
    assert spec.identity.asset_type == "FUND"
    assert spec.contract.lot_size == 100.0
    assert spec.trading.sellable_after_days == 1
    assert spec.sources["lot_size"] == "preset"


def test_unset_sentinel_survives_pickle_and_deepcopy() -> None:
    """UNSET 经 pickle/deepcopy 后仍为同一单例."""
    assert pickle.loads(pickle.dumps(UNSET)) is UNSET
    assert copy.deepcopy(UNSET) is UNSET


def test_instrument_config_pickle_round_trip_resolves() -> None:
    """InstrumentConfig 经 pickle 往返后 UNSET 字段仍被正确识别."""
    conf = InstrumentConfig(symbol="600000.SH")
    restored = pickle.loads(pickle.dumps(conf))
    assert restored.asset_type is UNSET
    assert restored.market is UNSET
    spec = resolve_instrument_config(restored)
    assert spec.identity.asset_type == "STOCK"
    assert spec.identity.board == "main"


def test_resolve_spec_rejects_unknown_explicit_preset() -> None:
    """显式传入未知预设名抛 ValueError 并列出可用预设."""
    with pytest.raises(ValueError, match="Unknown product preset") as excinfo:
        resolve_instrument_spec("600000.SH", "STOCK", preset="NOT_A_PRESET")
    assert "ETF_OPTION" in str(excinfo.value)


def test_resolve_instrument_config_rejects_missing_symbol() -> None:
    """配置对象 symbol 为 None 时按缺失处理，而不是拼成字符串 'None'."""

    class _Config:
        symbol = None

    with pytest.raises(ValueError, match="symbol is required"):
        resolve_instrument_config(_Config())
