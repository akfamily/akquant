from datetime import date

import pytest
from akquant.rules.models import UNSET, TradeState
from akquant.rules.resolver import resolve_instrument_spec
from akquant.rules.tables.cn_stock import CNStockPriceLimitTable


def test_board_and_price_limit_from_table() -> None:
    """按板块规则表解析涨跌停比例与规则编号."""
    spec = resolve_instrument_spec(
        "688981.SH",
        "STOCK",
        market="CN",
        trading_date=date(2025, 1, 2),
        price_limit_table=CNStockPriceLimitTable(),
    )
    assert spec.identity.board == "star"
    assert spec.trading.price_limit_pct == 0.20
    assert spec.sources["price_limit_pct"] == "rule_table"
    assert spec.rule_ids["price_limit_pct"].startswith("cn_stock:star:")


def test_explicit_price_limit_overrides_state_and_table() -> None:
    """显式涨跌停比例优先于当日状态与规则表."""
    spec = resolve_instrument_spec(
        "600000.SH",
        "STOCK",
        market="CN",
        price_limit_pct=0.05,
        trading_date=date(2025, 1, 2),
        state=TradeState(price_limit_pct=0.20),
        price_limit_table=CNStockPriceLimitTable(),
    )
    assert spec.trading.price_limit_pct == 0.05
    assert spec.sources["price_limit_pct"] == "instrument_config"


def test_daily_state_overrides_table() -> None:
    """当日状态中的涨跌停比例优先于规则表."""
    spec = resolve_instrument_spec(
        "600000.SH",
        "STOCK",
        market="CN",
        trading_date=date(2025, 1, 2),
        state=TradeState(board="main", price_limit_pct=0.05),
        price_limit_table=CNStockPriceLimitTable(),
    )
    assert spec.trading.price_limit_pct == 0.05
    assert spec.sources["price_limit_pct"] == "daily_state"


def test_zero_price_limit_disables_validation() -> None:
    """涨跌停比例为 0 时关闭涨跌停校验."""
    spec = resolve_instrument_spec(
        "688981.SH",
        "STOCK",
        market="CN",
        trading_date=date(2025, 1, 2),
        state=TradeState(price_limit_pct=0),
        price_limit_table=CNStockPriceLimitTable(),
    )
    assert spec.trading.price_limit_pct == 0
    assert spec.trading.validation.price_limit is False


def test_unknown_board_has_no_price_limit() -> None:
    """规则表无匹配板块时不设置涨跌停比例."""
    spec = resolve_instrument_spec(
        "510300.SH",
        "FUND",
        market="CN",
        trading_date=date(2025, 1, 2),
        price_limit_table=CNStockPriceLimitTable(),
    )
    assert spec.identity.board == "fund"
    assert spec.trading.price_limit_pct is None
    assert spec.sources["price_limit_pct"] == "none"


def test_t1_priority_and_sources() -> None:
    """T+1 解析按显式配置、运行级默认、市场默认排序并记录来源."""
    explicit = resolve_instrument_spec(
        "600000.SH", "STOCK", market="CN", sellable_after_days=0
    )
    assert explicit.trading.sellable_after_days == 0
    assert explicit.sources["sellable_after_days"] == "instrument_config"

    defaulted = resolve_instrument_spec(
        "600000.SH", "STOCK", market="CN", default_sellable_after_days=0
    )
    assert defaulted.trading.sellable_after_days == 0
    assert defaulted.sources["sellable_after_days"] == "explicit_default"

    market_default = resolve_instrument_spec("600000.SH", "STOCK", market="CN")
    assert market_default.trading.sellable_after_days == 1
    assert market_default.sources["sellable_after_days"] == "market_default"


def test_price_limit_pct_validation() -> None:
    """非法涨跌停比例抛 ValueError."""
    with pytest.raises(ValueError, match="price_limit_pct"):
        resolve_instrument_spec("600000.SH", "STOCK", price_limit_pct=1.0)
    with pytest.raises(ValueError, match="price_limit_pct"):
        resolve_instrument_spec("600000.SH", "STOCK", price_limit_pct=True)


def test_contract_defaults_and_sources() -> None:
    """合约字段缺省回退框架默认值并记录来源."""
    spec = resolve_instrument_spec(
        "600000.SH",
        "STOCK",
        market="CN",
        tick_size=UNSET,
        lot_size=UNSET,
        multiplier=UNSET,
        margin_ratio=UNSET,
    )
    assert spec.contract.tick_size == 0.01
    assert spec.contract.lot_size == 1.0
    assert spec.contract.multiplier == 1.0
    assert spec.trading.margin_ratio == 1.0
    assert spec.sources["tick_size"] == "framework_default"
