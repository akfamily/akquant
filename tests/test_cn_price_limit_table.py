from datetime import date

from akquant.rules.tables.cn_stock import (
    CN_STOCK_PRICE_LIMIT_TABLE_VERSION,
    CNStockPriceLimitTable,
)


def test_main_board_price_limit() -> None:
    """主板涨跌幅为 10%."""
    rule = CNStockPriceLimitTable().lookup("main", date(2025, 1, 2))
    assert rule is not None
    assert rule.pct == 0.10
    assert rule.rule_id == "cn_stock:main:price_limit:1996-12-16"


def test_star_board_price_limit() -> None:
    """科创板涨跌幅为 20%."""
    rule = CNStockPriceLimitTable().lookup("star", date(2025, 1, 2))
    assert rule is not None
    assert rule.pct == 0.20


def test_chinext_registration_reform_boundary() -> None:
    """创业板注册制改革前 10%，改革日起 20%."""
    table = CNStockPriceLimitTable()
    before = table.lookup("chinext", date(2020, 8, 21))
    after = table.lookup("chinext", date(2020, 8, 24))
    assert before is not None and before.pct == 0.10
    assert after is not None and after.pct == 0.20


def test_bse_price_limit() -> None:
    """北交所涨跌幅为 30%."""
    rule = CNStockPriceLimitTable().lookup("bse", date(2025, 1, 2))
    assert rule is not None
    assert rule.pct == 0.30


def test_fund_and_unknown_board_have_no_builtin_limit() -> None:
    """基金与未知板块无内置涨跌幅规则."""
    table = CNStockPriceLimitTable()
    assert table.lookup("fund", date(2025, 1, 2)) is None
    assert table.lookup("other", date(2025, 1, 2)) is None


def test_table_version_is_non_empty() -> None:
    """规则表版本号非空."""
    assert CN_STOCK_PRICE_LIMIT_TABLE_VERSION
