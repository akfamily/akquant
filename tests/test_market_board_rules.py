from enum import Enum

import pytest
from akquant.rules.market import (
    infer_board,
    infer_exchange,
    infer_market_from_symbol,
    market_default_sellable_after_days,
    normalize_asset_type,
    normalize_board,
    normalize_market,
    resolve_board,
    resolve_market,
    validate_default_sellable_after_days,
    validate_sellable_after_days,
)


def test_market_resolution_priority() -> None:
    """市场解析按显式市场、代码后缀、时区回退的优先级进行."""
    assert resolve_market("HK", "600000.SH", "Asia/Shanghai") == (
        "HK",
        "explicit_market",
    )
    assert resolve_market(None, "600000.SH", "Asia/Shanghai") == (
        "CN",
        "symbol_suffix",
    )
    assert resolve_market(None, "AAPL", "Asia/Shanghai") == (
        "CN",
        "timezone_fallback",
    )
    assert resolve_market(None, "AAPL", "America/New_York") == (
        "OTHER",
        "timezone_fallback",
    )


@pytest.mark.parametrize(
    ("symbol", "expected"),
    [
        ("600000.SH", "main"),
        ("601398.SH", "main"),
        ("603000.SH", "main"),
        ("605000.SH", "main"),
        ("000001.SZ", "main"),
        ("002594.SZ", "main"),
        ("300750.SZ", "chinext"),
        ("301000.SZ", "chinext"),
        ("688981.SH", "star"),
        ("689009.SH", "star"),
        ("920001.BJ", "bse"),
        ("830799.BJ", "bse"),
        ("430047.BJ", "bse"),
        ("510300.SH", "fund"),
        ("159915.SZ", "fund"),
        ("113050.SH", "bond"),
        ("123100.SZ", "bond"),
    ],
)
def test_cn_board_inference(symbol: str, expected: str) -> None:
    """A 股代码前缀映射到预期板块."""
    assert infer_board(symbol, "CN") == expected


def test_explicit_board_wins_over_symbol() -> None:
    """显式板块优先于代码推断."""
    board, source = resolve_board("star", "600000.SH", "CN")
    assert board == "star"
    assert source == "explicit_board"


def test_unknown_board_normalization_raises() -> None:
    """未知板块名称规范化时抛 ValueError."""
    with pytest.raises(ValueError, match="Unsupported board"):
        normalize_board("nasdaq")


def test_exchange_inference() -> None:
    """按代码后缀推断交易所."""
    assert infer_exchange("600000.SH", "CN") == "SSE"
    assert infer_exchange("000001.SZ", "CN") == "SZSE"
    assert infer_exchange("920001.BJ", "CN") == "BSE"
    assert infer_exchange("00700.HK", "HK") == "HKEX"
    assert infer_exchange("AAPL.US", "US") is None


class _AssetType(Enum):
    FUTURES = "futures"
    FUND = "fund"
    OPTION = "option"


def test_normalize_asset_type() -> None:
    """规范化资产类型覆盖字符串与枚举输入."""
    assert normalize_asset_type(None) == "STOCK"
    assert normalize_asset_type("stock") == "STOCK"
    assert normalize_asset_type(" fund ") == "FUND"
    assert normalize_asset_type("FUTURE") == "FUTURES"
    assert normalize_asset_type("FUTURES") == "FUTURES"
    assert normalize_asset_type("option") == "OPTION"
    assert normalize_asset_type("AssetType.FUTURES") == "FUTURES"
    assert normalize_asset_type(_AssetType.FUTURES) == "FUTURES"
    assert normalize_asset_type(_AssetType.FUND) == "FUND"
    assert normalize_asset_type("unknown") == "STOCK"


def test_normalize_market() -> None:
    """规范化市场代码并拒绝非法值."""
    assert normalize_market(None) is None
    assert normalize_market("") is None
    assert normalize_market("   ") is None
    assert normalize_market(" cn ") == "CN"
    assert normalize_market("other") == "OTHER"
    with pytest.raises(ValueError, match="Unsupported market"):
        normalize_market("JP")


def test_infer_market_from_symbol() -> None:
    """按代码后缀推断市场."""
    assert infer_market_from_symbol("600000.SH") == "CN"
    assert infer_market_from_symbol("600000.ss") == "CN"
    assert infer_market_from_symbol("000001.sz") == "CN"
    assert infer_market_from_symbol("920001.BJ") == "CN"
    assert infer_market_from_symbol("00700.HK") == "HK"
    assert infer_market_from_symbol("AAPL.US") == "US"
    assert infer_market_from_symbol("AAPL") is None
    assert infer_market_from_symbol("") is None


def test_resolve_market_rejects_invalid_explicit() -> None:
    """显式市场非法时抛 ValueError."""
    with pytest.raises(ValueError, match="Unsupported market"):
        resolve_market("JP", "600000.SH", "Asia/Shanghai")


def test_infer_board_non_cn_and_non_numeric() -> None:
    """非中国市场或非数字代码不推断板块."""
    assert infer_board("600000.SH", "HK") is None
    assert infer_board("AAPL", "CN") is None
    assert infer_board("ABC123.SH", "CN") is None
    assert infer_board("000001.SH", "CN") == "main"
    assert infer_board("128001.SZ", "CN") == "bond"


def test_normalize_board_and_resolve_board_fallback() -> None:
    """板块规范化与无法推断时的回退来源."""
    assert normalize_board(None) is None
    assert normalize_board("") is None
    assert normalize_board(" STAR ") == "star"
    assert resolve_board(None, "600000.SH", "CN") == ("main", "symbol_prefix")
    assert resolve_board(None, "AAPL", "CN") == (None, "none")
    assert resolve_board("other", "AAPL", "CN") == ("other", "explicit_board")


def test_infer_exchange_more_cases() -> None:
    """交易所推断的补充边界情况."""
    assert infer_exchange("600000.SS", "CN") == "SSE"
    assert infer_exchange("00700.HK", "CN") == "HKEX"
    assert infer_exchange("AAPL", "HK") == "HKEX"
    assert infer_exchange("AAPL", "US") is None
    assert infer_exchange("", "CN") is None


def test_market_default_sellable_after_days() -> None:
    """按资产类型与市场返回默认 T+1 或 T+0."""
    assert market_default_sellable_after_days("STOCK", "CN") == 1
    assert market_default_sellable_after_days("FUND", "CN") == 1
    assert market_default_sellable_after_days(None, "CN") == 1
    assert market_default_sellable_after_days("STOCK", "HK") == 0
    assert market_default_sellable_after_days("FUTURES", "CN") == 0
    assert market_default_sellable_after_days("OPTION", "CN") == 0
    assert market_default_sellable_after_days("STOCK", "OTHER") == 0


def test_validate_sellable_after_days() -> None:
    """品种级 sellable_after_days 校验覆盖合法与非法输入."""
    assert validate_sellable_after_days("STOCK", 0) == 0
    assert validate_sellable_after_days("STOCK", 1) == 1
    assert validate_sellable_after_days("FUND", 1) == 1
    assert validate_sellable_after_days("OPTION", 0) == 0
    with pytest.raises(ValueError, match="must be int"):
        validate_sellable_after_days("STOCK", True)
    with pytest.raises(ValueError, match="must be int"):
        validate_sellable_after_days("STOCK", 1.0)
    with pytest.raises(ValueError, match="T\\+2\\+ not yet supported"):
        validate_sellable_after_days("STOCK", 2)
    with pytest.raises(ValueError, match="only supported for STOCK/FUND"):
        validate_sellable_after_days("OPTION", 1)
    with pytest.raises(ValueError, match=r"\(symbol=600000\.SH\)"):
        validate_sellable_after_days("STOCK", 2, symbol="600000.SH")


def test_validate_default_sellable_after_days() -> None:
    """全局默认 sellable_after_days 校验覆盖合法与非法输入."""
    assert validate_default_sellable_after_days(0) == 0
    assert validate_default_sellable_after_days(1) == 1
    with pytest.raises(ValueError, match="must be int"):
        validate_default_sellable_after_days(False)
    with pytest.raises(ValueError, match="T\\+2\\+ not yet supported"):
        validate_default_sellable_after_days(2)
