"""InstrumentConfig 板块与涨跌停覆盖字段的校验."""

from typing import Any

import pytest
from akquant import InstrumentConfig


def test_board_and_price_limit_fields() -> None:
    """Board 与 price_limit_pct 写入实例属性."""
    conf = InstrumentConfig(
        symbol="688981.SH",
        market="CN",
        board="star",
        price_limit_pct=0.20,
    )
    assert conf.board == "star"
    assert conf.price_limit_pct == 0.20


def test_price_limit_zero_is_allowed() -> None:
    """price_limit_pct=0 表示显式关闭, 必须允许."""
    conf = InstrumentConfig(symbol="688981.SH", price_limit_pct=0)
    assert conf.price_limit_pct == 0


@pytest.mark.parametrize("bad", [1.0, -0.1, True, "0.1"])
def test_price_limit_pct_validation(bad: Any) -> None:
    """非法 price_limit_pct 抛含字段名的 ValueError."""
    with pytest.raises(ValueError, match="price_limit_pct"):
        InstrumentConfig(symbol="600000.SH", price_limit_pct=bad)


def test_board_validation() -> None:
    """未知板块抛 Unsupported board."""
    with pytest.raises(ValueError, match="Unsupported board"):
        InstrumentConfig(symbol="600000.SH", board="nasdaq")
