"""akquant.mcp.service.indicators: 内置增量指标目录."""

import pytest
from akquant.mcp.service import ServiceError
from akquant.mcp.service.indicators import (
    indicator_meta,
    indicator_names,
    indicators_markdown,
    list_indicators,
)


def test_catalog_covers_builtin_indicators() -> None:
    """目录覆盖内置增量指标, 不含绑定代理与预计算指标."""
    out = list_indicators()
    names = {item["name"] for item in out["indicators"]}
    assert out["count"] == len(out["indicators"]) >= 100
    assert {"EMA", "SMA", "MACD", "BollingerBands", "ATR", "HeikinAshi"} <= names
    assert "IndicatorBinding" not in names
    assert "PrecomputedIndicator" not in names
    assert names == set(indicator_names())


def test_entry_metadata() -> None:
    """构造签名、update 输入列与多输出分量元数据."""
    ema = indicator_meta("EMA")
    assert ema is not None
    assert ema["signature"] == "(period)"
    assert ema["inputs"] == ["value"]
    assert ema["outputs"] == 1
    assert ema["output_names"] is None

    atr = indicator_meta("ATR")
    assert atr is not None
    assert atr["inputs"] == ["high", "low", "close"]

    macd = indicator_meta("MACD")
    assert macd is not None
    assert macd["outputs"] == 3
    assert macd["output_names"] == ["dif", "dea", "hist"]
    assert macd["doc"]

    boll = indicator_meta("BollingerBands")
    assert boll is not None
    assert boll["outputs"] == 3
    assert boll["output_names"] == ["upper", "middle", "lower"]
    assert indicator_meta("NotAnIndicator") is None


def test_query_filter_and_errors() -> None:
    """Query 按名称子串过滤; 空白 query 报错."""
    macd = list_indicators("macd")
    assert [item["name"] for item in macd["indicators"]] == ["MACD"]
    boll = list_indicators("BOLL")
    assert [item["name"] for item in boll["indicators"]] == ["BollingerBands"]
    assert list_indicators("zzz-no-such")["count"] == 0
    with pytest.raises(ServiceError):
        list_indicators("  ")


def test_markdown_lists_multi_output() -> None:
    """Resource Markdown 含全量目录与多输出分量名."""
    text = indicators_markdown()
    assert text.startswith("# AKQuant 内置增量指标")
    assert "| MACD |" in text
    assert "dif, dea, hist" in text
    assert "factory=" in text
