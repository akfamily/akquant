"""akquant.mcp.service.api_index: 运行时内省 API."""

import pytest
from akquant.mcp.service import ServiceError
from akquant.mcp.service.api_index import (
    _param_docs,
    first_sentence,
    get_api,
    search_api,
)


def _names(query: str, limit: int = 50) -> list[str]:
    return [r["name"] for r in search_api(query, limit)["results"]]


def test_search_finds_strategy_method_and_param() -> None:
    """能搜到 Strategy 方法与 run_backtest 参数, 名称命中排在前面."""
    assert "Strategy.buy" in _names("buy")
    names = _names("initial_cash")
    assert "run_backtest.initial_cash" in names
    hit = next(
        r
        for r in search_api("initial_cash")["results"]
        if r["name"] == "run_backtest.initial_cash"
    )
    assert hit["kind"] == "parameter"
    assert hit["summary"]


def test_search_truncates_and_validates() -> None:
    """截断时 truncated 为真; 空 query 与越界 limit 报错."""
    out = search_api("e", limit=1)
    assert len(out["results"]) == 1
    assert out["truncated"] is True
    with pytest.raises(ServiceError):
        search_api("  ")
    with pytest.raises(ServiceError):
        search_api("buy", limit=0)


def test_search_kind_filter() -> None:
    """Kind 限定条目类型; 未知或空白 kind 报错."""
    out = search_api("buy", limit=100, kind="method")
    assert out["results"]
    assert all(r["kind"] == "method" for r in out["results"])
    assert "Strategy.buy" in [r["name"] for r in out["results"]]
    with pytest.raises(ServiceError, match="kind"):
        search_api("buy", kind="nope")
    with pytest.raises(ServiceError):
        search_api("buy", kind="  ")


def test_get_api_shapes() -> None:
    """函数、方法、参数三类条目都有签名与文档."""
    rb = get_api("run_backtest")
    assert rb["kind"] == "function"
    assert "strategy_source" in rb["signature"]
    buy = get_api("Strategy.buy")
    assert buy["kind"] == "method"
    assert "quantity" in buy["signature"]
    assert buy["doc"]
    param = get_api("run_backtest.initial_cash")
    assert param["kind"] == "parameter"
    assert param["signature"].startswith("initial_cash")
    assert param["doc"]
    assert get_api("Bar")["kind"] == "class"


def test_get_api_unknown_suggests_close_names() -> None:
    """拼错的名字报错, 消息里带相近候选."""
    with pytest.raises(ServiceError, match="Strategy.buy"):
        get_api("Strategy.buyy")


def test_first_sentence_and_param_docs() -> None:
    """首句截取与 :param 段落拆分."""
    assert first_sentence("简化版回测入口.\n\n后文") == "简化版回测入口."
    assert first_sentence("第一句。第二句。") == "第一句。"
    doc = ":param a: 甲\n    续行\n:type a: int\n:param b: 乙\n:return: 无"
    assert _param_docs(doc) == {"a": "甲 续行", "b": "乙"}


def test_class_members_are_indexed() -> None:
    """导出类的成员可按 Cls.member 查到: 字段、属性、方法、枚举值."""
    missing = get_api("BarBatch.missing")
    assert missing["kind"] == "attribute"
    assert "Tuple[str" in missing["signature"]
    assert "停牌" in missing["doc"]
    # 没有默认值的 dataclass 字段不是类属性, 也要能查到
    assert get_api("BarBatch.timestamp")["kind"] == "attribute"
    assert get_api("BarBatch.by_symbol")["kind"] == "property"
    getter = get_api("BarBatch.get")
    assert getter["kind"] == "method"
    assert "symbol" in getter["signature"]
    assert get_api("Bar.close")["kind"] == "property"
    assert get_api("BacktestResult.metrics_df")["kind"] == "property"
    assert get_api("OrderStatus.Filled")["kind"] == "constant"
    assert "BarBatch.missing" in _names("missing")


def test_submodule_functions_are_indexed() -> None:
    """子模块的公开函数按 模块.函数 索引; 私有别名不再占搜索结果."""
    price = get_api("option.black76_price")
    assert price["kind"] == "function"
    assert "forward" in price["signature"]
    assert "Black-76" in price["doc"]
    assert get_api("option.parse_option_symbol")["kind"] == "function"
    assert get_api("option.OptionSymbol")["kind"] == "class"
    assert get_api("talib.SMA")["kind"] == "function"
    names = _names("black76", 200)
    assert "option.black76_price" in names
    assert not any(name.startswith("_option_") for name in names)


def test_strategy_class_attributes_are_indexed() -> None:
    """Strategy 类体的数据属性(如 state_variables)也能按名查到."""
    entry = get_api("Strategy.state_variables")
    assert entry["kind"] == "attribute"
    assert "Tuple" in (entry["signature"] or "")
    assert "Strategy.state_variables" in _names("state_variables")


def test_class_members_skip_external_bases_and_strategy_duplicates() -> None:
    """继承自 object / pydantic 等外部基类的成员不列; Strategy 成员只列一份."""
    assert not _names("model_dump", 200)
    assert not _names("__", 200)
    buys = [n for n in _names("buy", 200) if n.endswith(".buy")]
    assert buys == ["Strategy.buy", "StrategyContext.buy"]
    with pytest.raises(ServiceError, match="BarBatch.missing"):
        get_api("BarBatch.mising")


def test_strategy_accessor_methods_are_indexed() -> None:
    """self.option / self.draw 上的方法按 Strategy.option.<方法> 可查可搜."""
    greeks = get_api("Strategy.option.portfolio_greeks")
    assert greeks["kind"] == "method"
    assert "underlying" in greeks["signature"]
    assert "Delta" in greeks["doc"]
    assert get_api("Strategy.option.rate")["kind"] == "property"
    label = get_api("Strategy.draw.label")
    assert label["kind"] == "method" and "text" in label["signature"]
    assert "Strategy.option.portfolio_greeks" in _names("portfolio_greeks")
    assert "Strategy.draw.label" in _names("draw.label")
    assert not [n for n in _names("Strategy.draw._", 200)]


def test_strategy_attributes_need_docs() -> None:
    """有说明的类体属性才进索引, 并带上说明; 内部注解不进."""
    entry = get_api("Strategy.state_variables")
    assert "state_store" in entry["doc"]
    with pytest.raises(ServiceError):
        get_api("Strategy.ctx")
