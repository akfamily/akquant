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
    """规则表无匹配板块时不设置涨跌停比例，但行情列仍可拦截."""
    spec = resolve_instrument_spec(
        "510300.SH",
        "FUND",
        market="CN",
        trading_date=date(2025, 1, 2),
        price_limit_table=CNStockPriceLimitTable(),
    )
    assert spec.identity.board == "fund"
    assert spec.trading.price_limit_pct is None
    assert spec.trading.validation.price_limit is True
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


def test_instrument_rule_resolver_uses_default_table() -> None:
    """``InstrumentRuleResolver`` 持有并默认使用规则表."""
    from akquant.rules import InstrumentRuleResolver

    resolver = InstrumentRuleResolver(price_limit_table=CNStockPriceLimitTable())
    spec = resolver.resolve(
        "688981.SH", "STOCK", market="CN", trading_date=date(2025, 1, 2)
    )
    assert spec.identity.board == "star"
    assert spec.trading.price_limit_pct == 0.20
    assert spec.sources["price_limit_pct"] == "rule_table"
    assert spec.rule_ids["price_limit_pct"].startswith("cn_stock:star:")


def test_instrument_rule_resolver_kwargs_override_defaults() -> None:
    """``resolve`` 的显式 kwargs 覆盖实例默认值."""
    from akquant.rules import InstrumentRuleResolver

    resolver = InstrumentRuleResolver(
        price_limit_table=CNStockPriceLimitTable(),
        default_sellable_after_days=0,
        timezone="Asia/Shanghai",
    )
    defaulted = resolver.resolve(
        "600000.SH", "STOCK", market="CN", trading_date=date(2025, 1, 2)
    )
    assert defaulted.trading.sellable_after_days == 0
    assert defaulted.sources["sellable_after_days"] == "explicit_default"
    assert defaulted.trading.price_limit_pct == 0.10

    overridden = resolver.resolve(
        "600000.SH",
        "STOCK",
        market="CN",
        trading_date=date(2025, 1, 2),
        price_limit_pct=0.05,
        sellable_after_days=1,
        timezone="UTC",
    )
    assert overridden.trading.price_limit_pct == 0.05
    assert overridden.sources["price_limit_pct"] == "instrument_config"
    assert overridden.trading.sellable_after_days == 1
    assert overridden.identity.timezone == "UTC"


def test_rule_table_resolve_rule_accepts_two_arg_protocol_and_one_arg() -> None:
    """规则表按 ``resolve_rule(symbol, None)`` 调用, 同时兼容单参旧表."""
    from akquant.rules import (
        InstrumentRule,
        MarketRulesConfig,
    )
    from akquant.rules import (
        resolve_instrument_spec as resolve_spec,
    )

    calls: list[tuple[str, object]] = []

    class _TwoArgTable:
        def resolve_rule(self, symbol: str, timestamp: object) -> InstrumentRule:
            calls.append((symbol, timestamp))
            return InstrumentRule(min_quantity=200, quantity_step=1)

    spec = resolve_spec(
        "688001.SH",
        "STOCK",
        market="CN",
        market_rules=MarketRulesConfig(rule_tables=(_TwoArgTable(),)),
    )
    assert calls == [("688001.SH", None)]
    assert spec.contract.min_quantity == 200
    assert spec.contract.quantity_step == 1
    assert spec.sources["min_quantity"] == "rule_table"

    class _OneArgTable:
        def resolve_rule(self, symbol: str) -> InstrumentRule:
            calls.append((symbol, "one-arg"))
            return InstrumentRule(min_quantity=100, quantity_step=10)

    spec2 = resolve_spec(
        "600000.SH",
        "STOCK",
        market="CN",
        market_rules=MarketRulesConfig(rule_tables=(_OneArgTable(),)),
    )
    assert calls[-1] == ("600000.SH", "one-arg")
    assert spec2.contract.min_quantity == 100
    assert spec2.contract.quantity_step == 10


def test_rules_package_import_orders_avoid_circular_import() -> None:
    """``akquant.rules`` / ``order_rules`` / ``config`` 任意导入顺序都不循环报错."""
    import subprocess
    import sys

    snippets = (
        (
            "import akquant.order_rules; "
            "from akquant.rules import MarketRulesResolver; "
            "import akquant.config"
        ),
        (
            "import akquant.rules; "
            "from akquant.rules import MarketRulesResolver; "
            "import akquant.order_rules"
        ),
        (
            "import akquant.config; "
            "import akquant.order_rules; "
            "from akquant.rules import MarketRulesResolver"
        ),
    )
    for snippet in snippets:
        subprocess.run([sys.executable, "-c", snippet], check=True)


def test_rules_package_exports_core_symbols() -> None:
    """``akquant.rules`` 导出核心规则符号."""
    from akquant.rules import (
        CNStockPriceLimitTable as ExportedTable,
    )
    from akquant.rules import (
        InstrumentRuleResolver as ExportedResolver,
    )
    from akquant.rules import (
        InstrumentSpec as ExportedSpec,
    )
    from akquant.rules import (
        TradeState as ExportedState,
    )
    from akquant.rules import (
        resolve_instrument_spec as exported_resolve,
    )
    from akquant.rules import (
        resolve_trade_state as exported_state,
    )

    assert ExportedSpec is not None
    assert ExportedState is not None
    assert ExportedResolver is not None
    assert exported_resolve is not None
    assert exported_state is not None
    assert ExportedTable is not None
