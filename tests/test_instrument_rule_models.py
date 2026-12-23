from datetime import date
from typing import Any

from akquant.rules.models import (
    UNSET,
    ContractSpec,
    CostSpec,
    ExecutionPolicy,
    InstrumentIdentity,
    InstrumentSpec,
    RuleSource,
    TradeState,
    TradingRuleSpec,
    ValidationFlags,
)
from akquant.rules.state import resolve_trade_state, trade_state_reject_reason


def test_unset_is_distinct_from_none() -> None:
    """UNSET 与 None 不同且可读表示为 UNSET."""
    assert UNSET is not None
    assert repr(UNSET) == "UNSET"


def test_trade_state_allows_zero_price_limit_pct() -> None:
    """涨跌幅比例允许为 0."""
    state = TradeState(price_limit_pct=0)
    assert state.price_limit_pct == 0


def test_trade_state_rejects_negative_price_limit_pct() -> None:
    """涨跌幅比例为负数时抛 ValueError."""
    try:
        TradeState(price_limit_pct=-0.1)
    except ValueError as exc:
        assert "price_limit_pct" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_instrument_spec_to_dict_contains_sections() -> None:
    """to_dict 输出各分段且来源/规则编号可读."""
    spec = InstrumentSpec(
        identity=InstrumentIdentity(
            symbol="600000.SH",
            asset_type="STOCK",
            market="CN",
            exchange="SSE",
            board="main",
            currency=None,
            timezone="Asia/Shanghai",
        ),
        contract=ContractSpec(
            multiplier=1.0,
            tick_size=0.01,
            lot_size=100.0,
            min_quantity=None,
            quantity_step=None,
            expiry_date=None,
            option=None,
        ),
        trading=TradingRuleSpec(
            sellable_after_days=1,
            price_limit_pct=0.10,
            margin_ratio=1.0,
            session_template=None,
            short_selling=False,
            validation=ValidationFlags(),
        ),
        cost=CostSpec(),
        execution=ExecutionPolicy(),
        sources={"price_limit_pct": RuleSource.RULE_TABLE.value},
        rule_ids={"price_limit_pct": "cn_stock:main:price_limit:1996-12-16"},
        rule_version="2026-12-24",
    )
    data = spec.to_dict()
    assert data["identity"]["board"] == "main"
    assert data["trading"]["price_limit_pct"] == 0.10
    assert data["sources"]["price_limit_pct"] == "rule_table"
    assert data["rule_ids"]["price_limit_pct"].startswith("cn_stock:main:")


def test_resolve_trade_state_supports_resolve_rule_only() -> None:
    """解析器只实现 resolve_rule 时也能取到交易状态."""

    class _Rule:
        trade_state = TradeState(board="star")

    class _Resolver:
        def resolve_rule(self, symbol: str, timestamp: Any = None) -> _Rule:
            return _Rule()

    state = resolve_trade_state(_Resolver(), "688981.SH")
    assert state is not None
    assert state.board == "star"


def test_resolve_trade_state_prefers_direct_method() -> None:
    """解析器实现了 resolve_trade_state 时直接调用该方法."""

    class _Resolver:
        def resolve_trade_state(self, symbol: str, timestamp: Any = None) -> TradeState:
            return TradeState(board="bse")

        def resolve_rule(self, symbol: str, timestamp: Any = None) -> None:
            raise AssertionError("resolve_rule should not be called")

    state = resolve_trade_state(_Resolver(), "830799.BJ")
    assert state is not None
    assert state.board == "bse"


def test_resolve_trade_state_none_resolver() -> None:
    """解析器为 None 时返回 None."""
    assert resolve_trade_state(None, "600000.SH") is None


def test_trade_state_reject_reason() -> None:
    """可交易或未知状态无拒单原因; 不可交易时带上原因说明."""
    assert trade_state_reject_reason(None) is None
    assert trade_state_reject_reason(TradeState()) is None
    halted = TradeState(tradeable=False, reason="suspended")
    assert trade_state_reject_reason(halted) == (
        "Order rejected by trade state: trading halted: suspended"
    )
    halted_no_reason = TradeState(tradeable=False)
    assert trade_state_reject_reason(halted_no_reason) == (
        "Order rejected by trade state: trading halted"
    )


def test_instrument_spec_to_dict_serializes_dates_and_tuples() -> None:
    """to_dict 把 date 转成 ISO 字符串, 把 tuple 转成列表."""
    spec = InstrumentSpec(
        identity=InstrumentIdentity(
            symbol="IF2409",
            asset_type="FUTURES",
            market="CN",
            exchange="CFFEX",
            board=None,
            currency="CNY",
            timezone="Asia/Shanghai",
        ),
        contract=ContractSpec(
            multiplier=300.0,
            tick_size=0.2,
            lot_size=1.0,
            min_quantity=1.0,
            quantity_step=1.0,
            expiry_date=date(2024, 9, 20),
            option=None,
        ),
        trading=TradingRuleSpec(
            sellable_after_days=0,
            price_limit_pct=None,
            margin_ratio=0.12,
            session_template=None,
            short_selling=True,
            validation=ValidationFlags(price_limit=True),
        ),
        cost=CostSpec(stamp_tax_schedule=((date(2023, 8, 28), 0.0005),)),
        execution=ExecutionPolicy(),
        sources={},
        rule_ids={},
        rule_version="2026-12-24",
    )
    data = spec.to_dict()
    assert data["contract"]["expiry_date"] == "2024-09-20"
    assert data["cost"]["stamp_tax_schedule"] == [["2023-08-28", 0.0005]]
    assert data["trading"]["validation"]["price_limit"] is True
