"""回测接入 MarketRulesConfig 与 BrokerProfile 的端到端测试."""

import logging
from typing import Any

import pandas as pd
import pytest
from akquant import (
    BacktestConfig,
    Bar,
    BrokerProfile,
    CurrentClose,
    InstrumentConfig,
    MarketRulesConfig,
    Strategy,
    StrategyConfig,
    run_backtest,
)
from akquant.rules import CNStockRules, TradeState

SYMBOL = "600000.SH"


def _bars(prices: tuple[float, ...] = (10.0, 10.0), symbol: str = SYMBOL) -> Any:
    ts = pd.date_range(
        "2025-01-02 10:00", periods=len(prices), freq="1D", tz="Asia/Shanghai"
    )
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": list(prices),
            "high": list(prices),
            "low": list(prices),
            "close": list(prices),
            "volume": 1_000_000,
            "symbol": symbol,
        }
    )


class _BuyOnSecond(Strategy):
    def __init__(self, quantity: float = 1000) -> None:
        super().__init__()
        self.quantity = quantity
        self.n = 0

    def on_bar(self, bar: Bar) -> None:
        self.n += 1
        if self.n == 2:
            self.buy(bar.symbol, self.quantity)


def _run(**kwargs: Any) -> Any:
    kwargs.setdefault("data", _bars((10.0, 11.0)))
    kwargs.setdefault("strategy", _BuyOnSecond)
    kwargs.setdefault("symbols", SYMBOL)
    kwargs.setdefault("fill_policy", CurrentClose())
    kwargs.setdefault("show_progress", False)
    return run_backtest(**kwargs)


def test_default_market_rules_block_limit_up_fill_and_audit() -> None:
    """缺省 market_rules 开启涨跌停拦截并写入审计."""
    result = _run()
    assert result.orders_df["status"].tolist() != ["filled"]
    assert result.resolved_config["market_rules"]["enforce_price_limit"] is True
    rules = result.resolved_config["instrument_rules"]
    spec = rules["instruments"][SYMBOL]
    assert spec["trading"]["price_limit_pct"] == 0.1
    assert spec["sources"]["price_limit_pct"] == "rule_table"


def test_enforce_price_limit_false_allows_limit_fill() -> None:
    """关闭涨跌停拦截后涨停价成交放行."""
    result = _run(market_rules=MarketRulesConfig(enforce_price_limit=False))
    assert result.orders_df["status"].tolist() == ["filled"]


def test_removed_board_rules_kwarg_raises_type_error() -> None:
    """旧 board_rules 参数报 TypeError 并提示改用 market_rules."""
    with pytest.raises(TypeError, match="market_rules"):
        _run(board_rules="cn_stock")


def test_removed_china_stock_kwarg_raises_type_error() -> None:
    """旧 china_stock 参数报 TypeError 并提示改用 market_rules."""
    with pytest.raises(TypeError, match="market_rules"):
        _run(china_stock=object())


def test_backtest_config_rejects_removed_china_stock_field() -> None:
    """BacktestConfig 不再接受 china_stock 字段."""
    with pytest.raises(TypeError, match="market_rules"):
        BacktestConfig(
            strategy_config=StrategyConfig(),
            china_stock=object(),  # type: ignore[call-arg]
        )


def test_broker_profile_object_accepted_and_dict_rejected() -> None:
    """broker_profile 接受对象、拒绝字典."""
    result = _run(
        broker_profile=BrokerProfile(
            name="custom", commission_rate=0.0, slippage={"type": "zero"}
        )
    )
    assert result.resolved_config["broker_profile"]["name"] == "custom"
    with pytest.raises(TypeError, match="BrokerProfile"):
        _run(broker_profile={"commission_rate": 0.0})


def test_state_provider_moved_to_market_rules() -> None:
    """state_provider 改由 MarketRulesConfig 承载."""

    def provider(symbol: str, timestamp: Any) -> TradeState:
        return TradeState(tradeable=False, reason="halt")

    result = _run(market_rules=MarketRulesConfig(state_provider=provider))
    row = result.orders_df.iloc[0]
    assert row["status"] == "rejected"
    assert "trading halted" in str(row["reject_reason"])


def test_cn_stock_quantity_rules_via_rule_tables() -> None:
    """CNStockRules 通过 rule_tables 生效并校验申报数量."""
    rules = MarketRulesConfig(rule_tables=(CNStockRules(),))
    rejected = _run(
        data=_bars((10.0, 10.5)), market_rules=rules, strategy=_BuyOnSecond(50)
    )
    assert rejected.orders_df.iloc[0]["status"] == "rejected"
    filled = _run(
        data=_bars((10.0, 10.5)), market_rules=rules, strategy=_BuyOnSecond(100)
    )
    assert filled.orders_df.iloc[0]["status"] == "filled"


def test_price_limit_missing_error_and_warn(caplog: Any) -> None:
    """缺涨跌停规则时 price_limit_missing 的 error/warn 行为."""
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=100_000.0),
        instruments_config=[
            InstrumentConfig(symbol=SYMBOL, asset_type="STOCK", board="other")
        ],
    )
    with pytest.raises(ValueError, match=SYMBOL):
        _run(
            config=config,
            market_rules=MarketRulesConfig(price_limit_missing="error"),
        )
    with caplog.at_level(logging.WARNING):
        _run(
            config=config,
            market_rules=MarketRulesConfig(price_limit_missing="warn"),
        )
    assert any(SYMBOL in record.getMessage() for record in caplog.records)


def test_strategy_exposes_market_rules_and_snapshot() -> None:
    """策略可读取 market_rules、解析器与标的快照."""
    seen: dict[str, Any] = {}

    class _Probe(Strategy):
        def on_start(self) -> None:
            seen["rules"] = self.market_rules
            seen["resolver"] = self.market_rules_resolver
            seen["snapshot"] = self.get_instrument(SYMBOL)

        def on_bar(self, bar: Bar) -> None:
            pass

    _run(strategy=_Probe)
    assert isinstance(seen["rules"], MarketRulesConfig)
    assert seen["rules"].enforce_price_limit is True
    assert seen["resolver"] is not None
    assert seen["snapshot"].tick_size == 0.01
    assert seen["snapshot"].lot_size == 1.0
    assert seen["snapshot"].sellable_after_days == 1
