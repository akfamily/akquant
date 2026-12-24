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


def test_explicit_instrument_price_limit_off_skips_missing_error_and_warn(
    caplog: Any,
) -> None:
    """品种级显式关闭涨跌停时, 缺列处理不再报错或告警."""
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=100_000.0),
        instruments_config=[
            InstrumentConfig(
                symbol=SYMBOL,
                asset_type="STOCK",
                board="other",
                enforce_price_limit=False,
            )
        ],
    )
    result = _run(
        config=config,
        market_rules=MarketRulesConfig(price_limit_missing="error"),
    )
    assert result.orders_df["status"].tolist() == ["filled"]
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _run(
            config=config,
            market_rules=MarketRulesConfig(price_limit_missing="warn"),
        )
    assert not any(
        SYMBOL in record.getMessage() and "无法推导涨跌停价" in record.getMessage()
        for record in caplog.records
    )


def test_explicit_instrument_price_limit_on_with_missing_rule_still_errors() -> None:
    """显式开启涨跌停但缺规则时仍按 price_limit_missing='error' 报错.

    回归: 不能把"有效值 False"(显式开启但比例缺失) 误判为品种级显式关闭。
    """
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=100_000.0),
        instruments_config=[
            InstrumentConfig(
                symbol=SYMBOL,
                asset_type="STOCK",
                board="other",
                enforce_price_limit=True,
            )
        ],
    )
    with pytest.raises(ValueError, match=SYMBOL):
        _run(
            config=config,
            market_rules=MarketRulesConfig(price_limit_missing="error"),
        )


def test_explicit_instrument_validation_on_does_not_warn_noop(caplog: Any) -> None:
    """显式开启校验开关不触发"品种级关闭被忽略"告警."""
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=100_000.0),
        instruments_config=[
            InstrumentConfig(
                symbol=SYMBOL,
                asset_type="STOCK",
                board="other",
                enforce_price_limit=True,
            )
        ],
    )
    with caplog.at_level(logging.WARNING):
        _run(
            config=config,
            market_rules=MarketRulesConfig(
                enforce_price_limit=True, price_limit_missing="allow"
            ),
        )
    assert not any("已显式关闭" in record.getMessage() for record in caplog.records)


def test_per_instrument_price_limit_off_warning_states_effective_scope(
    caplog: Any,
) -> None:
    """涨跌停品种级关闭告警说明其已在推导/缺列处理生效, 仅撮合层待第三期."""
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=100_000.0),
        instruments_config=[
            InstrumentConfig(
                symbol=SYMBOL,
                asset_type="STOCK",
                enforce_price_limit=False,
            )
        ],
    )
    with caplog.at_level(logging.WARNING):
        _run(config=config, market_rules=MarketRulesConfig(enforce_price_limit=True))
    messages = [
        record.getMessage()
        for record in caplog.records
        if "已显式关闭" in record.getMessage()
    ]
    assert messages
    assert "规则推导与缺列处理" in messages[0]
    assert "第三期" in messages[0]


def test_explicit_instrument_price_limit_off_suppresses_derived_limits() -> None:
    """品种级显式关闭涨跌停时不推导涨跌停列, 涨停价买单可成交."""
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=100_000.0),
        instruments_config=[
            InstrumentConfig(
                symbol=SYMBOL,
                asset_type="STOCK",
                enforce_price_limit=False,
            )
        ],
    )
    # 缺省板块 main 会按 10% 推导涨停价 11.0 并拦截该买单
    result = _run(config=config)
    assert result.orders_df["status"].tolist() == ["filled"]


def test_per_instrument_validation_switch_warns_noop(caplog: Any) -> None:
    """品种级显式关闭校验在第三期前不生效, 运行期给出告警."""
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=100_000.0),
        instruments_config=[
            InstrumentConfig(
                symbol=SYMBOL,
                asset_type="STOCK",
                enforce_price_limit=False,
            )
        ],
    )
    with caplog.at_level(logging.WARNING):
        _run(config=config, market_rules=MarketRulesConfig(enforce_price_limit=True))
    assert any(
        "第三期" in record.getMessage() and SYMBOL in record.getMessage()
        for record in caplog.records
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _run(config=config, market_rules=MarketRulesConfig(enforce_price_limit=False))
    assert not any("第三期" in record.getMessage() for record in caplog.records)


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


class _Noop(Strategy):
    def on_bar(self, bar: Bar) -> None:
        pass


class _StubFuturesTemplate:
    symbol_prefix = "RB"
    lot_size = 5.0
    multiplier = None
    margin_ratio = None
    tick_size = None
    commission_rate = None
    enforce_tick_size = None
    enforce_lot_size = None


class _StubFuturesTable:
    """带 match_template 的桩规则表: RB 前缀返回 lot_size=5 的模板."""

    def match_template(self, symbol: str) -> Any:
        return _StubFuturesTemplate() if symbol.upper().startswith("RB") else None

    def resolve_rule(self, symbol: str, timestamp: Any = None) -> Any:
        return None


def _lot_audit(result: Any, symbol: str) -> tuple[float, str]:
    spec = result.resolved_config["instrument_rules"]["instruments"][symbol]
    return float(spec["contract"]["lot_size"]), str(spec["sources"]["lot_size"])


def test_runtime_lot_size_fallback_does_not_override_futures_template() -> None:
    """运行级 lot_size 回退不压过规则表的期货模板."""
    result = _run(
        data=_bars((10.0, 10.0), symbol="RB2401"),
        strategy=_Noop,
        symbols="RB2401",
        config=BacktestConfig(
            strategy_config=StrategyConfig(initial_cash=100_000.0),
            instruments_config=[
                InstrumentConfig(
                    symbol="RB2401", asset_type="FUTURES", margin_ratio=0.1
                )
            ],
        ),
        lot_size=100,
        market_rules=MarketRulesConfig(rule_tables=(_StubFuturesTable(),)),
    )
    assert _lot_audit(result, "RB2401") == (5.0, "rule_table")


def test_runtime_lot_size_fallback_source_is_explicit_default() -> None:
    """无预设/模板时运行级 lot_size 以显式默认身份生效."""
    result = _run(
        data=_bars((10.0, 10.0)),
        strategy=_Noop,
        config=BacktestConfig(
            strategy_config=StrategyConfig(initial_cash=100_000.0),
            instruments_config=[InstrumentConfig(symbol=SYMBOL, asset_type="STOCK")],
        ),
        lot_size=100,
    )
    assert _lot_audit(result, SYMBOL) == (100.0, "explicit_default")


def test_explicit_instrument_lot_size_overrides_template() -> None:
    """显式 InstrumentConfig.lot_size 仍压过期货模板."""
    result = _run(
        data=_bars((10.0, 10.0), symbol="RB2401"),
        strategy=_Noop,
        symbols="RB2401",
        config=BacktestConfig(
            strategy_config=StrategyConfig(initial_cash=100_000.0),
            instruments_config=[
                InstrumentConfig(
                    symbol="RB2401",
                    asset_type="FUTURES",
                    margin_ratio=0.1,
                    lot_size=200,
                )
            ],
        ),
        lot_size=100,
        market_rules=MarketRulesConfig(rule_tables=(_StubFuturesTable(),)),
    )
    assert _lot_audit(result, "RB2401") == (200.0, "instrument_config")


def test_preset_lot_size_beats_runtime_fallback() -> None:
    """预设 lot_size 仍压过运行级 lot_size 回退."""
    result = _run(
        data=_bars((10.0, 10.0)),
        strategy=_Noop,
        config=BacktestConfig(
            strategy_config=StrategyConfig(initial_cash=100_000.0),
            instruments_config=[
                InstrumentConfig(symbol=SYMBOL, asset_type="CONVERTIBLE_BOND")
            ],
        ),
        lot_size=100,
    )
    assert _lot_audit(result, SYMBOL) == (10.0, "preset")


def test_run_from_checkpoint_rejects_board_rules(tmp_path: Any) -> None:
    """run_from_checkpoint 传 board_rules 抛 TypeError 并提示 market_rules."""
    from akquant import run_from_checkpoint

    with pytest.raises(TypeError, match="MarketRulesConfig"):
        run_from_checkpoint(
            checkpoint_path=str(tmp_path / "missing.pkl"),
            board_rules=object(),
        )
