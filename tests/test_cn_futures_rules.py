from dataclasses import FrozenInstanceError
from typing import Any

import pandas as pd
import pytest
from akquant import (
    BacktestConfig,
    Bar,
    CNFuturesRules,
    CurrentClose,
    FuturesFeeRule,
    FuturesInstrumentTemplate,
    FuturesValidationRule,
    InstrumentConfig,
    MarketRulesConfig,
    Strategy,
    StrategyConfig,
    run_backtest,
)


def test_template_longest_prefix_merges_fee_and_validation() -> None:
    """模板取最长前缀，并合并费率与校验规则."""
    rules = CNFuturesRules(
        instrument_templates_by_symbol_prefix=(
            FuturesInstrumentTemplate(symbol_prefix="r", multiplier=5.0),
            FuturesInstrumentTemplate(
                symbol_prefix="rb", multiplier=10.0, tick_size=1.0
            ),
        ),
        fee_by_symbol_prefix=(
            FuturesFeeRule(symbol_prefix="RB", commission_rate=0.0005),
        ),
        validation_by_symbol_prefix=(
            FuturesValidationRule(symbol_prefix="RB", enforce_lot_size=False),
        ),
    )
    merged = rules.match_template("RB2401")
    assert merged is not None
    assert merged.symbol_prefix == "RB"
    assert merged.multiplier == 10.0
    assert merged.tick_size == 1.0
    assert merged.commission_rate == 0.0005
    assert merged.enforce_tick_size is None
    assert merged.enforce_lot_size is False
    assert rules.fee_rules_by_prefix() == {"R": 0.0, "RB": 0.0005} or (
        rules.fee_rules_by_prefix()["RB"] == 0.0005
    )
    assert rules.match_template("CU2401") is None


def test_duplicate_prefix_rejected() -> None:
    """重复前缀、空校验规则、非正乘数与不可变实例都应报错."""
    with pytest.raises(ValueError, match="duplicates symbol_prefix"):
        CNFuturesRules(
            fee_by_symbol_prefix=(
                FuturesFeeRule(symbol_prefix="RB", commission_rate=0.0001),
                FuturesFeeRule(symbol_prefix="rb", commission_rate=0.0002),
            )
        )
    with pytest.raises(
        ValueError, match="must set enforce_tick_size or enforce_lot_size"
    ):
        FuturesValidationRule(symbol_prefix="RB")
    with pytest.raises(ValueError, match="multiplier must be > 0"):
        FuturesInstrumentTemplate(symbol_prefix="RB", multiplier=0.0)
    with pytest.raises(FrozenInstanceError):
        FuturesFeeRule(symbol_prefix="RB", commission_rate=0.1).commission_rate = 0.2  # type: ignore[misc]


def test_policy_roundtrip_preserves_rule_tables() -> None:
    """policy_dict 往返后仍能还原 CNFuturesRules."""
    rules = MarketRulesConfig(
        rule_tables=(
            CNFuturesRules(
                instrument_templates_by_symbol_prefix=(
                    FuturesInstrumentTemplate(symbol_prefix="RB", multiplier=10.0),
                ),
                fee_by_symbol_prefix=(
                    FuturesFeeRule(symbol_prefix="RB", commission_rate=0.0005),
                ),
            ),
        )
    )
    restored = MarketRulesConfig.from_policy_dict(rules.policy_dict())
    assert len(restored.rule_tables) == 1
    table = restored.rule_tables[0]
    assert isinstance(table, CNFuturesRules)
    merged = table.match_template("RB2401")
    assert merged is not None
    assert merged.multiplier == 10.0
    assert table.fee_rules_by_prefix() == {"RB": 0.0005}


def test_rule_table_from_dict_rejects_unknown_type() -> None:
    """未知规则表类型报 ValueError，非映射报 TypeError."""
    from akquant.rules.tables import rule_table_from_dict

    with pytest.raises(ValueError, match="Unknown rule table type"):
        rule_table_from_dict({"type": "nope"})
    with pytest.raises(TypeError, match="mapping"):
        rule_table_from_dict(["cn_stock"])  # type: ignore[arg-type]


def _futures_bars(price: float = 4000.0) -> pd.DataFrame:
    ts = pd.date_range("2024-01-02 10:00", periods=3, freq="1min", tz="Asia/Shanghai")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": price,
            "high": price,
            "low": price,
            "close": price,
            "volume": 100000,
            "symbol": "RB2401",
        }
    )


class _BuyFuture(Strategy):
    def on_bar(self, bar: Bar) -> None:
        if self._bar_count == 1:
            self.buy(bar.symbol, 1)


def _run_futures(
    market_rules: MarketRulesConfig,
    instruments_config: list[InstrumentConfig],
    **strategy_kwargs: Any,
) -> Any:
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=10_000_000.0, **strategy_kwargs),
        instruments_config=instruments_config,
        market_rules=market_rules,
    )
    return run_backtest(
        data=_futures_bars(),
        strategy=_BuyFuture,
        config=config,
        fill_policy=CurrentClose(),
        show_progress=False,
    )


def _filled_fee(result: Any) -> float:
    orders = result.orders_df
    filled = orders[orders["filled_quantity"] > 0]
    return float(filled["commission"].iloc[0])


def test_engine_applies_template_and_prefix_fee() -> None:
    """引擎应用模板乘数/最小变动价位与前缀费率."""
    rules = MarketRulesConfig(
        rule_tables=(
            CNFuturesRules(
                instrument_templates_by_symbol_prefix=(
                    FuturesInstrumentTemplate(
                        symbol_prefix="RB", multiplier=10.0, tick_size=1.0, lot_size=1
                    ),
                ),
                fee_by_symbol_prefix=(
                    FuturesFeeRule(symbol_prefix="RB", commission_rate=0.0005),
                ),
            ),
        )
    )
    conf = InstrumentConfig(
        symbol="RB2401",
        asset_type="FUTURES",
        margin_ratio=0.1,
        lot_size=1,
    )
    result = _run_futures(rules, [conf], commission_rate=0.001)
    # 成交额 4000 × 1 × 10 = 40000; 前缀费率 0.0005 → 20
    assert _filled_fee(result) == pytest.approx(20.0)
    spec = result.resolved_config["instrument_rules"]["instruments"]["RB2401"]
    assert spec["contract"]["multiplier"] == 10.0
    assert spec["contract"]["tick_size"] == 1.0
    assert spec["sources"]["commission_rate"] == "rule_table"


def test_explicit_instrument_config_beats_template() -> None:
    """品种显式配置压过模板与全局费率."""
    rules = MarketRulesConfig(
        rule_tables=(
            CNFuturesRules(
                instrument_templates_by_symbol_prefix=(
                    FuturesInstrumentTemplate(symbol_prefix="RB", multiplier=10.0),
                ),
            ),
        )
    )
    conf = InstrumentConfig(
        symbol="RB2401",
        asset_type="FUTURES",
        multiplier=1.0,
        margin_ratio=0.1,
        lot_size=1,
        commission_rate=0.0002,
    )
    result = _run_futures(rules, [conf], commission_rate=0.001)
    # 显式 multiplier=1.0 压过模板 10.0；按品种覆盖 0.0002 压过全局 0.001:
    # 4000 × 1 × 1 × 0.0002 = 0.8
    assert _filled_fee(result) == pytest.approx(0.8)
    spec = result.resolved_config["instrument_rules"]["instruments"]["RB2401"]
    assert spec["contract"]["multiplier"] == 1.0
    assert spec["sources"]["multiplier"] == "instrument_config"
    assert spec["sources"]["commission_rate"] == "instrument_config"


def test_removed_china_futures_kwarg_raises_type_error() -> None:
    """旧 china_futures 入参在入口报 TypeError 并提示 CNFuturesRules."""
    with pytest.raises(TypeError, match="CNFuturesRules"):
        run_backtest(
            data=_futures_bars(),
            strategy=_BuyFuture,
            config=BacktestConfig(
                strategy_config=StrategyConfig(initial_cash=10_000_000.0)
            ),
            china_futures=object(),
            show_progress=False,
        )
    with pytest.raises(TypeError, match="CNFuturesRules"):
        BacktestConfig(
            strategy_config=StrategyConfig(),
            china_futures=object(),  # type: ignore[call-arg]
        )
