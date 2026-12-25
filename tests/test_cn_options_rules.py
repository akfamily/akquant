from dataclasses import FrozenInstanceError

import pandas as pd
import pytest
from akquant import (
    BacktestConfig,
    Bar,
    CNOptionsRules,
    CurrentClose,
    InstrumentConfig,
    MarketRulesConfig,
    OptionsFeeRule,
    Strategy,
    StrategyConfig,
    run_backtest,
)


def _bars(symbol: str, price: float, n: int = 4) -> pd.DataFrame:
    ts = pd.date_range("2024-01-02 10:00", periods=n, freq="1min", tz="Asia/Shanghai")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": price,
            "high": price,
            "low": price,
            "close": price,
            "volume": 1000,
            "symbol": symbol,
        }
    )


class _SellOpenOnce(Strategy):
    def on_bar(self, bar: Bar) -> None:
        if bar.symbol == "OPT" and self._bar_count == 1:
            self.sell(symbol="OPT", quantity=3)


def _option_conf() -> InstrumentConfig:
    return InstrumentConfig(
        symbol="OPT",
        asset_type="OPTION",
        option_type="CALL",
        strike_price=2.0,
        expiry_date=20991231,
        underlying_symbol="UL",
        multiplier=10000.0,
        tick_size=0.0001,
        lot_size=1,
    )


def _fee(rules: MarketRulesConfig) -> float:
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=10_000_000.0),
        instruments_config=[
            _option_conf(),
            InstrumentConfig(symbol="UL", asset_type="FUND"),
        ],
        market_rules=rules,
    )
    result = run_backtest(
        data={"OPT": _bars("OPT", 0.1), "UL": _bars("UL", 2.0)},
        strategy=_SellOpenOnce,
        config=config,
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    orders = result.orders_df
    filled = orders[orders["filled_quantity"] > 0]
    return float(filled["commission"].iloc[0])


def test_default_option_fees_without_table() -> None:
    """不配置规则表时默认按张计费: 卖开 3 张只收佣金 3 × 5 = 15."""
    assert _fee(MarketRulesConfig()) == pytest.approx(15.0)


def test_options_rules_global_and_prefix_fee() -> None:
    """CNOptionsRules 全局费率与按品种前缀费率都下发到引擎."""
    rules = MarketRulesConfig(
        rule_tables=(
            CNOptionsRules(
                commission_per_contract=2.0,
                exchange_fee_per_contract=1.0,
                clearing_fee_per_contract=0.5,
                sell_open_exempt=False,
            ),
        )
    )
    # 不豁免: 3 × (2 + 1.0 + 0.5) = 10.5
    assert _fee(rules) == pytest.approx(10.5)
    prefix_rules = MarketRulesConfig(
        rule_tables=(
            CNOptionsRules(
                commission_per_contract=5.0,
                fee_by_symbol_prefix=(
                    OptionsFeeRule(
                        symbol_prefix="OPT",
                        commission_per_contract=1.0,
                        exchange_fee_per_contract=0.0,
                        clearing_fee_per_contract=0.0,
                    ),
                ),
            ),
        )
    )
    # 卖开 3 张: 前缀规则 3 × 1.0 = 3.0
    assert _fee(prefix_rules) == pytest.approx(3.0)


def test_options_rules_validation_and_roundtrip() -> None:
    """非负校验、前缀去重、不可变与 policy_dict 往返."""
    with pytest.raises(ValueError, match="exchange_fee_per_contract must be >= 0"):
        CNOptionsRules(exchange_fee_per_contract=-1.0)
    with pytest.raises(ValueError, match="duplicates symbol_prefix"):
        CNOptionsRules(
            fee_by_symbol_prefix=(
                OptionsFeeRule(symbol_prefix="OPT", commission_per_contract=1.0),
                OptionsFeeRule(symbol_prefix="opt", commission_per_contract=2.0),
            )
        )
    fee_rule = OptionsFeeRule(symbol_prefix="OPT", commission_per_contract=1.0)
    with pytest.raises(FrozenInstanceError):
        fee_rule.commission_per_contract = 2.0  # type: ignore[misc]
    rules = MarketRulesConfig(
        rule_tables=(
            CNOptionsRules(
                commission_per_contract=1.0,
                fee_by_symbol_prefix=(
                    OptionsFeeRule(symbol_prefix="OPT", commission_per_contract=2.0),
                ),
            ),
        )
    )
    restored = MarketRulesConfig.from_policy_dict(rules.policy_dict())
    table = restored.rule_tables[0]
    assert isinstance(table, CNOptionsRules)
    assert table.commission_per_contract == 1.0
    assert table.fee_by_symbol_prefix[0].commission_per_contract == 2.0


def test_removed_china_options_kwarg_raises_type_error() -> None:
    """BacktestConfig.china_options 已删除, 入口抛 TypeError 并提示 CNOptionsRules."""
    with pytest.raises(TypeError, match="CNOptionsRules"):
        BacktestConfig(
            strategy_config=StrategyConfig(),
            china_options=object(),  # type: ignore[call-arg]
        )


def test_parse_option_helpers_strip_whitespace() -> None:
    """模块级期权参数解析函数接受带空白的 CALL/PUT 与建仓/结算模式字符串."""
    import akquant
    from akquant.backtest.engine import (
        _parse_option_margin_model,
        _parse_option_type,
        _parse_settlement_type,
    )

    assert _parse_option_type(" call ") == akquant.OptionType.Call
    assert _parse_option_type("PUT") == akquant.OptionType.Put
    assert _parse_option_margin_model(" ratio ") == akquant.OptionMarginModel.Ratio
    assert _parse_settlement_type(" cash ") == (
        akquant.SettlementType.Cash,
        "CASH",
    )
    with pytest.raises(ValueError, match="option_type"):
        _parse_option_type("straddle")


def test_options_rules_coerces_prefix_list_and_normalizes_prefix() -> None:
    """前缀规整大小写/空白, 列表转为不可变 tuple 并校验元素类型."""
    rule = OptionsFeeRule(symbol_prefix="  rb ", commission_per_contract=1.0)
    assert rule.symbol_prefix == "RB"
    rules = CNOptionsRules(fee_by_symbol_prefix=[rule])  # type: ignore[arg-type]
    assert isinstance(rules.fee_by_symbol_prefix, tuple)
    assert rules == CNOptionsRules(fee_by_symbol_prefix=(rule,))
    with pytest.raises(TypeError, match="must be OptionsFeeRule"):
        CNOptionsRules(fee_by_symbol_prefix=(object(),))  # type: ignore[arg-type]
