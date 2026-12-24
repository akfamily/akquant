"""品种级 T+1/T+0 规则: 解析优先级、市场解耦、快照、拒单原因与续跑."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List

import akquant
import pandas as pd
import pytest
from akquant import (
    BacktestConfig,
    Bar,
    CurrentClose,
    Instrument,
    InstrumentConfig,
    Strategy,
    StrategyConfig,
    run_backtest,
    run_from_checkpoint,
    save_checkpoint,
)
from akquant.akquant import AssetType, ExecutionMode
from akquant.live._runner import _instruments_to_snapshots

SYMBOLS = ["AAA", "BBB"]


def _daily_frame(symbol: str, days: List[str]) -> pd.DataFrame:
    """每个交易日 10:00、14:00 各一根 bar, 价格恒为 10."""
    stamps = [
        pd.Timestamp(f"{day} {hour}:00", tz="Asia/Shanghai")
        for day in days
        for hour in ("10", "14")
    ]
    return pd.DataFrame(
        {
            "timestamp": stamps,
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": 1_000_000.0,
            "symbol": symbol,
        }
    )


def _bar_time(bar: Bar) -> pd.Timestamp:
    """把 bar 的纳秒时间戳转成上海时区时间."""
    return pd.Timestamp(bar.timestamp, unit="ns", tz="Asia/Shanghai")


class _BuyThenSellSameDay(Strategy):
    """10:00 买两个标的, 同日 14:00 卖出; 记录快照."""

    def __init__(self) -> None:
        super().__init__()
        self.snapshots: Dict[str, int] = {}

    def on_bar(self, bar: Bar) -> None:
        if not self.snapshots:
            for sym in SYMBOLS:
                self.snapshots[sym] = int(self.get_instrument(sym).sellable_after_days)
        ts = _bar_time(bar)
        if bar.symbol != SYMBOLS[0]:
            return
        if ts.hour == 10:
            for sym in SYMBOLS:
                self.buy(sym, 100)
        elif ts.hour == 14:
            for sym in SYMBOLS:
                self.sell(sym, 100)


def _mixed_config() -> BacktestConfig:
    return BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=1_000_000.0),
        instruments_config=[
            InstrumentConfig(symbol="AAA", sellable_after_days=1),
            InstrumentConfig(symbol="BBB", sellable_after_days=0),
        ],
    )


def _run_mixed(**kwargs: Any) -> Any:
    return run_backtest(
        data={sym: _daily_frame(sym, ["2025-01-02"]) for sym in SYMBOLS},
        strategy=_BuyThenSellSameDay,
        config=_mixed_config(),
        fill_policy=CurrentClose(),
        show_progress=False,
        **kwargs,
    )


def _status_by_symbol(result: Any) -> Dict[str, List[str]]:
    orders = result.orders_df
    return {sym: orders[orders["symbol"] == sym]["status"].tolist() for sym in SYMBOLS}


def test_validate_sellable_after_days_asset_types() -> None:
    """只有 STOCK/FUND 支持 T+1; 期货/期权设 1 直接报错, 设 0 允许."""
    with pytest.raises(ValueError, match="only supported for STOCK/FUND"):
        InstrumentConfig(symbol="RB2401", asset_type="FUTURES", sellable_after_days=1)
    with pytest.raises(ValueError, match="only supported for STOCK/FUND"):
        InstrumentConfig(symbol="OPT", asset_type="OPTION", sellable_after_days=1)
    assert (
        InstrumentConfig(
            symbol="RB2401", asset_type="FUTURES", sellable_after_days=0
        ).sellable_after_days
        == 0
    )
    with pytest.raises(ValueError, match="sellable_after_days"):
        InstrumentConfig(symbol="X", sellable_after_days=-1)
    with pytest.raises(ValueError, match="sellable_after_days"):
        InstrumentConfig(symbol="X", sellable_after_days=True)


@pytest.mark.parametrize("default_days", [0, 1])
def test_mixed_instruments_override_default_rule(default_days: int) -> None:
    """显式品种规则优先于运行级默认; 同一次回测可混合 T+1 与 T+0."""
    result = _run_mixed(default_sellable_after_days=default_days)
    statuses = _status_by_symbol(result)
    assert statuses["AAA"] == ["filled", "rejected"]
    assert statuses["BBB"] == ["filled", "filled"]
    reject_reason = result.orders_df[
        (result.orders_df["symbol"] == "AAA")
        & (result.orders_df["status"] == "rejected")
    ]["reject_reason"].iloc[0]
    assert "Insufficient available position" in reject_reason
    assert "T+1" in reject_reason

    rules = result.resolved_config["instrument_rules"]["instruments"]
    assert rules["AAA"]["trading"]["sellable_after_days"] == 1
    assert rules["AAA"]["sources"]["sellable_after_days"] == "instrument_config"
    assert rules["BBB"]["trading"]["sellable_after_days"] == 0
    assert rules["BBB"]["sources"]["sellable_after_days"] == "instrument_config"


def test_snapshot_exposes_resolved_sellable_after_days() -> None:
    """策略侧快照能读到解析后的每品种规则."""
    result = _run_mixed(default_sellable_after_days=0)
    strategy = result.strategy
    assert strategy is not None
    assert strategy.snapshots == {"AAA": 1, "BBB": 0}


def test_asset_class_default_overridden_per_instrument() -> None:
    """未显式配置的 A 股按资产类别默认 T+1, 显式配置的品种优先."""
    result = run_backtest(
        data={sym: _daily_frame(sym, ["2025-01-02"]) for sym in SYMBOLS},
        strategy=_BuyThenSellSameDay,
        config=BacktestConfig(
            strategy_config=StrategyConfig(initial_cash=1_000_000.0),
            instruments_config=[
                InstrumentConfig(symbol="AAA"),
                InstrumentConfig(symbol="BBB", sellable_after_days=0),
            ],
        ),
        broker_profile="cn_stock_standard",
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    statuses = _status_by_symbol(result)
    assert statuses["AAA"] == ["filled", "rejected"]
    assert statuses["BBB"] == ["filled", "filled"]
    resolved_config = result.resolved_config
    assert resolved_config is not None
    rules = resolved_config["instrument_rules"]["instruments"]
    assert rules["AAA"]["trading"]["sellable_after_days"] == 1
    assert rules["AAA"]["identity"]["market"] == "CN"
    assert rules["AAA"]["sources"]["market"] == "timezone_fallback"
    assert rules["AAA"]["sources"]["sellable_after_days"] == "timezone_fallback"
    assert rules["BBB"]["sources"]["sellable_after_days"] == "instrument_config"


def test_explicit_default_rule_overrides_asset_class_default() -> None:
    """显式 default_sellable_after_days=0 覆盖资产类别默认, 未配置品种走 T+0."""
    result = run_backtest(
        data={sym: _daily_frame(sym, ["2025-01-02"]) for sym in SYMBOLS},
        strategy=_BuyThenSellSameDay,
        config=BacktestConfig(
            strategy_config=StrategyConfig(initial_cash=1_000_000.0),
            instruments_config=[
                InstrumentConfig(symbol="AAA"),
                InstrumentConfig(symbol="BBB"),
            ],
        ),
        broker_profile="cn_stock_standard",
        default_sellable_after_days=0,
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    statuses = _status_by_symbol(result)
    assert statuses["AAA"] == ["filled", "filled"]
    assert statuses["BBB"] == ["filled", "filled"]
    resolved_config = result.resolved_config
    assert resolved_config is not None
    rules = resolved_config["instrument_rules"]
    assert rules["default_sellable_after_days"] == 0
    assert rules["default_source"] == "explicit_default"
    assert (
        rules["instruments"]["AAA"]["sources"]["sellable_after_days"]
        == "explicit_default"
    )


def test_asset_class_defaults_by_market_and_asset_type() -> None:
    """中国时区 STOCK/FUND 默认 T+1; 期货/期权与非中国时区默认 T+0."""
    from akquant.trading_rules import asset_class_default_sellable_after_days

    assert asset_class_default_sellable_after_days("STOCK", "Asia/Shanghai") == 1
    assert asset_class_default_sellable_after_days("FUND", "Asia/Shanghai") == 1
    assert asset_class_default_sellable_after_days("FUTURES", "Asia/Shanghai") == 0
    assert asset_class_default_sellable_after_days("OPTION", "Asia/Shanghai") == 0
    assert asset_class_default_sellable_after_days("STOCK", "America/New_York") == 0
    assert asset_class_default_sellable_after_days("FUND", "Asia/Hong_Kong") == 0


@pytest.mark.parametrize("bad_value", [True, 2, -1, "1"])
def test_invalid_default_sellable_after_days_rejected(bad_value: Any) -> None:
    """运行级默认值只接受 int 0/1, bool 与其他值直接报错."""
    with pytest.raises(ValueError, match="default_sellable_after_days"):
        _run_mixed(default_sellable_after_days=bad_value)


class _SimpleMarketStrategy(Strategy):
    """SimpleMarket 下同日买卖, 次日再卖 T+1 标的."""

    def on_bar(self, bar: Bar) -> None:
        if bar.symbol != "T0":
            return
        ts = _bar_time(bar)
        day = ts.strftime("%Y-%m-%d")
        if day == "2025-01-02" and ts.hour == 10:
            self.buy("T1", 100)
            self.buy("T0", 100)
        elif day == "2025-01-02" and ts.hour == 14:
            self.sell("T1", 100)
            self.sell("T0", 100)
        elif day == "2025-01-03" and ts.hour == 10:
            self.sell("T1", 100)


def _simple_market_bars() -> List[Bar]:
    stamps = [
        pd.Timestamp("2025-01-02 10:00", tz="Asia/Shanghai"),
        pd.Timestamp("2025-01-02 14:00", tz="Asia/Shanghai"),
        pd.Timestamp("2025-01-03 10:00", tz="Asia/Shanghai"),
    ]
    bars: List[Bar] = []
    for sym in ("T1", "T0"):
        for ts in stamps:
            bars.append(
                Bar(
                    timestamp=int(ts.value),
                    open=10.0,
                    high=10.0,
                    low=10.0,
                    close=10.0,
                    volume=1_000_000.0,
                    symbol=sym,
                )
            )
    bars.sort(key=lambda b: (b.timestamp, b.symbol))
    return bars


def test_simple_market_honors_per_instrument_t_plus_one() -> None:
    """SimpleMarket 与 ChinaMarket 共用结算规则: T+1 冻结, T+0 立即可卖."""
    engine = akquant.Engine()
    engine.use_simple_market(0.0)
    engine.configure_sessions(sessions={"default": "ALWAYS_OPEN"})
    engine.set_fill_mode(ExecutionMode.CurrentClose, "same_cycle")
    engine.set_cash(100_000.0)
    engine.set_stock_fee_rules(0.0, 0.0, 0.0, 0.0)
    for sym, sellable in (("T1", 1), ("T0", 0)):
        engine.add_instrument(
            Instrument(
                symbol=sym,
                asset_type=AssetType.Stock,
                multiplier=1.0,
                margin_ratio=1.0,
                tick_size=0.01,
                lot_size=1.0,
                sellable_after_days=sellable,
            )
        )
    engine.add_bars(_simple_market_bars())
    engine.run(_SimpleMarketStrategy(), show_progress=False)
    result = engine.get_results()
    orders = result.orders_df
    t1_statuses = orders[orders["symbol"] == "T1"]["status"].tolist()
    t0_statuses = orders[orders["symbol"] == "T0"]["status"].tolist()
    assert t0_statuses == ["filled", "filled"]
    assert t1_statuses == ["filled", "rejected", "filled"]
    reject_reason = orders[
        (orders["symbol"] == "T1") & (orders["status"] == "rejected")
    ]["reject_reason"].iloc[0]
    assert "T+1" in reject_reason


class _BuyOnSecondDay(Strategy):
    """续跑段 2025-01-03 10:00 买入, 同日 14:00 卖出, 验证续跑沿用品种规则."""

    def on_bar(self, bar: Bar) -> None:
        if bar.symbol != SYMBOLS[0]:
            return
        ts = _bar_time(bar)
        if ts.strftime("%Y-%m-%d") != "2025-01-03":
            return
        if ts.hour == 10:
            for sym in SYMBOLS:
                self.buy(sym, 100)
        elif ts.hour == 14:
            for sym in SYMBOLS:
                self.sell(sym, 100)


def test_checkpoint_persists_resolved_per_instrument_rules(tmp_path: Path) -> None:
    """续跑不重传 config/instruments, 仍按存档里的每品种规则执行."""
    part1 = run_backtest(
        data={sym: _daily_frame(sym, ["2025-01-02"]) for sym in SYMBOLS},
        strategy=_BuyOnSecondDay,
        config=_mixed_config(),
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    ckpt = tmp_path / "mixed.pkl"
    assert part1.engine is not None
    save_checkpoint(part1.engine, part1.strategy, str(ckpt), config=part1)
    part2 = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data={sym: _daily_frame(sym, ["2025-01-03"]) for sym in SYMBOLS},
        symbols=SYMBOLS,
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    statuses = _status_by_symbol(part2)
    assert statuses["AAA"] == ["filled", "rejected"]
    assert statuses["BBB"] == ["filled", "filled"]
    resolved_config = part2.resolved_config
    assert resolved_config is not None
    rules = resolved_config["instrument_rules"]["instruments"]
    assert rules["AAA"]["trading"]["sellable_after_days"] == 1
    assert rules["BBB"]["trading"]["sellable_after_days"] == 0
    strategy = part2.strategy
    assert strategy is not None
    assert strategy.get_instrument("AAA").sellable_after_days == 1
    assert strategy.get_instrument("BBB").sellable_after_days == 0


def test_live_instrument_snapshots_expose_sellable_after_days() -> None:
    """实盘标的快照同样带 sellable_after_days."""
    insts = [
        Instrument(
            symbol="L1",
            asset_type=AssetType.Stock,
            multiplier=1.0,
            margin_ratio=1.0,
            tick_size=0.01,
            lot_size=100.0,
            sellable_after_days=1,
        ),
        Instrument(
            symbol="L0",
            asset_type=AssetType.Stock,
            multiplier=1.0,
            margin_ratio=1.0,
            tick_size=0.01,
            lot_size=100.0,
            sellable_after_days=0,
        ),
    ]
    snapshots = _instruments_to_snapshots(insts)
    assert snapshots["L1"].sellable_after_days == 1
    assert snapshots["L0"].sellable_after_days == 0


def test_market_defaults_matrix() -> None:
    """CN 的 STOCK/FUND 默认 T+1; HK/US/OTHER 与期货/期权默认 T+0."""
    from akquant.trading_rules import market_default_sellable_after_days

    assert market_default_sellable_after_days("STOCK", "CN") == 1
    assert market_default_sellable_after_days("FUND", "CN") == 1
    assert market_default_sellable_after_days("FUTURES", "CN") == 0
    assert market_default_sellable_after_days("OPTION", "CN") == 0
    assert market_default_sellable_after_days("STOCK", "HK") == 0
    assert market_default_sellable_after_days("STOCK", "US") == 0
    assert market_default_sellable_after_days("FUND", "US") == 0
    assert market_default_sellable_after_days("STOCK", "OTHER") == 0


def test_market_resolution_priority() -> None:
    """显式 market > 代码后缀 > 时区兜底."""
    from akquant.trading_rules import resolve_market

    assert resolve_market("US", "600000.SH", "Asia/Shanghai") == (
        "US",
        "explicit_market",
    )
    assert resolve_market(None, "00700.HK", "Asia/Shanghai") == (
        "HK",
        "symbol_suffix",
    )
    assert resolve_market(None, "600000.SH", "America/New_York") == (
        "CN",
        "symbol_suffix",
    )
    assert resolve_market(None, "AAPL", "America/New_York") == (
        "OTHER",
        "timezone_fallback",
    )
    assert resolve_market(None, "600000", "Asia/Shanghai") == (
        "CN",
        "timezone_fallback",
    )


def test_invalid_market_rejected() -> None:
    """Market 只接受 CN/HK/US/OTHER."""
    with pytest.raises(ValueError, match="Unsupported market"):
        InstrumentConfig(symbol="X", market="JP")
    with pytest.raises(ValueError, match="unsupported market"):
        Instrument("X", AssetType.Stock, market="JP")


def test_resolved_rule_records_market_and_source() -> None:
    """resolved_config 记录 market 与 market_source 便于审计."""
    result = run_backtest(
        data={"AAPL": _daily_frame("AAPL", ["2025-01-02"])},
        strategy=Strategy,
        config=BacktestConfig(
            strategy_config=StrategyConfig(initial_cash=1_000_000.0),
            instruments_config=[
                InstrumentConfig(symbol="AAPL", asset_type="STOCK", market="US")
            ],
        ),
        timezone="Asia/Shanghai",
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    assert result.resolved_config is not None
    rules = result.resolved_config["instrument_rules"]["instruments"]
    assert rules["AAPL"]["identity"]["market"] == "US"
    assert rules["AAPL"]["sources"]["market"] == "explicit_market"
    assert rules["AAPL"]["trading"]["sellable_after_days"] == 0
    assert rules["AAPL"]["sources"]["sellable_after_days"] == "market_default"


def test_symbol_suffix_infers_market() -> None:
    """代码后缀能推断市场: .SH/.SZ/.BJ -> CN, .HK -> HK."""
    symbols = ["600000.SH", "000001.SZ", "830001.BJ", "00700.HK"]
    result = run_backtest(
        data={sym: _daily_frame(sym, ["2025-01-02"]) for sym in symbols},
        strategy=Strategy,
        timezone="Asia/Shanghai",
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    assert result.resolved_config is not None
    rules = result.resolved_config["instrument_rules"]["instruments"]
    for sym in ("600000.SH", "000001.SZ", "830001.BJ"):
        assert rules[sym]["identity"]["market"] == "CN"
        assert rules[sym]["sources"]["market"] == "symbol_suffix"
        assert rules[sym]["trading"]["sellable_after_days"] == 1
    assert rules["00700.HK"]["identity"]["market"] == "HK"
    assert rules["00700.HK"]["sources"]["market"] == "symbol_suffix"
    assert rules["00700.HK"]["trading"]["sellable_after_days"] == 0


def test_prebuilt_instrument_unset_resolves_by_market() -> None:
    """预构建 Instrument 未传 sellable_after_days 时按 market/timezone 解析."""
    inst_us = Instrument("AAPL", AssetType.Stock)
    assert inst_us.sellable_after_days is None
    assert inst_us.sellable_after_days_explicit is False

    result_us = run_backtest(
        data={"AAPL": _daily_frame("AAPL", ["2025-01-02"])},
        strategy=Strategy,
        instruments=[inst_us],
        timezone="America/New_York",
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    assert result_us.resolved_config is not None
    rules_us = result_us.resolved_config["instrument_rules"]["instruments"]
    assert rules_us["AAPL"]["trading"]["sellable_after_days"] == 0
    assert rules_us["AAPL"]["sources"]["sellable_after_days"] == "timezone_fallback"

    result_cn = run_backtest(
        data={"600000.SH": _daily_frame("600000.SH", ["2025-01-02"])},
        strategy=Strategy,
        instruments=[Instrument("600000.SH", AssetType.Stock)],
        timezone="Asia/Shanghai",
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    assert result_cn.resolved_config is not None
    rules_cn = result_cn.resolved_config["instrument_rules"]["instruments"]
    assert rules_cn["600000.SH"]["trading"]["sellable_after_days"] == 1
    assert rules_cn["600000.SH"]["identity"]["market"] == "CN"
    assert rules_cn["600000.SH"]["sources"]["sellable_after_days"] == "market_default"


def test_prebuilt_instrument_explicit_value_preserved() -> None:
    """预构建 Instrument 显式传 0/1 时优先于市场默认."""
    result = run_backtest(
        data={"600000.SH": _daily_frame("600000.SH", ["2025-01-02"])},
        strategy=Strategy,
        instruments=[Instrument("600000.SH", AssetType.Stock, sellable_after_days=0)],
        timezone="Asia/Shanghai",
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    assert result.resolved_config is not None
    rules = result.resolved_config["instrument_rules"]["instruments"]
    assert rules["600000.SH"]["trading"]["sellable_after_days"] == 0
    assert rules["600000.SH"]["sources"]["sellable_after_days"] == "instrument_object"


def test_fund_presets_default_trading_rules() -> None:
    """基金子类预设: 股票 ETF T+1; 债券/黄金/跨境/货币 ETF 与可转债 T+0."""
    cases = {
        "STOCK_ETF": 1,
        "BOND_ETF": 0,
        "GOLD_ETF": 0,
        "CROSS_BORDER_ETF": 0,
        "MONEY_ETF": 0,
        "CONVERTIBLE_BOND": 0,
    }
    from akquant.rules import resolve_instrument_config

    for preset, expected in cases.items():
        conf = InstrumentConfig(symbol="X", asset_type=preset)  # type: ignore[arg-type]
        spec = resolve_instrument_config(conf)
        assert spec.identity.asset_type == "FUND"
        assert spec.trading.sellable_after_days == expected


def test_direct_engine_unset_instrument_defaults_t0() -> None:
    """底层 Engine 直接加入未设置规则的 Instrument 时按 T+0 处理."""
    engine = akquant.Engine()
    engine.use_simple_market(0.0)
    engine.configure_sessions(sessions={"default": "ALWAYS_OPEN"})
    engine.set_fill_mode(ExecutionMode.CurrentClose, "same_cycle")
    engine.set_cash(100_000.0)
    engine.set_stock_fee_rules(0.0, 0.0, 0.0, 0.0)
    engine.add_instrument(Instrument("X", AssetType.Stock))
    assert Instrument("X", AssetType.Stock).sellable_after_days is None
    bars = []
    for ts in (
        pd.Timestamp("2025-01-02 10:00", tz="Asia/Shanghai"),
        pd.Timestamp("2025-01-02 14:00", tz="Asia/Shanghai"),
    ):
        bars.append(
            Bar(
                timestamp=int(ts.value),
                open=10.0,
                high=10.0,
                low=10.0,
                close=10.0,
                volume=1_000_000.0,
                symbol="X",
            )
        )
    engine.add_bars(bars)
    engine.run(_BuyThenSellSameDayX(), show_progress=False)
    result = engine.get_results()
    assert result.orders_df["status"].tolist() == ["filled", "filled"]


class _BuyThenSellSameDayX(Strategy):
    """单标的首根买入、次根卖出."""

    def on_bar(self, bar: Bar) -> None:
        if bar.symbol != "X":
            return
        ts = _bar_time(bar)
        if ts.hour == 10:
            self.buy("X", 100)
        elif ts.hour == 14:
            self.sell("X", 100)


def test_checkpoint_resume_unconfigured_instrument_resolves_by_market(
    tmp_path: Path,
) -> None:
    """续跑时未显式配置的新品种按 market/代码后缀解析, 不沿用旧默认."""
    part1 = run_backtest(
        data={"AAA": _daily_frame("AAA", ["2025-01-02"])},
        strategy=Strategy,
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    ckpt = tmp_path / "market_defaults.pkl"
    assert part1.engine is not None
    save_checkpoint(part1.engine, part1.strategy, str(ckpt), config=part1)

    part2 = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data={"000001.SZ": _daily_frame("000001.SZ", ["2025-01-03"])},
        symbols=["000001.SZ"],
        timezone="Asia/Shanghai",
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    assert part2.resolved_config is not None
    rule = part2.resolved_config["instrument_rules"]["instruments"]["000001.SZ"]
    assert rule["identity"]["market"] == "CN"
    assert rule["sources"]["market"] == "symbol_suffix"
    assert rule["trading"]["sellable_after_days"] == 1
    assert rule["sources"]["sellable_after_days"] == "market_default"

    part3 = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data={"AAPL": _daily_frame("AAPL", ["2025-01-03"])},
        symbols=["AAPL"],
        config=BacktestConfig(
            strategy_config=StrategyConfig(),
            instruments_config=[InstrumentConfig(symbol="AAPL", market="US")],
        ),
        timezone="Asia/Shanghai",
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    assert part3.resolved_config is not None
    us_rule = part3.resolved_config["instrument_rules"]["instruments"]["AAPL"]
    assert us_rule["identity"]["market"] == "US"
    assert us_rule["sources"]["market"] == "explicit_market"
    assert us_rule["trading"]["sellable_after_days"] == 0
    assert us_rule["sources"]["sellable_after_days"] == "market_default"


def test_checkpoint_resume_prebuilt_instrument_unset_resolves_by_market(
    tmp_path: Path,
) -> None:
    """续跑传入未设置规则的预构建 Instrument 时按 market 解析并写回."""
    part1 = run_backtest(
        data={"AAA": _daily_frame("AAA", ["2025-01-02"])},
        strategy=Strategy,
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    ckpt = tmp_path / "prebuilt_market.pkl"
    assert part1.engine is not None
    save_checkpoint(part1.engine, part1.strategy, str(ckpt), config=part1)

    prebuilt = Instrument("600000.SH", AssetType.Stock)
    assert prebuilt.sellable_after_days is None
    part2 = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data={"600000.SH": _daily_frame("600000.SH", ["2025-01-03"])},
        symbols=["600000.SH"],
        instruments=[prebuilt],
        timezone="Asia/Shanghai",
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    assert part2.resolved_config is not None
    rule = part2.resolved_config["instrument_rules"]["instruments"]["600000.SH"]
    assert rule["identity"]["market"] == "CN"
    assert rule["sources"]["market"] == "symbol_suffix"
    assert rule["trading"]["sellable_after_days"] == 1
    assert rule["sources"]["sellable_after_days"] == "market_default"
    strategy = part2.strategy
    assert strategy is not None
    assert strategy.get_instrument("600000.SH").sellable_after_days == 1


def test_checkpoint_resume_prebuilt_unset_reuses_persisted_rule(
    tmp_path: Path,
) -> None:
    """续跑传入未设置规则的预构建 Instrument 时沿用存档已解析规则."""
    part1 = run_backtest(
        data={"600000.SH": _daily_frame("600000.SH", ["2025-01-02"])},
        strategy=Strategy,
        config=BacktestConfig(
            strategy_config=StrategyConfig(initial_cash=1_000_000.0),
            instruments_config=[
                InstrumentConfig(symbol="600000.SH", sellable_after_days=0)
            ],
        ),
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    ckpt = tmp_path / "prebuilt_persisted.pkl"
    assert part1.engine is not None
    save_checkpoint(part1.engine, part1.strategy, str(ckpt), config=part1)

    part2 = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data={"600000.SH": _daily_frame("600000.SH", ["2025-01-03"])},
        symbols=["600000.SH"],
        instruments=[Instrument("600000.SH", AssetType.Stock)],
        timezone="Asia/Shanghai",
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    assert part2.resolved_config is not None
    rule = part2.resolved_config["instrument_rules"]["instruments"]["600000.SH"]
    assert rule["trading"]["sellable_after_days"] == 0
    assert rule["sources"]["sellable_after_days"] == "checkpoint"

    part3 = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data={"600000.SH": _daily_frame("600000.SH", ["2025-01-03"])},
        symbols=["600000.SH"],
        instruments=[Instrument("600000.SH", AssetType.Stock, sellable_after_days=1)],
        timezone="Asia/Shanghai",
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    assert part3.resolved_config is not None
    explicit_rule = part3.resolved_config["instrument_rules"]["instruments"][
        "600000.SH"
    ]
    assert explicit_rule["trading"]["sellable_after_days"] == 1
    assert explicit_rule["sources"]["sellable_after_days"] == "instrument_object"


def test_live_snapshots_unset_instrument_resolves_by_market() -> None:
    """实盘快照对未设置规则的预构建 Instrument 按 market/时区解析."""
    snapshots = _instruments_to_snapshots(
        [
            Instrument("600000.SH", AssetType.Stock),
            Instrument("AAPL", AssetType.Stock, market="US"),
            Instrument("XYZ", AssetType.Stock),
        ],
        timezone="Asia/Shanghai",
    )
    assert snapshots["600000.SH"].sellable_after_days == 1
    assert snapshots["AAPL"].sellable_after_days == 0
    assert snapshots["XYZ"].sellable_after_days == 1


def test_run_from_checkpoint_legacy_t_plus_one_argument_is_rejected(
    tmp_path: Path,
) -> None:
    """续跑入口同样拒绝旧 t_plus_one 参数并提示迁移."""
    part1 = run_backtest(
        data={"AAA": _daily_frame("AAA", ["2025-01-02"])},
        strategy=Strategy,
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    ckpt = tmp_path / "legacy_arg.pkl"
    assert part1.engine is not None
    save_checkpoint(part1.engine, part1.strategy, str(ckpt), config=part1)
    with pytest.raises(TypeError, match="default_sellable_after_days"):
        run_from_checkpoint(checkpoint_path=str(ckpt), t_plus_one=False)


def test_checkpoint_ignores_removed_t_plus_one_and_writes_new_config(
    tmp_path: Path,
) -> None:
    """旧存档 t_plus_one 字段不再读取, 续跑结果只写新结构."""
    part1 = run_backtest(
        data={"AAPL": _daily_frame("AAPL", ["2025-01-02"])},
        strategy=Strategy,
        timezone="America/New_York",
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    ckpt = tmp_path / "legacy_config.pkl"
    assert part1.engine is not None
    save_checkpoint(part1.engine, part1.strategy, str(ckpt), config=part1)
    with open(ckpt, "rb") as fh:
        snapshot = pickle.load(fh)
    snapshot["backtest_config"]["t_plus_one"] = True
    with open(ckpt, "wb") as fh:
        pickle.dump(snapshot, fh)
    part2 = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data={"AAPL": _daily_frame("AAPL", ["2025-01-03"])},
        symbols=["AAPL"],
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    assert part2.resolved_config is not None
    assert "t_plus_one" not in part2.resolved_config
    assert part2.resolved_config["default_sellable_after_days"] is None
    rules = part2.resolved_config["instrument_rules"]
    assert rules["default_source"] == "market_default"
    assert rules["instruments"]["AAPL"]["trading"]["sellable_after_days"] == 0
    assert (
        rules["instruments"]["AAPL"]["sources"]["sellable_after_days"] == "checkpoint"
    )
