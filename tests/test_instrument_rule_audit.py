from pathlib import Path

import pandas as pd
from akquant import (
    BacktestConfig,
    Bar,
    InstrumentConfig,
    Strategy,
    StrategyConfig,
    run_backtest,
)
from akquant.config import ChinaStockConfig


class _Noop(Strategy):
    def on_bar(self, bar: Bar) -> None:
        pass


def _frame(symbol: str) -> pd.DataFrame:
    stamps = [
        pd.Timestamp("2025-01-02 10:00", tz="Asia/Shanghai"),
        pd.Timestamp("2025-01-03 10:00", tz="Asia/Shanghai"),
    ]
    return pd.DataFrame(
        {
            "timestamp": stamps,
            "open": [10.0, 10.0],
            "high": [10.0, 10.0],
            "low": [10.0, 10.0],
            "close": [10.0, 10.0],
            "volume": [1000000.0, 1000000.0],
            "symbol": symbol,
        }
    )


def test_default_rule_table_audit_for_main_board() -> None:
    """未显式设 price_limit_pct 的主板股票按首个交易日查规则表并审计."""
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=100000.0),
        instruments_config=[InstrumentConfig(symbol="600000.SH", market="CN")],
        china_stock=ChinaStockConfig(enforce_price_limit=True),
    )
    result = run_backtest(
        data={"600000.SH": _frame("600000.SH")},
        strategy=_Noop,
        config=config,
        show_progress=False,
    )
    assert result.resolved_config is not None
    main = result.resolved_config["instrument_rules"]["instruments"]["600000.SH"]
    assert main["identity"]["board"] == "main"
    assert main["trading"]["price_limit_pct"] == 0.10
    assert main["sources"]["price_limit_pct"] == "rule_table"
    assert main["rule_ids"]["price_limit_pct"] == "cn_stock:main:price_limit:1996-12-16"
    assert main["trading"]["validation"]["price_limit"] is True


def test_start_time_decides_trading_date_for_rule_table() -> None:
    """显式 ``start_time`` 决定查规则表的交易日（创业板注册制前后）."""
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=100000.0),
        instruments_config=[InstrumentConfig(symbol="300750.SZ", market="CN")],
    )
    result = run_backtest(
        data={"300750.SZ": _frame("300750.SZ")},
        strategy=_Noop,
        config=config,
        start_time="2020-08-23",
        show_progress=False,
    )
    assert result.resolved_config is not None
    rule = result.resolved_config["instrument_rules"]["instruments"]["300750.SZ"]
    assert rule["trading"]["price_limit_pct"] == 0.10
    assert (
        rule["rule_ids"]["price_limit_pct"] == "cn_stock:chinext:price_limit:2009-10-30"
    )


def test_resolved_config_contains_full_instrument_spec() -> None:
    """resolved_config 的 instrument_rules 包含完整品种规格与来源."""
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=100000.0),
        instruments_config=[
            InstrumentConfig(
                symbol="688981.SH",
                market="CN",
                board="star",
                price_limit_pct=0.20,
            ),
            InstrumentConfig(
                symbol="600000.SH",
                market="CN",
                price_limit_pct=0.10,
            ),
        ],
        china_stock=ChinaStockConfig(enforce_price_limit=True),
    )
    result = run_backtest(
        data={
            "688981.SH": _frame("688981.SH"),
            "600000.SH": _frame("600000.SH"),
        },
        strategy=_Noop,
        config=config,
        show_progress=False,
    )
    assert result.resolved_config is not None
    payload = result.resolved_config["instrument_rules"]
    assert payload["default_sellable_after_days"] is None
    star = payload["instruments"]["688981.SH"]
    main = payload["instruments"]["600000.SH"]
    assert star["identity"]["board"] == "star"
    assert star["trading"]["price_limit_pct"] == 0.20
    assert star["sources"]["price_limit_pct"] == "instrument_config"
    assert main["identity"]["board"] == "main"
    assert main["trading"]["sellable_after_days"] == 1
    assert main["sources"]["sellable_after_days"] == "market_default"


def test_resume_keeps_spec_and_full_audit(tmp_path: Path) -> None:
    """续跑不重传配置时沿用存档规格并输出完整审计结构."""
    from akquant import run_from_checkpoint, save_checkpoint

    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=100000.0),
        instruments_config=[
            InstrumentConfig(
                symbol="600000.SH",
                market="CN",
                price_limit_pct=0.10,
            )
        ],
    )
    result = run_backtest(
        data={"600000.SH": _frame("600000.SH")},
        strategy=_Noop,
        config=config,
        show_progress=False,
    )
    ckpt = tmp_path / "state.ckpt"
    assert result.engine is not None
    save_checkpoint(result.engine, result.strategy, str(ckpt), config=result)
    resumed = run_from_checkpoint(
        str(ckpt),
        data={"600000.SH": _frame("600000.SH")},
        show_progress=False,
    )
    assert resumed.resolved_config is not None
    payload = resumed.resolved_config["instrument_rules"]
    main = payload["instruments"]["600000.SH"]
    assert main["identity"]["board"] == "main"
    assert main["trading"]["price_limit_pct"] == 0.10
    assert main["sources"]["price_limit_pct"] == "checkpoint"


def test_resume_audit_preserves_specs_for_unrebuilt_symbols(tmp_path: Path) -> None:
    """续跑分段未重建的品种在审计与链式续跑中保留存档规格."""
    from akquant import run_from_checkpoint, save_checkpoint

    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=100000.0),
        instruments_config=[
            InstrumentConfig(
                symbol="600000.SH",
                market="CN",
                sellable_after_days=0,
                price_limit_pct=0.10,
            ),
            InstrumentConfig(
                symbol="000001.SZ",
                market="CN",
                sellable_after_days=0,
                price_limit_pct=0.10,
            ),
        ],
    )
    part1 = run_backtest(
        data={
            "600000.SH": _frame("600000.SH"),
            "000001.SZ": _frame("000001.SZ"),
        },
        strategy=_Noop,
        config=config,
        show_progress=False,
    )
    ckpt1 = tmp_path / "part1.ckpt"
    assert part1.engine is not None
    save_checkpoint(part1.engine, part1.strategy, str(ckpt1), config=part1)

    part2 = run_from_checkpoint(
        str(ckpt1),
        data={"600000.SH": _frame("600000.SH")},
        symbols=["600000.SH"],
        show_progress=False,
    )
    assert part2.resolved_config is not None
    part2_instruments = part2.resolved_config["instrument_rules"]["instruments"]
    kept = part2_instruments["000001.SZ"]
    assert kept["trading"]["sellable_after_days"] == 0
    assert kept["trading"]["price_limit_pct"] == 0.10

    ckpt2 = tmp_path / "part2.ckpt"
    assert part2.engine is not None
    save_checkpoint(part2.engine, part2.strategy, str(ckpt2), config=part2)

    part3 = run_from_checkpoint(
        str(ckpt2),
        data={
            "600000.SH": _frame("600000.SH"),
            "000001.SZ": _frame("000001.SZ"),
        },
        symbols=["600000.SH", "000001.SZ"],
        show_progress=False,
    )
    assert part3.resolved_config is not None
    rule = part3.resolved_config["instrument_rules"]["instruments"]["000001.SZ"]
    assert rule["trading"]["sellable_after_days"] == 0
    assert rule["trading"]["price_limit_pct"] == 0.10
    assert rule["sources"]["sellable_after_days"] == "checkpoint"
    assert rule["sources"]["price_limit_pct"] == "checkpoint"
