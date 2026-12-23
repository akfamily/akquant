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
