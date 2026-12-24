"""run_from_checkpoint 续跑段: 期权按张计费、按品种费用覆盖生效."""

from pathlib import Path
from typing import Any, Optional

import akquant
import pandas as pd
import pytest
from akquant import Bar, Strategy, run_backtest, run_from_checkpoint, save_checkpoint


def _bars(symbol: str, start: str, n: int, price: float) -> pd.DataFrame:
    ts = pd.date_range(f"{start} 10:00", periods=n, freq="1D")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": price,
            "high": price,
            "low": price,
            "close": price,
            "volume": 100000,
            "symbol": symbol,
        }
    )


class _BuyEachPhase(Strategy):
    """每段第一次看到 target 时买 1 单位."""

    target: str

    def on_bar(self, bar: Bar) -> None:
        """在每段首日对 target 下 1 单位买单."""
        day = str(bar.timestamp_iso)[:10]
        if bar.symbol == self.target and day in ("2024-01-02", "2024-01-10"):
            self.buy(symbol=self.target, quantity=1)


def _config(
    instruments: list[akquant.InstrumentConfig],
    market_rules: Optional[akquant.MarketRulesConfig] = None,
) -> akquant.BacktestConfig:
    return akquant.BacktestConfig(
        strategy_config=akquant.StrategyConfig(initial_cash=1_000_000.0),
        instruments_config=instruments,
        market_rules=market_rules,
    )


def _price(ic: akquant.InstrumentConfig) -> float:
    if str(ic.asset_type).upper() == "OPTION" or ic.product_preset == "ETF_OPTION":
        return 0.1
    return 10.0


def _phase2_fees(
    tmp_path: Path,
    instruments: list[akquant.InstrumentConfig],
    target: str,
    market_rules: Optional[akquant.MarketRulesConfig] = None,
    phase2_prebuilt: Optional[list[akquant.Instrument]] = None,
) -> list[float]:
    strat = _BuyEachPhase()
    strat.target = target
    data1 = {
        ic.symbol: _bars(ic.symbol, "2024-01-02", 5, _price(ic)) for ic in instruments
    }
    data2 = {
        ic.symbol: _bars(ic.symbol, "2024-01-10", 5, _price(ic)) for ic in instruments
    }
    r1 = run_backtest(
        data=data1,
        strategy=strat,
        config=_config(instruments, market_rules),
        show_progress=False,
    )
    ckpt = tmp_path / "c.pkl"
    save_checkpoint(
        r1.engine,  # type: ignore[arg-type]
        r1.strategy,
        str(ckpt),
        config=r1,
    )
    # phase2_prebuilt 给定时, 续跑段 config 不带 instruments_config, 合约改由
    # instruments= 预构建对象登记。
    extra: dict[str, Any] = {}
    if phase2_prebuilt is not None:
        extra["instruments"] = phase2_prebuilt
    r2 = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data=data2,
        config=_config(instruments if phase2_prebuilt is None else [], market_rules),
        show_progress=False,
        **extra,
    )
    orders = r2.orders_df
    filled = orders[(orders["filled_quantity"] > 0) & (orders["symbol"] == target)]
    return [float(c) for c in filled["commission"]]


def _option_instruments() -> list[akquant.InstrumentConfig]:
    return [
        akquant.InstrumentConfig(
            symbol="OPT",
            asset_type="OPTION",
            option_type="CALL",
            strike_price=2.0,
            expiry_date=20991231,
            underlying_symbol="UL",
            multiplier=10000.0,
            tick_size=0.0001,
        ),
        akquant.InstrumentConfig(symbol="UL", asset_type="FUND"),
    ]


def test_resumed_option_uses_per_contract_fees(tmp_path: Path) -> None:
    """续跑段期权成交按张计费(默认 6.6 元/张), 而非按成交额百分比."""
    fees = _phase2_fees(tmp_path, _option_instruments(), "OPT")
    assert fees
    assert fees[-1] == pytest.approx(6.6)


def test_resumed_custom_option_fee_config(tmp_path: Path) -> None:
    """续跑段沿用 market_rules 中 CNOptionsRules 的自定义期权费率, 不回落到默认 6.6."""
    rules = akquant.MarketRulesConfig(
        rule_tables=(
            akquant.CNOptionsRules(
                commission_per_contract=1.0,
                exchange_fee_per_contract=0.0,
                clearing_fee_per_contract=0.0,
            ),
        )
    )
    fees = _phase2_fees(tmp_path, _option_instruments(), "OPT", rules)
    assert fees
    assert fees[-1] == pytest.approx(1.0)


def test_resumed_option_fees_without_instruments_config(tmp_path: Path) -> None:
    """续跑段 config 不含 instruments_config 时, 靠合约快照识别期权并按张计费.

    合约由 instruments= 预构建对象登记(完全不传合约时续跑段会把 OPT 按默认
    资产类型重新登记为股票, 期权口径无从谈起, 那是另一个问题)。
    """
    prebuilt = [
        akquant.Instrument(
            symbol="OPT",
            asset_type=akquant.AssetType.Option,
            multiplier=10000.0,
            tick_size=0.0001,
            option_type=akquant.OptionType.Call,
            strike_price=2.0,
            expiry_date=20991231,
            underlying_symbol="UL",
        ),
        akquant.Instrument(symbol="UL", asset_type=akquant.AssetType.Fund),
    ]
    rules = akquant.MarketRulesConfig(
        rule_tables=(
            akquant.CNOptionsRules(
                commission_per_contract=1.0,
                exchange_fee_per_contract=0.0,
                clearing_fee_per_contract=0.0,
            ),
        )
    )
    fees = _phase2_fees(
        tmp_path,
        _option_instruments(),
        "OPT",
        rules,
        phase2_prebuilt=prebuilt,
    )
    assert len(fees) == 2  # 两段各成交一笔, [-1] 是续跑段
    assert fees[-1] == pytest.approx(1.0)


def test_resumed_etf_option_preset_uses_cn_options_rules(tmp_path: Path) -> None:
    """续跑段 ETF_OPTION 预设展开为期权并按 CNOptionsRules 按张计费."""
    instruments = [
        akquant.InstrumentConfig(
            symbol="OPT",
            asset_type="ETF_OPTION",
            option_type="CALL",
            strike_price=2.0,
            expiry_date=20991231,
            underlying_symbol="UL",
        ),
        akquant.InstrumentConfig(symbol="UL", asset_type="FUND"),
    ]
    rules = akquant.MarketRulesConfig(
        rule_tables=(
            akquant.CNOptionsRules(
                commission_per_contract=1.0,
                exchange_fee_per_contract=0.0,
                clearing_fee_per_contract=0.0,
            ),
        )
    )
    fees = _phase2_fees(tmp_path, instruments, "OPT", rules)
    assert len(fees) == 2
    assert fees[-1] == pytest.approx(1.0)


def test_resumed_new_etf_option_preset_symbol_uses_cn_options_rules(
    tmp_path: Path,
) -> None:
    """续跑新增的 ETF_OPTION 预设标的(存档无快照)按期权识别并按张计费."""
    ul = akquant.InstrumentConfig(symbol="UL", asset_type="FUND")
    opt = akquant.InstrumentConfig(
        symbol="OPT",
        asset_type="ETF_OPTION",
        option_type="CALL",
        strike_price=2.0,
        expiry_date=20991231,
        underlying_symbol="UL",
    )
    rules = akquant.MarketRulesConfig(
        rule_tables=(
            akquant.CNOptionsRules(
                commission_per_contract=1.0,
                exchange_fee_per_contract=0.0,
                clearing_fee_per_contract=0.0,
            ),
        )
    )
    strat = _BuyEachPhase()
    strat.target = "OPT"
    r1 = run_backtest(
        data={"UL": _bars("UL", "2024-01-02", 5, 10.0)},
        strategy=strat,
        config=_config([ul], rules),
        show_progress=False,
    )
    ckpt = tmp_path / "c.pkl"
    save_checkpoint(
        r1.engine,  # type: ignore[arg-type]
        r1.strategy,
        str(ckpt),
        config=r1,
    )
    r2 = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data={
            "UL": _bars("UL", "2024-01-10", 5, 10.0),
            "OPT": _bars("OPT", "2024-01-10", 5, 0.1),
        },
        config=_config([ul, opt], rules),
        show_progress=False,
    )
    filled = r2.orders_df[
        (r2.orders_df["filled_quantity"] > 0) & (r2.orders_df["symbol"] == "OPT")
    ]
    assert [float(c) for c in filled["commission"]] == [pytest.approx(1.0)]
    resolved = r2.resolved_config
    assert resolved is not None
    spec = resolved["instrument_rules"]["instruments"]["OPT"]
    assert spec["identity"]["asset_type"] == "OPTION"
    assert spec["identity"]["market"] == "CN"


def test_resumed_instrument_fee_override(tmp_path: Path) -> None:
    """续跑段 InstrumentConfig.commission_rate 按品种覆盖仍生效."""
    instruments = [
        akquant.InstrumentConfig(symbol="A", commission_rate=0.01, min_commission=0.0)
    ]
    # 成交额 10 × 1 = 10, 10 × 0.01 = 0.1
    fees = _phase2_fees(tmp_path, instruments, "A")
    assert fees
    assert fees[-1] == pytest.approx(0.1)
