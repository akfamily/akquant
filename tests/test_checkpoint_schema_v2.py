"""checkpoint schema v2 与续跑优先级."""

import pickle
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from akquant import (
    BacktestConfig,
    Bar,
    CNStockRules,
    CurrentClose,
    InstrumentConfig,
    MarketRulesConfig,
    Strategy,
    StrategyConfig,
    load_checkpoint,
    run_backtest,
    run_from_checkpoint,
    save_checkpoint,
)
from akquant.rules import InstrumentSpec

SYMBOL = "600000.SH"


def _bars(start: str, price: float = 10.0, n: int = 3) -> pd.DataFrame:
    ts = pd.date_range(f"{start} 10:00", periods=n, freq="1D", tz="Asia/Shanghai")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": price,
            "high": price,
            "low": price,
            "close": price,
            "volume": 1_000_000,
            "symbol": SYMBOL,
        }
    )


class _BuyOncePerPhase(Strategy):
    def on_bar(self, bar: Bar) -> None:
        day = str(bar.timestamp_iso)[:10]
        if day in ("2025-01-02", "2025-01-10"):
            self.buy(bar.symbol, 100)


def _config(**kwargs: Any) -> BacktestConfig:
    return BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=1_000_000.0),
        instruments_config=[InstrumentConfig(symbol=SYMBOL)],
        **kwargs,
    )


def _run_phase1(tmp_path: Path, **kwargs: Any) -> tuple[Path, Any]:
    result = run_backtest(
        data=_bars("2025-01-02"),
        strategy=_BuyOncePerPhase,
        config=_config(**kwargs),
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    ckpt = tmp_path / "ckpt.pkl"
    save_checkpoint(
        result.engine,  # type: ignore[arg-type]
        result.strategy,
        str(ckpt),
        config=result,
    )
    return ckpt, result


def test_instrument_spec_from_dict_roundtrip() -> None:
    """InstrumentSpec.from_dict 是 to_dict 的逆操作."""
    from akquant.rules import resolve_instrument_spec

    spec = resolve_instrument_spec(
        SYMBOL,
        "STOCK",
        trading_date=date(2025, 1, 2),
        market_rules=MarketRulesConfig(rule_tables=(CNStockRules(),)),
    )
    payload = spec.to_dict()
    restored = InstrumentSpec.from_dict(payload)
    assert restored.to_dict() == payload


def test_save_checkpoint_writes_schema_v2_fields(tmp_path: Path) -> None:
    """存档快照顶层写入 schema v2 字段."""
    ckpt, result = _run_phase1(tmp_path)
    with open(ckpt, "rb") as f:
        snapshot = pickle.load(f)
    assert snapshot["schema_version"] == 2
    assert snapshot["instrument_specs"][SYMBOL]["identity"]["market"] == "CN"
    assert snapshot["market_rules"]["enforce_price_limit"] is True
    assert snapshot["backtest_config"]["instrument_rules"]["instruments"][SYMBOL]


def test_save_checkpoint_without_config_rejected(tmp_path: Path) -> None:
    """未传 config=result 时拒绝保存 checkpoint."""
    result = run_backtest(
        data=_bars("2025-01-02"),
        strategy=_BuyOncePerPhase,
        config=_config(),
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    with pytest.raises(ValueError, match="config=result"):
        save_checkpoint(
            result.engine,  # type: ignore[arg-type]
            result.strategy,
            str(tmp_path / "c.pkl"),
            config=None,
        )


def test_load_checkpoint_rejects_old_schema(tmp_path: Path) -> None:
    """旧 schema 存档直接报版本不兼容并提示重新生成."""
    ckpt, _ = _run_phase1(tmp_path)
    with open(ckpt, "rb") as f:
        snapshot = pickle.load(f)
    snapshot.pop("schema_version")
    old = tmp_path / "old.pkl"
    with open(old, "wb") as f:
        pickle.dump(snapshot, f)
    with pytest.raises(ValueError, match="Checkpoint schema 版本不兼容"):
        load_checkpoint(str(old))


def test_resume_inherits_checkpoint_market_rules_and_spec(tmp_path: Path) -> None:
    """续跑继承存档的运行级规则与品种规格, 来源标 checkpoint."""
    ckpt, _ = _run_phase1(
        tmp_path,
        market_rules=MarketRulesConfig(
            enforce_price_limit=False,
            rule_tables=(CNStockRules(),),
        ),
    )
    resumed = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data=_bars("2025-01-10"),
        config=_config(),
        show_progress=False,
    )
    resolved = resumed.resolved_config
    assert resolved is not None
    rules = resolved["market_rules"]
    assert rules["enforce_price_limit"] is False
    spec = resolved["instrument_rules"]["instruments"][SYMBOL]
    assert spec["trading"]["price_limit_pct"] == 0.1
    assert spec["sources"]["price_limit_pct"] == "checkpoint"
    assert spec["contract"]["lot_size"] == 1.0


def test_resume_explicit_market_rules_overrides_checkpoint(tmp_path: Path) -> None:
    """显式 market_rules 覆盖存档运行级策略."""
    ckpt, _ = _run_phase1(
        tmp_path, market_rules=MarketRulesConfig(enforce_price_limit=False)
    )
    resumed = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data=_bars("2025-01-10"),
        config=_config(),
        market_rules=MarketRulesConfig(enforce_price_limit=True),
        show_progress=False,
    )
    resolved = resumed.resolved_config
    assert resolved is not None
    assert resolved["market_rules"]["enforce_price_limit"] is True


def test_resume_uses_current_rule_table_when_symbol_not_in_checkpoint(
    tmp_path: Path,
) -> None:
    """续跑段新增品种不在存档里时走当前规则表."""
    ckpt, _ = _run_phase1(tmp_path)
    from akquant import InstrumentConfig as IC

    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=1_000_000.0),
        instruments_config=[
            IC(symbol=SYMBOL),
            IC(symbol="300750.SZ"),
        ],
    )
    data = pd.concat(
        [_bars("2025-01-10"), _bars("2025-01-10").assign(symbol="300750.SZ")]
    )
    resumed = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data=data,
        config=config,
        show_progress=False,
    )
    resolved = resumed.resolved_config
    assert resolved is not None
    specs = resolved["instrument_rules"]["instruments"]
    assert specs[SYMBOL]["sources"]["price_limit_pct"] == "checkpoint"
    assert specs["300750.SZ"]["trading"]["price_limit_pct"] == 0.2
    assert specs["300750.SZ"]["sources"]["price_limit_pct"] == "rule_table"
