"""checkpoint schema v3 与续跑优先级."""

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
    NextOpen,
    Strategy,
    StrategyConfig,
    load_checkpoint,
    run_backtest,
    run_from_checkpoint,
    save_checkpoint,
)
from akquant.order_rules import TradeState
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
    instruments_config = kwargs.pop(
        "instruments_config", [InstrumentConfig(symbol=SYMBOL)]
    )
    return BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=1_000_000.0),
        instruments_config=instruments_config,
        **kwargs,
    )


class _BuyOnJan10(Strategy):
    """在续跑段首日 2025-01-10 买入 100 股."""

    def on_bar(self, bar: Bar) -> None:
        if str(bar.timestamp_iso)[:10] == "2025-01-10":
            self.buy(bar.symbol, 100)


def _two_day_bars(second_price: float) -> pd.DataFrame:
    ts = pd.to_datetime(["2025-01-10 10:00", "2025-01-13 10:00"]).tz_localize(
        "Asia/Shanghai"
    )
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": [10.0, second_price],
            "high": [10.0, second_price],
            "low": [10.0, second_price],
            "close": [10.0, second_price],
            "volume": 1_000_000,
            "symbol": SYMBOL,
        }
    )


def _run_phase1(
    tmp_path: Path, strategy: type[Strategy] = _BuyOncePerPhase, **kwargs: Any
) -> tuple[Path, Any]:
    result = run_backtest(
        data=_bars("2025-01-02"),
        strategy=strategy,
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


def test_save_checkpoint_writes_schema_v3_fields(tmp_path: Path) -> None:
    """存档快照顶层写入 schema v3 字段."""
    ckpt, result = _run_phase1(tmp_path)
    with open(ckpt, "rb") as f:
        snapshot = pickle.load(f)
    assert snapshot["schema_version"] == 3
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


def test_load_checkpoint_rejects_v2_schema(tmp_path: Path) -> None:
    """schema_version=2 的存档按版本不兼容拒绝."""
    ckpt, _ = _run_phase1(tmp_path)
    with open(ckpt, "rb") as f:
        snapshot = pickle.load(f)
    snapshot["schema_version"] = 2
    old = tmp_path / "v2.pkl"
    with open(old, "wb") as f:
        pickle.dump(snapshot, f)
    with pytest.raises(ValueError, match="Checkpoint schema 版本不兼容"):
        load_checkpoint(str(old))


def test_engine_load_state_bytes_rejects_legacy_bytes() -> None:
    """引擎直接加载无版本头或旧版本头的状态字节时报明确错误."""
    import akquant

    engine = akquant.Engine()
    with pytest.raises(ValueError, match="schema 版本不兼容"):
        engine.load_state_bytes(b"")
    with pytest.raises(ValueError, match="schema 版本不兼容"):
        engine.load_state_bytes(b"AKQS" + (2).to_bytes(4, "little") + b"\x90")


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


def test_resume_checkpoint_none_price_limit_suppresses_rule_table(
    tmp_path: Path,
) -> None:
    """存档 price_limit_pct=None 时不回落到当前规则表推导涨跌停价."""
    ckpt, phase1 = _run_phase1(
        tmp_path,
        strategy=_BuyOnJan10,
        market_rules=MarketRulesConfig(
            enforce_price_limit=False,
            rule_tables=(CNStockRules(),),
        ),
    )
    first_resolved = phase1.resolved_config
    assert first_resolved is not None
    first_spec = first_resolved["instrument_rules"]["instruments"][SYMBOL]
    assert first_spec["trading"]["price_limit_pct"] == 0.1
    with ckpt.open("rb") as fh:
        snapshot = pickle.load(fh)
    # 构造存档无静态涨跌停比例的形态
    snapshot["instrument_specs"][SYMBOL]["trading"]["price_limit_pct"] = None
    rules_map = snapshot["backtest_config"]["instrument_rules"]["instruments"]
    rules_map[SYMBOL]["trading"]["price_limit_pct"] = None
    with ckpt.open("wb") as fh:
        pickle.dump(snapshot, fh)
    resumed = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data=_two_day_bars(12.0),
        config=_config(),
        market_rules=MarketRulesConfig(rule_tables=(CNStockRules(),)),
        fill_policy=NextOpen(),
        show_progress=False,
    )
    resolved = resumed.resolved_config
    assert resolved is not None
    spec = resolved["instrument_rules"]["instruments"][SYMBOL]
    assert spec["trading"]["price_limit_pct"] is None
    assert spec["sources"]["price_limit_pct"] == "checkpoint"
    # 若回落到规则表会推出 10% 涨停价 11.0 并拦截 12.0 的买单
    assert len(resumed.executions_df) == 1


def test_resume_explicit_zero_price_limit_overrides_checkpoint(
    tmp_path: Path,
) -> None:
    """显式 price_limit_pct=0 压过存档静态比例并关闭涨跌停."""
    ckpt, _ = _run_phase1(tmp_path, strategy=_BuyOnJan10)
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=1_000_000.0),
        instruments_config=[InstrumentConfig(symbol=SYMBOL, price_limit_pct=0)],
    )
    resumed = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data=_two_day_bars(12.0),
        config=config,
        fill_policy=NextOpen(),
        show_progress=False,
    )
    resolved = resumed.resolved_config
    assert resolved is not None
    spec = resolved["instrument_rules"]["instruments"][SYMBOL]
    assert spec["trading"]["price_limit_pct"] == 0.0
    assert spec["sources"]["price_limit_pct"] == "instrument_config"
    assert spec["trading"]["validation"]["price_limit"] is False
    # 存档 10% 会拦截 12.0；显式 0 关闭约束后成交
    assert len(resumed.executions_df) == 1


def test_resume_daily_trade_state_overrides_checkpoint_price_limit(
    tmp_path: Path,
) -> None:
    """当日 TradeState.price_limit_pct 覆盖存档静态比例."""
    ckpt, _ = _run_phase1(tmp_path, strategy=_BuyOnJan10)

    def provider(symbol: str, timestamp: Any) -> TradeState:
        return TradeState(price_limit_pct=0.05)

    resumed = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data=_two_day_bars(10.8),
        config=_config(),
        market_rules=MarketRulesConfig(
            state_provider=provider,
            rule_tables=(CNStockRules(),),
        ),
        fill_policy=NextOpen(),
        show_progress=False,
    )
    resolved = resumed.resolved_config
    assert resolved is not None
    spec = resolved["instrument_rules"]["instruments"][SYMBOL]
    assert spec["trading"]["price_limit_pct"] == 0.1
    assert spec["sources"]["price_limit_pct"] == "checkpoint"
    # 当日状态 5% -> 涨停价 10.5，10.8 的买单被拦截；存档 10% 会放行 10.8
    assert len(resumed.orders_df) >= 1
    assert resumed.executions_df.empty


def test_resume_explicit_price_limit_on_saved_under_global_off_stays_on(
    tmp_path: Path,
) -> None:
    """存档时全局关闭不污染显式开启的品种级涨跌停, 续跑全局开启后仍生效."""
    ckpt, phase1 = _run_phase1(
        tmp_path,
        strategy=_BuyOnJan10,
        instruments_config=[
            InstrumentConfig(
                symbol=SYMBOL,
                asset_type="STOCK",
                board="main",
                enforce_price_limit=True,
            )
        ],
        market_rules=MarketRulesConfig(
            enforce_price_limit=False,
            rule_tables=(CNStockRules(),),
        ),
    )
    first_resolved = phase1.resolved_config
    assert first_resolved is not None
    first_spec = first_resolved["instrument_rules"]["instruments"][SYMBOL]
    assert first_spec["trading"]["validation"]["price_limit"] is False
    assert first_spec["sources"]["enforce_price_limit"] == "instrument_config"
    assert first_spec["explicit_switches"]["price_limit"] is True
    resumed = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data=_two_day_bars(12.0),
        config=_config(),
        market_rules=MarketRulesConfig(
            enforce_price_limit=True,
            rule_tables=(CNStockRules(),),
        ),
        fill_policy=NextOpen(),
        show_progress=False,
    )
    resolved = resumed.resolved_config
    assert resolved is not None
    spec = resolved["instrument_rules"]["instruments"][SYMBOL]
    assert spec["trading"]["validation"]["price_limit"] is True
    # 存档 10% 涨停价 11.0 应拦截 12.0 的买单; 误判为显式关闭会放行
    assert resumed.executions_df.empty


def test_resume_explicit_market_rules_reenables_tick_and_lot_validation(
    tmp_path: Path,
) -> None:
    """存档时全局关闭的 tick/lot 校验可被续跑显式 market_rules 重新打开."""
    ckpt, phase1 = _run_phase1(
        tmp_path,
        market_rules=MarketRulesConfig(
            enforce_tick_size=False,
            enforce_lot_size=False,
        ),
    )
    first_resolved = phase1.resolved_config
    assert first_resolved is not None
    first_spec = first_resolved["instrument_rules"]["instruments"][SYMBOL]
    assert first_spec["trading"]["validation"]["tick_size"] is False
    assert first_spec["trading"]["validation"]["lot_size"] is False
    resumed = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data=_bars("2025-01-10"),
        config=_config(),
        market_rules=MarketRulesConfig(
            enforce_tick_size=True,
            enforce_lot_size=True,
        ),
        show_progress=False,
    )
    resolved = resumed.resolved_config
    assert resolved is not None
    spec = resolved["instrument_rules"]["instruments"][SYMBOL]
    assert spec["trading"]["validation"]["tick_size"] is True
    assert spec["trading"]["validation"]["lot_size"] is True
    assert spec["sources"]["enforce_tick_size"] == "market_rules"
    assert spec["sources"]["enforce_lot_size"] == "market_rules"


def test_resume_without_config_keeps_instrument_cost_and_slippage_overrides(
    tmp_path: Path,
) -> None:
    """续跑不重传配置时, 品种级费用覆盖与滑点仍在引擎中生效且审计来源一致."""
    ckpt, _ = _run_phase1(
        tmp_path,
        instruments_config=[
            InstrumentConfig(
                symbol=SYMBOL,
                commission_rate=0.005,
                min_commission=0.0,
                slippage={"type": "fixed", "value": 0.5},
            )
        ],
    )
    resumed = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data=_bars("2025-01-10"),
        symbols=SYMBOL,
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    execs = resumed.executions_df
    phase2_execs = execs[execs["timestamp"].astype(str).str.startswith("2025-01-10")]
    assert phase2_execs["price"].tolist() == pytest.approx([10.5])
    assert phase2_execs["commission"].tolist() == pytest.approx([5.25])
    assert getattr(resumed.strategy, "_instrument_slippage_map", None) == {
        SYMBOL: {"type": "fixed", "value": 0.5}
    }
    resolved = resumed.resolved_config
    assert resolved is not None
    spec = resolved["instrument_rules"]["instruments"][SYMBOL]
    assert spec["cost"]["commission_rate"] == pytest.approx(0.005)
    assert spec["cost"]["min_commission"] == pytest.approx(0.0)
    assert spec["execution"]["slippage"] == {"type": "fixed", "value": 0.5}
    assert spec["sources"]["commission_rate"] == "checkpoint"
    assert spec["sources"]["min_commission"] == "checkpoint"
    assert spec["sources"]["slippage"] == "checkpoint"


def test_resume_new_symbol_audit_cost_matches_engine_defaults(tmp_path: Path) -> None:
    """续跑新增品种的审计成本/执行值与引擎实际下发值一致."""
    phase1 = run_backtest(
        data=_bars("2025-01-02"),
        strategy=_BuyOncePerPhase,
        config=_config(),
        commission_rate=0.0003,
        min_commission=5.0,
        slippage={"type": "percent", "value": 0.002},
        volume_limit_pct=0.1,
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    ckpt = tmp_path / "ckpt.pkl"
    save_checkpoint(
        phase1.engine,  # type: ignore[arg-type]
        phase1.strategy,
        str(ckpt),
        config=phase1,
    )
    new_symbol = "300750.SZ"
    data = pd.concat(
        [
            _bars("2025-01-10"),
            _bars("2025-01-10").assign(symbol=new_symbol),
        ]
    )
    resumed = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data=data,
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    resolved = resumed.resolved_config
    assert resolved is not None
    spec = resolved["instrument_rules"]["instruments"][new_symbol]
    assert spec["cost"]["commission_rate"] == pytest.approx(0.0003)
    assert spec["cost"]["min_commission"] == pytest.approx(5.0)
    assert spec["execution"]["slippage"] == {"type": "percent", "value": 0.002}
    assert spec["execution"]["volume_limit_pct"] == pytest.approx(0.1)
    assert spec["sources"]["commission_rate"] == "strategy_default"
    assert spec["sources"]["slippage"] == "strategy_default"
    assert resolved["volume_limit_pct"] == pytest.approx(0.1)
    rows = resumed.executions_df[resumed.executions_df["symbol"] == new_symbol]
    assert len(rows) == 1
    assert float(rows.iloc[0]["price"]) == pytest.approx(10.02)
    assert float(rows.iloc[0]["commission"]) == pytest.approx(5.0)


def test_resume_explicit_broker_profile_overrides_checkpoint(tmp_path: Path) -> None:
    """续跑显式传入新 broker_profile 时全局费率与品种审计都用新模板."""
    ckpt, _ = _run_phase1(tmp_path, broker_profile="cn_stock_standard")
    resumed = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data=_bars("2025-01-10"),
        symbols=SYMBOL,
        broker_profile="cn_stock_t1_low_fee",
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    resolved = resumed.resolved_config
    assert resolved is not None
    spec = resolved["instrument_rules"]["instruments"][SYMBOL]
    assert spec["cost"]["commission_rate"] == pytest.approx(0.0002)
    assert spec["cost"]["min_commission"] == pytest.approx(3.0)
    assert spec["execution"]["slippage"] == {"type": "percent", "value": 0.0001}
    assert spec["execution"]["volume_limit_pct"] == pytest.approx(0.25)
    assert spec["sources"]["commission_rate"] == "broker_profile"
    assert spec["sources"]["slippage"] == "broker_profile"
    rows = resumed.executions_df[
        resumed.executions_df["timestamp"].astype(str).str.startswith("2025-01-10")
    ]
    assert len(rows) == 1
    assert float(rows.iloc[0]["price"]) == pytest.approx(10.001)
    assert float(rows.iloc[0]["commission"]) == pytest.approx(3.005)


def test_resume_respects_checkpoint_explicit_price_limit_off(tmp_path: Path) -> None:
    """存档里品种级显式关闭涨跌停时, 续跑缺列处理与推导都不再报缺规则."""
    ckpt, _ = _run_phase1(
        tmp_path,
        strategy=_BuyOnJan10,
        instruments_config=[
            InstrumentConfig(
                symbol=SYMBOL,
                asset_type="STOCK",
                enforce_price_limit=False,
                price_limit_pct=0.1,
            )
        ],
        market_rules=MarketRulesConfig(price_limit_missing="error"),
    )
    resumed = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data=_two_day_bars(12.0),
        market_rules=MarketRulesConfig(price_limit_missing="error"),
        fill_policy=NextOpen(),
        show_progress=False,
    )
    resolved = resumed.resolved_config
    assert resolved is not None
    spec = resolved["instrument_rules"]["instruments"][SYMBOL]
    assert spec["trading"]["validation"]["price_limit"] is False
    assert len(resumed.executions_df) == 1
    # 二次续跑: 首次续跑把来源统一标为 checkpoint, 显式关闭仍需保留.
    ckpt2 = tmp_path / "checkpoint_phase2.pkl"
    save_checkpoint(
        resumed.engine,  # type: ignore[arg-type]
        resumed.strategy,
        str(ckpt2),
        config=resumed,
    )
    resumed2 = run_from_checkpoint(
        checkpoint_path=str(ckpt2),
        data=_two_day_bars(12.0),
        market_rules=MarketRulesConfig(price_limit_missing="error"),
        fill_policy=NextOpen(),
        show_progress=False,
    )
    resolved2 = resumed2.resolved_config
    assert resolved2 is not None
    spec2 = resolved2["instrument_rules"]["instruments"][SYMBOL]
    assert spec2["trading"]["validation"]["price_limit"] is False
    assert len(resumed2.executions_df) == 1


class _BuyOddMisalignedOnJan10(Strategy):
    """在续跑段首日以错位价买 150 股（奇数股），验证 tick/lot 显式关闭被沿用."""

    def on_bar(self, bar: Bar) -> None:
        if str(bar.timestamp_iso)[:10] == "2025-01-10":
            self.buy(bar.symbol, 150, price=10.005)


def test_resume_respects_checkpoint_explicit_tick_and_lot_off(tmp_path: Path) -> None:
    """存档里品种级显式关闭 tick/数量校验时, 续跑缺输入仍沿用关闭."""
    ckpt, _ = _run_phase1(
        tmp_path,
        strategy=_BuyOddMisalignedOnJan10,
        instruments_config=[
            InstrumentConfig(
                symbol=SYMBOL,
                asset_type="STOCK",
                tick_size=0.01,
                lot_size=100,
                enforce_tick_size=False,
                enforce_lot_size=False,
            )
        ],
    )
    resumed = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data=_two_day_bars(12.0),
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    resolved = resumed.resolved_config
    assert resolved is not None
    spec = resolved["instrument_rules"]["instruments"][SYMBOL]
    assert spec["trading"]["validation"]["tick_size"] is False
    assert spec["trading"]["validation"]["lot_size"] is False
    assert len(resumed.executions_df) == 1
    assert resumed.orders_df["status"].tolist() == ["filled"]
    # 二次续跑: 首次续跑把来源统一标为 checkpoint, 显式关闭仍需保留.
    ckpt2 = tmp_path / "checkpoint_phase2.pkl"
    save_checkpoint(
        resumed.engine,  # type: ignore[arg-type]
        resumed.strategy,
        str(ckpt2),
        config=resumed,
    )
    resumed2 = run_from_checkpoint(
        checkpoint_path=str(ckpt2),
        data=_two_day_bars(12.0),
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    resolved2 = resumed2.resolved_config
    assert resolved2 is not None
    spec2 = resolved2["instrument_rules"]["instruments"][SYMBOL]
    assert spec2["trading"]["validation"]["tick_size"] is False
    assert spec2["trading"]["validation"]["lot_size"] is False
    assert len(resumed2.executions_df) == 1
