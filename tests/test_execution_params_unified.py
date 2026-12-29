"""三入口共用的执行参数解析: 优先级、校验、run_live 新增参数与续跑口径.

``run_backtest`` / ``run_from_checkpoint`` / ``run_live``(paper) 的费率、印花税、
滑点与成交量限制统一由 :func:`akquant.execution_params.resolve_execution_params`
解析, 优先级: 显式入参 > broker_profile 模板 > StrategyConfig > checkpoint 存档
> 默认(零成本)。
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import pytest
from akquant import (
    AssetType,
    BacktestConfig,
    Bar,
    CurrentClose,
    Instrument,
    Strategy,
    StrategyConfig,
    run_backtest,
    run_from_checkpoint,
    run_live,
    save_checkpoint,
)
from akquant.execution_params import resolve_execution_params
from akquant.rules import BrokerProfile

# ---- resolve_execution_params 单元测试 --------------------------------------


def test_defaults_are_zero_cost() -> None:
    """不传任何参数: 零成本、无滑点、不限量, 来源全为 default."""
    params = resolve_execution_params()

    assert params.commission_policy == {"type": "percent", "value": 0.0}
    assert params.commission_rate == 0.0
    assert params.stamp_tax_rate == 0.0
    assert params.stamp_tax_schedule == ()
    assert params.transfer_fee_rate == 0.0
    assert params.min_commission == 0.0
    assert params.slippage == {"type": "zero", "value": 0.0}
    assert params.volume_limit_pct == 0.0
    assert params.explicit_defaults == {}
    assert set(params.sources.values()) == {"default"}


def test_priority_explicit_over_profile_over_strategy_config_over_restored() -> None:
    """优先级: 显式入参 > broker_profile > StrategyConfig > 存档 > 默认."""
    restored: Dict[str, Any] = {
        "commission_policy": {"type": "percent", "value": 0.0001},
        "stamp_tax_rate": 0.0001,
        "stamp_tax_schedule": [],
        "transfer_fee_rate": 0.0001,
        "min_commission": 1.0,
        "slippage": {"type": "fixed", "value": 0.1},
        "volume_limit_pct": 0.1,
    }
    cfg = StrategyConfig(
        commission_rate=0.0002,
        stamp_tax_rate=0.0002,
        transfer_fee_rate=0.0002,
        min_commission=2.0,
        slippage={"type": "fixed", "value": 0.2},
        volume_limit_pct=0.2,
    )

    from_restored = resolve_execution_params(restored=restored)
    assert from_restored.commission_rate == pytest.approx(0.0001)
    assert from_restored.stamp_tax_rate == pytest.approx(0.0001)
    assert from_restored.slippage == {"type": "fixed", "value": 0.1}
    assert from_restored.volume_limit_pct == pytest.approx(0.1)
    assert set(from_restored.sources.values()) == {"checkpoint"}

    from_config = resolve_execution_params(strategy_config=cfg, restored=restored)
    assert from_config.commission_rate == pytest.approx(0.0002)
    assert from_config.stamp_tax_rate == pytest.approx(0.0002)
    assert from_config.transfer_fee_rate == pytest.approx(0.0002)
    assert from_config.min_commission == pytest.approx(2.0)
    assert from_config.slippage == {"type": "fixed", "value": 0.2}
    assert from_config.volume_limit_pct == pytest.approx(0.2)
    assert set(from_config.sources.values()) == {"strategy_config"}

    from_profile = resolve_execution_params(
        broker_profile="cn_stock_standard",
        strategy_config=cfg,
        restored=restored,
    )
    assert from_profile.commission_rate == pytest.approx(0.0003)
    assert from_profile.stamp_tax_rate == pytest.approx(0.0005)
    assert from_profile.stamp_tax_schedule[-1] == (date(2023, 8, 28), 0.0005)
    assert from_profile.transfer_fee_rate == pytest.approx(0.00001)
    assert from_profile.min_commission == pytest.approx(5.0)
    assert from_profile.slippage == {"type": "percent", "value": 0.0002}
    assert from_profile.volume_limit_pct == pytest.approx(0.2)
    assert set(from_profile.sources.values()) == {"broker_profile"}

    from_explicit = resolve_execution_params(
        commission_rate=0.0009,
        stamp_tax_rate=0.0009,
        transfer_fee_rate=0.0009,
        min_commission=9.0,
        slippage={"type": "fixed", "value": 0.9},
        volume_limit_pct=0.9,
        broker_profile="cn_stock_standard",
        strategy_config=cfg,
        restored=restored,
    )
    assert from_explicit.commission_rate == pytest.approx(0.0009)
    assert from_explicit.stamp_tax_rate == pytest.approx(0.0009)
    assert from_explicit.stamp_tax_schedule == ()
    assert from_explicit.transfer_fee_rate == pytest.approx(0.0009)
    assert from_explicit.min_commission == pytest.approx(9.0)
    assert from_explicit.slippage == {"type": "fixed", "value": 0.9}
    assert from_explicit.volume_limit_pct == pytest.approx(0.9)
    assert set(from_explicit.sources.values()) == {"explicit"}


def test_inherited_profile_sits_below_restored_and_strategy_config() -> None:
    """续跑继承自存档的模板属存档层: StrategyConfig 与存档都压过它."""
    restored: Dict[str, Any] = {
        "commission_policy": {"type": "percent", "value": 0.0004},
        "stamp_tax_rate": 0.0004,
        "stamp_tax_schedule": [],
        "transfer_fee_rate": 0.0004,
        "min_commission": 4.0,
        "slippage": {"type": "fixed", "value": 0.4},
        "volume_limit_pct": 0.4,
    }
    inherited = resolve_execution_params(
        broker_profile="cn_stock_standard",
        broker_profile_explicit=False,
        restored=restored,
    )
    assert inherited.commission_rate == pytest.approx(0.0004)
    assert inherited.stamp_tax_rate == pytest.approx(0.0004)
    assert inherited.slippage == {"type": "fixed", "value": 0.4}
    assert inherited.volume_limit_pct == pytest.approx(0.4)
    assert set(inherited.sources.values()) == {"checkpoint"}

    # 存档缺项时才回退到继承的模板
    partial = resolve_execution_params(
        broker_profile="cn_stock_standard",
        broker_profile_explicit=False,
        restored={"commission_policy": {"type": "percent", "value": 0.0004}},
    )
    assert partial.commission_rate == pytest.approx(0.0004)
    assert partial.stamp_tax_schedule[-1] == (date(2023, 8, 28), 0.0005)
    assert partial.sources["commission_rate"] == "checkpoint"
    assert partial.sources["stamp_tax_schedule"] == "broker_profile"

    cfg = StrategyConfig(
        commission_rate=0.0002,
        slippage={"type": "fixed", "value": 0.2},
        volume_limit_pct=0.2,
    )
    from_config = resolve_execution_params(
        broker_profile="cn_stock_standard",
        broker_profile_explicit=False,
        strategy_config=cfg,
        restored=restored,
    )
    assert from_config.commission_rate == pytest.approx(0.0002)
    assert from_config.slippage == {"type": "fixed", "value": 0.2}
    assert from_config.volume_limit_pct == pytest.approx(0.2)
    assert from_config.sources["commission_rate"] == "strategy_config"

    # 本次显式传入的模板在 StrategyConfig 之上
    explicit_profile = resolve_execution_params(
        broker_profile="cn_stock_standard",
        broker_profile_explicit=True,
        strategy_config=cfg,
        restored=restored,
    )
    assert explicit_profile.commission_rate == pytest.approx(0.0003)
    assert explicit_profile.sources["commission_rate"] == "broker_profile"


def test_restored_volume_limit_is_inherited_from_checkpoint() -> None:
    """续跑不传量限时继承存档记录的值."""
    restored = {"volume_limit_pct": 0.25}

    inherited = resolve_execution_params(restored=restored)
    assert inherited.volume_limit_pct == pytest.approx(0.25)
    assert inherited.sources["volume_limit_pct"] == "checkpoint"


def test_commission_policy_takes_precedence_over_rate() -> None:
    """显式 commission_policy 优先于 commission_rate; 非 percent 口径 rate 视图为 0."""
    fixed = resolve_execution_params(
        commission_policy={"type": "fixed", "value": 3.0},
        commission_rate=0.0005,
    )
    assert fixed.commission_policy == {"type": "fixed", "value": 3.0}
    assert fixed.commission_rate == 0.0

    per_unit = resolve_execution_params(
        commission_policy={"type": "per_unit", "value": 0.01}
    )
    assert per_unit.commission_policy == {"type": "per_unit", "value": 0.01}
    assert per_unit.commission_rate == 0.0


def test_stamp_tax_rate_and_schedule_together_are_rejected() -> None:
    """显式固定税率与时间表同时传: 报错."""
    with pytest.raises(ValueError, match="不能同时传"):
        resolve_execution_params(
            stamp_tax_rate=0.001,
            stamp_tax_schedule=[("2008-09-19", 0.001)],
        )


def test_explicit_profile_schedule_beats_strategy_config_schedule() -> None:
    """显式传入的 broker_profile 模板时间表优先于 StrategyConfig 的时间表."""
    cfg = StrategyConfig(stamp_tax_schedule=[("2008-09-19", 0.002)])
    params = resolve_execution_params(
        broker_profile="cn_stock_standard",
        strategy_config=cfg,
    )

    assert params.stamp_tax_schedule == (
        (date(2008, 9, 19), 0.001),
        (date(2023, 8, 28), 0.0005),
    )
    assert params.stamp_tax_rate == pytest.approx(0.0005)
    assert params.sources["stamp_tax_schedule"] == "broker_profile"


def test_strategy_config_schedule_used_when_profile_has_no_schedule() -> None:
    """模板只有固定税率时, StrategyConfig 的时间表生效并决定固定税率视图."""
    profile = BrokerProfile(name="rate_only", stamp_tax_rate=0.0005)
    cfg = StrategyConfig(stamp_tax_schedule=[("2008-09-19", 0.002)])
    params = resolve_execution_params(broker_profile=profile, strategy_config=cfg)

    assert params.stamp_tax_schedule == ((date(2008, 9, 19), 0.002),)
    assert params.stamp_tax_rate == pytest.approx(0.002)
    assert params.sources["stamp_tax_schedule"] == "strategy_config"


def test_explicit_defaults_only_lists_explicit_fields() -> None:
    """审计用的 explicit_defaults 只收本次显式传入的字段."""
    params = resolve_execution_params(
        commission_rate=0.0003,
        slippage={"type": "fixed", "value": 0.1},
        broker_profile="cn_stock_standard",
    )

    assert set(params.explicit_defaults) == {"commission_rate", "slippage"}
    assert params.explicit_defaults["commission_rate"] == pytest.approx(0.0003)
    assert params.explicit_defaults["slippage"] == {"type": "fixed", "value": 0.1}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"commission_rate": -0.1},
        {"stamp_tax_rate": float("nan")},
        {"transfer_fee_rate": float("inf")},
        {"min_commission": -1.0},
        {"volume_limit_pct": -0.25},
        {"commission_policy": {"type": "bogus", "value": 1.0}},
        {"commission_policy": {"type": "percent", "value": -1.0}},
        {"slippage": {"type": "bogus", "value": 1.0}},
    ],
)
def test_invalid_explicit_values_rejected(kwargs: Dict[str, Any]) -> None:
    """越界/非法取值统一报 ValueError."""
    with pytest.raises(ValueError):
        resolve_execution_params(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"commission_rate": "abc"},
        {"min_commission": True},
        {"slippage": 0.001},
    ],
)
def test_invalid_explicit_types_rejected(kwargs: Dict[str, Any]) -> None:
    """类型错误统一报 TypeError(滑点裸数字同回测口径)."""
    with pytest.raises(TypeError):
        resolve_execution_params(**kwargs)


# ---- run_live paper 会话的新增显式参数 ---------------------------------------

_DAY1 = ["2023-08-25 09:31:00", "2023-08-25 09:32:00", "2023-08-25 09:33:00"]
_DAY2 = ["2023-08-29 09:31:00", "2023-08-29 09:32:00"]
_PRE_DAY1 = ["2023-08-24 09:31:00", "2023-08-24 09:32:00"]
_PRE_DAY2 = ["2023-08-25 09:31:00", "2023-08-25 09:32:00"]
_SCHEDULE = [("2008-09-19", 0.001), ("2023-08-28", 0.0005)]


def _instrument(symbol: str, asset_type: Any) -> Instrument:
    """构造一个整股可交易的标的."""
    return Instrument(
        symbol=symbol,
        asset_type=asset_type,
        multiplier=1.0,
        margin_ratio=1.0,
        tick_size=0.01,
        lot_size=1,
        option_type=None,
        strike_price=None,
        expiry_date=None,
    )


def _bars(symbol: str, stamps: List[str], volume: float = 1e9) -> List[Bar]:
    """价格恒为 10 的 bar 序列."""
    return [
        Bar(
            timestamp=int(pd.Timestamp(text, tz="Asia/Shanghai").value),
            open=10.0,
            high=10.0,
            low=10.0,
            close=10.0,
            volume=volume,
            symbol=symbol,
        )
        for text in stamps
    ]


class _BuyThenSellNextDay(Strategy):
    """首根 bar 买入 ``qty``; 下一个交易日第一根 bar 卖出(可选)."""

    def __init__(self) -> None:
        self.qty = 100_000.0
        self.sell_next_day = False
        self.trades: List[Any] = []
        self._bought = False
        self._first_day: Optional[Any] = None
        self._sold = False

    def on_bar(self, bar: Bar) -> None:
        day = (
            pd.Timestamp(int(bar.timestamp), unit="ns", tz="UTC")
            .tz_convert("Asia/Shanghai")
            .date()
        )
        if not self._bought:
            self._bought = True
            self._first_day = day
            self.buy(bar.symbol, self.qty)
            return
        if self.sell_next_day and not self._sold and day != self._first_day:
            self._sold = True
            self.sell(bar.symbol, self.qty)

    def on_trade(self, trade: Any) -> None:
        self.trades.append(trade)


def _make(sell_next_day: bool = False, qty: float = 100_000.0) -> _BuyThenSellNextDay:
    strat = _BuyThenSellNextDay()
    strat.sell_next_day = sell_next_day
    strat.qty = qty
    return strat


def _run_live(
    *,
    strategy: Optional[_BuyThenSellNextDay] = None,
    stamps: Optional[List[str]] = None,
    asset_type: Any = AssetType.Stock,
    **params: Any,
) -> _BuyThenSellNextDay:
    """跑一个 replay paper 会话, 返回带成交记录的策略实例."""
    symbol = "PAPER_A"
    strat = strategy or _BuyThenSellNextDay()
    run_live(
        strategy_cls=strat,
        instruments=[_instrument(symbol, asset_type)],
        broker="replay",
        trading_mode="paper",
        gateway_options={"bars": _bars(symbol, stamps or _DAY1)},
        cash=10_000_000.0,
        show_progress=False,
        duration="60s",
        **params,
    )
    assert strat.trades, "paper 会话未产生成交"
    return strat


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        ({"type": "fixed", "value": 3.0}, 3.0),
        ({"type": "per_unit", "value": 0.001}, 100.0),
        ({"type": "percent", "value": 0.0002}, 200.0),
    ],
)
def test_run_live_commission_policy_applies(
    policy: Dict[str, Any], expected: float
) -> None:
    """run_live 的 commission_policy 三种口径都作用于 paper 股票成交."""
    trade = _run_live(
        commission_policy=policy,
        transfer_fee_rate=0.0,
        min_commission=0.0,
    ).trades[0]

    assert float(trade.commission) == pytest.approx(expected)


def test_run_live_stamp_tax_schedule_looks_up_trade_date() -> None:
    """run_live 的 stamp_tax_schedule 按成交日查表: 08-25 卖 0.1%, 08-29 卖 0.05%."""
    post = _run_live(
        strategy=_make(sell_next_day=True),
        stamps=_DAY1 + _DAY2,
        commission_rate=0.0,
        transfer_fee_rate=0.0,
        min_commission=0.0,
        stamp_tax_schedule=_SCHEDULE,
    )
    assert len(post.trades) == 2
    assert float(post.trades[0].commission) == pytest.approx(0.0)
    assert float(post.trades[1].commission) == pytest.approx(1_000_000.0 * 0.0005)

    pre = _run_live(
        strategy=_make(sell_next_day=True),
        stamps=_PRE_DAY1 + _PRE_DAY2,
        commission_rate=0.0,
        transfer_fee_rate=0.0,
        min_commission=0.0,
        stamp_tax_schedule=_SCHEDULE,
    )
    assert float(pre.trades[1].commission) == pytest.approx(1_000_000.0 * 0.001)


def test_run_live_strategy_config_supplies_fees() -> None:
    """strategy_config 的执行成本字段作为 paper 会话默认值, 显式参数优先."""
    cfg = StrategyConfig(
        commission_rate=0.0001,
        transfer_fee_rate=0.0,
        min_commission=0.0,
    )
    from_config = _run_live(strategy_config=cfg).trades[0]
    assert float(from_config.commission) == pytest.approx(100.0)

    overridden = _run_live(strategy_config=cfg, commission_rate=0.0002).trades[0]
    assert float(overridden.commission) == pytest.approx(200.0)

    # broker_profile 模板优先于 strategy_config
    from_profile = _run_live(
        broker_profile="cn_stock_standard",
        strategy_config=StrategyConfig(
            commission_rate=0.0001,
            transfer_fee_rate=0.0,
            min_commission=0.0,
            slippage={"type": "fixed", "value": 0.5},
        ),
    ).trades[0]
    notional = 100_000 * float(from_profile.price)
    assert float(from_profile.price) == pytest.approx(10.002)
    assert float(from_profile.commission) == pytest.approx(
        notional * (0.0003 + 0.00001)
    )


@pytest.mark.parametrize(
    "params",
    [
        {"commission_policy": {"type": "percent", "value": 0.0001}},
        {"stamp_tax_schedule": _SCHEDULE},
        {"strategy_config": StrategyConfig()},
    ],
)
def test_broker_live_rejects_new_paper_params(params: Dict[str, Any]) -> None:
    """broker_live 传 commission_policy / stamp_tax_schedule / strategy_config 报错."""
    with pytest.raises(ValueError, match="paper"):
        run_live(
            strategy_cls=_BuyThenSellNextDay(),
            instruments=[_instrument("PAPER_A", AssetType.Stock)],
            broker="replay",
            trading_mode="broker_live",
            gateway_options={"bars": _bars("PAPER_A", _DAY1)},
            duration="60s",
            **params,
        )


def test_run_live_and_backtest_agree_on_fixed_commission_policy() -> None:
    """同一 fixed 佣金策略在 paper 与回测中产生相同手续费."""
    policy = {"type": "fixed", "value": 3.0}
    paper_trade = _run_live(
        strategy=_make(qty=1000),
        commission_policy=policy,
    ).trades[0]
    bars = _bars("PAPER_A", _DAY1)[:1]
    frame = pd.DataFrame(
        {
            "timestamp": [
                pd.Timestamp(int(bar.timestamp), unit="ns", tz="UTC") for bar in bars
            ],
            "open": [bar.open for bar in bars],
            "high": [bar.high for bar in bars],
            "low": [bar.low for bar in bars],
            "close": [bar.close for bar in bars],
            "volume": [bar.volume for bar in bars],
            "symbol": ["PAPER_A"] * len(bars),
        }
    )
    strat = _BuyThenSellNextDay()
    strat.qty = 1000
    result = run_backtest(
        data=frame,
        strategy=strat,
        symbols="PAPER_A",
        initial_cash=10_000_000.0,
        fill_policy=CurrentClose(),
        show_progress=False,
        commission_policy=policy,
    )
    backtest_trade = result.executions[0]

    assert float(paper_trade.commission) == pytest.approx(
        float(backtest_trade.commission)
    )
    assert float(paper_trade.price) == pytest.approx(float(backtest_trade.price))


# ---- 续跑: StrategyConfig 优先于 checkpoint 存档 ------------------------------

_SYMBOL = "600000.SH"


def _resume_frame(start: str) -> pd.DataFrame:
    ts = pd.date_range(f"{start} 10:00", periods=3, freq="1D", tz="Asia/Shanghai")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": 1_000_000,
            "symbol": _SYMBOL,
        }
    )


class _BuyOnJan10(Strategy):
    def on_bar(self, bar: Bar) -> None:
        if str(bar.timestamp_iso)[:10] == "2025-01-10":
            self.buy(bar.symbol, 100)


def test_resume_strategy_config_beats_checkpoint_saved_fees(tmp_path: Path) -> None:
    """续跑传 config.strategy_config 时其费率优先于存档里上次的费率."""
    phase1 = run_backtest(
        data=_resume_frame("2025-01-02"),
        strategy=_BuyOnJan10,
        symbols=_SYMBOL,
        config=BacktestConfig(strategy_config=StrategyConfig(initial_cash=1_000_000.0)),
        commission_rate=0.0003,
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

    resumed = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data=_resume_frame("2025-01-10"),
        symbols=_SYMBOL,
        config=BacktestConfig(strategy_config=StrategyConfig(commission_rate=0.0002)),
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    rows = resumed.executions_df
    assert len(rows) == 1
    # 100 股 × 10 元 × 0.0002 = 0.2(存档里的 0.0003 不再生效)
    assert float(rows.iloc[0]["commission"]) == pytest.approx(0.2)
    resolved = resumed.resolved_config
    assert resolved is not None
    assert resolved["commission_policy"] == {"type": "percent", "value": 0.0002}
    assert resolved["execution_param_sources"]["commission_rate"] == "strategy_config"


def test_resolved_config_records_execution_param_sources() -> None:
    """resolved_config 记录每个执行参数的解析来源, 便于审计."""
    base = run_backtest(
        data=_resume_frame("2025-01-02"),
        strategy=_BuyOnJan10,
        symbols=_SYMBOL,
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    assert base.resolved_config is not None
    assert set(base.resolved_config["execution_param_sources"].values()) == {"default"}

    explicit = run_backtest(
        data=_resume_frame("2025-01-02"),
        strategy=_BuyOnJan10,
        symbols=_SYMBOL,
        config=BacktestConfig(strategy_config=StrategyConfig(initial_cash=1_000_000.0)),
        commission_rate=0.0003,
        broker_profile="cn_stock_standard",
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    assert explicit.resolved_config is not None
    sources = explicit.resolved_config["execution_param_sources"]
    assert sources["commission_rate"] == "explicit"
    assert sources["stamp_tax_rate"] == "broker_profile"
    assert sources["stamp_tax_schedule"] == "broker_profile"
    assert sources["transfer_fee_rate"] == "broker_profile"
    assert sources["min_commission"] == "broker_profile"
    assert sources["slippage"] == "broker_profile"
    assert sources["volume_limit_pct"] == "broker_profile"
