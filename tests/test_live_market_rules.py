"""实盘统一走 MarketRulesConfig / BrokerProfile 与规则解析器."""

from typing import Any, Dict, List

import pandas as pd
import pytest
from akquant import (
    AssetType,
    Bar,
    CNStockRules,
    Instrument,
    MarketRulesConfig,
    Strategy,
    run_live,
)
from akquant.rules import MarketRulesResolver, TradeState


def _bars(symbol: str, price: float = 10.0) -> List[Bar]:
    """构造两根分钟线, 供 replay 行情源回放."""
    stamps = pd.date_range(
        "2025-01-02 09:35", periods=2, freq="1min", tz="Asia/Shanghai"
    )
    return [
        Bar(
            timestamp=int(ts.value),
            open=price,
            high=price,
            low=price,
            close=price,
            volume=1000.0,
            symbol=symbol,
        )
        for ts in stamps
    ]


def _instrument(symbol: str) -> Instrument:
    """构造未显式设置数量规则的标的."""
    return Instrument(
        symbol=symbol,
        asset_type=AssetType.Stock,
        multiplier=1.0,
        margin_ratio=1.0,
        tick_size=0.01,
        lot_size=100.0,
    )


class _FirstBarOrder(Strategy):
    """第一根 K 线下一笔买单, 并记录订单状态."""

    def __init__(self, quantity: float = 100.0) -> None:
        super().__init__()
        self.quantity = quantity
        self.orders: Dict[str, Any] = {}

    def on_bar(self, bar: Bar) -> None:
        if not getattr(self, "_sent", False):
            self._sent = True
            self.buy(bar.symbol, self.quantity)

    def on_order(self, order: Any) -> None:
        self.orders[str(order.id)] = order


def _run(strategy: Strategy, symbol: str, **kwargs: Any) -> None:
    """用 replay paper 跑一段短会话."""
    run_live(
        strategy_cls=strategy,
        instruments=[_instrument(symbol)],
        broker="replay",
        trading_mode="paper",
        gateway_options={"bars": _bars(symbol)},
        cash=1_000_000.0,
        show_progress=False,
        duration="60s",
        **kwargs,
    )


def test_live_market_rules_rejects_below_min_quantity() -> None:
    """科创板买入 100 股被数量规则预检拒单."""
    strategy = _FirstBarOrder(100)
    _run(
        strategy,
        "688001.SH",
        market_rules=MarketRulesConfig(rule_tables=(CNStockRules(),)),
    )
    order = next(iter(strategy.orders.values()))
    assert str(order.status).lower().endswith("rejected")
    assert "quantity rule" in str(order.reject_reason or "").lower()


def test_live_market_rules_allows_odd_lot_step_one() -> None:
    """科创板 201 股满足 200 起、步长 1, 正常成交."""
    strategy = _FirstBarOrder(201)
    _run(
        strategy,
        "688001.SH",
        market_rules=MarketRulesConfig(rule_tables=(CNStockRules(),)),
    )
    order = next(iter(strategy.orders.values()))
    assert str(order.status).lower().endswith("filled"), (
        order.status,
        order.reject_reason,
    )


def test_live_market_rules_trade_state_rejects() -> None:
    """当日交易状态不可交易时预检拒单."""
    strategy = _FirstBarOrder(100)
    _run(
        strategy,
        "600000.SH",
        market_rules=MarketRulesConfig(
            state_provider=lambda symbol, ts: TradeState(
                tradeable=False, reason="halted"
            )
        ),
    )
    order = next(iter(strategy.orders.values()))
    assert str(order.status).lower().endswith("rejected")
    assert "trade state" in str(order.reject_reason or "").lower()


def test_live_snapshot_and_resolver_are_injected() -> None:
    """策略侧拿到解析后的标的快照、解析器与配置对象."""
    seen: List[Any] = []

    class _Probe(Strategy):
        def on_bar(self, bar: Bar) -> None:
            if not seen:
                seen.append(self.get_instrument(bar.symbol))
                seen.append(self.market_rules_resolver)
                seen.append(self.market_rules)

    _run(
        _Probe(),
        "688001.SH",
        market_rules=MarketRulesConfig(rule_tables=(CNStockRules(),)),
    )
    snapshot = seen[0]
    assert snapshot.min_quantity == 200.0
    assert snapshot.quantity_step == 1.0
    assert snapshot.sellable_after_days == 1
    assert isinstance(seen[1], MarketRulesResolver)
    assert isinstance(seen[2], MarketRulesConfig)


def test_live_rejects_removed_board_rules_kwarg() -> None:
    """旧 board_rules 参数报 TypeError 并提示改用 market_rules."""
    with pytest.raises(TypeError, match="market_rules"):
        _run(_FirstBarOrder(100), "600000.SH", board_rules="cn_stock")


def test_live_rejects_invalid_market_rules_type() -> None:
    """market_rules 不是 MarketRulesConfig 时报 TypeError."""
    with pytest.raises(TypeError, match="MarketRulesConfig"):
        _run(_FirstBarOrder(100), "600000.SH", market_rules="cn_stock")


def test_live_rejects_unknown_broker_profile_before_registration() -> None:
    """未知 broker_profile 在注册标的前即报 ValueError."""
    with pytest.raises(ValueError):
        _run(_FirstBarOrder(100), "600000.SH", broker_profile="no_such_profile")


def test_live_resolution_failure_raises_before_registration() -> None:
    """规则解析失败在注册标的前抛出, 不留下半登记的合约."""
    from typing import cast

    from akquant.live._runner import LiveRunner

    class _RecordingEngine:
        def __init__(self) -> None:
            self.registered: List[Any] = []

        def set_timezone_name(self, *args: Any) -> None:
            pass

        def add_data(self, *args: Any) -> None:
            pass

        def set_cash(self, *args: Any) -> None:
            pass

        def add_instrument(self, instrument: Any) -> None:
            self.registered.append(instrument)

    class _RaisingRuleTable:
        def resolve_rule(self, symbol: str, timestamp: Any) -> Any:
            raise ValueError("rule table failed")

    runner = LiveRunner(
        strategy_cls=_FirstBarOrder,
        instruments=[_instrument("600000.SH")],
        broker="replay",
        trading_mode="paper",
        market_rules=MarketRulesConfig(rule_tables=(_RaisingRuleTable(),)),
    )
    engine = _RecordingEngine()
    runner.engine = cast(Any, engine)
    with pytest.raises(ValueError, match="rule table failed"):
        runner.run(cash=1_000_000.0)
    assert engine.registered == []


def test_live_broker_profile_resolves_cost_and_execution() -> None:
    """实盘显式 broker_profile 解析到品种规格并正常跑通 paper 会话."""
    from akquant.live._runner import _resolve_live_instrument_specs
    from akquant.rules import resolve_broker_profile

    profile = resolve_broker_profile("cn_stock_standard")
    specs = _resolve_live_instrument_specs(
        [_instrument("600000.SH")],
        market_rules=MarketRulesConfig(),
        broker_profile=profile,
        timezone="Asia/Shanghai",
    )
    spec = specs["600000.SH"]
    assert spec.cost.commission_rate == pytest.approx(0.0003)
    assert spec.cost.min_commission == pytest.approx(5.0)
    assert spec.execution.slippage == {"type": "percent", "value": 0.0002}
    assert spec.execution.volume_limit_pct == pytest.approx(0.2)
    assert spec.sources["commission_rate"] == "broker_profile"
    strategy = _FirstBarOrder(100)
    _run(strategy, "600000.SH", broker_profile="cn_stock_standard")
    order = next(iter(strategy.orders.values()))
    assert str(order.status).lower().endswith("filled")


def test_live_paper_applies_per_instrument_validation_flags() -> None:
    """实盘 paper 注册的标的带解析后的校验开关与板块."""
    from akquant.live._runner import _resolve_live_instrument_specs
    from akquant.rules import InstrumentSpec

    inst = _instrument("688001.SH")
    specs = _resolve_live_instrument_specs(
        [inst],
        market_rules=MarketRulesConfig(),
        timezone="Asia/Shanghai",
    )
    assert isinstance(specs["688001.SH"], InstrumentSpec)
    strategy = _FirstBarOrder(100)
    _run(strategy, "688001.SH", market_rules=MarketRulesConfig())
    order = next(iter(strategy.orders.values()))
    assert str(order.status).lower().endswith("filled"), (
        order.status,
        order.reject_reason,
    )


def test_live_paper_applies_run_level_tick_validation_off_to_instrument() -> None:
    """实盘 paper 注册的标的带解析后的校验开关: 运行级关闭 tick 校验后放行."""

    class _MisalignedBuy(_FirstBarOrder):
        def on_bar(self, bar: Bar) -> None:
            if getattr(self, "_sent", False):
                return
            self._sent = True
            self.buy(bar.symbol, 100, price=10.005)

    rejected = _MisalignedBuy(100)
    _run(rejected, "600000.SH")
    rejected_order = next(iter(rejected.orders.values()))
    assert str(rejected_order.status).lower().endswith("rejected")
    assert "tick size" in str(rejected_order.reject_reason or "")

    filled = _MisalignedBuy(100)
    _run(filled, "600000.SH", market_rules=MarketRulesConfig(enforce_tick_size=False))
    filled_order = next(iter(filled.orders.values()))
    assert str(filled_order.status).lower().endswith("filled"), (
        filled_order.status,
        filled_order.reject_reason,
    )


def test_live_paper_prebuilt_explicit_price_limit_off_allows_limit_up_fill() -> None:
    """实盘 paper: 预构建 Instrument 显式关闭涨跌停校验时行情涨停列不拦买单."""
    symbol = "600000.SH"
    stamps = pd.date_range(
        "2025-01-02 09:35", periods=2, freq="1min", tz="Asia/Shanghai"
    )
    bars = [
        Bar(
            timestamp=int(ts.value),
            open=11.0,
            high=11.0,
            low=11.0,
            close=11.0,
            volume=1000.0,
            symbol=symbol,
            extra={"limit_up": 11.0, "limit_down": 9.0},
        )
        for ts in stamps
    ]

    def _run_with(inst: Instrument) -> _FirstBarOrder:
        strategy = _FirstBarOrder(100)
        run_live(
            strategy_cls=strategy,
            instruments=[inst],
            broker="replay",
            trading_mode="paper",
            gateway_options={"bars": bars},
            cash=1_000_000.0,
            show_progress=False,
            duration="60s",
        )
        return strategy

    blocked = _run_with(_instrument(symbol))
    assert not any(
        str(order.status).lower().endswith("filled")
        for order in blocked.orders.values()
    )

    allowed = _run_with(
        Instrument(
            symbol=symbol,
            asset_type=AssetType.Stock,
            multiplier=1.0,
            margin_ratio=1.0,
            tick_size=0.01,
            lot_size=100.0,
            enforce_price_limit=False,
        )
    )
    order = next(iter(allowed.orders.values()))
    assert str(order.status).lower().endswith("filled"), (
        order.status,
        order.reject_reason,
    )
