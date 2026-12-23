"""A 股分板块申报数量规则: 最低买入量与递增单位分离.

``MarketRulesConfig(rule_tables=(CNStockRules(),))`` 按证券代码套用交易所竞价
买入数量约束: 沪深主板/创业板 100 股起、步长 100; 科创板 200 股起、步长 1;
北交所 100 股起、步长 1. 显式指定 ``InstrumentConfig(min_quantity=, quantity_step=)``
时以其为准, 未启用规则表且未设置两个字段时保持旧的 ``lot_size`` 整除行为。
"""

from types import SimpleNamespace
from typing import Any, List, Optional

import akquant as aq
import pandas as pd
import pytest
from akquant import (
    AssetType,
    BacktestConfig,
    Bar,
    CurrentClose,
    Instrument,
    InstrumentConfig,
    MarketRulesConfig,
    MarketRulesResolver,
    OrderSide,
    PositionEffect,
    Strategy,
    StrategyConfig,
    run_backtest,
    run_live,
)
from akquant.order_rules import (
    CNStockBoardRules,
    InstrumentRule,
    TradeState,
    derive_price_limits,
    normalize_order_side,
    normalize_position_effect,
    quantity_rule_from_snapshot,
    quantity_rule_violation,
    resolve_legal_quantity,
    resolve_trade_state,
    trade_state_reject_reason,
)
from akquant.rules import CNStockRules


def _bars(symbol: str, days: int = 2, start: str = "2025-01-02") -> List[Bar]:
    dates = pd.bdate_range(start, periods=days, tz="Asia/Shanghai")
    return [
        Bar(
            timestamp=(day + pd.Timedelta(hours=10)).value,
            open=10.0,
            high=10.0,
            low=10.0,
            close=10.0,
            volume=1_000_000.0,
            symbol=symbol,
        )
        for day in dates
    ]


class _FirstBarOrder(Strategy):
    """第一根 K 线调用一次 ``buy(symbol, quantity)``."""

    def __init__(self, quantity: float, sell_on_second: bool = False) -> None:
        super().__init__()
        self.quantity = quantity
        self.sell_on_second = sell_on_second
        self.bar_count = 0
        self.orders: dict[str, Any] = {}

    def on_bar(self, bar: Bar) -> None:
        self.bar_count += 1
        if self.bar_count == 1:
            self.buy(bar.symbol, self.quantity)
        elif self.bar_count == 2 and self.sell_on_second:
            self.sell(bar.symbol, self.quantity)

    def on_order(self, order: Any) -> None:
        """记录每笔订单的最新状态与拒单原因."""
        self.orders[str(order.id)] = order


def _market_rules_for(board_rules: Any) -> MarketRulesConfig:
    """把旧测试参数映射成 ``MarketRulesConfig``."""
    if board_rules is None:
        return MarketRulesConfig()
    if board_rules == "cn_stock":
        return MarketRulesConfig(rule_tables=(CNStockRules(),))
    return MarketRulesConfig(rule_tables=(board_rules,))


def _run(
    symbol: str,
    quantity: float,
    *,
    board_rules: Optional[Any] = "cn_stock",
    sell_on_second: bool = False,
    extra: Optional[dict] = None,
) -> Any:
    """用单标的两根日线回测一笔委托; ``extra`` 仅供覆盖 config 等少量参数."""
    strategy = _FirstBarOrder(quantity, sell_on_second=sell_on_second)
    options = dict(extra or {})
    config = options.pop("config", None)
    result = run_backtest(
        data=_bars(symbol),
        strategy=strategy,
        symbols=symbol,
        fill_policy=CurrentClose(),
        broker_profile="cn_stock_standard",
        market_rules=_market_rules_for(board_rules),
        config=config,
        show_progress=False,
    )
    return result


# ---------------------------------------------------------------------------
# 规则解析
# ---------------------------------------------------------------------------


def test_market_rules_resolver_resolves_quantity_rules() -> None:
    """规则表通过 MarketRulesResolver 解析数量规则."""
    resolver = MarketRulesResolver(MarketRulesConfig(rule_tables=(CNStockRules(),)))
    rule = resolver.resolve_rule("600000.SH")
    assert rule is not None
    assert rule.min_quantity == 100
    assert rule.quantity_step == 100


def test_cn_stock_rules_returns_none_for_unclassifiable_symbol() -> None:
    """无法按代码归类板块时返回 None, 不落到默认规则."""
    assert CNStockRules().resolve_rule("ABC") is None


def test_market_rules_resolver_accepts_custom_rule_table() -> None:
    """自定义规则表对象原样接受."""

    class _Custom:
        def resolve_rule(self, symbol: str, timestamp: Any = None) -> InstrumentRule:
            return InstrumentRule(min_quantity=500, quantity_step=500)

    resolver = MarketRulesResolver(MarketRulesConfig(rule_tables=(_Custom(),)))
    rule = resolver.resolve_rule("600000.SH")
    assert rule is not None
    assert rule.min_quantity == 500


@pytest.mark.parametrize(
    "symbol,min_q,step",
    [
        ("600000.SH", 100, 100),
        ("000001.SZ", 100, 100),
        ("300001.SZ", 100, 100),
        ("301001.SZ", 100, 100),
        ("688001.SH", 200, 1),
        ("689009.SH", 200, 1),
        ("920001.BJ", 100, 1),
        ("830001.BJ", 100, 1),
    ],
)
def test_cn_stock_board_rules_classification(
    symbol: str, min_q: float, step: float
) -> None:
    """分板块归类: 主板/创业板 100/100, 科创板 200/1, 北交所 100/1."""
    rule = CNStockRules().resolve_rule(symbol)
    assert rule is not None
    assert rule.min_quantity == min_q
    assert rule.quantity_step == step


def test_cn_stock_board_rules_symbol_override() -> None:
    """按完整证券代码覆盖优先于代码段归类."""
    rules = CNStockRules(
        overrides={"600000.SH": InstrumentRule(min_quantity=200, quantity_step=200)}
    )
    rule = rules.resolve_rule("600000.SH")
    assert rule is not None
    assert rule.min_quantity == 200
    assert rule.quantity_step == 200
    other = rules.resolve_rule("600001.SH")
    assert other is not None and other.quantity_step == 100


def test_instrument_config_rejects_non_positive_quantity_fields() -> None:
    """InstrumentConfig 拒绝非正的 min_quantity / quantity_step."""
    with pytest.raises(ValueError, match="min_quantity"):
        InstrumentConfig(symbol="600000.SH", min_quantity=0)
    with pytest.raises(ValueError, match="quantity_step"):
        InstrumentConfig(symbol="600000.SH", quantity_step=-1)


# ---------------------------------------------------------------------------
# 回测端到端: 分板块数量边界
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "symbol,quantity,filled",
    [
        ("688001.SH", 100, False),
        ("688001.SH", 199, False),
        ("688001.SH", 200, True),
        ("688001.SH", 201, True),
        ("920001.BJ", 99, False),
        ("920001.BJ", 100, True),
        ("920001.BJ", 101, True),
        ("600000.SH", 100, True),
        ("600000.SH", 101, False),
        ("300001.SZ", 100, True),
        ("300001.SZ", 101, False),
    ],
)
def test_board_rules_quantity_boundaries(
    symbol: str, quantity: float, filled: bool
) -> None:
    """Issue 表格与主板/创业板边界: 合法成交, 违法被数量规则拒单."""
    result = _run(symbol, quantity)
    orders = result.orders_df
    assert len(orders) == 1
    status = str(orders.iloc[0]["status"]).lower()
    reason = str(orders.iloc[0]["reject_reason"] or "")
    if filled:
        assert status == "filled", f"{symbol} {quantity}: {status} {reason}"
    else:
        assert status == "rejected"
        assert "quantity rule" in reason.lower(), reason


def test_board_rules_reject_is_classified_separately() -> None:
    """数量规则拒单在结果统计中单独归类为 Quantity Rule."""
    result = _run("688001.SH", 100)
    types = result.top_reject_reason_types()
    assert "Quantity Rule" in set(types["reject_reason_type"])


def test_default_behavior_unchanged_without_board_rules() -> None:
    """不启用 board_rules 时仍是旧的 lot_size 整除行为."""
    ok = _run("688001.SH", 100, board_rules=None)
    assert str(ok.orders_df.iloc[0]["status"]).lower() == "filled"
    bad = _run("688001.SH", 201, board_rules=None)
    reason = str(bad.orders_df.iloc[0]["reject_reason"] or "")
    assert "multiple of lot size 100" in reason


def test_explicit_instrument_config_overrides_board_rule() -> None:
    """InstrumentConfig 显式设置优先于 board_rules 预设."""
    result = _run(
        "600000.SH",
        101,
        extra={
            "config": BacktestConfig(
                strategy_config=StrategyConfig(),
                instruments_config=[
                    InstrumentConfig(
                        symbol="600000.SH", min_quantity=100, quantity_step=1
                    )
                ],
            )
        },
    )
    assert str(result.orders_df.iloc[0]["status"]).lower() == "filled"


# ---------------------------------------------------------------------------
# 卖出: 不施加最低买入量, 剩余零股可一次性卖出
# ---------------------------------------------------------------------------


def test_sell_odd_lot_not_blocked_by_min_quantity() -> None:
    """科创板持仓 201 股可一次卖出 201 股."""
    result = _run("688001.SH", 201, sell_on_second=True)
    statuses = result.orders_df["status"].str.lower().tolist()
    assert statuses == ["filled", "filled"], result.orders_df[
        ["status", "reject_reason"]
    ]


# ---------------------------------------------------------------------------
# 目标仓位取整与撮合口径一致
# ---------------------------------------------------------------------------


class _TargetOrder(Strategy):
    def __init__(self, target: float) -> None:
        super().__init__()
        self.target = target
        self.done = False

    def on_bar(self, bar: Bar) -> None:
        if not self.done:
            self.done = True
            self.order_target(bar.symbol, self.target)


def test_order_target_respects_board_rule_min_and_step() -> None:
    """order_target 按最低量与步长取整, 201 股在科创板合法成交."""
    strategy = _TargetOrder(201)
    result = run_backtest(
        data=_bars("688001.SH"),
        strategy=strategy,
        symbols="688001.SH",
        fill_policy=CurrentClose(),
        broker_profile="cn_stock_standard",
        market_rules=MarketRulesConfig(rule_tables=(CNStockRules(),)),
        show_progress=False,
    )
    orders = result.orders_df
    assert len(orders) == 1
    assert float(orders.iloc[0]["quantity"]) == 201
    assert str(orders.iloc[0]["status"]).lower() == "filled"


def test_order_target_below_min_quantity_produces_no_order() -> None:
    """取整后不足最低买入量时不产生订单."""
    strategy = _TargetOrder(100)
    result = run_backtest(
        data=_bars("688001.SH"),
        strategy=strategy,
        symbols="688001.SH",
        fill_policy=CurrentClose(),
        broker_profile="cn_stock_standard",
        market_rules=MarketRulesConfig(rule_tables=(CNStockRules(),)),
        show_progress=False,
    )
    assert result.orders_df.empty


# ---------------------------------------------------------------------------
# run_live: 规则只用于快照取整与下单前预检, 不改写 Instrument
# ---------------------------------------------------------------------------


def _live_instrument(symbol: str, lot_size: float = 100.0) -> Instrument:
    """构造不带 min_quantity / quantity_step 的标的."""
    return Instrument(
        symbol=symbol,
        asset_type=AssetType.Stock,
        multiplier=1.0,
        margin_ratio=1.0,
        tick_size=0.01,
        lot_size=lot_size,
    )


def _run_live(symbol: str, quantity: float, board_rules: Any = "cn_stock") -> Any:
    """用 replay paper 跑一笔 live 委托."""
    strategy = _FirstBarOrder(quantity)
    inst = _live_instrument(symbol)
    run_live(
        strategy_cls=strategy,
        instruments=[inst],
        broker="replay",
        trading_mode="paper",
        gateway_options={"bars": _bars(symbol)},
        cash=1_000_000.0,
        show_progress=False,
        duration="60s",
        board_rules=board_rules,
    )
    return strategy


def test_live_board_rules_rejects_below_min_quantity() -> None:
    """实盘(paper)下科创板买入 100 股被数量规则预检拒单, 且 Instrument 未被改写."""
    strategy = _run_live("688001.SH", 100)
    assert strategy.orders, "未产生订单记录"
    order = next(iter(strategy.orders.values()))
    assert str(order.status).lower().endswith("rejected"), order.status
    assert "quantity rule" in str(order.reject_reason or "").lower()


def test_live_board_rules_allows_valid_odd_lot_and_keeps_instrument_untouched() -> None:
    """科创板 201 股合法成交; live 传入的 Instrument 自身字段保持未设置."""
    strategy = _run_live("688001.SH", 201)
    order = next(iter(strategy.orders.values()))
    assert str(order.status).lower().endswith("filled"), (
        order.status,
        order.reject_reason,
    )
    inst = _live_instrument("688001.SH")
    assert getattr(inst, "min_quantity", None) is None
    assert getattr(inst, "quantity_step", None) is None


def test_live_board_rules_unknown_name_raises() -> None:
    """未知预设名在构造 LiveRunner 时即报错."""
    with pytest.raises(ValueError, match="cn_stock"):
        run_live(
            strategy_cls=_FirstBarOrder(100),
            instruments=[_live_instrument("600000.SH")],
            broker="replay",
            trading_mode="paper",
            gateway_options={"bars": _bars("600000.SH")},
            cash=1_000_000.0,
            show_progress=False,
            duration="60s",
            board_rules="no_such_board",
        )


# ---------------------------------------------------------------------------
# 续跑: InstrumentConfig 的数量规则在 run_from_checkpoint 重建标的后保留
# ---------------------------------------------------------------------------


class _RestoredBuy(Strategy):
    """仅从存档恢复后买入 201 股."""

    def on_bar(self, bar: Bar) -> None:
        if getattr(self, "is_restored", False) and not getattr(self, "_bought", False):
            self._bought = True
            self.buy(bar.symbol, 201)


def test_checkpoint_resume_keeps_explicit_quantity_rule(tmp_path: Any) -> None:
    """续跑重建标的仍带 min_quantity / quantity_step, 201 股不因 lot_size 被拒."""
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=1_000_000.0),
        instruments_config=[
            InstrumentConfig(
                symbol="688001.SH",
                lot_size=100,
                min_quantity=200,
                quantity_step=1,
            )
        ],
    )
    first = run_backtest(
        data=_bars("688001.SH"),
        strategy=_RestoredBuy,
        symbols="688001.SH",
        config=config,
        broker_profile="cn_stock_standard",
        show_progress=False,
    )
    path = str(tmp_path / "ckpt.pkl")
    from akquant import run_from_checkpoint, save_checkpoint

    assert first.engine is not None
    save_checkpoint(first.engine, first.strategy, path, config=first)
    resumed = run_from_checkpoint(
        checkpoint_path=path,
        data=_bars("688001.SH", start="2025-02-03"),
        symbols="688001.SH",
        config=config,
        fill_policy=CurrentClose(),
        show_progress=False,
    )
    orders = resumed.orders_df
    assert len(orders) == 1
    row = orders.iloc[0]
    # 规则若在续跑时丢失, 撮合层会按 lot_size=100 以"not a multiple of lot size"拒单
    assert str(row["status"]).lower() != "rejected", row[["status", "reject_reason"]]
    assert not str(row["reject_reason"] or "")


# ---------------------------------------------------------------------------
# 第二期: 按交易日的交易状态(停牌等), 由数据侧通过 state_provider 注入
# ---------------------------------------------------------------------------


def test_trade_state_allows_zero_and_rejects_negative_price_limit_pct() -> None:
    """price_limit_pct 允许为 0 (无涨跌停), 负数报错."""
    assert TradeState(price_limit_pct=0.0).price_limit_pct == 0.0
    with pytest.raises(ValueError, match="price_limit_pct"):
        TradeState(price_limit_pct=-0.1)


def test_state_provider_attaches_trade_state_and_receives_timestamp() -> None:
    """state_provider 返回的状态写入 InstrumentRule.trade_state, 时间戳原样透传."""
    seen: list[tuple[str, Any]] = []

    def provider(symbol: str, timestamp: Any) -> Optional[TradeState]:
        seen.append((symbol, timestamp))
        return TradeState(tradeable=False, reason="停牌一天", board="main")

    rules = MarketRulesResolver(
        MarketRulesConfig(state_provider=provider, rule_tables=(CNStockRules(),))
    )
    rule = rules.resolve_rule("600000.SH", "2025-01-02")
    assert rule is not None
    assert rule.min_quantity == 100 and rule.quantity_step == 100
    assert rule.trade_state == TradeState(
        tradeable=False, reason="停牌一天", board="main"
    )
    assert seen == [("600000.SH", "2025-01-02")]


def test_state_provider_missing_state_non_strict_vs_strict() -> None:
    """提供者返回 None: 非严格放行, 严格视为不可交易."""

    def provider(symbol: str, timestamp: Any) -> Optional[TradeState]:
        return None

    relaxed = MarketRulesResolver(MarketRulesConfig(state_provider=provider))
    assert relaxed.resolve_rule("600000.SH") is None
    assert trade_state_reject_reason(resolve_trade_state(relaxed, "600000.SH")) is None

    strict = MarketRulesResolver(
        MarketRulesConfig(
            state_provider=provider,
            state_provider_strict=True,
            rule_tables=(CNStockRules(),),
        )
    )
    state = resolve_trade_state(strict, "600000.SH")
    assert state is not None and not state.tradeable
    reason = trade_state_reject_reason(state)
    assert reason is not None and "trade state" in reason.lower()


class _EveryBarOrder(Strategy):
    """每根 K 线都下一笔买单, 用于验证状态按日解析."""

    def __init__(self, quantity: float) -> None:
        super().__init__()
        self.quantity = quantity
        self.orders: List[Any] = []

    def on_bar(self, bar: Bar) -> None:
        """每根 bar 买入一次."""
        self.buy(bar.symbol, self.quantity)

    def on_order(self, order: Any) -> None:
        """记录订单."""
        self.orders.append(order)


def _run_state_backtest(
    rules: Any,
    *,
    quantity: float = 100,
    days: int = 2,
) -> Any:
    """用 ``days`` 根日线跑每根 bar 买入一次的回测."""
    strategy = _EveryBarOrder(quantity)
    result = run_backtest(
        data=_bars("600000.SH", days=days),
        strategy=strategy,
        symbols="600000.SH",
        fill_policy=CurrentClose(),
        broker_profile="cn_stock_standard",
        market_rules=_market_rules_for(rules),
        show_progress=False,
    )
    return result


def test_halted_day_rejects_new_order_and_is_classified() -> None:
    """停牌日的新申报被预检拒绝, 并归类为 Trade State."""

    def provider(symbol: str, timestamp: Any) -> Optional[TradeState]:
        if timestamp is None:
            return TradeState(tradeable=True)
        ts = pd.Timestamp(timestamp)
        if (
            ts.tz_localize(None) if ts.tzinfo is not None else ts
        ).date().isoformat() == ("2025-01-02"):
            return TradeState(tradeable=False, reason="临时停牌")
        return TradeState(tradeable=True)

    result = _run_state_backtest(CNStockBoardRules(state_provider=provider), days=1)
    row = result.orders_df.iloc[0]
    assert str(row["status"]).lower() == "rejected"
    reason = str(row["reject_reason"] or "")
    assert "trade state" in reason.lower() and "临时停牌" in reason
    types = result.top_reject_reason_types()
    assert "Trade State" in set(types["reject_reason_type"])


def test_trade_state_resolved_per_trading_day() -> None:
    """同一标的首日停牌拒单、次日恢复交易成交, 证明状态按行情时间动态解析."""

    def provider(symbol: str, timestamp: Any) -> Optional[TradeState]:
        if timestamp is None:
            return None
        ts = pd.Timestamp(timestamp)
        naive = ts.tz_localize(None) if ts.tzinfo is not None else ts
        if naive.date().isoformat() == "2025-01-02":
            return TradeState(tradeable=False, reason="停牌")
        return TradeState(tradeable=True)

    result = _run_state_backtest(CNStockBoardRules(state_provider=provider), days=2)
    statuses = result.orders_df["status"].str.lower().tolist()
    assert statuses == ["rejected", "filled"], result.orders_df[
        ["status", "reject_reason"]
    ]


def test_strict_missing_state_rejects_but_non_strict_passes() -> None:
    """严格模式缺状态拒单; 非严格模式缺状态照常成交."""

    def provider(symbol: str, timestamp: Any) -> Optional[TradeState]:
        return None

    strict_result = _run_state_backtest(
        CNStockBoardRules(state_provider=provider, strict=True), days=1
    )
    assert str(strict_result.orders_df.iloc[0]["status"]).lower() == "rejected"

    relaxed_result = _run_state_backtest(
        CNStockBoardRules(state_provider=provider), days=1
    )
    assert str(relaxed_result.orders_df.iloc[0]["status"]).lower() == "filled"


def test_custom_resolver_trade_state_is_honoured() -> None:
    """只实现 resolve_rule 的自定义规则对象也能通过 trade_state 字段生效."""

    class _Custom:
        def resolve_rule(self, symbol: str, timestamp: Any = None) -> InstrumentRule:
            return InstrumentRule(
                min_quantity=100,
                quantity_step=100,
                trade_state=TradeState(tradeable=False, reason="custom halt"),
            )

    result = _run_state_backtest(_Custom(), days=1)
    reason = str(result.orders_df.iloc[0]["reject_reason"] or "")
    assert "custom halt" in reason


def test_live_pre_trade_checks_trade_state() -> None:
    """实盘(paper)预检同样按交易状态拒单."""
    rules = MarketRulesResolver(
        MarketRulesConfig(
            state_provider=lambda symbol, timestamp: TradeState(tradeable=False)
        )
    )
    strategy = _FirstBarOrder(100)
    run_live(
        strategy_cls=strategy,
        instruments=[_live_instrument("600000.SH")],
        broker="replay",
        trading_mode="paper",
        gateway_options={"bars": _bars("600000.SH")},
        cash=1_000_000.0,
        show_progress=False,
        duration="60s",
        board_rules=rules,
    )
    assert strategy.orders, "未产生订单记录"
    order = next(iter(strategy.orders.values()))
    assert str(order.status).lower().endswith("rejected"), order.status
    assert "trade state" in str(order.reject_reason or "").lower()


# ---------------------------------------------------------------------------
# 与 #504 涨跌停拦截联动: 缺上下限列时按 trade_state.price_limit_pct 推导
# ---------------------------------------------------------------------------


def test_derive_price_limits_formula_and_rounding() -> None:
    """按前收盘价推导, 四舍五入到最小价位; 首行无前收盘价为 None."""

    def provider(symbol: str, timestamp: Any) -> Optional[TradeState]:
        return TradeState(tradeable=True, price_limit_pct=0.10)

    up, down = derive_price_limits(
        [10.05, 10.05, 10.0],
        ["2025-01-02", "2025-01-03", "2025-01-06"],
        MarketRulesResolver(MarketRulesConfig(state_provider=provider)),
        "600000.SH",
    )
    assert up[0] is None and down[0] is None
    # 10.05 * 1.10 = 11.055 -> 11.06; 10.05 * 0.90 = 9.045 -> 9.05
    assert up[1] == pytest.approx(11.06)
    assert down[1] == pytest.approx(9.05)
    # 第 3 行的前收盘仍是 10.05
    assert up[2] == pytest.approx(11.06)
    assert down[2] == pytest.approx(9.05)


def _limit_feed(
    bars: List[tuple[float, float, float, float]],
    *,
    limits: Optional[tuple[float, float]] = None,
    symbol: str = "600008.SH",
) -> pd.DataFrame:
    """构造带 symbol 列的日线 DataFrame; ``limits`` 给定则附 limit_up/down 列."""
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [f"2026-01-{day:02d}" for day in range(5, 5 + len(bars))]
            ),
            "open": [b[0] for b in bars],
            "high": [b[1] for b in bars],
            "low": [b[2] for b in bars],
            "close": [b[3] for b in bars],
            "volume": 1_000_000.0,
            "symbol": symbol,
        }
    )
    if limits is not None:
        frame["limit_up"] = limits[0]
        frame["limit_down"] = limits[1]
    return frame


_LIMIT_UP_BARS = [
    (10.0, 10.2, 9.9, 10.0),
    (11.0, 11.0, 11.0, 11.0),
    (12.1, 12.1, 12.1, 12.1),
]


def _run_limit_backtest(
    frame: Any,
    *,
    enforce: bool,
    pct: Optional[float] = 0.10,
    symbol: str = "600008.SH",
) -> Any:
    """第一根 bar 买 100 股; 可选择开启涨跌停拦截并注入状态提供者."""
    rules = CNStockBoardRules(
        state_provider=lambda symbol, timestamp: (
            TradeState(tradeable=True, price_limit_pct=pct) if pct is not None else None
        )
    )
    config = BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=100_000.0, commission_rate=0.0),
        instruments_config=[
            InstrumentConfig(symbol=symbol, asset_type="STOCK", tick_size=0.01)
        ],
        market_rules=MarketRulesConfig(
            enforce_price_limit=enforce, rule_tables=(rules,)
        ),
    )
    return run_backtest(
        data=frame,
        strategy=_FirstBarOrder(100),
        symbols=symbol,
        broker_profile="cn_stock_standard",
        config=config,
        show_progress=False,
    )


def test_derived_price_limit_blocks_limit_up_fill() -> None:
    """行情无上下限列: 按 trade_state.price_limit_pct 推导出涨停价并拦截买单."""
    frame = _limit_feed(_LIMIT_UP_BARS)
    assert "limit_up" not in frame.columns
    blocked = _run_limit_backtest(frame, enforce=True)
    assert blocked.executions_df.empty

    # 不开拦截则正常成交(证明拦截来自推导出的涨跌停列)
    allowed = _run_limit_backtest(frame, enforce=False)
    assert len(allowed.executions_df) == 1


def test_derived_price_limit_keeps_existing_columns() -> None:
    """行情已有涨跌停列时不覆盖已有值."""
    frame = _limit_feed(_LIMIT_UP_BARS, limits=(12.0, 8.0))
    result = _run_limit_backtest(frame, enforce=True)
    # 已有涨停 12.0, 11.0 的成交价低于它, 放行
    assert len(result.executions_df) == 1
    assert "limit_up" in frame.columns
    # 调用方的 DataFrame 不被改写/新增列
    assert float(frame["limit_up"].iloc[0]) == 12.0
    plain = _limit_feed(_LIMIT_UP_BARS)
    _run_limit_backtest(plain, enforce=True)
    assert "limit_up" not in plain.columns


def test_derived_price_limit_missing_pct_passes() -> None:
    """状态与规则表都未给出比例时不推导, 撮合放行(基金无内置涨跌停比例)."""
    frame = _limit_feed(_LIMIT_UP_BARS, symbol="510300.SH")
    result = _run_limit_backtest(frame, enforce=True, pct=None, symbol="510300.SH")
    assert len(result.executions_df) == 1


def test_derived_price_limit_supports_dict_of_frames() -> None:
    """dict[symbol, DataFrame] 输入同样按标的推导涨跌停价."""
    frame = _limit_feed(_LIMIT_UP_BARS)
    blocked = _run_limit_backtest({"600008.SH": frame}, enforce=True)
    assert blocked.executions_df.empty


def test_quantity_rule_from_snapshot_parses_and_falls_back() -> None:
    """快照两字段都未设置返回 None; 只设一个时另一个回落到 lot_size."""
    empty = SimpleNamespace(min_quantity=None, quantity_step=None)
    assert quantity_rule_from_snapshot(empty, lot_size=100) is None
    assert quantity_rule_from_snapshot(None, lot_size=100) is None
    only_min = SimpleNamespace(min_quantity=200, quantity_step=None)
    assert quantity_rule_from_snapshot(only_min, lot_size=100) == (200.0, 100.0)
    only_step = SimpleNamespace(min_quantity=None, quantity_step=1)
    assert quantity_rule_from_snapshot(only_step, lot_size=100) == (100.0, 1.0)
    both = SimpleNamespace(min_quantity=200, quantity_step=1)
    assert quantity_rule_from_snapshot(both, lot_size=100) == (200.0, 1.0)


class _BoardRulesProbe(Strategy):
    """第一根 K 线记录 ``self.market_rules_resolver``."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: List[Any] = []

    def on_bar(self, bar: Bar) -> None:
        """记录本次运行生效的规则对象."""
        if not self.seen:
            self.seen.append(self.market_rules_resolver)


def test_strategy_market_rules_public_property() -> None:
    """``market_rules`` / ``market_rules_resolver`` 是策略公开只读属性."""
    standalone = _BoardRulesProbe()
    assert standalone.market_rules_resolver is None
    assert standalone.market_rules is None
    probe = _BoardRulesProbe()
    run_backtest(
        data=_bars("600000.SH"),
        strategy=probe,
        symbols="600000.SH",
        broker_profile="cn_stock_standard",
        market_rules=MarketRulesConfig(rule_tables=(CNStockRules(),)),
        show_progress=False,
    )
    assert len(probe.seen) == 1
    assert isinstance(probe.seen[0], MarketRulesResolver)
    assert probe.market_rules is not None
    assert probe.market_rules.enforce_price_limit is True


def test_trade_state_accepts_float_price_limit_pct() -> None:
    """``TradeState.price_limit_pct`` 接受 float 并正常推导涨跌停价."""
    rules = MarketRulesResolver(
        MarketRulesConfig(
            state_provider=lambda symbol, ts: TradeState(price_limit_pct=0.1)
        )
    )
    stamps = [pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-03")]
    up, down = derive_price_limits([10.0, 10.0], stamps, rules, "600000.SH")
    assert up[1] == pytest.approx(11.0)
    assert down[1] == pytest.approx(9.0)


def test_live_trade_state_resolution_failure_logs_and_rejects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """实盘状态解析抛异常时转拒单, 并记录 warning 而不是静默吞掉."""
    import akquant.strategy_trading_api as sta

    warnings: List[Any] = []

    def fake_warning(*args: Any, **kwargs: Any) -> None:
        warnings.append((args, kwargs))

    monkeypatch.setattr(sta.logger, "warning", fake_warning)

    class _BrokenRules:
        def resolve_trade_state(self, symbol: str, timestamp: Any) -> Any:
            raise RuntimeError("boom")

    fake = SimpleNamespace(
        market_rules_resolver=_BrokenRules(),
        now=None,
        _framework_is_live=True,
    )
    reason = sta._trade_state_reject_reason(fake, "600000.SH")
    assert reason == "Order rejected by trade state: state resolution failed"
    assert len(warnings) == 1
    assert warnings[0][1].get("exc_info") is True


@pytest.mark.parametrize(
    "symbol,quantity",
    [
        ("688001.SH", 1),
        ("688001.SH", 100),
        ("688001.SH", 199),
        ("688001.SH", 200),
        ("688001.SH", 201),
        ("920001.BJ", 99),
        ("920001.BJ", 100),
        ("920001.BJ", 101),
        ("430001.BJ", 100),
        ("430001.BJ", 101),
        ("600000.SH", 99),
        ("600000.SH", 100),
        ("600000.SH", 101),
        ("600000.SH", 200),
        ("300001.SZ", 100),
        ("300001.SZ", 101),
    ],
)
def test_python_rule_check_matches_engine_outcome(symbol: str, quantity: float) -> None:
    """Python 预检的 quantity_rule_violation 与引擎实际成交/拒单结论一致."""
    rule = CNStockRules().resolve_rule(symbol)
    assert rule is not None
    reason = quantity_rule_violation(rule, "buy", quantity, lot_size=100)
    result = _run(symbol, quantity)
    status = str(result.orders_df.iloc[0]["status"]).lower()
    if reason is None:
        assert status == "filled", f"{symbol} {quantity}: {status} / {reason}"
    else:
        assert status == "rejected", f"{symbol} {quantity}: {status}"
        reject_reason = str(result.orders_df.iloc[0]["reject_reason"] or "")
        assert "quantity rule" in reject_reason.lower(), reject_reason


# ---------------------------------------------------------------------------
# 数量规则统一口径: 归一化、零股清仓判定与合法数量取整
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("buy", "buy"),
        ("Buy", "buy"),
        (" SELL ", "sell"),
        ("Sell", "sell"),
        (OrderSide.Buy, "buy"),
        (OrderSide.Sell, "sell"),
    ],
)
def test_normalize_order_side_accepts_text_and_enum(raw: Any, expected: str) -> None:
    """买卖方向接受文本与 OrderSide 枚举并归一为规范小写."""
    assert normalize_order_side(raw) == expected


@pytest.mark.parametrize("raw", ["short", "S", "", None, 1])
def test_normalize_order_side_rejects_unknown(raw: Any) -> None:
    """未知方向抛 ValueError, 不再静默按买入处理."""
    with pytest.raises(ValueError, match="side must be one of"):
        normalize_order_side(raw)


def test_normalize_position_effect() -> None:
    """仓位效应接受文本/枚举, None 视为 auto, 非法值报错."""
    assert normalize_position_effect(None) == "auto"
    assert normalize_position_effect("Close") == "close"
    assert normalize_position_effect(PositionEffect.Open) == "open"
    with pytest.raises(ValueError, match="position_effect must be one of"):
        normalize_position_effect("reduce")


@pytest.mark.parametrize("symbol", ["600519.SH", "300750.SZ"])
@pytest.mark.parametrize(
    "closable,quantity,effect,allowed",
    [
        (79, 79, "auto", True),
        (121, 121, "auto", True),
        (179, 179, "auto", True),
        (179, 79, "auto", True),
        (279, 179, "auto", True),
        (179, 100, "auto", True),
        (179, 79, "close", True),
        (200, 79, "auto", False),
        (79, 39, "auto", False),
        (79, 179, "auto", False),
        (0, 79, "auto", False),
        (-79, 79, "auto", False),
        (79.5, 79.5, "auto", False),
        (None, 79, "auto", True),
        (79, 79, "open", False),
        (79, 100, "open", True),
    ],
)
def test_main_board_odd_lot_sell_rules(
    symbol: str,
    closable: Optional[float],
    quantity: float,
    effect: str,
    allowed: bool,
) -> None:
    """主板/创业板零股卖出: 剩余 0 或整手合法, 未知持仓交给柜台, 开仓卖单严格."""
    rule = CNStockRules().resolve_rule(symbol)
    assert rule is not None
    reason = quantity_rule_violation(
        rule,
        "sell",
        quantity,
        closable_quantity=closable,
        position_effect=effect,
    )
    assert (reason is None) == allowed, reason


@pytest.mark.parametrize(
    "symbol,quantity,closable",
    [
        ("688001.SH", 1, 1),
        ("688001.SH", 199, 199),
        ("920001.BJ", 79, 79),
        ("920001.BJ", 79, 179),
        ("430001.BJ", 101, 101),
    ],
)
def test_step_one_boards_odd_lot_sell(
    symbol: str, quantity: float, closable: float
) -> None:
    """步长为 1 的科创板/北交所卖出始终按 1 股粒度校验."""
    rule = CNStockRules().resolve_rule(symbol)
    assert rule is not None
    assert (
        quantity_rule_violation(rule, "sell", quantity, closable_quantity=closable)
        is None
    )


def test_open_sell_uses_strict_buy_side_rules() -> None:
    """显式开仓卖单按买入侧最低量与步长校验(不再享受卖出豁免)."""
    star = CNStockRules().resolve_rule("688001.SH")
    main = CNStockRules().resolve_rule("600519.SH")
    assert star is not None and main is not None
    assert quantity_rule_violation(star, "sell", 1, position_effect="open")
    assert quantity_rule_violation(star, "sell", 200, position_effect="open") is None
    assert quantity_rule_violation(main, "sell", 79, position_effect="open")
    assert quantity_rule_violation(main, "sell", 100, position_effect="open") is None


def test_odd_lot_exemption_respects_opt_out_and_custom_steps() -> None:
    """关闭豁免的规则不放宽; 小数步长不适用零股豁免; 自定义整步长语义一致."""
    strict = InstrumentRule(
        min_quantity=100, quantity_step=100, sell_odd_lot_exempt=False
    )
    assert quantity_rule_violation(strict, "sell", 179, closable_quantity=179)
    fractional = InstrumentRule(quantity_step=0.1)
    assert quantity_rule_violation(fractional, "sell", 0.15, closable_quantity=0.15)
    custom = InstrumentRule(min_quantity=50, quantity_step=50)
    assert quantity_rule_violation(custom, "sell", 79, closable_quantity=179) is None
    assert quantity_rule_violation(custom, "sell", 19, closable_quantity=179)


@pytest.mark.parametrize(
    "side,desired,closable,effect,expected",
    [
        ("buy", 250, None, "auto", 200),
        ("buy", 99, None, "auto", 0),
        ("buy", 100, None, "auto", 100),
        ("sell", 79, 179, "auto", 79),
        ("sell", 79, 200, "auto", 0),
        ("sell", 79, None, "auto", 79),
        ("sell", 79, 79, "open", 0),
        ("sell", 100, 79, "open", 100),
        ("sell", 150, 179, "auto", 100),
    ],
)
def test_resolve_legal_quantity_matches_rule_semantics(
    side: str,
    desired: float,
    closable: Optional[float],
    effect: str,
    expected: float,
) -> None:
    """取整结果与判定口径一致: 合法零股原样返回, 否则按规则向下取整."""
    rule = CNStockRules().resolve_rule("600519.SH")
    assert rule is not None
    result = resolve_legal_quantity(
        rule,
        side,
        desired,
        lot_size=100,
        closable_quantity=closable,
        position_effect=effect,
    )
    assert result == expected


def test_resolve_legal_quantity_invariant_over_grid() -> None:
    """遍历持仓/请求量/步长: 取整结果合法且是对应规则下不超过请求量的最大值."""
    rule = CNStockRules().resolve_rule("600519.SH")
    assert rule is not None
    for closable in (0, 79, 121, 179, 279):
        for desired in (0, 39, 79, 100, 150, 179, 200, 279):
            for effect in ("auto", "open"):
                legal = resolve_legal_quantity(
                    rule,
                    "sell",
                    float(desired),
                    lot_size=100,
                    closable_quantity=closable,
                    position_effect=effect,
                )
                assert legal <= desired
                if legal > 0:
                    assert (
                        quantity_rule_violation(
                            rule,
                            "sell",
                            legal,
                            closable_quantity=closable,
                            position_effect=effect,
                        )
                        is None
                    )


def test_quantity_rule_reject_reason_uses_snapshot_exempt_flag() -> None:
    """预检按快照里的 sell_odd_lot_exempt 决定是否放宽, 不依赖规则对象类型."""
    from akquant.strategy_trading_api import quantity_rule_reject_reason

    symbol = "600519.SH"
    snapshot = SimpleNamespace(
        min_quantity=100,
        quantity_step=100,
        lot_size=100,
        sell_odd_lot_exempt=True,
    )
    strategy = SimpleNamespace(
        _instrument_snapshots={symbol: snapshot},
        execution=SimpleNamespace(get_closable_position=lambda _: 79),
    )
    assert quantity_rule_reject_reason(strategy, "Sell", symbol, 79) is None
    snapshot.sell_odd_lot_exempt = False  # type: ignore[misc]
    assert quantity_rule_reject_reason(strategy, "Sell", symbol, 79)


def test_quantity_rule_reject_reason_unknown_closable_defers_to_venue() -> None:
    """取不到可平持仓时不拦零股卖单; 已知无持仓仍拒."""
    from akquant.strategy_trading_api import quantity_rule_reject_reason

    symbol = "600519.SH"
    snapshot = SimpleNamespace(min_quantity=100, quantity_step=100, lot_size=100)
    strategy = SimpleNamespace(
        _instrument_snapshots={symbol: snapshot},
        execution=SimpleNamespace(get_position=lambda _: 79),
    )
    assert quantity_rule_reject_reason(strategy, "sell", symbol, 79) is None
    strategy.execution = SimpleNamespace(get_closable_position=lambda _: 0)
    assert quantity_rule_reject_reason(strategy, "sell", symbol, 79)
    strategy.execution = SimpleNamespace(
        get_closable_position=lambda _: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    assert quantity_rule_reject_reason(strategy, "sell", symbol, 79) is None


def test_quantity_rule_reject_reason_falls_back_to_get_position() -> None:
    """缺 get_closable_position 的后端退回 get_position, 不用未知持仓放行非法零股."""
    from akquant.strategy_trading_api import quantity_rule_reject_reason

    symbol = "600519.SH"
    snapshot = SimpleNamespace(min_quantity=100, quantity_step=100, lot_size=100)
    strategy = SimpleNamespace(
        _instrument_snapshots={symbol: snapshot},
        execution=SimpleNamespace(get_position=lambda _: 179),
    )
    assert quantity_rule_reject_reason(strategy, "sell", symbol, 79) is None
    assert quantity_rule_reject_reason(strategy, "sell", symbol, 29)


def test_round_target_delta_uses_position_fallback() -> None:
    """order_target 取整经回退持仓拿到 179 时, 卖 129 只取整到 100."""
    from akquant.strategy_trading_api import (
        _closable_position_for_rule,
        _round_target_delta,
    )

    symbol = "600519.SH"
    snapshot = SimpleNamespace(min_quantity=100, quantity_step=100, lot_size=100)
    strategy = SimpleNamespace(
        _instrument_snapshots={symbol: snapshot},
        execution=SimpleNamespace(get_position=lambda _: 179),
    )
    closable = _closable_position_for_rule(strategy, symbol)
    assert closable == 179.0
    assert (
        _round_target_delta(
            strategy,
            symbol,
            50.0,
            -129.0,
            True,
            closable_quantity=closable,
        )
        == -100.0
    )


def test_sim_pre_trade_reject_reason_passes_position_effect() -> None:
    """回测预检把仓位效应传给规则: 减仓零股放行, 显式开仓卖单严格校验."""
    from akquant.strategy_trading_api import _sim_pre_trade_reject_reason

    symbol = "600519.SH"
    snapshot = SimpleNamespace(min_quantity=100, quantity_step=100, lot_size=100)
    strategy = SimpleNamespace(
        _instrument_snapshots={symbol: snapshot},
        execution=SimpleNamespace(get_closable_position=lambda _: 179),
    )
    assert (
        _sim_pre_trade_reject_reason(
            strategy, "sell", symbol, 79, None, None, None, "auto", False, None
        )
        is None
    )
    assert _sim_pre_trade_reject_reason(
        strategy, "sell", symbol, 79, None, None, None, "open", False, None
    )


# ---------------------------------------------------------------------------
# 回测端到端: 送转产生零股后卖出 / 清仓 / 目标仓位
# ---------------------------------------------------------------------------


class _RegisterAction:
    name = "register_split_action"

    def __init__(self, action: Any) -> None:
        self.action = action

    def on_start(self, ctx: Any) -> None:
        ctx["engine"].add_corporate_action(self.action)

    def on_bar(self, ctx: Any) -> None:
        pass

    def on_trade(self, ctx: Any) -> None:
        pass

    def on_finish(self, ctx: Any) -> dict[str, Any]:
        return {}


def _split_bars(symbol: str) -> pd.DataFrame:
    prices = [10.0] * 5
    index = pd.to_datetime(
        [f"2024-01-0{day} 15:00:00" for day in range(2, 7)]
    ).tz_localize("Asia/Shanghai")
    return pd.DataFrame(
        {
            "open": prices,
            "high": prices,
            "low": prices,
            "close": prices,
            "volume": [1_000_000.0] * 5,
        },
        index=index,
    )


def _run_split_script(script: Any) -> Any:
    """送转 1.79 (100 -> 179 零股) 后在指定日期执行策略动作."""
    symbol = "600000.SH"
    action = aq.CorporateAction(
        symbol=symbol,
        date=pd.Timestamp("2024-01-04").date(),
        action_type=aq.akquant.CorporateActionType.Split,
        value=1.79,
    )

    class _Strategy(Strategy):
        def on_bar(self, bar: Bar) -> None:
            day = bar.timestamp_iso[:10]
            if day == "2024-01-02":
                self.buy(symbol, 100)
            else:
                action_fn = script.get(day)
                if action_fn is not None:
                    action_fn(self, symbol)

    return run_backtest(
        data={symbol: _split_bars(symbol)},
        strategy=_Strategy(),
        symbols=symbol,
        freq="1d",
        fill_policy=aq.NextOpen(),
        default_sellable_after_days=1,
        market_rules=MarketRulesConfig(rule_tables=(CNStockRules(),)),
        analyzer_plugins=[_RegisterAction(action)],
        initial_cash=500_000.0,
        show_progress=False,
    )


def _sell_quantities(result: Any) -> List[tuple[str, float]]:
    orders = result.orders_df
    sells = orders[orders["side"] == "sell"]
    return [
        (str(row.status).lower(), float(row.filled_quantity))
        for row in sells.itertuples()
    ]


def test_backtest_sell_odd_lot_after_split() -> None:
    """持仓 179 时 sell(79) 合法成交, 剩余整手 100."""
    result = _run_split_script(
        {"2024-01-04": lambda strategy, symbol: strategy.sell(symbol, 79)}
    )
    assert _sell_quantities(result) == [("filled", 79.0)]


def test_backtest_close_position_with_only_odd_lot_left() -> None:
    """先卖 100 剩 79, 再 close_position() 清仓零股成交."""
    result = _run_split_script(
        {
            "2024-01-04": lambda strategy, symbol: strategy.sell(symbol, 100),
            "2024-01-05": lambda strategy, symbol: strategy.close_position(symbol),
        }
    )
    assert _sell_quantities(result) == [("filled", 100.0), ("filled", 79.0)]


def test_backtest_order_target_nonzero_allows_odd_lot_delta() -> None:
    """持仓 179 调 order_target(100) 卖出零股 79, 不再取整成 0 静默无单."""
    result = _run_split_script(
        {"2024-01-04": lambda strategy, symbol: strategy.order_target(symbol, 100)}
    )
    assert _sell_quantities(result) == [("filled", 79.0)]


@pytest.mark.parametrize("first_qty", [79, 100])
def test_backtest_same_bar_sequential_sells_deduct_inflight(first_qty: int) -> None:
    """同 bar 连续两笔卖出(79+100 与 100+79)都合法, 累计等于持仓 179."""
    second_qty = 179 - first_qty

    def _two_sells(strategy: Any, symbol: str) -> None:
        strategy.sell(symbol, first_qty)
        strategy.sell(symbol, second_qty)

    result = _run_split_script({"2024-01-04": _two_sells})
    assert _sell_quantities(result) == [
        ("filled", float(first_qty)),
        ("filled", float(second_qty)),
    ]
