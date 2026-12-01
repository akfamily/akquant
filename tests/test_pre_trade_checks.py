"""下单前检查 ``pre_trade_checks``: 回测、模拟盘、实盘柜台三条路径.

一条检查是 ``check(order, strategy) -> Optional[str]``。检查在数量已定、拆开平腿
之前执行; 被拒的委托与内置风控拒单的呈现相同(回测与模拟盘: 委托表 Rejected、
``on_order`` + ``on_reject``、``risk`` 流事件; 实盘柜台: 不向柜台报单、
``on_order`` + ``on_reject``、回执 ``failure="rejected"``)。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import akquant as aq
import pandas as pd
import pytest
from akquant import (
    AssetType,
    BacktestConfig,
    Bar,
    ChinaFuturesConfig,
    Instrument,
    InstrumentConfig,
    PreTradeOrder,
    Strategy,
    StrategyConfig,
    run_backtest,
    run_live,
)
from akquant.gateway import register_broker, unregister_broker
from akquant.gateway.broker_models import BrokerCapability, UnifiedOrderRequest

SYM = "600000.SH"
FUT = "RB2310"


# --------------------------------------------------------------------------- 数据
def _frame(count: int = 8, symbol: str = SYM) -> pd.DataFrame:
    index = pd.date_range("2024-01-02", periods=count, freq="B")
    return pd.DataFrame(
        {
            "date": index,
            "open": 10.0,
            "high": 10.5,
            "low": 9.5,
            "close": 10.0,
            "volume": 1e7,
            "symbol": symbol,
        }
    )


def _futures_frame(count: int = 8) -> pd.DataFrame:
    frame = _frame(count, FUT)
    for column in ("open", "high", "low", "close"):
        frame[column] = frame[column] * 350.0
    return frame


def _futures_config() -> BacktestConfig:
    return BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=500_000.0, commission_rate=0.0),
        instruments_config=[
            InstrumentConfig(
                symbol=FUT, asset_type="FUTURES", multiplier=10.0, margin_ratio=0.1
            )
        ],
        china_futures=ChinaFuturesConfig(),
    )


# --------------------------------------------------------------------------- 策略
Action = Callable[[Any, Bar], Any]


class _Scripted(Strategy):
    """按 bar 序号(从 1 起)执行预先给定的动作, 记下回执与订单事件."""

    def __init__(self) -> None:
        self.actions: Dict[int, Action] = {}
        self.bar_no = 0
        self.returned: Dict[int, Any] = {}
        self.events: List[tuple[str, str, str]] = []
        self.rejected: List[Any] = []

    def on_bar(self, bar: Bar) -> None:
        self.bar_no += 1
        action = self.actions.get(self.bar_no)
        if action is not None:
            self.returned[self.bar_no] = action(self, bar)

    def on_order(self, order: Any) -> None:
        self.events.append(("order", _status(order), str(order.reject_reason or "")))

    def on_reject(self, order: Any) -> None:
        self.events.append(("reject", _status(order), str(order.reject_reason or "")))
        self.rejected.append(order)


def _scripted(actions: Optional[Dict[int, Action]] = None, cls: Any = None) -> Any:
    strategy = (cls or _Scripted)()
    strategy.actions = dict(actions or {})
    return strategy


def _status(order: Any) -> str:
    return str(order.status).rsplit(".", 1)[-1]


def _buy(quantity: Optional[float] = None, **kwargs: Any) -> Action:
    return lambda strategy, bar: strategy.buy(bar.symbol, quantity, **kwargs)


def _sell(quantity: Optional[float] = None, **kwargs: Any) -> Action:
    return lambda strategy, bar: strategy.sell(bar.symbol, quantity, **kwargs)


# --------------------------------------------------------------------------- 检查
class _Log:
    """记录每次检查调用的 (检查名, 委托, 策略)."""

    def __init__(self) -> None:
        self.calls: List[tuple[str, PreTradeOrder, Any]] = []

    def check(
        self, name: str, verdict: Callable[[PreTradeOrder], Optional[str]]
    ) -> Callable[[PreTradeOrder, Any], Optional[str]]:
        def _check(order: PreTradeOrder, strategy: Any) -> Optional[str]:
            self.calls.append((name, order, strategy))
            return verdict(order)

        _check.__name__ = name
        return _check

    @property
    def names(self) -> List[str]:
        return [name for name, _, _ in self.calls]

    @property
    def orders(self) -> List[PreTradeOrder]:
        return [order for _, order, _ in self.calls]


def max_lots(order: PreTradeOrder, strategy: Any) -> Optional[str]:
    """单笔不超过 100 股(模块级函数: 可 pickle)."""
    return "single order above 100" if order.quantity > 100 else None


def _boom(order: PreTradeOrder, strategy: Any) -> Optional[str]:
    raise ZeroDivisionError("check is broken")


def _wrong_type(order: PreTradeOrder, strategy: Any) -> Any:
    return 42


def _backtest(strategy: Any, **kwargs: Any) -> Any:
    kwargs.setdefault("data", _frame())
    kwargs.setdefault("symbols", SYM)
    kwargs.setdefault("initial_cash", 1_000_000.0)
    return run_backtest(strategy=strategy, show_progress=False, **kwargs)


def _order_rows(result: Any) -> List[tuple[str, str, float, float, str]]:
    frame = result.orders_df
    return [
        (
            str(row.side).lower(),
            str(row.status).lower(),
            float(row.quantity),
            float(row.filled_quantity),
            str(row.reject_reason or ""),
        )
        for row in frame.itertuples()
    ]


# =========================================================================== 回测
def test_backtest_passing_check_lets_the_order_fill() -> None:
    """检查放行: 委托照常成交, 检查拿到的是下单的策略实例."""
    log = _Log()
    strategy = _scripted({1: _buy(100)})
    result = _backtest(strategy, pre_trade_checks=[log.check("ok", lambda o: None)])

    assert log.names == ["ok"]
    assert log.calls[0][2] is strategy
    assert _order_rows(result) == [("buy", "filled", 100.0, 100.0, "")]
    assert len(result.trades_df) + len(result.positions_df) > 0


def test_backtest_rejected_order_is_recorded_and_notified() -> None:
    """拒单: 委托表 Rejected 且原因一致、on_reject 收到、没有成交、回执带订单号."""
    events: List[Any] = []
    strategy = _scripted({1: _buy(500), 3: _buy(100)})
    result = _backtest(strategy, pre_trade_checks=[max_lots], on_event=events.append)

    reason = "max_lots: single order above 100"
    assert _order_rows(result) == [
        ("buy", "rejected", 500.0, 0.0, reason),
        ("buy", "filled", 100.0, 100.0, ""),
    ]
    assert strategy.events[:3] == [
        ("order", "New", ""),
        ("order", "Rejected", reason),
        ("reject", "Rejected", reason),
    ]
    assert [o.reject_reason for o in strategy.rejected] == [reason]
    # 返回值: 与内置风控拒单时一样是带订单号的回执, 订单号就是被拒的那张
    receipt = strategy.returned[1]
    assert receipt.failure is None
    assert receipt.order_ids == (strategy.rejected[0].id,)
    # risk 流事件
    risk = [e["payload"] for e in events if e.get("event_type") == "risk"]
    assert [(p["order_id"], p["reason"]) for p in risk] == [(receipt.primary, reason)]
    # 被拒的那笔没有成交: 只有第二笔的 100 股
    executions = result._raw.executions
    assert [float(t.quantity) for t in executions] == [100.0]


def test_backtest_reject_looks_like_a_builtin_risk_reject() -> None:
    """除原因文字外, 与策略级限额拒单的回调序列、回执、委托表、流事件相同."""

    def run(**kwargs: Any) -> tuple[Any, Any, List[Any]]:
        events: List[Any] = []
        strategy = _scripted({1: _buy(500)})
        result = _backtest(strategy, on_event=events.append, **kwargs)
        return strategy, result, events

    custom, custom_result, custom_events = run(pre_trade_checks=[max_lots])
    builtin, builtin_result, builtin_events = run(
        strategy_max_order_size={"_default": 100.0}
    )

    def shape(strategy: Any, result: Any, events: List[Any]) -> Any:
        receipt = strategy.returned[1]
        risk = [e["payload"] for e in events if e.get("event_type") == "risk"]
        return (
            [(kind, status) for kind, status, _ in strategy.events],
            (len(receipt.order_ids), receipt.failure, len(receipt.legs)),
            receipt.primary == strategy.rejected[0].id,
            [row[:4] for row in _order_rows(result)],
            [sorted(p) for p in risk],
            [e["payload"]["status"] for e in events if e.get("event_type") == "order"],
            len(result._raw.executions),
        )

    assert shape(custom, custom_result, custom_events) == shape(
        builtin, builtin_result, builtin_events
    )
    assert custom.rejected[0].reject_reason == "max_lots: single order above 100"
    assert builtin.rejected[0].reject_reason != custom.rejected[0].reject_reason


def test_backtest_checks_run_in_order_and_stop_at_first_reject() -> None:
    """按列表顺序执行, 第一条拒单即停."""
    log = _Log()
    first = log.check("first", lambda o: "no (first)" if o.quantity > 100 else None)
    second = log.check("second", lambda o: "no (second)" if o.quantity > 50 else None)
    strategy = _scripted({1: _buy(500), 2: _buy(80), 3: _buy(10)})
    result = _backtest(strategy, pre_trade_checks=[first, second])

    # 500: 第一条就拒, 第二条不执行; 80: 第一条放行、第二条拒; 10: 两条都放行
    assert log.names == ["first", "first", "second", "first", "second"]
    assert [row[4] for row in _order_rows(result)] == [
        "first: no (first)",
        "second: no (second)",
        "",
    ]


def test_backtest_rejected_order_does_not_enter_builtin_rules() -> None:
    """被检查拒掉的单不进内置规则: 原因是检查的, 限额触发后的"只减仓"也不激活."""
    strategy = _scripted({1: _buy(500), 3: _buy(5)})
    result = _backtest(
        strategy,
        pre_trade_checks=[max_lots],
        strategy_max_order_size={"_default": 10.0},
        strategy_reduce_only_after_risk={"_default": True},
    )

    assert _order_rows(result) == [
        ("buy", "rejected", 500.0, 0.0, "max_lots: single order above 100"),
        # 内置限额若对第一笔执行过, 会进入只减仓, 这笔限额内的买单就会被拒
        ("buy", "filled", 5.0, 5.0, ""),
    ]


def test_backtest_builtin_rules_still_apply_to_orders_the_check_passes() -> None:
    """检查放行的单仍要过内置限额."""
    strategy = _scripted({1: _buy(50)})
    result = _backtest(
        strategy,
        pre_trade_checks=[max_lots],
        strategy_max_order_size={"_default": 10.0},
    )

    rows = _order_rows(result)
    assert [row[:4] for row in rows] == [("buy", "rejected", 50.0, 0.0)]
    assert rows[0][4] and not rows[0][4].startswith("max_lots")


def test_backtest_check_sees_the_resolved_order_fields() -> None:
    """检查拿到的各字段: 买卖、市价与限价、sizer 定出的数量、只减仓、开平、标签."""
    log = _Log()

    def start(strategy: Any, bar: Bar) -> Any:
        strategy.set_sizer(aq.FixedSize(300))
        return strategy.buy(bar.symbol)  # 数量由 sizer 定

    strategy = _scripted(
        {
            1: start,
            3: lambda s, bar: s.submit_order(
                symbol=bar.symbol,
                side="Sell",
                quantity=100,
                price=10.5,
                tag="tp",
                reduce_only=True,
                position_effect="close",
            ),
            4: _sell(50, trigger_price=9.0),
            5: _sell(),  # 数量取当前持仓
            6: lambda s, bar: s.submit_order(
                symbol=bar.symbol, side="Buy", quantity=20, price=9.9, tag="so"
            ),
        }
    )
    _backtest(strategy, pre_trade_checks=[log.check("spy", lambda o: None)])

    def expect(**kwargs: Any) -> PreTradeOrder:
        base: Dict[str, Any] = dict(
            symbol=SYM,
            price=None,
            reference_price=10.0,
            order_type="market",
            position_effect="auto",
            reduce_only=False,
            tag="",
            owner_strategy_id="_default",
        )
        base.update(kwargs)
        return PreTradeOrder(**base)

    assert log.orders[0] == expect(side="buy", quantity=300.0)
    assert log.orders[1] == expect(
        side="sell",
        quantity=100.0,
        price=10.5,
        reference_price=10.5,
        order_type="limit",
        position_effect="close",
        reduce_only=True,
        tag="tp",
    )
    assert log.orders[2] == expect(side="sell", quantity=50.0, order_type="stop_market")
    assert log.orders[3].side == "sell" and log.orders[3].quantity > 0
    assert log.orders[4] == expect(
        side="buy",
        quantity=20.0,
        price=9.9,
        reference_price=9.9,
        order_type="limit",
        tag="so",
    )
    # 只读
    with pytest.raises(AttributeError):
        log.orders[0].quantity = 1.0  # type: ignore[misc]


def _reversal(checks: List[Any]) -> tuple[Any, Any]:
    """期货: bar1 开多 1 手, bar3 卖出 3 手(平 1 手 + 开空 2 手)."""
    strategy = _scripted({1: _buy(1), 3: _sell(3)})
    result = run_backtest(
        strategy=strategy,
        data=_futures_frame(),
        config=_futures_config(),
        fill_policy=aq.CurrentClose(),
        show_progress=False,
        pre_trade_checks=checks,
    )
    return strategy, result


def test_backtest_reversal_is_checked_once_with_the_whole_quantity() -> None:
    """会拆成平仓加开仓两腿的反手单只检查一次, 数量是整笔."""
    log = _Log()
    strategy, result = _reversal([log.check("spy", lambda o: None)])

    assert [(o.side, o.quantity, o.position_effect) for o in log.orders] == [
        ("buy", 1.0, "auto"),
        ("sell", 3.0, "auto"),
    ]
    # 放行后照常拆成平仓腿与开仓腿
    assert len(strategy.returned[3].order_ids) == 2
    assert [(row[0], row[2]) for row in _order_rows(result)] == [
        ("buy", 1.0),
        ("sell", 1.0),
        ("sell", 2.0),
    ]


def test_backtest_rejected_reversal_is_one_rejected_order_not_two_legs() -> None:
    """被拒的反手单按整笔登记一条拒单, 不拆腿."""
    log = _Log()
    reject_sells = log.check("no_sell", lambda o: "no" if o.side == "sell" else None)
    strategy, result = _reversal([reject_sells])

    assert len(log.calls) == 2
    assert len(strategy.returned[3].order_ids) == 1
    assert [row[:4] for row in _order_rows(result)] == [
        ("buy", "filled", 1.0, 1.0),
        ("sell", "rejected", 3.0, 0.0),
    ]
    assert len(strategy.rejected) == 1


def test_backtest_order_target_helpers_go_through_checks() -> None:
    """order_target / order_target_percent / close_position 也经过检查."""
    log = _Log()
    strategy = _scripted(
        {
            1: lambda s, bar: s.order_target(bar.symbol, 100),
            3: lambda s, bar: s.order_target_percent(bar.symbol, 0.5),
            5: lambda s, bar: s.close_position(bar.symbol),
        }
    )
    result = _backtest(
        strategy,
        pre_trade_checks=[
            log.check("cap", lambda o: "no" if o.quantity > 100 else None)
        ],
    )

    assert [o.side for o in log.orders] == ["buy", "buy", "sell"]
    assert log.orders[0].quantity == 100.0 and log.orders[1].quantity > 100
    rows = _order_rows(result)
    assert [row[1] for row in rows] == ["filled", "rejected", "filled"]
    # order_target* 拒单时返回被拒订单的订单号(与内置风控拒单时相同)
    assert strategy.returned[3] == strategy.rejected[0].id


def test_backtest_check_exception_aborts_the_run() -> None:
    """回测里检查抛异常: 原样抛出, 回测终止."""
    strategy = _scripted({1: _buy(100)})
    with pytest.raises(ZeroDivisionError, match="check is broken"):
        _backtest(strategy, pre_trade_checks=[_boom])


def test_backtest_wrong_return_type_aborts_the_run() -> None:
    """回测里检查的返回值不是 None 或字符串: 抛 TypeError."""
    strategy = _scripted({1: _buy(100)})
    with pytest.raises(TypeError, match="_wrong_type.*None 或 str.*int"):
        _backtest(strategy, pre_trade_checks=[_wrong_type])


def test_backtest_each_slot_is_checked_with_its_own_strategy_id() -> None:
    """多槽位: 检查对每个槽位生效, 各自带自己的策略 id 与策略实例."""
    log = _Log()
    main = _scripted({1: _buy(100)})
    other = _scripted({1: _buy(500)})
    result = _backtest(
        main,
        strategy_id="main",
        strategies_by_slot={"other": other},
        pre_trade_checks=[
            log.check("cap", lambda o: "no" if o.quantity > 100 else None)
        ],
    )

    seen = {order.owner_strategy_id: strategy for _, order, strategy in log.calls}
    assert seen == {"main": main, "other": other}
    frame = result.orders_df
    by_owner = {
        str(row.owner_strategy_id): str(row.status).lower()
        for row in frame.itertuples()
    }
    assert by_owner == {"main": "filled", "other": "rejected"}
    assert main.rejected == [] and len(other.rejected) == 1


def test_backtest_without_checks_matches_empty_list_and_passing_check() -> None:
    """不传、传 None、传空列表、传恒放行的检查: 结果逐项相同."""

    def run(**kwargs: Any) -> Any:
        strategy = _scripted({1: _buy(300), 3: _sell(100), 5: _buy(50, price=9.8)})
        return strategy, _backtest(strategy, **kwargs)

    base_strategy, base = run()
    assert base_strategy._framework_pre_trade_checks == ()
    variants: List[Any] = [None, [], [lambda order, strategy: None]]
    for checks in variants:
        strategy, result = run(pre_trade_checks=checks)
        assert _order_rows(result) == _order_rows(base)
        assert [(k, s) for k, s, _ in strategy.events] == [
            (k, s) for k, s, _ in base_strategy.events
        ]
        pd.testing.assert_frame_equal(
            result.trades_df.drop(columns=["order_id", "trade_id"], errors="ignore"),
            base.trades_df.drop(columns=["order_id", "trade_id"], errors="ignore"),
        )
        pd.testing.assert_series_equal(result.equity_curve, base.equity_curve)
        assert result.metrics_df.equals(base.metrics_df)


@pytest.mark.parametrize(
    ("checks", "message"),
    [
        ([max_lots, "not callable"], "第 2 个"),
        (max_lots, "序列"),
        ("max_lots", "序列"),
        (5, "序列"),
    ],
)
def test_entry_points_validate_pre_trade_checks(checks: Any, message: str) -> None:
    """两个运行入口都校验参数: 不是序列或元素不可调用时报 TypeError."""
    with pytest.raises(TypeError, match=message):
        _backtest(_scripted(), pre_trade_checks=checks)
    with pytest.raises(TypeError, match=message):
        run_live(
            strategy_cls=_scripted(),
            instruments=[_instrument()],
            broker="replay",
            trading_mode="paper",
            gateway_options={"bars": _minute_bars(), "freq": "1min"},
            show_progress=False,
            pre_trade_checks=checks,
        )


def test_backtest_simulated_tick_orders_are_checked_at_submission() -> None:
    """模拟 tick 上下的单同样在提交时检查."""
    log = _Log()

    class _TickBuyer(_Scripted):
        def on_tick(self, tick: Any) -> None:
            if not self.returned:
                self.returned[0] = self.buy(tick.symbol, 500)

    strategy = _scripted(cls=_TickBuyer)
    result = _backtest(
        strategy,
        simulate_ticks=True,
        pre_trade_checks=[
            log.check("cap", lambda o: "no" if o.quantity > 100 else None)
        ],
    )

    assert len(log.calls) == 1
    assert _order_rows(result) == [("buy", "rejected", 500.0, 0.0, "cap: no")]
    assert [e[:2] for e in strategy.events] == [
        ("order", "New"),
        ("order", "Rejected"),
        ("reject", "Rejected"),
    ]


def test_backtest_next_open_orders_are_checked_at_submission() -> None:
    """下一根开盘成交的单在提交时检查, 而不是等到成交时."""
    log = _Log()
    strategy = _scripted({1: _buy(500), 2: _buy(100)})
    result = _backtest(
        strategy,
        fill_policy=aq.NextOpen(),
        pre_trade_checks=[
            log.check("cap", lambda o: "no" if o.quantity > 100 else None)
        ],
    )

    assert [o.quantity for o in log.orders] == [500.0, 100.0]
    assert [row[1] for row in _order_rows(result)] == ["rejected", "filled"]


def test_backtest_function_style_strategy_is_checked() -> None:
    """函数式策略的委托同样经过检查."""
    log = _Log()
    state: Dict[str, Any] = {"n": 0}

    def on_bar(ctx: Any, bar: Bar) -> None:
        state["n"] += 1
        if state["n"] == 1:
            ctx.buy(bar.symbol, 500)

    result = _backtest(
        on_bar,
        pre_trade_checks=[
            log.check("cap", lambda o: "no" if o.quantity > 100 else None)
        ],
    )

    assert len(log.calls) == 1
    assert isinstance(log.calls[0][2], Strategy)
    assert _order_rows(result) == [("buy", "rejected", 500.0, 0.0, "cap: no")]


def test_checks_are_not_pickled_with_the_strategy() -> None:
    """检查列表不随策略实例进存档或子进程."""
    strategy = _scripted({1: _buy(100)})
    _backtest(strategy, pre_trade_checks=[lambda order, strategy: None])
    assert len(strategy._framework_pre_trade_checks) == 1

    # 检查属于"这一次运行": 不进 pickle 的状态(存档、多进程都走它)
    state = strategy.__getstate__()
    assert "_framework_pre_trade_checks" not in state
    # 旧对象的状态里即使带着也丢弃
    restored = _Scripted.__new__(_Scripted)
    restored.__setstate__({**state, "_framework_pre_trade_checks": (max_lots,)})
    assert restored._framework_pre_trade_checks == ()


def test_run_from_checkpoint_refuses_pre_trade_checks() -> None:
    """续跑入口不接受检查: 明确报错, 而不是当成未知关键字悄悄忽略."""
    with pytest.raises(ValueError, match="不接受 pre_trade_checks"):
        aq.run_from_checkpoint("unused.ckpt", pre_trade_checks=[max_lots])


def test_checkpoint_saved_during_a_checked_run_does_not_carry_the_checks(
    tmp_path: Any,
) -> None:
    """带检查的回测中途存档: 不可 pickle 的检查不妨碍存档, 续跑段没有检查."""
    path = str(tmp_path / "checked.ckpt")
    strategy = _scripted({1: _buy(500)})
    first = _backtest(
        strategy, data=_frame(4), pre_trade_checks=[lambda order, s: "blocked"]
    )
    assert len(strategy.rejected) == 1
    # 回测结束后实例上仍是本次的检查(不可 pickle 的 lambda)
    assert len(strategy._framework_pre_trade_checks) == 1
    strategy.actions = {}  # 动作表里的 lambda 与本用例无关
    aq.save_checkpoint(first.engine, first.strategy, path)
    # 存档不改动内存里的实例
    assert len(strategy._framework_pre_trade_checks) == 1

    resumed = aq.run_from_checkpoint(
        path, data=_frame(8), symbols=SYM, show_progress=False
    )
    restored = resumed.strategy
    assert restored is not None
    assert restored._framework_pre_trade_checks == ()


class _GridStrategy(Strategy):
    size = aq.IntParam(100, ge=1)

    def __init__(self) -> None:
        self.done = False

    def on_bar(self, bar: Bar) -> None:
        if not self.done:
            self.done = True
            self.buy(bar.symbol, self.params.size)


def test_grid_search_forwards_checks_to_each_backtest() -> None:
    """参数优化把检查原样转给每一次回测."""
    results = aq.run_grid_search(
        strategy=_GridStrategy,
        param_grid={"size": [100, 500]},
        data=_frame(),
        symbols=SYM,
        initial_cash=1_000_000.0,
        max_workers=1,
        show_progress=False,
        return_df=False,
        pre_trade_checks=[max_lots],
    )
    assert isinstance(results, list)
    opened = {r.params["size"]: r.metrics["open_position_count"] for r in results}
    # 100 股放行并成交, 500 股被检查拒掉
    assert opened == {100: 1.0, 500: 0.0}


# ========================================================================= 模拟盘
def _instrument(symbol: str = SYM) -> Instrument:
    return Instrument(
        symbol=symbol,
        asset_type=AssetType.Stock,
        multiplier=1.0,
        margin_ratio=1.0,
        tick_size=0.01,
        lot_size=1,
        option_type=None,
        strike_price=None,
        expiry_date=None,
    )


def _minute_bars(count: int = 15) -> List[Bar]:
    base = pd.Timestamp("2024-01-02 10:00", tz="Asia/Shanghai")
    return [
        Bar(
            timestamp=int((base + pd.Timedelta(minutes=i + 1)).value),
            open=10.0,
            high=10.0,
            low=10.0,
            close=10.0,
            volume=1000.0,
            symbol=SYM,
        )
        for i in range(count)
    ]


def _paper(strategy: Any, **kwargs: Any) -> Any:
    run_live(
        strategy_cls=strategy,
        instruments=[_instrument()],
        broker="replay",
        trading_mode="paper",
        gateway_options={"bars": _minute_bars(), "freq": "1min"},
        cash=1_000_000.0,
        show_progress=False,
        **kwargs,
    )
    return strategy


def test_paper_reject_is_presented_like_in_backtest() -> None:
    """模拟盘: 拒单的呈现与回测相同, 会话继续."""
    strategy = _paper(
        _scripted({1: _buy(500), 4: _buy(100)}), pre_trade_checks=[max_lots]
    )

    reason = "max_lots: single order above 100"
    assert strategy.events[:3] == [
        ("order", "New", ""),
        ("order", "Rejected", reason),
        ("reject", "Rejected", reason),
    ]
    assert strategy.returned[1].order_ids == (strategy.rejected[0].id,)
    assert len(strategy.rejected) == 1
    # 之后限额内的单照常成交
    assert ("order", "Filled", "") in strategy.events
    assert strategy.bar_no == 15


@pytest.mark.parametrize(
    ("check", "detail"),
    [(_boom, "ZeroDivisionError: check is broken"), (_wrong_type, "收到 int")],
    ids=["raises", "wrong-type"],
)
def test_paper_broken_check_rejects_and_the_session_goes_on(
    check: Any, detail: str
) -> None:
    """模拟盘: 检查出错时按拒单处理(原因写明检查出错), 会话不终止."""
    strategy = _paper(_scripted({1: _buy(100), 4: _buy(100)}), pre_trade_checks=[check])

    assert strategy.bar_no == 15
    assert len(strategy.rejected) == 2
    reason = str(strategy.rejected[0].reject_reason)
    assert reason.startswith(f"{check.__name__}: 检查出错")
    assert detail in reason
    assert not any(status == "Filled" for _, status, _ in strategy.events)


# ======================================================================= 实盘柜台
class _RecordingTraderGateway:
    """记录每一笔到达柜台的报单的交易网关桩."""

    def __init__(self) -> None:
        self.placed: List[UnifiedOrderRequest] = []

    def connect(self) -> None:
        """no-op."""

    def disconnect(self) -> None:
        """no-op."""

    def start(self) -> None:
        """no-op."""

    def place_order(self, req: UnifiedOrderRequest) -> str:
        self.placed.append(req)
        return f"broker-{len(self.placed)}"

    def cancel_order(self, broker_order_id: str) -> None:
        """no-op."""

    def get_capabilities(self) -> BrokerCapability:
        return BrokerCapability(
            broker_name="pretrade-fake",
            broker_live=True,
            client_order_id=True,
            order_type=True,
            time_in_force_str=True,
        )

    def query_order(self, broker_order_id: str) -> None:
        return None

    def query_trades(self, since: Optional[int] = None) -> List[Any]:
        return []

    def query_account(self) -> None:
        return None

    def query_positions(self) -> List[Any]:
        return []

    def on_order(self, callback: Any) -> None:
        """不推送委托回报."""

    def on_trade(self, callback: Any) -> None:
        """不推送成交回报."""

    def on_execution_report(self, callback: Any) -> None:
        """不推送执行报告."""

    def sync_open_orders(self) -> List[Any]:
        return []

    def sync_today_trades(self) -> List[Any]:
        return []

    def heartbeat(self) -> bool:
        return True


def _broker_live(strategy: Any, **kwargs: Any) -> _RecordingTraderGateway:
    from akquant.gateway.protocols import GatewayBundle

    gateway = _RecordingTraderGateway()
    bundle = GatewayBundle(
        market_gateway=None,
        trader_gateway=gateway,
        trader_capabilities=gateway.get_capabilities(),
        metadata={"broker": "pretrade-fake"},
    )
    register_broker("pretrade-fake", lambda **_: bundle)
    try:
        run_live(
            strategy_cls=strategy,
            instruments=[_instrument()],
            market_broker="replay",
            trader_broker="pretrade-fake",
            trading_mode="broker_live",
            gateway_options={"bars": _minute_bars(4), "freq": "1min"},
            cash=1_000_000.0,
            show_progress=False,
            duration="60s",
            **kwargs,
        )
    finally:
        unregister_broker("pretrade-fake")
    return gateway


def test_broker_live_reject_never_reaches_the_broker() -> None:
    """实盘柜台: 被拒的单不报给柜台, 策略收到 on_order + on_reject, 回执为 rejected."""
    strategy = _scripted({1: _buy(500, price=10.0, tag="big"), 2: _buy(100)})
    log = _Log()
    gateway = _broker_live(
        strategy,
        pre_trade_checks=[
            log.check("cap", lambda o: "no" if o.quantity > 100 else None)
        ],
    )

    assert [float(req.quantity) for req in gateway.placed] == [100.0]
    assert strategy.events == [
        ("order", "Rejected", "cap: no"),
        ("reject", "Rejected", "cap: no"),
    ]
    receipt = strategy.returned[1]
    assert (receipt.order_ids, receipt.failure) == ((), "rejected")
    assert strategy.returned[2].order_ids == ("broker-1",)
    assert log.calls[0][2] is strategy
    assert log.orders[0] == PreTradeOrder(
        symbol=SYM,
        side="buy",
        quantity=500.0,
        price=10.0,
        reference_price=10.0,
        order_type="limit",
        position_effect="auto",
        reduce_only=False,
        tag="big",
        owner_strategy_id="_default",
    )


def test_broker_live_checks_run_before_builtin_limits() -> None:
    """实盘柜台: 自定义检查先于内置限额, 放行后仍受内置限额约束."""
    # 两边都会拒: 原因是自定义检查的
    strategy = _scripted({1: _buy(500, price=10.0)})
    gateway = _broker_live(
        strategy,
        pre_trade_checks=[max_lots],
        strategy_max_order_value={"_default": 500.0},
    )
    assert gateway.placed == []
    assert [o.reject_reason for o in strategy.rejected] == [
        "max_lots: single order above 100"
    ]

    # 自定义检查放行的单仍受内置限额约束
    strategy = _scripted({1: _buy(80, price=10.0)})
    gateway = _broker_live(
        strategy,
        pre_trade_checks=[max_lots],
        strategy_max_order_value={"_default": 500.0},
    )
    assert gateway.placed == []
    assert len(strategy.rejected) == 1
    assert not str(strategy.rejected[0].reject_reason).startswith("max_lots")


@pytest.mark.parametrize("check", [_boom, _wrong_type], ids=["raises", "wrong-type"])
def test_broker_live_broken_check_rejects_instead_of_passing(check: Any) -> None:
    """实盘柜台: 检查出错时拒单而不是放行."""
    strategy = _scripted({1: _buy(100, price=10.0)})
    gateway = _broker_live(strategy, pre_trade_checks=[check])

    assert gateway.placed == []
    assert strategy.returned[1].failure == "rejected"
    assert len(strategy.rejected) == 1
    assert str(strategy.rejected[0].reject_reason).startswith(
        f"{check.__name__}: 检查出错"
    )
    assert strategy.bar_no == 4


def test_broker_live_without_checks_places_the_order() -> None:
    """实盘柜台: 不传检查时照常报单."""
    strategy = _scripted({1: _buy(500, price=10.0)})
    gateway = _broker_live(strategy)
    assert [float(req.quantity) for req in gateway.placed] == [500.0]
    assert strategy.rejected == []


# ======================================================================= 实例复用
@pytest.mark.parametrize("mode", ["paper", "broker_live"])
def test_checks_do_not_leak_from_a_live_session_into_a_backtest(mode: str) -> None:
    """同一实例先实盘(带检查)后回测(不带): 检查不残留."""
    strategy = _scripted({1: _buy(500, price=10.0)})
    reject_all = [lambda order, strategy: "blocked"]
    if mode == "paper":
        _paper(strategy, pre_trade_checks=reject_all)
    else:
        _broker_live(strategy, pre_trade_checks=reject_all)
    assert len(strategy.rejected) == 1
    # 会话结束即复位
    assert strategy._framework_pre_trade_checks == ()
    if mode == "broker_live":
        # 柜台会话后的实例不能直接拿去回测(下单执行器仍是柜台的), 与本功能无关
        return

    strategy.bar_no = 0
    strategy.events.clear()
    strategy.rejected.clear()
    result = _backtest(strategy)
    assert strategy.rejected == []
    assert _order_rows(result) == [("buy", "filled", 500.0, 500.0, "")]


def test_checks_from_one_backtest_do_not_apply_to_the_next() -> None:
    """同一实例连续两次回测: 上一次的检查不沿用."""
    strategy = _scripted({1: _buy(500)})
    _backtest(strategy, pre_trade_checks=[max_lots])
    assert len(strategy.rejected) == 1

    strategy.bar_no = 0
    strategy.rejected.clear()
    result = _backtest(strategy)
    assert strategy.rejected == []
    assert [row[1] for row in _order_rows(result)] == ["filled"]
