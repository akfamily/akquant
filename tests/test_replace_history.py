"""Strategy.replace_history: 实盘会话运行中替换历史并重建指标.

全部走真实实盘路径(``broker="replay"`` + ``trading_mode="paper"``)。行情是 1 分钟
K 线, 第 ``m`` 分钟(10:01 起)主标的收盘 ``10 + m``、副标的收盘 ``50 + m``; 替换用的
新历史收盘为 ``100 + m``, 与旧口径一眼可分。指标期望值一律用 numpy 独立算出。
"""

import logging
import pickle
from typing import Any, Dict, List, Optional

import akquant as aq
import numpy as np
import pandas as pd
import pytest
from akquant import AssetType, Instrument, Strategy, run_backtest, run_live
from akquant.akquant import Bar

SYM = "600000.SH"
OTHER = "000001.SZ"
BASE = pd.Timestamp("2024-01-02 10:01:00", tz="Asia/Shanghai")


def _instrument(symbol: str) -> Instrument:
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


def _stamp(minute: int) -> pd.Timestamp:
    return BASE + pd.Timedelta(minutes=minute)


def _bar(close: float, minute: int, symbol: str = SYM) -> Bar:
    return Bar(
        timestamp=int(_stamp(minute).value),
        open=close,
        high=close + 0.5,
        low=close - 0.5,
        close=close,
        volume=1000.0,
        symbol=symbol,
    )


def _live_bars(count: int) -> List[Bar]:
    """两个标的各 count 根, 按时间交错(同一分钟主标的在前)."""
    bars: List[Bar] = []
    for minute in range(count):
        bars.append(_bar(10.0 + minute, minute))
        bars.append(_bar(50.0 + minute, minute, OTHER))
    return bars


def _new_frame(minutes: range, symbol: Optional[str] = None) -> pd.DataFrame:
    """新口径历史: 第 m 分钟收盘 100 + m. symbol 非空时带 symbol 列."""
    closes = [100.0 + m for m in minutes]
    data: Dict[str, Any] = {
        "open": closes,
        "high": [c + 0.5 for c in closes],
        "low": [c - 0.5 for c in closes],
        "close": closes,
        "volume": [1000.0] * len(closes),
    }
    if symbol is not None:
        data["symbol"] = [symbol] * len(closes)
    return pd.DataFrame(data, index=pd.DatetimeIndex([_stamp(m) for m in minutes]))


def _run(
    strategy: Any,
    *,
    bars: int = 8,
    live_bars: Optional[List[Bar]] = None,
    instruments: Optional[List[Instrument]] = None,
    **kwargs: Any,
) -> Any:
    run_live(
        strategy_cls=strategy,
        instruments=instruments or [_instrument(SYM), _instrument(OTHER)],
        broker="replay",
        trading_mode="paper",
        gateway_options={
            "bars": _live_bars(bars) if live_bars is None else live_bars,
            "freq": "1min",
        },
        cash=1_000_000.0,
        show_progress=False,
        duration="60s",
        **kwargs,
    )
    return strategy


def _minute(bar: Bar) -> int:
    return int((int(bar.timestamp) - int(BASE.value)) // 60_000_000_000)


class _Base(Strategy):
    """在主标的第 ``at`` 分钟的 on_bar 里调用 ``replace_history``."""

    at = 3

    def __init__(self) -> None:
        super().__init__()
        self.set_history_depth(50)
        self.seen: Dict[str, Any] = {}
        self.error: Optional[BaseException] = None
        self.on_bar_calls = 0

    def data(self) -> Any:
        return {SYM: _new_frame(range(self.at + 1))}

    def before(self) -> None:
        """替换前的取证(子类覆写)."""

    def after(self) -> None:
        """替换后的取证(子类覆写)."""

    def later(self, bar: Bar) -> None:
        """替换之后每根主标的 bar 的取证(子类覆写)."""

    def on_bar(self, bar: Bar) -> None:
        self.on_bar_calls += 1
        if bar.symbol != SYM:
            return
        minute = _minute(bar)
        if minute == self.at:
            self.before()
            try:
                self.replace_history(self.data())
            except Exception as exc:  # noqa: BLE001 - 带出来断言
                self.error = exc
                return
            self.after()
        elif minute > self.at:
            self.later(bar)


# --- R5 / R6 / R9: 历史 ---------------------------------------------------


class _HistoryProbe(_Base):
    def before(self) -> None:
        self.seen["before"] = list(self.get_history(4))
        self.seen["other_before"] = list(self.get_history(3, OTHER))

    def after(self) -> None:
        self.seen["after"] = list(self.get_history(4))
        self.seen["after_high"] = list(self.get_history_fields(4)["high"])
        self.seen["other_after"] = list(self.get_history(3, OTHER))

    def later(self, bar: Bar) -> None:
        self.seen.setdefault("next", list(self.get_history(5)))


def test_replaced_symbol_reads_new_history_and_others_are_untouched() -> None:
    """R5/R6/R9: 返回后 get_history 即为新数据; 未替换的标的不变."""
    strategy = _run(_HistoryProbe())
    assert strategy.error is None, repr(strategy.error)
    assert strategy.seen["before"] == [10.0, 11.0, 12.0, 13.0]
    assert strategy.seen["after"] == [100.0, 101.0, 102.0, 103.0]
    assert strategy.seen["after_high"] == [100.5, 101.5, 102.5, 103.5]
    assert strategy.seen["other_after"] == strategy.seen["other_before"]
    assert 50.0 in strategy.seen["other_before"]
    # 之后的实盘 bar 接在新历史后面
    assert strategy.seen["next"] == [100.0, 101.0, 102.0, 103.0, 14.0]


class _ListInput(_HistoryProbe):
    def data(self) -> Any:
        return [_bar(100.0 + m, m) for m in range(self.at + 1)]


class _FrameInput(_HistoryProbe):
    def data(self) -> Any:
        return _new_frame(range(self.at + 1), symbol=SYM)


@pytest.mark.parametrize("strategy_cls", [_ListInput, _FrameInput])
def test_accepts_the_same_input_shapes_as_preload_history(strategy_cls: Any) -> None:
    """R1: list[Bar] 与带 symbol 列的 DataFrame 同样可用."""
    strategy = _run(strategy_cls())
    assert strategy.error is None, repr(strategy.error)
    assert strategy.seen["after"] == [100.0, 101.0, 102.0, 103.0]


class _ShallowDepth(_Base):
    def __init__(self) -> None:
        super().__init__()
        self.set_history_depth(3)

    def data(self) -> Any:
        # 10 根: 09:55～10:04
        return {SYM: _new_frame(range(-6, self.at + 1))}

    def after(self) -> None:
        self.seen["after"] = list(self.get_history(10))
        self.seen["other"] = list(self.get_history(3, OTHER))


def test_capacity_grows_to_fit_new_history_without_clearing_others() -> None:
    """R8: 新数据比容量长时加长, 其他标的的历史不被清掉."""
    strategy = _run(_ShallowDepth())
    assert strategy.error is None, repr(strategy.error)
    assert strategy.seen["after"] == [100.0 + m for m in range(-6, 4)]
    assert not np.isnan(strategy.seen["other"]).all()


class _NoDepth(Strategy):
    """从不 set_history_depth 的策略: 替换后历史即可读."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: List[Any] = []

    def on_bar(self, bar: Bar) -> None:
        if bar.symbol == SYM and _minute(bar) == 3:
            self.replace_history({SYM: _new_frame(range(4))})
            self.seen.append(list(self.get_history(4)))


def test_history_becomes_readable_without_explicit_depth() -> None:
    """R8/R9: 未设历史深度的策略, 替换后 get_history 直接可用."""
    strategy = _run(_NoDepth())
    assert strategy.seen == [[100.0, 101.0, 102.0, 103.0]]


# --- R12: 指标 ------------------------------------------------------------


class _PyMean:
    """用户自写的增量均值指标(纯 Python, 可 deepcopy / pickle)."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: List[float] = []
        self.value: Optional[float] = None

    def update(self, x: float) -> Optional[float]:
        self.values.append(float(x))
        window = self.values[-self.period :]
        self.value = sum(window) / len(window) if len(window) == self.period else None
        return self.value


def _sma_factory() -> Any:
    return aq.SMA(3)


def _py_factory() -> Any:
    return _PyMean(3)


class _SmaProbe(_Base):
    """SMA(3), 声明方式由子类决定; 新历史只有两根(10:03、10:04), 不够一个窗口.

    只给两根是为了让"指标是不是全新状态"看得出来: 全新的 SMA(3) 吃两根还没有值,
    沿用旧状态的会把旧口径的收盘价算进去而给出一个数。
    """

    #: 声明写在哪: "init" 或 "start"
    where = "start"
    #: 声明方式: "factory" / "shared"(内建指标实例) / "python"(自写指标实例)
    kind = "factory"

    def data(self) -> Any:
        return {SYM: _new_frame(range(self.at - 1, self.at + 1))}

    def __init__(self) -> None:
        super().__init__()
        if self.where == "init":
            self.sma = self._declare()

    def on_start(self) -> None:
        if self.where == "start":
            self.sma = self._declare()

    def _declare(self) -> Any:
        if self.kind == "factory":
            return self.I(factory=_sma_factory, name="sma3")
        instance = aq.SMA(3) if self.kind == "shared" else _PyMean(3)
        return self.I(instance, name="sma3", symbols=[SYM])

    def before(self) -> None:
        self.seen["before"] = self.sma.of(SYM)[0]

    def after(self) -> None:
        binding = self.sma.of(SYM)
        self.seen["after"] = (binding[0], binding[1], len(binding))

    def later(self, bar: Bar) -> None:
        self.seen.setdefault("next", self.sma[0])


class _FactoryInStart(_SmaProbe):
    where, kind = "start", "factory"


class _SharedInStart(_SmaProbe):
    where, kind = "start", "shared"


class _SharedInInit(_SmaProbe):
    where, kind = "init", "shared"


class _PythonSharedInStart(_SmaProbe):
    where, kind = "start", "python"


class _PythonSharedInInit(_SmaProbe):
    where, kind = "init", "python"


@pytest.mark.parametrize(
    "strategy_cls",
    [
        _FactoryInStart,
        _SharedInStart,
        _SharedInInit,
        _PythonSharedInStart,
        _PythonSharedInInit,
    ],
)
def test_sma_is_rebuilt_from_new_history_then_continues_live(strategy_cls: Any) -> None:
    """R12: 指标 = 全新实例 + 新历史逐根推进, 之后的实盘 bar 接着算."""
    strategy = _run(strategy_cls())
    assert strategy.error is None, repr(strategy.error)
    assert strategy.seen["before"] == pytest.approx(np.mean([11.0, 12.0, 13.0]))
    # 两根新 bar 各推进一次, 都还没有值; 回溯缓冲里也只有这两格
    assert strategy.seen["after"] == (None, None, 2)
    assert strategy.seen["next"] == pytest.approx(np.mean([102.0, 103.0, 14.0]))


class _OtherSymbolSma(_Base):
    def on_start(self) -> None:
        self.sma = self.I(factory=_sma_factory, name="sma3")
        self.other_values: List[Any] = []

    def on_bar(self, bar: Bar) -> None:
        super().on_bar(bar)
        if bar.symbol == OTHER:
            self.other_values.append(self.sma[0])


def test_indicators_of_other_symbols_keep_their_state() -> None:
    """R5: 未替换标的的指标序列与不调用 replace_history 时逐根相同."""

    class _Never(_OtherSymbolSma):
        at = 10_000

    replaced = _run(_OtherSymbolSma())
    untouched = _run(_Never())
    assert replaced.error is None, repr(replaced.error)
    assert replaced.other_values == untouched.other_values
    assert replaced.other_values[-1] == pytest.approx(np.mean([55.0, 56.0, 57.0]))


# --- R6 / R9 / R12: 窗口 --------------------------------------------------


class _WindowProbe(_Base):
    """5 分钟窗口 + 窗口周期 SMA(2); 盘中(10:07)替换, 新数据 10:01～10:07."""

    at = 6

    def __init__(self) -> None:
        super().__init__()
        self.subscribe_bars("5min")
        self.windows: List[Any] = []

    def on_start(self) -> None:
        self.wsma = self.I(aq.SMA(2), name="wsma", freq="5min", symbols=[SYM])

    def after(self) -> None:
        self.seen["window_history"] = list(self.get_history(1, freq="5min"))
        forming = self.current_window(SYM, "5min")
        assert forming is not None
        self.seen["forming"] = (forming.open, forming.close, forming.high)
        self.seen["wsma"] = self.wsma.of(SYM)[0]

    def on_window_bar(self, bar: Bar) -> None:
        if bar.symbol == SYM:
            self.windows.append(
                (_minute(bar), bar.open, bar.close, bar.high, self.wsma[0])
            )


def test_window_history_and_forming_window_are_reaggregated() -> None:
    """R6/R9: 窗口历史由新基础 bar 聚合; 在形成窗口重建后, 下一根窗口 bar 的值正确."""
    strategy = _run(_WindowProbe(), bars=12)
    assert strategy.error is None, repr(strategy.error)
    # 新数据 10:01～10:05 闭合一根窗口(收盘 104); 10:06、10:07 在形成
    assert strategy.seen["window_history"] == [104.0]
    assert strategy.seen["forming"] == (105.0, 106.0, 106.5)
    assert strategy.seen["wsma"] is None  # SMA(2) 只吃到一根窗口
    # 替换前 10:05 那根按旧数据闭合(收盘 14); 之后 10:10 的窗口 = 新数据的
    # 10:06、10:07 + 实盘的 10:08～10:10(收盘 17、18、19)
    assert strategy.windows[0][:3] == (4, 10.0, 14.0)
    minute, open_, close, high, wsma = strategy.windows[1]
    assert (minute, open_, close, high) == (9, 105.0, 19.0, 106.5)
    assert wsma == pytest.approx(np.mean([104.0, 19.0]))


class _WindowBoundaryProbe(_Base):
    """在闭合窗口的那根基础 bar(10:05)上替换: 引擎随后才派发这根旧窗口 bar."""

    at = 4

    def __init__(self) -> None:
        super().__init__()
        self.subscribe_bars("5min")
        self.window_calls: List[int] = []

    def on_start(self) -> None:
        self.wsma = self.I(aq.SMA(2), name="wsma", freq="5min", symbols=[SYM])

    def data(self) -> Any:
        # 09:56～10:05: 闭合 10:00(收盘 99)与 10:05(收盘 104)两根窗口
        return {SYM: _new_frame(range(-5, self.at + 1))}

    def after(self) -> None:
        self.seen["wsma"] = self.wsma.of(SYM)[0]

    def later(self, bar: Bar) -> None:
        self.seen.setdefault("wsma_next", self.wsma.of(SYM)[0])

    def on_window_bar(self, bar: Bar) -> None:
        if bar.symbol == SYM:
            self.window_calls.append(_minute(bar))


def test_window_bar_already_covered_by_new_history_is_not_applied_twice() -> None:
    """盘中调用: 回放已覆盖的窗口 bar 之后才派发时, 不再推进指标(回调照常)."""
    strategy = _run(_WindowBoundaryProbe(), bars=8)
    assert strategy.error is None, repr(strategy.error)
    expected = np.mean([99.0, 104.0])
    assert strategy.seen["wsma"] == pytest.approx(expected)
    assert strategy.seen["wsma_next"] == pytest.approx(expected)
    assert strategy.window_calls[0] == 4  # 这根实盘窗口 bar 的回调没有被吞


class _IntrabarWindowProbe(_Base):
    """窗口周期的 intrabar 指标: 替换后的临时值按重建出的在形成窗口试算."""

    at = 6

    def __init__(self) -> None:
        super().__init__()
        self.subscribe_bars("5min")

    def on_start(self) -> None:
        self.wsma = self.I(
            aq.SMA(2),
            name="wsma",
            freq="5min",
            symbols=[SYM],
            intrabar=True,
            plot=True,
        )

    def data(self) -> Any:
        # 09:56～10:07: 闭合 10:00(收盘 99)、10:05(收盘 104), 10:06、10:07 在形成
        return {SYM: _new_frame(range(-5, self.at + 1))}

    def after(self) -> None:
        binding = self.wsma.of(SYM)
        self.seen["after"] = (binding[0], binding[1], binding.confirmed)


def test_intrabar_window_indicator_is_previewed_once_on_the_rebuilt_window() -> None:
    """回放中不试算, 结束后按重建出的在形成窗口补一次.

    回放中的在形成窗口是新历史末尾的那个, 对更早的 bar 是错位的。
    """
    from akquant.indicator_stream import to_indicator_message

    events: List[Any] = []
    strategy = _run(_IntrabarWindowProbe(), bars=8, on_event=events.append)
    assert strategy.error is None, repr(strategy.error)
    value, previous, confirmed = strategy.seen["after"]
    assert value == pytest.approx(np.mean([104.0, 106.0]))
    assert previous == pytest.approx(np.mean([99.0, 104.0]))
    assert confirmed is False
    points = [
        message["indicator"]
        for message in (to_indicator_message(event) for event in events)
        if message is not None and message["type"] == "point"
    ]
    replayed = [point for point in points if point["phase"] == "preload"]
    assert [(p["value"], p["confirmed"]) for p in replayed] == [
        (pytest.approx(np.mean([99.0, 104.0])), True)
    ]
    # 紧跟回放之后的那一个点就是补的试算, 标签是在形成窗口将来闭合的 10:10
    following = points[points.index(replayed[-1]) + 1]
    assert following["confirmed"] is False
    assert following["value"] == pytest.approx(np.mean([104.0, 106.0]))
    assert following["timestamp"] == int(_stamp(9).value)


# --- R10 / R11: 整个会话 --------------------------------------------------


class _Follower(Strategy):
    """槽位策略: 自己不调用 replace_history."""

    def __init__(self) -> None:
        super().__init__()
        self.values: Dict[int, Any] = {}
        self.first_bar_minute: Optional[int] = None

    def on_start(self) -> None:
        self.sma = self.I(factory=_sma_factory, name="sma3")

    def on_bar(self, bar: Bar) -> None:
        if bar.symbol != SYM:
            return
        if self.first_bar_minute is None:
            self.first_bar_minute = _minute(bar)
        self.values[_minute(bar)] = self.sma[0]


class _Script(aq.Indicator):
    """指标脚本: 由框架实例化, 取值记在类上."""

    values: Dict[int, Any] = {}

    def on_start(self) -> None:
        self.sma = self.I(factory=_sma_factory, name="sma3")

    def on_bar(self, bar: Bar) -> None:
        if bar.symbol == SYM:
            type(self).values[_minute(bar)] = self.sma[0]


class _Leader(_Base):
    follower: Any = None

    def on_start(self) -> None:
        self.sma = self.I(factory=_sma_factory, name="sma3")

    def before(self) -> None:
        self.seen["counts_before"] = self._counts()

    def after(self) -> None:
        self.seen["counts_after"] = self._counts()

    def _counts(self) -> Dict[str, Any]:
        return {
            "self": dict(self._symbol_bar_counts),
            "follower": dict(self.follower._symbol_bar_counts),
        }


def test_slots_and_indicator_scripts_are_rebuilt_too() -> None:
    """R10: 任一策略调用后, 槽位策略与指标脚本的指标同样按新历史重建."""

    class _TwoBars(_Leader):
        def data(self) -> Any:
            return {SYM: _new_frame(range(self.at - 1, self.at + 1))}

    _Script.values = {}
    leader, follower = _TwoBars(), _Follower()
    leader.follower = follower
    _run(leader, strategies_by_slot={"slot": follower}, indicators=[_Script])
    assert leader.error is None, repr(leader.error)
    for values in (follower.values, _Script.values):
        assert values[2] == pytest.approx(np.mean([10.0, 11.0, 12.0]))
        # 替换发生在主策略第 3 分钟的 on_bar 里, 新历史只有 10:03、10:04 两根:
        # 全新的 SMA(3) 还没有值; 这根 bar 新历史已含, 轮到它们时不重复推进。
        assert values[3] is None
        assert values[4] == pytest.approx(np.mean([102.0, 103.0, 14.0]))


def test_warmup_counts_become_the_number_of_new_base_bars() -> None:
    """R11/R5: 被替换标的的 warmup 计数 = 新基础 bar 根数; 其他标的不变."""

    class _Long(_Leader):
        def data(self) -> Any:
            return {SYM: _new_frame(range(-6, self.at + 1))}  # 10 根

    leader, follower = _Long(), _Follower()
    leader.follower = follower
    _run(leader, strategies_by_slot={"slot": follower})
    assert leader.error is None, repr(leader.error)
    before, after = leader.seen["counts_before"], leader.seen["counts_after"]
    assert before["self"][SYM] == 4
    assert after["self"][SYM] == 10
    assert after["follower"][SYM] == 10
    assert after["self"].get(OTHER) == before["self"].get(OTHER)
    assert after["follower"].get(OTHER) == before["follower"].get(OTHER)


def test_new_bar_count_lifts_warmup_gate_of_other_strategies() -> None:
    """R11: 预热了 N 根就等于攒了 N 根 —— 槽位的 warmup_period 随之放行."""

    class _Early(_Leader):
        at = 1

        def data(self) -> Any:
            return {SYM: _new_frame(range(-8, self.at + 1))}  # 10 根

    class _Gated(_Follower):
        warmup_period = 8

    leader, follower = _Early(), _Gated()
    leader.follower = follower
    _run(leader, strategies_by_slot={"slot": follower})
    assert leader.error is None, repr(leader.error)
    assert follower.first_bar_minute is not None
    assert follower.first_bar_minute <= 2  # 不替换时要等到第 7 分钟


# --- R4: 不触发回调, 不动账户 ---------------------------------------------


class _Quiet(_Base):
    def __init__(self) -> None:
        super().__init__()
        self.subscribe_bars("5min")
        self.starts = 0
        self.window_calls = 0
        self.tick_calls = 0
        self.order_events: List[Any] = []

    def on_start(self) -> None:
        self.starts += 1
        self.sma = self.I(factory=_sma_factory, name="sma3")

    def on_tick(self, tick: Any) -> None:
        self.tick_calls += 1

    def on_window_bar(self, bar: Bar) -> None:
        self.window_calls += 1

    def on_order(self, order: Any) -> None:
        self.order_events.append(order.status)

    def on_bar(self, bar: Bar) -> None:
        if bar.symbol == SYM and _minute(bar) == 0:
            self.buy(SYM, 100)
        if bar.symbol == SYM and _minute(bar) == 1:
            self.buy(SYM, 100, price=1.0)  # 远离市价的限价单, 一直挂着
        super().on_bar(bar)

    def data(self) -> Any:
        return {SYM: _new_frame(range(-20, self.at + 1))}

    def _state(self) -> Dict[str, Any]:
        return {
            "cash": self.cash,
            "position": self.get_position(SYM),
            "open_orders": [str(o.id) for o in self.get_open_orders()],
            "order_events": len(self.order_events),
            "calls": (self.on_bar_calls, self.window_calls, self.tick_calls),
        }

    def before(self) -> None:
        self.seen["before"] = self._state()

    def after(self) -> None:
        self.seen["after"] = self._state()


def test_no_callbacks_fire_and_account_is_untouched() -> None:
    """R4: 回放不触发 on_bar/on_window_bar/on_tick, 不重跑 on_start, 不动账户."""

    class _Never(_Quiet):
        at = 10_000

    replaced = _run(_Quiet())
    untouched = _run(_Never())
    assert replaced.error is None, repr(replaced.error)
    assert replaced.seen["after"] == replaced.seen["before"]
    assert replaced.seen["before"]["position"] == 100
    assert len(replaced.seen["before"]["open_orders"]) == 1
    assert replaced.starts == 1
    # 整个会话的回调次数与不调用时相同
    assert replaced.on_bar_calls == untouched.on_bar_calls == 16
    assert replaced.window_calls == untouched.window_calls
    assert replaced.tick_calls == untouched.tick_calls == 0
    assert replaced.order_events == untouched.order_events


# --- R1: 规范化 -----------------------------------------------------------


class _FutureRows(_HistoryProbe):
    def data(self) -> Any:
        return {SYM: _new_frame(range(0, 30))}

    def after(self) -> None:
        self.seen["after"] = list(self.get_history(6))
        self.seen["count"] = self._symbol_bar_counts[SYM]


def test_rows_later_than_now_are_clipped(caplog: pytest.LogCaptureFixture) -> None:
    """R1: 晚于当前时刻(这根 bar 的时间)的行被裁掉并告警."""
    with caplog.at_level(logging.WARNING):
        strategy = _run(_FutureRows())
    assert strategy.error is None, repr(strategy.error)
    assert strategy.seen["count"] == 4
    assert strategy.seen["after"][-4:] == [100.0, 101.0, 102.0, 103.0]
    assert np.isnan(strategy.seen["after"][:2]).all()
    assert any(
        "26 行晚于当前时刻" in record.getMessage() for record in caplog.records
    ), [record.getMessage() for record in caplog.records]


class _UnknownSymbol(_HistoryProbe):
    def data(self) -> Any:
        return {SYM: _new_frame(range(4)), "NOPE.SH": _new_frame(range(4))}

    def after(self) -> None:
        super().after()
        self.seen["nope"] = list(self.get_history(2, "NOPE.SH"))


def test_unsubscribed_symbol_is_warned_and_ignored(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """R1: 不在本会话订阅集里的标的逐条告警后忽略."""
    with caplog.at_level(logging.WARNING):
        strategy = _run(_UnknownSymbol())
    assert strategy.error is None, repr(strategy.error)
    assert strategy.seen["after"] == [100.0, 101.0, 102.0, 103.0]
    assert np.isnan(strategy.seen["nope"]).all()
    assert any(
        "NOPE.SH" in record.getMessage() and "已忽略" in record.getMessage()
        for record in caplog.records
    )


class _NoMatch(_HistoryProbe):
    def data(self) -> Any:
        return {"NOPE.SH": _new_frame(range(4))}


class _Empty(_HistoryProbe):
    def data(self) -> Any:
        return {SYM: _new_frame(range(0))}


class _AllFuture(_HistoryProbe):
    def data(self) -> Any:
        return {SYM: _new_frame(range(10, 20))}


@pytest.mark.parametrize("strategy_cls", [_NoMatch, _Empty, _AllFuture])
def test_nothing_usable_raises_value_error_and_changes_nothing(
    strategy_cls: Any,
) -> None:
    """R1: 一个标的都对不上、或规范化后为空, 抛 ValueError; 历史保持原样."""
    strategy = _run(strategy_cls())
    assert isinstance(strategy.error, ValueError), repr(strategy.error)
    assert "replace_history" in str(strategy.error)
    assert "after" not in strategy.seen
    assert strategy.seen["before"] == [10.0, 11.0, 12.0, 13.0]


# --- R2 / R3: 使用场合 ----------------------------------------------------


def test_backtest_raises_runtime_error() -> None:
    """R2: 回测里调用抛 RuntimeError, 说明只用于实盘会话."""
    errors: List[BaseException] = []

    class _InBacktest(Strategy):
        def on_bar(self, bar: Bar) -> None:
            if errors:
                return
            try:
                self.replace_history({SYM: _new_frame(range(2))})
            except Exception as exc:  # noqa: BLE001 - 带出来断言
                errors.append(exc)

    frame = _new_frame(range(5))
    run_backtest(data={SYM: frame}, strategy=_InBacktest, symbols=[SYM])
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert "实盘" in str(errors[0])


def test_outside_callbacks_raises_runtime_error() -> None:
    """R3: 没有引擎上下文(构造之后、会话之外)时抛 RuntimeError."""
    with pytest.raises(RuntimeError, match="回调"):
        Strategy().replace_history({SYM: _new_frame(range(2))})


def test_on_start_of_a_live_session_raises_runtime_error() -> None:
    """R3: 实盘会话的 on_start 里还没有引擎上下文, 同样抛 RuntimeError."""

    class _InStart(Strategy):
        error: Optional[BaseException] = None

        def on_start(self) -> None:
            try:
                self.replace_history({SYM: _new_frame(range(-3, 0))})
            except Exception as exc:  # noqa: BLE001 - 带出来断言
                self.error = exc

    strategy = _run(_InStart())
    assert isinstance(strategy.error, RuntimeError), repr(strategy.error)
    assert "回调" in str(strategy.error)


def test_session_handle_is_gone_after_the_live_session_ends() -> None:
    """R2: 实盘跑过的策略实例之后不再被当作"在实盘会话里"."""
    strategy = _run(_HistoryProbe())
    with pytest.raises(RuntimeError):
        strategy.replace_history({SYM: _new_frame(range(2))})


# --- R14: 存档恢复的策略 --------------------------------------------------


class _Restorable(_Base):
    def on_start(self) -> None:
        self.sma = self.I(factory=_py_factory, name="sma3")
        self.shared = self.I(_PyMean(3), name="shared", symbols=[SYM])

    def data(self) -> Any:
        return {SYM: _new_frame(range(self.at - 1, self.at + 1))}

    def after(self) -> None:
        self.seen["after"] = (self.sma.of(SYM)[0], self.shared.of(SYM)[0])

    def later(self, bar: Bar) -> None:
        self.seen.setdefault("next", (self.sma[0], self.shared[0]))


def test_restored_strategy_is_rebuilt_as_well() -> None:
    """R14: is_restored 的策略照样替换与重建(启动预热对它是跳过的)."""
    first = _Restorable()
    first._on_start_internal()
    # 存档前指标已有状态(旧口径的三根): 重建后不得残留
    for minute, close in enumerate([500.0, 501.0, 502.0]):
        first._update_incremental_indicators(_bar(close, minute - 10))
    assert first.shared.of(SYM)[0] == pytest.approx(501.0)
    restored = pickle.loads(pickle.dumps(first))
    assert restored.is_restored
    assert restored.shared.of(SYM)[0] == pytest.approx(501.0)
    _run(restored)
    assert restored.error is None, repr(restored.error)
    # 新历史只有两根: 全新的均值(3)还没有值(存档里与实盘前几根的状态都不残留)
    assert restored.seen["after"] == (None, None)
    expected_next = pytest.approx(np.mean([102.0, 103.0, 14.0]))
    assert restored.seen["next"] == (expected_next, expected_next)


class _Uncopyable(_PyMean):
    """复制不了的自写指标(如内部握着不可复制的句柄)."""

    def __deepcopy__(self, memo: Any) -> Any:
        raise TypeError("cannot copy")


class _SharedDeclaredInInit(_Base):
    def __init__(self) -> None:
        super().__init__()
        self.shared = self.I(_Uncopyable(3), name="shared", symbols=[SYM])

    def before(self) -> None:
        self.seen["before"] = (list(self.get_history(4)), self.shared.of(SYM)[0])

    def on_bar(self, bar: Bar) -> None:
        super().on_bar(bar)
        if bar.symbol == SYM and _minute(bar) == self.at:
            self.seen["still"] = (list(self.get_history(4)), self.shared.of(SYM)[0])


def test_indicator_without_initial_state_fails_before_anything_changes() -> None:
    """直接传实例声明、而实例复制不了: 没有初始状态可用, 报错且一切保持原样."""
    restored = _run(_SharedDeclaredInInit())
    assert isinstance(restored.error, RuntimeError), repr(restored.error)
    assert "factory" in str(restored.error)
    assert restored.seen["still"] == restored.seen["before"]
    assert restored.seen["before"][0] == [10.0, 11.0, 12.0, 13.0]


class _SharedAcrossSymbols(_Base):
    def on_start(self) -> None:
        self.shared = self.I(aq.SMA(3), name="shared", freq="5min")

    def __init__(self) -> None:
        super().__init__()
        self.subscribe_bars("5min")

    def data(self) -> Any:
        return {SYM: _new_frame(range(4)), OTHER: _new_frame(range(4))}

    def before(self) -> None:
        self.seen["before"] = list(self.get_history(4))

    def on_bar(self, bar: Bar) -> None:
        super().on_bar(bar)
        if bar.symbol == SYM and _minute(bar) == self.at:
            self.seen["still"] = list(self.get_history(4))


def test_shared_instance_across_replaced_symbols_fails_before_anything_changes() -> (
    None
):
    """直接传实例的指标只能跟一个标的: 一次替换涉及多个标的时先报错, 不动历史."""
    strategy = _run(_SharedAcrossSymbols(), bars=4)
    assert isinstance(strategy.error, ValueError), repr(strategy.error)
    assert "factory" in str(strategy.error)
    assert strategy.seen["still"] == strategy.seen["before"] == [10.0, 11.0, 12.0, 13.0]


# --- 推荐用法: on_pre_open -------------------------------------------------


class _PreOpen(Strategy):
    """日线会话: 第二个交易日开盘前换口径(除权后整段历史重算)."""

    def __init__(self) -> None:
        super().__init__()
        self.set_history_depth(20)
        self.replaced_on: List[str] = []
        self.values: Dict[str, Any] = {}

    def on_start(self) -> None:
        self.sma = self.I(aq.SMA(3), name="sma3")

    def on_pre_open(self, event: Dict[str, Any]) -> None:
        day = str(event["trading_date"])
        if day != "2024-01-05":
            return
        closes = [5.0, 5.5, 6.0]  # 01-02～01-04 的新口径(原 10、11、12)
        index = pd.DatetimeIndex(
            [pd.Timestamp(f"2024-01-0{d} 15:00", tz="Asia/Shanghai") for d in (2, 3, 4)]
        )
        frame = pd.DataFrame(
            {
                "open": closes,
                "high": closes,
                "low": closes,
                "close": closes,
                "volume": [1000.0] * 3,
            },
            index=index,
        )
        self.replace_history({SYM: frame})
        self.replaced_on.append(day)
        self.values["pre_open"] = (list(self.get_history(3, SYM)), self.sma.of(SYM)[0])

    def on_bar(self, bar: Bar) -> None:
        day = pd.Timestamp(int(bar.timestamp), unit="ns", tz="Asia/Shanghai")
        self.values[day.strftime("%Y-%m-%d")] = self.sma[0]


def test_recommended_use_in_on_pre_open_across_trading_days() -> None:
    """推荐用法: 在 on_pre_open 里替换, 当天的 bar 接在新口径之后."""
    days = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    closes = [10.0, 11.0, 12.0, 6.5]
    bars = [
        Bar(
            timestamp=int(pd.Timestamp(f"{day} 15:00", tz="Asia/Shanghai").value),
            open=close,
            high=close,
            low=close,
            close=close,
            volume=1000.0,
            symbol=SYM,
        )
        for day, close in zip(days, closes)
    ]
    strategy = _PreOpen()
    run_live(
        strategy_cls=strategy,
        instruments=[_instrument(SYM)],
        broker="replay",
        trading_mode="paper",
        gateway_options={"bars": bars, "freq": "1d"},
        cash=1_000_000.0,
        show_progress=False,
        duration="60s",
    )
    assert strategy.replaced_on == ["2024-01-05"]
    history, sma = strategy.values["pre_open"]
    assert history == [5.0, 5.5, 6.0]
    assert sma == pytest.approx(np.mean([5.0, 5.5, 6.0]))
    assert strategy.values["2024-01-04"] == pytest.approx(np.mean([10.0, 11.0, 12.0]))
    assert strategy.values["2024-01-05"] == pytest.approx(np.mean([5.5, 6.0, 6.5]))


# --- R17: 日志 ------------------------------------------------------------


class _Logged(_Base):
    def on_start(self) -> None:
        self.sma = self.I(factory=_sma_factory, name="sma3")
        self.slow = self.I(aq.SMA(10), name="slow", symbols=[SYM])


def test_info_log_summarizes_symbols_bars_and_unready_indicators(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """R17: 一条 INFO 写明标的、根数、重建的指标数与仍未就绪的指标(还差几根)."""
    with caplog.at_level(logging.INFO):
        strategy = _run(_Logged())
    assert strategy.error is None, repr(strategy.error)
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.INFO and "replace_history" in record.getMessage()
    ]
    assert len(messages) == 1, messages
    message = messages[0]
    assert f"{SYM} 4 根" in message
    assert "重建指标 2 个" in message
    assert "slow" in message and "还差 6 根" in message
    assert "sma3" not in message.split("未就绪")[1]


# ==========================================================================
# 审查后补充: 新数据末尾与当前 bar 的各种相对位置、连续替换、双流、杂项
# ==========================================================================


class _Caller(_Base):
    """在第 ``at`` 分钟替换, 新数据止于第 ``at - 2`` 分钟(当前 bar 之前两根)."""

    at = 5

    def __init__(self) -> None:
        super().__init__()
        self.values: Dict[int, Any] = {}

    def on_start(self) -> None:
        self.sma = self.I(factory=_sma_factory, name="sma3")

    def data(self) -> Any:
        return {SYM: _new_frame(range(0, self.at - 1))}

    def after(self) -> None:
        self.values[self.at] = self.sma.of(SYM)[0]

    def later(self, bar: Bar) -> None:
        self.values[_minute(bar)] = self.sma[0]


def _expected_after_short_history() -> Dict[int, Any]:
    """新历史 10:01～10:04(100～103), 第 4、5 分钟丢弃, 第 6 分钟起接实盘 bar."""
    series = [100.0, 101.0, 102.0, 103.0, 16.0, 17.0, 18.0, 19.0]
    expected = {5: np.mean(series[1:4])}
    for offset, minute in enumerate(range(6, 10)):
        expected[minute] = np.mean(series[2 + offset : 5 + offset])
    return expected


@pytest.mark.parametrize("caller_is_slot", [False, True])
def test_history_ending_before_current_bar_keeps_every_instance_consistent(
    caller_is_slot: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """新数据末尾早于当前 bar: 排在调用方之后的实例不再把当前这根 bar 推进指标.

    所有实例的指标、warmup 计数都等于"新历史 + 之后的实盘 bar"; 丢掉的两根有告警。
    """
    caller = _Caller()
    first, second = _Follower(), _Follower()
    with caplog.at_level(logging.WARNING):
        if caller_is_slot:
            _run(first, bars=10, strategies_by_slot={"a": caller, "b": second})
        else:
            _run(caller, bars=10, strategies_by_slot={"a": first, "b": second})
    assert caller.error is None, repr(caller.error)
    expected = _expected_after_short_history()
    for strategy in (caller, first, second):
        got = {minute: strategy.values[minute] for minute in range(6, 10)}
        assert got == {m: pytest.approx(expected[m]) for m in range(6, 10)}
        # 4 根新历史 + 第 6～9 分钟
        assert strategy._symbol_bar_counts[SYM] == 8
    # 排在调用方之后的实例轮到当前这根 bar 时, 指标停在新历史末尾
    assert second.values[5] == pytest.approx(expected[5])
    assert caller.values[5] == pytest.approx(expected[5])
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
        and "replace_history" in record.getMessage()
    ]
    assert len(warnings) == 1, warnings
    assert SYM in warnings[0] and "2 根" in warnings[0]
    # 时间写成会话时区下的可读时间: 新数据止于 10:04, 历史里已有到 10:06
    assert "2024-01-02 10:04:00" in warnings[0]
    assert "2024-01-02 10:06:00" in warnings[0]


class _ReplaceOther(Strategy):
    """在主标的第 3 分钟的 on_bar 里替换副标的, 新数据含副标的尚未送达的第 3 分钟."""

    def __init__(self) -> None:
        super().__init__()
        self.set_history_depth(50)
        self.subscribe_bars("5min")
        self.other: Dict[int, Any] = {}
        self.windows: List[Any] = []

    def on_start(self) -> None:
        self.sma = self.I(factory=_sma_factory, name="sma3")

    def on_bar(self, bar: Bar) -> None:
        minute = _minute(bar)
        if bar.symbol == SYM and minute == 3:
            self.replace_history({OTHER: _new_frame(range(4))})
        if bar.symbol == OTHER:
            history = self.get_history(20, OTHER)
            self.other[minute] = (
                [float(v) for v in history[~np.isnan(history)]],
                self.sma[0],
                self._symbol_bar_counts[OTHER],
            )

    def on_window_bar(self, bar: Bar) -> None:
        if bar.symbol == OTHER:
            self.windows.append((_minute(bar), bar.open, bar.close, bar.volume))


def test_bar_already_in_new_history_is_not_written_twice_when_it_arrives() -> None:
    """新数据含"时间戳不晚于当前时刻、但行情还没送达"的 bar: 送达时不重复入账.

    历史、窗口成交量、warmup 计数、指标都只算一次; 用户回调照常触发。
    """
    strategy = _run(_ReplaceOther(), bars=8)
    new = [100.0, 101.0, 102.0, 103.0]
    # 第 3 分钟的实盘 bar(收盘 53)送达: on_bar 照常, 但历史里仍是新数据的那一根
    history, sma, count = strategy.other[3]
    assert history == new
    assert sma == pytest.approx(np.mean(new[-3:]))
    assert count == 4
    history, sma, count = strategy.other[4]
    assert history == new + [54.0]
    assert sma == pytest.approx(np.mean([102.0, 103.0, 54.0]))
    assert count == 5
    history, _, count = strategy.other[7]
    assert history == new + [54.0, 55.0, 56.0, 57.0]
    assert count == 8
    # 10:05 的 5 分钟窗口: 新数据 4 根 + 第 4 分钟 1 根, 成交量不重复计入
    assert strategy.windows[0] == (4, 100.0, 54.0, 5000.0)


class _Twice(_Base):
    """同一会话替换多次: 第 3 分钟一次(短); 第 5 分钟同一回调里连着两次(先短后长)."""

    def on_start(self) -> None:
        self.sma = self.I(factory=_sma_factory, name="sma3")

    def on_bar(self, bar: Bar) -> None:
        if bar.symbol != SYM:
            return
        minute = _minute(bar)
        if minute == 3:
            self.replace_history({SYM: _new_frame(range(2, 4))})
            self.seen["first"] = self.sma[0]
        elif minute == 5:
            self.replace_history({SYM: _new_frame(range(4, 6))})
            self.replace_history({SYM: _new_frame(range(0, 6))})
            self.seen["second"] = (self.sma[0], list(self.get_history(6)))
        elif minute == 6:
            self.seen["next"] = self.sma[0]


def test_replacing_twice_in_one_session_rebuilds_from_the_latest_history() -> None:
    """上一次替换留下的"已覆盖到哪"不得挡住下一次的回放."""
    strategy = _run(_Twice(), bars=8)
    assert strategy.seen["first"] is None  # 新历史只有两根
    value, history = strategy.seen["second"]
    assert history == [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]
    assert value == pytest.approx(np.mean([103.0, 104.0, 105.0]))
    assert strategy.seen["next"] == pytest.approx(np.mean([104.0, 105.0, 16.0]))


class _LateBar(_SmaProbe):
    def later(self, bar: Bar) -> None:
        if _minute(bar) != 5:
            return
        binding = self.sma.of(SYM)
        before = len(binding)
        # 一根迟到的旧 bar(时间戳不晚于当初的新历史末尾)
        self._update_incremental_indicators(_bar(1.0, 2))
        self.seen["late"] = len(binding) - before


def test_coverage_mark_is_released_once_a_later_bar_arrives() -> None:
    """已入账记录只管到该标的出现更晚的 bar 为止: 此后迟到的旧 bar 照常推进指标."""
    strategy = _run(_LateBar())
    assert strategy.error is None, repr(strategy.error)
    assert strategy.seen["late"] == 1


# --- tick 与 bar 双流 -----------------------------------------------------

_MIN_NS = 60_000_000_000
_SEC_NS = 1_000_000_000


def _tick_ts(minute: int, second_of_two: bool) -> int:
    """第 minute 分钟那根 bar 区间内的两笔 tick: 收盘前 40 秒与前 10 秒."""
    return int(_stamp(minute).value) - (10 if second_of_two else 40) * _SEC_NS


def _dual_ticks(symbol: str, minutes: int, start: float) -> List[Any]:
    ticks = []
    for minute in range(minutes):
        for second, bump in ((False, 0.0), (True, 0.25)):
            ticks.append(
                aq.Tick(
                    timestamp=_tick_ts(minute, second),
                    price=start + minute + bump,
                    volume=10.0,
                    symbol=symbol,
                )
            )
    return ticks


def _run_dual(strategy: Any, *, minutes: int = 6, **kwargs: Any) -> Any:
    """主标的 tick 与 bar 双流(tick 价 500 + m), 副标的只有 tick(价 900 + m)."""
    bars = [_bar(10.0 + minute, minute) for minute in range(minutes)]
    ticks = _dual_ticks(SYM, minutes, 500.0) + _dual_ticks(OTHER, minutes, 900.0)
    run_live(
        strategy_cls=strategy,
        instruments=[_instrument(SYM), _instrument(OTHER)],
        broker="replay",
        trading_mode="paper",
        gateway_options={"bars": bars, "ticks": ticks, "freq": "1min"},
        cash=1_000_000.0,
        show_progress=False,
        duration="60s",
        **kwargs,
    )
    return strategy


class _OpenOf:
    """取值 = 喂进来的开盘价: 临时值因此就是形成中 bar 的开盘价."""

    def __init__(self) -> None:
        self.value: Optional[float] = None

    def update(self, open_: float, high: float, low: float, close: float) -> None:
        self.value = float(open_)


def _open_factory() -> Any:
    return _OpenOf()


def _sma2_factory() -> Any:
    return aq.SMA(2)


class _TickWatcher(Strategy):
    """基础周期的 intrabar 指标(ohlc); 记下每笔主标的 tick 上的 [0] 与是否已确认."""

    def __init__(self) -> None:
        super().__init__()
        self.set_history_depth(50)
        self.at_tick: Dict[int, Any] = {}
        self.other_sma: List[Any] = []
        self.seen: Dict[str, Any] = {}

    def on_start(self) -> None:
        self.o = self.I(
            factory=_open_factory,
            name="o",
            input_mode="ohlc",
            intrabar=True,
            symbols=[SYM],
            plot=True,
        )
        self.t = self.I(factory=_sma2_factory, name="t", symbols=[OTHER])

    def replace_now(self, tick: Any) -> bool:
        return False

    def replace_on_bar(self, bar: Bar) -> bool:
        return False

    def _replace(self, upto: int) -> None:
        self.seen["ticks_before"] = list(self.get_history(4, SYM, freq="tick"))
        self.replace_history([_bar(100.0 + m, m) for m in range(upto + 1)])
        self.seen["ticks_after"] = list(self.get_history(4, SYM, freq="tick"))
        self.seen["bars_after"] = list(self.get_history(2, SYM, freq="bar"))

    def on_tick(self, tick: Any) -> None:
        if tick.symbol == OTHER:
            self.other_sma.append(self.t[0])
            return
        if self.replace_now(tick):
            self._replace(2)
        self.at_tick[int(tick.timestamp)] = (self.o[0], self.o.confirmed)

    def on_bar(self, bar: Bar) -> None:
        if bar.symbol == SYM and self.replace_on_bar(bar):
            self._replace(_minute(bar))


class _ReplaceOnTick(_TickWatcher):
    def replace_now(self, tick: Any) -> bool:
        return int(tick.timestamp) == _tick_ts(3, False)


class _ReplaceOnBar(_TickWatcher):
    def replace_on_bar(self, bar: Bar) -> bool:
        return _minute(bar) == 2


def _unconfirmed_labels(events: List[Any], owner: Optional[str] = None) -> List[int]:
    from akquant.indicator_stream import to_indicator_message

    labels = []
    for event in events:
        message = to_indicator_message(event)
        if message is None or message["type"] != "point":
            continue
        point = message["indicator"]
        if owner is not None and point["owner_strategy_id"] != owner:
            continue
        if point["indicator_key"] == "o" and not point["confirmed"]:
            labels.append(_minute_of(point["timestamp"]))
    return labels


def _minute_of(timestamp: int) -> int:
    return int((int(timestamp) - int(BASE.value)) // _MIN_NS)


def test_dual_stream_replace_in_on_tick_keeps_the_forming_bar() -> None:
    """双流下在 on_tick 里替换: 由 tick 攒出的形成中 bar 不受回放影响.

    回放的基础 bar 不能把它当成"已闭合"弹掉(那会误判行情源打戳方式, 此后临时点
    不再上报), 回放后它仍在: 同一根 bar 的下一笔 tick 的临时开盘价是第一笔的价格。
    """
    events: List[Any] = []
    strategy = _run_dual(_ReplaceOnTick(), on_event=events.append)
    assert strategy.seen["bars_after"] == [101.0, 102.0]
    # 第 3 分钟第二笔 tick: 形成中 bar 的开盘价仍是第一笔(503.0)
    assert strategy.at_tick[_tick_ts(3, True)] == (503.0, False)
    assert strategy.at_tick[_tick_ts(4, False)] == (504.0, False)
    assert strategy.at_tick[_tick_ts(4, True)] == (504.0, False)
    assert not strategy.__dict__.get("_intrabar_label_mismatch")
    labels = _unconfirmed_labels(events)
    assert labels.count(4) == 2 and labels.count(5) == 2


def test_dual_stream_slot_closes_its_forming_bar_on_a_covered_bar() -> None:
    """双流多槽位在 on_bar 里替换: 排在后面的槽位照样弹掉自己的形成中 bar.

    它收到的这根 bar 已入账、不再推进指标, 但由 tick 攒出的形成中 bar 仍要随之
    结束, 否则下一根 bar 的临时开盘价是上一根的。
    """
    slot = _TickWatcher()
    _run_dual(_ReplaceOnBar(), strategies_by_slot={"slot": slot})
    assert slot.at_tick[_tick_ts(3, False)] == (503.0, False)
    assert slot.at_tick[_tick_ts(3, True)] == (503.0, False)
    assert not slot.__dict__.get("_intrabar_label_mismatch")


def test_tick_history_and_tick_only_symbols_are_untouched() -> None:
    """R7: 双流会话里替换后 tick 历史逐条不变; 只有 tick 的标的的指标不变."""
    replaced = _run_dual(_ReplaceOnBar())
    untouched = _run_dual(_TickWatcher())
    before, after = replaced.seen["ticks_before"], replaced.seen["ticks_after"]
    assert after == before
    assert before == [501.0, 501.25, 502.0, 502.25]
    assert replaced.seen["bars_after"] == [101.0, 102.0]
    assert replaced.other_sma == untouched.other_sma
    assert replaced.other_sma[-1] == pytest.approx(np.mean([905.0, 905.25]))


# --- 杂项 -----------------------------------------------------------------


class _ReadyMethod(_PyMean):
    """把 is_ready 写成方法(而不是属性)的自写指标."""

    def is_ready(self) -> bool:  # type: ignore[override]
        return len(self.values) >= 5


def _ready_method_factory() -> Any:
    return _ReadyMethod(1)


class _ReadyMethodProbe(_Base):
    def on_start(self) -> None:
        self.m = self.I(factory=_ready_method_factory, name="m")


def test_info_log_calls_is_ready_when_it_is_a_method(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """R17: is_ready 是方法时要调用它, 不能把绑定方法本身当成"已就绪"."""
    with caplog.at_level(logging.INFO):
        strategy = _run(_ReadyMethodProbe())
    assert strategy.error is None, repr(strategy.error)
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.INFO and "replace_history:" in record.getMessage()
    ]
    assert len(messages) == 1, messages
    assert f"m@{SYM} 还差 1 根" in messages[0]


def test_restored_strategy_declaring_in_init_has_no_initial_state() -> None:
    """存档恢复 + __init__ 里直接传实例声明: 存档不带初始状态, 报错且一切保持原样.

    (on_start 里的声明会随恢复重跑, 重跑时传进来的新实例就是初始状态, 见
    ``test_restored_strategy_is_rebuilt_as_well``。)
    """

    class _PlainInInit(_SharedDeclaredInInit):
        def __init__(self) -> None:
            _Base.__init__(self)
            self.shared = self.I(_PyMean(3), name="shared", symbols=[SYM])

    globals()["_PlainInInit"] = _PlainInInit  # pickle 按模块属性找类
    _PlainInInit.__qualname__ = "_PlainInInit"
    first = _PlainInInit()
    first._update_incremental_indicators(_bar(500.0, -10))
    restored = _run(pickle.loads(pickle.dumps(first)))
    assert isinstance(restored.error, RuntimeError), repr(restored.error)
    assert "factory" in str(restored.error)
    assert restored.seen["still"] == restored.seen["before"]
    assert restored.seen["before"][0] == [10.0, 11.0, 12.0, 13.0]


class _Ref(_PyMean):
    """持有策略引用的自写指标(用户常这样写, 好在 update 里读策略上的东西)."""

    def __init__(self, owner: Any) -> None:
        super().__init__(3)
        self.owner = owner


def _declare_refs(strategy: Any, count: int) -> List[Any]:
    return [
        strategy.I(_Ref(strategy), name=f"r{i}", symbols=[SYM]) for i in range(count)
    ]


def test_backtest_declarations_keep_no_copy_of_the_indicator() -> None:
    """回测里声明不留初始状态副本: 不复制指标(及它引用的策略), pickle 体积不变."""
    sizes = {}
    for count in (2, 10):
        strategy: Any = Strategy()
        strategy.payload = bytes(200_000)
        _declare_refs(strategy, count)
        for name in strategy._incremental_indicators:
            assert strategy._get_incremental_registration(name).pristine is None
        sizes[count] = len(pickle.dumps(strategy))
    assert sizes[2] > 200_000
    # 多声明 8 个指标只多出指标自身的那点体积, 不是每个再带一份策略
    assert sizes[10] - sizes[2] < 20_000


def test_initial_state_copy_is_not_pickled_with_the_strategy() -> None:
    """实盘里留的初始状态副本不进存档: 存档体积不因它增大."""
    plain: Any = Strategy()
    live: Any = Strategy()
    live._set_live_market_data_owner()
    for strategy in (plain, live):
        strategy.payload = bytes(200_000)
        _declare_refs(strategy, 10)
    declaration = live._get_incremental_registration("r0")
    assert isinstance(declaration.pristine, _Ref)
    assert declaration.pristine is not declaration.base_indicator
    assert abs(len(pickle.dumps(live)) - len(pickle.dumps(plain))) < 1_000
    restored = pickle.loads(pickle.dumps(live))
    assert restored._get_incremental_registration("r0").pristine is None


def test_copy_shares_framework_objects_and_copies_user_objects() -> None:
    """副本里: 策略本身与框架挂在策略上的对象共用; 用户挂在策略上的对象照常复制."""
    strategy: Any = Strategy()
    strategy._set_live_market_data_owner()
    engine, recorder = object(), object()
    strategy._engine = engine
    strategy._indicator_recorder = recorder
    strategy.table = bytearray(1_000)

    class _Holder(_PyMean):
        def __init__(self) -> None:
            super().__init__(3)
            self.owner = strategy
            self.engine = engine
            self.recorder = recorder
            self.table = strategy.table

    strategy.I(_Holder(), name="h")
    pristine = strategy._get_incremental_registration("h").pristine
    assert pristine.owner is strategy
    assert pristine.engine is engine and pristine.recorder is recorder
    assert pristine.table == strategy.table and pristine.table is not strategy.table


class _SharedBuf:
    """与策略共用一个可变缓冲的自写指标: 取值 = 缓冲里最近 3 个的均值."""

    def __init__(self, buf: List[float]) -> None:
        self.buf = buf
        self.value: Optional[float] = None

    def update(self, x: float) -> None:
        self.buf.append(float(x))
        self.value = sum(self.buf[-3:]) / 3 if len(self.buf) >= 3 else None


class _OnStrategy(_Base):
    """指标实例本身、或它的状态对象, 同时挂在策略属性上."""

    where = "start"
    kind = "instance"

    def __init__(self) -> None:
        super().__init__()
        if self.where == "init":
            self._declare()

    def on_start(self) -> None:
        if self.where == "start":
            self._declare()

    def _declare(self) -> None:
        if self.kind == "instance":
            self.raw: Any = _PyMean(3)
        else:
            self.buf: List[float] = []
            self.raw = _SharedBuf(self.buf)
        self.ind = self.I(self.raw, name="ind", symbols=[SYM])

    def data(self) -> Any:
        return {SYM: _new_frame(range(self.at - 1, self.at + 1))}

    def _state(self) -> List[float]:
        live = self.ind.get_instance(SYM)
        return list(live.values if self.kind == "instance" else live.buf)

    def before(self) -> None:
        self.seen["before"] = self._state()

    def after(self) -> None:
        binding = self.ind.of(SYM)
        self.seen["after"] = (binding[0], binding[1], self._state())

    def later(self, bar: Bar) -> None:
        self.seen.setdefault("next", self.ind[0])


class _InstanceInInit(_OnStrategy):
    where = "init"


class _BufInStart(_OnStrategy):
    kind = "buf"


class _BufInInit(_OnStrategy):
    where, kind = "init", "buf"


@pytest.mark.parametrize(
    "strategy_cls", [_OnStrategy, _InstanceInInit, _BufInStart, _BufInInit]
)
def test_indicator_or_its_state_kept_on_the_strategy_is_still_rebuilt_fresh(
    strategy_cls: Any,
) -> None:
    """指标实例(或它的可变状态)也挂在策略属性上: 重建出的仍是全新状态.

    新历史两根(102、103)不够均值(3)的窗口, 所以还会走"未就绪还差几根"的估算:
    估算在副本上试喂, 不得改动活实例的内部状态。
    """
    strategy = _run(strategy_cls())
    assert strategy.error is None, repr(strategy.error)
    assert strategy.seen["before"] == [10.0, 11.0, 12.0, 13.0]
    assert strategy.seen["after"] == (None, None, [102.0, 103.0])
    assert strategy.seen["next"] == pytest.approx(np.mean([102.0, 103.0, 14.0]))


class _Wrapper:
    """内部包了内建指标的自写指标: 内建指标不支持 deepcopy, 整个复制不了."""

    def __init__(self) -> None:
        self.fast = aq.SMA(2)
        self.value: Optional[float] = None

    def update(self, x: float) -> None:
        self.fast.update(x)
        self.value = self.fast.value


def test_custom_indicator_wrapping_a_builtin_fails_before_anything_changes() -> None:
    """包了内建指标的自写指标留不下初始状态: 动手之前报错, 历史保持原样."""

    class _Wrapped(_SharedDeclaredInInit):
        def __init__(self) -> None:
            _Base.__init__(self)
            self.shared = self.I(_Wrapper(), name="shared", symbols=[SYM])

    strategy = _run(_Wrapped())
    assert isinstance(strategy.error, RuntimeError), repr(strategy.error)
    assert "factory" in str(strategy.error)
    assert strategy.seen["still"] == strategy.seen["before"]


def test_restored_before_any_bar_keeps_initial_state_of_init_declarations() -> None:
    """存档恢复时指标还没被推进过: __init__ 里的声明此刻就是初始状态, 装配时照留."""
    restored = pickle.loads(pickle.dumps(_PythonSharedInInit()))
    assert restored.is_restored
    _run(restored)
    assert restored.error is None, repr(restored.error)
    assert restored.seen["after"] == (None, None, 2)
    assert restored.seen["next"] == pytest.approx(np.mean([102.0, 103.0, 14.0]))


class _RefProbe(_Base):
    def on_start(self) -> None:
        self.payload = bytearray(200_000)
        self.refs = _declare_refs(self, 6)

    def data(self) -> Any:
        return {SYM: _new_frame(range(self.at - 1, self.at + 1))}

    def _snapshot(self) -> List[Any]:
        rows = []
        for binding in self.refs:
            declaration = binding._declaration()
            rows.append(
                (
                    declaration.pristine.owner is self,
                    binding.get_instance(SYM).owner is self,
                    binding.get_instance(SYM),
                    binding.of(SYM)[0],
                )
            )
        return rows

    def before(self) -> None:
        self.seen["before"] = self._snapshot()

    def after(self) -> None:
        self.seen["after"] = self._snapshot()

    def later(self, bar: Bar) -> None:
        self.seen.setdefault("next", [b[0] for b in self.refs])


def test_indicator_holding_the_strategy_is_copied_without_copying_the_strategy() -> (
    None
):
    """实盘里指标持有策略引用: 副本与重建出的指标都仍指向策略本身, 不复制策略."""
    strategy = _run(_RefProbe())
    assert strategy.error is None, repr(strategy.error)
    for stage in ("before", "after"):
        assert all(
            pristine_ok and live_ok
            for pristine_ok, live_ok, _, _ in (strategy.seen[stage])
        )
    old = [row[2] for row in strategy.seen["before"]]
    new = [row[2] for row in strategy.seen["after"]]
    assert all(a is not b for a, b in zip(old, new))
    assert [row[3] for row in strategy.seen["after"]] == [None] * 6
    expected = pytest.approx(np.mean([102.0, 103.0, 14.0]))
    assert strategy.seen["next"] == [expected] * 6


# --- 窗口周期指标与窗口历史一致 -------------------------------------------


def _wsma_factory() -> Any:
    return aq.SMA(2)


class _WindowGap(Strategy):
    """在闭合窗口的那根 bar(第 14 分钟)上替换, 新数据止于更早的地方."""

    ends = {SYM: 8}

    def __init__(self) -> None:
        super().__init__()
        self.set_history_depth(50)
        self.subscribe_bars("5min")
        self.replaced = False
        self.windows: Dict[str, List[Any]] = {SYM: [], OTHER: []}

    def on_start(self) -> None:
        self.wsma = self.I(factory=_wsma_factory, name="wsma", freq="5min")

    def on_bar(self, bar: Bar) -> None:
        if bar.symbol == SYM and _minute(bar) == 14:
            self.replace_history(
                {
                    symbol: _new_frame(range(0, end + 1))
                    for symbol, end in self.ends.items()
                }
            )
            self.replaced = True

    def on_window_bar(self, bar: Bar) -> None:
        if not self.replaced:
            return
        history = [float(v) for v in self.get_history(2, bar.symbol, freq="5min")]
        self.windows[str(bar.symbol)].append(
            (_minute(bar), float(bar.close), self.wsma[0], history)
        )


def _assert_window_indicator_matches_history(rows: List[Any]) -> None:
    for _, _, value, history in rows:
        if np.isnan(history).any():
            assert value is None
        else:
            assert value == pytest.approx(np.mean(history))


def test_window_indicator_follows_window_history_after_a_short_replacement() -> None:
    """新数据末尾早于当前 bar: 新数据聚出的窗口闭合时, 窗口周期指标不能漏掉它."""
    strategy = _run(_WindowGap(), bars=20)
    rows = strategy.windows[SYM]
    # 依次: 替换前已闭合、尚未派发的旧窗口(10:15); 新数据第 5～8 分钟聚出的窗口
    # (10:10, 由第 15 分钟的 bar 闭合); 第 15～19 分钟的窗口(10:20)
    assert [(minute, close) for minute, close, _, _ in rows] == [
        (14, 24.0),
        (9, 108.0),
        (19, 29.0),
    ]
    assert rows[0][2] is None  # 指标按新历史重建, 只吃到 10:05 一根窗口(104)
    assert rows[1][2] == pytest.approx(np.mean([104.0, 108.0]))
    assert rows[2][2] == pytest.approx(np.mean([108.0, 29.0]))
    _assert_window_indicator_matches_history(rows[1:])


def test_window_indicator_follows_history_when_replaced_in_on_window_bar() -> None:
    """在 on_window_bar 里替换(新数据同样止于更早处): 之后的窗口指标与窗口历史一致."""

    class _InWindowCallback(_WindowGap):
        def on_bar(self, bar: Bar) -> None:
            pass

        def on_window_bar(self, bar: Bar) -> None:
            if bar.symbol == SYM and _minute(bar) == 14 and not self.replaced:
                self.replace_history({SYM: _new_frame(range(0, 9))})
                self.replaced = True
                return
            super().on_window_bar(bar)

    strategy = _run(_InWindowCallback(), bars=20)
    rows = strategy.windows[SYM]
    assert [(minute, close) for minute, close, _, _ in rows] == [
        (9, 108.0),
        (19, 29.0),
    ]
    assert rows[0][2] == pytest.approx(np.mean([104.0, 108.0]))
    assert rows[1][2] == pytest.approx(np.mean([108.0, 29.0]))


def test_window_indicators_stay_consistent_when_symbols_end_differently() -> None:
    """一次替换两个标的、末尾不同: 各自的窗口周期指标都与自己的窗口历史一致."""

    class _TwoEnds(_WindowGap):
        ends = {SYM: 8, OTHER: 12}

    strategy = _run(_TwoEnds(), bars=20)
    _assert_window_indicator_matches_history(strategy.windows[SYM][1:])
    other = strategy.windows[OTHER]
    # 副标的: 新数据到第 12 分钟(第 13 分钟那根丢弃), 第 14 分钟的实盘 bar
    # 闭合 10:15 的窗口
    assert [(minute, close) for minute, close, _, _ in other] == [
        (14, 64.0),
        (19, 69.0),
    ]
    assert other[0][2] == pytest.approx(np.mean([109.0, 64.0]))
    _assert_window_indicator_matches_history(other)


# --- 新数据里已有、行情后到(或不到)的 bar ---------------------------------


class _ReplaceOnTimer(Strategy):
    """定时器定在第 3 分钟 bar 的时间戳: 回调时该 bar 尚未送达, 新数据已含它."""

    def __init__(self) -> None:
        super().__init__()
        self.set_history_depth(50)
        self.at_timer: Dict[str, Any] = {}
        self.at_bar: Dict[int, Any] = {}

    def on_start(self) -> None:
        self.sma = self.I(factory=_sma_factory, name="sma3")
        self.schedule(_stamp(3), "replace")

    def _history(self) -> List[float]:
        history = self.get_history(20, SYM, freq="bar")
        return [float(v) for v in history[~np.isnan(history)]]

    def on_timer(self, payload: str) -> None:
        if payload != "replace":
            return
        self.at_timer["before"] = self._history()
        self.replace_history({SYM: _new_frame(range(4))})
        self.at_timer["after"] = self._history()

    def on_bar(self, bar: Bar) -> None:
        if bar.symbol == SYM:
            self.at_bar[_minute(bar)] = (
                self._history(),
                self.sma[0],
                self._symbol_bar_counts[SYM],
            )


def test_replace_in_on_timer_before_the_same_stamp_bar_arrives() -> None:
    """on_timer 里替换, 新数据含同一时间戳、尚未送达的 bar: 送达时不重复入账."""
    strategy = _run(_ReplaceOnTimer())
    new = [100.0, 101.0, 102.0, 103.0]
    assert strategy.at_timer["before"] == [10.0, 11.0, 12.0]
    assert strategy.at_timer["after"] == new
    history, sma, count = strategy.at_bar[3]
    assert history == new
    assert sma == pytest.approx(np.mean(new[-3:]))
    assert count == 4
    history, sma, count = strategy.at_bar[4]
    assert history == new + [14.0]
    assert sma == pytest.approx(np.mean([102.0, 103.0, 14.0]))
    assert count == 5


def test_missing_bar_already_in_new_history_is_not_backfilled() -> None:
    """副标的缺第 3 分钟的 bar, 而新数据已含它: 引擎不再给它补一根合成 bar."""
    live = [
        bar for bar in _live_bars(8) if not (bar.symbol == OTHER and _minute(bar) == 3)
    ]
    strategy = _run(_ReplaceOther(), live_bars=live)
    new = [100.0, 101.0, 102.0, 103.0]
    assert 3 not in strategy.other
    history, sma, count = strategy.other[4]
    assert history == new + [54.0]
    assert sma == pytest.approx(np.mean([102.0, 103.0, 54.0]))
    assert count == 5
    assert strategy.windows[0] == (4, 100.0, 54.0, 5000.0)


def _future(symbol: str) -> Instrument:
    return Instrument(
        symbol=symbol,
        asset_type=AssetType.Futures,
        multiplier=10.0,
        margin_ratio=0.1,
        tick_size=0.01,
        lot_size=1,
        option_type=None,
        strike_price=None,
        expiry_date=None,
    )


def _spike_bars() -> List[Bar]:
    """副标的第 3 分钟最高价是尖峰(90), 其余同 ``_live_bars``."""
    bars = _live_bars(8)
    for index, bar in enumerate(bars):
        if bar.symbol == OTHER and _minute(bar) == 3:
            bars[index] = Bar(
                timestamp=int(bar.timestamp),
                open=53.0,
                high=90.0,
                low=52.5,
                close=53.0,
                volume=1000.0,
                symbol=OTHER,
            )
    return bars


class _Excursion(Strategy):
    """副标的做多: 第 1 分钟买、第 5 分钟卖; replace=True 时在主标的第 3 分钟替换副标的.

    新数据就是副标的已有与将到的真实行情(口径相同), 只为观察"已在新历史里、
    行情后到"的那根尖峰 bar 是否仍计入最大浮盈。
    """

    replace = True

    def __init__(self) -> None:
        super().__init__()
        self.set_history_depth(50)
        self.trades: List[Any] = []

    def on_bar(self, bar: Bar) -> None:
        minute = _minute(bar)
        if bar.symbol == SYM and minute == 3 and self.replace:
            self.replace_history(
                [b for b in _spike_bars() if b.symbol == OTHER and _minute(b) <= 3]
            )
        if bar.symbol != OTHER:
            return
        if minute == 1:
            self.buy(OTHER, 1)
        elif minute == 5:
            self.sell(OTHER, 1)
        elif minute == 7:
            self.trades = [
                (t.mfe, t.mae, t.pnl)
                for t in self.ctx.closed_trades  # type: ignore[union-attr]
            ]


def test_late_bar_already_in_new_history_still_counts_toward_excursions() -> None:
    """已在新历史里、行情后到的 bar 是真实送达的行情: 照常计入持仓的最大浮盈、浮亏."""

    class _Control(_Excursion):
        replace = False

    futures = [_future(SYM), _future(OTHER)]
    replaced = _run(_Excursion(), live_bars=_spike_bars(), instruments=futures)
    control = _run(_Control(), live_bars=_spike_bars(), instruments=futures)
    assert len(control.trades) == 1
    assert control.trades[0][0] > 20.0  # 尖峰计入了最大浮盈
    assert replaced.trades == control.trades


def test_coverage_marks_do_not_outlive_the_session_or_a_pickle() -> None:
    """回放的已入账记录只属于那一次会话: 会话结束即清, 也不随 pickle 带走."""

    class _AtLastBar(_SmaProbe):
        at = 7

    strategy = _run(_AtLastBar(), bars=8)
    assert strategy.error is None, repr(strategy.error)
    # 会话结束后, 同一个实例再收到时间戳更早的 bar 时照常推进指标
    assert not strategy.__dict__.get("_replaced_history_tails")
    length = len(strategy.sma.of(SYM))
    strategy._update_incremental_indicators(_bar(1.0, 0))
    assert len(strategy.sma.of(SYM)) == length + 1

    plain = Strategy()
    plain.__dict__["_replaced_history_tails"] = {(SYM, None): 1}
    assert "_replaced_history_tails" not in pickle.loads(pickle.dumps(plain)).__dict__
