"""Strategy.is_live: 同一份策略代码判断当前是不是实盘会话.

实盘一律走真实路径(``broker="replay"`` + ``trading_mode="paper"``), 行情是四根日线
(2024-01-02～01-05), 因此盘前回调 ``on_pre_open`` 也会触发。
"""

import pickle
from typing import Any, Dict, List, Optional

import akquant as aq
import pandas as pd
import pytest
from akquant import AssetType, Bar, Instrument, IntParam, Strategy, run_backtest

SYM = "600000.SH"
DAYS = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
CLOSES = [10.0, 11.0, 12.0, 13.0]


def _instrument() -> Instrument:
    return Instrument(
        symbol=SYM,
        asset_type=AssetType.Stock,
        multiplier=1.0,
        margin_ratio=1.0,
        tick_size=0.01,
        lot_size=1,
        option_type=None,
        strike_price=None,
        expiry_date=None,
    )


def _live_bars() -> List[Bar]:
    return [
        Bar(
            timestamp=int(pd.Timestamp(f"{day} 15:00", tz="Asia/Shanghai").value),
            open=close,
            high=close,
            low=close,
            close=close,
            volume=1000.0,
            symbol=SYM,
        )
        for day, close in zip(DAYS, CLOSES)
    ]


def _frame(n: int = 4) -> pd.DataFrame:
    index = pd.date_range("2024-01-02", periods=n, freq="B")
    return pd.DataFrame(
        {
            "date": index,
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": 1e7,
            "symbol": SYM,
        }
    )


def _backtest(strategy: Any, **kwargs: Any) -> Any:
    kwargs.setdefault("data", _frame())
    return run_backtest(strategy=strategy, symbols=SYM, show_progress=False, **kwargs)


def _live(strategy: Any, **kwargs: Any) -> Any:
    aq.run_live(
        strategy_cls=strategy,
        instruments=[_instrument()],
        broker="replay",
        trading_mode="paper",
        gateway_options={"bars": _live_bars(), "freq": "1d"},
        cash=1_000_000.0,
        show_progress=False,
        duration="60s",
        **kwargs,
    )
    return strategy


class _Probe(Strategy):
    """记录各回调里读到的 is_live."""

    def __init__(self) -> None:
        self.seen: Dict[str, Any] = {"init": self.is_live}
        self.bars: List[Any] = []
        self.pre_open: List[Any] = []

    def on_start(self) -> None:
        self.seen["start"] = self.is_live

    def on_bar(self, bar: Bar) -> None:
        self.bars.append(self.is_live)

    def on_pre_open(self, event: Dict[str, Any]) -> None:
        self.pre_open.append(self.is_live)

    def on_stop(self) -> None:
        self.seen["stop"] = self.is_live


class _Script(aq.Indicator, title="probe"):
    """指标脚本: 记录 on_start 与 on_bar 里读到的 is_live."""

    def __init__(self) -> None:
        self.seen: Dict[str, Any] = {"init": self.is_live}
        self.bars: List[Any] = []

    def on_start(self) -> None:
        self.seen["start"] = self.is_live

    def on_bar(self, bar: Bar) -> None:
        self.bars.append(self.is_live)


# ---- 回测一侧: 一律为 False


def test_backtest_callbacks_see_false() -> None:
    """run_backtest: __init__、on_start、on_bar、on_pre_open、on_stop 里都是 False."""
    strategy = _backtest(_Probe).strategy
    assert strategy.seen == {"init": False, "start": False, "stop": False}
    assert strategy.bars == [False] * 4
    assert strategy.pre_open and not any(strategy.pre_open)
    assert strategy.is_live is False


def test_backtest_slot_and_indicator_script_see_false() -> None:
    """回测里的槽位策略与指标脚本同样是 False."""
    slot = _Probe()
    script = _Script()
    _backtest(_Probe, strategies_by_slot={"other": slot}, indicators=[script])
    assert slot.seen["start"] is False and slot.bars == [False] * 4
    assert script.seen["start"] is False and script.bars == [False] * 4


class _Sweep(Strategy):
    """网格搜索 / walk-forward: 每次运行把读到的值记进类级列表(同进程)."""

    dummy = IntParam(0)
    seen: List[Any] = []

    def on_start(self) -> None:
        type(self).seen.append(("start", self.is_live))

    def on_bar(self, bar: Bar) -> None:
        type(self).seen.append(("bar", self.is_live))


def test_grid_search_sees_false() -> None:
    """run_grid_search 的每组参数都是 False."""
    _Sweep.seen = []
    aq.run_grid_search(
        strategy=_Sweep,
        param_grid={"dummy": [1, 2]},
        data=_frame(5),
        symbols=SYM,
        max_workers=1,
        show_progress=False,
    )
    assert [kind for kind, _ in _Sweep.seen].count("start") == 2
    assert all(value is False for _, value in _Sweep.seen)


def test_walk_forward_sees_false() -> None:
    """run_walk_forward 的样本内与样本外回测都是 False."""
    _Sweep.seen = []
    aq.run_walk_forward(
        strategy=_Sweep,
        param_grid={"dummy": [1]},
        data=_frame(12),
        train_period=4,
        test_period=4,
        symbols=SYM,
        max_workers=1,
        show_progress=False,
    )
    assert [kind for kind, _ in _Sweep.seen].count("start") >= 2
    assert all(value is False for _, value in _Sweep.seen)


_RESUME_LOG: List[Any] = []


class _Resume(Strategy):
    def on_resume(self) -> None:
        _RESUME_LOG.append(("resume", self.is_live))

    def on_bar(self, bar: Bar) -> None:
        _RESUME_LOG.append(("bar", self.is_live))


def test_run_from_checkpoint_sees_false(tmp_path: Any) -> None:
    """run_from_checkpoint 续跑的回调里是 False."""
    first = _backtest(_Resume, data=_frame(2))
    path = tmp_path / "run.ckpt"
    aq.save_checkpoint(first.engine, first.strategy, str(path), config=first)
    _RESUME_LOG.clear()
    aq.run_from_checkpoint(
        str(path), data=_frame(4).iloc[2:], symbols=SYM, show_progress=False
    )
    assert [kind for kind, _ in _RESUME_LOG] == ["resume", "bar", "bar"]
    assert all(value is False for _, value in _RESUME_LOG)


# ---- 实盘会话: 从 on_start 起为 True, 会话结束后恢复为 False


def test_live_callbacks_see_true_for_main_slot_and_indicator_script() -> None:
    """run_live(paper): 主策略、槽位策略、指标脚本从各自的 on_start 起都是 True."""
    main, slot, script = _Probe(), _Probe(), _Script()
    _live(main, strategies_by_slot={"other": slot}, indicators=[script])
    for strategy in (main, slot):
        assert strategy.seen == {"init": False, "start": True, "stop": True}
        assert strategy.bars == [True] * 4
        assert strategy.pre_open and all(v is True for v in strategy.pre_open)
    assert script.seen == {"init": False, "start": True}
    assert script.bars == [True] * 4
    # 会话结束(run_live 返回)后恢复
    assert [s.is_live for s in (main, slot, script)] == [False, False, False]


def test_same_instance_live_then_backtest_sees_false() -> None:
    """同一个实例先跑实盘再跑回测: 回测的回调里是 False."""
    strategy = _live(_Probe())
    assert strategy.seen["start"] is True
    strategy.seen.clear()
    strategy.bars.clear()
    strategy.pre_open.clear()
    _backtest(strategy)
    assert strategy.seen["stop"] is False
    # 复用的实例不再执行 on_start(框架的既有行为), 所以这里没有 start 记录
    assert "start" not in strategy.seen
    assert strategy.bars == [False] * 4
    assert strategy.pre_open and not any(strategy.pre_open)


def test_session_that_fails_to_start_does_not_leave_true() -> None:
    """槽位策略的 on_start 抛错使会话起不来: 各实例不残留 True."""

    class _Boom(_Probe):
        def on_start(self) -> None:
            super().on_start()
            raise ValueError("slot failed to start")

    main, slot = _Probe(), _Boom()
    with pytest.raises(ValueError, match="slot failed to start"):
        _live(main, strategies_by_slot={"other": slot})
    assert slot.seen["start"] is True
    assert main.is_live is False
    assert slot.is_live is False


def _picklable(value: Any) -> bool:
    try:
        pickle.dumps(value)
    except Exception:  # noqa: BLE001 — 任何失败都算不能 pickle
        return False
    return True


class _PickleInSession(Strategy):
    """在实盘会话的 on_bar 里 pickle 自己: 恢复出来的实例不在会话里."""

    def __init__(self) -> None:
        self.restored: List[Any] = []
        self.error: Optional[BaseException] = None

    def on_bar(self, bar: Bar) -> None:
        if self.restored or self.error is not None:
            return
        # 会话期间实例上挂着引擎对象与 runner 的闭包, 它们本身不能 pickle(存档时
        # 同样先摘掉): 只留能 pickle 的属性。
        state = {k: v for k, v in self.__getstate__().items() if _picklable(v)}
        try:
            clone = pickle.loads(pickle.dumps(state))
            other = type(self).__new__(type(self))
            other.__setstate__(clone)
            self.restored.append((self.is_live, other.is_live))
        except Exception as exc:  # noqa: BLE001 — 留给断言报告
            self.error = exc


def test_pickle_round_trip_is_false_until_next_live_session() -> None:
    """Pickle 往返后为 False(即便是在实盘会话里 pickle 的), 再进实盘会话才为 True."""
    strategy = _live(_PickleInSession())
    assert strategy.error is None, repr(strategy.error)
    assert strategy.restored == [(True, False)]

    probe = pickle.loads(pickle.dumps(_Probe()))
    assert probe.is_live is False
    _live(probe)
    assert probe.seen["start"] is True
    assert probe.is_live is False


# ---- 只读、context、用户同名属性


def test_assignment_raises_attribute_error() -> None:
    """is_live 只读: 赋值抛 AttributeError."""
    strategy = Strategy()
    assert strategy.is_live is False
    with pytest.raises(AttributeError, match="is_live 是只读属性"):
        strategy.is_live = True  # type: ignore[misc]
    assert strategy.is_live is False


@pytest.mark.parametrize("runner", [_backtest, _live])
def test_context_key_is_live_is_rejected(runner: Any) -> None:
    """Context 里带 is_live 键不能把框架属性顶掉(回测与实盘一致)."""
    with pytest.raises(AttributeError, match="is_live 是只读属性"):
        runner(_Probe(), context={"is_live": True})


@pytest.mark.parametrize("runner", [_backtest, _live])
def test_context_cannot_forge_the_internal_flag(runner: Any) -> None:
    """Context 也不能经框架内部属性伪造."""
    with pytest.raises(ValueError, match="_framework_"):
        runner(_Probe(), context={"_framework_is_live": True})


def test_subclass_may_define_its_own_is_live() -> None:
    """策略类自己定义的 is_live 优先(与其他可重写成员一致), 框架不改写它."""

    class _Own(Strategy):
        is_live = True  # 策略自己的标记, 与框架的取值相反才看得出谁生效

        def __init__(self) -> None:
            self.bars: List[Any] = []

        def on_bar(self, bar: Bar) -> None:
            self.bars.append(self.is_live)

    assert _backtest(_Own).strategy.bars == [True] * 4
    strategy = _Own()
    strategy.is_live = False  # 类里定义过, 实例上可以照常赋值
    _live(strategy)
    assert strategy.bars == [False] * 4
    assert strategy.is_live is False


# ---- 函数式策略


def _functional_callbacks(seen: List[Any]) -> Dict[str, Any]:
    def initialize(ctx: Any) -> None:
        seen.append(("initialize", ctx.is_live))

    def on_start(ctx: Any) -> None:
        seen.append(("start", ctx.is_live))

    def on_bar(ctx: Any, bar: Bar) -> None:
        seen.append(("bar", ctx.is_live))

    return {"strategy": on_bar, "initialize": initialize, "on_start": on_start}


def test_function_style_backtest_reads_false() -> None:
    """函数式策略在回测里经 ctx.is_live 读到 False."""
    seen: List[Any] = []
    callbacks = _functional_callbacks(seen)
    _backtest(callbacks.pop("strategy"), **callbacks)
    assert {kind for kind, _ in seen} == {"initialize", "start", "bar"}
    assert all(value is False for _, value in seen)


def test_function_style_live_reads_true() -> None:
    """函数式策略在实盘里经 ctx.is_live 读到 True, initialize 里也是."""
    seen: List[Any] = []
    callbacks = _functional_callbacks(seen)
    _live(callbacks.pop("strategy"), **callbacks)
    assert {kind for kind, _ in seen} == {"initialize", "start", "bar"}
    assert all(value is True for _, value in seen)


# ---- 文档推荐的写法: 用 is_live 包住手动的 replace_history


class _Shared(Strategy):
    """回测与实盘共用: 只有实盘会话才在开盘前替换历史."""

    def __init__(self) -> None:
        self.set_history_depth(20)
        self.replaced_on: List[str] = []
        self.history: Dict[str, List[float]] = {}

    def on_pre_open(self, event: Dict[str, Any]) -> None:
        if not self.is_live:
            return
        day = str(event["trading_date"])
        if day != "2024-01-05":
            return
        closes = [5.0, 5.5, 6.0]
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

    def on_bar(self, bar: Bar) -> None:
        day = pd.Timestamp(int(bar.timestamp), unit="ns", tz="Asia/Shanghai")
        self.history[day.strftime("%Y-%m-%d")] = [
            float(v) for v in self.get_history(3, SYM)
        ]


def test_documented_guard_works_in_both_entry_points() -> None:
    """同一个策略类: 回测里不调用 replace_history, 实盘里调用并生效."""
    data = _frame()
    data["close"] = CLOSES
    backtested = _backtest(_Shared, data=data).strategy
    assert backtested.replaced_on == []
    assert backtested.history["2024-01-05"] == [11.0, 12.0, 13.0]

    live = _live(_Shared())
    assert live.replaced_on == ["2024-01-05"]
    assert live.history["2024-01-05"] == [5.5, 6.0, 13.0]


def test_replace_history_in_slot_on_start_still_raises() -> None:
    """槽位策略的 on_start 里已为 True, 但还没有引擎上下文: 照旧抛 RuntimeError."""

    class _SlotStart(Strategy):
        def __init__(self) -> None:
            self.error: Optional[BaseException] = None
            self.live_at_start: Any = None

        def on_start(self) -> None:
            self.live_at_start = self.is_live
            try:
                self.replace_history({SYM: _frame(2)})
            except Exception as exc:  # noqa: BLE001 — 留给断言
                self.error = exc

    slot = _SlotStart()
    _live(_Probe(), strategies_by_slot={"other": slot})
    assert slot.live_at_start is True
    assert isinstance(slot.error, RuntimeError), repr(slot.error)
    assert "回调" in str(slot.error)


def test_backtest_entry_resets_a_stale_mark() -> None:
    """回测里恒为 False 由回测入口自己保证: 实例上残留的标记不带进回测."""
    probe = _Probe()
    probe._framework_is_live = True
    _backtest(probe)
    assert probe.seen["start"] is False
    assert probe.bars == [False] * 4
    assert probe.is_live is False


def test_pickle_state_never_carries_the_mark() -> None:
    """存档状态里不带标记; 即便旧状态里带着, 恢复后也是 False."""
    probe = _Probe()
    probe._framework_is_live = True
    assert "_framework_is_live" not in probe.__getstate__()
    restored = _Probe.__new__(_Probe)
    restored.__setstate__({"_framework_is_live": True})
    assert restored.is_live is False
