"""引擎原生多周期: subscribe_bars / on_window_bar / get_history(freq=) / 指标按周期."""

from typing import Optional

import akquant
import numpy as np
import pandas as pd
import pytest
from akquant import SMA, Strategy, run_backtest, run_grid_search
from akquant.akquant import Bar, StrategyContext
from akquant.params import IntParam


def test_bar_freq_defaults_to_none_and_is_settable() -> None:
    """Bar.freq 默认 None, 可读写, 构造函数支持 freq 关键字参数."""
    bar = Bar(1_700_000_000_000_000_000, 1.0, 2.0, 0.5, 1.5, 100.0, "X")
    assert bar.freq is None
    bar.freq = "5min"
    assert bar.freq == "5min"
    tagged = Bar(1, 1.0, 1.0, 1.0, 1.0, 1.0, "X", freq="1d")
    assert tagged.freq == "1d"
    assert "freq=1d" in repr(tagged)


def _minute_bars(symbol: str, start: str, n: int) -> list[Bar]:
    idx = pd.date_range(start, periods=n, freq="1min", tz="Asia/Shanghai")
    return [
        Bar(int(ts.value), 10.0 + i, 10.5 + i, 9.5 + i, 10.1 + i, 100.0, symbol)
        for i, ts in enumerate(idx)
    ]


class _EngineDispatchProbe(Strategy):
    """绕过 Task 5 的 Python API, 直接验证引擎会调 _on_window_bar_event_and_flush."""

    def __init__(self) -> None:
        super().__init__()
        self.window_calls: list[
            tuple[int, str, int]
        ] = []  # (ts, freq, 触发时基础 bar 数)
        self.base_seen = 0

    def on_bar(self, bar: Bar) -> None:
        self.base_seen += 1

    def _on_window_bar_event_and_flush(self, bar: Bar, ctx: object) -> None:
        self.window_calls.append((int(bar.timestamp), str(bar.freq), self.base_seen))
        return None


def test_engine_dispatches_closed_window_bars_after_base_on_bar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """绕过 Task 5 的 Python API, 直接验证引擎会同步派发闭合的窗口 bar.

    Task 5 之前 Python 侧还没有 subscribe_bars, 用工厂替换 engine.py 里的 Engine 类,
    在引擎创建后、run() 之前直接配置订阅。不能在 on_start 里配置: run() 期间再入
    Engine pymethod 会 'Already borrowed'。
    """
    import akquant.backtest.engine as engine_module

    real_engine_cls = engine_module.Engine

    def _factory() -> object:
        eng = real_engine_cls()
        eng.configure_window_subscriptions([(None, "5min", None)], 1)
        return eng

    monkeypatch.setattr(engine_module, "Engine", _factory)
    bars = _minute_bars("X", "2024-01-02 09:31:00", 7)  # 09:31..09:37
    strategy = _EngineDispatchProbe()
    run_backtest(data=bars, strategy=strategy, symbols="X", show_progress=False)
    # 09:35 闭合一根(基础周期已知 → 即时), 尾部 09:36-09:37 在结束 flush 时闭合一根
    assert [c[1] for c in strategy.window_calls] == ["5min", "5min"]
    assert strategy.window_calls[0][0] == int(
        pd.Timestamp("2024-01-02 09:35", tz="Asia/Shanghai").value
    )
    assert strategy.window_calls[0][2] == 5, "应在第 5 根基础 bar 的 on_bar 之后派发"
    assert strategy.window_calls[1][2] == 7, "尾部窗口在全部 bar 处理完后 flush"


class _WindowBuyerSlotStrategy(Strategy):
    """多 slot 累加测试用 slot A: 每根闭合窗口 bar 上都下一笔买单."""

    def on_bar(self, bar: Bar) -> None:
        return None

    def _on_window_bar_event_and_flush(self, bar: Bar, ctx: StrategyContext) -> None:
        ctx.buy(bar.symbol, 100)
        return None


class _WindowObserverSlotStrategy(Strategy):
    """多 slot 累加测试用 slot B: 记录派发时看到的 active_orders 长度."""

    def __init__(self) -> None:
        super().__init__()
        self.active_orders_seen: list[int] = []

    def on_bar(self, bar: Bar) -> None:
        return None

    def _on_window_bar_event_and_flush(self, bar: Bar, ctx: StrategyContext) -> None:
        self.active_orders_seen.append(len(ctx.active_orders))
        return None


def test_window_dispatch_accumulates_orders_across_slots() -> None:
    """窗口 bar 派发须与 on_bar 路径(StrategyProcessor)同构, 在 slot 间累积当步订单.

    同一根窗口 bar 上, 后面的 slot 应看到前面 slot 刚下的单, 而不是仅本步开始时的
    active_orders 快照。
    """
    engine = akquant.Engine()
    if not hasattr(engine, "set_strategy_slots") or not hasattr(
        engine, "set_strategy_for_slot"
    ):
        pytest.skip("Engine 未暴露多 slot 配置方法")

    symbol = "WINDOW_SLOT"
    engine.use_simple_market(0.0)
    engine.configure_sessions(sessions={"default": "ALWAYS_OPEN"})
    engine.set_fill_mode(akquant.ExecutionMode.CurrentClose, "same_cycle")
    engine.set_cash(1_000_000.0)
    engine.set_stock_fee_rules(0.0, 0.0, 0.0, 0.0)

    instr = akquant.Instrument(
        symbol=symbol,
        asset_type=akquant.AssetType.Stock,
        multiplier=1.0,
        margin_ratio=1.0,
        tick_size=0.01,
        lot_size=1.0,
    )
    engine.add_instrument(instr)
    engine.add_bars(_minute_bars(symbol, "2024-01-02 09:31:00", 7))
    engine.configure_window_subscriptions([(None, "5min", None)], 1)

    engine.set_strategy_slots(["buyer", "observer"])
    observer = _WindowObserverSlotStrategy()
    engine.set_strategy_for_slot(1, observer)
    buyer = _WindowBuyerSlotStrategy()
    engine.run(buyer, show_progress=False)

    assert observer.active_orders_seen, "observer 应至少见过一次窗口 bar 派发"
    assert observer.active_orders_seen[0] >= 1, (
        "slot B 应在同一根窗口 bar 上看到 slot A(buyer) 刚下的单"
    )


def _pandas_windows(bars: list[Bar], freq: str) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "open": [b.open for b in bars],
            "high": [b.high for b in bars],
            "low": [b.low for b in bars],
            "close": [b.close for b in bars],
            "volume": [b.volume for b in bars],
        },
        index=pd.to_datetime([b.timestamp for b in bars], utc=True).tz_convert(
            "Asia/Shanghai"
        ),
    )
    out = df.resample(freq, label="right", closed="right").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    return out.dropna(subset=["open"])  # type: ignore[no-any-return]


class _MultiWindow(Strategy):
    def __init__(self) -> None:
        super().__init__()
        self.subscribe_bars("5min")
        self.subscribe_bars("15min", callback=self.on_15m)
        self.got5: list[Bar] = []
        self.got15: list[Bar] = []
        self.order_of_events: list[str] = []
        self.hist_in_window: Optional[np.ndarray] = None
        self.inferred_in_window: Optional[np.ndarray] = None

    def on_start(self) -> None:
        self.set_history_depth(50)

    def on_bar(self, bar: Bar) -> None:
        self.order_of_events.append(f"bar:{bar.timestamp}")

    def on_window_bar(self, bar: Bar) -> None:
        assert bar.freq == "5min"
        self.got5.append(bar)
        self.order_of_events.append(f"5min:{bar.timestamp}")
        if len(self.got5) == 2:
            self.hist_in_window = self.get_history(2, bar.symbol, "close", freq="5min")
            # 回调内定档
            self.inferred_in_window = self.get_history(2, bar.symbol, "close")

    def on_15m(self, bar: Bar) -> None:
        assert bar.freq == "15min"
        self.got15.append(bar)
        self.order_of_events.append(f"15min:{bar.timestamp}")


def test_window_bars_match_pandas_resample_and_dispatch_order() -> None:
    """窗口 bar 的 OHLCV 与 pandas resample 结果一致, 多周期同步内 5min 先于 15min."""
    bars = _minute_bars("X", "2024-01-02 09:31:00", 30)  # 09:31..10:00
    strategy = _MultiWindow()
    run_backtest(data=bars, strategy=strategy, symbols="X", show_progress=False)
    # 注意: 纯 bar 输入不能传 freq (既有校验), 基础周期未知 → 延迟闭合;
    # 09:35 窗口在 09:36 那根 bar 之后派发, 尾部 10:00 窗口在结束 flush 派发。
    exp5 = _pandas_windows(bars, "5min")
    assert len(strategy.got5) == len(exp5) == 6
    for got, (ts, row) in zip(strategy.got5, exp5.iterrows()):
        assert got.timestamp == int(ts.value)  # type: ignore[attr-defined]
        assert got.open == pytest.approx(row["open"])
        assert got.high == pytest.approx(row["high"])
        assert got.low == pytest.approx(row["low"])
        assert got.close == pytest.approx(row["close"])
        assert got.volume == pytest.approx(row["volume"])
    exp15 = _pandas_windows(bars, "15min")
    assert [b.timestamp for b in strategy.got15] == [int(t.value) for t in exp15.index]
    # 同一步多周期闭合: 5min 先于 15min
    ev = strategy.order_of_events
    i5 = ev.index(f"5min:{strategy.got15[0].timestamp}")
    i15 = ev.index(f"15min:{strategy.got15[0].timestamp}")
    assert i5 < i15
    # 窗口 bar 在触发它的基础 bar 之后
    first_base_after = ev.index(f"bar:{bars[5].timestamp}")  # 09:36
    assert ev.index(f"5min:{strategy.got5[0].timestamp}") > first_base_after
    # 历史: 显式与回调内定档一致
    assert strategy.hist_in_window is not None
    assert strategy.hist_in_window.tolist() == pytest.approx(
        [strategy.got5[0].close, strategy.got5[1].close]
    )
    assert strategy.inferred_in_window is not None
    assert strategy.inferred_in_window.tolist() == strategy.hist_in_window.tolist()


class _IndicatorByFreq(Strategy):
    def __init__(self) -> None:
        super().__init__()
        self.subscribe_bars("5min")
        self.sma_base = self.I(SMA(2), name="sma_base", source="close")
        self.sma_5m = self.I(SMA(2), name="sma_5m", source="close", freq="5min")
        self.updates_5m: list[float] = []

    def on_window_bar(self, bar: Bar) -> None:
        v = self.sma_5m.value  # type: ignore[attr-defined]
        if v is not None:
            self.updates_5m.append(float(v))


def test_incremental_indicator_driven_only_by_its_freq() -> None:
    """freq='5min' 的增量指标只被窗口 bar 驱动, 不被基础 bar 驱动, 反之亦然."""
    bars = _minute_bars("X", "2024-01-02 09:31:00", 12)  # close = 10.1 + i, i=0..11
    s = _IndicatorByFreq()
    run_backtest(data=bars, strategy=s, symbols="X", show_progress=False)
    # 5min 窗口(基础周期未知 → 延迟闭合): 09:35 在 09:36 派发, 09:40 在 09:41 派发,
    # 尾部 09:41-09:42 在结束 flush → 共 3 根; SMA(2) 从第 2 根起有值 → 2 次记录
    assert len(s.updates_5m) == 2
    base_inst = s.sma_base.get_instance("X")  # type: ignore[attr-defined]
    win_inst = s.sma_5m.get_instance("X")  # type: ignore[attr-defined]
    # 窗口序列 SMA(2) = mean(09:40 窗口收盘 19.1, 尾部窗口收盘 21.1) = 20.1
    assert float(win_inst.value) == pytest.approx(20.1)
    # 基础序列 SMA(2) = mean(09:41 收盘 20.1, 09:42 收盘 21.1) = 20.6
    # —— 二者若互相驱动数值会变
    assert float(base_inst.value) == pytest.approx(20.6)


def test_subscribe_bars_validation_errors() -> None:
    """subscribe_bars/I(freq=) 的各类非法输入报错."""
    s = Strategy()
    with pytest.raises(ValueError, match="30s"):
        s.subscribe_bars("30s")
    with pytest.raises(ValueError, match="1d"):
        s.subscribe_bars("2d")
    with pytest.raises(ValueError, match="1w"):
        s.subscribe_bars("2w")
    with pytest.raises(ValueError, match="1mon"):
        s.subscribe_bars("3mon")
    with pytest.raises(ValueError, match="1mon"):
        s.subscribe_bars("1m")
    # 终点早于起点是跨午夜时段(合法); 起止相同(长度为 0)才报错
    with pytest.raises(ValueError, match="session_windows"):
        s.subscribe_bars("5min", session_windows=[("09:30", "09:30")])
    s.subscribe_bars("5min")
    with pytest.raises(ValueError, match="subscribe_bars"):
        s.I(SMA(2), name="x", freq="15min")  # 未订阅


def test_subscribe_bars_after_engine_configured_raises() -> None:
    """在 __init__ 之外(如 on_start)调用 subscribe_bars 必须报错, 不能悄悄生效."""

    class _Late(Strategy):
        def on_start(self) -> None:
            self.subscribe_bars("5min")

    with pytest.raises(RuntimeError, match="__init__"):
        run_backtest(
            data=_minute_bars("X", "2024-01-02 09:31:00", 3),
            strategy=_Late(),
            symbols="X",
            show_progress=False,
        )


def test_get_history_unsubscribed_freq_raises() -> None:
    """get_history(freq=) 未订阅该周期时报 ValueError 并指向 subscribe_bars.

    on_bar 内的异常会经 call_user_callback 转发 on_error(默认可能吞掉), 故在
    回调里自己捕获并记录, 不依赖异常是否冒出 run_backtest。
    """

    class _Probe(Strategy):
        def __init__(self) -> None:
            super().__init__()
            self.err: Optional[str] = None

        def on_start(self) -> None:
            self.set_history_depth(10)

        def on_bar(self, bar: Bar) -> None:
            if self.err is not None:
                return
            try:
                self.get_history(2, bar.symbol, "close", freq="5min")
            except ValueError as exc:
                self.err = str(exc)

    s = _Probe()
    run_backtest(
        data=_minute_bars("X", "2024-01-02 09:31:00", 3),
        strategy=s,
        symbols="X",
        show_progress=False,
    )
    assert s.err is not None and "subscribe_bars" in s.err


def test_window_freq_below_or_equal_base_rejected_when_base_known() -> None:
    """含 Tick 输入配 freq='5min' 时基础周期已知; 再订阅 5min/1min 应报错."""
    from akquant.akquant import Tick

    class _Bad(Strategy):
        def __init__(self) -> None:
            super().__init__()
            self.subscribe_bars("5min")

    ticks = [
        Tick(
            timestamp=int(
                pd.Timestamp("2024-01-02 09:31:00", tz="Asia/Shanghai").value
            ),
            price=10.0,
            volume=1.0,
            symbol="X",
        )
    ]
    with pytest.raises(ValueError, match="基础周期"):
        run_backtest(
            data=ticks, strategy=_Bad(), symbols="X", freq="5min", show_progress=False
        )


def test_current_window_returns_partial_and_symbols_filter() -> None:
    """current_window 返回正在形成的窗口快照, 且只对已订阅的 symbols 生效."""

    class _Cur(Strategy):
        def __init__(self) -> None:
            super().__init__()
            self.subscribe_bars("5min", symbols=["X"])
            self.partials: list[Optional[Bar]] = []
            self.y_windows = 0

        def on_bar(self, bar: Bar) -> None:
            if bar.symbol == "X":
                self.partials.append(self.current_window("X", "5min"))

        def on_window_bar(self, bar: Bar) -> None:
            if bar.symbol == "Y":
                self.y_windows += 1

    bars = _minute_bars("X", "2024-01-02 09:31:00", 3) + _minute_bars(
        "Y", "2024-01-02 09:31:00", 3
    )
    s = _Cur()
    run_backtest(data=bars, strategy=s, symbols=["X", "Y"], show_progress=False)
    assert all(p is not None and p.freq == "5min" for p in s.partials)
    last_partial = s.partials[-1]
    assert last_partial is not None
    assert last_partial.close == pytest.approx(bars[2].close)
    assert s.y_windows == 0


class _GenericAndSpecific(Strategy):
    """generic(全量) + 同周期同 session 的 symbol 专属订阅须合并为一条 Rust spec."""

    def __init__(self) -> None:
        super().__init__()
        self.subscribe_bars("5min")
        self.subscribe_bars("5min", callback=self.on_x, symbols=["X"])
        self.generic_seen: list[Bar] = []
        self.x_seen: list[Bar] = []

    def on_window_bar(self, bar: Bar) -> None:
        self.generic_seen.append(bar)

    def on_x(self, bar: Bar) -> None:
        self.x_seen.append(bar)


def test_generic_and_symbol_specific_subscriptions_share_one_window() -> None:
    """全量 subscribe_bars 与按 symbols 的 subscribe_bars 重叠时须合并成一条 Rust spec.

    若 Python 侧未合并直接把两条重叠 scope 下发给 Rust, `WindowAggregator` 会对
    同一根窗口重复聚合(volume 翻倍); 这里用 volume 校验没有发生双重聚合, 同时
    校验两个回调各自按 scope 精确触发且每根窗口只触发一次。

    刻意只喂 5 根 bar(而非 6 根): 基础周期未知时窗口延迟闭合, 若再多喂一根
    第 6 根会额外触发一根只含它自己的尾部 partial 窗口(结束 flush 补发), 使
    "每根窗口只触发一次"的断言与"这一根窗口没被重复聚合"的断言混在一起、
    难以区分是合并 bug 还是正常的尾部 partial 窗口。5 根不多不少刚好撑满一个
    窗口, 只在结束 flush 时整根一次性派发。
    """
    bars = _minute_bars("X", "2024-01-02 09:31:00", 5) + _minute_bars(
        "Y", "2024-01-02 09:31:00", 5
    )
    s = _GenericAndSpecific()
    run_backtest(data=bars, strategy=s, symbols=["X", "Y"], show_progress=False)

    generic_x = [b for b in s.generic_seen if b.symbol == "X"]
    generic_y = [b for b in s.generic_seen if b.symbol == "Y"]
    assert len(generic_x) == 1
    assert len(generic_y) == 1
    # on_x 只对 X 触发, 且每根窗口只触发一次(未被合并前会因两条重叠 spec 各触发一次)
    assert len(s.x_seen) == 1
    assert s.x_seen[0].symbol == "X"
    assert s.x_seen[0].timestamp == generic_x[0].timestamp
    # 未发生双重聚合: 5 根基础 bar、每根 volume=100 → 窗口 volume 应为 500, 不是 1000
    assert generic_x[0].volume == pytest.approx(500.0)
    assert s.x_seen[0].volume == pytest.approx(500.0)


class _FiveMinLog(Strategy):
    def __init__(self) -> None:
        super().__init__()
        self.subscribe_bars("5min")
        self.closed_at: list[int] = []

    def on_window_bar(self, bar: Bar) -> None:
        now = self.now
        assert now is not None
        self.closed_at.append(int(now.value))


@pytest.mark.parametrize("with_interval", [True, False])
def test_unknown_base_warning_only_for_bars_without_interval(
    caplog: pytest.LogCaptureFixture, with_interval: bool
) -> None:
    """Bar 带 interval_start 时不报“基础周期未知”且即时闭合; 不带时告警一次."""
    bars = _minute_bars("X", "2024-01-02 09:31:00", 10)
    if with_interval:
        bars = [
            Bar(
                b.timestamp,
                b.open,
                b.high,
                b.low,
                b.close,
                b.volume,
                b.symbol,
                interval_start=b.timestamp - 60_000_000_000,
            )
            for b in bars
        ]
    strategy = _FiveMinLog()
    with caplog.at_level("WARNING", logger="akquant"):
        run_backtest(data=bars, strategy=strategy, symbols="X", show_progress=False)
    hits = [r for r in caplog.records if "基础数据周期未知" in r.getMessage()]
    if with_interval:
        assert hits == []
        # 09:35 窗口在 09:35 那根即时闭合
        assert strategy.closed_at[0] == bars[4].timestamp
    else:
        assert len(hits) == 1
        assert strategy.closed_at[0] == bars[5].timestamp


def _daily_frame(start: str, end: str) -> pd.DataFrame:
    """生成 A 股交易日的日线(只有日期), 第 i 根收盘价 10 + i; 只覆盖 2024 年 1～4 月."""
    # 2024-01-02 ～ 2024-04-12 期间休市: 春节(02-09 ～ 02-16)与清明(04-04、04-05)
    closed = set(pd.date_range("2024-02-09", "2024-02-16", freq="D"))
    closed |= {pd.Timestamp("2024-04-04"), pd.Timestamp("2024-04-05")}
    days = [d for d in pd.bdate_range(start, end) if d not in closed]
    n = len(days)
    close = np.arange(n, dtype=float) + 10.0
    return pd.DataFrame(
        {
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.full(n, 100.0),
        },
        index=pd.DatetimeIndex(days),
    )


class _WeekMonth(Strategy):
    def __init__(self) -> None:
        super().__init__()
        self.subscribe_bars("1w", callback=self._on_week)
        self.subscribe_bars("1mon", callback=self._on_month)
        self.sma_w = self.I(SMA(2), name="sma_w", source="close", freq="1w")
        self.weeks: list[Bar] = []
        self.months: list[Bar] = []
        self.week_seen_at: list[int] = []
        self.last_base_ts = 0
        self.forming: Optional[Bar] = None
        self.week_hist: Optional[np.ndarray] = None

    def on_bar(self, bar: Bar) -> None:
        self.last_base_ts = int(bar.timestamp)
        self.forming = self.current_window(freq="1w")

    def _on_week(self, bar: Bar) -> None:
        self.weeks.append(bar)
        self.week_seen_at.append(self.last_base_ts)
        if len(self.weeks) >= 2:
            self.week_hist = self.get_history(2, field="close", freq="1w")

    def _on_month(self, bar: Bar) -> None:
        self.months.append(bar)


def _close_ns(day: str) -> int:
    return int(pd.Timestamp(f"{day} 15:00", tz="Asia/Shanghai").value)


def test_week_and_month_windows_from_daily_bars() -> None:
    """日线聚合周线、月线: 按交易日历分组, 标签为该周/月最后交易日收盘, 当根闭合."""
    df = _daily_frame("2024-01-02", "2024-04-12")
    s = _WeekMonth()
    run_backtest(data=df, strategy=s, symbols="X", freq="1d", show_progress=False)

    stamps = pd.DatetimeIndex(
        [pd.Timestamp(f"{d.date()} 15:00", tz="Asia/Shanghai") for d in df.index]
    )
    local = df.set_index(stamps)
    naive = stamps.tz_localize(None)
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    agg["volume"] = "sum"
    # 数据止于 04-12: 回测结束时闭合的未满月窗口, 标签仍是该月最后交易日收盘
    tail = {"1w": _close_ns("2024-04-12"), "1mon": _close_ns("2024-04-30")}
    for got, key in ((s.weeks, naive.to_period("W")), (s.months, naive.to_period("M"))):
        exp = local.groupby(key).agg(agg)
        exp_ts = [int(t.value) for t in local.index.to_series().groupby(key).max()]
        exp_ts[-1] = tail[str(got[0].freq)]
        assert [int(b.timestamp) for b in got] == exp_ts
        for bar, (_, row) in zip(got, exp.iterrows()):
            assert bar.open == pytest.approx(row["open"])
            assert bar.high == pytest.approx(row["high"])
            assert bar.low == pytest.approx(row["low"])
            assert bar.close == pytest.approx(row["close"])
            assert bar.volume == pytest.approx(row["volume"])

    week_ts = [int(b.timestamp) for b in s.weeks]
    # 春节前一周止于周四 02-08; 清明当周(04-04、04-05 休市)止于周三 04-03
    assert _close_ns("2024-02-08") in week_ts
    assert _close_ns("2024-02-09") not in week_ts
    assert _close_ns("2024-04-03") in week_ts
    assert _close_ns("2024-02-16") not in week_ts
    # 即时闭合: 周线回调发生在该周最后一根日线上, 不拖到下周第一根
    assert s.week_seen_at == week_ts
    assert s.weeks[0].freq == "1w"
    assert s.weeks[1].interval_start == week_ts[0]
    assert [int(b.timestamp) for b in s.months] == [
        _close_ns("2024-01-31"),
        _close_ns("2024-02-29"),
        _close_ns("2024-03-29"),
        _close_ns("2024-04-30"),  # 数据结束时闭合的未满月窗口
    ]
    # 历史与按周期驱动的指标
    assert s.week_hist is not None
    assert s.week_hist.tolist() == pytest.approx([s.weeks[-2].close, s.weeks[-1].close])
    inst = s.sma_w.get_instance("X")  # type: ignore[attr-defined]
    assert float(inst.value) == pytest.approx(
        (s.weeks[-2].close + s.weeks[-1].close) / 2
    )
    # 数据止于周五 04-12 且即时闭合: 最后一根基础 bar 之后没有在形成的周窗口
    assert s.forming is None


def test_week_window_from_minute_bars_keeps_forming_snapshot() -> None:
    """1 分钟基础数据上的周线: 周内可取未闭合快照, 标签为当周最后交易日收盘."""
    bars = _minute_bars("X", "2024-01-03 09:31:00", 5)

    class _Probe(Strategy):
        def __init__(self) -> None:
            super().__init__()
            self.subscribe_bars("1w")
            self.snap: Optional[Bar] = None

        def on_bar(self, bar: Bar) -> None:
            self.snap = self.current_window(freq="1w")

    s = _Probe()
    run_backtest(data=bars, strategy=s, symbols="X", freq="1min", show_progress=False)
    assert s.snap is not None
    assert int(s.snap.timestamp) == _close_ns("2024-01-05")
    assert s.snap.open == pytest.approx(10.0)
    assert s.snap.close == pytest.approx(14.1)
    assert s.snap.volume == pytest.approx(500.0)


def test_calendar_window_not_treated_as_fixed_base_interval() -> None:
    """周、月不是定长周期: 作基础周期时分钟数未知."""
    from akquant.strategy_window import base_interval_minutes, parse_window_freq

    assert parse_window_freq("1W") == ("1w", 7 * 1440)
    assert parse_window_freq("1mon") == ("1mon", 31 * 1440)
    assert base_interval_minutes("1w") is None
    assert base_interval_minutes("1mon") is None
    assert base_interval_minutes("1d") == 1440


class _Seeded(Strategy):
    """订阅日、周、月与 1h 窗口, 记录回调、历史与按周期驱动的指标."""

    def __init__(self) -> None:
        super().__init__()
        self.subscribe_bars("1h", callback=self._on_hour)
        self.subscribe_bars("1d", callback=self._on_day)
        self.subscribe_bars("1w", callback=self._on_week)
        self.subscribe_bars("1mon", callback=self._on_month)
        self.sma_d = self.I(SMA(5), name="sma_d", source="close", freq="1d")
        self.sma_m = self.I(SMA(3), name="sma_m", source="close", freq="1mon")
        self.set_history_depth(100)
        self.base_seen = 0
        self.hours: list[Bar] = []
        self.days: list[Bar] = []
        self.weeks: list[Bar] = []
        self.months: list[Bar] = []
        self.first: dict[str, object] = {}

    def on_bar(self, bar: Bar) -> None:
        self.base_seen += 1
        if self.first:
            return
        self.first["day_hist"] = self.get_history(100, field="close", freq="1d")
        self.first["week_hist"] = self.get_history(100, field="close", freq="1w")
        self.first["month_hist"] = self.get_history(100, field="close", freq="1mon")
        self.first["sma_d"] = self.sma_d.value  # type: ignore[attr-defined]
        self.first["sma_m"] = self.sma_m.value  # type: ignore[attr-defined]
        self.first["week"] = self.current_window(freq="1w")
        self.first["month"] = self.current_window(freq="1mon")
        self.first["base_hist"] = self.get_history(100, field="close")

    def _on_hour(self, bar: Bar) -> None:
        self.hours.append(bar)

    def _on_day(self, bar: Bar) -> None:
        self.days.append(bar)

    def _on_week(self, bar: Bar) -> None:
        self.weeks.append(bar)

    def _on_month(self, bar: Bar) -> None:
        self.months.append(bar)


def _session_minutes(days: list[str]) -> pd.DataFrame:
    """各交易日 09:31～11:30、13:01～15:00 的 1 分钟线, 收盘价恒为 50, 量 1."""
    stamps: list[pd.Timestamp] = []
    for day in days:
        stamps += list(pd.date_range(f"{day} 09:31", f"{day} 11:30", freq="1min"))
        stamps += list(pd.date_range(f"{day} 13:01", f"{day} 15:00", freq="1min"))
    idx = pd.DatetimeIndex(stamps).tz_localize("Asia/Shanghai")
    return pd.DataFrame(
        {"open": 50.0, "high": 51.0, "low": 49.0, "close": 50.0, "volume": 1.0},
        index=idx,
    )


def _run_seeded(daily: pd.DataFrame, minute_days: list[str]) -> _Seeded:
    s = _Seeded()
    run_backtest(
        data=_session_minutes(minute_days),
        strategy=s,
        symbols="X",
        freq="1min",
        window_preload={"1d": daily},
        show_progress=False,
    )
    return s


def test_window_preload_seeds_day_week_month_history_and_indicators() -> None:
    """日线预热: 写日/周/月窗口历史、推进 freq 指标, 不触发回调, 与分钟线无缝衔接."""
    # 日线 01-02 ～ 04-09(周二), 分钟线 04-10(周三) ～ 04-12(周五)
    daily = _daily_frame("2024-01-02", "2024-04-09")
    n = len(daily)
    s = _run_seeded(daily, ["2024-04-10", "2024-04-11", "2024-04-12"])

    # 第一根分钟线上: 日线窗口历史就是整段预热日线
    day_hist = s.first["day_hist"]
    assert isinstance(day_hist, np.ndarray)
    assert day_hist[-n:].tolist() == pytest.approx(daily["close"].tolist())
    assert np.isnan(day_hist[:-n]).all()
    # 周线、月线只含已闭合的: 01-05 ～ 04-03 共 13 周; 1、2、3 月
    week_hist = s.first["week_hist"]
    month_hist = s.first["month_hist"]
    assert isinstance(week_hist, np.ndarray) and isinstance(month_hist, np.ndarray)
    assert int((~np.isnan(week_hist)).sum()) == 13
    month_key = pd.DatetimeIndex(daily.index).to_period("M")
    month_end = daily.groupby(month_key)["close"].last()
    assert month_hist[-3:].tolist() == pytest.approx(month_end.iloc[:3].tolist())
    assert np.isnan(month_hist[:-3]).all()
    # 指标已由预热的窗口 bar 推进
    assert s.first["sma_d"] == pytest.approx(daily["close"].iloc[-5:].mean())
    assert s.first["sma_m"] == pytest.approx(month_end.iloc[:3].mean())
    # 基础周期历史不含日线
    base_hist = s.first["base_hist"]
    assert isinstance(base_hist, np.ndarray)
    seen = base_hist[~np.isnan(base_hist)]
    assert seen.tolist() == pytest.approx([50.0] * len(seen))
    # 自动推断的 warmup 让首次 on_bar 落在第 len(seen) 根分钟线上
    assert 1 <= len(seen) <= 10
    # 衔接: 在形成的周窗口从 04-08 的日线开始, 已并入 04-08、04-09 两根日线
    week = s.first["week"]
    assert isinstance(week, Bar)
    assert week.open == pytest.approx(daily["open"].iloc[-2])
    assert week.volume == pytest.approx(200.0 + len(seen))
    assert int(week.timestamp) == _close_ns("2024-04-12")
    month = s.first["month"]
    assert isinstance(month, Bar)
    assert month.open == pytest.approx(daily.loc["2024-04-01", "open"])

    # 预热不触发回调: 回调只来自运行期
    assert s.base_seen == 3 * 240 - (len(seen) - 1)
    assert [int(b.timestamp) for b in s.days] == [
        _close_ns(d) for d in ("2024-04-10", "2024-04-11", "2024-04-12")
    ]
    assert len(s.hours) == 12
    # 周五闭合的周线是完整的五天: 两根日线 + 三天分钟线
    assert [int(b.timestamp) for b in s.weeks] == [_close_ns("2024-04-12")]
    assert s.weeks[0].open == pytest.approx(daily["open"].iloc[-2])
    assert s.weeks[0].volume == pytest.approx(200.0 + 3 * 240.0)
    assert s.weeks[0].interval_start == _close_ns("2024-04-03")
    assert n == 63


def test_window_preload_drops_days_covered_by_base_data() -> None:
    """不早于基础数据第一根 bar 的日线丢弃: 重叠的交易日只由分钟线聚合一次."""
    # 日线到 04-12, 分钟线从 04-10 起: 04-10 ～ 04-12 三根日线被丢弃
    daily = _daily_frame("2024-01-02", "2024-04-12")
    s = _run_seeded(daily, ["2024-04-10", "2024-04-11", "2024-04-12"])
    day_hist = s.first["day_hist"]
    assert isinstance(day_hist, np.ndarray)
    assert day_hist[~np.isnan(day_hist)].tolist() == pytest.approx(
        daily["close"].iloc[:-3].tolist()
    )
    assert s.weeks[0].volume == pytest.approx(200.0 + 3 * 240.0)
    # 分钟线聚合出的日线: 量是 240 根分钟线之和, 不是日线的 100
    assert [b.volume for b in s.days] == pytest.approx([240.0] * 3)


def test_window_preload_matches_full_minute_run_for_weekly_bars() -> None:
    """预热后的周线回调序列与标签, 和不预热只跑分钟线时一致(从衔接后那一周起)."""
    days = ["2024-04-08", "2024-04-09", "2024-04-10", "2024-04-11", "2024-04-12"]
    plain = _Seeded()
    run_backtest(
        data=_session_minutes(days),
        strategy=plain,
        symbols="X",
        freq="1min",
        show_progress=False,
    )
    seeded = _run_seeded(_daily_frame("2024-01-02", "2024-04-03"), days)
    assert [int(b.timestamp) for b in seeded.weeks] == [
        int(b.timestamp) for b in plain.weeks
    ]
    assert seeded.weeks[0].volume == pytest.approx(plain.weeks[0].volume)
    assert [int(b.timestamp) for b in seeded.hours] == [
        int(b.timestamp) for b in plain.hours
    ]


def test_window_preload_validation() -> None:
    """键只能是 '1d'; 不是映射报 TypeError; 没有可预热的订阅只告警."""
    daily = _daily_frame("2024-01-02", "2024-04-09")
    minutes = _session_minutes(["2024-04-10"])
    with pytest.raises(ValueError, match="1d"):
        run_backtest(
            data=minutes,
            strategy=_Seeded(),
            symbols="X",
            freq="1min",
            window_preload={"1w": daily},
            show_progress=False,
        )
    with pytest.raises(TypeError, match="window_preload"):
        run_backtest(
            data=minutes,
            strategy=_Seeded(),
            symbols="X",
            freq="1min",
            window_preload=daily,  # type: ignore[arg-type]
            show_progress=False,
        )

    class _HourOnly(Strategy):
        def __init__(self) -> None:
            super().__init__()
            self.subscribe_bars("1h")
            self.seen = 0

        def on_window_bar(self, bar: Bar) -> None:
            self.seen += 1

    s = _HourOnly()
    run_backtest(
        data=minutes,
        strategy=s,
        symbols="X",
        freq="1min",
        window_preload={"1d": daily},
        show_progress=False,
    )
    assert s.seen == 4


def test_window_preload_with_start_time_keeps_indicator_continuous() -> None:
    """传了 start_time: 预热日线之后、start_time 之前由分钟线聚合的窗口也推进指标."""
    # 日线到 04-03, 分钟线 04-08 ～ 04-12, 从 04-11 开始交易
    daily = _daily_frame("2024-01-02", "2024-04-03")
    days = ["2024-04-08", "2024-04-09", "2024-04-10", "2024-04-11", "2024-04-12"]
    s = _Seeded()
    run_backtest(
        data=_session_minutes(days),
        strategy=s,
        symbols="X",
        freq="1min",
        start_time="2024-04-11",
        window_preload={"1d": daily},
        show_progress=False,
    )
    # 首次 on_bar 在 04-11: 日线指标的最近 5 根是 04-02、04-03 两根预热日线与
    # 04-08 ～ 04-10 三根由分钟线聚合的日线(收盘 50)
    expected = (daily["close"].iloc[-2:].sum() + 3 * 50.0) / 5
    assert s.first["sma_d"] == pytest.approx(expected)
    day_hist = s.first["day_hist"]
    assert isinstance(day_hist, np.ndarray)
    assert day_hist[-3:].tolist() == pytest.approx([50.0] * 3)
    # start_time 之前不触发回调
    assert [int(b.timestamp) for b in s.days] == [
        _close_ns("2024-04-11"),
        _close_ns("2024-04-12"),
    ]


def test_window_preload_callable_is_called_on_demand() -> None:
    """window_preload 传函数: 订阅了日/周/月窗口才调用, 参数为 (标的, "1d", 根数)."""
    daily = _daily_frame("2024-01-02", "2024-04-09")
    calls: list[tuple[list[str], str, int]] = []

    def fetch(symbols: list[str], freq: str, count: int) -> pd.DataFrame:
        calls.append((list(symbols), freq, count))
        return daily

    days = ["2024-04-10", "2024-04-11", "2024-04-12"]
    s = _Seeded()
    run_backtest(
        data=_session_minutes(days),
        strategy=s,
        symbols="X",
        freq="1min",
        window_preload=fetch,
        show_progress=False,
    )
    # 最粗的是月线, 指标周期 5: max(30, 1.5 × 5) × 23 = 690
    assert calls == [(["X"], "1d", 690)]
    day_hist = s.first["day_hist"]
    assert isinstance(day_hist, np.ndarray)
    assert day_hist[-len(daily) :].tolist() == pytest.approx(daily["close"].tolist())

    class _HourOnly(Strategy):
        def __init__(self) -> None:
            super().__init__()
            self.subscribe_bars("1h")

        def on_bar(self, bar: Bar) -> None:
            return None

    calls.clear()
    run_backtest(
        data=_session_minutes(days),
        strategy=_HourOnly(),
        symbols="X",
        freq="1min",
        window_preload=fetch,
        show_progress=False,
    )
    assert calls == [], "没有订阅日线、周线、月线窗口时不取数"


def test_window_preload_callable_error_propagates() -> None:
    """取数函数抛出的异常原样向外抛, 不静默跳过预热."""

    def fetch(symbols: list[str], freq: str, count: int) -> pd.DataFrame:
        raise RuntimeError("日线下载失败")

    with pytest.raises(RuntimeError, match="日线下载失败"):
        run_backtest(
            data=_session_minutes(["2024-04-10"]),
            strategy=_Seeded(),
            symbols="X",
            freq="1min",
            window_preload=fetch,
            show_progress=False,
        )


class _GridDailySma(Strategy):
    """日线窗口上的均线有值才买入: 没有预热时三天的分钟线攒不出均线."""

    n = IntParam(3)

    def __init__(self) -> None:
        super().__init__()
        self.subscribe_bars("1d")
        period = int(self.params.n)
        self.sma = self.I(factory=lambda: SMA(period), name="sma_d", freq="1d")
        self._done = False

    def on_bar(self, bar: Bar) -> None:
        if self._done:
            return
        self._done = True
        value = self.sma[0]
        if value == value:
            self.buy(bar.symbol, 100)


class _GridNoWindow(Strategy):
    n = IntParam(3)

    def on_bar(self, bar: Bar) -> None:
        return None


def test_grid_search_resolves_window_preload_callable_once() -> None:
    """参数优化: 按需取数函数在主进程里只调用一次, 结果供各工作进程共用."""
    daily = _daily_frame("2024-01-02", "2024-04-09")
    calls: list[tuple[list[str], str, int]] = []

    # 局部函数不能 pickle: 能跑通说明它没有被传给工作进程
    def fetch(symbols: list[str], freq: str, count: int) -> pd.DataFrame:
        calls.append((list(symbols), freq, count))
        return daily

    days = ["2024-04-10", "2024-04-11", "2024-04-12"]
    results = run_grid_search(
        strategy=_GridDailySma,
        param_grid={"n": [3, 40]},
        data=_session_minutes(days),
        symbols="X",
        freq="1min",
        window_preload=fetch,
        max_workers=2,
        show_progress=False,
        return_df=True,
    )
    assert isinstance(results, pd.DataFrame)
    # 根数按各组参数里最大的指标周期: max(30, 1.5 × 40) × 1 = 60
    assert calls == [(["X"], "1d", 60)]
    assert len(results) == 2
    assert (np.asarray(results["execution_count"], dtype=float) == 1).all()

    calls.clear()
    run_grid_search(
        strategy=_GridNoWindow,
        param_grid={"n": [3, 40]},
        data=_session_minutes(days),
        symbols="X",
        freq="1min",
        window_preload=fetch,
        max_workers=1,
        show_progress=False,
        return_df=True,
    )
    assert calls == [], "没有订阅日线、周线、月线窗口时不取数"
