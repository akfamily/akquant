"""freq 参数: 把 tick 聚合成 bar.

没有框架直接在裸 tick 上算 bar 型指标(NautilusTrader / QuantConnect Lean 都
要求先经聚合器), 故 AKQuant 用 ``freq`` 扮演这一角色。
"""

from typing import Any, List

import pandas as pd
import pytest
from akquant import Strategy, run_backtest
from akquant.akquant import Bar, Tick
from akquant.backtest.fill_mode import CurrentClose

SYMBOL = "TKAGG"
_BASE_NS = 1_672_707_000_000_000_000
_MINUTE_NS = 60_000_000_000


def _ns(minutes: int, seconds: int = 0) -> int:
    """构造纳秒级时间戳."""
    return _BASE_NS + minutes * _MINUTE_NS + seconds * 1_000_000_000


def _tick(minutes: int, seconds: int, price: float, volume: float) -> Tick:
    """构造一个 tick."""
    return Tick(
        timestamp=_ns(minutes, seconds),
        price=price,
        volume=volume,
        symbol=SYMBOL,
    )


class _BothRecorder(Strategy):
    """同时记录 bar 与 tick."""

    def __init__(self) -> None:
        """初始化记录容器."""
        self.bars: List[Bar] = []
        self.ticks: List[Tick] = []

    def on_start(self) -> None:
        """订阅标的."""
        self.subscribe(SYMBOL)

    def on_bar(self, bar: Any) -> None:
        """记录合成 bar."""
        self.bars.append(bar)

    def on_tick(self, tick: Any) -> None:
        """记录原始 tick."""
        self.ticks.append(tick)


STOCK = "600000.SH"


def _stock_tick(clock: str, price: float, volume: float = 100.0) -> Tick:
    """构造 2024-01-02(周二)上海时间 ``clock`` 的 A 股 tick."""
    ts = int(pd.Timestamp(f"2024-01-02 {clock}", tz="Asia/Shanghai").value)
    return Tick(timestamp=ts, price=price, volume=volume, symbol=STOCK)


class _StockRecorder(_BothRecorder):
    """记录 A 股标的的 bar 与 tick."""

    def on_start(self) -> None:
        """订阅标的."""
        self.subscribe(STOCK)


def _run_stock(ticks: List[Tick], freq: str) -> List[str]:
    """跑一次 A 股 tick 回测, 返回合成 bar 的上海时间 ``HH:MM`` 标签."""
    strategy = _StockRecorder()
    run_backtest(
        data=ticks,
        strategy=strategy,
        symbols=[STOCK],
        initial_cash=100_000.0,
        show_progress=False,
        fill_policy=CurrentClose(),
        freq=freq,
    )
    return [
        pd.Timestamp(int(bar.timestamp), unit="ns", tz="UTC")
        .tz_convert("Asia/Shanghai")
        .strftime("%H:%M")
        for bar in strategy.bars
    ]


def test_freq_hour_bars_start_at_stock_session_open() -> None:
    """A 股 60 分钟合成 bar 从 09:30 起算(10:30、11:30), 与行情服务的 K 线一致."""
    ticks = [
        _stock_tick("09:31:00", 10.0),
        _stock_tick("10:15:00", 10.2),
        _stock_tick("10:30:05", 10.4),
        _stock_tick("11:29:00", 10.6),
        _stock_tick("13:00:05", 10.8),
    ]
    assert _run_stock(ticks, "60min") == ["10:30", "11:30"]


def test_freq_minute_bars_keep_opening_auction_as_own_bar() -> None:
    """1 分钟周期: 开盘集合竞价的 tick 单独成一根 09:30 的 bar, 不出 09:26 的 bar."""
    ticks = [
        _stock_tick("09:25:03", 10.0),
        _stock_tick("09:30:05", 10.2),
        _stock_tick("09:31:05", 10.4),
    ]
    assert _run_stock(ticks, "1min") == ["09:30", "09:31"]


def test_freq_five_minute_bars_merge_opening_auction_into_first_bar() -> None:
    """5 分钟周期: 开盘集合竞价的 tick 并入首根 (09:30, 09:35]."""
    ticks = [
        _stock_tick("09:25:03", 10.0),
        _stock_tick("09:31:00", 10.2),
        _stock_tick("09:35:01", 10.4),
    ]
    assert _run_stock(ticks, "5min") == ["09:35"]


def _minute_one_ticks() -> List[Tick]:
    """(1:00, 2:00] 内的 4 个 tick, 下一区间 1 个(用于封闭这根 bar).

    右闭分桶: 恰在 2:00 的 tick 属于 (1:00, 2:00]。BarAggregator 无 flush: 最后
    一个未满周期不会发出, 故 2:15 的 tick 只用来触发前一根 bar 的封闭, 本身不
    产生 bar。
    """
    return [
        _tick(1, 15, 10.0, 100.0),
        _tick(1, 30, 10.6, 200.0),
        _tick(1, 45, 9.8, 150.0),
        _tick(2, 0, 10.2, 50.0),
        _tick(2, 15, 11.0, 300.0),
    ]


def _run(data: List[Any], freq: Any = None) -> _BothRecorder:
    """跑一次回测并返回策略实例."""
    strategy = _BothRecorder()
    run_backtest(
        data=data,
        strategy=strategy,
        symbols=[SYMBOL],
        initial_cash=100_000.0,
        show_progress=False,
        fill_policy=CurrentClose(),
        freq=freq,
    )
    return strategy


def test_freq_delivers_both_ticks_and_synthesized_bars() -> None:
    """Freq 下原始 tick 仍投递, 且额外收到合成 bar."""
    strategy = _run(_minute_one_ticks(), freq="1min")

    assert len(strategy.ticks) == 5, "原始 tick 必须照常投递"
    assert len(strategy.bars) >= 1, "未收到任何合成 bar"


def test_synthesized_bar_has_real_ohlc() -> None:
    """合成 bar 的 OHLC 非恒等——这正是聚合的价值."""
    strategy = _run(_minute_one_ticks(), freq="1min")

    first = strategy.bars[0]
    assert float(first.open) == pytest.approx(10.0)
    assert float(first.high) == pytest.approx(10.6)
    assert float(first.low) == pytest.approx(9.8)
    assert float(first.close) == pytest.approx(10.2)
    assert float(first.high) != float(first.low), "OHLC 恒等说明聚合没生效"


def test_synthesized_bar_volume_sums_tick_volumes() -> None:
    """合成 bar 的成交量等于区间内 tick 量之和, 一笔不落.

    ``BarAggregator`` **默认**按累计口径解释 ``volume``(内部算差分), 那是 CTP 日累计
    Volume 的语义; 该口径下每个 symbol 的**首笔**量会被丢弃——首次调用会把
    ``last_cumulative_volumes[symbol]`` 播种为本次自己的 volume, 差分恒为 0。
    回测传的是**单笔量**, 故适配层构造聚合器时传 ``volume_is_cumulative=False``,
    让它直接计入每一笔, **不是**在 Python 侧做累加。
    本测试守住这条: 100+200+150+50 必须得到 500; 得到 400 说明口径又回退成累计了。
    """
    strategy = _run(_minute_one_ticks(), freq="1min")

    first = strategy.bars[0]
    assert float(first.volume) == pytest.approx(500.0), (
        "(1:00, 2:00] 4 个 tick 量为 100+200+150+50=500; "
        "若得到 0 或接近 0, 说明 volume 未做累计适配"
    )


def test_freq_without_ticks_declares_bar_period() -> None:
    """Freq 给了但数据里没有 tick: 作为 bar 周期声明, 区间起点 = 时间戳 - 周期."""
    bar = Bar(
        timestamp=_ns(1),
        open=10.0,
        high=10.5,
        low=9.5,
        close=10.0,
        volume=1000.0,
        symbol=SYMBOL,
    )

    strategy = _run([bar], freq="1min")

    assert [b.interval_start for b in strategy.bars] == [_ns(1) - 60 * 10**9]


def test_sub_minute_freq_raises() -> None:
    """秒级 freq 明确报错, 不静默取整."""
    with pytest.raises(ValueError, match="整数分钟"):
        _run(_minute_one_ticks(), freq="30s")


def test_no_freq_yields_no_bars() -> None:
    """回归防护: 不传 freq 时不得凭空产生 bar."""
    strategy = _run(_minute_one_ticks())

    assert len(strategy.ticks) == 5
    assert strategy.bars == []


def test_synthesized_bar_never_precedes_its_source_ticks() -> None:
    """合成 bar 的时间戳必须 >= 形成它的最后一个 tick, 否则策略读到未来.

    ``BarAggregator`` 给封闭的 bar 打**区间起点**时间戳。live 下无害: bar 是在下一
    区间的 tick 到达时才发出的, 墙钟顺序保护了消费者。但回测里 ``run_backtest`` 会
    ``feed.sort()``, 按该起点时间戳重排后 bar 落到形成它的 tick **之前**, 于是
    ``on_bar`` 拿到的 high/low/close 来自尚未发生的 tick。

    实测的错误顺序(第 1 分钟 60s=10.0, 90s=20.0 尖峰, 105s=10.5):
        TICK off= 60s  10.0
        BAR  off= 60s  high=20.0   <- 在尖峰发生前就知道它
        TICK off= 90s  20.0
    """
    strategy = _BothRecorder()
    run_backtest(
        data=_minute_one_ticks(),
        freq="1min",
        strategy=strategy,
        symbols=[SYMBOL],
        initial_cash=100_000.0,
        show_progress=False,
        fill_policy=CurrentClose(),
    )

    assert strategy.bars, "未产生合成 bar"
    first_bar_ts = int(strategy.bars[0].timestamp)
    contributing = [
        int(t.timestamp)
        for t in strategy.ticks
        if _ns(1, 0) < int(t.timestamp) <= _ns(2, 0)
    ]
    assert contributing, "(1:00, 2:00] 没有 tick"
    assert first_bar_ts >= max(contributing), (
        f"合成 bar 时间戳 {first_bar_ts} 早于其最后贡献 tick {max(contributing)}: "
        "策略会读到未来数据"
    )


def _sh_ns(text: str) -> int:
    """上海本地时刻 -> UTC 纳秒."""
    import pandas as pd

    return int(pd.Timestamp(text, tz="Asia/Shanghai").value)


class _OrderRecorder(Strategy):
    """按到达顺序记录 tick/bar, 以及 bar 到达时的交易日."""

    def __init__(self) -> None:
        """初始化记录容器."""
        self.events: List[Any] = []
        self.bar_days: List[Any] = []

    def on_start(self) -> None:
        """订阅标的."""
        self.subscribe(SYMBOL)

    def on_bar(self, bar: Any) -> None:
        """记录合成 bar 及其交易日."""
        self.events.append(("bar", int(bar.timestamp), bar))
        self.bar_days.append((int(bar.timestamp), self.trading_day))

    def on_tick(self, tick: Any) -> None:
        """记录原始 tick."""
        self.events.append(("tick", int(tick.timestamp), tick))


def test_close_tick_at_1500_belongs_to_same_day_bar() -> None:
    """15:00:00 那笔 tick 归入 (14:59, 15:00] 的 bar: 收盘价与量正确且属当日.

    左闭分桶会把它放进 (15:00, 15:01] 那根, 收盘价/量缺一笔且被归到下一交易日。
    同一时刻 15:00 的 tick 与 bar: tick 先到, bar 后到(bar 不得早于其源 tick)。
    """
    import datetime as dt

    def tick(text: str, price: float, volume: float) -> Tick:
        return Tick(timestamp=_sh_ns(text), price=price, volume=volume, symbol=SYMBOL)

    ticks = [
        tick("2023-01-03 14:59:30", 10.0, 100.0),
        tick("2023-01-03 15:00:00", 10.5, 200.0),
        tick("2023-01-04 09:30:01", 11.0, 50.0),
        tick("2023-01-04 09:30:30", 11.2, 10.0),
        tick("2023-01-04 09:31:05", 11.4, 10.0),
    ]
    strategy = _OrderRecorder()
    run_backtest(
        data=ticks,
        strategy=strategy,
        symbols=[SYMBOL],
        initial_cash=100_000.0,
        show_progress=False,
        fill_policy=CurrentClose(),
        freq="1min",
    )

    close_ns = _sh_ns("2023-01-03 15:00:00")
    bars = {ts: obj for kind, ts, obj in strategy.events if kind == "bar"}
    assert close_ns in bars, f"没有以 15:00 结尾的 bar: {sorted(bars)}"
    close_bar = bars[close_ns]
    assert float(close_bar.close) == pytest.approx(10.5)
    assert float(close_bar.volume) == pytest.approx(300.0)
    assert close_bar.interval_start == _sh_ns("2023-01-03 14:59:00")
    # 当日收盘后不应再有 bar(15:00:00 那笔不得开出 15:00-15:01 的 bar)
    assert all(ts <= close_ns or ts >= _sh_ns("2023-01-04 09:30:00") for ts in bars), (
        sorted(bars)
    )
    assert dict(strategy.bar_days)[close_ns] == dt.date(2023, 1, 3)
    # 同刻排序: 15:00 的 tick 在 15:00 的 bar 之前
    order = [(kind, ts) for kind, ts, _ in strategy.events if ts == close_ns]
    assert order == [("tick", close_ns), ("bar", close_ns)]


class _SessionBarRecorder(Strategy):
    """记录 STOCK 的合成 bar 时间戳及其到达时的交易日."""

    def __init__(self) -> None:
        """初始化记录容器."""
        self.bars: List[Any] = []

    def on_start(self) -> None:
        """订阅标的."""
        self.subscribe(STOCK)

    def on_bar(self, bar: Any) -> None:
        """记录合成 bar 与交易日."""
        self.bars.append((int(bar.timestamp), self.trading_day))


def test_freq_bars_on_non_session_day_use_data_adjusted_calendar() -> None:
    """周末数据未传 trading_calendar: 补入日历后再分桶, 合成 bar 与引擎交易日一致.

    共享主解析器后, 日历修正提前到聚合前生效: 周六数据的 60 分钟 bar 落在
    10:30、11:30(时段分桶), 而不是未修正时的绝对时间取整 10:00、11:00; 策略上的
    ``_framework_tick_bar_resolver`` 也带修正后的日历, intrabar 标签预测与合成 bar
    一致。
    """
    import datetime as dt

    saturday = "2024-01-06"  # 周六, 缺省 A 股日历不是交易日
    clocks = ["09:31:00", "10:15:00", "10:30:05", "11:29:00", "13:00:05"]
    ticks = [
        Tick(
            timestamp=_sh_ns(f"{saturday} {clock}"),
            price=10.0 + i,
            volume=100.0,
            symbol=STOCK,
        )
        for i, clock in enumerate(clocks)
    ]
    strategy = _SessionBarRecorder()
    run_backtest(
        data=ticks,
        strategy=strategy,
        symbols=[STOCK],
        initial_cash=100_000.0,
        show_progress=False,
        fill_policy=CurrentClose(),
        freq="60min",
    )
    labels = [
        pd.Timestamp(ts, unit="ns", tz="UTC")
        .tz_convert("Asia/Shanghai")
        .strftime("%H:%M")
        for ts, _ in strategy.bars
    ]
    assert labels == ["10:30", "11:30"]
    assert {day for _, day in strategy.bars} == {dt.date(2024, 1, 6)}
    resolver = strategy.__dict__["_framework_tick_bar_resolver"]
    assert resolver.is_session_day(dt.date(2024, 1, 6))
    end, _ = resolver.tick_bar_bounds(
        STOCK, _sh_ns(f"{saturday} 09:31:00"), 60 * 60 * 1_000_000_000
    )
    assert end == _sh_ns(f"{saturday} 10:30:00")


class _TwoSymbolRecorder(Strategy):
    """订阅两个标的并记录合成 bar."""

    def __init__(self) -> None:
        """初始化记录容器."""
        self.bars: List[Any] = []

    def on_start(self) -> None:
        """订阅标的."""
        self.subscribe("600000.SH")
        self.subscribe("000001.SZ")

    def on_bar(self, bar: Any) -> None:
        """记录 bar."""
        self.bars.append(bar)


def test_tick_bar_resolver_active_symbols_match_all_registered_instruments() -> None:
    """共享解析器的在用标的为全部已登记合约(含只有 bar 的标的), 不只 tick 标的.

    600000.SH 用自定义时段表(收盘 15:15), 000001.SZ 用缺省股票时段表(收盘 15:00)。
    数据只有 000001.SZ 的 tick 与 600000.SH 的 bar: 解析器会话级收盘须取两者最大
    15:15(与引擎 ensure_session_resolver 的在用集合一致), 而非只看 tick 标的的 15:00。
    """
    import datetime as dt

    bar = Bar(
        _sh_ns("2024-01-02 15:15:00"),
        10.0,
        10.0,
        10.0,
        10.0,
        100.0,
        "600000.SH",
    )
    ticks = [
        Tick(
            timestamp=_sh_ns("2024-01-02 09:31:00"),
            price=10.0,
            volume=100.0,
            symbol="000001.SZ",
        ),
        Tick(
            timestamp=_sh_ns("2024-01-02 09:32:00"),
            price=10.1,
            volume=100.0,
            symbol="000001.SZ",
        ),
    ]
    strategy = _TwoSymbolRecorder()
    run_backtest(
        data=[bar, *ticks],
        strategy=strategy,
        symbols=["600000.SH", "000001.SZ"],
        initial_cash=100_000.0,
        show_progress=False,
        fill_policy=CurrentClose(),
        freq="1min",
        sessions={"600000": [("09:30", "15:15", "continuous")]},
    )
    resolver = strategy.__dict__["_framework_tick_bar_resolver"]
    assert resolver.session_day_end(dt.date(2024, 1, 2)) == _sh_ns(
        "2024-01-02 15:15:00"
    )
