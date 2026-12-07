"""run_live 用日线给日线、周线、月线窗口预热.

行情源经 ``GatewayBundle.period_history_provider`` 提供日线, 或由调用方用
``run_live(window_preload=)`` 直接给。全部走真实实盘路径(``broker="replay"`` +
``trading_mode="paper"``): 把内置的 replay 行情源临时包一层, 往它的 bundle 上挂假的
提供方(用后还原)。

日线取 2026-07-01～2026-08-24 的 39 个交易日, 第 ``i`` 个交易日收盘 ``100 + i``:
7 月 23 个交易日(月线收盘 122), 08-24 收盘 138。实盘行情从 2026-08-25 起。
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import akquant as aq
import numpy as np
import pandas as pd
import pytest
from akquant import AssetType, Instrument, Strategy, run_live
from akquant.akquant import Bar, DataFeed
from akquant.gateway import GatewayBundle
from akquant.gateway.factory import create_gateway_bundle
from akquant.gateway.registry import (
    get_broker_builder,
    register_broker,
    unregister_broker,
)

SYM = "600000.SH"
_TRADER_ONLY = "trader_only_wp_test"
DAYS = [str(day.date()) for day in pd.bdate_range("2026-07-01", "2026-08-24")]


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


def _bar(stamp: str, close: float, volume: float = 1000.0) -> Bar:
    return Bar(
        timestamp=int(pd.Timestamp(stamp, tz="Asia/Shanghai").value),
        open=close - 0.2,
        high=close + 0.5,
        low=close - 0.5,
        close=close,
        volume=volume,
        symbol=SYM,
    )


def _daily(upto: int = len(DAYS), scale: float = 1.0) -> List[Bar]:
    """前 upto 个交易日的日线(时间戳打在 15:00); scale=0.5 即除权后的新口径."""
    return [_bar(f"{DAYS[i]} 15:00", (100.0 + i) * scale) for i in range(upto)]


def _minutes(day: str, clocks: Sequence[str], start: float) -> List[Bar]:
    return [_bar(f"{day} {clock}", start + i) for i, clock in enumerate(clocks)]


def _live_minutes() -> List[Bar]:
    return _minutes("2026-08-25", ["09:31", "09:32", "09:33", "09:34", "09:35"], 20.0)


@dataclass
class _PeriodProvider:
    """记录调用参数的假 period_history_provider; 第 k 次调用返回 ``script[k]``."""

    script: Dict[int, Any] = field(default_factory=dict)
    calls: List[Tuple[List[str], str, int]] = field(default_factory=list)

    def __call__(self, symbols: Sequence[str], freq: str, count: int) -> List[Bar]:
        index = len(self.calls)
        self.calls.append((list(symbols), freq, count))
        answer = self.script.get(index)
        if isinstance(answer, BaseException):
            raise answer
        return list(_daily() if answer is None else answer)


@dataclass
class _Config:
    period: Optional[_PeriodProvider] = None
    history: Any = None


@pytest.fixture
def config() -> Any:
    """给内置 replay 行情源挂上假的历史提供方, 用后还原."""
    cfg = _Config(period=_PeriodProvider())
    original = get_broker_builder("replay")
    assert original is not None

    def _build(
        feed: Any, symbols: Sequence[str], use_aggregator: bool, **kwargs: Any
    ) -> GatewayBundle:
        bundle = original(feed, symbols, use_aggregator, **kwargs)
        bundle.period_history_provider = cfg.period
        bundle.history_provider = cfg.history
        return bundle

    register_broker("replay", _build)
    try:
        yield cfg
    finally:
        register_broker("replay", original)


def _run(
    strategy: Any,
    *,
    bars: Optional[List[Bar]] = None,
    freq: str = "1min",
    **kwargs: Any,
) -> Any:
    run_live(
        strategy_cls=strategy,
        instruments=[_instrument()],
        broker="replay",
        trading_mode="paper",
        gateway_options={
            "bars": _live_minutes() if bars is None else bars,
            "freq": freq,
        },
        cash=1_000_000.0,
        show_progress=False,
        duration="60s",
        **kwargs,
    )
    return strategy


def _valid(values: Any) -> List[float]:
    return [float(v) for v in values if not np.isnan(v)]


def _sma3() -> Any:
    return aq.SMA(3)


class _Windows(Strategy):
    """订阅日线、月线窗口, 首个 on_bar 里记下窗口历史、在形成的月线与指标值."""

    freqs: Tuple[str, ...] = ("1d", "1mon")

    def __init__(self) -> None:
        super().__init__()
        for freq in self.freqs:
            self.subscribe_bars(freq)
        if "1d" in self.freqs:
            self.sma_d = self.I(factory=_sma3, name="sma_d", freq="1d")
        self.first: Dict[str, Any] = {}
        self.base_seen = 0
        self.window_calls: List[Tuple[str, float]] = []

    def _snapshot(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for freq in self.freqs:
            # 刻意不调 set_history_depth: 预热会把保留长度抬起来; 没预热时取不到历史
            try:
                out[freq] = _valid(self.get_history(60, field="close", freq=freq))
            except RuntimeError:
                out[freq] = []
        if "1mon" in self.freqs:
            out["month"] = self.current_window(freq="1mon")
        if "1d" in self.freqs:
            out["sma_d"] = self.sma_d[0]
        return out

    def on_bar(self, bar: Bar) -> None:
        self.base_seen += 1
        if not self.first:
            self.first = self._snapshot()

    def on_window_bar(self, bar: Bar) -> None:
        self.window_calls.append((str(bar.freq), float(bar.close)))


class _Weekly(_Windows):
    freqs = ("1w",)


class _Hourly(_Windows):
    freqs = ("1h",)


def _warnings(caplog: pytest.LogCaptureFixture) -> List[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING
    ]


# --- 自动预热 ---------------------------------------------------------------


def test_auto_window_preload_fills_window_history_and_indicators(
    config: _Config,
) -> None:
    """订阅了日线、月线窗口: 启动时自动拉日线, 首根实盘 bar 就有窗口历史与指标."""
    strategy = _run(_Windows())

    assert config.period is not None
    # 最粗的是月线: max(30, 1.5 × 3) × 23 = 690 根日线
    assert config.period.calls == [([SYM], "1d", 690)]
    first = strategy.first
    assert first["1d"] == [100.0 + i for i in range(39)]
    assert first["1mon"] == [122.0], "7 月已闭合; 8 月还在形成"
    assert first["sma_d"] == pytest.approx((136.0 + 137.0 + 138.0) / 3)
    month = first["month"]
    assert month is not None
    assert float(month.open) == pytest.approx(123.0 - 0.2), "8 月从预热日线起算"
    assert float(month.close) == pytest.approx(20.0), "实盘 bar 接着并入"
    assert strategy.base_seen == 5
    # 预热不触发窗口回调; 这两次是会话收尾时强制闭合在形成的窗口
    assert strategy.window_calls == [("1d", 24.0), ("1mon", 24.0)]


@pytest.mark.parametrize(
    ("strategy_cls", "expected"), [(_Weekly, 150), (_Windows, 690)]
)
def test_auto_window_preload_count_follows_coarsest_freq(
    config: _Config, strategy_cls: Any, expected: int
) -> None:
    """根数 = max(30, 1.5 × 指标周期) × 最粗订阅周期折合的交易日数."""
    _run(strategy_cls())

    assert config.period is not None
    assert config.period.calls == [([SYM], "1d", expected)]


def test_preload_bars_zero_disables_window_preload(config: _Config) -> None:
    """preload_bars=0 连同窗口的自动预热一起关闭."""
    strategy = _run(_Windows(), preload_bars=0)

    assert config.period is not None
    assert config.period.calls == []
    assert strategy.first["1d"] == []


def test_no_seedable_subscription_skips_provider(config: _Config) -> None:
    """只订阅日内窗口: 日线推不出小时线, 不拉日线."""
    strategy = _run(_Hourly())

    assert config.period is not None
    assert config.period.calls == []
    assert strategy.base_seen == 5


def test_provider_failure_only_warns(
    config: _Config, caplog: pytest.LogCaptureFixture
) -> None:
    """提供方报错: 告警后照常启动, 窗口从实盘 bar 开始攒."""
    assert config.period is not None
    config.period.script[0] = RuntimeError("行情服务不可用")
    with caplog.at_level(logging.WARNING):
        strategy = _run(_Windows())

    assert strategy.base_seen == 5
    assert strategy.first["1d"] == []
    assert any(
        "period_history_provider 拉取日线失败" in text and "行情服务不可用" in text
        for text in _warnings(caplog)
    )


# --- 与基础历史预热衔接 -------------------------------------------------------


@pytest.mark.parametrize(
    ("clocks", "expected_last"),
    [
        # 基础历史走完了 08-24: 这一天以日线为准(138), 不用两三根分钟线攒
        (["14:58", "14:59", "15:00"], 138.0),
        # 基础历史没走到 08-24 收盘: 这一天的日线不采用, 由基础 bar 攒(收盘 51)
        (["14:58", "14:59"], 51.0),
    ],
)
def test_first_base_day_uses_daily_bar_only_when_base_covers_it(
    config: _Config, clocks: List[str], expected_last: float
) -> None:
    """基础历史从盘中开始时, 第一天的日线取自预热日线."""
    base = _minutes("2026-08-24", clocks, 50.0)
    config.history = lambda symbols, count: list(base)
    strategy = _run(_Windows())

    days = strategy.first["1d"]
    assert days[-3:] == [136.0, 137.0, expected_last]
    assert len(days) == 39
    assert strategy.first["1mon"] == [122.0]


# --- 显式 window_preload -----------------------------------------------------


def test_explicit_window_preload_takes_precedence(config: _Config) -> None:
    """给了 window_preload 就用它, 不再问提供方."""
    index = pd.DatetimeIndex(DAYS[:30])
    close = np.array([200.0 + i for i in range(30)])
    frame = pd.DataFrame(
        {
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": 1000.0,
        },
        index=index,
    )
    strategy = _run(_Windows(), window_preload={"1d": {SYM: frame}})

    assert config.period is not None
    assert config.period.calls == []
    assert strategy.first["1d"][:30] == [200.0 + i for i in range(30)]
    assert strategy.first["1mon"] == [222.0]


def test_window_preload_rejects_other_freq(config: _Config) -> None:
    """键只能是 1d."""
    with pytest.raises(ValueError, match="只支持用日线预热"):
        _run(_Windows(), window_preload={"1w": _daily()})


# --- 会话中替换历史 -----------------------------------------------------------


class _Replacer(_Windows):
    """第二根实盘 bar 上整体替换基础历史, 随后记下窗口历史."""

    def __init__(self) -> None:
        super().__init__()
        self.after: Dict[str, Any] = {}

    def on_bar(self, bar: Bar) -> None:
        super().on_bar(bar)
        if self.base_seen == 2:
            self.replace_history(_minutes("2026-08-25", ["09:31", "09:32"], 70.0))
            self.after = self._snapshot()


def test_replace_history_keeps_seeded_window_history(config: _Config) -> None:
    """替换基础历史后, 预热出来的日线、月线窗口历史与指标仍在."""
    strategy = _run(_Replacer())

    after = strategy.after
    assert after["1d"] == [100.0 + i for i in range(39)]
    assert after["1mon"] == [122.0]
    assert after["sma_d"] == pytest.approx(137.0)
    month = after["month"]
    assert month is not None
    assert float(month.open) == pytest.approx(123.0 - 0.2)
    assert float(month.close) == pytest.approx(71.0), "新基础 bar 接着并入 8 月"


# --- 开盘前自动刷新 -----------------------------------------------------------


class _WeeklyDaily(Strategy):
    """基础数据是日线, 订阅周线; 记下每天盘前读到的周线历史."""

    def __init__(self) -> None:
        super().__init__()
        self.subscribe_bars("1w")
        self.set_history_depth(50)
        self.pre_open: Dict[str, List[float]] = {}

    def on_pre_open(self, event: Dict[str, Any]) -> None:
        self.pre_open[str(event["trading_date"])] = _valid(
            self.get_history(2, SYM, field="close", freq="1w")
        )

    def on_bar(self, bar: Bar) -> None:
        return None


def _refresh_setup(config: _Config) -> List[Bar]:
    """启动预加载 08-20、08-21、08-24 三根日线; 08-27 盘前拿到整段减半的新口径."""
    live = [
        _bar("2026-08-25 15:00", 139.0),
        _bar("2026-08-26 15:00", 140.0),
        _bar("2026-08-27 15:00", 70.5),
    ]
    old = _daily()[-3:]
    calls: List[int] = []

    def history(symbols: Sequence[str], count: int) -> List[Bar]:
        calls.append(count)
        index = len(calls) - 1
        if index == 0:
            return list(old)
        if index == 1:
            return list(old)
        if index == 2:
            return list(old) + live[:1]
        halved = _daily(scale=0.5)[-3:]
        return halved + [
            _bar("2026-08-25 15:00", 69.5),
            _bar("2026-08-26 15:00", 70.0),
        ]

    config.history = history
    return live


def test_history_refresh_refetches_daily_bars_for_windows(config: _Config) -> None:
    """除权后自动刷新: 日线一并重拉, 新数据之前的周线也换成新口径."""
    live = _refresh_setup(config)
    assert config.period is not None
    refetched = _daily(scale=0.5) + [
        _bar("2026-08-25 15:00", 69.5),
        _bar("2026-08-26 15:00", 70.0),
    ]
    config.period.script[1] = refetched
    strategy = _run(_WeeklyDaily(), bars=live, freq="1d", history_refresh="pre_open")

    assert config.period.calls == [([SYM], "1d", 150), ([SYM], "1d", 150)]
    # 08-14 是第 32 个交易日(收盘 132), 08-21 是第 37 个(收盘 137)
    assert strategy.pre_open["2026-08-26"] == [132.0, 137.0]
    assert strategy.pre_open["2026-08-27"] == [66.0, 68.5]


def test_history_refresh_falls_back_to_kept_daily_bars(
    config: _Config, caplog: pytest.LogCaptureFixture
) -> None:
    """重拉日线失败: 用会话里留着的日线重建并告警, 新数据覆盖的那周照常换口径."""
    live = _refresh_setup(config)
    assert config.period is not None
    config.period.script[1] = RuntimeError("超出额度")
    with caplog.at_level(logging.WARNING):
        strategy = _run(
            _WeeklyDaily(), bars=live, freq="1d", history_refresh="pre_open"
        )

    # 08-17～08-19 仍是旧口径的日线, 08-20 起是新基础数据: 周线收盘取 08-21 的新口径
    assert strategy.pre_open["2026-08-27"] == [132.0, 68.5]
    assert any(
        "重拉日线未成功" in text and "超出额度" in text for text in _warnings(caplog)
    )


# --- 行情与交易分开指定 --------------------------------------------------------


def test_split_brokers_keep_market_side_period_history_provider(
    config: _Config,
) -> None:
    """行情/交易分开指定时 period_history_provider 随行情侧 bundle 保留."""

    def _trader_only(
        feed: Any, symbols: Sequence[str], use_aggregator: bool, **kwargs: Any
    ) -> GatewayBundle:
        _ = (feed, symbols, use_aggregator, kwargs)
        return GatewayBundle(metadata={"broker": _TRADER_ONLY})

    register_broker(_TRADER_ONLY, _trader_only)
    try:
        bundle = create_gateway_bundle(
            market_broker="replay",
            trader_broker=_TRADER_ONLY,
            feed=DataFeed.create_live(),  # type: ignore[attr-defined]
            symbols=[SYM],
            bars=_live_minutes(),
        )
    finally:
        unregister_broker(_TRADER_ONLY)

    assert bundle.period_history_provider is config.period
