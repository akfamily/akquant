"""run_live(history_refresh="pre_open"): 每个交易日开盘前自动重拉历史, 有差异才替换.

全部走真实实盘路径(``broker="replay"`` + ``trading_mode="paper"``): 把内置的 replay
行情源临时包一层, 往它的 bundle 上挂假的 ``history_provider``(用后还原)。行情是
日线: 启动时预加载 2023-12-27～12-29 三根, 之后从 2024-01-02 起逐日回放。旧口径
第 ``i`` 个交易日(从 12-27 数起)收盘 ``7 + i``; 除权后的新口径整段减半。指标期望值
一律用 numpy 独立算出。

``history_provider`` 第 0 次调用是启动时的预加载, 之后每个交易日的盘前各一次(回放
的第一个交易日也有盘前时点)。
"""

import _thread
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import akquant as aq
import numpy as np
import pandas as pd
import pytest
from akquant import AssetType, Instrument, Strategy, run_live
from akquant.akquant import Bar
from akquant.gateway import GatewayBundle
from akquant.gateway.registry import get_broker_builder, register_broker
from akquant.indicator_stream import to_indicator_messages
from akquant.live._runner import LiveRunner
from akquant.strategy_framework_hooks import configure_engine_lifecycle_dispatch
from akquant.strategy_history_refresh import (
    CHANGED,
    NO_OVERLAP,
    SAME,
    compare_history,
    compare_history_detail,
)

SYM = "600000.SH"
OTHER = "000001.SZ"
_WALL_CLOCK_BROKER = "wall_clock_hr_test"

PRELOAD_DAYS = ["2023-12-27", "2023-12-28", "2023-12-29"]
LIVE_DAYS = [
    "2024-01-02",
    "2024-01-03",
    "2024-01-04",
    "2024-01-05",
    "2024-01-08",
    "2024-01-09",
]
ALL_DAYS = PRELOAD_DAYS + LIVE_DAYS
_BASE_CLOSE = {SYM: 7.0, OTHER: 50.0}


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


def _stamp(day: str, clock: str = "15:00") -> int:
    return int(pd.Timestamp(f"{day} {clock}", tz="Asia/Shanghai").value)


def _bar(
    day: str,
    close: float,
    symbol: str = SYM,
    *,
    volume: float = 1000.0,
    clock: str = "15:00",
) -> Bar:
    return Bar(
        timestamp=_stamp(day, clock),
        open=close - 0.2,
        high=close + 0.5,
        low=close - 0.5,
        close=close,
        volume=volume,
        symbol=symbol,
    )


def _close(index: int, symbol: str = SYM, scale: float = 1.0) -> float:
    """第 index 个交易日(从 12-27 数起)的收盘价."""
    return (_BASE_CLOSE[symbol] + index) * scale


def _history(
    upto: int, symbol: str = SYM, scale: float = 1.0, **bar_kwargs: Any
) -> List[Bar]:
    """前 upto 个交易日的历史; scale=0.5 即除权后的新口径."""
    return [
        _bar(ALL_DAYS[i], _close(i, symbol, scale), symbol, **bar_kwargs)
        for i in range(upto)
    ]


def _live(days: int, symbols: Sequence[str] = (SYM,)) -> List[Bar]:
    """从 01-02 起 days 个交易日的实盘 bar(旧口径), 同一天按 symbols 的顺序."""
    return [
        _bar(ALL_DAYS[3 + i], _close(3 + i, symbol), symbol)
        for i in range(days)
        for symbol in symbols
    ]


@dataclass
class _Provider:
    """按调用序号出数的假 history_provider.

    ``script[k]`` 是第 k 次调用的应答: 列表原样返回, 异常抛出, 可调用对象的返回值
    再按前两条处理; 没写的那次返回"与内存一致"的历史(旧口径, 到上一个交易日)。
    """

    script: Dict[int, Any] = field(default_factory=dict)
    calls: List[Tuple[List[str], int]] = field(default_factory=list)

    def __call__(self, symbols: Sequence[str], count: int) -> Any:
        index = len(self.calls)
        self.calls.append((list(symbols), count))
        answer = self.script.get(index, _MISSING)
        if answer is _MISSING:
            upto = 3 + max(index - 1, 0)
            return [bar for symbol in symbols for bar in _history(upto, symbol)]
        if callable(answer):
            answer = answer()
        if isinstance(answer, BaseException):
            raise answer
        return answer


_MISSING = object()


@pytest.fixture
def provider() -> Any:
    """给内置 replay 行情源挂上假 provider; 另注册一个不叫 replay 的同款行情源.

    后者不被当作回放: 交易日生命周期按墙钟排程(真实实盘的口径)。
    """
    fake = _Provider()
    original = get_broker_builder("replay")
    assert original is not None

    def _build(
        feed: Any, symbols: Sequence[str], use_aggregator: bool, **kwargs: Any
    ) -> GatewayBundle:
        bundle = original(feed, symbols, use_aggregator, **kwargs)
        bundle.history_provider = fake
        return bundle

    register_broker("replay", _build)
    register_broker(_WALL_CLOCK_BROKER, _build)
    try:
        yield fake
    finally:
        register_broker("replay", original)
        from akquant.gateway.registry import unregister_broker

        unregister_broker(_WALL_CLOCK_BROKER)


def _run(
    strategy: Any,
    *,
    bars: Optional[List[Bar]] = None,
    days: int = 4,
    symbols: Sequence[str] = (SYM,),
    broker: str = "replay",
    gateway_options: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> Any:
    kwargs.setdefault("history_refresh", "pre_open")
    run_live(
        strategy_cls=strategy,
        instruments=[_instrument(symbol) for symbol in symbols],
        broker=broker,
        trading_mode="paper",
        gateway_options=gateway_options
        or {
            "bars": _live(days, symbols) if bars is None else bars,
            "freq": "1d",
        },
        cash=1_000_000.0,
        show_progress=False,
        duration="60s",
        **kwargs,
    )
    return strategy


def _sma_factory() -> Any:
    return aq.SMA(3)


def _day(bar: Bar) -> str:
    stamp = pd.Timestamp(int(bar.timestamp), unit="ns", tz="UTC")
    return str(stamp.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d"))


class _Probe(Strategy):
    """SMA(3) 画图; 记下每天 on_pre_open 与 on_bar 里读到的历史与指标值."""

    def __init__(self) -> None:
        super().__init__()
        self.set_history_depth(50)
        self.pre_open: Dict[str, Any] = {}
        self.values: Dict[Tuple[str, str], Any] = {}
        self.instances: Dict[Tuple[str, str], Any] = {}
        self.bars = 0

    def on_start(self) -> None:
        self.sma = self.I(factory=_sma_factory, name="sma3", plot=True)

    def on_pre_open(self, event: Dict[str, Any]) -> None:
        self.pre_open[str(event["trading_date"])] = (
            list(self.get_history(3, SYM)),
            self.sma.of(SYM)[0],
        )

    def on_bar(self, bar: Bar) -> None:
        self.bars += 1
        key = (_day(bar), str(bar.symbol))
        self.values[key] = self.sma[0]
        registration = self._get_incremental_registration("sma3")
        self.instances[key] = registration.instances.get(str(bar.symbol))


class _Both(_Probe):
    """另记下每天盘前与每根 bar 上副标的的历史读数."""

    def on_pre_open(self, event: Dict[str, Any]) -> None:
        super().on_pre_open(event)
        self.pre_open[f"{event['trading_date']}:other"] = list(
            self.get_history(3, OTHER)
        )

    def on_bar(self, bar: Bar) -> None:
        super().on_bar(bar)
        if bar.symbol == OTHER:
            self.pre_open[f"{_day(bar)}:other_bar"] = list(self.get_history(4, OTHER))


def _resets(events: List[Any]) -> List[Dict[str, Any]]:
    return [m for m in to_indicator_messages(events) if m["type"] == "reset"]


def _warnings(caplog: pytest.LogCaptureFixture) -> List[str]:
    """自动刷新记的 WARNING; 顺带断言没有 ERROR(那是"刷新时出错"的兜底日志)."""
    errors = [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.ERROR and "自动刷新历史" in record.getMessage()
    ]
    assert errors == []
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "自动刷新历史" in record.getMessage()
    ]


def _daily_infos(caplog: pytest.LogCaptureFixture) -> List[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.INFO
        and record.getMessage().startswith("自动刷新历史")
    ]


#: 01-05 盘前(第 4 次调用)拿到的除权后新口径: 12-27～01-04 六根, 整段减半
def _readjusted() -> List[Bar]:
    return _history(6, scale=0.5)


#: 与之衔接的四根实盘 bar: 前三天旧口径, 01-05 已是新口径(13 → 6.5)
def _live_with_ex_dividend() -> List[Bar]:
    return _live(3) + [_bar("2024-01-05", 6.5)]


# --- A1 / A2: 开关 ---------------------------------------------------------


@pytest.mark.parametrize("bad", ["daily", "PRE_OPEN", True, 1, ""])
def test_invalid_value_raises_at_the_entry(bad: Any) -> None:
    """A1: 取值只能是 None、"off"、"pre_open"; 其余在入口抛 ValueError."""
    with pytest.raises(ValueError, match="history_refresh"):
        LiveRunner(
            strategy_cls=_Probe,
            instruments=[_instrument(SYM)],
            broker="replay",
            history_refresh=bad,
        )
    with pytest.raises(ValueError, match="history_refresh"):
        run_live(
            strategy_cls=_Probe,
            instruments=[_instrument(SYM)],
            broker="replay",
            trading_mode="paper",
            gateway_options={"bars": _live(1), "freq": "1d"},
            history_refresh=bad,
        )


@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf"), "20", True, None])
def test_invalid_timeout_raises_at_the_entry(bad: Any) -> None:
    """history_refresh_timeout 须为有限的正数; 其余在入口抛 ValueError."""
    with pytest.raises(ValueError, match="history_refresh_timeout"):
        LiveRunner(
            strategy_cls=_Probe,
            instruments=[_instrument(SYM)],
            broker="replay",
            history_refresh="pre_open",
            history_refresh_timeout=bad,
        )
    with pytest.raises(ValueError, match="history_refresh_timeout"):
        run_live(
            strategy_cls=_Probe,
            instruments=[_instrument(SYM)],
            broker="replay",
            trading_mode="paper",
            gateway_options={"bars": _live(1), "freq": "1d"},
            history_refresh_timeout=bad,
        )


def test_timeout_defaults_to_twenty_seconds_and_accepts_integers() -> None:
    """不传时总时限是 20 秒; 整数与浮点数都接受, 统一成 float."""
    common: Dict[str, Any] = dict(
        strategy_cls=_Probe, instruments=[_instrument(SYM)], broker="replay"
    )
    assert LiveRunner(**common).history_refresh_timeout == 20.0
    runner = LiveRunner(**common, history_refresh_timeout=60)
    assert runner.history_refresh_timeout == 60.0
    assert isinstance(runner.history_refresh_timeout, float)


def _point_digest(events: List[Any]) -> List[Any]:
    digest: List[Any] = []
    for message in to_indicator_messages(events):
        if message["type"] == "point":
            point = message["indicator"]
            digest.append((point["timestamp"], point["value"], point["phase"]))
        else:
            digest.append(message["type"])
    return digest


def test_default_and_off_never_call_the_provider_at_pre_open(
    provider: _Provider,
) -> None:
    """A1: 不传、None、"off" 三者逐项相同, 盘前不调 provider(只有启动时预加载那次)."""
    outcomes = []
    for kwargs in ({}, {"history_refresh": None}, {"history_refresh": "off"}):
        provider.calls.clear()
        provider.script = {4: _readjusted()}  # 开着的话 01-05 盘前会被替换
        events: List[Any] = []
        strategy = _Probe()
        if not kwargs:
            # 不传该参数: 绕过 _run 的缺省值
            run_live(
                strategy_cls=strategy,
                instruments=[_instrument(SYM)],
                broker="replay",
                trading_mode="paper",
                gateway_options={"bars": _live_with_ex_dividend(), "freq": "1d"},
                cash=1_000_000.0,
                show_progress=False,
                duration="60s",
                on_event=events.append,
            )
        else:
            _run(
                strategy,
                bars=_live_with_ex_dividend(),
                on_event=events.append,
                **kwargs,
            )
        assert provider.calls == [([SYM], 500)]
        assert _resets(events) == []
        outcomes.append((strategy.pre_open, strategy.values, _point_digest(events)))
    assert outcomes[0] == outcomes[1] == outcomes[2]
    pre_open, values, _ = outcomes[0]
    assert pre_open["2024-01-05"][0] == [10.0, 11.0, 12.0]
    assert values[("2024-01-05", SYM)] == pytest.approx(np.mean([11.0, 12.0, 6.5]))


def test_enabled_without_provider_warns_once_and_runs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A2: 开启但行情源没有 history_provider: 启动时一条 WARNING, 会话照常."""
    with caplog.at_level(logging.WARNING):
        strategy = _run(_NoHooks())
    assert strategy.bars == 4
    warned = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
        and "history_refresh" in record.getMessage()
    ]
    assert len(warned) == 1, warned
    assert "history_provider" in warned[0]


# --- A5 / A8 / A10 / A12 / A13: 跨交易日 ------------------------------------


def test_readjusted_history_is_applied_before_on_pre_open(
    provider: _Provider, caplog: pytest.LogCaptureFixture
) -> None:
    """A5/A13: 除权日盘前换成新口径, 用户的 on_pre_open 读到的已是新值."""
    provider.script = {4: _readjusted()}
    events: List[Any] = []
    with caplog.at_level(logging.INFO):
        strategy = _run(_Probe(), bars=_live_with_ex_dividend(), on_event=events.append)

    # A8: 每个交易日盘前一次, 根数取内存里当前的历史根数
    assert provider.calls == [
        ([SYM], 500),
        ([SYM], 3),
        ([SYM], 4),
        ([SYM], 5),
        ([SYM], 6),
    ]
    new = [_close(i, scale=0.5) for i in range(6)]  # 3.5 … 6.0
    # 替换前一天的盘前: 还是旧口径
    assert strategy.pre_open["2024-01-04"] == (
        [9.0, 10.0, 11.0],
        pytest.approx(np.mean([9.0, 10.0, 11.0])),
    )
    assert strategy.pre_open["2024-01-05"] == (
        new[-3:],
        pytest.approx(np.mean(new[-3:])),
    )
    assert strategy.values[("2024-01-04", SYM)] == pytest.approx(
        np.mean([10.0, 11.0, 12.0])
    )
    # 新历史 + 之后的实盘 bar
    assert strategy.values[("2024-01-05", SYM)] == pytest.approx(
        np.mean(new[-2:] + [6.5])
    )
    assert strategy.bars == 4

    # A13: 与手动替换同一条路径, 只是重建标记的原因不同
    resets = _resets(events)
    assert len(resets) == 1
    assert resets[0]["symbol"] == SYM
    assert resets[0]["reason"] == "history_refresh"
    assert resets[0]["series_keys"] == ["sma3"]
    assert strategy._symbol_bar_counts[SYM] == 6 + 1

    # A12: 每个交易日一条 INFO
    infos = _daily_infos(caplog)
    assert len(infos) == 4, infos
    assert all("比对 1 个标的" in info for info in infos)
    assert all("一致" in info for info in infos[:3])
    assert "2024-01-05" in infos[3] and f"{SYM} 6 根" in infos[3]
    # 判定依据: 重叠行数、有差异的行数、最大相对差、首个差异行的时间与字段
    assert "重叠 6 行" in infos[3] and "6 行有差异" in infos[3]
    assert "最大相对差 5.38e-01" in infos[3]  # 12-27 的最低价 6.5 → 3.0
    assert "首个差异 2023-12-27 15:00:00 的 open" in infos[3]
    # 拉取的规模与耗时(判断总时限的余量用)
    for index, info in enumerate(infos):
        assert re.search(
            rf"请求 1 个标的, 每标的 {3 + index} 根, 耗时 \d+\.\d 秒", info
        ), info
    assert "一致" not in infos[3]
    assert _warnings(caplog) == []


def test_consistent_history_changes_nothing(provider: _Provider) -> None:
    """A10: 重拉的历史与内存一致: 不替换、不发重建标记、指标对象还是原来那个."""
    events: List[Any] = []
    strategy = _run(_Probe(), on_event=events.append)
    assert len(provider.calls) == 5
    assert _resets(events) == []
    first = strategy.instances[("2024-01-02", SYM)]
    assert first is not None
    assert all(instance is first for instance in strategy.instances.values())
    assert strategy.values[("2024-01-05", SYM)] == pytest.approx(
        np.mean([11.0, 12.0, 13.0])
    )
    assert strategy._symbol_bar_counts[SYM] == 3 + 4


def _nudged(field_name: str, factor: float) -> List[Bar]:
    """与内存一致的历史(到 01-04), 只把 12-28 那根的一个字段乘上 factor."""
    bars = _history(6)
    target = bars[1]
    prices = {
        name: float(getattr(target, name))
        for name in ("open", "high", "low", "close", "volume")
    }
    prices[field_name] *= factor
    bars[1] = Bar(
        timestamp=int(target.timestamp),
        open=prices["open"],
        high=prices["high"],
        low=prices["low"],
        close=prices["close"],
        volume=prices["volume"],
        symbol=SYM,
    )
    return bars


@pytest.mark.parametrize(
    ("field_name", "factor", "replaced"),
    [
        ("low", 1.0 + 0.9e-4, False),
        ("low", 1.0 + 1.1e-4, True),
        ("open", 1.0 - 1.1e-4, True),
        ("high", 1.0 + 1.1e-4, True),
        ("close", 1.0 - 0.9e-4, False),
        ("volume", 2.0, False),
    ],
)
def test_only_price_differences_beyond_tolerance_trigger_replacement(
    provider: _Provider, field_name: str, factor: float, replaced: bool
) -> None:
    """A9: 任一价格相对差超过 1e-4 才算口径已变; 成交量不参与比对."""
    provider.script = {4: lambda: _nudged(field_name, factor)}
    events: List[Any] = []
    _run(_Probe(), on_event=events.append)
    assert len(_resets(events)) == (1 if replaced else 0)


# --- A9 / A10: 多标的 ------------------------------------------------------


def test_only_the_changed_symbol_is_replaced(provider: _Provider) -> None:
    """A10: 两个标的只有一个口径变了: 只替换它, 另一个的历史与指标对象不动."""
    # 副标的的新数据与内存只差在容差之内(判定一致): 它若也被交给引擎, 历史读数会变
    provider.script = {
        4: _history(6, scale=0.5) + _history(6, OTHER, scale=1.0 + 5e-5),
    }
    events: List[Any] = []
    strategy = _run(_Both(), symbols=(SYM, OTHER), on_event=events.append)
    assert provider.calls[0] == ([SYM, OTHER], 500)
    assert provider.calls[4] == ([SYM, OTHER], 6)
    assert [reset["symbol"] for reset in _resets(events)] == [SYM]
    assert strategy.pre_open["2024-01-05"][0] == [5.0, 5.5, 6.0]
    assert strategy.pre_open["2024-01-05:other"] == [53.0, 54.0, 55.0]
    assert (
        strategy.instances[("2024-01-05", OTHER)]
        is strategy.instances[("2024-01-02", OTHER)]
    )
    assert (
        strategy.instances[("2024-01-05", SYM)]
        is not strategy.instances[("2024-01-04", SYM)]
    )
    assert strategy.values[("2024-01-05", OTHER)] == pytest.approx(
        np.mean([54.0, 55.0, 56.0])
    )
    assert strategy._symbol_bar_counts[OTHER] == 3 + 4
    assert strategy.pre_open["2024-01-05:other_bar"] == [53.0, 54.0, 55.0, 56.0]


def test_symbol_without_overlapping_rows_is_left_alone(
    provider: _Provider, caplog: pytest.LogCaptureFixture
) -> None:
    """A9: 新数据与内存历史没有时间戳重叠的标的不判定、不替换, INFO 里点名."""
    # 副标的的新数据价格全变了, 但时间戳都落在 14:00, 与内存里 15:00 的行对不上
    provider.script = {
        4: _history(6) + _history(6, OTHER, scale=0.5, clock="14:00"),
    }
    events: List[Any] = []
    with caplog.at_level(logging.INFO):
        strategy = _run(_Both(), symbols=(SYM, OTHER), on_event=events.append)
    assert _resets(events) == []
    # 没比对上的标的: 历史读数仍是旧值(没有被悄悄交给引擎)
    assert strategy.pre_open["2024-01-05:other"] == [53.0, 54.0, 55.0]
    assert strategy.pre_open["2024-01-05:other_bar"] == [53.0, 54.0, 55.0, 56.0]
    assert strategy.values[("2024-01-05", OTHER)] == pytest.approx(
        np.mean([54.0, 55.0, 56.0])
    )
    info = _daily_infos(caplog)[3]
    assert "比对 1 个标的" in info
    assert OTHER in info and "没有相同时间戳" in info
    assert "没有返回" not in info
    assert _warnings(caplog) == []


# --- A6: 不依赖用户是否重写生命周期钩子 --------------------------------------


class _NoHooks(Strategy):
    """没有重写任何生命周期钩子: 只在 on_start 里声明指标."""

    def __init__(self) -> None:
        super().__init__()
        self.values: Dict[str, Any] = {}
        self.bars = 0

    def on_start(self) -> None:
        self.sma = self.I(factory=_sma_factory, name="sma3")

    def on_bar(self, bar: Bar) -> None:
        self.bars += 1
        self.values[_day(bar)] = self.sma[0]


class _Script(aq.Indicator):
    """指标脚本: 由框架实例化, 取值记在类上."""

    values: Dict[str, Any] = {}

    def on_start(self) -> None:
        self.sma = self.I(factory=_sma_factory, name="sma3")

    def on_bar(self, bar: Bar) -> None:
        type(self).values[_day(bar)] = self.sma[0]


class _Idle(Strategy):
    def on_bar(self, bar: Bar) -> None:
        pass


_AFTER_REFRESH = pytest.approx(np.mean([5.5, 6.0, 6.5]))


def test_strategy_without_lifecycle_hooks_is_refreshed_once_a_day(
    provider: _Provider,
) -> None:
    """A6: 没重写任何生命周期钩子的策略同样在盘前刷新, 每个交易日一次."""
    provider.script = {4: _readjusted()}
    strategy = _run(_NoHooks(), bars=_live_with_ex_dividend())
    assert len(provider.calls) == 1 + 4
    assert strategy.values["2024-01-04"] == pytest.approx(np.mean([10.0, 11.0, 12.0]))
    assert strategy.values["2024-01-05"] == _AFTER_REFRESH


def test_indicator_script_session_is_refreshed_once_a_day(
    provider: _Provider,
) -> None:
    """A6: 只有指标脚本的会话(主策略什么都不做)同样触发."""
    provider.script = {4: _readjusted()}
    _Script.values = {}
    events: List[Any] = []
    _run(
        _Idle(),
        bars=_live_with_ex_dividend(),
        indicators=[_Script],
        on_event=events.append,
    )
    assert len(provider.calls) == 1 + 4
    assert _Script.values["2024-01-05"] == _AFTER_REFRESH
    assert [reset["reason"] for reset in _resets(events)] == ["history_refresh"]


def test_multi_slot_session_refreshes_once_before_every_on_pre_open(
    provider: _Provider,
) -> None:
    """A5/A6: 多槽位: 只刷新一次, 且先于每个实例的 on_pre_open."""
    provider.script = {4: _readjusted()}
    events: List[Any] = []
    main, slot = _Probe(), _Probe()
    _run(
        main,
        bars=_live_with_ex_dividend(),
        strategies_by_slot={"slot": slot},
        on_event=events.append,
    )
    assert len(provider.calls) == 1 + 4
    assert len(_resets(events)) == 1
    for member in (main, slot):
        assert member.pre_open["2024-01-05"] == (
            [5.0, 5.5, 6.0],
            pytest.approx(np.mean([5.0, 5.5, 6.0])),
        )
        assert member.values[("2024-01-05", SYM)] == _AFTER_REFRESH


def test_pre_open_dispatch_is_forced_only_when_asked() -> None:
    """A6 的挂载点: 开启时盘前事件无条件派发; 缺省与此前相同(没人重写就不派发)."""

    class _Engine:
        flags: Tuple[bool, ...] = ()

        def set_lifecycle_hooks_dispatch(self, *flags: bool) -> None:
            self.flags = flags

    engine = _Engine()
    configure_engine_lifecycle_dispatch(engine, [_NoHooks()])
    assert engine.flags == (False, False, False)
    configure_engine_lifecycle_dispatch(engine, [_NoHooks()], force_pre_open=True)
    assert engine.flags == (True, False, False)
    configure_engine_lifecycle_dispatch(engine, [_Probe()])
    assert engine.flags == (True, False, False)


# --- A7: 盘中启动 ----------------------------------------------------------


def test_session_started_after_pre_open_does_not_refresh_that_day(
    provider: _Provider,
) -> None:
    """A7: 生命周期按墙钟排程的会话, 启动后当天不补做刷新(只有启动时的预加载).

    这里只是守卫: 短测试里墙钟排程的盘前事件本来就到不了。真正保证"当天已过的
    盘前不排、改排下一交易日"的是引擎的排程规则, 由 Rust 单测
    ``live_session_start_schedules_today_or_next_trading_day``
    (``src/engine/core.rs``)覆盖。
    """
    provider.script = {1: _readjusted()}  # 若启动后补做, 这一次会被用掉
    events: List[Any] = []
    strategy = _run(_Probe(), broker=_WALL_CLOCK_BROKER, on_event=events.append)
    assert strategy.bars == 4
    assert provider.calls == [([SYM], 500)]
    assert _resets(events) == []


# --- A11: provider 失败 ----------------------------------------------------


def _unknown_symbol_bars() -> List[Bar]:
    return [_bar(day, 1.0, "999999.SH") for day in PRELOAD_DAYS]


def _frame_without_prices() -> Any:
    return pd.DataFrame({"symbol": [SYM], "volume": [1.0]})


@pytest.mark.parametrize(
    "unusable",
    [_unknown_symbol_bars, _frame_without_prices, lambda: 42, lambda: ["x", "y"]],
    ids=["unknown_symbols", "frame_without_prices", "not_iterable", "not_bars"],
)
def test_provider_failures_warn_and_the_next_day_tries_again(
    provider: _Provider,
    caplog: pytest.LogCaptureFixture,
    unusable: Callable[[], Any],
) -> None:
    """A11: 抛异常、返回空、数据无法使用: WARNING, 会话继续, 下一个交易日再试."""
    new = [_close(i, scale=0.5) for i in range(8)]  # 12-27 … 01-08
    provider.script = {
        2: ConnectionError("history down"),  # 01-03 盘前
        3: [],  # 01-04 盘前
        4: unusable,  # 01-05 盘前
        5: _history(7, scale=0.5),  # 01-08 盘前: 成功, 新口径
        6: _history(7, scale=0.5) + [_bar("2024-01-08", new[7])],
    }
    live = _live(4) + [_bar("2024-01-08", new[7]), _bar("2024-01-09", 7.5)]
    events: List[Any] = []
    with caplog.at_level(logging.INFO):
        strategy = _run(_Probe(), bars=live, on_event=events.append)

    assert strategy.bars == 6
    assert len(provider.calls) == 1 + 6
    warned = _warnings(caplog)
    assert len(warned) == 3, warned
    assert "2024-01-03" in warned[0]
    assert re.search(r"请求 1 个标的, 每标的 4 根, 耗时 \d+\.\d 秒", warned[0])
    assert re.search(r"请求 1 个标的, 每标的 5 根, 耗时 \d+\.\d 秒", warned[1])
    assert "ConnectionError" in warned[0] and "history down" in warned[0]
    assert "2024-01-04" in warned[1]
    assert "2024-01-05" in warned[2]
    # 失败的三天保持旧口径
    assert strategy.values[("2024-01-05", SYM)] == pytest.approx(
        np.mean([11.0, 12.0, 13.0])
    )
    # 01-08 盘前换成新口径
    assert strategy.pre_open["2024-01-08"][0] == new[4:7]
    assert strategy.values[("2024-01-08", SYM)] == pytest.approx(np.mean(new[5:8]))
    assert strategy.values[("2024-01-09", SYM)] == pytest.approx(
        np.mean([new[6], new[7], 7.5])
    )
    assert [reset["reason"] for reset in _resets(events)] == ["history_refresh"]
    # 失败的日子没有"比对"的 INFO; 成功的三天各一条
    assert len(_daily_infos(caplog)) == 3


# --- A13: 留不下初始状态的自写指标 -------------------------------------------


class _Uncopyable:
    """复制不了的自写指标(如内部握着不可复制的句柄)."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.window: List[float] = []
        self.value: Optional[float] = None

    def update(self, x: float) -> Optional[float]:
        self.window = (self.window + [float(x)])[-self.period :]
        if len(self.window) == self.period:
            self.value = float(np.mean(self.window))
        return self.value

    def __deepcopy__(self, memo: Any) -> Any:
        raise TypeError("cannot copy")


class _Stubborn(_Probe):
    def __init__(self) -> None:
        super().__init__()
        self.shared = self.I(_Uncopyable(3), name="shared", symbols=[SYM])
        self.shared_values: Dict[str, Any] = {}

    def on_bar(self, bar: Bar) -> None:
        super().on_bar(bar)
        self.shared_values[_day(bar)] = self.shared[0]


def test_indicator_without_initial_state_skips_the_day_with_a_warning(
    provider: _Provider, caplog: pytest.LogCaptureFixture
) -> None:
    """A13: 手动调用会抛错的情形, 自动刷新只记 WARNING 并跳过当天, 会话不中止."""
    provider.script = {4: _readjusted()}
    events: List[Any] = []
    with caplog.at_level(logging.WARNING):
        strategy = _run(_Stubborn(), on_event=events.append)
    assert strategy.bars == 4
    assert _resets(events) == []
    warned = _warnings(caplog)
    assert len(warned) == 1, warned
    assert "2024-01-05" in warned[0] and "shared" in warned[0]
    assert "factory" in warned[0]
    # 历史与两个指标都保持旧口径
    assert strategy.pre_open["2024-01-05"] == (
        [10.0, 11.0, 12.0],
        pytest.approx(np.mean([10.0, 11.0, 12.0])),
    )
    expected = pytest.approx(np.mean([11.0, 12.0, 13.0]))
    assert strategy.values[("2024-01-05", SYM)] == expected
    assert strategy.shared_values["2024-01-05"] == expected


# --- A3: tick 驱动且没有 bar 历史 --------------------------------------------


class _TickOnly(Strategy):
    def __init__(self) -> None:
        super().__init__()
        self.ticks = 0
        self.pre_opens: List[str] = []

    def on_pre_open(self, event: Dict[str, Any]) -> None:
        self.pre_opens.append(str(event["trading_date"]))

    def on_tick(self, tick: Any) -> None:
        self.ticks += 1


def test_tick_driven_session_without_bar_history_never_calls_the_provider(
    provider: _Provider, caplog: pytest.LogCaptureFixture
) -> None:
    """A3: tick 驱动、没有 bar 历史: 盘前照常到来, 但不调 provider."""
    ticks = [
        aq.Tick(
            timestamp=_stamp(day, "10:00"),
            price=10.0 + index,
            volume=10.0,
            symbol=SYM,
        )
        for index, day in enumerate(LIVE_DAYS[:3])
    ]
    with caplog.at_level(logging.INFO):
        strategy = _run(_TickOnly(), gateway_options={"ticks": ticks, "freq": "tick"})
    assert strategy.ticks == 3
    assert strategy.pre_opens == LIVE_DAYS[:3]
    assert provider.calls == []
    # 不是"出错了所以没调": 没有任何告警, 也没有"比对"的 INFO
    assert _warnings(caplog) == []
    assert _daily_infos(caplog) == []


# --- 新数据滞后: 自动路径不替换 ----------------------------------------------


def test_lagging_readjusted_data_waits_until_the_provider_catches_up(
    provider: _Provider, caplog: pytest.LogCaptureFixture
) -> None:
    """口径已变但新数据末尾早于内存里最近一根: 不替换并告警, 补齐后的交易日再替换."""
    new = [_close(i, scale=0.5) for i in range(8)]
    provider.script = {
        4: _history(5, scale=0.5),  # 01-05 盘前: 新口径, 但缺 01-04 那根
        5: _history(7, scale=0.5),  # 01-08 盘前: 补齐
    }
    live = _live(4) + [_bar("2024-01-08", new[7])]
    events: List[Any] = []
    with caplog.at_level(logging.INFO):
        strategy = _run(_Probe(), bars=live, on_event=events.append)

    warned = _warnings(caplog)
    assert len(warned) == 1, warned
    assert "2024-01-05" in warned[0] and SYM in warned[0]
    assert "2024-01-03 15:00:00" in warned[0]  # 新数据末尾
    assert "2024-01-04 15:00:00" in warned[0]  # 内存末尾
    # 01-05 这天历史与指标保持旧口径, 一根不少
    assert strategy.pre_open["2024-01-05"] == (
        [10.0, 11.0, 12.0],
        pytest.approx(np.mean([10.0, 11.0, 12.0])),
    )
    assert strategy.values[("2024-01-05", SYM)] == pytest.approx(
        np.mean([11.0, 12.0, 13.0])
    )
    assert strategy._symbol_bar_counts[SYM] == 7 + 1
    # 01-08 盘前补齐: 替换, 之后的指标是"新历史 + 实盘 bar"
    assert [reset["reason"] for reset in _resets(events)] == ["history_refresh"]
    assert strategy.pre_open["2024-01-08"][0] == new[4:7]
    assert strategy.values[("2024-01-08", SYM)] == pytest.approx(np.mean(new[5:8]))


def test_lagging_but_consistent_data_is_silent(
    provider: _Provider, caplog: pytest.LogCaptureFixture
) -> None:
    """新数据滞后但口径一致: 不替换, 也不告警."""
    provider.script = {4: _history(5)}
    events: List[Any] = []
    with caplog.at_level(logging.INFO):
        strategy = _run(_Probe(), on_event=events.append)
    assert _resets(events) == []
    assert _warnings(caplog) == []
    assert "全部一致" in _daily_infos(caplog)[3]
    assert strategy.values[("2024-01-05", SYM)] == pytest.approx(
        np.mean([11.0, 12.0, 13.0])
    )


def test_only_the_lagging_symbol_is_held_back(
    provider: _Provider, caplog: pytest.LogCaptureFixture
) -> None:
    """两个标的口径都变了, 其中一个的新数据滞后: 只替换不滞后的那个."""
    provider.script = {
        4: _history(5, scale=0.5) + _history(6, OTHER, scale=0.5),
    }
    events: List[Any] = []
    with caplog.at_level(logging.INFO):
        strategy = _run(_Both(), symbols=(SYM, OTHER), on_event=events.append)
    assert [reset["symbol"] for reset in _resets(events)] == [OTHER]
    warned = _warnings(caplog)
    assert len(warned) == 1 and SYM in warned[0] and OTHER not in warned[0]
    assert strategy.pre_open["2024-01-05"][0] == [10.0, 11.0, 12.0]
    assert strategy.pre_open["2024-01-05:other"] == [26.5, 27.0, 27.5]
    info = _daily_infos(caplog)[3]
    assert f"{OTHER} 6 根" in info and "滞后" in info and SYM in info


# --- 标的或时间戳对不上: 不能静默 ---------------------------------------------


def test_nothing_comparable_is_a_warning_that_names_both_causes(
    provider: _Provider, caplog: pytest.LogCaptureFixture
) -> None:
    """一个标的都没比对上: 当天那条日志是 WARNING, 区分"没返回"与"时间戳对不上"."""
    # 主标的 provider 没有返回; 副标的返回了, 但时间戳落在 14:00
    provider.script = {4: _history(6, OTHER, scale=0.5, clock="14:00")}
    events: List[Any] = []
    with caplog.at_level(logging.INFO):
        strategy = _run(_Both(), symbols=(SYM, OTHER), on_event=events.append)
    assert _resets(events) == []
    warned = _warnings(caplog)
    assert len(warned) == 1, warned
    message = warned[0]
    assert "2024-01-05" in message
    assert "没有返回" in message and "没有相同时间戳" in message
    head, tail = message.split("没有相同时间戳", 1)
    # 先说"没有返回"的(主标的), 再说"时间戳对不上"的(副标的)
    assert SYM in head and OTHER not in head
    assert OTHER in tail
    assert "标的写法" in message and "时间戳口径" in message
    infos = _daily_infos(caplog)
    assert len(infos) == 3  # 这一天没有 INFO, 更没有"比对 0 个标的, 全部一致"
    assert not any("比对 0 个" in text for text in infos + warned)
    assert strategy.pre_open["2024-01-05:other_bar"] == [53.0, 54.0, 55.0, 56.0]


def test_symbol_the_provider_did_not_return_is_named_in_the_info(
    provider: _Provider, caplog: pytest.LogCaptureFixture
) -> None:
    """部分标的 provider 没返回: 仍是 INFO, 写明是"没有返回"."""
    provider.script = {4: _history(6)}
    with caplog.at_level(logging.INFO):
        _run(_Probe(), symbols=(SYM, OTHER))
    info = _daily_infos(caplog)[3]
    assert "比对 1 个标的" in info
    assert OTHER in info and "没有返回" in info
    assert "没有相同时间戳" not in info
    assert _warnings(caplog) == []


def test_bars_of_another_frequency_skip_the_day_with_a_warning(
    provider: _Provider, caplog: pytest.LogCaptureFixture
) -> None:
    """Provider 返回的 bar 带 freq(不是基础周期): WARNING, 当天跳过, 不交给替换."""
    provider.script = {
        4: [
            Bar(
                int(bar.timestamp),
                float(bar.open),
                float(bar.high),
                float(bar.low),
                float(bar.close),
                float(bar.volume),
                SYM,
                None,
                "5min",
            )
            for bar in _readjusted()
        ]
    }
    events: List[Any] = []
    with caplog.at_level(logging.INFO):
        strategy = _run(_Probe(), on_event=events.append)
    assert _resets(events) == []
    warned = _warnings(caplog)
    assert len(warned) == 1, warned
    assert "2024-01-05" in warned[0] and "5min" in warned[0]
    assert strategy.pre_open["2024-01-05"][0] == [10.0, 11.0, 12.0]
    assert len(_daily_infos(caplog)) == 3


# --- 拉取的总时限 ------------------------------------------------------------


def _refresher(strategy: Any) -> Any:
    return strategy._framework_live_session.history_refresh


def _wait_until_idle(strategy: Any) -> None:
    deadline = time.monotonic() + 10.0
    while _refresher(strategy).busy and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not _refresher(strategy).busy


class _ReleaseOn(_Probe):
    """在指定交易日的 on_bar 里放行卡住的 provider, 并等它那次调用结束."""

    release_day = ""
    gate: Any = None
    busy_before_release: Optional[bool] = None

    def on_bar(self, bar: Bar) -> None:
        if _day(bar) == self.release_day:
            self.busy_before_release = _refresher(self).busy
            self.gate.set()
            _wait_until_idle(self)
        super().on_bar(bar)


def _blocked(gate: threading.Event, threads: List[Any]) -> Callable[[], List[Bar]]:
    def answer() -> List[Bar]:
        threads.append(threading.current_thread())
        gate.wait(10.0)
        return _readjusted()

    return answer


def test_slow_provider_times_out_and_its_late_answer_is_discarded(
    provider: _Provider,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Provider 比总时限慢: WARNING、不替换、会话继续; 迟到的结果不用, 次日照常."""
    new = [_close(i, scale=0.5) for i in range(8)]
    gate = threading.Event()
    threads: List[Any] = []
    provider.script = {
        4: _blocked(gate, threads),  # 01-05 盘前: 卡住, 放行后返回新口径
        5: _history(7, scale=0.5),  # 01-08 盘前: 正常
    }
    strategy = _ReleaseOn()
    strategy.release_day, strategy.gate = "2024-01-05", gate
    live = _live(4) + [_bar("2024-01-08", new[7])]
    events: List[Any] = []
    started = time.monotonic()
    with caplog.at_level(logging.INFO):
        _run(
            strategy,
            bars=live,
            on_event=events.append,
            history_refresh_timeout=0.5,
        )
    assert time.monotonic() - started < 5.0

    assert strategy.bars == 5
    warned = _warnings(caplog)
    assert len(warned) == 1, warned
    assert "2024-01-05" in warned[0] and "0.5 秒" in warned[0]
    # 请求的规模与已等的时间
    assert "请求 1 个标的, 每标的 6 根" in warned[0] and "已等 0.5 秒" in warned[0]
    # provider 在工作线程里执行, 且是守护线程(不挡会话退出)
    assert threads[0] is not threading.main_thread() and threads[0].daemon
    assert strategy.busy_before_release is True
    # 迟到的结果(新口径)没有被用上: 放行并等它结束之后, 01-05 的指标仍是旧口径
    assert strategy.pre_open["2024-01-05"][0] == [10.0, 11.0, 12.0]
    assert strategy.values[("2024-01-05", SYM)] == pytest.approx(
        np.mean([11.0, 12.0, 13.0])
    )
    # 次日正常刷新
    assert len(provider.calls) == 6
    assert len(_resets(events)) == 1
    assert strategy.pre_open["2024-01-08"][0] == new[4:7]
    assert strategy.values[("2024-01-08", SYM)] == pytest.approx(np.mean(new[5:8]))


def test_next_day_is_skipped_while_the_previous_fetch_is_still_running(
    provider: _Provider,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """上一次拉取还没返回: 次日直接跳过并告警(不并发调用 provider), 再下一日恢复."""
    gate = threading.Event()
    provider.script = {4: _blocked(gate, [])}  # 01-05 盘前卡住, 01-08 的 bar 上才放行
    strategy = _ReleaseOn()
    strategy.release_day, strategy.gate = "2024-01-08", gate
    events: List[Any] = []
    with caplog.at_level(logging.INFO):
        _run(strategy, days=6, on_event=events.append, history_refresh_timeout=0.5)

    assert strategy.bars == 6
    # 01-08 盘前没有再调 provider; 01-09 盘前恢复(第 5 次调用)
    assert len(provider.calls) == 6
    assert provider.calls[5] == ([SYM], 8)
    warned = _warnings(caplog)
    assert len(warned) == 2, warned
    assert "2024-01-05" in warned[0] and "0.5 秒" in warned[0]
    assert "2024-01-08" in warned[1] and "还没有返回" in warned[1]
    assert _resets(events) == []
    assert len(_daily_infos(caplog)) == 4  # 01-02～01-04 与 01-09


class _Fatal(BaseException):
    """不是 Exception 的子类的自定义异常."""


@pytest.mark.parametrize(
    "error",
    [KeyboardInterrupt("stop it"), SystemExit("bye"), _Fatal("fatal")],
    ids=["KeyboardInterrupt", "SystemExit", "custom"],
)
def test_base_exceptions_from_the_provider_are_reported_as_fetch_failures(
    provider: _Provider, caplog: pytest.LogCaptureFixture, error: BaseException
) -> None:
    """Provider 抛非 Exception 的异常: 同样是"拉取历史失败"的 WARNING, 会话不中止."""
    provider.script = {4: error}
    events: List[Any] = []
    with caplog.at_level(logging.INFO):
        strategy = _run(_Probe(), on_event=events.append)
    assert strategy.bars == 4
    assert _resets(events) == []
    warned = _warnings(caplog)
    assert len(warned) == 1, warned
    assert "2024-01-05" in warned[0] and "拉取历史失败" in warned[0]
    assert f"{type(error).__name__}: {error}" in warned[0]


class _Stoppable(_Probe):
    stopped = False

    def on_stop(self) -> None:
        self.stopped = True


def test_stop_request_during_the_wait_is_not_delayed(
    provider: _Provider,
) -> None:
    """等 provider 期间收到停止请求(KeyboardInterrupt): 约半秒内进入收尾, 不等到超时."""
    gate = threading.Event()

    def answer() -> List[Bar]:
        time.sleep(0.3)  # 等引擎线程进入等待
        _thread.interrupt_main()  # 等同于此刻按下 Ctrl+C
        gate.wait(15.0)
        return _readjusted()

    provider.script = {4: answer}  # 01-05 盘前
    strategy = _Stoppable()
    started = time.monotonic()
    try:
        _run(strategy, history_refresh_timeout=6.0)
    finally:
        gate.set()
    assert time.monotonic() - started < 2.5
    assert strategy.stopped is True
    # 会话停在 01-05 的盘前: 那天的 on_pre_open 与 bar 都没有到
    assert strategy.bars == 3
    assert "2024-01-05" not in strategy.pre_open


# --- 无 provider 与意外异常 ---------------------------------------------------


def test_without_provider_dispatch_and_logs_match_a_session_with_it_off(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """开启但没有 provider: 不强制派发盘前事件, 除启动那条 WARNING 外没有任何日志."""
    forced: List[bool] = []

    def spy(engine: Any, strategies: Any, force_pre_open: bool = False) -> None:
        forced.append(force_pre_open)
        configure_engine_lifecycle_dispatch(engine, strategies, force_pre_open)

    monkeypatch.setattr("akquant.live._runner.configure_engine_lifecycle_dispatch", spy)
    with caplog.at_level(logging.DEBUG):
        _run(_NoHooks(), history_refresh="off")
        _run(_NoHooks())
    assert forced == [False, False]
    mentions = [
        record
        for record in caplog.records
        if "自动刷新历史" in record.getMessage()
        or "history_refresh" in record.getMessage()
    ]
    assert len(mentions) == 1 and mentions[0].levelno == logging.WARNING


_FACTORY_CALLS: List[int] = []


def _fragile_factory() -> Any:
    """第二次被调用(重建时)抛错, 其余照常."""
    _FACTORY_CALLS.append(1)
    if len(_FACTORY_CALLS) == 2:
        raise RuntimeError("factory broke")
    return aq.SMA(3)


class _Fragile(Strategy):
    def __init__(self) -> None:
        super().__init__()
        self.bars = 0
        self.last: Any = None

    def on_start(self) -> None:
        self.sma = self.I(factory=_fragile_factory, name="sma3")

    def on_bar(self, bar: Bar) -> None:
        self.bars += 1
        self.last = self.sma[0]


def test_unexpected_error_is_logged_and_the_session_keeps_running(
    provider: _Provider, caplog: pytest.LogCaptureFixture
) -> None:
    """替换中途抛错: 一条 ERROR(提示可能不一致、建议重启), 会话跑完, 次日再试."""
    _FACTORY_CALLS.clear()
    provider.script = {4: _readjusted(), 5: _history(7, scale=0.5)}
    live = _live(4) + [_bar("2024-01-08", 7.0)]
    with caplog.at_level(logging.INFO):
        strategy = _run(_Fragile(), bars=live)
    assert strategy.bars == 5
    errors = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.ERROR and "自动刷新历史" in record.getMessage()
    ]
    assert len(errors) == 1, errors
    assert "2024-01-05" in errors[0] and "factory broke" in errors[0]
    assert "不一致" in errors[0] and "重启" in errors[0]
    # 次日再试: provider 又被调了一次, 且照常记当天的 INFO
    assert len(provider.calls) == 6
    assert any("2024-01-08" in info for info in _daily_infos(caplog))


# --- A9: 比对函数(纯函数) ---------------------------------------------------


def _rows(stamps: Sequence[int], closes: Sequence[float]) -> Tuple[Any, Any]:
    close = np.asarray(closes, dtype=float)
    prices = np.column_stack([close - 0.2, close + 0.5, close - 0.5, close])
    return np.asarray(stamps, dtype=np.int64), prices


def test_compare_history_classifies_each_symbol() -> None:
    """A9: 只看时间戳重叠的行; 一致、已变、无重叠(含新数据里没有该标的)三种结论."""
    memory = {
        "same": _rows([1, 2, 3], [10.0, 11.0, 12.0]),
        "changed": _rows([1, 2, 3], [10.0, 11.0, 12.0]),
        "apart": _rows([1, 2, 3], [10.0, 11.0, 12.0]),
        "missing": _rows([1, 2, 3], [10.0, 11.0, 12.0]),
    }
    fresh = {
        # 只有 2、3 两行重叠, 且一致; 多出来的 4 不参与
        "same": _rows([2, 3, 4], [11.0, 12.0, 99.0]),
        # 重叠的 1、2 里第 2 行变了
        "changed": _rows([0, 1, 2], [5.0, 10.0, 5.5]),
        "apart": _rows([7, 8], [1.0, 2.0]),
        "extra": _rows([1], [1.0]),
    }
    assert compare_history(memory, fresh) == {
        "same": SAME,
        "changed": CHANGED,
        "apart": NO_OVERLAP,
        "missing": NO_OVERLAP,
    }


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        (100.0, 100.0 + 0.9e-2, SAME),  # 相对差 0.9e-4
        (100.0, 100.0 + 1.1e-2, CHANGED),  # 相对差 1.1e-4
        (100.0 + 1.1e-2, 100.0, CHANGED),  # 分母取较大者, 方向无关
        (0.0, 0.0, SAME),  # 均为 0 视为相等
        (0.0, 1e-9, CHANGED),
        (-100.0, -100.0 - 0.9e-2, SAME),
        (float("nan"), float("nan"), SAME),
        (float("nan"), 1.0, CHANGED),
        (100.0, float("inf"), CHANGED),  # 一边有限、一边无穷
        (float("-inf"), 100.0, CHANGED),
        (float("inf"), float("-inf"), CHANGED),
        (float("inf"), float("inf"), SAME),
    ],
)
def test_compare_history_tolerance(old: float, new: float, expected: str) -> None:
    """A9: 开高低收任一列的相对差超过 1e-4 即已变; 分母取较大者, 均为 0 视为相等."""
    stamps = [1, 2]
    for column in range(4):
        before = np.full((2, 4), 50.0)
        after = before.copy()
        before[1, column] = old
        after[1, column] = new
        memory = {"x": (np.asarray(stamps, dtype=np.int64), before)}
        fresh = {"x": (np.asarray(stamps, dtype=np.int64), after)}
        assert compare_history(memory, fresh) == {"x": expected}, column


def test_compare_history_detail_reports_the_evidence() -> None:
    """判定依据: 重叠行数、有差异的行数、最大相对差、首个差异行的时间戳与字段."""
    stamps = np.asarray([10, 20, 30, 40], dtype=np.int64)
    old = np.full((4, 4), 100.0)
    new = old.copy()
    new[1, 2] = 100.0 * (1 + 0.5e-4)  # 容差之内, 不算
    new[2, 3] = 90.0  # close
    new[3, 0] = 80.0  # open
    new[3, 1] = float("nan")
    detail = compare_history_detail(
        {"x": (stamps, old)}, {"x": (stamps[1:], new[1:]), "y": (stamps, old)}
    )
    assert set(detail) == {"x"}
    x = detail["x"]
    assert (x.verdict, x.returned, x.overlap, x.differing_rows) == (CHANGED, True, 3, 2)
    assert x.max_relative == pytest.approx(0.2)
    assert (x.first_timestamp, x.first_field) == (30, "close")
    assert (x.memory_last, x.fresh_last) == (40, 40)
    missing = compare_history_detail({"x": (stamps, old)}, {})["x"]
    assert (missing.verdict, missing.returned, missing.overlap) == (
        NO_OVERLAP,
        False,
        0,
    )
    assert missing.fresh_last is None
