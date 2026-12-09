"""指标流事件的 ``color`` 字段 (流协议 1.12).

``self.I(color=...)`` 声明的颜色此前只进 ``result.indicator_definitions``, 流事件的
point 与 snapshot item 都不带: 只靠流建图的消费方(实盘)永远拿不到声明的颜色。
这里钉住回测录制器、实盘 sink 与消息桥接三处都带 ``color``。
"""

import json
from typing import Any, Dict, List

import akquant as aq
from akquant import Bar, Strategy, run_backtest
from akquant.indicator_recording import IndicatorRecorder
from akquant.live._stream_sink import StreamingIndicatorSink
from akquant.lwc._indicators import to_lwc_update

SYMBOL = "CLR"


def _event(event_type: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "run_id": "run",
        "seq": 1,
        "ts": 0,
        "event_type": event_type,
        "symbol": SYMBOL,
        "level": "info",
        "payload": payload,
    }


def _colors(message: Dict[str, Any]) -> Dict[str, str]:
    return {
        item["indicator_key"]: item["color"] for item in message["snapshot"]["items"]
    }


def test_recorder_stream_point_and_snapshot_carry_color() -> None:
    """回测录制器发出的 point 与 snapshot item 都带声明的颜色."""
    payloads: List[Dict[str, str]] = []
    recorder = IndicatorRecorder(
        stream_emitter=lambda event_type, symbol, level, payload: payloads.append(
            payload
        )
    )
    recorder.record(
        name="red",
        value=1.0,
        symbol=SYMBOL,
        timestamp=1,
        owner_strategy_id="a",
        color="#e03131",
    )
    recorder.record(
        name="plain", value=2.0, symbol=SYMBOL, timestamp=1, owner_strategy_id="a"
    )
    recorder.flush_stream_snapshot()

    point_red, point_plain, snapshot = payloads
    assert point_red["color"] == "#e03131"
    assert point_plain["color"] == ""
    items = json.loads(snapshot["items_json"])
    assert {item["indicator_key"]: item["color"] for item in items} == {
        "red": "#e03131",
        "plain": "",
    }

    message = aq.to_indicator_message(_event("indicator_point", point_red))
    assert message is not None
    assert message["indicator"]["color"] == "#e03131"
    snap_message = aq.to_indicator_message(_event("indicator_snapshot", snapshot))
    assert snap_message is not None
    assert _colors(snap_message) == {"red": "#e03131", "plain": ""}
    assert snap_message["snapshot"]["items_by_key"]["red"]["color"] == "#e03131"


def test_live_sink_stream_point_and_snapshot_carry_color() -> None:
    """实盘 sink 发出的 point 与 snapshot item 同样带颜色."""
    events: List[Any] = []
    sink = StreamingIndicatorSink(events.append)
    sink.record(
        name="red",
        value=1.0,
        symbol=SYMBOL,
        timestamp=1,
        owner_strategy_id="a",
        color=" #e03131 ",
    )
    sink.record(
        name="plain", value=2.0, symbol=SYMBOL, timestamp=1, owner_strategy_id="a"
    )
    sink.flush_stream_snapshot()

    messages = [aq.to_indicator_message(event) for event in events]
    points = [m for m in messages if m is not None and m["type"] == "point"]
    snapshots = [m for m in messages if m is not None and m["type"] == "snapshot"]
    assert [p["indicator"]["color"] for p in points] == ["#e03131", ""]
    assert len(snapshots) == 1
    assert _colors(snapshots[0]) == {"red": "#e03131", "plain": ""}


def test_older_events_default_color_to_empty_string() -> None:
    """1.11 及更早的事件没有 color: 桥接后为空串(= 由消费方取默认色)."""
    message = aq.to_indicator_message(
        _event(
            "indicator_point",
            {"indicator_key": "ema", "value": "1.0", "timestamp": "1"},
        )
    )
    assert message is not None
    assert message["indicator"]["color"] == ""
    snapshot = aq.to_indicator_message(
        _event(
            "indicator_snapshot",
            {
                "timestamp": "1",
                "items_json": json.dumps([{"indicator_key": "ema", "value": 1.0}]),
            },
        )
    )
    assert snapshot is not None
    assert snapshot["snapshot"]["items"][0]["color"] == ""


def test_schema_version_is_at_least_1_12() -> None:
    """契约不低于 1.12(color 自 1.12 起)."""
    major, _, minor = aq.STREAM_SCHEMA_VERSION.partition(".")
    assert (int(major), int(minor)) >= (1, 12), aq.STREAM_SCHEMA_VERSION


class _OhlcEcho:
    """原样输出 OHLC, 供 candle 渲染类型使用."""

    def __init__(self) -> None:
        nan = float("nan")
        self._value: tuple[float, float, float, float] = (nan, nan, nan, nan)

    def update(self, open_: float, high: float, low: float, close: float) -> None:
        self._value = (float(open_), float(high), float(low), float(close))

    @property
    def value(self) -> tuple[float, float, float, float]:
        return self._value


class _ColorStrategy(Strategy):
    def on_start(self) -> None:
        self.I(aq.SMA(2), name="line", color="#e03131", plot=True)
        self.I(
            aq.SMA(3),
            name="dots",
            pane=1,
            render_type="scatter",
            color="#8b5cf6",
            plot=True,
        )
        self.I(aq.SMA(4), name="plain", pane=1, plot=True)
        self.I(
            factory=_OhlcEcho,
            input_mode="ohlc",
            name="ohlc",
            outputs=("open", "high", "low", "close"),
            pane=2,
            render_type="candle",
            color="#f59e0b",
            plot=True,
        )


def test_declared_color_reaches_stream_end_to_end() -> None:
    """``self.I(color=)`` 的颜色经回测流到达每条线, candle 的四个分量同色."""
    base = 1_704_160_800_000  # 2024-01-02 10:00 Asia/Shanghai
    bars = [
        Bar(
            timestamp=(base + index * 60_000) * 1_000_000,
            open=10.0 + index,
            high=10.5 + index,
            low=9.5 + index,
            close=10.2 + index,
            volume=100.0,
            symbol=SYMBOL,
        )
        for index in range(6)
    ]
    events: List[Any] = []
    run_backtest(
        data=bars,
        strategy=_ColorStrategy,
        symbols=[SYMBOL],
        show_progress=False,
        warmup_period=0,
        on_event=events.append,
    )

    messages = [
        aq.to_indicator_message(event)
        for event in events
        if aq.is_indicator_stream_event(event)
    ]
    snapshots = [m for m in messages if m is not None and m["type"] == "snapshot"]
    assert snapshots
    assert _colors(snapshots[-1]) == {
        "line": "#e03131",
        "dots": "#8b5cf6",
        "plain": "",
        "ohlc.open": "#f59e0b",
        "ohlc.high": "#f59e0b",
        "ohlc.low": "#f59e0b",
        "ohlc.close": "#f59e0b",
    }
    points = [m for m in messages if m is not None and m["type"] == "point"]
    line_point = next(p for p in points if p["indicator"]["indicator_key"] == "line")
    update = to_lwc_update(line_point)
    assert update is not None
    assert update["color"] == "#e03131"
