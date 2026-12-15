"""实盘侧用户消息：sink 发射与 runner 注入."""

from typing import Any, List, cast

import akquant as aq
import pandas as pd
from akquant import AssetType, Bar, Instrument
from akquant.backtest import BacktestStreamEvent
from akquant.indicator_recording import IndicatorRecorder
from akquant.live._runner import LiveRunner
from akquant.live._stream_sink import StreamingIndicatorSink
from akquant.strategy import Strategy


def _ts(day: int) -> int:
    return int(pd.Timestamp(f"2024-01-0{day} 10:00:00").value)


class _RecordingStrategy:
    def __init__(self) -> None:
        self.calls = 0

    def on_bar(self, bar: object) -> None:
        self.calls += 1


class _NotifyStrategy(Strategy):
    """能发用户消息的最小策略."""

    def on_bar(self, bar: object) -> None:
        self.notify("k", "hello")


def test_sink_emit_user_event_shares_sequence() -> None:
    """用户消息与指标点共用同一个 seq 计数器."""
    events: List[BacktestStreamEvent] = []
    sink = StreamingIndicatorSink(events.append, run_id="live-1")
    sink.record(
        name="ma",
        value=10.0,
        symbol="IND",
        timestamp=_ts(1),
        owner_strategy_id="_default",
    )
    sink.emit_user_event(
        "IND",
        "warn",
        {
            "key": "risk",
            "text": "回撤超限",
            "level": "warn",
            "owner_strategy_id": "_default",
            "timestamp": str(_ts(2)),
            "timestamp_ms": str(_ts(2) // 1_000_000),
            "data": "",
        },
    )
    sink.flush_stream_snapshot()

    point_events = [
        event for event in events if event["event_type"] == "indicator_point"
    ]
    user_events = [event for event in events if event["event_type"] == "user_event"]
    assert len(user_events) == 1
    assert user_events[0]["level"] == "warn"
    assert user_events[0]["payload"]["key"] == "risk"
    # ts 取 payload 里的 ns 戳
    assert user_events[0]["ts"] == _ts(2)
    # 指标点仍走默认 level, 挡住 _emit 默认值被改坏
    assert point_events[0]["level"] == "info"
    # 共用同一个计数器: 点 1, 用户消息 2, 快照随后
    assert point_events[0]["seq"] == 1
    assert user_events[0]["seq"] == 2
    seqs = [event["seq"] for event in events]
    assert seqs == sorted(seqs)
    assert len(set(seqs)) == len(seqs)


def test_emit_user_event_falls_back_to_zero_ts_on_bad_payload() -> None:
    """Payload 的 timestamp 不是整数时 ts 回落 0, 事件仍然发出."""
    events: List[BacktestStreamEvent] = []
    sink = StreamingIndicatorSink(events.append, run_id="live-1")
    sink.emit_user_event("IND", "info", {"key": "k", "timestamp": "not-a-number"})
    sink.emit_user_event("IND", "info", {"key": "k"})

    assert [event["ts"] for event in events] == [0, 0]
    assert [event["seq"] for event in events] == [1, 2]


def test_attach_indicator_stream_injects_notify_emitter() -> None:
    """Runner 给每个 target 注入 _notify_emitter."""
    events: List[BacktestStreamEvent] = []
    runner = LiveRunner.__new__(LiveRunner)
    runner.strategy_id = "_default"
    runner._indicator_recorder_override = None
    runner._stream_on_event = events.append

    strategy = _RecordingStrategy()
    runner._attach_indicator_stream([cast(Strategy, strategy)])

    emitter = getattr(strategy, "_notify_emitter", None)
    assert callable(emitter)
    # 先让指标点占掉 seq 1, 只有"共享主 sink"的实现才会让用户消息拿到 seq 2;
    # 回退到独立 sink 时这里会是 1, 从而与本用例区分开。
    recorder = getattr(strategy, "_indicator_recorder")
    recorder.record(
        name="ma",
        value=1.0,
        symbol="IND",
        timestamp=_ts(1),
        owner_strategy_id="_default",
    )
    emitter(
        "IND",
        "info",
        {
            "key": "k",
            "text": "hello",
            "level": "info",
            "owner_strategy_id": "_default",
            "timestamp": str(_ts(1)),
            "timestamp_ms": str(_ts(1) // 1_000_000),
            "data": "",
        },
    )
    user_events = [event for event in events if event["event_type"] == "user_event"]
    assert len(user_events) == 1
    assert user_events[0]["seq"] == 2
    # 出口就是挂在策略上的那个 sink 自己的方法, 不是别的实例
    assert getattr(emitter, "__self__", None) is recorder


def test_attach_indicator_stream_falls_back_without_emit_user_event() -> None:
    """自定义录制器没有 emit_user_event 时回退到独立的用户消息 sink."""
    events: List[BacktestStreamEvent] = []
    # 回测录制器满足 IndicatorSink, 但没有 emit_user_event
    runner = LiveRunner.__new__(LiveRunner)
    runner.strategy_id = "_default"
    runner._indicator_recorder_override = IndicatorRecorder()
    runner._stream_on_event = events.append

    strategy = _RecordingStrategy()
    runner._attach_indicator_stream([cast(Strategy, strategy)])

    emitter = getattr(strategy, "_notify_emitter", None)
    assert callable(emitter)
    payload = {
        "key": "k",
        "text": "boom",
        "level": "error",
        "owner_strategy_id": "_default",
        "timestamp": str(_ts(1)),
        "timestamp_ms": str(_ts(1) // 1_000_000),
        "data": "",
    }
    emitter(None, "error", payload)
    emitter(None, "error", payload)
    user_events = [event for event in events if event["event_type"] == "user_event"]
    assert len(user_events) == 2
    assert user_events[0]["level"] == "error"
    assert user_events[0]["symbol"] is None
    # 独立 sink 自带单调计数器: 两条消息拿 [1, 2], 恒返回同一个值会失败
    assert [event["seq"] for event in user_events] == [1, 2]


def test_reattach_without_outlet_clears_previous_emitter() -> None:
    """同一实例再跑一次、本次没有出口时, 上一次会话的出口必须清掉.

    ``run_live`` 接受策略实例, 同一个实例可以被再次交给它。若不清掉旧 emitter,
    ``notify`` 会继续发进旧会话的回调 —— 在 live_server 里表现为消息挂到旧 run
    下, 或写已关闭的队列时抛错（emitter 的异常是往外冒的）。``record_indicator``
    走的 ``_indicator_recorder`` 同理会把指标点写进旧会话。契约是"没有出口就是
    静默 no-op"。
    """
    events: List[BacktestStreamEvent] = []
    strategy = _NotifyStrategy()
    slot = _NotifyStrategy()

    runner = LiveRunner.__new__(LiveRunner)
    runner.strategy_id = "_default"
    runner._indicator_recorder_override = None
    runner._stream_on_event = events.append
    # 主实例与 slot 实例都要装: 清理也必须覆盖同一组 target
    runner._attach_indicator_stream([cast(Strategy, strategy), cast(Strategy, slot)])
    assert callable(getattr(strategy, "_notify_emitter", None))
    assert callable(getattr(slot, "_notify_emitter", None))
    assert getattr(strategy, "_indicator_recorder", None) is not None

    strategy.notify("first", "会话一")
    delivered = len([e for e in events if e["event_type"] == "user_event"])
    assert delivered == 1

    # 第二次会话: 既没有 recorder, 也没有 on_event
    rerun = LiveRunner.__new__(LiveRunner)
    rerun.strategy_id = "_default"
    rerun._indicator_recorder_override = None
    rerun._stream_on_event = None
    rerun._attach_indicator_stream([cast(Strategy, strategy), cast(Strategy, slot)])

    assert getattr(strategy, "_notify_emitter", None) is None
    assert getattr(slot, "_notify_emitter", None) is None
    assert getattr(strategy, "_indicator_recorder", None) is None
    assert getattr(slot, "_indicator_recorder", None) is None
    before = len(events)
    strategy.notify("second", "会话二")
    slot.notify("third", "会话二")
    strategy.record_indicator("probe", 1.0)
    slot.record_indicator("probe", 1.0)
    assert len(events) == before
    assert len([e for e in events if e["event_type"] == "user_event"]) == delivered


def test_run_live_facade_delivers_user_events_on_shared_sequence() -> None:
    """实盘门面: ``on_event`` 收到 user_event, 与指标点共用一条 seq.

    消息信封要求 ``channel="user"`` / ``type="event"``, ``level`` 归一
    （``warning`` → ``warn``）; seq 与指标点共用同一个计数器, 所以用户消息之间
    会夹着指标事件, 不是各自从 1 开始。
    """
    events: List[BacktestStreamEvent] = []

    class _NotifyOnBar(Strategy):
        def on_start(self) -> None:
            self.sma = self.I(aq.SMA(2), plot=True)

        def on_bar(self, bar: Bar) -> None:
            self.notify("live.bar", "实盘消息", level="warning")

    base = int(pd.Timestamp("2024-03-01 09:30", tz="Asia/Shanghai").value)
    bars = [
        Bar(
            timestamp=base + index * 60_000_000_000,
            open=float(close),
            high=close + 0.5,
            low=close - 0.5,
            close=float(close),
            volume=100.0,
            symbol="600000",
        )
        for index, close in enumerate([10, 11, 12, 11])
    ]
    aq.run_live(
        strategy_cls=_NotifyOnBar,
        instruments=[
            Instrument(
                symbol="600000",
                asset_type=AssetType.Stock,
                multiplier=1.0,
                margin_ratio=1.0,
                tick_size=0.01,
                lot_size=100,
                option_type=None,
                strike_price=None,
                expiry_date=None,
            )
        ],
        broker="replay",
        trading_mode="paper",
        gateway_options={"bars": bars},
        cash=1e6,
        show_progress=False,
        on_event=events.append,
    )

    user_events = [event for event in events if aq.is_user_stream_event(event)]
    assert len(user_events) == 4
    messages: List[dict[str, Any]] = []
    for event in user_events:
        message = aq.to_user_message(event)
        assert message is not None
        messages.append(message)
    assert {message["channel"] for message in messages} == {"user"}
    assert {message["type"] for message in messages} == {"event"}
    # level 别名归一: 信封与 payload 都是 warn, 不是 warning
    assert {message["level"] for message in messages} == {"warn"}
    assert {message["message"]["key"] for message in messages} == {"live.bar"}
    assert {message["symbol"] for message in messages} == {"600000"}

    seqs = [int(event["seq"]) for event in events]
    assert seqs == sorted(seqs)
    assert len(set(seqs)) == len(seqs)
    user_seqs = [int(event["seq"]) for event in user_events]
    # 共用计数器: 两条用户消息之间夹着非用户事件并推进了 seq
    assert any(
        event["event_type"] != "user_event"
        and user_seqs[0] < int(event["seq"]) < user_seqs[-1]
        for event in events
    )
