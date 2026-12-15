"""回测侧用户消息：流事件与结果访问器."""

from typing import Any

import pandas as pd
from akquant import Bar, Indicator, Strategy, run_backtest
from akquant.backtest import BacktestResult, BacktestStreamEvent


def _build_data() -> list[Bar]:
    """构造三根收盘价递增的日线 bar."""
    closes = [10.0, 10.5, 11.0]
    bars: list[Bar] = []
    for index, close in enumerate(closes):
        bars.append(
            Bar(
                timestamp=pd.Timestamp(
                    f"2024-01-0{index + 1} 10:00:00", tz="Asia/Shanghai"
                ).value,
                open=close - 0.1,
                high=close + 0.2,
                low=close - 0.2,
                close=close,
                volume=1000.0,
                symbol="MSG",
            )
        )
    return bars


class _NotifyStrategy(Strategy):
    def on_bar(self, bar: Bar) -> None:
        if bar.close == 10.5:
            self.notify(
                "signal.buy", "突破", symbol=bar.symbol, data={"close": bar.close}
            )


def _run(**kwargs: Any) -> BacktestResult:
    return run_backtest(
        data=_build_data(),
        strategy=_NotifyStrategy,
        symbols="MSG",
        initial_cash=100000.0,
        show_progress=False,
        commission_rate=0.0,
        stamp_tax_rate=0.0,
        transfer_fee_rate=0.0,
        min_commission=0.0,
        lot_size=1,
        **kwargs,
    )


def test_notify_emits_user_event_on_stream() -> None:
    """有消费者时 notify 产生一条 user_event."""
    events: list[BacktestStreamEvent] = []
    _run(on_event=events.append, stream_batch_size=1, stream_max_buffer=128)
    user_events = [event for event in events if event["event_type"] == "user_event"]
    assert len(user_events) == 1
    event = user_events[0]
    assert event["symbol"] == "MSG"
    assert event["level"] == "info"
    assert event["payload"]["key"] == "signal.buy"
    assert event["payload"]["text"] == "突破"
    assert event["payload"]["owner_strategy_id"] == "_default"
    assert "timestamp" in event["payload"]
    assert "timestamp_ms" in event["payload"]


def test_result_exposes_user_messages_without_consumer() -> None:
    """没有消费者时仍能从结果访问器读到消息."""
    result = _run()
    frame = result.user_messages
    assert list(frame.columns) == [
        "seq",
        "ts",
        "timestamp_ms",
        "symbol",
        "key",
        "text",
        "level",
        "data",
        "owner_strategy_id",
    ]
    assert len(frame) == 1
    row = frame.iloc[0]
    assert row["key"] == "signal.buy"
    assert row["text"] == "突破"
    assert row["level"] == "info"
    assert row["symbol"] == "MSG"
    assert str(frame["seq"].dtype) == "Int64"


def test_empty_result_user_messages_keeps_numeric_dtype() -> None:
    """一条消息都没有时, 数值列仍是 Int64, 便于 concat 多份结果."""

    class _QuietStrategy(Strategy):
        def on_bar(self, bar: Bar) -> None:
            return None

    frame = run_backtest(
        data=_build_data(),
        strategy=_QuietStrategy,
        symbols="MSG",
        initial_cash=100000.0,
        show_progress=False,
        commission_rate=0.0,
        stamp_tax_rate=0.0,
        transfer_fee_rate=0.0,
        min_commission=0.0,
        lot_size=1,
    ).user_messages
    assert len(frame) == 0
    assert [str(frame[column].dtype) for column in ("seq", "ts", "timestamp_ms")] == [
        "Int64",
        "Int64",
        "Int64",
    ]
    assert str(frame["key"].dtype) == "object"


def test_indicator_slot_message_carries_script_id_as_owner() -> None:
    """指标脚本里的 notify, owner_strategy_id 是脚本自己的 id.

    文档（``docs/zh/guide/custom_indicator.md``）承诺指标脚本可以发用户消息且
    归属为脚本 id；slot 实例的 emitter 由 ``_attach_notify_emitter`` 一起挂上，
    这条用例盯住"挂上了但 owner 写错"的回归。
    """

    class _SlotNotifier(Indicator, id="slot_notifier"):
        def on_bar(self, bar: Bar) -> None:
            if bar.close == 10.5:
                self.notify("slot.hit", "指标脚本消息")

    class _PassiveMain(Strategy):
        def on_bar(self, bar: Bar) -> None:
            return None

    result = run_backtest(
        data=_build_data(),
        strategy=_PassiveMain,
        symbols="MSG",
        initial_cash=100000.0,
        show_progress=False,
        commission_rate=0.0,
        stamp_tax_rate=0.0,
        transfer_fee_rate=0.0,
        min_commission=0.0,
        lot_size=1,
        indicators=[_SlotNotifier],
    )
    frame = result.user_messages
    assert len(frame) == 1
    row = frame.iloc[0]
    assert row["key"] == "slot.hit"
    assert row["owner_strategy_id"] == "slot_notifier"


def test_notify_in_on_start_reaches_stream_after_first_event() -> None:
    """on_start 里的多条 notify 挂起到首个引擎事件之后, 按序补发."""

    class _StartNotifyStrategy(Strategy):
        def on_start(self) -> None:
            self.notify("session.first", "启动一")
            self.notify("session.second", "启动二")

        def on_bar(self, bar: Bar) -> None:
            if bar.close == 10.5:
                self.notify("bar.mid", "盘中")

    events: list[BacktestStreamEvent] = []
    run_backtest(
        data=_build_data(),
        strategy=_StartNotifyStrategy,
        symbols="MSG",
        initial_cash=100000.0,
        show_progress=False,
        commission_rate=0.0,
        stamp_tax_rate=0.0,
        transfer_fee_rate=0.0,
        min_commission=0.0,
        lot_size=1,
        on_event=events.append,
        stream_batch_size=1,
        stream_max_buffer=128,
    )
    user_events = [event for event in events if event["event_type"] == "user_event"]
    # 挂起的两条先于盘中那条, 顺序与 emit 顺序一致
    assert [event["payload"]["key"] for event in user_events] == [
        "session.first",
        "session.second",
        "bar.mid",
    ]
    # 挂起的事件不能跑到首个引擎事件前面: 首个引擎事件之后紧跟这两条
    first_engine_index = next(
        index
        for index, event in enumerate(events)
        if event["event_type"] != "user_event"
    )
    assert [
        event["payload"]["key"] for event in events[first_engine_index + 1 :][:2]
    ] == ["session.first", "session.second"]
    # seq 严格递增且不重复: 补发与引擎事件共用同一计数器
    seqs = [int(event["seq"]) for event in events]
    assert seqs == sorted(seqs)
    assert len(set(seqs)) == len(seqs)
    assert all(event["run_id"] for event in user_events)
