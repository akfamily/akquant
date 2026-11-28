"""Strategy.replace_history 在指标流里的表现: 重建标记 + 回放点 + 实时点.

行情与新历史的构造同 ``test_replace_history.py``: 第 ``m`` 分钟主标的收盘
``10 + m``, 新历史收盘 ``100 + m``。
"""

from typing import Any, Dict, List, Optional

import akquant as aq
import numpy as np
import pandas as pd
import pytest
from akquant import AssetType, Instrument, Strategy, run_live
from akquant.akquant import Bar
from akquant.indicator_recording import IndicatorRecorder
from akquant.indicator_stream import (
    is_indicator_stream_event,
    to_indicator_message,
    to_indicator_messages,
)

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


def _ts(minute: int) -> int:
    return int((BASE + pd.Timedelta(minutes=minute)).value)


def _bar(close: float, minute: int, symbol: str = SYM) -> Bar:
    return Bar(
        timestamp=_ts(minute),
        open=close,
        high=close + 0.5,
        low=close - 0.5,
        close=close,
        volume=1000.0,
        symbol=symbol,
    )


def _live_bars(count: int) -> List[Bar]:
    bars: List[Bar] = []
    for minute in range(count):
        bars.append(_bar(10.0 + minute, minute))
        bars.append(_bar(50.0 + minute, minute, OTHER))
    return bars


def _new_bars(minutes: range) -> List[Bar]:
    return [_bar(100.0 + minute, minute) for minute in minutes]


def _run(strategy: Any, **kwargs: Any) -> Any:
    run_live(
        strategy_cls=strategy,
        instruments=[_instrument(SYM), _instrument(OTHER)],
        broker="replay",
        trading_mode="paper",
        gateway_options={"bars": _live_bars(6), "freq": "1min"},
        cash=1_000_000.0,
        show_progress=False,
        duration="60s",
        **kwargs,
    )
    return strategy


def _sma_factory() -> Any:
    return aq.SMA(3)


def _macd_factory() -> Any:
    return aq.MACD(2, 3, 2)


class _Plotted(Strategy):
    """SMA(3) 画图; 主标的第 3 分钟的 on_bar 里换成 10:01～10:04 的新历史."""

    replace = True

    def on_start(self) -> None:
        self.sma = self.I(factory=_sma_factory, name="sma3", plot=True)

    def on_bar(self, bar: Bar) -> None:
        if self.replace and bar.symbol == SYM and int(bar.timestamp) == _ts(3):
            self.replace_history(_new_bars(range(4)))


class _ManySeries(_Plotted):
    def on_start(self) -> None:
        super().on_start()
        self.macd = self.I(
            factory=_macd_factory,
            name="macd",
            outputs=("dif", "dea", "hist"),
            plot=True,
        )
        self.hidden = self.I(factory=_sma_factory, name="hidden")
        self.other_only = self.I(
            aq.SMA(2), name="other_only", symbols=[OTHER], plot=True
        )


def _messages(events: List[Any]) -> List[Dict[str, Any]]:
    return to_indicator_messages(events)


def _resets(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [message for message in messages if message["type"] == "reset"]


def test_reset_marker_shape_and_schema_version() -> None:
    """R15/R16: 每个被替换标的一条 type="reset", 带受影响的 series_keys."""
    events: List[Any] = []
    _run(_ManySeries(), on_event=events.append)
    messages = _messages(events)
    resets = _resets(messages)
    assert len(resets) == 1
    reset = resets[0]
    assert reset["channel"] == "indicator"
    assert reset["symbol"] == SYM
    assert reset["reason"] == "replace_history"
    # 只含画图的、与该标的有关的声明; 多值指标按分量展开
    assert reset["series_keys"] == ["sma3", "macd.dif", "macd.dea", "macd.hist"]
    assert [entry["indicator_key"] for entry in reset["series"]] == reset["series_keys"]
    assert {entry["series_key"] for entry in reset["series"]} == set(
        reset["series_keys"]
    )
    assert len({entry["owner_strategy_id"] for entry in reset["series"]}) == 1
    assert reset["schema_version"] == aq.STREAM_SCHEMA_VERSION == "1.8"
    assert isinstance(reset["seq"], int) and reset["run_id"]
    raw = [event for event in events if event["event_type"] == "indicator_reset"]
    assert len(raw) == 1 and is_indicator_stream_event(raw[0])
    assert to_indicator_message(raw[0]) == reset


def test_stream_order_is_marker_then_replayed_points_then_live_points() -> None:
    """R13/R15: 旧口径的点与快照 → 重建标记 → 回放点(preload) → 实时点(run)."""
    events: List[Any] = []
    _run(_Plotted(), on_event=events.append)
    messages = [m for m in _messages(events) if m["symbol"] == SYM]
    kinds: List[Any] = []
    for message in messages:
        if message["type"] == "reset":
            kinds.append("reset")
        elif message["type"] == "point":
            point = message["indicator"]
            kinds.append(
                (
                    "point",
                    point["phase"],
                    (point["timestamp"] - _ts(0)) // 60_000_000_000,
                    point["value"],
                )
            )
        else:
            snapshot = message["snapshot"]
            kinds.append(
                (
                    "snapshot",
                    snapshot["phase"],
                    (snapshot["timestamp"] - _ts(0)) // 60_000_000_000,
                )
            )
    old = [np.mean([10.0, 11.0, 12.0]), np.mean([11.0, 12.0, 13.0])]
    new = [np.mean([100.0, 101.0, 102.0]), np.mean([101.0, 102.0, 103.0])]
    live = [np.mean([102.0, 103.0, 14.0]), np.mean([103.0, 14.0, 15.0])]
    assert kinds == [
        ("point", "run", 2, pytest.approx(old[0])),
        ("snapshot", "run", 2),
        ("point", "run", 3, pytest.approx(old[1])),
        # 调用发生在第 3 分钟的 on_bar 里: 这一分钟旧口径的快照先发出
        ("snapshot", "run", 3),
        "reset",
        ("point", "preload", 2, pytest.approx(new[0])),
        ("snapshot", "preload", 2),
        ("point", "preload", 3, pytest.approx(new[1])),
        ("snapshot", "preload", 3),
        ("point", "run", 4, pytest.approx(live[0])),
        ("snapshot", "run", 4),
        ("point", "run", 5, pytest.approx(live[1])),
        ("snapshot", "run", 5),
    ]
    seqs = [message["seq"] for message in _messages(events)]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)


class _SlotPlotted(Strategy):
    def on_start(self) -> None:
        self.sma = self.I(factory=_sma_factory, name="sma3", plot=True)


def test_series_keys_carry_owner_prefix_when_owners_share_a_key() -> None:
    """R15: 两个 owner 用同一个指标键时, series_keys 与点一样带 owner 前缀."""
    events: List[Any] = []
    _run(
        _Plotted(),
        strategies_by_slot={"slot": _SlotPlotted()},
        on_event=events.append,
    )
    messages = _messages(events)
    resets = _resets(messages)
    assert len(resets) == 1
    point_keys = {
        m["indicator"]["series_key"]
        for m in messages
        if m["type"] == "point" and m["symbol"] == SYM
    }
    assert len(point_keys) == 2 and all(":" in key for key in point_keys)
    assert set(resets[0]["series_keys"]) == point_keys
    assert "slot:sma3" in point_keys
    by_owner = {entry["owner_strategy_id"]: entry for entry in resets[0]["series"]}
    assert by_owner["slot"] == {
        "owner_strategy_id": "slot",
        "indicator_key": "sma3",
        "series_key": "slot:sma3",
    }


def test_no_marker_without_replace_history() -> None:
    """不调用 replace_history 的会话: 流里没有重建标记, 也没有回放点."""

    class _Never(_Plotted):
        replace = False

    events: List[Any] = []
    _run(_Never(), on_event=events.append)
    assert not [e for e in events if e["event_type"] == "indicator_reset"]
    messages = _messages(events)
    assert all(
        m["indicator"]["phase"] == "run" for m in messages if m["type"] == "point"
    )


def _recorder_points(recorder: IndicatorRecorder, symbol: str) -> List[Any]:
    points = recorder.build_payload()["points"]
    return [
        ((int(p["timestamp"]) - _ts(0)) // 60_000_000_000, p["value"])
        for p in points
        if p["symbol"] == symbol and p["indicator_key"] == "sma3"
    ]


def test_accumulating_recorder_drops_superseded_points() -> None:
    """记录器(indicator_df / export_indicators 的数据来源)与流同口径.

    被替换标的的旧点删除, 留下的就是流里"标记之后"的确认点; 其他标的的点不动。
    """
    recorder = IndicatorRecorder()
    emitted: List[Any] = []

    def emitter(
        event_type: str, symbol: Optional[str], level: str, payload: Dict[str, str]
    ) -> None:
        emitted.append((event_type, symbol, payload))

    recorder.set_stream_emitter(emitter)
    _run(_Plotted(), indicator_recorder=recorder)

    assert _recorder_points(recorder, SYM) == [
        (2, pytest.approx(np.mean([100.0, 101.0, 102.0]))),
        (3, pytest.approx(np.mean([101.0, 102.0, 103.0]))),
        (4, pytest.approx(np.mean([102.0, 103.0, 14.0]))),
        (5, pytest.approx(np.mean([103.0, 14.0, 15.0]))),
    ]
    assert _recorder_points(recorder, OTHER) == [
        (minute, pytest.approx(np.mean([48.0 + minute, 49.0 + minute, 50.0 + minute])))
        for minute in range(2, 6)
    ]
    # 流里: 最后一条标记之后该标的的确认点, 与记录器留下的逐点相同
    names = [event_type for event_type, _, _ in emitted]
    marker = names.index("indicator_reset")
    assert emitted[marker][1] == SYM
    after_marker = [
        (
            (int(payload["timestamp"]) - _ts(0)) // 60_000_000_000,
            pytest.approx(float(payload["value"])),
        )
        for event_type, symbol, payload in emitted[marker + 1 :]
        if event_type == "indicator_point" and symbol == SYM
    ]
    assert _recorder_points(recorder, SYM) == after_marker


def test_bridge_ignores_malformed_reset_payload() -> None:
    """桥接: series_json 缺失或损坏时 series_keys 为空列表, 不抛异常."""
    message = to_indicator_message(
        {
            "run_id": "r",
            "seq": 7,
            "ts": 1,
            "event_type": "indicator_reset",
            "symbol": SYM,
            "level": "info",
            "payload": {"reason": "replace_history", "series_json": "{broken"},
        }
    )
    assert message is not None
    assert message["type"] == "reset"
    assert message["series_keys"] == [] and message["series"] == []
