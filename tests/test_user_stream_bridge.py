"""用户消息桥接：事件到前端消息."""

from typing import Any, cast

from akquant import (
    STREAM_SCHEMA_VERSION,
    BacktestStreamEvent,
    is_user_stream_event,
    to_user_message,
)

_EVENT_TS = 1_700_000_000_000_000_000
_EVENT_TS_MS = 1_700_000_000_000
# 与事件 ts 刻意不同, 这样"取 payload 的 timestamp_ms"与"拿 ts 换算"两种实现
# 会给出不同结果, 优先级一旦写反立刻失败。
_PAYLOAD_TS_MS = "1755000000000"


def _event(**overrides: Any) -> BacktestStreamEvent:
    """构造一条 user_event 流事件，允许覆盖任意字段."""
    event: dict[str, Any] = {
        "run_id": "run-1",
        "seq": 7,
        "ts": _EVENT_TS,
        "event_type": "user_event",
        "symbol": "600000.SH",
        "level": "warn",
        "payload": {
            "key": "risk.drawdown",
            "text": "回撤超过阈值",
            "level": "warn",
            "owner_strategy_id": "slot-a",
            "timestamp": str(_EVENT_TS),
            "timestamp_ms": _PAYLOAD_TS_MS,
            "data": '{"drawdown": 0.12}',
        },
    }
    event.update(overrides)
    return cast(BacktestStreamEvent, event)


def _without(event: BacktestStreamEvent, *keys: str) -> BacktestStreamEvent:
    """复制一份事件并去掉指定键（模拟缺字段的旧事件）."""
    return cast(BacktestStreamEvent, {k: v for k, v in event.items() if k not in keys})


def test_is_user_stream_event() -> None:
    """只认 event_type 为 user_event 的事件."""
    assert is_user_stream_event(_event())
    assert not is_user_stream_event(_event(event_type="order"))


def test_is_user_stream_event_rejects_non_mapping() -> None:
    """非映射事件不得抛 AttributeError, 按"不是用户消息"处理."""
    assert is_user_stream_event(cast(BacktestStreamEvent, object())) is False


def test_to_user_message_shapes_envelope() -> None:
    """消息信封字段与 1.14 协议一致."""
    message = to_user_message(_event())
    assert message is not None
    assert message["channel"] == "user"
    assert message["type"] == "event"
    assert message["run_id"] == "run-1"
    assert message["seq"] == 7
    assert message["ts"] == _EVENT_TS
    assert message["symbol"] == "600000.SH"
    assert message["level"] == "warn"
    assert message["schema_version"] == STREAM_SCHEMA_VERSION == "1.14"
    assert message["message"] == {
        "key": "risk.drawdown",
        "text": "回撤超过阈值",
        "data": {"drawdown": 0.12},
        "owner_strategy_id": "slot-a",
        "timestamp_ms": 1755000000000,
    }
    # payload 的 timestamp_ms 优先于事件 ts 换算, 两者在 fixture 里不同
    assert message["message"]["timestamp_ms"] != _EVENT_TS_MS


def test_to_user_message_keeps_unparseable_data_as_text() -> None:
    """Data 不是 JSON 时原样保留为字符串."""
    message = to_user_message(
        _event(payload={**_event()["payload"], "data": "not-json"})
    )
    assert message is not None
    assert message["message"]["data"] == "not-json"


def test_to_user_message_data_absent_or_empty_is_none() -> None:
    """notify(data=None) 落成 data="", 与缺 data 键一样给出 None."""
    for data in ("", None):
        message = to_user_message(_event(payload={**_event()["payload"], "data": data}))
        assert message is not None
        assert message["message"]["data"] is None

    payload_without_data = dict(_event()["payload"])
    payload_without_data.pop("data")
    message = to_user_message(_event(payload=payload_without_data))
    assert message is not None
    assert message["message"]["data"] is None


def test_to_user_message_normalizes_unknown_symbol() -> None:
    """空串与实盘的 _unknown 都归一成 None."""
    for symbol in ("", "_unknown", None):
        message = to_user_message(_event(symbol=symbol))
        assert message is not None
        assert message["symbol"] is None


def test_to_user_message_survives_non_dict_payload() -> None:
    """Payload 缺失或不是 dict 时不抛异常, 字段降级为空."""
    for payload in (None, "oops"):
        message = to_user_message(_event(payload=payload))
        assert message is not None
        assert message["message"]["key"] == ""
        assert message["message"]["text"] == ""
        assert message["message"]["data"] is None
        assert message["message"]["timestamp_ms"] == _EVENT_TS_MS

    event = _event()
    message = to_user_message(_without(event, "payload"))
    assert message is not None
    assert message["message"]["timestamp_ms"] == _EVENT_TS_MS


def test_to_user_message_returns_none_for_other_event_types() -> None:
    """非 user_event 一律返回 None."""
    assert to_user_message(_event(event_type="trade")) is None


def test_to_user_message_falls_back_to_event_ts() -> None:
    """Payload 缺少 timestamp_ms 时改用事件 ts 换算."""
    for payload_override in ({"timestamp_ms": ""}, {"timestamp_ms": None}):
        event = _event(payload={**_event()["payload"], **payload_override})
        message = to_user_message(event)
        assert message is not None
        assert message["message"]["timestamp_ms"] == _EVENT_TS_MS

    payload_without_ts = dict(_event()["payload"])
    payload_without_ts.pop("timestamp_ms")
    message = to_user_message(_event(payload=payload_without_ts))
    assert message is not None
    assert message["message"]["timestamp_ms"] == _EVENT_TS_MS
