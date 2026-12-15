"""Strategy.notify 参数校验与出口契约."""

import json
from types import SimpleNamespace
from typing import Any, cast

import pytest
from akquant import Strategy


class _PlainStrategy(Strategy):
    """没有 emitter 的最小策略."""


def test_notify_rejects_empty_key() -> None:
    """空 key 与全空白 key 都报错."""
    strategy = _PlainStrategy()
    with pytest.raises(ValueError, match="key"):
        strategy.notify("", "hello")
    with pytest.raises(ValueError, match="key"):
        strategy.notify("   ", "hello")


def test_notify_rejects_too_long_key() -> None:
    """超过 64 字符的 key 报错."""
    strategy = _PlainStrategy()
    with pytest.raises(ValueError, match="key"):
        strategy.notify("k" * 65, "hello")


def test_notify_rejects_empty_or_too_long_text() -> None:
    """空白正文与超长正文都报错."""
    strategy = _PlainStrategy()
    with pytest.raises(ValueError, match="text"):
        strategy.notify("k", "   ")
    with pytest.raises(ValueError, match="text"):
        strategy.notify("k", "x" * 4001)


def test_notify_rejects_unknown_level() -> None:
    """未知 level 报错（只认 info/warn/warning/error）."""
    strategy = _PlainStrategy()
    with pytest.raises(ValueError, match="level"):
        strategy.notify("k", "hello", level="fatal")


def test_notify_rejects_non_dict_data() -> None:
    """非 dict 的 data 报 TypeError."""
    strategy = _PlainStrategy()
    with pytest.raises(TypeError, match="data"):
        strategy.notify("k", "hello", data=["not", "a", "dict"])  # type: ignore[arg-type]


def test_notify_rejects_non_finite_data() -> None:
    """Data 里的 NaN / Infinity 不是合法 JSON，按无法序列化报 TypeError.

    ``allow_nan=True`` 会写出字面的 ``NaN`` / ``Infinity``，那不是 JSON: 严格的
    客户端（``JSON.parse``）会整条拒收，比在策略侧当场报错更难排查。
    """
    strategy = _PlainStrategy()
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(TypeError, match="data"):
            strategy.notify("k", "hello", data={"rsi": bad})


def test_notify_is_noop_without_emitter() -> None:
    """没有 emitter 时静默返回 None."""
    strategy = _PlainStrategy()
    assert strategy.notify("k", "hello") is None  # type: ignore[func-returns-value]


def test_notify_rejects_oversized_data() -> None:
    """超过 8192 字节的 data 报错，正好 8192 字节通过."""
    strategy = _PlainStrategy()
    calls: list[tuple[str | None, str, dict[str, str]]] = []
    strategy._notify_emitter = lambda symbol, level, payload: calls.append(
        (symbol, level, payload)
    )
    base = len(json.dumps({"m": ""}).encode("utf-8"))
    strategy.notify("k", "hello", data={"m": "x" * (8192 - base)})
    assert len(calls) == 1
    assert json.loads(calls[0][2]["data"]) == {"m": "x" * (8192 - base)}
    with pytest.raises(ValueError, match="data"):
        strategy.notify("k", "hello", data={"m": "x" * (8193 - base)})


def test_notify_normalizes_warning_and_builds_payload() -> None:
    """把 warning 归一为 warn，payload 各字段按契约填写."""
    strategy = _PlainStrategy()
    calls: list[tuple[str | None, str, dict[str, str]]] = []
    strategy._notify_emitter = lambda symbol, level, payload: calls.append(
        (symbol, level, payload)
    )
    strategy.notify(
        " risk.drawdown ",
        "回撤超过阈值",
        level="warning",
        symbol="600000.SH",
        data={"drawdown": 0.12},
    )
    symbol, level, payload = calls[0]
    assert symbol == "600000.SH"
    assert level == "warn"
    assert payload["key"] == "risk.drawdown"
    assert payload["text"] == "回撤超过阈值"
    assert payload["level"] == "warn"
    assert payload["owner_strategy_id"] == "_default"
    assert int(payload["timestamp_ms"]) == int(payload["timestamp"]) // 1_000_000
    assert json.loads(payload["data"]) == {"drawdown": 0.12}


def test_notify_falls_back_to_current_bar_symbol_and_timestamp() -> None:
    """未传 symbol 时取当前 bar 的标的，时间戳取当前 bar 的时间."""
    strategy = _PlainStrategy()
    strategy.current_bar = cast(
        Any,
        SimpleNamespace(symbol="600000.SH", timestamp=1_700_000_000_000_000_000),
    )
    calls: list[tuple[str | None, str, dict[str, str]]] = []
    strategy._notify_emitter = lambda symbol, level, payload: calls.append(
        (symbol, level, payload)
    )
    strategy.notify("k", "hello")
    assert calls[0][0] == "600000.SH"
    assert calls[0][2]["timestamp"] == "1700000000000000000"
    assert calls[0][2]["timestamp_ms"] == "1700000000000"


def test_notify_falls_back_to_current_tick_symbol_and_timestamp() -> None:
    """没有 bar 时标的与时间戳回落 current_tick."""
    strategy = _PlainStrategy()
    strategy.current_tick = cast(
        Any,
        SimpleNamespace(symbol="000001.SZ", timestamp=1_700_000_000_000_000_000),
    )
    calls: list[tuple[str | None, str, dict[str, str]]] = []
    strategy._notify_emitter = lambda symbol, level, payload: calls.append(
        (symbol, level, payload)
    )
    strategy.notify("k", "hello")
    assert calls[0][0] == "000001.SZ"
    assert calls[0][2]["timestamp"] == "1700000000000000000"


def test_notify_emits_none_symbol_without_market_context() -> None:
    """没有 bar/tick 时首参为 None，时间戳回退挂钟时间."""
    strategy = _PlainStrategy()
    calls: list[tuple[str | None, str, dict[str, str]]] = []
    strategy._notify_emitter = lambda symbol, level, payload: calls.append(
        (symbol, level, payload)
    )
    strategy.notify("k", "hello")
    assert calls[0][0] is None
    assert int(calls[0][2]["timestamp"]) > 0
