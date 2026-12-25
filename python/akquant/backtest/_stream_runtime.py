"""回测流事件运行时（事件协议、运行时配置与解析）.

从 :mod:`akquant.backtest.engine` 抽出的流运行时组件：``BacktestStreamEvent``
事件负载、``PreparedStreamRuntime`` 运行时配置，以及 ``stream_*`` 选项的解析与
事件分发封装。``engine`` 继续以原名导出这些符号，外部导入与行为不变。
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, TypedDict, cast


class BacktestStreamEvent(TypedDict):
    """Backtest stream event payload."""

    run_id: str
    seq: int
    ts: int
    event_type: str
    symbol: Optional[str]
    level: str
    payload: Dict[str, str]


@dataclass
class PreparedStreamRuntime:
    """Prepared stream runtime components shared by backtest/checkpoint resume."""

    stream_on_event: Optional[Callable[[BacktestStreamEvent], None]]
    indicator_stream_emitter: Optional[
        Callable[[str, Optional[str], str, Dict[str, str]], None]
    ]
    indicator_stream_point_interval: int
    indicator_stream_snapshot_interval: int
    event_stats_snapshot: Dict[str, Any]
    stream_progress_interval: int
    stream_equity_interval: int
    stream_batch_size: int
    stream_max_buffer: int
    stream_error_mode: str
    stream_mode: str
    user_stream_emitter: Callable[[Optional[str], str, Dict[str, str]], None]
    user_message_records: List[Dict[str, Any]]


def _parse_positive_int_option(name: str, value: Any) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return parsed


def _parse_stream_error_mode(value: Any) -> str:
    mode = str(value).strip().lower()
    if mode not in {"continue", "fail_fast"}:
        raise ValueError("stream_error_mode must be 'continue' or 'fail_fast'")
    return mode


def _parse_stream_mode(value: Any) -> str:
    mode = str(value).strip().lower()
    if mode not in {"observability", "audit"}:
        raise ValueError("stream_mode must be 'observability' or 'audit'")
    return mode


def _noop_stream_event_handler(_event: BacktestStreamEvent) -> None:
    return None


def _prepare_stream_runtime(
    *,
    on_event: Optional[Callable[[BacktestStreamEvent], None]],
    kwargs: Dict[str, Any],
    owner_strategy_id: Optional[str] = None,
    patch_owner_strategy_id: bool = False,
) -> PreparedStreamRuntime:
    stream_on_event = on_event
    internal_stream_callback = kwargs.pop("_stream_on_event", None)
    if internal_stream_callback is not None and stream_on_event is not None:
        raise TypeError("on_event and _stream_on_event cannot be provided together")
    if internal_stream_callback is not None:
        stream_on_event = internal_stream_callback
    if stream_on_event is not None and not callable(stream_on_event):
        raise TypeError("on_event must be callable when provided")
    if stream_on_event is None:
        stream_on_event = _noop_stream_event_handler
    original_stream_handler = stream_on_event
    # 性能: 无真实消费者(仅 noop)时, 引擎每笔 order/trade 仍跨回 Python 跑
    # wrapped_stream_on_event 再丢弃(实测约占总耗时 20%). 返回 None 让下游守卫
    # 跳过 set_stream_callback, emit_stream_event 无回调时本就 early-return.
    # 代价: 非-streaming 回测 result._event_stats 为空(该字段是 streaming
    # 可观测性特性, 无消费者时无意义).
    has_stream_consumer = original_stream_handler is not _noop_stream_event_handler
    indicator_stream_point_interval = _parse_positive_int_option(
        "indicator_stream_point_interval",
        kwargs.pop("indicator_stream_point_interval", 1),
    )
    indicator_stream_snapshot_interval = _parse_positive_int_option(
        "indicator_stream_snapshot_interval",
        kwargs.pop("indicator_stream_snapshot_interval", 1),
    )
    event_stats_snapshot: Dict[str, Any] = {}
    stream_state: Dict[str, Any] = {
        "run_id": None,
        "last_rust_seq": 0,
        "seq_offset": 0,
        "indicator_point_seen": 0,
        "indicator_snapshot_seen": 0,
    }
    # 用户消息在 on_start 里发时, 引擎的 started 事件还没到, run_id 未知, 先挂这里,
    # 由第一个到达的引擎事件按序补发。只放闭包变量: 它是"本次运行"的生命周期状态,
    # 混进 stream_state 会让取号/清空出现两套写法。
    pending_user_events: List[Dict[str, Any]] = []

    def _next_stream_seq() -> int:
        """取本会话流事件的下一个 seq; 引擎事件与挂起补发共用同一计数."""
        next_offset = int(stream_state["seq_offset"]) + 1
        stream_state["seq_offset"] = next_offset
        return int(stream_state["last_rust_seq"]) + next_offset

    def wrapped_stream_on_event(event: BacktestStreamEvent) -> None:
        nonlocal pending_user_events
        forwarded_event: Dict[str, Any] = dict(event)
        event_type = str(forwarded_event.get("event_type", ""))
        if event_type == "finished":
            payload_obj = forwarded_event.get("payload", {})
            if isinstance(payload_obj, dict):
                for key in (
                    "processed_events",
                    "dropped_event_count",
                    "callback_error_count",
                    "backpressure_policy",
                    "stream_mode",
                    "sampling_enabled",
                    "sampling_rate",
                    "reason",
                ):
                    if key in payload_obj:
                        event_stats_snapshot[key] = payload_obj.get(key)
        if patch_owner_strategy_id and owner_strategy_id is not None:
            if event_type in {"order", "trade", "risk"}:
                payload_obj = forwarded_event.get("payload", {})
                if isinstance(payload_obj, dict):
                    current_owner = payload_obj.get("owner_strategy_id")
                    if current_owner is None or str(current_owner) == "":
                        patched_payload = dict(payload_obj)
                        patched_payload["owner_strategy_id"] = owner_strategy_id
                        forwarded_event["payload"] = cast(
                            Dict[str, str], patched_payload
                        )
        run_id = forwarded_event.get("run_id")
        if run_id is not None and str(run_id):
            normalized_run_id = str(run_id)
            stream_state["run_id"] = normalized_run_id
            event_stats_snapshot["run_id"] = normalized_run_id
        raw_seq = int(forwarded_event.get("seq", 0))
        forwarded_event["seq"] = raw_seq + int(stream_state["seq_offset"])
        stream_state["last_rust_seq"] = raw_seq
        original_stream_handler(cast(BacktestStreamEvent, forwarded_event))
        if pending_user_events:
            for pending_event in pending_user_events:
                pending_event["run_id"] = str(stream_state.get("run_id") or "")
                pending_event["seq"] = _next_stream_seq()
                original_stream_handler(cast(BacktestStreamEvent, pending_event))
            pending_user_events = []

    user_message_records: List[Dict[str, Any]] = []
    user_message_seq = 0

    def emit_user_stream_event(
        symbol: Optional[str], level: str, payload: Dict[str, str]
    ) -> None:
        """用户消息：先记录（结果访问器用），有消费者时再转发到流."""
        nonlocal user_message_seq
        user_message_seq += 1
        try:
            event_ts = int(str(payload.get("timestamp", "0")))
        except (TypeError, ValueError):
            event_ts = 0
        user_message_records.append(
            {
                "seq": user_message_seq,
                "ts": event_ts,
                "timestamp_ms": event_ts // 1_000_000,
                "symbol": symbol,
                "level": str(level),
                "key": str(payload.get("key", "")),
                "text": str(payload.get("text", "")),
                "data": str(payload.get("data", "")),
                "owner_strategy_id": str(payload.get("owner_strategy_id", "")),
            }
        )
        # 显式守卫: 没有消费者时到此为止, 不组事件也不取号。不要靠"run_id 已存在
        # 就说明有消费者"这一隐式不变式——日后任何向 stream_state["run_id"] 写值
        # 的地方都会让消息静默发给 noop 回调, 并白白推进流的 seq。
        if not has_stream_consumer:
            return
        event: Dict[str, Any] = {
            "run_id": "",
            "seq": 0,
            "ts": event_ts,
            "event_type": "user_event",
            "symbol": None if symbol is None else str(symbol),
            "level": str(level),
            "payload": {str(key): str(value) for key, value in payload.items()},
        }
        run_id = stream_state.get("run_id")
        if not run_id:
            # on_start 早于引擎的 started 事件发生: 挂起, run_id 确定后按序补发。
            pending_user_events.append(event)
            return
        event["run_id"] = str(run_id)
        event["seq"] = _next_stream_seq()
        original_stream_handler(cast(BacktestStreamEvent, event))

    def emit_indicator_stream_event(
        event_type: str,
        symbol: Optional[str],
        level: str,
        payload: Dict[str, str],
    ) -> None:
        run_id = stream_state.get("run_id")
        if not run_id:
            return
        if event_type == "indicator_point":
            stream_state["indicator_point_seen"] = (
                int(stream_state["indicator_point_seen"]) + 1
            )
            if (
                int(stream_state["indicator_point_seen"])
                % indicator_stream_point_interval
                != 0
            ):
                return
        elif event_type == "indicator_snapshot":
            stream_state["indicator_snapshot_seen"] = (
                int(stream_state["indicator_snapshot_seen"]) + 1
            )
            if (
                int(stream_state["indicator_snapshot_seen"])
                % indicator_stream_snapshot_interval
                != 0
            ):
                return
        try:
            event_ts = int(str(payload.get("timestamp", "0")))
        except (TypeError, ValueError):
            event_ts = 0
        original_stream_handler(
            cast(
                BacktestStreamEvent,
                {
                    "run_id": str(run_id),
                    "seq": _next_stream_seq(),
                    "ts": event_ts,
                    "event_type": str(event_type),
                    "symbol": None if symbol is None else str(symbol),
                    "level": str(level),
                    "payload": {str(key): str(value) for key, value in payload.items()},
                },
            )
        )

    stream_progress_interval = _parse_positive_int_option(
        "stream_progress_interval", kwargs.pop("stream_progress_interval", 1)
    )
    stream_equity_interval = _parse_positive_int_option(
        "stream_equity_interval", kwargs.pop("stream_equity_interval", 1)
    )
    stream_batch_size = _parse_positive_int_option(
        "stream_batch_size", kwargs.pop("stream_batch_size", 1)
    )
    stream_max_buffer = _parse_positive_int_option(
        "stream_max_buffer", kwargs.pop("stream_max_buffer", 1024)
    )
    stream_error_mode = _parse_stream_error_mode(
        kwargs.pop("stream_error_mode", "continue")
    )
    stream_mode = _parse_stream_mode(kwargs.pop("stream_mode", "observability"))
    if "legacy_execution_policy_compat" in kwargs:
        raise TypeError(
            "legacy_execution_policy_compat is no longer supported; "
            "please use fill_policy"
        )
    return PreparedStreamRuntime(
        stream_on_event=wrapped_stream_on_event if has_stream_consumer else None,
        indicator_stream_emitter=emit_indicator_stream_event,
        indicator_stream_point_interval=indicator_stream_point_interval,
        indicator_stream_snapshot_interval=indicator_stream_snapshot_interval,
        event_stats_snapshot=event_stats_snapshot,
        stream_progress_interval=stream_progress_interval,
        stream_equity_interval=stream_equity_interval,
        stream_batch_size=stream_batch_size,
        stream_max_buffer=stream_max_buffer,
        stream_error_mode=stream_error_mode,
        stream_mode=stream_mode,
        user_stream_emitter=emit_user_stream_event,
        user_message_records=user_message_records,
    )
