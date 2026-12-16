"""Lightweight streaming indicator sink for live sessions.

Unlike the backtest :class:`IndicatorRecorder`, this sink never accumulates
points in memory — a live session is a long-running process and unbounded
accumulation would leak. It only emits ``indicator_point`` / ``indicator_snapshot``
stream events (via an ``on_event`` callback) so a frontend can draw indicators
incrementally, and returns an empty payload for the batch-oriented API.
"""

import json
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..backtest import BacktestStreamEvent
from ..chart import (
    bar_end_ns,
    normalize_group_role,
    normalize_meta_json,
    normalize_pane_index,
    normalize_render_type,
    normalize_scale_group,
    timestamp_ms_from_ns,
    timestamp_to_ms_and_ns,
)
from ..indicator_identity import normalize_freq_label
from ..indicator_recording import (
    SeriesFreqRegistry,
    SeriesKeyRegistry,
    all_items_confirmed,
    drawing_event_payload,
    reset_event_payload,
    snapshot_phase,
    stamp_snapshot_items,
)

# 用户消息出口的签名: (symbol, level, payload) -> None.
# Strategy._notify_emitter 与 LiveRunner 注入的出口都是这个形状, 共用一处定义.
NotifyEmitter = Callable[[Optional[str], str, Dict[str, str]], None]


class StreamingIndicatorSink:
    """An :class:`akquant.IndicatorSink` that streams without accumulating.

    :param on_event: Callback receiving fully-formed indicator stream events.
    :param run_id: Stable run id stamped onto every emitted event.
    """

    def __init__(
        self,
        on_event: Callable[[BacktestStreamEvent], None],
        *,
        run_id: str = "live",
    ) -> None:
        self._on_event = on_event
        self._run_id = str(run_id)
        self._seq = 0
        self._pending: Dict[Tuple[str, str, int, int], List[Dict[str, Any]]] = {}
        # 只存 (owner, key) 登记表, 规模与声明数同阶, 不随点数增长
        self._series_registry = SeriesKeyRegistry()
        # 每个 (owner, key) 已定的驱动周期, 同样只随声明数增长; 重建标记不清它
        self._freq_registry = SeriesFreqRegistry()

    def declare(self, owner_strategy_id: str, indicator_key: str) -> None:
        """登记一个将要上报的 ``(owner, key)``, 供流消息提前算出 series_key."""
        self._series_registry.register(owner_strategy_id, indicator_key)

    def _emit(
        self,
        event_type: str,
        symbol: Optional[str],
        payload: Dict[str, str],
        ts: int,
        *,
        level: str = "info",
    ) -> None:
        self._seq += 1
        event: BacktestStreamEvent = {
            "run_id": self._run_id,
            "seq": self._seq,
            "ts": ts,
            "event_type": event_type,
            "symbol": None if symbol is None else str(symbol),
            "level": str(level),
            "payload": {str(k): str(v) for k, v in payload.items()},
        }
        self._on_event(event)

    def emit_user_event(
        self, symbol: Optional[str], level: str, payload: Dict[str, str]
    ) -> None:
        """发一条用户消息, 与指标点共用同一个 seq 计数器.

        事件体的 ``level`` 以 ``level`` 参数为准, 不从 ``payload`` 里再读一次,
        保证顶层字段只有一个来源; ``ts`` 取 ``payload["timestamp"]`` (ns 字符串),
        解析失败回落 0.
        """
        try:
            ts = int(str(payload.get("timestamp", "0")))
        except (TypeError, ValueError):
            ts = 0
        self._emit("user_event", symbol, payload, ts, level=level)

    def record(
        self,
        *,
        name: str,
        value: Any,
        symbol: str,
        timestamp: Any,
        owner_strategy_id: str,
        display_name: Optional[str] = None,
        pane: int = 0,
        render_type: str = "line",
        unit: Optional[str] = None,
        precision: Optional[int] = None,
        color: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
        reference_lines: Optional[list[Dict[str, Any]]] = None,
        scale_group: Optional[str] = None,
        warmup: bool = False,
        confirmed: bool = True,
        phase: str = "run",
        group: str = "",
        role: str = "",
        freq: Optional[str] = None,
        interval_start: Optional[int] = None,
    ) -> None:
        """Emit one ``indicator_point`` and buffer it for the next snapshot.

        ``freq`` 是驱动周期(1.9): ``None`` 表示基础行情周期。与回测录制器同一
        口径: 每个 ``(owner, key)`` 以首个非空周期为准, 之后的点与快照 item 都带
        它; 再给出不同的周期时忽略并告警一次。
        """
        indicator_key = str(name or "").strip()
        if not indicator_key:
            raise ValueError("indicator name cannot be empty")
        symbol_text = str(symbol or "").strip() or "_unknown"
        strategy_id = str(owner_strategy_id or "").strip() or "_default"
        pane_index = normalize_pane_index(pane)
        render = normalize_render_type(render_type)
        group_text, role_text = normalize_group_role(render, group, role)
        display = str(display_name or "").strip() or indicator_key
        meta_json = normalize_meta_json(meta)
        scale_group_norm = normalize_scale_group(scale_group)
        _, timestamp_ns = timestamp_to_ms_and_ns(timestamp)
        timestamp_ms = timestamp_ms_from_ns(bar_end_ns(timestamp_ns, interval_start))
        phase_text = str(phase or "").strip() or "run"
        # 颜色(1.12): 与回测录制器同一口径, 未声明为空串, 由消费方取默认色
        color_text = str(color or "").strip()
        freq_text = self._freq_registry.settle(
            strategy_id, indicator_key, normalize_freq_label(freq)
        )
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            numeric_value = float("nan")

        self._series_registry.register(strategy_id, indicator_key)
        self._emit(
            "indicator_point",
            None if symbol_text == "_unknown" else symbol_text,
            {
                "owner_strategy_id": strategy_id,
                "indicator_key": indicator_key,
                "series_key": self._series_registry.series_key(
                    strategy_id, indicator_key
                ),
                "display_name": display,
                "pane": str(pane_index),
                "render_type": render,
                "symbol": symbol_text,
                "timestamp": str(timestamp_ns),
                "timestamp_ms": str(timestamp_ms),
                "value": repr(numeric_value),
                "warmup": str(bool(warmup)).lower(),
                "confirmed": str(bool(confirmed)).lower(),
                "phase": phase_text,
                "scale_group": scale_group_norm,
                "group": group_text,
                "role": role_text,
                "freq": freq_text,
                "color": color_text,
                "meta_json": meta_json,
            },
            timestamp_ns,
        )
        key = (strategy_id, symbol_text, timestamp_ns, timestamp_ms)
        self._pending.setdefault(key, []).append(
            {
                "indicator_key": indicator_key,
                "display_name": display,
                "pane": pane_index,
                "render_type": render,
                "value": numeric_value,
                "warmup": bool(warmup),
                "confirmed": bool(confirmed),
                "phase": phase_text,
                "group": group_text,
                "role": role_text,
                "freq": freq_text,
                "color": color_text,
                "meta_json": meta_json,
            }
        )

    def reset_series(
        self,
        *,
        symbol: str,
        series: List[Tuple[str, str]],
        reason: str,
        timestamp: int,
    ) -> None:
        """Emit one ``indicator_reset`` marker: earlier points of these series are void.

        Called by ``Strategy.replace_history`` once per replaced symbol, before the
        rebuilt points (``phase="preload"``) are replayed. Nothing is accumulated
        here, so there is nothing to drop.
        """
        symbol_text = str(symbol or "").strip() or "_unknown"
        self._emit(
            "indicator_reset",
            None if symbol_text == "_unknown" else symbol_text,
            reset_event_payload(
                self._series_registry, symbol_text, series, reason, timestamp
            ),
            int(timestamp),
        )

    def record_drawing(self, *, op: str, drawing: Dict[str, Any]) -> None:
        """Emit one ``indicator_drawing`` event; like points, nothing is accumulated."""
        payload = drawing_event_payload(op, drawing)
        symbol = str(drawing.get("symbol", ""))
        self._emit(
            "indicator_drawing",
            None if symbol in ("", "*") else symbol,
            payload,
            int(payload["timestamp"]),
        )

    def flush_stream_snapshot(self) -> None:
        """Emit an ``indicator_snapshot`` per buffered callback cycle."""
        if not self._pending:
            return
        for (strategy_id, symbol_text, timestamp_ns, timestamp_ms), items in list(
            self._pending.items()
        ):
            stamp_snapshot_items(self._series_registry, strategy_id, items)
            self._emit(
                "indicator_snapshot",
                None if symbol_text == "_unknown" else symbol_text,
                {
                    "owner_strategy_id": strategy_id,
                    "symbol": symbol_text,
                    "timestamp": str(timestamp_ns),
                    "timestamp_ms": str(timestamp_ms),
                    "indicator_count": str(len(items)),
                    "confirmed": all_items_confirmed(items),
                    "phase": snapshot_phase(items),
                    "items_json": json.dumps(
                        items, ensure_ascii=False, sort_keys=True, default=str
                    ),
                },
                timestamp_ns,
            )
        self._pending.clear()

    def build_payload(self) -> Dict[str, List[Dict[str, Any]]]:
        """Return an empty payload — this sink does not accumulate points."""
        return {"definitions": [], "instances": [], "points": []}

    def set_stream_emitter(
        self,
        stream_emitter: Optional[
            Callable[[str, Optional[str], str, Dict[str, str]], None]
        ],
    ) -> None:
        """Ignore the emitter; this sink emits via ``on_event`` (protocol compat)."""
        return None


class UserMessageStreamSink:
    """只发用户消息的流出口; 与指标点不共享 seq 时使用.

    内部持一个独立的 :class:`StreamingIndicatorSink`, 由它负责事件体与时间戳
    解析; 独立实例即独立 ``seq`` 计数器, 与实盘指标流互不干扰.
    """

    def __init__(
        self, on_event: Callable[[BacktestStreamEvent], None], *, run_id: str = "live"
    ) -> None:
        self._sink = StreamingIndicatorSink(on_event, run_id=run_id)

    def emit(self, symbol: Optional[str], level: str, payload: Dict[str, str]) -> None:
        """发一条 user_event, 用自己的 seq 计数器."""
        self._sink.emit_user_event(symbol, level, payload)
