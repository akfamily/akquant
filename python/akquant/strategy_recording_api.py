"""策略指标记录与标的分辨 mixin.

从 ``strategy.py`` 拆出, 由 :class:`akquant.strategy.Strategy` 继承: 手写指标点记录
(``record_indicator`` 及内部 ``_record_indicator_point``/``_sink_accepts``) 与当前
标的/记录时间戳的分辨 (``_resolve_symbol``/``_resolve_record_timestamp``)。实现仍在
``strategy_recording.py`` / ``strategy_trading_api.py``。
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from .strategy_recording import (
    record_indicator as _record_indicator_impl,
)
from .strategy_recording import (
    record_indicator_point as _record_indicator_point_impl,
)
from .strategy_recording import (
    resolve_record_timestamp as _resolve_record_timestamp_impl,
)
from .strategy_recording import sink_accepts as _sink_accepts_impl
from .strategy_trading_api import (
    resolve_symbol as _resolve_symbol_impl,
)


class _RecordingMixin:
    """指标点记录与标的分辨 (公开 API 的 mixin 宿主)."""

    def _resolve_symbol(self, symbol: Optional[str] = None) -> str:
        return _resolve_symbol_impl(self, symbol)

    def _resolve_record_timestamp(self) -> int:
        """Resolve the current runtime timestamp for indicator recording."""
        return _resolve_record_timestamp_impl(
            self,
        )

    def record_indicator(
        self,
        name: str,
        value: Any,
        symbol: Optional[str] = None,
        *,
        timestamp: Optional[Any] = None,
        display_name: Optional[str] = None,
        pane: int = 0,
        render_type: str = "line",
        unit: Optional[str] = None,
        precision: Optional[int] = None,
        color: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
        reference_lines: Optional[list[Dict[str, Any]]] = None,
        scale_group: Optional[str] = None,
        freq: Optional[str] = None,
        warmup: bool = False,
        confirmed: bool = True,
    ) -> None:
        """Record one indicator point for downstream visualization and export.

        :param freq: 该点所属指标的驱动周期: ``None``(默认)表示基础行情周期,
            否则写 ``subscribe_bars`` 的标签(如 ``"1d"``、``"5min"``)。同一
            ``(owner, key)`` 只记首个非空值, 与 ``display_name``/``pane`` 同口径。
            它落到 ``indicator_definitions`` 的 ``freq`` 列与流事件的 ``freq`` 字段,
            复盘端据此分开渲染分钟页与日线页(见
            ``build_review_payload(indicator_freqs=...)``)。手写的点不需要周期
            信息时保持默认即可。
        :param confirmed: False 表示未闭合窗口上的临时值: 只走流事件不进
            DataFrame / export, 前端按同
            ``(owner_strategy_id, indicator_key, symbol, timestamp)`` 用后来的
            确认点覆盖。
        :raises ValueError: ``render_type="candle"`` —— K 线形态的四个分量必须
            成组, 只能经 ``self.I(outputs=("open","high","low","close"),
            render_type="candle")`` 声明
        """
        _record_indicator_impl(
            self,
            name,
            value,
            symbol,
            timestamp=timestamp,
            display_name=display_name,
            pane=pane,
            render_type=render_type,
            unit=unit,
            precision=precision,
            color=color,
            meta=meta,
            reference_lines=reference_lines,
            scale_group=scale_group,
            freq=freq,
            warmup=warmup,
            confirmed=confirmed,
        )

    def _record_indicator_point(
        self,
        name: str,
        value: Any,
        symbol: Optional[str] = None,
        *,
        timestamp: Optional[Any] = None,
        display_name: Optional[str] = None,
        pane: int = 0,
        render_type: str = "line",
        unit: Optional[str] = None,
        precision: Optional[int] = None,
        color: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
        reference_lines: Optional[list[Dict[str, Any]]] = None,
        scale_group: Optional[str] = None,
        freq: Optional[str] = None,
        warmup: bool = False,
        confirmed: bool = True,
        group: str = "",
        role: str = "",
        interval_start: Optional[int] = None,
    ) -> None:
        """``record_indicator`` 的实现, 另收 candle 分量的 ``group``/``role``.

        ``self.I`` 的自动上报直接走这里(candle 只能由它产生)。sink 不接受
        ``group``/``role``(1.5 版协议)时不传这两个字段, 并把 candle 降级为
        ``line``: 缺了组名的分量拼不成 K 线, 四条独立的线是最接近的可用表达。
        """
        _record_indicator_point_impl(
            self,
            name,
            value,
            symbol,
            timestamp=timestamp,
            display_name=display_name,
            pane=pane,
            render_type=render_type,
            unit=unit,
            precision=precision,
            color=color,
            meta=meta,
            reference_lines=reference_lines,
            scale_group=scale_group,
            freq=freq,
            warmup=warmup,
            confirmed=confirmed,
            group=group,
            role=role,
            interval_start=interval_start,
        )

    def _sink_accepts(self, recorder: Any, keyword: str) -> bool:
        """sink.record 是否接受某个关键字(显式参数或 **kwargs); 按 sink 缓存.

        ``IndicatorSink`` 协议在 1.3 版加了 ``confirmed``、1.4 版加了 ``phase``、
        1.6 版加了 ``group``/``role``,
        但按旧协议签名实现的第三方 sink 仍然合法, 不能因为一个新增关键字让它们
        首次记录就 TypeError。
        """
        return _sink_accepts_impl(
            self,
            recorder,
            keyword,
        )
