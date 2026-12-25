"""Strategy 指标点记录辅助（从 strategy.py 抽出）.

``Strategy.record_indicator`` / ``_record_indicator_point`` / ``_sink_accepts`` /
``_resolve_record_timestamp`` 的实现；``strategy`` 继续以同名方法调用这些函数，
行为不变。
"""

from __future__ import annotations

import inspect
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from .indicator_identity import normalize_freq_label
from .strategy_indicators import _live_subscribe_logger


def resolve_record_timestamp(self: Any) -> int:
    """Resolve the current runtime timestamp for indicator recording."""
    if self.current_bar is not None:
        return int(self.current_bar.timestamp)
    if self.current_tick is not None:
        return int(self.current_tick.timestamp)
    if self.ctx is not None:
        current_time = getattr(self.ctx, "current_time", None)
        if current_time is not None:
            return int(current_time)
    raise RuntimeError(
        "record_indicator requires an active bar/tick or context timestamp"
    )


def record_indicator(
    self: Any,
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
    if str(render_type or "").strip().lower() == "candle":
        raise ValueError(
            "record_indicator 不支持 render_type='candle': K 线形态指标请用 "
            'self.I(ind, outputs=("open", "high", "low", "close"), '
            'render_type="candle") 声明, 四个分量会自动成组上报'
        )
    self._record_indicator_point(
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


def record_indicator_point(
    self: Any,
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
    recorder = getattr(self, "_indicator_recorder", None)
    if recorder is None:
        return
    # 驱动周期只对认识 freq 的 sink 传: 1.8 及更早协议的第三方 sink 收不到, 其定义
    # 行的 freq 保持 None(基础周期), 与不带 freq 的手写点同一口径。
    freq_kw: Dict[str, str] = {}
    freq_label = normalize_freq_label(freq)
    if freq_label is not None and self._sink_accepts(recorder, "freq"):
        freq_kw = {"freq": freq_label}
    group_role: Dict[str, str] = {}
    if self._sink_accepts(recorder, "group") and self._sink_accepts(recorder, "role"):
        group_role = {"group": group, "role": role}
    elif str(render_type).strip().lower() == "candle":
        render_type = "line"
        # 四个分量共用 label, 降级成四条线后要靠分量键区分
        display_name = name
        if not getattr(self, "_warned_sink_no_group_role", False):
            self._warned_sink_no_group_role = True
            _live_subscribe_logger.warning(
                "IndicatorSink %s 的 record() 不接受 group=/role= 参数"
                "(1.5 版协议), render_type='candle' 的分量将以 line 送达该 "
                "sink; 请给 record 加上 group/role 参数或 **kwargs",
                type(recorder).__name__,
            )
    accepts_confirmed = self._sink_accepts(recorder, "confirmed")
    if not confirmed and not accepts_confirmed:
        # 旧协议 sink 分不清临时点与确认点, 给它临时点只会在图上留下永不被
        # 覆盖的脏点; 跳过并告警一次, 确认点照常送达。
        if not getattr(self, "_warned_sink_no_confirmed", False):
            self._warned_sink_no_confirmed = True
            _live_subscribe_logger.warning(
                "IndicatorSink %s 的 record() 不接受 confirmed= 参数(1.2 版协议), "
                "intrabar 临时点将不会送达该 sink; 请给 record 加上 confirmed "
                "参数或 **kwargs",
                type(recorder).__name__,
            )
        return

    resolved_symbol = self._resolve_symbol(symbol)
    resolved_timestamp = (
        self._resolve_record_timestamp()
        if timestamp is None
        else int(pd.Timestamp(timestamp).value)
    )
    # 点由 bar 触发时带上该 bar 的区间起点, 让 sink 把毫秒时间取整到区间终点;
    # 显式传入的优先(自动上报用事件自身的 bar), 未显式给 timestamp 时取
    # 当前 bar 的; tick 驱动的点没有区间, 保持原样。
    if interval_start is None and timestamp is None and self.current_bar is not None:
        interval_start = getattr(self.current_bar, "interval_start", None)
    interval_start_kw: Dict[str, int] = {}
    if interval_start is not None and self._sink_accepts(recorder, "interval_start"):
        interval_start_kw = {"interval_start": int(interval_start)}
    owner_strategy_id = str(
        getattr(self, "_owner_strategy_id", "_default") or "_default"
    )
    # self.draw 据此判断某个附图上有没有曲线(没有时图形无处可画, 要告警)
    recorded_panes = self.__dict__.setdefault("_recorded_indicator_panes", set())
    if isinstance(pane, int):
        recorded_panes.add(pane)
    recorder.record(
        name=name,
        value=value,
        symbol=resolved_symbol,
        timestamp=resolved_timestamp,
        owner_strategy_id=owner_strategy_id,
        display_name=display_name,
        pane=pane,
        render_type=render_type,
        unit=unit,
        precision=precision,
        color=color,
        meta=meta,
        reference_lines=reference_lines,
        scale_group=scale_group,
        warmup=warmup,
        **({"confirmed": confirmed} if accepts_confirmed else {}),
        # 旧协议 sink 收不到 phase 也无妨: 预热点都是确认值, 照常送达。
        **(
            {"phase": self._indicator_phase}
            if self._sink_accepts(recorder, "phase")
            else {}
        ),
        **group_role,
        **freq_kw,
        **interval_start_kw,
    )


def sink_accepts(self: Any, recorder: Any, keyword: str) -> bool:
    """sink.record 是否接受某个关键字(显式参数或 **kwargs); 按 sink 缓存.

    ``IndicatorSink`` 协议在 1.3 版加了 ``confirmed``、1.4 版加了 ``phase``、
    1.6 版加了 ``group``/``role``,
    但按旧协议签名实现的第三方 sink 仍然合法, 不能因为一个新增关键字让它们
    首次记录就 TypeError。
    """
    cache: Dict[Tuple[int, str], bool] = self.__dict__.setdefault(
        "_sink_keyword_support", {}
    )
    key = (id(recorder), keyword)
    if key in cache:
        return cache[key]
    try:
        params = inspect.signature(recorder.record).parameters
        ok = keyword in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        ok = True  # 拿不到签名(C 扩展等)时按新协议对待
    cache[key] = ok
    return ok
