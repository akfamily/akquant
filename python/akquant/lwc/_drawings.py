"""绘图对象 → LWC 复盘 payload(spec 第 7 节).

点的时间吸附到不晚于它的最近一根 bar, 作为基准索引; 点可带 ``offset``
(相对基准 bar 的根数), 因而可以越过末根, 供预测曲线向右外推。早于第一根
bar 的基准、或基准加 offset 后仍为负的点丢弃; 点数不够的对象整个丢弃。

不复用 :func:`._payload._snap_time`: 它对早于首根 bar 的时间退回首根(交易标记
需要这个兜底), 而绘图对象要丢弃这类点。

附图: 对象的 ``pane >= 1`` 时画在同一 owner、同一 ``pane`` 的指标曲线所在的附图
上(``price`` 是该附图刻度上的数值)。该附图在这个标的上没有任何指标 series 时
无处可画, 对象丢弃并告警; 不为图形单独建空附图。

时区: 点的 ``ts`` 是 UTC 毫秒。行情索引带时区时直接比较; 索引不带时区时按
``tz``(回测的策略时区, 引擎正是按它本地化无时区行情的)换成本地墙钟时间再比较,
缺省按 UTC。
"""

from __future__ import annotations

from typing import Any, Collection, Optional

import numpy as np
import pandas as pd

from ..log import get_logger
from ._indicators import lwc_pane_index
from ._payload import _bar_times

logger = get_logger("lwc")

#: 各 kind 渲染所需的最少点数; 未知 kind 不渲染(spec 9.5: 未知 kind 忽略)。
_MIN_POINTS = {"line": 2, "box": 2, "label": 1, "polyline": 2, "fib": 2}
#: 表格 9 宫格位置, 也是表格的排序顺序。
_POSITION_ORDER = (
    "top_left",
    "top_center",
    "top_right",
    "middle_left",
    "middle_center",
    "middle_right",
    "bottom_left",
    "bottom_center",
    "bottom_right",
)


def _utc_ns(index: pd.DatetimeIndex) -> np.ndarray:
    """``DatetimeIndex`` → int64 纳秒数组(带时区时为 UTC 纳秒, 无时区时为墙钟纳秒)."""
    index = index.as_unit("ns")
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    return index.to_numpy(dtype="datetime64[ns]").astype("int64")


def _snap_positions(
    ts_ms: list[Any], index_ns: np.ndarray, naive: bool, tz: Optional[str]
) -> np.ndarray:
    """每个点吸附到 ``<= ts`` 的最后一根 bar 的下标; 早于首根 bar 为 ``-1``.

    :param ts_ms: 点的 UTC 毫秒.
    :param index_ns: :func:`_utc_ns` 处理后的 bar 索引(整个标的只算一次).
    :param naive: bar 索引是否无时区; 是则点先换成 ``tz`` 的墙钟时间再比较.
    """
    if len(index_ns) == 0 or not ts_ms:
        return np.full(len(ts_ms), -1, dtype="int64")
    points = pd.DatetimeIndex(
        pd.to_datetime(np.asarray(ts_ms, dtype="int64"), unit="ms", utc=True)
    )
    if naive:
        # 无时区索引是本地墙钟时间: 先换到策略时区再抹掉时区信息。
        points = points.tz_convert(tz or "UTC").tz_localize(None)
    return index_ns.searchsorted(_utc_ns(points), side="right") - 1


def to_lwc_drawings(
    drawings: list[dict[str, Any]],
    symbol: str,
    bar_index: pd.DatetimeIndex,
    intraday: bool,
    *,
    tz: Optional[str] = None,
    indicator_panes: Optional[Collection[int]] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """把 ``result.drawings`` 转成某个标的的 LWC 图形与表格.

    :param drawings: ``BacktestResult.drawings`` 的对象列表(spec 第 4 节结构).
    :param symbol: 目标标的; 图形只取该标的, 表格取该标的与全局表(``"*"``).
    :param bar_index: 该标的 K 线的时间索引(已去重、升序).
    :param intraday: 与 K 线同一口径的日内标记, 决定时间值格式.
    :param tz: 策略时区; 只在 ``bar_index`` 无时区时用于解释墙钟时间.
    :param indicator_panes: 该标的有指标 series 的 LWC pane 下标集合; 给出时,
        画在附图上而该附图不在集合里的图形丢弃并告警。``None`` 不做这项过滤.
    :return: ``(shapes, tables)``。shape 为 ``{drawing_id, owner_strategy_id,
        kind, pane, text, style, points: [{time, price, offset?}]}``, 其中
        ``pane`` 是 LWC pane 下标(0 主图, akquant 的 ``k>=1`` 为 ``k+1``, 与指标
        series 同口径), ``offset`` 是相对锚点 bar 的根数, 非零时才出现; table 为
        ``{drawing_id, symbol, table, style}``,
        按 ``(position, 全局表在前, created_seq)`` 排序。
    """
    shapes: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    naive = bar_index.tz is None
    # 索引的纳秒数组与 LWC 时间值都按标的只算一次(日内可能数万根 bar)。
    index_ns = _utc_ns(bar_index)
    bar_times: Optional[list[Any]] = None
    orphaned: dict[tuple[str, int], int] = {}
    for d in drawings:
        sym = str(d.get("symbol", ""))
        kind = str(d.get("kind", ""))
        if kind == "table":
            table = d.get("table")
            if sym in (symbol, "*") and isinstance(table, dict):
                if table.get("position") in _POSITION_ORDER:
                    tables.append(d)
            continue
        if sym != symbol or kind not in _MIN_POINTS:
            continue
        owner = str(d.get("owner_strategy_id") or "_default")
        pane = lwc_pane_index(d.get("pane"))
        if pane and indicator_panes is not None and pane not in indicator_panes:
            key = (owner, int(d.get("pane") or 0))
            orphaned[key] = orphaned.get(key, 0) + 1
            continue
        raw_points = list(d.get("points") or [])
        offsets = [int(p.get("offset", 0) or 0) for p in raw_points]
        anchors = _snap_positions(
            [p["ts"] for p in raw_points], index_ns, naive, tz
        ).tolist()
        if bar_times is None:
            bar_times = _bar_times(bar_index, intraday)
        points = []
        for p, anchor, offset in zip(raw_points, anchors, offsets):
            if anchor < 0 or anchor + offset < 0:
                continue
            point = {"time": bar_times[anchor], "price": float(p["price"])}
            if offset:
                point["offset"] = offset
            points.append(point)
        if len(points) < _MIN_POINTS[kind]:
            continue
        shapes.append(
            {
                "drawing_id": d.get("drawing_id"),
                "owner_strategy_id": owner,
                "kind": kind,
                "pane": pane,
                "text": d.get("text") or "",
                "style": dict(d.get("style") or {}),
                "points": points,
            }
        )
    for (owner, declared), count in sorted(orphaned.items()):
        logger.warning(
            "%s 在附图 pane=%d 上的 %d 个绘图对象未画出: 标的 %s 的这个附图上没有"
            "指标曲线(画在主图请写 pane=0)",
            owner,
            declared,
            count,
            symbol,
        )
    tables.sort(
        key=lambda t: (
            _POSITION_ORDER.index(t["table"]["position"]),
            0 if t.get("symbol") == "*" else 1,
            int(t.get("created_seq", 0)),
        )
    )
    return shapes, [
        {
            "drawing_id": t.get("drawing_id"),
            "symbol": t.get("symbol"),
            "table": t["table"],
            "style": dict(t.get("style") or {}),
        }
        for t in tables
    ]
