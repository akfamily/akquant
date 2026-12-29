"""策略多周期窗口订阅 mixin.

从 ``strategy.py`` 拆出, 由 :class:`akquant.strategy.Strategy` 继承:
``subscribe_bars`` 声明由引擎从基础 bar 聚合的高周期窗口序列, ``current_window``
读取某标的某周期正在形成、尚未闭合的窗口快照。实现仍在 ``strategy_window.py``。
"""

from __future__ import annotations

from typing import Callable, Iterable, List, Optional, Tuple, Union

from .akquant import Bar
from .strategy_window import current_window_impl as _current_window_impl
from .strategy_window import subscribe_bars_impl as _subscribe_bars_impl


class _WindowMixin:
    """多周期窗口订阅与当前窗口快照 (公开 API 的 mixin 宿主)."""

    def subscribe_bars(
        self,
        freq: str,
        callback: Optional[Callable[[Bar], None]] = None,
        symbols: Optional[Union[str, Iterable[str]]] = None,
        *,
        session_windows: Optional[List[Tuple[str, str]]] = None,
    ) -> None:
        """声明一条更高周期的窗口序列, 由引擎从基础 bar 聚合.

        必须在 ``__init__`` 里调用。回测与实盘同一份代码。

        :param freq: ``"5min"`` / ``"15min"`` / ``"1h"`` / ``"1d"`` / ``"1w"`` /
            ``"1mon"``(整数分钟、整数小时、1d、1w 或 1mon)。周线、月线按交易日
            所在的自然周、自然月分组, 时间戳为该周/月最后一个交易日的收盘时刻
        :param callback: 窗口闭合时的回调; 省略则调用 :meth:`on_window_bar`
        :param symbols: 只对这些标的聚合; 省略覆盖本次运行的全部标的
        :param session_windows: 本地交易时段
            ``[("09:30", "11:30"), ("13:00", "15:00")]``, 给定则覆盖时段表、
            窗口不跨时段拼接; 终点早于起点表示跨午夜(如 ``("21:00", "02:30")``)
        :raises ValueError: 周期不可解析 / 不高于基础周期(引擎配置时检查) / 时段非法
        :raises RuntimeError: 引擎已启动后调用
        """
        _subscribe_bars_impl(self, freq, callback, symbols, session_windows)

    def current_window(
        self, symbol: Optional[str] = None, freq: str = ""
    ) -> Optional[Bar]:
        """某标的某周期正在形成、尚未闭合的窗口快照; 不触发回调, 无则 None."""
        return _current_window_impl(self, symbol, freq)
