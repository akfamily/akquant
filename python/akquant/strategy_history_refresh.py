"""实盘会话开盘前自动刷新历史: ``run_live(history_refresh="pre_open")`` (Internal).

``Strategy.replace_history`` 要求策略自己在 ``on_pre_open`` 里拉数据并调用。这里
由框架代劳: 每个交易日的盘前时点, 经行情源的 ``history_provider`` 重拉会话里各标的
的基础周期历史, 与内存里的历史逐标的比对, 只对口径已变的标的走同一条替换路径
(``strategy_replace_history``)。

分工:

- ``LiveRunner`` 校验开关、在会话句柄(``LiveSession.history_refresh``)上挂一个
  ``HistoryRefresher``, 并让引擎无条件派发盘前事件(不看策略是否重写了钩子);
- 盘前事件到达第一个策略实例时(``strategy_framework_hooks.dispatch_lifecycle_timer``)
  调 ``HistoryRefresher.on_pre_open``: 按交易日去重, 先于任何实例的 ``on_pre_open``;
- 比对是纯函数 ``compare_history_detail``。

线程: ``history_provider`` 是阻塞调用(真实行情源是 HTTP), 放在守护的工作线程里
执行, 引擎线程限时等待(``history_refresh_timeout``, 缺省 20 秒)。
工作线程只调 provider、把
结果放进本次调用自己的结果盒; 读内存历史、规范化、比对、替换全部在引擎线程上做
(引擎上下文只能在引擎线程里用)。超时后那次调用的结果盒被丢弃; 它还没返回时,
之后的交易日直接跳过, 不并发调用 provider。

失败一律不让会话中止: 记日志, 当天不刷新, 下一个交易日再试。
"""

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .log import build_log_extra, get_logger
from .strategy_replace_history import (
    REASON_AUTO,
    LiveSession,
    _readable,
    apply_replacement,
    plan_rebuild,
)
from .strategy_time import current_timestamp

logger = get_logger("live.history_refresh")

#: ``run_live(history_refresh=)`` 的开启取值: 每个交易日的盘前时点刷新一次
HISTORY_REFRESH_PRE_OPEN = "pre_open"
_HISTORY_REFRESH_OFF = "off"

#: 判定"口径已变"的相对差阈值(分母取两个价格绝对值的较大者)
PRICE_TOLERANCE = 1e-4

#: 引擎线程等 ``history_provider`` 返回的总时限(秒)的缺省值: 等待期间会话不处理任何
#: 事件, 而盘前时点之后紧接着就可能有竞价行情。超时当天不刷新。可用
#: ``run_live(history_refresh_timeout=)`` 调整。
DEFAULT_PROVIDER_TIMEOUT_SECONDS = 20.0

#: 等待时每一小段的长度(秒): Windows 上 ``Event.wait`` 不会被 Ctrl+C / SIGTERM 打断,
#: 分段等才能让停止请求(``KeyboardInterrupt``)在一小段之内冒出来。
_WAIT_SLICE_SECONDS = 0.5

#: 比对的结论
SAME = "same"
CHANGED = "changed"
NO_OVERLAP = "no_overlap"

#: 参与比对的字段(不含成交量: 复权不改成交量, 数据源修订成交量不该触发重建)
_PRICE_FIELDS = ("open", "high", "low", "close")

#: 一个标的的历史: (时间戳 int64 一维数组, 价格二维数组, 列顺序同 ``_PRICE_FIELDS``)
HistoryRows = Tuple[Any, Any]


def validate_history_refresh(history_refresh: object) -> Optional[str]:
    """校验 ``history_refresh``: ``None`` 与 ``"off"`` 关闭, ``"pre_open"`` 开启.

    :return: 开启时返回 ``"pre_open"``, 关闭时返回 ``None``
    :raises ValueError: 其他取值
    """
    if history_refresh is None:
        return None
    if isinstance(history_refresh, str):
        if history_refresh == _HISTORY_REFRESH_OFF:
            return None
        if history_refresh == HISTORY_REFRESH_PRE_OPEN:
            return HISTORY_REFRESH_PRE_OPEN
    raise ValueError(
        'history_refresh 须为 None、"off"(关闭)或 "pre_open"(每个交易日开盘前'
        f"自动刷新历史), 收到 {history_refresh!r}"
    )


def validate_history_refresh_timeout(timeout: object) -> float:
    """校验 ``history_refresh_timeout``: 有限的正数(秒), 返回 float.

    :raises ValueError: 不是数(含 ``bool``、``None``、字符串)、非正、NaN 或无穷大
    """
    if (
        isinstance(timeout, (int, float))
        and not isinstance(timeout, bool)
        and math.isfinite(timeout)
        and timeout > 0
    ):
        return float(timeout)
    raise ValueError(
        "history_refresh_timeout 须为有限的正数(等 history_provider 返回的总时限, "
        f"单位秒), 收到 {timeout!r}"
    )


@dataclass(frozen=True)
class HistoryComparison:
    """一个标的的比对结论与依据."""

    #: ``SAME`` / ``CHANGED`` / ``NO_OVERLAP``
    verdict: str
    #: 新拉取的历史里有没有这个标的(``NO_OVERLAP`` 时区分"没返回"与"时间戳对不上")
    returned: bool = True
    #: 两边时间戳相同的行数
    overlap: int = 0
    #: 重叠行里至少一个价格超出容差的行数
    differing_rows: int = 0
    #: 重叠行里最大的相对差(只有一边是 NaN 的格子不计入; 没有可算的为 0)
    max_relative: float = 0.0
    #: 第一个有差异的行的时间戳与字段名(同一行取 开、高、低、收 里靠前的)
    first_timestamp: Optional[int] = None
    first_field: Optional[str] = None
    #: 内存历史与新历史各自的最后一个时间戳
    memory_last: Optional[int] = None
    fresh_last: Optional[int] = None


def compare_history_detail(
    memory: Mapping[str, HistoryRows],
    fresh: Mapping[str, HistoryRows],
    tolerance: float = PRICE_TOLERANCE,
) -> Dict[str, HistoryComparison]:
    """逐标的比对内存里的历史与新拉取的历史, 带判定依据(纯函数).

    取两边时间戳重叠的行, 比较开、高、低、收: 任一行任一价格的相对差(分母取两者
    绝对值的较大者, 均为 0 视为相等)超过 ``tolerance`` 即 ``CHANGED``; 一边是
    NaN 另一边不是也算 ``CHANGED``。重叠行数为 0(含新数据里没有该标的)为
    ``NO_OVERLAP``。只对 ``memory`` 里的标的给结论。

    :param memory: 内存里的历史 ``{标的: (时间戳, 价格)}``
    :param fresh: 新拉取的历史, 形态相同
    :param tolerance: 相对差阈值
    :return: ``{标的: HistoryComparison}``
    """
    outcome: Dict[str, HistoryComparison] = {}
    for symbol, (old_stamps_raw, old_prices) in memory.items():
        old_stamps = np.asarray(old_stamps_raw, dtype=np.int64)
        memory_last = int(old_stamps[-1]) if old_stamps.size else None
        rows = fresh.get(symbol)
        if rows is None:
            outcome[symbol] = HistoryComparison(
                NO_OVERLAP, returned=False, memory_last=memory_last
            )
            continue
        new_stamps = np.asarray(rows[0], dtype=np.int64)
        fresh_last = int(new_stamps.max()) if new_stamps.size else None
        common, old_index, new_index = np.intersect1d(
            old_stamps, new_stamps, return_indices=True
        )
        if common.size == 0:
            outcome[symbol] = HistoryComparison(
                NO_OVERLAP, memory_last=memory_last, fresh_last=fresh_last
            )
            continue
        old = np.asarray(old_prices, dtype=float)[old_index]
        new = np.asarray(rows[1], dtype=float)[new_index]
        scale = np.maximum(np.abs(old), np.abs(new))
        with np.errstate(invalid="ignore"):  # inf - inf
            gap = np.abs(old - new)
        # NaN 参与的比较恒为假: 两边都是 NaN 视为相等, 只有一边是 NaN 由第二项判定。
        # 有无穷大时第一项是 inf > inf(恒为假), 由第三项判定: 两边不相等即已变。
        differs = (
            (gap > tolerance * scale)
            | (np.isnan(old) != np.isnan(new))
            | ((np.isinf(old) | np.isinf(new)) & (old != new))
        )
        row_differs = differs.any(axis=1)
        first_timestamp: Optional[int] = None
        first_field: Optional[str] = None
        if row_differs.any():
            first_row = int(np.argmax(row_differs))
            first_timestamp = int(common[first_row])
            first_field = _PRICE_FIELDS[int(np.argmax(differs[first_row]))]
        with np.errstate(divide="ignore", invalid="ignore"):
            relative = np.where(scale > 0, gap / scale, 0.0)
        finite = relative[np.isfinite(relative)]
        outcome[symbol] = HistoryComparison(
            CHANGED if row_differs.any() else SAME,
            overlap=int(common.size),
            differing_rows=int(row_differs.sum()),
            max_relative=float(finite.max()) if finite.size else 0.0,
            first_timestamp=first_timestamp,
            first_field=first_field,
            memory_last=memory_last,
            fresh_last=fresh_last,
        )
    return outcome


def compare_history(
    memory: Mapping[str, HistoryRows],
    fresh: Mapping[str, HistoryRows],
    tolerance: float = PRICE_TOLERANCE,
) -> Dict[str, str]:
    """只要结论的 ``compare_history_detail``: ``{标的: 结论}``."""
    return {
        symbol: item.verdict
        for symbol, item in compare_history_detail(memory, fresh, tolerance).items()
    }


@dataclass
class _Fetch:
    """一次 ``history_provider`` 调用的结果盒(工作线程写, 引擎线程读)."""

    done: threading.Event = field(default_factory=threading.Event)
    bars: Any = None
    error: Optional[BaseException] = None
    #: 请求的规模与引擎线程等待的秒数(写日志用)
    request: str = ""
    waited: float = 0.0

    @property
    def note(self) -> str:
        """日志里的拉取规模与耗时."""
        return f"{self.request}, 耗时 {self.waited:.1f} 秒"


@dataclass
class HistoryRefresher:
    """一次实盘会话的开盘前自动刷新(挂在 ``LiveSession.history_refresh`` 上)."""

    #: 行情源的历史拉取函数(``GatewayBundle.history_provider``)
    provider: Callable[[Sequence[str], int], Any]
    #: 本会话的标的(``run_live(instruments=)`` 的顺序)
    symbols: List[str] = field(default_factory=list)
    #: 引擎线程等 provider 返回的总时限(秒), 见 ``run_live(history_refresh_timeout=)``
    timeout: float = DEFAULT_PROVIDER_TIMEOUT_SECONDS
    #: 已处理过的最近一个交易日: 每个交易日只做一次, 失败了当天也不再试
    done_day: Any = None
    #: 行情源的按周期历史拉取函数(``GatewayBundle.period_history_provider``)
    window_provider: Optional[Callable[[Sequence[str], str, int], Any]] = None
    #: 替换历史时为各标的重拉的日线根数; 0 表示启动时的日线不是自动拉的
    window_days: int = 0
    #: 会话启动时是否用日线预热过窗口(自动拉取或 ``window_preload``)
    window_seeded: bool = False
    #: 超时后仍在工作线程里跑的那次调用; 它返回之前不再调 provider
    _stale: Optional[_Fetch] = None

    @property
    def busy(self) -> bool:
        """上一次超时的 ``history_provider`` 调用是否还没返回."""
        return self._stale is not None and not self._stale.done.is_set()

    def on_pre_open(self, strategy: Any, session: LiveSession, day: Any) -> None:
        """盘前事件到达某个策略实例时调用; 同一交易日只有第一次调用起作用."""
        if self.done_day == day:
            return
        self.done_day = day
        try:
            self._refresh(strategy, session, day)
        except Exception as exc:  # noqa: BLE001 - 自动刷新出错不让会话中止
            logger.error(
                "自动刷新历史: 交易日 %s 刷新时出错, 当天不再刷新, 会话继续。若出错时"
                "替换已经开始(上面有 replace_history 的日志或异常出在指标重建里), "
                "历史与指标可能不一致(历史已换成新口径而部分指标没有重建完), 建议"
                "重启会话: %s: %s",
                day,
                type(exc).__name__,
                exc,
                exc_info=True,
                extra=build_log_extra(phase="live"),
            )

    def _memory_rows(self, ctx: Any) -> Dict[str, HistoryRows]:
        """内存里各标的的基础周期 K 线历史; 没有 K 线历史的标的不在其中."""
        read_stamps = getattr(ctx, "bar_history_timestamps", None)
        if read_stamps is None:
            return {}
        memory: Dict[str, HistoryRows] = {}
        for symbol in self.symbols:
            stamps = read_stamps(symbol)
            if not stamps:
                continue
            columns = ctx.history_fields(
                symbol, list(_PRICE_FIELDS), len(stamps), None, "bar"
            )
            if columns is None:
                continue
            prices = np.column_stack(
                [np.asarray(columns[name], dtype=float) for name in _PRICE_FIELDS]
            )
            if len(prices) != len(stamps):
                continue
            memory[symbol] = (np.asarray(stamps, dtype=np.int64), prices)
        return memory

    def _fetch(self, symbols: List[str], count: int, day: Any) -> Optional[_Fetch]:
        """在工作线程里调 provider, 限时等它返回; 拿不到可用结果时记日志返回 None.

        等待分成小段: 期间的停止请求(Ctrl+C、SIGTERM, 都表现为引擎线程上的
        ``KeyboardInterrupt``)在一小段之内向外抛出, 不等到 provider 返回或超时。
        """
        extra = build_log_extra(phase="live")
        if self.busy:
            logger.warning(
                "自动刷新历史: 交易日 %s 不刷新: 上一次 history_provider 调用超时后"
                "到现在还没有返回, 不并发调用(它返回之后的交易日再试)",
                day,
                extra=extra,
            )
            return None
        timeout = float(self.timeout)
        provider = self.provider
        box = self._call(
            lambda: provider(list(symbols), count),
            f"请求 {len(symbols)} 个标的, 每标的 {count} 根",
        )
        if not box.done.is_set():
            logger.warning(
                "自动刷新历史: 交易日 %s history_provider 在 %g 秒的时限内没有返回"
                "(%s, 已等 %.1f 秒), 当天不刷新(这次调用的结果作废; 下一个交易日再试)",
                day,
                timeout,
                box.request,
                box.waited,
                extra=extra,
            )
            return None
        if box.error is not None:
            logger.warning(
                "自动刷新历史: 交易日 %s history_provider 拉取历史失败(%s), 当天"
                "不刷新(下一个交易日再试): %s: %s",
                day,
                box.note,
                type(box.error).__name__,
                box.error,
                extra=extra,
            )
            return None
        if not box.bars:
            logger.warning(
                "自动刷新历史: 交易日 %s history_provider 未返回历史(%s), 当天"
                "不刷新(下一个交易日再试)",
                day,
                box.note,
                extra=extra,
            )
            return None
        return box

    def _call(self, call: Callable[[], Any], request: str) -> _Fetch:
        """在工作线程里执行一次拉取, 限时等它返回; 超时则记为还在跑的调用.

        等待分成小段: 期间的停止请求在一小段之内向外抛出。返回的结果盒里
        ``done`` 未置位表示超时。
        """
        box = _Fetch(request=request)

        def work() -> None:
            # 只碰本次调用自己的结果盒: 超时后引擎线程不再读它, 迟到的结果就此作废。
            try:
                box.bars = list(call())
            except BaseException as exc:  # noqa: BLE001 - 带回引擎线程记日志
                # 含 KeyboardInterrupt / SystemExit: 那是 provider 线程里的异常,
                # 不在引擎线程上重新抛出, 只按拉取失败处理。
                box.error = exc
            finally:
                box.done.set()

        threading.Thread(
            target=work, name="akquant-history-refresh", daemon=True
        ).start()
        started = time.monotonic()
        deadline = started + float(self.timeout)
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or box.done.wait(min(_WAIT_SLICE_SECONDS, remaining)):
                    break
        except BaseException:
            # 停止请求打断了等待: 这次调用的结果同样作废
            self._stale = box
            raise
        box.waited = time.monotonic() - started
        if not box.done.is_set():
            self._stale = box
        return box

    def _fetch_window_seed(self, symbols: List[str], day: Any) -> Optional[List[Any]]:
        """替换历史前为这些标的重拉日线(给日线、周线、月线窗口重建用).

        拿不到(没有提供方、超时、失败、为空)时返回 ``None``: 替换照常进行, 这些
        窗口沿用会话里已有的日线重建, 并告警复权口径可能与新历史不一致。
        """
        if not self.window_seeded:
            return None
        provider = self.window_provider
        extra = build_log_extra(phase="live")
        note = (
            "日线、周线、月线窗口沿用会话里已有的日线重建, 复权口径可能与新历史不一致"
        )
        if provider is None or self.window_days <= 0:
            logger.warning(
                "自动刷新历史: 交易日 %s 窗口预热用的日线来自 window_preload, 无法"
                "重拉: %s",
                day,
                note,
                extra=extra,
            )
            return None
        if self.busy:
            logger.warning(
                "自动刷新历史: 交易日 %s 上一次拉取超时后还没有返回, 不重拉日线: %s",
                day,
                note,
                extra=extra,
            )
            return None
        days = int(self.window_days)
        box = self._call(
            lambda: provider(list(symbols), "1d", days),
            f"请求 {len(symbols)} 个标的, 每标的 {days} 根日线",
        )
        if not box.done.is_set() or box.error is not None or not box.bars:
            reason = (
                "超时"
                if not box.done.is_set()
                else f"{type(box.error).__name__}: {box.error}"
                if box.error is not None
                else "未返回日线"
            )
            logger.warning(
                "自动刷新历史: 交易日 %s period_history_provider 重拉日线未成功"
                "(%s; %s): %s",
                day,
                box.request,
                reason,
                note,
                extra=extra,
            )
            return None
        wanted = set(symbols)
        return [bar for bar in box.bars if str(bar.symbol) in wanted]

    def _refresh(self, strategy: Any, session: LiveSession, day: Any) -> None:
        # 局部导入: live 包在导入期依赖 strategy 模块。
        from .live._preload import (
            PreloadResult,
            clamp_preload_bars,
            normalize_preload_history,
        )

        ctx = getattr(strategy, "ctx", None)
        memory = {} if ctx is None else self._memory_rows(ctx)
        if not memory:
            # tick 驱动且没有 K 线历史的会话(或还没攒下任何历史): 没有可比对的
            logger.debug(
                "自动刷新历史: 交易日 %s 会话里没有基础周期 K 线历史, 不刷新",
                day,
                extra=build_log_extra(phase="live"),
            )
            return
        extra = build_log_extra(phase="live")
        symbols = list(memory)
        count = clamp_preload_bars(max(len(stamps) for stamps, _ in memory.values()))
        fetch = self._fetch(symbols, count, day)
        if fetch is None:
            return
        fetched = list(fetch.bars)
        now_raw = current_timestamp(strategy)
        now_ns = int(now_raw) if now_raw is not None else time.time_ns()
        try:
            result = normalize_preload_history(
                fetched,
                set(session.allowed_symbols),
                now_ns,
                tz=getattr(strategy, "timezone", None),
                label="history_refresh",
                moment="当前时刻",
                warn_empty=False,
            )
            usable = [] if result is None else list(result.bars)
            other_freqs = sorted({str(bar.freq) for bar in usable if bar.freq})
            fresh = _rows_by_symbol(usable)
        except Exception as exc:  # noqa: BLE001 - 数据无法使用当天不刷新
            logger.warning(
                "自动刷新历史: 交易日 %s history_provider 返回的历史无法使用, "
                "当天不刷新(下一个交易日再试): %s: %s",
                day,
                type(exc).__name__,
                exc,
                extra=extra,
            )
            return
        if result is None or not fresh:
            logger.warning(
                "自动刷新历史: 交易日 %s history_provider 返回的历史里没有可用的行"
                "(全部晚于当前时刻), 当天不刷新(下一个交易日再试)",
                day,
                extra=extra,
            )
            return
        if other_freqs:
            logger.warning(
                "自动刷新历史: 交易日 %s history_provider 返回的 K 线带周期标记(%s), "
                "不是基础周期的 K 线, 当天不刷新(下一个交易日再试)",
                day,
                ", ".join(other_freqs),
                extra=extra,
            )
            return

        detail = compare_history_detail(memory, fresh)
        same = [s for s in symbols if detail[s].verdict == SAME]
        not_returned = [s for s in symbols if not detail[s].returned]
        apart = [
            s for s in symbols if detail[s].verdict == NO_OVERLAP and detail[s].returned
        ]
        changed: List[str] = []
        lagging: List[str] = []
        for symbol in symbols:
            item = detail[symbol]
            if item.verdict != CHANGED:
                continue
            # 新数据末尾早于内存里最近一根: 替换会把这之间的 K 线从历史与指标里
            # 移除, 而之后 provider 补齐时两边已是同一口径、不会再替换, 缺口就永久
            # 留下了。所以不替换, 等它补齐。
            behind = (
                item.fresh_last is not None
                and item.memory_last is not None
                and item.fresh_last < item.memory_last
            )
            (lagging if behind else changed).append(symbol)
        for symbol in lagging:
            logger.warning(
                "自动刷新历史: 交易日 %s 标的 %s 口径已变(%s), 但新拉取的历史止于 %s, "
                "早于内存里最近一根 K 线(%s): 替换会丢掉这之间的 K 线, 今天不替换, "
                "下一个交易日再试",
                day,
                symbol,
                _evidence(strategy, detail[symbol]),
                _readable(strategy, detail[symbol].fresh_last),
                _readable(strategy, detail[symbol].memory_last),
                extra=build_log_extra(phase="live", symbol=symbol),
            )

        compared = len(same) + len(changed) + len(lagging)
        unmatched: List[str] = []
        if not_returned:
            unmatched.append(
                f"{len(not_returned)} 个标的 history_provider 没有返回"
                f"({', '.join(not_returned)})"
            )
        if apart:
            unmatched.append(
                f"{len(apart)} 个标的返回了但与内存历史没有相同时间戳的 K 线"
                f"({', '.join(apart)})"
            )
        if compared == 0:
            logger.warning(
                "自动刷新历史: 交易日 %s 会话里有 K 线历史的 %d 个标的一个都没有"
                "比对上, 未替换: %s。请检查 history_provider 返回的标的写法与时间戳"
                "口径是否与该行情源推送的实时 K 线一致(%s)",
                day,
                len(symbols),
                "; ".join(unmatched),
                fetch.note,
                extra=extra,
            )
            return
        unmatched_note = (
            "; 未比对、未替换: " + "; ".join(unmatched) if unmatched else ""
        )
        lagging_note = (
            f", {len(lagging)} 个口径已变但新数据滞后未替换({', '.join(lagging)})"
            if lagging
            else ""
        )
        if not changed:
            logger.info(
                "自动刷新历史: 交易日 %s 比对 %d 个标的, %s, 未替换%s(%s)",
                day,
                compared,
                "全部一致" if not lagging else f"{len(same)} 个一致{lagging_note}",
                unmatched_note,
                fetch.note,
                extra=extra,
            )
            return

        wanted = set(changed)
        subset = PreloadResult(
            bars=[bar for bar in usable if str(bar.symbol) in wanted],
            frames={symbol: result.frames[symbol] for symbol in changed},
            depth=max(len(result.frames[symbol]) for symbol in changed),
            last_timestamp_ns={
                symbol: result.last_timestamp_ns[symbol] for symbol in changed
            },
        )
        replaced_note = "; ".join(
            f"{symbol} {len(result.frames[symbol])} 根, "
            f"{_evidence(strategy, detail[symbol])}"
            for symbol in changed
        )
        try:
            # 与手动 replace_history 同一份预检: 只读, 报错时历史与指标保持原样。
            plans = plan_rebuild(strategy, session, subset)
        except (RuntimeError, ValueError) as exc:
            logger.warning(
                "自动刷新历史: 交易日 %s 比对 %d 个标的, %d 个口径已变(%s), 但指标"
                "无法按新历史重建, 当天不刷新: %s%s%s(%s)",
                day,
                compared,
                len(changed),
                replaced_note,
                exc,
                lagging_note,
                unmatched_note,
                fetch.note,
                extra=extra,
            )
            return
        window_seed = self._fetch_window_seed(list(changed), day)
        apply_replacement(
            strategy,
            plans,
            subset,
            now_ns,
            reason=REASON_AUTO,
            window_seed=window_seed,
        )
        logger.info(
            "自动刷新历史: 交易日 %s 比对 %d 个标的, %d 个口径已变并已替换(%s)%s%s(%s)",
            day,
            compared,
            len(changed),
            replaced_note,
            lagging_note,
            unmatched_note,
            fetch.note,
            extra=extra,
        )


def _evidence(strategy: Any, item: HistoryComparison) -> str:
    """判定"口径已变"的依据, 写进日志: 用来分辨真除权与数据源的细微差异."""
    return (
        f"重叠 {item.overlap} 行, {item.differing_rows} 行有差异, "
        f"最大相对差 {item.max_relative:.2e}, "
        f"首个差异 {_readable(strategy, item.first_timestamp)} 的 {item.first_field}"
    )


def _rows_by_symbol(bars: Sequence[Any]) -> Dict[str, HistoryRows]:
    """规范化后的 bar 列表按标的拆成比对要的形态."""
    stamps: Dict[str, List[int]] = {}
    prices: Dict[str, List[Tuple[float, float, float, float]]] = {}
    for bar in bars:
        symbol = str(bar.symbol)
        stamps.setdefault(symbol, []).append(int(bar.timestamp))
        prices.setdefault(symbol, []).append(
            (float(bar.open), float(bar.high), float(bar.low), float(bar.close))
        )
    return {
        symbol: (
            np.asarray(stamps[symbol], dtype=np.int64),
            np.asarray(prices[symbol], dtype=float).reshape(-1, len(_PRICE_FIELDS)),
        )
        for symbol in stamps
    }
