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
- 比对是纯函数 ``compare_history``。

失败一律不让会话中止: 记日志, 当天不刷新, 下一个交易日再试。
"""

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .log import build_log_extra, get_logger
from .strategy_replace_history import (
    REASON_AUTO,
    LiveSession,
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

#: ``compare_history`` 的结论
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


def compare_history(
    memory: Mapping[str, HistoryRows],
    fresh: Mapping[str, HistoryRows],
    tolerance: float = PRICE_TOLERANCE,
) -> Dict[str, str]:
    """逐标的比对内存里的历史与新拉取的历史(纯函数).

    取两边时间戳重叠的行, 比较开、高、低、收: 任一行任一价格的相对差(分母取两者
    绝对值的较大者, 均为 0 视为相等)超过 ``tolerance`` 即 ``CHANGED``; 一边是
    NaN 另一边不是也算 ``CHANGED``。重叠行数为 0(含新数据里没有该标的)为
    ``NO_OVERLAP``。只对 ``memory`` 里的标的给结论。

    :param memory: 内存里的历史 ``{标的: (时间戳, 价格)}``
    :param fresh: 新拉取的历史, 形态相同
    :param tolerance: 相对差阈值
    :return: ``{标的: SAME / CHANGED / NO_OVERLAP}``
    """
    verdicts: Dict[str, str] = {}
    for symbol, (old_stamps, old_prices) in memory.items():
        rows = fresh.get(symbol)
        if rows is None:
            verdicts[symbol] = NO_OVERLAP
            continue
        new_stamps, new_prices = rows
        _, old_index, new_index = np.intersect1d(
            np.asarray(old_stamps, dtype=np.int64),
            np.asarray(new_stamps, dtype=np.int64),
            return_indices=True,
        )
        if old_index.size == 0:
            verdicts[symbol] = NO_OVERLAP
            continue
        old = np.asarray(old_prices, dtype=float)[old_index]
        new = np.asarray(new_prices, dtype=float)[new_index]
        old_nan, new_nan = np.isnan(old), np.isnan(new)
        scale = np.maximum(np.abs(old), np.abs(new))
        # NaN 参与的比较恒为假: 两边都是 NaN 视为相等, 只有一边是 NaN 由下一项判定
        differs = np.abs(old - new) > tolerance * scale
        changed = bool(np.any(differs) or np.any(old_nan != new_nan))
        verdicts[symbol] = CHANGED if changed else SAME
    return verdicts


@dataclass
class HistoryRefresher:
    """一次实盘会话的开盘前自动刷新(挂在 ``LiveSession.history_refresh`` 上)."""

    #: 行情源的历史拉取函数(``GatewayBundle.history_provider``)
    provider: Callable[[Sequence[str], int], Any]
    #: 本会话的标的(``run_live(instruments=)`` 的顺序)
    symbols: List[str] = field(default_factory=list)
    #: 已处理过的最近一个交易日: 每个交易日只做一次, 失败了当天也不再试
    done_day: Any = None

    def on_pre_open(self, strategy: Any, session: LiveSession, day: Any) -> None:
        """盘前事件到达某个策略实例时调用; 同一交易日只有第一次调用起作用."""
        if self.done_day == day:
            return
        self.done_day = day
        try:
            self._refresh(strategy, session, day)
        except Exception as exc:  # noqa: BLE001 - 自动刷新出错不让会话中止
            logger.error(
                "自动刷新历史: 交易日 %s 刷新时出错, 当天不再刷新, 会话继续: %s: %s",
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
            columns = ctx.history_multi(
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
        try:
            fetched = list(self.provider(symbols, count))
        except Exception as exc:  # noqa: BLE001 - 拉取失败当天不刷新
            logger.warning(
                "自动刷新历史: 交易日 %s history_provider 拉取历史失败, 当天不刷新"
                "(下一个交易日再试): %s: %s",
                day,
                type(exc).__name__,
                exc,
                extra=extra,
            )
            return
        if not fetched:
            logger.warning(
                "自动刷新历史: 交易日 %s history_provider 未返回历史(%d 个标的, "
                "每标的请求 %d 根), 当天不刷新(下一个交易日再试)",
                day,
                len(symbols),
                count,
                extra=extra,
            )
            return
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
            fresh = {} if result is None else _rows_by_symbol(result.bars)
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

        verdicts = compare_history(memory, fresh)
        changed = [symbol for symbol in symbols if verdicts[symbol] == CHANGED]
        apart = [symbol for symbol in symbols if verdicts[symbol] == NO_OVERLAP]
        compared = len(symbols) - len(apart)
        apart_note = (
            f"; {len(apart)} 个标的新拉取的历史与内存里的历史没有重叠的 K 线, "
            f"未比对、未替换({', '.join(apart)})"
            if apart
            else ""
        )
        if not changed:
            logger.info(
                "自动刷新历史: 交易日 %s 比对 %d 个标的, 全部一致, 未替换%s",
                day,
                compared,
                apart_note,
                extra=extra,
            )
            return

        wanted = set(changed)
        bars = [bar for bar in result.bars if str(bar.symbol) in wanted]
        subset = PreloadResult(
            bars=bars,
            frames={symbol: result.frames[symbol] for symbol in changed},
            depth=max(len(result.frames[symbol]) for symbol in changed),
            last_timestamp_ns={
                symbol: result.last_timestamp_ns[symbol] for symbol in changed
            },
        )
        replaced_note = ", ".join(
            f"{symbol} {len(result.frames[symbol])} 根" for symbol in changed
        )
        try:
            # 与手动 replace_history 同一份预检: 只读, 报错时历史与指标保持原样。
            plans = plan_rebuild(strategy, session, subset)
        except (RuntimeError, ValueError) as exc:
            logger.warning(
                "自动刷新历史: 交易日 %s 比对 %d 个标的, %d 个口径已变(%s), 但指标"
                "无法按新历史重建, 当天不刷新: %s%s",
                day,
                compared,
                len(changed),
                replaced_note,
                exc,
                apart_note,
                extra=extra,
            )
            return
        apply_replacement(strategy, plans, subset, now_ns, reason=REASON_AUTO)
        logger.info(
            "自动刷新历史: 交易日 %s 比对 %d 个标的, %d 个口径已变并已替换(%s)%s",
            day,
            compared,
            len(changed),
            replaced_note,
            apart_note,
            extra=extra,
        )


def _rows_by_symbol(bars: Sequence[Any]) -> Dict[str, HistoryRows]:
    """规范化后的 bar 列表按标的拆成 ``compare_history`` 要的形态."""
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
