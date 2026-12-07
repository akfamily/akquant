"""用现成的日线给日线、周线、月线窗口预热.

回测入口是 ``run_backtest(window_preload=)``; 实盘由 ``run_live`` 在启动时向行情源
的 ``period_history_provider`` 取日线, 或由调用方用 ``run_live(window_preload=)`` 给。

``subscribe_bars("1d" / "1w" / "1mon")`` 的窗口历史原本只能在运行中从基础 bar 聚合:
基础数据是 1 分钟线时, 月线指标要预热就得加载很多个月的分钟数据。这里把基础数据
之前的那段历史改由日线提供:

- 日线先归一到所属交易日(时间戳为该日收盘时刻), 再喂给引擎的窗口聚合器, 日线窗口
  当根闭合, 周、月窗口照常聚合;
- 不早于基础数据第一根 bar 的日线丢弃(那一天由基础数据自己聚合);
- 衔接处在形成的周、月窗口留在聚合器里, 由基础 bar 接着并入;
- 闭合出的窗口 bar 写入窗口历史, 并驱动 ``self.I(..., freq=)`` 指标, 不触发任何
  用户回调、不撮合、不动账户。
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

from .akquant import Bar
from .normalize import resolve_columns
from .strategy_window import window_freqs

#: 可作预热来源的周期。只有日线: 日线能推出周线、月线, 周线推不出月线(一周可能
#: 跨月), 日内窗口需要的历史很短, 用基础数据预热即可。
SEED_FREQ = "1d"

#: 能由日线预热的窗口周期。
SEEDABLE_FREQS = frozenset({"1d", "1w", "1mon"})

#: 每个窗口周期折合的交易日数(月按 23 个交易日计)。
_DAYS_PER_PERIOD = {"1d": 1, "1w": 5, "1mon": 23}

#: 自动预热至少覆盖的窗口根数: 推断不出指标周期(或周期很短)时也给够常见回看深度。
AUTO_WINDOW_PRELOAD_MIN_PERIODS = 30
#: 推断出的指标周期的放大倍数。
AUTO_WINDOW_PRELOAD_MULTIPLIER = 1.5
#: 自动预热的日线根数上限。
AUTO_WINDOW_PRELOAD_MAX_DAYS = 10000

_INDICATOR_PHASE_PRELOAD = "preload"
_INDICATOR_PHASE_RUN = "run"


def normalize_window_preload(
    window_preload: Any,
    allowed_symbols: Optional[set[str]],
    tz: Optional[str],
) -> list[Bar]:
    """校验 ``window_preload`` 并转成日线 ``Bar`` 列表(未排序、未归一).

    :param window_preload: ``{"1d": 数据}``; 数据为 DataFrame(单标的或带 symbol 列的
        长表)、``{symbol: DataFrame}`` 或 ``List[Bar]``
    :param allowed_symbols: 本次运行的标的集合; 给定时集合外的标的丢弃。不带
        symbol 列的单个 DataFrame 在集合恰有一个标的时归给它(与 ``data`` 的单标的
        写法一致)
    :param tz: DataFrame 里 naive 时间的本地化时区
    :raises TypeError: 不是映射
    :raises ValueError: 含 ``"1d"`` 以外的键, 数据缺列, 或不带 symbol 列的
        DataFrame 无法确定标的
    """
    if not isinstance(window_preload, Mapping):
        raise TypeError(
            'window_preload 须为 {"1d": 日线数据} 形式的映射, 收到 '
            f"{type(window_preload).__name__}"
        )
    labels = {str(key).strip().lower(): key for key in window_preload}
    unsupported = sorted(label for label in labels if label != SEED_FREQ)
    if unsupported:
        raise ValueError(
            f"window_preload 只支持用日线预热, 键只能是 '1d', 收到 {unsupported}: "
            "日线可以推出周线与月线窗口; 小时线等日内窗口请用基础数据预热"
            "(把 start_time 之前的基础数据一并传入)"
        )
    if SEED_FREQ not in labels:
        return []
    payload = window_preload[labels[SEED_FREQ]]
    if payload is None:
        return []
    from .live._preload import _to_bars  # 局部导入: 复用唯一的归一化实现

    if isinstance(payload, pd.DataFrame) and "symbol" not in resolve_columns(payload):
        if allowed_symbols is None or len(allowed_symbols) != 1:
            raise ValueError(
                "window_preload['1d'] 是不带 symbol 列的 DataFrame, 无法确定它属于"
                "哪个标的: 请改传 {symbol: DataFrame}、带 symbol 列的长表, 或用 "
                "symbols= 指明唯一的标的"
            )
        payload = {next(iter(allowed_symbols)): payload}
    bars = _to_bars(payload, tz=tz, label="window_preload['1d']")
    if allowed_symbols is not None:
        bars = [bar for bar in bars if str(bar.symbol) in allowed_symbols]
    return bars


def seedable_window_freqs(strategies: Sequence[Any]) -> set[str]:
    """各策略订阅的窗口周期里, 能由日线预热的那些."""
    subscribed: set[str] = set()
    for strategy in strategies:
        subscribed |= window_freqs(strategy)
    return subscribed & SEEDABLE_FREQS


#: 试喂指标数它几根就绪时用的一根平价 bar。
_PROBE_BAR = Bar(
    timestamp=0, open=1.0, high=1.0, low=1.0, close=1.0, volume=1.0, symbol=""
)


def _bars_until_ready(strategy: Any, item: Any) -> int:
    """一条 ``self.I()`` 声明的指标从零开始喂几根才就绪; 数不出来返回 0.

    在全新的副本上试喂(``factory`` 新建一个, 直接传实例的复制一份), 不动声明
    本身的状态。指标周期来自策略参数(如 ``SMA(self.params.n)``)时, 静态分析看不出
    周期, 靠这里数出来。
    """
    from .indicator_declaration import clone_indicator_state  # 局部导入避免环
    from .strategy_replace_history import _READY_PROBE_LIMIT, _is_ready

    if getattr(item, "precomputed", False):
        return 0
    try:
        factory = getattr(item, "factory", None)
        if factory is not None:
            probe = factory()
        else:
            base = getattr(item, "pristine", None) or item.base_indicator
            if base is None:
                return 0
            probe = clone_indicator_state(base, strategy)
        args = strategy._build_incremental_indicator_args(
            payload=_PROBE_BAR, source=item.source, input_mode=item.input_mode
        )
        for fed in range(1, _READY_PROBE_LIMIT + 1):
            probe.update(*args)
            if _is_ready(probe):
                return fed
    except Exception:  # noqa: BLE001 - 数不出来只影响建议根数
        return 0
    return 0


def auto_window_preload_days(strategies: Sequence[Any], freqs: set[str]) -> int:
    """自动预热要取的日线根数.

    ``min(上限, ceil(max(30, 1.5 × 指标周期) × 最粗订阅周期折合的交易日数))``。指标
    周期取以下各项的最大值: 各策略的推断 warmup(与回测同款的 AST 静态分析);
    ``__init__`` 里已声明的 ``self.I(..., freq=)`` 指标的 ``warmup_bars``, 以及试喂
    数出的就绪根数(见 :func:`_bars_until_ready`)。
    """
    from .utils.inspector import infer_warmup_period  # 局部导入避免环

    periods = 0
    for strategy in strategies:
        try:
            periods = max(periods, int(infer_warmup_period(type(strategy))))
        except Exception:  # noqa: BLE001 - 推断失败不影响启动
            pass
        declared = getattr(strategy, "_incremental_indicators", None) or {}
        for item in declared.values():
            if getattr(item, "freq", None) in SEEDABLE_FREQS:
                periods = max(
                    periods,
                    int(getattr(item, "warmup_bars", 0) or 0),
                    _bars_until_ready(strategy, item),
                )
    per_period = max((_DAYS_PER_PERIOD[freq] for freq in freqs), default=1)
    wanted = max(
        AUTO_WINDOW_PRELOAD_MIN_PERIODS, AUTO_WINDOW_PRELOAD_MULTIPLIER * periods
    )
    return min(AUTO_WINDOW_PRELOAD_MAX_DAYS, int(-(-wanted * per_period // 1)))


def replay_window_preload(strategy: Any, events: Sequence[Bar]) -> None:
    """按闭合序列推进 ``self.I(..., freq=)`` 指标, 不触发任何用户回调.

    从存档恢复的策略跳过: 指标状态已随存档恢复, 再回放会重复 update。
    """
    if not events or getattr(strategy, "is_restored", False):
        return
    if not getattr(strategy, "_incremental_indicators", None):
        return
    recorder = getattr(strategy, "_indicator_recorder", None)
    flush = getattr(recorder, "flush_stream_snapshot", None)
    if not callable(flush):
        flush = None
    strategy._indicator_phase = _INDICATOR_PHASE_PRELOAD
    try:
        for event in events:
            strategy._update_incremental_indicators(event)
            if flush is not None:
                flush()
    finally:
        strategy._indicator_phase = _INDICATOR_PHASE_RUN


def apply_window_preload(
    engine: Any,
    strategies: Sequence[Any],
    window_preload: Any,
    *,
    allowed_symbols: Optional[set[str]],
    tz: Optional[str],
    history_depth: int,
    logger: logging.Logger,
    symbols: Sequence[str] = (),
) -> int:
    """回测开跑前用日线预热窗口历史, 返回写入的窗口 bar 数.

    须在窗口订阅下发、``engine.add_data`` 之后, 增量指标的基础周期引导之前调用
    (引导之后早于 ``start_time`` 的 bar 不再推进指标)。

    ``window_preload`` 是函数时按需取数: 只有策略订阅了日线、周线或月线窗口才以
    ``(symbols, "1d", 根数)`` 调用它, 返回值即日线数据; 它抛出的异常原样向外抛。
    """
    if window_preload is None:
        return 0
    if callable(window_preload) and not isinstance(window_preload, Mapping):
        wanted = seedable_window_freqs(strategies)
        if not wanted:
            return 0
        count = auto_window_preload_days(strategies, wanted)
        logger.info(
            "window_preload: 策略订阅了 %s 窗口, 按需取日线(%s 个标的, 每标的 %s 根)",
            sorted(wanted),
            len(symbols),
            count,
        )
        window_preload = {SEED_FREQ: window_preload(list(symbols), SEED_FREQ, count)}
    bars = normalize_window_preload(window_preload, allowed_symbols, tz)
    targets = sorted(seedable_window_freqs(strategies))
    if not targets:
        logger.warning(
            "window_preload 已给出, 但没有策略订阅日线、周线或月线窗口"
            '(subscribe_bars("1d" / "1w" / "1mon")): 本次不预热'
        )
        return 0
    if not bars:
        logger.warning(
            "window_preload['1d'] 里没有本次运行标的的日线: 本次不预热窗口历史"
        )
        return 0
    if history_depth > 0:
        # 保留已有内容地抬容量: 容量为 0 时窗口历史不写入(指标照常回放)。
        engine.configure_history_depth(history_depth)
    events, clipped, skipped = engine.preload_window_history(bars)
    if clipped:
        logger.info(
            "window_preload: %s 根日线不早于基础数据的第一根 bar, 已丢弃"
            "(这些交易日由基础数据聚合)",
            clipped,
        )
    if skipped:
        logger.warning(
            "window_preload: %s 根日线被跳过(只有日期但不是交易日、超出交易日历"
            "范围, 或同一标的同一交易日重复)",
            skipped,
        )
    if not events:
        logger.warning(
            "window_preload 没有产出任何窗口 bar: 日线全部不早于基础数据的第一根 "
            "bar, 或全部被跳过"
        )
        return 0
    for strategy in strategies:
        replay_window_preload(strategy, events)
        # start_time 之前由基础数据聚合出的窗口接着推进 freq 指标
        # (见 strategy_window.on_window_bar_event)。
        strategy._window_preload_applied = True
    counts: dict[str, int] = {}
    for event in events:
        counts[str(event.freq)] = counts.get(str(event.freq), 0) + 1
    logger.info(
        "窗口历史预热完成: 订阅周期 %s, 写入 %s",
        targets,
        ", ".join(f"{freq} {n} 根" for freq, n in sorted(counts.items())),
    )
    return len(events)
