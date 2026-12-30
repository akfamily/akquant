"""实盘历史预热与窗口种子: history_provider 自动预加载、日/周/月窗口种子与盘前刷新."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence

from ..akquant import Bar
from ..log import get_logger
from ..strategy import Strategy
from ..strategy.history_refresh import HistoryRefresher
from ..window_preload import (
    SEED_FREQ,
    auto_window_preload_days,
    normalize_window_preload,
    seedable_window_freqs,
)
from ._preload import (
    auto_preload_count,
    clamp_preload_bars,
    is_tick_driven,
    normalize_preload_history,
)

logger = get_logger("gateway.live")


#: 实盘引擎历史缓冲的默认容量, 对齐 ``Engine::new`` 里的 ``HistoryBuffer::new(10000)``。
#: 预热扩容取 ``max(预热深度, 本值)``: 超大预热扩容而非截断(设计 §9.1)。
_DEFAULT_HISTORY_CAPACITY = 10000


class _HistoryPreloadMixin:
    """历史预热与窗口种子实现(由 LiveRunner 继承)."""

    if TYPE_CHECKING:
        history_refresh: Optional[str]
        history_refresh_timeout: float
        _window_seed_days: int
        _window_seeded: bool
        _preload_result: Any
        engine: Any

        def _runner_log_extra(self, *, phase: str) -> dict[str, Any]: ...
        def _session_timezone(self) -> str: ...
        def _subscribed_symbol_set(self) -> set[str]: ...

    def _build_history_refresher(
        self, bundle: Any, symbols: list[str]
    ) -> Optional[HistoryRefresher]:
        """按 ``history_refresh`` 开关建开盘前自动刷新历史的执行者.

        未开启(缺省)返回 ``None``: 会话与此前完全相同。开启但行情源没有
        ``history_provider`` 时告警一次, 同样返回 ``None``。tick 驱动且没有 K 线
        历史的会话照常建: 到盘前时发现没有可比对的历史, 不会去调 provider。
        """
        if getattr(self, "history_refresh", None) is None:
            return None
        provider = getattr(bundle, "history_provider", None)
        if provider is None:
            logger.warning(
                "history_refresh=%r 已开启, 但行情源没有提供 history_provider: 本次"
                "会话不会自动刷新历史。需要时请在策略的 on_pre_open 里自行调用 "
                "replace_history",
                self.history_refresh,
                extra=self._runner_log_extra(phase="live"),
            )
            return None
        return HistoryRefresher(
            provider=provider,
            symbols=list(symbols),
            timeout=self.history_refresh_timeout,
            # 启动时自动拉过日线预热窗口的会话: 刷新时同样重拉日线(复权口径一致)。
            window_provider=getattr(bundle, "period_history_provider", None),
            window_days=int(getattr(self, "_window_seed_days", 0) or 0),
            window_seeded=bool(getattr(self, "_window_seeded", False)),
        )

    def _resolve_window_seed(
        self,
        strategies: list[Strategy],
        bundle: Any,
        symbols: list[str],
    ) -> Optional[list[Bar]]:
        """取给日线、周线、月线窗口预热用的日线.

        显式 ``window_preload`` 优先; 否则在行情源提供 ``period_history_provider``、
        且有策略订阅了这些窗口时自动拉取(``preload_bars=0`` 关闭)。失败一律告警、
        照常启动。

        :return: 日线列表; ``None`` 表示不预热窗口。
        """
        extra = self._runner_log_extra(phase="live")
        freqs = seedable_window_freqs(strategies)
        explicit = getattr(self, "window_preload", None)
        if explicit is not None:
            bars = normalize_window_preload(
                explicit, set(symbols), self._session_timezone()
            )
            if not freqs:
                logger.warning(
                    "window_preload 已给出, 但没有策略订阅日线、周线或月线窗口"
                    '(subscribe_bars("1d" / "1w" / "1mon")): 本次不预热窗口',
                    extra=extra,
                )
                return None
            if not bars:
                logger.warning(
                    "window_preload['1d'] 里没有本会话标的的日线: 本次不预热窗口",
                    extra=extra,
                )
                return None
            return bars
        provider = getattr(bundle, "period_history_provider", None)
        if provider is None or not freqs or getattr(self, "preload_bars", None) == 0:
            return None
        count = auto_window_preload_days(strategies, freqs)
        try:
            bars = list(provider(list(symbols), SEED_FREQ, count))
        except Exception as exc:  # noqa: BLE001 - 预热失败不阻止启动
            logger.warning(
                "period_history_provider 拉取日线失败, 本次不预热 %s 窗口: %s: %s",
                sorted(freqs),
                type(exc).__name__,
                exc,
                extra=extra,
            )
            return None
        # 开盘前自动刷新历史时按同样的根数重拉日线。
        self._window_seed_days = count
        wanted = set(symbols)
        bars = [bar for bar in bars if str(bar.symbol) in wanted]
        if not bars:
            logger.info(
                "period_history_provider 未返回日线(每标的请求 %s 根), 本次不预热 "
                "%s 窗口",
                count,
                sorted(freqs),
                extra=extra,
            )
            return None
        logger.info(
            "自动预热窗口: 订阅周期 %s, %s 个标的, 每标的请求 %s 根日线, 实得 %s 根",
            sorted(freqs),
            len(symbols),
            count,
            len(bars),
            extra=extra,
        )
        return bars

    def _seed_window_history(
        self, window_seed: list[Bar], base_bars: Sequence[Bar]
    ) -> list[Bar]:
        """用日线预热窗口历史, 返回闭合出的窗口 bar 序列(失败告警、返回空).

        每个标的只取早于它第一根基础预热 bar 的日线(那之后的交易日由基础 bar
        聚合), 外加第一根基础预热 bar 所在的交易日 —— 基础预热常从盘中开始, 那一天
        只要已被基础预热走完就以日线为准。没有基础预热的标的取早于当前时刻的。
        """
        now_ns = time.time_ns()
        before: Dict[str, int] = {str(bar.symbol): now_ns for bar in window_seed}
        through: Dict[str, int] = {}
        for bar in base_bars:
            symbol, stamp = str(bar.symbol), int(bar.timestamp)
            if stamp < before.get(symbol, now_ns):
                before[symbol] = stamp
            if stamp > through.get(symbol, -1):
                through[symbol] = stamp
        extra = self._runner_log_extra(phase="live")
        try:
            events, clipped, skipped = self.engine.preload_window_history(
                window_seed, before, True, through
            )
        except Exception as exc:  # noqa: BLE001 - 预热失败不阻止启动
            logger.warning(
                "用日线预热窗口历史失败, 本次不预热: %s: %s",
                type(exc).__name__,
                exc,
                extra=extra,
            )
            return []
        if skipped:
            logger.warning(
                "窗口预热: %s 根日线被跳过(只有日期但不是交易日、超出交易日历范围, "
                "或同一标的同一交易日重复)",
                skipped,
                extra=extra,
            )
        self._window_seeded = True
        counts: Dict[str, int] = {}
        for event in events:
            counts[str(event.freq)] = counts.get(str(event.freq), 0) + 1
        logger.info(
            "窗口历史预热完成: 写入 %s(另有 %s 根日线不早于基础历史的起点, 由基础 "
            "K 线聚合)",
            ", ".join(f"{freq} {n} 根" for freq, n in sorted(counts.items())) or "0 根",
            clipped,
            extra=extra,
        )
        return list(events)

    def _resolve_auto_preload(
        self,
        strategies: list[Strategy],
        bundle: Any,
        symbols: list[str],
    ) -> Optional[list[Bar]]:
        """决定是否经行情源的 ``history_provider`` 自动预加载, 并拉取历史.

        设计 H2–H5: 显式 ``preload_history`` 完全优先(同时给了正的
        ``preload_bars`` 告警一次); ``preload_bars=0`` 关闭; ``None`` 自动, 但
        tick 驱动不开(灌 bar 历史会把 tick 会话变成双流, 既有 tick 策略的
        ``get_history`` 会报"双流歧义"); 正整数为显式根数, tick 驱动也生效。

        失败一律告警、照常启动: provider 抛异常记 WARNING 不预加载, 返回空记
        INFO。

        :return: 要灌入的 bar 列表; ``None`` 表示不走自动预加载。
        """
        preload_bars = getattr(self, "preload_bars", None)
        extra = self._runner_log_extra(phase="live")
        if getattr(self, "preload_history", None) is not None:
            if preload_bars:
                logger.warning(
                    "同时给了 preload_history 与 preload_bars=%s: 以 "
                    "preload_history 为准, preload_bars 被忽略",
                    preload_bars,
                    extra=extra,
                )
            return None
        provider = getattr(bundle, "history_provider", None)
        if provider is None or preload_bars == 0:
            return None
        if preload_bars is None:
            if is_tick_driven(getattr(bundle, "metadata", None)):
                logger.info(
                    "行情源为 tick 驱动, 不自动预加载历史 bar(灌入会使会话变成"
                    "tick/bar 双流, get_history 须显式 freq=); 需要时传 "
                    "run_live(preload_bars=N) 开启",
                    extra=extra,
                )
                return None
            count = auto_preload_count(strategies)
        else:
            count = clamp_preload_bars(preload_bars)
        try:
            bars = list(provider(list(symbols), count))
        except Exception as exc:  # noqa: BLE001 - 预加载失败不阻止启动
            logger.warning(
                "history_provider 拉取历史失败, 本次不预加载: %s: %s",
                type(exc).__name__,
                exc,
                extra=extra,
            )
            return None
        if not bars:
            logger.info(
                "history_provider 未返回历史 bar(每标的请求 %s 根), 本次不预加载",
                count,
                extra=extra,
            )
            return None
        logger.info(
            "自动预加载历史: %s 个标的, 每标的请求 %s 根, 实得 %s 根",
            len(symbols),
            count,
            len(bars),
            extra=extra,
        )
        return bars

    def _apply_preload_history(
        self,
        strategies: list[Strategy],
        preload: Any = None,
        auto: bool = False,
        window_seed: Optional[list[Bar]] = None,
    ) -> None:
        """会话启动前把调用方给的历史 bar 灌进引擎, 并把回放序列交给各策略.

        只写历史缓冲与窗口聚合器: 不触发 on_bar、不撮合、不动账户。指标回放与
        warmup 计数由**主策略**在 ``_on_start_internal`` 末尾消费
        ``_preload_events`` 完成, 先回放自己、再依次回放各 slot(主策略的
        on_start 在 ``engine.run()`` 内触发, Python 侧在它之后没有时点, 只能挂在
        策略自己身上; 它又是全部 on_start 里最晚的一个, 此时各方的 ``self.I``
        都已登记, 流里的 series_key 从第一个预热点起就是最终值)。

        ``strategies`` 的第一个元素必须是主策略, 其余为 slot。

        **容量只能用 configure_history_depth**: ``set_history_depth`` 绑的是
        ``HistoryBuffer::set_capacity``, 会 ``data.clear()`` 把刚灌的全清掉。
        还要抬 ``strategy._history_depth``: 一是实盘此前从不设置它,
        ``get_history`` 会直接抛 "History tracking is not enabled"; 二是
        ``engine.run()`` 开头按主策略的 ``_history_depth`` 重设容量, 不抬就会把
        预热裁到用户原先设的长度以下。

        **不设** ``_active_start_time_ns``: 回测靠它划"预热区间", 但在实盘
        设了会让与预热末尾重叠的首根实盘 bar 被 ``on_bar_event`` 当作预热期
        数据静默吞掉, 违背"重叠只告警不丢"(设计 §4.4)。

        :param preload: 要灌入的历史; ``None`` 时取 ``self.preload_history``。
        :param auto: 数据来自 ``history_provider`` 自动预加载。此时规范化阶段
            的 fail-fast(如标的一个都对不上)降级为告警、不预加载 —— 那是行情
            源的数据问题, 不是调用方的配置错, 不该挡住启动(设计 H4)。
        :param window_seed: 给日线、周线、月线窗口预热的日线(见
            ``_resolve_window_seed``)。先于基础历史灌入: 窗口聚合器按时间先吃
            日线, 再由基础 bar 接着并入在形成的周、月窗口; 回放序列里窗口预热
            产出的窗口 bar 排在最前。
        """
        if preload is None:
            preload = getattr(self, "preload_history", None)
        result = None
        if preload is not None:
            try:
                result = normalize_preload_history(
                    preload,
                    self._subscribed_symbol_set(),
                    time.time_ns(),
                    tz=self._session_timezone(),
                )
            except ValueError as exc:
                if not auto:
                    raise
                logger.warning(
                    "history_provider 返回的历史无法使用, 本次不预加载: %s",
                    exc,
                    extra=self._runner_log_extra(phase="live"),
                )
            if result is not None and not result.bars:
                result = None
        if result is None and not window_seed:
            return
        base_depth = result.depth if result is not None else 0
        seed_depth = 0
        if window_seed:
            per_symbol: Dict[str, int] = {}
            for bar in window_seed:
                per_symbol[str(bar.symbol)] = per_symbol.get(str(bar.symbol), 0) + 1
            seed_depth = max(per_symbol.values())
        depth = max(base_depth, seed_depth)
        self.engine.configure_history_depth(max(depth, _DEFAULT_HISTORY_CAPACITY))
        events: list[Bar] = []
        if window_seed:
            events.extend(
                self._seed_window_history(
                    window_seed, result.bars if result is not None else ()
                )
            )
        # 多个策略共享同一个 dict: 首根实盘 bar 的重叠检查按标的只报一次。
        overlap_guard: Dict[str, int] = {}
        if result is not None:
            events.extend(self.engine.preload_history(result.bars))
            overlap_guard = dict(result.last_timestamp_ns)
        if not events:
            return
        for strategy in strategies:
            current = int(getattr(strategy, "_history_depth", 0) or 0)
            if depth > current:
                strategy.set_history_depth(depth)
            strategy._preload_events = events
            if overlap_guard:
                strategy._preload_overlap_guard = overlap_guard
        # 指标回放统一排在主策略 on_start 之后: slot 的 on_start 先于主策略
        # (后者由 Rust 在 engine.run() 内触发), 若 slot 在自己 on_start 末尾就
        # 回放, 主策略 on_start 里的同名 self.I 还没登记, slot 的预热点会以
        # 不带 owner 前缀的 series_key 发出, 随后整条线改名并告警。所以 slot 只
        # 打标记跳过, 由主策略的 _on_start_internal 末尾依次代为回放。
        main_strategy, *slot_strategies = strategies
        for slot_strategy in slot_strategies:
            slot_strategy._defer_preload_replay = True
        if slot_strategies:
            main_strategy._preload_followers = list(slot_strategies)
        if result is None:
            return
        self._preload_result = result
        logger.info(
            "历史预热完成: %s 个标的, 每标的最多 %s 根, 回放事件 %s 个",
            len(result.frames),
            result.depth,
            len(events),
            extra=self._runner_log_extra(phase="live"),
        )
