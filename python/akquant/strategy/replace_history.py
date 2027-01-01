"""实盘会话运行中替换历史: ``Strategy.replace_history`` 的实现 (Internal).

前复权口径下, 除权除息后整段历史被重算, 常驻进程里的历史缓冲与 ``self.I()``
指标还停在旧口径。这里把指定标的的基础周期历史整体换掉, 窗口历史与在形成窗口由
新数据重新聚合, 会话内所有策略实例里与这些标的有关的声明式指标换成全新状态的
实例后按新历史逐根回放。

分工:

- 引擎侧(``StrategyContext.replace_bar_history``)只管历史缓冲与窗口聚合器, 返回
  回放序列(基础 bar 与它闭合出的窗口 bar 交错, 同启动预热);
- 这里管规范化、指标实例与回溯缓冲的重置、warmup 计数、回放与日志。

不触发任何用户回调, 不撮合, 不动账户、持仓与订单。
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..indicator_declaration import (
    IndicatorDeclaration,
    clone_indicator_state,
    is_reportable_value,
)
from ..log import build_log_extra, get_logger
from .preload import PHASE_PRELOAD, PHASE_RUN
from .timing import current_timestamp, format_time

logger = get_logger("live.replace_history")

#: 估算"还差多少根才就绪"时最多试喂的根数; 超过就只说"超过这么多根"。
_READY_PROBE_LIMIT = 500

_NO_CONTEXT_MESSAGE = (
    "replace_history 只能在实盘会话(run_live)的策略回调内调用(推荐 on_pre_open, "
    "on_bar、on_timer 等亦可): 当前没有引擎上下文, __init__ 与 on_start 里还不能调用"
)
_NOT_LIVE_MESSAGE = (
    "replace_history 只用于实盘会话(run_live, 含模拟盘): 回测的历史由传入的数据"
    "决定, 不能在运行中替换。回测与实盘共用的策略请先判断 self.is_live"
)

#: 一条待重建的声明: (指标名, 声明, 涉及的被替换标的)
_Affected = Tuple[str, IndicatorDeclaration, List[str]]

#: 指标流重建标记里的原因: 策略自己调用 ``replace_history``
REASON_MANUAL = "replace_history"
#: 指标流重建标记里的原因: ``run_live(history_refresh="pre_open")`` 的自动刷新
REASON_AUTO = "history_refresh"


@dataclass
class LiveSession:
    """一次实盘会话里共用同一份历史缓冲的全部策略实例.

    由 ``LiveRunner`` 在开跑前挂到每个策略实例的 ``_framework_live_session`` 上,
    会话结束时摘掉。主策略、各槽位策略、``indicators=`` 的指标脚本都在
    ``strategies`` 里(主策略在前)。
    """

    strategies: List[Any] = field(default_factory=list)
    #: 本会话订阅的标的(已按 ``normalize_symbol_for_match`` 归一化)
    allowed_symbols: set[str] = field(default_factory=set)
    #: 开盘前自动刷新历史的执行者(``strategy.history_refresh.HistoryRefresher``);
    #: 未开启(缺省)或行情源不提供 ``history_provider`` 时为 ``None``
    history_refresh: Optional[Any] = None


def capture_pristine_indicators(strategy: Any) -> None:
    """给 ``__init__`` 里直接传实例声明的指标留初始状态副本(实盘装配时调用).

    ``on_start`` 里的声明由 ``Strategy.I`` 自己留(那时已知是实盘)。已经被推进过
    的实例(存档里带着状态的、跑过别的会话的)不留: 那不是初始状态。
    """
    declarations = getattr(strategy, "_incremental_indicators", None)
    if not isinstance(declarations, dict):
        return
    for name in list(declarations):
        item = strategy._get_incremental_registration(name)
        if not item.instances:
            item.capture_pristine(strategy)


def replace_history(strategy: Any, data: Any) -> None:
    """替换指定标的的基础周期历史并重建全会话的指标(见 ``Strategy.replace_history``)."""
    ctx = getattr(strategy, "ctx", None)
    if ctx is None:
        raise RuntimeError(_NO_CONTEXT_MESSAGE)
    session: Optional[LiveSession] = getattr(strategy, "_framework_live_session", None)
    replace = getattr(ctx, "replace_bar_history", None)
    if session is None or replace is None:
        raise RuntimeError(_NOT_LIVE_MESSAGE)

    # 局部导入: live 包在导入期依赖 strategy 模块。
    from ..live._preload import normalize_preload_history

    now_ns = current_timestamp(strategy)
    timestamp_ns = int(now_ns) if now_ns is not None else time.time_ns()
    result = normalize_preload_history(
        data,
        set(session.allowed_symbols),
        timestamp_ns,
        tz=getattr(strategy, "timezone", None),
        label="replace_history",
        moment="当前时刻",
        warn_empty=False,
    )
    if result is None or not result.bars:
        raise ValueError(
            "replace_history: 没有可用的历史数据(传入为空, 或全部行都晚于当前时刻)"
        )
    # 先把重建不了的情况全部查出来再动手: 报错时历史与指标都保持原样。
    plans = plan_rebuild(strategy, session, result)
    apply_replacement(strategy, plans, result, timestamp_ns, reason=REASON_MANUAL)


def plan_rebuild(
    strategy: Any, session: LiveSession, result: Any
) -> List[Tuple[Any, List[_Affected]]]:
    """列出会话内每个策略实例要按新历史重建的声明; 重建不了的在这里报错.

    只读, 不改任何状态: 开盘前自动刷新历史先调它做预检, 报错就跳过当天的刷新。

    :param result: 规范化后的新历史(``PreloadResult``)
    :return: ``[(策略实例, 该实例要重建的声明)]``, 调用方排在最后(不在会话名单里时)
    :raises ValueError: 见 ``_affected_declarations``
    :raises RuntimeError: 见 ``_affected_declarations``
    """
    bar_counts = _bar_counts(result)
    strategies = list(session.strategies)
    if not any(member is strategy for member in strategies):
        strategies.append(strategy)
    return [
        (member, _affected_declarations(member, bar_counts)) for member in strategies
    ]


def _bar_counts(result: Any) -> Dict[str, int]:
    return {symbol: len(frame) for symbol, frame in result.frames.items()}


def apply_replacement(
    strategy: Any,
    plans: List[Tuple[Any, List[_Affected]]],
    result: Any,
    now_ns: int,
    *,
    reason: str,
    window_seed: Optional[List[Any]] = None,
) -> None:
    """按 ``plan_rebuild`` 的结果换掉历史并重建指标(手动与自动刷新共用).

    :param strategy: 发起替换的策略实例(用它的引擎上下文)
    :param plans: ``plan_rebuild`` 的返回值
    :param result: 规范化后的新历史(``PreloadResult``)
    :param now_ns: 当前时刻(UTC 纳秒), 写进重建标记
    :param reason: 重建标记里的原因(``REASON_MANUAL`` / ``REASON_AUTO``)
    :param window_seed: 重新拉取的日线(可选): 做过日线预热的窗口用它重建; 不给则
        沿用会话里已有的日线
    """
    ctx = strategy.ctx
    replace = ctx.replace_bar_history
    bar_counts = _bar_counts(result)
    strategies = [member for member, _ in plans]

    # 当前回调里已经缓冲、还没发出的旧口径快照先发出去, 不与回放点混在一份快照里。
    for member in strategies:
        _flush_snapshots(member)

    if window_seed:
        events, previous = replace(result.bars, window_seed)
    else:
        events, previous = replace(result.bars)
    for member in strategies:
        if result.depth > int(getattr(member, "_history_depth", 0) or 0):
            member._history_depth = result.depth
    for symbol, freq, old_tail, dropped in previous:
        if freq is None and dropped:
            logger.warning(
                "replace_history: 标的 %s 的新数据止于 %s, 早于历史里已有的最后一根 "
                "K 线(%s): 之后的 %d 根已从历史与指标里移除。盘中调用时新数据应包含"
                "当天已收盘的 K 线",
                symbol,
                _readable(strategy, result.last_timestamp_ns.get(symbol)),
                _readable(strategy, old_tail),
                dropped,
                extra=build_log_extra(phase="live", symbol=symbol),
            )

    # 重建开始前告知指标流的消费方: 这些标的此前发出的指标点已作废。
    _emit_reset_markers(plans, bar_counts, now_ns, reason)

    tails: Dict[Tuple[str, Optional[str]], int] = {}
    last_base: Dict[str, Any] = {}
    last_event: Dict[Tuple[str, Optional[str]], Any] = {}
    for event in events:
        key = (str(event.symbol), event.freq)
        tails[key] = int(event.timestamp)
        last_event[key] = event
        if event.freq is None:
            last_base[key[0]] = event
    # 各条序列"已经入账到哪": 取新序列末尾与被换掉的旧序列末尾中较晚的。旧序列里
    # 的 bar 都已派发或正在派发(盘中调用时, 排在调用方之后的策略实例还会收到当前
    # 这根基础 bar, 引擎里也可能有一根已闭合、尚未派发的窗口 bar), 新历史覆盖不到
    # 它们时也不能再推进指标 —— 否则各实例的指标口径不一致。
    for symbol, freq, old_tail, _ in previous:
        key = (str(symbol), freq)
        tails[key] = max(tails.get(key, int(old_tail)), int(old_tail))

    rebuilt = 0
    unready: List[str] = []
    for member, affected in plans:
        _rebuild_strategy(member, ctx, affected, bar_counts, events, tails, last_base)
        rebuilt += sum(len(targets) for _, _, targets in affected)
        unready.extend(
            _unready_indicators(
                member, affected, last_event, last_base, len(strategies) > 1
            )
        )

    logger.info(
        "replace_history: 替换 %d 个标的(%s), 重建指标 %d 个, 未就绪: %s",
        len(bar_counts),
        ", ".join(
            f"{symbol} {count} 根" for symbol, count in sorted(bar_counts.items())
        ),
        rebuilt,
        "; ".join(unready) if unready else "无",
        extra=build_log_extra(phase="live"),
    )


def _affected_declarations(
    strategy: Any, bar_counts: Dict[str, int]
) -> List[_Affected]:
    """列出该策略里要按新历史重建的声明; 重建不了的在这里报错.

    :raises ValueError: 直接传实例声明的指标被用在多个标的上(与实盘行情到来时的
        报错同一回事, 这里提前到动手之前)
    :raises RuntimeError: 直接传实例声明的指标没有留下初始状态副本
    """
    declarations = getattr(strategy, "_incremental_indicators", None)
    if not isinstance(declarations, dict):
        return []
    affected: List[_Affected] = []
    for name in list(declarations):
        item = strategy._get_incremental_registration(name)
        if item.precomputed:
            continue
        targets = sorted(
            symbol
            for symbol in bar_counts
            if item.symbols is None or symbol in item.symbols
        )
        if not targets:
            continue
        if item.factory is None:
            bound = item.primary_symbol
            others = [symbol for symbol in targets if symbol != bound]
            if (bound is None and len(targets) > 1) or (bound is not None and others):
                raise ValueError(
                    f"replace_history: 指标 {name!r} 是直接传实例声明的, 只能用于一个"
                    f"标的, 而这次替换涉及 {targets!r}"
                    + (f"(它已绑定 {bound!r})" if bound is not None else "")
                    + "。多标的请用 self.I(factory=...) 声明, 或用 symbols= 限定标的"
                )
            if bound is not None and item.pristine is None:
                raise RuntimeError(
                    f"replace_history: 指标 {name!r} 是直接传实例声明的, 框架没有留下"
                    "它的初始状态(实例不可复制, 或策略由存档恢复且该指标在 __init__ "
                    "里声明), 无法按新历史重建。请改用 self.I(factory=...) 声明"
                )
        affected.append((name, item, targets))
    return affected


def _readable(strategy: Any, timestamp_ns: Optional[int]) -> str:
    """纳秒时间戳写成会话时区下的可读时间(日志用)."""
    if timestamp_ns is None:
        return "?"
    try:
        return format_time(strategy, int(timestamp_ns))
    except Exception:  # noqa: BLE001 - 日志文案不该让替换失败
        return str(timestamp_ns)


def _flush_snapshots(strategy: Any) -> None:
    flush = getattr(
        getattr(strategy, "_indicator_recorder", None), "flush_stream_snapshot", None
    )
    if callable(flush):
        flush()


def _emit_reset_markers(
    plans: List[Tuple[Any, List[_Affected]]],
    bar_counts: Dict[str, int],
    timestamp_ns: int,
    reason: str,
) -> None:
    """对每个被替换标的发一条重建标记(sink 的可选方法 ``reset_series``).

    标记里列出受影响的线: 各策略实例里画图(``plot=True``)且与该标的有关的声明,
    多值指标按分量展开。同一会话的策略共用一个 sink, 每个标的只发一条; 累积型
    sink 借此删掉旧点。策略用 ``record_indicator`` 手工上报的点不在其列。
    """
    by_sink: Dict[int, Tuple[Any, Dict[str, List[Tuple[str, str]]]]] = {}
    for member, affected in plans:
        sink = getattr(member, "_indicator_recorder", None)
        if sink is None or not callable(getattr(sink, "reset_series", None)):
            continue
        _, per_symbol = by_sink.setdefault(
            id(sink), (sink, {symbol: [] for symbol in sorted(bar_counts)})
        )
        owner = str(getattr(member, "_owner_strategy_id", None) or "_default")
        for name, item, targets in affected:
            if not item.plot:
                continue
            for symbol in targets:
                per_symbol[symbol].extend(
                    (owner, entry.key) for entry in item.report_entries(name, None)
                )
    for sink, per_symbol in by_sink.values():
        for symbol, series in per_symbol.items():
            sink.reset_series(
                symbol=symbol,
                series=series,
                reason=reason,
                timestamp=timestamp_ns,
            )


def _reset_declaration(
    item: IndicatorDeclaration, symbol: str, strategy: Any = None
) -> None:
    """把一条声明在某个标的上的运行期状态清回"从未推进过"."""
    item.history.pop(symbol, None)
    item.clear_provisional(symbol)
    if item.factory is not None:
        # 下一次取用时由 factory 现造
        item.instances.pop(symbol, None)
    elif item.primary_symbol == symbol:
        fresh = clone_indicator_state(item.pristine, strategy)
        item.base_indicator = fresh
        item.instances[symbol] = fresh


def _rebuild_strategy(
    strategy: Any,
    ctx: Any,
    affected: List[_Affected],
    bar_counts: Dict[str, int],
    events: List[Any],
    tails: Dict[Tuple[str, Optional[str]], int],
    last_base: Dict[str, Any],
) -> None:
    """重置一个策略实例的 warmup 计数与指标状态, 再按回放序列推进."""
    bookkeeping = strategy._bookkeeping
    for symbol, count in bar_counts.items():
        # 与启动预热同口径: 预热了 N 根就等于攒了 N 根。
        bookkeeping.set_symbol_bar_count(symbol, count)
    # 上一次替换留下的"已覆盖到哪"先清掉, 否则这次的回放会被自己挡住。
    covered: Dict[Tuple[str, Optional[str]], int] = strategy.__dict__.setdefault(
        "_replaced_history_tails", {}
    )
    for key in [key for key in covered if key[0] in bar_counts]:
        del covered[key]

    for _, item, targets in affected:
        for symbol in targets:
            _reset_declaration(item, symbol, strategy)

    if affected:
        _replay(strategy, ctx, events, last_base)
    # 已入账的 bar 之后再送达时不推进指标、不计入 warmup(见
    # Strategy._update_incremental_indicators 与 strategy.events.on_bar_event);
    # 该序列出现更晚的 bar 后记录即清除。
    covered.update(tails)


def _replay(
    strategy: Any, ctx: Any, events: List[Any], last_base: Dict[str, Any]
) -> None:
    """按回放序列推进声明式指标, 不触发任何用户回调(做法同启动预热的回放)."""
    recorder = getattr(strategy, "_indicator_recorder", None)
    flush = getattr(recorder, "flush_stream_snapshot", None)
    if not callable(flush):
        flush = None
    state = strategy.__dict__
    saved_ctx = strategy.ctx
    # 由 tick 攒出的在形成基础 bar 属于 tick 一侧, 回放不能把它当成"已闭合"弹掉。
    saved_partials = state.pop("_intrabar_partials", None)
    # 回放期间不能有上下文: intrabar 的窗口指标会拿 ctx.current_window() 试算, 而
    # 那是新历史末尾的窗口, 对更早的 bar 会算出错位的临时值(启动预热的回放同样
    # 是在没有上下文的情况下跑的)。
    strategy.ctx = None
    strategy._indicator_phase = PHASE_PRELOAD
    try:
        for event in events:
            if event.freq is None and flush is not None:
                flush()
            strategy._update_incremental_indicators(event)
        if flush is not None:
            flush()
    finally:
        strategy._indicator_phase = PHASE_RUN
        state.pop("_intrabar_partials", None)
        if saved_partials is not None:
            state["_intrabar_partials"] = saved_partials
        strategy.ctx = saved_ctx
    # 末尾补一次窗口指标的试算: 在形成窗口已由新数据重建, 这一笔临时值就是实盘
    # 在最后一根基础 bar 上会算出的那个。用调用方的上下文(别的策略实例可能还没
    # 收到过行情事件)。
    strategy.ctx = ctx
    try:
        for bar in last_base.values():
            strategy._peek_intrabar_indicators(bar)
    finally:
        strategy.ctx = saved_ctx


def _is_ready(indicator: Any) -> bool:
    ready = getattr(indicator, "is_ready", None)
    if callable(ready):
        # 自写指标常把 is_ready 写成方法; 绑定方法本身恒为真, 要调用它
        ready = ready()
    if ready is not None:
        return bool(ready)
    value = getattr(indicator, "value", None)
    if isinstance(value, (tuple, list)):
        return bool(value) and all(is_reportable_value(item) for item in value)
    return is_reportable_value(value)


def _bars_until_ready(
    strategy: Any, item: IndicatorDeclaration, indicator: Any, payload: Any
) -> Optional[int]:
    """在副本上重复喂最后一根 bar, 数出还差几根才就绪; 数不出来返回 ``None``."""
    try:
        probe = clone_indicator_state(indicator, strategy)
        args = strategy._build_incremental_indicator_args(
            payload=payload, source=item.source, input_mode=item.input_mode
        )
        for fed in range(1, _READY_PROBE_LIMIT + 1):
            probe.update(*args)
            if _is_ready(probe):
                return fed
    except Exception as exc:  # noqa: BLE001 - 估算失败只影响日志文案
        logger.debug("估算指标就绪还差的根数失败: %r", exc)
    return None


def _unready_indicators(
    strategy: Any,
    affected: List[_Affected],
    last_event: Dict[Tuple[str, Optional[str]], Any],
    last_base: Dict[str, Any],
    with_owner: bool,
) -> List[str]:
    """重建后仍未就绪的指标, 每个一段文字(含还差多少根)."""
    owner = str(getattr(strategy, "_owner_strategy_id", None) or "_default")
    notes: List[str] = []
    for name, item, targets in affected:
        unit = "根" if item.freq is None else f"根 {item.freq} K 线"
        for symbol in targets:
            label = f"{owner}:{name}@{symbol}" if with_owner else f"{name}@{symbol}"
            payload = last_event.get((symbol, item.freq)) or last_base.get(symbol)
            # 只看不造: 新历史里没有该周期的 bar 时实例还没建, 不为了写日志去
            # 调用户的 factory 或把共享实例绑到这个标的上。
            indicator = item.instances.get(symbol)
            if indicator is None:
                indicator = (
                    item.base_indicator if item.factory is None else item.spare_instance
                )
            if indicator is None:
                notes.append(f"{label} 未就绪(新历史里还没有它要的 K 线)")
                continue
            if _is_ready(indicator):
                continue
            missing = (
                None
                if payload is None
                else _bars_until_ready(strategy, item, indicator, payload)
            )
            if missing is None:
                notes.append(f"{label} 还差超过 {_READY_PROBE_LIMIT} {unit}或无法估算")
            else:
                notes.append(f"{label} 还差 {missing} {unit}")
    return notes
