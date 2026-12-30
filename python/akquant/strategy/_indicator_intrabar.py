"""指标盘中试算(intrabar)与未收盘基础 bar 维护.

从 ``strategy/indicators.py`` 拆出: 形成中基础 bar 的维护与时间戳核验、tick /
未收盘 K 线 / 未闭合窗口快照上的临时值试算(``_peek_base_intrabar`` /
``_peek_forming_bar`` / ``_peek_intrabar_indicators``)与临时点上报开关。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

from ..akquant import Bar, Tick
from ..indicator_declaration import (
    UNKNOWN_LABEL,
    IndicatorDeclaration,
    PartialBar,
    end_stamp_label,
    peek_indicator,
)
from ..log import get_logger as _get_logger
from ._indicator_state import (
    _TICK_UNSUPPORTED_INPUT_MODES,
    _build_incremental_indicator_args,
    _get_incremental_indicator_instance,
    _get_incremental_registration,
    _report_declared_indicator,
    _resolve_incremental_indicator_symbol,
)

# 实盘 subscribe() 告警用: 与 strategy.log 的 "strategy" 通道同源。
_live_subscribe_logger = _get_logger("strategy")


def _track_intrabar_partial(
    strategy: Any, payload: Union[Bar, Tick]
) -> Optional[PartialBar]:
    """维护每个 symbol 形成中的基础 bar; 返回本笔 tick 所属的 PartialBar.

    tick → 开新 bar 或并入; 基础 bar 闭合 → 弹出该 symbol 的 partial, 并用它
    的最后一笔 tick 反算 :func:`end_stamp_label` 与真实 ``bar.timestamp`` 比对:
    不符说明行情源不是区间末打戳, 之后该 symbol 的临时点只算不发(前端拿不到
    可覆盖的同 time 确认点), 告警一次。窗口 bar 与之无关, 不动 partial。
    """
    if not getattr(strategy, "_has_base_intrabar", False):
        return None
    partials: Dict[str, PartialBar] = strategy.__dict__.setdefault(
        "_intrabar_partials", {}
    )
    if isinstance(payload, Tick):
        symbol = str(payload.symbol)
        current = partials.get(symbol)
        if current is None:
            current = PartialBar.from_tick(payload)
            partials[symbol] = current
        else:
            current.merge(payload)
        return current
    if isinstance(payload, Bar) and payload.freq is None:
        closed = partials.pop(str(payload.symbol), None)
        if closed is not None:
            _verify_intrabar_label(strategy, closed, int(payload.timestamp))
    return None


def _intrabar_interval_ns(strategy: Any) -> Optional[int]:
    from .window import base_interval_minutes

    minutes = base_interval_minutes(strategy.freq)
    return None if minutes is None else int(minutes) * 60 * 1_000_000_000


def _intrabar_label(
    strategy: Any, symbol: str, timestamp_ns: int, interval: int
) -> int:
    """时刻 ``timestamp_ns`` 的 tick 所属基础 bar 将来闭合时的时间戳.

    框架注入了合成基础 bar 所用的时段解析器(``_framework_tick_bar_resolver``:
    回测 ``freq=`` 聚合、实盘网关接了解析器的聚合器)时按它分桶, 否则按绝对时间
    取整(:func:`end_stamp_label`)。
    """
    resolver = strategy.__dict__.get("_framework_tick_bar_resolver")
    if resolver is None:
        return end_stamp_label(timestamp_ns, interval)
    end, _ = resolver.tick_bar_bounds(symbol, int(timestamp_ns), int(interval))
    return int(end)


def _verify_intrabar_label(strategy: Any, closed: PartialBar, bar_ts: int) -> None:
    interval = _intrabar_interval_ns(
        strategy,
    )
    if interval is None:
        return
    predicted = _intrabar_label(
        strategy, str(closed.symbol), int(closed.timestamp), interval
    )
    if predicted == bar_ts:
        return
    mismatched: set[str] = strategy.__dict__.setdefault(
        "_intrabar_label_mismatch", set()
    )
    if closed.symbol not in mismatched:
        mismatched.add(closed.symbol)
        _live_subscribe_logger.warning(
            "intrabar: 标的 %s 的基础 bar 时间戳 %d 与区间末打戳的预测 %d 不符"
            "(行情源可能按区间起点打戳)。该标的的临时点不再上报绘图, 策略内 "
            "[0] 仍可读到临时值",
            closed.symbol,
            bar_ts,
            predicted,
        )


def _peek_base_intrabar(
    strategy: Any,
    name: str,
    item: IndicatorDeclaration,
    tick: Tick,
    partial: PartialBar,
) -> None:
    """基础周期指标在一笔 tick 上的试算: 用形成中 bar 喂副本, 原状态不动."""
    symbol = str(tick.symbol)
    item.intrabar_symbols.add(symbol)
    if item.input_mode in _TICK_UNSUPPORTED_INPUT_MODES:
        # 与非 intrabar 路径同一套会话末覆盖率核验: 全程无 bar 的 H/L 指标
        # 不能因为走了试算分支就绕过报错。
        item.tick_only_symbols.add(symbol)
    resolved_symbol = _resolve_incremental_indicator_symbol(strategy, item, symbol)
    instance = _get_incremental_indicator_instance(strategy, name, symbol)
    args = _build_incremental_indicator_args(
        strategy, payload=partial, source=item.source, input_mode=item.input_mode
    )
    value = peek_indicator(instance, args)
    interval = _intrabar_interval_ns(
        strategy,
    )
    label = (
        UNKNOWN_LABEL
        if interval is None
        else _intrabar_label(strategy, symbol, int(tick.timestamp), interval)
    )
    item.set_provisional(resolved_symbol, value, label)
    if not item.plot or label == UNKNOWN_LABEL:
        if item.plot:
            _intrabar_stream_allowed(
                strategy,
            )  # 只为告警一次
        return
    if symbol in strategy.__dict__.get("_intrabar_label_mismatch", set()):
        return
    _report_declared_indicator(
        strategy, name, item, resolved_symbol, value, timestamp=label, confirmed=False
    )


def _note_confirmed_base_bar(strategy: Any, bar: Any) -> None:
    """记下该标的最新已收盘基础 bar 的时间戳(未收盘帧的过期判据)."""
    if isinstance(bar, Tick):
        return
    symbol = getattr(bar, "symbol", None)
    if symbol is None or getattr(bar, "freq", None) is not None:
        return
    strategy.__dict__.setdefault("_last_confirmed_base_ts", {})[str(symbol)] = int(
        bar.timestamp
    )


def _peek_forming_bar(strategy: Any, bar: Bar) -> bool:
    """行情源推来的未收盘基础 bar: 给 ``intrabar`` 的基础周期指标试算临时值.

    ``bar.timestamp`` 就是这一桶将来收盘 bar 的时间戳, 临时点与确认点同 time,
    前端按 time 覆盖。时间戳不晚于该标的最近一根已确认基础 bar 的, 是迟到的
    旧帧, 丢弃并返回 ``False``。试算用指标**副本**(见 :func:`peek_indicator`),
    原状态不变。

    单个指标试算失败时跳过本次并只告警一次(之后每帧仍会重试): 试算点是锦上添花,
    不能因为它中断会话(同一个错误若出在确认 bar 上, 仍按原路径报错)。
    """
    symbol = str(bar.symbol)
    label = int(bar.timestamp)
    last_confirmed = strategy.__dict__.get("_last_confirmed_base_ts", {}).get(symbol)
    if last_confirmed is not None and label <= int(last_confirmed):
        logged: set[str] = strategy.__dict__.setdefault("_forming_stale_logged", set())
        if symbol not in logged:
            logged.add(symbol)
            _live_subscribe_logger.info(
                "标的 %s 的未收盘 K 线时间戳 %d 不晚于最近一根已收盘 bar(%d), "
                "已丢弃; 该标的之后不再提示。偶发属正常(迟到的旧帧); 若一直没有"
                "临时点, 多半是行情源没有按这一桶的收盘时间打戳",
                symbol,
                label,
                int(last_confirmed),
            )
        return False
    for name in list(strategy._incremental_indicators.keys()):
        item = _get_incremental_registration(strategy, name)
        if not item.intrabar or item.freq is not None or item.precomputed:
            continue
        if item.symbols is not None and symbol not in item.symbols:
            continue
        try:
            instance = _get_incremental_indicator_instance(strategy, name, symbol)
            args = _build_incremental_indicator_args(
                strategy, payload=bar, source=item.source, input_mode=item.input_mode
            )
            value = peek_indicator(instance, args)
            item.set_provisional(symbol, value, label)
        except Exception:
            failed: set[str] = strategy.__dict__.setdefault(
                "_forming_peek_failed", set()
            )
            if name not in failed:
                failed.add(name)
                _live_subscribe_logger.warning(
                    "指标 %r 在未收盘 K 线上试算失败(标的 %s): 本次临时点不上报, "
                    "确认值不受影响; 该指标之后再失败不再重复告警",
                    name,
                    symbol,
                    exc_info=True,
                )
            continue
        if item.plot:
            _report_declared_indicator(
                strategy,
                name,
                item,
                symbol,
                value,
                timestamp=label,
                confirmed=False,
                interval_start=getattr(bar, "interval_start", None),
            )
    return True


def _peek_intrabar_indicators(strategy: Any, bar: Bar) -> None:
    """基础 bar 闭合后, 给开了 ``intrabar`` 的窗口指标试算临时值.

    用 ``ctx.current_window()`` 的未闭合快照喂指标**副本**(见
    :func:`peek_indicator`), 原状态不受污染; 快照的 ``timestamp`` 就是该窗口
    将来闭合的标签(基础周期已知时), 于是临时点与确认点同 time, 前端按 time
    覆盖。基础周期未知时标签会随每根基础 bar 漂移, 只算 ``[0]`` 不发流事件,
    并告警一次。
    """
    ctx = strategy.ctx
    if ctx is None:
        return
    bar_symbol = str(bar.symbol)
    for name in list(strategy._incremental_indicators.keys()):
        item = _get_incremental_registration(strategy, name)
        if not item.intrabar or item.freq is None or item.precomputed:
            continue
        if item.symbols is not None and bar_symbol not in item.symbols:
            continue
        partial = ctx.current_window(bar_symbol, item.freq)
        if partial is None:
            continue
        resolved_symbol = _resolve_incremental_indicator_symbol(
            strategy, item, bar_symbol
        )
        label = int(partial.timestamp)
        if item.pending_confirmation(resolved_symbol, label):
            continue
        instance = _get_incremental_indicator_instance(strategy, name, bar_symbol)
        args = _build_incremental_indicator_args(
            strategy, payload=partial, source=item.source, input_mode=item.input_mode
        )
        value = peek_indicator(instance, args)
        item.set_provisional(resolved_symbol, value, label)
        if not item.plot:
            continue
        if not _intrabar_stream_allowed(
            strategy,
        ):
            continue
        _report_declared_indicator(
            strategy,
            name,
            item,
            resolved_symbol,
            value,
            timestamp=label,
            confirmed=False,
        )


def _intrabar_stream_allowed(strategy: Any) -> bool:
    """临时点只在基础周期已知时上报(否则窗口标签漂移, 前端无法覆盖)."""
    from .window import base_interval_minutes

    if base_interval_minutes(strategy.freq) is not None:
        return True
    if not getattr(strategy, "_warned_intrabar_unknown_freq", False):
        strategy._warned_intrabar_unknown_freq = True
        _live_subscribe_logger.warning(
            "intrabar 指标的临时值不会上报绘图: 基础数据周期未知(self.freq=None), "
            "未闭合窗口的时间标签会随每根基础 bar 漂移。回测请用 "
            "run_backtest(data=[Tick,...], freq=), 实盘请让行情网关声明 "
            "metadata['freq']。策略内 [0] 仍可读到临时值"
        )
    return False
