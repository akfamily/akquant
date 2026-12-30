"""指标运行期的注册表、取值、取参与生命周期钩子.

从 ``strategy/indicators.py`` 拆出: tick 输入映射常量、预计算指标的整段计算
(``_prepare_indicators``)与历史预热(``_bootstrap_incremental_indicators``)、
增量指标的登记/实例/标的解析与 update 参数构造、绘图点上报、会话末 H/L 覆盖率
核验。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, cast

import pandas as pd

from ..akquant import Tick
from ..indicator_declaration import IndicatorDeclaration, is_reportable_value

# Tick 只有 price / volume。指标的 source 词汇按 bar 定义(open/high/low/close/
# volume), 故 tick 路径需名映射: 退化后 OHLC 四者都等于成交价。
_TICK_SOURCE_ATTR = {
    "open": "price",
    "high": "price",
    "low": "price",
    "close": "price",
    "volume": "volume",
}


# 这些模式需要真实的最高/最低价; tick 上 OHLC 恒等, 结果恒为 0。
_TICK_UNSUPPORTED_INPUT_MODES = frozenset({"hl", "hlc", "ohlc"})


def _prepare_indicators(strategy: Any, data: Dict[str, pd.DataFrame]) -> None:
    """把声明过的向量化预计算指标在数据加载后整段算完并缓存."""
    if not strategy._precomputed_indicators:
        return

    for ind in strategy._precomputed_indicators:
        for sym, df in data.items():
            # Calculate and cache inside indicator
            ind(df, sym)


def _report_declared_indicator(
    strategy: Any,
    name: str,
    declaration: IndicatorDeclaration,
    symbol: str,
    value: Any,
    *,
    timestamp: Optional[int] = None,
    confirmed: bool = True,
    interval_start: Optional[int] = None,
) -> None:
    """把一次指标更新自动上报为绘图点.

    在 ``on_bar`` **之前**调用, 于是用户在 ``on_bar`` 里手写的
    ``record_indicator`` 与这里的自动上报落在同一个
    ``flush_stream_snapshot`` 周期内, 时间戳一致, 前端收到的是完整快照。
    """
    for entry in declaration.report_entries(name, value):
        if not is_reportable_value(entry.value):
            continue
        strategy._record_indicator_point(
            entry.key,
            entry.value,
            symbol=symbol,
            group=entry.group,
            role=entry.role,
            display_name=entry.display_name,
            pane=declaration.pane,
            render_type=declaration.render_type,
            unit=declaration.unit,
            precision=declaration.precision,
            color=declaration.color,
            reference_lines=declaration.reference_lines,
            scale_group=declaration.scale_group,
            freq=declaration.freq,
            timestamp=timestamp,
            confirmed=confirmed,
            interval_start=interval_start,
        )


def _check_incremental_hl_bar_coverage(strategy: Any) -> None:
    """会话结束时核验: H/L 类指标是否有 symbol 全程只收到过 tick.

    `_update_incremental_indicators` 把"tick 命中 H/L 模式"从报错改成跳过
    (见上), 代价是纯 tick 会话(无 freq、无 bar)会静默地从头到尾不推进——
    这比原来"任何 tick 命中 H/L 就报错"更危险, 因为它不报错。此处用
    `tick_only_symbols - bar_seen_symbols` 找出这类 symbol, 在会话结束时
    报错, 而不是在首个 tick 时报错。

    **为何选会话结束而非首个 tick**: `freq` 聚合下, 一个 symbol 的第一个
    合成 bar 要等到第一个聚合区间收尾(数个 tick 之后)才会发出——这正是
    blocker 1 修复后的区间结束打戳语义。若在"首个 tick 且该 symbol 尚无
    bar"时立即报错, 会错误地拒绝这个合法、最终会有 bar 的 freq 会话本身。
    首个 tick 时无法确知"这个 symbol 会不会有 bar", 只有等会话结束才能
    确知。代价是用户要等到回测/报告收尾才能看到这个错误, 而不是第一时间;
    但比起误杀合法的 freq 会话, 这个代价可接受。
    """
    from . import StrategyConfigurationError

    if not strategy._incremental_indicators:
        return
    for name in list(strategy._incremental_indicators.keys()):
        item = _get_incremental_registration(strategy, name)
        never_confirmed = item.intrabar_symbols - item.bar_seen_symbols
        if never_confirmed:
            raise StrategyConfigurationError(
                f"intrabar 指标 {name!r} 的标的 {sorted(never_confirmed)!r} "
                "全程只收到 "
                'tick、从未收到任何 bar: 没有 bar 流就没有"确认", 指标会永远停在'
                "临时值。纯 tick 会话请去掉 intrabar=True, 或给 run_backtest 传 "
                "freq(如 freq='1min')把 tick 聚合成 bar"
            )
        never_had_bar = item.tick_only_symbols - item.bar_seen_symbols
        if never_had_bar:
            raise StrategyConfigurationError(
                f"增量指标 {name!r}(input_mode={item.input_mode!r}) 的标的 "
                f"{sorted(never_had_bar)!r} 全程只收到 tick、从未收到任何 bar: "
                "该 input_mode 需要真实的最高/最低价, tick 的 OHLC 恒等于成交价, "
                "ATR/振幅类指标会恒为 0。请给 run_backtest 传 freq"
                "(如 freq='1min')把 tick 聚合成 bar, 或改用单值模式 "
                "input_mode='source'"
            )


def _bootstrap_incremental_indicators(
    strategy: Any, data: Dict[str, pd.DataFrame]
) -> None:
    """在实时增量更新前，用历史数据预热增量指标."""
    if strategy.is_restored:
        return
    if not strategy._incremental_indicators:
        return
    available_symbols = set(data.keys())
    active_start_time_ns = getattr(strategy, "_active_start_time_ns", None)
    if active_start_time_ns is None:
        return
    bootstrap_applied = False
    for name in list(strategy._incremental_indicators.keys()):
        item = _get_incremental_registration(strategy, name)
        if item.warmup_bars <= 0 or item.precomputed:
            continue
        if item.freq is not None:
            # 窗口周期指标没有可用的离线预热数据(基础数据不是它的周期),
            # 由运行期窗口 bar 驱动。
            continue
        target_symbols = (
            sorted(item.symbols)
            if item.symbols is not None
            else sorted(available_symbols)
        )
        for symbol in target_symbols:
            df = data.get(symbol)
            if df is None or df.empty:
                continue
            if active_start_time_ns is not None and isinstance(
                df.index, pd.DatetimeIndex
            ):
                boundary = pd.Timestamp(active_start_time_ns, unit="ns", tz="UTC")
                if df.index.tz is None:
                    boundary = boundary.tz_localize(None)
                else:
                    boundary = boundary.tz_convert(df.index.tz)
                df = df[df.index < boundary]
                if df.empty:
                    continue
            indicator = _get_incremental_indicator_instance(strategy, name, symbol)
            for _, row in df.tail(item.warmup_bars).iterrows():
                args = _build_incremental_indicator_args(
                    strategy,
                    payload=row,
                    source=item.source,
                    input_mode=item.input_mode,
                )
                indicator.update(*args)
                bootstrap_applied = True
    strategy._incremental_bootstrap_applied = bootstrap_applied


def _get_incremental_registration(strategy: Any, name: str) -> IndicatorDeclaration:
    item = strategy._incremental_indicators[name]
    if isinstance(item, IndicatorDeclaration):
        return item
    legacy_item = cast(Dict[str, Any], item)
    registration = IndicatorDeclaration(
        source=str(legacy_item.get("source", "close")).strip().lower(),
        symbols=legacy_item.get("symbols"),
        input_mode=str(legacy_item.get("input_mode", "source")).strip().lower(),
        warmup_bars=int(legacy_item.get("warmup_bars", 0) or 0),
        factory=legacy_item.get("indicator_factory"),
        base_indicator=legacy_item.get("indicator"),
    )
    strategy._incremental_indicators[name] = registration
    return registration


def _get_incremental_indicator_instance(
    strategy: Any, name: str, symbol: Optional[str] = None
) -> Any:
    registration = _get_incremental_registration(strategy, name)
    resolved_symbol = _resolve_incremental_indicator_symbol(
        strategy, registration, symbol, name
    )
    if resolved_symbol in registration.instances:
        return registration.instances[resolved_symbol]
    if registration.precomputed:
        # PrecomputedIndicator 自己按 symbol 缓存整段结果, 天然多标的,
        # 不套"共享实例"校验
        registration.instances[resolved_symbol] = registration.base_indicator
        return registration.base_indicator
    if registration.factory is not None:
        spare = registration.spare_instance
        if spare is not None:
            registration.spare_instance = None
            indicator = spare
        else:
            indicator = registration.factory()
    elif registration.primary_symbol is None:
        indicator = registration.base_indicator
        registration.primary_symbol = resolved_symbol
    elif registration.primary_symbol == resolved_symbol:
        indicator = registration.base_indicator
    else:
        raise ValueError(
            f"Incremental indicator '{name}' was registered with a shared instance "
            "and cannot be used across multiple symbols. Use factory= "
            "for multi-symbol incremental indicators."
        )
    registration.instances[resolved_symbol] = indicator
    return indicator


def _resolve_incremental_indicator_symbol(
    strategy: Any,
    registration: IndicatorDeclaration,
    symbol: Optional[str],
    name: Optional[str] = None,
) -> str:
    """不指定标的取指标值时, 决定取哪个标的.

    在 ``on_bar`` / ``on_tick`` / 窗口回调里取该回调的标的(框架派发时记在
    ``_indicator_scope_symbol``)。不能用 ``current_bar``: 它在 ``on_timer`` 里
    停在最后处理的那根 bar, 在 ``on_cross_section`` 里是 None, 多标的时会
    静默取到别的标的(#434)。回调之外只在能唯一确定标的时返回, 否则报错。

    :raises ValueError: 回调之外、指标跟踪多个标的
    """
    if symbol is not None:
        return str(symbol)
    scope = getattr(strategy, "_indicator_scope_symbol", None)
    if scope is not None:
        return str(scope)
    if registration.primary_symbol is not None:
        return registration.primary_symbol
    declared = registration.symbols
    if declared is not None:
        candidates = set(declared)
    else:
        candidates = set(registration.instances) | set(registration.history)
        candidates |= set(getattr(strategy, "_last_prices", {}) or {})
    candidates.discard("__default__")
    if len(candidates) == 1:
        return next(iter(candidates))
    if not candidates:
        # 还没有任何标的的数据(如首根 bar 之前): 取值为未就绪
        return "__default__"
    label = repr(name) if name else "该指标"
    preview = sorted(candidates)
    shown = ", ".join(repr(s) for s in preview[:5])
    if len(preview) > 5:
        shown += f" 等 {len(preview)} 个"
    raise ValueError(
        f"指标 {label} 跟踪多个标的({shown}), 在 on_bar/on_tick 之外"
        "(如 on_timer、on_cross_section、on_order)取值必须指定标的: "
        f"用 .of(symbol), 例如 .of({preview[0]!r})[0]"
    )


def _build_incremental_indicator_args(
    strategy: Any, payload: Any, source: str, input_mode: str
) -> Tuple[Any, ...]:
    # Tick 无 open/high/low/close 属性, 直接 getattr 会抛 AttributeError,
    # 故 tick payload 先走名映射; 需要真实 H/L 的模式直接拒绝。
    if isinstance(payload, Tick):
        if input_mode in _TICK_UNSUPPORTED_INPUT_MODES:
            raise ValueError(
                f"input_mode={input_mode!r} 需要真实的最高/最低价, 而 tick 的 "
                "OHLC 恒等于成交价, ATR/振幅类指标会恒为 0。"
                "请给 run_backtest 传 freq(如 freq='1min') 把 tick 聚合成 bar, "
                "或改用单值模式 input_mode='source'"
            )
        if input_mode == "close_volume":
            return (payload.price, payload.volume)
        if input_mode == "source":
            return (getattr(payload, _TICK_SOURCE_ATTR[source]),)
        raise ValueError(f"Unsupported input_mode: {input_mode}")
    if input_mode == "source":
        return (getattr(payload, source),)
    if input_mode == "hl":
        return (payload.high, payload.low)
    if input_mode == "hlc":
        return (payload.high, payload.low, payload.close)
    if input_mode == "ohlc":
        return (payload.open, payload.high, payload.low, payload.close)
    if input_mode == "close_volume":
        return (payload.close, payload.volume)
    raise ValueError(f"Unsupported input_mode: {input_mode}")
