"""``Strategy`` 的指标声明、增量更新与试算实现.

从 :mod:`akquant.strategy` 抽出的指标方法；``Strategy`` 上的同名方法保留原签名
与文档字符串并委托到这里，外部（含测试）对 ``Strategy`` 私有方法的调用保持不变。
函数以 ``strategy`` 为第一参数，沿用 ``strategy_*.py`` 既有风格。

原 ``strategy/indicators.py`` 的实现按职责拆入 ``_indicator_declare``（声明期
命名与归一化）、``_indicator_state``（注册表/取值/取参/生命周期钩子）、
``_indicator_intrabar``（盘中试算与未收盘基础 bar）三个私有模块；``I()`` 与
增量维护 ``_update_incremental_indicators`` 留在本模块，并再导出原有全部模块级
名字，导入路径保持不变。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple, Union, cast

from ..akquant import Bar, Tick
from ..chart import CANDLE_ROLES
from ..indicator_declaration import (
    DEFAULT_LOOKBACK,
    IndicatorBinding,
    IndicatorDeclaration,
    resolve_intrabar_default,
    resolve_plot_defaults,
)
from ..indicator_recording import declare_plotted_indicators
from ._indicator_declare import (
    _check_candle_key_collision,
    _claim_indicator_name,
    _normalize_incremental_input_mode,
    _normalize_indicator_symbols,
    _resolve_indicator_name,
)
from ._indicator_intrabar import (
    _intrabar_interval_ns,
    _intrabar_label,
    _intrabar_stream_allowed,
    _live_subscribe_logger,
    _note_confirmed_base_bar,
    _peek_base_intrabar,
    _peek_forming_bar,
    _peek_intrabar_indicators,
    _track_intrabar_partial,
    _verify_intrabar_label,
)
from ._indicator_state import (
    _TICK_SOURCE_ATTR,
    _TICK_UNSUPPORTED_INPUT_MODES,
    _bootstrap_incremental_indicators,
    _build_incremental_indicator_args,
    _check_incremental_hl_bar_coverage,
    _get_incremental_indicator_instance,
    _get_incremental_registration,
    _prepare_indicators,
    _report_declared_indicator,
    _resolve_incremental_indicator_symbol,
)
from .framework_hooks import is_dual_stream_symbol


def I(  # noqa: E743 单字母方法名是刻意的: 对标 backtesting.py 的 self.I()
    strategy: Any,
    indicator: Any = None,
    *,
    source: str = "close",
    input_mode: str = "source",
    symbols: Optional[Union[str, List[str], Tuple[str, ...], set[str]]] = None,
    freq: Optional[str] = None,
    warmup_bars: int = 0,
    lookback: int = DEFAULT_LOOKBACK,
    name: Optional[str] = None,
    factory: Optional[Callable[[], Any]] = None,
    outputs: Optional[Tuple[str, ...]] = None,
    plot: Optional[bool] = None,
    pane: Optional[int] = None,
    render_type: Optional[str] = None,
    color: Optional[str] = None,
    label: Optional[str] = None,
    unit: Optional[str] = None,
    precision: Optional[int] = None,
    reference_lines: Optional[list[Dict[str, Any]]] = None,
    scale_group: Optional[str] = None,
    intrabar: Optional[bool] = None,
) -> IndicatorBinding:
    """声明一个指标: 自动增量更新 + 序列回溯.

    对标 TradingView Pine Script 的 ``ta.*``。返回的绑定对象支持
    ``ind[0]``(当前 bar)/``ind[1]``(上一根) 回溯, 越界返回 ``None``。

    ``self.params`` 在 ``__new__`` 里就已注入, ``__init__`` 与 ``on_start``
    都能声明参数化指标(``optimize.py`` 要扫的那些), 推荐 ``on_start``: 热启动
    恢复会重跑 ``on_start`` 而不重跑 ``__init__``, 且引擎上下文在 ``on_start``
    才就绪。``subscribe_bars`` 仍只能在 ``__init__``, 本方法的 ``freq=`` 校验
    该周期已订阅。

    画不画由脚本类型决定: 在 ``aq.Indicator`` 指标脚本里默认画(位置由类定义行
    ``overlay`` 决定: True 主图, False 本脚本附图 1), 在 ``aq.Strategy`` 里默认
    不画——策略里的指标多用于判断, 且实盘 sink 每点一个事件, 全开会淹没前端。
    ``plot=True/False`` 显式覆盖; ``pane``/``color`` 等只决定画在哪、长什么样。
    未就绪(值为 ``None``/``NaN``)的点不上报——Pine 预热期是 ``na``。

    :param indicator: 指标实例, 需有 ``update()``; 与 ``factory`` 二选一
    :param factory: 多标的场景下的指标工厂, 每个 symbol 造一个独立实例
    :param lookback: 回溯缓冲深度, 有界(实盘是无限流)
    :param name: 指标标识, 省略时按指标类名自动生成
    :param plot: 是否自动上报绘图点; ``None`` 表示按脚本类型取默认
    :param pane: 0 主图, >=1 本脚本内的附图编号; ``None`` 按脚本类型取默认
    :param intrabar: bar 未闭合期间是否试算临时值(对齐 Pine 的 realtime bar):
        有临时值时 ``[0]`` 是它、``[1]`` 是上一根已确认, ``binding.confirmed``
        告知当前 ``[0]`` 是否已确认; 流事件带 ``confirmed=false``。窗口周期
        指标(``freq=``)在每根基础 bar 上用未闭合窗口快照试算; 基础周期指标在
        每笔 tick 上用形成中的 bar 试算——此时 **tick 不再 update() 它**,
        只有 bar 闭合才推进状态。行情源经 ``DataFeed.add_forming_bar`` 推来
        未收盘 K 线时(bar 驱动的实盘会话), 基础周期指标同样在它上面试算。
        关闭时: tick/bar 双流的标的上基础
        周期指标只由 bar 推进(tick 不 update); 纯 tick 会话(无 bar)里 tick
        照旧 update, 纯 tick 策略依赖此行为。
        省略(``None``)时按脚本类型取默认: ``aq.Strategy`` 里关闭;
        ``aq.Indicator`` 指标脚本里, 基础周期的增量指标开启(``on_bar`` 里读到的
        仍是确认值), 窗口周期指标与预计算指标关闭。由默认值开启的只在真实行情上
        试算: 纯 tick 会话里 tick 照旧 update, ``simulate_ticks`` 的模拟 tick 上
        不试算; 要在这两种场合试算或关闭默认, 显式传 ``True``/``False``。
    :return: 可下标回溯的绑定代理
    """
    freq_label: Optional[str] = None
    if freq is not None:
        from .window import parse_window_freq, window_freqs

        freq_label, _ = parse_window_freq(freq)
        if freq_label not in window_freqs(strategy):
            raise ValueError(
                f"I(freq={freq!r}) 未订阅该周期, "
                f"请先在 __init__ 里 subscribe_bars({freq_label!r})"
            )
    # 只归一一次: outputs 可能是生成器, 多次遍历会读到空
    outs: Optional[Tuple[str, ...]] = (
        None if outputs is None else tuple(str(o) for o in outputs)
    )
    candle = str(render_type or "").strip().lower() == "candle"
    if candle and (
        outs is None or len(outs) != len(CANDLE_ROLES) or set(outs) != set(CANDLE_ROLES)
    ):
        raise ValueError(
            f"I(render_type='candle') 要求 outputs 恰好是 "
            f"{CANDLE_ROLES!r} 这四个(顺序不限), 收到 outputs={outs!r}"
        )
    indicator_name = _resolve_indicator_name(strategy, name, indicator, factory)
    _claim_indicator_name(strategy, indicator_name, indicator, factory)
    # warm start 恢复: 声明照旧执行(on_start 会重跑), 但不能覆盖已恢复的
    # 指标状态, 否则预热白做。
    if strategy.is_restored and indicator_name in strategy._incremental_indicators:
        restored = strategy._incremental_indicators[indicator_name]
        if (
            indicator is not None
            and getattr(strategy, "_live_market_data_owner", False)
            and isinstance(restored, IndicatorDeclaration)
            and restored.factory is None
            and not restored.precomputed
        ):
            # 存档里的实例带着状态; 这次重跑声明传进来的新实例没人用, 正好
            # 留作初始状态副本, 供 replace_history 重建。
            restored.pristine = indicator
        return IndicatorBinding(strategy, indicator_name)
    _check_candle_key_collision(strategy, indicator_name, outs, candle)
    if indicator is not None and factory is not None:
        raise ValueError("indicator and factory cannot both be provided")
    if indicator is None and factory is None:
        raise ValueError("indicator or factory is required")
    spare_instance: Any = None
    if factory is not None:
        # 先造一个实例看类型: 纯预计算指标(PrecomputedIndicator 且没有自己
        # 实现 update)自己按标的缓存整段结果, 天然多标的, 按直接传实例处理
        # ——否则会被当成增量指标, 每根 bar 调 update() 抛 NotImplementedError
        # (#434)。继承它又实现了 update() 的类(examples/60)一直按增量用,
        # 保持不变。增量指标把这个实例留给第一个标的, factory 不多调用一次。
        from ..precomputed import PrecomputedIndicator as _Precomputed

        probe = factory()
        if (
            isinstance(probe, _Precomputed)
            and type(probe).update is _Precomputed.update
        ):
            indicator, factory = probe, None
        else:
            spare_instance = probe
    if int(warmup_bars) < 0:
        raise ValueError("warmup_bars must be >= 0")
    if int(lookback) < 1:
        raise ValueError("lookback must be >= 1")
    source_key = str(source).strip().lower()
    # 分派: 有 update() 走增量, 是 PrecomputedIndicator 走向量化预计算。删掉
    # 原先的互斥模式开关后, 两者可在同一个策略里共存。
    # 局部导入避免与 precomputed.py 的循环依赖(该模块顶层只在 TYPE_CHECKING
    # 下导入 PrecomputedIndicator, 运行期拿不到)。
    from ..precomputed import PrecomputedIndicator

    is_precomputed = isinstance(indicator, PrecomputedIndicator)
    if is_precomputed and getattr(strategy, "_live_market_data_owner", False):
        # 实盘没有完整的历史 DataFrame, _prepare_indicators 永远不会跑,
        # get_value 恒 NaN —— 静默返回是最坏的失败方式(用户以为策略在正常
        # 运行)。run_live 装配时已打上 _live_market_data_owner 标记。
        raise ValueError(
            "实盘不支持向量化预计算指标 "
            "self.I(PrecomputedIndicator(...)): 实盘没有完整的"
            "历史 DataFrame。请改用增量指标, 如 self.I(aq.SMA(20), ...)"
        )
    if intrabar and is_precomputed:
        raise ValueError(
            "I(intrabar=True) 不支持向量化预计算指标: 它没有可试算的增量状态"
        )
    if is_precomputed and int(warmup_bars) > 0:
        raise ValueError(
            "I(warmup_bars=) 对向量化预计算指标无意义: 它在数据加载后整段算完, "
            "没有需要预热的增量状态"
        )
    cls = type(strategy)
    resolved_intrabar, intrabar_implicit = resolve_intrabar_default(
        is_indicator_script=bool(cls._aq_is_indicator_script),
        intrabar=intrabar,
        base_freq=freq_label is None,
        precomputed=is_precomputed,
    )
    if resolved_intrabar and freq_label is None:
        strategy._has_base_intrabar = True
    if is_precomputed:
        if freq_label is not None:
            raise ValueError(
                "I(freq=) 不支持向量化预计算指标: 预计算按基础数据整段计算, "
                "窗口周期请改用增量指标(有 update() 的对象)"
            )
        strategy._precomputed_indicators.append(indicator)
    resolved_plot, resolved_pane = resolve_plot_defaults(
        is_indicator_script=bool(cls._aq_is_indicator_script),
        overlay=bool(getattr(cls, "_aq_overlay", False)),
        plot=plot,
        pane=pane,
    )
    strategy._incremental_indicators[indicator_name] = IndicatorDeclaration(
        source=source_key,
        symbols=_normalize_indicator_symbols(strategy, symbols),
        input_mode=_normalize_incremental_input_mode(strategy, source_key, input_mode),
        warmup_bars=int(warmup_bars),
        factory=factory,
        base_indicator=indicator,
        spare_instance=spare_instance,
        freq=freq_label,
        lookback=int(lookback),
        precomputed=is_precomputed,
        intrabar=resolved_intrabar,
        intrabar_implicit=intrabar_implicit,
        outputs=outs,
        plot=resolved_plot,
        pane=resolved_pane,
        render_type=(
            "candle"
            if candle
            else ("line" if render_type is None else str(render_type))
        ),
        color=color,
        label=label,
        unit=unit,
        precision=precision,
        reference_lines=reference_lines,
        scale_group=scale_group,
    )
    if getattr(strategy, "_live_market_data_owner", False):
        # 只在实盘留一份初始状态, replace_history 重建指标时用(__init__ 里的
        # 声明早于实盘标记, 由 runner 在装配时补留)。回测、网格搜索不留: 那里
        # 用不到, 而自写指标的复制可能很贵。
        strategy._incremental_indicators[indicator_name].capture_pristine(strategy)
    recorder = getattr(strategy, "_indicator_recorder", None)
    if resolved_plot and recorder is not None:
        # 挂载后的声明(如 on_start 里)即时登记, 让实时流在第一个点之前
        # 就知道同名冲突; 挂载前(__init__)的声明由挂载点补登。
        declare_plotted_indicators(strategy, recorder, [indicator_name])
    return IndicatorBinding(strategy, indicator_name)


def _update_incremental_indicators(strategy: Any, bar: Union[Bar, Tick]) -> None:
    if not strategy._incremental_indicators:
        # 只画图、不声明 self.I 的策略也要维护未收盘帧的过期水位
        if getattr(strategy, "_has_forming_callback", False):
            _note_confirmed_base_bar(strategy, bar)
        return
    bar_symbol = getattr(bar, "symbol", None)
    covered = strategy.__dict__.get("_replaced_history_tails")
    if covered and not isinstance(bar, Tick):
        # replace_history 时已入账的 bar(新历史里已有的、或被换掉的旧历史里的:
        # 排在调用方之后的策略实例收到的当前 bar、引擎里已闭合尚未派发的窗口
        # bar、时间戳不晚于新历史末尾而行情后到的 bar): 不再推进指标。基础序列的
        # 记录在该标的出现更晚的 bar 后由 on_bar_event 清除。
        tail = covered.get((bar_symbol, getattr(bar, "freq", None)))
        if tail is not None and int(bar.timestamp) <= tail:
            # 由 tick 攒出的在形成基础 bar 仍要随这根 bar 的闭合弹掉
            _track_intrabar_partial(strategy, bar)
            return
    active_start_time_ns = getattr(strategy, "_active_start_time_ns", None)
    if (
        getattr(strategy, "_incremental_bootstrap_applied", False)
        and active_start_time_ns is not None
        and int(getattr(bar, "timestamp", active_start_time_ns))
        < int(active_start_time_ns)
        # 引导只覆盖基础周期指标; 窗口 bar 驱动的 freq 指标没有被引导过。
        and getattr(bar, "freq", None) is None
    ):
        return
    is_tick_payload = isinstance(bar, Tick)
    partial = _track_intrabar_partial(strategy, bar)
    for name in list(strategy._incremental_indicators.keys()):
        item = _get_incremental_registration(strategy, name)
        symbol_filter = item.symbols
        if symbol_filter is not None and bar_symbol not in symbol_filter:
            continue
        payload_freq = getattr(bar, "freq", None)  # Tick 无该属性 → None
        if item.freq != payload_freq:
            continue
        if (
            is_tick_payload
            and item.intrabar
            and item.freq is None
            and not item.precomputed
            and partial is not None
            and (
                not item.intrabar_implicit
                or (
                    not strategy._framework_simulated_ticks
                    and is_dual_stream_symbol(strategy, bar_symbol)
                )
            )
        ):
            # intrabar 的基础周期指标: tick 只试算不提交, bar 闭合才 update。
            # 放在 H/L 跳过之前——形成中 bar 有真实 H/L, ATR 之类也能试算。
            # 指标脚本里由默认值开启的(intrabar_implicit)只在真实的双流行情上
            # 试算: 纯 tick 会话没有 bar 来确认, tick 照旧走下面的 update;
            # 模拟 tick 上的临时值没有显示价值, 按未开启处理(下面的双流分支跳过)。
            _peek_base_intrabar(strategy, name, item, cast(Tick, bar), partial)
            continue
        if (
            is_tick_payload
            and item.freq is None
            and is_dual_stream_symbol(strategy, bar_symbol)
        ):
            # 双流标的: 基础周期指标只由 bar 推进。tick 与基础 bar 的 freq
            # 都是 None, 不在此拦下则两者各 update() 一次, 收盘值混进逐笔价。
            # 纯 tick 会话(无 bar)不走这里, tick 照旧推进。
            continue
        if is_tick_payload and item.input_mode in _TICK_UNSUPPORTED_INPUT_MODES:
            # H/L 类指标要真实的最高/最低价, tick 的 OHLC 恒等无法提供。
            # `freq` 聚合会话与混合 [Bar, Tick] 输入下, 这个 symbol 的合成/
            # 原始 bar 会驱动该指标, 这一笔 tick 只需跳过, 不该让整个会话
            # 报错——是否"这个 symbol 真的从未有过 bar"要等会话结束才能
            # 确知(见 `_check_incremental_hl_bar_coverage`), 这里只记录、不
            # 报错。
            if bar_symbol is not None:
                item.tick_only_symbols.add(str(bar_symbol))
            continue
        if not is_tick_payload and bar_symbol is not None:
            item.bar_seen_symbols.add(str(bar_symbol))
        resolved_symbol = _resolve_incremental_indicator_symbol(
            strategy, item, bar_symbol
        )
        if item.precomputed:
            # 预计算指标在数据加载阶段已整段算完, 运行期只按当前时间戳
            # asof 查询, 不调 update()。
            value = item.base_indicator.get_value(
                resolved_symbol, getattr(bar, "timestamp", None)
            )
        else:
            ind = _get_incremental_indicator_instance(strategy, name, bar_symbol)
            args = _build_incremental_indicator_args(
                strategy,
                payload=bar,
                source=item.source,
                input_mode=item.input_mode,
            )
            ind.update(*args)
            # 取 `value` 而非 `update()` 的返回值: 用户自写指标常让 update
            # 返回 None 而把结果放在 `value` 属性上(见 examples/60)。
            value = getattr(ind, "value", None)
        item.push_value(resolved_symbol, value)
        item.clear_provisional(resolved_symbol)
        if item.plot:
            # 时间戳取事件自身的: 窗口 bar 回调里 current_bar 此刻仍是基础
            # bar, 正常闭合时两者恰好相等, 尾部 flush 时窗口标签(ceil)与
            # 最后一根基础 bar 不同, 不显式传会把窗口点打到错误的时间上。
            _report_declared_indicator(
                strategy,
                name,
                item,
                resolved_symbol,
                value,
                timestamp=int(getattr(bar, "timestamp")),
                interval_start=getattr(bar, "interval_start", None),
            )
    if isinstance(bar, Bar) and bar.freq is None:
        if bar_symbol is not None and (
            getattr(strategy, "_has_base_intrabar", False)
            or getattr(strategy, "_has_forming_callback", False)
        ):
            _note_confirmed_base_bar(strategy, bar)
        _peek_intrabar_indicators(strategy, bar)


__all__ = [
    "I",
    "_TICK_SOURCE_ATTR",
    "_TICK_UNSUPPORTED_INPUT_MODES",
    "_bootstrap_incremental_indicators",
    "_build_incremental_indicator_args",
    "_check_candle_key_collision",
    "_check_incremental_hl_bar_coverage",
    "_claim_indicator_name",
    "_get_incremental_indicator_instance",
    "_get_incremental_registration",
    "_intrabar_interval_ns",
    "_intrabar_label",
    "_intrabar_stream_allowed",
    "_live_subscribe_logger",
    "_normalize_incremental_input_mode",
    "_normalize_indicator_symbols",
    "_note_confirmed_base_bar",
    "_peek_base_intrabar",
    "_peek_forming_bar",
    "_peek_intrabar_indicators",
    "_prepare_indicators",
    "_report_declared_indicator",
    "_resolve_incremental_indicator_symbol",
    "_resolve_indicator_name",
    "_track_intrabar_partial",
    "_update_incremental_indicators",
    "_verify_intrabar_label",
]
