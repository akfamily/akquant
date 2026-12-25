"""``Strategy`` 的指标声明、增量更新与试算实现.

从 :mod:`akquant.strategy` 抽出的指标方法；``Strategy`` 上的同名方法保留原签名
与文档字符串并委托到这里，外部（含测试）对 ``Strategy`` 私有方法的调用保持不变。
函数以 ``strategy`` 为第一参数，沿用 ``strategy_*.py`` 既有风格。
"""

from typing import Any, Callable, Dict, List, Optional, Tuple, Union, cast

import pandas as pd

from .akquant import Bar, Tick
from .chart import CANDLE_ROLES
from .indicator_declaration import (
    DEFAULT_LOOKBACK,
    UNKNOWN_LABEL,
    IndicatorBinding,
    IndicatorDeclaration,
    PartialBar,
    end_stamp_label,
    is_reportable_value,
    peek_indicator,
    resolve_intrabar_default,
    resolve_plot_defaults,
)
from .indicator_recording import declare_plotted_indicators
from .log import get_logger as _get_logger
from .strategy_framework_hooks import is_dual_stream_symbol

# 实盘 subscribe() 告警用: 与 strategy_logging 的 "strategy" 通道同源。
_live_subscribe_logger = _get_logger("strategy")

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
        from .strategy_window import parse_window_freq, window_freqs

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
        from .precomputed import PrecomputedIndicator as _Precomputed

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
    from .precomputed import PrecomputedIndicator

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


def _check_candle_key_collision(
    strategy: Any, name: str, outs: Optional[Tuple[str, ...]], candle: bool
) -> None:
    """同一 owner 内, candle 分量键不能与其他声明的上报键重名(先后顺序都查).

    否则 ``ha.open`` 这条普通线和 candle 组 ``ha`` 的 open 分量会落到同一个
    ``(owner, indicator_key)`` 定义上, 前端拼 K 线时混进别的指标的点。

    :raises ValueError: 重名
    """
    if outs:
        new_keys = {f"{name}.{out}" for out in outs}
    else:
        new_keys = {name}
    for other_name, other in strategy._incremental_indicators.items():
        if other_name == name:
            continue  # 同名重声明是覆盖, 不是撞键
        other_candle = other.render_type == "candle"
        if not (candle or other_candle):
            continue
        other_keys = {entry.key for entry in other.report_entries(other_name, None)}
        clash = sorted(new_keys & other_keys)
        if clash:
            group = name if candle else other_name
            raise ValueError(
                f"I(name={name!r}) 的上报键 {clash!r} 与本策略 candle 指标 "
                f"{group!r} 的分量键重名; 请换一个 name"
            )


def _claim_indicator_name(
    strategy: Any,
    indicator_name: str,
    indicator: Any,
    factory: Optional[Callable[[], Any]],
) -> None:
    """登记本轮声明的指标名, 同一轮里第二次出现则报错.

    "一轮"指首跑的 ``__init__`` + ``on_start``, 或 warm start 恢复时重跑的
    那一遍 ``on_start``(``_on_start_internal`` 在恢复开始时清空登记)。
    不能用 ``_incremental_indicators`` 的键判断: 恢复时字典里本来就有首跑
    的声明, 重跑 ``on_start`` 的同名声明是合法的。
    """
    declared: Dict[str, str] = strategy.__dict__.setdefault(
        "_declared_indicator_names", {}
    )
    if indicator is not None:
        kind = type(indicator).__name__
    else:
        kind = str(getattr(factory, "__name__", "") or "factory")
    previous = declared.get(indicator_name)
    if previous is not None:
        raise ValueError(
            f"指标名 {indicator_name!r} 重复声明: 第一次是 {previous}, "
            f"第二次是 {kind}。同名声明会互相覆盖, 两个指标读到同一组值; "
            f"请给其中一个换一个 name=(省略 name 时按类名自动编号, "
            f"显式名字也不能与自动编号 ema、ema_2 等撞名)。"
            f"指标声明应放在 on_start（或 __init__）里, 不要写在 on_bar 等"
            f"回调中: 在回调里声明会从第二根 bar 起因重名而报错"
        )
    declared[indicator_name] = kind


def _resolve_indicator_name(
    strategy: Any,
    name: Optional[str],
    indicator: Any,
    factory: Optional[Callable[[], Any]],
) -> str:
    """省略 ``name`` 时按指标类名生成一个稳定且不重名的标识.

    稳定很重要: warm start 恢复时 ``on_start`` 会重跑一遍声明, 生成的名字
    必须与存档里的一致才能命中 ``is_restored`` 分支。同一个策略里声明顺序
    不变, 生成的序号就不变。
    """
    explicit = str(name or "").strip()
    if explicit:
        return explicit
    if indicator is not None:
        base = type(indicator).__name__.lower()
    else:
        factory_name = str(getattr(factory, "__name__", "")).strip("_").lower()
        base = (
            factory_name if factory_name and factory_name != "<lambda>" else "indicator"
        )
    # 按声明顺序计数而非查字典是否已占用: 后者在 warm start 恢复时(字典已
    # 含首跑的声明)会永远追加后缀, 让恢复的状态被孤立。
    counts: Dict[str, int] = strategy.__dict__.setdefault(
        "_indicator_auto_name_counts", {}
    )
    ordinal = counts.get(base, 0) + 1
    counts[base] = ordinal
    return base if ordinal == 1 else f"{base}_{ordinal}"


def _prepare_indicators(strategy: Any, data: Dict[str, pd.DataFrame]) -> None:
    """把声明过的向量化预计算指标在数据加载后整段算完并缓存."""
    if not strategy._precomputed_indicators:
        return

    for ind in strategy._precomputed_indicators:
        for sym, df in data.items():
            # Calculate and cache inside indicator
            ind(df, sym)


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
    from .strategy_window import base_interval_minutes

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
    from .strategy_window import base_interval_minutes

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
    from .strategy import StrategyConfigurationError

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


def _normalize_indicator_symbols(
    strategy: Any,
    symbols: Optional[Union[str, List[str], Tuple[str, ...], set[str]]],
) -> Optional[set[str]]:
    if symbols is None:
        return None
    if isinstance(symbols, str):
        symbol_text = symbols.strip()
        if not symbol_text:
            raise ValueError("symbols cannot contain empty symbol")
        return {symbol_text}
    if isinstance(symbols, (list, tuple, set)):
        normalized: set[str] = set()
        for symbol in symbols:
            symbol_text = str(symbol).strip()
            if not symbol_text:
                raise ValueError("symbols cannot contain empty symbol")
            normalized.add(symbol_text)
        if not normalized:
            raise ValueError("symbols cannot be empty")
        return normalized
    raise TypeError("symbols must be str, list[str], tuple[str, ...], set[str]")


def _normalize_incremental_input_mode(
    strategy: Any, source: str, input_mode: str
) -> str:
    input_mode_key = str(input_mode).strip().lower()
    valid_modes = {"source", "hl", "hlc", "ohlc", "close_volume"}
    if input_mode_key not in valid_modes:
        raise ValueError(
            "input_mode must be one of: source, hl, hlc, ohlc, close_volume"
        )
    if input_mode_key == "source" and source not in {
        "open",
        "high",
        "low",
        "close",
        "volume",
    }:
        raise ValueError("source must be one of: open, high, low, close, volume")
    return input_mode_key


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
