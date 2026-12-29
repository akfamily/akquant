"""策略指标声明、订阅与增量更新 mixin.

从 ``strategy.py`` 拆出, 由 :class:`akquant.strategy.Strategy` 继承; 实现仍在
``strategy_indicators.py``, 本模块只承载方法定义与文档。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union

import pandas as pd

from .akquant import Bar, Tick
from .indicator_declaration import (
    DEFAULT_LOOKBACK,
    IndicatorBinding,
    IndicatorDeclaration,
    PartialBar,
)
from .strategy_indicators import I as _I_impl
from .strategy_indicators import (
    _bootstrap_incremental_indicators as _bootstrap_incremental_indicators_impl,
)
from .strategy_indicators import (
    _build_incremental_indicator_args as _build_incremental_indicator_args_impl,
)
from .strategy_indicators import (
    _check_candle_key_collision as _check_candle_key_collision_impl,
)
from .strategy_indicators import (
    _check_incremental_hl_bar_coverage as _check_incremental_hl_bar_coverage_impl,
)
from .strategy_indicators import _claim_indicator_name as _claim_indicator_name_impl
from .strategy_indicators import (
    _get_incremental_indicator_instance as _get_incremental_indicator_instance_impl,
)
from .strategy_indicators import (
    _get_incremental_registration as _get_incremental_registration_impl,
)
from .strategy_indicators import _intrabar_interval_ns as _intrabar_interval_ns_impl
from .strategy_indicators import _intrabar_label as _intrabar_label_impl
from .strategy_indicators import (
    _intrabar_stream_allowed as _intrabar_stream_allowed_impl,
)
from .strategy_indicators import _live_subscribe_logger as _live_subscribe_logger
from .strategy_indicators import (
    _normalize_incremental_input_mode as _normalize_incremental_input_mode_impl,
)
from .strategy_indicators import (
    _normalize_indicator_symbols as _normalize_indicator_symbols_impl,
)
from .strategy_indicators import (
    _note_confirmed_base_bar as _note_confirmed_base_bar_impl,
)
from .strategy_indicators import _peek_base_intrabar as _peek_base_intrabar_impl
from .strategy_indicators import _peek_forming_bar as _peek_forming_bar_impl
from .strategy_indicators import (
    _peek_intrabar_indicators as _peek_intrabar_indicators_impl,
)
from .strategy_indicators import _prepare_indicators as _prepare_indicators_impl
from .strategy_indicators import (
    _report_declared_indicator as _report_declared_indicator_impl,
)
from .strategy_indicators import (
    _resolve_incremental_indicator_symbol as _resolve_incremental_indicator_symbol_impl,
)
from .strategy_indicators import (
    _resolve_indicator_name as _resolve_indicator_name_impl,
)
from .strategy_indicators import (
    _track_intrabar_partial as _track_intrabar_partial_impl,
)
from .strategy_indicators import (
    _update_incremental_indicators as _update_incremental_indicators_impl,
)
from .strategy_indicators import _verify_intrabar_label as _verify_intrabar_label_impl


class _IndicatorMixin:
    """指标声明 ``self.I()``、订阅与增量/盘中试算 (公开 API 的 mixin 宿主)."""

    if TYPE_CHECKING:
        _subscriptions: List[str]
        _warned_live_subscriptions: set[str]
        _live_market_data_owner: bool

    def I(  # noqa: E743 单字母方法名是刻意的: 对标 backtesting.py 的 self.I()
        self,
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
        return _I_impl(
            self,
            indicator,
            source=source,
            input_mode=input_mode,
            symbols=symbols,
            freq=freq,
            warmup_bars=warmup_bars,
            lookback=lookback,
            name=name,
            factory=factory,
            outputs=outputs,
            plot=plot,
            pane=pane,
            render_type=render_type,
            color=color,
            label=label,
            unit=unit,
            precision=precision,
            reference_lines=reference_lines,
            scale_group=scale_group,
            intrabar=intrabar,
        )

    def _check_candle_key_collision(
        self, name: str, outs: Optional[Tuple[str, ...]], candle: bool
    ) -> None:
        """同一 owner 内, candle 分量键不能与其他声明的上报键重名(先后顺序都查).

        否则 ``ha.open`` 这条普通线和 candle 组 ``ha`` 的 open 分量会落到同一个
        ``(owner, indicator_key)`` 定义上, 前端拼 K 线时混进别的指标的点。

        :raises ValueError: 重名
        """
        return _check_candle_key_collision_impl(self, name, outs, candle)

    def _claim_indicator_name(
        self, indicator_name: str, indicator: Any, factory: Optional[Callable[[], Any]]
    ) -> None:
        """登记本轮声明的指标名, 同一轮里第二次出现则报错.

        "一轮"指首跑的 ``__init__`` + ``on_start``, 或 warm start 恢复时重跑的
        那一遍 ``on_start``(``_on_start_internal`` 在恢复开始时清空登记)。
        不能用 ``_incremental_indicators`` 的键判断: 恢复时字典里本来就有首跑
        的声明, 重跑 ``on_start`` 的同名声明是合法的。
        """
        return _claim_indicator_name_impl(self, indicator_name, indicator, factory)

    def _resolve_indicator_name(
        self, name: Optional[str], indicator: Any, factory: Optional[Callable[[], Any]]
    ) -> str:
        """省略 ``name`` 时按指标类名生成一个稳定且不重名的标识.

        稳定很重要: warm start 恢复时 ``on_start`` 会重跑一遍声明, 生成的名字
        必须与存档里的一致才能命中 ``is_restored`` 分支。同一个策略里声明顺序
        不变, 生成的序号就不变。
        """
        return _resolve_indicator_name_impl(self, name, indicator, factory)

    def _set_live_market_data_owner(self) -> None:
        """标记本策略运行于实盘(行情订阅集由 run_live 的 instruments 决定).

        由 :class:`~akquant.live._runner.LiveRunner` 在装配阶段调用。
        """
        self._live_market_data_owner = True

    def subscribe(self, instrument_id: str) -> None:
        """
        Subscribe to market data for an instrument.

        回测: 未传 ``symbols`` 时, ``run_backtest`` 会把 ``_subscriptions``
        并入标的集合。**传了 ``symbols`` 时** 只能订阅 ``symbols`` 之内的标的,
        订阅集外的标的会抛 ``ValueError`` —— 时序上无法自动并入(``on_start``
        在数据加载之后才跑), 且「声明只跑这些, 又订阅别的」自相矛盾。

        实盘: 由 ``run_live`` 装上转发器后, 调用会把 ``instruments`` 与各 slot
        订阅的并集下发到行情网关(网关的 subscribe 是整集替换语义)。若该 broker
        没有行情网关(如 ``broker='middleware'`` 的 ``market_gateway=None``), 则无处可
        下发, 退回记录一条 warning。实盘不做白名单校验。

        :param instrument_id: The instrument identifier (e.g., '600000').
        :raises ValueError: 回测且显式传了 ``symbols`` 时, 订阅了白名单外的标的。
        """
        whitelist = getattr(self, "_symbol_whitelist", None)
        if whitelist is not None and instrument_id not in whitelist:
            raise ValueError(
                f"subscribe({instrument_id!r}) 与 symbols 冲突: 该标的不在 "
                f"symbols={sorted(whitelist)} 之内。传了 symbols 就表示"
                "「只跑这些标的」, 请把它加进 symbols, 或去掉这次 subscribe。"
            )
        # 先入账再转发: 转发器算的是 _subscriptions 的并集, 顺序颠倒会漏掉本次。
        if instrument_id not in self._subscriptions:
            self._subscriptions.append(instrument_id)

        if not getattr(self, "_live_market_data_owner", False):
            return

        forwarder = getattr(self, "_live_subscription_forwarder", None)
        if callable(forwarder):
            forwarder()
            return

        warned = getattr(self, "_warned_live_subscriptions", None)
        if warned is None:
            warned = set()
            self._warned_live_subscriptions = warned
        # 逐 symbol 只告警一次: 用户可能在 on_bar 里按条件 subscribe。
        if instrument_id not in warned:
            warned.add(instrument_id)
            _live_subscribe_logger.warning(
                "实盘下 subscribe(%r) 不会订阅行情: 该 broker 未提供行情网关, "
                "请把该标的加入 run_live(instruments=[...])",
                instrument_id,
            )

    def _prepare_indicators(self, data: Dict[str, pd.DataFrame]) -> None:
        """把声明过的向量化预计算指标在数据加载后整段算完并缓存."""
        return _prepare_indicators_impl(self, data)

    def _update_incremental_indicators(self, bar: Union[Bar, Tick]) -> None:
        return _update_incremental_indicators_impl(self, bar)

    def _track_intrabar_partial(
        self, payload: Union[Bar, Tick]
    ) -> Optional[PartialBar]:
        """维护每个 symbol 形成中的基础 bar; 返回本笔 tick 所属的 PartialBar.

        tick → 开新 bar 或并入; 基础 bar 闭合 → 弹出该 symbol 的 partial, 并用它
        的最后一笔 tick 反算 :func:`end_stamp_label` 与真实 ``bar.timestamp`` 比对:
        不符说明行情源不是区间末打戳, 之后该 symbol 的临时点只算不发(前端拿不到
        可覆盖的同 time 确认点), 告警一次。窗口 bar 与之无关, 不动 partial。
        """
        return _track_intrabar_partial_impl(self, payload)

    def _intrabar_interval_ns(self) -> Optional[int]:
        return _intrabar_interval_ns_impl(
            self,
        )

    def _intrabar_label(self, symbol: str, timestamp_ns: int, interval: int) -> int:
        """时刻 ``timestamp_ns`` 的 tick 所属基础 bar 将来闭合时的时间戳.

        框架注入了合成基础 bar 所用的时段解析器(``_framework_tick_bar_resolver``:
        回测 ``freq=`` 聚合、实盘网关接了解析器的聚合器)时按它分桶, 否则按绝对时间
        取整(:func:`end_stamp_label`)。
        """
        return _intrabar_label_impl(self, symbol, timestamp_ns, interval)

    def _verify_intrabar_label(self, closed: PartialBar, bar_ts: int) -> None:
        return _verify_intrabar_label_impl(self, closed, bar_ts)

    def _peek_base_intrabar(
        self,
        name: str,
        item: IndicatorDeclaration,
        tick: Tick,
        partial: PartialBar,
    ) -> None:
        """基础周期指标在一笔 tick 上的试算: 用形成中 bar 喂副本, 原状态不动."""
        return _peek_base_intrabar_impl(self, name, item, tick, partial)

    def _note_confirmed_base_bar(self, bar: Any) -> None:
        """记下该标的最新已收盘基础 bar 的时间戳(未收盘帧的过期判据)."""
        return _note_confirmed_base_bar_impl(self, bar)

    def _peek_forming_bar(self, bar: Bar) -> bool:
        """行情源推来的未收盘基础 bar: 给 ``intrabar`` 的基础周期指标试算临时值.

        ``bar.timestamp`` 就是这一桶将来收盘 bar 的时间戳, 临时点与确认点同 time,
        前端按 time 覆盖。时间戳不晚于该标的最近一根已确认基础 bar 的, 是迟到的
        旧帧, 丢弃并返回 ``False``。试算用指标**副本**(见 :func:`peek_indicator`),
        原状态不变。

        单个指标试算失败时跳过本次并只告警一次(之后每帧仍会重试): 试算点是锦上添花,
        不能因为它中断会话(同一个错误若出在确认 bar 上, 仍按原路径报错)。
        """
        return _peek_forming_bar_impl(self, bar)

    def _peek_intrabar_indicators(self, bar: Bar) -> None:
        """基础 bar 闭合后, 给开了 ``intrabar`` 的窗口指标试算临时值.

        用 ``ctx.current_window()`` 的未闭合快照喂指标**副本**(见
        :func:`peek_indicator`), 原状态不受污染; 快照的 ``timestamp`` 就是该窗口
        将来闭合的标签(基础周期已知时), 于是临时点与确认点同 time, 前端按 time
        覆盖。基础周期未知时标签会随每根基础 bar 漂移, 只算 ``[0]`` 不发流事件,
        并告警一次。
        """
        return _peek_intrabar_indicators_impl(self, bar)

    def _intrabar_stream_allowed(self) -> bool:
        """临时点只在基础周期已知时上报(否则窗口标签漂移, 前端无法覆盖)."""
        return _intrabar_stream_allowed_impl(
            self,
        )

    def _report_declared_indicator(
        self,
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
        return _report_declared_indicator_impl(
            self,
            name,
            declaration,
            symbol,
            value,
            timestamp=timestamp,
            confirmed=confirmed,
            interval_start=interval_start,
        )

    def _check_symbol_data_coverage(self) -> None:
        """会话结束时核验: symbols 里有没有标的全程没收到过任何行情事件.

        与运行前的比对(engine.py, 用 `data_map_for_indicators` 与 `symbols` 求差集)
        互补: DataFeed 对象输入无法预先枚举内容(它只写不读), 只能等会话结束、
        看该标的到底有没有出现过。

        用 `_last_prices` 而非 `_symbol_bar_counts` 判定"有没有出现过": 后者只在
        `on_bar_event`(`strategy_events.py::on_bar_event`)递增, `on_tick_event`
        从不更新它——只有 tick、靠 `on_tick` 正常交易的标的会被 `_symbol_bar_counts`
        误判成"零数据"(这正是 tick/bar 双流场景, 不能误报)。`_last_prices` 则在
        `on_bar_event`(:147)与 `on_tick_event`(:212)都会写入(且落在同一处
        `_is_before_active_start` 早退检查**之后**, 与 bar 那侧的时机一致), 只要
        该标的收到过至少一个 bar 或 tick 就会留下记录, 用它做"seen"判据能覆盖
        纯 tick 会话。

        `_symbol_data_warned` 是运行前检查已经报过的标的集合(由 engine.py 写入)
        ——同一标的不应该运行前报一次、这里又重复报一次。

        只告警不报错: 某标的在所选时间范围内确实无交易是合理场景, 报错会误杀
        正常回测。与既有先例一致(Catalog 路径 backtest/engine.py 亦为 warning)。
        """
        whitelist = getattr(self, "_symbol_whitelist", None)
        if not whitelist:
            return
        last_prices = getattr(self, "_last_prices", None) or {}
        seen = set(last_prices.keys())
        already_warned = getattr(self, "_symbol_data_warned", None) or set()
        for symbol in sorted(whitelist - seen - already_warned):
            _live_subscribe_logger.warning(
                "标的 %s 在 symbols 中但全程未收到任何行情事件(bar/tick): 策略对它"
                "未做任何决策。常见原因是标的代码写错、数据源未覆盖、或所选时间"
                "范围内无交易。",
                symbol,
            )

    def _check_warmup_symbol_coverage(self) -> None:
        """会话结束时核验: 有没有标的因为 warmup 门槛全程未触发过 on_bar.

        per-symbol warmup 门槛(见 `strategy_events.py::on_bar_event`)本身是对的
        ——某标的累计 bar 数不足 `warmup_period` 时不该拿它做决策。但若它全程
        都攒不满(数据源覆盖不全、标的长期停牌、`warmup_period` 设得比该标的
        可用历史还长), `on_bar` 会一次都不触发, 且没有任何提示: 用户只会看到
        "这个标的怎么一直没信号", 无从排查。

        `_symbol_bar_counts[symbol]` 是单调递增的(每收到一根 bar +1, 见
        `_next_symbol_warmup_count`), 门槛判定又是"< warmup_period 就 return"
        (即放行是最终态、不可逆)。因此会话结束时若某 symbol 的计数仍
        `< warmup_period`, 等价于它从未跨过门槛——`on_bar` 对它一次都没触发过。
        用这个条件而非额外维护一份"是否触发过"的标记, 避免引入第二份可能与
        `_symbol_bar_counts` 不同步的状态。

        只告警、不报错: 数据不足是常见且合理的情况(如新股上市), 抛错会让正常
        回测失败。参考先例 `_check_incremental_hl_bar_coverage`——同样在会话
        结束时做校验, 但那里的场景(H/L 类指标拿不到真实高低价)是配置误用,
        该报错; 这里的场景是数据覆盖不足, 该提示。
        """
        warmup_period = int(getattr(self, "warmup_period", 0) or 0)
        if warmup_period <= 0:
            return
        counts = getattr(self, "_symbol_bar_counts", None)
        if not counts:
            return
        for symbol in sorted(counts.keys()):
            count = int(counts[symbol])
            if count >= warmup_period:
                continue
            _live_subscribe_logger.warning(
                "标的 %s 全程未触发 on_bar(累计 %d 根 bar < warmup_period=%d), "
                "策略对它未做任何决策。可调小 warmup_period, 或为该标的补充更多"
                "历史数据后重跑。",
                symbol,
                count,
                warmup_period,
            )

    def _check_incremental_hl_bar_coverage(self) -> None:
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
        return _check_incremental_hl_bar_coverage_impl(
            self,
        )

    def _bootstrap_incremental_indicators(self, data: Dict[str, pd.DataFrame]) -> None:
        """在实时增量更新前，用历史数据预热增量指标."""
        return _bootstrap_incremental_indicators_impl(self, data)

    def _normalize_indicator_symbols(
        self,
        symbols: Optional[Union[str, List[str], Tuple[str, ...], set[str]]],
    ) -> Optional[set[str]]:
        return _normalize_indicator_symbols_impl(self, symbols)

    def _normalize_incremental_input_mode(self, source: str, input_mode: str) -> str:
        return _normalize_incremental_input_mode_impl(self, source, input_mode)

    def _get_incremental_registration(self, name: str) -> IndicatorDeclaration:
        return _get_incremental_registration_impl(self, name)

    def _get_incremental_indicator_instance(
        self, name: str, symbol: Optional[str] = None
    ) -> Any:
        return _get_incremental_indicator_instance_impl(self, name, symbol)

    def _resolve_incremental_indicator_symbol(
        self,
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
        return _resolve_incremental_indicator_symbol_impl(
            self, registration, symbol, name
        )

    def _build_incremental_indicator_args(
        self, payload: Any, source: str, input_mode: str
    ) -> Tuple[Any, ...]:
        # Tick 无 open/high/low/close 属性, 直接 getattr 会抛 AttributeError,
        # 故 tick payload 先走名映射; 需要真实 H/L 的模式直接拒绝。
        return _build_incremental_indicator_args_impl(self, payload, source, input_mode)


# 错误文案保留 ``Strategy.I()`` 前缀: MCP 的 HINT_RULES 与外部报错诊断按它匹配,
# 方法移入 mixin 后默认 __qualname__ 会变成 ``_IndicatorMixin.I``。
_IndicatorMixin.I.__qualname__ = "Strategy.I"
