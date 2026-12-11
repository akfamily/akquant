"""声明式指标层: 声明体与绑定代理 (Internal).

``Strategy.I()`` 的承载模块。一次声明同时携带**计算**与**绘图**两组信息,
框架在每次行情回调前自动推进指标、记录历史值并按需上报绘图点。

设计契约见 ``docs/zh/meta/indicator-tradingview-rfc.md``(已归档, 原文见提交 512f74ed):

- ``ind[0]`` 是当前 bar 的值(与 Pine 的 ``sma[0]`` 等价于 ``sma`` 一致),
  ``ind[n]`` 是前 n 根; 越界返回 ``None`` 而非抛异常——预热期天然越界。
- 回溯深度由 ``lookback`` 界定, 底层 ``deque(maxlen=lookback)`` **有界**:
  实盘是无限流, 无界缓冲必然泄漏。
"""

import copy
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, NamedTuple, Optional, Tuple, cast

from .akquant import clone_indicator as _clone_rust_indicator
from .log import get_logger
from .strategy_history import AUTO_GROW_LIMIT

#: 标签未知(基础周期不可解析)时 ``set_provisional`` 记的占位标签; 不发流事件。
UNKNOWN_LABEL = -1

#: 回溯缓冲默认深度。足够绝大多数形态判断(交叉、背离、N 根新高)。
DEFAULT_LOOKBACK = 128

_logger = get_logger("strategy")


def _normalize_value(value: Any) -> Any:
    """NaN 归一成 None: 两条路的"未就绪"对用户必须长一个样."""
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def peek_indicator(indicator: Any, args: Tuple[Any, ...]) -> Any:
    """试算不提交: 在副本上 ``update(*args)`` 并返回其 ``value``, 原对象不变.

    内建 Rust 指标经 :func:`akquant.clone_indicator` 复制(pyo3 不为 ``#[derive(Clone)]``
    暴露 ``__copy__``, ``copy`` / ``deepcopy`` / ``pickle`` 对它们一律 TypeError);
    用户自写的 Python 指标走 ``copy.deepcopy``。

    :param indicator: 有 ``update()`` 与 ``value`` 的增量指标实例
    :param args: 喂给 ``update`` 的位置参数(与 ``input_mode`` 口径一致)
    :return: 副本更新后的取值, 未就绪为 ``None``
    """
    clone = clone_indicator_state(indicator)
    clone.update(*args)
    return _normalize_value(getattr(clone, "value", None))


#: 框架挂在策略实例上的会话对象。指标直接引用到它们时, 副本里仍指向原对象:
#: 它们不是指标的状态, 多数也复制不了(引擎对象、锁、闭包)。
_FRAMEWORK_STRATEGY_ATTRS = (
    "ctx",  # 引擎上下文(Rust 对象)
    "_framework_prestart_ctx",  # 开跑前的账户视图(Rust 对象)
    "_engine",  # 引擎(Rust 对象)
    "_indicator_recorder",  # 指标采集器(会话内全部策略共用)
    "_framework_live_session",  # 实盘会话句柄(引用会话内全部策略)
    "_framework_tick_bar_resolver",  # 时段解析器(Rust 对象)
    "_live_subscription_forwarder",  # 订阅转发器(闭包, 捕获 runner 与行情网关)
    "_analyzer_manager",  # 分析器插件管理器(会话级)
    "execution",  # 下单执行器(引用策略, 实盘下还引用柜台网关)
    "_order_group_lock",  # 订单分组锁(RLock, 不可复制)
)


def clone_indicator_state(indicator: Any, strategy: Any = None) -> Any:
    """复制一个增量指标的完整状态(内建 Rust 指标与用户自写的 Python 指标都可用).

    自写指标常持有策略的引用。给了 ``strategy`` 时, 副本里对策略本身、以及框架
    挂在策略上的会话对象(见 ``_FRAMEWORK_STRATEGY_ATTRS``)的引用仍指向原对象:
    不把整个策略连同它的数据再复制一份, 副本引用的也不是一份没有上下文的陈旧
    策略。指标直接持有的其余对象一律复制 —— 包括同时挂在策略属性上的(指标实例
    自己、与策略共用的缓冲或数据表): 它们可能就是指标的状态, 共用就得不到全新
    状态的副本。

    :raises Exception: 用户自写的指标无法 ``copy.deepcopy`` 时, 原样抛出
    """
    try:
        return _clone_rust_indicator(indicator)
    except TypeError:
        pass
    memo: Dict[int, Any] = {}
    if strategy is not None:
        memo[id(strategy)] = strategy
        state = getattr(strategy, "__dict__", {})
        for attr in _FRAMEWORK_STRATEGY_ATTRS:
            shared = state.get(attr)
            if shared is not None:
                memo[id(shared)] = shared
    return copy.deepcopy(indicator, memo)


def end_stamp_label(timestamp_ns: int, interval_ns: int) -> int:
    """形成中基础 bar 将来闭合时的时间戳(右闭区间 ``(S, E]`` 的终点 ``E``).

    与 Rust ``BarAggregator`` 未接时段解析器时的分桶与终点戳公式一致
    (按绝对时间取整: 时间戳 ``(floor((ts - 1) / interval) + 1) * interval``,
    恰在整分的 tick 属于以它结尾的 bar)。聚合器接了时段解析器时(回测 ``freq=``
    聚合、实盘网关)股票类时段表按交易时段分桶, 那时的标签由
    ``SessionResolver.tick_bar_bounds`` 给出(见 ``Strategy._intrabar_label``)。
    运行期另有一道自校验: bar 真闭合时若与预测不符, 该 symbol 停发临时点。
    """
    step = int(interval_ns)
    return ((int(timestamp_ns) - 1) // step + 1) * step


@dataclass
class PartialBar:
    """从 tick 累出的、正在形成的基础 bar.

    形如 ``Bar``(open/high/low/close/volume/timestamp/symbol), 可直接交给
    ``Strategy._build_incremental_indicator_args`` 按 ``input_mode`` 取字段——
    这也让 H/L 类指标(ATR 等)在 tick 上有了真实的最高/最低价可试算, 而不是
    像纯 tick 路径那样只能跳过。
    """

    symbol: str
    timestamp: int
    open: float
    high: float
    low: float
    close: float
    volume: float

    @classmethod
    def from_tick(cls, tick: Any) -> "PartialBar":
        """以第一笔 tick 开出一根形成中 bar."""
        price = float(tick.price)
        return cls(
            symbol=str(tick.symbol),
            timestamp=int(tick.timestamp),
            open=price,
            high=price,
            low=price,
            close=price,
            volume=float(tick.volume),
        )

    def merge(self, tick: Any) -> None:
        """并入一笔 tick: 刷新 H/L/C, 累加单笔量."""
        price = float(tick.price)
        self.high = max(self.high, price)
        self.low = min(self.low, price)
        self.close = price
        self.volume += float(tick.volume)
        self.timestamp = int(tick.timestamp)


def is_reportable_value(value: Any) -> bool:
    """未就绪的取值不上报: Pine 预热期是 ``na``, 不画.

    ``None`` 与 ``NaN`` 都算未就绪——原生 Rust 指标未满窗返回 ``None``,
    而用户自写指标惯用 ``float("nan")``(见 examples/60)。
    """
    if value is None:
        return False
    if isinstance(value, float) and math.isnan(value):
        return False
    return True


def resolve_plot_defaults(
    *,
    is_indicator_script: bool,
    overlay: bool,
    plot: Optional[bool],
    pane: Optional[int],
) -> Tuple[bool, int]:
    """解析 self.I 的最终 (plot, pane); 运行时与静态检查共用这一处规则.

    - ``plot`` 省略: 指标脚本里画, 策略里不画。``pane``/``color`` 等绘图参数
      只管画在哪、长什么样, 不再顺带决定画不画。
    - ``pane`` 省略: 指标脚本 ``overlay=False`` 时取 1(本脚本的附图), 其余取 0。
    """
    resolved_plot = bool(plot) if plot is not None else bool(is_indicator_script)
    if pane is not None:
        resolved_pane = int(pane)
    elif is_indicator_script and not overlay:
        resolved_pane = 1
    else:
        resolved_pane = 0
    return resolved_plot, resolved_pane


def resolve_intrabar_default(
    *,
    is_indicator_script: bool,
    intrabar: Optional[bool],
    base_freq: bool,
    precomputed: bool,
) -> Tuple[bool, bool]:
    """解析 self.I 的最终 ``(intrabar, 是否由默认值开启)``.

    - 显式传值: 照用。
    - 省略: 只有指标脚本里的基础周期增量指标开启——它只多出未收盘期间的临时值,
      ``on_bar`` 里读到的仍是确认值。窗口周期指标(开启后 ``on_bar`` 里的 ``[0]``
      变成未闭合窗口的临时值)、预计算指标(没有可试算的增量状态)与策略里的指标
      (交易逻辑默认只看确认值)保持关闭。

    由默认值开启的只在真实行情上试算, 见
    ``Strategy._update_incremental_indicators``。
    """
    if intrabar is not None:
        return bool(intrabar), False
    enabled = bool(is_indicator_script) and base_freq and not precomputed
    return enabled, enabled


class ReportEntry(NamedTuple):
    """一条待上报的单值绘图点.

    ``group``/``role`` 只在 ``render_type="candle"`` 时非空: ``group`` 是
    ``self.I`` 的 name, ``role`` 是 open/high/low/close 之一(stream schema 1.6)。
    """

    key: str
    display_name: str
    value: Any
    group: str = ""
    role: str = ""


@dataclass
class IndicatorDeclaration:
    """一条 ``Strategy.I()`` 声明: 计算参数 + 绘图元数据 + 运行期状态."""

    # --- 计算 ---
    source: str = "close"
    symbols: Optional[set[str]] = None
    input_mode: str = "source"
    warmup_bars: int = 0
    factory: Optional[Callable[[], Any]] = None
    base_indicator: Any = None
    #: 该指标由哪个周期驱动: None=基础行情(bar/tick), 否则是 subscribe_bars 的
    #: 周期标签(如 "5min")。见 ``Strategy._update_incremental_indicators``。
    freq: Optional[str] = None
    #: True 表示向量化预计算指标
    #: (``precomputed.py::PrecomputedIndicator``): 数据加载后整段
    #: 算完缓存, 运行期按时间戳 asof 查询, 而非逐 bar ``update()``。
    precomputed: bool = False

    # --- 序列回溯 ---
    lookback: int = DEFAULT_LOOKBACK
    #: 回看超出 lookback 自动加长时是否已告警过(只告警一次)
    lookback_grown_warned: bool = False
    #: 回看超出自动加长上限时是否已告警过(只告警一次)
    lookback_limit_warned: bool = False
    #: symbol -> 最近 lookback 个**已确认**取值(含未就绪时的 None)
    history: Dict[str, Deque[Any]] = field(default_factory=dict)

    # --- 实时(intrabar) ---
    #: True 表示在 bar 未闭合期间试算临时值: 窗口周期指标(``freq`` 非 None)在
    #: 每根基础 bar 上用未闭合窗口快照试算; 基础周期指标(``freq`` 为 None)在
    #: 每笔 tick 上用形成中的 :class:`PartialBar` 试算(此时 tick 不再 ``update``)。
    #: 行情源推来的未收盘 K 线(``Strategy._peek_forming_bar``)是基础周期指标的
    #: 另一种来源。
    intrabar: bool = False
    #: True 表示 ``intrabar`` 不是用户写的, 而是指标脚本里省略时的默认值(见
    #: :func:`resolve_intrabar_default`)。这类指标只在真实行情上试算: 纯 tick
    #: 会话(无 bar)里 tick 照旧 ``update``, 模拟 tick 上不试算。
    intrabar_implicit: bool = False
    #: symbol -> 当前未确认的临时值。有临时值时 ``[0]`` 是它, ``[1]`` 是
    #: ``history[-1]`` —— 与 Pine 里 realtime bar 占据 index 0 一致。
    provisional: Dict[str, Any] = field(default_factory=dict)
    #: symbol -> 临时值所属窗口的标签(未闭合快照的 timestamp)。用来识别
    #: "窗口已滚动但确认值尚未入账"这一帧, 见 ``Strategy._peek_intrabar_indicators``。
    provisional_label: Dict[str, int] = field(default_factory=dict)

    # --- 绘图 ---
    plot: bool = False
    pane: int = 0
    render_type: str = "line"
    color: Optional[str] = None
    label: Optional[str] = None
    unit: Optional[str] = None
    precision: Optional[int] = None
    reference_lines: Optional[list[Dict[str, Any]]] = None
    scale_group: Optional[str] = None
    #: 多值指标的分量名。声明 outputs=("dif","dea","hist") 会让 MACD 产出三条
    #: 独立的线(indicator_key 形如 "macd.dif"), 而不是把元组丢给前端去拆。
    outputs: Optional[Tuple[str, ...]] = None

    # --- 运行期状态 ---
    primary_symbol: Optional[str] = None
    instances: Dict[str, Any] = field(default_factory=dict)
    # 下面两个集合只用于 H/L 类 input_mode 的会话级覆盖率核验(见
    # ``Strategy._check_incremental_hl_bar_coverage``): bar_seen_symbols 记录
    # 曾经收到过至少一个 bar 的 symbol; tick_only_symbols 记录曾经在
    # H/L 模式下被 tick 跳过更新的 symbol。会话结束时两者做差集, 差集非空
    # 说明该 symbol 全程只有 tick、从未有 bar, 需要报错而非静默不推进。
    bar_seen_symbols: set[str] = field(default_factory=set)
    tick_only_symbols: set[str] = field(default_factory=set)
    #: ``factory=`` 声明时探测类型造出的那个实例, 交给第一个出现的标的用,
    #: 这样 factory 不会因为探测而多调用一次。
    spare_instance: Any = None
    #: 曾在 tick 上做过 intrabar 试算的 symbol。会话结束时与 bar_seen_symbols
    #: 做差: 从未收到 bar 的 symbol 永远只试算不确认, 是配置错误(纯 tick 会话
    #: 开了 intrabar), 要报错而非静默。
    intrabar_symbols: set[str] = field(default_factory=set)
    #: 直接传实例(非 ``factory=``)声明的指标在第一次 ``update`` 之前的状态副本。
    #: 只在实盘会话里留存, ``Strategy.replace_history`` 重建指标时由它再复制出一个
    #: 全新状态的实例; 留不下来(指标不可复制)时为 ``None``。不随策略 pickle
    #: (见 ``__getstate__``): 存档体积不因它增大。
    pristine: Any = None

    def __getstate__(self) -> Dict[str, Any]:
        """Pickle 时不带初始状态副本(它只服务于当次实盘会话)."""
        state = self.__dict__.copy()
        state["pristine"] = None
        return state

    def capture_pristine(self, strategy: Any = None) -> None:
        """给直接传实例的声明留一份初始状态副本(已留过、用不着的不动).

        只应在该实例还没被 ``update`` 过时调用。指标不可复制时留空, 等到真要
        重建时再报错。``strategy`` 是声明所在的策略: 指标持有它的引用时不连它
        一起复制(见 :func:`clone_indicator_state`)。
        """
        if (
            self.pristine is not None
            or self.factory is not None
            or self.precomputed
            or self.base_indicator is None
        ):
            return
        try:
            self.pristine = clone_indicator_state(self.base_indicator, strategy)
        except Exception as exc:  # noqa: BLE001 - 复制不了不影响声明本身
            _logger.debug("指标初始状态无法复制, 之后不能按新历史重建: %r", exc)

    def push_value(self, symbol: str, value: Any) -> None:
        """把一次更新后的取值写入该 symbol 的回溯缓冲.

        :raises ValueError: 声明了 ``outputs`` 但个数与指标实际分量数不符
        """
        self._check_outputs_arity(value)
        value = _normalize_value(value)
        buffer = self.history.get(symbol)
        if buffer is None:
            buffer = deque(maxlen=max(1, int(self.lookback)))
            self.history[symbol] = buffer
        buffer.append(value)

    def ensure_lookback(self, symbol: str, offset: int, name: str) -> None:
        """``offset`` 超出 ``lookback`` 时把所有 symbol 的回溯缓冲加长到够用.

        有临时值时 ``[n]`` 取的是已确认序列的第 n-1 个(见 :meth:`value_at`)。
        加长前已淘汰的值补不回来。第一次加长时告警一次。

        门槛直接比 ``lookback``: 它就是回溯缓冲(``deque``)的实际长度, 不存在
        "声明了而缓冲没跟上"的情况。

        需要的长度超过自动加长上限 ``max(AUTO_GROW_LIMIT, 声明的 lookback)`` 时
        不加长、单独告警一次, 照旧返回 ``None``: 防止 ``ind[self.bars_held]`` 这类
        随时间增长的下标让缓冲在实盘里无界增长。自动加长只会加到这个上限以内,
        所以拿当前 ``lookback`` 算出的上限与拿声明值算的相同。

        :param name: 指标名, 只用于告警文案
        """
        index = int(offset)
        if index < 0:
            return
        if symbol in self.provisional and index > 0:
            index -= 1
        needed = index + 1
        previous = int(self.lookback)
        if needed <= previous:
            return
        limit = max(AUTO_GROW_LIMIT, previous)
        if needed > limit:
            if not self.lookback_limit_warned:
                self.lookback_limit_warned = True
                _logger.warning(
                    "指标 %s 回看 [%d] 超过自动加长上限 %d: 不再自动加长, 照旧返回 "
                    "None。确实需要回看这么远, 请在声明时写 self.I(..., lookback=%d)",
                    name,
                    int(offset),
                    limit,
                    needed,
                )
            return
        self.lookback = needed
        for key, buffer in list(self.history.items()):
            self.history[key] = deque(buffer, maxlen=needed)
        if self.lookback_grown_warned:
            return
        self.lookback_grown_warned = True
        _logger.warning(
            "指标 %s 回看 [%d] 超出 lookback=%d: 已自动加长到 %d。加长之前的值"
            "补不回来, 此后满 %d 根 bar 起才有值; 请在声明时写 "
            "self.I(..., lookback=%d)",
            name,
            int(offset),
            previous,
            needed,
            needed,
            needed,
        )

    def value_at(self, symbol: str, offset: int) -> Any:
        """取该 symbol 前 ``offset`` 根的取值; 越界返回 ``None``.

        有临时值时它占据 ``[0]``, 已确认序列整体后移一位(``[1]`` 是最近一根
        已确认)——这正是 Pine 里 realtime bar 的下标语义。
        """
        index = int(offset)
        if index < 0:
            return None
        if symbol in self.provisional:
            if index == 0:
                return self.provisional[symbol]
            index -= 1
        buffer = self.history.get(symbol)
        if buffer is None or index >= len(buffer):
            return None
        return buffer[-1 - index]

    def set_provisional(self, symbol: str, value: Any, label: int) -> None:
        """记下该 symbol 在未闭合窗口(标签 ``label``)上的临时值, 覆盖上一笔."""
        self._check_outputs_arity(value)
        self.provisional[symbol] = _normalize_value(value)
        self.provisional_label[symbol] = int(label)

    def pending_confirmation(self, symbol: str, label: int) -> bool:
        """快照已滚到新窗口, 但上一窗口的确认值还没入账.

        引擎在每根基础 bar 的 ``on_bar`` **之后**才派发闭合的窗口 bar; 在闭合那根
        基础 bar 上 ``current_window()`` 已是下一个窗口的快照。此时若照常试算, 副本
        里缺了刚闭合的那个窗口, 算出来的临时值跳过了一整根 —— 这一帧要跳过, 保留
        上一笔临时值作为即将确认的窗口的最佳估计。
        """
        previous = self.provisional_label.get(symbol)
        return (
            symbol in self.provisional
            and previous is not None
            and previous != int(label)
        )

    def clear_provisional(self, symbol: str) -> None:
        """窗口闭合、真值已入 ``history`` 后清掉临时值."""
        self.provisional.pop(symbol, None)
        self.provisional_label.pop(symbol, None)

    def is_confirmed(self, symbol: str) -> bool:
        """``[0]`` 是否为已确认值(没有挂起的临时值)."""
        return symbol not in self.provisional

    def _check_outputs_arity(self, value: Any) -> None:
        """校验 ``outputs`` 个数与指标实际分量数一致, 不符就 fail-fast.

        与是否绘图无关: 个数不符意味着 ``self.macd.hist`` 这类分量访问会
        静默取到错位或缺失的值, 比不画图严重得多。未就绪(非序列)时跳过
        ——那是预热期的正常状态, 不是配置错误。
        """
        if not self.outputs or not isinstance(value, (tuple, list)):
            return
        if len(value) != len(self.outputs):
            raise ValueError(
                f"outputs={self.outputs!r} 声明了 {len(self.outputs)} 个分量, "
                f"但指标实际产出 {len(value)} 个。请让两者个数一致"
            )

    def component_index(self, attr: str) -> Optional[int]:
        """分量名在 ``outputs`` 里的下标; 不是分量名则返回 ``None``."""
        if not self.outputs:
            return None
        try:
            return self.outputs.index(attr)
        except ValueError:
            return None

    def report_items(self, name: str, value: Any) -> list[Tuple[str, str, Any]]:
        """把一次取值摊平成待上报的 ``(indicator_key, display_name, value)``.

        多值指标按 ``outputs`` 展开成多条独立的线(``macd.dif`` 等), 前端的
        渲染单元是"一条线", 让它去解析元组等于把契约复杂度外推给消费者。

        :raises ValueError: ``outputs`` 个数与指标实际分量数不符
        """
        return [
            (entry.key, entry.display_name, entry.value)
            for entry in self.report_entries(name, value)
        ]

    def report_entries(self, name: str, value: Any) -> list[ReportEntry]:
        """同 :meth:`report_items`, 另带每个分量的 ``group``/``role``.

        ``render_type="candle"`` 时四个分量共用 ``label``(省略为 name)作显示名,
        ``group`` 为 name、``role`` 为分量名; 其余情况两者为空串。

        :raises ValueError: ``outputs`` 个数与指标实际分量数不符
        """
        if not self.outputs:
            return [ReportEntry(name, self.label or name, value)]
        candle = self.render_type == "candle"
        if not isinstance(value, (tuple, list)):
            # 未就绪时原生指标返回 None, 不是长度不符, 交给调用方过滤。
            items: Tuple[Any, ...] = (None,) * len(self.outputs)
        else:
            self._check_outputs_arity(value)
            items = tuple(value)
        entries: list[ReportEntry] = []
        for out, item in zip(self.outputs, items):
            key = f"{name}.{out}"
            if candle:
                entries.append(ReportEntry(key, self.label or name, item, name, out))
            else:
                entries.append(ReportEntry(key, key, item))
        return entries


class IndicatorBinding:
    """按当前 symbol 访问底层指标实例与回溯缓冲的轻量代理.

    未知属性一律代理到底层指标实例, 所以 ``aq.SMA`` 之类的原生属性
    (``is_ready`` 等)照常可用。

    不指定标的时, 在 ``on_bar`` / ``on_tick`` / 窗口回调里取该回调的标的; 在其他
    回调(``on_timer``、``on_cross_section`` 等)里, 指标跟踪多个标的时报错, 用
    :meth:`of` 指定标的。
    """

    def __init__(self, strategy: Any, name: str, symbol: Optional[str] = None) -> None:
        """绑定策略实例与指标名; ``symbol`` 非空时固定到该标的(见 :meth:`of`)."""
        self._strategy = strategy
        self._name = name
        self._symbol = symbol

    def of(self, symbol: str) -> "IndicatorBinding":
        """固定到某个标的的视图: ``self.ma.of("510300")[0]``.

        在任何回调里都按该标的取值, 支持 ``[n]`` 回溯、``len()``、多值分量
        (``self.macd.of(s).dif[0]``)与 ``is_ready`` 等属性。声明时给了
        ``symbols=`` 而该标的不在其中时报错(多半是代码写错)。

        :raises ValueError: 标的为空, 或不在声明的 ``symbols`` 之内
        """
        text = "" if symbol is None else str(symbol).strip()
        if not text:
            raise ValueError(f"指标 {self._name!r} 的 .of() 需要一个非空的标的代码")
        declared = self._declaration().symbols
        if declared is not None and text not in declared:
            raise ValueError(
                f"指标 {self._name!r} 只声明给了 {sorted(declared)!r}, "
                f"没有标的 {text!r}; 检查标的代码, 或把它加进 I(symbols=...)"
            )
        return IndicatorBinding(self._strategy, self._name, text)

    def get_instance(self, symbol: Optional[str] = None) -> Any:
        """返回指定 symbol 对应的底层指标实例."""
        return self._strategy._get_incremental_indicator_instance(
            self._name, symbol if symbol is not None else self._symbol
        )

    def _declaration(self) -> IndicatorDeclaration:
        declaration = self._strategy._get_incremental_registration(self._name)
        return cast(IndicatorDeclaration, declaration)

    def _resolved_symbol(self, symbol: Optional[str] = None) -> str:
        declaration = self._declaration()
        resolved = self._strategy._resolve_incremental_indicator_symbol(
            declaration, symbol if symbol is not None else self._symbol, self._name
        )
        return str(resolved)

    def __getitem__(self, offset: int) -> Any:
        """``ind[0]`` 当前值, ``ind[n]`` 前 n 根; 越界返回 ``None``.

        ``n`` 超出 ``lookback`` 时自动加长并告警一次(此前是永远返回 ``None``,
        与预热期还没有值分不开); 超过自动加长上限时不加长, 见
        :meth:`IndicatorDeclaration.ensure_lookback`。
        """
        declaration = self._declaration()
        symbol = self._resolved_symbol()
        # 快路径: 下标在 lookback 之内时不可能需要加长(有临时值时需要的更少)。
        if int(offset) >= declaration.lookback:
            declaration.ensure_lookback(symbol, offset, self._name)
        return declaration.value_at(symbol, offset)

    def __len__(self) -> int:
        """当前 symbol 已积累的回溯长度."""
        buffer = self._declaration().history.get(self._resolved_symbol())
        return 0 if buffer is None else len(buffer)

    @property
    def value(self) -> Any:
        """当前 symbol 的最新取值 —— ``[0]`` 的别名."""
        return self[0]

    @property
    def is_ready(self) -> bool:
        """当前 symbol 的 ready 状态."""
        return bool(getattr(self.get_instance(), "is_ready", False))

    @property
    def confirmed(self) -> bool:
        """``[0]`` 是否为已确认值; 未开 ``intrabar`` 时恒 True."""
        return self._declaration().is_confirmed(self._resolved_symbol())

    def update(self, *args: Any, **kwargs: Any) -> Any:
        """兼容手动调用 update 的现有写法."""
        return self.get_instance().update(*args, **kwargs)

    def __getattr__(self, attr: str) -> Any:
        """分量名返回子绑定, 其余属性代理到底层当前 symbol 的指标实例."""
        # `_strategy`/`_name` 在 __init__ 里赋值前被访问(如 copy/pickle 探测)
        # 会无限递归, 这里直接拒绝下划线开头的名字。
        if attr.startswith("_"):
            raise AttributeError(attr)
        index = self._declaration().component_index(attr)
        if index is not None:
            return IndicatorComponentBinding(self, attr, index)
        return getattr(self.get_instance(), attr)


class IndicatorComponentBinding:
    """多值指标的单个分量视图: ``self.macd.dif[0]``.

    自身不持有数据, 每次从父绑定的元组取值里切出对应下标——保证分量与整体
    永远一致, 不会出现两套各自累积的缓冲漂移。
    """

    def __init__(self, parent: IndicatorBinding, name: str, index: int) -> None:
        """绑定父指标与分量下标."""
        self._parent = parent
        self._name = name
        self._index = index

    def of(self, symbol: str) -> "IndicatorComponentBinding":
        """固定到某个标的的分量视图: ``self.macd.dif.of("510300")[0]``."""
        return IndicatorComponentBinding(
            self._parent.of(symbol), self._name, self._index
        )

    def __getitem__(self, offset: int) -> Any:
        """``comp[0]`` 当前值, ``comp[n]`` 前 n 根; 未就绪/越界返回 ``None``."""
        whole = self._parent[offset]
        if not isinstance(whole, (tuple, list)) or self._index >= len(whole):
            return None
        return whole[self._index]

    def __len__(self) -> int:
        """回溯长度与父指标一致."""
        return len(self._parent)

    @property
    def value(self) -> Any:
        """当前取值 —— ``[0]`` 的别名."""
        return self[0]
