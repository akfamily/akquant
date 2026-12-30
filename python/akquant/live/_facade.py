"""Public ``run_live`` function facade, symmetric with ``run_backtest``.

``run_live`` mirrors the ergonomics of ``run_backtest``: a single top-level
function call instead of constructing a runner object. It forwards every
configuration argument to the underlying live session and starts it, and adds
the ``indicator_recorder`` / ``on_event`` extension points so live runs can
stream indicators exactly like backtests.
"""

import os
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
)

import pandas as pd

from ..akquant import Bar, Instrument, StopFlag
from ..backtest import BacktestStreamEvent
from ..config import DEFAULT_INITIAL_CASH, StrategyConfig
from ..indicator_recording import IndicatorSink
from ..indicator_script import Indicator, merge_indicators_into_slots
from ..pre_trade import PreTradeCheck
from ..rules import BrokerProfile, MarketRulesConfig
from ..sessions_config import SessionsArg
from ..state_store import StateStore
from ..strategy import Strategy, StrategyRuntimeConfig, reconcile_strategy_id
from ._runner import LiveRunner


def run_live(
    strategy_cls: Optional[
        Union[Type[Strategy], Strategy, Callable[[Any, Bar], None]]
    ] = None,
    instruments: Optional[List[Instrument]] = None,
    *,
    cash: float = DEFAULT_INITIAL_CASH,
    show_progress: bool = False,
    duration: Optional[str] = None,
    strategy_source: Optional[Union[str, bytes]] = None,
    strategy_loader: Optional[str] = None,
    strategy_loader_options: Optional[Dict[str, Any]] = None,
    strategy_id: Optional[str] = None,
    strategies_by_slot: Optional[
        Dict[str, Union[Type[Strategy], Strategy, Callable[[Any, Bar], None]]]
    ] = None,
    indicators: Optional[Sequence[Union[Type[Indicator], Indicator]]] = None,
    use_aggregator: bool = True,
    broker: Optional[str] = None,
    market_broker: Optional[str] = None,
    trader_broker: Optional[str] = None,
    trading_mode: str = "paper",
    gateway_options: Optional[Dict[str, Any]] = None,
    initialize: Optional[Callable[[Any], None]] = None,
    on_start: Optional[Callable[[Any], None]] = None,
    on_stop: Optional[Callable[[Any], None]] = None,
    on_tick: Optional[Callable[[Any, Any], None]] = None,
    on_order: Optional[Callable[[Any, Any], None]] = None,
    on_trade: Optional[Callable[[Any, Any], None]] = None,
    on_reject: Optional[Callable[[Any, Any], None]] = None,
    on_broker_connected: Optional[Callable[[Any], None]] = None,
    broker_ready_timeout: float = 30.0,
    broker_ready_required: bool = True,
    on_before_trading: Optional[Callable[[Any, Any, int], None]] = None,
    on_after_trading: Optional[Callable[[Any, Any, int], None]] = None,
    on_cross_section: Optional[Callable[[Any, Any, int], None]] = None,
    on_portfolio_update: Optional[Callable[[Any, Dict[str, Any]], None]] = None,
    on_error: Optional[Callable[[Any, Exception, str, Any], None]] = None,
    on_timer: Optional[Callable[[Any, str], None]] = None,
    on_bars: Optional[Callable[[Any, Any], None]] = None,
    context: Optional[Dict[str, Any]] = None,
    strategy_max_order_value: Optional[Dict[str, float]] = None,
    strategy_max_order_size: Optional[Dict[str, float]] = None,
    strategy_max_position_size: Optional[Dict[str, float]] = None,
    strategy_max_daily_loss: Optional[Dict[str, float]] = None,
    strategy_max_drawdown: Optional[Dict[str, float]] = None,
    strategy_reduce_only_after_risk: Optional[Dict[str, bool]] = None,
    strategy_risk_cooldown_bars: Optional[Dict[str, int]] = None,
    strategy_priority: Optional[Dict[str, int]] = None,
    strategy_risk_budget: Optional[Dict[str, float]] = None,
    portfolio_risk_budget: Optional[float] = None,
    risk_budget_mode: str = "order_notional",
    risk_budget_reset_daily: bool = False,
    on_broker_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    signal_port_ready: Optional[Callable[[Any], None]] = None,
    signal_source: Optional[Any] = None,
    indicator_recorder: Optional[IndicatorSink] = None,
    on_event: Optional[Callable[[BacktestStreamEvent], None]] = None,
    strategy_runtime_config: Optional[
        Union[StrategyRuntimeConfig, Dict[str, Any]]
    ] = None,
    runtime_config_override: bool = True,
    session_tag: Optional[str] = None,
    preload_history: Optional[
        Union[pd.DataFrame, Dict[str, pd.DataFrame], List[Bar]]
    ] = None,
    preload_bars: Optional[int] = None,
    window_preload: Optional[Mapping[str, Any]] = None,
    sessions: Optional[SessionsArg] = None,
    trading_calendar: Optional[Iterable[Any]] = None,
    timezone: Optional[str] = "Asia/Shanghai",
    day_close_delay: float = 60.0,
    commission_policy: Optional[Dict[str, Any]] = None,
    commission_rate: Optional[float] = None,
    stamp_tax_rate: Optional[float] = None,
    stamp_tax_schedule: Optional[Sequence[Tuple[Any, float]]] = None,
    transfer_fee_rate: Optional[float] = None,
    min_commission: Optional[float] = None,
    slippage: Optional[Dict[str, Any]] = None,
    volume_limit_pct: Optional[float] = None,
    strategy_config: Optional[StrategyConfig] = None,
    run_info: Optional[Mapping[str, Any]] = None,
    history_refresh: Optional[str] = None,
    history_refresh_timeout: float = 20.0,
    pre_trade_checks: Optional[Sequence[PreTradeCheck]] = None,
    board_rules: Optional[Any] = None,
    market_rules: Optional[MarketRulesConfig] = None,
    broker_profile: Optional[Union[str, BrokerProfile]] = None,
    stop_flag: Optional[StopFlag] = None,
    state_store: Optional[Union[str, "os.PathLike[str]", StateStore]] = None,
) -> None:
    """Run a live/paper trading session, symmetric with ``run_backtest``.

    :param strategy_cls: Strategy class/instance, or function-style on_bar callback.
    :param instruments: Instruments to trade.
    :param cash: Initial cash (default 100,000, same as backtest).
    :param show_progress: Whether to show a progress bar.
    :param duration: Optional run duration (e.g. ``"1m"``, ``"30s"``).
    :param broker: Broker supplying **both** market data and trading, e.g.
        ``"ctp"`` or ``"replay"``. There is no default: pass either ``broker``
        or the ``market_broker`` / ``trader_broker`` pair. Connection settings
        of the chosen broker go into ``gateway_options``.
    :param market_broker: Market-data source, overriding ``broker`` for that side.
        Must be given together with ``trader_broker``; passing only one raises
        ``ValueError``. When both are given, ``broker`` is not used at all.
    :param trader_broker: Trading source, the counterpart of ``market_broker``.
        Use this pair to combine two single-sided brokers — ``replay`` only
        provides market data (cannot place orders), while some broker plugins
        only provide a trading channel (no market data, so ``on_bar`` /
        ``on_tick`` never fire and ``current_tick`` stays ``None``)::

            run_live(..., market_broker="replay", trader_broker="middleware")
    :param broker_ready_timeout: Max seconds to poll ``trader_gateway.heartbeat()``
        before giving up (default 30.0).
    :param broker_ready_required: If True (default), abort the run when the broker
        is not ready within ``broker_ready_timeout``. Only polled in
        ``trading_mode='broker_live'``; paper runs are unaffected. Pass False to
        restore the pre-0.3.25 behaviour of warning and continuing.
    :param signal_port_ready: Optional callback that receives a ``SignalPort`` just
        before the engine loop starts. Hand the port to an external signal source
        (HTTP webhook / MQ consumer) running on its own thread to inject orders
        without going through strategy callbacks::

            def bind(port):
                threading.Thread(target=consume, args=(port,), daemon=True).start()

            run_live(..., trading_mode="paper", signal_port_ready=bind)

        Only meaningful for ``trading_mode='paper'``: under ``broker_live`` the
        engine's realtime executor does not forward orders to the broker, so
        injected orders pass risk checks and sit in active orders forever. A
        warning is logged if used there.

        **The callback runs synchronously right before the engine loop starts.**
        Once it returns, the main thread enters the Rust loop and holds the GIL
        for long stretches. If you spawn a thread here, wait until it has
        actually started before returning — otherwise it may never get
        scheduled::

            def bind(port):
                running = threading.Event()

                def worker():
                    running.set()
                    ...  # port.submit(...)

                threading.Thread(target=worker, daemon=True).start()
                running.wait(timeout=5.0)   # 关键: 确认线程已就绪

        Also note an injected order only fills when a **subsequent** market
        event arrives — an order injected after the last bar stays ``New``.
    :param signal_source: Optional :class:`~akquant.signal.SignalSource` feeding
        external trading instructions into the session. Its lifecycle is managed
        here: ``bind`` → ``start`` (before the engine loop) → ``stop`` (on exit).
        Orders are created directly from signals, **not** through strategy
        callbacks::

            from akquant.signal import QueueSignalSource, Signal

            source = QueueSignalSource()
            source.put(Signal(signal_id="s-1", symbol="000001.SZ",
                              action="buy", quantity=100, price=10.5))
            run_live(..., trading_mode="paper", signal_source=source)

        Risk coverage differs by mode and this is an engine-architecture fact,
        not a setting: ``paper`` injects through the engine event channel and
        gets the **full** risk pipeline; ``broker_live`` goes through the broker
        channel where only the three strategy-level limits (order value / order
        size / position size) are enforced up front. If the source fails to
        start the session aborts — it is the only order origin, so continuing
        would silently produce a session that never trades.
    :param indicator_recorder: Optional public :class:`IndicatorSink` to collect
        indicator points; defaults to a streaming sink when ``on_event`` is set.
    :param on_event: Optional stream event callback for realtime indicator flow.
    :param strategy_runtime_config: Runtime behaviour config (object or dict),
        dispatched to the primary strategy **and** every slot strategy, exactly as
        ``run_backtest`` does. Lets you flip behaviour from the entry point without
        editing strategy code — e.g. run the same strategy with
        ``error_mode="raise"`` in backtests to surface bugs, and
        ``error_mode="continue"`` live so a callback error does not halt trading.
        Left unset, whatever the strategy assigned to ``self.runtime_config``
        stands untouched.
    :param runtime_config_override: Whether to override a ``runtime_config`` the
        strategy already set itself (default True). Either way a conflict is
        logged; False keeps the strategy's own value and only warns.
    :param indicators: 叠加的指标脚本(aq.Indicator 子类或实例), 各占一个 slot, 不交易
    :param session_tag: Optional session marker embedded in every
        ``client_order_id`` this session generates (``{broker}-{session_tag}-{seq}``),
        replacing the default random uuid. **Recommended: pass your platform's
        task ID.** Enables per-task order-push isolation when multiple tasks
        trade the **same** symbol under the same account — pushes whose
        ``client_order_id`` carries a different session tag are actively
        rejected (counted as ``foreign_task``, separate from the pre-existing
        ``foreign_symbol`` filter), instead of only being filtered by
        subscribed symbol.

        **Strict rejection only activates when this parameter is explicitly
        passed.** Leaving it unset keeps behaviour identical to prior
        releases: the session still gets a random tag for
        ``client_order_id`` uniqueness across restarts, but a mismatched
        prefix is never treated as "not mine" — filtering still falls back
        to the existing order-ownership / subscribed-symbol checks. This is
        deliberate: if the broker truncates or rewrites ``client_order_id``
        (length limits, character filtering), this session's own prefix
        would also stop matching, and unconditional rejection would drop
        every one of its own callbacks — orders would appear to submit
        successfully yet no callback would ever arrive. Only enable this
        once you've confirmed your broker echoes ``client_order_id`` back
        unmodified in push frames (check by comparing a live
        ``client_order_id`` against this session's prefix in the logs).

        Validation is fail-fast, not normalized: ``session_tag`` must match
        ``[A-Za-z0-9_]+`` (no ``-``, which is the ``client_order_id`` field
        separator) and be at most 32 characters, or ``ValueError`` is raised
        with a ready-to-use suggestion. Values are not silently rewritten —
        that would let the platform believe isolation is active when it
        silently is not.
    :param preload_history: Optional historical bars that warm the session up
        before the first live bar, so history and live are computed by **one**
        session instead of stitching a backtest onto a live run. Accepts the
        same shapes as ``run_backtest(data=)`` — a DataFrame, a
        ``{symbol: DataFrame}`` mapping, or a list of ``Bar``, ending at the last
        **closed** bar. Not needed when the market source provides history
        itself (see ``preload_bars``); pass it to use your own data instead.

        What it does: fills the history buffer (so ``get_history`` works from
        the first live bar; ``_history_depth`` is lifted automatically), feeds
        the ``subscribe_bars`` window aggregator, counts toward
        ``warmup_period``, and replays every ``self.I()`` indicator bar by bar
        right after ``on_start`` (window ``freq=`` indicators included). Plotted
        indicators stream their historical points with ``phase="preload"``,
        then the same indicator instances continue live with ``phase="run"``
        — no seam. What it does **not** do: drive ``on_bar``, match orders, or
        touch the account. Rows later than session start are dropped with a
        warning; a first live bar not newer than the preload tail is warned
        about but still dispatched.

        When given, ``preload_history`` takes full precedence: the market
        source's ``history_provider`` is not called and ``preload_bars`` is
        ignored (a warning is logged if ``preload_bars > 0`` was also given).
    :param preload_bars: Automatic history preload from the market source.
        Applies only when the market broker's ``GatewayBundle`` offers a
        ``history_provider`` (e.g. ``klinedata``) and ``preload_history`` is not
        given; the fetched bars go through exactly the same path as
        ``preload_history``.

        - ``None`` (default): auto. Fetches
          ``min(10000, max(3 * inferred warmup, 500, warmup_period, history
          depth))`` bars per symbol, each term the maximum over the main
          strategy and all slots (warmup is inferred like ``run_backtest``
          does). Skipped for tick-driven sources (``metadata["drive"] ==
          "tick"`` or a ``"tick"`` freq), because bar history would turn the
          session into a tick/bar dual stream where ``get_history`` needs an
          explicit ``freq=``.
        - ``0``: off.
        - ``N > 0``: fetch N bars per symbol (clamped to 10000), tick-driven
          sources included.

        Failures never block startup: a provider exception is logged as a
        WARNING and the session starts without preload; an empty result is
        logged as INFO. Only depth set before session start (class attribute or
        ``__init__``) is seen; ``set_history_depth`` called in ``on_start`` is
        covered by the 500 floor or needs an explicit ``preload_bars``.

        ``0`` also turns off the automatic daily-bar warm-up of
        ``subscribe_bars("1d" / "1w" / "1mon")`` windows (see ``window_preload``).
    :param window_preload: 用现成的日线给 ``subscribe_bars("1d" / "1w" / "1mon")`` 的
        窗口预热, 形如 ``{"1d": 日线数据}``(DataFrame、``{symbol: DataFrame}`` 或
        ``List[Bar]``; 键只能是 ``"1d"``)。早于基础历史起点(没有基础历史预热时为
        当前时刻)的日线写入日线窗口历史并聚合出周线、月线窗口, 同时推进
        ``self.I(..., freq=)`` 指标; 衔接处在形成的周、月窗口由基础 bar 接着并入。
        不触发回调、不撮合、不写基础周期历史。不传时, 行情源的 ``GatewayBundle``
        提供 ``period_history_provider`` 且有策略订阅了这些窗口, 就自动拉日线预热
        (根数 ``min(10000, ceil(max(30, 1.5 × 指标周期) × 最粗订阅周期折合的交易
        日数))``, 周按 5、月按 23 个交易日计); ``preload_bars=0`` 关闭自动预热。
        会话中历史被整体替换(``replace_history`` / ``history_refresh``)时, 这段
        窗口历史随之重建。
    :param sessions: 代码前缀 → 时段模板名或自定义时段表（"default" 为全局默认）；
                     不传时中国时区按资产类型取默认（股票 CN_STOCK、
                     期货 CN_FUTURES_DAY、期权 CN_OPTION），其他时区全天连续。
                     可选模板见 aq.SessionResolver.templates()；自定义时段表
                     写法同 ``run_backtest``
    :param trading_calendar: 交易日列表（date/字符串/Timestamp）；不传时
                             中国时区用内置的交易所日历（随版本更新，临近
                             到期时启动告警），其他时区的非全天候时段表
                             按工作日推算（节假日前后的夜盘与日终
                             结算会算错），ALWAYS_OPEN 每天都算
    :param timezone: 时区名称 (默认 "Asia/Shanghai")，与 ``run_backtest`` 同义：
                     引擎按它划分交易日、计算日终结算时刻与默认时段表（非中国
                     时区全天连续）；``preload_history`` / replay 的 DataFrame
                     里不带时区的时间按它本地化；策略的 ``self.timezone`` 同步
                     为该值（定时器与生命周期钩子按它算本地时刻）。传 None 等同
                     默认值；非法时区名抛 ``ValueError``
    :param day_close_delay: 实盘日终结算相对会话收盘的宽限秒数（默认 60.0）。
                            日终结算（Day 单过期、T+1 解冻、收盘快照）与
                            ``on_after_trading`` 在“会话收盘 + day_close_delay”
                            触发，收盘快照仍记在会话收盘时刻；留宽限是因为行情源
                            常在收盘后才推送最后一根已收盘 bar。收盘后该时长内
                            到达的行情仍归当日（不撮合、不产生权益点），结算在
                            “收盘 + day_close_delay”。按交易日历登记，
                            当日没有任何行情也会结算。取值 0～86400（0 即收盘后
                            立即结算），越界或非有限值抛 ``ValueError``，非数字抛
                            ``TypeError``。回测不受影响
    :param commission_policy: paper 撮合的佣金策略，与 ``run_backtest`` 同格式：
        ``{"type": "percent"|"fixed"|"per_unit", "value": ...}``；显式传入时
        优先于 ``commission_rate``
    :param commission_rate: paper 撮合的佣金率，作用于股票与基金（ETF）。
    :param stamp_tax_rate: paper 撮合的印花税率，只在股票卖出时收取；显式传入时
        全程固定、不查印花税时间表。
    :param stamp_tax_schedule: paper 撮合的印花税时间表
        ``[(生效日, 税率), ...]``，按每笔成交的成交日查表（与 ``run_backtest``
        同格式、同口径）；不能与 ``stamp_tax_rate`` 同时传。
    :param transfer_fee_rate: paper 撮合的过户费率，作用于股票与基金。
    :param min_commission: paper 撮合的最低佣金，作用于股票与基金。

                           以上费率参数与 ``run_backtest`` 同名同义，由同一个
                           ``resolve_execution_params`` 解析。默认零成本（与回测
                           一致）；优先级：显式参数 > ``broker_profile`` 模板 >
                           ``strategy_config`` > 默认；期货/期权沿用默认费率，会话
                           里只有期货/期权标的却传了费率参数时抛 ``ValueError``
    :param slippage: paper 撮合的滑点，与 ``run_backtest`` 同格式：
                     ``{"type": "percent"|"fixed"|"ticks"|"zero", "value": ...}``；
                     ``ticks`` 按各标的自己的 ``tick_size`` 换算；不传时取
                     ``broker_profile`` 模板的滑点，仍未设置则无滑点
    :param volume_limit_pct: paper 撮合的成交量限制：单根 bar 最多成交该 bar
                             成交量的这一比例，截断量按手数取整，与
                             ``run_backtest`` 同义；不传时取 ``broker_profile``
                             模板的值，仍未设置或 0 表示不限制。
    :param strategy_config: 可选 ``StrategyConfig``，作为 paper 撮合执行成本的默认
                             来源（优先级低于 ``broker_profile`` 与显式参数）。
                             只读取其中的执行成本字段：``commission_policy``、
                             ``commission_rate``、``stamp_tax_rate``、
                             ``stamp_tax_schedule``、``transfer_fee_rate``、
                             ``min_commission``、``slippage``、``volume_limit_pct``；
                             其余字段（如 ``initial_cash``、``risk``）不影响实盘
                             会话。与 ``run_backtest(config=BacktestConfig(
                             strategy_config=...))`` 同一份配置可直接复用，使回测与
                             paper 会话的费用口径一致。

                             以上参数只作用于 ``trading_mode="paper"``（由
                             akquant 撮合）；``broker_live`` 由柜台撮合，传了任一
                             参数即抛 ``ValueError``
    :param run_info: 运行信息，与 ``run_backtest`` 同名同义：策略经只读的
                     ``self.run_info`` 读取（主策略、各槽位与指标脚本读到同一份），
                     从 ``on_start`` 起可用。键为字符串，值只能是
                     str/int/float/bool/None 及由它们组成的 list/tuple/dict，
                     否则在连接网关之前抛 ``TypeError``/``ValueError``。
                     框架不解释其中的键
    :param history_refresh: 开盘前自动刷新历史（前复权口径下除权除息后整段历史被
                            重算，常驻会话里的历史与指标停在旧口径）。``None`` 或
                            ``"off"`` 关闭（默认）；``"pre_open"`` 开启：每个交易日
                            的盘前时点（先于 ``on_pre_open``）经行情源的
                            ``history_provider`` 重拉各标的的基础周期历史，与内存里
                            的历史按时间戳比对开高低收（相对差超过 1e-4 即口径
                            已变，成交量不比），只对变了的标的执行与
                            ``Strategy.replace_history`` 相同的替换与指标重建
                            （指标流重建标记的 ``reason`` 为 ``"history_refresh"``）。
                            口径已变但新拉取的历史末尾早于内存里最近一根 K 线的
                            标的当天不替换（告警，等行情源补齐后的交易日再替换）。
                            ``history_provider`` 在工作线程里执行，会话最多等
                            ``history_refresh_timeout`` 秒（缺省 20），
                            超时当天不刷新；等待期间 Ctrl+C / SIGTERM 约半秒内
                            生效，``duration`` 到点要等拉取返回或超时。
                            不依赖策略是否重写了生命周期钩子，指标脚本同样生效。
                            行情源没有 ``history_provider`` 时启动告警、不刷新；
                            拉取失败或数据不可用只告警，下一个交易日再试；盘中
                            启动的会话当天不补做；除权因子在盘前时点之后才发布
                            则当天不会刷新。其他取值抛 ``ValueError``。回测入口
                            没有这个参数
    :param history_refresh_timeout: ``history_refresh="pre_open"`` 时等
                            ``history_provider`` 返回的总时限（秒），缺省 20。
                            等待期间会话不处理任何事件，而盘前时点之后紧接着
                            就可能有集合竞价行情，不宜设得过大；标的很多时
                            更稳妥的做法是让 ``history_provider`` 内部分批并发
                            拉取。须为有限的正数，否则抛 ``ValueError``；
                            ``history_refresh`` 未开启时不起作用
    :param pre_trade_checks: 下单前检查，与 ``run_backtest`` 同名同义：可调用对象的
                             序列，每个形如 ``check(order, strategy)``，``order`` 是
                             只读的 ``PreTradeOrder``，返回 ``None`` 放行、返回字符串
                             拒单。对本次会话的全部策略（含各槽位）生效，在数量
                             已定、拆开平腿之前按列表顺序执行，第一条拒单即停，
                             先于策略级限额。被拒的委托触发 ``on_order`` +
                             ``on_reject``（``broker_live`` 下不向柜台报单，下单
                             回执为空且 ``failure="rejected"``）。与回测不同：检查
                             抛异常或返回值不是 ``None`` / 字符串时不终止会话，
                             该笔委托按拒单处理并记日志。止损止盈子单、强平、到期
                             处理、``paper`` 模式下外部信号通道送入的委托与撤单
                             不经过检查。元素不可调用时在连接网关之前抛
                             ``TypeError``
    :param market_rules: 可选的运行级市场规则配置，与 ``run_backtest`` 同义：
                             ``MarketRulesConfig(state_provider=...,
                             rule_tables=[CNStockRules()])``。用于解析各标的的
                             数量规则、交易日状态与期权元数据；``Instrument`` 上
                             显式设置的字段优先。传其他类型抛 ``TypeError``。
    :param broker_profile: 可选的券商成本/执行模板，``BrokerProfile`` 对象或内置
                             模板名；未知名称抛 ``ValueError``。与 ``run_backtest``
                             同义：模板给出费率、印花税时间表、滑点、成交量限制与
                             手数默认值，显式参数优先于模板；实盘下模板的费率与
                             执行成本只作用于 paper 会话，``broker_live`` 由柜台
                             撮合、仍用模板解析标的数量规则
    :param stop_flag: 可编程停止标志（``akquant.StopFlag``）。任意线程调用它的
                      ``set()`` 后，会话在主循环的下一次管线步进时按正常路径结束
                      （行情停摆时最多等一个等待超时，约 1 秒）：flush 尾部窗口、
                      触发 ``on_stop``，不抛异常。适合嵌入方按会话触发停止，不必
                      依赖进程信号；一个标志只用于一次会话，重跑请新建。
    :param state_store: 策略状态变量的保存与恢复。策略用类属性
                        ``state_variables = ("phase", "count")`` 声明要保存的
                        属性名；传状态文件路径（内置 JSON 文件存储）或带
                        ``load()`` / ``save(data)`` 的对象（见
                        ``akquant.StateStore``）即启用：每批成交回调之后、会话
                        结束时、策略调用 ``save_state()`` 时保存，下一次会话在各
                        策略的 ``on_start`` 之后恢复。取值须能无损写入 JSON，
                        否则启动时报错。持仓、资金与委托以柜台为准，不在此保存。
                        缺省 ``None`` 不启用；回测入口没有这个参数
    """
    if board_rules is not None:
        raise TypeError(
            "run_live.board_rules 已删除：请改用 market_rules=MarketRulesConfig("
            "state_provider=..., rule_tables=[CNStockRules()])"
        )
    if instruments is None:
        raise ValueError("run_live requires instruments")

    # 与 run_backtest 同一套合并规则: 指标脚本就是一个只画图的 slot。
    strategy_id = reconcile_strategy_id(strategy_cls, strategy_id)
    strategies_by_slot = merge_indicators_into_slots(
        strategy_id, strategies_by_slot, indicators
    )
    runner = LiveRunner(
        strategy_cls=strategy_cls,
        instruments=instruments,
        strategy_source=strategy_source,
        strategy_loader=strategy_loader,
        strategy_loader_options=strategy_loader_options,
        strategy_id=strategy_id,
        strategies_by_slot=strategies_by_slot,
        use_aggregator=use_aggregator,
        broker=broker,
        market_broker=market_broker,
        trader_broker=trader_broker,
        trading_mode=trading_mode,
        gateway_options=gateway_options,
        initialize=initialize,
        on_start=on_start,
        on_stop=on_stop,
        on_tick=on_tick,
        on_order=on_order,
        on_trade=on_trade,
        on_reject=on_reject,
        on_broker_connected=on_broker_connected,
        broker_ready_timeout=broker_ready_timeout,
        broker_ready_required=broker_ready_required,
        on_before_trading=on_before_trading,
        on_after_trading=on_after_trading,
        on_cross_section=on_cross_section,
        on_portfolio_update=on_portfolio_update,
        on_error=on_error,
        on_timer=on_timer,
        on_bars=on_bars,
        context=context,
        strategy_max_order_value=strategy_max_order_value,
        strategy_max_order_size=strategy_max_order_size,
        strategy_max_position_size=strategy_max_position_size,
        strategy_max_daily_loss=strategy_max_daily_loss,
        strategy_max_drawdown=strategy_max_drawdown,
        strategy_reduce_only_after_risk=strategy_reduce_only_after_risk,
        strategy_risk_cooldown_bars=strategy_risk_cooldown_bars,
        strategy_priority=strategy_priority,
        strategy_risk_budget=strategy_risk_budget,
        portfolio_risk_budget=portfolio_risk_budget,
        risk_budget_mode=risk_budget_mode,
        risk_budget_reset_daily=risk_budget_reset_daily,
        on_broker_event=on_broker_event,
        signal_port_ready=signal_port_ready,
        signal_source=signal_source,
        strategy_runtime_config=strategy_runtime_config,
        runtime_config_override=runtime_config_override,
        session_tag=session_tag,
        preload_history=preload_history,
        preload_bars=preload_bars,
        window_preload=window_preload,
        sessions=sessions,
        trading_calendar=trading_calendar,
        timezone=timezone,
        day_close_delay=day_close_delay,
        commission_policy=commission_policy,
        commission_rate=commission_rate,
        stamp_tax_rate=stamp_tax_rate,
        stamp_tax_schedule=stamp_tax_schedule,
        transfer_fee_rate=transfer_fee_rate,
        min_commission=min_commission,
        slippage=slippage,
        volume_limit_pct=volume_limit_pct,
        strategy_config=strategy_config,
        run_info=run_info,
        history_refresh=history_refresh,
        history_refresh_timeout=history_refresh_timeout,
        pre_trade_checks=pre_trade_checks,
        market_rules=market_rules,
        broker_profile=broker_profile,
        state_store=state_store,
        stop_flag=stop_flag,
    )
    runner.set_indicator_stream(
        indicator_recorder=indicator_recorder, on_event=on_event
    )
    runner.run(cash=cash, show_progress=show_progress, duration=duration)
