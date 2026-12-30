# -*- coding: utf-8 -*-
import functools
import math
import numbers
import re
import time as time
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

from ..akquant import Bar, DataFeed, Engine, Instrument
from ..backtest import BacktestStreamEvent
from ..config import DEFAULT_INITIAL_CASH
from ..gateway.factory import create_gateway_bundle
from ..indicator_recording import IndicatorSink
from ..log import build_log_extra, get_logger
from ..order_rules import MarketRulesResolver
from ..pre_trade import PreTradeCheck, validate_pre_trade_checks
from ..rules import (
    CHINA_MARKET_TIMEZONES,
    BrokerProfile,
    MarketRulesConfig,
    resolve_broker_profile,
)
from ..schema import DEFAULT_INPUT_TIMEZONE
from ..sessions_config import (
    SessionsArg,
    SessionsMap,
    normalize_sessions,
    normalize_trading_calendar,
)
from ..state_store import LiveStateSession, resolve_state_store
from ..strategy import (
    Strategy,
    StrategyRuntimeConfig,
)
from ..strategy.framework_hooks import (
    configure_engine_lifecycle_dispatch,
)
from ..strategy.history_refresh import (
    DEFAULT_PROVIDER_TIMEOUT_SECONDS,
    validate_history_refresh,
    validate_history_refresh_timeout,
)
from ..strategy.run_info import (
    freeze_run_info,
    reject_framework_context_keys,
)
from ._broker_bridge import (
    _CLOSED_ORDER_ID_LIMIT as _CLOSED_ORDER_ID_LIMIT,
)
from ._broker_bridge import _BrokerBridgeMixin
from ._broker_bridge import (
    _resolve_recovery_intervals as _resolve_recovery_intervals,
)
from ._gateway_setup import (
    _GatewaySetupMixin,
)
from ._history_preload import (
    _DEFAULT_HISTORY_CAPACITY as _DEFAULT_HISTORY_CAPACITY,
)
from ._history_preload import _HistoryPreloadMixin
from ._instrument_resolution import (
    _instruments_to_snapshots as _instruments_to_snapshots,
)
from ._instrument_resolution import (
    _resolve_live_instrument_specs as _resolve_live_instrument_specs,
)
from ._paper_execution import (
    resolve_paper_execution_params,
)
from ._preload import (
    PreloadResult,
    validate_preload_bars,
)
from ._session_clamp import _SessionClampMixin
from ._session_run import _SessionRunMixin
from ._session_run import (
    _StrategyCallbackFanout as _StrategyCallbackFanout,
)
from ._signal_source import _SignalSourceMixin
from ._strategy_setup import _StrategySetupMixin

logger = get_logger("gateway.live")

# 中国交易所所在时区(IANA 名与别名); 真实行情源配其他时区时构造期告警。
# 与规则层共用同一份名单, 不在实盘侧另抄一份。
_CHINA_TIMEZONES = CHINA_MARKET_TIMEZONES


#: ``session_tag`` 允许的字符集: 不含 ``-``(它是 ``client_order_id`` 的字段
#: 分隔符, tag 里出现会让前缀匹配产生歧义), 只允许字母/数字/下划线。
_SESSION_TAG_ALLOWED_CHARS = re.compile(r"^[A-Za-z0-9_]+$")
#: ``client_order_id`` 要发给柜台, 柜台字段有长度上限, 过长会被截断(截断
#: 直接破坏前缀匹配, 见设计文档"风险"一节)。
_SESSION_TAG_MAX_LEN = 32


#: ``day_close_delay`` 上界(秒): 一天。宽限再长就跨过下一交易日开盘, 当日改由
#: 下一交易日首个行情开日时补结算, 日历定时器失去意义。
_DAY_CLOSE_DELAY_MAX_SECONDS = 86_400.0


def _validate_day_close_delay(day_close_delay: object) -> int:
    """校验 ``day_close_delay``（秒）并换算为纳秒."""
    if isinstance(day_close_delay, bool) or not isinstance(
        day_close_delay, numbers.Real
    ):
        raise TypeError(
            "day_close_delay 须为秒数（int/float），"
            f"收到 {type(day_close_delay).__name__}，如 day_close_delay=60.0"
        )
    seconds = float(day_close_delay)
    if not math.isfinite(seconds) or not 0 <= seconds <= _DAY_CLOSE_DELAY_MAX_SECONDS:
        raise ValueError(
            "day_close_delay 须为 0～86400 之间的有限秒数"
            f"（收到 {day_close_delay!r}），它是实盘日终结算相对会话收盘的宽限，"
            "如 day_close_delay=60.0"
        )
    return int(round(seconds * 1_000_000_000))


def _validate_session_tag(session_tag: str) -> None:
    """校验 ``run_live(session_tag=...)``: fail-fast, 不做归一化兜底.

    刻意不静默改写调用方传入的标识: 平台如果以为传参就等于隔离生效, 但实际
    因为归一化悄悄改了值而没生效, 比直接报错更难排查。三条规则均在设计文档
    "一、``run_live`` 新增 ``session_tag`` 参数"一节说明。

    :param session_tag: 调用方传入的会话标记, 推荐传平台任务 ID。
    :raises ValueError: 含 ``-``、含 ``[A-Za-z0-9_]`` 之外的字符、或长度超过
        ``_SESSION_TAG_MAX_LEN``, 消息里给出可照抄的正确写法。
    """
    if not session_tag:
        raise ValueError(
            "session_tag 不能是空字符串; 不传该参数即可保持默认行为"
            "(随机会话标记, 不启用严格的多任务隔离)"
        )
    if "-" in session_tag:
        suggestion = session_tag.replace("-", "_")
        raise ValueError(
            f"session_tag={session_tag!r} 不能包含 '-': 它是 client_order_id "
            f"的字段分隔符({{broker}}-{{tag}}-{{seq}}), tag 里出现会让前缀匹配"
            f"产生歧义。请改用下划线分隔, 例如 session_tag={suggestion!r}"
        )
    if not _SESSION_TAG_ALLOWED_CHARS.match(session_tag):
        suggestion = re.sub(r"[^A-Za-z0-9_]", "_", session_tag)
        raise ValueError(
            f"session_tag={session_tag!r} 只能包含字母、数字、下划线"
            f"([A-Za-z0-9_]), 例如 session_tag={suggestion!r}"
        )
    if len(session_tag) > _SESSION_TAG_MAX_LEN:
        raise ValueError(
            f"session_tag={session_tag!r} 长度 {len(session_tag)} 超过上限 "
            f"{_SESSION_TAG_MAX_LEN}: client_order_id 要发给柜台, 柜台字段有"
            f"长度限制, 过长会被截断并破坏前缀匹配。例如截断为 "
            f"session_tag={session_tag[:_SESSION_TAG_MAX_LEN]!r}"
        )


def _clears_live_mark(run: Callable[..., None]) -> Callable[..., None]:
    """包住 ``LiveRunner.run``: 无论怎样退出, 都把各策略实例的 ``is_live`` 复位.

    标记在任何 ``on_start`` 之前就写上了, 之后的装配步骤(槽位策略的 ``on_start``、
    等柜台就绪等)都可能抛错使会话起不来, 所以复位不能只放在主循环的 ``finally`` 里。
    """

    @functools.wraps(run)
    def wrapper(self: "LiveRunner", *args: Any, **kwargs: Any) -> None:
        try:
            run(self, *args, **kwargs)
        finally:
            self._clear_live_mark()
            self._restore_wrapped_callbacks()

    return wrapper


class LiveRunner(
    _HistoryPreloadMixin,
    _BrokerBridgeMixin,
    _SessionClampMixin,
    _SignalSourceMixin,
    _GatewaySetupMixin,
    _StrategySetupMixin,
    _SessionRunMixin,
):
    """
    Live/Paper Trading Runner.

    Encapsulates the boilerplate code for setting up the engine, data feed,
    instruments, and gateways for live or paper trading.
    """

    def __init__(
        self,
        strategy_cls: Optional[
            Union[Type[Strategy], Strategy, Callable[[Any, Bar], None]]
        ],
        instruments: List[Instrument],
        strategy_source: Optional[Union[str, bytes]] = None,
        strategy_loader: Optional[str] = None,
        strategy_loader_options: Optional[Dict[str, Any]] = None,
        strategy_id: Optional[str] = None,
        strategies_by_slot: Optional[
            Dict[str, Union[Type[Strategy], Strategy, Callable[[Any, Bar], None]]]
        ] = None,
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
        strategy_runtime_config: Optional[
            Union[StrategyRuntimeConfig, Dict[str, Any]]
        ] = None,
        runtime_config_override: bool = True,
        session_tag: Optional[str] = None,
        preload_history: Any = None,
        preload_bars: Optional[int] = None,
        window_preload: Optional[Mapping[str, Any]] = None,
        sessions: Optional[SessionsArg] = None,
        trading_calendar: Optional[Iterable[Any]] = None,
        timezone: Optional[str] = DEFAULT_INPUT_TIMEZONE,
        day_close_delay: float = 60.0,
        commission_rate: Optional[float] = None,
        stamp_tax_rate: Optional[float] = None,
        transfer_fee_rate: Optional[float] = None,
        min_commission: Optional[float] = None,
        slippage: Optional[Dict[str, Any]] = None,
        volume_limit_pct: Optional[float] = None,
        commission_policy: Optional[Dict[str, Any]] = None,
        stamp_tax_schedule: Optional[Sequence[Tuple[Any, float]]] = None,
        strategy_config: Optional[Any] = None,
        run_info: Optional[Mapping[str, Any]] = None,
        history_refresh: Optional[str] = None,
        history_refresh_timeout: float = DEFAULT_PROVIDER_TIMEOUT_SECONDS,
        pre_trade_checks: Optional[Sequence[PreTradeCheck]] = None,
        board_rules: Optional[Any] = None,
        market_rules: Optional[MarketRulesConfig] = None,
        broker_profile: Optional[Union[str, BrokerProfile]] = None,
        stop_flag: Optional[Any] = None,
        state_store: Optional[Any] = None,
    ):
        """
        Initialize the LiveRunner.

        :param strategy_cls: Strategy class/instance, or function-style on_bar callback.
        :param strategy_id: Primary strategy id for slot ownership (default "_default").
        :param strategies_by_slot: Optional slot->strategy mapping
                                   for multi-slot runtime.
        :param instruments: List of instruments to trade.
        :param use_aggregator: Whether to use BarAggregator (default True).
        :param broker: Broker supplying **both** market data and trading.
            No default: pass either ``broker`` or the ``market_broker`` /
            ``trader_broker`` pair. Broker connection settings go into
            ``gateway_options``.
        :param market_broker: Market-data source, overriding ``broker`` for that
            side. Must be given together with ``trader_broker``; passing only one
            raises ``ValueError``. When both are given, ``broker`` is unused.
        :param trader_broker: Trading source, the counterpart of
            ``market_broker``. Use the pair to combine two single-sided brokers
            (``replay`` is market-data-only; some plugins are trading-only).
        :param initialize: Optional function-style initialize callback.
        :param on_start: Optional function-style on_start callback.
        :param on_stop: Optional function-style on_stop callback.
        :param on_tick: Optional function-style on_tick callback.
        :param on_order: Optional function-style on_order callback.
        :param on_trade: Optional function-style on_trade callback.
        :param on_reject: Optional function-style on_reject callback.
        :param on_broker_connected: Optional callback fired once the broker
            trader gateway reports readiness (heartbeat) after connect+start.
        :param broker_ready_timeout: Max seconds to poll trader_gateway.heartbeat()
            before giving up (default 30.0, sized for a real broker login, e.g. a
            multi-session login plus WS connect).
        :param broker_ready_required: If True (default), raise when broker
            readiness is not reached within broker_ready_timeout; pass False to
            only warn. Readiness is only polled in ``trading_mode='broker_live'``,
            so paper runs are unaffected. Defaulting to True is deliberate: while
            not ready, every submit raises RuntimeError anyway (see
            ``order_submitter``), so continuing to run buys no capability — it only
            trades one easily-missed warning for a stream of hard-to-attribute
            exceptions.
        :param on_before_trading: Optional function-style on_before_trading callback.
        :param on_after_trading: Optional function-style on_after_trading callback.
        :param on_cross_section:
            Optional function-style on_cross_section callback.
        :param on_portfolio_update:
            Optional function-style on_portfolio_update callback.
        :param on_error: Optional function-style on_error callback.
        :param on_timer: Optional function-style on_timer callback.
        :param on_bars: Optional function-style on_bars callback（实验性）.
        :param context: Optional context dict injected into function-style strategy.
        :param run_info: Read-only run information for ``self.run_info``; see
            ``run_live``. Validated here, before any gateway is connected.
        :param on_broker_event: Optional broker event observer callback.
        :param signal_port_ready: Optional callback receiving a ``SignalPort`` right
            before the engine loop starts. Use it to hand the port to an external
            signal source (HTTP webhook / MQ consumer) running on its own thread.
            Only meaningful for ``trading_mode='paper'``.
        :param preload_bars: Auto-preload control when the market source offers
            ``GatewayBundle.history_provider``. ``None`` (default) = auto (on
            unless tick-driven), ``0`` = off, ``N > 0`` = fetch N bars per symbol
            (clamped to 10000; also applies to tick-driven sessions). Ignored when
            ``preload_history`` is given. See ``run_live``.
        :param sessions: 代码前缀 → 时段模板名或自定义时段表（"default" 为全局
            默认）；不传时中国时区按资产类型取默认（股票 CN_STOCK、期货
            CN_FUTURES_DAY、期权 CN_OPTION），其他时区全天连续。可选模板见
            aq.SessionResolver.templates()；自定义时段表写法同 ``run_backtest``
        :param trading_calendar: 交易日列表（date/字符串/Timestamp）；不传时
            中国时区用内置的交易所日历（随版本更新，临近到期时启动告警），
            其他时区的非全天候时段表按工作日推算（节假日前后的夜盘与日终
            结算会算错），ALWAYS_OPEN 每天都算
        :param timezone: 时区名称（默认 "Asia/Shanghai"），与 ``run_backtest``
            同义。见 ``run_live``
        :param day_close_delay: 实盘日终结算相对会话收盘的宽限秒数（默认 60.0，
            取值 0～86400）。收盘后该时长内到达的行情仍归当日（不撮合、
            不产生权益点），结算在“收盘 + day_close_delay”。见 ``run_live``
        :param commission_policy: paper 撮合的佣金策略，与 ``run_backtest`` 同格式。
            见 ``run_live``
        :param commission_rate: paper 撮合的佣金率（股票与基金）。见 ``run_live``
        :param stamp_tax_rate: paper 撮合的印花税率（股票卖出）。见 ``run_live``
        :param stamp_tax_schedule: paper 撮合的印花税时间表，按成交日查表。见
            ``run_live``
        :param transfer_fee_rate: paper 撮合的过户费率（股票与基金）。见 ``run_live``
        :param min_commission: paper 撮合的最低佣金（股票与基金）。见 ``run_live``
        :param slippage: paper 撮合的滑点，与 ``run_backtest`` 同格式。见 ``run_live``
        :param volume_limit_pct: paper 撮合的成交量限制，0 表示不限制。见 ``run_live``
        :param strategy_config: ``StrategyConfig``，只读取其中的执行成本字段
            （费率、印花税时间表、滑点、成交量限制）。见 ``run_live``
        :param history_refresh: 开盘前自动刷新历史: ``None`` / ``"off"`` 关闭（默认），
            ``"pre_open"`` 每个交易日盘前经行情源的 ``history_provider`` 重拉、比对，
            有差异才替换。其他取值抛 ``ValueError``。见 ``run_live``
        :param history_refresh_timeout: 自动刷新时等 ``history_provider`` 返回的总
            时限(秒), 缺省 20。须为有限的正数, 否则抛 ``ValueError``。见 ``run_live``
        :param pre_trade_checks: 下单前检查(可调用对象的序列)。元素不可调用时抛
            ``TypeError``。见 ``run_live``
        :param market_rules: 运行级市场规则配置(``MarketRulesConfig``), 与
            ``run_backtest`` 同义; 传其他类型抛 ``TypeError``。见 ``run_live``
        :param broker_profile: 券商成本/执行模板(``BrokerProfile`` 对象或内置
            模板名)。未知名称抛 ``ValueError``。见 ``run_live``
        :param state_store: 策略状态变量的存储: 状态文件路径或带 ``load()`` /
            ``save(data)`` 的对象。其他取值抛 ``TypeError``。见 ``run_live``
        """
        self.strategy_cls = strategy_cls
        self.strategy_source = strategy_source
        self.strategy_loader = strategy_loader
        self.strategy_loader_options = strategy_loader_options
        self.strategy_id = (strategy_id or "_default").strip() or "_default"
        # 保留调用方是否显式给了 strategy_id: 从 strategy_source 加载的类可能在
        # 类定义行写了 id=, 要在加载后再对账一次(见 _build_strategy_topology)。
        self._explicit_strategy_id: Optional[str] = (
            str(strategy_id).strip() or None if strategy_id is not None else None
        )
        self.strategies_by_slot = strategies_by_slot or {}
        self.instruments = instruments
        self._subscribed_symbols_cache: set[str] | None = None
        self.gateway_options = dict(gateway_options or {})
        self.use_aggregator = use_aggregator
        self.broker = self._resolve_broker_label(broker, market_broker, trader_broker)
        # 行情源与交易源可分别覆盖 broker: 补齐单边 broker
        # (middleware 只有交易 / replay 只有行情)。
        self.market_broker = market_broker
        self.trader_broker = trader_broker
        self.trading_mode = trading_mode
        self.initialize = initialize
        self.on_start = on_start
        self.on_stop = on_stop
        self.on_tick = on_tick
        self.on_order = on_order
        self.on_trade = on_trade
        self.on_reject = on_reject
        self.on_broker_connected = on_broker_connected
        self.broker_ready_timeout = broker_ready_timeout
        self.broker_ready_required = broker_ready_required
        self.on_before_trading = on_before_trading
        self.on_after_trading = on_after_trading
        self.on_cross_section = on_cross_section
        self.on_portfolio_update = on_portfolio_update
        self.on_error = on_error
        self.on_timer = on_timer
        self.on_bars = on_bars
        self.context = context or {}
        reject_framework_context_keys(self.context)
        self._run_info = freeze_run_info(run_info)
        self.strategy_max_order_value = self._normalize_strategy_float_map(
            strategy_max_order_value
        )
        self.strategy_max_order_size = self._normalize_strategy_float_map(
            strategy_max_order_size
        )
        self.strategy_max_position_size = self._normalize_strategy_float_map(
            strategy_max_position_size
        )
        self.strategy_max_daily_loss = self._normalize_strategy_float_map(
            strategy_max_daily_loss
        )
        self.strategy_max_drawdown = self._normalize_strategy_float_map(
            strategy_max_drawdown
        )
        self.strategy_reduce_only_after_risk = self._normalize_strategy_bool_map(
            strategy_reduce_only_after_risk
        )
        self.strategy_risk_cooldown_bars = self._normalize_strategy_int_map(
            strategy_risk_cooldown_bars
        )
        self.strategy_priority = self._normalize_strategy_int_map(strategy_priority)
        self.strategy_risk_budget = self._normalize_strategy_float_map(
            strategy_risk_budget
        )
        self.portfolio_risk_budget = (
            float(portfolio_risk_budget) if portfolio_risk_budget is not None else None
        )
        self.risk_budget_mode = risk_budget_mode
        self.risk_budget_reset_daily = bool(risk_budget_reset_daily)
        self.on_broker_event = on_broker_event
        self.signal_port_ready = signal_port_ready
        self.signal_source = signal_source
        # 可编程停止标志(akquant.StopFlag): run() 里在 engine.run() 之前下发。
        self.stop_flag = stop_flag
        self.strategy_runtime_config = strategy_runtime_config
        self.runtime_config_override = bool(runtime_config_override)
        # fail-fast 校验, 不做归一化兜底: 静默改写调用方传入的标识会让平台
        # 以为多任务隔离生效了而实际没生效, 见 _validate_session_tag。
        if session_tag is not None:
            _validate_session_tag(session_tag)
        self.session_tag = session_tag
        self.preload_history = preload_history
        self.preload_bars = validate_preload_bars(preload_bars)
        self.window_preload = window_preload
        self.history_refresh = validate_history_refresh(history_refresh)
        self.history_refresh_timeout = validate_history_refresh_timeout(
            history_refresh_timeout
        )
        # 下单前检查: 构造时校验(元素不可调用即报错), run() 里写到各策略实例上。
        self._pre_trade_checks = validate_pre_trade_checks(pre_trade_checks)
        if board_rules is not None:
            raise TypeError(
                "LiveRunner.board_rules 已删除：请改用 market_rules=MarketRulesConfig("
                "state_provider=..., rule_tables=[CNStockRules()])"
            )
        if market_rules is None:
            self._market_rules = MarketRulesConfig()
        elif isinstance(market_rules, MarketRulesConfig):
            self._market_rules = market_rules
        else:
            raise TypeError(
                "market_rules must be a MarketRulesConfig instance, got "
                f"{type(market_rules).__name__}"
            )
        self._broker_profile = resolve_broker_profile(broker_profile)
        self._market_rules_resolver = MarketRulesResolver(self._market_rules)
        # 策略状态变量的存储: 构造时归一(类型错立即报错), run() 里挂到各策略实例上。
        self._state_store = resolve_state_store(state_store)
        self._state_session: Optional[LiveStateSession] = None
        # 交易时段表与交易日历: 构造时归一(类型错、空日历立即报错), 模板名与
        # 自定义段的取值由 run() 里 engine.configure_sessions 校验。
        self.sessions: Optional[SessionsMap] = normalize_sessions(sessions)
        self.trading_calendar = normalize_trading_calendar(trading_calendar)
        self.day_close_delay_ns = _validate_day_close_delay(day_close_delay)
        # paper 撮合参数: 构造时校验(broker_live 下传了即报错), run() 里在市场
        # 配置之后下发, 见 _paper_execution。
        self._paper_execution = resolve_paper_execution_params(
            trading_mode=self.trading_mode,
            instruments=self.instruments or [],
            broker_profile=self._broker_profile,
            commission_policy=commission_policy,
            commission_rate=commission_rate,
            stamp_tax_rate=stamp_tax_rate,
            stamp_tax_schedule=stamp_tax_schedule,
            transfer_fee_rate=transfer_fee_rate,
            min_commission=min_commission,
            slippage=slippage,
            volume_limit_pct=volume_limit_pct,
            strategy_config=strategy_config,
        )
        self._preload_result: Optional[PreloadResult] = None
        self._signal_dispatcher: Any = None
        # Indicator streaming wiring (set via set_indicator_stream / run_live).
        self._indicator_recorder_override: Optional[IndicatorSink] = None
        self._stream_on_event: Optional[Callable[[BacktestStreamEvent], None]] = None
        self._init_broker_bridge_state()

        self.feed = DataFeed.create_live()  # type: ignore
        self.engine = Engine()
        # 会话时区, 由 run() 最先下发引擎(非法时区名在连网关之前报错)。
        # None/空串回退默认 Asia/Shanghai, 与 run_backtest 一致。
        self.timezone = str(timezone or DEFAULT_INPUT_TIMEZONE).strip()
        self._warn_non_china_timezone()

        # 收尾派发的目标: run() 里策略创建成功后写入。预置 None/空是因为
        # run() 在创建策略之前就可能抛(网关工厂、broker_live 校验), 那时
        # 收尾派发也会被调用。
        self._stop_target_strategy: Optional[Strategy] = None
        self._stop_target_slot_strategies: Dict[str, Strategy] = {}

    def set_indicator_stream(
        self,
        *,
        indicator_recorder: Optional[IndicatorSink] = None,
        on_event: Optional[Callable[[BacktestStreamEvent], None]] = None,
    ) -> None:
        """Configure realtime indicator streaming for this live session.

        :param indicator_recorder: Optional public :class:`IndicatorSink` to
            collect indicator points; when omitted a streaming sink is used if
            ``on_event`` is provided.
        :param on_event: Optional stream event callback receiving
            ``indicator_point`` / ``indicator_snapshot`` events.
        """
        self._indicator_recorder_override = indicator_recorder
        self._stream_on_event = on_event

    @_clears_live_mark
    def run(
        self,
        cash: float = DEFAULT_INITIAL_CASH,
        show_progress: bool = False,
        duration: Optional[str] = None,
    ) -> None:
        """
        Run the live/paper trading session.

        :param cash: Initial cash (default 100,000, same as backtest).
        :param show_progress: Whether to show progress bar (default False).
        :param duration: Optional run duration string (e.g., "1m", "1h", "60s").
                         If set, strategy will stop after this duration.
        """
        logger.info(
            "Configuring live engine",
            extra=self._runner_log_extra(phase="live"),
        )
        market_rules = getattr(self, "_market_rules", None) or MarketRulesConfig()
        self._configure_live_engine(cash, market_rules)
        symbols = [inst.symbol for inst in self.instruments]
        bundle = self._create_gateway_bundle(symbols)
        # replay: 生命周期锚定首个回放事件、按最后事件判定收尾(同回测), 须在
        # engine.run() 之前下发; 真实行情源不设, 生命周期仍按墙钟。
        # 收盘宽限钳制须在网关线程启动、开始推行情之前下发。
        replay_awaits_close = self._configure_gateway_session_semantics(bundle)
        self._start_live_gateways(bundle)
        strategy_instance, slot_strategy_instances, effective_strategy_id = (
            self._build_and_prepare_strategies(bundle, symbols)
        )
        self._bind_broker_live_channel(
            bundle,
            strategy_instance,
            slot_strategy_instances,
            effective_strategy_id,
        )
        self._start_slot_strategies_and_await_replay(
            bundle, strategy_instance, slot_strategy_instances
        )
        self._apply_session_limits(
            strategy_instance,
            slot_strategy_instances,
            duration,
            bundle,
            replay_awaits_close,
        )
        self._start_signal_ingress(
            strategy_instance, slot_strategy_instances, effective_strategy_id
        )
        # 开盘前自动刷新历史(缺省关闭): 开启时盘前事件无条件派发 —— 刷新不该取决于
        # 策略有没有重写生命周期钩子。未开启时与此前完全相同。
        history_refresher = self._build_history_refresher(bundle, symbols)
        configure_engine_lifecycle_dispatch(
            self.engine,
            [strategy_instance, *slot_strategy_instances.values()],
            force_pre_open=history_refresher is not None,
        )
        self._run_live_session(
            strategy_instance, slot_strategy_instances, history_refresher, show_progress
        )

    def _create_gateway_bundle(self, symbols: List[str]) -> Any:
        """按券商配置创建行情/交易网关包, 记下能力与行情网关引用."""
        gateway_kwargs = self._build_gateway_kwargs()
        bundle = create_gateway_bundle(
            broker=self.broker,
            market_broker=getattr(self, "market_broker", None),
            trader_broker=getattr(self, "trader_broker", None),
            feed=self.feed,
            symbols=symbols,
            use_aggregator=self.use_aggregator,
            **gateway_kwargs,
        )
        self._broker_capabilities = bundle.trader_capabilities
        # 供 _configure_strategy_slots 装配 subscribe() 转发用: 行情网关在此刻已
        # 建好, 但策略的 on_start(里面才调 subscribe)要等到 engine.run() 才触发,
        # 所以只能存下网关引用, 到 subscribe 发生的当刻再运行期下发。
        self._market_gateway = bundle.market_gateway
        return bundle

    def _runner_log_extra(self, *, phase: str) -> dict[str, Any]:
        strategy_id = (
            str(getattr(self, "strategy_id", "_default")).strip() or "_default"
        )
        return build_log_extra(
            phase=phase,
            strategy_id=strategy_id,
            slot=strategy_id if strategy_id != "_default" else None,
        )
