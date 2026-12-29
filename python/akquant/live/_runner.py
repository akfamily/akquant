# -*- coding: utf-8 -*-
import functools
import math
import numbers
import random
import re
import signal
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
    cast,
)

from ..akquant import AssetType, Bar, DataFeed, Engine, Instrument
from ..backtest import BacktestStreamEvent
from ..config import DEFAULT_INITIAL_CASH
from ..gateway.broker_event_adapter import map_order_snapshot, map_trade
from ..gateway.broker_models import BrokerCapability
from ..gateway.broker_runtime import BrokerRuntime
from ..gateway.factory import create_gateway_bundle
from ..gateway.order_submitter import (
    build_live_order_client_ids,
    find_live_close_position,
    resolve_live_order_legs,
    validate_live_order_client_ids,
)
from ..gateway.registry import list_registered_brokers
from ..gateway.symbol_match import normalize_symbol_for_match
from ..gateway.trader_base import TraderGatewayBase
from ..indicator_recording import IndicatorSink, declare_plotted_indicators
from ..log import build_log_extra, get_logger
from ..order_rules import MarketRulesResolver
from ..pre_trade import PreTradeCheck, validate_pre_trade_checks
from ..rules import (
    CHINA_MARKET_TIMEZONES,
    UNSET,
    BrokerProfile,
    InstrumentRuleResolver,
    InstrumentSpec,
    MarketRulesConfig,
    RuleSource,
    resolve_broker_profile,
)
from ..rules.snapshot import instrument_snapshot_from_spec
from ..schema import DEFAULT_INPUT_TIMEZONE
from ..sessions_config import (
    SessionsArg,
    SessionsMap,
    build_session_resolver,
    normalize_sessions,
    normalize_trading_calendar,
    parse_asset_type_name,
)
from ..state_store import STATE_SESSION_ATTR, LiveStateSession, resolve_state_store
from ..strategy import (
    InstrumentSnapshot,
    Strategy,
    StrategyRuntimeConfig,
    ensure_run_info_untampered,
    reconcile_strategy_id,
)
from ..strategy_framework_hooks import (
    configure_engine_lifecycle_dispatch,
    normalize_dual_stream_declaration,
)
from ..strategy_history_refresh import (
    DEFAULT_PROVIDER_TIMEOUT_SECONDS,
    HistoryRefresher,
    validate_history_refresh,
    validate_history_refresh_timeout,
)
from ..strategy_loader import resolve_strategy_input
from ..strategy_replace_history import LiveSession, capture_pristine_indicators
from ..strategy_run_info import (
    EMPTY_RUN_INFO,
    freeze_run_info,
    reject_context_keys_shadowing_internals,
    reject_framework_context_keys,
)
from ..strategy_runtime_config import apply_strategy_runtime_config
from ..strategy_window import configure_engine_window_subscriptions
from ..utils import format_metric_value
from ..window_preload import (
    SEED_FREQ,
    auto_window_preload_days,
    normalize_window_preload,
    seedable_window_freqs,
)
from ._gateway_setup import (
    start_gateway_thread,
)
from ._paper_execution import (
    apply_paper_execution_params,
    resolve_paper_execution_params,
)
from ._payload_utils import (
    is_terminal_status,
    normalize_broker_recovery_mode,
    payload_field,
    payload_to_dict,
)
from ._preload import (
    PreloadResult,
    auto_preload_count,
    clamp_preload_bars,
    is_tick_driven,
    normalize_preload_history,
    validate_preload_bars,
)
from ._strategy_maps import (
    normalize_strategy_bool_map,
    normalize_strategy_float_map,
    normalize_strategy_int_map,
    validate_strategy_map_keys,
)
from ._stream_sink import (
    NotifyEmitter,
    StreamingIndicatorSink,
    UserMessageStreamSink,
)

logger = get_logger("gateway.live")

# 中国交易所所在时区(IANA 名与别名); 真实行情源配其他时区时构造期告警。
# 与规则层共用同一份名单, 不在实盘侧另抄一份。
_CHINA_TIMEZONES = CHINA_MARKET_TIMEZONES

#: 实盘引擎历史缓冲的默认容量, 对齐 ``Engine::new`` 里的 ``HistoryBuffer::new(10000)``。
#: 预热扩容取 ``max(预热深度, 本值)``: 超大预热扩容而非截断(设计 §9.1)。
_DEFAULT_HISTORY_CAPACITY = 10000

#: recovery 三档节奏的默认间隔(秒): 心跳每拍 / 资金中频 / 全量 sync 低频兜底。
_DEFAULT_RECOVERY_TICK_SEC = 1.0
_DEFAULT_RECOVERY_ACCOUNT_SEC = 5.0
_DEFAULT_RECOVERY_SYNC_SEC = 30.0
# replay: engine.run() 之前等推送线程推完全部行情的上限(秒), 见 _await_replay_pushed
_REPLAY_PUSH_WAIT_SECONDS = 60.0

#: `_closed_broker_order_ids` 会话级有界 FIFO 上限。它只需要覆盖"委托进终态
#: 之后还会收到多久的后续回报"这个时间窗(内置 broker 是同一 payload 成对
#: 派发 order 与 execution_report, 成交回报最多晚到几秒), 不是"永久记住",
#: 故取一个数量级余量即可, 无需像 recovery 层的去重表那样撑到 5 万/10 万单。
_CLOSED_ORDER_ID_LIMIT = 10000

#: ``session_tag`` 允许的字符集: 不含 ``-``(它是 ``client_order_id`` 的字段
#: 分隔符, tag 里出现会让前缀匹配产生歧义), 只允许字母/数字/下划线。
_SESSION_TAG_ALLOWED_CHARS = re.compile(r"^[A-Za-z0-9_]+$")
#: ``client_order_id`` 要发给柜台, 柜台字段有长度上限, 过长会被截断(截断
#: 直接破坏前缀匹配, 见设计文档"风险"一节)。
_SESSION_TAG_MAX_LEN = 32


#: 收盘钳制宽限比 ``day_close_delay`` 少的余量(纳秒)。钳制的收盘 bar 在
#: 收盘 + 钳制宽限 + 补发宽限(2 秒)之后、补发线程下一次轮询(≤1 秒)时推出, 须早于
#: 收盘定时器(收盘 + ``day_close_delay``), 否则推到时当日已结算(引擎会忽略其收盘价
#: 标记并告警)。余下约 2 秒留给线程调度与 GIL 等待。``day_close_delay`` 不足它时
#: 不开启钳制。
_SESSION_CLAMP_MARGIN_NS = 5_000_000_000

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


def _positive_interval(value: Any, default: float, name: str) -> float:
    """把配置值读成正浮点数; 非法值回退默认并告警(不抛异常).

    :param value: 原始配置值,可能是 ``None``/字符串/负数等非法输入。
    :param default: 校验失败时回退的默认值。
    :param name: 配置项名(用于告警信息)。
    :return: 校验通过的正浮点数,或回退的 ``default``。
    """
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        if value is not None:
            logger.warning(
                "gateway_options.%s is not a number (%r), falling back to %s",
                name,
                value,
                default,
            )
        return default
    if not math.isfinite(parsed):
        logger.warning(
            "gateway_options.%s must be finite (got %s), falling back to %s",
            name,
            parsed,
            default,
        )
        return default
    if parsed <= 0:
        logger.warning(
            "gateway_options.%s must be positive (got %s), falling back to %s",
            name,
            parsed,
            default,
        )
        return default
    return parsed


def _resolve_recovery_intervals(options: dict[str, Any]) -> tuple[float, float, float]:
    """解析 recovery 三档间隔并钳制成 tick <= account <= sync.

    柜台限流阈值是部署期才知道的外部约束(不同券商不同), 故三档都可由
    ``gateway_options`` 覆盖 —— 与 ``recovery_mode`` 走同一入口。

    越界**只钳制 + WARNING, 不抛异常**: 参数间有隐含约束(资金刷新不该比心跳还
    密、全量 sync 不该比资金刷新还密), 但让运维在启动时吃 ``ValueError`` 是最差
    的处理方式。风格与 ``normalize_broker_recovery_mode`` 的归一化一致。

    :param options: ``gateway_options`` 字典。
    :return: ``(tick, account, sync)`` 三个间隔(秒)。
    """
    tick = _positive_interval(
        options.get("recovery_interval_sec"),
        _DEFAULT_RECOVERY_TICK_SEC,
        "recovery_interval_sec",
    )
    account = _positive_interval(
        options.get("recovery_account_interval_sec"),
        _DEFAULT_RECOVERY_ACCOUNT_SEC,
        "recovery_account_interval_sec",
    )
    sync = _positive_interval(
        options.get("recovery_sync_interval_sec"),
        _DEFAULT_RECOVERY_SYNC_SEC,
        "recovery_sync_interval_sec",
    )
    if account < tick:
        logger.warning(
            "recovery_account_interval_sec (%s) < recovery_interval_sec (%s); "
            "clamped to the tick interval",
            account,
            tick,
        )
        account = tick
    if sync < account:
        logger.warning(
            "recovery_sync_interval_sec (%s) < recovery_account_interval_sec (%s); "
            "clamped to the account interval",
            sync,
            account,
        )
        sync = account
    return tick, account, sync


def _explicit_or_unset(value: Any) -> Any:
    """``None`` 视为未设置(回落到规则表/默认)."""
    return UNSET if value is None else value


def _explicit_false_switch(value: Any) -> Any:
    """显式关闭的校验开关作为解析输入; 默认 True 视为未设置."""
    return False if value is False else UNSET


def _apply_market_rules_to_instrument(
    inst: Instrument, spec: InstrumentSpec
) -> Instrument:
    """给引擎用的标的副本补上解析后的数量规则与校验开关(不改调用方传入的 Instrument).

    replay/paper 的本地撮合由引擎按 Instrument 校验数量与价格; 解析后的
    ``min_quantity`` / ``quantity_step``、板块与校验开关写入副本, 其余字段原样复制。
    """
    return Instrument(
        symbol=str(inst.symbol),
        asset_type=inst.asset_type,
        multiplier=float(inst.multiplier),
        margin_ratio=float(inst.margin_ratio),
        tick_size=float(inst.tick_size),
        option_type=getattr(inst, "option_type", None),
        strike_price=getattr(inst, "strike_price", None),
        expiry_date=getattr(inst, "expiry_date", None),
        lot_size=float(inst.lot_size),
        underlying_symbol=getattr(inst, "underlying_symbol", None),
        settlement_type=getattr(inst, "settlement_type", None),
        settlement_price=getattr(inst, "settlement_price", None),
        option_margin_model=getattr(inst, "option_margin_model", None),
        implied_volatility=getattr(inst, "implied_volatility", None),
        reference_volatility=getattr(inst, "reference_volatility", None),
        sellable_after_days=getattr(inst, "sellable_after_days", None),
        min_quantity=spec.contract.min_quantity,
        quantity_step=spec.contract.quantity_step,
        market=getattr(inst, "market", None),
        board=spec.identity.board,
        enforce_tick_size=spec.trading.validation.tick_size,
        enforce_lot_size=spec.trading.validation.lot_size,
        enforce_price_limit=spec.trading.validation.price_limit,
    )


def _resolve_live_instrument_specs(
    instruments: Sequence[Instrument],
    *,
    market_rules: MarketRulesConfig,
    broker_profile: Optional[BrokerProfile] = None,
    timezone: Optional[str] = None,
) -> Dict[str, InstrumentSpec]:
    """按与回测相同的解析器解析实盘标的规格; 解析失败直接抛错."""
    resolver = InstrumentRuleResolver(
        market_rules=market_rules,
        broker_profile=broker_profile,
        price_limit_table=market_rules.price_limit_table,
        timezone=timezone,
    )
    specs: Dict[str, InstrumentSpec] = {}
    for inst in instruments or []:
        symbol = str(inst.symbol)
        specs[symbol] = resolver.resolve(
            symbol,
            getattr(inst, "asset_type", UNSET),
            market=_explicit_or_unset(getattr(inst, "market", None)),
            board=_explicit_or_unset(getattr(inst, "board", None)),
            tick_size=_explicit_or_unset(getattr(inst, "tick_size", None)),
            lot_size=_explicit_or_unset(getattr(inst, "lot_size", None)),
            multiplier=_explicit_or_unset(getattr(inst, "multiplier", None)),
            margin_ratio=_explicit_or_unset(getattr(inst, "margin_ratio", None)),
            min_quantity=_explicit_or_unset(getattr(inst, "min_quantity", None)),
            quantity_step=_explicit_or_unset(getattr(inst, "quantity_step", None)),
            sellable_after_days=_explicit_or_unset(
                getattr(inst, "sellable_after_days", None)
            ),
            price_limit_pct=_explicit_or_unset(getattr(inst, "price_limit_pct", None)),
            enforce_tick_size=_explicit_false_switch(
                getattr(inst, "enforce_tick_size", True)
            ),
            enforce_lot_size=_explicit_false_switch(
                getattr(inst, "enforce_lot_size", True)
            ),
            enforce_price_limit=_explicit_false_switch(
                getattr(inst, "enforce_price_limit", True)
            ),
            option_margin_model=_explicit_or_unset(
                getattr(inst, "option_margin_model", None)
            ),
            option_type=_explicit_or_unset(getattr(inst, "option_type", None)),
            strike_price=_explicit_or_unset(getattr(inst, "strike_price", None)),
            expiry_date=_explicit_or_unset(getattr(inst, "expiry_date", None)),
            underlying_symbol=_explicit_or_unset(
                getattr(inst, "underlying_symbol", None)
            ),
            implied_volatility=_explicit_or_unset(
                getattr(inst, "implied_volatility", None)
            ),
            reference_volatility=_explicit_or_unset(
                getattr(inst, "reference_volatility", None)
            ),
            settlement_type=_explicit_or_unset(getattr(inst, "settlement_type", None)),
            settlement_price=_explicit_or_unset(
                getattr(inst, "settlement_price", None)
            ),
            contract_source=RuleSource.INSTRUMENT_OBJECT.value,
            explicit_sellable_source=RuleSource.INSTRUMENT_OBJECT.value,
        )
    return specs


def _instruments_to_snapshots(
    instruments: Sequence[Instrument],
    *,
    market_rules: Optional[MarketRulesConfig] = None,
    broker_profile: Optional[BrokerProfile] = None,
    timezone: Optional[str] = None,
) -> Dict[str, InstrumentSnapshot]:
    """把 live 的 ``Instrument`` 列表转成策略侧可读的标的快照.

    与回测共用 ``InstrumentRuleResolver`` + ``instrument_snapshot_from_spec``：
    未显式配置的标的同样按市场/板块/规则表解析 ``sellable_after_days``、
    数量规则与期权元数据。
    """
    rules = market_rules or MarketRulesConfig()
    specs = _resolve_live_instrument_specs(
        instruments,
        market_rules=rules,
        broker_profile=broker_profile,
        timezone=timezone,
    )
    resolver = MarketRulesResolver(rules)
    snapshots: Dict[str, InstrumentSnapshot] = {}
    for symbol, spec in specs.items():
        rule = resolver.resolve_rule(symbol, None)
        snapshots[symbol] = instrument_snapshot_from_spec(
            spec,
            sell_odd_lot_exempt=(
                bool(rule.sell_odd_lot_exempt) if rule is not None else True
            ),
        )
    return snapshots


class _StrategyCallbackFanout:
    """多槽位 broker_live 的柜台回调路由器.

    与回测/paper 的槽位语义一致(``Rust 订单账本的槽位归属规则
    (src/order_ledger.rs::SlotOwnership)``):
    订单、成交、执行回报与 OCO/Bracket 协调(``_process_order_groups``)按
    ``owner_strategy_id`` 只派给所属槽位, owner 为空或不在任何槽位的归默认
    槽位; 账户回调 ``on_portfolio_update`` 是全账户的, 广播给全部槽位。

    owner 由 runner 的 ``_resolve_owner_strategy_id`` 解析: 先读 payload 的
    ``owner_strategy_id``(适配后的订单/成交已带), 取不到时按
    ``client_order_id``/``broker_order_id`` 查下单时登记的归属表(执行回报是
    原始 payload, 走这条)。每个槽位的回调经 runner 的
    ``_safe_strategy_callback`` 调用: 异常按该槽位记日志并转给它的 on_error,
    不影响其余槽位。

    单策略会话不经过本类, 回调目标就是主策略本身。
    """

    def __init__(
        self,
        strategies_by_slot: Dict[str, Strategy],
        default_slot_id: str,
        resolve_owner: Callable[[Any], str],
        safe_callback: Callable[[Strategy, str, Any], None],
    ):
        if default_slot_id not in strategies_by_slot:
            raise ValueError(
                f"默认槽位 {default_slot_id!r} 不在槽位表 "
                f"{sorted(strategies_by_slot)} 中; 请检查 strategy_id 与 "
                "strategies_by_slot 的配置"
            )
        self._strategies_by_slot = dict(strategies_by_slot)
        self._default_slot_id = default_slot_id
        self._resolve_owner = resolve_owner
        self._safe_callback = safe_callback

    def _owner_strategy(self, payload: Any) -> Strategy:
        owner = str(self._resolve_owner(payload) or "").strip()
        strategy = self._strategies_by_slot.get(owner)
        if strategy is None:
            return self._strategies_by_slot[self._default_slot_id]
        return strategy

    def _route(self, callback_name: str, payload: Any) -> None:
        self._safe_callback(self._owner_strategy(payload), callback_name, payload)

    def on_order(self, order: Any) -> None:
        self._route("on_order", order)

    def on_trade(self, trade: Any) -> None:
        self._route("on_trade", trade)

    def on_execution_report(self, report: Any) -> None:
        self._route("on_execution_report", report)

    def _process_order_groups(self, trade: Any) -> None:
        # OCO/Bracket 组登记在下单的槽位上, 只有它能撤对手腿/激活子单。
        self._route("_process_order_groups", trade)

    def _framework_save_state_after_trades(self, trade: Any) -> None:
        # 状态存储由全部槽位共用, 交给成交所属的槽位触发保存即可。
        self._route("_framework_save_state_after_trades", trade)

    def on_portfolio_update(self, snapshot: Any) -> None:
        for strategy in self._strategies_by_slot.values():
            self._safe_callback(strategy, "on_portfolio_update", snapshot)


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


class LiveRunner:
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

    def _all_instruments_are_futures(self) -> bool:
        """本次会话的标的是否全为期货.

        决定用哪种中国市场配置: ``use_china_futures_market()`` 只配期货费率,
        ``stock`` / ``fund`` / ``option`` 均为 ``None``, Rust 侧撮合遇到非期货
        订单会 panic(``src/market/china.rs``); ``use_china_market()`` 配齐四类。
        与回测的资产类型分支(``backtest/engine.py``)对齐。

        无标的时返回 True, 保持改动前的行为不变。
        """
        from ..backtest.engine import _asset_type_to_upper_name

        instruments = getattr(self, "instruments", None) or []
        if not instruments:
            return True
        return all(
            _asset_type_to_upper_name(inst.asset_type) == "FUTURES"
            for inst in instruments
        )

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
        # 引擎时区最先下发: 交易日划分、日终结算时刻、默认时段表(规则 B: 非中国
        # 时区全天连续)都按它算; 非法时区名在此报 ValueError, 尚未连任何网关。
        self.engine.set_timezone_name(self._session_timezone())
        self.engine.add_data(self.feed)
        self.engine.set_cash(cash)

        market_rules = getattr(self, "_market_rules", None) or MarketRulesConfig()
        live_specs = _resolve_live_instrument_specs(
            self.instruments,
            market_rules=market_rules,
            broker_profile=getattr(self, "_broker_profile", None),
            timezone=self._session_timezone(),
        )
        for instrument in self.instruments:
            symbol = str(instrument.symbol)
            instrument = _apply_market_rules_to_instrument(
                instrument, live_specs[symbol]
            )
            if hasattr(instrument, "with_sellable_after_days"):
                instrument = instrument.with_sellable_after_days(
                    live_specs[symbol].trading.sellable_after_days
                )
            self.engine.add_instrument(instrument)

        if self.trading_mode == "broker_live":
            self.engine.use_realtime_execution()
        else:
            self.engine.use_simulated_execution()

        # 市场配置按资产类型分支: 只配期货费率时, 股票/基金/期权订单会在 Rust
        # 撮合层 panic(找不到对应配置)。回测早有此分支, live 此前一直无条件用
        # 期货配置, 导致任何含股票标的的 paper 会话下单即 panic。
        if self._all_instruments_are_futures():
            self.engine.use_china_futures_market()
        else:
            self.engine.use_china_market()
        # 涨跌停/滑点边界配置须在执行模式与市场配置之后: use_simulated_execution()
        # 会新建撮合器并把涨跌停配置重置为默认关闭, 先下发会被冲掉。
        self.engine.set_stock_price_limit_options(
            bool(market_rules.enforce_price_limit),
            market_rules.price_limit_mode,
            market_rules.limit_up_key,
            market_rules.limit_down_key,
        )
        if market_rules.slippage_price_bounds == "bar_hl":
            self.engine.set_stock_slippage_price_bounds(True)
        # paper 撮合参数(费率/滑点/量限)须在市场配置之后: use_china_market() 会
        # 重建市场配置, 先下发会被冲掉。broker_live 由柜台撮合, 不下发。
        if self.trading_mode != "broker_live":
            apply_paper_execution_params(self.engine, self._paper_execution)
        # 交易日划分与日终结算时刻(按上面下发的引擎时区)
        self.engine.configure_sessions(self.sessions, self.trading_calendar)
        # 实盘日终结算宽限(收盘 + day_close_delay 秒), 运行参数不入存档, 每次下发
        self.engine._set_live_day_close_delay_ns(self.day_close_delay_ns)

        symbols = [inst.symbol for inst in self.instruments]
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
        # replay: 生命周期锚定首个回放事件、按最后事件判定收尾(同回测), 须在
        # engine.run() 之前下发; 真实行情源不设, 生命周期仍按墙钟。
        replay_awaits_close = self._configure_replay_lifecycle(bundle)
        # 收盘宽限钳制(行情网关的可选钩子): 收盘后宽限期内的 tick 计入当日收盘
        # bar。须在网关线程启动、开始推行情之前下发。
        self._configure_session_clamp(bundle)

        if bundle.market_gateway is not None:
            logger.info(
                "Starting %s market gateway",
                self.broker,
                extra=self._runner_log_extra(phase="gateway"),
            )
            self._start_gateway_thread(
                bundle.market_gateway.start, f"{self.broker}-market"
            )
        else:
            self._warn_if_no_market_gateway(bundle)

        if self.trading_mode == "broker_live":
            if bundle.trader_gateway is None:
                raise ValueError(
                    "trading_mode='broker_live' requires a trader gateway configuration"
                )
            logger.info(
                "Connecting+starting %s trader gateway",
                self.broker,
                extra=self._runner_log_extra(phase="gateway"),
            )
            self._connect_and_start_trader(bundle.trader_gateway)

        # 这里不等网关连上: 交易网关就绪由下方 _await_broker_ready 轮询
        # heartbeat() 裁定; 行情网关的 subscribe() 在连上前只记订阅集, 登录/
        # 就绪后自行下发(CTP OnRspUserLogin、klinedata on_ready)。原先固定
        # sleep(2.0) 只让每次 run_live 白等 2 秒。

        # Create Strategy Instances
        strategy_instance, slot_strategy_instances, effective_strategy_id = (
            self._build_strategy_topology()
        )
        # 记录收尾目标: finally 里不能用局部变量 —— 策略创建之前就可能抛,
        # 那时局部名尚未绑定。
        self._stop_target_strategy = strategy_instance
        self._stop_target_slot_strategies = slot_strategy_instances
        # 策略时区与引擎一致(与 run_backtest 相同, 覆盖策略自设的值): 定时器、
        # 生命周期钩子与 naive 时间的本地化都读 strategy.timezone。
        for current_strategy in [strategy_instance, *slot_strategy_instances.values()]:
            current_strategy.timezone = self._session_timezone()
            # 运行信息(self.run_info): 每次会话都写, 不沿用实例上次运行留下的值
            ensure_run_info_untampered(current_strategy)
            current_strategy._framework_run_info = getattr(
                self, "_run_info", EMPTY_RUN_INFO
            )
            # 实盘标记(self.is_live): 早于任何 on_start —— 槽位策略的 on_start 由
            # _dispatch_slot_strategy_start 触发, 那时会话句柄还没挂上, 不能拿句柄
            # 当判据。复位见 _clears_live_mark。
            current_strategy._framework_is_live = True
            # 下单前检查: 每次会话都写(不传为空元组), 早于任何 on_start; 会话结束
            # 时与实盘标记一起复位。
            current_strategy._framework_pre_trade_checks = getattr(
                self, "_pre_trade_checks", ()
            )
        # 状态变量的保存与恢复: 早于任何 on_start(各策略在自己的 on_start 之后恢复);
        # 声明不合法在这里报错, 此时还没有连接行情。摘除见 _clear_live_mark。
        self._attach_state_session(
            {effective_strategy_id: strategy_instance, **slot_strategy_instances}
        )
        # 运行时配置下发放在最前: error_mode 等字段影响 on_start 自身的异常
        # 处理与指标声明(self.I 在 on_start 里调用) —— 主策略的 on_start 由
        # Rust 在 engine.run() 内触发, 槽位由 _dispatch_slot_strategy_start
        # 触发, 两者都在下面。
        self._apply_runtime_config(
            [strategy_instance, *slot_strategy_instances.values()]
        )
        self._configure_strategy_slots(
            strategy_instance, slot_strategy_instances, effective_strategy_id
        )
        self._inject_data_freq(
            [strategy_instance, *slot_strategy_instances.values()], bundle
        )
        self._inject_dual_stream(
            [strategy_instance, *slot_strategy_instances.values()], bundle
        )
        self._attach_indicator_stream(
            [strategy_instance, *slot_strategy_instances.values()]
        )
        # 历史预热: 必须在 _inject_data_freq(下发窗口订阅)之后 —— 否则灌入时
        # 聚合器订阅表为空, 不产出窗口历史; 又必须在任何 on_start 之前 ——
        # 指标回放挂在 _on_start_internal 末尾, 靠这里先把回放序列交给策略。
        # 调用方没给 preload_history 时, 由行情源的 history_provider 自动补
        # (同一条灌入路径, 只是数据来源不同)。
        preload_targets = [strategy_instance, *slot_strategy_instances.values()]
        window_seed = self._resolve_window_seed(preload_targets, bundle, symbols)
        auto_bars = self._resolve_auto_preload(preload_targets, bundle, symbols)
        if auto_bars is None:
            self._apply_preload_history(preload_targets, window_seed=window_seed)
        else:
            self._apply_preload_history(
                preload_targets, preload=auto_bars, auto=True, window_seed=window_seed
            )
        # Broker callbacks + submit/state/cancel overrides are broker_live-only.
        # A non-broker_live run (e.g. paper) uses simulated execution, so must not
        # route submit/reads/cancel to a real trader gateway even if one was built.
        if self.trading_mode == "broker_live" and bundle.trader_gateway is not None:
            strategy_targets = [strategy_instance, *slot_strategy_instances.values()]
            callback_target: Any = (
                _StrategyCallbackFanout(
                    {
                        effective_strategy_id: strategy_instance,
                        **slot_strategy_instances,
                    },
                    effective_strategy_id,
                    resolve_owner=self._resolve_owner_strategy_id,
                    safe_callback=self._safe_strategy_callback,
                )
                if len(strategy_targets) > 1
                else strategy_instance
            )
            self._bind_broker_callbacks(bundle.trader_gateway, callback_target)
            for target in strategy_targets:
                self._install_broker_order_submitter(bundle.trader_gateway, target)
            self._await_broker_ready(bundle.trader_gateway, strategy_targets)

        # slot 子策略的 on_start: Rust 只对主策略调 _on_start_internal, 回测
        # 在 Python 侧显式补(backtest/engine.py:3172-3176), 实盘此前没有 ——
        # slot 的 on_start/subscribe/指标注册全部不触发。放在 duration 处理
        # 之前: on_start 里可能注册 timer, 早于 deadline 设置更符合"启动完成
        # 再计时"。
        self._attach_prestart_account_view(
            [strategy_instance, *slot_strategy_instances.values()]
        )
        self._dispatch_slot_strategy_start(slot_strategy_instances)

        # replay: 等推送线程把行情全部推入 feed 再开跑(见 _await_replay_pushed)。
        # 放在 duration 计时之前: 等待时间不计入 duration。
        self._await_replay_pushed(bundle)

        # Apply duration limit if specified
        if duration:
            logger.info(
                "Live auto-stop enabled: %s",
                duration,
                extra=self._runner_log_extra(phase="live"),
            )
            self._apply_time_limit(strategy_instance, duration)

        # 有界会话: broker 在 metadata 声明预期事件总数时, 事件放完即结束。
        # 键名不含具体 broker 名, 任何有界 live 数据源均可复用(另一个读
        # bundle.metadata 的地方是 _inject_data_freq 的 "freq" 键)。duration 仍作
        # 安全网: 若该总数因故永远达不到(例如数据含引擎会丢弃的事件), 墙钟兜底
        # 避免挂死。
        bounded_total = 0
        if bundle.metadata:
            try:
                bounded_total = int(bundle.metadata.get("bounded_event_total", 0) or 0)
            except (TypeError, ValueError):
                bounded_total = 0
        if bounded_total > 0:
            logger.info(
                "Bounded live session: will stop after %s market events",
                bounded_total,
                extra=self._runner_log_extra(phase="live"),
            )
            self._apply_bounded_event_limit(
                strategy_instance,
                bounded_total,
                list(slot_strategy_instances.values()),
                await_day_close=replay_awaits_close,
            )

        # 外部信号端口: 必须在 engine.run() 之前取。run() 会独占可变借用引擎对象,
        # 之后再取会撞 "Already borrowed"
        # (见 512f74ed:docs/zh/meta/signal-ingestion-rfc.md 4.2.1)。
        # 取到的是 channel sender 的克隆, 与引擎对象解耦, 可安全交给任意线程。
        if self.signal_port_ready is not None:
            self._deliver_signal_port(effective_strategy_id)

        if self.signal_source is not None:
            self._start_signal_source(
                effective_strategy_id,
                [strategy_instance, *slot_strategy_instances.values()],
            )

        # 开盘前自动刷新历史(缺省关闭): 开启时盘前事件无条件派发 —— 刷新不该取决于
        # 策略有没有重写生命周期钩子。未开启时与此前完全相同。
        history_refresher = self._build_history_refresher(bundle, symbols)
        configure_engine_lifecycle_dispatch(
            self.engine,
            [strategy_instance, *slot_strategy_instances.values()],
            force_pre_open=history_refresher is not None,
        )

        logger.info(
            "Running live strategy loop",
            extra=self._runner_log_extra(phase="live"),
        )
        # 收尾摘要的标题要如实反映停止原因: 因错误中止的会话若仍自称
        # "Manual Stop", 看起来就像正常手动停止, 而那条 CRITICAL 往往已被
        # 几十行日志淹没(实测反馈里"任务看着跑完了其实没跑"即此)。
        stop_reason = "Manual Stop"
        # 会话句柄: Strategy.replace_history 靠它确认"在实盘会话里", 并找到共用
        # 历史缓冲的其他策略实例(槽位、指标脚本)。紧贴主循环挂上, finally 里摘掉。
        live_session = LiveSession(
            strategies=[strategy_instance, *slot_strategy_instances.values()],
            allowed_symbols=set(self._subscribed_symbol_set()),
            history_refresh=history_refresher,
        )
        for current_strategy in live_session.strategies:
            current_strategy._framework_live_session = live_session
        # 可编程停止: 必须在 engine.run() 之前下发 —— run() 会独占可变借用引擎
        # 对象, 之后再设会撞 "Already borrowed"(与 signal_port_ready 同一约束)。
        # 任意线程对 StopFlag 调用 set() 后, 引擎在行情等待前检查并正常收尾。
        if self.stop_flag is not None:
            self.engine.set_stop_flag(self.stop_flag)

        try:
            # SIGTERM(平台的"停止"按钮通常就是它)转成 KeyboardInterrupt, 复用
            # 下面这条收尾路径; guard 只包主循环, 收尾期间恢复原 handler。
            with self._termination_signal_guard():
                self.engine.run(strategy_instance, show_progress=show_progress)
        except KeyboardInterrupt:
            logger.info(
                "Stopping live runner by user interrupt, termination signal"
                " or duration limit",
                extra=self._runner_log_extra(phase="live"),
            )
        except Exception as exc:
            # 系统级致命: 实盘 runner 整体因未捕获异常停止, 交易中断, 需人工立即介入。
            stop_reason = "ABORTED ON ERROR"
            logger.critical(
                "Stopping live runner due to error: %s",
                exc,
                exc_info=True,
                extra=self._runner_log_extra(phase="live"),
            )
        except BaseException as exc:
            # Rust 侧 panic 经 pyo3 抛出的 PanicException 继承 BaseException, 上面
            # 的 except Exception 接不住: 不在这里标记的话, 摘要标题仍是
            # "Manual Stop"、也没有 CRITICAL, 崩溃的会话看起来像正常手动停止。
            # 只补标记与日志, 异常照旧向外抛(SystemExit 等不该被吞)。
            stop_reason = "ABORTED ON ERROR"
            logger.critical(
                "Stopping live runner due to fatal error: %r",
                exc,
                exc_info=True,
                extra=self._runner_log_extra(phase="live"),
            )
            raise
        finally:
            # 策略收尾排最前: on_stop 里的撤单/平仓需要 broker 通道仍然活着,
            # 而摘要排最后才能反映 on_stop 落盘后的最终状态。
            self._dispatch_strategy_stop()
            for current_strategy in live_session.strategies:
                current_strategy._framework_live_session = None
                # replace_history 的"已入账到哪"只属于这次会话: 同一个实例之后再
                # 跑回测或另一段会话时, 不能因此跳过时间戳更早的 bar。
                current_strategy.__dict__.pop("_replaced_history_tails", None)
            self._stop_signal_source()
            self._stop_broker_dispatcher()
            # 主循环已退出: 摘掉日历修正回调(它持有 runner 的绑定方法), 下次会话
            # 重新开启钳制时再注册。
            self.engine.clear_calendar_override_callback()
            self._print_summary(stop_reason)

    @contextmanager
    def _termination_signal_guard(self) -> Iterator[None]:
        """会话主循环期间接住 SIGTERM, 转成 ``KeyboardInterrupt`` 走正常收尾.

        补的是"任务手动停止不触发 ``on_stop``"这条反馈的最后一段: ``run()``
        的 ``finally`` 覆盖正常结束 / ``KeyboardInterrupt`` / 异常中止三条路径,
        但平台若用 ``terminate()`` 停任务, 进程直接死在默认 SIGTERM 处理里,
        ``finally`` 根本不执行 —— ``on_stop`` 里的撤单/平仓全部落空。

        handler 只抛 ``KeyboardInterrupt``, 不在信号处理器里跑收尾逻辑: 撤单、
        平仓、打摘要都要在正常栈上跑, 而 ``run()`` 已经有一条被 ``duration``
        与 Ctrl+C 验证过的 ``KeyboardInterrupt`` 收尾路径(见
        ``_apply_time_limit``), 复用它比新开一条停止机制可靠。

        **只包主循环那一句**, 收尾阶段刻意恢复原 handler: 收尾期间再来一个
        SIGTERM 就按原行为(通常是直接终止)处理, 对齐"再按一次强制退出"的惯例,
        否则第二个信号会把 ``on_stop`` 的撤单打断在半路。

        **退出必须原样恢复**: ``run_live`` 可能被嵌进宿主进程(平台的任务进程里
        不止我们一个组件), 留着不还就是污染全局状态。

        两处已知覆盖不到的情况, 都不是本函数能解决的:

        - ``kill -9``(SIGKILL)与 Windows ``TerminateProcess``: 进程不经用户态
          代码即被回收, 任何框架都无解, 需要平台改成优雅停止。Windows 上
          ``signal.signal(SIGTERM, ...)`` 允许注册但实际不会被 ``TerminateProcess``
          递送, 因此那边这层是"装上了但用不上"。
        - 非主线程: ``signal.signal`` 只能在主线程调用, 平台把 ``run_live`` 跑在
          线程池里时装不上。此时**只告警并放行** —— 收不到 SIGTERM 收尾远好过
          让任务根本起不来。

        非主线程且调用方传了 ``stop_flag`` 时直接跳过, 不注册也不告警: 宿主已有
        停止入口, 注册必然失败, 那条告警只是每个会话一条的噪声。主线程不跳过,
        ``StopFlag`` 与 ``terminate()`` 两个入口并存。
        """
        if (
            getattr(self, "stop_flag", None) is not None
            and threading.current_thread() is not threading.main_thread()
        ):
            yield
            return

        def _on_terminate(signum: int, frame: Any) -> None:
            raise KeyboardInterrupt(f"received signal {signum} (SIGTERM)")

        installed = False
        previous: Any = None
        try:
            previous = signal.signal(signal.SIGTERM, _on_terminate)
            installed = True
        except (ValueError, OSError, AttributeError) as exc:
            # ValueError: 非主线程; OSError/AttributeError: 平台不支持该信号。
            logger.warning(
                "无法注册 SIGTERM handler (%s): 平台若用 terminate() 停任务,"
                " on_stop 不会触发。run_live 跑在非主线程时属预期",
                exc,
                extra=self._runner_log_extra(phase="live"),
            )
        try:
            yield
        finally:
            if installed:
                try:
                    signal.signal(signal.SIGTERM, previous)
                except (ValueError, OSError):
                    logger.debug(
                        "恢复原 SIGTERM handler 失败",
                        exc_info=True,
                        extra=self._runner_log_extra(phase="live"),
                    )

    def _build_strategy_instance(self, strategy_input: Any) -> Strategy:
        resolved_strategy_input = resolve_strategy_input(
            strategy=cast(
                Optional[Union[type[Strategy], Strategy, Callable[[Any, Bar], None]]],
                strategy_input,
            ),
            strategy_source=getattr(self, "strategy_source", None),
            strategy_loader=getattr(self, "strategy_loader", None),
            strategy_loader_options=getattr(self, "strategy_loader_options", None),
        )
        if isinstance(resolved_strategy_input, type) and issubclass(
            resolved_strategy_input, Strategy
        ):
            return cast(Strategy, resolved_strategy_input())
        if isinstance(resolved_strategy_input, Strategy):
            return resolved_strategy_input
        if callable(resolved_strategy_input):
            from akquant.backtest import FunctionalStrategy

            return FunctionalStrategy(
                initialize=getattr(self, "initialize", None),
                on_bar=cast(Callable[[Any, Bar], None], resolved_strategy_input),
                on_start=getattr(self, "on_start", None),
                on_stop=getattr(self, "on_stop", None),
                on_tick=getattr(self, "on_tick", None),
                on_order=getattr(self, "on_order", None),
                on_trade=getattr(self, "on_trade", None),
                on_reject=getattr(self, "on_reject", None),
                on_before_trading=getattr(self, "on_before_trading", None),
                on_after_trading=getattr(self, "on_after_trading", None),
                on_cross_section=getattr(self, "on_cross_section", None),
                on_portfolio_update=getattr(self, "on_portfolio_update", None),
                on_error=getattr(self, "on_error", None),
                on_timer=getattr(self, "on_timer", None),
                on_bars=getattr(self, "on_bars", None),
                context=getattr(self, "context", {}),
                run_info=getattr(self, "_run_info", EMPTY_RUN_INFO),
                # initialize 在构造函数里执行: 让它读到的 ctx.is_live 已是 True
                _is_live=True,
            )
        raise TypeError("strategy must be Strategy type/instance or callable")

    def _wrap_callback(self, target: Any, name: str, wrapper: Any) -> None:
        """把 ``target`` 实例上的回调 ``name`` 换成 ``wrapper``, 并登记原状.

        会话期间装到策略实例上的包装(到点停下、数满停下、回调后冲刷指标快照、
        信号源的拒单钩子)只属于这一次会话, 一律经这里装, 由
        ``_restore_wrapped_callbacks`` 在会话结束时按相反顺序摘掉。留在实例上的话,
        同一个实例再交给 ``run_live`` 会被上次的计数器或时限立刻中断, 交给
        ``run_backtest`` 则直接抛 ``KeyboardInterrupt``。

        登记的是"实例自己的 ``__dict__`` 里原先有没有这个名字、值是什么": 没有就
        在还原时删掉(回调重新解析到策略类的方法), 有就放回原值(用户自己挂在实例上
        的回调不受影响)。按 ``__dict__`` 取登记表: 允许绕过 ``__init__`` 的调用方。
        """
        state = vars(target)
        records = self.__dict__.setdefault("_wrapped_callbacks", [])
        records.append((target, name, name in state, state.get(name)))
        setattr(target, name, wrapper)

    def _restore_wrapped_callbacks(self) -> None:
        """摘掉本次会话装到各策略实例上的回调包装(见 ``_wrap_callback``).

        排在 ``on_stop`` 之后(同 ``_clear_live_mark``); 会话起不来时同样执行。
        """
        records = self.__dict__.pop("_wrapped_callbacks", None) or []
        for target, name, had, previous in reversed(records):
            state = vars(target)
            if had:
                state[name] = previous
            else:
                state.pop(name, None)

    def _clear_live_mark(self) -> None:
        """会话结束(含起不来): 主策略与各槽位策略的 ``is_live`` 恢复为 ``False``.

        排在 ``on_stop`` 之后(``on_stop`` 在 ``run`` 自己的 ``finally`` 里派发), 所以
        ``on_stop`` 里读到的仍是 ``True``。按 getattr 取: 允许绕过 ``__init__`` 的
        调用方。
        """
        targets = [
            getattr(self, "_stop_target_strategy", None),
            *(getattr(self, "_stop_target_slot_strategies", None) or {}).values(),
        ]
        for target in targets:
            if target is not None:
                target._framework_is_live = False
                # 本次会话的下单前检查不留在实例上(同一实例之后可能交给别的入口)
                target._framework_pre_trade_checks = ()
                # 状态存储的绑定同样只属于这次会话
                target.__dict__.pop(STATE_SESSION_ATTR, None)
        self._state_session = None

    def _attach_state_session(self, targets: Dict[str, Strategy]) -> None:
        """传了 ``state_store`` 时, 把本次会话的状态协调者挂到各策略实例上.

        :raises ValueError: 某个策略的 ``state_variables`` 声明不合法
        """
        self._state_session = None
        store = getattr(self, "_state_store", None)
        if store is None:
            return
        session = LiveStateSession(store, targets)
        if not session.has_declarations:
            logger.warning(
                "run_live 传了 state_store, 但没有策略声明 state_variables: 本次会话"
                '不会保存任何状态。请在策略类上声明, 如 state_variables = ("phase",)',
                extra=self._runner_log_extra(phase="live"),
            )
            return
        self._state_session = session
        for target in targets.values():
            target.__dict__[STATE_SESSION_ATTR] = session

    def _build_strategy_topology(self) -> tuple[Strategy, Dict[str, Strategy], str]:
        strategy_instance = self._build_strategy_instance(self.strategy_cls)
        # run_live 门面只能对已传入的类对账; strategy_source 加载出的类要在这里
        # 补一次, 否则类定义行的 id= 被静默忽略。
        declared_id = reconcile_strategy_id(
            strategy_instance, getattr(self, "_explicit_strategy_id", None)
        )
        if declared_id and declared_id != self.strategy_id:
            if declared_id in self.strategies_by_slot:
                raise ValueError(
                    f"策略类定义行的 id={declared_id!r} 与已有 slot key 重复; "
                    "请改用其他 id"
                )
            self.strategy_id = declared_id
        slot_strategy_instances: Dict[str, Strategy] = {}
        for slot_key, slot_input in self.strategies_by_slot.items():
            slot_key_str = str(slot_key).strip()
            if not slot_key_str:
                raise ValueError("strategy slot id cannot be empty")
            slot_strategy_instances[slot_key_str] = self._build_strategy_instance(
                slot_input
            )
        return strategy_instance, slot_strategy_instances, self.strategy_id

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

    def _attach_prestart_account_view(self, strategies: List[Strategy]) -> None:
        """把开跑前的账户视图挂到各策略上, 供 on_start 读账户.

        主策略的 on_start 由 Rust 在 ``engine.run()`` 内触发, 槽位的由
        ``_dispatch_slot_strategy_start`` 触发, 都早于第一个行情事件, 策略上还
        没有引擎上下文。这里按引擎此刻的资金生成只读视图; 经柜台交易的会话读数
        走柜台, 不用它。单测里的替身引擎没有该方法时跳过。
        """
        view = self.engine.prestart_context()
        for strategy in strategies:
            strategy._framework_prestart_ctx = view

    def _dispatch_slot_strategy_start(
        self, slot_strategies: Dict[str, Strategy]
    ) -> None:
        """触发 slot 子策略的 on_start.

        主策略**刻意不在这里调**: 它的 `on_start` 由 Rust 在 `engine.run()`
        内触发(`src/engine/python.rs:1167`)。若在 Python 侧提前调, `on_start`
        里的 `subscribe()` / timer 注册会挪到 `_apply_time_limit` 之前发生,
        改变现有实盘时序(Rust 那次因 `_start_initialized` 幂等不会重复执行,
        但顺序变了)。slot 没有这个约束 —— 它此前一次都不触发。

        异常**不吞**: 启动期失败应当让会话起不来, 与收尾期(见
        `_dispatch_strategy_stop`)吞异常的取舍相反。对齐回测
        `backtest/engine.py:3172-3176` 同样不包 try/except 的写法。
        """
        for slot_strategy in slot_strategies.values():
            if hasattr(slot_strategy, "_on_start_internal"):
                slot_strategy._on_start_internal()
            elif hasattr(slot_strategy, "on_start"):
                slot_strategy.on_start()

    def _dispatch_strategy_stop(self) -> None:
        """会话收尾: 触发主策略与 slot 子策略的 on_stop(异常隔离).

        与回测(`backtest/engine.py:4757`)的差异有两处, 都是刻意的:

        1. 走 `_on_stop_live_internal` 而非 `_on_stop_internal` —— 后者串了
           三个回测语义的数据覆盖校验, 实盘会误报, 且其中
           `_check_incremental_hl_bar_coverage` 会抛异常打断收尾。
        2. **不重抛** `StrategyConfigurationError` —— 会抛它的那三个校验根本
           不在实盘收尾路径里; 而实盘的 `finally` 抛出会盖掉 `try` 里真正的
           停止原因, 包括标记 `ABORTED ON ERROR` 的 CRITICAL, 使"任务看着
           跑完了其实没跑"重现。一律吞成 ERROR。

        主策略与每个 slot 各自独立 try/except: 一个 slot 的 on_stop 抛错不能
        阻止其余 slot 收尾。
        """
        targets: List[tuple[str, Strategy]] = []
        main_strategy = getattr(self, "_stop_target_strategy", None)
        if main_strategy is not None:
            targets.append(("on_stop", main_strategy))
        for slot_strategy in getattr(self, "_stop_target_slot_strategies", {}).values():
            targets.append(("slot on_stop", slot_strategy))

        for label, target in targets:
            try:
                if hasattr(target, "_on_stop_live_internal"):
                    target._on_stop_live_internal()
                elif hasattr(target, "on_stop"):
                    target.on_stop()
            except Exception as exc:  # noqa: BLE001 — 收尾失败不改变会话结果
                logger.error(
                    "Error in %s: %s",
                    label,
                    exc,
                    exc_info=True,
                    extra=self._runner_log_extra(phase="strategy"),
                )
        # on_stop 之后保存一次状态变量: on_stop 里改的值也落盘。没完成恢复的槽位
        # (会话没起来)不保存, 见 LiveStateSession.save。
        state_session = getattr(self, "_state_session", None)
        if state_session is not None:
            state_session.save()

    def _configure_strategy_slots(
        self,
        strategy_instance: Strategy,
        slot_strategy_instances: Dict[str, Strategy],
        effective_strategy_id: str,
    ) -> None:
        configured_slot_ids = [effective_strategy_id]
        for slot_id in slot_strategy_instances.keys():
            if slot_id not in configured_slot_ids:
                configured_slot_ids.append(slot_id)

        setattr(strategy_instance, "_owner_strategy_id", effective_strategy_id)
        for slot_id, slot_strategy in slot_strategy_instances.items():
            setattr(slot_strategy, "_owner_strategy_id", slot_id)

        default_ready = getattr(self, "trading_mode", "paper") != "broker_live"
        for target in [strategy_instance, *slot_strategy_instances.values()]:
            setattr(target, "broker_ready", default_ready)
            # paper 由引擎撮合: 与回测一样把引擎交给策略, place_bracket / place_oco
            # 因此登记为引擎计划(子单带角色、只减仓、OCO 由引擎联动)。柜台路径
            # 的订单在柜台, 仍走策略侧的本地联动。
            # 同一个实例此前跑过回测或 paper 时带着旧引擎: 柜台模式下清掉, 否则
            # 分组会登记到已经结束的引擎上, 柜台侧的子单不激活、同伴不撤。
            if default_ready:
                setattr(target, "_engine", getattr(self, "engine", None))
            else:
                setattr(target, "_engine", None)
                setattr(target, "_use_engine_oco", False)
                setattr(target, "_use_engine_bracket", False)
            # 标记实盘: 让 Strategy.subscribe() 能告知用户它在实盘不生效
            # (实盘订阅集来自 run_live(instruments=...))。
            mark_live = getattr(target, "_set_live_market_data_owner", None)
            if callable(mark_live):
                mark_live()
            # replace_history 重建指标要用到直接传实例声明的指标的初始状态:
            # __init__ 里的声明此刻还没被推进过, 在这里留副本(on_start 里的声明
            # 由 Strategy.I 自己留)。
            capture_pristine_indicators(target)
            # replay: on_bars 按时间片边界派发(见 bar_batch._is_live)
            setattr(target, "_live_replay_market", self._is_replay_market())
            # 无条件置空 _symbol_whitelist(而非只在它已是 None 时跳过): 与
            # run_from_checkpoint 对 _symbol_whitelist / _strategy_fill_policy_map
            # 等字段的处理同一类问题(见该函数与 commit ac277ae 的同名注释)——
            # `strategy_cls` 允许直接传一个已构造好的 Strategy 实例(见
            # `_build_strategy_instance`), 该实例若来自 `load_checkpoint()`
            # 恢复(pickle 整体恢复 `__dict__`), 会带着上一段回测遗留的非 None
            # `_symbol_whitelist`。`Strategy.subscribe()` 对白名单的校验不区分
            # 回测/实盘(见该方法文档"实盘不做白名单校验", 但代码本身没有按
            # `_live_market_data_owner` 分支跳过这段检查), 残留的白名单会让
            # `on_start`/`initialize` 里的正常 `subscribe()` 被上一次回测的
            # 白名单误拦, 是与已修三个 Critical 同一类"pickle 残留污染新会话"
            # 的问题。实盘本就不设白名单, 无条件清空是安全的。
            setattr(target, "_symbol_whitelist", None)

        strategy_targets = [strategy_instance, *slot_strategy_instances.values()]
        self._install_subscription_forwarder(strategy_targets)
        # getattr 兜底与同方法内 trading_mode 一致: 允许绕过 __init__ 的调用方。
        market_rules = getattr(self, "_market_rules", None) or MarketRulesConfig()
        market_rule_resolver = MarketRulesResolver(market_rules)
        instrument_snapshots = _instruments_to_snapshots(
            getattr(self, "instruments", None) or [],
            market_rules=market_rules,
            broker_profile=getattr(self, "_broker_profile", None),
            timezone=self._session_timezone(),
        )
        for target in strategy_targets:
            target._set_instrument_snapshots(instrument_snapshots)
            # 当日交易状态(停牌等)按行情时间动态解析, 实盘预检读取该解析器
            target._market_rules_resolver = market_rule_resolver
            target._market_rules_config = market_rules
        if self.context:
            for target in strategy_targets:
                if hasattr(target, "_context"):
                    continue
                reject_context_keys_shadowing_internals(target, self.context)
                for key, value in self.context.items():
                    setattr(target, key, value)
            # context 注入之后再写一次运行信息: 无论 context 里放了什么键, 策略
            # 读到的都是调用方传入的那一份。
            for target in strategy_targets:
                ensure_run_info_untampered(target)
                target._framework_run_info = getattr(self, "_run_info", EMPTY_RUN_INFO)
                # 同理再写一次下单前检查: context 里的键换不掉、关不掉它
                target._framework_pre_trade_checks = getattr(
                    self, "_pre_trade_checks", ()
                )

        cast(Any, self.engine).set_strategy_slots(configured_slot_ids)
        cast(Any, self.engine).set_default_strategy_id(effective_strategy_id)
        for slot_index, slot_id in enumerate(configured_slot_ids):
            assigned = (
                strategy_instance
                if slot_id == effective_strategy_id
                else slot_strategy_instances[slot_id]
            )
            cast(Any, self.engine).set_strategy_for_slot(slot_index, assigned)
        self._apply_strategy_risk_controls(configured_slot_ids)

    def _warn_if_no_market_gateway(self, bundle: Any) -> None:
        """trader-only broker 无行情网关时告警.

        ``broker='middleware'`` 这类只有交易通道的 broker 会让
        ``market_gateway`` 为 ``None``: ``on_bar``/``on_tick`` 永不触发,
        ``current_tick`` 恒为 ``None``。这是**预期行为**(见 ``run_live``
        docstring), 但启动阶段此前完全静默, 用户只看到"策略没反应", 无从判断
        是配置错了还是本就没有行情。

        已显式配 ``market_broker`` 却仍没有行情网关时不告警: 那说明所配的行情
        broker 自己没给出网关, 属于配置错误, 该由 factory/该 broker 报, 这里
        再劝一句"去配 market_broker"只会误导。
        """
        if getattr(bundle, "market_gateway", None) is not None:
            return
        if str(getattr(self, "market_broker", "") or "").strip():
            logger.warning(
                "broker '%s' 未提供行情网关: on_bar/on_tick 不会触发, "
                "current_tick 恒为 None",
                self.broker,
                extra=self._runner_log_extra(phase="gateway"),
            )
            return
        logger.warning(
            "broker '%s' 只提供交易通道(无行情网关): on_bar/on_tick 不会触发, "
            "current_tick 恒为 None。若策略依赖行情, 用 "
            "run_live(market_broker='<行情源>', trader_broker='%s') "
            "把行情与交易分开指定",
            self.broker,
            self.broker,
            extra=self._runner_log_extra(phase="gateway"),
        )

    def _apply_runtime_config(self, targets: list[Strategy]) -> None:
        """把入口传入的 ``strategy_runtime_config`` 下发到主策略与各槽位策略.

        与回测的 ``run_backtest`` 对称(``backtest/engine.py`` 里同一个
        ``apply_strategy_runtime_config``), 冲突检测与告警去重因此两侧一致。
        入口没传就整个跳过 —— 策略自设的 ``self.runtime_config`` 保持不动。

        **必须早于任何 ``on_start``**: ``runtime_config`` 的 ``error_mode`` /
        ``re_raise_on_error`` 决定 ``on_start`` 自身出错时的行为, 而策略的指标
        声明(``self.I``)正在 ``on_start`` 里。主策略的 ``on_start`` 由 Rust 在
        ``engine.run()`` 内触发, 槽位策略的由 ``_dispatch_slot_strategy_start``
        触发, 本方法在两者之前调用。

        :param targets: 主策略与各槽位策略实例
        """
        if self.strategy_runtime_config is None:
            return
        for target in targets:
            if not isinstance(target, Strategy):
                continue
            apply_strategy_runtime_config(
                target,
                self.strategy_runtime_config,
                self.runtime_config_override,
                logger,
            )

    def _inject_data_freq(self, targets: list[Strategy], bundle: Any) -> None:
        """把行情网关声明的数据周期注入 ``self.freq``(只读属性).

        周期从 ``GatewayBundle.metadata['freq']`` 取, 由各 broker 的 builder 回填
        (klinedata 把自己的 ``period="M1"`` 转成回测侧口径 ``"1min"``)。表示统一用
        回测侧写法, 策略代码因此无需按 broker 写兼容分支 —— 这是把转换放在网关侧
        而非策略侧的理由。

        **没有声明就保持 ``None``**: CTP 等只有逐笔源的网关、trader-only broker
        (无行情通道)都属于这种情形。此处刻意不做任何推断或兜底默认值——错误的
        周期比未知的周期更危险(按周期折年化会静默错一个数量级)。

        :param targets: 主策略与各槽位策略实例
        :param bundle: 已构建的 ``GatewayBundle``
        """
        metadata = getattr(bundle, "metadata", None)
        freq = None
        if metadata:
            raw = metadata.get("freq")
            if raw is not None:
                freq = str(raw).strip() or None
        for target in targets:
            setattr(target, "_framework_freq", freq)
        if freq is None:
            logger.debug(
                "行情网关未声明数据周期: self.freq 为 None",
                extra=self._runner_log_extra(phase="gateway"),
            )
        else:
            logger.info(
                "数据周期: self.freq = %r",
                freq,
                extra=self._runner_log_extra(phase="gateway"),
            )
        engine = getattr(self, "engine", None)
        if engine is None:
            # 装配顺序保护: 窗口订阅必须在 engine.run() 之前下发到引擎; 若 runner 尚未
            # 建引擎(如仅注入 freq 的单元测试路径), 无订阅时静默跳过, 有订阅则报错
            # 而非静默丢掉用户的 subscribe_bars。
            if any(getattr(t, "_window_subscriptions", None) for t in targets):
                raise RuntimeError(
                    "LiveRunner 尚未创建 engine, 无法下发 subscribe_bars 订阅: "
                    "_inject_data_freq 必须在引擎构建之后调用"
                )
            return
        configure_engine_window_subscriptions(engine, targets, freq, logger)

    def _inject_dual_stream(self, targets: list[Strategy], bundle: Any) -> None:
        """把行情网关声明的 tick/bar 双流注入策略(``_framework_dual_stream``).

        取 ``GatewayBundle.metadata['dual_stream']``: ``True`` 表示全部标的都同时
        推 tick 与基础 bar, 标的集合表示只有这些标的。双流标的上未开 intrabar 的
        基础周期指标只由 bar 推进; 不注入则 tick 与 bar 各推进一次, 值静默算错。

        **没有声明按"无双流"处理**(tick 照旧推进基础指标), 与升级前行为一致——
        第三方网关若推双流, 需在 builder 的 metadata 里声明。

        :param targets: 主策略与各槽位策略实例
        :param bundle: 已构建的 ``GatewayBundle``
        """
        metadata = getattr(bundle, "metadata", None) or {}
        dual_stream = normalize_dual_stream_declaration(metadata.get("dual_stream"))
        tick_bar_resolver = getattr(self, "_tick_bar_resolver", None)
        # 供日历修正回调(_on_calendar_overrides)同步更新各策略的解析器。
        self._session_clamp_targets = list(targets)
        for target in targets:
            setattr(target, "_framework_dual_stream", dual_stream)
            setattr(target, "_framework_tick_bar_resolver", tick_bar_resolver)
            # 实例若先跑过 simulate_ticks 回测, 标记须复位: 实盘的 tick 都是真实的。
            setattr(target, "_framework_simulated_ticks", False)
        if dual_stream:
            logger.info(
                "tick/bar 双流(%s): 基础周期指标只由 bar 推进",
                "全部标的" if dual_stream is True else ", ".join(sorted(dual_stream)),
                extra=self._runner_log_extra(phase="gateway"),
            )

    def _install_subscription_forwarder(self, targets: list[Strategy]) -> None:
        """给各策略装上 subscribe() → 行情网关的运行期转发器.

        没有行情网关时(如 ``broker='middleware'`` 的 ``market_gateway=None``)不装,
        ``Strategy.subscribe()`` 便退回告警——那类 broker 确实无处可下发。

        下发的是 ``instruments ∪ 全部 slot 的 _subscriptions`` 的**并集**:
        网关的 ``subscribe()`` 是整集替换语义, 只发增量会静默退订其余标的。
        """
        market_gateway = getattr(self, "_market_gateway", None)
        if market_gateway is None:
            return
        subscribe = getattr(market_gateway, "subscribe", None)
        if not callable(subscribe):
            return

        def _forward() -> None:
            symbols: list[str] = []
            for instrument in getattr(self, "instruments", None) or []:
                symbol = str(getattr(instrument, "symbol", "") or "").strip()
                if symbol and symbol not in symbols:
                    symbols.append(symbol)
            for target in targets:
                for symbol in getattr(target, "_subscriptions", None) or []:
                    symbol = str(symbol).strip()
                    if symbol and symbol not in symbols:
                        symbols.append(symbol)
            if not symbols:
                return
            try:
                subscribe(symbols)
            except Exception:  # noqa: BLE001 订阅失败不该打断策略回调
                logger.exception(
                    "forwarding subscribe(%s) to %s market gateway failed",
                    symbols,
                    self.broker,
                    extra=self._runner_log_extra(phase="gateway"),
                )

        for target in targets:
            setattr(target, "_live_subscription_forwarder", _forward)

    def _attach_indicator_stream(self, targets: list[Strategy]) -> None:
        """Attach an indicator sink to strategies and flush snapshots per cycle.

        Mirrors the backtest indicator recorder attachment. Uses the injected
        ``indicator_recorder`` when provided, else a non-accumulating
        :class:`StreamingIndicatorSink` when ``on_event`` is set. When neither is
        configured, live runs record no indicators (unchanged legacy behavior).
        """
        # 先统一复位用户消息与指标出口, 再决定是否重装: 同一个策略实例可以被再次
        # 交给 run_live, 本次没有流消费者时若不清掉上一次会话装上的 emitter /
        # recorder, notify 与 record_indicator 会继续发进旧会话的回调(在 live_server
        # 里表现为消息挂到旧 run 下, 或写已关闭的队列时抛错——emitter 的异常是往外
        # 冒的)。没有出口就是静默 no-op, 所以清理必须早于下面的提前返回。
        for target in targets:
            setattr(target, "_notify_emitter", None)
            setattr(target, "_indicator_recorder", None)
        recorder: IndicatorSink | None = self._indicator_recorder_override
        if recorder is None and self._stream_on_event is not None:
            recorder = StreamingIndicatorSink(
                self._stream_on_event,
                run_id=str(self.strategy_id),
            )
        if recorder is None:
            return
        # 用户消息出口: 录制器自带 emit_user_event 就用它的 (可选能力, 与
        # declare/record_drawing 一样按 getattr 探测); 否则用独立 sink, 它自带
        # 一个 seq 计数器, 不与上面的 recorder 共享。
        emit_user_event = getattr(recorder, "emit_user_event", None)
        user_emitter: Optional[NotifyEmitter] = (
            emit_user_event if callable(emit_user_event) else None
        )
        if user_emitter is None and self._stream_on_event is not None:
            user_emitter = UserMessageStreamSink(
                self._stream_on_event, run_id=str(self.strategy_id)
            ).emit
        for target in targets:
            setattr(target, "_indicator_recorder", recorder)
            setattr(target, "_notify_emitter", user_emitter)
        # 补登挂载前(__init__ 里)的 plot=True 声明; owner 已由
        # _configure_strategy_slots 在本步之前设好。
        for target in targets:
            declare_plotted_indicators(target, recorder)
        flush = getattr(recorder, "flush_stream_snapshot", None)
        if not callable(flush):
            return
        for target in targets:
            self._wrap_callback_with_flush(target, "on_bar", flush)
            if hasattr(target, "on_tick"):
                self._wrap_callback_with_flush(target, "on_tick", flush)

    def _wrap_callback_with_flush(
        self, strategy: Strategy, method_name: str, flush: Callable[[], None]
    ) -> None:
        """Wrap a strategy callback so the indicator snapshot flushes after it."""
        original = getattr(strategy, method_name, None)
        if not callable(original):
            return

        def wrapped(event: Any, _original: Any = original) -> None:
            _original(event)
            flush()

        self._wrap_callback(strategy, method_name, wrapped)

    def _normalize_strategy_float_map(
        self, values: Optional[Dict[str, float]]
    ) -> Dict[str, float]:
        return normalize_strategy_float_map(values)

    def _normalize_strategy_int_map(
        self, values: Optional[Dict[str, int]]
    ) -> Dict[str, int]:
        return normalize_strategy_int_map(values)

    def _normalize_strategy_bool_map(
        self, values: Optional[Dict[str, bool]]
    ) -> Dict[str, bool]:
        return normalize_strategy_bool_map(values)

    def _validate_strategy_map_keys(
        self, values: Dict[str, Any], configured_slot_ids: List[str], field_name: str
    ) -> None:
        validate_strategy_map_keys(values, configured_slot_ids, field_name)

    def _apply_strategy_risk_controls(self, configured_slot_ids: List[str]) -> None:
        strategy_max_order_value = cast(
            Dict[str, float], getattr(self, "strategy_max_order_value", {})
        )
        strategy_max_order_size = cast(
            Dict[str, float], getattr(self, "strategy_max_order_size", {})
        )
        strategy_max_position_size = cast(
            Dict[str, float], getattr(self, "strategy_max_position_size", {})
        )
        strategy_max_daily_loss = cast(
            Dict[str, float], getattr(self, "strategy_max_daily_loss", {})
        )
        strategy_max_drawdown = cast(
            Dict[str, float], getattr(self, "strategy_max_drawdown", {})
        )
        strategy_reduce_only_after_risk = cast(
            Dict[str, bool], getattr(self, "strategy_reduce_only_after_risk", {})
        )
        strategy_risk_cooldown_bars = cast(
            Dict[str, int], getattr(self, "strategy_risk_cooldown_bars", {})
        )
        strategy_priority = cast(Dict[str, int], getattr(self, "strategy_priority", {}))
        strategy_risk_budget = cast(
            Dict[str, float], getattr(self, "strategy_risk_budget", {})
        )
        portfolio_risk_budget = cast(
            Optional[float], getattr(self, "portfolio_risk_budget", None)
        )
        risk_budget_mode = str(getattr(self, "risk_budget_mode", "order_notional"))
        risk_budget_reset_daily = bool(getattr(self, "risk_budget_reset_daily", False))

        self._validate_strategy_map_keys(
            strategy_max_order_value,
            configured_slot_ids,
            "strategy_max_order_value",
        )
        self._validate_strategy_map_keys(
            strategy_max_order_size,
            configured_slot_ids,
            "strategy_max_order_size",
        )
        self._validate_strategy_map_keys(
            strategy_max_position_size,
            configured_slot_ids,
            "strategy_max_position_size",
        )
        self._validate_strategy_map_keys(
            strategy_max_daily_loss,
            configured_slot_ids,
            "strategy_max_daily_loss",
        )
        self._validate_strategy_map_keys(
            strategy_max_drawdown,
            configured_slot_ids,
            "strategy_max_drawdown",
        )
        self._validate_strategy_map_keys(
            strategy_reduce_only_after_risk,
            configured_slot_ids,
            "strategy_reduce_only_after_risk",
        )
        self._validate_strategy_map_keys(
            strategy_risk_cooldown_bars,
            configured_slot_ids,
            "strategy_risk_cooldown_bars",
        )
        self._validate_strategy_map_keys(
            strategy_priority,
            configured_slot_ids,
            "strategy_priority",
        )
        self._validate_strategy_map_keys(
            strategy_risk_budget,
            configured_slot_ids,
            "strategy_risk_budget",
        )

        if strategy_max_order_value:
            cast(Any, self.engine).set_strategy_max_order_value_limits(
                strategy_max_order_value
            )
        if strategy_max_order_size:
            cast(Any, self.engine).set_strategy_max_order_size_limits(
                strategy_max_order_size
            )
        if strategy_max_position_size:
            cast(Any, self.engine).set_strategy_max_position_size_limits(
                strategy_max_position_size
            )
        if strategy_max_daily_loss:
            cast(Any, self.engine).set_strategy_max_daily_loss_limits(
                strategy_max_daily_loss
            )
        if strategy_max_drawdown:
            cast(Any, self.engine).set_strategy_max_drawdown_limits(
                strategy_max_drawdown
            )
        if strategy_reduce_only_after_risk:
            cast(Any, self.engine).set_strategy_reduce_only_after_risk(
                strategy_reduce_only_after_risk
            )
        if strategy_risk_cooldown_bars:
            cast(Any, self.engine).set_strategy_risk_cooldown_bars(
                strategy_risk_cooldown_bars
            )
        if strategy_priority:
            cast(Any, self.engine).set_strategy_priorities(strategy_priority)
        if strategy_risk_budget:
            cast(Any, self.engine).set_strategy_risk_budget_limits(strategy_risk_budget)
        cast(Any, self.engine).set_portfolio_risk_budget_limit(portfolio_risk_budget)
        if risk_budget_mode not in {"order_notional", "trade_notional"}:
            raise ValueError(
                "risk_budget_mode must be 'order_notional' or 'trade_notional'"
            )
        cast(Any, self.engine).set_risk_budget_mode(risk_budget_mode)
        cast(Any, self.engine).set_risk_budget_reset_daily(risk_budget_reset_daily)

    @staticmethod
    def _resolve_broker_label(
        broker: Optional[str],
        market_broker: Optional[str],
        trader_broker: Optional[str],
    ) -> str:
        """校验接口来源已写明, 返回 ``self.broker`` 用的名字.

        ``broker`` 没有默认值: 要么传它, 要么成对传 ``market_broker`` /
        ``trader_broker``。成对指定时 ``broker`` 不参与构建(见
        ``create_gateway_bundle``), 但 ``self.broker`` 仍要有值——它是
        ``client_order_id`` 前缀的一部分(见 ``_broker_name_for_cid``), 所以取
        交易侧的名字: 委托是发给它的, 且不引入额外字符。只传了一侧的情形留给
        ``create_gateway_bundle`` 报错, 那里的提示更具体。
        """
        for value in (broker, trader_broker, market_broker):
            name = str(value or "").strip()
            if name:
                return name
        available = ", ".join(sorted(list_registered_brokers()))
        raise ValueError(
            "run_live 需要指定 broker（或同时指定 market_broker 与 "
            f"trader_broker），可用的 broker: {available}"
        )

    def _warn_non_china_timezone(self) -> None:
        """真实行情源配了非中国时区时告警一次(replay 回放的数据可来自任意市场)."""
        market_key = str(
            getattr(self, "market_broker", None) or getattr(self, "broker", "") or ""
        )
        if market_key.strip().lower() == "replay":
            return
        timezone = self._session_timezone()
        if timezone in _CHINA_TIMEZONES:
            return
        logger.warning(
            "实盘行情源按中国交易所时间切交易日，timezone=%s 会让交易日、日终结算与 "
            "Day 单过期按该时区划分；接中国市场请保持默认 Asia/Shanghai",
            timezone,
            extra=self._runner_log_extra(phase="live"),
        )

    def _session_timezone(self) -> str:
        """会话时区(``run_live(timezone=)``); 未经构造器的实例取默认值."""
        return str(getattr(self, "timezone", DEFAULT_INPUT_TIMEZONE))

    def _build_gateway_kwargs(self) -> Dict[str, Any]:
        kwargs = cast(Dict[str, Any], dict(self.gateway_options))
        # replay 把 naive DataFrame 转 Bar 时按会话时区本地化。只下发给 replay:
        # 其他 broker 收到未识别的键会告警(klinedata)或透传给构造器。
        market_key = (
            getattr(self, "market_broker", None) or getattr(self, "broker", "") or ""
        )
        if str(market_key).strip().lower() == "replay":
            timezone = self._session_timezone()
            given = kwargs.get("timezone")
            if given is not None and str(given).strip() != timezone:
                logger.warning(
                    "gateway_options['timezone']=%r 与 run_live(timezone=%r) 不一致，"
                    "以 run_live 的 timezone 为准（请只在 run_live 传 timezone）",
                    given,
                    timezone,
                    extra=self._runner_log_extra(phase="gateway"),
                )
            kwargs["timezone"] = timezone
            # 只有日期的 bar 按与引擎相同的时段配置改写到收盘时刻(同 run_backtest)
            kwargs["session_context"] = {
                "sessions": getattr(self, "sessions", None),
                "trading_calendar": getattr(self, "trading_calendar", None),
                "instruments": list(getattr(self, "instruments", None) or []),
            }
        return kwargs

    def _start_gateway_thread(self, target: Any, name: str) -> None:
        start_gateway_thread(target, name)

    def _connect_and_start_trader(self, trader_gateway: Any) -> None:
        """Run connect() then start() on the gateway thread.

        connect() may block (CTP's connect() == start() enters the event loop
        via Join()), so it must NOT run on the main thread. Running both on the
        daemon thread covers brokers whose connect() logs in before start() opens WS
        without blocking run(); readiness is confirmed by the heartbeat poll.
        """

        def _run() -> None:
            try:
                connect = getattr(trader_gateway, "connect", None)
                if callable(connect):
                    connect()
                trader_gateway.start()
            except Exception:
                # 登录/启动失败：记清晰日志（否则仅一条泛化的"未就绪"告警）；
                # 就绪由 heartbeat 轮询裁定，broker_ready 保持 False。
                logger.exception(
                    "trader gateway connect/start failed",
                    extra=self._runner_log_extra(phase="gateway"),
                )

        self._start_gateway_thread(_run, f"{self.broker}-trader")

    def _runner_log_extra(self, *, phase: str) -> dict[str, Any]:
        strategy_id = (
            str(getattr(self, "strategy_id", "_default")).strip() or "_default"
        )
        return build_log_extra(
            phase=phase,
            strategy_id=strategy_id,
            slot=strategy_id if strategy_id != "_default" else None,
        )

    def _init_broker_bridge_state(self) -> None:
        if not hasattr(self, "on_broker_event"):
            self.on_broker_event = None
        if not hasattr(self, "gateway_options"):
            self.gateway_options = {}
        self._broker_event_lock = threading.Lock()
        self._broker_events: list[tuple[str, Any]] = []
        self._broker_event_keys: set[str] = set()
        self._broker_order_states: dict[str, Any] = {}
        self._broker_account_state: Any = None
        self._client_to_broker_order_ids: dict[str, str] = {}
        self._broker_to_client_order_ids: dict[str, str] = {}
        self._client_to_group_ids: dict[str, str] = {}
        self._order_requests: dict[str, Any] = {}
        self._broker_to_local_stop_id: dict[str, str] = {}
        self._client_to_strategy_ids: dict[str, str] = {}
        self._broker_to_strategy_ids: dict[str, str] = {}
        self._closed_broker_order_ids: set[str] = set()
        self._closed_order_id_fifo: deque[str] = deque()
        # 已终结订单的归属: 终态时活动归属表被清, 但同批的执行回报(不经适配、
        # 派发时才解析 owner)与迟到成交仍要路由回下单槽位。键带前缀区分
        # client_order_id("c:")与 broker_order_id("b:"), 有界 FIFO。
        self._closed_order_owners: dict[str, str] = {}
        self._closed_order_owner_fifo: deque[str] = deque()
        self._broker_dispatch_stop: threading.Event | None = None
        self._broker_dispatch_thread: threading.Thread | None = None
        self._broker_recovery_stop: threading.Event | None = None
        self._broker_recovery_thread: threading.Thread | None = None
        (
            self._broker_recovery_interval_sec,
            self._broker_account_interval_sec,
            self._broker_sync_interval_sec,
        ) = _resolve_recovery_intervals(getattr(self, "gateway_options", {}) or {})
        self._broker_trader_gateway: Any = None
        self._broker_runtime: Any = None
        self._broker_order_submitter: Any = None
        self._broker_event_bridge: Any = None
        self._broker_recovery: Any = None
        self._broker_submit_seq = 0
        # 会话标记: 让 client_order_id 的前缀跨进程/跨重启可识别(见
        # _next_client_order_id)。显式传了 session_tag 才用它替代随机 uuid、
        # 且启用严格的多任务隔离(第 2 层主动拒绝); 不传时行为与 v0.3.51 完全
        # 一致——`getattr` 兜底缺失属性, 因为部分测试用 `LiveRunner.__new__`
        # + `_init_broker_bridge_state()` 绕开 `__init__` 直接构造替身,
        # `session_tag` 属性不存在。
        session_tag = getattr(self, "session_tag", None)
        if session_tag:
            self._broker_session_tag = session_tag
            self._broker_strict_task_isolation = True
        else:
            self._broker_session_tag = uuid.uuid4().hex[:8]
            self._broker_strict_task_isolation = False
        # 每次 run_live 独立的随机盐, 拼进序号段(不进前缀段)。固定
        # session_tag 场景下, 序号仍从 0 起, 若无此盐重启后第一笔单会与柜台
        # 里同名的历史委托撞号——把 client_order_id 当幂等键的柜台会直接拒单
        # (实测中间件返回 409 Conflict)。加盐后前缀匹配(用于第 1/2 层判据)、
        # 重启后仍能通过旧 client_order_id 认出历史挂单、以及跨重启唯一性
        # 三者并存, 见 _next_client_order_id。
        self._broker_run_salt = uuid.uuid4().hex[:4]
        self._broker_submit_lock = threading.Lock()
        self._broker_recovery_mode = self._normalize_broker_recovery_mode(
            getattr(self, "gateway_options", {}).get("recovery_mode", "compatible")
        )
        self._broker_recovery_last_error_key = ""
        self._broker_baseline_done = False
        # 盘中周期性丢弃汇总(挂在全量 sync 那一档): 累计值只作日志上下文,
        # 是否打 INFO 由"外来标的集合是否出现新成员"决定, 见
        # _report_dropped_event_counts_if_changed(两个累计值在稳态下都必然
        # 线性增长, 当触发条件就是每 30s 刷屏)。
        self._broker_last_reported_drop_counts: dict[str, int] = {
            "foreign_symbol": 0,
            "duplicate_order": 0,
        }
        # 已在盘中汇总里点名过的外来标的, 同一标的只报一次。
        self._broker_reported_foreign_symbols: set[str] = set()
        self._broker_runtime = BrokerRuntime(
            event_lock=self._broker_event_lock,
            event_store=self._broker_events,
            event_keys=self._broker_event_keys,
            get_on_broker_event=lambda: self.on_broker_event,
            make_event_key=self._make_event_key,
            update_broker_state=self._update_broker_state,
            resolve_owner_strategy_id=self._resolve_owner_strategy_id,
            payload_to_dict=self._payload_to_dict,
            safe_strategy_callback=self._safe_strategy_callback,
            get_trader_gateway=lambda: self._broker_trader_gateway,
            notify_strategy_error=self._notify_strategy_error,
            get_recovery_mode=lambda: self._broker_recovery_mode,
            get_last_error_key=lambda: self._broker_recovery_last_error_key,
            set_last_error_key=self._set_broker_recovery_last_error_key,
            resolve_trader_capabilities=self._resolve_trader_capabilities,
            next_client_order_id=self._next_client_order_id,
            can_submit_client_order=self.can_submit_client_order,
            sync_order_id_mapping=self._sync_order_id_mapping,
            bind_order_owner=self._bind_order_owner,
            payload_field=self._payload_field,
            get_execution_capabilities=self.get_execution_capabilities,
            record_order_request=self._record_order_request,
            adapt_strategy_payload=self._adapt_strategy_payload,
            record_stop_remap=self._record_stop_remap,
            should_replay_trades=lambda: self._broker_baseline_done,
            sync_group_mapping=self._sync_group_mapping,
            group_broker_ids=self._broker_order_ids_for_group,
            resolve_trace_id=self._lookup_group_id,
            get_subscribed_symbols=self._subscribed_symbol_set,
            is_known_order=self._is_known_broker_order,
            own_session_prefix=f"{self._broker_name_for_cid()}-{self._broker_session_tag}-",
            strict_task_isolation=self._broker_strict_task_isolation,
            has_order_owner=self._has_bound_order_owner,
            multiplier_of=self._instrument_multiplier,
            asset_type_of=self._instrument_asset_type,
        )
        self._broker_event_bridge = self._broker_runtime.event_bridge
        self._broker_recovery = self._broker_runtime.recovery

    def _bind_broker_callbacks(self, trader_gateway: Any, strategy: Strategy) -> None:
        self._broker_trader_gateway = trader_gateway
        if hasattr(trader_gateway, "on_order"):
            trader_gateway.on_order(
                lambda order: self._queue_broker_event("order", order)
            )
        if hasattr(trader_gateway, "on_trade"):
            trader_gateway.on_trade(
                lambda trade: self._queue_broker_event("trade", trade)
            )
        if hasattr(trader_gateway, "on_execution_report"):
            trader_gateway.on_execution_report(
                lambda report: self._queue_broker_event("execution_report", report)
            )
        self._start_broker_dispatcher(strategy)

    def _install_broker_order_submitter(
        self, trader_gateway: Any, strategy: Strategy
    ) -> None:
        self._broker_capabilities = self._resolve_trader_capabilities(trader_gateway)
        self._broker_order_submitter = self._broker_runtime.install_submitter(
            trader_gateway,
            strategy,
            strategy_limits={
                "max_order_value": dict(
                    getattr(self, "strategy_max_order_value", {}) or {}
                ),
                "max_order_size": dict(
                    getattr(self, "strategy_max_order_size", {}) or {}
                ),
                "max_position_size": dict(
                    getattr(self, "strategy_max_position_size", {}) or {}
                ),
            },
        )

    def _start_signal_source(
        self, effective_strategy_id: str | None, strategies: list[Any]
    ) -> None:
        """按 trading_mode 选下单出口, 装好 dispatcher 并启动信号源.

        两种模式的风控覆盖面不同(见 akquant/signal/__init__.py 的说明):
        paper 经引擎注入走完整风控; broker_live 经柜台通道, 只有策略级三项限额
        前置生效 —— 因为引擎的实盘执行器不向柜台报单。
        """
        from ..signal.dispatcher import SignalDispatcher
        from ..signal.sinks import BrokerOrderSink, PaperOrderSink

        source: Any = self.signal_source
        if source is None:
            return
        try:
            if self.trading_mode == "broker_live":
                submitter = getattr(self, "_broker_order_submitter", None)
                if submitter is None:
                    raise RuntimeError(
                        "broker_live 下 signal_source 需要已装配的柜台下单器; "
                        "请检查 trader_broker 配置"
                    )
                sink: Any = BrokerOrderSink(submitter)
            else:
                port = cast(Any, self.engine).signal_port(effective_strategy_id)
                sink = PaperOrderSink(port)

            dispatcher = SignalDispatcher(
                sink, on_result=getattr(source, "on_result", None)
            )
            self._signal_dispatcher = dispatcher
            self._bind_signal_reject_hook(strategies, dispatcher)
            source.bind(dispatcher.dispatch)
            source.start()
            logger.info(
                "Signal source started (%s sink)",
                sink.mode,
                extra=self._runner_log_extra(phase="signal"),
            )
        except Exception as exc:  # noqa: BLE001 — 装配失败必须显式中止, 见下
            logger.critical(
                "信号源启动失败, 会话中止: %s",
                exc,
                exc_info=True,
                extra=self._runner_log_extra(phase="signal"),
            )
            # 与 SignalPort 交付失败不同: 那只是少一个可选能力, 而信号源是本次
            # 会话的**唯一订单来源**, 静默继续会跑出一个永不下单的空会话。
            raise

    def _bind_signal_reject_hook(self, strategies: list[Any], dispatcher: Any) -> None:
        """把 dispatcher.handle_reject 串到各策略的 on_reject 前面.

        用包装而非替换: 用户自己的 on_reject 仍要照常触发。
        """
        for strategy in strategies:
            if strategy is None:
                continue
            original = getattr(strategy, "on_reject", None)

            def wrapped(order: Any, _original: Any = original) -> None:
                dispatcher.handle_reject(order)
                if callable(_original):
                    _original(order)

            self._wrap_callback(strategy, "on_reject", wrapped)

    def _stop_signal_source(self) -> None:
        """停掉信号源(会话结束时调用, 异常隔离)."""
        source = self.signal_source
        if source is None:
            return
        try:
            source.stop()
        except Exception:  # noqa: BLE001 — 收尾失败不改变会话结果
            logger.warning(
                "信号源停止时抛出异常",
                exc_info=True,
                extra=self._runner_log_extra(phase="signal"),
            )

    def _deliver_signal_port(self, effective_strategy_id: str | None) -> None:
        """把 SignalPort 交给调用方(异常隔离: 交付失败不应中断会话启动).

        broker_live 下额外告警: 该模式的 `RealtimeExecutionClient` 不报柜台,
        经端口注入的订单会过风控进 active_orders 却永不成交, 静默失效风险高。
        """
        callback = self.signal_port_ready
        if callback is None:
            return
        if self.trading_mode == "broker_live":
            logger.warning(
                "signal_port_ready 在 trading_mode='broker_live' 下不能用于真实下单: "
                "引擎实盘执行器不报柜台, 经 SignalPort 注入的订单会通过风控并进入"
                "活动委托, 但既不撮合也不到柜台。broker_live 的外部信号请走 "
                "broker 下单通道",
                extra=self._runner_log_extra(phase="live"),
            )
        try:
            port = cast(Any, self.engine).signal_port(effective_strategy_id)
            callback(port)
        except Exception as exc:  # noqa: BLE001 — 交付失败不拖垮会话
            logger.error(
                "交付 SignalPort 失败: %s",
                exc,
                exc_info=True,
                extra=self._runner_log_extra(phase="live"),
            )

    def _baseline_broker_state(self, trader_gateway: Any) -> None:
        """就绪激活: 先丢弃待派发成交, 再急切 seed 各 slot 持仓, 最后灌 dedup 基线.

        闭合 pre-seed 入队/post-seed drain 过计窗口。dispatch/recovery 线程在
        ready 前已启动, 回调也已绑定, 故激活前可能已有实盘
        推送的成交事件排队等待派发; 若在 seed 之后才被 dispatch 线程 drain, 会对
        eager-seed 过的缓存 apply_fill 一次 delta, 而该成交其实已经烘进了快照 →
        持仓过计。丢弃在先: 这些事件是历史(已含在快照里), 策略尚未激活, 不应
        apply_fill/触发 on_trade 重放。

        seed 先/基线后 → 两查询间隙成交残留为轻微低计(较高计安全)。此后仅激活后
        新成交(新 trade_id)才 apply_fill; 基线前成交的恢复重放经 _seen 丢弃(不 apply、
        不重放 on_trade)。恢复的成交重放由 _broker_baseline_done 门控, 激活前不跑。
        """
        try:
            self._broker_event_bridge.discard_pending_trades()
        except Exception:  # noqa: BLE001 保守: 失败不阻塞后续 seed
            logger.exception("broker baseline discard pending trades failed")
        for cache in self._broker_runtime.state_caches:
            try:
                cache.positions()
            except Exception:  # noqa: BLE001 保守: 失败交给懒 seed
                logger.exception("broker baseline seed positions failed")
            # 账户也预载一次: 每 bar 的统计权益采样只读缓存(不查柜台), 不预载的话
            # 策略从不读账户时整场会话都没有权益点。
            try:
                cache.account()
            except Exception:  # noqa: BLE001 保守: 失败只影响统计的权益点
                logger.exception("broker baseline load account failed")
        # 会话级交易统计与持仓缓存同一时刻播种(spec 5.5): 此前排队的成交已丢弃,
        # 它们已含在柜台持仓快照里。查询失败只告警, 不阻塞激活。
        try:
            self._broker_runtime.initialize_trade_stats(trader_gateway)
        except Exception:  # noqa: BLE001 统计不可用不影响交易
            logger.exception("broker baseline trade stats init failed")
        sync = getattr(trader_gateway, "sync_today_trades", None)
        if callable(sync):
            try:
                self._broker_event_bridge.mark_trades_seen(
                    getattr(t, "trade_id", None) for t in sync()
                )
            except Exception:  # noqa: BLE001
                logger.exception("broker baseline sync_today_trades failed")
        self._broker_baseline_done = True

    def _warn_if_heartbeat_not_overridden(self, trader_gateway: Any) -> None:
        """Warn when a gateway inherits the always-true default heartbeat.

        ``TraderGatewayBase.heartbeat`` returns True unconditionally, so a custom
        broker that forgets to override it is always judged ready and
        ``broker_ready_required`` silently has no effect on it — a failed login
        would still be let through to order submission.
        """
        base_heartbeat = getattr(TraderGatewayBase, "heartbeat", None)
        gateway_heartbeat = getattr(type(trader_gateway), "heartbeat", None)
        if base_heartbeat is None or gateway_heartbeat is not base_heartbeat:
            return
        logger.warning(
            "%s 未覆写 heartbeat(), 将始终判定为已就绪; broker_ready_required "
            "对该 gateway 无效——请实现 heartbeat() 返回真实登录/连接状态",
            type(trader_gateway).__name__,
            extra=self._runner_log_extra(phase="gateway"),
        )

    def _await_broker_ready(self, trader_gateway: Any, targets: list) -> None:
        """Poll heartbeat() until ready/timeout; set broker_ready, fire callback."""
        self._warn_if_heartbeat_not_overridden(trader_gateway)
        deadline = time.monotonic() + float(self.broker_ready_timeout)
        ready = False
        while time.monotonic() < deadline:
            try:
                if trader_gateway.heartbeat():
                    ready = True
                    break
            except Exception:  # noqa: BLE001 heartbeat errors count as not-ready
                pass
            time.sleep(0.2)
        for target in targets:
            setattr(target, "broker_ready", ready)
        if ready:
            self._baseline_broker_state(trader_gateway)
            self._dispatch_broker_connected(targets)
        else:
            logger.warning(
                "broker not ready within %ss",
                self.broker_ready_timeout,
                extra=self._runner_log_extra(phase="gateway"),
            )
            if self.broker_ready_required:
                # dispatcher/recovery 线程已在 _bind_broker_callbacks 中启动, 而本次
                # raise 发生在 run() 的 try 之外(finally 的清理不会执行)。此处不收尾,
                # 一次失败的启动就会留下一个每秒轮询柜台的 recovery 线程。
                self._stop_broker_dispatcher()
                raise RuntimeError(
                    f"broker not ready within {self.broker_ready_timeout}s"
                )

    def _dispatch_broker_connected(self, targets: list) -> None:
        """Fire on_broker_connected: strategy method(s) plus function-style callback."""
        for target in targets:
            method = getattr(target, "on_broker_connected", None)
            if callable(method):
                try:
                    method()
                except Exception:  # noqa: BLE001
                    logger.exception("strategy on_broker_connected failed")
            if self.on_broker_connected is not None:
                try:
                    self.on_broker_connected(target)
                except Exception:  # noqa: BLE001
                    logger.exception("on_broker_connected callback failed")

    def _resolve_live_order_legs(
        self,
        trader_gateway: Any,
        capability: Any,
        symbol: str,
        side: str,
        quantity: float,
        position_effect: str,
        reduce_only: bool,
    ) -> list[tuple[str, float]]:
        return cast(
            "list[tuple[str, float]]",
            resolve_live_order_legs(
                trader_gateway=trader_gateway,
                capability=capability,
                symbol=symbol,
                side=side,
                quantity=quantity,
                position_effect=position_effect,
                reduce_only=reduce_only,
                payload_field=self._payload_field,
            ),
        )

    def _find_live_close_position(
        self, positions: Any, symbol: str, side: str
    ) -> Any | None:
        return find_live_close_position(
            positions=positions,
            symbol=symbol,
            side=side,
            payload_field=self._payload_field,
        )

    def _build_live_order_client_ids(
        self, request_client_order_id: str, order_legs: list[tuple[str, float]]
    ) -> list[str]:
        return cast(
            "list[str]",
            build_live_order_client_ids(request_client_order_id, order_legs),
        )

    def _validate_live_order_client_ids(
        self,
        strategy: Strategy,
        client_order_ids: list[str],
        symbol: str,
        side: str,
        quantity: float,
    ) -> None:
        validate_live_order_client_ids(
            strategy=strategy,
            client_order_ids=client_order_ids,
            symbol=symbol,
            side=side,
            quantity=quantity,
            can_submit_client_order=self.can_submit_client_order,
            notify_strategy_error=self._notify_strategy_error,
        )

    def _start_broker_dispatcher(self, strategy: Strategy) -> None:
        self._stop_broker_dispatcher()
        self._broker_dispatch_stop = threading.Event()
        self._broker_dispatch_thread = threading.Thread(
            target=self._broker_dispatch_loop,
            args=(strategy,),
            name=f"{self.broker}-broker-dispatch",
            daemon=True,
        )
        self._broker_dispatch_thread.start()
        self._start_broker_recovery(strategy)

    def _stop_broker_dispatcher(self) -> None:
        self._stop_broker_recovery()
        if self._broker_dispatch_stop is not None:
            self._broker_dispatch_stop.set()
        if self._broker_dispatch_thread is not None:
            self._broker_dispatch_thread.join(timeout=1.0)
        self._broker_dispatch_stop = None
        self._broker_dispatch_thread = None

    def _start_broker_recovery(self, strategy: Strategy) -> None:
        self._stop_broker_recovery()
        self._broker_recovery_stop = threading.Event()
        self._broker_recovery_thread = threading.Thread(
            target=self._broker_recovery_loop,
            args=(strategy,),
            name=f"{self.broker}-broker-recovery",
            daemon=True,
        )
        self._broker_recovery_thread.start()

    def _stop_broker_recovery(self) -> None:
        if self._broker_recovery_stop is not None:
            self._broker_recovery_stop.set()
        if self._broker_recovery_thread is not None:
            self._broker_recovery_thread.join(timeout=1.0)
        self._broker_recovery_stop = None
        self._broker_recovery_thread = None

    def _queue_broker_event(self, event_name: str, payload: Any) -> None:
        self._broker_runtime.queue_event(event_name, payload)

    def _broker_dispatch_loop(self, strategy: Strategy) -> None:
        while (
            self._broker_dispatch_stop is not None
            and not self._broker_dispatch_stop.is_set()
        ):
            self._drain_broker_events(strategy)
            time.sleep(0.05)
        self._drain_broker_events(strategy)

    def _drain_broker_events(self, strategy: Strategy) -> None:
        self._broker_runtime.drain_events(strategy)

    def _jittered_sync_interval(self) -> float:
        """全量 sync 间隔加 ±10% 抖动.

        平台会并发起多个任务; 整齐的固定间隔会让各任务的全量 sync 对齐到同一秒
        打柜台(thundering herd)。抖动把它们摊开, 省掉一类偶发限流。

        :return: 抖动后的间隔(秒)。
        """
        return self._broker_sync_interval_sec * random.uniform(0.9, 1.1)

    def _broker_recovery_loop(self, strategy: Strategy) -> None:
        """Recovery 后台循环: 心跳每拍, 资金与全量 sync 各按自己的节奏.

        用 ``time.monotonic()`` 判触发而非取模计数: 取模是脆弱模式(循环 sleep
        有漂移, 取模会累积误差), 且不受系统时间回拨影响。

        全量 sync 那一拍(``do_sync``)顺带汇报一次盘中丢弃计数增量(见
        ``_report_dropped_event_counts_if_changed``) —— 复用既有节奏, 不新增
        配置项, 30s 粒度对"盘中发现配置错误"已经足够。
        """
        next_account = 0.0
        next_sync = 0.0
        while (
            self._broker_recovery_stop is not None
            and not self._broker_recovery_stop.is_set()
        ):
            now = time.monotonic()
            do_account = now >= next_account
            do_sync = now >= next_sync
            reconnected = self._run_broker_recovery_cycle(
                strategy,
                sync_orders=do_sync,
                sync_trades=do_sync,
                refresh_account=do_account,
            )
            if do_sync:
                self._report_dropped_event_counts_if_changed()
            if do_account:
                next_account = now + self._broker_account_interval_sec
            if do_sync or reconnected:
                next_sync = now + self._jittered_sync_interval()
            time.sleep(self._broker_recovery_interval_sec)

    def _report_dropped_event_counts_if_changed(self) -> None:
        """全量 sync 节奏下汇总外来标的丢弃, 只在出现**新标的**时才打 INFO.

        **触发条件是"外来标的集合出现新成员", 不是任何计数的增量。**
        两个累计值都在稳态下必然线性增长, 都不能当触发条件:

        - ``duplicate_order``: 账户有挂单且状态未变是实盘最常见的稳态(挂着
          限价单等成交), 每轮全量 sync 把全部挂单重推进 ``queue_event``、
          逐个被状态指纹拦下 ⇒ **每轮必然 +N**(N = 挂单数)。
        - ``foreign_symbol``: 同形。计数点在 ``queue_event`` 最前面、**早于
          一切去重**, 而柜台的 ``sync_open_orders``/``sync_today_trades``
          返回的是**全账户**数据 ⇒ 同账户下只要存在非挂载标的的挂单(别的
          任务、人工下单终端、隔夜挂单), 同一笔每轮 +1。

        把任何一个当触发条件, 都只是把"每 tick 刷屏"稀释成"每 30s 刷屏",
        不是消除 —— 与当初要修的"挂单每秒被重复推送"是同一类失败模式。
        2026-08-26 的反馈("日志中有大量输出")正是 ``foreign_symbol`` 踩了
        这个坑, 且旧文案断言"配置正确应恒为 0"把对接方引向一个不存在的
        归一化 bug: 未传 ``session_tag`` 时**不启用**严格任务隔离(见
        ``BrokerEventBridge._session_layer_verdict``), 别的任务的委托不走
        ``foreign_task`` 而是落进 ``foreign_symbol``, 它在默认配置下就是
        正常的过滤工作量。

        真正有诊断价值的是**被挡掉的标的是谁**: 若点名的标的是本任务挂载
        的, 才是配置或匹配问题。故按标的集合的新成员触发, 与逐条丢弃日志
        ``BrokerEventBridge._log_foreign_symbol``(首次 WARNING 点名, 之后
        降 DEBUG)同一套防刷屏口径; 两个累计值退化为日志里的上下文, 排查时
        不用再翻别处。

        bridge 没有 ``dropped_foreign_symbol_names`` 访问器时**静默**(只记
        一条 debug), 不退回按计数触发 —— 那等于保留上面刚修掉的稳态刷屏,
        而会话收尾摘要仍有完整总计, 因此静默是安全的一侧。

        两个访问器都要做异常隔离, 与 ``_print_summary`` 对同一方法的隔离
        方式一致: 抛异常或返回非预期形状只记一条 debug 并跳过本次汇总,
        绝不能让它拖垮 recovery 循环本身——循环挂掉意味着断线不再重连、
        挂单不再补齐, 比看不到计数严重得多。
        """
        bridge = getattr(self, "_broker_event_bridge", None)
        if bridge is None or not hasattr(bridge, "dropped_event_counts"):
            return
        if not hasattr(bridge, "dropped_foreign_symbol_names"):
            logger.debug(
                "broker event bridge has no dropped_foreign_symbol_names(),"
                " skipping periodic drop-count summary",
                extra=self._runner_log_extra(phase="gateway"),
            )
            return
        try:
            counts = bridge.dropped_event_counts()
            foreign_total = int(counts.get("foreign_symbol", 0))
            duplicate_total = int(counts.get("duplicate_order", 0))
            seen_symbols = {
                str(symbol) for symbol in bridge.dropped_foreign_symbol_names()
            }
        except Exception:
            logger.debug(
                "dropped_event_counts()/dropped_foreign_symbol_names() failed or"
                " returned an unexpected shape, skipping periodic drop-count summary",
                exc_info=True,
                extra=self._runner_log_extra(phase="gateway"),
            )
            return

        last = self._broker_last_reported_drop_counts
        last["foreign_symbol"] = foreign_total
        last["duplicate_order"] = duplicate_total
        reported = self._broker_reported_foreign_symbols
        fresh = seen_symbols - reported
        if not fresh:
            return
        reported |= fresh
        logger.info(
            "Broker event drops (periodic): 新增被过滤的非挂载标的 %s (本会话累计"
            " %s 个); foreign_symbol total=%s, duplicate_order total=%s "
            "(两个累计值都会随每轮全量 sync 对同一笔委托重复累加, 只作上下文, "
            "不代表故障 —— 同账户下别的任务/人工终端的委托按标的被过滤掉是预期"
            "行为。仅当上面点名的标的**是本任务挂载的标的**时, 才说明标的匹配"
            "或配置有问题)",
            sorted(fresh),
            len(reported),
            foreign_total,
            duplicate_total,
            extra=self._runner_log_extra(phase="gateway"),
        )

    def _run_broker_recovery_cycle(
        self,
        strategy: Strategy | None = None,
        *,
        sync_orders: bool = True,
        sync_trades: bool = True,
        refresh_account: bool = True,
    ) -> bool:
        return cast(
            bool,
            self._broker_runtime.run_recovery_cycle(
                strategy,
                handle_error=self._handle_broker_recovery_error,
                sync_orders=sync_orders,
                sync_trades=sync_trades,
                refresh_account=refresh_account,
            ),
        )

    def _update_broker_state(self, event_name: str, payload: Any) -> None:
        if event_name == "order":
            broker_order_id = str(self._payload_field(payload, "broker_order_id"))
            client_order_id = str(self._payload_field(payload, "client_order_id"))
            if not client_order_id and broker_order_id:
                client_order_id = self._resolve_client_order_id(broker_order_id)
            self._sync_order_id_mapping(client_order_id, broker_order_id)
            if broker_order_id:
                self._broker_order_states[broker_order_id] = payload
                status = self._payload_field(payload, "status")
                if self._is_terminal_status(status):
                    self._close_order_mapping(client_order_id, broker_order_id)
        elif event_name == "trade":
            broker_order_id = str(self._payload_field(payload, "broker_order_id"))
            client_order_id = str(self._payload_field(payload, "client_order_id"))
            if not client_order_id and broker_order_id:
                client_order_id = self._resolve_client_order_id(broker_order_id)
            self._sync_order_id_mapping(client_order_id, broker_order_id)
        elif event_name == "execution_report":
            broker_order_id = str(self._payload_field(payload, "broker_order_id"))
            client_order_id = str(self._payload_field(payload, "client_order_id"))
            self._sync_order_id_mapping(client_order_id, broker_order_id)
            status = self._payload_field(payload, "status")
            if self._is_terminal_status(status):
                self._close_order_mapping(client_order_id, broker_order_id)
        elif event_name == "account":
            self._broker_account_state = payload

    def _subscribed_symbol_set(self) -> set[str]:
        """本会话挂载标的的归一化集合(惰性构建并缓存).

        数据源是 ``self.instruments``, 与网关订阅集同源(``symbols`` 就是从它
        派生的), 保证过滤口径与订阅口径一致。``run_live`` 只要求
        ``instruments`` 非 ``None``(见 ``_facade.py:181-182``), ``[]`` 能合法
        通过校验, 因此空集合是可能出现的边界而非纯异常路径; 首次构建出空
        集合时打一条 WARNING, 否则标的过滤会悄悄退化成"全放行"却无人知晓。

        用 ``getattr`` 兜底缺失属性: 部分测试用
        ``LiveRunner.__new__(LiveRunner)`` + ``_init_broker_bridge_state()``
        绕开 ``__init__`` 直接构造替身, ``instruments`` / 缓存字段不存在;
        按裁决三"无访问器场景一律放行", 缺失时当空集处理。

        :return: 归一化后的标的集合。
        """
        cached = getattr(self, "_subscribed_symbols_cache", None)
        if cached is None:
            cached = {
                normalize_symbol_for_match(getattr(inst, "symbol", ""))
                for inst in (getattr(self, "instruments", None) or [])
            }
            cached.discard("")
            if not cached:
                logger.warning(
                    "Subscribed symbol set is empty; broker event symbol "
                    "filter has no effect (everything will pass through)",
                    extra=build_log_extra(phase="gateway"),
                )
            self._subscribed_symbols_cache = cached
        return cached

    def _is_known_broker_order(
        self, broker_order_id: str, client_order_id: str
    ) -> bool:
        """判断委托是否为本会话已知(已建立 id 映射)的订单.

        ``order_submitter.py`` 报单成功即调用 ``_sync_order_id_mapping`` 建立
        broker_order_id/client_order_id 互查映射; 命中即视为"这是我自己报出
        的单", 不论其标的是否落在 ``instruments`` 挂载集合内——外部信号源经
        ``BrokerOrderSink`` 直调 ``submitter.submit_order`` 天然会报出挂载
        集合之外的标的(不经引擎合约登记表), 见 ``signal/sinks.py:69``。
        跨会话恢复的老挂单不在映射表里, 交给标的判据兜底, 行为不变。

        委托进终态后 ``_close_order_mapping`` 会把这两张活跃映射表 pop 掉,
        因此这里再兜底查 ``_closed_broker_order_ids``("最近的终态单"记录,
        由 ``_CLOSED_ORDER_ID_LIMIT`` 按插入序有界淘汰, **不是永久保留**)
        —— 否则终态委托之后到达的同一 ``broker_order_id`` 的成交/执行回报会
        因为查不到活跃映射而被误判成外来标的丢弃。上限只需覆盖"终态之后还会
        收到多久后续回报"的时间窗(内置 broker 成对派发 order 与
        execution_report, 成交回报最多晚几秒), 故淘汰不会影响本兜底的有效性。

        :param broker_order_id: 柜台委托号(可能为空)。
        :param client_order_id: 客户端委托号(可能为空)。
        :return: 是否命中本会话已知订单映射。
        """
        broker_to_client = getattr(self, "_broker_to_client_order_ids", None) or {}
        client_to_broker = getattr(self, "_client_to_broker_order_ids", None) or {}
        closed_broker_order_ids = (
            getattr(self, "_closed_broker_order_ids", None) or set()
        )
        if broker_order_id and broker_order_id in broker_to_client:
            return True
        if client_order_id and client_order_id in client_to_broker:
            return True
        if broker_order_id and broker_order_id in closed_broker_order_ids:
            return True
        return False

    def _has_bound_order_owner(
        self, broker_order_id: str, client_order_id: str
    ) -> bool:
        """委托是否由本会话报出: 下单时经 ``_bind_order_owner`` 绑定过归属策略.

        交易统计的归属判据(spec 5.5 第 2 条)。与 ``_resolve_owner_strategy_id``
        查同几张表, 但不落 ``"_default"`` 兜底——兜底值分不清"单策略会话的单"
        和"外来单"。也不能用 ``_is_known_broker_order``: 它查的 id 映射表会被
        ``_update_broker_state`` 对任何放行的回报写入(含同标的的前端手动单)。

        :param broker_order_id: 柜台委托号(可能为空)。
        :param client_order_id: 客户端委托号(可能为空)。
        :return: 活动归属表或终态归属留档中有记录时 True。
        """
        client_owners = getattr(self, "_client_to_strategy_ids", None) or {}
        broker_owners = getattr(self, "_broker_to_strategy_ids", None) or {}
        closed = getattr(self, "_closed_order_owners", None) or {}
        if client_order_id and (
            client_order_id in client_owners or f"c:{client_order_id}" in closed
        ):
            return True
        if broker_order_id and (
            broker_order_id in broker_owners or f"b:{broker_order_id}" in closed
        ):
            return True
        return False

    def _instrument_stats_meta(self) -> Dict[str, tuple[float, str]]:
        """{归一化标的: (合约乘数, 资产类型名)}, 取自 ``instruments``(惰性缓存)."""
        cached: Optional[Dict[str, tuple[float, str]]] = getattr(
            self, "_instrument_stats_meta_cache", None
        )
        if cached is not None:
            return cached
        cached = {}
        for inst in getattr(self, "instruments", None) or []:
            symbol = normalize_symbol_for_match(getattr(inst, "symbol", ""))
            if not symbol:
                continue
            try:
                asset = str(parse_asset_type_name(inst.asset_type))
            except ValueError:
                asset = ""  # 统计不认识的类型(如 Crypto)按"未知"处理
            cached[symbol] = (float(inst.multiplier), asset)
        self._instrument_stats_meta_cache = cached
        return cached

    def _instrument_multiplier(self, symbol: str) -> Optional[float]:
        """标的的合约乘数; 不在 ``instruments`` 中时返回 None(统计按 1 计并告警)."""
        meta = self._instrument_stats_meta().get(normalize_symbol_for_match(symbol))
        return meta[0] if meta is not None else None

    def _instrument_asset_type(self, symbol: str) -> str:
        """标的的资产类型名; 不在 ``instruments`` 中时返回空串(类型未知).

        未知类型时统计器先认成交的明确开平标志, ``auto`` 才按现货处理,
        见 ``BrokerTradeStats._truncate_excess_close``。
        """
        meta = self._instrument_stats_meta().get(normalize_symbol_for_match(symbol))
        return meta[1] if meta is not None else ""

    def _make_event_key(self, event_name: str, payload: Any) -> str:
        if event_name == "trade":
            trade_id = str(self._payload_field(payload, "trade_id"))
            if trade_id:
                return f"trade:{trade_id}"
        if event_name == "order":
            broker_order_id = str(self._payload_field(payload, "broker_order_id"))
            status = str(self._payload_field(payload, "status"))
            filled_quantity = str(self._payload_field(payload, "filled_quantity"))
            # 刻意不含 timestamp_ns: 含它则每次重推键都变、批内去重也失效。
            # 跨轮去重由 BrokerEventBridge._seen_order_states 承担。
            return f"order:{broker_order_id}:{status}:{filled_quantity}"
        if event_name == "execution_report":
            broker_order_id = str(self._payload_field(payload, "broker_order_id"))
            status = str(self._payload_field(payload, "status"))
            filled_quantity = str(self._payload_field(payload, "filled_quantity"))
            # 与 order 键对称补回 filled_quantity: UnifiedExecutionReport 没有
            # 单独的本次成交量字段, 缺它同批内两条 status 相同但成交量不同的
            # 执行回报(连续部分成交)会被误判批内重复丢弃第二条。
            return f"execution_report:{broker_order_id}:{status}:{filled_quantity}"
        if event_name == "account":
            account_id = str(self._payload_field(payload, "account_id"))
            timestamp_ns = str(self._payload_field(payload, "timestamp_ns"))
            return f"account:{account_id}:{timestamp_ns}"
        return f"{event_name}:{id(payload)}"

    def _payload_field(self, payload: Any, field: str) -> Any:
        return payload_field(payload, field)

    def _broker_name_for_cid(self) -> str:
        """``client_order_id``/``own_session_prefix`` 共用的 broker 名读法.

        两处必须完全一致: 若各自读法不同(比如一处用 ``self.broker``、另一处
        用 ``getattr(self, "broker", "") or ""``), 当 ``broker`` 恰好是
        ``None`` 时会生成互不匹配的前缀与 id——本会话自己下的单会被自己的
        第 2 层严格判据当成"别的任务"拒收, 是最坏情况(参见 review C 系列
        Minor #1)。
        """
        return getattr(self, "broker", "") or ""

    def _next_client_order_id(self) -> str:
        """生成 client_order_id: ``{broker}-{会话标记}-{运行盐}{会话内序号}``.

        序号是实例字段, 每次 run_live 从 0 起。若只用"标记+序号"而不带运行盐
        (即 ``{broker}-{tag}-{seq}``), 在 ``session_tag`` 被固定传入(而非随机
        uuid)的场景下, 重启后第一笔单又会生成与上一轮完全相同的
        ``{broker}-{tag}-1``: 一是会与柜台里同名的历史委托撞号——把
        client_order_id 当幂等键的柜台直接拒单(实测中间件返回 409
        Conflict); 二是若上一轮该 id 仍在 `_client_to_broker_order_ids`
        里指向一笔非终态挂单, `can_submit_client_order` 会判定为重复而在本
        地就拒绝提交, 根本到不了柜台。

        修法是序号段(而非前缀段)拼入每次 run_live 独立生成的 4 位随机盐
        (``_broker_run_salt``): 前缀 ``{broker}-{tag}-`` 保持稳定, 供第 1/2
        层会话判据识别; 序号段整体因为带了盐而每次运行必然不同, 恢复跨
        重启唯一性; 同时前缀不变意味着重启后仍能通过旧 client_order_id 的
        前缀认出历史挂单属于本任务——三者(前缀识别、去重、跨重启唯一)
        并存, 不再互斥。
        """
        with self._broker_submit_lock:
            self._broker_submit_seq += 1
            tag = getattr(self, "_broker_session_tag", "") or "nosess"
            salt = getattr(self, "_broker_run_salt", "") or ""
            return (
                f"{self._broker_name_for_cid()}-{tag}-{salt}{self._broker_submit_seq}"
            )

    def _sync_order_id_mapping(
        self,
        client_order_id: str,
        broker_order_id: str,
    ) -> None:
        if client_order_id and broker_order_id:
            self._client_to_broker_order_ids[client_order_id] = broker_order_id
            self._broker_to_client_order_ids[broker_order_id] = client_order_id

    def _sync_group_mapping(self, client_order_id: str, group_id: str) -> None:
        if client_order_id and group_id:
            self._client_to_group_ids[client_order_id] = group_id

    def _lookup_group_id(self, payload: Any) -> str:
        cid = str(self._payload_field(payload, "client_order_id") or "").strip()
        if not cid:
            bid = str(self._payload_field(payload, "broker_order_id") or "").strip()
            cid = self._broker_to_client_order_ids.get(bid, "") if bid else ""
        return self._client_to_group_ids.get(cid, cid)

    def _broker_order_ids_for_group(self, group_id: str) -> list[str]:
        gid = str(group_id)
        result: list[str] = []
        # 用 list(...) 对 dict 做一次性快照: list() 构造在 CPython 下是单个
        # C 级原子操作, 中途不会释放 GIL, 因此不会观察到 broker 派发线程
        # (_close_order_mapping) 并发 pop 导致的 "dictionary changed size
        # during iteration"; 直接 for 一个存活的 dict 则会在每次迭代之间让出
        # GIL, 存在竞态崩溃风险。与本文件其余映射表的单操作原子性约定一致,
        # 无需额外加锁。
        for cid, mapped in list(self._client_to_group_ids.items()):
            if mapped != gid:
                continue
            bid = self._client_to_broker_order_ids.get(cid, "")
            if bid:
                result.append(bid)
        # group_id 本身即根 client id: 正常情况下 Task 5 已将根 leg 自身的
        # client_order_id 同步进 _client_to_group_ids, 上面的主循环即可收集到
        # 其 broker id; 这里保留作为防御性兜底 (belt-and-suspenders), 以防
        # 未来同步路径变化导致根 leg 未被计入, 而非当前逻辑所必需。
        root_bid = self._client_to_broker_order_ids.get(gid, "")
        if root_bid and root_bid not in result:
            result.insert(0, root_bid)
        return result

    def _bind_order_owner(
        self, client_order_id: str, broker_order_id: str, owner_strategy_id: str
    ) -> None:
        if client_order_id:
            self._client_to_strategy_ids[client_order_id] = owner_strategy_id
        if broker_order_id:
            self._broker_to_strategy_ids[broker_order_id] = owner_strategy_id

    def _resolve_owner_strategy_id(self, payload: Any) -> str:
        owner_strategy_id = str(
            self._payload_field(payload, "owner_strategy_id")
        ).strip()
        if owner_strategy_id:
            return owner_strategy_id
        broker_order_id = str(self._payload_field(payload, "broker_order_id")).strip()
        client_order_id = str(self._payload_field(payload, "client_order_id")).strip()
        if not client_order_id and broker_order_id:
            client_order_id = self._resolve_client_order_id(broker_order_id)
        if client_order_id:
            mapped = self._client_to_strategy_ids.get(client_order_id, "").strip()
            if mapped:
                return mapped
        if broker_order_id:
            mapped = self._broker_to_strategy_ids.get(broker_order_id, "").strip()
            if mapped:
                return mapped
        # 活动表查不到时查已终结订单: 终态回报之后到达的执行回报/成交。
        # getattr 兜底: 部分测试替身绕开 _init_broker_bridge_state。
        closed = getattr(self, "_closed_order_owners", None) or {}
        for key in (f"c:{client_order_id}", f"b:{broker_order_id}"):
            mapped = closed.get(key, "") if key[2:] else ""
            if mapped:
                return mapped
        return "_default"

    def _remember_closed_order_owner(
        self, client_order_id: str, broker_order_id: str, owner_strategy_id: str
    ) -> None:
        """终态清表前把订单归属移入有界留档, 供迟到回报路由(见上)."""
        if not owner_strategy_id:
            return
        for key in (f"c:{client_order_id}", f"b:{broker_order_id}"):
            if not key[2:]:
                continue
            if key not in self._closed_order_owners:
                self._closed_order_owner_fifo.append(key)
            self._closed_order_owners[key] = owner_strategy_id
        while len(self._closed_order_owner_fifo) > 2 * _CLOSED_ORDER_ID_LIMIT:
            stale = self._closed_order_owner_fifo.popleft()
            self._closed_order_owners.pop(stale, None)

    def _payload_to_dict(self, payload: Any) -> Dict[str, Any]:
        return payload_to_dict(payload)

    def _resolve_client_order_id(self, broker_order_id: str) -> str:
        return self._broker_to_client_order_ids.get(broker_order_id, "")

    def _resolve_broker_order_id(self, client_order_id: str) -> str:
        return self._client_to_broker_order_ids.get(client_order_id, "")

    def _close_order_mapping(self, client_order_id: str, broker_order_id: str) -> None:
        owner = (
            self._client_to_strategy_ids.get(client_order_id, "")
            if client_order_id
            else ""
        ) or (
            self._broker_to_strategy_ids.get(broker_order_id, "")
            if broker_order_id
            else ""
        )
        if owner and hasattr(self, "_closed_order_owners"):
            self._remember_closed_order_owner(client_order_id, broker_order_id, owner)
        if client_order_id:
            self._client_to_broker_order_ids.pop(client_order_id, None)
            self._client_to_strategy_ids.pop(client_order_id, None)
            self._order_requests.pop(str(client_order_id), None)
            # 注意: 不弹出 _client_to_group_ids —— 乱序到达的末笔成交仍需据此
            # 解析 group_id; 条目极小且随会话生命周期存在, 保留以保证 group
            # 关联正确 (见 #317 反手 open 腿)。
        if broker_order_id:
            self._broker_to_client_order_ids.pop(broker_order_id, None)
            self._broker_to_strategy_ids.pop(broker_order_id, None)
            if broker_order_id not in self._closed_broker_order_ids:
                self._closed_broker_order_ids.add(broker_order_id)
                self._closed_order_id_fifo.append(broker_order_id)
                while len(self._closed_order_id_fifo) > _CLOSED_ORDER_ID_LIMIT:
                    stale = self._closed_order_id_fifo.popleft()
                    self._closed_broker_order_ids.discard(stale)
            self._broker_to_local_stop_id.pop(str(broker_order_id), None)

    # 线程安全说明: _order_requests / _broker_to_local_stop_id 由行情线程写
    # (_record_order_request/_record_stop_remap 经 submit / check_stop_triggers)、
    # 由 broker drain 线程读+清 (_lookup_* / _close_order_mapping)。每处都是单个
    # dict get/set/pop——CPython GIL 下原子, 无跨线程复合读改写, 故无需加锁; lookup
    # 与 pop 竞争只会得到 "命中" 或 None, 两者都是合法的事件时序结果。
    def _record_order_request(self, client_order_id: str, request: Any) -> None:
        self._order_requests[str(client_order_id)] = request

    def _lookup_order_request(self, payload: Any) -> Any:
        cid = self._payload_field(payload, "client_order_id")
        if not cid:
            bid = self._payload_field(payload, "broker_order_id")
            cid = self._broker_to_client_order_ids.get(str(bid)) if bid else None
        return self._order_requests.get(str(cid)) if cid else None

    def _record_stop_remap(self, local_id: str, broker_order_id: str) -> None:
        self._broker_to_local_stop_id[str(broker_order_id)] = str(local_id)

    def _lookup_stop_local_id(self, payload: Any) -> Any:
        bid = self._payload_field(payload, "broker_order_id")
        return self._broker_to_local_stop_id.get(str(bid)) if bid else None

    def _adapt_strategy_payload(self, event_name: str, payload: Any) -> Any:
        if event_name == "order":
            return map_order_snapshot(
                payload,
                request=self._lookup_order_request(payload),
                owner_strategy_id=self._resolve_owner_strategy_id(payload),
                local_id=self._lookup_stop_local_id(payload),
                group_id=self._lookup_group_id(payload),
            )
        if event_name == "trade":
            return map_trade(
                payload,
                request=self._lookup_order_request(payload),
                owner_strategy_id=self._resolve_owner_strategy_id(payload),
                local_id=self._lookup_stop_local_id(payload),
                group_id=self._lookup_group_id(payload),
            )
        return payload

    def _is_terminal_status(self, status: Any) -> bool:
        return is_terminal_status(status)

    def can_submit_client_order(self, client_order_id: str) -> bool:
        """Check whether a client order id can be submitted again."""
        broker_order_id = self._resolve_broker_order_id(client_order_id)
        if not broker_order_id:
            return True
        if broker_order_id in self._closed_broker_order_ids:
            return True
        snapshot = self._broker_order_states.get(broker_order_id)
        if snapshot is None:
            return False
        status = self._payload_field(snapshot, "status")
        return self._is_terminal_status(status)

    def get_execution_capabilities(self) -> dict[str, Any]:
        """Return execution capabilities for broker live mode."""
        capability = self._broker_capabilities
        if capability is None:
            gateway = getattr(self, "_broker_trader_gateway", None)
            capability = self._resolve_trader_capabilities(gateway)
            self._broker_capabilities = capability
        return cast("dict[str, Any]", capability.as_execution_capabilities())

    def _resolve_trader_capabilities(self, trader_gateway: Any) -> BrokerCapability:
        get_capabilities = getattr(trader_gateway, "get_capabilities", None)
        if callable(get_capabilities):
            return BrokerCapability.from_value(
                get_capabilities(),
                broker_name=str(getattr(self, "broker", "broker")),
            )
        existing = getattr(self, "_broker_capabilities", None)
        if isinstance(existing, BrokerCapability):
            return existing
        return BrokerCapability(
            broker_name=str(getattr(self, "broker", "broker")),
            broker_live=True,
            client_order_id=True,
            order_type=True,
            time_in_force_str=True,
            position_effect=True,
            reduce_only=True,
            position_details=False,
            supported_position_effects=(
                "auto",
                "open",
                "close",
                "close_today",
                "close_yesterday",
            ),
        )

    def _normalize_broker_recovery_mode(self, mode: Any) -> str:
        return normalize_broker_recovery_mode(mode)

    def _handle_broker_recovery_error(
        self,
        strategy: Strategy | None,
        source: str,
        error: Exception,
        payload: Dict[str, Any],
    ) -> None:
        self._broker_runtime.handle_recovery_error(strategy, source, error, payload)

    def _set_broker_recovery_last_error_key(self, error_key: str) -> None:
        self._broker_recovery_last_error_key = error_key

    def _notify_strategy_error(
        self,
        strategy: Strategy,
        error: Exception,
        source: str,
        payload: Any,
    ) -> None:
        on_error = getattr(strategy, "on_error", None)
        if on_error is None:
            return
        try:
            on_error(error, source, payload)
        except Exception:
            pass

    def _safe_strategy_callback(
        self,
        strategy: Strategy,
        callback_name: str,
        payload: Any,
    ) -> None:
        callback = getattr(strategy, callback_name, None)
        if callback is None:
            return
        try:
            callback(payload)
        except Exception as exc:
            owner_strategy_id = (
                str(getattr(strategy, "_owner_strategy_id", "_default")).strip()
                or "_default"
            )
            payload_dict = self._payload_to_dict(payload)
            logger.warning(
                "Strategy broker callback failed",
                exc_info=exc,
                extra=build_log_extra(
                    phase="gateway",
                    strategy_id=owner_strategy_id,
                    slot=owner_strategy_id if owner_strategy_id != "_default" else None,
                    symbol=str(payload_dict.get("symbol", "") or "").strip() or None,
                    order_id=payload_dict.get("broker_order_id")
                    or payload_dict.get("order_id"),
                    client_order_id=payload_dict.get("client_order_id"),
                ),
            )
            on_error = getattr(strategy, "on_error", None)
            if on_error is not None and callback_name != "on_error":
                # on_error 自身可能抛错; 不能让它逃出 → 否则会杀掉 broker drain 循环。
                try:
                    on_error(exc, callback_name, payload)
                except Exception as on_error_exc:
                    logger.warning(
                        "Strategy on_error handler raised",
                        exc_info=on_error_exc,
                        extra=build_log_extra(
                            phase="gateway",
                            strategy_id=owner_strategy_id,
                        ),
                    )

    def _is_replay_market(self) -> bool:
        market_key = (
            getattr(self, "market_broker", None) or getattr(self, "broker", "") or ""
        )
        return str(market_key).strip().lower() == "replay"

    def _session_clamp_resolver(self) -> Any:
        """与引擎同配置的时段解析器, 供行情网关的收盘钳制使用.

        口径同引擎 ``ensure_session_resolver``: 同一 ``sessions`` /
        ``trading_calendar`` / 时区, 在用合约为全部合约, 期权 → 标的映射取期权
        合约的 ``underlying_symbol``。

        这里返回的是基准解析器: 引擎按行情源交易日提示对缺省日历的修正
        (``calendar_overrides``)会回调 ``_on_calendar_overrides``, 用
        ``with_calendar_adjustments`` 叠加累计修正重建解析器并重新交给网关钩子,
        修正后的日历对后续行情生效。传了 ``trading_calendar`` 时不受影响。
        """
        resolver = build_session_resolver(
            self.sessions, self.trading_calendar, self._session_timezone()
        )
        instruments = list(getattr(self, "instruments", None) or [])
        underlyings: Dict[str, str] = {}
        for inst in instruments:
            if inst.asset_type != AssetType.Option:
                continue
            underlying = getattr(inst, "underlying_symbol", None)
            if underlying is not None and str(underlying).strip():
                underlyings[str(inst.symbol)] = str(underlying)
        resolver.set_option_underlyings(underlyings)
        resolver.set_active(
            [(str(inst.symbol), inst.asset_type) for inst in instruments]
        )
        return resolver

    def _configure_session_clamp(self, bundle: Any) -> None:
        """行情网关有 ``configure_session_clamp`` 钩子时开启收盘宽限钳制.

        钳制宽限 = ``day_close_delay`` − 5 秒(见 ``_SESSION_CLAMP_MARGIN_NS``),
        ``day_close_delay`` 不足 5 秒时宽限为 0(不钳制)。钩子同时把时段解析器交给
        网关的聚合器按交易时段分桶, 所以宽限为 0 时也调用; 同一个解析器记在
        ``_tick_bar_resolver``, 供策略预测 intrabar 临时点的标签。钩子失败只告警,
        会话照常运行(聚合器按绝对时间分桶, 收盘后宽限期内的 tick 进下一根 bar)。

        开启成功后向引擎注册日历修正回调(``_on_calendar_overrides``): 引擎按行情源
        交易日提示修正缺省日历后, 用基准解析器叠加累计修正重建解析器并重新调用
        钩子, 网关与引擎的日历保持同步。
        """
        self._tick_bar_resolver = None
        self._session_clamp_hook = None
        self._session_clamp_grace_ns = 0
        self._session_clamp_base_resolver = None
        gateway = getattr(bundle, "market_gateway", None)
        hook = getattr(gateway, "configure_session_clamp", None)
        if not callable(hook):
            return
        grace_ns = (
            int(getattr(self, "day_close_delay_ns", 0)) - _SESSION_CLAMP_MARGIN_NS
        )
        grace_ns = max(grace_ns, 0)
        try:
            resolver = self._session_clamp_resolver()
            hook(resolver, grace_ns)
            self._tick_bar_resolver = resolver
            self._session_clamp_hook = hook
            self._session_clamp_grace_ns = grace_ns
            self._session_clamp_base_resolver = resolver
        except Exception as exc:
            logger.warning(
                "行情网关开启收盘钳制失败（%s），收盘后宽限期内的 tick 不计入当日"
                "收盘 bar，会话继续运行；请检查 sessions/trading_calendar 配置，"
                "或行情网关的 configure_session_clamp 实现",
                exc,
                extra=self._runner_log_extra(phase="gateway"),
            )
            return
        self.engine.set_calendar_override_callback(self._on_calendar_overrides)

    def _on_calendar_overrides(self, added: Any, removed: Any) -> None:
        """引擎修正缺省日历后, 重建收盘钳制解析器并同步给网关与策略.

        在引擎事件处理线程上被调用(引擎持有 GIL)。基准解析器是开启钳制时构造的
        那个, 叠加引擎累计的 ``added`` / ``removed`` 得到新解析器: 重新交给网关
        钩子, 更新 ``_tick_bar_resolver`` 与各策略的 ``_framework_tick_bar_resolver``
        (策略用它预测 intrabar 临时点的标签)。失败只告警, 会话继续运行。
        """
        base = getattr(self, "_session_clamp_base_resolver", None)
        hook = getattr(self, "_session_clamp_hook", None)
        if base is None or not callable(hook):
            return
        try:
            resolver = base.with_calendar_adjustments(list(added), list(removed))
            hook(resolver, getattr(self, "_session_clamp_grace_ns", 0))
        except Exception as exc:
            logger.warning(
                "日历修正后重建收盘钳制解析器失败（%s），行情网关仍按修正前的日历"
                "分桶；请检查 sessions/trading_calendar 配置或行情网关的"
                "configure_session_clamp 实现",
                exc,
                extra=self._runner_log_extra(phase="gateway"),
            )
            return
        self._tick_bar_resolver = resolver
        for target in getattr(self, "_session_clamp_targets", ()):
            if "_framework_tick_bar_resolver" in getattr(target, "__dict__", {}):
                setattr(target, "_framework_tick_bar_resolver", resolver)

    def _configure_replay_lifecycle(self, bundle: Any) -> bool:
        """Replay 的交易日生命周期按回测语义, 返回数据结束时是否等末日结算.

        - 锚定首个回放事件(``first_event_ns() - 1``): 引擎按它所属交易日排程,
          该日盘前/开始交易在首个事件之前触发; 墙钟当日不排。
        - 最后事件已到其交易日收盘时, 引擎在最后事件后等该日收盘定时器结算、
          派发 on_after_trading 再自行结束会话(返回 ``True``, 有界计数不再在
          最后事件后中断); 否则末日不结算(同回测数据在盘中结束)。

        真实行情源不调用, 生命周期仍按墙钟。引擎或网关缺对应接口(替身)时跳过。
        """
        if not self._is_replay_market():
            return False
        gateway = bundle.market_gateway
        first_event_ns = getattr(gateway, "first_event_ns", None)
        last_event_ns = getattr(gateway, "last_event_ns", None)
        if not callable(first_event_ns) or not callable(last_event_ns):
            return False
        first = first_event_ns()
        last = last_event_ns()
        if first is not None and int(first) - 1 >= time.time_ns():
            # 引擎按 min(墙钟, 锚点) 排程: 锚点晚于墙钟时退回墙钟排程(已知限制),
            # 末日收盘定时器在未来、会话内到不了, 不设收尾以免空等。
            logger.warning(
                "replay 首个事件晚于当前时刻（回放的是未来时间的数据），交易日生命周期"
                "退回按墙钟排程，盘前/开始交易/日终结算与同数据回测不一致，数据结束时"
                "也不等待末日结算；如需与回测一致，请回放早于当前时刻的数据",
                extra=self._runner_log_extra(phase="gateway"),
            )
            return False
        if first is not None:
            self.engine._set_live_lifecycle_anchor(int(first) - 1)
        if last is not None:
            return bool(self.engine._set_live_replay_end(int(last)))
        return False

    def _await_replay_pushed(self, bundle: Any) -> None:
        """replay: engine.run() 之前等推送线程把事件全部推入 feed.

        replay 的生命周期定时器落在历史时刻, 按墙钟恒已到期; feed 暂空时引擎会
        先触发它们(末日收盘结算可能跑到当日行情之前)。推送是内存操作, 正常很快;
        超时只告警(会话照常开始, 生命周期可能与回测不一致)。
        """
        if not self._is_replay_market():
            return
        wait = getattr(bundle.market_gateway, "wait_until_pushed", None)
        if not callable(wait):
            return
        if not wait(_REPLAY_PUSH_WAIT_SECONDS):
            logger.warning(
                "replay 推送线程 %s 秒内未把行情全部推入，会话照常开始；"
                "交易日生命周期（盘前/日终结算）可能早于对应行情触发。"
                "请减少单次回放的数据量",
                _REPLAY_PUSH_WAIT_SECONDS,
                extra=self._runner_log_extra(phase="gateway"),
            )

    def _apply_bounded_event_limit(
        self,
        strategy: Any,
        total_events: int,
        slot_strategies: Sequence[Any] = (),
        await_day_close: bool = False,
    ) -> None:
        """让有界 live 会话在收到 ``total_events`` 个行情事件后自行结束.

        live 循环在 channel 空时返回 ``FeedAction::Wait`` 并无限循环
        (``src/data/feed.rs:358-366``), 而 ``Engine`` 未向 Python 暴露 ``stop()``。
        因此复用 ``duration`` 已验证的模式: 抛 ``KeyboardInterrupt``, 由 ``run()``
        的 ``except`` 接住并走正常收尾。

        此前 ``KeyboardInterrupt`` 沿 ``PipelineRunner::run()`` 冒泡到
        ``src/engine/python.rs`` 的 ``pipeline.run()`` ``Err`` 分支时会提前
        ``return``, 跳过紧随其后的会话收尾尾部窗口 flush(规格 5.3)。现已在
        ``Engine::run()`` 里识别 ``KeyboardInterrupt`` 并在继续传播前调用
        ``Engine::flush_window_tail`` 补上该 flush, 因此这条路径也会正确闭合
        尾部未满窗口(见 ``tests/test_window_live_replay.py``)。

        计数点选在框架入口 ``_on_bar_event_and_flush`` /
        ``_on_tick_event_and_flush``(Rust 调用点 ``src/engine/core.rs:1280`` 与
        ``:1334``): 这两个是每个事件必经之路, warmup 与
        ``_active_start_time_ns`` 预热过滤只影响用户的 ``on_bar``, 不影响这一层,
        因此计数精确。

        本机制不含具体 broker 语义: 任何在 ``GatewayBundle.metadata`` 中声明
        ``bounded_event_total`` 的 broker 都能复用。

        多 slot: Rust 对每个事件按 slot 0(主策略)→ slot 1..k 的顺序派发
        (``src/pipeline/stages/strategy.rs``)。计数放在主策略上(每个事件最先
        到它), 但中断要等**最后一个** slot 处理完第 N 个事件才抛——否则会话在
        主策略处理完最后一根 bar 时就结束, 后面的 slot 永远收不到它。

        replay 数据结束时最后事件已到其交易日收盘(``await_day_close=True``, 见
        ``_configure_replay_lifecycle``): 最后事件后不中断, 由引擎等该日收盘定时器
        结算并派发 on_after_trading 后自行结束(超时 5 秒告警并结束), 与回测一样
        触发末日日终。计数仍照常累计。

        :param slot_strategies: 按派发顺序排列的其余 slot 策略
        :param await_day_close: 最后事件后是否交给引擎等末日结算再结束
        """
        if total_events <= 0:
            return

        method_names = ("_on_bar_event_and_flush", "_on_tick_event_and_flush")
        state = {"count": 0}

        def _counting(original: Any) -> Any:
            def wrapped(event: Any, ctx: Any) -> Any:
                result = original(event, ctx)
                state["count"] += 1
                return result

            return wrapped

        def _stopping(original: Any) -> Any:
            def wrapped(event: Any, ctx: Any) -> Any:
                # 先处理完本事件再判断, 使第 N 个事件不被截断。
                result = original(event, ctx)
                if state["count"] >= total_events and not await_day_close:
                    raise KeyboardInterrupt(
                        f"bounded live session complete: {total_events} events"
                    )
                return result

            return wrapped

        for method_name in method_names:
            original = getattr(strategy, method_name, None)
            if original is not None:
                self._wrap_callback(strategy, method_name, _counting(original))
            # 最后一个有该入口的目标负责中断(只有主策略时就是它自己)。
            targets = [strategy, *slot_strategies]
            last = next(
                (t for t in reversed(targets) if getattr(t, method_name, None)),
                None,
            )
            if last is not None:
                self._wrap_callback(
                    last, method_name, _stopping(getattr(last, method_name))
                )

    def _apply_time_limit(self, strategy: Strategy, duration_str: str) -> None:
        """Inject time check into strategy methods."""
        import re

        # Parse duration
        duration_sec = 0
        match = re.match(r"^(\d+)([smh]?)$", duration_str)
        if match:
            val, unit = match.groups()
            val = int(val)
            if unit == "s" or unit == "":
                duration_sec = val
            elif unit == "m":
                duration_sec = val * 60
            elif unit == "h":
                duration_sec = val * 3600
        else:
            logger.warning(
                "Ignored invalid live duration format: %s",
                duration_str,
                extra=self._runner_log_extra(phase="live"),
            )
            return

        start_time = time.time()

        # 墙钟兜底(主路径): 把截止时刻下沉到引擎的等待循环, 使会话在行情停摆时
        # 也能到点结束。此前只有下面的回调 patch, 而它在无行情时永不触发 ——
        # 行情一停就挂死(见 512f74ed:docs/zh/meta/signal-ingestion-rfc.md 4.6)。
        self.engine.set_session_deadline_ns(
            int((start_time + duration_sec) * 1_000_000_000)
        )

        # 回调 patch(保留): 有行情时能更早地在事件边界处停下, 与上面互补。
        original_on_bar = strategy.on_bar

        def wrapped_on_bar(bar: Bar) -> None:
            if time.time() - start_time > duration_sec:
                raise KeyboardInterrupt(f"Duration {duration_str} reached")
            original_on_bar(bar)

        self._wrap_callback(strategy, "on_bar", wrapped_on_bar)

        # Patch on_tick if it exists/is overridden
        if hasattr(strategy, "on_tick"):
            original_on_tick = strategy.on_tick

            def wrapped_on_tick(tick: Any) -> None:
                if time.time() - start_time > duration_sec:
                    raise KeyboardInterrupt(f"Duration {duration_str} reached")
                original_on_tick(tick)

            self._wrap_callback(strategy, "on_tick", wrapped_on_tick)

    def _print_summary(self, stop_reason: str = "Manual Stop") -> None:
        try:
            results = self.engine.get_results()
            total_return_display = format_metric_value(
                "total_return_pct", results.metrics.total_return_pct
            )
            annualized_return_display = format_metric_value(
                "annualized_return", results.metrics.annualized_return
            )
            max_drawdown_display = format_metric_value(
                "max_drawdown_pct", results.metrics.max_drawdown_pct
            )
            win_rate_display = format_metric_value("win_rate", results.metrics.win_rate)
            summary_lines = [
                "=" * 50,
                f"TRADING SUMMARY ({stop_reason})",
                "=" * 50,
                f"Total Return: {total_return_display}",
                f"Annualized Return: {annualized_return_display}",
                f"Max Drawdown: {max_drawdown_display}",
                f"Sharpe Ratio: {results.metrics.sharpe_ratio:.4f}",
                f"Win Rate: {win_rate_display}",
                f"Total Trades: {len(results.trades)}",
            ]
            bridge = getattr(self, "_broker_event_bridge", None)
            if bridge is not None and hasattr(bridge, "dropped_event_counts"):
                # 局部 try/except: 计数是可观测性附加项, 不能让它的失败(或返回值
                # 格式不对, 例如非 dict-like)拖垮已经算好的收益率/回撤/成交数这些
                # 远更重要的摘要主体。格式化也必须在 try 内 —— else 只做不会失败
                # 的纯粹 append, 否则 counts.get(...) 抛出的 AttributeError 会跟
                # dropped_event_counts() 本身抛异常一样冒泡到最外层大 try。
                try:
                    counts = bridge.dropped_event_counts()
                    # 这几行是过滤/去重的可见性兜底: 日志会被降级淹没, 摘要不会。
                    # 三个计数在稳态下都会持续增长(计数点在 queue_event 入口、
                    # 早于去重, 而全量 sync 返回全账户数据 ⇒ 同一笔委托每轮
                    # 重复 +1), 都不是故障信号 —— 判断是否真有标的匹配问题看
                    # 下面点名的标的是不是本任务挂载的, 别看数值大小。
                    foreign_line = (
                        f"Dropped (foreign symbol): {counts.get('foreign_symbol', 0)}"
                    )
                    # 点名被挡的标的: 计数每轮 sync 重复累加, 单看数值分不清
                    # "账户里有别人的挂单"(预期)与"匹配把自己的回报挡掉了"
                    # (故障), 名单能让对接方一眼看出有没有自己挂载的标的。
                    blocked_symbols = (
                        bridge.dropped_foreign_symbol_names()
                        if hasattr(bridge, "dropped_foreign_symbol_names")
                        else set()
                    )
                    if blocked_symbols:
                        names = ", ".join(sorted(str(s) for s in blocked_symbols))
                        foreign_line += (
                            f" [{names}]"
                            " (若其中有本任务挂载的标的, 才说明标的匹配有问题)"
                        )
                    duplicate_line = (
                        f"Dropped (duplicate order): {counts.get('duplicate_order', 0)}"
                    )
                    foreign_task_line = (
                        f"Dropped (foreign task): {counts.get('foreign_task', 0)}"
                    )
                except Exception:
                    logger.debug(
                        "dropped_event_counts() failed or returned an unexpected"
                        " shape, skipping drop-count lines",
                        exc_info=True,
                        extra=self._runner_log_extra(phase="live"),
                    )
                else:
                    summary_lines.append(foreign_line)
                    summary_lines.append(duplicate_line)
                    summary_lines.append(foreign_task_line)
            summary_lines.append("=" * 50)

            # Print Current Positions if available
            if results.snapshots:
                last_snapshots = results.snapshots[-1][1]
                summary_lines.extend(["", "Current Positions:"])
                has_pos = False
                for s in last_snapshots:
                    if abs(s.quantity) > 0:
                        summary_lines.append(f"  {s.symbol}: {s.quantity}")
                        has_pos = True
                if not has_pos:
                    summary_lines.append("  (None)")

            logger.info(
                "%s",
                "\n".join(summary_lines),
                extra=self._runner_log_extra(phase="live"),
            )
        except Exception:
            logger.warning(
                "Failed to generate live trading summary",
                exc_info=True,
                extra=self._runner_log_extra(phase="live"),
            )
