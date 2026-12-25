import copy
import datetime as dt_module
import logging
import os
import re
import sys
import warnings
from dataclasses import asdict, dataclass, fields, replace
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
    TypedDict,
    Union,
    cast,
)

import numpy as np
import pandas as pd
from pydantic import ValidationError

from .. import akquant as _akquant_module
from ..akquant import (
    AssetType,
    Bar,
    DataFeed,
    Engine,
    Instrument,
    OptionMarginModel,
    SessionResolver,
    SettlementType,
    StopFlag,
    Tick,
    TradingSession,
)
from ..analyzer_plugin import AnalyzerManager, AnalyzerPlugin
from ..config import (
    BacktestConfig,
    RiskConfig,
    StrategyConfig,
    bare_slippage_error,
)
from ..data import ParquetDataCatalog
from ..feed_adapter import DEFAULT_INPUT_TIMEZONE, DataFeedAdapter, FeedSlice
from ..indicator_recording import (
    IndicatorRecorder,
    IndicatorSink,
    declare_plotted_indicators,
)
from ..indicator_script import Indicator, merge_indicators_into_slots
from ..log import build_log_extra, get_logger, has_configured_handler, register_logger
from ..normalize import (
    coerce_to_pandas,
    dataframe_to_arrays,
    resolve_columns,
    to_indicator_frame,
)
from ..order_rules import MarketRulesResolver, derive_price_limits
from ..params import unknown_param_message
from ..pre_trade import PreTradeCheck, validate_pre_trade_checks
from ..risk import apply_risk_config
from ..rules import (
    BrokerProfile,
    CNFuturesRules,
    CNOptionsRules,
    MarketRulesConfig,
    find_rule_table,
    resolve_broker_profile,
)
from ..rules.market import resolve_board, resolve_market
from ..rules.models import UNSET, InstrumentSpec, RuleSource, ValidationFlags
from ..rules.presets import expand_product_preset
from ..rules.resolver import InstrumentRuleResolver
from ..rules.snapshot import instrument_snapshot_from_spec
from ..rules.tables.cn_stock import CNStockPriceLimitTable
from ..schema import COLUMN_ALIASES
from ..sessions_config import (
    SessionsArg,
    SessionsMap,
    normalize_sessions,
    normalize_trading_calendar,
    parse_asset_type_name,
)
from ..strategy import (
    InstrumentAssetTypeName,
    InstrumentOptionMarginModelName,
    InstrumentOptionTypeName,
    InstrumentSettlementMode,
    InstrumentSnapshot,
    Strategy,
    StrategyConfigurationError,
    StrategyRuntimeConfig,
    ensure_run_info_untampered,
    instantiate_strategy,
    reconcile_strategy_id,
)
from ..strategy import (
    _legacy_init_arg_names as _legacy_init_arg_names_impl,
)
from ..strategy_framework_hooks import (
    _strategy_overrides_callback,
    collect_cross_section_timer_entries,
    configure_engine_lifecycle_dispatch,
    normalize_dual_stream_declaration,
)
from ..strategy_loader import resolve_strategy_input
from ..strategy_run_info import (
    EMPTY_RUN_INFO,
    freeze_run_info,
    reject_context_keys_shadowing_internals,
    reject_framework_context_keys,
)
from ..strategy_runtime_config import apply_strategy_runtime_config
from ..strategy_window import (
    configure_engine_window_subscriptions,
    freeze_window_subscriptions,
)
from ..trading_rules import (
    SOURCE_CHECKPOINT,
    SOURCE_EXPLICIT_DEFAULT,
    SOURCE_MARKET_DEFAULT,
    validate_default_sellable_after_days,
)
from ..utils.inspector import infer_warmup_period
from ..window_preload import apply_window_preload
from .fill_mode import FillMode
from .result import BacktestResult
from .tick_input import (
    aggregate_ticks_into_feed,
    normalize_market_input,
    parse_freq_to_interval_min,
)

_collect_cross_section_entries_impl = collect_cross_section_timer_entries
DEFAULT_TIMEZONE = "Asia/Shanghai"
_LEGACY_FILL_POLICY_DICT_MSG = (
    "fill_policy no longer accepts a dict. Use a FillMode object instead:\n"
    '  {"price_basis": "open"}                                   -> NextOpen()\n'
    '  {"price_basis": "close", "bar_offset": 0}                 -> CurrentClose()\n'
    '  {"price_basis": "close", "bar_offset": 0,\n'
    '   "temporal": "next_event"}                                -> '
    'CurrentClose(timer_fill_timing="deferred")\n'
    '  {"price_basis": "close", "bar_offset": 1}                 -> NextClose()\n'
    '  {"price_basis": "ohlc4"}                                  -> NextAverage()\n'
    '  {"price_basis": "hl2"}                                    -> NextHighLowMid()'
)
_RUNTIME_EXECUTION_MODE = getattr(cast(Any, _akquant_module), "ExecutionMode", None)
_RUNTIME_MODE_NEXT_OPEN = getattr(_RUNTIME_EXECUTION_MODE, "NextOpen", "next_open")
_RUNTIME_MODE_CURRENT_CLOSE = getattr(
    _RUNTIME_EXECUTION_MODE, "CurrentClose", "current_close"
)
_RUNTIME_MODE_NEXT_CLOSE = getattr(_RUNTIME_EXECUTION_MODE, "NextClose", "next_close")
_RUNTIME_MODE_NEXT_AVERAGE = getattr(
    _RUNTIME_EXECUTION_MODE, "NextAverage", "next_average"
)
_RUNTIME_MODE_NEXT_HIGH_LOW_MID = getattr(
    _RUNTIME_EXECUTION_MODE, "NextHighLowMid", "next_high_low_mid"
)


class BacktestStreamEvent(TypedDict):
    """Backtest stream event payload."""

    run_id: str
    seq: int
    ts: int
    event_type: str
    symbol: Optional[str]
    level: str
    payload: Dict[str, str]


class FillPolicy(TypedDict, total=False):
    """Unified fill semantics for price basis and temporal policy."""

    price_basis: str
    temporal: str
    bar_offset: int


class SlippagePolicy(TypedDict, total=False):
    """Per-order slippage semantics."""

    type: str
    value: float


SlippageInput = Union[SlippagePolicy, Dict[str, Any], None]


class CommissionPolicy(TypedDict, total=False):
    """Per-order commission semantics."""

    type: str
    value: float


def _normalize_commission_policy(
    commission_policy: Optional[Dict[str, Any]],
    *,
    scope: str,
) -> Optional[CommissionPolicy]:
    if commission_policy is None:
        return None
    if not isinstance(commission_policy, dict):
        raise TypeError(f"{scope} must be a dict when provided")
    raw_type = str(commission_policy.get("type", "percent")).strip().lower()
    if raw_type not in {"percent", "fixed", "per_unit"}:
        raise ValueError(f"{scope}.type must be one of: percent, fixed, per_unit")
    raw_value = commission_policy.get("value", 0.0)
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        raise ValueError(f"{scope}.value must be a number >= 0") from None
    if value < 0:
        raise ValueError(f"{scope}.value must be >= 0")
    return {"type": raw_type, "value": value}


def make_fill_policy(*args: object, **kwargs: object) -> "FillMode":
    """Raise TypeError; use FillMode objects (NextOpen(), CurrentClose(...)) instead."""
    raise TypeError(
        "make_fill_policy() has been removed. Use a FillMode object directly: "
        "NextOpen(), NextClose(), NextAverage(), NextHighLowMid(), "
        'CurrentClose(timer_fill_timing="immediate"|"deferred")'
    )


def _extract_strategy_log_context(
    strategy: Any,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Extract stable strategy identity fields for structured logs."""
    strategy_id = str(getattr(strategy, "_owner_strategy_id", "") or "").strip() or None
    symbol = None
    current_bar = getattr(strategy, "current_bar", None)
    current_tick = getattr(strategy, "current_tick", None)
    if current_bar is not None:
        symbol = str(getattr(current_bar, "symbol", "") or "").strip() or None
    elif current_tick is not None:
        symbol = str(getattr(current_tick, "symbol", "") or "").strip() or None
    return strategy_id, strategy_id, symbol


def _build_backtest_log_extra(
    *,
    phase: str,
    strategy: Optional[Any] = None,
    strategy_id: Optional[str] = None,
    slot: Optional[str] = None,
    symbol: Optional[str] = None,
) -> dict[str, Any]:
    """Build structured logging context for backtest/runtime log records."""
    if strategy is not None:
        (
            strategy_id_from_strategy,
            slot_from_strategy,
            symbol_from_strategy,
        ) = _extract_strategy_log_context(strategy)
        if strategy_id is None:
            strategy_id = strategy_id_from_strategy
        if slot is None:
            slot = slot_from_strategy
        if symbol is None:
            symbol = symbol_from_strategy
    return build_log_extra(
        phase=phase,
        strategy_id=strategy_id,
        slot=slot,
        symbol=symbol,
    )


def _prime_framework_cross_section_timers(
    strategies: Sequence[Strategy], engine: Any
) -> None:
    """Prime daily after-bar rebalance timers before the event loop starts."""
    add_timer = getattr(engine, "add_timer", None)
    if not callable(add_timer):
        return

    unique_timers: dict[str, int] = {}
    for current_strategy in strategies:
        entries = _collect_cross_section_entries_impl(current_strategy)
        if entries:
            current_strategy._framework_cross_section_timers_registered = True
        for timestamp_ns, payload in entries:
            unique_timers[payload] = int(timestamp_ns)

    for payload, timestamp_ns in sorted(
        unique_timers.items(),
        key=lambda item: (int(item[1]), item[0]),
    ):
        add_timer(timestamp_ns, payload)


@dataclass(frozen=True)
class ResolvedExecutionPolicy:
    """Resolved execution semantics for matching."""

    price_basis: str
    bar_offset: int
    temporal: str
    execution_mode: Any
    source: Literal["fill_policy", "legacy"]


@dataclass
class PreparedStreamRuntime:
    """Prepared stream runtime components shared by backtest/checkpoint resume."""

    stream_on_event: Optional[Callable[[BacktestStreamEvent], None]]
    indicator_stream_emitter: Optional[
        Callable[[str, Optional[str], str, Dict[str, str]], None]
    ]
    indicator_stream_point_interval: int
    indicator_stream_snapshot_interval: int
    event_stats_snapshot: Dict[str, Any]
    stream_progress_interval: int
    stream_equity_interval: int
    stream_batch_size: int
    stream_max_buffer: int
    stream_error_mode: str
    stream_mode: str
    user_stream_emitter: Callable[[Optional[str], str, Dict[str, str]], None]
    user_message_records: List[Dict[str, Any]]


_SUPPORTED_FILL_TEMPORAL: set[str] = {"same_cycle", "next_event"}


def _basis_offset_to_mode(price_basis: str, bar_offset: int) -> Any:
    """Map an already-validated (price_basis, bar_offset) pair to a mode enum.

    No validation, no raise: callers must pass a triple that FillMode._to_core()
    already produced (see FillMode/fill_mode_from_core for the legality rules).
    """
    if price_basis == "open":
        return _RUNTIME_MODE_NEXT_OPEN
    if price_basis == "close":
        return (
            _RUNTIME_MODE_CURRENT_CLOSE if bar_offset == 0 else _RUNTIME_MODE_NEXT_CLOSE
        )
    if price_basis == "ohlc4":
        return _RUNTIME_MODE_NEXT_AVERAGE
    return _RUNTIME_MODE_NEXT_HIGH_LOW_MID


def _resolve_execution_policy(
    execution_mode: Union[Any, str],
    timer_execution_policy: str,
    fill_policy: Optional[FillPolicy],
    logger: logging.Logger,
) -> ResolvedExecutionPolicy:
    resolved_execution_mode = execution_mode
    resolved_timer_policy = str(timer_execution_policy).strip().lower()
    resolved_price_basis = "open"
    resolved_bar_offset = 1
    resolved_source: Literal["fill_policy", "legacy"] = "legacy"
    if fill_policy is not None:
        if not isinstance(fill_policy, dict):
            raise TypeError("internal: fill_policy must be pre-translated to dict")
        resolved_price_basis = str(fill_policy["price_basis"])
        resolved_bar_offset = int(fill_policy["bar_offset"])
        resolved_timer_policy = str(fill_policy["temporal"])
        resolved_execution_mode = _basis_offset_to_mode(
            resolved_price_basis, resolved_bar_offset
        )
        resolved_source = "fill_policy"

    if isinstance(resolved_execution_mode, str):
        mode_text = str(resolved_execution_mode).strip()
        mode_raw = mode_text.split(".", 1)[-1] if "." in mode_text else mode_text
        mode_compact = mode_raw.replace(" ", "").replace("-", "_")
        mode_key = mode_compact.lower()
        mode_map = {
            "open": (_RUNTIME_MODE_NEXT_OPEN, "open", 1),
            "close": (_RUNTIME_MODE_CURRENT_CLOSE, "close", 0),
            "next_open": (_RUNTIME_MODE_NEXT_OPEN, "open", 1),
            "nextopen": (_RUNTIME_MODE_NEXT_OPEN, "open", 1),
            "current_close": (_RUNTIME_MODE_CURRENT_CLOSE, "close", 0),
            "currentclose": (_RUNTIME_MODE_CURRENT_CLOSE, "close", 0),
            "next_close": (_RUNTIME_MODE_NEXT_CLOSE, "close", 1),
            "nextclose": (_RUNTIME_MODE_NEXT_CLOSE, "close", 1),
            "next_average": (_RUNTIME_MODE_NEXT_AVERAGE, "ohlc4", 1),
            "nextaverage": (_RUNTIME_MODE_NEXT_AVERAGE, "ohlc4", 1),
            "next_high_low_mid": (_RUNTIME_MODE_NEXT_HIGH_LOW_MID, "hl2", 1),
            "nexthighlowmid": (_RUNTIME_MODE_NEXT_HIGH_LOW_MID, "hl2", 1),
            "ohlc4": (_RUNTIME_MODE_NEXT_AVERAGE, "ohlc4", 1),
            "hl2": (_RUNTIME_MODE_NEXT_HIGH_LOW_MID, "hl2", 1),
        }
        mode_tuple = mode_map.get(mode_key)
        if not mode_tuple:
            logger.warning(
                "Unknown execution mode '%s', defaulting to NextOpen",
                resolved_execution_mode,
            )
            mode_tuple = (_RUNTIME_MODE_NEXT_OPEN, "open", 1)
        resolved_mode_enum, mapped_basis, mapped_offset = mode_tuple
        if fill_policy is None:
            resolved_price_basis = mapped_basis
            resolved_bar_offset = mapped_offset
    else:
        resolved_mode_enum = resolved_execution_mode
        if fill_policy is None:
            reverse_mode_map = {
                _RUNTIME_MODE_NEXT_OPEN: ("open", 1),
                _RUNTIME_MODE_CURRENT_CLOSE: ("close", 0),
                _RUNTIME_MODE_NEXT_CLOSE: ("close", 1),
                _RUNTIME_MODE_NEXT_AVERAGE: ("ohlc4", 1),
                _RUNTIME_MODE_NEXT_HIGH_LOW_MID: ("hl2", 1),
            }
            mapped_basis, mapped_offset = reverse_mode_map.get(
                resolved_mode_enum, ("open", 1)
            )
            resolved_price_basis = mapped_basis
            resolved_bar_offset = mapped_offset

    if resolved_timer_policy not in _SUPPORTED_FILL_TEMPORAL:
        raise ValueError(
            "timer_execution_policy must be one of: same_cycle, next_event"
        )

    return ResolvedExecutionPolicy(
        price_basis=resolved_price_basis,
        bar_offset=resolved_bar_offset,
        temporal=resolved_timer_policy,
        execution_mode=resolved_mode_enum,
        source=resolved_source,
    )


def _raise_if_legacy_execution_policy_used(
    *, legacy_mode_used: bool, legacy_timer_used: bool, api_name: str
) -> None:
    if not (legacy_mode_used or legacy_timer_used):
        return
    raise ValueError(
        f"{api_name} no longer accepts execution_mode/timer_execution_policy; "
        "please use fill_policy"
    )


def _index_to_local_trading_days(
    index: pd.DatetimeIndex, timezone: str
) -> pd.DatetimeIndex:
    local_index = index
    if local_index.tz is None:
        local_index = local_index.tz_localize("UTC")
    return cast(pd.DatetimeIndex, local_index.tz_convert(timezone))


def _parse_runtime_boundary_timestamp(
    value: Union[str, Any, pd.Timestamp], timezone: str
) -> pd.Timestamp:
    """Interpret naive runtime boundaries in the configured strategy timezone."""
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return cast(pd.Timestamp, timestamp.tz_localize(timezone))
    return timestamp


def _boundary_timestamp_to_utc_ns(
    value: Union[str, Any, pd.Timestamp], timezone: str
) -> int:
    timestamp = _parse_runtime_boundary_timestamp(value, timezone)
    return int(timestamp.tz_convert("UTC").value)


def _filter_datetime_index_frame_by_runtime_window(
    frame: pd.DataFrame,
    start_time: Optional[Union[str, Any]],
    end_time: Optional[Union[str, Any]],
    timezone: str,
) -> pd.DataFrame:
    """Filter a datetime-indexed frame using runtime boundaries.

    Naive frame indices and naive runtime boundaries are both interpreted in the
    configured strategy timezone (default Asia/Shanghai).
    """
    if frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
        return frame
    compare_index = frame.index
    if compare_index.tz is None:
        compare_index = compare_index.tz_localize(timezone or DEFAULT_INPUT_TIMEZONE)
    mask = pd.Series(True, index=frame.index)
    if start_time is not None:
        start_ts = _parse_runtime_boundary_timestamp(start_time, timezone)
        mask &= compare_index >= start_ts
    if end_time is not None:
        end_ts = _parse_runtime_boundary_timestamp(end_time, timezone)
        mask &= compare_index <= end_ts
    return cast(pd.DataFrame, frame.loc[mask.to_numpy()])


# 已搬入 akquant.sessions_config；保留旧私有名供本模块与既有调用方使用。
_normalize_trading_calendar = normalize_trading_calendar


_EPOCH_DATE = dt_module.date(1970, 1, 1)
_UNITS_PER_DAY = {
    "s": 86_400,
    "ms": 86_400_000,
    "us": 86_400_000_000,
    "ns": 86_400_000_000_000,
}


def _local_wall_units(index: pd.DatetimeIndex) -> Tuple[np.ndarray, int]:
    """本地挂钟时间的整数值与每日单位数：带时区的索引去掉时区，naive 按字面值."""
    if index.tz is not None:
        index = index.tz_localize(None)
    values = np.asarray(index.to_numpy())
    unit = np.datetime_data(values.dtype)[0]
    return values.view(np.int64), _UNITS_PER_DAY[unit]


def _is_local_midnight(ts: Any) -> bool:
    """单个时间戳是否为其所在时区的本地 0 点；NaT 为 False."""
    if ts is pd.NaT or ts is None:
        return False
    wall = ts.tz_localize(None) if ts.tzinfo is not None else ts
    return bool(wall == wall.normalize())


def _local_midnight_only(index: pd.DatetimeIndex) -> bool:
    """全部时间戳都是本地 0 点（只有日期的数据）.

    ``index`` 须已转到引擎时区；naive 索引按其字面值判断。含 NaT 时返回 False。
    首元素不是 0 点即返回（日内与 15:00 日线的常见情形）；按本地挂钟整数取模判断，
    不调用 ``normalize``（当日 0 点因夏令时不存在时它会报错）。
    """
    if len(index) == 0 or not _is_local_midnight(index[0]) or index.hasnans:
        return False
    wall, per_day = _local_wall_units(index)
    return bool((wall % per_day == 0).all())


def _aware_first_not_local_midnight(raw: Any, timezone: str) -> bool:
    """已带时区的时间来源：首元素为 NaT 或不是引擎时区本地 0 点时为真.

    为真时 ``_local_midnight_only`` 必为 False，可跳过整列转换。naive 与非 datetime
    来源返回 False（交给原路径：naive 按引擎时区本地化，夏令时跳变点会前移）。
    """
    if not isinstance(getattr(raw, "dtype", None), pd.DatetimeTZDtype):
        return False
    if len(raw) == 0:
        return False
    first = raw.iloc[0] if isinstance(raw, pd.Series) else raw[0]
    if first is pd.NaT:
        return True
    return not _is_local_midnight(pd.Timestamp(first).tz_convert(timezone))


def _activate_session_symbols(
    resolver: Any,
    symbols: Iterable[str],
    asset_type_of: Callable[[str], Any],
    known_asset_types: Optional[Dict[str, Any]] = None,
    *,
    underlying_of: Callable[[str], Optional[str]],
    known_underlyings: Optional[Dict[str, Optional[str]]] = None,
) -> Tuple[Any, ...]:
    """把将注册为合约的标的设为解析器的在用标的，并下发期权→标的映射.

    须与引擎 ``ensure_session_resolver`` 的在用集合（全部已登记合约）一致：只有日期
    的数据改写到会话级收盘 ``session_day_end``，它取所有在用时段表收盘的最大值。
    ``known_asset_types`` 给出已知资产类型的标的（如存档里已有的合约），其余按
    ``asset_type_of`` 解析。

    期权→标的映射口径同引擎：在用标的中资产类型为期权、标的代码非空的合约。
    ``known_underlyings`` 与 ``known_asset_types`` 对应（存档合约的标的），其余按
    ``underlying_of`` 解析。商品期权据此跟随标的期货的时段表，否则预检（带时刻
    日线的识别、只有日期数据的改写）会按 CN_OPTION 判断，与引擎不一致。

    返回本次在用配置的签名（标的、资产类型与期权→标的映射），供收盘缓存作键。
    """
    known = known_asset_types or {}
    known_u = known_underlyings or {}
    pairs: List[Tuple[str, Any]] = []
    underlyings: Dict[str, str] = {}
    for sym in dict.fromkeys(str(s) for s in symbols):
        in_known = sym in known
        asset_type = known[sym] if in_known else asset_type_of(sym)
        pairs.append((sym, asset_type))
        if asset_type != AssetType.Option:
            continue
        underlying = known_u.get(sym) if in_known else underlying_of(sym)
        if underlying is not None and underlying.strip():
            underlyings[sym] = underlying
    resolver.set_option_underlyings(underlyings)
    resolver.set_active(pairs)
    return (
        tuple((sym, str(asset_type)) for sym, asset_type in pairs),
        tuple(sorted(underlyings.items())),
    )


def _merge_saved_session_config(
    engine: Any,
    sessions: Optional[SessionsMap],
    trading_calendar: Optional[List[dt_module.date]],
    logger: Any,
) -> Tuple[Optional[SessionsMap], Optional[List[dt_module.date]]]:
    """续跑的时段配置：未传的一项沿用存档；传入且与存档不一致时以传入为准并告警一次."""
    saved_sessions, saved_calendar = engine.session_config
    differs: List[str] = []
    if sessions is None:
        sessions = saved_sessions
    elif sessions != saved_sessions:
        differs.append("sessions")
    if trading_calendar is None:
        trading_calendar = saved_calendar
    elif list(trading_calendar) != list(saved_calendar or []):
        differs.append("trading_calendar")
    if differs:
        logger.warning(
            "run_from_checkpoint 传入的 %s 与存档不一致，以本次传入为准"
            "（续跑段的交易日划分、收盘结算时刻可能与存档前不同）",
            "、".join(differs),
        )
    return sessions, trading_calendar


def _merge_risk_config(
    base: Optional[RiskConfig],
    risk_config: Optional[Union[Dict[str, Any], RiskConfig]],
    logger: Any,
    log_extra: Dict[str, Any],
) -> Optional[RiskConfig]:
    """在 ``base`` 上叠加 ``risk_config``（对象取非 None 字段，dict 按键覆盖）.

    ``base`` 会被原地修改（与历史行为一致）；``base`` 为 None 且有覆盖时从
    ``RiskConfig()`` 起步。
    """
    current = base
    if risk_config:
        if current is None:
            current = RiskConfig()
        if isinstance(risk_config, RiskConfig):
            for field in risk_config.__dataclass_fields__:
                val = getattr(risk_config, field)
                if val is not None:
                    setattr(current, field, val)
        elif isinstance(risk_config, dict):
            for k, v in risk_config.items():
                if hasattr(current, k):
                    setattr(current, k, v)
                else:
                    logger.warning("Unknown risk config key: %s", k, extra=log_extra)
    return current


# 生成开跑前账户视图时合并风控配置用: 未知键的告警留给正式那次合并去报。
_PRESTART_LOGGER = logging.getLogger("akquant.backtest.prestart")
_PRESTART_LOGGER.addHandler(logging.NullHandler())
_PRESTART_LOGGER.propagate = False


def _attach_prestart_account_view(strategies: Sequence[Any], engine: Any) -> None:
    """把开跑前的账户视图挂到各策略上, 供 ``on_start`` / ``on_resume`` 读账户.

    这两个回调早于第一个行情事件, 策略上还没有引擎上下文。视图由引擎按此刻的
    资金与持仓生成, 只用于读取; 第一个行情事件到来后读数改走引擎绑定的上下文。

    :param strategies: 主策略与各槽位策略
    :param engine: 已设好资金(恢复时已还原持仓)的引擎; 没有该方法的替身引擎跳过
    """
    build = getattr(engine, "prestart_context", None)
    if not callable(build):
        return
    view = build()
    for strategy in strategies:
        strategy._framework_prestart_ctx = view


def _build_prestart_view_engine(
    initial_cash: float,
    config: Optional[BacktestConfig],
    risk_config: Optional[Union[Dict[str, Any], RiskConfig]],
) -> Engine:
    """建一个只带初始资金与风控配置的引擎, 专供生成开跑前的账户视图.

    全新回测里 ``on_start`` 早于正式引擎的创建(数据加载要先拿到 ``on_start``
    里的订阅), 所以单独建一个。风控配置决定账户类型与可买资金的安全垫, 按与
    正式引擎相同的规则合并; 合并在副本上做, 不动调用方传入的配置对象。

    :param initial_cash: 初始资金
    :param config: 回测配置
    :param risk_config: 入口传入的风控配置
    :return: 只用于生成视图的引擎
    """
    engine = Engine()
    engine.set_cash(float(initial_cash))
    base: Optional[RiskConfig] = None
    if config and config.strategy_config and config.strategy_config.risk:
        base = copy.deepcopy(config.strategy_config.risk)
    merged = _merge_risk_config(base, risk_config, _PRESTART_LOGGER, {})
    if merged:
        apply_risk_config(engine, merged)
    return engine


def _risk_config_snapshot(
    risk_config: Optional[RiskConfig],
) -> Optional[Dict[str, Any]]:
    """已应用风控配置的可序列化快照；未配置风控时为 None."""
    if risk_config is None:
        return None
    return asdict(risk_config)


def _restore_risk_config(saved: Any) -> Optional[RiskConfig]:
    """用存档快照重建 ``RiskConfig``；快照缺失或不是 dict 时为 None（旧存档）."""
    if not isinstance(saved, dict):
        return None
    known = {f.name for f in fields(RiskConfig)}
    return RiskConfig(**{k: v for k, v in saved.items() if k in known})


def _resolve_resume_timezone(
    explicit: Any, saved_config: Dict[str, Any], logger: Any
) -> str:
    """续跑的时区：未传沿用存档；传入且与存档不一致时以传入为准并告警一次."""
    saved = saved_config.get("timezone")
    saved_name = str(saved) if saved else None
    if not explicit:
        return saved_name or DEFAULT_TIMEZONE
    name = str(explicit)
    if saved_name is not None and name != saved_name:
        logger.warning(
            "run_from_checkpoint 传入的 timezone=%r 与存档的 %r 不一致，以本次传入为准"
            "（续跑段的交易日划分、默认时段表与收盘结算时刻可能与存档前不同；"
            "要沿用存档请不传 timezone）",
            name,
            saved_name,
        )
    return name


def _resolve_resume_risk_config(
    config: Optional[BacktestConfig],
    risk_config: Optional[Union[Dict[str, Any], RiskConfig]],
    saved_config: Dict[str, Any],
    logger: Any,
    log_extra: Dict[str, Any],
) -> Optional[RiskConfig]:
    """续跑的风控配置.

    - 给了 ``config.strategy_config.risk`` 时以它为底，叠加规则同
      :func:`run_backtest`；
    - 否则 ``risk_config`` 为 ``RiskConfig`` 对象时整体替换存档（与存档无关）；
    - 否则 ``risk_config`` 为 dict 时按键叠加在存档快照上（未给的键沿用存档）；
    - 都没给时用存档快照；存档也没有（旧存档或存档时未传 ``config=``）时为
      None，保持引擎默认。

    结果与存档不一致时告警一次。
    """
    saved_dict = saved_config.get("risk_config")
    base: Optional[RiskConfig] = None
    if config and config.strategy_config and config.strategy_config.risk:
        base = config.strategy_config.risk
    elif not isinstance(risk_config, RiskConfig):
        base = _restore_risk_config(saved_dict)
    resolved = _merge_risk_config(base, risk_config, logger, log_extra)
    if (
        isinstance(saved_dict, dict)
        and resolved is not None
        and _risk_config_snapshot(resolved)
        != _risk_config_snapshot(_restore_risk_config(saved_dict))
    ):
        logger.warning(
            "run_from_checkpoint 传入的风控配置（risk_config/config）与存档不一致，"
            "以本次传入为准（账户模式、融资融券利率、强平开关等可能与存档前不同；"
            "要沿用存档请不传 risk_config）",
            extra=log_extra,
        )
    return resolved


def _saved_session_asset_types(strategy_instance: Any) -> Dict[str, Any]:
    """存档策略里已登记合约的资产类型（取自 ``_instrument_snapshots``）.

    无法识别的资产类型记为 None，解析器按全天连续处理，与引擎对非股票/基金/
    期货/期权合约的处理一致。
    """
    names = {
        "stock": AssetType.Stock,
        "futures": AssetType.Futures,
        "fund": AssetType.Fund,
        "option": AssetType.Option,
    }
    out: Dict[str, Any] = {}
    snapshots = getattr(strategy_instance, "_instrument_snapshots", None) or {}
    for sym, snap in dict(snapshots).items():
        try:
            out[str(sym)] = names[
                _parse_asset_type_name(getattr(snap, "asset_type", None))
            ]
        except (KeyError, ValueError, TypeError):
            out[str(sym)] = None
    return out


def _saved_session_underlyings(strategy_instance: Any) -> Dict[str, Optional[str]]:
    """存档策略里已登记合约的标的代码（取自 ``_instrument_snapshots``，无则 None）."""
    out: Dict[str, Optional[str]] = {}
    snapshots = getattr(strategy_instance, "_instrument_snapshots", None) or {}
    for sym, snap in dict(snapshots).items():
        raw = getattr(snap, "underlying_symbol", None)
        out[str(sym)] = None if raw is None else str(raw)
    return out


def _next_local_midnights_ns(day_numbers: Sequence[int], timezone: str) -> np.ndarray:
    """各日序号（距 1970-01-01 的天数）的次日本地 0 点（UTC 纳秒），整批换算.

    逐日 ``pd.Timestamp(...).tz_localize`` 单次约 18 微秒，长区间日线回测里占到总
    耗时的三成；整批换算每日约 0.1 微秒。次日 0 点因夏令时不存在时与逐日写法一样
    抛 ``ValueError``。
    """
    naive = (np.asarray(day_numbers, dtype=np.int64) + 1).astype("datetime64[D]")
    localized = pd.DatetimeIndex(naive).tz_localize(timezone)
    return localized.as_unit("ns").astype(np.int64).to_numpy()


def _date_only_close_ns(
    resolver: Any,
    day: dt_module.date,
    timezone: str,
    next_midnight: Optional[int] = None,
) -> int:
    """会话级收盘时刻（UTC 纳秒，同日所有标的相同）；落在次日 0 点时减 1ns.

    同日所有标的改写到同一时刻，日线才在同一个切片里：按标的各自收盘改写时，
    混合时段表（如股票 15:00 与国债期货 15:15）会把一天拆成两个切片。
    ``next_midnight`` 为已算好的次日本地 0 点（UTC 纳秒），不传时现算。
    """
    end = int(resolver.session_day_end(day))
    if next_midnight is None:
        next_midnight = int(
            pd.Timestamp(day + dt_module.timedelta(days=1)).tz_localize(timezone).value
        )
    return end - 1 if end == next_midnight else end


class _DateOnlyRewriter:
    """一次运行内只有日期数据的改写：会话级收盘时刻，遇非交易日日期告警一次.

    收盘时刻跨标的共享缓存：会话级收盘只取决于日期与解析器的在用配置（在用标的及
    其时段表、期权→标的映射），缓存按 ``在用配置编号 → {日序号: 收盘}`` 存放。在用
    配置须经 :meth:`activate` 设置：签名不同的配置分到不同编号，改了在用标的不会
    命中旧值（签名可能含上千个标的，只在设置时哈希一次，查缓存用整数编号）。
    """

    def __init__(
        self,
        resolver: Any,
        timezone: str,
        logger: Any,
        *,
        warn_non_session_day: bool = True,
    ) -> None:
        """绑定解析器、引擎时区与告警用 logger；在用标的经 :meth:`activate` 设置.

        ``warn_non_session_day=False``：未传 ``trading_calendar`` 的回测里，数据出现
        过行情的日期随后会并入交易日历（见 ``_calendar_adjustments_from_data``），
        不存在“数据落在非交易日”的情况，不告警。
        """
        self.resolver = resolver
        self.timezone = timezone
        self._logger = logger
        self._warned = not warn_non_session_day
        self._active_ids: Dict[Any, int] = {}
        self._active_id = -1  # 未经 activate：解析器按构造时的在用配置
        self._close_cache: Dict[int, Dict[int, int]] = {}

    def activate(
        self,
        symbols: Iterable[str],
        asset_type_of: Callable[[str], Any],
        known_asset_types: Optional[Dict[str, Any]] = None,
        *,
        underlying_of: Callable[[str], Optional[str]],
        known_underlyings: Optional[Dict[str, Optional[str]]] = None,
    ) -> None:
        """设置解析器在用标的（同 ``_activate_session_symbols``）并更新缓存键."""
        signature = _activate_session_symbols(
            self.resolver,
            symbols,
            asset_type_of,
            known_asset_types,
            underlying_of=underlying_of,
            known_underlyings=known_underlyings,
        )
        self._active_id = self._active_ids.setdefault(signature, len(self._active_ids))

    def close_ns(self, day: dt_module.date) -> int:
        """``day`` 的会话级收盘（UTC 纳秒）；``day`` 不是交易日时首次告警."""
        return self._close_by_day_number((day - _EPOCH_DATE).days, day)

    def close_ns_for_day_numbers(self, day_numbers: Sequence[int]) -> np.ndarray:
        """按日序号（距 1970-01-01 的天数）批量求会话级收盘，顺序即求值顺序."""
        numbers = [int(n) for n in day_numbers]
        cache = self._close_cache.setdefault(self._active_id, {})
        missing = [n for n in dict.fromkeys(numbers) if n not in cache]
        midnights: Dict[int, int] = {}
        if len(missing) > 1:
            try:
                midnights = dict(
                    zip(
                        missing,
                        _next_local_midnights_ns(missing, self.timezone).tolist(),
                    )
                )
            except ValueError:
                # 某日的次日 0 点因夏令时不存在：退回逐日求值，在该日照常报错
                midnights = {}
        return np.array(
            [
                self._close_by_day_number(n, next_midnight=midnights.get(n))
                for n in numbers
            ],
            dtype=np.int64,
        )

    def _close_by_day_number(
        self,
        number: int,
        day: Optional[dt_module.date] = None,
        next_midnight: Optional[int] = None,
    ) -> int:
        cache = self._close_cache.setdefault(self._active_id, {})
        cached = cache.get(number)
        if cached is not None:
            return cached
        if day is None:
            day = _EPOCH_DATE + dt_module.timedelta(days=number)
        if not self._warned and not self.resolver.is_session_day(day):
            self._warned = True
            self._logger.warning(
                "只有日期的数据含非交易日 %s（按会话交易日历），该日数据改写到当日"
                "收盘时刻后会归入下一交易日；请检查数据日期或 trading_calendar"
                "（同类情况不再提示）",
                day.isoformat(),
            )
        value = _date_only_close_ns(self.resolver, day, self.timezone, next_midnight)
        cache[number] = value
        return value


_INTERVAL_UNKNOWN = np.iinfo(np.int64).min
_ONE_DAY_NS = 86_400_000_000_000
# 相邻 bar 间隔不小于该值才视为“像日线”（容忍夏令时等 1h 级偏差）
_DAILY_GAP_MIN_NS = 20 * 3_600_000_000_000


class _StampedDailyInferrer:
    """识别打在非 0 点时刻、未声明 freq 的日线及更长周期 K 线，并为它们补 bar 区间.

    判据：同一标的至少 2 根、相邻时间戳间隔不小于 20 小时、没有本地 0 点的行，且
    出现过的每个时刻都不落在连续竞价（各根的时刻不必相同，如半日市提前收盘）。

    这类数据没有 bar 区间，按“时间戳前 1ns”判时段；时刻落在收盘集合竞价等非连续
    竞价时段时，这根 bar 会被判为该时段（``ctx.session``、``is_market_open()`` 随之
    变化），并按该时段撮合：市价单按这根 bar 的收盘价而非开盘价成交。识别到后按与
    只有日期数据相同的口径补区间起点（``时间戳 − 24h``），撮合与显式传 ``freq``
    一致；一次运行只告警一次，建议调用方显式声明周期。
    """

    def __init__(
        self,
        resolver: Any,
        timezone: str,
        asset_type_of: Callable[[str], Any],
        logger: Any,
    ) -> None:
        """绑定解析器（须已 set_active）、引擎时区、资产类型解析与 logger."""
        self.resolver = resolver
        self.timezone = timezone
        self.asset_type_of = asset_type_of
        self._logger = logger
        self._warned = False

    def starts_for(
        self,
        symbols: Any,
        ts_ns: Any,
        unknown: Any = None,
        *,
        symbol: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """按标的补带时刻日线的区间起点；没有任何命中时返回 None.

        ``symbols`` 是逐行标的名，单标的数据传 None 并用 ``symbol`` 指定；``unknown``
        是需要补区间的行掩码，缺省为全部行。命中的行填 ``时间戳 − 24h``，未命中的行
        填 ``_INTERVAL_UNKNOWN``。
        """
        ts = np.asarray(ts_ns, dtype=np.int64)
        count = len(ts)
        if count == 0:
            return None
        mask = (
            np.ones(count, dtype=bool)
            if unknown is None
            else np.asarray(unknown, dtype=bool)
        )
        if not bool(mask.any()):
            return None
        out = np.full(count, _INTERVAL_UNKNOWN, dtype=np.int64)
        hit = False
        for group_symbol, rows in self._groups(symbols, symbol, count):
            rows = rows[mask[rows]]
            if len(rows) < 2:
                continue
            starts = self._detect(group_symbol, ts[rows])
            if starts is None:
                continue
            out[rows] = starts
            hit = True
        return out if hit else None

    @staticmethod
    def _groups(
        symbols: Any, symbol: Optional[str], count: int
    ) -> List[Tuple[Optional[str], np.ndarray]]:
        """按标的切出行号；``symbols`` 为 None 时视为单序列."""
        if symbols is None:
            return [(symbol, np.arange(count))]
        sym_arr = np.asarray(symbols, dtype=object)
        if len(sym_arr) != count:
            return []
        codes, uniques = pd.factorize(sym_arr, sort=False)
        # 一次稳定排序切出各标的的行号：逐标的做 codes == code 是 O(行数 × 标的数)
        order = np.argsort(codes, kind="stable")
        sorted_codes = codes[order]
        bounds = np.flatnonzero(np.diff(sorted_codes)) + 1
        groups: List[Tuple[Optional[str], np.ndarray]] = []
        for rows in np.split(order, bounds):
            code = int(codes[rows[0]])
            groups.append((None if code < 0 else str(uniques[code]), rows))
        return groups

    def _detect(self, symbol: Optional[str], ts: np.ndarray) -> Optional[np.ndarray]:
        """一组时间戳若像带时刻的日线，返回逐行 ``ts − 24h``；否则 None."""
        if len(ts) < 2:
            return None
        ts = np.asarray(ts, dtype=np.int64)
        if int(np.diff(np.sort(ts)).min()) < _DAILY_GAP_MIN_NS:
            return None
        local = (
            pd.DatetimeIndex(ts.astype("datetime64[ns]"))
            .tz_localize("UTC")
            .tz_convert(self.timezone)
        )
        # 按本地挂钟整数取模求时刻，不调用 normalize（慢，且当日 0 点因夏令时
        # 不存在时会报错）
        wall, per_day = _local_wall_units(local)
        tod = wall % per_day
        # 各根的时刻不必相同（半日市提前收盘等）：相邻间隔已保证不是日内数据。
        # 含本地 0 点的不补：0 点的 bar 归前一日，补 24h 会把它算到前一交易日。
        times, first_rows = np.unique(tod, return_index=True)
        if int(times[0]) == 0:
            return None
        # 每个时刻取首次出现的那根判时段，全部不在连续竞价才补：有时刻落在连续竞价
        # 时，要么按时刻撮合本来就对（期货日盘 15:00），要么是稀疏的日内数据（一根
        # 夜盘加一根盘中），补了会把它们的真实时段盖掉
        asset_type = self.asset_type_of(str(symbol))
        for row in first_rows.tolist():
            try:
                _, session = self.resolver.resolve_instant(
                    str(symbol), int(ts[row]) - 1, asset_type
                )
            except Exception:
                return None
            if session == TradingSession.Continuous:
                return None
        hit = int(first_rows[0])
        if not self._warned:
            self._warned = True
            self._logger.warning(
                "标的 %s 的数据看起来是打在 %s%s的日线（或更长周期的 K 线），"
                "但未传 freq：已按时间戳−24h 补 bar 区间，撮合与传 freq 一致"
                '（建议显式传 freq="1d" 等声明周期；同类情况不再提示）',
                symbol,
                local[hit].strftime("%H:%M"),
                " 等时刻" if len(times) > 1 else " ",
            )
        return ts - _ONE_DAY_NS


@dataclass(frozen=True)
class _BarPeriod:
    """``freq`` 声明的 bar 周期.

    ``calendar`` 为假时 ``ns`` 是固定长度，区间起点 = 时间戳 − ``ns``。为真时是
    日历周期（周、月、季、年）：同一品种里区间起点取上一根的时间戳，``ns`` 只是
    该品种第一根用的名义长度。
    """

    ns: int
    calendar: bool = False


def _calendar_interval_starts(
    ts_ns: Any, symbols: Optional[Any], first_ns: int
) -> np.ndarray:
    """日历周期的区间起点：同品种里比本行早的最近一个时间戳，第一根取 ts − 名义长度.

    “上一根”按品种分别取（``symbols`` 为 None 视为单一品种），按时间排序后取，与
    行情源投递前按时间排序一致；同一品种同一时间戳的重复行照旧都保留，共用同一个
    更早的时间戳作起点（起点必须早于终点）。
    """
    ts = np.asarray(ts_ns, dtype=np.int64)
    n = len(ts)
    if n == 0:
        return ts.copy()
    if symbols is None:
        codes = np.zeros(n, dtype=np.int64)
    else:
        codes = pd.factorize(np.asarray(symbols, dtype=object), sort=False)[0]
    order = np.lexsort((ts, codes))
    sorted_ts = ts[order]
    sorted_codes = codes[order]
    new_run = np.ones(n, dtype=bool)
    new_run[1:] = (sorted_codes[1:] != sorted_codes[:-1]) | (
        sorted_ts[1:] != sorted_ts[:-1]
    )
    run_ts = sorted_ts[new_run]
    run_codes = sorted_codes[new_run]
    run_starts = run_ts - int(first_ns)
    same_symbol = run_codes[1:] == run_codes[:-1]
    run_starts[1:] = np.where(same_symbol, run_ts[:-1], run_starts[1:])
    out = np.empty(n, dtype=np.int64)
    out[order] = run_starts[np.cumsum(new_run) - 1]
    return out


def _bar_interval_starts(
    ts_ns: np.ndarray,
    *,
    date_only: bool,
    period: Optional[_BarPeriod],
    symbols: Optional[Any] = None,
    symbol: Optional[str] = None,
    fixer: Optional[_StampedDailyInferrer] = None,
) -> Optional[np.ndarray]:
    """Bar 区间起点.

    日历周期按同品种上一根取（只有日期的数据先已改写到收盘时刻）；只有日期的
    数据取 24h 前，声明了固定周期取 ts−周期；都没有时交给带时刻日线的识别器补，
    仍未知为 None。
    """
    if period is not None and period.calendar:
        return _calendar_interval_starts(ts_ns, symbols, period.ns)
    if date_only:
        return ts_ns.astype(np.int64) - _ONE_DAY_NS
    if period is not None:
        return ts_ns.astype(np.int64) - int(period.ns)
    if fixer is not None:
        return fixer.starts_for(symbols, ts_ns, symbol=symbol)
    return None


def _masked_interval_starts(
    ts_ns: np.ndarray,
    rewritten: np.ndarray,
    period: Optional[_BarPeriod],
    symbols: Any,
    fixer: Optional[_StampedDailyInferrer] = None,
) -> Optional[np.ndarray]:
    """多标的数据：被只有日期改写的行按日线取起点，其余行按声明周期（未声明则未知）.

    日历周期不区分是否改写，全部行按同品种上一根取。未声明周期时，未知行交给
    带时刻日线的识别器补区间。
    """
    ts_ns = np.asarray(ts_ns, dtype=np.int64)
    if period is not None and period.calendar:
        return _calendar_interval_starts(ts_ns, symbols, period.ns)
    rest = _bar_interval_starts(ts_ns, date_only=False, period=period)
    if not rewritten.any():
        if rest is None and fixer is not None:
            rest = fixer.starts_for(symbols, ts_ns)
        return rest
    daily = cast(np.ndarray, _bar_interval_starts(ts_ns, date_only=True, period=None))
    if rest is None:
        rest = np.full(len(ts_ns), _INTERVAL_UNKNOWN, dtype=np.int64)
    masked = cast(np.ndarray, np.where(rewritten, daily, rest))
    if fixer is not None:
        unknown = masked == _INTERVAL_UNKNOWN
        if bool(unknown.any()):
            inferred = fixer.starts_for(symbols, ts_ns, unknown)
            if inferred is not None:
                masked = cast(
                    np.ndarray,
                    np.where(
                        unknown & (inferred != _INTERVAL_UNKNOWN), inferred, masked
                    ),
                )
    return masked


def _ensure_feed_sorted(feed: Any, logger: Any) -> None:
    """调用方自建的 ``DataFeed``：没按时间排序时排好并告警一次.

    逐个标的装入后忘了 ``feed.sort()`` 时，K 线是“标的在前、时间在后”的顺序；
    引擎按到达顺序处理事件，在这样的数据上时钟来回跳，结果不可信且明显变慢。
    """
    if feed.is_sorted():
        return
    logger.warning(
        "传入的 DataFeed 没有按时间戳排序（常见于逐个标的 add_arrays / add_bars 后"
        "没有调用 feed.sort()）：已自动按时间戳排序后回测，建议装完数据后显式调用 "
        "feed.sort()"
    )
    feed.sort()


def _fill_feed_interval_starts(
    feed: Any,
    fixer: _StampedDailyInferrer,
    activate: Callable[[List[str]], None],
) -> None:
    """调用方自建的 ``DataFeed``：给区间未知的带时刻日线补区间起点.

    feed 里的 K 线不经过 DataFrame 路径，这里从 feed 读出尚未投递的 K 线索引，交给
    同一个识别器判断后写回；已带区间的行不动。``activate`` 用 feed 里的标的设置
    解析器的在用标的。流式文件等无法枚举的 feed 不处理。
    """
    index = feed.pending_bar_index()
    if index is None:
        return
    ts, codes, names, starts = index
    unknown = np.asarray(starts, dtype=np.int64) == _INTERVAL_UNKNOWN
    if not bool(unknown.any()):
        return
    activate([str(name) for name in names])
    symbols = np.asarray(names, dtype=object)[np.asarray(codes, dtype=np.int64)]
    inferred = fixer.starts_for(symbols, ts, unknown)
    if inferred is not None:
        feed.fill_interval_starts(inferred)


def _feed_event_index(feed: Any) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """``DataFeed`` 里尚未投递的 K 线：时间戳（UTC 纳秒，升序）及对应标的编号.

    与 :func:`_sorted_event_index` 同形，供没有数据表的输入（调用方自建的
    ``DataFeed``、含 Tick 的列表）推交易日与截面时刻；标的只用来分组，给编号即可。
    流式文件等无法枚举的 feed、或里面没有 K 线时返回 None。
    """
    index = feed.pending_bar_index()
    if index is None:
        return None
    ns = np.asarray(index[0], dtype=np.int64)
    if len(ns) == 0:
        return None
    codes = np.asarray(index[1], dtype=np.int64)
    if bool((ns[1:] < ns[:-1]).any()):
        order = np.argsort(ns, kind="stable")
        ns, codes = ns[order], codes[order]
    return ns, codes


def _arrays_interval_starts(
    arrays: Tuple[Any, ...],
    *,
    date_only: bool,
    period: Optional[_BarPeriod],
    fixer: Optional[_StampedDailyInferrer] = None,
) -> Optional[np.ndarray]:
    """``dataframe_to_arrays`` 结果的区间起点列（时间戳在 ``arrays[0]``）."""
    return _bar_interval_starts(
        np.asarray(arrays[0], dtype=np.int64),
        date_only=date_only,
        period=period,
        symbols=arrays[7],
        symbol=arrays[6],
        fixer=fixer,
    )


_BAR_FREQ_PATTERN = re.compile(
    r"^\s*(\d*)\s*(min|h|day|d|week|w|month|mon|quarter|q|year|y)\s*$",
    re.IGNORECASE,
)
_BAR_FREQ_UNITS: Dict[str, _BarPeriod] = {
    "min": _BarPeriod(60 * 10**9),
    "h": _BarPeriod(3600 * 10**9),
    "d": _BarPeriod(_ONE_DAY_NS),
    "day": _BarPeriod(_ONE_DAY_NS),
    # 日历周期：ns 是该品种第一根的名义长度（取偏大的值）
    "w": _BarPeriod(7 * _ONE_DAY_NS, calendar=True),
    "week": _BarPeriod(7 * _ONE_DAY_NS, calendar=True),
    "mon": _BarPeriod(31 * _ONE_DAY_NS, calendar=True),
    "month": _BarPeriod(31 * _ONE_DAY_NS, calendar=True),
    "q": _BarPeriod(92 * _ONE_DAY_NS, calendar=True),
    "quarter": _BarPeriod(92 * _ONE_DAY_NS, calendar=True),
    "y": _BarPeriod(366 * _ONE_DAY_NS, calendar=True),
    "year": _BarPeriod(366 * _ONE_DAY_NS, calendar=True),
}


def _parse_bar_period(freq: Optional[str]) -> Optional[_BarPeriod]:
    """``freq`` 声明的 bar 周期；未声明为 None.

    与 tick 聚合用的 ``parse_freq_to_interval_min`` 不同，bar 周期可以是日与日历
    周期：接受 ``Nmin`` / ``Nh`` / ``Nd`` / ``Nday``，以及 ``Nw`` / ``Nmon`` /
    ``Nq`` / ``Ny``（全称 week / month / quarter / year 同样接受）。大小写不敏感，
    省略 N 视为 1，如 ``"D"`` 即 1 天、``"1w"`` 即 1 周。月不用 ``m`` / ``M``。
    """
    if freq is None:
        return None
    match = _BAR_FREQ_PATTERN.match(str(freq))
    value = int(match.group(1) or 1) if match else 0
    if match is None or value <= 0:
        raise ValueError(
            f"freq={freq!r} 无法解析为 bar 周期。bar 数据的 freq 写成“正整数 + 单位”，"
            "单位为 min（分钟）、h（小时）、d 或 day（日）、w（周）、mon（月）、"
            "q（季）、y（年），周月季年也可写全称 week / month / quarter / year，"
            "大小写不敏感，省略数字视为 1，如 '1min'、'5min'、"
            "'1h'、'1d'、'D'、'1w'、'1mon'、'1q'、'1y'；月不能写成 m 或 M（与分钟"
            "混淆）。秒级周期请先用 akquant.feed_adapter 的 resample() 重采样"
        )
    unit = _BAR_FREQ_UNITS[match.group(2).lower()]
    return _BarPeriod(value * unit.ns, calendar=unit.calendar)


def _rewrite_date_only_utc(
    utc_times: pd.DatetimeIndex,
    rewriter: _DateOnlyRewriter,
) -> Optional[pd.DatetimeIndex]:
    """一组 UTC 时间若全为引擎时区本地 0 点，返回改写到收盘时刻的新时间，否则 None."""
    local = utc_times.tz_convert(rewriter.timezone)
    if not _local_midnight_only(local):
        return None
    wall, per_day = _local_wall_units(local)
    # 按首次出现顺序去重求值（非交易日告警的日期与逐行求值时相同），再按行回填
    codes, day_numbers = pd.factorize(wall // per_day, sort=False)
    closes = rewriter.close_ns_for_day_numbers(day_numbers.tolist())
    return pd.DatetimeIndex(pd.to_datetime(closes[codes], unit="ns", utc=True))


def _frame_time_source(df: pd.DataFrame) -> Optional[Tuple[Optional[str], Any]]:
    """取 ``dataframe_to_arrays`` 实际读取的时间来源：(列名或 None 表示索引, 原始值)."""
    col = resolve_columns(df).get("timestamp")
    if col is not None:
        return col, df[col]
    if isinstance(df.index, pd.DatetimeIndex):
        return None, df.index
    return None


def _to_utc_index(raw: Any, tz: Optional[str] = None) -> pd.DatetimeIndex:
    """按行情数据口径转 UTC：naive 视为引擎时区 ``tz``（缺省上海）."""
    idx = pd.DatetimeIndex(pd.to_datetime(raw, errors="coerce"))
    if idx.tz is None:
        idx = idx.tz_localize(
            tz or DEFAULT_INPUT_TIMEZONE,
            ambiguous="NaT",
            nonexistent="shift_forward",
        )
    return cast(pd.DatetimeIndex, idx.tz_convert("UTC").as_unit("ns"))


def _replace_frame_times(
    df: pd.DataFrame, source_col: Optional[str], new_utc: pd.DatetimeIndex
) -> pd.DataFrame:
    """把时间来源列、``timestamp`` 列与 DatetimeIndex 按行位置替换为 ``new_utc``."""
    out = df.copy()
    targets = {c for c in (source_col, "timestamp") if c is not None}
    for col in targets:
        if col not in out.columns:
            continue
        if col != source_col and not pd.api.types.is_datetime64_any_dtype(out[col]):
            continue
        out[col] = new_utc
    if isinstance(out.index, pd.DatetimeIndex):
        out.index = new_utc
    return out


def _rewrite_date_only_frame(
    df: pd.DataFrame, rewriter: _DateOnlyRewriter
) -> Tuple[pd.DataFrame, bool]:
    """单标的 DataFrame：全部时间为本地 0 点（只有日期）时改写到交易日收盘时刻.

    返回 ``(新 DataFrame, 是否改写)``。
    """
    if df.empty:
        return df, False
    source = _frame_time_source(df)
    if source is None:
        return df, False
    source_col, raw = source
    if _aware_first_not_local_midnight(raw, rewriter.timezone):
        return df, False
    new_utc = _rewrite_date_only_utc(_to_utc_index(raw, rewriter.timezone), rewriter)
    if new_utc is None:
        return df, False
    return _replace_frame_times(df, source_col, new_utc), True


def _rewrite_date_only_multi_symbol_frame(
    df: pd.DataFrame,
    rewriter: _DateOnlyRewriter,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """带 ``symbol`` 列的多标的 DataFrame：逐标的判断并改写，行顺序不变.

    返回 ``(新 DataFrame, 按行位置的“已改写”布尔掩码)``。
    """
    rewritten = np.zeros(len(df), dtype=bool)
    if df.empty or "symbol" not in df.columns:
        return df, rewritten
    source = _frame_time_source(df)
    if source is None:
        return df, rewritten
    source_col, raw = source
    utc = _to_utc_index(raw, rewriter.timezone)
    merged = utc.tz_localize(None).to_numpy(copy=True)
    # 按标的分组的行位置（首次出现顺序、组内升序）；逐标的整列比较是 O(行数×标的数)
    codes, uniques = pd.factorize(df["symbol"].astype(str).to_numpy(), sort=False)
    order = np.argsort(codes, kind="stable")
    ends = np.cumsum(np.bincount(codes, minlength=len(uniques)))
    for k in range(len(uniques)):
        positions = order[(ends[k - 1] if k else 0) : ends[k]]
        new_utc = _rewrite_date_only_utc(utc[positions], rewriter)
        if new_utc is None:
            continue
        merged[positions] = new_utc.tz_localize(None).to_numpy()
        rewritten[positions] = True
    if not rewritten.any():
        return df, rewritten
    new_index = pd.DatetimeIndex(merged).tz_localize("UTC")
    return _replace_frame_times(df, source_col, new_index), rewritten


def _with_interval_start(old: Bar, timestamp: int, interval_start: int) -> Bar:
    """复制 ``old``，换上新的时间戳与区间起点."""
    return Bar(
        timestamp,
        old.open,
        old.high,
        old.low,
        old.close,
        old.volume,
        old.symbol,
        dict(old.extra),
        old.freq,
        interval_start,
    )


def _rewrite_date_only_bars(
    bars: List[Bar],
    rewriter: _DateOnlyRewriter,
    period: Optional[_BarPeriod] = None,
    fixer: Optional[_StampedDailyInferrer] = None,
) -> List[Bar]:
    """Bar 列表按标的分组：某标的全部 bar 为本地 0 点时改写该标的的时间戳.

    同时填区间起点（用户自带的 ``interval_start`` 原样保留）：日历周期按同标的
    上一根（改写后的）时间戳取；否则被改写的 bar 取改写后时间戳前 24h，未改写且
    声明了周期 ``period`` 时取时间戳前一个周期；都没有时交给 ``fixer`` 识别固定
    时刻日线并按 24h 补。
    返回新列表；改动的 bar 是新建的副本，不修改调用方传入的对象。
    """
    by_symbol: Dict[str, List[int]] = {}
    for pos, bar in enumerate(bars):
        by_symbol.setdefault(str(bar.symbol), []).append(pos)
    out = list(bars)
    calendar = period is not None and period.calendar
    for symbol, positions in by_symbol.items():
        stamps = np.asarray(
            [int(bars[pos].timestamp) for pos in positions], dtype=np.int64
        )
        utc = pd.DatetimeIndex(pd.to_datetime(stamps, unit="ns", utc=True))
        new_utc = _rewrite_date_only_utc(utc, rewriter)
        if new_utc is not None:
            stamps = (
                new_utc.tz_localize(None)
                .to_numpy(dtype="datetime64[ns]")
                .astype(np.int64)
            )
        rewritten = new_utc is not None
        if calendar:
            starts = _calendar_interval_starts(
                stamps, None, cast(_BarPeriod, period).ns
            )
        elif rewritten:
            starts = stamps - _ONE_DAY_NS
        elif period is not None:
            starts = stamps - int(period.ns)
        else:
            unknown = np.asarray(
                [bars[pos].interval_start is None for pos in positions], dtype=bool
            )
            if fixer is None or not bool(unknown.any()):
                continue
            inferred = fixer.starts_for(None, stamps, unknown, symbol=symbol)
            if inferred is None:
                continue
            starts = inferred
        for pos, ts, start in zip(positions, stamps.tolist(), starts.tolist()):
            old = bars[pos]
            if old.interval_start is not None:
                if rewritten:
                    out[pos] = _with_interval_start(old, ts, int(old.interval_start))
                continue
            if int(start) == _INTERVAL_UNKNOWN:
                continue
            out[pos] = _with_interval_start(old, ts, int(start))
    return out


def rewrite_date_only_bars_for_session(
    bars: List[Bar],
    *,
    instruments: Sequence[Any],
    sessions: Optional[SessionsMap],
    trading_calendar: Optional[List[dt_module.date]],
    timezone: str,
    logger: Any,
) -> List[Bar]:
    """按会话配置改写只有日期的 bar（实盘 replay 用，与回测同一实现）.

    解析器按与引擎相同的配置构造（``sessions``、``trading_calendar``、
    ``timezone``），在用标的为全部 ``instruments``（与引擎“全部已登记合约”一致）。
    某标的全部 bar 为本地 0 点时改写到会话级收盘时刻、区间起点取 24h 前；其余
    bar 原样返回。
    """
    if not bars:
        return list(bars)
    resolver = SessionResolver(
        sessions=sessions, trading_calendar=trading_calendar, timezone=timezone
    )
    asset_types = {str(inst.symbol): inst.asset_type for inst in instruments}
    underlyings = {
        str(inst.symbol): getattr(inst, "underlying_symbol", None)
        for inst in instruments
    }
    rewriter = _DateOnlyRewriter(resolver, timezone, logger)
    rewriter.activate(
        asset_types,
        lambda sym: asset_types.get(sym),
        underlying_of=lambda sym: underlyings.get(sym),
    )
    fixer = _StampedDailyInferrer(
        resolver, timezone, lambda sym: asset_types.get(sym), logger
    )
    return _rewrite_date_only_bars(bars, rewriter, None, fixer)


def _build_session_underlying_of(
    prebuilt_instruments: Dict[str, Any],
    inst_conf_map: Dict[str, Any],
) -> Callable[[str], Optional[str]]:
    """按与合约构建一致的来源解析标的代码：预构建合约 > 合约配置；都没有为 None.

    走默认参数构建的合约不带标的代码（与引擎一致）。
    """

    def underlying_of(symbol: str) -> Optional[str]:
        if symbol in prebuilt_instruments:
            raw = getattr(prebuilt_instruments[symbol], "underlying_symbol", None)
        else:
            conf = inst_conf_map.get(symbol)
            raw = None if conf is None else getattr(conf, "underlying_symbol", None)
        return None if raw is None else str(raw)

    return underlying_of


def _effective_asset_type(conf: Any) -> Any:
    """返回品种配置的有效资产类型（预设名展开为底层类型）."""
    preset = getattr(conf, "product_preset", None)
    if preset:
        return expand_product_preset(str(preset)).get("asset_type", UNSET)
    return getattr(conf, "asset_type", UNSET)


def _build_session_asset_type_of(
    prebuilt_instruments: Dict[str, Any],
    inst_conf_map: Dict[str, Any],
    default_asset_type: Any,
    futures_prefixes: Sequence[str],
) -> Callable[[str], Any]:
    """按与合约构建一致的优先级解析资产类型.

    优先级：预构建合约 > 合约配置 > 期货品种模板 > 默认。无法识别的资产类型回退
    到默认资产类型(默认本身无法识别时回退股票), 只告警一次——静默返回 None
    会让解析器按"全天连续"取收盘时刻, 把日线改写到 23:59:59.999999999。
    """
    names = {
        "stock": AssetType.Stock,
        "futures": AssetType.Futures,
        "fund": AssetType.Fund,
        "option": AssetType.Option,
    }
    warned = False

    def parse(value: Any) -> Optional[Any]:
        if isinstance(value, AssetType):
            return value
        try:
            return names[_parse_asset_type_name(value)]
        except ValueError:
            return None

    fallback = parse(default_asset_type)
    if fallback is None:
        fallback = AssetType.Stock

    def to_asset_type(value: Any, symbol: str) -> Any:
        nonlocal warned
        parsed = parse(value)
        if parsed is not None:
            return parsed
        if not warned:
            warned = True
            get_logger("backtest").warning(
                "标的 %s 的资产类型 %r 无法识别, 改写只有日期的数据时按 %s "
                "取交易时段(后续同类情况不再提示)",
                symbol,
                value,
                fallback,
            )
        return fallback

    prefixes = [p.strip().upper() for p in futures_prefixes if p and p.strip()]

    def asset_type_of(symbol: str) -> Any:
        if symbol in prebuilt_instruments:
            return to_asset_type(
                getattr(prebuilt_instruments[symbol], "asset_type", None), symbol
            )
        conf = inst_conf_map.get(symbol)
        if conf is not None:
            raw_asset = _effective_asset_type(conf)
            if raw_asset is None or raw_asset is UNSET:
                return fallback
            return to_asset_type(raw_asset, symbol)
        upper = symbol.upper()
        if any(upper.startswith(p) for p in prefixes):
            return AssetType.Futures
        return to_asset_type(default_asset_type, symbol)

    return asset_type_of


def _sorted_event_index(
    data_map: Dict[str, pd.DataFrame],
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """全部标的的 bar 时间戳（UTC 纳秒，升序）及对应标的；没有可用数据时为 None.

    指标数据表的索引已带时区；无时区的按 UTC 纳秒解释（与 Bar 时间戳同口径）。
    """
    frames = {
        str(symbol): df
        for symbol, df in data_map.items()
        if not df.empty and isinstance(df.index, pd.DatetimeIndex)
    }
    if not frames:
        return None

    big_index = pd.concat(frames, names=["symbol"]).index
    stamps = cast(pd.DatetimeIndex, big_index.get_level_values(-1))
    if stamps.tz is None:
        stamps = stamps.tz_localize("UTC")
    # pandas datetime64 可能不是纳秒精度（如来自 polars 的 us），统一到 ns 再取整数。
    utc_index = cast(
        pd.DatetimeIndex, stamps.tz_convert("UTC").astype("datetime64[ns, UTC]")
    )
    valid = ~np.asarray(utc_index.isna(), dtype=bool)
    ns = pd.Series(utc_index[valid], copy=False).astype("int64").to_numpy()
    symbols = big_index.get_level_values(0).astype(str)[valid]
    if len(ns) == 0:
        return None

    order = np.argsort(ns, kind="stable")
    return ns[order], np.asarray(symbols)[order]


_ONE_MINUTE_NS = 60_000_000_000
#: 本地时刻不早于它的 bar 才算“当日有行情”：夜盘跨过午夜的部分（最晚到 02:30）
#: 属于下一交易日，不能据此把自然日当成交易日。
_DAY_DATA_MIN_MINUTE = 6 * 60


def _calendar_adjustments_from_data(
    ns: np.ndarray, resolver: Any, timezone: str
) -> Optional[Tuple[List[dt_module.date], List[dt_module.date]]]:
    """未传 ``trading_calendar`` 时，按数据里出现过行情的日期修正缺省日历.

    “当日有行情”指有 bar 的本地时刻不早于 06:00（只有日期的数据此前已改写到当日
    收盘时刻）。返回 ``(补入的交易日, 剔除的交易日)``：

    - 有行情、缺省日历却不是交易日的日期一律补入（以数据为准）；
    - 数据首尾之间、所有标的都没有行情的交易日，只在缺省日历靠“周一至周五”推算
      的范围里剔除（非中国时区的自定义时段表，或超出内置交易所日历覆盖范围）。
      内置交易所日历覆盖的日期不剔除：个别标的停牌时那天仍是交易日。

    在用时段表全是 ALWAYS_OPEN（每天都算交易日）或没有日间行情时返回 None。
    ``ns`` 为升序的 UTC 纳秒时间戳。
    """
    if len(ns) == 0 or bool(getattr(resolver, "uses_all_days_fallback", False)):
        return None
    minutes = ns // _ONE_MINUTE_NS
    keep = np.empty(len(minutes), dtype=bool)
    keep[0] = True
    np.not_equal(minutes[1:], minutes[:-1], out=keep[1:])
    local = pd.DatetimeIndex(
        (minutes[keep] * _ONE_MINUTE_NS).view("datetime64[ns]"), tz="UTC"
    ).tz_convert(timezone)
    daytime = (local.hour * 60 + local.minute) >= _DAY_DATA_MIN_MINUTE
    present = sorted(set(local[daytime].date))
    if not present:
        return None
    added = [day for day in present if not resolver.is_session_day(day)]
    removed: List[dt_module.date] = []
    first, last = present[0], present[-1]
    covered = getattr(resolver, "builtin_calendar_covers", None)
    if covered is None or not (covered(first) and covered(last)):
        have = set(present)
        day = first
        while day < last:
            day += dt_module.timedelta(days=1)
            if (
                day not in have
                and resolver.is_session_day(day)
                and not (covered is not None and covered(day))
            ):
                removed.append(day)
    return added, removed


def _build_session_trading_days(
    data_map: Dict[str, pd.DataFrame],
    resolver: Any,
    timezone: str,
    event_index: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[List[pd.Timestamp], Dict[str, int]]:
    """数据覆盖范围内的日历交易日，以及按交易日的截面时刻.

    交易日取会话日历上首个到最后一个数据交易日之间的全部交易日（本地 0 点的
    带时区 ``Timestamp``，含区间内无数据的交易日）。例外：会话日历是全日历兜底
    （未传 ``trading_calendar``、在用时段表全是 ALWAYS_OPEN 这类每天都开的表，如
    非中国时区的缺省）时每个自然日都算交易日，此时只取有数据的日子，免得美股等
    周末无数据的市场在周六日触发定时任务。每根 bar 按会话交易日归属
    （交易日 T 覆盖 ``(session_day_end(prev(T)), session_day_end(T)]``，夜盘归下一
    交易日）。截面时刻为各品种在该交易日首根 bar 的最大时间戳，键为交易日 ISO
    字符串。指标数据表的索引已带时区；无时区的按 UTC 纳秒解释（与 Bar 时间戳同
    口径）。不在交易日历内的 bar 不参与。``timezone`` 为交易日列表的时区。
    ``event_index`` 为已算好的 :func:`_sorted_event_index` 结果，不传时现算。
    """
    if event_index is None:
        event_index = _sorted_event_index(data_map)
    if event_index is None:
        return [], {}
    ns, symbols = event_index

    def _trading_day(ts: int) -> Optional[dt_module.date]:
        try:
            return cast(dt_module.date, resolver.session_trading_day(int(ts)))
        except ValueError:
            return None

    # 首尾可解析的 bar（交易日历未覆盖的 bar 不参与）。
    lo = 0
    first_day = _trading_day(int(ns[0]))
    while first_day is None:
        # 跳到下一个本地日期的首根 bar 再试，避免逐根重试。
        next_idx = int(np.searchsorted(ns, int(ns[lo]) + 86_400_000_000_000))
        if next_idx >= len(ns):
            return [], {}
        lo = next_idx
        first_day = _trading_day(int(ns[lo]))
    hi = len(ns) - 1
    while hi > lo and _trading_day(int(ns[hi])) is None:
        prev_idx = int(np.searchsorted(ns, int(ns[hi]) - 86_400_000_000_000)) - 1
        hi = max(prev_idx, lo)
    ns = ns[lo : hi + 1]
    symbols = symbols[lo : hi + 1]

    days: List[dt_module.date] = [first_day]
    ends: List[int] = [int(resolver.session_day_end(first_day))]
    last_ns = int(ns[-1])
    while ends[-1] < last_ns:
        try:
            nxt = cast(dt_module.date, resolver.next_session_day(days[-1]))
            end = int(resolver.session_day_end(nxt))
        except ValueError:
            break
        days.append(nxt)
        ends.append(end)

    day_idx = np.searchsorted(np.asarray(ends, dtype=np.int64), ns, side="left")
    keep = day_idx < len(days)
    base = pd.DataFrame({"day": day_idx[keep], "sym": symbols[keep], "ns": ns[keep]})
    cross = base.groupby(["day", "sym"], sort=False)["ns"].min().groupby("day").max()
    cross_section: Dict[str, int] = {
        days[int(k)].isoformat(): int(v)
        for k, v in zip(cross.index.tolist(), cross.tolist())
    }
    if bool(getattr(resolver, "uses_all_days_fallback", False)):
        with_data = np.unique(day_idx[keep])
        days = [days[int(i)] for i in with_data]
    # 整批本地化：逐日 pd.Timestamp(day).tz_localize 单次约 18 微秒
    trading_days = list(pd.DatetimeIndex(days).tz_localize(timezone))
    return trading_days, cross_section


if TYPE_CHECKING:
    import polars as pl
    import pyarrow as pa

# polars.DataFrame / pyarrow.Table 为平权一等输入(issue #298),
# 运行时由 coerce_to_pandas 统一转 pandas 后走既有数据路径.
BacktestDataInput = Union[
    pd.DataFrame,
    "pl.DataFrame",
    "pl.LazyFrame",
    "pa.Table",
    Dict[str, pd.DataFrame],
    List[Bar],
    List[Tick],
    List[Union[Bar, Tick]],
    DataFeed,
    DataFeedAdapter,
]


def _parse_positive_int_option(name: str, value: Any) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return parsed


def _parse_stream_error_mode(value: Any) -> str:
    mode = str(value).strip().lower()
    if mode not in {"continue", "fail_fast"}:
        raise ValueError("stream_error_mode must be 'continue' or 'fail_fast'")
    return mode


def _parse_stream_mode(value: Any) -> str:
    mode = str(value).strip().lower()
    if mode not in {"observability", "audit"}:
        raise ValueError("stream_mode must be 'observability' or 'audit'")
    return mode


def _noop_stream_event_handler(_event: BacktestStreamEvent) -> None:
    return None


def _prepare_stream_runtime(
    *,
    on_event: Optional[Callable[[BacktestStreamEvent], None]],
    kwargs: Dict[str, Any],
    owner_strategy_id: Optional[str] = None,
    patch_owner_strategy_id: bool = False,
) -> PreparedStreamRuntime:
    stream_on_event = on_event
    internal_stream_callback = kwargs.pop("_stream_on_event", None)
    if internal_stream_callback is not None and stream_on_event is not None:
        raise TypeError("on_event and _stream_on_event cannot be provided together")
    if internal_stream_callback is not None:
        stream_on_event = internal_stream_callback
    if stream_on_event is not None and not callable(stream_on_event):
        raise TypeError("on_event must be callable when provided")
    if stream_on_event is None:
        stream_on_event = _noop_stream_event_handler
    original_stream_handler = stream_on_event
    # 性能: 无真实消费者(仅 noop)时, 引擎每笔 order/trade 仍跨回 Python 跑
    # wrapped_stream_on_event 再丢弃(实测约占总耗时 20%). 返回 None 让下游守卫
    # 跳过 set_stream_callback, emit_stream_event 无回调时本就 early-return.
    # 代价: 非-streaming 回测 result._event_stats 为空(该字段是 streaming
    # 可观测性特性, 无消费者时无意义).
    has_stream_consumer = original_stream_handler is not _noop_stream_event_handler
    indicator_stream_point_interval = _parse_positive_int_option(
        "indicator_stream_point_interval",
        kwargs.pop("indicator_stream_point_interval", 1),
    )
    indicator_stream_snapshot_interval = _parse_positive_int_option(
        "indicator_stream_snapshot_interval",
        kwargs.pop("indicator_stream_snapshot_interval", 1),
    )
    event_stats_snapshot: Dict[str, Any] = {}
    stream_state: Dict[str, Any] = {
        "run_id": None,
        "last_rust_seq": 0,
        "seq_offset": 0,
        "indicator_point_seen": 0,
        "indicator_snapshot_seen": 0,
    }
    # 用户消息在 on_start 里发时, 引擎的 started 事件还没到, run_id 未知, 先挂这里,
    # 由第一个到达的引擎事件按序补发。只放闭包变量: 它是"本次运行"的生命周期状态,
    # 混进 stream_state 会让取号/清空出现两套写法。
    pending_user_events: List[Dict[str, Any]] = []

    def _next_stream_seq() -> int:
        """取本会话流事件的下一个 seq; 引擎事件与挂起补发共用同一计数."""
        next_offset = int(stream_state["seq_offset"]) + 1
        stream_state["seq_offset"] = next_offset
        return int(stream_state["last_rust_seq"]) + next_offset

    def wrapped_stream_on_event(event: BacktestStreamEvent) -> None:
        nonlocal pending_user_events
        forwarded_event: Dict[str, Any] = dict(event)
        event_type = str(forwarded_event.get("event_type", ""))
        if event_type == "finished":
            payload_obj = forwarded_event.get("payload", {})
            if isinstance(payload_obj, dict):
                for key in (
                    "processed_events",
                    "dropped_event_count",
                    "callback_error_count",
                    "backpressure_policy",
                    "stream_mode",
                    "sampling_enabled",
                    "sampling_rate",
                    "reason",
                ):
                    if key in payload_obj:
                        event_stats_snapshot[key] = payload_obj.get(key)
        if patch_owner_strategy_id and owner_strategy_id is not None:
            if event_type in {"order", "trade", "risk"}:
                payload_obj = forwarded_event.get("payload", {})
                if isinstance(payload_obj, dict):
                    current_owner = payload_obj.get("owner_strategy_id")
                    if current_owner is None or str(current_owner) == "":
                        patched_payload = dict(payload_obj)
                        patched_payload["owner_strategy_id"] = owner_strategy_id
                        forwarded_event["payload"] = cast(
                            Dict[str, str], patched_payload
                        )
        run_id = forwarded_event.get("run_id")
        if run_id is not None and str(run_id):
            normalized_run_id = str(run_id)
            stream_state["run_id"] = normalized_run_id
            event_stats_snapshot["run_id"] = normalized_run_id
        raw_seq = int(forwarded_event.get("seq", 0))
        forwarded_event["seq"] = raw_seq + int(stream_state["seq_offset"])
        stream_state["last_rust_seq"] = raw_seq
        original_stream_handler(cast(BacktestStreamEvent, forwarded_event))
        if pending_user_events:
            for pending_event in pending_user_events:
                pending_event["run_id"] = str(stream_state.get("run_id") or "")
                pending_event["seq"] = _next_stream_seq()
                original_stream_handler(cast(BacktestStreamEvent, pending_event))
            pending_user_events = []

    user_message_records: List[Dict[str, Any]] = []
    user_message_seq = 0

    def emit_user_stream_event(
        symbol: Optional[str], level: str, payload: Dict[str, str]
    ) -> None:
        """用户消息：先记录（结果访问器用），有消费者时再转发到流."""
        nonlocal user_message_seq
        user_message_seq += 1
        try:
            event_ts = int(str(payload.get("timestamp", "0")))
        except (TypeError, ValueError):
            event_ts = 0
        user_message_records.append(
            {
                "seq": user_message_seq,
                "ts": event_ts,
                "timestamp_ms": event_ts // 1_000_000,
                "symbol": symbol,
                "level": str(level),
                "key": str(payload.get("key", "")),
                "text": str(payload.get("text", "")),
                "data": str(payload.get("data", "")),
                "owner_strategy_id": str(payload.get("owner_strategy_id", "")),
            }
        )
        # 显式守卫: 没有消费者时到此为止, 不组事件也不取号。不要靠"run_id 已存在
        # 就说明有消费者"这一隐式不变式——日后任何向 stream_state["run_id"] 写值
        # 的地方都会让消息静默发给 noop 回调, 并白白推进流的 seq。
        if not has_stream_consumer:
            return
        event: Dict[str, Any] = {
            "run_id": "",
            "seq": 0,
            "ts": event_ts,
            "event_type": "user_event",
            "symbol": None if symbol is None else str(symbol),
            "level": str(level),
            "payload": {str(key): str(value) for key, value in payload.items()},
        }
        run_id = stream_state.get("run_id")
        if not run_id:
            # on_start 早于引擎的 started 事件发生: 挂起, run_id 确定后按序补发。
            pending_user_events.append(event)
            return
        event["run_id"] = str(run_id)
        event["seq"] = _next_stream_seq()
        original_stream_handler(cast(BacktestStreamEvent, event))

    def emit_indicator_stream_event(
        event_type: str,
        symbol: Optional[str],
        level: str,
        payload: Dict[str, str],
    ) -> None:
        run_id = stream_state.get("run_id")
        if not run_id:
            return
        if event_type == "indicator_point":
            stream_state["indicator_point_seen"] = (
                int(stream_state["indicator_point_seen"]) + 1
            )
            if (
                int(stream_state["indicator_point_seen"])
                % indicator_stream_point_interval
                != 0
            ):
                return
        elif event_type == "indicator_snapshot":
            stream_state["indicator_snapshot_seen"] = (
                int(stream_state["indicator_snapshot_seen"]) + 1
            )
            if (
                int(stream_state["indicator_snapshot_seen"])
                % indicator_stream_snapshot_interval
                != 0
            ):
                return
        try:
            event_ts = int(str(payload.get("timestamp", "0")))
        except (TypeError, ValueError):
            event_ts = 0
        original_stream_handler(
            cast(
                BacktestStreamEvent,
                {
                    "run_id": str(run_id),
                    "seq": _next_stream_seq(),
                    "ts": event_ts,
                    "event_type": str(event_type),
                    "symbol": None if symbol is None else str(symbol),
                    "level": str(level),
                    "payload": {str(key): str(value) for key, value in payload.items()},
                },
            )
        )

    stream_progress_interval = _parse_positive_int_option(
        "stream_progress_interval", kwargs.pop("stream_progress_interval", 1)
    )
    stream_equity_interval = _parse_positive_int_option(
        "stream_equity_interval", kwargs.pop("stream_equity_interval", 1)
    )
    stream_batch_size = _parse_positive_int_option(
        "stream_batch_size", kwargs.pop("stream_batch_size", 1)
    )
    stream_max_buffer = _parse_positive_int_option(
        "stream_max_buffer", kwargs.pop("stream_max_buffer", 1024)
    )
    stream_error_mode = _parse_stream_error_mode(
        kwargs.pop("stream_error_mode", "continue")
    )
    stream_mode = _parse_stream_mode(kwargs.pop("stream_mode", "observability"))
    if "legacy_execution_policy_compat" in kwargs:
        raise TypeError(
            "legacy_execution_policy_compat is no longer supported; "
            "please use fill_policy"
        )
    return PreparedStreamRuntime(
        stream_on_event=wrapped_stream_on_event if has_stream_consumer else None,
        indicator_stream_emitter=emit_indicator_stream_event,
        indicator_stream_point_interval=indicator_stream_point_interval,
        indicator_stream_snapshot_interval=indicator_stream_snapshot_interval,
        event_stats_snapshot=event_stats_snapshot,
        stream_progress_interval=stream_progress_interval,
        stream_equity_interval=stream_equity_interval,
        stream_batch_size=stream_batch_size,
        stream_max_buffer=stream_max_buffer,
        stream_error_mode=stream_error_mode,
        stream_mode=stream_mode,
        user_stream_emitter=emit_user_stream_event,
        user_message_records=user_message_records,
    )


def _attach_result_runtime_metadata(
    *,
    result: BacktestResult,
    engine_summary: Any,
    event_stats_snapshot: Dict[str, Any],
    owner_strategy_id: str,
    resolved_policy: Optional[ResolvedExecutionPolicy],
) -> None:
    setattr(result, "_engine_summary", engine_summary)
    setattr(result, "_event_stats", dict(event_stats_snapshot))
    setattr(result, "_owner_strategy_id", owner_strategy_id)
    run_id = event_stats_snapshot.get("run_id")
    result.stream_run_id = None if run_id in (None, "") else str(run_id)
    if resolved_policy is not None:
        setattr(
            result,
            "_resolved_execution_policy",
            {
                "price_basis": resolved_policy.price_basis,
                "bar_offset": resolved_policy.bar_offset,
                "temporal": resolved_policy.temporal,
                "source": resolved_policy.source,
            },
        )
        result.resolved_execution_policy = cast(
            Dict[str, Any], getattr(result, "_resolved_execution_policy")
        )


def _resolve_warm_start_volume_limit(
    explicit: Optional[float],
    strategy_config: Optional[StrategyConfig],
    restored_config: Mapping[str, Any],
    snapshot_features: Mapping[str, Any],
) -> float:
    """热启动的量限: 显式入参 > strategy_config > 快照记录 > 不限制.

    0.3.73 及以前的快照在用户没传量限时也记 0.25(当年文档里的默认值),
    而那时 0.25 实际从未生效; 没有 ``volume_limit_explicit`` 标记的快照里的
    0.25 因此按“不限制”恢复, 保持续跑结果与冷启动一致。
    """
    if explicit is not None:
        return float(explicit)
    if strategy_config is not None:
        return float(strategy_config.volume_limit_pct)
    restored = restored_config.get("volume_limit_pct")
    if restored is None:
        return 0.0
    if float(restored) == 0.25 and not snapshot_features.get("volume_limit_explicit"):
        return 0.0
    return float(restored)


def _build_resolved_backtest_config(
    *,
    slippage_policy: SlippagePolicy,
    volume_limit_pct: float,
    commission_policy: CommissionPolicy,
    stamp_tax_rate: float,
    transfer_fee_rate: float,
    min_commission: float,
    default_sellable_after_days: Optional[int],
    timezone: str,
    history_depth: int,
    resolved_policy: Optional[ResolvedExecutionPolicy],
    risk_config: Optional[RiskConfig] = None,
    stamp_tax_schedule: Sequence[Tuple[dt_module.date, float]] = (),
    market_rules: Optional[MarketRulesConfig] = None,
    broker_profile: Optional[BrokerProfile] = None,
    zero_volume_orders: str = "reject",
    instrument_rules: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Snapshot-friendly resolved runtime config (issue #282).

    Single source of truth for what checkpoint resume must re-apply. Kept as a plain
    dict of builtin values (``risk_config`` may hold a tuple for
    ``sector_concentration``) so it pickles cleanly and stays forward-compatible.
    """
    resolved: Dict[str, Any] = {
        "slippage": dict(slippage_policy),
        "volume_limit_pct": float(volume_limit_pct),
        "commission_policy": dict(commission_policy),
        "stamp_tax_rate": float(stamp_tax_rate),
        "stamp_tax_schedule": [
            [day.isoformat(), float(rate)] for day, rate in stamp_tax_schedule
        ],
        "transfer_fee_rate": float(transfer_fee_rate),
        "min_commission": float(min_commission),
        "default_sellable_after_days": (
            int(default_sellable_after_days)
            if default_sellable_after_days is not None
            else None
        ),
        "timezone": str(timezone),
        "history_depth": int(history_depth),
        "risk_config": _risk_config_snapshot(risk_config),
        "market_rules": (
            market_rules.policy_dict() if market_rules is not None else None
        ),
        "broker_profile": (
            broker_profile.to_dict() if broker_profile is not None else None
        ),
        "zero_volume_orders": str(zero_volume_orders),
    }
    if instrument_rules is not None:
        resolved["instrument_rules"] = dict(instrument_rules)
    if resolved_policy is not None:
        resolved["fill_policy"] = {
            "price_basis": resolved_policy.price_basis,
            "bar_offset": resolved_policy.bar_offset,
            "temporal": resolved_policy.temporal,
        }
    return resolved


def _attach_indicator_recorder(
    *,
    stream_emitter: Optional[
        Callable[[str, Optional[str], str, Dict[str, str]], None]
    ] = None,
    strategy_instance: Strategy,
    slot_strategy_instances: Dict[str, Strategy],
    recorder: Optional[IndicatorSink] = None,
) -> IndicatorSink:
    """Attach one shared indicator recorder to all strategy instances.

    When ``recorder`` is provided (a public :class:`IndicatorSink`), it is used
    verbatim and the stream emitter is attached to it; otherwise a built-in
    :class:`IndicatorRecorder` is created. This is the injection point behind
    ``run_backtest(indicator_recorder=...)``.
    """
    if recorder is None:
        recorder = IndicatorRecorder(stream_emitter=stream_emitter)
    else:
        recorder.set_stream_emitter(stream_emitter)
    setattr(strategy_instance, "_indicator_recorder", recorder)
    for slot_strategy in slot_strategy_instances.values():
        setattr(slot_strategy, "_indicator_recorder", recorder)
    # 补登挂载前(__init__ 里)的 plot=True 声明, 让实时流的 series_key 从第一个
    # 点起就按全部已知 owner 判冲突; owner 已在调用方设好。
    for target in [strategy_instance, *slot_strategy_instances.values()]:
        declare_plotted_indicators(target, recorder)
    return recorder


def _attach_notify_emitter(
    strategy_instance: Strategy,
    slot_strategy_instances: Dict[str, Strategy],
    emitter: Callable[[Optional[str], str, Dict[str, str]], None],
) -> None:
    """给主实例与各槽位实例挂同一个用户消息 emitter（``Strategy.notify`` 出口）."""
    for target in [strategy_instance, *slot_strategy_instances.values()]:
        setattr(target, "_notify_emitter", emitter)


def _normalize_symbols_argument(
    symbols: Union[str, List[str], Tuple[str, ...], set[str]],
    *,
    api_name: str,
) -> List[str]:
    """Normalize symbols input."""
    if isinstance(symbols, str):
        normalized = [symbols]
    elif isinstance(symbols, (list, tuple, set)):
        normalized = [str(item) for item in symbols]
    else:
        raise TypeError("symbols must be str, list, tuple, or set")

    cleaned: List[str] = []
    seen: set[str] = set()
    for item in normalized:
        value = str(item).strip()
        if not value:
            raise ValueError("symbols cannot contain empty values")
        if value in seen:
            continue
        seen.add(value)
        cleaned.append(value)

    # 传空集合(cleaned 为空)时不在此处报错: 调用方 _resolve_effective_symbols
    # 紧接着会用 api_name 拼出更具体的中文报错(说明后果与两条可选修法), 这里
    # 若先行抛出英文短消息("symbols cannot be empty"), 会让那条更有用的报错
    # 永远拿不到执行机会(死代码)。空字符串等"非空集合但含空值"的情形仍在上面
    # 的循环内单独报错, 不受此影响。
    return cleaned


def _resolve_effective_symbols(
    *,
    symbols: Union[str, List[str], Tuple[str, ...], set[str], None],
    kwargs: Dict[str, Any],
    api_name: str,
) -> Tuple[Union[str, List[str], Tuple[str, ...], set[str]], List[str], bool]:
    """解析 symbols 参数.

    第三个返回值 `symbols_explicit` 表示用户是否**显式**传入了 `symbols`。
    过滤只在显式传入时启用 —— 注意本函数在未传时会填入默认值
    `"BENCHMARK"`, 若照它字面去过滤会把所有真实数据都滤掉。
    """
    if "symbol" in kwargs:
        raise ValueError(
            f"{api_name} no longer accepts `symbol`; please use `symbols` only"
        )

    if symbols is None and "symbols" in kwargs:
        symbols = cast(
            Union[str, List[str], Tuple[str, ...], set[str]],
            kwargs.pop("symbols"),
        )
    elif "symbols" in kwargs:
        kwargs.pop("symbols")
    symbols_explicit = symbols is not None
    if symbols is None:
        symbols = "BENCHMARK"
    effective_symbols = _normalize_symbols_argument(
        symbols=symbols,
        api_name=api_name,
    )
    if symbols_explicit and not effective_symbols:
        raise ValueError(
            f"{api_name} 的 symbols 不能为空: 传空集合会得到一个不放行任何标的的"
            "空回测。要跑全部数据请省略 symbols(沿用「数据即订阅」), "
            "要跑指定标的请至少给一个。"
        )
    return symbols, effective_symbols, symbols_explicit


def _merge_symbol_whitelist_sources(
    effective_symbols: List[str],
    config: Any,
    *strategy_instances: Any,
) -> List[str]:
    """合并 effective_symbols、config.instruments、各策略当前的 _subscriptions.

    刻意从**已归一化**的 `effective_symbols`(`List[str]`)出发, 不接受
    `_resolve_effective_symbols` 第一个返回值(原始 `symbols`, 可能是未归一的
    `str`/`tuple`/`set`)——`set("600519")` 会把字符串拆成单字符集合
    `{'6','0','0','5','1','9'}`, 这类误用曾使 subscribe() 白名单校验把
    合法的自身标的都拦下来(见调用点注释)。

    调用时机决定了合并范围: 在 on_start 之前调用只能看到 __init__ 里已完成的
    subscribe; 在 on_start 之后调用能看到 on_start 里新增的 subscribe。两处
    调用都复用这同一份逻辑, 避免分别手写而漂移出不一致的合并顺序。
    """
    merged: List[str] = list(effective_symbols)
    if config and getattr(config, "instruments", None):
        for s in config.instruments:
            if s not in merged:
                merged.append(s)
    for strategy_instance in strategy_instances:
        if hasattr(strategy_instance, "_subscriptions"):
            for s in strategy_instance._subscriptions:
                if s not in merged:
                    merged.append(s)
    return merged


def _strategy_param_field_names(
    strategy_input: Union[Type[Strategy], Strategy, Callable[[Any, Bar], None], None],
) -> set[str]:
    """Return the declared __param_model__ field names for a Strategy subclass.

    任一 Strategy 子类都由 __init_subclass__/基类保证 __param_model__ 恒存在, 故
    返回空集只意味着**该策略没有声明任何内联参数字段**(通常是仍在用已废弃的构造
    函数签名写法), 不是「豁免校验」的信号——调用方应据此拒绝其全部 kwargs。
    """
    if isinstance(strategy_input, type) and issubclass(strategy_input, Strategy):
        return set(strategy_input.__param_model__.model_fields)
    return set()


def _strategy_own_init_arg_names(
    strategy_input: Union[Type[Strategy], Strategy, Callable[[Any, Bar], None], None],
) -> List[str]:
    """Return the named args of a Strategy subclass's own ``__init__``, if any.

    只看该类自身命名空间里的 ``__init__``(不含继承而来的), 与
    ``strategy.py`` 的 ``__init_subclass__`` 告警判据保持一致口径; 用于把
    "该 key 是否出现在 __init__ 签名里但未迁移为内联字段"这一判断结果传给
    ``unknown_param_message``——``params.py`` 不能反向导入 ``strategy.py``
    (会成环), 故由本模块算好后传参。
    """
    if not (isinstance(strategy_input, type) and issubclass(strategy_input, Strategy)):
        return []
    own_init = vars(strategy_input).get("__init__")
    if own_init is None:
        return []
    return _legacy_init_arg_names_impl(own_init)


def _accepts_strategy_kwarg(
    strategy_input: Union[Type[Strategy], Strategy, Callable[[Any, Bar], None], None],
    kwarg_name: str,
) -> bool:
    """Return whether the strategy declares this kwarg as a __param_model__ field."""
    return kwarg_name in _strategy_param_field_names(strategy_input)


#: ``run_backtest`` 经 ``**kwargs`` 读取的引擎参数(签名里没有单列的那些)。这些键
#: 归引擎, 不是策略参数: 既不当成"未知策略参数"报错, 也不注入策略(策略自己声明了
#: 同名参数字段时除外)。新增一个经 ``kwargs`` 读取的引擎参数时要同步登记到这里。
_ENGINE_KWARG_NAMES = frozenset(
    {
        "instruments",
        "stamp_tax_schedule",
        "zero_volume_orders",
        "asset_type",
        "multiplier",
        "margin_ratio",
        "tick_size",
        "option_type",
        "option_margin_model",
        "strike_price",
        "expiry_date",
        "implied_volatility",
        "reference_volatility",
        "settlement_type",
        "settlement_price",
        "fund_commission",
        "fund_transfer_fee",
        "fund_min_commission",
    }
)

#: 常被误当成 ``run_backtest`` 直接参数的名字 -> 正确的传法。
_MISPLACED_KWARG_HINTS = {
    "instruments_config": (
        "instruments_config 不是 run_backtest 的直接参数, 请放进 "
        "BacktestConfig(instruments_config=...) 后经 config= 传入"
    ),
}


def _misplaced_kwarg_hint(keys: Sequence[str]) -> str:
    """给出误传参数的正确传法(没有对应提示时返回空串)."""
    hints = [_MISPLACED_KWARG_HINTS[k] for k in keys if k in _MISPLACED_KWARG_HINTS]
    return "; " + "; ".join(hints) if hints else ""


def _split_strategy_kwargs(
    strategy_input: Union[Type[Strategy], Strategy, Callable[[Any, Bar], None], None],
    strategy_kwargs: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[str]]:
    """把 kwargs 拆成"策略接受的"与"无法识别的"两部分.

    引擎参数(:data:`_ENGINE_KWARG_NAMES`)两边都不进, 除非策略类自己声明了同名
    参数字段。策略类按 ``__param_model__`` 字段判断; 策略实例与函数式策略不再接受
    外部参数, 剩下的键全部算无法识别。
    """
    if not isinstance(strategy_input, type) or not issubclass(strategy_input, Strategy):
        unknown = sorted(k for k in strategy_kwargs if k not in _ENGINE_KWARG_NAMES)
        return {}, unknown
    field_names = _strategy_param_field_names(strategy_input)
    accepted = {k: v for k, v in strategy_kwargs.items() if k in field_names}
    unknown = sorted(
        k
        for k in strategy_kwargs
        if k not in field_names and k not in _ENGINE_KWARG_NAMES
    )
    return accepted, unknown


def _reject_unusable_kwargs(
    strategy: Any,
    strategy_kwargs: Dict[str, Any],
    strict_strategy_params: bool,
    logger: Any,
) -> None:
    """策略实例或函数式策略收到用不上的参数时报错(非严格模式下告警).

    这两种写法没有"构造策略"这一步, 多余的参数既不是引擎参数也注入不了策略,
    过去被静默丢弃: 参数名拼错、或把只能经 ``config`` 传入的配置直接传进来时,
    回测照常跑完但配置没有生效。
    """
    _, unknown_keys = _split_strategy_kwargs(strategy, strategy_kwargs)
    if not unknown_keys:
        return
    if isinstance(strategy, Strategy):
        kind = "策略实例"
        how = "策略参数请在构造实例时给出, 或改传策略类"
    else:
        kind = "函数式策略"
        how = "要交给策略的值请放进 context={...}"
    message = (
        f"Unknown run_backtest argument(s): {', '.join(unknown_keys)}. 传入的是"
        f"{kind}, 这些参数既不是引擎参数, 也无法作为策略参数注入; 请检查参数名"
        f"拼写, {how}{_misplaced_kwarg_hint(unknown_keys)}"
    )
    if strict_strategy_params:
        raise TypeError(message)
    logger.warning("%s (已忽略这些参数)", message)


def _resolve_broker_profile(profile: Any) -> Optional[BrokerProfile]:
    return resolve_broker_profile(profile)


def _broker_profile_defaults(profile: Optional[BrokerProfile]) -> Dict[str, Any]:
    """把 BrokerProfile 转成旧引擎 helper 使用的默认值字典（仅非 None 字段）."""
    if profile is None:
        return {}
    values = {
        "commission_rate": profile.commission_rate,
        "stamp_tax_rate": profile.stamp_tax_rate,
        "transfer_fee_rate": profile.transfer_fee_rate,
        "stamp_tax_schedule": profile.stamp_tax_schedule or None,
        "min_commission": profile.min_commission,
        "slippage": profile.slippage,
        "volume_limit_pct": profile.volume_limit_pct,
        "lot_size": profile.lot_size,
    }
    return {k: v for k, v in values.items() if v is not None}


def _resolver_defaults(
    *,
    commission_rate: float,
    min_commission: float,
    stamp_tax_rate: float,
    transfer_fee_rate: float,
    stamp_tax_schedule: Sequence[Tuple[Any, float]],
    normalized_global_slippage: Mapping[str, Any],
    volume_limit_pct: float,
    round_fill_price: bool,
    explicit_defaults: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """构造 ``InstrumentRuleResolver(defaults=...)`` 的全局默认字典.

    ``run_backtest`` 与 ``run_from_checkpoint`` 共用，保证续跑新增品种的审计
    成本/执行值与引擎实际下发值一致。
    """
    slippage_policy = dict(normalized_global_slippage)
    return {
        "default_commission_rate": float(commission_rate),
        "default_min_commission": float(min_commission),
        "default_stamp_tax_rate": float(stamp_tax_rate),
        "default_transfer_fee_rate": float(transfer_fee_rate),
        "default_stamp_tax_schedule": stamp_tax_schedule,
        "default_slippage": (
            slippage_policy
            if slippage_policy.get("type") != "zero"
            and float(slippage_policy.get("value", 0.0)) > 0
            else None
        ),
        "default_volume_limit_pct": float(volume_limit_pct),
        "default_round_fill_price": bool(round_fill_price),
        "explicit_defaults": dict(explicit_defaults or {}),
    }


def _apply_market_rules_config(
    engine: Any, market_rules: Optional[MarketRulesConfig]
) -> None:
    """把运行级市场规则开关下发给引擎(run_backtest 与续跑共用)."""
    rules = market_rules or MarketRulesConfig()
    engine.set_stock_price_limit_options(
        bool(rules.enforce_price_limit),
        rules.price_limit_mode,
        rules.limit_up_key,
        rules.limit_down_key,
    )
    if rules.slippage_price_bounds == "bar_hl":
        engine.set_stock_slippage_price_bounds(True)


_REMOVED_RUN_ARGS: Dict[str, str] = {
    "china_stock": (
        "请改用 market_rules=MarketRulesConfig(enforce_tick_size=..., "
        "enforce_price_limit=..., price_limit_mode=..., limit_up_key=..., "
        "limit_down_key=..., slippage_price_bounds=...)"
    ),
    "china_futures": (
        "请改用 market_rules=MarketRulesConfig(rule_tables=[CNFuturesRules(...)])"
    ),
    "china_options": (
        "请改用 market_rules=MarketRulesConfig(rule_tables=[CNOptionsRules(...)])"
    ),
    "board_rules": (
        "请改用 market_rules=MarketRulesConfig(state_provider=..., "
        "rule_tables=[CNStockRules()])"
    ),
}


def _reject_removed_run_args(kwargs: Mapping[str, Any], api_name: str) -> None:
    for name, hint in _REMOVED_RUN_ARGS.items():
        if name in kwargs:
            raise TypeError(f"{api_name}.{name} 已删除：{hint}")


def _resolve_market_rules_arg(
    market_rules: Any, config: Optional[BacktestConfig]
) -> MarketRulesConfig:
    if market_rules is not None:
        if not isinstance(market_rules, MarketRulesConfig):
            raise TypeError(
                "market_rules must be a MarketRulesConfig instance, got "
                f"{type(market_rules).__name__}"
            )
        return market_rules
    if config is not None and config.market_rules is not None:
        if not isinstance(config.market_rules, MarketRulesConfig):
            raise TypeError("config.market_rules must be a MarketRulesConfig")
        return config.market_rules
    return MarketRulesConfig()


def _explicit_price_limit_maps_from_config(
    config: Optional[BacktestConfig],
) -> Tuple[Dict[str, Optional[float]], Dict[str, Optional[str]]]:
    """从 ``config.instruments_config`` 提取显式涨跌停比例与板块覆盖."""
    explicit_pct_by_symbol: Dict[str, Optional[float]] = {}
    board_by_symbol: Dict[str, Optional[str]] = {}
    if config is None or not config.instruments_config:
        return explicit_pct_by_symbol, board_by_symbol
    if isinstance(config.instruments_config, dict):
        inst_pairs: List[Tuple[Any, Any]] = list(config.instruments_config.items())
    else:
        inst_pairs = [
            (getattr(inst_conf, "symbol", None), inst_conf)
            for inst_conf in config.instruments_config
        ]
    for conf_symbol, inst_conf in inst_pairs:
        if conf_symbol is None:
            continue
        raw_pct = getattr(inst_conf, "price_limit_pct", None)
        raw_enforce = getattr(inst_conf, "enforce_price_limit", UNSET)
        if raw_enforce is not UNSET and raw_enforce is not None and not raw_enforce:
            # 品种级显式关闭涨跌停: 0 抑制规则表推导与后续缺列告警/报错
            explicit_pct_by_symbol[str(conf_symbol)] = 0.0
        elif raw_pct is not UNSET and raw_pct is not None:
            explicit_pct_by_symbol[str(conf_symbol)] = raw_pct
        raw_board = getattr(inst_conf, "board", None)
        if raw_board is not UNSET and raw_board is not None:
            board_by_symbol[str(conf_symbol)] = raw_board
    return explicit_pct_by_symbol, board_by_symbol


def _explicit_false_validation_switch(obj: Any, name: str) -> Any:
    """预构建对象上显式关闭的校验开关作为显式输入; 默认 True 视为未设置."""
    return False if getattr(obj, name, True) is False else UNSET


def _explicit_validation_switch_symbols_from_config(
    config: Optional[BacktestConfig],
) -> set[str]:
    """返回在 ``config.instruments_config`` 中显式设置校验开关的品种."""
    symbols: set[str] = set()
    if config is None or not config.instruments_config:
        return symbols
    if isinstance(config.instruments_config, dict):
        inst_pairs: List[Tuple[Any, Any]] = list(config.instruments_config.items())
    else:
        inst_pairs = [
            (getattr(inst_conf, "symbol", None), inst_conf)
            for inst_conf in config.instruments_config
        ]
    for conf_symbol, inst_conf in inst_pairs:
        if conf_symbol is None:
            continue
        raw_enforce = getattr(inst_conf, "enforce_price_limit", UNSET)
        if raw_enforce is not UNSET and raw_enforce is not None:
            symbols.add(str(conf_symbol))
    return symbols


_CHECKPOINT_DISPATCH_FIELDS = frozenset(
    {
        "commission_rate",
        "min_commission",
        "stamp_tax_rate",
        "transfer_fee_rate",
        "stamp_tax_schedule",
        "slippage",
    }
)
_CHECKPOINT_EXPLICIT_SOURCES = frozenset(
    {
        RuleSource.INSTRUMENT_CONFIG.value,
        RuleSource.INSTRUMENT_OBJECT.value,
        RuleSource.CHECKPOINT.value,
    }
)


def _restored_checkpoint_source(field_name: str, cp_source: Optional[str]) -> str:
    """存档字段的来源标签：品种级显式成本/滑点仍标 checkpoint 以便续跑下发."""
    if field_name in _CHECKPOINT_DISPATCH_FIELDS:
        if cp_source in _CHECKPOINT_EXPLICIT_SOURCES:
            return RuleSource.CHECKPOINT.value
        return cp_source or RuleSource.CHECKPOINT.value
    return RuleSource.CHECKPOINT.value


def _apply_checkpoint_spec(
    explicit_spec: Optional[InstrumentSpec],
    checkpoint_spec: Optional[InstrumentSpec],
    market_rules: MarketRulesConfig,
    *,
    keep_broker_profile: bool = False,
    override_fields: Optional[set[str]] = None,
) -> Optional[InstrumentSpec]:
    """合并 checkpoint 规格：显式配置字段优先，其余字段用存档值并标 checkpoint."""
    override_fields_set = set(override_fields or ())
    if checkpoint_spec is None:
        return explicit_spec
    explicit_keep = {
        RuleSource.INSTRUMENT_CONFIG.value,
        RuleSource.INSTRUMENT_OBJECT.value,
    }
    if keep_broker_profile:
        explicit_keep.add(RuleSource.BROKER_PROFILE.value)
    if explicit_spec is None:
        cp_sources = checkpoint_spec.sources
        cp_validation = checkpoint_spec.trading.validation
        cp_pct = checkpoint_spec.trading.price_limit_pct
        cp_explicit_price_off = (
            cp_sources.get("enforce_price_limit") in _EXPLICIT_OR_CHECKPOINT_SOURCES
            and checkpoint_spec.explicit_switches.get("price_limit") is False
        )
        cp_explicit_tick_off = (
            cp_sources.get("enforce_tick_size") in _EXPLICIT_OR_CHECKPOINT_SOURCES
            and checkpoint_spec.explicit_switches.get("tick_size") is False
        )
        cp_explicit_lot_off = (
            cp_sources.get("enforce_lot_size") in _EXPLICIT_OR_CHECKPOINT_SOURCES
            and checkpoint_spec.explicit_switches.get("lot_size") is False
        )
        merged = replace(
            checkpoint_spec,
            trading=replace(
                checkpoint_spec.trading,
                validation=ValidationFlags(
                    tick_size=(
                        False
                        if cp_explicit_tick_off
                        else (
                            cp_validation.tick_size
                            if cp_sources.get("enforce_tick_size") in explicit_keep
                            else bool(market_rules.enforce_tick_size)
                        )
                    ),
                    lot_size=(
                        False
                        if cp_explicit_lot_off
                        else (
                            cp_validation.lot_size
                            if cp_sources.get("enforce_lot_size") in explicit_keep
                            else bool(market_rules.enforce_lot_size)
                        )
                    ),
                    price_limit=bool(
                        not cp_explicit_price_off
                        and market_rules.enforce_price_limit
                        and not (cp_pct is not None and cp_pct <= 0)
                    ),
                ),
            ),
            sources={
                key: (
                    value
                    if key in ("identity", "board", "market", "asset_type")
                    else _restored_checkpoint_source(key, value)
                )
                for key, value in cp_sources.items()
            },
        )
    else:
        sources = dict(explicit_spec.sources)
        contract = explicit_spec.contract
        trading = explicit_spec.trading
        cost = explicit_spec.cost
        execution = explicit_spec.execution
        contract_updates: Dict[str, Any] = {}
        trading_updates: Dict[str, Any] = {}
        cost_updates: Dict[str, Any] = {}
        execution_updates: Dict[str, Any] = {}
        cp_contract = checkpoint_spec.contract
        cp_trading = checkpoint_spec.trading
        cp_cost = checkpoint_spec.cost
        cp_execution = checkpoint_spec.execution
        mapping = (
            ("multiplier", contract_updates, cp_contract, "multiplier"),
            ("tick_size", contract_updates, cp_contract, "tick_size"),
            ("lot_size", contract_updates, cp_contract, "lot_size"),
            ("min_quantity", contract_updates, cp_contract, "min_quantity"),
            ("quantity_step", contract_updates, cp_contract, "quantity_step"),
            ("sellable_after_days", trading_updates, cp_trading, "sellable_after_days"),
            ("price_limit_pct", trading_updates, cp_trading, "price_limit_pct"),
            ("margin_ratio", trading_updates, cp_trading, "margin_ratio"),
            ("session_template", trading_updates, cp_trading, "session_template"),
            ("commission_rate", cost_updates, cp_cost, "commission_rate"),
            ("min_commission", cost_updates, cp_cost, "min_commission"),
            ("stamp_tax_rate", cost_updates, cp_cost, "stamp_tax_rate"),
            ("transfer_fee_rate", cost_updates, cp_cost, "transfer_fee_rate"),
            ("stamp_tax_schedule", cost_updates, cp_cost, "stamp_tax_schedule"),
            ("slippage", execution_updates, cp_execution, "slippage"),
            ("volume_limit_pct", execution_updates, cp_execution, "volume_limit_pct"),
            ("round_fill_price", execution_updates, cp_execution, "round_fill_price"),
        )
        for field_name, updates, cp_obj, attr in mapping:
            if (
                field_name in override_fields_set
                or sources.get(field_name) in explicit_keep
            ):
                continue
            cp_value = getattr(cp_obj, attr)
            if field_name == "session_template" and cp_value is None:
                continue
            updates[attr] = cp_value
            sources[field_name] = _restored_checkpoint_source(
                field_name, checkpoint_spec.sources.get(field_name)
            )
        validation = trading.validation
        new_pct = trading_updates.get("price_limit_pct", trading.price_limit_pct)
        cp_explicit_pl_off = (
            checkpoint_spec.sources.get("enforce_price_limit")
            in _EXPLICIT_OR_CHECKPOINT_SOURCES
            and checkpoint_spec.explicit_switches.get("price_limit") is False
        )
        cp_explicit_tick_off = (
            checkpoint_spec.sources.get("enforce_tick_size")
            in _EXPLICIT_OR_CHECKPOINT_SOURCES
            and checkpoint_spec.explicit_switches.get("tick_size") is False
        )
        cp_explicit_lot_off = (
            checkpoint_spec.sources.get("enforce_lot_size")
            in _EXPLICIT_OR_CHECKPOINT_SOURCES
            and checkpoint_spec.explicit_switches.get("lot_size") is False
        )
        current_pl_source = sources.get("enforce_price_limit")
        current_pct_explicit = sources.get("price_limit_pct") in explicit_keep
        explicit_pl_off = (
            current_pl_source in explicit_keep
            and explicit_spec.explicit_switches.get("price_limit") is False
        ) or (
            cp_explicit_pl_off
            and current_pl_source not in explicit_keep
            and not current_pct_explicit
        )
        switches = dict(explicit_spec.explicit_switches)
        if (
            cp_explicit_pl_off
            and current_pl_source not in explicit_keep
            and not current_pct_explicit
        ):
            # 二次续跑时仍要识别出“存档显式关闭”这一来源.
            sources["enforce_price_limit"] = RuleSource.CHECKPOINT.value
            switches["price_limit"] = False
        current_tick_source = sources.get("enforce_tick_size")
        current_lot_source = sources.get("enforce_lot_size")
        restore_tick_off = (
            cp_explicit_tick_off
            and current_tick_source not in explicit_keep
            and explicit_spec.explicit_switches.get("tick_size") is not True
        )
        restore_lot_off = (
            cp_explicit_lot_off
            and current_lot_source not in explicit_keep
            and explicit_spec.explicit_switches.get("lot_size") is not True
        )
        if restore_tick_off:
            # 二次续跑时仍要识别出“存档显式关闭”这一来源.
            sources["enforce_tick_size"] = RuleSource.CHECKPOINT.value
            switches["tick_size"] = False
        if restore_lot_off:
            sources["enforce_lot_size"] = RuleSource.CHECKPOINT.value
            switches["lot_size"] = False
        if "price_limit_pct" in trading_updates or cp_explicit_pl_off:
            price_flag = bool(
                not explicit_pl_off and not (new_pct is not None and new_pct <= 0)
            )
        else:
            price_flag = validation.price_limit
        # tick/lot 开关不直接取存档的生效值(否则存档保存时被全局关闭压掉的 False
        # 无法被当前显式开关重开); 但存档的显式关闭(explicit_switches 为 False
        # 且来源为显式/checkpoint)要恢复, 与 price_limit 对称。
        trading_updates["validation"] = ValidationFlags(
            tick_size=False if restore_tick_off else validation.tick_size,
            lot_size=False if restore_lot_off else validation.lot_size,
            price_limit=price_flag,
        )
        merged = replace(
            explicit_spec,
            contract=(
                replace(contract, **contract_updates) if contract_updates else contract
            ),
            trading=(
                replace(trading, **trading_updates) if trading_updates else trading
            ),
            cost=replace(cost, **cost_updates) if cost_updates else cost,
            execution=(
                replace(execution, **execution_updates)
                if execution_updates
                else execution
            ),
            sources=sources,
            explicit_switches=switches,
        )
    # 全局开关关闭时品种级开关不能单独打开
    merged_validation = merged.trading.validation
    merged_pct = merged.trading.price_limit_pct
    return replace(
        merged,
        trading=replace(
            merged.trading,
            validation=ValidationFlags(
                tick_size=bool(
                    market_rules.enforce_tick_size and merged_validation.tick_size
                ),
                lot_size=bool(
                    market_rules.enforce_lot_size and merged_validation.lot_size
                ),
                price_limit=bool(
                    market_rules.enforce_price_limit
                    and merged_validation.price_limit
                    and not (merged_pct is not None and merged_pct <= 0)
                ),
            ),
        ),
    )


_EXPLICIT_INSTRUMENT_SOURCES = (
    RuleSource.INSTRUMENT_CONFIG.value,
    RuleSource.INSTRUMENT_OBJECT.value,
)
_EXPLICIT_OR_CHECKPOINT_SOURCES = (
    *_EXPLICIT_INSTRUMENT_SOURCES,
    RuleSource.CHECKPOINT.value,
)


def _handle_price_limit_missing(
    market_rules: MarketRulesConfig,
    specs: Mapping[str, InstrumentSpec],
    logger: logging.Logger,
    symbols_with_limit_columns: Optional[Iterable[str]] = None,
) -> None:
    """按 ``price_limit_missing`` 处理 CN 品种无涨跌停规则的情况."""
    if not market_rules.enforce_price_limit:
        return
    if market_rules.price_limit_missing == "allow":
        return
    covered = set(symbols_with_limit_columns or ())
    missing = sorted(
        sym
        for sym, spec in specs.items()
        if spec.identity.market == "CN"
        and spec.trading.price_limit_pct is None
        and sym not in covered
        and not (
            spec.sources.get("enforce_price_limit") in _EXPLICIT_OR_CHECKPOINT_SOURCES
            and spec.explicit_switches.get("price_limit") is False
        )
    )
    if not missing:
        return
    if market_rules.price_limit_missing == "error":
        raise ValueError(
            "price_limit_missing='error' 但这些品种无法确定涨跌停比例: "
            + ", ".join(missing)
        )
    for sym in missing:
        logger.warning("品种 %s 无涨跌停规则且无法推导涨跌停价，撮合将放行该品种", sym)


def _symbols_with_limit_columns(data: Any, up_key: str, down_key: str) -> set[str]:
    """从 DataFrame / {symbol: DataFrame} 中找出已有非空涨跌停列的品种."""
    result: set[str] = set()
    if isinstance(data, pd.DataFrame):
        cols = resolve_columns(data)
        has_cols = up_key in data.columns or down_key in data.columns
        if not has_cols:
            return result
        symbol_col = cols.get("symbol")
        if symbol_col is not None:
            for sym, group in data.groupby(symbol_col, sort=False):
                if _frame_has_limit_values(group, up_key, down_key):
                    result.add(str(sym))
        return result
    if isinstance(data, dict):
        for sym, frame in data.items():
            if isinstance(frame, pd.DataFrame) and _frame_has_limit_values(
                frame, up_key, down_key
            ):
                result.add(str(sym))
    return result


def _frame_has_limit_values(frame: pd.DataFrame, up_key: str, down_key: str) -> bool:
    for key in (up_key, down_key):
        if key in frame.columns:
            if pd.to_numeric(frame[key], errors="coerce").notna().any():
                return True
    return False


def _tick_size_map_from_config(config: Any) -> Dict[str, float]:
    """从配置的 ``instruments_config`` 提取各标的 ``tick_size``, 缺省 0.01."""
    ticks: Dict[str, float] = {}
    if config is None:
        return ticks
    items = getattr(config, "instruments_config", None) or []
    if isinstance(items, dict):
        items = list(items.values())
    for inst in items:
        sym = getattr(inst, "symbol", None)
        if not sym:
            continue
        tick = getattr(inst, "tick_size", None)
        if tick is not None and tick is not UNSET:
            ticks[str(sym)] = float(tick)
            continue
        preset = getattr(inst, "product_preset", None)
        if preset:
            preset_tick = expand_product_preset(str(preset)).get("tick_size")
            if preset_tick is not None:
                ticks[str(sym)] = float(preset_tick)
    return ticks


def _derive_frame_price_limits(
    frame: pd.DataFrame,
    symbol: str,
    resolver: Any,
    tick_size: float,
    *,
    static_price_limit_pct: Optional[float] = None,
    explicit_price_limit_pct: Optional[float] = None,
    board: Optional[str] = None,
    price_limit_table: Optional[Any] = None,
    timezone: Optional[str] = None,
) -> Optional[Tuple[List[Optional[float]], List[Optional[float]]]]:
    """按单标的行情帧的收盘价推导逐行涨跌停价; 缺收盘价或时间列返回 ``None``.

    带时区的时间戳先换算到 ``timezone``(交易所时区), 再按交易日推导前收盘;
    naive 时间戳视为交易所本地时间, 原样使用。``explicit_price_limit_pct``
    为品种显式比例（含 ``0``），优先于当日状态；``static_price_limit_pct``
    保留旧的静态比例入口，两者都缺省时按板块与交易日查 ``price_limit_table``。
    板块未显式给出时按代码前缀推断。
    """
    cols = resolve_columns(frame)
    close_col = cols.get("close")
    if close_col is None or frame.empty:
        return None
    if isinstance(frame.index, pd.DatetimeIndex):
        timestamps: List[Any] = list(frame.index)
    else:
        ts_col = cols.get("timestamp")
        if ts_col is None:
            return None
        timestamps = list(pd.to_datetime(frame[ts_col], errors="coerce"))
    if timezone is not None:
        normalized: List[Any] = []
        for ts in timestamps:
            stamp = pd.Timestamp(ts)
            if stamp is not pd.NaT and stamp.tzinfo is not None:
                stamp = stamp.tz_convert(timezone)
            normalized.append(stamp)
        timestamps = normalized
    resolved_board = board
    if resolved_board is None:
        resolved_market, _ = resolve_market(None, symbol, timezone)
        resolved_board, _ = resolve_board(None, symbol, resolved_market)
    closes = [
        float(v) if pd.notna(v) else None
        for v in pd.to_numeric(frame[close_col], errors="coerce").tolist()
    ]
    prev_col = cols.get("prev_close") or cols.get("pre_close")
    if prev_col is None:
        lower_cols = {str(c).lower(): c for c in frame.columns}
        prev_col = lower_cols.get("prev_close") or lower_cols.get("pre_close")
    prev_closes: Optional[List[Optional[float]]] = None
    if prev_col is not None:
        prev_closes = [
            float(v) if pd.notna(v) else None
            for v in pd.to_numeric(frame[prev_col], errors="coerce").tolist()
        ]

    def _static_pct(ts: Any) -> Optional[float]:
        if static_price_limit_pct is not None:
            return static_price_limit_pct
        if resolved_board is None or price_limit_table is None:
            return None
        stamp = pd.Timestamp(ts)
        if pd.isna(stamp):
            return None
        day = stamp.date()
        entry = price_limit_table.lookup(resolved_board, day)
        return entry.pct if entry is not None else None

    # 撮合用时间升序: 先排序计算前收盘, 再映射回原行序
    order = sorted(range(len(timestamps)), key=lambda i: timestamps[i])
    sorted_closes = [closes[i] for i in order]
    sorted_ts = [timestamps[i] for i in order]
    up_sorted, down_sorted = derive_price_limits(
        sorted_closes,
        sorted_ts,
        resolver,
        symbol,
        tick_size=tick_size,
        prev_closes=(
            [prev_closes[i] for i in order] if prev_closes is not None else None
        ),
        explicit_price_limit_pct=explicit_price_limit_pct,
        static_price_limit_pct=_static_pct,
    )
    up: List[Optional[float]] = [None] * len(timestamps)
    down: List[Optional[float]] = [None] * len(timestamps)
    for pos, original_index in enumerate(order):
        up[original_index] = up_sorted[pos]
        down[original_index] = down_sorted[pos]
    return up, down


def _fill_limit_columns(
    frame: pd.DataFrame,
    up: Sequence[Optional[float]],
    down: Sequence[Optional[float]],
    up_key: str,
    down_key: str,
) -> Optional[pd.DataFrame]:
    """只填补缺失或为 NaN 的涨跌停价单元格; 没有可填内容时返回 ``None``."""
    existing_up = frame[up_key] if up_key in frame.columns else None
    existing_down = frame[down_key] if down_key in frame.columns else None

    def _series(values: Sequence[Optional[float]], existing: Any) -> Any:
        derived = pd.Series(list(values), index=frame.index, dtype="float64")
        if existing is None:
            return derived
        existing_num = pd.to_numeric(existing, errors="coerce")
        return derived.where(existing_num.isna(), existing_num)

    new_up = _series(up, existing_up)
    new_down = _series(down, existing_down)
    if new_up.isna().all() and new_down.isna().all():
        return None
    result = frame.copy()
    if up_key in result.columns and down_key in result.columns:
        existing_up_num = pd.to_numeric(result[up_key], errors="coerce")
        existing_down_num = pd.to_numeric(result[down_key], errors="coerce")
        if (existing_up_num.notna() | new_up.isna()).all() and (
            existing_down_num.notna() | new_down.isna()
        ).all():
            return None
    if up_key not in result.columns or new_up.notna().any():
        result[up_key] = new_up
    if down_key not in result.columns or new_down.notna().any():
        result[down_key] = new_down
    return result


def _maybe_derive_price_limit_columns(
    data: Any,
    resolver: Any,
    market_rules: Optional[MarketRulesConfig],
    symbols: Any,
    config: Any,
    *,
    static_price_limit_by_symbol: Optional[Mapping[str, Optional[float]]] = None,
    explicit_price_limit_by_symbol: Optional[Mapping[str, Optional[float]]] = None,
    price_limit_table: Optional[Any] = None,
    board_by_symbol: Optional[Mapping[str, Optional[str]]] = None,
) -> Any:
    """行情缺涨跌停列时, 按显式静态比例、板块规则表或当日状态推导并补齐.

    仅在 ``MarketRulesConfig.enforce_price_limit=True`` 且输入是 DataFrame 或
    ``{symbol: DataFrame}`` 时生效; 已有且非 NaN 的涨跌停单元格保持原值不变;
    当日状态与静态比例都未给出 ``price_limit_pct`` 的行保持缺失(撮合层放行)。
    ``explicit_price_limit_by_symbol`` 对应品种显式 ``InstrumentConfig.price_limit_pct``
    （含 ``0``，优先于当日状态）；板块缺省时按代码前缀推断，tick 缺省按资产类型
    取（基金/债券 0.001，其余 0.01）。
    """
    if market_rules is None or not market_rules.enforce_price_limit:
        return data
    up_key = market_rules.limit_up_key
    down_key = market_rules.limit_down_key
    table = price_limit_table or market_rules.price_limit_table
    tick_map = _tick_size_map_from_config(config)
    timezone = getattr(config, "timezone", None)
    asset_types: Dict[str, Any] = {}
    inst_items = getattr(config, "instruments_config", None) or []
    if isinstance(inst_items, dict):
        for inst_symbol, inst_conf in inst_items.items():
            asset_value = _effective_asset_type(inst_conf)
            if asset_value is not UNSET and asset_value is not None:
                asset_types[str(inst_symbol)] = asset_value
    else:
        for inst_conf in inst_items:
            inst_symbol = getattr(inst_conf, "symbol", None)
            asset_value = _effective_asset_type(inst_conf)
            if (
                inst_symbol is not None
                and asset_value is not UNSET
                and asset_value is not None
            ):
                asset_types[str(inst_symbol)] = asset_value

    def _tick_for(sym: str) -> float:
        if sym in tick_map:
            return tick_map[sym]
        asset_type = asset_types.get(sym)
        if asset_type is None:
            resolved_market, _ = resolve_market(None, sym, timezone)
            inferred_board, _ = resolve_board(None, sym, resolved_market)
            asset_type = "FUND" if inferred_board in {"fund", "bond"} else "STOCK"
        return _default_tick_size_for_asset_type(asset_type)

    def _explicit_pct(sym: str) -> Optional[float]:
        if explicit_price_limit_by_symbol is None:
            return None
        return explicit_price_limit_by_symbol.get(sym)

    fallback_symbol = symbols if isinstance(symbols, str) else None
    if isinstance(data, pd.DataFrame):
        cols = resolve_columns(data)
        symbol_col = cols.get("symbol")
        if symbol_col is not None:
            pieces: List[pd.DataFrame] = []
            changed = False
            for sym, group in data.groupby(symbol_col, sort=False):
                sym_str = str(sym)
                static_pct = (
                    static_price_limit_by_symbol.get(sym_str)
                    if static_price_limit_by_symbol is not None
                    else None
                )
                board = (
                    board_by_symbol.get(sym_str)
                    if board_by_symbol is not None
                    else None
                )
                derived = _derive_frame_price_limits(
                    group,
                    sym_str,
                    resolver,
                    _tick_for(sym_str),
                    static_price_limit_pct=static_pct,
                    explicit_price_limit_pct=_explicit_pct(sym_str),
                    board=board,
                    price_limit_table=table,
                    timezone=timezone,
                )
                filled = None
                if derived is not None:
                    filled = _fill_limit_columns(
                        group, derived[0], derived[1], up_key, down_key
                    )
                if filled is not None:
                    pieces.append(filled)
                    changed = True
                else:
                    pieces.append(group)
            if not changed:
                return data
            return pd.concat(pieces).sort_index(kind="stable")
        if fallback_symbol is None:
            return data
        static_pct = (
            static_price_limit_by_symbol.get(fallback_symbol)
            if static_price_limit_by_symbol is not None
            else None
        )
        board = (
            board_by_symbol.get(fallback_symbol)
            if board_by_symbol is not None
            else None
        )
        derived = _derive_frame_price_limits(
            data,
            fallback_symbol,
            resolver,
            _tick_for(fallback_symbol),
            static_price_limit_pct=static_pct,
            explicit_price_limit_pct=_explicit_pct(fallback_symbol),
            board=board,
            price_limit_table=table,
            timezone=timezone,
        )
        if derived is None:
            return data
        filled = _fill_limit_columns(data, derived[0], derived[1], up_key, down_key)
        return filled if filled is not None else data
    if isinstance(data, dict):
        changed = False
        out: Dict[Any, Any] = {}
        for sym, item in data.items():
            if isinstance(item, pd.DataFrame):
                sym_str = str(sym)
                static_pct = (
                    static_price_limit_by_symbol.get(sym_str)
                    if static_price_limit_by_symbol is not None
                    else None
                )
                board = (
                    board_by_symbol.get(sym_str)
                    if board_by_symbol is not None
                    else None
                )
                derived = _derive_frame_price_limits(
                    item,
                    sym_str,
                    resolver,
                    _tick_for(sym_str),
                    static_price_limit_pct=static_pct,
                    explicit_price_limit_pct=_explicit_pct(sym_str),
                    board=board,
                    price_limit_table=table,
                    timezone=timezone,
                )
                filled = None
                if derived is not None:
                    filled = _fill_limit_columns(
                        item, derived[0], derived[1], up_key, down_key
                    )
                if filled is not None:
                    out[sym] = filled
                    changed = True
                else:
                    out[sym] = item
            else:
                out[sym] = item
        if not changed:
            return data
        # Rust 侧 BarColumns 的 extra 列要求各标的列集合一致: 仅给能推导涨跌停
        # 的品种补列会让其他品种(期货等)缺列, 排序时 extra 列长度错位。给缺列
        # 的品种补全 NaN 列(0/NaN 在撮合侧按"无涨跌停"处理)。
        for sym_key, item in list(out.items()):
            if not isinstance(item, pd.DataFrame):
                continue
            if up_key in item.columns and down_key in item.columns:
                continue
            padded = item.copy()
            if up_key not in padded.columns:
                padded[up_key] = float("nan")
            if down_key not in padded.columns:
                padded[down_key] = float("nan")
            out[sym_key] = padded
        return out
    return data


def _resolve_zero_volume_orders(value: Any, saved: Any = None) -> str:
    """``zero_volume_orders`` 的生效值: 显式入参 > 存档(续跑) > ``"reject"``."""
    resolved = value if value is not None else (saved or "reject")
    if resolved not in ("reject", "keep_intraday"):
        raise ValueError(
            f"zero_volume_orders 须为 'reject' 或 'keep_intraday'，收到 {resolved!r}"
        )
    return str(resolved)


def _normalize_stamp_tax_schedule(
    schedule: Any,
) -> List[Tuple[dt_module.date, float]]:
    """把印花税时间表整理成按生效日升序的 ``(date, 税率)`` 列表.

    每项是 ``(生效日, 税率)``; 生效日接受 ``"YYYY-MM-DD"`` 字符串、``date``、
    ``datetime`` 或 ``pd.Timestamp``。生效日重复、税率为负或不是有限数时报错。
    """
    entries: List[Tuple[dt_module.date, float]] = []
    try:
        items = list(schedule)
    except TypeError:
        raise TypeError(
            "stamp_tax_schedule 应为 (生效日, 税率) 的列表，如 "
            '[("2008-09-19", 0.001), ("2023-08-28", 0.0005)]'
        ) from None
    for item in items:
        try:
            effective, rate = item
            day = pd.Timestamp(effective).date()
            value = float(rate)
        except (TypeError, ValueError):
            raise ValueError(
                f"stamp_tax_schedule 的每一项应为 (生效日, 税率)，收到 {item!r}"
            ) from None
        if pd.isna(pd.Timestamp(effective)) or not np.isfinite(value) or value < 0:
            raise ValueError(
                f"stamp_tax_schedule 的生效日须为有效日期、税率须为非负有限数，"
                f"收到 {item!r}"
            )
        entries.append((day, value))
    days = [day for day, _ in entries]
    if len(set(days)) != len(days):
        raise ValueError("stamp_tax_schedule 里有重复的生效日")
    return sorted(entries)


def _resolve_stamp_tax_schedule(
    schedule: Any,
    *,
    rate_explicit: bool,
    broker_profile_values: Dict[str, Any],
) -> List[Tuple[dt_module.date, float]]:
    """决定本次回测用的印花税时间表; 返回空列表表示全程用固定税率.

    优先级: 显式传入的时间表 > 显式传入的固定税率(不查表) > broker_profile 模板
    的时间表。固定税率与时间表同时显式传入时报错(两者含义冲突)。
    """
    if schedule is not None:
        if rate_explicit:
            raise ValueError(
                "stamp_tax_rate 与 stamp_tax_schedule 不能同时传：前者是全程固定"
                "税率，后者按成交日查表，请只保留一个"
            )
        return _normalize_stamp_tax_schedule(schedule)
    if rate_explicit:
        return []
    return _normalize_stamp_tax_schedule(
        broker_profile_values.get("stamp_tax_schedule") or ()
    )


def _resolve_stock_fee_rules(
    *,
    commission_policy: Optional[CommissionPolicy],
    commission_rate: Optional[float],
    stamp_tax_rate: Optional[float],
    transfer_fee_rate: Optional[float],
    min_commission: Optional[float],
    broker_profile_values: Dict[str, Any],
    strategy_config: Optional[Any],
) -> Tuple[CommissionPolicy, float, float, float]:
    resolved_commission_policy = _normalize_commission_policy(
        cast(Optional[Dict[str, Any]], commission_policy),
        scope="commission_policy",
    )
    if resolved_commission_policy is None and commission_rate is not None:
        resolved_commission_policy = {
            "type": "percent",
            "value": float(commission_rate),
        }
    resolved_stamp_tax_rate = stamp_tax_rate
    resolved_transfer_fee_rate = transfer_fee_rate
    resolved_min_commission = min_commission

    if resolved_commission_policy is None:
        profile_commission_rate = cast(
            Optional[float], broker_profile_values.get("commission_rate")
        )
        if profile_commission_rate is not None:
            resolved_commission_policy = {
                "type": "percent",
                "value": float(profile_commission_rate),
            }
    if resolved_stamp_tax_rate is None:
        resolved_stamp_tax_rate = cast(
            Optional[float], broker_profile_values.get("stamp_tax_rate")
        )
    if resolved_transfer_fee_rate is None:
        resolved_transfer_fee_rate = cast(
            Optional[float], broker_profile_values.get("transfer_fee_rate")
        )
    if resolved_min_commission is None:
        resolved_min_commission = cast(
            Optional[float], broker_profile_values.get("min_commission")
        )

    if strategy_config is not None:
        if resolved_commission_policy is None:
            resolved_commission_policy = _normalize_commission_policy(
                cast(
                    Optional[Dict[str, Any]],
                    getattr(strategy_config, "commission_policy", None),
                ),
                scope="strategy_config.commission_policy",
            )
        if resolved_commission_policy is None:
            config_commission_rate = cast(
                Optional[float], getattr(strategy_config, "commission_rate", None)
            )
            if config_commission_rate is not None:
                resolved_commission_policy = {
                    "type": "percent",
                    "value": float(config_commission_rate),
                }
        if resolved_stamp_tax_rate is None:
            resolved_stamp_tax_rate = cast(
                Optional[float], getattr(strategy_config, "stamp_tax_rate", None)
            )
        if resolved_transfer_fee_rate is None:
            resolved_transfer_fee_rate = cast(
                Optional[float], getattr(strategy_config, "transfer_fee_rate", None)
            )
        if resolved_min_commission is None:
            resolved_min_commission = cast(
                Optional[float], getattr(strategy_config, "min_commission", None)
            )

    if resolved_commission_policy is None:
        resolved_commission_policy = {"type": "percent", "value": 0.0}

    return (
        resolved_commission_policy,
        float(resolved_stamp_tax_rate if resolved_stamp_tax_rate is not None else 0.0),
        float(resolved_transfer_fee_rate or 0.0),
        float(resolved_min_commission or 0.0),
    )


def _apply_strategy_config_overrides(
    *,
    strategy_config: Optional[Any],
    strategy_id: Optional[str],
    strategies_by_slot: Optional[
        Dict[str, Union[Type[Strategy], Strategy, Callable[[Any, Bar], None]]]
    ],
    strategy_max_order_value: Optional[Dict[str, float]],
    strategy_max_order_size: Optional[Dict[str, float]],
    strategy_max_position_size: Optional[Dict[str, float]],
    strategy_max_daily_loss: Optional[Dict[str, float]],
    strategy_max_drawdown: Optional[Dict[str, float]],
    strategy_reduce_only_after_risk: Optional[Dict[str, bool]],
    strategy_risk_cooldown_bars: Optional[Dict[str, int]],
    strategy_priority: Optional[Dict[str, int]],
    strategy_risk_budget: Optional[Dict[str, float]],
    strategy_fill_policy: Optional[Dict[str, FillMode]],
    strategy_slippage: Optional[Dict[str, SlippageInput]],
    strategy_commission: Optional[Dict[str, CommissionPolicy]],
    portfolio_risk_budget: Optional[float],
    strategy_runtime_config: Optional[Union[StrategyRuntimeConfig, Dict[str, Any]]],
    strategy_source: Optional[Union[str, bytes, os.PathLike[str]]],
    strategy_loader: Optional[str],
    strategy_loader_options: Optional[Dict[str, Any]],
) -> Tuple[
    Optional[str],
    Optional[Dict[str, Union[Type[Strategy], Strategy, Callable[[Any, Bar], None]]]],
    Optional[Dict[str, float]],
    Optional[Dict[str, float]],
    Optional[Dict[str, float]],
    Optional[Dict[str, float]],
    Optional[Dict[str, float]],
    Optional[Dict[str, bool]],
    Optional[Dict[str, int]],
    Optional[Dict[str, int]],
    Optional[Dict[str, float]],
    Optional[Dict[str, FillMode]],
    Optional[Dict[str, SlippageInput]],
    Optional[Dict[str, CommissionPolicy]],
    Optional[float],
    Optional[Union[StrategyRuntimeConfig, Dict[str, Any]]],
    Optional[Union[str, bytes, os.PathLike[str]]],
    Optional[str],
    Optional[Dict[str, Any]],
]:
    if strategy_config is None:
        return (
            strategy_id,
            strategies_by_slot,
            strategy_max_order_value,
            strategy_max_order_size,
            strategy_max_position_size,
            strategy_max_daily_loss,
            strategy_max_drawdown,
            strategy_reduce_only_after_risk,
            strategy_risk_cooldown_bars,
            strategy_priority,
            strategy_risk_budget,
            strategy_fill_policy,
            strategy_slippage,
            strategy_commission,
            portfolio_risk_budget,
            strategy_runtime_config,
            strategy_source,
            strategy_loader,
            strategy_loader_options,
        )

    if strategy_id is None:
        strategy_id = cast(Optional[str], getattr(strategy_config, "strategy_id", None))
    if strategies_by_slot is None:
        strategies_by_slot = cast(
            Optional[
                Dict[str, Union[Type[Strategy], Strategy, Callable[[Any, Bar], None]]]
            ],
            getattr(strategy_config, "strategies_by_slot", None),
        )
    if strategy_max_order_value is None:
        strategy_max_order_value = cast(
            Optional[Dict[str, float]],
            getattr(strategy_config, "strategy_max_order_value", None),
        )
    if strategy_max_order_size is None:
        strategy_max_order_size = cast(
            Optional[Dict[str, float]],
            getattr(strategy_config, "strategy_max_order_size", None),
        )
    if strategy_max_position_size is None:
        strategy_max_position_size = cast(
            Optional[Dict[str, float]],
            getattr(strategy_config, "strategy_max_position_size", None),
        )
    if strategy_max_daily_loss is None:
        strategy_max_daily_loss = cast(
            Optional[Dict[str, float]],
            getattr(strategy_config, "strategy_max_daily_loss", None),
        )
    if strategy_max_drawdown is None:
        strategy_max_drawdown = cast(
            Optional[Dict[str, float]],
            getattr(strategy_config, "strategy_max_drawdown", None),
        )
    if strategy_reduce_only_after_risk is None:
        strategy_reduce_only_after_risk = cast(
            Optional[Dict[str, bool]],
            getattr(strategy_config, "strategy_reduce_only_after_risk", None),
        )
    if strategy_risk_cooldown_bars is None:
        strategy_risk_cooldown_bars = cast(
            Optional[Dict[str, int]],
            getattr(strategy_config, "strategy_risk_cooldown_bars", None),
        )
    if strategy_priority is None:
        strategy_priority = cast(
            Optional[Dict[str, int]],
            getattr(strategy_config, "strategy_priority", None),
        )
    if strategy_risk_budget is None:
        strategy_risk_budget = cast(
            Optional[Dict[str, float]],
            getattr(strategy_config, "strategy_risk_budget", None),
        )
    if strategy_fill_policy is None:
        strategy_fill_policy = cast(
            Optional[Dict[str, FillMode]],
            getattr(strategy_config, "strategy_fill_policy", None),
        )
    if strategy_slippage is None:
        strategy_slippage = cast(
            Optional[Dict[str, SlippageInput]],
            getattr(strategy_config, "strategy_slippage", None),
        )
    if strategy_commission is None:
        strategy_commission = cast(
            Optional[Dict[str, CommissionPolicy]],
            getattr(strategy_config, "strategy_commission", None),
        )
    if portfolio_risk_budget is None:
        portfolio_risk_budget = cast(
            Optional[float],
            getattr(strategy_config, "portfolio_risk_budget", None),
        )
    if strategy_source is None:
        strategy_source = cast(
            Optional[Union[str, bytes, os.PathLike[str]]],
            getattr(strategy_config, "strategy_source", None),
        )
    if strategy_loader is None:
        strategy_loader = cast(
            Optional[str],
            getattr(strategy_config, "strategy_loader", None),
        )
    if strategy_loader_options is None:
        strategy_loader_options = cast(
            Optional[Dict[str, Any]],
            getattr(strategy_config, "strategy_loader_options", None),
        )

    return (
        strategy_id,
        strategies_by_slot,
        strategy_max_order_value,
        strategy_max_order_size,
        strategy_max_position_size,
        strategy_max_daily_loss,
        strategy_max_drawdown,
        strategy_reduce_only_after_risk,
        strategy_risk_cooldown_bars,
        strategy_priority,
        strategy_risk_budget,
        strategy_fill_policy,
        strategy_slippage,
        strategy_commission,
        portfolio_risk_budget,
        strategy_runtime_config,
        strategy_source,
        strategy_loader,
        strategy_loader_options,
    )


def _validate_strategy_risk_inputs(
    *,
    strategies_by_slot: Optional[
        Dict[str, Union[Type[Strategy], Strategy, Callable[[Any, Bar], None]]]
    ],
    strategy_max_order_value: Optional[Dict[str, float]],
    strategy_max_order_size: Optional[Dict[str, float]],
    strategy_max_position_size: Optional[Dict[str, float]],
    strategy_max_daily_loss: Optional[Dict[str, float]],
    strategy_max_drawdown: Optional[Dict[str, float]],
    strategy_reduce_only_after_risk: Optional[Dict[str, bool]],
    strategy_risk_cooldown_bars: Optional[Dict[str, int]],
    strategy_priority: Optional[Dict[str, int]],
    strategy_risk_budget: Optional[Dict[str, float]],
    portfolio_risk_budget: Optional[float],
    risk_budget_mode: str,
) -> Tuple[Optional[float], str]:
    if strategies_by_slot is not None and not isinstance(strategies_by_slot, dict):
        raise TypeError("strategies_by_slot must be a dict when provided")
    if strategy_max_order_value is not None and not isinstance(
        strategy_max_order_value, dict
    ):
        raise TypeError("strategy_max_order_value must be a dict when provided")
    if strategy_max_order_size is not None and not isinstance(
        strategy_max_order_size, dict
    ):
        raise TypeError("strategy_max_order_size must be a dict when provided")
    if strategy_max_position_size is not None and not isinstance(
        strategy_max_position_size, dict
    ):
        raise TypeError("strategy_max_position_size must be a dict when provided")
    if strategy_max_daily_loss is not None and not isinstance(
        strategy_max_daily_loss, dict
    ):
        raise TypeError("strategy_max_daily_loss must be a dict when provided")
    if strategy_max_drawdown is not None and not isinstance(
        strategy_max_drawdown, dict
    ):
        raise TypeError("strategy_max_drawdown must be a dict when provided")
    if strategy_reduce_only_after_risk is not None and not isinstance(
        strategy_reduce_only_after_risk, dict
    ):
        raise TypeError("strategy_reduce_only_after_risk must be a dict when provided")
    if strategy_risk_cooldown_bars is not None and not isinstance(
        strategy_risk_cooldown_bars, dict
    ):
        raise TypeError("strategy_risk_cooldown_bars must be a dict when provided")
    if strategy_priority is not None and not isinstance(strategy_priority, dict):
        raise TypeError("strategy_priority must be a dict when provided")
    if strategy_risk_budget is not None and not isinstance(strategy_risk_budget, dict):
        raise TypeError("strategy_risk_budget must be a dict when provided")
    if portfolio_risk_budget is not None:
        portfolio_risk_budget = float(portfolio_risk_budget)
        if not pd.notna(portfolio_risk_budget) or portfolio_risk_budget < 0.0:
            raise ValueError("portfolio_risk_budget must be >= 0")
    normalized_mode = str(risk_budget_mode).strip().lower()
    if normalized_mode not in {"order_notional", "trade_notional"}:
        raise ValueError(
            "risk_budget_mode must be 'order_notional' or 'trade_notional'"
        )
    return portfolio_risk_budget, normalized_mode


def _normalize_strategy_fill_policy_map(
    strategy_fill_policy: Optional[Dict[str, FillMode]],
    configured_slot_ids: Sequence[str],
    logger: logging.Logger,
) -> Optional[Dict[str, FillPolicy]]:
    if not strategy_fill_policy:
        return None
    if not isinstance(strategy_fill_policy, dict):
        raise TypeError("strategy_fill_policy must be a dict when provided")
    normalized: Dict[str, FillPolicy] = {}
    for strategy_key, raw_policy in strategy_fill_policy.items():
        strategy_key_str = str(strategy_key).strip()
        if not strategy_key_str:
            raise ValueError("strategy_fill_policy contains empty strategy id")
        if not isinstance(raw_policy, FillMode):
            raise TypeError(
                f"strategy_fill_policy[{strategy_key_str}] must be a FillMode "
                "(NextOpen(), CurrentClose(...), ...)"
            )
        price_basis, bar_offset, temporal = raw_policy._to_core()
        normalized[strategy_key_str] = {
            "price_basis": price_basis,
            "bar_offset": int(bar_offset),
            "temporal": temporal,
        }
    unknown_keys = sorted(set(normalized.keys()).difference(set(configured_slot_ids)))
    if unknown_keys:
        raise ValueError(
            "strategy_fill_policy contains unknown strategy id(s): "
            + ",".join(unknown_keys)
        )
    return normalized


def _normalize_strategy_slippage_map(
    strategy_slippage: Optional[Dict[str, SlippageInput]],
    configured_slot_ids: Sequence[str],
    logger: logging.Logger,
) -> Optional[Dict[str, SlippagePolicy]]:
    if not strategy_slippage:
        return None
    if not isinstance(strategy_slippage, dict):
        raise TypeError("strategy_slippage must be a dict when provided")
    normalized: Dict[str, SlippagePolicy] = {}
    for strategy_key, raw_slippage in strategy_slippage.items():
        strategy_key_str = str(strategy_key).strip()
        if not strategy_key_str:
            raise ValueError("strategy_slippage contains empty strategy id")
        normalized[strategy_key_str] = _normalize_slippage_policy(
            raw_slippage,
            logger=logger,
            scope=f"strategy_slippage[{strategy_key_str}]",
        )
    unknown_keys = sorted(set(normalized.keys()).difference(set(configured_slot_ids)))
    if unknown_keys:
        raise ValueError(
            "strategy_slippage contains unknown strategy id(s): "
            + ",".join(unknown_keys)
        )
    return normalized


def _apply_fund_fee_rules(
    engine: Any,
    *,
    commission_policy: CommissionPolicy,
    transfer_fee_rate: float,
    min_commission: float,
    kwargs: Dict[str, Any],
) -> None:
    """全局费率同样作用于基金; ``fund_commission`` 系列参数单独给基金设置时优先.

    只影响 ChinaMarket(SimpleMarket 所有资产共用一份费率, 引擎侧对其不做处理)。
    印花税不作用于基金: 场内基金不收印花税, 基金配置的印花税保持 0。
    此前基金一直按引擎默认(万三 + 过户费 + 最低 5 元)收费, 全局费率参数不生效。
    """
    if hasattr(engine, "set_fund_fee_policy"):
        engine.set_fund_fee_policy(
            commission_policy["type"],
            float(commission_policy["value"]),
            float(transfer_fee_rate),
            float(min_commission),
        )
    if "fund_commission" in kwargs:
        engine.set_fund_fee_rules(
            kwargs["fund_commission"],
            kwargs.get("fund_transfer_fee", 0.0),
            kwargs.get("fund_min_commission", 0.0),
        )


def _apply_option_market_rules(
    engine: Any,
    *,
    options_rules: Optional[CNOptionsRules],
    has_futures_instruments: bool,
    commission_policy: CommissionPolicy,
    logger: logging.Logger,
) -> bool:
    """含期权标的(且未走期货市场)时的市场选择; 返回是否选了 ChinaMarket.

    run_backtest 与 run_from_checkpoint 共用, 保证冷热启动口径一致。
    """
    # 同 run_backtest 的 commission_rate 推导(DEFAULT_COMMISSION_RATE = 0.0)。
    commission_rate = (
        float(commission_policy["value"])
        if commission_policy["type"] == "percent"
        else 0.0
    )
    # 期权按张计费、行权结算费都只在 ChinaMarket 里实现; SimpleMarket 会按成交额
    # 百分比收期权费用, 口径完全不对。只有显式 use_china_market=False 才走 Simple。
    if options_rules is None or options_rules.use_china_market:
        engine.use_china_market()
        return True
    if hasattr(engine, "use_simple_market_policy"):
        cast(Any, engine).use_simple_market_policy(
            commission_policy["type"], float(commission_policy["value"])
        )
    else:
        engine.use_simple_market(commission_rate)
    return False


def _apply_futures_global_fee_policy(
    engine: Any,
    *,
    futures_rules: Optional[CNFuturesRules],
    has_futures_instruments: bool,
    commission_policy: CommissionPolicy,
    logger: logging.Logger,
) -> None:
    """ChinaMarket 下未配置 ``CNFuturesRules`` 时, 把全局费率下发到期货.

    市场模型与 T+1 解耦后, 期货默认也走 ChinaMarket(与股票/基金同一市场配置)。
    ChinaMarket 的期货费率只支持按成交额百分比; 没有 ``CNFuturesRules`` 时
    用全局 ``commission_policy`` 的百分比费率, 否则沿用 ``FuturesConfig`` 缺省。
    """
    if not has_futures_instruments or futures_rules is not None:
        return
    if commission_policy["type"] == "percent":
        engine.set_futures_fee_rules(float(commission_policy["value"]))
    else:
        logger.warning(
            "ChinaMarket futures fees only support a percent rate; "
            "commission_policy type %r cannot be applied to futures, "
            "which fall back to the default futures rate. Configure "
            "CNFuturesRules.fee_by_symbol_prefix or "
            "InstrumentConfig.commission_rate for futures explicitly.",
            commission_policy["type"],
        )


def _apply_futures_rules_config(
    engine: Any,
    futures_rules: Optional[CNFuturesRules],
    market_rules: MarketRulesConfig,
    has_futures_instruments: bool,
    logger: logging.Logger,
) -> None:
    """把期货规则表的费率规则下发给引擎(run_backtest 与续跑共用).

    校验开关已按品种折入 ``Instrument.validation``，不再在此下发。
    """
    if futures_rules is None or not has_futures_instruments:
        return
    for prefix, commission_rate_value in futures_rules.fee_rules_by_prefix().items():
        if hasattr(engine, "set_futures_fee_rules_by_prefix"):
            cast(Any, engine).set_futures_fee_rules_by_prefix(
                prefix, commission_rate_value
            )
        else:
            logger.warning(
                "set_futures_fee_rules_by_prefix is not available "
                "in current engine binary"
            )
            break


def _apply_option_fee_rules(
    engine: Any,
    options_rules: Optional[CNOptionsRules],
    logger: logging.Logger,
    *,
    log_strategy_id: Optional[str] = None,
) -> None:
    """下发全局期权费率与按品种前缀的期权费率规则(调用方保证含期权标的)."""
    option_fees = options_rules or CNOptionsRules()
    engine.set_option_fee_rules(
        float(option_fees.commission_per_contract),
        float(option_fees.exchange_fee_per_contract),
        float(option_fees.clearing_fee_per_contract),
        float(option_fees.exercise_fee_per_contract),
        bool(option_fees.sell_open_exempt),
    )
    for option_fee_rule in option_fees.fee_by_symbol_prefix:
        prefix = option_fee_rule.symbol_prefix.strip().upper()
        if not prefix:
            continue
        if hasattr(engine, "set_options_fee_rules_by_prefix"):
            cast(Any, engine).set_options_fee_rules_by_prefix(
                prefix,
                float(option_fee_rule.commission_per_contract),
                float(option_fee_rule.exchange_fee_per_contract),
                float(option_fee_rule.clearing_fee_per_contract),
                float(option_fee_rule.exercise_fee_per_contract),
                bool(option_fee_rule.sell_open_exempt),
            )
        else:
            logger.warning(
                "set_options_fee_rules_by_prefix is not available "
                "in current engine binary",
                extra=_build_backtest_log_extra(
                    phase="risk",
                    strategy_id=log_strategy_id,
                    slot=log_strategy_id,
                ),
            )
            break


def _apply_instrument_overrides(
    engine: Any,
    strategies: Sequence[Any],
    instrument_specs: Mapping[str, InstrumentSpec],
    logger: logging.Logger,
) -> None:
    """按解析后的 InstrumentSpec 下发品种级费用覆盖与滑点映射."""
    # InstrumentConfig 上的四个费用字段按品种覆盖市场费率。必须在市场选择与全局费率
    # 设置之后调用(Rust 侧整体替换市场配置时会带上已有覆盖, 但先设全局再设覆盖更直观)。
    # 品种级费用/滑点下发的来源: 显式配置与从存档继承的规格(续跑不重传配置
    # 时 checkpoint 来源同样必须下发，否则审计生效但引擎丢失覆盖)。
    dispatch_sources = (
        RuleSource.INSTRUMENT_CONFIG.value,
        RuleSource.CHECKPOINT.value,
    )
    for conf_symbol, spec in instrument_specs.items():
        cost_sources = {
            "commission_rate": spec.sources.get("commission_rate"),
            "min_commission": spec.sources.get("min_commission"),
            "stamp_tax_rate": spec.sources.get("stamp_tax_rate"),
            "transfer_fee_rate": spec.sources.get("transfer_fee_rate"),
        }
        if any(source in dispatch_sources for source in cost_sources.values()):
            engine.set_instrument_fee_override(
                str(conf_symbol),
                commission_rate=(
                    float(spec.cost.commission_rate)
                    if cost_sources["commission_rate"] in dispatch_sources
                    else None
                ),
                min_commission=(
                    float(spec.cost.min_commission)
                    if cost_sources["min_commission"] in dispatch_sources
                    else None
                ),
                stamp_tax_rate=(
                    float(spec.cost.stamp_tax_rate)
                    if cost_sources["stamp_tax_rate"] in dispatch_sources
                    else None
                ),
                transfer_fee_rate=(
                    float(spec.cost.transfer_fee_rate)
                    if cost_sources["transfer_fee_rate"] in dispatch_sources
                    else None
                ),
            )

    # InstrumentConfig.slippage 按品种生效, 优先于策略级/全局滑点(见设计 A)。
    instrument_slippage_map: Dict[str, Any] = {}
    for conf_symbol, spec in instrument_specs.items():
        if (
            spec.sources.get("slippage") in dispatch_sources
            and spec.execution.slippage is not None
        ):
            instrument_slippage_map[str(conf_symbol)] = _normalize_slippage_policy(
                cast(Any, spec.execution.slippage),
                logger=logger,
                scope=f"InstrumentConfig[{conf_symbol}].slippage",
            )
    for current_strategy in strategies:
        setattr(
            current_strategy,
            "_instrument_slippage_map",
            dict(instrument_slippage_map) if instrument_slippage_map else None,
        )


def _normalize_strategy_commission_map(
    strategy_commission: Optional[Dict[str, CommissionPolicy]],
    configured_slot_ids: Sequence[str],
) -> Optional[Dict[str, CommissionPolicy]]:
    if not strategy_commission:
        return None
    if not isinstance(strategy_commission, dict):
        raise TypeError("strategy_commission must be a dict when provided")
    normalized: Dict[str, CommissionPolicy] = {}
    for strategy_key, raw_commission in strategy_commission.items():
        strategy_key_str = str(strategy_key).strip()
        if not strategy_key_str:
            raise ValueError("strategy_commission contains empty strategy id")
        if not isinstance(raw_commission, dict):
            raise TypeError(
                f"strategy_commission[{strategy_key_str}] must be a dict "
                "CommissionPolicy"
            )
        normalized_commission = _normalize_commission_policy(
            cast(Dict[str, Any], raw_commission),
            scope=f"strategy_commission[{strategy_key_str}]",
        )
        if normalized_commission is None:
            raise ValueError(
                f"strategy_commission[{strategy_key_str}] must not be empty"
            )
        normalized[strategy_key_str] = normalized_commission
    unknown_keys = sorted(set(normalized.keys()).difference(set(configured_slot_ids)))
    if unknown_keys:
        raise ValueError(
            "strategy_commission contains unknown strategy id(s): "
            + ",".join(unknown_keys)
        )
    return normalized


_parse_asset_type_name = parse_asset_type_name


def _normalize_expiry_date_yyyymmdd(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError("expiry_date does not support bool")
    if isinstance(value, int):
        yyyymmdd = value
    elif isinstance(value, pd.Timestamp):
        if pd.isna(value):
            raise ValueError("expiry_date timestamp is NaT")
        yyyymmdd = int(value.strftime("%Y%m%d"))
    elif isinstance(value, dt_module.datetime):
        yyyymmdd = int(value.date().strftime("%Y%m%d"))
    elif isinstance(value, dt_module.date):
        yyyymmdd = int(value.strftime("%Y%m%d"))
    elif isinstance(value, str):
        raise TypeError(
            "expiry_date no longer supports str, please use date/datetime/"
            "Timestamp/int(YYYYMMDD)"
        )
    else:
        raise TypeError(
            "expiry_date must be date/datetime/pandas.Timestamp/int(YYYYMMDD)"
        )
    text = str(yyyymmdd)
    if len(text) != 8 or not text.isdigit():
        raise ValueError(f"expiry_date must be YYYYMMDD, got: {value}")
    year = int(text[0:4])
    month = int(text[4:6])
    day = int(text[6:8])
    dt_module.date(year, month, day)
    return yyyymmdd


def _asset_type_to_upper_name(
    value: Union[str, AssetType],
) -> InstrumentAssetTypeName:
    parsed = _parse_asset_type_name(value)
    if parsed == "futures":
        return "FUTURES"
    if parsed == "fund":
        return "FUND"
    if parsed == "option":
        return "OPTION"
    return "STOCK"


def _default_tick_size_for_asset_type(value: Any) -> float:
    """按资产类型给出缺省最小变动价位.

    基金/ETF/可转债(FUND)是 0.001, 其余(含类型未知/无法解析时)是 0.01——
    与 Rust 侧 ``Instrument`` 的缺省规则保持一致(深交所交易规则 3.3.13 条)。
    这里对无法解析的输入做兜底而不抛错, 因为调用方(尤其是 prebuilt 兜底路径)
    可能传入形态不规范的值, 那种情况下退回股票缺省 0.01 比让快照构建整体失败更安全。
    """
    try:
        return 0.001 if _parse_asset_type_name(value) == "fund" else 0.01
    except (ValueError, TypeError):
        return 0.01


def _option_type_to_upper_name(value: Any) -> Optional[InstrumentOptionTypeName]:
    if value is None:
        return None
    text = str(value).upper()
    if "CALL" in text:
        return "CALL"
    if "PUT" in text:
        return "PUT"
    raise ValueError(f"Unsupported option_type: {value}")


def _option_margin_model_to_upper_name(
    value: Any,
) -> Optional[InstrumentOptionMarginModelName]:
    if value is None:
        return None
    text = str(value).upper()
    if "VOL" in text and "ADJUST" in text:
        return "US_BROKER_SINGLE_LEG_VOL_ADJUSTED"
    if "US" in text and "BROKER" in text:
        return "US_BROKER_SINGLE_LEG"
    if "CHINA" in text and "SINGLE" in text:
        return "CHINA_SINGLE_LEG"
    if "RATIO" in text:
        return "RATIO"
    raise ValueError(f"Unsupported option_margin_model: {value}")


def _settlement_type_to_upper_name(value: Any) -> Optional[InstrumentSettlementMode]:
    if value is None:
        return None
    text = str(value).upper()
    if "FORCE" in text and "CLOSE" in text:
        return "FORCE_CLOSE"
    if "SETTLEMENT_PRICE" in text:
        return "SETTLEMENT_PRICE"
    if "CASH" in text:
        return "CASH"
    raise ValueError(f"Unsupported settlement_type: {value}")


def _is_data_feed_adapter(value: Any) -> bool:
    return hasattr(value, "load") and callable(getattr(value, "load"))


def _load_data_map_from_adapter(
    adapter: Any,
    symbols: List[str],
    start_time: Optional[Union[str, Any]],
    end_time: Optional[Union[str, Any]],
    timezone: Optional[str],
) -> Tuple[Dict[str, pd.DataFrame], set[str]]:
    """按 requested_symbols 逐标的调用 adapter.load 并汇总成 {symbol: DataFrame}.

    for 循环本身只会为 requested_symbols(即参数 `symbols`, 未传则回落为
    `["BENCHMARK"]`)里的标的发请求 —— 这一点没问题。但**返回值**不能同等
    信任: 调用方 run_backtest 会把这里 data_map 里出现的每个 key 无条件
    append 进它的 `symbols`, 而那正是随后设进 Rust 引擎 `set_symbol_whitelist`
    的同一个列表。若某次 adapter.load 违反契约、在 frame 里混入了未被请求
    的标的, 不做处理的话它会先污染 data_map、再污染 symbols、最终污染白名
    单本身 —— 白名单对它静默失效, 这正是本函数要防的失败模式。

    因此: 当调用方显式传了 symbols(判据与三段前置过滤同一个 ——
    `bool(symbols and "BENCHMARK" not in symbols)`)时, 响应里超出
    requested_symbols 的标的会被丢弃, 通过第二个返回值 `leaked_symbols`
    上报, 由调用方决定怎么告警/记录, 这里不做 IO。未显式传 symbols 时
    (默认 "BENCHMARK" 哨兵)维持原样"数据即订阅"语义, 不丢弃 —— 这与
    DataFrame/dict/List[Bar] 三段前置过滤在同一哨兵下的行为一致。
    """
    effective_timezone = timezone or DEFAULT_TIMEZONE
    request_start = (
        _parse_runtime_boundary_timestamp(start_time, effective_timezone)
        if start_time is not None
        else None
    )
    request_end = (
        _parse_runtime_boundary_timestamp(end_time, effective_timezone)
        if end_time is not None
        else None
    )
    requested_symbols = symbols or ["BENCHMARK"]
    reject_unrequested = bool(symbols and "BENCHMARK" not in symbols)
    requested_symbols_set = set(requested_symbols)
    data_map: Dict[str, pd.DataFrame] = {}
    leaked_symbols: set[str] = set()

    for sym in requested_symbols:
        frame = adapter.load(
            FeedSlice(
                symbol=str(sym),
                start_time=request_start,
                end_time=request_end,
                timezone=timezone,
            )
        )
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("DataFeedAdapter.load must return pandas.DataFrame")
        if frame.empty:
            continue

        if "symbol" in frame.columns:
            grouped = frame.groupby(frame["symbol"].astype(str), sort=False)
            for grouped_symbol, grouped_frame in grouped:
                key = str(grouped_symbol)
                if reject_unrequested and key not in requested_symbols_set:
                    leaked_symbols.add(key)
                    continue
                data_map[key] = grouped_frame.copy()
        else:
            normalized = frame.copy()
            normalized["symbol"] = str(sym)
            data_map[str(sym)] = normalized

    return data_map, leaked_symbols


def _build_strategy_instance(
    strategy: Union[Type[Strategy], Strategy, Callable[[Any, Bar], None], None],
    strategy_kwargs: Dict[str, Any],
    strict_strategy_params: bool,
    logger: Any,
    initialize: Optional[Callable[[Any], None]],
    on_start: Optional[Callable[[Any], None]],
    on_resume: Optional[Callable[[Any], None]],
    on_train_signal: Optional[Callable[[Any], None]],
    on_stop: Optional[Callable[[Any], None]],
    on_tick: Optional[Callable[[Any, Any], None]],
    on_order: Optional[Callable[[Any, Any], None]],
    on_trade: Optional[Callable[[Any, Any], None]],
    on_reject: Optional[Callable[[Any, Any], None]],
    on_before_trading: Optional[Callable[[Any, Any, int], None]],
    on_after_trading: Optional[Callable[[Any, Any, int], None]],
    on_cross_section: Optional[Callable[[Any, Any, int], None]],
    on_portfolio_update: Optional[Callable[[Any, Dict[str, Any]], None]],
    on_error: Optional[Callable[[Any, Exception, str, Any], None]],
    on_expiry: Optional[Callable[[Any, Dict[str, Any]], None]],
    on_pre_open: Optional[Callable[[Any, Dict[str, Any]], None]],
    on_timer: Optional[Callable[[Any, str], None]],
    context: Optional[Dict[str, Any]],
    on_bars: Optional[Callable[[Any, Any], None]] = None,
    run_info: Mapping[str, Any] = EMPTY_RUN_INFO,
) -> Strategy:
    if isinstance(strategy, type) and issubclass(strategy, Strategy):
        accepted_kwargs, unknown_keys = _split_strategy_kwargs(
            strategy, strategy_kwargs
        )
        if unknown_keys:
            message = unknown_param_message(
                unknown_keys=unknown_keys,
                declared_fields=sorted(_strategy_param_field_names(strategy)),
                strategy_label=f"{strategy.__module__}.{strategy.__name__}",
                init_signature_names=_strategy_own_init_arg_names(strategy),
            ) + _misplaced_kwarg_hint(unknown_keys)
            if strict_strategy_params:
                raise TypeError(message)
            logger.warning("%s (已忽略这些参数, 策略将使用字段默认值)", message)
        try:
            return instantiate_strategy(strategy, accepted_kwargs)
        except (TypeError, ValidationError) as e:
            if strict_strategy_params:
                raise TypeError(
                    "Failed to instantiate strategy with provided parameters: "
                    f"{e}. Strategy={strategy.__module__}.{strategy.__name__}"
                ) from e
            logger.warning(
                f"Failed to instantiate strategy with provided parameters: {e}. "
                "Falling back to default constructor (no arguments)."
            )
            return cast(Strategy, strategy())
    if isinstance(strategy, Strategy):
        _reject_unusable_kwargs(
            strategy, strategy_kwargs, strict_strategy_params, logger
        )
        return strategy
    if callable(strategy):
        _reject_unusable_kwargs(
            strategy, strategy_kwargs, strict_strategy_params, logger
        )
        return FunctionalStrategy(
            initialize,
            cast(Callable[[Any, Bar], None], strategy),
            on_start=on_start,
            on_resume=on_resume,
            on_train_signal=on_train_signal,
            on_stop=on_stop,
            on_tick=on_tick,
            on_order=on_order,
            on_trade=on_trade,
            on_reject=on_reject,
            on_before_trading=on_before_trading,
            on_after_trading=on_after_trading,
            on_cross_section=on_cross_section,
            on_portfolio_update=on_portfolio_update,
            on_error=on_error,
            on_expiry=on_expiry,
            on_pre_open=on_pre_open,
            on_timer=on_timer,
            context=context,
            on_bars=on_bars,
            run_info=run_info,
        )
    if strategy is None:
        raise ValueError("Strategy must be provided.")
    raise ValueError("Invalid strategy type")


class FunctionalStrategy(Strategy):
    """内部策略包装器，用于支持函数式 API (Zipline 风格)."""

    # 本类在类体里无条件定义了全部回调转发方法，未提供对应函数时方法体是空转。
    # 该标记让 _strategy_overrides_callback 改按"用户是否真的提供了回调"判定，
    # 否则"回调未重写就跳过"的快路径会整体失效（详见 strategy_framework_hooks）。
    _is_functional_wrapper = True

    def __init__(
        self,
        initialize: Optional[Callable[[Any], None]],
        on_bar: Optional[Callable[[Any, Bar], None]],
        on_start: Optional[Callable[[Any], None]] = None,
        on_resume: Optional[Callable[[Any], None]] = None,
        on_train_signal: Optional[Callable[[Any], None]] = None,
        on_stop: Optional[Callable[[Any], None]] = None,
        on_tick: Optional[Callable[[Any, Any], None]] = None,
        on_order: Optional[Callable[[Any, Any], None]] = None,
        on_trade: Optional[Callable[[Any, Any], None]] = None,
        on_reject: Optional[Callable[[Any, Any], None]] = None,
        on_before_trading: Optional[Callable[[Any, Any, int], None]] = None,
        on_after_trading: Optional[Callable[[Any, Any, int], None]] = None,
        on_cross_section: Optional[Callable[[Any, Any, int], None]] = None,
        on_portfolio_update: Optional[Callable[[Any, Dict[str, Any]], None]] = None,
        on_error: Optional[Callable[[Any, Exception, str, Any], None]] = None,
        on_expiry: Optional[Callable[[Any, Dict[str, Any]], None]] = None,
        on_pre_open: Optional[Callable[[Any, Dict[str, Any]], None]] = None,
        on_timer: Optional[Callable[[Any, str], None]] = None,
        context: Optional[Dict[str, Any]] = None,
        on_bars: Optional[Callable[[Any, Any], None]] = None,
        run_info: Optional[Mapping[str, Any]] = None,
        _is_live: bool = False,
    ):
        """Initialize the FunctionalStrategy."""
        super().__init__()
        reject_framework_context_keys(context)
        reject_context_keys_shadowing_internals(self, context)
        self._context = context or {}
        # 将 context 注入到 self 中，模拟 Zipline 的 context 对象
        # 用户可以通过 self.xxx 访问 context 属性。
        # 注入放在最前: 之后才写钩子引用与运行信息, context 里出现同名键(如
        # _on_start_func)也换不掉、关不掉它们。
        for k, v in self._context.items():
            setattr(self, k, v)
        # 再写一次: context 里的 _context 键不能顶掉它
        self._context = context or {}
        # 函数式策略的 initialize 相当于策略类的 on_start 之前的准备: 在它之前写入,
        # 让 initialize(ctx) 里也能读 ctx.run_info(运行入口开跑前还会再写一次同值)。
        self._framework_run_info = freeze_run_info(run_info)
        # 同理: 实盘入口构造时传 True, initialize(ctx) 里读到的 ctx.is_live 才对
        self._framework_is_live = bool(_is_live)
        self._initialize = initialize
        self._on_bar_func = on_bar
        self._on_start_func = on_start
        self._on_resume_func = on_resume
        self._on_train_signal_func = on_train_signal
        self._on_stop_func = on_stop
        self._on_tick_func = on_tick
        self._on_order_func = on_order
        self._on_trade_func = on_trade
        self._on_reject_func = on_reject
        self._on_before_trading_func = on_before_trading
        self._on_after_trading_func = on_after_trading
        self._on_cross_section_func = on_cross_section
        self._on_portfolio_update_func = on_portfolio_update
        self._on_error_func = on_error
        self._on_expiry_func = on_expiry
        self._on_pre_open_func = on_pre_open
        self._on_timer_func = on_timer
        self._on_bars_func = on_bars

        # 调用初始化函数
        if self._initialize is not None:
            self._initialize(self)

    def on_bar(self, bar: Bar) -> None:
        """Delegate on_bar event to the user-provided function."""
        if self._on_bar_func is not None:
            self._on_bar_func(self, bar)

    def on_start(self) -> None:
        """Delegate on_start event to the user-provided function."""
        if self._on_start_func is not None:
            self._on_start_func(self)

    def on_resume(self) -> None:
        """Delegate on_resume event to the user-provided function."""
        if self._on_resume_func is not None:
            self._on_resume_func(self)

    def on_train_signal(self, context: Any) -> None:
        """Delegate on_train_signal event to the user-provided function."""
        if self._on_train_signal_func is not None:
            self._on_train_signal_func(self)

    def on_stop(self) -> None:
        """Delegate on_stop event to the user-provided function."""
        if self._on_stop_func is not None:
            self._on_stop_func(self)

    def on_tick(self, tick: Any) -> None:
        """Delegate on_tick event to the user-provided function."""
        if self._on_tick_func is not None:
            self._on_tick_func(self, tick)

    def on_order(self, order: Any) -> None:
        """Delegate on_order event to the user-provided function."""
        if self._on_order_func is not None:
            self._on_order_func(self, order)

    def on_trade(self, trade: Any) -> None:
        """Delegate on_trade event to the user-provided function."""
        if self._on_trade_func is not None:
            self._on_trade_func(self, trade)

    def on_reject(self, order: Any) -> None:
        """Delegate on_reject event to the user-provided function."""
        if self._on_reject_func is not None:
            self._on_reject_func(self, order)

    def on_before_trading(self, trading_date: Any, timestamp: int) -> None:
        """Delegate on_before_trading event to the user-provided function."""
        if self._on_before_trading_func is not None:
            self._on_before_trading_func(self, trading_date, timestamp)

    def on_after_trading(self, trading_date: Any, timestamp: int) -> None:
        """Delegate on_after_trading event to the user-provided function."""
        if self._on_after_trading_func is not None:
            self._on_after_trading_func(self, trading_date, timestamp)

    def on_bars(self, batch: Any) -> None:
        """Delegate on_bars to the user-provided function."""
        if self._on_bars_func is not None:
            self._on_bars_func(self, batch)

    def on_cross_section(self, trading_date: Any, timestamp: int) -> None:
        """Delegate on_cross_section to the user-provided function."""
        if self._on_cross_section_func is not None:
            self._on_cross_section_func(self, trading_date, timestamp)

    def on_portfolio_update(self, snapshot: Dict[str, Any]) -> None:
        """Delegate on_portfolio_update event to the user-provided function."""
        if self._on_portfolio_update_func is not None:
            self._on_portfolio_update_func(self, snapshot)

    def on_error(self, error: Exception, source: str, payload: Any = None) -> None:
        """Delegate on_error event to the user-provided function."""
        if self._on_error_func is not None:
            self._on_error_func(self, error, source, payload)

    def on_expiry(self, event: Dict[str, Any]) -> None:
        """Delegate on_expiry event to the user-provided function."""
        if self._on_expiry_func is not None:
            self._on_expiry_func(self, event)

    def on_pre_open(self, event: Dict[str, Any]) -> None:
        """Delegate on_pre_open event to the user-provided function."""
        if self._on_pre_open_func is not None:
            self._on_pre_open_func(self, event)

    def on_timer(self, payload: str) -> None:
        """Delegate on_timer event to the user-provided function."""
        if self._on_timer_func is not None:
            self._on_timer_func(self, payload)


def _should_prepare_precomputed_indicators(strategy_instance: Strategy) -> bool:
    """是否真的声明过向量化预计算指标 —— 没有就跳过整段数据准备."""
    return bool(getattr(strategy_instance, "_precomputed_indicators", None))


def _resolve_incremental_indicator_warmup_depth(strategy_instance: Strategy) -> int:
    """提取增量指标注册中声明的最大历史预热深度."""
    registrations = getattr(strategy_instance, "_incremental_indicators", {}) or {}
    max_warmup = 0
    for item in registrations.values():
        warmup_bars = 0
        if hasattr(item, "warmup_bars"):
            warmup_bars = int(getattr(item, "warmup_bars", 0) or 0)
        elif isinstance(item, dict):
            warmup_bars = int(item.get("warmup_bars", 0) or 0)
        if warmup_bars > max_warmup:
            max_warmup = warmup_bars
    return max_warmup


def _resolve_runtime_warmup_depth(
    strategy_instance: Strategy,
    history_depth: int,
    warmup_period: int,
    logger: Any,
) -> tuple[int, int]:
    """Resolve final warmup and effective history depth after strategy setup."""
    strategy_warmup = getattr(strategy_instance, "warmup_period", 0)

    inferred_warmup = 0
    try:
        inferred_warmup = infer_warmup_period(type(strategy_instance))
        if inferred_warmup > 0:
            logger.info(f"Auto-inferred warmup period: {inferred_warmup}")
    except Exception as exc:
        logger.debug(f"Failed to infer warmup period: {exc}")

    final_warmup = max(strategy_warmup, inferred_warmup, warmup_period)
    strategy_instance.warmup_period = final_warmup
    effective_depth = max(final_warmup, history_depth)
    return final_warmup, effective_depth


def _to_active_start_time_ns(
    start_time: Optional[Union[str, Any]],
    timezone: str,
) -> Optional[int]:
    """Normalize an optional active start time to UTC nanoseconds."""
    if start_time is None:
        return None
    return _boundary_timestamp_to_utc_ns(start_time, timezone)


def _resolve_first_trading_date(
    start_time: Optional[Union[str, Any]],
    timezone: Optional[str],
    data_map: Optional[Mapping[str, Any]] = None,
    fallback: Optional[dt_module.date] = None,
) -> Optional[dt_module.date]:
    """确定本次运行的首个交易日, 供规则表按生效日期查询.

    优先级: 显式 ``start_time``（按配置时区解释）> 已加载数据中最早的时间戳
    （换算到配置时区）> ``fallback``（续跑时存档的交易日）。数据为空且无
    ``start_time`` 时返回 ``fallback``（默认 ``None``）。
    """
    tz = timezone or DEFAULT_TIMEZONE
    if start_time is not None:
        try:
            return _parse_runtime_boundary_timestamp(start_time, tz).date()
        except (TypeError, ValueError):
            pass
    earliest: Optional[pd.Timestamp] = None
    if data_map:
        for frame in data_map.values():
            if not isinstance(frame, pd.DataFrame) or frame.empty:
                continue
            stamp: Any = None
            if isinstance(frame.index, pd.DatetimeIndex) and len(frame.index):
                stamp = frame.index.min()
            else:
                for col in ("timestamp", "date", "datetime"):
                    if col in frame.columns:
                        parsed = pd.to_datetime(frame[col], errors="coerce").dropna()
                        if len(parsed):
                            stamp = parsed.min()
                        break
            if stamp is None:
                continue
            ts = pd.Timestamp(stamp)
            if ts is pd.NaT or pd.isna(ts):
                continue
            if ts.tzinfo is not None:
                ts = ts.tz_convert(tz)
            if earliest is None or ts < earliest:
                earliest = ts
    if earliest is not None:
        return earliest.date()
    return fallback


def _coerce_analyzer_plugins(
    analyzer_plugins: Optional[Sequence[AnalyzerPlugin]],
) -> List[AnalyzerPlugin]:
    if analyzer_plugins is None:
        return []
    if not isinstance(analyzer_plugins, (list, tuple)):
        raise TypeError("analyzer_plugins must be a list/tuple of analyzer plugins")
    normalized: List[AnalyzerPlugin] = []
    for plugin in analyzer_plugins:
        if not hasattr(plugin, "name"):
            raise TypeError("analyzer plugin must have 'name' attribute")
        if not hasattr(plugin, "on_start") or not callable(getattr(plugin, "on_start")):
            raise TypeError("analyzer plugin must implement on_start(context)")
        if not hasattr(plugin, "on_bar") or not callable(getattr(plugin, "on_bar")):
            raise TypeError("analyzer plugin must implement on_bar(context)")
        if not hasattr(plugin, "on_trade") or not callable(getattr(plugin, "on_trade")):
            raise TypeError("analyzer plugin must implement on_trade(context)")
        if not hasattr(plugin, "on_finish") or not callable(
            getattr(plugin, "on_finish")
        ):
            raise TypeError("analyzer plugin must implement on_finish(context)")
        normalized.append(plugin)
    return normalized


def _warn_unmatched_instrument_config(
    config: Any, data_map_for_indicators: Dict[str, Any], logger: logging.Logger
) -> None:
    """``instruments_config`` 配了、但数据里没有这个 symbol 时点名告警.

    合约快照与撮合层的合约表都按**数据里实际出现的** symbol 建，配错 symbol 的
    条目会被完全静默丢弃，该标的回退到默认合约参数。最典型的撞法是数据用去后缀
    写法（``600487``）而配置写带后缀（``600487.SH``）：实测 ``lot_size`` 从配置的
    100 变回默认 **1.0**（``tick_size`` 恰好与股票默认值相同，唯一露马脚的就是
    ``lot_size``），A 股下单数量随之不再整百，而用户以为配置已生效。

    与运行前那三个集合（``filtered_out_symbols`` 主动排除 / ``symbol_data_missing``
    白名单里有但数据没有 / adapter 泄漏）都不相交：这里比的是「配置 vs 数据」，
    与 ``symbols`` 白名单无关，故不受 ``symbols_explicit`` 约束。

    :param config: 回测配置（``None`` 或无 ``instruments_config`` 时直接返回）。
    :param data_map_for_indicators: 数据里实际出现的标的映射；为空说明走的是
        ``DataFeed`` 对象输入（只写不读、Python 无从枚举），此时跳过检查。
    :param logger: 调用方的 logger（与本模块其余 ``_warn_*`` helper 一致，
        本模块没有模块级 logger）。
    """
    if not data_map_for_indicators or not config or not config.instruments_config:
        return
    configured: set[str]
    if isinstance(config.instruments_config, list):
        configured = {
            text
            for conf_item in config.instruments_config
            if (text := str(getattr(conf_item, "symbol", "") or "").strip())
        }
    elif isinstance(config.instruments_config, dict):
        configured = {
            text for key in config.instruments_config if (text := str(key).strip())
        }
    else:
        return
    unmatched = sorted(configured - set(data_map_for_indicators.keys()))
    if not unmatched:
        return
    logger.warning(
        "instruments_config 配置了 %d 个数据里不存在的标的: %s —— 这些配置会被静默"
        "丢弃, 对应标的按**默认**合约参数撮合(如 lot_size 回退为 1, A 股下单数量将"
        "不再整百)。请核对配置里的 symbol 与数据里的写法是否一致(常见分歧: 带 "
        ".SH/.SZ 后缀 vs 去后缀的纯数字)。数据里实际出现的标的: %s",
        len(unmatched),
        ", ".join(unmatched),
        ", ".join(sorted(data_map_for_indicators.keys())[:20]),
    )


def _normalize_slippage_policy(
    slippage: SlippageInput,
    *,
    logger: Optional[logging.Logger] = None,
    scope: str = "Global",
) -> SlippagePolicy:
    """校验并归一滑点配置.

    ``ticks`` 原样保留, 由引擎按每个成交标的自己的 tick_size 换算(订单级在下单时
    按该标的换算), 不要求组合内各标的 tick_size 相同。
    """
    if slippage is None:
        return {"type": "zero", "value": 0.0}
    if isinstance(slippage, (int, float)):
        raise bare_slippage_error(scope, slippage)
    if not isinstance(slippage, dict):
        raise TypeError(f"{scope} slippage must be a dict when provided")
    raw_type = str(slippage.get("type", "percent")).strip().lower()
    raw_value = slippage.get("value", 0.0)
    if raw_type == "zero":
        return {"type": "zero", "value": 0.0}
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        raise ValueError(f"{scope} slippage.value must be a number >= 0") from None
    if value < 0:
        raise ValueError(f"{scope} slippage.value must be >= 0")
    if raw_type in {"percent", "fixed", "ticks"}:
        return {"type": raw_type, "value": value}
    raise ValueError(
        f"{scope} slippage.type must be one of: percent, fixed, ticks, zero"
    )


def _warn_on_tick_never_fired(
    strategies: Sequence[Any], logger: logging.Logger
) -> None:
    """回测结束时: 覆写了 on_tick 却一个 tick 都没收到的策略, 各告警一次.

    只有 K 线的回测里 on_tick 不会触发, 且此前没有任何提示(写在 on_tick 里的
    逻辑整段不执行)。放在回测结束时判断, 对所有输入形态都成立。
    """
    for strategy in strategies:
        # 函数式策略的包装类无条件定义了全部回调转发方法, 按类比较恒为"已覆写";
        # 这里按用户是否真的提供了 on_tick 判断。
        if not _strategy_overrides_callback(strategy, "on_tick"):
            continue
        if strategy._framework_tick_seen:
            continue
        logger.warning(
            "策略 %s 覆写了 on_tick, 但整场回测没有收到任何 tick, on_tick 一次都没有"
            "执行。数据只有 K 线时可传 run_backtest(simulate_ticks=True), 用每根 K 线"
            "模拟四个 tick 驱动 on_tick",
            type(strategy).__name__,
        )


def _reject_simulated_tick_checkpoint(strategy_instance: Any) -> None:
    """存档来自 simulate_ticks=True 的回测时拒绝续跑.

    续跑段不生成模拟 tick: on_tick 不再触发, 第一段在模拟 tick 上挂的单会被
    K 线撮合, 结果与一次跑完不同, 所以直接报错而不是静默改变语义。
    """
    restored = [strategy_instance]
    slot_strategies = getattr(strategy_instance, "_slot_strategies", None)
    if isinstance(slot_strategies, dict):
        restored.extend(slot_strategies.values())
    if any(getattr(s, "_framework_simulated_ticks", False) for s in restored):
        raise ValueError(
            "这份存档来自 simulate_ticks=True 的回测, 不支持续跑: 续跑段不生成模拟"
            " tick, on_tick 不再触发, 模拟 tick 上挂的单会被 K 线撮合。请用 "
            "run_backtest(simulate_ticks=True) 从头重跑"
        )


def _clear_pre_trade_checks(strategies: Iterable[Any]) -> None:
    """运行结束(含异常退出): 本次的下单前检查不留在策略实例上."""
    for current_strategy in strategies:
        current_strategy._framework_pre_trade_checks = ()


def _sell_odd_lot_exempt_for(resolver: Any, symbol: str) -> bool:
    """解析标的的卖出零股豁免标记; 未配置规则时默认豁免."""
    if resolver is None:
        return True
    rule = resolver.resolve_rule(symbol, None)
    if rule is None:
        return True
    return bool(getattr(rule, "sell_odd_lot_exempt", True))


def _normalize_option_for_spec(
    *,
    option_type: Any = UNSET,
    option_margin_model: Any = UNSET,
    strike_price: Any = UNSET,
    expiry_date: Any = UNSET,
    underlying_symbol: Any = UNSET,
    implied_volatility: Any = UNSET,
    reference_volatility: Any = UNSET,
    settlement_type: Any = UNSET,
    settlement_price: Any = UNSET,
) -> Dict[str, Any]:
    """把期权字段规范成可序列化、可被解析器接受的形态."""
    payload: Dict[str, Any] = {}
    if option_type is not UNSET and option_type is not None:
        payload["option_type"] = _option_type_to_upper_name(option_type)
    if option_margin_model is not UNSET and option_margin_model is not None:
        payload["option_margin_model"] = _option_margin_model_to_upper_name(
            option_margin_model
        )
    if strike_price is not UNSET and strike_price is not None:
        payload["strike_price"] = float(strike_price)
    if expiry_date is not UNSET and expiry_date is not None:
        payload["expiry_date"] = _normalize_expiry_date_yyyymmdd(expiry_date)
    if underlying_symbol is not UNSET and underlying_symbol is not None:
        payload["underlying_symbol"] = str(underlying_symbol)
    if implied_volatility is not UNSET and implied_volatility is not None:
        payload["implied_volatility"] = float(implied_volatility)
    if reference_volatility is not UNSET and reference_volatility is not None:
        payload["reference_volatility"] = float(reference_volatility)
    if settlement_type is not UNSET and settlement_type is not None:
        payload["settlement_type"] = _settlement_type_to_upper_name(settlement_type)
    if settlement_price is not UNSET and settlement_price is not None:
        payload["settlement_price"] = float(settlement_price)
    return payload


def _resolve_config_spec(
    resolver: InstrumentRuleResolver,
    conf: Any,
    default_asset: Any,
    *,
    trading_date: Optional[dt_module.date] = None,
    fallback_lot_size: Optional[float] = None,
    fallback_lot_source: Optional[str] = None,
    extra_overrides: Optional[Mapping[str, Any]] = None,
) -> InstrumentSpec:
    """解析 ``InstrumentConfig``; 未设 asset_type 且无法推断时回落到运行级默认.

    运行级 ``fallback_lot_size`` 以解析器的 default 层传入（来源由
    ``fallback_lot_source`` 记录），不写进显式覆盖：优先级保持为
    显式 ``InstrumentConfig.lot_size`` > 预设 > 期货模板 > 运行级回退 > 框架默认。
    """
    overrides: Dict[str, Any] = dict(extra_overrides or {})
    if fallback_lot_size is not None:
        overrides["default_lot_size"] = float(fallback_lot_size)
        overrides["default_lot_source"] = (
            fallback_lot_source or RuleSource.FRAMEWORK_DEFAULT.value
        )
    try:
        return resolver.resolve_config(conf, trading_date=trading_date, **overrides)
    except ValueError as exc:
        if "asset_type" not in str(exc):
            raise
        raw_asset = getattr(conf, "asset_type", UNSET)
        if raw_asset is not UNSET and raw_asset is not None:
            raise
        overrides["asset_type"] = default_asset
        return resolver.resolve_config(conf, trading_date=trading_date, **overrides)


def run_backtest(
    data: Optional[BacktestDataInput] = None,
    freq: Optional[str] = None,
    strategy: Union[Type[Strategy], Strategy, Callable[[Any, Bar], None], None] = None,
    strategy_source: Optional[Union[str, bytes, os.PathLike[str]]] = None,
    strategy_loader: Optional[str] = None,
    strategy_loader_options: Optional[Dict[str, Any]] = None,
    symbols: Optional[Union[str, List[str], Tuple[str, ...], set[str]]] = None,
    initial_cash: Optional[float] = None,
    commission_policy: Optional[CommissionPolicy] = None,
    commission_rate: Optional[float] = None,
    stamp_tax_rate: Optional[float] = None,
    transfer_fee_rate: Optional[float] = None,
    min_commission: Optional[float] = None,
    slippage: SlippageInput = None,
    volume_limit_pct: Optional[float] = None,
    timezone: Optional[str] = None,
    sessions: Optional[SessionsArg] = None,
    stamp_tax_schedule: Optional[Sequence[Tuple[Any, float]]] = None,
    trading_calendar: Optional[Iterable[Any]] = None,
    default_sellable_after_days: Optional[int] = None,
    initialize: Optional[Callable[[Any], None]] = None,
    on_start: Optional[Callable[[Any], None]] = None,
    on_resume: Optional[Callable[[Any], None]] = None,
    on_train_signal: Optional[Callable[[Any], None]] = None,
    on_stop: Optional[Callable[[Any], None]] = None,
    on_tick: Optional[Callable[[Any, Any], None]] = None,
    on_order: Optional[Callable[[Any, Any], None]] = None,
    on_trade: Optional[Callable[[Any, Any], None]] = None,
    on_reject: Optional[Callable[[Any, Any], None]] = None,
    on_before_trading: Optional[Callable[[Any, Any, int], None]] = None,
    on_after_trading: Optional[Callable[[Any, Any, int], None]] = None,
    on_cross_section: Optional[Callable[[Any, Any, int], None]] = None,
    on_portfolio_update: Optional[Callable[[Any, Dict[str, Any]], None]] = None,
    on_error: Optional[Callable[[Any, Exception, str, Any], None]] = None,
    on_expiry: Optional[Callable[[Any, Dict[str, Any]], None]] = None,
    on_pre_open: Optional[Callable[[Any, Dict[str, Any]], None]] = None,
    on_timer: Optional[Callable[[Any, str], None]] = None,
    on_bars: Optional[Callable[[Any, Any], None]] = None,
    context: Optional[Dict[str, Any]] = None,
    history_depth: Optional[int] = None,
    warmup_period: int = 0,
    lot_size: Union[int, Dict[str, int], None] = None,
    show_progress: Optional[bool] = None,
    start_time: Optional[Union[str, Any]] = None,
    end_time: Optional[Union[str, Any]] = None,
    catalog_path: Optional[str] = None,
    config: Optional[BacktestConfig] = None,
    custom_matchers: Optional[Dict[AssetType, Any]] = None,
    risk_config: Optional[Union[Dict[str, Any], RiskConfig]] = None,
    strategy_runtime_config: Optional[
        Union[StrategyRuntimeConfig, Dict[str, Any]]
    ] = None,
    runtime_config_override: bool = True,
    strategy_id: Optional[str] = None,
    strategies_by_slot: Optional[
        Dict[str, Union[Type[Strategy], Strategy, Callable[[Any, Bar], None]]]
    ] = None,
    indicators: Optional[Sequence[Union[Type[Indicator], Indicator]]] = None,
    strategy_max_order_value: Optional[Dict[str, float]] = None,
    strategy_max_order_size: Optional[Dict[str, float]] = None,
    strategy_max_position_size: Optional[Dict[str, float]] = None,
    strategy_max_daily_loss: Optional[Dict[str, float]] = None,
    strategy_max_drawdown: Optional[Dict[str, float]] = None,
    strategy_reduce_only_after_risk: Optional[Dict[str, bool]] = None,
    strategy_risk_cooldown_bars: Optional[Dict[str, int]] = None,
    strategy_priority: Optional[Dict[str, int]] = None,
    strategy_risk_budget: Optional[Dict[str, float]] = None,
    strategy_fill_policy: Optional[Dict[str, FillMode]] = None,
    strategy_slippage: Optional[Dict[str, SlippageInput]] = None,
    strategy_commission: Optional[Dict[str, CommissionPolicy]] = None,
    portfolio_risk_budget: Optional[float] = None,
    risk_budget_mode: str = "order_notional",
    risk_budget_reset_daily: bool = False,
    analyzer_plugins: Optional[Sequence[AnalyzerPlugin]] = None,
    on_event: Optional[Callable[[BacktestStreamEvent], None]] = None,
    indicator_recorder: Optional[IndicatorSink] = None,
    broker_profile: Optional[Union[str, BrokerProfile]] = None,
    fill_policy: Optional[Union[FillMode, FillPolicy]] = None,
    strict_strategy_params: bool = True,
    simulate_ticks: bool = False,
    zero_volume_orders: Optional[Literal["reject", "keep_intraday"]] = None,
    run_info: Optional[Mapping[str, Any]] = None,
    pre_trade_checks: Optional[Sequence[PreTradeCheck]] = None,
    market_rules: Optional[MarketRulesConfig] = None,
    window_preload: Optional[
        Union[Mapping[str, Any], Callable[[List[str], str, int], Any]]
    ] = None,
    stop_flag: Optional[StopFlag] = None,
    **kwargs: Any,
) -> BacktestResult:
    """
    简化版回测入口函数.

    :param data: 回测数据，可以是 Pandas DataFrame、``Bar`` 列表、``Tick`` 列表，
        或 ``Bar``/``Tick`` 混合列表。纯 tick 输入下 ``on_bar`` 不触发，
        ``get_history`` 返回成交价序列（tick 以 ``open=high=low=close=price``
        退化写入）；需要真实 OHLC 语义请配合 ``freq`` 聚合。
    :param custom_matchers: 自定义撮合器字典 {AssetType: MatcherInstance}
                 用于覆盖特定资产类型的默认撮合逻辑。
                 例如：传入一个实现了自定义成交规则的 Rust 撮合器实例，
                 或者用于测试目的的 Mock 撮合器。
                 默认情况下，引擎会根据 AssetType 自动选择内置的撮合器
                 (如 StockMatcher, FuturesMatcher 等)。
    :param risk_config: 风控配置，支持字典 (e.g., {"max_position_pct": 0.1})
                        或 RiskConfig 对象。如果同时提供了 config.strategy_config.risk，
                        此参数将覆盖其中的同名字段。
    :param strategy: 策略类、策略实例或 on_bar 回调函数
    :param strategy_source: 策略源码输入（路径字符串 / bytes / PathLike），
                            当 strategy=None 时用于动态加载策略
    :param strategy_loader: 策略加载器名称，默认 "python_plain"，
                            可选 "encrypted_external" 或用户注册加载器
    :param strategy_loader_options: 传给策略加载器的参数字典（可选），
                                    如 {"strategy_attr": "MyStrategy"} 或
                                    {"decrypt_and_load": callable}
    :param symbols: 标的代码或代码列表
    :param initial_cash: 初始资金 (默认 100,000.0)
    :param commission_policy: 佣金策略 (可选)，格式如
                              {"type": "percent", "value": 0.0003}、
                              {"type": "fixed", "value": 3.0}、
                              {"type": "per_unit", "value": 0.01}。
                              显式传入时优先级高于 commission_rate。
    :param commission_rate: 佣金率 (默认 0.0)
    :param stamp_tax_rate: 印花税率 (仅卖出, 默认 0.0)。全程固定; 显式传入时不再
                           按 broker_profile 模板的时间表查。
    :param stamp_tax_schedule: 印花税时间表 ``[(生效日, 税率), ...]``, 按每笔成交
                               的成交日(回测时区下的日期)取生效日不晚于它的
                               最后一项, 早于第一项的取第一项。A 股可传
                               ``aq.CN_STOCK_STAMP_TAX_SCHEDULE``; A 股
                               broker_profile 模板默认带它。不能与
                               ``stamp_tax_rate`` 同时传。按品种配置的
                               ``InstrumentConfig.stamp_tax_rate`` 仍是固定税率。
                               未传时可经 ``StrategyConfig(stamp_tax_schedule=...)``
                               配置。
    :param transfer_fee_rate: 过户费率 (默认 0.0)
    :param min_commission: 最低佣金 (默认 0.0)
    :param slippage: 滑点策略。必须显式传 dict，如
                     {"type": "percent", "value": 0.0002}、
                     {"type": "fixed", "value": 0.2}、
                     {"type": "ticks", "value": 1}。
                     不再接受裸数字（含 0），传入会抛 TypeError。
                     要关掉滑点（包括覆盖 broker_profile 模板里的滑点）传
                     {"type": "zero"}；不传或传 None 表示不覆盖：设了
                     broker_profile 时沿用模板滑点，否则不加滑点。
    :param volume_limit_pct: 成交量限制比例, 默认 0 表示不限制; 截断量按手数向下取整
    :param fill_policy: 统一成交语义配置（可选），传入 ``FillMode`` 对象:
        ``NextOpen()`` 下一根开盘价、``NextClose()`` 下一根收盘价、
        ``CurrentClose()`` 当根收盘价、``NextAverage()`` 下一根 OHLC4 均价、
        ``NextHighLowMid()`` 下一根 HL2 中位价。
        ``CurrentClose`` 可选 ``timer_fill_timing="immediate"|"deferred"`` 控制
        定时器触发下单是否延迟到下一事件成交。
        旧的 dict 形式与 ``make_fill_policy(...)`` 已移除，
        传入 dict 会抛出 ``TypeError``。
    :param legacy_execution_policy_compat: 已移除，不再支持。
    :param strict_strategy_params: 是否严格校验策略构造参数。True 时若参数不匹配将抛错；
                                   False 时保持兼容行为（忽略未知参数并在失败时
                                   回退无参构造）。
    :param zero_volume_orders: 下一根 bar 成交的订单遇到该标的零量 bar 时怎么办
        (未传时可经 ``StrategyConfig(zero_volume_orders=...)`` 配置)。
        ``"reject"``(缺省)按停牌拒单。``"keep_intraday"``: 订单创建的那个交易日内
        继续挂着, 留到下一根有量的 bar 撮合(分钟线上个别分钟没有成交的品种用它);
        到下一交易日的第一根 bar 仍是零量时拒单, 所以日线上的停牌仍然拒单。当日
        一直没等到有量 bar 的订单按有效期处理: ``TimeInForce.Day`` 收盘过期, GTC
        留到下一交易日。该标的完全没有行情的时间片两种取值都拒单。
    :param simulate_ticks: 回测数据只有 K 线时, 把每根 K 线拆成四个模拟 tick
        (开盘价、两个极值、收盘价)驱动 ``on_tick``。``on_tick`` 里下的单按模拟
        tick 撮合; ``on_bar`` 等处下的单仍按 K 线撮合, 结果与关闭时相同。数据里
        已有真实 tick 时不能使用。精度上限见文档。
    :param window_preload: 用现成的日线给 ``subscribe_bars("1d" / "1w" / "1mon")``
        的窗口预热, 形如 ``{"1d": 日线数据}``(数据为 DataFrame、``{symbol: DataFrame}``
        或 ``List[Bar]``; 只有日期的日线按交易日收盘时刻处理)。基础数据第一根 bar
        之前的日线写入日线窗口历史并聚合出周线、月线窗口, 同时推进
        ``self.I(..., freq=)`` 指标; 不早于基础数据第一根 bar 的日线丢弃, 衔接处
        在形成的周、月窗口由基础 bar 接着并入。不触发回调、不撮合、不写基础周期
        历史。键只能是 ``"1d"``。也可以传函数 ``f(symbols, freq, count)`` 按需取数:
        只有策略订阅了这些窗口时才调用一次(``freq`` 恒为 ``"1d"``, ``count`` 是建议
        的日线根数, 算法同 ``run_live`` 的自动预热), 返回基础数据之前的日线(形态同
        上); 它抛出的异常原样向外抛。
    :param run_info: 运行信息(可选), 策略经只读的 ``self.run_info`` 读取。键为字符串,
        值为 str/int/float/bool/None 及由它们组成的 list/tuple/dict; 其他类型报
        ``TypeError``, NaN/无穷大报 ``ValueError``。框架不解释其中的键, 深拷贝后
        冻结交给主策略、各槽位与指标脚本, 不入存档。与 ``context`` 互不影响
    :param pre_trade_checks: 下单前检查(可选): 可调用对象的序列, 每个形如
        ``check(order, strategy)``, ``order`` 是只读的 ``PreTradeOrder``, 返回
        ``None`` 放行、返回字符串拒单(字符串即原因)。对本次运行的全部策略(含各
        槽位)生效, 在数量已定、拆开平腿之前按列表顺序执行, 第一条拒单即停, 先于
        策略级限额与内置风控; 被拒的委托记为 Rejected 并触发 ``on_order`` +
        ``on_reject``。检查抛异常或返回值不是 ``None`` / 字符串时回测终止并抛出。
        止损止盈子单、强平、到期处理与撤单不经过检查。元素不可调用时报
        ``TypeError``。不入存档, 回测结束后也不留在策略实例上
    :param stop_flag: 可编程停止标志 (:class:`StopFlag`)。传入后任意线程调用它的
        ``set()``, 引擎会在下一个时间片开始前结束本次回测, 走与 ``duration`` 相同的
        正常收尾路径(flush 尾部窗口、触发 ``on_stop``), 返回值是截至停止时刻的结果,
        不抛异常。一个标志只停它对应的那一次回测; 为一次运行专门新建标志。参数优化
        的 ``timeout`` 就是靠它把超时的组合真正停下来
    :param timezone: 时区名称 (默认 "Asia/Shanghai")
    :param sessions: 代码前缀 → 时段模板名或自定义时段表（"default" 为全局默认）；
                     不传时中国时区按资产类型取默认（股票 CN_STOCK、
                     期货 CN_FUTURES_DAY、期权 CN_OPTION），其他时区全天连续。
                     可选模板见 aq.SessionResolver.templates()。自定义时段表写
                     段列表 ``[(start, end, session), ...]``，如
                     ``{"xx": [("21:00", "02:30", "continuous"),
                     ("09:00", "11:30", "continuous")]}``：时刻为 "HH:MM"，
                     session 取 continuous / opening_auction / auction_hold /
                     closing_auction / break / post_close（段外即闭市，不写
                     closed）；开始不早于 18:00 的段算前一交易日的夜盘，结束早于
                     开始表示跨午夜；可选第 4 项 "prev"/"day" 显式指定锚定。
                     非中国时区的自定义表不传 trading_calendar 时以数据为准
    :param trading_calendar: 交易日列表（date/字符串/Timestamp），一般不用传。
                             不传时中国时区用内置的交易所日历（节假日不算
                             交易日），并把数据里出现过行情的日期并入交易日；
                             超出内置日历范围或非中国时区的自定义时段表，
                             所有标的都没有行情的工作日不算交易日；
                             ALWAYS_OPEN 每天都算
    :param default_sellable_after_days: 运行级默认 T+N 规则（0=T+0，1=T+1），
                       仅作用于未在 InstrumentConfig.sellable_after_days 上显式配置的
                       STOCK/FUND；不传时中国时区（Asia/Shanghai）STOCK/FUND 默认
                       T+1，其余市场与资产类别默认 T+0。它只是默认值，不会改变市场模型。
    :param initialize: 初始化回调函数 (仅当 strategy 为函数时使用)
    :param on_start: 启动回调函数 (仅当 strategy 为函数时使用)
    :param on_stop: 停止回调函数 (仅当 strategy 为函数时使用)
    :param on_tick: Tick 回调函数 (仅当 strategy 为函数时使用)
    :param on_order: 订单回调函数 (仅当 strategy 为函数时使用)
    :param on_trade: 成交回调函数 (仅当 strategy 为函数时使用)
    :param on_timer: 定时器回调函数 (仅当 strategy 为函数时使用)
    :param context: 初始上下文数据 (仅当 strategy 为函数时使用)
    :param history_depth: 自动维护历史数据的长度 (0 表示禁用)
    :param warmup_period: 策略预热期 (Bar 数量)。历史缓冲深度取它与 history_depth 的
                          较大值; 每个标的攒够这么多根之前不调 on_bar / on_bars,
                          其它回调 (on_after_trading、on_timer 等) 不受此限制
    :param lot_size: 最小交易单位。如果是 int，则应用于所有标的；
                     如果是 Dict[str, int]，则按代码匹配；如果不传(None)，默认为 1。
    :param show_progress: 是否显示进度条 (默认 True)
    :param start_time: 回测开始时间 (e.g., "2020-01-01 09:30"). 优先级高于
                       config.start_time。若传入 naive 时间，将按当前 `timezone`
                       解释，再转换为 UTC 参与过滤。
    :param end_time: 回测结束时间 (e.g., "2020-12-31 15:00"). 优先级高于
                     config.end_time。若传入 naive 时间，将按当前 `timezone`
                     解释，再转换为 UTC 参与过滤。
    :param catalog_path: 当 data 未显式传入时，按该目录加载 ParquetDataCatalog 数据。
                         不传则使用 ParquetDataCatalog 默认目录。
    :param config: BacktestConfig 配置对象 (可选)
    :param strategy_runtime_config: 策略运行时配置对象或字典 (可选)
    :param runtime_config_override: 是否覆盖策略实例内已有 runtime_config (默认 True)
    :param strategy_id: 策略归属 ID（预留多策略归因字段，默认 "_default"）
    :param strategies_by_slot: 可选 slot->策略映射，用于启用多策略 slot 迭代执行
    :param indicators: 叠加的指标脚本(aq.Indicator 子类或实例), 各占一个 slot, 不交易
    :param strategy_max_order_value: 可选策略级单笔下单金额上限映射
                                    （strategy_id->max_value）
    :param strategy_max_order_size: 可选策略级单笔下单数量上限映射
                                   （strategy_id->max_size）
    :param strategy_max_position_size: 可选策略级净持仓数量上限映射
                                       （strategy_id->max_abs_position）
    :param strategy_max_daily_loss: 可选策略级日内亏损上限映射
                                    （strategy_id->max_daily_loss）
    :param strategy_max_drawdown: 可选策略级回撤上限映射
                                  （strategy_id->max_drawdown）
    :param strategy_reduce_only_after_risk: 可选策略级风控触发后仅平仓开关映射
                                            （strategy_id->bool）
    :param strategy_risk_cooldown_bars: 可选策略级风控触发后冷却 bars 映射
                                        （strategy_id->cooldown_bars）
    :param strategy_priority: 可选策略级执行优先级映射（strategy_id->priority）
    :param strategy_risk_budget: 可选策略级累计风险预算映射（strategy_id->budget）
    :param strategy_fill_policy: 可选策略级默认成交策略映射
                                 （strategy_id->fill_policy）。
                                 下单优先级：订单级 > 策略级 > 运行级。
    :param strategy_slippage: 可选策略级默认滑点映射
                              （strategy_id->slippage）。
                              下单优先级：订单级 > 策略级 > 引擎级。
    :param strategy_commission: 可选策略级默认佣金映射
                                （strategy_id->commission）。
                                下单优先级：订单级 > 策略级 > 引擎级。
    :param portfolio_risk_budget: 可选账户级累计风险预算上限
    :param risk_budget_mode: 风险预算口径，支持 order_notional/trade_notional
    :param risk_budget_reset_daily: 风险预算是否按交易日重置
    :param analyzer_plugins: Analyzer 插件列表，
                             接收 on_start/on_bar/on_trade/on_finish 生命周期事件
    :param on_event: 可选流式事件回调。阶段 5 后 `run_backtest` 始终走统一事件内核；
                     不传时内部使用 no-op 回调并保持返回语义不变。
    :param broker_profile: 可选券商/成本模板：内置名称
                           (``"cn_stock_standard"`` / ``"cn_stock_t1_low_fee"`` /
                           ``"cn_stock_sim_high_slippage"``) 或
                           ``BrokerProfile`` 对象。
    :param market_rules: 运行级市场规则配置 ``MarketRulesConfig``；状态提供者、
        数量规则表、涨跌停校验与滑点价格边界都在这里设置。
    故障速查可参考 docs/zh/advanced/runtime_config.md，
    英文文档参考 docs/en/advanced/runtime_config.md
    :param kwargs: 少数引擎参数经它传入(如 ``multiplier``、``margin_ratio``、
        ``asset_type``、``instruments``), 其余按策略参数处理: 传策略类时须是该类
        声明过的参数字段; 传策略实例或函数式策略时不接受其他参数。无法识别的参数
        在 ``strict_strategy_params=True`` 时抛 ``TypeError``, 否则告警后忽略。
        标的配置不在此列: 用 ``config=BacktestConfig(instruments_config=...)``。
    :return: 回测结果 Result 对象

    配置优先级说明 (Parameter Priority):
    ----------------------------------
    本函数参数采用以下优先级顺序解析（由高到低）：

    1. **Explicit Arguments (显式参数)**:
       直接传递给 `run_backtest` 的参数优先级最高。
       例如: `run_backtest(..., start_time="2022-01-01")` 会覆盖 Config 中的设置。

    2. **Configuration Objects (配置对象)**:
       如果显式参数为 `None`，则尝试从 `config` (`BacktestConfig`) 及其子配置
       (`StrategyConfig`) 中读取。
       例如: `config.start_time` 或 `config.strategy_config.initial_cash`。

    3. **Default Values (默认值)**:
       如果上述两者都未提供，则使用系统默认值。
       例如: `initial_cash` 默认为 1,000,000。
    """
    if "_engine_mode" in kwargs:
        raise TypeError("_engine_mode is no longer supported")
    if "t_plus_one" in kwargs:
        raise TypeError(
            "run_backtest() 已移除 t_plus_one；请改用 "
            "default_sellable_after_days=0/1，或在 InstrumentConfig 上设置 "
            "sellable_after_days"
        )
    _raise_if_legacy_execution_policy_used(
        legacy_mode_used="execution_mode" in kwargs,
        legacy_timer_used="timer_execution_policy" in kwargs,
        api_name="run_backtest",
    )
    # 最先校验: 取值不合规时在加载数据、构造策略之前报错
    frozen_run_info = freeze_run_info(run_info)
    checked_pre_trade_checks = validate_pre_trade_checks(pre_trade_checks)
    _reject_removed_run_args(kwargs, "run_backtest")
    resolved_market_rules = _resolve_market_rules_arg(market_rules, config)
    futures_rules = find_rule_table(resolved_market_rules, CNFuturesRules)
    options_rules = find_rule_table(resolved_market_rules, CNOptionsRules)
    market_rule_resolver = MarketRulesResolver(resolved_market_rules)
    if resolved_market_rules.enforce_price_limit:
        (
            explicit_pct_by_symbol,
            board_by_symbol,
        ) = _explicit_price_limit_maps_from_config(config)
        data = _maybe_derive_price_limit_columns(
            data,
            market_rule_resolver,
            resolved_market_rules,
            symbols,
            config,
            explicit_price_limit_by_symbol=explicit_pct_by_symbol,
            price_limit_table=resolved_market_rules.price_limit_table,
            board_by_symbol=board_by_symbol,
        )
    reject_framework_context_keys(context)
    strategy_config = config.strategy_config if config is not None else None
    (
        strategy_id,
        strategies_by_slot,
        strategy_max_order_value,
        strategy_max_order_size,
        strategy_max_position_size,
        strategy_max_daily_loss,
        strategy_max_drawdown,
        strategy_reduce_only_after_risk,
        strategy_risk_cooldown_bars,
        strategy_priority,
        strategy_risk_budget,
        strategy_fill_policy,
        strategy_slippage,
        strategy_commission,
        portfolio_risk_budget,
        strategy_runtime_config,
        strategy_source,
        strategy_loader,
        strategy_loader_options,
    ) = _apply_strategy_config_overrides(
        strategy_config=strategy_config,
        strategy_id=strategy_id,
        strategies_by_slot=strategies_by_slot,
        strategy_max_order_value=strategy_max_order_value,
        strategy_max_order_size=strategy_max_order_size,
        strategy_max_position_size=strategy_max_position_size,
        strategy_max_daily_loss=strategy_max_daily_loss,
        strategy_max_drawdown=strategy_max_drawdown,
        strategy_reduce_only_after_risk=strategy_reduce_only_after_risk,
        strategy_risk_cooldown_bars=strategy_risk_cooldown_bars,
        strategy_priority=strategy_priority,
        strategy_risk_budget=strategy_risk_budget,
        strategy_fill_policy=strategy_fill_policy,
        strategy_slippage=strategy_slippage,
        strategy_commission=strategy_commission,
        portfolio_risk_budget=portfolio_risk_budget,
        strategy_runtime_config=strategy_runtime_config,
        strategy_source=strategy_source,
        strategy_loader=strategy_loader,
        strategy_loader_options=strategy_loader_options,
    )
    stamp_tax_rate_explicit = stamp_tax_rate is not None
    explicit_commission_rate = commission_rate
    explicit_stamp_tax_rate = stamp_tax_rate
    explicit_transfer_fee_rate = transfer_fee_rate
    explicit_min_commission = min_commission
    explicit_slippage = slippage
    explicit_volume_limit_pct = volume_limit_pct
    explicit_stamp_tax_schedule = stamp_tax_schedule
    explicit_lot_size = lot_size
    raw_profile = broker_profile
    if raw_profile is None and config is not None:
        raw_profile = config.broker_profile
    profile = _resolve_broker_profile(raw_profile)
    broker_profile_values = _broker_profile_defaults(profile)
    if broker_profile_values:
        if initial_cash is None:
            initial_cash = cast(
                Optional[float], broker_profile_values.get("initial_cash")
            )
        if commission_rate is None:
            commission_rate = cast(
                Optional[float], broker_profile_values.get("commission_rate")
            )
        if slippage is None:
            slippage = cast(SlippageInput, broker_profile_values.get("slippage"))
        if volume_limit_pct is None:
            volume_limit_pct = cast(
                Optional[float], broker_profile_values.get("volume_limit_pct")
            )
        if lot_size is None:
            lot_size = cast(
                Optional[Union[int, Dict[str, int]]],
                broker_profile_values.get("lot_size"),
            )
        if stamp_tax_rate is None:
            stamp_tax_rate = cast(
                Optional[float], broker_profile_values.get("stamp_tax_rate")
            )
        if transfer_fee_rate is None:
            transfer_fee_rate = cast(
                Optional[float], broker_profile_values.get("transfer_fee_rate")
            )
        if min_commission is None:
            min_commission = cast(
                Optional[float], broker_profile_values.get("min_commission")
            )
    # 运行级 lot_size 回退的来源: 显式入参 > 券商模板 > 框架默认(1.0)。
    if explicit_lot_size is not None:
        lot_size_default_source = RuleSource.EXPLICIT_DEFAULT.value
    elif lot_size is not None:
        lot_size_default_source = RuleSource.BROKER_PROFILE.value
    else:
        lot_size_default_source = RuleSource.FRAMEWORK_DEFAULT.value
    # 指标脚本是"只画图不交易"的 slot: 复用多策略拓扑, 在风控校验之前并入 slot 表,
    # 让后续所有按 slot key 的校验/归属/窗口订阅合并对它一视同仁。
    # 先解析策略(含 strategy_source 加载), 让类定义行的 id 参与 strategy_id 对账:
    # 否则从源码加载的策略写了 id= 会被静默忽略。
    strategy_input = resolve_strategy_input(
        strategy=strategy,
        strategy_source=strategy_source,
        strategy_loader=strategy_loader,
        strategy_loader_options=strategy_loader_options,
    )
    strategy_id = reconcile_strategy_id(strategy_input, strategy_id)
    strategies_by_slot = merge_indicators_into_slots(
        strategy_id, strategies_by_slot, indicators
    )
    portfolio_risk_budget, risk_budget_mode = _validate_strategy_risk_inputs(
        strategies_by_slot=strategies_by_slot,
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
    )
    risk_budget_reset_daily = bool(risk_budget_reset_daily)
    effective_strategy_id = strategy_id or "_default"
    indicator_stream_requested = (
        on_event is not None or kwargs.get("_stream_on_event") is not None
    )
    prepared_stream_runtime = _prepare_stream_runtime(
        on_event=on_event,
        kwargs=kwargs,
        owner_strategy_id=effective_strategy_id,
        patch_owner_strategy_id=True,
    )
    stream_on_event = prepared_stream_runtime.stream_on_event
    indicator_stream_emitter = (
        prepared_stream_runtime.indicator_stream_emitter
        if indicator_stream_requested
        else None
    )
    event_stats_snapshot = prepared_stream_runtime.event_stats_snapshot
    stream_progress_interval = prepared_stream_runtime.stream_progress_interval
    stream_equity_interval = prepared_stream_runtime.stream_equity_interval
    stream_batch_size = prepared_stream_runtime.stream_batch_size
    stream_max_buffer = prepared_stream_runtime.stream_max_buffer
    stream_error_mode = prepared_stream_runtime.stream_error_mode
    stream_mode = prepared_stream_runtime.stream_mode

    # 0. 设置默认值 (如果未传入且未在 Config 中设置)
    # 优先级: 参数 > Config > 默认值

    # Defaults
    DEFAULT_INITIAL_CASH = float(getattr(StrategyConfig, "initial_cash", 100000.0))
    DEFAULT_COMMISSION_RATE = 0.0
    DEFAULT_SHOW_PROGRESS = True
    DEFAULT_HISTORY_DEPTH = 0

    # Resolve Initial Cash
    if initial_cash is None:
        if config and config.strategy_config:
            initial_cash = config.strategy_config.initial_cash
        else:
            initial_cash = DEFAULT_INITIAL_CASH

    (
        resolved_commission_policy,
        stamp_tax_rate,
        transfer_fee_rate,
        min_commission,
    ) = _resolve_stock_fee_rules(
        commission_policy=commission_policy,
        commission_rate=commission_rate,
        stamp_tax_rate=stamp_tax_rate,
        transfer_fee_rate=transfer_fee_rate,
        min_commission=min_commission,
        broker_profile_values=broker_profile_values,
        strategy_config=strategy_config,
    )
    if (
        stamp_tax_schedule is None
        and not stamp_tax_rate_explicit
        and config is not None
        and config.strategy_config is not None
    ):
        stamp_tax_schedule = config.strategy_config.stamp_tax_schedule
    resolved_stamp_tax_schedule = _resolve_stamp_tax_schedule(
        stamp_tax_schedule,
        rate_explicit=stamp_tax_rate_explicit,
        broker_profile_values=broker_profile_values,
    )
    if resolved_stamp_tax_schedule:
        # 固定税率取时间表最新一档: 策略读到的 self.stamp_tax_rate 即现行税率
        stamp_tax_rate = resolved_stamp_tax_schedule[-1][1]
    commission_policy = resolved_commission_policy
    commission_rate = (
        float(commission_policy["value"])
        if commission_policy["type"] == "percent"
        else DEFAULT_COMMISSION_RATE
    )

    # Resolve Slippage & Volume Limit
    if slippage is None:
        if config and config.strategy_config:
            slippage = config.strategy_config.slippage

    if volume_limit_pct is None:
        if config and config.strategy_config:
            volume_limit_pct = config.strategy_config.volume_limit_pct
        else:
            volume_limit_pct = 0.0

    # Resolve Timezone
    if timezone is None:
        if config and config.timezone:
            timezone = config.timezone
        else:
            timezone = DEFAULT_TIMEZONE

    # 运行级默认覆盖 (Optional): 未传时各品种按 market + 资产类别默认解析.
    default_override = (
        validate_default_sellable_after_days(default_sellable_after_days)
        if default_sellable_after_days is not None
        else None
    )
    default_days_source = (
        SOURCE_EXPLICIT_DEFAULT
        if default_override is not None
        else SOURCE_MARKET_DEFAULT
    )

    # 交易时段表与交易日历：在这里构造解析器即完成参数校验(未知模板名/空日历报错)
    calendar_days = _normalize_trading_calendar(trading_calendar)
    session_map = normalize_sessions(sessions)
    session_resolver = SessionResolver(
        sessions=session_map, trading_calendar=calendar_days, timezone=timezone
    )

    # Resolve Show Progress
    if show_progress is None:
        if config and config.show_progress is not None:
            show_progress = config.show_progress
        else:
            show_progress = DEFAULT_SHOW_PROGRESS

    # Resolve History Depth
    if history_depth is None:
        if config and config.history_depth is not None:
            history_depth = config.history_depth
        else:
            history_depth = DEFAULT_HISTORY_DEPTH

    # 1. 确保日志已初始化
    logger = get_logger("backtest")
    if not has_configured_handler(logger.name, namespace_only=True):
        register_logger(console=True, level="INFO")
        logger = get_logger("backtest")
    date_only_rewriter = _DateOnlyRewriter(
        session_resolver,
        timezone,
        logger,
        warn_non_session_day=calendar_days is not None,
    )
    normalized_analyzers = _coerce_analyzer_plugins(analyzer_plugins)

    # 1.2 检查 PyCharm 环境下的进度条可见性
    if show_progress and "PYCHARM_HOSTED" in os.environ:
        # PyCharm Console 或 Run 窗口未开启模拟终端时，isatty 通常为 False
        if not sys.stderr.isatty():
            logger.warning(
                "Progress bar might be invisible in PyCharm. "
                "Solution: Enable 'Emulate terminal in output console' "
                "in Run Configuration."
            )

    # 1.5 处理 Config 覆盖 (剩余部分)
    # Resolve effective start/end time for filtering
    # Priority: explicit argument > config

    if start_time is None:
        if config and config.start_time:
            start_time = config.start_time

    if end_time is None:
        if config and config.end_time:
            end_time = config.end_time

    # Handle strategy_params explicitly
    if "strategy_params" in kwargs:
        s_params = kwargs.pop("strategy_params")
        if isinstance(s_params, dict):
            kwargs.update(s_params)
    if "strategy_runtime_config" in kwargs:
        kwargs_runtime_config = kwargs.pop("strategy_runtime_config")
        if strategy_runtime_config is None:
            strategy_runtime_config = kwargs_runtime_config
    symbols, effective_symbols, symbols_explicit = _resolve_effective_symbols(
        symbols=symbols,
        kwargs=kwargs,
        api_name="run_backtest",
    )

    strategy_kwargs = dict(kwargs)
    if start_time and _accepts_strategy_kwarg(strategy_input, "start_time"):
        strategy_kwargs["start_time"] = start_time
    if end_time and _accepts_strategy_kwarg(strategy_input, "end_time"):
        strategy_kwargs["end_time"] = end_time
    if (
        symbols is not None
        and "symbols" not in strategy_kwargs
        and _accepts_strategy_kwarg(strategy_input, "symbols")
    ):
        strategy_kwargs["symbols"] = symbols
    strategy_instance = _build_strategy_instance(
        strategy_input,
        strategy_kwargs,
        strict_strategy_params,
        logger,
        initialize,
        on_start,
        on_resume,
        on_train_signal,
        on_stop,
        on_tick,
        on_order,
        on_trade,
        on_reject,
        on_before_trading,
        on_after_trading,
        on_cross_section,
        on_portfolio_update,
        on_error,
        on_expiry,
        on_pre_open,
        on_timer,
        context,
        on_bars=on_bars,
        run_info=frozen_run_info,
    )
    slot_strategy_instances: Dict[str, Strategy] = {}
    if strategies_by_slot:
        for slot_key, slot_strategy_input in strategies_by_slot.items():
            slot_key_str = str(slot_key).strip()
            if not slot_key_str:
                raise ValueError("strategy slot id cannot be empty")
            slot_strategy_kwargs = dict(kwargs)
            if symbols is not None and _accepts_strategy_kwarg(
                slot_strategy_input, "symbols"
            ):
                slot_strategy_kwargs["symbols"] = symbols
            if start_time and _accepts_strategy_kwarg(
                slot_strategy_input, "start_time"
            ):
                slot_strategy_kwargs["start_time"] = start_time
            if end_time and _accepts_strategy_kwarg(slot_strategy_input, "end_time"):
                slot_strategy_kwargs["end_time"] = end_time
            slot_strategy_instances[slot_key_str] = _build_strategy_instance(
                slot_strategy_input,
                slot_strategy_kwargs,
                strict_strategy_params,
                logger,
                initialize,
                on_start,
                on_resume,
                on_train_signal,
                on_stop,
                on_tick,
                on_order,
                on_trade,
                on_reject,
                on_before_trading,
                on_after_trading,
                on_cross_section,
                on_portfolio_update,
                on_error,
                on_expiry,
                on_pre_open,
                on_timer,
                context,
                on_bars=on_bars,
                run_info=frozen_run_info,
            )
    all_strategy_instances = [strategy_instance, *slot_strategy_instances.values()]
    configured_slot_ids = [effective_strategy_id]
    for slot_key in slot_strategy_instances.keys():
        if slot_key not in configured_slot_ids:
            configured_slot_ids.append(slot_key)
    normalized_strategy_fill_policy = _normalize_strategy_fill_policy_map(
        strategy_fill_policy,
        configured_slot_ids,
        logger,
    )
    normalized_strategy_slippage = _normalize_strategy_slippage_map(
        strategy_slippage,
        configured_slot_ids,
        logger,
    )
    normalized_strategy_commission = _normalize_strategy_commission_map(
        strategy_commission,
        configured_slot_ids,
    )
    setattr(strategy_instance, "_owner_strategy_id", effective_strategy_id)
    for slot_key, slot_strategy in slot_strategy_instances.items():
        setattr(slot_strategy, "_owner_strategy_id", slot_key)
    # 数据周期注入 self.freq(只读)。freq 此前只用于 tick→bar 聚合、用完即弃,
    # 策略没有任何途径知道自己跑在什么周期上。纯 bar 数据不传 freq 时保持 None
    # (不从相邻 bar 时间戳差推断: 停牌/跨日/午休会让它给出错误答案)。
    # 多策略槽位共用同一份数据, 故所有实例注入同一个值。
    for current_strategy in all_strategy_instances:
        setattr(current_strategy, "_framework_freq", freq)
    # 运行信息(self.run_info): 每次运行都写, 不传时写空映射, 传入实例上次运行留下
    # 的值不沿用。各槽位与指标脚本共用同一份只读对象。
    for current_strategy in all_strategy_instances:
        ensure_run_info_untampered(current_strategy)
        current_strategy._framework_run_info = frozen_run_info
        # 回测里 is_live 恒为 False: 实例上残留的实盘标记不带进回测
        current_strategy._framework_is_live = False
    indicator_recorder = _attach_indicator_recorder(
        stream_emitter=indicator_stream_emitter,
        strategy_instance=strategy_instance,
        slot_strategy_instances=slot_strategy_instances,
        recorder=indicator_recorder,
    )
    _attach_notify_emitter(
        strategy_instance,
        slot_strategy_instances,
        prepared_stream_runtime.user_stream_emitter,
    )
    setattr(strategy_instance, "_slot_strategies", dict(slot_strategy_instances))
    setattr(strategy_instance, "_strategy_slot_ids", list(configured_slot_ids))
    if normalized_strategy_fill_policy is not None:
        for current_strategy in all_strategy_instances:
            setattr(
                current_strategy,
                "_strategy_fill_policy_map",
                dict(normalized_strategy_fill_policy),
            )
    if normalized_strategy_slippage is not None:
        for current_strategy in all_strategy_instances:
            setattr(
                current_strategy,
                "_strategy_slippage_map",
                dict(normalized_strategy_slippage),
            )
    if normalized_strategy_commission is not None:
        for current_strategy in all_strategy_instances:
            setattr(
                current_strategy,
                "_strategy_commission_map",
                dict(normalized_strategy_commission),
            )

    if strategy_runtime_config is not None and isinstance(strategy_instance, Strategy):
        apply_strategy_runtime_config(
            strategy_instance,
            strategy_runtime_config,
            runtime_config_override,
            logger,
        )
        for slot_strategy in slot_strategy_instances.values():
            apply_strategy_runtime_config(
                slot_strategy,
                strategy_runtime_config,
                runtime_config_override,
                logger,
            )

    # 注入 context
    if context:
        for current_strategy in all_strategy_instances:
            if hasattr(current_strategy, "_context"):
                continue
            reject_context_keys_shadowing_internals(current_strategy, context)
            for k, v in context.items():
                setattr(current_strategy, k, v)
        # context 注入之后再写一次运行信息: 无论 context 里放了什么键, 策略读到的
        # 都是调用方传入的那一份。
        for current_strategy in all_strategy_instances:
            ensure_run_info_untampered(current_strategy)
            current_strategy._framework_run_info = frozen_run_info

    # 注入 Config 中的 Risk Config
    if config and config.strategy_config and config.strategy_config.risk:
        for current_strategy in all_strategy_instances:
            if hasattr(current_strategy, "risk_config"):
                current_strategy.risk_config = config.strategy_config.risk  # type: ignore

    # 注入费率/手数配置到 Strategy 实例(单一真源 _cost_config, 绕过费率只读 setter)。
    # commission_policy 此处已归一(见上 resolved_commission_policy); commission_rate 由
    # policy 派生, 不再单独注入。lot_size=None 时不覆盖(保留策略 __init__ 里的赋值)。
    for current_strategy in all_strategy_instances:
        inject = getattr(current_strategy, "_inject_cost_config", None)
        if callable(inject):
            inject(
                commission_policy=commission_policy,
                min_commission=min_commission,
                stamp_tax_rate=stamp_tax_rate,
                stamp_tax_schedule=resolved_stamp_tax_schedule,
                transfer_fee_rate=transfer_fee_rate,
                lot_size=lot_size,
            )

    normalized_global_slippage = _normalize_slippage_policy(
        slippage,
        logger=logger,
        scope="Global",
    )
    explicit_defaults: Dict[str, Any] = {}
    if explicit_commission_rate is not None:
        explicit_defaults["commission_rate"] = float(explicit_commission_rate)
    if explicit_min_commission is not None:
        explicit_defaults["min_commission"] = float(explicit_min_commission)
    if explicit_stamp_tax_rate is not None:
        explicit_defaults["stamp_tax_rate"] = float(explicit_stamp_tax_rate)
    if explicit_transfer_fee_rate is not None:
        explicit_defaults["transfer_fee_rate"] = float(explicit_transfer_fee_rate)
    if explicit_slippage is not None:
        explicit_defaults["slippage"] = dict(normalized_global_slippage)
    if explicit_volume_limit_pct is not None:
        explicit_defaults["volume_limit_pct"] = float(explicit_volume_limit_pct)
    if explicit_stamp_tax_schedule is not None:
        explicit_defaults["stamp_tax_schedule"] = resolved_stamp_tax_schedule
    resolver = InstrumentRuleResolver(
        market_rules=resolved_market_rules,
        broker_profile=profile,
        price_limit_table=resolved_market_rules.price_limit_table,
        default_sellable_after_days=default_override,
        timezone=timezone,
        defaults=_resolver_defaults(
            commission_rate=commission_rate,
            min_commission=min_commission,
            stamp_tax_rate=stamp_tax_rate,
            transfer_fee_rate=transfer_fee_rate,
            stamp_tax_schedule=resolved_stamp_tax_schedule,
            normalized_global_slippage=normalized_global_slippage,
            volume_limit_pct=volume_limit_pct,
            round_fill_price=bool(getattr(strategy_config, "round_fill_price", True)),
            explicit_defaults=explicit_defaults,
        ),
    )
    preliminary_symbols: List[str] = list(effective_symbols)
    if config and config.instruments:
        for s in config.instruments:
            if s not in preliminary_symbols:
                preliminary_symbols.append(s)
    preliminary_inst_conf_map: Dict[str, Any] = {}
    if config and config.instruments_config:
        if isinstance(config.instruments_config, list):
            for conf_item in config.instruments_config:
                if conf_item.symbol not in preliminary_inst_conf_map:
                    preliminary_inst_conf_map[conf_item.symbol] = conf_item
        elif isinstance(config.instruments_config, dict):
            for k, v in config.instruments_config.items():
                if k not in preliminary_inst_conf_map:
                    preliminary_inst_conf_map[k] = v
    preliminary_prebuilt_instruments: Dict[str, Any] = {}
    if "instruments" in kwargs:
        raw_instruments = kwargs["instruments"]
        if isinstance(raw_instruments, list):
            for item in raw_instruments:
                preliminary_prebuilt_instruments[item.symbol] = item
        elif isinstance(raw_instruments, dict):
            preliminary_prebuilt_instruments.update(raw_instruments)
    preliminary_default_expiry = _normalize_expiry_date_yyyymmdd(
        kwargs.get("expiry_date", None)
    )
    preliminary_default_option_type = kwargs.get("option_type", None)
    preliminary_default_option_margin_model = kwargs.get("option_margin_model", None)
    preliminary_default_strike_price = kwargs.get("strike_price", None)
    preliminary_default_asset_type = kwargs.get("asset_type", AssetType.Stock)
    preliminary_default_multiplier = kwargs.get("multiplier", 1.0)
    preliminary_default_margin_ratio = kwargs.get("margin_ratio", 1.0)
    # tick_size 缺省值按 asset_type 分流(基金 0.001, 其余 0.01), 显式传入的
    # tick_size 仍优先——见 _default_tick_size_for_asset_type。
    preliminary_default_tick_size = kwargs.get(
        "tick_size", _default_tick_size_for_asset_type(preliminary_default_asset_type)
    )
    preliminary_lot_size = lot_size if lot_size is not None else 1
    preliminary_default_implied_volatility = kwargs.get("implied_volatility", None)
    preliminary_default_reference_volatility = kwargs.get("reference_volatility", None)
    preliminary_default_settlement_type = _settlement_type_to_upper_name(
        kwargs.get("settlement_type", None)
    )
    preliminary_default_settlement_price = kwargs.get("settlement_price", None)
    preliminary_snapshots: Dict[str, InstrumentSnapshot] = {}
    for sym in preliminary_symbols:
        if sym in preliminary_prebuilt_instruments:
            prebuilt = preliminary_prebuilt_instruments[sym]
            prebuilt_asset = _asset_type_to_upper_name(
                getattr(prebuilt, "asset_type", "")
            )
            raw_sellable = getattr(prebuilt, "sellable_after_days", UNSET)
            if raw_sellable is None:
                raw_sellable = UNSET
            raw_price_limit = getattr(prebuilt, "price_limit_pct", UNSET)
            if raw_price_limit is None:
                raw_price_limit = UNSET
            preliminary_prebuilt_spec = resolver.resolve(
                sym,
                prebuilt_asset,
                market=getattr(prebuilt, "market", UNSET),
                board=getattr(prebuilt, "board", UNSET),
                tick_size=getattr(prebuilt, "tick_size", UNSET),
                lot_size=getattr(prebuilt, "lot_size", UNSET),
                multiplier=getattr(prebuilt, "multiplier", UNSET),
                margin_ratio=getattr(prebuilt, "margin_ratio", UNSET),
                min_quantity=getattr(prebuilt, "min_quantity", UNSET),
                quantity_step=getattr(prebuilt, "quantity_step", UNSET),
                sellable_after_days=raw_sellable,
                price_limit_pct=raw_price_limit,
                option_margin_model=getattr(prebuilt, "option_margin_model", UNSET),
                option_type=getattr(prebuilt, "option_type", UNSET),
                strike_price=getattr(prebuilt, "strike_price", UNSET),
                expiry_date=getattr(prebuilt, "expiry_date", UNSET),
                underlying_symbol=getattr(prebuilt, "underlying_symbol", UNSET),
                implied_volatility=getattr(prebuilt, "implied_volatility", UNSET),
                reference_volatility=getattr(prebuilt, "reference_volatility", UNSET),
                settlement_type=getattr(prebuilt, "settlement_type", UNSET),
                settlement_price=getattr(prebuilt, "settlement_price", UNSET),
                trading_date=None,
                contract_source=RuleSource.INSTRUMENT_OBJECT.value,
                explicit_sellable_source=RuleSource.INSTRUMENT_OBJECT.value,
            )
            preliminary_snapshots[sym] = instrument_snapshot_from_spec(
                preliminary_prebuilt_spec,
                sell_odd_lot_exempt=_sell_odd_lot_exempt_for(market_rule_resolver, sym),
            )
            continue
        conf = preliminary_inst_conf_map.get(sym)
        symbol_lot_size: Optional[float] = None
        if isinstance(preliminary_lot_size, int):
            symbol_lot_size = float(preliminary_lot_size)
        elif isinstance(preliminary_lot_size, dict):
            raw_lot = preliminary_lot_size.get(sym)
            if raw_lot is not None:
                symbol_lot_size = float(raw_lot)
        if conf is None:
            preliminary_default_spec = resolver.resolve(
                sym,
                preliminary_default_asset_type,
                tick_size=preliminary_default_tick_size,
                lot_size=float(symbol_lot_size or 1.0),
                multiplier=preliminary_default_multiplier,
                margin_ratio=preliminary_default_margin_ratio,
                option_margin_model=preliminary_default_option_margin_model,
                option_type=preliminary_default_option_type,
                strike_price=preliminary_default_strike_price,
                expiry_date=preliminary_default_expiry,
                underlying_symbol=None,
                implied_volatility=preliminary_default_implied_volatility,
                reference_volatility=preliminary_default_reference_volatility,
                settlement_type=preliminary_default_settlement_type,
                settlement_price=preliminary_default_settlement_price,
                trading_date=None,
                contract_source=RuleSource.FRAMEWORK_DEFAULT.value,
            )
            preliminary_snapshots[sym] = instrument_snapshot_from_spec(
                preliminary_default_spec,
                sell_odd_lot_exempt=_sell_odd_lot_exempt_for(market_rule_resolver, sym),
            )
            continue
        conf_static_attrs = getattr(conf, "static_attrs", {})
        if conf_static_attrs is None:
            conf_static_attrs = {}
        if not isinstance(conf_static_attrs, dict):
            raise TypeError("InstrumentConfig.static_attrs must be Dict[str, scalar]")
        preliminary_conf_spec = _resolve_config_spec(
            resolver,
            conf,
            preliminary_default_asset_type,
            trading_date=None,
            fallback_lot_size=symbol_lot_size,
            fallback_lot_source=lot_size_default_source,
        )
        preliminary_snapshots[sym] = instrument_snapshot_from_spec(
            preliminary_conf_spec,
            static_attrs=conf_static_attrs,
            sell_odd_lot_exempt=_sell_odd_lot_exempt_for(market_rule_resolver, sym),
        )
    for current_strategy in all_strategy_instances:
        current_strategy._set_instrument_snapshots(preliminary_snapshots)
        current_strategy._market_rules_resolver = market_rule_resolver
        current_strategy._market_rules_config = resolved_market_rules

    # symbols 白名单下发给策略实例(供 subscribe() 校验用): 必须在 on_start 之前,
    # 这样 on_start 里的 subscribe 才会被挡住。只在显式传了 symbols 时校验,
    # 且只在回测路径设——实盘的 subscribe 是正常的动态订阅手段, 不校验。
    # 无条件赋值(而非只在 symbols_explicit 时才赋值): 策略实例可能是从 checkpoint
    # 恢复的, `_symbol_whitelist` 会随对象一起被 pickle 持久化(load_checkpoint 用
    # 默认 __dict__ 整体恢复, 会覆盖 Strategy.__new__ 设的 None)——若本次调用
    # 没显式传 symbols 却不去覆盖它, 就会沿用上一段 checkpoint 里的旧白名单,
    # 与本次「不传 symbols = 不过滤」的意图相矛盾。
    # 用 effective_symbols(已归一 List[str])而非原始 symbols: 此处的 `symbols`
    # 仍是 _resolve_effective_symbols 的第一个返回值, 未经归一——symbols="600519"
    # 这种受支持的字符串写法下 set(symbols) 会把它拆成单字符集合, 使 subscribe()
    # 把合法的自身标的都拦下来。用 _merge_symbol_whitelist_sources 在此时(on_start
    # 之前)就把 config.instruments 与 __init__ 里已有的 _subscriptions 并进来,
    # 使这里下发的白名单与下面(:3101 附近, on_start 之后)重新合并出的 `symbols`
    # 在未发生 on_start 内 subscribe 的前提下一致。
    whitelist_for_strategy = (
        set(
            _merge_symbol_whitelist_sources(
                effective_symbols,
                config,
                strategy_instance,
                *slot_strategy_instances.values(),
            )
        )
        if symbols_explicit
        else None
    )
    strategy_instance._symbol_whitelist = whitelist_for_strategy
    for slot_strategy in slot_strategy_instances.values():
        slot_strategy._symbol_whitelist = whitelist_for_strategy

    # subscribe_bars 只认 __init__: 必须在 on_start 之前冻结, 否则 on_start 里的
    # subscribe_bars 因为还没冻结而悄悄成功(第二次真正的 on_start 被
    # _start_initialized 挡住, 不会再触发), 直到引擎启动都不会报错。
    freeze_window_subscriptions(all_strategy_instances)

    # on_start 早于正式引擎的创建, 先挂上开跑前的账户视图, 让它读得到初始资金。
    _attach_prestart_account_view(
        all_strategy_instances,
        _build_prestart_view_engine(initial_cash, config, risk_config),
    )

    # 调用 on_start 获取订阅
    # 注意：现在调用 _on_start_internal 来触发自动发现
    if hasattr(strategy_instance, "_on_start_internal"):
        strategy_instance._on_start_internal()
    elif hasattr(strategy_instance, "on_start"):
        strategy_instance.on_start()
    for slot_strategy in slot_strategy_instances.values():
        if hasattr(slot_strategy, "_on_start_internal"):
            slot_strategy._on_start_internal()
        elif hasattr(slot_strategy, "on_start"):
            slot_strategy.on_start()

    _, effective_depth = _resolve_runtime_warmup_depth(
        strategy_instance=strategy_instance,
        history_depth=history_depth,
        warmup_period=warmup_period,
        logger=logger,
    )
    manual_history_depth = max(
        int(getattr(current_strategy, "_history_depth", 0))
        for current_strategy in all_strategy_instances
    )
    indicator_warmup_depth = max(
        _resolve_incremental_indicator_warmup_depth(current_strategy)
        for current_strategy in all_strategy_instances
    )
    effective_depth = max(effective_depth, manual_history_depth, indicator_warmup_depth)
    preserve_pre_start_history = bool(start_time) and effective_depth > 0
    load_start_time = None if preserve_pre_start_history else start_time
    active_start_time_ns = (
        _to_active_start_time_ns(start_time, timezone)
        if preserve_pre_start_history
        else None
    )
    for current_strategy in all_strategy_instances:
        setattr(current_strategy, "_active_start_time_ns", active_start_time_ns)

    # 只有日期的数据改写到交易日收盘时刻时, 按与合约构建一致的优先级取资产类型
    session_asset_type_of = _build_session_asset_type_of(
        preliminary_prebuilt_instruments,
        preliminary_inst_conf_map,
        preliminary_default_asset_type,
        [
            tpl.symbol_prefix
            for tpl in (
                futures_rules.instrument_templates_by_symbol_prefix
                if futures_rules is not None
                else ()
            )
        ],
    )
    session_underlying_of = _build_session_underlying_of(
        preliminary_prebuilt_instruments, preliminary_inst_conf_map
    )
    daily_inferrer = _StampedDailyInferrer(
        session_resolver, timezone, session_asset_type_of, logger
    )

    # 3. 准备数据源和 Symbol
    feed = DataFeed()
    symbols = []
    data_map_for_indicators = {}
    # 前置过滤: List[Bar] 形态在构建 feed 前跳过白名单外的标的, 省掉排序/
    # 构建 feed 与按 symbol 分组算指标 df 的开销。与 DataFrame(:3221 附近)、
    # dict(:3250 附近) 两段用同一判据, 三种能枚举内容的形态在 symbols 上的
    # 行为保持一致 —— 语义仍由 Rust 层白名单兜底(Task 1), 这里纯属优化,
    # 覆盖不到 DataFeed 对象这种无法枚举的形态也无妨。
    filtered_out_symbols: set[str] = set()
    # Catalog 路径逐标的读取失败时记入此集合(:3464 附近), 供运行前零数据比对
    # (:4572 附近)去重——那条已有英文 warning, 不需要再叠一条中文的。
    catalog_missing_symbols: set[str] = set()

    # 合并 effective_symbols + config.instruments + 各策略当前的 _subscriptions
    # (含 on_start 里新增的订阅——此时 on_start 已跑完)。与上面(:3048 附近,
    # on_start 之前)下发给策略实例供 subscribe() 校验的白名单复用同一个合并
    # 函数, 避免两处手写而漂移出不一致的顺序。
    symbols = _merge_symbol_whitelist_sources(
        effective_symbols,
        config,
        strategy_instance,
        *slot_strategy_instances.values(),
    )

    analyzer_manager = AnalyzerManager()
    for plugin in normalized_analyzers:
        analyzer_manager.register(plugin)
    for current_strategy in all_strategy_instances:
        setattr(current_strategy, "_analyzer_manager", analyzer_manager)

    # Determine Data Loading Strategy
    # bar 数据声明的周期, 用于填 bar 区间起点; 见下方 freq 说明
    # freq 对含 Tick 的列表是聚合周期(合成 bar 的区间由聚合器填);
    # 对 bar 数据(含 data=None 时从 catalog 加载的)是声明的 bar 周期: 区间起点
    # = 时间戳 - 周期; 日历周期(周/月/季/年)取同品种上一根的时间戳。
    # DataFeed 输入已由调用方建好, 只注入 self.freq。
    if (
        simulate_ticks
        and isinstance(data, list)
        and any(isinstance(item, Tick) for item in data)
    ):
        raise ValueError(
            "simulate_ticks=True 时数据里不能有真实 tick: 模拟 tick 由引擎按 K 线生成。"
            "已有 tick 数据时去掉 simulate_ticks"
        )
    bar_period: Optional[_BarPeriod] = None
    if freq is not None and not (
        isinstance(data, list) and any(isinstance(item, Tick) for item in data)
    ):
        bar_period = _parse_bar_period(freq)
    if data is not None:
        # polars / pyarrow 输入统一转 pandas, 复用既有数据路径(issue #298)
        data = coerce_to_pandas(data)
        # 调用方自建的 DataFeed(区别于下面含 Tick 的列表归一出来的那个)
        feed_from_caller = isinstance(data, DataFeed)

        # 含 Tick(或需要校验)的列表先归一成 DataFeed, 交给下面既有的 DataFeed
        # 分支处理: 该路径已实测能正确投递 tick(feed.add_tick -> 引擎
        # Event::Tick), 无需重复实现。
        # 必须在整条 if/elif 分发链之前完成——一旦进入下面的 elif isinstance(data,
        # list) 分支, 把 data 换成 DataFeed 也不会回退到 DataFeed 分支去。
        #
        # 触发条件不是"含 Tick"而是"非纯 Bar 列表"(空列表, 或含至少一个非 Bar
        # 元素, Tick 也算非 Bar): 这样空列表与含非法元素的列表也会先过
        # normalize_market_input 的校验(早失败, 报 ValueError/TypeError 且指名
        # 位置), 而不是漏到下面 elif 分支里 .sort() 时抛出令人费解的
        # AttributeError, 或静默跳过校验直接进入撮合。纯 Bar 列表(不含 Tick 也
        # 不含非法元素)维持原分支不变, 避免多一趟遍历/排序的开销。
        if isinstance(data, list) and (
            not data or any(not isinstance(item, Bar) for item in data)
        ):
            bars_part, ticks_part = normalize_market_input(data)
            # 预计算指标依赖 data_map_for_indicators, 而归一后走的 DataFeed 分支不
            # 构建它。静默丢失指标比报错危险得多, 故显式拒绝并指向可用的替代方案。
            #
            # 判据是"是否真的声明过预计算指标":
            # 只有 self.I(PrecomputedIndicator(...)) 这条路
            # 才需要完整 DataFrame, 增量指标的 tick 路径不受影响。
            if ticks_part and any(
                getattr(one_strategy, "_precomputed_indicators", None)
                for one_strategy in all_strategy_instances
            ):
                raise ValueError(
                    "已声明的向量化预计算指标不支持含 Tick 的输入: "
                    "预计算指标需要完整的 OHLC DataFrame, 而 tick 只有成交价。请改用 "
                    "增量指标 self.I(aq.SMA(20), ...)(tick 路径已支持单值指标), "
                    "或给 run_backtest 传 freq(如 freq='1min')把 tick 聚合成 bar。"
                )
            tick_feed = DataFeed()
            if bars_part:
                tick_feed.add_bars(bars_part)
            for one_tick in ticks_part:
                tick_feed.add_tick(one_tick)
            if freq is not None:
                # 原始 tick 仍投递, 合成 bar 进同一 feed。合成 bar 按交易时段分桶
                # (与引擎同配置的解析器), intrabar 临时点的标签用同一个解析器预测。
                tick_bar_resolver = SessionResolver(
                    sessions=session_map,
                    trading_calendar=calendar_days,
                    timezone=timezone,
                )
                _activate_session_symbols(
                    tick_bar_resolver,
                    sorted({str(one_tick.symbol) for one_tick in ticks_part}),
                    session_asset_type_of,
                    underlying_of=session_underlying_of,
                )
                aggregate_ticks_into_feed(
                    tick_feed,
                    ticks_part,
                    parse_freq_to_interval_min(freq),
                    resolver=tick_bar_resolver,
                )
                for current_strategy in all_strategy_instances:
                    setattr(
                        current_strategy,
                        "_framework_tick_bar_resolver",
                        tick_bar_resolver,
                    )
            # 既有 bar(含 freq 合成的)又有 tick 的标的是双流: 基础周期指标只由
            # bar 推进, 否则 tick 与 bar 各推进一次, 值静默算错。只有 tick 的
            # 标的(纯 tick)不算, tick 照旧推进。
            tick_symbols = {str(one_tick.symbol) for one_tick in ticks_part}
            dual_symbols = (
                tick_symbols
                if freq is not None
                else tick_symbols & {str(one_bar.symbol) for one_bar in bars_part}
            )
            dual_stream = normalize_dual_stream_declaration(dual_symbols)
            for current_strategy in all_strategy_instances:
                setattr(current_strategy, "_framework_dual_stream", dual_stream)
            # 与纯 Bar 列表分支同一判据: 未显式限定标的时, 数据里的标的并入
            # symbols 并登记合约(否则只登记 BENCHMARK, 对这些标的下单因合约
            # 未登记被拒)。
            if not symbols or "BENCHMARK" in symbols:
                for one_symbol in [b.symbol for b in bars_part] + [
                    t.symbol for t in ticks_part
                ]:
                    if one_symbol not in symbols:
                        symbols.append(one_symbol)
            tick_feed.sort()
            data = tick_feed
        if isinstance(data, DataFeed):
            # Use provided DataFeed
            feed = data
            # We don't know symbols in feed easily without iteration,
            # but usually feed contains all needed data.
            # We might need to update 'symbols' if they were not provided explicitly?
            # For now, assume user provided symbols or feed covers them.
            if feed_from_caller:
                _ensure_feed_sorted(feed, logger)
                declared_symbols = list(symbols)
                _fill_feed_interval_starts(
                    feed,
                    daily_inferrer,
                    lambda names: date_only_rewriter.activate(
                        [*declared_symbols, *names],
                        session_asset_type_of,
                        underlying_of=session_underlying_of,
                    ),
                )
        elif _is_data_feed_adapter(data):
            adapter_data_map, leaked_adapter_symbols = _load_data_map_from_adapter(
                adapter=data,
                symbols=symbols,
                start_time=load_start_time,
                end_time=end_time,
                timezone=timezone,
            )
            if leaked_adapter_symbols:
                # 与 filtered_out_symbols(用户主动传 symbols 排除的标的)性质不同:
                # 这里是 adapter 违反契约返回了未请求的标的, 单独发一条 warning
                # 提醒, 不混进下面那条 INFO 汇总日志。
                logger.warning(
                    "DataFeedAdapter 返回了 %d 个未请求的标的, 已丢弃: %s",
                    len(leaked_adapter_symbols),
                    ", ".join(sorted(leaked_adapter_symbols)),
                )
            date_only_rewriter.activate(
                [*symbols, *adapter_data_map.keys()],
                session_asset_type_of,
                underlying_of=session_underlying_of,
            )
            for sym, df in adapter_data_map.items():
                df_prep, date_only = _rewrite_date_only_frame(
                    to_indicator_frame(df, tz=date_only_rewriter.timezone),
                    date_only_rewriter,
                )
                data_map_for_indicators[sym] = df_prep
                arrays = dataframe_to_arrays(
                    df_prep, symbol=sym, tz=date_only_rewriter.timezone
                )
                interval_starts = _arrays_interval_starts(
                    arrays,
                    date_only=date_only,
                    period=bar_period,
                    fixer=daily_inferrer,
                )
                feed.add_arrays(
                    *arrays,  # type: ignore[arg-type]
                    interval_starts=interval_starts,
                )
                if sym not in symbols:
                    symbols.append(sym)
            feed.sort()
        elif isinstance(data, pd.DataFrame):
            df_input = data
            # Ensure index is datetime
            if not isinstance(df_input.index, pd.DatetimeIndex):
                # Try to find a date column if index is not date
                # Common candidates: "date", "timestamp", "datetime"
                found_date = False
                for col in ["date", "timestamp", "datetime", "Date", "Timestamp"]:
                    if col in df_input.columns:
                        df_input = df_input.set_index(col)
                        found_date = True
                        break

                if not found_date:
                    # try convert index
                    try:
                        df_input.index = pd.to_datetime(df_input.index)
                    except Exception:
                        pass

            # Ensure index is pd.Timestamp compatible
            # (convert datetime.date to Timestamp)
            # This is handled by pd.to_datetime but let's be safe for object index
            # 非 DatetimeIndex 索引统一转 datetime(兼容 pandas 2.x str dtype)
            if not isinstance(df_input.index, pd.DatetimeIndex):
                try:
                    df_input.index = pd.to_datetime(df_input.index)
                except Exception:
                    pass

            # Filter by date if provided
            if isinstance(df_input.index, pd.DatetimeIndex):
                df_input = _filter_datetime_index_frame_by_runtime_window(
                    df_input,
                    load_start_time,
                    end_time,
                    timezone,
                )
            elif load_start_time or end_time:
                if (
                    len(df_input) > 0
                    and isinstance(df_input.index[0], (dt_module.date))
                    and not isinstance(df_input.index[0], dt_module.datetime)
                ):
                    if load_start_time:
                        ts_start = _parse_runtime_boundary_timestamp(
                            load_start_time, timezone
                        )
                        df_input = df_input[df_input.index >= ts_start.date()]
                    if end_time:
                        ts_end = _parse_runtime_boundary_timestamp(end_time, timezone)
                        df_input = df_input[df_input.index <= ts_end.date()]

            df = to_indicator_frame(df_input, tz=date_only_rewriter.timezone)
            # 标的列判据对齐项目统一的别名表(schema.COLUMN_ALIASES)。原先只认英文
            # "symbol", 而 AKShare 的标准输出列名是 "股票代码" —— "从 AKShare 取多
            # 标的数据直接丢进 run_backtest" 这个最自然的用法会静默走进下方的单标的
            # 分支。这里重命名成 "symbol" 而非逐处适配下游: 后面的 isin / groupby /
            # dataframe_to_arrays 沿用同一个列名即可。
            resolved_symbol_col = resolve_columns(df).get("symbol")
            if resolved_symbol_col and resolved_symbol_col != "symbol":
                df = df.rename(columns={resolved_symbol_col: "symbol"})
            if "symbol" in df.columns:
                df = df.copy()
                df["symbol"] = df["symbol"].astype(str)
                filter_symbols = bool(symbols and "BENCHMARK" not in symbols)
                if filter_symbols:
                    # 被 isin 滤掉的标的只能从过滤前的 symbol 集合里减去白名单
                    # 求差集得到 —— isin 本身是整体布尔索引, 不是逐条判断,
                    # 拿不到"被剔除了哪些"这个信息, 只能靠过滤前后各留一份
                    # symbol 集合来对比。只记录, 不改这行既有的过滤判据本身。
                    pre_filter_symbols = set(df["symbol"].unique())
                    df = df[df["symbol"].isin(symbols)]
                    filtered_out_symbols.update(pre_filter_symbols.difference(symbols))
                if not df.empty:
                    detected_symbols = [str(s) for s in df["symbol"].unique().tolist()]
                    # 在用标的与下面最终登记为合约的 symbols 一致
                    date_only_rewriter.activate(
                        detected_symbols
                        if not symbols or symbols == ["BENCHMARK"]
                        else [*symbols, *detected_symbols],
                        session_asset_type_of,
                        underlying_of=session_underlying_of,
                    )
                    df, rewritten_rows = _rewrite_date_only_multi_symbol_frame(
                        df, date_only_rewriter
                    )
                    arrays = dataframe_to_arrays(df, tz=date_only_rewriter.timezone)
                    feed.add_arrays(
                        *arrays,  # type: ignore[arg-type]
                        interval_starts=_masked_interval_starts(
                            arrays[0],
                            rewritten_rows,
                            bar_period,
                            arrays[7],
                            fixer=daily_inferrer,
                        ),
                    )
                    grouped = df.groupby("symbol", sort=False)
                    for grouped_symbol, grouped_df in grouped:
                        sym = str(grouped_symbol)
                        data_map_for_indicators[sym] = grouped_df.copy()
                    if not symbols or symbols == ["BENCHMARK"]:
                        symbols = detected_symbols
                    else:
                        for sym in detected_symbols:
                            if sym not in symbols:
                                symbols.append(sym)
                feed.sort()
            else:
                target_symbol = symbols[0] if symbols else "BENCHMARK"
                # 同一时间戳出现多行 = 多标的被压成一条序列的可靠信号(真单标的数据
                # 每个时间戳只有一行, 故不会误报)。此前这条退化完全静默: 指标与撮合
                # 结果都不正确, instruments_config 按真实标的配的合约参数整体失效,
                # 下单真实 symbol 只会拿到 "Instrument not found"。
                if "timestamp" in df.columns and df["timestamp"].duplicated().any():
                    logger.warning(
                        "DataFrame 未识别到标的列, 已退化为单标的 %s 处理, 但检测到"
                        "同一时间戳存在多行 —— 多标的数据会被压成一条序列(指标与撮合"
                        "结果均不正确, instruments_config 按真实标的配置的合约参数也"
                        "会失效)。多标的请把标的列命名为 %s 之一, 或改用 "
                        "Dict[str, DataFrame] / list[Bar] 输入。",
                        target_symbol,
                        ", ".join(COLUMN_ALIASES["symbol"]),
                    )
                date_only_rewriter.activate(
                    symbols if target_symbol in symbols else [target_symbol],
                    session_asset_type_of,
                    underlying_of=session_underlying_of,
                )
                df, date_only = _rewrite_date_only_frame(df, date_only_rewriter)
                data_map_for_indicators[target_symbol] = df
                arrays = dataframe_to_arrays(
                    df, symbol=target_symbol, tz=date_only_rewriter.timezone
                )
                interval_starts = _arrays_interval_starts(
                    arrays,
                    date_only=date_only,
                    period=bar_period,
                    fixer=daily_inferrer,
                )
                feed.add_arrays(
                    *arrays,  # type: ignore[arg-type]
                    interval_starts=interval_starts,
                )
                feed.sort()
                if target_symbol not in symbols:
                    symbols = [target_symbol]
        elif isinstance(data, dict):
            # If explicit symbols are provided (i.e., not just the default "BENCHMARK"),
            # we filter the data dictionary to only include requested symbols.
            filter_symbols = "BENCHMARK" not in symbols
            date_only_rewriter.activate(
                [
                    *symbols,
                    *(s for s in data if not (filter_symbols and s not in symbols)),
                ],
                session_asset_type_of,
                underlying_of=session_underlying_of,
            )

            for sym, df in data.items():
                if filter_symbols and sym not in symbols:
                    filtered_out_symbols.add(sym)
                    continue

                # Ensure index is datetime
                if not isinstance(df.index, pd.DatetimeIndex):
                    # Try to find a date column if index is not date
                    found_date = False
                    for col in ["date", "timestamp", "datetime", "Date", "Timestamp"]:
                        if col in df.columns:
                            df = df.set_index(col)
                            df.index = pd.to_datetime(df.index)
                            found_date = True
                            break

                    if not found_date:
                        try:
                            df.index = pd.to_datetime(df.index)
                        except Exception:
                            pass

                # Filter by date
                if isinstance(df.index, pd.DatetimeIndex):
                    df = _filter_datetime_index_frame_by_runtime_window(
                        df,
                        load_start_time,
                        end_time,
                        timezone,
                    )

                df_prep, date_only = _rewrite_date_only_frame(
                    to_indicator_frame(df, tz=date_only_rewriter.timezone),
                    date_only_rewriter,
                )
                data_map_for_indicators[sym] = df_prep
                arrays = dataframe_to_arrays(
                    df_prep, symbol=sym, tz=date_only_rewriter.timezone
                )
                interval_starts = _arrays_interval_starts(
                    arrays,
                    date_only=date_only,
                    period=bar_period,
                    fixer=daily_inferrer,
                )
                feed.add_arrays(
                    *arrays,  # type: ignore[arg-type]
                    interval_starts=interval_starts,
                )
                if sym not in symbols:
                    symbols.append(sym)
            feed.sort()
        elif isinstance(data, list):
            if data:
                # Filter by date
                if load_start_time:
                    # Explicitly convert to int to satisfy mypy
                    ts_start_ns = _boundary_timestamp_to_utc_ns(
                        load_start_time, timezone
                    )
                    data = [b for b in data if b.timestamp >= ts_start_ns]  # type: ignore
                if end_time:
                    ts_end_ns = _boundary_timestamp_to_utc_ns(end_time, timezone)
                    data = [b for b in data if b.timestamp <= ts_end_ns]  # type: ignore

                # 前置过滤: 判据与 DataFrame(:3221 附近)/dict(:3250 附近) 两段
                # 完全一致, 避免三种形态在 symbols 上出现不一致的行为。
                filter_symbols = bool(symbols and "BENCHMARK" not in symbols)
                if filter_symbols:
                    kept_bars = []
                    for b in data:
                        if b.symbol not in symbols:  # type: ignore[union-attr]
                            filtered_out_symbols.add(b.symbol)  # type: ignore[union-attr]
                            continue
                        kept_bars.append(b)
                    data = kept_bars

                # 与 DataFrame/dict 分支一致: 数据里的标的并入 symbols 并登记合约,
                # 资产类型决定时段表(窗口切分、只有日期的改写都按它)。白名单另用
                # effective_symbols 下发, 不受此影响。
                for b in data:
                    if b.symbol not in symbols:  # type: ignore[union-attr]
                        symbols.append(b.symbol)  # type: ignore[union-attr]
                date_only_rewriter.activate(
                    symbols,
                    session_asset_type_of,
                    underlying_of=session_underlying_of,
                )
                data = _rewrite_date_only_bars(
                    data,  # type: ignore[arg-type]
                    date_only_rewriter,
                    bar_period,
                    daily_inferrer,
                )
                data.sort(key=lambda b: b.timestamp)
                feed.add_bars(data)  # type: ignore[arg-type]

                # Construct DataFrame for indicator calculation
                # Group by symbol just in case
                # 到达这里时 data 运行时必为 List[Bar](Tick/空/非法元素的列表已在
                # 分发链之前被 normalize_market_input 拦截并转为 DataFeed 走别的
                # 分支); mypy 静态上仍视 data 为 BacktestDataInput 的宽联合类型
                # (加宽是 Step 3 的要求), 故下面的属性访问需要 ignore。
                bars_by_sym: Dict[str, List[Dict[str, Any]]] = {}
                for bar in data:
                    if bar.symbol not in bars_by_sym:
                        bars_by_sym[bar.symbol] = []
                    bars_by_sym[bar.symbol].append(
                        {
                            "timestamp": pd.Timestamp(
                                bar.timestamp, unit="ns", tz="UTC"
                            ),
                            "open": bar.open,  # type: ignore[union-attr]
                            "high": bar.high,  # type: ignore[union-attr]
                            "low": bar.low,  # type: ignore[union-attr]
                            "close": bar.close,  # type: ignore[union-attr]
                            "volume": bar.volume,
                        }
                    )

                for sym, records in bars_by_sym.items():
                    df = pd.DataFrame(records)
                    if not df.empty:
                        df = df.set_index("timestamp")
                        df = df.sort_index()
                        data_map_for_indicators[sym] = df
    else:
        # 只从本地 Parquet 目录读取; 目录里没有的标的告警跳过, 不会联网取数
        if not symbols:
            logger.warning("No symbols specified and no data provided.")

        catalog = ParquetDataCatalog(root_path=catalog_path)
        logger.info(f"Loading backtest data from catalog root: {catalog.root}")
        # start_time / end_time already resolved above

        loaded_count = 0
        date_only_rewriter.activate(
            symbols,
            session_asset_type_of,
            underlying_of=session_underlying_of,
        )
        for sym in symbols:
            # Try Catalog
            df = catalog.read(
                sym,
                start_time=load_start_time,
                end_time=end_time,
                timezone=timezone,
            )
            if df.empty:
                logger.warning(f"Data not found in catalog for {sym}")
                catalog_missing_symbols.add(str(sym))
                continue

            if not df.empty:
                df, date_only = _rewrite_date_only_frame(
                    to_indicator_frame(df, tz=date_only_rewriter.timezone),
                    date_only_rewriter,
                )
                data_map_for_indicators[sym] = df
                arrays = dataframe_to_arrays(
                    df, symbol=sym, tz=date_only_rewriter.timezone
                )
                interval_starts = _arrays_interval_starts(
                    arrays,
                    date_only=date_only,
                    period=bar_period,
                    fixer=daily_inferrer,
                )
                feed.add_arrays(
                    *arrays,  # type: ignore[arg-type]
                    interval_starts=interval_starts,
                )
                loaded_count += 1

        if loaded_count > 0:
            feed.sort()
        else:
            if symbols:
                logger.warning("Failed to load data for all requested symbols.")

    # Inject timezone to strategy
    for current_strategy in all_strategy_instances:
        current_strategy.timezone = timezone

    # Inject trading days to strategy (for schedule_daily)
    all_strategy_instances = [strategy_instance, *slot_strategy_instances.values()]
    # 未传 trading_calendar：数据里出现过行情的日期并入交易日历（见
    # _calendar_adjustments_from_data），下面的交易日列表与引擎都用修正后的日历。
    calendar_adjustments: Optional[
        Tuple[List[dt_module.date], List[dt_module.date]]
    ] = None
    # 没有数据表的输入（自建 DataFeed、含 Tick 的列表）从 feed 里读 K 线索引，
    # 否则交易日列表为空、schedule_* 与 on_cross_section 都无从登记。
    event_index = (
        _sorted_event_index(data_map_for_indicators)
        if data_map_for_indicators
        else _feed_event_index(feed)
    )
    if data_map_for_indicators or event_index is not None:
        if calendar_days is None and event_index is not None:
            calendar_adjustments = _calendar_adjustments_from_data(
                event_index[0], session_resolver, timezone
            )
            if calendar_adjustments is not None and any(calendar_adjustments):
                session_resolver = session_resolver.with_calendar_adjustments(
                    *calendar_adjustments
                )
        (
            all_dates,
            day_cross_section_timestamps,
        ) = _build_session_trading_days(
            data_map_for_indicators, session_resolver, timezone, event_index
        )

        for current_strategy in all_strategy_instances:
            if hasattr(current_strategy, "_trading_days") and all_dates:
                current_strategy._trading_days = all_dates
            if hasattr(current_strategy, "_trading_day_cross_section_timestamps"):
                current_strategy._trading_day_cross_section_timestamps = (
                    day_cross_section_timestamps
                )

    # 4. 配置引擎
    engine = Engine()
    # 可编程停止: 引擎在每个时间片开始前读取, 命中后按正常收尾路径中断。
    # 参数优化用它把「超时」真正兑现成停止, 而不是留一个继续跑的线程。
    if stop_flag is not None:
        engine.set_stop_flag(stop_flag)
    cast(Any, engine).active_start_time_ns = active_start_time_ns
    for current_strategy in all_strategy_instances:
        setattr(current_strategy, "_engine", engine)
        setattr(current_strategy, "_framework_in_backtest", True)
    _prime_framework_cross_section_timers(all_strategy_instances, engine)
    if analyzer_manager.plugins:
        analyzer_manager.on_start(
            {
                "engine": engine,
                "strategy": strategy_instance,
                "strategies": list(all_strategy_instances),
                "slot_strategy_map": {
                    effective_strategy_id: strategy_instance,
                    **slot_strategy_instances,
                },
                "symbols": list(symbols),
            }
        )
    if hasattr(engine, "set_timezone_name"):
        cast(Any, engine).set_timezone_name(timezone)
    else:
        offset_delta = pd.Timestamp.now(tz=timezone).utcoffset()
        if offset_delta is None:
            raise ValueError(f"Invalid timezone: {timezone}")
        offset = int(offset_delta.total_seconds())
        engine.set_timezone(offset)
    engine.configure_sessions(session_map, calendar_days)
    if calendar_adjustments is not None:
        engine.set_calendar_adjustments(*calendar_adjustments)
    if hasattr(engine, "set_days_per_year"):
        cast(Any, engine).set_days_per_year(
            getattr(config, "days_per_year", 252.0) if config else 252.0
        )
    if hasattr(engine, "set_risk_free_rate"):
        cast(Any, engine).set_risk_free_rate(
            getattr(config, "risk_free_rate", 0.0) if config else 0.0
        )
    engine.set_cash(initial_cash)
    if hasattr(engine, "set_default_strategy_id"):
        cast(Any, engine).set_default_strategy_id(effective_strategy_id)
    if (
        strategies_by_slot
        and hasattr(engine, "set_strategy_slots")
        and hasattr(engine, "set_strategy_for_slot")
    ):
        cast(Any, engine).set_strategy_slots(configured_slot_ids)
        for slot_index, slot_id in enumerate(configured_slot_ids):
            assigned_strategy: Optional[Strategy] = None
            if slot_id == effective_strategy_id:
                assigned_strategy = strategy_instance
            else:
                assigned_strategy = slot_strategy_instances.get(slot_id)
            if assigned_strategy is not None:
                cast(Any, engine).set_strategy_for_slot(slot_index, assigned_strategy)
    if strategy_priority and hasattr(engine, "set_strategy_priorities"):
        normalized_strategy_priority: Dict[str, int] = {}
        for strategy_key, raw_priority in strategy_priority.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError("strategy_priority contains empty strategy id")
            priority_value = int(raw_priority)
            normalized_strategy_priority[strategy_key_str] = priority_value
        unknown_keys = sorted(
            set(normalized_strategy_priority.keys()).difference(
                set(configured_slot_ids)
            )
        )
        if unknown_keys:
            raise ValueError(
                "strategy_priority contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_priorities(normalized_strategy_priority)
    if strategy_risk_budget and hasattr(engine, "set_strategy_risk_budget_limits"):
        normalized_strategy_risk_budget: Dict[str, float] = {}
        for strategy_key, raw_budget in strategy_risk_budget.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError("strategy_risk_budget contains empty strategy id")
            budget_value = float(raw_budget)
            if not pd.notna(budget_value) or budget_value < 0.0:
                raise ValueError(
                    f"strategy_risk_budget for {strategy_key_str} must be >= 0"
                )
            normalized_strategy_risk_budget[strategy_key_str] = budget_value
        unknown_keys = sorted(
            set(normalized_strategy_risk_budget.keys()).difference(
                set(configured_slot_ids)
            )
        )
        if unknown_keys:
            raise ValueError(
                "strategy_risk_budget contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_risk_budget_limits(
            normalized_strategy_risk_budget
        )
    if hasattr(engine, "set_portfolio_risk_budget_limit"):
        cast(Any, engine).set_portfolio_risk_budget_limit(portfolio_risk_budget)
    if hasattr(engine, "set_risk_budget_mode"):
        cast(Any, engine).set_risk_budget_mode(risk_budget_mode)
    if hasattr(engine, "set_risk_budget_reset_daily"):
        cast(Any, engine).set_risk_budget_reset_daily(risk_budget_reset_daily)
    if strategy_max_order_value and hasattr(
        engine, "set_strategy_max_order_value_limits"
    ):
        normalized_limits: Dict[str, float] = {}
        for strategy_key, raw_limit in strategy_max_order_value.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError("strategy_max_order_value contains empty strategy id")
            limit_value = float(raw_limit)
            if not pd.notna(limit_value) or limit_value < 0.0:
                raise ValueError(
                    f"strategy_max_order_value for {strategy_key_str} must be >= 0"
                )
            normalized_limits[strategy_key_str] = limit_value
        unknown_keys = sorted(
            set(normalized_limits.keys()).difference(set(configured_slot_ids))
        )
        if unknown_keys:
            raise ValueError(
                "strategy_max_order_value contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_max_order_value_limits(normalized_limits)
    if strategy_max_order_size and hasattr(
        engine, "set_strategy_max_order_size_limits"
    ):
        normalized_limits_by_size: Dict[str, float] = {}
        for strategy_key, raw_limit in strategy_max_order_size.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError("strategy_max_order_size contains empty strategy id")
            limit_value = float(raw_limit)
            if not pd.notna(limit_value) or limit_value < 0.0:
                raise ValueError(
                    f"strategy_max_order_size for {strategy_key_str} must be >= 0"
                )
            normalized_limits_by_size[strategy_key_str] = limit_value
        unknown_keys = sorted(
            set(normalized_limits_by_size.keys()).difference(set(configured_slot_ids))
        )
        if unknown_keys:
            raise ValueError(
                "strategy_max_order_size contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_max_order_size_limits(normalized_limits_by_size)
    if strategy_max_position_size and hasattr(
        engine, "set_strategy_max_position_size_limits"
    ):
        normalized_position_limits: Dict[str, float] = {}
        for strategy_key, raw_limit in strategy_max_position_size.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError(
                    "strategy_max_position_size contains empty strategy id"
                )
            limit_value = float(raw_limit)
            if not pd.notna(limit_value) or limit_value < 0.0:
                raise ValueError(
                    f"strategy_max_position_size for {strategy_key_str} must be >= 0"
                )
            normalized_position_limits[strategy_key_str] = limit_value
        unknown_keys = sorted(
            set(normalized_position_limits.keys()).difference(set(configured_slot_ids))
        )
        if unknown_keys:
            raise ValueError(
                "strategy_max_position_size contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_max_position_size_limits(
            normalized_position_limits
        )
    if strategy_max_daily_loss and hasattr(
        engine, "set_strategy_max_daily_loss_limits"
    ):
        normalized_daily_loss_limits: Dict[str, float] = {}
        for strategy_key, raw_limit in strategy_max_daily_loss.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError("strategy_max_daily_loss contains empty strategy id")
            limit_value = float(raw_limit)
            if not pd.notna(limit_value) or limit_value < 0.0:
                raise ValueError(
                    f"strategy_max_daily_loss for {strategy_key_str} must be >= 0"
                )
            normalized_daily_loss_limits[strategy_key_str] = limit_value
        unknown_keys = sorted(
            set(normalized_daily_loss_limits.keys()).difference(
                set(configured_slot_ids)
            )
        )
        if unknown_keys:
            raise ValueError(
                "strategy_max_daily_loss contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_max_daily_loss_limits(
            normalized_daily_loss_limits
        )
    if strategy_max_drawdown and hasattr(engine, "set_strategy_max_drawdown_limits"):
        normalized_drawdown_limits: Dict[str, float] = {}
        for strategy_key, raw_limit in strategy_max_drawdown.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError("strategy_max_drawdown contains empty strategy id")
            limit_value = float(raw_limit)
            if not pd.notna(limit_value) or limit_value < 0.0:
                raise ValueError(
                    f"strategy_max_drawdown for {strategy_key_str} must be >= 0"
                )
            normalized_drawdown_limits[strategy_key_str] = limit_value
        unknown_keys = sorted(
            set(normalized_drawdown_limits.keys()).difference(set(configured_slot_ids))
        )
        if unknown_keys:
            raise ValueError(
                "strategy_max_drawdown contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_max_drawdown_limits(normalized_drawdown_limits)
    if strategy_reduce_only_after_risk and hasattr(
        engine, "set_strategy_reduce_only_after_risk"
    ):
        normalized_reduce_only_flags: Dict[str, bool] = {}
        for strategy_key, raw_flag in strategy_reduce_only_after_risk.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError(
                    "strategy_reduce_only_after_risk contains empty strategy id"
                )
            normalized_reduce_only_flags[strategy_key_str] = bool(raw_flag)
        unknown_keys = sorted(
            set(normalized_reduce_only_flags.keys()).difference(
                set(configured_slot_ids)
            )
        )
        if unknown_keys:
            raise ValueError(
                "strategy_reduce_only_after_risk contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_reduce_only_after_risk(
            normalized_reduce_only_flags
        )
    if strategy_risk_cooldown_bars and hasattr(
        engine, "set_strategy_risk_cooldown_bars"
    ):
        normalized_cooldown_bars: Dict[str, int] = {}
        for strategy_key, raw_bars in strategy_risk_cooldown_bars.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError(
                    "strategy_risk_cooldown_bars contains empty strategy id"
                )
            cooldown_bars = int(raw_bars)
            if cooldown_bars < 0:
                raise ValueError(
                    f"strategy_risk_cooldown_bars for {strategy_key_str} must be >= 0"
                )
            normalized_cooldown_bars[strategy_key_str] = cooldown_bars
        unknown_keys = sorted(
            set(normalized_cooldown_bars.keys()).difference(set(configured_slot_ids))
        )
        if unknown_keys:
            raise ValueError(
                "strategy_risk_cooldown_bars contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_risk_cooldown_bars(normalized_cooldown_bars)
    if history_depth > 0:
        engine.set_history_depth(history_depth)
    if (
        zero_volume_orders is None
        and config is not None
        and config.strategy_config is not None
    ):
        zero_volume_orders = config.strategy_config.zero_volume_orders
    zero_volume_orders = cast(
        Literal["reject", "keep_intraday"],
        _resolve_zero_volume_orders(zero_volume_orders),
    )
    if zero_volume_orders == "keep_intraday":
        cast(Any, engine).set_keep_orders_on_zero_volume(True)
    if simulate_ticks:
        engine.set_simulate_ticks(True)
        logger.info(
            "simulate_ticks=True: 每根 K 线模拟四个 tick(开、两个极值、收)"
            "驱动 on_tick; 同一根 K 线内的先后顺序是假设的, 不含盘口信息"
        )
    for current_strategy in all_strategy_instances:
        if simulate_ticks:
            # 所有标的按 tick/bar 双流处理: 基础周期指标只由 K 线推进(spec S16)。
            setattr(current_strategy, "_framework_dual_stream", True)
        # 每次回测都写: 策略实例复用时, 关闭开关的后一次要把上一次的 True 复位。
        setattr(current_strategy, "_framework_simulated_ticks", simulate_ticks)
        # 实例上一次运行留下的下单前检查不沿用; 本次的检查在开跑前才写上(见下)。
        current_strategy._framework_pre_trade_checks = ()
        # "收到过 tick"每次回测复位(实例复用时不带上一次的); 上一次中途失败
        # 留下的待还原最新价一并丢掉。
        current_strategy._framework_tick_seen = False
        current_strategy.__dict__.pop("_sim_tick_saved_state", None)
    if stream_on_event is not None:
        cast(Any, engine).set_stream_callback(stream_on_event)
        cast(Any, engine).set_stream_options(
            stream_progress_interval,
            stream_equity_interval,
            stream_batch_size,
            stream_max_buffer,
            stream_error_mode,
            stream_mode,
        )

    # 市场规则开关在注册自定义撮合器之前下发(与既有顺序保持一致)。
    _apply_market_rules_config(engine, resolved_market_rules)

    # Register Custom Matchers
    if custom_matchers:
        for asset_type, matcher in custom_matchers.items():
            try:
                cast(Any, engine).register_custom_matcher(asset_type, matcher)
            except Exception as e:
                logger.warning(
                    "Failed to register custom matcher for %s: %s",
                    asset_type,
                    e,
                )

    if fill_policy is not None:
        if isinstance(fill_policy, FillMode):
            _pb, _bo, _tp = fill_policy._to_core()
            fill_policy = {"price_basis": _pb, "bar_offset": _bo, "temporal": _tp}
        elif isinstance(fill_policy, dict):
            raise TypeError(_LEGACY_FILL_POLICY_DICT_MSG)

    resolved_policy = _resolve_execution_policy(
        execution_mode="next_open",
        timer_execution_policy="same_cycle",
        fill_policy=fill_policy,
        logger=logger,
    )
    if not hasattr(engine, "set_fill_mode"):
        raise RuntimeError(
            "Engine binary does not expose set_fill_mode; please rebuild bindings"
        )
    cast(Any, engine).set_fill_mode(
        resolved_policy.execution_mode,
        resolved_policy.temporal,
    )
    default_fill_policy: FillPolicy = {
        "price_basis": resolved_policy.price_basis,
        "bar_offset": resolved_policy.bar_offset,
        "temporal": resolved_policy.temporal,
    }
    for current_strategy in all_strategy_instances:
        setattr(current_strategy, "_default_fill_policy", dict(default_fill_policy))

    # 4.1 市场规则配置
    has_futures_instruments = False
    has_options_instruments = False
    has_non_futures_instruments = False
    if config is not None:
        if config.instruments_config:
            configured_items = (
                config.instruments_config
                if isinstance(config.instruments_config, list)
                else config.instruments_config.values()
            )
            for inst in configured_items:
                raw_asset = _effective_asset_type(inst)
                if raw_asset is None or raw_asset is UNSET:
                    has_non_futures_instruments = True
                    continue
                asset_name = _parse_asset_type_name(raw_asset)
                if asset_name == "futures":
                    has_futures_instruments = True
                elif asset_name == "option":
                    has_options_instruments = True
                    has_non_futures_instruments = True
                else:
                    has_non_futures_instruments = True
    if not has_futures_instruments or not has_options_instruments:
        default_asset_name = _parse_asset_type_name(
            kwargs.get("asset_type", AssetType.Stock)
        )
        if not has_futures_instruments:
            has_futures_instruments = default_asset_name == "futures"
        if not has_options_instruments:
            has_options_instruments = default_asset_name == "option"
    if (
        not has_futures_instruments
        and futures_rules is not None
        and futures_rules.instrument_templates_by_symbol_prefix
    ):
        has_futures_instruments = True

    # 市场模型只按资产类别/显式配置选择, 与 T+1 解耦: STOCK/FUND/FUTURES/OPTION
    # 走 ChinaMarket(费率口径与品种规则), 只有 Crypto/Forex 走 SimpleMarket。
    # T+1 规则由各 Instrument 的 sellable_after_days 在撮合/日终结算中执行,
    # 两个市场模型共用同一套冻结/解冻逻辑。
    routing_instruments = kwargs.get("instruments") or []
    if isinstance(routing_instruments, dict):
        routing_instruments = list(routing_instruments.values())
    has_simple_only_instruments = any(
        str(
            getattr(
                getattr(ic, "asset_type", None),
                "value",
                getattr(ic, "asset_type", ""),
            )
        )
        .strip()
        .upper()
        in {"CRYPTO", "FOREX"}
        for ic in routing_instruments
    )
    market_model_is_china = False
    if has_simple_only_instruments:
        if hasattr(engine, "use_simple_market_policy"):
            cast(Any, engine).use_simple_market_policy(
                commission_policy["type"], float(commission_policy["value"])
            )
        else:
            engine.use_simple_market(commission_rate)
    elif futures_rules and has_futures_instruments:
        if not futures_rules.use_china_futures_market or has_non_futures_instruments:
            engine.use_china_market()
        else:
            engine.use_china_futures_market()
        market_model_is_china = True
    elif has_options_instruments:
        market_model_is_china = _apply_option_market_rules(
            engine,
            options_rules=options_rules,
            has_futures_instruments=has_futures_instruments,
            commission_policy=commission_policy,
            logger=logger,
        )
    else:
        engine.use_china_market()
        market_model_is_china = True

    # 回测与实盘都按各品种真实交易时段撮合，时段表由 sessions= 决定。
    # 无论使用 SimpleMarket 还是 ChinaMarket，都尝试使用统一佣金策略接口。
    if hasattr(engine, "set_stock_fee_policy"):
        cast(Any, engine).set_stock_fee_policy(
            commission_policy["type"],
            float(commission_policy["value"]),
            stamp_tax_rate,
            transfer_fee_rate,
            min_commission,
        )
    else:
        engine.set_stock_fee_rules(
            commission_rate, stamp_tax_rate, transfer_fee_rate, min_commission
        )
    if resolved_stamp_tax_schedule:
        # 须在选定市场与下发固定费率之后: 切换市场会重置股票费率配置
        cast(Any, engine).set_stock_stamp_tax_schedule(resolved_stamp_tax_schedule)

    # Configure Execution parameters
    if (
        normalized_global_slippage["type"] != "zero"
        and normalized_global_slippage["value"] > 0
    ):
        if hasattr(engine, "set_slippage"):
            engine.set_slippage(
                normalized_global_slippage["type"],
                normalized_global_slippage["value"],
            )
        else:
            logger.warning(
                "Slippage policy %s set but not supported by Engine.",
                normalized_global_slippage,
            )

    # 0 表示不限制; 任何解析出来的值都下发, 不能拿默认值当哨兵跳过 (#409)
    if hasattr(engine, "set_volume_limit"):
        engine.set_volume_limit(float(volume_limit_pct))
    else:
        logger.warning(
            f"Volume limit {volume_limit_pct} set but not supported by Engine."
        )

    _apply_fund_fee_rules(
        engine,
        commission_policy=commission_policy,
        transfer_fee_rate=transfer_fee_rate,
        min_commission=min_commission,
        kwargs=kwargs,
    )
    if market_model_is_china:
        _apply_futures_global_fee_policy(
            engine,
            futures_rules=futures_rules,
            has_futures_instruments=has_futures_instruments,
            commission_policy=commission_policy,
            logger=logger,
        )

    if has_options_instruments:
        # 全局期权费率 + 前缀规则(前缀规则原在下方 sessions 块内, 其间只有期货
        # 校验/费率/时段设置, 不重置期权费率, 提前到此处等价)。
        _apply_option_fee_rules(
            engine,
            options_rules,
            logger,
            log_strategy_id=effective_strategy_id,
        )

    _apply_futures_rules_config(
        engine,
        futures_rules=futures_rules,
        market_rules=resolved_market_rules,
        has_futures_instruments=has_futures_instruments,
        logger=logger,
    )

    # Apply Risk Config

    # 1. Start with config from BacktestConfig
    current_risk_config: Optional[RiskConfig] = None
    if config and config.strategy_config and config.strategy_config.risk:
        current_risk_config = config.strategy_config.risk

    # 2. If risk_config (dict or object) is provided, merge/override
    current_risk_config = _merge_risk_config(
        current_risk_config,
        risk_config,
        logger,
        _build_backtest_log_extra(
            phase="risk",
            strategy_id=effective_strategy_id,
            slot=effective_strategy_id,
        ),
    )

    # 3. Apply if exists
    if current_risk_config:
        apply_risk_config(engine, current_risk_config)

    # Get current manager
    rm = engine.risk_manager
    engine.risk_manager = rm

    # 5. 添加标的
    # 解析 Instrument Config
    inst_conf_map = {}

    # Handle explicit Instrument objects passed via kwargs
    prebuilt_instruments = {}
    if "instruments" in kwargs:
        obs = kwargs["instruments"]
        if isinstance(obs, list):
            for o in obs:
                prebuilt_instruments[o.symbol] = o
        elif isinstance(obs, dict):
            prebuilt_instruments.update(obs)

    # From BacktestConfig
    if config and config.instruments_config:
        if isinstance(config.instruments_config, list):
            for c in config.instruments_config:
                if c.symbol not in inst_conf_map:
                    inst_conf_map[c.symbol] = c
        elif isinstance(config.instruments_config, dict):
            for k, v in config.instruments_config.items():
                if k not in inst_conf_map:
                    inst_conf_map[k] = v

    # Default values from kwargs
    default_multiplier = kwargs.get("multiplier", 1.0)
    default_margin_ratio = kwargs.get("margin_ratio", 1.0)
    default_asset_type = kwargs.get("asset_type", AssetType.Stock)
    # tick_size 缺省值按 asset_type 分流(基金 0.001, 其余 0.01), 显式传入的
    # tick_size 仍优先——见 _default_tick_size_for_asset_type。
    default_tick_size = kwargs.get(
        "tick_size", _default_tick_size_for_asset_type(default_asset_type)
    )

    # Option specific fields
    default_option_type = kwargs.get("option_type", None)
    default_option_margin_model = kwargs.get("option_margin_model", None)
    default_strike_price = kwargs.get("strike_price", None)
    default_expiry_date = _normalize_expiry_date_yyyymmdd(
        kwargs.get("expiry_date", None)
    )
    default_implied_volatility = kwargs.get("implied_volatility", None)
    default_reference_volatility = kwargs.get("reference_volatility", None)
    default_settlement_type = kwargs.get("settlement_type", None)
    default_settlement_price = kwargs.get("settlement_price", None)

    def _parse_asset_type(val: Union[str, AssetType]) -> AssetType:
        if isinstance(val, AssetType):
            return val
        if isinstance(val, str):
            v_lower = val.strip().lower()
            if v_lower == "stock":
                return AssetType.Stock
            if v_lower in {"future", "futures"}:
                return AssetType.Futures
            if v_lower == "fund":
                return AssetType.Fund
            if v_lower == "option":
                return AssetType.Option
        raise ValueError(f"Unsupported asset_type: {val}")

    def _parse_option_type(val: Any) -> Any:
        if val is None:
            return None
        # OptionType might not be available in current binary
        try:
            from ..akquant import OptionType  # type: ignore

            if isinstance(val, str):
                if val.lower() == "call":
                    return OptionType.Call
                if val.lower() == "put":
                    return OptionType.Put
                raise ValueError(f"Unsupported option_type: {val}")
            if str(val).endswith(".Call"):
                return OptionType.Call
            if str(val).endswith(".Put"):
                return OptionType.Put
        except ImportError:
            pass
        if isinstance(val, str):
            v = val.strip().upper()
            if v in {"CALL", "PUT"}:
                return v
            raise ValueError(f"Unsupported option_type: {val}")
        return val

    def _parse_option_margin_model(val: Any) -> Any:
        if val is None:
            return None
        if isinstance(val, OptionMarginModel):
            return val
        if isinstance(val, str):
            s = val.upper()
            if s == "RATIO":
                return OptionMarginModel.Ratio
            if s == "CHINA_SINGLE_LEG":
                return OptionMarginModel.ChinaSingleLeg
            if s == "US_BROKER_SINGLE_LEG":
                return OptionMarginModel.USBrokerSingleLeg
            if s == "US_BROKER_SINGLE_LEG_VOL_ADJUSTED":
                return OptionMarginModel.USBrokerSingleLegVolAdjusted
        raise ValueError(f"Unsupported option_margin_model: {val}")

    def _parse_settlement_type(
        val: Any,
    ) -> Tuple[Any, Optional[InstrumentSettlementMode]]:
        if val is None:
            return None, None
        if isinstance(val, SettlementType):
            if val == SettlementType.Physical:
                raise ValueError("Unsupported settlement_type: Physical")
            return val, _settlement_type_to_upper_name(val)
        if isinstance(val, str):
            key = val.strip().lower()
            if key in {"cash", "cash_last_price"}:
                return SettlementType.Cash, "CASH"
            if key in {"settlement_price", "cash_settlement_price"}:
                return SettlementType.Cash, "SETTLEMENT_PRICE"
            if key in {"force_close", "forceclose"}:
                return SettlementType.ForceClose, "FORCE_CLOSE"
            raise ValueError(f"Unsupported settlement_type: {val}")
        raise TypeError("settlement_type must be SettlementType or str")

    instrument_snapshots: Dict[str, InstrumentSnapshot] = {}
    instrument_specs: Dict[str, InstrumentSpec] = {}
    # 规则表按首个交易日查生效规则: 优先显式 start_time, 否则已加载数据最早时间戳
    run_trading_date = _resolve_first_trading_date(
        start_time, timezone, data_map_for_indicators
    )

    for sym in symbols:
        # Priority: Pre-built Instrument > Config > Default
        if sym in prebuilt_instruments:
            prebuilt = prebuilt_instruments[sym]
            prebuilt_asset = _asset_type_to_upper_name(
                getattr(prebuilt, "asset_type", "")
            )
            raw_sellable = getattr(prebuilt, "sellable_after_days", UNSET)
            if raw_sellable is None:
                raw_sellable = UNSET
            raw_price_limit = getattr(prebuilt, "price_limit_pct", UNSET)
            if raw_price_limit is None:
                raw_price_limit = UNSET
            prebuilt_spec = resolver.resolve(
                sym,
                prebuilt_asset,
                market=getattr(prebuilt, "market", UNSET),
                board=getattr(prebuilt, "board", UNSET),
                tick_size=getattr(prebuilt, "tick_size", UNSET),
                lot_size=getattr(prebuilt, "lot_size", UNSET),
                multiplier=getattr(prebuilt, "multiplier", UNSET),
                margin_ratio=getattr(prebuilt, "margin_ratio", UNSET),
                min_quantity=getattr(prebuilt, "min_quantity", UNSET),
                quantity_step=getattr(prebuilt, "quantity_step", UNSET),
                sellable_after_days=raw_sellable,
                price_limit_pct=raw_price_limit,
                enforce_tick_size=_explicit_false_validation_switch(
                    prebuilt, "enforce_tick_size"
                ),
                enforce_lot_size=_explicit_false_validation_switch(
                    prebuilt, "enforce_lot_size"
                ),
                enforce_price_limit=_explicit_false_validation_switch(
                    prebuilt, "enforce_price_limit"
                ),
                option_margin_model=getattr(prebuilt, "option_margin_model", UNSET),
                option_type=getattr(prebuilt, "option_type", UNSET),
                strike_price=getattr(prebuilt, "strike_price", UNSET),
                expiry_date=getattr(prebuilt, "expiry_date", UNSET),
                underlying_symbol=getattr(prebuilt, "underlying_symbol", UNSET),
                implied_volatility=getattr(prebuilt, "implied_volatility", UNSET),
                reference_volatility=getattr(prebuilt, "reference_volatility", UNSET),
                settlement_type=getattr(prebuilt, "settlement_type", UNSET),
                settlement_price=getattr(prebuilt, "settlement_price", UNSET),
                trading_date=run_trading_date,
                contract_source=RuleSource.INSTRUMENT_OBJECT.value,
                explicit_sellable_source=RuleSource.INSTRUMENT_OBJECT.value,
            )
            instrument_specs[sym] = prebuilt_spec
            resolved_prebuilt = prebuilt
            if hasattr(prebuilt, "with_sellable_after_days"):
                resolved_prebuilt = prebuilt.with_sellable_after_days(
                    prebuilt_spec.trading.sellable_after_days
                )
            if hasattr(resolved_prebuilt, "with_validation_flags"):
                resolved_prebuilt = resolved_prebuilt.with_validation_flags(
                    prebuilt_spec.trading.validation.tick_size,
                    prebuilt_spec.trading.validation.lot_size,
                    prebuilt_spec.trading.validation.price_limit,
                    prebuilt_spec.identity.board,
                )
            engine.add_instrument(resolved_prebuilt)
            instrument_snapshots[sym] = instrument_snapshot_from_spec(
                prebuilt_spec,
                sell_odd_lot_exempt=_sell_odd_lot_exempt_for(market_rule_resolver, sym),
            )
            continue

        # Determine lot_size for this symbol
        current_lot_size = None
        if isinstance(lot_size, int):
            current_lot_size = lot_size
        elif isinstance(lot_size, dict):
            current_lot_size = lot_size.get(sym)
        fallback_lot_size = float(current_lot_size or 1.0)
        fallback_lot_source = (
            lot_size_default_source
            if current_lot_size is not None
            else RuleSource.FRAMEWORK_DEFAULT.value
        )

        # Check specific config
        i_conf = inst_conf_map.get(sym)
        if i_conf:
            option_overrides = _normalize_option_for_spec(
                option_type=i_conf.option_type,
                option_margin_model=i_conf.option_margin_model,
                strike_price=i_conf.strike_price,
                expiry_date=i_conf.expiry_date,
                underlying_symbol=i_conf.underlying_symbol,
                implied_volatility=i_conf.implied_volatility,
                reference_volatility=i_conf.reference_volatility,
                settlement_type=i_conf.settlement_type,
                settlement_price=i_conf.settlement_price,
            )
            spec = _resolve_config_spec(
                resolver,
                i_conf,
                default_asset_type,
                trading_date=run_trading_date,
                fallback_lot_size=fallback_lot_size,
                fallback_lot_source=fallback_lot_source,
                extra_overrides=option_overrides,
            )
            static_attrs = getattr(i_conf, "static_attrs", {})
            if static_attrs is None:
                static_attrs = {}
            if not isinstance(static_attrs, dict):
                raise TypeError(
                    "InstrumentConfig.static_attrs must be Dict[str, scalar]"
                )
        else:
            option_overrides = _normalize_option_for_spec(
                option_type=default_option_type,
                option_margin_model=default_option_margin_model,
                strike_price=default_strike_price,
                expiry_date=default_expiry_date,
                underlying_symbol=None,
                implied_volatility=default_implied_volatility,
                reference_volatility=default_reference_volatility,
                settlement_type=default_settlement_type,
                settlement_price=default_settlement_price,
            )
            futures_match = (
                futures_rules.match_template(sym) if futures_rules is not None else None
            )
            spec = resolver.resolve(
                sym,
                "FUTURES" if futures_match is not None else default_asset_type,
                tick_size=(
                    UNSET
                    if futures_match is not None and futures_match.tick_size is not None
                    else default_tick_size
                ),
                default_lot_size=fallback_lot_size,
                default_lot_source=fallback_lot_source,
                multiplier=(
                    UNSET
                    if futures_match is not None
                    and futures_match.multiplier is not None
                    else default_multiplier
                ),
                margin_ratio=(
                    UNSET
                    if futures_match is not None
                    and futures_match.margin_ratio is not None
                    else default_margin_ratio
                ),
                trading_date=run_trading_date,
                contract_source=RuleSource.FRAMEWORK_DEFAULT.value,
                **option_overrides,
            )
            static_attrs = {}
        instrument_specs[sym] = spec

        p_asset_type = _parse_asset_type(spec.identity.asset_type)
        p_multiplier = float(spec.contract.multiplier)
        p_margin = float(spec.trading.margin_ratio)
        p_tick = float(spec.contract.tick_size)
        p_lot = float(spec.contract.lot_size)
        p_min_quantity = spec.contract.min_quantity
        p_quantity_step = spec.contract.quantity_step
        p_sellable_after_days = spec.trading.sellable_after_days

        option_meta = dict(spec.contract.option or {})
        p_opt_type = _parse_option_type(option_meta.get("option_type"))
        p_option_margin_model = _parse_option_margin_model(
            option_meta.get("option_margin_model")
        )
        p_strike = option_meta.get("strike_price")
        p_expiry = _normalize_expiry_date_yyyymmdd(option_meta.get("expiry_date"))
        p_underlying = option_meta.get("underlying_symbol")
        p_implied_volatility = option_meta.get("implied_volatility")
        p_reference_volatility = option_meta.get("reference_volatility")
        p_settlement_type, p_settlement_mode = _parse_settlement_type(
            option_meta.get("settlement_type")
        )
        p_settlement_price = option_meta.get("settlement_price")

        if p_asset_type != AssetType.Futures:
            p_settlement_type = None
            p_settlement_mode = None
            # 期权的 settlement_price 表示"到期日标的结算价", 到期结算时优先使用
            if p_asset_type != AssetType.Option:
                p_settlement_price = None
        if p_asset_type != AssetType.Option:
            p_option_margin_model = None
            p_implied_volatility = None
            p_reference_volatility = None
        if (
            p_settlement_mode == "SETTLEMENT_PRICE"
            and p_settlement_price is None
            and p_asset_type == AssetType.Futures
        ):
            raise ValueError(
                "settlement_price is required for "
                f"settlement_type=settlement_price ({sym})"
            )

        # Validate types before passing to Rust
        if p_lot is not None and not isinstance(p_lot, (int, float)):
            p_lot = 1.0  # Fallback

        # Ensure lot is float for Rust binding if expected
        p_lot_f: float = float(p_lot)

        instr = Instrument(
            sym,
            p_asset_type,
            p_multiplier,
            p_margin,
            p_tick,
            p_opt_type,
            p_strike,
            p_expiry,
            p_lot_f,
            p_underlying,
            p_settlement_type,
            p_settlement_price,
            p_option_margin_model,
            p_implied_volatility,
            p_reference_volatility,
            p_sellable_after_days,
            min_quantity=p_min_quantity,
            quantity_step=p_quantity_step,
            board=spec.identity.board,
            enforce_tick_size=spec.trading.validation.tick_size,
            enforce_lot_size=spec.trading.validation.lot_size,
            enforce_price_limit=spec.trading.validation.price_limit,
        )
        engine.add_instrument(instr)
        instrument_snapshots[sym] = instrument_snapshot_from_spec(
            spec,
            static_attrs=static_attrs,
            sell_odd_lot_exempt=_sell_odd_lot_exempt_for(market_rule_resolver, sym),
        )

    _handle_price_limit_missing(
        resolved_market_rules,
        instrument_specs,
        logger,
        _symbols_with_limit_columns(
            data,
            resolved_market_rules.limit_up_key,
            resolved_market_rules.limit_down_key,
        ),
    )
    _apply_instrument_overrides(
        engine, all_strategy_instances, instrument_specs, logger
    )

    for current_strategy in all_strategy_instances:
        current_strategy._set_instrument_snapshots(instrument_snapshots)
        # 运行级市场规则与当日状态解析器(预检时按行情时间解析停牌等)
        current_strategy._market_rules_resolver = market_rule_resolver
        current_strategy._market_rules_config = resolved_market_rules

    # 被前置过滤掉的标的只发一条汇总日志, 不逐个刷屏 —— 传全市场数据只关心
    # 几个标的是本变更的主要动机场景, 逐标的告警会淹没输出。
    if filtered_out_symbols:
        logger.info(
            "已过滤 %d 个不在 symbols 中的标的: %s",
            len(filtered_out_symbols),
            ", ".join(sorted(filtered_out_symbols)),
        )

    # 运行前比对: symbols 里有没有标的实际数据集合里压根没有(能枚举的形态才行——
    # data_map_for_indicators 为空时说明走的是 DataFeed 对象输入, 它只写不读,
    # Python 无从枚举, 只能留给会话末 Strategy._check_symbol_data_coverage 兜底)。
    # 与 filtered_out_symbols(用户主动排除)、adapter 泄漏 warning(数据里有、但
    # 未被请求)是三个不相交的集合——这里是"白名单里有、但数据里没有"。
    symbol_data_missing: set[str] = set()
    # 用 `data_map_for_indicators or catalog_missing_symbols` 而非只看
    # `data_map_for_indicators`: Catalog 路径下若**全部**请求标的都读取失败,
    # `data_map_for_indicators` 会是空 dict(falsy), 导致这段整体被跳过——
    # 下面"跳过已经报过英文 warning 的标的"与"记入 _symbol_data_warned 防止
    # 会话末重复告警"两步都不会执行, 于是 catalog_missing_symbols 里的标的会在
    # 会话末被 `_check_symbol_data_coverage` 再报一次中文告警, 与运行前的英文
    # warning 重复。全空只是"部分读不到"的极限场景, 去重逻辑理应对称覆盖。
    if symbols_explicit and (data_map_for_indicators or catalog_missing_symbols):
        symbol_data_missing = set(symbols) - set(data_map_for_indicators.keys())
        # Catalog 路径逐标的读取失败已经报过一条英文 warning(:3464 附近), 不再
        # 对这些标的重复报中文告警——但仍要记入 _symbol_data_warned(见下方
        # 整体 update), 否则会话末 _check_symbol_data_coverage 会再报第二次。
        for sym in sorted(symbol_data_missing - catalog_missing_symbols):
            logger.warning(
                "标的 %s 在 symbols 中但数据里没有它: 该标的全程不会有任何行情"
                "事件。常见原因是标的代码写错、数据源未覆盖、或所选时间范围内"
                "无交易。",
                sym,
            )
        if symbol_data_missing:
            strategy_instance._symbol_data_warned = set(symbol_data_missing)
            for slot_strategy in slot_strategy_instances.values():
                slot_strategy._symbol_data_warned = set(symbol_data_missing)

    _warn_unmatched_instrument_config(config, data_map_for_indicators, logger)

    # symbols 白名单: 只在用户显式传了 symbols 时启用。
    # 不得直接用局部变量 `symbols`——它在上面的数据加载分支(DataFrame/dict/
    # adapter, :3253/:3334/:3338/:3389 附近)里会被数据里检测到的标的反向
    # 改写/追加, 一旦发生, 这里下发的就不再是用户请求的白名单而是"用户请求 ∪
    # 数据里出现过的标的"——对 Rust 层形同没有过滤, 复活了这个改动本要消灭的
    # 缺陷(未列入白名单的标的照样撮合、套用默认合约参数)。改用干净的合并结果:
    # 重新调用 _merge_symbol_whitelist_sources(与 run_from_checkpoint 的
    # 对应下发点一致, 见 :6098 附近), 从未被污染的 effective_symbols 出发合并
    # config.instruments 与各策略当前的 _subscriptions(此时 on_start 已跑完,
    # 能看到 on_start 里新增的订阅)。
    if symbols_explicit:
        engine.set_symbol_whitelist(
            _merge_symbol_whitelist_sources(
                effective_symbols,
                config,
                strategy_instance,
                *slot_strategy_instances.values(),
            )
        )

    # 多周期窗口订阅下发(无订阅时零开销)。必须在 engine.run() 之前; 放在白名单之后
    # 是为了与 run_from_checkpoint 的下发点对称。
    configure_engine_window_subscriptions(engine, all_strategy_instances, freq, logger)
    configure_engine_lifecycle_dispatch(engine, all_strategy_instances)

    # 6. 添加数据
    engine.add_data(feed)

    # 7. 运行回测
    logger.info("Running backtest via run_backtest()...")

    if effective_depth > 0:
        for current_strategy in all_strategy_instances:
            current_strategy.set_history_depth(effective_depth)

    # 7.4 用日线给日线、周线、月线窗口预热。排在基础周期指标引导(7.5)之前:
    # 引导之后, 早于 start_time 的 bar 不再推进增量指标。
    if window_preload is not None:
        apply_window_preload(
            engine,
            all_strategy_instances,
            window_preload,
            allowed_symbols=(
                set(effective_symbols)
                if symbols_explicit and effective_symbols
                else None
            ),
            tz=timezone,
            history_depth=max(int(effective_depth), int(history_depth)),
            logger=logger,
            symbols=(
                sorted(effective_symbols)
                if symbols_explicit
                else sorted(data_map_for_indicators)
            ),
        )

    # 7.5 Prepare Indicators (Precompute mode only)
    if data_map_for_indicators:
        for current_strategy in all_strategy_instances:
            if _should_prepare_precomputed_indicators(current_strategy) and hasattr(
                current_strategy, "_prepare_indicators"
            ):
                current_strategy._prepare_indicators(data_map_for_indicators)
            if hasattr(current_strategy, "_bootstrap_incremental_indicators"):
                current_strategy._bootstrap_incremental_indicators(
                    data_map_for_indicators
                )

    # 下单前检查: 紧贴开跑才写到各策略实例上(不传为空元组; 在 context 注入之后,
    # context 里的键换不掉它), 运行结束(含异常退出)即复位, 不留在实例上。
    for current_strategy in all_strategy_instances:
        current_strategy._framework_pre_trade_checks = checked_pre_trade_checks
    engine_summary: str = ""
    try:
        engine_summary = str(engine.run(strategy_instance, show_progress))
    except Exception as e:
        logger.error(
            "Backtest failed: %s",
            e,
            extra=_build_backtest_log_extra(
                phase="backtest",
                strategy_id=effective_strategy_id,
                slot=effective_strategy_id,
            ),
        )
        raise e
    finally:
        if stream_on_event is not None and hasattr(engine, "clear_stream_callback"):
            try:
                cast(Any, engine).clear_stream_callback()
            except Exception as e:
                logger.debug(f"Failed to clear stream callback: {e}")
        # 下单前检查在 on_stop 之后才复位(on_stop 里下的单仍经过检查); on_stop 抛出
        # 框架配置错误时同样复位。
        try:
            if hasattr(strategy_instance, "_on_stop_internal"):
                try:
                    strategy_instance._on_stop_internal()
                except StrategyConfigurationError:
                    # 框架配置校验失败必须让调用方看到: 吞掉它会让用户拿到静默失效的
                    # 结果(例如 H/L 指标全程未更新、ATR 恒为 0)。用户 on_stop 的 bug
                    # 仍按下面的分支容忍。
                    raise
                except Exception as e:
                    logger.error(
                        "Error in on_stop: %s",
                        e,
                        extra=_build_backtest_log_extra(
                            phase="strategy",
                            strategy=strategy_instance,
                        ),
                    )
            elif hasattr(strategy_instance, "on_stop"):
                try:
                    strategy_instance.on_stop()
                except Exception as e:
                    logger.error(
                        "Error in on_stop: %s",
                        e,
                        extra=_build_backtest_log_extra(
                            phase="strategy",
                            strategy=strategy_instance,
                        ),
                    )
            for slot_strategy in slot_strategy_instances.values():
                if hasattr(slot_strategy, "_on_stop_internal"):
                    try:
                        slot_strategy._on_stop_internal()
                    except StrategyConfigurationError:
                        # 框架配置校验失败必须让调用方看到, 理由同主策略分支。
                        raise
                    except Exception as e:
                        logger.error(
                            "Error in slot on_stop: %s",
                            e,
                            extra=_build_backtest_log_extra(
                                phase="strategy",
                                strategy=slot_strategy,
                            ),
                        )
                elif hasattr(slot_strategy, "on_stop"):
                    try:
                        slot_strategy.on_stop()
                    except Exception as e:
                        logger.error(
                            "Error in slot on_stop: %s",
                            e,
                            extra=_build_backtest_log_extra(
                                phase="strategy",
                                strategy=slot_strategy,
                            ),
                        )
        finally:
            _clear_pre_trade_checks(all_strategy_instances)

    if not simulate_ticks:
        _warn_on_tick_never_fired(all_strategy_instances, logger)
    elif not any(s._framework_tick_seen for s in all_strategy_instances):
        logger.warning(
            "simulate_ticks=True, 但整场回测没有生成任何模拟 tick, on_tick 没有执行。"
            "只有连续竞价时段、成交量大于 0 的 K 线才生成; K 线没有区间起点时按时间戳"
            "前 1ns 判断时段, 落在集合竞价等非连续竞价时段的不生成。"
            "请传 freq=(如 freq='1min'、'1d')声明 K 线周期"
        )

    result = BacktestResult(
        engine.get_results(),
        timezone=timezone,
        initial_cash=initial_cash,
        strategy=strategy_instance,
        engine=engine,
        indicator_outputs=indicator_recorder.build_payload(),
        user_messages=prepared_stream_runtime.user_message_records,
    )
    _attach_result_runtime_metadata(
        result=result,
        engine_summary=engine_summary,
        event_stats_snapshot=event_stats_snapshot,
        owner_strategy_id=effective_strategy_id,
        resolved_policy=resolved_policy,
    )
    # 挂载已解析运行时配置，作为快照持久化的单一来源 (issue #282)
    result.resolved_config = _build_resolved_backtest_config(
        slippage_policy=normalized_global_slippage,
        volume_limit_pct=volume_limit_pct,
        commission_policy=commission_policy,
        stamp_tax_rate=stamp_tax_rate,
        stamp_tax_schedule=resolved_stamp_tax_schedule,
        market_rules=resolved_market_rules,
        broker_profile=profile,
        zero_volume_orders=zero_volume_orders,
        transfer_fee_rate=transfer_fee_rate,
        min_commission=min_commission,
        default_sellable_after_days=default_override,
        timezone=timezone,
        history_depth=history_depth,
        resolved_policy=resolved_policy,
        risk_config=current_risk_config,
        instrument_rules={
            "default_sellable_after_days": default_override,
            "default_source": default_days_source,
            "instruments": {
                sym: spec.to_dict() for sym, spec in instrument_specs.items()
            },
        },
    )
    analyzer_outputs: Dict[str, Dict[str, Any]] = {}
    if analyzer_manager.plugins:
        analyzer_outputs = analyzer_manager.on_finish(
            {
                "engine": engine,
                "strategy": strategy_instance,
                "strategies": list(all_strategy_instances),
                "slot_strategy_map": {
                    effective_strategy_id: strategy_instance,
                    **slot_strategy_instances,
                },
                "result": result,
            }
        )
    result.analyzer_outputs = analyzer_outputs
    return result


def run_from_checkpoint(
    checkpoint_path: str,
    data: Optional[BacktestDataInput] = None,
    show_progress: bool = True,
    symbols: Optional[Union[str, List[str], Tuple[str, ...], set[str]]] = None,
    commission_policy: Optional[CommissionPolicy] = None,
    strategy_runtime_config: Optional[
        Union[StrategyRuntimeConfig, Dict[str, Any]]
    ] = None,
    runtime_config_override: bool = True,
    strategy_id: Optional[str] = None,
    strategies_by_slot: Optional[
        Dict[str, Union[Type[Strategy], Strategy, Callable[[Any, Bar], None]]]
    ] = None,
    strategy_max_order_value: Optional[Dict[str, float]] = None,
    strategy_max_order_size: Optional[Dict[str, float]] = None,
    strategy_max_position_size: Optional[Dict[str, float]] = None,
    strategy_max_daily_loss: Optional[Dict[str, float]] = None,
    strategy_max_drawdown: Optional[Dict[str, float]] = None,
    strategy_reduce_only_after_risk: Optional[Dict[str, bool]] = None,
    strategy_risk_cooldown_bars: Optional[Dict[str, int]] = None,
    strategy_priority: Optional[Dict[str, int]] = None,
    strategy_risk_budget: Optional[Dict[str, float]] = None,
    strategy_fill_policy: Optional[Dict[str, FillMode]] = None,
    strategy_slippage: Optional[Dict[str, SlippageInput]] = None,
    strategy_commission: Optional[Dict[str, CommissionPolicy]] = None,
    portfolio_risk_budget: Optional[float] = None,
    risk_budget_mode: str = "order_notional",
    risk_budget_reset_daily: bool = False,
    on_event: Optional[Callable[[BacktestStreamEvent], None]] = None,
    indicator_recorder: Optional[IndicatorSink] = None,
    config: Optional[BacktestConfig] = None,
    market_rules: Optional[MarketRulesConfig] = None,
    broker_profile: Optional[Union[str, BrokerProfile]] = None,
    sessions: Optional[SessionsArg] = None,
    trading_calendar: Optional[Iterable[Any]] = None,
    run_info: Optional[Mapping[str, Any]] = None,
    pre_trade_checks: Optional[Sequence[PreTradeCheck]] = None,
    stop_flag: Optional[StopFlag] = None,
    **kwargs: Any,
) -> BacktestResult:
    """
    从检查点续跑回测 (Resume Backtest from Checkpoint).

    注意：当前 run_from_checkpoint 的策略实例来自 checkpoint 恢复，
    不会通过 strategy_source / strategy_loader 重新加载策略类。
    如需替换策略实现，请优先使用 run_backtest 或在恢复后通过
    strategies_by_slot 覆盖 slot 策略。

    故障速查可参考 docs/zh/advanced/runtime_config.md，
    英文文档参考 docs/en/advanced/runtime_config.md

    :param sessions: 同 :func:`run_backtest` 的 ``sessions``；不传时沿用存档里的
        配置，传入且与存档不一致时以传入为准并告警
    :param trading_calendar: 同 :func:`run_backtest` 的 ``trading_calendar``；
        不传时沿用存档，规则同 ``sessions``
    :param run_info: 同 :func:`run_backtest` 的 ``run_info``。存档里不保存它，续跑
        以本次传入的为准，不传则策略读到空映射（不沿用存档前那次运行的值）
    :param kwargs: 其他引擎配置参数 (如 commission_rate, stamp_tax_rate,
        default_sellable_after_days)。
        ``timezone`` 与 ``risk_config`` 不传时沿用存档（需存档时传了
        ``config=result``），传入且与存档不一致时以传入为准并告警。``risk_config``
        传 ``RiskConfig`` 对象时整体替换存档，传 dict 时按键叠加在存档上。返回结果的
        ``resolved_config`` 为本段实际生效的配置，可再存档后链式续跑。
        ``default_sellable_after_days`` 不传时沿用存档的已解析配置；存档未带配置时，
        按资产类别/市场默认，快照中有 T+1 冻结持仓时视为 T+1。已冻结的持仓无论本段
        默认值如何都在日终解冻。
        不接受 ``simulate_ticks``：模拟 tick 不支持存档续跑，传入（无论真假）
        或存档来自 ``simulate_ticks=True`` 的回测时报 ``ValueError``
    :param pre_trade_checks: 下单前检查，与 ``run_backtest`` 同义。存档里不保存：
        续跑时需重新传入，不传则续跑段没有检查
    :param market_rules: 运行级市场规则配置 ``MarketRulesConfig``；不传时沿用
        ``config.market_rules``，其次存档里的已解析配置
    :param broker_profile: 券商成本模板（内置名称或 ``BrokerProfile``）；不传时沿用
        ``config.broker_profile``，其次存档里的已解析模板
    :param stop_flag: 可编程停止标志，与 ``run_backtest`` 同义
    """
    import os

    from ..checkpoint import _ensure_supported_schema, load_checkpoint

    if "simulate_ticks" in kwargs:
        raise ValueError(
            "run_from_checkpoint 不接受 simulate_ticks: 模拟 tick 不支持存档续跑"
            "(只用于 run_backtest)"
        )
    _reject_removed_run_args(kwargs, "run_from_checkpoint")
    frozen_run_info = freeze_run_info(run_info)
    checked_pre_trade_checks = validate_pre_trade_checks(pre_trade_checks)

    logger = get_logger("backtest")
    if not has_configured_handler(logger.name, namespace_only=True):
        register_logger(console=True, level="INFO")
        logger = get_logger("backtest")
    strategy_config = config.strategy_config if config is not None else None
    (
        strategy_id,
        strategies_by_slot,
        strategy_max_order_value,
        strategy_max_order_size,
        strategy_max_position_size,
        strategy_max_daily_loss,
        strategy_max_drawdown,
        strategy_reduce_only_after_risk,
        strategy_risk_cooldown_bars,
        strategy_priority,
        strategy_risk_budget,
        strategy_fill_policy,
        strategy_slippage,
        strategy_commission,
        portfolio_risk_budget,
        strategy_runtime_config,
        _ignored_strategy_source,
        _ignored_strategy_loader,
        _ignored_strategy_loader_options,
    ) = _apply_strategy_config_overrides(
        strategy_config=strategy_config,
        strategy_id=strategy_id,
        strategies_by_slot=strategies_by_slot,
        strategy_max_order_value=strategy_max_order_value,
        strategy_max_order_size=strategy_max_order_size,
        strategy_max_position_size=strategy_max_position_size,
        strategy_max_daily_loss=strategy_max_daily_loss,
        strategy_max_drawdown=strategy_max_drawdown,
        strategy_reduce_only_after_risk=strategy_reduce_only_after_risk,
        strategy_risk_cooldown_bars=strategy_risk_cooldown_bars,
        strategy_priority=strategy_priority,
        strategy_risk_budget=strategy_risk_budget,
        strategy_fill_policy=strategy_fill_policy,
        strategy_slippage=strategy_slippage,
        strategy_commission=strategy_commission,
        portfolio_risk_budget=portfolio_risk_budget,
        strategy_runtime_config=strategy_runtime_config,
        strategy_source=None,
        strategy_loader=None,
        strategy_loader_options=None,
    )
    portfolio_risk_budget, risk_budget_mode = _validate_strategy_risk_inputs(
        strategies_by_slot=strategies_by_slot,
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
    )
    risk_budget_reset_daily = bool(risk_budget_reset_daily)
    indicator_stream_requested = (
        on_event is not None or kwargs.get("_stream_on_event") is not None
    )
    prepared_stream_runtime = _prepare_stream_runtime(on_event=on_event, kwargs=kwargs)
    stream_on_event = prepared_stream_runtime.stream_on_event
    indicator_stream_emitter = (
        prepared_stream_runtime.indicator_stream_emitter
        if indicator_stream_requested
        else None
    )
    event_stats_snapshot = prepared_stream_runtime.event_stats_snapshot
    stream_progress_interval = prepared_stream_runtime.stream_progress_interval
    stream_equity_interval = prepared_stream_runtime.stream_equity_interval
    stream_batch_size = prepared_stream_runtime.stream_batch_size
    stream_max_buffer = prepared_stream_runtime.stream_max_buffer
    stream_error_mode = prepared_stream_runtime.stream_error_mode
    stream_mode = prepared_stream_runtime.stream_mode
    legacy_mode_override = "execution_mode" in kwargs
    legacy_timer_override = "timer_execution_policy" in kwargs
    has_fill_policy_override = "fill_policy" in kwargs
    if "t_plus_one" in kwargs:
        raise TypeError(
            "run_from_checkpoint() 已移除 t_plus_one；请改用 "
            "default_sellable_after_days=0/1，或在 InstrumentConfig 上设置 "
            "sellable_after_days"
        )
    _raise_if_legacy_execution_policy_used(
        legacy_mode_used=legacy_mode_override,
        legacy_timer_used=legacy_timer_override,
        api_name="run_from_checkpoint",
    )
    fill_policy_override = cast(Optional[FillPolicy], kwargs.pop("fill_policy", None))
    # 显式 fill_policy 覆盖与 run_backtest 对称：接 FillMode、拒 dict（硬切断）。
    # 注意：这里只处理"用户显式入参"，不影响下方 restored_backtest_config 快照分支
    # ——那是 checkpoint 文件里的内部序列化 dict，不是公共 API 输入，须原样透传。
    if fill_policy_override is not None:
        if isinstance(fill_policy_override, FillMode):
            _pb, _bo, _tp = fill_policy_override._to_core()
            fill_policy_override = {
                "price_basis": _pb,
                "bar_offset": _bo,
                "temporal": _tp,
            }
        elif isinstance(fill_policy_override, dict):
            raise TypeError(_LEGACY_FILL_POLICY_DICT_MSG)
    timezone_name = str(kwargs.get("timezone") or "Asia/Shanghai")
    # 交易时段表与交易日历(同 run_backtest): 构造解析器即完成参数校验
    calendar_days = _normalize_trading_calendar(trading_calendar)
    session_map = normalize_sessions(sessions)
    session_resolver = SessionResolver(
        sessions=session_map, trading_calendar=calendar_days, timezone=timezone_name
    )
    session_prebuilt: Dict[str, Any] = {}
    raw_session_instruments = kwargs.get("instruments")
    if isinstance(raw_session_instruments, list):
        session_prebuilt = {item.symbol: item for item in raw_session_instruments}
    elif isinstance(raw_session_instruments, dict):
        session_prebuilt = dict(raw_session_instruments)
    session_conf_map: Dict[str, Any] = {}
    if config and config.instruments_config:
        if isinstance(config.instruments_config, list):
            for conf_item in config.instruments_config:
                session_conf_map.setdefault(conf_item.symbol, conf_item)
        elif isinstance(config.instruments_config, dict):
            for key, value in config.instruments_config.items():
                session_conf_map.setdefault(key, value)
    session_asset_type_of = _build_session_asset_type_of(
        session_prebuilt,
        session_conf_map,
        kwargs.get("asset_type", AssetType.Stock),
        [],
    )
    session_underlying_of = _build_session_underlying_of(
        session_prebuilt, session_conf_map
    )
    raw_symbols_arg = symbols
    symbols, effective_symbols, symbols_explicit = _resolve_effective_symbols(
        symbols=symbols,
        kwargs=kwargs,
        api_name="run_from_checkpoint",
    )

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # 先载入存档、后接数据源: 只有日期数据的改写要用存档里已有的合约算会话级收盘
    logger.info(f"Resuming from checkpoint: {checkpoint_path}")
    engine, strategy_instance = load_checkpoint(checkpoint_path, None)
    # 可编程停止, 与 run_backtest 同一口径(任意线程置位, 时间片之间收尾)
    if stop_flag is not None:
        engine.set_stop_flag(stop_flag)
    _reject_simulated_tick_checkpoint(strategy_instance)
    # 快照持久化的运行时配置 (issue #282)；旧快照为 None，走逐项推导降级路径
    restored_backtest_config = getattr(
        strategy_instance, "_warm_start_backtest_config", None
    )
    if not isinstance(restored_backtest_config, dict):
        restored_backtest_config = {}
    _ensure_supported_schema(
        getattr(strategy_instance, "_warm_start_checkpoint_schema", None)
    )
    # 运行级策略优先级: 显式参数 > config > 存档 > 默认；状态提供者不可序列化，
    # 存档中恢复的 rule_tables 以 from_policy_dict 重建。
    restored_market_rules_payload = restored_backtest_config.get("market_rules")
    if market_rules is not None:
        resume_market_rules = _resolve_market_rules_arg(market_rules, None)
    elif config is not None and config.market_rules is not None:
        resume_market_rules = _resolve_market_rules_arg(None, config)
    elif isinstance(restored_market_rules_payload, Mapping):
        resume_market_rules = MarketRulesConfig.from_policy_dict(
            restored_market_rules_payload
        )
    else:
        resume_market_rules = MarketRulesConfig()
    resume_market_rule_resolver = MarketRulesResolver(resume_market_rules)
    resume_futures_rules = find_rule_table(resume_market_rules, CNFuturesRules)
    resume_options_rules = find_rule_table(resume_market_rules, CNOptionsRules)
    restored_broker_profile_payload = restored_backtest_config.get("broker_profile")
    profile_explicit = broker_profile is not None or (
        config is not None and config.broker_profile is not None
    )
    if broker_profile is not None:
        resume_broker_profile = _resolve_broker_profile(broker_profile)
    elif config is not None and config.broker_profile is not None:
        resume_broker_profile = _resolve_broker_profile(config.broker_profile)
    elif isinstance(restored_broker_profile_payload, Mapping):
        resume_broker_profile = _resolve_broker_profile(
            BrokerProfile.from_dict(restored_broker_profile_payload)
        )
    else:
        resume_broker_profile = None
    restored_spec_map: Dict[str, InstrumentSpec] = {}
    raw_restored_specs = restored_backtest_config.get("instrument_specs")
    if isinstance(raw_restored_specs, Mapping):
        for sym, payload in raw_restored_specs.items():
            if isinstance(payload, Mapping):
                try:
                    restored_spec_map[str(sym)] = InstrumentSpec.from_dict(payload)
                except (KeyError, TypeError, ValueError):
                    continue
    if not restored_spec_map:
        raw_restored_rules = restored_backtest_config.get("instrument_rules")
        if isinstance(raw_restored_rules, Mapping) and isinstance(
            raw_restored_rules.get("instruments"), Mapping
        ):
            for sym, payload in raw_restored_rules["instruments"].items():
                if isinstance(payload, Mapping):
                    try:
                        restored_spec_map[str(sym)] = InstrumentSpec.from_dict(payload)
                    except (KeyError, TypeError, ValueError):
                        continue
    # 时区先于时段解析、日期数据改写与数据加载确定：未传沿用存档（引擎状态不含时区）
    timezone_name = _resolve_resume_timezone(
        kwargs.get("timezone"), restored_backtest_config, logger
    )
    if hasattr(engine, "set_timezone_name"):
        cast(Any, engine).set_timezone_name(timezone_name)
    session_map, calendar_days = _merge_saved_session_config(
        engine, session_map, calendar_days, logger
    )
    session_resolver = SessionResolver(
        sessions=session_map, trading_calendar=calendar_days, timezone=timezone_name
    )
    date_only_rewriter = _DateOnlyRewriter(session_resolver, timezone_name, logger)
    daily_inferrer = _StampedDailyInferrer(
        session_resolver, timezone_name, session_asset_type_of, logger
    )
    # 存档里的 self.freq 即 bar 周期(续跑不支持 tick 输入); 解析不了按未声明处理。
    # 日历周期的“上一根”只从本次传入的数据里取: 存档不记各品种最后一根的时间戳,
    # 续接数据没有带上存档前那一根时, 该品种第一根退回名义长度。
    try:
        bar_period = _parse_bar_period(
            getattr(strategy_instance, "_framework_freq", None)
        )
    except ValueError:
        bar_period = None
    saved_session_asset_types = _saved_session_asset_types(strategy_instance)
    saved_session_underlyings = _saved_session_underlyings(strategy_instance)
    resume_extra_symbols = [
        *session_prebuilt,
        *session_conf_map,
        *(config.instruments if config and config.instruments else []),
    ]

    def activate_resume_symbols(data_symbols: Iterable[str]) -> None:
        # 与续跑登记的合约一致: 存档已有合约 + 本次数据与配置里的标的
        fresh = [*(str(s) for s in data_symbols), *resume_extra_symbols]
        fresh_set = set(fresh)
        date_only_rewriter.activate(
            [*saved_session_asset_types, *fresh],
            session_asset_type_of,
            {k: v for k, v in saved_session_asset_types.items() if k not in fresh_set},
            underlying_of=session_underlying_of,
            known_underlyings={
                k: v for k, v in saved_session_underlyings.items() if k not in fresh_set
            },
        )

    # 1. 准备数据源
    feed = None
    data_map_for_indicators: Dict[str, pd.DataFrame] = {}
    # 与 run_backtest 对称(见该函数 :3150 附近同名注释): 记录被 symbols 白名单
    # 挡在 Python 前置过滤之外的标的, 供下面(:6132 附近)补发与 run_backtest
    # 一致的汇总 INFO 日志——两条入口的可观测性不应该有差异。
    filtered_out_symbols: set[str] = set()

    # polars / pyarrow 输入统一转 pandas, 复用既有数据路径(issue #298)
    data = coerce_to_pandas(data)
    # 行情缺涨跌停列时先按续跑规则推导并补齐(与 run_backtest 同一口径):
    # 显式 InstrumentConfig 优先, 其次是存档 InstrumentSpec 的静态比例(优先于
    # 规则表, 但低于当日 TradeState), 最后才查规则表; 须在数据装入 DataFeed
    # 之前改写 DataFrame/dict。
    if resume_market_rules.enforce_price_limit:
        resume_static_by_symbol: Dict[str, Optional[float]] = {}
        resume_pct_by_symbol, resume_board_by_symbol = (
            _explicit_price_limit_maps_from_config(config)
        )
        config_switch_symbols = _explicit_validation_switch_symbols_from_config(config)
        for sym, cp_spec in restored_spec_map.items():
            if sym not in resume_pct_by_symbol and sym not in config_switch_symbols:
                if (
                    cp_spec.sources.get("enforce_price_limit")
                    in _EXPLICIT_OR_CHECKPOINT_SOURCES
                    and cp_spec.explicit_switches.get("price_limit") is False
                ):
                    # 存档里显式关闭涨跌停: 0 抑制规则表推导与后续缺列告警/报错
                    resume_pct_by_symbol[sym] = 0.0
                else:
                    pct = cp_spec.trading.price_limit_pct
                    # None 表示存档无静态规则: 用 0.0 抑制规则表查表, 当日状态仍可覆盖
                    resume_static_by_symbol[sym] = pct if pct is not None else 0.0
            if cp_spec.identity.board and sym not in resume_board_by_symbol:
                resume_board_by_symbol[sym] = cp_spec.identity.board
        derive_items: List[Any] = []
        if config is not None and config.instruments_config:
            raw_derive = config.instruments_config
            derive_items = (
                list(raw_derive.values())
                if isinstance(raw_derive, dict)
                else list(raw_derive)
            )
        derive_symbols = {str(getattr(item, "symbol", "")) for item in derive_items}
        for sym, cp_spec in restored_spec_map.items():
            if sym in derive_symbols:
                continue
            derive_items.append(
                SimpleNamespace(
                    symbol=sym,
                    tick_size=cp_spec.contract.tick_size,
                    asset_type=cp_spec.identity.asset_type,
                )
            )
        derive_config: Any = SimpleNamespace(
            instruments_config=derive_items,
            timezone=timezone_name,
        )
        data = _maybe_derive_price_limit_columns(
            data,
            resume_market_rule_resolver,
            resume_market_rules,
            raw_symbols_arg,
            derive_config,
            static_price_limit_by_symbol=resume_static_by_symbol,
            explicit_price_limit_by_symbol=resume_pct_by_symbol,
            price_limit_table=resume_market_rules.price_limit_table,
            board_by_symbol=resume_board_by_symbol,
        )

    if isinstance(data, DataFeed):
        feed = data
        _ensure_feed_sorted(feed, logger)
        _fill_feed_interval_starts(feed, daily_inferrer, activate_resume_symbols)
    elif _is_data_feed_adapter(data):
        feed = DataFeed()
        adapter_data_map, leaked_adapter_symbols = _load_data_map_from_adapter(
            adapter=data,
            symbols=list(effective_symbols),
            start_time=kwargs.get("start_time"),
            end_time=kwargs.get("end_time"),
            timezone=timezone_name,
        )
        if leaked_adapter_symbols:
            logger.warning(
                "DataFeedAdapter 返回了 %d 个未请求的标的, 已丢弃: %s",
                len(leaked_adapter_symbols),
                ", ".join(sorted(leaked_adapter_symbols)),
            )
        loaded_count = 0
        activate_resume_symbols(
            sym for sym, df in adapter_data_map.items() if not df.empty
        )
        for sym, df in adapter_data_map.items():
            if not df.empty:
                df_prep, date_only = _rewrite_date_only_frame(
                    to_indicator_frame(df, tz=date_only_rewriter.timezone),
                    date_only_rewriter,
                )
                data_map_for_indicators[sym] = df_prep
                arrays = dataframe_to_arrays(
                    df_prep, symbol=sym, tz=date_only_rewriter.timezone
                )
                interval_starts = _arrays_interval_starts(
                    arrays,
                    date_only=date_only,
                    period=bar_period,
                    fixer=daily_inferrer,
                )
                feed.add_arrays(
                    *arrays,  # type: ignore[arg-type]
                    interval_starts=interval_starts,
                )
                loaded_count += 1
        if loaded_count > 0:
            feed.sort()
    elif data is not None:
        # Convert DataFrame/List to DataFeed
        feed = DataFeed()
        symbols = list(effective_symbols)

        data_map = {}
        # Copied logic from run_backtest for data loading
        if isinstance(data, pd.DataFrame):
            df_input = data
            if not isinstance(df_input.index, pd.DatetimeIndex):
                found_date = False
                for col in ["date", "timestamp", "datetime", "Date", "Timestamp"]:
                    if col in df_input.columns:
                        df_input = df_input.set_index(col)
                        found_date = True
                        break

                if not found_date:
                    try:
                        df_input.index = pd.to_datetime(df_input.index)
                    except Exception:
                        pass

            # 非 DatetimeIndex 索引统一转 datetime(兼容 pandas 2.x str dtype)
            if not isinstance(df_input.index, pd.DatetimeIndex):
                try:
                    df_input.index = pd.to_datetime(df_input.index)
                except Exception:
                    pass

            if isinstance(df_input.index, pd.DatetimeIndex):
                df_input = _filter_datetime_index_frame_by_runtime_window(
                    df_input,
                    kwargs.get("start_time"),
                    kwargs.get("end_time"),
                    timezone_name,
                )

            df_prepared = to_indicator_frame(df_input, tz=date_only_rewriter.timezone)
            if "symbol" in df_prepared.columns:
                df_prepared = df_prepared.copy()
                df_prepared["symbol"] = df_prepared["symbol"].astype(str)
                filter_symbols = bool(symbols and "BENCHMARK" not in symbols)
                if filter_symbols:
                    # 与 run_backtest 同一手法(:3320 附近): isin 是整体布尔索引,
                    # 拿不到"被剔除了哪些", 只能靠过滤前后的 symbol 集合求差集。
                    pre_filter_symbols = set(df_prepared["symbol"].unique())
                    df_prepared = df_prepared[df_prepared["symbol"].isin(symbols)]
                    filtered_out_symbols.update(pre_filter_symbols.difference(symbols))
                if not df_prepared.empty:
                    grouped = df_prepared.groupby("symbol", sort=False)
                    data_map = {
                        str(grouped_symbol): grouped_df.copy()
                        for grouped_symbol, grouped_df in grouped
                    }
            elif len(symbols) == 1:
                data_map = {symbols[0]: df_prepared}
            else:
                raise ValueError(
                    "Multi-symbol DataFrame input must contain a 'symbol' column"
                )
        elif isinstance(data, list) and data and isinstance(data[0], Bar):
            # Convert List[Bar] to DataFrame for indicators
            # We assume all bars are for the same symbol (or single symbol context)
            activate_resume_symbols(
                str(bar.symbol)
                for bar in data  # type: ignore[union-attr]
            )
            resume_bars: List[Any] = _rewrite_date_only_bars(
                data,  # type: ignore[arg-type]
                date_only_rewriter,
                bar_period,
                daily_inferrer,
            )
            feed.add_bars(resume_bars)

            # Construct DataFrame for indicator calculation
            # Group by symbol just in case
            # (BacktestDataInput 因 Task 4 加宽含 Tick, 但本分支的
            # isinstance(data[0], Bar) 运行时守卫未变——run_from_checkpoint 的
            # tick 支持不在本任务范围内, 这里只是 mypy 静态类型跟着别名变宽而已,
            # 无逻辑改动)
            bars_by_sym: Dict[str, List[Dict[str, Any]]] = {}
            for bar in resume_bars:
                if bar.symbol not in bars_by_sym:
                    bars_by_sym[bar.symbol] = []
                bars_by_sym[bar.symbol].append(
                    {
                        "timestamp": pd.Timestamp(bar.timestamp, unit="ns", tz="UTC"),
                        "open": bar.open,  # type: ignore[union-attr]
                        "high": bar.high,  # type: ignore[union-attr]
                        "low": bar.low,  # type: ignore[union-attr]
                        "close": bar.close,  # type: ignore[union-attr]
                        "volume": bar.volume,
                    }
                )

            for sym, records in bars_by_sym.items():
                df = pd.DataFrame(records)
                if not df.empty:
                    df = df.set_index("timestamp")
                    df = df.sort_index()
                    data_map_for_indicators[sym] = df

        elif isinstance(data, dict):
            # 与 run_backtest 的 dict 分支对称(:3351 附近): 显式传了 symbols 时
            # 同样只放行白名单内的标的, 被挡下的记入 filtered_out_symbols 供下面
            # 的汇总 INFO 日志复用。
            filter_symbols = bool(symbols and "BENCHMARK" not in symbols)
            if filter_symbols:
                data_map = {}
                for sym, df in data.items():
                    if sym not in symbols:
                        filtered_out_symbols.add(sym)
                        continue
                    data_map[sym] = df
            else:
                data_map = data
        else:
            data_map = {}

        loaded_count = 0
        activate_resume_symbols(sym for sym, df in data_map.items() if not df.empty)
        for sym, df in data_map.items():
            if not df.empty:
                df, date_only = _rewrite_date_only_frame(
                    to_indicator_frame(df, tz=date_only_rewriter.timezone),
                    date_only_rewriter,
                )
                data_map_for_indicators[sym] = df
                arrays = dataframe_to_arrays(
                    df, symbol=sym, tz=date_only_rewriter.timezone
                )
                interval_starts = _arrays_interval_starts(
                    arrays,
                    date_only=date_only,
                    period=bar_period,
                    fixer=daily_inferrer,
                )
                feed.add_arrays(
                    *arrays,  # type: ignore[arg-type]
                    interval_starts=interval_starts,
                )
                loaded_count += 1

        if loaded_count > 0:
            feed.sort()

    if feed:
        engine.add_data(feed)
    engine.configure_sessions(session_map, calendar_days)
    restored_strategy_id = str(
        getattr(strategy_instance, "_owner_strategy_id", "") or ""
    ).strip()
    restored_engine_strategy_id = ""
    if hasattr(engine, "get_default_strategy_id"):
        restored_engine_strategy_id = str(
            cast(Any, engine).get_default_strategy_id() or ""
        ).strip()
    effective_strategy_id = (
        str(strategy_id).strip()
        if strategy_id is not None and str(strategy_id).strip()
        else restored_strategy_id or restored_engine_strategy_id or "_default"
    )
    restored_slot_ids: List[str] = []
    slot_fetcher = None
    if hasattr(engine, "get_strategy_slot_ids"):
        slot_fetcher = cast(Any, engine).get_strategy_slot_ids
    elif hasattr(engine, "get_strategy_slots"):
        slot_fetcher = cast(Any, engine).get_strategy_slots
    if slot_fetcher is not None:
        try:
            slot_ids = slot_fetcher()
            if isinstance(slot_ids, list):
                restored_slot_ids = [
                    str(slot_id).strip() for slot_id in slot_ids if str(slot_id).strip()
                ]
        except Exception:
            restored_slot_ids = []

    restored_slot_strategy_instances: Dict[str, Strategy] = {}
    raw_restored_slot_strategies = getattr(strategy_instance, "_slot_strategies", None)
    if isinstance(raw_restored_slot_strategies, dict):
        for slot_key, slot_strategy in raw_restored_slot_strategies.items():
            slot_key_str = str(slot_key).strip()
            if not slot_key_str:
                continue
            if isinstance(slot_strategy, Strategy):
                restored_slot_strategy_instances[slot_key_str] = slot_strategy

    slot_strategy_instances = dict(restored_slot_strategy_instances)
    if strategies_by_slot:
        slot_strategy_instances = {}
        for slot_key, slot_strategy_input in strategies_by_slot.items():
            slot_key_str = str(slot_key).strip()
            if not slot_key_str:
                raise ValueError("strategy slot id cannot be empty")
            slot_strategy_instances[slot_key_str] = _build_strategy_instance(
                slot_strategy_input,
                strategy_kwargs={},
                strict_strategy_params=False,
                logger=logger,
                initialize=None,
                on_start=None,
                on_resume=None,
                on_train_signal=None,
                on_stop=None,
                on_tick=None,
                on_order=None,
                on_trade=None,
                on_reject=None,
                on_before_trading=None,
                on_after_trading=None,
                on_cross_section=None,
                on_portfolio_update=None,
                on_error=None,
                on_expiry=None,
                on_pre_open=None,
                on_timer=None,
                context=None,
                run_info=frozen_run_info,
            )

    configured_slot_ids = [effective_strategy_id]
    source_slot_ids = (
        list(slot_strategy_instances.keys())
        if slot_strategy_instances
        else restored_slot_ids
    )
    for slot_key in source_slot_ids:
        if slot_key not in configured_slot_ids:
            configured_slot_ids.append(slot_key)
    normalized_strategy_fill_policy = _normalize_strategy_fill_policy_map(
        strategy_fill_policy,
        configured_slot_ids,
        logger,
    )
    normalized_strategy_slippage = _normalize_strategy_slippage_map(
        strategy_slippage,
        configured_slot_ids,
        logger,
    )
    normalized_strategy_commission = _normalize_strategy_commission_map(
        strategy_commission,
        configured_slot_ids,
    )

    setattr(strategy_instance, "_owner_strategy_id", effective_strategy_id)
    for slot_key, slot_strategy in slot_strategy_instances.items():
        setattr(slot_strategy, "_owner_strategy_id", slot_key)
    indicator_recorder = _attach_indicator_recorder(
        stream_emitter=indicator_stream_emitter,
        strategy_instance=strategy_instance,
        slot_strategy_instances=slot_strategy_instances,
        recorder=indicator_recorder,
    )
    _attach_notify_emitter(
        strategy_instance,
        slot_strategy_instances,
        prepared_stream_runtime.user_stream_emitter,
    )
    setattr(strategy_instance, "_slot_strategies", dict(slot_strategy_instances))
    setattr(strategy_instance, "_strategy_slot_ids", list(configured_slot_ids))
    # 无条件赋值(而非只在 normalized_strategy_* is not None 时才赋值): 恢复出来的
    # 策略实例的 `_strategy_fill_policy_map` / `_strategy_slippage_map` /
    # `_strategy_commission_map` 是上一段 checkpoint 存档时随对象一起被
    # save_checkpoint 整体 pickle 下来的旧值(load_checkpoint 用默认 __dict__
    # 整体恢复, 会原样带出旧 map)——本次若没显式传对应的 strategy_* 参数, 必须
    # 显式置 None 覆盖它, 否则旧 map 会继续生效, 并静默压过本次显式传的运行级
    # fill_policy/slippage/commission_rate(见 strategy_trading_api.py 里
    # _resolve_effective_order_* 的解析顺序: 策略级 map 命中就直接返回, 根本不会
    # 走到运行级默认值)。置 None 而非 {}: 与消费端 `if not policy_map: return
    # None` 的判据等价(两者都是"无覆盖"), 且 None 与该属性未被设置过时的
    # getattr 默认值一致, 不引入第三种状态。
    for current_strategy in [strategy_instance, *slot_strategy_instances.values()]:
        # 续跑不支持模拟 tick(存档来源已在载入后检查): 标记复位; "收到过 tick"
        # 每段续跑重新判断。
        setattr(current_strategy, "_framework_simulated_ticks", False)
        current_strategy._framework_tick_seen = False
        # 存档里不保存下单前检查; 本次传入的在开跑前才写上(见下)
        current_strategy._framework_pre_trade_checks = ()
        # 运行信息以本次调用为准(存档里本就没有, 见 Strategy.__getstate__)
        ensure_run_info_untampered(current_strategy)
        current_strategy._framework_run_info = frozen_run_info
        current_strategy._framework_is_live = False
        setattr(
            current_strategy,
            "_strategy_fill_policy_map",
            dict(normalized_strategy_fill_policy)
            if normalized_strategy_fill_policy is not None
            else None,
        )
        setattr(
            current_strategy,
            "_strategy_slippage_map",
            dict(normalized_strategy_slippage)
            if normalized_strategy_slippage is not None
            else None,
        )
        setattr(
            current_strategy,
            "_strategy_commission_map",
            dict(normalized_strategy_commission)
            if normalized_strategy_commission is not None
            else None,
        )

    if configured_slot_ids and hasattr(engine, "set_strategy_slots"):
        cast(Any, engine).set_strategy_slots(configured_slot_ids)
    if hasattr(engine, "set_default_strategy_id"):
        cast(Any, engine).set_default_strategy_id(effective_strategy_id)
    if hasattr(engine, "set_strategy_for_slot"):
        for slot_index, slot_id in enumerate(configured_slot_ids):
            assigned_strategy: Strategy
            if slot_id == effective_strategy_id:
                assigned_strategy = strategy_instance
            else:
                assigned_strategy = slot_strategy_instances.get(
                    slot_id, strategy_instance
                )
            cast(Any, engine).set_strategy_for_slot(slot_index, assigned_strategy)

    if "strategy_runtime_config" in kwargs:
        kwargs_runtime_config = kwargs.pop("strategy_runtime_config")
        if strategy_runtime_config is None:
            strategy_runtime_config = kwargs_runtime_config
    if strategy_runtime_config is not None and isinstance(strategy_instance, Strategy):
        apply_strategy_runtime_config(
            strategy_instance,
            strategy_runtime_config,
            runtime_config_override,
            logger,
        )
        for slot_strategy in slot_strategy_instances.values():
            apply_strategy_runtime_config(
                slot_strategy,
                strategy_runtime_config,
                runtime_config_override,
                logger,
            )
    if strategy_priority and hasattr(engine, "set_strategy_priorities"):
        normalized_strategy_priority: Dict[str, int] = {}
        for strategy_key, raw_priority in strategy_priority.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError("strategy_priority contains empty strategy id")
            normalized_strategy_priority[strategy_key_str] = int(raw_priority)
        unknown_keys = sorted(
            set(normalized_strategy_priority.keys()).difference(
                set(configured_slot_ids)
            )
        )
        if unknown_keys:
            raise ValueError(
                "strategy_priority contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_priorities(normalized_strategy_priority)
    if strategy_risk_budget and hasattr(engine, "set_strategy_risk_budget_limits"):
        normalized_strategy_risk_budget: Dict[str, float] = {}
        for strategy_key, raw_budget in strategy_risk_budget.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError("strategy_risk_budget contains empty strategy id")
            budget_value = float(raw_budget)
            if not pd.notna(budget_value) or budget_value < 0.0:
                raise ValueError(
                    f"strategy_risk_budget for {strategy_key_str} must be >= 0"
                )
            normalized_strategy_risk_budget[strategy_key_str] = budget_value
        unknown_keys = sorted(
            set(normalized_strategy_risk_budget.keys()).difference(
                set(configured_slot_ids)
            )
        )
        if unknown_keys:
            raise ValueError(
                "strategy_risk_budget contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_risk_budget_limits(
            normalized_strategy_risk_budget
        )
    if hasattr(engine, "set_portfolio_risk_budget_limit"):
        cast(Any, engine).set_portfolio_risk_budget_limit(portfolio_risk_budget)
    if hasattr(engine, "set_risk_budget_mode"):
        cast(Any, engine).set_risk_budget_mode(risk_budget_mode)
    if hasattr(engine, "set_risk_budget_reset_daily"):
        cast(Any, engine).set_risk_budget_reset_daily(risk_budget_reset_daily)
    if strategy_max_order_value and hasattr(
        engine, "set_strategy_max_order_value_limits"
    ):
        normalized_limits: Dict[str, float] = {}
        for strategy_key, raw_limit in strategy_max_order_value.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError("strategy_max_order_value contains empty strategy id")
            limit_value = float(raw_limit)
            if not pd.notna(limit_value) or limit_value < 0.0:
                raise ValueError(
                    f"strategy_max_order_value for {strategy_key_str} must be >= 0"
                )
            normalized_limits[strategy_key_str] = limit_value
        unknown_keys = sorted(
            set(normalized_limits.keys()).difference(set(configured_slot_ids))
        )
        if unknown_keys:
            raise ValueError(
                "strategy_max_order_value contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_max_order_value_limits(normalized_limits)
    if strategy_max_order_size and hasattr(
        engine, "set_strategy_max_order_size_limits"
    ):
        normalized_limits_by_size: Dict[str, float] = {}
        for strategy_key, raw_limit in strategy_max_order_size.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError("strategy_max_order_size contains empty strategy id")
            limit_value = float(raw_limit)
            if not pd.notna(limit_value) or limit_value < 0.0:
                raise ValueError(
                    f"strategy_max_order_size for {strategy_key_str} must be >= 0"
                )
            normalized_limits_by_size[strategy_key_str] = limit_value
        unknown_keys = sorted(
            set(normalized_limits_by_size.keys()).difference(set(configured_slot_ids))
        )
        if unknown_keys:
            raise ValueError(
                "strategy_max_order_size contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_max_order_size_limits(normalized_limits_by_size)
    if strategy_max_position_size and hasattr(
        engine, "set_strategy_max_position_size_limits"
    ):
        normalized_position_limits: Dict[str, float] = {}
        for strategy_key, raw_limit in strategy_max_position_size.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError(
                    "strategy_max_position_size contains empty strategy id"
                )
            limit_value = float(raw_limit)
            if not pd.notna(limit_value) or limit_value < 0.0:
                raise ValueError(
                    f"strategy_max_position_size for {strategy_key_str} must be >= 0"
                )
            normalized_position_limits[strategy_key_str] = limit_value
        unknown_keys = sorted(
            set(normalized_position_limits.keys()).difference(set(configured_slot_ids))
        )
        if unknown_keys:
            raise ValueError(
                "strategy_max_position_size contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_max_position_size_limits(
            normalized_position_limits
        )
    if strategy_max_daily_loss and hasattr(
        engine, "set_strategy_max_daily_loss_limits"
    ):
        normalized_daily_loss_limits: Dict[str, float] = {}
        for strategy_key, raw_limit in strategy_max_daily_loss.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError("strategy_max_daily_loss contains empty strategy id")
            limit_value = float(raw_limit)
            if not pd.notna(limit_value) or limit_value < 0.0:
                raise ValueError(
                    f"strategy_max_daily_loss for {strategy_key_str} must be >= 0"
                )
            normalized_daily_loss_limits[strategy_key_str] = limit_value
        unknown_keys = sorted(
            set(normalized_daily_loss_limits.keys()).difference(
                set(configured_slot_ids)
            )
        )
        if unknown_keys:
            raise ValueError(
                "strategy_max_daily_loss contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_max_daily_loss_limits(
            normalized_daily_loss_limits
        )
    if strategy_max_drawdown and hasattr(engine, "set_strategy_max_drawdown_limits"):
        normalized_drawdown_limits: Dict[str, float] = {}
        for strategy_key, raw_limit in strategy_max_drawdown.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError("strategy_max_drawdown contains empty strategy id")
            limit_value = float(raw_limit)
            if not pd.notna(limit_value) or limit_value < 0.0:
                raise ValueError(
                    f"strategy_max_drawdown for {strategy_key_str} must be >= 0"
                )
            normalized_drawdown_limits[strategy_key_str] = limit_value
        unknown_keys = sorted(
            set(normalized_drawdown_limits.keys()).difference(set(configured_slot_ids))
        )
        if unknown_keys:
            raise ValueError(
                "strategy_max_drawdown contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_max_drawdown_limits(normalized_drawdown_limits)
    if strategy_reduce_only_after_risk and hasattr(
        engine, "set_strategy_reduce_only_after_risk"
    ):
        normalized_reduce_only_flags: Dict[str, bool] = {}
        for strategy_key, raw_flag in strategy_reduce_only_after_risk.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError(
                    "strategy_reduce_only_after_risk contains empty strategy id"
                )
            normalized_reduce_only_flags[strategy_key_str] = bool(raw_flag)
        unknown_keys = sorted(
            set(normalized_reduce_only_flags.keys()).difference(
                set(configured_slot_ids)
            )
        )
        if unknown_keys:
            raise ValueError(
                "strategy_reduce_only_after_risk contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_reduce_only_after_risk(
            normalized_reduce_only_flags
        )
    if strategy_risk_cooldown_bars and hasattr(
        engine, "set_strategy_risk_cooldown_bars"
    ):
        normalized_cooldown_bars: Dict[str, int] = {}
        for strategy_key, raw_bars in strategy_risk_cooldown_bars.items():
            strategy_key_str = str(strategy_key).strip()
            if not strategy_key_str:
                raise ValueError(
                    "strategy_risk_cooldown_bars contains empty strategy id"
                )
            cooldown_bars = int(raw_bars)
            if cooldown_bars < 0:
                raise ValueError(
                    f"strategy_risk_cooldown_bars for {strategy_key_str} must be >= 0"
                )
            normalized_cooldown_bars[strategy_key_str] = cooldown_bars
        unknown_keys = sorted(
            set(normalized_cooldown_bars.keys()).difference(set(configured_slot_ids))
        )
        if unknown_keys:
            raise ValueError(
                "strategy_risk_cooldown_bars contains unknown strategy id(s): "
                + ",".join(unknown_keys)
            )
        cast(Any, engine).set_strategy_risk_cooldown_bars(normalized_cooldown_bars)

    all_strategy_instances = [strategy_instance, *slot_strategy_instances.values()]
    for current_strategy in all_strategy_instances:
        current_strategy.timezone = timezone_name
    # 风控配置：引擎状态不含风控，未传时用存档快照重建并按 run_backtest 方式应用
    resume_risk_config = _resolve_resume_risk_config(
        config,
        cast(Optional[Union[Dict[str, Any], RiskConfig]], kwargs.get("risk_config")),
        restored_backtest_config,
        logger,
        _build_backtest_log_extra(
            phase="risk",
            strategy_id=effective_strategy_id,
            slot=effective_strategy_id,
        ),
    )
    if resume_risk_config is not None:
        apply_risk_config(engine, resume_risk_config)
    snapshot_features = getattr(strategy_instance, "_warm_start_snapshot_features", {})
    if not isinstance(snapshot_features, dict):
        snapshot_features = {}
    history_buffer_snapshot_available = bool(
        snapshot_features.get("history_buffer_snapshot", False)
    )
    history_tracking_enabled = any(
        int(getattr(current_strategy, "_history_depth", 0)) > 0
        for current_strategy in all_strategy_instances
    )
    if history_tracking_enabled and not history_buffer_snapshot_available:
        warning_message = (
            "The checkpoint was created by an older AKQuant version and does not "
            "include the history buffer snapshot. Checkpoint resume can continue, but "
            "`get_history()` / `get_history_map()` may differ from a full backtest "
            "until the checkpoint is regenerated with a newer version."
        )
        warnings.warn(warning_message, RuntimeWarning, stacklevel=2)
        logger.warning(warning_message)
    for current_strategy in all_strategy_instances:
        setattr(current_strategy, "_framework_in_backtest", True)
    resume_event_index = (
        _sorted_event_index(data_map_for_indicators)
        if data_map_for_indicators
        else (_feed_event_index(feed) if feed is not None else None)
    )
    if data_map_for_indicators or resume_event_index is not None:
        (
            all_dates,
            day_cross_section_timestamps,
        ) = _build_session_trading_days(
            data_map_for_indicators,
            session_resolver,
            timezone_name,
            resume_event_index,
        )

        for current_strategy in all_strategy_instances:
            if all_dates and hasattr(current_strategy, "_trading_days"):
                current_strategy._trading_days = all_dates
            if hasattr(current_strategy, "_trading_day_cross_section_timestamps"):
                current_strategy._trading_day_cross_section_timestamps = (
                    day_cross_section_timestamps
                )
            setattr(current_strategy, "_engine", engine)

    # Capture restored cash BEFORE running (for correct initial_market_value in result)
    restored_cash = engine.portfolio.cash
    logger.info(f"Restored engine cash: {restored_cash}")

    # 2.5 重新注册标的 (Instrument)
    # 引擎快照通常不包含静态配置 (Instrument)，因此需要为热启动阶段
    # 重新注入相关 instrument。这里尽量与 run_backtest 保持相同解析规则，
    # 以保证 instruments_config / instruments / 默认参数在冷热启动下语义一致。
    broker_profile_values = _broker_profile_defaults(resume_broker_profile)
    restored_default_days: Optional[int] = None
    raw_restored_rules = restored_backtest_config.get("instrument_rules")
    if isinstance(raw_restored_rules, Mapping):
        raw_restored_default = raw_restored_rules.get("default_sellable_after_days")
        if isinstance(raw_restored_default, int) and not isinstance(
            raw_restored_default, bool
        ):
            restored_default_days = raw_restored_default

    # 默认规则优先级：显式入参 > 存档已解析配置 > 市场/资产类别默认。
    # 品种级规则优先于这里
    # (见 restored_spec_map 与 InstrumentConfig.sellable_after_days)。
    default_override: Optional[int] = None
    default_days_source = SOURCE_MARKET_DEFAULT
    if "default_sellable_after_days" in kwargs:
        default_override = validate_default_sellable_after_days(
            kwargs.get("default_sellable_after_days")
        )
        default_days_source = SOURCE_EXPLICIT_DEFAULT
    elif restored_backtest_config.get("default_sellable_after_days") is not None:
        default_override = validate_default_sellable_after_days(
            restored_backtest_config.get("default_sellable_after_days")
        )
        default_days_source = SOURCE_CHECKPOINT
    elif restored_default_days is not None:
        default_override = restored_default_days
        default_days_source = SOURCE_CHECKPOINT

    symbols_to_add: set[str] = set()
    if data_map_for_indicators:
        symbols_to_add.update(data_map_for_indicators.keys())

    # 如果 data 是 List[Bar]，也收集其中的 symbol
    if isinstance(data, list) and data and isinstance(data[0], Bar):
        for bar in data:  # 只检查前几个可能不够，但通常数据是单一标的
            symbols_to_add.add(bar.symbol)
            # 优化: 如果列表很大，只检查第一个和最后一个? 或者假设单一标的?
            # 这里简单起见，只取第一个，假设列表是针对单一或少数几个标的
            break

    try:
        if hasattr(strategy_instance, "symbol"):
            s = strategy_instance.symbol
            if s:
                symbols_to_add.add(s)
    except Exception:
        # symbol property might raise error if no current bar/tick
        pass

    if config and config.instruments:
        for config_symbol in config.instruments:
            symbols_to_add.add(config_symbol)

    inst_conf_map: Dict[str, Any] = {}
    if config and config.instruments_config:
        if isinstance(config.instruments_config, list):
            for conf_item in config.instruments_config:
                if conf_item.symbol not in inst_conf_map:
                    inst_conf_map[conf_item.symbol] = conf_item
                    symbols_to_add.add(conf_item.symbol)
        elif isinstance(config.instruments_config, dict):
            for key, value in config.instruments_config.items():
                if key not in inst_conf_map:
                    inst_conf_map[key] = value
                    symbols_to_add.add(key)

    prebuilt_instruments: Dict[str, Any] = {}
    if "instruments" in kwargs:
        raw_instruments = kwargs["instruments"]
        if isinstance(raw_instruments, list):
            for item in raw_instruments:
                prebuilt_instruments[item.symbol] = item
                symbols_to_add.add(item.symbol)
        elif isinstance(raw_instruments, dict):
            for key, value in raw_instruments.items():
                prebuilt_instruments[key] = value
                symbols_to_add.add(key)

    default_multiplier = kwargs.get("multiplier", 1.0)
    default_margin_ratio = kwargs.get("margin_ratio", 1.0)
    default_asset_type = kwargs.get("asset_type", AssetType.Stock)
    # tick_size 缺省值按 asset_type 分流(基金 0.001, 其余 0.01), 显式传入的
    # tick_size 仍优先——见 _default_tick_size_for_asset_type。
    default_tick_size = kwargs.get(
        "tick_size", _default_tick_size_for_asset_type(default_asset_type)
    )
    default_option_type = kwargs.get("option_type", None)
    default_option_margin_model = kwargs.get("option_margin_model", None)
    default_strike_price = kwargs.get("strike_price", None)
    default_expiry_date = _normalize_expiry_date_yyyymmdd(
        kwargs.get("expiry_date", None)
    )
    default_implied_volatility = kwargs.get("implied_volatility", None)
    default_reference_volatility = kwargs.get("reference_volatility", None)
    default_settlement_type = kwargs.get("settlement_type", None)
    default_settlement_price = kwargs.get("settlement_price", None)
    explicit_lot_size = kwargs.get("lot_size")
    lot_size: Any = explicit_lot_size
    if lot_size is None and broker_profile_values:
        lot_size = cast(
            Optional[Union[int, Dict[str, int]]],
            broker_profile_values.get("lot_size"),
        )
    lot_size_default_source = (
        RuleSource.EXPLICIT_DEFAULT.value
        if explicit_lot_size is not None
        else (
            RuleSource.BROKER_PROFILE.value
            if lot_size is not None
            else RuleSource.FRAMEWORK_DEFAULT.value
        )
    )

    def _parse_asset_type(val: Union[str, AssetType]) -> AssetType:
        if isinstance(val, AssetType):
            return val
        if isinstance(val, str):
            v_lower = val.strip().lower()
            if v_lower == "stock":
                return AssetType.Stock
            if v_lower in {"future", "futures"}:
                return AssetType.Futures
            if v_lower == "fund":
                return AssetType.Fund
            if v_lower == "option":
                return AssetType.Option
        raise ValueError(f"Unsupported asset_type: {val}")

    def _parse_option_type(val: Any) -> Any:
        if val is None:
            return None
        try:
            from ..akquant import OptionType  # type: ignore

            if isinstance(val, str):
                normalized = val.strip().lower()
                if normalized == "call":
                    return OptionType.Call
                if normalized == "put":
                    return OptionType.Put
                raise ValueError(f"Unsupported option_type: {val}")
            if str(val).endswith(".Call"):
                return OptionType.Call
            if str(val).endswith(".Put"):
                return OptionType.Put
        except ImportError:
            pass
        if isinstance(val, str):
            normalized = val.strip().upper()
            if normalized == "CALL":
                return "CALL"
            if normalized == "PUT":
                return "PUT"
            raise ValueError(f"Unsupported option_type: {val}")
        text = str(val)
        if text.endswith(".Call"):
            return "CALL"
        if text.endswith(".Put"):
            return "PUT"
        return val

    def _parse_option_margin_model(val: Any) -> Any:
        if val is None:
            return None
        if isinstance(val, OptionMarginModel):
            return val
        if isinstance(val, str):
            normalized = val.strip().upper()
            if normalized == "RATIO":
                return OptionMarginModel.Ratio
            if normalized == "CHINA_SINGLE_LEG":
                return OptionMarginModel.ChinaSingleLeg
            if normalized == "US_BROKER_SINGLE_LEG":
                return OptionMarginModel.USBrokerSingleLeg
            if normalized == "US_BROKER_SINGLE_LEG_VOL_ADJUSTED":
                return OptionMarginModel.USBrokerSingleLegVolAdjusted
        raise ValueError(f"Unsupported option_margin_model: {val}")

    def _parse_settlement_type(
        val: Any,
    ) -> Tuple[Any, Optional[InstrumentSettlementMode]]:
        if val is None:
            return None, None
        if isinstance(val, SettlementType):
            if val == SettlementType.Physical:
                raise ValueError("Unsupported settlement_type: Physical")
            return val, _settlement_type_to_upper_name(val)
        if isinstance(val, str):
            key = val.strip().lower()
            if key in {"cash", "cash_last_price"}:
                return SettlementType.Cash, "CASH"
            if key in {"settlement_price", "cash_settlement_price"}:
                return SettlementType.Cash, "SETTLEMENT_PRICE"
            if key in {"force_close", "forceclose"}:
                return SettlementType.ForceClose, "FORCE_CLOSE"
            raise ValueError(f"Unsupported settlement_type: {val}")
        raise TypeError("settlement_type must be SettlementType or str")

    existing_instrument_snapshots = dict(
        getattr(strategy_instance, "_instrument_snapshots", {})
    )
    warm_start_instrument_snapshots: Dict[str, InstrumentSnapshot] = {}
    instrument_specs: Dict[str, InstrumentSpec] = {}
    price_limit_table = (
        resume_market_rules.price_limit_table or CNStockPriceLimitTable()
    )
    # 续跑段的规则表查询日: 本次 start_time > 本段数据最早时间戳 > 存档交易日
    # （存档最后已结算/当前交易日）。存档交易日只是 DataFeed 无时间戳时的兜底；
    # 若它恰好落在规则生效日边界另一侧，查询结果可能与续跑首日不同。
    checkpoint_day: Optional[dt_module.date] = None
    for attr_name in ("last_settled_trading_day", "current_trading_day"):
        try:
            saved_day = getattr(engine, attr_name, None)
        except Exception:
            saved_day = None
        if isinstance(saved_day, dt_module.datetime):
            saved_day = saved_day.date()
        if isinstance(saved_day, dt_module.date):
            checkpoint_day = saved_day
            break
    run_trading_date = _resolve_first_trading_date(
        kwargs.get("start_time"),
        timezone_name,
        data_map_for_indicators,
        fallback=checkpoint_day,
    )
    # 费率/印花税/滑点/量限的解析提前到 resolver 之前: 续跑新增品种的审计
    # 成本/执行默认值必须与 2.6/2.7 下发到引擎的全局值完全一致。
    # 优先级：显式入参 > 本次显式 broker_profile > config.strategy_config >
    # checkpoint 存档 > 默认。
    resume_override_fields: set[str] = set()
    if commission_policy is not None or kwargs.get("commission_policy") is not None:
        resume_override_fields.add("commission_rate")
    if kwargs.get("commission_rate") is not None:
        resume_override_fields.add("commission_rate")
    if commission_policy is None:
        commission_policy = cast(
            Optional[CommissionPolicy], kwargs.get("commission_policy")
        )
    if commission_policy is None and not (
        profile_explicit and broker_profile_values.get("commission_rate") is not None
    ):
        restored_commission = restored_backtest_config.get("commission_policy")
        if isinstance(restored_commission, dict):
            commission_policy = cast(CommissionPolicy, dict(restored_commission))
    commission_rate_value = cast(Optional[float], kwargs.get("commission_rate"))
    raw_stamp_tax_arg = kwargs.get("stamp_tax_rate", kwargs.get("stamp_tax"))
    stamp_tax_rate_value = cast(Optional[float], raw_stamp_tax_arg)
    if stamp_tax_rate_value is None and not (
        profile_explicit and broker_profile_values.get("stamp_tax_rate") is not None
    ):
        stamp_tax_rate_value = cast(
            Optional[float], restored_backtest_config.get("stamp_tax_rate")
        )
    raw_transfer_fee_arg = kwargs.get("transfer_fee_rate", kwargs.get("transfer_fee"))
    transfer_fee_rate_value = cast(Optional[float], raw_transfer_fee_arg)
    if transfer_fee_rate_value is None and not (
        profile_explicit and broker_profile_values.get("transfer_fee_rate") is not None
    ):
        transfer_fee_rate_value = cast(
            Optional[float], restored_backtest_config.get("transfer_fee_rate")
        )
    raw_min_commission_arg = kwargs.get("min_commission")
    min_commission_value = cast(Optional[float], raw_min_commission_arg)
    if min_commission_value is None and not (
        profile_explicit and broker_profile_values.get("min_commission") is not None
    ):
        min_commission_value = cast(
            Optional[float], restored_backtest_config.get("min_commission")
        )
    (
        resolved_commission_policy,
        stamp_tax,
        transfer_fee,
        min_commission,
    ) = _resolve_stock_fee_rules(
        commission_policy=commission_policy,
        commission_rate=commission_rate_value,
        stamp_tax_rate=stamp_tax_rate_value,
        transfer_fee_rate=transfer_fee_rate_value,
        min_commission=min_commission_value,
        broker_profile_values=broker_profile_values,
        strategy_config=strategy_config,
    )
    # 印花税时间表优先级：显式入参 > 显式固定税率（不查表）> config >
    # 显式模板 > 存档 > 模板。
    resume_rate_explicit = raw_stamp_tax_arg is not None
    resume_schedule_input = kwargs.get("stamp_tax_schedule")
    if (
        resume_schedule_input is None
        and not resume_rate_explicit
        and config is not None
        and config.strategy_config is not None
    ):
        resume_schedule_input = config.strategy_config.stamp_tax_schedule
    if (
        resume_schedule_input is None
        and not resume_rate_explicit
        and not (
            profile_explicit
            and broker_profile_values.get("stamp_tax_schedule") is not None
        )
    ):
        resume_schedule_input = restored_backtest_config.get("stamp_tax_schedule")
    resolved_stamp_tax_schedule = _resolve_stamp_tax_schedule(
        resume_schedule_input,
        rate_explicit=resume_rate_explicit,
        broker_profile_values=broker_profile_values,
    )
    if resolved_stamp_tax_schedule:
        stamp_tax = resolved_stamp_tax_schedule[-1][1]
    resume_commission_rate = (
        float(resolved_commission_policy["value"])
        if resolved_commission_policy["type"] == "percent"
        else 0.0
    )
    resume_explicit_defaults: Dict[str, Any] = {}
    if commission_rate_value is not None:
        resume_explicit_defaults["commission_rate"] = float(commission_rate_value)
    if raw_min_commission_arg is not None:
        resume_explicit_defaults["min_commission"] = float(raw_min_commission_arg)
    if raw_stamp_tax_arg is not None:
        resume_explicit_defaults["stamp_tax_rate"] = float(raw_stamp_tax_arg)
    if raw_transfer_fee_arg is not None:
        resume_explicit_defaults["transfer_fee_rate"] = float(raw_transfer_fee_arg)
    if kwargs.get("stamp_tax_schedule") is not None:
        resume_explicit_defaults["stamp_tax_schedule"] = resolved_stamp_tax_schedule
    if raw_min_commission_arg is not None:
        resume_override_fields.add("min_commission")
    if raw_stamp_tax_arg is not None:
        resume_override_fields.add("stamp_tax_rate")
        # 显式固定税率不查时间表, 不能被存档时间表覆盖.
        resume_override_fields.add("stamp_tax_schedule")
    if raw_transfer_fee_arg is not None:
        resume_override_fields.add("transfer_fee_rate")
    if kwargs.get("stamp_tax_schedule") is not None:
        resume_override_fields.add("stamp_tax_schedule")
    if kwargs.get("slippage") is not None:
        resume_override_fields.add("slippage")
    if kwargs.get("volume_limit_pct") is not None:
        resume_override_fields.add("volume_limit_pct")
    if profile_explicit:
        for field_name in (
            "commission_rate",
            "min_commission",
            "stamp_tax_rate",
            "transfer_fee_rate",
            "stamp_tax_schedule",
            "slippage",
            "volume_limit_pct",
        ):
            if broker_profile_values.get(field_name) is not None:
                resume_override_fields.add(field_name)
    if strategy_config is not None:
        if getattr(strategy_config, "slippage", None) is not None:
            resume_override_fields.add("slippage")
        if getattr(strategy_config, "stamp_tax_schedule", None):
            resume_override_fields.add("stamp_tax_schedule")
        if config is not None:
            resume_override_fields.add("volume_limit_pct")

    warm_start_slippage: SlippageInput = cast(SlippageInput, kwargs.get("slippage"))
    if (
        warm_start_slippage is None
        and profile_explicit
        and broker_profile_values.get("slippage") is not None
    ):
        warm_start_slippage = cast(SlippageInput, broker_profile_values.get("slippage"))
    if warm_start_slippage is None and strategy_config is not None:
        warm_start_slippage = strategy_config.slippage
    if warm_start_slippage is None:
        warm_start_slippage = cast(
            SlippageInput, restored_backtest_config.get("slippage")
        )
    normalized_global_slippage = _normalize_slippage_policy(
        warm_start_slippage,
        logger=logger,
        scope="Global",
    )
    if kwargs.get("slippage") is not None:
        resume_explicit_defaults["slippage"] = dict(normalized_global_slippage)

    restored_snapshot_features = cast(
        Mapping[str, Any],
        getattr(strategy_instance, "_warm_start_snapshot_features", None) or {},
    )
    if (
        kwargs.get("volume_limit_pct") is None
        and profile_explicit
        and broker_profile_values.get("volume_limit_pct") is not None
    ):
        warm_start_volume_limit = float(broker_profile_values["volume_limit_pct"])
    else:
        warm_start_volume_limit = _resolve_warm_start_volume_limit(
            cast(Optional[float], kwargs.get("volume_limit_pct")),
            strategy_config,
            restored_backtest_config,
            restored_snapshot_features,
        )
    if kwargs.get("volume_limit_pct") is not None:
        resume_explicit_defaults["volume_limit_pct"] = float(kwargs["volume_limit_pct"])

    resume_resolver = InstrumentRuleResolver(
        market_rules=resume_market_rules,
        broker_profile=resume_broker_profile,
        price_limit_table=price_limit_table,
        default_sellable_after_days=default_override,
        timezone=timezone_name,
        defaults=_resolver_defaults(
            commission_rate=resume_commission_rate,
            min_commission=min_commission,
            stamp_tax_rate=stamp_tax,
            transfer_fee_rate=transfer_fee,
            stamp_tax_schedule=resolved_stamp_tax_schedule,
            normalized_global_slippage=normalized_global_slippage,
            volume_limit_pct=warm_start_volume_limit,
            round_fill_price=bool(getattr(strategy_config, "round_fill_price", True)),
            explicit_defaults=resume_explicit_defaults,
        ),
    )
    for sym in sorted(symbols_to_add):
        if sym in prebuilt_instruments:
            prebuilt = prebuilt_instruments[sym]
            prebuilt_asset = _asset_type_to_upper_name(
                getattr(prebuilt, "asset_type", "")
            )
            raw_sellable = getattr(prebuilt, "sellable_after_days", UNSET)
            if raw_sellable is None:
                raw_sellable = UNSET
            raw_price_limit = getattr(prebuilt, "price_limit_pct", UNSET)
            if raw_price_limit is None:
                raw_price_limit = UNSET
            prebuilt_spec = resume_resolver.resolve(
                sym,
                prebuilt_asset,
                market=getattr(prebuilt, "market", UNSET),
                board=getattr(prebuilt, "board", UNSET),
                tick_size=getattr(prebuilt, "tick_size", UNSET),
                lot_size=getattr(prebuilt, "lot_size", UNSET),
                multiplier=getattr(prebuilt, "multiplier", UNSET),
                margin_ratio=getattr(prebuilt, "margin_ratio", UNSET),
                min_quantity=getattr(prebuilt, "min_quantity", UNSET),
                quantity_step=getattr(prebuilt, "quantity_step", UNSET),
                sellable_after_days=raw_sellable,
                price_limit_pct=raw_price_limit,
                enforce_tick_size=_explicit_false_validation_switch(
                    prebuilt, "enforce_tick_size"
                ),
                enforce_lot_size=_explicit_false_validation_switch(
                    prebuilt, "enforce_lot_size"
                ),
                enforce_price_limit=_explicit_false_validation_switch(
                    prebuilt, "enforce_price_limit"
                ),
                option_margin_model=getattr(prebuilt, "option_margin_model", UNSET),
                option_type=getattr(prebuilt, "option_type", UNSET),
                strike_price=getattr(prebuilt, "strike_price", UNSET),
                expiry_date=getattr(prebuilt, "expiry_date", UNSET),
                underlying_symbol=getattr(prebuilt, "underlying_symbol", UNSET),
                implied_volatility=getattr(prebuilt, "implied_volatility", UNSET),
                reference_volatility=getattr(prebuilt, "reference_volatility", UNSET),
                settlement_type=getattr(prebuilt, "settlement_type", UNSET),
                settlement_price=getattr(prebuilt, "settlement_price", UNSET),
                trading_date=run_trading_date,
                contract_source=RuleSource.INSTRUMENT_OBJECT.value,
                explicit_sellable_source=RuleSource.INSTRUMENT_OBJECT.value,
            )
            merged_spec = _apply_checkpoint_spec(
                prebuilt_spec,
                restored_spec_map.get(sym),
                resume_market_rules,
                keep_broker_profile=profile_explicit,
                override_fields=resume_override_fields,
            )
            if merged_spec is None:
                merged_spec = prebuilt_spec
            instrument_specs[sym] = merged_spec
            resolved_prebuilt = prebuilt
            if hasattr(prebuilt, "with_sellable_after_days"):
                resolved_prebuilt = prebuilt.with_sellable_after_days(
                    merged_spec.trading.sellable_after_days
                )
            if hasattr(resolved_prebuilt, "with_validation_flags"):
                resolved_prebuilt = resolved_prebuilt.with_validation_flags(
                    merged_spec.trading.validation.tick_size,
                    merged_spec.trading.validation.lot_size,
                    merged_spec.trading.validation.price_limit,
                    merged_spec.identity.board,
                )
            engine.add_instrument(resolved_prebuilt)
            warm_start_instrument_snapshots[sym] = instrument_snapshot_from_spec(
                merged_spec,
                sell_odd_lot_exempt=_sell_odd_lot_exempt_for(
                    resume_market_rule_resolver, sym
                ),
            )
            logger.info(
                f"Re-registered configured instrument for checkpoint resume: {sym}"
            )
            continue

        current_lot_size: Optional[float] = None
        if isinstance(lot_size, int):
            current_lot_size = float(lot_size)
        elif isinstance(lot_size, dict):
            raw_lot_size = lot_size.get(sym)
            if raw_lot_size is not None:
                current_lot_size = float(raw_lot_size)
        fallback_lot_size = float(current_lot_size or 1.0)
        fallback_lot_source = (
            lot_size_default_source
            if current_lot_size is not None
            else RuleSource.FRAMEWORK_DEFAULT.value
        )

        conf = inst_conf_map.get(sym)
        if conf is not None:
            option_overrides = _normalize_option_for_spec(
                option_type=conf.option_type,
                option_margin_model=conf.option_margin_model,
                strike_price=conf.strike_price,
                expiry_date=conf.expiry_date,
                underlying_symbol=conf.underlying_symbol,
                implied_volatility=conf.implied_volatility,
                reference_volatility=conf.reference_volatility,
                settlement_type=conf.settlement_type,
                settlement_price=conf.settlement_price,
            )
            spec = _resolve_config_spec(
                resume_resolver,
                conf,
                default_asset_type,
                trading_date=run_trading_date,
                fallback_lot_size=fallback_lot_size,
                fallback_lot_source=fallback_lot_source,
                extra_overrides=option_overrides,
            )
            static_attrs = getattr(conf, "static_attrs", {})
            if static_attrs is None:
                static_attrs = {}
            if not isinstance(static_attrs, dict):
                raise TypeError(
                    "InstrumentConfig.static_attrs must be Dict[str, scalar]"
                )
        else:
            option_overrides = _normalize_option_for_spec(
                option_type=default_option_type,
                option_margin_model=default_option_margin_model,
                strike_price=default_strike_price,
                expiry_date=default_expiry_date,
                underlying_symbol=None,
                implied_volatility=default_implied_volatility,
                reference_volatility=default_reference_volatility,
                settlement_type=default_settlement_type,
                settlement_price=default_settlement_price,
            )
            futures_match = (
                resume_futures_rules.match_template(sym)
                if resume_futures_rules is not None
                else None
            )
            spec = resume_resolver.resolve(
                sym,
                "FUTURES" if futures_match is not None else default_asset_type,
                tick_size=(
                    UNSET
                    if futures_match is not None and futures_match.tick_size is not None
                    else default_tick_size
                ),
                default_lot_size=fallback_lot_size,
                default_lot_source=fallback_lot_source,
                multiplier=(
                    UNSET
                    if futures_match is not None
                    and futures_match.multiplier is not None
                    else default_multiplier
                ),
                margin_ratio=(
                    UNSET
                    if futures_match is not None
                    and futures_match.margin_ratio is not None
                    else default_margin_ratio
                ),
                trading_date=run_trading_date,
                contract_source=RuleSource.FRAMEWORK_DEFAULT.value,
                **option_overrides,
            )
            static_attrs = {}
        merged_spec = _apply_checkpoint_spec(
            spec,
            restored_spec_map.get(sym),
            resume_market_rules,
            keep_broker_profile=profile_explicit,
            override_fields=resume_override_fields,
        )
        if merged_spec is not None:
            spec = merged_spec
        instrument_specs[sym] = spec

        p_asset_type = _parse_asset_type(spec.identity.asset_type)
        p_multiplier = float(spec.contract.multiplier)
        p_margin_ratio = float(spec.trading.margin_ratio)
        p_tick_size = float(spec.contract.tick_size)
        p_lot_size = float(spec.contract.lot_size)
        p_min_quantity = spec.contract.min_quantity
        p_quantity_step = spec.contract.quantity_step
        p_sellable_after_days = spec.trading.sellable_after_days
        option_meta = dict(spec.contract.option or {})
        p_option_type = _parse_option_type(option_meta.get("option_type"))
        p_option_margin_model = _parse_option_margin_model(
            option_meta.get("option_margin_model")
        )
        p_strike_price = option_meta.get("strike_price")
        p_expiry_date = _normalize_expiry_date_yyyymmdd(option_meta.get("expiry_date"))
        p_underlying_symbol = option_meta.get("underlying_symbol")
        p_implied_volatility = option_meta.get("implied_volatility")
        p_reference_volatility = option_meta.get("reference_volatility")
        p_settlement_type, p_settlement_mode = _parse_settlement_type(
            option_meta.get("settlement_type")
        )
        p_settlement_price = option_meta.get("settlement_price")

        if p_asset_type != AssetType.Futures:
            p_settlement_type = None
            p_settlement_mode = None
            # 期权的 settlement_price 表示"到期日标的结算价", 到期结算时优先使用
            if p_asset_type != AssetType.Option:
                p_settlement_price = None
        if p_asset_type != AssetType.Option:
            p_option_margin_model = None
            p_implied_volatility = None
            p_reference_volatility = None
        if (
            p_settlement_mode == "SETTLEMENT_PRICE"
            and p_settlement_price is None
            and p_asset_type == AssetType.Futures
        ):
            raise ValueError(
                "settlement_price is required for "
                f"settlement_type=settlement_price ({sym})"
            )
        instr = Instrument(
            symbol=sym,
            asset_type=p_asset_type,
            multiplier=p_multiplier,
            margin_ratio=p_margin_ratio,
            tick_size=p_tick_size,
            option_type=p_option_type,
            strike_price=p_strike_price,
            expiry_date=p_expiry_date,
            lot_size=float(p_lot_size),
            underlying_symbol=p_underlying_symbol,
            settlement_type=p_settlement_type,
            settlement_price=p_settlement_price,
            option_margin_model=p_option_margin_model,
            implied_volatility=p_implied_volatility,
            reference_volatility=p_reference_volatility,
            sellable_after_days=p_sellable_after_days,
            min_quantity=p_min_quantity,
            quantity_step=p_quantity_step,
            market=spec.identity.market,
            board=spec.identity.board,
            enforce_tick_size=spec.trading.validation.tick_size,
            enforce_lot_size=spec.trading.validation.lot_size,
            enforce_price_limit=spec.trading.validation.price_limit,
        )
        engine.add_instrument(instr)
        warm_start_instrument_snapshots[sym] = instrument_snapshot_from_spec(
            spec,
            static_attrs=static_attrs,
            sell_odd_lot_exempt=_sell_odd_lot_exempt_for(
                resume_market_rule_resolver, sym
            ),
        )
        logger.info(f"Re-registered configured instrument for checkpoint resume: {sym}")

    _handle_price_limit_missing(
        resume_market_rules,
        instrument_specs,
        logger,
        _symbols_with_limit_columns(
            data,
            resume_market_rules.limit_up_key,
            resume_market_rules.limit_down_key,
        ),
    )
    merged_instrument_snapshots = dict(existing_instrument_snapshots)
    merged_instrument_snapshots.update(warm_start_instrument_snapshots)
    for current_strategy in all_strategy_instances:
        current_strategy._set_instrument_snapshots(merged_instrument_snapshots)
        current_strategy._market_rules_resolver = resume_market_rule_resolver
        current_strategy._market_rules_config = resume_market_rules

    # 2.6 Re-configure Market Model
    # 费率/印花税已在 2.5 解析仪表规格之前完成(见 resume_resolver 构造处),
    # 此处只需按 2.5 重新登记的标的与快照选择市场模型并下发费率。
    # 市场选择与 run_backtest 对齐期权口径: 含期权(且未走期货市场)时由
    # _apply_option_market_rules 选 China/Simple。必须在 set_stock_fee_policy 之前,
    # use_china_market() 会重置股票费率。
    # 判定来源: 本段 instruments_config + 合约快照(第一段登记、从 checkpoint 恢复的
    # existing_instrument_snapshots, 以及本段新建的 warm_start_instrument_snapshots,
    # 含 instruments= 预构建合约)。二者在上方 2.5 节已构建完成。快照 asset_type 为
    # 大写字符串("OPTION"/"FUTURES")。
    snapshot_asset_types = {
        str(getattr(snap, "asset_type", "") or "").upper()
        for snap in [
            *existing_instrument_snapshots.values(),
            *warm_start_instrument_snapshots.values(),
        ]
    }
    configured_asset_names = [
        _parse_asset_type_name(_effective_asset_type(c))
        for c in inst_conf_map.values()
        if _effective_asset_type(c) is not None
        and _effective_asset_type(c) is not UNSET
    ]
    has_options_instruments = (
        "OPTION" in snapshot_asset_types or "option" in configured_asset_names
    )
    has_futures_instruments = (
        "FUTURES" in snapshot_asset_types or "futures" in configured_asset_names
    )
    has_non_futures_instruments = any(
        asset and asset != "FUTURES" for asset in snapshot_asset_types
    ) or any(name != "futures" for name in configured_asset_names)
    has_simple_only_instruments = any(
        asset in {"CRYPTO", "FOREX"} for asset in snapshot_asset_types
    )
    market_model_is_china = False
    if has_simple_only_instruments:
        if hasattr(engine, "use_simple_market_policy"):
            cast(Any, engine).use_simple_market_policy(
                resolved_commission_policy["type"],
                float(resolved_commission_policy["value"]),
            )
        else:
            commission = (
                float(resolved_commission_policy["value"])
                if resolved_commission_policy["type"] == "percent"
                else 0.0
            )
            engine.use_simple_market(commission)
    elif resume_futures_rules and has_futures_instruments:
        if (
            not resume_futures_rules.use_china_futures_market
            or has_non_futures_instruments
        ):
            engine.use_china_market()
        else:
            engine.use_china_futures_market()
        market_model_is_china = True
    elif has_options_instruments:
        market_model_is_china = _apply_option_market_rules(
            engine,
            options_rules=resume_options_rules,
            has_futures_instruments=has_futures_instruments,
            commission_policy=resolved_commission_policy,
            logger=logger,
        )
    else:
        # 与 run_backtest 对齐: 股票/基金/期货/期权默认走 ChinaMarket,
        # 与 T+1 解耦(品种规则由 Instrument.sellable_after_days 执行)。
        engine.use_china_market()
        market_model_is_china = True

    # Apply fee rules if engine supports it
    # (and if not ChinaMarket which has fixed rules?)
    # ChinaMarket usually has hardcoded rules or defaults,
    # but set_stock_fee_rules overrides them?
    # Let's just set it.
    if hasattr(engine, "set_stock_fee_policy"):
        cast(Any, engine).set_stock_fee_policy(
            resolved_commission_policy["type"],
            float(resolved_commission_policy["value"]),
            stamp_tax,
            transfer_fee,
            min_commission,
        )
        logger.info(
            "Re-configured market fees: commission_policy=%s, stamp=%s",
            resolved_commission_policy,
            stamp_tax,
        )
    elif hasattr(engine, "set_stock_fee_rules"):
        commission = (
            float(resolved_commission_policy["value"])
            if resolved_commission_policy["type"] == "percent"
            else 0.0
        )
        engine.set_stock_fee_rules(commission, stamp_tax, transfer_fee, min_commission)
        logger.info(f"Re-configured market fees: comm={commission}, stamp={stamp_tax}")
    if resolved_stamp_tax_schedule:
        cast(Any, engine).set_stock_stamp_tax_schedule(resolved_stamp_tax_schedule)
    # 零量 bar 的处理同样不在引擎状态里: 本次传入的优先, 否则沿用存档。
    resume_zero_volume_input = kwargs.get("zero_volume_orders")
    if (
        resume_zero_volume_input is None
        and config is not None
        and config.strategy_config is not None
    ):
        resume_zero_volume_input = config.strategy_config.zero_volume_orders
    resume_zero_volume_orders = _resolve_zero_volume_orders(
        resume_zero_volume_input,
        restored_backtest_config.get("zero_volume_orders"),
    )
    if resume_zero_volume_orders == "keep_intraday":
        cast(Any, engine).set_keep_orders_on_zero_volume(True)
    # 股票/基金撮合开关(tick 校验、涨跌停拦截、滑点边界)引擎状态不保留, 续跑须重新
    # 下发；resume_market_rules 已在上方按 显式参数 > config > 存档 > 默认 解析。
    _apply_market_rules_config(engine, resume_market_rules)
    _apply_fund_fee_rules(
        engine,
        commission_policy=resolved_commission_policy,
        transfer_fee_rate=transfer_fee,
        min_commission=min_commission,
        kwargs=kwargs,
    )
    if market_model_is_china:
        _apply_futures_global_fee_policy(
            engine,
            futures_rules=resume_futures_rules,
            has_futures_instruments=has_futures_instruments,
            commission_policy=resolved_commission_policy,
            logger=logger,
        )

    _apply_futures_rules_config(
        engine,
        futures_rules=resume_futures_rules,
        market_rules=resume_market_rules,
        has_futures_instruments=has_futures_instruments,
        logger=logger,
    )

    if has_options_instruments:
        _apply_option_fee_rules(
            engine,
            resume_options_rules,
            logger,
            log_strategy_id=effective_strategy_id,
        )

    # 按品种费用覆盖/滑点映射: 引擎快照与策略 pickle 都不可靠地携带这些静态配置,
    # 续跑须与 run_backtest 一样重新下发。须在市场选择与全局费率之后; 此处策略实例
    # 已装配完成(见上方 strategy_instance / slot_strategy_instances)。
    _apply_instrument_overrides(
        engine,
        [strategy_instance, *slot_strategy_instances.values()],
        instrument_specs,
        logger,
    )

    # 2.7 Re-configure Slippage & Volume Limit (issue #282)
    # 引擎状态不保留滑点/量比配置，热启动须与 run_backtest 一样重新应用，
    # 否则二阶段会按原价撮合。解析已在 2.5 之前完成(与 resolver 默认共用)。
    if (
        normalized_global_slippage["type"] != "zero"
        and normalized_global_slippage["value"] > 0
    ):
        if hasattr(engine, "set_slippage"):
            engine.set_slippage(
                normalized_global_slippage["type"],
                normalized_global_slippage["value"],
            )
        else:
            logger.warning(
                "Slippage policy %s set but not supported by Engine.",
                normalized_global_slippage,
            )

    if hasattr(engine, "set_volume_limit"):
        engine.set_volume_limit(warm_start_volume_limit)

    restored_initial_market_value = float(restored_cash)
    if hasattr(engine, "get_account_metrics"):
        try:
            account_metrics = cast(Any, engine).get_account_metrics()
            if isinstance(account_metrics, tuple) and len(account_metrics) >= 1:
                restored_initial_market_value = float(account_metrics[0])
        except Exception:
            restored_initial_market_value = float(restored_cash)
    if hasattr(engine, "set_initial_cash_reference"):
        cast(Any, engine).set_initial_cash_reference(restored_initial_market_value)
    # fill_policy 优先级：显式入参 > 快照配置。缺省时继承快照 (issue #282)
    effective_fill_policy = fill_policy_override
    apply_fill_policy = has_fill_policy_override
    if not apply_fill_policy:
        restored_fill_policy = restored_backtest_config.get("fill_policy")
        if isinstance(restored_fill_policy, dict):
            effective_fill_policy = cast(FillPolicy, dict(restored_fill_policy))
            apply_fill_policy = True
    resolved_policy_warm_start: Optional[ResolvedExecutionPolicy] = None
    if apply_fill_policy:
        resolved_policy_warm_start = _resolve_execution_policy(
            execution_mode="next_open",
            timer_execution_policy="same_cycle",
            fill_policy=effective_fill_policy,
            logger=logger,
        )
        if not hasattr(engine, "set_fill_mode"):
            raise RuntimeError(
                "Engine binary does not expose set_fill_mode; please rebuild bindings"
            )
        cast(Any, engine).set_fill_mode(
            resolved_policy_warm_start.execution_mode,
            resolved_policy_warm_start.temporal,
        )
    if stream_on_event is not None:
        cast(Any, engine).set_stream_callback(stream_on_event)
        cast(Any, engine).set_stream_options(
            stream_progress_interval,
            stream_equity_interval,
            stream_batch_size,
            stream_max_buffer,
            stream_error_mode,
            stream_mode,
        )
    _prime_framework_cross_section_timers(all_strategy_instances, engine)

    # symbols 白名单下发给策略实例(供 subscribe() 校验用): 必须在 on_start 之前,
    # 这样 on_start 里的 subscribe 才会被挡住。与下面(on_start 之后)的
    # engine.set_symbol_whitelist 是两个不同的下发点, 不要合并。
    # 无条件赋值(而非只在 symbols_explicit 时才赋值): 恢复出来的策略实例的
    # `_symbol_whitelist` 是上一段 checkpoint 存档时随对象一起 pickle 下来的
    # 旧值(load_checkpoint 用默认 __dict__ 整体恢复, 会原样带出旧白名单)——
    # 本次若没显式传 symbols, 必须显式置 None 覆盖它, 否则会沿用上一段的旧白名单,
    # 与「这次不传 symbols = 不过滤」的意图相矛盾, 且引擎层(下面的
    # engine.set_symbol_whitelist, 同一个 guard 不执行 ⇒ 不过滤)与策略层
    # (仍按旧白名单拦截 subscribe)会出现矛盾的两副面孔。
    # 用 effective_symbols 而非原始 symbols: 与 run_backtest 同一个理由(见该函数
    # 同名注释)——`symbols` 未经归一, symbols="600519" 这种字符串写法下
    # set(symbols) 会拆成单字符集合。
    whitelist_for_strategy = (
        set(
            _merge_symbol_whitelist_sources(
                effective_symbols,
                config,
                strategy_instance,
                *slot_strategy_instances.values(),
            )
        )
        if symbols_explicit
        else None
    )
    strategy_instance._symbol_whitelist = whitelist_for_strategy
    for slot_strategy in slot_strategy_instances.values():
        slot_strategy._symbol_whitelist = whitelist_for_strategy

    # subscribe_bars 只认 __init__: 与 run_backtest 对称, 必须在 on_start 之前冻结。
    freeze_window_subscriptions(all_strategy_instances)

    # 引擎已还原资金与持仓: on_resume / on_start 读到的是恢复出来的账户。
    _attach_prestart_account_view(all_strategy_instances, engine)

    if hasattr(strategy_instance, "_on_start_internal"):
        strategy_instance._on_start_internal()
    elif hasattr(strategy_instance, "on_start"):
        if hasattr(strategy_instance, "is_restored") and strategy_instance.is_restored:
            if hasattr(strategy_instance, "on_resume"):
                strategy_instance.on_resume()
        strategy_instance.on_start()
    for slot_strategy in slot_strategy_instances.values():
        if hasattr(slot_strategy, "_on_start_internal"):
            slot_strategy._on_start_internal()
        elif hasattr(slot_strategy, "on_start"):
            if hasattr(slot_strategy, "is_restored") and slot_strategy.is_restored:
                if hasattr(slot_strategy, "on_resume"):
                    slot_strategy.on_resume()
            slot_strategy.on_start()

    # symbols 白名单: 只在用户显式传了 symbols 时启用, 与 run_backtest 对称。
    # 白名单取合并后的集合(effective_symbols + config.instruments + 各策略的
    # _subscriptions) —— 放在 on_start 之后是有意的: __init__/on_start 里的
    # subscribe 到这里才确定。add_data 已在上面 load_checkpoint() 内部执行过,
    # 但白名单只需在 engine.run() 之前生效即可, 过滤发生在事件分发时(见
    # set_symbol_whitelist 的实现)。DataFeed 对象输入只能靠这一层过滤 —— 它
    # 只写不读, Python 无从枚举内容。
    whitelist_symbols = _merge_symbol_whitelist_sources(
        effective_symbols,
        config,
        strategy_instance,
        *slot_strategy_instances.values(),
    )
    if symbols_explicit:
        engine.set_symbol_whitelist(whitelist_symbols)

    # 多周期窗口订阅下发(无订阅时零开销), 与 run_backtest 对称。本函数没有
    # `freq` 形参(基础周期是 checkpoint 存档时随策略实例一起 pickle 下来的),
    # 从恢复出的策略实例上取 `_framework_freq`。
    configure_engine_window_subscriptions(
        engine,
        all_strategy_instances,
        getattr(strategy_instance, "_framework_freq", None),
        logger,
    )
    configure_engine_lifecycle_dispatch(engine, all_strategy_instances)

    # 被前置过滤掉的标的只发一条汇总日志, 与 run_backtest 对称(见该函数同名
    # 注释, :4572 附近)——两条入口的可观测性不应该有差异。
    if filtered_out_symbols:
        logger.info(
            "已过滤 %d 个不在 symbols 中的标的: %s",
            len(filtered_out_symbols),
            ", ".join(sorted(filtered_out_symbols)),
        )

    # 运行前比对: 与 run_backtest 对称(见该函数同名注释)。symbols 里有没有标的
    # 实际数据集合里压根没有——data_map_for_indicators 为空说明走的是 DataFeed
    # 对象输入, 只能留给会话末 Strategy._check_symbol_data_coverage 兜底。
    # 用 whitelist_symbols(合并后, 与上面下发给引擎的白名单是同一个集合)而非
    # effective_symbols——否则仅通过 config.instruments 或各策略 _subscriptions
    # 进白名单、且零数据的标的会被漏检(运行前与会话末双重漏报)。
    if symbols_explicit and data_map_for_indicators:
        symbol_data_missing = set(whitelist_symbols) - set(
            data_map_for_indicators.keys()
        )
        for sym in sorted(symbol_data_missing):
            logger.warning(
                "标的 %s 在 symbols 中但数据里没有它: 该标的全程不会有任何行情"
                "事件。常见原因是标的代码写错、数据源未覆盖、或所选时间范围内"
                "无交易。",
                sym,
            )
        if symbol_data_missing:
            strategy_instance._symbol_data_warned = set(symbol_data_missing)
            for slot_strategy in slot_strategy_instances.values():
                slot_strategy._symbol_data_warned = set(symbol_data_missing)

    # 热启动同样会踩「配置 symbol 与数据 symbol 对不上 → 配置被静默丢弃」这一条,
    # 与冷启动共用同一个 helper(只在这里多一个调用点, 语义完全一致)。
    _warn_unmatched_instrument_config(config, data_map_for_indicators, logger)

    if data_map_for_indicators:
        for current_strategy in all_strategy_instances:
            if _should_prepare_precomputed_indicators(current_strategy) and hasattr(
                current_strategy, "_prepare_indicators"
            ):
                try:
                    current_strategy._prepare_indicators(data_map_for_indicators)
                except Exception as e:
                    logger.error(
                        f"Failed to update indicators for checkpoint resume: {e}"
                    )
            if hasattr(current_strategy, "_bootstrap_incremental_indicators"):
                try:
                    current_strategy._bootstrap_incremental_indicators(
                        data_map_for_indicators
                    )
                except Exception as e:
                    logger.error(
                        f"Failed to bootstrap incremental indicators on resume: {e}"
                    )

    # 4. 运行

    # 下单前检查: 与 run_backtest 相同, 紧贴开跑才写上, 运行结束即复位。
    for current_strategy in all_strategy_instances:
        current_strategy._framework_pre_trade_checks = checked_pre_trade_checks
    engine_summary: str = ""
    try:
        engine_summary = str(engine.run(strategy_instance, show_progress))
    except Exception as e:
        logger.error(
            "Checkpoint resume backtest failed: %s",
            e,
            extra=_build_backtest_log_extra(
                phase="backtest",
                strategy_id=effective_strategy_id,
                slot=effective_strategy_id,
            ),
        )
        raise e
    finally:
        if stream_on_event is not None and hasattr(engine, "clear_stream_callback"):
            try:
                cast(Any, engine).clear_stream_callback()
            except Exception as e:
                logger.debug(f"Failed to clear stream callback: {e}")
        # 下单前检查在 on_stop 之后才复位(on_stop 里下的单仍经过检查); on_stop 抛出
        # 框架配置错误时同样复位。
        try:
            if hasattr(strategy_instance, "_on_stop_internal"):
                try:
                    strategy_instance._on_stop_internal()
                except StrategyConfigurationError:
                    # 框架配置校验失败必须让调用方看到: 吞掉它会让用户拿到静默失效的
                    # 结果(例如 H/L 指标全程未更新、ATR 恒为 0)。用户 on_stop 的 bug
                    # 仍按下面的分支容忍。
                    raise
                except Exception as e:
                    logger.error(
                        "Error in on_stop: %s",
                        e,
                        extra=_build_backtest_log_extra(
                            phase="strategy",
                            strategy=strategy_instance,
                        ),
                    )
            elif hasattr(strategy_instance, "on_stop"):
                try:
                    strategy_instance.on_stop()
                except Exception as e:
                    logger.error(
                        "Error in on_stop: %s",
                        e,
                        extra=_build_backtest_log_extra(
                            phase="strategy",
                            strategy=strategy_instance,
                        ),
                    )
            for slot_strategy in slot_strategy_instances.values():
                if hasattr(slot_strategy, "_on_stop_internal"):
                    try:
                        slot_strategy._on_stop_internal()
                    except StrategyConfigurationError:
                        # 框架配置校验失败必须让调用方看到, 理由同主策略分支。
                        raise
                    except Exception as e:
                        logger.error(
                            "Error in slot on_stop: %s",
                            e,
                            extra=_build_backtest_log_extra(
                                phase="strategy",
                                strategy=slot_strategy,
                            ),
                        )
                elif hasattr(slot_strategy, "on_stop"):
                    try:
                        slot_strategy.on_stop()
                    except Exception as e:
                        logger.error(
                            "Error in slot on_stop: %s",
                            e,
                            extra=_build_backtest_log_extra(
                                phase="strategy",
                                strategy=slot_strategy,
                            ),
                        )
        finally:
            _clear_pre_trade_checks(all_strategy_instances)

    _warn_on_tick_never_fired(
        [strategy_instance, *slot_strategy_instances.values()], logger
    )

    result = BacktestResult(
        engine.get_results(),
        timezone=timezone_name,
        initial_cash=float(restored_cash),
        strategy=strategy_instance,
        engine=engine,
        indicator_outputs=indicator_recorder.build_payload(),
        user_messages=prepared_stream_runtime.user_message_records,
    )
    try:
        result.initial_cash = float(result.metrics.initial_market_value)
    except Exception:
        pass
    _attach_result_runtime_metadata(
        result=result,
        engine_summary=engine_summary,
        event_stats_snapshot=event_stats_snapshot,
        owner_strategy_id=effective_strategy_id,
        resolved_policy=resolved_policy_warm_start,
    )
    # 续跑结果同样挂已解析配置，供再次存档后链式续跑：以存档为底，覆盖本段
    # 实际生效的值；本段没有生效值的项（无风控、未设成交策略）保留存档原值
    audit_instrument_rules: Dict[str, Any] = {}
    for sym, cp_spec in restored_spec_map.items():
        if sym in instrument_specs:
            continue
        audit_instrument_rules[sym] = cp_spec.to_dict()
    for sym, spec in instrument_specs.items():
        audit_instrument_rules[sym] = spec.to_dict()
    segment_resolved = _build_resolved_backtest_config(
        slippage_policy=normalized_global_slippage,
        volume_limit_pct=warm_start_volume_limit,
        commission_policy=resolved_commission_policy,
        stamp_tax_rate=stamp_tax,
        stamp_tax_schedule=resolved_stamp_tax_schedule,
        market_rules=resume_market_rules,
        broker_profile=resume_broker_profile,
        zero_volume_orders=resume_zero_volume_orders,
        transfer_fee_rate=transfer_fee,
        min_commission=min_commission,
        default_sellable_after_days=default_override,
        timezone=timezone_name,
        history_depth=int(
            restored_backtest_config.get(
                "history_depth", getattr(strategy_instance, "_history_depth", 0)
            )
            or 0
        ),
        resolved_policy=resolved_policy_warm_start,
        risk_config=resume_risk_config,
        instrument_rules={
            "default_sellable_after_days": default_override,
            "default_source": default_days_source,
            "instruments": audit_instrument_rules,
        },
    )
    if resume_risk_config is None:
        segment_resolved.pop("risk_config", None)
    result.resolved_config = {**restored_backtest_config, **segment_resolved}
    # 旧存档的已移除字段不进入新结果，避免再次存档时写回旧结构。
    result.resolved_config.pop("t_plus_one", None)
    return result
