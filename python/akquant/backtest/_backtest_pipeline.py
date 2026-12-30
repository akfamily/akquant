"""``run_backtest`` 主流程的阶段函数.

从 :mod:`akquant.backtest.engine` 的 ``run_backtest`` 抽出的阶段函数：按调用顺序
逐步解析运行默认值与策略装配、准备数据、配置引擎、登记标的并执行回测。各阶段
只通过关键字参数接收原局部变量、通过 ``NamedTuple`` 返回后续阶段要用的值，不改
写原逻辑；``engine`` 继续以原名导出 ``run_backtest`` 等符号。
"""

import os
import sys
from typing import Any, Dict, List, Literal, NamedTuple, Optional, Union, cast

import pandas as pd

from ..akquant import AssetType, DataFeed, Tick
from ..analyzer_plugin import AnalyzerManager
from ..config import DEFAULT_INITIAL_CASH, RiskConfig
from ..execution_params import (
    CommissionPolicy,
    SlippagePolicy,
    resolve_execution_params,
)
from ..indicator_script import merge_indicators_into_slots
from ..log import get_logger, has_configured_handler, register_logger
from ..risk import apply_risk_config
from ..rules.models import UNSET, RuleSource
from ..rules.resolver import InstrumentRuleResolver
from ..rules.snapshot import instrument_snapshot_from_spec
from ..sessions_config import build_session_resolver, normalize_sessions
from ..sessions_config import normalize_trading_calendar as _normalize_trading_calendar
from ..sessions_config import parse_asset_type_name as _parse_asset_type_name
from ..strategy import (
    InstrumentSnapshot,
    Strategy,
    ensure_run_info_untampered,
    reconcile_strategy_id,
)
from ..strategy.framework_hooks import configure_engine_lifecycle_dispatch
from ..strategy.loader import resolve_strategy_input
from ..strategy.runtime_config import apply_strategy_runtime_config
from ..strategy.window import (
    configure_engine_window_subscriptions,
    freeze_window_subscriptions,
)
from ..trading_rules import (
    SOURCE_EXPLICIT_DEFAULT,
    SOURCE_MARKET_DEFAULT,
    validate_default_sellable_after_days,
)
from ..window_preload import apply_window_preload
from . import _run_helpers
from ._config_helpers import (
    _apply_execution_trade_state_blocks,
    _apply_market_rules_config,
    _resolve_broker_profile,
    _resolve_zero_volume_orders,
    _resolver_defaults,
)
from ._data_loading import _load_backtest_data
from ._date_rewrite import (
    _BarPeriod,
    _DateOnlyRewriter,
    _feed_event_index,
    _parse_bar_period,
    _StampedDailyInferrer,
)
from ._engine_fee_setup import (
    _apply_global_fee_rules,
    _apply_slippage_policy,
    _apply_stock_fee_policy,
    _apply_volume_limit,
    _select_market_model,
)
from ._execution_policy import _LEGACY_FILL_POLICY_DICT_MSG, _resolve_execution_policy
from ._instrument_helpers import (
    _default_tick_size_for_asset_type,
    _effective_asset_type,
)
from ._instrument_registration import (
    _instrument_defaults_from_kwargs,
    _register_instrument_specs,
)
from ._option_helpers import (
    _asset_type_to_upper_name,
    _normalize_expiry_date_yyyymmdd,
    _settlement_type_to_upper_name,
)
from ._price_limits import _handle_price_limit_missing, _symbols_with_limit_columns
from ._rule_dispatch import (
    FillPolicy,
    _apply_instrument_overrides,
    _apply_strategy_config_overrides,
    _apply_strategy_risk_limits_to_engine,
    _build_backtest_log_extra,
    _normalize_strategy_commission_map,
    _normalize_strategy_fill_policy_map,
    _normalize_strategy_slippage_map,
    _validate_strategy_risk_inputs,
)
from ._run_helpers import (
    _assemble_backtest_result,
    _attach_indicator_recorder,
    _attach_notify_emitter,
    _prime_framework_cross_section_timers,
)
from ._runtime_helpers import (
    _coerce_analyzer_plugins,
    _resolve_config_spec,
    _resolve_first_trading_date,
    _resolve_incremental_indicator_warmup_depth,
    _resolve_runtime_warmup_depth,
    _sell_odd_lot_exempt_for,
    _should_prepare_precomputed_indicators,
    _to_active_start_time_ns,
    _warn_on_tick_never_fired,
    _warn_unmatched_instrument_config,
)
from ._session_helpers import (
    DEFAULT_TIMEZONE,
    _attach_prestart_account_view,
    _build_prestart_view_engine,
    _build_session_asset_type_of,
    _build_session_trading_days,
    _build_session_underlying_of,
    _calendar_adjustments_from_data,
    _merge_risk_config,
    _sorted_event_index,
)
from ._strategy_args import (
    _accepts_strategy_kwarg,
    _merge_symbol_whitelist_sources,
    _resolve_effective_symbols,
)
from ._strategy_factory import _build_strategy_instance
from ._stream_runtime import _prepare_stream_runtime
from .fill_mode import FillMode
from .result import BacktestResult


class _StrategyRunSetup(NamedTuple):
    effective_strategy_id: Any
    event_stats_snapshot: Any
    indicator_stream_emitter: Any
    lot_size: Any
    lot_size_default_source: Any
    portfolio_risk_budget: Any
    prepared_stream_runtime: Any
    profile: Any
    risk_budget_mode: Any
    risk_budget_reset_daily: Any
    strategies_by_slot: Any
    strategy_commission: Any
    strategy_config: Any
    strategy_fill_policy: Any
    strategy_input: Any
    strategy_max_daily_loss: Any
    strategy_max_drawdown: Any
    strategy_max_order_size: Any
    strategy_max_order_value: Any
    strategy_max_position_size: Any
    strategy_priority: Any
    strategy_reduce_only_after_risk: Any
    strategy_risk_budget: Any
    strategy_risk_cooldown_bars: Any
    strategy_runtime_config: Any
    strategy_slippage: Any
    stream_batch_size: Any
    stream_equity_interval: Any
    stream_error_mode: Any
    stream_max_buffer: Any
    stream_mode: Any
    stream_on_event: Any
    stream_progress_interval: Any


class _RunDefaults(NamedTuple):
    calendar_days: Any
    commission_policy: Any
    commission_rate: Any
    date_only_rewriter: Any
    default_days_source: Any
    default_override: Any
    effective_symbols: Any
    end_time: Any
    exec_params: Any
    history_depth: Any
    initial_cash: Any
    logger: Any
    min_commission: Any
    normalized_analyzers: Any
    resolved_stamp_tax_schedule: Any
    session_map: Any
    session_resolver: Any
    show_progress: Any
    stamp_tax_rate: Any
    start_time: Any
    strategy_kwargs: Any
    strategy_runtime_config: Any
    symbols: Any
    symbols_explicit: Any
    timezone: Any
    transfer_fee_rate: Any
    volume_limit_pct: Any


class _RunStrategies(NamedTuple):
    slot_strategy_instances: Any
    strategy_instance: Any


class _AttachedRunStrategies(NamedTuple):
    all_strategy_instances: Any
    configured_slot_ids: Any
    indicator_recorder: Any


class _RunRuleResolver(NamedTuple):
    normalized_global_slippage: Any
    resolver: Any


class _PreliminarySnapshots(NamedTuple):
    preliminary_default_asset_type: Any
    preliminary_inst_conf_map: Any
    preliminary_prebuilt_instruments: Any


class _StartedRunStrategies(NamedTuple):
    active_start_time_ns: Any
    daily_inferrer: Any
    effective_depth: Any
    load_start_time: Any
    session_asset_type_of: Any
    session_underlying_of: Any


class _LoadedRunData(NamedTuple):
    all_strategy_instances: Any
    analyzer_manager: Any
    calendar_adjustments: Any
    catalog_missing_symbols: Any
    data: Any
    data_map_for_indicators: Any
    feed: Any
    filtered_out_symbols: Any
    symbols: Any


class _ConfiguredRunEngine(NamedTuple):
    resolved_policy: Any
    zero_volume_orders: Any


class _RunMarketModelState(NamedTuple):
    current_risk_config: Any


class _RegisteredRunInstruments(NamedTuple):
    instrument_specs: Any


def _resolve_strategy_run_setup(
    *,
    broker_profile: Any,
    config: Any,
    indicators: Any,
    kwargs: Any,
    lot_size: Any,
    on_event: Any,
    portfolio_risk_budget: Any,
    risk_budget_mode: Any,
    risk_budget_reset_daily: Any,
    strategies_by_slot: Any,
    strategy: Any,
    strategy_commission: Any,
    strategy_fill_policy: Any,
    strategy_id: Any,
    strategy_loader: Any,
    strategy_loader_options: Any,
    strategy_max_daily_loss: Any,
    strategy_max_drawdown: Any,
    strategy_max_order_size: Any,
    strategy_max_order_value: Any,
    strategy_max_position_size: Any,
    strategy_priority: Any,
    strategy_reduce_only_after_risk: Any,
    strategy_risk_budget: Any,
    strategy_risk_cooldown_bars: Any,
    strategy_runtime_config: Any,
    strategy_slippage: Any,
    strategy_source: Any,
) -> _StrategyRunSetup:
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
    explicit_lot_size = lot_size
    raw_profile = broker_profile
    if raw_profile is None and config is not None:
        raw_profile = config.broker_profile
    profile = _resolve_broker_profile(raw_profile)
    if lot_size is None and profile is not None:
        lot_size = cast(Optional[Union[int, Dict[str, int]]], profile.lot_size)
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

    return _StrategyRunSetup(
        effective_strategy_id=effective_strategy_id,
        event_stats_snapshot=event_stats_snapshot,
        indicator_stream_emitter=indicator_stream_emitter,
        lot_size=lot_size,
        lot_size_default_source=lot_size_default_source,
        portfolio_risk_budget=portfolio_risk_budget,
        prepared_stream_runtime=prepared_stream_runtime,
        profile=profile,
        risk_budget_mode=risk_budget_mode,
        risk_budget_reset_daily=risk_budget_reset_daily,
        strategies_by_slot=strategies_by_slot,
        strategy_commission=strategy_commission,
        strategy_config=strategy_config,
        strategy_fill_policy=strategy_fill_policy,
        strategy_input=strategy_input,
        strategy_max_daily_loss=strategy_max_daily_loss,
        strategy_max_drawdown=strategy_max_drawdown,
        strategy_max_order_size=strategy_max_order_size,
        strategy_max_order_value=strategy_max_order_value,
        strategy_max_position_size=strategy_max_position_size,
        strategy_priority=strategy_priority,
        strategy_reduce_only_after_risk=strategy_reduce_only_after_risk,
        strategy_risk_budget=strategy_risk_budget,
        strategy_risk_cooldown_bars=strategy_risk_cooldown_bars,
        strategy_runtime_config=strategy_runtime_config,
        strategy_slippage=strategy_slippage,
        stream_batch_size=stream_batch_size,
        stream_equity_interval=stream_equity_interval,
        stream_error_mode=stream_error_mode,
        stream_max_buffer=stream_max_buffer,
        stream_mode=stream_mode,
        stream_on_event=stream_on_event,
        stream_progress_interval=stream_progress_interval,
    )


def _resolve_run_defaults(
    *,
    analyzer_plugins: Any,
    commission_policy: Any,
    commission_rate: Any,
    config: Any,
    default_sellable_after_days: Any,
    end_time: Any,
    history_depth: Any,
    initial_cash: Any,
    kwargs: Any,
    min_commission: Any,
    profile: Any,
    sessions: Any,
    show_progress: Any,
    slippage: Any,
    stamp_tax_rate: Any,
    stamp_tax_schedule: Any,
    start_time: Any,
    strategy_config: Any,
    strategy_input: Any,
    strategy_runtime_config: Any,
    symbols: Any,
    timezone: Any,
    trading_calendar: Any,
    transfer_fee_rate: Any,
    volume_limit_pct: Any,
) -> _RunDefaults:
    # 0. 设置默认值 (如果未传入且未在 Config 中设置)
    # 优先级: 参数 > Config > 默认值

    # Defaults
    DEFAULT_SHOW_PROGRESS = True
    DEFAULT_HISTORY_DEPTH = 0

    # Resolve Initial Cash
    if initial_cash is None:
        if config and config.strategy_config:
            initial_cash = config.strategy_config.initial_cash
        else:
            initial_cash = DEFAULT_INITIAL_CASH

    # 执行参数（佣金策略/印花税/过户费/最低佣金/滑点/量限）统一解析，与
    # run_from_checkpoint、run_live(paper) 共用同一函数：
    # 显式入参 > broker_profile 模板 > StrategyConfig > 默认（零成本）。
    exec_params = resolve_execution_params(
        commission_policy=commission_policy,
        commission_rate=commission_rate,
        stamp_tax_rate=stamp_tax_rate,
        stamp_tax_schedule=stamp_tax_schedule,
        transfer_fee_rate=transfer_fee_rate,
        min_commission=min_commission,
        slippage=slippage,
        volume_limit_pct=volume_limit_pct,
        broker_profile=profile,
        broker_profile_explicit=True,
        strategy_config=strategy_config,
        scope="Global",
    )
    commission_policy = cast(CommissionPolicy, exec_params.commission_policy)
    commission_rate = exec_params.commission_rate
    stamp_tax_rate = exec_params.stamp_tax_rate
    resolved_stamp_tax_schedule = list(exec_params.stamp_tax_schedule)
    transfer_fee_rate = exec_params.transfer_fee_rate
    min_commission = exec_params.min_commission
    volume_limit_pct = exec_params.volume_limit_pct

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
    session_resolver = build_session_resolver(session_map, calendar_days, timezone)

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

    return _RunDefaults(
        calendar_days=calendar_days,
        commission_policy=commission_policy,
        commission_rate=commission_rate,
        date_only_rewriter=date_only_rewriter,
        default_days_source=default_days_source,
        default_override=default_override,
        effective_symbols=effective_symbols,
        end_time=end_time,
        exec_params=exec_params,
        history_depth=history_depth,
        initial_cash=initial_cash,
        logger=logger,
        min_commission=min_commission,
        normalized_analyzers=normalized_analyzers,
        resolved_stamp_tax_schedule=resolved_stamp_tax_schedule,
        session_map=session_map,
        session_resolver=session_resolver,
        show_progress=show_progress,
        stamp_tax_rate=stamp_tax_rate,
        start_time=start_time,
        strategy_kwargs=strategy_kwargs,
        strategy_runtime_config=strategy_runtime_config,
        symbols=symbols,
        symbols_explicit=symbols_explicit,
        timezone=timezone,
        transfer_fee_rate=transfer_fee_rate,
        volume_limit_pct=volume_limit_pct,
    )


def _build_run_strategies(
    *,
    context: Any,
    end_time: Any,
    frozen_run_info: Any,
    initialize: Any,
    kwargs: Any,
    logger: Any,
    on_after_trading: Any,
    on_bars: Any,
    on_before_trading: Any,
    on_cross_section: Any,
    on_error: Any,
    on_expiry: Any,
    on_order: Any,
    on_portfolio_update: Any,
    on_pre_open: Any,
    on_reject: Any,
    on_resume: Any,
    on_start: Any,
    on_stop: Any,
    on_tick: Any,
    on_timer: Any,
    on_trade: Any,
    on_train_signal: Any,
    start_time: Any,
    strategies_by_slot: Any,
    strategy_input: Any,
    strategy_kwargs: Any,
    strict_strategy_params: Any,
    symbols: Any,
) -> _RunStrategies:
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

    return _RunStrategies(
        slot_strategy_instances=slot_strategy_instances,
        strategy_instance=strategy_instance,
    )


def _attach_run_strategies(
    *,
    commission_policy: Any,
    config: Any,
    context: Any,
    effective_strategy_id: Any,
    freq: Any,
    frozen_run_info: Any,
    indicator_recorder: Any,
    indicator_stream_emitter: Any,
    logger: Any,
    lot_size: Any,
    min_commission: Any,
    prepared_stream_runtime: Any,
    reject_shadowing: Any,
    resolved_stamp_tax_schedule: Any,
    runtime_config_override: Any,
    slot_strategy_instances: Any,
    stamp_tax_rate: Any,
    strategy_commission: Any,
    strategy_fill_policy: Any,
    strategy_instance: Any,
    strategy_runtime_config: Any,
    strategy_slippage: Any,
    transfer_fee_rate: Any,
) -> _AttachedRunStrategies:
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
            reject_shadowing(current_strategy, context)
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

    return _AttachedRunStrategies(
        all_strategy_instances=all_strategy_instances,
        configured_slot_ids=configured_slot_ids,
        indicator_recorder=indicator_recorder,
    )


def _build_run_rule_resolver(
    *,
    commission_rate: Any,
    default_override: Any,
    exec_params: Any,
    min_commission: Any,
    profile: Any,
    resolved_market_rules: Any,
    resolved_stamp_tax_schedule: Any,
    stamp_tax_rate: Any,
    strategy_config: Any,
    timezone: Any,
    transfer_fee_rate: Any,
    volume_limit_pct: Any,
) -> _RunRuleResolver:
    normalized_global_slippage = cast(SlippagePolicy, exec_params.slippage)
    explicit_defaults: Dict[str, Any] = exec_params.explicit_defaults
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
            round_fill_price=bool(getattr(strategy_config, "round_fill_price", False)),
            explicit_defaults=explicit_defaults,
        ),
    )

    return _RunRuleResolver(
        normalized_global_slippage=normalized_global_slippage,
        resolver=resolver,
    )


def _build_preliminary_snapshots(
    *,
    all_strategy_instances: Any,
    config: Any,
    effective_symbols: Any,
    kwargs: Any,
    lot_size: Any,
    lot_size_default_source: Any,
    market_rule_resolver: Any,
    resolved_market_rules: Any,
    resolver: Any,
) -> _PreliminarySnapshots:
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

    return _PreliminarySnapshots(
        preliminary_default_asset_type=preliminary_default_asset_type,
        preliminary_inst_conf_map=preliminary_inst_conf_map,
        preliminary_prebuilt_instruments=preliminary_prebuilt_instruments,
    )


def _apply_run_whitelist_and_freeze(
    *,
    all_strategy_instances: Any,
    config: Any,
    effective_symbols: Any,
    slot_strategy_instances: Any,
    strategy_instance: Any,
    symbols_explicit: Any,
) -> None:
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


def _start_run_strategies(
    *,
    all_strategy_instances: Any,
    config: Any,
    futures_rules: Any,
    history_depth: Any,
    initial_cash: Any,
    logger: Any,
    preliminary_default_asset_type: Any,
    preliminary_inst_conf_map: Any,
    preliminary_prebuilt_instruments: Any,
    risk_config: Any,
    session_resolver: Any,
    slot_strategy_instances: Any,
    start_time: Any,
    strategy_instance: Any,
    timezone: Any,
    warmup_period: Any,
) -> _StartedRunStrategies:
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

    return _StartedRunStrategies(
        active_start_time_ns=active_start_time_ns,
        daily_inferrer=daily_inferrer,
        effective_depth=effective_depth,
        load_start_time=load_start_time,
        session_asset_type_of=session_asset_type_of,
        session_underlying_of=session_underlying_of,
    )


def _load_run_data(
    *,
    all_strategy_instances: Any,
    calendar_days: Any,
    catalog_path: Any,
    config: Any,
    daily_inferrer: Any,
    data: Any,
    date_only_rewriter: Any,
    effective_symbols: Any,
    end_time: Any,
    freq: Any,
    load_start_time: Any,
    logger: Any,
    normalized_analyzers: Any,
    session_asset_type_of: Any,
    session_resolver: Any,
    session_underlying_of: Any,
    simulate_ticks: Any,
    slot_strategy_instances: Any,
    strategy_instance: Any,
    timezone: Any,
) -> _LoadedRunData:
    # 3. 准备数据源和 Symbol
    feed = DataFeed()
    symbols = []
    data_map_for_indicators: Dict[str, pd.DataFrame] = {}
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
    (
        data,
        feed,
        symbols,
        session_resolver,
        calendar_adjustments,
    ) = _load_backtest_data(
        data,
        feed=feed,
        symbols=symbols,
        data_map_for_indicators=data_map_for_indicators,
        filtered_out_symbols=filtered_out_symbols,
        catalog_missing_symbols=catalog_missing_symbols,
        date_only_rewriter=date_only_rewriter,
        daily_inferrer=daily_inferrer,
        bar_period=bar_period,
        all_strategy_instances=all_strategy_instances,
        load_start_time=load_start_time,
        end_time=end_time,
        timezone=timezone,
        freq=freq,
        session_resolver=session_resolver,
        calendar_days=calendar_days,
        session_asset_type_of=session_asset_type_of,
        session_underlying_of=session_underlying_of,
        catalog_path=catalog_path,
        logger=logger,
    )

    # Inject timezone to strategy
    for current_strategy in all_strategy_instances:
        current_strategy.timezone = timezone

    # Inject trading days to strategy (for schedule_daily)
    all_strategy_instances = [strategy_instance, *slot_strategy_instances.values()]
    # 未传 trading_calendar：数据里出现过行情的日期并入交易日历（见
    # _calendar_adjustments_from_data），下面的交易日列表与引擎都用修正后的日历。
    # 含 Tick 的列表已在 _load_backtest_data 聚合前算好修正量并换过解析器，
    # 这里不再重算（对已修正的解析器重算会丢掉补入的交易日）。
    # 没有数据表的输入（自建 DataFeed、含 Tick 的列表）从 feed 里读 K 线索引，
    # 否则交易日列表为空、schedule_* 与 on_cross_section 都无从登记。
    event_index = (
        _sorted_event_index(data_map_for_indicators)
        if data_map_for_indicators
        else _feed_event_index(feed)
    )
    if data_map_for_indicators or event_index is not None:
        if (
            calendar_adjustments is None
            and calendar_days is None
            and event_index is not None
        ):
            calendar_adjustments = _calendar_adjustments_from_data(
                event_index[0], session_resolver, timezone
            )
            if calendar_adjustments is not None and any(calendar_adjustments):
                session_resolver = session_resolver.with_calendar_adjustments(
                    *calendar_adjustments
                )
                # 策略上的 tick 合成 bar 解析器与主解析器共用对象：
                # with_calendar_adjustments 返回新对象，须同步重新注入。
                for current_strategy in all_strategy_instances:
                    if "_framework_tick_bar_resolver" in getattr(
                        current_strategy, "__dict__", {}
                    ):
                        setattr(
                            current_strategy,
                            "_framework_tick_bar_resolver",
                            session_resolver,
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

    return _LoadedRunData(
        all_strategy_instances=all_strategy_instances,
        analyzer_manager=analyzer_manager,
        calendar_adjustments=calendar_adjustments,
        catalog_missing_symbols=catalog_missing_symbols,
        data=data,
        data_map_for_indicators=data_map_for_indicators,
        feed=feed,
        filtered_out_symbols=filtered_out_symbols,
        symbols=symbols,
    )


def _configure_run_engine(
    *,
    active_start_time_ns: Any,
    all_strategy_instances: Any,
    analyzer_manager: Any,
    calendar_adjustments: Any,
    calendar_days: Any,
    config: Any,
    configured_slot_ids: Any,
    custom_matchers: Any,
    effective_strategy_id: Any,
    engine: Any,
    fill_policy: Any,
    history_depth: Any,
    initial_cash: Any,
    logger: Any,
    portfolio_risk_budget: Any,
    resolved_market_rules: Any,
    risk_budget_mode: Any,
    risk_budget_reset_daily: Any,
    session_map: Any,
    simulate_ticks: Any,
    slot_strategy_instances: Any,
    stop_flag: Any,
    strategies_by_slot: Any,
    strategy_instance: Any,
    strategy_max_daily_loss: Any,
    strategy_max_drawdown: Any,
    strategy_max_order_size: Any,
    strategy_max_order_value: Any,
    strategy_max_position_size: Any,
    strategy_priority: Any,
    strategy_reduce_only_after_risk: Any,
    strategy_risk_budget: Any,
    strategy_risk_cooldown_bars: Any,
    stream_batch_size: Any,
    stream_equity_interval: Any,
    stream_error_mode: Any,
    stream_max_buffer: Any,
    stream_mode: Any,
    stream_on_event: Any,
    stream_progress_interval: Any,
    symbols: Any,
    timezone: Any,
    zero_volume_orders: Any,
) -> _ConfiguredRunEngine:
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
    engine.set_timezone_name(timezone)
    engine.configure_sessions(session_map, calendar_days)
    if calendar_adjustments is not None:
        engine.set_calendar_adjustments(*calendar_adjustments)
    engine.set_days_per_year(
        getattr(config, "days_per_year", 252.0) if config else 252.0
    )
    engine.set_risk_free_rate(getattr(config, "risk_free_rate", 0.0) if config else 0.0)
    engine.set_cash(initial_cash)
    engine.set_default_strategy_id(effective_strategy_id)
    if strategies_by_slot:
        engine.set_strategy_slots(configured_slot_ids)
        for slot_index, slot_id in enumerate(configured_slot_ids):
            assigned_strategy: Optional[Strategy] = None
            if slot_id == effective_strategy_id:
                assigned_strategy = strategy_instance
            else:
                assigned_strategy = slot_strategy_instances.get(slot_id)
            if assigned_strategy is not None:
                engine.set_strategy_for_slot(slot_index, assigned_strategy)
    _apply_strategy_risk_limits_to_engine(
        engine,
        configured_slot_ids=configured_slot_ids,
        strategy_priority=strategy_priority,
        strategy_risk_budget=strategy_risk_budget,
        portfolio_risk_budget=portfolio_risk_budget,
        risk_budget_mode=risk_budget_mode,
        risk_budget_reset_daily=risk_budget_reset_daily,
        strategy_max_order_value=strategy_max_order_value,
        strategy_max_order_size=strategy_max_order_size,
        strategy_max_position_size=strategy_max_position_size,
        strategy_max_daily_loss=strategy_max_daily_loss,
        strategy_max_drawdown=strategy_max_drawdown,
        strategy_reduce_only_after_risk=strategy_reduce_only_after_risk,
        strategy_risk_cooldown_bars=strategy_risk_cooldown_bars,
    )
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
    engine.set_fill_mode(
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

    return _ConfiguredRunEngine(
        resolved_policy=resolved_policy,
        zero_volume_orders=zero_volume_orders,
    )


def _apply_run_market_model_and_risk(
    *,
    commission_policy: Any,
    config: Any,
    effective_strategy_id: Any,
    engine: Any,
    futures_rules: Any,
    kwargs: Any,
    logger: Any,
    min_commission: Any,
    normalized_global_slippage: Any,
    options_rules: Any,
    resolved_market_rules: Any,
    resolved_stamp_tax_schedule: Any,
    risk_config: Any,
    stamp_tax_rate: Any,
    transfer_fee_rate: Any,
    volume_limit_pct: Any,
) -> _RunMarketModelState:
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
    market_model_is_china = _select_market_model(
        engine,
        commission_policy=commission_policy,
        futures_rules=futures_rules,
        options_rules=options_rules,
        has_simple_only_instruments=has_simple_only_instruments,
        has_futures_instruments=has_futures_instruments,
        has_options_instruments=has_options_instruments,
        has_non_futures_instruments=has_non_futures_instruments,
    )

    # 回测与实盘都按各品种真实交易时段撮合，时段表由 sessions= 决定。
    # 无论使用 SimpleMarket 还是 ChinaMarket，都尝试使用统一佣金策略接口。
    _apply_stock_fee_policy(
        engine,
        commission_policy=commission_policy,
        stamp_tax_rate=stamp_tax_rate,
        transfer_fee_rate=transfer_fee_rate,
        min_commission=min_commission,
        stamp_tax_schedule=resolved_stamp_tax_schedule,
        logger=logger,
    )

    # Configure Execution parameters
    _apply_slippage_policy(engine, normalized_global_slippage)

    # 0 表示不限制; 任何解析出来的值都下发, 不能拿默认值当哨兵跳过 (#409)
    _apply_volume_limit(engine, volume_limit_pct)

    # 滑点后按 tick 向不利方向取整(StrategyConfig.round_fill_price, 默认关)
    _run_strategy_config = config.strategy_config if config is not None else None
    engine.set_round_fill_price(
        bool(getattr(_run_strategy_config, "round_fill_price", False))
    )

    _apply_global_fee_rules(
        engine,
        commission_policy=commission_policy,
        futures_rules=futures_rules,
        options_rules=options_rules,
        market_rules=resolved_market_rules,
        has_futures_instruments=has_futures_instruments,
        has_options_instruments=has_options_instruments,
        market_model_is_china=market_model_is_china,
        transfer_fee_rate=transfer_fee_rate,
        min_commission=min_commission,
        kwargs=kwargs,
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

    return _RunMarketModelState(
        current_risk_config=current_risk_config,
    )


def _register_run_instruments(
    *,
    all_strategy_instances: Any,
    catalog_missing_symbols: Any,
    config: Any,
    data: Any,
    data_map_for_indicators: Any,
    effective_symbols: Any,
    engine: Any,
    feed: Any,
    filtered_out_symbols: Any,
    freq: Any,
    futures_rules: Any,
    kwargs: Any,
    logger: Any,
    lot_size: Any,
    lot_size_default_source: Any,
    market_rule_resolver: Any,
    resolved_market_rules: Any,
    resolver: Any,
    slot_strategy_instances: Any,
    start_time: Any,
    strategy_instance: Any,
    symbols: Any,
    symbols_explicit: Any,
    timezone: Any,
) -> _RegisteredRunInstruments:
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

    # 品种规格与默认值(优先级: 预构建 Instrument > InstrumentConfig > 运行级默认)
    # 规则表按首个交易日查生效规则: 优先显式 start_time, 否则已加载数据最早时间戳
    run_trading_date = _resolve_first_trading_date(
        start_time, timezone, data_map_for_indicators
    )
    instrument_specs, instrument_snapshots = _register_instrument_specs(
        engine,
        symbols,
        prebuilt_instruments=prebuilt_instruments,
        inst_conf_map=inst_conf_map,
        resolver=resolver,
        market_rule_resolver=market_rule_resolver,
        futures_rules=futures_rules,
        defaults=_instrument_defaults_from_kwargs(kwargs),
        lot_size=lot_size,
        lot_size_default_source=lot_size_default_source,
        run_trading_date=run_trading_date,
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

    return _RegisteredRunInstruments(
        instrument_specs=instrument_specs,
    )


def _execute_run_and_build_result(
    *,
    all_strategy_instances: Any,
    analyzer_manager: Any,
    checked_pre_trade_checks: Any,
    commission_policy: Any,
    current_risk_config: Any,
    data_map_for_indicators: Any,
    default_days_source: Any,
    default_override: Any,
    effective_depth: Any,
    effective_strategy_id: Any,
    effective_symbols: Any,
    engine: Any,
    event_stats_snapshot: Any,
    exec_params: Any,
    history_depth: Any,
    indicator_recorder: Any,
    initial_cash: Any,
    instrument_specs: Any,
    logger: Any,
    min_commission: Any,
    normalized_global_slippage: Any,
    prepared_stream_runtime: Any,
    profile: Any,
    resolved_market_rules: Any,
    resolved_policy: Any,
    resolved_stamp_tax_schedule: Any,
    show_progress: Any,
    simulate_ticks: Any,
    slot_strategy_instances: Any,
    stamp_tax_rate: Any,
    strategy_instance: Any,
    stream_on_event: Any,
    symbols_explicit: Any,
    timezone: Any,
    transfer_fee_rate: Any,
    volume_limit_pct: Any,
    window_preload: Any,
    zero_volume_orders: Any,
    round_fill_price: Any = False,
) -> BacktestResult:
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

    # 执行时交易状态复核(#556): 按 bar 执行事件时间戳预解析不可交易标记下发引擎。
    _apply_execution_trade_state_blocks(
        engine=engine,
        market_rules=resolved_market_rules,
        data_map=data_map_for_indicators,
        timezone=timezone,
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
        _run_helpers._finalize_strategy_on_stop(
            engine=engine,
            stream_on_event=stream_on_event,
            logger=logger,
            strategy_instance=strategy_instance,
            slot_strategy_instances=slot_strategy_instances,
            all_strategy_instances=all_strategy_instances,
        )

    if not simulate_ticks:
        _warn_on_tick_never_fired(all_strategy_instances, logger)
    elif not any(s._framework_tick_seen for s in all_strategy_instances):
        logger.warning(
            "simulate_ticks=True, 但整场回测没有生成任何模拟 tick, on_tick 没有执行。"
            "只有连续竞价时段、成交量大于 0 的 K 线才生成; K 线没有区间起点时按时间戳"
            "前 1ns 判断时段, 落在集合竞价等非连续竞价时段的不生成。"
            "请传 freq=(如 freq='1min'、'1d')声明 K 线周期"
        )

    return _assemble_backtest_result(
        engine=engine,
        timezone=timezone,
        initial_cash=initial_cash,
        strategy_instance=strategy_instance,
        indicator_recorder=indicator_recorder,
        prepared_stream_runtime=prepared_stream_runtime,
        engine_summary=engine_summary,
        event_stats_snapshot=event_stats_snapshot,
        owner_strategy_id=effective_strategy_id,
        resolved_policy=resolved_policy,
        slippage_policy=normalized_global_slippage,
        volume_limit_pct=volume_limit_pct,
        commission_policy=commission_policy,
        stamp_tax_rate=stamp_tax_rate,
        stamp_tax_schedule=resolved_stamp_tax_schedule,
        market_rules=resolved_market_rules,
        broker_profile=profile,
        zero_volume_orders=zero_volume_orders,
        round_fill_price=round_fill_price,
        transfer_fee_rate=transfer_fee_rate,
        min_commission=min_commission,
        default_sellable_after_days=default_override,
        history_depth=history_depth,
        risk_config=current_risk_config,
        default_days_source=default_days_source,
        instrument_specs=instrument_specs,
        analyzer_manager=analyzer_manager,
        all_strategy_instances=all_strategy_instances,
        slot_strategy_instances=slot_strategy_instances,
        execution_param_sources=exec_params.sources,
    )
