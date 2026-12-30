"""``run_from_checkpoint`` 主流程的阶段函数.

从 :mod:`akquant.backtest.engine` 的 ``run_from_checkpoint`` 抽出的阶段函数：
按调用顺序逐步解析续跑配置、装载存档、准备数据、恢复策略与标的、配置市场模型
并执行续跑。各阶段只通过关键字参数接收原局部变量、通过 ``NamedTuple`` 返回后续
阶段要用的值，不改写原逻辑；``engine`` 继续以原名导出 ``run_from_checkpoint``。
"""

import datetime as dt_module
import os
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Union, cast

import pandas as pd

from ..akquant import AssetType, Bar, DataFeed
from ..checkpoint import _ensure_supported_schema, load_checkpoint
from ..config import RiskConfig
from ..execution_params import (
    OVERRIDE_SOURCES,
    SOURCE_BROKER_PROFILE,
    CommissionPolicy,
    SlippagePolicy,
    resolve_execution_params,
)
from ..log import get_logger, has_configured_handler, register_logger
from ..normalize import coerce_to_pandas, dataframe_to_arrays, to_indicator_frame
from ..order_rules import MarketRulesResolver
from ..pre_trade import validate_pre_trade_checks
from ..risk import apply_risk_config
from ..rules import (
    BrokerProfile,
    CNFuturesRules,
    CNOptionsRules,
    MarketRulesConfig,
    find_rule_table,
)
from ..rules.models import UNSET, InstrumentSpec, RuleSource
from ..rules.resolver import InstrumentRuleResolver
from ..rules.tables.cn_stock import CNStockPriceLimitTable
from ..sessions_config import build_session_resolver, normalize_sessions
from ..sessions_config import normalize_trading_calendar as _normalize_trading_calendar
from ..sessions_config import parse_asset_type_name as _parse_asset_type_name
from ..strategy import Strategy, ensure_run_info_untampered
from ..strategy.framework_hooks import configure_engine_lifecycle_dispatch
from ..strategy.run_info import freeze_run_info
from ..strategy.runtime_config import apply_strategy_runtime_config
from ..strategy.window import (
    configure_engine_window_subscriptions,
    freeze_window_subscriptions,
)
from ..trading_rules import (
    SOURCE_CHECKPOINT,
    SOURCE_EXPLICIT_DEFAULT,
    SOURCE_MARKET_DEFAULT,
    validate_default_sellable_after_days,
)
from . import _run_helpers
from ._config_helpers import (
    _apply_market_rules_config,
    _broker_profile_defaults,
    _explicit_price_limit_maps_from_config,
    _explicit_validation_switch_symbols_from_config,
    _reject_removed_run_args,
    _resolve_broker_profile,
    _resolve_market_rules_arg,
    _resolve_zero_volume_orders,
    _resolver_defaults,
)
from ._data_loading import _is_data_feed_adapter, _load_data_map_from_adapter
from ._date_rewrite import (
    _arrays_interval_starts,
    _DateOnlyRewriter,
    _ensure_feed_sorted,
    _feed_event_index,
    _fill_feed_interval_starts,
    _filter_datetime_index_frame_by_runtime_window,
    _parse_bar_period,
    _rewrite_date_only_bars,
    _rewrite_date_only_frame,
    _StampedDailyInferrer,
)
from ._engine_fee_setup import (
    _apply_global_fee_rules,
    _apply_slippage_policy,
    _apply_stock_fee_policy,
    _apply_volume_limit,
    _select_market_model,
)
from ._execution_policy import (
    _LEGACY_FILL_POLICY_DICT_MSG,
    ResolvedExecutionPolicy,
    _raise_if_legacy_execution_policy_used,
    _resolve_execution_policy,
)
from ._instrument_helpers import _EXPLICIT_OR_CHECKPOINT_SOURCES, _effective_asset_type
from ._instrument_registration import (
    _instrument_defaults_from_kwargs,
    _register_instrument_specs,
)
from ._price_limits import (
    _handle_price_limit_missing,
    _maybe_derive_price_limit_columns,
    _symbols_with_limit_columns,
)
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
    _attach_indicator_recorder,
    _attach_notify_emitter,
    _attach_result_runtime_metadata,
    _build_resolved_backtest_config,
    _prime_framework_cross_section_timers,
)
from ._runtime_helpers import (
    _reject_simulated_tick_checkpoint,
    _resolve_first_trading_date,
    _should_prepare_precomputed_indicators,
    _warn_on_tick_never_fired,
    _warn_unmatched_instrument_config,
)
from ._session_helpers import (
    _attach_prestart_account_view,
    _build_session_asset_type_of,
    _build_session_trading_days,
    _build_session_underlying_of,
    _merge_saved_session_config,
    _resolve_resume_risk_config,
    _resolve_resume_timezone,
    _saved_session_asset_types,
    _saved_session_underlyings,
    _sorted_event_index,
)
from ._strategy_args import _merge_symbol_whitelist_sources, _resolve_effective_symbols
from ._strategy_factory import _build_strategy_instance
from ._stream_runtime import _prepare_stream_runtime
from .fill_mode import FillMode
from .result import BacktestResult


class _ResumeSetup(NamedTuple):
    calendar_days: Any
    checked_pre_trade_checks: Any
    effective_symbols: Any
    event_stats_snapshot: Any
    fill_policy_override: Any
    frozen_run_info: Any
    has_fill_policy_override: Any
    indicator_stream_emitter: Any
    logger: Any
    portfolio_risk_budget: Any
    prepared_stream_runtime: Any
    raw_symbols_arg: Any
    risk_budget_mode: Any
    risk_budget_reset_daily: Any
    session_asset_type_of: Any
    session_conf_map: Any
    session_map: Any
    session_prebuilt: Any
    session_underlying_of: Any
    strategies_by_slot: Any
    strategy_commission: Any
    strategy_config: Any
    strategy_fill_policy: Any
    strategy_id: Any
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
    symbols_explicit: Any


class _ResumeCheckpoint(NamedTuple):
    activate_resume_symbols: Any
    bar_period: Any
    calendar_days: Any
    daily_inferrer: Any
    date_only_rewriter: Any
    engine: Any
    profile_explicit: Any
    restored_backtest_config: Any
    restored_spec_map: Any
    resume_broker_profile: Any
    resume_futures_rules: Any
    resume_market_rule_resolver: Any
    resume_market_rules: Any
    resume_options_rules: Any
    session_map: Any
    session_resolver: Any
    strategy_instance: Any
    timezone_name: Any


class _ResumeDataFrame(NamedTuple):
    data: Any
    data_map_for_indicators: Any
    feed: Any
    filtered_out_symbols: Any


class _ResumeFeed(NamedTuple):
    feed: Any


class _RestoredResumeStrategies(NamedTuple):
    configured_slot_ids: Any
    effective_strategy_id: Any
    indicator_recorder: Any
    slot_strategy_instances: Any


class _ResumeRuntime(NamedTuple):
    all_strategy_instances: Any
    restored_cash: Any
    resume_risk_config: Any


class _ResumeInstrumentInputs(NamedTuple):
    default_days_source: Any
    default_override: Any
    existing_instrument_snapshots: Any
    inst_conf_map: Any
    lot_size: Any
    lot_size_default_source: Any
    prebuilt_instruments: Any
    price_limit_table: Any
    symbols_to_add: Any


class _RegisteredResumeInstruments(NamedTuple):
    instrument_specs: Any
    min_commission: Any
    normalized_global_slippage: Any
    resolved_commission_policy: Any
    resolved_stamp_tax_schedule: Any
    resume_exec_params: Any
    stamp_tax: Any
    transfer_fee: Any
    warm_start_instrument_snapshots: Any
    warm_start_volume_limit: Any


class _ConfiguredResumeMarket(NamedTuple):
    resolved_policy_warm_start: Any
    resume_zero_volume_orders: Any
    resume_round_fill_price: Any


class _StartedResumeStrategies(NamedTuple):
    whitelist_symbols: Any


def _resolve_resume_setup(
    *,
    config: Any,
    kwargs: Any,
    on_event: Any,
    portfolio_risk_budget: Any,
    pre_trade_checks: Any,
    risk_budget_mode: Any,
    risk_budget_reset_daily: Any,
    run_info: Any,
    sessions: Any,
    strategies_by_slot: Any,
    strategy_commission: Any,
    strategy_fill_policy: Any,
    strategy_id: Any,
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
    symbols: Any,
    trading_calendar: Any,
) -> _ResumeSetup:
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
    # 交易时段表与交易日历的归一(同 run_backtest)；时段/时区的取值校验在
    # 载入存档、合并存档配置后的 SessionResolver 构造处完成(此处不提前构造,
    # 避免用尚未解析的时区建一个随即丢弃的解析器)。
    calendar_days = _normalize_trading_calendar(trading_calendar)
    session_map = normalize_sessions(sessions)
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

    return _ResumeSetup(
        calendar_days=calendar_days,
        checked_pre_trade_checks=checked_pre_trade_checks,
        effective_symbols=effective_symbols,
        event_stats_snapshot=event_stats_snapshot,
        fill_policy_override=fill_policy_override,
        frozen_run_info=frozen_run_info,
        has_fill_policy_override=has_fill_policy_override,
        indicator_stream_emitter=indicator_stream_emitter,
        logger=logger,
        portfolio_risk_budget=portfolio_risk_budget,
        prepared_stream_runtime=prepared_stream_runtime,
        raw_symbols_arg=raw_symbols_arg,
        risk_budget_mode=risk_budget_mode,
        risk_budget_reset_daily=risk_budget_reset_daily,
        session_asset_type_of=session_asset_type_of,
        session_conf_map=session_conf_map,
        session_map=session_map,
        session_prebuilt=session_prebuilt,
        session_underlying_of=session_underlying_of,
        strategies_by_slot=strategies_by_slot,
        strategy_commission=strategy_commission,
        strategy_config=strategy_config,
        strategy_fill_policy=strategy_fill_policy,
        strategy_id=strategy_id,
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
        symbols_explicit=symbols_explicit,
    )


def _load_resume_checkpoint(
    *,
    broker_profile: Any,
    calendar_days: Any,
    checkpoint_path: Any,
    config: Any,
    kwargs: Any,
    logger: Any,
    market_rules: Any,
    session_asset_type_of: Any,
    session_conf_map: Any,
    session_map: Any,
    session_prebuilt: Any,
    session_underlying_of: Any,
    stop_flag: Any,
) -> _ResumeCheckpoint:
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
    engine.set_timezone_name(timezone_name)
    session_map, calendar_days = _merge_saved_session_config(
        engine, session_map, calendar_days, logger
    )
    session_resolver = build_session_resolver(session_map, calendar_days, timezone_name)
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

    return _ResumeCheckpoint(
        activate_resume_symbols=activate_resume_symbols,
        bar_period=bar_period,
        calendar_days=calendar_days,
        daily_inferrer=daily_inferrer,
        date_only_rewriter=date_only_rewriter,
        engine=engine,
        profile_explicit=profile_explicit,
        restored_backtest_config=restored_backtest_config,
        restored_spec_map=restored_spec_map,
        resume_broker_profile=resume_broker_profile,
        resume_futures_rules=resume_futures_rules,
        resume_market_rule_resolver=resume_market_rule_resolver,
        resume_market_rules=resume_market_rules,
        resume_options_rules=resume_options_rules,
        session_map=session_map,
        session_resolver=session_resolver,
        strategy_instance=strategy_instance,
        timezone_name=timezone_name,
    )


def _prepare_resume_data_frame(
    *,
    config: Any,
    data: Any,
    raw_symbols_arg: Any,
    restored_spec_map: Any,
    resume_market_rule_resolver: Any,
    resume_market_rules: Any,
    timezone_name: Any,
) -> _ResumeDataFrame:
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

    return _ResumeDataFrame(
        data=data,
        data_map_for_indicators=data_map_for_indicators,
        feed=feed,
        filtered_out_symbols=filtered_out_symbols,
    )


def _build_resume_feed(
    *,
    activate_resume_symbols: Any,
    bar_period: Any,
    daily_inferrer: Any,
    data: Any,
    data_map_for_indicators: Any,
    date_only_rewriter: Any,
    effective_symbols: Any,
    filtered_out_symbols: Any,
    kwargs: Any,
    logger: Any,
    timezone_name: Any,
) -> _ResumeFeed:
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

    return _ResumeFeed(
        feed=feed,
    )


def _restore_resume_strategies(
    *,
    engine: Any,
    frozen_run_info: Any,
    indicator_recorder: Any,
    indicator_stream_emitter: Any,
    logger: Any,
    prepared_stream_runtime: Any,
    strategies_by_slot: Any,
    strategy_commission: Any,
    strategy_fill_policy: Any,
    strategy_id: Any,
    strategy_instance: Any,
    strategy_slippage: Any,
) -> _RestoredResumeStrategies:
    restored_strategy_id = str(
        getattr(strategy_instance, "_owner_strategy_id", "") or ""
    ).strip()
    restored_engine_strategy_id = str(engine.get_default_strategy_id() or "").strip()
    effective_strategy_id = (
        str(strategy_id).strip()
        if strategy_id is not None and str(strategy_id).strip()
        else restored_strategy_id or restored_engine_strategy_id or "_default"
    )
    restored_slot_ids: List[str] = []
    try:
        slot_ids = engine.get_strategy_slot_ids()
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
    # fill_policy/slippage/commission_rate(见 strategy/trading_api.py 里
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

    if configured_slot_ids:
        engine.set_strategy_slots(configured_slot_ids)
    engine.set_default_strategy_id(effective_strategy_id)
    for slot_index, slot_id in enumerate(configured_slot_ids):
        assigned_strategy: Strategy
        if slot_id == effective_strategy_id:
            assigned_strategy = strategy_instance
        else:
            assigned_strategy = slot_strategy_instances.get(slot_id, strategy_instance)
        engine.set_strategy_for_slot(slot_index, assigned_strategy)

    return _RestoredResumeStrategies(
        configured_slot_ids=configured_slot_ids,
        effective_strategy_id=effective_strategy_id,
        indicator_recorder=indicator_recorder,
        slot_strategy_instances=slot_strategy_instances,
    )


def _attach_resume_runtime(
    *,
    config: Any,
    configured_slot_ids: Any,
    data_map_for_indicators: Any,
    effective_strategy_id: Any,
    engine: Any,
    feed: Any,
    kwargs: Any,
    logger: Any,
    portfolio_risk_budget: Any,
    restored_backtest_config: Any,
    risk_budget_mode: Any,
    risk_budget_reset_daily: Any,
    runtime_config_override: Any,
    session_resolver: Any,
    slot_strategy_instances: Any,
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
    strategy_runtime_config: Any,
    timezone_name: Any,
) -> _ResumeRuntime:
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

    return _ResumeRuntime(
        all_strategy_instances=all_strategy_instances,
        restored_cash=restored_cash,
        resume_risk_config=resume_risk_config,
    )


def _collect_resume_instrument_inputs(
    *,
    config: Any,
    data: Any,
    data_map_for_indicators: Any,
    kwargs: Any,
    restored_backtest_config: Any,
    resume_broker_profile: Any,
    resume_market_rules: Any,
    strategy_instance: Any,
) -> _ResumeInstrumentInputs:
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

    existing_instrument_snapshots = dict(
        getattr(strategy_instance, "_instrument_snapshots", {})
    )
    price_limit_table = (
        resume_market_rules.price_limit_table or CNStockPriceLimitTable()
    )

    return _ResumeInstrumentInputs(
        default_days_source=default_days_source,
        default_override=default_override,
        existing_instrument_snapshots=existing_instrument_snapshots,
        inst_conf_map=inst_conf_map,
        lot_size=lot_size,
        lot_size_default_source=lot_size_default_source,
        prebuilt_instruments=prebuilt_instruments,
        price_limit_table=price_limit_table,
        symbols_to_add=symbols_to_add,
    )


def _register_resume_instruments(
    *,
    all_strategy_instances: Any,
    commission_policy: Any,
    data: Any,
    data_map_for_indicators: Any,
    default_override: Any,
    engine: Any,
    existing_instrument_snapshots: Any,
    inst_conf_map: Any,
    kwargs: Any,
    logger: Any,
    lot_size: Any,
    lot_size_default_source: Any,
    prebuilt_instruments: Any,
    price_limit_table: Any,
    profile_explicit: Any,
    restored_backtest_config: Any,
    restored_spec_map: Any,
    resume_broker_profile: Any,
    resume_futures_rules: Any,
    resume_market_rule_resolver: Any,
    resume_market_rules: Any,
    strategy_config: Any,
    symbols_to_add: Any,
    timezone_name: Any,
) -> _RegisteredResumeInstruments:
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
    # 优先级（与 run_backtest / run_live 共用 resolve_execution_params）：
    # 显式入参 > 本次显式 broker_profile > config.strategy_config >
    # checkpoint 存档 > 默认；继承自存档的 broker_profile 属存档层，只作存档
    # 缺项时的兜底。
    resume_exec_params = resolve_execution_params(
        commission_policy=commission_policy,
        commission_rate=kwargs.get("commission_rate"),
        stamp_tax_rate=kwargs.get("stamp_tax_rate"),
        stamp_tax_schedule=kwargs.get("stamp_tax_schedule"),
        transfer_fee_rate=kwargs.get("transfer_fee_rate"),
        min_commission=kwargs.get("min_commission"),
        slippage=kwargs.get("slippage"),
        volume_limit_pct=kwargs.get("volume_limit_pct"),
        broker_profile=resume_broker_profile,
        broker_profile_explicit=profile_explicit,
        strategy_config=strategy_config,
        restored=restored_backtest_config,
        logger=logger,
        scope="Global",
    )
    resolved_commission_policy = cast(
        CommissionPolicy, resume_exec_params.commission_policy
    )
    resume_commission_rate = resume_exec_params.commission_rate
    stamp_tax = resume_exec_params.stamp_tax_rate
    resolved_stamp_tax_schedule = list(resume_exec_params.stamp_tax_schedule)
    transfer_fee = resume_exec_params.transfer_fee_rate
    min_commission = resume_exec_params.min_commission
    normalized_global_slippage = cast(SlippagePolicy, resume_exec_params.slippage)
    warm_start_volume_limit = resume_exec_params.volume_limit_pct
    resume_explicit_defaults: Dict[str, Any] = resume_exec_params.explicit_defaults
    # 本次入参/显式模板/StrategyConfig 解析出的字段覆盖存档里的品种级规格；
    # 继承自存档的模板与存档值本身不覆盖。
    resume_override_fields: set[str] = {
        field
        for field, source in resume_exec_params.sources.items()
        if source in OVERRIDE_SOURCES
        and (source != SOURCE_BROKER_PROFILE or profile_explicit)
    }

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
            round_fill_price=bool(getattr(strategy_config, "round_fill_price", False)),
            explicit_defaults=resume_explicit_defaults,
        ),
    )
    instrument_specs, warm_start_instrument_snapshots = _register_instrument_specs(
        engine,
        sorted(symbols_to_add),
        prebuilt_instruments=prebuilt_instruments,
        inst_conf_map=inst_conf_map,
        resolver=resume_resolver,
        market_rule_resolver=resume_market_rule_resolver,
        futures_rules=resume_futures_rules,
        defaults=_instrument_defaults_from_kwargs(kwargs),
        lot_size=lot_size,
        lot_size_default_source=lot_size_default_source,
        run_trading_date=run_trading_date,
        restored_spec_map=restored_spec_map,
        resume_market_rules=resume_market_rules,
        keep_broker_profile=profile_explicit,
        override_fields=resume_override_fields,
        logger=logger,
        log_checkpoint=True,
        include_market=True,
    )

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

    return _RegisteredResumeInstruments(
        instrument_specs=instrument_specs,
        min_commission=min_commission,
        normalized_global_slippage=normalized_global_slippage,
        resolved_commission_policy=resolved_commission_policy,
        resolved_stamp_tax_schedule=resolved_stamp_tax_schedule,
        resume_exec_params=resume_exec_params,
        stamp_tax=stamp_tax,
        transfer_fee=transfer_fee,
        warm_start_instrument_snapshots=warm_start_instrument_snapshots,
        warm_start_volume_limit=warm_start_volume_limit,
    )


def _configure_resume_market_and_fees(
    *,
    all_strategy_instances: Any,
    config: Any,
    engine: Any,
    existing_instrument_snapshots: Any,
    fill_policy_override: Any,
    has_fill_policy_override: Any,
    inst_conf_map: Any,
    instrument_specs: Any,
    kwargs: Any,
    logger: Any,
    min_commission: Any,
    normalized_global_slippage: Any,
    resolved_commission_policy: Any,
    resolved_stamp_tax_schedule: Any,
    restored_backtest_config: Any,
    restored_cash: Any,
    resume_futures_rules: Any,
    resume_market_rules: Any,
    resume_options_rules: Any,
    slot_strategy_instances: Any,
    stamp_tax: Any,
    strategy_instance: Any,
    stream_batch_size: Any,
    stream_equity_interval: Any,
    stream_error_mode: Any,
    stream_max_buffer: Any,
    stream_mode: Any,
    stream_on_event: Any,
    stream_progress_interval: Any,
    transfer_fee: Any,
    warm_start_instrument_snapshots: Any,
    warm_start_volume_limit: Any,
) -> _ConfiguredResumeMarket:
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
    market_model_is_china = _select_market_model(
        engine,
        commission_policy=resolved_commission_policy,
        futures_rules=resume_futures_rules,
        options_rules=resume_options_rules,
        has_simple_only_instruments=has_simple_only_instruments,
        has_futures_instruments=has_futures_instruments,
        has_options_instruments=has_options_instruments,
        has_non_futures_instruments=has_non_futures_instruments,
    )

    _apply_stock_fee_policy(
        engine,
        commission_policy=resolved_commission_policy,
        stamp_tax_rate=stamp_tax,
        transfer_fee_rate=transfer_fee,
        min_commission=min_commission,
        stamp_tax_schedule=resolved_stamp_tax_schedule,
        logger=logger,
        log_resume=True,
    )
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
    _apply_global_fee_rules(
        engine,
        commission_policy=resolved_commission_policy,
        futures_rules=resume_futures_rules,
        options_rules=resume_options_rules,
        market_rules=resume_market_rules,
        has_futures_instruments=has_futures_instruments,
        has_options_instruments=has_options_instruments,
        market_model_is_china=market_model_is_china,
        transfer_fee_rate=transfer_fee,
        min_commission=min_commission,
        kwargs=kwargs,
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
    _apply_slippage_policy(engine, normalized_global_slippage)

    _apply_volume_limit(engine, warm_start_volume_limit)

    # 滑点后按 tick 取整: 引擎状态不保留, 续跑须与 run_backtest 一样重新下发。
    # 本次 config.strategy_config 优先, 否则沿用存档值。
    _resume_strategy_config = config.strategy_config if config is not None else None
    if _resume_strategy_config is not None:
        resume_round_fill_price = bool(
            getattr(_resume_strategy_config, "round_fill_price", False)
        )
    else:
        resume_round_fill_price = bool(
            restored_backtest_config.get("round_fill_price", False)
        )
    engine.set_round_fill_price(resume_round_fill_price)

    restored_initial_market_value = float(restored_cash)
    try:
        account_metrics = engine.get_account_metrics()
        if isinstance(account_metrics, tuple) and len(account_metrics) >= 1:
            restored_initial_market_value = float(account_metrics[0])
    except Exception:
        restored_initial_market_value = float(restored_cash)
    engine.set_initial_cash_reference(restored_initial_market_value)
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
        engine.set_fill_mode(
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

    return _ConfiguredResumeMarket(
        resolved_policy_warm_start=resolved_policy_warm_start,
        resume_zero_volume_orders=resume_zero_volume_orders,
        resume_round_fill_price=resume_round_fill_price,
    )


def _start_resume_strategies(
    *,
    all_strategy_instances: Any,
    config: Any,
    effective_symbols: Any,
    engine: Any,
    logger: Any,
    slot_strategy_instances: Any,
    strategy_instance: Any,
    symbols_explicit: Any,
) -> _StartedResumeStrategies:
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

    return _StartedResumeStrategies(
        whitelist_symbols=whitelist_symbols,
    )


def _warn_and_prepare_resume_indicators(
    *,
    all_strategy_instances: Any,
    config: Any,
    data_map_for_indicators: Any,
    filtered_out_symbols: Any,
    logger: Any,
    slot_strategy_instances: Any,
    strategy_instance: Any,
    symbols_explicit: Any,
    whitelist_symbols: Any,
) -> None:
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


def _run_resume_engine_and_build_result(
    *,
    all_strategy_instances: Any,
    checked_pre_trade_checks: Any,
    default_days_source: Any,
    default_override: Any,
    effective_strategy_id: Any,
    engine: Any,
    event_stats_snapshot: Any,
    indicator_recorder: Any,
    instrument_specs: Any,
    logger: Any,
    min_commission: Any,
    normalized_global_slippage: Any,
    prepared_stream_runtime: Any,
    resolved_commission_policy: Any,
    resolved_policy_warm_start: Any,
    resolved_stamp_tax_schedule: Any,
    restored_backtest_config: Any,
    restored_cash: Any,
    restored_spec_map: Any,
    resume_broker_profile: Any,
    resume_exec_params: Any,
    resume_market_rules: Any,
    resume_risk_config: Any,
    resume_round_fill_price: Any,
    resume_zero_volume_orders: Any,
    show_progress: Any,
    slot_strategy_instances: Any,
    stamp_tax: Any,
    strategy_instance: Any,
    stream_on_event: Any,
    timezone_name: Any,
    transfer_fee: Any,
    warm_start_volume_limit: Any,
) -> BacktestResult:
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
        _run_helpers._finalize_strategy_on_stop(
            engine=engine,
            stream_on_event=stream_on_event,
            logger=logger,
            strategy_instance=strategy_instance,
            slot_strategy_instances=slot_strategy_instances,
            all_strategy_instances=all_strategy_instances,
        )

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
        round_fill_price=resume_round_fill_price,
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
        execution_param_sources=resume_exec_params.sources,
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
