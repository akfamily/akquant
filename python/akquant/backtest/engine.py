import os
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
    Union,
)

import pandas as pd

from ..akquant import (
    AssetType,
    Bar,
    DataFeed,
    Engine,
    StopFlag,
    Tick,
)
from ..analyzer_plugin import AnalyzerPlugin
from ..config import (
    BacktestConfig,
    RiskConfig,
)
from ..execution_params import (
    CommissionPolicy,
    SlippageInput,
)
from ..execution_params import (
    _normalize_commission_policy as _normalize_commission_policy,
)
from ..execution_params import (
    _normalize_slippage_policy as _normalize_slippage_policy,
)
from ..execution_params import (
    _normalize_stamp_tax_schedule as _normalize_stamp_tax_schedule,
)
from ..feed_adapter import DataFeedAdapter
from ..indicator_recording import (
    IndicatorSink,
)
from ..indicator_script import Indicator
from ..log import get_logger as get_logger
from ..order_rules import MarketRulesResolver
from ..pre_trade import PreTradeCheck, validate_pre_trade_checks
from ..rules import (
    BrokerProfile,
    CNFuturesRules,
    CNOptionsRules,
    MarketRulesConfig,
    find_rule_table,
)
from ..sessions_config import (
    SessionsArg,
    normalize_trading_calendar,
    parse_asset_type_name,
)
from ..strategy import (
    Strategy,
    StrategyRuntimeConfig,
)
from ..strategy.framework_hooks import (
    collect_cross_section_timer_entries,
)
from ..strategy.run_info import (
    freeze_run_info,
    reject_context_keys_shadowing_internals,
    reject_framework_context_keys,
)
from . import (
    _backtest_pipeline,
    _checkpoint_pipeline,
    _config_helpers,
    _data_loading,
    _date_rewrite,
    _engine_fee_setup,
    _execution_policy,
    _instrument_helpers,
    _instrument_registration,
    _option_helpers,
    _price_limits,
    _rule_dispatch,
    _run_helpers,
    _runtime_helpers,
    _session_helpers,
    _strategy_args,
    _strategy_factory,
    _stream_runtime,
)
from ._rule_dispatch import FillPolicy
from .fill_mode import FillMode
from .result import BacktestResult

_index_to_local_trading_days = _date_rewrite._index_to_local_trading_days
_parse_runtime_boundary_timestamp = _date_rewrite._parse_runtime_boundary_timestamp
_boundary_timestamp_to_utc_ns = _date_rewrite._boundary_timestamp_to_utc_ns
_filter_datetime_index_frame_by_runtime_window = (
    _date_rewrite._filter_datetime_index_frame_by_runtime_window
)
_EPOCH_DATE = _date_rewrite._EPOCH_DATE
_UNITS_PER_DAY = _date_rewrite._UNITS_PER_DAY
_local_wall_units = _date_rewrite._local_wall_units
_is_local_midnight = _date_rewrite._is_local_midnight
_local_midnight_only = _date_rewrite._local_midnight_only
_aware_first_not_local_midnight = _date_rewrite._aware_first_not_local_midnight
_activate_session_symbols = _date_rewrite._activate_session_symbols
_next_local_midnights_ns = _date_rewrite._next_local_midnights_ns
_date_only_close_ns = _date_rewrite._date_only_close_ns
_DateOnlyRewriter = _date_rewrite._DateOnlyRewriter
_INTERVAL_UNKNOWN = _date_rewrite._INTERVAL_UNKNOWN
_ONE_DAY_NS = _date_rewrite._ONE_DAY_NS
_DAILY_GAP_MIN_NS = _date_rewrite._DAILY_GAP_MIN_NS
_StampedDailyInferrer = _date_rewrite._StampedDailyInferrer
_BarPeriod = _date_rewrite._BarPeriod
_calendar_interval_starts = _date_rewrite._calendar_interval_starts
_bar_interval_starts = _date_rewrite._bar_interval_starts
_masked_interval_starts = _date_rewrite._masked_interval_starts
_ensure_feed_sorted = _date_rewrite._ensure_feed_sorted
_fill_feed_interval_starts = _date_rewrite._fill_feed_interval_starts
_feed_event_index = _date_rewrite._feed_event_index
_arrays_interval_starts = _date_rewrite._arrays_interval_starts
_BAR_FREQ_PATTERN = _date_rewrite._BAR_FREQ_PATTERN
_BAR_FREQ_UNITS = _date_rewrite._BAR_FREQ_UNITS
_parse_bar_period = _date_rewrite._parse_bar_period
_rewrite_date_only_utc = _date_rewrite._rewrite_date_only_utc
_frame_time_source = _date_rewrite._frame_time_source
_to_utc_index = _date_rewrite._to_utc_index
_replace_frame_times = _date_rewrite._replace_frame_times
_rewrite_date_only_frame = _date_rewrite._rewrite_date_only_frame
_rewrite_date_only_multi_symbol_frame = (
    _date_rewrite._rewrite_date_only_multi_symbol_frame
)
_with_interval_start = _date_rewrite._with_interval_start
_rewrite_date_only_bars = _date_rewrite._rewrite_date_only_bars
rewrite_date_only_bars_for_session = _date_rewrite.rewrite_date_only_bars_for_session
_EXPLICIT_INSTRUMENT_SOURCES = _instrument_helpers._EXPLICIT_INSTRUMENT_SOURCES
_EXPLICIT_OR_CHECKPOINT_SOURCES = _instrument_helpers._EXPLICIT_OR_CHECKPOINT_SOURCES
_effective_asset_type = _instrument_helpers._effective_asset_type
_default_tick_size_for_asset_type = (
    _instrument_helpers._default_tick_size_for_asset_type
)
_load_backtest_data = _data_loading._load_backtest_data
_is_data_feed_adapter = _data_loading._is_data_feed_adapter
_load_data_map_from_adapter = _data_loading._load_data_map_from_adapter
_register_instrument_specs = _instrument_registration._register_instrument_specs
_instrument_defaults_from_kwargs = (
    _instrument_registration._instrument_defaults_from_kwargs
)

_select_market_model = _engine_fee_setup._select_market_model
_apply_stock_fee_policy = _engine_fee_setup._apply_stock_fee_policy
_apply_slippage_policy = _engine_fee_setup._apply_slippage_policy
_apply_volume_limit = _engine_fee_setup._apply_volume_limit
_apply_global_fee_rules = _engine_fee_setup._apply_global_fee_rules
_handle_price_limit_missing = _price_limits._handle_price_limit_missing
_symbols_with_limit_columns = _price_limits._symbols_with_limit_columns
_frame_has_limit_values = _price_limits._frame_has_limit_values
_tick_size_map_from_config = _price_limits._tick_size_map_from_config
_derive_frame_price_limits = _price_limits._derive_frame_price_limits
_fill_limit_columns = _price_limits._fill_limit_columns
_maybe_derive_price_limit_columns = _price_limits._maybe_derive_price_limit_columns
_apply_strategy_config_overrides = _rule_dispatch._apply_strategy_config_overrides
_validate_strategy_risk_inputs = _rule_dispatch._validate_strategy_risk_inputs
_normalize_strategy_fill_policy_map = _rule_dispatch._normalize_strategy_fill_policy_map
_normalize_strategy_slippage_map = _rule_dispatch._normalize_strategy_slippage_map
_apply_fund_fee_rules = _rule_dispatch._apply_fund_fee_rules
_apply_option_market_rules = _rule_dispatch._apply_option_market_rules
_apply_futures_global_fee_policy = _rule_dispatch._apply_futures_global_fee_policy
_apply_option_fee_rules = _rule_dispatch._apply_option_fee_rules
_apply_instrument_overrides = _rule_dispatch._apply_instrument_overrides
_normalize_strategy_commission_map = _rule_dispatch._normalize_strategy_commission_map
_restored_checkpoint_source = _rule_dispatch._restored_checkpoint_source
_apply_checkpoint_spec = _rule_dispatch._apply_checkpoint_spec
_apply_strategy_risk_limits_to_engine = (
    _rule_dispatch._apply_strategy_risk_limits_to_engine
)
_extract_strategy_log_context = _rule_dispatch._extract_strategy_log_context
_build_backtest_log_extra = _rule_dispatch._build_backtest_log_extra
_CHECKPOINT_DISPATCH_FIELDS = _rule_dispatch._CHECKPOINT_DISPATCH_FIELDS
_CHECKPOINT_EXPLICIT_SOURCES = _rule_dispatch._CHECKPOINT_EXPLICIT_SOURCES
_build_strategy_instance = _strategy_factory._build_strategy_instance
FunctionalStrategy = _strategy_factory.FunctionalStrategy
instantiate_strategy = _strategy_factory.instantiate_strategy

_should_prepare_precomputed_indicators = (
    _runtime_helpers._should_prepare_precomputed_indicators
)
_resolve_incremental_indicator_warmup_depth = (
    _runtime_helpers._resolve_incremental_indicator_warmup_depth
)
_resolve_runtime_warmup_depth = _runtime_helpers._resolve_runtime_warmup_depth
_to_active_start_time_ns = _runtime_helpers._to_active_start_time_ns
_resolve_first_trading_date = _runtime_helpers._resolve_first_trading_date
_coerce_analyzer_plugins = _runtime_helpers._coerce_analyzer_plugins
_warn_unmatched_instrument_config = _runtime_helpers._warn_unmatched_instrument_config
_warn_on_tick_never_fired = _runtime_helpers._warn_on_tick_never_fired
_reject_simulated_tick_checkpoint = _runtime_helpers._reject_simulated_tick_checkpoint
_clear_pre_trade_checks = _runtime_helpers._clear_pre_trade_checks
_sell_odd_lot_exempt_for = _runtime_helpers._sell_odd_lot_exempt_for
_resolve_config_spec = _runtime_helpers._resolve_config_spec

_resolve_broker_profile = _config_helpers._resolve_broker_profile
_broker_profile_defaults = _config_helpers._broker_profile_defaults
_resolver_defaults = _config_helpers._resolver_defaults
_apply_market_rules_config = _config_helpers._apply_market_rules_config
_reject_removed_run_args = _config_helpers._reject_removed_run_args
_resolve_market_rules_arg = _config_helpers._resolve_market_rules_arg
_explicit_price_limit_maps_from_config = (
    _config_helpers._explicit_price_limit_maps_from_config
)
_explicit_false_validation_switch = _config_helpers._explicit_false_validation_switch
_explicit_validation_switch_symbols_from_config = (
    _config_helpers._explicit_validation_switch_symbols_from_config
)
_resolve_zero_volume_orders = _config_helpers._resolve_zero_volume_orders
_apply_futures_rules_config = _config_helpers._apply_futures_rules_config
_REMOVED_RUN_ARGS = _config_helpers._REMOVED_RUN_ARGS

_attach_result_runtime_metadata = _run_helpers._attach_result_runtime_metadata
_assemble_backtest_result = _run_helpers._assemble_backtest_result
_build_resolved_backtest_config = _run_helpers._build_resolved_backtest_config
_attach_indicator_recorder = _run_helpers._attach_indicator_recorder
_attach_notify_emitter = _run_helpers._attach_notify_emitter
_finalize_strategy_on_stop = _run_helpers._finalize_strategy_on_stop

ResolvedExecutionPolicy = _execution_policy.ResolvedExecutionPolicy
_SUPPORTED_FILL_TEMPORAL = _execution_policy._SUPPORTED_FILL_TEMPORAL
_RUNTIME_EXECUTION_MODE = _execution_policy._RUNTIME_EXECUTION_MODE
_RUNTIME_MODE_NEXT_OPEN = _execution_policy._RUNTIME_MODE_NEXT_OPEN
_RUNTIME_MODE_CURRENT_CLOSE = _execution_policy._RUNTIME_MODE_CURRENT_CLOSE
_RUNTIME_MODE_NEXT_CLOSE = _execution_policy._RUNTIME_MODE_NEXT_CLOSE
_RUNTIME_MODE_NEXT_AVERAGE = _execution_policy._RUNTIME_MODE_NEXT_AVERAGE
_RUNTIME_MODE_NEXT_HIGH_LOW_MID = _execution_policy._RUNTIME_MODE_NEXT_HIGH_LOW_MID
_basis_offset_to_mode = _execution_policy._basis_offset_to_mode
_resolve_execution_policy = _execution_policy._resolve_execution_policy
_raise_if_legacy_execution_policy_used = (
    _execution_policy._raise_if_legacy_execution_policy_used
)

BacktestStreamEvent = _stream_runtime.BacktestStreamEvent
PreparedStreamRuntime = _stream_runtime.PreparedStreamRuntime
_parse_positive_int_option = _stream_runtime._parse_positive_int_option
_parse_stream_error_mode = _stream_runtime._parse_stream_error_mode
_parse_stream_mode = _stream_runtime._parse_stream_mode
_noop_stream_event_handler = _stream_runtime._noop_stream_event_handler
_prepare_stream_runtime = _stream_runtime._prepare_stream_runtime

_normalize_symbols_argument = _strategy_args._normalize_symbols_argument
_resolve_effective_symbols = _strategy_args._resolve_effective_symbols
_merge_symbol_whitelist_sources = _strategy_args._merge_symbol_whitelist_sources
_strategy_param_field_names = _strategy_args._strategy_param_field_names
_strategy_own_init_arg_names = _strategy_args._strategy_own_init_arg_names
_accepts_strategy_kwarg = _strategy_args._accepts_strategy_kwarg
_ENGINE_KWARG_NAMES = _strategy_args._ENGINE_KWARG_NAMES
_MISPLACED_KWARG_HINTS = _strategy_args._MISPLACED_KWARG_HINTS
_misplaced_kwarg_hint = _strategy_args._misplaced_kwarg_hint
_split_strategy_kwargs = _strategy_args._split_strategy_kwargs
_reject_unusable_kwargs = _strategy_args._reject_unusable_kwargs
_ASSET_TYPE_ENUMS = _option_helpers._ASSET_TYPE_ENUMS
_parse_asset_type_enum = _option_helpers._parse_asset_type_enum
_normalize_expiry_date_yyyymmdd = _option_helpers._normalize_expiry_date_yyyymmdd
_asset_type_to_upper_name = _option_helpers._asset_type_to_upper_name
_option_type_to_upper_name = _option_helpers._option_type_to_upper_name
_option_margin_model_to_upper_name = _option_helpers._option_margin_model_to_upper_name
_settlement_type_to_upper_name = _option_helpers._settlement_type_to_upper_name
_parse_option_type = _option_helpers._parse_option_type
_parse_option_margin_model = _option_helpers._parse_option_margin_model
_parse_settlement_type = _option_helpers._parse_settlement_type
_normalize_option_for_spec = _option_helpers._normalize_option_for_spec
_PRESTART_LOGGER = _session_helpers._PRESTART_LOGGER
_merge_saved_session_config = _session_helpers._merge_saved_session_config
_merge_risk_config = _session_helpers._merge_risk_config
_attach_prestart_account_view = _session_helpers._attach_prestart_account_view
_build_prestart_view_engine = _session_helpers._build_prestart_view_engine
_risk_config_snapshot = _session_helpers._risk_config_snapshot
_restore_risk_config = _session_helpers._restore_risk_config
_resolve_resume_timezone = _session_helpers._resolve_resume_timezone
_resolve_resume_risk_config = _session_helpers._resolve_resume_risk_config
_saved_session_asset_types = _session_helpers._saved_session_asset_types
_saved_session_underlyings = _session_helpers._saved_session_underlyings
_build_session_underlying_of = _session_helpers._build_session_underlying_of
_build_session_asset_type_of = _session_helpers._build_session_asset_type_of
_sorted_event_index = _session_helpers._sorted_event_index
_ONE_MINUTE_NS = _session_helpers._ONE_MINUTE_NS
_DAY_DATA_MIN_MINUTE = _session_helpers._DAY_DATA_MIN_MINUTE
_calendar_adjustments_from_data = _session_helpers._calendar_adjustments_from_data
_build_session_trading_days = _session_helpers._build_session_trading_days


_collect_cross_section_entries_impl = collect_cross_section_timer_entries
DEFAULT_TIMEZONE = _session_helpers.DEFAULT_TIMEZONE
# 文案定义已移入 akquant.backtest._execution_policy；保留旧名供本模块与既有调用方使用。
_LEGACY_FILL_POLICY_DICT_MSG = _execution_policy._LEGACY_FILL_POLICY_DICT_MSG


def make_fill_policy(*args: object, **kwargs: object) -> "FillMode":
    """Raise TypeError; use FillMode objects (NextOpen(), CurrentClose(...)) instead."""
    raise TypeError(
        "make_fill_policy() has been removed. Use a FillMode object directly: "
        "NextOpen(), NextClose(), NextAverage(), NextHighLowMid(), "
        'CurrentClose(timer_fill_timing="immediate"|"deferred")'
    )


_prime_framework_cross_section_timers = (
    _run_helpers._prime_framework_cross_section_timers
)


# 已搬入 akquant.sessions_config；保留旧私有名供本模块与既有调用方使用。
_normalize_trading_calendar = normalize_trading_calendar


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


_parse_asset_type_name = parse_asset_type_name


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
                              期货未配置 CNFuturesRules 时同样按该口径计费，
                              per_unit 即每手固定金额（元/手）。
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
       例如: `initial_cash` 默认为 100,000。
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

    (
        effective_strategy_id,
        event_stats_snapshot,
        indicator_stream_emitter,
        lot_size,
        lot_size_default_source,
        portfolio_risk_budget,
        prepared_stream_runtime,
        profile,
        risk_budget_mode,
        risk_budget_reset_daily,
        strategies_by_slot,
        strategy_commission,
        strategy_config,
        strategy_fill_policy,
        strategy_input,
        strategy_max_daily_loss,
        strategy_max_drawdown,
        strategy_max_order_size,
        strategy_max_order_value,
        strategy_max_position_size,
        strategy_priority,
        strategy_reduce_only_after_risk,
        strategy_risk_budget,
        strategy_risk_cooldown_bars,
        strategy_runtime_config,
        strategy_slippage,
        stream_batch_size,
        stream_equity_interval,
        stream_error_mode,
        stream_max_buffer,
        stream_mode,
        stream_on_event,
        stream_progress_interval,
    ) = _backtest_pipeline._resolve_strategy_run_setup(
        broker_profile=broker_profile,
        config=config,
        indicators=indicators,
        kwargs=kwargs,
        lot_size=lot_size,
        on_event=on_event,
        portfolio_risk_budget=portfolio_risk_budget,
        risk_budget_mode=risk_budget_mode,
        risk_budget_reset_daily=risk_budget_reset_daily,
        strategies_by_slot=strategies_by_slot,
        strategy=strategy,
        strategy_commission=strategy_commission,
        strategy_fill_policy=strategy_fill_policy,
        strategy_id=strategy_id,
        strategy_loader=strategy_loader,
        strategy_loader_options=strategy_loader_options,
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
        strategy_source=strategy_source,
    )

    (
        calendar_days,
        commission_policy,
        commission_rate,
        date_only_rewriter,
        default_days_source,
        default_override,
        effective_symbols,
        end_time,
        exec_params,
        history_depth,
        initial_cash,
        logger,
        min_commission,
        normalized_analyzers,
        resolved_stamp_tax_schedule,
        session_map,
        session_resolver,
        show_progress,
        stamp_tax_rate,
        start_time,
        strategy_kwargs,
        strategy_runtime_config,
        symbols,
        symbols_explicit,
        timezone,
        transfer_fee_rate,
        volume_limit_pct,
    ) = _backtest_pipeline._resolve_run_defaults(
        analyzer_plugins=analyzer_plugins,
        commission_policy=commission_policy,
        commission_rate=commission_rate,
        config=config,
        default_sellable_after_days=default_sellable_after_days,
        end_time=end_time,
        history_depth=history_depth,
        initial_cash=initial_cash,
        kwargs=kwargs,
        min_commission=min_commission,
        profile=profile,
        sessions=sessions,
        show_progress=show_progress,
        slippage=slippage,
        stamp_tax_rate=stamp_tax_rate,
        stamp_tax_schedule=stamp_tax_schedule,
        start_time=start_time,
        strategy_config=strategy_config,
        strategy_input=strategy_input,
        strategy_runtime_config=strategy_runtime_config,
        symbols=symbols,
        timezone=timezone,
        trading_calendar=trading_calendar,
        transfer_fee_rate=transfer_fee_rate,
        volume_limit_pct=volume_limit_pct,
    )

    (
        slot_strategy_instances,
        strategy_instance,
    ) = _backtest_pipeline._build_run_strategies(
        context=context,
        end_time=end_time,
        frozen_run_info=frozen_run_info,
        initialize=initialize,
        kwargs=kwargs,
        logger=logger,
        on_after_trading=on_after_trading,
        on_bars=on_bars,
        on_before_trading=on_before_trading,
        on_cross_section=on_cross_section,
        on_error=on_error,
        on_expiry=on_expiry,
        on_order=on_order,
        on_portfolio_update=on_portfolio_update,
        on_pre_open=on_pre_open,
        on_reject=on_reject,
        on_resume=on_resume,
        on_start=on_start,
        on_stop=on_stop,
        on_tick=on_tick,
        on_timer=on_timer,
        on_trade=on_trade,
        on_train_signal=on_train_signal,
        start_time=start_time,
        strategies_by_slot=strategies_by_slot,
        strategy_input=strategy_input,
        strategy_kwargs=strategy_kwargs,
        strict_strategy_params=strict_strategy_params,
        symbols=symbols,
    )

    (
        all_strategy_instances,
        configured_slot_ids,
        indicator_recorder,
    ) = _backtest_pipeline._attach_run_strategies(
        commission_policy=commission_policy,
        config=config,
        context=context,
        effective_strategy_id=effective_strategy_id,
        freq=freq,
        frozen_run_info=frozen_run_info,
        indicator_recorder=indicator_recorder,
        indicator_stream_emitter=indicator_stream_emitter,
        logger=logger,
        lot_size=lot_size,
        min_commission=min_commission,
        prepared_stream_runtime=prepared_stream_runtime,
        reject_shadowing=reject_context_keys_shadowing_internals,
        resolved_stamp_tax_schedule=resolved_stamp_tax_schedule,
        runtime_config_override=runtime_config_override,
        slot_strategy_instances=slot_strategy_instances,
        stamp_tax_rate=stamp_tax_rate,
        strategy_commission=strategy_commission,
        strategy_fill_policy=strategy_fill_policy,
        strategy_instance=strategy_instance,
        strategy_runtime_config=strategy_runtime_config,
        strategy_slippage=strategy_slippage,
        transfer_fee_rate=transfer_fee_rate,
    )

    (
        normalized_global_slippage,
        resolver,
    ) = _backtest_pipeline._build_run_rule_resolver(
        commission_rate=commission_rate,
        default_override=default_override,
        exec_params=exec_params,
        min_commission=min_commission,
        profile=profile,
        resolved_market_rules=resolved_market_rules,
        resolved_stamp_tax_schedule=resolved_stamp_tax_schedule,
        stamp_tax_rate=stamp_tax_rate,
        strategy_config=strategy_config,
        timezone=timezone,
        transfer_fee_rate=transfer_fee_rate,
        volume_limit_pct=volume_limit_pct,
    )

    (
        preliminary_default_asset_type,
        preliminary_inst_conf_map,
        preliminary_prebuilt_instruments,
    ) = _backtest_pipeline._build_preliminary_snapshots(
        all_strategy_instances=all_strategy_instances,
        config=config,
        effective_symbols=effective_symbols,
        kwargs=kwargs,
        lot_size=lot_size,
        lot_size_default_source=lot_size_default_source,
        market_rule_resolver=market_rule_resolver,
        resolved_market_rules=resolved_market_rules,
        resolver=resolver,
    )

    _backtest_pipeline._apply_run_whitelist_and_freeze(
        all_strategy_instances=all_strategy_instances,
        config=config,
        effective_symbols=effective_symbols,
        slot_strategy_instances=slot_strategy_instances,
        strategy_instance=strategy_instance,
        symbols_explicit=symbols_explicit,
    )

    (
        active_start_time_ns,
        daily_inferrer,
        effective_depth,
        load_start_time,
        session_asset_type_of,
        session_underlying_of,
    ) = _backtest_pipeline._start_run_strategies(
        all_strategy_instances=all_strategy_instances,
        config=config,
        futures_rules=futures_rules,
        history_depth=history_depth,
        initial_cash=initial_cash,
        logger=logger,
        preliminary_default_asset_type=preliminary_default_asset_type,
        preliminary_inst_conf_map=preliminary_inst_conf_map,
        preliminary_prebuilt_instruments=preliminary_prebuilt_instruments,
        risk_config=risk_config,
        session_resolver=session_resolver,
        slot_strategy_instances=slot_strategy_instances,
        start_time=start_time,
        strategy_instance=strategy_instance,
        timezone=timezone,
        warmup_period=warmup_period,
    )

    (
        all_strategy_instances,
        analyzer_manager,
        calendar_adjustments,
        catalog_missing_symbols,
        data,
        data_map_for_indicators,
        feed,
        filtered_out_symbols,
        symbols,
    ) = _backtest_pipeline._load_run_data(
        all_strategy_instances=all_strategy_instances,
        calendar_days=calendar_days,
        catalog_path=catalog_path,
        config=config,
        daily_inferrer=daily_inferrer,
        data=data,
        date_only_rewriter=date_only_rewriter,
        effective_symbols=effective_symbols,
        end_time=end_time,
        freq=freq,
        load_start_time=load_start_time,
        logger=logger,
        normalized_analyzers=normalized_analyzers,
        session_asset_type_of=session_asset_type_of,
        session_resolver=session_resolver,
        session_underlying_of=session_underlying_of,
        simulate_ticks=simulate_ticks,
        slot_strategy_instances=slot_strategy_instances,
        strategy_instance=strategy_instance,
        timezone=timezone,
    )

    # 4. 配置引擎
    engine = Engine()

    (
        resolved_policy,
        zero_volume_orders,
    ) = _backtest_pipeline._configure_run_engine(
        active_start_time_ns=active_start_time_ns,
        all_strategy_instances=all_strategy_instances,
        analyzer_manager=analyzer_manager,
        calendar_adjustments=calendar_adjustments,
        calendar_days=calendar_days,
        config=config,
        configured_slot_ids=configured_slot_ids,
        custom_matchers=custom_matchers,
        effective_strategy_id=effective_strategy_id,
        engine=engine,
        fill_policy=fill_policy,
        history_depth=history_depth,
        initial_cash=initial_cash,
        logger=logger,
        portfolio_risk_budget=portfolio_risk_budget,
        resolved_market_rules=resolved_market_rules,
        risk_budget_mode=risk_budget_mode,
        risk_budget_reset_daily=risk_budget_reset_daily,
        session_map=session_map,
        simulate_ticks=simulate_ticks,
        slot_strategy_instances=slot_strategy_instances,
        stop_flag=stop_flag,
        strategies_by_slot=strategies_by_slot,
        strategy_instance=strategy_instance,
        strategy_max_daily_loss=strategy_max_daily_loss,
        strategy_max_drawdown=strategy_max_drawdown,
        strategy_max_order_size=strategy_max_order_size,
        strategy_max_order_value=strategy_max_order_value,
        strategy_max_position_size=strategy_max_position_size,
        strategy_priority=strategy_priority,
        strategy_reduce_only_after_risk=strategy_reduce_only_after_risk,
        strategy_risk_budget=strategy_risk_budget,
        strategy_risk_cooldown_bars=strategy_risk_cooldown_bars,
        stream_batch_size=stream_batch_size,
        stream_equity_interval=stream_equity_interval,
        stream_error_mode=stream_error_mode,
        stream_max_buffer=stream_max_buffer,
        stream_mode=stream_mode,
        stream_on_event=stream_on_event,
        stream_progress_interval=stream_progress_interval,
        symbols=symbols,
        timezone=timezone,
        zero_volume_orders=zero_volume_orders,
    )

    (current_risk_config,) = _backtest_pipeline._apply_run_market_model_and_risk(
        commission_policy=commission_policy,
        config=config,
        effective_strategy_id=effective_strategy_id,
        engine=engine,
        futures_rules=futures_rules,
        kwargs=kwargs,
        logger=logger,
        min_commission=min_commission,
        normalized_global_slippage=normalized_global_slippage,
        options_rules=options_rules,
        resolved_market_rules=resolved_market_rules,
        resolved_stamp_tax_schedule=resolved_stamp_tax_schedule,
        risk_config=risk_config,
        stamp_tax_rate=stamp_tax_rate,
        transfer_fee_rate=transfer_fee_rate,
        volume_limit_pct=volume_limit_pct,
    )

    (instrument_specs,) = _backtest_pipeline._register_run_instruments(
        all_strategy_instances=all_strategy_instances,
        catalog_missing_symbols=catalog_missing_symbols,
        config=config,
        data=data,
        data_map_for_indicators=data_map_for_indicators,
        effective_symbols=effective_symbols,
        engine=engine,
        feed=feed,
        filtered_out_symbols=filtered_out_symbols,
        freq=freq,
        futures_rules=futures_rules,
        kwargs=kwargs,
        logger=logger,
        lot_size=lot_size,
        lot_size_default_source=lot_size_default_source,
        market_rule_resolver=market_rule_resolver,
        resolved_market_rules=resolved_market_rules,
        resolver=resolver,
        slot_strategy_instances=slot_strategy_instances,
        start_time=start_time,
        strategy_instance=strategy_instance,
        symbols=symbols,
        symbols_explicit=symbols_explicit,
        timezone=timezone,
    )

    return _backtest_pipeline._execute_run_and_build_result(
        all_strategy_instances=all_strategy_instances,
        analyzer_manager=analyzer_manager,
        checked_pre_trade_checks=checked_pre_trade_checks,
        commission_policy=commission_policy,
        current_risk_config=current_risk_config,
        data_map_for_indicators=data_map_for_indicators,
        default_days_source=default_days_source,
        default_override=default_override,
        effective_depth=effective_depth,
        effective_strategy_id=effective_strategy_id,
        effective_symbols=effective_symbols,
        engine=engine,
        event_stats_snapshot=event_stats_snapshot,
        exec_params=exec_params,
        history_depth=history_depth,
        indicator_recorder=indicator_recorder,
        initial_cash=initial_cash,
        instrument_specs=instrument_specs,
        logger=logger,
        min_commission=min_commission,
        normalized_global_slippage=normalized_global_slippage,
        prepared_stream_runtime=prepared_stream_runtime,
        profile=profile,
        resolved_market_rules=resolved_market_rules,
        resolved_policy=resolved_policy,
        resolved_stamp_tax_schedule=resolved_stamp_tax_schedule,
        show_progress=show_progress,
        simulate_ticks=simulate_ticks,
        slot_strategy_instances=slot_strategy_instances,
        stamp_tax_rate=stamp_tax_rate,
        strategy_instance=strategy_instance,
        stream_on_event=stream_on_event,
        symbols_explicit=symbols_explicit,
        timezone=timezone,
        transfer_fee_rate=transfer_fee_rate,
        volume_limit_pct=volume_limit_pct,
        window_preload=window_preload,
        zero_volume_orders=zero_volume_orders,
        round_fill_price=bool(getattr(strategy_config, "round_fill_price", False)),
    )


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
    (
        calendar_days,
        checked_pre_trade_checks,
        effective_symbols,
        event_stats_snapshot,
        fill_policy_override,
        frozen_run_info,
        has_fill_policy_override,
        indicator_stream_emitter,
        logger,
        portfolio_risk_budget,
        prepared_stream_runtime,
        raw_symbols_arg,
        risk_budget_mode,
        risk_budget_reset_daily,
        session_asset_type_of,
        session_conf_map,
        session_map,
        session_prebuilt,
        session_underlying_of,
        strategies_by_slot,
        strategy_commission,
        strategy_config,
        strategy_fill_policy,
        strategy_id,
        strategy_max_daily_loss,
        strategy_max_drawdown,
        strategy_max_order_size,
        strategy_max_order_value,
        strategy_max_position_size,
        strategy_priority,
        strategy_reduce_only_after_risk,
        strategy_risk_budget,
        strategy_risk_cooldown_bars,
        strategy_runtime_config,
        strategy_slippage,
        stream_batch_size,
        stream_equity_interval,
        stream_error_mode,
        stream_max_buffer,
        stream_mode,
        stream_on_event,
        stream_progress_interval,
        symbols_explicit,
    ) = _checkpoint_pipeline._resolve_resume_setup(
        config=config,
        kwargs=kwargs,
        on_event=on_event,
        portfolio_risk_budget=portfolio_risk_budget,
        pre_trade_checks=pre_trade_checks,
        risk_budget_mode=risk_budget_mode,
        risk_budget_reset_daily=risk_budget_reset_daily,
        run_info=run_info,
        sessions=sessions,
        strategies_by_slot=strategies_by_slot,
        strategy_commission=strategy_commission,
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
        symbols=symbols,
        trading_calendar=trading_calendar,
    )

    (
        activate_resume_symbols,
        bar_period,
        calendar_days,
        daily_inferrer,
        date_only_rewriter,
        engine,
        profile_explicit,
        restored_backtest_config,
        restored_spec_map,
        resume_broker_profile,
        resume_futures_rules,
        resume_market_rule_resolver,
        resume_market_rules,
        resume_options_rules,
        session_map,
        session_resolver,
        strategy_instance,
        timezone_name,
    ) = _checkpoint_pipeline._load_resume_checkpoint(
        broker_profile=broker_profile,
        calendar_days=calendar_days,
        checkpoint_path=checkpoint_path,
        config=config,
        kwargs=kwargs,
        logger=logger,
        market_rules=market_rules,
        session_asset_type_of=session_asset_type_of,
        session_conf_map=session_conf_map,
        session_map=session_map,
        session_prebuilt=session_prebuilt,
        session_underlying_of=session_underlying_of,
        stop_flag=stop_flag,
    )

    (
        data,
        data_map_for_indicators,
        feed,
        filtered_out_symbols,
    ) = _checkpoint_pipeline._prepare_resume_data_frame(
        config=config,
        data=data,
        raw_symbols_arg=raw_symbols_arg,
        restored_spec_map=restored_spec_map,
        resume_market_rule_resolver=resume_market_rule_resolver,
        resume_market_rules=resume_market_rules,
        timezone_name=timezone_name,
    )

    (feed,) = _checkpoint_pipeline._build_resume_feed(
        activate_resume_symbols=activate_resume_symbols,
        bar_period=bar_period,
        daily_inferrer=daily_inferrer,
        data=data,
        data_map_for_indicators=data_map_for_indicators,
        date_only_rewriter=date_only_rewriter,
        effective_symbols=effective_symbols,
        filtered_out_symbols=filtered_out_symbols,
        kwargs=kwargs,
        logger=logger,
        timezone_name=timezone_name,
    )

    if feed:
        engine.add_data(feed)
    engine.configure_sessions(session_map, calendar_days)

    (
        configured_slot_ids,
        effective_strategy_id,
        indicator_recorder,
        slot_strategy_instances,
    ) = _checkpoint_pipeline._restore_resume_strategies(
        engine=engine,
        frozen_run_info=frozen_run_info,
        indicator_recorder=indicator_recorder,
        indicator_stream_emitter=indicator_stream_emitter,
        logger=logger,
        prepared_stream_runtime=prepared_stream_runtime,
        strategies_by_slot=strategies_by_slot,
        strategy_commission=strategy_commission,
        strategy_fill_policy=strategy_fill_policy,
        strategy_id=strategy_id,
        strategy_instance=strategy_instance,
        strategy_slippage=strategy_slippage,
    )

    (
        all_strategy_instances,
        restored_cash,
        resume_risk_config,
    ) = _checkpoint_pipeline._attach_resume_runtime(
        config=config,
        configured_slot_ids=configured_slot_ids,
        data_map_for_indicators=data_map_for_indicators,
        effective_strategy_id=effective_strategy_id,
        engine=engine,
        feed=feed,
        kwargs=kwargs,
        logger=logger,
        portfolio_risk_budget=portfolio_risk_budget,
        restored_backtest_config=restored_backtest_config,
        risk_budget_mode=risk_budget_mode,
        risk_budget_reset_daily=risk_budget_reset_daily,
        runtime_config_override=runtime_config_override,
        session_resolver=session_resolver,
        slot_strategy_instances=slot_strategy_instances,
        strategy_instance=strategy_instance,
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
        timezone_name=timezone_name,
    )

    (
        default_days_source,
        default_override,
        existing_instrument_snapshots,
        inst_conf_map,
        lot_size,
        lot_size_default_source,
        prebuilt_instruments,
        price_limit_table,
        symbols_to_add,
    ) = _checkpoint_pipeline._collect_resume_instrument_inputs(
        config=config,
        data=data,
        data_map_for_indicators=data_map_for_indicators,
        kwargs=kwargs,
        restored_backtest_config=restored_backtest_config,
        resume_broker_profile=resume_broker_profile,
        resume_market_rules=resume_market_rules,
        strategy_instance=strategy_instance,
    )

    (
        instrument_specs,
        min_commission,
        normalized_global_slippage,
        resolved_commission_policy,
        resolved_stamp_tax_schedule,
        resume_exec_params,
        stamp_tax,
        transfer_fee,
        warm_start_instrument_snapshots,
        warm_start_volume_limit,
    ) = _checkpoint_pipeline._register_resume_instruments(
        all_strategy_instances=all_strategy_instances,
        commission_policy=commission_policy,
        data=data,
        data_map_for_indicators=data_map_for_indicators,
        default_override=default_override,
        engine=engine,
        existing_instrument_snapshots=existing_instrument_snapshots,
        inst_conf_map=inst_conf_map,
        kwargs=kwargs,
        logger=logger,
        lot_size=lot_size,
        lot_size_default_source=lot_size_default_source,
        prebuilt_instruments=prebuilt_instruments,
        price_limit_table=price_limit_table,
        profile_explicit=profile_explicit,
        restored_backtest_config=restored_backtest_config,
        restored_spec_map=restored_spec_map,
        resume_broker_profile=resume_broker_profile,
        resume_futures_rules=resume_futures_rules,
        resume_market_rule_resolver=resume_market_rule_resolver,
        resume_market_rules=resume_market_rules,
        strategy_config=strategy_config,
        symbols_to_add=symbols_to_add,
        timezone_name=timezone_name,
    )

    (
        resolved_policy_warm_start,
        resume_zero_volume_orders,
        resume_round_fill_price,
    ) = _checkpoint_pipeline._configure_resume_market_and_fees(
        all_strategy_instances=all_strategy_instances,
        config=config,
        engine=engine,
        existing_instrument_snapshots=existing_instrument_snapshots,
        fill_policy_override=fill_policy_override,
        has_fill_policy_override=has_fill_policy_override,
        inst_conf_map=inst_conf_map,
        instrument_specs=instrument_specs,
        kwargs=kwargs,
        logger=logger,
        min_commission=min_commission,
        normalized_global_slippage=normalized_global_slippage,
        resolved_commission_policy=resolved_commission_policy,
        resolved_stamp_tax_schedule=resolved_stamp_tax_schedule,
        restored_backtest_config=restored_backtest_config,
        restored_cash=restored_cash,
        resume_futures_rules=resume_futures_rules,
        resume_market_rules=resume_market_rules,
        resume_options_rules=resume_options_rules,
        slot_strategy_instances=slot_strategy_instances,
        stamp_tax=stamp_tax,
        strategy_instance=strategy_instance,
        stream_batch_size=stream_batch_size,
        stream_equity_interval=stream_equity_interval,
        stream_error_mode=stream_error_mode,
        stream_max_buffer=stream_max_buffer,
        stream_mode=stream_mode,
        stream_on_event=stream_on_event,
        stream_progress_interval=stream_progress_interval,
        transfer_fee=transfer_fee,
        warm_start_instrument_snapshots=warm_start_instrument_snapshots,
        warm_start_volume_limit=warm_start_volume_limit,
    )

    # 执行时交易状态复核(#556): 续跑段同样按 bar 执行事件时间戳预解析。
    _config_helpers._apply_execution_trade_state_blocks(
        engine=engine,
        market_rules=resume_market_rules,
        data_map=data_map_for_indicators,
        timezone=timezone_name,
    )

    (whitelist_symbols,) = _checkpoint_pipeline._start_resume_strategies(
        all_strategy_instances=all_strategy_instances,
        config=config,
        effective_symbols=effective_symbols,
        engine=engine,
        logger=logger,
        slot_strategy_instances=slot_strategy_instances,
        strategy_instance=strategy_instance,
        symbols_explicit=symbols_explicit,
    )

    _checkpoint_pipeline._warn_and_prepare_resume_indicators(
        all_strategy_instances=all_strategy_instances,
        config=config,
        data_map_for_indicators=data_map_for_indicators,
        filtered_out_symbols=filtered_out_symbols,
        logger=logger,
        slot_strategy_instances=slot_strategy_instances,
        strategy_instance=strategy_instance,
        symbols_explicit=symbols_explicit,
        whitelist_symbols=whitelist_symbols,
    )

    return _checkpoint_pipeline._run_resume_engine_and_build_result(
        all_strategy_instances=all_strategy_instances,
        checked_pre_trade_checks=checked_pre_trade_checks,
        default_days_source=default_days_source,
        default_override=default_override,
        effective_strategy_id=effective_strategy_id,
        engine=engine,
        event_stats_snapshot=event_stats_snapshot,
        indicator_recorder=indicator_recorder,
        instrument_specs=instrument_specs,
        logger=logger,
        min_commission=min_commission,
        normalized_global_slippage=normalized_global_slippage,
        prepared_stream_runtime=prepared_stream_runtime,
        resolved_commission_policy=resolved_commission_policy,
        resolved_policy_warm_start=resolved_policy_warm_start,
        resolved_stamp_tax_schedule=resolved_stamp_tax_schedule,
        restored_backtest_config=restored_backtest_config,
        restored_cash=restored_cash,
        restored_spec_map=restored_spec_map,
        resume_broker_profile=resume_broker_profile,
        resume_exec_params=resume_exec_params,
        resume_market_rules=resume_market_rules,
        resume_risk_config=resume_risk_config,
        resume_zero_volume_orders=resume_zero_volume_orders,
        resume_round_fill_price=resume_round_fill_price,
        show_progress=show_progress,
        slot_strategy_instances=slot_strategy_instances,
        stamp_tax=stamp_tax,
        strategy_instance=strategy_instance,
        stream_on_event=stream_on_event,
        timezone_name=timezone_name,
        transfer_fee=transfer_fee,
        warm_start_volume_limit=warm_start_volume_limit,
    )
