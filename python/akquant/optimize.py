"""参数优化模块 (Parameter Optimization).

提供类似 Backtrader optstrategy 的网格搜索功能.

原 ``optimize.py`` 的实现按职责拆入 ``_optimize_data``（数据与标的预处理）、
``_optimize_results``（结果类型与汇总）、``_optimize_worker``（worker 与单组回测）、
``_optimize_grid``（网格搜索）、``_optimize_walk``（滚动前向）；本模块只做再导出，
原有导入路径保持不变。
"""

from ._optimize_data import (
    _GRID_SEARCH_ONLY_KWARGS,
    _WINDOW_PRELOAD_PROBE_LIMIT,
    OptimizationData,
    _build_optimization_timeline,
    _ensure_dataframe_time_index,
    _filter_optimization_data_by_symbols,
    _infer_symbols_from_data,
    _normalize_backtest_symbol_kwargs,
    _normalize_symbol_values,
    _prepare_optimization_data,
    _resolve_optimization_backtest_kwargs,
    _resolve_window_preload_fetcher,
    _slice_dataframe_by_time,
    _slice_optimization_data,
)
from ._optimize_grid import (
    _assert_parallel_pickleable,
    _validate_strategy_param_grid_keys,
    run_grid_search,
)
from ._optimize_results import (
    _HIGH_FAILURE_RATIO,
    JSONEncoder,
    OptimizationResult,
    _all_failed_message,
    _log_optimization_summary,
    _save_result_to_db,
)
from ._optimize_walk import (
    run_walk_forward,
)
from ._optimize_worker import (
    _STOP_GRACE_SECONDS,
    _WORKER_LOG_QUEUE,
    _WORKER_SHARED_KWARGS,
    _init_worker_logging,
    _is_functional_strategy,
    _keep_callers_run_info,
    _run_backtest_safe,
    _run_single_backtest,
)
from .log import get_logger

logger = get_logger("optimize")

__all__ = [
    "JSONEncoder",
    "OptimizationData",
    "OptimizationResult",
    "_GRID_SEARCH_ONLY_KWARGS",
    "_HIGH_FAILURE_RATIO",
    "_STOP_GRACE_SECONDS",
    "_WINDOW_PRELOAD_PROBE_LIMIT",
    "_WORKER_LOG_QUEUE",
    "_WORKER_SHARED_KWARGS",
    "_all_failed_message",
    "_assert_parallel_pickleable",
    "_build_optimization_timeline",
    "_ensure_dataframe_time_index",
    "_filter_optimization_data_by_symbols",
    "_infer_symbols_from_data",
    "_init_worker_logging",
    "_is_functional_strategy",
    "_keep_callers_run_info",
    "_log_optimization_summary",
    "_normalize_backtest_symbol_kwargs",
    "_normalize_symbol_values",
    "_prepare_optimization_data",
    "_resolve_optimization_backtest_kwargs",
    "_resolve_window_preload_fetcher",
    "_run_backtest_safe",
    "_run_single_backtest",
    "_save_result_to_db",
    "_slice_dataframe_by_time",
    "_slice_optimization_data",
    "_validate_strategy_param_grid_keys",
    "logger",
    "run_grid_search",
    "run_walk_forward",
]
