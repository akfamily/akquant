"""
参数优化模块 (Parameter Optimization).

提供类似 Backtrader optstrategy 的网格搜索功能.
"""

import inspect
import itertools
import json
import logging
import multiprocessing
import pickle
import threading
import time
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from datetime import time as datetime_time
from logging.handlers import QueueHandler, QueueListener
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Type,
    Union,
    cast,
)

import numpy as np
import pandas as pd
from tqdm import tqdm  # type: ignore

from .akquant import StopFlag
from .backtest import run_backtest
from .log import get_logger
from .params import unknown_param_message
from .params_adapter import validate_strategy_params
from .strategy import Strategy
from .strategy import _legacy_init_arg_names as _legacy_init_arg_names_impl
from .strategy_run_info import plain_run_info

_WORKER_LOG_QUEUE: Any = None
# 并行进程池经 initializer 下发一次的公共回测参数（含 data），任务里不再重复带
_WORKER_SHARED_KWARGS: Optional[Dict[str, Any]] = None
OptimizationData = Union[pd.DataFrame, Dict[str, pd.DataFrame]]
logger = get_logger("optimize")

# 超时后等了这么久还没停下来的任务, 视为停不下来(策略卡在回调里), 中止整个优化。
# 引擎在时间片之间读停止标志, 正常回测一到两拍就结束; 5 秒只是兜底余量。
_STOP_GRACE_SECONDS = 5.0

# run_grid_search / 进程池专用的关键字参数：这些键在 run_backtest 中没有对应形参，
# 一旦透传给 run_backtest 会落入 strategy_kwargs，被 strict_strategy_params 校验拒绝。
# run_walk_forward 的样本外验证 (run_backtest) 调用前必须过滤掉它们。
_GRID_SEARCH_ONLY_KWARGS = frozenset(
    {
        "max_workers",
        "db_path",
        "forward_worker_logs",
        "return_df",
        "raise_on_all_failed",
    }
)


def _normalize_backtest_symbol_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(kwargs)
    has_symbol = "symbol" in normalized
    has_symbols = "symbols" in normalized
    if has_symbol and has_symbols:
        raise ValueError("pass only one of `symbol` or `symbols`")
    if has_symbol:
        normalized["symbols"] = normalized.pop("symbol")
    return normalized


def _normalize_symbol_values(symbols: Any) -> list[str]:
    """标准化 symbols 参数."""
    if symbols is None:
        return []
    if isinstance(symbols, str):
        normalized = [symbols]
    elif isinstance(symbols, (list, tuple, set)):
        normalized = [str(item) for item in symbols]
    else:
        raise TypeError("symbols must be a string, list, tuple, or set")

    cleaned: list[str] = []
    seen: set[str] = set()
    for item in normalized:
        value = str(item).strip()
        if not value:
            raise ValueError("symbols cannot contain empty values")
        if value in seen:
            continue
        seen.add(value)
        cleaned.append(value)
    return cleaned


def _infer_symbols_from_data(data: Any) -> list[str]:
    """从优化输入数据中推断 symbols."""
    if isinstance(data, dict):
        return [str(symbol).strip() for symbol in data.keys() if str(symbol).strip()]
    if isinstance(data, pd.DataFrame) and "symbol" in data.columns:
        symbol_series = data["symbol"].dropna().astype(str).str.strip()
        return [symbol for symbol in symbol_series.unique().tolist() if symbol]
    return []


def _resolve_optimization_backtest_kwargs(
    data: Any,
    kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """解析优化入口的 symbols 参数并做数据一致性校验.

    用户没传 `symbol`/`symbols` 时**不能**拿从数据推断出的值回填进
    `normalized["symbols"]` —— 那会让 run_grid_search/run_walk_forward
    转发给 run_backtest 时变成"显式传了 symbols", 从而触发过滤与
    subscribe() 白名单校验(策略在 on_start 里 subscribe 数据里没有的标的,
    在直接 run_backtest 不传 symbols 时是无害 no-op, 走优化路径却会报错)。
    这与"不传 symbols 则不受影响"的设计前提相矛盾, 故此处仅在**用户确实
    传了** `symbol`/`symbols` 时才做推断校验与回填; 未传时原样返回, 不留
    `symbols` 键, 使下游 run_backtest 判定为未显式传入。
    """
    normalized = _normalize_backtest_symbol_kwargs(kwargs)
    user_passed_symbols = "symbols" in normalized
    if not user_passed_symbols:
        return normalized

    requested_symbols = _normalize_symbol_values(normalized.get("symbols"))
    if requested_symbols:
        inferred_symbols = _infer_symbols_from_data(data)
        available_symbols = set(inferred_symbols)
        if available_symbols:
            missing_symbols = [
                symbol
                for symbol in requested_symbols
                if symbol not in available_symbols
            ]
            if missing_symbols:
                raise ValueError(
                    "Requested symbols are not available in optimization data: "
                    f"{missing_symbols}"
                )

    normalized["symbols"] = requested_symbols
    return normalized


def _ensure_dataframe_time_index(df: pd.DataFrame) -> pd.DataFrame:
    """确保 DataFrame 使用 DatetimeIndex 并按时间排序."""
    prepared = df
    if not isinstance(prepared.index, pd.DatetimeIndex):
        for column in ["date", "timestamp", "datetime", "Date", "Timestamp"]:
            if column in prepared.columns:
                prepared = prepared.set_index(column)
                break
        prepared = prepared.copy()
        prepared.index = pd.to_datetime(prepared.index)
    elif not prepared.index.is_monotonic_increasing:
        prepared = prepared.copy()

    if not prepared.index.is_monotonic_increasing:
        prepared = prepared.sort_index()
    return cast(pd.DataFrame, prepared)


def _filter_optimization_data_by_symbols(
    data: OptimizationData,
    symbols: Sequence[str],
) -> OptimizationData:
    """按 symbols 过滤优化数据."""
    if not symbols:
        return data

    symbol_set = set(symbols)
    if isinstance(data, pd.DataFrame):
        if "symbol" not in data.columns:
            return data
        filtered = data[data["symbol"].astype(str).isin(symbol_set)]
        return cast(pd.DataFrame, filtered.copy())

    filtered_map: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        if symbol in data:
            filtered_map[symbol] = data[symbol]
    return filtered_map


def _prepare_optimization_data(data: OptimizationData) -> OptimizationData:
    """标准化优化数据的时间索引."""
    if isinstance(data, pd.DataFrame):
        return _ensure_dataframe_time_index(data)

    prepared: dict[str, pd.DataFrame] = {}
    for symbol, df in data.items():
        prepared[str(symbol)] = _ensure_dataframe_time_index(df)
    return prepared


def _build_optimization_timeline(data: OptimizationData) -> pd.DatetimeIndex:
    """提取优化切窗使用的统一时间轴."""
    if isinstance(data, pd.DataFrame):
        if not isinstance(data.index, pd.DatetimeIndex):
            raise TypeError(
                "Optimization data must use DatetimeIndex after preparation"
            )
        return cast(pd.DatetimeIndex, data.index.unique().sort_values())

    timeline = pd.DatetimeIndex([])
    for df in data.values():
        if df.empty:
            continue
        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError(
                "Optimization data must use DatetimeIndex after preparation"
            )
        timeline = cast(pd.DatetimeIndex, timeline.union(df.index.unique()))
    return cast(pd.DatetimeIndex, timeline.sort_values())


def _slice_dataframe_by_time(
    df: pd.DataFrame,
    start_time: pd.Timestamp,
    end_time: Optional[pd.Timestamp],
) -> pd.DataFrame:
    """根据时间窗口切片 DataFrame."""
    mask = df.index >= start_time
    if end_time is not None:
        mask = mask & (df.index < end_time)
    return cast(pd.DataFrame, df.loc[mask].copy())


def _slice_optimization_data(
    data: OptimizationData,
    start_time: pd.Timestamp,
    end_time: Optional[pd.Timestamp],
) -> OptimizationData:
    """根据统一时间窗口切片优化数据."""
    if isinstance(data, pd.DataFrame):
        return _slice_dataframe_by_time(data, start_time, end_time)

    sliced: dict[str, pd.DataFrame] = {}
    for symbol, df in data.items():
        window_df = _slice_dataframe_by_time(df, start_time, end_time)
        if not window_df.empty:
            sliced[symbol] = window_df
    return sliced


@dataclass
class OptimizationResult:
    """
    单个优化结果.

    :param params: 参数组合
    :param metrics: 性能指标字典
    :param duration: 回测耗时 (秒)
    :param error: 错误信息 (可选)
    """

    params: Dict[str, Any]
    metrics: Dict[str, Any]
    duration: float = 0.0
    error: Optional[str] = None

    def __repr__(self) -> str:
        """Return string representation."""
        if self.error:
            return f"OptimizationResult(params={self.params}, error={self.error})"
        return f"OptimizationResult(params={self.params}, metrics={self.metrics})"


#: 判断参数优化是否需要窗口预热时, 最多试着实例化多少组参数。
_WINDOW_PRELOAD_PROBE_LIMIT = 64


def _resolve_window_preload_fetcher(
    strategy: Any,
    param_combinations: Sequence[Mapping[str, Any]],
    data: Any,
    backtest_kwargs: Dict[str, Any],
) -> None:
    """把 ``window_preload`` 的按需取数函数在主进程里兑现成日线数据(就地改写).

    函数不能随任务传给工作进程, 各组参数也不该各取一遍。这里用前若干组参数各建
    一个策略实例, 看它们是否订阅了日线、周线、月线窗口: 都没有就去掉这个键; 有
    则按其中最大的建议根数调用一次, 结果改写成 ``{"1d": 日线}`` 供每次回测共用。
    """
    fetch = backtest_kwargs.get("window_preload")
    if fetch is None or isinstance(fetch, Mapping) or not callable(fetch):
        return
    from .backtest.engine import (  # 局部导入避免环
        _split_strategy_kwargs,
        instantiate_strategy,
    )
    from .window_preload import (
        SEED_FREQ,
        auto_window_preload_days,
        seedable_window_freqs,
    )

    backtest_kwargs.pop("window_preload")
    if not (isinstance(strategy, type) and issubclass(strategy, Strategy)):
        logger.warning(
            "window_preload 传的是按需取数函数, 但策略不是 Strategy 子类, 无法在派发"
            "前判断是否订阅了日线、周线、月线窗口: 本次参数优化不预热窗口"
        )
        return
    kernel_names = set(inspect.signature(run_backtest).parameters)
    fixed = {
        key: value
        for key, value in backtest_kwargs.items()
        if key not in kernel_names and key not in _GRID_SEARCH_ONLY_KWARGS
    }
    fixed.pop("symbols", None)
    fixed.update(fixed.pop("strategy_params", None) or {})
    count = 0
    built = 0
    for params in list(param_combinations)[:_WINDOW_PRELOAD_PROBE_LIMIT]:
        accepted, _ = _split_strategy_kwargs(strategy, {**fixed, **params})
        try:
            instance = instantiate_strategy(strategy, accepted)
        except Exception:  # noqa: BLE001 - 这组参数建不出实例, 留给回测时报错
            continue
        built += 1
        freqs = seedable_window_freqs([instance])
        if freqs:
            count = max(count, auto_window_preload_days([instance], freqs))
    if built == 0:
        logger.warning(
            "window_preload: 试建策略实例全部失败, 无法判断是否订阅了日线、周线、"
            "月线窗口: 本次参数优化不预热窗口"
        )
        return
    if count == 0:
        return
    symbols = _normalize_symbol_values(backtest_kwargs.get("symbols"))
    if not symbols:
        symbols = sorted(_infer_symbols_from_data(data))
    logger.info(
        "window_preload: 策略订阅了日线、周线或月线窗口, 按需取日线一次供全部参数"
        "组合共用(%s 个标的, 每标的 %s 根)",
        len(symbols),
        count,
    )
    backtest_kwargs["window_preload"] = {SEED_FREQ: fetch(symbols, SEED_FREQ, count)}


def _run_backtest_safe(
    strategy_cls: Type[Strategy],
    kwargs: Dict[str, Any],
    result_container: Dict[str, Any],
    stop_flag: Optional[StopFlag] = None,
) -> None:
    """Run backtest in a thread and store result/exception."""
    try:
        kwargs = _normalize_backtest_symbol_kwargs(kwargs)
        # 运行回测
        # 注意：show_progress 在并行时最好关掉
        kwargs["show_progress"] = False
        if stop_flag is not None:
            kwargs["stop_flag"] = stop_flag
        result = run_backtest(strategy=strategy_cls, **kwargs)
        metrics_df = result.metrics_df

        if "Backtest" in metrics_df.columns:
            metrics = cast(Dict[str, Any], metrics_df["Backtest"].to_dict())
        else:
            metrics = cast(Dict[str, Any], metrics_df.iloc[:, 0].to_dict())

        result_container["metrics"] = metrics
    except Exception as e:
        result_container["error"] = str(e)


def _is_functional_strategy(strategy: Any) -> bool:
    """判断策略是否为函数式入口（普通 callable，而非 Strategy 子类）."""
    return not (isinstance(strategy, type) and issubclass(strategy, Strategy))


def _keep_callers_run_info(
    merged: Dict[str, Any], params: Mapping[str, Any], original: Mapping[str, Any]
) -> None:
    """运行信息属于调用方: 参数组合里出现同名键也不能顶掉它.

    非严格模式(``strict_strategy_params=False``)下参数组合里的 ``run_info`` 不会被拒,
    合并进回测参数后会盖住调用方传入的值。

    :param merged: 已合并参数组合的回测参数, 原地修正
    :param params: 本次的参数组合
    :param original: 合并之前调用方给的回测参数
    """
    if "run_info" not in params:
        return
    if "run_info" in original:
        merged["run_info"] = original["run_info"]
    else:
        merged.pop("run_info", None)


def _run_single_backtest(args: Dict[str, Any]) -> OptimizationResult:
    """
    运行单个回测任务 (Internal).

    args 包含:
    - strategy_cls: 策略类
    - params: 当前参数组合
    - backtest_kwargs: run_backtest 的其他参数 (data, cash, etc.)
    - warmup_calc: 动态预热期计算函数 (可选)
    - timeout: 超时时间 (秒, 可选)

    :param args: 任务参数字典
    :return: 优化结果
    """
    strategy_cls = args["strategy_cls"]
    params = args["params"]
    backtest_kwargs = args["backtest_kwargs"]
    if _WORKER_SHARED_KWARGS is not None:
        # 并行 worker：公共参数（含 data）由 initializer 下发，任务里只带差异项
        backtest_kwargs = {**_WORKER_SHARED_KWARGS, **backtest_kwargs}
    warmup_calc = args.get("warmup_calc")
    timeout = args.get("timeout")

    # 将参数合并到 kwargs 中传给 strategy
    kwargs = backtest_kwargs.copy()
    if params and _is_functional_strategy(strategy_cls):
        # 函数式策略没有构造器，参数必须经 context 注入 ctx。
        # 若沿用 kwargs.update(params)，参数会被静默丢弃，
        # 导致所有参数组合返回完全相同的结果。
        merged_context = dict(kwargs.get("context") or {})
        merged_context.update(params)
        kwargs["context"] = merged_context
    else:
        kwargs.update(params)
    _keep_callers_run_info(kwargs, params, backtest_kwargs)

    # 动态计算 warmup_period
    if warmup_calc:
        try:
            dynamic_warmup = warmup_calc(params)
            base_warmup = kwargs.get("warmup_period", 0)
            kwargs["warmup_period"] = max(base_warmup, dynamic_warmup)
        except Exception as exc:
            logger.warning(
                "Failed to calculate dynamic warmup period: %s",
                exc,
            )

    start_time = time.time()
    metrics: Dict[str, Any] = {}
    error_msg: Optional[str] = None

    if timeout:
        # 使用线程运行回测，支持超时
        result_container: Dict[str, Any] = {}
        # 每组一个停止标志: 一个标志只停一次会话, 复用会让下一组刚开跑就被停掉。
        stop_flag = StopFlag()
        t = threading.Thread(
            target=_run_backtest_safe,
            args=(strategy_cls, kwargs, result_container),
            kwargs={"stop_flag": stop_flag},
            daemon=True,
        )
        t.start()
        t.join(timeout)

        if t.is_alive():
            # 超时: 置位停止标志, 让引擎在下一个时间片前正常收尾后退出线程。
            # 不这样做的话, 超时的那一组会带着引擎和行情继续跑, 下一组再开一个
            # 线程; 线程互相抢占后后续每组都超时, 线程与内存随组合数线性增长。
            stop_flag.set()
            t.join(_STOP_GRACE_SECONDS)
            if t.is_alive():
                # 策略阻塞在回调里(死循环等), 引擎读不到停止标志。继续下一组只会
                # 再堆一个线程, 所以中止整个优化, 已完成的结果仍在 db_path 里。
                raise RuntimeError(
                    f"参数组合 {params} 的回测超过 {timeout} 秒, 置位停止后 "
                    f"{_STOP_GRACE_SECONDS} 秒内仍未停下: 策略可能阻塞在回调里, "
                    "无法中断。已中止整个参数优化, 避免继续堆积线程与内存。"
                )
            error_msg = f"Timeout after {timeout} seconds"
            metrics = {"error": error_msg}
            # 设置默认 bad metrics 以便后续排序不报错
            metrics["sharpe_ratio"] = -999.0
            metrics["total_return"] = -999.0
        else:
            # 正常结束
            if "error" in result_container:
                error_msg = result_container["error"]
                metrics = {"error": error_msg}
                metrics["sharpe_ratio"] = -999.0
                metrics["total_return"] = -999.0
            else:
                metrics = result_container.get("metrics", {})

    else:
        # 直接运行
        try:
            kwargs["show_progress"] = False
            result = run_backtest(strategy=strategy_cls, **kwargs)
            metrics_df = result.metrics_df
            if "Backtest" in metrics_df.columns:
                metrics = cast(Dict[str, Any], metrics_df["Backtest"].to_dict())
            else:
                metrics = cast(Dict[str, Any], metrics_df.iloc[:, 0].to_dict())
        except Exception as e:
            error_msg = str(e)
            metrics = {"error": error_msg}
            metrics["sharpe_ratio"] = -999.0
            metrics["total_return"] = -999.0

    duration = time.time() - start_time

    return OptimizationResult(
        params=params, metrics=metrics, duration=duration, error=error_msg
    )


def _init_worker_logging(
    log_queue: Any, shared_kwargs: Optional[Dict[str, Any]] = None
) -> None:
    """Initialize worker logger with queue handler and shared backtest kwargs."""
    global _WORKER_LOG_QUEUE, _WORKER_SHARED_KWARGS
    _WORKER_LOG_QUEUE = log_queue
    _WORKER_SHARED_KWARGS = shared_kwargs
    if log_queue is None:
        return
    logger = get_logger()
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    logger.addHandler(QueueHandler(log_queue))


class JSONEncoder(json.JSONEncoder):
    """Custom JSON Encoder for numpy types."""

    def default(self, obj: Any) -> Any:
        """Encode object."""
        if obj is pd.NaT:
            return None
        if isinstance(obj, pd.Timestamp):
            if pd.isna(obj):
                return None
            return obj.isoformat()
        if isinstance(obj, pd.Timedelta):
            return obj.total_seconds()
        if isinstance(obj, (datetime, date, datetime_time)):
            return obj.isoformat()
        if isinstance(obj, timedelta):
            return obj.total_seconds()
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            if np.isnan(obj) or np.isinf(obj):
                return None
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def _assert_parallel_pickleable(
    strategy: Type[Strategy],
    backtest_kwargs: Mapping[str, Any],
    warmup_calc: Optional[Any],
) -> None:
    """
    Validate critical multiprocessing inputs are pickle-serializable.

    :param strategy: 策略类
    :param backtest_kwargs: run_backtest kwargs (不包含 data)
    :param warmup_calc: 动态预热函数
    :raises TypeError: 当关键输入无法序列化时抛出
    """
    strategy_module = getattr(strategy, "__module__", "")
    if strategy_module == "__main__":
        raise TypeError(
            "Parallel optimization requires strategy class importable from module, "
            "but got strategy defined in __main__. "
            "Please move strategy class to a module file."
        )

    checks: List[tuple[str, Any]] = [("strategy", strategy)]
    if warmup_calc is not None:
        checks.append(("warmup_calc", warmup_calc))

    sensitive_keys = (
        "fill_policy",
        "on_event",
        "initialize",
        "on_start",
        "on_stop",
        "on_tick",
        "on_order",
        "on_trade",
        "on_timer",
        "pre_trade_checks",
    )
    for key in sensitive_keys:
        if key in backtest_kwargs:
            checks.append((f"kwargs['{key}']", backtest_kwargs[key]))

    for label, obj in checks:
        try:
            pickle.dumps(obj)
        except Exception as e:
            raise TypeError(
                "run_grid_search with max_workers>1 requires pickle-serializable "
                f"arguments, but {label} failed: {e}. "
                "Tips: use fill_policy dict and avoid lambda/local callbacks, "
                "and ensure strategy class is defined in importable module."
            ) from e


def _validate_strategy_param_grid_keys(
    strategy: Type[Strategy], param_grid: Mapping[str, Sequence[Any]]
) -> None:
    """按 __param_model__ 校验网格键名/类型/约束（越界即报错）."""
    # 防御性：函数式策略等非 Strategy 子类没有 __param_model__, 跳过校验。
    # 注意 Strategy 子类的 __param_model__ 恒非 None, 空模型意味着「未声明任何
    # 内联字段」而非「豁免校验」, 其网格键会全部落入 unknown 并按遗留写法报错。
    model = getattr(strategy, "__param_model__", None)
    if model is None:
        return
    field_names = set(model.model_fields)
    unknown = sorted(str(k) for k in param_grid if str(k) not in field_names)
    if unknown:
        # 只看该类自身命名空间里的 __init__(不含继承而来), 用于识别"半迁移"场景
        # 下 unknown key 实际是 __init__ 里忘迁的命名参数, 而非拼写错误。
        own_init = vars(strategy).get("__init__")
        init_arg_names = (
            _legacy_init_arg_names_impl(own_init) if own_init is not None else []
        )
        raise TypeError(
            unknown_param_message(
                unknown_keys=unknown,
                declared_fields=sorted(field_names),
                strategy_label=f"{strategy.__module__}.{strategy.__name__}",
                context="param_grid",
                init_signature_names=init_arg_names,
            )
        )
    # 逐参数逐候选值校验（含类型/ge/le/choices），失败信息包含字段名
    for key, values in param_grid.items():
        for value in values:
            validate_strategy_params(strategy, {str(key): value})


def _save_result_to_db(
    db_path: str, strategy_name: str, result: OptimizationResult
) -> None:
    """Save a single result to SQLite."""
    try:
        import sqlite3

        with sqlite3.connect(db_path) as conn:
            cursor = conn.cursor()
            # Serialize
            params_json = json.dumps(result.params, sort_keys=True, cls=JSONEncoder)
            metrics_json = json.dumps(result.metrics, cls=JSONEncoder)

            cursor.execute(
                """
                INSERT OR IGNORE INTO optimization_results
                (strategy_name, params_json, metrics_json, duration, error)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    strategy_name,
                    params_json,
                    metrics_json,
                    result.duration,
                    result.error,
                ),
            )
            conn.commit()
    except Exception as e:
        logger.warning("Failed to save result to DB at %s: %s", db_path, e)


# 失败占比超过这个比例时额外给一条 warning: 个别组合失败是正常的(参数越界、
# 数据不足), 但过半失败几乎总意味着策略本身或数据有问题, 而不是参数不好。
_HIGH_FAILURE_RATIO = 0.5


def _log_optimization_summary(
    results: List[OptimizationResult],
    worker_crashed: int,
    elapsed: float,
) -> None:
    """汇总本轮优化的成功/失败数, 收尾时打一行.

    逐条 ``logger.error`` 在几百个组合的网格里会被淹没, 用户无从判断"崩了 3 个"
    还是"崩了 200 个" —— 而这两种情况的应对完全不同(前者忽略, 后者要查策略或
    调小 ``max_workers``)。这里对齐 LEAN 的 ``_completedBacktest`` /
    ``_failedBacktest`` 分列口径。

    :param results: 本轮新产生的结果(不含 ``db_path`` 跳过的历史结果)
    :param worker_crashed: 其中因 worker 进程级死亡而失败的个数
    :param elapsed: 本轮耗时(秒)
    """
    total = len(results)
    if total == 0:
        return
    failed = sum(1 for r in results if r.error is not None)
    detail = f" (worker 崩溃 {worker_crashed})" if worker_crashed else ""
    logger.info(
        "优化完成: 成功 %s, 失败 %s%s, 共 %s 组, 耗时 %.1fs",
        total - failed,
        failed,
        detail,
        total,
        elapsed,
    )
    if failed and failed / total >= _HIGH_FAILURE_RATIO:
        logger.warning(
            "失败占比 %.0f%% (%s/%s) 偏高, 建议检查策略与数据; "
            "若失败集中在 worker 崩溃, 多为内存不足, 可调小 max_workers 或分批优化。",
            failed / total * 100,
            failed,
            total,
        )


def _all_failed_message(results: List[OptimizationResult]) -> str:
    """构造"全部组合失败"的报错信息: 总组数、最常见的前 3 种错误、应对提示."""
    counts: Dict[str, int] = {}
    for r in results:
        key = str(r.error)[:200]
        counts[key] = counts.get(key, 0) + 1
    top = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:3]
    lines = [f"  - ({n} 次) {err}" for err, n in top]
    return (
        f"run_grid_search: 全部 {len(results)} 组参数都运行失败。"
        "最常见的错误:\n" + "\n".join(lines) + "\n"
        "这通常是策略或数据本身的问题, 而不是参数不好; 请先用单组参数调用 "
        "run_backtest 复现并排查。传 raise_on_all_failed=False 可改为返回结果表。"
    )


def run_grid_search(
    strategy: Type[Strategy],
    param_grid: Mapping[str, Sequence[Any]],
    data: Any = None,
    max_workers: Optional[int] = None,
    sort_by: Union[str, List[str]] = "sharpe_ratio",
    ascending: Union[bool, List[bool]] = False,
    return_df: bool = True,
    warmup_calc: Optional[Any] = None,
    constraint: Optional[Any] = None,
    result_filter: Optional[Any] = None,
    timeout: Optional[float] = None,
    max_tasks_per_child: Optional[int] = None,
    db_path: Optional[str] = None,
    forward_worker_logs: bool = False,
    raise_on_all_failed: bool = True,
    run_info: Optional[Mapping[str, Any]] = None,
    **kwargs: Any,
) -> Union[pd.DataFrame, List[OptimizationResult]]:
    """
    运行参数优化 (Grid Search).

    :param strategy: 策略类
    :param param_grid: 参数网格，例如 {'period': [10, 20], 'factor': [0.5, 1.0]}
    :param data: 回测数据 (DataFrame, Dict[str, DataFrame], or List[Bar])
    :param max_workers: 并行进程数，默认 CPU 核心数
    :param sort_by: 结果排序指标 (默认: "sharpe_ratio")，支持单字段或多字段列表
    :param ascending: 排序方向 (默认: False, 即降序)，支持单值或多值列表
    :param return_df: 是否返回 DataFrame 格式 (默认: True)
    :param warmup_calc: 动态计算预热期的函数，接收 params 字典，返回 int (默认: None)
    :param constraint: 参数约束函数，接收 params 字典，返回 bool。True 表示保留，
                       False 表示过滤 (默认: None)
    :param result_filter: 结果筛选函数，接收 metrics 字典，返回 bool。True 表示保留，
                          False 表示过滤 (默认: None)
    :param timeout: 单次任务超时时间 (秒, 默认: None)。超时后置位该组任务的
                    :class:`StopFlag`, 引擎在下一个时间片前收尾, 该组记为超时;
                    若宽限期内仍停不下来(策略阻塞在回调里), 整个优化中止并抛
                    ``RuntimeError``, 已完成的结果仍留在 ``db_path`` 里
    :param max_tasks_per_child: Worker 进程执行多少个任务后重启 (默认: None)。
                                设置 1 可以避免内存泄漏或超时线程残留。
    :param db_path: SQLite 数据库路径 (可选)。如果提供，将支持断点续传和增量保存。
    :param forward_worker_logs: 并行时是否将子进程策略日志回传主进程 (默认: False)
    :param raise_on_all_failed: 所有组合(含 ``db_path`` 续跑读出的历史结果)都失败时
                                是否抛 ``RuntimeError`` (默认: True)。全部失败几乎
                                总是策略或数据本身的问题; 传 False 则照旧返回
                                每行都带 error、sharpe_ratio=-999 的结果表。部分
                                失败时不受影响, 只打 warning
    :param run_info: 运行信息, 同 ``run_backtest(run_info=)``。在派发任务之前校验,
                     每组参数的回测(含子进程里的)都收到同一份内容
    :param kwargs: 传递给 run_backtest 的其他参数 (symbol, cash, etc.)
    :return: 优化结果 (DataFrame 或 List[OptimizationResult])
    :raises RuntimeError: ``raise_on_all_failed`` 为真且没有任何一组成功
    """
    backtest_kwargs = _resolve_optimization_backtest_kwargs(data, dict(kwargs))
    backtest_kwargs.setdefault("strict_strategy_params", True)
    # 先在主进程校验, 不合规时在派发任务之前报错; 传给子任务的是普通 dict, 由每次
    # run_backtest 重新校验、冻结。
    checked_run_info = plain_run_info(run_info)
    if checked_run_info is not None:
        backtest_kwargs["run_info"] = checked_run_info
    if (
        "execution_mode" in backtest_kwargs
        or "timer_execution_policy" in backtest_kwargs
    ):
        raise ValueError(
            "run_grid_search no longer accepts execution_mode/timer_execution_policy; "
            "please use fill_policy"
        )
    strict_strategy_params = bool(backtest_kwargs.get("strict_strategy_params", False))
    if strict_strategy_params:
        _validate_strategy_param_grid_keys(strategy, param_grid)

    # 1. 生成参数组合
    keys = param_grid.keys()
    values = param_grid.values()
    param_combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

    # 1.5 应用约束过滤
    if constraint:
        original_count = len(param_combinations)
        param_combinations = [p for p in param_combinations if constraint(p)]
        filtered_count = len(param_combinations)
        if original_count != filtered_count:
            logger.info(
                "Constraint filtered %s combinations (%s -> %s)",
                original_count - filtered_count,
                original_count,
                filtered_count,
            )

    # 1.6 断点续传 (如果有 db_path)
    existing_results = []
    if db_path:
        try:
            import sqlite3

            with sqlite3.connect(db_path) as conn:
                # 检查表是否存在
                cursor = conn.cursor()
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS optimization_results (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        strategy_name TEXT,
                        params_json TEXT UNIQUE,
                        metrics_json TEXT,
                        duration REAL,
                        error TEXT,
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                conn.commit()

                # 读取已有的结果
                cursor.execute(
                    "SELECT params_json, metrics_json, duration, error "
                    "FROM optimization_results WHERE strategy_name = ?",
                    (strategy.__name__,),
                )
                rows = cursor.fetchall()

                existing_params_set = set()
                for row in rows:
                    p_json, m_json, dur, err = row
                    try:
                        # 尝试解析 JSON
                        p = json.loads(p_json)
                        # 将 params 转为 tuple sorted items 以便比较
                        # (因为 list 不可哈希, dict 也不可哈希)
                        # 这里我们简单使用 json string 作为 key
                        # (假设 json 序列化是确定性的)
                        # 为了更健壮，我们应该重新序列化一遍 param_combinations
                        # 中的 param 来比较
                        existing_params_set.add(p_json)

                        m = json.loads(m_json)
                        existing_results.append(
                            OptimizationResult(
                                params=p, metrics=m, duration=dur, error=err
                            )
                        )
                    except Exception:
                        continue

                if existing_results:
                    logger.info(
                        "Found %s existing results in DB. Resuming...",
                        len(existing_results),
                    )

                    # 过滤已完成的任务
                    # 注意：需要确保 param_combinations 的 json 序列化格式与 DB 中一致
                    # 简单起见，我们对 param_combinations 中的每个 param 进行同样的
                    # json dumps
                    new_combinations = []
                    skipped_count = 0
                    for p in param_combinations:
                        # 使用 sort_keys=True 确保顺序一致
                        p_str = json.dumps(p, sort_keys=True, cls=JSONEncoder)
                        if p_str in existing_params_set:
                            skipped_count += 1
                        else:
                            new_combinations.append(p)

                    param_combinations = new_combinations
                    logger.info(
                        "Skipped %s completed tasks. Remaining: %s",
                        skipped_count,
                        len(param_combinations),
                    )

        except Exception as e:
            logger.warning("Failed to access SQLite DB at %s: %s", db_path, e)

    total_combinations = len(param_combinations)

    # 3. 并行执行 (如果有剩余任务)
    new_results = []
    if total_combinations > 0:
        logger.info(
            "Running optimization for %s parameter combinations...",
            total_combinations,
        )
        optimization_started_at = time.time()

        # 窗口预热的按需取数函数在这里兑现一次(函数进不了工作进程)
        _resolve_window_preload_fetcher(
            strategy, param_combinations, data, backtest_kwargs
        )

        # 2. 准备任务
        tasks = []
        for params in param_combinations:
            tasks.append(
                {
                    "strategy_cls": strategy,
                    "params": params,
                    "backtest_kwargs": {"data": data, **backtest_kwargs},
                    "warmup_calc": warmup_calc,
                    "timeout": timeout,
                }
            )

        # 如果 max_workers 为 None，默认使用 os.cpu_count()
        if max_workers is None:
            max_workers = multiprocessing.cpu_count() or 1

        # 如果只有一个任务或 worker=1，直接运行
        # (除非设置了 timeout，需要线程支持，仍走单线程逻辑)
        worker_crashed = 0
        if max_workers == 1 or total_combinations == 1:
            for task in tqdm(tasks, desc="Optimizing"):
                result = _run_single_backtest(task)
                new_results.append(result)
                # 单线程模式下也可以实时写入 DB
                if db_path:
                    _save_result_to_db(db_path, strategy.__name__, result)
        else:
            # 使用 multiprocessing.Pool
            # 如果设置了 timeout，且未指定 max_tasks_per_child，建议设为 1 以清理线程
            if timeout is not None and max_tasks_per_child is None:
                max_tasks_per_child = 1
            _assert_parallel_pickleable(strategy, backtest_kwargs, warmup_calc)
            listener: Optional[QueueListener] = None
            log_queue: Any = None
            pool_initializer: Optional[Callable[[Any], object]] = None
            worker_log_forwarding_active = False
            if forward_worker_logs:
                root_logger = get_logger()
                active_handlers = [
                    handler
                    for handler in root_logger.handlers
                    if not isinstance(handler, logging.NullHandler)
                ]
                if active_handlers:
                    log_queue = multiprocessing.Queue()
                    listener = QueueListener(
                        log_queue, *active_handlers, respect_handler_level=True
                    )
                    listener.start()
                    pool_initializer = _init_worker_logging
                    worker_log_forwarding_active = True
                else:
                    logger.warning(
                        "forward_worker_logs=True but no active logger handler "
                        "found in main process."
                    )
            if not worker_log_forwarding_active and not forward_worker_logs:
                logger.warning(
                    "max_workers>1 uses subprocess workers. Strategy self.log() "
                    "output may not be visible in the main process console."
                )
            # 构造参数按需组装 + cast: `max_tasks_per_child` 是 Python 3.11 新增的
            # keyword-only 参数, 而本项目 mypy 目标为 python_version="3.10", 该版本的
            # typeshed 存根三个 overload 都不含它 —— 直接传会报 call-overload, 且无论
            # 怎么改调用形式都匹配不上(不是调用写法问题, 是目标版本约束)。运行时按
            # requires-python 只会跑在 3.11+ 上, 参数本身有效。
            executor_kwargs: Dict[str, Any] = {
                "max_workers": max_workers,
                "max_tasks_per_child": max_tasks_per_child,
            }
            executor_kwargs["initializer"] = (
                pool_initializer
                if pool_initializer is not None
                else _init_worker_logging
            )
            # data 与公共回测参数随 initializer 每个 worker 只 pickle 一次；
            # 任务里去掉 data，避免每组参数都重复序列化整份行情。
            executor_kwargs["initargs"] = (log_queue, {"data": data, **backtest_kwargs})
            worker_tasks = [{**task, "backtest_kwargs": {}} for task in tasks]
            executor_factory = cast(Any, ProcessPoolExecutor)
            try:
                with executor_factory(**executor_kwargs) as executor:
                    # Submit 所有任务，保留 task 索引用于错误时重建 OptimizationResult
                    futures = {
                        executor.submit(_run_single_backtest, worker_task): idx
                        for idx, worker_task in enumerate(worker_tasks)
                    }

                    # 按完成顺序收集结果（非提交顺序）
                    completed = 0
                    with tqdm(total=total_combinations, desc="Optimizing") as pbar:
                        for future in as_completed(futures):
                            task_idx = futures[future]
                            task = tasks[task_idx]
                            task_params = cast(Dict[str, Any], task.get("params", {}))
                            try:
                                result = future.result()
                                new_results.append(result)
                                if db_path:
                                    _save_result_to_db(
                                        db_path, strategy.__name__, result
                                    )
                            except BrokenExecutor as e:
                                # Worker 进程级死亡（OOM/os._exit/被杀）
                                worker_crashed += 1
                                logger.error(
                                    "Worker crashed on task %d (params=%s): %s",
                                    task_idx,
                                    task_params,
                                    e,
                                )
                                # 将 worker 死亡落成失败结果，不再静默丢弃
                                error_result = OptimizationResult(
                                    params=task_params,
                                    metrics={
                                        "error": f"Worker crashed: {e}",
                                        "sharpe_ratio": -999.0,
                                        "total_return": -999.0,
                                    },
                                    duration=0.0,
                                    error=f"BrokenExecutor: {e}",
                                )
                                new_results.append(error_result)
                            except Exception as e:
                                # 其他异常(理论上不应到达, _run_single_backtest 已兜住)
                                logger.error(
                                    "Unexpected error on task %d (params=%s): %s",
                                    task_idx,
                                    task_params,
                                    e,
                                    exc_info=True,
                                )
                                error_result = OptimizationResult(
                                    params=task_params,
                                    metrics={
                                        "error": str(e),
                                        "sharpe_ratio": -999.0,
                                        "total_return": -999.0,
                                    },
                                    duration=0.0,
                                    error=str(e),
                                )
                                new_results.append(error_result)
                            finally:
                                completed += 1
                                pbar.update(1)
            finally:
                if listener is not None:
                    listener.stop()
                if log_queue is not None:
                    log_queue.close()
                    log_queue.join_thread()

        _log_optimization_summary(
            new_results, worker_crashed, time.time() - optimization_started_at
        )
    else:
        logger.info("All tasks completed. Returning existing results.")

    # 合并结果
    results = existing_results + new_results

    # 全部失败: 在 result_filter 之前判断(filter 清空结果不算失败)
    if raise_on_all_failed and results and all(r.error is not None for r in results):
        raise RuntimeError(_all_failed_message(results))

    # 4. 结果筛选
    if result_filter:
        original_count = len(results)
        results = [r for r in results if result_filter(r.metrics)]
        filtered_count = len(results)
        if original_count != filtered_count:
            logger.info(
                "Result filter removed %s combinations (%s -> %s)",
                original_count - filtered_count,
                original_count,
                filtered_count,
            )

    # 5. 排序结果
    # 确保 sort_by 字段存在，否则给默认值
    if isinstance(sort_by, list):
        # 多字段排序
        # Python 的 sort 是稳定的，可以多次排序来实现多键排序
        # 必须反向遍历 sort_by 列表
        # 如果 ascending 是列表，则对应每个键；如果是单个值，则统一应用
        if isinstance(ascending, bool):
            asc_list = [ascending] * len(sort_by)
        else:
            asc_list = ascending
            if len(asc_list) != len(sort_by):
                raise ValueError("Length of ascending list must match sort_by list")

        for key, asc in zip(reversed(sort_by), reversed(asc_list)):
            results.sort(
                key=lambda x: x.metrics.get(key, -float("inf")), reverse=not asc
            )
    else:
        # 单字段排序
        results.sort(
            key=lambda x: x.metrics.get(sort_by, -float("inf")), reverse=not ascending
        )

    # 失败的组合只有 error/sharpe_ratio/total_return, 取不到的指标按 -inf 排序,
    # 升序时会排到最前; 稳定分区, 保证失败行始终在所有成功行之后
    results = [r for r in results if r.error is None] + [
        r for r in results if r.error is not None
    ]

    if return_df:
        data_list = []
        for r in results:
            row = r.params.copy()
            row.update(r.metrics)
            row["_duration"] = r.duration
            data_list.append(row)
        return pd.DataFrame(data_list)

    return results


def run_walk_forward(
    strategy: Type[Strategy],
    param_grid: Mapping[str, Sequence[Any]],
    data: OptimizationData,
    train_period: int,
    test_period: int,
    metric: Union[str, List[str]] = "sharpe_ratio",
    ascending: Union[bool, List[bool]] = False,
    initial_cash: float = 100_000.0,
    warmup_period: int = 0,
    warmup_calc: Optional[Any] = None,
    constraint: Optional[Any] = None,
    result_filter: Optional[Any] = None,
    compounding: bool = False,
    timeout: Optional[float] = None,
    max_tasks_per_child: Optional[int] = None,
    run_info: Optional[Mapping[str, Any]] = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """
    执行 Walk-Forward Optimization (WFO).

    将数据切分为多个 "训练集+测试集" 片段，滚动优化参数并验证。

    :param strategy: 策略类
    :param param_grid: 参数网格
    :param data: 回测数据 (支持 DataFrame 或 Dict[str, DataFrame])
    :param train_period: 训练窗口长度 (Bar数量)
    :param test_period: 测试窗口长度 (Bar数量)
    :param metric: 优化目标指标 (默认: "sharpe_ratio")，支持多字段排序列表。
                   对应 run_grid_search 的 sort_by 参数。
    :param ascending: 排序方向 (默认: False, 即降序)，支持单值或多值列表。
                      对应 run_grid_search 的 ascending 参数。
    :param initial_cash: 初始资金 (默认: 100,000.0)
    :param warmup_period: 基础预热长度 (Bar数量)
    :param warmup_calc: 动态预热计算函数 (可选)
    :param constraint: 参数约束函数 (可选)
    :param result_filter: 结果筛选函数 (可选)
    :param compounding: 是否使用复利拼接结果 (True=复利, False=累加盈亏, 默认: False)
    :param timeout: 单次优化任务超时时间 (秒)
    :param max_tasks_per_child: Worker 重启频率
    :param run_info: 运行信息, 同 ``run_backtest(run_info=)``; 样本内网格搜索与
                     样本外回测都收到同一份内容
    :param kwargs: 透传给 run_grid_search 和 run_backtest 的其他参数。
                   其中 max_workers/db_path/forward_worker_logs/return_df 等
                   仅 run_grid_search 专用的键，在转发给样本外 run_backtest 前
                   会被过滤掉（参见 ``_GRID_SEARCH_ONLY_KWARGS``），不会传给
                   run_backtest。
    :return: 包含拼接后资金曲线的 DataFrame
    """
    kwargs = _resolve_optimization_backtest_kwargs(data, kwargs)
    checked_run_info = plain_run_info(run_info)
    if checked_run_info is not None:
        # 经 kwargs 同时转给样本内 run_grid_search 与样本外 run_backtest
        kwargs["run_info"] = checked_run_info
    requested_symbols = _normalize_symbol_values(kwargs.get("symbols"))
    prepared_data = _prepare_optimization_data(data)
    prepared_data = _filter_optimization_data_by_symbols(
        prepared_data,
        requested_symbols,
    )
    timeline = _build_optimization_timeline(prepared_data)
    total_len = len(timeline)
    if total_len < train_period + test_period:
        raise ValueError(
            f"Data length ({total_len}) is too short for "
            f"train ({train_period}) + test ({test_period})."
        )

    logger.info(
        "Starting Walk-Forward Optimization: Train=%s, Test=%s, Total Bars=%s",
        train_period,
        test_period,
        total_len,
    )

    oos_results = []
    current_capital = initial_cash

    # 滚动窗口循环
    # Step size is test_period
    for i in range(0, total_len - train_period - test_period + 1, test_period):
        train_start_idx = i
        train_end_idx = i + train_period
        oos_start_idx = train_end_idx
        oos_end_idx = min(oos_start_idx + test_period, total_len)

        train_start_time = timeline[train_start_idx]
        train_end_exclusive = (
            timeline[train_end_idx] if train_end_idx < total_len else None
        )
        train_end_time = timeline[train_end_idx - 1]
        oos_start_time = timeline[oos_start_idx]
        oos_end_exclusive = timeline[oos_end_idx] if oos_end_idx < total_len else None
        oos_end_time = timeline[oos_end_idx - 1]
        train_data = _slice_optimization_data(
            prepared_data,
            train_start_time,
            train_end_exclusive,
        )

        logger.info(
            "=== Window %s: Train [%s - %s] ===",
            i // test_period + 1,
            train_start_time,
            train_end_time,
        )

        # 2. 样本内优化 (Optimization)
        opt_results = run_grid_search(
            strategy=strategy,
            param_grid=param_grid,
            data=train_data,
            sort_by=metric,
            ascending=ascending,
            return_df=True,
            warmup_calc=warmup_calc,
            constraint=constraint,
            result_filter=result_filter,
            initial_cash=initial_cash,
            timeout=timeout,
            max_tasks_per_child=max_tasks_per_child,
            # 窗口内全部失败不抛, 保持 walk-forward 原有行为
            raise_on_all_failed=False,
            **kwargs,
        )

        if isinstance(opt_results, list) or opt_results.empty:
            logger.warning(
                "Optimization failed or returned no results. Skipping window."
            )
            continue

        # 窗口内每个组合都失败: 结果表非空但全是 -999 的失败行, 不能拿它的
        # 第一行当"最佳参数"去跑样本外
        if "error" in opt_results.columns and opt_results["error"].notna().all():
            top_error = str(opt_results["error"].mode().iloc[0])[:200]
            logger.warning(
                "Window %s: all %s parameter combinations failed in training "
                "(top error: %s). Skipping window.",
                i // test_period + 1,
                len(opt_results),
                top_error,
            )
            continue

        # 获取最佳参数: 取第一条成功的行(失败行已排在最后, 这里再防一层)
        if "error" in opt_results.columns:
            ok_rows = opt_results[opt_results["error"].isna()]
            best_row = ok_rows.iloc[0]
        else:
            best_row = opt_results.iloc[0]
        best_params = {k: best_row[k] for k in param_grid.keys()}

        # 显示排序指标的值
        metric_str = ""
        if isinstance(metric, list):
            metric_str = ", ".join([f"{m}={best_row.get(m, 0):.4f}" for m in metric])
        else:
            metric_str = f"{metric}={best_row.get(metric, 0):.4f}"

        logger.info("Best Params: %s (%s)", best_params, metric_str)

        # 计算实际需要的预热期
        current_warmup = warmup_period
        if warmup_calc:
            try:
                current_warmup = max(current_warmup, warmup_calc(best_params))
            except Exception:
                pass

        slice_start_idx = max(0, oos_start_idx - current_warmup)
        slice_start_time = timeline[slice_start_idx]
        test_data_with_warmup = _slice_optimization_data(
            prepared_data,
            slice_start_time,
            oos_end_exclusive,
        )

        # 4. 样本外验证 (Backtest)
        # 使用最佳参数运行回测
        # 注意：这里我们使用一个新的 initial_cash 进行回测，后续再拼接
        backtest_kwargs = {
            k: v for k, v in kwargs.items() if k not in _GRID_SEARCH_ONLY_KWARGS
        }
        if best_params and _is_functional_strategy(strategy):
            # 与 _run_single_backtest 同理：函数式策略没有构造器，
            # 最佳参数必须经 context 注入 ctx，否则样本外回测会静默使用
            # 策略内部默认值，导致拼接出的净值曲线与日志打印的 Best Params 不符。
            merged_context = dict(backtest_kwargs.get("context") or {})
            merged_context.update(best_params)
            backtest_kwargs["context"] = merged_context
        else:
            backtest_kwargs.update(best_params)
        _keep_callers_run_info(backtest_kwargs, best_params, kwargs)
        backtest_kwargs["initial_cash"] = initial_cash
        backtest_kwargs["warmup_period"] = current_warmup

        logger.info(
            "Test [%s - %s] (Warmup: %s)",
            oos_start_time,
            oos_end_time,
            current_warmup,
        )

        bt_result = run_backtest(
            strategy=strategy, data=test_data_with_warmup, **backtest_kwargs
        )

        # 5. 提取并拼接结果
        equity_curve = bt_result.equity_curve

        if equity_curve.empty:
            logger.warning("Empty equity curve in OOS.")
            continue

        # 处理时区不匹配问题
        idx = equity_curve.index
        # Cast to DatetimeIndex to access .tz
        dt_idx = (
            cast(pd.DatetimeIndex, idx) if isinstance(idx, pd.DatetimeIndex) else None
        )

        if (
            dt_idx is not None
            and dt_idx.tz is not None
            and oos_start_time.tzinfo is None
        ):
            # 如果结果有时区但原始数据没有，假设原始数据是本地时间并本地化
            # 或者将结果转换为 naive (不太推荐，可能丢失信息)
            # 这里尝试将 oos_start_time 本地化到结果的时区
            try:
                oos_start_time = oos_start_time.tz_localize(dt_idx.tz)
            except Exception:
                # 如果失败 (例如可能是 UTC)，尝试转为 naive 进行比较
                equity_curve = equity_curve.tz_localize(None)
        elif (
            dt_idx is None or dt_idx.tz is None
        ) and oos_start_time.tzinfo is not None:
            equity_curve = equity_curve.tz_localize(oos_start_time.tzinfo)

        # 过滤时间段
        valid_equity = equity_curve[equity_curve.index >= oos_start_time]
        if valid_equity.empty:
            logger.warning("No equity data in valid OOS period.")
            continue
        # 本段样本外收益的基准: 样本外起点前最后一个权益点。预热期内不调 on_bar, 但
        # on_after_trading 等回调照常触发, 策略在那里下单时预热段就有盈亏; 以
        # initial_cash 为基准会把这部分算进样本外。预热段没有成交时该点就等于
        # initial_cash, 结果不变; 没有预热段(warmup 为 0)时退回 initial_cash。
        pre_oos_equity = equity_curve[equity_curve.index < oos_start_time]
        segment_base = (
            float(pre_oos_equity.iloc[-1]) if not pre_oos_equity.empty else initial_cash
        )
        if segment_base <= 0:
            segment_base = initial_cash

        # 拼接逻辑
        if compounding:
            # 复利模式：计算收益率并累乘
            # 收益率 = (当前净值 - 上一刻净值) / 上一刻净值
            # 但这里我们是基于一段独立的 equity curve
            # 计算该段的收益率序列
            returns = valid_equity.pct_change().fillna(0)
            # 第一个点的收益率相对本段基准(样本外起点前的权益)计算
            first_ret = (valid_equity.iloc[0] - segment_base) / segment_base
            returns.iloc[0] = first_ret

            # 将收益率记录下来，最后统一计算？
            # 或者直接计算调整后的净值
            # 累积净值 = current_capital * (1 + returns).cumprod()
            # 这种方式每一段的起点是上一段的终点

            # 简单做法：将收益率序列存起来，最后统一 cumprod
            # 但我们需要返回 DataFrame，最好包含 params
            segment_df = pd.DataFrame({"return": returns})
            segment_df["equity"] = (
                current_capital * (1 + segment_df["return"]).cumprod()
            )
            current_capital = segment_df["equity"].iloc[-1]

        else:
            # 累加模式 (默认)：计算 PnL 并累加
            # PnL = 当前净值 - 本段基准(样本外起点前的权益)
            pnl = valid_equity - segment_base

            # 调整后的净值 = 上一段结束资金 + 当前段PnL
            adjusted_equity = current_capital + pnl
            segment_df = pd.DataFrame({"equity": adjusted_equity})
            current_capital = adjusted_equity.iloc[-1]

        # 添加元数据
        segment_df["train_start"] = train_start_time
        segment_df["train_end"] = train_end_time
        for k, v in best_params.items():
            segment_df[k] = v

        oos_results.append(segment_df)

    if not oos_results:
        logger.warning("Walk-Forward Optimization produced no results.")
        return pd.DataFrame()

    # 6. 合并所有片段
    final_df = pd.concat(oos_results)

    # 填补空缺 (如果时间不连续) ? WFO 通常是连续的
    return final_df
