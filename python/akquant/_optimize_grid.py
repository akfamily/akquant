"""参数网格搜索入口.

从 ``optimize.py`` 拆出: 可 pickle 校验、参数网格键校验与 ``run_grid_search``
（串行/多进程调度、超时停止、结果收集与汇总）。
"""

import itertools
import json
import logging
import multiprocessing
import pickle
import time
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor, as_completed
from logging.handlers import QueueListener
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

import pandas as pd
from tqdm import tqdm  # type: ignore

from ._optimize_data import (
    _resolve_optimization_backtest_kwargs,
    _resolve_window_preload_fetcher,
)
from ._optimize_results import (
    JSONEncoder,
    OptimizationResult,
    _all_failed_message,
    _log_optimization_summary,
    _save_result_to_db,
)
from ._optimize_worker import (
    _init_worker_logging,
    _run_single_backtest,
)
from .log import get_logger
from .params import unknown_param_message
from .params_adapter import validate_strategy_params
from .strategy import Strategy
from .strategy import _legacy_init_arg_names as _legacy_init_arg_names_impl
from .strategy.run_info import plain_run_info

logger = get_logger("optimize")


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
