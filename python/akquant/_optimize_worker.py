"""参数优化 worker 进程与单组回测执行.

从 ``optimize.py`` 拆出: worker 日志队列与共享回测参数的模块级状态、单组回测的
安全执行与结果容器、函数式策略判定、调用方 ``run_info`` 保留以及 worker 初始化。
"""

import threading
import time
from logging.handlers import QueueHandler
from typing import (
    Any,
    Dict,
    Mapping,
    Optional,
    Type,
    cast,
)

from ._optimize_data import (
    _normalize_backtest_symbol_kwargs,
)
from ._optimize_results import (
    OptimizationResult,
)
from .akquant import StopFlag
from .backtest import run_backtest
from .log import get_logger
from .strategy import Strategy

logger = get_logger("optimize")


_WORKER_LOG_QUEUE: Any = None


# 并行进程池经 initializer 下发一次的公共回测参数（含 data），任务里不再重复带
_WORKER_SHARED_KWARGS: Optional[Dict[str, Any]] = None


# 超时后等了这么久还没停下来的任务, 视为停不下来(策略卡在回调里), 中止整个优化。
# 引擎在时间片之间读停止标志, 正常回测一到两拍就结束; 5 秒只是兜底余量。
_STOP_GRACE_SECONDS = 5.0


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
