"""参数优化结果类型、序列化与汇总日志.

从 ``optimize.py`` 拆出: ``OptimizationResult`` 数据结构、JSON 编码器、结果落库、
优化汇总日志与全失败提示。
"""

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from datetime import time as datetime_time
from typing import (
    Any,
    Dict,
    List,
    Optional,
)

import numpy as np
import pandas as pd

from .log import get_logger

logger = get_logger("optimize")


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
