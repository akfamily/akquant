"""run_backtest 调度(子进程 + 超时) 与 get_run_details 分页读取.

每次回测一个新的 ``python -m akquant.mcp.worker`` 子进程: 子进程隔离了死循环、
Rust panic、``sys.exit`` 与状态残留。
"""

from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, cast

import pandas as pd

from . import ServiceError
from .data import dataset_file
from .paths import (
    PathArg,
    ServiceConfig,
    prune_runs,
    resolve_in_root,
    write_json_atomic,
)
from .records import frame_to_records

ALLOWED_CONFIG = frozenset(
    {
        # 资金与费用
        "initial_cash",
        "commission_rate",
        "commission_policy",
        "stamp_tax_rate",
        "transfer_fee_rate",
        "min_commission",
        # 撮合
        "slippage",
        "volume_limit_pct",
        # 市场规则与时段
        "default_sellable_after_days",
        "lot_size",
        "timezone",
        "sessions",
        "trading_calendar",
        # 数据窗口
        "symbols",
        "start_time",
        "end_time",
        "history_depth",
        "warmup_period",
        "catalog_path",
        "broker_profile",
        # 风险与策略运行时
        "risk_config",
        "strategy_runtime_config",
        "runtime_config_override",
        "strategy_id",
        "strategy_max_order_value",
        "strategy_max_order_size",
        "strategy_max_position_size",
        "strategy_max_daily_loss",
        "strategy_max_drawdown",
    }
)
#: 值按项目根目录解析成绝对路径后再交给引擎的 config 字段
PATH_CONFIG_KEYS = ("catalog_path",)
SECTIONS = ("trades", "orders", "equity", "logs")
TIMEOUT_MIN, TIMEOUT_MAX = 1, 1800
KILL_GRACE_S = 5
LOG_TAIL = 30
MAX_LINE_CHARS = 500
_RUN_LOCK = threading.Lock()
MAX_LIMIT = 1000
COMPARE_MAX = 10
_RUN_ID_RE = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")


def _new_run_id() -> str:
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"


def _read_lines(path: Path) -> List[str]:
    if not path.is_file():
        return []
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def _clip(text: str) -> str:
    if len(text) > MAX_LINE_CHARS:
        return text[:MAX_LINE_CHARS] + "…"
    return text


def _crash_error(returncode: Optional[int], last_line: str = "") -> Dict[str, Any]:
    suffix = f": {last_line}" if last_line else ""
    return {
        "phase": "engine",
        "type": "WorkerCrashed",
        "message": f"回测子进程异常退出(exit code {returncode}), 未生成结果{suffix}",
        "user_frames": [],
        "innermost_framework_frame": None,
        "hint": None,
    }


def _spawn(cfg: ServiceConfig, run_dir: Path, timeout_s: int) -> Tuple[bool, int]:
    """启动 worker 并等待; 返回 (是否超时, 退出码)."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    cmd = [sys.executable, "-m", "akquant.mcp.worker", str(run_dir)]
    with open(run_dir / "output.log", "wb") as log:
        # stdin 必须是 DEVNULL: 本进程的 stdin 是 MCP 协议通道
        proc = subprocess.Popen(
            cmd,
            cwd=str(run_dir),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
        )
        try:
            proc.wait(timeout=timeout_s)
            return False, proc.returncode
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=KILL_GRACE_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            return True, proc.returncode


def _normalize_config(cfg: ServiceConfig, options: Dict[str, Any]) -> Dict[str, Any]:
    """把 config 里的路径字段解析成绝对路径(相对路径按项目根目录)."""
    out = dict(options)
    for key in PATH_CONFIG_KEYS:
        raw = out.get(key)
        if raw is not None:
            out[key] = str(resolve_in_root(cfg, raw))
    return out


def run_backtest(
    cfg: ServiceConfig,
    path: PathArg,
    dataset_id: str,
    config: Optional[Dict[str, Any]] = None,
    strategy_params: Optional[Dict[str, Any]] = None,
    strategy_attr: Optional[str] = None,
    timeout_s: int = 120,
) -> Dict[str, Any]:
    """在子进程里跑一次回测, 返回结构化摘要(同时写入 summary.json)."""
    strategy = resolve_in_root(cfg, path)
    if not strategy.is_file():
        raise ServiceError(f"策略文件不存在: {path}")
    data_path = dataset_file(cfg, dataset_id)
    options = dict(config or {})
    unknown = sorted(set(options) - ALLOWED_CONFIG)
    if unknown:
        allowed = sorted(ALLOWED_CONFIG)
        raise ServiceError(f"config 不支持字段 {unknown}; 允许: {allowed}")
    options = _normalize_config(cfg, options)
    if not TIMEOUT_MIN <= timeout_s <= TIMEOUT_MAX:
        raise ServiceError(f"timeout_s 取值范围 {TIMEOUT_MIN}~{TIMEOUT_MAX}")
    run_id = _new_run_id()
    run_dir = cfg.runs_dir / run_id
    with _RUN_LOCK:
        prune_runs(cfg, cfg.max_runs - 1)
        run_dir.mkdir(parents=True)
    request = {
        "root": str(cfg.root),
        "strategy_path": str(strategy),
        "dataset_path": str(data_path),
        "config": options,
        "strategy_params": strategy_params,
        "strategy_attr": strategy_attr,
    }
    write_json_atomic(run_dir / "request.json", request)
    started = time.monotonic()
    timed_out, returncode = _spawn(cfg, run_dir, timeout_s)
    elapsed = round(time.monotonic() - started, 3)
    summary_path = run_dir / "summary.json"
    lines = [t for t in _read_lines(run_dir / "output.log") if t.strip()]
    body: Dict[str, Any]
    if timed_out:
        body = {
            "status": "timeout",
            "message": f"回测超过 {timeout_s} 秒未结束, 子进程已终止",
        }
    elif summary_path.is_file():
        raw = summary_path.read_text(encoding="utf-8")
        body = cast(Dict[str, Any], json.loads(raw))
    else:
        last = _clip(lines[-1].strip()) if lines else ""
        body = {
            "status": "error",
            "error": _crash_error(returncode, last),
            "warnings": [],
        }
    summary = {
        "run_id": run_id,
        **body,
        "elapsed_s": elapsed,
        "log_tail": [_clip(t) for t in lines[-LOG_TAIL:]],
    }
    write_json_atomic(summary_path, summary)
    return summary


def list_runs(cfg: ServiceConfig, limit: int = 20) -> Dict[str, Any]:
    """列出最近的 run(按目录 mtime 倒序), 只读摘要里的关键字段.

    完整摘要用 ``get_run_details(run_id, "logs")`` 等分页读取; 这里用于先确认
    有哪些 run、是否成功、指标如何, 避免重复回测。
    """
    if not 1 <= limit <= MAX_LIMIT:
        raise ServiceError(f"limit 取值范围 1~{MAX_LIMIT}")
    if not cfg.runs_dir.is_dir():
        return {"runs": [], "total": 0}
    stamped: List[Tuple[int, str, Path]] = []
    for path in cfg.runs_dir.iterdir():
        try:
            if path.is_dir():
                stamped.append((path.stat().st_mtime_ns, path.name, path))
        except FileNotFoundError:  # 并发清理时目录刚好消失
            continue
    total = len(stamped)
    items: List[Dict[str, Any]] = []
    for _, name, path in sorted(stamped, reverse=True)[:limit]:
        summary: Dict[str, Any] = {}
        summary_path = path / "summary.json"
        if summary_path.is_file():
            try:
                summary = cast(
                    Dict[str, Any],
                    json.loads(summary_path.read_text(encoding="utf-8")),
                )
            except (OSError, ValueError):
                summary = {}
        request: Dict[str, Any] = {}
        request_path = path / "request.json"
        if request_path.is_file():
            try:
                request = cast(
                    Dict[str, Any],
                    json.loads(request_path.read_text(encoding="utf-8")),
                )
            except (OSError, ValueError):
                request = {}
        metrics = summary.get("metrics") or {}
        strategy_path = request.get("strategy_path")
        items.append(
            {
                "run_id": name,
                "status": summary.get("status", "unknown"),
                "strategy": (Path(str(strategy_path)).name if strategy_path else None),
                "elapsed_s": summary.get("elapsed_s"),
                "total_return_pct": metrics.get("total_return_pct"),
                "closed_trade_count": metrics.get("closed_trade_count"),
                "has_trades": (path / "trades.parquet").is_file(),
            }
        )
    return {"runs": items, "total": total, "limit": limit}


def compare_runs(cfg: ServiceConfig, run_ids: List[str]) -> Dict[str, Any]:
    """把多次回测的核心指标并排放在一起, 便于比较参数或版本差异.

    只读各 run 的 summary.json, 不重跑; 指标键取所有 run 的并集。
    """
    if not 2 <= len(run_ids) <= COMPARE_MAX:
        raise ServiceError(f"run_ids 需要 {2}~{COMPARE_MAX} 个")
    if len(set(run_ids)) != len(run_ids):
        raise ServiceError("run_ids 不能重复")
    rows: List[Dict[str, Any]] = []
    for run_id in run_ids:
        if not _RUN_ID_RE.fullmatch(run_id):
            raise ServiceError(f"run_id 格式不对: {run_id!r}")
        summary_path = cfg.runs_dir / run_id / "summary.json"
        if not summary_path.is_file():
            raise ServiceError(f"找不到 run 或它还没有结果: {run_id}")
        summary = cast(
            Dict[str, Any], json.loads(summary_path.read_text(encoding="utf-8"))
        )
        rows.append(
            {
                "run_id": run_id,
                "status": summary.get("status", "unknown"),
                "elapsed_s": summary.get("elapsed_s"),
                "metrics": summary.get("metrics") or {},
            }
        )
    metric_keys = sorted({key for row in rows for key in row["metrics"]})
    return {"runs": rows, "metric_keys": metric_keys}


def get_run_details(
    cfg: ServiceConfig,
    run_id: str,
    section: str,
    offset: int = 0,
    limit: int = 100,
) -> Dict[str, Any]:
    """分页读取一次回测的成交 / 委托 / 日频权益 / 日志."""
    if not _RUN_ID_RE.fullmatch(run_id):
        raise ServiceError(f"run_id 格式不对: {run_id!r}")
    if section not in SECTIONS:
        raise ServiceError(f"section 只能是 {', '.join(SECTIONS)} 之一")
    if offset < 0:
        raise ServiceError("offset 不能为负")
    if not 1 <= limit <= MAX_LIMIT:
        raise ServiceError(f"limit 取值范围 1~{MAX_LIMIT}")
    run_dir = cfg.runs_dir / run_id
    if not run_dir.is_dir():
        raise ServiceError(f"找不到 run_id: {run_id}(可能已被清理)")
    rows: List[Dict[str, Any]]
    if section == "logs":
        lines = _read_lines(run_dir / "output.log")
        total = len(lines)
        window = lines[offset : offset + limit]
        rows = [{"line": offset + i + 1, "text": t} for i, t in enumerate(window)]
    else:
        file = run_dir / f"{section}.parquet"
        if not file.is_file():
            raise ServiceError(
                f"这次回测没有 {section} 明细(回测失败或保存失败, "
                "见 run_backtest 返回的 warnings)"
            )
        df = pd.read_parquet(file)
        total = len(df)
        rows = frame_to_records(df.iloc[offset : offset + limit])
    return {
        "run_id": run_id,
        "section": section,
        "total": total,
        "offset": offset,
        "rows": rows,
    }
