"""参数优化超时：超时的组合必须真正停下来，不能逐组堆积线程.

历史行为：``run_grid_search(max_workers=1, timeout=...)`` 把每组回测放在线程里，
``join(timeout)`` 到点后只把该组记为超时，线程带着引擎和行情继续跑，下一组又开
新线程；线程互相抢占后后续每组都超时，线程数与内存随组合数线性增长。

本文件的三个用例分别锁定：``run_backtest(stop_flag=)`` 能提前结束；
``run_grid_search`` 超时后不残留线程；停不下来的任务让整个优化中止而不是继续
开线程.
"""

from __future__ import annotations

import inspect
import threading
import time
from typing import Any, cast

import akquant._optimize_worker as optimize_worker
import numpy as np
import pandas as pd
import pytest
from akquant import StopFlag, Strategy, run_backtest, run_grid_search
from akquant import backtest as backtest_pkg
from akquant.params import IntParam


def _bars(n: int = 60_000) -> pd.DataFrame:
    """构造足够长、单次回测要跑一秒以上的分钟线."""
    idx = pd.date_range("2020-01-02 09:30", periods=n, freq="min")
    px = 100 + np.cumsum(np.random.default_rng(0).normal(0, 0.05, n))
    return pd.DataFrame(
        {
            "open": px,
            "high": px + 0.1,
            "low": px - 0.1,
            "close": px,
            "volume": 1000.0,
        },
        index=idx,
    )


class _Counting(Strategy):
    """记录实际跑过多少根 bar，用于判断是否提前停下."""

    n = IntParam(1, ge=1)
    seen = 0

    def on_bar(self, bar: Any) -> None:
        type(self).seen += 1


class _SlowCounting(_Counting):
    """每根 bar 多做一点计算，让单次回测明显长于 timeout."""

    spin = 300

    def on_bar(self, bar: Any) -> None:
        type(self).seen += 1
        total = 0
        for i in range(type(self).spin):
            total += i
        type(self).seen += 0 if total else 0


def _worker_threads() -> int:
    """只数回测线程：tqdm 首次使用会起一个常驻的 tqdm_monitor，与超时无关."""
    return sum(1 for t in threading.enumerate() if t.name.startswith("Thread-"))


def test_run_backtest_stop_flag_ends_run_early() -> None:
    """置位 StopFlag 后，回测在下一个时间片前收尾，不跑完全部 bar."""
    data = _bars()
    total = len(data)
    _Counting.seen = 0
    flag = StopFlag()
    box: dict[str, Any] = {}

    def worker() -> None:
        try:
            box["result"] = run_backtest(
                strategy=_Counting,
                data=data,
                symbols=["600000.SH"],
                initial_cash=100000.0,
                show_progress=False,
                stop_flag=flag,
            )
        except BaseException as exc:  # noqa: BLE001 - 线程内的异常要带回断言
            box["error"] = exc

    thread = threading.Thread(target=worker)
    thread.start()
    time.sleep(0.2)
    flag.set()
    thread.join(20)

    assert not thread.is_alive(), "置位 StopFlag 后回测仍未返回"
    assert "error" not in box, repr(box.get("error"))
    assert "result" in box
    assert _Counting.seen < total // 2, f"停止后仍跑了 {_Counting.seen}/{total} 根 bar"


def test_run_from_checkpoint_accepts_stop_flag() -> None:
    """续跑入口同样接受 stop_flag，避免两处回测入口口径不一."""
    assert "stop_flag" in inspect.signature(backtest_pkg.run_from_checkpoint).parameters


def test_grid_timeout_does_not_pile_up_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """超时的组合停下来后线程回收，峰值不随组合数增长."""
    monkeypatch.setattr(optimize_worker, "_STOP_GRACE_SECONDS", 2.0)

    data = _bars()
    total = len(data)
    _SlowCounting.seen = 0
    stop = threading.Event()
    peak = 0

    def watch() -> None:
        nonlocal peak
        while not stop.wait(0.02):
            peak = max(peak, threading.active_count())

    watcher = threading.Thread(target=watch, daemon=True, name="grid-watch")
    watcher.start()
    # 起点含监听线程自己；串行模式下同时最多一个回测线程，超时后收回前可能短暂
    # 出现两个，所以允许 +2；堆积时会随组合数线性增长，远超这个界。
    before = threading.active_count()
    try:
        df = cast(
            pd.DataFrame,
            run_grid_search(
                strategy=_SlowCounting,
                param_grid={"n": [1, 2, 3, 4]},
                data=data,
                symbols=["600000.SH"],
                initial_cash=100000.0,
                max_workers=1,
                # 4 组各跑 timeout 秒，累计要明显短于单轮耗时（约 1 秒），末尾的
                # seen < total 才不随机器速度翻转：取 0.3 时累计 1.2 秒，已压在
                # 单轮耗时上（本机约 90%，CI 实测超过一整轮）。
                timeout=0.1,
                max_tasks_per_child=1,
                raise_on_all_failed=False,
                show_progress=False,
            ),
        )
        after = _worker_threads()
        seen = _SlowCounting.seen
    finally:
        stop.set()

    assert df["error"].notna().all(), "单组耗时远超 timeout，应全部记为失败"
    assert peak <= before + 2, f"线程峰值 {peak}，起点 {before}，超时线程没有回收"
    assert after == 0, f"返回后仍有 {after} 个回测线程没退出"
    # 停止标志真的生效时，4 组加起来跑过的 bar 也到不了一整轮；只靠宽限 join
    # 等线程自然跑完时这里会是 4 倍全长，这一条专门锁住「置位」那一步。
    assert seen < total, (
        f"超时后仍跑了 {seen} 根 bar（单轮 {total} 根），停止标志没有生效"
    )


def test_grid_aborts_when_task_cannot_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    """任务无视停止请求时中止整个优化，而不是继续开线程."""
    monkeypatch.setattr(optimize_worker, "_STOP_GRACE_SECONDS", 0.3)

    def _hang(*_args: Any, **_kwargs: Any) -> None:
        time.sleep(1.0)

    monkeypatch.setattr(optimize_worker, "_run_backtest_safe", _hang)

    with pytest.raises(RuntimeError, match="停止"):
        run_grid_search(
            strategy=_Counting,
            param_grid={"n": [1, 2]},
            data=_bars(200),
            symbols=["600000.SH"],
            initial_cash=100000.0,
            max_workers=1,
            timeout=0.05,
            max_tasks_per_child=1,
            raise_on_all_failed=False,
            show_progress=False,
        )
