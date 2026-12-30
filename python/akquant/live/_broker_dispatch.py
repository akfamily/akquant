"""券商桥接的事件派发与恢复循环 mixin.

从 ``live/_broker_bridge.py`` 拆出, 经 :class:`_BrokerBridgeMixin` 由
:class:`akquant.live.LiveRunner` 继承: 派发线程 / recovery 线程的启停、
事件队列消费、恢复三档节奏与周期丢弃汇总。
"""

from __future__ import annotations

import random
import threading
import time
from typing import TYPE_CHECKING, Any, Dict, Optional, cast

from ..strategy import Strategy
from ._broker_bridge_common import logger
from ._payload_utils import normalize_broker_recovery_mode


class _BrokerDispatchMixin:
    """券商事件派发与恢复循环."""

    if TYPE_CHECKING:
        broker: str
        _broker_runtime: Any
        _broker_event_bridge: Any
        _broker_account_interval_sec: float
        _broker_sync_interval_sec: float
        _broker_recovery_interval_sec: float
        _broker_dispatch_stop: Optional[threading.Event]
        _broker_dispatch_thread: Optional[threading.Thread]
        _broker_recovery_stop: Optional[threading.Event]
        _broker_recovery_thread: Optional[threading.Thread]
        _broker_last_reported_drop_counts: dict[str, int]
        _broker_reported_foreign_symbols: set[str]
        _broker_recovery_last_error_key: str

        def _runner_log_extra(self, *, phase: str) -> dict[str, Any]: ...

    def _start_broker_dispatcher(self, strategy: Strategy) -> None:
        self._stop_broker_dispatcher()
        self._broker_dispatch_stop = threading.Event()
        self._broker_dispatch_thread = threading.Thread(
            target=self._broker_dispatch_loop,
            args=(strategy,),
            name=f"{self.broker}-broker-dispatch",
            daemon=True,
        )
        self._broker_dispatch_thread.start()
        self._start_broker_recovery(strategy)

    def _stop_broker_dispatcher(self) -> None:
        self._stop_broker_recovery()
        if self._broker_dispatch_stop is not None:
            self._broker_dispatch_stop.set()
        if self._broker_dispatch_thread is not None:
            self._broker_dispatch_thread.join(timeout=1.0)
        self._broker_dispatch_stop = None
        self._broker_dispatch_thread = None

    def _start_broker_recovery(self, strategy: Strategy) -> None:
        self._stop_broker_recovery()
        self._broker_recovery_stop = threading.Event()
        self._broker_recovery_thread = threading.Thread(
            target=self._broker_recovery_loop,
            args=(strategy,),
            name=f"{self.broker}-broker-recovery",
            daemon=True,
        )
        self._broker_recovery_thread.start()

    def _stop_broker_recovery(self) -> None:
        if self._broker_recovery_stop is not None:
            self._broker_recovery_stop.set()
        if self._broker_recovery_thread is not None:
            self._broker_recovery_thread.join(timeout=1.0)
        self._broker_recovery_stop = None
        self._broker_recovery_thread = None

    def _queue_broker_event(self, event_name: str, payload: Any) -> None:
        self._broker_runtime.queue_event(event_name, payload)

    def _broker_dispatch_loop(self, strategy: Strategy) -> None:
        while (
            self._broker_dispatch_stop is not None
            and not self._broker_dispatch_stop.is_set()
        ):
            self._drain_broker_events(strategy)
            time.sleep(0.05)
        self._drain_broker_events(strategy)

    def _drain_broker_events(self, strategy: Strategy) -> None:
        self._broker_runtime.drain_events(strategy)

    def _jittered_sync_interval(self) -> float:
        """全量 sync 间隔加 ±10% 抖动.

        平台会并发起多个任务; 整齐的固定间隔会让各任务的全量 sync 对齐到同一秒
        打柜台(thundering herd)。抖动把它们摊开, 省掉一类偶发限流。

        :return: 抖动后的间隔(秒)。
        """
        return self._broker_sync_interval_sec * random.uniform(0.9, 1.1)

    def _broker_recovery_loop(self, strategy: Strategy) -> None:
        """Recovery 后台循环: 心跳每拍, 资金与全量 sync 各按自己的节奏.

        用 ``time.monotonic()`` 判触发而非取模计数: 取模是脆弱模式(循环 sleep
        有漂移, 取模会累积误差), 且不受系统时间回拨影响。

        全量 sync 那一拍(``do_sync``)顺带汇报一次盘中丢弃计数增量(见
        ``_report_dropped_event_counts_if_changed``) —— 复用既有节奏, 不新增
        配置项, 30s 粒度对"盘中发现配置错误"已经足够。
        """
        next_account = 0.0
        next_sync = 0.0
        while (
            self._broker_recovery_stop is not None
            and not self._broker_recovery_stop.is_set()
        ):
            now = time.monotonic()
            do_account = now >= next_account
            do_sync = now >= next_sync
            reconnected = self._run_broker_recovery_cycle(
                strategy,
                sync_orders=do_sync,
                sync_trades=do_sync,
                refresh_account=do_account,
            )
            if do_sync:
                self._report_dropped_event_counts_if_changed()
            if do_account:
                next_account = now + self._broker_account_interval_sec
            if do_sync or reconnected:
                next_sync = now + self._jittered_sync_interval()
            time.sleep(self._broker_recovery_interval_sec)

    def _report_dropped_event_counts_if_changed(self) -> None:
        """全量 sync 节奏下汇总外来标的丢弃, 只在出现**新标的**时才打 INFO.

        **触发条件是"外来标的集合出现新成员", 不是任何计数的增量。**
        两个累计值都在稳态下必然线性增长, 都不能当触发条件:

        - ``duplicate_order``: 账户有挂单且状态未变是实盘最常见的稳态(挂着
          限价单等成交), 每轮全量 sync 把全部挂单重推进 ``queue_event``、
          逐个被状态指纹拦下 ⇒ **每轮必然 +N**(N = 挂单数)。
        - ``foreign_symbol``: 同形。计数点在 ``queue_event`` 最前面、**早于
          一切去重**, 而柜台的 ``sync_open_orders``/``sync_today_trades``
          返回的是**全账户**数据 ⇒ 同账户下只要存在非挂载标的的挂单(别的
          任务、人工下单终端、隔夜挂单), 同一笔每轮 +1。

        把任何一个当触发条件, 都只是把"每 tick 刷屏"稀释成"每 30s 刷屏",
        不是消除 —— 与当初要修的"挂单每秒被重复推送"是同一类失败模式。
        2026-08-26 的反馈("日志中有大量输出")正是 ``foreign_symbol`` 踩了
        这个坑, 且旧文案断言"配置正确应恒为 0"把对接方引向一个不存在的
        归一化 bug: 未传 ``session_tag`` 时**不启用**严格任务隔离(见
        ``BrokerEventBridge._session_layer_verdict``), 别的任务的委托不走
        ``foreign_task`` 而是落进 ``foreign_symbol``, 它在默认配置下就是
        正常的过滤工作量。

        真正有诊断价值的是**被挡掉的标的是谁**: 若点名的标的是本任务挂载
        的, 才是配置或匹配问题。故按标的集合的新成员触发, 与逐条丢弃日志
        ``BrokerEventBridge._log_foreign_symbol``(首次 WARNING 点名, 之后
        降 DEBUG)同一套防刷屏口径; 两个累计值退化为日志里的上下文, 排查时
        不用再翻别处。

        bridge 没有 ``dropped_foreign_symbol_names`` 访问器时**静默**(只记
        一条 debug), 不退回按计数触发 —— 那等于保留上面刚修掉的稳态刷屏,
        而会话收尾摘要仍有完整总计, 因此静默是安全的一侧。

        两个访问器都要做异常隔离, 与 ``_print_summary`` 对同一方法的隔离
        方式一致: 抛异常或返回非预期形状只记一条 debug 并跳过本次汇总,
        绝不能让它拖垮 recovery 循环本身——循环挂掉意味着断线不再重连、
        挂单不再补齐, 比看不到计数严重得多。
        """
        bridge = getattr(self, "_broker_event_bridge", None)
        if bridge is None or not hasattr(bridge, "dropped_event_counts"):
            return
        if not hasattr(bridge, "dropped_foreign_symbol_names"):
            logger.debug(
                "broker event bridge has no dropped_foreign_symbol_names(),"
                " skipping periodic drop-count summary",
                extra=self._runner_log_extra(phase="gateway"),
            )
            return
        try:
            counts = bridge.dropped_event_counts()
            foreign_total = int(counts.get("foreign_symbol", 0))
            duplicate_total = int(counts.get("duplicate_order", 0))
            seen_symbols = {
                str(symbol) for symbol in bridge.dropped_foreign_symbol_names()
            }
        except Exception:
            logger.debug(
                "dropped_event_counts()/dropped_foreign_symbol_names() failed or"
                " returned an unexpected shape, skipping periodic drop-count summary",
                exc_info=True,
                extra=self._runner_log_extra(phase="gateway"),
            )
            return

        last = self._broker_last_reported_drop_counts
        last["foreign_symbol"] = foreign_total
        last["duplicate_order"] = duplicate_total
        reported = self._broker_reported_foreign_symbols
        fresh = seen_symbols - reported
        if not fresh:
            return
        reported |= fresh
        logger.info(
            "Broker event drops (periodic): 新增被过滤的非挂载标的 %s (本会话累计"
            " %s 个); foreign_symbol total=%s, duplicate_order total=%s "
            "(两个累计值都会随每轮全量 sync 对同一笔委托重复累加, 只作上下文, "
            "不代表故障 —— 同账户下别的任务/人工终端的委托按标的被过滤掉是预期"
            "行为。仅当上面点名的标的**是本任务挂载的标的**时, 才说明标的匹配"
            "或配置有问题)",
            sorted(fresh),
            len(reported),
            foreign_total,
            duplicate_total,
            extra=self._runner_log_extra(phase="gateway"),
        )

    def _run_broker_recovery_cycle(
        self,
        strategy: Strategy | None = None,
        *,
        sync_orders: bool = True,
        sync_trades: bool = True,
        refresh_account: bool = True,
    ) -> bool:
        return cast(
            bool,
            self._broker_runtime.run_recovery_cycle(
                strategy,
                handle_error=self._handle_broker_recovery_error,
                sync_orders=sync_orders,
                sync_trades=sync_trades,
                refresh_account=refresh_account,
            ),
        )

    def _normalize_broker_recovery_mode(self, mode: Any) -> str:
        return normalize_broker_recovery_mode(mode)

    def _handle_broker_recovery_error(
        self,
        strategy: Strategy | None,
        source: str,
        error: Exception,
        payload: Dict[str, Any],
    ) -> None:
        self._broker_runtime.handle_recovery_error(strategy, source, error, payload)

    def _set_broker_recovery_last_error_key(self, error_key: str) -> None:
        self._broker_recovery_last_error_key = error_key
