"""实盘券商桥接: 事件队列/派发、恢复循环、订单号映射与 owner 绑定.

从 ``live/_runner.py`` 拆出的 ``LiveRunner`` mixin；状态字段仍挂在 runner 实例上
(测试直接读写这些属性)，本模块只承载实现。
"""

from __future__ import annotations

import math
import random
import threading
import time
import uuid
from collections import deque
from typing import TYPE_CHECKING, Any, Dict, Optional, cast

from ..gateway.broker_event_adapter import map_order_snapshot, map_trade
from ..gateway.broker_models import BrokerCapability
from ..gateway.broker_runtime import BrokerRuntime
from ..gateway.order_submitter import (
    build_live_order_client_ids,
    find_live_close_position,
    resolve_live_order_legs,
    validate_live_order_client_ids,
)
from ..gateway.symbol_match import normalize_symbol_for_match
from ..gateway.trader_base import TraderGatewayBase
from ..log import build_log_extra, get_logger
from ..sessions_config import parse_asset_type_name
from ..strategy import Strategy
from ._payload_utils import (
    is_terminal_status,
    normalize_broker_recovery_mode,
    payload_field,
    payload_to_dict,
)

logger = get_logger("gateway.live")


#: recovery 三档节奏的默认间隔(秒): 心跳每拍 / 资金中频 / 全量 sync 低频兜底。
_DEFAULT_RECOVERY_TICK_SEC = 1.0
_DEFAULT_RECOVERY_ACCOUNT_SEC = 5.0
_DEFAULT_RECOVERY_SYNC_SEC = 30.0
#: `_closed_broker_order_ids` 会话级有界 FIFO 上限。它只需要覆盖"委托进终态
#: 之后还会收到多久的后续回报"这个时间窗(内置 broker 是同一 payload 成对
#: 派发 order 与 execution_report, 成交回报最多晚到几秒), 不是"永久记住",
#: 故取一个数量级余量即可, 无需像 recovery 层的去重表那样撑到 5 万/10 万单。
_CLOSED_ORDER_ID_LIMIT = 10000


def _positive_interval(value: Any, default: float, name: str) -> float:
    """把配置值读成正浮点数; 非法值回退默认并告警(不抛异常).

    :param value: 原始配置值,可能是 ``None``/字符串/负数等非法输入。
    :param default: 校验失败时回退的默认值。
    :param name: 配置项名(用于告警信息)。
    :return: 校验通过的正浮点数,或回退的 ``default``。
    """
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        if value is not None:
            logger.warning(
                "gateway_options.%s is not a number (%r), falling back to %s",
                name,
                value,
                default,
            )
        return default
    if not math.isfinite(parsed):
        logger.warning(
            "gateway_options.%s must be finite (got %s), falling back to %s",
            name,
            parsed,
            default,
        )
        return default
    if parsed <= 0:
        logger.warning(
            "gateway_options.%s must be positive (got %s), falling back to %s",
            name,
            parsed,
            default,
        )
        return default
    return parsed


def _resolve_recovery_intervals(options: dict[str, Any]) -> tuple[float, float, float]:
    """解析 recovery 三档间隔并钳制成 tick <= account <= sync.

    柜台限流阈值是部署期才知道的外部约束(不同券商不同), 故三档都可由
    ``gateway_options`` 覆盖 —— 与 ``recovery_mode`` 走同一入口。

    越界**只钳制 + WARNING, 不抛异常**: 参数间有隐含约束(资金刷新不该比心跳还
    密、全量 sync 不该比资金刷新还密), 但让运维在启动时吃 ``ValueError`` 是最差
    的处理方式。风格与 ``normalize_broker_recovery_mode`` 的归一化一致。

    :param options: ``gateway_options`` 字典。
    :return: ``(tick, account, sync)`` 三个间隔(秒)。
    """
    tick = _positive_interval(
        options.get("recovery_interval_sec"),
        _DEFAULT_RECOVERY_TICK_SEC,
        "recovery_interval_sec",
    )
    account = _positive_interval(
        options.get("recovery_account_interval_sec"),
        _DEFAULT_RECOVERY_ACCOUNT_SEC,
        "recovery_account_interval_sec",
    )
    sync = _positive_interval(
        options.get("recovery_sync_interval_sec"),
        _DEFAULT_RECOVERY_SYNC_SEC,
        "recovery_sync_interval_sec",
    )
    if account < tick:
        logger.warning(
            "recovery_account_interval_sec (%s) < recovery_interval_sec (%s); "
            "clamped to the tick interval",
            account,
            tick,
        )
        account = tick
    if sync < account:
        logger.warning(
            "recovery_sync_interval_sec (%s) < recovery_account_interval_sec (%s); "
            "clamped to the account interval",
            sync,
            account,
        )
        sync = account
    return tick, account, sync


class _BrokerBridgeMixin:
    """券商桥接实现(由 LiveRunner 继承)."""

    if TYPE_CHECKING:
        broker: str
        gateway_options: Dict[str, Any]
        on_broker_event: Any
        on_broker_connected: Any
        broker_ready_timeout: float
        broker_ready_required: bool
        _subscribed_symbols_cache: Optional[set[str]]
        _broker_capabilities: Optional[BrokerCapability]

        def _runner_log_extra(self, *, phase: str) -> dict[str, Any]: ...

    def _init_broker_bridge_state(self) -> None:
        if not hasattr(self, "on_broker_event"):
            self.on_broker_event = None
        if not hasattr(self, "gateway_options"):
            self.gateway_options = {}
        self._broker_event_lock = threading.Lock()
        self._broker_events: list[tuple[str, Any]] = []
        self._broker_event_keys: set[str] = set()
        self._broker_order_states: dict[str, Any] = {}
        self._broker_account_state: Any = None
        self._client_to_broker_order_ids: dict[str, str] = {}
        self._broker_to_client_order_ids: dict[str, str] = {}
        self._client_to_group_ids: dict[str, str] = {}
        self._order_requests: dict[str, Any] = {}
        self._broker_to_local_stop_id: dict[str, str] = {}
        self._client_to_strategy_ids: dict[str, str] = {}
        self._broker_to_strategy_ids: dict[str, str] = {}
        self._closed_broker_order_ids: set[str] = set()
        self._closed_order_id_fifo: deque[str] = deque()
        # 已终结订单的归属: 终态时活动归属表被清, 但同批的执行回报(不经适配、
        # 派发时才解析 owner)与迟到成交仍要路由回下单槽位。键带前缀区分
        # client_order_id("c:")与 broker_order_id("b:"), 有界 FIFO。
        self._closed_order_owners: dict[str, str] = {}
        self._closed_order_owner_fifo: deque[str] = deque()
        self._broker_dispatch_stop: threading.Event | None = None
        self._broker_dispatch_thread: threading.Thread | None = None
        self._broker_recovery_stop: threading.Event | None = None
        self._broker_recovery_thread: threading.Thread | None = None
        (
            self._broker_recovery_interval_sec,
            self._broker_account_interval_sec,
            self._broker_sync_interval_sec,
        ) = _resolve_recovery_intervals(getattr(self, "gateway_options", {}) or {})
        self._broker_trader_gateway: Any = None
        self._broker_runtime: Any = None
        self._broker_order_submitter: Any = None
        self._broker_event_bridge: Any = None
        self._broker_recovery: Any = None
        self._broker_submit_seq = 0
        # 会话标记: 让 client_order_id 的前缀跨进程/跨重启可识别(见
        # _next_client_order_id)。显式传了 session_tag 才用它替代随机 uuid、
        # 且启用严格的多任务隔离(第 2 层主动拒绝); 不传时行为与 v0.3.51 完全
        # 一致——`getattr` 兜底缺失属性, 因为部分测试用 `LiveRunner.__new__`
        # + `_init_broker_bridge_state()` 绕开 `__init__` 直接构造替身,
        # `session_tag` 属性不存在。
        session_tag = getattr(self, "session_tag", None)
        if session_tag:
            self._broker_session_tag = session_tag
            self._broker_strict_task_isolation = True
        else:
            self._broker_session_tag = uuid.uuid4().hex[:8]
            self._broker_strict_task_isolation = False
        # 每次 run_live 独立的随机盐, 拼进序号段(不进前缀段)。固定
        # session_tag 场景下, 序号仍从 0 起, 若无此盐重启后第一笔单会与柜台
        # 里同名的历史委托撞号——把 client_order_id 当幂等键的柜台会直接拒单
        # (实测中间件返回 409 Conflict)。加盐后前缀匹配(用于第 1/2 层判据)、
        # 重启后仍能通过旧 client_order_id 认出历史挂单、以及跨重启唯一性
        # 三者并存, 见 _next_client_order_id。
        self._broker_run_salt = uuid.uuid4().hex[:4]
        self._broker_submit_lock = threading.Lock()
        self._broker_recovery_mode = self._normalize_broker_recovery_mode(
            getattr(self, "gateway_options", {}).get("recovery_mode", "compatible")
        )
        self._broker_recovery_last_error_key = ""
        self._broker_baseline_done = False
        # 盘中周期性丢弃汇总(挂在全量 sync 那一档): 累计值只作日志上下文,
        # 是否打 INFO 由"外来标的集合是否出现新成员"决定, 见
        # _report_dropped_event_counts_if_changed(两个累计值在稳态下都必然
        # 线性增长, 当触发条件就是每 30s 刷屏)。
        self._broker_last_reported_drop_counts: dict[str, int] = {
            "foreign_symbol": 0,
            "duplicate_order": 0,
        }
        # 已在盘中汇总里点名过的外来标的, 同一标的只报一次。
        self._broker_reported_foreign_symbols: set[str] = set()
        self._broker_runtime = BrokerRuntime(
            event_lock=self._broker_event_lock,
            event_store=self._broker_events,
            event_keys=self._broker_event_keys,
            get_on_broker_event=lambda: self.on_broker_event,
            make_event_key=self._make_event_key,
            update_broker_state=self._update_broker_state,
            resolve_owner_strategy_id=self._resolve_owner_strategy_id,
            payload_to_dict=self._payload_to_dict,
            safe_strategy_callback=self._safe_strategy_callback,
            get_trader_gateway=lambda: self._broker_trader_gateway,
            notify_strategy_error=self._notify_strategy_error,
            get_recovery_mode=lambda: self._broker_recovery_mode,
            get_last_error_key=lambda: self._broker_recovery_last_error_key,
            set_last_error_key=self._set_broker_recovery_last_error_key,
            resolve_trader_capabilities=self._resolve_trader_capabilities,
            next_client_order_id=self._next_client_order_id,
            can_submit_client_order=self.can_submit_client_order,
            sync_order_id_mapping=self._sync_order_id_mapping,
            bind_order_owner=self._bind_order_owner,
            payload_field=self._payload_field,
            get_execution_capabilities=self.get_execution_capabilities,
            record_order_request=self._record_order_request,
            adapt_strategy_payload=self._adapt_strategy_payload,
            record_stop_remap=self._record_stop_remap,
            should_replay_trades=lambda: self._broker_baseline_done,
            sync_group_mapping=self._sync_group_mapping,
            group_broker_ids=self._broker_order_ids_for_group,
            resolve_trace_id=self._lookup_group_id,
            get_subscribed_symbols=self._subscribed_symbol_set,
            is_known_order=self._is_known_broker_order,
            own_session_prefix=f"{self._broker_name_for_cid()}-{self._broker_session_tag}-",
            strict_task_isolation=self._broker_strict_task_isolation,
            has_order_owner=self._has_bound_order_owner,
            multiplier_of=self._instrument_multiplier,
            asset_type_of=self._instrument_asset_type,
        )
        self._broker_event_bridge = self._broker_runtime.event_bridge
        self._broker_recovery = self._broker_runtime.recovery

    def _bind_broker_callbacks(self, trader_gateway: Any, strategy: Strategy) -> None:
        self._broker_trader_gateway = trader_gateway
        if hasattr(trader_gateway, "on_order"):
            trader_gateway.on_order(
                lambda order: self._queue_broker_event("order", order)
            )
        if hasattr(trader_gateway, "on_trade"):
            trader_gateway.on_trade(
                lambda trade: self._queue_broker_event("trade", trade)
            )
        if hasattr(trader_gateway, "on_execution_report"):
            trader_gateway.on_execution_report(
                lambda report: self._queue_broker_event("execution_report", report)
            )
        self._start_broker_dispatcher(strategy)

    def _install_broker_order_submitter(
        self, trader_gateway: Any, strategy: Strategy
    ) -> None:
        self._broker_capabilities = self._resolve_trader_capabilities(trader_gateway)
        self._broker_order_submitter = self._broker_runtime.install_submitter(
            trader_gateway,
            strategy,
            strategy_limits={
                "max_order_value": dict(
                    getattr(self, "strategy_max_order_value", {}) or {}
                ),
                "max_order_size": dict(
                    getattr(self, "strategy_max_order_size", {}) or {}
                ),
                "max_position_size": dict(
                    getattr(self, "strategy_max_position_size", {}) or {}
                ),
            },
        )

    def _baseline_broker_state(self, trader_gateway: Any) -> None:
        """就绪激活: 先丢弃待派发成交, 再急切 seed 各 slot 持仓, 最后灌 dedup 基线.

        闭合 pre-seed 入队/post-seed drain 过计窗口。dispatch/recovery 线程在
        ready 前已启动, 回调也已绑定, 故激活前可能已有实盘
        推送的成交事件排队等待派发; 若在 seed 之后才被 dispatch 线程 drain, 会对
        eager-seed 过的缓存 apply_fill 一次 delta, 而该成交其实已经烘进了快照 →
        持仓过计。丢弃在先: 这些事件是历史(已含在快照里), 策略尚未激活, 不应
        apply_fill/触发 on_trade 重放。

        seed 先/基线后 → 两查询间隙成交残留为轻微低计(较高计安全)。此后仅激活后
        新成交(新 trade_id)才 apply_fill; 基线前成交的恢复重放经 _seen 丢弃(不 apply、
        不重放 on_trade)。恢复的成交重放由 _broker_baseline_done 门控, 激活前不跑。
        """
        try:
            self._broker_event_bridge.discard_pending_trades()
        except Exception:  # noqa: BLE001 保守: 失败不阻塞后续 seed
            logger.exception("broker baseline discard pending trades failed")
        for cache in self._broker_runtime.state_caches:
            try:
                cache.positions()
            except Exception:  # noqa: BLE001 保守: 失败交给懒 seed
                logger.exception("broker baseline seed positions failed")
            # 账户也预载一次: 每 bar 的统计权益采样只读缓存(不查柜台), 不预载的话
            # 策略从不读账户时整场会话都没有权益点。
            try:
                cache.account()
            except Exception:  # noqa: BLE001 保守: 失败只影响统计的权益点
                logger.exception("broker baseline load account failed")
        # 会话级交易统计与持仓缓存同一时刻播种(spec 5.5): 此前排队的成交已丢弃,
        # 它们已含在柜台持仓快照里。查询失败只告警, 不阻塞激活。
        try:
            self._broker_runtime.initialize_trade_stats(trader_gateway)
        except Exception:  # noqa: BLE001 统计不可用不影响交易
            logger.exception("broker baseline trade stats init failed")
        sync = getattr(trader_gateway, "sync_today_trades", None)
        if callable(sync):
            try:
                self._broker_event_bridge.mark_trades_seen(
                    getattr(t, "trade_id", None) for t in sync()
                )
            except Exception:  # noqa: BLE001
                logger.exception("broker baseline sync_today_trades failed")
        self._broker_baseline_done = True

    def _warn_if_heartbeat_not_overridden(self, trader_gateway: Any) -> None:
        """Warn when a gateway inherits the always-true default heartbeat.

        ``TraderGatewayBase.heartbeat`` returns True unconditionally, so a custom
        broker that forgets to override it is always judged ready and
        ``broker_ready_required`` silently has no effect on it — a failed login
        would still be let through to order submission.
        """
        base_heartbeat = getattr(TraderGatewayBase, "heartbeat", None)
        gateway_heartbeat = getattr(type(trader_gateway), "heartbeat", None)
        if base_heartbeat is None or gateway_heartbeat is not base_heartbeat:
            return
        logger.warning(
            "%s 未覆写 heartbeat(), 将始终判定为已就绪; broker_ready_required "
            "对该 gateway 无效——请实现 heartbeat() 返回真实登录/连接状态",
            type(trader_gateway).__name__,
            extra=self._runner_log_extra(phase="gateway"),
        )

    def _await_broker_ready(self, trader_gateway: Any, targets: list) -> None:
        """Poll heartbeat() until ready/timeout; set broker_ready, fire callback."""
        self._warn_if_heartbeat_not_overridden(trader_gateway)
        deadline = time.monotonic() + float(self.broker_ready_timeout)
        ready = False
        while time.monotonic() < deadline:
            try:
                if trader_gateway.heartbeat():
                    ready = True
                    break
            except Exception:  # noqa: BLE001 heartbeat errors count as not-ready
                pass
            time.sleep(0.2)
        for target in targets:
            setattr(target, "broker_ready", ready)
        if ready:
            self._baseline_broker_state(trader_gateway)
            self._dispatch_broker_connected(targets)
        else:
            logger.warning(
                "broker not ready within %ss",
                self.broker_ready_timeout,
                extra=self._runner_log_extra(phase="gateway"),
            )
            if self.broker_ready_required:
                # dispatcher/recovery 线程已在 _bind_broker_callbacks 中启动, 而本次
                # raise 发生在 run() 的 try 之外(finally 的清理不会执行)。此处不收尾,
                # 一次失败的启动就会留下一个每秒轮询柜台的 recovery 线程。
                self._stop_broker_dispatcher()
                raise RuntimeError(
                    f"broker not ready within {self.broker_ready_timeout}s"
                )

    def _dispatch_broker_connected(self, targets: list) -> None:
        """Fire on_broker_connected: strategy method(s) plus function-style callback."""
        for target in targets:
            method = getattr(target, "on_broker_connected", None)
            if callable(method):
                try:
                    method()
                except Exception:  # noqa: BLE001
                    logger.exception("strategy on_broker_connected failed")
            if self.on_broker_connected is not None:
                try:
                    self.on_broker_connected(target)
                except Exception:  # noqa: BLE001
                    logger.exception("on_broker_connected callback failed")

    def _resolve_live_order_legs(
        self,
        trader_gateway: Any,
        capability: Any,
        symbol: str,
        side: str,
        quantity: float,
        position_effect: str,
        reduce_only: bool,
    ) -> list[tuple[str, float]]:
        return cast(
            "list[tuple[str, float]]",
            resolve_live_order_legs(
                trader_gateway=trader_gateway,
                capability=capability,
                symbol=symbol,
                side=side,
                quantity=quantity,
                position_effect=position_effect,
                reduce_only=reduce_only,
                payload_field=self._payload_field,
            ),
        )

    def _find_live_close_position(
        self, positions: Any, symbol: str, side: str
    ) -> Any | None:
        return find_live_close_position(
            positions=positions,
            symbol=symbol,
            side=side,
            payload_field=self._payload_field,
        )

    def _build_live_order_client_ids(
        self, request_client_order_id: str, order_legs: list[tuple[str, float]]
    ) -> list[str]:
        return cast(
            "list[str]",
            build_live_order_client_ids(request_client_order_id, order_legs),
        )

    def _validate_live_order_client_ids(
        self,
        strategy: Strategy,
        client_order_ids: list[str],
        symbol: str,
        side: str,
        quantity: float,
    ) -> None:
        validate_live_order_client_ids(
            strategy=strategy,
            client_order_ids=client_order_ids,
            symbol=symbol,
            side=side,
            quantity=quantity,
            can_submit_client_order=self.can_submit_client_order,
            notify_strategy_error=self._notify_strategy_error,
        )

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

    def _update_broker_state(self, event_name: str, payload: Any) -> None:
        if event_name == "order":
            broker_order_id = str(self._payload_field(payload, "broker_order_id"))
            client_order_id = str(self._payload_field(payload, "client_order_id"))
            if not client_order_id and broker_order_id:
                client_order_id = self._resolve_client_order_id(broker_order_id)
            self._sync_order_id_mapping(client_order_id, broker_order_id)
            if broker_order_id:
                self._broker_order_states[broker_order_id] = payload
                status = self._payload_field(payload, "status")
                if self._is_terminal_status(status):
                    self._close_order_mapping(client_order_id, broker_order_id)
        elif event_name == "trade":
            broker_order_id = str(self._payload_field(payload, "broker_order_id"))
            client_order_id = str(self._payload_field(payload, "client_order_id"))
            if not client_order_id and broker_order_id:
                client_order_id = self._resolve_client_order_id(broker_order_id)
            self._sync_order_id_mapping(client_order_id, broker_order_id)
        elif event_name == "execution_report":
            broker_order_id = str(self._payload_field(payload, "broker_order_id"))
            client_order_id = str(self._payload_field(payload, "client_order_id"))
            self._sync_order_id_mapping(client_order_id, broker_order_id)
            status = self._payload_field(payload, "status")
            if self._is_terminal_status(status):
                self._close_order_mapping(client_order_id, broker_order_id)
        elif event_name == "account":
            self._broker_account_state = payload

    def _subscribed_symbol_set(self) -> set[str]:
        """本会话挂载标的的归一化集合(惰性构建并缓存).

        数据源是 ``self.instruments``, 与网关订阅集同源(``symbols`` 就是从它
        派生的), 保证过滤口径与订阅口径一致。``run_live`` 只要求
        ``instruments`` 非 ``None``(见 ``_facade.py:181-182``), ``[]`` 能合法
        通过校验, 因此空集合是可能出现的边界而非纯异常路径; 首次构建出空
        集合时打一条 WARNING, 否则标的过滤会悄悄退化成"全放行"却无人知晓。

        用 ``getattr`` 兜底缺失属性: 部分测试用
        ``LiveRunner.__new__(LiveRunner)`` + ``_init_broker_bridge_state()``
        绕开 ``__init__`` 直接构造替身, ``instruments`` / 缓存字段不存在;
        按裁决三"无访问器场景一律放行", 缺失时当空集处理。

        :return: 归一化后的标的集合。
        """
        cached = getattr(self, "_subscribed_symbols_cache", None)
        if cached is None:
            cached = {
                normalize_symbol_for_match(getattr(inst, "symbol", ""))
                for inst in (getattr(self, "instruments", None) or [])
            }
            cached.discard("")
            if not cached:
                logger.warning(
                    "Subscribed symbol set is empty; broker event symbol "
                    "filter has no effect (everything will pass through)",
                    extra=build_log_extra(phase="gateway"),
                )
            self._subscribed_symbols_cache = cached
        return cached

    def _is_known_broker_order(
        self, broker_order_id: str, client_order_id: str
    ) -> bool:
        """判断委托是否为本会话已知(已建立 id 映射)的订单.

        ``order_submitter.py`` 报单成功即调用 ``_sync_order_id_mapping`` 建立
        broker_order_id/client_order_id 互查映射; 命中即视为"这是我自己报出
        的单", 不论其标的是否落在 ``instruments`` 挂载集合内——外部信号源经
        ``BrokerOrderSink`` 直调 ``submitter.submit_order`` 天然会报出挂载
        集合之外的标的(不经引擎合约登记表), 见 ``signal/sinks.py:69``。
        跨会话恢复的老挂单不在映射表里, 交给标的判据兜底, 行为不变。

        委托进终态后 ``_close_order_mapping`` 会把这两张活跃映射表 pop 掉,
        因此这里再兜底查 ``_closed_broker_order_ids``("最近的终态单"记录,
        由 ``_CLOSED_ORDER_ID_LIMIT`` 按插入序有界淘汰, **不是永久保留**)
        —— 否则终态委托之后到达的同一 ``broker_order_id`` 的成交/执行回报会
        因为查不到活跃映射而被误判成外来标的丢弃。上限只需覆盖"终态之后还会
        收到多久后续回报"的时间窗(内置 broker 成对派发 order 与
        execution_report, 成交回报最多晚几秒), 故淘汰不会影响本兜底的有效性。

        :param broker_order_id: 柜台委托号(可能为空)。
        :param client_order_id: 客户端委托号(可能为空)。
        :return: 是否命中本会话已知订单映射。
        """
        broker_to_client = getattr(self, "_broker_to_client_order_ids", None) or {}
        client_to_broker = getattr(self, "_client_to_broker_order_ids", None) or {}
        closed_broker_order_ids = (
            getattr(self, "_closed_broker_order_ids", None) or set()
        )
        if broker_order_id and broker_order_id in broker_to_client:
            return True
        if client_order_id and client_order_id in client_to_broker:
            return True
        if broker_order_id and broker_order_id in closed_broker_order_ids:
            return True
        return False

    def _has_bound_order_owner(
        self, broker_order_id: str, client_order_id: str
    ) -> bool:
        """委托是否由本会话报出: 下单时经 ``_bind_order_owner`` 绑定过归属策略.

        交易统计的归属判据(spec 5.5 第 2 条)。与 ``_resolve_owner_strategy_id``
        查同几张表, 但不落 ``"_default"`` 兜底——兜底值分不清"单策略会话的单"
        和"外来单"。也不能用 ``_is_known_broker_order``: 它查的 id 映射表会被
        ``_update_broker_state`` 对任何放行的回报写入(含同标的的前端手动单)。

        :param broker_order_id: 柜台委托号(可能为空)。
        :param client_order_id: 客户端委托号(可能为空)。
        :return: 活动归属表或终态归属留档中有记录时 True。
        """
        client_owners = getattr(self, "_client_to_strategy_ids", None) or {}
        broker_owners = getattr(self, "_broker_to_strategy_ids", None) or {}
        closed = getattr(self, "_closed_order_owners", None) or {}
        if client_order_id and (
            client_order_id in client_owners or f"c:{client_order_id}" in closed
        ):
            return True
        if broker_order_id and (
            broker_order_id in broker_owners or f"b:{broker_order_id}" in closed
        ):
            return True
        return False

    def _instrument_stats_meta(self) -> Dict[str, tuple[float, str]]:
        """{归一化标的: (合约乘数, 资产类型名)}, 取自 ``instruments``(惰性缓存)."""
        cached: Optional[Dict[str, tuple[float, str]]] = getattr(
            self, "_instrument_stats_meta_cache", None
        )
        if cached is not None:
            return cached
        cached = {}
        for inst in getattr(self, "instruments", None) or []:
            symbol = normalize_symbol_for_match(getattr(inst, "symbol", ""))
            if not symbol:
                continue
            try:
                asset = str(parse_asset_type_name(inst.asset_type))
            except ValueError:
                asset = ""  # 统计不认识的类型(如 Crypto)按"未知"处理
            cached[symbol] = (float(inst.multiplier), asset)
        self._instrument_stats_meta_cache = cached
        return cached

    def _instrument_multiplier(self, symbol: str) -> Optional[float]:
        """标的的合约乘数; 不在 ``instruments`` 中时返回 None(统计按 1 计并告警)."""
        meta = self._instrument_stats_meta().get(normalize_symbol_for_match(symbol))
        return meta[0] if meta is not None else None

    def _instrument_asset_type(self, symbol: str) -> str:
        """标的的资产类型名; 不在 ``instruments`` 中时返回空串(类型未知).

        未知类型时统计器先认成交的明确开平标志, ``auto`` 才按现货处理,
        见 ``BrokerTradeStats._truncate_excess_close``。
        """
        meta = self._instrument_stats_meta().get(normalize_symbol_for_match(symbol))
        return meta[1] if meta is not None else ""

    def _make_event_key(self, event_name: str, payload: Any) -> str:
        if event_name == "trade":
            trade_id = str(self._payload_field(payload, "trade_id"))
            if trade_id:
                return f"trade:{trade_id}"
        if event_name == "order":
            broker_order_id = str(self._payload_field(payload, "broker_order_id"))
            status = str(self._payload_field(payload, "status"))
            filled_quantity = str(self._payload_field(payload, "filled_quantity"))
            # 刻意不含 timestamp_ns: 含它则每次重推键都变、批内去重也失效。
            # 跨轮去重由 BrokerEventBridge._seen_order_states 承担。
            return f"order:{broker_order_id}:{status}:{filled_quantity}"
        if event_name == "execution_report":
            broker_order_id = str(self._payload_field(payload, "broker_order_id"))
            status = str(self._payload_field(payload, "status"))
            filled_quantity = str(self._payload_field(payload, "filled_quantity"))
            # 与 order 键对称补回 filled_quantity: UnifiedExecutionReport 没有
            # 单独的本次成交量字段, 缺它同批内两条 status 相同但成交量不同的
            # 执行回报(连续部分成交)会被误判批内重复丢弃第二条。
            return f"execution_report:{broker_order_id}:{status}:{filled_quantity}"
        if event_name == "account":
            account_id = str(self._payload_field(payload, "account_id"))
            timestamp_ns = str(self._payload_field(payload, "timestamp_ns"))
            return f"account:{account_id}:{timestamp_ns}"
        return f"{event_name}:{id(payload)}"

    def _payload_field(self, payload: Any, field: str) -> Any:
        return payload_field(payload, field)

    def _broker_name_for_cid(self) -> str:
        """``client_order_id``/``own_session_prefix`` 共用的 broker 名读法.

        两处必须完全一致: 若各自读法不同(比如一处用 ``self.broker``、另一处
        用 ``getattr(self, "broker", "") or ""``), 当 ``broker`` 恰好是
        ``None`` 时会生成互不匹配的前缀与 id——本会话自己下的单会被自己的
        第 2 层严格判据当成"别的任务"拒收, 是最坏情况(参见 review C 系列
        Minor #1)。
        """
        return getattr(self, "broker", "") or ""

    def _next_client_order_id(self) -> str:
        """生成 client_order_id: ``{broker}-{会话标记}-{运行盐}{会话内序号}``.

        序号是实例字段, 每次 run_live 从 0 起。若只用"标记+序号"而不带运行盐
        (即 ``{broker}-{tag}-{seq}``), 在 ``session_tag`` 被固定传入(而非随机
        uuid)的场景下, 重启后第一笔单又会生成与上一轮完全相同的
        ``{broker}-{tag}-1``: 一是会与柜台里同名的历史委托撞号——把
        client_order_id 当幂等键的柜台直接拒单(实测中间件返回 409
        Conflict); 二是若上一轮该 id 仍在 `_client_to_broker_order_ids`
        里指向一笔非终态挂单, `can_submit_client_order` 会判定为重复而在本
        地就拒绝提交, 根本到不了柜台。

        修法是序号段(而非前缀段)拼入每次 run_live 独立生成的 4 位随机盐
        (``_broker_run_salt``): 前缀 ``{broker}-{tag}-`` 保持稳定, 供第 1/2
        层会话判据识别; 序号段整体因为带了盐而每次运行必然不同, 恢复跨
        重启唯一性; 同时前缀不变意味着重启后仍能通过旧 client_order_id 的
        前缀认出历史挂单属于本任务——三者(前缀识别、去重、跨重启唯一)
        并存, 不再互斥。
        """
        with self._broker_submit_lock:
            self._broker_submit_seq += 1
            tag = getattr(self, "_broker_session_tag", "") or "nosess"
            salt = getattr(self, "_broker_run_salt", "") or ""
            return (
                f"{self._broker_name_for_cid()}-{tag}-{salt}{self._broker_submit_seq}"
            )

    def _sync_order_id_mapping(
        self,
        client_order_id: str,
        broker_order_id: str,
    ) -> None:
        if client_order_id and broker_order_id:
            self._client_to_broker_order_ids[client_order_id] = broker_order_id
            self._broker_to_client_order_ids[broker_order_id] = client_order_id

    def _sync_group_mapping(self, client_order_id: str, group_id: str) -> None:
        if client_order_id and group_id:
            self._client_to_group_ids[client_order_id] = group_id

    def _lookup_group_id(self, payload: Any) -> str:
        cid = str(self._payload_field(payload, "client_order_id") or "").strip()
        if not cid:
            bid = str(self._payload_field(payload, "broker_order_id") or "").strip()
            cid = self._broker_to_client_order_ids.get(bid, "") if bid else ""
        return self._client_to_group_ids.get(cid, cid)

    def _broker_order_ids_for_group(self, group_id: str) -> list[str]:
        gid = str(group_id)
        result: list[str] = []
        # 用 list(...) 对 dict 做一次性快照: list() 构造在 CPython 下是单个
        # C 级原子操作, 中途不会释放 GIL, 因此不会观察到 broker 派发线程
        # (_close_order_mapping) 并发 pop 导致的 "dictionary changed size
        # during iteration"; 直接 for 一个存活的 dict 则会在每次迭代之间让出
        # GIL, 存在竞态崩溃风险。与本文件其余映射表的单操作原子性约定一致,
        # 无需额外加锁。
        for cid, mapped in list(self._client_to_group_ids.items()):
            if mapped != gid:
                continue
            bid = self._client_to_broker_order_ids.get(cid, "")
            if bid:
                result.append(bid)
        # group_id 本身即根 client id: 正常情况下 Task 5 已将根 leg 自身的
        # client_order_id 同步进 _client_to_group_ids, 上面的主循环即可收集到
        # 其 broker id; 这里保留作为防御性兜底 (belt-and-suspenders), 以防
        # 未来同步路径变化导致根 leg 未被计入, 而非当前逻辑所必需。
        root_bid = self._client_to_broker_order_ids.get(gid, "")
        if root_bid and root_bid not in result:
            result.insert(0, root_bid)
        return result

    def _bind_order_owner(
        self, client_order_id: str, broker_order_id: str, owner_strategy_id: str
    ) -> None:
        if client_order_id:
            self._client_to_strategy_ids[client_order_id] = owner_strategy_id
        if broker_order_id:
            self._broker_to_strategy_ids[broker_order_id] = owner_strategy_id

    def _resolve_owner_strategy_id(self, payload: Any) -> str:
        owner_strategy_id = str(
            self._payload_field(payload, "owner_strategy_id")
        ).strip()
        if owner_strategy_id:
            return owner_strategy_id
        broker_order_id = str(self._payload_field(payload, "broker_order_id")).strip()
        client_order_id = str(self._payload_field(payload, "client_order_id")).strip()
        if not client_order_id and broker_order_id:
            client_order_id = self._resolve_client_order_id(broker_order_id)
        if client_order_id:
            mapped = self._client_to_strategy_ids.get(client_order_id, "").strip()
            if mapped:
                return mapped
        if broker_order_id:
            mapped = self._broker_to_strategy_ids.get(broker_order_id, "").strip()
            if mapped:
                return mapped
        # 活动表查不到时查已终结订单: 终态回报之后到达的执行回报/成交。
        # getattr 兜底: 部分测试替身绕开 _init_broker_bridge_state。
        closed = getattr(self, "_closed_order_owners", None) or {}
        for key in (f"c:{client_order_id}", f"b:{broker_order_id}"):
            mapped = closed.get(key, "") if key[2:] else ""
            if mapped:
                return mapped
        return "_default"

    def _remember_closed_order_owner(
        self, client_order_id: str, broker_order_id: str, owner_strategy_id: str
    ) -> None:
        """终态清表前把订单归属移入有界留档, 供迟到回报路由(见上)."""
        if not owner_strategy_id:
            return
        for key in (f"c:{client_order_id}", f"b:{broker_order_id}"):
            if not key[2:]:
                continue
            if key not in self._closed_order_owners:
                self._closed_order_owner_fifo.append(key)
            self._closed_order_owners[key] = owner_strategy_id
        while len(self._closed_order_owner_fifo) > 2 * _CLOSED_ORDER_ID_LIMIT:
            stale = self._closed_order_owner_fifo.popleft()
            self._closed_order_owners.pop(stale, None)

    def _payload_to_dict(self, payload: Any) -> Dict[str, Any]:
        return payload_to_dict(payload)

    def _resolve_client_order_id(self, broker_order_id: str) -> str:
        return self._broker_to_client_order_ids.get(broker_order_id, "")

    def _resolve_broker_order_id(self, client_order_id: str) -> str:
        return self._client_to_broker_order_ids.get(client_order_id, "")

    def _close_order_mapping(self, client_order_id: str, broker_order_id: str) -> None:
        owner = (
            self._client_to_strategy_ids.get(client_order_id, "")
            if client_order_id
            else ""
        ) or (
            self._broker_to_strategy_ids.get(broker_order_id, "")
            if broker_order_id
            else ""
        )
        if owner and hasattr(self, "_closed_order_owners"):
            self._remember_closed_order_owner(client_order_id, broker_order_id, owner)
        if client_order_id:
            self._client_to_broker_order_ids.pop(client_order_id, None)
            self._client_to_strategy_ids.pop(client_order_id, None)
            self._order_requests.pop(str(client_order_id), None)
            # 注意: 不弹出 _client_to_group_ids —— 乱序到达的末笔成交仍需据此
            # 解析 group_id; 条目极小且随会话生命周期存在, 保留以保证 group
            # 关联正确 (见 #317 反手 open 腿)。
        if broker_order_id:
            self._broker_to_client_order_ids.pop(broker_order_id, None)
            self._broker_to_strategy_ids.pop(broker_order_id, None)
            if broker_order_id not in self._closed_broker_order_ids:
                self._closed_broker_order_ids.add(broker_order_id)
                self._closed_order_id_fifo.append(broker_order_id)
                while len(self._closed_order_id_fifo) > _CLOSED_ORDER_ID_LIMIT:
                    stale = self._closed_order_id_fifo.popleft()
                    self._closed_broker_order_ids.discard(stale)
            self._broker_to_local_stop_id.pop(str(broker_order_id), None)

    def _record_order_request(self, client_order_id: str, request: Any) -> None:
        self._order_requests[str(client_order_id)] = request

    def _lookup_order_request(self, payload: Any) -> Any:
        cid = self._payload_field(payload, "client_order_id")
        if not cid:
            bid = self._payload_field(payload, "broker_order_id")
            cid = self._broker_to_client_order_ids.get(str(bid)) if bid else None
        return self._order_requests.get(str(cid)) if cid else None

    def _record_stop_remap(self, local_id: str, broker_order_id: str) -> None:
        self._broker_to_local_stop_id[str(broker_order_id)] = str(local_id)

    def _lookup_stop_local_id(self, payload: Any) -> Any:
        bid = self._payload_field(payload, "broker_order_id")
        return self._broker_to_local_stop_id.get(str(bid)) if bid else None

    def _adapt_strategy_payload(self, event_name: str, payload: Any) -> Any:
        if event_name == "order":
            return map_order_snapshot(
                payload,
                request=self._lookup_order_request(payload),
                owner_strategy_id=self._resolve_owner_strategy_id(payload),
                local_id=self._lookup_stop_local_id(payload),
                group_id=self._lookup_group_id(payload),
            )
        if event_name == "trade":
            return map_trade(
                payload,
                request=self._lookup_order_request(payload),
                owner_strategy_id=self._resolve_owner_strategy_id(payload),
                local_id=self._lookup_stop_local_id(payload),
                group_id=self._lookup_group_id(payload),
            )
        return payload

    def _is_terminal_status(self, status: Any) -> bool:
        return is_terminal_status(status)

    def can_submit_client_order(self, client_order_id: str) -> bool:
        """Check whether a client order id can be submitted again."""
        broker_order_id = self._resolve_broker_order_id(client_order_id)
        if not broker_order_id:
            return True
        if broker_order_id in self._closed_broker_order_ids:
            return True
        snapshot = self._broker_order_states.get(broker_order_id)
        if snapshot is None:
            return False
        status = self._payload_field(snapshot, "status")
        return self._is_terminal_status(status)

    def get_execution_capabilities(self) -> dict[str, Any]:
        """Return execution capabilities for broker live mode."""
        capability = self._broker_capabilities
        if capability is None:
            gateway = getattr(self, "_broker_trader_gateway", None)
            capability = self._resolve_trader_capabilities(gateway)
            self._broker_capabilities = capability
        return cast("dict[str, Any]", capability.as_execution_capabilities())

    def _resolve_trader_capabilities(self, trader_gateway: Any) -> BrokerCapability:
        get_capabilities = getattr(trader_gateway, "get_capabilities", None)
        if callable(get_capabilities):
            return BrokerCapability.from_value(
                get_capabilities(),
                broker_name=str(getattr(self, "broker", "broker")),
            )
        existing = getattr(self, "_broker_capabilities", None)
        if isinstance(existing, BrokerCapability):
            return existing
        return BrokerCapability(
            broker_name=str(getattr(self, "broker", "broker")),
            broker_live=True,
            client_order_id=True,
            order_type=True,
            time_in_force_str=True,
            position_effect=True,
            reduce_only=True,
            position_details=False,
            supported_position_effects=(
                "auto",
                "open",
                "close",
                "close_today",
                "close_yesterday",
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

    def _notify_strategy_error(
        self,
        strategy: Strategy,
        error: Exception,
        source: str,
        payload: Any,
    ) -> None:
        on_error = getattr(strategy, "on_error", None)
        if on_error is None:
            return
        try:
            on_error(error, source, payload)
        except Exception:
            pass

    def _safe_strategy_callback(
        self,
        strategy: Strategy,
        callback_name: str,
        payload: Any,
    ) -> None:
        callback = getattr(strategy, callback_name, None)
        if callback is None:
            return
        try:
            callback(payload)
        except Exception as exc:
            owner_strategy_id = (
                str(getattr(strategy, "_owner_strategy_id", "_default")).strip()
                or "_default"
            )
            payload_dict = self._payload_to_dict(payload)
            logger.warning(
                "Strategy broker callback failed",
                exc_info=exc,
                extra=build_log_extra(
                    phase="gateway",
                    strategy_id=owner_strategy_id,
                    slot=owner_strategy_id if owner_strategy_id != "_default" else None,
                    symbol=str(payload_dict.get("symbol", "") or "").strip() or None,
                    order_id=payload_dict.get("broker_order_id")
                    or payload_dict.get("order_id"),
                    client_order_id=payload_dict.get("client_order_id"),
                ),
            )
            on_error = getattr(strategy, "on_error", None)
            if on_error is not None and callback_name != "on_error":
                # on_error 自身可能抛错; 不能让它逃出 → 否则会杀掉 broker drain 循环。
                try:
                    on_error(exc, callback_name, payload)
                except Exception as on_error_exc:
                    logger.warning(
                        "Strategy on_error handler raised",
                        exc_info=on_error_exc,
                        extra=build_log_extra(
                            phase="gateway",
                            strategy_id=owner_strategy_id,
                        ),
                    )
