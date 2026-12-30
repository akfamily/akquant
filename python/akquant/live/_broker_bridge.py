"""实盘券商桥接: 启动绑定、就绪激活、能力与回调隔离.

从 ``live/_runner.py`` 拆出的 ``LiveRunner`` mixin；派发与恢复循环见
``_broker_dispatch.py``，订单号映射与归属见 ``_broker_order_mapping.py``。
状态字段仍挂在 runner 实例上(测试直接读写这些属性)，本模块只承载实现。
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from typing import TYPE_CHECKING, Any, Dict, Optional, cast

from ..gateway.broker_models import BrokerCapability
from ..gateway.broker_runtime import BrokerRuntime
from ..gateway.order_submitter import (
    build_live_order_client_ids,
    find_live_close_position,
    resolve_live_order_legs,
    validate_live_order_client_ids,
)
from ..gateway.trader_base import TraderGatewayBase
from ..log import build_log_extra
from ..strategy import Strategy
from ._broker_bridge_common import _CLOSED_ORDER_ID_LIMIT as _CLOSED_ORDER_ID_LIMIT
from ._broker_bridge_common import _resolve_recovery_intervals, logger
from ._broker_dispatch import _BrokerDispatchMixin
from ._broker_order_mapping import _BrokerOrderMappingMixin


class _BrokerBridgeMixin(_BrokerDispatchMixin, _BrokerOrderMappingMixin):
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
