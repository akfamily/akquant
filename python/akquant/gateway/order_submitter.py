"""网关报单提交器.

原 ``gateway/order_submitter.py`` 的实现按职责拆入 ``_order_validation``（tick
校验）、``_order_legs``（开平腿与客户端委托号解析）、``_order_risk_checks``
（前置风控与下单前检查）、``_order_rejects``（拒单派发与失败处置）、
``_order_submit``（报单解析与提交）；``BrokerOrderSubmitter`` 继承三个 mixin
并保留 ``__init__`` / ``install``，本模块再导出原有模块级名字，导入路径保持不变。
"""

from typing import Any, Callable

from ..log import get_logger
from ._order_legs import (
    PositionEffectUnresolved,
    _closable_quantity,
    _resolve_explicit_auto_legs,
    _split_close_legs,
    _split_today_yesterday,
    build_live_order_client_ids,
    find_live_close_position,
    resolve_live_order_legs,
    validate_live_order_client_ids,
)
from ._order_rejects import _OrderRejectsMixin
from ._order_risk_checks import _OrderRiskChecksMixin
from ._order_submit import _OrderSubmitMixin
from ._order_validation import (
    _TICK_TOLERANCE,
    _TICK_VALIDATED_ASSET_TYPES,
    _is_multiple,
    _validate_price_tick,
)
from .broker_models import BrokerCapability

logger = get_logger("gateway.live")


class BrokerOrderSubmitter(
    _OrderRiskChecksMixin, _OrderRejectsMixin, _OrderSubmitMixin
):
    """Inject broker-live submit_order helpers into a strategy instance."""

    def __init__(
        self,
        *,
        trader_gateway: Any,
        strategy: Any,
        resolve_trader_capabilities: Callable[[Any], BrokerCapability],
        next_client_order_id: Callable[[], str],
        can_submit_client_order: Callable[[str], bool],
        sync_order_id_mapping: Callable[[str, str], None],
        bind_order_owner: Callable[[str, str, str], None],
        notify_strategy_error: Callable[[Any, Exception, str, Any], None],
        payload_field: Callable[[Any, str], Any],
        get_execution_capabilities: Callable[[], dict[str, Any]],
        record_order_request: Callable[[str, Any], None],
        sync_group_mapping: Callable[[str, str], None] = lambda _c, _g: None,
        strategy_limits: dict[str, dict[str, float]] | None = None,
    ) -> None:
        """Bind strategy injection hooks, id mapping and capability callbacks.

        ``strategy_limits`` 形如 ``{"max_order_value": {"_default": 500.0}, ...}``,
        用于报单前的策略级限额前置风控(见 :meth:`_check_risk`)。省略则不做该校验
        —— 生产 broker_live 必须传入, 否则 `strategy_max_*` 在实盘静默失效
        (见 512f74ed:docs/zh/meta/signal-ingestion-rfc.md 3.3)。

        这里刻意收的是**限额快照而非 engine 引用**: 报单在策略回调内发生, 那一刻
        引擎正被 `run(&mut self)` 独占借用, 持有并调用 engine 必然
        `RuntimeError: Already borrowed`。
        """
        self._trader_gateway = trader_gateway
        self._strategy = strategy
        self._strategy_limits = strategy_limits or {}
        self._risk_reject_seq = 0
        self._broker_reject_seq = 0
        self._resolve_trader_capabilities = resolve_trader_capabilities
        self._next_client_order_id = next_client_order_id
        self._can_submit_client_order = can_submit_client_order
        self._sync_order_id_mapping = sync_order_id_mapping
        self._bind_order_owner = bind_order_owner
        self._notify_strategy_error = notify_strategy_error
        self._payload_field = payload_field
        self._get_execution_capabilities = get_execution_capabilities
        self._record_order_request = record_order_request
        self._sync_group_mapping = sync_group_mapping
        self._warned_ignored_params: set[str] = set()

    def install(self) -> None:
        """No-op: install now happens via `strategy.execution = BrokerExecution(...)`.

        Kept for call-site compatibility (`BrokerRuntime.install_submitter` still
        calls it) and as an extension point should submitter-only setup be
        needed again without touching the strategy object directly.
        """


__all__ = [
    "BrokerOrderSubmitter",
    "PositionEffectUnresolved",
    "_TICK_TOLERANCE",
    "_TICK_VALIDATED_ASSET_TYPES",
    "_closable_quantity",
    "_is_multiple",
    "_resolve_explicit_auto_legs",
    "_split_close_legs",
    "_split_today_yesterday",
    "_validate_price_tick",
    "build_live_order_client_ids",
    "find_live_close_position",
    "logger",
    "resolve_live_order_legs",
    "validate_live_order_client_ids",
]
