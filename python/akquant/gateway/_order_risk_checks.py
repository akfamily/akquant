"""网关报单前置风控与下单前检查 mixin.

从 ``gateway/order_submitter.py`` 拆出, 由 :class:`BrokerOrderSubmitter` 继承:
内置策略级限额校验、交易状态与申报数量规则预检、用户自定义下单前检查、
止损单提交前检查以及内置限额与自定义检查的统一拒单原因判定。
"""

from typing import TYPE_CHECKING, Any, Optional, cast

from ..akquant import check_strategy_limits
from ..log import build_log_extra, get_logger
from ..order_rules import resolve_trade_state, trade_state_reject_reason
from ..pre_trade import evaluate_pre_trade_checks
from .order_audit import record_reject
from .order_receipt import OrderReceipt

logger = get_logger("gateway.live")


class _OrderRiskChecksMixin:
    """报单前置风控与下单前检查(由 BrokerOrderSubmitter 继承)."""

    if TYPE_CHECKING:
        _strategy: Any
        _strategy_limits: dict[str, dict[str, float]]

        def _emit_risk_reject(
            self,
            *,
            symbol: str,
            side: str,
            quantity: float,
            price: float | None,
            owner_strategy_id: str,
            reason: str,
        ) -> None: ...

    def _contract_multiplier(self, symbol: str) -> float:
        """合约乘数(名义额 = 价格 × 数量 × 乘数); 标的未登记或取不到时按 1."""
        try:
            value = float(self._strategy.get_instrument(symbol).multiplier)
        except (KeyError, AttributeError, TypeError, ValueError):
            return 1.0
        return value if value > 0 else 1.0

    def _check_risk(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float | None,
        owner_strategy_id: str,
    ) -> str | None:
        """报单前校验策略级限额, 返回拒单原因(None 表示通过).

        broker_live 的订单不经 `ChannelProcessor`, 故 `strategy_max_*` 这组限额
        此前在实盘完全不生效(见 512f74ed:docs/zh/meta/signal-ingestion-rfc.md 3.3)。

        **为何不直接调 engine**: 报单发生在策略回调内, 那一刻
        `Engine::run(&mut self)` 正独占借用引擎对象, 任何经 Python 侧触达 `Engine`
        的调用都会 `RuntimeError: Already borrowed`。故改用无状态的
        `check_strategy_limits` —— 它与 `Engine::check_strategy_*_limit` 共用同一批
        Rust 自由函数, 拒单文案逐字一致, 不产生第二套规则。

        **覆盖范围**: 只含 order_value / order_size / position_size 三项(不依赖引擎
        运行态)。daily_loss / drawdown / risk_budget 依赖引擎累计盈亏与预算用量,
        无法在此校验, 仍是 broker_live 的缺口。
        """
        limits = self._strategy_limits
        if not limits:
            return None
        key = owner_strategy_id or "_default"
        max_order_value = limits.get("max_order_value", {}).get(key)
        max_order_size = limits.get("max_order_size", {}).get(key)
        max_position_size = limits.get("max_position_size", {}).get(key)
        if (
            max_order_value is None
            and max_order_size is None
            and max_position_size is None
        ):
            return None

        positions: dict[str, float] = {}
        if max_position_size is not None:
            execution = getattr(self._strategy, "execution", None)
            get_positions = getattr(execution, "get_positions", None)
            if callable(get_positions):
                try:
                    positions = {
                        str(k): float(v) for k, v in (get_positions() or {}).items()
                    }
                except Exception:  # noqa: BLE001 — 拿不到持仓不应阻断下单
                    logger.warning(
                        "前置风控读取持仓失败, 本笔跳过持仓上限校验",
                        exc_info=True,
                        extra=build_log_extra(phase="gateway"),
                    )
                    positions = {}

        try:
            return cast(
                Optional[str],
                check_strategy_limits(
                    strategy_id=key,
                    symbol=symbol,
                    side=str(side),
                    quantity=float(quantity),
                    price=price,
                    current_positions=positions,
                    max_order_value=max_order_value,
                    max_order_size=max_order_size,
                    max_position_size=max_position_size,
                    multiplier=self._contract_multiplier(symbol),
                ),
            )
        except Exception:  # noqa: BLE001 — 风控自身异常不应吞掉下单能力
            logger.warning(
                "前置风控校验异常, 本笔跳过策略级限额",
                exc_info=True,
                extra=build_log_extra(phase="gateway"),
            )
            return None

    def _trade_state_reject_reason(self, symbol: str) -> str | None:
        """按当日交易状态(停牌等)预检, 可交易或无规则时返回 None."""
        resolver = getattr(self._strategy, "market_rules_resolver", None)
        if resolver is None:
            return None
        try:
            now = self._strategy.now
        except Exception:
            now = None
        try:
            state = resolve_trade_state(resolver, symbol, now)
        except Exception:
            logger.warning(
                "按当日交易状态预检时解析失败, 本笔按拒单处理",
                exc_info=True,
                extra=build_log_extra(phase="gateway"),
            )
            return "Order rejected by trade state: state resolution failed"
        return trade_state_reject_reason(state)

    def _quantity_rule_reject_reason(
        self,
        side: str,
        symbol: str,
        quantity: float,
        *,
        position_effect: str = "auto",
    ) -> str | None:
        """按标的的申报数量规则(min_quantity / quantity_step)预检, 合法返回 None."""
        from ..strategy.trading_api import quantity_rule_reject_reason

        return quantity_rule_reject_reason(
            self._strategy,
            side,
            symbol,
            quantity,
            position_effect=position_effect,
        )

    def _run_pre_trade_checks(
        self,
        *,
        symbol: str,
        side: str,
        quantity: float,
        price: float | None,
        trigger_price: float | None,
        order_type: str | None,
        position_effect: str,
        reduce_only: bool,
        tag: str | None,
    ) -> str | None:
        """执行本次会话的下单前检查, 返回拒单原因(None 表示通过或没有检查).

        检查列表由 ``run_live(pre_trade_checks=)`` 写在策略实例上。与回测、模拟盘
        共用 ``pre_trade.evaluate_pre_trade_checks``; 实盘里检查抛异常或返回值类型
        不对时按拒单处理(原因写明是哪条检查出错), 不放行。

        ``order_type`` 是策略下单时写的委托类型(没写为 ``None``): 与回测同口径,
        没写时按是否给了 ``price`` / ``trigger_price`` 推断, 写了就照写的报给检查。
        """
        state_reason = self._trade_state_reject_reason(symbol)
        if state_reason is not None:
            return state_reason
        rule_reason = self._quantity_rule_reject_reason(
            side, symbol, quantity, position_effect=position_effect
        )
        if rule_reason is not None:
            return rule_reason
        checks = getattr(self._strategy, "_framework_pre_trade_checks", None)
        if not checks:
            return None
        return evaluate_pre_trade_checks(
            self._strategy,
            checks,
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=price,
            trigger_price=trigger_price,
            order_type=order_type or None,
            position_effect=position_effect,
            reduce_only=reduce_only,
            tag=tag,
            raise_on_error=False,
        )

    def reject_stop_order_by_pre_trade_checks(
        self,
        *,
        symbol: str,
        side: str,
        quantity: float,
        price: float | None,
        trigger_price: float | None,
        order_type: str | None,
        position_effect: str,
        reduce_only: bool,
        tag: str | None,
    ) -> OrderReceipt | None:
        """止损单登记进本地簿之前跑下单前检查: 被拒返回拒单回执, 通过返回 None.

        与回测同口径: 止损单在提交时检查一次(检查看到的是止损单本身的委托类型与
        触发前的价格), 触发后转成市价或限价单报给柜台时不再检查。被拒时与其他
        本地拒单一样记审计、回给策略 ``on_order`` + ``on_reject``。
        """
        reason = self._run_pre_trade_checks(
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=price,
            trigger_price=trigger_price,
            order_type=order_type,
            position_effect=position_effect,
            reduce_only=reduce_only,
            tag=tag,
        )
        if reason is None:
            return None
        owner_strategy_id = str(
            getattr(self._strategy, "_owner_strategy_id", "_default")
        )
        record_reject(
            strategy_id=owner_strategy_id,
            symbol=symbol,
            side=side,
            quantity=quantity,
            client_order_id="",
            reason=reason,
        )
        self._emit_risk_reject(
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=price,
            owner_strategy_id=owner_strategy_id,
            reason=reason,
        )
        return OrderReceipt(group_id="", order_ids=(), legs=(), failure="rejected")

    def _resolve_pre_submit_reject_reason(
        self,
        *,
        symbol: str,
        side: str,
        quantity: float,
        price: float | None,
        requested_order_type: str | None,
        position_effect: str,
        reduce_only: bool,
        tag: str | None,
        pre_trade_exempt: bool,
        owner_strategy_id: str,
    ) -> str | None:
        """前置风控 + 内置策略级限额; 通过返回 None, 否则返回拒单原因."""
        reject_reason = (
            None
            if pre_trade_exempt
            else self._run_pre_trade_checks(
                symbol=symbol,
                side=side,
                quantity=quantity,
                price=price,
                trigger_price=None,
                order_type=requested_order_type,
                position_effect=position_effect,
                reduce_only=reduce_only,
                tag=tag,
            )
        )
        if reject_reason is None:
            reject_reason = self._check_risk(
                symbol=symbol,
                side=side,
                quantity=quantity,
                price=price,
                owner_strategy_id=owner_strategy_id,
            )
        return reject_reason
