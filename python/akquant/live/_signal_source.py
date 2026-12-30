"""实盘外部信号源 mixin.

从 ``live/_runner.py`` 拆出, 由 :class:`akquant.live._runner.LiveRunner` 继承:
按 ``trading_mode`` 装配 ``SignalDispatcher`` 的下单出口并启动/停止信号源, 把
dispatcher 的拒单处理串到各策略 ``on_reject`` 之前, 以及把 SignalPort 交给
``signal_port_ready`` 回调。状态字段仍挂在 runner 实例上。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from ..log import get_logger

logger = get_logger("gateway.live")


class _SignalSourceMixin:
    """外部信号源启停与 SignalPort 交付(由 LiveRunner 继承)."""

    if TYPE_CHECKING:
        signal_source: Any
        trading_mode: str
        engine: Any
        signal_port_ready: Any
        _broker_order_submitter: Any
        _signal_dispatcher: Any

        def _runner_log_extra(self, *, phase: str) -> dict[str, Any]: ...
        def _wrap_callback(self, target: Any, name: str, wrapper: Any) -> None: ...

    def _start_signal_source(
        self, effective_strategy_id: str | None, strategies: list[Any]
    ) -> None:
        """按 trading_mode 选下单出口, 装好 dispatcher 并启动信号源.

        两种模式的风控覆盖面不同(见 akquant/signal/__init__.py 的说明):
        paper 经引擎注入走完整风控; broker_live 经柜台通道, 只有策略级三项限额
        前置生效 —— 因为引擎的实盘执行器不向柜台报单。
        """
        from ..signal.dispatcher import SignalDispatcher
        from ..signal.sinks import BrokerOrderSink, PaperOrderSink

        source: Any = self.signal_source
        if source is None:
            return
        try:
            if self.trading_mode == "broker_live":
                submitter = getattr(self, "_broker_order_submitter", None)
                if submitter is None:
                    raise RuntimeError(
                        "broker_live 下 signal_source 需要已装配的柜台下单器; "
                        "请检查 trader_broker 配置"
                    )
                sink: Any = BrokerOrderSink(submitter)
            else:
                port = cast(Any, self.engine).signal_port(effective_strategy_id)
                sink = PaperOrderSink(port)

            dispatcher = SignalDispatcher(
                sink, on_result=getattr(source, "on_result", None)
            )
            self._signal_dispatcher = dispatcher
            self._bind_signal_reject_hook(strategies, dispatcher)
            source.bind(dispatcher.dispatch)
            source.start()
            logger.info(
                "Signal source started (%s sink)",
                sink.mode,
                extra=self._runner_log_extra(phase="signal"),
            )
        except Exception as exc:  # noqa: BLE001 — 装配失败必须显式中止, 见下
            logger.critical(
                "信号源启动失败, 会话中止: %s",
                exc,
                exc_info=True,
                extra=self._runner_log_extra(phase="signal"),
            )
            # 与 SignalPort 交付失败不同: 那只是少一个可选能力, 而信号源是本次
            # 会话的**唯一订单来源**, 静默继续会跑出一个永不下单的空会话。
            raise

    def _bind_signal_reject_hook(self, strategies: list[Any], dispatcher: Any) -> None:
        """把 dispatcher.handle_reject 串到各策略的 on_reject 前面.

        用包装而非替换: 用户自己的 on_reject 仍要照常触发。
        """
        for strategy in strategies:
            if strategy is None:
                continue
            original = getattr(strategy, "on_reject", None)

            def wrapped(order: Any, _original: Any = original) -> None:
                dispatcher.handle_reject(order)
                if callable(_original):
                    _original(order)

            self._wrap_callback(strategy, "on_reject", wrapped)

    def _stop_signal_source(self) -> None:
        """停掉信号源(会话结束时调用, 异常隔离)."""
        source = self.signal_source
        if source is None:
            return
        try:
            source.stop()
        except Exception:  # noqa: BLE001 — 收尾失败不改变会话结果
            logger.warning(
                "信号源停止时抛出异常",
                exc_info=True,
                extra=self._runner_log_extra(phase="signal"),
            )

    def _deliver_signal_port(self, effective_strategy_id: str | None) -> None:
        """把 SignalPort 交给调用方(异常隔离: 交付失败不应中断会话启动).

        broker_live 下额外告警: 该模式的 `RealtimeExecutionClient` 不报柜台,
        经端口注入的订单会过风控进 active_orders 却永不成交, 静默失效风险高。
        """
        callback = self.signal_port_ready
        if callback is None:
            return
        if self.trading_mode == "broker_live":
            logger.warning(
                "signal_port_ready 在 trading_mode='broker_live' 下不能用于真实下单: "
                "引擎实盘执行器不报柜台, 经 SignalPort 注入的订单会通过风控并进入"
                "活动委托, 但既不撮合也不到柜台。broker_live 的外部信号请走 "
                "broker 下单通道",
                extra=self._runner_log_extra(phase="live"),
            )
        try:
            port = cast(Any, self.engine).signal_port(effective_strategy_id)
            callback(port)
        except Exception as exc:  # noqa: BLE001 — 交付失败不拖垮会话
            logger.error(
                "交付 SignalPort 失败: %s",
                exc,
                exc_info=True,
                extra=self._runner_log_extra(phase="live"),
            )
