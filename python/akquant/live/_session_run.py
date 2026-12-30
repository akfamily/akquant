"""实盘会话主循环 mixin.

从 ``live/_runner.py`` 拆出, 由 :class:`akquant.live._runner.LiveRunner` 继承:
柜台通道绑定、槽位策略启动与 replay 等待、会话限额、信号入口、主循环、
SIGTERM 守卫与收尾摘要。``_StrategyCallbackFanout`` 是同文件内的多槽位柜台
回调路由器, 状态字段仍挂在 runner 实例上。
"""

from __future__ import annotations

import signal
import threading
import time
from contextlib import contextmanager
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
)

from ..akquant import Bar
from ..log import get_logger
from ..strategy import Strategy
from ..strategy.replace_history import LiveSession
from ..utils import format_metric_value

logger = get_logger("gateway.live")


class _StrategyCallbackFanout:
    """多槽位 broker_live 的柜台回调路由器.

    与回测/paper 的槽位语义一致(``Rust 订单账本的槽位归属规则
    (src/order_ledger.rs::SlotOwnership)``):
    订单、成交、执行回报与 OCO/Bracket 协调(``_process_order_groups``)按
    ``owner_strategy_id`` 只派给所属槽位, owner 为空或不在任何槽位的归默认
    槽位; 账户回调 ``on_portfolio_update`` 是全账户的, 广播给全部槽位。

    owner 由 runner 的 ``_resolve_owner_strategy_id`` 解析: 先读 payload 的
    ``owner_strategy_id``(适配后的订单/成交已带), 取不到时按
    ``client_order_id``/``broker_order_id`` 查下单时登记的归属表(执行回报是
    原始 payload, 走这条)。每个槽位的回调经 runner 的
    ``_safe_strategy_callback`` 调用: 异常按该槽位记日志并转给它的 on_error,
    不影响其余槽位。

    单策略会话不经过本类, 回调目标就是主策略本身。
    """

    def __init__(
        self,
        strategies_by_slot: Dict[str, Strategy],
        default_slot_id: str,
        resolve_owner: Callable[[Any], str],
        safe_callback: Callable[[Strategy, str, Any], None],
    ):
        if default_slot_id not in strategies_by_slot:
            raise ValueError(
                f"默认槽位 {default_slot_id!r} 不在槽位表 "
                f"{sorted(strategies_by_slot)} 中; 请检查 strategy_id 与 "
                "strategies_by_slot 的配置"
            )
        self._strategies_by_slot = dict(strategies_by_slot)
        self._default_slot_id = default_slot_id
        self._resolve_owner = resolve_owner
        self._safe_callback = safe_callback

    def _owner_strategy(self, payload: Any) -> Strategy:
        owner = str(self._resolve_owner(payload) or "").strip()
        strategy = self._strategies_by_slot.get(owner)
        if strategy is None:
            return self._strategies_by_slot[self._default_slot_id]
        return strategy

    def _route(self, callback_name: str, payload: Any) -> None:
        self._safe_callback(self._owner_strategy(payload), callback_name, payload)

    def on_order(self, order: Any) -> None:
        self._route("on_order", order)

    def on_trade(self, trade: Any) -> None:
        self._route("on_trade", trade)

    def on_execution_report(self, report: Any) -> None:
        self._route("on_execution_report", report)

    def _process_order_groups(self, trade: Any) -> None:
        # OCO/Bracket 组登记在下单的槽位上, 只有它能撤对手腿/激活子单。
        self._route("_process_order_groups", trade)

    def _framework_save_state_after_trades(self, trade: Any) -> None:
        # 状态存储由全部槽位共用, 交给成交所属的槽位触发保存即可。
        self._route("_framework_save_state_after_trades", trade)

    def on_portfolio_update(self, snapshot: Any) -> None:
        for strategy in self._strategies_by_slot.values():
            self._safe_callback(strategy, "on_portfolio_update", snapshot)


class _SessionRunMixin:
    """会话主循环、柜台通道与收尾摘要(由 LiveRunner 继承)."""

    if TYPE_CHECKING:
        engine: Any
        signal_port_ready: Any
        signal_source: Any
        stop_flag: Any
        trading_mode: str
        _broker_event_bridge: Any

        def _attach_prestart_account_view(self, strategies: List[Strategy]) -> None: ...
        def _await_broker_ready(self, trader_gateway: Any, targets: list) -> None: ...
        def _await_replay_pushed(self, bundle: Any) -> None: ...
        def _bind_broker_callbacks(
            self, trader_gateway: Any, strategy: Strategy
        ) -> None: ...
        def _deliver_signal_port(self, effective_strategy_id: str | None) -> None: ...
        def _dispatch_slot_strategy_start(
            self, slot_strategies: Dict[str, Strategy]
        ) -> None: ...
        def _dispatch_strategy_stop(self) -> None: ...
        def _install_broker_order_submitter(
            self, trader_gateway: Any, strategy: Strategy
        ) -> None: ...
        def _resolve_owner_strategy_id(self, payload: Any) -> str: ...
        def _runner_log_extra(self, *, phase: str) -> dict[str, Any]: ...
        def _safe_strategy_callback(
            self, strategy: Strategy, callback_name: str, payload: Any
        ) -> None: ...
        def _start_signal_source(
            self, effective_strategy_id: str | None, strategies: list[Any]
        ) -> None: ...
        def _stop_broker_dispatcher(self) -> None: ...
        def _stop_signal_source(self) -> None: ...
        def _subscribed_symbol_set(self) -> set[str]: ...
        def _wrap_callback(self, target: Any, name: str, wrapper: Any) -> None: ...

    def _bind_broker_live_channel(
        self,
        bundle: Any,
        strategy_instance: Strategy,
        slot_strategy_instances: Dict[str, Strategy],
        effective_strategy_id: str,
    ) -> None:
        """broker_live 下绑定券商回调、下单器与等待柜台就绪(paper 不走此路)."""
        # Broker callbacks + submit/state/cancel overrides are broker_live-only.
        # A non-broker_live run (e.g. paper) uses simulated execution, so must not
        # route submit/reads/cancel to a real trader gateway even if one was built.
        if self.trading_mode == "broker_live" and bundle.trader_gateway is not None:
            strategy_targets = [strategy_instance, *slot_strategy_instances.values()]
            callback_target: Any = (
                _StrategyCallbackFanout(
                    {
                        effective_strategy_id: strategy_instance,
                        **slot_strategy_instances,
                    },
                    effective_strategy_id,
                    resolve_owner=self._resolve_owner_strategy_id,
                    safe_callback=self._safe_strategy_callback,
                )
                if len(strategy_targets) > 1
                else strategy_instance
            )
            self._bind_broker_callbacks(bundle.trader_gateway, callback_target)
            for target in strategy_targets:
                self._install_broker_order_submitter(bundle.trader_gateway, target)
            self._await_broker_ready(bundle.trader_gateway, strategy_targets)

    def _start_slot_strategies_and_await_replay(
        self,
        bundle: Any,
        strategy_instance: Strategy,
        slot_strategy_instances: Dict[str, Strategy],
    ) -> None:
        """挂开盘前账户视图并派发槽位策略 on_start; replay 下等推送线程灌完行情."""
        # slot 子策略的 on_start: Rust 只对主策略调 _on_start_internal, 回测
        # 在 Python 侧显式补(backtest/engine.py:3172-3176), 实盘此前没有 ——
        # slot 的 on_start/subscribe/指标注册全部不触发。放在 duration 处理
        # 之前: on_start 里可能注册 timer, 早于 deadline 设置更符合"启动完成
        # 再计时"。
        self._attach_prestart_account_view(
            [strategy_instance, *slot_strategy_instances.values()]
        )
        self._dispatch_slot_strategy_start(slot_strategy_instances)

        # replay: 等推送线程把行情全部推入 feed 再开跑(见 _await_replay_pushed)。
        # 放在 duration 计时之前: 等待时间不计入 duration。
        self._await_replay_pushed(bundle)

    def _apply_session_limits(
        self,
        strategy_instance: Strategy,
        slot_strategy_instances: Dict[str, Strategy],
        duration: Optional[str],
        bundle: Any,
        replay_awaits_close: bool,
    ) -> None:
        """按 duration 与 broker 声明的有界事件总数设置会话停止条件."""
        # Apply duration limit if specified
        if duration:
            logger.info(
                "Live auto-stop enabled: %s",
                duration,
                extra=self._runner_log_extra(phase="live"),
            )
            self._apply_time_limit(strategy_instance, duration)

        # 有界会话: broker 在 metadata 声明预期事件总数时, 事件放完即结束。
        # 键名不含具体 broker 名, 任何有界 live 数据源均可复用(另一个读
        # bundle.metadata 的地方是 _inject_data_freq 的 "freq" 键)。duration 仍作
        # 安全网: 若该总数因故永远达不到(例如数据含引擎会丢弃的事件), 墙钟兜底
        # 避免挂死。
        bounded_total = 0
        if bundle.metadata:
            try:
                bounded_total = int(bundle.metadata.get("bounded_event_total", 0) or 0)
            except (TypeError, ValueError):
                bounded_total = 0
        if bounded_total > 0:
            logger.info(
                "Bounded live session: will stop after %s market events",
                bounded_total,
                extra=self._runner_log_extra(phase="live"),
            )
            self._apply_bounded_event_limit(
                strategy_instance,
                bounded_total,
                list(slot_strategy_instances.values()),
                await_day_close=replay_awaits_close,
            )

    def _start_signal_ingress(
        self,
        strategy_instance: Strategy,
        slot_strategy_instances: Dict[str, Strategy],
        effective_strategy_id: str,
    ) -> None:
        """交付 SignalPort 并启动外部信号源(两者都必须在 engine.run() 之前)."""
        # 外部信号端口: 必须在 engine.run() 之前取。run() 会独占可变借用引擎对象,
        # 之后再取会撞 "Already borrowed"
        # (见 512f74ed:docs/zh/meta/signal-ingestion-rfc.md 4.2.1)。
        # 取到的是 channel sender 的克隆, 与引擎对象解耦, 可安全交给任意线程。
        if self.signal_port_ready is not None:
            self._deliver_signal_port(effective_strategy_id)

        if self.signal_source is not None:
            self._start_signal_source(
                effective_strategy_id,
                [strategy_instance, *slot_strategy_instances.values()],
            )

    def _run_live_session(
        self,
        strategy_instance: Strategy,
        slot_strategy_instances: Dict[str, Strategy],
        history_refresher: Any,
        show_progress: bool,
    ) -> None:
        """挂会话句柄与停止标志后运行引擎主循环, 按停止原因收尾并打摘要."""
        logger.info(
            "Running live strategy loop",
            extra=self._runner_log_extra(phase="live"),
        )
        # 收尾摘要的标题要如实反映停止原因: 因错误中止的会话若仍自称
        # "Manual Stop", 看起来就像正常手动停止, 而那条 CRITICAL 往往已被
        # 几十行日志淹没(实测反馈里"任务看着跑完了其实没跑"即此)。
        stop_reason = "Manual Stop"
        # 会话句柄: Strategy.replace_history 靠它确认"在实盘会话里", 并找到共用
        # 历史缓冲的其他策略实例(槽位、指标脚本)。紧贴主循环挂上, finally 里摘掉。
        live_session = LiveSession(
            strategies=[strategy_instance, *slot_strategy_instances.values()],
            allowed_symbols=set(self._subscribed_symbol_set()),
            history_refresh=history_refresher,
        )
        for current_strategy in live_session.strategies:
            current_strategy._framework_live_session = live_session
        # 可编程停止: 必须在 engine.run() 之前下发 —— run() 会独占可变借用引擎
        # 对象, 之后再设会撞 "Already borrowed"(与 signal_port_ready 同一约束)。
        # 任意线程对 StopFlag 调用 set() 后, 引擎在行情等待前检查并正常收尾。
        if self.stop_flag is not None:
            self.engine.set_stop_flag(self.stop_flag)

        try:
            # SIGTERM(平台的"停止"按钮通常就是它)转成 KeyboardInterrupt, 复用
            # 下面这条收尾路径; guard 只包主循环, 收尾期间恢复原 handler。
            with self._termination_signal_guard():
                self.engine.run(strategy_instance, show_progress=show_progress)
        except KeyboardInterrupt:
            logger.info(
                "Stopping live runner by user interrupt, termination signal"
                " or duration limit",
                extra=self._runner_log_extra(phase="live"),
            )
        except Exception as exc:
            # 系统级致命: 实盘 runner 整体因未捕获异常停止, 交易中断, 需人工立即介入。
            stop_reason = "ABORTED ON ERROR"
            logger.critical(
                "Stopping live runner due to error: %s",
                exc,
                exc_info=True,
                extra=self._runner_log_extra(phase="live"),
            )
        except BaseException as exc:
            # Rust 侧 panic 经 pyo3 抛出的 PanicException 继承 BaseException, 上面
            # 的 except Exception 接不住: 不在这里标记的话, 摘要标题仍是
            # "Manual Stop"、也没有 CRITICAL, 崩溃的会话看起来像正常手动停止。
            # 只补标记与日志, 异常照旧向外抛(SystemExit 等不该被吞)。
            stop_reason = "ABORTED ON ERROR"
            logger.critical(
                "Stopping live runner due to fatal error: %r",
                exc,
                exc_info=True,
                extra=self._runner_log_extra(phase="live"),
            )
            raise
        finally:
            # 策略收尾排最前: on_stop 里的撤单/平仓需要 broker 通道仍然活着,
            # 而摘要排最后才能反映 on_stop 落盘后的最终状态。
            self._dispatch_strategy_stop()
            for current_strategy in live_session.strategies:
                current_strategy._framework_live_session = None
                # replace_history 的"已入账到哪"只属于这次会话: 同一个实例之后再
                # 跑回测或另一段会话时, 不能因此跳过时间戳更早的 bar。
                current_strategy.__dict__.pop("_replaced_history_tails", None)
            self._stop_signal_source()
            self._stop_broker_dispatcher()
            # 主循环已退出: 摘掉日历修正回调(它持有 runner 的绑定方法), 下次会话
            # 重新开启钳制时再注册。
            self.engine.clear_calendar_override_callback()
            self._print_summary(stop_reason)

    @contextmanager
    def _termination_signal_guard(self) -> Iterator[None]:
        """会话主循环期间接住 SIGTERM, 转成 ``KeyboardInterrupt`` 走正常收尾.

        补的是"任务手动停止不触发 ``on_stop``"这条反馈的最后一段: ``run()``
        的 ``finally`` 覆盖正常结束 / ``KeyboardInterrupt`` / 异常中止三条路径,
        但平台若用 ``terminate()`` 停任务, 进程直接死在默认 SIGTERM 处理里,
        ``finally`` 根本不执行 —— ``on_stop`` 里的撤单/平仓全部落空。

        handler 只抛 ``KeyboardInterrupt``, 不在信号处理器里跑收尾逻辑: 撤单、
        平仓、打摘要都要在正常栈上跑, 而 ``run()`` 已经有一条被 ``duration``
        与 Ctrl+C 验证过的 ``KeyboardInterrupt`` 收尾路径(见
        ``_apply_time_limit``), 复用它比新开一条停止机制可靠。

        **只包主循环那一句**, 收尾阶段刻意恢复原 handler: 收尾期间再来一个
        SIGTERM 就按原行为(通常是直接终止)处理, 对齐"再按一次强制退出"的惯例,
        否则第二个信号会把 ``on_stop`` 的撤单打断在半路。

        **退出必须原样恢复**: ``run_live`` 可能被嵌进宿主进程(平台的任务进程里
        不止我们一个组件), 留着不还就是污染全局状态。

        两处已知覆盖不到的情况, 都不是本函数能解决的:

        - ``kill -9``(SIGKILL)与 Windows ``TerminateProcess``: 进程不经用户态
          代码即被回收, 任何框架都无解, 需要平台改成优雅停止。Windows 上
          ``signal.signal(SIGTERM, ...)`` 允许注册但实际不会被 ``TerminateProcess``
          递送, 因此那边这层是"装上了但用不上"。
        - 非主线程: ``signal.signal`` 只能在主线程调用, 平台把 ``run_live`` 跑在
          线程池里时装不上。此时**只告警并放行** —— 收不到 SIGTERM 收尾远好过
          让任务根本起不来。

        非主线程且调用方传了 ``stop_flag`` 时直接跳过, 不注册也不告警: 宿主已有
        停止入口, 注册必然失败, 那条告警只是每个会话一条的噪声。主线程不跳过,
        ``StopFlag`` 与 ``terminate()`` 两个入口并存。
        """
        if (
            getattr(self, "stop_flag", None) is not None
            and threading.current_thread() is not threading.main_thread()
        ):
            yield
            return

        def _on_terminate(signum: int, frame: Any) -> None:
            raise KeyboardInterrupt(f"received signal {signum} (SIGTERM)")

        installed = False
        previous: Any = None
        try:
            previous = signal.signal(signal.SIGTERM, _on_terminate)
            installed = True
        except (ValueError, OSError, AttributeError) as exc:
            # ValueError: 非主线程; OSError/AttributeError: 平台不支持该信号。
            logger.warning(
                "无法注册 SIGTERM handler (%s): 平台若用 terminate() 停任务,"
                " on_stop 不会触发。run_live 跑在非主线程时属预期",
                exc,
                extra=self._runner_log_extra(phase="live"),
            )
        try:
            yield
        finally:
            if installed:
                try:
                    signal.signal(signal.SIGTERM, previous)
                except (ValueError, OSError):
                    logger.debug(
                        "恢复原 SIGTERM handler 失败",
                        exc_info=True,
                        extra=self._runner_log_extra(phase="live"),
                    )

    # 线程安全说明: _order_requests / _broker_to_local_stop_id 由行情线程写
    # (_record_order_request/_record_stop_remap 经 submit / check_stop_triggers)、
    # 由 broker drain 线程读+清 (_lookup_* / _close_order_mapping)。每处都是单个
    # dict get/set/pop——CPython GIL 下原子, 无跨线程复合读改写, 故无需加锁; lookup
    # 与 pop 竞争只会得到 "命中" 或 None, 两者都是合法的事件时序结果。
    def _apply_bounded_event_limit(
        self,
        strategy: Any,
        total_events: int,
        slot_strategies: Sequence[Any] = (),
        await_day_close: bool = False,
    ) -> None:
        """让有界 live 会话在收到 ``total_events`` 个行情事件后自行结束.

        live 循环在 channel 空时返回 ``FeedAction::Wait`` 并无限循环
        (``src/data/feed.rs:358-366``), 而 ``Engine`` 未向 Python 暴露 ``stop()``。
        因此复用 ``duration`` 已验证的模式: 抛 ``KeyboardInterrupt``, 由 ``run()``
        的 ``except`` 接住并走正常收尾。

        此前 ``KeyboardInterrupt`` 沿 ``PipelineRunner::run()`` 冒泡到
        ``src/engine/python.rs`` 的 ``pipeline.run()`` ``Err`` 分支时会提前
        ``return``, 跳过紧随其后的会话收尾尾部窗口 flush(规格 5.3)。现已在
        ``Engine::run()`` 里识别 ``KeyboardInterrupt`` 并在继续传播前调用
        ``Engine::flush_window_tail`` 补上该 flush, 因此这条路径也会正确闭合
        尾部未满窗口(见 ``tests/test_window_live_replay.py``)。

        计数点选在框架入口 ``_on_bar_event_and_flush`` /
        ``_on_tick_event_and_flush``(Rust 调用点 ``src/engine/core.rs:1280`` 与
        ``:1334``): 这两个是每个事件必经之路, warmup 与
        ``_active_start_time_ns`` 预热过滤只影响用户的 ``on_bar``, 不影响这一层,
        因此计数精确。

        本机制不含具体 broker 语义: 任何在 ``GatewayBundle.metadata`` 中声明
        ``bounded_event_total`` 的 broker 都能复用。

        多 slot: Rust 对每个事件按 slot 0(主策略)→ slot 1..k 的顺序派发
        (``src/pipeline/stages/strategy.rs``)。计数放在主策略上(每个事件最先
        到它), 但中断要等**最后一个** slot 处理完第 N 个事件才抛——否则会话在
        主策略处理完最后一根 bar 时就结束, 后面的 slot 永远收不到它。

        replay 数据结束时最后事件已到其交易日收盘(``await_day_close=True``, 见
        ``_configure_replay_lifecycle``): 最后事件后不中断, 由引擎等该日收盘定时器
        结算并派发 on_after_trading 后自行结束(超时 5 秒告警并结束), 与回测一样
        触发末日日终。计数仍照常累计。

        :param slot_strategies: 按派发顺序排列的其余 slot 策略
        :param await_day_close: 最后事件后是否交给引擎等末日结算再结束
        """
        if total_events <= 0:
            return

        method_names = ("_on_bar_event_and_flush", "_on_tick_event_and_flush")
        state = {"count": 0}

        def _counting(original: Any) -> Any:
            def wrapped(event: Any, ctx: Any) -> Any:
                result = original(event, ctx)
                state["count"] += 1
                return result

            return wrapped

        def _stopping(original: Any) -> Any:
            def wrapped(event: Any, ctx: Any) -> Any:
                # 先处理完本事件再判断, 使第 N 个事件不被截断。
                result = original(event, ctx)
                if state["count"] >= total_events and not await_day_close:
                    raise KeyboardInterrupt(
                        f"bounded live session complete: {total_events} events"
                    )
                return result

            return wrapped

        for method_name in method_names:
            original = getattr(strategy, method_name, None)
            if original is not None:
                self._wrap_callback(strategy, method_name, _counting(original))
            # 最后一个有该入口的目标负责中断(只有主策略时就是它自己)。
            targets = [strategy, *slot_strategies]
            last = next(
                (t for t in reversed(targets) if getattr(t, method_name, None)),
                None,
            )
            if last is not None:
                self._wrap_callback(
                    last, method_name, _stopping(getattr(last, method_name))
                )

    def _apply_time_limit(self, strategy: Strategy, duration_str: str) -> None:
        """Inject time check into strategy methods."""
        import re

        # Parse duration
        duration_sec = 0
        match = re.match(r"^(\d+)([smh]?)$", duration_str)
        if match:
            val, unit = match.groups()
            val = int(val)
            if unit == "s" or unit == "":
                duration_sec = val
            elif unit == "m":
                duration_sec = val * 60
            elif unit == "h":
                duration_sec = val * 3600
        else:
            logger.warning(
                "Ignored invalid live duration format: %s",
                duration_str,
                extra=self._runner_log_extra(phase="live"),
            )
            return

        start_time = time.time()

        # 墙钟兜底(主路径): 把截止时刻下沉到引擎的等待循环, 使会话在行情停摆时
        # 也能到点结束。此前只有下面的回调 patch, 而它在无行情时永不触发 ——
        # 行情一停就挂死(见 512f74ed:docs/zh/meta/signal-ingestion-rfc.md 4.6)。
        self.engine.set_session_deadline_ns(
            int((start_time + duration_sec) * 1_000_000_000)
        )

        # 回调 patch(保留): 有行情时能更早地在事件边界处停下, 与上面互补。
        original_on_bar = strategy.on_bar

        def wrapped_on_bar(bar: Bar) -> None:
            if time.time() - start_time > duration_sec:
                raise KeyboardInterrupt(f"Duration {duration_str} reached")
            original_on_bar(bar)

        self._wrap_callback(strategy, "on_bar", wrapped_on_bar)

        # Patch on_tick if it exists/is overridden
        if hasattr(strategy, "on_tick"):
            original_on_tick = strategy.on_tick

            def wrapped_on_tick(tick: Any) -> None:
                if time.time() - start_time > duration_sec:
                    raise KeyboardInterrupt(f"Duration {duration_str} reached")
                original_on_tick(tick)

            self._wrap_callback(strategy, "on_tick", wrapped_on_tick)

    def _print_summary(self, stop_reason: str = "Manual Stop") -> None:
        try:
            results = self.engine.get_results()
            total_return_display = format_metric_value(
                "total_return_pct", results.metrics.total_return_pct
            )
            annualized_return_display = format_metric_value(
                "annualized_return", results.metrics.annualized_return
            )
            max_drawdown_display = format_metric_value(
                "max_drawdown_pct", results.metrics.max_drawdown_pct
            )
            win_rate_display = format_metric_value("win_rate", results.metrics.win_rate)
            summary_lines = [
                "=" * 50,
                f"TRADING SUMMARY ({stop_reason})",
                "=" * 50,
                f"Total Return: {total_return_display}",
                f"Annualized Return: {annualized_return_display}",
                f"Max Drawdown: {max_drawdown_display}",
                f"Sharpe Ratio: {results.metrics.sharpe_ratio:.4f}",
                f"Win Rate: {win_rate_display}",
                f"Total Trades: {len(results.trades)}",
            ]
            bridge = getattr(self, "_broker_event_bridge", None)
            if bridge is not None and hasattr(bridge, "dropped_event_counts"):
                # 局部 try/except: 计数是可观测性附加项, 不能让它的失败(或返回值
                # 格式不对, 例如非 dict-like)拖垮已经算好的收益率/回撤/成交数这些
                # 远更重要的摘要主体。格式化也必须在 try 内 —— else 只做不会失败
                # 的纯粹 append, 否则 counts.get(...) 抛出的 AttributeError 会跟
                # dropped_event_counts() 本身抛异常一样冒泡到最外层大 try。
                try:
                    counts = bridge.dropped_event_counts()
                    # 这几行是过滤/去重的可见性兜底: 日志会被降级淹没, 摘要不会。
                    # 三个计数在稳态下都会持续增长(计数点在 queue_event 入口、
                    # 早于去重, 而全量 sync 返回全账户数据 ⇒ 同一笔委托每轮
                    # 重复 +1), 都不是故障信号 —— 判断是否真有标的匹配问题看
                    # 下面点名的标的是不是本任务挂载的, 别看数值大小。
                    foreign_line = (
                        f"Dropped (foreign symbol): {counts.get('foreign_symbol', 0)}"
                    )
                    # 点名被挡的标的: 计数每轮 sync 重复累加, 单看数值分不清
                    # "账户里有别人的挂单"(预期)与"匹配把自己的回报挡掉了"
                    # (故障), 名单能让对接方一眼看出有没有自己挂载的标的。
                    blocked_symbols = (
                        bridge.dropped_foreign_symbol_names()
                        if hasattr(bridge, "dropped_foreign_symbol_names")
                        else set()
                    )
                    if blocked_symbols:
                        names = ", ".join(sorted(str(s) for s in blocked_symbols))
                        foreign_line += (
                            f" [{names}]"
                            " (若其中有本任务挂载的标的, 才说明标的匹配有问题)"
                        )
                    duplicate_line = (
                        f"Dropped (duplicate order): {counts.get('duplicate_order', 0)}"
                    )
                    foreign_task_line = (
                        f"Dropped (foreign task): {counts.get('foreign_task', 0)}"
                    )
                except Exception:
                    logger.debug(
                        "dropped_event_counts() failed or returned an unexpected"
                        " shape, skipping drop-count lines",
                        exc_info=True,
                        extra=self._runner_log_extra(phase="live"),
                    )
                else:
                    summary_lines.append(foreign_line)
                    summary_lines.append(duplicate_line)
                    summary_lines.append(foreign_task_line)
            summary_lines.append("=" * 50)

            # Print Current Positions if available
            if results.snapshots:
                last_snapshots = results.snapshots[-1][1]
                summary_lines.extend(["", "Current Positions:"])
                has_pos = False
                for s in last_snapshots:
                    if abs(s.quantity) > 0:
                        summary_lines.append(f"  {s.symbol}: {s.quantity}")
                        has_pos = True
                if not has_pos:
                    summary_lines.append("  (None)")

            logger.info(
                "%s",
                "\n".join(summary_lines),
                extra=self._runner_log_extra(phase="live"),
            )
        except Exception:
            logger.warning(
                "Failed to generate live trading summary",
                exc_info=True,
                extra=self._runner_log_extra(phase="live"),
            )
