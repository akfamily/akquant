"""实盘策略装配 mixin.

从 ``live/_runner.py`` 拆出, 由 :class:`akquant.live._runner.LiveRunner` 继承:
策略实例构造、槽位拓扑与启动/停止派发、上下文与市场规则注入、运行参数与
风控限额下发、指标流挂接等。状态字段仍挂在 runner 实例上。
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
    Union,
    cast,
)

from ..akquant import Bar
from ..indicator_recording import IndicatorSink, declare_plotted_indicators
from ..log import get_logger
from ..order_rules import MarketRulesResolver
from ..rules import MarketRulesConfig
from ..state_store import STATE_SESSION_ATTR, LiveStateSession
from ..strategy import (
    Strategy,
    ensure_run_info_untampered,
    reconcile_strategy_id,
)
from ..strategy.framework_hooks import normalize_dual_stream_declaration
from ..strategy.loader import resolve_strategy_input
from ..strategy.replace_history import capture_pristine_indicators
from ..strategy.run_info import (
    EMPTY_RUN_INFO,
    reject_context_keys_shadowing_internals,
)
from ..strategy.runtime_config import apply_strategy_runtime_config
from ..strategy.window import configure_engine_window_subscriptions
from ._instrument_resolution import _instruments_to_snapshots
from ._strategy_maps import (
    normalize_strategy_bool_map,
    normalize_strategy_float_map,
    normalize_strategy_int_map,
    validate_strategy_map_keys,
)
from ._stream_sink import (
    NotifyEmitter,
    StreamingIndicatorSink,
    UserMessageStreamSink,
)

logger = get_logger("gateway.live")


class _StrategySetupMixin:
    """策略实例构造、槽位装配与注入(由 LiveRunner 继承)."""

    if TYPE_CHECKING:
        broker: str
        context: Any
        engine: Any
        instruments: Any
        runtime_config_override: Any
        strategies_by_slot: Any
        strategy_cls: Any
        strategy_id: Any
        strategy_runtime_config: Any
        trading_mode: str
        _indicator_recorder_override: Any
        _stream_on_event: Any
        _run_info: Any
        _pre_trade_checks: Any
        _state_store: Any
        _state_session: Any
        _stop_target_strategy: Any
        _stop_target_slot_strategies: Any
        _explicit_strategy_id: Any
        _market_rules: Any
        _broker_profile: Any
        _market_gateway: Any
        _tick_bar_resolver: Any
        strategy_loader: Any
        strategy_loader_options: Any
        strategy_source: Any
        strategy_priority: Any
        strategy_max_position_size: Any
        strategy_max_order_size: Any
        strategy_max_order_value: Any
        strategy_max_daily_loss: Any
        strategy_max_drawdown: Any
        strategy_reduce_only_after_risk: Any
        strategy_risk_cooldown_bars: Any
        strategy_risk_budget: Any
        portfolio_risk_budget: Any
        risk_budget_mode: Any
        risk_budget_reset_daily: Any

        def _apply_preload_history(
            self,
            strategies: list[Strategy],
            preload: Any = None,
            auto: bool = False,
            window_seed: Optional[list[Bar]] = None,
        ) -> None: ...
        def _is_replay_market(self) -> bool: ...
        def _resolve_auto_preload(
            self, strategies: list[Strategy], bundle: Any, symbols: list[str]
        ) -> Optional[list[Bar]]: ...
        def _resolve_window_seed(
            self, strategies: list[Strategy], bundle: Any, symbols: list[str]
        ) -> Optional[list[Bar]]: ...
        def _runner_log_extra(self, *, phase: str) -> dict[str, Any]: ...
        def _session_timezone(self) -> str: ...

    def _build_and_prepare_strategies(
        self, bundle: Any, symbols: List[str]
    ) -> Tuple[Strategy, Dict[str, Strategy], str]:
        """建策略实例并完成时区/运行信息/状态存储/运行时配置/槽位/数据注入与历史预热."""
        # Create Strategy Instances
        strategy_instance, slot_strategy_instances, effective_strategy_id = (
            self._build_strategy_topology()
        )
        # 记录收尾目标: finally 里不能用局部变量 —— 策略创建之前就可能抛,
        # 那时局部名尚未绑定。
        self._stop_target_strategy = strategy_instance
        self._stop_target_slot_strategies = slot_strategy_instances
        # 策略时区与引擎一致(与 run_backtest 相同, 覆盖策略自设的值): 定时器、
        # 生命周期钩子与 naive 时间的本地化都读 strategy.timezone。
        for current_strategy in [strategy_instance, *slot_strategy_instances.values()]:
            current_strategy.timezone = self._session_timezone()
            # 运行信息(self.run_info): 每次会话都写, 不沿用实例上次运行留下的值
            ensure_run_info_untampered(current_strategy)
            current_strategy._framework_run_info = getattr(
                self, "_run_info", EMPTY_RUN_INFO
            )
            # 实盘标记(self.is_live): 早于任何 on_start —— 槽位策略的 on_start 由
            # _dispatch_slot_strategy_start 触发, 那时会话句柄还没挂上, 不能拿句柄
            # 当判据。复位见 _clears_live_mark。
            current_strategy._framework_is_live = True
            # 下单前检查: 每次会话都写(不传为空元组), 早于任何 on_start; 会话结束
            # 时与实盘标记一起复位。
            current_strategy._framework_pre_trade_checks = getattr(
                self, "_pre_trade_checks", ()
            )
        # 状态变量的保存与恢复: 早于任何 on_start(各策略在自己的 on_start 之后恢复);
        # 声明不合法在这里报错, 此时还没有连接行情。摘除见 _clear_live_mark。
        self._attach_state_session(
            {effective_strategy_id: strategy_instance, **slot_strategy_instances}
        )
        # 运行时配置下发放在最前: error_mode 等字段影响 on_start 自身的异常
        # 处理与指标声明(self.I 在 on_start 里调用) —— 主策略的 on_start 由
        # Rust 在 engine.run() 内触发, 槽位由 _dispatch_slot_strategy_start
        # 触发, 两者都在下面。
        self._apply_runtime_config(
            [strategy_instance, *slot_strategy_instances.values()]
        )
        self._configure_strategy_slots(
            strategy_instance, slot_strategy_instances, effective_strategy_id
        )
        self._inject_data_freq(
            [strategy_instance, *slot_strategy_instances.values()], bundle
        )
        self._inject_dual_stream(
            [strategy_instance, *slot_strategy_instances.values()], bundle
        )
        self._attach_indicator_stream(
            [strategy_instance, *slot_strategy_instances.values()]
        )
        # 历史预热: 必须在 _inject_data_freq(下发窗口订阅)之后 —— 否则灌入时
        # 聚合器订阅表为空, 不产出窗口历史; 又必须在任何 on_start 之前 ——
        # 指标回放挂在 _on_start_internal 末尾, 靠这里先把回放序列交给策略。
        # 调用方没给 preload_history 时, 由行情源的 history_provider 自动补
        # (同一条灌入路径, 只是数据来源不同)。
        preload_targets = [strategy_instance, *slot_strategy_instances.values()]
        window_seed = self._resolve_window_seed(preload_targets, bundle, symbols)
        auto_bars = self._resolve_auto_preload(preload_targets, bundle, symbols)
        if auto_bars is None:
            self._apply_preload_history(preload_targets, window_seed=window_seed)
        else:
            self._apply_preload_history(
                preload_targets, preload=auto_bars, auto=True, window_seed=window_seed
            )
        return strategy_instance, slot_strategy_instances, effective_strategy_id

    def _build_strategy_instance(self, strategy_input: Any) -> Strategy:
        resolved_strategy_input = resolve_strategy_input(
            strategy=cast(
                Optional[Union[type[Strategy], Strategy, Callable[[Any, Bar], None]]],
                strategy_input,
            ),
            strategy_source=getattr(self, "strategy_source", None),
            strategy_loader=getattr(self, "strategy_loader", None),
            strategy_loader_options=getattr(self, "strategy_loader_options", None),
        )
        if isinstance(resolved_strategy_input, type) and issubclass(
            resolved_strategy_input, Strategy
        ):
            return cast(Strategy, resolved_strategy_input())
        if isinstance(resolved_strategy_input, Strategy):
            return resolved_strategy_input
        if callable(resolved_strategy_input):
            from akquant.backtest import FunctionalStrategy

            return FunctionalStrategy(
                initialize=getattr(self, "initialize", None),
                on_bar=cast(Callable[[Any, Bar], None], resolved_strategy_input),
                on_start=getattr(self, "on_start", None),
                on_stop=getattr(self, "on_stop", None),
                on_tick=getattr(self, "on_tick", None),
                on_order=getattr(self, "on_order", None),
                on_trade=getattr(self, "on_trade", None),
                on_reject=getattr(self, "on_reject", None),
                on_before_trading=getattr(self, "on_before_trading", None),
                on_after_trading=getattr(self, "on_after_trading", None),
                on_cross_section=getattr(self, "on_cross_section", None),
                on_portfolio_update=getattr(self, "on_portfolio_update", None),
                on_error=getattr(self, "on_error", None),
                on_timer=getattr(self, "on_timer", None),
                on_bars=getattr(self, "on_bars", None),
                context=getattr(self, "context", {}),
                run_info=getattr(self, "_run_info", EMPTY_RUN_INFO),
                # initialize 在构造函数里执行: 让它读到的 ctx.is_live 已是 True
                _is_live=True,
            )
        raise TypeError("strategy must be Strategy type/instance or callable")

    def _wrap_callback(self, target: Any, name: str, wrapper: Any) -> None:
        """把 ``target`` 实例上的回调 ``name`` 换成 ``wrapper``, 并登记原状.

        会话期间装到策略实例上的包装(到点停下、数满停下、回调后冲刷指标快照、
        信号源的拒单钩子)只属于这一次会话, 一律经这里装, 由
        ``_restore_wrapped_callbacks`` 在会话结束时按相反顺序摘掉。留在实例上的话,
        同一个实例再交给 ``run_live`` 会被上次的计数器或时限立刻中断, 交给
        ``run_backtest`` 则直接抛 ``KeyboardInterrupt``。

        登记的是"实例自己的 ``__dict__`` 里原先有没有这个名字、值是什么": 没有就
        在还原时删掉(回调重新解析到策略类的方法), 有就放回原值(用户自己挂在实例上
        的回调不受影响)。按 ``__dict__`` 取登记表: 允许绕过 ``__init__`` 的调用方。
        """
        state = vars(target)
        records = self.__dict__.setdefault("_wrapped_callbacks", [])
        records.append((target, name, name in state, state.get(name)))
        setattr(target, name, wrapper)

    def _restore_wrapped_callbacks(self) -> None:
        """摘掉本次会话装到各策略实例上的回调包装(见 ``_wrap_callback``).

        排在 ``on_stop`` 之后(同 ``_clear_live_mark``); 会话起不来时同样执行。
        """
        records = self.__dict__.pop("_wrapped_callbacks", None) or []
        for target, name, had, previous in reversed(records):
            state = vars(target)
            if had:
                state[name] = previous
            else:
                state.pop(name, None)

    def _clear_live_mark(self) -> None:
        """会话结束(含起不来): 主策略与各槽位策略的 ``is_live`` 恢复为 ``False``.

        排在 ``on_stop`` 之后(``on_stop`` 在 ``run`` 自己的 ``finally`` 里派发), 所以
        ``on_stop`` 里读到的仍是 ``True``。按 getattr 取: 允许绕过 ``__init__`` 的
        调用方。
        """
        targets = [
            getattr(self, "_stop_target_strategy", None),
            *(getattr(self, "_stop_target_slot_strategies", None) or {}).values(),
        ]
        for target in targets:
            if target is not None:
                target._framework_is_live = False
                # 本次会话的下单前检查不留在实例上(同一实例之后可能交给别的入口)
                target._framework_pre_trade_checks = ()
                # 状态存储的绑定同样只属于这次会话
                target.__dict__.pop(STATE_SESSION_ATTR, None)
        self._state_session = None

    def _attach_state_session(self, targets: Dict[str, Strategy]) -> None:
        """传了 ``state_store`` 时, 把本次会话的状态协调者挂到各策略实例上.

        :raises ValueError: 某个策略的 ``state_variables`` 声明不合法
        """
        self._state_session = None
        store = getattr(self, "_state_store", None)
        if store is None:
            return
        session = LiveStateSession(store, targets)
        if not session.has_declarations:
            logger.warning(
                "run_live 传了 state_store, 但没有策略声明 state_variables: 本次会话"
                '不会保存任何状态。请在策略类上声明, 如 state_variables = ("phase",)',
                extra=self._runner_log_extra(phase="live"),
            )
            return
        self._state_session = session
        for target in targets.values():
            target.__dict__[STATE_SESSION_ATTR] = session

    def _build_strategy_topology(self) -> tuple[Strategy, Dict[str, Strategy], str]:
        strategy_instance = self._build_strategy_instance(self.strategy_cls)
        # run_live 门面只能对已传入的类对账; strategy_source 加载出的类要在这里
        # 补一次, 否则类定义行的 id= 被静默忽略。
        declared_id = reconcile_strategy_id(
            strategy_instance, getattr(self, "_explicit_strategy_id", None)
        )
        if declared_id and declared_id != self.strategy_id:
            if declared_id in self.strategies_by_slot:
                raise ValueError(
                    f"策略类定义行的 id={declared_id!r} 与已有 slot key 重复; "
                    "请改用其他 id"
                )
            self.strategy_id = declared_id
        slot_strategy_instances: Dict[str, Strategy] = {}
        for slot_key, slot_input in self.strategies_by_slot.items():
            slot_key_str = str(slot_key).strip()
            if not slot_key_str:
                raise ValueError("strategy slot id cannot be empty")
            slot_strategy_instances[slot_key_str] = self._build_strategy_instance(
                slot_input
            )
        return strategy_instance, slot_strategy_instances, self.strategy_id

    def _attach_prestart_account_view(self, strategies: List[Strategy]) -> None:
        """把开跑前的账户视图挂到各策略上, 供 on_start 读账户.

        主策略的 on_start 由 Rust 在 ``engine.run()`` 内触发, 槽位的由
        ``_dispatch_slot_strategy_start`` 触发, 都早于第一个行情事件, 策略上还
        没有引擎上下文。这里按引擎此刻的资金生成只读视图; 经柜台交易的会话读数
        走柜台, 不用它。单测里的替身引擎没有该方法时跳过。
        """
        view = self.engine.prestart_context()
        for strategy in strategies:
            strategy._framework_prestart_ctx = view

    def _dispatch_slot_strategy_start(
        self, slot_strategies: Dict[str, Strategy]
    ) -> None:
        """触发 slot 子策略的 on_start.

        主策略**刻意不在这里调**: 它的 `on_start` 由 Rust 在 `engine.run()`
        内触发(`src/engine/python.rs:1167`)。若在 Python 侧提前调, `on_start`
        里的 `subscribe()` / timer 注册会挪到 `_apply_time_limit` 之前发生,
        改变现有实盘时序(Rust 那次因 `_start_initialized` 幂等不会重复执行,
        但顺序变了)。slot 没有这个约束 —— 它此前一次都不触发。

        异常**不吞**: 启动期失败应当让会话起不来, 与收尾期(见
        `_dispatch_strategy_stop`)吞异常的取舍相反。对齐回测
        `backtest/engine.py:3172-3176` 同样不包 try/except 的写法。
        """
        for slot_strategy in slot_strategies.values():
            if hasattr(slot_strategy, "_on_start_internal"):
                slot_strategy._on_start_internal()
            elif hasattr(slot_strategy, "on_start"):
                slot_strategy.on_start()

    def _dispatch_strategy_stop(self) -> None:
        """会话收尾: 触发主策略与 slot 子策略的 on_stop(异常隔离).

        与回测(`backtest/engine.py:4757`)的差异有两处, 都是刻意的:

        1. 走 `_on_stop_live_internal` 而非 `_on_stop_internal` —— 后者串了
           三个回测语义的数据覆盖校验, 实盘会误报, 且其中
           `_check_incremental_hl_bar_coverage` 会抛异常打断收尾。
        2. **不重抛** `StrategyConfigurationError` —— 会抛它的那三个校验根本
           不在实盘收尾路径里; 而实盘的 `finally` 抛出会盖掉 `try` 里真正的
           停止原因, 包括标记 `ABORTED ON ERROR` 的 CRITICAL, 使"任务看着
           跑完了其实没跑"重现。一律吞成 ERROR。

        主策略与每个 slot 各自独立 try/except: 一个 slot 的 on_stop 抛错不能
        阻止其余 slot 收尾。
        """
        targets: List[tuple[str, Strategy]] = []
        main_strategy = getattr(self, "_stop_target_strategy", None)
        if main_strategy is not None:
            targets.append(("on_stop", main_strategy))
        for slot_strategy in getattr(self, "_stop_target_slot_strategies", {}).values():
            targets.append(("slot on_stop", slot_strategy))

        for label, target in targets:
            try:
                if hasattr(target, "_on_stop_live_internal"):
                    target._on_stop_live_internal()
                elif hasattr(target, "on_stop"):
                    target.on_stop()
            except Exception as exc:  # noqa: BLE001 — 收尾失败不改变会话结果
                logger.error(
                    "Error in %s: %s",
                    label,
                    exc,
                    exc_info=True,
                    extra=self._runner_log_extra(phase="strategy"),
                )
        # on_stop 之后保存一次状态变量: on_stop 里改的值也落盘。没完成恢复的槽位
        # (会话没起来)不保存, 见 LiveStateSession.save。
        state_session = getattr(self, "_state_session", None)
        if state_session is not None:
            state_session.save()

    def _configure_strategy_slots(
        self,
        strategy_instance: Strategy,
        slot_strategy_instances: Dict[str, Strategy],
        effective_strategy_id: str,
    ) -> None:
        configured_slot_ids = [effective_strategy_id]
        for slot_id in slot_strategy_instances.keys():
            if slot_id not in configured_slot_ids:
                configured_slot_ids.append(slot_id)

        setattr(strategy_instance, "_owner_strategy_id", effective_strategy_id)
        for slot_id, slot_strategy in slot_strategy_instances.items():
            setattr(slot_strategy, "_owner_strategy_id", slot_id)

        strategy_targets = [strategy_instance, *slot_strategy_instances.values()]
        default_ready = getattr(self, "trading_mode", "paper") != "broker_live"
        self._configure_strategy_targets(strategy_targets, default_ready)
        self._install_subscription_forwarder(strategy_targets)
        self._inject_market_rules_into_strategies(strategy_targets)
        self._inject_context_into_strategies(strategy_targets)
        self._register_engine_strategy_slots(
            configured_slot_ids,
            strategy_instance,
            slot_strategy_instances,
            effective_strategy_id,
        )

    def _configure_strategy_targets(
        self, strategy_targets: List[Strategy], default_ready: bool
    ) -> None:
        """设置各策略的 owner 归属、券商就绪标记、引擎绑定与实盘运行标记."""
        for target in strategy_targets:
            setattr(target, "broker_ready", default_ready)
            # paper 由引擎撮合: 与回测一样把引擎交给策略, place_bracket / place_oco
            # 因此登记为引擎计划(子单带角色、只减仓、OCO 由引擎联动)。柜台路径
            # 的订单在柜台, 仍走策略侧的本地联动。
            # 同一个实例此前跑过回测或 paper 时带着旧引擎: 柜台模式下清掉, 否则
            # 分组会登记到已经结束的引擎上, 柜台侧的子单不激活、同伴不撤。
            if default_ready:
                setattr(target, "_engine", getattr(self, "engine", None))
            else:
                setattr(target, "_engine", None)
                setattr(target, "_use_engine_oco", False)
                setattr(target, "_use_engine_bracket", False)
            # 标记实盘: 让 Strategy.subscribe() 能告知用户它在实盘不生效
            # (实盘订阅集来自 run_live(instruments=...))。
            mark_live = getattr(target, "_set_live_market_data_owner", None)
            if callable(mark_live):
                mark_live()
            # replace_history 重建指标要用到直接传实例声明的指标的初始状态:
            # __init__ 里的声明此刻还没被推进过, 在这里留副本(on_start 里的声明
            # 由 Strategy.I 自己留)。
            capture_pristine_indicators(target)
            # replay: on_bars 按时间片边界派发(见 bar_batch._is_live)
            setattr(target, "_live_replay_market", self._is_replay_market())
            # 无条件置空 _symbol_whitelist(而非只在它已是 None 时跳过): 与
            # run_from_checkpoint 对 _symbol_whitelist / _strategy_fill_policy_map
            # 等字段的处理同一类问题(见该函数与 commit ac277ae 的同名注释)——
            # `strategy_cls` 允许直接传一个已构造好的 Strategy 实例(见
            # `_build_strategy_instance`), 该实例若来自 `load_checkpoint()`
            # 恢复(pickle 整体恢复 `__dict__`), 会带着上一段回测遗留的非 None
            # `_symbol_whitelist`。`Strategy.subscribe()` 对白名单的校验不区分
            # 回测/实盘(见该方法文档"实盘不做白名单校验", 但代码本身没有按
            # `_live_market_data_owner` 分支跳过这段检查), 残留的白名单会让
            # `on_start`/`initialize` 里的正常 `subscribe()` 被上一次回测的
            # 白名单误拦, 是与已修三个 Critical 同一类"pickle 残留污染新会话"
            # 的问题。实盘本就不设白名单, 无条件清空是安全的。
            setattr(target, "_symbol_whitelist", None)

    def _inject_market_rules_into_strategies(
        self, strategy_targets: List[Strategy]
    ) -> None:
        """把市场规则解析器与合约快照注入各策略(实盘预检读取)."""
        # getattr 兜底与同方法内 trading_mode 一致: 允许绕过 __init__ 的调用方。
        market_rules = getattr(self, "_market_rules", None) or MarketRulesConfig()
        market_rule_resolver = MarketRulesResolver(market_rules)
        instrument_snapshots = _instruments_to_snapshots(
            getattr(self, "instruments", None) or [],
            market_rules=market_rules,
            broker_profile=getattr(self, "_broker_profile", None),
            timezone=self._session_timezone(),
        )
        for target in strategy_targets:
            target._set_instrument_snapshots(instrument_snapshots)
            # 当日交易状态(停牌等)按行情时间动态解析, 实盘预检读取该解析器
            target._market_rules_resolver = market_rule_resolver
            target._market_rules_config = market_rules

    def _inject_context_into_strategies(self, strategy_targets: List[Strategy]) -> None:
        """把调用方传入的 context 注入各策略, 并再次写回运行信息与下单前检查."""
        if self.context:
            for target in strategy_targets:
                if hasattr(target, "_context"):
                    continue
                reject_context_keys_shadowing_internals(target, self.context)
                for key, value in self.context.items():
                    setattr(target, key, value)
            # context 注入之后再写一次运行信息: 无论 context 里放了什么键, 策略
            # 读到的都是调用方传入的那一份。
            for target in strategy_targets:
                ensure_run_info_untampered(target)
                target._framework_run_info = getattr(self, "_run_info", EMPTY_RUN_INFO)
                # 同理再写一次下单前检查: context 里的键换不掉、关不掉它
                target._framework_pre_trade_checks = getattr(
                    self, "_pre_trade_checks", ()
                )

    def _register_engine_strategy_slots(
        self,
        configured_slot_ids: List[str],
        strategy_instance: Strategy,
        slot_strategy_instances: Dict[str, Strategy],
        effective_strategy_id: str,
    ) -> None:
        """向引擎注册槽位表与默认策略, 并下发策略级风控限额."""
        cast(Any, self.engine).set_strategy_slots(configured_slot_ids)
        cast(Any, self.engine).set_default_strategy_id(effective_strategy_id)
        for slot_index, slot_id in enumerate(configured_slot_ids):
            assigned = (
                strategy_instance
                if slot_id == effective_strategy_id
                else slot_strategy_instances[slot_id]
            )
            cast(Any, self.engine).set_strategy_for_slot(slot_index, assigned)
        self._apply_strategy_risk_controls(configured_slot_ids)

    def _apply_runtime_config(self, targets: list[Strategy]) -> None:
        """把入口传入的 ``strategy_runtime_config`` 下发到主策略与各槽位策略.

        与回测的 ``run_backtest`` 对称(``backtest/engine.py`` 里同一个
        ``apply_strategy_runtime_config``), 冲突检测与告警去重因此两侧一致。
        入口没传就整个跳过 —— 策略自设的 ``self.runtime_config`` 保持不动。

        **必须早于任何 ``on_start``**: ``runtime_config`` 的 ``error_mode`` /
        ``re_raise_on_error`` 决定 ``on_start`` 自身出错时的行为, 而策略的指标
        声明(``self.I``)正在 ``on_start`` 里。主策略的 ``on_start`` 由 Rust 在
        ``engine.run()`` 内触发, 槽位策略的由 ``_dispatch_slot_strategy_start``
        触发, 本方法在两者之前调用。

        :param targets: 主策略与各槽位策略实例
        """
        if self.strategy_runtime_config is None:
            return
        for target in targets:
            if not isinstance(target, Strategy):
                continue
            apply_strategy_runtime_config(
                target,
                self.strategy_runtime_config,
                self.runtime_config_override,
                logger,
            )

    def _inject_data_freq(self, targets: list[Strategy], bundle: Any) -> None:
        """把行情网关声明的数据周期注入 ``self.freq``(只读属性).

        周期从 ``GatewayBundle.metadata['freq']`` 取, 由各 broker 的 builder 回填
        (klinedata 把自己的 ``period="M1"`` 转成回测侧口径 ``"1min"``)。表示统一用
        回测侧写法, 策略代码因此无需按 broker 写兼容分支 —— 这是把转换放在网关侧
        而非策略侧的理由。

        **没有声明就保持 ``None``**: CTP 等只有逐笔源的网关、trader-only broker
        (无行情通道)都属于这种情形。此处刻意不做任何推断或兜底默认值——错误的
        周期比未知的周期更危险(按周期折年化会静默错一个数量级)。

        :param targets: 主策略与各槽位策略实例
        :param bundle: 已构建的 ``GatewayBundle``
        """
        metadata = getattr(bundle, "metadata", None)
        freq = None
        if metadata:
            raw = metadata.get("freq")
            if raw is not None:
                freq = str(raw).strip() or None
        for target in targets:
            setattr(target, "_framework_freq", freq)
        if freq is None:
            logger.debug(
                "行情网关未声明数据周期: self.freq 为 None",
                extra=self._runner_log_extra(phase="gateway"),
            )
        else:
            logger.info(
                "数据周期: self.freq = %r",
                freq,
                extra=self._runner_log_extra(phase="gateway"),
            )
        engine = getattr(self, "engine", None)
        if engine is None:
            # 装配顺序保护: 窗口订阅必须在 engine.run() 之前下发到引擎; 若 runner 尚未
            # 建引擎(如仅注入 freq 的单元测试路径), 无订阅时静默跳过, 有订阅则报错
            # 而非静默丢掉用户的 subscribe_bars。
            if any(getattr(t, "_window_subscriptions", None) for t in targets):
                raise RuntimeError(
                    "LiveRunner 尚未创建 engine, 无法下发 subscribe_bars 订阅: "
                    "_inject_data_freq 必须在引擎构建之后调用"
                )
            return
        configure_engine_window_subscriptions(engine, targets, freq, logger)

    def _inject_dual_stream(self, targets: list[Strategy], bundle: Any) -> None:
        """把行情网关声明的 tick/bar 双流注入策略(``_framework_dual_stream``).

        取 ``GatewayBundle.metadata['dual_stream']``: ``True`` 表示全部标的都同时
        推 tick 与基础 bar, 标的集合表示只有这些标的。双流标的上未开 intrabar 的
        基础周期指标只由 bar 推进; 不注入则 tick 与 bar 各推进一次, 值静默算错。

        **没有声明按"无双流"处理**(tick 照旧推进基础指标), 与升级前行为一致——
        第三方网关若推双流, 需在 builder 的 metadata 里声明。

        :param targets: 主策略与各槽位策略实例
        :param bundle: 已构建的 ``GatewayBundle``
        """
        metadata = getattr(bundle, "metadata", None) or {}
        dual_stream = normalize_dual_stream_declaration(metadata.get("dual_stream"))
        tick_bar_resolver = getattr(self, "_tick_bar_resolver", None)
        # 供日历修正回调(_on_calendar_overrides)同步更新各策略的解析器。
        self._session_clamp_targets = list(targets)
        for target in targets:
            setattr(target, "_framework_dual_stream", dual_stream)
            setattr(target, "_framework_tick_bar_resolver", tick_bar_resolver)
            # 实例若先跑过 simulate_ticks 回测, 标记须复位: 实盘的 tick 都是真实的。
            setattr(target, "_framework_simulated_ticks", False)
        if dual_stream:
            logger.info(
                "tick/bar 双流(%s): 基础周期指标只由 bar 推进",
                "全部标的" if dual_stream is True else ", ".join(sorted(dual_stream)),
                extra=self._runner_log_extra(phase="gateway"),
            )

    def _install_subscription_forwarder(self, targets: list[Strategy]) -> None:
        """给各策略装上 subscribe() → 行情网关的运行期转发器.

        没有行情网关时(如 ``broker='middleware'`` 的 ``market_gateway=None``)不装,
        ``Strategy.subscribe()`` 便退回告警——那类 broker 确实无处可下发。

        下发的是 ``instruments ∪ 全部 slot 的 _subscriptions`` 的**并集**:
        网关的 ``subscribe()`` 是整集替换语义, 只发增量会静默退订其余标的。
        """
        market_gateway = getattr(self, "_market_gateway", None)
        if market_gateway is None:
            return
        subscribe = getattr(market_gateway, "subscribe", None)
        if not callable(subscribe):
            return

        def _forward() -> None:
            symbols: list[str] = []
            for instrument in getattr(self, "instruments", None) or []:
                symbol = str(getattr(instrument, "symbol", "") or "").strip()
                if symbol and symbol not in symbols:
                    symbols.append(symbol)
            for target in targets:
                for symbol in getattr(target, "_subscriptions", None) or []:
                    symbol = str(symbol).strip()
                    if symbol and symbol not in symbols:
                        symbols.append(symbol)
            if not symbols:
                return
            try:
                subscribe(symbols)
            except Exception:  # noqa: BLE001 订阅失败不该打断策略回调
                logger.exception(
                    "forwarding subscribe(%s) to %s market gateway failed",
                    symbols,
                    self.broker,
                    extra=self._runner_log_extra(phase="gateway"),
                )

        for target in targets:
            setattr(target, "_live_subscription_forwarder", _forward)

    def _attach_indicator_stream(self, targets: list[Strategy]) -> None:
        """Attach an indicator sink to strategies and flush snapshots per cycle.

        Mirrors the backtest indicator recorder attachment. Uses the injected
        ``indicator_recorder`` when provided, else a non-accumulating
        :class:`StreamingIndicatorSink` when ``on_event`` is set. When neither is
        configured, live runs record no indicators (unchanged legacy behavior).
        """
        # 先统一复位用户消息与指标出口, 再决定是否重装: 同一个策略实例可以被再次
        # 交给 run_live, 本次没有流消费者时若不清掉上一次会话装上的 emitter /
        # recorder, notify 与 record_indicator 会继续发进旧会话的回调(在 live_server
        # 里表现为消息挂到旧 run 下, 或写已关闭的队列时抛错——emitter 的异常是往外
        # 冒的)。没有出口就是静默 no-op, 所以清理必须早于下面的提前返回。
        for target in targets:
            setattr(target, "_notify_emitter", None)
            setattr(target, "_indicator_recorder", None)
        recorder: IndicatorSink | None = self._indicator_recorder_override
        if recorder is None and self._stream_on_event is not None:
            recorder = StreamingIndicatorSink(
                self._stream_on_event,
                run_id=str(self.strategy_id),
            )
        if recorder is None:
            return
        # 用户消息出口: 录制器自带 emit_user_event 就用它的 (可选能力, 与
        # declare/record_drawing 一样按 getattr 探测); 否则用独立 sink, 它自带
        # 一个 seq 计数器, 不与上面的 recorder 共享。
        emit_user_event = getattr(recorder, "emit_user_event", None)
        user_emitter: Optional[NotifyEmitter] = (
            emit_user_event if callable(emit_user_event) else None
        )
        if user_emitter is None and self._stream_on_event is not None:
            user_emitter = UserMessageStreamSink(
                self._stream_on_event, run_id=str(self.strategy_id)
            ).emit
        for target in targets:
            setattr(target, "_indicator_recorder", recorder)
            setattr(target, "_notify_emitter", user_emitter)
        # 补登挂载前(__init__ 里)的 plot=True 声明; owner 已由
        # _configure_strategy_slots 在本步之前设好。
        for target in targets:
            declare_plotted_indicators(target, recorder)
        flush = getattr(recorder, "flush_stream_snapshot", None)
        if not callable(flush):
            return
        for target in targets:
            self._wrap_callback_with_flush(target, "on_bar", flush)
            if hasattr(target, "on_tick"):
                self._wrap_callback_with_flush(target, "on_tick", flush)

    def _wrap_callback_with_flush(
        self, strategy: Strategy, method_name: str, flush: Callable[[], None]
    ) -> None:
        """Wrap a strategy callback so the indicator snapshot flushes after it."""
        original = getattr(strategy, method_name, None)
        if not callable(original):
            return

        def wrapped(event: Any, _original: Any = original) -> None:
            _original(event)
            flush()

        self._wrap_callback(strategy, method_name, wrapped)

    def _normalize_strategy_float_map(
        self, values: Optional[Dict[str, float]]
    ) -> Dict[str, float]:
        return normalize_strategy_float_map(values)

    def _normalize_strategy_int_map(
        self, values: Optional[Dict[str, int]]
    ) -> Dict[str, int]:
        return normalize_strategy_int_map(values)

    def _normalize_strategy_bool_map(
        self, values: Optional[Dict[str, bool]]
    ) -> Dict[str, bool]:
        return normalize_strategy_bool_map(values)

    def _validate_strategy_map_keys(
        self, values: Dict[str, Any], configured_slot_ids: List[str], field_name: str
    ) -> None:
        validate_strategy_map_keys(values, configured_slot_ids, field_name)

    def _validate_strategy_risk_control_keys(
        self,
        configured_slot_ids: List[str],
        controls: Dict[str, Dict[Any, Any]],
    ) -> None:
        """校验各策略级风控映射表的键都是已配置的槽位 id."""
        for name, mapping in controls.items():
            self._validate_strategy_map_keys(mapping, configured_slot_ids, name)

    def _apply_strategy_risk_controls(self, configured_slot_ids: List[str]) -> None:
        strategy_max_order_value = cast(
            Dict[str, float], getattr(self, "strategy_max_order_value", {})
        )
        strategy_max_order_size = cast(
            Dict[str, float], getattr(self, "strategy_max_order_size", {})
        )
        strategy_max_position_size = cast(
            Dict[str, float], getattr(self, "strategy_max_position_size", {})
        )
        strategy_max_daily_loss = cast(
            Dict[str, float], getattr(self, "strategy_max_daily_loss", {})
        )
        strategy_max_drawdown = cast(
            Dict[str, float], getattr(self, "strategy_max_drawdown", {})
        )
        strategy_reduce_only_after_risk = cast(
            Dict[str, bool], getattr(self, "strategy_reduce_only_after_risk", {})
        )
        strategy_risk_cooldown_bars = cast(
            Dict[str, int], getattr(self, "strategy_risk_cooldown_bars", {})
        )
        strategy_priority = cast(Dict[str, int], getattr(self, "strategy_priority", {}))
        strategy_risk_budget = cast(
            Dict[str, float], getattr(self, "strategy_risk_budget", {})
        )
        portfolio_risk_budget = cast(
            Optional[float], getattr(self, "portfolio_risk_budget", None)
        )
        risk_budget_mode = str(getattr(self, "risk_budget_mode", "order_notional"))
        risk_budget_reset_daily = bool(getattr(self, "risk_budget_reset_daily", False))

        self._validate_strategy_risk_control_keys(
            configured_slot_ids,
            {
                "strategy_max_order_value": strategy_max_order_value,
                "strategy_max_order_size": strategy_max_order_size,
                "strategy_max_position_size": strategy_max_position_size,
                "strategy_max_daily_loss": strategy_max_daily_loss,
                "strategy_max_drawdown": strategy_max_drawdown,
                "strategy_reduce_only_after_risk": strategy_reduce_only_after_risk,
                "strategy_risk_cooldown_bars": strategy_risk_cooldown_bars,
                "strategy_priority": strategy_priority,
                "strategy_risk_budget": strategy_risk_budget,
            },
        )

        if strategy_max_order_value:
            cast(Any, self.engine).set_strategy_max_order_value_limits(
                strategy_max_order_value
            )
        if strategy_max_order_size:
            cast(Any, self.engine).set_strategy_max_order_size_limits(
                strategy_max_order_size
            )
        if strategy_max_position_size:
            cast(Any, self.engine).set_strategy_max_position_size_limits(
                strategy_max_position_size
            )
        if strategy_max_daily_loss:
            cast(Any, self.engine).set_strategy_max_daily_loss_limits(
                strategy_max_daily_loss
            )
        if strategy_max_drawdown:
            cast(Any, self.engine).set_strategy_max_drawdown_limits(
                strategy_max_drawdown
            )
        if strategy_reduce_only_after_risk:
            cast(Any, self.engine).set_strategy_reduce_only_after_risk(
                strategy_reduce_only_after_risk
            )
        if strategy_risk_cooldown_bars:
            cast(Any, self.engine).set_strategy_risk_cooldown_bars(
                strategy_risk_cooldown_bars
            )
        if strategy_priority:
            cast(Any, self.engine).set_strategy_priorities(strategy_priority)
        if strategy_risk_budget:
            cast(Any, self.engine).set_strategy_risk_budget_limits(strategy_risk_budget)
        cast(Any, self.engine).set_portfolio_risk_budget_limit(portfolio_risk_budget)
        if risk_budget_mode not in {"order_notional", "trade_notional"}:
            raise ValueError(
                "risk_budget_mode must be 'order_notional' or 'trade_notional'"
            )
        cast(Any, self.engine).set_risk_budget_mode(risk_budget_mode)
        cast(Any, self.engine).set_risk_budget_reset_daily(risk_budget_reset_daily)
