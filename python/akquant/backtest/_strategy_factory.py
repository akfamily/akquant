"""回测策略实例构建（策略类 / 策略实例 / 函数式策略）.

从 :mod:`akquant.backtest.engine` 抽出的策略工厂：按 ``strategy`` 输入形态构造
``Strategy`` 实例，并把函数式回调包装成 ``FunctionalStrategy``。``engine`` 继续
以原名导出 ``_build_strategy_instance`` 与 ``FunctionalStrategy``，外部导入与
行为不变。
"""

from typing import Any, Callable, Dict, Mapping, Optional, Type, Union, cast

from pydantic import ValidationError

from ..akquant import Bar
from ..params import unknown_param_message
from ..strategy import Strategy, instantiate_strategy
from ..strategy_run_info import (
    EMPTY_RUN_INFO,
    freeze_run_info,
    reject_context_keys_shadowing_internals,
    reject_framework_context_keys,
)
from ._strategy_args import (
    _misplaced_kwarg_hint,
    _reject_unusable_kwargs,
    _split_strategy_kwargs,
    _strategy_own_init_arg_names,
    _strategy_param_field_names,
)


def _build_strategy_instance(
    strategy: Union[Type[Strategy], Strategy, Callable[[Any, Bar], None], None],
    strategy_kwargs: Dict[str, Any],
    strict_strategy_params: bool,
    logger: Any,
    initialize: Optional[Callable[[Any], None]],
    on_start: Optional[Callable[[Any], None]],
    on_resume: Optional[Callable[[Any], None]],
    on_train_signal: Optional[Callable[[Any], None]],
    on_stop: Optional[Callable[[Any], None]],
    on_tick: Optional[Callable[[Any, Any], None]],
    on_order: Optional[Callable[[Any, Any], None]],
    on_trade: Optional[Callable[[Any, Any], None]],
    on_reject: Optional[Callable[[Any, Any], None]],
    on_before_trading: Optional[Callable[[Any, Any, int], None]],
    on_after_trading: Optional[Callable[[Any, Any, int], None]],
    on_cross_section: Optional[Callable[[Any, Any, int], None]],
    on_portfolio_update: Optional[Callable[[Any, Dict[str, Any]], None]],
    on_error: Optional[Callable[[Any, Exception, str, Any], None]],
    on_expiry: Optional[Callable[[Any, Dict[str, Any]], None]],
    on_pre_open: Optional[Callable[[Any, Dict[str, Any]], None]],
    on_timer: Optional[Callable[[Any, str], None]],
    context: Optional[Dict[str, Any]],
    on_bars: Optional[Callable[[Any, Any], None]] = None,
    run_info: Mapping[str, Any] = EMPTY_RUN_INFO,
) -> Strategy:
    if isinstance(strategy, type) and issubclass(strategy, Strategy):
        accepted_kwargs, unknown_keys = _split_strategy_kwargs(
            strategy, strategy_kwargs
        )
        if unknown_keys:
            message = unknown_param_message(
                unknown_keys=unknown_keys,
                declared_fields=sorted(_strategy_param_field_names(strategy)),
                strategy_label=f"{strategy.__module__}.{strategy.__name__}",
                init_signature_names=_strategy_own_init_arg_names(strategy),
            ) + _misplaced_kwarg_hint(unknown_keys)
            if strict_strategy_params:
                raise TypeError(message)
            logger.warning("%s (已忽略这些参数, 策略将使用字段默认值)", message)
        try:
            return instantiate_strategy(strategy, accepted_kwargs)
        except (TypeError, ValidationError) as e:
            if strict_strategy_params:
                raise TypeError(
                    "Failed to instantiate strategy with provided parameters: "
                    f"{e}. Strategy={strategy.__module__}.{strategy.__name__}"
                ) from e
            logger.warning(
                f"Failed to instantiate strategy with provided parameters: {e}. "
                "Falling back to default constructor (no arguments)."
            )
            return cast(Strategy, strategy())
    if isinstance(strategy, Strategy):
        _reject_unusable_kwargs(
            strategy, strategy_kwargs, strict_strategy_params, logger
        )
        return strategy
    if callable(strategy):
        _reject_unusable_kwargs(
            strategy, strategy_kwargs, strict_strategy_params, logger
        )
        return FunctionalStrategy(
            initialize,
            cast(Callable[[Any, Bar], None], strategy),
            on_start=on_start,
            on_resume=on_resume,
            on_train_signal=on_train_signal,
            on_stop=on_stop,
            on_tick=on_tick,
            on_order=on_order,
            on_trade=on_trade,
            on_reject=on_reject,
            on_before_trading=on_before_trading,
            on_after_trading=on_after_trading,
            on_cross_section=on_cross_section,
            on_portfolio_update=on_portfolio_update,
            on_error=on_error,
            on_expiry=on_expiry,
            on_pre_open=on_pre_open,
            on_timer=on_timer,
            context=context,
            on_bars=on_bars,
            run_info=run_info,
        )
    if strategy is None:
        raise ValueError("Strategy must be provided.")
    raise ValueError("Invalid strategy type")


class FunctionalStrategy(Strategy):
    """内部策略包装器，用于支持函数式 API (Zipline 风格)."""

    # 本类在类体里无条件定义了全部回调转发方法，未提供对应函数时方法体是空转。
    # 该标记让 _strategy_overrides_callback 改按"用户是否真的提供了回调"判定，
    # 否则"回调未重写就跳过"的快路径会整体失效（详见 strategy_framework_hooks）。
    _is_functional_wrapper = True

    def __init__(
        self,
        initialize: Optional[Callable[[Any], None]],
        on_bar: Optional[Callable[[Any, Bar], None]],
        on_start: Optional[Callable[[Any], None]] = None,
        on_resume: Optional[Callable[[Any], None]] = None,
        on_train_signal: Optional[Callable[[Any], None]] = None,
        on_stop: Optional[Callable[[Any], None]] = None,
        on_tick: Optional[Callable[[Any, Any], None]] = None,
        on_order: Optional[Callable[[Any, Any], None]] = None,
        on_trade: Optional[Callable[[Any, Any], None]] = None,
        on_reject: Optional[Callable[[Any, Any], None]] = None,
        on_before_trading: Optional[Callable[[Any, Any, int], None]] = None,
        on_after_trading: Optional[Callable[[Any, Any, int], None]] = None,
        on_cross_section: Optional[Callable[[Any, Any, int], None]] = None,
        on_portfolio_update: Optional[Callable[[Any, Dict[str, Any]], None]] = None,
        on_error: Optional[Callable[[Any, Exception, str, Any], None]] = None,
        on_expiry: Optional[Callable[[Any, Dict[str, Any]], None]] = None,
        on_pre_open: Optional[Callable[[Any, Dict[str, Any]], None]] = None,
        on_timer: Optional[Callable[[Any, str], None]] = None,
        context: Optional[Dict[str, Any]] = None,
        on_bars: Optional[Callable[[Any, Any], None]] = None,
        run_info: Optional[Mapping[str, Any]] = None,
        _is_live: bool = False,
    ):
        """Initialize the FunctionalStrategy."""
        super().__init__()
        reject_framework_context_keys(context)
        reject_context_keys_shadowing_internals(self, context)
        self._context = context or {}
        # 将 context 注入到 self 中，模拟 Zipline 的 context 对象
        # 用户可以通过 self.xxx 访问 context 属性。
        # 注入放在最前: 之后才写钩子引用与运行信息, context 里出现同名键(如
        # _on_start_func)也换不掉、关不掉它们。
        for k, v in self._context.items():
            setattr(self, k, v)
        # 再写一次: context 里的 _context 键不能顶掉它
        self._context = context or {}
        # 函数式策略的 initialize 相当于策略类的 on_start 之前的准备: 在它之前写入,
        # 让 initialize(ctx) 里也能读 ctx.run_info(运行入口开跑前还会再写一次同值)。
        self._framework_run_info = freeze_run_info(run_info)
        # 同理: 实盘入口构造时传 True, initialize(ctx) 里读到的 ctx.is_live 才对
        self._framework_is_live = bool(_is_live)
        self._initialize = initialize
        self._on_bar_func = on_bar
        self._on_start_func = on_start
        self._on_resume_func = on_resume
        self._on_train_signal_func = on_train_signal
        self._on_stop_func = on_stop
        self._on_tick_func = on_tick
        self._on_order_func = on_order
        self._on_trade_func = on_trade
        self._on_reject_func = on_reject
        self._on_before_trading_func = on_before_trading
        self._on_after_trading_func = on_after_trading
        self._on_cross_section_func = on_cross_section
        self._on_portfolio_update_func = on_portfolio_update
        self._on_error_func = on_error
        self._on_expiry_func = on_expiry
        self._on_pre_open_func = on_pre_open
        self._on_timer_func = on_timer
        self._on_bars_func = on_bars

        # 调用初始化函数
        if self._initialize is not None:
            self._initialize(self)

    def on_bar(self, bar: Bar) -> None:
        """Delegate on_bar event to the user-provided function."""
        if self._on_bar_func is not None:
            self._on_bar_func(self, bar)

    def on_start(self) -> None:
        """Delegate on_start event to the user-provided function."""
        if self._on_start_func is not None:
            self._on_start_func(self)

    def on_resume(self) -> None:
        """Delegate on_resume event to the user-provided function."""
        if self._on_resume_func is not None:
            self._on_resume_func(self)

    def on_train_signal(self, context: Any) -> None:
        """Delegate on_train_signal event to the user-provided function."""
        if self._on_train_signal_func is not None:
            self._on_train_signal_func(self)

    def on_stop(self) -> None:
        """Delegate on_stop event to the user-provided function."""
        if self._on_stop_func is not None:
            self._on_stop_func(self)

    def on_tick(self, tick: Any) -> None:
        """Delegate on_tick event to the user-provided function."""
        if self._on_tick_func is not None:
            self._on_tick_func(self, tick)

    def on_order(self, order: Any) -> None:
        """Delegate on_order event to the user-provided function."""
        if self._on_order_func is not None:
            self._on_order_func(self, order)

    def on_trade(self, trade: Any) -> None:
        """Delegate on_trade event to the user-provided function."""
        if self._on_trade_func is not None:
            self._on_trade_func(self, trade)

    def on_reject(self, order: Any) -> None:
        """Delegate on_reject event to the user-provided function."""
        if self._on_reject_func is not None:
            self._on_reject_func(self, order)

    def on_before_trading(self, trading_date: Any, timestamp: int) -> None:
        """Delegate on_before_trading event to the user-provided function."""
        if self._on_before_trading_func is not None:
            self._on_before_trading_func(self, trading_date, timestamp)

    def on_after_trading(self, trading_date: Any, timestamp: int) -> None:
        """Delegate on_after_trading event to the user-provided function."""
        if self._on_after_trading_func is not None:
            self._on_after_trading_func(self, trading_date, timestamp)

    def on_bars(self, batch: Any) -> None:
        """Delegate on_bars to the user-provided function."""
        if self._on_bars_func is not None:
            self._on_bars_func(self, batch)

    def on_cross_section(self, trading_date: Any, timestamp: int) -> None:
        """Delegate on_cross_section to the user-provided function."""
        if self._on_cross_section_func is not None:
            self._on_cross_section_func(self, trading_date, timestamp)

    def on_portfolio_update(self, snapshot: Dict[str, Any]) -> None:
        """Delegate on_portfolio_update event to the user-provided function."""
        if self._on_portfolio_update_func is not None:
            self._on_portfolio_update_func(self, snapshot)

    def on_error(self, error: Exception, source: str, payload: Any = None) -> None:
        """Delegate on_error event to the user-provided function."""
        if self._on_error_func is not None:
            self._on_error_func(self, error, source, payload)

    def on_expiry(self, event: Dict[str, Any]) -> None:
        """Delegate on_expiry event to the user-provided function."""
        if self._on_expiry_func is not None:
            self._on_expiry_func(self, event)

    def on_pre_open(self, event: Dict[str, Any]) -> None:
        """Delegate on_pre_open event to the user-provided function."""
        if self._on_pre_open_func is not None:
            self._on_pre_open_func(self, event)

    def on_timer(self, payload: str) -> None:
        """Delegate on_timer event to the user-provided function."""
        if self._on_timer_func is not None:
            self._on_timer_func(self, payload)
