import datetime as dt
import inspect
import logging
import sys
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Deque,
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Tuple,
    Type,
    Union,
    cast,
)

import numpy as np
import pandas as pd
from pydantic import create_model

from .akquant import (
    Bar,
    StrategyContext,
    Tick,
    TimeInForce,
)
from .bar_batch import flush_at_replay_end as _flush_bars_at_replay_end
from .indicator_declaration import (
    IndicatorDeclaration,
)
from .indicator_recording import IndicatorRecorder
from .params import ParamModel, ParamSpec, legacy_init_warning_message
from .sizer import Sizer
from .state_store import STATE_SESSION_ATTR
from .strategy_account import _AccountQueryMixin
from .strategy_events import (
    _close_forming_drawings,
)
from .strategy_events import (
    flush_pending_order_events as _flush_pending_order_events_impl,
)
from .strategy_events import (
    on_bar_event as _on_bar_event_impl,
)
from .strategy_events import (
    on_foreign_timer_event as _on_foreign_timer_event_impl,
)
from .strategy_events import (
    on_forming_bar_event as _on_forming_bar_event_impl,
)
from .strategy_events import (
    on_tick_event as _on_tick_event_impl,
)
from .strategy_events import (
    on_timer_event as _on_timer_event_impl,
)
from .strategy_framework_hooks import (
    call_user_callback as _call_user_callback_impl,
)
from .strategy_framework_hooks import (
    ensure_framework_state as _ensure_framework_state_impl,
)
from .strategy_history_api import _HistoryMixin
from .strategy_indicator_api import _IndicatorMixin
from .strategy_indicators import _TICK_SOURCE_ATTR as _TICK_SOURCE_ATTR
from .strategy_indicators import (
    _TICK_UNSUPPORTED_INPUT_MODES as _TICK_UNSUPPORTED_INPUT_MODES,
)
from .strategy_indicators import _live_subscribe_logger as _live_subscribe_logger
from .strategy_logging import log as _log_impl
from .strategy_ml import auto_configure_model as _auto_configure_model_impl
from .strategy_ml import current_validation_window as _current_validation_window_impl
from .strategy_ml import is_model_ready as _is_model_ready_impl
from .strategy_ml import on_train_signal as _on_train_signal_impl
from .strategy_notify import notify as _notify_impl
from .strategy_order_events import (
    check_order_events as _check_order_events_impl,
)
from .strategy_order_events import (
    flush_terminal_expiry_events as _flush_terminal_expiry_events_impl,
)
from .strategy_order_ops import _OrderOpsMixin
from .strategy_position import Position
from .strategy_position_ops import _PositionOpsMixin
from .strategy_preload import replay_preload_history
from .strategy_properties import _RuntimePropsMixin
from .strategy_recording import (
    record_indicator as _record_indicator_impl,
)
from .strategy_recording import (
    record_indicator_point as _record_indicator_point_impl,
)
from .strategy_recording import (
    resolve_record_timestamp as _resolve_record_timestamp_impl,
)
from .strategy_recording import sink_accepts as _sink_accepts_impl
from .strategy_run_info import EMPTY_RUN_INFO
from .strategy_runtime_config import (
    REMOVED_PRECISE_BOUNDARY_FIELD,
    StrategyRuntimeConfig,
    removed_precise_boundary_message,
)
from .strategy_schedule import _ScheduleMixin
from .strategy_state import new_strategy_instance as _new_strategy_instance
from .strategy_state import strategy_getstate as _strategy_getstate
from .strategy_state import strategy_setstate as _strategy_setstate
from .strategy_trading_api import (
    resolve_symbol as _resolve_symbol_impl,
)
from .strategy_window import WindowSubscription
from .strategy_window import current_window_impl as _current_window_impl
from .strategy_window import on_window_bar_event as _on_window_bar_event_impl
from .strategy_window import subscribe_bars_impl as _subscribe_bars_impl

if TYPE_CHECKING:
    from .bar_batch import BarBatch
    from .ml.model import QuantModel
    from .precomputed import PrecomputedIndicator


class StrategyConfigurationError(ValueError):
    """策略配置在会话结束时被判定为无效, 须让调用方看到.

    继承 ``ValueError`` 以保持向后兼容: 既有代码若 ``except ValueError`` 仍能接住。

    **为什么需要一个专用类型**: 这类校验从 ``_on_stop_internal`` 抛出, 而 engine 的
    ``_on_stop_internal()`` 调用点刻意用 ``except Exception: logger.error(...)`` 容忍
    **用户** ``on_stop`` 里的 bug——不让一个收尾期的用户错误毁掉整个回测结果。那份宽容
    要保留, 但框架自己的配置校验必须穿透, 否则静默失效: 用户拿到全 0 的指标却毫不知情。
    engine 的 handler 因此只重抛本类型。
    """


InstrumentStaticValue = Union[str, int, float, bool]
InstrumentAssetTypeName = Literal["STOCK", "FUTURES", "FUND", "OPTION"]
InstrumentOptionTypeName = Literal["CALL", "PUT"]
InstrumentOptionMarginModelName = Literal[
    "RATIO",
    "CHINA_SINGLE_LEG",
    "US_BROKER_SINGLE_LEG",
    "US_BROKER_SINGLE_LEG_VOL_ADJUSTED",
]
InstrumentSettlementMode = Literal[
    "CASH", "SETTLEMENT_PRICE", "FORCE_CLOSE", "PHYSICAL"
]


@dataclass(frozen=True)
class InstrumentSnapshot:
    """策略侧可访问的标的静态属性快照."""

    symbol: str
    asset_type: InstrumentAssetTypeName
    multiplier: float
    margin_ratio: float
    tick_size: float
    lot_size: float
    min_quantity: Optional[float] = None
    quantity_step: Optional[float] = None
    sellable_after_days: int = 0
    option_margin_model: Optional[InstrumentOptionMarginModelName] = None
    option_type: Optional[InstrumentOptionTypeName] = None
    strike_price: Optional[float] = None
    expiry_date: Optional[int] = None
    underlying_symbol: Optional[str] = None
    implied_volatility: Optional[float] = None
    reference_volatility: Optional[float] = None
    settlement_type: Optional[InstrumentSettlementMode] = None
    settlement_price: Optional[float] = None
    static_attrs: Dict[str, InstrumentStaticValue] = field(default_factory=dict)
    sell_odd_lot_exempt: bool = True


def _finalize_param_model(model_cls: type, *, module_name: str, name: str) -> type:
    """
    为动态生成的参数模型类修正 __module__/__qualname__ 并注册到目标模块.

    pydantic ``create_model`` 生成的类默认不是模块的可寻址属性，
    直接 pickle 其实例会因找不到类而失败；注册后可正常按模块+名称定位。

    :param model_cls: 待修正的动态模型类
    :param module_name: 目标模块名（通常取自拥有该模型的 Strategy 子类 ``__module__``）
    :param name: 注册到目标模块的属性名
    :return: 修正后的模型类
    """
    model_cls.__module__ = module_name
    model_cls.__qualname__ = name
    target_module = sys.modules.get(module_name)
    if target_module is not None:
        setattr(target_module, name, model_cls)
    return model_cls


def _legacy_init_arg_names(func: Any) -> List[str]:
    """取出 __init__ 中除 self/*args/**kwargs 外的命名参数名.

    :param func: 待检查的 ``__init__`` 函数对象
    :return: 命名参数名列表; 签名不可读时返回空列表
    """
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return []
    names: List[str] = []
    for name, parameter in signature.parameters.items():
        if name == "self":
            continue
        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        names.append(name)
    return names


def _validate_script_label(field: str, value: Any, cls_name: str) -> Optional[str]:
    """校验类定义行的 title/id: 省略为 None, 给了就必须是非空字符串."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{cls_name}: {field}= 必须是字符串, 收到 {value!r}")
    text = value.strip()
    if not text:
        raise ValueError(f"{cls_name}: {field}= 不能为空")
    return text


class Strategy(
    _AccountQueryMixin,
    _HistoryMixin,
    _IndicatorMixin,
    _OrderOpsMixin,
    _PositionOpsMixin,
    _RuntimePropsMixin,
    _ScheduleMixin,
):
    """
    策略基类 (Base Strategy Class).

    采用事件驱动设计

    :ivar bars_deadline_seconds: 实盘 ``on_bars`` 的截止时间(秒): 时间片时刻之后最多
        等这么久, 未到齐也派发; 回测不使用
    :ivar state_variables: 实盘要保存的策略属性名, 配合 ``run_live(state_store=...)``:
        每批成交回调之后与会话结束时保存, 下一次会话在 ``on_start`` 之后恢复。取值须能
        无损写入 JSON(数、字符串、布尔、None、列表、字符串键的字典); 回测里不起作用
    """

    ctx: Optional[StrategyContext]
    execution_mode: Optional[Any]
    execution: Any
    sizer: Sizer
    current_bar: Optional[Bar]
    current_tick: Optional[Tick]
    _history_depth: int
    # Rust maintains HistoryBuffer for indicator calculation.
    # Python side accesses it via self.ctx.history() (efficient copy).
    # No duplicate storage in Python.
    _precomputed_indicators: List["PrecomputedIndicator"]
    _incremental_indicators: Dict[str, IndicatorDeclaration]
    _subscriptions: List[str]
    _live_market_data_owner: bool
    _warned_live_subscriptions: set[str]
    _last_prices: Dict[str, float]
    _rolling_train_window: int
    _rolling_step: int
    # 全局 bar 事件计数(不分 symbol), 供 ML 滚动训练节奏使用(见 strategy_ml.py)。
    # warmup 门槛请用 per-symbol 的 _symbol_bar_counts, 不要复用这个字段。
    _bar_count: int
    # 无 validation_config 时滚动训练用的阈值状态: 上次触发训练时的
    # _bar_count(见 strategy_ml.py::should_trigger_training/
    # consume_training_trigger)。
    _last_train_bar_count: int
    # 回测且用户显式传了 symbols 时, 由 engine.py 设为 symbols 集合; subscribe()
    # 据此校验。None 表示不校验(未显式传 symbols, 或实盘)。
    _symbol_whitelist: Optional[set[str]]
    # 运行前(engine.py)已经就"symbols 里零数据的标的"告警过的集合, 供
    # `_check_symbol_data_coverage` 去重——同一标的不应该运行前报一次、会话末
    # 又报一次。见该方法文档字符串。
    _symbol_data_warned: set[str]
    _model_configured: bool
    model: Optional["QuantModel"]
    _ml_validation_lifecycle: bool
    _ml_model_template: Optional["QuantModel"]
    _ml_active_model: Optional["QuantModel"]
    _ml_pending_model: Optional["QuantModel"]
    _ml_pending_activation_bar: Optional[int]
    _ml_active_window_index: int
    _ml_active_window_start_bar: Optional[int]
    _ml_active_window_end_bar: Optional[int]
    _ml_pending_window_index: int
    _ml_pending_window_start_bar: Optional[int]
    _ml_pending_window_end_bar: Optional[int]
    _pending_canceled_order_ids: set[str]
    _pending_canceled_order_id_queue: Deque[str]
    _is_restored: bool
    _start_initialized: bool
    _order_group_lock: Any
    timezone: str = "Asia/Shanghai"
    #: 每个 (标的, 绘图类型) 最多保留的存活对象数，超出淘汰最早创建的
    #: （同 Pine max_labels_count）
    max_drawings_per_kind: int = 500
    warmup_period: int = 0
    #: 实盘 ``on_bars`` 的截止时间（秒）：时间片时刻之后最多等这么久，未到齐也派发。
    #: 须大于行情源自身的补发窗口；回测不使用（按时间片边界派发）。
    bars_deadline_seconds: float = 5.0
    #: 实盘要保存的策略属性名, 配合 ``run_live(state_store=...)``: 每批成交回调之后与
    #: 会话结束时保存, 下一次会话在 ``on_start`` 之后恢复。取值须能无损写入 JSON
    #: (数、字符串、布尔、None、列表、字符串键的字典)。持仓以柜台为准, 不需要列入。
    state_variables: ClassVar[Tuple[str, ...]] = ()
    _runtime_config: StrategyRuntimeConfig
    _last_event_type: str = ""  # "bar" or "tick"
    #: 用户消息出口(strategy_notify.notify 的落点): 由运行入口按会话挂上,
    #: 不入存档(见 __getstate__); 为 None 时 notify 静默 no-op。
    _notify_emitter: Optional[Callable[[Optional[str], str, Dict[str, str]], None]]
    _hold_bars: "defaultdict[str, int]"
    _last_position_signs: "defaultdict[str, float]"
    _symbol_bar_counts: "defaultdict[str, int]"
    # 热启动兼容标记: 当前快照是否缺 _symbol_bar_counts(早于该字段落地的旧
    # 存档), 由 __setstate__ 置位, on_bar_event 据此在每个 symbol 首次出现
    # 时改用实际恢复的历史深度回填, 而不是从 0 重新计数(见
    # strategy_events.py::_next_symbol_warmup_count)。
    _symbol_bar_counts_needs_history_backfill: bool
    # 实盘 preload_history: runner 挂上回放序列, _on_start_internal 末尾消费
    # (见 strategy_preload.py); 回放期间 _indicator_phase 为 "preload", 随
    # record_indicator 进指标流事件的 phase 字段。
    _preload_events: List[Bar]
    # 预热序列的只读快照: 消费 _preload_events 后仍供 preload_bars 读取;
    # 属会话级运行时状态, 不入存档(见 __getstate__)。
    _preload_bars: Tuple[Bar, ...]
    _preload_overlap_guard: Dict[str, int]
    # slot 打 _defer_preload_replay, 由主策略按 _preload_followers 代为回放
    # (见 live/_runner.py::_apply_preload_history)
    _defer_preload_replay: bool
    _preload_followers: List["Strategy"]
    _indicator_phase: str
    _stats_final: bool = False
    _framework_before_trading_done_date: Optional[dt.date]
    _framework_after_trading_done_date: Optional[dt.date]
    _framework_pre_open_done_date: Optional[dt.date]
    _framework_last_portfolio_state: Any
    _framework_portfolio_dirty: bool
    _framework_expiry_event_keys: set[Tuple[Any, ...]]
    _framework_live_stop_dispatched: bool
    _framework_in_pre_open_phase: bool
    _framework_phase: Optional[str]
    _framework_history_cutoff_ns: Optional[int]
    _framework_freq: Optional[str]
    #: run_info 的只读内容(见 strategy_run_info.py); 由运行入口每次写入, 不入存档
    _framework_run_info: Mapping[str, Any]
    _framework_dual_stream: Union[bool, frozenset[str]]
    #: simulate_ticks 是否打开(回测入口每次写实例属性); 其余入口(实盘、续跑)取这里的
    #: 缺省值, 热路径只读一个布尔属性
    _framework_simulated_ticks: bool = False
    #: 本次运行的下单前检查(run_backtest / run_live 的 pre_trade_checks, 每次运行都
    #: 写实例属性); 不传时为空元组, 下单路径只读这一个属性。不入存档、不随 pickle 带走
    _framework_pre_trade_checks: Tuple[Any, ...] = ()
    #: 本次运行是否收到过 tick(真实与模拟都算), 供回测结束时判断 on_tick 是否从未
    #: 触发; 收到第一个 tick 时写一次 True, 每次回测开始时复位
    _framework_tick_seen: bool = False
    _framework_use_previous_account_snapshot: bool
    _framework_previous_account_details: Optional[Dict[str, float]]
    # 开跑前的账户视图: on_start / on_resume 早于第一个行情事件, ctx 还没绑定,
    # 账户与持仓的读数由它提供(见 strategy_trading_api._account_view)。
    _framework_prestart_ctx: Any
    # 实盘会话句柄(同会话的全部策略实例与订阅标的): 只在 run_live 运行期间非空,
    # replace_history 靠它判断"在实盘会话里"并找到要一起重建的其他实例。
    _framework_live_session: Any
    # is_live 的内容: run_live 在任何 on_start 之前写 True、会话结束时写回 False。
    # 与上面的会话句柄分开: 句柄紧贴主循环才挂上(晚于槽位策略的 on_start)。
    _framework_is_live: bool
    # run_backtest / run_from_checkpoint 写 True: schedule_* 拿不到交易日列表时据此
    # 报错, 而不是落到实盘的逐次登记(单独构造的实例不受影响)。
    _framework_in_backtest: bool
    # 本次运行生效的 MarketRulesResolver / MarketRulesConfig (不入存档).
    _market_rules_resolver: Any = None
    _market_rules_config: Any = None
    _framework_emit_previous_portfolio_snapshot: bool
    _framework_current_callback: Optional[str]
    _framework_current_order: Optional[Any]
    _framework_current_trade: Optional[Any]
    _framework_cross_section_done_date: Optional[dt.date]
    _framework_cross_section_timers_registered: bool
    _trading_day_cross_section_timestamps: Dict[str, int]
    _oco_groups: Dict[str, set[str]]
    _oco_order_to_group: Dict[str, str]
    _order_group_members: Dict[str, Tuple[str, ...]]
    _use_engine_oco: bool
    _pending_engine_oco_groups: List[Tuple[str, str, str]]
    _use_engine_bracket: bool
    _pending_engine_bracket_plans: List[
        Tuple[
            str,
            Optional[float],
            Optional[float],
            Optional[TimeInForce],
            Optional[str],
            Optional[str],
        ]
    ]
    _pending_brackets: Dict[str, Dict[str, Any]]
    _order_group_seq: int
    _pending_schedules: List[Tuple[Union[str, dt.datetime, pd.Timestamp], str]]
    _pending_daily_timers: List[Tuple[str, str]]
    _pending_periodic_timers: List[Tuple[str, str, str]]
    _instrument_snapshots: Dict[str, InstrumentSnapshot]
    _indicator_recorder: Optional[IndicatorRecorder]
    _window_subscriptions: List["WindowSubscription"]
    _window_subscriptions_frozen: bool

    _trading_days: List[pd.Timestamp]

    # 成本/手数配置单一真源(经下方 property 暴露: 费率只读, lot_size 可写)
    _cost_config: Dict[str, Any]

    __param_model__: "type[ParamModel]"
    params: "ParamModel"
    # 本类命名空间中直接声明的 ParamSpec 字段快照（供子类沿 MRO 合并；
    # 因基类字段在自身 __init_subclass__ 中即被 delattr，不能再从 vars(base)
    # 重新扫描）。
    __own_param_specs__: Dict[str, ParamSpec] = {}

    #: 由 ``aq.Indicator`` 置 True。self.I 的绘图默认值与检查接口都据此区分脚本类型。
    _aq_is_indicator_script: ClassVar[bool] = False
    #: 类定义行 ``title=`` 的值; 每个类各自赋值, 不从父类继承。
    _aq_title: ClassVar[Optional[str]] = None
    #: 类定义行 ``id=`` 的值; 每个类各自赋值, 不从父类继承。
    _aq_id: ClassVar[Optional[str]] = None

    def __init_subclass__(
        cls,
        *,
        title: Optional[str] = None,
        id: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        """接收类定义行的 title/id, 并收集 ParamSpec 字段构建只读 __param_model__."""
        if "overlay" in kwargs:
            raise TypeError(
                f"{cls.__name__}: overlay= 只适用于 aq.Indicator 指标脚本, "
                "策略里的指标位置用 self.I(pane=) 指定"
            )
        if "replaces_price" in kwargs:
            raise TypeError(
                f"{cls.__name__}: replaces_price= 只适用于 aq.Indicator 指标脚本"
                "(且须同时写 overlay=True)"
            )
        super().__init_subclass__(**kwargs)
        if REMOVED_PRECISE_BOUNDARY_FIELD in vars(cls):
            raise ValueError(
                removed_precise_boundary_message(f"策略类 {cls.__name__} 类属性")
            )
        # run_info 由运行入口的调用方填写; 子类(含经 mixin)自己定义同名属性会遮住
        # 它, 策略读到的就成了自己写死的值, 而作者以为读的是调用方给的。按 MRO
        # 找到第一个定义它的类, 不是 Strategy 就报错。
        run_info_owner = next(
            (klass for klass in cls.__mro__ if "run_info" in vars(klass)), None
        )
        if run_info_owner is not Strategy:
            owner_name = getattr(run_info_owner, "__qualname__", "?")
            raise TypeError(
                f"{cls.__name__}: run_info 是框架属性(只读, 由 run_backtest/run_live "
                f"等入口的 run_info= 传入), 不能在策略类里定义; {owner_name} 定义了"
                "同名属性, 请改名"
            )
        cls._aq_title = _validate_script_label("title", title, cls.__name__)
        cls._aq_id = _validate_script_label("id", id, cls.__name__)
        # 记录当前类命名空间中直接声明的字段
        own_specs: Dict[str, ParamSpec] = {
            name: value
            for name, value in list(vars(cls).items())
            if isinstance(value, ParamSpec)
        }
        cls.__own_param_specs__ = own_specs
        # 沿 MRO 合并各级自身声明的字段（子类覆盖父类同名字段）
        collected: Dict[str, ParamSpec] = {}
        for base in reversed(cls.__mro__):
            collected.update(vars(base).get("__own_param_specs__", {}))
        # 从当前类命名空间移除字段属性，强制走 self.params
        for name in own_specs:
            delattr(cls, name)
        field_defs: Dict[str, Any] = {
            name: (spec.python_type, spec.field_info)
            for name, spec in collected.items()
        }
        model_name = f"{cls.__name__}Params"
        model_cls = create_model(model_name, __base__=ParamModel, **field_defs)
        cls.__param_model__ = _finalize_param_model(
            model_cls, module_name=cls.__module__, name=model_name
        )
        # 遗留写法早诊断: __init__ 命名参数中存在未声明为内联字段的名字 =>
        # 这些参数永远传不进来。判据落在参数级而非"零字段"级——最常见的中间态
        # 是半迁移(部分字段已内联, __init__ 里还剩几个没搬), 若仍按"零字段才算
        # 遗留写法"判断会在这种最该被提醒的场景下漏报。
        # 只看本类自己定义的 __init__(vars(cls)), 避免子类继承时重复告警。
        # 按模块豁免 akquant 包自身: VectorizedStrategy/FunctionalStrategy 等内部
        # 包装类的构造参数是依赖注入(回调/预算数据), 不是"可调策略参数", 迁移文案
        # 对它们不适用; 用户模块(examples/tests 等)不受此豁免影响。
        # 用等值/带点前缀判断而非裸 startswith("akquant"): 避免把 akquant_extra
        # 之类名字前缀相似但并非 akquant 包本身的第三方/插件模块一并豁免。
        module_name = str(cls.__module__)
        is_akquant_internal = module_name == "akquant" or module_name.startswith(
            "akquant."
        )
        if "__init__" in vars(cls) and not is_akquant_internal:
            legacy_args = _legacy_init_arg_names(vars(cls)["__init__"])
            unmigrated_args = [name for name in legacy_args if name not in field_defs]
            if unmigrated_args:
                warnings.warn(
                    legacy_init_warning_message(
                        strategy_name=cls.__name__,
                        init_arg_names=unmigrated_args,
                        some_fields_declared=bool(field_defs),
                    ),
                    UserWarning,
                    stacklevel=2,
                )

    # 基类默认空模型；子类由 __init_subclass__ 覆盖
    __param_model__ = _finalize_param_model(
        create_model("StrategyParams", __base__=ParamModel),
        module_name=__name__,
        name="StrategyParams",
    )

    def __new__(cls, *args: Any, **kwargs: Any) -> "Strategy":
        """Create a new Strategy instance."""
        return cast("Strategy", _new_strategy_instance(cls, *args, **kwargs))

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """初始化（参数已在 __new__ 注入 self.params，此处吞掉多余 kwargs）."""
        self._owner_strategy_id: Optional[str] = None
        # 类是否覆盖了 on_forming_bar: 决定是否维护未收盘帧的过期水位
        self._has_forming_callback = (
            type(self).on_forming_bar is not Strategy.on_forming_bar
        )

    def __getstate__(self) -> Dict[str, Any]:
        """Pickle 序列化支持."""
        return _strategy_getstate(self)

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Pickle 反序列化支持."""
        _strategy_setstate(self, state)

    @property
    def enable_precise_day_boundary_hooks(self) -> bool:
        """已删除的精确边界开关：读写都报中文错误（钩子现在总是精确触发）."""
        raise AttributeError(removed_precise_boundary_message("策略实例属性"))

    @enable_precise_day_boundary_hooks.setter
    def enable_precise_day_boundary_hooks(self, value: Any) -> None:
        raise ValueError(removed_precise_boundary_message("策略实例属性"))

    @property
    def runtime_config(self) -> StrategyRuntimeConfig:
        """返回策略运行时配置."""
        cfg = getattr(self, "_runtime_config", None)
        if isinstance(cfg, StrategyRuntimeConfig):
            return cfg
        if isinstance(cfg, dict):
            self._runtime_config = StrategyRuntimeConfig(**cfg)
            return self._runtime_config
        self._runtime_config = StrategyRuntimeConfig()
        return self._runtime_config

    @runtime_config.setter
    def runtime_config(
        self, value: Union[StrategyRuntimeConfig, Dict[str, Any]]
    ) -> None:
        """设置策略运行时配置."""
        if isinstance(value, StrategyRuntimeConfig):
            self._runtime_config = StrategyRuntimeConfig(
                portfolio_update_eps=value.portfolio_update_eps,
                error_mode=value.error_mode,
                re_raise_on_error=value.re_raise_on_error,
            )
            return
        if isinstance(value, dict):
            self._runtime_config = StrategyRuntimeConfig(**value)
            return
        raise TypeError(
            "runtime_config must be StrategyRuntimeConfig or Dict[str, Any]"
        )

    @property
    def portfolio_update_eps(self) -> float:
        """返回账户快照更新阈值."""
        return self.runtime_config.portfolio_update_eps

    @portfolio_update_eps.setter
    def portfolio_update_eps(self, value: float) -> None:
        """设置账户快照更新阈值."""
        cfg = self.runtime_config
        self.runtime_config = StrategyRuntimeConfig(
            portfolio_update_eps=float(value),
            error_mode=cfg.error_mode,
            re_raise_on_error=cfg.re_raise_on_error,
        )

    @property
    def error_mode(self) -> str:
        """返回错误处理模式."""
        return self.runtime_config.error_mode

    @error_mode.setter
    def error_mode(self, value: str) -> None:
        """设置错误处理模式."""
        cfg = self.runtime_config
        self.runtime_config = StrategyRuntimeConfig(
            portfolio_update_eps=cfg.portfolio_update_eps,
            error_mode=cast(Literal["raise", "continue", "legacy"], value),
            re_raise_on_error=cfg.re_raise_on_error,
        )

    @property
    def re_raise_on_error(self) -> bool:
        """返回是否在 on_error 后继续抛出异常."""
        return self.runtime_config.re_raise_on_error

    @re_raise_on_error.setter
    def re_raise_on_error(self, value: bool) -> None:
        """设置 on_error 后是否继续抛出异常."""
        cfg = self.runtime_config
        self.runtime_config = StrategyRuntimeConfig(
            portfolio_update_eps=cfg.portfolio_update_eps,
            error_mode=cfg.error_mode,
            re_raise_on_error=bool(value),
        )

    @property
    def is_restored(self) -> bool:
        """检查策略是否是从快照恢复的."""
        return getattr(self, "_is_restored", False)

    @property
    def preload_bars(self) -> Tuple[Bar, ...]:
        """本次运行开始前已到达的历史基础 bar(只读).

        实盘来自 ``run_live(preload_history=...)`` 或行情源自动预热, 在
        ``on_start`` 与之后的回调里都可用; 回测与窗口计算没有预热段, 恒为空
        元组。返回的是"截至运行起点可见的历史", 不含运行中尚未到达的 bar。
        注意别与 ``run_live(preload_bars=)``(预加载根数) 混淆。
        """
        cached = self.__dict__.get("_preload_bars")
        if cached is not None:
            return cast(Tuple[Bar, ...], cached)
        events = self.__dict__.get("_preload_events")
        if not events:
            return ()
        snapshot = tuple(events)
        self.__dict__["_preload_bars"] = snapshot
        return snapshot

    def on_start(self) -> None:
        """
        策略启动时调用.

        Warm Start 注意：如果策略是从快照恢复的，此方法仍会被调用。
        如果在此处初始化指标，请务必检查属性是否存在 (hasattr)，
        或者使用 self.is_restored 属性判断，避免覆盖已恢复的状态。
        """
        pass

    def on_resume(self) -> None:
        """
        策略从快照恢复时调用 (Warm Start).

        仅在 Warm Start 模式下调用，且在 on_start 之前调用。
        用于重新建立非持久化连接、加载外部资源等。
        """
        pass

    def _on_start_internal(self) -> None:
        """内部启动回调."""
        if self._start_initialized:
            return

        # 自动命名(省略 name 的 self.I)按声明顺序计数。首跑时记下 on_start
        # 开始那一刻的计数; 恢复时 on_start 会重跑同一串声明, 把计数拨回那一
        # 刻, 生成的名字才能与存档里的逐一对上、命中 is_restored 分支。
        counts: Dict[str, int] = self.__dict__.setdefault(
            "_indicator_auto_name_counts", {}
        )
        if self.is_restored:
            # 与计数拨回同一处: 恢复这一轮重新登记已声明的指标名。
            self.__dict__.setdefault("_declared_indicator_names", {}).clear()
            counts.clear()
            counts.update(getattr(self, "_indicator_auto_name_counts_at_start", {}))
        else:
            self._indicator_auto_name_counts_at_start = dict(counts)

        # 如果是恢复模式，先调用 on_resume
        if self.is_restored:
            self.on_resume()

        self.on_start()
        self._start_initialized = True
        # 实盘 preload_history: on_start 里声明的指标此刻才存在, 回放只能排在
        # 这里(主策略的 on_start 由 Rust 在 engine.run() 内触发)。slot 被 runner
        # 标记为延后: 它们的 on_start 早于主策略, 由主策略在这里代为回放, 保证
        # 回放时所有 owner 的 self.I 都已登记(见 _apply_preload_history)。
        if not self.__dict__.get("_defer_preload_replay", False):
            replay_preload_history(self)
            for follower in self.__dict__.pop("_preload_followers", []):
                replay_preload_history(follower)
        # 实盘 run_live(state_store=...): on_start 给出初值之后, 用上一次会话保存的
        # 值覆盖声明的状态变量。声明的变量没赋值或不能无损保存时在这里抛出。
        state_session = self.__dict__.get(STATE_SESSION_ATTR)
        if state_session is not None:
            state_session.restore(self)

    def save_state(self) -> bool:
        """
        立即保存 ``state_variables`` 列出的属性(实盘, 配合 ``run_live(state_store=)``).

        框架在每批成交回调之后与会话结束时已自动保存。策略在没有成交的时候改了状态
        变量(如下单后记下阶段标记)并希望立刻落盘时调用。

        :return: 已保存为 ``True``; 回测、没有传 ``state_store`` 的会话、本策略的
            ``on_start`` 还没有执行完, 或保存失败(记 ERROR, 存储里上一次的内容不变)
            时为 ``False``
        """
        state_session = self.__dict__.get(STATE_SESSION_ATTR)
        return bool(state_session.save()) if state_session is not None else False

    def _framework_save_state_after_trades(self, _trade: Any = None) -> None:
        """成交回调之后保存状态变量(没有启用状态存储时不做任何事)."""
        state_session = self.__dict__.get(STATE_SESSION_ATTR)
        if state_session is not None:
            state_session.save()

    def on_stop(self) -> None:
        """
        策略停止时调用.

        在此处进行资源清理或结果统计.
        """
        pass

    def _on_stop_internal(self) -> None:
        """内部停止回调：数据覆盖校验 + 用户 `on_stop`.

        不补发 `on_after_trading`: 它只在交易日日终结算后由引擎生命周期事件触发,
        数据在盘中结束、当日未结算时不触发。

        `_check_incremental_hl_bar_coverage` 放在这里(而非首个 tick 时)是有意
        选择——见该方法的文档字符串。注意: `run_backtest`/`run_from_checkpoint`
        对 `_on_stop_internal()` 的调用包在
        `try/except Exception: logger.error(...)` 里, 用于容忍**用户** `on_stop`
        里的 bug; 但这里抛出的 `StrategyConfigurationError`(`ValueError` 子类)
        是框架自身的配置校验, engine 的 handler 会在记录日志前先重抛该类型, 使其
        穿透到调用方——不会退化成一条静默的 ERROR 日志。

        `_check_symbol_data_coverage`/`_check_warmup_symbol_coverage` 都放在
        `_check_incremental_hl_bar_coverage` 之前: 后者可能抛出, 若顺序颠倒会让
        本就只是提示性的告警在异常场景下被跳过。`_check_symbol_data_coverage`
        又放在 `_check_warmup_symbol_coverage` 最前面: 「压根没数据」比「有数据
        但不够预热」更根本, 先报更根本的那条。
        """
        _ensure_framework_state_impl(self)
        self._check_symbol_data_coverage()
        self._check_warmup_symbol_coverage()
        self._check_incremental_hl_bar_coverage()
        self._stats_final = True
        _close_forming_drawings(self)
        _call_user_callback_impl(self, "on_stop")

    def _on_stop_live_internal(self) -> None:
        """实盘会话收尾: 只派发用户 `on_stop`.

        与 `_on_stop_internal` 的区别是**不跑**三个数据覆盖校验
        (`_check_symbol_data_coverage` / `_check_warmup_symbol_coverage` /
        `_check_incremental_hl_bar_coverage`) —— 那三个是回测语义: 实盘
        盘中确有标的整场无成交、warmup 到收盘仍未攒满、纯 tick 会话都是
        常态, 跑它们会分别产生误报、误报、以及**抛**
        `StrategyConfigurationError` 打断整个收尾流程。

        `_framework_live_stop_dispatched` 是本方法专属的幂等标志: 重复派发会让
        用户的 `on_stop` 跑两次(实盘收尾里落盘/发通知重复执行是真实危害)。
        """
        _ensure_framework_state_impl(self)
        if getattr(self, "_framework_live_stop_dispatched", False):
            return
        self._framework_live_stop_dispatched = True
        _flush_bars_at_replay_end(self)
        self._stats_final = True
        _close_forming_drawings(self)
        _call_user_callback_impl(self, "on_stop")

    def log(self, msg: str, level: int = logging.INFO) -> None:
        """
        输出日志 (自动添加当前回测时间).

        :param msg: 日志内容
        :param level: 日志等级 (logging.INFO, logging.WARNING, etc.)
        """
        _log_impl(self, msg, level)

    def notify(
        self,
        key: str,
        text: str,
        *,
        level: str = "info",
        symbol: Optional[str] = None,
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """发一条用户自定义消息.

        :param key: 消息标识，必填，最长 64 字符
        :param text: 正文，必填，最长 4000 字符
        :param level: ``info`` / ``warn`` / ``error``；``warning`` 归一为 ``warn``
        :param symbol: 标的；缺省取当前 bar/tick
        :param data: 可选结构化字段，JSON 序列化后最长 8192 字节
        """
        _notify_impl(self, key, text, level=level, symbol=symbol, data=data)

    @property
    def _last_quotes(self) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        """各标的最近一笔 tick 的 (买一价, 卖一价), 无报价的一侧为 None.

        首次读取时创建并开始逐笔记录: 不访问 ``self.option``、也不读本属性的
        策略, tick 路径不为它维护盘口缓存。在 tick 回调里第一次读取时, 以当前
        tick 的报价作为起点; 模拟 tick 不含盘口, 不补种。
        """
        store = self.__dict__.get("_last_quotes_store")
        if store is None:
            store = {}
            self.__dict__["_last_quotes_store"] = store
            tick = self.current_tick
            simulated = getattr(self, "_framework_simulated_ticks", False)
            if tick is not None and not simulated:
                store[tick.symbol] = (tick.bid_price, tick.ask_price)
        return store

    def on_train_signal(self, context: Any) -> None:
        """
        滚动训练信号回调.

        默认实现：如果配置了 self.model，则自动执行数据准备和训练.

        :param context: 策略上下文 (通常是 self)
        """
        _on_train_signal_impl(self, context)

    def is_model_ready(self) -> bool:
        """返回当前是否已有可用于推理的模型."""
        return _is_model_ready_impl(self)

    def current_validation_window(self) -> Optional[Dict[str, Any]]:
        """返回当前 walk-forward 验证窗口状态."""
        return _current_validation_window_impl(self)

    def prepare_features(
        self, df: pd.DataFrame, mode: str = "training"
    ) -> Tuple[Any, Any]:
        """
        Prepare features and labels for ML model.

        Must be implemented by user if using auto-training.

        :param df: Raw dataframe from get_rolling_data
        :param mode: "training" or "inference".
                     If "training", return (X, y).
                     If "inference", return (X_last_row, None) or just X.
        :return: (X, y)
        """
        raise NotImplementedError(
            "You must implement prepare_features(self, df, mode) for auto-training"
        )

    def _auto_configure_model(self) -> None:
        """Apply model validation configuration if present."""
        _auto_configure_model_impl(self)

    def set_sizer(self, sizer: Sizer) -> None:
        """设置仓位管理器."""
        self.sizer = sizer

    def on_order(self, order: Any) -> None:
        """
        订单状态更新回调.

        Args:
            order: 订单对象
        """
        pass

    def on_trade(self, trade: Any) -> None:
        """
        成交回调.

        Args:
            trade: 成交对象
        """
        pass

    def on_execution_report(self, report: Any) -> None:
        """执行回报回调（broker_live 专用；回测不触发）。默认 no-op，可覆盖."""
        pass

    def on_before_trading(self, trading_date: dt.date, timestamp: int) -> None:
        """交易日开始交易回调：该交易日最早的连续竞价开始后 1ns 触发（每个交易日一次）.

        回测与实盘同一时点；交易日没有连续竞价段时不触发。夜盘品种的交易日从前一
        交易日夜盘开始，如周一交易日在周五 21:00 触发。
        """
        pass

    def on_cross_section(self, trading_date: dt.date, timestamp: int) -> None:
        """横截面回调：当日首个跨标的完整 bar 切片就绪后触发（每天最多一次）.

        可在此看到当日所有标的的当拍 bar 与当前账户快照，适合做跨标的同周期
        处理（如横截面调仓）。调仓频率（日/周/月）请在回调内用日历判断。

        实盘事先不知道当日行情，按到达情况判断：此前见过的标的当日都已出现过 bar
        的首个时间片派发后触发（到齐即触发，否则等 ``bars_deadline_seconds``）；
        尚未出现的标的此刻不在交易时段则继续等，在交易时段却没有 bar 的按停牌
        处理、不等。会话的第一个交易日没有“此前见过的标的”可比，在首个时间片等到
        截止时间后触发。
        """
        pass

    def on_bars(self, batch: "BarBatch") -> None:
        """批量回调：同一时间片的 bar 到齐后触发一次（每个时间片一次）.

        ``batch`` 是 :class:`~akquant.BarBatch`：``batch.bars`` 按标的升序，
        ``batch["600000"]`` / ``batch.get(...)`` 按标的取，``batch.missing`` 是此前
        出现过、本片没有可用 bar 的标的。只含基础周期的 bar（``subscribe_bars`` 的
        窗口 bar 不进批次）；仍在预热期内的 bar 不进批次，全部在预热期内的时间片
        不触发。

        回测在时间片结束、下一片开始之前触发，其中下的单与在本片最后一根
        ``on_bar`` 里下单同一口径。实盘在此前见过的标的全部到齐时触发，否则等到
        时间片时刻 + ``bars_deadline_seconds``（先见到更晚时间片的 bar 也会触发）；
        之后才到的 bar 只触发 ``on_bar``。与 ``on_bar`` 同时重写时先逐根调用
        ``on_bar``，再调用 ``on_bars``。

        回调不属于某个标的：``current_bar`` 为 None，多标的指标用
        ``ind.of(symbol)[0]`` 取值。
        """
        pass

    def on_after_trading(self, trading_date: dt.date, timestamp: int) -> None:
        """交易日收盘后回调：日终结算完成后触发（每个交易日一次）.

        此时 T+1 已解冻、当日 Day 单已过期；其中下的单属于下一交易日。回测数据在
        盘中结束、当日未结算时不触发。
        """
        pass

    def on_pre_open(self, event: Dict[str, Any]) -> None:
        """盘前回调：交易日首个交易时段开始前触发（每个交易日一次，回测与实盘一致）.

        时点为该交易日最早时段起点前 1ns，且不早于上一交易日收盘后的日终结算；仅该
        阶段默认使用 next-open 成交语义。
        """
        pass

    def on_reject(self, order: Any) -> None:
        """拒单回调."""
        pass

    def on_portfolio_update(self, snapshot: Dict[str, Any]) -> None:
        """账户变化回调."""
        pass

    def on_error(self, error: Exception, source: str, payload: Any = None) -> None:
        """错误回调."""
        pass

    def on_expiry(self, event: Dict[str, Any]) -> None:
        """到期结算回调."""
        pass

    def _check_order_events(self) -> None:
        _check_order_events_impl(self)

    def _on_bar_event(self, bar: Bar, ctx: StrategyContext) -> None:
        _on_bar_event_impl(self, bar, ctx)

    def _on_tick_event(self, tick: Tick, ctx: StrategyContext) -> None:
        _on_tick_event_impl(self, tick, ctx)

    def _on_forming_bar_event(self, bar: Bar) -> None:
        """引擎入口: 行情源推来的未收盘 K 线 (Internal)."""
        _on_forming_bar_event_impl(self, bar)

    def _on_timer_event(self, payload: str, ctx: StrategyContext) -> None:
        _on_timer_event_impl(self, payload, ctx)

    def _flush_pending_order_events(self, ctx: StrategyContext) -> None:
        _flush_pending_order_events_impl(self, ctx)

    def _flush_terminal_expiry_events(self, ctx: StrategyContext) -> None:
        _flush_terminal_expiry_events_impl(self, ctx)

    def _take_pending_engine_plans(self) -> Optional[Tuple[Any, Any]]:
        """取出并清空待注册的 OCO 组与 bracket 计划 (Internal).

        常态返回 None, 使引擎侧无需每 bar getattr 这两个列表.
        """
        oco = self._pending_engine_oco_groups
        bracket = self._pending_engine_bracket_plans
        if not oco and not bracket:
            return None
        taken = (list(oco), list(bracket))
        oco.clear()
        bracket.clear()
        return taken

    def _on_bar_event_and_flush(
        self, bar: Bar, ctx: StrategyContext
    ) -> Optional[Tuple[Any, Any]]:
        """引擎单次调用入口: Bar 回调 + 订单事件收尾 + 取待注册计划 (Internal).

        合并原先引擎侧的两次跨界(_on_bar_event 与 _flush_pending_order_events).
        必须调用 self._on_bar_event 而非直接调 impl, 以保留子类覆写链——
        VectorizedStrategy 在 super() 之后自增 cursors, 该顺序必须保持在
        _check_order_events 之前.

        不使用 try/finally: 原先 Rust 侧 `call_method1(...)?` 在 _on_bar_event
        抛异常时不会执行第二次调用, 此处的顺序调用与该行为一致.

        返回值取代原先 Rust 侧对 _pending_engine_oco_groups /
        _pending_engine_bracket_plans 的每 bar getattr 轮询.
        """
        self._on_bar_event(bar, ctx)
        self._check_order_events()
        return self._take_pending_engine_plans()

    def _on_tick_event_and_flush(
        self, tick: Tick, ctx: StrategyContext
    ) -> Optional[Tuple[Any, Any]]:
        """引擎单次调用入口: Tick 回调 + 订单事件收尾 + 取待注册计划 (Internal)."""
        self._on_tick_event(tick, ctx)
        self._check_order_events()
        return self._take_pending_engine_plans()

    def _on_window_bar_event_and_flush(
        self, bar: Bar, ctx: StrategyContext
    ) -> Optional[Tuple[Any, Any]]:
        """引擎单次调用入口: 窗口 bar 回调 + 订单事件收尾 + 取待注册计划 (Internal)."""
        _on_window_bar_event_impl(self, bar, ctx)
        self._check_order_events()
        return self._take_pending_engine_plans()

    def _on_timer_event_and_flush(
        self, payload: str, ctx: StrategyContext
    ) -> Optional[Tuple[Any, Any]]:
        """引擎单次调用入口: Timer 回调 + 订单事件收尾 + 取待注册计划 (Internal)."""
        self._on_timer_event(payload, ctx)
        self._check_order_events()
        return self._take_pending_engine_plans()

    def _on_foreign_timer_event_and_flush(
        self, payload: str, ctx: StrategyContext
    ) -> Optional[Tuple[Any, Any]]:
        """引擎单次调用入口: 别的槽位的定时器事件 (Internal).

        多槽位下带所属策略的定时器只调所属槽位的 on_timer; 其余槽位走这里, 不调
        on_timer, 只刷本步的订单/成交/到期回调并取待注册计划——本步撮合产生的
        成交在引擎 strategy 阶段末清空, 不刷就会丢。
        """
        _on_foreign_timer_event_impl(self, payload, ctx)
        self._check_order_events()
        return self._take_pending_engine_plans()

    def on_bar(self, bar: Bar) -> None:
        """
        策略逻辑入口 (Bar 数据).

        用户应重写此方法.
        """
        pass

    def on_window_bar(self, bar: Bar) -> None:
        """多周期窗口 bar 回调 (subscribe_bars 未指定 callback 时走这里).

        ``bar.freq`` 为周期标签(如 ``"5min"``), 多周期共用本回调时据此分流。
        触发时机: 闭合该窗口的那根基础 bar 的 ``on_bar`` 之后、同一引擎步内。
        """

    def subscribe_bars(
        self,
        freq: str,
        callback: Optional[Callable[[Bar], None]] = None,
        symbols: Optional[Union[str, Iterable[str]]] = None,
        *,
        session_windows: Optional[List[Tuple[str, str]]] = None,
    ) -> None:
        """声明一条更高周期的窗口序列, 由引擎从基础 bar 聚合.

        必须在 ``__init__`` 里调用。回测与实盘同一份代码。

        :param freq: ``"5min"`` / ``"15min"`` / ``"1h"`` / ``"1d"`` / ``"1w"`` /
            ``"1mon"``(整数分钟、整数小时、1d、1w 或 1mon)。周线、月线按交易日
            所在的自然周、自然月分组, 时间戳为该周/月最后一个交易日的收盘时刻
        :param callback: 窗口闭合时的回调; 省略则调用 :meth:`on_window_bar`
        :param symbols: 只对这些标的聚合; 省略覆盖本次运行的全部标的
        :param session_windows: 本地交易时段
            ``[("09:30", "11:30"), ("13:00", "15:00")]``, 给定则覆盖时段表、
            窗口不跨时段拼接; 终点早于起点表示跨午夜(如 ``("21:00", "02:30")``)
        :raises ValueError: 周期不可解析 / 不高于基础周期(引擎配置时检查) / 时段非法
        :raises RuntimeError: 引擎已启动后调用
        """
        _subscribe_bars_impl(self, freq, callback, symbols, session_windows)

    def current_window(
        self, symbol: Optional[str] = None, freq: str = ""
    ) -> Optional[Bar]:
        """某标的某周期正在形成、尚未闭合的窗口快照; 不触发回调, 无则 None."""
        return _current_window_impl(self, symbol, freq)

    @property
    def position(self) -> Position:
        """
        获取当前处理标的的持仓对象.

        支持常见的策略编写语法:
        if self.position.size == 0:
            ...
        """
        if self.ctx is None:
            raise RuntimeError("Context not ready")

        symbol = self._resolve_symbol(None)
        return Position(self.ctx, symbol, getattr(self, "execution", None))

    def on_tick(self, tick: Tick) -> None:
        """
        策略逻辑入口 (Tick 数据).

        用户应重写此方法.
        """
        pass

    def on_forming_bar(self, bar: Bar) -> None:
        """未收盘 K 线每次更新时触发（实盘, 服务端 K 线约每秒一帧）.

        只用于实时显示，典型用法是在这里调用 ``self.draw``。回调在 ``intrabar``
        指标试算之后执行：开启了 ``intrabar`` 的基础周期指标（指标脚本里默认开启），
        ``self.I(name)[0]`` 是该标的未收盘 bar 上的临时值；其余指标的取值仍是
        上一根已收盘 bar。``bar.timestamp`` 与收盘后 ``on_bar`` 收到的一致。
        ``self.current_bar`` 仍是最近一根已收盘 bar。图形在下一帧没再画时被删除
        或还原，收盘前全部回滚，由 ``on_bar`` 画确认图形。不能下单（抛
        ``RuntimeError``）；用户自己写入的状态不会被回滚。回测、``replay`` 与
        历史回放不触发。不受 ``warmup_period`` 限制。
        """
        pass

    def on_timer(self, payload: str) -> None:
        """
        策略逻辑入口 (Timer 事件).

        用户应重写此方法.
        """
        pass

    def _resolve_symbol(self, symbol: Optional[str] = None) -> str:
        return _resolve_symbol_impl(self, symbol)

    def _resolve_record_timestamp(self) -> int:
        """Resolve the current runtime timestamp for indicator recording."""
        return _resolve_record_timestamp_impl(
            self,
        )

    def record_indicator(
        self,
        name: str,
        value: Any,
        symbol: Optional[str] = None,
        *,
        timestamp: Optional[Any] = None,
        display_name: Optional[str] = None,
        pane: int = 0,
        render_type: str = "line",
        unit: Optional[str] = None,
        precision: Optional[int] = None,
        color: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
        reference_lines: Optional[list[Dict[str, Any]]] = None,
        scale_group: Optional[str] = None,
        freq: Optional[str] = None,
        warmup: bool = False,
        confirmed: bool = True,
    ) -> None:
        """Record one indicator point for downstream visualization and export.

        :param freq: 该点所属指标的驱动周期: ``None``(默认)表示基础行情周期,
            否则写 ``subscribe_bars`` 的标签(如 ``"1d"``、``"5min"``)。同一
            ``(owner, key)`` 只记首个非空值, 与 ``display_name``/``pane`` 同口径。
            它落到 ``indicator_definitions`` 的 ``freq`` 列与流事件的 ``freq`` 字段,
            复盘端据此分开渲染分钟页与日线页(见
            ``build_review_payload(indicator_freqs=...)``)。手写的点不需要周期
            信息时保持默认即可。
        :param confirmed: False 表示未闭合窗口上的临时值: 只走流事件不进
            DataFrame / export, 前端按同
            ``(owner_strategy_id, indicator_key, symbol, timestamp)`` 用后来的
            确认点覆盖。
        :raises ValueError: ``render_type="candle"`` —— K 线形态的四个分量必须
            成组, 只能经 ``self.I(outputs=("open","high","low","close"),
            render_type="candle")`` 声明
        """
        _record_indicator_impl(
            self,
            name,
            value,
            symbol,
            timestamp=timestamp,
            display_name=display_name,
            pane=pane,
            render_type=render_type,
            unit=unit,
            precision=precision,
            color=color,
            meta=meta,
            reference_lines=reference_lines,
            scale_group=scale_group,
            freq=freq,
            warmup=warmup,
            confirmed=confirmed,
        )

    def _record_indicator_point(
        self,
        name: str,
        value: Any,
        symbol: Optional[str] = None,
        *,
        timestamp: Optional[Any] = None,
        display_name: Optional[str] = None,
        pane: int = 0,
        render_type: str = "line",
        unit: Optional[str] = None,
        precision: Optional[int] = None,
        color: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
        reference_lines: Optional[list[Dict[str, Any]]] = None,
        scale_group: Optional[str] = None,
        freq: Optional[str] = None,
        warmup: bool = False,
        confirmed: bool = True,
        group: str = "",
        role: str = "",
        interval_start: Optional[int] = None,
    ) -> None:
        """``record_indicator`` 的实现, 另收 candle 分量的 ``group``/``role``.

        ``self.I`` 的自动上报直接走这里(candle 只能由它产生)。sink 不接受
        ``group``/``role``(1.5 版协议)时不传这两个字段, 并把 candle 降级为
        ``line``: 缺了组名的分量拼不成 K 线, 四条独立的线是最接近的可用表达。
        """
        _record_indicator_point_impl(
            self,
            name,
            value,
            symbol,
            timestamp=timestamp,
            display_name=display_name,
            pane=pane,
            render_type=render_type,
            unit=unit,
            precision=precision,
            color=color,
            meta=meta,
            reference_lines=reference_lines,
            scale_group=scale_group,
            freq=freq,
            warmup=warmup,
            confirmed=confirmed,
            group=group,
            role=role,
            interval_start=interval_start,
        )

    def _sink_accepts(self, recorder: Any, keyword: str) -> bool:
        """sink.record 是否接受某个关键字(显式参数或 **kwargs); 按 sink 缓存.

        ``IndicatorSink`` 协议在 1.3 版加了 ``confirmed``、1.4 版加了 ``phase``、
        1.6 版加了 ``group``/``role``,
        但按旧协议签名实现的第三方 sink 仍然合法, 不能因为一个新增关键字让它们
        首次记录就 TypeError。
        """
        return _sink_accepts_impl(
            self,
            recorder,
            keyword,
        )

    @property
    def run_info(self) -> Mapping[str, Any]:
        """本次运行的运行信息(只读映射), 由运行入口的调用方经 ``run_info=`` 传入.

        ``run_backtest``、``run_live``、``run_grid_search``、``run_walk_forward``、
        ``run_from_checkpoint`` 都接受这个参数。框架不解释其中的键, 只原样交给策略,
        常见用法是由启动运行的宿主程序放入运行者的标识, 策略在 ``on_start`` 里自行
        判断是否允许运行(不允许就抛异常)。

        - 从 ``on_start`` 起可用(函数式策略的 ``initialize`` 里也可用); 策略类的
          ``__init__`` 里还没交给引擎, 读到的是空映射。没传时也是空映射。
        - 内容是传入值的深拷贝, 整个结构只读: 嵌套的字典同样不能改, 列表变成
          ``tuple``。不能整体赋值替换。
        - 多槽位策略与指标脚本读到同一份内容。
        - 不入存档: 续跑时以本次 ``run_from_checkpoint(run_info=)`` 为准, 不传即为空。

        它只是调用方传进来的数据, 可信程度取决于启动这次运行的程序; 写在策略源码里的
        校验, 能改源码的人也能删掉。

        :return: 只读映射, 值为 str/int/float/bool/None 及由它们组成的 tuple/映射
        """
        return cast(
            Mapping[str, Any], getattr(self, "_framework_run_info", EMPTY_RUN_INFO)
        )

    @run_info.setter
    def run_info(self, value: Any) -> None:
        raise AttributeError(
            "run_info 是只读属性: 内容由运行入口传入, 请用 run_backtest(run_info=...) "
            "或 run_live(run_info=...) 设置; 策略里要改动请先复制, "
            "如 info = dict(self.run_info)"
        )

    @classmethod
    def resolve_title(cls) -> str:
        """显示名: 类定义行的 ``title``, 省略时为类名."""
        return cls._aq_title or cls.__name__

    @classmethod
    def resolve_id(cls) -> Optional[str]:
        """机器标识: 类定义行的 ``id``; 策略省略时为 None(沿用 strategy_id 默认值)."""
        return cls._aq_id


def reconcile_strategy_id(strategy: Any, strategy_id: Optional[str]) -> Optional[str]:
    """合并类定义行的 ``id`` 与入口参数 ``strategy_id``.

    只给其一取给出的那个; 都给且不一致抛 ValueError(不静默二选一)。
    ``strategy`` 不是 Strategy 类/实例(None、函数式策略、待加载的源码)时原样返回。
    """
    cls = strategy if isinstance(strategy, type) else type(strategy)
    if not (isinstance(cls, type) and issubclass(cls, Strategy)):
        return strategy_id
    declared = cls.resolve_id()
    given = (str(strategy_id).strip() or None) if strategy_id is not None else None
    if declared is None:
        return strategy_id
    if given is not None and given != declared:
        raise ValueError(
            f"strategy_id={given!r} 与 {cls.__name__} 类定义行的 id={declared!r} 不一致"
        )
    return declared


def instantiate_strategy(
    cls: Type["Strategy"], params: Mapping[str, Any]
) -> "Strategy":
    """用策略参数实例化 Strategy 子类, ``__init__`` 只收到它能接收的参数.

    参数仍由 ``Strategy.__new__`` 校验并注入 ``self.params``; 与
    ``cls(**params)`` 的区别只在于调用 ``__init__`` 时的实参: 签名含 ``**kwargs``
    则全部传入, 否则只传签名中显式出现的参数名, 这样 ``def __init__(self)``
    不必为了吞参数而写 ``**kwargs``。语义对齐 ``type.__call__``: 仅当
    ``__new__`` 返回 ``cls`` 的实例时才调 ``__init__``。签名取不到时原样全传。

    用户给 ``cls`` 定义了自己的元类 ``__call__`` 时, 直接走 ``cls(**params)``
    以保持原有行为(元类 ``__call__`` 仍被调用一次)。
    """
    kwargs = dict(params)
    if type(cls).__call__ is not type.__call__:
        return cast("Strategy", cls(**kwargs))
    obj = cls.__new__(cls, **kwargs)
    if not isinstance(obj, cls):
        return cast("Strategy", obj)
    init = type(obj).__init__
    try:
        sig = inspect.signature(init)
    except (TypeError, ValueError):
        init_kwargs = kwargs
    else:
        sig_params = list(sig.parameters.values())[1:]  # 去掉 self
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig_params):
            init_kwargs = kwargs
        else:
            names = {
                p.name
                for p in sig_params
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                )
            }
            init_kwargs = {k: v for k, v in kwargs.items() if k in names}
    init(obj, **init_kwargs)
    return obj


class VectorizedStrategy(Strategy):
    """
    向量化策略基类 (Vectorized Strategy Base Class).

    支持预计算指标的高速回测模式.
    用户应在回测前使用 Pandas/Numpy 计算好所有指标,
    然后通过本类提供的高速游标访问机制在 on_bar 中读取.
    """

    def __init__(self, precalculated_data: Dict[str, Dict[str, np.ndarray]]) -> None:
        """
        Initialize VectorizedStrategy.

        :param precalculated_data: 预计算数据字典
                                  Structure: {symbol: {indicator_name: numpy_array}}
        """
        super().__init__()
        self.precalc = precalculated_data
        # 游标管理: {symbol: index}
        self.cursors: defaultdict[str, int] = defaultdict(int)

        # 默认禁用 Python 侧历史数据缓存以提升性能
        self.set_history_depth(0)

    def _on_bar_event(self, bar: Bar, ctx: StrategyContext) -> None:
        """Wrap the user on_bar handler internally."""
        super()._on_bar_event(bar, ctx)
        self.cursors[bar.symbol] += 1

    def get_value(self, name: str, symbol: Optional[str] = None) -> float:
        """
        获取当前 Bar 对应的预计算指标值.

        Args:
            name: 指标名称
            symbol: 标的代码 (如果不填, 默认使用当前 Bar 的 symbol)

        Returns:
            指标值 (float). 如果不存在或越界，返回 nan.
        """
        symbol = self._resolve_symbol(symbol)
        idx = self.cursors[symbol]

        try:
            return float(self.precalc[symbol][name][idx])
        except (KeyError, IndexError):
            return float("nan")


#: Strategy.run_info 原本的只读属性对象; 运行入口据此发现它被替换
_RUN_INFO_PROPERTY = vars(Strategy)["run_info"]


def ensure_run_info_untampered(strategy: Any) -> None:
    """运行开始前确认 ``run_info`` 仍是框架的只读属性.

    类定义时的检查拦不住定义之后的赋值(``MyStrategy.run_info = ...``、
    ``Strategy.run_info = ...``): 那样会让这个类、甚至同一进程里之后的所有运行读到
    被替换的值而不是调用方传入的值。运行入口对每个策略实例调用本函数, 发现即报错。

    :param strategy: 即将运行的策略实例
    :raises TypeError: ``run_info`` 已被替换
    """
    owner = next(
        (klass for klass in type(strategy).__mro__ if "run_info" in vars(klass)), None
    )
    if (
        owner is not Strategy
        or vars(Strategy).get("run_info") is not _RUN_INFO_PROPERTY
    ):
        owner_name = getattr(owner, "__qualname__", "?")
        raise TypeError(
            f"{type(strategy).__name__}: run_info 是框架的只读属性, 不能替换"
            f"(发现它在 {owner_name} 上被重新赋值); 请去掉这处赋值后重新运行"
        )
