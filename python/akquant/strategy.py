import datetime as dt
import inspect
import logging
import sys
import threading
import warnings
from collections import defaultdict, deque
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
    TradingSession,
)
from .bar_batch import flush_at_replay_end as _flush_bars_at_replay_end
from .chart import CANDLE_ROLES
from .execution.base import AccountSnapshot, PositionDetail
from .execution.receipt import OrderReceipt
from .indicator_declaration import (
    DEFAULT_LOOKBACK,
    UNKNOWN_LABEL,
    IndicatorBinding,
    IndicatorComponentBinding,
    IndicatorDeclaration,
    PartialBar,
    end_stamp_label,
    is_reportable_value,
    peek_indicator,
    resolve_intrabar_default,
    resolve_plot_defaults,
)
from .indicator_identity import normalize_freq_label
from .indicator_recording import IndicatorRecorder, declare_plotted_indicators
from .log import get_logger as _get_logger
from .params import ParamModel, ParamSpec, legacy_init_warning_message
from .pre_trade import exempt_next_order_from_pre_trade_checks
from .sizer import FixedSize, Sizer
from .state_store import STATE_SESSION_ATTR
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
from .strategy_framework_hooks import is_dual_stream_symbol
from .strategy_history import get_history as _get_history_impl
from .strategy_history import get_history_df as _get_history_df_impl
from .strategy_history import get_history_multi as _get_history_multi_impl
from .strategy_history import get_rolling_data as _get_rolling_data_impl
from .strategy_history import set_history_depth as _set_history_depth_impl
from .strategy_history import set_rolling_window as _set_rolling_window_impl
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
from .strategy_position import Position
from .strategy_preload import PHASE_RUN, replay_preload_history
from .strategy_replace_history import replace_history as _replace_history_impl
from .strategy_run_info import EMPTY_RUN_INFO
from .strategy_runtime_config import (
    REMOVED_PRECISE_BOUNDARY_FIELD,
    StrategyRuntimeConfig,
    removed_precise_boundary_message,
)
from .strategy_scheduler import _nth_per_group as _nth_per_group_impl
from .strategy_scheduler import schedule as _schedule_impl
from .strategy_scheduler import schedule_daily as _schedule_daily_impl
from .strategy_scheduler import schedule_monthly as _schedule_monthly_impl
from .strategy_scheduler import schedule_weekly as _schedule_weekly_impl
from .strategy_time import format_time as _format_time_impl
from .strategy_time import now as _now_impl
from .strategy_time import to_local_time as _to_local_time_impl
from .strategy_trading_api import (
    buy as _buy_impl,
)
from .strategy_trading_api import (
    calculate_max_buy_qty as _calculate_max_buy_qty_impl,
)
from .strategy_trading_api import (
    cancel_all_orders as _cancel_all_orders_impl,
)
from .strategy_trading_api import (
    cancel_group as _cancel_group_impl,
)
from .strategy_trading_api import (
    cancel_order as _cancel_order_impl,
)
from .strategy_trading_api import (
    close_position as _close_position_impl,
)
from .strategy_trading_api import (
    cover as _cover_impl,
)
from .strategy_trading_api import (
    get_account as _get_account_impl,
)
from .strategy_trading_api import (
    get_available_position as _get_available_position_impl,
)
from .strategy_trading_api import (
    get_buying_power as _get_buying_power_impl,
)
from .strategy_trading_api import (
    get_cash as _get_cash_impl,
)
from .strategy_trading_api import (
    get_execution_capabilities as _get_execution_capabilities_impl,
)
from .strategy_trading_api import (
    get_holding_bars as _get_holding_bars_impl,
)
from .strategy_trading_api import (
    get_last_target_positions_plan as _get_last_target_positions_plan_impl,
)
from .strategy_trading_api import (
    get_open_orders as _get_open_orders_impl,
)
from .strategy_trading_api import (
    get_portfolio_value as _get_portfolio_value_impl,
)
from .strategy_trading_api import (
    get_position as _get_position_impl,
)
from .strategy_trading_api import (
    get_position_detail as _get_position_detail_impl,
)
from .strategy_trading_api import (
    get_positions as _get_positions_impl,
)
from .strategy_trading_api import (
    order_target as _order_target_impl,
)
from .strategy_trading_api import (
    order_target_percent as _order_target_percent_impl,
)
from .strategy_trading_api import (
    order_target_value as _order_target_value_impl,
)
from .strategy_trading_api import (
    rebalance_positions as _rebalance_positions_impl,
)
from .strategy_trading_api import (
    rebalance_weights as _rebalance_weights_impl,
)
from .strategy_trading_api import (
    resolve_symbol as _resolve_symbol_impl,
)
from .strategy_trading_api import (
    sell as _sell_impl,
)
from .strategy_trading_api import (
    short as _short_impl,
)
from .strategy_trading_api import (
    submit_order as _submit_order_impl,
)
from .strategy_window import WindowSubscription
from .strategy_window import current_window_impl as _current_window_impl
from .strategy_window import on_window_bar_event as _on_window_bar_event_impl
from .strategy_window import subscribe_bars_impl as _subscribe_bars_impl
from .utils.price import round_to_tick as _round_to_tick

if TYPE_CHECKING:
    from .backtest.fill_mode import FillMode
    from .bar_batch import BarBatch
    from .ml.model import QuantModel
    from .precomputed import PrecomputedIndicator
    from .strategy_drawing import DrawingApi
    from .strategy_option import OptionApi
    from .strategy_stats import StrategyStats

# 实盘 subscribe() 告警用: 与 strategy_logging 的 "strategy" 通道同源。
_live_subscribe_logger = _get_logger("strategy")

# Tick 只有 price / volume。指标的 source 词汇按 bar 定义(open/high/low/close/
# volume), 故 tick 路径需名映射: 退化后 OHLC 四者都等于成交价。
_TICK_SOURCE_ATTR = {
    "open": "price",
    "high": "price",
    "low": "price",
    "close": "price",
    "volume": "volume",
}

# 这些模式需要真实的最高/最低价; tick 上 OHLC 恒等, 结果恒为 0。
_TICK_UNSUPPORTED_INPUT_MODES = frozenset({"hl", "hlc", "ohlc"})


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
InstrumentSettlementMode = Literal["CASH", "SETTLEMENT_PRICE", "FORCE_CLOSE"]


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


class Strategy:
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
    # 本次运行的申报规则对象(run_backtest / run_live / run_from_checkpoint 的
    # board_rules): 预检时按行情时间解析当日交易状态(停牌等). 不入存档.
    # 已废弃: 保留到 Task 9 实盘迁移完成.
    _board_rules_resolver: Any = None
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
        # 用等值/带点前缀判断而非裸 startswith("akquant"): 避免把 akquant_middleware、
        # akquant_klinedata 等名字前缀相似但并非 akquant 包本身的第三方/插件模块
        # 一并豁免。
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
        instance = super().__new__(cls)
        # 初始化默认属性，确保 pickle 恢复前也有这些字段
        instance._is_restored = False
        instance.ctx = None
        instance.execution_mode = None

        from .execution.sim import SimExecution

        instance.execution = SimExecution(instance)
        instance.sizer = FixedSize(100)
        instance.current_bar = None
        instance.current_tick = None
        instance._precomputed_indicators = []
        instance._incremental_indicators = {}
        instance._window_subscriptions = []
        instance._window_subscriptions_frozen = False
        instance._subscriptions = []
        # 实盘标记: LiveRunner 在 _configure_strategy_slots 里置位。subscribe()
        # 据此告警——实盘订阅集来自 run_live(instruments=[...]), _subscriptions
        # 仅被回测消费。
        instance._live_market_data_owner = False
        instance._warned_live_subscriptions = set()
        instance._last_prices = {}
        # 撤单意图: 必须在此初始化。三处使用点都写作
        # ``getattr(strategy, "_pending_canceled_order_ids", set())``, 该惯用法在
        # 属性缺失时返回一个**临时** set, 其后的 isinstance 检查恒真 ⇒ setattr 永不
        # 执行 ⇒ add 落到临时集合上随即丢弃。字段预先存在才能让 add 真正生效。
        instance._pending_canceled_order_ids = set()
        instance._pending_canceled_order_id_queue = deque()
        instance._hold_bars = defaultdict(int)
        instance._last_position_signs = defaultdict(float)
        # per-symbol warmup 门槛计数(与全局 _bar_count 分离, 见该字段注释)。
        instance._symbol_bar_counts = defaultdict(int)
        instance._symbol_bar_counts_needs_history_backfill = False
        instance._indicator_phase = PHASE_RUN
        instance.timezone = getattr(instance, "timezone", "Asia/Shanghai")
        raw_runtime_config = getattr(instance, "_runtime_config", None)

        def _class_attr(name: str, default: Any) -> Any:
            # 基类 Strategy 自身的 __dict__ 里这些名字是 property（数据描述符）；
            # 只有子类真正用普通类属性覆盖时才应采用该值，否则退回默认值。
            value = cls.__dict__.get(name, default)
            return default if isinstance(value, property) else value

        class_portfolio_eps = _class_attr("portfolio_update_eps", 0.0)
        class_error_mode = _class_attr("error_mode", "raise")
        class_re_raise = _class_attr("re_raise_on_error", True)
        if isinstance(raw_runtime_config, dict):
            instance.runtime_config = StrategyRuntimeConfig(**raw_runtime_config)
        elif isinstance(raw_runtime_config, StrategyRuntimeConfig):
            instance.runtime_config = StrategyRuntimeConfig(
                portfolio_update_eps=raw_runtime_config.portfolio_update_eps,
                error_mode=raw_runtime_config.error_mode,
                re_raise_on_error=raw_runtime_config.re_raise_on_error,
            )
        else:
            instance.runtime_config = StrategyRuntimeConfig(
                portfolio_update_eps=float(class_portfolio_eps),
                error_mode=cast(
                    Literal["raise", "continue", "legacy"], str(class_error_mode)
                ),
                re_raise_on_error=bool(class_re_raise),
            )
        instance._last_event_type = ""
        instance._notify_emitter = None
        instance._trading_days = []

        # 历史数据配置
        instance._history_depth = 0
        instance.warmup_period = getattr(instance, "warmup_period", 0)

        # 滚动训练配置
        instance._rolling_train_window = 0
        instance._rolling_step = 0
        instance._bar_count = 0
        instance._last_train_bar_count = 0
        instance._symbol_whitelist = None
        instance._symbol_data_warned = set()
        instance._model_configured = False
        instance._start_initialized = False
        instance._ml_validation_lifecycle = False
        instance._ml_model_template = None
        instance._ml_active_model = None
        instance._ml_pending_model = None
        instance._ml_pending_activation_bar = None
        instance._ml_active_window_index = 0
        instance._ml_active_window_start_bar = None
        instance._ml_active_window_end_bar = None
        instance._ml_pending_window_index = 0
        instance._ml_pending_window_start_bar = None
        instance._ml_pending_window_end_bar = None

        # 初始化通常在 __init__ 中的属性，允许子类省略 super().__init__()
        instance.model = None

        # 成本/手数配置单一真源。费率经只读 property 暴露(写入报错, 指向 run_backtest);
        # lot_size 经可写 property 读写(照旧支持策略 __init__ 里赋值)。
        # lot_size 可为 int(全局) 或 Dict[str, int](按标的);
        # 默认 1(美股/加密), A股请设 100。
        instance._cost_config = {
            "commission_policy": {"type": "percent", "value": 0.0},
            "min_commission": 0.0,
            "stamp_tax_rate": 0.0,
            "stamp_tax_schedule": [],
            "transfer_fee_rate": 0.0,
            "lot_size": 1,
        }
        instance._owner_strategy_id = None
        instance._framework_before_trading_done_date = None
        instance._framework_after_trading_done_date = None
        instance._framework_pre_open_done_date = None
        instance._framework_last_portfolio_state = None
        instance._framework_portfolio_dirty = True
        instance._framework_expiry_event_keys = set()
        instance._framework_live_stop_dispatched = False
        instance._framework_in_pre_open_phase = False
        instance._framework_phase = None
        instance._framework_history_cutoff_ns = None
        instance._framework_freq = None  # 数据周期 ("1min"/"1d" 等), 拿不到时 None
        # 运行信息: 交给引擎之前(含 __init__)为空映射, 运行入口开跑前写入
        instance._framework_run_info = EMPTY_RUN_INFO
        # tick/bar 双流的标的(True 为全部): 这些标的的 tick 不推进基础周期指标
        instance._framework_dual_stream = False
        instance._framework_use_previous_account_snapshot = False
        instance._framework_prestart_ctx = None
        instance._framework_live_session = None
        instance._framework_is_live = False
        instance._framework_in_backtest = False
        instance._framework_previous_account_details = None
        instance._framework_emit_previous_portfolio_snapshot = False
        instance._framework_current_callback = None
        instance._framework_current_order = None
        instance._framework_current_trade = None
        instance._framework_cross_section_done_date = None
        instance._framework_cross_section_timers_registered = False
        instance._trading_day_cross_section_timestamps = {}
        instance._oco_groups = {}
        instance._oco_order_to_group = {}
        instance._order_group_members = {}
        instance._use_engine_oco = False
        instance._pending_engine_oco_groups = []
        instance._use_engine_bracket = False
        instance._pending_engine_bracket_plans = []
        instance._pending_brackets = {}
        instance._order_group_seq = 0
        instance._order_group_lock = threading.RLock()
        instance._pending_schedules = []
        instance._pending_daily_timers = []
        instance._pending_periodic_timers = []
        instance._instrument_snapshots = {}
        instance._indicator_recorder = None

        # 参数注入：校验后 frozen 挂到 params。
        # 声明了字段则所有 kwargs 均须经 pydantic 校验（未知字段/越界均拒绝）。
        # 未声明任何字段时这里只建空模型——注意**不是**遗留写法豁免：engine 层的
        # _split_strategy_kwargs 会在调用本构造函数之前就把 kwargs 全部判为
        # unknown 并拒绝/丢弃, 故直接构造(如 MyStrategy(fast=1))与经 run_backtest
        # 传参两条路径行为并不相同。构造函数签名自 0.3.x 起已不是参数入口。
        # __param_model__ 恒存在：基类在类体中显式赋值，子类由 __init_subclass__
        # 覆盖，故此处无需 None 兜底。
        model_cls = cls.__param_model__
        field_names = set(model_cls.model_fields)
        if field_names:
            instance.params = model_cls(**kwargs)
        else:
            instance.params = model_cls()

        return instance

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """初始化（参数已在 __new__ 注入 self.params，此处吞掉多余 kwargs）."""
        self._owner_strategy_id: Optional[str] = None
        # 类是否覆盖了 on_forming_bar: 决定是否维护未收盘帧的过期水位
        self._has_forming_callback = (
            type(self).on_forming_bar is not Strategy.on_forming_bar
        )

    def __getstate__(self) -> Dict[str, Any]:
        """
        Pickle 序列化支持.

        排除运行时上下文 (ctx) 和临时对象 (current_bar, current_tick).
        """
        state = self.__dict__.copy()
        if "ctx" in state:
            del state["ctx"]
        # 开跑前的账户视图同样是引擎对象, 不可 pickle; 恢复时由运行入口重新挂上。
        state.pop("_framework_prestart_ctx", None)
        # 实盘会话句柄与"替换历史已覆盖到哪"都只属于那一次会话。
        state.pop("_framework_live_session", None)
        state.pop("_framework_is_live", None)
        state.pop("_replaced_history_tails", None)
        # 预热序列(及其只读快照)是会话启动时注入的历史行情, 不是策略状态:
        # 不入存档, 也不随 pickle 带到别处; 续跑时由本次运行入口重新挂上。
        state.pop("_preload_events", None)
        state.pop("_preload_bars", None)
        # 运行信息属于"这一次运行", 不是策略状态: 不入存档, 也不随 pickle 带到别处;
        # 续跑与子进程里由运行入口按本次传入的值重新写入。
        state.pop("_framework_run_info", None)
        # 下单前检查同样属于"这一次运行"(且可能是不可 pickle 的闭包): 续跑与子进程里
        # 回到类上的缺省值(没有检查), 由运行入口按本次传入的值重新写入。
        state.pop("_framework_pre_trade_checks", None)
        # 期权访问器只是绑着策略的读取入口, 不是策略状态: 不入存档, 用到时再惰性创建。
        state.pop("_option_api", None)
        # 盘口缓存是行情派生态, 也不入存档: 恢复后首次读取时按当前 tick 重建。
        state.pop("_last_quotes_store", None)
        # 状态存储的绑定只属于那一次实盘会话(内含锁, 不可 pickle)。
        state.pop(STATE_SESSION_ATTR, None)
        if "current_bar" in state:
            del state["current_bar"]
        if "current_tick" in state:
            del state["current_tick"]
        # 实盘 subscribe 转发器: 闭包捕获了 LiveRunner 与行情网关, 不可 pickle
        # (optimize.py 多进程会 pickle 策略), 且属于会话级运行时状态。
        if "_live_subscription_forwarder" in state:
            del state["_live_subscription_forwarder"]
        # 模拟 tick 标记随存档保存: run_from_checkpoint 据此拒绝续跑 simulate_ticks
        # 回测的存档(检查之后复位为 False), run_live 开始前同样复位。
        # 已确保过的历史容量绑着上下文对象(见 strategy_history), 是会话级运行时状态;
        # 续跑时缓冲区按存档恢复、开跑前还会重配容量, 须重新确认。
        if "_history_capacity_ensured" in state:
            del state["_history_capacity_ensured"]
        # 交易日钩子的按交易日去重日期(_framework_*_done_date)随存档保存: 续跑时
        # 同一交易日已触发过的钩子不再触发(引擎侧也会跳过存档时刻之前的生命周期事件)。
        if "_framework_last_portfolio_state" in state:
            del state["_framework_last_portfolio_state"]
        # on_bars 的时间片收集状态持有 Bar 对象, 属会话内派生态。
        if "_bar_slice_state" in state:
            del state["_bar_slice_state"]
        if "_framework_portfolio_dirty" in state:
            del state["_framework_portfolio_dirty"]
        # 实盘收尾标志同属会话内派生态: 续跑是一段新会话, 理应能再收尾一次。
        if "_framework_live_stop_dispatched" in state:
            del state["_framework_live_stop_dispatched"]
        # 派生态(性能短路标志): 恢复时删除, 以强制 ensure_framework_state 重建
        # 被重置字段。_framework_needs_portfolio_update 是按类判定的重写探测缓存,
        # 同属派生态: 若随存档带走, 旧版本算错的 False 会在恢复后继续屏蔽钩子分发。
        for _derived_key in (
            "_framework_state_ready",
            "_framework_needs_portfolio_update",
        ):
            if _derived_key in state:
                del state[_derived_key]
        if "_framework_current_callback" in state:
            del state["_framework_current_callback"]
        if "_framework_current_order" in state:
            del state["_framework_current_order"]
        if "_framework_current_trade" in state:
            del state["_framework_current_trade"]
        if "_indicator_recorder" in state:
            del state["_indicator_recorder"]
        if "_order_group_lock" in state:
            del state["_order_group_lock"]  # RLock 不可 pickle, __setstate__ 重建
        # binding 代理不入库: 记下"哪个属性持有哪条声明的 binding", 恢复时按
        # 属性名重建。不能按声明名 setattr —— self.I() 返回的 binding 由用户
        # 自己赋给任意属性, 声明名与属性名无关, 按声明名会覆盖用户的同名属性。
        # 第三项是 .of(symbol) 固定的标的(未固定为 None)。
        binding_attrs: Dict[str, Tuple[str, Optional[str], Optional[str]]] = {}
        for attr, value in list(state.items()):
            if isinstance(value, IndicatorBinding):
                binding_attrs[attr] = (value._name, None, value._symbol)
                del state[attr]
            elif isinstance(value, IndicatorComponentBinding):
                parent = value._parent
                binding_attrs[attr] = (parent._name, value._name, parent._symbol)
                del state[attr]
        state["_indicator_binding_attrs"] = binding_attrs
        # 消息出口是运行入口挂上的回调(闭包, 不可 pickle): 不入存档。
        state.pop("_notify_emitter", None)
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Pickle 反序列化支持."""
        self.__dict__.update(state)
        # 不入存档(见 __getstate__); 即使旧对象的 state 里带着也丢弃
        self._framework_run_info = EMPTY_RUN_INFO
        # 恢复出来的实例不在任何实盘会话里, 直到再次交给 run_live
        self._framework_is_live = False
        # 消息出口由运行入口重新挂上; 不入存档(见 __getstate__), 恢复后先清空。
        self._notify_emitter = None
        # 不入存档(见 __getstate__); 即使旧对象的 state 里带着也丢弃
        self.__dict__.pop("_framework_pre_trade_checks", None)
        # 注意判 state 而非 self.__dict__: __new__ 已预置 _cost_config 默认,
        # 故必须看"传入 snapshot 是否带 _cost_config"来区分新旧格式。
        if "_cost_config" not in state:
            # 兼容旧 snapshot(费率/lot 曾为裸属性, 无 _cost_config): 迁移进 _cost_config
            self._cost_config = {
                "commission_policy": self.__dict__.pop(
                    "commission_policy", {"type": "percent", "value": 0.0}
                ),
                "min_commission": self.__dict__.pop("min_commission", 0.0),
                "stamp_tax_rate": self.__dict__.pop("stamp_tax_rate", 0.0),
                "stamp_tax_schedule": self.__dict__.pop("stamp_tax_schedule", []),
                "transfer_fee_rate": self.__dict__.pop("transfer_fee_rate", 0.0),
                "lot_size": self.__dict__.pop("lot_size", 1),
            }
            # 旧 snapshot 的 commission_rate 是派生量, 清掉避免遗留死数据
            self.__dict__.pop("commission_rate", None)
        # 兼容旧 snapshot(早于 per-symbol warmup 计数字段落地): 判 state 而非
        # self.__dict__, 因为 __new__ 已经预置了空 _symbol_bar_counts, naive
        # hasattr 永远为真, 只有看"传入 snapshot 是否带这个 key"才能识别出
        # 这是一份旧存档。置位后交给 on_bar_event 首次遇到每个 symbol 时按
        # 实际恢复的历史深度回填(见 strategy_events.py::_next_symbol_warmup_count),
        # 而不是无条件从 0 重新计数, 也不是无条件当作已攒满放行。
        self._symbol_bar_counts_needs_history_backfill = (
            "_symbol_bar_counts" not in state
        )
        self._order_group_lock = threading.RLock()  # RLock 不入 pickle, 恢复时重建
        raw_runtime_config = self.__dict__.pop("runtime_config", None)
        if raw_runtime_config is not None:
            self.runtime_config = raw_runtime_config
        elif "_runtime_config" in self.__dict__:
            self.runtime_config = self.__dict__["_runtime_config"]
        else:
            # 已删除的精确边界开关(旧存档里的实例属性)直接丢弃。
            self.__dict__.pop("enable_precise_day_boundary_hooks", None)
            self.runtime_config = StrategyRuntimeConfig(
                portfolio_update_eps=float(
                    self.__dict__.pop("portfolio_update_eps", 0.0)
                ),
                error_mode=cast(
                    Literal["raise", "continue", "legacy"],
                    str(self.__dict__.pop("error_mode", "raise")),
                ),
                re_raise_on_error=bool(self.__dict__.pop("re_raise_on_error", True)),
            )
        self.ctx = None
        if getattr(self, "execution", None) is None:
            from .execution.sim import SimExecution

            self.execution = SimExecution(self)
        self.current_bar = None
        self.current_tick = None
        self._framework_current_callback = None
        self._framework_current_order = None
        self._framework_current_trade = None
        self._is_restored = True  # 标记为已恢复状态
        self._start_initialized = False
        if not hasattr(self, "_incremental_indicators"):
            self._incremental_indicators = {}
        if not hasattr(self, "_window_subscriptions"):
            self._window_subscriptions = []
        self._window_subscriptions_frozen = False
        if not hasattr(self, "_pending_canceled_order_ids"):
            self._pending_canceled_order_ids = set()
        if not hasattr(self, "_pending_canceled_order_id_queue"):
            self._pending_canceled_order_id_queue = deque()
        if not hasattr(self, "_live_market_data_owner"):
            self._live_market_data_owner = False
        if not hasattr(self, "_warned_live_subscriptions"):
            self._warned_live_subscriptions = set()
        if not hasattr(self, "_oco_groups"):
            self._oco_groups = {}
        if not hasattr(self, "_oco_order_to_group"):
            self._oco_order_to_group = {}
        if not hasattr(self, "_order_group_members"):
            self._order_group_members = {}
        if not hasattr(self, "_use_engine_oco"):
            self._use_engine_oco = False
        if not hasattr(self, "_pending_engine_oco_groups"):
            self._pending_engine_oco_groups = []
        if not hasattr(self, "_use_engine_bracket"):
            self._use_engine_bracket = False
        if not hasattr(self, "_pending_engine_bracket_plans"):
            self._pending_engine_bracket_plans = []
        if not hasattr(self, "_pending_brackets"):
            self._pending_brackets = {}
        if not hasattr(self, "_order_group_seq"):
            self._order_group_seq = 0
        if not hasattr(self, "_pending_schedules"):
            self._pending_schedules = []
        if not hasattr(self, "_pending_daily_timers"):
            self._pending_daily_timers = []
        if not hasattr(self, "_pending_periodic_timers"):
            self._pending_periodic_timers = []
        if not hasattr(self, "_instrument_snapshots"):
            self._instrument_snapshots = {}
        self._indicator_recorder = None
        if not hasattr(self, "_ml_validation_lifecycle"):
            self._ml_validation_lifecycle = False
        if not hasattr(self, "_ml_model_template"):
            self._ml_model_template = None
        if not hasattr(self, "_ml_active_model"):
            self._ml_active_model = None
        if not hasattr(self, "_ml_pending_model"):
            self._ml_pending_model = None
        if not hasattr(self, "_ml_pending_activation_bar"):
            self._ml_pending_activation_bar = None
        if not hasattr(self, "_ml_active_window_index"):
            self._ml_active_window_index = 0
        if not hasattr(self, "_ml_active_window_start_bar"):
            self._ml_active_window_start_bar = None
        if not hasattr(self, "_ml_active_window_end_bar"):
            self._ml_active_window_end_bar = None
        if not hasattr(self, "_ml_pending_window_index"):
            self._ml_pending_window_index = 0
        if not hasattr(self, "_ml_pending_window_start_bar"):
            self._ml_pending_window_start_bar = None
        if not hasattr(self, "_ml_pending_window_end_bar"):
            self._ml_pending_window_end_bar = None
        if not hasattr(self, "_last_train_bar_count"):
            self._last_train_bar_count = 0
        binding_attrs = self.__dict__.pop("_indicator_binding_attrs", None)
        if isinstance(binding_attrs, dict):
            for attr, entry in binding_attrs.items():
                # 旧存档是 (声明名, 分量) 两项, 没有固定标的
                decl_name, component = entry[0], entry[1]
                pinned = entry[2] if len(entry) > 2 else None
                binding = IndicatorBinding(self, decl_name, pinned)
                setattr(
                    self,
                    attr,
                    binding if component is None else getattr(binding, component),
                )
        # 早于本字段的旧存档: 退回按声明名重建(那时 register_* 就是按名 setattr 的)
        elif binding_attrs is None:
            for name in list(getattr(self, "_incremental_indicators", {}).keys()):
                if not hasattr(self, name):
                    setattr(self, name, IndicatorBinding(self, name))
        _ensure_framework_state_impl(self)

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
    def symbol(self) -> str:
        """获取当前正在处理的标的代码 (Proxy to current_bar/tick)."""
        return self._resolve_symbol(None)

    @property
    def trading_day(self) -> Optional[dt.date]:
        """当前时刻所属的交易日（``datetime.date``）.

        - 盘中：本交易日；夜盘属下一交易日（如周五 21:30 属下周一）。
        - 收盘后至下一交易日开盘前（如 15:30 的定时器、次日 09:00 的定时器）：
          属下一交易日，与风控（每日亏损、风险预算）的交易日口径一致；查询本身
          不会开日。
        - 首个交易日开盘前（首日盘前定时器）：按交易日历求当前时刻所属交易日。
        - 尚无上下文（如 ``on_start`` 中、运行开始之前）时为 None。
        """
        if self.ctx is None:
            return None
        return getattr(self.ctx, "trading_day", None)

    def session_of(self, symbol: Optional[str] = None) -> TradingSession:
        """品种此刻的交易时段.

        与撮合同口径：本时间片已解析的优先；否则在 bar 回调中按当前 bar 的区间解析
        （假定同周期，如日线上查另一只股票得连续竞价），在定时器等其他回调中按当前
        时刻解析。``symbol`` 为空时即当前事件的时段 ``ctx.session``。回测与实盘同口径。

        :param symbol: 标的代码；不传时取当前事件的时段
        :return: 交易时段
        """
        if self.ctx is None:
            raise RuntimeError(
                "session_of 只能在回测/实盘运行期间调用（如 on_bar、on_timer 中）"
            )
        if symbol is None:
            return self.ctx.session
        return self.ctx.session_of(symbol)

    def is_market_open(
        self, symbol: Optional[str] = None, include_auction: bool = False
    ) -> bool:
        """品种此刻是否处于连续竞价.

        :param symbol: 标的代码；不传时取当前事件的时段
        :param include_auction: 为 True 时集合竞价（含竞价后等待开盘、收盘集合竞价）
            也算开市
        :return: 是否开市
        """
        session = self.session_of(symbol)
        if session == TradingSession.Continuous:
            return True
        return include_auction and session in (
            TradingSession.OpeningAuction,
            TradingSession.AuctionHold,
            TradingSession.ClosingAuction,
        )

    @property
    def close(self) -> float:
        """获取当前最新价 (Close 或 LastPrice)."""
        if self.current_bar:
            return self.current_bar.close
        elif self.current_tick:
            return self.current_tick.price
        return 0.0

    @property
    def open(self) -> float:
        """获取当前开盘价 (仅 Bar 模式有效)."""
        if self.current_bar:
            return self.current_bar.open
        return 0.0

    @property
    def high(self) -> float:
        """获取当前最高价 (仅 Bar 模式有效)."""
        if self.current_bar:
            return self.current_bar.high
        return 0.0

    @property
    def low(self) -> float:
        """获取当前最低价 (仅 Bar 模式有效)."""
        if self.current_bar:
            return self.current_bar.low
        return 0.0

    @property
    def volume(self) -> float:
        """获取当前成交量."""
        if self.current_bar:
            return self.current_bar.volume
        elif self.current_tick:
            return self.current_tick.volume
        return 0.0

    def schedule(
        self, trigger_time: Union[str, dt.datetime, pd.Timestamp], payload: str
    ) -> None:
        """
        注册单次定时任务 (Simplified).

        :param trigger_time: 触发时间 (支持 "2023-01-01 14:55:00", datetime, Timestamp)
        :param payload: 回调标识
        """
        _schedule_impl(self, trigger_time, payload)

    def schedule_daily(self, time_str: str, payload: str) -> None:
        """
        注册每日定时任务 (Daily Timer).

        交易日历上的每个交易日在 ``time_str`` 时点触发一次 :meth:`on_timer` 回调,
        回测与实盘同一语义: 回测在数据覆盖范围内(首个～最后一个数据交易日)的
        日历交易日逐日预登记, 区间内没有行情的交易日也触发, 非交易日不触发;
        实盘只登记下一次, 触发后按会话交易日历(``ctx.next_trading_day``)重排。
        未配置 ``trading_calendar`` 时按在用时段表的缺省日历: 中国市场为工作日;
        ALWAYS_OPEN(非中国时区的缺省)每天都算交易日——回测只取有行情的日子,
        实盘周末也会触发并告警一次, 美股等请传 ``trading_calendar``。

        首日规则: 在 :meth:`on_start` 里登记的任务延后到首个行情事件(或首个用户
        定时器)才登记, 早于该时刻的时点跳过(回测中盘前等生命周期事件不算), 例如
        首根 bar 在 09:31 时首日 09:25 的任务不触发。实盘在生命周期事件上也登记(前提是
        重写了 on_pre_open/on_before_trading/on_after_trading 之一, 或会话开启了
        ``run_live(history_refresh="pre_open")``; 否则生命周期事件不派发, 任务仍在
        首个行情事件登记)。

        提示: 若目的是横截面/定期调仓, 优先使用 :meth:`on_cross_section` ——
        它由框架托管、成交时序对齐; ``schedule_daily`` + :meth:`on_timer`
        面向通用自定义时点任务。

        :param time_str: 时间字符串 (例如 "14:55:00")
        :param payload: 回调标识
        """
        _schedule_daily_impl(self, time_str, payload)

    def schedule_weekly(self, time_str: str, payload: str) -> None:
        """
        注册每周定时任务 (Weekly Timer).

        在每个 ISO 周的**首个交易日**(按交易日历; 周一休市则顺延到该周首个
        交易日)的 ``time_str`` 时点触发一次 :meth:`on_timer`。回测与实盘同一语义,
        登记与首日规则同 :meth:`schedule_daily`; 实盘触发后重排到下周首个交易日。

        首周口径: 回测的交易日只取数据覆盖范围, 首周被截断——在该周落在数据范围内的
        首个交易日触发(例如数据从周三开始, 首周在周三触发)。实盘启动时, 若本周首个
        交易日的 ``time_str`` 已过, 从下一个首个交易日尚未过去的周开始触发, 本周不补。

        :param time_str: 时间字符串 (例如 "09:30:00")
        :param payload: 回调标识
        """
        _schedule_weekly_impl(self, time_str, payload)

    def schedule_monthly(self, time_str: str, payload: str) -> None:
        """
        注册每月定时任务 (Monthly Timer).

        在每个自然月的**首个交易日**(按交易日历)的 ``time_str`` 时点触发一次
        :meth:`on_timer`。回测与实盘同一语义, 登记与首日规则同
        :meth:`schedule_daily`; 实盘触发后重排到下月首个交易日。需要月末/偏移等
        非常规节奏时, 请在回测中改用 :meth:`schedule` + :attr:`trading_days` 自行枚举。

        首月口径: 回测的交易日只取数据覆盖范围, 首月被截断——在该月落在数据范围内的
        首个交易日触发(例如数据从 15 日开始, 首月在 15 日所在交易日触发)。实盘启动
        时, 若本月首个交易日的 ``time_str`` 已过, 从下一个首个交易日尚未过去的月开始
        触发, 本月不补。

        :param time_str: 时间字符串 (例如 "09:30:00")
        :param payload: 回调标识
        """
        _schedule_monthly_impl(self, time_str, payload)

    @property
    def trading_days(self) -> "List[pd.Timestamp]":
        """引擎已知的交易日序列(只读).

        回测下为数据覆盖范围内(首个～最后一个数据交易日)的交易日历交易日,
        含区间内无行情的交易日, 夜盘 bar 归下一交易日; 可用于在 :meth:`schedule`
        上自定义节奏。实盘为空列表(交易日历按 ``ctx.is_trading_day`` /
        ``ctx.next_trading_day`` 逐日查询)。
        """
        return list(self._trading_days)

    def nth_trading_day_of_month(self, n: int) -> "List[pd.Timestamp]":
        """每个自然月的第 n 个交易日(n 从 1 开始; 该月不足 n 个则跳过).

        基于 :attr:`trading_days`(交易日历交易日, 仅回测有值; 首尾月份只含数据
        覆盖范围内的交易日)。

        便于在 :meth:`schedule` 上表达非常规节奏, 例如::

            for day in self.nth_trading_day_of_month(1):
                self.schedule(day.replace(hour=9, minute=30), "rebalance")
        """
        return _nth_per_group_impl(
            self._trading_days, lambda d: (d.year, d.month), n, from_end=False
        )

    def nth_last_trading_day_of_month(self, n: int) -> "List[pd.Timestamp]":
        """每个自然月的倒数第 n 个交易日(n 从 1 开始; 该月不足 n 个则跳过)."""
        return _nth_per_group_impl(
            self._trading_days, lambda d: (d.year, d.month), n, from_end=True
        )

    def nth_trading_day_of_week(self, n: int) -> "List[pd.Timestamp]":
        """每个 ISO 周的第 n 个交易日(n 从 1 开始; 该周不足 n 个则跳过)."""
        return _nth_per_group_impl(
            self._trading_days,
            lambda d: (d.isocalendar()[0], d.isocalendar()[1]),
            n,
            from_end=False,
        )

    def to_local_time(self, timestamp: int) -> pd.Timestamp:
        """
        将 UTC 纳秒时间戳转换为本地时间 (Timestamp).

        :param timestamp: UTC 纳秒时间戳 (int64)
        :return: 本地时间 (pd.Timestamp)
        """
        return _to_local_time_impl(self, timestamp)

    def format_time(self, timestamp: int, fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
        """
        将 UTC 纳秒时间戳格式化为本地时间字符串.

        :param timestamp: UTC 纳秒时间戳 (int64)
        :param fmt: 时间格式字符串
        :return: 格式化后的时间字符串
        """
        return _format_time_impl(self, timestamp, fmt)

    @property
    def board_rules(self) -> Any:
        """本次运行生效的申报数量 / 交易状态规则对象（已废弃别名）.

        已废弃：改用 :attr:`market_rules_resolver`；保留到 Task 9 迁移完成.
        """
        return self._board_rules_resolver

    @property
    def market_rules(self) -> Any:
        """本次运行生效的运行级市场规则配置 (``MarketRulesConfig``)."""
        return self._market_rules_config

    @property
    def market_rules_resolver(self) -> Any:
        """本次运行生效的每日状态与数量规则解析器."""
        if self._market_rules_resolver is not None:
            return self._market_rules_resolver
        return self._board_rules_resolver

    @property
    def now(self) -> Optional[pd.Timestamp]:
        """
        获取当前回测时间的本地时间表示.

        如果当前没有 Bar 或 Tick，则返回 None.
        """
        return _now_impl(self)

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

    def set_history_depth(self, depth: int) -> None:
        """
        设置历史数据回溯长度.

        :param depth: 保留的 Bar 数量 (0 表示不保留)
        """
        _set_history_depth_impl(self, depth)

    def set_rolling_window(self, train_window: int, step: int) -> None:
        """
        设置滚动训练窗口参数.

        :param train_window: 训练数据长度 (Bars)
        :param step: 滚动步长 (每隔多少个 Bar 触发一次训练)
        """
        _set_rolling_window_impl(self, train_window, step)

    def get_history(
        self,
        count: int,
        symbol: Optional[str] = None,
        field: str = "close",
        freq: Optional[str] = None,
    ) -> np.ndarray:
        """
        获取历史数据 (类似 Zipline data.history).

        :param count: 获取的数据长度 (必须 <= history_depth)
        :param symbol: 标的代码 (默认当前 Bar 的 symbol)
        :param field: 字段名 (open, high, low, close, volume)
        :param freq: 粒度, ``'tick'`` / ``'bar'`` / ``None``。同一 symbol 若
            同时存在 bar 与 tick 两条历史序列, 省略 freq 会报错, 要求显式指定
            (不静默选一条); freq='tick' 时 field 只支持 price/close/volume。
        :return: Numpy 数组
        """
        return _get_history_impl(self, count, symbol, field, freq)

    def get_history_map(
        self,
        count: int,
        symbols: Union[str, List[str], Tuple[str, ...], set[str]],
        field: str = "close",
        freq: Optional[str] = None,
    ) -> Dict[str, np.ndarray]:
        """
        批量获取多个标的的历史数据.

        :param count: 获取的数据长度
        :param symbols: 标的代码或标的列表
        :param field: 字段名 (open, high, low, close, volume)
        :param freq: 粒度, ``'tick'`` / ``'bar'`` / ``None``。同一 symbol 若
            同时存在 bar 与 tick 两条历史序列, 省略 freq 会报错, 要求显式指定
            (不静默选一条); freq='tick' 时 field 只支持 price/close/volume。
        :return: {symbol: np.ndarray}
        """
        normalized = self._normalize_indicator_symbols(symbols)
        if normalized is None:
            raise ValueError("symbols cannot be None")
        normalized_symbols = sorted(normalized)
        history_map: Dict[str, np.ndarray] = {}
        for symbol in normalized_symbols:
            # freq 只在显式指定时才透传, 兼容子类覆写 get_history 沿用旧 3
            # 参签名(不接受 freq)的既有用法。
            history_kwargs: Dict[str, Any] = {
                "count": count,
                "symbol": symbol,
                "field": field,
            }
            if freq is not None:
                history_kwargs["freq"] = freq
            history_map[symbol] = self.get_history(**history_kwargs)
        return history_map

    def rebalance_to_topn(
        self,
        scores: Dict[str, float],
        top_n: int,
        *,
        weight_mode: Literal["equal", "score"] = "equal",
        long_only: bool = True,
        min_score: Optional[float] = None,
        liquidate_unmentioned: bool = True,
        allow_leverage: bool = False,
        rebalance_tolerance: float = 0.0,
        **kwargs: Any,
    ) -> List[str]:
        """
        根据打分结果选取 TopN 并执行调仓.

        :param scores: 打分字典 {symbol: score}
        :param top_n: 选取数量
        :param weight_mode: 权重模式，"equal" 为等权，"score" 为按分数归一化
        :param long_only: 是否仅允许做多（默认仅保留正分）
        :param min_score: 最低分数阈值（None 时 long_only=True 默认阈值为 0）
        :param liquidate_unmentioned: 是否清仓未入选标的
        :param allow_leverage: 是否允许总权重超过 1.0
        :param rebalance_tolerance: 调仓容忍阈值（按组合市值比例）
        :param kwargs: 透传到 rebalance_weights 的下单参数
        :return: 入选标的列表（按分数从高到低）
        """
        if top_n <= 0:
            raise ValueError("top_n must be greater than 0")
        if weight_mode not in {"equal", "score"}:
            raise ValueError("weight_mode must be one of: equal, score")

        if not scores:
            if liquidate_unmentioned:
                self.rebalance_weights(
                    target_weights={},
                    liquidate_unmentioned=True,
                    allow_leverage=allow_leverage,
                    rebalance_tolerance=rebalance_tolerance,
                    **kwargs,
                )
            return []

        ranking = sorted(
            scores.items(),
            key=lambda item: (-float(item[1]), str(item[0])),
        )
        threshold = min_score
        if threshold is None and long_only:
            threshold = 0.0

        selected: List[str] = []
        for symbol, score in ranking:
            if threshold is not None and score < threshold:
                continue
            selected.append(symbol)
            if len(selected) >= top_n:
                break

        if not selected:
            if liquidate_unmentioned:
                self.rebalance_weights(
                    target_weights={},
                    liquidate_unmentioned=True,
                    allow_leverage=allow_leverage,
                    rebalance_tolerance=rebalance_tolerance,
                    **kwargs,
                )
            return []

        target_weights: Dict[str, float]
        if weight_mode == "equal":
            target_weight = 1.0 / float(len(selected))
            target_weights = {symbol: target_weight for symbol in selected}
        else:
            clipped_scores = {
                symbol: max(float(scores[symbol]), 0.0) for symbol in selected
            }
            score_sum = float(sum(clipped_scores.values()))
            if score_sum <= 0:
                target_weight = 1.0 / float(len(selected))
                target_weights = {symbol: target_weight for symbol in selected}
            else:
                target_weights = {
                    symbol: clipped_scores[symbol] / score_sum for symbol in selected
                }
        self.rebalance_weights(
            target_weights=target_weights,
            liquidate_unmentioned=liquidate_unmentioned,
            allow_leverage=allow_leverage,
            rebalance_tolerance=rebalance_tolerance,
            **kwargs,
        )
        return selected

    def get_history_multi(
        self,
        count: int,
        symbol: Optional[str] = None,
        fields: Tuple[str, ...] = ("open", "high", "low", "close", "volume"),
        freq: Optional[str] = None,
    ) -> Dict[str, np.ndarray]:
        """
        批量获取多个字段的历史数据 (单次跨界).

        行为等价于对每个字段分别调用 get_history, 但只锁一次 Rust 缓冲、
        只跨一次 FFI 边界, 用于降低 get_history_df / 滚动训练等多字段场景的开销.

        :param count: 获取的数据长度 (必须 <= history_depth)
        :param symbol: 标的代码 (默认当前 Bar 的 symbol)
        :param fields: 字段名列表 (open/high/low/close/volume 或额外数值字段)
        :param freq: 粒度, ``'tick'`` / ``'bar'`` / ``None``。同一 symbol 若
            同时存在 bar 与 tick 两条历史序列, 省略 freq 会报错, 要求显式指定
            (不静默选一条); freq='tick' 时 fields 只支持 price/close/volume,
            含 open/high/low 会报错。
        :return: {field: np.ndarray}, 按 fields 顺序建键
        """
        # freq 只在显式指定时才透传, 兼容子类覆写本方法沿用旧签名(不接受
        # freq)的既有用法, 与 get_history_map 的处理方式一致。
        call_kwargs: Dict[str, Any] = {
            "count": count,
            "symbol": symbol,
            "fields": fields,
        }
        if freq is not None:
            call_kwargs["freq"] = freq
        return _get_history_multi_impl(self, **call_kwargs)

    def get_history_df(
        self,
        count: int,
        symbol: Optional[str] = None,
        freq: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        获取历史数据 DataFrame (Open, High, Low, Close, Volume).

        :param count: 数据长度
        :param symbol: 标的代码
        :param freq: 粒度, ``'tick'`` / ``'bar'`` / ``None``。同一 symbol 若
            同时存在 bar 与 tick 两条历史序列, 省略 freq 会报错, 要求显式指定
            (不静默选一条)。默认取的 OHLCV 五个字段在 ``freq='tick'`` 下必然
            报错(tick 没有 open/high/low), 如需成交价序列请改用
            ``get_history(freq='tick', field='price')`` 或 ``field='close'``。
        :return: pd.DataFrame
        """
        # 同 get_history_multi: 仅在显式指定时透传 freq, 兼容旧签名覆写。
        call_kwargs: Dict[str, Any] = {"count": count, "symbol": symbol}
        if freq is not None:
            call_kwargs["freq"] = freq
        return _get_history_df_impl(self, **call_kwargs)

    def replace_history(self, data: Any) -> None:
        """
        实盘会话运行中替换指定标的的历史, 并重建相关指标.

        前复权口径下, 除权除息后整段历史被重算, 常驻进程里的历史缓冲与
        ``self.I()`` 指标还停在旧口径; 调用本方法换成新口径, 不必重启进程。

        对 ``data`` 里出现的每个标的: 基础周期历史清空后按新数据重灌; 多周期窗口
        历史(``subscribe_bars`` 订阅的周期)与正在形成的窗口由新数据重新聚合(启动
        时用日线预热过的日线、周线、月线窗口, 新数据之前的那段由会话保留的日线重建);
        会话内**所有**策略实例(主策略、各槽位策略、``indicators=`` 的指标脚本)
        里与它有关的 ``self.I()`` 指标换成全新状态的实例, 再按新历史逐根推进;
        warmup 计数改为新基础 bar 的根数。返回后 ``get_history`` /
        ``current_window`` 即为新数据。其余标的、tick 历史不受影响。

        不触发 ``on_bar`` / ``on_tick`` / ``on_bars`` / ``on_window_bar``, 不撮合,
        不动账户、持仓与订单, 不重跑 ``on_start``。回放产出的指标点带
        ``phase="preload"``。

        推荐在 ``on_pre_open`` 里调用; 盘中也可以, 但替换瞬间指标会跳变。限制:
        已有持仓按历史最高、最低价统计过的最大浮盈、浮亏不重算; 策略自己缓存的
        历史与手写的指标状态需自行处理; 不适用于后复权(最新价不是真实价格);
        tick 与 bar 同开时只换 bar 一侧。

        :param data: 新的历史, 形态与 ``run_live(preload_history=)`` 相同:
            ``{symbol: DataFrame}``、带 symbol 列的 ``DataFrame`` 或 ``list[Bar]``。
            不在本会话订阅集里的标的逐条告警后忽略, 晚于当前时刻的行裁掉。
        :raises RuntimeError: 在回测里调用; 在策略回调之外调用(``__init__``、
            ``on_start`` 里还没有引擎上下文); 直接传实例声明的指标没有留下初始
            状态、无法重建(请改用 ``self.I(factory=...)``)
        :raises ValueError: 一个标的都对不上, 或规范化后没有可用数据
        """
        _replace_history_impl(self, data)

    def get_rolling_data(
        self,
        length: Optional[int] = None,
        symbol: Optional[str] = None,
        freq: Optional[str] = None,
    ) -> tuple[pd.DataFrame, Optional[pd.Series]]:
        """
        获取滚动训练数据.

        :param length: 数据长度 (默认使用 set_rolling_window 设置的 train_window)
        :param symbol: 标的代码
        :param freq: 粒度, ``'tick'`` / ``'bar'`` / ``None``, 透传给
            get_history_df; 语义与限制同上。
        :return: (X, y) 默认为 (DataFrame, None)
        """
        # 同上: 仅在显式指定时透传 freq, 兼容旧签名覆写。
        call_kwargs: Dict[str, Any] = {"length": length, "symbol": symbol}
        if freq is not None:
            call_kwargs["freq"] = freq
        return _get_rolling_data_impl(self, **call_kwargs)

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

    def I(  # noqa: E743 单字母方法名是刻意的: 对标 backtesting.py 的 self.I()
        self,
        indicator: Any = None,
        *,
        source: str = "close",
        input_mode: str = "source",
        symbols: Optional[Union[str, List[str], Tuple[str, ...], set[str]]] = None,
        freq: Optional[str] = None,
        warmup_bars: int = 0,
        lookback: int = DEFAULT_LOOKBACK,
        name: Optional[str] = None,
        factory: Optional[Callable[[], Any]] = None,
        outputs: Optional[Tuple[str, ...]] = None,
        plot: Optional[bool] = None,
        pane: Optional[int] = None,
        render_type: Optional[str] = None,
        color: Optional[str] = None,
        label: Optional[str] = None,
        unit: Optional[str] = None,
        precision: Optional[int] = None,
        reference_lines: Optional[list[Dict[str, Any]]] = None,
        scale_group: Optional[str] = None,
        intrabar: Optional[bool] = None,
    ) -> IndicatorBinding:
        """声明一个指标: 自动增量更新 + 序列回溯.

        对标 TradingView Pine Script 的 ``ta.*``。返回的绑定对象支持
        ``ind[0]``(当前 bar)/``ind[1]``(上一根) 回溯, 越界返回 ``None``。

        ``self.params`` 在 ``__new__`` 里就已注入, ``__init__`` 与 ``on_start``
        都能声明参数化指标(``optimize.py`` 要扫的那些), 推荐 ``on_start``: 热启动
        恢复会重跑 ``on_start`` 而不重跑 ``__init__``, 且引擎上下文在 ``on_start``
        才就绪。``subscribe_bars`` 仍只能在 ``__init__``, 本方法的 ``freq=`` 校验
        该周期已订阅。

        画不画由脚本类型决定: 在 ``aq.Indicator`` 指标脚本里默认画(位置由类定义行
        ``overlay`` 决定: True 主图, False 本脚本附图 1), 在 ``aq.Strategy`` 里默认
        不画——策略里的指标多用于判断, 且实盘 sink 每点一个事件, 全开会淹没前端。
        ``plot=True/False`` 显式覆盖; ``pane``/``color`` 等只决定画在哪、长什么样。
        未就绪(值为 ``None``/``NaN``)的点不上报——Pine 预热期是 ``na``。

        :param indicator: 指标实例, 需有 ``update()``; 与 ``factory`` 二选一
        :param factory: 多标的场景下的指标工厂, 每个 symbol 造一个独立实例
        :param lookback: 回溯缓冲深度, 有界(实盘是无限流)
        :param name: 指标标识, 省略时按指标类名自动生成
        :param plot: 是否自动上报绘图点; ``None`` 表示按脚本类型取默认
        :param pane: 0 主图, >=1 本脚本内的附图编号; ``None`` 按脚本类型取默认
        :param intrabar: bar 未闭合期间是否试算临时值(对齐 Pine 的 realtime bar):
            有临时值时 ``[0]`` 是它、``[1]`` 是上一根已确认, ``binding.confirmed``
            告知当前 ``[0]`` 是否已确认; 流事件带 ``confirmed=false``。窗口周期
            指标(``freq=``)在每根基础 bar 上用未闭合窗口快照试算; 基础周期指标在
            每笔 tick 上用形成中的 bar 试算——此时 **tick 不再 update() 它**,
            只有 bar 闭合才推进状态。行情源经 ``DataFeed.add_forming_bar`` 推来
            未收盘 K 线时(bar 驱动的实盘会话), 基础周期指标同样在它上面试算。
            关闭时: tick/bar 双流的标的上基础
            周期指标只由 bar 推进(tick 不 update); 纯 tick 会话(无 bar)里 tick
            照旧 update, 纯 tick 策略依赖此行为。
            省略(``None``)时按脚本类型取默认: ``aq.Strategy`` 里关闭;
            ``aq.Indicator`` 指标脚本里, 基础周期的增量指标开启(``on_bar`` 里读到的
            仍是确认值), 窗口周期指标与预计算指标关闭。由默认值开启的只在真实行情上
            试算: 纯 tick 会话里 tick 照旧 update, ``simulate_ticks`` 的模拟 tick 上
            不试算; 要在这两种场合试算或关闭默认, 显式传 ``True``/``False``。
        :return: 可下标回溯的绑定代理
        """
        freq_label: Optional[str] = None
        if freq is not None:
            from .strategy_window import parse_window_freq, window_freqs

            freq_label, _ = parse_window_freq(freq)
            if freq_label not in window_freqs(self):
                raise ValueError(
                    f"I(freq={freq!r}) 未订阅该周期, "
                    f"请先在 __init__ 里 subscribe_bars({freq_label!r})"
                )
        # 只归一一次: outputs 可能是生成器, 多次遍历会读到空
        outs: Optional[Tuple[str, ...]] = (
            None if outputs is None else tuple(str(o) for o in outputs)
        )
        candle = str(render_type or "").strip().lower() == "candle"
        if candle and (
            outs is None
            or len(outs) != len(CANDLE_ROLES)
            or set(outs) != set(CANDLE_ROLES)
        ):
            raise ValueError(
                f"I(render_type='candle') 要求 outputs 恰好是 "
                f"{CANDLE_ROLES!r} 这四个(顺序不限), 收到 outputs={outs!r}"
            )
        indicator_name = self._resolve_indicator_name(name, indicator, factory)
        self._claim_indicator_name(indicator_name, indicator, factory)
        # warm start 恢复: 声明照旧执行(on_start 会重跑), 但不能覆盖已恢复的
        # 指标状态, 否则预热白做。
        if self.is_restored and indicator_name in self._incremental_indicators:
            restored = self._incremental_indicators[indicator_name]
            if (
                indicator is not None
                and getattr(self, "_live_market_data_owner", False)
                and isinstance(restored, IndicatorDeclaration)
                and restored.factory is None
                and not restored.precomputed
            ):
                # 存档里的实例带着状态; 这次重跑声明传进来的新实例没人用, 正好
                # 留作初始状态副本, 供 replace_history 重建。
                restored.pristine = indicator
            return IndicatorBinding(self, indicator_name)
        self._check_candle_key_collision(indicator_name, outs, candle)
        if indicator is not None and factory is not None:
            raise ValueError("indicator and factory cannot both be provided")
        if indicator is None and factory is None:
            raise ValueError("indicator or factory is required")
        spare_instance: Any = None
        if factory is not None:
            # 先造一个实例看类型: 纯预计算指标(PrecomputedIndicator 且没有自己
            # 实现 update)自己按标的缓存整段结果, 天然多标的, 按直接传实例处理
            # ——否则会被当成增量指标, 每根 bar 调 update() 抛 NotImplementedError
            # (#434)。继承它又实现了 update() 的类(examples/60)一直按增量用,
            # 保持不变。增量指标把这个实例留给第一个标的, factory 不多调用一次。
            from .precomputed import PrecomputedIndicator as _Precomputed

            probe = factory()
            if (
                isinstance(probe, _Precomputed)
                and type(probe).update is _Precomputed.update
            ):
                indicator, factory = probe, None
            else:
                spare_instance = probe
        if int(warmup_bars) < 0:
            raise ValueError("warmup_bars must be >= 0")
        if int(lookback) < 1:
            raise ValueError("lookback must be >= 1")
        source_key = str(source).strip().lower()
        # 分派: 有 update() 走增量, 是 PrecomputedIndicator 走向量化预计算。删掉
        # 原先的互斥模式开关后, 两者可在同一个策略里共存。
        # 局部导入避免与 precomputed.py 的循环依赖(该模块顶层只在 TYPE_CHECKING
        # 下导入 PrecomputedIndicator, 运行期拿不到)。
        from .precomputed import PrecomputedIndicator

        is_precomputed = isinstance(indicator, PrecomputedIndicator)
        if is_precomputed and getattr(self, "_live_market_data_owner", False):
            # 实盘没有完整的历史 DataFrame, _prepare_indicators 永远不会跑,
            # get_value 恒 NaN —— 静默返回是最坏的失败方式(用户以为策略在正常
            # 运行)。run_live 装配时已打上 _live_market_data_owner 标记。
            raise ValueError(
                "实盘不支持向量化预计算指标 "
                "self.I(PrecomputedIndicator(...)): 实盘没有完整的"
                "历史 DataFrame。请改用增量指标, 如 self.I(aq.SMA(20), ...)"
            )
        if intrabar and is_precomputed:
            raise ValueError(
                "I(intrabar=True) 不支持向量化预计算指标: 它没有可试算的增量状态"
            )
        if is_precomputed and int(warmup_bars) > 0:
            raise ValueError(
                "I(warmup_bars=) 对向量化预计算指标无意义: 它在数据加载后整段算完, "
                "没有需要预热的增量状态"
            )
        cls = type(self)
        resolved_intrabar, intrabar_implicit = resolve_intrabar_default(
            is_indicator_script=bool(cls._aq_is_indicator_script),
            intrabar=intrabar,
            base_freq=freq_label is None,
            precomputed=is_precomputed,
        )
        if resolved_intrabar and freq_label is None:
            self._has_base_intrabar = True
        if is_precomputed:
            if freq_label is not None:
                raise ValueError(
                    "I(freq=) 不支持向量化预计算指标: 预计算按基础数据整段计算, "
                    "窗口周期请改用增量指标(有 update() 的对象)"
                )
            self._precomputed_indicators.append(indicator)
        resolved_plot, resolved_pane = resolve_plot_defaults(
            is_indicator_script=bool(cls._aq_is_indicator_script),
            overlay=bool(getattr(cls, "_aq_overlay", False)),
            plot=plot,
            pane=pane,
        )
        self._incremental_indicators[indicator_name] = IndicatorDeclaration(
            source=source_key,
            symbols=self._normalize_indicator_symbols(symbols),
            input_mode=self._normalize_incremental_input_mode(source_key, input_mode),
            warmup_bars=int(warmup_bars),
            factory=factory,
            base_indicator=indicator,
            spare_instance=spare_instance,
            freq=freq_label,
            lookback=int(lookback),
            precomputed=is_precomputed,
            intrabar=resolved_intrabar,
            intrabar_implicit=intrabar_implicit,
            outputs=outs,
            plot=resolved_plot,
            pane=resolved_pane,
            render_type=(
                "candle"
                if candle
                else ("line" if render_type is None else str(render_type))
            ),
            color=color,
            label=label,
            unit=unit,
            precision=precision,
            reference_lines=reference_lines,
            scale_group=scale_group,
        )
        if getattr(self, "_live_market_data_owner", False):
            # 只在实盘留一份初始状态, replace_history 重建指标时用(__init__ 里的
            # 声明早于实盘标记, 由 runner 在装配时补留)。回测、网格搜索不留: 那里
            # 用不到, 而自写指标的复制可能很贵。
            self._incremental_indicators[indicator_name].capture_pristine(self)
        recorder = getattr(self, "_indicator_recorder", None)
        if resolved_plot and recorder is not None:
            # 挂载后的声明(如 on_start 里)即时登记, 让实时流在第一个点之前
            # 就知道同名冲突; 挂载前(__init__)的声明由挂载点补登。
            declare_plotted_indicators(self, recorder, [indicator_name])
        return IndicatorBinding(self, indicator_name)

    def _check_candle_key_collision(
        self, name: str, outs: Optional[Tuple[str, ...]], candle: bool
    ) -> None:
        """同一 owner 内, candle 分量键不能与其他声明的上报键重名(先后顺序都查).

        否则 ``ha.open`` 这条普通线和 candle 组 ``ha`` 的 open 分量会落到同一个
        ``(owner, indicator_key)`` 定义上, 前端拼 K 线时混进别的指标的点。

        :raises ValueError: 重名
        """
        if outs:
            new_keys = {f"{name}.{out}" for out in outs}
        else:
            new_keys = {name}
        for other_name, other in self._incremental_indicators.items():
            if other_name == name:
                continue  # 同名重声明是覆盖, 不是撞键
            other_candle = other.render_type == "candle"
            if not (candle or other_candle):
                continue
            other_keys = {entry.key for entry in other.report_entries(other_name, None)}
            clash = sorted(new_keys & other_keys)
            if clash:
                group = name if candle else other_name
                raise ValueError(
                    f"I(name={name!r}) 的上报键 {clash!r} 与本策略 candle 指标 "
                    f"{group!r} 的分量键重名; 请换一个 name"
                )

    def _claim_indicator_name(
        self, indicator_name: str, indicator: Any, factory: Optional[Callable[[], Any]]
    ) -> None:
        """登记本轮声明的指标名, 同一轮里第二次出现则报错.

        "一轮"指首跑的 ``__init__`` + ``on_start``, 或 warm start 恢复时重跑的
        那一遍 ``on_start``(``_on_start_internal`` 在恢复开始时清空登记)。
        不能用 ``_incremental_indicators`` 的键判断: 恢复时字典里本来就有首跑
        的声明, 重跑 ``on_start`` 的同名声明是合法的。
        """
        declared: Dict[str, str] = self.__dict__.setdefault(
            "_declared_indicator_names", {}
        )
        if indicator is not None:
            kind = type(indicator).__name__
        else:
            kind = str(getattr(factory, "__name__", "") or "factory")
        previous = declared.get(indicator_name)
        if previous is not None:
            raise ValueError(
                f"指标名 {indicator_name!r} 重复声明: 第一次是 {previous}, "
                f"第二次是 {kind}。同名声明会互相覆盖, 两个指标读到同一组值; "
                f"请给其中一个换一个 name=(省略 name 时按类名自动编号, "
                f"显式名字也不能与自动编号 ema、ema_2 等撞名)。"
                f"指标声明应放在 on_start（或 __init__）里, 不要写在 on_bar 等"
                f"回调中: 在回调里声明会从第二根 bar 起因重名而报错"
            )
        declared[indicator_name] = kind

    def _resolve_indicator_name(
        self, name: Optional[str], indicator: Any, factory: Optional[Callable[[], Any]]
    ) -> str:
        """省略 ``name`` 时按指标类名生成一个稳定且不重名的标识.

        稳定很重要: warm start 恢复时 ``on_start`` 会重跑一遍声明, 生成的名字
        必须与存档里的一致才能命中 ``is_restored`` 分支。同一个策略里声明顺序
        不变, 生成的序号就不变。
        """
        explicit = str(name or "").strip()
        if explicit:
            return explicit
        if indicator is not None:
            base = type(indicator).__name__.lower()
        else:
            factory_name = str(getattr(factory, "__name__", "")).strip("_").lower()
            base = (
                factory_name
                if factory_name and factory_name != "<lambda>"
                else "indicator"
            )
        # 按声明顺序计数而非查字典是否已占用: 后者在 warm start 恢复时(字典已
        # 含首跑的声明)会永远追加后缀, 让恢复的状态被孤立。
        counts: Dict[str, int] = self.__dict__.setdefault(
            "_indicator_auto_name_counts", {}
        )
        ordinal = counts.get(base, 0) + 1
        counts[base] = ordinal
        return base if ordinal == 1 else f"{base}_{ordinal}"

    def _set_live_market_data_owner(self) -> None:
        """标记本策略运行于实盘(行情订阅集由 run_live 的 instruments 决定).

        由 :class:`~akquant.live._runner.LiveRunner` 在装配阶段调用。
        """
        self._live_market_data_owner = True

    def subscribe(self, instrument_id: str) -> None:
        """
        Subscribe to market data for an instrument.

        回测: 未传 ``symbols`` 时, ``run_backtest`` 会把 ``_subscriptions``
        并入标的集合。**传了 ``symbols`` 时** 只能订阅 ``symbols`` 之内的标的,
        订阅集外的标的会抛 ``ValueError`` —— 时序上无法自动并入(``on_start``
        在数据加载之后才跑), 且「声明只跑这些, 又订阅别的」自相矛盾。

        实盘: 由 ``run_live`` 装上转发器后, 调用会把 ``instruments`` 与各 slot
        订阅的并集下发到行情网关(网关的 subscribe 是整集替换语义)。若该 broker
        没有行情网关(如 ``broker='middleware'`` 的 ``market_gateway=None``), 则无处可
        下发, 退回记录一条 warning。实盘不做白名单校验。

        :param instrument_id: The instrument identifier (e.g., '600000').
        :raises ValueError: 回测且显式传了 ``symbols`` 时, 订阅了白名单外的标的。
        """
        whitelist = getattr(self, "_symbol_whitelist", None)
        if whitelist is not None and instrument_id not in whitelist:
            raise ValueError(
                f"subscribe({instrument_id!r}) 与 symbols 冲突: 该标的不在 "
                f"symbols={sorted(whitelist)} 之内。传了 symbols 就表示"
                "「只跑这些标的」, 请把它加进 symbols, 或去掉这次 subscribe。"
            )
        # 先入账再转发: 转发器算的是 _subscriptions 的并集, 顺序颠倒会漏掉本次。
        if instrument_id not in self._subscriptions:
            self._subscriptions.append(instrument_id)

        if not getattr(self, "_live_market_data_owner", False):
            return

        forwarder = getattr(self, "_live_subscription_forwarder", None)
        if callable(forwarder):
            forwarder()
            return

        warned = getattr(self, "_warned_live_subscriptions", None)
        if warned is None:
            warned = set()
            self._warned_live_subscriptions = warned
        # 逐 symbol 只告警一次: 用户可能在 on_bar 里按条件 subscribe。
        if instrument_id not in warned:
            warned.add(instrument_id)
            _live_subscribe_logger.warning(
                "实盘下 subscribe(%r) 不会订阅行情: 该 broker 未提供行情网关, "
                "请把该标的加入 run_live(instruments=[...])",
                instrument_id,
            )

    def _prepare_indicators(self, data: Dict[str, pd.DataFrame]) -> None:
        """把声明过的向量化预计算指标在数据加载后整段算完并缓存."""
        if not self._precomputed_indicators:
            return

        for ind in self._precomputed_indicators:
            for sym, df in data.items():
                # Calculate and cache inside indicator
                ind(df, sym)

    def _update_incremental_indicators(self, bar: Union[Bar, Tick]) -> None:
        if not self._incremental_indicators:
            # 只画图、不声明 self.I 的策略也要维护未收盘帧的过期水位
            if getattr(self, "_has_forming_callback", False):
                self._note_confirmed_base_bar(bar)
            return
        bar_symbol = getattr(bar, "symbol", None)
        covered = self.__dict__.get("_replaced_history_tails")
        if covered and not isinstance(bar, Tick):
            # replace_history 时已入账的 bar(新历史里已有的、或被换掉的旧历史里的:
            # 排在调用方之后的策略实例收到的当前 bar、引擎里已闭合尚未派发的窗口
            # bar、时间戳不晚于新历史末尾而行情后到的 bar): 不再推进指标。基础序列的
            # 记录在该标的出现更晚的 bar 后由 on_bar_event 清除。
            tail = covered.get((bar_symbol, getattr(bar, "freq", None)))
            if tail is not None and int(bar.timestamp) <= tail:
                # 由 tick 攒出的在形成基础 bar 仍要随这根 bar 的闭合弹掉
                self._track_intrabar_partial(bar)
                return
        active_start_time_ns = getattr(self, "_active_start_time_ns", None)
        if (
            getattr(self, "_incremental_bootstrap_applied", False)
            and active_start_time_ns is not None
            and int(getattr(bar, "timestamp", active_start_time_ns))
            < int(active_start_time_ns)
            # 引导只覆盖基础周期指标; 窗口 bar 驱动的 freq 指标没有被引导过。
            and getattr(bar, "freq", None) is None
        ):
            return
        is_tick_payload = isinstance(bar, Tick)
        partial = self._track_intrabar_partial(bar)
        for name in list(self._incremental_indicators.keys()):
            item = self._get_incremental_registration(name)
            symbol_filter = item.symbols
            if symbol_filter is not None and bar_symbol not in symbol_filter:
                continue
            payload_freq = getattr(bar, "freq", None)  # Tick 无该属性 → None
            if item.freq != payload_freq:
                continue
            if (
                is_tick_payload
                and item.intrabar
                and item.freq is None
                and not item.precomputed
                and partial is not None
                and (
                    not item.intrabar_implicit
                    or (
                        not self._framework_simulated_ticks
                        and is_dual_stream_symbol(self, bar_symbol)
                    )
                )
            ):
                # intrabar 的基础周期指标: tick 只试算不提交, bar 闭合才 update。
                # 放在 H/L 跳过之前——形成中 bar 有真实 H/L, ATR 之类也能试算。
                # 指标脚本里由默认值开启的(intrabar_implicit)只在真实的双流行情上
                # 试算: 纯 tick 会话没有 bar 来确认, tick 照旧走下面的 update;
                # 模拟 tick 上的临时值没有显示价值, 按未开启处理(下面的双流分支跳过)。
                self._peek_base_intrabar(name, item, cast(Tick, bar), partial)
                continue
            if (
                is_tick_payload
                and item.freq is None
                and is_dual_stream_symbol(self, bar_symbol)
            ):
                # 双流标的: 基础周期指标只由 bar 推进。tick 与基础 bar 的 freq
                # 都是 None, 不在此拦下则两者各 update() 一次, 收盘值混进逐笔价。
                # 纯 tick 会话(无 bar)不走这里, tick 照旧推进。
                continue
            if is_tick_payload and item.input_mode in _TICK_UNSUPPORTED_INPUT_MODES:
                # H/L 类指标要真实的最高/最低价, tick 的 OHLC 恒等无法提供。
                # `freq` 聚合会话与混合 [Bar, Tick] 输入下, 这个 symbol 的合成/
                # 原始 bar 会驱动该指标, 这一笔 tick 只需跳过, 不该让整个会话
                # 报错——是否"这个 symbol 真的从未有过 bar"要等会话结束才能
                # 确知(见 `_check_incremental_hl_bar_coverage`), 这里只记录、不
                # 报错。
                if bar_symbol is not None:
                    item.tick_only_symbols.add(str(bar_symbol))
                continue
            if not is_tick_payload and bar_symbol is not None:
                item.bar_seen_symbols.add(str(bar_symbol))
            resolved_symbol = self._resolve_incremental_indicator_symbol(
                item, bar_symbol
            )
            if item.precomputed:
                # 预计算指标在数据加载阶段已整段算完, 运行期只按当前时间戳
                # asof 查询, 不调 update()。
                value = item.base_indicator.get_value(
                    resolved_symbol, getattr(bar, "timestamp", None)
                )
            else:
                ind = self._get_incremental_indicator_instance(name, bar_symbol)
                args = self._build_incremental_indicator_args(
                    payload=bar,
                    source=item.source,
                    input_mode=item.input_mode,
                )
                ind.update(*args)
                # 取 `value` 而非 `update()` 的返回值: 用户自写指标常让 update
                # 返回 None 而把结果放在 `value` 属性上(见 examples/60)。
                value = getattr(ind, "value", None)
            item.push_value(resolved_symbol, value)
            item.clear_provisional(resolved_symbol)
            if item.plot:
                # 时间戳取事件自身的: 窗口 bar 回调里 current_bar 此刻仍是基础
                # bar, 正常闭合时两者恰好相等, 尾部 flush 时窗口标签(ceil)与
                # 最后一根基础 bar 不同, 不显式传会把窗口点打到错误的时间上。
                self._report_declared_indicator(
                    name,
                    item,
                    resolved_symbol,
                    value,
                    timestamp=int(getattr(bar, "timestamp")),
                    interval_start=getattr(bar, "interval_start", None),
                )
        if isinstance(bar, Bar) and bar.freq is None:
            if bar_symbol is not None and (
                getattr(self, "_has_base_intrabar", False)
                or getattr(self, "_has_forming_callback", False)
            ):
                self._note_confirmed_base_bar(bar)
            self._peek_intrabar_indicators(bar)

    def _track_intrabar_partial(
        self, payload: Union[Bar, Tick]
    ) -> Optional[PartialBar]:
        """维护每个 symbol 形成中的基础 bar; 返回本笔 tick 所属的 PartialBar.

        tick → 开新 bar 或并入; 基础 bar 闭合 → 弹出该 symbol 的 partial, 并用它
        的最后一笔 tick 反算 :func:`end_stamp_label` 与真实 ``bar.timestamp`` 比对:
        不符说明行情源不是区间末打戳, 之后该 symbol 的临时点只算不发(前端拿不到
        可覆盖的同 time 确认点), 告警一次。窗口 bar 与之无关, 不动 partial。
        """
        if not getattr(self, "_has_base_intrabar", False):
            return None
        partials: Dict[str, PartialBar] = self.__dict__.setdefault(
            "_intrabar_partials", {}
        )
        if isinstance(payload, Tick):
            symbol = str(payload.symbol)
            current = partials.get(symbol)
            if current is None:
                current = PartialBar.from_tick(payload)
                partials[symbol] = current
            else:
                current.merge(payload)
            return current
        if isinstance(payload, Bar) and payload.freq is None:
            closed = partials.pop(str(payload.symbol), None)
            if closed is not None:
                self._verify_intrabar_label(closed, int(payload.timestamp))
        return None

    def _intrabar_interval_ns(self) -> Optional[int]:
        from .strategy_window import base_interval_minutes

        minutes = base_interval_minutes(self.freq)
        return None if minutes is None else int(minutes) * 60 * 1_000_000_000

    def _intrabar_label(self, symbol: str, timestamp_ns: int, interval: int) -> int:
        """时刻 ``timestamp_ns`` 的 tick 所属基础 bar 将来闭合时的时间戳.

        框架注入了合成基础 bar 所用的时段解析器(``_framework_tick_bar_resolver``:
        回测 ``freq=`` 聚合、实盘网关接了解析器的聚合器)时按它分桶, 否则按绝对时间
        取整(:func:`end_stamp_label`)。
        """
        resolver = self.__dict__.get("_framework_tick_bar_resolver")
        if resolver is None:
            return end_stamp_label(timestamp_ns, interval)
        end, _ = resolver.tick_bar_bounds(symbol, int(timestamp_ns), int(interval))
        return int(end)

    def _verify_intrabar_label(self, closed: PartialBar, bar_ts: int) -> None:
        interval = self._intrabar_interval_ns()
        if interval is None:
            return
        predicted = self._intrabar_label(
            str(closed.symbol), int(closed.timestamp), interval
        )
        if predicted == bar_ts:
            return
        mismatched: set[str] = self.__dict__.setdefault(
            "_intrabar_label_mismatch", set()
        )
        if closed.symbol not in mismatched:
            mismatched.add(closed.symbol)
            _live_subscribe_logger.warning(
                "intrabar: 标的 %s 的基础 bar 时间戳 %d 与区间末打戳的预测 %d 不符"
                "(行情源可能按区间起点打戳)。该标的的临时点不再上报绘图, 策略内 "
                "[0] 仍可读到临时值",
                closed.symbol,
                bar_ts,
                predicted,
            )

    def _peek_base_intrabar(
        self,
        name: str,
        item: IndicatorDeclaration,
        tick: Tick,
        partial: PartialBar,
    ) -> None:
        """基础周期指标在一笔 tick 上的试算: 用形成中 bar 喂副本, 原状态不动."""
        symbol = str(tick.symbol)
        item.intrabar_symbols.add(symbol)
        if item.input_mode in _TICK_UNSUPPORTED_INPUT_MODES:
            # 与非 intrabar 路径同一套会话末覆盖率核验: 全程无 bar 的 H/L 指标
            # 不能因为走了试算分支就绕过报错。
            item.tick_only_symbols.add(symbol)
        resolved_symbol = self._resolve_incremental_indicator_symbol(item, symbol)
        instance = self._get_incremental_indicator_instance(name, symbol)
        args = self._build_incremental_indicator_args(
            payload=partial, source=item.source, input_mode=item.input_mode
        )
        value = peek_indicator(instance, args)
        interval = self._intrabar_interval_ns()
        label = (
            UNKNOWN_LABEL
            if interval is None
            else self._intrabar_label(symbol, int(tick.timestamp), interval)
        )
        item.set_provisional(resolved_symbol, value, label)
        if not item.plot or label == UNKNOWN_LABEL:
            if item.plot:
                self._intrabar_stream_allowed()  # 只为告警一次
            return
        if symbol in self.__dict__.get("_intrabar_label_mismatch", set()):
            return
        self._report_declared_indicator(
            name, item, resolved_symbol, value, timestamp=label, confirmed=False
        )

    def _note_confirmed_base_bar(self, bar: Any) -> None:
        """记下该标的最新已收盘基础 bar 的时间戳(未收盘帧的过期判据)."""
        if isinstance(bar, Tick):
            return
        symbol = getattr(bar, "symbol", None)
        if symbol is None or getattr(bar, "freq", None) is not None:
            return
        self.__dict__.setdefault("_last_confirmed_base_ts", {})[str(symbol)] = int(
            bar.timestamp
        )

    def _peek_forming_bar(self, bar: Bar) -> bool:
        """行情源推来的未收盘基础 bar: 给 ``intrabar`` 的基础周期指标试算临时值.

        ``bar.timestamp`` 就是这一桶将来收盘 bar 的时间戳, 临时点与确认点同 time,
        前端按 time 覆盖。时间戳不晚于该标的最近一根已确认基础 bar 的, 是迟到的
        旧帧, 丢弃并返回 ``False``。试算用指标**副本**(见 :func:`peek_indicator`),
        原状态不变。

        单个指标试算失败时跳过本次并只告警一次(之后每帧仍会重试): 试算点是锦上添花,
        不能因为它中断会话(同一个错误若出在确认 bar 上, 仍按原路径报错)。
        """
        symbol = str(bar.symbol)
        label = int(bar.timestamp)
        last_confirmed = self.__dict__.get("_last_confirmed_base_ts", {}).get(symbol)
        if last_confirmed is not None and label <= int(last_confirmed):
            logged: set[str] = self.__dict__.setdefault("_forming_stale_logged", set())
            if symbol not in logged:
                logged.add(symbol)
                _live_subscribe_logger.info(
                    "标的 %s 的未收盘 K 线时间戳 %d 不晚于最近一根已收盘 bar(%d), "
                    "已丢弃; 该标的之后不再提示。偶发属正常(迟到的旧帧); 若一直没有"
                    "临时点, 多半是行情源没有按这一桶的收盘时间打戳",
                    symbol,
                    label,
                    int(last_confirmed),
                )
            return False
        for name in list(self._incremental_indicators.keys()):
            item = self._get_incremental_registration(name)
            if not item.intrabar or item.freq is not None or item.precomputed:
                continue
            if item.symbols is not None and symbol not in item.symbols:
                continue
            try:
                instance = self._get_incremental_indicator_instance(name, symbol)
                args = self._build_incremental_indicator_args(
                    payload=bar, source=item.source, input_mode=item.input_mode
                )
                value = peek_indicator(instance, args)
                item.set_provisional(symbol, value, label)
            except Exception:
                failed: set[str] = self.__dict__.setdefault(
                    "_forming_peek_failed", set()
                )
                if name not in failed:
                    failed.add(name)
                    _live_subscribe_logger.warning(
                        "指标 %r 在未收盘 K 线上试算失败(标的 %s): 本次临时点不上报, "
                        "确认值不受影响; 该指标之后再失败不再重复告警",
                        name,
                        symbol,
                        exc_info=True,
                    )
                continue
            if item.plot:
                self._report_declared_indicator(
                    name,
                    item,
                    symbol,
                    value,
                    timestamp=label,
                    confirmed=False,
                    interval_start=getattr(bar, "interval_start", None),
                )
        return True

    def _peek_intrabar_indicators(self, bar: Bar) -> None:
        """基础 bar 闭合后, 给开了 ``intrabar`` 的窗口指标试算临时值.

        用 ``ctx.current_window()`` 的未闭合快照喂指标**副本**(见
        :func:`peek_indicator`), 原状态不受污染; 快照的 ``timestamp`` 就是该窗口
        将来闭合的标签(基础周期已知时), 于是临时点与确认点同 time, 前端按 time
        覆盖。基础周期未知时标签会随每根基础 bar 漂移, 只算 ``[0]`` 不发流事件,
        并告警一次。
        """
        ctx = self.ctx
        if ctx is None:
            return
        bar_symbol = str(bar.symbol)
        for name in list(self._incremental_indicators.keys()):
            item = self._get_incremental_registration(name)
            if not item.intrabar or item.freq is None or item.precomputed:
                continue
            if item.symbols is not None and bar_symbol not in item.symbols:
                continue
            partial = ctx.current_window(bar_symbol, item.freq)
            if partial is None:
                continue
            resolved_symbol = self._resolve_incremental_indicator_symbol(
                item, bar_symbol
            )
            label = int(partial.timestamp)
            if item.pending_confirmation(resolved_symbol, label):
                continue
            instance = self._get_incremental_indicator_instance(name, bar_symbol)
            args = self._build_incremental_indicator_args(
                payload=partial, source=item.source, input_mode=item.input_mode
            )
            value = peek_indicator(instance, args)
            item.set_provisional(resolved_symbol, value, label)
            if not item.plot:
                continue
            if not self._intrabar_stream_allowed():
                continue
            self._report_declared_indicator(
                name,
                item,
                resolved_symbol,
                value,
                timestamp=label,
                confirmed=False,
            )

    def _intrabar_stream_allowed(self) -> bool:
        """临时点只在基础周期已知时上报(否则窗口标签漂移, 前端无法覆盖)."""
        from .strategy_window import base_interval_minutes

        if base_interval_minutes(self.freq) is not None:
            return True
        if not getattr(self, "_warned_intrabar_unknown_freq", False):
            self._warned_intrabar_unknown_freq = True
            _live_subscribe_logger.warning(
                "intrabar 指标的临时值不会上报绘图: 基础数据周期未知(self.freq=None), "
                "未闭合窗口的时间标签会随每根基础 bar 漂移。回测请用 "
                "run_backtest(data=[Tick,...], freq=), 实盘请让行情网关声明 "
                "metadata['freq']。策略内 [0] 仍可读到临时值"
            )
        return False

    def _report_declared_indicator(
        self,
        name: str,
        declaration: IndicatorDeclaration,
        symbol: str,
        value: Any,
        *,
        timestamp: Optional[int] = None,
        confirmed: bool = True,
        interval_start: Optional[int] = None,
    ) -> None:
        """把一次指标更新自动上报为绘图点.

        在 ``on_bar`` **之前**调用, 于是用户在 ``on_bar`` 里手写的
        ``record_indicator`` 与这里的自动上报落在同一个
        ``flush_stream_snapshot`` 周期内, 时间戳一致, 前端收到的是完整快照。
        """
        for entry in declaration.report_entries(name, value):
            if not is_reportable_value(entry.value):
                continue
            self._record_indicator_point(
                entry.key,
                entry.value,
                symbol=symbol,
                group=entry.group,
                role=entry.role,
                display_name=entry.display_name,
                pane=declaration.pane,
                render_type=declaration.render_type,
                unit=declaration.unit,
                precision=declaration.precision,
                color=declaration.color,
                reference_lines=declaration.reference_lines,
                scale_group=declaration.scale_group,
                freq=declaration.freq,
                timestamp=timestamp,
                confirmed=confirmed,
                interval_start=interval_start,
            )

    def _check_symbol_data_coverage(self) -> None:
        """会话结束时核验: symbols 里有没有标的全程没收到过任何行情事件.

        与运行前的比对(engine.py, 用 `data_map_for_indicators` 与 `symbols` 求差集)
        互补: DataFeed 对象输入无法预先枚举内容(它只写不读), 只能等会话结束、
        看该标的到底有没有出现过。

        用 `_last_prices` 而非 `_symbol_bar_counts` 判定"有没有出现过": 后者只在
        `on_bar_event`(`strategy_events.py::on_bar_event`)递增, `on_tick_event`
        从不更新它——只有 tick、靠 `on_tick` 正常交易的标的会被 `_symbol_bar_counts`
        误判成"零数据"(这正是 tick/bar 双流场景, 不能误报)。`_last_prices` 则在
        `on_bar_event`(:147)与 `on_tick_event`(:212)都会写入(且落在同一处
        `_is_before_active_start` 早退检查**之后**, 与 bar 那侧的时机一致), 只要
        该标的收到过至少一个 bar 或 tick 就会留下记录, 用它做"seen"判据能覆盖
        纯 tick 会话。

        `_symbol_data_warned` 是运行前检查已经报过的标的集合(由 engine.py 写入)
        ——同一标的不应该运行前报一次、这里又重复报一次。

        只告警不报错: 某标的在所选时间范围内确实无交易是合理场景, 报错会误杀
        正常回测。与既有先例一致(Catalog 路径 backtest/engine.py 亦为 warning)。
        """
        whitelist = getattr(self, "_symbol_whitelist", None)
        if not whitelist:
            return
        last_prices = getattr(self, "_last_prices", None) or {}
        seen = set(last_prices.keys())
        already_warned = getattr(self, "_symbol_data_warned", None) or set()
        for symbol in sorted(whitelist - seen - already_warned):
            _live_subscribe_logger.warning(
                "标的 %s 在 symbols 中但全程未收到任何行情事件(bar/tick): 策略对它"
                "未做任何决策。常见原因是标的代码写错、数据源未覆盖、或所选时间"
                "范围内无交易。",
                symbol,
            )

    def _check_warmup_symbol_coverage(self) -> None:
        """会话结束时核验: 有没有标的因为 warmup 门槛全程未触发过 on_bar.

        per-symbol warmup 门槛(见 `strategy_events.py::on_bar_event`)本身是对的
        ——某标的累计 bar 数不足 `warmup_period` 时不该拿它做决策。但若它全程
        都攒不满(数据源覆盖不全、标的长期停牌、`warmup_period` 设得比该标的
        可用历史还长), `on_bar` 会一次都不触发, 且没有任何提示: 用户只会看到
        "这个标的怎么一直没信号", 无从排查。

        `_symbol_bar_counts[symbol]` 是单调递增的(每收到一根 bar +1, 见
        `_next_symbol_warmup_count`), 门槛判定又是"< warmup_period 就 return"
        (即放行是最终态、不可逆)。因此会话结束时若某 symbol 的计数仍
        `< warmup_period`, 等价于它从未跨过门槛——`on_bar` 对它一次都没触发过。
        用这个条件而非额外维护一份"是否触发过"的标记, 避免引入第二份可能与
        `_symbol_bar_counts` 不同步的状态。

        只告警、不报错: 数据不足是常见且合理的情况(如新股上市), 抛错会让正常
        回测失败。参考先例 `_check_incremental_hl_bar_coverage`——同样在会话
        结束时做校验, 但那里的场景(H/L 类指标拿不到真实高低价)是配置误用,
        该报错; 这里的场景是数据覆盖不足, 该提示。
        """
        warmup_period = int(getattr(self, "warmup_period", 0) or 0)
        if warmup_period <= 0:
            return
        counts = getattr(self, "_symbol_bar_counts", None)
        if not counts:
            return
        for symbol in sorted(counts.keys()):
            count = int(counts[symbol])
            if count >= warmup_period:
                continue
            _live_subscribe_logger.warning(
                "标的 %s 全程未触发 on_bar(累计 %d 根 bar < warmup_period=%d), "
                "策略对它未做任何决策。可调小 warmup_period, 或为该标的补充更多"
                "历史数据后重跑。",
                symbol,
                count,
                warmup_period,
            )

    def _check_incremental_hl_bar_coverage(self) -> None:
        """会话结束时核验: H/L 类指标是否有 symbol 全程只收到过 tick.

        `_update_incremental_indicators` 把"tick 命中 H/L 模式"从报错改成跳过
        (见上), 代价是纯 tick 会话(无 freq、无 bar)会静默地从头到尾不推进——
        这比原来"任何 tick 命中 H/L 就报错"更危险, 因为它不报错。此处用
        `tick_only_symbols - bar_seen_symbols` 找出这类 symbol, 在会话结束时
        报错, 而不是在首个 tick 时报错。

        **为何选会话结束而非首个 tick**: `freq` 聚合下, 一个 symbol 的第一个
        合成 bar 要等到第一个聚合区间收尾(数个 tick 之后)才会发出——这正是
        blocker 1 修复后的区间结束打戳语义。若在"首个 tick 且该 symbol 尚无
        bar"时立即报错, 会错误地拒绝这个合法、最终会有 bar 的 freq 会话本身。
        首个 tick 时无法确知"这个 symbol 会不会有 bar", 只有等会话结束才能
        确知。代价是用户要等到回测/报告收尾才能看到这个错误, 而不是第一时间;
        但比起误杀合法的 freq 会话, 这个代价可接受。
        """
        if not self._incremental_indicators:
            return
        for name in list(self._incremental_indicators.keys()):
            item = self._get_incremental_registration(name)
            never_confirmed = item.intrabar_symbols - item.bar_seen_symbols
            if never_confirmed:
                raise StrategyConfigurationError(
                    f"intrabar 指标 {name!r} 的标的 {sorted(never_confirmed)!r} "
                    "全程只收到 "
                    'tick、从未收到任何 bar: 没有 bar 流就没有"确认", 指标会永远停在'
                    "临时值。纯 tick 会话请去掉 intrabar=True, 或给 run_backtest 传 "
                    "freq(如 freq='1min')把 tick 聚合成 bar"
                )
            never_had_bar = item.tick_only_symbols - item.bar_seen_symbols
            if never_had_bar:
                raise StrategyConfigurationError(
                    f"增量指标 {name!r}(input_mode={item.input_mode!r}) 的标的 "
                    f"{sorted(never_had_bar)!r} 全程只收到 tick、从未收到任何 bar: "
                    "该 input_mode 需要真实的最高/最低价, tick 的 OHLC 恒等于成交价, "
                    "ATR/振幅类指标会恒为 0。请给 run_backtest 传 freq"
                    "(如 freq='1min')把 tick 聚合成 bar, 或改用单值模式 "
                    "input_mode='source'"
                )

    def _bootstrap_incremental_indicators(self, data: Dict[str, pd.DataFrame]) -> None:
        """在实时增量更新前，用历史数据预热增量指标."""
        if self.is_restored:
            return
        if not self._incremental_indicators:
            return
        available_symbols = set(data.keys())
        active_start_time_ns = getattr(self, "_active_start_time_ns", None)
        if active_start_time_ns is None:
            return
        bootstrap_applied = False
        for name in list(self._incremental_indicators.keys()):
            item = self._get_incremental_registration(name)
            if item.warmup_bars <= 0 or item.precomputed:
                continue
            if item.freq is not None:
                # 窗口周期指标没有可用的离线预热数据(基础数据不是它的周期),
                # 由运行期窗口 bar 驱动。
                continue
            target_symbols = (
                sorted(item.symbols)
                if item.symbols is not None
                else sorted(available_symbols)
            )
            for symbol in target_symbols:
                df = data.get(symbol)
                if df is None or df.empty:
                    continue
                if active_start_time_ns is not None and isinstance(
                    df.index, pd.DatetimeIndex
                ):
                    boundary = pd.Timestamp(active_start_time_ns, unit="ns", tz="UTC")
                    if df.index.tz is None:
                        boundary = boundary.tz_localize(None)
                    else:
                        boundary = boundary.tz_convert(df.index.tz)
                    df = df[df.index < boundary]
                    if df.empty:
                        continue
                indicator = self._get_incremental_indicator_instance(name, symbol)
                for _, row in df.tail(item.warmup_bars).iterrows():
                    args = self._build_incremental_indicator_args(
                        payload=row,
                        source=item.source,
                        input_mode=item.input_mode,
                    )
                    indicator.update(*args)
                    bootstrap_applied = True
        self._incremental_bootstrap_applied = bootstrap_applied

    def _normalize_indicator_symbols(
        self,
        symbols: Optional[Union[str, List[str], Tuple[str, ...], set[str]]],
    ) -> Optional[set[str]]:
        if symbols is None:
            return None
        if isinstance(symbols, str):
            symbol_text = symbols.strip()
            if not symbol_text:
                raise ValueError("symbols cannot contain empty symbol")
            return {symbol_text}
        if isinstance(symbols, (list, tuple, set)):
            normalized: set[str] = set()
            for symbol in symbols:
                symbol_text = str(symbol).strip()
                if not symbol_text:
                    raise ValueError("symbols cannot contain empty symbol")
                normalized.add(symbol_text)
            if not normalized:
                raise ValueError("symbols cannot be empty")
            return normalized
        raise TypeError("symbols must be str, list[str], tuple[str, ...], set[str]")

    def _normalize_incremental_input_mode(self, source: str, input_mode: str) -> str:
        input_mode_key = str(input_mode).strip().lower()
        valid_modes = {"source", "hl", "hlc", "ohlc", "close_volume"}
        if input_mode_key not in valid_modes:
            raise ValueError(
                "input_mode must be one of: source, hl, hlc, ohlc, close_volume"
            )
        if input_mode_key == "source" and source not in {
            "open",
            "high",
            "low",
            "close",
            "volume",
        }:
            raise ValueError("source must be one of: open, high, low, close, volume")
        return input_mode_key

    def _get_incremental_registration(self, name: str) -> IndicatorDeclaration:
        item = self._incremental_indicators[name]
        if isinstance(item, IndicatorDeclaration):
            return item
        legacy_item = cast(Dict[str, Any], item)
        registration = IndicatorDeclaration(
            source=str(legacy_item.get("source", "close")).strip().lower(),
            symbols=legacy_item.get("symbols"),
            input_mode=str(legacy_item.get("input_mode", "source")).strip().lower(),
            warmup_bars=int(legacy_item.get("warmup_bars", 0) or 0),
            factory=legacy_item.get("indicator_factory"),
            base_indicator=legacy_item.get("indicator"),
        )
        self._incremental_indicators[name] = registration
        return registration

    def _get_incremental_indicator_instance(
        self, name: str, symbol: Optional[str] = None
    ) -> Any:
        registration = self._get_incremental_registration(name)
        resolved_symbol = self._resolve_incremental_indicator_symbol(
            registration, symbol, name
        )
        if resolved_symbol in registration.instances:
            return registration.instances[resolved_symbol]
        if registration.precomputed:
            # PrecomputedIndicator 自己按 symbol 缓存整段结果, 天然多标的,
            # 不套"共享实例"校验
            registration.instances[resolved_symbol] = registration.base_indicator
            return registration.base_indicator
        if registration.factory is not None:
            spare = registration.spare_instance
            if spare is not None:
                registration.spare_instance = None
                indicator = spare
            else:
                indicator = registration.factory()
        elif registration.primary_symbol is None:
            indicator = registration.base_indicator
            registration.primary_symbol = resolved_symbol
        elif registration.primary_symbol == resolved_symbol:
            indicator = registration.base_indicator
        else:
            raise ValueError(
                f"Incremental indicator '{name}' was registered with a shared instance "
                "and cannot be used across multiple symbols. Use factory= "
                "for multi-symbol incremental indicators."
            )
        registration.instances[resolved_symbol] = indicator
        return indicator

    def _resolve_incremental_indicator_symbol(
        self,
        registration: IndicatorDeclaration,
        symbol: Optional[str],
        name: Optional[str] = None,
    ) -> str:
        """不指定标的取指标值时, 决定取哪个标的.

        在 ``on_bar`` / ``on_tick`` / 窗口回调里取该回调的标的(框架派发时记在
        ``_indicator_scope_symbol``)。不能用 ``current_bar``: 它在 ``on_timer`` 里
        停在最后处理的那根 bar, 在 ``on_cross_section`` 里是 None, 多标的时会
        静默取到别的标的(#434)。回调之外只在能唯一确定标的时返回, 否则报错。

        :raises ValueError: 回调之外、指标跟踪多个标的
        """
        if symbol is not None:
            return str(symbol)
        scope = getattr(self, "_indicator_scope_symbol", None)
        if scope is not None:
            return str(scope)
        if registration.primary_symbol is not None:
            return registration.primary_symbol
        declared = registration.symbols
        if declared is not None:
            candidates = set(declared)
        else:
            candidates = set(registration.instances) | set(registration.history)
            candidates |= set(getattr(self, "_last_prices", {}) or {})
        candidates.discard("__default__")
        if len(candidates) == 1:
            return next(iter(candidates))
        if not candidates:
            # 还没有任何标的的数据(如首根 bar 之前): 取值为未就绪
            return "__default__"
        label = repr(name) if name else "该指标"
        preview = sorted(candidates)
        shown = ", ".join(repr(s) for s in preview[:5])
        if len(preview) > 5:
            shown += f" 等 {len(preview)} 个"
        raise ValueError(
            f"指标 {label} 跟踪多个标的({shown}), 在 on_bar/on_tick 之外"
            "(如 on_timer、on_cross_section、on_order)取值必须指定标的: "
            f"用 .of(symbol), 例如 .of({preview[0]!r})[0]"
        )

    def _build_incremental_indicator_args(
        self, payload: Any, source: str, input_mode: str
    ) -> Tuple[Any, ...]:
        # Tick 无 open/high/low/close 属性, 直接 getattr 会抛 AttributeError,
        # 故 tick payload 先走名映射; 需要真实 H/L 的模式直接拒绝。
        if isinstance(payload, Tick):
            if input_mode in _TICK_UNSUPPORTED_INPUT_MODES:
                raise ValueError(
                    f"input_mode={input_mode!r} 需要真实的最高/最低价, 而 tick 的 "
                    "OHLC 恒等于成交价, ATR/振幅类指标会恒为 0。"
                    "请给 run_backtest 传 freq(如 freq='1min') 把 tick 聚合成 bar, "
                    "或改用单值模式 input_mode='source'"
                )
            if input_mode == "close_volume":
                return (payload.price, payload.volume)
            if input_mode == "source":
                return (getattr(payload, _TICK_SOURCE_ATTR[source]),)
            raise ValueError(f"Unsupported input_mode: {input_mode}")
        if input_mode == "source":
            return (getattr(payload, source),)
        if input_mode == "hl":
            return (payload.high, payload.low)
        if input_mode == "hlc":
            return (payload.high, payload.low, payload.close)
        if input_mode == "ohlc":
            return (payload.open, payload.high, payload.low, payload.close)
        if input_mode == "close_volume":
            return (payload.close, payload.volume)
        raise ValueError(f"Unsupported input_mode: {input_mode}")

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
        if self.current_bar is not None:
            return int(self.current_bar.timestamp)
        if self.current_tick is not None:
            return int(self.current_tick.timestamp)
        if self.ctx is not None:
            current_time = getattr(self.ctx, "current_time", None)
            if current_time is not None:
                return int(current_time)
        raise RuntimeError(
            "record_indicator requires an active bar/tick or context timestamp"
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
        if str(render_type or "").strip().lower() == "candle":
            raise ValueError(
                "record_indicator 不支持 render_type='candle': K 线形态指标请用 "
                'self.I(ind, outputs=("open", "high", "low", "close"), '
                'render_type="candle") 声明, 四个分量会自动成组上报'
            )
        self._record_indicator_point(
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
        recorder = getattr(self, "_indicator_recorder", None)
        if recorder is None:
            return
        # 驱动周期只对认识 freq 的 sink 传: 1.8 及更早协议的第三方 sink 收不到, 其定义
        # 行的 freq 保持 None(基础周期), 与不带 freq 的手写点同一口径。
        freq_kw: Dict[str, str] = {}
        freq_label = normalize_freq_label(freq)
        if freq_label is not None and self._sink_accepts(recorder, "freq"):
            freq_kw = {"freq": freq_label}
        group_role: Dict[str, str] = {}
        if self._sink_accepts(recorder, "group") and self._sink_accepts(
            recorder, "role"
        ):
            group_role = {"group": group, "role": role}
        elif str(render_type).strip().lower() == "candle":
            render_type = "line"
            # 四个分量共用 label, 降级成四条线后要靠分量键区分
            display_name = name
            if not getattr(self, "_warned_sink_no_group_role", False):
                self._warned_sink_no_group_role = True
                _live_subscribe_logger.warning(
                    "IndicatorSink %s 的 record() 不接受 group=/role= 参数"
                    "(1.5 版协议), render_type='candle' 的分量将以 line 送达该 "
                    "sink; 请给 record 加上 group/role 参数或 **kwargs",
                    type(recorder).__name__,
                )
        accepts_confirmed = self._sink_accepts(recorder, "confirmed")
        if not confirmed and not accepts_confirmed:
            # 旧协议 sink 分不清临时点与确认点, 给它临时点只会在图上留下永不被
            # 覆盖的脏点; 跳过并告警一次, 确认点照常送达。
            if not getattr(self, "_warned_sink_no_confirmed", False):
                self._warned_sink_no_confirmed = True
                _live_subscribe_logger.warning(
                    "IndicatorSink %s 的 record() 不接受 confirmed= 参数(1.2 版协议), "
                    "intrabar 临时点将不会送达该 sink; 请给 record 加上 confirmed "
                    "参数或 **kwargs",
                    type(recorder).__name__,
                )
            return

        resolved_symbol = self._resolve_symbol(symbol)
        resolved_timestamp = (
            self._resolve_record_timestamp()
            if timestamp is None
            else int(pd.Timestamp(timestamp).value)
        )
        # 点由 bar 触发时带上该 bar 的区间起点, 让 sink 把毫秒时间取整到区间终点;
        # 显式传入的优先(自动上报用事件自身的 bar), 未显式给 timestamp 时取
        # 当前 bar 的; tick 驱动的点没有区间, 保持原样。
        if (
            interval_start is None
            and timestamp is None
            and self.current_bar is not None
        ):
            interval_start = getattr(self.current_bar, "interval_start", None)
        interval_start_kw: Dict[str, int] = {}
        if interval_start is not None and self._sink_accepts(
            recorder, "interval_start"
        ):
            interval_start_kw = {"interval_start": int(interval_start)}
        owner_strategy_id = str(
            getattr(self, "_owner_strategy_id", "_default") or "_default"
        )
        # self.draw 据此判断某个附图上有没有曲线(没有时图形无处可画, 要告警)
        recorded_panes = self.__dict__.setdefault("_recorded_indicator_panes", set())
        if isinstance(pane, int):
            recorded_panes.add(pane)
        recorder.record(
            name=name,
            value=value,
            symbol=resolved_symbol,
            timestamp=resolved_timestamp,
            owner_strategy_id=owner_strategy_id,
            display_name=display_name,
            pane=pane,
            render_type=render_type,
            unit=unit,
            precision=precision,
            color=color,
            meta=meta,
            reference_lines=reference_lines,
            scale_group=scale_group,
            warmup=warmup,
            **({"confirmed": confirmed} if accepts_confirmed else {}),
            # 旧协议 sink 收不到 phase 也无妨: 预热点都是确认值, 照常送达。
            **(
                {"phase": self._indicator_phase}
                if self._sink_accepts(recorder, "phase")
                else {}
            ),
            **group_role,
            **freq_kw,
            **interval_start_kw,
        )

    def _sink_accepts(self, recorder: Any, keyword: str) -> bool:
        """sink.record 是否接受某个关键字(显式参数或 **kwargs); 按 sink 缓存.

        ``IndicatorSink`` 协议在 1.3 版加了 ``confirmed``、1.4 版加了 ``phase``、
        1.6 版加了 ``group``/``role``,
        但按旧协议签名实现的第三方 sink 仍然合法, 不能因为一个新增关键字让它们
        首次记录就 TypeError。
        """
        cache: Dict[Tuple[int, str], bool] = self.__dict__.setdefault(
            "_sink_keyword_support", {}
        )
        key = (id(recorder), keyword)
        if key in cache:
            return cache[key]
        try:
            params = inspect.signature(recorder.record).parameters
            ok = keyword in params or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            ok = True  # 拿不到签名(C 扩展等)时按新协议对待
        cache[key] = ok
        return ok

    def get_position(self, symbol: Optional[str] = None) -> float:
        """
        获取指定标的的持仓数量.

        Args:
            symbol: 标的代码 (如果不填, 默认使用当前 Bar/Tick 的 symbol)

        Returns:
            float: 持仓数量 (正数为多头, 负数为空头)
        """
        return _get_position_impl(self, symbol)

    def get_available_position(self, symbol: Optional[str] = None) -> float:
        """
        获取指定标的的可用持仓数量 (考虑 T+1 等限制).

        Args:
            symbol: 标的代码 (如果不填, 默认使用当前 Bar/Tick 的 symbol)

        Returns:
            float: 可用持仓数量
        """
        return _get_available_position_impl(self, symbol)

    def get_projected_position(self, symbol: Optional[str] = None) -> float:
        """
        获取指定标的的投影持仓: 已结算持仓叠加在途委托的预期效果.

        含已报未成的委托, 以及本次回调里刚提交的委托, 所以同一回调内连续下单后
        读到的是"仓位最终会落在哪"。回测、模拟盘与实盘柜台口径一致; 实盘柜台下只
        计本策略经本会话报出的委托。

        Args:
            symbol: 标的代码 (如果不填, 默认使用当前 Bar/Tick 的 symbol)

        Returns:
            float: 投影持仓数量 (正数为多头, 负数为空头)
        """
        return float(self.execution.get_projected_position(symbol))

    def get_position_detail(self, symbol: Optional[str] = None) -> PositionDetail:
        """
        获取指定标的的持仓明细.

        比 ``get_position()`` 多出持仓成本、市值、浮动盈亏, 以及多头、空头两边
        各自的数量(``detail.long`` / ``detail.short``)。回测与实盘返回同一个结构;
        拿不到的项为 ``None``: 回测没有今昨仓、冻结量和逐标的保证金, 实盘取决于
        柜台给不给。

        Args:
            symbol: 标的代码 (如果不填, 默认使用当前 Bar/Tick 的 symbol)

        Returns:
            PositionDetail: ``quantity`` / ``available`` 带符号, 与
            ``get_position()`` / ``get_available_position()`` 相同
        """
        return _get_position_detail_impl(self, symbol)

    def get_holding_bars(self, symbol: Optional[str] = None) -> int:
        """
        获取当前持仓持有的 Bar 数量.

        Args:
            symbol: 标的代码 (如果不填, 默认使用当前 Bar/Tick 的 symbol)

        Returns:
            int: 持有的 Bar 数量. 如果未持仓，返回 0.
        """
        return _get_holding_bars_impl(self, symbol)

    @property
    def positions(self) -> Dict[str, float]:
        """所有标的持仓 {symbol: qty}（等同旧 get_positions()）."""
        return _get_positions_impl(self)

    def _set_instrument_snapshots(
        self, snapshots: Dict[str, InstrumentSnapshot]
    ) -> None:
        """设置策略可访问的标的属性快照."""
        self._instrument_snapshots = dict(snapshots)
        # 登记表变了(开跑、实盘运行中新登记合约): 期权定价缓存随之失效
        api = self.__dict__.get("_option_api")
        if api is not None:
            api._invalidate()

    def get_instrument(self, symbol: str) -> InstrumentSnapshot:
        """返回单个标的属性快照."""
        if symbol not in self._instrument_snapshots:
            raise KeyError(self._unknown_instrument_message(symbol))
        return self._instrument_snapshots[symbol]

    def _unknown_instrument_message(self, symbol: str, max_listed: int = 20) -> str:
        """拼出可执行的"标的未登记"报错文案.

        原文案只说 ``Instrument config not found for symbol: X``, 看不出成因。
        实盘最常见的原因是该标的没进 ``run_live(instruments=[...])``——用户会
        误以为是 broker 侧缺配置(实测反馈即如此)。这里补上已登记清单与登记入口。

        单行拼接: ``KeyError`` 的 ``str()`` 会把换行转义成可见的字面量, 多行文案
        在终端里反而更难读。清单按 ``max_listed`` 截断, 避免几百个标的刷屏。
        """
        registered = list(self._instrument_snapshots)
        total = len(registered)
        if total == 0:
            listed = "当前未登记任何标的"
        else:
            head = ", ".join(registered[:max_listed])
            suffix = " ..." if total > max_listed else ""
            listed = f"已登记 {total} 个标的: {head}{suffix}"
        return (
            f"Instrument config not found for symbol: {symbol}; "
            f"{listed}; "
            "登记入口: 回测 run_backtest(config=BacktestConfig("
            "instruments_config=[...])), 实盘 run_live(instruments=[...])"
        )

    def get_instruments(
        self, symbols: Optional[List[str]] = None
    ) -> Dict[str, InstrumentSnapshot]:
        """返回标的属性快照字典."""
        if symbols is None:
            return dict(self._instrument_snapshots)
        return {s: self.get_instrument(s) for s in symbols}

    def get_instrument_field(self, symbol: str, field: str) -> Any:
        """返回标的单个字段值."""
        snapshot = self.get_instrument(symbol)
        if hasattr(snapshot, field):
            return getattr(snapshot, field)
        if field in snapshot.static_attrs:
            return snapshot.static_attrs[field]
        raise KeyError(f"Field '{field}' not found for instrument: {symbol}")

    def get_instrument_config(
        self, symbol: str, fields: Union[str, List[str], None] = None
    ) -> Union[Any, Dict[str, Any], InstrumentSnapshot]:
        """返回标的配置数据."""
        snapshot = self.get_instrument(symbol)
        if fields is None:
            return snapshot
        if isinstance(fields, str):
            return self.get_instrument_field(symbol, fields)
        if isinstance(fields, list):
            return {field: self.get_instrument_field(symbol, field) for field in fields}
        raise TypeError("fields must be str, List[str], or None")

    def round_to_tick(
        self, symbol: str, price: float, direction: str = "nearest"
    ) -> float:
        """把委托价对齐到该标的的最小变动价位.

        框架在下单路径上只做**校验**不做取整(擅自改价会让用户拿到一个自己没
        算过的成交价), 需要对齐时显式调用本方法::

            self.buy(symbol, qty, price=self.round_to_tick(symbol, raw, "down"))

        买单用 ``down``、卖单用 ``up``, 可保证取整不把价格推向不利方向。

        :raises KeyError: 标的未登记(沿用 :meth:`get_instrument` 口径, 不用
            缺省 tick 兜底——猜错 tick 比报错更危险)。
        """
        tick = float(self.get_instrument(symbol).tick_size)
        return _round_to_tick(price, tick, direction)

    def get_open_orders(self, symbol: Optional[str] = None) -> List[Any]:
        """
        获取当前未完成的订单.

        Args:
            symbol: 标的代码 (如果为 None，返回所有标的订单)

        Returns:
            List[Order]: 订单列表
        """
        return _get_open_orders_impl(self, symbol)

    def get_order(self, order_id: str) -> Optional[Any]:
        """
        获取指定订单详情.

        Args:
            order_id: 订单 ID

        Returns:
            Order: 订单对象，如果未找到则返回 None
        """
        # 经执行后端(与 get_position/get_account 一致): 回测 SimExecution→
        # 上下文的订单账本, broker_live BrokerExecution→柜台挂单扫描(否则恒 None)。
        return self.execution.get_order(order_id)

    def get_account(self) -> AccountSnapshot:
        """
        获取账户资金详情快照.

        回测与实盘的键完全一致。三项资金满足
        ``equity == margin + frozen_cash + available_cash``。

        Returns:
            AccountSnapshot: 字典, 包含以下字段:
                - cash: 现金余额 (期货保证金账户下, 开仓不从此扣减保证金,
                  故并非可用于新开仓的资金; 请改用 available_cash)
                - equity: 总权益 (现金 + 持仓市值 + 浮动盈亏)
                - market_value: 持仓总市值 (equity - cash; 实盘柜台直接给出
                  持仓市值时取柜台的值)
                - margin: 持仓占用的保证金 (现金账户里的股票按全额市值计)
                - frozen_cash: 未完成订单冻结的资金 (按委托价估算, 只计会增加
                  占用的订单; 挂着的卖出、平仓单不占资金)
                - available_cash: 可用资金 (equity - margin - frozen_cash), 即还能
                  用于新开仓的资金; 权益不足时为负数
                - unrealized_pnl: 浮动盈亏
                - notional_value: 持仓名义价值

                实盘经柜台交易时, available_cash、market_value、margin、
                frozen_cash、unrealized_pnl 取柜台的值; 柜台不提供的后四项分别
                记 equity - cash、0、0、0。
                - borrowed_cash: 融资负债 (现金为负时)
                - short_market_value: 空头市值
                - maintenance_ratio: 维持担保比例
                - account_mode: 账户模式 ("cash" / "margin")
                - accrued_interest: 累计计提利息
                - daily_interest: 本次结算计提利息 (按两次结算间的自然日天数计提)
                - account_id: 柜台账号。经柜台交易时取柜台账户回报里的账号(CTP
                  的 AccountID 等); 回测与模拟盘为空串。柜台首次回报账户之前
                  (如 on_start 时)也可能是空串
        """
        return _get_account_impl(self)

    def get_trades(self) -> List[Any]:
        """
        获取所有历史成交记录 (Closed Trades).

        Returns:
            List[ClosedTrade]: 已平仓交易列表
        """
        if self.ctx:
            return self.ctx.closed_trades
        return []

    def cancel_order(self, order_id: Union[str, Any]) -> None:
        """
        取消指定订单.

        Args:
            order_id: 订单 ID，接受 str | OrderReceipt（取 .primary）| Order（取 .id，
                如 get_open_orders() 返回的订单对象）；其他类型抛 TypeError
        """
        _cancel_order_impl(self, order_id)

    def cancel_group(self, group_id: Any) -> None:
        """按 group_id（或 OrderReceipt）撤销一个逻辑委托的全部腿."""
        _cancel_group_impl(self, group_id)

    def cancel_all_orders(self, symbol: Optional[str] = None) -> None:
        """
        取消当前所有未完成的订单.

        Args:
            symbol: 标的代码 (如果不填, 取消所有标的订单)
        """
        _cancel_all_orders_impl(self, symbol)

    def _engine_oco_group_key(self, group_key: str) -> str:
        """引擎 OCO 组表里的组号: 多策略槽位下加上所属策略, 形如 ``<槽位>:<组号>``."""
        owner = str(getattr(self, "_owner_strategy_id", "") or "").strip()
        if not owner or owner == "_default":
            return group_key
        return f"{owner}:{group_key}"

    def place_oco(
        self,
        first_order_id: Union[str, OrderReceipt],
        second_order_id: Union[str, OrderReceipt],
        group_id: Optional[str] = None,
    ) -> str:
        """
        创建 OCO 订单组.

        当组内任一订单成交时，自动撤销另一订单。

        Args:
            first_order_id: 订单 ID，接受 str | OrderReceipt
                （传 OrderReceipt 时取 .primary）
            second_order_id: 同上
        """
        # first_order_id/second_order_id 现可能是 buy()/sell() 返回的 OrderReceipt
        # （回测拆腿产生多个 id 时）；取其 .primary（首腿 broker_order_id）落地为
        # 引擎/OCO 簿实际使用的单一订单号字符串。
        first = str(getattr(first_order_id, "primary", first_order_id)).strip()
        second = str(getattr(second_order_id, "primary", second_order_id)).strip()
        if not first or not second:
            raise ValueError("OCO order ids cannot be empty")
        if first == second:
            raise ValueError("OCO order ids must be different")

        with self._order_group_lock:
            if group_id is None or not str(group_id).strip():
                self._order_group_seq += 1
                group_id = f"oco-{self._order_group_seq}"
            group_key = str(group_id).strip()
            # 组号 → 组内订单号, 供回测下 cancel_group 按组撤单: 组关系登记在引擎
            # 里时 Python 侧的 _oco_groups 是空的, 拿组号查不到成员。
            self._order_group_members[group_key] = (first, second)

            engine = getattr(self, "_engine", None)
            register_oco = getattr(engine, "register_oco_group", None)
            if callable(register_oco):
                # 引擎里所有策略槽位共用一张 OCO 组表, 组号按槽位各自计数(每个槽位
                # 第一组都叫 oco-1), 用户也可能给两个槽位传同一个组号: 登记时带上
                # 所属策略, 不同槽位的同名组才是不同的组(不互相覆盖、不误撤对方
                # 的单、在途量不合并)。单策略(所属为空或 _default)照旧用原组号。
                # 返回值与 cancel_group 用的仍是原组号。
                engine_key = self._engine_oco_group_key(group_key)
                # 引擎在回调返回后才登记: 先让本回调里的持仓投影按一组计算, 否则
                # 紧接着的 close_position / order_target* 会把两张单各算一次。
                note_oco = getattr(getattr(self, "ctx", None), "note_oco_group", None)
                if callable(note_oco):
                    note_oco(first, second)
                try:
                    register_oco(engine_key, first, second)
                    self._use_engine_oco = True
                    return group_key
                except Exception:
                    self._pending_engine_oco_groups.append((engine_key, first, second))
                    self._use_engine_oco = True
                    return group_key

            self._detach_oco_order(first)
            self._detach_oco_order(second)

            self._oco_groups[group_key] = {first, second}
            self._oco_order_to_group[first] = group_key
            self._oco_order_to_group[second] = group_key
            return group_key

    def place_bracket(
        self,
        symbol: str,
        quantity: float,
        entry_price: Optional[float] = None,
        stop_trigger_price: Optional[float] = None,
        take_profit_price: Optional[float] = None,
        time_in_force: Optional[TimeInForce] = None,
        entry_tag: Optional[str] = None,
        stop_tag: Optional[str] = None,
        take_profit_tag: Optional[str] = None,
    ) -> str:
        """
        创建 Bracket 订单.

        先提交进场单，待进场成交后自动挂出止损/止盈，并绑定 OCO。
        """
        if quantity <= 0:
            raise ValueError("quantity must be > 0")
        if stop_trigger_price is None and take_profit_price is None:
            raise ValueError("stop_trigger_price or take_profit_price must be provided")

        entry_receipt = self.buy(
            symbol=symbol,
            quantity=quantity,
            price=entry_price,
            time_in_force=time_in_force,
            tag=entry_tag,
        )
        if not entry_receipt:
            raise RuntimeError("failed to submit bracket entry order")
        # self.buy() 现返回 OrderReceipt（回测拆腿产生多个 id 时）；取其
        # .primary（首腿 broker_order_id）落地为下方引擎登记/挂起字典使用的
        # 单一订单号字符串，与 trade.order_id（Rust 侧始终为 str）保持可比对。
        entry_order_id: str = str(getattr(entry_receipt, "primary", entry_receipt))

        # self.buy(入场单) 在锁外提交; 仅 bracket 记账/引擎登记在锁内(与协调器互斥).
        with self._order_group_lock:
            engine = getattr(self, "_engine", None)
            register_bracket = getattr(engine, "register_bracket_plan", None)
            if callable(register_bracket):
                try:
                    register_bracket(
                        entry_order_id,
                        stop_trigger_price,
                        take_profit_price,
                        time_in_force,
                        stop_tag,
                        take_profit_tag,
                    )
                    self._use_engine_bracket = True
                    return entry_order_id
                except Exception:
                    self._pending_engine_bracket_plans.append(
                        (
                            entry_order_id,
                            stop_trigger_price,
                            take_profit_price,
                            time_in_force,
                            stop_tag,
                            take_profit_tag,
                        )
                    )
                    self._use_engine_bracket = True
                    return entry_order_id

            self._pending_brackets[entry_order_id] = {
                "symbol": symbol,
                "quantity": float(quantity),
                "stop_trigger_price": stop_trigger_price,
                "take_profit_price": take_profit_price,
                "time_in_force": time_in_force,
                "stop_tag": stop_tag,
                "take_profit_tag": take_profit_tag,
            }
            return entry_order_id

    def _process_order_groups(self, trade: Any) -> None:
        with self._order_group_lock:
            self._process_pending_bracket(trade)
            self._process_oco_trade(trade)

    def _process_pending_bracket(self, trade: Any) -> None:
        if self._use_engine_bracket:
            return
        order_id = str(getattr(trade, "order_id", "") or "")
        if not order_id:
            return

        bracket = self._pending_brackets.pop(order_id, None)
        if bracket is None:
            return

        trade_symbol = getattr(trade, "symbol", None)
        symbol = str(trade_symbol) if trade_symbol else str(bracket["symbol"])

        trade_qty = getattr(trade, "quantity", None)
        if trade_qty is None:
            quantity = float(bracket["quantity"])
        else:
            quantity = float(trade_qty)

        stop_order_id = ""
        take_order_id = ""
        stop_trigger_price = bracket["stop_trigger_price"]
        take_profit_price = bracket["take_profit_price"]
        time_in_force = cast(Optional[TimeInForce], bracket["time_in_force"])

        # 止损止盈子单由框架代为提交, 不经过下单前检查(与引擎生成子单的回测一致);
        # 进场单在 place_bracket 里已经检查过。
        if stop_trigger_price is not None:
            # self.sell() 现返回 OrderReceipt；取其 .primary 落地为下方 place_oco
            # 使用的单一订单号字符串（与 place_bracket 的规整方式一致）。
            with exempt_next_order_from_pre_trade_checks():
                stop_receipt = self.sell(
                    symbol=symbol,
                    quantity=quantity,
                    trigger_price=float(stop_trigger_price),
                    time_in_force=time_in_force,
                    tag=cast(Optional[str], bracket["stop_tag"]),
                )
            stop_order_id = str(getattr(stop_receipt, "primary", stop_receipt))

        if take_profit_price is not None:
            with exempt_next_order_from_pre_trade_checks():
                take_receipt = self.sell(
                    symbol=symbol,
                    quantity=quantity,
                    price=float(take_profit_price),
                    time_in_force=time_in_force,
                    tag=cast(Optional[str], bracket["take_profit_tag"]),
                )
            take_order_id = str(getattr(take_receipt, "primary", take_receipt))

        if stop_order_id and take_order_id:
            self.place_oco(stop_order_id, take_order_id)

    def _process_oco_trade(self, trade: Any) -> None:
        if self._use_engine_oco:
            return
        order_id = str(getattr(trade, "order_id", "") or "")
        if not order_id:
            return

        group_id = self._oco_order_to_group.get(order_id)
        if not group_id:
            return

        group_orders = self._oco_groups.get(group_id, set())
        peer_orders = [oid for oid in group_orders if oid != order_id]
        for peer_order_id in peer_orders:
            self.cancel_order(peer_order_id)

        self._remove_oco_group(group_id)

    def _detach_oco_order(self, order_id: str) -> None:
        old_group = self._oco_order_to_group.get(order_id)
        if not old_group:
            return
        group_orders = self._oco_groups.get(old_group)
        if group_orders is not None:
            group_orders.discard(order_id)
            if len(group_orders) <= 1:
                self._remove_oco_group(old_group)
        self._oco_order_to_group.pop(order_id, None)

    def _remove_oco_group(self, group_id: str) -> None:
        group_orders = self._oco_groups.pop(group_id, set())
        for oid in group_orders:
            self._oco_order_to_group.pop(oid, None)

    def buy(
        self,
        symbol: Optional[str] = None,
        quantity: Optional[float] = None,
        price: Optional[float] = None,
        time_in_force: Optional[TimeInForce] = None,
        trigger_price: Optional[float] = None,
        tag: Optional[str] = None,
        fill_mode: Optional["FillMode"] = None,
        slippage: Optional[Dict[str, Any]] = None,
        commission: Optional[Dict[str, Any]] = None,
    ) -> OrderReceipt:
        """
        买入下单.

        Args:
            symbol: 标的代码 (如果不填, 默认使用当前 Bar/Tick 的 symbol)
            quantity: 数量 (如果不填, 使用 Sizer 计算)
            price: 限价 (None 为市价)
            time_in_force: 订单有效期
            trigger_price: 触发价 (止损/止盈)
            tag: 订单标签

        Returns:
            OrderReceipt: 下单回执，含全部腿 id（可能拆腿）；
                str() 取 group_id，.primary 取首个订单 id，
                .order_ids 取全部腿 id。回测与实盘均返回该类型。
        """
        return _buy_impl(
            self,
            symbol,
            quantity,
            price,
            time_in_force,
            trigger_price,
            tag,
            fill_mode=fill_mode,
            slippage=slippage,
            commission=commission,
        )

    def sell(
        self,
        symbol: Optional[str] = None,
        quantity: Optional[float] = None,
        price: Optional[float] = None,
        time_in_force: Optional[TimeInForce] = None,
        trigger_price: Optional[float] = None,
        tag: Optional[str] = None,
        fill_mode: Optional["FillMode"] = None,
        slippage: Optional[Dict[str, Any]] = None,
        commission: Optional[Dict[str, Any]] = None,
    ) -> OrderReceipt:
        """
        卖出下单.

        Args:
            symbol: 标的代码 (如果不填, 默认使用当前 Bar/Tick 的 symbol)
            quantity: 数量 (如果不填, 默认卖出当前标的所有持仓)
            price: 限价 (None 为市价)
            time_in_force: 订单有效期
            trigger_price: 触发价 (止损/止盈)
            tag: 订单标签

        Returns:
            OrderReceipt: 下单回执，含全部腿 id（可能拆腿）；
                str() 取 group_id，.primary 取首个订单 id，
                .order_ids 取全部腿 id。回测与实盘均返回该类型。
        """
        return _sell_impl(
            self,
            symbol,
            quantity,
            price,
            time_in_force,
            trigger_price,
            tag,
            fill_mode=fill_mode,
            slippage=slippage,
            commission=commission,
        )

    def submit_order(
        self,
        symbol: Optional[str] = None,
        side: str = "Buy",
        quantity: Optional[float] = None,
        price: Optional[float] = None,
        time_in_force: Optional[TimeInForce | str] = None,
        trigger_price: Optional[float] = None,
        tag: Optional[str] = None,
        client_order_id: Optional[str] = None,
        order_type: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
        broker_options: Optional[Dict[str, Any]] = None,
        trail_offset: Optional[float] = None,
        trail_reference_price: Optional[float] = None,
        fill_mode: Optional["FillMode"] = None,
        slippage: Optional[Dict[str, Any]] = None,
        commission: Optional[Dict[str, Any]] = None,
        position_effect: Optional[str] = None,
        reduce_only: bool = False,
        asset_type: str = "stock",
    ) -> OrderReceipt:
        """
        统一下单接口.

        该接口在回测与实盘模式均可调用，实盘模式下会由 run_live 注入增强能力。

        Returns:
            OrderReceipt: 下单回执，含全部腿 id（可能拆腿）；
                str() 取 group_id，.primary 取首个订单 id，
                .order_ids 取全部腿 id。回测与实盘均返回该类型。
        """
        return _submit_order_impl(
            self,
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=price,
            time_in_force=time_in_force,
            trigger_price=trigger_price,
            tag=tag,
            client_order_id=client_order_id,
            order_type=order_type,
            extra=extra,
            broker_options=broker_options,
            trail_offset=trail_offset,
            trail_reference_price=trail_reference_price,
            fill_mode=fill_mode,
            slippage=slippage,
            commission=commission,
            position_effect=position_effect,
            reduce_only=reduce_only,
            asset_type=asset_type,
        )

    def can_submit_client_order(self, client_order_id: str) -> bool:
        """
        检查 client_order_id 是否可再次提交.

        该方法在 run_live 的 broker_live 模式下会被注入真实实现。
        """
        _ = client_order_id
        return True

    def get_execution_capabilities(self) -> Dict[str, Any]:
        """获取当前执行能力描述."""
        return _get_execution_capabilities_impl(self)

    def get_last_target_positions_plan(self) -> Dict[str, Any]:
        """获取最近一次 rebalance_positions() 生成的调仓计划."""
        return _get_last_target_positions_plan_impl(self)

    def place_trailing_stop(
        self,
        symbol: str,
        quantity: float,
        trail_offset: float,
        side: str = "Sell",
        trail_reference_price: Optional[float] = None,
        time_in_force: Optional[TimeInForce] = None,
        tag: Optional[str] = None,
    ) -> OrderReceipt:
        """创建跟踪止损单 (StopTrail)."""
        if quantity <= 0:
            raise ValueError("quantity must be > 0")
        if trail_offset <= 0:
            raise ValueError("trail_offset must be > 0")
        return self.submit_order(
            symbol=symbol,
            side=side,
            quantity=quantity,
            time_in_force=time_in_force,
            tag=tag,
            order_type="StopTrail",
            trail_offset=trail_offset,
            trail_reference_price=trail_reference_price,
        )

    def place_trailing_stop_limit(
        self,
        symbol: str,
        quantity: float,
        price: float,
        trail_offset: float,
        side: str = "Sell",
        trail_reference_price: Optional[float] = None,
        time_in_force: Optional[TimeInForce] = None,
        tag: Optional[str] = None,
    ) -> OrderReceipt:
        """创建跟踪止损限价单 (StopTrailLimit)."""
        if quantity <= 0:
            raise ValueError("quantity must be > 0")
        if price <= 0:
            raise ValueError("price must be > 0")
        if trail_offset <= 0:
            raise ValueError("trail_offset must be > 0")
        return self.submit_order(
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=price,
            time_in_force=time_in_force,
            tag=tag,
            order_type="StopTrailLimit",
            trail_offset=trail_offset,
            trail_reference_price=trail_reference_price,
        )

    @property
    def cash(self) -> float:
        """当前可用现金（等同旧 get_cash()）."""
        return _get_cash_impl(self)

    @property
    def buying_power(self) -> float:
        """可用买入力（含本回调已提交卖单的预期回笼；用于卖出后为买单定量）."""
        return _get_buying_power_impl(self)

    @property
    def equity(self) -> float:
        """当前账户总权益（现金 + 持仓市值，权威只读；等同旧 get_portfolio_value()）."""
        return _get_portfolio_value_impl(self)

    @property
    def stats(self) -> "StrategyStats":
        """运行时绩效统计快照（口径同 ``result.metrics``）."""
        from .strategy_stats import build_strategy_stats

        return build_strategy_stats(self)

    @property
    def draw(self) -> "DrawingApi":
        """在 K 线上画线/框/标注/折线/斐波那契/表格，见 ``akquant.strategy_drawing``."""
        api = getattr(self, "_drawing_api", None)
        if api is None:
            from .strategy_drawing import DrawingApi

            api = DrawingApi(self)
            self._drawing_api = api
        return api

    @property
    def option(self) -> "OptionApi":
        """期权入口(合约、期权链、持仓、距到期天数、定价与对冲).

        实现见 ``strategy_option``.
        """
        api = getattr(self, "_option_api", None)
        if api is None:
            from .strategy_option import OptionApi

            api = OptionApi(self)
            self._option_api = api
        return api

    def _inject_cost_config(
        self,
        *,
        commission_policy: Optional[Dict[str, Any]] = None,
        min_commission: Optional[float] = None,
        stamp_tax_rate: Optional[float] = None,
        stamp_tax_schedule: Any = None,
        transfer_fee_rate: Optional[float] = None,
        lot_size: Any = None,
    ) -> None:
        """框架内部写入成本/手数配置(绕过费率只读 setter)。None 表示不覆盖既有值."""
        cfg = self._cost_config
        if commission_policy is not None:
            cfg["commission_policy"] = dict(commission_policy)
        if min_commission is not None:
            cfg["min_commission"] = float(min_commission)
        if stamp_tax_rate is not None:
            cfg["stamp_tax_rate"] = float(stamp_tax_rate)
        if stamp_tax_schedule is not None:
            cfg["stamp_tax_schedule"] = list(stamp_tax_schedule)
        if transfer_fee_rate is not None:
            cfg["transfer_fee_rate"] = float(transfer_fee_rate)
        if lot_size is not None:
            cfg["lot_size"] = lot_size

    @property
    def commission_policy(self) -> Dict[str, Any]:
        """佣金策略(只读; type: percent/fixed/per_unit).

        经 run_backtest/BacktestConfig 配置。
        """
        return cast(Dict[str, Any], self._cost_config["commission_policy"])

    @commission_policy.setter
    def commission_policy(self, value: Any) -> None:
        raise AttributeError(
            "commission_policy 是回测配置项，请用 "
            'run_backtest(commission_policy={"type":"percent","value":0.0003}) '
            "或 BacktestConfig 设置，不要写 self.commission_policy。"
        )

    @property
    def commission_rate(self) -> float:
        """佣金率只读视图(percent 策略取 value, 否则 0.0).

        写请用 run_backtest(commission_rate=)。
        """
        policy = self._cost_config["commission_policy"]
        if str(policy.get("type", "percent")).strip().lower() == "percent":
            return float(policy.get("value", 0.0) or 0.0)
        return 0.0

    @commission_rate.setter
    def commission_rate(self, value: Any) -> None:
        raise AttributeError(
            "commission_rate 是回测配置项，请用 run_backtest(commission_rate=0.0003) "
            "或 BacktestConfig 设置，不要写 self.commission_rate。"
        )

    @property
    def min_commission(self) -> float:
        """最低佣金(只读)。经 run_backtest(min_commission=)/BacktestConfig 配置."""
        return float(self._cost_config["min_commission"])

    @min_commission.setter
    def min_commission(self, value: Any) -> None:
        raise AttributeError(
            "min_commission 是回测配置项，请用 run_backtest(min_commission=) "
            "或 BacktestConfig 设置，不要写 self.min_commission。"
        )

    @property
    def stamp_tax_rate(self) -> float:
        """印花税率(只读; 卖出侧).

        经 run_backtest(stamp_tax_rate=)/BacktestConfig 或
        StrategyConfig(stamp_tax_schedule=..., stamp_tax_rate=...) 配置。按时间表
        查表时返回**当前 bar 成交日**适用的税率; 还没有 bar(如 ``on_start``)时
        返回时间表最新一档。
        """
        schedule = self._cost_config.get("stamp_tax_schedule") or ()
        now = self.now
        if schedule and now is not None:
            day = now.date()
            rate = None
            for effective, value in schedule:
                if effective <= day:
                    rate = float(value)
            return rate if rate is not None else float(schedule[0][1])
        return float(self._cost_config["stamp_tax_rate"])

    @stamp_tax_rate.setter
    def stamp_tax_rate(self, value: Any) -> None:
        raise AttributeError(
            "stamp_tax_rate 是回测配置项，请用 run_backtest(stamp_tax_rate=) "
            "或 BacktestConfig 设置，不要写 self.stamp_tax_rate。"
        )

    @property
    def transfer_fee_rate(self) -> float:
        """过户费率(只读)。经 run_backtest(transfer_fee_rate=)/BacktestConfig 配置."""
        return float(self._cost_config["transfer_fee_rate"])

    @transfer_fee_rate.setter
    def transfer_fee_rate(self, value: Any) -> None:
        raise AttributeError(
            "transfer_fee_rate 是回测配置项，请用 run_backtest(transfer_fee_rate=) "
            "或 BacktestConfig 设置，不要写 self.transfer_fee_rate。"
        )

    @property
    def lot_size(self) -> Any:
        """最小交易单位(可写; int 或 Dict[str, int])。默认 1(美股/加密), A股设 100."""
        return self._cost_config["lot_size"]

    @lot_size.setter
    def lot_size(self, value: Any) -> None:
        self._cost_config["lot_size"] = value

    @property
    def freq(self) -> Optional[str]:
        """数据周期(只读; 如 ``"1min"`` / ``"5min"`` / ``"1d"``).

        回测侧由 ``run_backtest(freq=)`` 设置, 实盘侧由行情网关回填
        (klinedata 把自己的 ``period="M1"`` 转成 ``"1min"`` 注入, 表示统一用
        回测侧口径, 策略代码无需按 broker 分支)。

        **拿不到周期时为 ``None``**, 常见于: 纯 bar 回测未传 ``freq``、CTP 等
        只有逐笔源的网关、trader-only broker(无行情通道)。此时**不从数据推断**
        —— 相邻 bar 的时间戳差会被停牌、跨日、午休误导, 而一个错误的周期比
        没有周期更危险(按周期折年化会静默错一个数量级)。请显式处理 ``None``。

        :return: 周期字符串, 未知时 ``None``
        """
        return cast(Optional[str], getattr(self, "_framework_freq", None))

    @freq.setter
    def freq(self, value: Any) -> None:
        raise AttributeError(
            "freq 是只读属性(数据粒度由数据源决定, 策略改它不会真的改变粒度): "
            "回测请用 run_backtest(freq='1min'), "
            "实盘请用 run_live(gateway_options={'period': 'M1'})。"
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

    @property
    def is_live(self) -> bool:
        """当前是否处在实盘会话里(只读), 供回测与实盘共用的策略代码分支.

        ``run_live`` 启动的会话里为 ``True``: 模拟盘(``trading_mode="paper"``, 含回放
        行情 ``broker="replay"``)与经柜台交易(``trading_mode="broker_live"``)都算, 不
        区分两者。``run_backtest``、``run_grid_search``、``run_walk_forward``、
        ``run_from_checkpoint`` 里为 ``False``。

        - 从 ``on_start`` 起就是本次运行的值, 直到 ``on_stop`` 结束(实盘会话的
          ``on_stop`` 里仍为 ``True``); 主策略、各槽位策略与指标脚本一致。函数式策略用
          ``ctx.is_live``, ``initialize`` 里也可读。
        - 策略类的 ``__init__`` 里还没交给运行入口, 为 ``False``; ``run_live`` 返回后
          恢复为 ``False``。
        - 不随 pickle 保存: 恢复出来的实例为 ``False``, 直到再次交给 ``run_live``。

        典型用法是包住只能在实盘会话里调用的接口, 如 ``replace_history``::

            if self.is_live:
                self.replace_history(new_history)

        :return: 实盘会话里为 ``True``, 否则为 ``False``
        """
        return bool(getattr(self, "_framework_is_live", False))

    @is_live.setter
    def is_live(self, value: Any) -> None:
        raise AttributeError(
            "is_live 是只读属性: 由运行入口决定(run_live 的会话里为 True, 回测为 "
            "False), 不能赋值; 策略自己的标记请换一个属性名"
        )

    def order_target(
        self,
        symbol: Optional[str] = None,
        target: Optional[float] = None,
        price: Optional[float] = None,
        **kwargs: Any,
    ) -> Optional[str]:
        """
        调整仓位到目标数量.

        :param symbol: 标的代码 (不填默认当前 Bar/Tick 的 symbol)
        :param target: 目标持仓数量 (例如 100, -100)
        :param price: 限价 (可选)
        :param kwargs: 其他下单参数; 另接受 ``allow_quantity_auto_resize``
            (缺省不缩量): 传 True 时买入方向资金不足缩到买得起的最大整手数
        :return: 本次调仓产生的订单 ID; 若无需交易则返回 None
        """
        return _order_target_impl(self, symbol, target, price, **kwargs)

    def _calculate_max_buy_qty(self, symbol: str, price: float, cash: float) -> float:
        """
        计算考虑费率后的最大可买数量.

        :param symbol: 标的代码
        :param price: 交易价格
        :param cash: 可用资金
        :return: 最大可买数量
        """
        return _calculate_max_buy_qty_impl(self, symbol, price, cash)

    def order_target_value(
        self,
        symbol: Optional[str] = None,
        target_value: Optional[float] = None,
        price: Optional[float] = None,
        **kwargs: Any,
    ) -> Optional[str]:
        """
        调整仓位到目标价值.

        :param symbol: 标的代码 (不填默认当前 Bar/Tick 的 symbol)
        :param target_value: 目标持仓价值
        :param price: 限价 (可选)
        :param kwargs: 其他下单参数; 另接受 ``allow_quantity_auto_resize``
            (缺省 True): 买入方向资金不足时缩到买得起的最大整手数而不是整单
            被拒(回测与 paper), 传 False 恢复整单校验
        :return: 本次调仓产生的订单 ID; 若无需交易或无法定价则返回 None
        """
        return _order_target_value_impl(self, symbol, target_value, price, **kwargs)

    def order_target_percent(
        self,
        symbol: Optional[str] = None,
        target_percent: Optional[float] = None,
        price: Optional[float] = None,
        **kwargs: Any,
    ) -> Optional[str]:
        """
        调整仓位到目标百分比.

        :param symbol: 标的代码 (不填默认当前 Bar/Tick 的 symbol)
        :param target_percent: 目标持仓比例 (0.5 = 50%)
        :param price: 限价 (可选)
        :param kwargs: 其他下单参数; 另接受 ``allow_quantity_auto_resize``
            (缺省 True): 买入方向资金不足时缩到买得起的最大整手数而不是整单
            被拒(回测与 paper), 传 False 恢复整单校验
        :return: 本次调仓产生的订单 ID; 若无需交易则返回 None
        """
        return _order_target_percent_impl(self, symbol, target_percent, price, **kwargs)

    def rebalance_weights(
        self,
        target_weights: Dict[str, float],
        price_map: Optional[Dict[str, float]] = None,
        liquidate_unmentioned: bool = False,
        allow_leverage: bool = False,
        rebalance_tolerance: float = 0.0,
        **kwargs: Any,
    ) -> List[str]:
        """
        按多标的目标权重调仓.

        :param target_weights: 目标权重字典 {symbol: weight}
        :param price_map: 每个标的的委托价格字典（可选）
        :param liquidate_unmentioned: 是否清仓未出现在目标权重中的现有持仓
        :param allow_leverage: 是否允许目标权重和超过 1.0
        :param rebalance_tolerance: 调仓容忍阈值（按组合市值比例）
        :param kwargs: 其他下单参数; 另接受 ``allow_quantity_auto_resize``
            (缺省 True): 买入方向资金不足时缩到买得起的最大整手数而不是整单
            被拒(回测与 paper), 传 False 恢复整单校验
        :return: 本次调仓产生的所有订单 ID 列表 (无交易时为空列表)
        """
        return _rebalance_weights_impl(
            self,
            target_weights,
            price_map,
            liquidate_unmentioned,
            allow_leverage,
            rebalance_tolerance,
            **kwargs,
        )

    def rebalance_positions(
        self,
        target_positions: Dict[str, float],
        price_map: Optional[Dict[str, float]] = None,
        liquidate_unmentioned: bool = False,
        rebalance_tolerance: float = 0.0,
        allow_short: Optional[bool] = None,
        strict_short_capability: bool = True,
        missing_price_mode: str = "ignore",
        **kwargs: Any,
    ) -> List[str]:
        """
        按多标的目标持仓数量调仓，支持正负目标仓位.

        :param target_positions: 目标持仓数量字典 {symbol: quantity}
        :param price_map: 每个标的的委托价格字典（可选）
        :param liquidate_unmentioned: 是否将未出现的现有持仓调到 0
        :param rebalance_tolerance: 调仓容忍阈值（按绝对数量）
        :param allow_short: 是否允许负目标仓位；默认按执行环境能力自动推断
        :param strict_short_capability: 当执行环境未声明可做空时是否严格拒绝
        :param missing_price_mode: price_map 缺项时的处理方式: ignore / skip / fail
        :param kwargs: 其他下单参数; 另接受 ``allow_quantity_auto_resize``
            (缺省不缩量): 传 True 时买入方向资金不足缩到买得起的最大整手数
        :return: 本次调仓产生的所有订单 ID 列表 (无交易时为空列表)
        """
        return _rebalance_positions_impl(
            self,
            target_positions,
            price_map,
            liquidate_unmentioned,
            rebalance_tolerance,
            allow_short,
            strict_short_capability,
            missing_price_mode,
            **kwargs,
        )

    def close_position(self, symbol: Optional[str] = None) -> Optional[str]:
        """
        平仓 (Close Position).

        卖出/买入以抵消当前持仓.

        Args:
            symbol: 标的代码 (如果不填, 默认使用当前 Bar/Tick 的 symbol)

        Returns:
            Optional[str]: 平仓单的订单号; 当前无持仓(无需交易)时为 None
        """
        return _close_position_impl(self, symbol)

    def short(
        self,
        symbol: Optional[str] = None,
        quantity: Optional[float] = None,
        price: Optional[float] = None,
        time_in_force: Optional[TimeInForce] = None,
        trigger_price: Optional[float] = None,
        tag: Optional[str] = None,
        fill_mode: Optional["FillMode"] = None,
        slippage: Optional[Dict[str, Any]] = None,
        commission: Optional[Dict[str, Any]] = None,
        reduce_only: bool = False,
    ) -> Optional[Any]:
        """
        卖出开空 (Short Sell).

        Args:
            symbol: 标的代码 (如果不填, 默认使用当前 Bar/Tick 的 symbol)
            quantity: 数量。不填时不经 Sizer: 持有多头则全部卖出, 空仓则不下单;
                开空请显式给数量
            price: 限价 (None 为市价)
            time_in_force: 订单有效期
            trigger_price: 触发价 (止损/止盈)

        Returns:
            Optional[OrderReceipt]: 委托回执 (与 buy/sell 同形); 没有单可下时为 None
        """
        return _short_impl(
            self,
            symbol,
            quantity,
            price,
            time_in_force,
            trigger_price,
            tag,
            fill_mode,
            slippage,
            commission,
            reduce_only,
        )

    def cover(
        self,
        symbol: Optional[str] = None,
        quantity: Optional[float] = None,
        price: Optional[float] = None,
        time_in_force: Optional[TimeInForce] = None,
        trigger_price: Optional[float] = None,
        tag: Optional[str] = None,
        fill_mode: Optional["FillMode"] = None,
        slippage: Optional[Dict[str, Any]] = None,
        commission: Optional[Dict[str, Any]] = None,
        reduce_only: bool = False,
    ) -> Optional[Any]:
        """
        买入平空 (Buy to Cover).

        Args:
            symbol: 标的代码 (如果不填, 默认使用当前 Bar/Tick 的 symbol)
            quantity: 数量 (如果不填, 默认平掉当前标的所有空头持仓)
            price: 限价 (None 为市价)
            time_in_force: 订单有效期
            trigger_price: 触发价 (止损/止盈)

        Returns:
            Optional[OrderReceipt]: 委托回执 (与 buy/sell 同形); 无空头持仓时为 None
        """
        return _cover_impl(
            self,
            symbol,
            quantity,
            price,
            time_in_force,
            trigger_price,
            tag,
            fill_mode,
            slippage,
            commission,
            reduce_only,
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
