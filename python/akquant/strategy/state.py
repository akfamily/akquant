"""Strategy 构造与 pickle 状态辅助（从 strategy.py 抽出）.

``Strategy.__new__`` / ``__getstate__`` / ``__setstate__`` 的实现；``strategy``
继续以同名方法调用这些函数，行为不变。
"""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from typing import Any, Dict, Literal, Optional, Tuple, cast

from ..akquant import _StrategyBookkeeping
from ..indicator_declaration import IndicatorBinding, IndicatorComponentBinding
from ..sizer import FixedSize
from ..state_store import STATE_SESSION_ATTR
from .framework_hooks import (
    ensure_framework_state as _ensure_framework_state_impl,
)
from .preload import PHASE_RUN
from .run_info import EMPTY_RUN_INFO
from .runtime_config import StrategyRuntimeConfig


def new_strategy_instance(cls: Any, *args: Any, **kwargs: Any) -> Any:
    """Create a new Strategy instance."""
    instance = object.__new__(cls)
    # 初始化默认属性，确保 pickle 恢复前也有这些字段
    instance._is_restored = False
    instance.ctx = None
    instance.execution_mode = None

    from ..execution.sim import SimExecution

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
    # 持仓 bar 计数、上一根持仓方向、per-symbol warmup 计数与全局 bar 计数存
    # Rust 簿记对象(见 src/engine/python/bookkeeping.rs)。Strategy 上的
    # _hold_bars / _last_position_signs / _symbol_bar_counts 是只读快照属性,
    # _bar_count 是读写代理, 都转发到这个对象。
    instance._bookkeeping = _StrategyBookkeeping()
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


def strategy_getstate(self: Any) -> Dict[str, Any]:
    """Pickle 序列化支持.

    排除运行时上下文 (ctx) 和临时对象 (current_bar, current_tick).
    """
    state: Dict[str, Any] = self.__dict__.copy()
    # 簿记状态存 Rust 对象(不可 pickle): 存档仍写旧格式的四个键, 旧版 akquant
    # 读新存档时照旧能恢复; 本版恢复时由 __setstate__ 从这四个键重建簿记对象。
    bookkeeping = state.pop("_bookkeeping", None)
    if bookkeeping is not None:
        # 三张表写回 defaultdict: 旧版 akquant 读存档时依赖缺键自动补 0/0.0
        # (如 ``_last_position_signs[symbol]``、``_symbol_bar_counts[symbol]``),
        # 写成普通 dict 会让旧版遇到未出现过的 symbol 抛 KeyError。
        state["_hold_bars"] = defaultdict(int, bookkeeping.hold_bars_snapshot())
        state["_last_position_signs"] = defaultdict(
            float, bookkeeping.last_position_signs_snapshot()
        )
        state["_symbol_bar_counts"] = defaultdict(
            int, bookkeeping.symbol_bar_counts_snapshot()
        )
        state["_bar_count"] = int(bookkeeping.bar_count)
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
    # 已确保过的历史容量绑着上下文对象(见 strategy.history), 是会话级运行时状态;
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


def strategy_setstate(self: Any, state: Dict[str, Any]) -> None:
    """Pickle 反序列化支持."""
    self.__dict__.update(state)
    # 簿记状态存 Rust 对象: 从旧格式的四个键重建(旧存档可能缺 _symbol_bar_counts,
    # 也可能四个键存的是 defaultdict; 缺的键按空表/0 处理)。旧键从 __dict__ 摘掉,
    # 避免属性查找被它们遮住。必须在下面判断 "_symbol_bar_counts" not in state
    # 之前完成, 但判据读的是入参 state, 不受影响。
    self.__dict__.pop("_bookkeeping", None)
    legacy_hold_bars = self.__dict__.pop("_hold_bars", None)
    legacy_signs = self.__dict__.pop("_last_position_signs", None)
    legacy_counts = self.__dict__.pop("_symbol_bar_counts", None)
    self._bookkeeping = _StrategyBookkeeping.from_snapshot(
        hold_bars=dict(legacy_hold_bars) if legacy_hold_bars is not None else None,
        last_position_signs=(dict(legacy_signs) if legacy_signs is not None else None),
        symbol_bar_counts=dict(legacy_counts) if legacy_counts is not None else None,
        bar_count=int(self.__dict__.pop("_bar_count", 0) or 0),
    )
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
    # self.__dict__, 因为 __new__ 已经预置了空的簿记对象, naive hasattr 永远
    # 为真, 只有看"传入 snapshot 是否带这个 key"才能识别出这是一份旧存档。
    # 置位后交给 on_bar_event 首次遇到每个 symbol 时按实际恢复的历史深度回填
    # (见 strategy/events.py::_backfill_symbol_warmup_count),
    # 而不是无条件从 0 重新计数, 也不是无条件当作已攒满放行。
    self._symbol_bar_counts_needs_history_backfill = "_symbol_bar_counts" not in state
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
            portfolio_update_eps=float(self.__dict__.pop("portfolio_update_eps", 0.0)),
            error_mode=cast(
                Literal["raise", "continue", "legacy"],
                str(self.__dict__.pop("error_mode", "raise")),
            ),
            re_raise_on_error=bool(self.__dict__.pop("re_raise_on_error", True)),
        )
    self.ctx = None
    if getattr(self, "execution", None) is None:
        from ..execution.sim import SimExecution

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
