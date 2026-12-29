"""策略生命周期与运行配置 mixin.

从 ``strategy.py`` 拆出, 由 :class:`akquant.strategy.Strategy` 继承: 运行配置属性
(``runtime_config`` 及阈值/错误处理开关)、恢复/预热读数(``is_restored``/
``preload_bars``)、启停钩子(``on_start``/``on_resume``/``on_stop`` 及内部派发)、
日志与用户消息出口(``log``/``notify``)以及 ``_last_quotes`` 盘口缓存。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, Literal, Optional, Tuple, Union, cast

from .akquant import Bar, Tick
from .bar_batch import flush_at_replay_end as _flush_bars_at_replay_end
from .state_store import STATE_SESSION_ATTR
from .strategy_events import _close_forming_drawings
from .strategy_framework_hooks import (
    call_user_callback as _call_user_callback_impl,
)
from .strategy_framework_hooks import (
    ensure_framework_state as _ensure_framework_state_impl,
)
from .strategy_logging import log as _log_impl
from .strategy_notify import notify as _notify_impl
from .strategy_preload import replay_preload_history
from .strategy_runtime_config import (
    StrategyRuntimeConfig,
    removed_precise_boundary_message,
)


class _LifecycleMixin:
    """启停钩子、运行配置与日志/消息出口 (公开 API 的 mixin 宿主)."""

    if TYPE_CHECKING:
        _framework_live_stop_dispatched: bool
        _indicator_auto_name_counts_at_start: Dict[str, int]
        _runtime_config: StrategyRuntimeConfig
        _start_initialized: bool
        _stats_final: bool
        current_tick: Optional[Tick]

        def _check_symbol_data_coverage(self) -> None: ...
        def _check_warmup_symbol_coverage(self) -> None: ...
        def _check_incremental_hl_bar_coverage(self) -> None: ...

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
