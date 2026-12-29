"""策略事件回调与引擎派发 mixin.

从 ``strategy.py`` 拆出, 由 :class:`akquant.strategy.Strategy` 继承: 用户可重写的
行情/订单/生命周期事件回调 (``on_bar``/``on_tick``/``on_order``/``on_trade``/
``on_before_trading``/``on_bars`` 等)、机器学习滚动训练钩子, 以及引擎调用策略的
内部派发入口 (``_on_*_event`` 与 ``_on_*_and_flush``)。实现仍在 ``strategy_events.py``
/ ``strategy_ml.py`` 等模块。
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import pandas as pd

from .akquant import Bar, StrategyContext, Tick, TimeInForce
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
from .strategy_ml import auto_configure_model as _auto_configure_model_impl
from .strategy_ml import current_validation_window as _current_validation_window_impl
from .strategy_ml import is_model_ready as _is_model_ready_impl
from .strategy_ml import on_train_signal as _on_train_signal_impl
from .strategy_order_events import (
    check_order_events as _check_order_events_impl,
)
from .strategy_order_events import (
    flush_terminal_expiry_events as _flush_terminal_expiry_events_impl,
)
from .strategy_window import on_window_bar_event as _on_window_bar_event_impl

if TYPE_CHECKING:
    from .bar_batch import BarBatch
    from .ml.model import QuantModel
    from .sizer import Sizer


class _EventCallbacksMixin:
    """事件回调与引擎派发入口 (公开 API 的 mixin 宿主)."""

    if TYPE_CHECKING:
        model: Optional[QuantModel]
        sizer: Sizer
        current_bar: Optional[Bar]
        _pending_engine_oco_groups: List[Tuple[str, str, str]]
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
