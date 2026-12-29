"""策略时间/定时器/行情属性 mixin.

从 ``strategy.py`` 拆出, 由 :class:`akquant.strategy.Strategy` 继承; 方法实现仍在
``strategy_scheduler.py`` / ``strategy_time.py``, 本模块只承载公开方法的定义与文档。
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, List, Optional, Union

import pandas as pd

from .akquant import Bar, StrategyContext, Tick, TradingSession
from .strategy_scheduler import _nth_per_group as _nth_per_group_impl
from .strategy_scheduler import schedule as _schedule_impl
from .strategy_scheduler import schedule_daily as _schedule_daily_impl
from .strategy_scheduler import schedule_monthly as _schedule_monthly_impl
from .strategy_scheduler import schedule_weekly as _schedule_weekly_impl
from .strategy_time import format_time as _format_time_impl
from .strategy_time import now as _now_impl
from .strategy_time import to_local_time as _to_local_time_impl


class _ScheduleMixin:
    """时间、交易日历、定时器与当前行情属性 (公开 API 的 mixin 宿主)."""

    if TYPE_CHECKING:
        ctx: Optional[StrategyContext]
        current_bar: Optional[Bar]
        current_tick: Optional[Tick]
        _market_rules_config: Any
        _market_rules_resolver: Any
        _trading_days: List[pd.Timestamp]

        def _resolve_symbol(self, symbol: Optional[str] = None) -> str: ...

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
    def market_rules(self) -> Any:
        """本次运行生效的运行级市场规则配置 (``MarketRulesConfig``)."""
        return self._market_rules_config

    @property
    def market_rules_resolver(self) -> Any:
        """本次运行生效的每日状态与数量规则解析器."""
        return self._market_rules_resolver

    @property
    def now(self) -> Optional[pd.Timestamp]:
        """
        获取当前回测时间的本地时间表示.

        如果当前没有 Bar 或 Tick，则返回 None.
        """
        return _now_impl(self)
