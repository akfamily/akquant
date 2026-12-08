"""周线、月线窗口与日线预热: 1 分钟线执行, 月线和周线定方向.

策略在 1 分钟线上交易, 同时要看月线和周线上的均线。两件事要解决:

1. **周线、月线从哪来**: ``subscribe_bars("1w")`` / ``subscribe_bars("1mon")`` 由
   引擎直接从分钟线聚合, 按交易日所在的自然周、自然月分组, 窗口 bar 的时间戳是该周、
   月最后一个交易日的收盘时刻。不需要在策略里自己合成。

2. **指标什么时候有值**: 窗口历史默认只能从回测区间内的分钟线攒。月线上的 6 周期
   均线要先跑 6 个月的分钟数据才有第一个值。``run_backtest(window_preload=...)``
   用回测区间之前的日线给日线、周线、月线窗口预热, 指标在第一根分钟线上就有值。

``window_preload`` 有两种写法, 本示例各跑一遍并与不预热的结果对比:

- ``{"1d": 日线数据}``: 直接给日线;
- 函数 ``f(symbols, freq, count)``: 按需取数。只有策略订阅了日线、周线或月线窗口时
  才调用一次, ``count`` 是建议的日线根数。调用方事先不知道策略订阅了什么时用它。

日线不必精确裁剪: 时间不早于分钟线第一根 bar 的日线会被丢弃(那些交易日由分钟线
聚合), 衔接处正在形成的周、月窗口由分钟线接着并入。日线的复权口径须与分钟线一致。

实盘不需要自己准备日线: 行情源提供 ``GatewayBundle.period_history_provider`` 时,
``run_live`` 启动前自动取日线预热。详见 docs/zh/advanced/multi_timeframe_feed_api.md
的「用日线预热日线、周线、月线窗口」一节。
"""

from typing import Any, Dict, List, Optional

import akquant as aq
import numpy as np
import pandas as pd

SYMBOL = "600000.SH"
TZ = "Asia/Shanghai"
MONTH_PERIOD = 6
WEEK_PERIOD = 4


def trading_days(start: str, end: str) -> pd.DatetimeIndex:
    """示例数据的交易日: 取工作日并去掉内置交易所日历里的休市日."""
    days = pd.bdate_range(start, end)
    closed = {
        pd.Timestamp(day)
        for day in (
            "2024-01-01",
            "2024-02-09",
            "2024-02-12",
            "2024-02-13",
            "2024-02-14",
            "2024-02-15",
            "2024-02-16",
            "2024-04-04",
            "2024-04-05",
            "2024-05-01",
            "2024-05-02",
            "2024-05-03",
            "2024-06-10",
            "2024-09-16",
            "2024-09-17",
            "2024-10-01",
            "2024-10-02",
            "2024-10-03",
            "2024-10-04",
            "2024-10-07",
        )
    }
    return pd.DatetimeIndex([day for day in days if day not in closed])


def make_daily(start: str, end: str) -> pd.DataFrame:
    """生成日线(只有日期的时间戳按该交易日收盘处理)."""
    days = trading_days(start, end)
    rng = np.random.default_rng(7)
    close = 10.0 + np.cumsum(rng.normal(0.03, 0.05, len(days)))
    return pd.DataFrame(
        {
            "open": close - 0.02,
            "high": close + 0.05,
            "low": close - 0.05,
            "close": close,
            "volume": 240_000.0,
        },
        index=days,
    )


def make_minutes(start: str, end: str, last_close: float) -> pd.DataFrame:
    """生成 1 分钟线: 每个交易日 09:31～11:30、13:01～15:00 共 240 根."""
    stamps: List[pd.Timestamp] = []
    for day in trading_days(start, end):
        date = day.strftime("%Y-%m-%d")
        stamps += list(pd.date_range(f"{date} 09:31", f"{date} 11:30", freq="1min"))
        stamps += list(pd.date_range(f"{date} 13:01", f"{date} 15:00", freq="1min"))
    rng = np.random.default_rng(11)
    close = last_close + np.cumsum(rng.normal(0.0, 0.005, len(stamps)))
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 0.01,
            "low": close - 0.01,
            "close": close,
            "volume": 1000.0,
        },
        index=pd.DatetimeIndex(stamps).tz_localize(TZ),
    )


def month_sma() -> Any:
    """月线均线(每个标的一个新实例)."""
    return aq.SMA(MONTH_PERIOD)


def week_sma() -> Any:
    """周线均线(每个标的一个新实例)."""
    return aq.SMA(WEEK_PERIOD)


class MonthWeekTrend(aq.Strategy):
    """月线、周线均线同时向上才在分钟线上开仓."""

    def __init__(self) -> None:
        """订阅周线、月线窗口, 并声明按这两个周期驱动的均线."""
        super().__init__()
        self.subscribe_bars("1w", callback=self.on_week)
        self.subscribe_bars("1mon", callback=self.on_month)
        self.sma_month = self.I(factory=month_sma, name="sma_month", freq="1mon")
        self.sma_week = self.I(factory=week_sma, name="sma_week", freq="1w")
        # 要用 get_history 读窗口历史就得声明保留长度(指标本身不依赖它)
        self.set_history_depth(MONTH_PERIOD)
        self.first: Dict[str, Any] = {}
        self.closed: List[str] = []

    def on_week(self, bar: aq.Bar) -> None:
        """周线闭合回调(回测区间内闭合的才触发, 预热出来的不触发)."""
        self.closed.append(f"1w   {self.format_time(bar.timestamp)} {bar.close:.2f}")

    def on_month(self, bar: aq.Bar) -> None:
        """月线闭合回调."""
        self.closed.append(f"1mon {self.format_time(bar.timestamp)} {bar.close:.2f}")

    def on_bar(self, bar: aq.Bar) -> None:
        """分钟线执行: 第一根 bar 上记下指标与窗口历史, 之后按趋势开仓."""
        month = self.sma_month[0]
        week = self.sma_week[0]
        if not self.first:
            months = self.get_history(MONTH_PERIOD, field="close", freq="1mon")
            self.first = {
                "time": self.format_time(bar.timestamp),
                "sma_month": month,
                "sma_week": week,
                "months_in_history": int((~np.isnan(months)).sum()),
                "forming_month": self.current_window(freq="1mon"),
            }
        if month is None or week is None:  # 指标还没攒够
            return
        if bar.close > month and bar.close > week:
            if self.get_position(bar.symbol) == 0:
                self.buy(bar.symbol, 100)


def _fmt(value: Optional[float]) -> str:
    return "还没有值" if value is None else f"{value:.4f}"


def run(label: str, minutes: pd.DataFrame, window_preload: Any) -> MonthWeekTrend:
    """跑一遍回测并打印第一根分钟线上的指标状态."""
    strategy = MonthWeekTrend()
    result = aq.run_backtest(
        data=minutes,
        strategy=strategy,
        symbols=SYMBOL,
        freq="1min",
        initial_cash=1_000_000.0,
        window_preload=window_preload,
        show_progress=False,
    )
    first = strategy.first
    forming: Optional[aq.Bar] = first["forming_month"]
    print(f"\n=== {label} ===")
    print(f"第一根分钟线        {first['time']}")
    print(f"月线历史根数        {first['months_in_history']}")
    print(f"月线 SMA({MONTH_PERIOD})         {_fmt(first['sma_month'])}")
    print(f"周线 SMA({WEEK_PERIOD})         {_fmt(first['sma_week'])}")
    if forming is not None:
        print(f"正在形成的月线开盘  {forming.open:.2f}")
    print(f"区间内闭合的窗口    {strategy.closed}")
    print(f"委托笔数            {len(result.orders_df)}")
    return strategy


if __name__ == "__main__":
    # 日线 2024-01-02 ～ 2024-09-13, 分钟线 2024-09-18 ～ 2024-09-30(9 个交易日)。
    # 日线多给几天也没关系: 不早于分钟线第一根 bar 的会被丢弃。
    daily = make_daily("2024-01-02", "2024-09-13")
    minutes = make_minutes("2024-09-18", "2024-09-30", float(daily["close"].iloc[-1]))
    print(f"日线 {len(daily)} 根, 1 分钟线 {len(minutes)} 根")

    plain = run("不预热: 窗口只能从分钟线攒", minutes, None)
    seeded = run("预热: 直接给日线", minutes, {"1d": daily})

    calls: List[tuple[List[str], str, int]] = []

    def fetch_daily(symbols: List[str], freq: str, count: int) -> pd.DataFrame:
        """按需取数: 真实场景里在这里按 count 从数据源取回测起点之前的日线."""
        calls.append((list(symbols), freq, count))
        return daily.tail(count)

    on_demand = run("预热: 传函数按需取数", minutes, fetch_daily)
    print(f"\n取数函数被调用 {len(calls)} 次, 参数 {calls[0]}")

    # 不预热: 9 个交易日攒不出月线均线, 策略全程不交易
    assert plain.first["sma_month"] is None
    assert len(plain.closed) > 0  # 周线、月线窗口照常闭合, 只是指标攒不够
    assert plain.get_position(SYMBOL) == 0
    assert seeded.get_position(SYMBOL) == 100  # 指标有值, 第一根分钟线就能判断趋势
    assert plain.first["months_in_history"] == 0
    # 预热: 第一根分钟线上月线、周线均线都有值, 等于日线按月、按周取收盘后的均值
    days = pd.DatetimeIndex(daily.index)
    month_close = daily["close"].groupby(days.to_period("M")).last()
    week_close = daily["close"].groupby(days.to_period("W")).last()
    assert seeded.first["months_in_history"] == MONTH_PERIOD
    # 9 月还在形成, 已闭合的是 1～8 月; 09-13 是周五, 那一周已闭合
    assert np.isclose(
        seeded.first["sma_month"], month_close.iloc[-MONTH_PERIOD - 1 : -1].mean()
    )
    assert np.isclose(seeded.first["sma_week"], week_close.iloc[-WEEK_PERIOD:].mean())
    # 正在形成的 9 月从预热日线起算, 不是从第一根分钟线起算
    first_september_open = float(
        daily["open"][days >= pd.Timestamp("2024-09-01")].iloc[0]
    )
    assert np.isclose(seeded.first["forming_month"].open, first_september_open)
    # 两种写法结果一致; 取数函数只调用一次, 根数按月线 × 指标周期推算
    assert np.isclose(on_demand.first["sma_month"], seeded.first["sma_month"])
    assert calls == [([SYMBOL], "1d", 690)]
    print("\n校验通过")
