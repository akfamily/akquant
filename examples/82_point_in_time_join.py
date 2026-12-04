"""外部数据按"可得时间"对齐到 K 线(避免前视偏差).

情绪分数、公告、评级这类外部数据都有两个时间: 它描述的日期, 和它实际
被拿到的时刻. 按日期把它拼到 K 线上, 会把收盘之后才出现的数据贴到当天
的 K 线上, 回测就用到了当时还不知道的信息.

正确做法是按"可得时间"对齐: 每根 K 线只匹配在它结束之前已经拿到的、
最新的一条记录. 本示例用 ``pandas.merge_asof`` 完成对齐, 并对比两种拼法
的差别; 对齐后的数值列经 ``bar.extra`` 在策略里读取.

合成数据, 不联网.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from akquant import Bar, Strategy, run_backtest

SYMBOLS = ("AAA", "BBB")
TIMEZONE = "Asia/Shanghai"


def make_bars() -> pd.DataFrame:
    """构造两个标的的日线, 并给出每根 K 线的结束时刻 ``bar_end``."""
    days = pd.bdate_range("2026-01-05", periods=10)
    rng = np.random.default_rng(7)
    frames = []
    for index, symbol in enumerate(SYMBOLS):
        close = 10.0 + index + np.cumsum(rng.normal(0.0, 0.1, len(days)))
        frames.append(
            pd.DataFrame(
                {
                    "timestamp": days,
                    "open": close - 0.05,
                    "high": close + 0.10,
                    "low": close - 0.10,
                    "close": close,
                    "volume": 1_000_000.0,
                    "symbol": symbol,
                }
            )
        )
    bars = pd.concat(frames, ignore_index=True)
    # 日线的时间戳只有日期. 对齐要用的是这根 K 线"什么时候走完":
    # A 股日线在当天 15:00 收盘, 统一换算成 UTC 再比较.
    bars["bar_end"] = (
        (bars["timestamp"] + pd.Timedelta(hours=15))
        .dt.tz_localize(TIMEZONE)
        .dt.tz_convert("UTC")
    )
    return bars


def make_snapshots() -> pd.DataFrame:
    """构造情绪快照: 只追加不改写, 每条带 UTC 的采集时刻 ``observed_at``.

    ``as_of_date`` 是数据描述的日期, 不是拿到数据的时刻, 不能用来对齐.
    """
    rows = [
        # (标的, 描述的日期, 采集时刻(UTC), 分数)
        ("AAA", "2026-01-05", "2026-01-05 06:30", 0.40),  # 14:30 采集, 赶上当天收盘
        ("AAA", "2026-01-06", "2026-01-06 07:05", 0.90),  # 15:05 采集, 晚于当天收盘
        ("AAA", "2026-01-08", "2026-01-08 03:00", 0.00),  # 实测为 0, 不是缺失
        ("AAA", "2026-01-12", "2026-01-12 02:00", None),  # 采到了但没有分数
        ("BBB", "2026-01-07", "2026-01-07 01:00", -0.30),
        ("BBB", "2026-01-13", "2026-01-13 07:00", 0.60),  # 恰好等于收盘时刻
    ]
    snapshots = pd.DataFrame(
        rows, columns=["symbol", "as_of_date", "observed_at", "sentiment"]
    )
    snapshots["observed_at"] = pd.to_datetime(snapshots["observed_at"], utc=True)
    return snapshots


def join_by_date(bars: pd.DataFrame, snapshots: pd.DataFrame) -> pd.DataFrame:
    """错误做法: 按"描述的日期"拼接, 会用到收盘后才出现的数据."""
    right = snapshots.assign(timestamp=pd.to_datetime(snapshots["as_of_date"]))
    return bars.merge(
        right[["symbol", "timestamp", "sentiment"]],
        on=["symbol", "timestamp"],
        how="left",
    )


def join_point_in_time(bars: pd.DataFrame, snapshots: pd.DataFrame) -> pd.DataFrame:
    """正确做法: 每根 K 线匹配它结束之前已采集到的最新一条快照.

    - ``direction="backward"``: 只往回找, 不取未来的记录.
    - ``allow_exact_matches=False``: 采集时刻必须严格早于 K 线结束时刻.
    - ``by="symbol"``: 各标的各自匹配, 不串数据.
    - ``tolerance``: 太旧的快照不再沿用, 这里最多沿用 3 天.

    没匹配上、或匹配到的快照没有分数, 结果都是 NaN; 实测的 0 仍是 0.
    """
    # merge_asof 要求两边都按对齐键升序排列.
    left = bars.sort_values("bar_end")
    right = snapshots.sort_values("observed_at")
    joined = pd.merge_asof(
        left,
        right[["symbol", "observed_at", "sentiment"]],
        left_on="bar_end",
        right_on="observed_at",
        by="symbol",
        direction="backward",
        allow_exact_matches=False,
        tolerance=pd.Timedelta(days=3),
    )
    return joined.sort_values(["symbol", "timestamp"]).reset_index(drop=True)


class SentimentStrategy(Strategy):
    """分数高于阈值时持有, 否则空仓; 没有分数的 K 线不动作."""

    def on_bar(self, bar: Bar) -> None:
        """从 ``bar.extra`` 读取对齐后的情绪分数."""
        score = bar.extra.get("sentiment", float("nan"))
        if np.isnan(score):
            return
        position = self.get_position(bar.symbol)
        if score > 0.2 and position == 0:
            self.buy(bar.symbol, 100)
        elif score <= 0.2 and position > 0:
            self.close_position(bar.symbol)


def main() -> None:
    """对比两种拼法, 再用按可得时间对齐的数据跑回测."""
    bars = make_bars()
    snapshots = make_snapshots()

    by_date = join_by_date(bars, snapshots)
    point_in_time = join_point_in_time(bars, snapshots)

    compare = point_in_time[["symbol", "timestamp", "observed_at"]].copy()
    compare["按日期拼"] = by_date.sort_values(["symbol", "timestamp"])[
        "sentiment"
    ].to_numpy()
    compare["按可得时间"] = point_in_time["sentiment"].to_numpy()
    print("两种拼法对比(observed_at 为匹配到的快照的采集时刻):")
    print(compare.to_string(index=False))

    leaked = compare[
        compare["按日期拼"].notna()
        & (compare["按日期拼"] != compare["按可得时间"].fillna(np.inf))
    ]
    print(f"\n按日期拼会提前用到数据的 K 线: {len(leaked)} 根")

    # 2026-01-06 的分数 15:05 才采到, 当天 15:00 收盘的 K 线只能沿用前一条.
    row = point_in_time[
        (point_in_time["symbol"] == "AAA")
        & (point_in_time["timestamp"] == pd.Timestamp("2026-01-06"))
    ].iloc[0]
    assert row["sentiment"] == 0.40
    # 恰好在收盘时刻采到的不算"收盘前已知".
    row = point_in_time[
        (point_in_time["symbol"] == "BBB")
        & (point_in_time["timestamp"] == pd.Timestamp("2026-01-13"))
    ].iloc[0]
    assert np.isnan(row["sentiment"])
    # 实测的 0 保留为 0, 不与缺失混淆.
    row = point_in_time[
        (point_in_time["symbol"] == "AAA")
        & (point_in_time["timestamp"] == pd.Timestamp("2026-01-08"))
    ].iloc[0]
    assert row["sentiment"] == 0.0

    # 回测只需要 OHLCV 与数值列; 对齐用的时间列在这里去掉.
    data = point_in_time.drop(columns=["bar_end", "observed_at"])
    result = run_backtest(
        data=data,
        strategy=SentimentStrategy,
        initial_cash=100_000.0,
        show_progress=False,
    )
    print("\n成交记录:")
    print(
        result.executions_df[["symbol", "side", "quantity", "price"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
