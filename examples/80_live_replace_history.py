"""实盘会话运行中替换历史: 除权后把历史换成新的前复权口径, 离线可跑.

前复权口径下, 除权除息之后整段历史价格会被重算。常驻的实盘进程里, 历史缓冲与
``self.I()`` 指标还停在旧口径, 与当天的真实价格之间出现一个台阶 —— 没有报错,
只是信号偏了。``Strategy.replace_history`` 在会话运行中把指定标的的历史整体换掉,
并按新历史重建指标, 不必重启进程。

本示例用 ``broker="replay"`` 回放 7 根日线: 前 4 个交易日价格在 10 元附近, 第 5 个
交易日(2024-01-08)除权, 价格变为原来的 0.9 倍。同一个策略跑两遍:

- 不替换: 除权日的 SMA(3) 把旧口径的 10.20、10.30 与新价格 9.36 混在一起;
- 在除权日的 ``on_pre_open`` 里替换: 历史先换成新口径(旧价格 × 0.9), 指标随之重建,
  除权日的 SMA(3) 是同一口径下的均值。

``on_pre_open`` 是推荐的调用时点: 开盘前、当天第一根行情之前。盘中调用也可以,
但替换瞬间指标会跳变。
"""

from typing import Dict, List, Optional

import pandas as pd
from akquant import SMA, AssetType, Bar, BoolParam, Instrument, Strategy, run_live

SYMBOL = "600000.SH"
EX_DATE = "2024-01-08"
#: 除权因子: 除权日之前的价格乘以它, 就是新的前复权口径
FACTOR = 0.9

TRADING_DAYS = [
    "2024-01-02",
    "2024-01-03",
    "2024-01-04",
    "2024-01-05",
    "2024-01-08",
    "2024-01-09",
    "2024-01-10",
]
#: 行情源推来的收盘价: 除权日之前是除权前的价格, 之后是真实价格
RAW_CLOSES = [10.00, 10.10, 10.20, 10.30, 9.36, 9.45, 9.54]


def _stamp(day: str) -> pd.Timestamp:
    return pd.Timestamp(f"{day} 15:00", tz="Asia/Shanghai")


def build_live_bars() -> List[Bar]:
    """行情源逐日推来的日线(replay 回放)."""
    return [
        Bar(int(_stamp(day).value), close, close, close, close, 1_000_000.0, SYMBOL)
        for day, close in zip(TRADING_DAYS, RAW_CLOSES)
    ]


def fetch_adjusted_history(before: str) -> pd.DataFrame:
    """模拟"重新拉一遍前复权历史": 除权日之前的每根日线都乘以除权因子.

    实际使用时这里是你的数据源(行情服务、数据库、AKShare 等)。返回的数据应截止
    到上一根已收盘的 K 线, 形态与 ``run_live(preload_history=)`` 相同。
    """
    rows = [
        (day, round(close * FACTOR, 4))
        for day, close in zip(TRADING_DAYS, RAW_CLOSES)
        if day < before
    ]
    closes = [close for _, close in rows]
    return pd.DataFrame(
        {
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [1_000_000.0] * len(rows),
        },
        index=pd.DatetimeIndex([_stamp(day) for day, _ in rows]),
    )


class ReAdjustOnExDate(Strategy):
    """SMA(3) 策略; ``refresh=True`` 时在除权日开盘前把历史换成新口径."""

    refresh = BoolParam(False, title="除权日开盘前替换历史")

    def on_start(self) -> None:
        """声明指标: 由框架逐根推进, 替换历史时也由框架重建."""
        self.set_history_depth(20)
        self.sma = self.I(SMA(3), name="sma3")
        # 每个交易日看到的 SMA(3)
        self.sma_by_day: Dict[str, Optional[float]] = {}

    def on_pre_open(self, event: Dict[str, object]) -> None:
        """除权日开盘前: 重新拉前复权历史并替换."""
        day = str(event["trading_date"])
        if not self.params.refresh or day != EX_DATE:
            return
        before = self.sma.of(SYMBOL)[0]
        self.replace_history({SYMBOL: fetch_adjusted_history(before=day)})
        after = self.sma.of(SYMBOL)[0]
        closes = self.get_history(3, SYMBOL).round(2).tolist()
        print(
            f"[{day} 开盘前] 替换历史: SMA(3) {before:.4f} -> {after:.4f}, "
            f"最近 3 根收盘 {closes}"
        )

    def on_bar(self, bar: Bar) -> None:
        """记下当天的 SMA(3)."""
        day = self.format_time(bar.timestamp, "%Y-%m-%d")
        self.sma_by_day[day] = self.sma[0]


def run_session(refresh: bool) -> Dict[str, Optional[float]]:
    """跑一段 replay 实盘会话, 返回每个交易日的 SMA(3)."""
    strategy = ReAdjustOnExDate(refresh=refresh)
    run_live(
        strategy_cls=strategy,
        instruments=[
            Instrument(
                symbol=SYMBOL,
                asset_type=AssetType.Stock,
                multiplier=1.0,
                margin_ratio=1.0,
                tick_size=0.01,
                lot_size=100,
                option_type=None,
                strike_price=None,
                expiry_date=None,
            )
        ],
        broker="replay",
        trading_mode="paper",
        gateway_options={"bars": build_live_bars(), "freq": "1d"},
        cash=1_000_000.0,
        show_progress=False,
        duration="60s",
    )
    return strategy.sma_by_day


def _fmt(value: Optional[float]) -> str:
    return "    -   " if value is None else f"{value:8.4f}"


def main() -> None:
    """不替换与替换各跑一遍, 对比除权日前后的 SMA(3)."""
    stale = run_session(refresh=False)
    fresh = run_session(refresh=True)

    print()
    print("交易日        收盘价   SMA(3) 不替换   SMA(3) 替换后")
    for day, close in zip(TRADING_DAYS, RAW_CLOSES):
        mark = "  <- 除权日" if day == EX_DATE else ""
        print(
            f"{day}  {close:7.2f}   {_fmt(stale.get(day))}        "
            f"{_fmt(fresh.get(day))}{mark}"
        )

    # 除权日当天: 不替换时均值里混着两根旧口径的价格, 替换后三根同口径。
    mixed = (RAW_CLOSES[2] + RAW_CLOSES[3] + RAW_CLOSES[4]) / 3
    consistent = (RAW_CLOSES[2] * FACTOR + RAW_CLOSES[3] * FACTOR + RAW_CLOSES[4]) / 3
    stale_value, fresh_value = stale[EX_DATE], fresh[EX_DATE]
    assert stale_value is not None and abs(stale_value - mixed) < 1e-9
    assert fresh_value is not None and abs(fresh_value - consistent) < 1e-9
    print()
    print(
        f"除权日 SMA(3): 不替换 {stale_value:.4f}(口径混用), "
        f"替换后 {fresh_value:.4f}(同一口径)"
    )


if __name__ == "__main__":
    main()
