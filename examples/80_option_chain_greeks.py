"""策略侧期权方法: 期权链、Greeks、选合约与 Delta 对冲(合成数据, 不联网).

本示例演示 ``self.option`` 的定价方法:

- ``select(underlying, expiry, atm=0)`` 选平值合约, 做多一对平值跨式;
- ``chain`` 的 ``implied_vol`` / ``delta`` / ``gamma`` / ``vega`` / ``theta`` 列,
  商品期权取标的期货价作远期, 指数期权按认购认沽平价反推远期;
- 每个交易日用 ``portfolio_greeks`` 汇总组合 Delta, 用 ``hedge_delta`` 算出要交易的
  期货数量, 把 Delta 对冲回中性;
- 配置放在 ``self.option`` 上: ``rate``、``price_source``、``model``、
  ``refresh_interval``。

行情由 Black-76 合成: 期货价格走一条正弦曲线, 期权价格按其标的价格与固定波动率
算出, 因此反推回来的隐含波动率应当等于设定值。数据全在本地生成, 不访问网络。
"""

import datetime as dt
import math
from typing import Any, Dict, List, Tuple, cast

import pandas as pd
from akquant import (
    BacktestConfig,
    Bar,
    InstrumentConfig,
    Strategy,
    StrategyConfig,
    run_backtest,
)
from akquant.option import black76_price, year_fraction

TZ = "Asia/Shanghai"
FUTURES = "m2701"
EXPIRY = 20240228
RATE = 0.02
SIGMA = 0.23
STRIKES = (2900.0, 3000.0, 3100.0)
INDEX = "000300.SH"
INDEX_FORWARD = 3987.5
INDEX_SIGMA = 0.20
INDEX_STRIKES = (3900.0, 4000.0, 4100.0)
DAYS = pd.bdate_range("2024-01-02", "2024-02-02")
#: 触发 bar: 期权代码里字典序最后的一个。同一时点内引擎按代码顺序派发, 到它时
#: 期货与其余期权的当日行情都已就绪。
TRIGGER = f"{FUTURES}-P-{int(STRIKES[-1])}"
#: 跨式手数: 平值跨式的 Delta 很小, 多做一些才看得出每天的对冲调整
QUANTITY = 20


def _t(day: pd.Timestamp) -> float:
    """该交易日 15:00 到到期日 15:00 的年化期限."""
    end = dt.datetime(2024, 2, 28, 15, tzinfo=day.tzinfo)
    return year_fraction(day.to_pydatetime(), end)


def _futures_path(day_index: int) -> float:
    """合成的期货收盘价: 一条缓慢的正弦曲线."""
    return 3000.0 + 60.0 * math.sin(day_index / 3.0)


def _stamp(day: pd.Timestamp) -> pd.Timestamp:
    return day + pd.Timedelta(hours=10)


def build_instruments() -> List[InstrumentConfig]:
    """商品期货 + 五档期权 + 现货指数 + 指数期权."""
    instruments = [
        InstrumentConfig(symbol=FUTURES, asset_type="FUTURES", multiplier=10.0),
        InstrumentConfig(symbol=INDEX, asset_type="STOCK"),
    ]
    for strike in STRIKES:
        for kind in ("CALL", "PUT"):
            instruments.append(
                InstrumentConfig(
                    symbol=f"{FUTURES}-{kind[0]}-{int(strike)}",
                    asset_type="OPTION",
                    multiplier=10.0,
                    option_type=cast(Any, kind),
                    strike_price=strike,
                    expiry_date=EXPIRY,
                    underlying_symbol=FUTURES,
                )
            )
    for strike in INDEX_STRIKES:
        for kind in ("CALL", "PUT"):
            instruments.append(
                InstrumentConfig(
                    symbol=f"IO2612-{kind[0]}-{int(strike)}",
                    asset_type="OPTION",
                    multiplier=300.0,
                    option_type=cast(Any, kind),
                    strike_price=strike,
                    expiry_date=EXPIRY,
                    underlying_symbol=INDEX,
                )
            )
    return instruments


def build_data() -> Dict[str, pd.DataFrame]:
    """按 Black-76 合成各标的的日线; 同一天所有标的打在 10:00."""
    rows: Dict[str, List[Tuple[pd.Timestamp, float]]] = {}
    for day_index, day in enumerate(DAYS):
        stamp = _stamp(day)
        futures = _futures_path(day_index)
        series: Dict[str, float] = {
            FUTURES: futures,
            INDEX: 3960.0,
        }
        for strike in STRIKES:
            for kind in ("CALL", "PUT"):
                symbol = f"{FUTURES}-{kind[0]}-{int(strike)}"
                series[symbol] = float(
                    black76_price(futures, strike, _t(stamp), RATE, SIGMA, kind)
                )
        for strike in INDEX_STRIKES:
            for kind in ("CALL", "PUT"):
                symbol = f"IO2612-{kind[0]}-{int(strike)}"
                series[symbol] = float(
                    black76_price(
                        INDEX_FORWARD, strike, _t(stamp), RATE, INDEX_SIGMA, kind
                    )
                )
        for symbol, close in series.items():
            rows.setdefault(symbol, []).append((stamp, close))
    frames: Dict[str, pd.DataFrame] = {}
    for symbol, values in rows.items():
        closes = [close for _, close in values]
        frames[symbol] = pd.DataFrame(
            {
                "open": closes,
                "high": closes,
                "low": closes,
                "close": closes,
                "volume": 1e9,
            },
            index=pd.DatetimeIndex([stamp for stamp, _ in values]),
        )
    return frames


def build_config() -> BacktestConfig:
    """回测配置: 初始资金与标的属性."""
    return BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=10_000_000.0),
        instruments_config=build_instruments(),
    )


class StraddleHedge(Strategy):
    """做多平值跨式, 每个交易日用期货把组合 Delta 对冲回中性."""

    def __init__(self) -> None:
        """初始化持仓与输出状态."""
        self.call_symbol = ""
        self.put_symbol = ""
        self.hedge_count = 0
        self.days = 0
        self.reports: List[str] = []

    def on_start(self) -> None:
        """配置定价参数: 配置只影响后续调用."""
        self.option.rate = RATE
        self.option.price_source = "last"
        self.option.model = "black76"
        self.option.refresh_interval = 1.0

    def on_bar(self, bar: Bar) -> None:
        """在期货的日线上开跨式, 之后每个交易日对冲 Delta."""
        if bar.symbol != TRIGGER:
            return
        if not self.call_symbol:
            call = self.option.select(FUTURES, EXPIRY, atm=0)
            puts = self.option.contracts(FUTURES, expiry=EXPIRY, option_type="PUT")
            put = next(item for item in puts if item.strike_price == call.strike_price)
            self.call_symbol = call.symbol
            self.put_symbol = put.symbol
            self.buy(self.call_symbol, QUANTITY)
            self.buy(self.put_symbol, QUANTITY)
            chain = self.option.chain(FUTURES, EXPIRY)
            print("平值跨式:", self.call_symbol, self.put_symbol)
            print(
                chain[["symbol", "last_price", "implied_vol", "delta"]]
                .round(4)
                .to_string(index=False)
            )
            index_chain = self.option.chain(INDEX)
            print("指数期权(按认购认沽平价反推远期):")
            print(
                index_chain[["symbol", "strike", "implied_vol", "delta"]]
                .round(4)
                .to_string(index=False)
            )
            return
        if self.days == 0:
            self.days = 1
            return  # 跨式次日才成交, 从下一根 bar 起对冲
        self.days += 1
        greeks = self.option.portfolio_greeks(FUTURES)
        lots = self.option.hedge_delta(self.call_symbol)
        if lots:
            if lots > 0:
                self.buy(FUTURES, lots)
            else:
                self.short(FUTURES, -lots)
            self.hedge_count += 1
        if self.days % 5 == 0:
            detail = self.option.greeks(self.call_symbol)
            message = (
                f"{bar.timestamp_iso[:10]} 组合delta={greeks['delta']:.2f} "
                f"对冲={lots:+d} 平值认购iv={detail['implied_vol']:.4f}"
            )
            self.reports.append(message)

    def on_stop(self) -> None:
        """打印汇总."""
        greeks = self.option.portfolio_greeks(FUTURES)
        print(f"对冲次数: {self.hedge_count}")
        print(f"期末组合 greeks: {greeks}")
        for message in self.reports[:5]:
            print(message)
        print("done_option_chain_greeks")


def main() -> None:
    """跑一遍示例."""
    result = run_backtest(
        data=build_data(),
        strategy=StraddleHedge(),
        config=build_config(),
        show_progress=False,
    )
    print("期末权益:", round(float(result.metrics.end_market_value), 2))


if __name__ == "__main__":
    main()
