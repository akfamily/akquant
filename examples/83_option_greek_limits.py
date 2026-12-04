"""期权 Greeks 限额: 用 ``pre_trade_checks`` 做下单前检查(合成数据, 不联网).

``pre_trade_checks`` 是回测、模拟盘、实盘共用的一层下单前检查: 一条检查是
``check(order, strategy) -> Optional[str]``, 返回 ``None`` 放行、返回字符串拒单
(字符串即拒单原因)。它在数量已经定出(sizer、可用持仓)、还没有拆成开平腿的那一刻
执行, 所以看到的是整笔逻辑委托。

本示例给期权持仓设 ``delta`` / ``vega`` 两个绝对值上限:

- 下单后的敞口 = 组合投影 Greeks(已结算持仓 + 在途委托, 含本回调刚提交的)
  加上这一笔委托本身的 Greeks, 由 ``self.option.portfolio_greeks()`` 与
  ``self.option.greeks()`` 取得, 与策略自己看到的数值同源;
- 只有"超过上限且比下单前更大"的委托才拒单, 减仓与对冲照常放行;
- 某个合约算不出 Greeks 时拒单并写明原因, 不按 0 计。

策略按交易日推进一段固定剧本: 先把敞口加到超限, 中途收紧上限(检查每次下单都
重新读上限, 立即生效), 再减仓, 观察"超限时只能减不能加"、减到限额内后可以
重新加仓。
"""

import datetime as dt
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple, cast

import pandas as pd
from akquant import (
    BacktestConfig,
    Bar,
    InstrumentConfig,
    PreTradeOrder,
    Strategy,
    StrategyConfig,
    run_backtest,
)
from akquant.option import black76_price, year_fraction

FUTURES = "m2701"
EXPIRY = 20240228
RATE = 0.02
SIGMA = 0.23
STRIKES = (2900.0, 3000.0, 3100.0)
MULTIPLIER = 10.0
DAYS = pd.bdate_range("2024-01-02", "2024-01-31")
#: 触发 bar: 期权代码里字典序最后的一个。同一时点内引擎按代码顺序派发, 到它时
#: 期货与其余期权的当日行情都已就绪。
TRIGGER = f"{FUTURES}-P-{int(STRIKES[-1])}"
#: 每笔买入手数: 平值认购的 delta 约 0.5, 乘合约乘数后一笔约 50 个单位
LOT = 10

#: Greeks 上限的初始值(绝对值)。delta 的单位是标的报价单位(已乘持仓数量与
#: 合约乘数), vega 是波动率变化 1.0 时的金额(即 100 个波动率点, 按 1% 计请除以
#: 100)。运行时策略持有的字典与检查读到的是同一个对象, 改动立即生效。
DEFAULT_LIMITS: Dict[str, float] = {"delta": 150.0, "vega": 200_000.0}


def _t(day: pd.Timestamp) -> float:
    """该交易日 15:00 到到期日 15:00 的年化期限."""
    end = dt.datetime(2024, 2, 28, 15, tzinfo=day.tzinfo)
    return year_fraction(day.to_pydatetime(), end)


def _futures_path(day_index: int) -> float:
    """合成的期货收盘价: 一条缓慢的正弦曲线."""
    return 3000.0 + 40.0 * math.sin(day_index / 4.0)


def _stamp(day: pd.Timestamp) -> pd.Timestamp:
    """同一天所有标的打在 10:00."""
    return day + pd.Timedelta(hours=10)


def build_instruments() -> List[InstrumentConfig]:
    """期货 + 三档行权价的认购/认沽."""
    instruments = [
        InstrumentConfig(symbol=FUTURES, asset_type="FUTURES", multiplier=MULTIPLIER)
    ]
    for strike in STRIKES:
        for kind in ("CALL", "PUT"):
            instruments.append(
                InstrumentConfig(
                    symbol=f"{FUTURES}-{kind[0]}-{int(strike)}",
                    asset_type="OPTION",
                    multiplier=MULTIPLIER,
                    option_type=cast(Any, kind),
                    strike_price=strike,
                    expiry_date=EXPIRY,
                    underlying_symbol=FUTURES,
                )
            )
    return instruments


def build_data() -> Dict[str, pd.DataFrame]:
    """按 Black-76 合成各标的的日线, 隐含波动率应当等于 ``SIGMA``."""
    rows: Dict[str, List[Tuple[pd.Timestamp, float]]] = {}
    for day_index, day in enumerate(DAYS):
        stamp = _stamp(day)
        futures = _futures_path(day_index)
        series: Dict[str, float] = {FUTURES: futures}
        t = _t(stamp)
        for strike in STRIKES:
            for kind in ("CALL", "PUT"):
                symbol = f"{FUTURES}-{kind[0]}-{int(strike)}"
                series[symbol] = float(
                    black76_price(futures, strike, t, RATE, SIGMA, kind)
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
        strategy_config=StrategyConfig(initial_cash=2_000_000.0, commission_rate=0.0),
        instruments_config=build_instruments(),
    )


def greek_limits(limits: Mapping[str, float]) -> Any:
    """按 Greeks 绝对值上限构造一条下单前检查.

    只约束带期权的标的: 期权委托按合约的 Greeks 乘合约乘数计入, 同一标的的期货
    委托只计入 delta(数量乘合约乘数)。其他标的原样放行。

    下单后的敞口取组合投影 Greeks(含在途委托与本回调刚提交的委托)再加这一笔;
    超过上限且绝对值比下单前更大才拒单, 减仓与对冲照常放行。上限每次下单都重新
    读一次, 传入的字典在运行中改动立即生效。

    :param limits: ``{"delta": ..., "vega": ...}``, 值为绝对值上限(正数)
    :return: ``check(order, strategy) -> Optional[str]``
    """

    def greek_limit(order: PreTradeOrder, strategy: Any) -> Optional[str]:
        snapshot = strategy.get_instrument(order.symbol)
        if snapshot.asset_type == "OPTION":
            underlying = snapshot.underlying_symbol
            if underlying is None:
                return None
            try:
                own = strategy.option.greeks(order.symbol)
            except ValueError as exc:  # 没有报价、已到期、价格不高于内在价值等
                return f"{order.symbol} 算不出 Greeks: {exc}"
            per_lot = {name: own[name] * float(snapshot.multiplier) for name in limits}
        elif snapshot.asset_type == "FUTURES":
            underlying = order.symbol
            # 期货的 delta 就是数量乘合约乘数, gamma/vega/theta 记 0
            per_lot = {
                name: float(snapshot.multiplier) if name == "delta" else 0.0
                for name in limits
            }
        else:
            return None
        sign = 1.0 if order.side == "buy" else -1.0
        try:
            before = strategy.option.portfolio_greeks(underlying)
        except ValueError as exc:  # 已有持仓里有算不出 Greeks 的合约
            return f"{underlying} 组合 Greeks 算不出: {exc}"
        breaches = []
        for name, limit in limits.items():
            after = before[name] + sign * per_lot[name] * order.quantity
            if abs(after) > limit and abs(after) > abs(before[name]):
                breaches.append(
                    f"{name} 下单后 {after:.1f} 超过上限 {limit:.1f}"
                    f"(下单前 {before[name]:.1f})"
                )
        return "; ".join(breaches) if breaches else None

    return greek_limit


class GreekLimitedBuyer(Strategy):
    """按固定剧本加仓、收紧上限、减仓, 观察检查如何放行与拒单."""

    def __init__(self) -> None:
        """上限字典由策略持有, 检查读到的是同一个对象."""
        self.limits: Dict[str, float] = dict(DEFAULT_LIMITS)
        self.call_symbol = ""
        self.day = 0
        self.notes: List[str] = []
        self.reject_reasons: List[str] = []

    def on_start(self) -> None:
        """配置定价参数: 配置只影响后续调用."""
        self.option.rate = RATE
        self.option.price_source = "last"
        self.option.model = "black76"
        self.option.refresh_interval = 1.0

    def on_bar(self, bar: Bar) -> None:
        """按交易日推进剧本."""
        if bar.symbol != TRIGGER:
            return
        self.day += 1
        if not self.call_symbol:
            atm = self.option.select(FUTURES, EXPIRY, atm=0, option_type="CALL")
            self.call_symbol = atm.symbol
        if self.day <= 3:
            # 第 2、3 天的两笔都在限额之外被拒; 第 1 天第二笔计入第一笔的在途量
            self.buy(self.call_symbol, LOT)
            self.buy(self.call_symbol, LOT)
        elif self.day == 4:
            # 模拟风控收紧: 当前持仓的 delta 已超过新上限, 只能减不能加
            self.limits["delta"] = 100.0
            self.notes.append(
                f"第 {self.day} 个交易日: 上限收紧到 delta={self.limits['delta']:.0f}"
            )
        elif self.day == 5:
            # 减仓不受限: 卖 1 手后仍高于新上限, 但这笔的方向是减小敞口
            self.sell(self.call_symbol, 1)
        elif self.day == 6:
            # 仍然超限, 继续加仓被拒
            self.buy(self.call_symbol, LOT)
        elif self.day == 7:
            # 减到限额以内
            self.sell(self.call_symbol, 19)
        elif self.day == 8:
            # 敞口回到限额内, 第一笔放行, 第二笔加上第一笔在途量后超限
            self.buy(self.call_symbol, LOT)
            self.buy(self.call_symbol, LOT)

    def on_reject(self, order: Any) -> None:
        """记下拒单原因(委托表里也有同样一份)."""
        self.reject_reasons.append(str(order.reject_reason or ""))

    def on_stop(self) -> None:
        """打印期末敞口, 供与委托表对照."""
        greeks = self.option.portfolio_greeks(FUTURES)
        for note in self.notes:
            print(note)
        print(
            f"\n期末组合: delta={greeks['delta']:.1f} "
            f"vega={greeks['vega']:.0f} 持仓={self.option.positions(FUTURES)}"
        )
        print(f"拒单 {len(self.reject_reasons)} 笔, 第一条原因:")
        print(f"  {self.reject_reasons[0] if self.reject_reasons else '无'}")
        print("done_option_greek_limits")


def main() -> None:
    """跑一遍示例, 打印委托表与拒单原因."""
    strategy = GreekLimitedBuyer()
    result = run_backtest(
        data=build_data(),
        strategy=strategy,
        config=build_config(),
        pre_trade_checks=[greek_limits(strategy.limits)],
        show_progress=False,
    )
    orders = result.orders_df[
        ["symbol", "side", "quantity", "status", "reject_reason"]
    ].copy()
    orders["status"] = orders["status"].astype(str).str.rsplit(".", n=1).str[-1]
    print("委托表:")
    print(orders.to_string(index=False))
    filled = orders[orders["status"].str.lower() == "filled"]
    rejected = orders[orders["status"].str.lower() == "rejected"]
    print(f"\n成交 {len(filled)} 笔, 拒单 {len(rejected)} 笔")
    assert len(rejected) > 0 and len(filled) > 0
    # 拒单只会因"超过上限且增加敞口"发生
    assert rejected["reject_reason"].str.contains("超过上限").all()
    # 减仓从未被拒
    assert not any(
        str(row.side).lower() == "sell" and str(row.status).lower() == "rejected"
        for row in orders.itertuples()
    )


if __name__ == "__main__":
    main()
