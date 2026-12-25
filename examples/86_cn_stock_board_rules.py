"""A 股分板块申报数量规则: 最低买入量与递增单位分离.

``market_rules=MarketRulesConfig(rule_tables=(CNStockRules(),))`` 按证券代码
套用竞价买入数量约束:

- 沪深主板、创业板: 100 股起, 步长 100;
- 科创板(688/689): 200 股起, 步长 1(201 股合法);
- 北交所(920 及旧 4/8 开头): 100 股起, 步长 1(101 股合法)。

本示例用合成日线逐笔验证 issue #540 的数量边界、卖出零股豁免、目标仓位取整与
拒单分类, 并演示第二期的按交易日交易状态校验(停牌日拒单、复牌日放行)。
预期结果在断言中写明; 不启用规则表时保持旧的 ``lot_size`` 整除行为,
也不内置历史 ST / 停复牌数据, 交易状态由数据侧通过 ``state_provider`` 注入。
适用版本 0.4.30 及之后的开发版。
"""

from typing import Any, List, Optional, Tuple

import akquant as aq
import pandas as pd
from akquant import (
    Bar,
    BoolParam,
    CNStockRules,
    CurrentClose,
    FloatParam,
    MarketRulesConfig,
    Strategy,
)
from akquant.order_rules import TradeState


def make_bars(symbol: str, days: int = 2) -> List[Bar]:
    """合成若干交易日的日线, 价格恒为 10 元, 成交量 100 万股."""
    dates = pd.bdate_range("2025-01-02", periods=days, tz="Asia/Shanghai")
    return [
        Bar(
            timestamp=(day + pd.Timedelta(hours=10)).value,
            open=10.0,
            high=10.0,
            low=10.0,
            close=10.0,
            volume=1_000_000.0,
            symbol=symbol,
        )
        for day in dates
    ]


class FirstBarOrder(Strategy):
    """第一根 K 线按指定数量买入; 可选第二根卖出全部."""

    quantity = FloatParam(100.0, ge=0.01, title="下单数量")
    sell_on_second = BoolParam(False, title="次日卖出全部")

    def on_bar(self, bar: Bar) -> None:
        """首根 bar 按参数下单, 第二根按需卖出全部."""
        n = getattr(self, "_bars", 0) + 1
        self._bars = n
        if n == 1:
            self.buy(bar.symbol, self.params.quantity)
        elif n == 2 and self.params.sell_on_second:
            self.sell(bar.symbol, self.params.quantity)


def run_case(symbol: str, quantity: float, *, sell_on_second: bool = False) -> Any:
    """单标的两日回测一笔委托."""
    return aq.run_backtest(
        data=make_bars(symbol),
        strategy=FirstBarOrder,
        symbols=symbol,
        fill_policy=CurrentClose(),
        broker_profile="cn_stock_standard",
        market_rules=MarketRulesConfig(rule_tables=(CNStockRules(),)),
        quantity=quantity,
        sell_on_second=sell_on_second,
        show_progress=False,
    )


def main() -> None:
    """跑 issue 表格与边界用例, 打印预期结果."""
    cases: List[Tuple[str, float, bool, str]] = [
        # (标的, 数量, 预期成交, 说明)
        ("688001.SH", 100, False, "科创板最低 200 股"),
        ("688001.SH", 199, False, "科创板最低 200 股"),
        ("688001.SH", 200, True, "科创板 200 股合法"),
        ("688001.SH", 201, True, "科创板步长 1 股"),
        ("920001.BJ", 101, True, "北交所步长 1 股"),
        ("600000.SH", 100, True, "沪市主板 100 股合法"),
        ("600000.SH", 101, False, "主板步长 100 股"),
        ("300001.SZ", 101, False, "创业板步长 100 股"),
    ]
    print(f"{'标的':<10} {'数量':>5} {'预期':<6} {'实际':<8} 拒单原因")
    for symbol, qty, should_fill, note in cases:
        result = run_case(symbol, qty)
        row = result.orders_df.iloc[0]
        status = str(row["status"]).lower()
        filled = status == "filled"
        reason = str(row["reject_reason"] or "")
        print(
            f"{symbol:<10} {qty:>5.0f} {'成交' if should_fill else '拒单':<6} "
            f"{status:<8} {reason or note}"
        )
        assert filled == should_fill, (symbol, qty, status, reason)

    # 卖出不受最低买入量约束: 科创板持仓 201 股可一次卖出
    sell_result = run_case("688001.SH", 201, sell_on_second=True)
    statuses = sell_result.orders_df["status"].str.lower().tolist()
    print("科创板 201 股买入后次日卖出 201 股:", statuses)
    assert statuses == ["filled", "filled"]

    # 拒单分类: 数量规则拒单单独归为 Quantity Rule
    rejected = run_case("688001.SH", 100)
    types = rejected.top_reject_reason_types()
    print("拒单分类:\n", types[["reject_reason_type", "count"]].to_string(index=False))
    assert "Quantity Rule" in set(types["reject_reason_type"])

    # 第二期: 按交易日解析交易状态(首日停牌拒单, 次日复牌成交)
    demo_trade_state()
    print("示例验证通过。")


class EveryBarOrder(Strategy):
    """每根 K 线都按固定数量买入一次."""

    def on_bar(self, bar: Bar) -> None:
        """每根 bar 下买单."""
        self.buy(bar.symbol, 100)


def demo_trade_state() -> None:
    """演示 state_provider: 首日停牌拒单并归类为 Trade State, 次日成交."""

    def provider(symbol: str, timestamp: Optional[pd.Timestamp]) -> TradeState:
        if timestamp is None:
            return TradeState(tradeable=True)
        day = pd.Timestamp(timestamp).date().isoformat()
        if day == "2025-01-02":
            return TradeState(tradeable=False, reason="临时停牌", board="main")
        return TradeState(tradeable=True, board="main")

    market_rules = MarketRulesConfig(
        state_provider=provider,
        rule_tables=(CNStockRules(),),
    )
    result = aq.run_backtest(
        data=make_bars("600000.SH", days=2),
        strategy=EveryBarOrder(),
        symbols="600000.SH",
        fill_policy=CurrentClose(),
        broker_profile="cn_stock_standard",
        market_rules=market_rules,
        show_progress=False,
    )
    rows = result.orders_df[["status", "reject_reason"]]
    print("按交易日交易状态(首日停牌):\n", rows.to_string(index=False))
    statuses = result.orders_df["status"].str.lower().tolist()
    assert statuses == ["rejected", "filled"], rows
    types = result.top_reject_reason_types()
    assert "Trade State" in set(types["reject_reason_type"])


if __name__ == "__main__":
    main()
