"""期权到期实物交割: ``settlement_type="physical"`` 把实值期权转成标的持仓.

期货期权的默认结算方式是现金交割; 这里把认购期权设为实物交割, 用合成日线
演示到期行权后的完整链路:

- 到期日当天仍持有期权, 交收在下一交易日生效;
- 实值认购多头行权: 按行权价转成 1 手多头标的期货, 收取行权费;
- ``on_expiry(event)`` 里可读到 ``delivery_symbol`` / ``delivery_quantity`` /
  ``delivery_price`` / ``settlement_type`` / ``cash_flow`` / ``fee``;
- 期权腿按内在价值平仓计入 ``trades_df``, 标的期货持仓随后按市价浮动盈亏。

运行方式::

    python examples/87_option_physical_delivery.py

预期输出: 12/04 到期交收后期权持仓归零、标的 FUT 持仓为 1, 行权费 0.6。
适用版本 0.4.39 及之后的开发版。
"""

from __future__ import annotations

from typing import Any, Literal

import akquant
import pandas as pd
from akquant import Bar, Strategy
from akquant.config import RiskConfig

DAYS = ["2023-11-29", "2023-11-30", "2023-12-01", "2023-12-04"]
STRIKE = 100.0
MULTIPLIER = 10.0
EXERCISE_FEE = 0.6


def _daily(symbol: str, closes: list[float]) -> pd.DataFrame:
    """合成日线: 开高低收同价."""
    ts = pd.to_datetime(DAYS)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": 1000,
            "symbol": symbol,
        }
    )


def _rules() -> akquant.MarketRulesConfig:
    """期权规则表: 免佣金/交易所费/结算费, 只收行权费."""
    return akquant.MarketRulesConfig(
        rule_tables=(
            akquant.CNOptionsRules(
                commission_per_contract=0.0,
                exchange_fee_per_contract=0.0,
                clearing_fee_per_contract=0.0,
                exercise_fee_per_contract=EXERCISE_FEE,
            ),
        )
    )


class PhysicalDeliveryStrategy(Strategy):
    """首日买入 1 张实值认购, 观察到期实物交割."""

    def __init__(self) -> None:
        """初始化一次性下单标记与事件记录."""
        super().__init__()
        self.sent = False
        self.expiries: list[dict[str, Any]] = []
        self.pos_log: dict[str, tuple[float, float]] = {}
        self.account_log: dict[str, dict[str, Any]] = {}

    def on_bar(self, bar: Bar) -> None:
        """记录每日持仓, 首日买入 1 张期权."""
        day = str(bar.timestamp_iso)[:10]
        self.pos_log[day] = (
            float(self.get_position("OPT")),
            float(self.get_position("FUT")),
        )
        self.account_log[day] = dict(self.get_account())
        if not self.sent and bar.symbol == "OPT" and day == DAYS[0]:
            self.sent = True
            self.buy("OPT", 1)

    def on_expiry(self, event: dict[str, Any]) -> None:
        """打印到期结算事件."""
        self.expiries.append(dict(event))
        print(
            "on_expiry:",
            {
                "symbol": event["symbol"],
                "settlement_type": event["settlement_type"],
                "settlement_price": event["settlement_price"],
                "cash_flow": event["cash_flow"],
                "fee": event["fee"],
                "delivery_symbol": event["delivery_symbol"],
                "delivery_quantity": event["delivery_quantity"],
                "delivery_price": event["delivery_price"],
            },
        )


def run_example(settlement_type: Literal["cash", "physical"] = "physical") -> Any:
    """跑一次回测; ``settlement_type`` 可改为 ``"cash"`` 对比现金交割."""
    strategy = PhysicalDeliveryStrategy()
    option = akquant.InstrumentConfig(
        symbol="OPT",
        asset_type="OPTION",
        multiplier=MULTIPLIER,
        option_type="CALL",
        strike_price=STRIKE,
        expiry_date=20231201,
        underlying_symbol="FUT",
        settlement_type=settlement_type,
    )
    future = akquant.InstrumentConfig(
        symbol="FUT",
        asset_type="FUTURES",
        multiplier=MULTIPLIER,
        margin_ratio=0.1,
    )
    config = akquant.BacktestConfig(
        strategy_config=akquant.StrategyConfig(
            initial_cash=100_000.0,
            exit_on_last_bar=False,
            risk=RiskConfig(account_mode="margin", allow_force_liquidation=False),
        ),
        instruments_config=[option, future],
        market_rules=_rules(),
    )
    result = akquant.run_backtest(
        data={
            "OPT": _daily("OPT", [1.0] * len(DAYS)),
            "FUT": _daily("FUT", [100.0, 105.0, 110.0, 112.0]),
        },
        strategy=strategy,
        config=config,
        show_progress=False,
    )

    print(f"\n=== settlement_type={settlement_type} ===")
    for day in DAYS:
        opt_pos, fut_pos = strategy.pos_log[day]
        acct = strategy.account_log[day]
        print(
            f"{day}  期权持仓={opt_pos:.0f}  期货持仓={fut_pos:.0f}  "
            f"现金={float(acct['cash']):.2f}  权益={float(acct['equity']):.2f}"
        )
    trades = result.trades_df
    if len(trades):
        row = trades.iloc[0]
        print(
            f"期权腿平仓: exit_price={float(row['exit_price']):.2f}  "
            f"pnl={float(row['pnl']):.2f}"
        )
    print(f"成交笔数={len(trades)}  到期事件数={len(strategy.expiries)}")

    # 实物交割: 12/04 期权归零, 标的期货多 1 手; 现金 = 10 万 - 权利金 10 - 行权费 0.6
    assert strategy.pos_log[DAYS[-1]] == (0.0, 1.0)
    assert strategy.expiries[0]["delivery_symbol"] == "FUT"
    assert strategy.expiries[0]["delivery_quantity"] == 1.0
    assert float(strategy.account_log[DAYS[-1]]["cash"]) == (
        100_000.0 - 10.0 - EXERCISE_FEE
    )
    return result


def main() -> None:
    """运行示例."""
    run_example("physical")


if __name__ == "__main__":
    main()
