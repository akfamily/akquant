"""期权组合保证金: ``RiskConfig(option_portfolio_margin=True)`` 按组合口径合并保证金.

缺省关闭时, 每个期权空头腿按单腿公式分别收取保证金再相加;
开启后, 同一标的的期权持仓会先按策略组合匹配(跨式、宽跨式、牛市/熊市价差等),
再按组合口径计算保证金, 占用明显更低.

本示例用合成日线在同一组持仓上对比两种设置下的账户保证金:

- 跨式空头(卖 CALL@100 + 卖 PUT@100): 单腿 1500 + 1400 = 2900,
  组合 ``max(1500, 1400) + 认沽权利金 2.0×100 = 1700``;
- 宽跨式空头(卖 CALL@105 + 卖 PUT@95): 单腿 900 + 800 = 1700,
  组合 ``max(900, 800) + 认沽权利金 1.0×100 = 1000``;
- 认购牛市价差(买 CALL@95 + 卖 CALL@105): 单腿 400 + 900 = 1300,
  组合风险保证金为 0, 只占长腿权利金 400.

运行方式::

    python examples/88_option_portfolio_margin.py

适用版本 0.4.39 及之后的开发版。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, cast

import akquant
import pandas as pd
from akquant import Bar, Strategy
from akquant.config import RiskConfig

DAYS = ["2023-11-29", "2023-11-30", "2023-12-01", "2023-12-04"]
EXPIRY = 20231215  # 晚于数据窗口, 回测期间不触发到期结算
MULT = 100.0
SPOT = 100.0

# (symbol, option_type, strike, option_price, side, qty)
Leg = tuple[str, str, float, float, str, int]

STRADDLE: list[Leg] = [
    ("OPT_C", "CALL", 100.0, 3.0, "sell", 1),
    ("OPT_P", "PUT", 100.0, 2.0, "sell", 1),
]
STRANGLE: list[Leg] = [
    ("OPT_C", "CALL", 105.0, 2.0, "sell", 1),
    ("OPT_P", "PUT", 95.0, 1.0, "sell", 1),
]
BULL_SPREAD: list[Leg] = [
    ("OPT_C1", "CALL", 95.0, 4.0, "buy", 1),
    ("OPT_C2", "CALL", 105.0, 2.0, "sell", 1),
]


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


def _zero_fee_rules() -> akquant.MarketRulesConfig:
    """期权规则表: 全零费用, 只观察保证金差异."""
    return akquant.MarketRulesConfig(
        rule_tables=(
            akquant.CNOptionsRules(
                commission_per_contract=0.0,
                exchange_fee_per_contract=0.0,
                clearing_fee_per_contract=0.0,
                exercise_fee_per_contract=0.0,
            ),
        )
    )


def _option_instrument(
    symbol: str, option_type: str, strike: float
) -> akquant.InstrumentConfig:
    return akquant.InstrumentConfig(
        symbol=symbol,
        asset_type="OPTION",
        multiplier=MULT,
        option_type=cast(Literal["CALL", "PUT"], option_type),
        strike_price=strike,
        expiry_date=EXPIRY,
        underlying_symbol="UL",
    )


class OpenLegsStrategy(Strategy):
    """首日一次性按 legs 下单, 记录每天账户快照."""

    legs: Sequence[Leg]

    def __init__(self) -> None:
        """初始化下单标记与账户记录."""
        super().__init__()
        self.sent = False
        self.account_log: dict[str, dict[str, Any]] = {}

    def on_bar(self, bar: Bar) -> None:
        """记录账户快照, 首日在标的 UL 的 bar 上下单."""
        day = str(bar.timestamp_iso)[:10]
        self.account_log[day] = dict(self.get_account())
        if not self.sent and day == DAYS[0] and bar.symbol == "UL":
            self.sent = True
            for symbol, _, _, _, side, qty in self.legs:
                if side == "buy":
                    self.buy(symbol, qty)
                else:
                    self.sell(symbol, qty)


def run_case(legs: Sequence[Leg], *, combo: bool) -> float:
    """跑一次回测, 返回末日账户保证金."""
    strategy = OpenLegsStrategy()
    strategy.legs = legs
    instruments: list[akquant.InstrumentConfig] = [
        akquant.InstrumentConfig(symbol="UL", asset_type="STOCK")
    ]
    data: dict[str, pd.DataFrame] = {"UL": _daily("UL", [SPOT] * len(DAYS))}
    for symbol, option_type, strike, price, _, _ in legs:
        instruments.append(_option_instrument(symbol, option_type, strike))
        data[symbol] = _daily(symbol, [price] * len(DAYS))
    config = akquant.BacktestConfig(
        strategy_config=akquant.StrategyConfig(
            initial_cash=1_000_000.0,
            exit_on_last_bar=False,
            risk=RiskConfig(option_portfolio_margin=combo),
        ),
        instruments_config=instruments,
        market_rules=_zero_fee_rules(),
    )
    akquant.run_backtest(
        data=data,
        strategy=strategy,
        config=config,
        show_progress=False,
    )
    return float(strategy.account_log[DAYS[-1]]["margin"])


def main() -> None:
    """对比三种组合在组合保证金开关下的占用."""
    cases = [
        ("跨式空头", STRADDLE, 2900.0, 1700.0),
        ("宽跨式空头", STRANGLE, 1700.0, 1000.0),
        ("认购牛市价差", BULL_SPREAD, 1300.0, 400.0),
    ]
    print(f"{'组合':<12}{'单腿相加':>12}{'组合口径':>12}{'节省':>12}")
    for name, legs, expected_off, expected_on in cases:
        margin_off = run_case(legs, combo=False)
        margin_on = run_case(legs, combo=True)
        saved = margin_off - margin_on
        print(
            f"{name:<12}{margin_off:>12.2f}{margin_on:>12.2f}{saved:>12.2f}",
        )
        assert margin_off == expected_off, (name, margin_off)
        assert margin_on == expected_on, (name, margin_on)
    print("\n组合保证金缺省关闭; 开启后按组合口径收取, 不改变成交与盈亏.")


if __name__ == "__main__":
    main()
