"""期权组合保证金(option_portfolio_margin): 缺省关闭, 开启后按组合口径合并保证金."""

from collections.abc import Sequence
from typing import Any, Literal, Optional, cast

import akquant
import pandas as pd
import pytest
from akquant import Bar, Strategy
from akquant.config import RiskConfig

DAYS = ["2023-11-29", "2023-11-30", "2023-12-01", "2023-12-04"]
EXPIRY = 20231215  # 晚于数据窗口, 回测期间不触发到期结算
MULT = 100.0
S = 100.0

Leg = tuple[str, str, float, float, str, int]
# (symbol, option_type, strike, option_price, side, qty)


def _daily(symbol: str, days: list[str], closes: list[float]) -> pd.DataFrame:
    ts = pd.to_datetime(list(days))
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
    symbol: str, option_type: str, strike: float, expiry: int
) -> akquant.InstrumentConfig:
    return akquant.InstrumentConfig(
        symbol=symbol,
        asset_type="OPTION",
        multiplier=MULT,
        option_type=cast(Literal["CALL", "PUT"], option_type),
        strike_price=strike,
        expiry_date=expiry,
        underlying_symbol="UL",
    )


def _run(
    legs: Sequence[Leg],
    *,
    combo: bool,
    initial_cash: float = 1_000_000.0,
    expires: Optional[dict[str, int]] = None,
    strategy: Strategy,
) -> Any:
    """按 legs 建合约与数据, 跑策略."""
    expires = expires or {}
    instruments: list[akquant.InstrumentConfig] = [
        akquant.InstrumentConfig(symbol="UL", asset_type="STOCK")
    ]
    data: dict[str, pd.DataFrame] = {"UL": _daily("UL", DAYS, [S] * len(DAYS))}
    for symbol, option_type, strike, price, _, _ in legs:
        instruments.append(
            _option_instrument(symbol, option_type, strike, expires.get(symbol, EXPIRY))
        )
        data[symbol] = _daily(symbol, DAYS, [price] * len(DAYS))
    config = akquant.BacktestConfig(
        strategy_config=akquant.StrategyConfig(
            initial_cash=initial_cash,
            exit_on_last_bar=False,
            risk=RiskConfig(option_portfolio_margin=combo),
        ),
        instruments_config=instruments,
        market_rules=_zero_fee_rules(),
    )
    return akquant.run_backtest(
        data=data, strategy=strategy, config=config, show_progress=False
    )


class _OpenOnFirstBar(Strategy):
    """首日(UL 的 bar 上)按 legs 一次性下单, 记录每天账户快照."""

    legs: Sequence[Leg]

    def __init__(self) -> None:
        super().__init__()
        self.sent = False
        self.acct_log: dict[str, dict[str, Any]] = {}

    def on_bar(self, bar: Bar) -> None:
        day = str(bar.timestamp_iso)[:10]
        self.acct_log[day] = dict(self.get_account())
        if not self.sent and day == DAYS[0] and bar.symbol == "UL":
            self.sent = True
            for symbol, _, _, _, side, qty in self.legs:
                if side == "buy":
                    self.buy(symbol, qty)
                else:
                    self.sell(symbol, qty)


def _margin(
    legs: Sequence[Leg],
    *,
    combo: bool,
    expires: Optional[dict[str, int]] = None,
) -> float:
    strategy = _OpenOnFirstBar()
    strategy.legs = legs
    _run(legs, combo=combo, expires=expires, strategy=strategy)
    return float(strategy.acct_log[DAYS[-1]]["margin"])


# 单腿 CHINA_SINGLE_LEG 口径(标的 100、乘数 100):
# 每张 = (权利金 + max(12 - 虚值, 保底 7 或行权价×7%)) × 100


def test_default_option_portfolio_margin_is_off() -> None:
    """缺省关闭组合保证金."""
    assert RiskConfig().option_portfolio_margin is False


def test_disabled_sums_single_legs() -> None:
    """缺省关闭: 跨式空头按单腿相加 = 1500 + 1400."""
    legs = [
        ("OPT_C", "CALL", 100.0, 3.0, "sell", 1),
        ("OPT_P", "PUT", 100.0, 2.0, "sell", 1),
    ]
    assert _margin(legs, combo=False) == pytest.approx(1500.0 + 1400.0)


def test_enabled_short_straddle() -> None:
    """跨式空头: max(1500, 1400) + 保证金较低腿(认沽 2.0)×100 = 1700."""
    legs = [
        ("OPT_C", "CALL", 100.0, 3.0, "sell", 1),
        ("OPT_P", "PUT", 100.0, 2.0, "sell", 1),
    ]
    assert _margin(legs, combo=True) == pytest.approx(1500.0 + 200.0)


def test_enabled_short_strangle() -> None:
    """宽跨式空头(高行权价认购 + 低行权价认沽): max(900, 800) + 1.0×100 = 1000."""
    legs = [
        ("OPT_C", "CALL", 105.0, 2.0, "sell", 1),
        ("OPT_P", "PUT", 95.0, 1.0, "sell", 1),
    ]
    assert _margin(legs, combo=False) == pytest.approx(900.0 + 800.0)
    assert _margin(legs, combo=True) == pytest.approx(900.0 + 100.0)


def test_enabled_bull_call_spread_zero_risk_margin() -> None:
    """认购牛市价差(买低行权价 + 卖高行权价): 风险保证金 0, 只占长腿权利金 400."""
    legs = [
        ("OPT_C1", "CALL", 95.0, 4.0, "buy", 1),
        ("OPT_C2", "CALL", 105.0, 2.0, "sell", 1),
    ]
    assert _margin(legs, combo=False) == pytest.approx(400.0 + 900.0)
    assert _margin(legs, combo=True) == pytest.approx(400.0)


def test_enabled_bear_call_spread_width_margin() -> None:
    """认购熊市价差(卖低行权价 + 买高行权价): 风险保证金 = 价差 10×100 + 长腿 100."""
    legs = [
        ("OPT_C1", "CALL", 95.0, 3.0, "sell", 1),
        ("OPT_C2", "CALL", 105.0, 1.0, "buy", 1),
    ]
    assert _margin(legs, combo=False) == pytest.approx(1500.0 + 100.0)
    assert _margin(legs, combo=True) == pytest.approx(1000.0 + 100.0)


def test_enabled_bull_put_spread_width_margin() -> None:
    """认沽牛市价差(卖高行权价 + 买低行权价): 风险保证金 = 价差 10×100 + 长腿 100."""
    legs = [
        ("OPT_P1", "PUT", 105.0, 3.0, "sell", 1),
        ("OPT_P2", "PUT", 95.0, 1.0, "buy", 1),
    ]
    assert _margin(legs, combo=False) == pytest.approx(1500.0 + 100.0)
    assert _margin(legs, combo=True) == pytest.approx(1000.0 + 100.0)


def test_enabled_bear_put_spread_zero_risk_margin() -> None:
    """认沽熊市价差(买高行权价 + 卖低行权价): 风险保证金 0, 只占长腿权利金 300."""
    legs = [
        ("OPT_P1", "PUT", 105.0, 3.0, "buy", 1),
        ("OPT_P2", "PUT", 95.0, 0.5, "sell", 1),
    ]
    assert _margin(legs, combo=False) == pytest.approx(300.0 + 750.0)
    assert _margin(legs, combo=True) == pytest.approx(300.0)


def test_enabled_spread_pairs_then_remaining_short_single_leg() -> None:
    """2 张卖购 + 1 张买购: 1 对成熊市价差(1000), 剩 1 张卖购按单腿 1500, 加长腿 100."""
    legs = [
        ("OPT_C1", "CALL", 95.0, 3.0, "sell", 2),
        ("OPT_C2", "CALL", 105.0, 1.0, "buy", 1),
    ]
    assert _margin(legs, combo=True) == pytest.approx(1000.0 + 1500.0 + 100.0)


def test_enabled_cross_expiry_legs_are_not_combined() -> None:
    """不同到期日的两腿不组合, 退回单腿相加."""
    legs = [
        ("OPT_C", "CALL", 100.0, 3.0, "sell", 1),
        ("OPT_P", "PUT", 100.0, 2.0, "sell", 1),
    ]
    expires = {"OPT_C": 20231215, "OPT_P": 20231222}
    assert _margin(legs, combo=False, expires=expires) == pytest.approx(2900.0)
    assert _margin(legs, combo=True, expires=expires) == pytest.approx(2900.0)


def test_enabled_wrong_strike_order_not_combined() -> None:
    """卖认购行权价低于卖认沽(反向宽跨式, 非交易所组合): 不组合, 单腿相加."""
    legs = [
        ("OPT_C", "CALL", 95.0, 3.0, "sell", 1),
        ("OPT_P", "PUT", 105.0, 3.0, "sell", 1),
    ]
    assert _margin(legs, combo=True) == pytest.approx(1500.0 + 1500.0)


class _TwoStep(Strategy):
    """DAY0 卖购, DAY1 再卖沽."""

    def __init__(self) -> None:
        super().__init__()
        self.step = 0

    def on_bar(self, bar: Bar) -> None:
        day = str(bar.timestamp_iso)[:10]
        if day == DAYS[0] and bar.symbol == "OPT_C" and self.step == 0:
            self.sell("OPT_C", 1)
            self.step = 1
        elif day == DAYS[1] and bar.symbol == "OPT_P" and self.step == 1:
            self.sell("OPT_P", 1)
            self.step = 2


def _two_step_orders(combo: bool) -> list[str]:
    legs = [
        ("OPT_C", "CALL", 100.0, 3.0, "sell", 1),
        ("OPT_P", "PUT", 100.0, 2.0, "sell", 1),
    ]
    result = _run(legs, combo=combo, initial_cash=1800.0, strategy=_TwoStep())
    return [s.lower() for s in result.orders_df.sort_values("created_at")["status"]]


def test_submission_gate_uses_combo_margin() -> None:
    """初始 1800, 卖购后可用 300: 卖沽单腿需 1400 被拒, 组合需 200 通过."""
    assert _two_step_orders(False) == ["filled", "rejected"]
    assert _two_step_orders(True) == ["filled", "filled"]


class _RestOrder(Strategy):
    """已持卖购后, 挂一张远价卖沽测挂单冻结."""

    def __init__(self) -> None:
        super().__init__()
        self.sold = False
        self.rested = False
        self.max_frozen = 0.0

    def on_bar(self, bar: Bar) -> None:
        if self.rested:
            self.max_frozen = max(
                self.max_frozen, float(self.get_account()["frozen_cash"])
            )
        day = str(bar.timestamp_iso)[:10]
        if day == DAYS[0] and bar.symbol == "OPT_C" and not self.sold:
            self.sold = True
            self.sell("OPT_C", 1)
        elif day == DAYS[1] and bar.symbol == "OPT_C" and not self.rested:
            self.rested = True
            # 限价 2.5 高于市价 2.0 的卖单不会成交, 留在途; 冻结按限价估算
            self.sell("OPT_P", 1, price=2.5)


def test_frozen_cash_uses_combo_margin() -> None:
    """挂单冻结与账户口径一致: 已持卖购时按限价 2.5 挂一张卖沽.

    单腿: 卖沽按限价单腿保证金 (2.5 + 12) x 100 = 1450.
    组合: 卖购 1500 与按限价估算的卖沽 1450 配跨式, 组合 = 1500 + 2.5 x 100 = 1750,
    相对已有卖购 1500 的增量为 250.
    """
    legs = [
        ("OPT_C", "CALL", 100.0, 3.0, "sell", 1),
        ("OPT_P", "PUT", 100.0, 2.0, "sell", 1),
    ]

    def _max_frozen(combo: bool) -> float:
        strategy = _RestOrder()
        _run(legs, combo=combo, initial_cash=100_000.0, strategy=strategy)
        return strategy.max_frozen

    assert _max_frozen(False) == pytest.approx(1450.0)
    assert _max_frozen(True) == pytest.approx(250.0)
