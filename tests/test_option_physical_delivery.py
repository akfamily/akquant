"""期权实物交割(settlement_type="physical"): 到期转标的持仓/实物交收, 缺省现金结算."""

from typing import Any, Literal, Optional

import akquant
import pandas as pd
import pytest
from akquant import Bar, SettlementType, Strategy
from akquant.config import RiskConfig

DAYS = ["2023-11-29", "2023-11-30", "2023-12-01", "2023-12-04"]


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


def _rules(exercise_fee: float = 0.6) -> akquant.MarketRulesConfig:
    return akquant.MarketRulesConfig(
        rule_tables=(
            akquant.CNOptionsRules(
                commission_per_contract=0.0,
                exchange_fee_per_contract=0.0,
                clearing_fee_per_contract=0.0,
                exercise_fee_per_contract=exercise_fee,
            ),
        )
    )


class _Recorder(Strategy):
    target: str = "OPT"
    action: str = "buy"
    quantity: int = 1

    def __init__(self) -> None:
        super().__init__()
        self.expiries: list[dict[str, Any]] = []
        self.pos_log: dict[tuple[str, str], float] = {}
        self.acct_log: dict[str, dict[str, Any]] = {}
        self.sent = False

    def on_bar(self, bar: Bar) -> None:
        day = str(bar.timestamp_iso)[:10]
        self.pos_log[(day, bar.symbol)] = float(self.get_position(bar.symbol))
        self.acct_log[day] = dict(self.get_account())
        if not self.sent and bar.symbol == self.target and day == DAYS[0]:
            self.sent = True
            if self.action == "buy":
                self.buy(self.target, self.quantity)
            else:
                self.sell(self.target, self.quantity)

    def on_expiry(self, event: dict[str, Any]) -> None:
        self.expiries.append(dict(event))


def _option(
    *,
    settlement_type: Any = "physical",
    option_type: Literal["CALL", "PUT"] = "CALL",
    multiplier: float = 10.0,
    strike: float = 100.0,
    underlying: str = "FUT",
    settlement_price: Optional[float] = None,
) -> akquant.InstrumentConfig:
    return akquant.InstrumentConfig(
        symbol="OPT",
        asset_type="OPTION",
        multiplier=multiplier,
        option_type=option_type,
        strike_price=strike,
        expiry_date=20231201,
        underlying_symbol=underlying,
        settlement_type=settlement_type,
        settlement_price=settlement_price,
    )


def _run(
    strategy: _Recorder,
    data: dict[str, pd.DataFrame],
    instruments: list[akquant.InstrumentConfig],
    risk: Optional[RiskConfig] = None,
    exercise_fee: float = 0.6,
) -> Any:
    config = akquant.BacktestConfig(
        strategy_config=akquant.StrategyConfig(
            initial_cash=100_000.0,
            exit_on_last_bar=False,
            risk=risk or RiskConfig(allow_force_liquidation=False),
        ),
        instruments_config=instruments,
        market_rules=_rules(exercise_fee),
    )
    return akquant.run_backtest(
        data=data, strategy=strategy, config=config, show_progress=False
    )


_FUT = akquant.InstrumentConfig(
    symbol="FUT", asset_type="FUTURES", multiplier=10.0, margin_ratio=0.1
)
_MARGIN_RISK = RiskConfig(account_mode="margin", allow_force_liquidation=False)


def test_physical_long_call_on_futures_opens_long_futures() -> None:
    """期货标的实值认购多头行权: 转成多头期货, 按行权价入账, 收行权费."""
    strat = _Recorder()
    result = _run(
        strat,
        {
            "OPT": _daily("OPT", DAYS, [1.0] * 4),
            "FUT": _daily("FUT", DAYS, [100.0, 105.0, 110.0, 112.0]),
        },
        [_option(), _FUT],
        risk=_MARGIN_RISK,
    )
    # 到期日当天仍持有期权, 进入下一交易日(12/04)才交收
    assert strat.pos_log[("2023-12-01", "OPT")] == 1.0
    assert strat.pos_log[("2023-12-01", "FUT")] == 0.0
    assert strat.pos_log[("2023-12-04", "OPT")] == 0.0
    assert strat.pos_log[("2023-12-04", "FUT")] == pytest.approx(1.0)

    assert len(strat.expiries) == 1
    event = strat.expiries[0]
    assert event["settlement_type"] == "physical"
    assert event["cash_flow"] == pytest.approx(0.0)
    assert event["fee"] == pytest.approx(0.6)
    assert event["settlement_price"] == pytest.approx(110.0)
    assert event["delivery_symbol"] == "FUT"
    assert event["delivery_quantity"] == pytest.approx(1.0)
    assert event["delivery_price"] == pytest.approx(100.0)

    # 期权腿按内在价值 10 平仓: 盈亏 (10 - 1) × 10
    trades = result.trades_df
    assert len(trades) == 1
    assert float(trades["exit_price"].iloc[0]) == pytest.approx(10.0)
    assert float(trades["pnl"].iloc[0]) == pytest.approx((10.0 - 1.0) * 10.0)

    # 保证金账户: 现金 = 初始 - 权利金 10 - 行权费 0.6; 12/04 期货浮动盈亏 (112-100)×10
    account = strat.acct_log["2023-12-04"]
    assert float(account["cash"]) == pytest.approx(100_000.0 - 10.0 - 0.6)
    assert float(account["equity"]) == pytest.approx(
        100_000.0 - 10.0 - 0.6 + (112.0 - 100.0) * 10.0
    )


@pytest.mark.parametrize(
    ("side", "option_type", "ul_closes", "expected_qty", "expected_fee"),
    [
        ("sell", "CALL", [100.0, 105.0, 110.0, 112.0], -1.0, 0.0),
        ("buy", "PUT", [100.0, 95.0, 90.0, 90.0], -1.0, 0.6),
        ("sell", "PUT", [100.0, 95.0, 90.0, 90.0], 1.0, 0.0),
    ],
)
def test_physical_delivery_directions(
    side: str,
    option_type: Literal["CALL", "PUT"],
    ul_closes: list[float],
    expected_qty: float,
    expected_fee: float,
) -> None:
    """认购多头/认沽空头转多, 认沽多头/认购空头转空; 行权费只向实值多头收."""
    strat = _Recorder()
    strat.action = side
    _run(
        strat,
        {
            "OPT": _daily("OPT", DAYS, [1.0] * 4),
            "FUT": _daily("FUT", DAYS, ul_closes),
        },
        [_option(option_type=option_type), _FUT],
        risk=_MARGIN_RISK,
    )
    assert strat.pos_log[("2023-12-04", "FUT")] == pytest.approx(expected_qty)
    event = strat.expiries[0]
    assert event["delivery_quantity"] == pytest.approx(expected_qty)
    assert event["fee"] == pytest.approx(expected_fee)


def test_physical_otm_expires_without_delivery() -> None:
    """虚值期权行权放弃/被指派不交收, 不产生标的持仓."""
    strat = _Recorder()
    _run(
        strat,
        {
            "OPT": _daily("OPT", DAYS, [1.0] * 4),
            "FUT": _daily("FUT", DAYS, [100.0, 99.0, 90.0, 90.0]),
        },
        [_option(), _FUT],
        risk=_MARGIN_RISK,
    )
    assert strat.pos_log[("2023-12-04", "OPT")] == 0.0
    assert strat.pos_log[("2023-12-04", "FUT")] == 0.0
    event = strat.expiries[0]
    assert event["settlement_type"] == "physical"
    assert event["fee"] == pytest.approx(0.0)
    assert event["delivery_symbol"] is None
    assert event["delivery_quantity"] is None
    assert event["delivery_price"] is None


def test_physical_etf_call_delivers_shares_and_cash() -> None:
    """ETF 标的实值认购行权: 按行权价买入 ETF 份额并扣减现金."""
    strat = _Recorder()
    etf = akquant.InstrumentConfig(symbol="ETF", asset_type="FUND", multiplier=1.0)
    _run(
        strat,
        {
            "OPT": _daily("OPT", DAYS, [0.1] * 4),
            "ETF": _daily("ETF", DAYS, [2.6, 2.65, 2.7, 2.7]),
        },
        [
            _option(multiplier=10_000.0, strike=2.5, underlying="ETF"),
            etf,
        ],
    )
    assert strat.pos_log[("2023-12-04", "ETF")] == pytest.approx(10_000.0)
    event = strat.expiries[0]
    assert event["delivery_symbol"] == "ETF"
    assert event["delivery_quantity"] == pytest.approx(10_000.0)
    assert event["delivery_price"] == pytest.approx(2.5)
    assert event["fee"] == pytest.approx(0.6)
    # 现金: 初始 - 权利金 0.1×10000 - 行权价 2.5×10000 - 行权费 0.6
    account = strat.acct_log["2023-12-04"]
    assert float(account["cash"]) == pytest.approx(100_000.0 - 1_000.0 - 25_000.0 - 0.6)


def test_physical_etf_put_delivers_short_shares_and_cash() -> None:
    """ETF 标的实值认沽多头行权: 按行权价卖出 ETF 份额并收到现金."""
    strat = _Recorder()
    etf = akquant.InstrumentConfig(symbol="ETF", asset_type="FUND", multiplier=1.0)
    _run(
        strat,
        {
            "OPT": _daily("OPT", DAYS, [0.1] * 4),
            "ETF": _daily("ETF", DAYS, [2.5, 2.45, 2.3, 2.3]),
        },
        [
            _option(
                option_type="PUT",
                multiplier=10_000.0,
                strike=2.5,
                underlying="ETF",
            ),
            etf,
        ],
    )
    assert strat.pos_log[("2023-12-04", "ETF")] == pytest.approx(-10_000.0)
    account = strat.acct_log["2023-12-04"]
    assert float(account["cash"]) == pytest.approx(100_000.0 - 1_000.0 + 25_000.0 - 0.6)


def test_default_cash_settlement_has_no_delivery() -> None:
    """不设 settlement_type 时保持现金结算, 不产生标的持仓."""
    strat = _Recorder()
    _run(
        strat,
        {
            "OPT": _daily("OPT", DAYS, [1.0] * 4),
            "FUT": _daily("FUT", DAYS, [100.0, 105.0, 110.0, 112.0]),
        },
        [_option(settlement_type=None), _FUT],
        risk=_MARGIN_RISK,
    )
    assert strat.pos_log[("2023-12-04", "FUT")] == 0.0
    event = strat.expiries[0]
    assert event["settlement_type"] is None
    assert event["cash_flow"] == pytest.approx((110.0 - 100.0) * 10.0)
    assert event["delivery_symbol"] is None


def test_physical_without_registered_underlying_falls_back_to_cash() -> None:
    """标的合约未登记时无法建仓, 退回现金结算(仍收行权费)."""
    strat = _Recorder()
    _run(
        strat,
        {"OPT": _daily("OPT", DAYS, [1.0] * 4)},
        [_option(settlement_price=110.0)],
        risk=_MARGIN_RISK,
    )
    assert strat.pos_log[("2023-12-04", "OPT")] == 0.0
    event = strat.expiries[0]
    assert event["cash_flow"] == pytest.approx((110.0 - 100.0) * 10.0)
    assert event["fee"] == pytest.approx(0.6)
    assert event["delivery_symbol"] is None


def test_settlement_type_physical_is_accepted() -> None:
    """InstrumentConfig 接受 physical(期权), SettlementType.Physical 也能解析."""
    conf = akquant.InstrumentConfig(
        symbol="OPT",
        asset_type="OPTION",
        option_type="CALL",
        strike_price=100.0,
        expiry_date=20231201,
        underlying_symbol="UL",
        settlement_type="physical",
    )
    assert conf.settlement_type == "physical"

    from akquant.backtest._option_helpers import _parse_settlement_type

    parsed, mode = _parse_settlement_type("physical")
    assert parsed == SettlementType.Physical
    assert mode == "PHYSICAL"
    parsed2, mode2 = _parse_settlement_type(SettlementType.Physical)
    assert parsed2 == SettlementType.Physical
    assert mode2 == "PHYSICAL"
