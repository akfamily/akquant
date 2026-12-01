"""期权卖方保证金四种模型经回测入口的结果.

卖出开仓后 `margin_curve` 上的占用保证金, 四种 `option_margin_model` 各自的期望值
写死在表里(与引擎单测里固化的同一组输入、同一组数值)。保证金模型在引擎里是按名字
登记的独立实现, 这里锁住“配置里的名字 → 实际用到的公式”这条链路。
"""

from typing import Any, List, Optional, cast

import akquant as aq
import pandas as pd
import pytest
from akquant import Bar, Strategy

_OPT = "OPT"
_UL = "UL"
_MODELS = [
    "RATIO",
    "CHINA_SINGLE_LEG",
    "US_BROKER_SINGLE_LEG",
    "US_BROKER_SINGLE_LEG_VOL_ADJUSTED",
]

# (场景, 期权类型, 卖出张数, 期权价, 标的价(None=没有标的行情), 隐含波动率, 参考波动率,
#  四种模型的占用保证金, 顺序同 _MODELS)。行权价 100、乘数 100、保证金率 0.2。
_CASES = [
    # 虚值认购: 比例口径 (3 + 90×0.2)×100×2; 单腿口径 (3 + max(90×r − 10, 90×f))×100×2
    ("call_otm", "CALL", 2, 3.0, 90.0, None, None, [4200.0, 1860.0, 2400.0, 2400.0]),
    # 实值认沽 + 波动率调整: 最后一种 = 美股单腿每单位 23 × (1 + 0.3/0.2) × 100
    ("put_vol", "PUT", 1, 4.0, 95.0, 0.3, 0.2, [2300.0, 1540.0, 2300.0, 5750.0]),
    # 没有标的行情: 四种模型都退回 期权价 × (1 + 保证金率) × 乘数 × 张数
    ("no_underlying", "CALL", 2, 3.0, None, 0.3, 0.2, [720.0, 720.0, 720.0, 720.0]),
]


class _SellOnce(Strategy):
    quantity = 1

    def __init__(self) -> None:
        super().__init__()
        self.sent = False

    def on_bar(self, bar: Bar) -> None:
        if bar.symbol == _OPT and not self.sent:
            self.sell(_OPT, self.quantity)
            self.sent = True


def _flat(price: float) -> pd.DataFrame:
    index = pd.date_range("2024-01-02 15:00", periods=4, freq="B").tz_localize(
        "Asia/Shanghai"
    )
    return pd.DataFrame(
        {
            "open": price,
            "high": price,
            "low": price,
            "close": price,
            "volume": 1e9,
        },
        index=index,
    )


def _short_margin(
    model: str,
    option_type: str,
    quantity: int,
    option_price: float,
    underlying_price: Optional[float],
    implied_volatility: Optional[float],
    reference_volatility: Optional[float],
) -> float:
    class _Sell(_SellOnce):
        pass

    _Sell.quantity = quantity
    data = {_OPT: _flat(option_price)}
    instruments = [
        aq.InstrumentConfig(
            symbol=_OPT,
            asset_type="OPTION",
            multiplier=100,
            margin_ratio=0.2,
            option_type=cast(Any, option_type),
            strike_price=100,
            expiry_date=20991231,
            underlying_symbol=_UL,
            option_margin_model=cast(Any, model),
            implied_volatility=implied_volatility,
            reference_volatility=reference_volatility,
        )
    ]
    if underlying_price is not None:
        data[_UL] = _flat(underlying_price)
        instruments.append(aq.InstrumentConfig(symbol=_UL, asset_type="STOCK"))
    result = aq.run_backtest(
        data=data,
        strategy=_Sell,
        show_progress=False,
        freq="1d",
        config=aq.BacktestConfig(
            strategy_config=aq.StrategyConfig(initial_cash=1_000_000.0),
            instruments_config=instruments,
        ),
    )
    sells = result.orders_df[result.orders_df["side"].astype(str) == "sell"]
    assert float(sells["filled_quantity"].sum()) == quantity
    return float(result.margin_curve.iloc[-1])


def _params() -> List[object]:
    params: List[object] = []
    for (
        name,
        option_type,
        quantity,
        price,
        underlying,
        implied,
        reference,
        want,
    ) in _CASES:
        for model, expected in zip(_MODELS, want):
            params.append(
                pytest.param(
                    model,
                    option_type,
                    quantity,
                    price,
                    underlying,
                    implied,
                    reference,
                    expected,
                    id=f"{name}-{model}",
                )
            )
    return params


@pytest.mark.parametrize(
    "model,option_type,quantity,price,underlying,implied,reference,expected",
    _params(),
)
def test_short_option_margin_by_model(
    model: str,
    option_type: str,
    quantity: int,
    price: float,
    underlying: Optional[float],
    implied: Optional[float],
    reference: Optional[float],
    expected: float,
) -> None:
    """卖出开仓后的占用保证金与该模型固化的数值一致."""
    margin = _short_margin(
        model, option_type, quantity, price, underlying, implied, reference
    )
    assert margin == pytest.approx(expected, rel=1e-12)
