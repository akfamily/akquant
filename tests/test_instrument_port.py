# -*- coding: utf-8 -*-
"""Engine.instrument_port(): 引擎运行中登记合约.

``Engine.run()`` 独占引擎对象, 运行期间不能再调 ``add_instrument``。端口在 ``run()``
之前取出, 之后可在任意线程(含策略回调)里投递合约: 引擎排空事件通道时登记, 先于同一
通道里随后到达的委托, 所以紧跟着对新合约下的单不会因合约不存在被拒。
"""

from typing import Any, List, Optional

import akquant
import pandas as pd


def _bars(symbol: str, n: int) -> List[Any]:
    out = []
    for i in range(n):
        ts = pd.Timestamp("2024-01-02 10:00:00", tz="UTC") + pd.Timedelta(days=i)
        out.append(
            akquant.Bar(
                timestamp=int(ts.value),
                open=10.0,
                high=10.5,
                low=9.5,
                close=10.0,
                volume=100000.0,
                symbol=symbol,
            )
        )
    return out


def _instrument(symbol: str, lot_size: float = 1.0) -> Any:
    return akquant.Instrument(
        symbol=symbol,
        asset_type=akquant.AssetType.Stock,
        multiplier=1.0,
        margin_ratio=1.0,
        tick_size=0.01,
        lot_size=lot_size,
    )


def _engine() -> Any:
    engine = akquant.Engine()
    engine.use_simple_market(0.0)
    engine.configure_sessions(sessions={"default": "ALWAYS_OPEN"})
    engine.set_cash(100000.0)
    engine.add_instrument(_instrument("AAA"))
    engine.add_bars(_bars("AAA", 3) + _bars("BBB", 3))
    return engine


class _BuyUnlisted(akquant.Strategy):
    """在 BBB 的第一根 bar 上(可选地先登记 BBB)对它下一张市价买单."""

    port: Optional[Any] = None

    def on_start(self) -> None:
        self.sent = False

    def on_bar(self, bar: Any) -> None:
        if bar.symbol == "BBB" and not self.sent:
            self.sent = True
            if self.port is not None:
                self.port.register([_instrument("BBB")])
            self.buy(symbol="BBB", quantity=100)


def _run(with_port: bool) -> Any:
    engine = _engine()
    strategy = _BuyUnlisted()
    if with_port:
        # 必须在 run() 之前取: 运行期间引擎对象被独占
        strategy.port = engine.instrument_port()
    engine.run(strategy, show_progress=False)
    return engine, strategy


def test_order_on_unregistered_instrument_is_rejected() -> None:
    """对照: 没有登记 BBB, 委托因合约不存在被拒, 没有成交."""
    engine, _strategy = _run(with_port=False)

    (order,) = [o for o in engine.orders if o.symbol == "BBB"]
    assert order.status == akquant.OrderStatus.Rejected
    assert "Instrument not found" in order.reject_reason
    assert [t for t in engine.trades if t.symbol == "BBB"] == []


def test_instrument_registered_mid_run_accepts_the_order_that_follows() -> None:
    """回调里先登记 BBB 再下单: 委托通过风控并成交."""
    engine, strategy = _run(with_port=True)

    (order,) = [o for o in engine.orders if o.symbol == "BBB"]
    assert order.status == akquant.OrderStatus.Filled, order.reject_reason
    (trade,) = [t for t in engine.trades if t.symbol == "BBB"]
    assert trade.quantity == 100


class _BuyOddLot(akquant.Strategy):
    """在 AAA 的第一根 bar 上买 150 股(不是 100 的整数倍)."""

    def on_start(self) -> None:
        self.sent = False

    def on_bar(self, bar: Any) -> None:
        if bar.symbol == "AAA" and not self.sent:
            self.sent = True
            self.buy(symbol="AAA", quantity=150)


def _run_odd_lot(override: bool) -> Any:
    engine = akquant.Engine()
    engine.use_simple_market(0.0)
    engine.configure_sessions(sessions={"default": "ALWAYS_OPEN"})
    engine.set_cash(100000.0)
    engine.add_instrument(_instrument("AAA", lot_size=100.0))
    engine.add_bars(_bars("AAA", 3))
    port = engine.instrument_port()
    port.register([])  # 空列表不投递, 也不报错
    if override:
        port.register([_instrument("AAA", lot_size=1.0)])
    engine.run(_BuyOddLot(), show_progress=False)
    (order,) = engine.orders
    return order


def test_registering_an_existing_symbol_overrides_its_parameters() -> None:
    """同名合约按新参数覆盖: 每手 100 股改成 1 股后, 150 股的委托不再被拒."""
    rejected = _run_odd_lot(override=False)
    assert rejected.status == akquant.OrderStatus.Rejected
    assert "lot size 100" in rejected.reject_reason

    accepted = _run_odd_lot(override=True)
    assert accepted.status == akquant.OrderStatus.Filled, accepted.reject_reason
