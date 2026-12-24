"""策略上的期权对象 self.option 与 Strategy.get_projected_position."""

from typing import Any, Callable, Dict, List, cast

import akquant as aq
import pandas as pd
import pytest
from akquant import Bar, Strategy

_TZ = "Asia/Shanghai"
_UL = "UL"
_UL2 = "UL2"
COLUMNS = [
    "symbol",
    "option_type",
    "strike",
    "expiry",
    "days_to_expiry",
    "multiplier",
    "last_price",
    "position",
    "projected_position",
    "implied_vol",
    "delta",
    "gamma",
    "vega",
    "theta",
]


def _daily(price: float, n: int = 6) -> pd.DataFrame:
    index = pd.date_range("2024-01-02 15:00", periods=n, freq="B").tz_localize(_TZ)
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


def _opt(
    symbol: str, kind: str, strike: float, expiry: int, underlying: str = _UL
) -> aq.InstrumentConfig:
    return aq.InstrumentConfig(
        symbol=symbol,
        asset_type="OPTION",
        multiplier=10000.0,
        margin_ratio=0.35,
        option_type=cast(Any, kind),
        strike_price=strike,
        expiry_date=expiry,
        underlying_symbol=underlying,
    )


# 故意打乱登记顺序: 排序必须由访问器自己保证
_INSTRUMENTS = [
    aq.InstrumentConfig(symbol=_UL, asset_type="STOCK"),
    aq.InstrumentConfig(symbol=_UL2, asset_type="STOCK"),
    _opt("C2", "CALL", 11, 20240228),
    _opt("P1", "PUT", 10, 20240131),
    _opt("C0", "CALL", 9, 20240131),
    _opt("C1", "CALL", 10, 20240131),
    _opt("D1", "CALL", 5, 20240131, _UL2),
    _opt("X1", "CALL", 12, 20240103),
]
_PRICES = {_UL: 10.0, _UL2: 5.0}


def _run(hook: Callable[[Any, int], Any]) -> List[Any]:
    """每根 UL 的 bar 调一次 hook(strategy, n), 返回各次的结果."""
    rows: List[Any] = []

    class _Probe(Strategy):
        def __init__(self) -> None:
            super().__init__()
            self.n = 0

        def on_bar(self, bar: Bar) -> None:
            if bar.symbol != _UL:
                return
            rows.append(hook(self, self.n))
            self.n += 1

    data = {cfg.symbol: _daily(_PRICES.get(cfg.symbol, 0.1)) for cfg in _INSTRUMENTS}
    config = aq.BacktestConfig(
        strategy_config=aq.StrategyConfig(initial_cash=1_000_000.0),
        instruments_config=_INSTRUMENTS,
    )
    aq.run_backtest(data=data, strategy=_Probe(), config=config, show_progress=False)
    return rows


def _symbols(items: List[Any]) -> List[str]:
    return [c.symbol for c in items]


def test_expiries_ascending_unique_per_underlying() -> None:
    """到期日升序去重, 按标的区分, 没有期权的标的为空."""
    row = _run(
        lambda s, n: (
            s.option.expiries(_UL),
            s.option.expiries(_UL2),
            s.option.expiries("NOPE"),
        )
    )[0]
    assert row == ([20240103, 20240131, 20240228], [20240131], [])


def test_contracts_sorted_by_expiry_strike_call_first() -> None:
    """排序: 到期日、行权价、认购在前."""
    rows = _run(lambda s, n: _symbols(s.option.contracts(_UL)))
    assert rows[0] == ["X1", "C0", "C1", "P1", "C2"]


def test_contracts_filters_and_empty() -> None:
    """按到期日、认购认沽过滤; 非法类型报错; 无期权返回空."""

    def hook(s: Any, n: int) -> Any:
        o = s.option
        with pytest.raises(ValueError):
            o.contracts(_UL, option_type="straddle")
        return (
            _symbols(o.contracts(_UL, expiry=20240228)),
            _symbols(o.contracts(_UL, option_type="put")),
            _symbols(o.contracts(_UL, expiry=20240131, option_type="Call")),
            _symbols(o.contracts(_UL2)),
            o.contracts("NOPE"),
        )

    row = _run(hook)[0]
    assert row == (["C2"], ["P1"], ["C0", "C1"], ["D1"], [])


def test_chain_columns_and_values() -> None:
    """期权链列固定, 数值取自合约与行情; 空结果也有这些列."""

    def hook(s: Any, n: int) -> Any:
        return s.option.chain(_UL, expiry=20240131), s.option.chain("NOPE")

    chain, empty = _run(hook)[1]
    assert list(chain.columns) == COLUMNS
    assert list(chain["symbol"]) == ["C0", "C1", "P1"]
    assert list(chain["option_type"]) == ["CALL", "CALL", "PUT"]
    assert list(chain["strike"]) == [9.0, 10.0, 10.0]
    assert set(chain["expiry"]) == {20240131}
    assert set(chain["multiplier"]) == {10000.0}
    assert chain["last_price"].tolist() == pytest.approx([0.1, 0.1, 0.1])
    assert chain["days_to_expiry"].tolist() == [28, 28, 28]
    assert empty.empty and list(empty.columns) == COLUMNS


def test_on_start_sees_only_preliminary_registry() -> None:
    """on_start 里登记表还是回测入口的预备快照(只含有数据的标的本身): 期权链为空."""
    seen: List[Any] = []

    class _Start(Strategy):
        def on_start(self) -> None:
            seen.append(self.option.chain(_UL, expiry=20240131))

        def on_bar(self, bar: Bar) -> None:
            pass

    data = {c.symbol: _daily(_PRICES.get(c.symbol, 0.1)) for c in _INSTRUMENTS}
    config = aq.BacktestConfig(
        strategy_config=aq.StrategyConfig(initial_cash=1_000_000.0),
        instruments_config=_INSTRUMENTS,
    )
    aq.run_backtest(data=data, strategy=_Start(), config=config, show_progress=False)
    chain = seen[0]
    assert list(chain.columns) == COLUMNS and chain.empty


def test_days_to_expiry_follows_backtest_time() -> None:
    """自然日数随回测时间逐日递减, 过期为负; 非期权/未登记报错."""

    def hook(s: Any, n: int) -> Any:
        if n == 0:
            with pytest.raises(ValueError):
                s.option.days_to_expiry(_UL)
            with pytest.raises(KeyError):
                s.option.days_to_expiry("NOPE")
        return s.option.days_to_expiry("C1"), s.option.days_to_expiry("X1")

    rows = _run(hook)
    # 数据按工作日排列: 第 5、6 根落在 2024-01-08、2024-01-09
    assert [r[0] for r in rows] == [29, 28, 27, 26, 23, 22]
    assert [r[1] for r in rows] == [1, 0, -1, -2, -5, -6]


def test_positions_projected_and_filter_zero() -> None:
    """持仓只含非零期权; 同回调刚下的单计入投影持仓(含股票标的)."""

    def hook(s: Any, n: int) -> Any:
        if n == 0:
            s.buy("C1", 1)
            s.buy("C2", 1)
            s.buy(_UL, 100)
        if n == 2:
            s.sell("C1", 1)
        o = s.option
        return (
            o.positions(),
            o.positions(_UL2),
            s.get_projected_position("C1"),
            s.get_projected_position(_UL),
            o.chain(_UL, expiry=20240228),
        )

    rows = _run(hook)
    pos0, _, proj_c1, proj_ul, chain0 = rows[0]
    assert pos0 == {}
    assert proj_c1 == 1.0 and proj_ul == 100.0
    assert chain0["position"].tolist() == [0.0]
    assert chain0["projected_position"].tolist() == [1.0]
    assert rows[1][0] == {"C1": 1.0, "C2": 1.0}
    assert rows[1][1] == {}
    assert rows[4][0] == {"C2": 1.0}
    assert "C1" not in rows[4][0]


def test_option_accessor_is_lazy_and_excluded_from_state() -> None:
    """不访问 self.option 时实例上没有新增属性; 访问器对象不进存档状态."""
    strategy = Strategy()
    assert "_option_api" not in strategy.__dict__
    api = strategy.option
    assert strategy.option is api
    assert "_option_api" in strategy.__dict__
    assert "_option_api" not in strategy.__getstate__()


def test_accessor_not_created_by_get_projected_position() -> None:
    """读取投影持仓不会顺带创建期权访问器."""
    seen: Dict[str, Any] = {}

    def hook(s: Any, n: int) -> Any:
        s.get_projected_position("UL")
        seen["created"] = "_option_api" in s.__dict__
        return None

    _run(hook)
    assert seen["created"] is False


def test_paper_session_reads_options_positions_and_projection() -> None:
    """模拟盘(replay paper): 读到登记的期权合约、持仓、投影持仓与回放时间口径."""
    from akquant import AssetType, Instrument, OptionType, run_live

    ul, call, put = "510050.SH", "10000001.SHO", "10000002.SHO"
    stamps = ["2026-12-01 09:31:00", "2026-12-01 09:32:00", "2026-12-02 09:31:00"]

    def bars(symbol: str, price: float) -> List[Bar]:
        return [
            Bar(
                timestamp=int(pd.Timestamp(t, tz=_TZ).value),
                open=price,
                high=price,
                low=price,
                close=price,
                volume=1e9,
                symbol=symbol,
            )
            for t in stamps
        ]

    class _Paper(Strategy):
        def __init__(self) -> None:
            self.rows: List[Any] = []
            self.n = 0

        def on_bar(self, bar: Bar) -> None:
            if bar.symbol != ul:
                return
            if self.n == 0:
                self.buy(call, 2)
            chain = self.option.chain(ul)
            self.rows.append(
                (
                    self.option.expiries(ul),
                    _symbols(self.option.contracts(ul)),
                    self.option.positions(),
                    self.get_projected_position(call),
                    self.get_position(call),
                    chain["days_to_expiry"].tolist(),
                    chain["projected_position"].tolist(),
                    chain["option_type"].tolist(),
                    chain["last_price"].tolist(),
                    _symbols(self.option.contracts(ul, option_type="call")),
                    _symbols(self.option.contracts(ul, option_type="put")),
                )
            )
            self.n += 1

    insts = [
        Instrument(ul, AssetType.Fund),
        Instrument(
            call,
            AssetType.Option,
            multiplier=10000.0,
            option_type=OptionType.Call,
            strike_price=3.0,
            expiry_date=20261230,
            underlying_symbol=ul,
        ),
        Instrument(
            put,
            AssetType.Option,
            multiplier=10000.0,
            option_type=OptionType.Put,
            strike_price=2.9,
            expiry_date=20261230,
            underlying_symbol=ul,
        ),
    ]
    all_bars = sorted(
        bars(ul, 3.0) + bars(call, 0.1) + bars(put, 0.2), key=lambda b: b.timestamp
    )
    strategy = _Paper()
    run_live(
        strategy_cls=strategy,
        instruments=insts,
        broker="replay",
        trading_mode="paper",
        gateway_options={"bars": all_bars},
        cash=10_000_000.0,
        show_progress=False,
        duration="60s",
    )
    first, last = strategy.rows[0], strategy.rows[-1]
    assert first[0] == [20261230]
    assert first[1] == [put, call]  # 行权价 2.9 的认沽排在 3.0 的认购之前
    assert first[2] == {}
    assert first[3] == 2.0 and first[4] == 0.0  # 同回调刚下的单: 投影有、持仓无
    assert first[5] == [29, 29] and first[6] == [0.0, 2.0]
    assert last[2] == {call: 2.0}
    assert last[3] == 2.0 and last[4] == 2.0
    assert last[5] == [28, 28]  # 回放时间推进到 12-02
    assert first[7] == ["PUT", "CALL"] and None not in first[7]
    assert first[9] == [call] and first[10] == [put]
    assert pd.isna(first[8]).all()  # 还没有行情: NaN
    assert all(v > 0 for v in last[8])  # 有行情: 正数


def test_broker_live_backend_reads_options_and_projection() -> None:
    """实盘柜台后端(假柜台): 持仓、投影持仓, 以及运行中新登记的合约."""
    import math

    from akquant import AssetType, Instrument, OptionType
    from akquant.gateway.broker_execution import BrokerExecution
    from akquant.gateway.broker_models import UnifiedPosition
    from akquant.gateway.broker_state_cache import BrokerStateCache
    from akquant.gateway.order_receipt import OrderLeg, OrderReceipt
    from akquant.live._runner import _instruments_to_snapshots

    ul, call, put, late = "510050.SH", "10000001.SHO", "10000002.SHO", "10000003.SHO"

    class _Gw:
        def query_positions(self) -> List[UnifiedPosition]:
            return [
                UnifiedPosition(
                    symbol=call,
                    quantity=3.0,
                    available_quantity=3.0,
                    direction="long",
                )
            ]

        def sync_open_orders(self) -> List[Any]:
            return []

    class _Sub:
        def submit_order(self, **kwargs: Any) -> OrderReceipt:
            leg = OrderLeg("open", float(kwargs["quantity"]), "C1", "B1")
            return OrderReceipt(group_id="C1", order_ids=("B1",), legs=(leg,))

        def _get_execution_capabilities(self) -> Dict[str, bool]:
            return {"broker_live": True}

    def option(symbol: str, kind: Any, strike: float) -> Instrument:
        return Instrument(
            symbol,
            AssetType.Option,
            multiplier=10000.0,
            option_type=kind,
            strike_price=strike,
            expiry_date=20261230,
            underlying_symbol=ul,
        )

    class _Live(Strategy):
        def on_bar(self, bar: Bar) -> None:
            pass

    insts = [
        Instrument(ul, AssetType.Fund),
        option(call, OptionType.Call, 3.0),
        option(put, OptionType.Put, 2.9),
    ]
    strategy = _Live()
    strategy._set_instrument_snapshots(_instruments_to_snapshots(insts))
    gw = _Gw()
    strategy.execution = BrokerExecution(  # type: ignore[assignment]
        strategy, gw, BrokerStateCache(gw), _Sub()
    )
    assert strategy.option.expiries(ul) == [20261230]
    assert _symbols(strategy.option.contracts(ul)) == [put, call]
    assert strategy.option.positions() == {call: 3.0}
    strategy.execution.submit_order(symbol=call, side="Buy", quantity=2.0)
    assert strategy.get_position(call) == 3.0
    assert strategy.get_projected_position(call) == 5.0
    chain = strategy.option.chain(ul)
    assert chain["position"].tolist() == [0.0, 3.0]
    assert chain["projected_position"].tolist() == [0.0, 5.0]
    assert chain["option_type"].tolist() == ["PUT", "CALL"]
    assert _symbols(strategy.option.contracts(ul, option_type="call")) == [call]
    assert _symbols(strategy.option.contracts(ul, option_type="put")) == [put]
    assert all(math.isnan(v) for v in chain["last_price"])
    # 运行中新登记合约: 重新灌入快照后立即读到, 排序仍按行权价
    insts.append(option(late, OptionType.Call, 2.5))
    strategy._set_instrument_snapshots(_instruments_to_snapshots(insts))
    assert _symbols(strategy.option.contracts(ul)) == [late, put, call]


class _TouchOption(Strategy):
    """访问过 self.option 的策略, 供存档用例使用(须在模块级才能 pickle)."""

    def on_bar(self, bar: Bar) -> None:
        if bar.symbol == _UL:
            self.touched = getattr(self, "touched", 0) + 1
            self.option.chain(_UL)


def test_strategy_with_option_accessed_can_checkpoint_and_resume(tmp_path: Any) -> None:
    """访问过 self.option 的策略仍能存档与续跑, 访问器对象不进存档."""
    from akquant import run_from_checkpoint, save_checkpoint

    def frames(start: str) -> Dict[str, pd.DataFrame]:
        index = pd.date_range(start, periods=3, freq="B").tz_localize(_TZ)
        return {
            c.symbol: pd.DataFrame(
                {
                    "open": _PRICES.get(c.symbol, 0.1),
                    "high": _PRICES.get(c.symbol, 0.1),
                    "low": _PRICES.get(c.symbol, 0.1),
                    "close": _PRICES.get(c.symbol, 0.1),
                    "volume": 1e9,
                },
                index=index,
            )
            for c in _INSTRUMENTS
        }

    config = aq.BacktestConfig(
        strategy_config=aq.StrategyConfig(initial_cash=1_000_000.0),
        instruments_config=_INSTRUMENTS,
    )
    first = aq.run_backtest(
        data=frames("2024-01-02 15:00"),
        strategy=_TouchOption(),
        config=config,
        show_progress=False,
    )
    assert "_option_api" in first.strategy.__dict__
    ckpt = tmp_path / "option.pkl"
    save_checkpoint(first.engine, first.strategy, str(ckpt), config=first)  # type: ignore[arg-type]
    resumed = run_from_checkpoint(
        checkpoint_path=str(ckpt),
        data=frames("2024-01-10 15:00"),
        config=config,
        show_progress=False,
    )
    assert cast(Any, resumed.strategy).touched == 6
