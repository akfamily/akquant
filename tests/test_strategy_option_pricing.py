"""策略侧期权方法: 期权链扩列、Greeks、选合约、组合 Greeks、Delta 对冲、配置与缓存."""

import datetime as dt
import math
import pickle
from typing import Any, Callable, Dict, List, Optional, Tuple, cast

import akquant as aq
import pandas as pd
import pytest
from akquant import Bar, Strategy
from akquant.akquant import Tick
from akquant.option import baw_price, black76_greeks, black76_price, year_fraction

TZ = "Asia/Shanghai"
RATE = 0.03
SIGMA = 0.25
# 标的代码刻意排在期权代码之后: 同一时点内引擎按代码顺序派发, 标的的 bar
# 回调里看到的才是当日最新的期权行情
FUT = "zm2701"
FUT_CONTRACT = "m2701"
SPOT = "zzz000300.SH"
INDEX = "IO2612"
EXPIRY = 20240228
STRIKES = (2800.0, 2900.0, 3000.0, 3100.0, 3200.0)
INDEX_STRIKES = (3900.0, 4000.0, 4100.0)
INDEX_FORWARD = 3987.5
CHAIN_COLUMNS = [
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


def _day(offset: int = 0) -> pd.Timestamp:
    """回测中的第 offset 个交易日(连续竞价内, 同一时点)."""
    return pd.Timestamp("2024-01-02 10:00", tz=TZ) + pd.offsets.BDay(offset)


def _stamp(offset: int, option_index: Optional[int] = None) -> pd.Timestamp:
    """同一时点的行情时刻(option_index 仅为调用方统一签名保留)."""
    del option_index
    return _day(offset)


def _t(day: pd.Timestamp, expiry: int = EXPIRY) -> float:
    """该时刻到到期日 15:00 的年化期限."""
    end = dt.datetime(
        expiry // 10000, expiry // 100 % 100, expiry % 100, 15, tzinfo=day.tzinfo
    )
    return year_fraction(day.to_pydatetime(), end)


def _symbol(underlying: str, kind: str, strike: float) -> str:
    return f"{underlying}-{kind[0]}-{int(strike)}"


def _option(
    underlying: str,
    kind: str,
    strike: float,
    expiry: int = EXPIRY,
    mult: float = 10.0,
    prefix: str = FUT,
) -> aq.InstrumentConfig:
    return aq.InstrumentConfig(
        symbol=_symbol(prefix, kind, strike),
        asset_type="OPTION",
        multiplier=mult,
        option_type=cast(Any, kind),
        strike_price=strike,
        expiry_date=expiry,
        underlying_symbol=underlying,
    )


def _frames(
    instruments: List[aq.InstrumentConfig],
    price_at: Dict[str, Callable[[int], float]],
    days: int = 4,
    starts: Optional[Dict[str, int]] = None,
) -> Dict[str, pd.DataFrame]:
    """每个标的按 price_at[symbol](第几天) 生成日线; starts 指定首根 bar 的日期下标."""
    frames: Dict[str, pd.DataFrame] = {}
    starts = starts or {}
    option_index = 0
    for cfg in instruments:
        piped = price_at[cfg.symbol]
        start = starts.get(cfg.symbol, 0)
        if cfg.asset_type == "FUTURES" or cfg.symbol == SPOT:
            stamps = [_stamp(i) for i in range(start, days)]
        else:
            stamps = [_stamp(i, option_index) for i in range(start, days)]
            option_index += 1
        closes = [float(piped(i)) for i in range(start, days)]
        frames[cfg.symbol] = pd.DataFrame(
            {
                "open": closes,
                "high": closes,
                "low": closes,
                "close": closes,
                "volume": 1e9,
            },
            index=pd.DatetimeIndex(stamps),
        )
    return frames


def _config(instruments: List[aq.InstrumentConfig]) -> aq.BacktestConfig:
    return aq.BacktestConfig(
        strategy_config=aq.StrategyConfig(initial_cash=10_000_000.0),
        instruments_config=instruments,
    )


def _run(
    strategy: Strategy,
    data: Any,
    instruments: List[aq.InstrumentConfig],
    **kwargs: Any,
) -> Any:
    return aq.run_backtest(
        data=data,
        strategy=strategy,
        config=_config(instruments),
        show_progress=False,
        **kwargs,
    )


def _futures_chain(
    futures_price: Callable[[int], float] = lambda _i: 3000.0,
    days: int = 4,
    starts: Optional[Dict[str, int]] = None,
) -> Tuple[List[aq.InstrumentConfig], Dict[str, pd.DataFrame]]:
    """商品期货 + 五档行权价、认购认沽各一的期权链, 价格按 Black-76 合成."""
    instruments = [
        aq.InstrumentConfig(symbol=FUT, asset_type="FUTURES", multiplier=10.0)
    ]
    for strike in STRIKES:
        for kind in ("CALL", "PUT"):
            instruments.append(_option(FUT, kind, strike, prefix=FUT_CONTRACT))

    def price_at(symbol: str) -> Callable[[int], float]:
        if symbol == FUT:
            return futures_price
        strike = float(symbol.rsplit("-", 1)[1])
        kind = "CALL" if symbol.split("-")[1] == "C" else "PUT"
        return lambda i: float(
            black76_price(futures_price(i), strike, _t(_stamp(i)), RATE, SIGMA, kind)
        )

    price_map = {cfg.symbol: price_at(cfg.symbol) for cfg in instruments}
    return instruments, _frames(instruments, price_map, days=days, starts=starts)


def _index_chain(
    days: int = 4, spot: float = 3600.0
) -> Tuple[List[aq.InstrumentConfig], Dict[str, pd.DataFrame]]:
    """现货指数 + 同一到期的认购认沽, 价格按远期 3987.5 合成."""
    instruments = [aq.InstrumentConfig(symbol=SPOT, asset_type="STOCK")]
    for strike in INDEX_STRIKES:
        for kind in ("CALL", "PUT"):
            instruments.append(_option(SPOT, kind, strike, mult=300.0, prefix=INDEX))

    def price_at(symbol: str) -> Callable[[int], float]:
        if symbol == SPOT:
            return lambda _i: spot
        strike = float(symbol.rsplit("-", 1)[1])
        kind = "CALL" if symbol.split("-")[1] == "C" else "PUT"
        return lambda i: float(
            black76_price(INDEX_FORWARD, strike, _t(_stamp(i)), RATE, 0.2, kind)
        )

    price_map = {cfg.symbol: price_at(cfg.symbol) for cfg in instruments}
    return instruments, _frames(instruments, price_map, days=days)


class _Probe(Strategy):
    """在 trigger 的每根 bar/tick 里调用 hook(self, 第几根), 结果收进 rows."""

    trigger: str = ""
    hook: Any = None
    setup: Any = None

    def __init__(self) -> None:
        self.rows: List[Any] = []
        self.n = 0

    def on_start(self) -> None:
        self.option.rate = RATE
        if self.setup is not None:
            self.setup(self)

    def on_bar(self, bar: Bar) -> None:
        if bar.symbol != self.trigger:
            return
        self.rows.append(self.hook(self, self.n))
        self.n += 1


class _TickProbe(_Probe):
    """tick 数据驱动的 probe: 在 trigger 的每笔 tick 上调用 hook."""

    def on_tick(self, tick: Tick) -> None:
        if tick.symbol != self.trigger:
            return
        self.rows.append(self.hook(self, self.n))
        self.n += 1


def _make_probe(
    trigger: str,
    hook: Callable[[Any, int], Any],
    setup: Optional[Callable[[Any], None]] = None,
) -> _Probe:
    probe = _Probe()
    probe.trigger = trigger
    probe.hook = hook
    probe.setup = setup
    return probe


def _probe_run(
    trigger: str,
    hook: Callable[[Any, int], Any],
    data: Any,
    instruments: List[aq.InstrumentConfig],
    setup: Optional[Callable[[Any], None]] = None,
    **kwargs: Any,
) -> List[Any]:
    probe = _make_probe(trigger, hook, setup)
    _run(probe, data, instruments, **kwargs)
    return probe.rows


class _TradeProbe(Strategy):
    """在每个标的自己的第一根 bar 上按 orders 下单, 在 trigger 的 bar 上调用 hook."""

    orders: Dict[str, float] = {}
    trigger: str = ""
    hook: Any = None

    def __init__(self) -> None:
        self.rows: List[Any] = []
        self.done: set[str] = set()

    def on_start(self) -> None:
        self.option.rate = RATE

    def on_bar(self, bar: Bar) -> None:
        quantity = self.orders.get(bar.symbol)
        if quantity is not None and bar.symbol not in self.done:
            self.done.add(bar.symbol)
            self.buy(bar.symbol, quantity)
        if bar.symbol == self.trigger:
            self.rows.append(self.hook(self, len(self.rows)))


def _trade_run(
    orders: Dict[str, float],
    trigger: str,
    hook: Callable[[Any, int], Any],
    data: Any,
    instruments: List[aq.InstrumentConfig],
) -> List[Any]:
    probe = _TradeProbe()
    probe.orders = orders
    probe.trigger = trigger
    probe.hook = hook
    _run(probe, data, instruments)
    return probe.rows


# ---- 期权链 ---------------------------------------------------------------


def test_chain_columns_append_pricing_columns() -> None:
    """期权链在原有 9 列之后追加隐含波动率与四个 Greeks, 原有列不变."""
    instruments, data = _futures_chain()
    chain = _probe_run(FUT, lambda s, _n: s.option.chain(FUT), data, instruments)[-1]
    assert list(chain.columns) == CHAIN_COLUMNS


def test_commodity_chain_recovers_input_volatility() -> None:
    """商品期权取标的期货价作远期: 合成价格反推回输入波动率, Greeks 与内核一致."""
    instruments, data = _futures_chain()

    def hook(s: Any, _n: int) -> Any:
        return s.option.chain(FUT), s.option.greeks(
            _symbol(FUT_CONTRACT, "CALL", 3100.0)
        )

    chain, greeks = _probe_run(FUT, hook, data, instruments)[-1]
    assert chain["implied_vol"].tolist() == pytest.approx([SIGMA] * len(chain))
    call = chain[chain["symbol"] == _symbol(FUT_CONTRACT, "CALL", 3100.0)].iloc[0]
    assert greeks["price"] == pytest.approx(float(call["last_price"]))
    assert greeks["implied_vol"] == pytest.approx(SIGMA)
    for name in ("delta", "gamma", "vega", "theta"):
        assert greeks[name] == pytest.approx(float(call[name]))
    assert call["delta"] > 0
    put = chain[chain["symbol"] == _symbol(FUT_CONTRACT, "PUT", 3100.0)].iloc[0]
    assert put["delta"] < 0
    # theta 为自然时间流逝方向: 买方为负
    assert call["theta"] < 0


def test_greeks_returns_seven_keys() -> None:
    """Greeks 返回七项: 五个 Greeks、定价用价格与隐含波动率."""
    instruments, data = _futures_chain()
    greeks = _probe_run(
        FUT,
        lambda s, _n: s.option.greeks(_symbol(FUT_CONTRACT, "CALL", 3000.0)),
        data,
        instruments,
    )[-1]
    assert set(greeks) == {
        "delta",
        "gamma",
        "vega",
        "theta",
        "rho",
        "price",
        "implied_vol",
    }
    assert all(math.isfinite(value) for value in greeks.values())


def test_greeks_rejects_non_option_and_unknown() -> None:
    """期货合约不是期权; 未登记合约抛 KeyError."""
    instruments, data = _futures_chain()

    def hook(s: Any, _n: int) -> str:
        with pytest.raises(ValueError, match="不是期权"):
            s.option.greeks(FUT)
        with pytest.raises(KeyError):
            s.option.greeks("NOPE")
        return "ok"

    assert _probe_run(FUT, hook, data, instruments)[-1] == "ok"


# ---- 股指/ETF: 平价反推远期 ------------------------------------------------


def test_index_options_use_parity_forward() -> None:
    """指数期权的标的不在登记表: 按同一到期的认购认沽反推远期, 不用现货价."""
    instruments, data = _index_chain()

    def hook(s: Any, _n: int) -> Any:
        return s.option.chain(SPOT), s.option.select(SPOT, EXPIRY, atm=0)

    chain, atm = _probe_run(SPOT, hook, data, instruments)[-1]
    assert chain["implied_vol"].tolist() == pytest.approx([0.2] * len(chain), rel=1e-6)
    # 现货 3600 时最近的行权价是 3900; 选到 4000 说明用的是平价反推的远期
    assert atm.strike_price == 4000.0


def test_parity_forward_matches_kernel_greeks() -> None:
    """反推远期的 Greeks 与直接按该远期定价的结果一致."""
    instruments, data = _index_chain()
    greeks = _probe_run(
        SPOT,
        lambda s, _n: s.option.greeks(f"{INDEX}-C-4000"),
        data,
        instruments,
    )[-1]
    reference = black76_greeks(INDEX_FORWARD, 4000.0, _t(_stamp(3)), RATE, 0.2, "CALL")
    assert greeks["implied_vol"] == pytest.approx(0.2, rel=1e-6)
    for name in ("delta", "gamma", "vega", "theta", "rho"):
        assert greeks[name] == pytest.approx(float(reference[name]), rel=1e-6)


def _fixed_vol_pricer(
    forward: float, strike: float, kind: str, expiry: int
) -> Callable[[int], float]:
    """按固定波动率合成某个到期日的期权价格序列."""

    def price(day_index: int) -> float:
        return float(
            black76_price(
                forward, strike, _t(_stamp(day_index), expiry), RATE, 0.2, kind
            )
        )

    return price


def test_parity_forward_computed_per_expiry() -> None:
    """同一标的不同到期日各自反推远期: 远期不同也不影响各自还原的波动率."""
    expiries = {20240228: 3920.0, 20240315: 4010.0}
    instruments = [aq.InstrumentConfig(symbol=SPOT, asset_type="STOCK")]
    price_map: Dict[str, Callable[[int], float]] = {SPOT: lambda _i: 3960.0}
    for expiry, forward in expiries.items():
        for strike in INDEX_STRIKES:
            for kind in ("CALL", "PUT"):
                cfg = _option(
                    SPOT, kind, strike, expiry=expiry, mult=300.0, prefix=f"IO{expiry}"
                )
                instruments.append(cfg)
                price_map[cfg.symbol] = _fixed_vol_pricer(forward, strike, kind, expiry)
    data = _frames(instruments, price_map)

    chain = _probe_run(SPOT, lambda s, _n: s.option.chain(SPOT), data, instruments)[-1]
    assert set(chain["expiry"]) == set(expiries)
    assert chain["implied_vol"].tolist() == pytest.approx([0.2] * len(chain), rel=1e-6)


# ---- 取价方式: 中间价 -------------------------------------------------------


def _ticks(
    instruments: List[aq.InstrumentConfig], day_index: int, fut_price: float = 3000.0
) -> List[Tick]:
    """按 Black-76 价格造 tick: 买一 = 价 - 0.5, 卖一 = 价 + 0.5."""
    ticks: List[Tick] = []
    option_index = 0
    for cfg in instruments:
        if cfg.asset_type == "FUTURES":
            ticks.append(
                Tick(
                    timestamp=int(_stamp(day_index).value),
                    price=fut_price,
                    volume=1.0,
                    symbol=cfg.symbol,
                    bid_price=fut_price - 1.0,
                    ask_price=fut_price + 1.0,
                )
            )
            continue
        strike = float(cfg.symbol.rsplit("-", 1)[1])
        kind = "CALL" if cfg.symbol.split("-")[1] == "C" else "PUT"
        model = float(
            black76_price(fut_price, strike, _t(_stamp(day_index)), RATE, SIGMA, kind)
        )
        # 最新价刻意偏离盘口中点 5.0: mid 与 last 取到的价格必须可区分
        ticks.append(
            Tick(
                timestamp=int(_stamp(day_index, option_index).value),
                price=model + 5.0,
                volume=1.0,
                symbol=cfg.symbol,
                bid_price=model - 0.5,
                ask_price=model + 0.5,
            )
        )
        option_index += 1
    return ticks


def _run_ticks(
    instruments: List[aq.InstrumentConfig], ticks: List[Tick], trigger: str, hook: Any
) -> Any:
    probe = _make_probe(
        trigger, hook, setup=lambda s: setattr(s.option, "price_source", "mid")
    )
    probe.__class__ = _TickProbe
    aq.run_backtest(
        data=ticks,
        strategy=probe,
        config=_config(instruments),
        show_progress=False,
    )
    return probe.rows


def test_mid_price_source_uses_bid_ask_midpoint() -> None:
    """price_source='mid' 时用买一卖一中间价, 反推的波动率与输入一致."""
    instruments, _data = _futures_chain()
    ticks = _ticks(instruments, 3)

    def hook(s: Any, _n: int) -> Any:
        return s.option.chain(FUT), s.option.greeks(
            _symbol(FUT_CONTRACT, "CALL", 3000.0)
        )

    chain, greeks = _run_ticks(instruments, ticks, FUT, hook)[-1]
    assert chain["implied_vol"].tolist() == pytest.approx([SIGMA] * len(chain))
    assert greeks["implied_vol"] == pytest.approx(SIGMA)
    row = chain[chain["symbol"] == _symbol(FUT_CONTRACT, "CALL", 3000.0)].iloc[0]
    # 定价用的是盘口中点, 不是最新价: 最新价被刻意挪开了 5.0
    assert greeks["price"] == pytest.approx(float(row["last_price"]) - 5.0)
    assert greeks["price"] != pytest.approx(float(row["last_price"]))


def test_mid_price_missing_quotes_fail_with_reason() -> None:
    """没有盘口时 mid 算不出: 报错写明买卖一, 期权链对应列为 NaN."""
    instruments, _data = _futures_chain()
    target = _symbol(FUT_CONTRACT, "CALL", 3000.0)
    ticks = [
        Tick(
            timestamp=tick.timestamp,
            price=tick.price,
            volume=tick.volume,
            symbol=tick.symbol,
            bid_price=None if tick.symbol == target else tick.bid_price,
            ask_price=None if tick.symbol == target else tick.ask_price,
        )
        for tick in _ticks(instruments, 3)
    ]

    def hook(s: Any, _n: int) -> Any:
        chain = s.option.chain(FUT)
        with pytest.raises(ValueError) as info:
            s.option.greeks(target)
        return chain, str(info.value)

    chain, message = _run_ticks(instruments, ticks, FUT, hook)[-1]
    row = chain[chain["symbol"] == target].iloc[0]
    assert math.isnan(float(row["implied_vol"]))
    assert message.startswith(f"{target}: 中间价取不到")
    assert "买一 None" in message and "卖一 None" in message


def test_mid_price_one_sided_quote_fails() -> None:
    """只有买一没有卖一时算不出中间价, 报错带实际报价."""
    instruments, _data = _futures_chain()
    target = _symbol(FUT_CONTRACT, "CALL", 3100.0)
    ticks = []
    for tick in _ticks(instruments, 3):
        ask = None if tick.symbol == target else tick.ask_price
        ticks.append(
            Tick(
                timestamp=tick.timestamp,
                price=tick.price,
                volume=tick.volume,
                symbol=tick.symbol,
                bid_price=tick.bid_price,
                ask_price=ask,
            )
        )

    def hook(s: Any, _n: int) -> str:
        with pytest.raises(ValueError) as info:
            s.option.greeks(target)
        return str(info.value)

    message = _run_ticks(instruments, ticks, FUT, hook)[-1]
    assert message.startswith(f"{target}: 中间价取不到（买一 ")
    assert "卖一 None" in message


# ---- 算不出 Greeks 的失败原因 ----------------------------------------------


def test_stale_option_has_nan_columns_and_reason() -> None:
    """查询时还没有最新价的合约: 五列为 NaN, greeks 报错写明没有最新价."""
    instruments, data = _futures_chain()
    stale = _symbol(FUT_CONTRACT, "CALL", 2800.0)
    data[stale] = data[stale].iloc[2:]

    def hook(s: Any, n: int) -> Any:
        if n > 0:
            return None
        chain = s.option.chain(FUT)
        with pytest.raises(ValueError) as info:
            s.option.greeks(stale)
        return chain, str(info.value)

    chain, message = _probe_run(FUT, hook, data, instruments)[0]
    row = chain[chain["symbol"] == stale].iloc[0]
    assert math.isnan(float(row["last_price"]))
    for name in ("implied_vol", "delta", "gamma", "vega", "theta"):
        assert math.isnan(float(row[name]))
    assert message == f"{stale}: 没有最新价"


def test_expired_contract_reports_expired() -> None:
    """已到期的合约: 报错为已到期."""
    instruments, data = _futures_chain()
    expired = "EXP-C-3000"
    instruments = instruments + [
        aq.InstrumentConfig(
            symbol=expired,
            asset_type="OPTION",
            multiplier=10.0,
            option_type=cast(Any, "CALL"),
            strike_price=3000.0,
            expiry_date=20240102,
            underlying_symbol=FUT,
        )
    ]
    data[expired] = data[_symbol(FUT_CONTRACT, "CALL", 3000.0)].copy()

    def hook(s: Any, n: int) -> Any:
        if n == 0:
            return None
        chain = s.option.chain(FUT)
        with pytest.raises(ValueError) as info:
            s.option.greeks(expired)
        return chain, str(info.value)

    chain, message = _probe_run(FUT, hook, data, instruments)[1]
    row = chain[chain["symbol"] == expired].iloc[0]
    assert math.isnan(float(row["delta"]))
    assert message == f"{expired}: 已到期"


def test_price_below_intrinsic_reports_reason() -> None:
    """价格不高于内在价值: 报错带价格与内在价值."""
    instruments, data = _futures_chain()
    symbol = _symbol(FUT_CONTRACT, "CALL", 2900.0)
    intrinsic = math.exp(-RATE * _t(_stamp(3))) * (3000.0 - 2900.0)
    data[symbol] = data[symbol].copy()
    data[symbol]["open"] = data[symbol]["high"] = intrinsic * 0.5
    data[symbol]["low"] = data[symbol]["close"] = intrinsic * 0.5

    def hook(s: Any, _n: int) -> str:
        with pytest.raises(ValueError) as info:
            s.option.greeks(symbol)
        return str(info.value)

    message = _probe_run(FUT, hook, data, instruments)[-1]
    assert message.startswith(f"{symbol}: 价格 ")
    assert "不高于内在价值" in message


def test_baw_failure_reports_american_intrinsic() -> None:
    """BAW 无解时按美式内在价值(不贴现)判定, 不输出负的时间价值."""
    instruments, data = _futures_chain()
    symbol = _symbol(FUT_CONTRACT, "CALL", 2900.0)
    data[symbol] = data[symbol].copy()
    data[symbol].loc[:, ["open", "high", "low", "close"]] = 90.0

    def hook(s: Any, _n: int) -> str:
        s.option.model = "baw"
        with pytest.raises(ValueError) as info:
            s.option.greeks(symbol)
        return str(info.value)

    message = _probe_run(FUT, hook, data, instruments)[-1]
    assert "不高于美式内在价值 100.0" in message


def test_multiple_failures_list_first_five() -> None:
    """多个合约算不出: 列出前 5 个, 其余汇总为个数."""
    instruments = [
        aq.InstrumentConfig(symbol="IO2", asset_type="FUTURES", multiplier=10.0)
    ]
    data = {
        "IO2": pd.DataFrame(
            {
                "open": 3000.0,
                "high": 3000.0,
                "low": 3000.0,
                "close": 3000.0,
                "volume": 1e9,
            },
            index=pd.DatetimeIndex([_stamp(0)]),
        )
    }
    for position, strike in enumerate((2800.0, 2850.0, 2900.0, 2950.0, 3050.0, 3100.0)):
        cfg = _option("IO2", "CALL", strike, prefix="IO2")
        instruments.append(cfg)
        data[cfg.symbol] = pd.DataFrame(
            {
                "open": 1.0,
                "high": 1.0,
                "low": 1.0,
                "close": 1.0,
                "volume": 1e9,
            },
            index=pd.DatetimeIndex([_stamp(2, position)]),
        )

    def hook(s: Any, _n: int) -> str:
        with pytest.raises(ValueError) as info:
            s.option.select("IO2", EXPIRY, delta=0.3)
        return str(info.value)

    message = _probe_run("IO2", hook, data, instruments)[-1]
    assert message.count("没有最新价") == 5
    assert "及其他 1 个" in message


# ---- select --------------------------------------------------------------


def test_select_requires_exactly_one_of_delta_and_atm() -> None:
    """Delta 与 atm 必须且只能给一个."""
    instruments, data = _futures_chain()

    def hook(s: Any, _n: int) -> Any:
        with pytest.raises(ValueError, match="只能给一个"):
            s.option.select(FUT, EXPIRY)
        with pytest.raises(ValueError, match="只能给一个"):
            s.option.select(FUT, EXPIRY, delta=0.3, atm=0)
        return "ok"

    assert _probe_run(FUT, hook, data, instruments)[-1] == "ok"


def test_select_by_delta_and_atm_offset() -> None:
    """按 delta 选最接近的合约; atm=0 选平值, atm=±1 选高/低一档."""
    instruments, data = _futures_chain()

    def hook(s: Any, _n: int) -> Any:
        return (
            s.option.select(FUT, EXPIRY, delta=0.3),
            s.option.select(FUT, EXPIRY, atm=0),
            s.option.select(FUT, EXPIRY, atm=1),
            s.option.select(FUT, EXPIRY, atm=-1),
        )

    by_delta, atm0, atm_up, atm_down = _probe_run(FUT, hook, data, instruments)[-1]
    # 合成的五档 delta 里, 虚值一档认购(3200)的 delta 最接近 0.3
    assert by_delta.symbol == _symbol(FUT_CONTRACT, "CALL", 3200.0)
    assert atm0.strike_price == 3000.0
    assert atm_up.strike_price == 3100.0
    assert atm_down.strike_price == 2900.0


def test_select_filters_option_type() -> None:
    """option_type 限定候选: 平值档可分别取认购或认沽, 按 delta 选也只在该类型里挑."""
    instruments, data = _futures_chain()

    def hook(s: Any, _n: int) -> Any:
        return (
            s.option.select(FUT, EXPIRY, atm=0, option_type="put"),
            s.option.select(FUT, EXPIRY, atm=0, option_type="CALL"),
            s.option.select(FUT, EXPIRY, delta=0.3, option_type="PUT"),
        )

    put_atm, call_atm, put_delta = _probe_run(FUT, hook, data, instruments)[-1]
    assert put_atm.symbol == _symbol(FUT_CONTRACT, "PUT", 3000.0)
    assert call_atm.symbol == _symbol(FUT_CONTRACT, "CALL", 3000.0)
    assert put_delta.option_type == "PUT"


def test_select_out_of_range_and_empty() -> None:
    """档位超出范围、没有期权时报错."""
    instruments, data = _futures_chain()

    def hook(s: Any, _n: int) -> Any:
        with pytest.raises(ValueError, match="没有 \\+9 档"):
            s.option.select(FUT, EXPIRY, atm=9)
        with pytest.raises(ValueError, match="没有已登记"):
            s.option.select("NOPE", EXPIRY, atm=0)
        return "ok"

    assert _probe_run(FUT, hook, data, instruments)[-1] == "ok"


# ---- portfolio_greeks 与 hedge_delta -------------------------------------


def test_portfolio_greeks_includes_futures_delta() -> None:
    """组合 Delta 含期货持仓; 市值只汇总期权持仓."""
    instruments, data = _futures_chain()
    call = _symbol(FUT_CONTRACT, "CALL", 3000.0)
    put = _symbol(FUT_CONTRACT, "PUT", 3000.0)

    def hook(s: Any, _n: int) -> Any:
        greeks = s.option.portfolio_greeks()
        detail = (
            s.option.greeks(call),
            s.option.greeks(put),
            s.get_position(call),
            s.get_position(put),
            s.get_position(FUT),
        )
        return greeks, detail

    greeks, detail = _trade_run(
        {call: 3, put: 1, FUT: 2}, FUT, hook, data, instruments
    )[-1]
    call_g, put_g, call_pos, put_pos, fut_pos = detail
    assert set(greeks) == {"delta", "gamma", "vega", "theta", "net_position_value"}
    assert (call_pos, put_pos, fut_pos) == (3.0, 1.0, 2.0)
    expected_delta = (
        fut_pos * 10.0
        + call_pos * 10.0 * call_g["delta"]
        + put_pos * 10.0 * put_g["delta"]
    )
    assert greeks["delta"] == pytest.approx(expected_delta)
    assert greeks["gamma"] == pytest.approx(
        10.0 * (3 * call_g["gamma"] + put_g["gamma"])
    )
    assert greeks["vega"] == pytest.approx(10.0 * (3 * call_g["vega"] + put_g["vega"]))
    assert greeks["theta"] == pytest.approx(
        10.0 * (3 * call_g["theta"] + put_g["theta"])
    )
    assert greeks["net_position_value"] == pytest.approx(
        10.0 * (3 * call_g["price"] + put_g["price"])
    )


def test_portfolio_greeks_scoped_to_underlying() -> None:
    """给了 underlying 时只汇总该标的的期权与期货持仓."""
    futures_instruments, futures_data = _futures_chain()
    index_instruments, index_data = _index_chain()
    instruments = futures_instruments + index_instruments
    data = dict(futures_data)
    data.update(index_data)
    call = _symbol(FUT_CONTRACT, "CALL", 3000.0)

    def hook(s: Any, _n: int) -> Any:
        return s.option.portfolio_greeks(FUT)["delta"], s.option.portfolio_greeks(SPOT)[
            "delta"
        ]

    fut_delta, spot_delta = _trade_run({call: 1}, FUT, hook, data, instruments)[-1]
    assert fut_delta != 0
    assert spot_delta == 0


def test_portfolio_greeks_reports_option_failure() -> None:
    """任一持仓期权算不出时报错, 报错列出合约与原因."""
    instruments, data = _futures_chain()
    stale = _symbol(FUT_CONTRACT, "CALL", 2800.0)
    data[stale] = data[stale].copy()
    data[stale].loc[data[stale].index[2] :, ["open", "high", "low", "close"]] = 0.0

    def hook(s: Any, n: int) -> Any:
        if n < 2:
            return None
        with pytest.raises(ValueError) as info:
            s.option.portfolio_greeks()
        return str(info.value)

    message = _trade_run({stale: 1}, FUT, hook, data, instruments)[-1]
    assert message.startswith("以下期权无法计算 Greeks: ")
    assert f"{stale}: 没有最新价" in message


def test_hedge_delta_matches_expected_lots() -> None:
    """对冲数量 = -(组合 Delta) / 合约乘数, 再按最小手数取整; 负数为卖出."""
    instruments, data = _futures_chain()
    call = _symbol(FUT_CONTRACT, "CALL", 3000.0)

    def hook(s: Any, _n: int) -> Any:
        greeks = s.option.portfolio_greeks()
        return s.option.hedge_delta(call), greeks["delta"]

    lots, delta = _trade_run({call: 5}, FUT, hook, data, instruments)[-1]
    assert isinstance(lots, int)
    assert lots == round(-delta / 10.0)
    assert lots < 0  # 多头 Delta 需要卖出对冲


def test_hedge_delta_target_and_existing_futures() -> None:
    """target_delta 计入目标; 已有期货持仓计入当前 Delta."""
    instruments, data = _futures_chain()
    call = _symbol(FUT_CONTRACT, "CALL", 3000.0)

    def hook(s: Any, _n: int) -> Any:
        delta = s.option.portfolio_greeks()["delta"]
        return s.option.hedge_delta(call, target_delta=20.0), delta

    lots, delta = _trade_run({call: 5, FUT: 2}, FUT, hook, data, instruments)[-1]
    assert lots == round((20.0 - delta) / 10.0)
    assert (lots > 0) == (20.0 > delta)


def test_hedge_delta_rounds_to_lot_size() -> None:
    """对冲数量按对冲标的的 lot_size 取整."""
    instruments, data = _futures_chain()
    for cfg in instruments:
        if cfg.symbol == FUT:
            cfg.lot_size = 5
    call = _symbol(FUT_CONTRACT, "CALL", 3000.0)

    def hook(s: Any, _n: int) -> Any:
        delta = s.option.portfolio_greeks()["delta"]
        return s.option.hedge_delta(call), delta

    lots, delta = _trade_run({call: 5}, FUT, hook, data, instruments)[-1]
    assert lots == round(-delta / 10.0 / 5.0) * 5
    assert lots % 5 == 0


def test_hedge_delta_reaches_neutral_after_trading() -> None:
    """按返回数量下单后, 组合 Delta 回到中性附近."""
    instruments, data = _futures_chain()
    call = _symbol(FUT_CONTRACT, "CALL", 3000.0)
    state: Dict[str, Any] = {}

    def hook(s: Any, n: int) -> Any:
        if n == 1:
            state["before"] = s.option.portfolio_greeks()["delta"]
            state["lots"] = s.option.hedge_delta(call)
            if state["lots"]:
                s.short(FUT, -state["lots"])
            return None
        return s.option.portfolio_greeks()["delta"]

    rows = _trade_run({call: 5}, FUT, hook, data, instruments)
    after = rows[-1]
    assert state["lots"] < 0
    assert abs(after) < abs(state["before"])
    assert abs(after) <= 10.0


def test_hedge_delta_requires_registered_hedge_and_option() -> None:
    """对冲标的未登记抛 KeyError; 传入非期权抛 ValueError."""
    instruments, data = _futures_chain()

    def hook(s: Any, _n: int) -> str:
        with pytest.raises(KeyError):
            s.option.hedge_delta(
                _symbol(FUT_CONTRACT, "CALL", 3000.0), hedge_symbol="NOPE"
            )
        with pytest.raises(ValueError, match="不是带标的的期权"):
            s.option.hedge_delta(FUT)
        return "ok"

    assert _probe_run(FUT, hook, data, instruments)[-1] == "ok"


def _etf_chain(
    days: int = 3,
) -> Tuple[List[aq.InstrumentConfig], Dict[str, pd.DataFrame]]:
    """ETF 现货与期权 + 股指期货: 期权标的与对冲标的报价单位差三个数量级."""
    etf = "510050.SH"
    hedge = "IF2406"
    instruments = [
        aq.InstrumentConfig(symbol=etf, asset_type="STOCK"),
        aq.InstrumentConfig(symbol=hedge, asset_type="FUTURES", multiplier=300.0),
    ]
    for kind in ("CALL", "PUT"):
        instruments.append(
            aq.InstrumentConfig(
                symbol=f"10004321-{kind[0]}-2500",
                asset_type="OPTION",
                multiplier=10000.0,
                option_type=cast(Any, kind),
                strike_price=2.5,
                expiry_date=EXPIRY,
                underlying_symbol=etf,
            )
        )

    def price_at(symbol: str) -> Callable[[int], float]:
        if symbol == etf:
            return lambda _i: 2.5
        if symbol == hedge:
            return lambda _i: 3900.0
        kind = "CALL" if symbol.split("-")[1] == "C" else "PUT"
        return lambda i: float(
            black76_price(2.5, 2.5, _t(_stamp(i)), RATE, SIGMA, kind)
        )

    price_map = {cfg.symbol: price_at(cfg.symbol) for cfg in instruments}
    return instruments, _frames(instruments, price_map, days=days)


def test_hedge_delta_cross_underlying_needs_ratio() -> None:
    """ETF 期权用股指期货对冲: 缺 hedge_ratio 报错, 给了按比例换算后再取整."""
    instruments, data = _etf_chain()
    call = "10004321-C-2500"
    ratio = 2.5 / 3900.0

    def hook(s: Any, _n: int) -> Any:
        greeks = s.option.greeks(call)
        with pytest.raises(ValueError) as info:
            s.option.hedge_delta(call, hedge_symbol="IF2406")
        lots = s.option.hedge_delta(call, hedge_symbol="IF2406", hedge_ratio=ratio)
        naive = round(-2 * 10000.0 * greeks["delta"] / 300.0)
        return str(info.value), lots, greeks["delta"], naive

    message, lots, delta, naive = _trade_run(
        {call: 2}, "IF2406", hook, data, instruments
    )[-1]
    assert "510050.SH" in message and "IF2406" in message
    assert "hedge_ratio" in message
    assert "0.00064" in message
    # 独立手算: 期权 Delta(标的报价单位) × hedge_ratio 换算到对冲标的报价单位
    expected = round(-2 * 10000.0 * delta / (300.0 * ratio))
    assert lots == expected
    # 不换算直接相除会差几个数量级
    assert lots != naive


# ---- 失败不进缓存 -----------------------------------------------------------


def test_failed_batch_not_cached_same_timestamp() -> None:
    """同一时点先到标的、后到期权: 第一次算不出不进缓存, 第二次数值正常."""
    underlying = "am2701"
    instruments = [
        aq.InstrumentConfig(symbol=underlying, asset_type="FUTURES", multiplier=10.0)
    ]
    for strike in STRIKES:
        for kind in ("CALL", "PUT"):
            instruments.append(_option(underlying, kind, strike, prefix=underlying))

    def price_at(symbol: str) -> Callable[[int], float]:
        if symbol == underlying:
            return lambda _i: 3000.0
        strike = float(symbol.rsplit("-", 1)[1])
        kind = "CALL" if symbol.split("-")[1] == "C" else "PUT"
        return lambda i: float(
            black76_price(3000.0, strike, _t(_stamp(i)), RATE, SIGMA, kind)
        )

    data = _frames(
        instruments, {cfg.symbol: price_at(cfg.symbol) for cfg in instruments}, days=2
    )
    last = f"{underlying}-P-{int(STRIKES[-1])}"

    class _SameStamp(Strategy):
        def __init__(self) -> None:
            self.rows: List[List[float]] = []

        def on_start(self) -> None:
            self.option.rate = RATE

        def on_bar(self, bar: Bar) -> None:
            if bar.symbol not in (underlying, last):
                return
            chain = self.option.chain(underlying)
            self.rows.append([float(value) for value in chain["implied_vol"]])

    probe = _SameStamp()
    _run(probe, data, instruments)
    first, second = probe.rows[0], probe.rows[1]
    assert all(math.isnan(value) for value in first)
    assert second == pytest.approx([SIGMA] * len(second))


# ---- 投影持仓 ---------------------------------------------------------------


def test_hedge_delta_uses_projected_positions() -> None:
    """同一回调里连续两次对冲: 第一次的单计入投影持仓, 第二次返回 0."""
    instruments, data = _futures_chain()
    call = _symbol(FUT_CONTRACT, "CALL", 3000.0)

    def hook(s: Any, n: int) -> Any:
        if n != 1:
            return None
        first = s.option.hedge_delta(call)
        if first > 0:
            s.buy(FUT, first)
        elif first < 0:
            s.short(FUT, -first)
        return first, s.option.hedge_delta(call)

    rows = [row for row in _trade_run({call: 5}, FUT, hook, data, instruments) if row]
    first, second = rows[-1]
    assert first != 0
    assert second == 0


# ---- 配置与缓存 -----------------------------------------------------------


def test_config_defaults_and_validation() -> None:
    """默认配置: rate=0.03, price_source=last, model=black76, refresh_interval=1."""
    api = Strategy().option
    assert (api.rate, api.price_source, api.model, api.refresh_interval) == (
        0.03,
        "last",
        "black76",
        1.0,
    )
    with pytest.raises(ValueError, match="price_source"):
        api.price_source = "close"
    with pytest.raises(ValueError, match="model"):
        api.model = "heston"
    with pytest.raises(ValueError, match="refresh_interval"):
        api.refresh_interval = -1.0
    with pytest.raises(ValueError, match="rate"):
        api.rate = float("nan")
    with pytest.raises(ValueError, match="rate"):
        api.rate = float("inf")
    api.rate = 0.05
    api.price_source = "MID"
    api.model = "BAW"
    api.refresh_interval = 0
    assert (api.rate, api.price_source, api.model, api.refresh_interval) == (
        0.05,
        "mid",
        "baw",
        0,
    )


def test_switching_config_invalidates_cache() -> None:
    """切换配置后缓存失效: 改利率后重新计算, 结果随新的利率变化."""
    instruments, data = _futures_chain()
    symbol = _symbol(FUT_CONTRACT, "CALL", 3000.0)

    def hook(s: Any, _n: int) -> Any:
        first = s.option.greeks(symbol)["implied_vol"]
        s.option.rate = 0.10
        second = s.option.greeks(symbol)["implied_vol"]
        return first, second

    first, second = _probe_run(FUT, hook, data, instruments)[0]
    assert first == pytest.approx(SIGMA, rel=1e-6)
    assert second != pytest.approx(first, rel=1e-6)


def _count_implied_vol(monkeypatch: Any) -> List[int]:
    """统计定价内核被调用的次数与每次的合约数."""
    from akquant.strategy import _option_valuation as module

    calls: List[int] = []
    original = module._implied_vol

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        calls.append(len(args[0]))
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "_implied_vol", wrapper)
    return calls


def test_refresh_interval_reuses_batch_within_interval(monkeypatch: Any) -> None:
    """批量算出全部已登记标的, 间隔内复用; 时间推进超过间隔后重新计算."""
    futures_instruments, futures_data = _futures_chain()
    index_instruments, index_data = _index_chain()
    instruments = futures_instruments + index_instruments
    data = dict(futures_data)
    data.update(index_data)
    calls = _count_implied_vol(monkeypatch)

    def hook(s: Any, _n: int) -> Any:
        s.option.chain(FUT)  # 第一次: 整批算两个标的
        s.option.greeks(_symbol(FUT_CONTRACT, "CALL", 3000.0))
        s.option.select(SPOT, EXPIRY, atm=0)
        return len(calls)

    counts = _probe_run(
        FUT,
        hook,
        data,
        instruments,
        setup=lambda s: setattr(s.option, "refresh_interval", 60.0),
    )
    # 一个标的、一个到期日各调用一次内核: 两个标的共 2 次
    assert counts[0] == 2
    # 下一根 bar 的行情时间推进一天, 超过间隔 -> 再算一次整批
    assert counts[1] == 4


def test_cache_key_includes_rate() -> None:
    """缓存按利率区分: 绕过设置器直接改利率, 下一次调用也会重算."""
    instruments, data = _futures_chain()
    symbol = _symbol(FUT_CONTRACT, "CALL", 3000.0)

    def hook(s: Any, _n: int) -> Any:
        first = s.option.greeks(symbol)["implied_vol"]
        s.option._rate = 0.10  # 直接写私有字段, 不经过失效缓存的设置器
        second = s.option.greeks(symbol)["implied_vol"]
        return first, second

    first, second = _probe_run(FUT, hook, data, instruments)[0]
    assert first == pytest.approx(SIGMA, rel=1e-6)
    assert second != pytest.approx(first, rel=1e-6)


def test_refresh_interval_zero_computes_only_needed(monkeypatch: Any) -> None:
    """refresh_interval=0 时每次按当前报价只算所需标的, 不复用."""
    futures_instruments, futures_data = _futures_chain()
    index_instruments, index_data = _index_chain()
    instruments = futures_instruments + index_instruments
    data = dict(futures_data)
    data.update(index_data)
    calls = _count_implied_vol(monkeypatch)

    def hook(s: Any, _n: int) -> Any:
        s.option.refresh_interval = 0
        start = len(calls)
        s.option.chain(FUT)
        s.option.chain(SPOT)
        return list(calls[start:])

    counts = _probe_run(FUT, hook, data, instruments)[-1]
    assert counts == [10, 6]


def test_model_baw_round_trip() -> None:
    """model='baw' 时按美式价格反推波动率, Greeks 与欧式结果接近."""
    instruments = [
        aq.InstrumentConfig(symbol=FUT, asset_type="FUTURES", multiplier=10.0)
    ]
    for strike in (2900.0, 3000.0, 3100.0):
        for kind in ("CALL", "PUT"):
            instruments.append(_option(FUT, kind, strike, prefix=FUT_CONTRACT))

    def price_at(symbol: str) -> Callable[[int], float]:
        if symbol == FUT:
            return lambda _i: 3000.0
        strike = float(symbol.rsplit("-", 1)[1])
        kind = "CALL" if symbol.split("-")[1] == "C" else "PUT"
        return lambda i: float(
            baw_price(3000.0, strike, _t(_stamp(i)), RATE, 0.22, kind)
        )

    data = _frames(
        instruments, {cfg.symbol: price_at(cfg.symbol) for cfg in instruments}, days=2
    )

    def hook(s: Any, _n: int) -> Any:
        s.option.model = "baw"
        return s.option.greeks(_symbol(FUT_CONTRACT, "CALL", 3000.0))

    greeks = _probe_run(FUT, hook, data, instruments)[-1]
    assert greeks["implied_vol"] == pytest.approx(0.22, rel=1e-6)
    assert all(
        math.isfinite(greeks[name])
        for name in ("delta", "gamma", "vega", "theta", "rho")
    )
    assert 0.4 < greeks["delta"] < 0.7


# ---- 惰性写 _last_quotes --------------------------------------------------


def test_last_quotes_store_is_lazy() -> None:
    """不访问期权入口的策略没有盘口存储; 访问后才创建."""
    strategy = Strategy()
    assert "_last_quotes_store" not in strategy.__dict__
    strategy.option.chain("X")
    assert "_last_quotes_store" in strategy.__dict__


def test_last_quotes_not_written_without_option_access() -> None:
    """没访问过期权的策略收到 tick: 盘口缓存不维护."""
    ns = int(pd.Timestamp("2024-01-02 09:30", tz=TZ).value)
    seen: Dict[str, Any] = {}

    class _Plain(Strategy):
        def on_tick(self, tick: Tick) -> None:
            seen["store"] = "_last_quotes_store" in self.__dict__

    aq.run_backtest(
        data=[Tick(ns, 10.0, 1.0, "X", bid_price=9.9, ask_price=10.1)],
        strategy=_Plain(),
        symbols=["X"],
        initial_cash=100_000.0,
        show_progress=False,
    )
    assert seen["store"] is False


def test_last_quotes_tracked_once_option_accessed() -> None:
    """访问过期权的策略收到 tick 后, 盘口缓存随 tick 更新."""
    ns = int(pd.Timestamp("2024-01-02 09:30", tz=TZ).value)

    class _Quoted(Strategy):
        def __init__(self) -> None:
            self.quotes: List[Any] = []

        def on_start(self) -> None:
            self.option.rate = RATE

        def on_tick(self, tick: Tick) -> None:
            self.quotes.append(self._last_quotes.get(tick.symbol))

    strategy = _Quoted()
    aq.run_backtest(
        data=[
            Tick(ns, 10.0, 1.0, "X", bid_price=9.9, ask_price=10.1),
            Tick(ns + 60_000_000_000, 10.0, 1.0, "X", bid_price=9.8),
        ],
        strategy=strategy,
        symbols=["X"],
        initial_cash=100_000.0,
        show_progress=False,
    )
    assert strategy.quotes[0] == pytest.approx((9.9, 10.1))
    assert strategy.quotes[1][0] == pytest.approx(9.8)
    assert strategy.quotes[1][1] is None


def test_last_quotes_seeded_from_current_tick_on_first_read() -> None:
    """在 tick 回调里第一次读 _last_quotes: 以当前 tick 的报价为起点."""
    ns = int(pd.Timestamp("2024-01-02 09:30", tz=TZ).value)

    class _Reader(Strategy):
        def __init__(self) -> None:
            self.first: Any = None

        def on_tick(self, tick: Tick) -> None:
            if self.first is None:
                self.first = self._last_quotes[tick.symbol]

    strategy = _Reader()
    aq.run_backtest(
        data=[Tick(ns, 10.0, 1.0, "X", bid_price=9.5, ask_price=10.5)],
        strategy=strategy,
        symbols=["X"],
        initial_cash=100_000.0,
        show_progress=False,
    )
    assert strategy.first == (9.5, 10.5)


def test_simulated_ticks_do_not_write_quotes() -> None:
    """模拟 tick 不含盘口: 不往盘口缓存里写 (None, None)."""
    bar_time = int(pd.Timestamp("2024-01-02 15:00", tz=TZ).value)
    seen: Dict[str, Any] = {}

    class _Mixed(Strategy):
        def on_start(self) -> None:
            self.option.rate = RATE

        def on_tick(self, tick: Tick) -> None:
            seen["tick_quotes"] = dict(self._last_quotes)

        def on_bar(self, bar: Bar) -> None:
            seen["bar_quotes"] = dict(self._last_quotes)

    aq.run_backtest(
        data=[Bar(bar_time, 10.0, 10.5, 9.5, 10.0, 1000.0, "X")],
        strategy=_Mixed(),
        symbols=["X"],
        initial_cash=100_000.0,
        show_progress=False,
        simulate_ticks=True,
        freq="1d",
    )
    assert seen["tick_quotes"] == {}
    assert seen["bar_quotes"] == {}


def test_simulated_tick_does_not_seed_quotes() -> None:
    """模拟 tick 不含盘口: 首次读取也不补种 (None, None)."""
    bar_time = int(pd.Timestamp("2024-01-02 15:00", tz=TZ).value)
    seen: Dict[str, Any] = {}

    class _Reader(Strategy):
        def on_tick(self, tick: Tick) -> None:
            if "quotes" not in seen:
                seen["quotes"] = dict(self._last_quotes)

    aq.run_backtest(
        data=[Bar(bar_time, 10.0, 10.5, 9.5, 10.0, 1000.0, "X")],
        strategy=_Reader(),
        symbols=["X"],
        initial_cash=100_000.0,
        show_progress=False,
        simulate_ticks=True,
        freq="1d",
    )
    assert seen["quotes"] == {}


def test_quote_store_and_option_api_not_pickled() -> None:
    """存档不带期权访问器与盘口缓存, 恢复后按默认配置重新创建."""
    strategy = Strategy()
    strategy.option.rate = 0.05
    strategy._last_quotes["X"] = (9.9, 10.1)
    restored = pickle.loads(pickle.dumps(strategy))
    assert "_option_api" not in restored.__dict__
    assert "_last_quotes_store" not in restored.__dict__
    assert restored.option.rate == pytest.approx(0.03)


# ---- 实盘路径: replay + paper ----------------------------------------------


def _bar_list(data: Dict[str, pd.DataFrame]) -> List[Bar]:
    """把日线表展开成行情列表, 按时间与代码排序."""
    bars: List[Bar] = []
    for symbol, frame in data.items():
        for stamp, row in frame.iterrows():
            bars.append(
                Bar(
                    int(pd.Timestamp(cast(Any, stamp)).value),
                    float(row["open"]),
                    float(row["high"]),
                    float(row["low"]),
                    float(row["close"]),
                    float(row["volume"]),
                    symbol,
                )
            )
    bars.sort(key=lambda bar: (bar.timestamp, bar.symbol))
    return bars


def _live_instruments(instruments: List[aq.InstrumentConfig]) -> List[Any]:
    """把回测用的合约配置换成实盘入口要的 Instrument."""
    found: List[Any] = []
    for cfg in instruments:
        if cfg.asset_type == "FUTURES":
            found.append(
                aq.Instrument(
                    symbol=cfg.symbol,
                    asset_type=aq.AssetType.Futures,
                    multiplier=10.0,
                    tick_size=0.2,
                    lot_size=1,
                    margin_ratio=0.1,
                )
            )
            continue
        kind = aq.OptionType.Call if cfg.option_type == "CALL" else aq.OptionType.Put
        found.append(
            aq.Instrument(
                symbol=cfg.symbol,
                asset_type=aq.AssetType.Option,
                multiplier=10.0,
                tick_size=0.1,
                lot_size=1,
                option_type=kind,
                strike_price=cfg.strike_price,
                expiry_date=cast(Any, cfg.expiry_date),
                underlying_symbol=cfg.underlying_symbol,
            )
        )
    return found


def test_option_methods_in_replay_paper_session() -> None:
    """Replay + paper 实盘路径: chain、greeks、hedge_delta 与回测同口径."""
    instruments, data = _futures_chain(days=2)
    call = _symbol(FUT_CONTRACT, "CALL", 3000.0)

    class _Live(Strategy):
        def __init__(self) -> None:
            self.rows: List[Any] = []

        def on_start(self) -> None:
            self.option.rate = RATE

        def on_bar(self, bar: Bar) -> None:
            if bar.symbol != FUT:
                return
            chain = self.option.chain(FUT)
            greeks = self.option.greeks(call)
            lots = self.option.hedge_delta(call)
            self.rows.append((chain["implied_vol"].tolist(), greeks, lots))

    probe = _Live()
    aq.run_live(
        strategy_cls=probe,
        instruments=_live_instruments(instruments),
        broker="replay",
        trading_mode="paper",
        gateway_options={"bars": _bar_list(data), "freq": "1d"},
        cash=1_000_000.0,
        show_progress=False,
        duration="60s",
    )
    assert probe.rows
    ivs, greeks, lots = probe.rows[-1]
    assert ivs == pytest.approx([SIGMA] * len(ivs))
    assert greeks["implied_vol"] == pytest.approx(SIGMA)
    assert "delta" in greeks
    assert isinstance(lots, int)
    assert lots == 0
