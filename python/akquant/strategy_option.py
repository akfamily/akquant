"""策略上的期权对象 ``self.option``.

读取合约与持仓, 并对已登记的期权合约计算隐含波动率、Greeks、选合约与 Delta 对冲。
访问器只持有策略的引用: 合约来自 ``Strategy.get_instruments()``, 持仓来自策略当前
的执行后端, 回测、模拟盘与实盘柜台三种运行方式口径一致; 定价只用策略侧按行情维护
的最新价与买一卖一价缓存。

定价一律以远期价格为输入: 标的在登记表里且资产类型为 ``"FUTURES"`` 时视为商品
期权, 取标的期货最新价; 其余(股指、ETF)按同一到期的认购、认沽报价用平价关系反推
(:func:`akquant.option.implied_forward`), 每个到期日单独反推。
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Set,
    Tuple,
    cast,
)

import numpy as np
import pandas as pd

from .option import (
    baw_price as _baw_price,
)
from .option import (
    black76_greeks as _black76_greeks,
)
from .option import (
    black76_price as _black76_price,
)
from .option import (
    implied_forward as _implied_forward,
)
from .option import (
    implied_vol as _implied_vol,
)
from .option import (
    year_fraction as _year_fraction,
)

if TYPE_CHECKING:
    from .strategy import InstrumentSnapshot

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

_FAR_FUTURE = 99991231
#: 默认无风险利率
_DEFAULT_RATE = 0.03
_PRICE_SOURCES = ("last", "mid")
_MODELS = ("black76", "baw")
#: 与定价内核的求解区间、价格容差保持一致(:mod:`akquant.option.pricing`)
_SIGMA_LOW = 1e-6
_SIGMA_HIGH = 5.0
_PRICE_TOL = 1e-8
_GREEK_NAMES = ("delta", "gamma", "vega", "theta", "rho")


def _normalize_option_type(option_type: Optional[str]) -> Optional[str]:
    """把 ``option_type`` 归一为 ``CALL`` / ``PUT``; None 原样返回, 其余报错."""
    if option_type is None:
        return None
    text = str(option_type).strip().upper()
    if text not in ("CALL", "PUT"):
        raise ValueError(f"option_type must be 'CALL' or 'PUT', got {option_type!r}")
    return text


def _expiry_to_date(expiry: int) -> dt.date:
    """把整数 YYYYMMDD 转成日期."""
    value = int(expiry)
    try:
        return dt.date(value // 10000, value // 100 % 100, value % 100)
    except ValueError as exc:
        raise ValueError(f"invalid expiry_date: {expiry!r}") from exc


def _sort_key(snapshot: Any) -> Any:
    """到期日、行权价、认购在前."""
    expiry = snapshot.expiry_date if snapshot.expiry_date is not None else _FAR_FUTURE
    strike = snapshot.strike_price if snapshot.strike_price is not None else 0.0
    return (expiry, strike, 0 if snapshot.option_type == "CALL" else 1)


def _num(value: float) -> str:
    """报错文案里的数值: 保留 6 位小数, 去掉浮点噪声."""
    return str(round(float(value), 6))


def _raw(value: Any) -> str:
    """报错文案里的报价: 没有报价的一侧显示 None."""
    if value is None:
        return "None"
    return _num(float(value))


def _time_to_expiry(expiry: int, now: pd.Timestamp) -> float:
    """当前时刻到到期日 15:00 的年化期限.

    到期时刻的时区取 ``now`` 的时区; ``now`` 为 naive 时按 UTC 处理, 与
    :func:`akquant.option.year_fraction` 的 naive/aware 不混用约定一致。
    """
    day = _expiry_to_date(expiry)
    if now.tzinfo is None:
        now_dt = now.to_pydatetime().replace(tzinfo=dt.timezone.utc)
        tz: Any = dt.timezone.utc
    else:
        now_dt = now.to_pydatetime()
        tz = now.tzinfo
    end = dt.datetime(day.year, day.month, day.day, 15, 0, tzinfo=tz)
    return _year_fraction(now_dt, end)


def _aggregate(reasons: List[str]) -> str:
    """多个合约的报错: 列出前 5 个, 其余汇总为个数."""
    head = "; ".join(reasons[:5])
    if len(reasons) > 5:
        return f"{head}; ... 及其他 {len(reasons) - 5} 个"
    return head


@dataclass(frozen=True)
class _ContractPricing:
    """单个期权合约的定价结果; 算不出时 ``error`` 给出确切原因, 数值为 NaN."""

    symbol: str
    price: float = math.nan
    forward: float = math.nan
    t: float = math.nan
    implied_vol: float = math.nan
    delta: float = math.nan
    gamma: float = math.nan
    vega: float = math.nan
    theta: float = math.nan
    rho: float = math.nan
    error: Optional[str] = None


def _failed(symbol: str, reason: str) -> _ContractPricing:
    """算不出的合约: 只带合约代码与原因."""
    return _ContractPricing(symbol=symbol, error=reason)


def _diagnose(
    price: float,
    forward: float,
    strike: float,
    t: float,
    rate: float,
    option_type: str,
    model: str,
) -> str:
    """隐含波动率无解时的确切原因, 判定条件与定价内核的求解边界一致."""
    call = option_type == "CALL"
    if model == "baw":
        # 美式期权的内在价值是立即行权的收益, 不贴现。
        intrinsic = max((forward - strike) if call else (strike - forward), 0.0)
        if price <= intrinsic + 1e-12:
            return f"价格 {_num(price)} 不高于美式内在价值 {_num(intrinsic)}"
    else:
        disc = math.exp(-rate * t)
        intrinsic = disc * ((forward - strike) if call else (strike - forward))
        intrinsic = max(intrinsic, 0.0)
        if price <= intrinsic + 1e-12:
            return f"价格 {_num(price)} 不高于内在价值 {_num(intrinsic)}"
    price_fn = _black76_price if model == "black76" else _baw_price
    low = float(price_fn(forward, strike, t, rate, _SIGMA_LOW, option_type))
    time_value = price - low
    if time_value < 0:
        return (
            f"价格 {_num(price)} 低于波动率趋零时的理论价 {_num(low)}，隐含波动率无解"
        )
    if time_value <= _PRICE_TOL:
        return (
            f"时间价值 {_num(time_value)} 不超过价格容差 {_PRICE_TOL:g}，隐含波动率无解"
        )
    cap = float(price_fn(forward, strike, t, rate, _SIGMA_HIGH, option_type))
    if price >= cap:
        return (
            f"价格 {_num(price)} 不低于波动率 {_SIGMA_HIGH:g} 时的理论价 "
            f"{_num(cap)}，隐含波动率超出可解范围"
        )
    return "隐含波动率未收敛"


def _baw_greeks(
    forward: np.ndarray,
    strike: np.ndarray,
    t: np.ndarray,
    rate: float,
    sigma: np.ndarray,
    option_type: np.ndarray,
) -> Dict[str, np.ndarray]:
    """BAW 的 Greeks: 对 BAW 价格做中心差分, 口径与 Black-76 内核相同.

    内核没有 BAW 的解析导数; 差分方向与 ``black76_greeks`` 一致: delta/gamma
    对远期价格, vega 对波动率, theta 取自然时间流逝方向(负的 dV/dt), rho 对利率。
    """
    size = len(forward)
    out = {name: np.zeros(size) for name in _GREEK_NAMES}
    for i in range(size):
        f = float(forward[i])
        k = float(strike[i])
        tt = float(t[i])
        s = float(sigma[i])
        kind = str(option_type[i])
        hf = max(abs(f) * 1e-3, 1e-8)
        base = float(_baw_price(f, k, tt, rate, s, kind))
        up = float(_baw_price(f + hf, k, tt, rate, s, kind))
        if f > hf:
            down = float(_baw_price(f - hf, k, tt, rate, s, kind))
            out["delta"][i] = (up - down) / (2.0 * hf)
            out["gamma"][i] = (up - 2.0 * base + down) / (hf * hf)
        else:
            out["delta"][i] = (up - base) / hf
            out["gamma"][i] = math.nan
        hs = max(abs(s) * 1e-3, 1e-8)
        low_s = max(s - hs, 1e-8)
        v_up = float(_baw_price(f, k, tt, rate, s + hs, kind))
        v_down = float(_baw_price(f, k, tt, rate, low_s, kind))
        out["vega"][i] = (v_up - v_down) / ((s + hs) - low_s)
        ht = max(abs(tt) * 1e-3, 1e-8)
        th_up = float(_baw_price(f, k, tt + ht, rate, s, kind))
        th_down = float(_baw_price(f, k, tt - ht, rate, s, kind))
        out["theta"][i] = -(th_up - th_down) / (2.0 * ht)
        hr = 1e-4
        r_up = float(_baw_price(f, k, tt, rate + hr, s, kind))
        r_down = float(_baw_price(f, k, tt, rate - hr, s, kind))
        out["rho"][i] = (r_up - r_down) / (2.0 * hr)
    return out


class OptionApi:
    """绑定到单个策略实例的期权入口, 经 ``self.option`` 访问.

    配置项 ``rate``、``price_source``、``model``、``refresh_interval`` 可在回调里
    设置, 只影响后续调用; 切换配置会让缓存失效, 下次调用重新计算。
    """

    _model: Literal["black76", "baw"]

    __slots__ = (
        "_strategy",
        "_rate",
        "_price_source",
        "_model",
        "_refresh_interval",
        "_cache",
        "_cache_key",
        "_cache_time",
    )

    def __init__(self, strategy: Any) -> None:
        """绑定策略实例, 创建默认配置并启用盘口缓存."""
        self._strategy = strategy
        self._rate = _DEFAULT_RATE
        self._price_source = "last"
        self._model = "black76"
        self._refresh_interval = 1.0
        self._cache: Dict[str, _ContractPricing] = {}
        self._cache_key: Optional[Tuple[str, float, str]] = None
        self._cache_time: Optional[pd.Timestamp] = None
        # 只看最新价的策略不需要逐 tick 的买一卖一: 首次访问期权入口时才让框架
        # 开始维护盘口缓存(见 Strategy._last_quotes 与 strategy_events.on_tick_event)。
        getattr(strategy, "_last_quotes", None)

    # ---- 配置 -----------------------------------------------------------
    @property
    def rate(self) -> float:
        """无风险利率(连续复利, 年化), 默认 0.03."""
        return self._rate

    @rate.setter
    def rate(self, value: float) -> None:
        """设置无风险利率; 必须是有限数, 缓存随之失效."""
        rate = float(value)
        if not math.isfinite(rate):
            raise ValueError(f"option.rate 必须是有限数, 实际: {value!r}")
        self._rate = rate
        self._invalidate()

    @property
    def price_source(self) -> str:
        """定价取价方式: ``"last"`` (默认) 或 ``"mid"`` (买一卖一中间价)."""
        return self._price_source

    @price_source.setter
    def price_source(self, value: str) -> None:
        """设置取价方式; 不是 ``last`` / ``mid`` 时抛 ``ValueError``."""
        text = str(value).strip().lower()
        if text not in _PRICE_SOURCES:
            raise ValueError(f"option.price_source 只接受 last/mid, 实际: {value!r}")
        self._price_source = text
        self._invalidate()

    @property
    def model(self) -> str:
        """定价模型: ``"black76"`` (默认, 欧式) 或 ``"baw"`` (美式近似)."""
        return self._model

    @model.setter
    def model(self, value: str) -> None:
        """设置定价模型; 不是 ``black76`` / ``baw`` 时抛 ``ValueError``."""
        text = str(value).strip().lower()
        if text not in _MODELS:
            raise ValueError(f"option.model 只接受 black76/baw, 实际: {value!r}")
        self._model = "black76" if text == "black76" else "baw"
        self._invalidate()

    @property
    def refresh_interval(self) -> float:
        """整批计算的间隔(按行情时间, 秒), 默认 1.0; 设为 0 则不缓存."""
        return self._refresh_interval

    @refresh_interval.setter
    def refresh_interval(self, value: float) -> None:
        """设置整批计算间隔; 负数或非有限值抛 ``ValueError``."""
        seconds = float(value)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(
                f"option.refresh_interval 必须是非负有限数, 实际: {value!r}"
            )
        self._refresh_interval = seconds
        self._invalidate()

    def _invalidate(self) -> None:
        """丢弃已缓存的整批定价结果."""
        self._cache = {}
        self._cache_key = None
        self._cache_time = None

    # ---- 内部: 合约与行情 -------------------------------------------------
    def _option_snapshots(self, underlying: Optional[str] = None) -> List[Any]:
        """已登记的期权合约快照, 可按标的过滤(标的代码按原样精确匹配)."""
        found = []
        for snapshot in self._strategy.get_instruments().values():
            if snapshot.asset_type != "OPTION":
                continue
            if underlying is not None and snapshot.underlying_symbol != underlying:
                continue
            found.append(snapshot)
        return found

    def _current_date(self) -> Optional[dt.date]:
        """当前交易日; 取不到时退到当前(回测或实盘)时间的本地日期."""
        strategy = self._strategy
        day = strategy.trading_day
        if day is not None:
            return day  # type: ignore[no-any-return]
        now = strategy.now
        if now is not None:
            return now.date()  # type: ignore[no-any-return]
        return None

    def _days_between(self, snapshot: Any, today: Optional[dt.date]) -> Optional[int]:
        if snapshot.expiry_date is None or today is None:
            return None
        return (_expiry_to_date(snapshot.expiry_date) - today).days

    def _projected(self, symbol: str) -> float:
        """投影持仓: 已结算持仓叠加在途委托与本回调刚提交的委托."""
        return float(self._strategy.get_projected_position(symbol))

    def _all_option_underlyings(self) -> List[str]:
        """已登记期权覆盖的全部标的代码, 升序."""
        found = {
            snapshot.underlying_symbol
            for snapshot in self._option_snapshots()
            if snapshot.underlying_symbol is not None
        }
        return sorted(found)

    def _contract_price(
        self,
        symbol: str,
        quotes: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]],
    ) -> Tuple[float, Optional[str]]:
        """按 ``price_source`` 取定价用价格; 取不到时返回 NaN 与原因."""
        strategy = self._strategy
        if self._price_source == "last":
            last = (getattr(strategy, "_last_prices", None) or {}).get(symbol)
            if last is None:
                return math.nan, "没有最新价"
            value = float(last)
            if not math.isfinite(value) or value <= 0:
                return math.nan, "没有最新价"
            return value, None
        bid, ask = (quotes or {}).get(symbol, (None, None))
        text = f"中间价取不到（买一 {_raw(bid)}，卖一 {_raw(ask)}）"
        if bid is None or ask is None:
            return math.nan, text
        bid_value = float(bid)
        ask_value = float(ask)
        if not (bid_value > 0 and ask_value > 0 and bid_value <= ask_value):
            return math.nan, text
        return 0.5 * (bid_value + ask_value), None

    def _forward(
        self,
        underlying: str,
        commodity: bool,
        expiry: int,
        group: List[Any],
        prices: Dict[str, float],
        t: float,
    ) -> Tuple[float, Optional[str]]:
        """同一到期的远期价格: 商品期权取标的期货价, 其余按平价反推."""
        if commodity:
            spot = (getattr(self._strategy, "_last_prices", None) or {}).get(underlying)
            if spot is None:
                return math.nan, f"标的期货 {underlying} 没有最新价"
            value = float(spot)
            if not math.isfinite(value) or value <= 0:
                return math.nan, f"标的期货 {underlying} 没有最新价"
            return value, None
        calls: Dict[float, float] = {}
        puts: Dict[float, float] = {}
        for snapshot in group:
            price = prices.get(snapshot.symbol, math.nan)
            if not math.isfinite(price) or price <= 0:
                continue
            target = calls if snapshot.option_type == "CALL" else puts
            target[float(snapshot.strike_price)] = price
        common = sorted(calls.keys() & puts.keys())
        if not common:
            return (
                math.nan,
                f"到期日 {expiry} 没有同一行权价的有效认购、认沽报价，无法反推远期",
            )
        try:
            forward = float(
                _implied_forward(
                    common,
                    [calls[k] for k in common],
                    [puts[k] for k in common],
                    t,
                    self._rate,
                )
            )
        except ValueError:
            return math.nan, f"到期日 {expiry} 的认购、认沽报价无法反推远期"
        if not math.isfinite(forward) or forward <= 0:
            return math.nan, f"反推的远期价格 {_num(forward)} 不为正"
        return forward, None

    # ---- 内部: 批量定价与缓存 ---------------------------------------------
    def _evaluate_underlying(
        self, underlying: str, now: Optional[pd.Timestamp]
    ) -> Dict[str, _ContractPricing]:
        """算出一个标的全部已登记期权合约的定价结果."""
        snapshots = self.contracts(underlying)
        results: Dict[str, _ContractPricing] = {}
        if not snapshots:
            return results
        if now is None:
            for snapshot in snapshots:
                results[snapshot.symbol] = _failed(
                    snapshot.symbol, "没有当前行情时间（如 on_start 里）"
                )
            return results
        quotes = None
        if self._price_source == "mid":
            quotes = getattr(self._strategy, "_last_quotes", None)
        instruments = self._strategy.get_instruments()
        underlying_snap = instruments.get(underlying)
        commodity = (
            underlying_snap is not None and underlying_snap.asset_type == "FUTURES"
        )
        groups: Dict[int, List[Any]] = {}
        for snapshot in snapshots:
            if (
                snapshot.expiry_date is None
                or snapshot.strike_price is None
                or snapshot.option_type is None
            ):
                results[snapshot.symbol] = _failed(
                    snapshot.symbol, "合约要素不全（缺到期日、行权价或期权类型）"
                )
                continue
            groups.setdefault(int(snapshot.expiry_date), []).append(snapshot)
        for expiry in sorted(groups):
            self._evaluate_expiry(
                underlying, commodity, expiry, groups[expiry], now, quotes, results
            )
        return results

    def _evaluate_expiry(
        self,
        underlying: str,
        commodity: bool,
        expiry: int,
        group: List[Any],
        now: pd.Timestamp,
        quotes: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]],
        results: Dict[str, _ContractPricing],
    ) -> None:
        """算出一个到期日下全部合约的隐含波动率与 Greeks."""
        t = _time_to_expiry(expiry, now)
        if t <= 0:
            for snapshot in group:
                results[snapshot.symbol] = _failed(snapshot.symbol, "已到期")
            return
        prices: Dict[str, float] = {}
        price_errors: Dict[str, str] = {}
        for snapshot in group:
            price, error = self._contract_price(snapshot.symbol, quotes)
            prices[snapshot.symbol] = price
            if error is not None:
                price_errors[snapshot.symbol] = error
        for symbol, error in price_errors.items():
            results[symbol] = _failed(symbol, error)
        live = [snapshot for snapshot in group if snapshot.symbol not in price_errors]
        if not live:
            return
        forward, forward_error = self._forward(
            underlying, commodity, expiry, group, prices, t
        )
        if not (forward > 0):
            reason = forward_error or "远期价格不为正"
            for snapshot in live:
                results[snapshot.symbol] = _failed(snapshot.symbol, reason)
            return
        priced = []
        for snapshot in live:
            strike = float(snapshot.strike_price)
            if not (strike > 0):
                results[snapshot.symbol] = _failed(
                    snapshot.symbol, f"行权价 {_num(strike)} 不为正"
                )
                continue
            priced.append(snapshot)
        if not priced:
            return
        size = len(priced)
        forwards = np.full(size, float(forward))
        strikes = np.array([float(s.strike_price) for s in priced], dtype=float)
        times = np.full(size, float(t))
        kinds = np.array([str(s.option_type) for s in priced], dtype=str)
        quote_prices = np.array([prices[s.symbol] for s in priced], dtype=float)
        iv = np.asarray(
            _implied_vol(
                quote_prices,
                forwards,
                strikes,
                times,
                self._rate,
                kinds,
                model=self._model,
            ),
            dtype=float,
        ).reshape(size)
        solvable = np.isfinite(iv)
        columns: Dict[str, np.ndarray] = {}
        if solvable.any():
            raw: Dict[str, Any]
            if self._model == "black76":
                raw = _black76_greeks(
                    forwards[solvable],
                    strikes[solvable],
                    times[solvable],
                    self._rate,
                    iv[solvable],
                    kinds[solvable],
                )
            else:
                raw = _baw_greeks(
                    forwards[solvable],
                    strikes[solvable],
                    times[solvable],
                    self._rate,
                    iv[solvable],
                    kinds[solvable],
                )
            columns = {
                name: np.asarray(values, dtype=float) for name, values in raw.items()
            }
        places = {
            int(index): place for place, index in enumerate(np.flatnonzero(solvable))
        }
        for index, snapshot in enumerate(priced):
            if not solvable[index]:
                reason = _diagnose(
                    float(quote_prices[index]),
                    float(forward),
                    float(strikes[index]),
                    float(t),
                    self._rate,
                    str(kinds[index]),
                    self._model,
                )
                results[snapshot.symbol] = _failed(snapshot.symbol, reason)
                continue
            place = places[index]
            results[snapshot.symbol] = _ContractPricing(
                symbol=snapshot.symbol,
                price=float(quote_prices[index]),
                forward=float(forward),
                t=float(t),
                implied_vol=float(iv[index]),
                delta=float(columns["delta"][place]),
                gamma=float(columns["gamma"][place]),
                vega=float(columns["vega"][place]),
                theta=float(columns["theta"][place]),
                rho=float(columns["rho"][place]),
            )

    def _ensure_pricing(
        self, underlyings: Set[str], symbols: Set[str]
    ) -> Dict[str, _ContractPricing]:
        """所需合约的定价结果: 按间隔复用整批结果, 间隔为 0 时只算所需标的."""
        if not symbols:
            return {}
        strategy = self._strategy
        now = strategy.now
        interval = self._refresh_interval
        key = (self._price_source, self._rate, self._model)
        if interval > 0 and now is not None:
            if self._cache_key == key and self._cache_time is not None:
                age = (now - self._cache_time).total_seconds()
                if 0 <= age < interval and symbols <= self._cache.keys():
                    return self._cache
            cache: Dict[str, _ContractPricing] = {}
            for underlying in self._all_option_underlyings():
                cache.update(self._evaluate_underlying(underlying, now))
            # 有失败的批次(如当天的期权报价还没到)不进缓存: 同一时间戳内下一笔
            # 行情到达后再调用会重算, 不会把 NaN 沿用到间隔结束。
            if all(result.error is None for result in cache.values()):
                self._cache = cache
                self._cache_key = key
                self._cache_time = now
            else:
                self._invalidate()
            return cache
        result: Dict[str, _ContractPricing] = {}
        for underlying in sorted(underlyings):
            result.update(self._evaluate_underlying(underlying, now))
        return result

    def _pricing_for(self, contracts: List[Any]) -> Dict[str, _ContractPricing]:
        """给定合约列表所需的定价结果(批量或按需)."""
        underlyings = {
            snapshot.underlying_symbol
            for snapshot in contracts
            if snapshot.underlying_symbol is not None
        }
        symbols = {snapshot.symbol for snapshot in contracts}
        return self._ensure_pricing(underlyings, symbols)

    # ---- 公共方法: 读取 ---------------------------------------------------
    def expiries(self, underlying: str) -> List[int]:
        """返回标的下已登记期权的到期日(YYYYMMDD), 升序去重."""
        return sorted(
            {
                s.expiry_date
                for s in self._option_snapshots(underlying)
                if s.expiry_date is not None
            }
        )

    def contracts(
        self,
        underlying: str,
        expiry: Optional[int] = None,
        option_type: Optional[str] = None,
    ) -> List["InstrumentSnapshot"]:
        """按标的列出已登记的期权合约.

        :param underlying: 标的代码
        :param expiry: 只要该到期日(YYYYMMDD)
        :param option_type: 只要 ``"CALL"`` 或 ``"PUT"``(大小写不敏感)
        :raises ValueError: ``option_type`` 不是认购/认沽
        :return: 按到期日、行权价、认购在前排序; 没有期权时为空列表
        """
        wanted = _normalize_option_type(option_type)
        found = []
        for snapshot in self._option_snapshots(underlying):
            if expiry is not None and snapshot.expiry_date != int(expiry):
                continue
            if wanted is not None and snapshot.option_type != wanted:
                continue
            found.append(snapshot)
        found.sort(key=_sort_key)
        return found

    def chain(self, underlying: str, expiry: Optional[int] = None) -> pd.DataFrame:
        """期权链: 一行一个合约, 列固定为 ``CHAIN_COLUMNS``.

        ``last_price`` 没有行情时为 NaN; ``position`` 是已结算持仓,
        ``projected_position`` 含在途委托与本回调刚提交的委托。``implied_vol``
        与四个 Greeks 按 ``self.option`` 的配置计算, 算不出的合约(没有报价、
        已到期、价格不高于内在价值等)对应列为 NaN; 单个合约取不到时用
        :meth:`greeks` 查看确切原因。
        """
        strategy = self._strategy
        today = self._current_date()
        contracts = self.contracts(underlying, expiry=expiry)
        pricing = self._pricing_for(contracts) if contracts else {}
        rows: List[Dict[str, Any]] = []
        for snapshot in contracts:
            symbol = snapshot.symbol
            days = self._days_between(snapshot, today)
            last = (getattr(strategy, "_last_prices", None) or {}).get(symbol)
            result = pricing.get(symbol)
            rows.append(
                {
                    "symbol": symbol,
                    "option_type": snapshot.option_type,
                    "strike": snapshot.strike_price,
                    "expiry": snapshot.expiry_date,
                    "days_to_expiry": days if days is not None else math.nan,
                    "multiplier": snapshot.multiplier,
                    "last_price": float(last) if last else math.nan,
                    "position": strategy.get_position(symbol),
                    "projected_position": strategy.get_projected_position(symbol),
                    "implied_vol": (
                        result.implied_vol if result is not None else math.nan
                    ),
                    "delta": result.delta if result is not None else math.nan,
                    "gamma": result.gamma if result is not None else math.nan,
                    "vega": result.vega if result is not None else math.nan,
                    "theta": result.theta if result is not None else math.nan,
                }
            )
        return pd.DataFrame(rows, columns=CHAIN_COLUMNS)

    def positions(self, underlying: Optional[str] = None) -> Dict[str, float]:
        """当前持有的期权持仓(数量不为 0), 可只看某个标的."""
        held = self._strategy.execution.get_positions()
        result: Dict[str, float] = {}
        for snapshot in self._option_snapshots(underlying):
            quantity = held.get(snapshot.symbol, 0.0)
            if quantity != 0:
                result[snapshot.symbol] = float(quantity)
        return result

    def days_to_expiry(self, symbol: str) -> int:
        """当前交易日到到期日的自然日数, 已过期为负.

        :raises KeyError: 合约未登记(与 ``get_instrument`` 一致)
        :raises ValueError: 不是期权, 或没有到期日
        :raises RuntimeError: 还没有当前交易日(运行开始之前)
        """
        snapshot = self._strategy.get_instrument(symbol)
        if snapshot.asset_type != "OPTION" or snapshot.expiry_date is None:
            raise ValueError(f"{symbol} is not an option with an expiry date")
        today = self._current_date()
        if today is None:
            raise RuntimeError("current trading day is not available yet")
        days = self._days_between(snapshot, today)
        assert days is not None
        return days

    # ---- 公共方法: 定价与 Greeks -----------------------------------------
    def greeks(self, symbol: str) -> Dict[str, float]:
        """单个期权合约的价格、隐含波动率与 Greeks.

        :param symbol: 期权合约代码
        :return: ``{"delta", "gamma", "vega", "theta", "rho", "price",
            "implied_vol"}``; ``price`` 是定价用的价格(取价方式见
            ``self.option.price_source``), Greeks 均为原始偏导数, 口径同
            :func:`akquant.option.black76_greeks`
        :raises KeyError: 合约未登记
        :raises ValueError: 不是期权, 或算不出 Greeks(报错信息写明原因)
        """
        snapshot = self._strategy.get_instrument(symbol)
        if snapshot.asset_type != "OPTION":
            raise ValueError(f"{symbol} 不是期权合约")
        underlying = snapshot.underlying_symbol
        if underlying is None:
            raise ValueError(f"{symbol}: 缺少标的代码")
        pricing = self._ensure_pricing({underlying}, {symbol})
        result = pricing.get(symbol)
        if result is None:
            raise ValueError(f"{symbol}: 没有参与定价")
        if result.error is not None:
            raise ValueError(f"{symbol}: {result.error}")
        return {
            "delta": result.delta,
            "gamma": result.gamma,
            "vega": result.vega,
            "theta": result.theta,
            "rho": result.rho,
            "price": result.price,
            "implied_vol": result.implied_vol,
        }

    def select(
        self,
        underlying: str,
        expiry: int,
        delta: Optional[float] = None,
        atm: Optional[int] = None,
        option_type: Optional[str] = None,
    ) -> "InstrumentSnapshot":
        """按目标 Delta 或平值档位选出一个合约.

        ``atm=0`` 取行权价最接近远期的档位, ``atm=1`` 取高一行权价的档位
        (对认购即虚一档), ``atm=-1`` 取低一行权价的档位。同一行权价同时有
        认购、认沽时认购在先; 可用 ``option_type`` 只看其中一边。

        :param underlying: 标的代码
        :param expiry: 到期日(YYYYMMDD)
        :param delta: 目标 Delta, 取与实际 Delta 相差绝对值最小的合约
        :param atm: 平值档位偏移(整数)
        :param option_type: 只要 ``"CALL"`` 或 ``"PUT"``(大小写不敏感)
        :return: 选中的合约快照
        :raises ValueError: ``delta`` 与 ``atm`` 必须且只能给一个; 没有期权;
            或候选合约都算不出 Greeks(报错信息写明原因)
        """
        if (delta is None) == (atm is None):
            raise ValueError("delta 与 atm 必须且只能给一个")
        target: Optional[float] = None
        offset = 0
        if delta is not None:
            target = float(delta)
            if not math.isfinite(target):
                raise ValueError(f"delta 必须是有限数, 实际: {delta!r}")
        else:
            assert atm is not None
            if isinstance(atm, bool) or not isinstance(atm, int):
                raise ValueError(f"atm 必须是整数档位, 实际: {atm!r}")
            offset = int(atm)
        wanted = _normalize_option_type(option_type)
        contracts = self.contracts(underlying, expiry=int(expiry))
        if wanted is not None:
            contracts = [
                snapshot for snapshot in contracts if snapshot.option_type == wanted
            ]
        if not contracts:
            label = f"{wanted} " if wanted else ""
            raise ValueError(
                f"{underlying} 在到期日 {expiry} 没有已登记的{label}期权合约"
            )
        pricing = self._pricing_for(contracts)
        usable = [
            result
            for result in (pricing.get(snapshot.symbol) for snapshot in contracts)
            if result is not None and result.error is None
        ]
        if not usable:
            reasons = []
            for snapshot in contracts:
                result = pricing.get(snapshot.symbol)
                reason = result.error if result is not None else "没有参与定价"
                reasons.append(f"{snapshot.symbol}: {reason}")
            raise ValueError("以下合约无法计算 Greeks: " + _aggregate(reasons))
        if target is not None:
            best = min(usable, key=lambda result: abs(result.delta - target))
            return cast(
                "InstrumentSnapshot", self._strategy.get_instrument(best.symbol)
            )
        forward = usable[0].forward
        strikes = sorted(
            {
                float(snapshot.strike_price)
                for snapshot in contracts
                if snapshot.strike_price is not None
            }
        )
        if not strikes:
            raise ValueError(f"{underlying} 在到期日 {expiry} 没有行权价")
        index = min(range(len(strikes)), key=lambda i: abs(strikes[i] - forward))
        index += offset
        if not 0 <= index < len(strikes):
            raise ValueError(
                f"{underlying} 在到期日 {expiry} 没有 {offset:+d} 档的行权价"
                f"（共 {len(strikes)} 个行权价）"
            )
        strike = strikes[index]
        candidates = [
            snapshot
            for snapshot in contracts
            if snapshot.strike_price is not None
            and float(snapshot.strike_price) == strike
        ]
        candidates.sort(
            key=lambda snapshot: (
                0 if snapshot.option_type == "CALL" else 1,
                snapshot.symbol,
            )
        )
        for snapshot in candidates:
            result = pricing.get(snapshot.symbol)
            if result is not None and result.error is None:
                return cast(
                    "InstrumentSnapshot",
                    self._strategy.get_instrument(snapshot.symbol),
                )
        reasons = []
        for snapshot in candidates:
            result = pricing.get(snapshot.symbol)
            reason = result.error if result is not None else "没有参与定价"
            reasons.append(f"{snapshot.symbol}: {reason}")
        raise ValueError("以下合约无法计算 Greeks: " + _aggregate(reasons))

    def portfolio_greeks(self, underlying: Optional[str] = None) -> Dict[str, float]:
        """组合 Greeks: 期权按数量乘合约乘数汇总, 期货计入 Delta.

        ``delta`` 含期货持仓的 Delta(数量乘合约乘数)与期权 Delta(数量乘合约
        乘数再乘期权 delta)之和; ``gamma`` / ``vega`` / ``theta`` 只来自期权;
        ``net_position_value`` 是所汇总期权持仓的净市值(数量乘合约乘数乘定价
        用价格), 期货持仓不计入市值。

        持仓一律取投影口径(已结算持仓叠加在途委托与本回调刚提交的委托), 同一
        回调里连续下单后不会按旧持仓重复计算。按 ``underlying`` 汇总时只含该标的
        的期权与期货, 跨标的对冲(如 ETF 期权用股指期货)不在其中, 需要时用不带
        参数的汇总。

        :param underlying: 只汇总该标的; 不给时汇总全部期权与期货持仓
        :return: ``{"delta", "gamma", "vega", "theta", "net_position_value"}``
        :raises ValueError: 任一期权算不出 Greeks(报错信息写明每个合约的原因)
        """
        strategy = self._strategy
        option_snaps = [
            snapshot
            for snapshot in self._option_snapshots(underlying)
            if self._projected(snapshot.symbol) != 0.0
        ]
        symbols = {snapshot.symbol for snapshot in option_snaps}
        pricing = self._pricing_for(option_snaps) if option_snaps else {}
        errors = []
        for symbol in sorted(symbols):
            result = pricing.get(symbol)
            if result is None or result.error is not None:
                reason = result.error if result is not None else "没有参与定价"
                errors.append(f"{symbol}: {reason}")
        futures = []
        for symbol, snapshot in strategy.get_instruments().items():
            if snapshot.asset_type != "FUTURES":
                continue
            quantity = self._projected(symbol)
            if quantity == 0.0:
                continue
            if (
                underlying is not None
                and symbol != underlying
                and snapshot.underlying_symbol != underlying
            ):
                continue
            futures.append((snapshot, float(quantity)))
        if errors:
            raise ValueError("以下期权无法计算 Greeks: " + _aggregate(errors))
        delta = 0.0
        gamma = 0.0
        vega = 0.0
        theta = 0.0
        value = 0.0
        for snapshot in option_snaps:
            result = pricing[snapshot.symbol]
            units = self._projected(snapshot.symbol) * float(snapshot.multiplier)
            delta += units * result.delta
            gamma += units * result.gamma
            vega += units * result.vega
            theta += units * result.theta
            value += units * result.price
        for snapshot, quantity in futures:
            delta += quantity * float(snapshot.multiplier)
        return {
            "delta": delta,
            "gamma": gamma,
            "vega": vega,
            "theta": theta,
            "net_position_value": value,
        }

    def hedge_delta(
        self,
        symbol: str,
        target_delta: float = 0,
        hedge_symbol: Optional[str] = None,
        hedge_ratio: Optional[float] = None,
    ) -> int:
        """用期货把该期权所在标的的组合 Delta 调到目标值, 返回要交易的手数.

        以 ``symbol`` 的标的为准, 汇总该标的下全部期权持仓的 Delta, 再加上
        对冲标的现有持仓的 Delta(数量乘合约乘数); 按 ``target_delta``
        与它的差额计算交易数量, 按最小手数 ``lot_size`` 取整。``target_delta=0``
        即对冲到 Delta 中性; 返回正数为买入、负数为卖出。持仓一律取投影口径。

        ``hedge_symbol`` 不是期权标的本身(如 ETF 期权用股指期货对冲)时, 两个
        标的的报价单位不同, 必须给 ``hedge_ratio``: 对冲标的每变动 1.0 个报价
        单位时期权标的变动多少个报价单位。跨标的时 ``target_delta`` 仍按期权
        标的的报价单位给出, 换算在内部完成。同一标的时 ``hedge_ratio`` 不参与
        计算。

        :param symbol: 期权合约代码(用于确定标的与默认对冲标的)
        :param target_delta: 对冲后的目标 Delta(单位: 期权标的的报价单位)
        :param hedge_symbol: 对冲用的期货代码; 默认用期权的 ``underlying_symbol``
        :param hedge_ratio: 跨标的对冲时的报价单位换算比例(正数)
        :return: 需要交易的数量(``lot_size`` 的整数倍, 负数为卖出)
        :raises KeyError: 期权或对冲标的未登记
        :raises ValueError: 不是期权, 期权 Greeks 算不出, 或跨标的时缺 ``hedge_ratio``
        """
        strategy = self._strategy
        snapshot = strategy.get_instrument(symbol)
        if snapshot.asset_type != "OPTION" or snapshot.underlying_symbol is None:
            raise ValueError(f"{symbol} 不是带标的的期权合约")
        underlying = snapshot.underlying_symbol
        hedge = hedge_symbol or underlying
        hedge_snap = strategy.get_instrument(hedge)
        target = float(target_delta)
        if not math.isfinite(target):
            raise ValueError(f"target_delta 必须是有限数, 实际: {target_delta!r}")
        multiplier = float(hedge_snap.multiplier)
        if not (multiplier > 0):
            raise ValueError(f"对冲标的 {hedge} 的合约乘数不为正")
        ratio: Optional[float] = None
        if hedge_ratio is not None:
            ratio = float(hedge_ratio)
            if not math.isfinite(ratio) or ratio <= 0:
                raise ValueError(f"hedge_ratio 必须是正的有限数, 实际: {hedge_ratio!r}")
        if hedge != underlying:
            if ratio is None:
                raise ValueError(
                    f"跨标的对冲需要 hedge_ratio：期权标的 {underlying} 与对冲标的 "
                    f"{hedge} 的报价单位不同, 不能直接相减或相加; hedge_ratio 表示"
                    f"对冲标的每变动 1.0 个报价单位时 {underlying} 变动多少个报价"
                    f"单位, 例如 {underlying} 约 2.5 元、{hedge} 约 3900 点时给约 "
                    f"0.00064"
                )
            multiplier *= ratio
        option_snaps = [
            item
            for item in self._option_snapshots(underlying)
            if self._projected(item.symbol) != 0.0
        ]
        pricing = self._pricing_for(option_snaps) if option_snaps else {}
        errors = []
        for item in option_snaps:
            result = pricing.get(item.symbol)
            if result is None or result.error is not None:
                reason = result.error if result is not None else "没有参与定价"
                errors.append(f"{item.symbol}: {reason}")
        if errors:
            raise ValueError("以下期权无法计算 Greeks: " + _aggregate(errors))
        total = 0.0
        for item in option_snaps:
            result = pricing[item.symbol]
            total += (
                self._projected(item.symbol) * float(item.multiplier) * result.delta
            )
        total += self._projected(hedge) * multiplier
        lot = float(hedge_snap.lot_size or 1.0)
        if not (lot > 0):
            lot = 1.0
        # 下单数量按最小手数取整
        return int(round((target - total) / multiplier / lot) * lot)
