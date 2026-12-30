"""期权入口的内部定价与缓存 mixin.

从 ``strategy/option.py`` 拆出合约快照过滤、取价与远期反推、逐个到期日的隐含
波动率与 Greeks 批量计算(``_evaluate_underlying`` / ``_evaluate_expiry``)以及
按 ``refresh_interval`` 复用的整批缓存(``_ensure_pricing`` / ``_pricing_for``),
由 :class:`OptionApi` 继承。
"""

from __future__ import annotations

import datetime as dt
import math
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Set, Tuple

import numpy as np
import pandas as pd

from ..option import (
    black76_greeks as _black76_greeks,
)
from ..option import (
    implied_forward as _implied_forward,
)
from ..option import (
    implied_vol as _implied_vol,
)
from ._option_pricing import (
    _baw_greeks,
    _ContractPricing,
    _diagnose,
    _expiry_to_date,
    _failed,
    _num,
    _raw,
    _time_to_expiry,
)

if TYPE_CHECKING:
    from . import InstrumentSnapshot


class _OptionValuationMixin:
    """期权入口的内部定价与缓存(由 OptionApi 继承)."""

    __slots__ = ()

    if TYPE_CHECKING:
        _strategy: Any
        _rate: float
        _price_source: str
        _model: Literal["black76", "baw"]
        _refresh_interval: float
        _cache: Dict[str, _ContractPricing]
        _cache_key: Optional[Tuple[str, float, str]]
        _cache_time: Optional[pd.Timestamp]

        def _invalidate(self) -> None: ...

        def contracts(
            self,
            underlying: str,
            expiry: Optional[int] = None,
            option_type: Optional[str] = None,
        ) -> List["InstrumentSnapshot"]: ...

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
                self._cache = cache  # type: ignore[misc]
                self._cache_key = key  # type: ignore[misc]
                self._cache_time = now  # type: ignore[misc]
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
