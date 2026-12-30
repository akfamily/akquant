"""期权入口的合约、期权链与持仓读取 mixin.

从 ``strategy/option.py`` 拆出 ``expiries`` / ``contracts`` / ``chain`` /
``positions`` / ``days_to_expiry``, 由 :class:`OptionApi` 继承。
"""

from __future__ import annotations

import datetime as dt
import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import pandas as pd

from ._option_pricing import _ContractPricing, _normalize_option_type, _sort_key

if TYPE_CHECKING:
    from . import InstrumentSnapshot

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


class _OptionReadMixin:
    """期权入口的合约、期权链与持仓读取(由 OptionApi 继承)."""

    __slots__ = ()

    if TYPE_CHECKING:
        _strategy: Any

        def _option_snapshots(self, underlying: Optional[str] = None) -> List[Any]: ...

        def _current_date(self) -> Optional[dt.date]: ...

        def _days_between(
            self, snapshot: Any, today: Optional[dt.date]
        ) -> Optional[int]: ...

        def _pricing_for(self, contracts: List[Any]) -> Dict[str, _ContractPricing]: ...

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
