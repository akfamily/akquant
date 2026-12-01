"""策略上的期权对象 ``self.option``.

只做合约与持仓的读取, 不含定价与 Greeks。访问器无状态, 只持有策略的引用:
合约来自 ``Strategy.get_instruments()``, 持仓来自策略当前的执行后端, 回测、模拟盘与
实盘柜台三种运行方式口径一致。
"""

from __future__ import annotations

import datetime as dt
import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import pandas as pd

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
]

_FAR_FUTURE = 99991231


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


class OptionApi:
    """绑定到单个策略实例的期权读取入口, 经 ``self.option`` 访问."""

    __slots__ = ("_strategy",)

    def __init__(self, strategy: Any) -> None:
        """绑定策略实例(只持引用, 不缓存任何数据)."""
        self._strategy = strategy

    # ---- 内部 -----------------------------------------------------------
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

    # ---- 公共方法 -------------------------------------------------------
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
        ``projected_position`` 含在途委托与本回调刚提交的委托。
        """
        strategy = self._strategy
        today = self._current_date()
        rows: List[Dict[str, Any]] = []
        for snapshot in self.contracts(underlying, expiry=expiry):
            symbol = snapshot.symbol
            days = self._days_between(snapshot, today)
            last = (getattr(strategy, "_last_prices", None) or {}).get(symbol)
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
