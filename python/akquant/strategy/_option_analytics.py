"""期权入口的 Greeks、选合约与 Delta 对冲 mixin.

从 ``strategy/option.py`` 拆出 ``greeks`` / ``select`` / ``portfolio_greeks`` /
``hedge_delta``, 由 :class:`OptionApi` 继承。
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, cast

from ._option_pricing import _aggregate, _ContractPricing, _normalize_option_type

if TYPE_CHECKING:
    from . import InstrumentSnapshot


class _OptionAnalyticsMixin:
    """期权入口的 Greeks、选合约与 Delta 对冲(由 OptionApi 继承)."""

    __slots__ = ()

    if TYPE_CHECKING:
        _strategy: Any

        def _option_snapshots(self, underlying: Optional[str] = None) -> List[Any]: ...

        def _projected(self, symbol: str) -> float: ...

        def _ensure_pricing(
            self, underlyings: Set[str], symbols: Set[str]
        ) -> Dict[str, _ContractPricing]: ...

        def _pricing_for(self, contracts: List[Any]) -> Dict[str, _ContractPricing]: ...

        def contracts(
            self,
            underlying: str,
            expiry: Optional[int] = None,
            option_type: Optional[str] = None,
        ) -> List["InstrumentSnapshot"]: ...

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
