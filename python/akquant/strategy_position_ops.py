"""策略目标仓位与调仓 mixin.

从 ``strategy.py`` 拆出, 由 :class:`akquant.strategy.Strategy` 继承; 方法实现仍在
``strategy_trading_api.py``, 本模块只承载公开方法的定义与文档。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional

from .akquant import TimeInForce
from .strategy_trading_api import calculate_max_buy_qty as _calculate_max_buy_qty_impl
from .strategy_trading_api import close_position as _close_position_impl
from .strategy_trading_api import cover as _cover_impl
from .strategy_trading_api import order_target as _order_target_impl
from .strategy_trading_api import order_target_percent as _order_target_percent_impl
from .strategy_trading_api import order_target_value as _order_target_value_impl
from .strategy_trading_api import rebalance_positions as _rebalance_positions_impl
from .strategy_trading_api import rebalance_weights as _rebalance_weights_impl
from .strategy_trading_api import short as _short_impl

if TYPE_CHECKING:
    from .backtest.fill_mode import FillMode


class _PositionOpsMixin:
    """目标仓位下单、再平衡、平仓与做空/回补 (公开 API 的 mixin 宿主)."""

    def order_target(
        self,
        symbol: Optional[str] = None,
        target: Optional[float] = None,
        price: Optional[float] = None,
        **kwargs: Any,
    ) -> Optional[str]:
        """
        调整仓位到目标数量.

        :param symbol: 标的代码 (不填默认当前 Bar/Tick 的 symbol)
        :param target: 目标持仓数量 (例如 100, -100)
        :param price: 限价 (可选)
        :param kwargs: 其他下单参数; 另接受 ``allow_quantity_auto_resize``
            (缺省不缩量): 传 True 时买入方向资金不足缩到买得起的最大整手数
        :return: 本次调仓产生的订单 ID; 若无需交易则返回 None
        """
        return _order_target_impl(self, symbol, target, price, **kwargs)

    def _calculate_max_buy_qty(self, symbol: str, price: float, cash: float) -> float:
        """
        计算考虑费率后的最大可买数量.

        :param symbol: 标的代码
        :param price: 交易价格
        :param cash: 可用资金
        :return: 最大可买数量
        """
        return _calculate_max_buy_qty_impl(self, symbol, price, cash)

    def order_target_value(
        self,
        symbol: Optional[str] = None,
        target_value: Optional[float] = None,
        price: Optional[float] = None,
        **kwargs: Any,
    ) -> Optional[str]:
        """
        调整仓位到目标价值.

        :param symbol: 标的代码 (不填默认当前 Bar/Tick 的 symbol)
        :param target_value: 目标持仓价值
        :param price: 限价 (可选)
        :param kwargs: 其他下单参数; 另接受 ``allow_quantity_auto_resize``
            (缺省 True): 买入方向资金不足时缩到买得起的最大整手数而不是整单
            被拒(回测与 paper), 传 False 恢复整单校验
        :return: 本次调仓产生的订单 ID; 若无需交易或无法定价则返回 None
        """
        return _order_target_value_impl(self, symbol, target_value, price, **kwargs)

    def order_target_percent(
        self,
        symbol: Optional[str] = None,
        target_percent: Optional[float] = None,
        price: Optional[float] = None,
        **kwargs: Any,
    ) -> Optional[str]:
        """
        调整仓位到目标百分比.

        :param symbol: 标的代码 (不填默认当前 Bar/Tick 的 symbol)
        :param target_percent: 目标持仓比例 (0.5 = 50%)
        :param price: 限价 (可选)
        :param kwargs: 其他下单参数; 另接受 ``allow_quantity_auto_resize``
            (缺省 True): 买入方向资金不足时缩到买得起的最大整手数而不是整单
            被拒(回测与 paper), 传 False 恢复整单校验
        :return: 本次调仓产生的订单 ID; 若无需交易则返回 None
        """
        return _order_target_percent_impl(self, symbol, target_percent, price, **kwargs)

    def rebalance_weights(
        self,
        target_weights: Dict[str, float],
        price_map: Optional[Dict[str, float]] = None,
        liquidate_unmentioned: bool = False,
        allow_leverage: bool = False,
        rebalance_tolerance: float = 0.0,
        **kwargs: Any,
    ) -> List[str]:
        """
        按多标的目标权重调仓.

        :param target_weights: 目标权重字典 {symbol: weight}
        :param price_map: 每个标的的委托价格字典（可选）
        :param liquidate_unmentioned: 是否清仓未出现在目标权重中的现有持仓
        :param allow_leverage: 是否允许目标权重和超过 1.0
        :param rebalance_tolerance: 调仓容忍阈值（按组合市值比例）
        :param kwargs: 其他下单参数; 另接受 ``allow_quantity_auto_resize``
            (缺省 True): 买入方向资金不足时缩到买得起的最大整手数而不是整单
            被拒(回测与 paper), 传 False 恢复整单校验
        :return: 本次调仓产生的所有订单 ID 列表 (无交易时为空列表)
        """
        return _rebalance_weights_impl(
            self,
            target_weights,
            price_map,
            liquidate_unmentioned,
            allow_leverage,
            rebalance_tolerance,
            **kwargs,
        )

    def rebalance_positions(
        self,
        target_positions: Dict[str, float],
        price_map: Optional[Dict[str, float]] = None,
        liquidate_unmentioned: bool = False,
        rebalance_tolerance: float = 0.0,
        allow_short: Optional[bool] = None,
        strict_short_capability: bool = True,
        missing_price_mode: str = "ignore",
        **kwargs: Any,
    ) -> List[str]:
        """
        按多标的目标持仓数量调仓，支持正负目标仓位.

        :param target_positions: 目标持仓数量字典 {symbol: quantity}
        :param price_map: 每个标的的委托价格字典（可选）
        :param liquidate_unmentioned: 是否将未出现的现有持仓调到 0
        :param rebalance_tolerance: 调仓容忍阈值（按绝对数量）
        :param allow_short: 是否允许负目标仓位；默认按执行环境能力自动推断
        :param strict_short_capability: 当执行环境未声明可做空时是否严格拒绝
        :param missing_price_mode: price_map 缺项时的处理方式: ignore / skip / fail
        :param kwargs: 其他下单参数; 另接受 ``allow_quantity_auto_resize``
            (缺省不缩量): 传 True 时买入方向资金不足缩到买得起的最大整手数
        :return: 本次调仓产生的所有订单 ID 列表 (无交易时为空列表)
        """
        return _rebalance_positions_impl(
            self,
            target_positions,
            price_map,
            liquidate_unmentioned,
            rebalance_tolerance,
            allow_short,
            strict_short_capability,
            missing_price_mode,
            **kwargs,
        )

    def close_position(self, symbol: Optional[str] = None) -> Optional[str]:
        """
        平仓 (Close Position).

        卖出/买入以抵消当前持仓.

        Args:
            symbol: 标的代码 (如果不填, 默认使用当前 Bar/Tick 的 symbol)

        Returns:
            Optional[str]: 平仓单的订单号; 当前无持仓(无需交易)时为 None
        """
        return _close_position_impl(self, symbol)

    def short(
        self,
        symbol: Optional[str] = None,
        quantity: Optional[float] = None,
        price: Optional[float] = None,
        time_in_force: Optional[TimeInForce] = None,
        trigger_price: Optional[float] = None,
        tag: Optional[str] = None,
        fill_mode: Optional["FillMode"] = None,
        slippage: Optional[Dict[str, Any]] = None,
        commission: Optional[Dict[str, Any]] = None,
        reduce_only: bool = False,
    ) -> Optional[Any]:
        """
        卖出开空 (Short Sell).

        Args:
            symbol: 标的代码 (如果不填, 默认使用当前 Bar/Tick 的 symbol)
            quantity: 数量。不填时不经 Sizer: 持有多头则全部卖出, 空仓则不下单;
                开空请显式给数量
            price: 限价 (None 为市价)
            time_in_force: 订单有效期
            trigger_price: 触发价 (止损/止盈)

        Returns:
            Optional[OrderReceipt]: 委托回执 (与 buy/sell 同形); 没有单可下时为 None
        """
        return _short_impl(
            self,
            symbol,
            quantity,
            price,
            time_in_force,
            trigger_price,
            tag,
            fill_mode,
            slippage,
            commission,
            reduce_only,
        )

    def cover(
        self,
        symbol: Optional[str] = None,
        quantity: Optional[float] = None,
        price: Optional[float] = None,
        time_in_force: Optional[TimeInForce] = None,
        trigger_price: Optional[float] = None,
        tag: Optional[str] = None,
        fill_mode: Optional["FillMode"] = None,
        slippage: Optional[Dict[str, Any]] = None,
        commission: Optional[Dict[str, Any]] = None,
        reduce_only: bool = False,
    ) -> Optional[Any]:
        """
        买入平空 (Buy to Cover).

        Args:
            symbol: 标的代码 (如果不填, 默认使用当前 Bar/Tick 的 symbol)
            quantity: 数量 (如果不填, 默认平掉当前标的所有空头持仓)
            price: 限价 (None 为市价)
            time_in_force: 订单有效期
            trigger_price: 触发价 (止损/止盈)

        Returns:
            Optional[OrderReceipt]: 委托回执 (与 buy/sell 同形); 无空头持仓时为 None
        """
        return _cover_impl(
            self,
            symbol,
            quantity,
            price,
            time_in_force,
            trigger_price,
            tag,
            fill_mode,
            slippage,
            commission,
            reduce_only,
        )
