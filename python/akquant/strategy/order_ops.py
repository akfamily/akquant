"""策略下单、撤单与订单组 mixin.

从 ``strategy.py`` 拆出, 由 :class:`akquant.strategy.Strategy` 继承; 方法实现仍在
``strategy/trading_api.py`` / ``strategy/order_groups.py``, 本模块只承载公开方法的
定义与文档。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, Union

from ..akquant import TimeInForce
from ..execution.receipt import OrderReceipt
from .order_groups import _detach_oco_order as _detach_oco_order_impl
from .order_groups import (
    _engine_oco_group_key as _engine_oco_group_key_impl,
)
from .order_groups import (
    _process_oco_trade as _process_oco_trade_impl,
)
from .order_groups import (
    _process_order_groups as _process_order_groups_impl,
)
from .order_groups import (
    _process_pending_bracket as _process_pending_bracket_impl,
)
from .order_groups import _remove_oco_group as _remove_oco_group_impl
from .order_groups import place_bracket as _place_bracket_impl
from .order_groups import place_oco as _place_oco_impl
from .trading_api import buy as _buy_impl
from .trading_api import cancel_all_orders as _cancel_all_orders_impl
from .trading_api import cancel_group as _cancel_group_impl
from .trading_api import cancel_order as _cancel_order_impl
from .trading_api import (
    get_broker_extension as _get_broker_extension_impl,
)
from .trading_api import (
    get_execution_capabilities as _get_execution_capabilities_impl,
)
from .trading_api import (
    get_last_target_positions_plan as _get_last_target_positions_plan_impl,
)
from .trading_api import (
    list_broker_extensions as _list_broker_extensions_impl,
)
from .trading_api import sell as _sell_impl
from .trading_api import submit_order as _submit_order_impl

if TYPE_CHECKING:
    from ..backtest.fill_mode import FillMode


class _OrderOpsMixin:
    """下单、撤单、OCO/Bracket 与跟踪止损 (公开 API 的 mixin 宿主)."""

    def cancel_order(self, order_id: Union[str, Any]) -> None:
        """
        取消指定订单.

        Args:
            order_id: 订单 ID，接受 str | OrderReceipt（取 .primary）| Order（取 .id，
                如 get_open_orders() 返回的订单对象）；其他类型抛 TypeError
        """
        _cancel_order_impl(self, order_id)

    def cancel_group(self, group_id: Any) -> None:
        """按 group_id（或 OrderReceipt）撤销一个逻辑委托的全部腿."""
        _cancel_group_impl(self, group_id)

    def cancel_all_orders(self, symbol: Optional[str] = None) -> None:
        """
        取消当前所有未完成的订单.

        Args:
            symbol: 标的代码 (如果不填, 取消所有标的订单)
        """
        _cancel_all_orders_impl(self, symbol)

    def _engine_oco_group_key(self, group_key: str) -> str:
        """引擎 OCO 组表里的组号: 多策略槽位下加上所属策略, 形如 ``<槽位>:<组号>``."""
        return _engine_oco_group_key_impl(self, group_key)

    def place_oco(
        self,
        first_order_id: Union[str, OrderReceipt],
        second_order_id: Union[str, OrderReceipt],
        group_id: Optional[str] = None,
    ) -> str:
        """
        创建 OCO 订单组.

        当组内任一订单成交时，自动撤销另一订单。

        Args:
            first_order_id: 订单 ID，接受 str | OrderReceipt
                （传 OrderReceipt 时取 .primary）
            second_order_id: 同上
        """
        return _place_oco_impl(self, first_order_id, second_order_id, group_id)

    def place_bracket(
        self,
        symbol: str,
        quantity: float,
        entry_price: Optional[float] = None,
        stop_trigger_price: Optional[float] = None,
        take_profit_price: Optional[float] = None,
        time_in_force: Optional[TimeInForce] = None,
        entry_tag: Optional[str] = None,
        stop_tag: Optional[str] = None,
        take_profit_tag: Optional[str] = None,
    ) -> str:
        """
        创建 Bracket 订单.

        先提交进场单，待进场成交后自动挂出止损/止盈，并绑定 OCO。
        """
        return _place_bracket_impl(
            self,
            symbol,
            quantity,
            entry_price,
            stop_trigger_price,
            take_profit_price,
            time_in_force,
            entry_tag,
            stop_tag,
            take_profit_tag,
        )

    def _process_order_groups(self, trade: Any) -> None:
        _process_order_groups_impl(self, trade)

    def _process_pending_bracket(self, trade: Any) -> None:
        _process_pending_bracket_impl(self, trade)

    def _process_oco_trade(self, trade: Any) -> None:
        _process_oco_trade_impl(self, trade)

    def _detach_oco_order(self, order_id: str) -> None:
        _detach_oco_order_impl(self, order_id)

    def _remove_oco_group(self, group_id: str) -> None:
        _remove_oco_group_impl(self, group_id)

    def buy(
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
    ) -> OrderReceipt:
        """
        买入下单.

        Args:
            symbol: 标的代码 (如果不填, 默认使用当前 Bar/Tick 的 symbol)
            quantity: 数量 (如果不填, 使用 Sizer 计算)
            price: 限价 (None 为市价)
            time_in_force: 订单有效期
            trigger_price: 触发价 (止损/止盈)
            tag: 订单标签

        Returns:
            OrderReceipt: 下单回执，含全部腿 id（可能拆腿）；
                str() 取 group_id，.primary 取首个订单 id，
                .order_ids 取全部腿 id。回测与实盘均返回该类型。
        """
        return _buy_impl(
            self,
            symbol,
            quantity,
            price,
            time_in_force,
            trigger_price,
            tag,
            fill_mode=fill_mode,
            slippage=slippage,
            commission=commission,
        )

    def sell(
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
    ) -> OrderReceipt:
        """
        卖出下单.

        Args:
            symbol: 标的代码 (如果不填, 默认使用当前 Bar/Tick 的 symbol)
            quantity: 数量 (如果不填, 默认卖出当前标的所有持仓)
            price: 限价 (None 为市价)
            time_in_force: 订单有效期
            trigger_price: 触发价 (止损/止盈)
            tag: 订单标签

        Returns:
            OrderReceipt: 下单回执，含全部腿 id（可能拆腿）；
                str() 取 group_id，.primary 取首个订单 id，
                .order_ids 取全部腿 id。回测与实盘均返回该类型。
        """
        return _sell_impl(
            self,
            symbol,
            quantity,
            price,
            time_in_force,
            trigger_price,
            tag,
            fill_mode=fill_mode,
            slippage=slippage,
            commission=commission,
        )

    def submit_order(
        self,
        symbol: Optional[str] = None,
        side: str = "Buy",
        quantity: Optional[float] = None,
        price: Optional[float] = None,
        time_in_force: Optional[TimeInForce | str] = None,
        trigger_price: Optional[float] = None,
        tag: Optional[str] = None,
        client_order_id: Optional[str] = None,
        order_type: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
        broker_options: Optional[Dict[str, Any]] = None,
        trail_offset: Optional[float] = None,
        trail_reference_price: Optional[float] = None,
        fill_mode: Optional["FillMode"] = None,
        slippage: Optional[Dict[str, Any]] = None,
        commission: Optional[Dict[str, Any]] = None,
        position_effect: Optional[str] = None,
        reduce_only: bool = False,
        asset_type: str = "stock",
    ) -> OrderReceipt:
        """
        统一下单接口.

        该接口在回测与实盘模式均可调用，实盘模式下会由 run_live 注入增强能力。

        Returns:
            OrderReceipt: 下单回执，含全部腿 id（可能拆腿）；
                str() 取 group_id，.primary 取首个订单 id，
                .order_ids 取全部腿 id。回测与实盘均返回该类型。
        """
        return _submit_order_impl(
            self,
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=price,
            time_in_force=time_in_force,
            trigger_price=trigger_price,
            tag=tag,
            client_order_id=client_order_id,
            order_type=order_type,
            extra=extra,
            broker_options=broker_options,
            trail_offset=trail_offset,
            trail_reference_price=trail_reference_price,
            fill_mode=fill_mode,
            slippage=slippage,
            commission=commission,
            position_effect=position_effect,
            reduce_only=reduce_only,
            asset_type=asset_type,
        )

    def can_submit_client_order(self, client_order_id: str) -> bool:
        """
        检查 client_order_id 是否可再次提交.

        该方法在 run_live 的 broker_live 模式下会被注入真实实现。
        """
        _ = client_order_id
        return True

    def get_execution_capabilities(self) -> Dict[str, Any]:
        """获取当前执行能力描述."""
        return _get_execution_capabilities_impl(self)

    def list_broker_extensions(self) -> tuple[str, ...]:
        """返回当前券商网关声明的扩展名（回测/paper 为空）."""
        return _list_broker_extensions_impl(self)

    def get_broker_extension(self, name: str) -> Any:
        """按名取券商专有服务对象（仅 broker_live 下可用）.

        典型用法::

            if "business" in self.list_broker_extensions():
                service = self.get_broker_extension("business")
        """
        return _get_broker_extension_impl(self, name)

    def get_last_target_positions_plan(self) -> Dict[str, Any]:
        """获取最近一次 rebalance_positions() 生成的调仓计划."""
        return _get_last_target_positions_plan_impl(self)

    def place_trailing_stop(
        self,
        symbol: str,
        quantity: float,
        trail_offset: float,
        side: str = "Sell",
        trail_reference_price: Optional[float] = None,
        time_in_force: Optional[TimeInForce] = None,
        tag: Optional[str] = None,
    ) -> OrderReceipt:
        """创建跟踪止损单 (StopTrail)."""
        if quantity <= 0:
            raise ValueError("quantity must be > 0")
        if trail_offset <= 0:
            raise ValueError("trail_offset must be > 0")
        return self.submit_order(
            symbol=symbol,
            side=side,
            quantity=quantity,
            time_in_force=time_in_force,
            tag=tag,
            order_type="StopTrail",
            trail_offset=trail_offset,
            trail_reference_price=trail_reference_price,
        )

    def place_trailing_stop_limit(
        self,
        symbol: str,
        quantity: float,
        price: float,
        trail_offset: float,
        side: str = "Sell",
        trail_reference_price: Optional[float] = None,
        time_in_force: Optional[TimeInForce] = None,
        tag: Optional[str] = None,
    ) -> OrderReceipt:
        """创建跟踪止损限价单 (StopTrailLimit)."""
        if quantity <= 0:
            raise ValueError("quantity must be > 0")
        if price <= 0:
            raise ValueError("price must be > 0")
        if trail_offset <= 0:
            raise ValueError("trail_offset must be > 0")
        return self.submit_order(
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=price,
            time_in_force=time_in_force,
            tag=tag,
            order_type="StopTrailLimit",
            trail_offset=trail_offset,
            trail_reference_price=trail_reference_price,
        )
