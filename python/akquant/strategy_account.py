"""策略持仓、标的、账户与订单查询 mixin.

从 ``strategy.py`` 拆出, 由 :class:`akquant.strategy.Strategy` 继承; 方法实现仍在
``strategy_trading_api.py``, 本模块只承载公开方法的定义与文档。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

from .akquant import StrategyContext
from .execution.base import AccountSnapshot, PositionDetail
from .strategy_position import Position
from .strategy_trading_api import get_account as _get_account_impl
from .strategy_trading_api import (
    get_available_position as _get_available_position_impl,
)
from .strategy_trading_api import get_holding_bars as _get_holding_bars_impl
from .strategy_trading_api import get_open_orders as _get_open_orders_impl
from .strategy_trading_api import get_position as _get_position_impl
from .strategy_trading_api import get_position_detail as _get_position_detail_impl
from .strategy_trading_api import get_positions as _get_positions_impl
from .utils.price import round_to_tick as _round_to_tick

if TYPE_CHECKING:
    from .strategy import InstrumentSnapshot


class _AccountQueryMixin:
    """持仓/标的/账户/挂单的只读查询 (公开 API 的 mixin 宿主)."""

    if TYPE_CHECKING:
        ctx: Optional[StrategyContext]
        execution: Any
        _instrument_snapshots: Dict[str, InstrumentSnapshot]

        def _resolve_symbol(self, symbol: Optional[str] = None) -> str: ...

    def get_position(self, symbol: Optional[str] = None) -> float:
        """
        获取指定标的的持仓数量.

        Args:
            symbol: 标的代码 (如果不填, 默认使用当前 Bar/Tick 的 symbol)

        Returns:
            float: 持仓数量 (正数为多头, 负数为空头)
        """
        return _get_position_impl(self, symbol)

    def get_available_position(self, symbol: Optional[str] = None) -> float:
        """
        获取指定标的的可用持仓数量 (考虑 T+1 等限制).

        Args:
            symbol: 标的代码 (如果不填, 默认使用当前 Bar/Tick 的 symbol)

        Returns:
            float: 可用持仓数量
        """
        return _get_available_position_impl(self, symbol)

    def get_projected_position(self, symbol: Optional[str] = None) -> float:
        """
        获取指定标的的投影持仓: 已结算持仓叠加在途委托的预期效果.

        含已报未成的委托, 以及本次回调里刚提交的委托, 所以同一回调内连续下单后
        读到的是"仓位最终会落在哪"。回测、模拟盘与实盘柜台口径一致; 实盘柜台下只
        计本策略经本会话报出的委托。

        Args:
            symbol: 标的代码 (如果不填, 默认使用当前 Bar/Tick 的 symbol)

        Returns:
            float: 投影持仓数量 (正数为多头, 负数为空头)
        """
        return float(self.execution.get_projected_position(symbol))

    def get_position_detail(self, symbol: Optional[str] = None) -> PositionDetail:
        """
        获取指定标的的持仓明细.

        比 ``get_position()`` 多出持仓成本、市值、浮动盈亏, 以及多头、空头两边
        各自的数量(``detail.long`` / ``detail.short``)。回测与实盘返回同一个结构;
        拿不到的项为 ``None``: 回测没有今昨仓、冻结量和逐标的保证金, 实盘取决于
        柜台给不给。

        Args:
            symbol: 标的代码 (如果不填, 默认使用当前 Bar/Tick 的 symbol)

        Returns:
            PositionDetail: ``quantity`` / ``available`` 带符号, 与
            ``get_position()`` / ``get_available_position()`` 相同
        """
        return _get_position_detail_impl(self, symbol)

    def get_holding_bars(self, symbol: Optional[str] = None) -> int:
        """
        获取当前持仓持有的 Bar 数量.

        Args:
            symbol: 标的代码 (如果不填, 默认使用当前 Bar/Tick 的 symbol)

        Returns:
            int: 持有的 Bar 数量. 如果未持仓，返回 0.
        """
        return _get_holding_bars_impl(self, symbol)

    @property
    def positions(self) -> Dict[str, float]:
        """所有标的持仓 {symbol: qty}（等同旧 get_positions()）."""
        return _get_positions_impl(self)

    def _set_instrument_snapshots(
        self, snapshots: Dict[str, InstrumentSnapshot]
    ) -> None:
        """设置策略可访问的标的属性快照."""
        self._instrument_snapshots = dict(snapshots)
        # 登记表变了(开跑、实盘运行中新登记合约): 期权定价缓存随之失效
        api = self.__dict__.get("_option_api")
        if api is not None:
            api._invalidate()

    def get_instrument(self, symbol: str) -> InstrumentSnapshot:
        """返回单个标的属性快照."""
        if symbol not in self._instrument_snapshots:
            raise KeyError(self._unknown_instrument_message(symbol))
        return self._instrument_snapshots[symbol]

    def _unknown_instrument_message(self, symbol: str, max_listed: int = 20) -> str:
        """拼出可执行的"标的未登记"报错文案.

        原文案只说 ``Instrument config not found for symbol: X``, 看不出成因。
        实盘最常见的原因是该标的没进 ``run_live(instruments=[...])``——用户会
        误以为是 broker 侧缺配置(实测反馈即如此)。这里补上已登记清单与登记入口。

        单行拼接: ``KeyError`` 的 ``str()`` 会把换行转义成可见的字面量, 多行文案
        在终端里反而更难读。清单按 ``max_listed`` 截断, 避免几百个标的刷屏。
        """
        registered = list(self._instrument_snapshots)
        total = len(registered)
        if total == 0:
            listed = "当前未登记任何标的"
        else:
            head = ", ".join(registered[:max_listed])
            suffix = " ..." if total > max_listed else ""
            listed = f"已登记 {total} 个标的: {head}{suffix}"
        return (
            f"Instrument config not found for symbol: {symbol}; "
            f"{listed}; "
            "登记入口: 回测 run_backtest(config=BacktestConfig("
            "instruments_config=[...])), 实盘 run_live(instruments=[...])"
        )

    def get_instruments(
        self, symbols: Optional[List[str]] = None
    ) -> Dict[str, InstrumentSnapshot]:
        """返回标的属性快照字典."""
        if symbols is None:
            return dict(self._instrument_snapshots)
        return {s: self.get_instrument(s) for s in symbols}

    def get_instrument_field(self, symbol: str, field: str) -> Any:
        """返回标的单个字段值."""
        snapshot = self.get_instrument(symbol)
        if hasattr(snapshot, field):
            return getattr(snapshot, field)
        if field in snapshot.static_attrs:
            return snapshot.static_attrs[field]
        raise KeyError(f"Field '{field}' not found for instrument: {symbol}")

    def get_instrument_config(
        self, symbol: str, fields: Union[str, List[str], None] = None
    ) -> Union[Any, Dict[str, Any], InstrumentSnapshot]:
        """返回标的配置数据."""
        snapshot = self.get_instrument(symbol)
        if fields is None:
            return snapshot
        if isinstance(fields, str):
            return self.get_instrument_field(symbol, fields)
        if isinstance(fields, list):
            return {field: self.get_instrument_field(symbol, field) for field in fields}
        raise TypeError("fields must be str, List[str], or None")

    def round_to_tick(
        self, symbol: str, price: float, direction: str = "nearest"
    ) -> float:
        """把委托价对齐到该标的的最小变动价位.

        框架在下单路径上只做**校验**不做取整(擅自改价会让用户拿到一个自己没
        算过的成交价), 需要对齐时显式调用本方法::

            self.buy(symbol, qty, price=self.round_to_tick(symbol, raw, "down"))

        买单用 ``down``、卖单用 ``up``, 可保证取整不把价格推向不利方向。

        :raises KeyError: 标的未登记(沿用 :meth:`get_instrument` 口径, 不用
            缺省 tick 兜底——猜错 tick 比报错更危险)。
        """
        tick = float(self.get_instrument(symbol).tick_size)
        return _round_to_tick(price, tick, direction)

    def get_open_orders(self, symbol: Optional[str] = None) -> List[Any]:
        """
        获取当前未完成的订单.

        Args:
            symbol: 标的代码 (如果为 None，返回所有标的订单)

        Returns:
            List[Order]: 订单列表
        """
        return _get_open_orders_impl(self, symbol)

    def get_order(self, order_id: str) -> Optional[Any]:
        """
        获取指定订单详情.

        Args:
            order_id: 订单 ID

        Returns:
            Order: 订单对象，如果未找到则返回 None
        """
        # 经执行后端(与 get_position/get_account 一致): 回测 SimExecution→
        # 上下文的订单账本, broker_live BrokerExecution→柜台挂单扫描(否则恒 None)。
        return self.execution.get_order(order_id)

    def get_account(self) -> AccountSnapshot:
        """
        获取账户资金详情快照.

        回测与实盘的键完全一致。三项资金满足
        ``equity == margin + frozen_cash + available_cash``。

        Returns:
            AccountSnapshot: 字典, 包含以下字段:
                - cash: 现金余额 (期货保证金账户下, 开仓不从此扣减保证金,
                  故并非可用于新开仓的资金; 请改用 available_cash)
                - equity: 总权益 (现金 + 持仓市值 + 浮动盈亏)
                - market_value: 持仓总市值 (equity - cash; 实盘柜台直接给出
                  持仓市值时取柜台的值)
                - margin: 持仓占用的保证金 (现金账户里的股票按全额市值计)
                - frozen_cash: 未完成订单冻结的资金 (按委托价估算, 只计会增加
                  占用的订单; 挂着的卖出、平仓单不占资金)
                - available_cash: 可用资金 (equity - margin - frozen_cash), 即还能
                  用于新开仓的资金; 权益不足时为负数
                - unrealized_pnl: 浮动盈亏
                - notional_value: 持仓名义价值

                实盘经柜台交易时, available_cash、market_value、margin、
                frozen_cash、unrealized_pnl 取柜台的值; 柜台不提供的后四项分别
                记 equity - cash、0、0、0。
                - borrowed_cash: 融资负债 (现金为负时)
                - short_market_value: 空头市值
                - maintenance_ratio: 维持担保比例
                - account_mode: 账户模式 ("cash" / "margin")
                - accrued_interest: 累计计提利息
                - daily_interest: 本次结算计提利息 (按两次结算间的自然日天数计提)
                - account_id: 柜台账号。经柜台交易时取柜台账户回报里的账号(CTP
                  的 AccountID 等); 回测与模拟盘为空串。柜台首次回报账户之前
                  (如 on_start 时)也可能是空串
        """
        return _get_account_impl(self)

    def get_trades(self) -> List[Any]:
        """
        获取所有历史成交记录 (Closed Trades).

        Returns:
            List[ClosedTrade]: 已平仓交易列表
        """
        if self.ctx:
            return self.ctx.closed_trades
        return []

    @property
    def position(self) -> Position:
        """
        获取当前处理标的的持仓对象.

        支持常见的策略编写语法:
        if self.position.size == 0:
            ...
        """
        if self.ctx is None:
            raise RuntimeError("Context not ready")

        symbol = self._resolve_symbol(None)
        return Position(self.ctx, symbol, getattr(self, "execution", None))
