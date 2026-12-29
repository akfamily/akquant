"""策略账户读数、成本配置与运行开关属性 mixin.

从 ``strategy.py`` 拆出, 由 :class:`akquant.strategy.Strategy` 继承; 实现仍在
``strategy_trading_api.py`` / ``strategy_cost_config.py`` 等模块, 本模块只承载
公开属性的定义、文档与 setter。

注意: ``run_info`` 属性留在 ``Strategy`` 本体——``Strategy.__init_subclass__``
会沿 MRO 校验它的首个定义者必须是 ``Strategy``, 子类或混入类定义同名属性即报错。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, cast

from .strategy_cost_config import (
    get_commission_policy as _get_commission_policy_impl,
)
from .strategy_cost_config import (
    get_commission_rate as _get_commission_rate_impl,
)
from .strategy_cost_config import get_lot_size as _get_lot_size_impl
from .strategy_cost_config import (
    get_min_commission as _get_min_commission_impl,
)
from .strategy_cost_config import (
    get_stamp_tax_rate as _get_stamp_tax_rate_impl,
)
from .strategy_cost_config import (
    get_transfer_fee_rate as _get_transfer_fee_rate_impl,
)
from .strategy_cost_config import (
    inject_cost_config as _inject_cost_config_impl,
)
from .strategy_cost_config import (
    set_commission_policy as _set_commission_policy_impl,
)
from .strategy_cost_config import (
    set_commission_rate as _set_commission_rate_impl,
)
from .strategy_cost_config import set_lot_size as _set_lot_size_impl
from .strategy_cost_config import (
    set_min_commission as _set_min_commission_impl,
)
from .strategy_cost_config import (
    set_stamp_tax_rate as _set_stamp_tax_rate_impl,
)
from .strategy_cost_config import (
    set_transfer_fee_rate as _set_transfer_fee_rate_impl,
)
from .strategy_trading_api import get_buying_power as _get_buying_power_impl
from .strategy_trading_api import get_cash as _get_cash_impl
from .strategy_trading_api import get_portfolio_value as _get_portfolio_value_impl

if TYPE_CHECKING:
    from .strategy_drawing import DrawingApi
    from .strategy_option import OptionApi
    from .strategy_stats import StrategyStats


class _RuntimePropsMixin:
    """账户读数、成本/手数配置、绘图/期权入口与运行开关 (公开 API 的 mixin 宿主)."""

    @property
    def cash(self) -> float:
        """当前可用现金（等同旧 get_cash()）."""
        return _get_cash_impl(self)

    @property
    def buying_power(self) -> float:
        """可用买入力（含本回调已提交卖单的预期回笼；用于卖出后为买单定量）."""
        return _get_buying_power_impl(self)

    @property
    def equity(self) -> float:
        """当前账户总权益（现金 + 持仓市值，权威只读；等同旧 get_portfolio_value()）."""
        return _get_portfolio_value_impl(self)

    @property
    def stats(self) -> "StrategyStats":
        """运行时绩效统计快照（口径同 ``result.metrics``）."""
        from .strategy_stats import build_strategy_stats

        return build_strategy_stats(self)

    @property
    def draw(self) -> "DrawingApi":
        """在 K 线上画线/框/标注/折线/斐波那契/表格，见 ``akquant.strategy_drawing``."""
        api = getattr(self, "_drawing_api", None)
        if api is None:
            from .strategy_drawing import DrawingApi

            api = DrawingApi(self)
            self._drawing_api = api
        return api

    @property
    def option(self) -> "OptionApi":
        """期权入口(合约、期权链、持仓、距到期天数、定价与对冲).

        实现见 ``strategy_option``.
        """
        api = getattr(self, "_option_api", None)
        if api is None:
            from .strategy_option import OptionApi

            api = OptionApi(self)
            self._option_api = api
        return api

    def _inject_cost_config(
        self,
        *,
        commission_policy: Optional[Dict[str, Any]] = None,
        min_commission: Optional[float] = None,
        stamp_tax_rate: Optional[float] = None,
        stamp_tax_schedule: Any = None,
        transfer_fee_rate: Optional[float] = None,
        lot_size: Any = None,
    ) -> None:
        """框架内部写入成本/手数配置(绕过费率只读 setter)。None 表示不覆盖既有值."""
        _inject_cost_config_impl(
            self,
            commission_policy=commission_policy,
            min_commission=min_commission,
            stamp_tax_rate=stamp_tax_rate,
            stamp_tax_schedule=stamp_tax_schedule,
            transfer_fee_rate=transfer_fee_rate,
            lot_size=lot_size,
        )

    @property
    def commission_policy(self) -> Dict[str, Any]:
        """佣金策略(只读; type: percent/fixed/per_unit).

        经 run_backtest/BacktestConfig 配置。
        """
        return _get_commission_policy_impl(self)

    @commission_policy.setter
    def commission_policy(self, value: Any) -> None:
        _set_commission_policy_impl(self, value)

    @property
    def commission_rate(self) -> float:
        """佣金率只读视图(percent 策略取 value, 否则 0.0).

        写请用 run_backtest(commission_rate=)。
        """
        return _get_commission_rate_impl(self)

    @commission_rate.setter
    def commission_rate(self, value: Any) -> None:
        _set_commission_rate_impl(self, value)

    @property
    def min_commission(self) -> float:
        """最低佣金(只读)。经 run_backtest(min_commission=)/BacktestConfig 配置."""
        return _get_min_commission_impl(self)

    @min_commission.setter
    def min_commission(self, value: Any) -> None:
        _set_min_commission_impl(self, value)

    @property
    def stamp_tax_rate(self) -> float:
        """印花税率(只读; 卖出侧).

        经 run_backtest(stamp_tax_rate=)/BacktestConfig 或
        StrategyConfig(stamp_tax_schedule=..., stamp_tax_rate=...) 配置。按时间表
        查表时返回**当前 bar 成交日**适用的税率; 还没有 bar(如 ``on_start``)时
        返回时间表最新一档。
        """
        return _get_stamp_tax_rate_impl(self)

    @stamp_tax_rate.setter
    def stamp_tax_rate(self, value: Any) -> None:
        _set_stamp_tax_rate_impl(self, value)

    @property
    def transfer_fee_rate(self) -> float:
        """过户费率(只读)。经 run_backtest(transfer_fee_rate=)/BacktestConfig 配置."""
        return _get_transfer_fee_rate_impl(self)

    @transfer_fee_rate.setter
    def transfer_fee_rate(self, value: Any) -> None:
        _set_transfer_fee_rate_impl(self, value)

    @property
    def lot_size(self) -> Any:
        """最小交易单位(可写; int 或 Dict[str, int])。默认 1(美股/加密), A股设 100."""
        return _get_lot_size_impl(self)

    @lot_size.setter
    def lot_size(self, value: Any) -> None:
        _set_lot_size_impl(self, value)

    @property
    def freq(self) -> Optional[str]:
        """数据周期(只读; 如 ``"1min"`` / ``"5min"`` / ``"1d"``).

        回测侧由 ``run_backtest(freq=)`` 设置, 实盘侧由行情网关回填
        (klinedata 把自己的 ``period="M1"`` 转成 ``"1min"`` 注入, 表示统一用
        回测侧口径, 策略代码无需按 broker 分支)。

        **拿不到周期时为 ``None``**, 常见于: 纯 bar 回测未传 ``freq``、CTP 等
        只有逐笔源的网关、trader-only broker(无行情通道)。此时**不从数据推断**
        —— 相邻 bar 的时间戳差会被停牌、跨日、午休误导, 而一个错误的周期比
        没有周期更危险(按周期折年化会静默错一个数量级)。请显式处理 ``None``。

        :return: 周期字符串, 未知时 ``None``
        """
        return cast(Optional[str], getattr(self, "_framework_freq", None))

    @freq.setter
    def freq(self, value: Any) -> None:
        raise AttributeError(
            "freq 是只读属性(数据粒度由数据源决定, 策略改它不会真的改变粒度): "
            "回测请用 run_backtest(freq='1min'), "
            "实盘请用 run_live(gateway_options={'period': 'M1'})。"
        )

    @property
    def is_live(self) -> bool:
        """当前是否处在实盘会话里(只读), 供回测与实盘共用的策略代码分支.

        ``run_live`` 启动的会话里为 ``True``: 模拟盘(``trading_mode="paper"``, 含回放
        行情 ``broker="replay"``)与经柜台交易(``trading_mode="broker_live"``)都算, 不
        区分两者。``run_backtest``、``run_grid_search``、``run_walk_forward``、
        ``run_from_checkpoint`` 里为 ``False``。

        - 从 ``on_start`` 起就是本次运行的值, 直到 ``on_stop`` 结束(实盘会话的
          ``on_stop`` 里仍为 ``True``); 主策略、各槽位策略与指标脚本一致。函数式策略用
          ``ctx.is_live``, ``initialize`` 里也可读。
        - 策略类的 ``__init__`` 里还没交给运行入口, 为 ``False``; ``run_live`` 返回后
          恢复为 ``False``。
        - 不随 pickle 保存: 恢复出来的实例为 ``False``, 直到再次交给 ``run_live``。

        典型用法是包住只能在实盘会话里调用的接口, 如 ``replace_history``::

            if self.is_live:
                self.replace_history(new_history)

        :return: 实盘会话里为 ``True``, 否则为 ``False``
        """
        return bool(getattr(self, "_framework_is_live", False))

    @is_live.setter
    def is_live(self, value: Any) -> None:
        raise AttributeError(
            "is_live 是只读属性: 由运行入口决定(run_live 的会话里为 True, 回测为 "
            "False), 不能赋值; 策略自己的标记请换一个属性名"
        )
