"""策略上的期权对象 ``self.option``.

读取合约与持仓, 并对已登记的期权合约计算隐含波动率、Greeks、选合约与 Delta 对冲。
访问器只持有策略的引用: 合约来自 ``Strategy.get_instruments()``, 持仓来自策略当前
的执行后端, 回测、模拟盘与实盘柜台三种运行方式口径一致; 定价只用策略侧按行情维护
的最新价与买一卖一价缓存。

定价一律以远期价格为输入: 标的在登记表里且资产类型为 ``"FUTURES"`` 时视为商品
期权, 取标的期货最新价; 其余(股指、ETF)按同一到期的认购、认沽报价用平价关系反推
(:func:`akquant.option.implied_forward`), 每个到期日单独反推。

原 ``strategy/option.py`` 的实现按职责拆入 ``_option_pricing``（常量与定价辅助）、
``_option_config``（配置属性）、``_option_valuation``（内部定价与缓存）、
``_option_read``（合约/期权链/持仓读取）、``_option_analytics``（Greeks/选合约/对冲）；
``OptionApi`` 继承四个 mixin 并保留 ``__slots__`` / ``__init__``，本模块再导出原有
模块级名字, 导入路径保持不变。
"""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional, Tuple

import pandas as pd

from ._option_analytics import _OptionAnalyticsMixin
from ._option_config import _OptionConfigMixin
from ._option_pricing import (
    _DEFAULT_RATE,
    _FAR_FUTURE,
    _GREEK_NAMES,
    _MODELS,
    _PRICE_SOURCES,
    _PRICE_TOL,
    _SIGMA_HIGH,
    _SIGMA_LOW,
    _aggregate,
    _baw_greeks,
    _ContractPricing,
    _diagnose,
    _expiry_to_date,
    _failed,
    _normalize_option_type,
    _num,
    _raw,
    _sort_key,
    _time_to_expiry,
)
from ._option_read import CHAIN_COLUMNS, _OptionReadMixin
from ._option_valuation import _OptionValuationMixin


class OptionApi(
    _OptionConfigMixin,
    _OptionValuationMixin,
    _OptionReadMixin,
    _OptionAnalyticsMixin,
):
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
        # 开始维护盘口缓存(见 Strategy._last_quotes 与 strategy.events.on_tick_event)。
        getattr(strategy, "_last_quotes", None)


__all__ = [
    "CHAIN_COLUMNS",
    "OptionApi",
    "_ContractPricing",
    "_DEFAULT_RATE",
    "_FAR_FUTURE",
    "_GREEK_NAMES",
    "_MODELS",
    "_PRICE_SOURCES",
    "_PRICE_TOL",
    "_SIGMA_HIGH",
    "_SIGMA_LOW",
    "_aggregate",
    "_baw_greeks",
    "_diagnose",
    "_expiry_to_date",
    "_failed",
    "_normalize_option_type",
    "_num",
    "_raw",
    "_sort_key",
    "_time_to_expiry",
]
