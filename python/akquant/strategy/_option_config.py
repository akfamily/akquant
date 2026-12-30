"""期权入口的配置属性 mixin.

从 ``strategy/option.py`` 拆出 ``rate`` / ``price_source`` / ``model`` /
``refresh_interval`` 四个可写属性(写入后令缓存失效)与 ``_invalidate``,
由 :class:`OptionApi` 继承。
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, Literal, Optional, Tuple

import pandas as pd

from ._option_pricing import _MODELS, _PRICE_SOURCES, _ContractPricing


class _OptionConfigMixin:
    """期权入口的配置属性(由 OptionApi 继承)."""

    __slots__ = ()

    if TYPE_CHECKING:
        _rate: float
        _price_source: str
        _model: Literal["black76", "baw"]
        _refresh_interval: float
        _cache: Dict[str, _ContractPricing]
        _cache_key: Optional[Tuple[str, float, str]]
        _cache_time: Optional[pd.Timestamp]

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
        self._rate = rate  # type: ignore[misc]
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
        self._price_source = text  # type: ignore[misc]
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
        self._model = "black76" if text == "black76" else "baw"  # type: ignore[misc]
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
        self._refresh_interval = seconds  # type: ignore[misc]
        self._invalidate()

    def _invalidate(self) -> None:
        """丢弃已缓存的整批定价结果."""
        self._cache = {}  # type: ignore[misc]
        self._cache_key = None  # type: ignore[misc]
        self._cache_time = None  # type: ignore[misc]
