"""品种配置的资产类型与默认 tick 辅助（engine 与 _price_limits 共用）.

从 ``backtest/engine.py`` 抽出的小函数与规则来源常量，供涨跌停推导模块引用，
``engine.py`` 仍 re-export 这些名字。
"""

from typing import Any

from ..rules import RuleSource
from ..rules.market import default_tick_size
from ..rules.models import UNSET
from ..rules.presets import expand_product_preset

_EXPLICIT_INSTRUMENT_SOURCES = (
    RuleSource.INSTRUMENT_CONFIG.value,
    RuleSource.INSTRUMENT_OBJECT.value,
)


_EXPLICIT_OR_CHECKPOINT_SOURCES = (
    *_EXPLICIT_INSTRUMENT_SOURCES,
    RuleSource.CHECKPOINT.value,
)


def _effective_asset_type(conf: Any) -> Any:
    """返回品种配置的有效资产类型（预设名展开为底层类型）."""
    preset = getattr(conf, "product_preset", None)
    if preset:
        return expand_product_preset(str(preset)).get("asset_type", UNSET)
    return getattr(conf, "asset_type", UNSET)


def _default_tick_size_for_asset_type(value: Any) -> float:
    """按资产类型给出缺省最小变动价位.

    直接委托 ``rules.market.default_tick_size``:
    基金/ETF/可转债(FUND)是 0.001, 期权(OPTION)是 0.0001, 其余(含类型未知)是 0.01——
    与 Rust 侧 ``Instrument`` 的缺省规则保持同一来源(深交所交易规则 3.3.13 条)。
    这里对无法解析的输入做兜底而不抛错, 因为调用方(尤其是 prebuilt 兜底路径)
    可能传入形态不规范的值, 那种情况下退回股票缺省 0.01 比让快照构建整体失败更安全。
    """
    try:
        return default_tick_size(value)
    except (ValueError, TypeError):
        return 0.01
