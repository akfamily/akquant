"""品种预设表与解析期展开辅助.

预设只提供该品种的缺省规则；``InstrumentConfig`` 构造期不展开，
由解析器在解析阶段按"显式字段优先于预设"合并。
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, Optional

from .models import UNSET

# 品种预设: asset_type 写预设名时, 展开成底层资产类型并补上该品种的缺省规则。
# 用户显式传入的字段一律优先。Rust 侧只认底层类型。
PRODUCT_PRESETS: Dict[str, Dict[str, Any]] = {
    # 沪深 ETF 期权: 合约单位 10000, 最小变动 0.0001, T+0, 中国单腿保证金
    "ETF_OPTION": {
        "asset_type": "OPTION",
        "multiplier": 10000.0,
        "tick_size": 0.0001,
        "lot_size": 1,
        "sellable_after_days": 0,
        "option_margin_model": "CHINA_SINGLE_LEG",
    },
    # 沪深可转债: 价格按每张(面值 100)计, 1 手 = 10 张, 最小变动 0.001, T+0
    "CONVERTIBLE_BOND": {
        "asset_type": "FUND",
        "multiplier": 1.0,
        "tick_size": 0.001,
        "lot_size": 10,
        "sellable_after_days": 0,
    },
    # 股票型 ETF / LOF: 1 手 = 100 份, 最小变动 0.001, T+1
    "STOCK_ETF": {
        "asset_type": "FUND",
        "multiplier": 1.0,
        "tick_size": 0.001,
        "lot_size": 100,
        "sellable_after_days": 1,
    },
    # 债券 ETF / 黄金 ETF / 跨境 ETF / 货币 ETF: 1 手 = 100 份, 最小变动 0.001, T+0
    "BOND_ETF": {
        "asset_type": "FUND",
        "multiplier": 1.0,
        "tick_size": 0.001,
        "lot_size": 100,
        "sellable_after_days": 0,
    },
    "GOLD_ETF": {
        "asset_type": "FUND",
        "multiplier": 1.0,
        "tick_size": 0.001,
        "lot_size": 100,
        "sellable_after_days": 0,
    },
    "CROSS_BORDER_ETF": {
        "asset_type": "FUND",
        "multiplier": 1.0,
        "tick_size": 0.001,
        "lot_size": 100,
        "sellable_after_days": 0,
    },
    "MONEY_ETF": {
        "asset_type": "FUND",
        "multiplier": 1.0,
        "tick_size": 0.001,
        "lot_size": 100,
        "sellable_after_days": 0,
    },
}


def resolve_product_preset(value: Any) -> Optional[str]:
    """若 value 是品种预设名则返回规范大写名，否则返回 None."""
    if value is None or value is UNSET:
        return None
    raw = value.value if isinstance(value, Enum) else value
    text = str(raw).strip().upper()
    return text if text in PRODUCT_PRESETS else None


def expand_product_preset(name: str) -> Dict[str, Any]:
    """展开品种预设为字段字典；未知预设抛 ValueError."""
    key = str(name).strip().upper()
    preset = PRODUCT_PRESETS.get(key)
    if preset is None:
        available = ", ".join(sorted(PRODUCT_PRESETS))
        raise ValueError(f"Unknown product preset: {name!r}; available: {available}")
    return dict(preset)
