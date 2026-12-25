"""品种类型名的归一化(回测、实盘与规则层共用)."""

from typing import Any

# 规范集(文档参考): stock/option/future/fund/bond/index/fx/crypto。
# 别名映射到规范名；规范集外的值原样放行(保持对新品种可扩展)。
_ASSET_TYPE_ALIASES = {
    "opt": "option",
    "stk": "stock",
    "fut": "future",
    "futures": "future",
    "etf": "fund",
}

#: 核心受支持的四种资产类型(小写规范名; 期货固定写作 future).
SUPPORTED_ASSET_TYPES = frozenset({"stock", "future", "fund", "option"})

#: 严格解析后的对外名称: 期货沿用框架其它地方使用的 ``futures``.
_PARSED_NAMES = {
    "stock": "stock",
    "future": "futures",
    "fund": "fund",
    "option": "option",
}


def asset_type_text(value: Any) -> str:
    """把 ``AssetType`` 枚举或字符串归一为小写短名(去掉 ``AssetType.`` 前缀)."""
    if value is None:
        return ""
    if isinstance(value, str):
        text = value.strip()
    else:
        name = getattr(value, "name", None)
        if isinstance(name, str) and name:
            text = name
        else:
            raw = getattr(value, "value", None)
            text = raw if isinstance(raw, str) else str(value)
    return text.strip().rsplit(".", 1)[-1].lower()


def normalize_asset_type(value: Any) -> str:
    """Normalize an asset type to its canonical name; pass unknowns through.

    Canonical names: stock, option, future, fund, bond, index, fx, crypto.
    Unknown values are returned lowercased so new products need no core change.
    """
    text = asset_type_text(value)
    if not text:
        return "stock"
    return _ASSET_TYPE_ALIASES.get(text, text)


def parse_asset_type_name(value: Any) -> str:
    """严格解析资产类型为 ``stock`` / ``futures`` / ``fund`` / ``option``.

    接受字符串或 ``AssetType`` 枚举(含 ``futures`` / ``etf`` / ``opt`` /
    ``stk`` / ``fut`` 等别名)；其他值或未知类型抛 ``ValueError``。
    """
    if not isinstance(value, str):
        from ..akquant import AssetType

        if not isinstance(value, AssetType):
            raise ValueError(f"Unsupported asset_type: {value}")
    name = _PARSED_NAMES.get(normalize_asset_type(value))
    if name is None:
        raise ValueError(f"Unsupported asset_type: {value}")
    return name
