from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, Mapping, Optional, Tuple

CN_FUTURES_RULES_VERSION = "2026-12-24"

COMMISSION_TYPES = ("percent", "fixed", "per_unit")


def _normalize_prefix(value: Any, owner: str) -> str:
    prefix = str(value).strip().upper()
    if not prefix:
        raise ValueError(f"{owner}.symbol_prefix must not be empty")
    return prefix


def _normalize_commission_type(value: Any, owner: str) -> str:
    mode = str(value).strip().lower()
    if mode not in COMMISSION_TYPES:
        raise ValueError(
            f"{owner}.commission_type must be one of: {', '.join(COMMISSION_TYPES)}"
        )
    return mode


def _positive_or_none(name: str, value: Optional[float]) -> None:
    if value is not None and float(value) <= 0:
        raise ValueError(f"{name} must be > 0")


@dataclass(frozen=True)
class FuturesInstrumentTemplate:
    """期货品种前缀模板：合约规格、费率与校验开关的默认值."""

    symbol_prefix: str
    multiplier: Optional[float] = None
    margin_ratio: Optional[float] = None
    tick_size: Optional[float] = None
    lot_size: Optional[float] = None
    commission_rate: Optional[float] = None
    commission_type: Optional[str] = None
    enforce_tick_size: Optional[bool] = None
    enforce_lot_size: Optional[bool] = None

    def __post_init__(self) -> None:
        """校验前缀与数值字段."""
        object.__setattr__(
            self,
            "symbol_prefix",
            _normalize_prefix(self.symbol_prefix, "FuturesInstrumentTemplate"),
        )
        for name in ("multiplier", "margin_ratio", "tick_size", "lot_size"):
            _positive_or_none(name, getattr(self, name))
        if self.commission_rate is not None and float(self.commission_rate) < 0:
            raise ValueError("commission_rate must be >= 0")
        if self.commission_type is not None:
            object.__setattr__(
                self,
                "commission_type",
                _normalize_commission_type(
                    self.commission_type, "FuturesInstrumentTemplate"
                ),
            )

    def to_dict(self) -> Dict[str, Any]:
        """序列化为 checkpoint / 审计用字典."""
        return {
            "type": "futures_instrument_template",
            "symbol_prefix": self.symbol_prefix,
            "multiplier": self.multiplier,
            "margin_ratio": self.margin_ratio,
            "tick_size": self.tick_size,
            "lot_size": self.lot_size,
            "commission_rate": self.commission_rate,
            "commission_type": self.commission_type,
            "enforce_tick_size": self.enforce_tick_size,
            "enforce_lot_size": self.enforce_lot_size,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "FuturesInstrumentTemplate":
        """从 ``to_dict`` 结果重建模板."""
        return cls(
            symbol_prefix=str(payload["symbol_prefix"]),
            multiplier=payload.get("multiplier"),
            margin_ratio=payload.get("margin_ratio"),
            tick_size=payload.get("tick_size"),
            lot_size=payload.get("lot_size"),
            commission_rate=payload.get("commission_rate"),
            commission_type=payload.get("commission_type"),
            enforce_tick_size=payload.get("enforce_tick_size"),
            enforce_lot_size=payload.get("enforce_lot_size"),
        )


@dataclass(frozen=True)
class FuturesFeeRule:
    """期货按品种前缀的费率规则.

    ``commission_type`` 决定 ``commission_rate`` 的口径: ``percent`` 按成交额比例;
    ``fixed`` 每笔固定金额; ``per_unit`` 按数量(期货以手计, 即元/手).
    """

    symbol_prefix: str
    commission_rate: float
    commission_type: str = "percent"

    def __post_init__(self) -> None:
        """校验前缀、费率与口径."""
        object.__setattr__(
            self,
            "symbol_prefix",
            _normalize_prefix(self.symbol_prefix, "FuturesFeeRule"),
        )
        if float(self.commission_rate) < 0:
            raise ValueError("commission_rate must be >= 0")
        object.__setattr__(
            self,
            "commission_type",
            _normalize_commission_type(self.commission_type, "FuturesFeeRule"),
        )

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典."""
        return {
            "type": "futures_fee_rule",
            "symbol_prefix": self.symbol_prefix,
            "commission_rate": float(self.commission_rate),
            "commission_type": self.commission_type,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "FuturesFeeRule":
        """从字典重建规则; 旧存档缺 ``commission_type`` 时按 percent 处理."""
        return cls(
            symbol_prefix=str(payload["symbol_prefix"]),
            commission_rate=float(payload["commission_rate"]),
            commission_type=str(payload.get("commission_type", "percent")),
        )


@dataclass(frozen=True)
class FuturesValidationRule:
    """期货按品种前缀的校验开关规则."""

    symbol_prefix: str
    enforce_tick_size: Optional[bool] = None
    enforce_lot_size: Optional[bool] = None

    def __post_init__(self) -> None:
        """校验前缀与开关组合."""
        object.__setattr__(
            self,
            "symbol_prefix",
            _normalize_prefix(self.symbol_prefix, "FuturesValidationRule"),
        )
        if self.enforce_tick_size is None and self.enforce_lot_size is None:
            raise ValueError(
                "must set enforce_tick_size or enforce_lot_size "
                "in FuturesValidationRule"
            )

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典."""
        return {
            "type": "futures_validation_rule",
            "symbol_prefix": self.symbol_prefix,
            "enforce_tick_size": self.enforce_tick_size,
            "enforce_lot_size": self.enforce_lot_size,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "FuturesValidationRule":
        """从字典重建规则."""
        return cls(
            symbol_prefix=str(payload["symbol_prefix"]),
            enforce_tick_size=payload.get("enforce_tick_size"),
            enforce_lot_size=payload.get("enforce_lot_size"),
        )


def _longest_prefix(items: Tuple[Any, ...], symbol_upper: str) -> Optional[Any]:
    best: Optional[Any] = None
    best_len = 0
    for item in items:
        prefix = item.symbol_prefix
        if symbol_upper.startswith(prefix) and len(prefix) > best_len:
            best = item
            best_len = len(prefix)
    return best


@dataclass(frozen=True)
class CNFuturesRules:
    """中国期货规则表：品种前缀模板、费率与校验开关."""

    instrument_templates_by_symbol_prefix: Tuple[FuturesInstrumentTemplate, ...] = ()
    fee_by_symbol_prefix: Tuple[FuturesFeeRule, ...] = ()
    validation_by_symbol_prefix: Tuple[FuturesValidationRule, ...] = ()
    enforce_tick_size: bool = True
    enforce_lot_size: bool = True
    use_china_futures_market: bool = True
    version: str = CN_FUTURES_RULES_VERSION

    def __post_init__(self) -> None:
        """强制转元组并校验各列表内前缀不重复."""
        for name in (
            "instrument_templates_by_symbol_prefix",
            "fee_by_symbol_prefix",
            "validation_by_symbol_prefix",
        ):
            items = tuple(getattr(self, name))
            object.__setattr__(self, name, items)
            seen: Dict[str, int] = {}
            for idx, item in enumerate(items):
                if item.symbol_prefix in seen:
                    raise ValueError(
                        f"{name}[{idx}] duplicates symbol_prefix "
                        f"'{item.symbol_prefix}' already used at "
                        f"{name}[{seen[item.symbol_prefix]}]"
                    )
                seen[item.symbol_prefix] = idx

    def match_template(self, symbol: str) -> Optional[FuturesInstrumentTemplate]:
        """合并最长前缀的模板、费率与校验规则；无任何匹配时返回 None."""
        upper = str(symbol).strip().upper()
        template = _longest_prefix(self.instrument_templates_by_symbol_prefix, upper)
        fee = _longest_prefix(self.fee_by_symbol_prefix, upper)
        validation = _longest_prefix(self.validation_by_symbol_prefix, upper)
        if template is None and fee is None and validation is None:
            return None
        base = template
        if base is None:
            # 模板不存在时取校验/费率规则中前缀更长者(等长优先校验)作为 anchor,
            # 保持"最长前缀"语义; 两者都未命中时前面已返回 None。
            if validation is not None and (
                fee is None or len(validation.symbol_prefix) >= len(fee.symbol_prefix)
            ):
                anchor_prefix = validation.symbol_prefix
            elif fee is not None:
                anchor_prefix = fee.symbol_prefix
            else:
                return None
            base = FuturesInstrumentTemplate(symbol_prefix=anchor_prefix)
        updates: Dict[str, Any] = {}
        if fee is not None:
            updates["commission_rate"] = float(fee.commission_rate)
            updates["commission_type"] = fee.commission_type
        if validation is not None:
            if validation.enforce_tick_size is not None:
                updates["enforce_tick_size"] = validation.enforce_tick_size
            if validation.enforce_lot_size is not None:
                updates["enforce_lot_size"] = validation.enforce_lot_size
        return replace(base, **updates) if updates else base

    def fee_rules_by_prefix(self) -> Dict[str, Tuple[str, float]]:
        """模板费率与前缀费率合并后的前缀费率表（前缀规则覆盖模板）.

        返回 ``{prefix: (commission_type, commission_rate)}``, 模板未设
        ``commission_type`` 时按 ``percent`` 处理。
        """
        merged: Dict[str, Tuple[str, float]] = {}
        for template in self.instrument_templates_by_symbol_prefix:
            if template.commission_rate is not None:
                merged[template.symbol_prefix] = (
                    template.commission_type or "percent",
                    float(template.commission_rate),
                )
        for fee in self.fee_by_symbol_prefix:
            merged[fee.symbol_prefix] = (
                fee.commission_type,
                float(fee.commission_rate),
            )
        return merged

    def validation_rules_by_prefix(
        self,
    ) -> Dict[str, Tuple[Optional[bool], Optional[bool]]]:
        """模板校验开关与前缀校验规则合并后的表（前缀规则覆盖模板）."""
        merged: Dict[str, Tuple[Optional[bool], Optional[bool]]] = {}
        for template in self.instrument_templates_by_symbol_prefix:
            if (
                template.enforce_tick_size is not None
                or template.enforce_lot_size is not None
            ):
                merged[template.symbol_prefix] = (
                    template.enforce_tick_size,
                    template.enforce_lot_size,
                )
        for rule in self.validation_by_symbol_prefix:
            merged[rule.symbol_prefix] = (
                rule.enforce_tick_size,
                rule.enforce_lot_size,
            )
        return merged

    def to_dict(self) -> Dict[str, Any]:
        """序列化为 checkpoint / 审计用字典."""
        return {
            "type": "cn_futures",
            "version": self.version,
            "enforce_tick_size": bool(self.enforce_tick_size),
            "enforce_lot_size": bool(self.enforce_lot_size),
            "use_china_futures_market": bool(self.use_china_futures_market),
            "instrument_templates_by_symbol_prefix": [
                item.to_dict() for item in self.instrument_templates_by_symbol_prefix
            ],
            "fee_by_symbol_prefix": [
                item.to_dict() for item in self.fee_by_symbol_prefix
            ],
            "validation_by_symbol_prefix": [
                item.to_dict() for item in self.validation_by_symbol_prefix
            ],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CNFuturesRules":
        """从 ``to_dict`` 结果重建规则表."""
        return cls(
            instrument_templates_by_symbol_prefix=tuple(
                FuturesInstrumentTemplate.from_dict(item)
                for item in (payload.get("instrument_templates_by_symbol_prefix") or ())
            ),
            fee_by_symbol_prefix=tuple(
                FuturesFeeRule.from_dict(item)
                for item in (payload.get("fee_by_symbol_prefix") or ())
            ),
            validation_by_symbol_prefix=tuple(
                FuturesValidationRule.from_dict(item)
                for item in (payload.get("validation_by_symbol_prefix") or ())
            ),
            enforce_tick_size=bool(payload.get("enforce_tick_size", True)),
            enforce_lot_size=bool(payload.get("enforce_lot_size", True)),
            use_china_futures_market=bool(
                payload.get("use_china_futures_market", True)
            ),
            version=str(payload.get("version", CN_FUTURES_RULES_VERSION)),
        )
