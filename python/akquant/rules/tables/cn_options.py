from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Tuple

CN_OPTIONS_RULES_VERSION = "2026-12-24"


def _check_non_negative(name: str, value: float) -> None:
    if float(value) < 0:
        raise ValueError(f"{name} must be >= 0")


def _normalize_prefix(value: Any, owner: str) -> str:
    prefix = str(value).strip().upper()
    if not prefix:
        raise ValueError(f"{owner}.symbol_prefix must not be empty")
    return prefix


@dataclass(frozen=True)
class OptionsFeeRule:
    """期权按品种前缀的费率规则（元/张）."""

    symbol_prefix: str
    commission_per_contract: float
    exchange_fee_per_contract: float = 1.3
    clearing_fee_per_contract: float = 0.3
    exercise_fee_per_contract: float = 0.6
    sell_open_exempt: bool = True

    def __post_init__(self) -> None:
        """校验前缀与非负费率."""
        object.__setattr__(
            self,
            "symbol_prefix",
            _normalize_prefix(self.symbol_prefix, "OptionsFeeRule"),
        )
        _check_non_negative("commission_per_contract", self.commission_per_contract)
        _check_non_negative("exchange_fee_per_contract", self.exchange_fee_per_contract)
        _check_non_negative("clearing_fee_per_contract", self.clearing_fee_per_contract)
        _check_non_negative("exercise_fee_per_contract", self.exercise_fee_per_contract)

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典."""
        return {
            "type": "options_fee_rule",
            "symbol_prefix": self.symbol_prefix,
            "commission_per_contract": float(self.commission_per_contract),
            "exchange_fee_per_contract": float(self.exchange_fee_per_contract),
            "clearing_fee_per_contract": float(self.clearing_fee_per_contract),
            "exercise_fee_per_contract": float(self.exercise_fee_per_contract),
            "sell_open_exempt": bool(self.sell_open_exempt),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "OptionsFeeRule":
        """从字典重建规则."""
        return cls(
            symbol_prefix=str(payload["symbol_prefix"]),
            commission_per_contract=float(payload["commission_per_contract"]),
            exchange_fee_per_contract=float(
                payload.get("exchange_fee_per_contract", 1.3)
            ),
            clearing_fee_per_contract=float(
                payload.get("clearing_fee_per_contract", 0.3)
            ),
            exercise_fee_per_contract=float(
                payload.get("exercise_fee_per_contract", 0.6)
            ),
            sell_open_exempt=bool(payload.get("sell_open_exempt", True)),
        )


@dataclass(frozen=True)
class CNOptionsRules:
    """中国期权费率表（按张计费）."""

    commission_per_contract: float = 5.0
    exchange_fee_per_contract: float = 1.3
    clearing_fee_per_contract: float = 0.3
    exercise_fee_per_contract: float = 0.6
    sell_open_exempt: bool = True
    fee_by_symbol_prefix: Tuple[OptionsFeeRule, ...] = ()
    use_china_market: bool = True
    version: str = CN_OPTIONS_RULES_VERSION

    def __post_init__(self) -> None:
        """校验非负费率与前缀唯一."""
        object.__setattr__(
            self,
            "fee_by_symbol_prefix",
            tuple(self.fee_by_symbol_prefix),
        )
        _check_non_negative("commission_per_contract", self.commission_per_contract)
        _check_non_negative("exchange_fee_per_contract", self.exchange_fee_per_contract)
        _check_non_negative("clearing_fee_per_contract", self.clearing_fee_per_contract)
        _check_non_negative("exercise_fee_per_contract", self.exercise_fee_per_contract)
        seen: Dict[str, int] = {}
        for idx, rule in enumerate(self.fee_by_symbol_prefix):
            if not isinstance(rule, OptionsFeeRule):
                raise TypeError(
                    f"fee_by_symbol_prefix[{idx}] must be OptionsFeeRule, "
                    f"got {type(rule).__name__}"
                )
            if rule.symbol_prefix in seen:
                raise ValueError(
                    f"fee_by_symbol_prefix[{idx}] duplicates symbol_prefix "
                    f"'{rule.symbol_prefix}' already used at "
                    f"fee_by_symbol_prefix[{seen[rule.symbol_prefix]}]"
                )
            seen[rule.symbol_prefix] = idx

    def to_dict(self) -> Dict[str, Any]:
        """序列化为 checkpoint / 审计用字典."""
        return {
            "type": "cn_options",
            "version": self.version,
            "commission_per_contract": float(self.commission_per_contract),
            "exchange_fee_per_contract": float(self.exchange_fee_per_contract),
            "clearing_fee_per_contract": float(self.clearing_fee_per_contract),
            "exercise_fee_per_contract": float(self.exercise_fee_per_contract),
            "sell_open_exempt": bool(self.sell_open_exempt),
            "use_china_market": bool(self.use_china_market),
            "fee_by_symbol_prefix": [
                rule.to_dict() for rule in self.fee_by_symbol_prefix
            ],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CNOptionsRules":
        """从 ``to_dict`` 结果重建规则表."""
        return cls(
            commission_per_contract=float(payload.get("commission_per_contract", 5.0)),
            exchange_fee_per_contract=float(
                payload.get("exchange_fee_per_contract", 1.3)
            ),
            clearing_fee_per_contract=float(
                payload.get("clearing_fee_per_contract", 0.3)
            ),
            exercise_fee_per_contract=float(
                payload.get("exercise_fee_per_contract", 0.6)
            ),
            sell_open_exempt=bool(payload.get("sell_open_exempt", True)),
            fee_by_symbol_prefix=tuple(
                OptionsFeeRule.from_dict(item)
                for item in (payload.get("fee_by_symbol_prefix") or ())
            ),
            use_china_market=bool(payload.get("use_china_market", True)),
            version=str(payload.get("version", CN_OPTIONS_RULES_VERSION)),
        )
