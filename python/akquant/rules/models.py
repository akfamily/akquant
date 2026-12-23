from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from datetime import date
from enum import Enum
from typing import Any, Callable, Dict, Mapping, Optional, Tuple


class _Unset:
    def __repr__(self) -> str:
        return "UNSET"

    def __reduce__(self) -> Tuple[Callable[[], "_Unset"], Tuple[()]]:
        """pickle/deepcopy 后恢复为模块级 UNSET 单例，保持 ``is UNSET`` 成立."""
        return (_get_unset, ())


def _get_unset() -> _Unset:
    """返回模块级 UNSET 单例，供 pickle/deepcopy 重建时调用."""
    return UNSET


UNSET = _Unset()


class RuleSource(str, Enum):
    """规则值的来源枚举."""

    INSTRUMENT_CONFIG = "instrument_config"
    INSTRUMENT_OBJECT = "instrument_object"
    CHECKPOINT = "checkpoint"
    DAILY_STATE = "daily_state"
    BAR_DATA = "bar_data"
    RULE_TABLE = "rule_table"
    BROKER_PROFILE = "broker_profile"
    STRATEGY_DEFAULT = "strategy_default"
    EXPLICIT_DEFAULT = "explicit_default"
    MARKET_DEFAULT = "market_default"
    TIMEZONE_FALLBACK = "timezone_fallback"
    FRAMEWORK_DEFAULT = "framework_default"
    NONE = "none"


class RuleScope(str, Enum):
    """规则条目的生效范围."""

    MARKET = "market"
    BOARD = "board"
    PRODUCT = "product"
    SYMBOL = "symbol"


@dataclass(frozen=True)
class ValidationFlags:
    """各类校验开关."""

    tick_size: bool = True
    lot_size: bool = True
    price_limit: bool = False


@dataclass(frozen=True)
class InstrumentIdentity:
    """标的身份信息."""

    symbol: str
    asset_type: str
    market: str
    exchange: Optional[str]
    board: Optional[str]
    currency: Optional[str]
    timezone: Optional[str]


@dataclass(frozen=True)
class ContractSpec:
    """合约规格."""

    multiplier: float
    tick_size: float
    lot_size: float
    min_quantity: Optional[float]
    quantity_step: Optional[float]
    expiry_date: Optional[date]
    option: Optional[Mapping[str, Any]]


@dataclass(frozen=True)
class TradingRuleSpec:
    """交易规则规格."""

    sellable_after_days: int
    price_limit_pct: Optional[float]
    margin_ratio: float
    session_template: Optional[str]
    short_selling: bool
    validation: ValidationFlags


@dataclass(frozen=True)
class CostSpec:
    """费用规格."""

    commission_rate: float = 0.0
    min_commission: float = 0.0
    stamp_tax_rate: float = 0.0
    transfer_fee_rate: float = 0.0
    stamp_tax_schedule: Tuple[Tuple[date, float], ...] = ()


@dataclass(frozen=True)
class ExecutionPolicy:
    """执行策略."""

    slippage: Optional[Mapping[str, Any]] = None
    volume_limit_pct: float = 0.0
    round_fill_price: bool = True


@dataclass(frozen=True)
class TradeState:
    """标的在某个交易日的交易状态."""

    tradeable: bool = True
    reason: Optional[str] = None
    board: Optional[str] = None
    status: Optional[str] = None
    price_limit_mode: Optional[str] = None
    price_limit_pct: Optional[float] = None
    limit_up: Optional[float] = None
    limit_down: Optional[float] = None
    margin_ratio: Optional[float] = None
    session_template: Optional[str] = None

    def __post_init__(self) -> None:
        """校验涨跌幅比例非负且非布尔值."""
        if self.price_limit_pct is not None:
            if isinstance(self.price_limit_pct, bool):
                raise ValueError("price_limit_pct must be a number, got bool")
            if float(self.price_limit_pct) < 0:
                raise ValueError(
                    f"price_limit_pct must be >= 0, got {self.price_limit_pct}"
                )


@dataclass(frozen=True)
class InstrumentRule:
    """标的的数量规则."""

    min_quantity: Optional[float] = None
    quantity_step: Optional[float] = None
    sell_odd_lot_exempt: bool = True
    trade_state: Optional[TradeState] = None

    def __post_init__(self) -> None:
        """校验最低数量与步长为正数."""
        for name in ("min_quantity", "quantity_step"):
            value = getattr(self, name)
            if value is not None and float(value) <= 0:
                raise ValueError(f"{name} must be > 0, got {value}")


@dataclass(frozen=True)
class RuleEntry:
    """一条带生效区间的规则条目."""

    scope: RuleScope
    field: str
    value: Any
    effective_from: date
    effective_to: Optional[date]
    rule_id: str


def _plain(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    return value


@dataclass(frozen=True)
class InstrumentSpec:
    """品种级交易规则的完整规格."""

    identity: InstrumentIdentity
    contract: ContractSpec
    trading: TradingRuleSpec
    cost: CostSpec
    execution: ExecutionPolicy
    sources: Mapping[str, str]
    rule_ids: Mapping[str, str]
    rule_version: str

    def to_dict(self) -> Dict[str, Any]:
        """导出为可序列化字典."""
        return {
            "identity": _plain(self.identity),
            "contract": _plain(self.contract),
            "trading": _plain(self.trading),
            "cost": _plain(self.cost),
            "execution": _plain(self.execution),
            "sources": {str(k): str(v) for k, v in self.sources.items()},
            "rule_ids": {str(k): str(v) for k, v in self.rule_ids.items()},
            "rule_version": self.rule_version,
        }
