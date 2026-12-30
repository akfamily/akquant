from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .tables.cn_stock import CNStockPriceLimitTable

#: A 股证券交易印花税时间表 ``(生效日, 税率)``, 卖出单边征收。2008-09-19 起
#: 卖出单边 0.1%, 2023-08-28 起减半为 0.05%。全框架唯一来源,
#: ``akquant.config.CN_STOCK_STAMP_TAX_SCHEDULE`` 直接重导出它。
CN_STOCK_STAMP_TAX_SCHEDULE: Tuple[Tuple[str, float], ...] = (
    ("2008-09-19", 0.001),
    ("2023-08-28", 0.0005),
)


def _check_non_negative(name: str, value: Optional[float]) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(float(value)) or float(value) < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")


@dataclass(frozen=True)
class BrokerProfile:
    """券商/成本模板：只提供成本与执行默认值，不影响市场制度规则."""

    name: str
    commission_rate: Optional[float] = None
    stamp_tax_rate: Optional[float] = None
    transfer_fee_rate: Optional[float] = None
    stamp_tax_schedule: Tuple[Tuple[str, float], ...] = ()
    min_commission: Optional[float] = None
    slippage: Optional[Mapping[str, Any]] = None
    volume_limit_pct: Optional[float] = None
    lot_size: Optional[int] = None

    def __post_init__(self) -> None:
        """校验模板字段."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("BrokerProfile.name must be a non-empty string")
        _check_non_negative("commission_rate", self.commission_rate)
        _check_non_negative("stamp_tax_rate", self.stamp_tax_rate)
        _check_non_negative("transfer_fee_rate", self.transfer_fee_rate)
        _check_non_negative("min_commission", self.min_commission)
        if self.volume_limit_pct is not None:
            if not 0 <= float(self.volume_limit_pct) <= 1:
                raise ValueError(
                    f"volume_limit_pct must be in [0, 1], got {self.volume_limit_pct!r}"
                )
        if self.lot_size is not None and int(self.lot_size) <= 0:
            raise ValueError("lot_size must be > 0")
        normalized: list[Tuple[str, float]] = []
        for item in self.stamp_tax_schedule:
            day_text, rate = item
            date.fromisoformat(str(day_text))
            _check_non_negative("stamp_tax_schedule rate", rate)
            normalized.append((str(day_text), float(rate)))
        object.__setattr__(self, "stamp_tax_schedule", tuple(normalized))

    def to_dict(self) -> Dict[str, Any]:
        """序列化为 checkpoint / 审计用字典."""
        return {
            "name": self.name,
            "commission_rate": self.commission_rate,
            "stamp_tax_rate": self.stamp_tax_rate,
            "transfer_fee_rate": self.transfer_fee_rate,
            "stamp_tax_schedule": [
                [day, float(rate)] for day, rate in self.stamp_tax_schedule
            ],
            "min_commission": self.min_commission,
            "slippage": dict(self.slippage) if self.slippage is not None else None,
            "volume_limit_pct": self.volume_limit_pct,
            "lot_size": self.lot_size,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BrokerProfile":
        """从 ``to_dict`` 结果重建模板."""
        schedule = tuple(
            (str(item[0]), float(item[1]))
            for item in (payload.get("stamp_tax_schedule") or ())
        )
        return cls(
            name=str(payload["name"]),
            commission_rate=payload.get("commission_rate"),
            stamp_tax_rate=payload.get("stamp_tax_rate"),
            transfer_fee_rate=payload.get("transfer_fee_rate"),
            stamp_tax_schedule=schedule,
            min_commission=payload.get("min_commission"),
            slippage=payload.get("slippage"),
            volume_limit_pct=payload.get("volume_limit_pct"),
            lot_size=payload.get("lot_size"),
        )


BUILTIN_BROKER_PROFILES: Dict[str, BrokerProfile] = {
    "cn_stock_standard": BrokerProfile(
        name="cn_stock_standard",
        commission_rate=0.0003,
        stamp_tax_rate=0.0005,
        transfer_fee_rate=0.00001,
        stamp_tax_schedule=CN_STOCK_STAMP_TAX_SCHEDULE,
        min_commission=5.0,
        slippage={"type": "percent", "value": 0.0002},
        volume_limit_pct=0.2,
        lot_size=100,
    ),
    "cn_stock_t1_low_fee": BrokerProfile(
        name="cn_stock_t1_low_fee",
        commission_rate=0.0002,
        stamp_tax_rate=0.0005,
        transfer_fee_rate=0.000005,
        stamp_tax_schedule=CN_STOCK_STAMP_TAX_SCHEDULE,
        min_commission=3.0,
        slippage={"type": "percent", "value": 0.0001},
        volume_limit_pct=0.25,
        lot_size=100,
    ),
    "cn_stock_sim_high_slippage": BrokerProfile(
        name="cn_stock_sim_high_slippage",
        commission_rate=0.0003,
        stamp_tax_rate=0.0005,
        transfer_fee_rate=0.00001,
        stamp_tax_schedule=CN_STOCK_STAMP_TAX_SCHEDULE,
        min_commission=5.0,
        slippage={"type": "percent", "value": 0.001},
        volume_limit_pct=0.1,
        lot_size=100,
    ),
}


def resolve_broker_profile(profile: Any) -> Optional[BrokerProfile]:
    """把 ``broker_profile`` 入参归一为 ``BrokerProfile`` 对象.

    :param profile: ``None`` / 内置名称 / ``BrokerProfile`` 对象.
    :raises TypeError: 传入字典或其他不支持的类型.
    :raises ValueError: 旧名称或未知名称.
    """
    if profile is None:
        return None
    if isinstance(profile, BrokerProfile):
        return profile
    if isinstance(profile, Mapping):
        raise TypeError(
            "broker_profile 不再接受字典模板；请改传 BrokerProfile(...) 对象或"
            f"内置名称（{', '.join(sorted(BUILTIN_BROKER_PROFILES))}）"
        )
    if isinstance(profile, str):
        key = profile.strip().lower()
        if not key:
            return None
        if key == "cn_stock_miniqmt":
            raise ValueError(
                "broker_profile 'cn_stock_miniqmt' 已改名为 'cn_stock_standard'"
                "（参数不变），请改用新名字"
            )
        if key not in BUILTIN_BROKER_PROFILES:
            available = ", ".join(sorted(BUILTIN_BROKER_PROFILES.keys()))
            raise ValueError(
                f"Unknown broker_profile '{profile}', available profiles: {available}"
            )
        return BUILTIN_BROKER_PROFILES[key]
    raise TypeError(
        "broker_profile must be None, a builtin profile name, or a BrokerProfile "
        f"instance, got {type(profile).__name__}"
    )


@dataclass(frozen=True)
class MarketRulesConfig:
    """运行级市场规则策略与提供者入口，不承载具体品种数值."""

    enforce_tick_size: bool = True
    enforce_lot_size: bool = True
    enforce_price_limit: bool = True
    price_limit_mode: str = "strict"
    price_limit_missing: str = "warn"
    limit_up_key: str = "limit_up"
    limit_down_key: str = "limit_down"
    slippage_price_bounds: str = "limit_only"
    auction_zero_volume: str = "ignore_volume"
    state_provider: Any = None
    state_provider_strict: bool = False
    state_provider_execution_check: bool = False
    rule_tables: Tuple[Any, ...] = ()
    price_limit_table: Any = field(default_factory=CNStockPriceLimitTable)

    def __post_init__(self) -> None:
        """校验枚举、键名与提供者."""
        if self.price_limit_mode not in ("strict", "one_word"):
            raise ValueError(
                "price_limit_mode must be 'strict' or 'one_word', "
                f"got {self.price_limit_mode!r}"
            )
        if self.price_limit_missing not in ("allow", "warn", "error"):
            raise ValueError(
                "price_limit_missing must be 'allow', 'warn' or 'error', "
                f"got {self.price_limit_missing!r}"
            )
        if self.slippage_price_bounds not in ("limit_only", "bar_hl"):
            raise ValueError(
                "slippage_price_bounds must be 'limit_only' or 'bar_hl', "
                f"got {self.slippage_price_bounds!r}"
            )
        if self.auction_zero_volume not in ("ignore_volume", "no_fill"):
            raise ValueError(
                "auction_zero_volume must be 'ignore_volume' or 'no_fill', "
                f"got {self.auction_zero_volume!r}"
            )
        for field_name in ("limit_up_key", "limit_down_key"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if self.state_provider is not None and not callable(self.state_provider):
            raise ValueError("state_provider must be callable or None")
        if not isinstance(self.rule_tables, tuple):
            object.__setattr__(self, "rule_tables", tuple(self.rule_tables))
        for name in (
            "enforce_tick_size",
            "enforce_lot_size",
            "enforce_price_limit",
            "state_provider_strict",
            "state_provider_execution_check",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be bool")

    def policy_dict(self) -> Dict[str, Any]:
        """序列化运行级策略（不含不可序列化的 state_provider）."""
        payload: Dict[str, Any] = {
            "enforce_tick_size": bool(self.enforce_tick_size),
            "enforce_lot_size": bool(self.enforce_lot_size),
            "enforce_price_limit": bool(self.enforce_price_limit),
            "price_limit_mode": self.price_limit_mode,
            "price_limit_missing": self.price_limit_missing,
            "limit_up_key": self.limit_up_key,
            "limit_down_key": self.limit_down_key,
            "slippage_price_bounds": self.slippage_price_bounds,
            "auction_zero_volume": self.auction_zero_volume,
            "state_provider_strict": bool(self.state_provider_strict),
            "state_provider_execution_check": bool(self.state_provider_execution_check),
            "price_limit_table_version": getattr(
                self.price_limit_table, "version", None
            ),
            "rule_tables": [
                table.to_dict()
                for table in self.rule_tables
                if hasattr(table, "to_dict")
            ],
        }
        return payload

    def to_dict(self) -> Dict[str, Any]:
        """完整序列化（当前与 ``policy_dict`` 相同）."""
        return self.policy_dict()

    @classmethod
    def from_policy_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        state_provider: Any = None,
        rule_tables: Optional[Sequence[Any]] = None,
    ) -> "MarketRulesConfig":
        """从 ``policy_dict`` 重建运行级策略."""
        if rule_tables is None:
            raw_tables = payload.get("rule_tables") or ()
            if raw_tables:
                from .tables import rule_table_from_dict

                rule_tables = tuple(rule_table_from_dict(item) for item in raw_tables)
            else:
                rule_tables = ()
        return cls(
            enforce_tick_size=bool(payload.get("enforce_tick_size", True)),
            enforce_lot_size=bool(payload.get("enforce_lot_size", True)),
            enforce_price_limit=bool(payload.get("enforce_price_limit", True)),
            price_limit_mode=str(payload.get("price_limit_mode", "strict")),
            price_limit_missing=str(payload.get("price_limit_missing", "warn")),
            limit_up_key=str(payload.get("limit_up_key", "limit_up")),
            limit_down_key=str(payload.get("limit_down_key", "limit_down")),
            slippage_price_bounds=str(
                payload.get("slippage_price_bounds", "limit_only")
            ),
            auction_zero_volume=str(
                payload.get("auction_zero_volume", "ignore_volume")
            ),
            state_provider=state_provider,
            state_provider_strict=bool(payload.get("state_provider_strict", False)),
            state_provider_execution_check=bool(
                payload.get("state_provider_execution_check", False)
            ),
            rule_tables=tuple(rule_tables),
            price_limit_table=CNStockPriceLimitTable(),
        )


def find_rule_table(market_rules: Optional[MarketRulesConfig], table_type: type) -> Any:
    """返回 ``rule_tables`` 中第一个指定类型的表，没有则返回 ``None``."""
    if market_rules is None:
        return None
    for table in market_rules.rule_tables:
        if isinstance(table, table_type):
            return table
    return None
