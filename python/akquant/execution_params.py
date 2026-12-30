"""三入口共用的执行参数解析: 费率、印花税、滑点与成交量限制.

``run_backtest``、``run_from_checkpoint`` 与 ``run_live``(paper 会话)的佣金策略、
佣金/过户/最低佣金、印花税(固定税率或按成交日查表)、滑点与成交量限制都由
:func:`resolve_execution_params` 一处解析, 三入口不再各写一套。

优先级(由高到低, 每个字段独立取值)::

    显式入参 > broker_profile 模板 > StrategyConfig > checkpoint 存档 > 默认(零成本)

``run_from_checkpoint`` 继承自存档的 ``broker_profile`` 属于存档层(低于
``StrategyConfig``), 本次显式传入的模板仍在 ``StrategyConfig`` 之上。
``StrategyConfig`` 的数值字段默认是 ``0.0`` 而非 ``None``, 因此传了
``strategy_config`` 就视为该层给出了取值(与 ``run_backtest`` 的既有口径一致)。
"""

from __future__ import annotations

import datetime as dt_module
import logging
import math
from dataclasses import dataclass, field
from typing import (
    Any,
    Dict,
    List,
    Mapping,
    Optional,
    Tuple,
    TypedDict,
    Union,
    cast,
)

import numpy as np
import pandas as pd

from .config import bare_slippage_error
from .rules import BrokerProfile, resolve_broker_profile

#: 解析结果的来源标签(``ExecutionParams.sources`` 的取值)
SOURCE_EXPLICIT = "explicit"
SOURCE_BROKER_PROFILE = "broker_profile"
SOURCE_STRATEGY_CONFIG = "strategy_config"
SOURCE_CHECKPOINT = "checkpoint"
SOURCE_DEFAULT = "default"

#: 来自「本次入参」的来源(续跑时这些字段覆盖存档里的品种级规格)
OVERRIDE_SOURCES = frozenset(
    {SOURCE_EXPLICIT, SOURCE_BROKER_PROFILE, SOURCE_STRATEGY_CONFIG}
)


class CommissionPolicy(TypedDict, total=False):
    """Per-order commission semantics."""

    type: str
    value: float


class SlippagePolicy(TypedDict, total=False):
    """Per-order slippage semantics."""

    type: str
    value: float


SlippageInput = Union[SlippagePolicy, Dict[str, Any], None]


def _normalize_commission_policy(
    commission_policy: Optional[Dict[str, Any]],
    *,
    scope: str,
) -> Optional[Dict[str, Any]]:
    if commission_policy is None:
        return None
    if not isinstance(commission_policy, dict):
        raise TypeError(f"{scope} must be a dict when provided")
    raw_type = str(commission_policy.get("type", "percent")).strip().lower()
    if raw_type not in {"percent", "fixed", "per_unit"}:
        raise ValueError(f"{scope}.type must be one of: percent, fixed, per_unit")
    raw_value = commission_policy.get("value", 0.0)
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        raise ValueError(f"{scope}.value must be a number >= 0") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{scope}.value must be a finite number >= 0")
    return {"type": raw_type, "value": value}


def _normalize_stamp_tax_schedule(
    schedule: Any,
) -> List[Tuple[dt_module.date, float]]:
    """把印花税时间表整理成按生效日升序的 ``(date, 税率)`` 列表.

    每项是 ``(生效日, 税率)``; 生效日接受 ``"YYYY-MM-DD"`` 字符串、``date``、
    ``datetime`` 或 ``pd.Timestamp``。生效日重复、税率为负或不是有限数时报错。
    """
    entries: List[Tuple[dt_module.date, float]] = []
    try:
        items = list(schedule)
    except TypeError:
        raise TypeError(
            "stamp_tax_schedule 应为 (生效日, 税率) 的列表，如 "
            '[("2008-09-19", 0.001), ("2023-08-28", 0.0005)]'
        ) from None
    for item in items:
        try:
            effective, rate = item
            day = pd.Timestamp(effective).date()
            value = float(rate)
        except (TypeError, ValueError):
            raise ValueError(
                f"stamp_tax_schedule 的每一项应为 (生效日, 税率)，收到 {item!r}"
            ) from None
        if pd.isna(pd.Timestamp(effective)) or not np.isfinite(value) or value < 0:
            raise ValueError(
                "stamp_tax_schedule 的生效日须为有效日期、税率须为非负有限数，"
                f"收到 {item!r}"
            )
        entries.append((day, value))
    days = [day for day, _ in entries]
    if len(set(days)) != len(days):
        raise ValueError("stamp_tax_schedule 里有重复的生效日")
    return sorted(entries)


def _normalize_slippage_policy(
    slippage: SlippageInput,
    *,
    logger: Optional[logging.Logger] = None,
    scope: str = "Global",
) -> SlippagePolicy:
    """校验并归一滑点配置.

    ``ticks`` 原样保留, 由引擎按每个成交标的自己的 tick_size 换算(订单级在下单时
    按该标的换算), 不要求组合内各标的 tick_size 相同。
    """
    if slippage is None:
        return {"type": "zero", "value": 0.0}
    if isinstance(slippage, (int, float)):
        raise bare_slippage_error(scope, slippage)
    if not isinstance(slippage, dict):
        raise TypeError(f"{scope} slippage must be a dict when provided")
    raw_type = str(slippage.get("type", "percent")).strip().lower()
    raw_value = slippage.get("value", 0.0)
    if raw_type == "zero":
        return {"type": "zero", "value": 0.0}
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        raise ValueError(f"{scope} slippage.value must be a number >= 0") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{scope} slippage.value must be a finite number >= 0")
    if raw_type in {"percent", "fixed", "ticks"}:
        return {"type": raw_type, "value": value}
    raise ValueError(
        f"{scope} slippage.type must be one of: percent, fixed, ticks, zero"
    )


def _broker_profile_defaults(profile: Optional[BrokerProfile]) -> Dict[str, Any]:
    """把 BrokerProfile 转成默认值字典(仅非 None 字段)."""
    if profile is None:
        return {}
    values = {
        "commission_rate": profile.commission_rate,
        "stamp_tax_rate": profile.stamp_tax_rate,
        "transfer_fee_rate": profile.transfer_fee_rate,
        "stamp_tax_schedule": profile.stamp_tax_schedule or None,
        "min_commission": profile.min_commission,
        "slippage": profile.slippage,
        "volume_limit_pct": profile.volume_limit_pct,
        "lot_size": profile.lot_size,
    }
    return {k: v for k, v in values.items() if v is not None}


def _non_negative_float(name: str, value: Any) -> Optional[float]:
    """显式数值入参校验: 须为有限的非负数(``None`` 原样返回)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} 须为数字, 收到 {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} 须为有限的非负数, 收到 {value!r}")
    return number


@dataclass(frozen=True)
class ExecutionParams:
    """三入口共用的归一执行参数.

    ``slippage`` 恒为归一后的 dict(无滑点时为 ``{"type": "zero", "value": 0.0}``);
    ``explicit_defaults`` 只收本次显式传入的字段, 供 ``InstrumentRuleResolver``
    审计来源; ``sources`` 记录每个字段最终来自哪一层。
    """

    commission_policy: Dict[str, Any] = field(
        default_factory=lambda: {"type": "percent", "value": 0.0}
    )
    commission_rate: float = 0.0
    stamp_tax_rate: float = 0.0
    stamp_tax_schedule: Tuple[Tuple[dt_module.date, float], ...] = ()
    transfer_fee_rate: float = 0.0
    min_commission: float = 0.0
    slippage: Dict[str, Any] = field(
        default_factory=lambda: {"type": "zero", "value": 0.0}
    )
    volume_limit_pct: float = 0.0
    explicit_defaults: Dict[str, Any] = field(default_factory=dict)
    sources: Dict[str, str] = field(default_factory=dict)


def _percent_policy(rate: Any) -> Dict[str, Any]:
    return {"type": "percent", "value": float(rate)}


def resolve_execution_params(
    *,
    commission_policy: Optional[Mapping[str, Any]] = None,
    commission_rate: Any = None,
    stamp_tax_rate: Any = None,
    stamp_tax_schedule: Any = None,
    transfer_fee_rate: Any = None,
    min_commission: Any = None,
    slippage: Any = None,
    volume_limit_pct: Any = None,
    broker_profile: Any = None,
    broker_profile_explicit: bool = True,
    strategy_config: Optional[Any] = None,
    restored: Optional[Mapping[str, Any]] = None,
    logger: Optional[logging.Logger] = None,
    scope: str = "Global",
) -> ExecutionParams:
    """解析佣金、印花税、过户费、最低佣金、滑点与成交量限制.

    :param commission_policy: 显式佣金策略 ``{"type", "value"}``; 优先于
        ``commission_rate``
    :param commission_rate: 显式佣金率(percent)
    :param stamp_tax_rate: 显式固定印花税率; 与 ``stamp_tax_schedule`` 不能同时传
    :param stamp_tax_schedule: 显式印花税时间表 ``[(生效日, 税率), ...]``
    :param transfer_fee_rate: 显式过户费率
    :param min_commission: 显式最低佣金
    :param slippage: 显式滑点策略 dict; 裸数字抛 ``TypeError``
    :param volume_limit_pct: 显式成交量限制比例
    :param broker_profile: ``BrokerProfile`` 对象或内置模板名
    :param broker_profile_explicit: ``False`` 表示模板继承自 checkpoint 存档,
        优先级降到存档层之下(只作存档缺项时的兜底)
    :param strategy_config: ``StrategyConfig``; 读取 commission_policy、
        commission_rate、stamp_tax_rate、stamp_tax_schedule、transfer_fee_rate、
        min_commission、slippage、volume_limit_pct
    :param restored: checkpoint 存档里上次已解析的执行配置
    :param logger: 日志器(保留给滑点归一)
    :param scope: 报错信息里的作用域名
    """
    profile = resolve_broker_profile(broker_profile)
    profile_values = _broker_profile_defaults(profile)
    restored_cfg: Mapping[str, Any] = restored or {}
    cfg = strategy_config

    explicit_rate = _non_negative_float("commission_rate", commission_rate)
    explicit_stamp_rate = _non_negative_float("stamp_tax_rate", stamp_tax_rate)
    explicit_transfer = _non_negative_float("transfer_fee_rate", transfer_fee_rate)
    explicit_min_commission = _non_negative_float("min_commission", min_commission)
    explicit_volume_limit = _non_negative_float("volume_limit_pct", volume_limit_pct)

    # ---- 佣金策略 ----
    resolved_policy: Optional[Dict[str, Any]] = None
    commission_source = SOURCE_DEFAULT
    if commission_policy is not None:
        resolved_policy = _normalize_commission_policy(
            cast(Optional[Dict[str, Any]], commission_policy),
            scope="commission_policy",
        )
        commission_source = SOURCE_EXPLICIT
    elif explicit_rate is not None:
        resolved_policy = _percent_policy(explicit_rate)
        commission_source = SOURCE_EXPLICIT
    elif broker_profile_explicit and profile_values.get("commission_rate") is not None:
        resolved_policy = _percent_policy(profile_values["commission_rate"])
        commission_source = SOURCE_BROKER_PROFILE
    else:
        if cfg is not None:
            cfg_policy = getattr(cfg, "commission_policy", None)
            if cfg_policy is not None:
                resolved_policy = _normalize_commission_policy(
                    cast(Optional[Dict[str, Any]], cfg_policy),
                    scope="strategy_config.commission_policy",
                )
                commission_source = SOURCE_STRATEGY_CONFIG
            elif getattr(cfg, "commission_rate", None) is not None:
                resolved_policy = _percent_policy(getattr(cfg, "commission_rate"))
                commission_source = SOURCE_STRATEGY_CONFIG
        if resolved_policy is None:
            restored_policy = restored_cfg.get("commission_policy")
            if isinstance(restored_policy, Mapping):
                resolved_policy = _normalize_commission_policy(
                    dict(restored_policy), scope="commission_policy"
                )
                commission_source = SOURCE_CHECKPOINT
        if (
            resolved_policy is None
            and not broker_profile_explicit
            and profile_values.get("commission_rate") is not None
        ):
            resolved_policy = _percent_policy(profile_values["commission_rate"])
            commission_source = SOURCE_BROKER_PROFILE
        if resolved_policy is None:
            resolved_policy = _percent_policy(0.0)
            commission_source = SOURCE_DEFAULT
    assert resolved_policy is not None
    commission_rate_value = (
        float(resolved_policy["value"]) if resolved_policy["type"] == "percent" else 0.0
    )

    # ---- 印花税: 时间表与固定税率 ----
    if stamp_tax_schedule is not None and explicit_stamp_rate is not None:
        raise ValueError(
            "stamp_tax_rate 与 stamp_tax_schedule 不能同时传：前者是全程固定"
            "税率，后者按成交日查表，请只保留一个"
        )
    resolved_schedule: List[Tuple[dt_module.date, float]] = []
    stamp_source = SOURCE_DEFAULT
    if stamp_tax_schedule is not None:
        resolved_schedule = _normalize_stamp_tax_schedule(stamp_tax_schedule)
        stamp_source = SOURCE_EXPLICIT
    elif explicit_stamp_rate is not None:
        stamp_source = SOURCE_EXPLICIT
    else:
        schedule_candidate: Any = None
        schedule_source = SOURCE_DEFAULT
        if broker_profile_explicit and profile_values.get("stamp_tax_schedule"):
            schedule_candidate = profile_values["stamp_tax_schedule"]
            schedule_source = SOURCE_BROKER_PROFILE
        elif cfg is not None and getattr(cfg, "stamp_tax_schedule", None):
            schedule_candidate = getattr(cfg, "stamp_tax_schedule")
            schedule_source = SOURCE_STRATEGY_CONFIG
        elif restored_cfg.get("stamp_tax_schedule"):
            schedule_candidate = restored_cfg.get("stamp_tax_schedule")
            schedule_source = SOURCE_CHECKPOINT
        elif (
            not broker_profile_explicit
            and profile_values.get("stamp_tax_schedule")
            and restored_cfg.get("stamp_tax_rate") is None
        ):
            # 继承模板属存档层之下: 存档已给出固定税率时不被模板时间表顶掉
            schedule_candidate = profile_values["stamp_tax_schedule"]
            schedule_source = SOURCE_BROKER_PROFILE
        if schedule_candidate is not None:
            resolved_schedule = _normalize_stamp_tax_schedule(schedule_candidate)
            stamp_source = schedule_source

    if resolved_schedule:
        stamp_tax_rate_value = float(resolved_schedule[-1][1])
    else:
        # 固定税率: 显式 > 显式模板 > strategy_config > 存档 > 继承模板 > 0
        if explicit_stamp_rate is not None:
            stamp_tax_rate_value, stamp_source = explicit_stamp_rate, SOURCE_EXPLICIT
        elif (
            broker_profile_explicit and profile_values.get("stamp_tax_rate") is not None
        ):
            stamp_tax_rate_value = float(profile_values["stamp_tax_rate"])
            stamp_source = SOURCE_BROKER_PROFILE
        elif cfg is not None and getattr(cfg, "stamp_tax_rate", None) is not None:
            stamp_tax_rate_value = float(getattr(cfg, "stamp_tax_rate"))
            stamp_source = SOURCE_STRATEGY_CONFIG
        elif restored_cfg.get("stamp_tax_rate") is not None:
            stamp_tax_rate_value = float(restored_cfg["stamp_tax_rate"])
            stamp_source = SOURCE_CHECKPOINT
        elif (
            not broker_profile_explicit
            and profile_values.get("stamp_tax_rate") is not None
        ):
            stamp_tax_rate_value = float(profile_values["stamp_tax_rate"])
            stamp_source = SOURCE_BROKER_PROFILE
        else:
            stamp_tax_rate_value, stamp_source = 0.0, SOURCE_DEFAULT

    # ---- 过户费与最低佣金 ----
    def _pick_fee(name: str, explicit_value: Optional[float]) -> Tuple[float, str]:
        if explicit_value is not None:
            return explicit_value, SOURCE_EXPLICIT
        if broker_profile_explicit and profile_values.get(name) is not None:
            return float(profile_values[name]), SOURCE_BROKER_PROFILE
        if cfg is not None and getattr(cfg, name, None) is not None:
            return float(getattr(cfg, name)), SOURCE_STRATEGY_CONFIG
        if restored_cfg.get(name) is not None:
            return float(restored_cfg[name]), SOURCE_CHECKPOINT
        if not broker_profile_explicit and profile_values.get(name) is not None:
            return float(profile_values[name]), SOURCE_BROKER_PROFILE
        return 0.0, SOURCE_DEFAULT

    transfer_value, transfer_source = _pick_fee("transfer_fee_rate", explicit_transfer)
    min_commission_value, min_commission_source = _pick_fee(
        "min_commission", explicit_min_commission
    )

    # ---- 滑点 ----
    raw_slippage: Any = None
    slippage_source = SOURCE_DEFAULT
    if slippage is not None:
        raw_slippage, slippage_source = slippage, SOURCE_EXPLICIT
    elif broker_profile_explicit and profile_values.get("slippage") is not None:
        raw_slippage, slippage_source = (
            profile_values["slippage"],
            SOURCE_BROKER_PROFILE,
        )
    elif cfg is not None and getattr(cfg, "slippage", None) is not None:
        raw_slippage, slippage_source = (
            getattr(cfg, "slippage"),
            SOURCE_STRATEGY_CONFIG,
        )
    elif restored_cfg.get("slippage") is not None:
        raw_slippage, slippage_source = (
            restored_cfg.get("slippage"),
            SOURCE_CHECKPOINT,
        )
    elif not broker_profile_explicit and profile_values.get("slippage") is not None:
        raw_slippage, slippage_source = (
            profile_values["slippage"],
            SOURCE_BROKER_PROFILE,
        )
    if isinstance(raw_slippage, Mapping):
        raw_slippage = dict(raw_slippage)
    normalized_slippage = _normalize_slippage_policy(
        raw_slippage, logger=logger, scope=scope
    )

    # ---- 成交量限制 ----
    if explicit_volume_limit is not None:
        volume_limit_value, volume_source = explicit_volume_limit, SOURCE_EXPLICIT
    elif broker_profile_explicit and profile_values.get("volume_limit_pct") is not None:
        volume_limit_value = float(profile_values["volume_limit_pct"])
        volume_source = SOURCE_BROKER_PROFILE
    elif cfg is not None and getattr(cfg, "volume_limit_pct", None) is not None:
        volume_limit_value = float(getattr(cfg, "volume_limit_pct"))
        volume_source = SOURCE_STRATEGY_CONFIG
    elif restored_cfg.get("volume_limit_pct") is not None:
        volume_limit_value = float(restored_cfg["volume_limit_pct"])
        volume_source = SOURCE_CHECKPOINT
    elif (
        not broker_profile_explicit
        and profile_values.get("volume_limit_pct") is not None
    ):
        volume_limit_value = float(profile_values["volume_limit_pct"])
        volume_source = SOURCE_BROKER_PROFILE
    else:
        volume_limit_value, volume_source = 0.0, SOURCE_DEFAULT

    # ---- 显式入参审计(仅本次显式传入的字段) ----
    explicit_defaults: Dict[str, Any] = {}
    if explicit_rate is not None:
        explicit_defaults["commission_rate"] = float(explicit_rate)
    if explicit_min_commission is not None:
        explicit_defaults["min_commission"] = float(explicit_min_commission)
    if explicit_stamp_rate is not None:
        explicit_defaults["stamp_tax_rate"] = float(explicit_stamp_rate)
    if explicit_transfer is not None:
        explicit_defaults["transfer_fee_rate"] = float(explicit_transfer)
    if slippage is not None:
        explicit_defaults["slippage"] = dict(normalized_slippage)
    if explicit_volume_limit is not None:
        explicit_defaults["volume_limit_pct"] = float(explicit_volume_limit)
    if stamp_tax_schedule is not None:
        explicit_defaults["stamp_tax_schedule"] = list(resolved_schedule)

    return ExecutionParams(
        commission_policy=dict(resolved_policy),
        commission_rate=commission_rate_value,
        stamp_tax_rate=float(stamp_tax_rate_value),
        stamp_tax_schedule=tuple(resolved_schedule),
        transfer_fee_rate=float(transfer_value),
        min_commission=float(min_commission_value),
        slippage=dict(normalized_slippage),
        volume_limit_pct=float(volume_limit_value),
        explicit_defaults=explicit_defaults,
        sources={
            "commission_rate": commission_source,
            "stamp_tax_rate": stamp_source,
            "stamp_tax_schedule": stamp_source,
            "transfer_fee_rate": transfer_source,
            "min_commission": min_commission_source,
            "slippage": slippage_source,
            "volume_limit_pct": volume_source,
        },
    )
