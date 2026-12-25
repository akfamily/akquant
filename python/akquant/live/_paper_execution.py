"""paper 会话的撮合参数: 费率、滑点、成交量限制.

paper 会话由 akquant 自己撮合, 与回测是同一个撮合器(``SimulatedExecutionClient``),
所以这些参数与 ``run_backtest`` 同名同义; ``broker_live`` 由柜台撮合, 成交价、成交量、
手续费都来自柜台回报, 传这些参数没有意义, 直接报错。

默认零成本(与回测一致): 不传费率参数、也不传 ``broker_profile`` 时不收佣金、印花税、
过户费, 无最低佣金、无滑点、不限量。优先级与回测相同: 显式参数 > ``broker_profile``
模板 > 默认零成本; 印花税按显式固定税率(不查表) > 模板时间表 > 模板固定税率解析。
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any, Dict, Iterable, Optional, Tuple

from ..rules import BrokerProfile, resolve_broker_profile

logger = logging.getLogger(__name__)

_FEE_PARAM_NAMES = (
    "commission_rate",
    "stamp_tax_rate",
    "transfer_fee_rate",
    "min_commission",
)


@dataclass(frozen=True)
class PaperExecutionParams:
    """归一后的 paper 撮合参数(``broker_live`` 下不生效, 值无意义)."""

    commission_rate: float = 0.0
    stamp_tax_rate: float = 0.0
    transfer_fee_rate: float = 0.0
    min_commission: float = 0.0
    stamp_tax_schedule: Tuple[Tuple[date, float], ...] = ()
    slippage: Optional[Dict[str, Any]] = None
    volume_limit_pct: float = 0.0


def _non_negative_float(name: str, value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"run_live({name}=) 须为数字, 收到 {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"run_live({name}=) 须为有限的非负数, 收到 {value!r}")
    return number


def _asset_name(instrument: Any) -> str:
    from ..backtest.engine import _asset_type_to_upper_name

    return str(_asset_type_to_upper_name(instrument.asset_type))


def _resolve_slippage(slippage: Any) -> Optional[Dict[str, Any]]:
    """与回测同一套规则归一滑点; ``ticks`` 由引擎按各标的的 tick_size 换算."""
    if slippage is None:
        return None
    from ..backtest.engine import _normalize_slippage_policy

    normalized = _normalize_slippage_policy(
        dict(slippage) if isinstance(slippage, Mapping) else slippage
    )
    return {
        "type": str(normalized.get("type", "zero")),
        "value": float(normalized.get("value", 0.0)),
    }


def _pick(explicit: Optional[float], profile_value: Optional[float]) -> float:
    """显式值优先, 其次模板值, 都没有则零成本."""
    if explicit is not None:
        return explicit
    if profile_value is not None:
        return float(profile_value)
    return 0.0


def _resolve_fees(
    *,
    profile: Optional[BrokerProfile],
    commission_rate: Optional[float],
    stamp_tax_rate: Optional[float],
    transfer_fee_rate: Optional[float],
    min_commission: Optional[float],
) -> Tuple[float, float, float, float, Tuple[Tuple[date, float], ...]]:
    """按 显式 > 模板 > 零成本 解析费率与印花税时间表(与回测同口径)."""
    commission = _pick(
        commission_rate, profile.commission_rate if profile is not None else None
    )
    transfer = _pick(
        transfer_fee_rate, profile.transfer_fee_rate if profile is not None else None
    )
    minimum = _pick(
        min_commission, profile.min_commission if profile is not None else None
    )
    schedule: Tuple[Tuple[date, float], ...] = ()
    profile_schedule = profile.stamp_tax_schedule if profile is not None else ()
    if stamp_tax_rate is None and profile_schedule:
        from ..backtest.engine import _normalize_stamp_tax_schedule

        normalized = _normalize_stamp_tax_schedule(profile_schedule)
        schedule = tuple(normalized)
        stamp = float(normalized[-1][1])
    else:
        stamp = _pick(
            stamp_tax_rate, profile.stamp_tax_rate if profile is not None else None
        )
    return commission, stamp, transfer, minimum, schedule


def resolve_paper_execution_params(
    *,
    trading_mode: str,
    instruments: Iterable[Any],
    broker_profile: Optional[Any] = None,
    commission_rate: Any = None,
    stamp_tax_rate: Any = None,
    transfer_fee_rate: Any = None,
    min_commission: Any = None,
    slippage: Any = None,
    volume_limit_pct: Any = None,
) -> PaperExecutionParams:
    """校验并归一 paper 撮合参数(连网关之前调用).

    :raises ValueError: ``broker_live`` 下传了任一参数; 取值越界; 只有期货/期权
        标的却传了费率参数; 未知 ``broker_profile``; 印花税时间表非法
    :raises TypeError: 数值参数类型错; 滑点给了裸数字; ``broker_profile`` 类型错
    """
    raw = {
        "commission_rate": commission_rate,
        "stamp_tax_rate": stamp_tax_rate,
        "transfer_fee_rate": transfer_fee_rate,
        "min_commission": min_commission,
        "slippage": slippage,
        "volume_limit_pct": volume_limit_pct,
    }
    given = [name for name, value in raw.items() if value is not None]
    if trading_mode == "broker_live":
        if given:
            raise ValueError(
                f"run_live({', '.join(given)}=) 只作用于 trading_mode='paper': "
                "broker_live 由柜台撮合, 成交价、成交量与手续费都以柜台回报为准"
            )
        return PaperExecutionParams()

    profile = resolve_broker_profile(broker_profile)
    explicit: Dict[str, Optional[float]] = {
        name: _non_negative_float(name, raw[name]) for name in _FEE_PARAM_NAMES
    }
    instrument_list = list(instruments or [])
    explicit_fees = any(value is not None for value in explicit.values())
    if explicit_fees and instrument_list:
        asset_names = {_asset_name(inst) for inst in instrument_list}
        if not asset_names & {"STOCK", "FUND"}:
            raise ValueError(
                "run_live 的费率参数只作用于股票与基金标的, 本次会话没有这类标的; "
                "期货/期权 paper 会话沿用默认费率"
            )
        others = sorted(asset_names - {"STOCK", "FUND"})
        if others:
            logger.warning(
                "run_live 的费率参数只作用于股票与基金标的, %s 标的沿用默认费率",
                "/".join(others),
            )

    commission, stamp, transfer, minimum, schedule = _resolve_fees(
        profile=profile,
        commission_rate=explicit["commission_rate"],
        stamp_tax_rate=explicit["stamp_tax_rate"],
        transfer_fee_rate=explicit["transfer_fee_rate"],
        min_commission=explicit["min_commission"],
    )
    raw_slippage = slippage
    if raw_slippage is None and profile is not None:
        raw_slippage = profile.slippage
    volume_limit = _pick(
        _non_negative_float("volume_limit_pct", volume_limit_pct),
        profile.volume_limit_pct if profile is not None else None,
    )
    params = PaperExecutionParams(
        commission_rate=commission,
        stamp_tax_rate=stamp,
        transfer_fee_rate=transfer,
        min_commission=minimum,
        stamp_tax_schedule=schedule,
        slippage=_resolve_slippage(raw_slippage),
        volume_limit_pct=volume_limit,
    )
    return params


def apply_paper_execution_params(engine: Any, params: PaperExecutionParams) -> None:
    """把参数下发给引擎(仅 paper).

    须在 ``use_simulated_execution()`` 与 ``use_china_market()`` /
    ``use_china_futures_market()`` 之后调用: 后者会重建市场配置, 先下发会被冲掉。
    即使解析结果为全零也显式下发, 覆盖市场配置自带的默认费率(与回测一致)。
    """
    if hasattr(engine, "set_stock_fee_rules"):
        engine.set_stock_fee_rules(
            params.commission_rate,
            params.stamp_tax_rate,
            params.transfer_fee_rate,
            params.min_commission,
        )
    if hasattr(engine, "set_fund_fee_rules"):
        # 基金不收印花税(``FundConfig::default`` 为 0), stamp_tax_rate 不作用于基金
        engine.set_fund_fee_rules(
            params.commission_rate,
            params.transfer_fee_rate,
            params.min_commission,
        )
    if params.stamp_tax_schedule and hasattr(engine, "set_stock_stamp_tax_schedule"):
        # 须在 set_stock_fee_rules 之后: 固定费率会清掉时间表
        engine.set_stock_stamp_tax_schedule(
            [(day, rate) for day, rate in params.stamp_tax_schedule]
        )
    if (
        params.slippage is not None
        and params.slippage["type"] != "zero"
        and hasattr(engine, "set_slippage")
    ):
        engine.set_slippage(params.slippage["type"], float(params.slippage["value"]))
    if hasattr(engine, "set_volume_limit"):
        engine.set_volume_limit(params.volume_limit_pct)
