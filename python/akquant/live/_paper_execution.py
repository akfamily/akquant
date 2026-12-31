"""paper 会话的撮合参数: 费率、滑点、成交量限制.

paper 会话由 akquant 自己撮合, 与回测是同一个撮合器(``SimulatedExecutionClient``),
所以这些参数与 ``run_backtest`` 同名同义, 并由同一个
:func:`akquant.execution_params.resolve_execution_params` 解析; ``broker_live``
由柜台撮合, 成交价、成交量、手续费都来自柜台回报, 传这些参数没有意义, 直接报错。

默认零成本(与回测一致): 不传费率参数、也不传 ``broker_profile`` /
``strategy_config`` 时不收佣金、印花税、过户费, 无最低佣金、无滑点、不限量。
优先级与回测相同: 显式参数 > ``broker_profile`` 模板 > ``strategy_config`` >
默认零成本; 印花税按显式固定税率(不查表) > 模板时间表 > 模板固定税率解析。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, Iterable, Optional, Tuple

from ..execution_params import resolve_execution_params
from ..execution_switches import apply_execution_switches

logger = logging.getLogger(__name__)

#: 只作用于 paper 会话的参数(``broker_live`` 下传任一即报错)
_PAPER_PARAM_NAMES = (
    "commission_policy",
    "commission_rate",
    "stamp_tax_rate",
    "stamp_tax_schedule",
    "transfer_fee_rate",
    "min_commission",
    "slippage",
    "volume_limit_pct",
    "strategy_config",
)

#: 费率类参数: 只有这类参数才要求会话里有股票/基金标的
_FEE_PARAM_NAMES = (
    "commission_policy",
    "commission_rate",
    "stamp_tax_rate",
    "stamp_tax_schedule",
    "transfer_fee_rate",
    "min_commission",
)


@dataclass(frozen=True)
class PaperExecutionParams:
    """归一后的 paper 撮合参数(``broker_live`` 下不生效, 值无意义)."""

    stamp_tax_rate: float = 0.0
    transfer_fee_rate: float = 0.0
    min_commission: float = 0.0
    stamp_tax_schedule: Tuple[Tuple[date, float], ...] = ()
    slippage: Optional[Dict[str, Any]] = None
    volume_limit_pct: float = 0.0
    round_fill_price: bool = False
    commission_policy: Dict[str, Any] = field(
        default_factory=lambda: {"type": "percent", "value": 0.0}
    )


def _asset_name(instrument: Any) -> str:
    from ..backtest.engine import _asset_type_to_upper_name

    return str(_asset_type_to_upper_name(instrument.asset_type))


def resolve_paper_execution_params(
    *,
    trading_mode: str,
    instruments: Iterable[Any],
    broker_profile: Optional[Any] = None,
    commission_policy: Optional[Dict[str, Any]] = None,
    commission_rate: Any = None,
    stamp_tax_rate: Any = None,
    stamp_tax_schedule: Any = None,
    transfer_fee_rate: Any = None,
    min_commission: Any = None,
    slippage: Any = None,
    volume_limit_pct: Any = None,
    strategy_config: Optional[Any] = None,
) -> PaperExecutionParams:
    """校验并归一 paper 撮合参数(连网关之前调用).

    解析委托给 :func:`akquant.execution_params.resolve_execution_params`, 与
    ``run_backtest`` / ``run_from_checkpoint`` 同一套规则。

    :raises ValueError: ``broker_live`` 下传了任一参数; 取值越界; 只有期货/期权
        标的却传了费率参数; 未知 ``broker_profile``; 印花税时间表非法; 固定税率与
        时间表同时传
    :raises TypeError: 数值参数类型错; 滑点给了裸数字; ``broker_profile`` 类型错
    """
    raw: Dict[str, Any] = {
        "commission_policy": commission_policy,
        "commission_rate": commission_rate,
        "stamp_tax_rate": stamp_tax_rate,
        "stamp_tax_schedule": stamp_tax_schedule,
        "transfer_fee_rate": transfer_fee_rate,
        "min_commission": min_commission,
        "slippage": slippage,
        "volume_limit_pct": volume_limit_pct,
        "strategy_config": strategy_config,
    }
    given = [name for name in _PAPER_PARAM_NAMES if raw[name] is not None]
    if trading_mode == "broker_live":
        if given:
            raise ValueError(
                f"run_live({', '.join(given)}=) 只作用于 trading_mode='paper': "
                "broker_live 由柜台撮合, 成交价、成交量与手续费都以柜台回报为准"
            )
        return PaperExecutionParams()

    fee_params_given = any(raw[name] is not None for name in _FEE_PARAM_NAMES)
    instrument_list = list(instruments or [])
    if fee_params_given and instrument_list:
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

    resolved = resolve_execution_params(
        commission_policy=commission_policy,
        commission_rate=commission_rate,
        stamp_tax_rate=stamp_tax_rate,
        stamp_tax_schedule=stamp_tax_schedule,
        transfer_fee_rate=transfer_fee_rate,
        min_commission=min_commission,
        slippage=slippage,
        volume_limit_pct=volume_limit_pct,
        broker_profile=broker_profile,
        broker_profile_explicit=True,
        strategy_config=strategy_config,
        scope="run_live",
    )
    slippage_policy: Optional[Dict[str, Any]] = None
    if resolved.slippage["type"] != "zero" and float(resolved.slippage["value"]) > 0:
        slippage_policy = dict(resolved.slippage)
    return PaperExecutionParams(
        stamp_tax_rate=resolved.stamp_tax_rate,
        transfer_fee_rate=resolved.transfer_fee_rate,
        min_commission=resolved.min_commission,
        stamp_tax_schedule=tuple(resolved.stamp_tax_schedule),
        slippage=slippage_policy,
        volume_limit_pct=resolved.volume_limit_pct,
        round_fill_price=bool(getattr(strategy_config, "round_fill_price", False)),
        commission_policy=dict(resolved.commission_policy),
    )


def apply_paper_execution_params(engine: Any, params: PaperExecutionParams) -> None:
    """把参数下发给引擎(仅 paper).

    须在 ``use_simulated_execution()`` 与 ``use_china_market()`` /
    ``use_china_futures_market()`` 之后调用: 后者会重建市场配置, 先下发会被冲掉。
    即使解析结果为全零也显式下发, 覆盖市场配置自带的默认费率(与回测一致)。
    佣金策略(``percent`` / ``fixed`` / ``per_unit``)经 ``set_stock_fee_policy`` /
    ``set_fund_fee_policy`` 下发, 与回测同一口径。
    """
    policy = params.commission_policy
    commission_type = str(policy.get("type", "percent"))
    commission_value = float(policy.get("value", 0.0))
    engine.set_stock_fee_policy(
        commission_type,
        commission_value,
        params.stamp_tax_rate,
        params.transfer_fee_rate,
        params.min_commission,
    )
    # 基金不收印花税(``FundConfig::default`` 为 0), stamp_tax_rate 不作用于基金
    engine.set_fund_fee_policy(
        commission_type,
        commission_value,
        params.transfer_fee_rate,
        params.min_commission,
    )
    if params.stamp_tax_schedule:
        # 须在 set_stock_fee_policy 之后: 固定费率会清掉时间表
        engine.set_stock_stamp_tax_schedule(
            [(day, rate) for day, rate in params.stamp_tax_schedule]
        )
    if params.slippage is not None and params.slippage["type"] != "zero":
        engine.set_slippage(params.slippage["type"], float(params.slippage["value"]))
    apply_execution_switches(
        engine,
        round_fill_price=params.round_fill_price,
        volume_limit_pct=params.volume_limit_pct,
    )
