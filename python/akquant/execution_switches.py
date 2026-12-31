"""执行开关与逐品种执行覆盖的引擎下发(回测与实盘 paper 共用).

``round_fill_price`` / ``volume_limit_pct`` 两个执行开关在回测(``run_backtest`` /
``run_from_checkpoint``)与实盘 paper(``run_live``)必须走同一套下发口径: 全局值经
:func:`apply_execution_switches`, 品种级覆盖经
:func:`apply_instrument_execution_overrides`。两条入口都从这里下发, 避免只在一条
入口新增开关(见 2026-12-31 开源最佳实践偏离复查 P1)。
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, cast

import pandas as pd

from .order_rules import MarketRulesResolver
from .rules import InstrumentSpec, MarketRulesConfig

#: 回测侧按品种下发的来源: 显式 InstrumentConfig 与从存档继承的规格
#: (续跑不重传配置时 checkpoint 来源同样必须下发, 否则审计生效但引擎丢失覆盖)。
BACKTEST_DISPATCH_SOURCES: Tuple[str, ...] = (
    "instrument_config",
    "checkpoint",
)

#: 实盘侧按品种下发的来源: ``Instrument`` 对象上的显式字段。
LIVE_DISPATCH_SOURCES: Tuple[str, ...] = ("instrument_object",)


def build_instrument_execution_overrides(
    instrument_specs: Mapping[str, InstrumentSpec],
    *,
    dispatch_sources: Sequence[str],
) -> Tuple[Dict[str, bool], Dict[str, float]]:
    """从解析后的 ``InstrumentSpec`` 提取逐品种执行覆盖.

    只收集来源在 ``dispatch_sources`` 内的字段: 未显式设置的品种不下发覆盖,
    在引擎里回落到全局开关。
    """
    allowed = {str(source) for source in dispatch_sources}
    round_fill_overrides: Dict[str, bool] = {}
    volume_limit_overrides: Dict[str, float] = {}
    for symbol, spec in instrument_specs.items():
        if spec.sources.get("round_fill_price") in allowed:
            round_fill_overrides[str(symbol)] = bool(spec.execution.round_fill_price)
        if spec.sources.get("volume_limit_pct") in allowed:
            volume_limit_overrides[str(symbol)] = float(spec.execution.volume_limit_pct)
    return round_fill_overrides, volume_limit_overrides


def apply_instrument_execution_overrides(
    engine: Any,
    instrument_specs: Mapping[str, InstrumentSpec],
    *,
    dispatch_sources: Sequence[str],
) -> None:
    """按品种下发 ``round_fill_price`` / ``volume_limit_pct`` 覆盖(整表替换).

    未覆盖的品种在引擎里回落到全局开关(``set_round_fill_price`` /
    ``set_volume_limit``)。须在执行模式与市场配置之后调用: 重建撮合器会清掉覆盖。
    """
    round_fill_overrides, volume_limit_overrides = build_instrument_execution_overrides(
        instrument_specs, dispatch_sources=dispatch_sources
    )
    cast(Any, engine).set_round_fill_price_overrides(round_fill_overrides)
    cast(Any, engine).set_volume_limit_overrides(volume_limit_overrides)


def apply_execution_switches(
    engine: Any,
    *,
    round_fill_price: bool,
    volume_limit_pct: float,
) -> None:
    """下发全局执行开关: 成交量限制(0 表示不限制)与滑点后成交价取整.

    成交量限制任何解析出来的值都下发, 不能拿默认值当哨兵跳过 (#409)。
    须在执行模式与市场配置之后调用: 重建撮合器会重置这两个开关。
    """
    engine.set_volume_limit(float(volume_limit_pct))
    engine.set_round_fill_price(bool(round_fill_price))


def apply_execution_trade_state_check(
    engine: Any,
    market_rules: Optional[MarketRulesConfig],
    *,
    timezone: str,
) -> None:
    """下发实盘 paper 的执行时交易状态复核(``state_provider_execution_check``).

    回测在启动时按每根 bar 预解析不可交易时间戳下发给引擎(静态表); 实盘行情实时
    到达无法预解析, 改为注册逐 bar 现查回调: 撮合遇到 bar 时按 ``(symbol,
    timestamp_ns)`` 以策略时区的 ``pd.Timestamp`` 调用 ``state_provider``(与回测
    预解析、下单前预检同口径), 不可交易则该根 bar 不撮合该标的在途订单。
    开关关闭时清除回调。
    """
    if market_rules is None or not bool(
        getattr(market_rules, "state_provider_execution_check", False)
    ):
        engine.set_execution_trade_state_check_callback(None)
        return
    resolver = MarketRulesResolver(market_rules)

    def _check(symbol: str, timestamp_ns: int) -> bool:
        local_ts = pd.Timestamp(int(timestamp_ns), unit="ns", tz="UTC").tz_convert(
            timezone
        )
        state = resolver.resolve_trade_state(str(symbol), local_ts)
        return state is not None and not bool(state.tradeable)

    engine.set_execution_trade_state_check_callback(_check)
