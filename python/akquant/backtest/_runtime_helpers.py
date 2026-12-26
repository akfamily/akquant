"""回测运行期的选项解析与告警辅助.

从 :mod:`akquant.backtest.engine` 抽出的运行期辅助：预热深度推导、起始时刻与
首个交易日解析、分析器插件归一化、品种配置未匹配/模拟 tick 告警，以及按
``InstrumentConfig`` 解析规则规格（含运行级默认回退）。``engine`` 继续以原名
导出这些符号，外部导入与行为不变。
"""

import datetime as dt_module
import logging
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import pandas as pd

from ..analyzer_plugin import AnalyzerPlugin
from ..rules.models import UNSET, InstrumentSpec, RuleSource
from ..rules.resolver import InstrumentRuleResolver
from ..strategy import Strategy
from ..strategy_framework_hooks import _strategy_overrides_callback
from ..utils.inspector import infer_warmup_period
from ._date_rewrite import (
    _boundary_timestamp_to_utc_ns,
    _parse_runtime_boundary_timestamp,
)
from ._session_helpers import DEFAULT_TIMEZONE


def _should_prepare_precomputed_indicators(strategy_instance: Strategy) -> bool:
    """是否真的声明过向量化预计算指标 —— 没有就跳过整段数据准备."""
    return bool(getattr(strategy_instance, "_precomputed_indicators", None))


def _resolve_incremental_indicator_warmup_depth(strategy_instance: Strategy) -> int:
    """提取增量指标注册中声明的最大历史预热深度."""
    registrations = getattr(strategy_instance, "_incremental_indicators", {}) or {}
    max_warmup = 0
    for item in registrations.values():
        warmup_bars = 0
        if hasattr(item, "warmup_bars"):
            warmup_bars = int(getattr(item, "warmup_bars", 0) or 0)
        elif isinstance(item, dict):
            warmup_bars = int(item.get("warmup_bars", 0) or 0)
        if warmup_bars > max_warmup:
            max_warmup = warmup_bars
    return max_warmup


def _resolve_runtime_warmup_depth(
    strategy_instance: Strategy,
    history_depth: int,
    warmup_period: int,
    logger: Any,
) -> tuple[int, int]:
    """Resolve final warmup and effective history depth after strategy setup."""
    strategy_warmup = getattr(strategy_instance, "warmup_period", 0)

    inferred_warmup = 0
    try:
        inferred_warmup = infer_warmup_period(type(strategy_instance))
        if inferred_warmup > 0:
            logger.info(f"Auto-inferred warmup period: {inferred_warmup}")
    except Exception as exc:
        logger.debug(f"Failed to infer warmup period: {exc}")

    final_warmup = max(strategy_warmup, inferred_warmup, warmup_period)
    strategy_instance.warmup_period = final_warmup
    effective_depth = max(final_warmup, history_depth)
    return final_warmup, effective_depth


def _to_active_start_time_ns(
    start_time: Optional[Union[str, Any]],
    timezone: str,
) -> Optional[int]:
    """Normalize an optional active start time to UTC nanoseconds."""
    if start_time is None:
        return None
    return _boundary_timestamp_to_utc_ns(start_time, timezone)


def _resolve_first_trading_date(
    start_time: Optional[Union[str, Any]],
    timezone: Optional[str],
    data_map: Optional[Mapping[str, Any]] = None,
    fallback: Optional[dt_module.date] = None,
) -> Optional[dt_module.date]:
    """确定本次运行的首个交易日, 供规则表按生效日期查询.

    优先级: 显式 ``start_time``（按配置时区解释）> 已加载数据中最早的时间戳
    （换算到配置时区）> ``fallback``（续跑时存档的交易日）。数据为空且无
    ``start_time`` 时返回 ``fallback``（默认 ``None``）。
    """
    tz = timezone or DEFAULT_TIMEZONE
    if start_time is not None:
        try:
            return _parse_runtime_boundary_timestamp(start_time, tz).date()
        except (TypeError, ValueError):
            pass
    earliest: Optional[pd.Timestamp] = None
    if data_map:
        for frame in data_map.values():
            if not isinstance(frame, pd.DataFrame) or frame.empty:
                continue
            stamp: Any = None
            if isinstance(frame.index, pd.DatetimeIndex) and len(frame.index):
                stamp = frame.index.min()
            else:
                for col in ("timestamp", "date", "datetime"):
                    if col in frame.columns:
                        parsed = pd.to_datetime(frame[col], errors="coerce").dropna()
                        if len(parsed):
                            stamp = parsed.min()
                        break
            if stamp is None:
                continue
            ts = pd.Timestamp(stamp)
            if ts is pd.NaT or pd.isna(ts):
                continue
            if ts.tzinfo is not None:
                ts = ts.tz_convert(tz)
            if earliest is None or ts < earliest:
                earliest = ts
    if earliest is not None:
        return earliest.date()
    return fallback


def _coerce_analyzer_plugins(
    analyzer_plugins: Optional[Sequence[AnalyzerPlugin]],
) -> List[AnalyzerPlugin]:
    if analyzer_plugins is None:
        return []
    if not isinstance(analyzer_plugins, (list, tuple)):
        raise TypeError("analyzer_plugins must be a list/tuple of analyzer plugins")
    normalized: List[AnalyzerPlugin] = []
    for plugin in analyzer_plugins:
        if not hasattr(plugin, "name"):
            raise TypeError("analyzer plugin must have 'name' attribute")
        if not hasattr(plugin, "on_start") or not callable(getattr(plugin, "on_start")):
            raise TypeError("analyzer plugin must implement on_start(context)")
        if not hasattr(plugin, "on_bar") or not callable(getattr(plugin, "on_bar")):
            raise TypeError("analyzer plugin must implement on_bar(context)")
        if not hasattr(plugin, "on_trade") or not callable(getattr(plugin, "on_trade")):
            raise TypeError("analyzer plugin must implement on_trade(context)")
        if not hasattr(plugin, "on_finish") or not callable(
            getattr(plugin, "on_finish")
        ):
            raise TypeError("analyzer plugin must implement on_finish(context)")
        normalized.append(plugin)
    return normalized


def _warn_unmatched_instrument_config(
    config: Any, data_map_for_indicators: Dict[str, Any], logger: logging.Logger
) -> None:
    """``instruments_config`` 配了、但数据里没有这个 symbol 时点名告警.

    合约快照与撮合层的合约表都按**数据里实际出现的** symbol 建，配错 symbol 的
    条目会被完全静默丢弃，该标的回退到默认合约参数。最典型的撞法是数据用去后缀
    写法（``600487``）而配置写带后缀（``600487.SH``）：实测 ``lot_size`` 从配置的
    100 变回默认 **1.0**（``tick_size`` 恰好与股票默认值相同，唯一露马脚的就是
    ``lot_size``），A 股下单数量随之不再整百，而用户以为配置已生效。

    与运行前那三个集合（``filtered_out_symbols`` 主动排除 / ``symbol_data_missing``
    白名单里有但数据没有 / adapter 泄漏）都不相交：这里比的是「配置 vs 数据」，
    与 ``symbols`` 白名单无关，故不受 ``symbols_explicit`` 约束。

    :param config: 回测配置（``None`` 或无 ``instruments_config`` 时直接返回）。
    :param data_map_for_indicators: 数据里实际出现的标的映射；为空说明走的是
        ``DataFeed`` 对象输入（只写不读、Python 无从枚举），此时跳过检查。
    :param logger: 调用方的 logger（与本模块其余 ``_warn_*`` helper 一致，
        本模块没有模块级 logger）。
    """
    if not data_map_for_indicators or not config or not config.instruments_config:
        return
    configured: set[str]
    if isinstance(config.instruments_config, list):
        configured = {
            text
            for conf_item in config.instruments_config
            if (text := str(getattr(conf_item, "symbol", "") or "").strip())
        }
    elif isinstance(config.instruments_config, dict):
        configured = {
            text for key in config.instruments_config if (text := str(key).strip())
        }
    else:
        return
    unmatched = sorted(configured - set(data_map_for_indicators.keys()))
    if not unmatched:
        return
    logger.warning(
        "instruments_config 配置了 %d 个数据里不存在的标的: %s —— 这些配置会被静默"
        "丢弃, 对应标的按**默认**合约参数撮合(如 lot_size 回退为 1, A 股下单数量将"
        "不再整百)。请核对配置里的 symbol 与数据里的写法是否一致(常见分歧: 带 "
        ".SH/.SZ 后缀 vs 去后缀的纯数字)。数据里实际出现的标的: %s",
        len(unmatched),
        ", ".join(unmatched),
        ", ".join(sorted(data_map_for_indicators.keys())[:20]),
    )


def _warn_on_tick_never_fired(
    strategies: Sequence[Any], logger: logging.Logger
) -> None:
    """回测结束时: 覆写了 on_tick 却一个 tick 都没收到的策略, 各告警一次.

    只有 K 线的回测里 on_tick 不会触发, 且此前没有任何提示(写在 on_tick 里的
    逻辑整段不执行)。放在回测结束时判断, 对所有输入形态都成立。
    """
    for strategy in strategies:
        # 函数式策略的包装类无条件定义了全部回调转发方法, 按类比较恒为"已覆写";
        # 这里按用户是否真的提供了 on_tick 判断。
        if not _strategy_overrides_callback(strategy, "on_tick"):
            continue
        if strategy._framework_tick_seen:
            continue
        logger.warning(
            "策略 %s 覆写了 on_tick, 但整场回测没有收到任何 tick, on_tick 一次都没有"
            "执行。数据只有 K 线时可传 run_backtest(simulate_ticks=True), 用每根 K 线"
            "模拟四个 tick 驱动 on_tick",
            type(strategy).__name__,
        )


def _reject_simulated_tick_checkpoint(strategy_instance: Any) -> None:
    """存档来自 simulate_ticks=True 的回测时拒绝续跑.

    续跑段不生成模拟 tick: on_tick 不再触发, 第一段在模拟 tick 上挂的单会被
    K 线撮合, 结果与一次跑完不同, 所以直接报错而不是静默改变语义。
    """
    restored = [strategy_instance]
    slot_strategies = getattr(strategy_instance, "_slot_strategies", None)
    if isinstance(slot_strategies, dict):
        restored.extend(slot_strategies.values())
    if any(getattr(s, "_framework_simulated_ticks", False) for s in restored):
        raise ValueError(
            "这份存档来自 simulate_ticks=True 的回测, 不支持续跑: 续跑段不生成模拟"
            " tick, on_tick 不再触发, 模拟 tick 上挂的单会被 K 线撮合。请用 "
            "run_backtest(simulate_ticks=True) 从头重跑"
        )


def _clear_pre_trade_checks(strategies: Iterable[Any]) -> None:
    """运行结束(含异常退出): 本次的下单前检查不留在策略实例上."""
    for current_strategy in strategies:
        current_strategy._framework_pre_trade_checks = ()


def _sell_odd_lot_exempt_for(resolver: Any, symbol: str) -> bool:
    """解析标的的卖出零股豁免标记; 未配置规则时默认豁免."""
    if resolver is None:
        return True
    rule = resolver.resolve_rule(symbol, None)
    if rule is None:
        return True
    return bool(getattr(rule, "sell_odd_lot_exempt", True))


def _resolve_config_spec(
    resolver: InstrumentRuleResolver,
    conf: Any,
    default_asset: Any,
    *,
    trading_date: Optional[dt_module.date] = None,
    fallback_lot_size: Optional[float] = None,
    fallback_lot_source: Optional[str] = None,
    extra_overrides: Optional[Mapping[str, Any]] = None,
) -> InstrumentSpec:
    """解析 ``InstrumentConfig``; 未设 asset_type 且无法推断时回落到运行级默认.

    运行级 ``fallback_lot_size`` 以解析器的 default 层传入（来源由
    ``fallback_lot_source`` 记录），不写进显式覆盖：优先级保持为
    显式 ``InstrumentConfig.lot_size`` > 预设 > 期货模板 > 运行级回退 > 框架默认。
    """
    overrides: Dict[str, Any] = dict(extra_overrides or {})
    if fallback_lot_size is not None:
        overrides["default_lot_size"] = float(fallback_lot_size)
        overrides["default_lot_source"] = (
            fallback_lot_source or RuleSource.FRAMEWORK_DEFAULT.value
        )
    try:
        return resolver.resolve_config(conf, trading_date=trading_date, **overrides)
    except ValueError as exc:
        if "asset_type" not in str(exc):
            raise
        raw_asset = getattr(conf, "asset_type", UNSET)
        if raw_asset is not UNSET and raw_asset is not None:
            raise
        overrides["asset_type"] = default_asset
        return resolver.resolve_config(conf, trading_date=trading_date, **overrides)
