"""回测结果元数据挂载与运行配置快照辅助.

从 :mod:`akquant.backtest.engine` 抽出的运行时装配函数：把引擎摘要、事件统计与
执行策略挂到 ``BacktestResult``，合并热启动量限、生成可序列化的已解析配置快照，
以及为主/槽位策略挂载指标记录器与用户消息出口。``engine`` 继续以原名导出这些
符号，外部导入与行为不变。
"""

import datetime as dt_module
import logging
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, cast

from ..analyzer_plugin import AnalyzerManager
from ..config import RiskConfig
from ..execution_params import CommissionPolicy, SlippagePolicy
from ..indicator_recording import (
    IndicatorRecorder,
    IndicatorSink,
    declare_plotted_indicators,
)
from ..rules import BrokerProfile, MarketRulesConfig
from ..strategy import Strategy, StrategyConfigurationError
from ..strategy.framework_hooks import collect_cross_section_timer_entries
from ._execution_policy import ResolvedExecutionPolicy
from ._rule_dispatch import _build_backtest_log_extra
from ._runtime_helpers import _clear_pre_trade_checks
from ._session_helpers import _risk_config_snapshot
from .result import BacktestResult

_collect_cross_section_entries_impl = collect_cross_section_timer_entries


def _prime_framework_cross_section_timers(
    strategies: Sequence[Strategy], engine: Any
) -> None:
    """Prime daily after-bar rebalance timers before the event loop starts."""
    unique_timers: dict[str, int] = {}
    for current_strategy in strategies:
        entries = _collect_cross_section_entries_impl(current_strategy)
        if entries:
            current_strategy._framework_cross_section_timers_registered = True
        for timestamp_ns, payload in entries:
            unique_timers[payload] = int(timestamp_ns)

    for payload, timestamp_ns in sorted(
        unique_timers.items(),
        key=lambda item: (int(item[1]), item[0]),
    ):
        cast(Any, engine).add_timer(timestamp_ns, payload)


def _attach_result_runtime_metadata(
    *,
    result: BacktestResult,
    engine_summary: Any,
    event_stats_snapshot: Dict[str, Any],
    owner_strategy_id: str,
    resolved_policy: Optional[ResolvedExecutionPolicy],
) -> None:
    setattr(result, "_engine_summary", engine_summary)
    setattr(result, "_event_stats", dict(event_stats_snapshot))
    setattr(result, "_owner_strategy_id", owner_strategy_id)
    run_id = event_stats_snapshot.get("run_id")
    result.stream_run_id = None if run_id in (None, "") else str(run_id)
    if resolved_policy is not None:
        setattr(
            result,
            "_resolved_execution_policy",
            {
                "price_basis": resolved_policy.price_basis,
                "bar_offset": resolved_policy.bar_offset,
                "temporal": resolved_policy.temporal,
                "source": resolved_policy.source,
            },
        )
        result.resolved_execution_policy = cast(
            Dict[str, Any], getattr(result, "_resolved_execution_policy")
        )


def _build_resolved_backtest_config(
    *,
    slippage_policy: SlippagePolicy,
    volume_limit_pct: float,
    commission_policy: CommissionPolicy,
    stamp_tax_rate: float,
    transfer_fee_rate: float,
    min_commission: float,
    default_sellable_after_days: Optional[int],
    timezone: str,
    history_depth: int,
    resolved_policy: Optional[ResolvedExecutionPolicy],
    risk_config: Optional[RiskConfig] = None,
    stamp_tax_schedule: Sequence[Tuple[dt_module.date, float]] = (),
    market_rules: Optional[MarketRulesConfig] = None,
    broker_profile: Optional[BrokerProfile] = None,
    zero_volume_orders: str = "reject",
    round_fill_price: bool = False,
    instrument_rules: Optional[Mapping[str, Any]] = None,
    execution_param_sources: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Snapshot-friendly resolved runtime config (issue #282).

    Single source of truth for what checkpoint resume must re-apply. Kept as a plain
    dict of builtin values (``risk_config`` may hold a tuple for
    ``sector_concentration``) so it pickles cleanly and stays forward-compatible.
    """
    resolved: Dict[str, Any] = {
        "slippage": dict(slippage_policy),
        "volume_limit_pct": float(volume_limit_pct),
        "commission_policy": dict(commission_policy),
        "stamp_tax_rate": float(stamp_tax_rate),
        "stamp_tax_schedule": [
            [day.isoformat(), float(rate)] for day, rate in stamp_tax_schedule
        ],
        "transfer_fee_rate": float(transfer_fee_rate),
        "min_commission": float(min_commission),
        "default_sellable_after_days": (
            int(default_sellable_after_days)
            if default_sellable_after_days is not None
            else None
        ),
        "timezone": str(timezone),
        "history_depth": int(history_depth),
        "risk_config": _risk_config_snapshot(risk_config),
        "market_rules": (
            market_rules.policy_dict() if market_rules is not None else None
        ),
        "broker_profile": (
            broker_profile.to_dict() if broker_profile is not None else None
        ),
        "zero_volume_orders": str(zero_volume_orders),
        "round_fill_price": bool(round_fill_price),
    }
    if instrument_rules is not None:
        resolved["instrument_rules"] = dict(instrument_rules)
    if execution_param_sources is not None:
        resolved["execution_param_sources"] = dict(execution_param_sources)
    if resolved_policy is not None:
        resolved["fill_policy"] = {
            "price_basis": resolved_policy.price_basis,
            "bar_offset": resolved_policy.bar_offset,
            "temporal": resolved_policy.temporal,
        }
    return resolved


def _attach_indicator_recorder(
    *,
    stream_emitter: Optional[
        Callable[[str, Optional[str], str, Dict[str, str]], None]
    ] = None,
    strategy_instance: Strategy,
    slot_strategy_instances: Dict[str, Strategy],
    recorder: Optional[IndicatorSink] = None,
) -> IndicatorSink:
    """Attach one shared indicator recorder to all strategy instances.

    When ``recorder`` is provided (a public :class:`IndicatorSink`), it is used
    verbatim and the stream emitter is attached to it; otherwise a built-in
    :class:`IndicatorRecorder` is created. This is the injection point behind
    ``run_backtest(indicator_recorder=...)``.
    """
    if recorder is None:
        recorder = IndicatorRecorder(stream_emitter=stream_emitter)
    else:
        recorder.set_stream_emitter(stream_emitter)
    setattr(strategy_instance, "_indicator_recorder", recorder)
    for slot_strategy in slot_strategy_instances.values():
        setattr(slot_strategy, "_indicator_recorder", recorder)
    # 补登挂载前(__init__ 里)的 plot=True 声明, 让实时流的 series_key 从第一个
    # 点起就按全部已知 owner 判冲突; owner 已在调用方设好。
    for target in [strategy_instance, *slot_strategy_instances.values()]:
        declare_plotted_indicators(target, recorder)
    return recorder


def _attach_notify_emitter(
    strategy_instance: Strategy,
    slot_strategy_instances: Dict[str, Strategy],
    emitter: Callable[[Optional[str], str, Dict[str, str]], None],
) -> None:
    """给主实例与各槽位实例挂同一个用户消息 emitter（``Strategy.notify`` 出口）."""
    for target in [strategy_instance, *slot_strategy_instances.values()]:
        setattr(target, "_notify_emitter", emitter)


def _assemble_backtest_result(
    *,
    engine: Any,
    timezone: str,
    initial_cash: float,
    strategy_instance: Strategy,
    indicator_recorder: IndicatorSink,
    prepared_stream_runtime: Any,
    engine_summary: Any,
    event_stats_snapshot: Dict[str, Any],
    owner_strategy_id: str,
    resolved_policy: Optional[ResolvedExecutionPolicy],
    slippage_policy: SlippagePolicy,
    volume_limit_pct: float,
    commission_policy: CommissionPolicy,
    stamp_tax_rate: float,
    stamp_tax_schedule: Sequence[Tuple[dt_module.date, float]],
    market_rules: MarketRulesConfig,
    broker_profile: Optional[BrokerProfile],
    zero_volume_orders: str,
    round_fill_price: bool = False,
    transfer_fee_rate: float,
    min_commission: float,
    default_sellable_after_days: Optional[int],
    history_depth: int,
    risk_config: Optional[RiskConfig],
    default_days_source: str,
    instrument_specs: Mapping[str, Any],
    analyzer_manager: AnalyzerManager,
    all_strategy_instances: Sequence[Strategy],
    slot_strategy_instances: Dict[str, Strategy],
    execution_param_sources: Optional[Mapping[str, str]] = None,
) -> BacktestResult:
    """装配 ``run_backtest`` 返回的 ``BacktestResult``(含配置快照与插件输出)."""
    result = BacktestResult(
        engine.get_results(),
        timezone=timezone,
        initial_cash=initial_cash,
        strategy=strategy_instance,
        engine=engine,
        indicator_outputs=indicator_recorder.build_payload(),
        user_messages=prepared_stream_runtime.user_message_records,
    )
    _attach_result_runtime_metadata(
        result=result,
        engine_summary=engine_summary,
        event_stats_snapshot=event_stats_snapshot,
        owner_strategy_id=owner_strategy_id,
        resolved_policy=resolved_policy,
    )
    # 挂载已解析运行时配置，作为快照持久化的单一来源 (issue #282)
    result.resolved_config = _build_resolved_backtest_config(
        slippage_policy=slippage_policy,
        volume_limit_pct=volume_limit_pct,
        commission_policy=commission_policy,
        stamp_tax_rate=stamp_tax_rate,
        stamp_tax_schedule=stamp_tax_schedule,
        market_rules=market_rules,
        broker_profile=broker_profile,
        zero_volume_orders=zero_volume_orders,
        round_fill_price=round_fill_price,
        transfer_fee_rate=transfer_fee_rate,
        min_commission=min_commission,
        default_sellable_after_days=default_sellable_after_days,
        timezone=timezone,
        history_depth=history_depth,
        resolved_policy=resolved_policy,
        risk_config=risk_config,
        execution_param_sources=execution_param_sources,
        instrument_rules={
            "default_sellable_after_days": default_sellable_after_days,
            "default_source": default_days_source,
            "instruments": {
                sym: spec.to_dict() for sym, spec in instrument_specs.items()
            },
        },
    )
    analyzer_outputs: Dict[str, Dict[str, Any]] = {}
    if analyzer_manager.plugins:
        analyzer_outputs = analyzer_manager.on_finish(
            {
                "engine": engine,
                "strategy": strategy_instance,
                "strategies": list(all_strategy_instances),
                "slot_strategy_map": {
                    owner_strategy_id: strategy_instance,
                    **slot_strategy_instances,
                },
                "result": result,
            }
        )
    result.analyzer_outputs = analyzer_outputs
    return result


def _finalize_strategy_on_stop(
    *,
    engine: Any,
    stream_on_event: Optional[Callable[..., Any]],
    logger: logging.Logger,
    strategy_instance: Any,
    slot_strategy_instances: Mapping[str, Any],
    all_strategy_instances: Sequence[Any],
) -> None:
    """清流回调、触发主策略与槽位策略的 ``on_stop``，并复位下单前检查.

    用于 ``run_backtest`` 与 ``run_from_checkpoint`` 的 ``finally`` 尾清理：
    ``StrategyConfigurationError`` 重新抛出，其余 ``on_stop`` 异常记日志后容忍。
    """
    if stream_on_event is not None:
        try:
            cast(Any, engine).clear_stream_callback()
        except Exception as e:
            logger.debug(f"Failed to clear stream callback: {e}")
    # 下单前检查在 on_stop 之后才复位(on_stop 里下的单仍经过检查); on_stop 抛出
    # 框架配置错误时同样复位。
    try:
        if hasattr(strategy_instance, "_on_stop_internal"):
            try:
                strategy_instance._on_stop_internal()
            except StrategyConfigurationError:
                # 框架配置校验失败必须让调用方看到: 吞掉它会让用户拿到静默失效的
                # 结果(例如 H/L 指标全程未更新、ATR 恒为 0)。用户 on_stop 的 bug
                # 仍按下面的分支容忍。
                raise
            except Exception as e:
                logger.error(
                    "Error in on_stop: %s",
                    e,
                    extra=_build_backtest_log_extra(
                        phase="strategy",
                        strategy=strategy_instance,
                    ),
                )
        elif hasattr(strategy_instance, "on_stop"):
            try:
                strategy_instance.on_stop()
            except Exception as e:
                logger.error(
                    "Error in on_stop: %s",
                    e,
                    extra=_build_backtest_log_extra(
                        phase="strategy",
                        strategy=strategy_instance,
                    ),
                )
        for slot_strategy in slot_strategy_instances.values():
            if hasattr(slot_strategy, "_on_stop_internal"):
                try:
                    slot_strategy._on_stop_internal()
                except StrategyConfigurationError:
                    # 框架配置校验失败必须让调用方看到, 理由同主策略分支。
                    raise
                except Exception as e:
                    logger.error(
                        "Error in slot on_stop: %s",
                        e,
                        extra=_build_backtest_log_extra(
                            phase="strategy",
                            strategy=slot_strategy,
                        ),
                    )
            elif hasattr(slot_strategy, "on_stop"):
                try:
                    slot_strategy.on_stop()
                except Exception as e:
                    logger.error(
                        "Error in slot on_stop: %s",
                        e,
                        extra=_build_backtest_log_extra(
                            phase="strategy",
                            strategy=slot_strategy,
                        ),
                    )
    finally:
        _clear_pre_trade_checks(all_strategy_instances)
