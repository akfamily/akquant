"""回测入口的配置参数解析辅助（broker_profile / market_rules / 已删除参数）.

从 :mod:`akquant.backtest.engine` 抽出的配置层辅助：把 ``broker_profile`` 转成
引擎默认值字典、构造解析器默认项、下发运行级市场规则与期货费率规则表，以及
校验已删除参数与显式品种级开关。``engine`` 继续以原名导出这些符号，外部导入
与行为不变。
"""

import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, cast

from ..config import BacktestConfig
from ..rules import (
    BrokerProfile,
    CNFuturesRules,
    MarketRulesConfig,
    resolve_broker_profile,
)
from ..rules.models import UNSET


def _resolve_broker_profile(profile: Any) -> Optional[BrokerProfile]:
    return resolve_broker_profile(profile)


def _broker_profile_defaults(profile: Optional[BrokerProfile]) -> Dict[str, Any]:
    """把 BrokerProfile 转成旧引擎 helper 使用的默认值字典（仅非 None 字段）."""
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


def _resolver_defaults(
    *,
    commission_rate: float,
    min_commission: float,
    stamp_tax_rate: float,
    transfer_fee_rate: float,
    stamp_tax_schedule: Sequence[Tuple[Any, float]],
    normalized_global_slippage: Mapping[str, Any],
    volume_limit_pct: float,
    round_fill_price: bool,
    explicit_defaults: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """构造 ``InstrumentRuleResolver(defaults=...)`` 的全局默认字典.

    ``run_backtest`` 与 ``run_from_checkpoint`` 共用，保证续跑新增品种的审计
    成本/执行值与引擎实际下发值一致。
    """
    slippage_policy = dict(normalized_global_slippage)
    return {
        "default_commission_rate": float(commission_rate),
        "default_min_commission": float(min_commission),
        "default_stamp_tax_rate": float(stamp_tax_rate),
        "default_transfer_fee_rate": float(transfer_fee_rate),
        "default_stamp_tax_schedule": stamp_tax_schedule,
        "default_slippage": (
            slippage_policy
            if slippage_policy.get("type") != "zero"
            and float(slippage_policy.get("value", 0.0)) > 0
            else None
        ),
        "default_volume_limit_pct": float(volume_limit_pct),
        "default_round_fill_price": bool(round_fill_price),
        "explicit_defaults": dict(explicit_defaults or {}),
    }


def _apply_market_rules_config(
    engine: Any, market_rules: Optional[MarketRulesConfig]
) -> None:
    """把运行级市场规则开关下发给引擎(run_backtest 与续跑共用)."""
    rules = market_rules or MarketRulesConfig()
    engine.set_stock_price_limit_options(
        bool(rules.enforce_price_limit),
        rules.price_limit_mode,
        rules.limit_up_key,
        rules.limit_down_key,
    )
    if rules.slippage_price_bounds == "bar_hl":
        engine.set_stock_slippage_price_bounds(True)


_REMOVED_RUN_ARGS: Dict[str, str] = {
    "china_stock": (
        "请改用 market_rules=MarketRulesConfig(enforce_tick_size=..., "
        "enforce_price_limit=..., price_limit_mode=..., limit_up_key=..., "
        "limit_down_key=..., slippage_price_bounds=...)"
    ),
    "china_futures": (
        "请改用 market_rules=MarketRulesConfig(rule_tables=[CNFuturesRules(...)])"
    ),
    "china_options": (
        "请改用 market_rules=MarketRulesConfig(rule_tables=[CNOptionsRules(...)])"
    ),
    "board_rules": (
        "请改用 market_rules=MarketRulesConfig(state_provider=..., "
        "rule_tables=[CNStockRules()])"
    ),
    "stamp_tax": (
        "旧别名已删除，请改用 stamp_tax_rate（或 stamp_tax_schedule / broker_profile）"
    ),
    "transfer_fee": "旧别名已删除，请改用 transfer_fee_rate（或 broker_profile）",
}


def _reject_removed_run_args(kwargs: Mapping[str, Any], api_name: str) -> None:
    for name, hint in _REMOVED_RUN_ARGS.items():
        if name in kwargs:
            raise TypeError(f"{api_name}.{name} 已删除：{hint}")


def _resolve_market_rules_arg(
    market_rules: Any, config: Optional[BacktestConfig]
) -> MarketRulesConfig:
    if market_rules is not None:
        if not isinstance(market_rules, MarketRulesConfig):
            raise TypeError(
                "market_rules must be a MarketRulesConfig instance, got "
                f"{type(market_rules).__name__}"
            )
        return market_rules
    if config is not None and config.market_rules is not None:
        if not isinstance(config.market_rules, MarketRulesConfig):
            raise TypeError("config.market_rules must be a MarketRulesConfig")
        return config.market_rules
    return MarketRulesConfig()


def _explicit_price_limit_maps_from_config(
    config: Optional[BacktestConfig],
) -> Tuple[Dict[str, Optional[float]], Dict[str, Optional[str]]]:
    """从 ``config.instruments_config`` 提取显式涨跌停比例与板块覆盖."""
    explicit_pct_by_symbol: Dict[str, Optional[float]] = {}
    board_by_symbol: Dict[str, Optional[str]] = {}
    if config is None or not config.instruments_config:
        return explicit_pct_by_symbol, board_by_symbol
    if isinstance(config.instruments_config, dict):
        inst_pairs: List[Tuple[Any, Any]] = list(config.instruments_config.items())
    else:
        inst_pairs = [
            (getattr(inst_conf, "symbol", None), inst_conf)
            for inst_conf in config.instruments_config
        ]
    for conf_symbol, inst_conf in inst_pairs:
        if conf_symbol is None:
            continue
        raw_pct = getattr(inst_conf, "price_limit_pct", None)
        raw_enforce = getattr(inst_conf, "enforce_price_limit", UNSET)
        if raw_enforce is not UNSET and raw_enforce is not None and not raw_enforce:
            # 品种级显式关闭涨跌停: 0 抑制规则表推导与后续缺列告警/报错
            explicit_pct_by_symbol[str(conf_symbol)] = 0.0
        elif raw_pct is not UNSET and raw_pct is not None:
            explicit_pct_by_symbol[str(conf_symbol)] = raw_pct
        raw_board = getattr(inst_conf, "board", None)
        if raw_board is not UNSET and raw_board is not None:
            board_by_symbol[str(conf_symbol)] = raw_board
    return explicit_pct_by_symbol, board_by_symbol


def _explicit_false_validation_switch(obj: Any, name: str) -> Any:
    """预构建对象上显式关闭的校验开关作为显式输入; 默认 True 视为未设置."""
    return False if getattr(obj, name, True) is False else UNSET


def _explicit_validation_switch_symbols_from_config(
    config: Optional[BacktestConfig],
) -> set[str]:
    """返回在 ``config.instruments_config`` 中显式设置校验开关的品种."""
    symbols: set[str] = set()
    if config is None or not config.instruments_config:
        return symbols
    if isinstance(config.instruments_config, dict):
        inst_pairs: List[Tuple[Any, Any]] = list(config.instruments_config.items())
    else:
        inst_pairs = [
            (getattr(inst_conf, "symbol", None), inst_conf)
            for inst_conf in config.instruments_config
        ]
    for conf_symbol, inst_conf in inst_pairs:
        if conf_symbol is None:
            continue
        raw_enforce = getattr(inst_conf, "enforce_price_limit", UNSET)
        if raw_enforce is not UNSET and raw_enforce is not None:
            symbols.add(str(conf_symbol))
    return symbols


def _resolve_zero_volume_orders(value: Any, saved: Any = None) -> str:
    """``zero_volume_orders`` 的生效值: 显式入参 > 存档(续跑) > ``"reject"``."""
    resolved = value if value is not None else (saved or "reject")
    if resolved not in ("reject", "keep_intraday"):
        raise ValueError(
            f"zero_volume_orders 须为 'reject' 或 'keep_intraday'，收到 {resolved!r}"
        )
    return str(resolved)


def _apply_futures_rules_config(
    engine: Any,
    futures_rules: Optional[CNFuturesRules],
    market_rules: MarketRulesConfig,
    has_futures_instruments: bool,
    logger: logging.Logger,
) -> None:
    """把期货规则表的费率规则下发给引擎(run_backtest 与续跑共用).

    校验开关已按品种折入 ``Instrument.validation``，不再在此下发。
    """
    if futures_rules is None or not has_futures_instruments:
        return
    fee_rules = futures_rules.fee_rules_by_prefix()
    for prefix, (commission_type, commission_rate_value) in fee_rules.items():
        if hasattr(engine, "set_futures_fee_rules_by_prefix"):
            cast(Any, engine).set_futures_fee_rules_by_prefix(
                prefix, commission_rate_value, commission_type
            )
        else:
            logger.warning(
                "set_futures_fee_rules_by_prefix is not available "
                "in current engine binary"
            )
            break
