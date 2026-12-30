"""回测入口的配置参数解析辅助（broker_profile / market_rules / 已删除参数）.

从 :mod:`akquant.backtest.engine` 抽出的配置层辅助：把 ``broker_profile`` 转成
引擎默认值字典、构造解析器默认项、下发运行级市场规则与期货费率规则表，以及
校验已删除参数与显式品种级开关。``engine`` 继续以原名导出这些符号，外部导入
与行为不变。
"""

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, cast

import numpy as np
import pandas as pd

from ..config import BacktestConfig
from ..execution_params import _broker_profile_defaults as _broker_profile_defaults
from ..order_rules import MarketRulesResolver
from ..rules import (
    BrokerProfile,
    CNFuturesRules,
    MarketRulesConfig,
    resolve_broker_profile,
)
from ..rules.models import UNSET


def _resolve_broker_profile(profile: Any) -> Optional[BrokerProfile]:
    return resolve_broker_profile(profile)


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
    engine.set_stock_auction_options(rules.auction_zero_volume == "no_fill")


def _frame_bar_timestamps_ns(df: Any) -> List[int]:
    """取指标数据表索引里的 bar 时间戳(UTC 纳秒, 升序); 非 DatetimeIndex 返回空."""
    if not isinstance(df.index, pd.DatetimeIndex) or len(df.index) == 0:
        return []
    stamps = df.index
    if stamps.tz is None:
        stamps = stamps.tz_localize("UTC")
    utc_index = cast(
        pd.DatetimeIndex, stamps.tz_convert("UTC").astype("datetime64[ns, UTC]")
    )
    valid = ~np.asarray(utc_index.isna(), dtype=bool)
    ns = pd.Series(utc_index[valid], copy=False).astype("int64").to_numpy()
    return sorted(int(v) for v in ns)


def _apply_execution_trade_state_blocks(
    engine: Any,
    market_rules: Optional[MarketRulesConfig],
    data_map: Optional[Mapping[str, Any]],
    timezone: str,
) -> None:
    """执行时交易状态复核(#556): 预解析逐 bar 的不可交易标记并下发给引擎.

    开启 ``state_provider_execution_check`` 时, 对每个标的的每根 bar 执行
    事件时间戳调用一次 ``state_provider``(与下单前预检同口径: 传入策略时区
    的 ``pd.Timestamp``), 收集不可交易的时间戳(UTC 纳秒)交给引擎; 撮合时
    命中即本根不成交, 订单保留并按原 TIF 处理。只覆盖 bar 数据
    (DataFrame / dict / List[Bar] / catalog); DataFeed 与 tick 输入暂无标记。
    """
    if market_rules is None or not bool(
        getattr(market_rules, "state_provider_execution_check", False)
    ):
        engine.set_execution_trade_state_blocks({})
        return
    blocks: Dict[str, List[int]] = {}
    if data_map:
        resolver = MarketRulesResolver(market_rules)
        for symbol, df in data_map.items():
            if df is None:
                continue
            stamps = _frame_bar_timestamps_ns(df)
            if not stamps:
                continue
            blocked: List[int] = []
            for ns in stamps:
                local_ts = pd.Timestamp(ns, unit="ns", tz="UTC").tz_convert(timezone)
                state = resolver.resolve_trade_state(str(symbol), local_ts)
                if state is not None and not bool(state.tradeable):
                    blocked.append(ns)
            if blocked:
                blocks[str(symbol)] = blocked
    engine.set_execution_trade_state_blocks(blocks)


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
) -> None:
    """把期货规则表的费率规则下发给引擎(run_backtest 与续跑共用).

    校验开关已按品种折入 ``Instrument.validation``，不再在此下发。
    """
    if futures_rules is None or not has_futures_instruments:
        return
    fee_rules = futures_rules.fee_rules_by_prefix()
    for prefix, (commission_type, commission_rate_value) in fee_rules.items():
        cast(Any, engine).set_futures_fee_rules_by_prefix(
            prefix, commission_rate_value, commission_type
        )
