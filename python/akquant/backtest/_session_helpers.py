"""回测与续跑的会话、交易日历与风控配置辅助.

从 :mod:`akquant.backtest.engine` 抽出的模块级辅助：续跑配置合并（时段/时区/风控）、
按数据推导交易日与截面时刻、开跑前账户视图。``engine`` 继续以原名导出这些符号，
外部导入与行为不变。
"""

import copy
import datetime as dt_module
import logging
from dataclasses import asdict, fields
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union, cast

import numpy as np
import pandas as pd

from ..akquant import AssetType, Engine
from ..config import BacktestConfig, RiskConfig
from ..log import get_logger
from ..risk import apply_risk_config
from ..rules.models import UNSET
from ..sessions_config import SessionsMap, parse_asset_type_name
from . import _instrument_helpers

DEFAULT_TIMEZONE = "Asia/Shanghai"

_effective_asset_type = _instrument_helpers._effective_asset_type
_parse_asset_type_name = parse_asset_type_name


def _merge_saved_session_config(
    engine: Any,
    sessions: Optional[SessionsMap],
    trading_calendar: Optional[List[dt_module.date]],
    logger: Any,
) -> Tuple[Optional[SessionsMap], Optional[List[dt_module.date]]]:
    """续跑的时段配置：未传的一项沿用存档；传入且与存档不一致时以传入为准并告警一次."""
    saved_sessions, saved_calendar = engine.session_config
    differs: List[str] = []
    if sessions is None:
        sessions = saved_sessions
    elif sessions != saved_sessions:
        differs.append("sessions")
    if trading_calendar is None:
        trading_calendar = saved_calendar
    elif list(trading_calendar) != list(saved_calendar or []):
        differs.append("trading_calendar")
    if differs:
        logger.warning(
            "run_from_checkpoint 传入的 %s 与存档不一致，以本次传入为准"
            "（续跑段的交易日划分、收盘结算时刻可能与存档前不同）",
            "、".join(differs),
        )
    return sessions, trading_calendar


def _merge_risk_config(
    base: Optional[RiskConfig],
    risk_config: Optional[Union[Dict[str, Any], RiskConfig]],
    logger: Any,
    log_extra: Dict[str, Any],
) -> Optional[RiskConfig]:
    """在 ``base`` 上叠加 ``risk_config``（对象取非 None 字段，dict 按键覆盖）.

    ``base`` 会被原地修改（与历史行为一致）；``base`` 为 None 且有覆盖时从
    ``RiskConfig()`` 起步。
    """
    current = base
    if risk_config:
        if current is None:
            current = RiskConfig()
        if isinstance(risk_config, RiskConfig):
            for field in risk_config.__dataclass_fields__:
                val = getattr(risk_config, field)
                if val is not None:
                    setattr(current, field, val)
        elif isinstance(risk_config, dict):
            for k, v in risk_config.items():
                if hasattr(current, k):
                    setattr(current, k, v)
                else:
                    logger.warning("Unknown risk config key: %s", k, extra=log_extra)
    return current


# 生成开跑前账户视图时合并风控配置用: 未知键的告警留给正式那次合并去报。
_PRESTART_LOGGER = logging.getLogger("akquant.backtest.prestart")
_PRESTART_LOGGER.addHandler(logging.NullHandler())
_PRESTART_LOGGER.propagate = False


def _attach_prestart_account_view(strategies: Sequence[Any], engine: Any) -> None:
    """把开跑前的账户视图挂到各策略上, 供 ``on_start`` / ``on_resume`` 读账户.

    这两个回调早于第一个行情事件, 策略上还没有引擎上下文。视图由引擎按此刻的
    资金与持仓生成, 只用于读取; 第一个行情事件到来后读数改走引擎绑定的上下文。

    :param strategies: 主策略与各槽位策略
    :param engine: 已设好资金(恢复时已还原持仓)的引擎; 没有该方法的替身引擎跳过
    """
    build = getattr(engine, "prestart_context", None)
    if not callable(build):
        return
    view = build()
    for strategy in strategies:
        strategy._framework_prestart_ctx = view


def _build_prestart_view_engine(
    initial_cash: float,
    config: Optional[BacktestConfig],
    risk_config: Optional[Union[Dict[str, Any], RiskConfig]],
) -> Engine:
    """建一个只带初始资金与风控配置的引擎, 专供生成开跑前的账户视图.

    全新回测里 ``on_start`` 早于正式引擎的创建(数据加载要先拿到 ``on_start``
    里的订阅), 所以单独建一个。风控配置决定账户类型与可买资金的安全垫, 按与
    正式引擎相同的规则合并; 合并在副本上做, 不动调用方传入的配置对象。

    :param initial_cash: 初始资金
    :param config: 回测配置
    :param risk_config: 入口传入的风控配置
    :return: 只用于生成视图的引擎
    """
    engine = Engine()
    engine.set_cash(float(initial_cash))
    base: Optional[RiskConfig] = None
    if config and config.strategy_config and config.strategy_config.risk:
        base = copy.deepcopy(config.strategy_config.risk)
    merged = _merge_risk_config(base, risk_config, _PRESTART_LOGGER, {})
    if merged:
        apply_risk_config(engine, merged)
    return engine


def _risk_config_snapshot(
    risk_config: Optional[RiskConfig],
) -> Optional[Dict[str, Any]]:
    """已应用风控配置的可序列化快照；未配置风控时为 None."""
    if risk_config is None:
        return None
    return asdict(risk_config)


def _restore_risk_config(saved: Any) -> Optional[RiskConfig]:
    """用存档快照重建 ``RiskConfig``；快照缺失或不是 dict 时为 None（旧存档）."""
    if not isinstance(saved, dict):
        return None
    known = {f.name for f in fields(RiskConfig)}
    return RiskConfig(**{k: v for k, v in saved.items() if k in known})


def _resolve_resume_timezone(
    explicit: Any, saved_config: Dict[str, Any], logger: Any
) -> str:
    """续跑的时区：未传沿用存档；传入且与存档不一致时以传入为准并告警一次."""
    saved = saved_config.get("timezone")
    saved_name = str(saved) if saved else None
    if not explicit:
        return saved_name or DEFAULT_TIMEZONE
    name = str(explicit)
    if saved_name is not None and name != saved_name:
        logger.warning(
            "run_from_checkpoint 传入的 timezone=%r 与存档的 %r 不一致，以本次传入为准"
            "（续跑段的交易日划分、默认时段表与收盘结算时刻可能与存档前不同；"
            "要沿用存档请不传 timezone）",
            name,
            saved_name,
        )
    return name


def _resolve_resume_risk_config(
    config: Optional[BacktestConfig],
    risk_config: Optional[Union[Dict[str, Any], RiskConfig]],
    saved_config: Dict[str, Any],
    logger: Any,
    log_extra: Dict[str, Any],
) -> Optional[RiskConfig]:
    """续跑的风控配置.

    - 给了 ``config.strategy_config.risk`` 时以它为底，叠加规则同
      :func:`run_backtest`；
    - 否则 ``risk_config`` 为 ``RiskConfig`` 对象时整体替换存档（与存档无关）；
    - 否则 ``risk_config`` 为 dict 时按键叠加在存档快照上（未给的键沿用存档）；
    - 都没给时用存档快照；存档也没有（旧存档或存档时未传 ``config=``）时为
      None，保持引擎默认。

    结果与存档不一致时告警一次。
    """
    saved_dict = saved_config.get("risk_config")
    base: Optional[RiskConfig] = None
    if config and config.strategy_config and config.strategy_config.risk:
        base = config.strategy_config.risk
    elif not isinstance(risk_config, RiskConfig):
        base = _restore_risk_config(saved_dict)
    resolved = _merge_risk_config(base, risk_config, logger, log_extra)
    if (
        isinstance(saved_dict, dict)
        and resolved is not None
        and _risk_config_snapshot(resolved)
        != _risk_config_snapshot(_restore_risk_config(saved_dict))
    ):
        logger.warning(
            "run_from_checkpoint 传入的风控配置（risk_config/config）与存档不一致，"
            "以本次传入为准（账户模式、融资融券利率、强平开关等可能与存档前不同；"
            "要沿用存档请不传 risk_config）",
            extra=log_extra,
        )
    return resolved


def _saved_session_asset_types(strategy_instance: Any) -> Dict[str, Any]:
    """存档策略里已登记合约的资产类型（取自 ``_instrument_snapshots``）.

    无法识别的资产类型记为 None，解析器按全天连续处理，与引擎对非股票/基金/
    期货/期权合约的处理一致。
    """
    names = {
        "stock": AssetType.Stock,
        "futures": AssetType.Futures,
        "fund": AssetType.Fund,
        "option": AssetType.Option,
    }
    out: Dict[str, Any] = {}
    snapshots = getattr(strategy_instance, "_instrument_snapshots", None) or {}
    for sym, snap in dict(snapshots).items():
        try:
            out[str(sym)] = names[
                _parse_asset_type_name(getattr(snap, "asset_type", None))
            ]
        except (KeyError, ValueError, TypeError):
            out[str(sym)] = None
    return out


def _saved_session_underlyings(strategy_instance: Any) -> Dict[str, Optional[str]]:
    """存档策略里已登记合约的标的代码（取自 ``_instrument_snapshots``，无则 None）."""
    out: Dict[str, Optional[str]] = {}
    snapshots = getattr(strategy_instance, "_instrument_snapshots", None) or {}
    for sym, snap in dict(snapshots).items():
        raw = getattr(snap, "underlying_symbol", None)
        out[str(sym)] = None if raw is None else str(raw)
    return out


def _build_session_underlying_of(
    prebuilt_instruments: Dict[str, Any],
    inst_conf_map: Dict[str, Any],
) -> Callable[[str], Optional[str]]:
    """按与合约构建一致的来源解析标的代码：预构建合约 > 合约配置；都没有为 None.

    走默认参数构建的合约不带标的代码（与引擎一致）。
    """

    def underlying_of(symbol: str) -> Optional[str]:
        if symbol in prebuilt_instruments:
            raw = getattr(prebuilt_instruments[symbol], "underlying_symbol", None)
        else:
            conf = inst_conf_map.get(symbol)
            raw = None if conf is None else getattr(conf, "underlying_symbol", None)
        return None if raw is None else str(raw)

    return underlying_of


def _build_session_asset_type_of(
    prebuilt_instruments: Dict[str, Any],
    inst_conf_map: Dict[str, Any],
    default_asset_type: Any,
    futures_prefixes: Sequence[str],
) -> Callable[[str], Any]:
    """按与合约构建一致的优先级解析资产类型.

    优先级：预构建合约 > 合约配置 > 期货品种模板 > 默认。无法识别的资产类型回退
    到默认资产类型(默认本身无法识别时回退股票), 只告警一次——静默返回 None
    会让解析器按"全天连续"取收盘时刻, 把日线改写到 23:59:59.999999999。
    """
    names = {
        "stock": AssetType.Stock,
        "futures": AssetType.Futures,
        "fund": AssetType.Fund,
        "option": AssetType.Option,
    }
    warned = False

    def parse(value: Any) -> Optional[Any]:
        if isinstance(value, AssetType):
            return value
        try:
            return names[_parse_asset_type_name(value)]
        except ValueError:
            return None

    fallback = parse(default_asset_type)
    if fallback is None:
        fallback = AssetType.Stock

    def to_asset_type(value: Any, symbol: str) -> Any:
        nonlocal warned
        parsed = parse(value)
        if parsed is not None:
            return parsed
        if not warned:
            warned = True
            get_logger("backtest").warning(
                "标的 %s 的资产类型 %r 无法识别, 改写只有日期的数据时按 %s "
                "取交易时段(后续同类情况不再提示)",
                symbol,
                value,
                fallback,
            )
        return fallback

    prefixes = [p.strip().upper() for p in futures_prefixes if p and p.strip()]

    def asset_type_of(symbol: str) -> Any:
        if symbol in prebuilt_instruments:
            return to_asset_type(
                getattr(prebuilt_instruments[symbol], "asset_type", None), symbol
            )
        conf = inst_conf_map.get(symbol)
        if conf is not None:
            raw_asset = _effective_asset_type(conf)
            if raw_asset is None or raw_asset is UNSET:
                return fallback
            return to_asset_type(raw_asset, symbol)
        upper = symbol.upper()
        if any(upper.startswith(p) for p in prefixes):
            return AssetType.Futures
        return to_asset_type(default_asset_type, symbol)

    return asset_type_of


def _sorted_event_index(
    data_map: Dict[str, pd.DataFrame],
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """全部标的的 bar 时间戳（UTC 纳秒，升序）及对应标的；没有可用数据时为 None.

    指标数据表的索引已带时区；无时区的按 UTC 纳秒解释（与 Bar 时间戳同口径）。
    """
    frames = {
        str(symbol): df
        for symbol, df in data_map.items()
        if not df.empty and isinstance(df.index, pd.DatetimeIndex)
    }
    if not frames:
        return None

    big_index = pd.concat(frames, names=["symbol"]).index
    stamps = cast(pd.DatetimeIndex, big_index.get_level_values(-1))
    if stamps.tz is None:
        stamps = stamps.tz_localize("UTC")
    # pandas datetime64 可能不是纳秒精度（如来自 polars 的 us），统一到 ns 再取整数。
    utc_index = cast(
        pd.DatetimeIndex, stamps.tz_convert("UTC").astype("datetime64[ns, UTC]")
    )
    valid = ~np.asarray(utc_index.isna(), dtype=bool)
    ns = pd.Series(utc_index[valid], copy=False).astype("int64").to_numpy()
    symbols = big_index.get_level_values(0).astype(str)[valid]
    if len(ns) == 0:
        return None

    order = np.argsort(ns, kind="stable")
    return ns[order], np.asarray(symbols)[order]


_ONE_MINUTE_NS = 60_000_000_000
#: 本地时刻不早于它的 bar 才算“当日有行情”：夜盘跨过午夜的部分（最晚到 02:30）
#: 属于下一交易日，不能据此把自然日当成交易日。
_DAY_DATA_MIN_MINUTE = 6 * 60


def _calendar_adjustments_from_data(
    ns: np.ndarray, resolver: Any, timezone: str
) -> Optional[Tuple[List[dt_module.date], List[dt_module.date]]]:
    """未传 ``trading_calendar`` 时，按数据里出现过行情的日期修正缺省日历.

    “当日有行情”指有 bar 的本地时刻不早于 06:00（只有日期的数据此前已改写到当日
    收盘时刻）。返回 ``(补入的交易日, 剔除的交易日)``：

    - 有行情、缺省日历却不是交易日的日期一律补入（以数据为准）；
    - 数据首尾之间、所有标的都没有行情的交易日，只在缺省日历靠“周一至周五”推算
      的范围里剔除（非中国时区的自定义时段表，或超出内置交易所日历覆盖范围）。
      内置交易所日历覆盖的日期不剔除：个别标的停牌时那天仍是交易日。

    在用时段表全是 ALWAYS_OPEN（每天都算交易日）或没有日间行情时返回 None。
    ``ns`` 为升序的 UTC 纳秒时间戳。
    """
    if len(ns) == 0 or bool(getattr(resolver, "uses_all_days_fallback", False)):
        return None
    minutes = ns // _ONE_MINUTE_NS
    keep = np.empty(len(minutes), dtype=bool)
    keep[0] = True
    np.not_equal(minutes[1:], minutes[:-1], out=keep[1:])
    local = pd.DatetimeIndex(
        (minutes[keep] * _ONE_MINUTE_NS).view("datetime64[ns]"), tz="UTC"
    ).tz_convert(timezone)
    daytime = (local.hour * 60 + local.minute) >= _DAY_DATA_MIN_MINUTE
    present = sorted(set(local[daytime].date))
    if not present:
        return None
    added = [day for day in present if not resolver.is_session_day(day)]
    removed: List[dt_module.date] = []
    first, last = present[0], present[-1]
    covered = getattr(resolver, "builtin_calendar_covers", None)
    if covered is None or not (covered(first) and covered(last)):
        have = set(present)
        day = first
        while day < last:
            day += dt_module.timedelta(days=1)
            if (
                day not in have
                and resolver.is_session_day(day)
                and not (covered is not None and covered(day))
            ):
                removed.append(day)
    return added, removed


def _build_session_trading_days(
    data_map: Dict[str, pd.DataFrame],
    resolver: Any,
    timezone: str,
    event_index: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[List[pd.Timestamp], Dict[str, int]]:
    """数据覆盖范围内的日历交易日，以及按交易日的截面时刻.

    交易日取会话日历上首个到最后一个数据交易日之间的全部交易日（本地 0 点的
    带时区 ``Timestamp``，含区间内无数据的交易日）。例外：会话日历是全日历兜底
    （未传 ``trading_calendar``、在用时段表全是 ALWAYS_OPEN 这类每天都开的表，如
    非中国时区的缺省）时每个自然日都算交易日，此时只取有数据的日子，免得美股等
    周末无数据的市场在周六日触发定时任务。每根 bar 按会话交易日归属
    （交易日 T 覆盖 ``(session_day_end(prev(T)), session_day_end(T)]``，夜盘归下一
    交易日）。截面时刻为各品种在该交易日首根 bar 的最大时间戳，键为交易日 ISO
    字符串。指标数据表的索引已带时区；无时区的按 UTC 纳秒解释（与 Bar 时间戳同
    口径）。不在交易日历内的 bar 不参与。``timezone`` 为交易日列表的时区。
    ``event_index`` 为已算好的 :func:`_sorted_event_index` 结果，不传时现算。
    """
    if event_index is None:
        event_index = _sorted_event_index(data_map)
    if event_index is None:
        return [], {}
    ns, symbols = event_index

    def _trading_day(ts: int) -> Optional[dt_module.date]:
        try:
            return cast(dt_module.date, resolver.session_trading_day(int(ts)))
        except ValueError:
            return None

    # 首尾可解析的 bar（交易日历未覆盖的 bar 不参与）。
    lo = 0
    first_day = _trading_day(int(ns[0]))
    while first_day is None:
        # 跳到下一个本地日期的首根 bar 再试，避免逐根重试。
        next_idx = int(np.searchsorted(ns, int(ns[lo]) + 86_400_000_000_000))
        if next_idx >= len(ns):
            return [], {}
        lo = next_idx
        first_day = _trading_day(int(ns[lo]))
    hi = len(ns) - 1
    while hi > lo and _trading_day(int(ns[hi])) is None:
        prev_idx = int(np.searchsorted(ns, int(ns[hi]) - 86_400_000_000_000)) - 1
        hi = max(prev_idx, lo)
    ns = ns[lo : hi + 1]
    symbols = symbols[lo : hi + 1]

    days: List[dt_module.date] = [first_day]
    ends: List[int] = [int(resolver.session_day_end(first_day))]
    last_ns = int(ns[-1])
    while ends[-1] < last_ns:
        try:
            nxt = cast(dt_module.date, resolver.next_session_day(days[-1]))
            end = int(resolver.session_day_end(nxt))
        except ValueError:
            break
        days.append(nxt)
        ends.append(end)

    day_idx = np.searchsorted(np.asarray(ends, dtype=np.int64), ns, side="left")
    keep = day_idx < len(days)
    base = pd.DataFrame({"day": day_idx[keep], "sym": symbols[keep], "ns": ns[keep]})
    cross = base.groupby(["day", "sym"], sort=False)["ns"].min().groupby("day").max()
    cross_section: Dict[str, int] = {
        days[int(k)].isoformat(): int(v)
        for k, v in zip(cross.index.tolist(), cross.tolist())
    }
    if bool(getattr(resolver, "uses_all_days_fallback", False)):
        with_data = np.unique(day_idx[keep])
        days = [days[int(i)] for i in with_data]
    # 整批本地化：逐日 pd.Timestamp(day).tz_localize 单次约 18 微秒
    trading_days = list(pd.DatetimeIndex(days).tz_localize(timezone))
    return trading_days, cross_section
