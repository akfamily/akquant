"""只有日期的日线改写与 bar 周期解析（回测与实盘 replay 共用）.

从 ``backtest/engine.py`` 抽出的纯函数群：本地午夜识别、日期型日线改写到会话级
收盘、带时刻日线的区间起点推断。``engine.py`` 继续 re-export 这里的名字，外部
对旧私有名的导入保持不变。
"""

import datetime as dt_module
import re
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

import numpy as np
import pandas as pd

from ..akquant import AssetType, Bar, SessionResolver, TradingSession
from ..feed_adapter import DEFAULT_INPUT_TIMEZONE
from ..normalize import resolve_columns
from ..sessions_config import SessionsMap


def _index_to_local_trading_days(
    index: pd.DatetimeIndex, timezone: str
) -> pd.DatetimeIndex:
    local_index = index
    if local_index.tz is None:
        local_index = local_index.tz_localize("UTC")
    return cast(pd.DatetimeIndex, local_index.tz_convert(timezone))


def _parse_runtime_boundary_timestamp(
    value: Union[str, Any, pd.Timestamp], timezone: str
) -> pd.Timestamp:
    """Interpret naive runtime boundaries in the configured strategy timezone."""
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return cast(pd.Timestamp, timestamp.tz_localize(timezone))
    return timestamp


def _boundary_timestamp_to_utc_ns(
    value: Union[str, Any, pd.Timestamp], timezone: str
) -> int:
    timestamp = _parse_runtime_boundary_timestamp(value, timezone)
    return int(timestamp.tz_convert("UTC").value)


def _filter_datetime_index_frame_by_runtime_window(
    frame: pd.DataFrame,
    start_time: Optional[Union[str, Any]],
    end_time: Optional[Union[str, Any]],
    timezone: str,
) -> pd.DataFrame:
    """Filter a datetime-indexed frame using runtime boundaries.

    Naive frame indices and naive runtime boundaries are both interpreted in the
    configured strategy timezone (default Asia/Shanghai).
    """
    if frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
        return frame
    compare_index = frame.index
    if compare_index.tz is None:
        compare_index = compare_index.tz_localize(timezone or DEFAULT_INPUT_TIMEZONE)
    mask = pd.Series(True, index=frame.index)
    if start_time is not None:
        start_ts = _parse_runtime_boundary_timestamp(start_time, timezone)
        mask &= compare_index >= start_ts
    if end_time is not None:
        end_ts = _parse_runtime_boundary_timestamp(end_time, timezone)
        mask &= compare_index <= end_ts
    return cast(pd.DataFrame, frame.loc[mask.to_numpy()])


_EPOCH_DATE = dt_module.date(1970, 1, 1)
_UNITS_PER_DAY = {
    "s": 86_400,
    "ms": 86_400_000,
    "us": 86_400_000_000,
    "ns": 86_400_000_000_000,
}


def _local_wall_units(index: pd.DatetimeIndex) -> Tuple[np.ndarray, int]:
    """本地挂钟时间的整数值与每日单位数：带时区的索引去掉时区，naive 按字面值."""
    if index.tz is not None:
        index = index.tz_localize(None)
    values = np.asarray(index.to_numpy())
    unit = np.datetime_data(values.dtype)[0]
    return values.view(np.int64), _UNITS_PER_DAY[unit]


def _is_local_midnight(ts: Any) -> bool:
    """单个时间戳是否为其所在时区的本地 0 点；NaT 为 False."""
    if ts is pd.NaT or ts is None:
        return False
    wall = ts.tz_localize(None) if ts.tzinfo is not None else ts
    return bool(wall == wall.normalize())


def _local_midnight_only(index: pd.DatetimeIndex) -> bool:
    """全部时间戳都是本地 0 点（只有日期的数据）.

    ``index`` 须已转到引擎时区；naive 索引按其字面值判断。含 NaT 时返回 False。
    首元素不是 0 点即返回（日内与 15:00 日线的常见情形）；按本地挂钟整数取模判断，
    不调用 ``normalize``（当日 0 点因夏令时不存在时它会报错）。
    """
    if len(index) == 0 or not _is_local_midnight(index[0]) or index.hasnans:
        return False
    wall, per_day = _local_wall_units(index)
    return bool((wall % per_day == 0).all())


def _aware_first_not_local_midnight(raw: Any, timezone: str) -> bool:
    """已带时区的时间来源：首元素为 NaT 或不是引擎时区本地 0 点时为真.

    为真时 ``_local_midnight_only`` 必为 False，可跳过整列转换。naive 与非 datetime
    来源返回 False（交给原路径：naive 按引擎时区本地化，夏令时跳变点会前移）。
    """
    if not isinstance(getattr(raw, "dtype", None), pd.DatetimeTZDtype):
        return False
    if len(raw) == 0:
        return False
    first = raw.iloc[0] if isinstance(raw, pd.Series) else raw[0]
    if first is pd.NaT:
        return True
    return not _is_local_midnight(pd.Timestamp(first).tz_convert(timezone))


def _activate_session_symbols(
    resolver: Any,
    symbols: Iterable[str],
    asset_type_of: Callable[[str], Any],
    known_asset_types: Optional[Dict[str, Any]] = None,
    *,
    underlying_of: Callable[[str], Optional[str]],
    known_underlyings: Optional[Dict[str, Optional[str]]] = None,
) -> Tuple[Any, ...]:
    """把将注册为合约的标的设为解析器的在用标的，并下发期权→标的映射.

    须与引擎 ``ensure_session_resolver`` 的在用集合（全部已登记合约）一致：只有日期
    的数据改写到会话级收盘 ``session_day_end``，它取所有在用时段表收盘的最大值。
    ``known_asset_types`` 给出已知资产类型的标的（如存档里已有的合约），其余按
    ``asset_type_of`` 解析。

    期权→标的映射口径同引擎：在用标的中资产类型为期权、标的代码非空的合约。
    ``known_underlyings`` 与 ``known_asset_types`` 对应（存档合约的标的），其余按
    ``underlying_of`` 解析。商品期权据此跟随标的期货的时段表，否则预检（带时刻
    日线的识别、只有日期数据的改写）会按 CN_OPTION 判断，与引擎不一致。

    返回本次在用配置的签名（标的、资产类型与期权→标的映射），供收盘缓存作键。
    """
    known = known_asset_types or {}
    known_u = known_underlyings or {}
    pairs: List[Tuple[str, Any]] = []
    underlyings: Dict[str, str] = {}
    for sym in dict.fromkeys(str(s) for s in symbols):
        in_known = sym in known
        asset_type = known[sym] if in_known else asset_type_of(sym)
        pairs.append((sym, asset_type))
        if asset_type != AssetType.Option:
            continue
        underlying = known_u.get(sym) if in_known else underlying_of(sym)
        if underlying is not None and underlying.strip():
            underlyings[sym] = underlying
    resolver.set_option_underlyings(underlyings)
    resolver.set_active(pairs)
    return (
        tuple((sym, str(asset_type)) for sym, asset_type in pairs),
        tuple(sorted(underlyings.items())),
    )


def _next_local_midnights_ns(day_numbers: Sequence[int], timezone: str) -> np.ndarray:
    """各日序号（距 1970-01-01 的天数）的次日本地 0 点（UTC 纳秒），整批换算.

    逐日 ``pd.Timestamp(...).tz_localize`` 单次约 18 微秒，长区间日线回测里占到总
    耗时的三成；整批换算每日约 0.1 微秒。次日 0 点因夏令时不存在时与逐日写法一样
    抛 ``ValueError``。
    """
    naive = (np.asarray(day_numbers, dtype=np.int64) + 1).astype("datetime64[D]")
    localized = pd.DatetimeIndex(naive).tz_localize(timezone)
    return localized.as_unit("ns").astype(np.int64).to_numpy()


def _date_only_close_ns(
    resolver: Any,
    day: dt_module.date,
    timezone: str,
    next_midnight: Optional[int] = None,
) -> int:
    """会话级收盘时刻（UTC 纳秒，同日所有标的相同）；落在次日 0 点时减 1ns.

    同日所有标的改写到同一时刻，日线才在同一个切片里：按标的各自收盘改写时，
    混合时段表（如股票 15:00 与国债期货 15:15）会把一天拆成两个切片。
    ``next_midnight`` 为已算好的次日本地 0 点（UTC 纳秒），不传时现算。
    """
    end = int(resolver.session_day_end(day))
    if next_midnight is None:
        next_midnight = int(
            pd.Timestamp(day + dt_module.timedelta(days=1)).tz_localize(timezone).value
        )
    return end - 1 if end == next_midnight else end


class _DateOnlyRewriter:
    """一次运行内只有日期数据的改写：会话级收盘时刻，遇非交易日日期告警一次.

    收盘时刻跨标的共享缓存：会话级收盘只取决于日期与解析器的在用配置（在用标的及
    其时段表、期权→标的映射），缓存按 ``在用配置编号 → {日序号: 收盘}`` 存放。在用
    配置须经 :meth:`activate` 设置：签名不同的配置分到不同编号，改了在用标的不会
    命中旧值（签名可能含上千个标的，只在设置时哈希一次，查缓存用整数编号）。
    """

    def __init__(
        self,
        resolver: Any,
        timezone: str,
        logger: Any,
        *,
        warn_non_session_day: bool = True,
    ) -> None:
        """绑定解析器、引擎时区与告警用 logger；在用标的经 :meth:`activate` 设置.

        ``warn_non_session_day=False``：未传 ``trading_calendar`` 的回测里，数据出现
        过行情的日期随后会并入交易日历（见 ``_calendar_adjustments_from_data``），
        不存在“数据落在非交易日”的情况，不告警。
        """
        self.resolver = resolver
        self.timezone = timezone
        self._logger = logger
        self._warned = not warn_non_session_day
        self._active_ids: Dict[Any, int] = {}
        self._active_id = -1  # 未经 activate：解析器按构造时的在用配置
        self._close_cache: Dict[int, Dict[int, int]] = {}

    def activate(
        self,
        symbols: Iterable[str],
        asset_type_of: Callable[[str], Any],
        known_asset_types: Optional[Dict[str, Any]] = None,
        *,
        underlying_of: Callable[[str], Optional[str]],
        known_underlyings: Optional[Dict[str, Optional[str]]] = None,
    ) -> None:
        """设置解析器在用标的（同 ``_activate_session_symbols``）并更新缓存键."""
        signature = _activate_session_symbols(
            self.resolver,
            symbols,
            asset_type_of,
            known_asset_types,
            underlying_of=underlying_of,
            known_underlyings=known_underlyings,
        )
        self._active_id = self._active_ids.setdefault(signature, len(self._active_ids))

    def close_ns(self, day: dt_module.date) -> int:
        """``day`` 的会话级收盘（UTC 纳秒）；``day`` 不是交易日时首次告警."""
        return self._close_by_day_number((day - _EPOCH_DATE).days, day)

    def close_ns_for_day_numbers(self, day_numbers: Sequence[int]) -> np.ndarray:
        """按日序号（距 1970-01-01 的天数）批量求会话级收盘，顺序即求值顺序."""
        numbers = [int(n) for n in day_numbers]
        cache = self._close_cache.setdefault(self._active_id, {})
        missing = [n for n in dict.fromkeys(numbers) if n not in cache]
        midnights: Dict[int, int] = {}
        if len(missing) > 1:
            try:
                midnights = dict(
                    zip(
                        missing,
                        _next_local_midnights_ns(missing, self.timezone).tolist(),
                    )
                )
            except ValueError:
                # 某日的次日 0 点因夏令时不存在：退回逐日求值，在该日照常报错
                midnights = {}
        return np.array(
            [
                self._close_by_day_number(n, next_midnight=midnights.get(n))
                for n in numbers
            ],
            dtype=np.int64,
        )

    def _close_by_day_number(
        self,
        number: int,
        day: Optional[dt_module.date] = None,
        next_midnight: Optional[int] = None,
    ) -> int:
        cache = self._close_cache.setdefault(self._active_id, {})
        cached = cache.get(number)
        if cached is not None:
            return cached
        if day is None:
            day = _EPOCH_DATE + dt_module.timedelta(days=number)
        if not self._warned and not self.resolver.is_session_day(day):
            self._warned = True
            self._logger.warning(
                "只有日期的数据含非交易日 %s（按会话交易日历），该日数据改写到当日"
                "收盘时刻后会归入下一交易日；请检查数据日期或 trading_calendar"
                "（同类情况不再提示）",
                day.isoformat(),
            )
        value = _date_only_close_ns(self.resolver, day, self.timezone, next_midnight)
        cache[number] = value
        return value


_INTERVAL_UNKNOWN = np.iinfo(np.int64).min
_ONE_DAY_NS = 86_400_000_000_000
# 相邻 bar 间隔不小于该值才视为“像日线”（容忍夏令时等 1h 级偏差）
_DAILY_GAP_MIN_NS = 20 * 3_600_000_000_000


class _StampedDailyInferrer:
    """识别打在非 0 点时刻、未声明 freq 的日线及更长周期 K 线，并为它们补 bar 区间.

    判据：同一标的至少 2 根、相邻时间戳间隔不小于 20 小时、没有本地 0 点的行，且
    出现过的每个时刻都不落在连续竞价（各根的时刻不必相同，如半日市提前收盘）。

    这类数据没有 bar 区间，按“时间戳前 1ns”判时段；时刻落在收盘集合竞价等非连续
    竞价时段时，这根 bar 会被判为该时段（``ctx.session``、``is_market_open()`` 随之
    变化），并按该时段撮合：市价单按这根 bar 的收盘价而非开盘价成交。识别到后按与
    只有日期数据相同的口径补区间起点（``时间戳 − 24h``），撮合与显式传 ``freq``
    一致；一次运行只告警一次，建议调用方显式声明周期。
    """

    def __init__(
        self,
        resolver: Any,
        timezone: str,
        asset_type_of: Callable[[str], Any],
        logger: Any,
    ) -> None:
        """绑定解析器（须已 set_active）、引擎时区、资产类型解析与 logger."""
        self.resolver = resolver
        self.timezone = timezone
        self.asset_type_of = asset_type_of
        self._logger = logger
        self._warned = False

    def starts_for(
        self,
        symbols: Any,
        ts_ns: Any,
        unknown: Any = None,
        *,
        symbol: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """按标的补带时刻日线的区间起点；没有任何命中时返回 None.

        ``symbols`` 是逐行标的名，单标的数据传 None 并用 ``symbol`` 指定；``unknown``
        是需要补区间的行掩码，缺省为全部行。命中的行填 ``时间戳 − 24h``，未命中的行
        填 ``_INTERVAL_UNKNOWN``。
        """
        ts = np.asarray(ts_ns, dtype=np.int64)
        count = len(ts)
        if count == 0:
            return None
        mask = (
            np.ones(count, dtype=bool)
            if unknown is None
            else np.asarray(unknown, dtype=bool)
        )
        if not bool(mask.any()):
            return None
        out = np.full(count, _INTERVAL_UNKNOWN, dtype=np.int64)
        hit = False
        for group_symbol, rows in self._groups(symbols, symbol, count):
            rows = rows[mask[rows]]
            if len(rows) < 2:
                continue
            starts = self._detect(group_symbol, ts[rows])
            if starts is None:
                continue
            out[rows] = starts
            hit = True
        return out if hit else None

    @staticmethod
    def _groups(
        symbols: Any, symbol: Optional[str], count: int
    ) -> List[Tuple[Optional[str], np.ndarray]]:
        """按标的切出行号；``symbols`` 为 None 时视为单序列."""
        if symbols is None:
            return [(symbol, np.arange(count))]
        sym_arr = np.asarray(symbols, dtype=object)
        if len(sym_arr) != count:
            return []
        codes, uniques = pd.factorize(sym_arr, sort=False)
        # 一次稳定排序切出各标的的行号：逐标的做 codes == code 是 O(行数 × 标的数)
        order = np.argsort(codes, kind="stable")
        sorted_codes = codes[order]
        bounds = np.flatnonzero(np.diff(sorted_codes)) + 1
        groups: List[Tuple[Optional[str], np.ndarray]] = []
        for rows in np.split(order, bounds):
            code = int(codes[rows[0]])
            groups.append((None if code < 0 else str(uniques[code]), rows))
        return groups

    def _detect(self, symbol: Optional[str], ts: np.ndarray) -> Optional[np.ndarray]:
        """一组时间戳若像带时刻的日线，返回逐行 ``ts − 24h``；否则 None."""
        if len(ts) < 2:
            return None
        ts = np.asarray(ts, dtype=np.int64)
        if int(np.diff(np.sort(ts)).min()) < _DAILY_GAP_MIN_NS:
            return None
        local = (
            pd.DatetimeIndex(ts.astype("datetime64[ns]"))
            .tz_localize("UTC")
            .tz_convert(self.timezone)
        )
        # 按本地挂钟整数取模求时刻，不调用 normalize（慢，且当日 0 点因夏令时
        # 不存在时会报错）
        wall, per_day = _local_wall_units(local)
        tod = wall % per_day
        # 各根的时刻不必相同（半日市提前收盘等）：相邻间隔已保证不是日内数据。
        # 含本地 0 点的不补：0 点的 bar 归前一日，补 24h 会把它算到前一交易日。
        times, first_rows = np.unique(tod, return_index=True)
        if int(times[0]) == 0:
            return None
        # 每个时刻取首次出现的那根判时段，全部不在连续竞价才补：有时刻落在连续竞价
        # 时，要么按时刻撮合本来就对（期货日盘 15:00），要么是稀疏的日内数据（一根
        # 夜盘加一根盘中），补了会把它们的真实时段盖掉
        asset_type = self.asset_type_of(str(symbol))
        for row in first_rows.tolist():
            try:
                _, session = self.resolver.resolve_instant(
                    str(symbol), int(ts[row]) - 1, asset_type
                )
            except Exception:
                return None
            if session == TradingSession.Continuous:
                return None
        hit = int(first_rows[0])
        if not self._warned:
            self._warned = True
            self._logger.warning(
                "标的 %s 的数据看起来是打在 %s%s的日线（或更长周期的 K 线），"
                "但未传 freq：已按时间戳−24h 补 bar 区间，撮合与传 freq 一致"
                '（建议显式传 freq="1d" 等声明周期；同类情况不再提示）',
                symbol,
                local[hit].strftime("%H:%M"),
                " 等时刻" if len(times) > 1 else " ",
            )
        return ts - _ONE_DAY_NS


@dataclass(frozen=True)
class _BarPeriod:
    """``freq`` 声明的 bar 周期.

    ``calendar`` 为假时 ``ns`` 是固定长度，区间起点 = 时间戳 − ``ns``。为真时是
    日历周期（周、月、季、年）：同一品种里区间起点取上一根的时间戳，``ns`` 只是
    该品种第一根用的名义长度。
    """

    ns: int
    calendar: bool = False


def _calendar_interval_starts(
    ts_ns: Any, symbols: Optional[Any], first_ns: int
) -> np.ndarray:
    """日历周期的区间起点：同品种里比本行早的最近一个时间戳，第一根取 ts − 名义长度.

    “上一根”按品种分别取（``symbols`` 为 None 视为单一品种），按时间排序后取，与
    行情源投递前按时间排序一致；同一品种同一时间戳的重复行照旧都保留，共用同一个
    更早的时间戳作起点（起点必须早于终点）。
    """
    ts = np.asarray(ts_ns, dtype=np.int64)
    n = len(ts)
    if n == 0:
        return ts.copy()
    if symbols is None:
        codes = np.zeros(n, dtype=np.int64)
    else:
        codes = pd.factorize(np.asarray(symbols, dtype=object), sort=False)[0]
    order = np.lexsort((ts, codes))
    sorted_ts = ts[order]
    sorted_codes = codes[order]
    new_run = np.ones(n, dtype=bool)
    new_run[1:] = (sorted_codes[1:] != sorted_codes[:-1]) | (
        sorted_ts[1:] != sorted_ts[:-1]
    )
    run_ts = sorted_ts[new_run]
    run_codes = sorted_codes[new_run]
    run_starts = run_ts - int(first_ns)
    same_symbol = run_codes[1:] == run_codes[:-1]
    run_starts[1:] = np.where(same_symbol, run_ts[:-1], run_starts[1:])
    out = np.empty(n, dtype=np.int64)
    out[order] = run_starts[np.cumsum(new_run) - 1]
    return out


def _bar_interval_starts(
    ts_ns: np.ndarray,
    *,
    date_only: bool,
    period: Optional[_BarPeriod],
    symbols: Optional[Any] = None,
    symbol: Optional[str] = None,
    fixer: Optional[_StampedDailyInferrer] = None,
) -> Optional[np.ndarray]:
    """Bar 区间起点.

    日历周期按同品种上一根取（只有日期的数据先已改写到收盘时刻）；只有日期的
    数据取 24h 前，声明了固定周期取 ts−周期；都没有时交给带时刻日线的识别器补，
    仍未知为 None。
    """
    if period is not None and period.calendar:
        return _calendar_interval_starts(ts_ns, symbols, period.ns)
    if date_only:
        return ts_ns.astype(np.int64) - _ONE_DAY_NS
    if period is not None:
        return ts_ns.astype(np.int64) - int(period.ns)
    if fixer is not None:
        return fixer.starts_for(symbols, ts_ns, symbol=symbol)
    return None


def _masked_interval_starts(
    ts_ns: np.ndarray,
    rewritten: np.ndarray,
    period: Optional[_BarPeriod],
    symbols: Any,
    fixer: Optional[_StampedDailyInferrer] = None,
) -> Optional[np.ndarray]:
    """多标的数据：被只有日期改写的行按日线取起点，其余行按声明周期（未声明则未知）.

    日历周期不区分是否改写，全部行按同品种上一根取。未声明周期时，未知行交给
    带时刻日线的识别器补区间。
    """
    ts_ns = np.asarray(ts_ns, dtype=np.int64)
    if period is not None and period.calendar:
        return _calendar_interval_starts(ts_ns, symbols, period.ns)
    rest = _bar_interval_starts(ts_ns, date_only=False, period=period)
    if not rewritten.any():
        if rest is None and fixer is not None:
            rest = fixer.starts_for(symbols, ts_ns)
        return rest
    daily = cast(np.ndarray, _bar_interval_starts(ts_ns, date_only=True, period=None))
    if rest is None:
        rest = np.full(len(ts_ns), _INTERVAL_UNKNOWN, dtype=np.int64)
    masked = cast(np.ndarray, np.where(rewritten, daily, rest))
    if fixer is not None:
        unknown = masked == _INTERVAL_UNKNOWN
        if bool(unknown.any()):
            inferred = fixer.starts_for(symbols, ts_ns, unknown)
            if inferred is not None:
                masked = cast(
                    np.ndarray,
                    np.where(
                        unknown & (inferred != _INTERVAL_UNKNOWN), inferred, masked
                    ),
                )
    return masked


def _ensure_feed_sorted(feed: Any, logger: Any) -> None:
    """调用方自建的 ``DataFeed``：没按时间排序时排好并告警一次.

    逐个标的装入后忘了 ``feed.sort()`` 时，K 线是“标的在前、时间在后”的顺序；
    引擎按到达顺序处理事件，在这样的数据上时钟来回跳，结果不可信且明显变慢。
    """
    if feed.is_sorted():
        return
    logger.warning(
        "传入的 DataFeed 没有按时间戳排序（常见于逐个标的 add_arrays / add_bars 后"
        "没有调用 feed.sort()）：已自动按时间戳排序后回测，建议装完数据后显式调用 "
        "feed.sort()"
    )
    feed.sort()


def _fill_feed_interval_starts(
    feed: Any,
    fixer: _StampedDailyInferrer,
    activate: Callable[[List[str]], None],
) -> None:
    """调用方自建的 ``DataFeed``：给区间未知的带时刻日线补区间起点.

    feed 里的 K 线不经过 DataFrame 路径，这里从 feed 读出尚未投递的 K 线索引，交给
    同一个识别器判断后写回；已带区间的行不动。``activate`` 用 feed 里的标的设置
    解析器的在用标的。流式文件等无法枚举的 feed 不处理。
    """
    index = feed.pending_bar_index()
    if index is None:
        return
    ts, codes, names, starts = index
    unknown = np.asarray(starts, dtype=np.int64) == _INTERVAL_UNKNOWN
    if not bool(unknown.any()):
        return
    activate([str(name) for name in names])
    symbols = np.asarray(names, dtype=object)[np.asarray(codes, dtype=np.int64)]
    inferred = fixer.starts_for(symbols, ts, unknown)
    if inferred is not None:
        feed.fill_interval_starts(inferred)


def _feed_event_index(feed: Any) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """``DataFeed`` 里尚未投递的 K 线：时间戳（UTC 纳秒，升序）及对应标的编号.

    与 :func:`_sorted_event_index` 同形，供没有数据表的输入（调用方自建的
    ``DataFeed``、含 Tick 的列表）推交易日与截面时刻；标的只用来分组，给编号即可。
    流式文件等无法枚举的 feed、或里面没有 K 线时返回 None。
    """
    index = feed.pending_bar_index()
    if index is None:
        return None
    ns = np.asarray(index[0], dtype=np.int64)
    if len(ns) == 0:
        return None
    codes = np.asarray(index[1], dtype=np.int64)
    if bool((ns[1:] < ns[:-1]).any()):
        order = np.argsort(ns, kind="stable")
        ns, codes = ns[order], codes[order]
    return ns, codes


def _arrays_interval_starts(
    arrays: Tuple[Any, ...],
    *,
    date_only: bool,
    period: Optional[_BarPeriod],
    fixer: Optional[_StampedDailyInferrer] = None,
) -> Optional[np.ndarray]:
    """``dataframe_to_arrays`` 结果的区间起点列（时间戳在 ``arrays[0]``）."""
    return _bar_interval_starts(
        np.asarray(arrays[0], dtype=np.int64),
        date_only=date_only,
        period=period,
        symbols=arrays[7],
        symbol=arrays[6],
        fixer=fixer,
    )


_BAR_FREQ_PATTERN = re.compile(
    r"^\s*(\d*)\s*(min|h|day|d|week|w|month|mon|quarter|q|year|y)\s*$",
    re.IGNORECASE,
)
_BAR_FREQ_UNITS: Dict[str, _BarPeriod] = {
    "min": _BarPeriod(60 * 10**9),
    "h": _BarPeriod(3600 * 10**9),
    "d": _BarPeriod(_ONE_DAY_NS),
    "day": _BarPeriod(_ONE_DAY_NS),
    # 日历周期：ns 是该品种第一根的名义长度（取偏大的值）
    "w": _BarPeriod(7 * _ONE_DAY_NS, calendar=True),
    "week": _BarPeriod(7 * _ONE_DAY_NS, calendar=True),
    "mon": _BarPeriod(31 * _ONE_DAY_NS, calendar=True),
    "month": _BarPeriod(31 * _ONE_DAY_NS, calendar=True),
    "q": _BarPeriod(92 * _ONE_DAY_NS, calendar=True),
    "quarter": _BarPeriod(92 * _ONE_DAY_NS, calendar=True),
    "y": _BarPeriod(366 * _ONE_DAY_NS, calendar=True),
    "year": _BarPeriod(366 * _ONE_DAY_NS, calendar=True),
}


def _parse_bar_period(freq: Optional[str]) -> Optional[_BarPeriod]:
    """``freq`` 声明的 bar 周期；未声明为 None.

    与 tick 聚合用的 ``parse_freq_to_interval_min`` 不同，bar 周期可以是日与日历
    周期：接受 ``Nmin`` / ``Nh`` / ``Nd`` / ``Nday``，以及 ``Nw`` / ``Nmon`` /
    ``Nq`` / ``Ny``（全称 week / month / quarter / year 同样接受）。大小写不敏感，
    省略 N 视为 1，如 ``"D"`` 即 1 天、``"1w"`` 即 1 周。月不用 ``m`` / ``M``。
    """
    if freq is None:
        return None
    match = _BAR_FREQ_PATTERN.match(str(freq))
    value = int(match.group(1) or 1) if match else 0
    if match is None or value <= 0:
        raise ValueError(
            f"freq={freq!r} 无法解析为 bar 周期。bar 数据的 freq 写成“正整数 + 单位”，"
            "单位为 min（分钟）、h（小时）、d 或 day（日）、w（周）、mon（月）、"
            "q（季）、y（年），周月季年也可写全称 week / month / quarter / year，"
            "大小写不敏感，省略数字视为 1，如 '1min'、'5min'、"
            "'1h'、'1d'、'D'、'1w'、'1mon'、'1q'、'1y'；月不能写成 m 或 M（与分钟"
            "混淆）。秒级周期请先用 akquant.feed_adapter 的 resample() 重采样"
        )
    unit = _BAR_FREQ_UNITS[match.group(2).lower()]
    return _BarPeriod(value * unit.ns, calendar=unit.calendar)


def _rewrite_date_only_utc(
    utc_times: pd.DatetimeIndex,
    rewriter: _DateOnlyRewriter,
) -> Optional[pd.DatetimeIndex]:
    """一组 UTC 时间若全为引擎时区本地 0 点，返回改写到收盘时刻的新时间，否则 None."""
    local = utc_times.tz_convert(rewriter.timezone)
    if not _local_midnight_only(local):
        return None
    wall, per_day = _local_wall_units(local)
    # 按首次出现顺序去重求值（非交易日告警的日期与逐行求值时相同），再按行回填
    codes, day_numbers = pd.factorize(wall // per_day, sort=False)
    closes = rewriter.close_ns_for_day_numbers(day_numbers.tolist())
    return pd.DatetimeIndex(pd.to_datetime(closes[codes], unit="ns", utc=True))


def _frame_time_source(df: pd.DataFrame) -> Optional[Tuple[Optional[str], Any]]:
    """取 ``dataframe_to_arrays`` 实际读取的时间来源：(列名或 None 表示索引, 原始值)."""
    col = resolve_columns(df).get("timestamp")
    if col is not None:
        return col, df[col]
    if isinstance(df.index, pd.DatetimeIndex):
        return None, df.index
    return None


def _to_utc_index(raw: Any, tz: Optional[str] = None) -> pd.DatetimeIndex:
    """按行情数据口径转 UTC：naive 视为引擎时区 ``tz``（缺省上海）."""
    idx = pd.DatetimeIndex(pd.to_datetime(raw, errors="coerce"))
    if idx.tz is None:
        idx = idx.tz_localize(
            tz or DEFAULT_INPUT_TIMEZONE,
            ambiguous="NaT",
            nonexistent="shift_forward",
        )
    return cast(pd.DatetimeIndex, idx.tz_convert("UTC").as_unit("ns"))


def _replace_frame_times(
    df: pd.DataFrame, source_col: Optional[str], new_utc: pd.DatetimeIndex
) -> pd.DataFrame:
    """把时间来源列、``timestamp`` 列与 DatetimeIndex 按行位置替换为 ``new_utc``."""
    out = df.copy()
    targets = {c for c in (source_col, "timestamp") if c is not None}
    for col in targets:
        if col not in out.columns:
            continue
        if col != source_col and not pd.api.types.is_datetime64_any_dtype(out[col]):
            continue
        out[col] = new_utc
    if isinstance(out.index, pd.DatetimeIndex):
        out.index = new_utc
    return out


def _rewrite_date_only_frame(
    df: pd.DataFrame, rewriter: _DateOnlyRewriter
) -> Tuple[pd.DataFrame, bool]:
    """单标的 DataFrame：全部时间为本地 0 点（只有日期）时改写到交易日收盘时刻.

    返回 ``(新 DataFrame, 是否改写)``。
    """
    if df.empty:
        return df, False
    source = _frame_time_source(df)
    if source is None:
        return df, False
    source_col, raw = source
    if _aware_first_not_local_midnight(raw, rewriter.timezone):
        return df, False
    new_utc = _rewrite_date_only_utc(_to_utc_index(raw, rewriter.timezone), rewriter)
    if new_utc is None:
        return df, False
    return _replace_frame_times(df, source_col, new_utc), True


def _rewrite_date_only_multi_symbol_frame(
    df: pd.DataFrame,
    rewriter: _DateOnlyRewriter,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """带 ``symbol`` 列的多标的 DataFrame：逐标的判断并改写，行顺序不变.

    返回 ``(新 DataFrame, 按行位置的“已改写”布尔掩码)``。
    """
    rewritten = np.zeros(len(df), dtype=bool)
    if df.empty or "symbol" not in df.columns:
        return df, rewritten
    source = _frame_time_source(df)
    if source is None:
        return df, rewritten
    source_col, raw = source
    utc = _to_utc_index(raw, rewriter.timezone)
    merged = utc.tz_localize(None).to_numpy(copy=True)
    # 按标的分组的行位置（首次出现顺序、组内升序）；逐标的整列比较是 O(行数×标的数)
    codes, uniques = pd.factorize(df["symbol"].astype(str).to_numpy(), sort=False)
    order = np.argsort(codes, kind="stable")
    ends = np.cumsum(np.bincount(codes, minlength=len(uniques)))
    for k in range(len(uniques)):
        positions = order[(ends[k - 1] if k else 0) : ends[k]]
        new_utc = _rewrite_date_only_utc(utc[positions], rewriter)
        if new_utc is None:
            continue
        merged[positions] = new_utc.tz_localize(None).to_numpy()
        rewritten[positions] = True
    if not rewritten.any():
        return df, rewritten
    new_index = pd.DatetimeIndex(merged).tz_localize("UTC")
    return _replace_frame_times(df, source_col, new_index), rewritten


def _with_interval_start(old: Bar, timestamp: int, interval_start: int) -> Bar:
    """复制 ``old``，换上新的时间戳与区间起点."""
    return Bar(
        timestamp,
        old.open,
        old.high,
        old.low,
        old.close,
        old.volume,
        old.symbol,
        dict(old.extra),
        old.freq,
        interval_start,
    )


def _rewrite_date_only_bars(
    bars: List[Bar],
    rewriter: _DateOnlyRewriter,
    period: Optional[_BarPeriod] = None,
    fixer: Optional[_StampedDailyInferrer] = None,
) -> List[Bar]:
    """Bar 列表按标的分组：某标的全部 bar 为本地 0 点时改写该标的的时间戳.

    同时填区间起点（用户自带的 ``interval_start`` 原样保留）：日历周期按同标的
    上一根（改写后的）时间戳取；否则被改写的 bar 取改写后时间戳前 24h，未改写且
    声明了周期 ``period`` 时取时间戳前一个周期；都没有时交给 ``fixer`` 识别固定
    时刻日线并按 24h 补。
    返回新列表；改动的 bar 是新建的副本，不修改调用方传入的对象。
    """
    by_symbol: Dict[str, List[int]] = {}
    for pos, bar in enumerate(bars):
        by_symbol.setdefault(str(bar.symbol), []).append(pos)
    out = list(bars)
    calendar = period is not None and period.calendar
    for symbol, positions in by_symbol.items():
        stamps = np.asarray(
            [int(bars[pos].timestamp) for pos in positions], dtype=np.int64
        )
        utc = pd.DatetimeIndex(pd.to_datetime(stamps, unit="ns", utc=True))
        new_utc = _rewrite_date_only_utc(utc, rewriter)
        if new_utc is not None:
            stamps = (
                new_utc.tz_localize(None)
                .to_numpy(dtype="datetime64[ns]")
                .astype(np.int64)
            )
        rewritten = new_utc is not None
        if calendar:
            starts = _calendar_interval_starts(
                stamps, None, cast(_BarPeriod, period).ns
            )
        elif rewritten:
            starts = stamps - _ONE_DAY_NS
        elif period is not None:
            starts = stamps - int(period.ns)
        else:
            unknown = np.asarray(
                [bars[pos].interval_start is None for pos in positions], dtype=bool
            )
            if fixer is None or not bool(unknown.any()):
                continue
            inferred = fixer.starts_for(None, stamps, unknown, symbol=symbol)
            if inferred is None:
                continue
            starts = inferred
        for pos, ts, start in zip(positions, stamps.tolist(), starts.tolist()):
            old = bars[pos]
            if old.interval_start is not None:
                if rewritten:
                    out[pos] = _with_interval_start(old, ts, int(old.interval_start))
                continue
            if int(start) == _INTERVAL_UNKNOWN:
                continue
            out[pos] = _with_interval_start(old, ts, int(start))
    return out


def rewrite_date_only_bars_for_session(
    bars: List[Bar],
    *,
    instruments: Sequence[Any],
    sessions: Optional[SessionsMap],
    trading_calendar: Optional[List[dt_module.date]],
    timezone: str,
    logger: Any,
) -> List[Bar]:
    """按会话配置改写只有日期的 bar（实盘 replay 用，与回测同一实现）.

    解析器按与引擎相同的配置构造（``sessions``、``trading_calendar``、
    ``timezone``），在用标的为全部 ``instruments``（与引擎“全部已登记合约”一致）。
    某标的全部 bar 为本地 0 点时改写到会话级收盘时刻、区间起点取 24h 前；其余
    bar 原样返回。
    """
    if not bars:
        return list(bars)
    resolver = SessionResolver(
        sessions=sessions, trading_calendar=trading_calendar, timezone=timezone
    )
    asset_types = {str(inst.symbol): inst.asset_type for inst in instruments}
    underlyings = {
        str(inst.symbol): getattr(inst, "underlying_symbol", None)
        for inst in instruments
    }
    rewriter = _DateOnlyRewriter(resolver, timezone, logger)
    rewriter.activate(
        asset_types,
        lambda sym: asset_types.get(sym),
        underlying_of=lambda sym: underlyings.get(sym),
    )
    fixer = _StampedDailyInferrer(
        resolver, timezone, lambda sym: asset_types.get(sym), logger
    )
    return _rewrite_date_only_bars(bars, rewriter, None, fixer)
