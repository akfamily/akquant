from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Protocol, Union, cast

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

from .akquant import AssetType, Bar, SessionResolver, WindowAggregator
from .log import get_logger
from .sessions_config import (
    SessionsArg,
    normalize_sessions,
    normalize_trading_calendar,
)
from .utils import load_bar_from_df


@dataclass(frozen=True)
class FeedSlice:
    """Data request window for a single symbol."""

    symbol: str
    start_time: pd.Timestamp | None = None
    end_time: pd.Timestamp | None = None
    # Timezone for the run: naive start/end bounds AND naive source index values
    # are both interpreted in it (default Asia/Shanghai when None).
    timezone: str | None = None


class DataFeedAdapter(Protocol):
    """Protocol for external feed adapters."""

    name: str

    def load(self, request: FeedSlice) -> pd.DataFrame:
        """Load market data for one request window."""
        ...


LabelKind = Literal["right", "left"]
SessionWindow = tuple[str, str]
AlignKind = Literal["session", "global"]
AssetTypeArg = Union[AssetType, str, Mapping[str, Union[AssetType, str]], None]
DEFAULT_INPUT_TIMEZONE = "Asia/Shanghai"


class BasePandasFeedAdapter:
    """Base adapter that normalizes pandas-based sources."""

    name = "base"
    required_columns = ("open", "high", "low", "close", "volume")

    def normalize(self, frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Normalize frame into canonical OHLCV schema."""
        data = frame.copy()
        if not isinstance(data.index, pd.DatetimeIndex):
            for candidate in ("date", "timestamp", "datetime", "time"):
                if candidate in data.columns:
                    data = data.set_index(candidate)
                    break
        if not isinstance(data.index, pd.DatetimeIndex):
            data.index = pd.to_datetime(data.index)
        if "symbol" not in data.columns:
            data["symbol"] = symbol
        missing = [c for c in self.required_columns if c not in data.columns]
        if missing:
            raise ValueError(f"missing required columns: {missing}")
        return cast(pd.DataFrame, data)

    def to_bars(self, frame: pd.DataFrame, symbol: str | None = None) -> list[Bar]:
        """Convert normalized frame into Bar objects."""
        return load_bar_from_df(frame, symbol)

    def _clip_time_range(
        self,
        frame: pd.DataFrame,
        start_time: pd.Timestamp | None,
        end_time: pd.Timestamp | None,
        timezone: str | None = None,
    ) -> pd.DataFrame:
        data = frame
        if data.empty or not isinstance(data.index, pd.DatetimeIndex):
            return data
        compare_index = _localize_input_index(data.index, timezone)
        start_bound = _normalize_request_boundary(start_time, timezone)
        end_bound = _normalize_request_boundary(end_time, timezone)
        mask = pd.Series(True, index=data.index)
        if start_bound is not None:
            mask &= compare_index >= start_bound
        if end_bound is not None:
            mask &= compare_index <= end_bound
        data = data.loc[mask.to_numpy()]
        return cast(pd.DataFrame, data)

    def resample(
        self,
        freq: str,
        agg: Mapping[str, str] | None = None,
        label: LabelKind = "right",
        closed: LabelKind = "right",
        emit_partial: bool = True,
        sessions: SessionsArg | None = None,
        trading_calendar: Iterable[Any] | None = None,
        asset_type: AssetTypeArg = None,
        base_interval_min: int | None = None,
    ) -> "ResampledFeedAdapter":
        """按引擎窗口聚合器把源数据聚合到低频.

        与 ``replay(align="session")``、引擎 ``subscribe_bars``、``BarGenerator``
        走同一个窗口聚合器(:class:`akquant.WindowAggregator`): 日内窗口按
        (交易日, 交易块)切分, 日/周/月窗口按交易日切分(夜盘归下一交易日), 窗口
        右闭右标。``freq`` 支持整数分钟(``Nmin``)、整数小时(``Nh``)、``1d``/``1D``、
        ``1w``/``1W`` 与 ``1mon``/``1ME``; ``label``/``closed`` 只支持 ``"right"``。
        需要按 pandas ``resample`` 的全局时钟口径(其他周期、其他 label/closed)
        请用 ``replay(freq, align="global", ...)``。

        :param sessions: 代码前缀 → 时段模板名或自定义时段表, 同 ``run_backtest``
            的 ``sessions``。
        :param trading_calendar: 交易日列表, 同 ``run_backtest`` 的
            ``trading_calendar``。
        :param asset_type: 资产类型(决定默认时段表), 同 ``run_backtest``, 默认股票;
            也可传 ``{symbol: asset_type}``, 未列出的品种按股票。
        :param base_interval_min: 源数据 bar 周期(分钟); 不传时按相邻时间戳间隔的
            众数推断。
        :param emit_partial: ``False`` 时丢弃数据未到达标签的窗口中, 位于该交易日
            最后的那一个。
        """
        return ResampledFeedAdapter(
            source=self,
            freq=freq,
            agg=agg,
            label=label,
            closed=closed,
            emit_partial=emit_partial,
            sessions=sessions,
            trading_calendar=trading_calendar,
            asset_type=asset_type,
            base_interval_min=base_interval_min,
        )

    def replay(
        self,
        freq: str,
        align: AlignKind = "session",
        emit_partial: bool = False,
        agg: Mapping[str, str] | None = None,
        label: LabelKind = "right",
        closed: LabelKind = "right",
        session_windows: list[SessionWindow] | None = None,
        sessions: SessionsArg | None = None,
        trading_calendar: Iterable[Any] | None = None,
        asset_type: AssetTypeArg = None,
        base_interval_min: int | None = None,
    ) -> "ReplayFeedAdapter":
        """Create a replay adapter view.

        ``align="session"``（默认）用引擎 ``subscribe_bars`` 同一个窗口聚合器
        (:class:`akquant.WindowAggregator`) 切分, 对同一数据、同一时段表产出相同的
        窗口: 日内窗口按(交易日, 交易块)切分, 股票、基金、期权的内置时段表从块内
        连续竞价起点起算(A 股 1h: 10:30、11:30、14:00、15:00), 其余时段表的标签为本地
        时钟 ceil 到周期但不超过块结束; 日/周/月窗口按交易日切分(夜盘归下一交易日),
        标签为周期最后一个交易日的收盘时刻。手写 ``session_windows`` 同样交给该
        聚合器(覆盖时段表, 不与引擎窗口错位)。

        ``align="global"`` 按 pandas ``resample`` 的全局时钟在请求时区
        (``FeedSlice.timezone``, 缺省 ``Asia/Shanghai``)分桶, 不做交易时段/交易日
        切分, 支持任意 pandas 周期与 ``label``/``closed``; 不接受时段相关参数
        (``session_windows``/``sessions``/``trading_calendar``/``asset_type``/
        ``base_interval_min``)。

        ``align="session"`` 只支持整数分钟(``Nmin``)、整数小时(``Nh``)、
        ``1d``/``1D``、``1w``/``1W`` 与 ``1mon``/``1ME`` 周期及
        ``label="right", closed="right"``。

        :param sessions: 代码前缀 → 时段模板名或自定义时段表, 同 ``run_backtest``
            的 ``sessions``。
        :param trading_calendar: 交易日列表, 同 ``run_backtest`` 的
            ``trading_calendar``。
        :param asset_type: 资产类型(决定默认时段表), 同 ``run_backtest``, 默认股票;
            也可传 ``{symbol: asset_type}``, 未列出的品种按股票。
        :param base_interval_min: 源数据 bar 周期(分钟); 不传时按相邻时间戳间隔的
            众数推断。
        :param emit_partial: ``False`` 时丢弃数据未到达标签的窗口中, 位于该交易日
            最后的那一个(即每个交易日的尾部未闭合窗口与数据末尾的窗口)。

        注意: 默认 ``align="session"`` 在中国时区(``FeedSlice.timezone`` 缺省即
        ``Asia/Shanghai``)下按 A 股交易块切分; 非中国市场或 24 小时数据须显式传
        ``FeedSlice(timezone=...)``, 并按需传 ``sessions=`` / ``asset_type=``。
        走聚合器时, open/high/low/close 任一为 NaN 的行在聚合前剔除, volume 的
        NaN 按 0 计。
        """
        return ReplayFeedAdapter(
            source=self,
            freq=freq,
            align=align,
            emit_partial=emit_partial,
            agg=agg,
            label=label,
            closed=closed,
            session_windows=session_windows,
            sessions=sessions,
            trading_calendar=trading_calendar,
            asset_type=asset_type,
            base_interval_min=base_interval_min,
        )


def _default_agg_mapping() -> dict[str, str]:
    return {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }


def _drop_partial_tail(
    frame: pd.DataFrame,
    last_timestamp: pd.Timestamp,
    freq: str,
    label: LabelKind,
) -> pd.DataFrame:
    if frame.empty:
        return frame
    if label == "right":
        return cast(pd.DataFrame, frame[frame.index <= last_timestamp])
    offset = to_offset(freq)
    end_index = pd.DatetimeIndex(frame.index) + offset
    mask = end_index <= last_timestamp
    return cast(pd.DataFrame, frame.loc[mask])


def _resample_ohlcv_frame(
    frame: pd.DataFrame,
    freq: str,
    agg: Mapping[str, str] | None = None,
    label: LabelKind = "right",
    closed: LabelKind = "right",
    emit_partial: bool = True,
    timezone: str | None = None,
) -> pd.DataFrame:
    """按 freq 聚合 OHLCV; 带时区的索引按 ``timezone`` 分桶后转回原时区."""
    if frame.empty:
        return cast(pd.DataFrame, frame.copy())

    original_tz = frame.index.tz if isinstance(frame.index, pd.DatetimeIndex) else None
    if timezone and original_tz is not None:
        frame = frame.copy()
        frame.index = cast(pd.DatetimeIndex, frame.index).tz_convert(timezone)

    def _restore_tz(index: Any) -> Any:
        if (
            original_tz is not None
            and isinstance(index, pd.DatetimeIndex)
            and index.tz is not None
        ):
            return index.tz_convert(original_tz)
        return index

    agg_map = dict(_default_agg_mapping())
    if agg:
        agg_map.update(dict(agg))

    if "symbol" in frame.columns:
        grouped = frame.groupby(frame["symbol"].astype(str), sort=False)
        chunks: list[pd.DataFrame] = []
        for sym, group in grouped:
            source = group.drop(columns=["symbol"])
            used_agg = {k: v for k, v in agg_map.items() if k in source.columns}
            resampled = source.resample(freq, label=label, closed=closed).agg(
                cast(Any, used_agg)
            )
            if not emit_partial:
                resampled = _drop_partial_tail(
                    resampled,
                    last_timestamp=source.index.max(),
                    freq=freq,
                    label=label,
                )
            marker_cols = [
                c for c in ("open", "high", "low", "close") if c in resampled
            ]
            if marker_cols:
                resampled = resampled[resampled[marker_cols].notna().any(axis=1)]
            resampled = resampled.dropna(how="all")
            if resampled.empty:
                continue
            resampled["symbol"] = str(sym)
            chunks.append(resampled)
        if not chunks:
            empty = frame.iloc[0:0].copy()
            empty.index = _restore_tz(empty.index)
            return cast(pd.DataFrame, empty)
        result = pd.concat(chunks, axis=0)
        result = result.sort_index()
        result.index = _restore_tz(result.index)
        return result

    used_agg = {k: v for k, v in agg_map.items() if k in frame.columns}
    resampled = frame.resample(freq, label=label, closed=closed).agg(
        cast(Any, used_agg)
    )
    if not emit_partial:
        resampled = _drop_partial_tail(
            resampled,
            last_timestamp=frame.index.max(),
            freq=freq,
            label=label,
        )
    marker_cols = [c for c in ("open", "high", "low", "close") if c in resampled]
    if marker_cols:
        resampled = resampled[resampled[marker_cols].notna().any(axis=1)]
    resampled = resampled.dropna(how="all")
    resampled.index = _restore_tz(resampled.index)
    return cast(pd.DataFrame, resampled)


def _localize_input_index(
    index: pd.DatetimeIndex, timezone: str | None = None
) -> pd.DatetimeIndex:
    """Normalize input index to a timezone-aware series.

    Naive market data is interpreted in ``timezone`` (the run's timezone),
    defaulting to Asia/Shanghai, matching the main DataFrame -> Bar path.
    """
    if index.tz is None:
        return index.tz_localize(timezone or DEFAULT_INPUT_TIMEZONE)
    return index


def _normalize_request_boundary(
    boundary: pd.Timestamp | None,
    timezone: str | None,
) -> pd.Timestamp | None:
    if boundary is None:
        return None
    if boundary.tzinfo is None:
        return cast(
            pd.Timestamp, boundary.tz_localize(timezone or DEFAULT_INPUT_TIMEZONE)
        )
    return boundary


def _engine_window_freq(freq: str) -> str | None:
    """把频率写法转成窗口聚合器的 Nmin/Nh/1d/1w/1mon; 不支持的返回 None."""
    text_freq = str(freq).strip()
    if text_freq.lower() == "1mon":
        return "1mon"
    try:
        offset = to_offset(text_freq)
    except (TypeError, ValueError):
        return None
    n = int(getattr(offset, "n", 0))
    if n <= 0:
        return None
    if isinstance(offset, pd.offsets.Minute):
        return f"{n}min"
    if isinstance(offset, pd.offsets.Hour):
        return f"{n}h"
    if isinstance(offset, pd.offsets.Day) and n == 1:
        return "1d"
    if (
        isinstance(offset, pd.offsets.Week)
        and n == 1
        and getattr(offset, "weekday", None) == 6
    ):
        return "1w"
    if isinstance(offset, pd.offsets.MonthEnd) and n == 1:
        return "1mon"
    return None


def _engine_freq_or_raise(freq: str) -> str:
    """解析按时段/交易日聚合支持的周期; 不支持时报错并指向 align="global"."""
    window_freq = _engine_window_freq(freq)
    if window_freq is None:
        raise ValueError(
            f"freq={freq!r} 不支持按时段/交易日聚合：只支持整数分钟(Nmin)、"
            "整数小时(Nh)、日线(1d/1D)、周线(1w/1W)与月线(1mon/1ME)；"
            f"按 pandas 全局时钟重采样请用 replay(freq={freq!r}, align='global')"
        )
    return window_freq


def _resolve_asset_type(asset_type: AssetTypeArg, symbol: str) -> AssetType:
    from .bar_generator import _to_asset_type

    if asset_type is None:
        return AssetType.Stock
    if isinstance(asset_type, Mapping):
        value = asset_type.get(symbol)
        return AssetType.Stock if value is None else _to_asset_type(value)
    return _to_asset_type(asset_type)


def _infer_base_interval_min(ts_ns: np.ndarray) -> int | None:
    """相邻时间戳间隔的众数(分钟); 不是整分钟或数据不足时返回 None."""
    if ts_ns.size < 2:
        return None
    diffs = np.diff(ts_ns)
    diffs = diffs[diffs > 0]
    if diffs.size == 0:
        return None
    values, counts = np.unique(diffs, return_counts=True)
    mode = int(values[int(np.argmax(counts))])
    minute_ns = 60 * 1_000_000_000
    if mode % minute_ns != 0:
        return None
    return mode // minute_ns


def _engine_windows_for_symbol(
    source: pd.DataFrame,
    symbol: str,
    window_freq: str,
    used_agg: Mapping[str, str],
    emit_partial: bool,
    timezone: str,
    resolver: SessionResolver,
    asset_type: AssetType,
    base_interval_min: int | None,
    session_windows: list[SessionWindow] | None = None,
) -> pd.DataFrame:
    """用引擎窗口聚合器把单品种基础 bar 聚合成窗口(与 subscribe_bars 同口径).

    OHLCV 取聚合器的结果; ``agg`` 里的其他列(或改写了默认聚合方式的列)按聚合器
    给每行分配的窗口用 pandas 分组计算。
    """
    price_cols = ["open", "high", "low", "close"]
    source = source.loc[source[price_cols].notna().all(axis=1).to_numpy()]
    if source.empty:
        return source.iloc[0:0]
    source_index = pd.DatetimeIndex(source.index)
    local_index = _localize_input_index(source_index, timezone)
    utc_naive = local_index.tz_convert("UTC").tz_localize(None).as_unit("ns")
    ts_ns = np.ascontiguousarray(utc_naive.to_numpy().view(np.int64))
    volumes = (
        source["volume"].fillna(0.0).astype(float).to_numpy()
        if "volume" in source.columns
        else np.zeros(len(source))
    )
    base = (
        base_interval_min
        if base_interval_min is not None
        else _infer_base_interval_min(ts_ns)
    )
    aggregator = WindowAggregator(
        window_freq,
        session_windows=session_windows or None,
        base_interval_min=base,
        resolver=resolver,
        timezone=timezone,
        asset_types={symbol: asset_type},
    )

    # 整列喂入 Rust 聚合器(含收尾 flush), 拿回窗口与每行归属的窗口下标
    windows, row_window = aggregator.update_arrays(
        ts_ns,
        np.ascontiguousarray(source["open"].to_numpy(dtype=np.float64)),
        np.ascontiguousarray(source["high"].to_numpy(dtype=np.float64)),
        np.ascontiguousarray(source["low"].to_numpy(dtype=np.float64)),
        np.ascontiguousarray(source["close"].to_numpy(dtype=np.float64)),
        np.ascontiguousarray(volumes, dtype=np.float64),
        symbol,
        flush=True,
    )
    if not windows:
        return source.iloc[0:0]
    assigned = row_window >= 0

    labels = np.fromiter((b.timestamp for b in windows), np.int64, len(windows))
    keep = np.ones(len(windows), dtype=bool)
    if not emit_partial:
        last_ts = np.full(len(windows), np.iinfo(np.int64).min, dtype=np.int64)
        first_ts = np.full(len(windows), np.iinfo(np.int64).max, dtype=np.int64)
        np.maximum.at(last_ts, row_window[assigned], ts_ns[assigned])
        np.minimum.at(first_ts, row_window[assigned], ts_ns[assigned])
        warned = False

        def trading_day(ts: int) -> Any:
            nonlocal warned
            try:
                return resolver.resolve_instant(symbol, ts - 1, asset_type)[0]
            except ValueError as exc:
                # 数据超出交易日历覆盖范围等: 按本地日期判断, 只告警一次
                if not warned:
                    warned = True
                    get_logger("feed_adapter").warning(
                        "replay：%s 的部分数据无法按交易日解析（%s），"
                        "emit_partial=False 的尾部判断改按本地日期；"
                        "请传入覆盖全部数据日期的 trading_calendar",
                        symbol,
                        exc,
                    )
                return pd.Timestamp(ts, tz="UTC").tz_convert(timezone).date()

        # 数据未到达标签的窗口, 若是该交易日的最后一个窗口(或数据末尾)即为未闭合尾部
        for k in np.flatnonzero(last_ts < labels):
            if k == len(windows) - 1 or trading_day(int(first_ts[k])) != trading_day(
                int(first_ts[k + 1])
            ):
                keep[k] = False

    default_agg = _default_agg_mapping()
    columns: dict[str, Any] = {}
    extra_agg: dict[str, str] = {}
    for col, how in used_agg.items():
        if default_agg.get(col) == how:
            columns[col] = [float(getattr(b, col)) for b in windows]
        else:
            extra_agg[col] = how
    if extra_agg:
        grouped = (
            source.loc[assigned, list(extra_agg)]
            .groupby(row_window[assigned], sort=True)
            .agg(cast(Any, extra_agg))
            .reindex(range(len(windows)))
        )
        for col in extra_agg:
            columns[col] = grouped[col].to_numpy()

    index = pd.DatetimeIndex(labels, tz="UTC")
    if source_index.tz is not None:
        index = index.tz_convert(source_index.tz)
    else:
        index = index.tz_convert(timezone).tz_localize(None)
    index.name = source_index.name
    out = pd.DataFrame(
        {col: columns[col] for col in used_agg if col in columns}, index=index
    )
    return cast(pd.DataFrame, out.loc[keep])


def _replay_engine_frame(
    frame: pd.DataFrame,
    window_freq: str,
    agg: Mapping[str, str] | None,
    emit_partial: bool,
    timezone: str | None,
    sessions: SessionsArg | None,
    trading_calendar: Iterable[Any] | None,
    asset_type: AssetTypeArg,
    base_interval_min: int | None,
    symbol: str,
    session_windows: list[SessionWindow] | None = None,
) -> pd.DataFrame:
    tz = timezone or DEFAULT_INPUT_TIMEZONE
    resolver = SessionResolver(
        sessions=normalize_sessions(sessions),
        trading_calendar=normalize_trading_calendar(trading_calendar),
        timezone=tz,
    )
    agg_map = dict(_default_agg_mapping())
    if agg:
        agg_map.update(dict(agg))

    if "symbol" in frame.columns:
        by_symbol: Iterable[tuple[Any, pd.DataFrame]] = frame.groupby(
            frame["symbol"].astype(str), sort=False
        )
    else:
        by_symbol = [(symbol, frame)]

    chunks: list[pd.DataFrame] = []
    for sym, group in by_symbol:
        source = group.drop(columns=["symbol"]) if "symbol" in group.columns else group
        source = source.sort_index(kind="stable")
        used_agg = {k: v for k, v in agg_map.items() if k in source.columns}
        sym_name = str(sym)
        out = _engine_windows_for_symbol(
            source,
            sym_name,
            window_freq,
            used_agg,
            emit_partial,
            tz,
            resolver,
            _resolve_asset_type(asset_type, sym_name),
            base_interval_min,
            session_windows=session_windows,
        )
        if out.empty:
            continue
        if "symbol" in frame.columns:
            out["symbol"] = sym_name
        chunks.append(out)

    if not chunks:
        return cast(pd.DataFrame, frame.iloc[0:0].copy())
    result = pd.concat(chunks, axis=0)
    result = result.sort_index(kind="stable")
    return result


def _replay_ohlcv_frame(
    frame: pd.DataFrame,
    freq: str,
    align: AlignKind,
    agg: Mapping[str, str] | None = None,
    label: LabelKind = "right",
    closed: LabelKind = "right",
    emit_partial: bool = False,
    timezone: str | None = None,
    session_windows: list[SessionWindow] | None = None,
    sessions: SessionsArg | None = None,
    trading_calendar: Iterable[Any] | None = None,
    asset_type: AssetTypeArg = None,
    base_interval_min: int | None = None,
    symbol: str = "",
) -> pd.DataFrame:
    if align == "global":
        return _resample_ohlcv_frame(
            frame=frame,
            freq=freq,
            agg=agg,
            label=label,
            closed=closed,
            emit_partial=emit_partial,
            timezone=timezone,
        )
    window_freq = _engine_freq_or_raise(freq)
    if label != "right" or closed != "right":
        raise ValueError(
            "align='session' 走引擎窗口聚合，只支持 label='right', closed='right'；"
            "其他口径请用 align='global'"
        )
    if frame.empty:
        return cast(pd.DataFrame, frame.copy())
    return _replay_engine_frame(
        frame,
        window_freq,
        agg,
        emit_partial,
        timezone,
        sessions,
        trading_calendar,
        asset_type,
        base_interval_min,
        symbol,
        session_windows=session_windows,
    )


class ReplayFeedAdapter(BasePandasFeedAdapter):
    """Adapter view that replays high-frequency data on lower-frequency clock.

    ``align="session"``(默认)走引擎窗口聚合器(按交易日与交易块切分);
    ``align="global"`` 按 pandas ``resample`` 的全局时钟在请求时区分桶。
    """

    name = "replay"

    def __init__(
        self,
        source: Any,
        freq: str,
        align: AlignKind = "session",
        emit_partial: bool = False,
        agg: Mapping[str, str] | None = None,
        label: LabelKind = "right",
        closed: LabelKind = "right",
        session_windows: list[SessionWindow] | None = None,
        sessions: SessionsArg | None = None,
        trading_calendar: Iterable[Any] | None = None,
        asset_type: AssetTypeArg = None,
        base_interval_min: int | None = None,
    ) -> None:
        """Initialize replay view."""
        if align not in ("session", "global"):
            raise ValueError(
                "align must be one of: session/global（交易日聚合用 align='session' + "
                "freq='1D'，自然日聚合用 align='global'）"
            )
        if align == "global":
            session_args = [
                name
                for name, value in (
                    ("session_windows", session_windows),
                    ("sessions", sessions),
                    ("trading_calendar", trading_calendar),
                    ("asset_type", asset_type),
                    ("base_interval_min", base_interval_min),
                )
                if value is not None
            ]
            if session_args:
                raise ValueError(
                    "align='global' 按全局时钟分桶，不接受 "
                    + "、".join(session_args)
                    + "；需要按时段/交易日聚合请用 align='session'"
                )
        else:
            _engine_freq_or_raise(freq)
            if label != "right" or closed != "right":
                raise ValueError(
                    "align='session' 走引擎窗口聚合，只支持 label='right', "
                    "closed='right'；其他口径请用 align='global'"
                )
            if base_interval_min is not None and base_interval_min <= 0:
                raise ValueError(
                    "base_interval_min 必须为正整数（源数据 bar 的分钟数），"
                    "不知道时不传"
                )
        self.source = source
        self.freq = freq
        self.agg = dict(agg or {})
        self.align = align
        self.label = label
        self.closed = closed
        self.emit_partial = emit_partial
        self.session_windows = list(session_windows or [])
        self.sessions = normalize_sessions(sessions)
        self.trading_calendar = (
            list(trading_calendar) if trading_calendar is not None else None
        )
        self.asset_type = asset_type
        self.base_interval_min = base_interval_min

    def load(self, request: FeedSlice) -> pd.DataFrame:
        """Load source data and replay by configured alignment."""
        frame = self.source.load(request)
        normalized = self.normalize(frame, request.symbol)
        return _replay_ohlcv_frame(
            frame=normalized,
            freq=self.freq,
            align=self.align,
            agg=self.agg,
            label=self.label,
            closed=self.closed,
            emit_partial=self.emit_partial,
            timezone=request.timezone,
            session_windows=self.session_windows,
            sessions=self.sessions,
            trading_calendar=self.trading_calendar,
            asset_type=self.asset_type,
            base_interval_min=self.base_interval_min,
            symbol=str(request.symbol),
        )


class ResampledFeedAdapter(ReplayFeedAdapter):
    """按引擎窗口聚合器聚合源数据(``replay(align="session")`` 的便捷封装)."""

    name = "resampled"

    def __init__(
        self,
        source: Any,
        freq: str,
        agg: Mapping[str, str] | None = None,
        label: LabelKind = "right",
        closed: LabelKind = "right",
        emit_partial: bool = True,
        sessions: SessionsArg | None = None,
        trading_calendar: Iterable[Any] | None = None,
        asset_type: AssetTypeArg = None,
        base_interval_min: int | None = None,
    ) -> None:
        """Initialize resample view."""
        super().__init__(
            source=source,
            freq=freq,
            align="session",
            emit_partial=emit_partial,
            agg=agg,
            label=label,
            closed=closed,
            session_windows=None,
            sessions=sessions,
            trading_calendar=trading_calendar,
            asset_type=asset_type,
            base_interval_min=base_interval_min,
        )


class CSVFeedAdapter(BasePandasFeedAdapter):
    """CSV-backed feed adapter draft."""

    name = "csv"

    def __init__(
        self,
        path_template: str,
        read_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        """Initialize CSV adapter with a symbol path template."""
        self.path_template = path_template
        self.read_kwargs = dict(read_kwargs or {})

    def load(self, request: FeedSlice) -> pd.DataFrame:
        """Load and normalize CSV data for one symbol window."""
        path = Path(self.path_template.format(symbol=request.symbol))
        frame = pd.read_csv(path, **self.read_kwargs)
        data = self.normalize(frame, request.symbol)
        return self._clip_time_range(
            data, request.start_time, request.end_time, request.timezone
        )


class ParquetFeedAdapter(BasePandasFeedAdapter):
    """Parquet-backed feed adapter draft."""

    name = "parquet"

    def __init__(
        self,
        path_template: str,
        read_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        """Initialize Parquet adapter with a symbol path template."""
        self.path_template = path_template
        self.read_kwargs = dict(read_kwargs or {})

    def load(self, request: FeedSlice) -> pd.DataFrame:
        """Load and normalize Parquet data for one symbol window."""
        path = Path(self.path_template.format(symbol=request.symbol))
        frame = pd.read_parquet(path, **self.read_kwargs)
        data = self.normalize(frame, request.symbol)
        return self._clip_time_range(
            data, request.start_time, request.end_time, request.timezone
        )
