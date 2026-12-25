"""统一数据归一化漏斗(单一实现).

本模块是「任意输入 -> 规范表示」的唯一实现处, 取代此前散落在
``utils``/``feed_adapter``/``data`` 中重复的列名解析、时区归一与 dtype 强转逻辑.

- ``dataframe_to_arrays`` / ``dataframe_to_bars``: 与旧
  ``utils.df_to_arrays`` / ``utils.load_bar_from_df`` **行为等价**的核心实现,
  两者共享 :func:`_timestamps_to_utc_ns` 与 :mod:`akquant.schema` 常量.
- ``to_frame`` / ``normalize``: 新的多源漏斗, 把 pandas / polars / pyarrow /
  parquet 路径 / ``list[Bar]`` 收敛到一处; ``normalize`` 产出规范 ``pa.Table``.
- ``arrow_to_legacy_arrays`` / ``arrow_to_bars``: Arrow -> 现有 Rust 边界的过渡桥.

A 期原则: 不动 Rust、不改数值、golden 全绿. 进度见 docs/zh/meta/columnar-rfc.md §0;
A 期细化原文见 512f74ed:docs/zh/meta/columnar-rfc.md 第 15 节.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union, cast

import numpy as np
import pandas as pd
import pyarrow as pa

from .akquant import Bar, from_arrays
from .schema import (
    COLUMN_ALIASES,
    DEFAULT_INPUT_TIMEZONE,
    OHLCV_FIELDS,
    UNKNOWN_SYMBOL,
)

_LegacyArrays = Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Optional[str],
    Optional[List[str]],
    Optional[Dict[str, np.ndarray]],
]


def _empty_arrays(symbol: Optional[str]) -> _LegacyArrays:
    return (
        np.array([], dtype=np.int64),
        np.array([], dtype=np.float64),
        np.array([], dtype=np.float64),
        np.array([], dtype=np.float64),
        np.array([], dtype=np.float64),
        np.array([], dtype=np.float64),
        symbol,
        None,
        None,
    )


def _timestamps_to_utc_ns(dt_like: Any, tz: Optional[str] = None) -> np.ndarray:
    """将时间列/索引统一转为 UTC 纳秒 int64 数组.

    naive 时间按 ``tz`` 本地化后转 UTC(缺省 :data:`DEFAULT_INPUT_TIMEZONE`);
    NaT 填充为 Epoch 0.
    行为与旧 ``utils.df_to_arrays`` 时间戳处理保持一致.
    """
    dt_series: Any
    if isinstance(dt_like, pd.DatetimeIndex):
        dt_series = dt_like
    else:
        dt_series = pd.to_datetime(dt_like, errors="coerce")
        if not isinstance(dt_series, pd.DatetimeIndex):
            dt_series = pd.to_datetime(dt_series)

    # naive 情况下先确保纳秒分辨率, 再本地化
    if isinstance(dt_series, pd.DatetimeIndex):
        is_aware = dt_series.tz is not None
    else:
        is_aware = dt_series.dt.tz is not None
    if not is_aware:
        dt_series = dt_series.astype("datetime64[ns]")

    # NaT 填充为 Epoch 0。tz-aware 的零时刻必须同 tz: 用 naive 的 Timestamp(0)
    # 填会让索引退化成 object, 后面的 .dt 访问器直接报错。
    zero_fill = pd.Timestamp(0)
    if is_aware:
        series_tz = (
            dt_series.tz if isinstance(dt_series, pd.DatetimeIndex) else dt_series.dt.tz
        )
        zero_fill = pd.Timestamp(0, tz="UTC").tz_convert(series_tz)
    dt_series = dt_series.fillna(zero_fill)

    if isinstance(dt_series, pd.Index):
        dt_series_s = dt_series.to_series(index=dt_series)
    else:
        dt_series_s = cast(pd.Series, dt_series)

    if dt_series_s.dt.tz is None:
        dt_series_s = dt_series_s.dt.tz_localize(tz or DEFAULT_INPUT_TIMEZONE)
    dt_series_s = dt_series_s.dt.tz_convert("UTC")

    if not str(dt_series_s.dtype).startswith("datetime64[ns"):
        try:
            dt_series_s = dt_series_s.astype("datetime64[ns, UTC]")
        except Exception:
            pass

    return cast(np.ndarray, dt_series_s.astype("int64").values)


def resolve_columns(df: pd.DataFrame) -> Dict[str, str]:
    """解析规范字段到实际列名(精确匹配优先, 大小写不敏感回退)."""
    df_cols = list(df.columns)
    df_cols_lower = [str(c).lower() for c in df_cols]
    resolved: Dict[str, str] = {}
    for key, candidates in COLUMN_ALIASES.items():
        found: Optional[str] = None
        for cand in candidates:
            if cand in df_cols:
                found = cand
                break
        if not found:
            for cand in candidates:
                if cand.lower() in df_cols_lower:
                    idx = df_cols_lower.index(cand.lower())
                    found = str(df_cols[idx])
                    break
        if found:
            resolved[key] = found
    return resolved


def dataframe_to_arrays(
    df: pd.DataFrame, symbol: Optional[str] = None, tz: Optional[str] = None
) -> _LegacyArrays:
    """DataFrame -> ``DataFeed.add_arrays`` 的 9 元组入参.

    与旧 ``utils.df_to_arrays`` 行为等价: 列名解析、时区归一、dtype 强转、
    extra 数值列透传均保持一致.

    ``tz`` 为不带时区时间的本地化时区, 缺省 :data:`DEFAULT_INPUT_TIMEZONE`.
    """
    if df.empty:
        return _empty_arrays(symbol)

    resolved = resolve_columns(df)

    missing = [f for f in OHLCV_FIELDS if f not in resolved]
    if "timestamp" not in resolved:
        missing.append("timestamp")

    if missing:
        if isinstance(df.index, pd.DatetimeIndex):
            resolved["timestamp"] = "__index__"
            missing = [m for m in missing if m != "timestamp"]
        if missing:
            msg = f"Missing columns: {missing}. Available: {df.columns.tolist()}"
            raise ValueError(msg)

    # 1. 时间戳
    if resolved.get("timestamp") == "__index__":
        timestamps = _timestamps_to_utc_ns(df.index, tz)
    else:
        raw = pd.to_datetime(df[resolved["timestamp"]], errors="coerce")
        timestamps = _timestamps_to_utc_ns(raw, tz)

    # 2. OHLCV
    def get_col(name: str) -> np.ndarray:
        return cast(np.ndarray, df[resolved[name]].fillna(0.0).astype(float).values)

    opens = get_col("open")
    highs = get_col("high")
    lows = get_col("low")
    closes = get_col("close")
    volumes = get_col("volume")

    # 3. Symbol
    symbols_list: Optional[List[str]] = None
    symbol_val: Optional[str] = None
    if symbol:
        symbol_val = symbol
    elif "symbol" in resolved:
        symbols_list = cast(List[str], df[resolved["symbol"]].astype(str).tolist())
    else:
        symbol_val = UNKNOWN_SYMBOL

    # 4. Extra 数值列透传
    extra: Dict[str, np.ndarray] = {}
    used_columns = set(resolved.values())
    for col in df.columns:
        if col in used_columns:
            continue
        try:
            if pd.api.types.is_numeric_dtype(df[col]):
                extra[str(col)] = cast(
                    np.ndarray, df[col].fillna(0.0).astype(float).values
                )
        except Exception:
            pass

    return (
        timestamps,
        opens,
        highs,
        lows,
        closes,
        volumes,
        symbol_val,
        symbols_list,
        extra if extra else None,
    )


def dataframe_to_bars(
    df: pd.DataFrame,
    symbol: Optional[str] = None,
    column_map: Optional[Dict[str, str]] = None,
    tz: Optional[str] = None,
) -> List[Bar]:
    """DataFrame -> ``list[Bar]``.

    列名解析与 :func:`dataframe_to_arrays` 共用 :data:`~akquant.schema.COLUMN_ALIASES`,
    优先级为 ``column_map`` (DF 列 -> 规范字段) > 规范列名 (时间列先 ``date`` 后
    ``timestamp``, 其余为字段名) > 别名 (精确, 再大小写不敏感). 缺时间列但有
    :class:`~pandas.DatetimeIndex` 索引时以索引为时间源.
    并保留秒级时间戳自动修正 (< 1e10 时 ×1e9).
    """
    if df.empty:
        return []

    resolved_aliases = resolve_columns(df)
    internal_fields = ["timestamp", "open", "high", "low", "close", "volume"]
    mapped_fields = {
        field: col
        for col, field in (column_map or {}).items()
        if field in internal_fields
    }
    field_to_col: Dict[str, str] = {}
    missing_fields: List[str] = []
    for field in internal_fields:
        if field in mapped_fields:
            col = mapped_fields[field]
            if col in df.columns:
                field_to_col[field] = col
            else:
                missing_fields.append(f"{field} (mapped to {col})")
            continue
        defaults = ("date", "timestamp") if field == "timestamp" else (field,)
        for default in defaults:
            if default in df.columns:
                field_to_col[field] = default
                break
        else:
            if field in resolved_aliases:
                field_to_col[field] = resolved_aliases[field]
            elif field == "timestamp" and isinstance(df.index, pd.DatetimeIndex):
                field_to_col[field] = "__index__"
            else:
                missing_fields.append(field)

    if missing_fields:
        raise ValueError(f"DataFrame missing columns for fields: {missing_fields}")

    if field_to_col["timestamp"] == "__index__":
        timestamps = _timestamps_to_utc_ns(df.index, tz)
    else:
        timestamps = _timestamps_to_utc_ns(
            pd.to_datetime(df[field_to_col["timestamp"]], errors="coerce"), tz
        )

    opens = df[field_to_col["open"]].fillna(0.0).astype(float).values
    highs = df[field_to_col["high"]].fillna(0.0).astype(float).values
    lows = df[field_to_col["low"]].fillna(0.0).astype(float).values
    closes = df[field_to_col["close"]].fillna(0.0).astype(float).values
    volumes = df[field_to_col["volume"]].fillna(0.0).astype(float).values

    symbols_list: Optional[List[str]] = None
    symbol_val: Optional[str] = None
    if symbol:
        symbol_val = symbol
    else:
        # 与 dataframe_to_arrays 共用 COLUMN_ALIASES(股票代码/symbol/code/ticker).
        symbol_column = resolved_aliases.get("symbol")
        if symbol_column is not None:
            symbols_list = cast(List[str], df[symbol_column].astype(str).tolist())
        else:
            symbol_val = UNKNOWN_SYMBOL

    # extra 数值列: 与 ``dataframe_to_arrays`` 同口径, 非 OHLCV 的数值列作为
    # Bar 自定义字段透传 (适配器路径此前会静默丢弃这些列)。
    used_columns = set(field_to_col.values())
    extra_columns: Dict[str, Any] = {}
    for col in df.columns:
        if col in used_columns or str(col) == "interval_start":
            continue
        try:
            if pd.api.types.is_numeric_dtype(df[col]):
                extra_columns[str(col)] = df[col].fillna(0.0).astype(float).values
        except Exception:
            pass

    bars = from_arrays(
        timestamps,
        opens,
        highs,
        lows,
        closes,
        volumes,
        symbol_val,
        symbols_list,
        extra_columns or None,
    )

    # 区间起点列: 接受时间列(按 ``tz`` 归一为 UTC 纳秒)或纳秒整数列; 缺失/NaT
    # 视为未知(None), i64 最小值同样按未知处理。
    if "interval_start" in df.columns:
        raw_starts = df["interval_start"]
        if pd.api.types.is_datetime64_any_dtype(raw_starts):
            converted = _timestamps_to_utc_ns(
                pd.DatetimeIndex(pd.to_datetime(raw_starts, errors="coerce")), tz
            )
            start_values: List[Any] = [
                None if pd.isna(raw) else int(ns)
                for raw, ns in zip(list(raw_starts), list(converted))
            ]
        else:
            start_values = [
                None if pd.isna(v) else int(v)
                for v in list(pd.to_numeric(raw_starts, errors="coerce"))
            ]
        for bar, value in zip(bars, start_values):
            bar.interval_start = (
                None if value is None or value == -9_223_372_036_854_775_808 else value
            )

    # 秒级时间戳自动修正: 有效纳秒时间戳(2023 年)约 1.6e18,
    # 10_000_000_000 秒已是 2286 年, 故 < 1e10 视为秒级, 乘 1e9.
    if bars and bars[0].timestamp < 10_000_000_000:
        for bar in bars:
            bar.timestamp = bar.timestamp * 1_000_000_000

    return bars


# --------------------------------------------------------------------------- #
# 多源漏斗 + Arrow 过渡桥
# --------------------------------------------------------------------------- #


def to_frame(source: Any) -> pd.DataFrame:
    """把任意受支持的数据源转为 pandas DataFrame(漏斗第一步, 仅负责"变成表").

    支持: pandas.DataFrame / polars.DataFrame|LazyFrame / pyarrow.Table /
    parquet|csv 路径 / ``list[Bar]``.
    """
    if isinstance(source, pd.DataFrame):
        return source

    if isinstance(source, pa.Table):
        return cast(pd.DataFrame, source.to_pandas())

    # polars (可选, 惰性导入避免强依赖顺序)
    try:
        import polars as pl

        if isinstance(source, pl.LazyFrame):
            source = source.collect()
        if isinstance(source, pl.DataFrame):
            return cast(pd.DataFrame, source.to_pandas())
    except ImportError:
        pass

    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() in (".parquet", ".pq"):
            return pd.read_parquet(path)
        if path.suffix.lower() in (".csv", ".txt"):
            return pd.read_csv(path)
        raise ValueError(f"unsupported file extension: {path.suffix}")

    if isinstance(source, list):
        records = [
            {
                "timestamp": pd.Timestamp(b.timestamp, unit="ns", tz="UTC"),
                "open": b.open,
                "high": b.high,
                "low": b.low,
                "close": b.close,
                "volume": b.volume,
                "symbol": b.symbol,
            }
            for b in source
        ]
        return pd.DataFrame(records)

    raise TypeError(f"unsupported data source type: {type(source)!r}")


def to_indicator_frame(
    df: pd.DataFrame,
    date_col: Optional[str] = None,
    tz: Optional[str] = None,
) -> pd.DataFrame:
    """自动预处理 DataFrame, 处理时区并生成标准 ``timestamp`` 列(指标帧).

    与旧 ``utils.prepare_dataframe`` 行为等价: 保留全部原始列, 将时间列/索引
    统一转 UTC, 供 ``data_map_for_indicators`` 的交易日与指标预热消费.

    :param df: 输入 DataFrame
    :param date_col: 日期列名(为 None 则自动探测)
    :param tz: 默认时区(数据为 naive 时假定为此时区)
    :return: 处理后的 DataFrame(含 ``timestamp`` 列)
    """
    tz = tz or DEFAULT_INPUT_TIMEZONE
    df = df.copy()

    if date_col is None:
        candidates = ["date", "datetime", "time", "timestamp", "日期", "时间"]
        for c in candidates:
            if c in df.columns:
                date_col = c
                break

    if date_col and date_col in df.columns:
        dt = pd.to_datetime(df[date_col], errors="coerce")
        if dt.dt.tz is None:
            dt = dt.astype("datetime64[ns]")
            dt = dt.dt.tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward")
        dt = dt.dt.tz_convert("UTC")
        df[date_col] = dt
        df["timestamp"] = dt
    elif isinstance(df.index, pd.DatetimeIndex):
        dt_idx = df.index
        if dt_idx.tz is None:
            dt_idx = cast(pd.DatetimeIndex, dt_idx.astype("datetime64[ns]"))
            dt_idx = dt_idx.tz_localize(
                tz, ambiguous="NaT", nonexistent="shift_forward"
            )
        dt_idx = dt_idx.tz_convert("UTC")
        df.index = dt_idx
        df["timestamp"] = dt_idx
    else:
        pass

    return df


def coerce_to_pandas(data: Any) -> Any:
    """将 polars / pyarrow 输入转为 pandas DataFrame; 其余类型原样返回.

    供 ``run_backtest`` 分派入口调用: 让 polars/Arrow 输入复用既有 pandas 数据路径,
    使 ``pl.DataFrame`` 成为平权一等输入(issue #298), 且不改动下游行为.
    ``DataFeed`` / ``dict`` / ``list[Bar]`` / ``pd.DataFrame`` 等一律不动.
    """
    if isinstance(data, pa.Table):
        return data.to_pandas()
    try:
        import polars as pl

        if isinstance(data, pl.LazyFrame):
            return data.collect().to_pandas()
        if isinstance(data, pl.DataFrame):
            return data.to_pandas()
    except ImportError:
        pass
    return data


def normalize(source: Any, symbol: Optional[str] = None) -> pa.Table:
    """任意输入 -> 规范 ``pa.Table``(RFC 漏斗对外入口).

    A 期产出全量物化的 ``pa.Table``; 流式 ``RecordBatchReader`` 留待 C 期.
    """
    df = to_frame(source)
    ts, o, h, low, c, v, sym, syms, extra = dataframe_to_arrays(df, symbol=symbol)

    columns: Dict[str, Any] = {
        "ts_event": pd.to_datetime(ts, unit="ns", utc=True),
        "open": o,
        "high": h,
        "low": low,
        "close": c,
        "volume": v,
    }
    if syms is not None:
        columns["instrument_id"] = syms
    else:
        columns["instrument_id"] = [sym or UNKNOWN_SYMBOL] * len(ts)
    if extra:
        for key, arr in extra.items():
            columns[key] = arr

    return pa.table(columns)


def write_canonical_parquet(
    source: Any,
    path: Union[str, Path],
    *,
    symbol: Optional[str] = None,
) -> Path:
    """将任意源规范化并写为可流式(out-of-core)读取的 parquet.

    规范列: ``timestamp`` (i64 纳秒 UTC) + ``open/high/low/close/volume`` (f64) +
    ``symbol`` (str), 按 ``timestamp`` 升序、zstd 压缩。产物可由
    :meth:`akquant.DataFeed.from_parquet` 有界内存流式读取(全 A 股分钟线 > 内存)。

    :param source: 任意受支持的数据源 (pandas/polars/pyarrow/路径/list[Bar])
    :param path: 输出 parquet 路径
    :param symbol: 无 symbol 列时使用的默认标的代码
    :return: 写出的文件路径
    """
    import pyarrow.parquet as pq

    table = normalize(source, symbol=symbol)
    columns = {
        "timestamp": table.column("ts_event").cast(pa.int64()),
        "open": table.column("open"),
        "high": table.column("high"),
        "low": table.column("low"),
        "close": table.column("close"),
        "volume": table.column("volume"),
        "symbol": table.column("instrument_id").cast(pa.string()),
    }
    canonical = pa.table(columns).sort_by("timestamp")
    out_path = Path(path)
    pq.write_table(canonical, out_path, compression="zstd")
    return out_path


def arrow_to_legacy_arrays(table: pa.Table) -> _LegacyArrays:
    """规范 ``pa.Table`` -> ``DataFeed.add_arrays`` 的 9 元组(Arrow 过渡桥)."""
    names = set(table.column_names)
    ts = table.column("ts_event").to_numpy().astype("int64")

    def col(name: str) -> np.ndarray:
        return cast(np.ndarray, table.column(name).to_numpy().astype("float64"))

    opens, highs, lows, closes, volumes = (
        col("open"),
        col("high"),
        col("low"),
        col("close"),
        col("volume"),
    )

    symbol_val: Optional[str] = None
    symbols_list: Optional[List[str]] = None
    if "instrument_id" in names:
        ids = [str(x) for x in table.column("instrument_id").to_pylist()]
        unique = set(ids)
        if len(unique) <= 1:
            symbol_val = next(iter(unique)) if unique else UNKNOWN_SYMBOL
        else:
            symbols_list = ids

    reserved = {"ts_event", "instrument_id", *OHLCV_FIELDS}
    extra: Dict[str, np.ndarray] = {}
    for name in table.column_names:
        if name in reserved:
            continue
        arr = table.column(name)
        if pa.types.is_floating(arr.type) or pa.types.is_integer(arr.type):
            extra[name] = arr.to_numpy().astype("float64")

    return (
        ts,
        opens,
        highs,
        lows,
        closes,
        volumes,
        symbol_val,
        symbols_list,
        extra if extra else None,
    )


def arrow_to_bars(table: pa.Table, symbol: Optional[str] = None) -> List[Bar]:
    """规范 ``pa.Table`` -> ``list[Bar]``(Arrow 过渡桥)."""
    arrays = arrow_to_legacy_arrays(table)
    if symbol is not None:
        arrays = (*arrays[:6], symbol, None, arrays[8])
    bars = from_arrays(*arrays)
    if bars and bars[0].timestamp < 10_000_000_000:
        for bar in bars:
            bar.timestamp = bar.timestamp * 1_000_000_000
    return bars
