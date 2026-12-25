"""涨跌停价的推导与缺失处理（回测与续跑共用）.

从 ``backtest/engine.py`` 抽出的纯函数群：按品种规则表/配置推导涨跌停价列、
补齐缺失列并按 ``price_limit_missing`` 告警或报错。``engine.py`` 仍 re-export
这些名字。
"""

import logging
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from ..normalize import resolve_columns
from ..order_rules import derive_price_limits
from ..rules import MarketRulesConfig
from ..rules.market import resolve_board, resolve_market
from ..rules.models import UNSET, InstrumentSpec
from ..rules.presets import expand_product_preset
from ._instrument_helpers import (
    _EXPLICIT_OR_CHECKPOINT_SOURCES,
    _default_tick_size_for_asset_type,
    _effective_asset_type,
)


def _handle_price_limit_missing(
    market_rules: MarketRulesConfig,
    specs: Mapping[str, InstrumentSpec],
    logger: logging.Logger,
    symbols_with_limit_columns: Optional[Iterable[str]] = None,
) -> None:
    """按 ``price_limit_missing`` 处理 CN 品种无涨跌停规则的情况."""
    if not market_rules.enforce_price_limit:
        return
    if market_rules.price_limit_missing == "allow":
        return
    covered = set(symbols_with_limit_columns or ())
    missing = sorted(
        sym
        for sym, spec in specs.items()
        if spec.identity.market == "CN"
        and spec.trading.price_limit_pct is None
        and sym not in covered
        and not (
            spec.sources.get("enforce_price_limit") in _EXPLICIT_OR_CHECKPOINT_SOURCES
            and spec.explicit_switches.get("price_limit") is False
        )
    )
    if not missing:
        return
    if market_rules.price_limit_missing == "error":
        raise ValueError(
            "price_limit_missing='error' 但这些品种无法确定涨跌停比例: "
            + ", ".join(missing)
        )
    for sym in missing:
        logger.warning("品种 %s 无涨跌停规则且无法推导涨跌停价，撮合将放行该品种", sym)


def _symbols_with_limit_columns(data: Any, up_key: str, down_key: str) -> set[str]:
    """从 DataFrame / {symbol: DataFrame} 中找出已有非空涨跌停列的品种."""
    result: set[str] = set()
    if isinstance(data, pd.DataFrame):
        cols = resolve_columns(data)
        has_cols = up_key in data.columns or down_key in data.columns
        if not has_cols:
            return result
        symbol_col = cols.get("symbol")
        if symbol_col is not None:
            for sym, group in data.groupby(symbol_col, sort=False):
                if _frame_has_limit_values(group, up_key, down_key):
                    result.add(str(sym))
        return result
    if isinstance(data, dict):
        for sym, frame in data.items():
            if isinstance(frame, pd.DataFrame) and _frame_has_limit_values(
                frame, up_key, down_key
            ):
                result.add(str(sym))
    return result


def _frame_has_limit_values(frame: pd.DataFrame, up_key: str, down_key: str) -> bool:
    for key in (up_key, down_key):
        if key in frame.columns:
            if pd.to_numeric(frame[key], errors="coerce").notna().any():
                return True
    return False


def _tick_size_map_from_config(config: Any) -> Dict[str, float]:
    """从配置的 ``instruments_config`` 提取各标的 ``tick_size``, 缺省 0.01."""
    ticks: Dict[str, float] = {}
    if config is None:
        return ticks
    items = getattr(config, "instruments_config", None) or []
    if isinstance(items, dict):
        items = list(items.values())
    for inst in items:
        sym = getattr(inst, "symbol", None)
        if not sym:
            continue
        tick = getattr(inst, "tick_size", None)
        if tick is not None and tick is not UNSET:
            ticks[str(sym)] = float(tick)
            continue
        preset = getattr(inst, "product_preset", None)
        if preset:
            preset_tick = expand_product_preset(str(preset)).get("tick_size")
            if preset_tick is not None:
                ticks[str(sym)] = float(preset_tick)
    return ticks


def _derive_frame_price_limits(
    frame: pd.DataFrame,
    symbol: str,
    resolver: Any,
    tick_size: float,
    *,
    static_price_limit_pct: Optional[float] = None,
    explicit_price_limit_pct: Optional[float] = None,
    board: Optional[str] = None,
    price_limit_table: Optional[Any] = None,
    timezone: Optional[str] = None,
) -> Optional[Tuple[List[Optional[float]], List[Optional[float]]]]:
    """按单标的行情帧的收盘价推导逐行涨跌停价; 缺收盘价或时间列返回 ``None``.

    带时区的时间戳先换算到 ``timezone``(交易所时区), 再按交易日推导前收盘;
    naive 时间戳视为交易所本地时间, 原样使用。``explicit_price_limit_pct``
    为品种显式比例（含 ``0``），优先于当日状态；``static_price_limit_pct``
    保留旧的静态比例入口，两者都缺省时按板块与交易日查 ``price_limit_table``。
    板块未显式给出时按代码前缀推断。
    """
    cols = resolve_columns(frame)
    close_col = cols.get("close")
    if close_col is None or frame.empty:
        return None
    if isinstance(frame.index, pd.DatetimeIndex):
        timestamps: List[Any] = list(frame.index)
    else:
        ts_col = cols.get("timestamp")
        if ts_col is None:
            return None
        timestamps = list(pd.to_datetime(frame[ts_col], errors="coerce"))
    if timezone is not None:
        normalized: List[Any] = []
        for ts in timestamps:
            stamp = pd.Timestamp(ts)
            if stamp is not pd.NaT and stamp.tzinfo is not None:
                stamp = stamp.tz_convert(timezone)
            normalized.append(stamp)
        timestamps = normalized
    resolved_board = board
    if resolved_board is None:
        resolved_market, _ = resolve_market(None, symbol, timezone)
        resolved_board, _ = resolve_board(None, symbol, resolved_market)
    closes = [
        float(v) if pd.notna(v) else None
        for v in pd.to_numeric(frame[close_col], errors="coerce").tolist()
    ]
    prev_col = cols.get("prev_close") or cols.get("pre_close")
    if prev_col is None:
        lower_cols = {str(c).lower(): c for c in frame.columns}
        prev_col = lower_cols.get("prev_close") or lower_cols.get("pre_close")
    prev_closes: Optional[List[Optional[float]]] = None
    if prev_col is not None:
        prev_closes = [
            float(v) if pd.notna(v) else None
            for v in pd.to_numeric(frame[prev_col], errors="coerce").tolist()
        ]

    def _static_pct(ts: Any) -> Optional[float]:
        if static_price_limit_pct is not None:
            return static_price_limit_pct
        if resolved_board is None or price_limit_table is None:
            return None
        stamp = pd.Timestamp(ts)
        if pd.isna(stamp):
            return None
        day = stamp.date()
        entry = price_limit_table.lookup(resolved_board, day)
        return entry.pct if entry is not None else None

    # 撮合用时间升序: 先排序计算前收盘, 再映射回原行序
    order = sorted(range(len(timestamps)), key=lambda i: timestamps[i])
    sorted_closes = [closes[i] for i in order]
    sorted_ts = [timestamps[i] for i in order]
    up_sorted, down_sorted = derive_price_limits(
        sorted_closes,
        sorted_ts,
        resolver,
        symbol,
        tick_size=tick_size,
        prev_closes=(
            [prev_closes[i] for i in order] if prev_closes is not None else None
        ),
        explicit_price_limit_pct=explicit_price_limit_pct,
        static_price_limit_pct=_static_pct,
    )
    up: List[Optional[float]] = [None] * len(timestamps)
    down: List[Optional[float]] = [None] * len(timestamps)
    for pos, original_index in enumerate(order):
        up[original_index] = up_sorted[pos]
        down[original_index] = down_sorted[pos]
    return up, down


def _fill_limit_columns(
    frame: pd.DataFrame,
    up: Sequence[Optional[float]],
    down: Sequence[Optional[float]],
    up_key: str,
    down_key: str,
) -> Optional[pd.DataFrame]:
    """只填补缺失或为 NaN 的涨跌停价单元格; 没有可填内容时返回 ``None``."""
    existing_up = frame[up_key] if up_key in frame.columns else None
    existing_down = frame[down_key] if down_key in frame.columns else None

    def _series(values: Sequence[Optional[float]], existing: Any) -> Any:
        derived = pd.Series(list(values), index=frame.index, dtype="float64")
        if existing is None:
            return derived
        existing_num = pd.to_numeric(existing, errors="coerce")
        return derived.where(existing_num.isna(), existing_num)

    new_up = _series(up, existing_up)
    new_down = _series(down, existing_down)
    if new_up.isna().all() and new_down.isna().all():
        return None
    result = frame.copy()
    if up_key in result.columns and down_key in result.columns:
        existing_up_num = pd.to_numeric(result[up_key], errors="coerce")
        existing_down_num = pd.to_numeric(result[down_key], errors="coerce")
        if (existing_up_num.notna() | new_up.isna()).all() and (
            existing_down_num.notna() | new_down.isna()
        ).all():
            return None
    if up_key not in result.columns or new_up.notna().any():
        result[up_key] = new_up
    if down_key not in result.columns or new_down.notna().any():
        result[down_key] = new_down
    return result


def _maybe_derive_price_limit_columns(
    data: Any,
    resolver: Any,
    market_rules: Optional[MarketRulesConfig],
    symbols: Any,
    config: Any,
    *,
    static_price_limit_by_symbol: Optional[Mapping[str, Optional[float]]] = None,
    explicit_price_limit_by_symbol: Optional[Mapping[str, Optional[float]]] = None,
    price_limit_table: Optional[Any] = None,
    board_by_symbol: Optional[Mapping[str, Optional[str]]] = None,
) -> Any:
    """行情缺涨跌停列时, 按显式静态比例、板块规则表或当日状态推导并补齐.

    仅在 ``MarketRulesConfig.enforce_price_limit=True`` 且输入是 DataFrame 或
    ``{symbol: DataFrame}`` 时生效; 已有且非 NaN 的涨跌停单元格保持原值不变;
    当日状态与静态比例都未给出 ``price_limit_pct`` 的行保持缺失(撮合层放行)。
    ``explicit_price_limit_by_symbol`` 对应品种显式 ``InstrumentConfig.price_limit_pct``
    （含 ``0``，优先于当日状态）；板块缺省时按代码前缀推断，tick 缺省按资产类型
    取（基金/债券 0.001，其余 0.01）。
    """
    if market_rules is None or not market_rules.enforce_price_limit:
        return data
    up_key = market_rules.limit_up_key
    down_key = market_rules.limit_down_key
    table = price_limit_table or market_rules.price_limit_table
    tick_map = _tick_size_map_from_config(config)
    timezone = getattr(config, "timezone", None)
    asset_types: Dict[str, Any] = {}
    inst_items = getattr(config, "instruments_config", None) or []
    if isinstance(inst_items, dict):
        for inst_symbol, inst_conf in inst_items.items():
            asset_value = _effective_asset_type(inst_conf)
            if asset_value is not UNSET and asset_value is not None:
                asset_types[str(inst_symbol)] = asset_value
    else:
        for inst_conf in inst_items:
            inst_symbol = getattr(inst_conf, "symbol", None)
            asset_value = _effective_asset_type(inst_conf)
            if (
                inst_symbol is not None
                and asset_value is not UNSET
                and asset_value is not None
            ):
                asset_types[str(inst_symbol)] = asset_value

    def _tick_for(sym: str) -> float:
        if sym in tick_map:
            return tick_map[sym]
        asset_type = asset_types.get(sym)
        if asset_type is None:
            resolved_market, _ = resolve_market(None, sym, timezone)
            inferred_board, _ = resolve_board(None, sym, resolved_market)
            asset_type = "FUND" if inferred_board in {"fund", "bond"} else "STOCK"
        return _default_tick_size_for_asset_type(asset_type)

    def _explicit_pct(sym: str) -> Optional[float]:
        if explicit_price_limit_by_symbol is None:
            return None
        return explicit_price_limit_by_symbol.get(sym)

    fallback_symbol = symbols if isinstance(symbols, str) else None
    if isinstance(data, pd.DataFrame):
        cols = resolve_columns(data)
        symbol_col = cols.get("symbol")
        if symbol_col is not None:
            pieces: List[pd.DataFrame] = []
            changed = False
            for sym, group in data.groupby(symbol_col, sort=False):
                sym_str = str(sym)
                static_pct = (
                    static_price_limit_by_symbol.get(sym_str)
                    if static_price_limit_by_symbol is not None
                    else None
                )
                board = (
                    board_by_symbol.get(sym_str)
                    if board_by_symbol is not None
                    else None
                )
                derived = _derive_frame_price_limits(
                    group,
                    sym_str,
                    resolver,
                    _tick_for(sym_str),
                    static_price_limit_pct=static_pct,
                    explicit_price_limit_pct=_explicit_pct(sym_str),
                    board=board,
                    price_limit_table=table,
                    timezone=timezone,
                )
                filled = None
                if derived is not None:
                    filled = _fill_limit_columns(
                        group, derived[0], derived[1], up_key, down_key
                    )
                if filled is not None:
                    pieces.append(filled)
                    changed = True
                else:
                    pieces.append(group)
            if not changed:
                return data
            return pd.concat(pieces).sort_index(kind="stable")
        if fallback_symbol is None:
            return data
        static_pct = (
            static_price_limit_by_symbol.get(fallback_symbol)
            if static_price_limit_by_symbol is not None
            else None
        )
        board = (
            board_by_symbol.get(fallback_symbol)
            if board_by_symbol is not None
            else None
        )
        derived = _derive_frame_price_limits(
            data,
            fallback_symbol,
            resolver,
            _tick_for(fallback_symbol),
            static_price_limit_pct=static_pct,
            explicit_price_limit_pct=_explicit_pct(fallback_symbol),
            board=board,
            price_limit_table=table,
            timezone=timezone,
        )
        if derived is None:
            return data
        filled = _fill_limit_columns(data, derived[0], derived[1], up_key, down_key)
        return filled if filled is not None else data
    if isinstance(data, dict):
        changed = False
        out: Dict[Any, Any] = {}
        for sym, item in data.items():
            if isinstance(item, pd.DataFrame):
                sym_str = str(sym)
                static_pct = (
                    static_price_limit_by_symbol.get(sym_str)
                    if static_price_limit_by_symbol is not None
                    else None
                )
                board = (
                    board_by_symbol.get(sym_str)
                    if board_by_symbol is not None
                    else None
                )
                derived = _derive_frame_price_limits(
                    item,
                    sym_str,
                    resolver,
                    _tick_for(sym_str),
                    static_price_limit_pct=static_pct,
                    explicit_price_limit_pct=_explicit_pct(sym_str),
                    board=board,
                    price_limit_table=table,
                    timezone=timezone,
                )
                filled = None
                if derived is not None:
                    filled = _fill_limit_columns(
                        item, derived[0], derived[1], up_key, down_key
                    )
                if filled is not None:
                    out[sym] = filled
                    changed = True
                else:
                    out[sym] = item
            else:
                out[sym] = item
        if not changed:
            return data
        # Rust 侧 BarColumns 的 extra 列要求各标的列集合一致: 仅给能推导涨跌停
        # 的品种补列会让其他品种(期货等)缺列, 排序时 extra 列长度错位。给缺列
        # 的品种补全 NaN 列(0/NaN 在撮合侧按"无涨跌停"处理)。
        for sym_key, item in list(out.items()):
            if not isinstance(item, pd.DataFrame):
                continue
            if up_key in item.columns and down_key in item.columns:
                continue
            padded = item.copy()
            if up_key not in padded.columns:
                padded[up_key] = float("nan")
            if down_key not in padded.columns:
                padded[down_key] = float("nan")
            out[sym_key] = padded
        return out
    return data
