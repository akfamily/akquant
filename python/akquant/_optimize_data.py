"""参数优化数据与标的预处理辅助.

从 ``optimize.py`` 拆出: 回测关键字参数/标的归一化、行情数据按标的与时间窗口
切分, 以及 ``window_preload`` 按需取数函数在主进程里的兑现。
"""

import inspect
from typing import (
    Any,
    Dict,
    Mapping,
    Optional,
    Sequence,
    Union,
    cast,
)

import pandas as pd

from .backtest import run_backtest
from .log import get_logger
from .strategy import Strategy

logger = get_logger("optimize")


OptimizationData = Union[pd.DataFrame, Dict[str, pd.DataFrame]]


# run_grid_search / 进程池专用的关键字参数：这些键在 run_backtest 中没有对应形参，
# 一旦透传给 run_backtest 会落入 strategy_kwargs，被 strict_strategy_params 校验拒绝。
# run_walk_forward 的样本外验证 (run_backtest) 调用前必须过滤掉它们。
_GRID_SEARCH_ONLY_KWARGS = frozenset(
    {
        "max_workers",
        "db_path",
        "forward_worker_logs",
        "return_df",
        "raise_on_all_failed",
    }
)


def _normalize_backtest_symbol_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(kwargs)
    has_symbol = "symbol" in normalized
    has_symbols = "symbols" in normalized
    if has_symbol and has_symbols:
        raise ValueError("pass only one of `symbol` or `symbols`")
    if has_symbol:
        normalized["symbols"] = normalized.pop("symbol")
    return normalized


def _normalize_symbol_values(symbols: Any) -> list[str]:
    """标准化 symbols 参数."""
    if symbols is None:
        return []
    if isinstance(symbols, str):
        normalized = [symbols]
    elif isinstance(symbols, (list, tuple, set)):
        normalized = [str(item) for item in symbols]
    else:
        raise TypeError("symbols must be a string, list, tuple, or set")

    cleaned: list[str] = []
    seen: set[str] = set()
    for item in normalized:
        value = str(item).strip()
        if not value:
            raise ValueError("symbols cannot contain empty values")
        if value in seen:
            continue
        seen.add(value)
        cleaned.append(value)
    return cleaned


def _infer_symbols_from_data(data: Any) -> list[str]:
    """从优化输入数据中推断 symbols."""
    if isinstance(data, dict):
        return [str(symbol).strip() for symbol in data.keys() if str(symbol).strip()]
    if isinstance(data, pd.DataFrame) and "symbol" in data.columns:
        symbol_series = data["symbol"].dropna().astype(str).str.strip()
        return [symbol for symbol in symbol_series.unique().tolist() if symbol]
    return []


def _resolve_optimization_backtest_kwargs(
    data: Any,
    kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """解析优化入口的 symbols 参数并做数据一致性校验.

    用户没传 `symbol`/`symbols` 时**不能**拿从数据推断出的值回填进
    `normalized["symbols"]` —— 那会让 run_grid_search/run_walk_forward
    转发给 run_backtest 时变成"显式传了 symbols", 从而触发过滤与
    subscribe() 白名单校验(策略在 on_start 里 subscribe 数据里没有的标的,
    在直接 run_backtest 不传 symbols 时是无害 no-op, 走优化路径却会报错)。
    这与"不传 symbols 则不受影响"的设计前提相矛盾, 故此处仅在**用户确实
    传了** `symbol`/`symbols` 时才做推断校验与回填; 未传时原样返回, 不留
    `symbols` 键, 使下游 run_backtest 判定为未显式传入。
    """
    normalized = _normalize_backtest_symbol_kwargs(kwargs)
    user_passed_symbols = "symbols" in normalized
    if not user_passed_symbols:
        return normalized

    requested_symbols = _normalize_symbol_values(normalized.get("symbols"))
    if requested_symbols:
        inferred_symbols = _infer_symbols_from_data(data)
        available_symbols = set(inferred_symbols)
        if available_symbols:
            missing_symbols = [
                symbol
                for symbol in requested_symbols
                if symbol not in available_symbols
            ]
            if missing_symbols:
                raise ValueError(
                    "Requested symbols are not available in optimization data: "
                    f"{missing_symbols}"
                )

    normalized["symbols"] = requested_symbols
    return normalized


def _ensure_dataframe_time_index(df: pd.DataFrame) -> pd.DataFrame:
    """确保 DataFrame 使用 DatetimeIndex 并按时间排序."""
    prepared = df
    if not isinstance(prepared.index, pd.DatetimeIndex):
        for column in ["date", "timestamp", "datetime", "Date", "Timestamp"]:
            if column in prepared.columns:
                prepared = prepared.set_index(column)
                break
        prepared = prepared.copy()
        prepared.index = pd.to_datetime(prepared.index)
    elif not prepared.index.is_monotonic_increasing:
        prepared = prepared.copy()

    if not prepared.index.is_monotonic_increasing:
        prepared = prepared.sort_index()
    return cast(pd.DataFrame, prepared)


def _filter_optimization_data_by_symbols(
    data: OptimizationData,
    symbols: Sequence[str],
) -> OptimizationData:
    """按 symbols 过滤优化数据."""
    if not symbols:
        return data

    symbol_set = set(symbols)
    if isinstance(data, pd.DataFrame):
        if "symbol" not in data.columns:
            return data
        filtered = data[data["symbol"].astype(str).isin(symbol_set)]
        return cast(pd.DataFrame, filtered.copy())

    filtered_map: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        if symbol in data:
            filtered_map[symbol] = data[symbol]
    return filtered_map


def _prepare_optimization_data(data: OptimizationData) -> OptimizationData:
    """标准化优化数据的时间索引."""
    if isinstance(data, pd.DataFrame):
        return _ensure_dataframe_time_index(data)

    prepared: dict[str, pd.DataFrame] = {}
    for symbol, df in data.items():
        prepared[str(symbol)] = _ensure_dataframe_time_index(df)
    return prepared


def _build_optimization_timeline(data: OptimizationData) -> pd.DatetimeIndex:
    """提取优化切窗使用的统一时间轴."""
    if isinstance(data, pd.DataFrame):
        if not isinstance(data.index, pd.DatetimeIndex):
            raise TypeError(
                "Optimization data must use DatetimeIndex after preparation"
            )
        return cast(pd.DatetimeIndex, data.index.unique().sort_values())

    timeline = pd.DatetimeIndex([])
    for df in data.values():
        if df.empty:
            continue
        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError(
                "Optimization data must use DatetimeIndex after preparation"
            )
        timeline = cast(pd.DatetimeIndex, timeline.union(df.index.unique()))
    return cast(pd.DatetimeIndex, timeline.sort_values())


def _slice_dataframe_by_time(
    df: pd.DataFrame,
    start_time: pd.Timestamp,
    end_time: Optional[pd.Timestamp],
) -> pd.DataFrame:
    """根据时间窗口切片 DataFrame."""
    mask = df.index >= start_time
    if end_time is not None:
        mask = mask & (df.index < end_time)
    return cast(pd.DataFrame, df.loc[mask].copy())


def _slice_optimization_data(
    data: OptimizationData,
    start_time: pd.Timestamp,
    end_time: Optional[pd.Timestamp],
) -> OptimizationData:
    """根据统一时间窗口切片优化数据."""
    if isinstance(data, pd.DataFrame):
        return _slice_dataframe_by_time(data, start_time, end_time)

    sliced: dict[str, pd.DataFrame] = {}
    for symbol, df in data.items():
        window_df = _slice_dataframe_by_time(df, start_time, end_time)
        if not window_df.empty:
            sliced[symbol] = window_df
    return sliced


#: 判断参数优化是否需要窗口预热时, 最多试着实例化多少组参数。
_WINDOW_PRELOAD_PROBE_LIMIT = 64


def _resolve_window_preload_fetcher(
    strategy: Any,
    param_combinations: Sequence[Mapping[str, Any]],
    data: Any,
    backtest_kwargs: Dict[str, Any],
) -> None:
    """把 ``window_preload`` 的按需取数函数在主进程里兑现成日线数据(就地改写).

    函数不能随任务传给工作进程, 各组参数也不该各取一遍。这里用前若干组参数各建
    一个策略实例, 看它们是否订阅了日线、周线、月线窗口: 都没有就去掉这个键; 有
    则按其中最大的建议根数调用一次, 结果改写成 ``{"1d": 日线}`` 供每次回测共用。
    """
    fetch = backtest_kwargs.get("window_preload")
    if fetch is None or isinstance(fetch, Mapping) or not callable(fetch):
        return
    from .backtest.engine import (  # 局部导入避免环
        _split_strategy_kwargs,
        instantiate_strategy,
    )
    from .window_preload import (
        SEED_FREQ,
        auto_window_preload_days,
        seedable_window_freqs,
    )

    backtest_kwargs.pop("window_preload")
    if not (isinstance(strategy, type) and issubclass(strategy, Strategy)):
        logger.warning(
            "window_preload 传的是按需取数函数, 但策略不是 Strategy 子类, 无法在派发"
            "前判断是否订阅了日线、周线、月线窗口: 本次参数优化不预热窗口"
        )
        return
    kernel_names = set(inspect.signature(run_backtest).parameters)
    fixed = {
        key: value
        for key, value in backtest_kwargs.items()
        if key not in kernel_names and key not in _GRID_SEARCH_ONLY_KWARGS
    }
    fixed.pop("symbols", None)
    fixed.update(fixed.pop("strategy_params", None) or {})
    count = 0
    built = 0
    for params in list(param_combinations)[:_WINDOW_PRELOAD_PROBE_LIMIT]:
        accepted, _ = _split_strategy_kwargs(strategy, {**fixed, **params})
        try:
            instance = instantiate_strategy(strategy, accepted)
        except Exception:  # noqa: BLE001 - 这组参数建不出实例, 留给回测时报错
            continue
        built += 1
        freqs = seedable_window_freqs([instance])
        if freqs:
            count = max(count, auto_window_preload_days([instance], freqs))
    if built == 0:
        logger.warning(
            "window_preload: 试建策略实例全部失败, 无法判断是否订阅了日线、周线、"
            "月线窗口: 本次参数优化不预热窗口"
        )
        return
    if count == 0:
        return
    symbols = _normalize_symbol_values(backtest_kwargs.get("symbols"))
    if not symbols:
        symbols = sorted(_infer_symbols_from_data(data))
    logger.info(
        "window_preload: 策略订阅了日线、周线或月线窗口, 按需取日线一次供全部参数"
        "组合共用(%s 个标的, 每标的 %s 根)",
        len(symbols),
        count,
    )
    backtest_kwargs["window_preload"] = {SEED_FREQ: fetch(symbols, SEED_FREQ, count)}
