"""回测数据加载：run_backtest 的 data 输入分发与 DataFeed 装配."""

from __future__ import annotations

import datetime as dt_module
import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from ..akquant import Bar, DataFeed
from ..data import ParquetDataCatalog
from ..feed_adapter import FeedSlice
from ..normalize import (
    coerce_to_pandas,
    dataframe_to_arrays,
    resolve_columns,
    to_indicator_frame,
)
from ..schema import COLUMN_ALIASES
from ..strategy.framework_hooks import normalize_dual_stream_declaration
from ._date_rewrite import (
    _arrays_interval_starts,
    _BarPeriod,
    _boundary_timestamp_to_utc_ns,
    _DateOnlyRewriter,
    _ensure_feed_sorted,
    _fill_feed_interval_starts,
    _filter_datetime_index_frame_by_runtime_window,
    _masked_interval_starts,
    _parse_runtime_boundary_timestamp,
    _rewrite_date_only_bars,
    _rewrite_date_only_frame,
    _rewrite_date_only_multi_symbol_frame,
    _StampedDailyInferrer,
)
from ._session_helpers import DEFAULT_TIMEZONE, _calendar_adjustments_from_data
from .tick_input import (
    aggregate_ticks_into_feed,
    normalize_market_input,
    parse_freq_to_interval_min,
)


def _is_data_feed_adapter(value: Any) -> bool:
    return hasattr(value, "load") and callable(getattr(value, "load"))


def _load_data_map_from_adapter(
    adapter: Any,
    symbols: List[str],
    start_time: Optional[Union[str, Any]],
    end_time: Optional[Union[str, Any]],
    timezone: Optional[str],
) -> Tuple[Dict[str, pd.DataFrame], set[str]]:
    """按 requested_symbols 逐标的调用 adapter.load 并汇总成 {symbol: DataFrame}.

    for 循环本身只会为 requested_symbols(即参数 `symbols`, 未传则回落为
    `["BENCHMARK"]`)里的标的发请求 —— 这一点没问题。但**返回值**不能同等
    信任: 调用方 run_backtest 会把这里 data_map 里出现的每个 key 无条件
    append 进它的 `symbols`, 而那正是随后设进 Rust 引擎 `set_symbol_whitelist`
    的同一个列表。若某次 adapter.load 违反契约、在 frame 里混入了未被请求
    的标的, 不做处理的话它会先污染 data_map、再污染 symbols、最终污染白名
    单本身 —— 白名单对它静默失效, 这正是本函数要防的失败模式。

    因此: 当调用方显式传了 symbols(判据与三段前置过滤同一个 ——
    `bool(symbols and "BENCHMARK" not in symbols)`)时, 响应里超出
    requested_symbols 的标的会被丢弃, 通过第二个返回值 `leaked_symbols`
    上报, 由调用方决定怎么告警/记录, 这里不做 IO。未显式传 symbols 时
    (默认 "BENCHMARK" 哨兵)维持原样"数据即订阅"语义, 不丢弃 —— 这与
    DataFrame/dict/List[Bar] 三段前置过滤在同一哨兵下的行为一致。
    """
    effective_timezone = timezone or DEFAULT_TIMEZONE
    request_start = (
        _parse_runtime_boundary_timestamp(start_time, effective_timezone)
        if start_time is not None
        else None
    )
    request_end = (
        _parse_runtime_boundary_timestamp(end_time, effective_timezone)
        if end_time is not None
        else None
    )
    requested_symbols = symbols or ["BENCHMARK"]
    reject_unrequested = bool(symbols and "BENCHMARK" not in symbols)
    requested_symbols_set = set(requested_symbols)
    data_map: Dict[str, pd.DataFrame] = {}
    leaked_symbols: set[str] = set()

    for sym in requested_symbols:
        frame = adapter.load(
            FeedSlice(
                symbol=str(sym),
                start_time=request_start,
                end_time=request_end,
                timezone=timezone,
            )
        )
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("DataFeedAdapter.load must return pandas.DataFrame")
        if frame.empty:
            continue

        if "symbol" in frame.columns:
            grouped = frame.groupby(frame["symbol"].astype(str), sort=False)
            for grouped_symbol, grouped_frame in grouped:
                key = str(grouped_symbol)
                if reject_unrequested and key not in requested_symbols_set:
                    leaked_symbols.add(key)
                    continue
                data_map[key] = grouped_frame.copy()
        else:
            normalized = frame.copy()
            normalized["symbol"] = str(sym)
            data_map[str(sym)] = normalized

    return data_map, leaked_symbols


def _load_backtest_data(
    data: Any,
    *,
    feed: DataFeed,
    symbols: List[str],
    data_map_for_indicators: Dict[str, pd.DataFrame],
    filtered_out_symbols: set[str],
    catalog_missing_symbols: set[str],
    date_only_rewriter: _DateOnlyRewriter,
    daily_inferrer: _StampedDailyInferrer,
    bar_period: Optional[_BarPeriod],
    all_strategy_instances: List[Any],
    load_start_time: Any,
    end_time: Any,
    timezone: str,
    freq: Any,
    session_resolver: Any,
    calendar_days: Any,
    session_asset_type_of: Any,
    session_underlying_of: Any,
    catalog_path: Any,
    logger: logging.Logger,
) -> Tuple[
    Any,
    DataFeed,
    List[str],
    Any,
    Optional[Tuple[List[dt_module.date], List[dt_module.date]]],
]:
    """按 data 形态装配 feed / symbols / 指标数据表.

    ``data_map_for_indicators``、``filtered_out_symbols``、``catalog_missing_symbols``
    原地写入, 其余被重新赋值的容器经返回值交回调用方。

    返回 ``(data, feed, symbols, session_resolver, calendar_adjustments)``：含 Tick
    的列表在 ``freq`` 下直接用传入的主解析器聚合 tick（不再另建一份），未传
    ``trading_calendar`` 时日历修正提前到聚合前算出，此时返回可能已换对象的
    解析器与算好的修正量；其余输入原样返回传入的解析器与 ``None``。
    """
    calendar_adjustments: Optional[
        Tuple[List[dt_module.date], List[dt_module.date]]
    ] = None
    if data is not None:
        # polars / pyarrow 输入统一转 pandas, 复用既有数据路径(issue #298)
        data = coerce_to_pandas(data)
        # 调用方自建的 DataFeed(区别于下面含 Tick 的列表归一出来的那个)
        feed_from_caller = isinstance(data, DataFeed)

        # 含 Tick(或需要校验)的列表先归一成 DataFeed, 交给下面既有的 DataFeed
        # 分支处理: 该路径已实测能正确投递 tick(feed.add_tick -> 引擎
        # Event::Tick), 无需重复实现。
        # 必须在整条 if/elif 分发链之前完成——一旦进入下面的 elif isinstance(data,
        # list) 分支, 把 data 换成 DataFeed 也不会回退到 DataFeed 分支去。
        #
        # 触发条件不是"含 Tick"而是"非纯 Bar 列表"(空列表, 或含至少一个非 Bar
        # 元素, Tick 也算非 Bar): 这样空列表与含非法元素的列表也会先过
        # normalize_market_input 的校验(早失败, 报 ValueError/TypeError 且指名
        # 位置), 而不是漏到下面 elif 分支里 .sort() 时抛出令人费解的
        # AttributeError, 或静默跳过校验直接进入撮合。纯 Bar 列表(不含 Tick 也
        # 不含非法元素)维持原分支不变, 避免多一趟遍历/排序的开销。
        if isinstance(data, list) and (
            not data or any(not isinstance(item, Bar) for item in data)
        ):
            bars_part, ticks_part = normalize_market_input(data)
            # 预计算指标依赖 data_map_for_indicators, 而归一后走的 DataFeed 分支不
            # 构建它。静默丢失指标比报错危险得多, 故显式拒绝并指向可用的替代方案。
            #
            # 判据是"是否真的声明过预计算指标":
            # 只有 self.I(PrecomputedIndicator(...)) 这条路
            # 才需要完整 DataFrame, 增量指标的 tick 路径不受影响。
            if ticks_part and any(
                getattr(one_strategy, "_precomputed_indicators", None)
                for one_strategy in all_strategy_instances
            ):
                raise ValueError(
                    "已声明的向量化预计算指标不支持含 Tick 的输入: "
                    "预计算指标需要完整的 OHLC DataFrame, 而 tick 只有成交价。请改用 "
                    "增量指标 self.I(aq.SMA(20), ...)(tick 路径已支持单值指标), "
                    "或给 run_backtest 传 freq(如 freq='1min')把 tick 聚合成 bar。"
                )
            tick_feed = DataFeed()
            if bars_part:
                tick_feed.add_bars(bars_part)
            for one_tick in ticks_part:
                tick_feed.add_tick(one_tick)
            # 与纯 Bar 列表分支同一判据: 未显式限定标的时, 数据里的标的并入
            # symbols 并登记合约(否则只登记 BENCHMARK, 对这些标的下单因合约
            # 未登记被拒)。放在激活解析器之前: 主解析器的在用标的须与引擎登记的
            # 合约一致。
            if not symbols or "BENCHMARK" in symbols:
                for one_symbol in [b.symbol for b in bars_part] + [
                    t.symbol for t in ticks_part
                ]:
                    if one_symbol not in symbols:
                        symbols.append(one_symbol)
            # 与主运行共用同一个时段解析器: 引擎按同一份在用标的与日历修正建
            # 自己的解析器, 这里不再另建一份, 否则在用标的(全部合约)、期权→标的
            # 映射或日历修正可能与主解析器不一致。
            date_only_rewriter.activate(
                symbols,
                session_asset_type_of,
                underlying_of=session_underlying_of,
            )
            if freq is not None:
                # 原始 tick 仍投递, 合成 bar 进同一 feed。合成 bar 按交易时段分桶,
                # intrabar 临时点的标签用同一个解析器预测。未传 trading_calendar
                # 时先按 tick/bar 时间戳推日历修正(与引擎随后按同一数据算出的
                # 修正一致), 让分桶与标签都用修正后的日历。
                if calendar_days is None and (ticks_part or bars_part):
                    ns = np.sort(
                        np.asarray(
                            [int(t.timestamp) for t in ticks_part]
                            + [int(b.timestamp) for b in bars_part],
                            dtype=np.int64,
                        )
                    )
                    calendar_adjustments = _calendar_adjustments_from_data(
                        ns, session_resolver, timezone
                    )
                    if calendar_adjustments is not None and any(calendar_adjustments):
                        session_resolver = session_resolver.with_calendar_adjustments(
                            *calendar_adjustments
                        )
                        date_only_rewriter.resolver = session_resolver
                aggregate_ticks_into_feed(
                    tick_feed,
                    ticks_part,
                    parse_freq_to_interval_min(freq),
                    resolver=session_resolver,
                )
                for current_strategy in all_strategy_instances:
                    setattr(
                        current_strategy,
                        "_framework_tick_bar_resolver",
                        session_resolver,
                    )
            # 既有 bar(含 freq 合成的)又有 tick 的标的是双流: 基础周期指标只由
            # bar 推进, 否则 tick 与 bar 各推进一次, 值静默算错。只有 tick 的
            # 标的(纯 tick)不算, tick 照旧推进。
            tick_symbols = {str(one_tick.symbol) for one_tick in ticks_part}
            dual_symbols = (
                tick_symbols
                if freq is not None
                else tick_symbols & {str(one_bar.symbol) for one_bar in bars_part}
            )
            dual_stream = normalize_dual_stream_declaration(dual_symbols)
            for current_strategy in all_strategy_instances:
                setattr(current_strategy, "_framework_dual_stream", dual_stream)
            tick_feed.sort()
            data = tick_feed
        if isinstance(data, DataFeed):
            # Use provided DataFeed
            feed = data
            # We don't know symbols in feed easily without iteration,
            # but usually feed contains all needed data.
            # We might need to update 'symbols' if they were not provided explicitly?
            # For now, assume user provided symbols or feed covers them.
            if feed_from_caller:
                _ensure_feed_sorted(feed, logger)
                declared_symbols = list(symbols)
                _fill_feed_interval_starts(
                    feed,
                    daily_inferrer,
                    lambda names: date_only_rewriter.activate(
                        [*declared_symbols, *names],
                        session_asset_type_of,
                        underlying_of=session_underlying_of,
                    ),
                )
        elif _is_data_feed_adapter(data):
            adapter_data_map, leaked_adapter_symbols = _load_data_map_from_adapter(
                adapter=data,
                symbols=symbols,
                start_time=load_start_time,
                end_time=end_time,
                timezone=timezone,
            )
            if leaked_adapter_symbols:
                # 与 filtered_out_symbols(用户主动传 symbols 排除的标的)性质不同:
                # 这里是 adapter 违反契约返回了未请求的标的, 单独发一条 warning
                # 提醒, 不混进下面那条 INFO 汇总日志。
                logger.warning(
                    "DataFeedAdapter 返回了 %d 个未请求的标的, 已丢弃: %s",
                    len(leaked_adapter_symbols),
                    ", ".join(sorted(leaked_adapter_symbols)),
                )
            date_only_rewriter.activate(
                [*symbols, *adapter_data_map.keys()],
                session_asset_type_of,
                underlying_of=session_underlying_of,
            )
            for sym, df in adapter_data_map.items():
                df_prep, date_only = _rewrite_date_only_frame(
                    to_indicator_frame(df, tz=date_only_rewriter.timezone),
                    date_only_rewriter,
                )
                data_map_for_indicators[sym] = df_prep
                arrays = dataframe_to_arrays(
                    df_prep, symbol=sym, tz=date_only_rewriter.timezone
                )
                interval_starts = _arrays_interval_starts(
                    arrays,
                    date_only=date_only,
                    period=bar_period,
                    fixer=daily_inferrer,
                )
                feed.add_arrays(
                    *arrays,  # type: ignore[arg-type]
                    interval_starts=interval_starts,
                )
                if sym not in symbols:
                    symbols.append(sym)
            feed.sort()
        elif isinstance(data, pd.DataFrame):
            df_input = data
            # Ensure index is datetime
            if not isinstance(df_input.index, pd.DatetimeIndex):
                # Try to find a date column if index is not date
                # Common candidates: "date", "timestamp", "datetime"
                found_date = False
                for col in ["date", "timestamp", "datetime", "Date", "Timestamp"]:
                    if col in df_input.columns:
                        df_input = df_input.set_index(col)
                        found_date = True
                        break

                if not found_date:
                    # try convert index
                    try:
                        df_input.index = pd.to_datetime(df_input.index)
                    except Exception:
                        pass

            # Ensure index is pd.Timestamp compatible
            # (convert datetime.date to Timestamp)
            # This is handled by pd.to_datetime but let's be safe for object index
            # 非 DatetimeIndex 索引统一转 datetime(兼容 pandas 2.x str dtype)
            if not isinstance(df_input.index, pd.DatetimeIndex):
                try:
                    df_input.index = pd.to_datetime(df_input.index)
                except Exception:
                    pass

            # Filter by date if provided
            if isinstance(df_input.index, pd.DatetimeIndex):
                df_input = _filter_datetime_index_frame_by_runtime_window(
                    df_input,
                    load_start_time,
                    end_time,
                    timezone,
                )
            elif load_start_time or end_time:
                if (
                    len(df_input) > 0
                    and isinstance(df_input.index[0], (dt_module.date))
                    and not isinstance(df_input.index[0], dt_module.datetime)
                ):
                    if load_start_time:
                        ts_start = _parse_runtime_boundary_timestamp(
                            load_start_time, timezone
                        )
                        df_input = df_input[df_input.index >= ts_start.date()]
                    if end_time:
                        ts_end = _parse_runtime_boundary_timestamp(end_time, timezone)
                        df_input = df_input[df_input.index <= ts_end.date()]

            df = to_indicator_frame(df_input, tz=date_only_rewriter.timezone)
            # 标的列判据对齐项目统一的别名表(schema.COLUMN_ALIASES)。原先只认英文
            # "symbol", 而 AKShare 的标准输出列名是 "股票代码" —— "从 AKShare 取多
            # 标的数据直接丢进 run_backtest" 这个最自然的用法会静默走进下方的单标的
            # 分支。这里重命名成 "symbol" 而非逐处适配下游: 后面的 isin / groupby /
            # dataframe_to_arrays 沿用同一个列名即可。
            resolved_symbol_col = resolve_columns(df).get("symbol")
            if resolved_symbol_col and resolved_symbol_col != "symbol":
                df = df.rename(columns={resolved_symbol_col: "symbol"})
            if "symbol" in df.columns:
                df = df.copy()
                df["symbol"] = df["symbol"].astype(str)
                filter_symbols = bool(symbols and "BENCHMARK" not in symbols)
                if filter_symbols:
                    # 被 isin 滤掉的标的只能从过滤前的 symbol 集合里减去白名单
                    # 求差集得到 —— isin 本身是整体布尔索引, 不是逐条判断,
                    # 拿不到"被剔除了哪些"这个信息, 只能靠过滤前后各留一份
                    # symbol 集合来对比。只记录, 不改这行既有的过滤判据本身。
                    pre_filter_symbols = set(df["symbol"].unique())
                    df = df[df["symbol"].isin(symbols)]
                    filtered_out_symbols.update(pre_filter_symbols.difference(symbols))
                if not df.empty:
                    detected_symbols = [str(s) for s in df["symbol"].unique().tolist()]
                    # 在用标的与下面最终登记为合约的 symbols 一致
                    date_only_rewriter.activate(
                        detected_symbols
                        if not symbols or symbols == ["BENCHMARK"]
                        else [*symbols, *detected_symbols],
                        session_asset_type_of,
                        underlying_of=session_underlying_of,
                    )
                    df, rewritten_rows = _rewrite_date_only_multi_symbol_frame(
                        df, date_only_rewriter
                    )
                    arrays = dataframe_to_arrays(df, tz=date_only_rewriter.timezone)
                    feed.add_arrays(
                        *arrays,  # type: ignore[arg-type]
                        interval_starts=_masked_interval_starts(
                            arrays[0],
                            rewritten_rows,
                            bar_period,
                            arrays[7],
                            fixer=daily_inferrer,
                        ),
                    )
                    grouped = df.groupby("symbol", sort=False)
                    for grouped_symbol, grouped_df in grouped:
                        sym = str(grouped_symbol)
                        data_map_for_indicators[sym] = grouped_df.copy()
                    if not symbols or symbols == ["BENCHMARK"]:
                        symbols = detected_symbols
                    else:
                        for sym in detected_symbols:
                            if sym not in symbols:
                                symbols.append(sym)
                feed.sort()
            else:
                target_symbol = symbols[0] if symbols else "BENCHMARK"
                # 同一时间戳出现多行 = 多标的被压成一条序列的可靠信号(真单标的数据
                # 每个时间戳只有一行, 故不会误报)。此前这条退化完全静默: 指标与撮合
                # 结果都不正确, instruments_config 按真实标的配的合约参数整体失效,
                # 下单真实 symbol 只会拿到 "Instrument not found"。
                if "timestamp" in df.columns and df["timestamp"].duplicated().any():
                    logger.warning(
                        "DataFrame 未识别到标的列, 已退化为单标的 %s 处理, 但检测到"
                        "同一时间戳存在多行 —— 多标的数据会被压成一条序列(指标与撮合"
                        "结果均不正确, instruments_config 按真实标的配置的合约参数也"
                        "会失效)。多标的请把标的列命名为 %s 之一, 或改用 "
                        "Dict[str, DataFrame] / list[Bar] 输入。",
                        target_symbol,
                        ", ".join(COLUMN_ALIASES["symbol"]),
                    )
                date_only_rewriter.activate(
                    symbols if target_symbol in symbols else [target_symbol],
                    session_asset_type_of,
                    underlying_of=session_underlying_of,
                )
                df, date_only = _rewrite_date_only_frame(df, date_only_rewriter)
                data_map_for_indicators[target_symbol] = df
                arrays = dataframe_to_arrays(
                    df, symbol=target_symbol, tz=date_only_rewriter.timezone
                )
                interval_starts = _arrays_interval_starts(
                    arrays,
                    date_only=date_only,
                    period=bar_period,
                    fixer=daily_inferrer,
                )
                feed.add_arrays(
                    *arrays,  # type: ignore[arg-type]
                    interval_starts=interval_starts,
                )
                feed.sort()
                if target_symbol not in symbols:
                    symbols = [target_symbol]
        elif isinstance(data, dict):
            # If explicit symbols are provided (i.e., not just the default "BENCHMARK"),
            # we filter the data dictionary to only include requested symbols.
            filter_symbols = "BENCHMARK" not in symbols
            date_only_rewriter.activate(
                [
                    *symbols,
                    *(s for s in data if not (filter_symbols and s not in symbols)),
                ],
                session_asset_type_of,
                underlying_of=session_underlying_of,
            )

            for sym, df in data.items():
                if filter_symbols and sym not in symbols:
                    filtered_out_symbols.add(sym)
                    continue

                # Ensure index is datetime
                if not isinstance(df.index, pd.DatetimeIndex):
                    # Try to find a date column if index is not date
                    found_date = False
                    for col in ["date", "timestamp", "datetime", "Date", "Timestamp"]:
                        if col in df.columns:
                            df = df.set_index(col)
                            df.index = pd.to_datetime(df.index)
                            found_date = True
                            break

                    if not found_date:
                        try:
                            df.index = pd.to_datetime(df.index)
                        except Exception:
                            pass

                # Filter by date
                if isinstance(df.index, pd.DatetimeIndex):
                    df = _filter_datetime_index_frame_by_runtime_window(
                        df,
                        load_start_time,
                        end_time,
                        timezone,
                    )

                df_prep, date_only = _rewrite_date_only_frame(
                    to_indicator_frame(df, tz=date_only_rewriter.timezone),
                    date_only_rewriter,
                )
                data_map_for_indicators[sym] = df_prep
                arrays = dataframe_to_arrays(
                    df_prep, symbol=sym, tz=date_only_rewriter.timezone
                )
                interval_starts = _arrays_interval_starts(
                    arrays,
                    date_only=date_only,
                    period=bar_period,
                    fixer=daily_inferrer,
                )
                feed.add_arrays(
                    *arrays,  # type: ignore[arg-type]
                    interval_starts=interval_starts,
                )
                if sym not in symbols:
                    symbols.append(sym)
            feed.sort()
        elif isinstance(data, list):
            if data:
                # Filter by date
                if load_start_time:
                    # Explicitly convert to int to satisfy mypy
                    ts_start_ns = _boundary_timestamp_to_utc_ns(
                        load_start_time, timezone
                    )
                    data = [b for b in data if b.timestamp >= ts_start_ns]  # type: ignore
                if end_time:
                    ts_end_ns = _boundary_timestamp_to_utc_ns(end_time, timezone)
                    data = [b for b in data if b.timestamp <= ts_end_ns]  # type: ignore

                # 前置过滤: 判据与 DataFrame(:3221 附近)/dict(:3250 附近) 两段
                # 完全一致, 避免三种形态在 symbols 上出现不一致的行为。
                filter_symbols = bool(symbols and "BENCHMARK" not in symbols)
                if filter_symbols:
                    kept_bars = []
                    for b in data:
                        if b.symbol not in symbols:  # type: ignore[union-attr]
                            filtered_out_symbols.add(b.symbol)  # type: ignore[union-attr]
                            continue
                        kept_bars.append(b)
                    data = kept_bars

                # 与 DataFrame/dict 分支一致: 数据里的标的并入 symbols 并登记合约,
                # 资产类型决定时段表(窗口切分、只有日期的改写都按它)。白名单另用
                # effective_symbols 下发, 不受此影响。
                for b in data:
                    if b.symbol not in symbols:  # type: ignore[union-attr]
                        symbols.append(b.symbol)  # type: ignore[union-attr]
                date_only_rewriter.activate(
                    symbols,
                    session_asset_type_of,
                    underlying_of=session_underlying_of,
                )
                data = _rewrite_date_only_bars(
                    data,  # type: ignore[arg-type]
                    date_only_rewriter,
                    bar_period,
                    daily_inferrer,
                )
                data.sort(key=lambda b: b.timestamp)
                feed.add_bars(data)  # type: ignore[arg-type]

                # Construct DataFrame for indicator calculation
                # Group by symbol just in case
                # 到达这里时 data 运行时必为 List[Bar](Tick/空/非法元素的列表已在
                # 分发链之前被 normalize_market_input 拦截并转为 DataFeed 走别的
                # 分支); mypy 静态上仍视 data 为 BacktestDataInput 的宽联合类型
                # (加宽是 Step 3 的要求), 故下面的属性访问需要 ignore。
                bars_by_sym: Dict[str, List[Dict[str, Any]]] = {}
                for bar in data:
                    if bar.symbol not in bars_by_sym:
                        bars_by_sym[bar.symbol] = []
                    bars_by_sym[bar.symbol].append(
                        {
                            "timestamp": pd.Timestamp(
                                bar.timestamp, unit="ns", tz="UTC"
                            ),
                            "open": bar.open,  # type: ignore[union-attr]
                            "high": bar.high,  # type: ignore[union-attr]
                            "low": bar.low,  # type: ignore[union-attr]
                            "close": bar.close,  # type: ignore[union-attr]
                            "volume": bar.volume,
                        }
                    )

                for sym, records in bars_by_sym.items():
                    df = pd.DataFrame(records)
                    if not df.empty:
                        df = df.set_index("timestamp")
                        df = df.sort_index()
                        data_map_for_indicators[sym] = df
    else:
        # 只从本地 Parquet 目录读取; 目录里没有的标的告警跳过, 不会联网取数
        if not symbols:
            logger.warning("No symbols specified and no data provided.")

        catalog = ParquetDataCatalog(root_path=catalog_path)
        logger.info(f"Loading backtest data from catalog root: {catalog.root}")
        # start_time / end_time already resolved above

        loaded_count = 0
        date_only_rewriter.activate(
            symbols,
            session_asset_type_of,
            underlying_of=session_underlying_of,
        )
        for sym in symbols:
            # Try Catalog
            df = catalog.read(
                sym,
                start_time=load_start_time,
                end_time=end_time,
                timezone=timezone,
            )
            if df.empty:
                logger.warning(f"Data not found in catalog for {sym}")
                catalog_missing_symbols.add(str(sym))
                continue

            if not df.empty:
                df, date_only = _rewrite_date_only_frame(
                    to_indicator_frame(df, tz=date_only_rewriter.timezone),
                    date_only_rewriter,
                )
                data_map_for_indicators[sym] = df
                arrays = dataframe_to_arrays(
                    df, symbol=sym, tz=date_only_rewriter.timezone
                )
                interval_starts = _arrays_interval_starts(
                    arrays,
                    date_only=date_only,
                    period=bar_period,
                    fixer=daily_inferrer,
                )
                feed.add_arrays(
                    *arrays,  # type: ignore[arg-type]
                    interval_starts=interval_starts,
                )
                loaded_count += 1

        if loaded_count > 0:
            feed.sort()
        else:
            if symbols:
                logger.warning("Failed to load data for all requested symbols.")

    return data, feed, symbols, session_resolver, calendar_adjustments
