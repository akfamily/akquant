"""参数滚动前向（walk-forward）优化入口.

从 ``optimize.py`` 拆出: ``run_walk_forward`` 的样本内网格搜索与样本外验证。
"""

from typing import (
    Any,
    List,
    Mapping,
    Optional,
    Sequence,
    Type,
    Union,
    cast,
)

import pandas as pd

from ._optimize_data import (
    _GRID_SEARCH_ONLY_KWARGS,
    OptimizationData,
    _build_optimization_timeline,
    _filter_optimization_data_by_symbols,
    _normalize_symbol_values,
    _prepare_optimization_data,
    _resolve_optimization_backtest_kwargs,
    _slice_optimization_data,
)
from ._optimize_grid import (
    run_grid_search,
)
from ._optimize_worker import (
    _is_functional_strategy,
    _keep_callers_run_info,
)
from .backtest import run_backtest
from .log import get_logger
from .strategy import Strategy
from .strategy.run_info import plain_run_info

logger = get_logger("optimize")


def run_walk_forward(
    strategy: Type[Strategy],
    param_grid: Mapping[str, Sequence[Any]],
    data: OptimizationData,
    train_period: int,
    test_period: int,
    metric: Union[str, List[str]] = "sharpe_ratio",
    ascending: Union[bool, List[bool]] = False,
    initial_cash: float = 100_000.0,
    warmup_period: int = 0,
    warmup_calc: Optional[Any] = None,
    constraint: Optional[Any] = None,
    result_filter: Optional[Any] = None,
    compounding: bool = False,
    timeout: Optional[float] = None,
    max_tasks_per_child: Optional[int] = None,
    run_info: Optional[Mapping[str, Any]] = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """
    执行 Walk-Forward Optimization (WFO).

    将数据切分为多个 "训练集+测试集" 片段，滚动优化参数并验证。

    :param strategy: 策略类
    :param param_grid: 参数网格
    :param data: 回测数据 (支持 DataFrame 或 Dict[str, DataFrame])
    :param train_period: 训练窗口长度 (Bar数量)
    :param test_period: 测试窗口长度 (Bar数量)
    :param metric: 优化目标指标 (默认: "sharpe_ratio")，支持多字段排序列表。
                   对应 run_grid_search 的 sort_by 参数。
    :param ascending: 排序方向 (默认: False, 即降序)，支持单值或多值列表。
                      对应 run_grid_search 的 ascending 参数。
    :param initial_cash: 初始资金 (默认: 100,000.0)
    :param warmup_period: 基础预热长度 (Bar数量)
    :param warmup_calc: 动态预热计算函数 (可选)
    :param constraint: 参数约束函数 (可选)
    :param result_filter: 结果筛选函数 (可选)
    :param compounding: 是否使用复利拼接结果 (True=复利, False=累加盈亏, 默认: False)
    :param timeout: 单次优化任务超时时间 (秒)
    :param max_tasks_per_child: Worker 重启频率
    :param run_info: 运行信息, 同 ``run_backtest(run_info=)``; 样本内网格搜索与
                     样本外回测都收到同一份内容
    :param kwargs: 透传给 run_grid_search 和 run_backtest 的其他参数。
                   其中 max_workers/db_path/forward_worker_logs/return_df 等
                   仅 run_grid_search 专用的键，在转发给样本外 run_backtest 前
                   会被过滤掉（参见 ``_GRID_SEARCH_ONLY_KWARGS``），不会传给
                   run_backtest。
    :return: 包含拼接后资金曲线的 DataFrame
    """
    kwargs = _resolve_optimization_backtest_kwargs(data, kwargs)
    checked_run_info = plain_run_info(run_info)
    if checked_run_info is not None:
        # 经 kwargs 同时转给样本内 run_grid_search 与样本外 run_backtest
        kwargs["run_info"] = checked_run_info
    requested_symbols = _normalize_symbol_values(kwargs.get("symbols"))
    prepared_data = _prepare_optimization_data(data)
    prepared_data = _filter_optimization_data_by_symbols(
        prepared_data,
        requested_symbols,
    )
    timeline = _build_optimization_timeline(prepared_data)
    total_len = len(timeline)
    if total_len < train_period + test_period:
        raise ValueError(
            f"Data length ({total_len}) is too short for "
            f"train ({train_period}) + test ({test_period})."
        )

    logger.info(
        "Starting Walk-Forward Optimization: Train=%s, Test=%s, Total Bars=%s",
        train_period,
        test_period,
        total_len,
    )

    oos_results = []
    current_capital = initial_cash

    # 滚动窗口循环
    # Step size is test_period
    for i in range(0, total_len - train_period - test_period + 1, test_period):
        train_start_idx = i
        train_end_idx = i + train_period
        oos_start_idx = train_end_idx
        oos_end_idx = min(oos_start_idx + test_period, total_len)

        train_start_time = timeline[train_start_idx]
        train_end_exclusive = (
            timeline[train_end_idx] if train_end_idx < total_len else None
        )
        train_end_time = timeline[train_end_idx - 1]
        oos_start_time = timeline[oos_start_idx]
        oos_end_exclusive = timeline[oos_end_idx] if oos_end_idx < total_len else None
        oos_end_time = timeline[oos_end_idx - 1]
        train_data = _slice_optimization_data(
            prepared_data,
            train_start_time,
            train_end_exclusive,
        )

        logger.info(
            "=== Window %s: Train [%s - %s] ===",
            i // test_period + 1,
            train_start_time,
            train_end_time,
        )

        # 2. 样本内优化 (Optimization)
        opt_results = run_grid_search(
            strategy=strategy,
            param_grid=param_grid,
            data=train_data,
            sort_by=metric,
            ascending=ascending,
            return_df=True,
            warmup_calc=warmup_calc,
            constraint=constraint,
            result_filter=result_filter,
            initial_cash=initial_cash,
            timeout=timeout,
            max_tasks_per_child=max_tasks_per_child,
            # 窗口内全部失败不抛, 保持 walk-forward 原有行为
            raise_on_all_failed=False,
            **kwargs,
        )

        if isinstance(opt_results, list) or opt_results.empty:
            logger.warning(
                "Optimization failed or returned no results. Skipping window."
            )
            continue

        # 窗口内每个组合都失败: 结果表非空但全是 -999 的失败行, 不能拿它的
        # 第一行当"最佳参数"去跑样本外
        if "error" in opt_results.columns and opt_results["error"].notna().all():
            top_error = str(opt_results["error"].mode().iloc[0])[:200]
            logger.warning(
                "Window %s: all %s parameter combinations failed in training "
                "(top error: %s). Skipping window.",
                i // test_period + 1,
                len(opt_results),
                top_error,
            )
            continue

        # 获取最佳参数: 取第一条成功的行(失败行已排在最后, 这里再防一层)
        if "error" in opt_results.columns:
            ok_rows = opt_results[opt_results["error"].isna()]
            best_row = ok_rows.iloc[0]
        else:
            best_row = opt_results.iloc[0]
        best_params = {k: best_row[k] for k in param_grid.keys()}

        # 显示排序指标的值
        metric_str = ""
        if isinstance(metric, list):
            metric_str = ", ".join([f"{m}={best_row.get(m, 0):.4f}" for m in metric])
        else:
            metric_str = f"{metric}={best_row.get(metric, 0):.4f}"

        logger.info("Best Params: %s (%s)", best_params, metric_str)

        # 计算实际需要的预热期
        current_warmup = warmup_period
        if warmup_calc:
            try:
                current_warmup = max(current_warmup, warmup_calc(best_params))
            except Exception:
                pass

        slice_start_idx = max(0, oos_start_idx - current_warmup)
        slice_start_time = timeline[slice_start_idx]
        test_data_with_warmup = _slice_optimization_data(
            prepared_data,
            slice_start_time,
            oos_end_exclusive,
        )

        # 4. 样本外验证 (Backtest)
        # 使用最佳参数运行回测
        # 注意：这里我们使用一个新的 initial_cash 进行回测，后续再拼接
        backtest_kwargs = {
            k: v for k, v in kwargs.items() if k not in _GRID_SEARCH_ONLY_KWARGS
        }
        if best_params and _is_functional_strategy(strategy):
            # 与 _run_single_backtest 同理：函数式策略没有构造器，
            # 最佳参数必须经 context 注入 ctx，否则样本外回测会静默使用
            # 策略内部默认值，导致拼接出的净值曲线与日志打印的 Best Params 不符。
            merged_context = dict(backtest_kwargs.get("context") or {})
            merged_context.update(best_params)
            backtest_kwargs["context"] = merged_context
        else:
            backtest_kwargs.update(best_params)
        _keep_callers_run_info(backtest_kwargs, best_params, kwargs)
        backtest_kwargs["initial_cash"] = initial_cash
        backtest_kwargs["warmup_period"] = current_warmup

        logger.info(
            "Test [%s - %s] (Warmup: %s)",
            oos_start_time,
            oos_end_time,
            current_warmup,
        )

        bt_result = run_backtest(
            strategy=strategy, data=test_data_with_warmup, **backtest_kwargs
        )

        # 5. 提取并拼接结果
        equity_curve = bt_result.equity_curve

        if equity_curve.empty:
            logger.warning("Empty equity curve in OOS.")
            continue

        # 处理时区不匹配问题
        idx = equity_curve.index
        # Cast to DatetimeIndex to access .tz
        dt_idx = (
            cast(pd.DatetimeIndex, idx) if isinstance(idx, pd.DatetimeIndex) else None
        )

        if (
            dt_idx is not None
            and dt_idx.tz is not None
            and oos_start_time.tzinfo is None
        ):
            # 如果结果有时区但原始数据没有，假设原始数据是本地时间并本地化
            # 或者将结果转换为 naive (不太推荐，可能丢失信息)
            # 这里尝试将 oos_start_time 本地化到结果的时区
            try:
                oos_start_time = oos_start_time.tz_localize(dt_idx.tz)
            except Exception:
                # 如果失败 (例如可能是 UTC)，尝试转为 naive 进行比较
                equity_curve = equity_curve.tz_localize(None)
        elif (
            dt_idx is None or dt_idx.tz is None
        ) and oos_start_time.tzinfo is not None:
            equity_curve = equity_curve.tz_localize(oos_start_time.tzinfo)

        # 过滤时间段
        valid_equity = equity_curve[equity_curve.index >= oos_start_time]
        if valid_equity.empty:
            logger.warning("No equity data in valid OOS period.")
            continue
        # 本段样本外收益的基准: 样本外起点前最后一个权益点。预热期内不调 on_bar, 但
        # on_after_trading 等回调照常触发, 策略在那里下单时预热段就有盈亏; 以
        # initial_cash 为基准会把这部分算进样本外。预热段没有成交时该点就等于
        # initial_cash, 结果不变; 没有预热段(warmup 为 0)时退回 initial_cash。
        pre_oos_equity = equity_curve[equity_curve.index < oos_start_time]
        segment_base = (
            float(pre_oos_equity.iloc[-1]) if not pre_oos_equity.empty else initial_cash
        )
        if segment_base <= 0:
            segment_base = initial_cash

        # 拼接逻辑
        if compounding:
            # 复利模式：计算收益率并累乘
            # 收益率 = (当前净值 - 上一刻净值) / 上一刻净值
            # 但这里我们是基于一段独立的 equity curve
            # 计算该段的收益率序列
            returns = valid_equity.pct_change().fillna(0)
            # 第一个点的收益率相对本段基准(样本外起点前的权益)计算
            first_ret = (valid_equity.iloc[0] - segment_base) / segment_base
            returns.iloc[0] = first_ret

            # 将收益率记录下来，最后统一计算？
            # 或者直接计算调整后的净值
            # 累积净值 = current_capital * (1 + returns).cumprod()
            # 这种方式每一段的起点是上一段的终点

            # 简单做法：将收益率序列存起来，最后统一 cumprod
            # 但我们需要返回 DataFrame，最好包含 params
            segment_df = pd.DataFrame({"return": returns})
            segment_df["equity"] = (
                current_capital * (1 + segment_df["return"]).cumprod()
            )
            current_capital = segment_df["equity"].iloc[-1]

        else:
            # 累加模式 (默认)：计算 PnL 并累加
            # PnL = 当前净值 - 本段基准(样本外起点前的权益)
            pnl = valid_equity - segment_base

            # 调整后的净值 = 上一段结束资金 + 当前段PnL
            adjusted_equity = current_capital + pnl
            segment_df = pd.DataFrame({"equity": adjusted_equity})
            current_capital = adjusted_equity.iloc[-1]

        # 添加元数据
        segment_df["train_start"] = train_start_time
        segment_df["train_end"] = train_end_time
        for k, v in best_params.items():
            segment_df[k] = v

        oos_results.append(segment_df)

    if not oos_results:
        logger.warning("Walk-Forward Optimization produced no results.")
        return pd.DataFrame()

    # 6. 合并所有片段
    final_df = pd.concat(oos_results)

    # 填补空缺 (如果时间不连续) ? WFO 通常是连续的
    return final_df
