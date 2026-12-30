"""回测报告公共片段: 格式化、基准对比、摘要与指标卡.

从 ``plot/report.py`` 拆出: 数值/表格格式化、基准对比段、摘要上下文、指标卡
HTML 与行情数据列选择。
"""

from typing import TYPE_CHECKING, Any, Optional, Union, cast

import pandas as pd

from ..analysis.benchmark import (
    build_benchmark_analysis as _build_benchmark_analysis,
)
from ..analysis.benchmark import (
    resolve_equity_curve as _resolve_equity_curve,
)
from ..utils import format_metric_value
from ._market_data import (
    resolve_market_data_column,
)

if TYPE_CHECKING:
    pass


# 行情规范化工具已抽取至 plot/_market_data.py 供 lwc 复用;此处保留模块级
# 私有别名,维持本文件既有调用点不变(零行为变化)。
_resolve_market_data_column = resolve_market_data_column


def _format_currency(value: float) -> str:
    """Format large numbers nicely."""
    sign = "-" if value < 0 else ""
    abs_value = abs(value)
    if abs_value >= 1_000_000_000:
        return f"{sign}{abs_value / 1_000_000_000:.2f}B"
    elif abs_value >= 1_000_000:
        return f"{sign}{abs_value / 1_000_000:.2f}M"
    elif abs_value >= 1_000:
        return f"{sign}{abs_value / 1_000:.2f}K"
    else:
        return f"{value:.2f}"


def _format_table(
    df: pd.DataFrame,
    max_rows: int = 10,
    percentage_columns: set[str] | None = None,
    compact_currency_columns: set[str] | None = None,
    compact_currency: bool = True,
) -> str:
    """Render a compact HTML table from a dataframe."""
    if df.empty:
        return "<div>暂无数据</div>"
    table = df.head(max_rows).copy()
    pct_cols = percentage_columns or set()
    money_cols = compact_currency_columns or set()
    for col in table.columns:
        if pd.api.types.is_float_dtype(table[col]):
            if col in pct_cols:
                table[col] = table[col].map(lambda x: f"{x * 100:,.6f}%")
            elif compact_currency and col in money_cols:
                table[col] = table[col].map(_format_currency)
            else:
                table[col] = table[col].map(lambda x: f"{x:,.6f}")
    table_html = table.to_html(index=False, border=0, classes="table")
    return f'<div class="table-scroll">{table_html}</div>'


def _rename_table_columns(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """Rename technical columns to user-friendly labels."""
    renamed = df.rename(columns={k: v for k, v in mapping.items() if k in df.columns})
    return cast(pd.DataFrame, renamed)


def _build_benchmark_sections(
    strategy_returns: pd.Series,
    benchmark: Optional[Union[str, pd.Series]],
    config: dict[str, Any],
) -> dict[str, str]:
    """Build benchmark comparison metrics and chart sections."""
    payload = _build_benchmark_analysis(
        strategy_returns=strategy_returns, benchmark=benchmark
    )
    if not bool(payload["available"]):
        empty_html = f'<div class="empty-panel">{payload["reason"]}</div>'
        return {
            "benchmark_metrics_html": empty_html,
            "benchmark_chart_html": empty_html,
        }
    benchmark_label = str(payload["benchmark"]["label"])
    summary = cast(dict[str, Optional[float]], payload["summary"])
    series_frame = pd.DataFrame(payload["series"])

    def metric_color(value: Optional[float]) -> str:
        if value is None or pd.isna(value):
            return ""
        if value > 0:
            return "positive"
        if value < 0:
            return "negative"
        return ""

    def metric_fmt(value: Optional[float], kind: str) -> str:
        if value is None or pd.isna(value):
            return "N/A"
        if kind == "pct":
            return f"{value * 100:.2f}%"
        return f"{value:.4f}"

    benchmark_metrics = [
        ("基准名称 (Benchmark)", benchmark_label, ""),
        (
            "累计超额收益 (Total Excess)",
            metric_fmt(summary["total_excess"], "pct"),
            metric_color(summary["total_excess"]),
        ),
        (
            "年化超额收益 (Annual Excess)",
            metric_fmt(summary["annual_excess"], "pct"),
            metric_color(summary["annual_excess"]),
        ),
        (
            "跟踪误差 (Tracking Error)",
            metric_fmt(summary["tracking_error"], "pct"),
            "",
        ),
        (
            "信息比率 (Information Ratio)",
            metric_fmt(summary["information_ratio"], "ratio"),
            metric_color(summary["information_ratio"]),
        ),
        (
            "Beta",
            metric_fmt(summary["beta"], "ratio"),
            metric_color(
                None if summary["beta"] is None else cast(float, summary["beta"]) - 1.0
            ),
        ),
        (
            "Alpha (Annual)",
            metric_fmt(summary["alpha"], "pct"),
            metric_color(summary["alpha"]),
        ),
    ]
    metrics_html = ""
    for label, value, color_cls in benchmark_metrics:
        metrics_html += (
            f'<div class="metric-card"><div class="metric-value {color_cls}">{value}'
            f'</div><div class="metric-label">{label}</div></div>'
        )
    go = __import__("plotly.graph_objects", fromlist=["Figure"])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=series_frame["date"],
            y=series_frame["strategy_cum_return"],
            mode="lines",
            name="策略累计收益",
            line=dict(color="#1f77b4", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=series_frame["date"],
            y=series_frame["benchmark_cum_return"],
            mode="lines",
            name=f"基准累计收益 ({benchmark_label})",
            line=dict(color="#7f8c8d", width=2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=series_frame["date"],
            y=series_frame["excess_cum_return"],
            mode="lines",
            name="累计超额收益",
            line=dict(color="#c0392b", width=2),
        )
    )
    fig.update_layout(
        title="策略与基准累计收益对比 (Cumulative Return Comparison)",
        template="plotly_white",
        yaxis=dict(tickformat=".2%"),
        height=420,
        margin=dict(l=20, r=20, t=60, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="x unified",
    )
    chart_html = fig.to_html(full_html=False, include_plotlyjs=False, config=config)
    return {
        "benchmark_metrics_html": metrics_html,
        "benchmark_chart_html": chart_html,
    }


def _build_summary_context(result: Any, curve_freq: str = "D") -> dict[str, str]:
    """Build summary text values for report header."""
    equity_curve = _resolve_equity_curve(result, curve_freq)
    start_date = "N/A"
    end_date = "N/A"
    duration_str = "N/A"
    final_equity_str = "N/A"
    initial_cash_str = (
        f"{result.initial_cash:,.2f}" if hasattr(result, "initial_cash") else "N/A"
    )

    if not equity_curve.empty:
        start_ts = equity_curve.index[0]
        end_ts = equity_curve.index[-1]
        start_date = start_ts.strftime("%Y-%m-%d")
        end_date = end_ts.strftime("%Y-%m-%d")
        duration_str = f"{(end_ts - start_ts).days} 天"
        final_equity_str = f"{equity_curve.iloc[-1]:,.2f}"

    return {
        "start_date": start_date,
        "end_date": end_date,
        "duration_str": duration_str,
        "initial_cash": initial_cash_str,
        "final_equity": final_equity_str,
    }


def _get_metric_value(
    result: Any, metrics: Any, name: str, default: float = 0.0
) -> float:
    """Read metric value from object or metrics_df."""
    if hasattr(metrics, name):
        val = getattr(metrics, name)
        try:
            return float(val)
        except (ValueError, TypeError):
            return default
    try:
        return float(cast(Any, result.metrics_df.loc[name, "value"]))
    except Exception:
        return default


def _build_metrics_html(result: Any) -> str:
    """Build key-metrics HTML cards."""
    metrics = result.metrics
    closed_trade_count = _get_metric_value(
        result,
        metrics,
        "closed_trade_count",
        default=float(len(result.trades_df)),
    )
    execution_count = _get_metric_value(
        result,
        metrics,
        "execution_count",
        default=float(len(getattr(result, "executions_df", pd.DataFrame()))),
    )
    open_position_count = _get_metric_value(result, metrics, "open_position_count")

    def get_color_class(val: float) -> str:
        if val > 0:
            return "positive"
        if val < 0:
            return "negative"
        return ""

    metric_data = [
        (
            "累计收益率 (Total Return)",
            metrics.total_return_pct,
            format_metric_value("total_return_pct", metrics.total_return_pct),
            get_color_class(metrics.total_return_pct),
        ),
        (
            "年化收益率 (CAGR)",
            metrics.annualized_return,
            format_metric_value("annualized_return", metrics.annualized_return),
            get_color_class(metrics.annualized_return),
        ),
        (
            "平均盈亏 (Avg PnL)",
            _get_metric_value(result, metrics, "avg_pnl"),
            f"{_get_metric_value(result, metrics, 'avg_pnl'):.2f}",
            get_color_class(_get_metric_value(result, metrics, "avg_pnl")),
        ),
        (
            "夏普比率 (Sharpe)",
            metrics.sharpe_ratio,
            f"{metrics.sharpe_ratio:.2f}",
            get_color_class(metrics.sharpe_ratio),
        ),
        (
            "索提诺比率 (Sortino)",
            _get_metric_value(result, metrics, "sortino_ratio"),
            f"{_get_metric_value(result, metrics, 'sortino_ratio'):.2f}",
            get_color_class(_get_metric_value(result, metrics, "sortino_ratio")),
        ),
        (
            "卡玛比率 (Calmar)",
            _get_metric_value(result, metrics, "calmar_ratio"),
            f"{_get_metric_value(result, metrics, 'calmar_ratio'):.2f}",
            get_color_class(_get_metric_value(result, metrics, "calmar_ratio")),
        ),
        (
            "最大回撤 (Max DD)",
            metrics.max_drawdown_pct,
            format_metric_value("max_drawdown_pct", metrics.max_drawdown_pct),
            "negative",
        ),
        (
            "最大回撤金额 (Max DD Amount)",
            _get_metric_value(result, metrics, "max_drawdown_value"),
            _format_currency(_get_metric_value(result, metrics, "max_drawdown_value")),
            "negative",
        ),
        (
            "波动率 (Volatility)",
            metrics.volatility,
            format_metric_value("volatility", metrics.volatility),
            "",
        ),
        (
            "胜率 (Win Rate)",
            metrics.win_rate,
            format_metric_value("win_rate", metrics.win_rate),
            "",
        ),
        (
            "盈亏比 (Profit Factor)",
            _get_metric_value(result, metrics, "profit_factor"),
            f"{_get_metric_value(result, metrics, 'profit_factor'):.2f}",
            "",
        ),
        (
            "凯利公式 (Kelly)",
            _get_metric_value(result, metrics, "kelly_criterion"),
            format_metric_value(
                "kelly_criterion",
                _get_metric_value(result, metrics, "kelly_criterion"),
            ),
            "",
        ),
        (
            "已完成交易数 (Closed Trades)",
            closed_trade_count,
            f"{closed_trade_count:.0f}",
            "",
        ),
        (
            "成交笔数 (Executions)",
            execution_count,
            f"{execution_count:.0f}",
            "",
        ),
        (
            "未平仓标的数 (Open Positions)",
            open_position_count,
            f"{open_position_count:.0f}",
            "",
        ),
    ]

    metrics_html = ""
    for label, _raw_val, fmt_val, color_cls in metric_data:
        metrics_html += f"""
        <div class="metric-card">
            <div class="metric-value {color_cls}">{fmt_val}</div>
            <div class="metric-label">{label}</div>
        </div>
        """
    return metrics_html


def _select_plot_symbol(
    result: Any,
    market_data: Optional[Union[pd.DataFrame, dict[str, pd.DataFrame]]],
    plot_symbol: Optional[str],
) -> Optional[str]:
    if plot_symbol:
        return str(plot_symbol)
    trades_df = getattr(result, "trades_df", pd.DataFrame())
    if (
        isinstance(trades_df, pd.DataFrame)
        and not trades_df.empty
        and "symbol" in trades_df.columns
    ):
        counts = trades_df["symbol"].dropna().astype(str).value_counts()
        if not counts.empty:
            return str(counts.index[0])
    if isinstance(market_data, dict):
        keys = [str(k) for k in market_data.keys()]
        if keys:
            return keys[0]
    if isinstance(market_data, pd.DataFrame):
        symbol_col = _resolve_market_data_column(
            market_data, ["symbol", "code", "ticker", "ts_code", "股票代码"]
        )
        if symbol_col is not None:
            symbols = market_data[symbol_col].dropna().astype(str).str.strip()
            if not symbols.empty:
                return str(symbols.iloc[0])
    return None
