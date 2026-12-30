"""回测报告生成入口.

原 ``plot/report.py`` 的模板常量、格式化/基准/指标/表格/图表段构建拆入
``_report_template`` / ``_report_metrics`` / ``_report_chart`` / ``_report_tables``;
本模块保留 ``plot_report`` 入口并再导出原有模块级名字, 导入路径保持不变。
"""

import base64
import datetime
import html
from collections.abc import Mapping
from typing import TYPE_CHECKING, Optional, Union

import pandas as pd

from ..analysis.benchmark import (
    normalize_curve_freq as _normalize_curve_freq,
)
from ._market_data import (
    normalize_market_data_frame,
)
from ._report_chart import (
    _build_chart_html_sections,
    _extract_symbol_market_data,
)
from ._report_metrics import (
    _build_benchmark_sections,
    _build_metrics_html,
    _build_summary_context,
    _format_currency,
    _format_table,
    _get_metric_value,
    _rename_table_columns,
    _resolve_market_data_column,
    _select_plot_symbol,
)
from ._report_tables import _build_analysis_table_sections
from ._report_template import (
    AKQUANT_ICON_SVG,
    AKQUANT_LOGO_SVG,
    HTML_TEMPLATE,
)
from .utils import check_plotly, get_color

if TYPE_CHECKING:
    from ..backtest import BacktestResult

_normalize_market_data_frame = normalize_market_data_frame


def plot_report(
    result: "BacktestResult",
    title: str = "AKQuant 策略回测报告",
    filename: str = "akquant_report.html",
    show: bool = False,
    compact_currency: bool = True,
    market_data: Optional[Union[pd.DataFrame, dict[str, pd.DataFrame]]] = None,
    plot_symbol: Optional[str] = None,
    include_trade_kline: bool = True,
    include_indicators: bool = False,
    indicator_name: Optional[str] = None,
    indicator_symbol: Optional[str] = None,
    indicator_include_warmup: bool = True,
    benchmark: Optional[Union[str, pd.Series]] = None,
    curve_freq: str = "D",
    symbol_names: Optional[Mapping[str, str]] = None,
) -> None:
    """
    生成类似 QuantStats 的整合版 HTML 报告 (中文优化版).

    内容包括:
    1. 核心指标概览 (Key Metrics)
    2. 权益曲线、回撤、月度热力图 (Dashboard)
    3. 交易分布与持仓时间分析 (Trade Analysis)

    :param compact_currency: 是否将金额列按 K/M/B 紧凑显示
    :param include_indicators: 是否在报告中包含自定义指标预览区块
    :param indicator_name: 可选指标键过滤，仅展示指定指标
    :param indicator_symbol: 可选标的过滤，仅展示指定标的指标
    :param indicator_include_warmup: 是否在指标报告区块中保留预热点
    :param benchmark: 基准收益序列 (pd.Series) 或基准标识字符串
    :param curve_freq: 曲线频率，默认 "D" 为日频末值，"raw" 为原始频率
    :param symbol_names: 可选，``{标的代码: 名称}`` 映射。命中的标的在归因表与
        K 线复盘图标题里显示为 ``代码 · 名称``；未命中的照旧只有代码，不传时
        报告与之前完全一致。
    """
    if not check_plotly():
        return
    normalized_curve_freq = _normalize_curve_freq(curve_freq)

    # Prepare Icon
    icon_b64 = base64.b64encode(AKQUANT_ICON_SVG.encode("utf-8")).decode("utf-8")
    favicon_uri = f"data:image/svg+xml;base64,{icon_b64}"

    summary_context = _build_summary_context(result, curve_freq=normalized_curve_freq)
    metrics_html = _build_metrics_html(result)
    chart_sections = _build_chart_html_sections(
        result=result,
        market_data=market_data,
        plot_symbol=plot_symbol,
        symbol_names=symbol_names,
        include_trade_kline=include_trade_kline,
        include_indicators=include_indicators,
        indicator_name=indicator_name,
        indicator_symbol=indicator_symbol,
        indicator_include_warmup=indicator_include_warmup,
        benchmark=benchmark,
        curve_freq=normalized_curve_freq,
    )
    analysis_sections = _build_analysis_table_sections(
        result, compact_currency=compact_currency, symbol_names=symbol_names
    )

    # 4. Assemble HTML
    html_content = HTML_TEMPLATE.format(
        title=html.escape(str(title)),
        up_color=get_color("light", "up_color"),
        down_color=get_color("light", "down_color"),
        favicon_uri=favicon_uri,
        icon_svg=AKQUANT_LOGO_SVG,
        date=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        start_date=summary_context["start_date"],
        end_date=summary_context["end_date"],
        duration_str=summary_context["duration_str"],
        initial_cash=summary_context["initial_cash"],
        final_equity=summary_context["final_equity"],
        metrics_html=metrics_html,
        dashboard_html=chart_sections["dashboard_html"],
        indicator_section_html=chart_sections["indicator_section_html"],
        yearly_returns_html=chart_sections["yearly_returns_html"],
        returns_dist_html=chart_sections["returns_dist_html"],
        rolling_metrics_html=chart_sections["rolling_metrics_html"],
        benchmark_metrics_html=chart_sections["benchmark_metrics_html"],
        benchmark_chart_html=chart_sections["benchmark_chart_html"],
        trades_dist_html=chart_sections["trades_dist_html"],
        pnl_duration_html=chart_sections["pnl_duration_html"],
        strategy_kline_html=chart_sections["strategy_kline_html"],
        risk_reject_ratio_html=chart_sections["risk_reject_ratio_html"],
        risk_reason_ratio_html=chart_sections["risk_reason_ratio_html"],
        risk_reject_trend_html=chart_sections["risk_reject_trend_html"],
        risk_reject_trend_by_strategy_html=chart_sections[
            "risk_reject_trend_by_strategy_html"
        ],
        risk_reason_trend_html=chart_sections["risk_reason_trend_html"],
        analysis_overview_html=analysis_sections["analysis_overview_html"],
        exposure_summary_html=analysis_sections["exposure_summary_html"],
        capacity_summary_html=analysis_sections["capacity_summary_html"],
        attribution_summary_html=analysis_sections["attribution_summary_html"],
        orders_by_strategy_html=analysis_sections["orders_by_strategy_html"],
        executions_by_strategy_html=analysis_sections["executions_by_strategy_html"],
        risk_by_strategy_html=analysis_sections["risk_by_strategy_html"],
        liquidation_audit_html=analysis_sections["liquidation_audit_html"],
        risk_charts_html=chart_sections["risk_charts_html"],
    )

    # 5. Save File
    try:
        with open(filename, "w", encoding="utf-8") as f:
            f.write(html_content)
        print(f"Report saved to: {filename}")

        if show:
            import os
            import webbrowser

            webbrowser.open(f"file://{os.path.abspath(filename)}")

    except Exception as e:
        print(f"Error saving report: {e}")


__all__ = [
    "AKQUANT_ICON_SVG",
    "AKQUANT_LOGO_SVG",
    "HTML_TEMPLATE",
    "_build_analysis_table_sections",
    "_build_benchmark_sections",
    "_build_chart_html_sections",
    "_build_metrics_html",
    "_build_summary_context",
    "_extract_symbol_market_data",
    "_format_currency",
    "_format_table",
    "_get_metric_value",
    "_normalize_market_data_frame",
    "_rename_table_columns",
    "_resolve_market_data_column",
    "_select_plot_symbol",
    "plot_report",
]
