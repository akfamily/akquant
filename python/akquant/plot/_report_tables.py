"""回测报告分析表段 HTML 构建.

从 ``plot/report.py`` 拆出: 交易分析、基准与收益统计等表格段的 HTML 构建
(``_build_analysis_table_sections``)。
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Optional

import pandas as pd

from ._market_data import (
    format_symbol_label,
)

if TYPE_CHECKING:
    pass

from ._report_metrics import (
    _format_currency,
    _format_table,
    _rename_table_columns,
)


def _build_analysis_table_sections(
    result: Any,
    compact_currency: bool = True,
    symbol_names: Optional[Mapping[str, str]] = None,
) -> dict[str, str]:
    """Build attribution/exposure/capacity HTML tables."""
    overview_cards: list[tuple[str, str]] = []

    def add_overview_card(label: str, value: str) -> None:
        overview_cards.append((label, value))

    exposure_df = (
        result.exposure_df() if hasattr(result, "exposure_df") else pd.DataFrame()
    )
    if not exposure_df.empty:
        latest_net_exposure_pct = float(exposure_df["net_exposure_pct"].iloc[-1])
        latest_gross_exposure_pct = float(exposure_df["gross_exposure_pct"].iloc[-1])
        max_leverage = float(exposure_df["leverage"].max())
        add_overview_card("最新净暴露比", f"{latest_net_exposure_pct * 100:.2f}%")
        add_overview_card("最新总暴露比", f"{latest_gross_exposure_pct * 100:.2f}%")
        add_overview_card("最大杠杆", f"{max_leverage:.4f}")
        exposure_view = pd.DataFrame(
            [
                {
                    "latest_net_exposure_pct": latest_net_exposure_pct,
                    "latest_gross_exposure_pct": latest_gross_exposure_pct,
                    "max_leverage": max_leverage,
                }
            ]
        )
        exposure_view = _rename_table_columns(
            exposure_view,
            {
                "latest_net_exposure_pct": "最新净暴露比 (Latest Net Exposure %)",
                "latest_gross_exposure_pct": "最新总暴露比 (Latest Gross Exposure %)",
                "max_leverage": "最大杠杆 (Max Leverage)",
            },
        )
        exposure_summary_html = _format_table(
            exposure_view,
            max_rows=1,
            percentage_columns={
                "最新净暴露比 (Latest Net Exposure %)",
                "最新总暴露比 (Latest Gross Exposure %)",
            },
            compact_currency=compact_currency,
        )
    else:
        exposure_summary_html = "<div>暂无暴露数据</div>"

    capacity_df = (
        result.capacity_df() if hasattr(result, "capacity_df") else pd.DataFrame()
    )
    if not capacity_df.empty:
        total_order_count = float(capacity_df["order_count"].sum())
        total_filled_value = float(capacity_df["filled_value"].sum())
        avg_fill_rate_qty = float(capacity_df["fill_rate_qty"].mean())
        avg_turnover = float(capacity_df["turnover"].mean())
        add_overview_card("总订单数", f"{total_order_count:,.0f}")
        add_overview_card("总成交额", _format_currency(total_filled_value))
        add_overview_card("平均成交率", f"{avg_fill_rate_qty * 100:.2f}%")
        add_overview_card("平均换手率", f"{avg_turnover * 100:.2f}%")
        capacity_view = pd.DataFrame(
            [
                {
                    "total_order_count": total_order_count,
                    "total_filled_value": total_filled_value,
                    "avg_fill_rate_qty": avg_fill_rate_qty,
                    "avg_turnover": avg_turnover,
                }
            ]
        )
        capacity_view = _rename_table_columns(
            capacity_view,
            {
                "total_order_count": "总订单数 (Total Orders)",
                "total_filled_value": "总成交额 (Total Filled Value)",
                "avg_fill_rate_qty": "平均成交率 (Avg Fill Rate Qty)",
                "avg_turnover": "平均换手率 (Avg Turnover)",
            },
        )
        capacity_summary_html = _format_table(
            capacity_view,
            max_rows=1,
            percentage_columns={
                "平均成交率 (Avg Fill Rate Qty)",
                "平均换手率 (Avg Turnover)",
            },
            compact_currency_columns={"总成交额 (Total Filled Value)"},
            compact_currency=compact_currency,
        )
    else:
        capacity_summary_html = "<div>暂无容量数据</div>"

    attribution_df = (
        result.attribution_df(by="symbol")
        if hasattr(result, "attribution_df")
        else pd.DataFrame()
    )
    if not attribution_df.empty:
        total_pnl = float(attribution_df["total_pnl"].sum())
        total_commission = float(attribution_df["total_commission"].sum())
        total_trade_count = float(attribution_df["trade_count"].sum())
        add_overview_card("归因总盈亏", _format_currency(total_pnl))
        add_overview_card("归因总手续费", _format_currency(total_commission))
        add_overview_card("归因交易次数", f"{total_trade_count:,.0f}")
        cols = [
            "group",
            "trade_count",
            "total_pnl",
            "contribution_pct",
            "total_commission",
        ]
        cols = [c for c in cols if c in attribution_df.columns]
        attribution_view = attribution_df[cols].copy()
        # 归因表由 attribution_df(by="symbol") 构建, group 列即标的代码,
        # 名称映射只对标的生效; 将来若支持按策略/行业归因需重新评估。
        if (
            symbol_names is not None
            and len(symbol_names) > 0
            and "group" in attribution_view.columns
        ):
            attribution_view["group"] = [
                format_symbol_label(value, symbol_names) if pd.notna(value) else value
                for value in attribution_view["group"]
            ]
        attribution_view = _rename_table_columns(
            attribution_view,
            {
                "group": "分组 (Group)",
                "trade_count": "交易次数 (Trade Count)",
                "total_pnl": "总盈亏 (Total PnL)",
                "contribution_pct": "贡献占比 (Contribution %)",
                "total_commission": "总手续费 (Total Commission)",
            },
        )
        attribution_summary_html = _format_table(
            attribution_view,
            max_rows=10,
            percentage_columns={"贡献占比 (Contribution %)"},
            compact_currency_columns={
                "总盈亏 (Total PnL)",
                "总手续费 (Total Commission)",
            },
            compact_currency=compact_currency,
        )
    else:
        attribution_summary_html = "<div>暂无归因数据</div>"

    orders_by_strategy_df = (
        result.orders_by_strategy()
        if hasattr(result, "orders_by_strategy")
        else pd.DataFrame()
    )
    if not orders_by_strategy_df.empty:
        cols = [
            "owner_strategy_id",
            "order_count",
            "filled_order_count",
            "filled_quantity",
            "filled_value",
            "fill_rate_qty",
        ]
        cols = [c for c in cols if c in orders_by_strategy_df.columns]
        orders_by_strategy_view = _rename_table_columns(
            orders_by_strategy_df[cols],
            {
                "owner_strategy_id": "策略ID (Strategy ID)",
                "order_count": "订单数 (Orders)",
                "filled_order_count": "已成交订单数 (Filled Orders)",
                "filled_quantity": "成交数量 (Filled Qty)",
                "filled_value": "成交额 (Filled Value)",
                "fill_rate_qty": "数量成交率 (Fill Rate Qty)",
            },
        )
        orders_by_strategy_html = _format_table(
            orders_by_strategy_view,
            max_rows=20,
            percentage_columns={"数量成交率 (Fill Rate Qty)"},
            compact_currency_columns={"成交额 (Filled Value)"},
            compact_currency=compact_currency,
        )
    else:
        orders_by_strategy_html = "<div>暂无策略归属订单聚合数据</div>"

    executions_by_strategy_df = (
        result.executions_by_strategy()
        if hasattr(result, "executions_by_strategy")
        else pd.DataFrame()
    )
    if not executions_by_strategy_df.empty:
        cols = [
            "owner_strategy_id",
            "execution_count",
            "total_quantity",
            "total_notional",
            "total_commission",
            "avg_fill_price",
        ]
        cols = [c for c in cols if c in executions_by_strategy_df.columns]
        executions_by_strategy_view = _rename_table_columns(
            executions_by_strategy_df[cols],
            {
                "owner_strategy_id": "策略ID (Strategy ID)",
                "execution_count": "成交笔数 (Executions)",
                "total_quantity": "总成交数量 (Total Qty)",
                "total_notional": "总成交额 (Total Notional)",
                "total_commission": "总手续费 (Total Commission)",
                "avg_fill_price": "平均成交价 (Avg Fill Price)",
            },
        )
        executions_by_strategy_html = _format_table(
            executions_by_strategy_view,
            max_rows=20,
            compact_currency_columns={
                "总成交额 (Total Notional)",
                "总手续费 (Total Commission)",
            },
            compact_currency=compact_currency,
        )
    else:
        executions_by_strategy_html = "<div>暂无策略归属成交聚合数据</div>"

    risk_by_strategy_df = (
        result.risk_rejections_by_strategy()
        if hasattr(result, "risk_rejections_by_strategy")
        else pd.DataFrame()
    )
    if not risk_by_strategy_df.empty:
        cols = [
            "owner_strategy_id",
            "risk_reject_count",
            "daily_loss_reject_count",
            "drawdown_reject_count",
            "reduce_only_reject_count",
            "strategy_risk_budget_reject_count",
            "portfolio_risk_budget_reject_count",
            "other_risk_reject_count",
        ]
        cols = [c for c in cols if c in risk_by_strategy_df.columns]
        risk_by_strategy_view = _rename_table_columns(
            risk_by_strategy_df[cols],
            {
                "owner_strategy_id": "策略ID (Strategy ID)",
                "risk_reject_count": "风险拒单总数 (Risk Rejects)",
                "daily_loss_reject_count": "日损拒单数 (Daily Loss Rejects)",
                "drawdown_reject_count": "回撤拒单数 (Drawdown Rejects)",
                "reduce_only_reject_count": "仅平仓拒单数 (Reduce-Only Rejects)",
                "strategy_risk_budget_reject_count": (
                    "策略预算拒单数 (Strategy Budget Rejects)"
                ),
                "portfolio_risk_budget_reject_count": (
                    "组合预算拒单数 (Portfolio Budget Rejects)"
                ),
                "other_risk_reject_count": "其他拒单数 (Other Rejects)",
            },
        )
        risk_by_strategy_html = _format_table(
            risk_by_strategy_view,
            max_rows=20,
        )
    else:
        risk_by_strategy_html = "<div>暂无策略归属风控拒单聚合数据</div>"

    liquidation_audit_df = (
        result.liquidation_audit_df
        if hasattr(result, "liquidation_audit_df")
        else pd.DataFrame()
    )
    if not liquidation_audit_df.empty:
        liq_df = liquidation_audit_df.copy()
        cols = [
            "timestamp",
            "date",
            "daily_interest",
            "liquidated_count",
            "liquidated_symbols",
            "priority",
        ]
        cols = [c for c in cols if c in liq_df.columns]
        if "priority" in liq_df.columns:
            liq_df["priority"] = (
                liq_df["priority"]
                .astype(str)
                .replace({"short_first": "先平空头", "long_first": "先平多头"})
            )
        if "liquidated_symbols" in liq_df.columns:
            liq_df["liquidated_symbols"] = (
                liq_df["liquidated_symbols"].astype(str).str.replace(",", ", ")
            )
        liquidation_view = _rename_table_columns(
            liq_df[cols],
            {
                "timestamp": "时间戳 (Timestamp)",
                "date": "日期 (Date)",
                "daily_interest": "当日利息 (Daily Interest)",
                "liquidated_count": "强平标的数 (Liquidated Count)",
                "liquidated_symbols": "强平标的 (Liquidated Symbols)",
                "priority": "强平顺序 (Priority)",
            },
        )
        liquidation_audit_html = _format_table(
            liquidation_view,
            max_rows=20,
            compact_currency_columns={"当日利息 (Daily Interest)"},
            compact_currency=compact_currency,
        )
    else:
        liquidation_audit_html = "<div>暂无强平审计数据</div>"

    if overview_cards:
        analysis_overview_html = "".join(
            [
                (
                    '<div class="analysis-card">'
                    f'<div class="analysis-card-label">{label}</div>'
                    f'<div class="analysis-card-value">{value}</div>'
                    "</div>"
                )
                for label, value in overview_cards
            ]
        )
    else:
        analysis_overview_html = "<div>暂无归因与容量摘要数据</div>"

    return {
        "analysis_overview_html": analysis_overview_html,
        "exposure_summary_html": exposure_summary_html,
        "capacity_summary_html": capacity_summary_html,
        "attribution_summary_html": attribution_summary_html,
        "orders_by_strategy_html": orders_by_strategy_html,
        "executions_by_strategy_html": executions_by_strategy_html,
        "risk_by_strategy_html": risk_by_strategy_html,
        "liquidation_audit_html": liquidation_audit_html,
    }
