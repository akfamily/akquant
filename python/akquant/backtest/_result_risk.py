"""回测结果风控拒单分析 mixin.

从 ``result.py`` 拆出, 由 :class:`akquant.backtest.result.BacktestResult` 继承:
事件流统计与风控拒单的原因分类、Top-N、按策略/趋势聚合。
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, cast

import pandas as pd


class _ResultRiskMixin:
    """风控拒单统计与趋势分析."""

    if TYPE_CHECKING:

        @property
        def metrics_df(self) -> pd.DataFrame: ...

        @property
        def orders_df(self) -> pd.DataFrame: ...

    def get_event_stats(self) -> dict[str, Any]:
        """Return normalized event stream statistics from payload and run summary."""
        keys = {
            "processed_events",
            "dropped_event_count",
            "callback_error_count",
            "backpressure_policy",
            "stream_mode",
            "sampling_enabled",
            "sampling_rate",
            "reason",
        }
        stats: dict[str, Any] = {}
        direct_stats = getattr(self, "_event_stats", None)
        if isinstance(direct_stats, dict):
            stats.update(direct_stats)
        try:
            metrics_df = self.metrics_df
            if not metrics_df.empty:
                value_col = "value" if "value" in metrics_df.columns else None
                for key in keys:
                    if key not in metrics_df.index:
                        continue
                    raw_value: Any
                    if value_col is not None:
                        raw_value = metrics_df.at[key, value_col]
                    else:
                        row = metrics_df.loc[key]
                        if isinstance(row, pd.Series):
                            raw_value = row.iloc[0]
                        else:
                            raw_value = row
                    if pd.isna(raw_value):
                        continue
                    if hasattr(raw_value, "item"):
                        try:
                            stats[key] = raw_value.item()
                            continue
                        except Exception:
                            pass
                    stats[key] = raw_value
        except Exception:
            pass

        summary = getattr(self, "_engine_summary", None)
        if isinstance(summary, str) and summary:
            parsed: dict[str, Any] = {}
            for part in summary.split(","):
                token = part.strip()
                if "=" not in token:
                    continue
                raw_key, raw_value = token.split("=", 1)
                key = raw_key.strip()
                value_text = raw_value.strip()
                lowered = value_text.lower()
                if lowered in {"true", "false"}:
                    parsed[key] = lowered == "true"
                else:
                    try:
                        parsed[key] = int(value_text)
                    except ValueError:
                        try:
                            parsed[key] = float(value_text)
                        except ValueError:
                            parsed[key] = value_text
            matched = re.search(r"Processed\s+(\d+)\s+events", summary, re.IGNORECASE)
            if matched and "processed_events" not in parsed:
                parsed["processed_events"] = int(matched.group(1))
            for key in keys:
                if key in parsed and key not in stats:
                    stats[key] = parsed[key]
        return stats

    def _risk_reason_masks(self, rejected: pd.DataFrame) -> dict[str, pd.Series]:
        reason_lower = rejected["reject_reason"].fillna("").astype(str).str.lower()
        daily_loss_mask = reason_lower.str.contains(
            "daily loss", regex=False
        ) | reason_lower.str.contains("stop-loss threshold", regex=False)
        drawdown_mask = reason_lower.str.contains("drawdown", regex=False)
        reduce_only_mask = reason_lower.str.contains(
            "reduce_only mode", regex=False
        ) | reason_lower.str.contains("cooldown", regex=False)
        position_limit_mask = reason_lower.str.contains(
            "projected position", regex=False
        ) | reason_lower.str.contains("available position", regex=False)
        position_limit_mask = position_limit_mask | reason_lower.str.contains(
            "is restricted", regex=False
        )
        quantity_rule_mask = reason_lower.str.contains(
            "quantity rule", regex=False
        ) | reason_lower.str.contains("minimum quantity", regex=False)
        order_size_mask = (
            reason_lower.str.contains("order quantity", regex=False)
            | reason_lower.str.contains("lot size", regex=False)
        ) & ~quantity_rule_mask
        order_value_mask = reason_lower.str.contains("order value", regex=False)
        strategy_budget_mask = reason_lower.str.contains(
            "risk budget", regex=False
        ) & reason_lower.str.contains("strategy", regex=False)
        portfolio_budget_mask = reason_lower.str.contains(
            "portfolio risk budget", regex=False
        )
        known_mask = (
            daily_loss_mask
            | drawdown_mask
            | reduce_only_mask
            | position_limit_mask
            | order_size_mask
            | quantity_rule_mask
            | order_value_mask
            | strategy_budget_mask
            | portfolio_budget_mask
        )
        return {
            "daily_loss_reject_count": daily_loss_mask.astype(int),
            "drawdown_reject_count": drawdown_mask.astype(int),
            "reduce_only_reject_count": reduce_only_mask.astype(int),
            "position_limit_reject_count": position_limit_mask.astype(int),
            "order_size_limit_reject_count": order_size_mask.astype(int),
            "quantity_rule_reject_count": quantity_rule_mask.astype(int),
            "order_value_limit_reject_count": order_value_mask.astype(int),
            "strategy_risk_budget_reject_count": strategy_budget_mask.astype(int),
            "portfolio_risk_budget_reject_count": portfolio_budget_mask.astype(int),
            "other_risk_reject_count": (~known_mask).astype(int),
        }

    @staticmethod
    def _classify_reject_reason(reason: Any) -> str:
        """Map raw reject messages to stable report-friendly categories."""
        reason_text = str(reason).strip()
        if not reason_text:
            return "Empty Reject Reason"
        reason_lower = reason_text.lower()
        if "insufficient margin" in reason_lower:
            return "Insufficient Margin"
        if "daily loss" in reason_lower or "stop-loss threshold" in reason_lower:
            return "Daily Loss Limit"
        if "drawdown" in reason_lower:
            return "Drawdown Limit"
        if "reduce_only mode" in reason_lower or "cooldown" in reason_lower:
            return "Reduce-Only / Cooldown"
        if (
            "projected position" in reason_lower
            or "available position" in reason_lower
            or "is restricted" in reason_lower
        ):
            return "Position Limit"
        if "quantity rule" in reason_lower or "minimum quantity" in reason_lower:
            return "Quantity Rule"
        if "trade state" in reason_lower or "trading halted" in reason_lower:
            return "Trade State"
        if "order quantity" in reason_lower or "lot size" in reason_lower:
            return "Order Size Limit"
        if "order value" in reason_lower:
            return "Order Value Limit"
        if "portfolio risk budget" in reason_lower:
            return "Portfolio Risk Budget"
        if "risk budget" in reason_lower and "strategy" in reason_lower:
            return "Strategy Risk Budget"
        return "Other"

    def top_reject_reasons(self, top_n: int = 10) -> pd.DataFrame:
        """Get Top-N rejection reasons from orders."""
        columns = ["reject_reason", "count", "ratio"]
        if top_n <= 0:
            return pd.DataFrame(columns=columns)

        orders = self.orders_df.copy()
        if orders.empty:
            return pd.DataFrame(columns=columns)

        if "reject_reason" not in orders.columns:
            orders["reject_reason"] = ""
        if "status" not in orders.columns:
            orders["status"] = ""
        reject_reason = orders["reject_reason"].fillna("").astype(str)
        status = orders["status"].fillna("").astype(str)
        rejected_mask = (reject_reason.str.len() > 0) | status.str.contains(
            "Rejected", case=False, regex=False
        )
        rejected = orders.loc[rejected_mask].copy()
        if rejected.empty:
            return pd.DataFrame(columns=columns)

        cleaned_reason = (
            rejected["reject_reason"]
            .fillna("")
            .astype(str)
            .str.strip()
            .replace("", "(empty reject reason)")
        )
        all_counts = cleaned_reason.value_counts()
        counts = all_counts.head(top_n)
        total = int(all_counts.sum())
        if total <= 0:
            return pd.DataFrame(columns=columns)

        frame = pd.DataFrame(
            {
                "reject_reason": counts.index.astype(str),
                "count": counts.values.astype(int),
            }
        )
        frame["ratio"] = frame["count"] / float(total)
        return cast(pd.DataFrame, frame.reset_index(drop=True))

    def top_reject_reason_types(self, top_n: int = 10) -> pd.DataFrame:
        """Get Top-N rejection categories with a sample raw message."""
        columns = ["reject_reason_type", "sample_reject_reason", "count", "ratio"]
        if top_n <= 0:
            return pd.DataFrame(columns=columns)

        orders = self.orders_df.copy()
        if orders.empty:
            return pd.DataFrame(columns=columns)

        if "reject_reason" not in orders.columns:
            orders["reject_reason"] = ""
        if "status" not in orders.columns:
            orders["status"] = ""
        reject_reason = orders["reject_reason"].fillna("").astype(str)
        status = orders["status"].fillna("").astype(str)
        rejected_mask = (reject_reason.str.len() > 0) | status.str.contains(
            "Rejected", case=False, regex=False
        )
        rejected = orders.loc[rejected_mask].copy()
        if rejected.empty:
            return pd.DataFrame(columns=columns)

        cleaned_reason = (
            rejected["reject_reason"]
            .fillna("")
            .astype(str)
            .str.strip()
            .replace("", "(empty reject reason)")
        )
        classified = cleaned_reason.map(self._classify_reject_reason)
        total = int(len(classified))
        if total <= 0:
            return pd.DataFrame(columns=columns)

        frame = pd.DataFrame(
            {
                "reject_reason_type": classified.astype(str),
                "sample_reject_reason": cleaned_reason.astype(str),
            }
        )
        grouped = (
            frame.groupby("reject_reason_type", sort=False)
            .agg(
                count=("reject_reason_type", "size"),
                sample_reject_reason=(
                    "sample_reject_reason",
                    lambda series: cast(str, series.value_counts().index[0]),
                ),
            )
            .reset_index()
        )
        grouped = grouped.sort_values(
            ["count", "reject_reason_type"], ascending=[False, True]
        ).head(top_n)
        grouped["ratio"] = grouped["count"] / float(total)
        return cast(pd.DataFrame, grouped[columns].reset_index(drop=True))

    def risk_rejections_by_strategy(self) -> pd.DataFrame:
        """Get strategy-level risk rejection breakdown table."""
        orders = self.orders_df.copy()
        columns = [
            "owner_strategy_id",
            "risk_reject_count",
            "daily_loss_reject_count",
            "drawdown_reject_count",
            "reduce_only_reject_count",
            "position_limit_reject_count",
            "order_size_limit_reject_count",
            "order_value_limit_reject_count",
            "strategy_risk_budget_reject_count",
            "portfolio_risk_budget_reject_count",
            "other_risk_reject_count",
        ]
        if orders.empty:
            return pd.DataFrame(columns=columns)

        if "owner_strategy_id" not in orders.columns:
            orders["owner_strategy_id"] = "_default"
        orders["owner_strategy_id"] = (
            orders["owner_strategy_id"].fillna("_default").astype(str)
        )
        if "reject_reason" not in orders.columns:
            orders["reject_reason"] = ""
        if "status" not in orders.columns:
            orders["status"] = ""
        reject_reason = orders["reject_reason"].fillna("").astype(str)
        status = orders["status"].fillna("").astype(str)
        rejected_mask = (reject_reason.str.len() > 0) | status.str.contains(
            "Rejected", case=False, regex=False
        )
        rejected = orders.loc[rejected_mask].copy()
        if rejected.empty:
            return pd.DataFrame(columns=columns)
        masks = self._risk_reason_masks(rejected)

        frame = pd.DataFrame(
            {
                "owner_strategy_id": rejected["owner_strategy_id"],
                "risk_reject_count": 1,
                "daily_loss_reject_count": masks["daily_loss_reject_count"],
                "drawdown_reject_count": masks["drawdown_reject_count"],
                "reduce_only_reject_count": masks["reduce_only_reject_count"],
                "position_limit_reject_count": masks["position_limit_reject_count"],
                "order_size_limit_reject_count": masks["order_size_limit_reject_count"],
                "order_value_limit_reject_count": masks[
                    "order_value_limit_reject_count"
                ],
                "strategy_risk_budget_reject_count": masks[
                    "strategy_risk_budget_reject_count"
                ],
                "portfolio_risk_budget_reject_count": masks[
                    "portfolio_risk_budget_reject_count"
                ],
                "other_risk_reject_count": masks["other_risk_reject_count"],
            }
        )
        grouped = frame.groupby("owner_strategy_id", as_index=False).sum()
        grouped = grouped.sort_values("owner_strategy_id").reset_index(drop=True)
        return cast(pd.DataFrame, grouped[columns])

    def risk_rejections_trend(self, freq: str = "D") -> pd.DataFrame:
        """Get time-series trend of risk rejections."""
        orders = self.orders_df.copy()
        columns = [
            "date",
            "risk_reject_count",
            "daily_loss_reject_count",
            "drawdown_reject_count",
            "reduce_only_reject_count",
            "position_limit_reject_count",
            "order_size_limit_reject_count",
            "order_value_limit_reject_count",
            "strategy_risk_budget_reject_count",
            "portfolio_risk_budget_reject_count",
            "other_risk_reject_count",
        ]
        if orders.empty:
            return pd.DataFrame(columns=columns)

        ts_col = "updated_at" if "updated_at" in orders.columns else "created_at"
        if ts_col not in orders.columns:
            return pd.DataFrame(columns=columns)
        if "reject_reason" not in orders.columns:
            orders["reject_reason"] = ""
        if "status" not in orders.columns:
            orders["status"] = ""
        reject_reason = orders["reject_reason"].fillna("").astype(str)
        status = orders["status"].fillna("").astype(str)
        rejected_mask = (reject_reason.str.len() > 0) | status.str.contains(
            "Rejected", case=False, regex=False
        )
        rejected = orders.loc[rejected_mask].copy()
        if rejected.empty:
            return pd.DataFrame(columns=columns)

        ts = pd.to_datetime(rejected[ts_col], errors="coerce")
        rejected = rejected.loc[ts.notna()].copy()
        if rejected.empty:
            return pd.DataFrame(columns=columns)
        rejected["date"] = cast(pd.Series, ts.loc[ts.notna()]).dt.floor(freq)

        masks = self._risk_reason_masks(rejected)
        frame = pd.DataFrame(
            {
                "date": rejected["date"],
                "risk_reject_count": 1,
                "daily_loss_reject_count": masks["daily_loss_reject_count"],
                "drawdown_reject_count": masks["drawdown_reject_count"],
                "reduce_only_reject_count": masks["reduce_only_reject_count"],
                "position_limit_reject_count": masks["position_limit_reject_count"],
                "order_size_limit_reject_count": masks["order_size_limit_reject_count"],
                "order_value_limit_reject_count": masks[
                    "order_value_limit_reject_count"
                ],
                "strategy_risk_budget_reject_count": masks[
                    "strategy_risk_budget_reject_count"
                ],
                "portfolio_risk_budget_reject_count": masks[
                    "portfolio_risk_budget_reject_count"
                ],
                "other_risk_reject_count": masks["other_risk_reject_count"],
            }
        )
        grouped = frame.groupby("date", as_index=False).sum()
        grouped = grouped.sort_values("date").reset_index(drop=True)
        return cast(pd.DataFrame, grouped[columns])

    def risk_rejections_trend_by_strategy(self, freq: str = "D") -> pd.DataFrame:
        """Get time-series trend of risk rejections by strategy."""
        orders = self.orders_df.copy()
        columns = [
            "date",
            "owner_strategy_id",
            "risk_reject_count",
            "daily_loss_reject_count",
            "drawdown_reject_count",
            "reduce_only_reject_count",
            "position_limit_reject_count",
            "order_size_limit_reject_count",
            "order_value_limit_reject_count",
            "strategy_risk_budget_reject_count",
            "portfolio_risk_budget_reject_count",
            "other_risk_reject_count",
        ]
        if orders.empty:
            return pd.DataFrame(columns=columns)

        ts_col = "updated_at" if "updated_at" in orders.columns else "created_at"
        if ts_col not in orders.columns:
            return pd.DataFrame(columns=columns)
        if "owner_strategy_id" not in orders.columns:
            orders["owner_strategy_id"] = "_default"
        orders["owner_strategy_id"] = (
            orders["owner_strategy_id"].fillna("_default").astype(str)
        )
        if "reject_reason" not in orders.columns:
            orders["reject_reason"] = ""
        if "status" not in orders.columns:
            orders["status"] = ""
        reject_reason = orders["reject_reason"].fillna("").astype(str)
        status = orders["status"].fillna("").astype(str)
        rejected_mask = (reject_reason.str.len() > 0) | status.str.contains(
            "Rejected", case=False, regex=False
        )
        rejected = orders.loc[rejected_mask].copy()
        if rejected.empty:
            return pd.DataFrame(columns=columns)

        ts = pd.to_datetime(rejected[ts_col], errors="coerce")
        rejected = rejected.loc[ts.notna()].copy()
        if rejected.empty:
            return pd.DataFrame(columns=columns)
        rejected["date"] = cast(pd.Series, ts.loc[ts.notna()]).dt.floor(freq)

        masks = self._risk_reason_masks(rejected)
        frame = pd.DataFrame(
            {
                "date": rejected["date"],
                "owner_strategy_id": rejected["owner_strategy_id"],
                "risk_reject_count": 1,
                "daily_loss_reject_count": masks["daily_loss_reject_count"],
                "drawdown_reject_count": masks["drawdown_reject_count"],
                "reduce_only_reject_count": masks["reduce_only_reject_count"],
                "position_limit_reject_count": masks["position_limit_reject_count"],
                "order_size_limit_reject_count": masks["order_size_limit_reject_count"],
                "order_value_limit_reject_count": masks[
                    "order_value_limit_reject_count"
                ],
                "strategy_risk_budget_reject_count": masks[
                    "strategy_risk_budget_reject_count"
                ],
                "portfolio_risk_budget_reject_count": masks[
                    "portfolio_risk_budget_reject_count"
                ],
                "other_risk_reject_count": masks["other_risk_reject_count"],
            }
        )
        grouped = frame.groupby(["date", "owner_strategy_id"], as_index=False).sum()
        grouped = grouped.sort_values(["date", "owner_strategy_id"]).reset_index(
            drop=True
        )
        return cast(pd.DataFrame, grouped[columns])
