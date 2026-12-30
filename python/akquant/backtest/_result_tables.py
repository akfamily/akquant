"""回测结果明细表 mixin.

从 ``result.py`` 拆出, 由 :class:`akquant.backtest.result.BacktestResult` 继承:
``metrics_df`` / ``orders_df`` / ``trades_df`` / ``executions_df`` 等把底层
Rust 结果按需整理成 DataFrame 的只读视图。
"""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING, Any, List, Optional, cast

import pandas as pd

from ..akquant import Trade

_POSITION_EFFECT_TEXT = {
    "auto": "auto",
    "open": "open",
    "close": "close",
    "closetoday": "close_today",
    "closeyesterday": "close_yesterday",
}


def _position_effect_text(value: Any) -> Optional[str]:
    """把 ``PositionEffect`` 枚举归一成规范词表，与 Rust 快路径口径一致.

    必须与 ``PositionEffect::as_canonical_str`` 输出同一套词表（``close_today``
    而非 ``closetoday``）：``position_effect`` 是可回传值，用户按 API 入参词表
    筛 DataFrame，两边不一致会静默匹配不到。
    """
    if value is None:
        return None
    name = str(value).rsplit(".", 1)[-1].lower()
    return _POSITION_EFFECT_TEXT.get(name, name)


class _ResultTablesMixin:
    """把底层结果整理成 DataFrame 的明细表属性与方法."""

    if TYPE_CHECKING:
        _raw: Any
        _timezone: str

        @property
        def equity_curve(self) -> pd.Series: ...

        @property
        def positions_df(self) -> pd.DataFrame: ...

    @property
    def metrics_df(self) -> pd.DataFrame:
        """
        Get performance metrics as a Pandas DataFrame.

        Returns a DataFrame indexed by metric name with a single 'value' column,
        matching PyBroker's format.
        """
        df: pd.DataFrame = cast(pd.DataFrame, self._raw.metrics_df).copy()

        # Convert time fields to the configured timezone
        time_fields = ["start_time", "end_time"]
        for field in time_fields:
            if field in df.index:
                val = df.at[field, "value"]
                if val is not None:
                    try:
                        # Convert to pandas Timestamp for easy tz handling
                        ts = pd.Timestamp(cast(Any, val))
                        if ts.tz is not None:
                            df.at[field, "value"] = ts.tz_convert(self._timezone)
                    except Exception:
                        pass

        # Expose explicit user-facing trade state metrics.
        try:
            closed_trade_count = float(len(self.trades_df))
            df.loc["closed_trade_count", "value"] = closed_trade_count
        except Exception:
            pass

        try:
            execution_count = float(len(self.executions_df))
            df.loc["execution_count", "value"] = execution_count
        except Exception:
            pass

        # `open_position_count` is intentionally left to the Rust layer, which
        # counts the final portfolio snapshot. Do not recompute it from
        # `positions_df`: that frame only carries rows for symbols actually held,
        # so its latest date lags the backtest end once everything is closed out,
        # and the last held snapshot gets misreported as the ending position.

        # Calculate additional margin/leverage metrics using snapshots
        try:
            pos_df = self.positions_df
            if (
                not pos_df.empty
                and "margin" in pos_df.columns
                and "equity" in pos_df.columns
            ):
                # Group by date to get account-level snapshot
                # Sum margin (used margin) and market_value
                # Equity should be the same for all symbols on the same date
                # (it's account level)
                # But to be safe, take the first one or mean (should be identical)
                daily_agg = pos_df.groupby("date").agg(
                    {
                        "margin": "sum",
                        "market_value": lambda x: x.abs().sum(),  # type: ignore # Gross
                        "equity": "first",
                    }
                )

                # Calculate Max Leverage
                # Leverage = Gross Market Value / Equity
                daily_agg["leverage"] = daily_agg["market_value"] / daily_agg["equity"]
                max_leverage = daily_agg["leverage"].max()

                # Calculate Min Margin Level (Safety)
                # Margin Level = Equity / Used Margin
                # Avoid division by zero
                daily_agg["margin_level"] = daily_agg.apply(
                    lambda row: (
                        row["equity"] / row["margin"]
                        if row["margin"] > 0
                        else float("inf")
                    ),
                    axis=1,
                )
                # Filter out inf (no margin used)
                valid_levels = daily_agg[daily_agg["margin_level"] != float("inf")][
                    "margin_level"
                ]
                min_margin_level = (
                    valid_levels.min() if not valid_levels.empty else float("inf")
                )

                df.loc["max_leverage", "value"] = max_leverage
                df.loc["min_margin_level", "value"] = (
                    min_margin_level if min_margin_level != float("inf") else 0.0
                )
        except Exception:
            # Fallback or ignore if calculation fails
            pass

        return cast(pd.DataFrame, df)

    @cached_property
    def orders_df(self) -> pd.DataFrame:
        """
        Get orders history as a Pandas DataFrame.

        Columns:
            - id (str): Order ID.
            - symbol (str): Trading symbol.
            - side (str): 'buy' or 'sell'.
            - order_type (str): 'market', 'limit', 'stop'.
            - quantity (float): Order quantity.
            - filled_quantity (float): Executed quantity.
            - limit_price (float): Price for limit orders.
            - stop_price (float): Trigger price for stop orders.
            - avg_price (float): Average execution price.
            - commission (float): Commission paid.
            - status (str): 'filled', 'cancelled', 'rejected', etc.
            - time_in_force (str): 'gtc', 'day', 'ioc', etc.
            - created_at (datetime): Creation time.
            - position_effect (str): 开平语义，'auto' / 'open' / 'close' /
              'close_today' / 'close_yesterday'，与下单入参同一词表。
              ``buy()`` / ``sell()`` 的 auto 拆腿结果在此可见。
            - reduce_only (bool): 是否只减仓（为真时不产生开仓腿）。
            - created_at_iso (str): 创建时间的 UTC ISO 8601 串。
            - updated_at_iso (str): 更新时间的 UTC ISO 8601 串。
        """
        if not hasattr(self._raw, "orders_df"):
            return pd.DataFrame()

        df = cast(pd.DataFrame, self._raw.orders_df.copy())

        if df.empty:
            return df

        if "created_at" in df.columns:
            # Rust returns int64 timestamp (ns since epoch)
            if pd.api.types.is_numeric_dtype(df["created_at"]):
                df["created_at"] = pd.to_datetime(
                    df["created_at"], unit="ns", utc=True
                ).dt.tz_convert(self._timezone)
            elif hasattr(df["created_at"], "dt"):
                if df["created_at"].dt.tz is None:
                    df["created_at"] = (
                        df["created_at"]
                        .dt.tz_localize("UTC")
                        .dt.tz_convert(self._timezone)
                    )
                else:
                    df["created_at"] = df["created_at"].dt.tz_convert(self._timezone)

        if "updated_at" in df.columns:
            # Rust returns int64 timestamp (ns since epoch)
            if pd.api.types.is_numeric_dtype(df["updated_at"]):
                df["updated_at"] = pd.to_datetime(
                    df["updated_at"], unit="ns", utc=True
                ).dt.tz_convert(self._timezone)
            elif hasattr(df["updated_at"], "dt"):
                if df["updated_at"].dt.tz is None:
                    df["updated_at"] = (
                        df["updated_at"]
                        .dt.tz_localize("UTC")
                        .dt.tz_convert(self._timezone)
                    )
                else:
                    df["updated_at"] = df["updated_at"].dt.tz_convert(self._timezone)

        # Calculate derivative columns
        if "filled_quantity" in df.columns and "avg_price" in df.columns:
            # Calculate filled value (成交金额)
            df["filled_value"] = df["filled_quantity"] * df["avg_price"].fillna(0.0)

        if "created_at" in df.columns and "updated_at" in df.columns:
            # Calculate duration (存续时长)
            df["duration"] = df["updated_at"] - df["created_at"]

        if "owner_strategy_id" not in df.columns:
            owner_strategy_id = getattr(self, "_owner_strategy_id", None)
            if owner_strategy_id is not None:
                df["owner_strategy_id"] = owner_strategy_id

        # Sort by creation time for better readability
        if "created_at" in df.columns:
            df = df.sort_values(by="created_at")
            df = df.reset_index(drop=True)

        return df

    @cached_property
    def trades_df(self) -> pd.DataFrame:
        """
        Get closed trades as a Pandas DataFrame.

        Columns:
            - symbol (str): Trading symbol.
            - entry_time (datetime): Time of entry.
            - exit_time (datetime): Time of exit.
            - entry_price (float): Average entry price.
            - exit_price (float): Average exit price.
            - quantity (float): Traded quantity.
            - side (str): 'long' or 'short'.
            - pnl (float): Gross PnL.
            - net_pnl (float): Net PnL (after commission).
            - return_pct (float): Trade return (decimal).
            - commission (float): Commission paid.
            - duration_bars (int): Number of bars held.
            - duration (timedelta): Duration of trade.
            - mae (float): Maximum Adverse Excursion (%).
            - mfe (float): Maximum Favorable Excursion (%).
            - entry_tag (str): Tag of the entry order.
            - exit_tag (str): Tag of the exit order.
            - entry_portfolio_value (float): Portfolio value at entry.
            - max_drawdown_pct (float): Max drawdown % during trade.
        """
        if not self._raw.trades:
            return pd.DataFrame()

        df = pd.DataFrame()

        # 1. Try IPC (Zero-Copy-ish via Arrow)
        if hasattr(self._raw, "get_trades_ipc"):
            try:
                import importlib
                import io

                pa = importlib.import_module("pyarrow")

                ipc_bytes = self._raw.get_trades_ipc()
                if ipc_bytes and len(ipc_bytes) > 0:
                    reader = pa.ipc.open_stream(io.BytesIO(ipc_bytes))
                    df = reader.read_pandas()
            except (ImportError, Exception):
                # Fallback to other methods if pyarrow missing or IPC fails
                pass

        # 2. Try Dict (Fast)
        if df.empty and hasattr(self._raw, "get_trades_dict"):
            try:
                data_dict = self._raw.get_trades_dict()
                if data_dict:
                    df = pd.DataFrame(data_dict)
            except Exception:
                pass

        # 3. Fallback to List of Objects (Slow)
        if df.empty:
            data_list = []
            for t in self._raw.trades:
                data_list.append(
                    {
                        "symbol": t.symbol,
                        "entry_time": t.entry_time,
                        "exit_time": t.exit_time,
                        "entry_price": t.entry_price,
                        "exit_price": t.exit_price,
                        "quantity": t.quantity,
                        "side": t.side,
                        "pnl": t.pnl,
                        "net_pnl": t.net_pnl,
                        "return_pct": t.return_pct,
                        "commission": t.commission,
                        "duration_bars": t.duration_bars,
                        "duration": t.duration,
                        "mae": t.mae,
                        "mfe": t.mfe,
                        "entry_tag": t.entry_tag,
                        "exit_tag": t.exit_tag,
                        "entry_portfolio_value": getattr(
                            t, "entry_portfolio_value", 0.0
                        ),
                        "max_drawdown_pct": getattr(t, "max_drawdown_pct", 0.0),
                    }
                )
            df = pd.DataFrame(data_list)

        if df.empty:
            return df

        # Convert timestamps
        # Check columns exist. IPC schema may vary across versions;
        # here we control the schema.
        if "entry_time" in df.columns:
            df["entry_time"] = pd.to_datetime(
                df["entry_time"], unit="ns", utc=True
            ).dt.tz_convert(self._timezone)

        if "exit_time" in df.columns:
            df["exit_time"] = pd.to_datetime(
                df["exit_time"], unit="ns", utc=True
            ).dt.tz_convert(self._timezone)

        # Convert duration to Timedelta
        if "duration" in df.columns:
            df["duration"] = pd.to_timedelta(df["duration"], unit="ns")

        return df

    @cached_property
    def executions_df(self) -> pd.DataFrame:
        """Get execution reports (fills) as a Pandas DataFrame.

        Columns:
            - id / order_id / symbol: 成交号、来源订单号、标的。
            - side (str): 'buy' 或 'sell'。
            - quantity / price / commission (float): 成交量、成交价、手续费。
            - timestamp (datetime): 成交时间（已按结果时区本地化）。
            - timestamp_iso (str): 同一时刻的 UTC ISO 8601 串，便于跨系统对账。
            - bar_index (int): 成交所在 Bar 序号。
            - owner_strategy_id (str): 归属策略。
            - position_effect (str): 开平语义，'auto' / 'open' / 'close' /
              'close_today' / 'close_yesterday'，与下单入参同一词表。反手时
              ``close`` 腿与 ``open`` 腿在此区分（issue #361）。
            - raw_price (float): 滑点前的撮合基准价（也在涨跌停与 bar 高低价钳制
              之前），``price - raw_price`` 即这笔成交的滑点；实盘回报、交割与到期
              等没有这个概念的成交为 NaN。
        """
        executions = cast(List[Trade], getattr(self._raw, "executions", []))
        if not executions:
            return pd.DataFrame()

        df = pd.DataFrame()
        if hasattr(self._raw, "get_executions_ipc"):
            try:
                import importlib
                import io

                pa = importlib.import_module("pyarrow")
                ipc_bytes = self._raw.get_executions_ipc()
                if ipc_bytes and len(ipc_bytes) > 0:
                    reader = pa.ipc.open_stream(io.BytesIO(ipc_bytes))
                    df = reader.read_pandas()
            except (ImportError, Exception):
                pass

        if df.empty and hasattr(self._raw, "get_executions_dict"):
            try:
                data_dict = self._raw.get_executions_dict()
                if data_dict:
                    df = pd.DataFrame(data_dict)
            except Exception:
                pass

        if df.empty:
            rows: list[dict[str, Any]] = []
            fallback_owner_strategy_id = getattr(self, "_owner_strategy_id", None)
            for t in executions:
                rows.append(
                    {
                        "id": t.id,
                        "order_id": t.order_id,
                        "symbol": t.symbol,
                        # 削掉 `OrderSide.` 前缀：Rust 快路径导出的是 `sell`，
                        # 此处不削会得到 `orderside.sell`，同一列的值随走哪条
                        # 路而变。
                        "side": str(t.side).rsplit(".", 1)[-1].lower(),
                        "quantity": float(t.quantity),
                        "price": float(t.price),
                        "commission": float(t.commission),
                        "timestamp": t.timestamp,
                        "timestamp_iso": getattr(t, "timestamp_iso", None),
                        "bar_index": t.bar_index,
                        "owner_strategy_id": getattr(
                            t, "owner_strategy_id", fallback_owner_strategy_id
                        ),
                        # 开平语义（#361）：auto 拆腿的结果只有这一列看得见
                        "position_effect": _position_effect_text(
                            getattr(t, "position_effect", None)
                        ),
                        "raw_price": getattr(t, "raw_price", None),
                    }
                )
            df = pd.DataFrame(rows)

        if "raw_price" in df.columns:
            # 三条导出路径统一成 float 列, 没有基准价的成交为 NaN
            df["raw_price"] = pd.to_numeric(df["raw_price"], errors="coerce")
        if "timestamp" in df.columns and pd.api.types.is_numeric_dtype(df["timestamp"]):
            df["timestamp"] = pd.to_datetime(
                df["timestamp"], unit="ns", utc=True
            ).dt.tz_convert(self._timezone)
        return df

    @cached_property
    def liquidation_audit_df(self) -> pd.DataFrame:
        """Get margin forced-liquidation audit records as a Pandas DataFrame."""
        if not hasattr(self._raw, "get_liquidation_audits_dict"):
            return pd.DataFrame()

        try:
            data = self._raw.get_liquidation_audits_dict()
            if not data:
                return pd.DataFrame()
            df = pd.DataFrame(data)
        except Exception:
            return pd.DataFrame()

        if df.empty:
            return df
        if "timestamp" in df.columns and pd.api.types.is_numeric_dtype(df["timestamp"]):
            df["timestamp"] = pd.to_datetime(
                df["timestamp"], unit="ns", utc=True
            ).dt.tz_convert(self._timezone)
        if "date" in df.columns and not pd.api.types.is_datetime64_any_dtype(
            df["date"]
        ):
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        if "timestamp" in df.columns:
            df = df.sort_values("timestamp").reset_index(drop=True)
        return cast(pd.DataFrame, df)

    def exposure_df(self, freq: Optional[str] = "D") -> pd.DataFrame:
        """Get portfolio exposure decomposition time series."""
        positions = self.positions_df.copy()
        columns = [
            "date",
            "equity",
            "long_exposure",
            "short_exposure",
            "net_exposure",
            "gross_exposure",
            "net_exposure_pct",
            "gross_exposure_pct",
            "leverage",
        ]
        if positions.empty or "date" not in positions.columns:
            return pd.DataFrame(columns=columns)

        numeric_cols = ["long_shares", "short_shares", "close", "equity"]
        for col in numeric_cols:
            if col not in positions.columns:
                positions[col] = 0.0
            positions[col] = pd.to_numeric(positions[col], errors="coerce").fillna(0.0)

        long_shares = positions["long_shares"].clip(lower=0.0)
        short_shares = positions["short_shares"].clip(lower=0.0)
        closes = positions["close"]
        positions["long_exposure"] = long_shares * closes
        positions["short_exposure"] = short_shares * closes

        exposure = positions.groupby("date", as_index=True).agg(
            {
                "long_exposure": "sum",
                "short_exposure": "sum",
                "equity": "first",
            }
        )
        exposure["net_exposure"] = (
            exposure["long_exposure"] - exposure["short_exposure"]
        )
        exposure["gross_exposure"] = (
            exposure["long_exposure"] + exposure["short_exposure"]
        )

        safe_equity = exposure["equity"].replace(0.0, pd.NA)
        exposure["net_exposure_pct"] = (exposure["net_exposure"] / safe_equity).fillna(
            0.0
        )
        exposure["gross_exposure_pct"] = (
            exposure["gross_exposure"] / safe_equity
        ).fillna(0.0)
        exposure["leverage"] = (exposure["gross_exposure"] / safe_equity).fillna(0.0)

        if freq:
            exposure = exposure.resample(freq).last().dropna(how="all")

        exposure = exposure.reset_index()
        return cast(pd.DataFrame, exposure[columns])

    def attribution_df(
        self, by: str = "symbol", use_net: bool = True, top_n: Optional[int] = None
    ) -> pd.DataFrame:
        """Get grouped contribution analysis by symbol or tag."""
        trades = self.trades_df.copy()
        columns = [
            "group",
            "trade_count",
            "total_pnl",
            "avg_return_pct",
            "total_commission",
            "contribution_pct",
            "abs_contribution_pct",
        ]
        if trades.empty:
            return pd.DataFrame(columns=columns)

        value_col = "net_pnl" if use_net and "net_pnl" in trades.columns else "pnl"
        if value_col not in trades.columns:
            return pd.DataFrame(columns=columns)

        by_key = by.lower().strip()
        if by_key == "symbol":
            group_values = trades["symbol"].astype(str)
        elif by_key == "entry_tag":
            entry_fallback = pd.Series(index=trades.index, dtype=object)
            group_values = trades.get("entry_tag", entry_fallback).fillna("")
        elif by_key == "exit_tag":
            exit_fallback = pd.Series(index=trades.index, dtype=object)
            group_values = trades.get("exit_tag", exit_fallback).fillna("")
        elif by_key == "tag":
            entry_fallback = pd.Series(index=trades.index, dtype=object)
            exit_fallback = pd.Series(index=trades.index, dtype=object)
            entry_tags = trades.get("entry_tag", entry_fallback).fillna("")
            exit_tags = trades.get("exit_tag", exit_fallback).fillna("")
            group_values = entry_tags.where(entry_tags.astype(str) != "", exit_tags)
        else:
            raise ValueError("`by` must be one of: symbol, entry_tag, exit_tag, tag")

        trades = trades.copy()
        trades["group"] = group_values.astype(str).replace("", "_untagged")
        if "return_pct" not in trades.columns:
            trades["return_pct"] = 0.0
        if "commission" not in trades.columns:
            trades["commission"] = 0.0

        grouped = trades.groupby("group", as_index=False).agg(
            trade_count=(value_col, "count"),
            total_pnl=(value_col, "sum"),
            avg_return_pct=("return_pct", "mean"),
            total_commission=("commission", "sum"),
        )

        total_pnl = float(pd.to_numeric(grouped["total_pnl"], errors="coerce").sum())
        if total_pnl == 0.0:
            grouped["contribution_pct"] = 0.0
        else:
            grouped["contribution_pct"] = grouped["total_pnl"] / total_pnl
        grouped["abs_contribution_pct"] = grouped["contribution_pct"].abs()
        grouped = grouped.sort_values("total_pnl", ascending=False)
        grouped = grouped.reset_index(drop=True)

        if top_n is not None and top_n > 0:
            grouped = grouped.head(top_n).reset_index(drop=True)

        return cast(pd.DataFrame, grouped[columns])

    def capacity_df(self, freq: str = "D") -> pd.DataFrame:
        """Get execution capacity proxy metrics from orders and equity."""
        orders = self.orders_df.copy()
        columns = [
            "date",
            "order_count",
            "filled_order_count",
            "ordered_quantity",
            "filled_quantity",
            "ordered_value",
            "filled_value",
            "fill_rate_qty",
            "fill_rate_value",
            "equity",
            "turnover",
        ]
        if orders.empty:
            return pd.DataFrame(columns=columns)

        ts_col = "updated_at" if "updated_at" in orders.columns else "created_at"
        if ts_col not in orders.columns:
            return pd.DataFrame(columns=columns)

        numeric_cols = [
            "quantity",
            "filled_quantity",
            "filled_value",
            "avg_price",
            "limit_price",
        ]
        for col in numeric_cols:
            if col not in orders.columns:
                orders[col] = 0.0
            orders[col] = pd.to_numeric(orders[col], errors="coerce").fillna(0.0)

        price_proxy = orders["limit_price"].where(
            orders["limit_price"] > 0.0, orders["avg_price"]
        )
        orders["ordered_value"] = orders["quantity"] * price_proxy.fillna(0.0)
        orders["is_filled"] = (orders["filled_quantity"] > 0.0).astype(int)

        frame = pd.DataFrame(
            {
                "date": pd.to_datetime(orders[ts_col]),
                "order_count": 1,
                "filled_order_count": orders["is_filled"],
                "ordered_quantity": orders["quantity"],
                "filled_quantity": orders["filled_quantity"],
                "ordered_value": orders["ordered_value"],
                "filled_value": orders["filled_value"],
            }
        ).set_index("date")

        grouped = frame.resample(freq).sum()

        equity = self.equity_curve
        if not equity.empty:
            equity_resampled = equity.resample(freq).last().ffill()
            grouped["equity"] = equity_resampled.reindex(grouped.index).ffill()
        else:
            grouped["equity"] = 0.0

        safe_qty = grouped["ordered_quantity"].replace(0.0, pd.NA)
        safe_value = grouped["ordered_value"].replace(0.0, pd.NA)
        safe_equity = grouped["equity"].replace(0.0, pd.NA)
        grouped["fill_rate_qty"] = (grouped["filled_quantity"] / safe_qty).fillna(0.0)
        grouped["fill_rate_value"] = (grouped["filled_value"] / safe_value).fillna(0.0)
        grouped["turnover"] = (grouped["filled_value"] / safe_equity).fillna(0.0)

        grouped = grouped.reset_index()
        return cast(pd.DataFrame, grouped[columns])

    def orders_by_strategy(self) -> pd.DataFrame:
        """Get strategy-level order aggregation table."""
        orders = self.orders_df.copy()
        columns = [
            "owner_strategy_id",
            "order_count",
            "filled_order_count",
            "ordered_quantity",
            "filled_quantity",
            "ordered_value",
            "filled_value",
            "fill_rate_qty",
            "fill_rate_value",
        ]
        if orders.empty:
            return pd.DataFrame(columns=columns)

        if "owner_strategy_id" not in orders.columns:
            orders["owner_strategy_id"] = "_default"
        orders["owner_strategy_id"] = (
            orders["owner_strategy_id"].fillna("_default").astype(str)
        )

        for col in [
            "quantity",
            "filled_quantity",
            "avg_price",
            "limit_price",
            "filled_value",
        ]:
            if col not in orders.columns:
                orders[col] = 0.0
        quantity = pd.to_numeric(orders["quantity"], errors="coerce").fillna(0.0)
        filled_quantity = pd.to_numeric(
            orders["filled_quantity"], errors="coerce"
        ).fillna(0.0)
        avg_price = pd.to_numeric(orders["avg_price"], errors="coerce").fillna(0.0)
        limit_price = pd.to_numeric(orders["limit_price"], errors="coerce").fillna(0.0)
        filled_value = pd.to_numeric(orders["filled_value"], errors="coerce").fillna(
            0.0
        )
        ordered_price = limit_price.where(limit_price > 0.0, avg_price)
        ordered_value = quantity * ordered_price.fillna(0.0)
        is_filled = (filled_quantity > 0.0).astype(int)

        frame = pd.DataFrame(
            {
                "owner_strategy_id": orders["owner_strategy_id"],
                "order_count": 1,
                "filled_order_count": is_filled,
                "ordered_quantity": quantity,
                "filled_quantity": filled_quantity,
                "ordered_value": ordered_value,
                "filled_value": filled_value,
            }
        )
        grouped = frame.groupby("owner_strategy_id", as_index=False).sum()
        safe_ordered_qty = grouped["ordered_quantity"].replace(0.0, pd.NA)
        safe_ordered_value = grouped["ordered_value"].replace(0.0, pd.NA)
        grouped["fill_rate_qty"] = (
            grouped["filled_quantity"] / safe_ordered_qty
        ).fillna(0.0)
        grouped["fill_rate_value"] = (
            grouped["filled_value"] / safe_ordered_value
        ).fillna(0.0)
        grouped = grouped.sort_values("owner_strategy_id").reset_index(drop=True)
        return cast(pd.DataFrame, grouped[columns])

    def executions_by_strategy(self) -> pd.DataFrame:
        """Get strategy-level execution aggregation table."""
        executions = self.executions_df.copy()
        columns = [
            "owner_strategy_id",
            "execution_count",
            "total_quantity",
            "total_notional",
            "total_commission",
            "avg_fill_price",
        ]
        if executions.empty:
            return pd.DataFrame(columns=columns)

        if "owner_strategy_id" not in executions.columns:
            executions["owner_strategy_id"] = "_default"
        executions["owner_strategy_id"] = (
            executions["owner_strategy_id"].fillna("_default").astype(str)
        )

        for col in ["quantity", "price", "commission"]:
            if col not in executions.columns:
                executions[col] = 0.0
        quantity = pd.to_numeric(executions["quantity"], errors="coerce").fillna(0.0)
        price = pd.to_numeric(executions["price"], errors="coerce").fillna(0.0)
        commission = pd.to_numeric(executions["commission"], errors="coerce").fillna(
            0.0
        )
        notional = quantity * price

        frame = pd.DataFrame(
            {
                "owner_strategy_id": executions["owner_strategy_id"],
                "execution_count": 1,
                "total_quantity": quantity,
                "total_notional": notional,
                "total_commission": commission,
            }
        )
        grouped = frame.groupby("owner_strategy_id", as_index=False).sum()
        safe_quantity = grouped["total_quantity"].replace(0.0, pd.NA)
        grouped["avg_fill_price"] = (grouped["total_notional"] / safe_quantity).fillna(
            0.0
        )
        grouped = grouped.sort_values("owner_strategy_id").reset_index(drop=True)
        return cast(pd.DataFrame, grouped[columns])
