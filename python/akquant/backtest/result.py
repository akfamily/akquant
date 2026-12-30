from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Optional,
    Tuple,
    cast,
)

if TYPE_CHECKING:
    from ._viz import VizNamespace

import datetime as dt

import pandas as pd

from ..akquant import BacktestResult as RustBacktestResult
from ..akquant import ClosedTrade, Order
from ..analysis.benchmark import daily_last_by_trading_day
from ._result_benchmark import _ResultBenchmarkMixin
from ._result_indicators import _ResultIndicatorsMixin
from ._result_risk import _ResultRiskMixin
from ._result_tables import _ResultTablesMixin


class BacktestResult(
    _ResultTablesMixin,
    _ResultRiskMixin,
    _ResultIndicatorsMixin,
    _ResultBenchmarkMixin,
):
    """
    Backtest Result Wrapper.

    Wraps the underlying Rust BacktestResult to provide Python-friendly properties
    like DataFrames.
    """

    def __init__(
        self,
        raw_result: RustBacktestResult,
        timezone: str = "Asia/Shanghai",
        initial_cash: float = 0.0,
        strategy: Optional[Any] = None,
        engine: Optional[Any] = None,
        indicator_outputs: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        user_messages: Optional[List[Dict[str, Any]]] = None,
    ):
        """
        Initialize the BacktestResult wrapper.

        :param raw_result: The raw Rust BacktestResult object.
        :param timezone: The timezone string for datetime conversion.
        :param initial_cash: Initial capital used in backtest.
        :param strategy: The strategy instance used in backtest.
        :param engine: The engine instance used in backtest.
        :param user_messages: ``Strategy.notify`` records collected during the run.
        """
        self._raw = raw_result
        self._timezone = timezone
        self.initial_cash = initial_cash
        self.strategy = strategy
        self.engine = engine
        self.analyzer_outputs: dict[str, dict[str, Any]] = {}
        self.resolved_execution_policy: Optional[dict[str, Any]] = None
        # 已解析运行时配置，供 save_checkpoint 持久化以便续跑继承 (issue #282)
        self.resolved_config: Optional[dict[str, Any]] = None
        self.stream_run_id: Optional[str] = None
        self.indicator_outputs: Dict[str, List[Dict[str, Any]]] = (
            indicator_outputs
            if indicator_outputs is not None
            else {"definitions": [], "instances": [], "points": []}
        )
        self._user_messages_rows: List[Dict[str, Any]] = list(user_messages or [])

    @property
    def equity_curve(self) -> pd.Series:
        """
        Get the equity curve as a Pandas Series.

        Index: Datetime (Timezone-aware)
        Values: Total equity
        """
        series = pd.Series(dtype=float)

        if self._raw.equity_curve:
            df = pd.DataFrame(self._raw.equity_curve, columns=["timestamp", "equity"])
            df["timestamp"] = pd.to_datetime(
                df["timestamp"], unit="ns", utc=True
            ).dt.tz_convert(self._timezone)
            df = df.set_index("timestamp")
            series = df["equity"]

        # Fallback: Try to derive from snapshots via positions_df
        if series.empty:
            try:
                pos_df = self.positions_df
                if (
                    not pos_df.empty
                    and "equity" in pos_df.columns
                    and "date" in pos_df.columns
                ):
                    # WARNING: pos_df["equity"] might be Position Value,
                    # not Account Equity.
                    # We only use it if it looks like Account Equity
                    # (>= initial_cash * 0.5) or if we can't determine otherwise.
                    # Equity is account-level, unique per timestamp
                    df = pos_df[["date", "equity"]].drop_duplicates(subset=["date"])
                    df = df.set_index("date")
                    df = df.sort_index()
                    series = df["equity"]
            except Exception:
                pass

        # Post-processing: Handle PnL-only curve (starts at 0)
        if not series.empty and self.initial_cash > 0:
            # If the curve starts near 0 (e.g., < 10% of initial cash), assume it's PnL
            # and add initial_cash to convert to Equity.
            if abs(series.iloc[0]) < self.initial_cash * 0.1:
                series += self.initial_cash

            # Special case: If the curve is significantly below initial cash
            # (e.g., just position value), and we are in the fallback scenario,
            # we might want to warn or fix.
            # But adding initial_cash blindly to Position Value is also wrong.
            # For now, the PnL check handles the "0 to 250" case.

        return series

    @property
    def daily_returns(self) -> pd.Series:
        """
        Get daily returns of the strategy equity.

        Returns:
            pd.Series: Daily returns (percentage).
        """
        equity = self.equity_curve
        if equity.empty:
            return pd.Series(dtype=float)

        # 口径对齐 Rust src/analysis/result.rs::calculate:
        # 按交易日取每日最后一个权益点 (交易日 T 覆盖 (上一交易日收盘, T 收盘],
        # 夜盘点归下一交易日; 边界取引擎实际开过的交易日 trading_day_ends),
        # 只保留真实存在行情的交易日 (dropna 而非 ffill —— ffill 会给周末/节假日
        # 补出 0.0 伪收益, 稀释波动率并使 Sharpe 与 metrics.sharpe_ratio 对不上),
        # 且首日不产生收益点 (Rust 侧循环从第二日开始)。
        daily_equity = self._to_daily_curve(equity)
        returns = daily_equity.pct_change().dropna()
        return cast(pd.Series, returns)

    @property
    def trading_day_ends(self) -> List[Tuple[dt.date, int]]:
        """
        引擎实际开过的交易日及其收盘时刻 ``[(交易日, 收盘纳秒)]``.

        日收益/日权益按它把权益点归入交易日：交易日 T 覆盖
        ``(上一交易日收盘, T 收盘]``，夜盘点属下一交易日。从存档续跑的结果只含
        续跑段开过的交易日；首个收盘之前的点归首个交易日，最后一个收盘之后的点
        退回本地自然日。
        """
        ends = getattr(self._raw, "trading_day_ends", None)
        return [(day, int(end)) for day, end in ends] if ends else []

    @property
    def cash_curve(self) -> pd.Series:
        """
        Get the cash curve as a Pandas Series.

        Index: Datetime (Timezone-aware)
        Values: Available cash
        """
        if not hasattr(self._raw, "cash_curve") or not self._raw.cash_curve:
            return pd.Series(dtype=float)

        df = pd.DataFrame(self._raw.cash_curve, columns=["timestamp", "cash"])
        df["timestamp"] = pd.to_datetime(
            df["timestamp"], unit="ns", utc=True
        ).dt.tz_convert(self._timezone)
        df = df.set_index("timestamp")
        return df["cash"]

    @property
    def margin_curve(self) -> pd.Series:
        """
        Get the margin curve as a Pandas Series.

        Index: Datetime (Timezone-aware)
        Values: Used margin
        """
        if not hasattr(self._raw, "margin_curve") or not self._raw.margin_curve:
            return pd.Series(dtype=float)

        df = pd.DataFrame(self._raw.margin_curve, columns=["timestamp", "margin"])
        df["timestamp"] = pd.to_datetime(
            df["timestamp"], unit="ns", utc=True
        ).dt.tz_convert(self._timezone)
        df = df.set_index("timestamp")
        return df["margin"]

    def _to_daily_curve(self, series: pd.Series) -> pd.Series:
        """
        Convert a curve series to daily end-of-day values.

        按交易日（``trading_day_ends``）取每日最后一个值，标签为交易日本地 0 点。

        :param series: Input curve series with DatetimeIndex.
        :return: Daily curve using last value per trading day.
        """
        if series.empty:
            return pd.Series(dtype=float)
        return daily_last_by_trading_day(series, self.trading_day_ends, self._timezone)

    @property
    def equity_curve_daily(self) -> pd.Series:
        """
        Get daily equity curve as a Pandas Series.

        Index: Datetime (Timezone-aware)
        Values: Daily end-of-day equity
        """
        return self._to_daily_curve(self.equity_curve)

    @property
    def cash_curve_daily(self) -> pd.Series:
        """
        Get daily cash curve as a Pandas Series.

        Index: Datetime (Timezone-aware)
        Values: Daily end-of-day cash
        """
        return self._to_daily_curve(self.cash_curve)

    @property
    def margin_curve_daily(self) -> pd.Series:
        """
        Get daily margin curve as a Pandas Series.

        Index: Datetime (Timezone-aware)
        Values: Daily end-of-day used margin
        """
        return self._to_daily_curve(self.margin_curve)

    @property
    def trades(self) -> List[ClosedTrade]:
        """
        Get closed trades as a list of raw objects (Raw Access).

        These are the raw Rust objects, useful for iteration and accessing complex
        fields. For statistical analysis, use `trades_df`.
        """
        return cast(List[ClosedTrade], self._raw.trades)

    @property
    def orders(self) -> List[Order]:
        """
        Get orders as a list of raw objects (Raw Access).

        These are the raw Rust objects, useful for iteration and debugging.
        For statistical analysis, use `orders_df`.
        """
        if hasattr(self._raw, "orders"):
            return cast(List[Order], self._raw.orders)
        return []

    @property
    def metrics(self) -> Any:
        """Get metrics with timezone-aware datetime conversion.

        绩效指标之外的字段(如 ``total_commission``、``closed_trade_count``)依次从
        ``trade_metrics`` 与 ``metrics_df`` 取, 使 ``metrics.<名称>`` 与
        ``metrics_df`` 的字段一致。
        """
        metrics = self._raw.metrics
        result = self

        class MetricsWrapper:
            def __init__(
                self, raw_metrics: Any, timezone: str, initial_cash: float
            ) -> None:
                self._raw = raw_metrics
                self._timezone = timezone
                self._initial_cash = initial_cash

            def __getattr__(self, name: str) -> Any:
                if name.startswith("_"):
                    raise AttributeError(name)
                try:
                    val = getattr(self._raw, name)
                except AttributeError:
                    return self._fallback(name)
                if name in ["start_time", "end_time"]:
                    # Convert ns timestamp to datetime
                    if isinstance(val, int):
                        dt = pd.to_datetime(val, unit="ns", utc=True).tz_convert(
                            self._timezone
                        )
                        return dt
                return val

            def _fallback(self, name: str) -> Any:
                trade_metrics = getattr(result._raw, "trade_metrics", None)
                if trade_metrics is not None and hasattr(trade_metrics, name):
                    return getattr(trade_metrics, name)
                frame = result.metrics_df
                if name in frame.index:
                    return frame.at[name, "value"]
                raise AttributeError(
                    f"metrics 没有字段 {name!r}; 全部字段见 result.metrics_df.index"
                )

        return MetricsWrapper(metrics, self._timezone, self.initial_cash)

    @property
    def positions(self) -> pd.DataFrame:
        """
        Get positions history as a Pandas DataFrame.

        Index: Datetime (Timezone-aware)
        Columns: Symbols
        Values: Quantity.
        """
        if not self._raw.snapshots:
            return pd.DataFrame()

        # Extract data from snapshots
        data = []
        timestamps = []

        for ts, snapshots in self._raw.snapshots:
            timestamps.append(ts)
            # Create a dict for this timestamp: {symbol: quantity}
            row = {s.symbol: s.quantity for s in snapshots}
            data.append(row)

        df = pd.DataFrame(data, index=timestamps)

        # Convert nanosecond timestamp to datetime with timezone
        df.index = pd.to_datetime(df.index, unit="ns", utc=True).tz_convert(
            self._timezone
        )

        # Sort index just in case
        df = df.sort_index()

        # Fill missing values with 0.0
        df = df.fillna(0.0)

        return cast(pd.DataFrame, df)

    @property
    def positions_df(self) -> pd.DataFrame:
        """
        Get detailed positions history as a Pandas DataFrame (PyBroker style).

        Columns:
            - date (datetime): Snapshot time.
            - symbol (str): Trading symbol.
            - long_shares (float): Long position quantity.
            - short_shares (float): Short position quantity.
            - close (float): Closing price.
            - equity (float): Total account equity.
            - market_value (float): Market value of positions.
            - margin (float): Margin used.
            - unrealized_pnl (float): Floating PnL.
            - entry_price (float): Average entry price.
        """
        df = pd.DataFrame()

        # 1. Try IPC
        if hasattr(self._raw, "get_positions_ipc"):
            try:
                import importlib
                import io

                pa = importlib.import_module("pyarrow")

                ipc_bytes = self._raw.get_positions_ipc()
                if ipc_bytes and len(ipc_bytes) > 0:
                    reader = pa.ipc.open_stream(io.BytesIO(ipc_bytes))
                    df = reader.read_pandas()
            except (ImportError, Exception):
                pass

        # 2. Try Dict
        if df.empty and hasattr(self._raw, "get_positions_dict"):
            try:
                data = self._raw.get_positions_dict()
                if data and data.get("symbol"):  # Check if data exists
                    df = pd.DataFrame(data)
            except Exception:
                pass

        if df.empty:
            return pd.DataFrame()

        # Convert date to datetime
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], unit="ns", utc=True).dt.tz_convert(
                self._timezone
            )

        # Reorder columns
        cols = [
            "long_shares",
            "short_shares",
            "close",
            "equity",
            "market_value",
            "margin",
            "unrealized_pnl",
            "entry_price",
            "symbol",
            "date",
        ]
        # Ensure all columns exist
        existing_cols = [c for c in cols if c in df.columns]
        df = df[existing_cols]

        # Sort
        if "symbol" in df.columns and "date" in df.columns:
            df = df.sort_values(by=["symbol", "date"])

        return cast(pd.DataFrame, df)

    def __getattr__(self, name: str) -> Any:
        """Delegate attribute access to the raw result."""
        return getattr(self._raw, name)

    def __repr__(self) -> str:
        """Return the string representation of the result (Vertical Metrics)."""
        metrics = self.metrics_df
        metrics.columns = ["Value"]
        return f"BacktestResult:\n{metrics.to_string()}"

    def __dir__(self) -> List[str]:
        """Return the list of attributes including raw result attributes."""
        return list(set(dir(self._raw) + list(self.__dict__.keys()) + ["positions"]))

    @property
    def viz(self) -> "VizNamespace":
        """可视化方法命名空间.

        聚合全部绘图/报告能力,按"用户要做的事"命名:

        - ``result.viz.dashboard()`` —— 交互式总览(权益/回撤)。
        - ``result.viz.indicators()`` —— 指标序列预览。
        - ``result.viz.report()`` —— akquant 原生全量静态 HTML 报告。
        - ``result.viz.quantstats()`` —— QuantStats 版式报告。
        - ``result.viz.review()`` —— LWC 交互式 K 线交易复盘。

        本属性不触发任何绘图库导入;各方法内部惰性导入对应后端。

        :return: :class:`akquant.backtest._viz.VizNamespace` 实例。
        """
        from ._viz import VizNamespace

        return VizNamespace(self)

    def to_quantstats(self) -> pd.Series:
        """
        Convert backtest results to QuantStats-compatible returns series.

        :return: pd.Series with DatetimeIndex and daily returns.
        """
        # Get daily returns (already calculated from equity curve)
        returns = self.daily_returns.copy()

        if returns.empty:
            return returns

        # QuantStats prefers timezone-naive index (or UTC) usually, but it handles
        # datetime index well.
        # However, to be safe and compatible with most data sources QS uses (Yahoo),
        # we might want to ensure it's timezone-naive (localized to None)
        # or keep it as is if QS handles it.
        # AKQuant returns are timezone-aware (user configured).
        # Let's strip timezone to avoid warnings/errors in some QS versions if they
        # compare with naive benchmarks.
        # Use cast to help mypy understand it's a DatetimeIndex
        idx = cast(pd.DatetimeIndex, returns.index)
        if idx.tz is not None:
            returns.index = idx.tz_localize(None)

        return returns
