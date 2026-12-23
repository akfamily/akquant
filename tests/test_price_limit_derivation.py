from datetime import datetime
from typing import Any, Optional

from akquant.rules.models import TradeState
from akquant.rules.price_limits import derive_price_limits


def _as_optional(series: Any) -> list[Optional[float]]:
    """把数值列转成 ``None`` / ``float`` 列表, 便于与预期值比较."""
    import pandas as pd

    return [None if pd.isna(v) else float(v) for v in series.tolist()]


class _StateResolver:
    def __init__(self, states: dict) -> None:
        self.states = states

    def resolve_trade_state(
        self, symbol: str, timestamp: Optional[datetime] = None
    ) -> Optional[TradeState]:
        return self.states.get(timestamp)


def test_minute_bars_use_previous_trading_day_close() -> None:
    """分钟线按上一交易日最后一根收盘价推导涨跌停价."""
    day1 = [
        datetime(2025, 1, 2, 10, 0),
        datetime(2025, 1, 2, 14, 0),
    ]
    day2 = [
        datetime(2025, 1, 3, 10, 0),
        datetime(2025, 1, 3, 14, 0),
    ]
    timestamps = day1 + day2
    closes = [10.0, 11.0, 11.5, 12.0]
    resolver = _StateResolver(
        {ts: TradeState(price_limit_pct=0.10) for ts in timestamps}
    )
    up, down = derive_price_limits(
        closes, timestamps, resolver, "600000.SH", tick_size=0.01
    )
    assert up[0] is None and down[0] is None
    assert up[1] is None and down[1] is None
    assert up[2] == 12.10
    assert down[2] == 9.90


def test_prev_close_override_takes_priority() -> None:
    """显式传入的前收盘价优先于按 bar 推导."""
    timestamps = [datetime(2025, 1, 2, 10, 0), datetime(2025, 1, 3, 10, 0)]
    closes = [10.0, 10.5]
    resolver = _StateResolver(
        {ts: TradeState(price_limit_pct=0.10) for ts in timestamps}
    )
    up, down = derive_price_limits(
        closes,
        timestamps,
        resolver,
        "600000.SH",
        tick_size=0.01,
        prev_closes=[None, 20.0],
    )
    assert up[1] == 22.00
    assert down[1] == 18.00


def test_prev_close_partial_missing_falls_back_per_row() -> None:
    """``prev_closes`` 某行为空或 NaN 时逐行回落到按交易日推导的前收盘."""
    timestamps = [
        datetime(2025, 1, 2, 10, 0),
        datetime(2025, 1, 3, 10, 0),
        datetime(2025, 1, 6, 10, 0),
    ]
    closes = [10.0, 10.5, 11.0]
    resolver = _StateResolver(
        {ts: TradeState(price_limit_pct=0.10) for ts in timestamps}
    )
    for missing in (None, float("nan")):
        up, down = derive_price_limits(
            closes,
            timestamps,
            resolver,
            "600000.SH",
            tick_size=0.01,
            prev_closes=[missing, 10.0, missing],
        )
        assert up[0] is None and down[0] is None
        assert up[1] == 11.00
        assert down[1] == 9.00
        # 第三行 prev_close 缺失, 回落到 1 月 3 日最后一根收盘价 10.5
        assert up[2] == 11.55
        assert down[2] == 9.45


def test_trading_date_ignores_nat_and_nan_timestamps() -> None:
    """``pd.NaT`` / ``NaN`` 时间戳不抛异常, 该行保持 None."""
    import pandas as pd

    timestamps = [
        pd.NaT,
        datetime(2025, 1, 2, 10, 0),
        datetime(2025, 1, 3, 10, 0),
    ]
    resolver = _StateResolver(
        {ts: TradeState(price_limit_pct=0.10) for ts in timestamps if ts is not pd.NaT}
    )
    up, down = derive_price_limits(
        [9.0, 10.0, 10.0], timestamps, resolver, "600000.SH", tick_size=0.01
    )
    assert up[0] is None and down[0] is None
    assert up[1] is None and down[1] is None
    assert up[2] == 11.00
    assert down[2] == 9.00


def test_explicit_pct_overrides_state_including_zero() -> None:
    """显式比例优先于当日状态, 显式 0 关闭涨跌停."""
    timestamps = [datetime(2025, 1, 2, 10, 0), datetime(2025, 1, 3, 10, 0)]
    resolver = _StateResolver(
        {ts: TradeState(price_limit_pct=0.20) for ts in timestamps}
    )
    up, down = derive_price_limits(
        [10.0, 10.0],
        timestamps,
        resolver,
        "600000.SH",
        tick_size=0.01,
        explicit_price_limit_pct=0.05,
    )
    assert up[1] == 10.50
    assert down[1] == 9.50

    up0, down0 = derive_price_limits(
        [10.0, 10.0],
        timestamps,
        resolver,
        "600000.SH",
        tick_size=0.01,
        explicit_price_limit_pct=0,
    )
    assert up0 == [None, None]
    assert down0 == [None, None]


def test_state_overrides_static_table_pct() -> None:
    """无显式比例时当日状态优先于静态规则表比例."""
    timestamps = [datetime(2025, 1, 2, 10, 0), datetime(2025, 1, 3, 10, 0)]
    resolver = _StateResolver(
        {ts: TradeState(price_limit_pct=0.20) for ts in timestamps}
    )
    up, down = derive_price_limits(
        [10.0, 10.0],
        timestamps,
        resolver,
        "600000.SH",
        tick_size=0.01,
        static_price_limit_pct=0.05,
    )
    assert up[1] == 12.00
    assert down[1] == 8.00


def test_zero_pct_means_no_limit() -> None:
    """涨跌幅比例为 0 表示无涨跌停."""
    timestamps = [datetime(2025, 1, 2, 10, 0), datetime(2025, 1, 3, 10, 0)]
    resolver = _StateResolver({ts: TradeState(price_limit_pct=0) for ts in timestamps})
    up, down = derive_price_limits(
        [10.0, 10.0], timestamps, resolver, "688981.SH", tick_size=0.01
    )
    assert up == [None, None]
    assert down == [None, None]


def test_static_pct_fallback_when_state_missing() -> None:
    """解析器缺失时回退到静态涨跌幅比例."""
    timestamps = [datetime(2025, 1, 2, 10, 0), datetime(2025, 1, 3, 10, 0)]
    up, down = derive_price_limits(
        [10.0, 10.0],
        timestamps,
        None,
        "600000.SH",
        tick_size=0.01,
        static_price_limit_pct=0.10,
    )
    assert up[1] == 11.00
    assert down[1] == 9.00


def test_round_half_up_to_tick() -> None:
    """涨跌停价按最小价位四舍五入."""
    timestamps = [datetime(2025, 1, 2, 10, 0), datetime(2025, 1, 3, 10, 0)]
    resolver = _StateResolver(
        {ts: TradeState(price_limit_pct=0.10) for ts in timestamps}
    )
    up, down = derive_price_limits(
        [10.05, 10.05], timestamps, resolver, "600000.SH", tick_size=0.01
    )
    assert up[1] == 11.06
    assert down[1] == 9.05


def test_maybe_derive_price_limit_columns_uses_static_and_prev_close() -> None:
    """静态比例与按交易日推导的前收盘共同补齐涨跌停列."""
    import pandas as pd
    from akquant.backtest.engine import _maybe_derive_price_limit_columns
    from akquant.config import ChinaStockConfig
    from akquant.rules.tables.cn_stock import CNStockPriceLimitTable

    stamps = [
        pd.Timestamp("2025-01-02 10:00", tz="Asia/Shanghai"),
        pd.Timestamp("2025-01-03 10:00", tz="Asia/Shanghai"),
    ]
    frame = pd.DataFrame(
        {
            "timestamp": stamps,
            "open": [10.0, 10.0],
            "high": [10.0, 10.0],
            "low": [10.0, 10.0],
            "close": [10.0, 10.0],
            "volume": [1000000.0, 1000000.0],
            "symbol": "600000.SH",
        }
    )
    result = _maybe_derive_price_limit_columns(
        frame,
        None,
        ChinaStockConfig(enforce_price_limit=True),
        "600000.SH",
        None,
        static_price_limit_by_symbol={"600000.SH": 0.10},
        price_limit_table=CNStockPriceLimitTable(),
        board_by_symbol={"600000.SH": "main"},
    )
    assert _as_optional(result["limit_up"]) == [None, 11.0]
    assert _as_optional(result["limit_down"]) == [None, 9.0]


def test_maybe_derive_price_limit_columns_prefers_prev_close_column() -> None:
    """行情自带 prev_close 列时优先使用, 未给静态比例时回落到板块规则表."""
    import pandas as pd
    from akquant.backtest.engine import _maybe_derive_price_limit_columns
    from akquant.config import ChinaStockConfig
    from akquant.rules.tables.cn_stock import CNStockPriceLimitTable

    stamps = [
        pd.Timestamp("2025-01-02 10:00", tz="Asia/Shanghai"),
        pd.Timestamp("2025-01-03 10:00", tz="Asia/Shanghai"),
    ]
    frame = pd.DataFrame(
        {
            "timestamp": stamps,
            "open": [10.0, 10.0],
            "high": [10.0, 10.0],
            "low": [10.0, 10.0],
            "close": [10.0, 10.0],
            "prev_close": [None, 20.0],
            "volume": [1000000.0, 1000000.0],
            "symbol": "600000.SH",
        }
    )
    result = _maybe_derive_price_limit_columns(
        frame,
        None,
        ChinaStockConfig(enforce_price_limit=True),
        "600000.SH",
        None,
        price_limit_table=CNStockPriceLimitTable(),
        board_by_symbol={"600000.SH": "main"},
    )
    assert _as_optional(result["limit_up"]) == [None, 22.0]
    assert _as_optional(result["limit_down"]) == [None, 18.0]


def test_derive_frame_price_limits_converts_aware_timestamps_to_exchange_tz() -> None:
    """带时区时间戳先换算到交易所时区, 再按交易日推导前收盘."""
    import pandas as pd
    from akquant.backtest.engine import _derive_frame_price_limits

    # UTC 2025-01-02 01:00 = 上海 09:00(1月2日); UTC 17:00 = 上海次日 01:00(1月3日)
    stamps = [
        pd.Timestamp("2025-01-02 01:00", tz="UTC"),
        pd.Timestamp("2025-01-02 17:00", tz="UTC"),
    ]
    frame = pd.DataFrame(
        {
            "timestamp": stamps,
            "open": [10.0, 10.0],
            "high": [10.0, 10.0],
            "low": [10.0, 10.0],
            "close": [10.0, 10.0],
            "volume": [1000000.0, 1000000.0],
        }
    )
    derived = _derive_frame_price_limits(
        frame,
        "600000.SH",
        None,
        0.01,
        static_price_limit_pct=0.10,
        timezone="Asia/Shanghai",
    )
    assert derived is not None
    up, down = derived
    assert up == [None, 11.0]
    assert down == [None, 9.0]


def test_maybe_derive_price_limit_columns_passes_config_timezone() -> None:
    """列推导把 ``config.timezone`` 传给帧推导, 按交易所时区切分交易日."""
    from types import SimpleNamespace

    import pandas as pd
    from akquant.backtest.engine import _maybe_derive_price_limit_columns
    from akquant.config import ChinaStockConfig

    frame = pd.DataFrame(
        {
            "timestamp": [
                pd.Timestamp("2025-01-02 01:00", tz="UTC"),
                pd.Timestamp("2025-01-02 17:00", tz="UTC"),
            ],
            "open": [10.0, 10.0],
            "high": [10.0, 10.0],
            "low": [10.0, 10.0],
            "close": [10.0, 10.0],
            "volume": [1000000.0, 1000000.0],
            "symbol": "600000.SH",
        }
    )
    result = _maybe_derive_price_limit_columns(
        frame,
        None,
        ChinaStockConfig(enforce_price_limit=True),
        "600000.SH",
        SimpleNamespace(timezone="Asia/Shanghai"),
        static_price_limit_by_symbol={"600000.SH": 0.10},
    )
    assert _as_optional(result["limit_up"]) == [None, 11.0]
    assert _as_optional(result["limit_down"]) == [None, 9.0]


def test_maybe_derive_price_limit_columns_treats_config_pct_as_explicit() -> None:
    """``InstrumentConfig.price_limit_pct`` 作为显式比例压过当日状态."""
    import pandas as pd
    from akquant.backtest.engine import _maybe_derive_price_limit_columns
    from akquant.config import ChinaStockConfig
    from akquant.rules.tables.cn_stock import CNStockPriceLimitTable

    stamps = [
        pd.Timestamp("2025-01-02 10:00", tz="Asia/Shanghai"),
        pd.Timestamp("2025-01-03 10:00", tz="Asia/Shanghai"),
    ]
    frame = pd.DataFrame(
        {
            "timestamp": stamps,
            "open": [10.0, 10.0],
            "high": [10.0, 10.0],
            "low": [10.0, 10.0],
            "close": [10.0, 10.0],
            "volume": [1000000.0, 1000000.0],
            "symbol": "600000.SH",
        }
    )
    resolver = _StateResolver({ts: TradeState(price_limit_pct=0.20) for ts in stamps})
    result = _maybe_derive_price_limit_columns(
        frame,
        resolver,
        ChinaStockConfig(enforce_price_limit=True),
        "600000.SH",
        None,
        explicit_price_limit_by_symbol={"600000.SH": 0.05},
        price_limit_table=CNStockPriceLimitTable(),
        board_by_symbol={"600000.SH": "main"},
    )
    assert _as_optional(result["limit_up"]) == [None, 10.5]
    assert _as_optional(result["limit_down"]) == [None, 9.5]

    disabled = _maybe_derive_price_limit_columns(
        frame,
        resolver,
        ChinaStockConfig(enforce_price_limit=True),
        "600000.SH",
        None,
        explicit_price_limit_by_symbol={"600000.SH": 0},
        price_limit_table=CNStockPriceLimitTable(),
        board_by_symbol={"600000.SH": "main"},
    )
    assert "limit_up" not in disabled.columns


def test_maybe_derive_price_limit_columns_infers_board_from_symbol() -> None:
    """板块缺省时按代码前缀推断, 科创板股票能查到规则表."""
    import pandas as pd
    from akquant.backtest.engine import _maybe_derive_price_limit_columns
    from akquant.config import ChinaStockConfig
    from akquant.rules.tables.cn_stock import CNStockPriceLimitTable

    stamps = [
        pd.Timestamp("2025-01-02 10:00", tz="Asia/Shanghai"),
        pd.Timestamp("2025-01-03 10:00", tz="Asia/Shanghai"),
    ]
    frame = pd.DataFrame(
        {
            "timestamp": stamps,
            "open": [10.0, 10.0],
            "high": [10.0, 10.0],
            "low": [10.0, 10.0],
            "close": [10.0, 10.0],
            "volume": [1000000.0, 1000000.0],
            "symbol": "688981.SH",
        }
    )
    result = _maybe_derive_price_limit_columns(
        frame,
        None,
        ChinaStockConfig(enforce_price_limit=True),
        "688981.SH",
        None,
        price_limit_table=CNStockPriceLimitTable(),
    )
    assert _as_optional(result["limit_up"]) == [None, 12.0]
    assert _as_optional(result["limit_down"]) == [None, 8.0]


def test_maybe_derive_price_limit_columns_fund_tick_fallback() -> None:
    """无 InstrumentConfig 的基金标的按 0.001 的缺省 tick 推导."""
    from types import SimpleNamespace

    import pandas as pd
    from akquant.backtest.engine import _maybe_derive_price_limit_columns
    from akquant.config import ChinaStockConfig

    stamps = [
        pd.Timestamp("2025-01-02 10:00", tz="Asia/Shanghai"),
        pd.Timestamp("2025-01-03 10:00", tz="Asia/Shanghai"),
    ]
    frame = pd.DataFrame(
        {
            "timestamp": stamps,
            "open": [1.005, 1.005],
            "high": [1.005, 1.005],
            "low": [1.005, 1.005],
            "close": [1.005, 1.005],
            "volume": [1000000.0, 1000000.0],
            "symbol": "510300.SH",
        }
    )
    resolver = _StateResolver({ts: TradeState(price_limit_pct=0.10) for ts in stamps})
    result = _maybe_derive_price_limit_columns(
        frame,
        resolver,
        ChinaStockConfig(enforce_price_limit=True),
        "510300.SH",
        SimpleNamespace(timezone="Asia/Shanghai", instruments_config=None),
    )
    assert _as_optional(result["limit_up"]) == [None, 1.106]
    assert _as_optional(result["limit_down"]) == [None, 0.905]


def test_run_backtest_derives_limits_from_instrument_config() -> None:
    """未传 board_rules 时, 仍按 InstrumentConfig 的静态比例或板块表推导涨跌停."""
    import pandas as pd
    from akquant import (
        BacktestConfig,
        InstrumentConfig,
        Strategy,
        StrategyConfig,
        run_backtest,
    )
    from akquant.config import ChinaStockConfig

    class _FirstBarOrder(Strategy):
        def __init__(self) -> None:
            super().__init__()
            self.bar_count = 0

        def on_bar(self, bar: Any) -> None:
            self.bar_count += 1
            if self.bar_count == 1:
                self.buy(bar.symbol, 100)

    frame = pd.DataFrame(
        {
            "timestamp": [
                pd.Timestamp("2025-01-02 10:00", tz="Asia/Shanghai"),
                pd.Timestamp("2025-01-03 10:00", tz="Asia/Shanghai"),
            ],
            "open": [10.0, 11.0],
            "high": [10.0, 11.0],
            "low": [10.0, 11.0],
            "close": [10.0, 11.0],
            "volume": [1000000.0, 1000000.0],
            "symbol": "600000.SH",
        }
    )

    def _run(inst: Any) -> Any:
        config = BacktestConfig(
            strategy_config=StrategyConfig(initial_cash=100_000.0, commission_rate=0.0),
            instruments_config=[inst],
            china_stock=ChinaStockConfig(enforce_price_limit=True),
        )
        return run_backtest(
            data=frame,
            strategy=_FirstBarOrder,
            symbols="600000.SH",
            broker_profile="cn_stock_standard",
            config=config,
            show_progress=False,
        )

    # 对照组: 显式 0 关闭涨跌停, 不推导, 买单正常成交
    control = _run(
        InstrumentConfig(
            symbol="600000.SH",
            asset_type="STOCK",
            tick_size=0.01,
            price_limit_pct=0,
        )
    )
    assert len(control.executions_df) == 1
    static_result = _run(
        InstrumentConfig(
            symbol="600000.SH",
            asset_type="STOCK",
            tick_size=0.01,
            price_limit_pct=0.10,
        )
    )
    assert static_result.executions_df.empty
    board_result = _run(
        InstrumentConfig(
            symbol="600000.SH", asset_type="STOCK", tick_size=0.01, board="main"
        )
    )
    assert board_result.executions_df.empty
    # 不设板块时按代码前缀推断主板并查规则表
    inferred_result = _run(
        InstrumentConfig(symbol="600000.SH", asset_type="STOCK", tick_size=0.01)
    )
    assert inferred_result.executions_df.empty
