"""按品种 ValidationFlags 下发到撮合层的行为测试."""

from typing import Any

import pandas as pd
from akquant import (
    AssetType,
    BacktestConfig,
    Bar,
    CurrentClose,
    Instrument,
    InstrumentConfig,
    MarketRulesConfig,
    Strategy,
    StrategyConfig,
    run_backtest,
)

MAIN = "600000.SH"
STAR = "688001.SH"


def _bars(
    symbol: str,
    prices: list[float],
    *,
    limit_up: float | None = None,
    limit_down: float | None = None,
) -> pd.DataFrame:
    ts = pd.date_range(
        "2025-01-02 10:00", periods=len(prices), freq="1D", tz="Asia/Shanghai"
    )
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": prices,
            "high": [p + 0.5 for p in prices],
            "low": [p - 0.5 for p in prices],
            "close": prices,
            "volume": 1_000_000,
            "symbol": symbol,
        }
    )
    if limit_up is not None:
        df["limit_up"] = limit_up
    if limit_down is not None:
        df["limit_down"] = limit_down
    return df


class _BuyOnce(Strategy):
    """第一根 bar 下买单; 类属性 quantity / price 可按需覆盖."""

    quantity = 100
    price: float | None = None

    def on_bar(self, bar: Bar) -> None:
        if getattr(self, "_sent", False):
            return
        self._sent = True
        if self.price is None:
            self.buy(bar.symbol, self.quantity)
        else:
            self.buy(bar.symbol, self.quantity, price=self.price)


class _BuyOdd(_BuyOnce):
    """买 50 股, 用于验证手数规则."""

    quantity = 50


class _BuyOdd150(_BuyOnce):
    """买 150 股（奇数股），用于验证全局数量校验开关."""

    quantity = 150


def _run(
    data: Any, strategy: type[Strategy], config: BacktestConfig, **kwargs: Any
) -> Any:
    return run_backtest(
        data=data,
        strategy=strategy,
        config=config,
        fill_policy=CurrentClose(),
        show_progress=False,
        **kwargs,
    )


def _config(*instruments: InstrumentConfig, **kwargs: Any) -> BacktestConfig:
    return BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=1_000_000.0),
        instruments_config=list(instruments),
        **kwargs,
    )


def test_price_limit_off_allows_limit_up_fill_with_bar_columns() -> None:
    """品种级 enforce_price_limit=False 时，行情自带涨停列也不拦买单."""
    data = _bars(MAIN, [11.0, 11.0], limit_up=11.0, limit_down=9.0)
    on = _run(
        data,
        _BuyOnce,
        _config(InstrumentConfig(symbol=MAIN, asset_type="STOCK")),
    )
    assert on.executions_df.empty
    off = _run(
        data,
        _BuyOnce,
        _config(
            InstrumentConfig(symbol=MAIN, asset_type="STOCK", enforce_price_limit=False)
        ),
    )
    assert len(off.executions_df) == 1


def test_tick_validation_off_only_for_configured_symbol() -> None:
    """同一运行里：显式关闭 tick 校验的品种可成交，另一品种被拒单."""
    data = pd.concat(
        [
            _bars(MAIN, [10.0, 10.0]),
            _bars(STAR, [10.0, 10.0]),
        ]
    )

    class _Misaligned(Strategy):
        def on_bar(self, bar: Bar) -> None:
            sent: set[str] = getattr(self, "_sent", set())
            if bar.symbol in sent:
                return
            sent.add(bar.symbol)
            self._sent = sent
            price = 10.005 if bar.symbol == STAR else 10.015
            self.buy(bar.symbol, 100, price=price)

    result = _run(
        data,
        _Misaligned,
        _config(
            InstrumentConfig(symbol=MAIN, asset_type="STOCK", tick_size=0.01),
            InstrumentConfig(
                symbol=STAR,
                asset_type="STOCK",
                tick_size=0.01,
                enforce_tick_size=False,
            ),
        ),
    )
    main_orders = result.orders_df[result.orders_df["symbol"] == MAIN]
    star_orders = result.orders_df[result.orders_df["symbol"] == STAR]
    assert main_orders["status"].tolist() == ["rejected"]
    assert "tick size" in str(main_orders["reject_reason"].iloc[0])
    assert star_orders["status"].tolist() == ["filled"]


def test_lot_validation_off_allows_odd_lot_buy() -> None:
    """品种级 enforce_lot_size=False 时奇数股买单不被数量规则拒单."""
    data = _bars(MAIN, [10.0, 10.0])
    on = _run(
        data,
        _BuyOnce,
        _config(InstrumentConfig(symbol=MAIN, asset_type="STOCK", lot_size=100)),
    )
    assert not on.executions_df.empty
    # 默认 lot=100, 买 50 股被拒
    on_odd = _run(
        data,
        _BuyOdd,
        _config(InstrumentConfig(symbol=MAIN, asset_type="STOCK", lot_size=100)),
    )
    assert on_odd.orders_df["status"].tolist() == ["rejected"]
    off_odd = _run(
        data,
        _BuyOdd,
        _config(
            InstrumentConfig(
                symbol=MAIN,
                asset_type="STOCK",
                lot_size=100,
                enforce_lot_size=False,
            )
        ),
    )
    assert off_odd.orders_df["status"].tolist() == ["filled"]


def test_global_switch_off_overrides_per_instrument_on() -> None:
    """运行级 enforce_price_limit=False 时品种级开启不生效."""
    data = _bars(MAIN, [11.0, 11.0], limit_up=11.0, limit_down=9.0)
    result = _run(
        data,
        _BuyOnce,
        _config(
            InstrumentConfig(
                symbol=MAIN,
                asset_type="STOCK",
                enforce_price_limit=True,
            )
        ),
        market_rules=MarketRulesConfig(enforce_price_limit=False),
    )
    assert len(result.executions_df) == 1
    spec = result.resolved_config["instrument_rules"]["instruments"][MAIN]
    assert spec["trading"]["validation"]["price_limit"] is False


def test_no_phase3_noop_warning_logged(caplog: Any) -> None:
    """品种级关闭校验不再打“第三期生效”告警."""
    import logging

    data = _bars(MAIN, [11.0, 11.0], limit_up=11.0, limit_down=9.0)
    with caplog.at_level(logging.WARNING):
        _run(
            data,
            _BuyOnce,
            _config(
                InstrumentConfig(
                    symbol=MAIN, asset_type="STOCK", enforce_price_limit=False
                )
            ),
        )
    assert not any("第三期" in record.getMessage() for record in caplog.records)


def test_prebuilt_instrument_receives_resolved_validation_flags() -> None:
    """预构建 Instrument 也按解析结果下发校验开关(运行级关闭仍生效)."""
    data = _bars(MAIN, [10.0, 10.0])
    prebuilt = Instrument(
        symbol=MAIN,
        asset_type=AssetType.Stock,
        multiplier=1.0,
        margin_ratio=1.0,
        tick_size=0.01,
        lot_size=100.0,
    )

    class _MisalignedBuy(Strategy):
        def on_bar(self, bar: Bar) -> None:
            if getattr(self, "_sent", False):
                return
            self._sent = True
            self.buy(bar.symbol, 100, price=10.015)

    on = _run(data, _MisalignedBuy, _config(), instruments=[prebuilt])
    assert on.orders_df["status"].tolist() == ["rejected"]
    off = _run(
        data,
        _MisalignedBuy,
        _config(),
        instruments=[prebuilt],
        market_rules=MarketRulesConfig(enforce_tick_size=False),
    )
    assert off.orders_df["status"].tolist() == ["filled"]


def _prebuilt(symbol: str, **kwargs: Any) -> Instrument:
    defaults: dict[str, Any] = {
        "symbol": symbol,
        "asset_type": AssetType.Stock,
        "multiplier": 1.0,
        "margin_ratio": 1.0,
        "tick_size": 0.01,
        "lot_size": 100.0,
    }
    defaults.update(kwargs)
    return Instrument(**defaults)


def test_prebuilt_explicit_tick_off_only_affects_configured_symbol() -> None:
    """预构建 Instrument 显式 enforce_tick_size=False 只影响该标的."""
    data = pd.concat(
        [
            _bars(MAIN, [10.0, 10.0]),
            _bars(STAR, [10.0, 10.0]),
        ]
    )

    class _Misaligned(Strategy):
        def on_bar(self, bar: Bar) -> None:
            sent: set[str] = getattr(self, "_sent", set())
            if bar.symbol in sent:
                return
            sent.add(bar.symbol)
            self._sent = sent
            price = 10.005 if bar.symbol == STAR else 10.015
            self.buy(bar.symbol, 100, price=price)

    result = _run(
        data,
        _Misaligned,
        _config(),
        instruments=[
            _prebuilt(MAIN),
            _prebuilt(STAR, enforce_tick_size=False),
        ],
    )
    main_orders = result.orders_df[result.orders_df["symbol"] == MAIN]
    star_orders = result.orders_df[result.orders_df["symbol"] == STAR]
    assert main_orders["status"].tolist() == ["rejected"]
    assert "tick size" in str(main_orders["reject_reason"].iloc[0])
    assert star_orders["status"].tolist() == ["filled"]


def test_prebuilt_explicit_price_limit_off_allows_limit_up_fill() -> None:
    """预构建 Instrument 显式 enforce_price_limit=False 时行情涨停列不拦买单."""
    data = _bars(MAIN, [11.0, 11.0], limit_up=11.0, limit_down=9.0)
    blocked = _run(data, _BuyOnce, _config(), instruments=[_prebuilt(MAIN)])
    assert blocked.executions_df.empty
    allowed = _run(
        data,
        _BuyOnce,
        _config(),
        instruments=[_prebuilt(MAIN, enforce_price_limit=False)],
    )
    assert len(allowed.executions_df) == 1


def test_global_lot_switch_off_allows_stock_odd_lot_buy() -> None:
    """运行级 enforce_lot_size=False 对股票同样关闭整手校验."""
    data = _bars(MAIN, [10.0, 10.0])
    config = _config(InstrumentConfig(symbol=MAIN, asset_type="STOCK", lot_size=100))
    rejected = _run(data, _BuyOdd150, config)
    assert rejected.orders_df["status"].tolist() == ["rejected"]
    assert "lot" in str(rejected.orders_df["reject_reason"].iloc[0]).lower()
    allowed = _run(
        data,
        _BuyOdd150,
        config,
        market_rules=MarketRulesConfig(enforce_lot_size=False),
    )
    assert allowed.orders_df["status"].tolist() == ["filled"]
