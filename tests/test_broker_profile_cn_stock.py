"""A 股 broker_profile 模板: 现行印花税率; 交易制度由资产类别默认提供."""

from typing import Any

import pandas as pd
import pytest
from akquant import Bar, CurrentClose, Strategy, run_backtest

SYMBOL = "PROFILE_T1"
PROFILES = ["cn_stock_standard", "cn_stock_t1_low_fee", "cn_stock_sim_high_slippage"]


def _bars() -> list[Bar]:
    """两个交易日, 每天 10:00 与 14:00 各一根, 价格恒为 10."""
    days = pd.bdate_range("2025-01-02", periods=2, tz="Asia/Shanghai")
    return [
        Bar(
            timestamp=(day + pd.Timedelta(hours=hour)).value,
            open=10.0,
            high=10.0,
            low=10.0,
            close=10.0,
            volume=1e7,
            symbol=SYMBOL,
        )
        for day in days
        for hour in (10, 14)
    ]


class _BuyThenSellSameDay(Strategy):
    """第一根买 1000 股, 第二根(同日)卖出; T+1 下卖单应被拒."""

    def __init__(self) -> None:
        super().__init__()
        self.n = 0

    def on_bar(self, bar: Bar) -> None:
        self.n += 1
        if self.n == 1:
            self.buy(bar.symbol, 1000)
        elif self.n == 2:
            self.sell(bar.symbol, 1000)


def _run(**kwargs: Any) -> Any:
    days = pd.bdate_range("2025-01-02", periods=2)
    return run_backtest(
        data=_bars(),
        strategy=_BuyThenSellSameDay,
        symbols=SYMBOL,
        fill_policy=CurrentClose(),
        trading_calendar=[d.date() for d in days],
        show_progress=False,
        **kwargs,
    )


def test_cn_stock_defaults_to_t_plus_one() -> None:
    """中国时区 A 股默认 T+1: 不传模板也当日买入当日不可卖."""
    result = _run()
    statuses = result.orders_df["status"].tolist()
    assert statuses == ["filled", "rejected"]
    reject_reason = result.orders_df.iloc[1]["reject_reason"]
    assert "Insufficient available position" in reject_reason
    assert "T+1" in reject_reason
    rules = result.resolved_config["instrument_rules"]
    assert rules["default_source"] == "market_default"
    assert rules["instruments"][SYMBOL]["trading"]["sellable_after_days"] == 1


@pytest.mark.parametrize("profile", PROFILES)
def test_broker_profile_does_not_change_trading_rule(profile: str) -> None:
    """券商模板只管成本; 交易制度仍由资产类别默认决定."""
    from akquant import BrokerProfile
    from akquant.backtest.engine import _resolve_broker_profile

    resolved_profile = _resolve_broker_profile(profile)
    assert isinstance(resolved_profile, BrokerProfile)
    assert not hasattr(resolved_profile, "t_plus_one")
    result = _run(broker_profile=profile)
    assert result.orders_df["status"].tolist() == ["filled", "rejected"]


def test_explicit_default_sellable_after_days_overrides_asset_default() -> None:
    """显式 default_sellable_after_days=0 覆盖 A 股默认 T+1."""
    result = _run(broker_profile="cn_stock_t1_low_fee", default_sellable_after_days=0)
    assert result.orders_df["status"].tolist() == ["filled", "filled"]
    rules = result.resolved_config["instrument_rules"]
    assert rules["default_source"] == "explicit_default"


def test_legacy_t_plus_one_argument_is_rejected() -> None:
    """破坏性收敛: t_plus_one 已移除, 报错要给出迁移入口."""
    with pytest.raises(TypeError, match="default_sellable_after_days"):
        _run(t_plus_one=False)


class _SellNextDay(_BuyThenSellSameDay):
    """第一根买, 第三根(次日)卖."""

    def on_bar(self, bar: Bar) -> None:
        self.n += 1
        if self.n == 1:
            self.buy(bar.symbol, 1000)
        elif self.n == 3:
            self.sell(bar.symbol, 1000)


@pytest.mark.parametrize("profile", PROFILES)
def test_cn_stock_profiles_use_current_stamp_tax(profile: str) -> None:
    """卖出 1 万元的印花税按现行 0.05% 收 5 元(佣金与过户费另计)."""
    days = pd.bdate_range("2025-01-02", periods=2)
    result = run_backtest(
        data=_bars(),
        strategy=_SellNextDay,
        symbols=SYMBOL,
        fill_policy=CurrentClose(),
        trading_calendar=[d.date() for d in days],
        broker_profile=profile,
        slippage={"type": "zero"},
        show_progress=False,
    )
    executions = result.executions_df
    assert executions["side"].tolist() == ["buy", "sell"]
    buy_fee, sell_fee = executions["commission"].astype(float).tolist()
    # 买卖两边的佣金与过户费相同, 卖出多出的部分就是印花税
    assert sell_fee - buy_fee == pytest.approx(10_000.0 * 0.0005)


def test_metrics_attribute_matches_metrics_df() -> None:
    """result.metrics.<名称> 能取到 metrics_df 里的交易类字段, 取值一致."""
    result = _run(broker_profile="cn_stock_t1_low_fee", default_sellable_after_days=0)
    frame = result.metrics_df
    assert result.metrics.total_commission == pytest.approx(
        float(frame.at["total_commission", "value"])
    )
    assert result.metrics.total_commission > 0
    assert float(result.metrics.closed_trade_count) == float(
        frame.at["closed_trade_count", "value"]
    )
    # 原有绩效字段照旧, 时间字段仍转为带时区的时间
    assert result.metrics.total_return_pct == result._raw.metrics.total_return_pct
    assert result.metrics.start_time.tzinfo is not None


def test_metrics_unknown_attribute_points_to_metrics_df() -> None:
    """不存在的字段仍抛 AttributeError, 提示去 metrics_df 查字段."""
    result = _run()
    with pytest.raises(AttributeError, match="metrics_df"):
        _ = result.metrics.no_such_metric


def test_old_profile_name_reports_rename() -> None:
    """旧模板名 cn_stock_miniqmt 已改名, 报错要指出新名字."""
    from akquant.backtest.engine import _resolve_broker_profile

    with pytest.raises(ValueError, match="cn_stock_standard"):
        _resolve_broker_profile("cn_stock_miniqmt")
