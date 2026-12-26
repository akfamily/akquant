"""Strategy 成本/手数配置属性组（从 strategy.py 抽出）.

``Strategy._inject_cost_config`` 与只读费率 / ``lot_size`` 属性的实现；数据源仍是
策略实例上的 ``self._cost_config`` 字典。``strategy`` 继续以同名属性/方法委托到
这些函数，行为不变。
"""

from __future__ import annotations

from typing import Any, Dict, NoReturn, Optional, cast


def inject_cost_config(
    self: Any,
    *,
    commission_policy: Optional[Dict[str, Any]] = None,
    min_commission: Optional[float] = None,
    stamp_tax_rate: Optional[float] = None,
    stamp_tax_schedule: Any = None,
    transfer_fee_rate: Optional[float] = None,
    lot_size: Any = None,
) -> None:
    """框架内部写入成本/手数配置(绕过费率只读 setter)。None 表示不覆盖既有值."""
    cfg = self._cost_config
    if commission_policy is not None:
        cfg["commission_policy"] = dict(commission_policy)
    if min_commission is not None:
        cfg["min_commission"] = float(min_commission)
    if stamp_tax_rate is not None:
        cfg["stamp_tax_rate"] = float(stamp_tax_rate)
    if stamp_tax_schedule is not None:
        cfg["stamp_tax_schedule"] = list(stamp_tax_schedule)
    if transfer_fee_rate is not None:
        cfg["transfer_fee_rate"] = float(transfer_fee_rate)
    if lot_size is not None:
        cfg["lot_size"] = lot_size


def get_commission_policy(self: Any) -> Dict[str, Any]:
    """Return the configured commission policy dict."""
    return cast(Dict[str, Any], self._cost_config["commission_policy"])


def set_commission_policy(self: Any, value: Any) -> NoReturn:
    """Reject writes to the read-only commission_policy property."""
    raise AttributeError(
        "commission_policy 是回测配置项，请用 "
        'run_backtest(commission_policy={"type":"percent","value":0.0003}) '
        "或 BacktestConfig 设置，不要写 self.commission_policy。"
    )


def get_commission_rate(self: Any) -> float:
    """Return the percent-strategy commission rate view."""
    policy = self._cost_config["commission_policy"]
    if str(policy.get("type", "percent")).strip().lower() == "percent":
        return float(policy.get("value", 0.0) or 0.0)
    return 0.0


def set_commission_rate(self: Any, value: Any) -> NoReturn:
    """Reject writes to the read-only commission_rate property."""
    raise AttributeError(
        "commission_rate 是回测配置项，请用 run_backtest(commission_rate=0.0003) "
        "或 BacktestConfig 设置，不要写 self.commission_rate。"
    )


def get_min_commission(self: Any) -> float:
    """Return the configured minimum commission."""
    return float(self._cost_config["min_commission"])


def set_min_commission(self: Any, value: Any) -> NoReturn:
    """Reject writes to the read-only min_commission property."""
    raise AttributeError(
        "min_commission 是回测配置项，请用 run_backtest(min_commission=) "
        "或 BacktestConfig 设置，不要写 self.min_commission。"
    )


def get_stamp_tax_rate(self: Any) -> float:
    """Return the stamp tax rate effective for the current bar date."""
    schedule = self._cost_config.get("stamp_tax_schedule") or ()
    now = self.now
    if schedule and now is not None:
        day = now.date()
        rate = None
        for effective, value in schedule:
            if effective <= day:
                rate = float(value)
        return rate if rate is not None else float(schedule[0][1])
    return float(self._cost_config["stamp_tax_rate"])


def set_stamp_tax_rate(self: Any, value: Any) -> NoReturn:
    """Reject writes to the read-only stamp_tax_rate property."""
    raise AttributeError(
        "stamp_tax_rate 是回测配置项，请用 run_backtest(stamp_tax_rate=) "
        "或 BacktestConfig 设置，不要写 self.stamp_tax_rate。"
    )


def get_transfer_fee_rate(self: Any) -> float:
    """Return the configured transfer fee rate."""
    return float(self._cost_config["transfer_fee_rate"])


def set_transfer_fee_rate(self: Any, value: Any) -> NoReturn:
    """Reject writes to the read-only transfer_fee_rate property."""
    raise AttributeError(
        "transfer_fee_rate 是回测配置项，请用 run_backtest(transfer_fee_rate=) "
        "或 BacktestConfig 设置，不要写 self.transfer_fee_rate。"
    )


def get_lot_size(self: Any) -> Any:
    """Return the configured lot size."""
    return self._cost_config["lot_size"]


def set_lot_size(self: Any, value: Any) -> None:
    """Write the lot size back into the strategy cost config."""
    self._cost_config["lot_size"] = value
