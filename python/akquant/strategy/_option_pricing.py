"""策略期权访问器的定价辅助.

从 ``strategy/option.py`` 拆出: 常量与纯函数, 包括 ``option_type`` / 到期日
解析、排序键、期限计算、报错文案、:class:`_ContractPricing` 定价结果、隐含波动率
无解诊断与 BAW Greeks 中心差分。
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..option import baw_price as _baw_price
from ..option import black76_price as _black76_price
from ..option import year_fraction as _year_fraction

_FAR_FUTURE = 99991231
#: 默认无风险利率
_DEFAULT_RATE = 0.03
_PRICE_SOURCES = ("last", "mid")
_MODELS = ("black76", "baw")
#: 与定价内核的求解区间、价格容差保持一致(:mod:`akquant.option.pricing`)
_SIGMA_LOW = 1e-6
_SIGMA_HIGH = 5.0
_PRICE_TOL = 1e-8
_GREEK_NAMES = ("delta", "gamma", "vega", "theta", "rho")


def _normalize_option_type(option_type: Optional[str]) -> Optional[str]:
    """把 ``option_type`` 归一为 ``CALL`` / ``PUT``; None 原样返回, 其余报错."""
    if option_type is None:
        return None
    text = str(option_type).strip().upper()
    if text not in ("CALL", "PUT"):
        raise ValueError(f"option_type must be 'CALL' or 'PUT', got {option_type!r}")
    return text


def _expiry_to_date(expiry: int) -> dt.date:
    """把整数 YYYYMMDD 转成日期."""
    value = int(expiry)
    try:
        return dt.date(value // 10000, value // 100 % 100, value % 100)
    except ValueError as exc:
        raise ValueError(f"invalid expiry_date: {expiry!r}") from exc


def _sort_key(snapshot: Any) -> Any:
    """到期日、行权价、认购在前."""
    expiry = snapshot.expiry_date if snapshot.expiry_date is not None else _FAR_FUTURE
    strike = snapshot.strike_price if snapshot.strike_price is not None else 0.0
    return (expiry, strike, 0 if snapshot.option_type == "CALL" else 1)


def _num(value: float) -> str:
    """报错文案里的数值: 保留 6 位小数, 去掉浮点噪声."""
    return str(round(float(value), 6))


def _raw(value: Any) -> str:
    """报错文案里的报价: 没有报价的一侧显示 None."""
    if value is None:
        return "None"
    return _num(float(value))


def _time_to_expiry(expiry: int, now: pd.Timestamp) -> float:
    """当前时刻到到期日 15:00 的年化期限.

    到期时刻的时区取 ``now`` 的时区; ``now`` 为 naive 时按 UTC 处理, 与
    :func:`akquant.option.year_fraction` 的 naive/aware 不混用约定一致。
    """
    day = _expiry_to_date(expiry)
    if now.tzinfo is None:
        now_dt = now.to_pydatetime().replace(tzinfo=dt.timezone.utc)
        tz: Any = dt.timezone.utc
    else:
        now_dt = now.to_pydatetime()
        tz = now.tzinfo
    end = dt.datetime(day.year, day.month, day.day, 15, 0, tzinfo=tz)
    return _year_fraction(now_dt, end)


def _aggregate(reasons: List[str]) -> str:
    """多个合约的报错: 列出前 5 个, 其余汇总为个数."""
    head = "; ".join(reasons[:5])
    if len(reasons) > 5:
        return f"{head}; ... 及其他 {len(reasons) - 5} 个"
    return head


@dataclass(frozen=True)
class _ContractPricing:
    """单个期权合约的定价结果; 算不出时 ``error`` 给出确切原因, 数值为 NaN."""

    symbol: str
    price: float = math.nan
    forward: float = math.nan
    t: float = math.nan
    implied_vol: float = math.nan
    delta: float = math.nan
    gamma: float = math.nan
    vega: float = math.nan
    theta: float = math.nan
    rho: float = math.nan
    error: Optional[str] = None


def _failed(symbol: str, reason: str) -> _ContractPricing:
    """算不出的合约: 只带合约代码与原因."""
    return _ContractPricing(symbol=symbol, error=reason)


def _diagnose(
    price: float,
    forward: float,
    strike: float,
    t: float,
    rate: float,
    option_type: str,
    model: str,
) -> str:
    """隐含波动率无解时的确切原因, 判定条件与定价内核的求解边界一致."""
    call = option_type == "CALL"
    if model == "baw":
        # 美式期权的内在价值是立即行权的收益, 不贴现。
        intrinsic = max((forward - strike) if call else (strike - forward), 0.0)
        if price <= intrinsic + 1e-12:
            return f"价格 {_num(price)} 不高于美式内在价值 {_num(intrinsic)}"
    else:
        disc = math.exp(-rate * t)
        intrinsic = disc * ((forward - strike) if call else (strike - forward))
        intrinsic = max(intrinsic, 0.0)
        if price <= intrinsic + 1e-12:
            return f"价格 {_num(price)} 不高于内在价值 {_num(intrinsic)}"
    price_fn = _black76_price if model == "black76" else _baw_price
    low = float(price_fn(forward, strike, t, rate, _SIGMA_LOW, option_type))
    time_value = price - low
    if time_value < 0:
        return (
            f"价格 {_num(price)} 低于波动率趋零时的理论价 {_num(low)}，隐含波动率无解"
        )
    if time_value <= _PRICE_TOL:
        return (
            f"时间价值 {_num(time_value)} 不超过价格容差 {_PRICE_TOL:g}，隐含波动率无解"
        )
    cap = float(price_fn(forward, strike, t, rate, _SIGMA_HIGH, option_type))
    if price >= cap:
        return (
            f"价格 {_num(price)} 不低于波动率 {_SIGMA_HIGH:g} 时的理论价 "
            f"{_num(cap)}，隐含波动率超出可解范围"
        )
    return "隐含波动率未收敛"


def _baw_greeks(
    forward: np.ndarray,
    strike: np.ndarray,
    t: np.ndarray,
    rate: float,
    sigma: np.ndarray,
    option_type: np.ndarray,
) -> Dict[str, np.ndarray]:
    """BAW 的 Greeks: 对 BAW 价格做中心差分, 口径与 Black-76 内核相同.

    内核没有 BAW 的解析导数; 差分方向与 ``black76_greeks`` 一致: delta/gamma
    对远期价格, vega 对波动率, theta 取自然时间流逝方向(负的 dV/dt), rho 对利率。
    """
    size = len(forward)
    out = {name: np.zeros(size) for name in _GREEK_NAMES}
    for i in range(size):
        f = float(forward[i])
        k = float(strike[i])
        tt = float(t[i])
        s = float(sigma[i])
        kind = str(option_type[i])
        hf = max(abs(f) * 1e-3, 1e-8)
        base = float(_baw_price(f, k, tt, rate, s, kind))
        up = float(_baw_price(f + hf, k, tt, rate, s, kind))
        if f > hf:
            down = float(_baw_price(f - hf, k, tt, rate, s, kind))
            out["delta"][i] = (up - down) / (2.0 * hf)
            out["gamma"][i] = (up - 2.0 * base + down) / (hf * hf)
        else:
            out["delta"][i] = (up - base) / hf
            out["gamma"][i] = math.nan
        hs = max(abs(s) * 1e-3, 1e-8)
        low_s = max(s - hs, 1e-8)
        v_up = float(_baw_price(f, k, tt, rate, s + hs, kind))
        v_down = float(_baw_price(f, k, tt, rate, low_s, kind))
        out["vega"][i] = (v_up - v_down) / ((s + hs) - low_s)
        ht = max(abs(tt) * 1e-3, 1e-8)
        th_up = float(_baw_price(f, k, tt + ht, rate, s, kind))
        th_down = float(_baw_price(f, k, tt - ht, rate, s, kind))
        out["theta"][i] = -(th_up - th_down) / (2.0 * ht)
        hr = 1e-4
        r_up = float(_baw_price(f, k, tt, rate + hr, s, kind))
        r_down = float(_baw_price(f, k, tt, rate - hr, s, kind))
        out["rho"][i] = (r_up - r_down) / (2.0 * hr)
    return out
