"""akquant.option 的独立数值核对.

期望值取自闭式公式手算的字面量, 或本文件另行实现的参考公式, 不引用被测函数生成.
"""

import math

import pytest
from akquant.option import (
    baw_price,
    black76_greeks,
    black76_price,
    implied_forward,
    implied_vol,
    parse_option_symbol,
)


def _ncdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _ref(f: float, k: float, t: float, r: float, s: float, call: bool) -> float:
    """按 Black-76 闭式公式另行实现的参考价格."""
    sd = s * math.sqrt(t)
    d1 = (math.log(f / k) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    df = math.exp(-r * t)
    if call:
        return df * (f * _ncdf(d1) - k * _ncdf(d2))
    return df * (k * _ncdf(-d2) - f * _ncdf(-d1))


def test_hull_atm_closed_form() -> None:
    """Hull 例题平值闭式 df*F*(2N(sd/2)-1) 的手算字面量, 教材值约 1.12."""
    got = black76_price(20.0, 20.0, 4 / 12, 0.09, 0.25, "PUT")
    assert got == pytest.approx(1.1166414565589444, abs=1e-12)
    assert got == pytest.approx(1.12, abs=0.005)


def test_price_literals() -> None:
    """F=3000, K=3100, T=0.25, r=2%, σ=22% 的认购、认沽价格字面量."""
    call = black76_price(3000.0, 3100.0, 0.25, 0.02, 0.22, "C")
    put = black76_price(3000.0, 3100.0, 0.25, 0.02, 0.22, "P")
    assert call == pytest.approx(89.22377780951221, abs=1e-8)
    assert put == pytest.approx(188.72502572878022, abs=1e-8)


@pytest.mark.parametrize("r", [0.0, 0.02, -0.01])
def test_put_call_parity_including_negative_rate(r: float) -> None:
    """C - P = exp(-rT)(F - K), 含零利率与负利率."""
    f, k, t, s = 100.0, 60.0, 2.0, 0.5
    lhs = black76_price(f, k, t, r, s, "C") - black76_price(f, k, t, r, s, "P")
    assert lhs == pytest.approx(math.exp(-r * t) * (f - k), abs=1e-9)


@pytest.mark.parametrize("call", [True, False])
@pytest.mark.parametrize(
    "f, k, t, r, s",
    [
        (3000.0, 3100.0, 0.25, 0.02, 0.22),
        (100.0, 60.0, 2.0, 0.05, 0.5),
        (5000.0, 5000.0, 1.0, -0.01, 0.35),
    ],
)
def test_greeks_match_reference_finite_differences(
    f: float, k: float, t: float, r: float, s: float, call: bool
) -> None:
    """Greeks 对本文件参考价格的中心差分."""
    g = black76_greeks(f, k, t, r, s, "C" if call else "P")
    h, ds, dt, dr = 1e-4 * f, 1e-5, 1e-5, 1e-6
    p0 = _ref(f, k, t, r, s, call)
    fd = {
        "delta": (_ref(f + h, k, t, r, s, call) - _ref(f - h, k, t, r, s, call))
        / (2 * h),
        "gamma": (
            _ref(f + h, k, t, r, s, call) - 2 * p0 + _ref(f - h, k, t, r, s, call)
        )
        / (h * h),
        "vega": (_ref(f, k, t, r, s + ds, call) - _ref(f, k, t, r, s - ds, call))
        / (2 * ds),
        "theta": -(_ref(f, k, t + dt, r, s, call) - _ref(f, k, t - dt, r, s, call))
        / (2 * dt),
        "rho": (_ref(f, k, t, r + dr, s, call) - _ref(f, k, t, r - dr, s, call))
        / (2 * dr),
    }
    for name, want in fd.items():
        assert g[name] == pytest.approx(want, rel=2e-4, abs=1e-9), name


@pytest.mark.parametrize(
    "f, k, t, r, s, call",
    [
        (100.0, 100.0, 0.5, 0.03, 0.25, True),
        (3000.0, 2200.0, 10 / 365, 0.02, 0.4, True),
        (3000.0, 4000.0, 20 / 365, 0.02, 0.3, False),
        (3000.0, 3600.0, 30 / 365, 0.02, 0.35, True),
        (3000.0, 2300.0, 30 / 365, 0.02, 0.35, False),
        (100.0, 100.0, 1.0, 0.02, 0.01, True),
        (100.0, 100.0, 1.0, 0.02, 3.0, True),
        (100.0, 100.0, 1 / 365 / 24, 0.02, 0.2, True),
        (100.0, 105.0, 0.5, -0.01, 0.2, False),
    ],
)
def test_implied_vol_round_trip_with_reference_price(
    f: float, k: float, t: float, r: float, s: float, call: bool
) -> None:
    """用参考价格反推, 含深度实值、深度虚值、vega 极小与负利率."""
    iv = implied_vol(_ref(f, k, t, r, s, call), f, k, t, r, "C" if call else "P")
    assert iv == pytest.approx(s, abs=1e-5)


def test_implied_vol_nan_boundaries() -> None:
    """无解、不合法输入一律返回 nan."""
    f, k, t, r = 3000.0, 3100.0, 0.25, 0.02
    df = math.exp(-r * t)
    cases = [
        (df * 200.0 - 1.0, 3300.0, k, t),  # 低于内在价值
        (df * 200.0, 3300.0, k, t),  # 恰为内在价值
        (10.0, f, k, 0.0),
        (10.0, f, k, -1.0),
        (0.0, f, k, t),
        (-1.0, f, k, t),
        (float("nan"), f, k, t),
        (float("inf"), f, k, t),
        (_ref(f, k, t, r, 6.0, True), f, k, t),  # 超过 σ=500% 的价格
        (10.0, 0.0, k, t),
        (10.0, f, 0.0, t),
        (df * f, f, k, t),  # 认购价不可能达到 df*F
    ]
    for price, fwd, strike, tt in cases:
        assert math.isnan(implied_vol(price, fwd, strike, tt, r, "C")), price


@pytest.mark.parametrize(
    "f, k, t, r, s, kind, want",
    [
        # 以下字面量来自另行实现的二分法求临界价格的 BAW
        (100.0, 90.0, 1.0, 0.10, 0.25, "P", 4.940494747390931),
        (100.0, 100.0, 2.0, 0.05, 0.4, "C", 20.90198316090123),
        (3000.0, 3100.0, 0.25, 0.02, 0.22, "P", 188.88374456084762),
        (3000.0, 3600.0, 1.0, 0.04, 0.35, "C", 212.25714497649204),
    ],
)
def test_baw_matches_independent_bisection_solver(
    f: float, k: float, t: float, r: float, s: float, kind: str, want: float
) -> None:
    """BAW 与独立实现一致(1e-7 相对); 与二叉树相差 1%～1.6% 是近似本身的误差."""
    assert baw_price(f, k, t, r, s, kind) == pytest.approx(want, rel=1e-7)


@pytest.mark.parametrize("r", [0.0, -0.02])
@pytest.mark.parametrize("kind", ["C", "P"])
def test_baw_has_no_early_exercise_premium_without_positive_rate(
    r: float, kind: str
) -> None:
    """r<=0 时美式期货期权等于 max(欧式价, 内在价值)."""
    for f, k, t, s in [(3000.0, 3100.0, 0.25, 0.22), (3000.0, 2500.0, 0.5, 0.3)]:
        euro = _ref(f, k, t, r, s, kind == "C")
        intrinsic = max(f - k, 0.0) if kind == "C" else max(k - f, 0.0)
        got = baw_price(f, k, t, r, s, kind)
        assert got == pytest.approx(max(euro, intrinsic), abs=1e-9)


def test_degenerate_inputs() -> None:
    """t<=0、sigma<=0 的退化口径: 贴现内在价值, delta 为 ±贴现因子或 0."""
    df = math.exp(-0.02 * 0.5)
    assert black76_price(3200.0, 3100.0, 0.0, 0.02, 0.2, "C") == 100.0
    assert black76_price(3000.0, 3100.0, 0.0, 0.02, 0.2, "C") == 0.0
    got = black76_price(3000.0, 3100.0, -1.0, 0.02, 0.2, "P")
    assert got == pytest.approx(math.exp(0.02) * 100.0, abs=1e-9)
    assert black76_price(3200.0, 3100.0, 0.5, 0.02, 0.0, "C") == pytest.approx(
        df * 100.0, abs=1e-9
    )
    assert black76_price(3200.0, 3100.0, 0.5, 0.02, -0.2, "P") == 0.0
    g = black76_greeks(3200.0, 3100.0, 0.5, 0.02, 0.0, "C")
    assert g["delta"] == pytest.approx(df, abs=1e-12) and g["gamma"] == 0.0
    assert black76_greeks(3000.0, 3100.0, 0.0, 0.02, 0.2, "P")["delta"] == -1.0
    assert baw_price(3200.0, 3100.0, 0.0, 0.02, 0.2, "C") == 100.0
    assert baw_price(3000.0, 3100.0, 0.5, 0.02, 0.0, "P") == pytest.approx(100.0)


@pytest.mark.parametrize(
    "k, days, s",
    [
        (1800.0, 7, 0.6),
        (2000.0, 5, 0.6),
        (2000.0, 10, 0.4),
        (2200.0, 3, 0.6),
        (2200.0, 7, 0.4),
        (2400.0, 10, 0.25),
        (2600.0, 10, 0.15),
    ],
)
def test_implied_vol_converges_on_vol_step_for_tiny_vega(
    k: float, days: int, s: float
) -> None:
    """深度实值且 vega 极小的认购须按波动率步长收敛."""
    f, t, r = 3000.0, days / 365, 0.02
    iv = implied_vol(_ref(f, k, t, r, s, True), f, k, t, r, "C")
    assert iv == pytest.approx(s, abs=1e-6)


@pytest.mark.parametrize("idx", range(5))
def test_nan_input_gives_nan_price_and_greeks(idx: int) -> None:
    """任一输入为 NaN 时价格与五个 Greeks 都是 NaN."""
    args = [3000.0, 3100.0, 0.25, 0.02, 0.22]
    args[idx] = float("nan")
    f, k, t, r, s = args
    for kind in ("C", "P"):
        assert math.isnan(black76_price(f, k, t, r, s, kind))
        greeks = black76_greeks(f, k, t, r, s, kind)
        assert all(math.isnan(v) for v in greeks.values())


@pytest.mark.parametrize(
    "name, want",
    [
        ("CALL", 89.22377780951221),
        ("call", 89.22377780951221),
        ("Call", 89.22377780951221),
        ("C", 89.22377780951221),
        ("c", 89.22377780951221),
        ("PUT", 188.72502572878022),
        ("put", 188.72502572878022),
        ("Put", 188.72502572878022),
        ("P", 188.72502572878022),
        ("p", 188.72502572878022),
    ],
)
def test_option_type_spellings(name: str, want: float) -> None:
    """全称与大小写写法对独立字面量."""
    got = black76_price(3000.0, 3100.0, 0.25, 0.02, 0.22, name)
    assert got == pytest.approx(want, abs=1e-8)
    assert want == pytest.approx(
        _ref(3000.0, 3100.0, 0.25, 0.02, 0.22, name[0] in "Cc")
    )


def test_implied_forward_picks_smallest_call_put_gap() -> None:
    """远离平值的行权价报价有噪声时, 仍取认购认沽价差最小的行权价."""
    f, t, r = 3987.5, 0.25, 0.02
    strikes = [3800.0, 3850.0, 3900.0, 3950.0, 4000.0, 4050.0, 4100.0]
    calls = [_ref(f, k, t, r, 0.2, True) for k in strikes]
    puts = [_ref(f, k, t, r, 0.2, False) for k in strikes]
    calls[0] += 50.0
    got = implied_forward(strikes, calls, puts, t, r)
    assert got == pytest.approx(f, abs=1e-9)


def test_implied_forward_skips_non_positive_prices() -> None:
    """认购价或认沽价不大于 0 的行权价不参与, 全部排除时报错."""
    t, r = 0.25, 0.02
    got = implied_forward([3000.0, 4000.0], [0.0, 20.0], [0.5, 30.0], t, r)
    assert got == pytest.approx(4000.0 + math.exp(r * t) * -10.0, abs=1e-9)
    with pytest.raises(ValueError):
        implied_forward([3000.0, 4000.0], [0.0, 5.0], [1.0, 0.0], t, r)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
@pytest.mark.parametrize("model", ["black76", "baw"])
def test_implied_vol_rejects_invalid_max_iter(bad: object, model: str) -> None:
    """max_iter 必须是正整数."""
    with pytest.raises(ValueError, match="max_iter"):
        implied_vol(
            10.0,
            3000.0,
            3100.0,
            0.25,
            0.02,
            "C",
            model=model,  # type: ignore[arg-type]
            max_iter=bad,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("symbol", ["a2701-C-0", "SR701C0", "cu2612P0"])
def test_parse_option_symbol_rejects_non_positive_strike(symbol: str) -> None:
    """行权价不大于 0 的代码无法解析."""
    assert parse_option_symbol(symbol) is None
