"""网关报单前价格 tick 校验.

从 ``gateway/order_submitter.py`` 拆出: 委托价是否为最小变动价位整数倍的判定
(容差与 Rust ``execution::validation::is_multiple`` 一致)与本地 tick 校验。
"""

from decimal import Decimal
from typing import Any

from ..utils.price import round_to_tick

# 这几类资产回测/paper 撮合侧真的会做 tick 校验: `execution/stock.rs`
# (STOCK/FUND) 与 `execution/futures.rs`(FUTURES) 都对非 tick 倍数的限价单
# 拒单。`execution/option.rs` 根本不做 tick 校验, 且 `Instrument` 对 Option
# 的缺省 tick 是 0.0001 而 SSE/SZSE ETF 期权实际还分档, crypto/forex 同样
# 没有可信缺省——对这些资产做本地 tick 校验只会误拒回测能成交的单, 且没有
# 软开关可关, 干脆跳过, 交给柜台自己校验。
#
# 注意: `InstrumentSnapshot.asset_type`(`strategy.get_instrument()` 的返回值)
# 是纯 Python dataclass 字段, 类型是大写字符串字面量("STOCK"/"FUND"/
# "OPTION"/"FUTURES", 见 strategy.py::InstrumentAssetTypeName), 并不是
# `Instrument`(Rust pyclass) 构造参数用的 `akquant.AssetType` 枚举——两者是
# 不同的类型, 拿枚举成员去比对字符串永远不相等, 会让这里的校验对谁都不生效。
_TICK_VALIDATED_ASSET_TYPES = frozenset({"STOCK", "FUND", "FUTURES"})


# `is_multiple` 判定容差, 必须与 Rust `execution::validation::is_multiple`
# (src/execution/validation.rs) 逐字一致——见下方 `_is_multiple` 的说明。
_TICK_TOLERANCE = Decimal("0.000001")


def _is_multiple(value: Decimal, step: Decimal) -> bool:
    """判断 ``value`` 是否为 ``step`` 的整数倍, 与 Rust `is_multiple` 同口径.

    两侧校验的是同一个用户输入(Python float 价格), 若判定规则有一丝出入,
    同一笔委托就会出现"回测过、实盘拒"或反之的分裂。这里刻意不用精确取模:
    委托价在 Rust 侧经 `extract_decimal`(`Decimal::from_f64_retain`) 转换,
    保留了 f64 二进制展开的全部有效位, 例如 `0.1+0.2` 的 f64 值并非精确的
    `0.3`。改用"商与最近整数的偏差是否小于 1e-6"来判断对齐, 真正的错位
    (如偏差 0.01 级别)远大于该容差, 不会被放过。
    """
    if step <= 0:
        return True
    quotient = value / step
    nearest = quotient.to_integral_value()
    return abs(quotient - nearest) <= _TICK_TOLERANCE


def _validate_price_tick(
    strategy: Any, symbol: str, price: float | None
) -> float | None:
    """报单前校验委托价是否为最小变动价位的整数倍, 返回应报给柜台的价格.

    与回测口径一致: `FuturesMatcher`/`StockMatcher` 对非对齐价格是 reject 而
    非 round, 实盘若改成"悄悄取整"就会出现同一笔单回测拒、实盘成交的分裂。

    校验(不合规则抛 ``ValueError``)只对 stock/fund 生效(见
    `_TICK_VALIDATED_ASSET_TYPES`); 拿不到 tick(标的未登记 / tick<=0)时
    跳过并原样返回——柜台自己也会校验, 总比让没配 instruments 的用户完全下
    不了单好。

    容差内对齐的价格落回 tick 网格后返回: `_is_multiple` 按 1e-6 容差放行
    `3.1690000000000005` 这类带 f64 尾差的价格, 而柜台/中间件按 Decimal 精确
    取模, 原样发出会被判成不符合最小变动单位。这一步只去掉尾差(偏移不超过
    tick 的百万分之一), 不是取整; 对所有登记了 tick 的品种生效。真正未对齐
    的价格不改: 校验品种拒单, 其余品种原样交给柜台。
    """
    if price is None:
        return None
    try:
        instrument = strategy.get_instrument(symbol)
        tick = float(instrument.tick_size)
    except (KeyError, AttributeError):
        return price
    if tick <= 0:
        return price
    if _is_multiple(Decimal(str(price)), Decimal(str(tick))):
        return round_to_tick(price, tick, "nearest")
    if getattr(instrument, "asset_type", None) not in _TICK_VALIDATED_ASSET_TYPES:
        return price
    raise ValueError(
        f"委托价 {price} 不是 {symbol} 最小变动价位 {tick} 的整数倍, 已本地拒单; "
        f"买入可用 {round_to_tick(price, tick, 'down')}, "
        f"卖出可用 {round_to_tick(price, tick, 'up')}; "
        f"或调用 self.round_to_tick('{symbol}', price, 'down'/'up') 自行对齐"
    )
