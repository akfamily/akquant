# Tick Size 对齐指南

委托价必须是标的最小变动价位（tick size）的整数倍——这是交易所层面的硬约束，
不是 AKQuant 自造的规则。本页说明框架如何校验它、为什么**只校验不自动取整**，
以及如何用品种预设（`CONVERTIBLE_BOND` / `ETF_OPTION`）拿到正确的缺省 tick。

## 1. 为什么框架不自动取整

框架在委托路径上的立场是：**校验，拒单，报出可用价格；绝不悄悄改价**。原因有四层：

1. **回测侧本来就是 reject 语义。** `FuturesMatcher::validate_order`
   （[`src/execution/futures.rs`](https://github.com/akfamily/akquant/blob/main/src/execution/futures.rs)）
   一直是"价格不对齐就拒单"，而不是"round 到最近的合法价再成交"。如果实盘路径
   改成自动取整，同一笔委托就会出现"回测拒单、实盘却按取整后的价格成交"的语义
   分裂——用户在回测里学到的规则，在实盘里不成立。
2. **静默改价是隐性成本。** 用户没算过的价格成交了，滑点从哪来、成本对不对，
   都变得不可审计。报错但不下单，用户能立刻看到问题并自己决定用哪个方向取整；
   静默改价把这个决定权拿走了。
3. **CCXT 的前车之鉴。** CCXT 对接近百家交易所时会按各交易所的 tick/precision
   规则隐式取整下单价格与数量，社区里有相当一批 issue 反映过取整方向、四舍五入
   模式与交易所实际规则不一致，用户既没有主动做这个决定，出问题时也难以定位
   到底是自己的价格错了还是库悄悄改了价。
4. **QuantConnect Lean 的真实事故。** Lean 的价格取整发生在 `RoundPrice`
   / brokerage 模型这一层，会对委托价按 `PriceVariationModel` 自动取整；当某个
   标的的 tick size 元数据缺失时会回退到一个较粗的默认值。已知的一个后果是：
   止损单在自动取整后被挪到了入场价之上，等于这笔仓位实际上没有止损保护。
   AKQuant 把"元数据缺失"和"自动取整"这两个开关都拿掉——tick 缺省值按资产类型
   分流（见第 4 节），且无论如何都不做自动取整，就不会重现这条事故链路。

结论：**AKQuant 只提供取整工具，取整这个动作必须由策略代码显式调用。**

## 2. 怎么取整——`round_to_tick`

策略里最方便的入口是 `Strategy.round_to_tick(symbol, price, direction="nearest")`：
它会从标的的 `instrument` 快照里读 `tick_size`，再委托给底层的
[`akquant.utils.price.round_to_tick`](https://github.com/akfamily/akquant/blob/main/python/akquant/utils/price.py)。

```python
class MyStrategy(Strategy):
    def on_bar(self, bar):
        symbol = bar.symbol
        raw_price = bar.close * 1.001  # 比如按信号算出来的一个"生价"

        # 买单用 "down"：取整后价格不会比你算出来的价格更贵
        buy_price = self.round_to_tick(symbol, raw_price, "down")
        self.buy(symbol, 100, price=buy_price)

        # 卖单用 "up"：取整后价格不会比你算出来的价格更便宜
        sell_price = self.round_to_tick(symbol, raw_price, "up")
        self.sell(symbol, 100, price=sell_price)
```

规则速记：

| `direction` | 取整方式 | 什么时候用 |
|---|---|---|
| `"down"` | 向下取整（`ROUND_FLOOR`） | 买单——不把价格推得比你想付的更高 |
| `"up"` | 向上取整（`ROUND_CEILING`） | 卖单——不把价格推得比你想收的更低 |
| `"nearest"`（默认） | 四舍五入（`ROUND_HALF_UP`） | 只是想展示/记录一个"看起来合理"的价格，不进委托 |

两个边界行为需要知道：

- `symbol` 未在 `instruments_config` / `get_instrument` 里登记时，
  `Strategy.round_to_tick` 会抛 `KeyError`——**不会**偷偷用某个缺省 tick 顶上去
  （猜错 tick 比报错更危险，见第 1 节 Lean 的事故）。
- 底层的 `round_to_tick(price, tick, direction)` 函数在 `tick <= 0` 时原样返回
  `price`（部分柜台/模拟环境会给出 0），`direction` 拼错则抛 `ValueError`。

如果你什么都不做，直接把一个未对齐的价格传给 `buy`/`sell`：

- **实盘**：`python/akquant/gateway/order_submitter.py::_validate_price_tick`
  会在报单前本地拒单，错误信息里同时给出委托价、tick 和两个方向的建议价，例如：

  ```text
  委托价 10.567 不是 000001.SZ 最小变动价位 0.01 的整数倍, 已本地拒单;
  买入可用 10.56, 卖出可用 10.57;
  或调用 self.round_to_tick('000001.SZ', price, 'down'/'up') 自行对齐
  ```

- **回测**：对应的 matcher（股票/基金走 `StockMatcher`，期货走 `FuturesMatcher`）
  会把这笔委托判定为无效并拒单，不会静默成交在别的价格上。

### 浮点尾差不算未对齐

`3.168 + 0.001`、`0.1 + 0.2` 这类算术得到的价格，在浮点数里可能是
`3.1690000000000005`、`0.30000000000000004`。它们与合法价位的偏差远小于一个 tick
（判定容差是 tick 的百万分之一），回测与实盘都按已对齐放行。

实盘报单前，框架会把这类价格落回 tick 网格再发给柜台（`3.1690000000000005` 发出去
是 `3.169`），因为柜台按十进制精确校验，带尾差的价格会被拒。这一步只去掉浮点尾差，
不改变价位，与第 1 节“不自动取整”的立场不冲突；真正未对齐的价格仍然拒单。标的未登记
或 `tick_size <= 0` 时不处理，价格原样发出。

## 3. A 股 tick 速查表

| 品种 | tick size | 依据 |
|---|---|---|
| A 股股票 | 0.01 | 交易所通行规则 |
| ETF / 基金 | 0.001 | 深圳证券交易所交易规则第 3.3.13 条 |
| 债券（含可转债） | 0.001 | 上海证券交易所可转换公司债券交易实施细则第六条；**沪深两市口径一致**，均为 0.001 |
| 沪深 ETF 期权 | 0.0001 | 沪深交易所 ETF 期权合约基本条款 |

> 网上部分资料称上交所可转债 tick 为 0.01，那是 2022 年之前已被替代的旧规则，
> 引用时请以现行细则为准。

## 4. 缺省值规则

`InstrumentConfig` / Rust 侧 `Instrument::new` 在没有显式传 `tick_size` 时，按
`asset_type` 分流缺省值（见
[`src/model/instrument.rs`](https://github.com/akfamily/akquant/blob/main/src/model/instrument.rs)）：

- `AssetType.Fund` → `0.001`
- `AssetType.Option` → `0.0001`
- 其余（`Stock` / `Futures` / ...） → `0.01`

**这不是"猜"出来的兼容行为，而是设计意图**：A 股股票统一 0.01，基金/债券统一
0.001，ETF 期权统一 0.0001，这几条规则是确定的，缺省值就该按它们分流，而不是像
Lean 那样在元数据缺失时统一回退到一个粗粒度的值。

`InstrumentConfig` 还提供两个品种预设，展开后自带正确的 tick（显式传入的字段仍然优先）：

| `asset_type` | 底层类型 | 缺省 tick | 其它缺省值 |
|---|---|---|---|
| `"CONVERTIBLE_BOND"` | FUND | 0.001 | 1 手 10 张、T+0 |
| `"ETF_OPTION"` | OPTION | 0.0001 | 乘数 10000、T+0、中国单腿保证金 |

需要你自己注意的坑：

- **缺省 tick 已按品种分流**：股票 0.01、基金/可转债 0.001、期权 0.0001。若某份
  期权合约的实际 tick 不是 0.0001，请显式传 `tick_size`；`asset_type="ETF_OPTION"`
  预设另外带乘数 10000 与保证金模型。
- **如果 ETF 或可转债被配成 `asset_type="STOCK"`**，缺省 tick 会变成 0.01，与它们
  实际的 0.001 规则不符。ETF 请用 `"FUND"`，可转债请用 `"CONVERTIBLE_BOND"`，否则
  会出现合法委托被误拒，或者（手工价格恰好是 0.01 的整数倍时）悄悄跳过了本该更细的
  校验粒度。

## 5. 关闭校验

Tick 校验默认开启，总开关是 `MarketRulesConfig.enforce_tick_size`；设为 `False` 时全局关闭。关闭粒度：

- 运行级 `MarketRulesConfig.enforce_tick_size=False`：立即关闭所有品种的 tick 校验；全局关闭时品种级开关不能单独打开；
- 运行级 `MarketRulesConfig(enforce_lot_size=False)`：全局关闭数量（整手）校验，股票同样生效；
- 期货前缀规则 `FuturesValidationRule(enforce_tick_size=False)`（`CNFuturesRules.validation_by_symbol_prefix`）：按品种前缀关闭（`CNFuturesRules.enforce_tick_size` 作为表级默认，同样受总开关约束）；
- 品种级 `InstrumentConfig.enforce_tick_size=False`（或预构建 `Instrument(enforce_tick_size=False)`）：解析后随 `Instrument` 下发到撮合层，回测、续跑与实盘 paper 撮合同样按品种生效；全局开启时显式关闭该品种即不校验 tick。`enforce_lot_size` / `enforce_price_limit` 的品种级开关同理；其中显式 `enforce_price_limit=False` 还会抑制涨跌停推导与缺列处理，见 [Runtime Config 指南](runtime_config.md)。

```python
from akquant import BacktestConfig, MarketRulesConfig, StrategyConfig, run_backtest

config = BacktestConfig(
    strategy_config=StrategyConfig(initial_cash=100000.0),
    market_rules=MarketRulesConfig(enforce_tick_size=False),  # 关闭全局 tick 校验
)
```

只关闭某个期货品种前缀：

```python
from akquant import CNFuturesRules, FuturesValidationRule, MarketRulesConfig

market_rules = MarketRulesConfig(
    rule_tables=(
        CNFuturesRules(
            validation_by_symbol_prefix=(
                FuturesValidationRule(symbol_prefix="rb", enforce_tick_size=False),
            ),
        ),
    ),
)
```

本地 paper / replay 撮合读取品种级校验开关（见上）；真实柜台报单前的网关校验 `_validate_price_tick` 目前没有单独的关闭开关，只有在标的未登记、`tick_size <= 0`，或资产类型不是 `STOCK` / `FUND` 时才会跳过校验。

**不建议关闭**，因为：

- 关闭后，未对齐的委托价会被交易所/柜台在下单之后拒绝或按柜台自己的口径处理，
  排障成本从"本地立刻看到一行错误"变成"跑到柜台/交易所那一层才发现"；
- 关闭校验不会让"提交一个不合规的价格"这件事本身消失，只是把发现它的时间点
  推迟、推给了更贵的环节。

## 6. 用 `CONVERTIBLE_BOND` 预设回测可转债

框架目前**没有** `AssetType::Bond`。`asset_type="CONVERTIBLE_BOND"` 会展开成
`AssetType.Fund`，并带上可转债的缺省规则：

- `tick_size=0.001`——沪深口径一致（见第 3 节）
- `sellable_after_days=0`——可转债 T+0，当天买入当天可卖（显式品种规则优先于运行级默认）
- `lot_size=10`——面值 100 元，1 手 = 10 张，下单数量按"张"计，不足 10 张的委托会被拒
- `multiplier=1`——价格按每张计
- 免印花税——`AssetType::Fund` 缺省不收印花税
  （对比 [`src/market/fund.rs`](https://github.com/akfamily/akquant/blob/main/src/market/fund.rs)
  与收印花税的 [`src/market/stock.rs`](https://github.com/akfamily/akquant/blob/main/src/market/stock.rs)），
  这恰好匹配可转债的真实费用结构
- 可转债与 ETF 共用 FUND 费率；如需单独设置，可在 `InstrumentConfig` 上传
  `commission_rate` / `min_commission`，它们会按品种覆盖市场费率

```python
import pandas as pd
from akquant import (
    BacktestConfig,
    InstrumentConfig,
    MarketRulesConfig,
    Strategy,
    StrategyConfig,
    run_backtest,
)

dates = pd.date_range("2024-01-02", periods=5, freq="D")
df = pd.DataFrame(
    {
        "timestamp": dates,
        "open": [100.123, 100.5, 101.2, 100.8, 101.5],
        "high": [100.5, 101.0, 101.5, 101.2, 102.0],
        "low": [99.8, 100.2, 100.5, 100.3, 101.0],
        "close": [100.2, 100.8, 101.0, 100.9, 101.8],
        "volume": [1000] * 5,
        "symbol": "113050.SH",
    }
)


class ConvertibleBondStrategy(Strategy):
    """最小示例：用 CONVERTIBLE_BOND 预设回测可转债，买单显式向下取整."""

    def on_bar(self, bar):
        symbol = bar.symbol
        if self.get_position(symbol) == 0:
            raw_price = bar.close * 1.001  # 故意构造一个未对齐 tick 的价格
            price = self.round_to_tick(symbol, raw_price, "down")
            self.buy(symbol, 10, price=price)  # 1 手 = 10 张


result = run_backtest(
    data=df,
    strategy=ConvertibleBondStrategy,
    show_progress=False,
    config=BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=100000.0),
        instruments_config=[
            InstrumentConfig(symbol="113050.SH", asset_type="CONVERTIBLE_BOND")
        ],
        market_rules=MarketRulesConfig(enforce_tick_size=True),
    ),
)

print(result)
```

### 明确不支持的部分

这个近似**只覆盖了行情撮合和费用结构这一层**，以下可转债特有的业务规则框架
里都没有实现，也不在本计划的范围内：

- **转股**——不能把持仓换成对应股票的仓位
- **回售**——不支持触发条件后按约定价格回售给发行人
- **强赎**——不支持发行人提前赎回
- **上市首日临时停牌**——不支持

另外——**框架的涨跌停拦截（`MarketRulesConfig(enforce_price_limit=True)`，缺省开启）
只读取行情的 `limit_up` / `limit_down` 列，或按内置 A 股股票板块规则表推导比例**，
可转债不在该规则表内，因此交易所规定的 ±20%（首日 ±57.3%/±44.5%，非首日 ±20%）价格
波动限制不会自动生效：行情未给上下限列时按 `price_limit_missing`（缺省 `warn`）告警
并放行，回测里超出该区间的价格只会按 tick 规则校验，不会因为“涨跌停”被拒。需要
模拟可转债涨跌停时，请自行在行情中提供 `limit_up` / `limit_down` 列，或显式设置
`InstrumentConfig.price_limit_pct`。不要因为本节的例子能跑起来，就认为可转债的交易
规则已经被完整建模——它没有。

## 相关链接

- [`round_to_tick` 工具函数](https://github.com/akfamily/akquant/blob/main/python/akquant/utils/price.py)
- [实盘报单前校验](https://github.com/akfamily/akquant/blob/main/python/akquant/gateway/order_submitter.py)
- [回测侧 tick 校验（股票/基金）](https://github.com/akfamily/akquant/blob/main/src/execution/stock.rs)
- [回测侧 tick 校验（期货）](https://github.com/akfamily/akquant/blob/main/src/execution/futures.rs)
- [共享校验 helper](https://github.com/akfamily/akquant/blob/main/src/execution/validation.rs)
- [Broker Capability Matrix 的统一错误规范](broker_capability_matrix.md)
