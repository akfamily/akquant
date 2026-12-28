# 热启动 (Warm Start) 指南

AKQuant 提供了强大的**热启动 (Warm Start)** 功能，允许你保存回测引擎的当前状态（快照），并在未来某个时间点恢复该状态继续运行。这对于长周期策略的分段回测、滚动训练（Rolling Window）以及模拟实盘环境非常有用。

## 1. 什么是热启动？

在传统的事件驱动回测中，每次运行都是从头开始（Cold Start），所有状态（持仓、资金、指标历史）都需要从零积累。

**热启动**允许你：
1.  **保存 (Snapshot)**: 将引擎的当前内存状态（包括持仓、未成交订单、策略变量、指标状态等）序列化保存到磁盘文件。
2.  **恢复 (Resume)**: 从磁盘文件加载状态，恢复引擎和策略，就像中间没有中断过一样，接着处理新的数据。

## 2. 基本用法

### 2.1 保存快照 (Phase 1)

在第一阶段回测结束时（或在策略逻辑中任意时刻），调用 `save_checkpoint` 保存状态。

```python
from akquant.checkpoint import save_checkpoint

# 运行第一阶段回测
result1 = run_backtest(data=data_phase1, strategy=MyStrategy, ...)

# 保存快照到文件
checkpoint_file = "checkpoint_phase1.pkl"
save_checkpoint(result1.engine, result1.strategy, checkpoint_file, config=result1)
print(f"Snapshot saved to {checkpoint_file}")
```

### 2.2 恢复并继续运行 (Phase 2)

使用 `run_from_checkpoint` 函数从快照恢复，并传入第二阶段的数据。

**注意**：快照保存动态状态（Portfolio, Orders, Strategy Attributes）与已解析的配置（`instrument_specs`、`market_rules`、`broker_profile`、费率与风控配置），续跑时按“显式新配置 > 存档配置 > 默认”恢复合并；`MarketModel` 对象本身不随存档保存（费率等已解析配置从 `resolved_config` 恢复），`pre_trade_checks`、策略运行期参数等仍需在 `run_from_checkpoint` 重新传入。checkpoint schema 当前为 v3（`CHECKPOINT_SCHEMA_VERSION = 3`），v2 及更早或缺少版本头的旧存档读取时抛 `ValueError` 并提示用旧版本 AKQuant 读取或重新运行生成。

```python
import akquant as aq

# 准备第二阶段数据
data_phase2 = ...

config = aq.BacktestConfig(
    strategy_config=aq.StrategyConfig(
        strategy_id="alpha",
        strategies_by_slot={"beta": BetaStrategy},
        strategy_max_order_size={"alpha": 10, "beta": 20},
    )
)

# 从快照恢复并运行
result2 = aq.run_from_checkpoint(
    checkpoint_path="checkpoint_phase1.pkl",
    data=data_phase2,
    symbols="AAPL",  # 你的主要标的
    # 可选：显式传入市场费用配置；不传时沿用存档中的已解析费率
    commission_rate=0.0003,
    stamp_tax_rate=0.001,
    transfer_fee_rate=0.00001,
    config=config,
    default_sellable_after_days=0,  # 非 A 股或强制 T+0；A 股默认 T+1 可省略
)
```

## 3. 策略适配 (关键)

为了支持热启动，你的策略代码需要正确处理**初始化 (Initialization)** 和 **恢复 (Restoration)** 的区别。

### 3.1 生命周期钩子

AKQuant 为策略提供了两个关键的启动钩子：

*   `on_start()`: 无论冷启动还是热启动，**都会调用**。用于通用初始化（如订阅行情）。
*   `on_resume()`: **仅在热启动时**调用（在 `on_start` 之前）。用于恢复特定的连接或资源。函数式入口对应 `on_resume(ctx)`。

### 3.2 避免覆盖状态

最常见的错误是在 `on_start` 中无条件地重新初始化指标，导致从快照恢复的指标状态被覆盖（重置为 0）。

**错误写法 ❌**：

```python
def on_start(self):
    # 错误！如果从快照恢复，self.sma 已经有值了，这里会将其覆盖为新对象
    self.sma = SMA(30)
    self.subscribe(self.symbol)
```

**正确写法 ✅**：

使用 `self.is_restored` 属性判断当前是否为恢复模式。

```python
from functools import partial

import akquant as aq


# 指标工厂必须是模块级函数：快照要序列化策略实例，on_start 里的 lambda 是
# 局部对象，pickle 不了。
def _make_sma(window: int):
    return aq.SMA(window)


class MyStrategy(Strategy):
    def on_start(self):
        # 1. 初始化非持久化状态 (仅在冷启动时)
        if not self.is_restored:
            self.buy_count = 0
            # 初始化其他非持久化状态...
        else:
            self.log("Resumed from snapshot. Indicators retained.")

        # 2. 声明指标 (必须执行，框架据此每根 bar 自动推进)
        #    self.I 内部按 is_restored 短路，不会覆盖快照里已恢复的指标状态，
        #    因此无需包在 if not self.is_restored 分支里。
        self.sma = self.I(factory=partial(_make_sma, 30), name="sma", source="close")

        # 3. 订阅行情 (必须执行，因为连接是临时的)
        self.subscribe(self.symbol)
```

!!! warning "`factory` 不能是 lambda"
    快照会 `pickle` 整个策略实例，而 `on_start` 里写的 `lambda: SMA(30)` 是一个局部
    对象，`pickle` 不了，`save_checkpoint` 会直接失败。热启动场景请一律改成**模块级
    函数 + `functools.partial`**，如上例的 `partial(_make_sma, 30)`。完整可运行写法见
    [21_warm_start_demo.py](https://github.com/akfamily/akquant/blob/main/examples/21_warm_start_demo.py)。

### 3.3 指标持久化

AKQuant 内置的指标（如 `SMA`, `EMA`）已经支持 Pickle 序列化。如果你使用自定义指标或第三方库（如 TA-Lib），请确保它们支持 `pickle`，或者在 `__getstate__` 和 `__setstate__` 中手动处理状态保存。关于自定义指标的完整接入方式，可继续阅读：[自定义指标指南](../guide/custom_indicator.md)。

## 4. 注意事项

1.  **Instrument 需重新注册**：`run_from_checkpoint` 会尝试自动为新数据中的 Symbol 注册默认 Instrument。如果你的策略依赖特定的 `lot_size` 或 `multiplier`，建议在 `on_start` 中手动检查并调用 `self.ctx.engine.add_instrument(...)`。**注意**：若传了 `symbols` 白名单，白名单外的标的连数据都不会被加载，自然也就不会触发默认 Instrument 注册——`symbols` 表示「只跑这些标的」，不在其中的 Symbol 在本次恢复运行里完全不存在。
2.  **费率与规则随存档恢复**：费用设置（`commission_policy` / `commission_rate`、`stamp_tax_rate`、`transfer_fee_rate`、`min_commission`）与 `market_rules` / `broker_profile` 会随 `resolved_config` 保存并在续跑时恢复；显式传入的参数（或 `config.strategy_config`）、显式传入的新 `broker_profile` 优先于存档，未传时沿用存档。不重传配置时，存档里的品种级费用覆盖与滑点也会重新下发到引擎，审计来源标为 `checkpoint`；显式传入新 `broker_profile` 时，模板的全局费率/滑点/量限与品种成本会覆盖存档模板（审计来源标为 `broker_profile`）。品种级 T+1 规则（`sellable_after_days`）会随存档的 `resolved_config["instrument_rules"]`（按品种的完整规格审计结构，见 [Runtime Config 指南](runtime_config.md)）保留并在续跑时沿用；显式传入的 `InstrumentConfig.sellable_after_days` 或预构建 `Instrument.sellable_after_days` 优先于存档，未显式设置时沿用存档规则；存档缺少规则时按市场/资产类别默认解析，旧 `t_plus_one` 字段不再读取。存档里显式关闭的品种级校验开关（tick/数量/涨跌停）续跑默认沿用，显式传入的新配置优先。续跑新增的品种按本次显式默认（`commission_rate` / `min_commission` / `slippage` / `volume_limit_pct` 等）解析，审计与引擎实际一致。
3.  **初始资金显示**：`result2.metrics.initial_cash` 会自动调整为恢复时的资金，确保收益率计算是基于第二阶段的实际起始资金，而不是账户的历史初始资金。
4.  **数据连续性**：确保 Phase 1 的结束时间与 Phase 2 的开始时间是连续的。如果中间有长时间中断，指标计算可能会出现跳跃。
5.  **`get_history()` 连续性**：新版本快照会一并保存并恢复历史缓冲，因此 `run_from_checkpoint` 恢复后，`get_history()`、`get_history_symbols()` 等接口会延续 Phase 1 的历史窗口；正常续跑时不再需要额外手工拼接 lookback 数据。
6.  **运行时配置注入**：可通过 `strategy_runtime_config` 在恢复阶段覆盖错误处理和快照阈值等运行时行为。
7.  **策略级风控状态可恢复**：策略限额、策略现金流、日损基线、回撤峰值、仅平仓激活态等会随快照保存并恢复，便于断点续跑后保持风控行为连续。
8.  **默认时区**：`run_from_checkpoint` 未显式传入 `timezone` 时，默认使用 `Asia/Shanghai`。
9.  **`self.I(factory=...)` 的工厂必须可 `pickle`**：快照会序列化策略实例，局部的 `lambda` 无法 `pickle`。请改用模块级函数 + `functools.partial`。
10. **续跑开始时 `get_order` 查不到存档前的在途单**：`on_resume` / `on_start` 里用 `get_order` 查存档时仍在途的订单返回 `None`（同一时刻 `get_open_orders()` 也返回空列表），从第一根 bar 起恢复可查。不要把这里的 `None` 当成“单已经没了”而重复下单。
11. **`state_provider` 不随存档序列化**：`MarketRulesConfig.state_provider` 是可调用对象，`policy_dict()` / checkpoint 只保存策略字段（`state_provider_strict` 等），不保存函数本身。若第一阶段用了 `state_provider`（如当日涨跌停比例、可卖数量提供器），续跑时必须重新传入 `market_rules=MarketRulesConfig(state_provider=...)`（或 `config.market_rules`）；不传时续跑按 `state_provider=None` 解析，依赖它的动态 `TradeState` 会缺失。
12. **自定义 `price_limit_table` 不随存档序列化**：`MarketRulesConfig.price_limit_table` 同样只保存在内存里，checkpoint 的 `policy_dict()` 只记录 `price_limit_table_version`（默认表有版本号），不保存自定义表对象，重建时固定使用默认 `CNStockPriceLimitTable`。使用自定义涨跌停规则表时，续跑需重新传入 `market_rules=MarketRulesConfig(price_limit_table=...)`；不传时按默认表解析。
13. **实盘 paper 费用由显式参数与 `broker_profile` 决定**：`run_live(..., trading_mode="paper")` 的模拟撮合与回测共用同一套解析，显式 `run_live(commission_rate=..., slippage=...)` 优先于 `broker_profile` 模板，都没有时默认零成本；`broker_profile` 同时参与品种规格解析与策略侧快照。
14. **`BrokerProfile.lot_size` 当前只做回测兜底**：`BrokerProfile.lot_size` 只在回测/续跑中作为未显式设置 `lot_size` 品种的运行级兜底（来源标 `broker_profile`），不会单独下发到撮合层；实盘解析以 `Instrument.lot_size` 为准。

## 5. 完整示例

请参考项目中的 [21_warm_start_demo.py](https://github.com/akfamily/akquant/blob/main/examples/21_warm_start_demo.py) 获取类风格完整示例；如果你使用函数式入口，可直接参考 [56_functional_warm_start_demo.py](https://github.com/akfamily/akquant/blob/main/examples/56_functional_warm_start_demo.py)；如果你还需要验证 `strategies_by_slot` 下多 slot 一起恢复，可参考 [57_functional_multi_slot_warm_start_demo.py](https://github.com/akfamily/akquant/blob/main/examples/57_functional_multi_slot_warm_start_demo.py)。

```python
# 示例摘要
from functools import partial


def _make_sma(window: int):
    return aq.SMA(window)


class MyStrategy(Strategy):
    def on_start(self):
        if not self.is_restored:
            self.buy_count = 0
        self.sma = self.I(factory=partial(_make_sma, 10), name="sma", source="close")

# ... 运行 Phase 1 ...
save_checkpoint(engine, strategy, "checkpoint.pkl", config=result)

# ... 运行 Phase 2 ...
run_from_checkpoint("checkpoint.pkl", data_new, ...)
```

## 5.x 多阶段结果合并 (`merge_results`)

分阶段续跑时，每段 `BacktestResult` 的曲线只覆盖本段。用 `merge_results` 把多段按
时间顺序拼成一条完整曲线，无需手写循环拼接：

```python
import akquant as aq

r1 = aq.run_backtest(data=phase1, strategy=MyStrategy, symbols="X", initial_cash=1e6)
aq.save_checkpoint(r1.engine, r1.strategy, "ckpt.pkl", config=r1)
r2 = aq.run_from_checkpoint("ckpt.pkl", data=phase2, symbols="X")

merged = aq.merge_results(r1, r2)
print(merged.equity_curve)          # 跨两段的完整权益曲线
print(merged.metrics.total_return_pct)
returns = merged.to_quantstats()    # 交给 quantstats 出报告
```

要点：

- 各段须**时间递增、互不重叠**（允许 gap）；重叠会抛 `ValueError`。
- `dedupe_boundary=True`（默认）去除相邻段的边界重复时间戳。
- `drop_expired_instruments=True`（默认）依据 instrument snapshot 的 `expiry_date`
  清理已退市合约持仓，避免长区间资产爆炸。
- `merged.metrics` 为**核心指标子集**（total_return / max_drawdown / sharpe /
  sortino / calmar / win_rate / profit_factor 等），口径对齐单段回测；依赖引擎内部
  态的完整 60 项指标请在单段 `BacktestResult` 上读取。

## 6. 推荐阅读

- `run_from_checkpoint` 参数详情：[API 参考](../reference/api.md#akquantrun_from_checkpoint)
- 恢复阶段运行时覆盖：[Runtime Config 指南](runtime_config.md)
- 多 slot 连续性与策略级风控映射：[多策略指南](multi_strategy_guide.md)
