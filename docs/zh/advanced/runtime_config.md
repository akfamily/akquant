# Runtime Config 指南

本文介绍如何在回测与实盘的入口侧控制策略运行时行为，而无需修改策略类代码。

## 1. 解决什么问题

通过 `strategy_runtime_config`，可以在调用处注入运行时开关：

- 错误处理模式（`error_mode`）
- 账户更新阈值（`portfolio_update_eps`）
- 兼容模式开关（`re_raise_on_error`）

该能力同时支持：

- `run_backtest(...)`
- `run_from_checkpoint(...)`
- `run_live(...)`

## 2. 基础用法

```python
from akquant import StrategyRuntimeConfig, run_backtest

result = run_backtest(
    data=data,
    strategy=MyStrategy,
    strategy_runtime_config=StrategyRuntimeConfig(
        error_mode="continue",
        portfolio_update_eps=1.0,
    ),
)
```

也可以直接传 `dict`：

```python
result = run_backtest(
    data=data,
    strategy=MyStrategy,
    strategy_runtime_config={"error_mode": "continue"},
)
```

## 3. 参数行为对照表

| 字段 | 类型 | 默认值 | 常见用途 | 非法输入行为 |
|---|---|---|---|---|
| `error_mode` | `"raise" \| "continue" \| "legacy"` | `"raise"` | 控制用户回调异常处理策略 | 抛出 `ValueError` |
| `portfolio_update_eps` | `float`（`>= 0`） | `0.0` | 过滤微小资产波动噪声 | 抛出 `ValueError` |
| `re_raise_on_error` | `bool` | `True` | 在 `error_mode="legacy"` 下作为兼容兜底 | 按 `bool` 规则转换 |

## 4. 冲突优先级

当策略侧配置与外部配置冲突时，由 `runtime_config_override` 决定：

- `runtime_config_override=True`（默认）：应用外部配置
- `runtime_config_override=False`：保留策略侧配置

同一策略实例、同一冲突内容的告警会自动去重。

## 5. 常见误用与排障

- `strategy_runtime_config` 传入未知字段会快速失败，并给出字段级错误。
- `portfolio_update_eps` 传负值会触发校验错误。
- 同一策略实例重复运行时，相同冲突告警可能只出现一次，这是去重行为。
- 当 `runtime_config_override=False` 时，即使传入外部配置也不会覆盖策略侧配置。

## 6. 热启动注入

从快照恢复时也可以覆盖运行时行为：

```python
result = run_from_checkpoint(
    checkpoint_path="snapshot.pkl",
    data=new_data,
    symbols="TEST",
    strategy_runtime_config={"error_mode": "continue"},
)
```

冲突处理规则与 `run_backtest` 完全一致。

## 7. 实盘下发（run_live）

`run_live(...)` 接受与 `run_backtest(...)` 同名的两个参数，配置会下发到主策略**与每个槽位子策略**：

```python
from akquant import StrategyRuntimeConfig
from akquant.live import run_live

run_live(
    strategy_cls=MyStrategy,
    instruments=instruments,
    broker="ctp",
    strategy_runtime_config=StrategyRuntimeConfig(error_mode="continue"),
)
```

典型用途是同一份策略代码在两侧用不同容错口径——回测用 `error_mode="raise"` 让问题尽早暴露，实盘用 `"continue"` 避免单个回调异常中断交易：

```python
run_backtest(data=data, strategy=MyStrategy,
             strategy_runtime_config={"error_mode": "raise"})
run_live(strategy_cls=MyStrategy, instruments=instruments, broker="ctp",
         gateway_options=ctp_options,
         strategy_runtime_config={"error_mode": "continue"})
```

一点与回测的差异需要注意：

- **不传就完全不动**。策略内部自己写的 `self.runtime_config` 在实盘本来就生效（消费点直读该属性，与运行模式无关），不传该参数时它保持原样。

冲突检测、告警去重与 `runtime_config_override` 的语义与回测共用同一套实现，行为逐字一致。

## 8. 端到端示例

可直接运行：

- [22_strategy_runtime_config_demo.py](https://github.com/akfamily/akquant/blob/main/examples/22_strategy_runtime_config_demo.py)
- [44_strategy_source_loader_demo.py](https://github.com/akfamily/akquant/blob/main/examples/44_strategy_source_loader_demo.py)
- [69_live_runtime_config_dispatch_demo.py](https://github.com/akfamily/akquant/blob/main/examples/69_live_runtime_config_dispatch_demo.py)：实盘下发，含槽位子策略与 `runtime_config_override=False`（走 `broker="replay"`，无需连接柜台）

另见：[热启动指南](warm_start.md)。

预期输出标记（22 号）：

- `scenario1_done`
- `scenario2_exception=...`
- `scenario3_done`

预期输出标记（69 号）：

- `scenario1_done bars_seen=3` —— 实盘 `error_mode="continue"` 吞掉每根 bar 的异常，会话跑完
- `scenario2_exception=RuntimeError: ...` —— 同一策略在回测 `error_mode="raise"` 下第一根 bar 就抛出
- `slot on_start error_mode=continue` —— 配置确实下发到了槽位子策略
- `scenario4_kept=continue` —— `runtime_config_override=False` 保留了策略自设值

## 9. 故障速查清单

| 现象 / 错误信息 | 常见原因 | 快速修复 |
|---|---|---|
| `strategy_runtime_config contains unknown fields: ...` | 注入字典包含未知字段 | 删除未支持字段，仅保留文档中的字段名 |
| `invalid strategy_runtime_config: portfolio_update_eps must be >= 0` | `portfolio_update_eps` 传了负值 | 将 `portfolio_update_eps` 设置为 `0` 或正数 |
| 传了 runtime 配置但策略行为没变化 | 启用了 `runtime_config_override=False` | 改为 `runtime_config_override=True` 或移除该参数 |
| 冲突告警只出现一次 | 告警按“同一策略实例 + 同一冲突内容”去重 | 这是预期行为；如需重复观察可新建策略实例 |
| 热启动后仍抛出回调异常 | 恢复后的策略配置生效，外部覆盖未应用 | 传入 `strategy_runtime_config={"error_mode": "continue"}` 且确保 `runtime_config_override=True` |

## 10. 动态策略加载（strategy_source / strategy_loader）

`run_backtest(...)` 支持在调用时通过策略源码动态加载策略：

- `strategy_source`：策略输入，支持文件路径（`str` / `PathLike`）或 `bytes`
- `strategy_loader`：加载器名称，默认 `python_plain`
- `strategy_loader_options`：加载器参数字典

默认加载器：

- `python_plain`：从本地 Python 文件加载策略
- `encrypted_external`：通过外部回调解密并返回策略对象

### 10.1 python_plain 示例

```python
result = run_backtest(
    data=data,
    strategy=None,
    strategy_source="my_strategy.py",
    strategy_loader="python_plain",
    strategy_loader_options={"strategy_attr": "MyStrategy"},
)
```

### 10.2 encrypted_external 示例

```python
def decrypt_and_load(source, options):
    ...
    return MyStrategy

result = run_backtest(
    data=data,
    strategy=None,
    strategy_source=b"...encrypted-bytes...",
    strategy_loader="encrypted_external",
    strategy_loader_options={"decrypt_and_load": decrypt_and_load},
)
```

### 10.3 与 run_from_checkpoint 的关系

`run_from_checkpoint(...)` 当前从 checkpoint 恢复策略实例，不会通过
`strategy_source` / `strategy_loader` 重新加载策略实现。

## 11. broker_profile 选择建议

`run_backtest(..., broker_profile=...)` 可快速注入一组费率/滑点/手数默认值，适合在“参数还未完全定稿”阶段快速对齐不同执行风格。

优先级规则：

- 显式参数优先于 `broker_profile` 模板值
- 模板值优先于系统默认值

| 模板名 | 推荐场景 | 主要特征 | 典型风险 |
|---|---|---|---|
| `cn_stock_standard` | A 股常规仿真、普通账户的常见费率口径 | 默认佣金 + 印花税 + 过户费 + 最小佣金 + 百股一手 | 对极端冲击成本刻画偏保守 |
| `cn_stock_t1_low_fee` | 低费率账户压力测试、策略净值敏感性分析 | 更低佣金/过户费、较低最小佣金 | 可能高估高换手策略净收益 |
| `cn_stock_sim_high_slippage` | 盘中冲击/流动性压力场景、稳健性回归 | 较高滑点、较保守成交约束 | 可能低估低冲击策略表现 |

模板参数明细（当前内置值）：

| 模板名 | commission_rate | stamp_tax_rate | transfer_fee_rate | min_commission | slippage | volume_limit_pct | lot_size |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cn_stock_standard` | 0.0003 | 0.0005 | 0.00001 | 5.0 | 0.0002 | 0.2 | 100 |
| `cn_stock_t1_low_fee` | 0.0002 | 0.0005 | 0.000005 | 3.0 | 0.0001 | 0.25 | 100 |
| `cn_stock_sim_high_slippage` | 0.0003 | 0.0005 | 0.00001 | 5.0 | 0.001 | 0.1 | 100 |

> 印花税按每笔卖出的成交日查时间表 `aq.CN_STOCK_STAMP_TAX_SCHEDULE`：2023-08-28 之前 0.1%，当日起 0.05%，跨这一天的回测不用再手工分段；时间表从 2008-09-19（改为卖出单边）起，更早的成交按 0.1% 卖出单边计，不模拟当年的双边征收。显式传 `stamp_tax_rate` 时全程用该固定税率、不查表；自定义时间表传 `stamp_tax_schedule=[(生效日, 税率), ...]`（不能与 `stamp_tax_rate` 同时传）。三个模板只负责费率与执行成本，不含交易制度；CN 市场（显式 `market="CN"`、`.SH`/`.SZ`/`.BJ` 后缀，或中国时区兜底） 的 STOCK/FUND 默认 T+1，HK/US/OTHER 与期货/期权默认 T+0。可用 `InstrumentConfig.sellable_after_days` 按品种覆盖（0=T+0，1=T+1），或用 `run_backtest(default_sellable_after_days=0)` 覆盖整次运行的默认值；同一次回测可混合 T+0 与 T+1。
>
> 0.3.74 起 `cn_stock_t1_low_fee` 的 `volume_limit_pct=0.25` 才真正生效（此前因默认值判断被跳过）；`cn_stock_standard`（0.2）与 `cn_stock_sim_high_slippage`（0.1）被截断的成交量也改为按 `lot_size` 向下取整到整手。


快速示例：

```python
result = run_backtest(
    data=data,
    strategy=MyStrategy,
    symbols="000001.SZ",
    broker_profile="cn_stock_t1_low_fee",
    show_progress=False,
)
```

如果你已有明确的券商实盘参数，建议直接显式传入 `commission_rate`、`slippage`、`lot_size` 等字段，作为最终基线。

## 12. MarketRulesConfig 与 BrokerProfile

`run_backtest`、`run_from_checkpoint` 与 `run_live` 都接受两个运行级配置参数：

- `market_rules=MarketRulesConfig(...)`：市场制度规则（tick/数量校验开关、涨跌停拦截、交易日状态、规则表）；
- `broker_profile=...`：券商成本/执行模板（内置模板名或 `BrokerProfile` 对象）。

`BacktestConfig` 上也有同名的 `market_rules` 与 `broker_profile` 字段，显式函数参数优先于 `config` 上的值。`broker_profile` 只接受内置模板名或 `BrokerProfile` 对象，传字典会抛 `TypeError`。

### 12.1 `MarketRulesConfig`

| 字段 | 缺省值 | 说明 |
|---|---|---|
| `enforce_tick_size` | `True` | 委托价 tick 对齐校验总开关 |
| `enforce_lot_size` | `True` | 数量（手数、最低量、步长）校验总开关 |
| `enforce_price_limit` | `True` | 涨跌停撮合拦截总开关 |
| `price_limit_mode` | `"strict"` | `"strict"` 触板即拦（RQAlpha 口径）；`"one_word"` 只在整根 bar 贴板时才拦 |
| `price_limit_missing` | `"warn"` | CN 品种既无涨跌停列也推不出比例时：`"allow"` 静默放行，`"warn"` 告警并放行，`"error"` 抛 `ValueError` |
| `limit_up_key` / `limit_down_key` | `"limit_up"` / `"limit_down"` | 行情 DataFrame 里涨跌停价列的列名，随 bar 进入 `Bar.extra` |
| `slippage_price_bounds` | `"limit_only"` | `"limit_only"` 只受涨跌停板约束；`"bar_hl"` 把含滑点成交价钳在当根 `[最低价, 最高价]` 内 |
| `state_provider` | `None` | `fn(symbol, timestamp) -> TradeState \| None`，按交易日提供停牌、风险警示等状态 |
| `state_provider_strict` | `False` | `state_provider` 返回 `None`（或未配置）时是否视为不可交易 |
| `rule_tables` | `()` | 规则表元组；内置可选 `CNStockRules()`、`CNFuturesRules(...)`、`CNOptionsRules(...)`，也可传自定义表（实现 `resolve_rule(symbol, timestamp)` 与/或 `resolve_trade_state(symbol, timestamp)`） |
| `price_limit_table` | `CNStockPriceLimitTable()` | 按板块与生效日期查涨跌幅比例的规则表，可替换为自定义表 |

说明：

- `rule_tables` 缺省为空：**不开启**分板块申报数量规则，数量校验回落到 `lot_size` 整除；需要分板块最低量与步长时显式加入 `CNStockRules()`。
- 期货品种前缀模板、前缀费率与前缀校验开关都放在 `CNFuturesRules(...)`（字段 `instrument_templates_by_symbol_prefix`、`fee_by_symbol_prefix`、`validation_by_symbol_prefix`，以及全局 `enforce_tick_size` / `enforce_lot_size` / `use_china_futures_market`）。表级 `enforce_tick_size` / `enforce_lot_size` 作为期货品种校验开关的默认值参与品种解析（优先级低于显式 `InstrumentConfig` 与模板/前缀规则）。
- 期权按张费率放在 `CNOptionsRules(...)`（`commission_per_contract` 等四项费用、`fee_by_symbol_prefix`、`sell_open_exempt`、`use_china_market`），前缀覆盖条目为 `OptionsFeeRule(...)`。
- 全局 `enforce_*` 开关是上限：全局关闭时品种级开关不能单独打开；全局开启时可用 `InstrumentConfig.enforce_*` 按品种关闭。运行级与品种级开关共同决定撮合：解析器把每个品种的 `enforce_tick_size` / `enforce_lot_size` / `enforce_price_limit` 写入 `trading.validation`，板块写入 `identity.board`，再随 `Instrument` 下发到回测、续跑与实盘 paper 撮合层，撮合按品种读取这些开关（tick 校验、数量校验与涨跌停拦截均如此）。期货校验开关优先级为：显式 `InstrumentConfig` > `FuturesInstrumentTemplate` / `FuturesValidationRule` > `CNFuturesRules.enforce_*` 表级默认 > `True`，再与运行级总开关取与（该优先级仅适用于 tick/数量开关 `enforce_tick_size` / `enforce_lot_size`，不适用于 `enforce_price_limit`）。实盘 `run_live` 用同一解析器生成品种规格（数量规则、交易日状态、期权元数据与策略侧快照），并把解析后的校验开关写入本地撮合（`paper` / `replay`）使用的 `Instrument`；真实柜台报单前的网关校验按网关自身规则执行。

### 12.2 `BrokerProfile`

| 字段 | 说明 |
|---|---|
| `name` | 模板名（必填，非空字符串） |
| `commission_rate` | 佣金率 |
| `stamp_tax_rate` | 印花税率（固定值，卖出单边） |
| `transfer_fee_rate` | 过户费率 |
| `stamp_tax_schedule` | 印花税时间表 `((生效日, 税率), ...)`；与 `stamp_tax_rate` 同时给出时以时间表为准 |
| `min_commission` | 单笔最低佣金 |
| `slippage` | 滑点策略字典，写法同 `run_backtest(slippage=...)` |
| `volume_limit_pct` | 成交量限制比例 |
| `lot_size` | 每手数量 |

模板只提供成本与执行默认值，不携带交易制度规则；显式参数优先于模板值。自定义模板可直接构造 `BrokerProfile(name="my_broker", commission_rate=0.0002, ...)` 传入。`BrokerProfile.lot_size` 目前只在回测/续跑中作为未显式设置 `lot_size` 品种的运行级兜底（解析来源标 `broker_profile`）；实盘解析不使用该字段（以 `Instrument.lot_size` 为准），也不会单独下发到撮合层。实盘 paper 撮合与回测、续跑共用同一套执行参数解析（`resolve_execution_params`）：显式 `run_live(commission_rate=..., slippage=...)` 等参数优先，其次取显式 `broker_profile` 模板、`strategy_config`，都没有时默认零成本；`broker_profile` 同时参与实盘品种规格解析与策略侧快照。

### 12.3 常用组合

```python
from akquant import (
    CNStockRules,
    MarketRulesConfig,
    run_backtest,
)

result = run_backtest(
    data=data,
    strategy=MyStrategy,
    symbols="688001.SH",
    market_rules=MarketRulesConfig(
        rule_tables=(CNStockRules(),),
        enforce_price_limit=True,
        price_limit_missing="error",
    ),
    broker_profile="cn_stock_standard",
)
```

## 13. A 股分板块数量规则、交易状态与涨跌停拦截

> **分板块申报数量**：`broker_profile` 的 `lot_size=100` 只表达“100 股一手”。如需按板块区分最低买入量与递增单位，在 `run_backtest` / `run_live` / `run_from_checkpoint` 传 `market_rules=MarketRulesConfig(rule_tables=(CNStockRules(),))`：沪深主板、创业板 100 股起、步长 100；科创板（688/689）200 股起、步长 1；北交所（920 及旧 4/8 开头）100 股起、步长 1。默认 `rule_tables=()` 不开启数量规则，需要显式加入 `CNStockRules()`。也可在 `InstrumentConfig` 上直接设置 `min_quantity` / `quantity_step`（显式配置优先于规则表）。减仓卖出（`auto` / `close`）不受最低买入量约束；零股卖出可一次卖出全部零股余额，使剩余持仓为 0 或整手（如持仓 179 股可卖 79 股、100 股或 179 股），可用持仓未知时交给柜台裁决。显式开仓卖单（`position_effect="open"` / `short`）与买入同一严格口径校验最低量与步长。不启用规则表且未设置数量字段时保持旧的 `lot_size` 整除校验。

> **按交易日的交易状态**：停牌、风险警示等随交易日变化的状态由数据侧提供。传入 `MarketRulesConfig(state_provider=fn)`，其中 `fn(symbol, timestamp) -> TradeState`（`timestamp` 为下单时的行情时间，无则 `None`），返回 `TradeState(tradeable=False, reason=...)` 时该日新申报在预检阶段被拒单并归类为 `Trade State`；返回 `None` 时非严格模式放行，`state_provider_strict=True` 视为不可交易。框架不内置历史 ST 名录或停复牌时间表。`run_backtest`、`run_live` 与续跑 `run_from_checkpoint(market_rules=...)` 均按同一协议校验。

> **与涨跌停拦截联动**：`MarketRulesConfig(enforce_price_limit=True)` 缺省开启。行情（DataFrame 或 `{symbol: DataFrame}` 输入）缺少 `limit_up` / `limit_down` 列时，`run_backtest` 会推导涨跌停价（`round(prev_close × (1 ± pct))`，按 `tick_size` 四舍五入）并只填补缺失单元格，已有值不覆盖，不要求 `rule_tables` 含 `CNStockRules`。前收盘价优先级：行情 `prev_close` / `pre_close` 列 > 上一交易日最后一根 bar 收盘价 > 日线上一行收盘价（某行 `prev_close` 缺失时逐行回落）。比例优先级：显式 `InstrumentConfig.price_limit_pct` > 当日 `TradeState.price_limit_pct` > 按生效日期查板块规则表（板块缺省时按代码前缀推断）；显式 `price_limit_pct=0` 关闭该品种涨跌停。显式 `InstrumentConfig.enforce_price_limit=False` 同样抑制该品种的涨跌停推导，并使 `price_limit_missing` 的 `warn` / `error` 跳过该品种，同时在撮合层关闭该品种的涨跌停拦截（行情自带 `limit_up` / `limit_down` 列也不再拦截）。没有内置涨跌停比例（`price_limit_pct=None`，如基金）的品种仍允许按行情自带的 `limit_up` / `limit_down` 列拦截；只有显式或当日状态的 `price_limit_pct=0` 才表示该品种无涨跌停、关闭拦截。各来源都未给出比例时按 `price_limit_missing` 处理：`"allow"` 静默放行，`"warn"`（缺省）告警一次并放行，`"error"` 抛 `ValueError`。也可以自行预先算好上下限列传入。缺列推导只在回测侧对 DataFrame 或 `{symbol: DataFrame}` 输入生效：`run_live` 不推导涨跌停列，`List[Bar]` 输入也不在推导范围内。全局 `enforce_price_limit` 关闭时品种级开关不能单独打开。

## 14. 品种级交易规则审计（instrument_rules）

`run_backtest` / `run_from_checkpoint` 把每个品种解析后的规则写入 `result.resolved_config["instrument_rules"]`，由 `default_sellable_after_days`、`default_source` 与 `instruments`（按代码索引）组成。`instruments[symbol]` 是完整 `InstrumentSpec.to_dict()`：

- `identity`：市场、交易所、板块等身份字段；
- `contract`：tick、lot、最低量、步长、乘数等合约规格；
- `trading`：T+N、涨跌停比例、保证金、校验开关（`validation` 即实际下发到撮合层的校验开关：解析后的 tick / 数量 / 涨跌停执行开关，已与运行级总开关取与）；
- `cost` / `execution`：成本与执行偏好；
- `sources` / `rule_ids` / `rule_version`：每个字段的来源、命中的规则与规则表版本；
- `explicit_switches`：品种配置或合约对象上显式设置的校验开关原值（如 `{"price_limit": false}`），用于区分“显式关闭”与“解析后有效值为 false”。

`price_limit_pct` 的来源优先级为：显式品种配置 > 每日交易状态 > 生效日期规则表 > 无。

`resolved_config["execution_param_sources"]` 记录本次运行每个执行参数（`commission_rate`、`stamp_tax_rate`、`stamp_tax_schedule`、`transfer_fee_rate`、`min_commission`、`slippage`、`volume_limit_pct`）的解析来源，取值为 `explicit`（显式入参）、`broker_profile`（模板）、`strategy_config`（`StrategyConfig`）、`checkpoint`（续跑存档）或 `default`（默认零成本）；三入口（`run_backtest`、`run_from_checkpoint`、`run_live` paper）共用同一解析函数 `akquant.execution_params.resolve_execution_params`，优先级为显式入参 > 显式 `broker_profile` > `strategy_config` > checkpoint 存档 > 继承自存档的 `broker_profile` > 默认零成本。

`resolved_config` 同时保存 `market_rules`（`MarketRulesConfig.policy_dict()`）与 `broker_profile`（`BrokerProfile.to_dict()`）。续跑时规则优先级为：**显式新配置 > checkpoint 存档规则 > 规则表/默认**。显式传入的新 `broker_profile` 会覆盖存档模板，并重新解析全局费率/滑点/量限与品种成本/执行（审计来源标 `broker_profile`）；不重传配置时，存档里的品种级费用覆盖与滑点仍会重新下发到引擎，续跑新增品种的审计成本/执行默认值与引擎实际值一致。`state_provider` 与自定义 `price_limit_table` 不随存档序列化，续跑需要重新传入（见 [Warm Start 注意事项](warm_start.md)）。checkpoint schema 已升级到 v3（`CHECKPOINT_SCHEMA_VERSION = 3`），引擎状态字节带 `AKQS` 版本头（`b"AKQS"` + u32 小端 schema 版本 + msgpack）；v2 及更早或缺少版本头的旧存档不兼容，读取时抛 `ValueError`，旧存档请用旧版本读取或重新运行生成。

## 15. 从旧配置迁移

| 旧写法 | 新写法 |
|---|---|
| `ChinaStockConfig(...)` | `MarketRulesConfig(...)` |
| `ChinaFuturesConfig(...)` | `MarketRulesConfig(rule_tables=(CNFuturesRules(...),))` |
| `ChinaFuturesInstrumentTemplateConfig(...)` | `FuturesInstrumentTemplate(...)` |
| `ChinaFuturesFeeConfig(...)` | `FuturesFeeRule(...)` |
| `ChinaFuturesValidationConfig(...)` | `FuturesValidationRule(...)` |
| `ChinaOptionsConfig(...)` | `MarketRulesConfig(rule_tables=(CNOptionsRules(...),))` |
| `ChinaOptionsFeeConfig(...)` | `OptionsFeeRule(...)` |
| `board_rules="cn_stock"` | `MarketRulesConfig(rule_tables=(CNStockRules(),))` |
| `CNStockBoardRules(state_provider=fn, strict=True)` | `MarketRulesConfig(state_provider=fn, state_provider_strict=True)` |
| `broker_profile={...}` 字典 | `BrokerProfile(name=..., ...)` 对象 |

旧配置类（`ChinaStockConfig` 等）与旧参数（`BacktestConfig.china_stock` / `china_futures` / `china_options`，`run_backtest` / `run_from_checkpoint` / `run_live` 的 `board_rules`）均已删除，传入或访问会在入口处抛 `TypeError` 并给出迁移提示；`Strategy.board_rules`、`order_rules.CNStockBoardRules` / `resolve_board_rules` 已直接删除，无兼容别名。
