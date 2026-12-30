# 策略编写指南

本文档旨在帮助策略开发者快速掌握 AKQuant 的策略编写方法。

## 1. 核心概念 (Glossary)

对于量化交易的新手，这里有一些基础术语的解释：

*   **Bar (K线)**: 包含了某一段时间（如1分钟、1天）内的市场行情，主要包含 5 个数据：
    *   **Open**: 开盘价
    *   **High**: 最高价
    *   **Low**: 最低价
    *   **Close**: 收盘价
    *   **Volume**: 成交量
*   **Strategy (策略)**: 你的交易机器人。它的核心工作就是不断地看行情 (on_bar)，然后决定买 (buy) 还是卖 (sell)。
*   **Context (上下文)**: 机器人的“记事本”和“工具箱”。里面记录了当前有多少钱 (cash)、有多少股票 (positions)，也提供了下单的工具。
*   **Position (持仓)**: 你当前持有的股票或期货数量。正数表示多头（买入持有），负数表示空头（借券卖出）。
*   **Backtest (回测)**: 历史模拟。用过去的数据来测试你的策略，看看如果过去这么做，能赚多少钱。

## 2. 策略生命周期

一个策略从开始到结束，会经历以下几个阶段：

* `__init__`: Python 对象初始化。**注意它不是参数入口**——可外部调整的参数请用类体内联字段声明（见[参数声明](#param-declaration)），依赖引擎上下文或需要在热启动时重建的初始化放 `on_start`。可以重写 `__init__` 来初始化自己的状态，不必接收 `**kwargs`——引擎只会把 `__init__` 签名里能接收的参数传给它，策略参数始终经类体声明、由 `self.params` 读取。
* `on_start`: 策略启动时调用，适合在此使用 `self.subscribe()` 订阅数据，也可在此注册指标。如果是热启动，需注意不要覆盖已恢复的状态。这里可以读账户与持仓（`get_account()`、`self.cash`、`self.equity`、`self.buying_power`、`get_position()`、`self.positions`）：全新运行读到的是初始资金，热启动读到的是恢复出来的资金与持仓。下单和 `get_history()` 要等第一个行情回调，在这里调用会报 `Context not ready` 或取不到历史。回测下**未传 `symbols`** 时，`subscribe()` 的标的会并入回测标的集合；**传了 `symbols`** 时只能订阅 `symbols` 之内的标的，订阅集外的标的会抛 `ValueError`（传了 `symbols` 即表示「只跑这些标的」，参见 [`run_backtest` 的 `symbols` 参数](../reference/api.md#akquantrun_backtest)）。实盘下会下发到行情网关（若该 broker 没有行情网关则记录一条 warning，见[行情源与交易源分开指定](../reference/api.md#mixed-market-trader-broker)）。
* `on_resume`: **仅在热启动时调用**（在 `on_start` 之前）。用于处理从快照恢复后的特殊逻辑。
* `on_bar`: 每一根 K 线闭合时触发 (核心交易逻辑)。
* `on_tick`: 每一个 Tick 到达时触发 (高频/盘口策略)。
* `on_order`: 订单状态变化时触发 (如提交、成交、取消)。
* `on_trade`: 收到成交回报时触发。
* `on_reject`: 订单进入 `Rejected` 状态时触发。
* `on_before_trading` / `on_after_trading`: 交易日级钩子。
* `on_pre_open`: 开盘前最后一个合法决策点，适合“盘前信号，本次 open 成交”。
* `on_cross_section`: 当日首个跨标的完整 bar 切片就绪后触发（每天最多一次，适合基于当日 bar/账户快照做横截面同周期调仓）。
* `on_bars`: 同一时间片的 bar 到齐后触发一次（每个时间片一次，适合每根 bar 都要跨标的统一处理的策略，见 [3.5](#on-bars)）。
* `on_portfolio_update`: 账户快照变化时触发。
* `on_error`: 用户回调抛异常时触发，默认触发后继续抛出异常。
* `on_timer`: 定时器触发时调用 (需手动注册)。
*   `on_stop`: 策略停止时调用，适合进行资源清理或结果统计。
*   `on_train_signal`: 滚动训练触发信号 (仅在 ML 模式下触发)。

### 2.0 回调速查表

| 回调 | 何时触发 | 典型用途 | 示例入口 |
| :--- | :--- | :--- | :--- |
| `on_start` | 策略实例启动后 | 订阅标的、注册指标、初始化运行态资源 | `examples/textbook/ch05_strategy.py` |
| `on_resume` | 热启动恢复时，且早于 `on_start` | 恢复连接、打印恢复状态、处理快照续跑逻辑 | `examples/21_warm_start_demo.py`、`examples/56_functional_warm_start_demo.py` |
| `on_bar` | 每根 Bar 闭合时 | 主交易逻辑、指标更新、信号计算 | `examples/01_quickstart.py` |
| `on_tick` | 每个 Tick 到达时 | 高频/盘口响应、逐笔监控 | `examples/51_class_tick_callbacks_demo.py` |
| `on_order` | 订单状态变化时 | 跟踪下单生命周期、联动撤单/重置状态 | `examples/08_event_callbacks.py` |
| `on_trade` | 收到成交回报时 | 成交日志、成交后风控、累计统计 | `examples/08_event_callbacks.py` |
| `on_reject` | 订单首次进入 `Rejected` 时 | 记录拒单原因、告警、降级处理 | `examples/50_framework_hooks_demo.py` |
| `on_before_trading` | 交易日最早的连续竞价开始后 1ns（A 股 09:30；有夜盘的期货从前一交易日夜盘开始，周一交易日在周五 21:00 触发） | 盘前检查、生成交易日级信号 | `examples/50_framework_hooks_demo.py` |
| `on_pre_open` | 交易日首个时段开始前 1ns（A 股 09:15 集合竞价前；有夜盘的期货为前一交易日 20:55 夜盘集合竞价前），不早于上一交易日日终结算；回测与实盘一致 | 盘前信号与“本次 open 成交”语义钩子；默认 `NextOpen()` 单参加开盘集合竞价统一撮合，但不等同于券商柜台已支持集合竞价专用委托 | `examples/52_pre_open_demo.py` |
| `on_cross_section` | 当日首个跨标的完整 bar 切片之后 | 基于当日 bar/账户快照的横截面同周期调仓 | `examples/strategies/09_stock_momentum_rotation_after_bar.py` |
| `on_bars` | 每个时间片的 bar 到齐后（回测在时间片结束时；实盘到齐或等到截止时间） | 每根 bar 对全部标的统一打分、调仓 | `examples/strategies/06_stock_momentum_rotation_bucket.py` |
| `on_after_trading` | 日终结算完成后（回测在收盘时刻；实盘在收盘 + `day_close_delay`） | 日终统计、收盘后清理与归档 | `examples/50_framework_hooks_demo.py` |
| `on_portfolio_update` | 账户快照变化时增量触发 | 监控现金/权益变化、推送 UI 或告警 | `examples/50_framework_hooks_demo.py` |
| `on_error` | 任一用户回调抛异常时 | 记录异常源、决定继续/中断策略 | `examples/22_strategy_runtime_config_demo.py` |
| `on_timer` | 定时器到点时 | 定时调仓、盘前任务、节律性检查 | `examples/strategies/07_stock_momentum_rotation_on_timer.py` |
| `on_stop` | 策略停止时 | 汇总统计、资源释放、打印总结 | `examples/textbook/ch05_strategy.py` |
| `on_expiry` | 引擎实际执行到期结算/移除后 | 处理换月、记录结算、清理失效合约 | `examples/49_on_expiry_demo.py` |
| `on_train_signal` | ML 滚动训练窗口触发时 | 训练模型、切换待激活模型 | `examples/10_ml_walk_forward.py`、`examples/55_functional_ml_walk_forward.py` |

其中，`on_before_trading`、`on_after_trading`、`on_portfolio_update`、`on_reject` 这类框架级钩子，推荐直接运行 `examples/50_framework_hooks_demo.py` 观察触发顺序与日志输出。
如果你的目标是“盘前决策，但希望成交价仍是当日 open”，优先看 `examples/52_pre_open_demo.py`，不要再用通用 `on_timer` 模拟该语义。
如果你只想先看一份“最常用回调的一站式示例”，优先运行 `examples/08_event_callbacks.py`；它把 `on_start/on_bar/on_order/on_trade/on_reject/on_timer/on_portfolio_update/on_stop` 放到了同一个脚本里。
如果你要写类风格的 Tick 策略，先看 `examples/51_class_tick_callbacks_demo.py`；如果你更偏好函数式入口，再看 `examples/24_functional_tick_simulation_demo.py`。

### 2.1 回调触发契约

对于每个 `bar/tick/timer` 事件，框架按以下顺序分发回调：

1. `on_order` / `on_trade`（若拒单则额外触发 `on_reject`）
2. 框架钩子（`on_before_trading`/`on_after_trading`、`on_portfolio_update`）
3. 用户事件回调（`on_bar` / `on_tick` / `on_timer`）

说明：

* `on_reject` 对同一订单 id 只触发一次。
* 回测中已终态拒单会通过上下文快照 `recent_rejected_orders` 在下一次事件分发时补发，避免因清理活跃订单导致漏触发。
* 三个交易日钩子由引擎的交易日生命周期定时器在固定时点触发，触发时点不依赖行情事件，回测与实盘同一时点。回测按下一个行情事件所属的交易日逐日串联：日历上没有任何行情的交易日不触发这三个钩子，数据耗尽后也不再排程；实盘按交易日历逐日触发（当日无行情也触发）。
* `on_pre_open` 在交易日首个时段开始前 1ns 触发（A 股为 09:15 开盘集合竞价前，即 09:14:59.999…；有夜盘的期货为前一交易日 20:55 夜盘集合竞价前），且不早于上一交易日的日终结算。其中默认的 `NextOpen()` 单参加开盘集合竞价统一撮合：撮合在连续竞价开始时进行，成交价为竞价价，成交时间记在首个连续竞价事件上（A 股分钟线为 09:31 那根 bar）。
* `on_before_trading` 在交易日最早的连续竞价开始后 1ns 触发（A 股 09:30:00 之后）；夜盘品种的交易日从前一交易日夜盘开始，周一交易日在周五 21:00 触发。交易日没有连续竞价段时不触发。
* `on_before_trading` 始终按“前一交易日/前一时点信息可见”的语义工作；在该回调里，`get_history()`、`get_account()`、`equity` 不应看到当日新 bar 或当日更新后的账户视图。
* `on_cross_section` 会在框架见到当日首个“跨标的完整切片”后触发；在该回调里，可以看到当日历史和当前账户快照。
* 实盘（含 `broker="replay"`）事先不知道当日行情，`on_cross_section` 按到达情况判断：此前见过的标的当日都已出现过 bar 的首个时间片派发后触发（到齐即触发，否则等 `bars_deadline_seconds`，默认 5 秒）。当日尚未出现的标的此刻不在交易时段（如没有夜盘的品种）则继续等；在交易时段却没有 bar 的按停牌处理、不等。会话的第一个交易日在首个时间片等到截止时间后触发。
* `on_after_trading` 是**结束/收尾型钩子**，定位为日终的统计、清理与归档。它在**日终结算完成之后**触发：此时 T+1 持仓已解冻、当日未成交的 Day 单已过期，其中下的单属于下一交易日。回测的日终结算在收盘时刻进行；实盘（`run_live`）在收盘 + `day_close_delay`（默认 60 秒）。回测数据在盘中结束、当日未结算时不触发。它是**当日收盘点的独立事件**（在日终结算之后、早于下一根 bar），因此在其中提交的 `NextOpen()` 单会落在下一根 bar（而非再晚一格，#324）。但若你的意图是“收盘决策、次日开盘成交”，更清晰的写法是在 `on_bar`（next-open）或 `on_pre_open` 中下单。
* **`TimeInForce.Day` 与 next-open 的过期语义**：日终结算会把当日仍未成交的 Day 单置为 `Expired`。对于在当日最后一个行情事件上或之后（如日线数据下的 `on_cross_section`）提交的 `NextOpen()` Day 单，其唯一可撮合切片是**次日开盘**，晚于结算时点——框架据此豁免这类订单一次，让它先获得次日开盘的成交机会；只有当次日开盘仍未成交（如次日停牌），才在它所属交易日收盘结算时过期（#334）。同一时点成交（`CurrentClose()`）的 Day 单其可撮合切片就在创建当日，因此在创建当日收盘过期。收盘时刻及之后、在非连续竞价时段（如收盘竞价结束的 15:00 分钟 bar、`on_after_trading`、实盘收盘宽限期内）下的单属于下一交易日，不论成交模式都不在当日过期。若希望“收盘决策、次日成交”的委托不受当日过期约束，也可直接使用默认的 `GTC`。
* 需要按**时段**（如期货日盘/夜盘、集合竞价/连续竞价）分支时，框架不提供 `on_session_*` 回调；请读取 `self.ctx.session`（`TradingSession` 枚举，共 7 个值：`Closed`、`OpeningAuction`、`AuctionHold`、`Continuous`、`Break`、`ClosingAuction`、`PostClose`），或直接用 `self.is_market_open()`、`self.session_of(symbol)` 与 `self.trading_day`，见 [2.2 交易时段与交易日](#trading-session)。
* `on_pre_open` 内若直接调用 `buy/sell/order_target_*` 且未显式传 `fill_mode`，框架会自动按 `NextOpen()`（下一根 open 成交）解析。
* 这里表达的是框架侧“盘前决策，本次 open 成交”的时序语义，不等同于交易所或券商柜台已经实现了集合竞价专用报单、撤单窗口控制或专有价格类型。
* 新股/新债打新不属于 `on_pre_open` 或当前统一 `submit_order(...)` 的默认承诺范围；若要支持，通常需要补齐 broker 专有字段与业务路由。
* `on_portfolio_update` 采用增量触发：初始化时触发一次，后续仅在订单/成交或持仓相关价格变化时触发。
* 可通过 `self.portfolio_update_eps` 过滤微小资产波动（默认 `0.0`，即不过滤）。
* 停止时不补发 `on_after_trading`：当日未完成日终结算就不触发（回测数据在盘中结束即属此类）。
* 实盘（`run_live`）与回测的收尾差异：实盘**不做**回测特有的数据覆盖校验（整场无成交标的、warmup 未攒满、纯 tick 会话在实盘都是常态，校验会误报）。
* 实盘的 `on_stop` 在断开信号源与 broker 分发**之前**触发，因此可以在其中撤单或平仓；但异常中止路径下柜台通道可能已不可用，框架不保证这类收尾委托送达。
* 实盘 `on_stop` 覆盖四条停止路径：正常结束、`Ctrl+C` / `duration` 到点、异常中止、以及**收到 `SIGTERM`**（平台「停止任务」按钮的常见实现，框架会把它转成与 `Ctrl+C` 相同的收尾路径）。两种情况覆盖不到，需要调用方配合：`kill -9`（`SIGKILL`）与 Windows 的 `TerminateProcess` 不经用户态代码即回收进程，任何框架都无法收尾，请让调度方改用优雅停止；`run_live` 跑在**非主线程**时（如线程池承载多个任务）装不上信号处理器，会打一条 WARNING 并照常运行，此时 `SIGTERM` 同样不触发 `on_stop`；若同时传了 `run_live(stop_flag=...)`，停止入口已经有了，框架不再尝试注册，也不打这条 WARNING。
* `on_error` 参数为 `(error, source, payload)`，推荐通过 `self.error_mode = "raise" | "continue"` 控制行为（默认 `raise`）。`self.re_raise_on_error` 仍兼容，作为兜底开关。
* 推荐使用 `self.runtime_config = StrategyRuntimeConfig(...)` 统一配置上述行为开关。
* 旧别名字段与 `runtime_config` 会自动保持同步。

#### 2.1.1 常规事件分发时序

```mermaid
sequenceDiagram
    participant Feed as 行情/Timer 事件
    participant FW as Framework Dispatcher
    participant Strategy as 用户策略

    Note over Feed,Strategy: 交易日钩子由生命周期定时器独立触发：<br/>on_pre_open → on_before_trading → 行情 → 日终结算 → on_after_trading
    Feed->>FW: bar / tick / timer 到达
    FW->>Strategy: on_order(...)
    FW->>Strategy: on_trade(...)
    alt 订单首次变为 Rejected
        FW->>Strategy: on_reject(...)
    end
    FW->>Strategy: on_before_trading / on_after_trading
    FW->>Strategy: on_cross_section
    FW->>Strategy: on_portfolio_update
    alt 当前事件是 Bar
        FW->>Strategy: on_bar(bar)
    else 当前事件是 Tick
        FW->>Strategy: on_tick(tick)
    else 当前事件是 Timer
        FW->>Strategy: on_timer(payload)
    end
```

#### 2.1.2 停止阶段时序

```mermaid
sequenceDiagram
    participant Engine as Engine Stop Phase
    participant FW as Framework Dispatcher
    participant Strategy as 用户策略

    alt 回测
        Engine->>FW: _on_stop_internal()
    else 实盘
        Engine->>FW: _on_stop_live_internal()
    end
    FW->>Strategy: on_stop()
```

#### 2.1.3 何时使用 `on_pre_open`

推荐使用 `on_pre_open` 的场景：

* 你在集合竞价、盘前扫描、开盘前风控检查后形成信号。
* 你希望订单默认按“本次 open 成交”建模，而不是等下一根 bar。
* 你需要一个语义明确的框架钩子，而不是自己维护一套定时器协议。

不推荐继续用通用 `on_timer` 代替的场景：

* 需要严格表达“盘前信号，本次 open 成交”。
* 需要让团队成员一眼看懂策略意图。

三者区别：

* `on_before_trading`: 交易日级语义钩子，强调“这一天开始了”。
* `on_pre_open`: 撮合语义钩子，强调“这是开盘前最后一个可下单点”。
* `on_timer`: 通用调度工具，适合节律任务，不适合承载专门的开盘成交语义。

推荐模板：

```python
class AuctionSignalStrategy(Strategy):
    def __init__(self) -> None:
        self.pending_dates = set()

    def on_start(self) -> None:
        self.subscribe("000001")

    def on_pre_open(self, event: dict[str, object]) -> None:
        trading_date = event["trading_date"]
        if trading_date in self.pending_dates:
            return

        self.pending_dates.add(trading_date)

        signal = self.compute_pre_open_signal()
        if signal > 0:
            # 不显式传 fill_mode 时，默认按 NextOpen()（当日 open）语义处理
            self.buy("000001", quantity=100)
        elif signal < 0:
            self.sell("000001", quantity=100)
```

实践建议：

* `on_pre_open` 里尽量只放“最后决策”和“下单”逻辑。
* 盘前扫描、候选池更新、风控检查可以提前准备，但最终是否成交的决策留在 `on_pre_open`。
* 如果你显式传入 `fill_mode`（`FillMode` 对象），将以你的显式配置为准。

时序提醒：

* 同一交易日内，`on_pre_open`（A 股 09:14:59.999…）一定先于 `on_before_trading`（09:30:00 之后 1ns），所以不能用 `on_before_trading` 给同日的 `on_pre_open` 做准备。
* 如果你想做“双阶段”最佳实践，推荐用“前一交易日更晚的回调先准备，下一交易日 `on_pre_open` 再下单”，例如前一日 `on_timer` 或 `on_after_trading`。
* 参考示例：`examples/53_timer_to_pre_open_demo.py`。
* `on_pre_open` 事件字典中的 `expected_open_at` 是本次触发时刻（A 股为 09:14:59.999…），不是开盘时刻。

### 2.2 交易时段与交易日 {: #trading-session }

引擎按“品种 → 时段表”判断每个时刻处于哪个交易时段、属于哪个交易日，撮合、日终结算、T+1、Day 单过期与交易日钩子都按这套口径。

**策略侧读取**

| 写法 | 含义 |
| :--- | :--- |
| `self.ctx.session` | 当前事件的时段（`TradingSession` 枚举） |
| `self.session_of(symbol=None)` | 品种此刻的时段，与撮合同口径；不传 `symbol` 即 `ctx.session` |
| `self.is_market_open(symbol=None, include_auction=False)` | 品种此刻是否处于连续竞价；`include_auction=True` 时开盘集合竞价、竞价后等待开盘与收盘集合竞价也算开市 |
| `self.trading_day` | 当前时刻所属交易日（`datetime.date`）；第一个行情事件之前（如 `on_start` 中）为 `None` |

`TradingSession` 共 7 个值：`Closed`（闭市）、`OpeningAuction`（开盘集合竞价）、`AuctionHold`（竞价后等待开盘，如 A 股 09:25～09:30）、`Continuous`（连续竞价）、`Break`（午休等休市）、`ClosingAuction`（收盘集合竞价）、`PostClose`（自定义时段表里的盘后段）。

交易日口径：

* 盘中属本交易日；夜盘属下一交易日（周五 21:30 属下周一）。
* 收盘后至下一交易日开盘前（如 15:30 的定时器）属下一交易日，与风控的每日亏损等口径一致。
* 实盘收盘宽限：实盘（含 replay）在收盘后 `day_close_delay` 秒内、且早于下一交易日首个时段开始时到达的行情仍归当日（宽限不越过下一交易日开盘，因此 `ALWAYS_OPEN` 这类收盘即次日开盘的时段表实际没有宽限，除非显式日历有空档；`day_close_delay=0` 时也没有宽限），此时 `ctx.trading_day` 为当日、时段为 `Closed`（自定义表有盘后段时为 `PostClose`），不撮合、不产生权益点，也不提前开下一交易日；宽限期内下的 Day 单仍属下一交易日。回测不受影响。

```python
from akquant import Strategy


class SessionAwareStrategy(Strategy):
    def on_bar(self, bar):
        if not self.is_market_open(bar.symbol):
            return  # 集合竞价、休市、闭市时不追单
        self.log(f"{self.trading_day} {self.ctx.session} {bar.close}")
```

**时段表与交易日历（`sessions=` / `trading_calendar=`）**

`run_backtest`、`run_live` 都接受这两个参数：

* `sessions`：代码前缀 → 时段模板名或自定义时段表，`"default"` 为全局默认。不传时中国时区按资产类型取默认（股票/基金 `CN_STOCK`、期货 `CN_FUTURES_DAY`、期权 `CN_OPTION`，其他资产 `ALWAYS_OPEN`），其他时区全天连续（`ALWAYS_OPEN`）。可选模板见 `aq.SessionResolver.templates()`；有夜盘的期货要显式指定，如 `sessions={"rb": "CN_FUTURES_NIGHT_23"}`。自定义时段表写法见 [API 参考](../reference/api.md#akquantrun_backtest)。
* `trading_calendar`：交易日列表（`date`/字符串/`Timestamp`），一般不用传。不传时：中国时区用内置的交易所日历（沪深及期货交易所的休市安排，随版本更新，覆盖范围见 `SessionResolver.builtin_calendar_range()`），节假日不算交易日；回测还会把数据里出现过行情的日期并入交易日。超出内置日历范围的日期、以及非中国时区的自定义时段表，回测以数据为准（所有标的都没有行情的工作日不算交易日），实盘按工作日推算并告警一次。`ALWAYS_OPEN` 每天都算。

```python
import akquant as aq

result = aq.run_backtest(
    data=df,
    strategy=MyStrategy,
    sessions={"rb": "CN_FUTURES_NIGHT_23"},
    # 交易所交易日列表，须覆盖数据区间
    trading_calendar=["2024-01-02", "2024-01-03", "2024-01-04"],
)
```

实盘注意：

* 按时段排队撮合只发生在 paper/replay 的模拟撮合：闭市、休市或集合竞价时订单排队，不按连续竞价成交。`broker_live` 下订单直接报到柜台、不按时段排队，时段表只决定 `ctx.session`、`is_market_open()`、交易日划分与日终结算、交易日钩子的时刻。
* 期货不传 `sessions` 时按 `CN_FUTURES_DAY` 日盘时段，夜盘行情的时段判为闭市（paper 下订单排到日盘才撮合），有夜盘的品种必须传 `sessions=`。
* 实盘不传 `trading_calendar=` 时用内置交易所日历，节假日不开日、不结算；内置日历随版本更新，启动时若 30 天内到期（或已过期）会告警一次，届时请升级 AKQuant 或传入 `trading_calendar=`。非中国时区的自定义时段表没有内置日历，长期运行必须传，否则按工作日推算、节假日照常开日结算（启动时告警一次）。live_server 0.12.0 起，klinedata 会话还会自动从行情服务取沪深交易日历传入。
* `run_live(timezone=)` 须与交易所一致，日终结算时刻与默认时段表都按它计算。

### 2.3 只有 K 线时回测 `on_tick` {: #simulate-ticks }

回测数据只有 K 线时，`on_tick` 不会触发——写在里面的止损、止盈逻辑整段不执行。此时回测结束会给出一条告警。想让同一份策略代码在回测里也走 `on_tick`，打开模拟 tick：

```python
import akquant as aq

result = aq.run_backtest(
    data=df,
    strategy=MyStrategy,
    freq="1min",
    simulate_ticks=True,
)
```

打开后，引擎在每根 K 线之前依次给出四个模拟 tick：开盘价、两个极值、收盘价。开盘价离最低价不远于离最高价时先到最低价，否则先到最高价。四个 tick 的时间都在这根 K 线结束前的最后几秒，成交量各为 K 线的四分之一，没有盘口字段。`tick.timestamp` 是这个模拟时刻。

**撮合规则**

* `on_tick` 里下的市价单，在触发它的那个模拟 tick 上按 tick 价成交（加滑点），不看 `fill_policy`，下单时显式指定的成交模式同样不生效。
* `on_tick` 里挂的限价单，被之后的模拟 tick 越过时按限价成交（不给价格改善）；止损单被越过时按那个 tick 的价格成交。它们只由模拟 tick 撮合，不受成交量上限约束；手续费、滑点、T+1、风控、资金校验照常。
* `on_bar`、`on_timer` 里下的单仍只由 K 线按 `fill_policy` 撮合，规则与关闭开关时完全相同。
* 单策略下，`on_tick` 为空操作时，开关开与关的成交、权益曲线、指标点、`metrics` 逐项相同。

**不变的部分**

* 模拟 tick 不记权益点，不计入 `bar_count` 与进度，也不进 `get_history`：在 `on_tick` 里取到的是已收盘的 K 线，不需要传 `freq`。
* 模拟 tick 会更新最新价：`on_tick` 里的持仓市值、按金额定量的下单数量按当前模拟 tick 价计算；四个 tick 之后紧跟 K 线，`on_bar` 里看到的最新价与关闭开关时相同。
* 打开后所有标的按 tick/bar 双流处理：`self.I()` 的基础周期指标只由 K 线推进，声明了 `intrabar=True` 的会在模拟 tick 上给出临时值，第四个 tick 上的临时值等于随后的确认值。在 K 线步的 `on_order` / `on_trade` 里读这类指标，读到的是上一根的确认值，与关闭开关时相同。
* `on_portfolio_update` 在持仓且价格变化时也会在模拟 tick 上触发。

**需要知道的差别**

下面几处是开关开与关之间可能出现的差别，其中有的即使 `on_tick` 为空也会出现：

* **定时器**：落在某根 K 线结束前最后几秒（四个模拟 tick 之间，含恰在 K 线时间戳上）的定时器，`on_timer` 里读到的最新价、权益是模拟 tick 更新过的——恰在 K 线时间戳上时就是这根 K 线的收盘价，而关闭开关时读到的是上一根的；此时 `self.current_bar` 为空。整分钟的每日定时器配分钟线就属于这种情况。成交模式为当根收盘价成交（`CurrentClose`）时，这类定时器里下的市价单的成交价也随之变化。
* **订单回调的时点**：`on_tick` 里没有下单时，`on_order` / `on_trade` 的时点与关闭开关时相同。在 `on_tick` 里下了单、且有未了结的这类订单时，订单回调可能在模拟 tick 上派发，回调里下的单也按模拟 tick 撮合。
* **多策略**：结果不变的保证只对单策略成立。多策略组合里，一个策略在 `on_tick` 里交易会影响其他策略订单回调的时点。
* **`on_tick` 里挂的单**：不参加开盘、收盘集合竞价；K 线之间跳空时，挂着的限价单仍按限价成交；止损限价单在触发它的那个 tick 上按 tick 价成交（满足限价时），否则转为挂着的限价单；使用自定义撮合器时，限价口径由撮合器自己决定。
* **`on_tick` 里同时挂止损与止盈**：为同一笔持仓同时挂止损、止盈两张卖单时，第二张会因可用持仓不足被拒（可用持仓在提交时校验，第一张已占用）。`place_bracket` 的进场加止损止盈可以正常使用：进场在该 tick 成交后，止损、止盈两张子单照常挂出。
* **成交时间戳**：`on_tick` 里成交的时间戳是模拟 tick 的时刻（K 线结束前几秒），不等于任何 K 线的时间戳；`result.viz.review` 会把这类成交的标记画在前一根 K 线上。
* **`intrabar` 指标的临时点**：日线、小时线等周期上，`intrabar=True` 的指标在模拟 tick 上的临时值不上报绘图。
* **tick 历史**：模拟 tick 不进历史，`get_history(freq="tick")` 取不到数据。
* **什么时候不生成模拟 tick**：集合竞价等非连续竞价时段、成交量为 0 的 K 线不生成。收盘时刻打戳的日线（如 15:00）不传 `freq` 时也会按日线补区间，照常每根生成四个模拟 tick；识别不了（如单根数据）而按时间戳所在时段判为集合竞价时一个都不生成，回测结束会告警，传 `freq` 可显式声明。周、月、季、年线分别传 `"1w"`、`"1mon"`、`"1q"`、`"1y"`，同样每根生成四个模拟 tick。
* **耗时**：每根 K 线多四次 `on_tick` 调用。`on_tick` 为空、单标的、5 万根 1 分钟线实测，回测耗时约为关闭时的 2.5 倍。
* **只用于回测**：实盘与存档续跑不支持；数据里已有真实 tick 时不能打开这个开关。实盘里 `on_tick` 是否触发取决于行情网关是否推送 tick。

**精度上限**

| 逻辑类型 | 是否可信 |
| :--- | :--- |
| 止损、止盈、价格突破即下单 | 基本可信，触发点比实盘粗；成交价是 K 线四个价格点之一 |
| 同一根 K 线内既触及止盈又触及止损 | 先后顺序是假设的，可能与实盘相反 |
| 盘口买卖量、挂单排队、抢单 | 不可信，K 线里没有这些信息 |
| 统计 tick 笔数、间隔、逐笔成交量 | 不可信，每根 K 线固定四个 |
| 按 tick 时刻做的判断 | 只精确到 K 线：四个 tick 都在 K 线结束前的最后几秒 |

周期越粗越失真，建议底层数据用 1 分钟线。

## 3. 风险管理 (Risk Management)

AKQuant 内置了强大的预交易风控模块，支持在 Engine 层面拦截不合规的订单。

你可以在回测脚本中（Engine 初始化后）配置这些规则：

```python
from akquant import Engine

engine = Engine()
# ... 添加数据 ...

# 获取风控管理器 (注意：PyO3 返回的是副本，修改后需赋值回去)
rm = engine.risk_manager

# 1. 单标的持仓上限 (例如 10%)
# 如果买入导致某标的持仓市值占总权益超过 10%，则拒绝订单
rm.add_max_position_percent_rule(0.10)

# 2. 行业集中度限制 (例如科技股不超过 20%)
# 需要提供 Symbol -> Sector 的映射字典
sector_map = {"AAPL": "Tech", "MSFT": "Tech", "XOM": "Energy"}
rm.add_sector_concentration_rule(0.20, sector_map)

# 3. 总杠杆率熔断 (例如 1.5倍)
# 总敞口 / 总权益 > 1.5 时拒绝开仓
# 对于高杠杆策略，建议关闭默认的现金检查 (check_cash=False)
rm.config.check_cash = False
rm.add_max_leverage_rule(1.5)

# 4. 账户最大回撤限制 (例如 20%)
# 当前权益相对历史峰值回撤超过阈值时，拒绝新订单
rm.add_max_drawdown_rule(0.20)

# 5. 单日亏损限制 (例如 5%)
# 当日权益相对当日首个风控检查时点下跌超过阈值时，拒绝新订单
rm.add_max_daily_loss_rule(0.05)

# 6. 账户净值止损阈值 (例如 80%)
# 当前权益低于“规则首次生效时权益 * 阈值”时，拒绝新订单
rm.add_stop_loss_rule(0.80)

# 应用配置
engine.risk_manager = rm

# 运行回测
engine.run(strategy=MyStrategy)
```

通过 `run_backtest` 统一入口也可直接配置账户级风控：

```python
from akquant import run_backtest
from akquant.config import RiskConfig

result = run_backtest(
    data=data,
    strategy=MyStrategy,
    risk_config=RiskConfig(
        max_account_drawdown=0.20,
        max_daily_loss=0.05,
        stop_loss_threshold=0.80,
    ),
)
```

账户级参数建议（可作为起步值）：

| 风格 | `max_account_drawdown` | `max_daily_loss` | `stop_loss_threshold` |
| :--- | :--- | :--- | :--- |
| 保守 | `0.10` | `0.02` | `0.90` |
| 中性 | `0.20` | `0.05` | `0.80` |
| 激进 | `0.30` | `0.08` | `0.70` |

建议先从“中性”起步，再根据策略波动与换手逐步收紧或放宽。

!!! note "触发后仍可减仓"
    账户级规则（回撤、单日亏损、净值止损、持仓占比、总杠杆、行业集中度）触发后，只拒绝会增加风险的委托；平仓和部分减仓的委托照常通过。规则不会自动平仓，要止损离场需策略自己下减仓单。这些规则用的权益与 `get_account()["equity"]` 同口径：保证金账户里期货持仓只计浮动盈亏，不计名义市值。

### 3.1 信用账户回测（融资/融券）

若策略需要在回测中启用融资买入或融券卖出，可在 `RiskConfig` 中显式切换到账户模式 `margin`：

```python
from akquant.config import RiskConfig

risk_config = RiskConfig(
    account_mode="margin",
    enable_short_sell=True,
    initial_margin_ratio=0.5,
    maintenance_margin_ratio=0.3,
    financing_rate_annual=0.08,
    borrow_rate_annual=0.10,
    allow_force_liquidation=True,
    liquidation_priority="short_first",
)
```

常用字段说明：

- `account_mode`: `"cash"` / `"margin"`。
- `enable_short_sell`: `True` 时允许股票开空。
- `initial_margin_ratio`: 初始保证金比例（影响可开仓规模）。
- `maintenance_margin_ratio`: 维持担保比例阈值。
- `allow_force_liquidation`: 维持担保比例跌破阈值时是否触发强平。
- `liquidation_priority`: `"short_first"` 或 `"long_first"`。

策略中可通过 `get_account()` 读取信用账户扩展字段：

```python
snap = self.get_account()
print(
    snap["account_mode"],
    snap["borrowed_cash"],
    snap["short_market_value"],
    snap["maintenance_ratio"],
    snap["accrued_interest"],
    snap["daily_interest"],
)
```

如果策略运行在期货保证金账户语义下，还应重点关注这些字段：

- `snap["equity"]`: 当前账户权益。
- `snap["margin"]`: 持仓占用的保证金。
- `snap["frozen_cash"]`: 未完成委托冻结的资金，按委托价估算；挂着的卖出、平仓单不占资金。
- `snap["available_cash"]`: 可用资金（`equity - margin - frozen_cash`），即还能用于新开仓的资金。下单因资金不足被拒时，日志里的 `Available` 与它口径相近（另按 `safety_margin` 折减）——不要拿 `cash` 去比较。
- `snap["notional_value"]`: 当前期货名义敞口。
- `snap["unrealized_pnl"]`: 当前浮动盈亏。

说明：

- 期货保证金账户开仓不会像股票现货买入那样扣减全额名义本金。
- 因此，期货场景下应优先用 `equity` 观察账户净值变化，用 `margin` 观察保证金占用，用 `available_cash` 判断还能开多少仓，用 `notional_value` 观察杠杆敞口。
- 如果只需要一个“当前总权益”数值，优先使用 `equity`，其口径与 `get_account()["equity"]` 对齐。

### 3.2 下单前检查（`pre_trade_checks`） {: #pre-trade-checks }

内置规则不够用时（期权 Greeks 限额、报单频率、自成交、开仓次数……），可以在运行入口注册自己的检查，不需要改引擎。一条检查是一个函数 `check(order, strategy)`：返回 `None` 放行，返回字符串拒单。

```python
from typing import Optional

from akquant import PreTradeOrder, Strategy, run_backtest


def max_order_quantity(order: PreTradeOrder, strategy: Strategy) -> Optional[str]:
    if order.quantity > 500:
        return f"单笔 {order.quantity:g} 股, 超过 500 股上限"
    return None


result = run_backtest(
    strategy=MyStrategy,
    data=data,
    pre_trade_checks=[max_order_quantity],
)
```

*   `run_backtest` 与 `run_live` 用同一个参数，回测、模拟盘、实盘柜台三种运行方式下行为一致：检查在数量已定、拆开平腿之前执行，先于策略级限额与内置风控；被拒的委托记为 Rejected，策略收到 `on_order` 与 `on_reject`（实盘柜台下不向柜台报单）。
*   检查不能修改委托，只能放行或拒绝。
*   检查抛异常时：回测直接抛出并终止；模拟盘与实盘按拒单处理并记日志，不会在检查失效时放行。
*   `place_bracket` 的止损止盈子单、强制平仓、到期处理，模拟盘下外部信号通道送入的委托，以及撤单，不经过检查。止损单在提交时检查一次，触发后不再检查。
*   减仓、平仓委托同样经过检查，被拒则仓位平不掉：限制开仓的检查应当自行放行减仓单。检查应当无状态（同一个检查对象被本次运行的全部策略共用）；它针对经策略公开下单接口提交的委托，不是防范策略代码本身的安全边界。

期权 Greeks 限额的完整示例见 `examples/83_option_greek_limits.py`：用 `self.option.portfolio_greeks()` 与 `self.option.greeks()` 算下单后的敞口，设 `delta` / `vega` 上限，演示在途委托计入、超限时减仓放行、减到限额内后恢复加仓。

`PreTradeOrder` 的字段、拒单在各运行方式下的呈现与完整可运行的例子见 [API 参考](../reference/api.md#pre-trade-checks)。

## 4. 常用工具 (Utilities)

AKQuant 提供了一系列便捷工具来简化策略开发。

### 3.1 日志记录 (Logging)

使用 `self.log()` 可以输出带有当前**回测时间戳**的日志，方便调试和记录。

```python
def on_bar(self, bar):
    # 自动添加时间戳，例如: [2023-01-01 09:30:00] 信号触发: 买入
    self.log("信号触发: 买入")

    # 支持指定日志级别
    import logging
    self.log("资金不足", level=logging.WARNING)
```

如果你已经通过 `akquant.configure_logging(...)` 或 `akquant.register_logger(...)` 配置了日志处理器，`self.log()` 还会自动附带结构化上下文，便于在 `live` profile 或文件日志中排障：

* `phase`: 当前日志阶段，例如 `strategy`、`order`、`trade`
* `strategy_id` / `slot`: 多策略场景下的策略身份
* `symbol`: 当前标的
* `event_time`: 策略事件时间
* `order_id` / `client_order_id`: 在 `on_order` / `on_trade` / `on_reject` 内会自动补齐

最简单的方式仍然是兼容接口：

```python
import akquant

akquant.register_logger(level="INFO")
```

如果你想区分 research / optimize / live 场景，推荐使用结构化配置接口：

```python
import akquant

akquant.configure_logging(
    akquant.LogConfig(
        profile="live",
        level="INFO",
        console=True,
        filename="logs/strategy.log",
        file_level="DEBUG",
        file_json=True,
        file_max_bytes=10_000_000,
        file_backup_count=5,
    )
)
```

如果你要把日志送到日志平台或采集系统，也可以为控制台或文件单独开启 JSON 输出：

* `console_json=True`: 控制台输出 JSON line
* `file_json=True`: 文件输出 JSON line

实践建议：

* 人类阅读的调试信息优先用 `self.log()`
* 需要统一消费 `order/trade/progress/risk` 事件流时，优先用 `run_backtest(..., on_event=...)`
* 如果你在 `on_order`、`on_trade`、`on_reject` 里写 `self.log()`，通常不需要再手动拼接订单 id
* 如果你启用了 `akquant` logger handler，Rust 执行链路里的 warning 也会进入同一套输出。例如保证金不足拒单、收盘过期、取消未知订单、同一切片内 `same-cycle` 延后等日志，会自动带上 `phase=execution`，并在可用时附带 `symbol`、`order_id`、`strategy_id`、`slot`、`event_time_iso`；其中 `event_time_iso` 统一为 UTC ISO 8601

#### 日志级别语义

AKQuant 统一约定各级别的语义，便于按级别过滤与告警：

| 级别 | 语义 | 量化场景示例 |
| :--- | :--- | :--- |
| `DEBUG` | 细粒度诊断，仅排障时开启 | 清理/推断失败的兜底分支 |
| `INFO` | 正常运行的关键节点 | 订单提交/成交/撤单审计、训练进度、快照保存 |
| `WARNING` | 可恢复的降级或非预期但不致命 | 保证金不足拒单、忽略不可撤订单、数据字段非法回退默认值 |
| `ERROR` | 操作失败且不可恢复 | 自定义撮合回调抛异常导致订单未执行、Parquet 数据流读取/解析失败（样本被截断）|
| `CRITICAL` | **系统级致命，需人工立即介入** | 实盘交易前置断连（无法下单）、实盘 runner 因未捕获异常整体停止 |

> `CRITICAL` 只用于「框架已无法安全执行核心职能」的场景。实盘部署时建议对 `CRITICAL` 单独接告警通道（如短信/电话），与普通日志分流。

#### 订单审计与敏感信息

* **订单生命周期审计**：`broker_live` 下每一笔订单的 提交 / 回报 / 成交 / 撤单 / 拒单 都会经 `akquant.audit.order` 命名空间产出结构化 INFO 审计日志（含 `client_order_id`、`order_id`、`event`、`price`、`quantity` 等）。通过 `LogConfig(order_audit_file="logs/orders_audit.log")` 可另存一份纯审计 JSON 流，用于事后对账与复盘——**进程停止后仍可仅凭该文件重建订单生命周期**。
* **敏感信息脱敏**：日志默认对密钥类字段（`password`/`token`/`api_key` 等）全掩码、对账户类字段（`user_id`/`account` 等）保留尾 4 位。此为 handler 层兜底，任何调用点忘记脱敏也不会泄漏；如需关闭，设 `LogConfig(mask_sensitive=False)`。

在控制台里，审计日志的 message 是**自包含**的（如 `fill Buy 100 600000.SH @10.55 [C1->B1 T1]`），一眼可读、不再追加冗余的结构化后缀；而完整结构化字段仍进 JSON 审计文件供机器对账。

#### 日志语言（默认英文，可选中文控制台）

AKQuant 的日志遵循业界惯例（对标 nautilus_trader / structlog）：**message 默认英文**——作为可搜索、可协作、可被告警/日志系统消费的通用契约；**结构化字段永远英文**（`event=order_fill`、`side`、`price`…），语言开关不影响它们。

如果你更习惯中文控制台，可开 `language="zh"`：

```python
akquant.configure_logging(akquant.LogConfig(profile="live", language="zh"))
```

它只把**控制台的订单审计行**按中文模板从结构化字段重新渲染（如 `成交 Buy 100 600000.SH @10.55 [C1→B1 T1]`）；**文件与 JSON 审计流恒为英文**，因此 grep/对账/告警不会因语言分裂。散文类诊断日志（连接/登录/结算等）统一英文，不随该开关变化。

#### 实盘推荐日志配置

高频策略实盘时，逐笔审计（提交/回报/成交）默认 INFO，会在控制台刷屏。推荐把**控制台调高到 `WARNING`**（只看告警/拒单/断连等需要人关注的事件），把**完整 INFO 审计单独落到 `order_audit_file`**（脱机对账、复盘的凭证）：

```python
import akquant

akquant.configure_logging(
    akquant.LogConfig(
        profile="live",
        console=True,
        console_level="WARNING",          # 控制台只留需要人关注的事件
        filename="logs/live.log",         # 主日志（含 INFO）落文件
        file_level="INFO",
        order_audit_file="logs/orders_audit.log",  # 纯订单审计 JSON 流
        order_audit_level="INFO",
        # language="zh",                  # 可选：控制台审计行渲染中文（文件仍英文）
    )
)
```

这样：控制台清爽（拒单 `WARNING`、断连 `CRITICAL` 才跳出来），而每一笔订单的完整生命周期都留在 `orders_audit.log`，进程停止后仍可仅凭它重建与对账。

### 3.2 便捷数据访问 (Data Access)

为了减少代码冗余，`Strategy` 类提供了当前 Bar/Tick 数据的快捷访问属性：

| 属性 | 说明 | 对应原始代码 |
| :--- | :--- | :--- |
| `self.symbol` | 当前标的代码 | `bar.symbol` / `tick.symbol` |
| `self.close` | 当前最新价 | `bar.close` / `tick.price` |
| `self.open` | 当前开盘价 | `bar.open` (Tick 模式为 0) |
| `self.high` | 当前最高价 | `bar.high` (Tick 模式为 0) |
| `self.low` | 当前最低价 | `bar.low` (Tick 模式为 0) |
| `self.volume` | 当前成交量 | `bar.volume` / `tick.volume` |

**示例**：
```python
def on_bar(self, bar):
    # 旧写法
    if bar.close > bar.open: ...

    # 新写法 (更简洁)
    if self.close > self.open:
        self.buy(self.symbol, 100)
```

**`self.freq`：数据周期（只读）**

除了上面这些逐事件属性，`self.freq` 给出**整个会话的数据周期**，取值为回测侧口径
（`"1min"` / `"5min"` / `"1d"` 等）：

```python
def on_bar(self, bar):
    if self.freq == "1d":
        ...                  # 日线逻辑
    elif self.freq is None:
        ...                  # 周期未知：显式处理，不要假设
```

回测侧由 `run_backtest(freq=)` 注入，实盘侧由行情网关声明（klinedata 把自己的
`period="M1"` 转换后注入）。两侧统一到回测口径，因此同一套策略代码在回测与实盘读到
**同一个值**，不必按 broker 写兼容分支。

**拿不到周期时是 `None`**：纯 bar 回测未传 `freq`、CTP 等只有逐笔源的网关、trader-only
broker（无行情通道）都属于这种情形。框架**不从数据推断**周期——相邻 bar 的时间戳差会被
停牌、跨日、午休误导，而一个错误的周期比未知的周期更危险（按周期折年化会静默错一个
数量级）。该属性只读，写入会抛 `AttributeError`：数据粒度由数据源决定，改这个属性不会
真的改变粒度。

### 3.3 定时器 (Timer)

除了底层的 `schedule` 方法，AKQuant 提供了更便捷的定时任务注册方式：

*   **`schedule_daily(time_str, payload)`**: 交易日历上的每个交易日在指定时间触发（非交易日不触发；回测区间内没有行情的交易日也触发）。
    *   **回测与实盘同一语义**: 回测按数据覆盖范围内的日历交易日预生成所有触发时间；实盘只登记下一次，触发后按交易日历调度下一次。
    *   **未配置 `trading_calendar` 时的缺省日历**: 中国时区用内置的交易所日历（节假日不触发）；回测里数据出现过行情的日期也算交易日，超出内置日历范围或非中国时区的自定义时段表以数据为准。`ALWAYS_OPEN`（非中国时区的缺省）每天都算交易日：回测只取有行情的日子（周末无数据就不触发），实盘则周末也会触发并告警一次；美股等周末休市的市场请传 `trading_calendar`。
    *   **首日规则**: 回测中在 `on_start` 里登记的任务从首个行情事件起生效，首日早于该时刻的时点不触发；实盘在盘前等生命周期事件上也会登记（前提是策略重写了 `on_pre_open` / `on_before_trading` / `on_after_trading` 之一；都没重写时，生命周期事件不派发给策略，任务仍在首个行情事件登记）。
*   **`schedule_weekly(time_str, payload)`** / **`schedule_monthly(time_str, payload)`**: 在每周/每月的**首个交易日**（按交易日历，节假日自动顺延）触发，回测与实盘都可用；实盘触发后调度到下周/下月首个交易日。
*   **`schedule(trigger_time, payload)`**: 在指定时间点（一次性）触发。月末、偏移、每两周等非常规节奏，可用 `self.trading_days` 与 `nth_trading_day_of_month/week` 等日历辅助自行枚举，再逐个调 `schedule`。

> 提示：若目的是横截面/定期调仓，优先使用 `on_cross_section`（由框架托管、成交时序对齐）；`schedule_*` + `on_timer` 面向通用自定义时点任务。

```python
def on_start(self):
    # 每天 14:55:00 触发收盘检查
    self.schedule_daily("14:55:00", "daily_check")

    # 在特定日期时间触发
    self.schedule("2023-01-01 09:30:00", "special_event")

def on_timer(self, payload):
    if payload == "daily_check":
        self.log("Running daily check...")
```

### 3.4 横截面策略推荐范式 (Cross-Section Pattern)

AKQuant 的 `on_bar` 按“单事件流”逐条触发。若你要做多标的横截面比较（轮动、排序、打分），推荐使用日界钩子，由框架保证“每天最多一次”的触发语义：用 `on_before_trading` 做“前一交易日信息可见”的盘前横截面准备与调仓；若需“看到当日所有标的的当拍 bar 后再同周期调仓”，用 `on_cross_section`。

推荐步骤：

1. 在 `on_start` 中定义 `universe` 并订阅标的。
2. 在 `on_before_trading` 中遍历 `universe` 计算分数。
3. 在 `on_before_trading` 中统一选股与调仓。

```python
class CrossSectionStrategy(Strategy):
    lookback = IntParam(20, ge=1, le=500, title="回看周期")

    def on_start(self):
        self.universe = ["sh600519", "sz000858", "sh601318"]
        self.warmup_period = self.params.lookback + 1
        for symbol in self.universe:
            self.subscribe(symbol)

    def on_before_trading(self, trading_date, timestamp):
        history_map = self.get_history_symbols(
            count=self.params.lookback,
            symbols=self.universe,
            field="close",
        )
        scores = {}
        for symbol, closes in history_map.items():
            if len(closes) < self.params.lookback:
                continue
            scores[symbol] = (closes[-1] - closes[0]) / closes[0]
        if not scores:
            return
        self.rebalance_to_topn(
            scores=scores,
            top_n=2,
            weight_mode="score",
            long_only=False,
        )
```

完整示例见：`examples/strategies/05_stock_momentum_rotation_timer.py`（`on_before_trading`）、`examples/strategies/09_stock_momentum_rotation_after_bar.py`（`on_cross_section`）以及 `examples/strategies/07_stock_momentum_rotation_on_timer.py`（`on_timer` 固定时点版本）。

### 3.5 横截面方案 B：每个时间片执行一次（`on_bars`） {: #on-bars }

策略每根 bar（日线、分钟线）都要对全部标的统一处理时，重写 `on_bars(batch)`：同一时间片的 bar 到齐后框架回调一次，`batch` 是这一片的全部 bar。（实验性，接口可能调整。）

```python
from akquant import BarBatch

class CrossSectionBarsStrategy(Strategy):
    lookback = IntParam(20, ge=1, le=500, title="回看周期")

    def on_start(self):
        self.warmup_period = self.params.lookback + 1

    def on_bars(self, batch: BarBatch):
        scores = {}
        for bar in batch:  # 只含本片有 bar 的标的，按 symbol 升序
            closes = self.get_history(count=self.params.lookback, symbol=bar.symbol, field="close")
            scores[bar.symbol] = (closes[-1] - closes[0]) / closes[0]
        best = max(scores, key=lambda s: scores[s])
        self.order_target_percent(target_percent=0.95, symbol=best)
```

`BarBatch` 的内容：

| 成员 | 说明 |
| :--- | :--- |
| `batch.timestamp` | 时间片时刻（纳秒），即其中每根 bar 的 `timestamp` |
| `batch.bars` / `for bar in batch` | 本片的 bar，按 `symbol` 升序 |
| `batch["600000"]` / `batch.get("600000")` / `"600000" in batch` | 按标的取；本片没有时前者抛 `KeyError`，`get` 返回 `None` |
| `batch.symbols` | 本片有 bar 的标的 |
| `batch.missing` | 此前出现过、本片没有可用 bar 的标的（停牌、无成交、迟到，或仍在预热期）；从未出现过的标的不列入 |
| `batch.flush_reason` | 派发原因：`"boundary"` / `"complete"` / `"watermark"` / `"deadline"`，见下 |

触发时机：

*   **回测**（以及 `broker="replay"`）：时间片结束、下一片开始之前触发（`flush_reason="boundary"`）。缺 bar 的时间片照常触发，最后一个时间片也触发。在其中下的单，与在本片最后一根 `on_bar` 里下单同一口径：默认下一根开盘成交，`CurrentClose()` 按本片收盘价成交。
*   **实盘**：此前见过的标的在本片全部到齐时立即触发（`"complete"`）；否则等到时间片时刻 + `bars_deadline_seconds`（`"deadline"`）；截止前先收到更晚时间片的 bar 也会触发（`"watermark"`，此时取历史已能看到那根更晚的 bar）。第一个时间片没有“此前见过的标的”可比，只能等截止时间。
*   `bars_deadline_seconds` 是策略类属性，默认 5 秒，须大于行情源自己的补发延迟：由报价本地合成 K 线的行情网关（如 klinedata），对没有后续报价的标的要在 K 线结束 2～3 秒后才补发这根 bar。有标的停牌时，实盘每个时间片都会等满截止时间。
*   截止之后才到的 bar 只触发 `on_bar`，不补进已派发的批次，每个标的告警一次。实盘会话停止时尚未派发的最后一片不派发。

几点约定：

*   与 `on_bar` 同时重写时，先逐根调用 `on_bar`，再调用 `on_bars`。
*   批次只含基础周期的 bar；`subscribe_bars` 的窗口 bar 不进批次。仍在预热期内的 bar 不进批次（该标的列在 `batch.missing`），全部在预热期内的时间片不触发。
*   回调不属于某个标的：`self.current_bar` 为 `None`，多标的指标用 `ind.of(symbol)[0]` 取值。
*   函数式写法：`run_backtest(..., on_bars=fn)` / `run_live(..., on_bars=fn)`，签名 `fn(ctx, batch)`。

!!! warning "不要在 `on_bar` 里自己数“攒满 N 根”"
    `on_bar` 里按 `timestamp` 缓存、攒满全部标的才执行的写法，只要有一个标的停牌或缺 bar，那一片就凑不齐、整片不触发，而且没有任何提示。改成“见到下一个时间戳再处理上一片”也不对：这时下一片的第一根 bar 已经进了历史，取到的是未来数据，最后一片也永远不触发。

完整示例见：`examples/strategies/06_stock_momentum_rotation_bucket.py`。

### 3.6 方案选型对照 (A vs B)

| 维度 | 方案 A：日界钩子 / `on_timer` | 方案 B：`on_bars` |
| :--- | :--- | :--- |
| 触发方式 | 每个交易日一次，或固定时点（如 14:55） | 每个时间片一次 |
| 缺 bar 的标的 | 不影响触发 | 不影响触发，列在 `batch.missing` |
| 实现复杂度 | 低 | 低 |
| 适用场景 | 日频/定时调仓 | 每根 bar 都要跨标的处理（分钟级轮动、截面因子） |
| 常见风险 | 定时器时间与数据频率不匹配 | 实盘截止时间小于行情源补发延迟，批次总是缺标的 |

建议：每天或固定时点调仓用方案 A；每根 bar 都要处理用方案 B。

### 3.7 横截面常见坑位清单

*   **停牌/缺失数据**：某些标的当根无 Bar 时，`on_bars` 照常触发，缺的标的列在 `batch.missing`；打分前决定是跳过还是沿用上一根的值。
*   **Universe 漂移**：成分股调整后若仍用旧列表，会出现权重与真实池不一致；建议定期刷新并记录生效日期。
*   **调仓时点与成交策略错配**：例如 `fill_policy=NextOpen()` 时，收盘时点信号会在下一根撮合；若用 `CurrentClose(...)`，应结合 `timer_fill_timing` 明确 timer 是否当期成交。
*   **历史长度不足**：新上市或停牌恢复标的数据窗口不完整；评分前统一做 `len(closes)` 检查并跳过不足样本。
*   **仓位未收敛**：多标的先卖后买若资金未及时释放，可能导致买入不足；可采用目标仓位 API 并在下一时点二次收敛。

完整上线检查可参考：[横截面策略实战清单](cross_section_checklist.md)。

## 5. 策略风格选择 {: #style-selection }

AKQuant 提供了两种风格的策略开发接口：

风格选择建议可参考：[策略风格决策指南](../advanced/strategy_style_decision.md)。

| 特性 | 类风格 (推荐) | 函数风格 |
| :--- | :--- | :--- |
| **定义方式** | 继承 `akquant.Strategy` | 定义 `initialize` + `on_bar`（必选），可选 `on_start` / `on_stop` / `on_tick` / `on_order` / `on_trade` / `on_timer` |
| **适用场景** | 复杂策略、需要维护内部状态、生产环境 | 快速原型验证、迁移 Zipline/Backtrader 策略 |
| **代码结构** | 面向对象，逻辑封装性好 | 脚本化，简单直观 |
| **API 调用** | `self.buy()`, `self.ctx` | `ctx.buy()`, `ctx` 作为参数传递 |

### 5.1 函数式回调触发前提

| 回调 | 触发前提 | 说明 |
| :--- | :--- | :--- |
| `on_bar(ctx, bar)` | 回测数据流产生 Bar 事件 | 函数式策略的必选主回调 |
| `on_start(ctx)` | 回测启动时触发 | 对齐类策略 `on_start` 生命周期 |
| `on_stop(ctx)` | 回测结束时触发 | 对齐类策略 `on_stop` 生命周期 |
| `on_tick(ctx, tick)` | 回测数据流产生 Tick 事件 | 仅 Bar 数据集不会触发 Tick 回调 |
| `on_order(ctx, order)` | 策略上下文中观察到订单状态变化 | 每轮事件循环中先于主事件回调触发 |
| `on_trade(ctx, trade)` | `recent_trades` 中出现成交回报 | 框架会进行成交去重，避免重复触发 |
| `on_expiry(ctx, event)` | 引擎实际执行到期结算/移除 | 仅在 `expiry_date` 驱动的结算真正发生后触发，且触发时账户状态已更新 |
| `on_pre_open(ctx, event)` | 交易日首个时段开始前 1ns，由交易日生命周期定时器触发（A 股 09:14:59.999…） | 适合函数式“盘前决策，本次 open 成交”场景 |
| `on_timer(ctx, payload)` | 已注册的定时器到点触发 | 支持单次定时与每日定时 payload |

### 5.2 类风格 vs 函数式回调对照

| 类风格 | 函数式 | 说明 | 推荐示例 |
| :--- | :--- | :--- | :--- |
| `on_start(self)` | `on_start(ctx)` | 生命周期起点，两种风格都支持 | `examples/08_event_callbacks.py`、`examples/23_functional_callbacks_demo.py` |
| `on_stop(self)` | `on_stop(ctx)` | 生命周期终点，两种风格都支持 | `examples/textbook/ch05_strategy.py` |
| `on_bar(self, bar)` | `on_bar(ctx, bar)` | 主策略入口，两种风格都支持 | `examples/01_quickstart.py`、`examples/23_functional_callbacks_demo.py` |
| `on_tick(self, tick)` | `on_tick(ctx, tick)` | Tick 事件入口，两种风格都支持 | `examples/51_class_tick_callbacks_demo.py`、`examples/24_functional_tick_simulation_demo.py` |
| `on_order(self, order)` | `on_order(ctx, order)` | 订单状态回调，两种风格都支持 | `examples/08_event_callbacks.py` |
| `on_trade(self, trade)` | `on_trade(ctx, trade)` | 成交回报回调，两种风格都支持 | `examples/08_event_callbacks.py` |
| `on_expiry(self, event)` | `on_expiry(ctx, event)` | 到期结算回调，两种风格都支持 | `examples/49_on_expiry_demo.py` |
| `on_pre_open(self, event)` | `on_pre_open(ctx, event)` | 盘前开盘语义回调，两种风格都支持 | `examples/52_pre_open_demo.py` |
| `on_timer(self, payload)` | `on_timer(ctx, payload)` | 定时器回调，两种风格都支持 | `examples/08_event_callbacks.py`、`examples/23_functional_callbacks_demo.py` |
| `on_resume(self)` | `on_resume(ctx)` | 热启动恢复钩子，两种风格都支持；仅在从快照恢复时触发，且先于 `on_start` | `examples/21_warm_start_demo.py`、`examples/56_functional_warm_start_demo.py` |
| `on_reject(self, order)` | `on_reject(ctx, order)` | 拒单回调，两种风格都支持 | `examples/08_event_callbacks.py`、`examples/50_framework_hooks_demo.py` |
| `on_before_trading(self, trading_date, timestamp)` | `on_before_trading(ctx, trading_date, timestamp)` | 交易日前边界钩子，两种风格都支持 | `examples/50_framework_hooks_demo.py` |
| `on_after_trading(self, trading_date, timestamp)` | `on_after_trading(ctx, trading_date, timestamp)` | 交易日后边界钩子，两种风格都支持 | `examples/50_framework_hooks_demo.py` |
| `on_cross_section(self, trading_date, timestamp)` | `on_cross_section(ctx, trading_date, timestamp)` | 当日可见语义的横截面同周期调仓钩子，两种风格都支持 | `examples/strategies/09_stock_momentum_rotation_after_bar.py` |
| `on_bars(self, batch)` | `on_bars(ctx, batch)` | 每个时间片一次的批量回调，两种风格都支持 | `examples/strategies/06_stock_momentum_rotation_bucket.py` |
| `on_portfolio_update(self, snapshot)` | `on_portfolio_update(ctx, snapshot)` | 账户快照回调，两种风格都支持 | `examples/50_framework_hooks_demo.py` |
| `on_error(self, error, source, payload)` | `on_error(ctx, error, source, payload)` | 用户异常回调，两种风格都支持 | `examples/22_strategy_runtime_config_demo.py` |
| `on_train_signal(self, context)` | `on_train_signal(ctx)` | ML 滚动训练钩子，两种风格都支持；仅在 ML 滚动训练窗口触发时调用 | `examples/10_ml_walk_forward.py`、`examples/55_functional_ml_walk_forward.py` |

建议：

*   如果你只是做快速原型，且只依赖 `on_bar/on_tick/on_order/on_trade/on_timer`，函数式入口通常更轻量。
*   如果你的目标是“盘前信号，本次 open 成交”，函数式入口现在也可以直接使用 `on_pre_open(ctx, event)`。
*   如果你使用 checkpoint 热启动，函数式入口现在也支持 `on_resume(ctx)`，适合恢复外部连接或非持久化资源，参考 `examples/56_functional_warm_start_demo.py`。
*   如果你做 ML walk-forward，函数式入口现在也支持 `on_train_signal(ctx)`，可用于自定义训练或仅记录训练窗口，参考 `examples/55_functional_ml_walk_forward.py`。
*   如果你偏好脚本式策略，函数式入口现在也支持 `on_reject/on_before_trading/on_after_trading/on_cross_section/on_portfolio_update` 这批框架级钩子。

### 5.3 给函数式策略传参数 {: #functional-params }

函数式策略没有参数字段，要交给策略的值经 `context` 传入。每个键会成为 `ctx` 上的属性，从 `initialize` 起就能读到：

```python
import akquant as aq


def initialize(ctx):
    ctx.counter = 0


def on_bar(ctx, bar):
    ctx.counter += 1
    if bar.close > ctx.threshold and ctx.get_position(bar.symbol) == 0:
        ctx.buy(bar.symbol, 100)


result = aq.run_backtest(
    data=data_feed,
    strategy=on_bar,
    initialize=initialize,
    symbols="TEST",
    context={"threshold": 10.5},
)
```

不要把值直接写成关键字参数（`run_backtest(..., threshold=10.5)`）。0.4.20 之前这样的参数会被静默丢弃，回测照常跑完但策略收不到；0.4.20 起抛 `TypeError: Unknown run_backtest argument(s): threshold`（`strict_strategy_params=False` 时告警后忽略，策略同样收不到）。`strategy` 传策略实例时也一样：参数在构造实例时给出，或者改传策略类。

`context` 的键不能以 `_framework_` 或双下划线开头，也不能是 `run_info`、`is_live`。

### 5.4 相关示例

*   函数式回调基础示例：`examples/23_functional_callbacks_demo.py`
*   函数式 Tick 回调模拟示例：`examples/24_functional_tick_simulation_demo.py`
*   run_live 支持函数式入口与多 slot 编排：`run_live(strategy_cls=on_bar, strategy_id="alpha", strategies_by_slot={"beta": OtherStrategy}, initialize=..., on_tick=..., on_order=..., on_trade=..., on_expiry=..., on_timer=...)`
*   回测多 slot 与策略级风控映射建议使用集中式 `BacktestConfig(strategy_config=StrategyConfig(...))`：`docs/zh/advanced/multi_strategy_guide.md`
*   broker_live 函数式下单示例：`examples/39_live_broker_submit_order_demo.py`
*   broker_live 默认执行语义为 `strict`，可通过 `gateway_options={"execution_semantics_mode": "strict"}` 显式声明
*   函数式多策略 slot + 风控示例：`examples/40_functional_multi_slot_risk_demo.py`
*   run_live 多策略 slot 编排示例：`examples/41_live_multi_slot_orchestration_demo.py`
*   运行后可分别观察输出标记：
    *   `done_functional_callbacks_demo`
    *   `done_functional_tick_simulation_demo`

## 6. 编写类风格策略 (Class-based) {: #class-based }

这是 AKQuant 推荐的策略编写方式，结构清晰，易于扩展。

### 6.1 数据预热 (Warmup Period)

在计算技术指标（如 MA, RSI）时，需要一定长度的历史数据。AKQuant 提供了 `warmup_period` 机制来自动处理数据预加载。

*   **静态设置 (推荐)**: 在类中定义 `warmup_period = N`。
*   **动态设置**: 在 `__init__` 中设置 `self.warmup_period = N`。
*   **自动推断**: 如果使用内置指标，框架会尝试自动计算所需长度（但显式设置更安全）。

### 6.2 历史数据获取

*   **`self.get_history(count, ...)`**: 返回 `numpy.ndarray`，性能最高，适合计算指标。
*   **`self.get_history_timestamps(count, ...)`**: 返回策略时区的 `pandas.DatetimeIndex`，与 `get_history` / `get_history_df` 逐行对齐；支持基础 bar、tick 和已订阅的全部窗口周期（`Nmin` / `Nh` / `1d` / `1w` / `1mon`），预热不足左侧补 `NaT`。时间戳就是每根 bar/tick 的标签时刻（窗口取窗口标签，周/月取周期最后一个交易日收盘标签），`freq` 语义、自动定档与盘前 cutoff 同 `get_history`。
*   **`self.get_history_df(count, ...)`**: 默认返回包含 OHLCV 五列的 `pandas.DataFrame` + `RangeIndex`，与旧版一致，适合把历史当作数值特征矩阵。传 `include_timestamp=True` 时在首列增加 `timestamp` 列（策略时区，与 `get_history_timestamps` 同值、逐行对齐），仍保留 `RangeIndex`；列名统一用 `timestamp`，与 `Bar.timestamp` 和历史序列的时间戳命名一致（`date`/`time`/`datetime` 只是输入列名的别名）。
*   **保留长度（框架为每个标的保留多少根历史）**：回测里取 `history_depth`、`warmup_period` 与指标推断预热期中的最大值。实盘（`run_live`）按 `history_depth` 设置，`warmup_period` 不直接设定历史深度：开启自动预加载时（行情源提供 `history_provider`，如 klinedata，默认开启），它只参与计算预加载根数（取 3 倍推断预热期、500、`warmup_period` 与 `history_depth` 中的最大值，有上限），预加载完成后历史按实际预加载的根数开启；没有预加载时，在调用 `set_history_depth` 之前 `get_history` 会报 “History tracking is not enabled”。需要历史的实盘策略请显式调用 `self.set_history_depth(N)`。
*   **请在 `__init__` / `on_start` 里设置历史深度**：运行中（开跑后）才第一次调用 `set_history_depth(N)` 时，调用之前的行情不会补回，需再积累 N 根 bar 才完整。
*   **`count` 超过保留长度时会自动加长并告警一次**：`count` 更大时，框架第一次遇到就把保留长度加到 `count`，并打一条告警给出该设的值；加长之前已丢掉的数据补不回来，此后满 `count` 根 bar 起才是完整数据。请按告警在 `on_start` 里调用 `self.set_history_depth(N)` 提前设置（回测与实盘都生效）。预热期数据还不够（数值前面补 NaN、时间戳前面补 NaT）是正常情况，不会告警。自动加长有上限：取 10000 与显式声明的 `history_depth` / `warmup_period` 中的较大值；`count` 超过上限时不再加长，单独告警一次，照旧前面补 NaN/NaT，以免 `get_history(self.bars_held)` 这类随时间增长的 `count` 让实盘里的缓冲区无限增长。

**`freq` 参数（tick/bar 双流下按需选择粒度）**

`get_history` / `get_history_symbols` / `get_history_fields` / `get_history_timestamps` / `get_history_df` / `get_rolling_data` 都接受
`freq='tick'` / `freq='bar'` / `freq=None`（默认），以及 `subscribe_bars` 已订阅的窗口周期（`Nmin` / `Nh` / `1d` / `1w` / `1mon`；未订阅的窗口周期报错并提示先订阅）：

*   只有 bar、或只有 tick 的单流场景下 `freq=None` 取该 symbol 唯一存在的那条序列。
*   **双流**（该 symbol 同时存在 bar 与 tick 两条并列序列）下，`freq=None` 按**当前所处的回调**自动定档：
    在 `on_bar` 里等价于 `freq='bar'`，在 `on_tick` 里等价于 `freq='tick'`。所以按单流写法写的策略代码
    在双流下照常工作，不必为了「可能有 tick」而到处补 `freq`。
*   **行情回调之外**（`on_timer`、`on_before_trading`、自建线程等）无从推断你想要哪一条，双流下省略 `freq`
    仍报 `ValueError`，要求显式指定——不会静默选一条给你。未识别的 `freq` 取值同样报错，不兜底成 `'bar'`。
*   `freq='tick'` 时 `field` 只支持 `price`/`close`/`volume`——tick 没有 `open`/`high`/`low`，请求这些字段会
    抛 `ValueError`（此前会静默返回退化 OHLC，`price` 冒充 `high`，属于本次的破坏性变更）。`get_history_df`
    与 `get_rolling_data` 固定取 OHLCV 五字段，因此在显式 `freq='tick'` 下必然报错，请改用
    `self.get_history(count, symbol, field='price', freq='tick')` 取成交价序列；逐笔时间用
    `self.get_history_timestamps(count, symbol, freq='tick')`，它不受 OHLCV 字段限制。

```python
def on_bar(self, bar):
    # 双流下也不必传 freq: 在 on_bar 里省略即 freq='bar'
    closes = self.get_history(20, bar.symbol, "close")

def on_tick(self, tick):
    # 在 on_tick 里省略即 freq='tick'
    prices = self.get_history(20, tick.symbol, "price")

def on_timer(self, name):
    # 行情回调之外必须显式指定, 否则双流下报错
    closes = self.get_history(20, "600000.SH", "close", freq="bar")
```

> **为什么「只写 `on_bar`」也算双流**：tick 序列由引擎无条件写入历史缓冲区，与策略是否覆写 `on_tick`
> **无关**。所以只要订阅了 tick 流（回测 `run_backtest(data=[Tick, ...], freq="1min")`，或实盘
> `gateway_options={"emit_ticks": True}`），哪怕策略里根本没有 `on_tick`、从不读 tick，该 symbol 也同时
> 存在两条序列。上面这条按回调定档的规则正是为这种情形而设——否则你会在一个「不知道存在」的维度上
> 被要求做选择。

### 6.3 完整示例

```python
from akquant import Strategy, Bar, IntParam
import numpy as np

class MyStrategy(Strategy):
    # 声明需要的预热数据长度 (例如 20日均线需要至少 20 根 Bar)
    warmup_period = 20

    # 可外部调整的参数用类体内联字段声明（构造函数签名不再是参数入口）
    ma_window = IntParam(20, ge=2, le=500, title="均线窗口")

    def on_start(self):
        # 如果参数影响预热长度，在 on_start 里动态覆盖（此时 self.params 已就绪，
        # 且引擎会在读取 warmup_period 之前先调用 on_start）
        self.warmup_period = self.params.ma_window + 5

        # 显式订阅数据
        self.subscribe("600000")

    def on_bar(self, bar: Bar):
        # 1. 获取历史数据
        # 返回 numpy array: [close_t-N, ..., close_t-1, close_t]
        history = self.get_history(count=self.params.ma_window, symbol=bar.symbol, field="close")

        # 检查数据是否足够 (虽然 warmup_period 会保证，但防御性编程是好习惯)
        if len(history) < self.params.ma_window:
            return

        # 计算均线
        ma_value = np.mean(history)

        # 2. 交易逻辑
        # 获取当前持仓 (使用 Position Helper 或 get_position)
        pos = self.get_position(bar.symbol)

        if bar.close > ma_value and pos == 0:
            self.buy(symbol=bar.symbol, quantity=100)
        elif bar.close < ma_value and pos > 0:
            self.sell(symbol=bar.symbol, quantity=100)
```

### 6.4 参数声明 (Parameter Declaration) {: #param-declaration }

AKQuant 推荐用**内联字段**声明策略参数：直接在类体内用 `IntParam` /
`FloatParam` / `BoolParam` / `StrParam` / `ChoiceParam` / `DateRangeParam` /
`ListParam` 赋值，无需再单独定义 `ParamModel` 子类或手写 `__init__` 签名。

```python
from akquant import IntParam, PrecomputedIndicator, Strategy


class SMACrossStrategy(Strategy):
    """双均线交叉策略（内联参数声明）。"""

    fast_period = IntParam(10, ge=2, le=200, title="快线周期")
    slow_period = IntParam(30, ge=3, le=500, title="慢线周期")

    def on_start(self):
        # 派生初始化（如指标）统一放在 on_start，此时 self.params 已就绪
        self.sma_fast = PrecomputedIndicator(
            "sma_fast",
            lambda df: df["close"].rolling(self.params.fast_period).mean(),
        )
        self.sma_slow = PrecomputedIndicator(
            "sma_slow",
            lambda df: df["close"].rolling(self.params.slow_period).mean(),
        )
        self._indicators = [self.sma_fast, self.sma_slow]

    def on_bar(self, bar):
        fast = self.sma_fast.get_value(bar.symbol, bar.timestamp)
        slow = self.sma_slow.get_value(bar.symbol, bar.timestamp)
        qty = self.get_position(bar.symbol)
        if fast > slow and qty <= 0:
            self.buy(symbol=bar.symbol, quantity=100)
        elif fast < slow and qty > 0:
            self.sell(symbol=bar.symbol, quantity=100)
```

要点：

*   **只读访问**：所有内联字段在实例构造期就已校验完成，统一经
    `self.params.<name>` 访问（例如 `self.params.fast_period`）；`self.params`
    是 frozen 对象，不支持在运行期赋值修改。
*   **派生初始化放 `on_start`**：需要基于参数派生的对象（指标、缓存结构等），
    应在 `on_start` 中读取 `self.params.<name>` 后再构造，而不是在类体里
    （类体执行时还没有实例）。`__init__` 里其实已经能读到 `self.params`（它在
    `__new__` 里注入），推荐 `on_start` 的原因是订阅、指标声明要放在这里，账户
    资金与持仓也是从这里起才读得到，且热启动恢复会重跑 `on_start` 而不重跑
    `__init__`。
    **注意 resume 语义**：`on_start` 在热启动（从快照恢复）时也会被调用，而
    `__init__` 不会——这意味着原本「每个对象只跑一次」的初始化搬进 `on_start`
    后变成「每次运行都跑一次，含 resume」。计数器、缓存、已建仓记录等
    per-object 累积状态必须放进 `if not self.is_restored:` 分支，否则热启动会
    把它们静默重置；纯粹的对象重建（如重新构造指标实例本身）不受影响，可放在
    `on_start` 顶层无条件执行。完整示例见 `examples/21_warm_start_demo.py`。
*   **静态类型需要**：如果你希望 IDE/mypy 能推断具体字段类型，可以显式标注
    右侧表达式的类型，例如 `fast: int = IntParam(10, ge=2, le=200)`。
*   **与优化联动**：`run_grid_search(..., param_grid={...})` 的
    `param_grid` 键名必须和内联字段名完全一致；键名拼写错误或取值越界
    （超出 `ge`/`le`、不在 `choices` 内）都会在校验阶段直接报错，而不是
    静默忽略。`strategy_params` 传入的值同样校验。
*   `get_strategy_param_schema(StrategyCls)` 可导出参数的 JSON Schema；
    `validate_strategy_params(StrategyCls, payload)` 可在构造策略前单独校验
    一份参数字典，两者都读取同一套内联字段声明，不需要额外维护 Schema。

完整可运行示例见：`examples/02_parameter_optimization.py`。

#### 参数类型一览

| 声明函数 | 取值 | 说明 |
|---|---|---|
| `IntParam(default, *, ge=None, le=None, title=None, description=None)` | 整数 | `ge` / `le` 为上下限（含端点） |
| `FloatParam(default, *, ge=None, le=None, title=None, description=None)` | 小数 | 同上 |
| `BoolParam(default, *, title=None, description=None)` | 布尔 | |
| `StrParam(default, *, title=None, description=None)` | 任意字符串 | 首尾空白会被去掉 |
| `ChoiceParam(default, *, choices, title=None, description=None)` | `choices` 里的一项 | 单选；每一项都是字符串 |
| `DateRangeParam(*, default=None, title=None, description=None)` | `DateRange` 或 `None` | 日期区间，含 `start` / `end` |
| `ListParam(default=None, *, item_type=str, title=None, description=None)` | 列表 | `item_type` 为元素类型 |

签名里 `*` 之后的参数只能按关键字传：`ChoiceParam("trend", choices=["trend", "revert"])`
是对的，`ChoiceParam("trend", ["trend", "revert"])` 会报 `TypeError`；`DateRangeParam`
的 `default` 同理。`title` 是参数在界面上的显示名，`description` 是补充说明。

字符串、单选、日期区间三种参数的用法：

```python
from akquant import ChoiceParam, DateRange, DateRangeParam, Strategy, StrParam


class RegimeStrategy(Strategy):
    mode = ChoiceParam("trend", choices=["trend", "revert"], title="交易模式")
    note = StrParam("对照组", title="备注")
    window = DateRangeParam(
        default=DateRange(start="2024-01-01", end="2024-06-30"), title="交易区间"
    )

    def on_bar(self, bar):
        # bar.timestamp 是 UTC 纳秒整数，先转成本地时间再取日期
        today = self.to_local_time(bar.timestamp).date()
        window = self.params.window
        if not (window.start <= today <= window.end):
            return
        if self.params.mode == "trend":
            ...  # 顺势逻辑
        else:
            ...  # 反转逻辑
```

外部传值时，日期区间写成带 `start` / `end` 的字典：

```python
strategy_params = {
    "mode": "revert",
    "note": "实验组",
    "window": {"start": "2024-02-01", "end": "2024-04-30"},
}
```

*   **`StrParam`**：接受任意字符串，不做类型转换，传数字会报错。只允许固定的几个
    取值时用 `ChoiceParam`。
*   **`ChoiceParam`**：取值必须是 `choices` 里的一项，否则在构造策略（以及
    `param_grid` 校验）时报错并列出可选值。默认值也必须在 `choices` 内，否则类定义时
    就报错。取值是字符串，数字选项请写成 `"1"` 这样的形式。
*   **`DateRangeParam`**：`start` / `end` 写日期（`"2024-01-01"`）读出来是
    `datetime.date`，带时间（`"2024-01-01 09:30:00"`）读出来是 `datetime.datetime`，
    比较时两边类型要一致；`end` 早于 `start` 会报错。不给 `default` 时参数可空：默认
    `None`，外部也可以显式传 `None`，策略里用之前要判空；给了 `default` 则恒有值。
*   **日期区间参数不会限制回测区间**：它只是策略自己读取的一个参数。回测的起止
    时间由 `run_backtest(start_time=..., end_time=...)` 决定。

### 6.4b 运行信息（`self.run_info`） {: #run-info }

`self.run_info` 是调用方传给这次运行的信息，策略只能读、不能改。`run_backtest`、`run_live`、`run_grid_search`、`run_walk_forward`、`run_from_checkpoint` 都接受同名参数 `run_info=`。框架不解释其中的键，放什么由启动运行的程序决定。例如托管策略的平台可以放入运行者的用户标识，策略据此自己判断是否允许运行：

```python
import akquant as aq

ALLOWED_USERS = {"user-001", "user-002"}


class MyStrategy(aq.Strategy):
    def on_start(self):
        user = self.run_info.get("user_id")
        if user not in ALLOWED_USERS:
            raise PermissionError(f"用户 {user!r} 没有使用本策略的权限")

    def on_bar(self, bar):
        pass


aq.run_backtest(data=df, strategy=MyStrategy, run_info={"user_id": "user-001"})
```

`user_id` 只是示例键名（其他如 `account`、`mode`），框架不强制任何键。

*   **可用时机**：从 `on_start` 起，每个回调都能读到；策略类的 `__init__` 里还没交给引擎，读到空映射。没传时也是空映射，所以上例在没传 `run_info` 时同样拒绝运行。函数式策略用 `ctx.run_info`，`initialize` 里也可读。
*   **只读**：内容是传入值的深拷贝，嵌套字典同样不能改，列表变成 `tuple`；`self.run_info = ...` 抛 `AttributeError`。需要可改的副本时先复制，如 `dict(self.run_info)`。
*   **取值**：键为字符串，值只能是 `str` / `int` / `float` / `bool` / `None` 及由它们组成的 `list` / `tuple` / `dict`，否则在入口处报错。
*   **范围**：多槽位策略与指标脚本读到同一份；网格搜索的子进程同样收到；存档不保存它，续跑以本次传入的为准。
*   **拒绝运行**：在 `on_start` 里抛异常即可。回测时 `run_backtest` 把异常原样抛给调用方，一根 K 线都不跑；实盘时会话以错误中止，`run_live` 不向外抛出，异常连同堆栈记在 CRITICAL 日志里。
*   **与 `context` 的区别**：`context` 把每个键设成可写的策略属性，用来传策略参数；`run_info` 只读、单独一个命名空间，两者互不影响。
*   **同一实例只执行一次 `on_start`**：同一个策略实例再次交给 `run_backtest` / `run_live` 时不会重新执行 `on_start`（`run_info` 的值会换成新的，但写在 `on_start` 里的校验不再运行）。宿主每次运行应传策略类或新建的实例。
*   **同一进程里的其他代码**：只读保护挡的是无意的改动。同一个 Python 进程里运行的任何策略、指标脚本都有办法改掉别的策略读到的值（运行入口会拦下对 `run_info` 属性本身的替换，但拦不住所有手段）。用它做权限判断时，宿主应让互不信任的代码各自在独立进程里运行。
*   **JSON 与网格缓存**：`self.run_info` 是只读映射，不是 `dict`，`json.dumps` 前先转换（`dict(self.run_info)`，有嵌套时逐层转）。`run_grid_search(db_path=...)` 的断点续跑缓存按参数组合识别，不含 `run_info`：换一个 `run_info` 重跑会直接取到缓存结果、不再执行策略，不同用户请用不同的 `db_path`。

!!! warning "这种校验能防什么、不能防什么"
    *   **校验写在策略源码里**：能拿到并修改源码的人，删掉这几行就能绕过。它只在使用者改不了源码（如策略托管在平台上运行）或防止误用的场景下有约束力。
    *   **`run_info` 是调用 `run_backtest` / `run_live` 的程序传进来的**：本地直接跑脚本时，调用者想填什么就填什么。它只和启动这次运行的宿主程序一样可信：只有宿主从验证过的身份信息里填入、且不让使用者自行覆盖时，才适合用于权限判断。

### 6.4c 实盘状态变量（`state_variables`） {: #state-variables }

实盘进程重启后，策略自己的变量默认从头开始。把要跨会话保留的属性名列在 `state_variables` 里，并给 `run_live` 传 `state_store`：

```python
class MyStrategy(Strategy):
    state_variables = ("phase",)

    def on_start(self):
        self.phase = "idle"  # 初值；上一次会话保存过时会被覆盖

    def on_bar(self, bar):
        if self.phase == "idle":
            self.buy(symbol=bar.symbol, quantity=100)
            self.phase = "entered"
            self.save_state()  # 下单后立即落盘，不等成交回调


run_live(strategy_cls=MyStrategy, ..., state_store="state/my_strategy.json")
```

框架在每批成交回调之后与会话结束时自动保存，下一次会话在 `on_start` 之后恢复。只保存列出的属性；持仓、资金以柜台为准，重启后请用 `self.get_position()` 与状态变量核对。取值须能无损写入 JSON（数、字符串、布尔、`None`、列表、字符串键的字典）。回测里 `state_variables` 不起作用。完整的行为与限制见 [API 参考](../reference/api.md#live-state-store)。

## 7. 订单与交易详解 (Orders & Execution)

### 7.1 订单生命周期

在 AKQuant 中，订单状态流转如下：

1.  **New**: 订单对象被创建。
2.  **Submitted**: 订单已发送给交易所/仿真撮合引擎。
3.  **Accepted**: (实盘模式) 交易所确认接收订单。
4.  **Filled**: 订单全部成交。
    *   **PartiallyFilled**: 订单部分成交（`filled_quantity < quantity`）。
5.  **Cancelled**: 订单已取消。
6.  **Rejected**: 订单被风控或交易所拒绝 (如资金不足、超出涨跌停)。

`broker_live` + CTP 默认使用严格执行语义：终态以 `OnRtnOrder` 为准。也就是说，发送撤单请求后，只有收到 `OnRtnOrder(Cancelled)` 才会进入 `Cancelled`；收到错误回报后，也需要后续订单回报来最终确认 `Rejected`。

### 7.2 常用交易指令

*   **市价单 (Market Order)**:
    *   `self.buy(symbol, quantity)`
    *   `self.sell(symbol, quantity)`
    *   以当前市场最优价格立即成交，保证成交速度，不保证价格。

*   **限价单 (Limit Order)**:
    *   `self.buy(symbol, quantity, price=10.5)`
    *   只有当市场价格 <= 10.5 时才买入。

*   **目标仓位 (Target Order)**:
    *   `self.order_target(target=100, symbol="AAPL")`: 调整持仓数量至 100 股。
    *   `self.order_target_percent(target_percent=0.5, symbol="AAPL")`: 调整持仓至总资产的 50%。
    *   `self.order_target_value(target_value=10000, symbol="AAPL")`: 调整持仓至 10000 元市值。
    *   按金额、比例、权重买入（上面两个与 `rebalance_weights`）时资金不足会自动缩量：扣掉安全垫、
        费用后买不起目标数量时，缩到买得起的最大整手数，满仓调仓（比例 `1.0`）不会被整单拒掉。
        传 `allow_quantity_auto_resize=False` 可恢复整单校验；按股数的 `order_target()` 不缩量。
    *   目标仓位系列（含 `close_position()`）按**投影持仓**算差额，即结算持仓叠加同一根
        bar 内**全部**在途单的预期效果。因为它们问的是"仓位最终落在哪"，若按结算持仓算，
        同一根 bar 内连续调用会以同一基准重复下单（例如先 `close_position()` 再
        `order_target_percent()`，会在全平单之外再补一笔同向单，卖超持仓）。
        与 `buy()` / `sell()` 的 `auto` 拆腿只扣在途平仓单不同——两者问的问题不同。
    *   `self.rebalance_weights(target_weights={"AAPL":0.4,"MSFT":0.3}, liquidate_unmentioned=True, rebalance_tolerance=0.01)`: 按多标的权重统一调仓。
        *   默认权重和不超过 `1.0`，如需超过请设置 `allow_leverage=True`。
        *   该接口仍然更偏向 long-only 组合管理；如需正负目标仓位，请优先使用 `rebalance_positions()`。
        *   同周期调仓已升级为 `reduce-first` 语义：先执行释放约束的腿，再执行增加约束的腿。
    *   `self.rebalance_positions(target_positions={"IF2406": -2, "510300": 1000}, liquidate_unmentioned=True)`: 按多标的目标持仓数量统一调仓，支持正负仓位。
        *   `allow_short` 默认按当前执行环境自动推断；在 `cash` 或 broker 未声明支持做空时，负目标会被明确拒绝。
        *   `missing_price_mode="ignore" | "skip" | "fail"` 可控制 `price_map` 缺项时的处理方式。
        *   可通过 `self.get_last_target_positions_plan()` 查看最近一次调仓计划，确认哪些腿进入了 `reduce` / `increase`、哪些腿被跳过或拒绝。

```python
def on_timer(self, payload: str):
    weights = {"sh600519": 0.35, "sz000858": 0.25, "sh601318": 0.20}
    self.rebalance_weights(
        target_weights=weights,
        liquidate_unmentioned=True,
        rebalance_tolerance=0.01,
    )
```

```python
def on_timer(self, payload: str):
    self.rebalance_positions(
        target_positions={"IF2406": -2, "510300": 1000},
        liquidate_unmentioned=True,
        allow_short=True,
        missing_price_mode="fail",
    )

    plan = self.get_last_target_positions_plan()
    print(plan["status"], plan["submitted_legs"], plan["skipped_legs"])
```

### 7.2.1 显式开平语义与实盘能力

AKQuant 当前的订单语义已经不再是单纯的 `side`，而是 `side + position_effect`：

*   `buy()` / `sell()` 默认使用 `position_effect="auto"`，进入执行前会按**可平仓**自动拆成 `close + open`。
    可平仓 = 结算持仓 − 同一根 bar 内已提交未成交的平仓/减仓单占用。所以「先 `close_position()`
    再 `buy()`」这类反手写法能拆对：第一笔占掉可平量后，第二笔判为 `open`。
*   `short()` 默认等价于 `side="Sell", position_effect="open"`。
*   `cover()` 默认等价于 `side="Buy", position_effect="close"`。
*   高级场景可直接使用：
    *   `self.submit_order(..., position_effect="open")`
    *   `self.submit_order(..., position_effect="close")`
    *   `self.submit_order(..., position_effect="close_today")`
    *   `self.submit_order(..., position_effect="close_yesterday")`

在 `broker_live + CTP` 路径中，这些语义会继续映射到底层柜台 offset：

*   `open`
*   `close`
*   `close_today`
*   `close_yesterday`

你可以通过 `self.get_execution_capabilities()` 查询当前执行环境是否支持：

*   `position_effect`
*   `position_details`
*   `supports_short_sell`
*   `account_mode`

对于 broker_live 环境，返回结果里通常还会包含更细的 broker 能力字段，例如：

*   `broker_name`
*   `supported_position_effects`
*   `broker_extra_fields`

对不支持显式开平或做空的 broker，AKQuant 会在下单前直接给出明确错误，而不是静默降级。

统一下单/查询语义之外的**券商专有业务**（如打新、逆回购、可转债转股/回售、盘后固定价格交易）由券商插件通过通用扩展通道暴露：

```python
if "business" in self.list_broker_extensions():
    business = self.get_broker_extension("business")  # 对象类型与字段由插件定义
```

`list_broker_extensions() -> tuple[str, ...]` 返回当前券商网关声明的扩展名，回测与 `paper` 下恒为空（旧式网关也为空）；`get_broker_extension(name)` 仅在 `broker_live` 下可用，回测/`paper` 抛 `RuntimeError`，名字未声明（或网关返回 `None`）抛 `ValueError` 并在消息里列出可用扩展名。插件侧约定见[接入新券商](../advanced/adding_a_broker.md)。

*   **撤单 (Cancel Order)**:
    *   `self.cancel_order(order_id)`: 撤销指定订单。可传订单号、下单返回的 `OrderReceipt`，或 `get_open_orders()` 返回的订单对象；传其他类型会抛 `TypeError`。
    *   `self.cancel_group(group_id)`: 按 `group_id` 撤销一个逻辑委托拆出的全部腿。
    *   `self.cancel_all_orders()`: 撤销当前所有未成交订单。

### 7.2.2 OrderReceipt：下单回执与 group_id

`buy()` / `sell()` / `submit_order()` 统一返回 `OrderReceipt`（回测与
`broker_live` 实盘两种模式返回类型一致，不再是裸 `str` 订单号）：

*   `receipt.primary`：首腿的订单 id（`broker_order_id`），多数场景下当作
    "这笔下单的订单号" 使用，等价于旧版直接拿到的 `str`。
*   `receipt.order_ids`：全部腿的订单 id 元组。一次 `side + position_effect="auto"`
    调用在持有反向仓位时会被自动拆成 `close` + `open` 两腿（或期货 `close_today`
    / `close_yesterday` 两腿），此时 `order_ids` 长度 > 1，`primary` 只是其中一腿。
*   `str(receipt)`：逻辑委托的 `group_id`（客户端订单号），用于把拆出的多腿关联为
    "同一次下单"；与 `receipt.primary` 是两个不同的 id 空间，不要混用。
*   关联成交回报时优先用 `trade.group_id` 而不是逐个 `order_id` 比对，这样无论
    该笔委托是否被拆腿都能正确聚合。

跨 `close + open` 的反手示例（先平后开，两腿在同一次 `buy()`/`sell()` 调用里发出）：

```python
def on_bar(self, bar):
    # 当前持有空头仓位，买入 300 手：自动拆成「平空 200 手」+「开多 100 手」两腿
    receipt = self.buy(bar.symbol, quantity=300)  # position_effect 默认 "auto"

    print(receipt.primary)      # 首腿(平仓腿)的订单 id，兼容旧版单一 str 用法
    print(receipt.order_ids)    # (平仓腿 id, 开仓腿 id) —— 全部腿
    print(str(receipt))         # group_id：这次逻辑委托的客户端订单号

    # 想整单撤销（两腿都撤）：
    self.cancel_group(receipt)  # 等价于 self.cancel_group(str(receipt))

def on_trade(self, trade):
    # 用 group_id 聚合同一次逻辑委托拆出的多腿成交，而不是比较单个 order_id
    if trade.group_id == self._entry_group_id:
        ...
```

### 7.3 OCO 与 Bracket 助手

AKQuant 提供了两组交易助手，减少策略中手写订单联动逻辑：

*   `self.place_oco(first_order_id, second_order_id, group_id=None)`
    *   把两个订单绑定为 OCO（One-Cancels-the-Other）。
    *   任一订单成交后，另一订单会自动撤销。
*   `self.place_bracket(symbol, quantity, entry_price=None, stop_trigger_price=None, take_profit_price=None, ...)`
    *   一次性提交 Bracket 结构。
    *   进场单成交后，自动挂出止损/止盈；当止损与止盈同时存在时自动绑定 OCO。

```python
from akquant import OrderStatus, Strategy

class BracketHelperStrategy(Strategy):
    def __init__(self):
        self.entry_order_id = ""

    def on_bar(self, bar):
        if self.get_position(bar.symbol) > 0 or self.entry_order_id:
            return

        self.entry_order_id = self.place_bracket(
            symbol=bar.symbol,
            quantity=100,
            stop_trigger_price=bar.close * 0.98,
            take_profit_price=bar.close * 1.04,
            entry_tag="entry",
            stop_tag="stop",
            take_profit_tag="take",
        )

    def on_order(self, order):
        if order.id == self.entry_order_id and order.status in (
            OrderStatus.Cancelled,
            OrderStatus.Rejected,
        ):
            self.entry_order_id = ""
```

### 7.4 Trailing Stop 助手

如果你需要在策略里直接表达“随价格移动的止损线”，可以使用以下助手：

*   `self.place_trailing_stop(symbol, quantity, trail_offset, side="Sell", trail_reference_price=None, ...)`
    *   触发后按市价执行（`StopTrail -> Market`）。
*   `self.place_trailing_stop_limit(symbol, quantity, price, trail_offset, side="Sell", trail_reference_price=None, ...)`
    *   触发后按限价执行（`StopTrailLimit -> Limit`）。

```python
from akquant import Strategy

class TrailingHelperStrategy(Strategy):
    def __init__(self):
        self.trailing_order_id = ""

    def on_bar(self, bar):
        if self.get_position(bar.symbol) == 0:
            self.buy(bar.symbol, 100)
            self.trailing_order_id = self.place_trailing_stop(
                symbol=bar.symbol,
                quantity=100,
                trail_offset=1.5,
                side="Sell",
                trail_reference_price=bar.close,
                tag="trail-stop",
            )
```

完整可运行脚本见：`examples/36_trailing_orders.py`。

### 6.2b 成本与手数配置（费率只读 / lot_size 可写）

费率（`commission_rate`/`commission_policy`/`min_commission`/`stamp_tax_rate`/
`transfer_fee_rate`）是**回测配置项**，请在 `run_backtest(...)`（或 `BacktestConfig`/
`InstrumentConfig`）中设置——在策略里写 `self.commission_rate = ...` 会**抛
`AttributeError`**。这些值由引擎从配置注入、实际成本核算在引擎侧，策略里写入无效，
故直接报错以免踩坑。

`commission_policy` 支持三种 `type`：`percent`（按成交额，A股/美股）、`fixed`（每单
固定）、`per_unit`（每手/每股，如中国期货按手）；`commission_rate` 是 `percent`
场景的标量捷径（`run_backtest(commission_rate=0.0003)`）。

`lot_size`（最小交易单位）**仍可在策略里写**：`self.lot_size = 100`（A股）照旧生效，
也可用 `run_backtest(lot_size=100)` 或 `InstrumentConfig(lot_size=)` 按标的设置。

### 6.3 市场规则与 T+1 (Market Rules)

在 A 股市场回测中，**T+1 交易规则**是一个非常重要的限制：**当天买入的股票，第二个交易日才能卖出**。

#### 启用 T+1
CN 市场（显式 `market="CN"`、`.SH`/`.SZ`/`.BJ` 代码后缀，或中国时区兜底）的股票/基金默认按 T+1 执行，不需要额外开关；期货/期权，以及 HK/US/OTHER 市场的股票/基金默认 T+0。需要覆盖整次运行的默认值时，用 `run_backtest(default_sellable_after_days=...)`：

```python
# CN 市场股票默认已是 T+1；如需强制整次运行 T+0：
akquant.run_backtest(
    ...,
    default_sellable_after_days=0,
)
```

多品种回测可以用 `InstrumentConfig.sellable_after_days` 按品种覆盖（`0`=T+0，`1`=T+1，仅 STOCK/FUND 可设 `1`），优先级：显式品种配置 > `run_backtest(default_sellable_after_days=...)` > 市场/资产类别默认（CN 市场（显式 `market="CN"`、`.SH`/`.SZ`/`.BJ` 后缀，或中国时区兜底） STOCK/FUND 为 T+1，其余 T+0）。同一次回测可以混合 T+0 与 T+1 品种：

```python
from akquant import BacktestConfig, InstrumentConfig, StrategyConfig

result = akquant.run_backtest(
    data=data,
    strategy=MyStrategy,
    config=BacktestConfig(
        strategy_config=StrategyConfig(initial_cash=1_000_000),
        instruments_config=[
            InstrumentConfig(symbol="600000.SH", market="CN", sellable_after_days=1),  # T+1
            InstrumentConfig(symbol="113050.SH", asset_type="CONVERTIBLE_BOND"),  # 预设已含 T+0
        ],
    ),
    default_sellable_after_days=0,
)
```

`broker_profile` 只负责费率与执行成本，不再包含 T+1；`default_sellable_after_days` 只决定默认规则，不改变市场模型：股票/基金/期货/期权默认走 ChinaMarket，Crypto/Forex 走 SimpleMarket；两种市场模型共用同一套可用持仓冻结/解冻结算。解析结果见 `result.resolved_config["instrument_rules"]`（按品种的完整规格审计结构，`identity` 含 `market`、`sources` 给出字段来源，详见 [Runtime Config 指南](../advanced/runtime_config.md)），策略里可读 `self.get_instrument(symbol).sellable_after_days`。市场归属优先取显式 `market`，其次代码后缀（`.SH`/`.SZ`/`.BJ` -> CN，`.HK` -> HK），最后才按时区兜底；基金子类可用 `STOCK_ETF` / `BOND_ETF` / `GOLD_ETF` / `CROSS_BORDER_ETF` / `MONEY_ETF` / `CONVERTIBLE_BOND` 预设。

#### 对策略逻辑的影响
启用 T+1 后，你需要区分**总持仓**和**可用持仓**：

*   **`self.get_position(symbol)`**: 返回总持仓（包含今日买入未解锁的部分）。
*   **`self.ctx.get_available_position(symbol)`**: 返回**可用持仓**（即今日可卖出的数量）。
    > 推荐使用 `Position` 辅助类：
    > ```python
    > pos = self.position  # 获取当前 symbol 的 Position 对象
    > print(pos.size)      # 总持仓
    > print(pos.available) # 可用持仓
    > print(pos.entry_price)  # 持仓均价
    > print(pos.avg_price)    # entry_price 的别名
    > ```
    >
    > `self.get_position(symbol)` 的返回值仍然是 `float` 数量；如果你需要持仓均价，请使用 `Position` helper 或 `self.ctx.get_position_entry_price(symbol)`。

**示例代码**：

```python
def on_bar(self, bar: Bar):
    # 使用 Position Helper
    pos = self.position

    # 卖出逻辑：必须检查可用持仓
    if signal_sell and pos.available > 0:
        self.sell(bar.symbol, pos.available)

    # 成本线判断：直接读取运行态持仓均价
    if pos.size > 0 and pos.entry_price > 0:
        pnl_pct = (bar.close - pos.entry_price) / pos.entry_price
```

> **注意**：如果你在 T+1 模式下尝试卖出超过 `available` 的数量，订单会被风控模块（Risk Manager）**拒绝 (Rejected)**，并提示 "Insufficient available position"；T+1 品种的拒单原因还会附带 T+1 提示。

### 6.4 账户与持仓查询

除了 `get_position`，你还可以查询更多账户信息：

*   **`self.ctx.cash`**: 当前账户现金余额。期货保证金账户下开仓不扣现金，可用资金请读 `get_account()["available_cash"]`。
*   **`self.equity`**: 当前账户总权益。
*   **`self.get_account()`**: 当前账户快照；在保证金账户中可进一步读取 `margin`、`available_cash`、`notional_value`、`unrealized_pnl`、`maintenance_ratio` 等字段。经柜台交易时 `account_id` 是柜台账号（柜台首次回报账户之前可能为空串），回测与模拟盘为空串。
*   **`self.get_trades()`**: 获取历史所有已平仓交易记录（Closed Trades）。
*   **`self.get_open_orders()`**: 获取当前未成交订单。

`on_trade` 与 `get_trades()` 的语义不同：

*   `on_trade(self, trade)` 接收的是当前事件步内的增量成交回报（适合做实时响应）。
*   `self.get_trades()` 返回的是累计“已平仓”交易（Closed Trades），未平仓时不会出现在这个列表里。

推荐模式：

```python
class MyStrategy(Strategy):
    def __init__(self):
        self.recent_exec_count = 0

    def on_trade(self, trade):
        self.recent_exec_count += 1
        print("incremental trade:", trade.order_id, trade.symbol, trade.quantity)

    def on_stop(self):
        closed = self.get_trades()
        print("closed trades:", len(closed))
```

### 6.5 标的静态属性查询（推荐）

当你需要在策略中读取行权价、到期日、合约乘数、期权类型、标的代码等静态属性时，优先使用策略 API，而不是依赖 `bar.extra`。

可用接口：

*   `self.get_instrument(symbol)`: 返回 `InstrumentSnapshot`。
*   `self.get_instrument_field(symbol, field)`: 返回单字段值。
*   `self.get_instrument_config(symbol, fields=None)`: 兼容接口；支持单字段或多字段批量读取。
*   `self.get_instruments(symbols=None)`: 返回多个标的的快照字典。

这些接口在 `on_start` 即可使用：回测在启动阶段由 `InstrumentConfig` 注入快照，实盘（`run_live`）由传入的 `Instrument` 列表注入。

注意两者字段覆盖不同：实盘入口只接 `Instrument` 对象，`option_type` / `strike_price` / `expiry_date` / `underlying_symbol` / `settlement_*` 在该对象上只作为构造入参存在、无法回读，因此实盘快照中这些字段为 `None`。上面例子里的 `expiry_date` / `strike_price` 读取在回测可用，实盘需自行通过策略参数或 `context` 传入。字段清单见 [InstrumentSnapshot](../reference/api.md#akquantinstrumentsnapshot)。

```python
import akquant
from akquant import Bar, Strategy


class MetaAwareStrategy(Strategy):
    def on_start(self):
        self.subscribe("OPTION_A")
        expiry = self.get_instrument_field("OPTION_A", "expiry_date")
        strike = self.get_instrument_field("OPTION_A", "strike_price")
        print("meta:", expiry, strike)

    def on_bar(self, bar: Bar):
        meta = self.get_instrument_config(
            bar.symbol, fields=["asset_type", "option_type", "multiplier"]
        )
        if meta["asset_type"] == "OPTION" and meta["option_type"] == "CALL":
            pass
```

## 7. 进阶功能

### 7.1 事件回调

除了 `on_bar`，你还可以重写其他回调函数来处理更精细的逻辑：

*   `on_order(self, order)`: 订单状态更新时触发。
*   `on_trade(self, trade)`: 订单成交时触发。
*   `on_expiry(self, event)`: 到期结算事件触发。仅当引擎实际执行到期结算/移除后触发，回调参数为事件字典，常见字段包括 `symbol`、`expiry_date`、`quantity_closed`、`cash_flow`、`fee` 与 `settlement_type`（`cash_flow` 为毛额，`fee` 为期权行权结算费，账户实收 `cash_flow - fee`；保证金账户期货的 `cash_flow` 为平仓盈亏）。到期结算在到期日收盘的日终结算中进行，`on_expiry` 在该日 `on_after_trading` 的时点送达；回测数据在到期日盘中结束时，收尾的补结算同样触发该回调（含流式 `expiry` 事件），checkpoint 拆分运行也不会丢失。到期平仓还会以 `order_tag="__expiry__"` 的合成成交记入 `trades_df`（不进入 `orders_df`）。缺省仍按现金结算；当标的合约 `settlement_type="physical"`（仅期权支持）且到期实值时按行权价实物交割：期货标的转为标的期货持仓（认购多头/认沽空头转多，认沽多头/认购空头转空，数量按合约乘数折算），ETF/股票/基金标的划转份额与现金，虚值放弃或被指派无交收。实物交割时事件 `settlement_type` 为 `physical`，期权腿 `cash_flow` 为 0（仅扣行权费 `fee`），并带 `delivery_symbol` / `delivery_quantity`（带符号）/ `delivery_price`（行权价）；标的腿以 `order_tag="__exercise__"` 的合成成交记入 `trades_df`。标的合约未登记时退回现金结算。美式期权提前行权暂不支持。最小可运行示例见：`examples/49_on_expiry_demo.py`。

### 7.2 指标 (Indicators)

指标只有一个声明入口 `self.I(...)`，框架按传入对象自动分派：有 `update()` 方法的对象走**增量**路径，`PrecomputedIndicator(name, fn)` 实例走**向量化预计算**路径。两类指标可以共存于同一个策略。

声明一次，框架负责三件事：每根 bar 自动推进、支持 `ind[0]` / `ind[1]` 序列回溯、按需自动上报绘图点。

```python
from akquant import Bar, PrecomputedIndicator, Strategy

class PrecomputeIndicatorStrategy(Strategy):
    def on_start(self):
        # 传 PrecomputedIndicator 实例 -> 向量化预计算
        self.mom10 = self.I(
            PrecomputedIndicator("mom10", lambda df: df["close"] - df["close"].shift(10)),
            name="mom10",
        )
        self.subscribe("AAPL")

    def on_bar(self, bar: Bar):
        val = self.mom10[0]
        if val is not None and val > 0:
            self.buy(bar.symbol, 100)
```

```python
from akquant import Bar, SMA, Strategy

class IncrementalIndicatorStrategy(Strategy):
    def on_start(self):
        # 传有 update() 的对象 -> 增量
        self.sma20 = self.I(SMA(20), name="sma20", source="close", symbols=["AAPL"])

    def on_bar(self, bar: Bar):
        if bar.symbol != "AAPL":
            return
        val = self.sma20[0]
        if val is None:
            return
        if bar.close > val:
            self.buy(bar.symbol, 100)
```

增量路径上有两项推荐能力：

*   `factory`: 为每个 `symbol` 创建独立指标实例，适合多标的策略，避免状态串线。
*   `warmup_bars`: 在进入正式事件流前，先用 `start_time` 之前的历史 Bar 预热增量指标。

```python
from akquant import Bar, SMA, Strategy

class MultiSymbolIncrementalStrategy(Strategy):
    def on_start(self):
        self.sma20 = self.I(
            factory=lambda: SMA(20),
            name="sma20",
            source="close",
            symbols=["AAPL", "MSFT"],
            warmup_bars=20,
        )

    def on_bar(self, bar: Bar):
        val = self.sma20[0]
        if val is None:
            return
        if bar.close > val:
            self.buy(bar.symbol, 100)
```

说明：

*   `source` 指定喂给指标的行情字段，缺省 `"close"`，可选 `"open"` / `"high"` / `"low"` / `"volume"`，如 `self.I(aq.MACD(12, 26, 9), source="high")`；需要多个字段的指标用 `input_mode`，见[自定义指标指南](./custom_indicator.md)的“`source` 代表什么”。输入是任意表达式（如四价平均）时用 `PrecomputedIndicator`。
*   `ind[0]` 是当前 Bar 的值（`.value` 是它的别名），`ind[1]` 是上一根，越界返回 `None` 而不抛异常，因此判空统一写 `if val is None`。`ind[n]` 的 `n` 超出 `lookback`（默认 128）时会自动加长并告警一次，此后满 `n+1` 根 bar 起才有值；请按告警在 `self.I(..., lookback=...)` 里设够。
*   如果一个共享实例被多个 `symbol` 复用，框架会显式报错，提示改为 `factory=`。
*   `on_bar` / `on_tick` 里 `ind[0]` 取当前标的；在 `on_timer`、`on_cross_section` 等不属于某个标的的回调里，多标的指标用 `ind.of(symbol)[0]` 取值，不写标的会报错，见[自定义指标指南](./custom_indicator.md#indicator-of-symbol)。
*   `warmup_bars` 只会消费正式开始时间之前的历史数据，不会重复消费第一根有效 Bar。
*   策略里写了 `plot=True` 才会自动上报绘图点，默认不上报；`pane` / `color` / `label` 等绘图参数不再隐含 `plot=True`。只画图不交易的单元可写成指标脚本 `aq.Indicator`，那里默认画。
*   如果你需要编写自己的私有指标，而不仅仅是使用内置 `SMA/EMA`，请继续阅读：[自定义指标指南](./custom_indicator.md)。
#### 合成价（hl2 / hlc3 / ohlc4）

四个 TA-Lib 口径的价格变换在 `akquant.talib` 里有函数式实现，参数与 TA-Lib 相同，也可直接用于向量化计算：

| 函数 | 公式 | 说明 |
|---|---|---|
| `MEDPRICE` | (high + low) / 2 | hl2，中价，通道类指标常用 |
| `TYPPRICE` | (high + low + close) / 3 | hlc3，典型价，枢轴点与 VWAP 类计算常用 |
| `AVGPRICE` | (open + high + low + close) / 4 | ohlc4 |
| `WCLPRICE` | (high + low + 2 × close) / 4 | 收盘加权价 |

回测里经 `PrecomputedIndicator` 接入 `self.I()`（整段向量化，按 bar 回溯取值）：

```python
from akquant import Bar, PrecomputedIndicator, SMA, Strategy
from akquant import talib as ta


class TypPriceStrategy(Strategy):
    def on_start(self):
        self.tp = self.I(
            PrecomputedIndicator(
                "tp", lambda df: ta.TYPPRICE(df["high"], df["low"], df["close"])
            )
        )
        self.ma = self.I(SMA(20))

    def on_bar(self, bar: Bar):
        if self.tp[0] is not None and bar.close > self.tp[0]:
            ...
```

实盘里 `PrecomputedIndicator` 不可用：`on_bar` 的 `bar` 自带四个价格，直接算即可（如 `(bar.high + bar.low + bar.close) / 3`）；需要保留状态时写一个带 `update()` 的增量指标，见[自定义指标](custom_indicator.md)。

## 8. 高级特性：热启动 (Warm Start)


AKQuant 支持**热启动 (Warm Start)** 功能，允许你保存回测状态并在未来恢复。这对于长周期分段回测、滚动训练或模拟实盘环境非常有用。

### 8.1 核心机制

*   **保存快照**: 使用 `save_checkpoint` 将引擎状态保存到文件。
*   **恢复运行**: 使用 `run_from_checkpoint` 从快照恢复并继续运行。

### 8.2 策略适配

为了支持热启动，策略类提供了 `on_resume` 生命周期钩子和 `is_restored` 属性。

*   **`on_resume()`**: 仅在从快照恢复时调用（在 `on_start` 之前）。
*   **`self.is_restored`**: 布尔值，指示当前策略实例是否是从快照恢复的。

**示例代码**：

```python
from functools import partial

import akquant as aq


# 热启动下指标工厂必须是模块级函数: 快照要 pickle 策略实例, lambda 不行。
def _make_sma(window: int):
    return aq.SMA(window)


def on_start(self):
    # 1. 初始化非持久化状态 (仅在冷启动时)
    if not self.is_restored:
        self.buy_count = 0
    else:
        self.log("Resumed from snapshot. Indicators retained.")

    # 2. 声明指标 (必须执行; self.I 按 is_restored 短路, 不会覆盖已恢复的状态)
    self.sma = self.I(factory=partial(_make_sma, 30), name="sma", source="close")

    # 3. 订阅行情 (必须执行)
    self.subscribe(self.symbol)
```

更多详细信息，请参阅 [热启动指南](../advanced/warm_start.md)。
