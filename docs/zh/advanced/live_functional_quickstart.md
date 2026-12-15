# Live 函数式策略上手手册

本文聚焦 run_live 的函数式策略入口，帮助你在 `paper` 与 `broker_live` 两种模式下快速搭建最小闭环。

## 1. 适用场景

- 想保留 `on_bar(ctx, bar)` 风格，不继承 `Strategy` 类。
- 需要快速把回测中的函数式策略迁移到实时/仿真运行。
- 需要在 `broker_live` 下直接使用 `submit_order(...)`。

## 2. 两种运行模式

### 2.1 paper（撮合模拟）

推荐先用 paper 检查事件链路是否正常：

- 示例脚本：[38_live_functional_strategy_demo.py](https://github.com/akfamily/akquant/blob/main/examples/38_live_functional_strategy_demo.py)
- 典型参数：
  - `trading_mode="paper"`
  - `strategy_cls=on_bar`
  - `initialize/on_order/on_trade/context`

### 2.2 broker_live（网关真实下单）

确认网关连通后切换到 broker_live：

- 示例脚本：[39_live_broker_submit_order_demo.py](https://github.com/akfamily/akquant/blob/main/examples/39_live_broker_submit_order_demo.py)
- 审计示例：[42_live_broker_event_audit_demo.py](https://github.com/akfamily/akquant/blob/main/examples/42_live_broker_event_audit_demo.py)
- 关键点：
  - `trading_mode="broker_live"`
  - `on_bar` 中调用 `ctx.submit_order(...)`
  - 显式传入 `client_order_id` 便于幂等追踪
  - 默认执行语义 `execution_semantics_mode="strict"`（终态仅由柜台订单回报推进）
  - 可选 `on_broker_event` 统一落盘 `event_type/owner_strategy_id/payload`

`execution_semantics_mode` 可通过 `gateway_options` 传入：

- `strict`（默认，推荐生产）：`Cancelled/Rejected/Filled` 等终态仅由 `OnRtnOrder` 推进；错误回报会缓存拒单原因并在后续订单回报补齐。
- `compatible`（兼容模式）：允许在部分错误/撤单场景下立即本地推进终态，便于旧策略平滑迁移。

## 3. 函数式入口模板

```python
def initialize(ctx):
    ctx.sent = False

def on_bar(ctx, bar):
    if not ctx.sent and getattr(ctx, "broker_ready", False):
        ctx.submit_order(
            symbol=bar.symbol,
            side="Buy",
            quantity=1.0,
            client_order_id="demo-1",
            order_type="Market",
        )
        ctx.sent = True

from akquant import run_live

run_live(
    strategy_cls=on_bar,
    initialize=initialize,
    on_order=on_order,
    on_trade=on_trade,
    on_timer=on_timer,
    context={"strategy_name": "demo"},
    instruments=instruments,
    broker="ctp",
    trading_mode="broker_live",
    gateway_options={"execution_semantics_mode": "strict"},
    duration="30s",
    show_progress=False,
)
```

## 4. 常见排查

- `submit_order` 尚未就绪
  - 原因：交易网关尚未完成连接/登录。
  - 处理：在 `on_bar` 中用 `if getattr(ctx, "broker_ready", False):` 门首单
    （broker 就绪由 run_live 的 heartbeat 轮询裁定；就绪前调用会抛清晰错误）。
- `duplicate active client_order_id`
  - 原因：重复提交活跃 client id。
  - 处理：每次下单生成新的 `client_order_id`。
- 有行情但无成交回调
  - 原因：交易网关未连通、风控拒单、最小变动价位/手数不合规。
  - 处理：优先检查 `on_order` 状态与拒单原因。
- 撤单请求发出后状态仍是 `Submitted`
  - 原因：当前为严格语义，状态需等待 `OnRtnOrder(Cancelled)`。
  - 处理：检查交易侧回报链路与订单回报日志，不要用本地请求发送成功替代终态。

建议在 live/paper 排查前先显式打开日志：

```python
import akquant

akquant.configure_logging(
    akquant.LogConfig(
        profile="live",
        level="INFO",
        console=True,
        file_json=True,
        filename="logs/live_runner.log",
    )
)
```

这样 `on_order` / `on_trade` 的策略日志与网关/执行层 warning 会进入同一套输出链路；遇到拒单、未知撤单、严格语义下状态未终态推进等问题时，更容易按 `symbol`、`order_id`、`client_order_id`、`strategy_id` 做排查。

## 5. 建议上线流程

- 第一步：先跑 paper 模式，确认回调顺序与策略状态变更。
- 第二步：切换 broker_live，先用最小下单量做连通性验证。
- 第三步：稳定后再增加复杂逻辑（定时器、风控、分批下单）。

## 用户消息：`notify`

策略要通知人（信号触发、风控拦截、数据异常）时，用 `notify` 而不是往日志里塞字符串：
消息带一个稳定的 `key`，作为指标流事件发出。落库、WS 广播与页面展示由配套版本的
live_server 提供（与 AKQuant 分开发布；该版本落地前 live_server 不消费 `user_event`）。

```python
def initialize(ctx):
    ctx.alerted = False

def on_bar(ctx, bar):
    if not ctx.alerted and bar.close > 10.5:
        ctx.notify(
            "price.above",
            f"{bar.symbol} 突破 10.50",
            data={"close": float(bar.close)},
        )
        ctx.alerted = True
```

函数式回调拿到的 `ctx` 就是策略实例，`ctx.notify(...)` 与类里的 `self.notify(...)` 是同一个方法。
`notify` 要在 `on_start` / `on_bar` / `on_tick` 这类回调里调用，别写在 `initialize` 里：emitter 在策略实例构造完成之后才挂上，`initialize` 里发出的消息会被静默丢弃——实盘不会出现在 `on_event`，回测也不会进 `result.user_messages`。

- **实盘要先配流消费者**：`run_live` 要传 `on_event=...`（或注入自带 `emit_user_event` 的
  `indicator_recorder=`）。两者都没配时运行入口不挂消息出口，`notify` 静默不做事。
- `key` 最长 64 字符，用于分类、去重、节流；`text` 正文最长 4000 字符；`level` 取
  `info` / `warn` / `error`；`data` 是可选 dict，JSON 序列化后最长 8192 字节。超限抛
  `ValueError`，`data` 不是 dict 或无法序列化抛 `TypeError`。
- 消息经指标流以 `channel="user"`、`type="event"` 发出，`message.key` 就是标识，通常与指标点共用
  同一个 `seq`；注入不带 `emit_user_event` 的自定义 recorder 且又配置了 `on_event=` 时，改由兜底
  通道发出，序号独立。
  不传 `symbol` 时取当前 bar/tick 的标的。
- **转发到群机器人是客户端的事**：AKQuant 本身不发任何外部请求。客户端只在自己在线时转发；
  离线期间 AKQuant 照常把消息发到流上，由配套版本的 live_server 留存，客户端恢复后再取回。

细节与字段见 [API 参考](../reference/api.md#akquantstrategy) 的 `notify`。

## 离线验证：`broker="replay"`

`replay` 是内置的确定性回放行情源，用于在没有柜台的环境下验证策略的实盘数据
通路是否通畅——策略能否收到 bar/tick、多品种是否都到齐、`current_tick` 是否
正确。

```python
from akquant import AssetType, Instrument, run_live
from akquant.akquant import Bar

run_live(
    strategy_cls=MyStrategy,
    instruments=[Instrument(symbol="DEMO_A", asset_type=AssetType.Stock, ...)],
    broker="replay",
    trading_mode="paper",
    gateway_options={"bars": bars},   # list[Bar] / list[Tick] / DataFrame
)
```

事件按时间戳升序推送，多品种全局交错。数据放完后会话自行结束。

**适用边界**：

- 只提供行情，**不模拟成交**（`trader_gateway=None`），因此不能用于
  `trading_mode="broker_live"`——那会抛 `ValueError`。撮合由 paper 模式的
  模拟执行后端负责。
- **不覆盖 timer 语义**。回放数据带历史时间戳，而实盘引擎按墙钟判定 timer 是否
  到期，两条时间线错位。`on_timer` / `schedule_daily` 在回放会话中的行为不作
  保证；要验证定时任务请用回测。交易日生命周期例外：盘前、开始交易、日终结算
  与 `on_after_trading` 锚定首个回放事件所属的交易日，与同数据回测一致；数据到达
  收盘时会话在结算之后结束。只有日期的数据改写到交易日收盘时刻；打在 15:00 等时刻、不带区间的
  日线与回测一样按“时间戳−24h”补 bar 区间。模拟行情源报告的
  交易日用 `gateway_options["trading_day_hints"]`（`(ts_ns, date)` 列表）。live_server
  默认的 replay 会话会在 09:14:59 触发 `on_pre_open`。回放同样适用实盘收盘宽限：收盘后
  `day_close_delay` 秒内的事件仍归当日（见 [API 参考](../reference/api.md#live-timezone-sessions)）。
- 多品种 DataFrame 需提供 `股票代码` 列，否则会退化为单标的。多品种场景建议直接
  用 `list[Bar]`。
- 自行结束依赖每条事件的时间戳为正数：非正时间戳会被引擎静默丢弃，导致声明的
  事件总数永远达不到、会话挂死（常见诱因是数据源日期列存在
  `pd.to_datetime(errors="coerce")` 无法解析的值，会产出 `NaT` 进而变成非正时间
  戳）。`build_replay_bundle` 已在构建期校验并拒绝此类数据，但若数据源不完全受
  你控制，仍建议显式传入 `duration` 作为安全网——这也是
  `examples/38_live_functional_strategy_demo.py` 仍会传 `duration` 的原因。

## 按会话停止：`StopFlag`

进程信号（Ctrl+C / SIGTERM）与 `duration` 之外，还可以在同一进程里按会话请求
停止：把 `akquant.StopFlag()` 传给 `run_live(stop_flag=...)`，任意线程调用它
的 `set()` 即可。引擎在主循环的下一次管线步进时检查（行情停摆时最多等一个行情
等待超时，约 1 秒），随后按正常路径结束——flush 尾部窗口、触发 `on_stop`，
不抛异常。

```python
import threading
import time

from akquant import StopFlag, run_live

stop = StopFlag()


def stop_later() -> None:
    time.sleep(60)
    stop.set()  # 任意线程都可调用


threading.Thread(target=stop_later, daemon=True).start()
run_live(
    strategy_cls=MyStrategy,
    instruments=instruments,
    broker="ctp",
    trading_mode="broker_live",
    gateway_options=gateway_options,
    stop_flag=stop,
)
```

一个标志只用于一次会话，重跑请新建。适合自带会话生命周期的嵌入方（服务进程
内多会话、网关守护线程）按会话触发停止，不必给整个进程发信号。

## 行情源与交易源分开指定

上面提到 `replay` 只有行情、没有交易通道。反过来，有些券商/柜台插件只有交易通道
（`market_gateway=None`），策略因此收不到任何行情——`on_bar` / `on_tick` 不触发，
`self.current_tick` 始终是 `None`。

这两类「单边 broker」可以拼起来用：

两种模式，二选一：

- **单 broker**：只传 `broker`，由它同时提供两侧（原语义，不变）。
- **分开指定**：同时传 `market_broker` 与 `trader_broker`，各供一侧；此时 `broker`
  完全不参与构建。

```python
run_live(
    strategy_cls=MyStrategy,
    instruments=instruments,
    market_broker="replay",               # 行情源：借用回放行情
    trader_broker="my_trade_only_broker", # 交易源：只有交易通道的插件
    trading_mode="paper",
    gateway_options={"bars": bars},
)
```

**只给一侧会报错**，要求把另一侧也写明。这是刻意的：若让 `broker` 兼任缺失的那侧，
它就一词双义了——读 `broker='middleware', market_broker='replay'` 得先知道
「middleware 只有交易通道」才能推出 `broker` 在此指交易源。两侧都写明就没有这层推断。

几个要点：

- `gateway_options` 会同时传给两个 builder，两侧参数放在同一个 dict 里即可。
- 两侧同名时只构建一次（builder 可能连柜台、起线程）。
- 名字未注册会报错并点名具体参数，不会静默缺失某一侧通道。
- 这个组合让「回放行情 + 真实柜台下单」的联调成为可能：用确定性数据驱动策略，
  同时把订单真正发到柜台的仿真环境。注意此时仍受上面 timer 语义的限制。
