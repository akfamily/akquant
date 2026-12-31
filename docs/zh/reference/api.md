# API 参考

本 API 文档涵盖了 AKQuant 的核心类和方法。

快速跳转：

*   [run_live 选择 broker 与连接参数](#live-broker-options)
*   [run_live broker_live 执行语义](#live-broker-semantics)
*   [run_live 实盘历史预热](#live-preload-history)
*   [run_live 实盘时区、交易时段与收盘宽限](#live-timezone-sessions)
*   [SessionResolver 交易时段解析器](#akquant-session-resolver)

## 1. 高级入口 (High-Level API)

### `akquant.run_backtest`

最常用的回测入口函数，封装了引擎的初始化和配置过程。

```python
def run_backtest(
    data: Optional[BacktestDataInput] = None,
    freq: Optional[str] = None,
    strategy: Union[Type[Strategy], Strategy, Callable[[Any, Bar], None], None] = None,
    strategy_source: Optional[Union[str, bytes, os.PathLike[str]]] = None,
    strategy_loader: Optional[str] = None,
    strategy_loader_options: Optional[Dict[str, Any]] = None,
    symbols: Optional[Union[str, List[str], Tuple[str, ...], set[str]]] = None,
    initial_cash: Optional[float] = None,
    commission_policy: Optional[CommissionPolicy] = None,
    commission_rate: Optional[float] = None,
    stamp_tax_rate: Optional[float] = None,
    stamp_tax_schedule: Optional[Sequence[Tuple[Any, float]]] = None,
    transfer_fee_rate: Optional[float] = None,
    min_commission: Optional[float] = None,
    slippage: SlippageInput = None,
    volume_limit_pct: Optional[float] = None,
    timezone: Optional[str] = None,
    sessions: Optional[SessionsArg] = None,
    trading_calendar: Optional[Iterable[Any]] = None,
    default_sellable_after_days: Optional[int] = None,
    initialize: Optional[Callable[[Any], None]] = None,
    on_start: Optional[Callable[[Any], None]] = None,
    on_resume: Optional[Callable[[Any], None]] = None,
    on_train_signal: Optional[Callable[[Any], None]] = None,
    on_stop: Optional[Callable[[Any], None]] = None,
    on_tick: Optional[Callable[[Any, Any], None]] = None,
    on_order: Optional[Callable[[Any, Any], None]] = None,
    on_trade: Optional[Callable[[Any, Any], None]] = None,
    on_reject: Optional[Callable[[Any, Any], None]] = None,
    on_before_trading: Optional[Callable[[Any, Any, int], None]] = None,
    on_after_trading: Optional[Callable[[Any, Any, int], None]] = None,
    on_cross_section: Optional[Callable[[Any, Any, int], None]] = None,
    on_portfolio_update: Optional[Callable[[Any, Dict[str, Any]], None]] = None,
    on_error: Optional[Callable[[Any, Exception, str, Any], None]] = None,
    on_expiry: Optional[Callable[[Any, Dict[str, Any]], None]] = None,
    on_pre_open: Optional[Callable[[Any, Dict[str, Any]], None]] = None,
    on_timer: Optional[Callable[[Any, str], None]] = None,
    on_bars: Optional[Callable[[Any, Any], None]] = None,
    context: Optional[Dict[str, Any]] = None,
    history_depth: Optional[int] = None,
    warmup_period: int = 0,
    lot_size: Union[int, Dict[str, int], None] = None,
    show_progress: Optional[bool] = None,
    start_time: Optional[Union[str, Any]] = None,
    end_time: Optional[Union[str, Any]] = None,
    catalog_path: Optional[str] = None,
    config: Optional[BacktestConfig] = None,
    custom_matchers: Optional[Dict[AssetType, Any]] = None,
    risk_config: Optional[Union[Dict[str, Any], RiskConfig]] = None,
    strategy_runtime_config: Optional[Union[StrategyRuntimeConfig, Dict[str, Any]]] = None,
    runtime_config_override: bool = True,
    strategy_id: Optional[str] = None,
    strategies_by_slot: Optional[Dict[str, Union[Type[Strategy], Strategy, Callable[[Any, Bar], None]]]] = None,
    indicators: Optional[Sequence[Union[Type[Indicator], Indicator]]] = None,
    strategy_max_order_value: Optional[Dict[str, float]] = None,
    strategy_max_order_size: Optional[Dict[str, float]] = None,
    strategy_max_position_size: Optional[Dict[str, float]] = None,
    strategy_max_daily_loss: Optional[Dict[str, float]] = None,
    strategy_max_drawdown: Optional[Dict[str, float]] = None,
    strategy_reduce_only_after_risk: Optional[Dict[str, bool]] = None,
    strategy_risk_cooldown_bars: Optional[Dict[str, int]] = None,
    strategy_priority: Optional[Dict[str, int]] = None,
    strategy_risk_budget: Optional[Dict[str, float]] = None,
    strategy_fill_policy: Optional[Dict[str, FillMode]] = None,
    strategy_slippage: Optional[Dict[str, SlippageInput]] = None,
    strategy_commission: Optional[Dict[str, CommissionPolicy]] = None,
    portfolio_risk_budget: Optional[float] = None,
    risk_budget_mode: str = "order_notional",
    risk_budget_reset_daily: bool = False,
    analyzer_plugins: Optional[Sequence[AnalyzerPlugin]] = None,
    on_event: Optional[Callable[[BacktestStreamEvent], None]] = None,
    indicator_recorder: Optional[IndicatorSink] = None,
    broker_profile: Optional[Union[str, BrokerProfile]] = None,
    fill_policy: Optional[FillMode] = None,
    strict_strategy_params: bool = True,
    simulate_ticks: bool = False,
    zero_volume_orders: Literal["reject", "keep_intraday"] = "reject",
    run_info: Optional[Mapping[str, Any]] = None,
    pre_trade_checks: Optional[Sequence[PreTradeCheck]] = None,
    market_rules: Optional[MarketRulesConfig] = None,
    window_preload: Optional[Union[Mapping[str, Any], Callable[[List[str], str, int], Any]]] = None,
    stop_flag: Optional[StopFlag] = None,
    **kwargs: Any,
) -> BacktestResult
```

**关键参数补充:**

*   `simulate_ticks`: 回测数据只有 K 线时，把每根 K 线拆成四个模拟 tick（开盘价、两个极值、收盘价）驱动 `on_tick`，缺省 `False`。`on_tick` 里下的单按模拟 tick 撮合：市价单在该 tick 上按 tick 价成交；挂着的限价单被越过时按限价成交，止损单按触发时的 tick 价成交。`on_bar`、`on_timer` 里下的单仍按 K 线撮合，结果与关闭时相同。数据里已有真实 tick 时不能使用，也只用于回测；`run_from_checkpoint` 不接受这个参数。见[策略指南](../guide/strategy.md#simulate-ticks)“只有 K 线时回测 `on_tick`”。
*   `zero_volume_orders`: 下一根 bar 成交的订单遇到该标的零量 bar 时怎么办，默认 `"reject"`（按停牌拒单）。设为 `"keep_intraday"` 时，订单在创建的那个交易日内继续挂着，留到下一根有量的 bar 撮合——分钟线上个别分钟没有成交的品种用它；自定义撮合器在零量 bar 上返回 `None` 后，下一根 bar 会再次被调用。到下一交易日的第一根 bar 仍是零量时拒单，所以日线上的停牌仍然拒单。当日一直没等到有量 bar 的订单按有效期处理：`TimeInForce.Day` 收盘过期，GTC（缺省）留到下一交易日。该标的在时间片里完全没有行情时两种取值都拒单。取值随存档保存，`run_from_checkpoint` 续跑自动沿用，续跑时传入的优先。
*   `window_preload`: 用现成的日线给 `subscribe_bars("1d" / "1w" / "1mon")` 的窗口预热，默认 `None`。写成 `{"1d": 日线数据}`，数据可以是 DataFrame（带 symbol 列的长表；不带 symbol 列时要求 `symbols` 恰有一个标的）、`{symbol: DataFrame}` 或 `List[Bar]`，键只能是 `"1d"`。基础数据第一根 bar 之前的日线写入日线窗口历史并聚合出周线、月线窗口，同时推进 `self.I(..., freq=)` 指标；不早于基础数据第一根 bar 的日线丢弃，衔接处正在形成的周、月窗口由基础 bar 接着并入。不触发回调、不撮合、不写基础周期历史。也可以传函数 `f(symbols, freq, count)` 按需取数：只有策略订阅了这些窗口时才调用一次（`freq` 恒为 `"1d"`，`count` 是建议的日线根数），返回基础数据之前的日线；函数抛出的异常原样向外抛。见[多周期策略](../advanced/multi_timeframe_feed_api.md)的“用日线预热日线、周线、月线窗口”一节。
*   `run_info`: 运行信息，默认 `None`（策略读到空映射）。由调用方传入，策略经只读属性 `self.run_info` 读取，用来把“这次运行”的环境信息交给策略，例如由启动运行的宿主程序放入运行者的标识，策略自己判断是否允许运行（见[策略指南](../guide/strategy.md#run-info)“运行信息”）。框架不解释其中的键。
    *   键必须是字符串；值只能是 `str` / `int` / `float` / `bool` / `None`（内置类型本身，不收它们的子类与 numpy 标量）以及由它们组成的 `list` / `tuple` / `dict`。其他类型抛 `TypeError`，NaN 与无穷大抛 `ValueError`，都在加载数据之前报错。这样它能 pickle 到网格搜索的子进程，也能 JSON 序列化。
    *   策略读到的是深拷贝，整个结构只读：嵌套的字典同样不能改，列表变成 `tuple`；`self.run_info = ...` 抛 `AttributeError`。调用方之后再改自己的字典，不影响策略。
    *   从 `on_start` 起可用；策略类的 `__init__` 里还没交给引擎，读到空映射。函数式策略用 `ctx.run_info`，`initialize` 里也可读。主策略、`strategies_by_slot` 的各槽位与 `indicators` 的指标脚本读到同一份。
    *   与 `context` 互不影响：`context` 把每个键设成可写的策略属性，用于传策略参数；`run_info` 只读、单独一个命名空间。`context` 里不能有 `run_info` 键（抛 `AttributeError`），策略类（含它继承的 mixin）也不能自己定义 `run_info`（类定义时抛 `TypeError`）。
    *   不入存档：`save_checkpoint` 不保存它，`run_from_checkpoint` 以本次传入的为准，不传就是空映射。
*   `pre_trade_checks`: 下单前检查，默认 `None`（没有检查，行为与不传完全相同）。可调用对象的序列，每个形如 `check(order, strategy)`：返回 `None` 放行，返回字符串拒单。对本次运行的全部策略（含 `strategies_by_slot` 的各槽位）生效，先于策略级限额与内置风控执行。元素不可调用时在加载数据之前抛 `TypeError`。用法、拒单的呈现与不经过检查的委托见[下单前检查](#pre-trade-checks)。
*   `stop_flag`: 可编程停止标志（`aq.StopFlag`），默认 `None`。传入后任意线程调用它的 `set()`，引擎在下一个时间片开始前结束本次回测，走正常收尾路径（flush 尾部窗口、触发 `on_stop`），返回值是截至停止时刻的结果，不抛异常。一个标志只停它对应的那一次运行，为一次回测专门新建。参数优化的 `timeout` 就是靠它把超时的组合真正停下来，不再留一个继续跑的线程。

### `akquant.run_grid_search`

参数网格搜索入口，用于批量回测并按指标排序返回最优参数组合。

```python
def run_grid_search(
    strategy: Type[Strategy],
    param_grid: Mapping[str, Sequence[Any]],
    data: Any = None,
    max_workers: Optional[int] = None,
    sort_by: Union[str, List[str]] = "sharpe_ratio",
    ascending: Union[bool, List[bool]] = False,
    return_df: bool = True,
    warmup_calc: Optional[Any] = None,
    constraint: Optional[Any] = None,
    result_filter: Optional[Any] = None,
    timeout: Optional[float] = None,
    max_tasks_per_child: Optional[int] = None,
    db_path: Optional[str] = None,
    forward_worker_logs: bool = False,
    raise_on_all_failed: bool = True,
    run_info: Optional[Mapping[str, Any]] = None,
    **kwargs: Any,
) -> Union[pd.DataFrame, List[OptimizationResult]]
```

**关键参数补充:**

*   `forward_worker_logs`: 并行优化时是否将子进程策略日志回传到主进程。
    *   `False`：吞吐优先，日志可能在主进程不可见。
    *   `True`：启用日志聚合，便于排障。
*   `strict_strategy_params`: 通过 `**kwargs` 传递给 `run_backtest`（默认在 `run_grid_search` 内为 `True`）。
    *   严格校验 `param_grid` 与策略构造参数匹配关系；
    *   参数不匹配时快速失败，避免静默回退。
*   `run_info`: 同 `run_backtest(run_info=)`。在派发任务之前校验，每组参数的回测（含子进程里的）都收到同一份。

### `akquant.run_walk_forward`

滚动优化入口。按窗口执行“样本内参数优化 + 样本外验证”，并拼接样本外资金曲线。

```python
def run_walk_forward(
    strategy: Type[Strategy],
    param_grid: Mapping[str, Sequence[Any]],
    data: pd.DataFrame,
    train_period: int,
    test_period: int,
    metric: Union[str, List[str]] = "sharpe_ratio",
    ascending: Union[bool, List[bool]] = False,
    initial_cash: float = 100_000.0,
    warmup_period: int = 0,
    warmup_calc: Optional[Any] = None,
    constraint: Optional[Any] = None,
    result_filter: Optional[Any] = None,
    compounding: bool = False,
    timeout: Optional[float] = None,
    max_tasks_per_child: Optional[int] = None,
    run_info: Optional[Mapping[str, Any]] = None,
    **kwargs: Any,
) -> pd.DataFrame
```

**关键参数补充:**

*   `**kwargs` 会透传到 `run_grid_search`（样本内优化阶段）与 `run_backtest`（样本外验证阶段）。
*   因此，`forward_worker_logs` 可用于控制样本内并行优化日志回传。
*   同时，`strict_strategy_params` 会在优化与回测阶段保持严格参数校验语义（默认严格）。
*   `run_info`: 同 `run_backtest(run_info=)`，样本内网格搜索与样本外回测都收到同一份。

### `akquant.run_from_checkpoint`

从快照恢复并继续运行回测（支持多策略 slot 执行）。

```python
def run_from_checkpoint(
    checkpoint_path: str,
    data: Optional[BacktestDataInput] = None,
    show_progress: bool = True,
    symbols: Optional[Union[str, List[str], Tuple[str, ...], set[str]]] = None,
    commission_policy: Optional[CommissionPolicy] = None,
    strategy_runtime_config: Optional[Union[StrategyRuntimeConfig, Dict[str, Any]]] = None,
    runtime_config_override: bool = True,
    strategy_id: Optional[str] = None,
    strategies_by_slot: Optional[Dict[str, Union[Type[Strategy], Strategy, Callable[[Any, Bar], None]]]] = None,
    strategy_max_order_value: Optional[Dict[str, float]] = None,
    strategy_max_order_size: Optional[Dict[str, float]] = None,
    strategy_max_position_size: Optional[Dict[str, float]] = None,
    strategy_max_daily_loss: Optional[Dict[str, float]] = None,
    strategy_max_drawdown: Optional[Dict[str, float]] = None,
    strategy_reduce_only_after_risk: Optional[Dict[str, bool]] = None,
    strategy_risk_cooldown_bars: Optional[Dict[str, int]] = None,
    strategy_priority: Optional[Dict[str, int]] = None,
    strategy_risk_budget: Optional[Dict[str, float]] = None,
    strategy_fill_policy: Optional[Dict[str, FillMode]] = None,
    strategy_slippage: Optional[Dict[str, SlippageInput]] = None,
    strategy_commission: Optional[Dict[str, CommissionPolicy]] = None,
    portfolio_risk_budget: Optional[float] = None,
    risk_budget_mode: str = "order_notional",
    risk_budget_reset_daily: bool = False,
    on_event: Optional[Callable[[BacktestStreamEvent], None]] = None,
    indicator_recorder: Optional[IndicatorSink] = None,
    config: Optional[BacktestConfig] = None,
    market_rules: Optional[MarketRulesConfig] = None,
    broker_profile: Optional[Union[str, BrokerProfile]] = None,
    sessions: Optional[SessionsArg] = None,
    trading_calendar: Optional[Iterable[Any]] = None,
    run_info: Optional[Mapping[str, Any]] = None,
    pre_trade_checks: Optional[Sequence[PreTradeCheck]] = None,
    stop_flag: Optional[StopFlag] = None,
    **kwargs: Any,
) -> BacktestResult
```

`run_from_checkpoint` 使用与 `run_backtest` 相同的策略 slot、策略级风控与成交默认项；
对这些字段，优先级为：显式函数参数 > `config.strategy_config` > checkpoint 恢复值 / 默认值。

`sessions` / `trading_calendar` 与 `run_backtest` 同义。存档保存这两项，续跑不传就沿用存档里的配置；传入且与存档不一致时以传入为准并告警。

`run_from_checkpoint` 不接受 `simulate_ticks`：模拟 tick 不支持存档续跑。传入这个参数（无论真假），或存档来自 `simulate_ticks=True` 的回测时，报 `ValueError`。

`run_info` 与 `run_backtest` 同义，但存档里不保存：续跑以本次传入的为准，不传则策略读到空映射，不会沿用存档前那次运行的值。

`market_rules` / `broker_profile` 的优先级为：显式参数 > `config.market_rules` / `config.broker_profile` > checkpoint 存档里的已解析配置 > 规则表/默认。checkpoint schema 已升级到 v3（`CHECKPOINT_SCHEMA_VERSION = 3`），存档写入 `schema_version`、`instrument_specs`、`market_rules` 与 `broker_profile`，引擎状态字节带 `AKQS` 魔数与 u32 小端版本头；v2 及更早的旧版本存档不兼容，读取时抛 `ValueError`，请用旧版本读取或重新运行生成。`save_checkpoint(engine, strategy, path, config=result)` 必须传 `config=result`（或含 `instrument_rules` 的 `resolved_config` 字典），否则抛 `ValueError`。

`pre_trade_checks`（[下单前检查](#pre-trade-checks)）与 `run_backtest` 同义，存档里同样不保存：续跑时需重新传入，不传则续跑段没有检查。

**通用行为说明（主要对应 `run_backtest`，`run_from_checkpoint` 共享其中的成交/风控/策略映射规则）:**

*   `data`: 回测数据。支持单个 DataFrame，`{symbol: DataFrame}` 字典，`List[Bar]`，`DataFeed`，或实现 `DataFeedAdapter.load(request)` 的对象。只有日期（本地 0 点）的数据改写到交易日收盘时刻只针对 DataFrame 与 Bar 列表输入；`DataFeed` 输入不改写时间戳，`freq` 对它也只注入 `self.freq`、不按周期填 bar 的区间（周、月等周期同样如此）：需要按周期的区间时请改用 DataFrame / Bar 列表，或自建 `Bar` 时给 `interval_start`、`add_arrays(interval_starts=...)`。唯一的自动处理是下文 `freq` 一条所说的带时刻日线识别：`DataFeed` 里没带区间、打在 15:00 等时刻的日线同样按“时间戳−24h”补区间，自带区间的不覆盖。自建 `DataFeed` 装完数据后应调用 `feed.sort()`；没按时间排序时 `run_backtest` 会自动排序并告警一次（`feed.is_sorted()` 可自查）。
*   `strategy`: 策略类、策略实例，或 `on_bar` 函数（函数式编程风格）。
*   `strategy_source` / `strategy_loader` / `strategy_loader_options`: 动态策略加载入口。`strategy=None` 时可直接从源码、路径或自定义加载器构造策略。
*   `initialize` / `on_start` / `on_resume` / `on_stop`: 函数式策略生命周期回调；其中 `on_resume(ctx)` 仅在 checkpoint 恢复后的热启动阶段触发，且先于 `on_start(ctx)`。
*   `on_tick` / `on_order` / `on_trade` / `on_reject` / `on_before_trading` / `on_after_trading` / `on_cross_section` / `on_bars` / `on_portfolio_update` / `on_error` / `on_expiry` / `on_pre_open` / `on_timer` / `on_train_signal`: 函数式策略事件回调；`on_bars(ctx, batch)` 每个时间片触发一次（实验性），见[策略指南](../guide/strategy.md#on-bars)；其中 `on_expiry(ctx, event)` 在引擎实际执行到期结算后触发，`on_pre_open(ctx, event)` 在交易日首个时段开始前 1ns 触发（A 股 09:15 开盘集合竞价前），适合“盘前决策，本次 open 成交”，交易日钩子的完整时点见下文 [`akquant.Strategy`](#akquantstrategy)；`on_error(ctx, error, source, payload)` 会在其他用户回调抛出异常时触发；`on_train_signal(ctx)` 仅在 ML 滚动训练窗口触发。
*   `symbols`: 标的代码或代码列表。默认 `None`（**未显式传入**）：数据里出现的标的即视为要跑的标的（“数据即订阅”），行为与传入前完全一致。**显式传入**（哪怕传的是当前数据里已有的标的）后语义变为「只跑这些标的」：白名单外的标的会被前置过滤掉，不进入引擎、不参与撮合与统计（多标的输入下，回测结果可能因此变化）；显式传入空集合会报错，而不是退化为不过滤。白名单实际由 `symbols` ∪ `config.instruments` ∪（`__init__` 阶段）`self.subscribe()` 已订阅的标的三者合并而成；显式传了 `symbols` 后，`on_start` 里再 `subscribe()` 白名单外的标的会抛 `ValueError`（详见[策略指南](../guide/strategy.md)「策略生命周期」一节 `on_start` 的说明）。此校验仅作用于回测：实盘 `run_live` 从不下发白名单，`subscribe()` 不受约束。
    *   **`run_from_checkpoint` 的特例**：白名单合并的第三项不只是本次调用 `__init__` 阶段的 `subscribe()`——热启动恢复出来的策略实例带着**从存档 pickle 恢复的** `_subscriptions`（即上一段运行期间、含 `on_start` 里新增的全部订阅），这些也会并入白名单。也就是说，若阶段一的策略订阅过某个标的，阶段二哪怕不再显式 `subscribe()` 它，只要阶段二传了 `symbols`，该标的仍会留在合并后的白名单里——这是热启动「延续上一段状态」的整体语义的一部分，与「`__init__` 阶段订阅」并入 `run_backtest` 白名单的规则并非完全对称，请勿照搬 `run_backtest` 的白名单范围去推断 `run_from_checkpoint` 的实际过滤结果。
    *   **迁移提示（旧版 `symbols="BENCHMARK"` 写法）**：改动前，`symbol`/`symbols` 的签名默认值就是字面量 `"BENCHMARK"`（仓库内部分热启动示例也这么显式写过）。升级后，显式传入的值一律被当作真实过滤条件，不再等价于「未传」，且不同数据形态下会向**相反方向**出错：`List[Bar]` / `DataFeed` 形态因为数据里没有任何标的字面量等于 `"BENCHMARK"`，白名单谁都不放行，回测直接空跑（只有一条 WARNING，其余悄无声息）；`DataFrame` / `Dict[str, DataFrame]` 形态则因为 `"BENCHMARK"` 触发了既有前置过滤判据的短路，反而完全不过滤。升级方式很简单：把显式的 `symbols="BENCHMARK"` **删掉（省略该参数）**，不要迁移成其他字面量。
*   `initial_cash`: 初始资金。未显式传入时会回落到 `StrategyConfig.initial_cash`，其默认值为 `100000.0`。
*   `commission_policy`: 运行级默认佣金策略。支持三种模式：
    *   `{"type": "percent", "value": 0.0003}`: 按成交额比例收费。
    *   `{"type": "fixed", "value": 3.0}`: 每次成交固定收取 3 元。
    *   `{"type": "per_unit", "value": 0.01}`: 按成交数量线性收费，即 `fill_quantity * 0.01`；期货数量以手计，`per_unit` 即每手固定金额（元/手）。
    *   若显式提供，优先级高于 `commission_rate`；`commission_rate` 仍保留为兼容入口。
*   **费率作用范围**：`commission_policy` / `commission_rate` / `transfer_fee_rate` / `min_commission` 同时作用于股票与基金（ETF）；股票、基金、期货、期权默认走 ChinaMarket，此时 `stamp_tax_rate` 只在股票卖出时收取，基金不收印花税；只有 Crypto/Forex 走 SimpleMarket 时所有资产共用一份费率。期货未配置 `CNFuturesRules` 时全局 `commission_policy` 的三种口径原样作用于期货（按成交额比例 / 每笔固定 / 按手即元/手）；期权的费率另有配置（`market_rules=MarketRulesConfig(rule_tables=(CNOptionsRules(...),))`）。按品种不同费率用 `InstrumentConfig.commission_rate` 等字段覆盖。
*   `stamp_tax_schedule`: 印花税时间表 `[(生效日, 税率), ...]`，默认 `None`。按每笔成交的成交日（回测时区下的日期）取生效日不晚于它的最后一项，早于第一项的取第一项；生效日可写 `"YYYY-MM-DD"`、`date` 或 `pd.Timestamp`，顺序不限。A 股用 `aq.CN_STOCK_STAMP_TAX_SCHEDULE`（2008-09-19 起 0.1%、2023-08-28 起 0.05%，卖出单边），三个 A 股 `broker_profile` 模板默认带它。优先级：显式时间表 > 显式 `stamp_tax_rate`（全程固定、不查表）> 模板的时间表；`stamp_tax_rate` 与 `stamp_tax_schedule` 同时传会报错。使用时间表时策略读到的 `self.stamp_tax_rate` 是最新一档。`InstrumentConfig.stamp_tax_rate` 按品种覆盖的仍是固定税率。`run_from_checkpoint` 续跑沿用存档里的时间表，也可以重新传。
*   legacy 价格基准参数：已移除。
*   legacy 时序参数：已移除。
*   `fill_policy`: 运行级默认成交语义，接受一个 `FillMode` 对象（从 `akquant` 顶层导入）。五个命名模式：
    *   `NextOpen()`: 下一根 K 线开盘价成交（默认，无未来函数）。
    *   `NextClose()`: 下一根 K 线收盘价成交。
    *   `NextAverage()`: 下一根 K 线 OHLC4 均价成交。
    *   `NextHighLowMid()`: 下一根 K 线 HL2（高低中价）成交。
    *   `CurrentClose(timer_fill_timing="immediate"|"deferred")`: 当根收盘价成交；`timer_fill_timing` 仅影响 `on_timer` 触发的订单如何撮合（`immediate` 当期成交，`deferred` 顺延到下一根 bar）。
*   旧的 `fill_policy=dict`（`price_basis`/`bar_offset`/`temporal`）与 `make_fill_policy(...)` 已移除，传入 dict 会抛出 `TypeError`。请改用上述 `FillMode` 构造器。
*   `legacy_execution_policy_compat`（通过 `**kwargs`）: 已移除。
*   迁移建议：legacy 执行参数已不再接受，统一使用 `FillMode` 对象。
*   `strict_strategy_params`: 是否严格校验策略构造参数（默认 `True`）。
*   `**kwargs`: 少数引擎参数经它传入（`multiplier`、`margin_ratio`、`tick_size`、`asset_type`、`instruments` 等），其余按策略参数处理。传策略类时须是该类声明过的参数字段；传策略实例或函数式策略时不接受其他参数。无法识别的参数在 `strict_strategy_params=True` 时抛 `TypeError`，为 `False` 时告警后忽略。标的配置不在此列，用 `config=BacktestConfig(instruments_config=...)`。
    *   当传入策略不接受的参数时会立即抛错；
    *   推荐保持默认值，避免参数错配被静默忽略导致回测结果偏差。
*   `freq`: 数据周期，默认 `None`。`data` 为含 `Tick` 的列表时是 tick 聚合周期（只支持整数分钟，如 `"1min"`），把 tick 合成 bar 并同时触发 `on_bar`；bar 数据（DataFrame、`List[Bar]`、catalog）也可传，用来声明 bar 周期并填 bar 的区间起点（`interval_start = 时间戳 − 周期`），写法为“正整数 + 单位”，单位 `min` / `h` / `d`（或 `day`），如 `"1min"`、`"5min"`、`"1h"`、`"1d"`。周、月、季、年线写成 `"1w"`、`"1mon"`、`"1q"`、`"1y"`（单位 `w` / `mon` / `q` / `y`，也接受全称 `week` / `month` / `quarter` / `year`，大小写不敏感，可带倍数如 `"2w"`；月不能写成 `m` / `M`，以免与分钟混淆）：这些周期长度不固定，每根 bar 的区间是“同一品种上一根 bar 的时间戳到本根时间戳”，该品种第一根取名义长度（周 7 天、月 31 天、季 92 天、年 366 天）；整周停牌等缺根时区间相应变长。打在 15:00 的周、月线传了这些写法后按连续竞价撮合（市价单按下一根开盘价成交、挂单按最高最低价比对、`is_market_open()` 为真、`simulate_ticks` 每根生成四个模拟 tick）；不传时引擎同样识别并补“时间戳−24h”的区间（时段连续竞价、撮合与显式传周期一致），并告警一次。基础数据是周、月、季、年线时不支持再用 `subscribe_bars` / `I(freq=...)` 声明窗口周期（报错）。`run_from_checkpoint` 续跑时，续接数据带上存档前最后一根 bar 才能按它取区间，否则续接段每个品种的第一根退回名义长度。只有日期（本地 0 点）的日线不需要传，会自动改写到交易日收盘时刻；打在 15:00 等非 0 点时刻的日线不传 `freq` 时，引擎识别后按“时间戳−24h”补区间，撮合与 `freq="1d"` 一致并告警一次；识别不了的数据（单根、混有本地 0 点或盘中时刻的行等）仍按“时间戳前 1ns”判时段（15:00 即 14:59:59.999…，收盘集合竞价），订单排到下一根 bar。策略的 `self.freq` 即该值。
*   `sessions`: 代码前缀 → 时段模板名或自定义时段表（`"default"` 为全局默认），默认 `None`。不传时中国时区按资产类型取默认（股票/基金 `CN_STOCK`、期货 `CN_FUTURES_DAY`、期权 `CN_OPTION`，其他资产 `ALWAYS_OPEN`），其他时区全天连续（`ALWAYS_OPEN`）。可选模板见 `aq.SessionResolver.templates()`；自定义时段表写法见下文「配置系统详解」中的时段说明与[第 7 章](../textbook/07_futures.md)。
*   `trading_calendar`: 交易日列表（`date` / 字符串 / `Timestamp`），默认 `None`。不传时：中国时区用内置的交易所日历（沪深及期货交易所的休市安排，随版本更新，覆盖范围见 `SessionResolver.builtin_calendar_range()`），节假日不算交易日；回测还会把数据里出现过行情的日期并入交易日。超出内置日历范围的日期、以及非中国时区的自定义时段表，回测以数据为准（所有标的都没有行情的工作日不算交易日），实盘按工作日推算并告警一次。`ALWAYS_OPEN` 每天都算。传了日历时以它为准，数据时刻超出所传日历覆盖范围时报 `ValueError`。
*   `default_sellable_after_days`: 运行级默认 T+N 规则（0=T+0，1=T+1），仅作用于未在 `InstrumentConfig.sellable_after_days` 上显式配置的 STOCK/FUND；不传时按市场解析：CN 市场（显式 `market="CN"`、`.SH`/`.SZ`/`.BJ` 后缀，或中国时区兜底） STOCK/FUND 默认 T+1，HK/US/OTHER 与期货/期权默认 T+0。它只是默认值，不会改变市场模型（股票/基金/期货/期权默认 ChinaMarket，Crypto/Forex 走 SimpleMarket）。
*   `slippage`: 全局滑点 (默认 `None`，即不加滑点)。必须写成策略字典，例如 `{"type": "percent", "value": 0.0001}` 代表 1bp (0.01%) 的百分比滑点，`{"type": "fixed", "value": 0.2}` 代表固定价差，`{"type": "ticks", "value": 1}` 代表 1 个最小变动价位（按每个成交标的自己的 `tick_size` 换算，股票与 ETF 混合的组合里各按各的价位，不要求 `tick_size` 相同）。滑点单边生效：买入加价、卖出减价，一买一卖的成本是两倍。滑点后的成交价不按 `tick_size` 取整；卖出价不低于 1 个 `tick_size`（成交基准价本身更低时不低于基准价），避免滑点大于价格时出现 0 或负的成交价。不再接受裸数字（含 `0`），传入会抛 `TypeError`。要关掉滑点（包括覆盖 `broker_profile` 模板里的滑点）传 `{"type": "zero"}`；不传或传 `None` 表示不覆盖，设了 `broker_profile` 时沿用模板的滑点，否则不加滑点。
*   `volume_limit_pct`: 成交量限制比例，默认 `None`（不限制，等同 0）。设为 0.25 时单根 bar 最多成交该 bar 成交量的 25%，**这个上限由同一根 bar 上该品种的全部委托共用**（不分买卖方向、不分策略槽位）：按撮合顺序（先卖后买，同方向按提交先后）依次扣减，先撮合的委托用掉多少，后面的委托只能用剩下的，用完后其余委托留到后续 bar。截断量按手数向下取整，不足一手则本根不成交、订单继续挂着。订单剩余量不超过当根剩余上限时仍一次成交（可能是零股，比如卖出最后剩下的 50 股）。`FOK` 委托当根成交不完就一股不成交、整笔撤销；`IOC` 委托成交当根能成交的部分，剩余量随即撤销（订单终态为 `Cancelled`，`filled_quantity` 为已成交量）。**bar 的成交量必须与下单数量同单位**：AKShare 的东方财富接口 `stock_zh_a_hist_em` 成交量单位是“手”，需先乘以 100 再开启量限；新浪接口 `stock_zh_a_hist_sina` 的单位已是“股”，无需换算。量限只作用于 bar 撮合，tick 驱动的撮合不受量限约束。数量可为小数的品种（加密货币、外汇）需设置 `lot_size`（默认 1），否则截断后的数量会向下取整为整数。
*   `warmup_period`: 策略预热期（Bar 数量）。历史缓冲深度取它与 `history_depth` 的较大值；每个标的攒够这么多根 Bar 之前不调 `on_bar` / `on_bars`，只更新指标。预热门槛只挡这两个回调：`on_after_trading`、`on_before_trading`、`on_timer`、`on_tick` 等照常触发，在这些回调里下单的策略需自己判断指标是否就绪。
*   `start_time` / `end_time`: 回测开始/结束时间。若传入 naive 时间字符串或 `Timestamp`，会按当前 `timezone` 解释，再转换为 UTC 参与过滤。
    *   **`start_time` 就是考核起点**：`on_bar`、撮合、权益曲线与全部绩效统计都从它开始。数据里更早的部分怎么用取决于 `history_depth`：大于 0 时保留下来，只用于填充历史缓冲和指标（`get_history`、`I()` 在第一根 `on_bar` 就有值），不调 `on_bar`、不撮合、不计入权益曲线；为 0 时直接丢弃。
    *   给滚动指标多喂了一段预热数据时，用 `start_time` 声明考核起点、用 `history_depth` 声明要保留多少根，不要不传 `start_time` 只靠多喂数据：那样预热期的空仓日会计入权益曲线，年化收益与波动率被摊薄。
*   `catalog_path`: 当 `data` 未显式传入时，可从该目录按 `ParquetDataCatalog` 规则加载数据。
*   `config`: `BacktestConfig` 配置对象，用于集中管理配置。
*   `lot_size`: 最小交易单位。如果是 `int`，应用于所有标的；如果是字典，按标的匹配。
*   `custom_matchers`: 自定义撮合器字典（`AssetType` → 撮合器对象）。撮合器实现 `match(order, event, instrument, bar_index)`：返回 `Trade` 表示成交，返回 `None` 表示本次不成交。订单的已成交量、成交均价和状态由引擎按返回的成交更新，撮合器不必自己改订单；分批成交时订单保持在途（`PartiallyFilled`），之后继续送进 `match`。订单号、品种、方向与订单不符，或数量不为正、超过订单剩余量的成交被忽略（不入账、不改订单），并记一条错误日志。成交的手续费入账时由引擎按费率重算，`Trade` 里填的 `commission` 不被采用。
*   `risk_config`: 风控配置。支持字典 (e.g., `{"max_position_pct": 0.1}`) 或 `RiskConfig` 对象。如果同时提供了 `config.strategy_config.risk`，此参数将覆盖其中的同名字段。
*   `strategy_runtime_config` / `runtime_config_override`: 运行时行为注入与冲突处理开关，支持 `StrategyRuntimeConfig` 或 `dict`。
*   `strategies_by_slot`: 可选多策略映射。键为 slot id，值为策略类/实例/函数式 on_bar 回调；用于启用 slot 迭代执行。
*   `indicators`: 可选指标脚本列表（`aq.Indicator` 的子类或实例），每个脚本并入 `strategies_by_slot` 成为独立 slot，key 取类定义行的 `id`（省略为类名 snake_case）。与 `strategy_id` 或已有 slot key 重复时报 `ValueError`，混入非 `aq.Indicator` 时报 `TypeError`。`run_live(indicators=...)` 语义相同。见下文 [`akquant.Indicator`](#akquant-indicator)。
*   `strategy_fill_policy`: 可选策略级默认成交策略映射（`strategy_id -> FillMode`）。
    下单时优先级：订单级 `fill_mode` > `strategy_fill_policy[strategy_id]` > 运行级 `fill_policy`。
*   `strategy_slippage`: 可选策略级默认滑点映射（`strategy_id -> slippage`）。
    下单时优先级：订单级 `slippage` > `strategy_slippage[strategy_id]` > 运行级 `slippage`。
*   `strategy_commission`: 可选策略级默认佣金映射（`strategy_id -> commission`）。
    下单时优先级：订单级 `commission` > `strategy_commission[strategy_id]` > 运行级佣金模型。
*   `commission` / `strategy_commission` 中的 `CommissionPolicy` 与运行级 `commission_policy` 共享同一结构：

```python
{"type": "percent" | "fixed" | "per_unit", "value": non_negative_number}
```

    *   `percent`: 按成交额比例收费。
    *   `fixed`: 每次成交固定金额，不随成交数量变化。
    *   `per_unit`: 按成交数量收费，适合“每股/每手/每份”线性收费场景。
*   配置分层（推荐心智模型）：
    1) 订单级（`buy/sell/submit_order` 传参）；
    2) 策略映射级（`strategy_*`，按 `strategy_id/slot`）；
    3) 运行级（`run_backtest` 参数）；
    4) 市场默认（market model 内建默认规则）。
*   T+1 范围说明：`default_sellable_after_days` 是运行级全局默认值；按品种的规则用 `InstrumentConfig.sellable_after_days`（0=T+0，1=T+1）覆盖，优先级：显式品种配置 > `run_backtest(default_sellable_after_days=...)` > 市场/资产类别默认（CN 市场（显式 `market="CN"`、`.SH`/`.SZ`/`.BJ` 后缀，或中国时区兜底） STOCK/FUND 为 T+1，其余 T+0）。仍不支持按 `strategy_id` 分层配置。`run_backtest` 的结果在 `resolved_config["instrument_rules"]` 中给出每个品种解析后的完整规格与来源（结构见 [Runtime Config 指南](../advanced/runtime_config.md)）。
*   `analyzer_plugins`: 可选 Analyzer 插件列表。插件接收 `on_start/on_bar/on_trade/on_finish` 生命周期回调，结果汇总到 `result.analyzer_outputs`。
*   `on_event`: 可选事件回调。不传时内部使用 no-op 回调并保持阻塞返回语义；传入时可实时消费事件。
*   `broker_profile`: 可选券商成本/执行模板，用于快速注入费率/滑点/最小手数/每手数量等默认值，显式参数优先（滑点同理：要覆盖模板里的滑点须显式传 `slippage={"type": "zero"}` 或其他策略字典，不传或传 `None` 时模板滑点生效）。内置模板名：`cn_stock_standard`、`cn_stock_t1_low_fee`、`cn_stock_sim_high_slippage`；也可传 `BrokerProfile(...)` 对象。模板不含交易制度规则（T+1 按市场/资产类别解析），也不再接受字典模板（传字典抛 `TypeError`）。
*   `market_rules`: 运行级市场规则配置 `MarketRulesConfig`（`enforce_tick_size` / `enforce_lot_size` / `enforce_price_limit` / `price_limit_mode` / `price_limit_missing` / `limit_up_key` / `limit_down_key` / `slippage_price_bounds` / `auction_zero_volume` / `state_provider` / `state_provider_strict` / `state_provider_execution_check` / `rule_tables` / `price_limit_table`），详见下文 `akquant.MarketRulesConfig` 与 [Runtime Config 指南](../advanced/runtime_config.md)。

**fill_policy 推荐示例（主路径）：**

```python
import akquant as aq
from akquant import NextClose, CurrentClose

# 下一根 K 线收盘价成交
result = aq.run_backtest(
    data=data,
    strategy=MyStrategy,
    symbols="000001",
    fill_policy=NextClose(),
)

# 当根收盘价 + timer 订单顺延到下一根 bar
result = aq.run_backtest(
    data=data,
    strategy=MyStrategy,
    symbols="000001",
    fill_policy=CurrentClose(timer_fill_timing="deferred"),
)
```

**执行语义速查（五个命名模式）：**

| 场景 | `FillMode` |
| :--- | :--- |
| next-open 风格成交（默认） | `NextOpen()` |
| 当根收盘价成交 | `CurrentClose()` |
| 下一根收盘价成交 | `NextClose()` |
| 下一根 OHLC 均价成交 | `NextAverage()` |
| 下一根 HL2 成交 | `NextHighLowMid()` |

说明：
* 只有 `CurrentClose` 支持 `timer_fill_timing` 参数；其余模式的 `on_timer` 订单均在下一根 bar 成交。
* `timer_fill_timing="immediate"`（默认）：timer 触发即在当根收盘价成交；`"deferred"`：timer 不构成成交点，顺延到下一根 bar。它只影响 `on_timer` 订单，对普通 `on_bar` 订单无影响。

**DataFeedAdapter 用法（多时间框）:**

```python
import akquant as aq

base = aq.CSVFeedAdapter(path_template="/data/{symbol}.csv")

feed_15m = base.resample(freq="15min", emit_partial=False)  # 引擎窗口聚合，与 subscribe_bars 一致
feed_replay = base.replay(
    freq="1h",
    align="session",            # session（引擎窗口聚合）| global（pandas 全局时钟）
    emit_partial=False,
    session_windows=[("09:30", "11:30"), ("13:00", "15:00")],  # 仅 align='session'
)

result = aq.run_backtest(
    data=feed_replay,
    strategy=MyStrategy,
    symbols="000001",
    show_progress=False,
)
```

*   `resample` 与 `align="session"` 走引擎窗口聚合器（与 `subscribe_bars` 同一实现）：日内按交易日与交易块切分，日/周/月按交易日切分；`freq` 支持 `Nmin`/`Nh`/`1d`/`1w`/`1mon`（也接受 `1D`/`1W`/`1ME`），固定右闭右标；`session_windows` 可覆盖时段表。
*   `align="global"`: 按 pandas 全局时钟在请求时区聚合，不按交易日/时段切段，支持任意 pandas 周期与 `label`/`closed`；不接受时段相关参数。
*   参数建议：统一使用 `symbols`。`run_backtest`/`run_from_checkpoint` 已不再接受 `symbol` 参数。

**兼容与迁移说明:**

*   推荐逐步将实时 UI / 日志 / 告警接入迁移到 `run_backtest(..., on_event=...)`。
*   流式场景统一使用 `run_backtest(..., on_event=...)`。
*   legacy 执行语义兼容开关已移除。
*   legacy 执行参数与 `legacy_execution_policy_compat` 不再接受。
*   公开执行配置全量统一使用 `FillMode` 对象（`fill_policy=NextOpen()` 等）。
*   在 PyCharm 中若未开启终端仿真，原生进度条可能不可见；可开启 `Emulate terminal in output console` 或改用 `on_event` 的 `progress` 事件输出文本进度。
*   阶段 5 后不再提供运行时参数级回滚开关；如需回滚请使用版本级回滚策略。

**阶段 5 迁移 FAQ:**

*   `run_backtest` 是否改名？不改名，调用方式保持不变。
*   `run_backtest` 是否仍可不传 `on_event`？可以，不传时仍返回同样的结果对象语义。
*   PyCharm 看不到进度条怎么办？先确认 `show_progress=True`，并在 Run 配置中开启 `Emulate terminal in output console`；若仍不可见，使用 `on_event` 消费 `progress` 事件打印文本进度。
*   线上出现问题如何回退？使用版本级回滚，不再支持 `_engine_mode` 参数级回切。
*   还可以继续用 `symbol` 吗？不可以。请统一迁移到 `symbols`。

### `akquant.merge_results`

```python
def merge_results(
    *results: BacktestResult,
    drop_expired_instruments: bool = True,
    dedupe_boundary: bool = True,
) -> MergedResult
```

把 `run_from_checkpoint` 分阶段续跑产生的多段 `BacktestResult` 按时间顺序合并成
一个 `MergedResult`，提供与 `BacktestResult` 一致的只读视图（`equity_curve` /
`cash_curve` / `margin_curve` / `orders_df` / `trades_df` / `executions_df` /
`positions_df` / `daily_returns` / `to_quantstats`）。

**行为:**

*   曲线与订单/交易/执行/持仓按时间戳拼接；`dedupe_boundary=True` 时去除相邻段
    重叠的边界时间戳（同戳保留后一段，对齐引擎 upsert 语义）。
*   各段必须**时间递增、互不重叠**（允许 gap）；重叠段抛 `ValueError`。
*   `drop_expired_instruments=True` 时，依据各段策略 instrument snapshot 的
    `expiry_date` 清理已过期合约的持仓行，避免长区间资产爆炸。

**metrics 为核心子集:** `MergedResult.metrics` / `metrics_df` 仅重算能从合并权益
曲线 + 交易明细无歧义推导的指标(`total_return_pct` / `max_drawdown` /
`sharpe_ratio` / `sortino_ratio` / `calmar_ratio` / `volatility` /
`annualized_return` / `win_rate` / `profit_factor` / `end_market_value` 等，
口径对齐单段回测)。其余依赖引擎内部态的字段不提供,访问时抛 `AttributeError`;
如需完整 60 项指标,请在单段完整回测的 `BacktestResult` 上读取。

### 流式参数与事件 (`run_backtest`)

**关键参数:**

*   `on_event`: 流式事件回调函数（可选），参数为 `BacktestStreamEvent`；不传时内部使用 no-op 回调。
*   `stream_progress_interval`: `progress` 事件采样间隔（正整数）。
*   `stream_equity_interval`: `equity` 事件采样间隔（正整数）。
*   `stream_batch_size`: 事件批量刷新阈值（正整数）。
*   `stream_max_buffer`: 缓冲区上限（正整数）。
*   `stream_error_mode`: 回调异常处理策略。
    *   `"continue"`: 回调报错后继续回测，并在结束事件中回传统计信息。
    *   `"fail_fast"`: 回调首次报错后立即终止，并抛出异常。
*   `stream_mode`: 流式模式。
    *   `"observability"`: 观测模式，允许采样与非关键事件背压丢弃。
    *   `"audit"`: 审计模式，禁用采样并采用阻塞背压（不丢弃非关键事件）。
*   `strategy_id`（通过 `**kwargs` 透传）: 为交易相关事件与结果打上策略归属，默认 `_default`。

**事件结构 (`BacktestStreamEvent`):**

*   `run_id`: 本次流式回测 ID。
*   `seq`: 事件序号（单调递增）。
*   `ts`: 事件时间戳（纳秒）。
*   `event_type`: 事件类型。
*   `symbol`: 关联标的（部分事件为空）。
*   `level`: 事件级别（如 `info`、`warn`、`error`）。
*   `payload`: 事件内容字典（字符串键值）。

**常见 `event_type`:**

*   生命周期: `started`, `finished`
*   采样更新: `progress`, `equity`
*   交易相关: `order`, `trade`, `risk`, `expiry`
*   运行异常: `error`
*   行情流: `tick`
*   用户消息: `user_event`（`Strategy.notify` 发出，见 [`akquant.Strategy`](#akquantstrategy) 的 `notify`；`payload` 带 `key`、`text`、`data`、`owner_strategy_id`，顶层 `level` 为 `info` / `warn` / `error`）。消费事件的一方用 `akquant.to_user_message(event)` 归一成与本流其他事件同形的信封（`channel="user"`、`type="event"`，消息体在 `message` 下，`data` 已解析），不是 `user_event` 时返回 `None`；`akquant.is_user_stream_event(event)` 只做判定。

**交易事件 payload 常用字段 (`order`/`trade`/`risk`/`expiry`):**

*   `owner_strategy_id`: 策略归属 ID（默认 `_default`）。
*   `order_id`: 订单 ID（`order`/`trade`/`risk`）。
*   `symbol`: 标的代码（`order`/`risk`）。
*   `status`: 订单状态（`order`）。
*   `filled_qty`: 订单已成交量（`order`）。
*   `trade_id`: 成交 ID（`trade`）。
*   `price`: 成交价格（`trade`）。
*   `quantity`: 成交数量（`trade`）。
*   `reason`: 风控拒绝原因（`risk`）。
*   `expiry_date`: 到期日（`expiry`，`YYYYMMDD`）。
*   `quantity_before`: 到期前持仓数量（`expiry`）。
*   `quantity_closed`: 本次因到期关闭的数量（`expiry`）。
*   `cash_flow`: 到期结算现金流（`expiry`）。
*   `settlement_type`: 到期结算模式（`expiry`，如 `cash`、`settlement_price`、`force_close`；期权实物交割为 `physical`）。
*   `settlement_price`: 实际采用的结算价（`expiry`，存在时提供）。
*   `delivery_symbol` / `delivery_quantity` / `delivery_price`: 期权实物交割的标的代码、带符号数量（按标的合约计量单位）与行权价（`expiry`，仅 `settlement_type="physical"` 的实值交割提供）。
*   流式 `expiry` 事件不含 `fee` 字段；期权行权结算费只出现在 `on_expiry` 回调的事件字典里（`fee`）。

**`finished.payload` 常用字段:**

*   `status`: `completed` 或 `failed`
*   `processed_events`: 已处理事件数
*   `total_trades`: 总成交笔数
*   `callback_error_count`: 回调报错次数
*   `dropped_event_count`: 背压丢弃事件总数
*   `dropped_event_count_by_type`: 按事件类型聚合的丢弃计数（`event=count` 逗号拼接）
*   `stream_mode`: 当前流式模式（`observability` 或 `audit`）
*   `sampling_enabled`: 是否启用采样（`true`/`false`）
*   `backpressure_policy`: 背压策略（`drop_non_critical` 或 `block`）
*   `last_callback_error`: 最近一次回调报错信息（存在时提供）
*   `reason`: 失败原因（存在时提供）

### `akquant.BacktestConfig`

用于集中配置回测参数的数据类。

```python
@dataclass
class BacktestConfig:
    strategy_config: StrategyConfig
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    instruments: Optional[List[str]] = None
    instruments_config: Optional[Union[List[InstrumentConfig], Dict[str, InstrumentConfig]]] = None
    market_rules: Optional[MarketRulesConfig] = None
    broker_profile: Optional[Union[str, BrokerProfile]] = None
    benchmark: Optional[str] = None
    timezone: str = "Asia/Shanghai"
    show_progress: bool = True
    history_depth: int = 0

    # Analysis & Bootstrap
    bootstrap_samples: int = 1000
    bootstrap_sample_size: Optional[int] = None
    analysis_config: Optional[Dict[str, Any]] = None

```

### `akquant.StrategyConfig`

策略层面的配置，包含资金、费率和风控。

```python
@dataclass
class StrategyConfig:
    initial_cash: float = 100000.0
    commission_rate: float = 0.0
    commission_policy: Optional[Dict[str, Any]] = None
    stamp_tax_rate: float = 0.0
    transfer_fee_rate: float = 0.0
    min_commission: float = 0.0
    enable_fractional_shares: bool = False
    round_fill_price: bool = False
    slippage: Optional[Dict[str, Any]] = None
    volume_limit_pct: float = 0.0
    max_long_positions: Optional[int] = None
    max_short_positions: Optional[int] = None
    exit_on_last_bar: bool = True
    risk: Optional[RiskConfig] = None
    strategy_id: Optional[str] = None
    strategies_by_slot: Optional[Dict[str, Any]] = None
    strategy_source: Optional[str] = None
    strategy_loader: Optional[str] = None
    strategy_loader_options: Optional[Dict[str, Any]] = None
    strategy_max_order_value: Optional[Dict[str, float]] = None
    strategy_max_order_size: Optional[Dict[str, float]] = None
    strategy_max_position_size: Optional[Dict[str, float]] = None
    strategy_max_daily_loss: Optional[Dict[str, float]] = None
    strategy_max_drawdown: Optional[Dict[str, float]] = None
    strategy_reduce_only_after_risk: Optional[Dict[str, bool]] = None
    strategy_risk_cooldown_bars: Optional[Dict[str, int]] = None
    strategy_priority: Optional[Dict[str, int]] = None
    strategy_risk_budget: Optional[Dict[str, float]] = None
    strategy_fill_policy: Optional[Dict[str, Dict[str, Any]]] = None
    strategy_slippage: Optional[Dict[str, Dict[str, Any]]] = None
    strategy_commission: Optional[Dict[str, Dict[str, Any]]] = None
    portfolio_risk_budget: Optional[float] = None
```

### `akquant.InstrumentConfig`

用于配置单个标的属性的数据类。

```python
@dataclass
class InstrumentConfig:
    symbol: str
    asset_type: Any = UNSET   # "STOCK"/"FUTURES"/"FUND"/"OPTION" 或预设 "ETF_OPTION"/"CONVERTIBLE_BOND"
    multiplier: Any = UNSET
    margin_ratio: Any = UNSET
    tick_size: Any = UNSET
    lot_size: Any = UNSET
    min_quantity: Any = UNSET
    quantity_step: Any = UNSET

    # 费率与执行 (资产专用, 覆盖全局; ChinaMarket 下期权按张计费不受影响)
    commission_rate: Any = UNSET
    min_commission: Any = UNSET
    stamp_tax_rate: Any = UNSET
    transfer_fee_rate: Any = UNSET
    slippage: Any = UNSET
    volume_limit_pct: Any = UNSET   # 该品种成交量限制比例 (0 不限制), 覆盖 StrategyConfig.volume_limit_pct
    round_fill_price: Any = UNSET   # 该品种滑点后成交价是否按 tick_size 向不利方向取整, 覆盖 StrategyConfig.round_fill_price

    # 期权相关
    option_type: Optional[InstrumentOptionTypeInput] = None
    strike_price: Optional[float] = None
    expiry_date: Optional[Union[int, date, datetime]] = None
    underlying_symbol: Optional[str] = None
    option_margin_model: Optional[InstrumentOptionMarginModelInput] = None
    implied_volatility: Optional[float] = None
    reference_volatility: Optional[float] = None
    settlement_type: Optional[InstrumentSettlementTypeInput] = None
    settlement_price: Optional[float] = None  # 期权: 到期日标的结算价
    sellable_after_days: Any = UNSET
    market: Any = UNSET
    board: Any = UNSET
    price_limit_pct: Any = UNSET
    enforce_tick_size: Any = UNSET
    enforce_lot_size: Any = UNSET
    enforce_price_limit: Any = UNSET
    static_attrs: Dict[str, Union[str, int, float, bool]] = field(default_factory=dict)

    # 以下由 __post_init__ 填写, 不可传入
    product_preset: Optional[str]      # 展开前的品种预设名, 未用预设时为 None
```

`InstrumentConfig` 是**纯覆盖对象**：所有可选字段缺省为 `UNSET`（`akquant.rules.UNSET`），构造期只校验显式传入的值；品种预设与框架默认值留到解析期由 `InstrumentRuleResolver` 展开（`product_preset` 记录展开前的预设名，不再有 `defaulted_fields`）。

`sellable_after_days` 按品种声明买入后需等待的交易日数：`0` 为 T+0（当日可卖），`1` 为 T+1（下一交易日可卖），只允许这两个值；`FUTURES` / `OPTION` 设 `1` 会在构造 `InstrumentConfig` 时报 `ValueError`（设 `0` 允许），`STOCK` / `FUND` 支持 T+1。不设置（`None`）时沿用运行级默认（`run_backtest(default_sellable_after_days=...)` > 市场/资产类别默认：CN 市场（显式 `market="CN"`、`.SH`/`.SZ`/`.BJ` 后缀，或中国时区兜底） STOCK/FUND 为 T+1，HK/US/OTHER 与期货/期权为 T+0）。`market` 为可选市场归属（`"CN"` / `"HK"` / `"US"` / `"OTHER"`），优先级：显式 `market` > 代码后缀 > 时区兜底；它决定默认交易制度，不等同于交易所。`board` 为可选板块覆盖，取值 `"main"` / `"star"` / `"chinext"` / `"bse"` / `"fund"` / `"bond"` / `"other"`；不传时按 A 股代码前缀推断（如 `688`/`689` 为 `star`、`300`/`301` 为 `chinext`、`920` 与 4/8 开头 6 位代码为 `bse`、`600`/`601`/`603`/`605`/`000`/`001`/`002`/`003` 为 `main`）。`price_limit_pct` 为涨跌幅限制比例覆盖，取值 `[0, 1)`（如主板 `0.10`、科创板/创业板注册制后 `0.20`）；显式 `0` 表示关闭该品种涨跌停，不传时按首个交易日与板块查规则表；优先级为显式 `price_limit_pct` > 当日 `TradeState.price_limit_pct` > 生效日期板块规则表。`enforce_tick_size` / `enforce_lot_size` / `enforce_price_limit` 是品种级校验开关，解析后写入 `trading.validation` 并随 `Instrument` 下发到撮合层（回测、续跑与实盘 paper 均按品种生效）；运行级 `MarketRulesConfig.enforce_*` 是上限，全局关闭时品种级开关不能单独打开。显式 `enforce_price_limit=False` 还会抑制涨跌停推导、缺列处理与撮合层拦截。期货校验开关优先级为：显式 `InstrumentConfig` > 期货模板 / 前缀 `FuturesValidationRule` > `CNFuturesRules.enforce_*` 表级默认 > `True`（仅适用于 tick/数量开关 `enforce_tick_size` / `enforce_lot_size`，不适用于 `enforce_price_limit`）。`trading.validation.price_limit` 表示“该品种允许执行涨跌停拦截”：`price_limit_pct=None`（如无内置比例的基金）仍可按行情自带的 `limit_up` / `limit_down` 列拦截，只有显式或当日状态的 `price_limit_pct=0` 才关闭拦截。审计里的 `trading.validation` 记录解析后的有效开关。`run_backtest` / `run_from_checkpoint` 解析后的规则写入 `resolved_config["instrument_rules"]`（按品种记录完整规格：`identity` / `contract` / `trading` / `cost` / `execution` / `sources` / `rule_ids` / `rule_version` / `explicit_switches`，见 [Runtime Config 指南](../advanced/runtime_config.md)），续跑默认沿用；策略侧可通过 `self.get_instrument(symbol).sellable_after_days` 读取。`SimpleMarket` 与 `ChinaMarket` 共用同一套冻结/解冻结算。

`commission_rate` / `min_commission` / `stamp_tax_rate` / `transfer_fee_rate` 在 `run_backtest` 与 `run_from_checkpoint` 中按标的覆盖市场费率（ChinaMarket 下股票/基金四项全部生效、期货只认 `commission_rate`；SimpleMarket 下四项对所有资产生效）。ChinaMarket 下期权按张计费不受这些字段影响；但显式 `use_china_market=False` 走 SimpleMarket 时，覆盖同样作用于期权。`slippage` 字段已接入撮合，优先级：订单级 `slippage=` > 品种级 `InstrumentConfig.slippage` > 策略级 `strategy_slippage` > 全局 `StrategyConfig.slippage`；`run_from_checkpoint` 续跑同样按此优先级生效。`run_from_checkpoint` 续跑段的规则优先级为：显式新配置（`market_rules` / `broker_profile` / `config`）> checkpoint 存档规则（`instrument_specs`、`market_rules`、`broker_profile`）> 规则表/默认；显式传入的新 `broker_profile` 会覆盖存档模板并重新解析全局费率/滑点/量限与品种成本，不重传配置时存档里的品种级费用覆盖与滑点仍会重新下发到引擎。期权按张费率（`CNOptionsRules`）、期货前缀模板/费率/校验（`CNFuturesRules`）与按品种费用 / 滑点覆盖都会随存档重新下发（交易时段 `sessions` / `trading_calendar` 同样随存档保存，续跑不传时沿用）。已知限制：若第二阶段调用完全不传 `instruments`，第一阶段仅由数据键重新登记的期权会被判定为 STOCK。checkpoint schema 为 v3，旧存档（v2 及更早）读取时抛 `ValueError`，提示用旧版本读取或重新生成。

常用枚举（均可在 `akquant` 顶层直接访问）：

- `InstrumentAssetTypeEnum`: `STOCK` / `FUTURES` / `FUND` / `OPTION`
- `InstrumentOptionMarginModelEnum`: `RATIO` / `CHINA_SINGLE_LEG` / `US_BROKER_SINGLE_LEG` / `US_BROKER_SINGLE_LEG_VOL_ADJUSTED`（期权卖方保证金模型。这四个是目前内置的模型；引擎内每个模型是一个独立的实现，按名字登记，增加新口径不影响已有取值的结果）
- `InstrumentOptionTypeEnum`: `CALL` / `PUT`
- `InstrumentSettlementTypeEnum`: `CASH` / `SETTLEMENT_PRICE` / `FORCE_CLOSE` / `PHYSICAL`（`PHYSICAL` 仅期权可用，缺省仍为现金结算）

示例：

```python
conf = akquant.InstrumentConfig(
    symbol="IF2506",
    asset_type=akquant.InstrumentAssetTypeEnum.FUTURES,
    settlement_type=akquant.InstrumentSettlementTypeEnum.CASH,
)
```

### `akquant.InstrumentSnapshot`

策略侧可访问的标的静态属性快照对象（由引擎注入，通常通过 `Strategy.get_instrument*` 读取）。

```python
@dataclass(frozen=True)
class InstrumentSnapshot:
    symbol: str
    asset_type: Literal["STOCK", "FUTURES", "FUND", "OPTION"]
    multiplier: float
    margin_ratio: float
    tick_size: float
    lot_size: float
    option_margin_model: Optional[Literal["RATIO", "CHINA_SINGLE_LEG", "US_BROKER_SINGLE_LEG", "US_BROKER_SINGLE_LEG_VOL_ADJUSTED"]] = None
    option_type: Optional[Literal["CALL", "PUT"]] = None
    strike_price: Optional[float] = None
    expiry_date: Optional[int] = None  # YYYYMMDD
    underlying_symbol: Optional[str] = None
    implied_volatility: Optional[float] = None
    reference_volatility: Optional[float] = None
    settlement_type: Optional[Literal["CASH", "SETTLEMENT_PRICE", "FORCE_CLOSE", "PHYSICAL"]] = None
    settlement_price: Optional[float] = None
    static_attrs: Dict[str, Union[str, int, float, bool]] = field(default_factory=dict)
```

要点：

*   `expiry_date` 使用 `int(YYYYMMDD)` 语义。
*   快照在 `on_start` 即可访问。
*   建议在策略中通过 `get_instrument` / `get_instrument_config` / `get_instrument_field` 访问。
*   **回测与实盘的字段覆盖不同**：回测快照由 `InstrumentConfig` 灌入，字段齐全；实盘（`run_live`）只接 `Instrument` 对象，快照取自它可回读的 `symbol` / `asset_type` / `multiplier` / `margin_ratio` / `tick_size` / `lot_size` / `option_margin_model` / `option_type` / `strike_price` / `expiry_date` / `underlying_symbol` / `implied_volatility` / `reference_volatility`，`settlement_type` / `settlement_price` / `static_attrs` 在实盘快照里仍为 `None`（或空 dict）。期权策略若依赖这几项，需自行通过策略参数或 `context` 传入。

### `akquant.MarketRulesConfig`

运行级市场规则配置（`run_backtest(market_rules=...)` / `BacktestConfig.market_rules` / `run_live` / `run_from_checkpoint`）。不承载具体品种数值，只提供开关、提供者与规则表入口。

```python
@dataclass(frozen=True)
class MarketRulesConfig:
    enforce_tick_size: bool = True
    enforce_lot_size: bool = True
    enforce_price_limit: bool = True
    price_limit_mode: str = "strict"          # "strict" | "one_word"
    price_limit_missing: str = "warn"         # "allow" | "warn" | "error"
    limit_up_key: str = "limit_up"
    limit_down_key: str = "limit_down"
    slippage_price_bounds: str = "limit_only" # "limit_only" | "bar_hl"
    auction_zero_volume: str = "ignore_volume" # "ignore_volume" | "no_fill"
    state_provider: Any = None                # fn(symbol, timestamp) -> TradeState | None
    state_provider_strict: bool = False
    state_provider_execution_check: bool = False
    rule_tables: Tuple[Any, ...] = ()         # CNStockRules / CNFuturesRules / CNOptionsRules / 自定义
    price_limit_table: Any = CNStockPriceLimitTable()
```

非法枚举值、空列名、不可调用的 `state_provider`、非 bool 开关在构造时抛 `ValueError`。`rule_tables` 缺省为空（不开启分板块数量规则）。`auction_zero_volume` 为 `"no_fill"` 时，集合竞价时段零成交量的 bar 不撮合在途订单（订单保留并按原 TIF 处理）；缺省 `"ignore_volume"` 沿用不受成交量限制的兼容行为。`state_provider_execution_check` 为真时，回测/续跑按每根 bar 的执行事件时间戳调用 `state_provider`，不可交易的 bar 不撮合（回测预解析为时间戳表，实盘 paper 在撮合时逐 bar 回调）。`policy_dict()` / `to_dict()` 输出可序列化策略（不含 `state_provider`），`from_policy_dict(payload, state_provider=..., rule_tables=...)` 用于续跑重建。

### `akquant.BrokerProfile`

券商/成本模板（`broker_profile=BrokerProfile(...)` 或内置模板名），只提供成本与执行默认值，不影响市场制度规则。

```python
@dataclass(frozen=True)
class BrokerProfile:
    name: str
    commission_rate: Optional[float] = None
    stamp_tax_rate: Optional[float] = None
    transfer_fee_rate: Optional[float] = None
    stamp_tax_schedule: Tuple[Tuple[str, float], ...] = ()
    min_commission: Optional[float] = None
    slippage: Optional[Mapping[str, Any]] = None
    volume_limit_pct: Optional[float] = None
    lot_size: Optional[int] = None
```

内置模板：`cn_stock_standard`、`cn_stock_t1_low_fee`、`cn_stock_sim_high_slippage`（`BUILTIN_BROKER_PROFILES`）。`broker_profile` 不再接受字典（抛 `TypeError`），旧名 `cn_stock_miniqmt` 抛 `ValueError` 并提示改名为 `cn_stock_standard`。`BrokerProfile.lot_size` 当前只在回测/续跑中作为未显式设置 `lot_size` 品种的运行级兜底（来源标 `broker_profile`），实盘解析以 `Instrument.lot_size` 为准，也不会单独下发到撮合层。实盘 paper 撮合与回测、续跑共用同一套执行参数解析（`resolve_execution_params`）：显式 `run_live(commission_rate=..., slippage=...)` 等参数优先，其次取显式 `broker_profile` 模板、`strategy_config`，都没有时默认零成本。

### `akquant.CNStockRules`

A 股分板块申报数量规则表（不含每日状态），放入 `MarketRulesConfig.rule_tables`：

```python
@dataclass(frozen=True)
class CNStockRules:
    price_limit_table: CNStockPriceLimitTable = CNStockPriceLimitTable()
    overrides: Mapping[str, InstrumentRule] = {}
    version: str = "2026-12-24"

    def resolve_rule(self, symbol: str, timestamp: Any = None) -> Optional[InstrumentRule]: ...
```

默认：沪深主板/创业板最低 100 股、步长 100；科创板（688/689）最低 200 股、步长 1；北交所（920 及旧 4/8 开头）最低 100 股、步长 1。`overrides` 按代码覆盖。`to_dict()` / `from_dict()` 用于存档。

### `akquant.CNFuturesRules`

中国期货规则表（品种前缀模板、费率与校验开关），放入 `MarketRulesConfig.rule_tables`：

```python
@dataclass(frozen=True)
class CNFuturesRules:
    instrument_templates_by_symbol_prefix: Tuple[FuturesInstrumentTemplate, ...] = ()
    fee_by_symbol_prefix: Tuple[FuturesFeeRule, ...] = ()
    validation_by_symbol_prefix: Tuple[FuturesValidationRule, ...] = ()
    enforce_tick_size: bool = True
    enforce_lot_size: bool = True
    use_china_futures_market: bool = True
    version: str = "2026-12-24"
```

前缀按最长匹配合并模板、费率与校验开关；同一列表内前缀重复抛 `ValueError`。运行级 `MarketRulesConfig.enforce_*` 关闭时，品种级/前缀开关不能单独打开。

- `FuturesInstrumentTemplate(symbol_prefix, multiplier=None, margin_ratio=None, tick_size=None, lot_size=None, commission_rate=None, commission_type=None, enforce_tick_size=None, enforce_lot_size=None)`：前缀模板；数值须为正，`commission_rate >= 0`，`commission_type` 缺省按 `percent`，`symbol_prefix` 去空格大写且非空。
- `FuturesFeeRule(symbol_prefix, commission_rate, commission_type="percent")`：品种前缀费率；`commission_type` 取 `percent`（按成交额比例）、`fixed`（每笔固定金额）、`per_unit`（按数量；期货以手计，即元/手）。
- `FuturesValidationRule(symbol_prefix, enforce_tick_size=None, enforce_lot_size=None)`：至少设置一个开关。

### `akquant.CNOptionsRules`

中国期权费率表（按张计费），放入 `MarketRulesConfig.rule_tables`：

```python
@dataclass(frozen=True)
class CNOptionsRules:
    commission_per_contract: float = 5.0
    exchange_fee_per_contract: float = 1.3
    clearing_fee_per_contract: float = 0.3
    exercise_fee_per_contract: float = 0.6
    sell_open_exempt: bool = True
    fee_by_symbol_prefix: Tuple[OptionsFeeRule, ...] = ()
    use_china_market: bool = True
    version: str = "2026-12-24"

@dataclass(frozen=True)
class OptionsFeeRule:
    symbol_prefix: str
    commission_per_contract: float
    exchange_fee_per_contract: float = 1.3
    clearing_fee_per_contract: float = 0.3
    exercise_fee_per_contract: float = 0.6
    sell_open_exempt: bool = True
```

前缀按最长匹配覆盖全局费率；重复前缀抛 `ValueError`，非 `OptionsFeeRule` 元素抛 `TypeError`。

### `akquant.MarketRulesResolver`

组合 `MarketRulesConfig` 的每日状态与数量规则表的解析器（`akquant.rules.MarketRulesResolver` 导出）：

```python
class MarketRulesResolver:
    def __init__(self, market_rules: MarketRulesConfig) -> None: ...
    def resolve_trade_state(self, symbol: str, timestamp: Any = None) -> Optional[TradeState]: ...
    def resolve_rule(self, symbol: str, timestamp: Any = None) -> Optional[InstrumentRule]: ...
```

`resolve_trade_state` 先调用 `state_provider`，再依次询问规则表的 `resolve_trade_state` / `resolve_rule().trade_state`；`state_provider_strict=True` 时缺失状态视为不可交易。`resolve_rule` 返回合并了当日交易状态的数量规则，均无结果返回 `None`。

### 已删除的旧配置类（迁移说明）

`ChinaStockConfig`、`ChinaFuturesConfig`、`ChinaFuturesInstrumentTemplateConfig`、`ChinaFuturesFeeConfig`、`ChinaFuturesValidationConfig`、`ChinaOptionsConfig`、`ChinaOptionsFeeConfig` 已删除，从 `akquant` / `akquant.config` 访问时抛 `TypeError` 并给出迁移提示；`BacktestConfig.china_stock` / `china_futures` / `china_options` 与 `run_backtest` / `run_from_checkpoint` / `run_live` 的 `board_rules` 参数传入同样报 `TypeError`。`Strategy.board_rules`、`order_rules.CNStockBoardRules` 与 `order_rules.resolve_board_rules` 已直接删除，无兼容别名（访问抛 `AttributeError` / 导入抛 `ImportError`）。迁移对照：

| 旧 | 新 |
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
| `broker_profile={...}` | `BrokerProfile(name=..., ...)` |

详见 [Runtime Config 指南](../advanced/runtime_config.md) 第 15 节。

### 配置系统详解 (Configuration System)

AKQuant 提供了灵活的配置系统，允许用户通过多种方式设置回测参数。

#### 1. 配置层级 (Hierarchy)

配置对象采用树状结构组织，`BacktestConfig` 是顶层入口：

```text
BacktestConfig (回测场景)
├── StrategyConfig (策略与账户)
│   ├── initial_cash (初始资金)
│   ├── commission_policy / commission_rate (默认佣金)
│   ├── slippage (默认滑点)
│   └── RiskConfig (风控规则)
│       ├── safety_margin (安全垫)
│       └── max_position_pct (持仓限制)
└── InstrumentConfig (资产属性)
    ├── multiplier (合约乘数)
    └── commission_rate (资产专用佣金，覆盖 StrategyConfig)
```

期货与期权的规则表经 `MarketRulesConfig.rule_tables` 传入（`run_backtest(market_rules=...)` 或 `BacktestConfig.market_rules`）：

- `CNFuturesRules(...)`：`instrument_templates_by_symbol_prefix`（品种模板：乘数/保证金/tick/手数/费率，条目为 `FuturesInstrumentTemplate`）、`fee_by_symbol_prefix`（品种费率覆盖，条目为 `FuturesFeeRule`）、`validation_by_symbol_prefix`（品种撮合校验开关覆盖，条目为 `FuturesValidationRule`），以及全局 `enforce_tick_size` / `enforce_lot_size` / `use_china_futures_market`
- `CNOptionsRules(...)`：期权按张费率与 `fee_by_symbol_prefix`（条目为 `OptionsFeeRule`），见下文
- `CNStockRules()`：A 股分板块申报数量规则（主板/创业板 100 股起、步长 100；科创板 200 股起、步长 1；北交所 100 股起、步长 1）；`rule_tables` 缺省为空，不开启数量规则
- 自定义规则表：实现 `resolve_rule(symbol, timestamp)` 与/或 `resolve_trade_state(symbol, timestamp)`
- 交易时段不在规则表中配置，改用 `run_backtest(sessions=...)`，如 `sessions={"rb": "CN_FUTURES_NIGHT_23"}`；不受时段约束用 `sessions={"default": "ALWAYS_OPEN"}`
  - `sessions` 的值可以是模板名，也可以是自定义时段表（段序列 `(start, end, session[, anchor])`，如 `[("21:00", "02:30", "continuous"), ("09:00", "15:00", "continuous")]`）。规则：段外即闭市，不写 `closed`；未写第 4 项时 `start >= "18:00"` 的段锚定前一交易日（夜盘），可用 `"prev"` / `"day"` 显式指定；`end <= start` 表示跨午夜，只允许夜盘段；时刻须为严格两位的 `HH:MM`；同一锚定内及夜盘展开后与当日段之间不得重叠；键按代码前缀匹配（更长前缀优先，如 `shfe.au`），去空格、转小写后不得重复；自定义表未配 `trading_calendar` 时缺省日历为工作日。详见[第 7 章「AKQuant 中国期货配置速览」](../textbook/07_futures.md)
  - 期权未被 `sessions` 前缀匹配时，若其 `underlying_symbol` 是已登记的期货，跟随该期货的时段表；否则用 `CN_OPTION`

规则表与 `BrokerProfile` 采用“构造即校验”：

- `symbol_prefix` 为空会直接报错
- 模板数值范围非法（如 `multiplier <= 0`）会直接报错
- 同一列表内前缀重复会报错并标注冲突项索引
- `BrokerProfile` 的费率/最小佣金为负、`volume_limit_pct` 超出 `[0, 1]`、`lot_size <= 0`、`name` 为空会直接报错

#### 2. 参数优先级 (Priority)

`run_backtest` 函数的参数解析遵循以下优先级（由高到低）：

1.  **显式参数 (Explicit Arguments)**:
    *   直接传递给 `run_backtest` 的参数优先级最高。
    *   例如：`run_backtest(start_time="2022-01-01")` 会覆盖 `config.start_time`。
2.  **配置对象 (Config Objects)**:
    *   如果显式参数为 `None`，则从 `config` (`BacktestConfig`) 中读取。
    *   多策略字段可集中配置在 `config.strategy_config`（如 `strategy_id`、
        `strategies_by_slot`、`strategy_max_*`、`strategy_priority`、
        `strategy_risk_budget`、`portfolio_risk_budget`）。
3.  **默认值 (Defaults)**:
    *   如果上述两者都未提供，则使用系统默认值。

期货规则表（`CNFuturesRules`）推荐使用以下优先级口径：

| 配置项 | 高优先级 | 中优先级 | 默认值 |
|---|---|---|---|
| 合约参数（乘数/保证金/tick/手数） | `InstrumentConfig` 显式字段 | `instrument_templates_by_symbol_prefix` | `run_backtest` 默认参数 |
| 品种费率 | `fee_by_symbol_prefix` | 模板 `commission_rate` | `StrategyConfig.commission_policy` 或 `StrategyConfig.commission_rate` |
| 品种校验开关 | `validation_by_symbol_prefix` | 模板 `enforce_tick_size / enforce_lot_size` | 全局 `CNFuturesRules.enforce_*`，并受 `MarketRulesConfig.enforce_*` 总开关约束（总开关关闭时不能单独打开） |
| 交易时段 | `run_backtest(sessions=...)` 按品种前缀指定 | 资产类型默认时段表 | `CN_STOCK` / `CN_FUTURES_DAY` / `CN_OPTION` / `ALWAYS_OPEN` |
| 市场路由 | `CNFuturesRules.use_china_futures_market=False` 或混合资产回落 | `CNFuturesRules.use_china_futures_market=True` 且纯期货 | `use_simple_market` |

运行级市场规则 `MarketRulesConfig`（`run_backtest(market_rules=...)` / `BacktestConfig.market_rules`）。配置随存档保存，`run_from_checkpoint` 续跑自动沿用；续跑时显式传入的 `market_rules` / `config.market_rules` 优先：

| 配置项 | 字段 | 默认值 | 说明 |
|---|---|---|---|
| 委托价 tick 对齐校验 | `MarketRulesConfig.enforce_tick_size` | `True` | 总开关；关掉后股票/基金的非对齐委托价不再被撮合拒单，也约束 `CNFuturesRules.enforce_tick_size` 与品种级开关 |
| 数量规则校验 | `MarketRulesConfig.enforce_lot_size` | `True` | 总开关；约束手数、最低量、步长校验 |
| 涨跌停撮合拦截 | `MarketRulesConfig.enforce_price_limit` | `True` | 开启后按行情里的涨跌停价拦截撮合，见下文 |
| 涨跌停口径 | `MarketRulesConfig.price_limit_mode` | `"strict"` | `"strict"` 触板即拦（RQAlpha 口径）；`"one_word"` 只在整根 bar 贴板时才拦 |
| 涨跌停价列名 | `MarketRulesConfig.limit_up_key` / `limit_down_key` | `"limit_up"` / `"limit_down"` | 行情 DataFrame 里自定义数值列的列名，随 bar 进入 `Bar.extra` |
| 涨跌停比例缺失 | `MarketRulesConfig.price_limit_missing` | `"warn"` | CN 品种既无涨跌停列也推不出比例时：`"allow"` 静默放行，`"warn"` 告警并放行，`"error"` 抛 `ValueError` |
| 含滑点成交价的边界 | `MarketRulesConfig.slippage_price_bounds` | `"limit_only"` | `"limit_only"` 只受涨跌停板约束，窄幅 bar 上滑点可以把成交价推出当根最高、最低价（视为冲击成本）；`"bar_hl"` 把成交价钳在当根 `[最低价, 最高价]` 内，一字 bar 上滑点为零。只作用于股票、基金与期货的 bar 撮合 |
| 交易日状态 | `MarketRulesConfig.state_provider` / `state_provider_strict` | `None` / `False` | `fn(symbol, timestamp) -> TradeState \| None`；返回 `None` 且严格模式时视为不可交易 |
| 规则表 | `MarketRulesConfig.rule_tables` | `()` | 可选 `CNStockRules()` / `CNFuturesRules(...)` / `CNOptionsRules(...)` 或自定义表 |
| 涨跌停规则表 | `MarketRulesConfig.price_limit_table` | `CNStockPriceLimitTable()` | 按板块与生效日期查涨跌幅比例，可替换 |

```python
from akquant import BacktestConfig, MarketRulesConfig, StrategyConfig

config = BacktestConfig(
    strategy_config=StrategyConfig(initial_cash=100000.0),
    market_rules=MarketRulesConfig(
        enforce_tick_size=False,       # 关闭 tick 校验
        enforce_price_limit=True,      # 涨跌停拦截（缺省开启）
        price_limit_mode="strict",
        price_limit_missing="warn",
    ),
)
```

`enforce_tick_size` 缺省开启，非对齐委托价（如 `tick_size=0.01` 却传 `2.8314`）在回测撮合与实盘报单前都会被**拒单**而非静默取整——目的是让回测与实盘口径一致。需要自动对齐请用 `Strategy.round_to_tick()`，详见 [tick size 对齐指南](../advanced/tick_size_alignment.md)。关闭粒度：运行级 `MarketRulesConfig.enforce_*` 是总开关与上限，全局关闭时品种级开关不能单独打开；期货前缀 `FuturesValidationRule`（`CNFuturesRules.validation_by_symbol_prefix`）与 `CNFuturesRules.enforce_*` 表级默认折入品种解析；`InstrumentConfig.enforce_tick_size` / `enforce_lot_size` / `enforce_price_limit` 解析后随 `Instrument` 下发到撮合层按品种生效（回测、续跑与实盘 paper 一致），全局开启时显式关闭该品种即不校验对应项。显式 `enforce_price_limit=False` 同时抑制涨跌停推导、缺列处理与撮合层拦截。

`enforce_price_limit` 缺省开启。开启后，行情 DataFrame 里的 `limit_up` / `limit_down` 数值列（列名可配置）作为每根 bar 的涨跌停价；缺列时回测按前收盘价与涨跌停比例推导（见 [Runtime Config 指南](../advanced/runtime_config.md)），各来源都推不出比例时按 `price_limit_missing` 处理：

* 买单成交价达到涨停价、卖单达到跌停价时，本根 bar 不成交；成交价先被钳制到 `[跌停价, 涨停价]`，滑点不会产生板外成交价。
* 命中时不拒单、不成交：`Day` 单继续挂着等后续 bar，`IOC` / `FOK` 当根撤销。
* 该方向的涨跌停价缺失、为 `NaN` 或非正数时放行；不模拟排队位置，也不区分"封单量"。
* `price_limit_mode="strict"`（缺省）只要成交价触板就拦，与 RQAlpha 的 `price_limit` 口径一致；`"one_word"` 只在整根 bar 贴板（买单：最低价仍在涨停；卖单：最高价仍在跌停）时才拦，盘中打开过板即放行。
* 只作用于 bar 撮合：tick 事件、以及 `simulate_ticks` 生成的模拟 tick 不带涨跌停信息，不拦截。
* 作用于股票、基金与期货标的：期权等其他资产类型即使行情里带同名列也不拦截。期货缺省不带涨跌停列，需要拦截时在行情里提供 `limit_up` / `limit_down` 列（或 `Bar.extra` 中同名键）。
* 涨跌停价按每根 bar 读取，退市整理期、ST 等不同幅度的涨跌停板由行情数据本身给出即可：

```python
# 行情里带上每根 bar 的涨跌停价（数值列会随 extra 通道进入引擎）
df["limit_up"] = close * 1.10
df["limit_down"] = close * 0.90
```

口径说明：

*   同级规则冲突时，以显式规则覆盖模板规则。
*   撮合校验路径按更具体前缀优先（更长匹配优先）。

中国期权费率通过规则表 `CNOptionsRules(...)` 配置（`market_rules=MarketRulesConfig(rule_tables=(CNOptionsRules(...),))` 或 `BacktestConfig.market_rules`）。缺省值取沪深 ETF 期权现行口径，单位均为元/张：

| 字段 | 缺省值 | 说明 |
|---|---|---|
| `commission_per_contract` | `5.0` | 券商佣金，双向收取，卖出开仓照收（原 `fee_per_contract`，已改名） |
| `exchange_fee_per_contract` | `1.3` | 交易所交易经手费，双向收取 |
| `clearing_fee_per_contract` | `0.3` | 中国结算交易结算费，双向收取 |
| `exercise_fee_per_contract` | `0.6` | 行权结算费，到期时只向实值被行权的多头收取 |
| `sell_open_exempt` | `True` | 卖出开仓（含备兑开仓）免收经手费与结算费；交易所恢复收费时设为 `False` |
| `fee_by_symbol_prefix` | `()` | `OptionsFeeRule` 元组，按品种前缀覆盖上面五项（字段同名同缺省，`commission_per_contract` 必填） |
| `use_china_market` | `True` | 是否使用 ChinaMarket；只有显式设为 `False` 才走 SimpleMarket（此时期权按成交额百分比计费，行权结算费为 0） |

```python
from akquant import CNOptionsRules, MarketRulesConfig, OptionsFeeRule

market_rules = MarketRulesConfig(
    rule_tables=(
        CNOptionsRules(
            commission_per_contract=5.0,
            fee_by_symbol_prefix=(
                OptionsFeeRule(symbol_prefix="1000", commission_per_contract=3.0),
            ),
        ),
    )
)
```

以上缺省值只适用于沪深 ETF 期权；商品期货期权 / 股指期权（如 RB、MO、IO 等）费率与减免规则不同，请用 `fee_by_symbol_prefix` 显式设置费率与 `sell_open_exempt`。

只要回测里有期权合约，**默认就使用 ChinaMarket**（不再需要额外配置）。副作用：同一回测里的 ETF 等基金改按 ChinaMarket 的 FUND 费率计费；同一回测里的期货沿用用户设置的百分比佣金率，非百分比佣金策略无法应用到 ChinaMarket 期货（回退为期货缺省费率并打一条 warning）。

卖单按"成交前持仓"拆成两段计费：先平掉多头的部分照收全部费用，超出多头的部分视为卖出开仓，`sell_open_exempt=True` 时只收佣金。`position_effect="auto"` 下，一笔穿越零持仓的卖单会被拆成一笔平仓单和一笔开仓单。行权结算费计入到期事件 `ExpiryEvent.fee` 并从到期现金流中扣除（`cash_flow` 为毛额，账户实收 `cash_flow - fee`），**计入** `trade_metrics.total_commission`。

到期平仓会作为一笔合成成交记入 `trades_df`（`order_tag="__expiry__"`、`order_id="expiry:<symbol>:<trading_date>"`），成交价期权取每单位内在价值、期货/股票取结算价，手续费为行权结算费；胜率等交易统计随之包含到期平仓，但该行的 `mae`/`mfe` 恒为 `0`（未回放持仓期内的价格历史）。合成成交**不会**出现在 `orders_df` / `executions` 中——它不是一笔订单。保证金账户期货到期时，`ExpiryEvent.cash_flow` 为平仓盈亏（与实际入账一致）；现金账户、股票、期权仍按到期现金流毛额计（`cash_flow - fee` 入账）。

中国期权扩展推荐使用以下优先级口径：

| 配置项 | 高优先级 | 中优先级 | 默认值 |
|---|---|---|---|
| 期权费率（按张） | `fee_by_symbol_prefix` | `CNOptionsRules` 全局字段 | 上表缺省值 |
| 市场路由 | `use_china_market=False` 时 SimpleMarket | — | 有期权合约即 ChinaMarket |

品种预设：`InstrumentConfig.asset_type` 除四个基础类型外，还可以写品种预设名；构造期只记录 `InstrumentConfig.product_preset`，预设与框架默认值在解析期展开，显式传入的字段一律优先。

| 字段 | `ETF_OPTION` | `CONVERTIBLE_BOND` |
|---|---|---|
| 底层 asset_type | OPTION | FUND |
| multiplier | 10000 | 1（价格按每张计） |
| tick_size | 0.0001 | 0.001 |
| lot_size | 1 | 10 |
| sellable_after_days | 0 | 0 |
| option_margin_model | CHINA_SINGLE_LEG | — |
| 费用 | 上述全局期权规则 | 全局 FUND 规则；可用 `InstrumentConfig.commission_rate` 等字段按品种覆盖 |

基金子类预设（均展开为 `FUND`，`tick_size=0.001`、`lot_size=100`，可转债 `lot_size=10`）：

| 预设 | 适用品种 | `sellable_after_days` |
|---|---|---|
| `STOCK_ETF` | 股票型 ETF / LOF | 1 |
| `BOND_ETF` / `GOLD_ETF` / `CROSS_BORDER_ETF` / `MONEY_ETF` | 债券 / 黄金 / 跨境 / 货币 ETF | 0 |
| `CONVERTIBLE_BOND` | 沪深可转债 | 0 |

通用 `FUND` 默认按股票型 ETF 处理（CN 市场 T+1）；债券、黄金、跨境、货币 ETF 请使用对应预设或显式 `sellable_after_days=0`。

```python
from akquant import InstrumentConfig

option = InstrumentConfig(
    symbol="10007000.SH",
    asset_type="ETF_OPTION",
    option_type="CALL",
    strike_price=3.0,
    expiry_date=20260325,
    underlying_symbol="510050.SH",
)
cb = InstrumentConfig(symbol="113050.SH", asset_type="CONVERTIBLE_BOND")
```

`multiplier`、`margin_ratio`、`tick_size` 等字段缺省为 `UNSET`，只记录显式传入的值；预设与按资产类型的缺省值在解析期展开（见 `resolved_config["instrument_rules"]`）。

期货 vs 期权配置能力对照：

| 能力维度 | 中国期货（`CNFuturesRules`） | 中国期权（`CNOptionsRules`） |
|---|---|---|
| 路由开关 | `use_china_futures_market` | `use_china_market` |
| 全局费率 | `StrategyConfig.commission_policy` / `StrategyConfig.commission_rate` 或模板费率 | `commission_per_contract` 等四项按张费用 |
| 前缀费率覆盖 | `fee_by_symbol_prefix` | `fee_by_symbol_prefix` |
| 合约参数模板 | 支持（乘数/保证金/tick/手数） | 不支持 |
| 撮合校验开关 | 支持（tick/手数，含前缀覆盖） | 不支持 |
| 交易时段 | `run_backtest(sessions=...)` 按前缀指定 | `run_backtest(sessions=...)` 按前缀指定；未匹配时跟随已登记的期货标的，否则 `CN_OPTION` |
| 前缀匹配策略 | 更长前缀优先 | 更长前缀优先 |

股票配置推荐使用以下优先级口径：

| 配置项 | 高优先级 | 中优先级 | 默认值 |
|---|---|---|---|
| 股票费率（佣金/印花税/过户费/最低佣金） | `InstrumentConfig` 单标的费率字段 | `StrategyConfig` 全局费率字段（含 `commission_policy` / `commission_rate`） | `run_backtest` 内置默认值 |
| 交易单位（`lot_size`） | `InstrumentConfig.lot_size`（显式设置） | `run_backtest(lot_size=...)` 全局设置 | `1` |
| 市场制度（T+1） | `InstrumentConfig.sellable_after_days`（单品种） | `run_backtest(default_sellable_after_days=...)` 显式参数 | 市场/资产类别默认：CN 市场（显式 `market="CN"`、`.SH`/`.SZ`/`.BJ` 后缀，或中国时区兜底） STOCK/FUND 为 T+1，其余 T+0 |
| 市场模型 | `use_china_market()` | `use_simple_market()` | 股票/基金/期货/期权默认 ChinaMarket；Crypto/Forex 走 SimpleMarket |

股票侧说明：

*   当前股票没有按代码前缀的模板层（不像期货的 `CNFuturesRules` 前缀模板）。
*   生产场景建议优先用 `InstrumentConfig` 精确配置重点股票，再用 `StrategyConfig` 作为全局兜底。

#### 3. 风控配置合并 (Risk Config Merging)

`risk_config` 参数的处理逻辑比较特殊，旨在支持“基准配置 + 快速覆盖”的模式：

*   **基准**: 首先加载 `config.strategy_config.risk`（如果存在）。
*   **覆盖**: 如果提供了 `risk_config` 参数（字典或对象），它将覆盖基准配置中的同名字段。
    *   这允许你在不修改 Config 对象的情况下，通过 `run_backtest(..., risk_config={"max_position_pct": 0.5})` 快速调整风控参数进行测试。

#### 4. 策略运行时配置注入 (Strategy Runtime Config Injection)

`run_backtest` 与 `run_from_checkpoint` 支持 `strategy_runtime_config` 参数：

*   支持 `StrategyRuntimeConfig` 对象或 `dict`。
*   用于在不修改策略类代码的前提下注入运行时行为开关。
*   示例：`run_backtest(..., strategy_runtime_config={"error_mode": "continue"})`。
*   校验行为：未知字段或非法值会快速失败，并给出字段级错误信息。
*   冲突处理：`runtime_config_override=True` 时应用外部配置；`False` 时保留策略侧配置。
*   上述冲突规则在 `run_backtest` 与 `run_from_checkpoint` 中保持一致。
*   对同一策略实例、同一冲突内容，告警日志会自动去重。
*   优先级规则：显式传入的 `strategy_runtime_config` 参数高于转发配置映射中的同名配置。
*   故障速查入口：参考 [Runtime Config 指南](../advanced/runtime_config.md)。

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

#### 5. 最佳实践 (Best Practices)

*   **简单脚本**: 直接使用 `run_backtest` 的扁平参数（如 `initial_cash`, `start_time`）。
*   **生产/复杂策略**: 构建完整的 `BacktestConfig` 对象，以便于版本管理和复用。
*   **页面化参数输入**: 在策略类中内联声明参数字段（`IntParam` 等，例如 `fast_period = IntParam(10, ge=2, le=200)`，运行时通过 `self.params.fast_period` 访问），并使用 `get_strategy_param_schema` / `validate_strategy_params` 完成前后端参数联动与校验。
*   **参数调优**: 使用 `run_grid_search` 时，通常通过修改 Config 对象或传入 override 参数来实现。

### 日志配置 API (Logging)

AKQuant 作为库使用时默认保持静默；未显式配置前，`akquant` 根 logger 仅挂载 `NullHandler`。

#### `akquant.LogConfig`

高级日志配置对象，供 `configure_logging(...)` 使用。

核心字段：

*   `level`: 全局回退等级。
*   `console`: 是否启用控制台 handler。
*   `console_level` / `file_level`: handler 级别覆盖。
*   `console_format` / `file_format`: 文本 formatter 覆盖。
*   `console_show_context` / `file_show_context`: 文本模式下是否附带结构化上下文。
*   `console_json` / `file_json`: 是否对对应 handler 启用 JSON line 输出。
*   `filename`: 文件日志路径。
*   `file_mode`: 文件模式，默认 `a`。
*   `file_max_bytes` / `file_backup_count`: 启用按大小轮转时的阈值与保留份数。
*   `profile`: 预设 profile，支持 `research`、`optimize`、`live`。
*   `reset_handlers`: 是否重置 AKQuant 自己管理的 handler。
*   `propagate`: 是否向上游 logger 传播。
*   `mask_sensitive`: 是否对敏感字段脱敏（默认 `True`）。密钥类（`password`/`token`/`api_key` 等）全掩码、账户类（`user_id`/`account` 等）保留尾 4 位；在 handler 层兜底，任何调用点忘记脱敏也不会泄漏。
*   `order_audit_file`: 实盘订单审计的独立 JSON 文件路径。设置后，`broker_live` 下每一笔订单的提交/回报/成交/撤单/拒单会额外以 JSON line 写入该文件（`akquant.audit.order` 命名空间），用于事后对账与复盘。
*   `order_audit_level`: 审计文件级别，默认 `INFO`。
*   `order_audit_max_bytes` / `order_audit_backup_count`: 审计文件按大小轮转的阈值与保留份数（默认保留 5 份）。
*   `language`: **控制台**审计消息语言，`"en"`（默认）/`"zh"`。仅影响控制台的订单审计行渲染；文件与 JSON 恒为英文 canonical，结构化字段（`event`/`side`/`price` 等）任何语言下不变，因此 grep/告警/对账不会因语言分裂。

#### `akquant.configure_logging`

```python
def configure_logging(config: LogConfig) -> logging.Logger
```

使用结构化配置初始化或重配 `akquant` 日志系统。

推荐示例：

```python
import akquant

akquant.configure_logging(
    akquant.LogConfig(
        profile="live",
        level="INFO",
        console=True,
        console_json=False,
        filename="logs/live.log",
        file_level="DEBUG",
        file_json=True,
        file_max_bytes=10_000_000,
        file_backup_count=5,
    )
)
```

行为说明：

*   `profile` 只填充未显式指定的字段，显式参数优先级更高。
*   `profile="optimize"` 默认文本格式会带 `processName`，便于区分 worker。
*   `profile="live"` 适合打开结构化上下文或 JSON 输出。
*   Rust 侧运行路径中的 `akquant.*` warning 也会桥接进入 Python `logging`，并尽量恢复为统一的结构化字段。
*   例如执行链路中的保证金不足拒单、收盘过期、取消未知订单、同一切片 `same-cycle` 延后等 warning，会携带 `phase="execution"`，并在可用时附带 `symbol`、`order_id`、`strategy_id`、`slot`、`event_time_iso`。

#### `akquant.register_logger`

```python
def register_logger(
    filename: Optional[str] = None,
    console: bool = True,
    level: str = "INFO",
) -> None
```

兼容快捷接口，适合快速打开日志，不暴露高级字段。内部会转成 `configure_logging(LogConfig(...))`。

#### `akquant.get_logger`

```python
def get_logger(name: Optional[str] = None) -> logging.Logger
```

获取 `akquant` 命名空间下的 logger：

*   `get_logger()` -> `akquant`
*   `get_logger("strategy")` -> `akquant.strategy`
*   `get_logger("gateway.live")` -> `akquant.gateway.live`

#### `akquant.set_log_level`

```python
def set_log_level(level: Union[str, int]) -> None
```

修改当前 `akquant` 根 logger 的 level。

#### 使用边界

*   `self.log(...)` 面向人类阅读的策略调试日志。
*   `run_backtest(..., on_event=...)` 面向机器消费的统一事件流，更适合实时 UI、告警、审计落盘。
*   在 `on_order` / `on_trade` / `on_reject` 中使用 `self.log(...)` 时，日志会自动携带 `order_id` / `client_order_id` 等结构化字段。
*   Rust 执行层与数据层产生的 warning 不需要用户手动接管；只要已经配置了 `akquant` logger handler，它们就会进入同一套文本或 JSON 输出链路。

## 2. 策略开发 (Strategy)

### `akquant.Strategy`

策略基类。用户应继承此类并重写回调方法。

**回调方法:**

*   `on_start()`: 策略启动时触发。用于订阅 (`subscribe`) 和注册指标。
*   `on_bar(bar: Bar)`: K 线闭合时触发。
*   `on_tick(tick: Tick)`: Tick 到达时触发。
*   `on_forming_bar(bar: Bar)`: 实盘会话中未收盘 K 线每次更新时触发（服务端 K 线约每秒一帧）。只用于实时显示：`self.current_bar` 仍是最近一根已收盘 bar，开启了 `intrabar` 的基础周期指标（`aq.Indicator` 里省略时默认开启，`aq.Strategy` 里要写 `intrabar=True`）`self.I(...)[0]` 是这根未收盘 bar 的临时值（其余指标仍是上一根已收盘值）；不能下单（抛 `RuntimeError`）；里面画的图形是临时的，收盘时自动回滚，由 `on_bar` 画确认图形，多标的会话里回滚按标的隔离。回测、`replay` 与历史回放不触发。见[自定义指标指南](../guide/custom_indicator.md#实时值未闭合窗口上的-intrabar)。
*   `on_order(order: Order)`: 订单状态更新时触发（如成交、取消、拒绝）。
*   `on_trade(trade: Trade)`: 订单成交时触发。
*   `on_reject(order: Order)`: 订单首次进入 `Rejected` 时触发一次。实盘（`broker_live`）下，柜台明确回绝的报单也经此回调回吐，`buy()`/`sell()`/
    `order_target_*` **不抛异常**；若因超时/断连导致订单状态不可知，则改走
    `on_error(error, "order_submit", request)`，不会伪造拒单。
*   `on_expiry(event: Dict[str, Any])`: 到期结算回调。仅当引擎实际执行 `expiry_date` 驱动的到期结算/移除后触发；回调时账户状态已更新。示例见：`examples/49_on_expiry_demo.py`。
*   `on_before_trading(trading_date, timestamp)`: 交易日最早的连续竞价开始后 1ns 触发，每个交易日至多一次（回测只为有行情的交易日触发，实盘按交易日历逐日触发；A 股 09:30:00 之后；有夜盘的期货交易日从前一交易日夜盘开始，周一交易日在周五 21:00 触发；交易日没有连续竞价段时不触发）。该回调按“前一交易日/前一时点信息可见”的语义工作。
*   `on_pre_open(event: Dict[str, Any])`: 交易日首个时段开始前 1ns 触发，每个交易日一次（A 股 09:15 前，即 09:14:59.999…；有夜盘的期货为前一交易日 20:55 夜盘集合竞价前），不早于上一交易日的日终结算；回测与实盘一致。同一交易日它一定先于 `on_before_trading`。适合“盘前决策，本次 open 成交”；默认下单语义等价于 `NextOpen()`，这类单参加开盘集合竞价统一撮合（撮合在连续竞价开始时进行，成交价为竞价价，成交时间记在首个连续竞价事件上）。`event["expected_open_at"]` 是本次触发时刻，不是开盘时刻。示例见：`examples/52_pre_open_demo.py`。
*   `on_cross_section(trading_date, timestamp)`: 横截面同周期调仓钩子。在框架看到当日首个“跨标的完整 bar 切片”后触发，每个交易日最多一次；与 `on_before_trading` 不同，它可以看到当日历史和当前账户快照，适合收盘价同周期调仓。调仓频率（日/周/月）在回调内用日历判断。
*   `on_bars(batch: BarBatch)`: 批量回调（实验性）。同一时间片的 bar 到齐后触发一次，`batch` 是这一片的全部 bar（`batch.bars` 按标的升序，`batch["600000"]` 按标的取，`batch.missing` 是此前出现过、本片没有 bar 的标的，`batch.flush_reason` 是派发原因）。回测在时间片结束、下一片开始之前触发，其中下的单与在本片最后一根 `on_bar` 里下单同一口径；实盘在此前见过的标的全部到齐时触发，否则等到时间片时刻 + `bars_deadline_seconds`（策略类属性，默认 5 秒）。与 `on_bar` 同时重写时先逐根 `on_bar` 再 `on_bars`；只含基础周期的 bar。完整说明见[策略指南](../guide/strategy.md#on-bars)。
*   `on_after_trading(trading_date, timestamp)`: 日终结算完成后触发，每个交易日一次。此时 T+1 已解冻、当日 Day 单已过期，其中下的单属于下一交易日。回测在收盘时刻；实盘在收盘 + `day_close_delay`（见 [run_live 实盘时区与交易时段](#live-timezone-sessions)）。回测数据在盘中结束、当日未结算时不触发，停止时也不补发。
*   `on_portfolio_update(snapshot)`: 账户快照变化时触发。
*   `on_error(error, source, payload=None)`: 用户回调抛异常时触发。是否在触发 `on_error`
    后继续向上抛出，取决于 `error_mode`/`re_raise_on_error`（默认继续抛出）——这条规则适用于
    `on_bar`/`on_tick` 等经框架调度路径产生的普通回调异常，回测与实盘（`broker_live`）下行为一致。
    但 `broker_live` 下由**柜台通信失败**触发的 `on_error`——包括下单状态未知（`source="order_submit"`）、
    本地止损单重试失败（`"stop_trigger"`）、撤单失败（`"order_cancel"`/`"order_cancel_all"`），
    以及**同步派发的 `on_order`/`on_reject`/`on_trade` 回调自身抛出的异常**（source 为 `"on_order"`/
    `"on_reject"`/`"on_trade"`）——一律只调用 `on_error` 后吞掉，**不受 `re_raise_on_error` 控制，
    也不会继续向上抛出**（实现分别位于 `python/akquant/gateway/order_submitter.py::_dispatch_reject_order`、
    `python/akquant/gateway/broker_execution.py::_notify_error`/`_notify_stop_error`/`_handle_cancel_failure`、
    `python/akquant/live/_runner.py::_safe_strategy_callback`）。
*   `on_timer(payload: str)`: 定时器触发。
*   `on_stop()`: 策略停止时触发。
*   `on_train_signal(context)`: 滚动训练信号触发 (ML 模式)。

`on_pre_open` 推荐写法：

```python
def on_pre_open(self, event: Dict[str, Any]) -> None:
    signal = self.compute_pre_open_signal()
    if signal > 0:
        self.buy("000001", quantity=100)
```

说明：若这里不显式传 `fill_mode`，框架会默认按 `NextOpen()`（当日 open）语义处理订单。

**属性与快捷访问:**

*   `self.symbol`: 当前正在处理的标的代码。
*   `self.close`, `self.open`, `self.high`, `self.low`, `self.volume`: 当前 Bar/Tick 的价格和成交量。
*   `self.position`: 当前标的持仓辅助对象 (`Position`)，包含 `size` 和 `available` 属性。
*   `self.now`: 当前回测时间 (`pd.Timestamp`)。
*   `self.runtime_config`: 运行时行为配置对象 (`StrategyRuntimeConfig`)。
*   `self.trading_day -> Optional[datetime.date]`: 当前时刻所属交易日。盘中属本交易日，夜盘属下一交易日（周五 21:30 属下周一）；收盘后至下一交易日开盘前属下一交易日；实盘收盘宽限期内到达的行情仍归当日；尚无上下文（如 `on_start` 中）时为 `None`。
*   `self.session_of(symbol=None) -> TradingSession`: 品种此刻的交易时段，与撮合同口径；不传 `symbol` 即当前事件的时段 `ctx.session`。只能在运行期间调用。
*   `self.is_market_open(symbol=None, include_auction=False) -> bool`: 品种此刻是否处于连续竞价；`include_auction=True` 时 `OpeningAuction` / `AuctionHold` / `ClosingAuction` 也算开市。
*   `self.portfolio_update_eps`: 账户快照更新阈值，低于该变化量不触发 `on_portfolio_update`（默认 `0.0`）。
*   `self.error_mode`: 错误处理模式，`"raise"` 或 `"continue"`（默认 `"raise"`）。
*   `self.re_raise_on_error`: 用户回调异常后是否继续抛出（默认 `True`）；仅对经框架调度的普通
    回调异常生效（见上文 `on_error` 的范围说明）。`broker_live` 下由柜台通信失败触发的
    `on_error`（`order_submit`/`stop_trigger`/`order_cancel`/`order_cancel_all` 等）不受此项
    控制，恒不重抛。
*   `self.ctx`: 策略上下文 (`StrategyContext`)，提供底层 API 访问。与交易时段、订单终态相关的只读字段：
    *   `ctx.session`: 当前事件的交易时段（`TradingSession`，7 个值：`Closed`、`OpeningAuction`、`AuctionHold`、`Continuous`、`Break`、`ClosingAuction`、`PostClose`）。
    *   `ctx.trading_day`: 当前时刻所属交易日（同 `self.trading_day`）。
    *   `ctx.recent_rejected_orders`: 本步被拒的订单（框架据此补发 `on_reject`）。
    *   `ctx.recent_expired_orders`: 最近一次日终结算置为 `Expired` 的 Day 单。
    *   `ctx.recent_finalized_orders`: 本步未成交就离开在途账本的订单（撤单、过期、拒单）的终态快照。

**交易方法:**

*   `buy(symbol=None, quantity=None, price=None, trigger_price=None, ...)`: 买入（开多/平空）。
    *   如果不指定 `price`，则为市价单。
    *   如果指定 `price`，则为限价单。
    *   如果指定 `trigger_price`，则为止损/止盈单 (Stop Market)。
    *   不传 `symbol` 时取当前 bar/tick 的标的；在无行情上下文的回调（如 `on_start`）中必须显式传入。
    *   不传 `quantity` 时按 `self.sizer` 计算下单量（默认 `FixedSize(100)`，可用 `set_sizer()` 替换），算出的数量按标的最小交易单位（`lot_size`）向下取整，不足一手则不下单；`lot_size` 为 1 时不取整（小数数量照常下单）。显式给的 `quantity` 不取整。
    *   内置 sizer（`from akquant import FixedSize, PercentSizer, AllInSizer`）：
        *   `FixedSize(size)`：每次固定数量。
        *   `PercentSizer(percents)`：用可用资金的 `percents`% 作为这笔开仓占用的资金，数量 = 资金 × `percents`% ÷ 每单位占用资金。
        *   `AllInSizer()`：用全部可用资金，即 `PercentSizer(100)`。
        *   每单位占用资金：期货为价格 × 合约乘数 × 保证金率（与引擎提交时校验资金所用的保证金相同）；期权为价格 × 合约乘数，即全额权利金（期权卖方的保证金按模型计算，内置 sizer 不处理，同样按全额权利金算）；股票、基金（含 ETF、可转债）为价格，股票融资账户也按全额，不随初始保证金率放大。手续费与安全垫不计入，`AllInSizer` 算出的数量因此超出时由引擎按可用资金缩量（期权买方同样如此：引擎按权利金加手续费校验，缩到买得起的张数）。
        *   可用资金：期货为 `get_account()["available_cash"]`（权益 − 占用保证金 − 冻结资金）；其余品种为 `ctx.cash`。多策略槽位共用一个账户。`broker_live` 下一律为柜台现金 `get_cash()`（柜台不一定回报可用资金）；每单位占用资金同样按 `run_live(instruments=...)` 登记的合约算。
        *   自定义 sizer：继承 `Sizer` 实现 `get_size(price, cash, context, symbol)`，`price` 是参考价（限价单为限价，市价单为最新价），`cash` 按上一条取值。若 `get_size` 再显式声明一个 `unit_cost=None` 参数，下单入口会按关键字传入每单位占用资金（股票上就是价格）；只写 `**kwargs` 的不传。自定义 sizer 若已有一个同名但含义不同的 `unit_cost` 参数，会被这个值覆盖，请改名。
*   `sell(symbol=None, quantity=None, price=None, trigger_price=None, ...)`: 卖出（平多/开空）。参数同上，但**不传 `quantity` 时不走 sizer，而是全平当前持仓**：回测取总持仓，`broker_live` 取可用持仓（A 股 T+1 下当日买入部分不可卖，按总量报单会被柜台整单拒绝）。
*   解析后下单量 `<= 0` 时不报单，返回空回执（`len(receipt) == 0`、`receipt.primary == ""`）。
*   `receipt.failure`（只读，`None` / `"rejected"` / `"unknown"`）：区分空回执的三种成因。
    *   `None`：无需交易（如解析后下单量 `<= 0`），不代表任何失败。
    *   `"rejected"`：柜台明确拒单，订单**确定不存在**，重试是安全的。
    *   `"unknown"`：提交遇到超时/断连等异常，订单状态**不可知**（报文可能已到柜台）——
        消费方**不得**假设订单不存在而重发，否则若报文其实已被柜台接受，重发就是一笔
        真实的重复委托；应改为等待下一轮 `sync_open_orders` 对账浮出真实状态。
*   `submit_order(..., order_type="StopTrail", trail_offset=..., trail_reference_price=None)`: 提交跟踪止损单。`trail_offset` 必须大于 0。
*   `submit_order(..., order_type="StopTrailLimit", price=..., trail_offset=..., trail_reference_price=None)`: 提交跟踪止损限价单。`price` 与 `trail_offset` 必填。
*   `submit_order(..., broker_options={...})`: 可选 broker 扩展参数透传（回测阶段仅记录在订单对象 `order.broker_options` 上，便于联调与审计）。
*   `place_trailing_stop(symbol, quantity, trail_offset, side="Sell", trail_reference_price=None, ...) -> str`: 跟踪止损助手，触发后按市价执行。
*   `place_trailing_stop_limit(symbol, quantity, price, trail_offset, side="Sell", trail_reference_price=None, ...) -> str`: 跟踪止损限价助手，触发后按限价执行。
*   `rebalance_weights(target_weights, price_map=None, liquidate_unmentioned=False, allow_leverage=False, rebalance_tolerance=0.0, ...)`: 按多标的目标权重调仓。
    *   `target_weights` 形如 `{symbol: weight}`，默认要求权重和不超过 `1.0`。
    *   `liquidate_unmentioned=True` 时，会将未出现在目标字典中的现有持仓目标设为 `0`。
    *   执行顺序为先卖后买，减少现金约束导致的调仓失败。
    *   目标价值按名义市值（数量 × 价格 × 合约乘数）换算，`order_target_value`、`order_target_percent` 相同。
    *   买入方向资金不足时自动缩量（回测与 paper）：数量是按参考价由权重换算的，扣掉安全垫、佣金或成交价高于参考价后买不起时，缩到买得起的最大整手数，而不是整单被拒。`order_target_value`、`order_target_percent` 相同；传 `allow_quantity_auto_resize=False` 恢复整单校验。按数量调仓的 `order_target`、`rebalance_positions` 不缩量，可传 `allow_quantity_auto_resize=True` 打开。
    *   `rebalance_tolerance` 按组合市值比例跳过小偏差，降低无效换手。
*   `cancel_order(order_id: str | OrderReceipt | Order)`: 撤销指定订单。可传订单号、下单返回的 `OrderReceipt`（取首腿）或订单对象（取其 `id`）；其他类型抛 `TypeError`。
*   `cancel_group(group_id: str | OrderReceipt)`: 按 `group_id` 撤销一个逻辑委托拆出的全部腿。传订单对象会抛 `TypeError`，撤单笔订单请用 `cancel_order`。
*   `cancel_all_orders(symbol)`: 取消指定标的的所有挂单。如果不指定 `symbol`，则取消所有挂单。
*   `place_oco(first_order_id, second_order_id, group_id=None) -> str`: 创建 OCO 订单组。组内任一订单成交后，另一订单会被自动撤单。组内只会成交一张，所以提交时的可用持仓校验、投影持仓（`order_target*`、`close_position` 据此算差额）、买入力、冻结资金等在途量统计里，同一组同品种同方向的两张单按一组算一次，取剩余量较大的那张；可平持仓只计平仓单，组内两张都是平仓单时同样只算一次。回测登记后，两张单的 `graph_id` 写为 `oco:<组号>`（此前为空），多策略槽位下写为 `oco:<槽位>:<组号>`，不同槽位用同一个组号（含默认的 `oco-1`）也是不同的组；单子本身已有 `graph_id` 时不改写，这样的组在统计里各算一次。同一个回调里先 `place_oco`、紧接着调用 `close_position` / `order_target*` 时，投影持仓同样按一组计算。
*   `place_bracket(symbol, quantity, entry_price=None, stop_trigger_price=None, take_profit_price=None, ...) -> str`: 创建 Bracket 订单。先提交进场单，进场成交后自动提交止损/止盈；当止损与止盈同时存在时会自动绑定 OCO，在途量统计里按一组算一次（同 `place_oco`；子单的开平标志沿用进场单，是开仓，本来就不计入可平持仓）。止损、止盈只减仓（回测与模拟盘 `trading_mode="paper"`）：成交量不超过当时的持仓（持仓 100、手动卖出 50 后止损触发只成交 50），不会开出反向仓位；该品种的持仓归零或反向后（手动卖出、另一组止损、到期等），挂着的子单自动撤销，原因 `Bracket exit cancelled: position closed (flat or reversed)`。判断按账户里该品种的总持仓。子单不占用可卖数量，挂着它们时手动 `sell` 减仓或卖完不会因“已有在途卖出”被拒。`close_position`、目标为 0 的 `order_target*` 与 `rebalance_*` 会先撤掉该品种上本策略的子单，再下平仓单；目标不为 0 时不撤子单，差额按不含子单的持仓计算（持仓 100、目标 50 → 卖出 50）。T+1：进场当日触及止损时止损单保持挂着，之后按价格重新判断，次日可卖时成交；当日还不能全部卖出时调用 `close_position` 不撤子单，只卖出超出子单数量的部分（子单覆盖全部持仓时不下单、返回 `None`）。手工 `place_oco` 的组没有这些保护。柜台路径（`broker_live`）不做自动撤销，也不在平仓前撤子单：撤单要等柜台回报，须自行先撤子单、收到撤单回报后再平仓。

**数据与工具:**

*   `get_history(count, symbol, field="close", freq=None) -> np.ndarray`: 获取历史数据数组（返回滚动缓冲的安全快照拷贝，非零拷贝）。
*   `get_history_fields(count, symbol, fields=("open","high","low","close","volume"), freq=None) -> Dict[str, np.ndarray]`: 单次跨界批量取回多字段，语义等价于逐字段 `get_history`，`get_history_df` 内部即基于它。
*   `get_history_symbols(count, symbols, field="close", freq=None) -> Dict[str, np.ndarray]`: 批量获取多个标的同一字段的历史数据。
*   `get_history_timestamps(count, symbol=None, freq=None) -> pd.DatetimeIndex`: 获取与历史数值逐行对齐的时间戳，支持 `get_history` 的全部序列来源（基础 bar、tick、已订阅的全部窗口周期）。长度为 `count`，按策略时区（`strategy.timezone`，默认 `Asia/Shanghai`）返回，预热不足时左侧补 `NaT`；`freq`、`symbol`、自动定档、日边界 cutoff 与 `get_history` 完全一致。时间戳是每根 bar/tick 的标签时刻（与 `bar.timestamp` / `tick.timestamp` 转本地时间后一致）；周/月窗口取周期最后一个交易日的收盘标签，未满而 flush 的尾窗也沿用该标签。tick 没有 OHLC 的限制不影响本接口，`freq='tick'`（或纯 tick 会话省略 `freq`）均可使用。
*   `rebalance_to_topn(scores, top_n, weight_mode="equal", ...) -> List[str]`: 根据打分选取 TopN 并执行调仓，支持等权或按分数归一化。
*   `get_history_df(count, symbol=None, freq=None, *, include_timestamp=False) -> pd.DataFrame`: 默认返回 OHLCV 五列 + `RangeIndex`，与旧版完全一致；`include_timestamp=True` 时在首列增加策略时区的 `timestamp` 列（与 `get_history_timestamps` 同值、逐行对齐），仍保留 `RangeIndex`。列名为 `timestamp` 而非 `date`：与 `Bar.timestamp`、历史序列的时间戳命名一致；输入数据里的 `date`/`time`/`datetime` 只是列名别名。
*   `freq` 参数（`get_history` / `get_history_symbols` / `get_history_fields` / `get_history_timestamps` / `get_history_df` / `get_rolling_data` 均支持）：取值 `'tick'` / `'bar'` / `None`，或 `subscribe_bars` 已订阅的窗口周期（`Nmin` / `Nh` / `1d` / `1w` / `1mon`）。
    *   `None`（默认）：该 symbol 只有 bar 序列时取 bar，只有 tick 序列时取 tick（单流下行为不变）。**双流下（该 symbol 同时存在 bar 与 tick 两条序列）按当前所处的回调自动定档**：`on_bar` 里等价于 `freq='bar'`，`on_tick` 里等价于 `freq='tick'`。注意 tick 序列由引擎无条件写入，**与策略是否覆写 `on_tick` 无关**——只要订阅了 tick 流，只写 `on_bar` 的策略也处于双流之中，靠的就是这条推断。**行情回调之外**（`on_timer`、`on_before_trading`、用户自建线程等）无从推断意图，双流下仍报 `ValueError`，要求显式传 `freq='bar'` 或 `freq='tick'`——不会静默选一条。未识别的取值同样报错，不会兜底成 `'bar'`。
    *   `freq='tick'` 时 `field` 只支持 `price`/`close`/`volume`：tick 没有 open/high/low，传这些字段会抛 `ValueError`（此前会静默返回退化 OHLC，`price` 冒充 `high`，破坏性变更）。`get_history_df` / `get_rolling_data` 固定取 OHLCV 五字段，因此在显式 `freq='tick'` 下必然报错，请改用 `get_history(freq='tick', field='price')` 取成交价、`get_history_timestamps(freq='tick')` 取逐笔时间。纯 tick 会话省略 `freq` 时 `get_history_df` 仍按原有单流 tick 路径工作，`include_timestamp=True` 同样可附上逐笔时间列。
    *   回测中让 `on_bar` 与 `on_tick` 同时触发：`run_backtest(data=[Tick, ...], freq="1min")`（含 `Tick` 的列表下 `freq` 是聚合周期；bar 数据也可传 `freq` 声明周期，含 `"1d"`，只用来填 bar 区间起点，不产生 tick）。实盘中的等价开关是 `gateway_options={"emit_ticks": True, "emit_bars": True}`（klinedata、CTP 网关均支持，`use_aggregator` 保留为兼容别名）：两个网关对 `emit_ticks`/`emit_bars` 本身的处理规则一致——按参数逐个回退（只显式传其一不会静默关掉另一路），若回退后 `emit_ticks` 与 `emit_bars` 都为 `False` 则报错而非静默不推送任何数据。`broker="ctp"` 走的是 `run_live(..., gateway_options=...)` → builder 转发这条链路，此前该链路会把这两个键静默丢弃（`on_tick` 永不触发且无任何报错），现已修复为原样转发到底层 `CTPMarketGateway`。**klinedata 有一个前置条件 CTP 没有**：klinedata 另有一个 `drive` 参数，一般不用填：要推 Tick 时自动取 `"tick"`，否则取 `"bar"`；显式写 `drive="bar"` 又要推 Tick 会**报错**（bar 驱动不推 Tick）。双流下 bar 由网关用 tick 在本地合成，klinedata 的 `period` 为 `D1` / `W1` 时报错——日线配逐笔请用 `period="M1"` 加策略里的 `self.subscribe_bars("1d")`。CTP 没有 `drive` 这一层。
*   `get_position(symbol) -> float`: 获取当前持仓量。返回值仍为数量，不返回对象。
*   `get_available_position(symbol) -> float`: 获取可用持仓量。
*   `get_projected_position(symbol=None) -> float`: 获取投影持仓（已结算持仓叠加在途委托与本次回调刚提交的委托）。详见[期权读取](#strategy-option)。
*   `positions -> Dict[str, float]`: 获取所有标的持仓（只读属性）。
*   `self.position.entry_price -> float`: 通过 `Position` helper 获取当前标的持仓均价。
*   `self.position.avg_price -> float`: `entry_price` 的别名。
*   `ctx.get_position_entry_price(symbol) -> float`: 获取指定标的当前持仓均价。
*   `ctx.get_position_entry_prices() -> Dict[str, float]`: 获取所有标的当前持仓均价。
*   `get_position_detail(symbol) -> PositionDetail`: 获取持仓明细。`quantity`、`available` 带符号，与 `get_position()`、`get_available_position()` 相同；另有持仓成本 `avg_price`、`market_value`、`unrealized_pnl`、`margin`，以及多头、空头两边各自的 `detail.long`、`detail.short`（数量、可用、成本、今仓、昨仓、冻结量、最新价等，数量为非负数）。拿不到的项为 `None`：回测没有今昨仓、冻结量和逐标的保证金；实盘取决于柜台是否提供。
*   `get_holding_bars(symbol) -> int`: 获取当前持仓持有的 Bar 数量。经柜台交易时按柜台持仓逐 Bar 累计，只统计本次会话收到的 Bar。
*   `cash -> float`: 获取当前现金余额（只读属性）。期货保证金账户下开仓不扣现金，可用资金请读 `get_account()["available_cash"]`。
*   `freq -> Optional[str]`: 数据周期（只读属性），取值为回测侧口径 `"1min"` / `"5min"` / `"1d"` / `"1w"` 等，即传入的原样写法。
    *   回测侧由 `run_backtest(freq=)` 注入（tick 聚合周期，或 bar 数据声明的周期）；实盘侧由行情网关声明（klinedata 把自己的 `period="M1"` 转换成 `"1min"`，`broker="replay"` 支持 `gateway_options={"freq": "1min"}`）。两侧统一到回测口径，故同一个策略在回测与实盘读到同一个值，无需按 broker 写兼容分支。
    *   **拿不到周期时为 `None`**：纯 bar 回测未传 `freq`、CTP 等只有逐笔源的网关、trader-only broker（无行情通道）、klinedata 周线（插件目前不声明周线周期）。框架**不从数据推断**周期——相邻 bar 的时间戳差会被停牌、跨日、午休误导，错误的周期比未知的周期更危险。请显式处理 `None`。
    *   只读，写入抛 `AttributeError`：数据粒度由数据源决定，改这个属性不会真的改变粒度。
*   `is_live -> bool`: 当前是否处在实盘会话里（只读属性）。`run_live` 启动的会话里为 `True`：模拟盘（`trading_mode="paper"`，含回放行情 `broker="replay"`）与经柜台交易（`trading_mode="broker_live"`）都算，不区分两者；`run_backtest` / `run_grid_search` / `run_walk_forward` / `run_from_checkpoint` 里为 `False`。供回测与实盘共用的策略代码分支，例如包住只能在实盘会话里调用的 [`replace_history`](#replace-history)：`if self.is_live: self.replace_history(...)`。
    *   从 `on_start` 起即为本次运行的值，直到 `on_stop` 结束（实盘会话的 `on_stop` 里仍为 `True`）；主策略、`strategies_by_slot` 的各槽位策略与 `indicators=` 的指标脚本一致。函数式策略用 `ctx.is_live`，`initialize` 里也可读。
    *   策略类的 `__init__` 里还没交给运行入口，为 `False`；`run_live` 返回后恢复为 `False`；不随 pickle 保存，恢复出来的实例为 `False`，直到再次交给 `run_live`。
    *   只读，赋值抛 `AttributeError`；`context` 里带 `is_live` 键同样报错。策略类（含 mixin）自己定义了同名属性或方法时以策略的定义为准，框架不改写它，此时读到的不再是框架的值。
*   `run_info -> Mapping[str, Any]`: 本次运行的运行信息（只读属性），即 `run_backtest` / `run_live` / `run_grid_search` / `run_walk_forward` / `run_from_checkpoint` 的 `run_info=` 参数的深拷贝；没传时为空映射。整个结构只读（嵌套字典同样只读，列表变为 `tuple`），赋值抛 `AttributeError`。从 `on_start` 起可用，`__init__` 里为空映射。框架不解释其中的键。见[策略指南](../guide/strategy.md#run-info)。
*   `get_account() -> AccountSnapshot`: 获取账户详情快照（字典），回测与实盘的键完全一致：`cash`、`equity`、`market_value`、`notional_value`、`margin`、`frozen_cash`、`available_cash`、`unrealized_pnl`、`borrowed_cash`、`short_market_value`、`maintenance_ratio`、`account_mode`、`accrued_interest`、`daily_interest`、`account_id`。
    *   `account_id`：柜台账号。经柜台交易（`trading_mode="broker_live"`）时取柜台账户回报里的账号（`UnifiedAccount.account_id`，如 CTP 的 AccountID）；它是柜台侧的账户标识，格式由交易网关决定，不一定是纯资金账号（有的网关给的是含柜台、账户类型的组合标识），需要与固定的账号比对时请用宿主经 `run_info` 传入的值。回测与模拟盘（`paper`）没有柜台，为空串。柜台首次回报账户之前（如 `on_start` 时）也可能是空串，需要在 `on_start` 就用账号的，请由启动运行的程序经 `run_info` 传入。
    *   三项资金满足 `equity == margin + frozen_cash + available_cash`：总权益 = 持仓占用 + 挂单冻结 + 可用资金。回测里严格成立；经柜台交易时三项各取柜台的值。
    *   `margin` 是持仓占用的保证金，现金账户里的股票按全额市值计，期权多头按全额权利金市值计。`frozen_cash` 是未完成委托冻结的资金：每笔按自己的委托价估算（没有委托价的用最新价），只计会增加占用的委托，挂着的卖出、平仓单不占资金，也不会释放买单的冻结；不含手续费。同一 OCO 组（如两张互斥的限价买单）只冻结占用较大的那张。
    *   现金账户 / 现货账户下，`market_value` 通常表示持仓市值。
    *   期货保证金账户下，`equity` 表示账户权益，`margin` 表示已占用保证金，`notional_value` 表示期货名义敞口，`unrealized_pnl` 表示浮动盈亏；期货持仓不会像股票那样把全额名义本金直接计入 `cash` 扣减，也不会把名义敞口直接映射为 `market_value`。
    *   `cash` 是现金余额，`available_cash` 才是可用于新开仓的资金，与下单被拒时日志里的 `Available` 口径相近（后者另按 `safety_margin` 折减）。期货保证金账户下开仓不从 `cash` 扣减保证金，因此 `cash` 通常大于 `available_cash`；股票现金账户下没有挂单时二者相等。权益不足以覆盖占用与冻结时 `available_cash` 为负数。
    *   在策略回调内，如果你只想读取“当前账户总权益”，优先使用 `equity`；其口径与 `get_account()["equity"]` 对齐。
*   `list_broker_extensions() -> tuple[str, ...]`: 返回当前券商网关声明的扩展名。仅经柜台交易（`trading_mode="broker_live"`）时可能有值；回测与模拟盘（`paper`）恒为空；旧式券商网关未实现扩展通道时也为空。用法见[接入新券商](../advanced/adding_a_broker.md)。
*   `get_broker_extension(name: str) -> Any`: 按名取券商专有的服务对象（如打新、逆回购、盘后固定价格交易等服务，具体类型与字段由插件定义，核心不感知）。仅 `broker_live` 下可用：回测/模拟盘固定抛 `RuntimeError`；`name` 未在 `list_broker_extensions()` 中声明（或网关返回 `None`）时抛 `ValueError`，消息里带可用扩展名。建议先用 `if "xxx" in self.list_broker_extensions():` 判断。
*   `get_order(order_id) -> Order`: 获取指定订单详情。
*   `get_open_orders(symbol) -> List[Order]`: 获取当前未完成订单列表。
*   `get_trades() -> List[ClosedTrade]`: 获取所有已平仓交易记录。
*   `subscribe(instrument_id: str)`: 订阅行情。
*   `log(msg: str, level: int)`: 输出带时间戳的日志。
*   `notify(key, text, *, level="info", symbol=None, data=None)`: 发一条用户自定义消息，进入指标流事件与 `result.user_messages`。AKQuant 本身不发任何外部请求：实盘会话里消息挂在指标流上发出，落库、WS 广播与页面展示由配套版本的 live_server 提供（该版本与 AKQuant 分开发布，该版本落地前这几项都没有），转发群机器人由客户端做。
    *   `key`: 消息标识，最长 64 字符（去首尾空白后判定），用于分类、去重、节流。
    *   `text`: 正文，最长 4000 字符。
    *   `level`: `info` / `warn` / `error`；`warning` 归一为 `warn`。
    *   `symbol`: 标的，缺省取当前 bar/tick 的标的，两者都没有时留空。
    *   `data`: 可选 dict，JSON 序列化后最长 8192 字节；不是 dict 或无法序列化抛 `TypeError`。
    *   `key` / `text` 为空或超长、`data` 序列化后超长、`level` 不认识时抛 `ValueError`；没有挂上消息出口（例如脱离运行入口单独构造策略）时静默不做事，不抛异常。
    *   实盘里要有消息出口，`run_live` 必须配流消费者：`on_event=`，或注入自带 `emit_user_event` 的 `indicator_recorder=`。两者都没有时不挂消息出口，`notify` 按上一条静默不做事。
    *   回测里消息进入 `result.user_messages`（DataFrame）与 `on_event` 的 `user_event`，不推送机器人。

    ```python
    class Breakout(aq.Strategy):
        def on_start(self):
            self.ma = self.I(aq.SMA(20), name="ma20")

        def on_bar(self, bar):
            if self.ma.is_ready and bar.close > self.ma[0]:
                self.notify("signal.buy", f"突破 {bar.close:.2f}", symbol=bar.symbol)
    ```
*   `schedule(trigger_time, payload)`: 注册单次定时任务。
*   `schedule_daily(time_str, payload)`: 注册每日定时任务(交易日历上的每个交易日触发，回测与实盘一致)。
*   `schedule_weekly(time_str, payload)`: 每周首个交易日触发(按交易日历，节假日自动顺延；回测与实盘一致)。
*   `schedule_monthly(time_str, payload)`: 每月首个交易日触发(按交易日历，节假日自动顺延；回测与实盘一致)。
    *   回测里这三个定时任务按数据推出的交易日列表逐日登记。DataFrame、`List[Bar]`、`add_arrays` / `add_bars` 装好的 `DataFeed` 都可以；流式文件 `DataFeed.from_csv` / `from_parquet` 无法枚举数据，登记时抛 `RuntimeError`。
*   `trading_days -> List[pd.Timestamp]`: 只读交易日序列，配合 `schedule` 自定义节奏。
*   `nth_trading_day_of_month(n)` / `nth_last_trading_day_of_month(n)` / `nth_trading_day_of_week(n)`: 交易日历辅助，返回每月/周第 n 个(或倒数第 n 个)交易日。
*   `to_local_time(timestamp) -> pd.Timestamp`: 将 UTC 时间戳转换为本地时间。
*   `format_time(timestamp, fmt) -> str`: 格式化时间戳。

**标的静态属性 API（推荐）:**

*   `get_instrument(symbol) -> InstrumentSnapshot`: 获取单个标的静态属性快照。
*   `get_instruments(symbols=None) -> Dict[str, InstrumentSnapshot]`: 获取多个标的静态属性快照字典；`symbols=None` 时返回全部。
*   `get_instrument_field(symbol, field) -> Any`: 获取单个标的字段值。
*   `get_instrument_config(symbol, fields=None) -> Union[Any, Dict[str, Any], InstrumentSnapshot]`: 兼容接口；支持整对象、单字段或多字段读取。
*   `round_to_tick(symbol, price, direction="nearest") -> float`: 按该标的的 `tick_size` 对齐委托价。`direction` 取 `"down"`（买入侧保守）/ `"up"`（卖出侧保守）/ `"nearest"`。股票/基金的非对齐委托价会被撮合与实盘报单前校验**拒单**（见 [tick size 对齐指南](../advanced/tick_size_alignment.md)），需要自动对齐时显式调用本方法。

说明：

*   这些接口在 `on_start` 即可使用（启动阶段已注入快照）。
*   推荐优先使用这些接口读取静态属性，而不是依赖 `bar.extra`。

**策略绘图与运行时统计:**

*   `draw`: 绑定到当前策略的绘图入口（`DrawingApi`），提供 `line` / `box` / `label` / `polyline` / `fib` / `table` / `delete` / `clear`。第一个参数是非空 `id`，同一 `(owner, symbol, id)` 再次调用整体覆盖，内容不变不发事件；不同 kind 不能共用 id（`ValueError`）；颜色只接受 `#RRGGBB` / `#RRGGBBAA`。图形方法（`table` 除外）接受 `pane`（`0` 主图，`>=1` 本脚本内的附图编号，与 `self.I(pane=)` 同义）；省略时 `overlay=False` 的 `aq.Indicator` 脚本取 `1`，其余取 `0`。`aq.Indicator` 继承同一入口。参数与上限见[可视化指南](../guide/visualization.md#策略绘图与统计表)。
*   `max_drawings_per_kind`: 类属性，默认 `500`；每个 `(owner, symbol, kind)` 的存活对象数上限，超出时淘汰最早创建的对象并记一条 `warning`。
*   `stats -> StrategyStats`: 运行时绩效统计快照，每次访问重新计算；口径与 `result.metrics` 一致（`on_stop` 中同名字段完全相等），账户级。不在回调或 `on_stop` 中访问抛 `RuntimeError`；接真实柜台的实盘（`broker_live`）下由柜台成交驱动，口径与限制见[可视化指南](../guide/visualization.md#运行时统计-selfstats)。

**机器学习支持:**

*   `set_rolling_window(train_window, step)`: 设置滚动训练窗口。
*   `get_rolling_data(count=None, symbol=None, freq=None) -> pd.DataFrame`: 获取滚动训练数据（OHLCV DataFrame）。`count` 缺省取 `set_rolling_window` 设置的 `train_window`；`freq` 语义与限制同上一节的 `get_history` 系列（底层基于 `get_history_df`）。
*   `prepare_features(df, mode)`: (需重写) 特征工程与标签生成。

**类定义行参数:**

*   `class MyStrategy(aq.Strategy, title="趋势", id="trend")`：`title` 为显示名（省略为类名），`id` 为机器标识。写了 `id` 时它就是 `strategy_id`，与 `run_backtest/run_live(strategy_id=...)` 不一致报 `ValueError`；不写 `id` 时 `strategy_id` 仍默认 `"_default"`。策略不接受 `overlay=`（报 `TypeError`）。
*   `self.I(...)` 在策略里**默认不画图**，要画写 `plot=True`；`pane` / `color` / `label` 等绘图参数不再隐含 `plot=True`。
*   `record_indicator(name, value, ..., freq=None)`: 手写上报一个指标点。`freq` 是该指标的驱动周期：`None`（默认）表示基础行情周期，否则写 `subscribe_bars` 的标签（如 `"1d"`、`"5min"`），落到 `indicator_definitions` 的 `freq` 列与指标流的 `freq` 字段（`self.I(freq=)` 声明的指标自动带上）。标签只做去首尾空白、转小写，非字符串抛 `TypeError`；`"60min"` 与 `"1h"` 不等同，月线写 `"1mon"`（`"1M"` 会变成 `"1m"`）。同一个 `(owner, key)` 以首个非空周期为准，之后给出不同的周期会被忽略并告警一次。见[自定义指标指南](../guide/custom_indicator.md)的“驱动周期”一节。
*   `self.I(...)` 返回的绑定对象：`ind[0]` / `ind[n]` 在 `on_bar` / `on_tick` / 窗口回调里取该回调的标的；`ind.of(symbol)` 返回固定到某个标的的视图，任何回调里都可用（支持 `[n]`、`len()`、多值分量与 `is_ready`），标的不在声明的 `symbols=` 之内时抛 `ValueError`。其他回调里多标的指标不写标的取值抛 `ValueError`。`factory=` 在声明时调用一次识别类型。见[自定义指标指南](../guide/custom_indicator.md#indicator-of-symbol)。

### `akquant.Indicator` {: #akquant-indicator }

指标脚本基类，对标 Pine v5 的 `indicator()`：只声明指标、不交易，经 `run_backtest/run_live(indicators=[...])` 挂载。

```python
class DualMA(aq.Indicator, title="双均线", overlay=True, id="dual_ma"):
    def on_start(self):
        self.fast = self.I(aq.EMA(10), name="ema_fast")
```

*   `title`: 显示名，只用于展示，省略为类名。
*   `overlay`: `True` 画主图，`False`（默认）画附图。`self.I` 默认画图：`overlay=True` 时默认 `pane=0`，否则默认 `pane=1`（pane 编号只在本脚本内有效）；`plot=False` 关闭。
*   `id`: 机器标识（即指标点的 `owner_strategy_id`），省略为类名 snake_case。
*   `replaces_price`: `True` 表示本脚本替代价格 K 线（如平均 K 线），只是给前端的提示，隐藏原 K 线由前端决定（内置复盘页另有 `result.viz.review(hide_price=)` 与页面按钮）；必须同时写 `overlay=True`（否则 `ValueError`），值须为 `bool`（否则 `TypeError`），可被子类继承，默认 `False`。`X.resolve_replaces_price()` 返回生效值。`aq.Strategy` 上写报 `TypeError`。
*   全部交易 API（`buy` / `sell` / `submit_order` / `place_*` / `order_target*` / `rebalance_*` / `close_position` / `cancel_*`）抛 `akquant.IndicatorCannotTradeError`。
*   详见[自定义指标指南](../guide/custom_indicator.md)。

### `akquant.PrecomputedIndicator`

向量化预计算指标：`PrecomputedIndicator(name, fn)`，`fn(df) -> pd.Series` 对单个标的的完整 `DataFrame` 一次性计算，经 `self.I(PrecomputedIndicator(...))` 声明（天然多标的，不需要 `factory=`，写了也按预计算处理）。只用于回测；不支持含 Tick 的输入、`freq=` 与 `warmup_bars=`。

### `akquant.HeikinAshi`

内置 Rust 增量指标：平均 K 线（Heikin-Ashi）。

```python
ha = aq.HeikinAshi()
ha.update(open, high, low, close)  # -> (ha_open, ha_high, ha_low, ha_close)，第一根即有值
```

*   公式：`ha_close = (O+H+L+C)/4`；`ha_open` 第一根取 `(O+C)/2`，之后取前一根 `(ha_open+ha_close)/2`；`ha_high = max(H, ha_open, ha_close)`；`ha_low = min(L, ha_open, ha_close)`。
*   另有 `value` 属性与批量方法 `update_many_ohlc`；支持 `clone_indicator` 与 `intrabar=True`。没有 `akquant.talib` 批量函数。
*   画成 K 线：`self.I(aq.HeikinAshi(), name="ha", input_mode="ohlc", outputs=("open", "high", "low", "close"), render_type="candle")`。四个分量（`ha.open` 等）的定义带 `group="ha"` 与 `role`；LWC 与 plotly 画成一条 K 线，d3Kline 降级为 close 一条线。见[自定义指标指南](../guide/custom_indicator.md)。

### `akquant.StrategyStats`

`Strategy.stats` 返回的冻结 dataclass 快照。字段（均为 `Optional`）：`total_return_pct`、`total_pnl`、`unrealized_pnl`、`total_commission`、`max_drawdown`、`max_drawdown_pct`、`max_drawdown_value`、`win_rate`、`loss_rate`、`winning_trades`、`losing_trades`、`profit_factor`、`avg_pnl`、`avg_profit`、`avg_loss`、`largest_win`、`largest_loss`、`max_wins`、`max_losses`，以及额外的 `trade_count`、`current_drawdown_pct`、`equity`。

*   `as_rows(fields=None, labels=None) -> list[list[dict]]`: 转成可直接传给 `self.draw.table(rows=...)` 的二维单元格列表（名称、数值两列）。默认字段 `total_return_pct` / `max_drawdown_pct` / `win_rate` / `profit_factor` / `trade_count` / `total_pnl`，默认中文标签；`labels` 可覆盖标签，未知字段名抛 `ValueError`。

### `akquant.is_drawing_stream_event` / `akquant.to_drawing_message`

```python
def is_drawing_stream_event(event) -> bool
def to_drawing_message(event) -> Optional[dict]
```

流协议 1.7 新增的绘图消息入口。`is_drawing_stream_event` 判断事件是否为 `indicator_drawing`；`to_drawing_message` 转成前端消息 `{"channel": "indicator", "type": "drawing", "schema_version": "1.12", "op": "upsert" | "delete", "drawing": {...}, "run_id", "seq", "ts", "symbol", "level"}`，`op="delete"` 时 `drawing` 只含身份字段；不是绘图事件或 `op` 非法时返回 `None`。`is_indicator_stream_event` / `to_indicator_message` 不变，不会收到 drawing 消息。

### `akquant.inspect_strategy`

```python
def inspect_strategy(source: Union[str, os.PathLike[str]]) -> InspectResult
```

静态检查策略/指标脚本文件或源码字符串：只用 `ast` 解析，不导入、不执行用户代码，只接受明文（UTF-8，可带 BOM）。返回 `InspectResult`（`classes`、`error`，`to_dict()` 可序列化为 JSON），每个类给出 `kind`（`"indicator"` / `"strategy"` / `"unknown"`）、`title`、`id`、`overlay`、`replaces_price`（策略为 `None`，指标默认 `False`）、`draws_indicators` 与每条 `self.I` 的 `name` / `pane` / `plot` / `outputs` / `label`；静态确定不了的值为 `None` 并记入 `dynamic`。同时识别 `akquant` 与 `qmfquant` 的导入。以 `.py` 结尾但不存在的路径报 `FileNotFoundError`，入参类型错报 `TypeError`，其余问题写进 `error` / `dynamic`。详见[自定义指标指南](../guide/custom_indicator.md)「静态检查」一节。

### `akquant.Bar`

K 线数据对象。

*   `timestamp`: Unix 时间戳 (纳秒)，为 bar 的**区间终点**（右闭区间 `(interval_start, timestamp]`）。只有日期的日线改写到交易日收盘时刻。
*   `interval_start`: 区间起点 (UTC 纳秒，不含)，`None` 表示未知。tick 合成的 bar、声明了 `freq` 的 bar 数据、只有日期的日线、引擎聚合的窗口 bar 都带它；未知时引擎按“时间戳前 1ns”判时段。构造时可传 `Bar(..., interval_start=...)`。
*   `open`, `high`, `low`, `close`, `volume`: OHLCV 数据。
*   `symbol`: 标的代码。
*   `extra`: 扩展数据字典 (`Dict[str, float]`)。
*   `freq`: 周期标签，基础 bar 为 `None`，引擎聚合出的窗口 bar 带 `"5min"` 等。
*   `timestamp_iso`: UTC ISO 8601 时间字符串。

### `akquant.Tick`

Tick 数据对象。

*   `timestamp`: Unix 时间戳 (纳秒)。
*   `price`: 最新价。
*   `volume`: 成交量。**单笔量**（与回测语义一致），不是累计量。
    *   实盘网关（CTP、klinedata）推给 `on_tick` / `add_tick` 的 `Tick.volume` 是这一笔的成交量；柜台/上游行情原始推的是**当日累计成交量**，网关内部按 symbol 做差分换算后才对外暴露单笔量。
    *   与之相对，网关内部用于 `freq` 聚合（tick 合成 bar）的 `BarAggregator` 吃的是**原始累计量**（构造时声明 `volume_is_cumulative=True`，由聚合器自己差分求和）——这是刻意的分工，不要把它当成 bug "修" 成单笔量，否则聚合量会被腰斩。
    *   **已知代价**：进程盘中启动时，某 symbol 收到的第一帧行情因为没有上一次累计量可比对，换算不出真实单笔量，此时 `Tick.volume` 记为 `0`（表示"未知"，而非误用累计量冒充单笔量）。若策略里有「`volume == 0` 就跳过」之类的防御逻辑，会连带跳过每个 symbol 的第一笔行情。
*   `symbol`: 标的代码。
*   `bid_price` / `ask_price` / `bid_volume` / `ask_volume`: 一档盘口（买一价、卖一价及挂单量），无报价的一侧为 `None`；构造时以同名关键字参数传入，不传即无报价。CTP 网关按 `BidPrice1` / `AskPrice1` / `BidVolume1` / `AskVolume1` 填充，CTP 以 DBL_MAX 或 0 表示无报价，与最新价同一判定（大于 1e7 或不为正）转为 `None`。其他网关目前不填。

### `akquant.run_live`（选择 broker 与连接参数） {: #live-broker-options }

`run_live` 的 `broker` **没有默认值**：要么传 `broker`（由它同时提供行情与交易），要么同时传 `market_broker` 与 `trader_broker`；都不传会抛 `ValueError` 并列出当前可用的名字。

各 broker 自己的连接参数一律经 `gateway_options` 传入，`run_live` 顶层不再有任何 broker 专属参数。内置 `ctp` 的键：

| 键 | 含义 | 是否必填 |
| :--- | :--- | :--- |
| `md_front` | 行情前置地址 | 必填 |
| `td_front` | 交易前置地址 | 交易通道六项：要么都不给（只接行情），要么全给 |
| `broker_id` | 期货公司代码（BrokerID） | 同上 |
| `user_id` | 投资者账号 | 同上 |
| `password` | 密码 | 同上 |
| `app_id` | 终端认证的 AppID | 同上 |
| `auth_code` | 终端认证码 | 同上 |

```python
run_live(
    strategy_cls=MyStrategy,
    instruments=instruments,
    broker="ctp",
    trading_mode="broker_live",
    gateway_options={
        "md_front": "tcp://...",
        "td_front": "tcp://...",
        "broker_id": "9999",
        "user_id": "YOUR_USER_ID",
        "password": "YOUR_PASSWORD",
        "app_id": "simnow_client_test",
        "auth_code": "0000000000000000",
    },
)
```

交易通道六项只给了一部分时会抛 `ValueError` 并指出缺哪几项：不会替你补 SimNow 仿真环境的默认值，也不会因为缺一项就悄悄不建交易通道。

### `akquant.run_live`（broker_live 执行语义） {: #live-broker-semantics }

实盘 broker 路由可通过 `gateway_options` 传入网关特定参数：

```python
from akquant import run_live

run_live(
    strategy_cls=on_bar,
    instruments=instruments,
    broker="ctp",
    trading_mode="broker_live",
    gateway_options={"execution_semantics_mode": "strict"},
)
```

`gateway_options.execution_semantics_mode`：

| 取值 | 默认值 | 行为 | 推荐场景 |
| :--- | :--- | :--- | :--- |
| `strict` | 是 | `Cancelled` / `Rejected` / `Filled` 等终态由订单回报 (`OnRtnOrder`) 最终确认。错误回报会先缓存拒单原因，再在后续订单回报中补齐。 | 生产实盘 |
| `compatible` | 否 | 在部分错误/撤单路径允许本地立即推进终态，以兼容历史行为。 | 迁移过渡 |

严格模式注意事项：

*   撤单请求发送成功不等于 `Cancelled`，需等待 `OnRtnOrder(Cancelled)`。
*   收到错误回报不等于 `Rejected`，最终状态以订单回报为准。

### `akquant.run_live(preload_history=...)`（实盘历史预热） {: #live-preload-history }

```python
run_live(..., preload_history=history)
```

*   `preload_history`：`pd.DataFrame` / `dict[str, pd.DataFrame]` / `list[Bar]` / `None`（默认）。形态与列约定同 `run_backtest(data=)`。框架不内置数据源，数据由调用方提供，应截止到上一根已收盘 bar。
*   **会做**：灌入历史缓冲（策略的 `_history_depth` 自动抬到预热深度，不下调已设的更大值）；喂 `subscribe_bars` 窗口聚合器；计入 per-symbol `warmup_period`；在主策略与全部 slot（含指标脚本）的 `on_start` 都跑完之后逐根回放 `self.I()` 指标（含 `freq=` 窗口指标），绘图点以 `phase="preload"` 进入指标流。
*   **不会做**：不触发 `on_bar`、不撮合、不动账户。
*   **校验**：缺必需列、或一个标的都匹配不上 `instruments` 时抛 `ValueError`；部分标的不匹配、晚于会话启动的行、空数据均告警后跳过；实盘首根 bar 不晚于预热末戳时告警但照常派发。
*   **热启动**：从存档恢复的策略跳过指标回放，历史缓冲仍会灌入。
*   `preload_bars`：`int` / `None`（默认）。行情 broker 在 `GatewayBundle.history_provider` 上提供了历史拉取函数（如 `klinedata`）且未传 `preload_history` 时生效，拉到的历史走与 `preload_history` 相同的路径。`None` 自动：每标的取 `min(10000, max(3 × 推断 warmup, 500, warmup_period, 历史深度))` 根（各项对主策略与全部 slot 取最大值），tick 驱动的行情源不开启；`0` 关闭；`N > 0` 取 N 根（截到 10000，tick 驱动也生效）；负数或非整数抛 `ValueError`。显式 `preload_history` 优先，此时不调用行情源。拉取抛异常告警后照常启动，返回空记 INFO。
*   `GatewayBundle.history_provider`：`Callable[[Sequence[str], int], list[Bar]] | None`（默认 `None`）。broker 插件可选实现：给各标的拉最近 count 根已收盘 bar，按 `(timestamp, symbol)` 升序返回，周期由行情源自身决定；建议逐标的拉取，单标的失败只跳过它并告警。
*   `window_preload`：`dict` / `None`（默认）。用现成的日线给 `subscribe_bars("1d" / "1w" / "1mon")` 的窗口预热，写成 `{"1d": 日线数据}`，数据形态与 `run_backtest(window_preload=)` 相同。不传时，行情 broker 提供了 `GatewayBundle.period_history_provider` 且有策略订阅了这些窗口，就自动取日线预热：每标的 `min(10000, ceil(max(30, 1.5 × 指标周期) × 最粗订阅周期折合的交易日数))` 根（周按 5、月按 23 个交易日计），`preload_bars=0` 关闭。只采用早于各标的第一根基础历史 bar 的日线（该 bar 所在交易日已被基础历史走完时也采用），没有基础历史的标的采用早于当前时刻的。会话中历史被替换时这段窗口历史随之重建。详见[多周期指南](../advanced/multi_timeframe_feed_api.md)。
*   `GatewayBundle.period_history_provider`：`Callable[[Sequence[str], str, int], list[Bar]] | None`（默认 `None`）。broker 插件可选实现：给各标的拉最近 count 根指定周期的已收盘 bar（参数依次为标的列表、周期、根数），按 `(timestamp, symbol)` 升序返回。框架目前只以 `"1d"` 调用，复权口径须与实时 K 线一致；不支持的周期请抛异常。
*   详见[自定义指标指南](../guide/custom_indicator.md)「实盘历史预热」一节。

### `Strategy.replace_history`（实盘运行中替换历史） {: #replace-history }

```python
def replace_history(self, data) -> None
```

*   `data`：`dict[str, pd.DataFrame]` / 带 symbol 列的 `pd.DataFrame` / `list[Bar]`，形态与规范化同 `run_live(preload_history=)`：不在本会话订阅集里的标的逐条告警后忽略，晚于当前时刻的行裁掉。
*   **会做**：对 `data` 里出现的每个标的，清空基础周期历史后重灌，窗口历史（`subscribe_bars`）与正在形成的窗口由新数据重新聚合（启动时用日线预热过的日线、周线、月线窗口，新数据之前的那段由会话保留的日线重建），历史容量不够时加长（只增不减）；会话内所有策略实例（主策略、各槽位、`indicators=` 的指标脚本）里与它有关的 `self.I()` 指标换成全新状态的实例后按新历史逐根推进，回放点带 `phase="preload"`；`warmup_period` 的计数改为新基础 bar 的根数。返回后 `get_history` / `current_window` 即为新数据。从存档恢复的策略同样重建。
*   **不会做**：不触发 `on_bar` / `on_tick` / `on_bars` / `on_window_bar`，不撮合，不动账户、持仓与订单，不重跑 `on_start`；其余标的与 tick 历史不变；已有持仓的最大浮盈、浮亏不重算。
*   **异常**：回测里调用、或没有引擎上下文时（`__init__`、`on_start`）调用抛 `RuntimeError`；一个标的都对不上或没有可用数据抛 `ValueError`；直接传实例声明的指标没有留下初始状态（自写指标不可复制，或策略由存档恢复且该指标在 `__init__` 里声明）时在动手之前抛 `RuntimeError`，请改用 `self.I(factory=...)`。 重建中途抛错不回滚。
*   **指标流**：重建之前对每个被替换的标的发一条 `to_indicator_message` 的 `type="reset"` 消息（流协议 1.8）：`{"channel": "indicator", "type": "reset", "symbol", "reason": "replace_history", "series_keys": [...], "series": [{"owner_strategy_id", "indicator_key", "series_key"}, ...], "run_id", "seq", "ts", "level", "schema_version"}`，表示该标的上这些线此前的点已作废。`IndicatorRecorder` 同时删掉这些旧点；自定义 `IndicatorSink` 可实现可选方法 `reset_series(*, symbol, series, reason, timestamp)`。
*   **新数据与已收到的行情**：新数据末尾早于该标的最近一根已收到的 bar 时，这之间的 bar 从历史与指标里消失并记 WARNING；新数据里“时间戳不晚于当前时刻、但行情还没送达”的 bar 之后送达时视为已有（不再写历史、窗口、指标与 `warmup_period` 计数，`on_bar` 照常触发，它闭合的窗口不再触发 `on_window_bar`）；在闭合窗口的那根 bar 的回调里调用时，随后的 `on_window_bar` 仍收到旧口径的窗口 bar。
*   推荐在 `on_pre_open` 里调用；盘中调用时指标会在替换瞬间跳变。不适用于后复权；tick 与 bar 同开时只换 bar 一侧。详见[自定义指标指南](../guide/custom_indicator.md#replace-history)。

### `akquant.run_live(history_refresh=...)`（开盘前自动刷新历史） {: #live-history-refresh }

```python
run_live(..., history_refresh="pre_open")
```

*   `history_refresh`：`None`（默认）/ `"off"` 关闭；`"pre_open"` 开启。其他取值在连接网关之前抛 `ValueError`。只用于 `run_live`，回测入口没有这个参数。
*   **何时**：每个交易日一次，在盘前时点（与 `on_pre_open` 同一时点），先于会话内所有策略实例的 `on_pre_open`；不取决于策略是否重写了生命周期钩子，指标脚本同样生效。盘中启动的会话当天不补做，从下一个交易日起生效。
*   **做什么**：对会话里已有基础周期 K 线历史的标的调用行情源的 `GatewayBundle.history_provider(symbols, count)`（`count` 取各标的当前历史根数的最大值，上限 10000），逐标的取与内存历史时间戳重叠的行比较开、高、低、收：任一行任一价格的相对差超过 `1e-4`（分母取两者绝对值的较大者）即判定口径已变，不比成交量；没有重叠行的标的不判定。按标的与时间戳逐行对齐，`history_provider` 返回的 K 线的标的写法与时间戳口径须与实时 K 线完全一致。口径已变但新数据末尾早于内存里最近一根 K 线的标的当天不替换（记 WARNING，下一个交易日再试）。只对其余口径已变的标的执行与 [`Strategy.replace_history`](#replace-history) 相同的替换与指标重建，指标流重建标记的 `reason` 为 `"history_refresh"`；没有标的变化时不替换、不发标记。
*   **日志**：每个交易日一条 INFO（比对了几个标的、替换了哪几个、各多少根，全部一致时也记）；口径已变的标的附重叠行数、有差异的行数、最大相对差、首个差异行的时间与字段；没有返回的标的与没有相同时间戳的标的分别点名，一个标的都没比对上时升为 WARNING。
*   **失败不中止会话**：行情源没有 `history_provider` 时启动告警一次、之后不刷新；`history_provider` 抛异常、返回空、数据无法使用（含带 `freq` 的非基础周期 K 线）或在 `history_refresh_timeout` 秒（缺省 20，`run_live` 的参数）内没有返回时记 WARNING，当天不刷新，下一个交易日再试（超时的调用到下一个盘前仍未返回时那一天也跳过）；替换中途的意外异常记 ERROR，历史与指标可能不一致，建议重启会话；直接传实例声明的指标留不下初始状态时（手动调用抛 `RuntimeError` 的情形）记 WARNING 并跳过当天。tick 驱动且没有 K 线历史的会话不刷新。
*   **限制**：只在盘前时点检查一次，除权因子在此之后才发布则当天不刷新（需要时自行调用 `replace_history`）；盘前时点是当日最早交易时段开始前一刻，tick 或双流会话紧接着就有竞价行情，刷新期间会话不处理事件（`history_provider` 在工作线程里执行，最多等 20 秒）；开启后盘前事件每个交易日都派发，`on_portfolio_update`、订单与到期回调多一个送达时点；`on_start` 里才订阅的标的不在刷新名单里；每天重拉的根数等于内存里的历史根数。详见[自定义指标指南](../guide/custom_indicator.md#history-refresh)。

### `akquant.run_live(timezone=..., sessions=...)`（实盘时区与交易时段） {: #live-timezone-sessions }

```python
run_live(
    ...,
    timezone="Asia/Shanghai",
    sessions={"rb": "CN_FUTURES_NIGHT_23"},
    trading_calendar=trading_days,  # 交易所交易日列表
    day_close_delay=60.0,
)
```

*   `timezone`：IANA 时区名，默认 `"Asia/Shanghai"`，传 `None` 等同默认值，非法时区名抛 `ValueError`。与 `run_backtest(timezone=)` 同义：引擎按它划分交易日、计算日终结算时刻与 Day 单过期、选默认时段表（非中国时区全天连续）；`preload_history` / replay 的 DataFrame 里不带时区的时间按它本地化；策略的 `self.timezone` 同步为该值。
*   **须与交易所时区一致**：接中国市场（如 `klinedata` 行情、`middleware` 交易）时保持默认，不要改成本机或服务器所在时区，否则交易日、日终结算与 Day 单过期会按该时区划分，与交易所实际不符。
*   `sessions` / `trading_calendar`：与 `run_backtest` 同义（模板名或自定义时段表），写法见上文「配置系统详解」中的时段说明与[第 7 章](../textbook/07_futures.md)。
*   **按时段撮合只在 paper/replay**：模拟撮合下，时段为闭市、休市或集合竞价时订单排队，不按连续竞价成交。`broker_live` 下订单直接报到柜台、不按时段排队，时段表只决定 `ctx.session`、`is_market_open()`、交易日划分与日终结算、交易日钩子的时刻。期货不传 `sessions` 时按 `CN_FUTURES_DAY` 日盘时段，夜盘行情的时段判为闭市（paper 下订单排到日盘才撮合），有夜盘的品种必须传 `sessions=`（如 `{"rb": "CN_FUTURES_NIGHT_23"}`）。
*   **实盘的交易日历**：实盘不传 `trading_calendar=` 时用内置交易所日历，节假日不开日、不结算；内置日历随版本更新，启动时若 30 天内到期（或已过期）会告警一次，届时请升级 AKQuant 或传入 `trading_calendar=`。非中国时区的自定义时段表没有内置日历，长期运行必须传，否则按工作日推算、节假日照常开日结算（启动时告警一次）。行情源报告交易日（如 CTP 的 `TradingDay`）时，只能在所涉交易日开日前修正缺省日历。live_server 0.12.0 起，klinedata 会话自动从行情服务取沪深交易日历传入（行情服务以 jwt 模式部署时需要 `X-QMF-Session`，live_server 不带，取不到日历，退回内置交易所日历）。**`broker="replay"` 回放走实盘入口，不按数据修正日历**：回放数据落在休市日（周末、节假日，如手工造的从 2024-01-01 起的数据）时当天全天闭市，订单不成交；请把数据放在真实交易日，或用 `trading_calendar=` 把这些日期列为交易日。
*   `day_close_delay`：`float`，默认 `60.0`（秒），取值 0～86400，越界或非有限值抛 `ValueError`，非数字抛 `TypeError`。实盘日终结算（Day 单过期、T+1 解冻、收盘快照）与 `on_after_trading` 在“会话收盘 + `day_close_delay`”触发，收盘快照仍记在收盘时刻；按交易日历登记，当日没有任何行情也会结算。回测不受影响（收盘时刻结算）。
*   **收盘宽限**：实盘（含 replay）在收盘后 `day_close_delay` 秒内、且早于下一交易日首个时段开始时到达的行情仍归当日（宽限不越过下一交易日开盘，因此 `ALWAYS_OPEN` 这类收盘即次日开盘的时段表实际没有宽限，除非显式日历有空档；`day_close_delay=0` 时也没有宽限）——`ctx.trading_day` 为当日，时段为 `Closed`（自定义表有盘后段时为 `PostClose`），不撮合、不产生权益点，也不提前开下一交易日；宽限期内下的 Day 单仍属下一交易日。结算时刻不变，结算价为收盘时刻的最新价（只认时间戳不晚于收盘的原始行情）。网关由 tick 合成 bar 时，收盘后 `day_close_delay − 5` 秒内的 tick 并入收盘那根 bar，该 bar 在这段钳制宽限结束后 2 秒补发（`day_close_delay` 不足 5 秒时不并入）。`Engine.trading_day_at` 是纯日历查询，不考虑宽限。
    *   已知限制：宽限期内存档后续跑，当日结算价按存档时的最新价；某品种收盘前没有 tick、只有宽限期 tick 时，结算价等于宽限价；结算之后才到的收盘 bar 仍派发给 `on_bar`；双流下同品种的宽限 tick 先于收盘 bar 推出，时间戳会倒退一次；多张时段表时宽限按会话级收盘（取最晚）判，早收盘品种在其自身收盘后、会话收盘前的行情不属宽限，照常计入当日与结算价，并报一次“闭市时段”告警。
*   `akquant.live.StreamingIndicatorSink(on_event, *, run_id="live")`：实盘用的流式指标录制器，每个指标点即时发给 `on_event`、不在内存累积。`run_live` 传了 `on_event` 而未传 `indicator_recorder` 时默认使用它；需要自行组合时可从 `akquant.live` 导入。

### `akquant.run_live(commission_rate=..., slippage=..., volume_limit_pct=...)`（paper 撮合参数） {: #live-paper-execution }

```python
run_live(
    ...,
    trading_mode="paper",
    commission_policy={"type": "percent", "value": 0.0001},
    stamp_tax_schedule=[("2008-09-19", 0.001), ("2023-08-28", 0.0005)],
    min_commission=5.0,
    slippage={"type": "percent", "value": 0.0005},
    volume_limit_pct=0.25,
    strategy_config=StrategyConfig(commission_rate=0.0001),
)
```

*   **只作用于 `trading_mode="paper"`**：paper 会话由 AKQuant 自己撮合，与回测是同一个撮合器，这些参数与 `run_backtest` 同名同义，用来让模拟盘与回测按同一口径成交。`broker_live` 由柜台撮合，成交价、成交量与手续费都以柜台回报为准，传了任一参数（含 `strategy_config`）即抛 `ValueError`。
*   **统一解析**：paper 与 `run_backtest` / `run_from_checkpoint` 共用同一个解析函数，优先级为显式参数 > 显式 `broker_profile` > `strategy_config` > 默认零成本（与 `run_backtest` 一致）。`strategy_config` 只读取费率、印花税、滑点与成交量限制字段（`commission_policy`、`commission_rate`、`stamp_tax_rate`、`stamp_tax_schedule`、`transfer_fee_rate`、`min_commission`、`slippage`、`volume_limit_pct`、`round_fill_price`），其余字段不影响实盘会话。
*   `commission_policy` / `commission_rate` / `transfer_fee_rate` / `min_commission`：作用于股票与基金（ETF），`commission_policy` 支持 `percent`、`fixed`、`per_unit` 三种口径（同 `run_backtest`）；`stamp_tax_rate` 只在股票卖出时收取。不传任何费率参数、也不传 `broker_profile` 时默认零成本；传 `broker_profile` 时取模板的费率、滑点、成交量限制与印花税时间表，显式参数优先于模板，显式 `stamp_tax_rate` 时不查时间表。会话里只有期货/期权标的却传了费率参数时抛 `ValueError`，混有股票/基金时告警一次。
*   `stamp_tax_schedule`：印花税时间表 `[(生效日, 税率), ...]`，按每笔卖出的成交日查表（与 `run_backtest(stamp_tax_schedule=)` 同格式）；与 `stamp_tax_rate` 同时传报 `ValueError`。
*   `slippage`：与 `run_backtest(slippage=)` 同格式，`{"type": "percent" | "fixed" | "ticks" | "zero", "value": ...}`，不接受裸数字；`ticks` 按每个标的自己的 `tick_size` 换算。不传则无滑点。
*   `volume_limit_pct`：单根 bar 最多成交该 bar 成交量的这一比例，截断量按手数取整，未成交部分留到后续 bar；不传或 `0` 表示不限制。行情源的成交量单位要与下单数量一致（AKShare 部分接口的成交量单位是“手”）。
*   `round_fill_price`：`strategy_config.round_fill_price` 控制滑点后成交价是否按标的 `tick_size` 向不利方向取整（买向上、卖向下），默认关（与回测一致）。
*   **逐品种覆盖**：`Instrument(volume_limit_pct=..., round_fill_price=...)` 按品种覆盖上述全局值（与回测的 `InstrumentConfig` 同名字段同口径），未设置的品种沿用全局开关。
*   **执行时交易状态复核**：`market_rules=MarketRulesConfig(state_provider=..., state_provider_execution_check=True)` 时，paper 撮合在每根 bar 撮合前按该 bar 时间戳调用 `state_provider`，不可交易的 bar 不撮合在途订单（订单保留并按原 TIF 处理，与回测口径一致）；默认关。
*   取值须为有限的非负数，非法值在连接网关之前报错。

### `akquant.run_live(run_info=...)`（运行信息） {: #live-run-info }

```python
run_live(
    ...,
    run_info={"user_id": "user-001", "account": "A-001"},
)
```

*   与 `run_backtest(run_info=)` 同名同义：策略经只读的 `self.run_info` 读取，主策略、各槽位与指标脚本读到同一份，paper 与 `broker_live` 相同。
*   取值不合规时在连接网关之前抛 `TypeError` / `ValueError`。
*   在 `on_start` 里抛异常时会话以错误中止：`run_live` 不向外抛出这个异常，而是记一条带异常堆栈的 CRITICAL 日志，`on_bar` 等不再触发，`on_stop` 照常调用。

### `akquant.run_live(pre_trade_checks=...)`（下单前检查） {: #live-pre-trade-checks }

```python
run_live(..., pre_trade_checks=[max_order_quantity])
```

*   与 `run_backtest(pre_trade_checks=)` 同名同义，模拟盘（`trading_mode="paper"`）与经柜台交易（`trading_mode="broker_live"`）都生效，对主策略与各槽位一视同仁。完整说明见[下单前检查](#pre-trade-checks)。
*   元素不可调用时在连接网关之前抛 `TypeError`。
*   与回测的两处不同：检查抛异常或返回值类型不对时**不终止会话**，该笔委托按拒单处理并记 ERROR 日志；`broker_live` 下被拒的委托不向柜台报单，下单回执为空且 `failure="rejected"`。止损单（带 `trigger_price`）与回测一样在提交时检查一次，`place_bracket` 的止损止盈子单不检查。
*   会话结束后检查不留在策略实例上（回测结束后同样如此）；同一个实例再交给别的运行入口时，以那一次传入的为准。

### `akquant.run_live(state_store=...)`（实盘策略状态变量的保存与恢复） {: #live-state-store }

```python
class MyStrategy(Strategy):
    state_variables = ("phase", "entry_count")

    def on_start(self):
        self.phase = "idle"       # 初值；上一次会话保存过时，on_start 之后被保存的值覆盖
        self.entry_count = 0


run_live(strategy_cls=MyStrategy, ..., state_store="state/my_strategy.json")
```

实盘进程重启后，策略自己的变量（阶段标记、计数器、已触发的信号等）默认从头开始。在策略类上用 `state_variables` 列出要保留的属性名，并给 `run_live` 传 `state_store`，这些属性会跨会话保留。

*   `Strategy.state_variables`：属性名的元组或列表，默认 `()`。写成单个字符串、含非法或重复的名字时，在连接网关之前抛 `ValueError`。
*   `state_store`：`None`（默认，不保存也不恢复）、状态文件路径（`str` / `os.PathLike`，用内置的 `akquant.JsonFileStateStore`），或任何带 `load()` 与 `save(data)` 方法的对象（`akquant.StateStore` 协议，可用来写数据库或对象存储）。其他取值在连接网关之前抛 `TypeError`。只用于 `run_live`，回测入口没有这个参数。
*   **保存什么**：只保存 `state_variables` 列出的属性。持仓、资金、委托以柜台（模拟盘为引擎）为准，指标由历史预热重算，都不在这里保存。
*   **何时恢复**：每个策略实例的 `on_start` 返回之后（历史预热回放之后、第一个行情回调之前）。`on_start` 里赋的值是初值，存储里有同名变量时被覆盖；存储里没有的变量（如新版本策略新增的）保持初值。存储里该槽位的状态来自另一个策略类时不恢复并告警。
*   **何时保存**：每批成交回调（`on_trade`）之后、会话结束时（`on_stop` 之后），以及策略调用 `self.save_state()` 时。`save_state()` 返回是否已保存；回测与没有传 `state_store` 的会话里它返回 `False`，不做任何事。
*   **能保存的取值**：数、字符串、布尔、`None`，以及由它们组成的列表与字符串键的字典。整数键的字典、元组、`NaN`、时间戳、集合、numpy 标量、枚举写入 JSON 再读回后类型或取值会变，框架不做静默转换：启动时变量的初值不合要求，会话起不来；运行中某次保存时不合要求，这一次不保存并记 ERROR，存储里保留上一次的内容。
*   **启动时的校验失败会让会话起不来**：声明的变量在 `__init__` 与 `on_start` 里都没有赋值、初值不能无损保存、状态文件不是合法的 JSON 时，会话记一条 CRITICAL 并以 `ABORTED ON ERROR` 收尾，一根行情都不处理。损坏的状态文件原样保留，不会被当作“没有文件”而覆盖。`on_start` 抛异常的会话在收尾时同样不保存，上一次的状态不会被初值覆盖。
*   **存储写入失败不中止会话**：`save()` 抛异常时记 ERROR，会话继续。内置的文件存储先写同目录的临时文件并 `fsync`，再原子替换目标文件，写到一半断电或进程被杀时原文件保持完整。
*   **多槽位**：各槽位的变量分开保存在同一份存储里；存储里有、本次会话没有的槽位在保存时原样保留。
*   **存储格式**：`{"version": 1, "saved_at": "...", "slots": {"<槽位>": {"strategy": "<策略类名>", "variables": {...}}}}`。自定义存储的 `save(data)` 收到的就是这个字典，`load()` 须原样返回它（从未保存过时返回 `None`）。
*   **限制**：
    *   状态变量与柜台的实际持仓是两份数据，框架不保证两者一致。下单之后、成交回报之前进程崩溃，状态里可能还没有记下“已下单”，而委托已在柜台。需要立即落盘时在下单后调用 `self.save_state()`；重启后建议在 `on_start` 或第一个行情回调里用 `self.get_position()` 与状态变量核对，以柜台持仓为准。
    *   保存在触发它的线程里同步执行（模拟盘在引擎线程，柜台成交在柜台回调线程），存储写入慢会拖慢回调。
    *   同一份存储不要同时给两个会话用：后保存的会覆盖先保存的同名槽位。

## 3. 核心引擎 (Core)

### `akquant.Engine`

回测引擎的主入口 (通常通过 `run_backtest` 隐式使用)。

**配置方法:**

*   `set_timezone_name(timezone: str)`: 设置 IANA 时区名称，例如 `Asia/Shanghai`、`UTC`、`US/Eastern`。推荐优先使用此方法，以正确处理 DST 和历史时区规则。
*   `set_timezone(offset: int)`: 设置固定时区偏移秒数。仅作为兼容接口保留，不包含 DST / 历史时区规则。
*   `use_simulated_execution()` / `use_realtime_execution()`: 设置执行环境。
*   `set_fill_mode(mode: ExecutionMode, timer_timing: str)`: 设置运行级默认执行模式。`mode` 取 `ExecutionMode` 枚举（`NextOpen`/`NextClose`/`NextAverage`/`NextHighLowMid`/`CurrentClose`），`timer_timing` 取 `"same_cycle"`/`"next_event"`（仅对 `CurrentClose` 有意义）。日常使用推荐通过 `run_backtest(..., fill_policy=NextOpen())` 传入 `FillMode` 对象，由框架翻译到该底层方法。
*   `get_fill_policy()`: 获取当前执行模式对应的核心三元组 `(price_basis, bar_offset, temporal)`（内部表示）。
*   `set_history_depth(depth)`: 设置历史数据缓存长度。
*   `configure_sessions(sessions=None, trading_calendar=None)`: 配置交易时段表与交易日历，写法同 `run_backtest(sessions=, trading_calendar=)`。低层 `Engine`（含 `use_simple_market()`）同样按时段表撮合，不再隐含全天可交易：不调用时中国时区按资产类型取默认时段表；不受时段约束请传 `sessions={"default": "ALWAYS_OPEN"}`。
*   `session_config`: 当前生效的 `(sessions, trading_calendar)`，随存档保存。
*   `trading_day_at(timestamp_ns) -> datetime.date`: 时刻所属交易日（收盘之后属下一交易日）。纯日历查询，不考虑实盘收盘宽限；只读，`run()` 前后都可调用；时刻超出 `trading_calendar` 覆盖范围时报 `ValueError`。
*   `current_trading_day` / `last_settled_trading_day`: 当前交易日 / 已完成日终结算的最后交易日，尚无时为 `None`。

**市场与费率配置:**

*   `use_simple_market()`: 启用简单市场（按比例佣金兼容入口）。
*   `use_simple_market_policy(type, value)`: 启用简单市场并显式设置佣金模式。
*   `use_china_market()`: 启用中国市场 (股票)。
*   `use_china_futures_market()`: 启用中国期货市场。
*   `set_stock_fee_rules(commission, stamp_tax, transfer_fee, min_commission)`: 设置股票费率。
*   `set_stock_fee_policy(type, value, stamp_tax, transfer_fee, min_commission)`: 设置股票佣金模式与费率。
*   `set_futures_fee_rules(commission_rate, commission_type=None)`: 设置期货费率；`commission_type` 取 `percent`（缺省，按成交额比例）、`fixed`（每笔固定金额）、`per_unit`（按手，元/手）。
*   `set_futures_fee_rules_by_prefix(symbol_prefix, commission_rate, commission_type=None)`: 设置期货品种前缀费率，`commission_type` 含义同上。
*   `set_fund_fee_rules(...)`: 设置基金费率。
*   `set_option_fee_rules(commission_per_contract, exchange_fee_per_contract, clearing_fee_per_contract, exercise_fee_per_contract, sell_open_exempt)`: 设置期权费率（元/张）。
*   `set_options_fee_rules_by_prefix(symbol_prefix, commission_per_contract, exchange_fee_per_contract, clearing_fee_per_contract, exercise_fee_per_contract, sell_open_exempt)`: 设置期权品种前缀费率。
*   `set_instrument_fee_override(symbol, commission_rate=None, min_commission=None, stamp_tax_rate=None, transfer_fee_rate=None)`: 设置单个标的的费用覆盖，未传的项沿用市场配置。
*   `set_slippage(type, value)`: 设置滑点（`fixed`、`percent`、`ticks` 或 `zero`；`ticks` 按各标的的 `tick_size` 换算）。
*   `set_volume_limit(limit)`: 设置成交量限制 (如 0.1 表示不超过 Bar 成交量的 10%)。

命名约定说明：

*   期货费率接口统一使用复数命名 `set_futures_fee_rules*`。
*   旧单数命名 `set_future_fee_rules*` 已移除，不再对外暴露。

### `akquant.DataFeed`

`DataFeed` 是引擎内部的事件数据源封装，适合在你希望显式控制“数据如何进入引擎”时直接使用。

**构造与工厂方法:**

*   `DataFeed()`: 创建一个空的历史数据源。
*   `DataFeed.from_csv(path, symbol)`: 直接从 CSV 文件创建数据源；适合由 Rust 侧按行读取并驱动事件流。
*   `DataFeed.create_live()`: 创建实时数据源，适合供 gateway / 行情推送场景写入事件。

**写入方法:**

*   `add_bar(bar)`: 向数据源追加单个 `Bar`。
*   `add_bars(bars)`: 向数据源批量追加 `Bar` 列表。
*   `add_tick(tick)`: 向实时数据源追加单个 `Tick`。
*   `add_arrays(timestamps, opens, highs, lows, closes, volumes, symbol)`: 通过数组快速批量构建 `Bar` 并注入数据源；可选 `interval_starts=` 传区间起点列。
*   `add_trading_day_hint(timestamp_ns, trading_day, source)`: 推送行情源报告的交易日（仅实盘数据源，回测数据源上调用抛 `RuntimeError`），与行情同序进入引擎。传了 `trading_calendar=` 时不一致只告警；未传时在所涉交易日开日前按它修正缺省日历（内置交易所日历或工作日）。replay 回放可用 `gateway_options={"trading_day_hints": [(ts_ns, date), ...]}` 模拟。
*   `add_forming_bar(bar)`: 推送一根未收盘的 K 线（仅实盘数据源，回测数据源上调用抛 `RuntimeError`）。只用于给声明了 `intrabar=True` 的基础周期指标试算临时值，不触发 `on_bar`、不撮合、不进历史。`bar.timestamp` 须等于这一桶将来收盘 bar 的时间戳，且该标的此前的收盘 bar 须都已 `add_bar`。
*   `sort()`: 对当前历史数据源按事件时间排序。

**使用边界:**

*   若你只是做普通回测，优先使用 `run_backtest(data=...)`，直接传 `DataFrame`、`List[Bar]` 或 `DataFeedAdapter` 即可。
*   若你需要复用同一数据源对象、显式切换历史/实时模式，或直接接入 `Engine.add_data(feed)`，则使用 `DataFeed` 更合适。
*   `from_csv(...)` / `add_arrays(...)` 中如果遇到非法浮点值，Rust 侧会记录 warning，并通过 AKQuant 的 Python `logging` 体系输出，例如 `akquant.data.client`、`akquant.data.batch`。

### `akquant.SessionResolver` {: #akquant-session-resolver }

交易时段解析器，与引擎同一套规则：把时间点或 bar 区间解析为 `(交易日, 时段)`。适合在策略外做时段、交易日计算（如自建数据预处理）。

```python
SessionResolver(
    sessions: Optional[Mapping[str, Union[str, Sequence[Sequence[str]]]]] = None,
    trading_calendar: Optional[List[datetime.date]] = None,
    timezone: str = "Asia/Shanghai",
)
```

*   `sessions` / `trading_calendar`：同 `run_backtest`；未匹配前缀时按资产类型取默认（股票/基金 `CN_STOCK`、期货 `CN_FUTURES_DAY`、期权 `CN_OPTION`、其他 `ALWAYS_OPEN`）。
*   `resolve_instant(symbol, timestamp, asset_type=None) -> (date, TradingSession)`：解析时间点（tick）。
*   `resolve_bar(symbol, timestamp, interval_start=None, asset_type=None) -> (date, TradingSession)`：解析 bar 区间 `(interval_start, timestamp]`；`interval_start` 为 `None` 时按时间戳前 1ns。
*   `day_bounds(symbol, trading_day, asset_type=None) -> (start_ns, end_ns)`：交易日窗口（第一个时段开始、最后一个时段结束）。
*   `trading_blocks(symbol, trading_day, asset_type=None)`：交易块 `[(起点, 终点), ...]`（首尾相接的非休市、非闭市时段合并成的连续区间，如 A 股为 09:15～11:30 与 13:00～15:00）；`block_at(symbol, timestamp, asset_type=None)` 返回时刻所在交易块。
*   `set_active([(symbol, asset_type), ...])`：登记在用标的，会话级收盘取它们时段表收盘的最大值；`set_option_underlyings({期权: 标的})`：标的为已登记期货的期权跟随期货时段表。
*   `session_day_end(trading_day)`、`session_trading_day(timestamp)`、`is_session_day(day)`、`next_session_day(day)`：会话级收盘时刻、时刻所属交易日（夜盘属下一交易日）、是否交易日、下一交易日。
*   `templates()`（静态方法）：内置模板名；`uses_fallback_calendar`：是否在用缺省日历（未传 `trading_calendar`）；`uses_all_days_fallback`：未传日历且在用时段表全为每天交易的表（如 `ALWAYS_OPEN`），此时周末也算交易日。
*   时刻一律为 UTC 纳秒。

```python
import pandas as pd

import akquant as aq

resolver = aq.SessionResolver(sessions={"rb": "CN_FUTURES_NIGHT_23"})
ts = pd.Timestamp("2024-01-05 21:30", tz="Asia/Shanghai").value  # 周五夜盘
day, session = resolver.resolve_instant("rb2405", ts, aq.AssetType.Futures)
print(day, session)  # 2024-01-08 TradingSession.Continuous（属下周一）
```

### `akquant.WindowAggregator` {: #akquant-window-aggregator }

单周期窗口聚合器：把基础 bar 流聚合成 `freq` 周期的窗口 bar，规则与引擎 `subscribe_bars` 相同（日内窗口按交易日与交易块切分、标签不超过块结束；日线窗口按交易日切分、标签为交易日收盘；周线 `"1w"`、月线 `"1mon"` 窗口按交易日所在的自然周、自然月分组、标签为该周、月最后一个交易日收盘）。适合在引擎之外复用同一套聚合口径。

```python
WindowAggregator(
    freq: str,
    session_windows: Optional[List[Tuple[str, str]]] = None,
    base_interval_min: Optional[int] = None,
    resolver: Optional[SessionResolver] = None,
    timezone: Optional[str] = None,
    asset_types: Optional[Dict[str, AssetType]] = None,
)
```

*   `freq`：窗口周期，`"Nmin"` / `"Nh"` / `"1d"` / `"1w"` / `"1mon"`。
*   `session_windows`：手写本地交易时段，给定则覆盖时段表；一般不需要传。
*   `base_interval_min`：基础 bar 周期（分钟），给定时按 bar 区间即时闭合。
*   `resolver` / `timezone`：不传 `resolver` 时按 `timezone`（缺省 `"Asia/Shanghai"`）新建默认解析器；两者时区不一致时报错。
*   `asset_types`：品种 → 资产类型；也可用 `set_asset_type(symbol, asset_type)` 逐个设置。
*   `update(bar) -> List[Bar]`：喂入一根基础 bar，返回本次闭合的窗口 bar；`flush()` 闭合全部在形成窗口；`current(symbol)` 查看在形成窗口。
*   `update_arrays(...)`：批量喂入单品种基础 bar 列，返回 `(窗口 bar 列表, 行→窗口下标)`；`flush=True` 时会闭合本聚合器里所有品种的在形成窗口，与 `update()` 混用时请对本品种单独建聚合器。
*   bar 落在品种时段表全部交易块之外时（如期货误用股票时段表），每个品种告警一次。

### `akquant.gateway` 自定义 Broker 注册

可通过注册表机制按名称接入自定义 broker，而无需修改内置工厂分支。

**注册表 API:**

*   `register_broker(name, builder)`: 注册 broker 构建函数。
*   `unregister_broker(name)`: 取消注册 broker。
*   `get_broker_builder(name)`: 查询 broker 构建函数。
*   `list_registered_brokers()`: 获取当前已注册 broker 列表。

**Builder 签名:**

```python
def builder(
    feed: DataFeed,
    symbols: Sequence[str],
    use_aggregator: bool,
    **kwargs: Any,
) -> GatewayBundle:
    ...
```

**示例:**

```python
from akquant import DataFeed
from akquant.gateway import create_gateway_bundle, register_broker

register_broker("demo", demo_builder)
bundle = create_gateway_bundle(
    broker="demo",
    feed=DataFeed(),
    symbols=["000001.SZ"],
)
```

### 行情源与交易源分开指定 {: #mixed-market-trader-broker }

`GatewayBundle` 的 `market_gateway` 与 `trader_gateway` 是两个独立可选字段，因此
一个 broker 可以只提供其中一侧：`replay` 只有行情（`trader_gateway=None`，不能
下单），而某些券商/柜台插件只有交易通道（`market_gateway=None`，收不到行情）。

`create_gateway_bundle` 与 `run_live` 支持把两侧分开指定：

两种模式，二选一：

*   **单 broker**：只传 `broker`，由它同时提供行情与交易两侧（原语义，不变）。
*   **分开指定**：同时传 `market_broker` 与 `trader_broker`，各供一侧；此时
    `broker` **完全不参与构建**。

```python
run_live(
    strategy_cls=MyStrategy,
    instruments=instruments,
    market_broker="replay",   # 行情源
    trader_broker="demo",     # 交易源
    trading_mode="paper",
    gateway_options={"bars": bars},
)
```

**只传其中一个会报错**，要求把另一侧也写明。这是刻意的设计：如果让 `broker` 去
兼任缺失的那一侧，它就一词双义了——读 `broker='middleware', market_broker='replay'` 时，
你必须先知道「middleware 只有交易通道」才能推断出 `broker` 在这里指交易源，而参数名本身
没有表达这件事。两侧都写明则无需这层推断。

要点：

*   `gateway_options` 会**同时**传给两个 builder，两侧所需参数放在同一个 dict 里即可。
*   两侧同名时只构建一次（builder 可能连柜台、起线程，构建两次有副作用）。
*   `metadata` 会记录 `market_broker` / `trader_broker` 便于排障；行情侧声明的
    会话级信息（如 `replay` 的 `bounded_event_total`）不会因分开指定而丢失。
*   未注册的名字会报错并点名具体参数（`market_broker must be one of: ...`），
    而不是静默缺失某一侧通道。

## 4. 交易对象 (Trading Objects)

### `akquant.Instrument`

交易标的合约定义（回测底层与 `run_live(instruments=[...])` 使用；多数场景由 `InstrumentConfig` 解析生成）。

```python
Instrument(
    symbol="600000.SH",
    asset_type=AssetType.Stock,
    multiplier=1.0,
    margin_ratio=1.0,
    tick_size=0.01,
    lot_size=100,
    ...
    market=None,                 # "CN" / "HK" / "US" / "OTHER"
    board=None,                  # "main" / "star" / "chinext" / "bse" / "fund" / "bond" / "other"
    enforce_tick_size=None,      # None 表示 True
    enforce_lot_size=None,       # None 表示 True
    enforce_price_limit=None,    # None 表示 True
)
```

只读属性：

*   `board`：板块；构造时去除首尾空白并转小写，空串视为 `None`。
*   `enforce_tick_size` / `enforce_lot_size` / `enforce_price_limit`：撮合层实际读取的品种级校验开关（默认均为 `True`）；构造参数传 `None` 等同 `True`，显式 `False` 表示关闭该品种对应校验（仍受运行级 `MarketRulesConfig.enforce_*` 上限约束）。
*   其余常用只读属性：`symbol` / `asset_type` / `multiplier` / `margin_ratio` / `tick_size` / `lot_size` / `min_quantity` / `quantity_step` / `sellable_after_days` / `sellable_after_days_explicit` / `market`。

方法：

*   `with_sellable_after_days(sellable_after_days) -> Instrument`：返回带已解析 T+N 规则的副本（不修改原对象，仅股票/基金生效）。
*   `with_validation_flags(tick_size, lot_size, price_limit, board) -> Instrument`：返回带已解析校验开关与板块的副本（不修改原对象）；`board` 可传 `None`，与构造函数同样归一化，空白视为 `None`。

### `akquant.Order`

*   `id`: 订单 ID。
*   `symbol`: 标的代码。
*   `side`: `OrderSide.Buy` / `OrderSide.Sell`。
*   `order_type`: `OrderType.Market` / `OrderType.Limit` / `StopMarket` 等。
*   `status`: `OrderStatus.New` / `Filled` / `Cancelled` 等。
*   `quantity` / `filled_quantity`: 委托/成交数量。
*   `price`: 委托价格。
*   `average_filled_price`: 成交均价。
*   `trigger_price`: 触发价格。
*   `time_in_force`: 有效期 (`GTC`, `IOC`, `FOK`, `Day`)。回测里 `IOC` 在第一根可撮合的 bar 上成交能成交的部分、剩余撤销；`FOK` 成交不完则整笔撤销、不产生成交。二者只在开了 `volume_limit_pct` 量限或价格未到时才会与 `GTC` 表现不同。
*   `created_at` / `updated_at`: 时间戳。
*   `tag`: 标签。
*   `reject_reason`: 拒绝原因。

### `akquant.Trade`

单次成交记录（一个订单可能对应多次成交）。

*   `id`: 成交 ID。
*   `order_id`: 对应订单 ID。
*   `symbol`: 标的代码。
*   `side`: 方向。
*   `quantity`: 成交数量。
*   `price`: 成交价格。
*   `commission`: 手续费。
*   `timestamp`: 成交时间。

### `akquant.ClosedTrade`

已平仓交易记录（开仓+平仓的完整周期）。

*   `entry_time` / `exit_time`: 开/平仓时间。
*   `entry_price` / `exit_price`: 开/平仓价格。
*   `quantity`: 数量。
*   `pnl`: 盈亏金额。
*   `return_pct`: 收益率。
*   `duration`: 持仓时间。
*   `mae` / `mfe`: 最大不利/有利变动。

## 5. 投资组合与风控 (Portfolio & Risk)

### `akquant.RiskConfig`

风控配置。

```python
@dataclass
class RiskConfig:
    active: bool = True
    check_cash: bool = True
    safety_margin: float = 0.0001
    max_order_size: Optional[float] = None
    max_order_value: Optional[float] = None
    max_position_size: Optional[float] = None
    restricted_list: Optional[List[str]] = None
    max_position_pct: Optional[float] = None
    sector_concentration: Optional[Union[float, tuple]] = None
    max_account_drawdown: Optional[float] = None
    max_daily_loss: Optional[float] = None
    stop_loss_threshold: Optional[float] = None
    account_mode: str = "cash"
    enable_short_sell: bool = False
    initial_margin_ratio: float = 1.0
    maintenance_margin_ratio: float = 0.3
    financing_rate_annual: float = 0.08
    borrow_rate_annual: float = 0.10
    allow_force_liquidation: bool = True
    liquidation_priority: str = "short_first"
    option_portfolio_margin: bool = False
```

账户级字段说明：

*   `max_account_drawdown`: 最大回撤阈值（0~1 小数）。以历史权益峰值为基准，当前权益回撤超过阈值后，新的下单请求会被拒绝。
*   `max_daily_loss`: 单日亏损阈值（0~1 小数）。以当日首次风控检查时的权益为基准，当日亏损超过阈值后，新的下单请求会被拒绝。
*   `stop_loss_threshold`: 账户净值止损阈值（0~1 小数）。当当前权益低于“规则首次生效时权益 × 阈值”后，新的下单请求会被拒绝。

这三条规则以及持仓占比（`max_position_pct`）、总杠杆、行业集中度规则有两点共同约定：

*   **权益口径**：与 `get_account()["equity"]` 一致。现金账户是“现金 + 持仓市值”；保证金账户（`account_mode="margin"`）里期货持仓只计浮动盈亏，不计名义市值——开期货仓只占保证金，不会让权益变大或变小。
*   **触发后只拒会增加风险的委托，减仓单放行**：方向与现有持仓相反、数量不超过持仓的委托（平多、平空、部分减仓）照常通过，否则规则一触发仓位就平不掉。超过持仓的反手单会被拆成平仓腿和开仓腿，平仓腿放行，开仓腿被拒。规则本身不会自动平仓，需要策略在 `on_reject` 或后续回调里自行减仓。

资金校验字段说明：

*   `option_portfolio_margin`: 期权组合保证金开关，默认 `False`。开启后账户保证金占用、下单前校验与挂单冻结三处统一按组合口径计算：同标的同到期日的认购牛市价差、认沽熊市价差、认购熊市价差、认沽牛市价差、跨式空头、宽跨式空头（ETF 期权及中金所股指期权适用）按交易所组合公式合并占用，多头腿始终按权利金市值计入，未配对空头仍按单腿模型；挂单按委托价参与组合识别。缺省关闭时与单腿口完全一致。
*   `check_cash`: 是否启用资金/保证金校验，默认 `True`。它**同时**控制提交时与成交时两道闸门（股票、期货、期权一律适用）。设为 `False` 即允许账户透支（现金/保证金可以为负），以便回测跑到底；它只影响下单时的校验，**不会**关闭两融账户的日终强制平仓（那由 `allow_force_liquidation` 独立控制）。
*   校验的量是 `max(保证金占用变化量 + 费用, 0)`，其中变化量是**带符号**的：
    *   **开仓/加仓**变化量为正，需要现金预付。
    *   **减仓/平仓**会释放保证金，变化量为负，先抵掉自己的费用——因此**卖单不需要预先持有现金**，与 A 股"卖出费用从成交款净额扣除"的规则一致。满仓后只剩几十元现金时，全量卖单照常成交。
    *   仅当卖出所得连费用都盖不住时（如持 100 股 0.01 元的股票），该值仍为正并照常验资；放过它等于让现金透支，而透支只有 `check_cash=False` 才允许。
*   期权买入开仓（权利方）的占用就是全额权利金，与现金账户里的股票买入同一口径：所需资金 = 权利金 × 合约乘数 × 数量 + 手续费，可用资金不够即拒单，带缩量标记的单缩到买得起的最大张数；保证金账户里也按全额，不按股票的初始保证金率放大。持有期权多头后可用资金已扣掉付出的权利金，挂着的期权买单冻结 委托价 × 合约乘数 × 数量。卖出开仓（义务方）按期权保证金模型计算；买入平仓释放卖方保证金，不需要另备资金。
*   `safety_margin`: 提交时闸门的安全垫（默认 `0.0001`），按 `(1 - safety_margin)` 折减可用资金，用于吸收"提交时用预估价、成交时用真实价"的偏差。成交时闸门不留安全垫。
*   提交时闸门用**参考价**估算：限价单用限价，市价单用最新价。`fill_policy=NextOpen()` 时最新价就是上一根的收盘价，而真实成交价是下一根的开盘价，所以次日低开（开盘价低于前收盘）乃至平开时，按开盘价算好的满仓市价买单会在提交时被拒——参考价高于成交价，可用资金还要扣掉安全垫（拒单原因 `Insufficient margin`，其中 `Required = 数量 × 参考价 + 佣金`，`Available = 可用资金 × (1 − safety_margin)`）。成交时闸门再按真实成交价校验一次，不留安全垫。规避办法：用限价单，限价按你能接受的最高价给；或 `buy(symbol, quantity=None)` 交给仓位管理器按可用资金计算数量，资金不足时引擎会自动缩到买得起的整手数（提交时与成交时都会缩；显式给 `quantity` 的买单不缩量）；或用 `order_target_value` / `order_target_percent` / `rebalance_weights`，它们的买入单同样自动缩量，满仓调仓不会被整单拒掉；或者按 `参考价 × (1 + 预留比例)` 自己计算数量。

这些拒单原因会体现在 `orders_df.reject_reason` 字段中。成交时闸门产生的拒单，原因里会带 `at execution` 标记。订单此前已部分成交（如开了 `volume_limit_pct` 跨多根 bar 成交）时，成交时被拒的只是剩余部分：状态为 `cancelled`，`filled_quantity` 与 `avg_price` 保留已成交部分，原因仍写在 `reject_reason`。

### 下单前检查：`pre_trade_checks` 与 `akquant.PreTradeOrder` {: #pre-trade-checks }

在委托进入内置风控之前插入自己的检查（单笔数量上限、报单频率、自成交、开仓次数等）。一条检查是一个可调用对象，经 `run_backtest(pre_trade_checks=[...])` 或 `run_live(pre_trade_checks=[...])` 注册，回测、模拟盘、实盘柜台三种运行方式走同一套逻辑。

```python
from typing import Optional

import pandas as pd
from akquant import PreTradeOrder, Strategy, run_backtest


def max_order_quantity(order: PreTradeOrder, strategy: Strategy) -> Optional[str]:
    """单笔不超过 500 股: 返回 None 放行, 返回字符串拒单(字符串即原因)."""
    if order.quantity > 500:
        return f"单笔 {order.quantity:g} 股, 超过 500 股上限"
    return None


class Demo(Strategy):
    def on_bar(self, bar):
        if self.get_position(bar.symbol) == 0 and not self.get_open_orders(bar.symbol):
            self.buy(bar.symbol, 300)  # 放行
            self.buy(bar.symbol, 1000)  # 被 max_order_quantity 拒掉

    def on_reject(self, order):
        print("拒单:", order.reject_reason)


dates = pd.date_range("2024-01-02", periods=5, freq="B")
data = pd.DataFrame(
    {
        "date": dates,
        "open": 10.0,
        "high": 10.2,
        "low": 9.8,
        "close": 10.0,
        "volume": 1_000_000.0,
        "symbol": "600000.SH",
    }
)
result = run_backtest(
    strategy=Demo,
    data=data,
    symbols="600000.SH",
    pre_trade_checks=[max_order_quantity],
    show_progress=False,
)
print(result.orders_df[["status", "quantity", "reject_reason"]])
```

**检查的签名**：`check(order, strategy) -> Optional[str]`。

*   `order` 是只读的 `PreTradeOrder`（冻结的 dataclass，改字段抛异常）。**检查不能修改委托**，只能放行或拒绝；想把数量缩到限额内，请在 sizer 或策略里做。
*   `strategy` 是下单的那个策略实例，可以用它的公开接口读持仓、资金、指标与在途委托（如 `strategy.get_position(order.symbol)`、`strategy.get_open_orders()`）。
*   返回 `None` 放行；返回字符串拒单，委托的 `reject_reason` 为 `"<检查名>: <返回的字符串>"`，检查名取函数名（可调用对象取类名）。

**`PreTradeOrder` 的字段**：

| 字段 | 含义 |
| :--- | :--- |
| `symbol` | 标的代码 |
| `side` | `"buy"` 或 `"sell"` |
| `quantity` | 已定出的数量（正数）。下单时没给数量的：买入是 sizer 算出的值；卖出在回测与模拟盘取当前持仓，实盘柜台取可用持仓 |
| `price` | 下单时给出的限价；没给（市价单、不带限价的止损单）为 `None` |
| `reference_price` | 参考价：给了限价即 `price`，否则取该标的最新价；还没有收到过行情时为 `None` |
| `order_type` | `"market"` / `"limit"` / `"stop_market"` / `"stop_limit"` / `"stop_trail"` / `"stop_trail_limit"` |
| `position_effect` | `"auto"` / `"open"` / `"close"` / `"close_today"` / `"close_yesterday"` |
| `reduce_only` | 是否只减仓 |
| `tag` | 订单标签，没给时为空字符串 |
| `owner_strategy_id` | 下单策略的 id：单策略为 `"_default"` 或显式传入的 `strategy_id`，多槽位为各自的槽位 id |

**执行时机与顺序**：

*   在数量已经定出、还没有拆成开平腿的那一刻执行，按用户提交的那一笔逻辑委托检查一次：一笔会拆成“平仓 + 开仓”两条腿的反手单，检查看到的是一笔、数量是整笔（被拒时委托表里也只有一行）。`buy` / `sell` / `short` / `cover` / `submit_order` / `order_target*` / `close_position` / `rebalance_*` 以及 `place_bracket` 的进场单都经过检查。
*   按列表顺序执行，第一条拒单即停，后面的检查不再执行。
*   自定义检查先于策略级限额（`strategy_max_*`）与内置风控规则；被自定义检查拒掉的委托不再进入它们，放行的委托照常接受它们的检查。
*   成交方式不影响检查时机：下一根开盘成交的委托、`simulate_ticks` 下 `on_tick` 里的委托，都在提交时检查。
*   不传或传空列表时没有任何检查，行为与结果同未使用本功能时完全一致。

**拒单的呈现**（与内置风控拒单相同）：

| 运行方式 | 委托 | 回调 | 下单返回值 |
| :--- | :--- | :--- | :--- |
| 回测、模拟盘 | 进入委托表，状态 Rejected，`reject_reason` 为拒单原因；发 `risk` 流事件；整笔登记一条，不拆腿 | `on_order`（New）、`on_order`（Rejected）、`on_reject` | `buy` / `sell` / `submit_order` 返回带该订单号的回执；`order_target*` 返回该订单号 |
| 实盘柜台（`broker_live`） | 不向柜台报单；写入委托审计日志 | `on_order`（Rejected）、`on_reject` | 空回执，`failure="rejected"`；`order_target*` 返回 `None` |

**检查出错时**（抛异常，或返回值不是 `None` / 字符串）：

*   回测：异常原样抛出（返回值类型不对抛 `TypeError`），回测终止——配置或代码错误应当尽早暴露。策略把 `error_mode` 设为 `"continue"` 时，回调里的异常按该设置处理，这笔委托不会下出去。
*   模拟盘与实盘柜台：会话不终止，该笔委托按拒单处理，原因形如 `"<检查名>: 检查出错 (ZeroDivisionError: ...)"`，并记一条带堆栈的 ERROR 日志——宁可不下单，也不在检查失效时放行。

**不经过检查的委托**（三种运行方式相同，另有说明的除外）：

*   `place_bracket` 的止损止盈子单：回测与模拟盘里由引擎在进场成交后生成，实盘柜台下由框架在进场成交后代为提交，都不经过检查。进场单经过检查。
*   强制平仓、到期处理（回测与模拟盘里由引擎生成）。
*   实盘柜台下本地止损单触发后转报柜台的那一笔：止损单本身在提交时已经检查过（见下），触发后的转报不再检查。
*   模拟盘（`paper`）下经外部信号通道（`SignalPort`）直接送进引擎的委托。`broker_live` 下外部信号经柜台报单的那条路径会经过检查：检查在信号线程里调用，拿到的 `strategy` 是信号通道报单所用的那个策略实例（单策略会话里即主策略）；`order_type` 按信号给出的类型报告，信号没写时为 `"market"`（即使带了价格，也不按价格推断）。
*   撤单。

**止损单**（带 `trigger_price` 的委托、追踪止损）：三种运行方式都在**提交时**检查一次，检查看到的是止损单本身（`order_type` 为 `"stop_market"` / `"stop_limit"` 等，`price` 为下单时给的限价）；触发之后不再检查。实盘柜台下止损单登记在本地、触发后才报给柜台：提交时被拒则不登记，策略收到一次 `on_order` + `on_reject`，回执为空且 `failure="rejected"`。

**减仓、平仓委托同样经过检查**：

*   检查对所有方向一视同仁，`close_position`、卖出平仓、买入平空都会被检查；被拒则仓位平不掉。限制开仓的检查应当自行放行减仓单，例如先读 `strategy.get_position(order.symbol)`：卖出且持有多头、买入且持有空头时返回 `None`（`position_effect` 为 `"auto"` 时看不出开平，要靠持仓判断）。
*   `close_position` / `order_target*(…, 0)` 把仓位平到 0 之前会先撤该标的的 bracket 止损止盈子单。有检查时先检查这笔平仓委托：被拒则子单不撤、仍然保护着持仓；通过后才撤子单并下单，这笔委托只检查一次。

**写检查时要注意**：

*   检查应当无状态。同一个检查对象会被本次运行的全部策略（含各槽位）共用；`run_grid_search` / `run_walk_forward` 单进程时还会被各次回测共用，多进程时每个进程各有一份副本。确实需要计数的，按 `order.owner_strategy_id` 自行区分，并留意上述共用范围。
*   检查在下单的调用栈里同步执行，耗时直接计入下单耗时；检查里不要再下单。实盘柜台下外部信号的委托在信号线程里调用检查，带状态的检查要自己保证线程安全。
*   这是运行入口注入的检查，针对的是经策略公开下单接口（`buy` / `sell` / `submit_order` / `order_target*` 等）提交的委托；它不是防范策略代码本身的安全边界，策略代码绕过公开接口时不受约束。
*   写明 `order_type="Market"` 又给了 `price` 的委托，检查看到的 `order_type` 是 `"market"`、`price` 是给出的价格（各运行方式相同）；策略下单没写 `order_type` 时按是否给了 `price` / `trigger_price` 推断（外部信号的委托例外，见上）。

**其他**：

*   同一次回调里，被拒的委托在回调返回之前仍计入在途量（与内置风控拒单相同）：紧接着调用的 `order_target*` 会把它当作在途量。需要在同一次回调里补单的，请在 `on_reject` 或下一次回调里处理。
*   检查列表属于“这一次运行”：不入存档，运行结束后也不留在策略实例上。`run_from_checkpoint` 续跑时需重新传入 `pre_trade_checks`，不传则续跑段没有检查。`run_grid_search` / `run_walk_forward` 经 `**kwargs` 原样转给每一次回测；多进程（`max_workers > 1`）时检查必须可 pickle（模块级函数，不能是 lambda 或闭包），否则在派发任务之前抛 `TypeError`。
*   用 lambda 写的检查在拒单原因里的名字是 `<lambda>`，建议用具名函数。

### 期权读取与定价：`self.option` {: #strategy-option }

`self.option` 是策略上的期权入口，首次访问时才创建，不访问时不逐笔写盘口。除合约与持仓读取外，还提供隐含波动率、Greeks、选合约与 Delta 对冲；回测、模拟盘、实盘柜台三种运行方式口径一致。

定价以远期价格为输入：标的在登记表里且资产类型为 `"FUTURES"` 时（商品期权）取标的期货最新价；股指、ETF 期权按同一到期的认购、认沽价格用平价关系反推，每个到期日单独反推。期限按当前行情时间到到期日 15:00、自然日 365 天计；时间不带时区时按 UTC 处理。配置项放在 `self.option` 上，可在 `on_start` 或任意回调里设置，只影响后续调用；切换配置后缓存失效：

*   `self.option.rate`：无风险利率（连续复利，年化；须为有限数），默认 0.03。
*   `self.option.price_source`：`"last"`（默认，最新价）或 `"mid"`（买一卖一中间价；买一、卖一都为正且买一不高于卖一才计算；需要 tick 盘口，纯 K 线回测请用 `"last"`）。
*   `self.option.model`：`"black76"`（默认，欧式）或 `"baw"`（美式商品期权近似；逐合约在 Python 中计算，较慢）。
*   `self.option.refresh_interval`：整批计算的间隔（秒，按行情时间），默认 1 秒。间隔内首次调用时一次算出全部已登记标的的期权链并复用；设为 0 则每次按当前报价只算所需标的。

*   `option.expiries(underlying) -> List[int]`：该标的下已登记期权的到期日（YYYYMMDD），升序去重。
*   `option.contracts(underlying, expiry=None, option_type=None) -> List[InstrumentSnapshot]`：按标的列出已登记的期权合约，可按到期日、`"CALL"` / `"PUT"`（大小写不敏感）过滤；按到期日、行权价、认购在前排序。标的没有期权时返回空列表；`option_type` 取值非法抛 `ValueError`。标的代码按原样精确匹配（区分大小写、含后缀）。
*   `option.chain(underlying, expiry=None) -> pandas.DataFrame`：一行一个合约。原有列为 `symbol`、`option_type`、`strike`、`expiry`、`days_to_expiry`、`multiplier`、`last_price`、`position`、`projected_position`，在其后追加 `implied_vol`、`delta`、`gamma`、`vega`、`theta`。没有行情、`"mid"` 取不到中间价、已到期、价格不高于内在价值等算不出的合约，对应列为 NaN；单个合约的原因用 `greeks` 查看。
*   `option.greeks(symbol) -> Dict[str, float]`：返回 `delta`、`gamma`、`vega`、`theta`、`rho`、`price`、`implied_vol`。`price` 是定价用的价格（取价方式见 `price_source`），Greeks 为原始偏导数，口径同 `akquant.option.black76_greeks`。算不出时抛 `ValueError`，信息为 `<合约代码>: <原因>`。
*   `option.select(underlying, expiry, delta=None, atm=None, option_type=None) -> InstrumentSnapshot`：`delta` 与 `atm` 必须且只能给一个。按目标 Delta 取实际 Delta 相差绝对值最小的合约；或按平值档位：`atm=0` 取行权价最接近远期的档位，`atm=1` / `atm=-1` 取高 / 低一行权价的档位。同一行权价同时有认购、认沽时返回认购；`option_type` 可限定只看 `"CALL"` 或 `"PUT"`。
*   `option.portfolio_greeks(underlying=None) -> Dict[str, float]`：返回 `delta`、`gamma`、`vega`、`theta`、`net_position_value`。`delta` 含期货持仓（数量 × 合约乘数）与期权持仓（数量 × 合约乘数 × 期权 delta）；`gamma` / `vega` / `theta` 只来自期权；`net_position_value` 是期权持仓的净市值（数量 × 合约乘数 × 定价用价格）。持仓取投影口径（含在途委托与本回调刚提交的委托）。给了 `underlying` 时只汇总该标的，不给时汇总全部期权与期货持仓；按标的汇总不含跨标的对冲（如 ETF 期权用股指期货），需要时用不带参数的汇总。任一期权算不出时抛 `ValueError`，报错列出前 5 个合约及其原因。
*   `option.hedge_delta(symbol, target_delta=0, hedge_symbol=None, hedge_ratio=None) -> int`：汇总该期权所在标的的期权持仓 Delta 与对冲标的现有持仓 Delta（均为投影口径），返回需要交易的数量（`lot_size` 的整数倍，负数为卖出）；`target_delta=0` 即对冲到 Delta 中性。`hedge_symbol` 默认用期权的 `underlying_symbol`；用报价单位不同的合约跨标的对冲（如 ETF 期权用股指期货）时必须给 `hedge_ratio`——对冲标的每变动 1.0 个报价单位时期权标的变动多少（如 510050.SH 约 2.5 元、IF 约 3900 点给约 0.00064），缺省时抛 `ValueError`；对冲标的未登记抛 `KeyError`。
*   `option.positions(underlying=None) -> Dict[str, float]`：当前持有的期权持仓（数量不为 0），可只看某个标的。
*   `option.days_to_expiry(symbol) -> int`：当前交易日到到期日的自然日数，已过期为负；回测按回测时间计算。合约未登记抛 `KeyError`，不是期权抛 `ValueError`。

同时可用 `Strategy.get_projected_position(symbol=None) -> float`：已结算持仓叠加在途委托与本次回调里刚提交的委托，读到的是“仓位最终会落在哪”，对股票、期货同样可用。

```python
from akquant import Strategy


class OptionChainDemo(Strategy):
    def on_start(self):
        self.option.rate = 0.02
        self.option.price_source = "last"

    def on_bar(self, bar):
        chain = self.option.chain("m2701", expiry=20240228)
        print(chain[["symbol", "implied_vol", "delta", "gamma", "vega", "theta"]])
        call = self.option.select("m2701", 20240228, atm=0)
        print(self.option.greeks(call.symbol))
        print(self.option.portfolio_greeks("m2701"))
        lots = self.option.hedge_delta(call.symbol)
        if lots > 0:
            self.buy("m2701", lots)
        elif lots < 0:
            self.short("m2701", -lots)
```

注意：

*   回测的 `on_start` 里登记表还是入口的预备快照，期权合约要到第一根行情回调才读得全；那时也还没有行情时间，`chain` 的五列与 `greeks` 都无法计算。
*   实盘的合约快照来自 `run_live(instruments=[...])`，期权的类型、行权价、到期日、标的都取自传入的 `Instrument`。合约快照每次现取；定价结果按 `refresh_interval` 缓存。

### 期权定价：`akquant.option` {: #option-pricing }

`akquant.option` 提供与策略无关的期权定价计算，策略内外都可以直接调用。定价一律以远期价格 `forward` 为输入：商品期权取标的期货价格；股指、ETF 期权用同一到期的认购、认沽价格按平价关系反推（`implied_forward`）。参数支持标量或可广播的数组，全部输入为标量时返回 `float`，否则返回 `ndarray`。`option_type` 接受 `"CALL"` / `"PUT"` / `"C"` / `"P"`（大小写不敏感），其他取值抛 `ValueError`。

*   `black76_price(forward, strike, t, rate, sigma, option_type)`：Black-76 欧式期权价格。`t` 为剩余期限（年），`rate` 为连续复利年化利率，`sigma` 为年化波动率（0.2 表示 20%）。`t<=0` 或 `sigma<=0` 时为贴现内在价值；任一输入为 NaN 时结果为 NaN。
*   `black76_greeks(forward, strike, t, rate, sigma, option_type) -> Dict[str, ...]`：返回 `delta`、`gamma`、`vega`、`theta`、`rho`，对远期价格求导，均为原始偏导数，不做按 1% 或按天的缩放：`vega` 是 σ 变化 1.0 的价格变化（按 1% 计请除以 100），`theta` 按自然时间流逝、单位为每年（按天计请除以 365）。`t<=0` 或 `sigma<=0` 时只给出到期时的 `delta`（实值为 ±贴现因子，否则为 0），其余为 0；任一输入为 NaN 时五个值都是 NaN。
*   `implied_vol(price, forward, strike, t, rate, option_type, model="black76", tol=1e-8, max_iter=100)`：由期权价格反推隐含波动率，在 `[1e-6, 5.0]` 内求解。以下情况返回 `nan`：`t<=0`、远期或行权价不为正、价格不是有限值、时间价值（价格减去波动率 1e-6 时的价格）不超过 `tol`、价格不低于波动率 500% 时的价格、`max_iter` 次内不收敛。`model="baw"` 时按美式近似反推。`max_iter` 必须是正整数，否则抛 `ValueError`。
*   `baw_price(forward, strike, t, rate, sigma, option_type)`：美式期货期权价格（Barone-Adesi-Whaley 近似），结果不低于同参数的 Black-76 价格与内在价值；`rate<=0` 时提前行权没有价值，等于 `max(Black-76 价格, 内在价值)`。BAW 是近似，相对高步数二叉树的偏差实测约在 -0.1% 到 +1.6%。**它在 Python 中逐合约计算，远慢于 Black-76**；`implied_vol(model="baw")` 还要对每个合约反复定价，数组较大时请先评估耗时。
*   `implied_forward(strikes, call_prices, put_prices, t, rate) -> float`：取认购、认沽价差绝对值最小的行权价 K，按 `F = K + exp(rate*t) * (C - P)` 反推远期。认购价或认沽价不大于 0 的行权价不参与选择；没有任何一对有效报价时抛 `ValueError`。
*   `year_fraction(start, end) -> float`：两个 `datetime` 之间的年化期限，按自然日 365 天计，不足 0 时取 0。naive 与 aware 的 `datetime` 不能混用。
*   `parse_option_symbol(symbol) -> Optional[OptionSymbol]`：解析期货交易所期权代码，覆盖大商所、郑商所、上期所、能源中心、广期所、中金所，如 `m2701-C-3100`、`SR701C5700`、`cu2612P94000`。返回 `OptionSymbol(underlying, option_type, strike)`，无法识别（ETF 期权的数字代码、期货代码等）返回 `None`。代码里不含到期日，到期日要取自合约信息。

Black-76 的价格、Greeks、隐含波动率在 Rust 中批量计算，计算期间释放 GIL，数组较长时多线程。

```python
import datetime as dt

from akquant.option import (
    black76_greeks,
    black76_price,
    implied_vol,
    parse_option_symbol,
    year_fraction,
)

t = year_fraction(dt.datetime(2026, 12, 1, 15), dt.datetime(2027, 1, 15, 15))
price = black76_price(3000.0, 3100.0, t, 0.02, 0.22, "CALL")
iv = implied_vol(price, 3000.0, 3100.0, t, 0.02, "CALL")
greeks = black76_greeks(3000.0, 3100.0, t, 0.02, iv, "CALL")
print(round(iv, 6), round(greeks["delta"], 4))
print(parse_option_symbol("m2701-C-3100"))
```

## 6. 结果分析 (Analysis)

### `akquant.BacktestResult`

回测结果对象。

**属性:**

*   `metrics_df`: 绩效指标表格 (Sharpe, Drawdown 等)。其中交易相关主字段包括 `closed_trade_count`、`execution_count`、`open_position_count`。
*   `trades_df`: 所有平仓交易记录表格。
*   `orders_df`: 所有委托记录表格。含 `position_effect`（开平语义）、`reduce_only`、`created_at_iso` / `updated_at_iso`（UTC ISO 串）。
*   `executions_df`: 所有成交流水表格（优先使用 Rust IPC/dict 快速导出）。含 `position_effect` 与 `timestamp_iso`；`raw_price` 是加滑点、涨跌停与 `bar_hl` 钳制之前的撮合基准价，`price - raw_price` 即这笔成交的滑点，自定义撮合器没有给出、交割与到期等成交为 NaN。

!!! tip "开平语义（`position_effect`）"
    取值为 `auto` / `open` / `close` / `close_today` / `close_yesterday`，与下单
    入参**同一套词表**，可直接用于筛选（如 `df[df.position_effect == "close_today"]`）。

    `buy()` / `sell()` 在默认的 `position_effect="auto"` 下会自动拆开平腿：反手
    时先出 `close` 腿再出 `open` 腿。这两列就是查看拆腿结果的地方——委托表在
    下单时即可见，成交表在成交后可见。
*   `positions_df`: 每日持仓详情。
*   `equity_curve`: 权益曲线 (List[Tuple[timestamp, value]])。
*   `cash_curve`: 现金曲线 (List[Tuple[timestamp, value]])。
*   `margin_curve`: 保证金曲线 (List[Tuple[timestamp, value]])。
*   `equity_curve_daily`: 日频权益曲线（按日末值聚合）。
*   `cash_curve_daily`: 日频现金曲线（按日末值聚合）。
*   `margin_curve_daily`: 日频保证金曲线（按日末值聚合）。
*   `trades`: `ClosedTrade` 对象列表。
*   `executions`: `Trade` 对象列表 (所有成交流水)。
*   `snapshots`: 每日 `PositionSnapshot` 列表。
*   `user_messages`: 用户消息明细表（`Strategy.notify`），列 `seq` / `ts` / `timestamp_ms` / `symbol` / `key` / `text` / `level` / `data` / `owner_strategy_id`，按会话内消息序号排序；`data` 是 JSON 串，没有随身字段时为空串。没有消息时是空表，列与有消息时一致：`seq` / `ts` / `timestamp_ms` 始终是 `Int64`，字符串列（`symbol` / `key` / `text` / `level` / `data` / `owner_strategy_id`）在空表里是 `object`。

*   `drawings`: 回测结束时仍存活的策略绘图对象列表（`list[dict]`，结构见[可视化指南](../guide/visualization.md#策略绘图与统计表)）。
*   `drawings_df()`: 绘图对象表格；`points` / `style` / `table` 保留为嵌套结构，不展开。`export_indicators()` 的导出带 `drawings`，`viz.review(include_drawings=True)`（默认开）在复盘页渲染。
*   `indicator_definitions`: 指标定义表，身份为 `(owner_strategy_id, indicator_key)`；最后一列 `freq` 是驱动周期，`None` 表示基础行情周期，否则是 `subscribe_bars` 的标签（如 `"1d"`）。
*   `viz.review(market_data, ..., indicator_freqs=None, indicator_filter=None)`: 交互式 K 线复盘页。`indicator_freqs` 只画驱动周期在该集合里的指标，元素是定义表的 `freq` 值：日线复盘传 `("1d",)`，只画基础周期指标传 `(None,)`，`()` 表示一条都不画；必须是序列，传裸字符串（`"1d"`）抛 `TypeError`。`indicator_filter` 是谓词，收到定义行 dict、返回是否画，两者同时给时都要满足。默认都不传，全部画。`akquant.lwc.plot_kline_review` / `build_review_payload` 有同名参数。

**分析方法:**

*   `exposure_df(freq="D")`: 组合暴露分解（净暴露、总暴露、杠杆）。
*   `attribution_df(by="symbol", use_net=True, top_n=None)`: 按 symbol/tag 做归因汇总。
*   `capacity_df(freq="D")`: 容量代理指标（订单数、成交率、换手）。
*   `benchmark_analysis(benchmark=None, curve_freq="raw")`: 返回结构化 benchmark analysis，可直接供前端/API 使用。
*   `export_benchmark_analysis(path, benchmark=None, format="json", curve_freq="raw")`: 将 benchmark analysis 导出为 JSON 或 parquet 产物。
*   `top_reject_reason_types(top_n=10)`: 按拒单类型聚合拒单统计，并附带一条示例明细。
*   `orders_by_strategy()`: 按 `owner_strategy_id` 聚合订单统计。
*   `executions_by_strategy()`: 按 `owner_strategy_id` 聚合成交流水统计。
*   `get_event_stats()`: 返回流式事件统计摘要（如 `processed_events`、`dropped_event_count`、`callback_error_count`、`backpressure_policy`、`stream_mode`）。
*   `report(..., curve_freq="D" | "raw")`: 生成 HTML 报告时，默认使用日频末值曲线，也可切回原始频率。

```python
orders_by_strategy = result.orders_by_strategy()
executions_by_strategy = result.executions_by_strategy()
benchmark_analysis = result.benchmark_analysis(
    benchmark=benchmark_returns,
    curve_freq="D",
)

# benchmark_analysis 常用字段:
# - schema_version, available, reason
# - benchmark.label
# - summary.total_excess / annual_excess / tracking_error (小数，需 ×100 展示为 %)
# - summary.information_ratio / beta (无量纲，不乘)
# - summary.alpha (小数，需 ×100 展示为 %)
# - series[*].date / strategy_return / benchmark_return / excess_return (小数)
# - series[*].strategy_cum_return / benchmark_cum_return / excess_cum_return (小数)

# 常用字段示例
# orders_by_strategy:
# - owner_strategy_id, order_count, filled_order_count,
#   ordered_quantity, filled_quantity, ordered_value, filled_value,
#   fill_rate_qty, fill_rate_value
#
# executions_by_strategy:
# - owner_strategy_id, execution_count, total_quantity,
#   total_notional, total_commission, avg_fill_price

event_stats = result.get_event_stats()
# 常见字段:
# - processed_events, dropped_event_count, callback_error_count,
#   backpressure_policy, stream_mode, reason
```

---

## 7. 数据输入与向量化 (Data I/O & Vectorized Compute)

### 7.1 `run_backtest` 的数据输入类型

`run_backtest(data=...)` 接受多种输入,内部统一归一化后进入引擎:

*   `pandas.DataFrame` / `Dict[str, pandas.DataFrame]`
*   `polars.DataFrame` / `polars.LazyFrame` / `pyarrow.Table`(一等输入,内部零成本转 pandas 路径;`polars` 为选装依赖,需 `pip install "akquant[factor]"`)
*   `List[Bar]`
*   `DataFeed`(含流式 `DataFeed.from_parquet`,见 7.3)/ `DataFeedAdapter`

### 7.2 `akquant.write_canonical_parquet`

```python
def write_canonical_parquet(source, path, *, symbol=None) -> Path: ...
```

将任意来源(pandas / polars / pyarrow / 路径 / `List[Bar]`)规范化并写出**可流式(out-of-core)读取**的 Parquet:列 `timestamp`(int64 纳秒 UTC)+ `open/high/low/close/volume`(float64)+ `symbol`(str),按 `timestamp` 升序、zstd 压缩。产物可由 `DataFeed.from_parquet` 有界内存流式读取。

### 7.3 `akquant.DataFeed.from_parquet`

```python
@staticmethod
def from_parquet(path, symbol=None, chunk_size=None) -> DataFeed: ...
```

从规范 Parquet 创建**有界内存(out-of-core)流式**数据源:数据按 `chunk_size` 行(默认 65536)分块从磁盘读取,回测峰值内存与数据总量无关。要求 Parquet 按 `timestamp` 升序;含 `symbol` 列即支持多标的。详见「数据准备与加载指南 · 2.6」。

### 7.4 向量化列计算 `akquant.vec_*`

在 `numpy` 数组上零拷贝、向量化的批量列计算原语(与逐点增量指标互补,适合整列一次性求值):

| 函数 | 说明 |
| :--- | :--- |
| `vec_sma(values, period)` | 简单移动平均 |
| `vec_ema(values, period)` | 指数移动平均 |
| `vec_wma(values, period)` | 加权移动平均 |
| `vec_rolling_sum/min/max(values, period)` | 滚动求和 / 最小 / 最大 |
| `vec_rolling_std(values, period)` | 滚动样本标准差(ddof=1) |
| `vec_zscore(values, period)` | 滚动 z-score |
| `vec_returns(values)` / `vec_log_returns(values)` | 简单 / 对数收益率 |
| `vec_cumsum(values)` | 累积求和 |

语义与 pandas 对齐(NaN 位置一致、`rolling_std` 为样本标准差)。

```python
import numpy as np
import akquant as aq

close = np.array([10.0, 11.0, 12.0, 11.0, 13.0])
ma = aq.vec_sma(close, 3)     # 前 period-1 个为 NaN
z = aq.vec_zscore(close, 3)
```
