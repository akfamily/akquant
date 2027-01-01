# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **策略逐 bar 簿记状态移入 Rust**：`Strategy` 的持仓 bar 计数、上一根持仓方向、per-symbol warmup 计数与全局 bar 计数改由 Rust 对象 `_StrategyBookkeeping` 维护，`on_bar_event` 每根 bar 少做多次 Python 字典读写与属性查找。`_hold_bars` / `_last_position_signs` / `_symbol_bar_counts` 保留为只读快照属性（每次读取返回副本，修改副本不影响簿记），`_bar_count` 仍可读写；pickle 存档格式不变，新旧存档互相可读。

## [0.4.42] - 2026-12-31

### Added

- **`run_live` paper 对齐回测执行开关**：paper 会话现支持 `StrategyConfig.round_fill_price`（滑点后成交价按标的 `tick_size` 向不利方向取整，默认关）、`Instrument(volume_limit_pct=..., round_fill_price=...)` 逐品种覆盖（与回测 `InstrumentConfig` 同名字段同口径）与 `MarketRulesConfig.state_provider_execution_check`（paper 撮合在每根 bar 撮合前按该 bar 时间戳调用 `state_provider`，不可交易的 bar 不撮合在途订单，订单保留并按原 TIF 处理，默认关）。执行开关与逐品种覆盖由新增的 `akquant.execution_switches` 模块统一下发，回测、续跑与实盘 paper 共用；`Instrument` 新增 `round_fill_price` / `volume_limit_pct` 可选字段（不入引擎存档），撮合层新增逐 bar 交易状态复核回调。

### Changed

- **回测与续跑共用执行配置解析**：`_engine_fee_setup` 新增 `_derive_market_model_flags` 与 `_apply_runtime_fee_config`（选市场 → 股票费率 → 全局费率 → 滑点 → 执行开关），`run_backtest` 与 `run_from_checkpoint` 改为调用同一函数。对外行为不变。
- **CI clippy 启用 `-D clippy::unwrap_used` 门禁**：新增 `clippy.toml` 放行测试代码的 `unwrap` / `expect`（`allow-unwrap-in-tests` / `allow-expect-in-tests`）；生产代码 48 处裸 `unwrap` 改为带原因的 `expect` 或 `?`，并修正 `Instrument` 校验中的 `collapsible_if`。

## [0.4.41] - 2026-12-31

### Added

- **滑点后按 tick 取整（#558）**：`StrategyConfig.round_fill_price`（缺省 `False`）开启后，百分比滑点算出的成交价按标的 `tick_size` 向不利方向取整（买向上、卖向下），取整后再校验委托限价、严格涨跌停与启用的 `bar_hl` 边界，无法满足时本根不成交；`raw_price` 仍保留滑点前基准价。此前该配置存在于 `StrategyConfig` / `ExecutionPolicy` 但引擎从未消费，本次默认改为关闭并真正生效。
- **竞价零量严格模式（#559）**：`MarketRulesConfig.auction_zero_volume`（`"ignore_volume"` / `"no_fill"`，缺省 `"ignore_volume"` 行为不变）；`"no_fill"` 时 bar 来源的零量竞价不统一撮合，在途订单保留并按原 TIF 处理。
- **执行时交易状态复核（#556）**：`MarketRulesConfig.state_provider_execution_check`（缺省 `False`）开启后，回测启动按每个标的每根 bar 的执行事件时间戳预解析 `state_provider` 的可交易标记并下发引擎；在途委托遇到不可交易的 bar 不成交、订单保留，IOC/FOK 仍按原 TIF 撤销。当前覆盖 bar 数据（DataFrame / dict / `List[Bar]` / catalog），DataFeed 与 tick 输入暂无标记。
- **逐品种执行开关**：`InstrumentConfig` 新增 `round_fill_price`（bool）与 `volume_limit_pct`（≥0）字段，混合品种回测可按品种覆盖 `StrategyConfig.round_fill_price` / 运行级 `volume_limit_pct` 的全局值；未设置的品种沿用全局开关，显式字段优先（续跑从存档继承的品种级覆盖同样生效）。

## [0.4.40] - 2026-12-30

### Added

- **三入口执行参数统一解析**：新增 `akquant.execution_params.resolve_execution_params`，`run_backtest`、`run_from_checkpoint` 与 `run_live`（paper 会话）的佣金策略/佣金率、印花税税率/时间表、过户费、最低佣金、滑点与成交量限制统一走同一函数，优先级为显式入参 > 显式 `broker_profile` > `strategy_config` > checkpoint 存档（续跑）> 继承自存档的 `broker_profile` > 默认零成本；返回值 `ExecutionParams` 带 `sources` 逐字段来源标签。
- **`run_live` 补全 paper 执行参数**：新增 `commission_policy`（支持 `percent` / `fixed` / `per_unit`）、`stamp_tax_schedule` 与 `strategy_config`（只读取执行成本字段）；paper 撮合按佣金策略下发（`set_stock_fee_policy` / `set_fund_fee_policy`），`broker_live` 传这三项报 `ValueError`。
- **执行参数来源审计**：`result.resolved_config["execution_param_sources"]` 记录本次运行每个执行参数（佣金、印花税、过户费、最低佣金、滑点、成交量限制）的解析来源（`explicit` / `broker_profile` / `strategy_config` / `checkpoint` / `default`），`run_backtest` 与 `run_from_checkpoint` 均写入。
- **券商通用扩展通道**：`Strategy` 新增 `list_broker_extensions() -> tuple[str, ...]` 与 `get_broker_extension(name)`，用于访问统一下单/查询语义之外的券商专有业务（如打新、逆回购、可转债转股/回售、盘后固定价格交易）；`TraderGatewayBase` 增加两者默认实现（默认无扩展），`BrokerExecution` 按网关可选方法委托、名字未声明或网关返回 `None` 时抛 `ValueError` 并列出可用扩展名，`SimExecution` 在回测与 `paper` 下 `list_broker_extensions()` 恒为空、`get_broker_extension` 抛 `RuntimeError`，旧式未实现该方法的网关同样返回空列表；`ExecutionBackend` 协议同步新增这两个方法，中英文文档与教材补充接入约定。

### Changed

- **CI 新增 lint 门禁**：`tests.yml` 增加 `lint` job，在 PR 与 main 推送时运行 `pre-commit run --all-files`（ruff check、ruff format、mypy 与文档链接/API 示例检查），此前这些检查只在本地 pre-commit 生效。
- **`run_from_checkpoint` 续跑优先级对齐文档**：`config.strategy_config` 的执行成本字段现在优先于 checkpoint 存档里的费率（此前存档会压过本次传入的 `strategy_config`）；继承自存档的 `broker_profile` 模板归入存档层之下。
- **显式 `broker_profile` 的印花税时间表优先于 `strategy_config`**：此前 `run_backtest` 中 `strategy_config.stamp_tax_schedule` 会压过显式传入的模板时间表，与「显式入参 > `broker_profile` > `strategy_config`」口径不一致，现已统一。
- **期货涨跌停撮合拦截**：行情 bar 带 `limit_up` / `limit_down`（`Bar.extra` 同名键，缺省无此列）且品种级 `validation.price_limit` 为真时，期货 bar 撮合与股票/基金同口径拦截（买单成交价达涨停、卖单达跌停不成交，成交价先钳制到板内）；`slippage_price_bounds="bar_hl"` 的当根高低价钳制也同步覆盖期货。此前这两项只对股票/基金生效，期货即使行情带涨跌停列也不拦截。期权仍不拦截（期权撮合不做 tick 校验）。
- **移除旧存档兼容分支与引擎方法探测**：删除旧快照 0.25 量限兼容（`execution_params` 的 `restored_features` / `volume_limit_explicit` 分支）、旧存档特性标记告警（`snapshot_features`、`history_tick_split` / `history_window_series` 缺失告警；schema v3 闸门之后均不可达），以及回测/实盘对同包 `Engine` 方法的 `hasattr` / `getattr(..., None)` 兼容探测与回退分支（旧 `set_stock_fee_rules` / `set_fund_fee_rules` / `set_stock_fee_policy` 等）；`akquant.pyi` 补齐 `set_days_per_year`、`set_risk_free_rate`、`set_initial_cash_reference`、`get_account_metrics`、`set_session_deadline_ns` 存根。
- **内部结构整理**：`Strategy` 按职责拆为 mixin 并将 `strategy_*` 模块迁入 `strategy` 子包；`BacktestResult`、`LiveRunner`、`run_backtest` / `run_from_checkpoint`、`log`、`order_submitter`、`ctp/native`、`option`、`indicators`、`trading_api`、`plot/report`、`optimize`、`backtest/_rule_dispatch` 等拆为私有子模块或阶段函数；Rust 侧拆分 `engine/core`、执行器、窗口、日历、上下文、成交跟踪与结算、`DataProcessor` 等大模块，内联测试抽为独立文件；CI 新增 clippy 检查与 pytest 覆盖率报告（暂不设门槛）。对外 API 与行为不变。

### Fixed

- **实盘收盘钳制解析器跟随行情源日历修正**：`Engine` 新增 `set_calendar_override_callback(callback)` / `clear_calendar_override_callback()`，在按行情源交易日提示修正缺省日历（`calendar_overrides`）后调用 `callback(added, removed)`；`run_live` 开启网关收盘钳制（`configure_session_clamp`）时注册回调，修正后以基准解析器叠加累计修正重建并重新下发，同步更新 `_tick_bar_resolver` 与各策略的 `_framework_tick_bar_resolver`。此前网关的解析器不随修正更新，补入的交易日（如周末补班）收盘 bar 不被钳制；会话结束清除回调。

- **回测显式执行参数增加非负有限校验**：`commission_rate` / `stamp_tax_rate` / `transfer_fee_rate` / `min_commission` / `volume_limit_pct` 传负数或 `NaN` / `inf` 时统一抛 `ValueError`，非数值抛 `TypeError`（与 paper 会话口径一致）。
- **实盘期货委托价补上最小变动价位本地校验**：`gateway/order_submitter.py` 的报单前 tick 校验此前只覆盖股票与基金，期货非 tick 倍数的限价单会原样发给柜台；而回测/paper 的 Rust `execution/futures.rs` 对期货同样拒单。现期货也本地拒单（软拒单，进审计流水并触发 `on_reject`），与回测口径一致；期权仍跳过（Rust 期权撮合不校验 tick）。

## [0.4.39] - 2026-12-28

### Added

- **期权到期实物交割（缺省关闭）**：`InstrumentConfig.settlement_type` / `InstrumentSettlementTypeEnum` 新增 `PHYSICAL`（`"physical"`，仅期权可用，`InstrumentSettlementMode` 同步扩充）。缺省仍按现金结算，行为不变；开启后到期实值期权按行权价实物交割：期货标的转为标的期货持仓（认购多头/认沽空头转多，认沽多头/认购空头转空，数量按合约乘数折算），ETF/股票/基金标的划转份额与现金；虚值放弃或被指派无交收；行权费只向实值多头收取；标的合约未登记时退回现金结算并告警。实物交割时 `ExpiryEvent`（含流式 `expiry` 事件与 `on_expiry` 字典）新增 `delivery_symbol` / `delivery_quantity`（带符号）/ `delivery_price`（行权价），期权腿 `cash_flow` 为 0，标的腿以 `order_tag="__exercise__"` 的合成成交记入 `trades_df`。美式期权提前行权暂不支持。
- **期权组合保证金阶段 1（缺省关闭）**：`RiskConfig.option_portfolio_margin` 开启后，ETF 期权（认购牛市价差、认沽熊市价差、认购熊市价差、认沽牛市价差、跨式空头、宽跨式空头）与中金所股指期权按交易所组合公式合并保证金占用；新增 `src/margin/combo.rs` 统一组合识别，账户保证金指标、下单前校验（`calculate_used_margin_with_risk_config`）与挂单冻结三处共用同一函数，挂单按委托价参与组合识别；未配对空头仍按单腿模型。缺省关闭时不改变任何既有结果与 golden。
- **MCP 指标目录与 `self.I` 静态检查**：新增 `list_indicators` 工具与 `akquant://indicators` resource，按已安装版本内省内置增量指标的构造签名、`update` 输入列、输出分量数与多输出指标的建议 `outputs=` 名称；`search_api` 新增 `kind` 过滤；`check_strategy` 新增 `indicator-missing`、`indicator-and-factory`、`indicator-not-object`、`indicator-outputs-arity`、`duplicate-indicator-name` 诊断，在回测前发现 `self.I(...)` 的常见声明错误。
- **历史查询时间戳接口（#549）**：新增 `Strategy.get_history_timestamps(count, symbol=None, freq=None) -> pd.DatetimeIndex`，返回与 `get_history` 数值逐行对齐的策略时区标签时间戳；支持基础 bar、tick 与已订阅的全部窗口周期（`Nmin` / `Nh` / `1d` / `1w` / `1mon`），沿用 `get_history` 的自动定档、自动扩容、`previous_view` 与日边界 cutoff 语义，预热不足时左侧补 `NaT`。`get_history_df` 新增仅关键字参数 `include_timestamp=False`：默认输出（OHLCV 五列 + `RangeIndex`）保持不变，`include_timestamp=True` 时在首列增加策略时区的 `timestamp` 列。新增 `StrategyContext.history_timestamps` 并让 `history` / `history_multi` / `history_timestamps` 共用同一套序列来源、可见性截断与切片逻辑。
- **新增示例与文档**：`examples/87_option_physical_delivery.py`（期权到期实物交割）、`examples/88_option_portfolio_margin.py`（组合保证金开关前后对比）；中英文数据指南补充 `get_history_timestamps` / `include_timestamp=True` 的用法示例。

### Changed

- **（破坏性）历史查询接口改名与对齐**：`get_history_multi` 改名 `get_history_fields`（同标的、多字段 → `dict[field, ndarray]`），`get_history_map` 改名 `get_history_symbols`（多标的、同字段 → `dict[symbol, ndarray]`）；`StrategyContext.history_multi` 同步改名 `history_fields`。`get_rolling_data(length=..., ...)` 参数 `length` 改名 `count`，返回值由 `(DataFrame, Optional[Series])` 改为只返回 `DataFrame`（原第二项恒为 `None`）。不保留旧名别名。
- **`StrategyContext.history` / `history_fields` 的返回约定调整**：`end_before_ns` 隐藏全部可见行、或请求的窗口序列尚未建立时，此前返回 `None`，现在返回空数组；`None` 只保留给「该 symbol 在历史缓冲中没有任何记录」。Python 侧 `get_history` / `get_history_fields` / `get_history_timestamps` 已按此语义区分「未登记标的告警」与「预热不足补 NaN/NaT」，外部直接调用 `ctx` 层接口的代码需要相应调整。

### Fixed

- **历史查询在 `previous_view` 路径下严格按 cutoff 截断尾行**：当 `end_before_ns` 落在缓冲区最新一行之前（走上一视图）且可见行不足请求的 `count` 时，旧实现只计算了可见长度却没有截掉截止时刻及之后的尾行，可能多返回不可见行；抽取共享切片时一并改为只返回 `[start, 可见长度)` 区间，`history` / `history_multi` / `history_timestamps` 均生效。
- **历史查询不再把未闭合窗口预热误报为未登记标的**：`history` / `history_multi` / `history_timestamps` 的 Rust 解析区分「symbol 无任何历史记录」「请求序列尚未建立」「当前无可见行」；未闭合窗口或无可见行返回空数组，不触发缺失告警，真正无记录的 symbol（包括查询窗口周期）仍告警一次。
- **全 NaT 时间戳索引固定为纳秒精度**：无记录或未闭合窗口路径返回的 `DatetimeIndex` 与正常路径一致为 `datetime64[ns, 策略时区]`，避免 pandas 3.x 下精度随窗口首次闭合变化导致 `merge_asof` 等操作不兼容。

## [0.4.38] - 2026-12-27

### Changed

- **`run_backtest` 与 `run_from_checkpoint` 的 `on_stop` 尾清理抽为公共函数**：两处 `finally` 块中逐字相同的「清流回调、触发主策略与槽位策略 `on_stop`（`StrategyConfigurationError` 重抛、其余记日志容忍）、复位下单前检查」移至 `backtest/_run_helpers.py` 的 `_finalize_strategy_on_stop`，行为不变。
- **回测 tick 合成 bar 的时段解析器与主解析器共享同一对象**：含 Tick 的列表在 `freq` 下不再另建 `SessionResolver`，改用 `run_backtest` 的主解析器（在用标的为全部已登记合约，含只有 bar 的标的）；未传 `trading_calendar` 时先按 tick/bar 时间戳推日历修正再聚合，非交易日数据的时段分桶与 intrabar 临时点标签随之修正，`with_calendar_adjustments` 换对象后同步重新注入策略的 `_framework_tick_bar_resolver`。

## [0.4.37] - 2026-12-27

### Added

- **期货佣金支持「元/手」等口径**：`FuturesConfig` 新增 `commission_mode`（`CommissionMode::Percent` / `Fixed` / `PerUnit`，缺省 `Percent` 保持原行为）；`per_unit` 按数量计，期货数量以手计即每手固定金额（元/手），`fixed` 每笔固定金额。`Engine.set_futures_fee_rules(commission_rate, commission_type=None)` 与 `set_futures_fee_rules_by_prefix(symbol_prefix, commission_rate, commission_type=None)` 均加可选 `commission_type`；`FuturesFeeRule` / `FuturesInstrumentTemplate` 新增 `commission_type`（缺省 `percent`，旧存档缺字段按 `percent` 读入），`CNFuturesRules.fee_rules_by_prefix()` 改为返回 `{prefix: (commission_type, commission_rate)}`；全局 `commission_policy` 的 `fixed` / `per_unit` 不再告警回退，直接下发到期货。`InstrumentConfig.commission_rate` 按品种覆盖数值时沿用该品种当前口径。

### Changed

- **Rust `ChinaMarket` 前缀费率最长匹配抽公共函数**：`futures_config_for_symbol` 与 `resolve_option_config` 两段同构循环抽为 `longest_prefix_match`（归一化、空前缀忽略、等长保留先出现项，行为不变），并补 2 个 Rust 单元测试。

## [0.4.36] - 2026-12-26

### Added

- **`feed.resample()` 改为按引擎窗口聚合**：`BasePandasFeedAdapter.resample()` 与 `ResampledFeedAdapter` 始终走与 `replay(align="session")`、`subscribe_bars`、`BarGenerator` 相同的引擎窗口聚合器（按交易日与交易块切分，如 A 股 1h 标签 10:30/11:30/14:00/15:00）；`freq` 新增支持 `1w`/`1W`、`1mon`/`1ME`（按交易日切分，标签为周期最后一个交易日收盘时刻）；可选参数 `sessions`、`trading_calendar`、`asset_type`、`base_interval_min`（含义同 `run_backtest`）；`replay(align="session")` 的手写 `session_windows` 同样交给引擎聚合器（覆盖时段表），与 `subscribe_bars(session_windows=...)` 一致。

### Fixed

- **`feed.replay(align="global")` 按请求时区对带时区数据分桶**：此前未把 `FeedSlice.timezone` 传入重采样，tz-aware 源（如 UTC）按自身时区分桶；现按请求时区换算后再转回源时区。

### Changed

- **会话解析器构造统一走 `sessions_config.build_session_resolver`**：`run_backtest`、`run_from_checkpoint`、tick 合成 bar、日期型日线改写、`BarGenerator`、`feed_adapter`、实盘收盘钳制 7 处 `SessionResolver(...)` 构造改为共用工厂（统一 `sessions`/`trading_calendar` 规范化与缺省时区 `DEFAULT_SESSION_TIMEZONE`），行为不变。
- **（破坏性）`feed.resample()` 默认改为引擎窗口聚合**：此前默认按 pandas `resample` 的全局时钟分桶（不做交易时段分区），传 `sessions` 等参数才切换；现在始终按交易日与交易块切分，不再有隐式双路径。需要纯时钟（pandas）口径请用 `replay(freq, align="global", label=..., closed=...)`。`resample` 与 `replay(align="session")` 只支持 `freq` 为 `Nmin`/`Nh`/`1d`/`1D`/`1w`/`1W`/`1mon`/`1ME` 且 `label="right", closed="right"`，其他组合在构造时抛 `ValueError` 并指向 `align="global"`（不再静默回退到按本地日期分区的 pandas 实现，该回退在周/月频上会按日错分）。
- **（破坏性）`feed.replay()` 移除 `align="day"` 与 `day_mode`**：交易日聚合用 `align="session"` + `freq="1D"`（标签为交易日收盘时刻）；自然日聚合用 `align="global"`。`align="global"` 不接受 `session_windows`/`sessions`/`trading_calendar`/`asset_type`/`base_interval_min`（传了抛 `ValueError`）。`ResampledFeedAdapter` 改为 `ReplayFeedAdapter` 的子类（`replay(align="session")` 的固定封装）。
- **`engine.py` 辅助函数继续拆分内部模块**：会话/交易日历/续跑配置辅助移至 `backtest/_session_helpers.py`，期权与资产类型解析规范化移至 `backtest/_option_helpers.py`，symbols 归一化与策略参数拆分移至 `backtest/_strategy_args.py`；`engine.py` 保留原名导出，外部导入与行为不变。`engine.py` 约 7280 行降至约 6400 行。
- **`engine.py` 流运行时、执行语义与分析/结果装配辅助拆分内部模块**：`BacktestStreamEvent`、`PreparedStreamRuntime`、`stream_*` 选项解析与 `_prepare_stream_runtime` 移至 `backtest/_stream_runtime.py`；`ResolvedExecutionPolicy`、运行期 `ExecutionMode` 外观与 `_resolve_execution_policy` 移至 `backtest/_execution_policy.py`；`_attach_result_runtime_metadata`、`_build_resolved_backtest_config`、`_resolve_warm_start_volume_limit`、`_attach_indicator_recorder`、`_attach_notify_emitter` 移至 `backtest/_run_helpers.py`。`engine.py` 保留原名导出，外部导入与行为不变；`engine.py` 约 6400 行降至约 5840 行。
- **`engine.py` 配置解析、运行期辅助与策略实例构建拆分内部模块**：配置辅助（`_resolve_broker_profile`、`_apply_market_rules_config`、`_apply_futures_rules_config`、`_resolve_market_rules_arg`、`_resolve_zero_volume_orders`、`_reject_removed_run_args` 等）移至 `backtest/_config_helpers.py`，运行期辅助（预热深度、首交易日、`_coerce_analyzer_plugins`、`_resolve_config_spec`、`_clear_pre_trade_checks` 等）移至 `backtest/_runtime_helpers.py`，策略实例构建（`_build_strategy_instance`、`FunctionalStrategy`）移至 `backtest/_strategy_factory.py`。`engine.py` 保留原名导出，外部导入与行为不变；`engine.py` 约 5840 行降至约 5130 行。
- **`engine.py` 品种规格注册循环抽为回测与续跑共用辅助**：`run_backtest` 与 `run_from_checkpoint` 中近 235 行逐字重复的「预构建 `Instrument` > `InstrumentConfig` > 运行级默认」解析与 `Instrument` 注册循环移至 `backtest/_instrument_registration.py` 的 `_register_instrument_specs`（续跑路径通过 `restored_spec_map` 走 `_apply_checkpoint_spec` 合并，默认值由 `_instrument_defaults_from_kwargs` 从 kwargs 提取）；`engine.py` 约 5130 行降至约 4640 行。
- **`engine.py` 市场模型选择与费率/滑点/量限下发抽为回测与续跑共用辅助**：`run_backtest` 与 `run_from_checkpoint` 中相近但顺序不同的市场模型选择、股票费率策略、全局费率（基金/期货/期权/期货规则）与滑点/量限下发移至 `backtest/_engine_fee_setup.py` 的 `_select_market_model`、`_apply_stock_fee_policy`、`_apply_slippage_policy`、`_apply_volume_limit`、`_apply_global_fee_rules`；`engine.py` 保留原名导出，外部导入与行为不变；`engine.py` 约 4640 行降至约 4515 行。
- **`run_backtest` 数据加载块抽为 `backtest/_data_loading.py`**：DataFrame/dict/list/DataFeed/DataFeedAdapter/Parquet catalog 输入分发、`feed`/`symbols`/指标数据表装配，以及 `_is_data_feed_adapter`、`_load_data_map_from_adapter` 移至 `_load_backtest_data`；`engine.py` 保留原名导出，外部导入与行为不变；`engine.py` 约 4515 行降至约 3960 行。
- **`run_backtest` 结果装配段抽为 `_run_helpers._assemble_backtest_result`**：`BacktestResult` 构造、运行时元数据挂载、已解析配置快照（`resolved_config`）与分析器插件输出合并移至 `backtest/_run_helpers.py`；`engine.py` 保留原名导出，行为不变；`engine.py` 约 3960 行降至约 3934 行。
- **`Strategy` 构造与 pickle 状态方法抽为 `strategy_state.py`**：`__new__`、`__getstate__`、`__setstate__` 的实现移至 `new_strategy_instance`、`strategy_getstate`、`strategy_setstate`，`Strategy` 保留同名方法委托；`strategy.py` 约 4097 行降至约 3695 行。
- **`Strategy` 指标点记录方法抽为 `strategy_recording.py`**：`record_indicator`、`_record_indicator_point`、`_sink_accepts`、`_resolve_record_timestamp` 的实现移至 `record_indicator`、`record_indicator_point`、`sink_accepts`、`resolve_record_timestamp`，`Strategy` 保留同名方法委托；`strategy.py` 约 3695 行降至约 3603 行。
- **`Strategy` 成本配置属性组抽为 `strategy_cost_config.py`**：`_inject_cost_config` 与 `commission_policy`/`commission_rate`/`min_commission`/`stamp_tax_rate`/`transfer_fee_rate`/`lot_size` 只读视图/校验 setter 的实现移至 `inject_cost_config`、`get_*`/`set_*` 函数，`Strategy` 保留同名属性与方法委托；`strategy.py` 约 3603 行增至约 3617 行（属性包装保留 docstring）。

## [0.4.35] - 2026-12-25

### Added

- **paper 模式接受 `broker_profile`**：`run_live` 的 paper 会话与回测共用同一套费率解析（显式参数 > 模板 > 默认零成本），模板的滑点、成交量限制与印花税时间表一并生效；`broker_live` 下仍不接受显式费率参数，传 `broker_profile` 不报错但忽略。
- **`akquant.rules` 导出默认 tick 常量**：`DEFAULT_TICK_SIZE`、`DEFAULT_TICK_SIZE_BY_ASSET` 与 `default_tick_size(asset_type)`，按资产类型给出缺省最小变动价位（FUND 0.001、OPTION 0.0001、其余 0.01）。
- **`akquant.config.DEFAULT_INITIAL_CASH`**：新增初始资金默认常量（`100000.0`），`StrategyConfig.initial_cash`、`run_backtest`、`run_live` 共用。
- **CI 增加 Rust 测试 job**：`.github/workflows/tests.yml` 新增 `cargo-test`（ubuntu-latest，Python 3.12，`cargo test --locked -q`）。

### Changed

- **（破坏性）paper 模式默认零成本**：不传费率参数、也不传 `broker_profile` 时，paper 撮合的佣金、印花税、过户费、最低佣金、滑点均为 0、成交量不限制（此前沿用 Rust 市场默认的万三费率），与 `run_backtest` 一致。`PAPER_DEFAULT_*` 常量已删除。`run_live` 仍支持显式传费率参数，且优先级高于 `broker_profile` 模板。
- **（破坏性）`run_live(cash=...)` 默认值由 1,000,000 改为 100,000**，与 `run_backtest` 统一为 `DEFAULT_INITIAL_CASH`。
- **默认最小变动价位增加期权 0.0001**：期权缺省 tick 从 0.01 改为 0.0001（Rust `Instrument` 与 Python 规则解析同一口径）；FUND 仍为 0.001，其余为 0.01。`run_backtest` 的缺省 tick 路径统一调用 `rules.market.default_tick_size`。
- **`ValidationFlags.price_limit` 默认改为 `True`**，与 Rust `ValidationFlags::default` 一致；`InstrumentSpec.from_dict` 未给 `price_limit` 时同样取 `True`。
- **状态存储加载时校验格式版本**：`state_store` 的 `version` 缺失、类型不对（含 `bool`）或不为当前 `STATE_FORMAT_VERSION` 时启动报错并保留原文件，不再静默按当前格式读取。
- **中国时区名单统一**：Rust 补 `Asia/Urumqi`，Python `CHINA_MARKET_TIMEZONES` 统一为 6 项（含 `Asia/Chungking`），`run_live` 直接复用该常量。
- **印花税时间表与默认 tick 单一来源**：`CN_STOCK_STAMP_TAX_SCHEDULE` 只定义在 `akquant.rules.config`（`akquant.config` 重导出，旧导入路径不变）。
- **订单终态判定统一**：`akquant.gateway.broker_models.is_terminal_order_status` / `TERMINAL_ORDER_STATUSES` 为唯一实现，同时识别 `cancelled` 与 `canceled` 两种拼写；`BrokerStateCache`、`live._payload_utils.is_terminal_status` 与 CTP 适配器改为委托该实现。
- **资产类型归一化单一实现**：`akquant.execution.asset_type` 的 `normalize_asset_type` / `parse_asset_type_name` 统一承接规则模块、`sessions_config`、`InstrumentConfig` 与回测引擎的资产类型归一化。
- **`__engine_rule_version__` 升至 `"3.1.0"`**。
- **回测入口与 `Strategy` 拆分内部模块**：`backtest/engine.py` 的日期型日线改写与 bar 周期解析移至 `backtest/_date_rewrite.py`，涨跌停推导与缺失处理移至 `backtest/_price_limits.py`，资产类型/tick 辅助移至 `backtest/_instrument_helpers.py`；`Strategy` 的 OCO/Bracket 订单组方法移至 `strategy_order_groups.py`。`engine.py` 与 `Strategy` 保留原名并继续导出旧私有符号，外部导入与行为不变。
- **数据层符号/列名常量收敛**：`schema.py` 新增 `UNKNOWN_SYMBOL` 常量（`normalize.py` 4 处硬编码改用它）；`dataframe_to_bars` 的 symbol 列改为与 `dataframe_to_arrays` 共用 `COLUMN_ALIASES`（`股票代码`/`symbol`/`code`/`ticker` 均可识别）；`ResampledFeedAdapter` 按 `FeedSlice.timezone` 对带时区索引分桶后再转回原时区。
- **`dataframe_to_bars` 列名解析统一到 `COLUMN_ALIASES`**：OHLCV 与时间列支持中英文别名、大小写不敏感回退（优先级 `column_map` > 规范列名 > 别名）；无时间列但有 `DatetimeIndex` 索引时以索引为时间源，与 `dataframe_to_arrays` 一致。
- **（破坏性）`BarGenerator` 新增显式 `strategy=` 参数，不再从调用栈推断所属策略**：移除了构造时对 `sys._getframe` 的依赖；策略内构造且回调不是策略方法（如 `lambda`）时，请显式传 `strategy=self` 以沿用引擎的时区、时段表与资产类型（回调是绑定方法时仍自动识别）。
- **期权参数解析去重**：`run_backtest` 与 `run_from_checkpoint` 中重复的 `option_type` / `option_margin_model` / `settlement_type` 解析闭包合并为 `backtest/engine.py` 的模块级函数，字符串值统一去除首尾空白。
- **`Strategy` 指标方法与回测配置/规则下发拆分内部模块**：`Strategy` 的声明式指标与增量指标方法（`I()`、预热与增量注册/解析、intrabar 预取等 24 个方法）移至 `strategy_indicators.py`，`engine.py` 的费率/规则解析与下发、策略限额下发、checkpoint 规则应用与日志辅助（18 个函数、2 个常量、4 个类型别名）移至 `backtest/_rule_dispatch.py`；`strategy.py` 与 `engine.py` 保留原签名、文档字符串并继续导出旧私有符号，外部导入与行为不变。`engine.py` 约 8630 行降至约 7280 行，`strategy.py` 约 4748 行降至约 4100 行。

### Removed

- **（破坏性）回测入口不再接受 `stamp_tax` / `transfer_fee` 旧别名**：`run_from_checkpoint`（及 `run_backtest`）传入这两个关键字现报 `TypeError`，请改用 `stamp_tax_rate` / `transfer_fee_rate`（或 `stamp_tax_schedule` / `broker_profile`）。
- **（破坏性）删除只存不用的 `session_template` 字段**：`InstrumentConfig.session_template`、`TradingRuleSpec.session_template` 与 `TradeState.session_template` 及解析器来源项一并移除。按品种的时段模板请使用回测与实盘共用的 `sessions=` 参数（代码或前缀 → 模板名）。
- **删除空实现的 `OptionGreekRiskRule`**：Rust 风控管理器里注册但 `check` 直接放行的占位规则已移除；期权 Greeks 限额请用 `pre_trade_checks`（示例 `examples/83_option_greek_limits.py`），与回测、模拟盘、实盘共用同一下单前检查。

## [0.4.34] - 2026-12-25

### Added

- **按品种校验开关下发到撮合层**：`Instrument` 新增只读属性 `board`、`enforce_tick_size`、`enforce_lot_size`、`enforce_price_limit` 与三个校验开关的同名构造参数（`None` 表示 `True`；`board=None` 表示未指定），并新增 `Instrument.with_validation_flags(tick_size, lot_size, price_limit, board)` 用于生成带解析结果的副本；解析器把 `InstrumentSpec.trading.validation` 与 `identity.board` 写入 `Instrument`，回测、checkpoint 续跑、预构建 `Instrument` 与实盘 paper 撮合均按品种读取这些开关（tick 校验、数量校验与涨跌停拦截），运行级 `MarketRulesConfig.enforce_*` 仍为上限。预构建 `Instrument(..., enforce_*=False)` 视为显式品种级关闭。
- **golden 新增两个场景**：`cn_multi_board_price_limit`（CN 主板 10% / 科创板 20% / 创业板 20% / 北交所 30% 按板块推导涨跌停，基金按显式行情涨跌停列拦截）与 `multi_market_multi_fee`（CN T+1 / HK T+0 / US T+0，含按品种费率覆盖）。
- **统一规则配置 `MarketRulesConfig` 与 `BrokerProfile`**：新增 `akquant.MarketRulesConfig`（字段 `enforce_tick_size=True`、`enforce_lot_size=True`、`enforce_price_limit=True`、`price_limit_mode="strict"`、`price_limit_missing="warn"`、`limit_up_key="limit_up"`、`limit_down_key="limit_down"`、`slippage_price_bounds="limit_only"`、`state_provider=None`、`state_provider_strict=False`、`rule_tables=()`、`price_limit_table=CNStockPriceLimitTable()`），通过 `run_backtest` / `run_from_checkpoint` / `run_live` 的 `market_rules=` 或 `BacktestConfig.market_rules` 传入。`rule_tables` 可放 `CNStockRules`（A 股分板块申报数量 + 涨跌停生效日期表）、`CNFuturesRules`（`FuturesInstrumentTemplate` / `FuturesFeeRule` / `FuturesValidationRule`）、`CNOptionsRules`（`OptionsFeeRule`）或自定义规则表；默认 `rule_tables=()` 不启用品种规则表。新增 `akquant.BrokerProfile`（`commission_rate`、`stamp_tax_rate`、`transfer_fee_rate`、`stamp_tax_schedule`、`min_commission`、`slippage`、`volume_limit_pct`、`lot_size`）作为 `broker_profile=` 的对象形式（内置模板名 `cn_stock_standard` / `cn_stock_t1_low_fee` / `cn_stock_sim_high_slippage` 仍可用），并新增 `akquant.MarketRulesResolver`（`resolve_trade_state(symbol, timestamp=None)`、`resolve_rule(symbol, timestamp=None)`）。`akquant` 顶层与 `akquant.rules` 同步导出 `MarketRulesConfig`、`BrokerProfile`、`CNStockRules`、`CNFuturesRules`、`CNOptionsRules`、`FuturesInstrumentTemplate`、`FuturesFeeRule`、`FuturesValidationRule`、`OptionsFeeRule`、`MarketRulesResolver`。
- **品种级交易规则**：新增 `InstrumentSpec` 统一解析、板块与涨跌停生效日期表、按交易日推导涨跌停；`resolved_config["instrument_rules"]` 改为完整规格审计结构（破坏性）。`akquant.rules` 导出 `InstrumentSpec`、`TradeState`、`InstrumentRuleResolver`、`resolve_instrument_spec`、`resolve_trade_state`、`CNStockPriceLimitTable` 等核心符号；旧导入路径 `akquant.trading_rules` 仍保留兼容。
- **品种级 T+1/T+0 交易规则**：`InstrumentConfig.sellable_after_days` 成为公开的按品种规则（`0`=T+0，`1`=T+1，仅 `STOCK`/`FUND` 可设 `1`，`FUTURES`/`OPTION` 设 `1` 在构造时报 `ValueError`）。未显式配置时按“运行级默认 > 市场/资产类别默认”解析：`CN` 市场（显式 `market="CN"`、`.SH`/`.SZ`/`.BJ` 代码后缀，或中国时区兜底）的 `STOCK`/`FUND` 默认 T+1，`HK`/`US`/`OTHER` 与期货/期权默认 T+0；运行级可用 `run_backtest(default_sellable_after_days=0|1)` 覆盖。同一次回测可混合 T+0 与 T+1 品种。解析结果写入 `result.resolved_config["instrument_rules"]`（按品种的完整规格审计结构，`identity` 含 `market`、`trading` 含 `sellable_after_days`、`sources` 给出各字段来源），策略侧 `InstrumentSnapshot` / `self.get_instrument(symbol)` 新增只读字段 `sellable_after_days`（实盘快照同步）。`run_from_checkpoint` 默认沿用存档中的每品种规则（显式传入的 `InstrumentConfig.sellable_after_days` 或预构建 `Instrument.sellable_after_days` 优先；存档缺少规则时按市场/资产类别默认解析，旧 `t_plus_one` 字段不再读取）。T+1 拒单原因会附带 `(T+1: shares bought today become sellable on the next trading day)` 提示。
- **品种 `market` 元数据与基金子类预设**：`InstrumentConfig` / `Instrument` 新增可选 `market`（`"CN"` / `"HK"` / `"US"` / `"OTHER"`），市场归属优先级：显式 `market` > 代码后缀（`.SH`/`.SZ`/`.BJ`/`.SS` -> CN，`.HK` -> HK，`.US` -> US）> 时区兜底（中国时区 -> CN，其余 -> OTHER）。新增基金子类预设 `STOCK_ETF`（T+1）、`BOND_ETF` / `GOLD_ETF` / `CROSS_BORDER_ETF` / `MONEY_ETF`（T+0），通用 `FUND` 仍按股票型 ETF 默认 T+1。预构建 `Instrument` 的 `sellable_after_days` 改为未设置时为 `None`（`sellable_after_days_explicit=False`，Rust 内部 `Option<u32>`，未设置按 T+0），回测/实盘解析层按 `market`/时区推导；新增 `Instrument.with_sellable_after_days(...)` 用于解析后生成副本。

### Changed

- **（破坏性）`Instrument` Rust 结构重构为 `InstrumentCore` + `InstrumentKind`**：通用字段移入 `InstrumentCore`（含 `validation: ValidationFlags`），资产特有字段移入 `InstrumentKind`；`asset_type` 改为访问器方法，Python 侧 `Instrument` 构造参数与属性保持兼容并新增上述板块与校验开关。
- **`ValidationFlags.price_limit` 语义调整**：表示“该品种允许执行涨跌停拦截”，与是否能推导涨跌停比例解耦；`price_limit_pct=None`（如无内置比例的基金）不再关闭拦截，行情自带 `limit_up` / `limit_down` 列仍会生效；只有显式或当日状态的 `price_limit_pct=0` 才关闭拦截。显式 `InstrumentConfig.enforce_price_limit=False` 同时抑制推导、缺列处理与撮合层拦截。
- **期货表级校验默认折入品种解析**：`CNFuturesRules.enforce_tick_size` / `enforce_lot_size` 作为品种校验开关的表级默认参与解析（优先级：显式 `InstrumentConfig` > 模板 / `FuturesValidationRule` > 规则表默认 > `True`），旧的引擎级期货校验下发路径已删除。
- **（破坏性）`InstrumentConfig` 改为纯覆盖对象**：字段默认值改为 `UNSET` 哨兵，只记录调用方显式传入的字段；预设（`product_preset` 等）在规则解析期展开，`InstrumentConfig.defaulted_fields` 已删除，解析结果以 `resolved_config["instrument_rules"]["instruments"][symbol]` 的完整 `InstrumentSpec.to_dict()`（`identity` / `contract` / `trading` / `cost` / `execution` / `sources` / `rule_ids` / `rule_version`）为准。显式 `min_quantity` / `quantity_step` / `enforce_tick_size` / `enforce_lot_size` / `enforce_price_limit` / `session_template` 仍优先于规则表；`MarketRulesConfig.enforce_tick_size` / `enforce_lot_size` / `enforce_price_limit` 为全局上限，设为 `False` 时即使品种级或规则表开启也一并关闭。
- **（破坏性）续跑优先级与 checkpoint schema v3**：`run_from_checkpoint` 的规则优先级为“显式新配置 > checkpoint 存档规则 > 规则表/默认”，存档中的 `instrument_specs`、`market_rules`、`broker_profile` 会被恢复，`CNFuturesRules` / `CNOptionsRules` 等规则表按新配置重新应用；`save_checkpoint(engine, strategy, path, config=result)` 必须传入 `config=`（`BacktestResult` 或含 `instrument_rules.instruments` 的字典），否则报 `ValueError`。checkpoint 快照 schema 升级到 v3（`schema_version=3`），引擎状态字节带 `AKQS` 版本头（`b"AKQS"` + u32 小端 schema 版本 + msgpack）；v2 及更早或缺少版本头的旧存档不再兼容，会报 `ValueError` 并提示用旧版本读取或重新运行生成存档。`__engine_rule_version__` 升至 `"3.0.0"`。
- **（破坏性）实盘规则配置与回测统一**：`run_live` 改用 `market_rules=` 与 `broker_profile=`，与回测共用同一套 `MarketRulesResolver` 和快照解析（数量规则、交易状态、涨跌停/期权元数据、成本模板）；策略侧 `Strategy.market_rules` / `Strategy.market_rules_resolver` 暴露本次运行生效的配置与解析器，`Strategy.board_rules` 别名已删除。
- **（破坏性）A 股股票/基金默认 T+1**：CN 市场的 `STOCK`/`FUND` 不再默认 T+0，不需要再传开关；非 CN 市场或需要模拟 T+0 时，传 `default_sellable_after_days=0` 或按品种设 `sellable_after_days=0`。`broker_profile` 模板只负责费率与执行成本，不再携带 `t_plus_one`。
- **（破坏性）市场模型与 T+1 解耦**：`run_backtest` / `run_from_checkpoint` 按资产类别选择市场：`STOCK`/`FUND`/`FUTURES`/`OPTION` 默认走 ChinaMarket（与 T+1 无关），只有 `CRYPTO`/`FOREX` 走 SimpleMarket；期权仍可通过 `MarketRulesConfig(rule_tables=(CNOptionsRules(use_china_market=False),))` 显式走 SimpleMarket。此前 `t_plus_one=False` 且无期权时股票/基金默认走 SimpleMarket（费率口径不同），现在默认走 ChinaMarket；需要旧口径请显式 `engine.use_simple_market(...)` 或使用 `Crypto`/`Forex` 标的。
- **（破坏性）`SimpleMarket` 执行品种级 T+1**：可用持仓冻结/解冻下沉到 `src/market/core.rs` 的共享结算函数，`SimpleMarket` 与 `ChinaMarket` 均按 `Instrument.sellable_after_days` 执行（预构建 `Instrument` 未显式传时由 Python 解析层按 `market`/时区推导；直接使用底层 `Engine` 时未设置按 T+0，显式传 `sellable_after_days=1` 才执行 T+1）。此前 `SimpleMarket` 忽略该字段、买入立即可卖；直接使用 `Engine` + `SimpleMarket` 且依赖旧缺省 T+1 的调用方需显式传 `sellable_after_days=1`。日终解冻不再依赖当前开关，续跑修改规则或旧存档也能正确解冻冻结持仓。
- **期货全局费率在 ChinaMarket 下按既有口径下发**：无 `CNFuturesRules` 配置时，`run_backtest` 将全局百分比佣金率下发给 ChinaMarket 期货（非百分比策略回退为期货缺省费率并打 warning），与期权场景保持一致。
- **卖出数量规则口径调整（破坏性）**：`quantity_rule_violation()` 参数改为 `closable_quantity`（可平持仓，`None` 表示未知并交给柜台裁决）与 `position_effect`；未知 `side` 抛 `ValueError` 而不再默认按买入处理。显式开仓卖单（`position_effect="open"` / `short`）改为按买入侧最低量与步长严格校验，引擎撮合侧同步校验开仓卖单数量。未启用数量规则表（`rule_tables=()`）但显式配置 `min_quantity` / `quantity_step` 的标的同样适用零股卖出豁免。内部取整函数 `round_quantity_to_rule` 更名为 `resolve_legal_quantity`。

### Fixed

- **A 股主板/创业板零股卖出（#542）**：启用 `CNStockRules`（`MarketRulesConfig(rule_tables=(CNStockRules(),))`）后，减仓卖出可一次卖出全部零股余额（剩余持仓为 0 或整手，如持仓 179 股可卖 79 / 100 / 179 股），`sell()`、`close_position()` 与 `order_target*` 走同一判定；买入与显式开仓卖单仍严格校验最低量与步长。实盘预检同时修复了 `Sell` 方向大小写未归一而被当作买入校验的问题。

### Removed

- **（破坏性）移除引擎级校验开关接口**：删除 `Engine.set_stock_validation_options`、`Engine.set_futures_validation_options`、`Engine.set_futures_validation_options_by_prefix`（`akquant.pyi` 同步删除），改用 `InstrumentConfig` / `Instrument` 的品种级 `enforce_*` 开关；保留 `set_stock_price_limit_options`、`set_stock_slippage_price_bounds` 与期货费率接口。
- **（破坏性）移除 `t_plus_one` 入口与耦合字段**：`run_backtest(t_plus_one=...)` / `run_from_checkpoint(t_plus_one=...)` 已移除（传入会报 `TypeError` 并提示改用 `default_sellable_after_days` 或 `InstrumentConfig.sellable_after_days`）；`broker_profile` 模板的 `t_plus_one` 字段、`Engine.set_t_plus_one`（含 `akquant.pyi` 存根）、`StockConfig.t_plus_one`、`FundConfig.t_plus_one` 与 `MarketManager::set_t_plus_one` 均已删除。

- **（破坏性）移除旧规则配置类与参数**：删除 `ChinaStockConfig`、`ChinaFuturesConfig`、`ChinaFuturesFeeConfig`、`ChinaFuturesValidationConfig`、`ChinaFuturesInstrumentTemplateConfig`、`ChinaOptionsConfig`、`ChinaOptionsFeeConfig`（访问或构造报 `TypeError` 并给出迁移提示）；删除 `BacktestConfig.china_stock` / `china_futures` / `china_options` 以及 `run_backtest` / `run_from_checkpoint` / `run_live` 的同名参数与 `board_rules` 参数（传入报 `TypeError` 并提示改用 `market_rules`）；删除 `Strategy.board_rules` 与 `order_rules.CNStockBoardRules` / `resolve_board_rules`。迁移示例：

  ```python
  # 旧写法（已删除）
  run_backtest(data, china_stock=ChinaStockConfig(enforce_price_limit=True))
  run_backtest(data, china_futures=ChinaFuturesConfig(...))
  run_backtest(data, china_options=ChinaOptionsConfig(...))
  run_backtest(data, board_rules="cn_stock")
  run_live(..., board_rules="cn_stock")

  # 新写法
  from akquant import (
      BrokerProfile,
      CNFuturesRules,
      CNOptionsRules,
      CNStockRules,
      FuturesFeeRule,
      FuturesInstrumentTemplate,
      FuturesValidationRule,
      MarketRulesConfig,
      OptionsFeeRule,
  )

  run_backtest(
      data,
      market_rules=MarketRulesConfig(
          enforce_price_limit=True,
          rule_tables=(CNStockRules(),),
      ),
  )
  run_backtest(
      data,
      market_rules=MarketRulesConfig(
          rule_tables=(
              CNFuturesRules(
                  instrument_templates_by_symbol_prefix=(
                      FuturesInstrumentTemplate(
                          symbol_prefix="rb",
                          multiplier=10,
                          margin_ratio=0.1,
                          tick_size=1.0,
                          lot_size=1,
                          commission_rate=0.0001,
                      ),
                  ),
                  fee_by_symbol_prefix=(
                      FuturesFeeRule(symbol_prefix="rb", commission_rate=0.0001),
                  ),
                  validation_by_symbol_prefix=(
                      FuturesValidationRule(
                          symbol_prefix="rb",
                          enforce_tick_size=True,
                          enforce_lot_size=True,
                      ),
                  ),
              ),
          ),
      ),
  )
  run_backtest(
      data,
      market_rules=MarketRulesConfig(
          rule_tables=(
              CNOptionsRules(
                  fee_by_symbol_prefix=(
                      OptionsFeeRule(
                          symbol_prefix="510050",
                          commission_per_contract=5.0,
                          exchange_fee_per_contract=1.3,
                          clearing_fee_per_contract=0.3,
                          exercise_fee_per_contract=0.6,
                          sell_open_exempt=True,
                      ),
                  ),
              ),
          ),
      ),
  )
  run_backtest(
      data,
      broker_profile=BrokerProfile(
          name="custom",
          commission_rate=0.0003,
          stamp_tax_rate=0.0005,
          transfer_fee_rate=0.00001,
          min_commission=5.0,
          slippage={"type": "percent", "value": 0.0002},
          volume_limit_pct=0.25,
          lot_size=100,
      ),
  )
  ```

## [0.4.33] - 2026-12-22

### Changed

- **（实盘）非主线程且传了 `stop_flag` 时不再尝试注册 `SIGTERM`**：`run_live` 跑在工作线程里时 `signal.signal` 必然失败，此前每个会话启动都会打一条“无法注册 SIGTERM handler”的 WARNING；宿主在同一进程里内嵌多个会话并用 `StopFlag` 停止时，这条告警每个会话一条，淹没真正的告警。现在这种情况直接跳过注册、不打告警，停止仍由 `StopFlag` 触发并走正常收尾。主线程不受影响（`StopFlag` 与 `SIGTERM` 两个入口并存）；非主线程且未传 `stop_flag` 时仍照旧告警并放行。
- **（发版流程）tag 构建要求发版提交已合入 `main`**：`scripts/check_release.py` 新增 `--require-merged-into BRANCH`，`release.yml` 的 `check-release` 在 tag 构建时传 `origin/main`，发版提交不在 `main` 历史里就失败、不进入构建。此前流水线只看 tag 名，0.4.31、0.4.32 的 tag 直接打在 `dev` 上也照常发布，`main` 因此落后两个版本（文档站未部署、`main` 上的测试未跑）。对使用者无影响。

## [0.4.32] - 2026-12-21

### Changed

- **撮合预检按品种取候选在途订单**：模拟交易所为在途订单维护 `symbol -> 订单 id` 索引，Bar/Tick 行情事件只遍历该品种的在途订单，不再为每个事件扫描全部在途订单；定时器等无品种事件、集合竞价统一撮合与注册自定义撮合器的场景仍按原口径处理，撮合顺序（先卖后买）、资金推演与告警文案不变。`scripts/bench_engine_perbar.py` 新增 `multisymbol` 档（100 标的各挂一笔不会成交的限价单），该档每根 bar 由约 182 微秒降到约 130 微秒（约 −29%，吞吐 +40%）。
- **策略上下文不再逐根 bar 复制在途订单**：`StrategyContext` 内部一律使用共享的在途订单快照，删掉 `update_state` 里每根 bar 把全部在途订单深拷贝进 `Vec<Order>` 的缓存；Python 侧 `ctx.active_orders` 改为读取时从快照克隆（返回值与原来一致）。单策略槽派发时也不再先克隆一份用于跨槽累加的副本。`multisymbol` 档（100 笔在途订单）每根 bar 由约 140 微秒降到约 111 微秒（约 −21%，吞吐 +26%）。
- **账户指标持仓单趟遍历**：`calculate_account_metrics` 把已用保证金求和与持仓指标汇总合并为同一次遍历（每个持仓的保证金只算一次，期货分支复用），两路累加仍严格按持仓顺序逐项进行，Decimal 结果与原实现逐位一致。`positions` 档（500 持仓、每根 bar 一个价格变动）每根 bar 由约 104 微秒降到约 89 微秒（吞吐 +17%）。
- **账户指标与线性保证金少做冗余运算**：`calculate_account_metrics` 每轮循环只取一次保证金账户判定；乘数为 1 的品种（股票/基金等）不再连乘两次 1，多头非期货持仓也不再计算用不到的 notional。股票/基金走默认乘数与保证金比例时，线性保证金直接按 `|数量| × |价格|`（溢出封顶口径不变），与逐项连乘 1 结果逐位一致。`positions` 档每根 bar 再降到约 74 微秒（吞吐再 +21%，连同上一项累计约 −29%）。

## [0.4.31] - 2026-12-20

### Added

- **A 股分板块申报数量规则（#540）**：`Instrument` / `InstrumentConfig` / `InstrumentSnapshot` 新增 `min_quantity` 与 `quantity_step`，把最低买入量与递增单位分开（买单须满足 `q >= min_quantity` 且 `(q - min_quantity) % quantity_step == 0`；卖出不受最低买入量约束，剩余零股可一次性卖出；两字段未设置时回落到 `lot_size`，旧行为与旧拒单文案不变）。`run_backtest(board_rules="cn_stock")`、`run_live(board_rules=...)` 与 `run_from_checkpoint(board_rules=...)` 支持内置预设：沪深主板/创业板 100 股起、步长 100，科创板（688/689）200 股起、步长 1，北交所（920 及 4/8 开头 6 位代码）100 股起、步长 1；`CNStockBoardRules(overrides=...)` 可按代码覆盖，也可传入实现 `resolve_rule(symbol, timestamp)` 的自定义规则对象。预检、行情快照、`sizer` / `order_target` 取整与续跑重建标的对称生效；`run_live` 只给本地撮合传 Instrument 副本，不改写调用方对象。拒单统计新增 `Quantity Rule` 分类与 `quantity_rule_reject_count`。新增示例 `examples/86_cn_stock_board_rules.py`。
- **按交易日解析交易状态（#540 第二期）**：`order_rules` 新增 `TradeState` 与 `CNStockBoardRules(state_provider=..., strict=...)`，`state_provider(symbol, timestamp) -> TradeState | None` 由数据侧注入停牌/风险警示等按日状态（框架不内置历史 ST 名录或停复牌时间表）。`tradeable=False` 时新申报在回测/实盘预检阶段被拒单（原因含 `trade state`），结果统计单独归类为 `Trade State`；缺失状态时非严格模式放行、`strict=True` 视为不可交易。
- **涨跌停拦截缺列时按比例推导**：同时启用 `board_rules` 与 `ChinaStockConfig(enforce_price_limit=True)`，且行情（DataFrame 或 `{symbol: DataFrame}` 输入）缺 `limit_up` / `limit_down` 列时，`run_backtest` 按前收盘价与当日 `TradeState.price_limit_pct` 推导上下限（`round(prev_close × (1 ± pct))`，按 `tick_size` 四舍五入，`derive_price_limits` 亦可单独调用）并只填补缺失单元格，已有值不覆盖；当日未给出比例时保持缺失、撮合放行。

### Changed

- **`README.md` 印花税说明**：改为按成交日查表（`CN_STOCK_STAMP_TAX_SCHEDULE`）的准确口径，显式 `stamp_tax_rate` 会覆盖整段时间表；教材第 6 章同步修订 ST 涨跌幅（沪深主板风险警示股自 2026-07-06 起由 ±5% 调整为 ±10%）并补充涨跌停拦截说明。

## [0.4.30] - 2026-12-18

### Changed

- **参数优化并行时行情只下发一次**：`run_grid_search(max_workers>1)` 把 `data` 与公共回测参数经进程池 initializer 每个 worker 只 pickle 一次，任务里不再重复携带整份行情；串行路径不变。

## [0.4.29] - 2026-12-17

### Added

- **`Strategy.preload_bars` 公开只读属性**：返回本次运行预热的历史基础 bar（实盘来自 `run_live(preload_history=...)` 或行情源自动预热，在 `on_start` 及之后的回调里都可用；回测与窗口计算恒为空元组），供指标脚本与策略初始化自建历史缓冲，不再依赖私有 `_preload_events`。它只覆盖运行起点之前的历史，不含尚未到达的未来 bar，且不随 pickle 存档。

## [0.4.28] - 2026-12-16

### Added

- **`StrategyConfig` 补 `stamp_tax_schedule` 与 `zero_volume_orders`**：这两项此前只能经 `run_backtest(...)` / `run_from_checkpoint(...)` 参数传入，按配置对象组织回测（`run_backtest(config=...)`）时无法表达。回落链为参数 > 配置对象 > 模板/存档/默认，显式传了 `stamp_tax_rate` 仍压过配置里的时间表。回测数值与不传时一致。
- **`dataframe_to_bars` 透传额外列并识别 `interval_start`**：`DataFeedAdapter` 走的这条通道此前丢弃非 OHLCV 列、也不认 `interval_start`，与 `dataframe_to_arrays` 口径不一致。现在非 OHLCV 的数值列按同一口径进入 `Bar.extra`；`interval_start` 列接受时间列（按列时区归一为 UTC 纳秒）或纳秒整数列，`NaT` 与 i64 最小值视为未知。

### Changed

- **`self.stamp_tax_rate` 按当前 bar 的成交日查表**：传了 `stamp_tax_schedule` 时，策略里读到的税率是当前 bar 上卖出对应的那一档（按成交日，即回测时区下的自然日），而不是时间表最新一档；还没有 bar（如 `on_start`）时仍返回最新一档。成交时实际收取的税率不变。
- **未覆写 `on_bar` / `on_tick` 时跳过逐根用户回调派发**：策略类没有覆写这两个回调、也没有在实例上赋值、也没有经函数式入参传入时，引擎不再逐根进入 Python 回调派发；per-bar / per-tick 的记账、指标推进与订单事件检查照旧。空策略 72,000 根 bar 实测每根省约 0.4 微秒。`on_bar` 这一半已随 0.4.27 发出，本节补记。
- **`Bar.extra` 改为共享键名 + 分片取值**：此前每根 bar 都新建一份 `HashMap`（复制键名、重新哈希），流水线暂存与策略派发还各深拷贝一份。现在键名跨 bar 共享、只存本行数值，克隆只加引用计数，`insert` 走写时复制。8 列额外列时每根 bar 的开销从约 +4.4 微秒降到约 +1.5 微秒（72,000 bar 空策略 1.064s → 0.853s，约 −20%）。`bar.extra` 仍是读一次拿一个新 dict、赋值整体替换；pickle 与检查点的序列化格式不变，新旧存档双向兼容。

### Fixed

- **tz-aware 时间列带 `NaT` 时归一化为 UTC 纳秒报错**：按列时区归一 `interval_start` 等时间列时，此前用无时区的零时刻填充 `NaT`，索引退化为 object，访问 `.dt` 抛 `AttributeError`。现在按列自身的时区填零时刻，`NaT` 正常当作未知。


## [0.4.27] - 2026-12-16

### Added

- **`run_backtest(stop_flag=)` / `run_from_checkpoint(stop_flag=)`**：回测也能像 `run_live` 一样接受可编程停止标志（`aq.StopFlag`），任意线程调用它的 `set()`，引擎在下一个时间片开始前结束本次回测，走与 `duration` 相同的正常收尾路径（flush 尾部窗口、触发 `on_stop`），返回值是截至停止时刻的结果，不抛异常。

### Fixed

- **参数优化超时后线程与内存逐组堆积**：`run_grid_search(max_workers=1, timeout=...)` 此前把每组回测放在线程里，`join(timeout)` 到点后只把该组记为超时，线程带着引擎和行情继续跑，下一组再开一个；线程互相抢占后后续组合全部超时，线程数与内存随组合数线性增长，在客户端上可占满内存甚至卡死。现在超时后置位该组专属的 `StopFlag`，引擎在下一个时间片前收尾，线程随即退出；5 秒宽限内仍停不下来（策略阻塞在回调里）时中止整个优化并抛 `RuntimeError`，而不是继续堆积线程，已完成的结果仍保留在 `db_path` 续传库里。

## [0.4.26] - 2026-12-16

### Added

- `Strategy.notify()`：策略与 `aq.Indicator` 脚本可发带标识的用户消息（`key` / `text` / `level` / `data`），进入流事件与 `BacktestResult.user_messages`；流协议升至 1.14（`type="event"`）。实盘经指标流送达 live_server（需配套版本）落库与推送，由客户端决定是否转发群机器人——AKQuant 本身不发任何外部请求；客户端离线期间的消息可在恢复后补拉。

## [0.4.25] - 2026-12-15

### Added

- **印花税按成交日查时间表（#527）**：`run_backtest` 新增 `stamp_tax_schedule=[(生效日, 税率), ...]`，每笔卖出按成交日（回测时区下的日期）取生效日不晚于它的最后一项，早于第一项的取第一项。新增常量 `aq.CN_STOCK_STAMP_TAX_SCHEDULE`（2008-09-19 起 0.1%、2023-08-28 起 0.05%，卖出单边）。`stamp_tax_rate` 与 `stamp_tax_schedule` 同时传会报错；`InstrumentConfig.stamp_tax_rate` 按品种覆盖的仍是固定税率；`run_from_checkpoint` 续跑沿用存档里的时间表。ChinaMarket 与 SimpleMarket 都支持；自定义 `MarketModel` 不受影响。
- **`ChinaStockConfig.slippage_price_bounds`（#530）**：缺省 `"limit_only"` 行为不变；设为 `"bar_hl"` 时，股票/基金 bar 撮合的含滑点成交价钳在当根 `[最低价, 最高价]` 内，窄幅 bar（开盘价等于最高价或最低价）上滑点不再产生当根没有出现过的价格。
- **`run_backtest(zero_volume_orders="keep_intraday")`（#530）**：下一根 bar 成交的订单遇到该标的的零量 bar 时，缺省（`"reject"`）按停牌拒单，行为不变；设为 `"keep_intraday"` 后，订单在创建的那个交易日内继续挂着，留到下一根有量的 bar 撮合，分钟线上个别分钟没有成交的品种不再丢单，自定义撮合器在零量 bar 上返回 `None` 后也能在下一根 bar 再次撮合。到下一交易日的第一根 bar 仍是零量时拒单，日线上的停牌照旧拒单；当日没等到有量 bar 的 `TimeInForce.Day` 单收盘过期。取值随存档保存，`run_from_checkpoint` 续跑自动沿用。
- **成交记录带滑点前的基准价 `raw_price`（#530）**：回测内置撮合的 `Trade.raw_price` 与 `executions_df["raw_price"]` 是加滑点、涨跌停与 `bar_hl` 钳制之前的撮合基准价，`price - raw_price` 即这笔成交的滑点。实盘回报、交割与到期、自定义撮合器没有给出时为 `None`（表里为 NaN）。`Trade(...)` 多一个可选的 `raw_price` 参数。

### Changed

- **流式文件 `DataFeed` 的回测里登记 `schedule_daily` / `schedule_weekly` / `schedule_monthly` 改为报错**：`DataFeed.from_csv` / `from_parquet` 无法枚举数据、推不出交易日列表，此前定时任务被排到真实的今天之后、整场回测静默不触发。现在登记时抛 `RuntimeError`，提示改传 DataFrame 或用 `add_arrays` / `add_bars` 装入。
- **A 股 `broker_profile` 模板的印花税改为按成交日查表**：`cn_stock_standard`、`cn_stock_t1_low_fee`、`cn_stock_sim_high_slippage` 默认带 `CN_STOCK_STAMP_TAX_SCHEDULE`，2023-08-28 之前的卖出按 0.1%、当日起按 0.05%（此前全程 0.05%）。用这些模板回测 2023-08-28 之前行情的结果会变化（印花税多收一倍）；显式传了 `stamp_tax_rate` 的回测不变。引擎规则版本升至 2.9.0。
- **全局 `ticks` 滑点按每个标的自己的最小变动价位换算**：`run_backtest(slippage={"type": "ticks", ...})`、`run_from_checkpoint` 续跑与 `run_live` 的 paper 会话此前要求所有标的的 `tick_size` 相同，股票（0.01）与 ETF（0.001）混合的组合直接报 `requires a single shared tick_size`。现在由引擎在撮合时按成交标的的 `tick_size` 换算，例如 2 跳对股票是 0.02 元、对 ETF 是 0.002 元。全部标的 `tick_size` 相同时结果不变。引擎 `set_slippage` 新增 `"ticks"` 类型。

### Fixed

- **自建 `DataFeed` 下 `schedule_daily` / `schedule_weekly` / `schedule_monthly` 与 `on_cross_section` 不触发（#528）**：传入 `add_arrays` / `add_bars` 装好的 `DataFeed`（以及同时含 `Bar` 与 `Tick` 的列表）时，交易日列表为空，定时任务被排到真实的今天之后、横截面回调没有截面时刻，整场回测都不触发且没有提示。现在从 feed 里尚未投递的 K 线推出交易日与截面时刻，触发日期和时刻与传 DataFrame 一致；`run_from_checkpoint` 续跑段同样生效。
- **`run_from_checkpoint` 续跑段重新应用 `ChinaStockConfig`**：此前续跑不下发股票/基金的撮合开关，`enforce_tick_size=False`、涨跌停拦截（`enforce_price_limit`）在续跑段静默回到缺省，分段回测与一次跑完的结果不一致。现在配置随存档保存，续跑自动沿用；续跑时传入的 `config.china_stock` 优先。旧存档里没有这份配置，续跑时需要重新传。
- **滑点大于价格时卖出成交价不再出现 0 或负数**：卖出价现在不低于 1 个 `tick_size`；成交基准价本身低于 1 跳时不低于基准价，不会抬高卖价。只在滑点超过价格的极端设置下生效（例如 1 元固定价差作用在 1 元以下的 ETF 上），正常设置的结果不变。滑点后的成交价仍不按 `tick_size` 取整，按比例设置的小滑点不会被放大或抹掉。引擎规则版本升至 2.8.1。

## [0.4.24] - 2026-12-15

### Changed

- **未声明 `freq` 的带时刻日线及更长周期 K 线自动补区间**：时间戳打在 15:00 等非 0 点时刻的日线、周线、月线（DataFrame、`List[Bar]`、`DataFeed`、续跑与 replay）不再按“时间戳前 1ns”判时段、按收盘集合竞价撮合。引擎识别后与只有日期的数据同口径补“时间戳−24h”的 bar 区间：`ctx.session` 为连续竞价，`NextOpen` 市价单按下一根开盘价成交，限价/止损按最高最低价比对，`simulate_ticks` 每根生成四个模拟 tick，与显式传 `freq` 一致；仍会告警一次建议显式声明周期。判据为同一标的行数 ≥2、相邻时间戳间隔 ≥20 小时、没有本地 0 点的行，且出现过的每个时刻都不落在连续竞价；各根的时刻不必相同，半日市提前收盘的数据同样识别。时间戳不改写：打在 08:00、16:00 等非收盘时刻的日线此前落在闭市、订单不成交，现在同样补区间并按下一根开盘价成交。调用方自建的 `DataFeed` 同样处理：尚未投递、没带区间的 K 线按同一判据补，自带 `interval_start` / `interval_starts` 的不覆盖，传不传 `freq` 都一样（`freq` 对 `DataFeed` 仍只注入 `self.freq`）；为此 `DataFeed` 新增 `pending_bar_index()` 与 `fill_interval_starts()`。单根数据、混有本地 0 点或盘中时刻的数据不受影响。引擎规则版本升至 2.8.0，依赖收盘集合竞价成交价的回测结果会变化。
- **调用方自建的 `DataFeed` 没按时间排序时自动排序并告警**：逐个标的 `add_arrays` / `add_bars` 之后没有调用 `feed.sort()` 时，feed 里的 K 线是“标的在前、时间在后”的顺序。此前 `run_backtest` 与 `run_from_checkpoint` 照原样回测，不报错也不告警：`on_bar` 不按时间到达，结果不可信，且明显变慢（1000 个标的 × 500 天实测慢约 13 倍）。现在检测到乱序时先按时间戳排序（时间戳相同按标的名）再回测，并告警一次，建议装完数据后显式调用 `feed.sort()`；已排序的 feed 不受影响。`DataFeed` 新增 `is_sorted()` 供自查，流式文件与实时数据源视为有序。

## [0.4.23] - 2026-12-14

### Fixed

- **pandas 3.1 下不再触发 `Pandas4Warning`**：回测结果整理、数据适配和示例、文档里的 `inplace=True`（`set_index`、`sort_index`、`rename`、`eval`）全部改为赋值写法，行为不变。pandas 3.1 起这些写法报弃用告警，pandas 4 将移除。

## [0.4.22] - 2026-12-11

### Changed

- **`aq.Indicator` 指标脚本里，基础周期指标省略 `intrabar` 时默认开启**：`self.I(..., intrabar=)` 的缺省值由 `False` 改为 `None`（按脚本类型取默认）。指标脚本里不写 `freq=` 的增量指标，在未收盘 K 线（行情网关 `add_forming_bar`）与 tick/bar 双流的真实 tick 上给出临时值，发出 `confirmed=false` 的指标点，`on_forming_bar` / `on_tick` 里 `[0]` 是临时值；`on_bar` 里读到的仍是确认值，`indicator_df()` 等出口不变。不受影响的：`aq.Strategy` 里省略仍是关闭；窗口周期指标（`freq=`）与预计算指标不随脚本类型开启；纯 tick 会话里 tick 照旧 `update()`；`simulate_ticks` 的模拟 tick、纯 K 线回测、`replay` 与历史回放上不试算。指标脚本里不想要临时值写 `intrabar=False`。规则版本与指标流协议版本不变。

## [0.4.21] - 2026-12-11

### Added
- **`Strategy.on_forming_bar` 把 `self.draw` 的图形画到未收盘 K 线上**：实盘每收到一帧未收盘基础 K 线调用一次（与 `intrabar` 指标试算同一入口，在其之后），`bar.timestamp` 与收盘后 `on_bar` 收到的一致，`self.I(name)[0]` 是该标的未收盘 bar 上的临时值。只用于实时显示：回调里画的图形是临时的，下一帧没再画就被删除或还原（改过的对象恢复成上一帧的状态），收盘前全部回滚，再由 `on_bar` 画确认图形；回调里不能下单（抛 `RuntimeError`），用户自己写入的状态不会被回滚。回调异常只经 `on_error` 转发一次，不中断实盘会话。不受 `warmup_period` 限制；回测、`replay` 与历史回放不触发；没覆盖该回调的策略行为不变。
- **流协议 1.12 → 1.13**：绘图消息的 `drawing` 对象新增 `confirmed` 字段，`false` 表示画在未收盘 K 线上的临时图形（框架在下一帧或收盘时删除/还原），消费方不应把它落库为历史；字段缺省视为 `true`。按 1.12 实现的消费方可以忽略该字段。

### Changed
- **polars 改为选装依赖 `akquant[factor]`**：polars 只被因子表达式引擎使用，已从必装依赖移到选装 extra。`import akquant` 与回测主路径不受影响（实测导入时不加载 polars）；未安装 polars 时 `import akquant.factor` 抛出带 `pip install "akquant[factor]"` 提示的 `ImportError`。`run_backtest` 传入 `polars.DataFrame` 或使用 `akquant.factor` 需自行安装该 extra；`akquant[full]` 与开发依赖仍包含 polars。这一改动对依赖 polars 被顺带安装的用户是破坏性的。

### Fixed
- **`ListParam` 的默认值没有进入参数 schema**：默认值经 `default_factory` 提供，`get_strategy_param_schema` 导出的 JSON Schema 里该字段没有 `default`，按 schema 渲染参数表单的界面只能显示空列表。现在 schema 带上 `default`（未给默认值时为 `[]`）；策略实际拿到的默认值与校验行为不变。

### Documentation
- 策略指南新增「给函数式策略传参数」一节（经 `context` 传入，0.4.20 起写成 `run_backtest` 关键字参数会报错）；教材第 5、11 章与常见误区附录同步；教材第 5 章说明 `self.I(color=...)` 的颜色随指标流下发
- 更正 API 参考里绘图消息示例的 `schema_version`（1.11 → 1.12），以及英文策略指南里 `instruments_config` 的传法说明

## [0.4.20] - 2026-12-09

### Added
- **流协议 1.11 → 1.12**：指标流的 point 与每个 snapshot item 新增 `color` 字段，值与 `result.indicator_definitions` 的 `color` 列相同，空串表示没有声明颜色。candle 指标的四个分量带同一个颜色，表示整根 K 线用这一种颜色画。按 1.11 实现的消费方可以忽略该字段。

### Changed
- **`run_backtest` 收到用不上的关键字参数时不再静默丢弃**：传策略实例或函数式策略时，多余的关键字参数（参数名拼错，或把只能经 `config` 传入的配置直接传进来）过去被直接丢掉，回测照常跑完但配置没有生效。现在与传策略类时一致：`strict_strategy_params=True`（默认）抛 `TypeError`，为 `False` 时告警后忽略。引擎经 `**kwargs` 读取的参数（`multiplier`、`margin_ratio`、`tick_size`、`asset_type`、`instruments` 等）不受影响，并且传策略类时不再被误判为未知策略参数。把 `instruments_config` 直接传给 `run_backtest` 时，报错会指出正确传法 `config=BacktestConfig(instruments_config=...)`。

### Fixed
- **`self.I(color=...)` 声明的颜色没有进入指标流**：颜色此前只写进 `result.indicator_definitions`，流事件不带，只靠流建图的消费方（实盘会话）拿不到声明的颜色，`to_lwc_update` 的 `color` 也恒为 `None`。现在回测与实盘的流事件都带 `color`。
- `run_backtest` 的文档字符串把 `instruments_config` 列为直接参数，实际只能经 `BacktestConfig` 传入，已更正。

## [0.4.19] - 2026-12-08

### Added
- **`self.draw` 的图形可以画在附图上**：`draw.line` / `box` / `label` / `polyline` / `fib` 新增 `pane` 参数，含义与 `self.I(pane=)` 相同（`0` 主图，`>=1` 本脚本内的附图编号）；画在附图上时点的 `price` 是该附图刻度上的数值。对象画在同一个 owner、同一个 `pane` 的指标曲线所在的附图上，该附图没有任何要画的指标时图形不显示并告警一次。`draw.table` 不变，始终在主图。`result.viz.review()` 已支持：附图上的图形按该附图的刻度绘制，纵轴范围并入图形的数值。示例 `examples/85_sub_pane_drawings.py`。
- **流协议 1.10 → 1.11**：drawing 消息里 `drawing.pane` 可以 `>=1`（此前恒为 `0`）；按 1.10 实现的消费方应忽略 `pane` 不为 `0` 的对象。

### Changed
- **`overlay=False` 的指标脚本里，`self.draw` 省略 `pane` 时画在自己的附图上**（此前一律画在主图），与 `self.I` 共用同一条默认规则。这类脚本里按价格画在主图的图形需要补 `pane=0`，或在类定义行写 `overlay=True`。策略和 `overlay=True` 的指标脚本不受影响。

## [0.4.18] - 2026-12-08

### Added
- **`run_backtest(window_preload=)` 可以传函数按需取日线**：调用方事先不知道策略是否订阅了日线、周线、月线窗口时（如回测平台），传 `f(symbols, freq, count)`，只有策略确实订阅了这些窗口才调用一次（`freq` 恒为 `"1d"`，`count` 为建议根数，算法同实盘自动预热），返回基础数据之前的日线；函数抛出的异常原样向外抛。`run_grid_search` 同样接受：在派发参数组合之前调用一次，取到的日线供全部组合共用，函数不进工作进程。建议根数除静态分析外，还会在全新的指标副本上试喂数出就绪根数，周期来自策略参数（如 `SMA(self.params.n)`）时也能取够，实盘自动预热同样受益。
- **实盘自动用日线预热日线、周线、月线窗口**：行情源在 `GatewayBundle.period_history_provider`（`(symbols, freq, count) -> list[Bar]`）上提供按周期取历史的函数时，只要有策略订阅了 `"1d"`、`"1w"` 或 `"1mon"` 窗口，`run_live` 启动时就向它取日线预热，根数为 `min(10000, ceil(max(30, 1.5 × 指标周期) × 最粗订阅周期折合的交易日数))`（周按 5、月按 23 个交易日计），`preload_bars=0` 关闭；也可以用 `run_live(window_preload={"1d": 日线数据})` 直接给。与基础周期历史预热并存时，基础历史第一根 bar 所在的交易日只要已被基础历史走完，就以日线为准，不用盘中开始的残缺 bar 攒。会话中历史被整体替换（`replace_history`、`history_refresh="pre_open"`）时，新数据之前的窗口历史由会话保留的日线重建，自动刷新会连同日线一起重拉。取日线失败只告警。
- **回测用日线给日线、周线、月线窗口预热 `run_backtest(window_preload={"1d": 日线数据})`**：窗口历史此前只能在运行中由基础 bar 聚合，基础数据是 1 分钟线时，月线上的 20 周期指标要有值就得加载 20 个月的分钟数据。现在基础数据之前的这段历史可以由现成的日线提供：日线归一到所属交易日后写入 `"1d"` 窗口历史，并聚合出 `"1w"`、`"1mon"` 窗口，同时推进 `self.I(..., freq=)` 指标；不触发任何回调、不撮合、不写基础周期历史、不计入 `warmup_period`。不早于基础数据第一根 bar 的日线丢弃（这些交易日由基础数据聚合），衔接处正在形成的周、月窗口由基础 bar 接着并入；传了 `start_time` 时，预热日线之后、`start_time` 之前由基础数据聚合出的窗口同样推进这些指标。键只能是 `"1d"`；多标的按基础数据里最早的一根 bar 统一截断；复权口径须与基础数据一致。目前只有 `run_backtest` 支持，`run_live` 与 `run_from_checkpoint` 不支持。不传该参数时行为不变。
- **`subscribe_bars` 支持周线 `"1w"` 与月线 `"1mon"`**：此前窗口周期只到日线，周、月要在策略里自己从日线合成。现在由引擎从分钟、小时或日线基础数据直接聚合，按交易日所在的自然周（周一起）、自然月分组，窗口 bar 的时间戳为该周、月最后一个交易日的收盘时刻（节假日提前收盘的周打在当周最后一个交易日，与 `run_backtest(freq="1w")` 的周线打戳口径一致），`interval_start` 为上一周、月最后一个交易日的收盘；夜盘随所属交易日归组（周五夜盘归下一周）。基础周期已知时在该周、月最后一个交易日收盘那根基础 bar 上即时闭合，收盘 bar 缺失时在当日日终闭合。`on_window_bar` / `callback`、`current_window(freq="1w")`、`get_history(freq="1w")`、`self.I(..., freq="1w")`、独立的 `WindowAggregator("1w")` 以及回测、实盘、历史预加载同样适用。只接受 `"1w"`、`"1mon"` 两种写法（`"2w"`、`"1m"`、`"1q"` 等报 `ValueError`）；没有可用交易日历（如超出日历覆盖范围）时退回按本地日期所在的周、月分组，等下一周、月的第一根 bar 到达才闭合；会话结束时强制闭合的未满窗口，时间戳仍是该周、月最后一个交易日的收盘。基础数据本身是周、月、季、年线时仍不能再声明窗口周期。其余周期的结果不变，引擎规则版本不变。

## [0.4.17] - 2026-12-06

### Added
- **MCP 服务工具增强**：`run_backtest` 的 `config` 从 13 个字段扩到 29 个（转账费、佣金策略、成交量上限、`sessions` / `trading_calendar`、`catalog_path`、`risk_config`、策略级风控与 `strategy_id` 等，路径字段按项目根目录解析）；API 检索收录 `akquant.option`、`akquant.talib` 子模块函数与 `Strategy.state_variables`，下划线开头的私有别名不再占用搜索结果；新增 `list_datasets`、`list_runs`、`compare_runs` 三个工具；新增期权与 Greeks、风险限额、绘图、实盘状态变量四篇指南。

### Fixed
- **MCP 服务经大模型端到端试跑后修正的几处问题**：`search_api` 现在也能搜到 `self.option` / `self.draw` 上的方法（此前 `portfolio_greeks`、`draw.label` 搜不到）；`Strategy.state_variables` 带上了说明，没写文档的内部注解不进索引；期权指南改用实际的 `strike_price` / `expiry_date` / `underlying_symbol` 与 `BacktestConfig(instruments_config=...)`；风险限额指南更正为“触发策略级回撤或日亏损限额后**平仓单同样被拒**，持仓留在手里，它不是止损”（新增两条回归测试锁定该行为与日亏损按交易日重置）；`check_strategy` 的 `bad-call-args` 提示不再整段贴出签名，改为区分可用位置参数与关键字参数、多出的位置参数需改用关键字，并指向 `get_api` 查完整签名。

### Changed
- **内置交易所日历覆盖到 2027-12-31（`__engine_rule_version__` 升至 2.7.2）**：2027 年的休市安排此前还没进交易日历数据源，覆盖范围止于 2026-12-31，2027 年的节假日会被当作交易日（照常开日、结算，并触发交易日钩子与每日定时任务）。生成脚本现补入国务院办公厅 2026-11-05 通知的 2027 年休市安排（18 个休市工作日），数据源纳入该年度后删除脚本里的这张表即可。中国时区不传 `trading_calendar=` 时生效，回测与实盘都受影响。

### Documentation
- 策略指南补充合成价的用法：`akquant.talib` 的 `MEDPRICE`（hl2）、`TYPPRICE`（hlc3）、`AVGPRICE`（ohlc4）、`WCLPRICE` 及在回测里经 `PrecomputedIndicator` 接入 `self.I()` 的写法。

## [0.4.16] - 2026-12-06

### Added
- **实盘策略状态变量的保存与恢复 `run_live(state_store=...)`**（#478，思路来自 @wmysteel 的 PR）：实盘进程重启后，策略自己的变量（阶段标记、计数器等）此前只能从头开始。现在在策略类上用 `state_variables = ("phase", ...)` 列出属性名，并给 `run_live` 传状态文件路径或带 `load()` / `save(data)` 的存储对象，这些属性在每批成交回调之后、会话结束时与策略调用 `self.save_state()` 时保存，下一次会话在 `on_start` 之后恢复。新增导出 `akquant.StateStore`（存储协议）与 `akquant.JsonFileStateStore`（内置文件存储：临时文件 → `fsync` → 原子替换）。只接受存取一次后不变样的取值（数、字符串、布尔、`None`、列表、字符串键的字典）；整数键字典、元组、`NaN`、numpy 标量等在启动时使会话起不来、在运行中使该次保存跳过并记 ERROR，不做静默转换。持仓、资金、委托不在保存范围内，以柜台为准；下单后成交前崩溃的情形需策略在下单后自行调用 `save_state()` 并在重启后与柜台持仓核对。不传 `state_store` 时行为与此前完全相同；回测不受影响，`__engine_rule_version__` 不变。经柜台成交（`broker_live`）触发保存的路径只有针对事件桥的单元测试，没有在实盘或仿真环境验证。详见 API 参考“实盘策略状态变量的保存与恢复”。

## [0.4.15] - 2026-12-06

### Added
- **自动刷新历史的等待时限可配置 `run_live(history_refresh_timeout=...)`**（#484 的后续）：`history_refresh="pre_open"` 等 `history_provider` 返回的总时限此前固定为 20 秒，标的较多时可能不够。现在可以传入秒数，缺省仍是 20；须为有限的正数，否则在入口抛 `ValueError`。等待期间会话不处理任何事件，而盘前时点之后紧接着就可能有集合竞价行情，不宜设得过大；标的很多时更稳妥的做法是让 `history_provider` 内部分批并发拉取。超时当天不刷新、只记告警、下一个交易日再试的行为不变。内部常量 `PROVIDER_TIMEOUT_SECONDS` 改名为 `DEFAULT_PROVIDER_TIMEOUT_SECONDS`。回测不受影响，`__engine_rule_version__` 不变。

- **引擎运行中登记合约的通道 `Engine.instrument_port()`**：实盘会话跨夜盘、日盘连续运行时，交易所新挂的合约（如期权新行权价）此前无法在会话中登记进引擎（`run()` 期间引擎对象被独占，不能再调 `add_instrument`），对它下的单会因 `Instrument not found` 被拒。新增 `InstrumentPort`：在 `run()` 之前取出，之后可在任意线程调用 `port.register([Instrument, ...])`；引擎排空事件通道时登记，先于同一通道里随后到达的委托，同名合约按新参数覆盖。登记后风控、保证金、撮合与交易时段（含期权跟随标的期货的时段表）按新的合约表生效。这是引擎层的构件：**`run_live` 目前没有暴露它**，行情订阅与策略侧的合约快照（`get_instrument()`、`self.option`）也不随之更新，当前交易日已排程的盘前、收盘等生命周期时点也不重排（下一个交易日起按新的合约集合排程），后续另行接入。通道的设计取自 wmysteel 的 #469。回测路径不产生这个事件，`__engine_rule_version__` 不变。

### Fixed
- **CTP 持仓查询的昨仓数量不再包含当天已平掉的昨仓**：此前昨仓取柜台的 `YdPosition`，该字段是上日持仓，当天平掉昨仓后不减少。例如上日持仓 5 手、当天平昨 2 手又开今 2 手，查询结果是今仓 2、昨仓 5（总持仓却是 5），`auto` 委托按它拆平今、平昨腿时会报出超过实际可平量的平昨单，被柜台拒单。现在当前昨仓 = `Position − TodayPosition`：今昨合并成一行的交易所直接成立；今昨分行的上期所、能源中心，昨仓行的 `TodayPosition` 为 0，得到该行的 `Position`（与 vn.py 的 CTP 网关口径一致）。由 wmysteel 在 #476 中指出并给出修正。
- **CTP 账户、持仓、成交查询改为串行，并在被流控时重发**：三类查询各只有一份结果字段，而恢复线程与策略线程都会发起查询，两个线程同时查同一类时后一个会清掉前一个的结果；CTP 查询每秒限 1 次，超出时请求函数返回 `-3`（未处理请求过多返回 `-2`），此前直接抛错。现在同一时刻只有一个查询在途（从发出到收完回报）；遇到 `-2` / `-3` 每隔 1 秒重发，共发 5 次仍被流控才抛错并写明返回码含义，其他返回码不重发。副作用：查询排队时调用方会等待，最长约为前面各查询的超时与重发间隔之和。取自 wmysteel 的 #476。
- **CTP 行情：会话运行中 `Strategy.subscribe()` 新增的合约现在立即有行情**：此前行情适配器的 `subscribe()` 只改了本地的订阅列表，没有向行情前置发订阅请求，登录之后新增的合约要等到断线重连才开始推行情。现在已登录时立即订阅新增的合约、退订移除的合约；登录前与断线期间只记下订阅集，登录时整体订阅。订阅集没有变化时不发请求；请求没有发出（返回非 0）时记 ERROR、不抛异常。取自 wmysteel 的 #469。
- 以上三项只有针对假柜台接口的单元测试，没有在 CTP 实盘或仿真环境验证。回测不受影响，`__engine_rule_version__` 不变。

## [0.4.14] - 2026-12-05

### Fixed
- **实盘委托价去掉浮点尾差后再报给柜台**：`3.1690000000000005` 这类与合法价位只差浮点尾差的委托价，本地校验按容差放行后此前原样发给柜台，被柜台按十进制精确校验拒单（实测 ETF `510050.SH` 报 `委托价 3.1690000000000005 不符合最小变动单位 0.001`）。现在报单前把容差内的价格落回 tick 网格（发出 `3.169`），前置风控、审计流水与报单用同一个价格；对所有登记了 `tick_size` 的标的生效（含本地不做 tick 校验的期权、期货）。只去尾差不取整：真正未对齐的价格照旧拒单（股票、基金）或原样交给柜台（其余品种）；标的未登记或 `tick_size <= 0` 时不处理。回测不受影响，`__engine_rule_version__` 不变。
- **`Instrument` 的浮点属性读回值不再带二进制尾差**：`Instrument(tick_size=0.001).tick_size` 此前读回 `0.0010000000000000002`（`multiplier`、`margin_ratio`、`lot_size`、`strike_price` 同理），策略用它自行计算委托价会把尾差带进价格。现在读回值与传入的浮点数一致。内部存储与撮合计算不变。

## [0.4.13] - 2026-12-04

### Added
- **实盘可编程停止入口 `StopFlag`**：`run_live(stop_flag=...)` 接受 `akquant.StopFlag`，任意线程调用 `set()` 后会话在主循环的下一次管线步进时按正常路径结束（行情停摆时最多等一个行情等待超时，约 1 秒）：flush 尾部窗口、触发 `on_stop`，不抛异常。适合进程内嵌会话按会话触发停止，不再依赖进程信号或只能给定未来时刻的 `duration`；一个标志只用于一次会话，重跑请新建。不传标志时行为与之前完全一致，`__engine_rule_version__` 不变。中英文实盘快速上手指南新增「按会话停止」小节。
- **A 股涨跌停撮合拦截 `ChinaStockConfig(enforce_price_limit=True)`**（#504）：行情 DataFrame 里的涨跌停价数值列（默认 `limit_up` / `limit_down`，可配置列名）随 bar 进入引擎，撮合时按板拦截。买单成交价达到涨停价、卖单达到跌停价时本根 bar 不成交；不拒单不成交，`Day` 单继续挂着等后续 bar，`IOC` / `FOK` 当根撤销。成交价先被钳制到 `[跌停价, 涨停价]`，滑点不会产生板外成交价。`price_limit_mode="strict"`（缺省）触板即拦（RQAlpha 口径）；`"one_word"` 只在整根 bar 贴板时才拦，盘中打开过板即放行。涨跌停价缺失、`NaN` 或非正数时放行，不模拟排队位置；只作用于股票与基金的 bar 撮合，期货、期权等其他资产类型以及 tick、`simulate_ticks` 生成的模拟 tick 不拦截。缺省关闭，不改变已有回测结果；`__engine_rule_version__` 2.6.2 → 2.7.0。
- **复盘页与报告页支持标的名称映射 `symbol_names`**（#507）：复盘页下拉框、报告页归因表与 K 线复盘图标题此前只有代码。`result.viz.review()`、`plot_kline_review()`、`build_review_payload()` 与 `result.viz.report()`、`plot_report()` 新增 `symbol_names=`（`{代码: 名称}`），命中的标的显示为 `600519.SH · 贵州茅台`。akquant 不维护证券主数据，名称由调用方提供（如策略配置的 `universe[].name`、券商合约静态信息）；映射未命中的代码退回纯代码，`symbol` 取值与 `initial_symbol` / `plot_symbol` 的选择逻辑不变。复盘页不传参时 payload 与之前完全一致（不新增 `name` 键）；报告侧名称经 `html.escape` 转义。`symbol_names` 也接受 `pandas.Series`（如 `df.set_index("code")["name"]`）。

### Docs
- **新增期权 Greeks 限额示例**：`examples/83_option_greek_limits.py` 用 `pre_trade_checks` 在下单前按 `delta` / `vega` 上限检查，下单后敞口由 `self.option.portfolio_greeks()` 加上本笔委托的 Greeks 得到（与策略看到的数值同源）；演示同一回调里第二笔计入第一笔的在途量、超限只拒加仓而减仓照常放行、收紧上限立即生效并在减到限额内后恢复加仓。中英文策略指南的下单前检查小节加了指向。不改引擎。
- **数据指南新增“外部数据按可得时间对齐”**（#505）：中英文数据指南 4.4 节说明情绪分数、公告、评级等外部数据为何不能按日期拼到 K 线上，以及如何用 `pandas.merge_asof` 按采集时刻对齐（只匹配 K 线结束之前已拿到的最新记录，缺失保留 `NaN`、实测的 `0` 保留 `0`），对齐后的数值列经 `bar.extra` 在策略里读取；新增示例 `examples/82_point_in_time_join.py`，与按日期拼接的结果逐行对比。不改引擎。

### Fixed
- **下单前检查拒掉的委托不再计入投影持仓**：`pre_trade_checks` 的拒单在提交时命运已定，但同一回调内 `get_projected_position`、`order_target*` / `close_position` 与 `get_buying_power` 此前仍把它按在途委托计入，导致后续委托的下单前检查连坐拒单、目标仓位算出额外的反向单。现在拒单的订单号随本回调记录，不参与投影持仓与买入力计算；正常提交的委托照旧计入。`__engine_rule_version__` 2.7.0 → 2.7.1。
- **报告标题 HTML 转义**：`plot_report(title=...)` / `result.viz.report(title=...)` 的标题此前原样写入 `<title>` 与 `<h1>`，现统一转义，避免标题含 `<`、`&` 等字符时破坏页面结构或注入标签。

## [0.4.12] - 2026-12-04

### Added
- **策略绘图支持预测点 `offset`**：绘图点除了 `(time, price)` 元组，也可以写成 `{"time": ..., "price": ..., "offset": n}`。`offset` 是相对基准 bar 的整数根数（`-10000～10000`，正数向未来、负数向历史），最终索引为「不晚于 `time` 的最后一根 bar 的索引 + offset」；索引越过最后一根 bar 时保留并向右外推，因此可以把策略推演出的预测值画在 K 线右侧。纯未来时间戳仍吸附到最后一根，画预测请用 `offset`。同一身份再次绘制即整体覆盖，回测与实盘语义一致。
- **`draw.polyline` 新增 `style`**：`solid` / `dashed` / `dotted`，与 `draw.line` 同名同义；预测曲线通常配 `dashed`。

### Changed
- **复盘页绘图渲染**：带 `offset` 的点按「`offset` × bar 间距」向右外推，右侧可视范围按当前标的最大正 `offset` 预留 `max(5, 最大 offset + 2)` 根；价格轴范围并入当前标的绘图点的价格，避免预测价超出 K 线区间时被纵向裁掉。
- **流协议 1.9 → 1.10**：drawing 消息的每个点新增可选 `offset`，为 0 时省略；旧消费方忽略该字段即可。live_server 的协议常量同步。
- **文档与示例**：中英文可视化指南补充 dict 点与 `offset` 用法、`polyline` 线型与限制；`qmf/docs/integration/策略绘图对象-前端与回测服务对接规范.md` 更新点结构、坐标规则、右侧留白与价格轴要求；示例 78 增加一条 20 根虚线预测曲线。

## [0.4.11] - 2026-12-02

### Added
- **策略侧期权方法：期权链扩列、`greeks`、`select`、`portfolio_greeks` 与 `hedge_delta`**：定价内核接上 `self.option`，期权策略可以直接按标的或合约取隐含波动率与 Greeks、选合约、汇总组合 Greeks 并用期货对冲 Delta。
    - `option.chain` 在原有 9 列之后追加 `implied_vol`、`delta`、`gamma`、`vega`、`theta`。商品期权（标的登记为 `FUTURES`）取标的期货最新价作远期；股指、ETF 期权按同一到期的认购、认沽价格用平价关系反推远期，每个到期日单独反推。算不出的合约（没有行情、`"mid"` 取不到中间价、已到期、价格不高于内在价值等）对应列为 NaN。
    - `option.greeks(symbol)` 返回 `delta`、`gamma`、`vega`、`theta`、`rho`、`price`、`implied_vol`；`option.select(underlying, expiry, delta=...)` 按目标 Delta、`atm=0/±1` 按平值档位选合约。
    - `option.portfolio_greeks(underlying=None)` 返回 `delta`、`gamma`、`vega`、`theta`、`net_position_value`；Delta 含期货持仓（数量 × 合约乘数），`net_position_value` 为期权持仓净市值。`option.hedge_delta(symbol, target_delta=0, hedge_symbol=None, hedge_ratio=None)` 汇总该标的的期权 Delta 与对冲标的现有持仓，返回按 `lot_size` 取整的期货交易数量（负数为卖出），`target_delta=0` 对冲到 Delta 中性；对冲标的默认用期权的 `underlying_symbol`，用报价单位不同的合约跨标的对冲（如 ETF 期权用股指期货）时须给 `hedge_ratio` 换算。两者都按投影持仓计算，同一回调里连续下单不会重复对冲；按标的汇总不含跨标的对冲。
    - 算不出 Greeks 时报错并写明原因（单个合约为 `<合约代码>: <原因>`，多个合约列出前 5 个并汇总其余个数），不按 0 计、不返回 NaN。
    - 配置放在 `self.option` 上，可在 `on_start` 或任意回调里设置：`rate`（默认 0.03）、`price_source`（`"last"` 默认 / `"mid"` 买一卖一中间价）、`model`（`"black76"` 默认 / `"baw"` 美式近似）、`refresh_interval`（默认 1 秒）。间隔内首次调用时整批算出全部已登记标的的期权链并复用，缓存按（取价方式、利率、模型）区分；设为 0 则每次按当前报价只算所需标的。切换配置后缓存失效；有合约算不出的批次不进缓存，下一笔行情到达后会重算。
    - 盘口缓存改为惰性维护：只有访问过 `self.option`（或直接读过 `_last_quotes`）的策略才逐 tick 记录买一卖一，其余策略每笔 tick 不再写入；模拟 tick 不含盘口，不写入。
    - 新增示例 `examples/81_option_chain_greeks.py`：合成商品期货、期权与现货指数，做多平值跨式并每日用期货对冲 Delta，不联网。
- **策略上的期权对象 `self.option` 与公开的 `Strategy.get_projected_position`**：`self.option` 提供 `expiries`、`contracts`、`chain`、`positions`、`days_to_expiry`，按标的列出已登记的期权合约、到期日、期权链（含最新价、持仓、投影持仓）与期权持仓，回测、模拟盘、实盘柜台口径一致；首次访问时才创建，不访问时行为不变、也不逐笔写盘口，访问器不入存档。`Strategy.get_projected_position(symbol=None)` 公开已有的投影持仓读数（已结算持仓叠加在途委托与本次回调刚提交的委托），对股票、期货同样可用。定价与 Greeks 见下一条。`Instrument` 新增只读属性 `option_type`、`strike_price`、`expiry_date`，`run_live` 的合约快照因此能读到期权的类型、行权价、到期日与标的。
- **下单前检查 `pre_trade_checks`**：`run_backtest(pre_trade_checks=[...])` 与 `run_live(pre_trade_checks=[...])` 可以注册自己的下单前检查（单笔数量上限、报单频率、自成交、开仓次数等），不需要改引擎。一条检查是一个可调用对象 `check(order, strategy)`，`order` 是只读的 `akquant.PreTradeOrder`（标的、买卖、已定出的数量、限价、参考价、委托类型、开平、只减仓、标签、策略 id），返回 `None` 放行、返回字符串拒单。
    - 回测、模拟盘、实盘柜台三种运行方式走同一套逻辑，对本次运行的全部策略（含各槽位）生效：在数量已定、拆开平腿之前按列表顺序执行，第一条拒单即停；先于策略级限额与内置风控，被拒的委托不再进入它们。一笔会拆成平仓加开仓两条腿的反手单只检查一次。
    - 拒单的呈现与内置风控拒单相同：回测与模拟盘里委托记为 Rejected（`reject_reason` 为 `"<检查名>: <原因>"`）、触发 `on_order` + `on_reject`、发 `risk` 流事件；实盘柜台下不向柜台报单，触发 `on_order` + `on_reject`，下单回执为空且 `failure="rejected"`。
    - 检查抛异常或返回值不是 `None` / 字符串时：回测抛出并终止；模拟盘与实盘按拒单处理并记日志，不在检查失效时放行。
    - 检查不能修改委托。`place_bracket` 的止损止盈子单、强制平仓、到期处理、模拟盘下外部信号通道送入的委托与撤单不经过检查；止损单在提交时检查一次，触发后不再检查（实盘柜台下被拒的止损单不登记进本地簿）。
    - 减仓、平仓委托同样经过检查。`close_position` / `order_target*(…, 0)` 平仓前要先撤 bracket 止损止盈子单：有检查时先检查平仓委托，被拒则子单不撤。
    - 检查应当无状态：同一个检查对象被本次运行的全部策略共用。它针对经策略公开下单接口提交的委托，不是防范策略代码本身的安全边界。
    - 不传或传空列表时行为与结果同之前完全一致。检查列表不入存档，运行结束后也不留在策略实例上；`run_from_checkpoint` 同样接受 `pre_trade_checks`，续跑时需重新传入，不传则续跑段没有检查；`run_grid_search` 多进程时检查须可 pickle。
- **期权定价模块 `akquant.option`**：Black-76 欧式定价与 Greeks、美式期货期权的 BAW 近似、隐含波动率、按认购-认沽平价反推远期，以及期货交易所期权代码解析（覆盖大商所、郑商所、上期所、能源中心、广期所、中金所的代码格式，含大商所、郑商所月度期权）。Black-76 部分在 Rust 中批量计算、长数组多线程，6 核机器上 5 万个合约求隐含波动率约 10 毫秒；隐含波动率按波动率步长收敛，深度实值、深度虚值等 vega 极小的合约也能解到 1e-6 以内。顶层导出，可直接用 `aq.option`。
- **`Tick` 增加一档盘口 `bid_price` / `ask_price` / `bid_volume` / `ask_volume`**：构造时以关键字参数传入，不传为 `None`，原有构造方式不变；旧版本 pickle / 存档中的 `Tick` 还原为无报价。CTP 网关按 `BidPrice1` / `AskPrice1` / `BidVolume1` / `AskVolume1` 填充，CTP 表示无报价的 DBL_MAX 或 0 转为 `None`。

### Fixed
- **实盘柜台下没给数量的止损单不生效**：`sell(trigger_price=...)` 这类不给数量的止损单在回测里按持仓挂出，实盘柜台（`broker_live`）下却以数量 0 登记进本地止损簿，触发时报不出任何委托，等于没有止损，也没有任何提示。现在登记前先按普通单的口径定出数量（卖出取可用持仓，买入走 sizer）；定出的数量不为正时不登记、返回空回执并记一条告警。给了数量的止损单不受影响。

### Changed
- **期权卖方保证金改为模型接口**：四种保证金模型（`RATIO`、`CHINA_SINGLE_LEG`、`US_BROKER_SINGLE_LEG`、`US_BROKER_SINGLE_LEG_VOL_ADJUSTED`）由引擎里的一段分支改写为四个独立的内置模型，计算时模型还能拿到标的合约。计算结果不变，`option_margin_model` 的取值与缺省值不变；这是为后续加入交易所口径的模型做准备。

## [0.4.10] - 2026-12-01

### Fixed
- **同一个策略实例在实盘会话结束后不能再用**：`run_live` 会把策略实例上的若干回调换成包装函数（回放行情数满即停、`duration` 到点即停、回调后冲刷指标快照、信号源的拒单钩子），会话结束后没有摘掉。同一个实例再交给 `run_live` 时被上次的计数器或时限立刻中断，只处理一根 bar 就结束；交给 `run_backtest` 则直接抛 `KeyboardInterrupt`；接了指标流的实例每多跑一次就多包一层。现在这些包装在会话结束时（含会话起不来的情形）全部摘掉，用户自己挂在实例上的回调原样保留。传策略类、或每次新建实例的用法不受影响。

## [0.4.9] - 2026-12-01

### Added
- **策略只读属性 `Strategy.is_live`**（#484 的后续）：回测与实盘共用同一份策略代码时，此前没有公开接口判断“当前是不是实盘会话”，而 `replace_history` 这类接口只能在实盘会话里调用。现在 `self.is_live` 在 `run_live` 启动的会话里为 `True`（模拟盘 `trading_mode="paper"`、回放行情 `broker="replay"` 与经柜台交易 `trading_mode="broker_live"` 都算，不加区分），`run_backtest` / `run_grid_search` / `run_walk_forward` / `run_from_checkpoint` 里为 `False`。
    - 从 `on_start` 起即为本次运行的值，直到 `on_stop` 结束（实盘会话的 `on_stop` 里仍为 `True`）；主策略、各槽位策略与 `indicators=` 的指标脚本一致。函数式策略用 `ctx.is_live`，`initialize` 里也可读。
    - 策略类的 `__init__` 里为 `False`；`run_live` 返回后（含会话没能启动的情况）恢复为 `False`；不随 pickle 保存，恢复出来的实例为 `False`。
    - 只读：赋值抛 `AttributeError`，`context` 里带 `is_live` 键同样报错。**此前在策略里用 `self.is_live = ...` 存自己的标记、又没有在类里定义 `is_live` 的代码会因此报错**，请换一个属性名；策略类（含 mixin）自己定义了 `is_live` 属性或方法的不受影响，仍以策略的定义为准。
    - 只想在除权后自动换历史口径的，用 `run_live(history_refresh="pre_open")` 更省事：它只是 `run_live` 的参数，策略里不需要判断。
- **指标定义与指标流带上驱动周期 `freq`，复盘可按周期过滤**（#497）：`self.I(..., freq="1d")` 声明的窗口周期指标此前在 `indicator_definitions` 与指标流里看不出周期，日线复盘会把 1min 指标每天的点折叠成当天最后一个值一并画出。现在同一次回测可以分别出只含日线口径、只含基础周期指标的复盘页。
    - `indicator_definitions` 末尾新增一列 `freq`（原有列的顺序不变，`export_indicators()` 的导出同）：`None` 表示基础行情周期，否则是 `subscribe_bars` 的标签（如 `"1d"`、`"5min"`）。
    - `Strategy.record_indicator(..., freq=...)` 可给手写的点标注周期。标签只做去首尾空白、转小写（`"1D"` 存为 `"1d"`），空串等同 `None`，非字符串抛 `TypeError`；不做等价换算：`"60min"` 与 `"1h"`、`"1440min"` 与 `"1d"` 是不同的标签，`"1M"` 会变成 `"1m"`（月线请写 `"1mon"`）。
    - 同一个 `(owner, key)` 的周期以首个非空值为准，之后的点都带它；再给出不同的周期时忽略并记一条 WARNING（每个键一次）。回测与实盘口径一致，`replace_history` 重建前后不变。
    - 流协议升到 1.9：indicator 通道的 point 与 snapshot item 新增 `freq`，空串表示基础行情周期，更早的消息按空串处理；`akquant.lwc.to_lwc_update()` 一并带出（基础周期为 `None`）。
    - `result.viz.review()`、`plot_kline_review()`、`build_review_payload()` 新增 `indicator_freqs=`（如 `("1d",)`；`(None,)` 表示只留基础周期指标，`()` 一条都不留，传裸字符串抛 `TypeError`）与 `indicator_filter=`（收到定义行、返回是否保留的谓词）；`to_lwc_indicator_series()` 对应为 `freqs=` / `keep=`。过滤不改变 `series_key`。不传时每条 series 多一个 `freq` 键，其余不变。
    - 第三方 `IndicatorSink`：`record` 新增可选关键字 `freq`；签名里没有它的 sink 不会收到该参数，其定义的 `freq` 为 `None`。

## [0.4.8] - 2026-11-30

### Added
- **实盘会话开盘前自动刷新历史 `run_live(history_refresh="pre_open")`**（#484 的后续）：0.4.7 的 `Strategy.replace_history` 要求策略自己在 `on_pre_open` 里拉数据并调用，指标脚本与容易忘写的策略用不上。现在行情源提供 `GatewayBundle.history_provider` 时，由框架在每个交易日的盘前时点重拉、比对，有差异才替换。缺省关闭（`None` / `"off"`），关闭时行为与此前完全相同；其他取值在入口抛 `ValueError`。回测入口没有这个参数。
    - 每个交易日一次，先于会话内所有策略实例的 `on_pre_open`，不取决于策略是否重写了生命周期钩子（只声明指标的策略、`aq.Indicator` 指标脚本、多槽位会话都只触发一次）。盘中启动的会话当天不补做。
    - 对会话里已有基础周期 K 线历史的标的调用 `history_provider(symbols, count)`（`count` 取各标的当前历史根数的最大值，上限 10000），逐标的取与内存历史时间戳重叠的行比较开、高、低、收：任一价格相对差超过 `1e-4` 即判定口径已变，不比成交量；没有重叠行的标的不判定、不替换（`history_provider` 返回的 K 线的标的写法与时间戳口径须与实时 K 线一致）。口径已变但新数据末尾早于内存里最近一根 K 线的标的当天不替换并记 WARNING，等行情源补齐后的交易日再替换（手动 `replace_history` 不做这项检查）。只替换其余口径已变的标的，走与 `replace_history` 相同的路径，指标流重建标记的 `reason` 为 `"history_refresh"`（流协议版本不变，仍是 1.8）。
    - 每个交易日记一条 INFO（比对了几个标的、替换了哪几个、各多少根；口径已变的标的附重叠行数、有差异的行数、最大相对差、首个差异行的时间与字段），一个标的都没比对上时升为 WARNING 并区分“没有返回”与“没有相同时间戳”。行情源没有 `history_provider` 时启动告警一次；`history_provider` 抛异常、返回空、数据无法使用（含带 `freq` 的 K 线）或 20 秒内没有返回时记 WARNING，当天不刷新，下一个交易日再试（每日日志带拉取的标的数、每标的根数与耗时）；直接传实例声明的指标留不下初始状态时记 WARNING 并跳过当天——都不会让会话中止。tick 驱动且没有 K 线历史的会话不刷新。
    - 限制：只在盘前时点检查一次，除权因子在此之后才发布则当天不刷新，需要时自行调用 `replace_history`；刷新期间会话不处理事件（`history_provider` 在工作线程里执行，最多等 20 秒；等待期间 Ctrl+C / SIGTERM 约半秒内生效，`duration` 到点最多推迟到拉取返回或超时）；开启后盘前事件每个交易日都派发，`on_start` 里登记的 `schedule_daily` 等定时任务因此在盘前事件上完成首次登记，`on_portfolio_update`、订单与到期回调也多一个送达时点；`on_start` 里才订阅的标的不在刷新名单里。
    - `StrategyContext` 新增只读方法 `bar_history_timestamps(symbol)`（某标的基础周期 K 线历史的全部时间戳），供框架内部按时间戳对齐历史使用。
    - 示例：`examples/80_live_replace_history.py` 增加自动刷新的对照。

## [0.4.7] - 2026-11-30

### Added
- **实盘会话运行中替换历史 `Strategy.replace_history(data)`**（#484）：前复权口径下，除权除息后整段历史被重算，常驻的实盘进程里历史缓冲与 `self.I()` 指标停在旧口径，此前只能重启。现在在策略回调里（推荐 `on_pre_open`）调用它即可换成新口径，`data` 的形态与规范化同 `run_live(preload_history=)`。
    - 对 `data` 里出现的每个标的：基础周期历史清空后重灌，`subscribe_bars` 的窗口历史与正在形成的窗口由新数据重新聚合，历史容量不够时加长（只增不减）；会话内所有策略实例（主策略、各槽位、`indicators=` 的指标脚本）里与它有关的 `self.I()` 指标换成全新状态的实例后按新历史逐根推进，`warmup_period` 的计数改为新基础 bar 的根数。其余标的与 tick 历史不变。
    - 不触发 `on_bar` / `on_tick` / `on_bars` / `on_window_bar`，不撮合，不动账户、持仓与订单，不重跑 `on_start`。从存档恢复的策略同样重建。完成后记一条 INFO 日志（标的、根数、重建的指标数、仍未就绪的指标及还差多少根）。
    - 只用于实盘与模拟盘：回测里、或没有引擎上下文时（`__init__`、`on_start`）调用抛 `RuntimeError`；一个标的都对不上或没有可用数据抛 `ValueError`。
    - 限制：已有持仓的最大浮盈、浮亏不重算；策略自己缓存的历史与手写的指标状态需自行处理；不适用于后复权；tick 与 bar 同开时只换 bar 一侧；盘中调用时指标会在替换瞬间跳变；重建中途抛错不回滚。直接传实例声明的指标（`self.I(aq.SMA(20))`）在实盘里由框架留一份初始状态用于重建（不随策略存档；指标引用的策略本身不复制，指标直接持有的对象照常复制），留不下来时（自写指标不可复制，或策略由存档恢复且该指标在 `__init__` 里声明）调用会先报错，请改用 `self.I(factory=...)`。
    - 盘中调用时新数据与已收到行情的关系：新数据末尾早于该标的最近一根已收到的 bar 时，这之间的 bar 从历史与指标里消失（所有策略实例一致）并记 WARNING；新数据里“时间戳不晚于当前时刻、但行情还没送达”的 bar 之后送达时视为历史里已有，不再写入历史、窗口、指标与 `warmup_period` 计数，`on_bar` 照常触发。
    - 示例：`examples/80_live_replace_history.py`。
- **指标流新增重建标记 `type="reset"`，流协议升到 1.8**：`replace_history` 重建指标之前，对每个被替换的标的发一条 `{"channel": "indicator", "type": "reset", "symbol", "reason": "replace_history", "series_keys": [...], "series": [...]}`，告知消费方该标的上这些线此前的点已作废；之后是带 `phase="preload"` 的回放点，再往后是实时点。标记经 `is_indicator_stream_event` / `to_indicator_message` 送达，按 1.7 写的消费方忽略不认识的 `type` 即可。`IndicatorRecorder` 同时删掉这些线在该标的上的旧点；自定义 `IndicatorSink` 可实现可选方法 `reset_series(*, symbol, series, reason, timestamp)`。

## [0.4.6] - 2026-11-27

### Fixed
- **函数式策略的 `context` 里带内部属性名可以把钩子关掉**：函数式策略把 `initialize`、`on_start` 等钩子存在实例属性里，`context`（以及网格搜索、walk-forward 经 `context` 传入的参数组合）里出现同名键（如 `_on_start_func`）会把它换成别的值，写在这些钩子里的逻辑不再执行。现在先注入 `context`、再写钩子与运行信息，同名键不再生效。
- **`context` 可以让 `on_start` 不执行**：`context`（以及函数式策略经 `context` 传入的网格、walk-forward 参数）里带 `_start_initialized: True` 会让框架认为 `on_start` 已经执行过。现在 `context` 里下划线开头、且与策略实例上已有属性同名的键直接抛 `ValueError`；策略自己新起的下划线属性不受影响。
- **`run_walk_forward` 样本外回测仍会被参数组合里的 `run_info` 顶掉**（0.4.5 只修了网格搜索的单次回测）。

## [0.4.5] - 2026-11-27

### Fixed
- **`context` 可以顶掉调用方传入的运行信息**：`context` 的每个键会被设成策略属性，带上框架内部属性名（`_framework_run_info`）就能改写 `self.run_info` 读到的值。把用户参数转成 `context` 的宿主程序因此会让用户伪造运行信息。现在 `run_backtest`、`run_live`、函数式策略的 `context` 里出现以 `_framework_` 或双下划线开头的键（后者如 `__dict__`，可以整体替换实例属性）时直接抛 `ValueError`；运行入口在注入 `context` 之后还会再写一次运行信息，不依赖键名检查。宿主程序仍应自行限制用户能放进 `context` 的键。
- **网格搜索的参数组合里出现 `run_info` 键时不再顶掉调用方传入的运行信息**（`strict_strategy_params=False` 时该键不会被拒）。

## [0.4.4] - 2026-11-27

### Added
- **策略可读取调用方传入的运行信息 `self.run_info`**：`run_backtest`、`run_live`、`run_grid_search`、`run_walk_forward`、`run_from_checkpoint` 新增参数 `run_info`（键为字符串、值为 `str` / `int` / `float` / `bool` / `None` 及由它们组成的 `list` / `tuple` / `dict` 的映射），策略经只读属性 `self.run_info` 读取。用于把“这次运行”的环境信息交给策略，例如由启动运行的宿主程序放入运行者的标识，策略在 `on_start` 里自己判断是否允许运行、不允许就抛异常。框架不解释其中的键。
    - 策略读到的是深拷贝，整个结构只读（嵌套字典同样只读，列表变成 `tuple`），`self.run_info = ...` 抛 `AttributeError`；调用方之后再改自己的字典不影响策略。不合规的取值（其他类型、内置类型的子类、numpy 标量、非字符串键、NaN 与无穷大、循环引用）在入口处抛 `TypeError` / `ValueError`，在加载数据、连接网关之前。
    - 从 `on_start` 起可用，回测、模拟盘与实盘相同；策略类的 `__init__` 里与没传时都是空映射。函数式策略用 `ctx.run_info`（`initialize` 里也可读）。主策略、`strategies_by_slot` 的各槽位与 `indicators` 的指标脚本读到同一份；网格搜索与 walk-forward 的每次回测（含子进程里的）都收到同一份。
    - 不入存档：`save_checkpoint` 与 pickle 策略时都不带它，`run_from_checkpoint` 以本次传入的为准，不传就是空映射。
    - 与 `context` 互不影响。`context={"run_info": ...}` 抛 `AttributeError`；策略类（含经 mixin 继承）自己定义 `run_info` 时在类定义处抛 `TypeError`，不再静默遮住调用方传入的值。
    - 运行入口在开跑前确认 `run_info` 仍是框架的只读属性：类定义之后再赋值（`MyStrategy.run_info = ...`、`Strategy.run_info = ...`）会在下一次运行开始时抛 `TypeError`。
    - 限制：校验写在策略源码里，能改源码的人也能删掉；`run_info` 只和传入它的程序一样可信；同一个策略实例再次运行时不会重新执行 `on_start`，宿主每次应传策略类或新实例；同一进程里的其他策略、指标代码有办法改掉它，互不信任的代码应各自在独立进程里运行；`run_grid_search(db_path=...)` 的续跑缓存不含 `run_info`。见策略指南“运行信息”。
- **`get_account()` 带上柜台账号 `account_id`**：账户快照（`AccountSnapshot`）新增键 `account_id`（字符串）。经柜台交易（`broker_live`）时取柜台账户回报里的账号（`UnifiedAccount.account_id`，如 CTP 的 AccountID，交易插件填什么就是什么）；回测与模拟盘没有柜台，为空串。柜台首次回报账户之前（如 `on_start` 时）也可能是空串。回测与实盘的键仍完全一致；自己按 `AccountSnapshot` 构造快照的代码需补上这个键。

## [0.4.3] - 2026-11-26

> 规则版本 2.6.1 → 2.6.2：内置 sizer 在期货、期权上的定量口径（见下文）。受影响的有：在期货、期权上不给数量下单（`buy(symbol)`）并用 `PercentSizer` / `AllInSizer` 的策略；在期货上用自定义 sizer 且依赖传入的 `cash` 的策略（现在是可用资金）；用 `_calculate_max_buy_qty` 计算期货、期权可买数量的策略；买入期权且此前资金不足仍成交的回测（现在被拒或缩量）；**账户里持有期权多头的回测**：付出的权利金不再被算回可用资金，同一账户里之后的股票、期货、期权卖方订单可能由成交变为被拒或缩量，保证金账户在穿仓时期权多头也会被强平（见下文）。账户里没有期权多头的回测——纯股票、基金（含 ETF、可转债）、期货、期权卖方——结果不变。

### Fixed
- **买入期权时引擎不校验权利金，显式给数量的买单可以无限超买**：期权多头的保证金占用记为 0，下单时的资金校验只看手续费。资金 100 万、`buy(期权, 2000)`、权利金合计 200 万时订单照常成交，现金变成约 −101 万；`order_target_value` 等带缩量标记的买单也不缩量。持有期权多头后，`get_account()` 的 `margin` 为 0、`available_cash` 把权利金市值算回可用资金，挂着的期权限价买单 `frozen_cash` 为 0、不挡后续买单。现在期权多头按全额权利金（权利金 × 合约乘数 × 数量）计入占用，与现金账户里的股票买入同一口径：
    - 提交时：所需资金 = 权利金 × 合约乘数 × 数量 + 手续费（限价单按限价，市价单按最新价），可用资金扣安全垫后不够即拒单（`Insufficient margin`）；带缩量标记的单（`order_target*`、`rebalance_*`、不给数量交给 sizer 的买单）缩到买得起的最大张数。成交时按真实成交价再校验一次（`Insufficient margin at execution`），`NextOpen` 下次日权利金高开时同样拒单或缩量。现金账户、保证金账户相同，保证金账户里期权买方不享受股票的初始保证金率。
    - 账户口径：持有期权多头后 `margin` 含权利金市值，`available_cash` = 现金（不再把权利金算回去），`result.margin_curve` 随之包含期权多头的市值；挂着的期权买单冻结 委托价 × 合约乘数 × 数量（不含手续费，与股票相同），`buying_power` 同口径。权益不变。
    - 连带变化（持有期权多头的账户）：此前付出的权利金按市值又算回了可用资金，等于拿已经花掉的钱再去开仓。现在不再算回，同一账户里之后的订单按真实的可用资金校验。例（资金 100 万，先买 500 张、权利金合计 50 万的期权）：再买 80 万元股票，此前成交（现金账户透支到约 −40 万），现在提交时被拒；再开保证金 80 万的期货，此前成交，现在被拒，带缩量标记的单缩量；先买 800 张后再卖出开仓期权（保证金 42 万），此前成交，现在被拒。挂着期权限价买单时 `buying_power` 此前会虚高（挂 50 万的买单后由约 100 万涨到约 150 万），现在按冻结后的余额计。
    - 强平（保证金账户）：强平检查此前在“占用保证金为 0”时直接跳过，期权多头占用为 0，所以只剩期权多头、现金为负的账户永远不会被强平，带着负现金继续运行。现在这类账户在维持保证金率不足时期权多头也会被强平。
    - 不变：卖出开仓（义务方）的保证金照原模型计算；买入平仓释放卖方保证金，资金紧张时照常成交；卖出平仓、到期与行权结算不变；账户里没有期权多头时，期货、股票与基金的结果不变。`check_cash=False` 时照旧不校验、允许透支（保证金账户透支后可能被强平，见上一条）。`RiskConfig(active=False)` 只关提交时的风控规则，成交时闸门仍由 `check_cash` 控制，此后期权买方与股票一样在成交时校验资金（此前期权买方在这里也不受限）。
- **内置 sizer 在期货上不看合约乘数与保证金率，已有持仓后再开仓算出 0 手**：`PercentSizer` / `AllInSizer` 一律按“资金 ÷ 价格”折算数量。期货上 `AllInSizer` 靠引擎缩量才成了按保证金满仓，`PercentSizer(50)` 在乘数 10、保证金率 0.1 的合约上碰巧是占用一半资金，在乘数 300、保证金率 0.12 的合约上被缩成满仓，同一个 50% 没有一致的含义；传给 sizer 的资金是 `ctx.cash`，现金账户里它按名义市值扣减，持有 1000 手（价格 10、乘数 10、保证金 1 万）后约为 −2.3，任何 sizer 都算出 0 手，而可用资金还有约 9 万。现在：
    - `PercentSizer(p)` 是“用可用资金的 p% 作为这笔开仓占用的资金”，`AllInSizer()` 即 `PercentSizer(100)`。每单位占用资金：期货为价格 × 合约乘数 × 保证金率，与引擎提交时校验资金所用的保证金相同；期权为价格 × 合约乘数（全额权利金；期权卖方的保证金按模型计算，本次不处理，同样按全额权利金算）；股票、基金为价格，股票融资账户也按全额，不随初始保证金率放大。手续费与安全垫不计入，按全部资金算出的数量因此超出时仍由引擎缩量去掉零头，与股票相同。例（资金 10 万、价格 10）：乘数 300、保证金率 0.12 时 `PercentSizer(50)` 由请求 5000 手（引擎缩成 277 手满仓）变为 138 手，`AllInSizer` 仍成交 277 手；乘数 10、保证金率 0.1 时两者结果不变（5000 手、约 9996 手，零头随费用配置略有出入）；乘数 10000 的期权、权利金 0.1 时 `AllInSizer` 由请求 100 万张变为请求 100 张，引擎再按权利金加手续费（默认每张 6.6 元）缩到 99 张。
    - 期货上传给 sizer 的 `cash`（自定义 sizer 也一样）由 `ctx.cash` 改为可用资金，即 `get_account()["available_cash"]`（权益 − 占用保证金 − 冻结资金）。上例持有 1000 手后 `PercentSizer(50)` 按约 9 万可用资金算出 4499 手（此前 0 手）；保证金账户里 `ctx.cash` 不扣保证金，此前算出的手数超过可用资金，现在同样按可用资金算。其余品种仍传 `ctx.cash`。多策略槽位共用一个账户，各槽位看到的都是账户的可用资金。
    - 自定义 sizer 的接口不变：`get_size(price, cash, context, symbol)` 收到的 `price` 仍是价格。`get_size` 显式声明了 `unit_cost` 参数时，下单入口按关键字传入每单位占用资金（内置 sizer 即如此）；只写了 `**kwargs` 的不传。继承 `PercentSizer` / `AllInSizer`、以四个参数覆写 `get_size` 再调用 `super().get_size(price, cash, context, symbol)` 的写法仍按价格折算。
    - `_calculate_max_buy_qty` 同口径：期货按保证金、期权按权利金折算，手续费按成交金额计；股票、基金的结果不变。
    - 模拟盘（`trading_mode="paper"`）与回测相同。柜台路径（`broker_live`）里每单位占用资金同样按合约快照计算，传给 sizer 的资金仍是柜台现金 `get_cash()`，不改成可用资金：柜台没有回报可用资金时该字段记为 0，与“可用资金为 0”分不开。
    - `sell(symbol)` / `short(symbol)` 不给数量时本来就不走 sizer（有多头时全平，否则不下单），不变。

## [0.4.2] - 2026-11-26

### Added
- **`run_backtest(freq=)` 支持周、月、季、年线**：新写法 `"1w"`、`"1mon"`、`"1q"`、`"1y"`（单位 `w` / `mon` / `q` / `y`，也接受全称 `week` / `month` / `quarter` / `year`；大小写不敏感，可带倍数如 `"2w"`；月不能写成 `m` / `M`，`"1m"` 仍报错）。这些周期长度不固定，每根 K 线的区间取同一品种上一根的时间戳到本根时间戳，该品种第一根取名义长度（周 7 天、月 31 天、季 92 天、年 366 天）；缺根时区间相应变长，只有日期的数据先改写到收盘时刻再按此取区间。效果：打在 15:00 的周、月线此前只能不传 `freq`，整根被判成收盘集合竞价——`NextOpen` 市价单按下一根收盘价成交、挂单只与收盘价比对、`is_market_open()` 为假、`simulate_ticks` 不生成模拟 tick；传了新写法后按连续竞价撮合，与日线传 `freq="1d"` 相同。`self.freq` 为传入的原样写法。覆盖 DataFrame（单标的、长表）、`{symbol: DataFrame}`、`List[Bar]`、polars / pyarrow、catalog、`DataFeedAdapter` 输入与 `run_from_checkpoint`（续接数据带上存档前最后一根时按它取区间，否则续接段每个品种的第一根退回名义长度）；直接传入的 `DataFeed`（含 `DataFeed.from_parquet` 流式数据源）与以往任何 `freq` 一样只注入 `self.freq`，不填区间。基础数据是这些周期时不支持再用 `subscribe_bars` / `I(freq=...)` 声明窗口周期，会报错。此前传这些写法报 `ValueError`；其余写法的结果不变。

### Fixed
- **当根成交时 `on_order(Filled)` 收到的订单没有已成交量**：`CurrentClose` 下的单、模拟 tick 上的单、模拟盘里单笔指定 `fill_mode=aq.CurrentClose()` 的单，下单与成交完在同一步，`on_order` 收到状态为 `Filled` 的订单却还是下单时的样子：`filled_quantity` 为 0、`average_filled_price` 为空，成交时被缩量的订单 `quantity` 仍是原始数量；量限下分两根成交完的订单，`Filled` 回调里的已成交量与均价停在第一笔。回调里的 `self.get_order(id)` 与之后再查同一订单也读到这份旧快照。`result.orders_df`、`on_trade` 一直是对的。现在回调里的订单与最终订单记录一致。只改回调里读到的值，撮合结果、回调的次数与顺序不变；`NextOpen` 等下一根成交的模式本来就正确。

## [0.4.1] - 2026-11-26

> 规则版本 2.6.0 → 2.6.1：修撮合、提交与 bracket 出场的几处口径（见下文）。受影响的有：用 `custom_matchers` 的回测；用 `place_bracket` / `place_oco` 的策略（bracket 子单主要影响 `CurrentClose` 等当根成交模式；OCO 在途量、bracket 止损止盈只减仓、平仓前先撤子单各成交模式都受影响）；在同一个回调里先撤单、再调用 `order_target*` / `close_position` 的策略（已请求撤单的订单不再计入投影持仓）；在模拟盘（`trading_mode="paper"`）里用 `place_bracket` / `place_oco` 的策略；用 `order_target_value` / `order_target_percent` / `rebalance_weights` 买入且此前因资金不足被拒的订单（现在缩量成交），以及在合约乘数不为 1 的品种上用这三个入口的策略（手数按名义市值换算）；期货等品种上同一次撮合里与其他减仓单重复平同一份持仓的平仓单。不用这几样、也没有这类拒单的回测结果不变。

### Fixed
- **自定义撮合器返回成交后订单不了结、每根 K 线被重复成交**（#458，规则版本 2.6.0 → 2.6.1）：`custom_matchers` 里的撮合器只返回 `Trade`、不自己改订单时，成交和资金都入了账，订单却一直是 `submitted`、已成交量为 0，下一根 K 线又被送进 `match` 再成交一次（下单 100 股，期末持有 300 股）。现在由引擎按返回的成交更新订单：已成交量累加、成交均价按量加权，成交完记为 `Filled`，没成交完记为 `PartiallyFilled` 并继续撮合。撮合器自己改过订单的旧写法结果不变，不会重复累加。订单号、品种、方向与订单不符，或数量不为正、超过剩余量的成交被忽略（不入账、不改订单）并记一条错误日志。成交手续费照旧由引擎按费率重算，不采用 `Trade.commission`。
- **当根成交模式下 `place_bracket` 的止损、止盈子单被拒**：`CurrentClose` 下进场当根成交后，两张子单提交时风控还看不到这笔进场成交，以“可用持仓 0”被拒，持仓没有保护。现在进场成交先入账再提交子单，子单被接受并挂着，之后触及时止损或止盈成交、另一张被撤，与 `NextOpen` 下同一策略的状态一致。随之一并修正：
    - 子单从进场之后的下一根 K 线起撮合。此前（期货等不校验可用持仓的品种上子单不会被拒）`CurrentClose` 下子单会拿进场那根 K 线的区间撮合，进场前出现过的最低价当场触发止损。
    - 任何成交模式下，子单提交时的风控（如 `max_position_pct`）都看得到刚成交的进场持仓，平仓子单不再被当成开空拒掉。
    - T+1：子单的可用持仓校验延后到成交时（`NextOpen` 本就如此），当日买入的持仓不会让子单在提交时被直接拒掉。普通卖单的提交时校验不变；模拟 tick 上的子单照旧在提交时校验。
    - T+1 下进场当日触及止损：止损单不再被拒，保持挂着，之后每次撮合按价格重新判断，次日可卖且价格仍在止损价下方时成交，价格回到止损价上方则不成交、保护仍在；可卖数量少于子单数量时整张单继续挂着，不先成交一部分。此前止损单在成交时以“可用持仓不足”被拒且不补挂，当日持仓只剩止盈一侧。只对 bracket 的止损止盈如此，普通卖单当日不可卖仍被拒。
    - 实盘（柜台）路径同样是成交回报先入账、再提交子单：T+0 品种的子单不再因“可用持仓为 0”被拒；T+1 品种在实盘仍在提交时被拒（实盘不延后可用持仓校验）。
- **同一 OCO 组的在途量重复计算：挂着 bracket 止损止盈时 `close_position`、`order_target*` 反向下单，可用资金算错**：OCO 组（`place_bracket` 的止损止盈、`place_oco` 登记的两张单）只会成交一张，但统计在途量时两张各算一次。挂着止损止盈各 100 股、持仓 100 时，投影持仓算成 −100，`close_position` / `order_target(symbol, 0)` / `order_target_percent(symbol, 0.0)` 下出的是买入 100；提交时的可用持仓校验把在途卖出算成 200；买入力、冻结资金、期货维持保证金与杠杆校验里的在途单投影也把两张都计入。现在同一组里同品种、同方向的两张单按一组算一次，取剩余量较大的那张（投影资金时剩余量相同取对资金更不利的那张）。
    - 挂着 bracket 子单时的手动减仓与目标仓位另见下面“只减仓”一条：子单不占用可卖数量，目标不为 0 的 `order_target*` 也不把它们计作将要卖出的量。手工 `place_oco` 的两张卖单仍占用可卖数量（按一组算一次）。
    - `place_oco` 登记后，两张单的 `graph_id` 写为 `oco:<组号>`（此前为空，在 `result.orders`、`ctx.active_orders` 里可见；`on_order` 回调收到的订单上没有）；单子本身已有 `graph_id` 时不改写，这样的组仍各算一次。组因撤单或拒单解散时，留下的那张清掉组号；因成交解散时，被撤的同伴保留组号。同一个回调里先 `place_oco`、紧接着 `close_position` / `order_target*` 时，投影持仓同样按一组计算（此前组要等回调返回才登记，持仓 100、两张卖单各 100 时投影持仓算成 −100，平到 0 会下买入 100）。
    - 可平持仓（`auto` 拆腿用）只计平仓单：bracket 子单的开平标志沿用进场单（开仓），本来就不计入；按一组算一次只对 `place_oco` 里两张都是平仓单的组起作用。
    - 多策略槽位：引擎的 OCO 组表此前只按组号登记，各槽位默认组号都从 `oco-1` 起，用户也可能给两个槽位传同一个组号，后登记的组会覆盖先登记的，一个槽位的单成交时会去撤另一个槽位的单。现在多槽位下组按所属策略登记（引擎组号与 `graph_id` 为 `oco:<槽位>:<组号>`，单策略下不变），不同槽位的同名组互不覆盖、互不误撤，在途量统计也不合并；`place_oco` 的返回值与 `cancel_group` 用的仍是原组号。
    - 实盘柜台路径（`broker_live`）的投影持仓按柜台在途委托逐张累加，拿不到组信息，口径不变。
- **`place_bracket` 的止损、止盈会开出反向仓位，持仓了结后还挂着**：手动把持仓卖完后两张子单仍然挂着——期货上之后触及止损价会成交并开出空仓；股票上止损被拒、止盈继续挂着；卖完后再买入同一品种，旧子单会按旧的止损价把新持仓卖掉。现在子单只减仓（回测与模拟盘 `trading_mode="paper"`）：
    - 任何成交（手动卖出、另一组止损、到期结算等）入账后，若该品种的持仓为 0 或已反向，该品种上的止损、止盈子单立即撤销，状态 `cancelled`，原因 `Bracket exit cancelled: position closed (flat or reversed)`。撤单的 `on_order` 与使持仓归零的那笔成交在同一批回调里派发，先于那笔成交的 `on_trade`。持仓只是减少时不撤。
    - 子单成交时成交量不超过当时的持仓：持仓 100、手动卖出 50 后止损触发，成交 50（订单数量随之收为 50）、止盈撤销，股票与期货相同。此前股票上整单被拒、剩下的 50 没有保护，期货上成交 100 并开出 50 的空仓。
    - 判断按账户里该品种的总持仓，不看当日可卖数量：T+1 进场当日子单不会因此被撤。多策略槽位共用账户持仓：另一个槽位把该品种卖到 0 时，本槽位的子单同样被撤；另一个槽位也持有该品种时，本槽位卖完自己的部分后子单不会被撤。
    - 子单挂出时持仓已经为 0 或反向的（进场单只是平掉了原有的空头），子单随即撤销。
    - 子单不占用可卖数量：挂着子单时手动 `sell` 减仓或卖完，`CurrentClose` 等提交时校验可用持仓的模式下不再被拒（卖完后子单自动撤销）。
    - 目标不为 0 的 `order_target*` / `rebalance_*` 算差额时不把子单计作将要卖出的量：持仓 100、子单各 100 时 `order_target(symbol, 50)` 卖出 50（此前买入 50，持仓变成 150），`order_target(symbol, 150)` 买入 50（此前买入 150）。
    - 模拟盘：`run_live(trading_mode="paper")` 下 `place_bracket` / `place_oco` 现在与回测一样交给引擎管理，以上各条以及 OCO 在途量按一组计算、平仓先撤子单在模拟盘同样生效。此前模拟盘走策略侧的本地联动，子单是普通卖单：期货手动平仓后止损会开出空仓，挂着子单时 `close_position` 会反向买入。
    - 同一次撮合里，同一份持仓不再被平两次：排在前面的减仓单（bracket 止损止盈、平仓单、`reduce_only`）已成交时，后面的平仓单只能平撮合开始时的持仓里还没被平掉的部分，不足则按剩余数量成交，已无可平数量时拒单（`No position left to close ... at execution`）。此前 `CurrentClose` 下某根 K 线触及止损、策略又在同一根 K 线上手动卖出平仓时，止损与手动卖单各成交一次，开出空仓；`NextOpen` 下先挂出手动平仓单、下一根 K 线盘中触及止损时同理（撮合按挂单顺序而不是 K 线内的时间先后，止损先成交、手动单被拒）。同一次撮合里前面没有减仓成交的平仓单不受影响（例如挂着止盈限价平仓单时反手，结果与以前相同）。适用于期货、期权，以及不做可用持仓校验的股票账户（允许卖空的保证金账户、关闭风控时）；其余股票账户照旧按可用持仓整单拒绝。
    - 手工 `place_oco` 登记的组没有这项保护。柜台路径（`broker_live`）不做自动撤销，行为不变。
- **挂着 bracket 止损止盈时 `close_position`、目标为 0 的 `order_target*` 不下单**：子单覆盖着全部持仓时投影持仓为 0，平仓调用静默返回 `None`，持仓要等止损或止盈触发才了结。现在 `close_position`、`order_target(symbol, 0)`、`order_target_value(symbol, 0)`、`order_target_percent(symbol, 0.0)` 以及 `rebalance_weights` / `rebalance_positions` 里目标为 0 的品种，先撤掉该品种上本策略挂着的 bracket 止损止盈，再按撤单后的投影持仓下平仓单；`CurrentClose` 下平仓单不会因“已有在途卖出”被拒。
    - 只撤 `place_bracket` 生成的子单：普通在途单（照旧计入投影持仓）、手工 `place_oco` 的组、其他品种、其他策略槽位的订单都不动。目标不为 0 的 `order_target*` 与手动 `sell` 不会先撤子单。多头持仓当日还不能全部卖出时（T+1 当日买入）也不撤子单（平仓单会被拒，撤掉子单只会让持仓失去保护）：这时差额按含子单的投影持仓计算，子单覆盖全部持仓时不下单、返回 `None`，持仓多于子单数量时只卖出多出的部分。
    - 随之调整：同一个回调里已请求撤单的在途单不再计入投影持仓与可平持仓（与 `get_open_orders` 的口径一致）。此前 `cancel_all_orders()` 之后紧接着调用 `order_target*`，差额仍按包含那些订单的投影持仓计算。
    - 柜台路径（`broker_live`）不变：撤单要等柜台回报，须自行先撤子单、收到撤单回报后再平仓。
- **按目标金额、比例、权重买入时资金不足整单被拒**（#459）：`rebalance_weights({symbol: 1.0})`、`order_target_percent(symbol, 1.0)` 这类满仓调仓，数量按参考价由金额换算，提交时可用资金要扣安全垫（缺省万分之一）和佣金，成交价还可能高于参考价，于是必然以 `Insufficient margin` 整单被拒，一股都买不到；多标的调仓里后面的腿也会因前面的腿实际占用超出预算而被拒。现在 `order_target_value`、`order_target_percent`、`rebalance_weights` 产生的买入单打开引擎已有的按可用资金缩量：提交时与成交时资金不足，都缩到买得起的最大整手数（10 万元、10 元一股、每手 100 股时满仓买入成交 9900 股）。
    - 数量由调用方明确给出的入口不变，资金不足仍整单被拒：`order_target`（目标股数）、`rebalance_positions`（目标持仓数量）、`buy(symbol, quantity)`。
    - 开关：这几个入口都接受 `allow_quantity_auto_resize`——`order_target_value(..., allow_quantity_auto_resize=False)` 恢复整单校验，`order_target(..., allow_quantity_auto_resize=True)` 让按股数下的单也缩量。
    - 随之修正：这三个入口换算数量时没有除以合约乘数，期货上下出的手数是目标的“乘数”倍（权益 10 万、目标 50%、价格 10、乘数 10 时下 5000 手而不是 500 手），`rebalance_weights` 判断是否已达目标权重时也没乘合约乘数。保证金占用小于可用资金时此前就会按放大的手数成交，满仓附近则被拒单掩盖、缩量之后也会成交，所以一并修正：目标价值按名义市值（数量 × 价格 × 合约乘数）换算。股票等乘数为 1 的品种不变。
    - 只缩买入的开仓部分；卖出、开空不缩量。缩量后一手都买不起时仍被拒。柜台路径（`broker_live`）不受影响，报单数量不变。

## [0.4.0] - 2026-11-25

> 规则版本 2.5.3 → 2.6.0：新增可选的模拟 tick 撮合语义（`simulate_ticks`）。开关缺省关闭，关闭时回测结果不变。

### Added
- **`run_backtest(simulate_ticks=True)`：只有 K 线时回测 `on_tick`**。引擎在每根 K 线之前给出四个模拟 tick（开盘价、两个极值、收盘价）驱动 `on_tick`；`on_tick` 里的市价单在该 tick 上按 tick 价成交，挂着的限价单按限价、止损单按触发时的 tick 价成交。`on_bar`、`on_timer` 里下的单仍按 K 线撮合；只对单策略保证 `on_tick` 为空时开关开与关的结果完全相同，定时器、订单回调时点、多策略等差别见策略指南“只有 K 线时回测 `on_tick`”一节。模拟 tick 不记权益点、不进 `get_history`。`on_tick` 里的成交时间戳是模拟 tick 的时刻，不对齐 K 线，下游按成交时间画标记的需要自行对齐到所属 K 线。存档续跑不支持模拟 tick：`run_from_checkpoint` 传入 `simulate_ticks`、或续跑 `simulate_ticks=True` 回测的存档时报错。精度上限同见该节。
- **回测里 `on_tick` 从未触发时告警**：策略覆写了 `on_tick` 而整场回测没有收到任何 tick 时，回测结束给出一条告警并提示 `simulate_ticks`。此前这种情况没有任何提示。
- **`DataFeed.add_forming_bar(bar)`：行情源可推送未收盘的 K 线**（仅实盘）。引擎只用它给声明了 `intrabar=True` 的基础周期 `self.I()` 指标试算临时值，发出 `confirmed=false` 的指标点（时间戳等于这一桶将来收盘 bar 的时间戳，收盘后被确认值覆盖）；不触发 `on_bar`、不撮合、不进历史、不推进时钟。bar 驱动的会话里此前给基础周期指标写 `intrabar=True` 不起作用；行情网关开始推送后，这类指标在收盘 bar 到达前的 `[0]` 是临时值（`.confirmed` 为 `False`）。未声明 `intrabar` 的指标、回测与 `replay` 行情不受影响；规则版本与指标流协议版本不变。行情网关作者见 `docs/zh/guide/custom_indicator.md` 的“实时值”一节。

## [0.3.99] - 2026-11-24

> 规则版本 2.5.2 → 2.5.3：`on_start` 里读得到账户资金与持仓了（见下文）。撮合不变；在 `on_start` 里读 `self.cash`、`self.equity` 等来定量的策略，此前读到 0，现在读到真实值，这类策略的结果会变。

### Fixed
- **`on_start` 里读不到账户：`get_account()` 报 “Context not ready”，`self.cash`、`self.equity`、`self.buying_power` 静默返回 0**（规则版本 2.5.2 → 2.5.3）：`on_start` 早于第一个行情事件，引擎上下文还没绑定到策略上。“开局读初始资金”的写法要么报错，要么拿 0 去算仓位且没有任何提示；从检查点恢复时，`on_resume`、`on_start` 里连已恢复的持仓也读成 0。现在这两个回调里读到的是开跑前的账户：全新回测与 paper 实盘是初始资金，从检查点恢复是恢复出来的资金与持仓，`get_account()` 的各项与第一个行情回调里下单前读到的完全一致。涉及 `get_account()`、`self.cash`、`self.equity`、`self.buying_power`、`get_position()`、`get_available_position()`、`get_position_detail()`、`self.positions`。经柜台交易的会话读数一直来自柜台，不受影响。
    - 下单仍要等行情回调：`on_start` 里调用 `buy()`、`sell()`、`order_target*()` 照旧报 “Context not ready”。
    - **行为变化**：`on_start` 里的 `order_target_percent()`、`close_position()` 等此前因为读到的权益、持仓是 0 而静默不下单，现在读到真实值后会走到下单那一步，报 “Context not ready”。这类调用此前就没有生效，请挪到 `on_bar` 等行情回调里。
    - `__init__` 里没有账户可读，`get_account()` 仍报 “Context not ready”。
    - MCP 服务遇到 “Context not ready” 时给出上述提示。

### Changed
- **`import akquant` 不再加载 plotly**：plotly 改为第一次画图时才导入，`import akquant` 约快 70 毫秒（同一台机器交替实测，中位数约 730 → 660 毫秒）。绘图接口的用法不变；没装 plotly 时仍在调用绘图接口那一刻提示安装。

### Docs
- **更正导入耗时的说法**：0.3.96 一条里的“本机实测 680 → 565 毫秒”是当时那台机器的读数，换机器或换时间测绝对值都不同，不能当基准。可比的是相对值：`import akquant` 的耗时约为同机 `import pandas` 的 1.5 倍，其中约六成花在导入 pandas 上。
- **更正 `on_start` 的说明**：策略指南此前写“引擎上下文在 `on_start` 才就绪”，提示词模板的排错条目建议把报 “Context not ready” 的逻辑挪到 `on_start`，两处都与实际不符。现在写明 `on_start` 里可以读账户与持仓、订阅、声明指标，下单与取历史数据要等行情回调。

## [0.3.98] - 2026-11-24

> 规则版本不变（2.5.2），撮合结果不变。本版只动策略参数声明：新增 `StrParam`；`ChoiceParam` 开始校验取值，给它传了 `choices` 以外的值、或默认值不在 `choices` 内的策略，现在会报错（见下文）。

### Added
- **新增 `StrParam`，声明字符串参数**：`note = StrParam("对照组", title="备注")`，读取用 `self.params.note`。此前没有字符串参数的声明入口。取值为任意字符串，首尾空白会被去掉；不做类型转换，传数字会报错。导出的参数 schema 是不带 `enum` 的 `string`。只允许固定的几个取值时仍用 `ChoiceParam`。

### Fixed
- **`ChoiceParam` 不校验取值，`choices` 以外的值也能传进策略**：`mode = ChoiceParam("trend", choices=["trend", "revert"])` 之后，`strategy_params={"mode": "xxx"}` 此前照常运行，策略里读到的就是 `"xxx"`；`param_grid` 里的候选值同样不查。`choices` 只写进了参数 schema 的 `enum`，与文档“不在 `choices` 内会直接报错”的说法不符。现在取值必须是 `choices` 里的一项（首尾空白先去掉再比较），否则在构造策略、校验 `param_grid` 时报错并列出可选值。声明本身也一并检查，以下三种写法在类定义时就报错：默认值不在 `choices` 内（`ValueError`）；`choices` 写成单个字符串，如 `choices="abc"`，此前会被逐字符拆成三个选项（`TypeError`）；`choices` 里有非字符串的项（`TypeError`），取值是字符串，这样的项永远选不中，数字选项请写成 `"1"`。导出的参数 schema 不变。
- **`DateRangeParam` 不给默认值时，显式传 `None` 报错**：`window = DateRangeParam()` 的默认值是 `None`，但 `strategy_params={"window": None}` 会报“Input should be a valid dictionary or instance of DateRange”。现在不给默认值的区间参数可空，默认 `None`，也接受显式的 `None`；给了默认值的仍然恒有值，传 `None` 报错。可空参数导出的 schema 由 `{"$ref": ...}` 变为 `{"anyOf": [{"$ref": ...}, {"type": "null"}]}`，按 `$ref` 直接取类型的前端需要适配；带默认值的不变。

### Docs
- **策略指南补上“参数类型一览”**（`docs/zh/guide/strategy.md` 的“参数声明”一节，英文版同步新增该节）：列出七个声明函数的签名与取值，写明 `*` 之后的参数只能按关键字传（`ChoiceParam("trend", ["trend", "revert"])` 会报 `TypeError`），并给出字符串、单选、日期区间三种参数的完整示例。同时写明两点容易误解的地方：日期区间参数只是策略自己读取的值，不会限制回测区间；`bar.timestamp` 是 UTC 纳秒整数，取日期要先经 `self.to_local_time()`。大模型提示词模板（`docs/*/advanced/llm.md`）里把 `bar.timestamp` 写成 `pd.Timestamp` 的错误一并改正。

## [0.3.97] - 2026-11-24

> 规则版本 2.5.1 → 2.5.2：公司行动的浮点比例按十进制取值、目标仓位为 0 时卖出零股、含 `Tick` 的列表输入登记数据里的标的（见下文）。带送转、拆股的回测，以及传 `Tick` 列表且未传 `symbols` 的回测结果会变；其余回测不变。另含一处 CTP 实盘的下单方向修复。

### Fixed
- **CTP 实盘：`buy()` / `sell()` 的委托量在可平数量以内时，平仓被报成反向开仓**：持有多头 5 手时 `sell(quantity=3)`（缺省 `position_effect="auto"`）应该平掉 3 手多头，实际报出的是开仓，结果新开 3 手空头，账户变成锁仓；买入平空同理。原因是 CTP 的报单必须带开平标志，网关把 `auto` 当成开仓，而核心只在委托量超过反向持仓时才拆成“平仓 + 开仓”，在可平数量以内时把 `auto` 原样传了下去。现在 CTP 声明能力标志 `explicit_offset`，核心据此把每笔 `auto` 委托定成明确的腿：先平到可平数量（上期所、能源中心按今昨仓拆成平今、平昨），余量开仓，与回测的口径一致。持仓查询失败时不再猜成开仓，而是本地拒单并经 `on_reject` 写明原因。由柜台自己解析 `auto` 的网关（如 `broker='middleware'`）不受影响。自己写的交易网关如果同样不认 `auto`，请在 `BrokerCapability.features` 里加上 `"explicit_offset"`。该缺陷由 @wmysteel 在 #476 中指出。
- **送转、拆股后持仓带小数尾差，`close_position()` 与全仓卖出被拒，仓位平不掉**（#460，规则版本 2.5.1 → 2.5.2）：`CorporateAction` 的比例、每股分红是浮点数，此前转换时保留了浮点数的二进制尾数（`1.44` 变成 `1.43999999999999994…`），14500 股按 1.44 拆股后引擎里是 `20879.999999999999…` 股，而策略读到的是 `20880`；按 20880 卖出时因“可用持仓不足”被拒。现在浮点数按它的十进制写法取值，`1.44` 就是 1.44，拆股后的持仓、分红入账的现金都是精确数。带公司行动的回测，持仓与现金的尾数会变。比例本身除不尽（如 1001 股按 1.45 送转得 1451.45 股）时仍会留下小数股，引擎不做取整。
- **按手取整导致清仓剩下零股**（#461，感谢 @aman482006-beep 的 #482）：`order_target*`、`rebalance_weights(..., liquidate_unmentioned=True)` 等把目标仓位设为 0 时，卖出数量此前也按 `lot_size` 向下取整，送转产生的不足一手的零股（如 1450 股中的 50 股）永远留在持仓里。现在目标为 0 时卖出全部持仓；目标不为 0 的减仓仍按手取整。
- **`run_backtest(data=[...])` 传含 `Tick` 的列表、未传 `symbols` 时，数据里的标的登记为合约**：此前只登记 `BENCHMARK`，策略对这些标的下单因合约未登记被拒；现与纯 `Bar` 列表、DataFrame 输入一致。规则版本与上面的 #460 同为 2.5.2：此前被拒的委托现在会成交，这类回测的结果会变。感谢 @wmysteel（#465）。

## [0.3.96] - 2026-11-23

> 规则版本 2.5.0 → 2.5.1：`get_account()` 的资金口径统一，`frozen_cash` 的算法改了，删除 `free_margin`、`used_margin`（破坏性，见下文）。撮合与下单风控不读这些值，成交结果不变；读取被删的键的策略会 `KeyError`，按 `frozen_cash` 定量的策略结果会变。

### Changed
- **破坏性：`get_account()` 的资金口径统一为“总权益 = 持仓占用 + 挂单冻结 + 可用资金”，回测与实盘的键完全一致**（规则版本 2.5.0 → 2.5.1）。三项满足 `equity == margin + frozen_cash + available_cash`，回测里严格成立，经柜台交易时三项各取柜台的值。具体变化：
    - **回测新增 `available_cash`**（可用资金 = `equity - margin - frozen_cash`），此前只有实盘有这个键，在实盘里用了它的策略拿去回测会 `KeyError`。权益不足以覆盖占用与冻结时为负数。
    - **删除 `free_margin`**：它等于 `equity - margin`，不扣挂单冻结，有挂单时偏大。改用 `available_cash`；没有挂单时两者相等。
    - **删除 `used_margin`**：与 `margin` 是同一个值。改用 `margin`。
    - **`frozen_cash` 的算法改了，读数会变**：每笔未完成委托按自己的委托价估算（此前一律按最新价；没有委托价的仍用最新价）；只累计会增加占用的委托，挂着的卖出、平仓单不占资金，也不再抵掉买单的冻结（此前买卖挂单互抵，挂一笔卖单会让冻结变小）；“先平后开”的反手，开仓腿的占用现在算得出来（此前为 0）。例：持有 1000 股、最新价 10，挂限价 9 买 2000 股，冻结由 20000 变为 18000；再挂一笔卖单后仍是 18000（此前降到 15000）。不含手续费。
    - `get_account()` 的返回类型标注由 `Dict[str, Any]` 改为 `AccountSnapshot`（`TypedDict`，定义在 `akquant.execution.base`），编辑器能补全键名，类型检查能查出写错的键。运行时仍是普通字典。把返回值赋给标注为 `Dict[str, Any]` 的变量时，类型检查会报错，改标注为 `AccountSnapshot` 或去掉标注即可。
    - 撮合与下单风控不读这些值，成交结果不变；按 `frozen_cash`、`free_margin` 定量的策略结果会变，所以规则版本升了一位。`self.cash` 与 `get_account()["cash"]` 仍是现金余额（文档此前写成“可用资金”，已改正）；`self.buying_power` 不变。
- **`import akquant` 不再加载柜台适配器，也不再发现和导入 broker 插件**：内置网关（`ctp`、`replay`）与 `akquant.brokers` 入口点插件的注册，由导入时改为第一次用到网关注册表时（`run_live`、`create_gateway_bundle`、`register_broker`、`get_broker_builder`、`list_registered_brokers` 等），与策略加载器插件的做法一致。装有 broker 插件的环境里，只做回测的进程不再连带导入插件的 HTTP、WebSocket 依赖，`import akquant` 约快 110 毫秒（本机实测 680 → 565 毫秒）。用法不变：用户登记的同名网关仍覆盖内置的；`from akquant.gateway import CTPTraderGateway` 等写法照常可用。依赖“导入 akquant 时插件代码已执行”这一副作用的代码需要改为显式导入插件包。
- **下单回执与品种类型归一化的定义挪出网关包**：`OrderReceipt`、`OrderLeg` 定义在 `akquant.execution.receipt`，`normalize_asset_type` 定义在 `akquant.execution.asset_type`。`akquant.OrderReceipt`、`akquant.gateway.order_receipt`、`akquant.gateway.broker_models` 等既有导入路径照常可用，取到的是同一个对象。

## [0.3.95] - 2026-11-21

> 规则版本仍为 2.5.0，回测结果不变。

### Fixed
- **经柜台交易时，同一根 bar 内连续下单会按同一个持仓重复报单**：`order_target*`、`close_position` 算目标差额时，此前按柜台的结算持仓算，不含刚报出还没成交的单。例如先 `close_position()` 再 `order_target_percent()` 会在全平单之外再报一笔卖单。现在与回测同口径，把本策略已报未成的委托计入：下单时登记，成交时扣减，撤单、拒单、过期或全部成交后移除。只计本策略经本次会话报出的委托；柜台上的其他挂单（手工单、其他策略或会话的单）、本地止损单、下单结果不可知（超时）的委托不计入。回测不变。
    - 更正（2026-11-23）：本条最初还写了“`buy()` / `sell()` 在 `position_effect="auto"` 下判断开平”也按此计入在途委托。这对实盘不成立：实盘 `auto` 的开平由下单器按柜台持仓决定，不经过这里改的接口，本版没有改变它。

## [0.3.94] - 2026-11-21

> 规则版本仍为 2.5.0，回测结果不变。本版改动集中在经柜台交易的实盘读数：期货空头、锁仓的持仓读数会变（此前读错）。

### Fixed
- **经柜台交易时，`get_account()` 在没有委托和成交期间一直是旧值**：框架按 `recovery_account_interval_sec`（默认 5 秒）向柜台查询账户，查到的快照此前只用于 `on_portfolio_update` 回调和权益曲线，没有写进 `get_account()` 读取的缓存；缓存只在委托或成交回报后才重查。于是持仓不动时，策略读到的权益、可用资金、持仓市值、浮动盈亏停在上一次成交时的值，不随行情变化，按它做的止损、仓位计算用的是过期数据。现在每次查询到的快照都会更新缓存。回测与 paper 模式不受影响。

- **经柜台交易时，空头持仓被读成多头**：柜台用方向字段表示空头、数量给正数时（如 `broker='middleware'`），`get_position()`、`get_available_position()`、`self.positions` 此前返回正数，策略会把空头当多头，平仓指令变成加仓。现在按持仓行的方向取符号，空头为负，与回测一致。
- **经柜台交易时，同一合约多空同时持有只读到其中一边**：柜台对锁仓给多、空两行，此前后一行覆盖前一行。现在按净持仓合并。
- **经柜台交易时，卖出可能被拆成平仓腿而账户里并没有多头**：按今昨仓拆平仓腿时只看持仓数量的正负，数量为正的空头行会被当成可平的多头。现在持仓行写明方向时以方向为准。
- **经柜台交易时，`get_holding_bars()` 恒为 0**：按持仓时长离场的逻辑在实盘不会触发。现在按柜台持仓逐 bar 累计（持仓从无到有或多空反转的那根 bar 记 1）；只统计本次会话收到的 bar，会话开始前就有的持仓从第一根 bar 起算。
- **经柜台交易时，`self.position` 读到的不是柜台持仓**：`self.position.size`、`.available`、`.entry_price` 此前读引擎内部的持仓（经柜台交易时恒为 0），与 `get_position()` 不一致。现在数量与可用数量和 `get_position()`、`get_available_position()` 同源，`entry_price` 取柜台的持仓成本。

### Added
- **`get_position_detail(symbol)` 持仓明细**：返回 `PositionDetail`，回测与实盘同一个结构。`quantity`、`available` 带符号，与 `get_position()`、`get_available_position()` 相同；另有持仓成本 `avg_price`、`market_value`、`unrealized_pnl`、`margin`，以及多头、空头两边各自的 `detail.long`、`detail.short`（数量、可用、成本、今仓、昨仓、冻结量、最新价）。拿不到的项为 `None`：回测没有今昨仓、冻结量和逐标的保证金，实盘取决于柜台是否提供。`PositionDetail`、`PositionLeg` 可从 `akquant` 直接导入。自定义执行后端没有实现该方法时，返回只含数量的明细。
- **实盘成交带柜台手续费**：`UnifiedTrade` 新增可选字段 `commission`（默认 `None`）。交易网关填了，`on_trade` 收到的成交对象的 `commission` 就是柜台的值；不填照旧为 0。
- **实盘挂单带方向、委托数量、委托价**：`UnifiedOrderSnapshot` 新增可选字段 `side`、`quantity`、`price`（默认 `None`）。交易网关填了，`get_open_orders()`、`get_order()` 返回的委托就有这三项；此前不经下单请求读到的委托这三项恒为 `None`。
- **`UnifiedPosition` 新增五个可选字段**：`frozen_quantity`、`market_value`、`unrealized_pnl`、`margin`、`last_price`（默认 `None`，排在 `timestamp_ns` 之后），经 `get_position_detail()` 读到。
- **CTP 网关上报委托的方向、数量、价格与持仓的占用保证金、持仓盈亏**：委托回报带 `Direction`、`VolumeTotalOriginal`、`LimitPrice`；持仓查询带 `UseMargin`、`PositionProfit`（同一合约同一方向的今仓行、昨仓行相加）。
- **实盘 `get_account()` 采用柜台给出的持仓市值、冻结资金、占用保证金、浮动盈亏**：`UnifiedAccount` 新增四个可选字段 `market_value`、`frozen_cash`、`margin`、`unrealized_pnl`（默认 `None`，排在 `timestamp_ns` 之后，既有的位置参数写法不受影响）。交易网关填了哪个，`get_account()` 的对应项就用柜台的值（`0.0` 也算给了），`free_margin` 按 `equity - margin` 算；不填时照旧（市值按 `equity - cash` 推算，其余为 0，`free_margin` 等于权益）。此前经柜台交易时这几项恒为推算值或 0：有在途或冻结资金、负债时“市值”与柜台不一致，冻结资金和保证金读出来永远是 0，按 `free_margin` 算仓位会把已占用的保证金当成可用。回测不变。
- **CTP 网关上报占用保证金、挂单冻结、持仓盈亏**：账户查询结果带上 `CurrMargin`、`FrozenMargin + FrozenCash + FrozenCommission`、`PositionProfit`，经上一条进入 `get_account()`。

## [0.3.93] - 2026-11-20

> 规则版本 2.4.2 → 2.5.0：股票、基金、期权的日内 K 线改为从交易时段的连续竞价起点起算（见下文）。用了 1 小时及以上日内窗口的股票类回测、数据里带 09:30 开盘集合竞价 bar 的回测、用 `freq=` 把股票 tick 聚合成 bar 的回测结果会变；期货、自定义时段表、只用 1～30 分钟窗口且数据不含竞价 bar 的回测不变。

### Changed
- **股票、基金、期权的日内 K 线从连续竞价起点起算，不再按整点切**：此前 `subscribe_bars("1h")` 在 A 股上一天切出 5 根（10:00、11:00、11:30、14:00、15:00），实盘网关用 tick 合成的 60 分钟线又是另一种 5 根（10:00、11:00、12:00、14:00、15:00，其中 11:00～11:30 那半小时要到 12:00 才推出），都与行情软件和平台回测用的 K 线（10:30、11:30、14:00、15:00）对不上，同一策略在回测和实盘里算出的指标不同。现在内置的 `CN_STOCK` / `CN_FUND` / `CN_OPTION` 时段表统一按后者切：从每个交易块的连续竞价起点（09:30、13:00）起每个周期一根，不跨午休。`subscribe_bars`、`BarGenerator`、`feed.replay(align="session")`、`run_backtest(data=[Tick, ...], freq=)`、实盘网关的 tick 聚合器（经 `run_live`）同一口径。1～30 分钟的边界不变；1 小时由 5 根变 4 根，2 小时由 4 根变 2 根。期货与自定义时段表、手写 `session_windows` 的订阅不变。
- **开盘集合竞价并入首根 K 线**：数据里打在 09:30 的开盘集合竞价 bar，此前被 `subscribe_bars` 单独切成一根 09:30 的窗口（5 分钟、30 分钟等周期下多出一根），现在并入首个窗口（如 09:35、10:00 那根）。tick 聚合同理：09:15～09:30 的 tick 并入首根；周期为 1 分钟时单独成一根 09:30 的 bar（此前是 09:26 等按分钟切的 bar）。
- **实盘 `day_close_delay` 不足 5 秒时仍调用行情网关的 `configure_session_clamp`**（宽限为 0，不钳制）：这个钩子现在同时把时段解析器交给网关的聚合器用于分桶。

### Added
- `BarAggregator.set_session_resolver(resolver)`：让 tick 聚合器按交易时段分桶；`set_session_clamp` 也会接入其解析器。自己用 `BarAggregator` 合成 bar 的第三方网关，实现了 `configure_session_clamp` 钩子的自动获得新分桶。
- `SessionResolver.tick_bar_bounds(symbol, timestamp, interval_ns)`：某时刻的 tick 所属 K 线的 `(终点, 起点)`，与聚合器分桶一致。`intrabar=True` 的基础周期指标用它预测临时点的时间戳。

### Fixed
- **A 股 tick 聚合下，开盘集合竞价之后 `intrabar` 临时点停发**：临时点的时间戳此前按整点公式预测，与按交易时段切出的 bar 不符时会被判成“行情源按起点打戳”而停发；现在与聚合器用同一规则。

## [0.3.92] - 2026-11-17

> 规则版本 2.4.1 → 2.4.2：量限改为整根 bar 共用、FOK/IOC 按语义终结，保证金账户的账户级风控改用账户口径权益并放行减仓单，最低佣金改为按委托收，按金额设的风控限额计入合约乘数（见下文）。只有“保证金账户 + 期货 + 账户级风控”“账户级风控触发后下减仓单”“开了量限且同一根 bar 上同一标的有多笔委托”“开了量限且用了 IOC/FOK”“量限把小额委托拆成多笔成交”“期货/期权上设了按金额的限额”这几类回测结果会变，其余不变。

### Fixed
- **walk-forward 把预热段的盈亏算进了样本外**：`run_walk_forward` 的每段样本外回测从“样本外起点前 `warmup_period` 根”开始跑，预热期内不调 `on_bar`，但 `on_after_trading`、`on_timer` 等回调照常触发；策略在这些回调里下单时预热段就有成交，而每段样本外的收益此前一律以 `initial_cash` 为基准，这部分盈亏被计入了样本外净值。现在以样本外起点前最后一个权益点为基准。只在 `on_bar` 里下单的策略预热段没有成交，结果不变。
- **量限按整根 bar 共用，不再对每笔委托各算一次**：`volume_limit_pct` 此前对每笔委托单独按“成交量 × 比例”截断，同一根 bar 上 8 笔各 2500 股的委托（成交量 10000、比例 0.25）合计能成交 20000 股，是整根成交量的 2 倍——拆单、多策略槽位、同一标的多笔挂单都会突破量限。现在同一根 bar 上该品种的全部委托共用一个上限，按撮合顺序（先卖后买，同方向按提交先后）依次扣减，用完后其余委托留到后续 bar。只有一笔委托时结果不变。tick 驱动的撮合仍不受量限约束。
- **FOK 会部分成交、IOC 剩余量不撤销**：开了量限后，被截断的 `FOK` 委托会先成交一部分，`IOC` 委托的剩余量继续挂着、之后的 bar 接着成交，二者与普通委托没有区别（0.3.74 记录的已知问题）。现在 `FOK` 当根成交不完就一股不成交、整笔撤销；`IOC` 成交当根能成交的部分，剩余量随即撤销，订单终态为 `Cancelled` 且 `filled_quantity` 为已成交量，`on_order` 收到的也是这个终态。带 OCO 或括号单的 `IOC` 委托按成交处理：对手单照常撤销，止盈止损按已成交量挂出。
- **部分成交后当步被撤的委托，`on_order` 终态被报成已成交**：一笔委托在同一步里既有成交又被撤销时，策略回调收到的终态是 `Filled` 且成交量为旧值。现在以引擎里的终态为准（`Cancelled`，带实际成交量）。
- **保证金账户里账户级风控按错误的权益判定**：`max_account_drawdown`、`max_daily_loss`、`stop_loss_threshold`、`max_position_pct`、总杠杆和行业集中度六条规则，以及 `buying_power`、提交委托时的资金校验，此前把“现金 + 持仓名义市值”当权益。保证金账户（`account_mode="margin"`）开期货仓只占保证金、不扣名义额，于是：持多头时名义额被加进权益，真实亏损 30% 也触发不了回撤规则；持空头时开仓瞬间就被判成亏损；多头平仓后“权益”回落被当成回撤，之后的新单全部被拒。现在统一用账户口径的权益（期货持仓只计浮动盈亏），与 `get_account()["equity"]` 一致。现金账户不受影响。
- **账户级风控触发后连减仓单一起拒**：上述六条规则触发后此前不分开仓减仓一律拒单，仓位平不掉。现在只拒会增加风险的委托，方向与持仓相反且数量不超过持仓的减仓单放行；超过持仓的反手单，平仓腿放行、开仓腿被拒。
- **最低佣金按委托收，不再按成交收**：开了量限（`volume_limit_pct`，A 股标准模板默认开）后，一笔委托会被拆成多笔成交，此前每笔成交各收一次最低佣金——买 300 股拆成 3 笔，佣金从 5 元变成 15 元。现在整笔委托的佣金是“各笔成交佣金之和”与最低佣金中的较大者：首笔成交先按最低佣金收齐，之后的成交只补差额。一次成交完的委托不受影响；印花税、过户费仍按每笔成交额计。适用于股票、基金与 `SimpleMarket`。
- **按金额设的风控限额在期货、期权上漏乘合约乘数**：`strategy_max_order_value`、`strategy_max_daily_loss`、`strategy_max_drawdown`、`strategy_risk_budget`、`portfolio_risk_budget` 与账户级 `max_order_value` 此前一律按“价格 × 数量”计，螺纹钢（乘数 10）一手 4000 元的委托被当成 4000 元而不是 40000 元，浮亏 1000 元被当成 100 元，限额等于被放宽了“乘数”倍。现在都按“价格 × 数量 × 合约乘数”计。股票乘数为 1，不受影响。实盘 `broker_live` 的报单前校验同步修正；`akquant.check_strategy_limits` 新增可选参数 `multiplier`（不传按 1）。
- **回测里 `cancel_group` 撤不掉 OCO 组**：把 `place_oco` 返回的组号传给 `cancel_group` 时，回测会把组号当成订单号去撤，引擎找不到这个号，只留一条日志，两笔订单都还挂着，也不报错。现在按组号撤掉组内全部订单；传拆腿的下单回执时每条腿都撤。实盘不受影响。
- **Rust 侧崩溃时实盘收尾摘要写成“Manual Stop”**：引擎内部 panic 抛出的异常不属于 `Exception`，此前绕过了错误处理，摘要标题仍是 `Manual Stop`，也没有 CRITICAL 日志，崩溃的会话看起来像正常手动停止。现在摘要标为 `ABORTED ON ERROR` 并记 CRITICAL，异常照旧向外抛；`on_stop` 与此前一样会执行。
- **教材第 15 章把回测存档写成了实盘恢复手段**：“回测→实盘最小切换清单”曾建议用 `save_checkpoint` / `run_from_checkpoint` 实现宕机后续跑，但这两个接口只用于回测与历史回放，`run_live` 不读也不写存档。已改为实际情况，并在 15.5.4 补充说明：实盘重启后持仓、资金、柜台挂单从柜台重新同步，本地止损单、OCO/括号单关系和策略变量会丢失，需要策略自行重建。
- **回测入口的类型存根漏了 tick 输入**：`run_backtest(data=...)` 一直接受 `list[Tick]` 与 `Bar`、`Tick` 混合的列表，但类型存根里的 `BacktestDataInput` 没有列出，传 tick 列表时类型检查器会误报。现已补上，运行行为不变。
- `docs/llms.txt`（给 AI 助手看的说明）仍写着 `prepare_data` 支持 `source="akshare"`、`akquant[mcp]` 自带 AKShare，已改为 0.3.91 的实际情况，并补上“AKTools `save_data` 存盘，再用 `source="file"` 读入”的两步用法。

### Performance
- **只有日期的日线回测提速约 2.5 倍**：单标的日线、空策略由每根 bar 约 60 微秒降到 22～30 微秒（1,456 根由 100 毫秒降到约 43 毫秒，20,000 根由 1.1 秒降到约 0.44 秒）。此前每个交易日各做一次带时区的 `pd.Timestamp` 换算（约 18 微秒一次），占这类回测耗时的六成；现改为整批换算，结果逐值不变。分钟线和 tick 回测本来不走这条路径，耗时基本不变。

### Changed
- **联网示例在取数失败时改用合成数据，不再直接报错退出**：`examples/` 下 11 个示例（`01_quickstart`、`11`、`17`、`21`、`26`、`59` 与 `strategies/01`～`04`、`06`）此前在未安装 AKShare、断网或 AKShare 接口改名时直接报错。现在会打印一行警告并改用固定种子的合成日线跑完；合成数据的回测结果没有参考意义。能取到数据时行为不变。
- `docs` 可选依赖里的 AKShare 下限由 1.0.0 提高到 1.20.64（示例与内置日历更新脚本用的是该版本起的接口名），并限定 Python 3.11 及以上才安装。

### Internal
- `scripts/bench_engine_perbar.py` 新增 `daily` 档位（单标的只有日期的日线、空策略），用来盯住每个交易日一次的 Python 侧日期换算开销；原有档位都是多标的或分钟线，这部分开销被摊薄后看不出来。
- CI 新增 `Tests` 工作流：在 PR 与 `main` 上跑全部 Python 测试（此前测试只在本地跑）。

## [0.3.91] - 2026-11-16

> 规则版本仍为 2.4.1，回测结果不变。

> 本版含破坏性变更：MCP 的 `prepare_data` 移除 `source="akshare"`，`akquant[mcp]` 不再附带 AKShare，详见下文。

### Removed
- **MCP 的 `prepare_data` 移除 `source="akshare"`，`akquant[mcp]` 不再依赖 AKShare（破坏性变更）**。AKQuant 的 MCP 不再联网取数：取数由 AKShare 的官方 MCP 服务 AKTools 负责，两边各做一件事，AKQuant 也不必再跟着 AKShare 的接口改名发版。
    - 真实行情改为两步：用 AKTools 的 `save_data`（AKTools 0.1.12 起）把数据存成 CSV，再把它返回的路径连同 `symbol` 传给 `prepare_data`，即 `{"source": "file", "path": "<save_data 返回的 path>", "symbol": "600519"}`。没有接入 AKTools 时，先自行把数据存成 CSV 或 Parquet 放进项目目录。
    - 仍传 `source="akshare"` 会报错，报错里写有上面的替代做法。
    - `uvx --from "akquant[mcp]" akquant-mcp` 首次启动不再下载 AKShare 及其依赖。Python 环境里另外需要 AKShare 的（如运行联网示例），请自行 `pip install akshare`。

## [0.3.90] - 2026-11-15

> 规则版本仍为 2.4.1，回测结果不变。

> 本版含破坏性变更：移除 `fetch_akshare_symbol`，详见下文。

### Removed
- **移除 `aq.fetch_akshare_symbol` / `akquant.utils.fetch_akshare_symbol`（破坏性变更）**。它只是给 6 位代码补上市场前缀后转调 AKShare 的一个接口，而 AKShare 的接口名会变（见下条），内置这层转调只会让 AKQuant 跟着失效。AKQuant 不负责取数：用任何数据源拿到 DataFrame 后直接传给 `run_backtest(data=df)` 即可。原先的调用改成直接调 AKShare，代码要带市场前缀：
    ```python
    import akshare as ak

    df = ak.stock_zh_a_hist_sina(symbol="sh600000", start_date="20240101", end_date="20241231", adjust="qfq")
    ```

### Added
- **MCP 的 `prepare_data(source="file")` 可以直接读 AKTools 存下的数据文件**。AKTools（AKShare 的官方 MCP 服务）0.1.12 新增 `save_data` 工具，把接口的完整数据存成本机 CSV；AKQuant 的 MCP 现在除项目根目录外，还允许读 AKTools 的数据目录（环境变量 `AKTOOLS_DATA_DIR`，默认 `~/.aktools/data`，与 AKTools 的取法相同），助手可以“AKTools 取数存盘，再交给 AKQuant 回测”，不必把数据目录设在项目目录内。
    - 放行只对数据文件生效，且仍只读 `.csv` 和 `.parquet`；策略文件等其余路径照旧只认项目根目录。
    - 读 AKTools 目录里的文件时必须传 `symbol`（文件里已有标的列时除外）：文件名是“接口名加参数哈希”，此前不传会把文件名当成标的名，现在直接报错并提示。项目目录内的文件不传 `symbol` 时仍用文件名，行为不变。

### Changed
- **MCP 的 `prepare_data` 认中文列名**：`开盘`、`最高`、`最低`、`收盘`、`成交量`、`股票代码` 现在与英文列名等价，AKShare 东方财富行情接口的数据存成文件后可以直接读（此前报“缺少必需列”）；`股票代码` 列在 CSV 中按文本读，`000001` 不会变成 `1`。列名改用 `run_backtest(data=df)` 的同一张别名表，因此标的列还认 `code`、`ticker`，成交量还认 `vol`。
    - 行为变化：文件里有 `code` 或 `ticker` 列而没有 `symbol` 列时，现在用这一列作为标的，此前会忽略它、改用参数 `symbol` 或文件名。
    - 成交量单位不做换算：东方财富行情接口的单位是“手”，需要按成交量做限制或计算时请先自行换算。

### Fixed
- **AKShare 1.20.45 起接口改名，MCP 的 `prepare_data(source="akshare")` 与多数联网示例失效**：`stock_zh_a_daily` 在 1.20.45 改名为 `stock_zh_a_daily_sina`、1.20.64 再改为 `stock_zh_a_hist_sina`，`tool_trade_date_hist_sina` 在 1.20.45 改名为 `calendar_trade_date_hist_sina`，旧名已被删除。
    - MCP 的 AKShare 取数改在 MCP 模块内部实现，三代接口名都认，新旧版本的 AKShare 都能用；已装版本里一个都找不到时，报错会写明是接口名对不上，不再报成“请求失败”。
    - 示例、文档与内置日历更新脚本统一改用新接口名，运行这些联网示例需要 AKShare 1.20.64 及以上（要求 Python 3.11.5 及以上）；带离线合成数据的示例不受影响。

## [0.3.89] - 2026-11-14

> **规则版本 2.4.1**：把订单对象直接传给 `cancel_order` 的策略（如 `for o in self.get_open_orders(): self.cancel_order(o)`），回测结果会变——此前撤单不生效、订单照常挂着或成交，现在会被撤掉。其余策略的回测结果不变（本版的性能改动逐值不变）。
> 本版含破坏性变更：移除 `miniqmt` / `ptrade` 占位接口、`run_live` 的 CTP 参数移入 `gateway_options` 且 `broker` 不再有默认值、费率模板 `cn_stock_miniqmt` 改名 `cn_stock_standard`，详见下文。

### Removed
- **移除内置的 `miniqmt` 与 `ptrade` 券商接口（破坏性变更）**。这两个接口一直是占位实现：不连接真实柜台，下单只在内存里记一笔，从未具备实盘能力；加之 2026 年下半年起多家券商已停止个人客户的 miniQMT 接入，继续保留只会让人误以为可用。
    - `run_live(broker="miniqmt")`、`run_live(broker="ptrade")` 以及 `create_gateway_bundle` 的这两个名字不再可用，会报未知 broker。
    - 删除 `MiniQMTMarketGateway`、`MiniQMTTraderGateway`、`PTradeMarketGateway`、`PTradeTraderGateway` 四个类，以及模块 `akquant.gateway.miniqmt`、`akquant.gateway.ptrade`、`akquant.gateway.brokers.miniqmt`、`akquant.gateway.brokers.ptrade`。
    - 内置的实盘柜台接口现在只有 `ctp`（期货），另有 `replay` 用于回放；A 股等其他柜台请通过 `register_broker` 注册自定义 broker 接入。

### Fixed
- **`cancel_order` 传订单对象时悄悄不撤单**：`for o in self.get_open_orders(): self.cancel_order(o)` 这种写法此前不生效——订单对象被转成一串描述文字当作订单号，引擎找不到这个号也不提示，订单一直挂着。现在订单对象取其 `id` 正常撤单；回测与实盘同一入口，都已修正。此前这样写的策略，订单现在会真的被撤掉，回测结果会随之变化。
- `cancel_order` / `cancel_group` 收到认不出的入参（`None`、数字、列表等）时抛 `TypeError` 并说明可接受的类型，不再转成字符串去撤一个不存在的订单。`cancel_group` 传订单对象同样报错，并提示改用 `cancel_order`。
- **同一个 `Engine` 跑完一次后改配置再跑，策略仍按旧配置算**：策略上下文里的风控配置与合约表是首次回调时的快照，再次 `run()` 不刷新，第二次运行里 `ctx.risk_config`、可用买入力（`ctx.buying_power`）等仍按第一次运行时的配置。现在每次 `run()` 开始时刷新。只影响手工复用 `Engine` 的用法；`run_backtest` 每次新建引擎，不受影响。

### Changed
- **回测提速：用到指标、持仓较多或下单较多的策略明显变快，回测结果不变**。空策略本来就快，慢的是下面四处，现已分别处理：
    - `self.I(PrecomputedIndicator(...))` 的逐 bar 取值不再每次构造 pandas 时间对象并调用 `Series.asof`，改为在整数时间戳数组上定位。两个指标的策略每根 bar 从约 48 微秒降到约 18 微秒。顺带修正：时间索引精度比纳秒粗（如秒级）而查询时刻带零头时，此前会取到 NaN，现在取到前一个值。
    - 账户指标（权益、占用保证金等）在一根 bar 上原先要把全部持仓遍历五遍，现在输入没变就复用上一次的结果；没有在途订单时不再做撮合前的资金推演，有在途订单时也推迟到真有订单成交才做。`get_account()` 里的 `frozen_cash` 改为策略读到时才算（数值不变）。100 个持仓只持有不交易的回测每根 bar 从约 115 微秒降到约 30 微秒。
    - 持仓均价表只在成交或拆股后重建，不再每根 bar 重算。分批建仓、持有很多批次的策略（7200 批）每根 bar 从约 85 微秒降到约 27 微秒。
    - 已平仓交易表此前每平一笔仓就整表复制一次，成交回报按订单号查找时还要逐个比较全部历史订单，累计开销随笔数平方增长；现在两者的单笔开销都与累计笔数无关。单标的 3.6 万笔订单的回测从约 31 秒降到约 5 秒。
- **同周期订单被延后撮合的告警改为每次运行汇总**：多标的策略里，同一时间片先减仓后加仓的订单会被延后撮合，此前每笔一条 WARNING（`Deferred same-cycle order until ...`），一次回测可达数千条。现在每次运行只有第一笔按 WARNING 输出（仍带完整订单上下文），其余降为 DEBUG，运行结束时再输出一条汇总（`Deferred N same-cycle orders in this run ...`）。撮合行为不变。按这条告警的条数做统计或告警规则的，需要改读汇总里的笔数。
- 教材第 4 章对比示例（`ch04_comparison.py` 及其函数式孪生）的 AKQuant 一侧改用 `self.I()` 预计算指标，回测结果不变。
- 英文策略指南补上 `OrderReceipt`、`cancel_group` 与撤单入参的说明；中英文 API 参考补上 `cancel_group`。
- `scripts/bench_engine_perbar.py` 新增 `indicators` / `holdings` / `accumulate` / `churn` 四个档位，对应上面四类开销；会下单的档位每轮核对订单确实成交。同时修正合成数据的时间戳：原先日线落在闭市时段，`positions` 档的建仓单从未成交，测到的并不是持仓路径。
- **`run_live` 的 CTP 连接参数移入 `gateway_options`（破坏性变更）**。`run_live` 与 `LiveRunner` 顶层的 `md_front`、`td_front`、`broker_id`、`user_id`、`password`、`app_id`、`auth_code` 七个参数已删除，继续传会报 `TypeError`。键名不变，改放进 `gateway_options`：`run_live(..., broker="ctp", gateway_options={"md_front": ..., "td_front": ..., "broker_id": ..., "user_id": ..., "password": ..., "app_id": ..., "auth_code": ...})`。这样所有 broker 的连接参数走同一个入口，`broker`（用哪个接口）与 `broker_id`（CTP 的期货公司代码）也不再并排出现。
- **`run_live` 的 `broker` 不再默认 `"ctp"`（破坏性变更）**。必须显式传 `broker`，或同时传 `market_broker` 与 `trader_broker`；都不传会报错并列出可用的名字。此前只传 `market_broker`/`trader_broker` 而不传 `broker` 的会话，`client_order_id` 的前缀由 `ctp-` 变为交易侧 broker 的名字。
- **`broker="ctp"` 的交易通道参数收紧（破坏性变更）**。`td_front`、`broker_id`、`user_id`、`password`、`app_id`、`auth_code` 六项要么都不给（只接行情），要么全给；只给一部分会报错并指出缺哪几项。此前缺 `broker_id`、`app_id`、`auth_code` 时会悄悄使用 SimNow 仿真环境的值，缺 `td_front` 或 `user_id` 时会悄悄不建交易通道。连接 SimNow 请显式传 `broker_id="9999"`、`app_id="simnow_client_test"`、`auth_code="0000000000000000"`。
- **A 股费率模板 `cn_stock_miniqmt` 改名为 `cn_stock_standard`（破坏性变更，不保留别名）**。模板参数不变（佣金 0.0003、最低 5 元、印花税 0.0005、过户费 0.00001、滑点 0.0002、成交量上限 0.2、一手 100 股、T+1），回测结果不受影响。继续传旧名会报错并提示新名字，把 `broker_profile="cn_stock_miniqmt"` 改成 `broker_profile="cn_stock_standard"` 即可。
- README 重写：补充实盘与品种范围的说明，快速开始不再传交易日历（0.3.86 起中国时区已内置交易所日历，传与不传结果相同），中英文文档的快速开始同步修改；删除失效的报表示例链接。

## [0.3.88] - 2026-11-13

### Changed
- 依赖升级：PyO3 0.29.2 → 0.30.1、rust-numpy 0.29 → 0.30，并更新 `Cargo.lock` 中的其余依赖（uuid 1.29.2、rust_decimal 1.43.0、pyo3-log 0.13.5、pyo3-stub-gen 0.23.2 等）。PyO3 0.30 修复了 `#[pyclass]` 类型可能的内存泄漏和 `#[pyfunction]` 自 0.28 起在 CPython 3.11+ 上调用变慢的问题，并确认支持 Python 3.15 正式版。对外接口与回测结果不变，规则版本不变。
- `rust_decimal_macros` 只在测试中使用，从 `[dependencies]` 挪到 `[dev-dependencies]`，消除 cargo 的未使用依赖告警。

## [0.3.87] - 2026-11-13

### Fixed
- **因子表达式支持逻辑组合**（#446）：文档一直写着条件里可以用 `&`、`|`，但解析器从未实现，照文档写会报 `ValueError: Unsupported binary operator: <class 'ast.BitAnd'>`。现在 `&`、`|`、`~` 以及等价的 `and`、`or`、`not` 都可用，如 `If((Close > Open) & (Volume > Ts_Mean(Volume, 20)), 1, 0)`。逐元素计算、没有短路；空值按三值逻辑处理（`空 & False` 得 `False`、`空 | True` 得 `True`）。`&`、`|` 两侧的比较漏写括号时，报错会说明加括号或改用 `and`、`or`。旧版本可用嵌套写法 `If(A, If(B, 1, 0), 0)` 代替。

### Changed
- 文档补充 0.3.86 内置交易所日历的一处影响：`broker="replay"` 回放走实盘入口，不按数据修正日历，回放数据落在休市日（如手工造的从 2024-01-01 元旦起的数据）时当天全天闭市、订单不成交（0.3.85 及以前按工作日推算，会成交）。请把数据放在真实交易日，或用 `trading_calendar=` 把这些日期列为交易日。

## [0.3.86] - 2026-11-11

> **规则版本 2.4.0**：不传 `trading_calendar` 时的缺省交易日历变了。受影响的是此前靠“周一至周五”推算交易日的运行：`schedule_daily` 等按交易日触发的定时任务不再在节假日触发；节前收盘后 `self.trading_day` 直接是节后首个交易日；数据里含周末或节假日日期的回测，这些日期各自成为一个交易日（此前并入下一交易日）。只含真实交易日的 A 股日线回测，收益、回撤等数值不变。显式传了 `trading_calendar` 的运行不受影响。

### Changed
- **不用再传交易日历：中国时区内置交易所日历，回测按数据修正**。此前不传 `trading_calendar` 时按“周一至周五”推算交易日并每次运行告警，节假日被当作交易日（照常开日、结算、触发交易日钩子与每日定时任务），带夜盘的期货在节假日前后的交易日归属也会算错；要避免就得每次自己取日历传进来。现在：
    - 中国时区（`Asia/Shanghai` 等）缺省使用随包附带的交易所日历（沪深及期货交易所的休市安排，1990-12-19 起，本版覆盖到 2026-12-31），回测与实盘都生效；`SessionResolver.builtin_calendar_range()` 返回覆盖范围。
    - 回测把数据里出现过行情的日期并入交易日（本地时刻 06:00 之后有 bar 才算，夜盘跨过午夜的部分不算）。超出内置日历范围的日期、以及非中国时区的自定义时段表，所有标的都没有行情的工作日不算交易日。内置日历覆盖的交易日不会因为数据里没有行情而被剔除（个别标的停牌时当天仍是交易日）。
    - 告警只在交易日确实要靠“周一至周五”推算时出现：回测不再告警；实盘在内置日历 30 天内到期或已过期时告警一次，非中国时区的非全天候时段表未传日历时照旧告警一次。
    - 显式传入的 `trading_calendar` 仍以用户为准，行为不变。
    - 已知限制：`run_from_checkpoint` 续跑段、`DataFeed` 与 tick 形态的数据不按数据修正日历，只用内置日历；内置日历每年随交易所公布的休市安排更新（`scripts/update_cn_exchange_calendar.py`），需要升级 AKQuant 才能拿到下一年的安排。

- **`BarGenerator` 的日线 `interval_start` 跨节假日时指向节前最后一个交易日的收盘**（此前按工作日推算，指向节假日当天）。
- **MCP `run_backtest` 的报错更容易定位和修改**：多标的策略里共用增量指标实例（`self.I(SMA(5), name="ma")`）的错误在框架内部抛出，此前 `error.user_frames` 为空，现在指回对应的 `self.I` 声明行；`AttributeError` 的 `error.hint` 给出相近的属性名（没有相近名字且属性不多时列出全部可用属性）；`self.I` 传错位置参数或关键字、没设历史深度就取历史数据这几类错误补了 `error.hint`。

### Added
- `SessionResolver` 新增 `uses_builtin_calendar`、`builtin_calendar_covers(day)`、`builtin_calendar_range()`、`with_calendar_adjustments(added, removed)`；`Engine` 新增 `set_calendar_adjustments(added, removed)`。
- **MCP `get_api` / `search_api` 能查类成员**：此前只索引顶层导出、`Strategy` 成员和 `run_backtest` 参数，`get_api("BarBatch.missing")`、`get_api("Bar.close")`、`get_api("BacktestResult.metrics_df")` 都报“找不到 API”。现在其余导出类的字段、属性、方法和枚举值都按 `类名.成员` 收录。
- **MCP `check_strategy` 新增两条诊断**：`bad-call-args`——`self.<Strategy 方法>(...)` 的位置参数过多、缺必填参数、同一参数传了两次（如 `self.I("SMA", 5)`，此前要到回测才报错）；`unknown-attribute`——`on_bar` 的 `bar`、`on_bars` 的 `batch`、`on_tick` 的 `tick` 上访问了不存在的属性（如 `bar.clsoe`），提示里给出相近的属性名。入参在函数里被重新赋值时不检查。

## [0.3.85] - 2026-11-11

> 规则版本不变（2.3.1）：回测结果不受影响。实盘重写了 `on_cross_section` 的策略，该钩子现在会被调用（此前从不触发）。

### Added
- **`on_bars(batch)`：同一时间片的 bar 到齐后回调一次**（#441，实验性）：多标的策略要在每根 bar 上对全部标的统一打分、调仓时，重写 `Strategy.on_bars(batch)`（函数式：`run_backtest(..., on_bars=fn)` / `run_live(..., on_bars=fn)`）。`batch` 是新增的 `akquant.BarBatch`：`batch.bars` 按标的升序，`batch["600000"]` / `batch.get(...)` 按标的取，`batch.missing` 是此前出现过、本片没有 bar 的标的，`batch.flush_reason` 是派发原因。回测（及 `broker="replay"`）在时间片结束、下一片开始之前触发，缺 bar 的时间片与最后一片都触发，其中下的单与在本片最后一根 `on_bar` 里下单同一口径。实盘在此前见过的标的全部到齐时触发，否则等到时间片时刻 + `bars_deadline_seconds`（策略类属性，默认 5 秒，须大于行情源的补发延迟）；截止后才到的 bar 只触发 `on_bar`。`on_bar` 不变，两者可同时重写（先逐根 `on_bar`，再 `on_bars`）；不重写 `on_bars` 的策略行为与结果不变。

### Fixed
- **实盘里 `on_cross_section` 从不触发**：它的触发时刻原先由回测数据预先算出，实盘（`run_live`，含 `broker="replay"`）没有这一步，重写了该钩子也不会被调用，且没有任何提示。现在实盘按 bar 的到达情况判断：此前见过的标的当日都已出现过 bar 的首个时间片派发后触发，每个交易日一次（到齐即触发，否则等 `bars_deadline_seconds`）；当日尚未出现的标的此刻不在交易时段（如没有夜盘的品种）则继续等，在交易时段却没有 bar 的按停牌处理、不等。回测不变。

### Changed
- **文档与示例不再教“在 `on_bar` 里攒满全部标的再执行”**：这种写法只要有一个标的停牌或缺 bar，那一片就凑不齐、整片不触发且没有任何提示。策略指南 3.5 节与 `examples/strategies/06_stock_momentum_rotation_bucket.py` 改用 `on_bars`。

## [0.3.84] - 2026-11-09

> **规则版本 2.3.1**：同一次回调里下单后又撤掉这张单的策略，回测结果会变（此前撤单被忽略、订单照常成交）；带在途订单存档续跑的策略，续跑段的订单回调不再重复。

### Fixed
- **同一次回调里撤掉刚下的单，撤单被忽略、订单照常成交**（#440）：在下单的同一次回调里撤这张单——包括在该单的 `on_order(New)` 回调里撤、或在同一个 `on_bar` / `on_timer` / 窗口 bar 回调里下单后立即 `cancel_order`——此前引擎还没登记这张单，撤单被当成未知订单忽略（日志里一条 `Ignored cancel request for unknown order`），订单之后照常成交；而 `get_order` 一直显示 Cancelled（成交后也是）、`get_open_orders` 也不再列出它，账面与实际不符。现在这类撤单会在订单进入引擎时立即执行（撮合之前，含当根收盘成交的设置），策略收到 `on_order(Cancelled)`，订单不会成交；被风控拒掉的单不再多出那条告警；撤一个根本不存在的订单号仍照旧告警。实盘 paper / replay 同样修复，经柜台的实盘不受影响。另外，`get_order` 不再把已成交、已拒等已结束的单显示为已撤。
- **存档续跑后，订单在终态之后又收到一次旧状态的 `on_order`**：带在途订单存档、续跑时，续跑段里状态有变化的订单可能在终态之后又收到一次旧状态的 `on_order`（如 Cancelled 之后又来一次 New）。现在存档会保存已通知过的订单状态（以及已触发过 `on_reject` 的订单），续跑后不再重复通知。0.3.83 的存档照常可读。

## [0.3.83] - 2026-11-08

> **规则版本 2.3.0**：持仓超过历史深度的交易，`trades_df` 里的 `mae`、`mfe`、`max_drawdown_pct` 会变成正确值（此前被截断，常见结果是 0），成交、盈亏、权益与各项收益指标不变；取历史 `count` 超过保留长度、或指标回看超出 `lookback` 的策略，此前拿到的是残缺数据，现在自动加长后结果会变。

### Fixed
- **持仓较久的交易，MAE / MFE / 持仓内最大回撤被悄悄算错**：这三个数是平仓时回头扫描历史缓冲区算出的，而缓冲区只保留 `history_depth` 根（设了 `warmup_period` 或用了会自动推断预热期的指标时通常只有几十根；什么都不设时为 10000 根）。持仓更久时，开仓后那段行情已被淘汰，结果只反映平仓前最后几根 bar——实测 `history_depth=30`、持仓 500 根、真实 MAE 为 -40% 的交易记成了 0；不设历史深度时持仓超过 10000 根同样记成 0。现在每笔未平持仓从开仓起自己累计持仓期间的最高价、最低价和回撤，平仓时直接用，不再依赖历史长度。算法与原扫描逐位相同（初值取开仓价、含开仓那根 bar、含平仓价、按路径算回撤；有 bar 序列按 bar 算，否则按 tick），持仓不超过历史深度时结果完全不变（随机化等价性测试对照原扫描算法锁定）；唯一的例外是跨拆股的持仓：现在按拆股比例换算已累计的极值，原扫描算法用的是未复权的历史行，这一处是修正。累计状态随存档保存，恢复后接着累计。到期结算与强制平仓的成交仍记 0，与此前一致。

- **策略要的历史比框架保留的多时，悄悄拿到残缺数据**：`get_history(count=N)` / `get_history_multi` 的 `N` 超过保留长度（`history_depth` / `warmup_period`）时，此前前面永远补 NaN 且没有任何提示，按它算的均值等会一直是 NaN 或偏差；`self.I(..., lookback=L)` 之后取 `ind[n]`（`n >= L`）此前永远返回 `None`，与预热期还没有值分不开。现在第一次超出时自动加长到够用并告警一次（给出该设的值），加长之前已丢掉的数据补不回来，此后满 `N` 根 bar 起拿到完整数据。只是预热期数据还不够时不告警。多个策略共用一份历史缓冲区，别的策略已加长过时不告警。自动加长有上限：取 10000（0.3.82 的默认容量）与策略显式声明的 `history_depth` / `warmup_period`（指标为声明时的 `lookback`）中的较大值；需要的长度超过上限时不再加长，单独告警一次，照旧返回残缺数据，以免 `get_history(self.bars_held)` 这类随时间增长的 `count` 让实盘里的缓冲区无限增长（加长是对全部标的、bar / tick / 窗口序列一起加长）。`StrategyContext` 新增 `ensure_history_capacity(capacity)`。

### Changed
- **订单事件改由 Rust 订单账本产出，回测更快**：每次策略回调前后都要做的订单事件检查（比对在途、撤单、拒单、过期与成交，决定触发哪些 `on_order` / `on_reject` / `on_trade`），原先每次都在 Python 里把上下文的订单列表与一份影子账本逐一比对，即使没有任何订单也照跑。现在比对、去重、终态留档都在 Rust 侧的“订单账本”里完成（每个策略槽一本，随存档保存），Python 只按顺序调用回调；回调种类、顺序、时机与参数数值不变（由回调轨迹基线测试锁定）。20 万根 A 股分钟 bar 的空策略回测从约 2.8 秒降到约 2.5 秒（简单策略约 3.4 秒降到约 2.9 秒），折合每根 bar 空策略省约 1.8µs（约 13%）、简单策略省约 2.6µs（约 15%）。几处细微差别：回调收到的订单对象每次新建（数值相同），框架不再改写策略自己存下的旧订单对象的状态；一次订单事件检查分两段派发（先主动撤单、拒单与过期，再新单、在途变化与成交），在后一段的回调里用 `get_order` 查本次检查中稍后才通知变化的单（新单、部分成交、撤单、成交），查到的已是变化后的状态（此前是变化前的状态）；从存档续跑时，`on_resume` / `on_start` 里用 `get_order` 查存档前的在途单返回 `None`（第一根 bar 起恢复可查，与同一时刻 `get_open_orders()` 返回空列表一致）；直接用底层 `Engine.set_strategy_slots` 配多个槽位（不经 `run_backtest` / `run_live`）时，成交只派给所属槽位，不再广播给其他槽位。`StrategyContext` 新增 `order_events` 与 `find_order`（框架内部使用）。
- **历史缓冲区默认容量从 10000 降到 1，多标的回测内存大幅下降**：此前为了让 MAE / MFE 有历史可扫，即使策略不取历史，也给每个标的预留 10000 行。MAE / MFE 改为边走边算后不再需要它；策略要取历史时，容量按各策略设的 `history_depth` 设置（回测还会计入 `warmup_period` 与指标推断的预热期）：在 `__init__` 或 `on_start` 里调用 `set_history_depth` 都生效，实盘、槽位策略与直接调用 `Engine.run` 时同样如此；运行中再调用会立即加长。2000 个标的、250 个交易日的日线回测，回测期间新增的内存从约 1130MB 降到约 260MB。
- 存档格式变化：未平持仓记录新增累计极值字段，旧存档恢复后这些字段为空（只按开仓价与平仓价计）；订单账本改随引擎存档，用 0.3.82 及更早的存档续跑时，存档时的在途单会再收到一次 `on_order(New)`。不再保证与旧版本存档兼容。
- 教材第 4 章示例（`examples/textbook/ch04_comparison.py` 及函数式版）取历史的长度改为与预热期一致，运行时不再触发自动加长告警，回测数值不变。

## [0.3.82] - 2026-11-07

> **规则版本不变（2.2.0）**：回测数值不变，只是更快。

### Changed
- **回测提速约一倍：历史缓冲区不再每根 bar 整段复制**：引擎的历史缓冲区默认容量是 10000（用于平仓时计算 MAE/MFE，`history_depth` 不设时也是这个值），而每写入一根 bar，都会把该标的的整段序列（6 列 × 1 万个数值，约 480KB）复制一份，只为在盘前钩子 `on_pre_open` / `on_before_trading` 里带截止时刻取历史时，能拿到“最近一次写入之前”的序列。这一项占了空策略回测一半以上的时间。现在只记下写入时被挤出的最老一行和本次新建的 extra 列，需要时现拼出同样的序列，逐值与原来的整份复制一致（有随机化的等价性测试锁定）。20 万根 A 股分钟 bar 的空策略回测从约 6.6 秒降到约 3.1 秒、简单买卖策略从约 7.7 秒降到约 3.6 秒（成交与权益逐值相同）；多标的回测时历史缓冲区的内存占用也减少一半。对外接口、存档格式与回测数值都不变。

## [0.3.81] - 2026-11-07

> **规则版本不变（2.2.0）**：回测数值不变。**不兼容变更**：多标的指标在 `on_bar` / `on_tick` / 窗口回调之外不写标的取值，由静默返回别的标的的值改为抛 `ValueError`，见下方 Changed。

### Added
- **指标绑定对象新增 `.of(symbol)`，在任何回调里按标的取值**（#434）：`self.ma.of("510300")[0]` 返回固定到该标的的视图，支持 `[n]` 回溯、`len()`、多值分量（`self.macd.of(s).dif[0]` / `self.macd.dif.of(s)[0]`）与 `is_ready` 等属性，增量指标与预计算指标写法相同；标的不在声明的 `symbols=` 之内时抛 `ValueError`。热启动存档会连同固定的标的一起恢复。新增示例 `examples/79_multi_symbol_indicator_timer.py`（ETF 轮动，`on_timer` 里按标的读动量与均线）。

### Fixed
- **`self.I(factory=lambda: PrecomputedIndicator(...))` 第一根 bar 就抛 `NotImplementedError`**（#434）：`factory=` 一律按增量指标处理、每根 bar 调 `update()`。现在声明时调用一次 factory 识别类型：产物是没有自己实现 `update()` 的 `PrecomputedIndicator` 时按预计算处理（它本身按标的缓存结果，天然多标的）；继承它又实现了 `update()` 的类仍按增量处理（`examples/60` 的写法不变）。增量指标的这个探测实例交给第一个标的，factory 的调用次数不变。

### Changed
- **在 `on_bar` / `on_tick` / 窗口回调之外，多标的指标不写标的取值改为报错**（#434）：原先按 `self.current_bar` 解析标的，而它在 `on_timer` 里停在最后处理的那根 bar 上、在 `on_cross_section` 里是 `None`，于是 `on_timer` 里 `self.ma[0]` 静默返回别的标的的值，`on_cross_section` 里恒为 `None`，按它下单的轮动策略拿到的是错值。现在不写标的时：`on_bar` / `on_tick` / `subscribe_bars` 窗口回调里取该回调的标的（嵌在其中同步触发的 `on_order` 等沿用）；其他回调里指标只跟踪一个标的（只跑一个标的、`symbols=` 只声明一个、或共享实例）时取它，跟踪多个标的时抛 `ValueError` 并提示改用 `.of(symbol)`。单标的策略与只在 `on_bar` 里读指标的策略不受影响。迁移：把 `on_timer` / `on_cross_section` / `on_order` / `on_trade` 里的 `self.ind[0]` 改成 `self.ind.of(symbol)[0]`。
- 文档：《自定义指标指南》新增“多标的：按标的取值 `.of(symbol)`”一节；自定义增量指标示例不再继承 `PrecomputedIndicator`（任何有 `update()` 的对象即可）；常见误区与选择建议注明 `factory=` 只为增量指标而设、预计算指标直接传实例。策略手册、API 参考与 MCP 指标指南同步（中英文）。

## [0.3.80] - 2026-11-07

> **规则版本 2.2.0**：含基金（ETF）标的、且走中国市场规则（`t_plus_one=True`、含期货或期权、或有标的设置了 `sellable_after_days`）的回测，基金手续费会变化——此前按引擎默认费率收取，现在按传入的全局费率收取（不传时与股票一样为 0）；其余回测不变。paper 会话不传新参数时行为与此前一致。

### Added
- **`run_live` 新增 paper 撮合参数 `commission_rate` / `stamp_tax_rate` / `transfer_fee_rate` / `min_commission` / `slippage` / `volume_limit_pct`**（#409）：paper 会话由 AKQuant 自己撮合，与回测是同一个撮合器，但此前费率固定为默认值（佣金万分之三、印花税万分之五、过户费十万分之一、最低佣金 5 元）、没有滑点、不限成交量，模拟盘只能绕道引擎内部接口才能与回测按同一口径成交。现在这六个参数与 `run_backtest` 同名同义：费率作用于股票与基金（ETF），印花税只在股票卖出时收取，不传的项沿用上述默认值；期货、期权沿用默认费率，会话里只有期货/期权标的却传了费率参数时报错；`slippage` 与回测同格式（`ticks` 按标的 `tick_size` 换算）；`volume_limit_pct` 截断量按手数取整。`trading_mode="broker_live"` 由柜台撮合，传了任一参数即抛 `ValueError`。

### Fixed
- **回测的全局费率不作用于基金（ETF）**：走中国市场规则时，`commission_rate` / `commission_policy` / `transfer_fee_rate` / `min_commission` 只写进股票的费率配置，基金一直按引擎默认费率收取（佣金万分之三、过户费十万分之一、最低 5 元），传了费率也不生效——例如 `commission_rate=0.0001` 下 100 万元成交额的基金买单收 310 元而不是 100 元；不开 T+1 时所有资产共用一份费率，反而正常。现在这四项同样作用于基金，基金也支持 `commission_policy` 的 `fixed` / `per_unit` 口径；印花税仍不作用于基金（场内基金不收）。单独给基金设费率的 `fund_commission` / `fund_transfer_fee` / `fund_min_commission` 仍优先，且 `run_from_checkpoint` 续跑段现在也会重新下发它们（此前续跑段丢失）。按品种的 `InstrumentConfig` 费率覆盖不受影响。新增 `Engine.set_fund_fee_policy`。
- **API 参考把提交时验资被拒的情形写反了**（#410）：`NextOpen` 下按开盘价算好数量的满仓市价买单，在次日**低开**（开盘价低于前收盘）乃至平开时会被提交时验资拒绝（参考价是前收盘、可用资金还要扣安全垫），文档原写成“跳空高开”。中英文同步更正。

## [0.3.79] - 2026-11-06

> **规则版本不变（2.1.3）**：只改了 MCP 服务的握手信息与文档，回测数值不变。

### Fixed
- **MCP 握手不报版本**：`akquant-mcp` 的初始化响应里 `serverInfo.version` 是空字符串，客户端看不出连上的是哪个版本。现在报告本机安装的 AKQuant 版本，并带上文档地址 `websiteUrl`。

### Changed
- README、MCP 文档（中英文）与 `llms.txt` 注明 AKQuant 已上架 MCP 官方注册表（`io.github.akfamily/akquant`，自 0.3.78 起）。

## [0.3.78] - 2026-11-06

> **规则版本不变（2.1.3）**：本版没有改变回测数值的引擎行为。引擎策略派发改经 `StrategyHandler` trait 是内部重构，golden 基线不变；Analyzer 插件的异常隔离只影响插件收到的回调与 `result.analyzer_outputs`。

### Added
- **MCP 服务补齐发布与接入配置，准备登记 MCP 官方注册表（`io.github.akfamily/akquant`）**：对照 AKTools 补齐了缺口。新增 `server.json`，README 加入注册表用来确认 PyPI 包归属的 `mcp-name` 标记；发版流程新增 `publish-mcp-registry` 任务，在 PyPI 发布之后通过 GitHub OIDC 登记，`mcp-publisher` 经 cosign 校验签名，失败时自动重试，且不影响 PyPI 与 GitHub Release。注册表客户端按包名启动服务，因此新增 `akquant` 命令（`akquant mcp` 与 `akquant-mcp` 相同），`server.json` 登记为 `uvx --with akquant[mcp]==X.Y.Z akquant mcp --root=<项目目录>`——`mcp` 仍是可选依赖，普通安装不受影响。`scripts/check_release.py` 增加校验：`server.json` 中服务版本、包版本、`--with` 固定的版本三处都要与 tag 一致，README 的 `mcp-name` 标记要与 `server.json` 的名称一致。`akquant[mcp]` 加入 `akshare`，用 `uvx` 零安装启动时 `prepare_data` 也能用 AKShare 取数。MCP 文档（中英文）按客户端分页签重写（WorkBuddy、Codex、Cursor、Claude Code、Claude Desktop），默认用 `uvx --from "akquant[mcp]" akquant-mcp --root ...` 零安装接入，补充国内镜像、Windows 路径、找不到 `uvx`、第一次启动超时、与 AKTools 联用等说明；文档站新增 `llms.txt`；PyPI 关键词补充 MCP。首页（核心特性与快速入口）、安装指南（新增可选功能表，含 `akquant[mcp]`）、《LLM 辅助编程指南》（开头提示能接入 MCP 时优先用 MCP 服务）、教材第 1 章的 IDE 一节与站点描述（中英文）都补上了 MCP 的入口。MCP 文档新增 DeepSeek Harness 分页签：它不读 `mcp.json`，要在 `~/.dsh/profiles/web/cordis.patch.yml` 追加一条 `@deepseek-ai/dsh-mcp-client` 插件配置，文档给出单独接入与和 AKTools 一起接入两种 YAML，并说明追加不覆盖、`serverName` 唯一、不经过 shell 启动时 `uvx` 写完整路径；WorkBuddy 补充 Windows 上的配置文件路径与项目级配置；README 与 `llms.txt` 同步。MCP 文档新增“一句话安装”一节放在手动配置之前：对 WorkBuddy、DeepSeek Harness、Codex、Claude Code 等能自己改配置的助手说“安装 AKShare 和 AKQuant 的官方 MCP”即可装好；README、首页快速入口、教材第 1 章同步；`llms.txt` 写明助手收到这句话时该怎么配置（AKShare 的官方 MCP 即 AKTools，两个都装）。已用本地 wheel 实测注册表与文档两种启动写法，经真实 stdio 客户端完成列工具、准备数据（合成数据与 AKShare）、检查策略、回测。

### Fixed
- **一个 Analyzer 插件抛异常，排在它后面的插件会漏掉回调**：`AnalyzerManager` 在一个循环里依次调用各插件，外层再整体 `try`，所以前一个插件的 `on_bar` / `on_trade` 抛异常时，后面的插件这一次都收不到，而且不打任何日志——排在前面的插件每根 bar 都出错时，后面的插件整场回测都收不到 `on_bar`；`on_finish` 出错时连其他插件的输出也一起丢失，`result.analyzer_outputs` 变成空字典。现在每个插件单独隔离：出错只跳过它自己的这次回调，每个插件的每个回调只记第一次错误（带 traceback），之后只计数并在结束时汇总一条；`on_finish` 出错的插件不进输出，其他插件的输出保留。调用插件处原有的四层外层兜底（`on_bar` / `on_trade` 两处静默 `except: pass`，`on_start` / `on_finish` 两处只记一行日志）一并删除：插件异常已在管理器内处理，框架自身拼装回调参数时出错不再被悄悄吞掉，而是直接报错。不涉及引擎撮合，回测数值不变。

### Changed
- **《数据源适配器》《Analyzer 插件》两页按实际实现重写（中英文）**：原先标题是“规范草案”，还写着并不存在的功能（`run_backtest(feed_adapter=)` 参数、`~/.akquant/feed_cache/` 缓存、entry points 自动发现插件、可配置的插件异常隔离），英文页只是指向中文页的占位。现在改为使用说明：协议、返回数据格式、内置适配器、自定义写法、各回调的时机与上下文键，以及实测得出的限制——适配器的时间截取由适配器自己负责（引擎不再过滤）、内置适配器不识别中文列名；插件的 `on_bar` / `on_trade` 抛异常会被静默吞掉，并让排在后面的插件也收不到这次回调。导航标签去掉“规范”二字，文件名不变。
- **引擎改为经 `StrategyHandler` trait 派发策略回调（内部重构，行为不变）**：此前引擎在 bar、tick、定时器、窗口 bar 和两个收尾回调处各自按方法名调用 Python 策略；现在统一经 `src/engine/strategy_handler.rs` 的 `StrategyHandler` 派发，Python 策略只是它的一种实现（`PyStrategy`）。流水线各阶段的策略参数由 `&Bound<PyAny>` 改为 `StrategyHandle`；`Engine.run` 的主体抽成 `Engine::run_with_strategy`，Rust 侧可以直接传入原生策略运行（新增一条纯 Rust 策略跑完整会话的单测）。`StrategyContext` 新增纯 Rust 下单入口 `submit_order`，`buy` / `sell` 也改走它。这是引擎核心与 Python 解耦的第一步；trait 目前仍带 `Python` 令牌，上下文仍是 Python 类。
- 删除已全部落地的 7 份历史 RFC（`docs/zh/meta/` 下的 hooks、timer-api、logging、warm-start、viz-namespace、indicator-tradingview 与 issue-329 修复方案），引用改为指向提交 `512f74ed` 中的原文。
- 外部信号接入 RFC 已全部落地，删除；其中的设计原则与被否决方案并入《外部信号平台接入》文档新增的“设计取舍”一节（中英文）。列式 RFC 重整为《列式数据层与引擎核心演进》：补进度一览，删去已完成阶段的施工细节和已放弃的 `BarRef` 设计（只留放弃理由），新增核心与 Python 解耦路线（§6），遗留项与待决集中到 §13。

## [0.3.77] - 2026-11-05

> **规则版本 2.1.3**：显式 `strict_strategy_params=False` 且策略 `__init__` 不接收传入参数时，此前实例化失败后会静默回退成默认参数，现在传入的参数会生效，这类回测结果会变；`run_walk_forward` 遇到训练窗口内全部组合失败的窗口，此前拿 -999 的失败参数去跑样本外，现在跳过该窗口，涉及此类窗口的滚动优化结果会变；另外，部分组合失败时，失败行此前在按取不到的指标升序排序（如 `sort_by="max_drawdown_pct", ascending=True`）时会排到最前，`run_walk_forward` 因而可能拿失败参数跑样本外，现在失败行始终排在所有成功行之后，`run_walk_forward` 只取成功行。

### Added
- **策略绘图对象 `self.draw` 与运行时统计 `self.stats`**：策略和 `aq.Indicator` 脚本可以往 K 线上画 6 种带 id 的对象——`line` / `box` / `label` / `polyline` / `fib`（斐波那契回撤，档位固定）/ `table`（固定在图表角落的表格，9 个位置，`symbol="*"` 为全局表），另有 `delete` / `clear`。同 id 再画整体覆盖，内容不变不发事件，不同 kind 不能共用 id；每个 `(owner, symbol, kind)` 最多 500 个存活对象（类属性 `Strategy.max_drawings_per_kind`），超出淘汰最早创建的；表格上限 50 行 × 10 列，polyline 1000 点，单段文字 500 字符。`self.stats` 返回冻结快照 `StrategyStats`（收益、回撤、胜率、盈亏比等，含 `current_drawdown_pct` 与 `equity`），`as_rows()` 可直接喂给 `draw.table`；数值与 `result.metrics` 同源同算法，`on_stop` 中同名字段完全相等，统计是账户级的。`result.drawings` / `result.drawings_df()` 取回测结束时存活的对象，`export_indicators()` 带 `drawings`（parquet 导出另写 `drawings.json`），`result.viz.review(include_drawings=True)`（默认开）在复盘页渲染线、框、标注、折线、斐波那契和表格浮层（只叠在主图 pane，工具栏有“隐藏绘图”按钮）。流协议升到 1.7：新增 `type="drawing"` 消息，经新增的 `akquant.is_drawing_stream_event` / `akquant.to_drawing_message` 转换，`is_indicator_stream_event` / `to_indicator_message` 保持不变、不会收到 drawing 消息。引用更早 bar 的时间戳的绘图点不做“映射到 bar 结束”处理；`merge_results` 按 `(owner_strategy_id, symbol, drawing_id)` 去重，同一对象保留最后一段的状态。新增示例 `examples/78_chart_drawings.py`，指南见“可视化与报告”的“策略绘图与统计表”一节。规则版本不变；`result.metrics` 的数值不变（只是计算回撤的代码改为与运行时统计共用）。
- **接真实柜台的实盘（`broker_live`）下 `self.stats` 由柜台成交驱动**：新增会话级统计器（`akquant.gateway.broker_stats.BrokerTradeStats`，Rust 侧 `LiveTradeStats`，与回测共用统计算法），柜台成交按 `trade_id` 去重后计入，只统计本会话策略下的单，会话启动时用柜台持仓（数量、方向、均价）初始化，平仓超出持仓的部分截掉不当反向开仓，每根 bar 在 `on_bar` 前用柜台权益记一个权益点。限制：手续费恒为 0，统计范围是本次会话，会话启动前的持仓会被计入，柜台持仓没有均价时这部分持仓无法初始化，平掉它们的成交不计入（akquant-middleware 需用映射了 `cost_price` 的版本，fe32c4d 起），按净持仓记账（锁仓记为平仓）。

### Fixed
- **行情不带时区时，`result.viz.review()` 的交易标记和指标线比 K 线早 8 小时**：成交时间与指标点时间被换成 UTC 墙钟再去掉时区，而无时区的行情索引表示的是策略时区（`timezone=`，默认 Asia/Shanghai）的本地时间。15:00 打点的日线上买卖点落到前一根 K 线，日内分钟线的指标线整条偏到 K 线范围外；0 点日线恰好不受影响。现在三处（交易标记、指标线、绘图对象）统一先换到策略时区再去掉时区；行情带时区时行为不变。
- **网格搜索全部组合失败时返回一张全是 `-999` 的结果表，看起来像正常返回**：`run_grid_search` 在每个组合都失败时只打日志，照常返回每行带 `error`、`sharpe_ratio=-999` 的结果。现在新增关键字参数 `raise_on_all_failed`（默认 `True`），在所有组合跑完、`result_filter` 之前判断：合并后的结果（含 `db_path` 续跑读出的历史结果）一条成功的都没有时抛 `RuntimeError`，信息含总组数、出现次数最多的前 3 种错误（各截 200 字）和“这通常是策略或数据本身的问题”的提示；传 `raise_on_all_failed=False` 可恢复返回结果表。已写入 `db_path` 的结果保留；部分失败仍只打 warning；`run_walk_forward` 内部固定传 `False`（不让某个窗口的失败中断整个滚动优化），同时修了它的一处旧缺陷：窗口只有在结果表为空时才被跳过，训练窗口内全部组合失败时会取第一行 -999 的失败参数去跑样本外；现在这种窗口会打 warning（含窗口序号和最常见的错误）并跳过，该窗口不产生样本外曲线，涉及此类窗口的结果会变（并入规则版本 2.1.3）。同时 `run_grid_search` 现在无论 `sort_by`/`ascending` 如何，带 `error` 的结果始终排在所有成功结果之后（此前失败行取不到排序指标按 -inf 计，升序时会排到最前），`run_walk_forward` 取第一条成功行作为最佳参数。
- **策略自定义 `def __init__(self)` 时，`strategy_params` 与 `run_grid_search` 全部报 `unexpected keyword argument`**：参数在 `Strategy.__new__` 里校验并注入 `self.params`，但引擎用 `strategy(**params)` 实例化，按 Python 语义同一组 kwargs 还会再传给 `__init__`，于是官方示例里常见的 `def __init__(self)` 一传参就失败，网格搜索每一组都失败。现在引擎经新增的 `akquant.strategy.instantiate_strategy` 实例化：参数注入与校验不变，调用 `__init__` 时只传它能接收的参数（签名含 `**kwargs` 则全部传入，否则只传签名里显式出现的参数名，签名取不到时原样全传），仅当 `__new__` 返回本类实例时才调 `__init__`。`__init__(self, fast=3, **kwargs)` 之类迁移了一半的写法行为不变；用户直接 `MyStrategy(n=5)` 构造仍按 Python 语义报错；带必填的非参数位置参数的 `__init__` 仍然报 `missing`。MCP 同步：`check_strategy` 删除 `custom-init` 诊断，`run_backtest` 的实例化报错提示改为指向“`__init__` 有必填参数”，`strategy-skeleton` 指南改为允许重写 `__init__`。
- **策略跨文件继承时（`from base import MyBase` 加 `class S(MyBase)`），不传 `strategy_attr` 报 `multiple Strategy subclasses found`**：`python_plain` 加载器把模块命名空间里所有 `Strategy` 子类都当候选，导入进来的基类也算一个。现在候选分两层：先取本文件自己定义的类（`__module__` 等于加载器登记的模块名），正好一个就选它，多于一个仍报 multiple；本文件一个都没定义（只 re-export）时才退回原来的全量候选，因此“只 re-export 一个策略”的文件照常可用，“没有策略”与“导入了多个”的报错文字不变。传了 `strategy_attr` 的行为不变。MCP `check_strategy` 的 `unresolved-base` 提示与 `run_backtest` 报错的修复提示同步改了措辞。
- **MCP `check_strategy` 把 Enum、异常等辅助类当成“可能的策略”**：基类无法静态解析的类一律按候选处理，结果只有 `class Side(enum.Enum)` 的文件得到 `ok=True` 加一条 `unresolved-base`，而不是 `no-strategy`；函数式 `on_bar` 加一个 Enum 的文件丢掉“一期只支持类式策略”的提示；多策略（ambiguous）时诊断循环也会扫这些类。现在基类属于 `Enum`/`IntEnum`/`StrEnum`/`Flag`/`IntFlag`、`Exception`/`BaseException` 及名字以 `Error`/`Exception` 结尾的基类、`NamedTuple`/`TypedDict`/`Protocol`/`Generic`（含下标写法与 `typing.X`、`enum.X` 前缀写法）、`ABC`、`BaseModel` 的类既不算候选也不算“无法解析”，其余基类都可解析时直接忽略。另外，只有一个可解析的策略、同时存在跨文件候选类时，现在会给一条 `unresolved-base` 警告（`ok` 仍为 `True`），说明候选类若也是策略，运行期会与已确认的策略一起算作两个本文件定义的类而报 multiple，可传 `strategy_attr`。顺带：`run_backtest` 子进程崩溃时 `error.message` 里带的日志末行也按 500 字截断，与 `log_tail` 一致。

## [0.3.76] - 2026-10-30

> **规则版本 2.1.2**：热启动恢复时，`config` 里没设滑点的配置现在沿用快照里的滑点（此前被覆盖成无滑点），涉及热启动且第一阶段有滑点的回测结果会变；另外，裸数字滑点与 `self.I(...)` 重名声明从静默接受改为直接报错。

### Changed
- **破坏性：滑点不再接受裸数字**：`run_backtest(slippage=...)`、`StrategyConfig.slippage`、`InstrumentConfig.slippage`、`strategy_slippage` 映射的值、订单级 `buy/sell/short/cover(..., slippage=...)`、`run_from_checkpoint` 热启动路径，收到 `int`/`float`（含 `0`、`0.0` 和 `bool`）一律抛 `TypeError`。裸数字弃用已久，却只发 `DeprecationWarning`，而策略模块不是 `__main__`，按 Python 默认的告警过滤规则用户根本看不到，所以直接移除。报错信息里带着传入的值和迁移写法：百分比改写成 `{'type': 'percent', 'value': 0.0002}`，固定价差改写成 `{'type': 'fixed', 'value': 0.2}`；要关掉滑点（包括覆盖 `broker_profile` 模板里的滑点）传 `{'type': 'zero'}`；不传或传 `None` 表示不覆盖，设了 `broker_profile` 时模板滑点照常生效，否则不加滑点。`StrategyConfig.slippage` 默认值由 `0.0` 改为 `None`，`SlippageInput` 与各处类型注解去掉 `float`/`int`；同时删除只在裸数字路径上触发的“全局滑点 >= 0.05”提示。
- **热启动：`config` 没设滑点时沿用快照里的滑点**：`StrategyConfig.slippage` 默认值由 `0.0` 改为 `None` 之后，`run_from_checkpoint(config=BacktestConfig(strategy_config=StrategyConfig(...)))` 里没写滑点的配置不再把快照滑点覆盖成“无滑点”，而是按文档约定的优先级“显式入参 > `config.strategy_config` > 快照配置”落到快照上（例如第一阶段 1% 滑点、第二阶段 `config` 没写滑点，成交价由 100.0 变为 101.0）。要在热启动时关掉滑点，在 `config` 或 `slippage=` 里显式传 `{'type': 'zero'}`。

### Added
- **MCP 服务 `akquant-mcp`（可选依赖 `pip install "akquant[mcp]"`）**：给 Claude Code、Cursor 等 AI 编程助手用的本地 stdio 服务，提供 7 个工具——`search_api`/`get_api`（运行时内省，与已装版本一致）、`get_guide`（写策略要点）、`check_strategy`（静态检查，不执行代码）、`prepare_data`（本地文件、AKShare A 股日线、合成数据）、`run_backtest`（子进程回测，返回核心指标与带策略文件行号、阶段和修复提示的结构化报错）、`get_run_details`（分页读取成交、委托、权益、日志）。一期只支持类式策略；不做沙箱。见 `docs/zh/guide/mcp.md`。

### Fixed
- **同一进程里改了策略文件再 `run_backtest(strategy_source=path)`，静默跑的还是旧代码**：`python_plain` 加载器按路径编码出稳定的模块名并登记进 `sys.modules`，第二次加载见到同名模块就直接复用（Jupyter、长期运行的服务里最容易踩到）。现在加载时对源文件字节计算 sha256 摘要，存在模块的 `__akquant_source_digest__` 上：内容不变照旧复用同一个模块和类，内容变了就用同一个模块名重新执行并替换 `sys.modules` 里的条目（缓存模块没有摘要属性也视为需要重新加载）。重新加载时如果源文件执行失败（如语法错误），旧模块会放回 `sys.modules`，此前 pickle 出去的对象仍能按名找到，并重新抛出原异常。用内容哈希而不是 mtime，因为 Windows 上 mtime 精度有限、部分编辑器还会保留原 mtime；同时这类策略模块改为始终从源文件编译、不读写 `.pyc`，父进程的加载器和 spawn 出来的网格搜索 worker 里的 finder 都是如此（`.pyc` 只按秒级 mtime 和大小判过期，同一秒内改出等长内容或编辑器保留 mtime 都会命中旧字节码）；摘要与编译用的是同一次读到的字节，加载过程加了进程内锁，多线程并发加载不会看到只执行了一半的模块。模块命名规则不变，多进程网格搜索的 pickle 链路不受影响。注意：重新加载之后，旧模块里的类和实例不能再被 pickle（`PicklingError: not the same object`），因为按名字解析到的是当前最新的类。
- **`self.I(...)` 重名声明不再静默覆盖，直接抛 `ValueError`**：同一策略里 `self.I(aq.EMA(3), name="x")` 与 `self.I(aq.EMA(30), name="x")` 此前不报错也不告警，第二次声明覆盖第一次，两个绑定每根 bar 读到的都是后声明的指标值。原因是指标按名字存进同一个字典、`IndicatorBinding` 也只按名字取值。现在“同一轮声明”（首跑的 `__init__` 与 `on_start`，或 warm start 恢复时重跑的那一遍 `on_start`）里解析后的名字第二次出现即报错，信息写明重复的名字、两次声明各自的指标类型与修改建议；显式名字与自动编号名（`ema`、`ema_2`）撞车、`PrecomputedIndicator` 重名同样报错。warm start 恢复时 `on_start` 重跑的同名声明不受影响（已声明名字的登记在恢复开始时与自动命名计数一并重置）。声明要放在 `on_start`（或 `__init__`）里，不要写在 `on_bar` 等回调中：在回调里声明会从第二根 bar 起因重名而报错。
- **`fetch_akshare_symbol` 把网络断开、AKShare 接口变动等请求失败都报成 `ValueError: No data found`，用户会误以为是代码或日期写错了**：带市场前缀和去掉前缀的两次调用都用 `except Exception` 吞掉异常并置空数据。现在两次调用都没拿到数据且至少一次抛了异常时抛 `RuntimeError`（`AKShare 请求失败 (sh600000): ConnectionError: ...`，并用 `from` 链接第一个抛出的异常）；所有调用都正常返回、只是数据为空时仍抛 `ValueError("No data found ...")`；任意一次拿到数据照常返回。MCP 的 `prepare_data` 同步把 `RuntimeError` 转成 `ServiceError("AKShare 请求失败: ...")`。

## [0.3.75] - 2026-10-29

> **规则版本 2.1.1**：「部分成交后成交时验资不过」与「成交时自动缩量」只影响订单记录与回调，成交、持仓、资金不变；`buy()` 不传 `quantity`（交给 sizer 定量）且资金不足、或 sizer 算出非整手数量的回测结果会变化（原来拒单，现在缩量或取整后成交），显式给数量的回测不变。使用 `cn_stock_*` 三个 `broker_profile` 模板的回测结果会变化（印花税减半、开 T+1）。

### Fixed
- **订单跨多根 bar 部分成交后，某一根成交时验资被拒（资金或可用持仓不足），`orders_df` 与 `on_order` 里的 `filled_quantity` 被清零、状态为 `rejected`**（0.3.74 Known Issues 第一条）：被拒的只是剩余部分，现在状态记为 `cancelled`，`filled_quantity`、`avg_price` 与佣金保留已成交部分，原因仍写在 `reject_reason`（带 `at execution` 标记，`top_reject_reasons` 照常统计）；一股未成交就被拒的订单仍是 `rejected`。
- **成交时自动缩量（`allow_quantity_auto_resize`）后订单的成交量与成交记录不一致**：原来成交记录按缩量后的数量，订单的 `filled_quantity` 与均价却按缩量前；现在订单数量改写为实际成交总量（与提交时缩量改写数量一致）、状态为 `filled`。缩到 0 股时原来回报被丢弃，订单从执行端消失而订单记录永远停在挂单状态，现在与不允许缩量时一样按上一条处理。
- **`buy()` 不传 `quantity`、交给 sizer 定量时资金不足不会自动缩量，直接拒单**：文档承诺的自动缩量自引入开平语义（自动开平拆腿）起失效——拆腿后各腿按显式数量下单，缩量标志被重算为否，提交时与成交时都不缩量。现在缩量标志传给开仓腿（平仓腿数量由持仓决定，不缩）；显式给 `quantity` 的买单仍不缩量。
- **sizer 算出的数量不按手数取整，A 股、港股等登记了 `lot_size` 的标的整单被拒**：`PercentSizer`、`AllInSizer` 只按资金折算股数（如 2790 股），撮合层要求买单是 `lot_size` 的整数倍。现在 `buy()`、`short()` 不传 `quantity` 时，以及 `broker_live` 下买入不传 `quantity` 时，sizer 的结果按 `lot_size` 向下取整（口径与 `order_target_*` 相同，自定义 sizer 一并生效），不足一手不下单；`lot_size` 为 1 时不取整，加密货币等小数数量不受影响；显式给的 `quantity` 不取整。
- **A 股 `broker_profile` 模板的印花税仍是旧税率 0.1%**：`cn_stock_miniqmt`、`cn_stock_t1_low_fee`、`cn_stock_sim_high_slippage` 改为 2023-08-28 起的现行税率 0.0005（0.05%，与教材第 6 章一致）；回测此前的行情请显式传 `stamp_tax_rate=0.001`。
- **A 股 `broker_profile` 模板没有开 T+1**（`cn_stock_t1_low_fee` 名字带 t1 也没开），当日买入可当日卖出：三个模板现在都开 T+1；`run_backtest(t_plus_one=...)` 默认值改为 `None`，不传时取模板设置、没有模板时仍为 `False`，显式传 `t_plus_one=False` 可关闭。热启动 `run_from_checkpoint` 的优先级为：显式入参 > 存档配置 > 模板 > 按快照推断。

### Changed
- **`result.metrics` 可取到 `metrics_df` 里的全部字段**：`metrics` 原来只有收益与风险类指标，`result.metrics.total_commission`、`closed_trade_count` 等交易类字段会抛 `AttributeError`（它们在 `result.trade_metrics` 上）；现在取不到时依次回退到 `trade_metrics` 与 `metrics_df`，字段名不存在时报错信息指向 `metrics_df.index`。
- **回测报告统一红涨绿跌**：指标卡片原来正值绿、负值红，与月度热力图、年度收益柱、权益曲线的红涨绿跌相反；交易盈亏散点图用的是红蓝色阶（负值红、正值蓝）。现在都取主题的 `up_color`（红）/`down_color`（绿），散点图 0 居中为灰；最大回撤等亏损类卡片显示为绿色。

### Docs
- README 与《快速开始》（中英文）的示例改为传 `broker_profile="cn_stock_t1_low_fee"` 与交易日历，并醒目提示 `run_backtest` 默认不计交易成本、不开 T+1；示例输出按当前版本重跑（原输出来自旧版本，与示例代码对不上）。README 的指标数量更正为 104 个。

## [0.3.74] - 2026-10-29

> **规则版本 2.1.0**：显式开启成交量限制（含 `broker_profile` 模板）的回测结果会变化，不传 `volume_limit_pct` 且不用 `broker_profile` 的回测不变；**指标数值口径统一对齐 TA-Lib 0.8.2**，用到下列指标的回测、`Strategy.I()`、`aq.Indicator` 与实盘指标都会变化，不用指标的回测不变。

### Fixed
- **`volume_limit_pct` 显式传 0.25 不生效**（#409）：原来只有不等于 0.25 时才下发给引擎，而引擎默认不限制，因此文档里的默认值 0.25、显式传入的 0.25、`cn_stock_t1_low_fee` 模板的 0.25 都没有生效；现在任何显式值都生效，热启动同样如此。
- **成交量截断后出现零股或小数手**：截断量按 `lot_size` 向下取整，不足一手时本根不成交、订单继续挂着；订单剩余量不超过 `成交量 × 比例` 时仍一次成交（可能是零股，比如卖出最后剩下的 50 股）；IOC/FOK 订单取整后的截断量为 0 时当根撤销。
- **输入含 NaN 后 rust 后端一直输出 NaN**（#417）：现在任一输入为 NaN/±inf 的那一根不参与计算、输出 NaN，之后照常计算；开头的 NaN 与 TA-Lib 完全一致，因此 `SMA(RSI(close))` 这类串联在默认后端下恢复可用。序列中段的 NaN 与 TA-Lib 不同（TA-Lib 会让之后全部为 NaN），这是有意的。
- **停牌、一字板等平盘窗口的边界值**：STDDEV、BBANDS 在平盘窗口恰为 0（原约 3e-6），CORREL 单边平盘时为 0（原为 NaN 或 inf），CCI、MFI、WILLR 平盘为 0，RSI 平均跌幅为 0 时为 100（原 99.0099），TRANGE 首根为 NaN，MAXINDEX、MININDEX 的并列规则与 TA-Lib 一致。
- python 后端 RSI、CCI、ADX 系、STOCH、MFI、CMO 的计算错误；RSI、CMO、MFI 在空输入或全非有限输入时抛 IndexError。
- **ROC、ROCP、ROCR、ROCR100 前值为 0 时**与 TA-Lib 一致输出 0（rust 原为 NaN，python 原为 inf）。
- BollingerBands、STDDEV、VAR、CORREL、MAXINDEX、MININDEX、MINMAXINDEX 以周期 0 构造后调用 `update` 会 panic，现在返回 None。
- `CLIP` 的上下界含 NaN 或下界大于上界时 Rust panic。

### Changed
- **`volume_limit_pct` 默认改为不限制**：与此前的实际行为一致，文档原写默认 0.25；`StrategyConfig.volume_limit_pct` 默认值改为 0.0，`result.resolved_config` 记录 0.0。0.3.73 及以前的快照无法区分用户显式传的 0.25 与当时的默认值，量限记为 0.25 时热启动一律按不限制恢复；需要量限时在 `run_from_checkpoint` 里重新传 `volume_limit_pct`。热启动时如果传了 `config=BacktestConfig(strategy_config=StrategyConfig(...))`（哪怕只是为了设滑点），其中的 `volume_limit_pct`（默认 0.0）会覆盖快照里记录的量限；需要保留时显式设置。
- **`akquant.talib` 两个后端与 `aq.EMA` 等流式指标类统一以 TA-Lib 0.8.2 为准**（#413、#414）：种子、预热长度、除零时的取值与 TA-Lib 一致，两个后端逐值相同。只差预热期的：EMA、DEMA、TEMA、TRIX、T3、MACD、APO、PPO、KAMA、ATR、NATR、ADX、DX、PLUS_DI、MINUS_DI、ULTOSC（首个输出晚一根，在下标 max(三个周期)）；整个序列都会变的：SAR、AROON、AROONOSC、ADXR、BETA、CMO、OBV、HT_TRENDLINE、MAMA。流式类在预热期 `update` 返回 None（例如 `aq.MACD(12, 26, 9)` 前 33 根），原先返回的是编造值（MACD 首值 0.0）。
- **BBANDS 默认 `timeperiod` 由 5 改为 20，AVGDEV 由 5 改为 14**，与 TA-Lib 一致。VAR 不再使用 `nbdev`（TA-Lib 的 VAR 本就忽略它）。
- **预热推断按 TA-Lib lookback 计算**：`MACD(12, 26, 9)` 推断为 34 根（原 26），`RSI(14)`、`ATR(14)` 为 15（原 14），`ADX(14)` 为 28，`TEMA(14)` 为 40，`SAR` 为 2，`MAMA` 为 33；周期参数无法静态解析时仍按旧规则。
- 与 TA-Lib 有意不同的几处：`NATR(timeperiod=1)` 照常按收盘价归一化（TA-Lib 此时直接返回 TRANGE）；MAXINDEX、MININDEX、MINMAXINDEX 的预热期填 NaN（TA-Lib 填 0）；MA、BBANDS、STOCH 只支持 `matype=0`。完整对照表见《指标组合实战手册》的“数值口径”一节。

### Docs
- 写明提交时验资用参考价估算、跳空日可能拒单及规避办法（#410）。

### Known Issues
- **订单跨多根 bar 部分成交后，若某一根在成交时验资被拒（资金或可用持仓不足），`orders_df` 里该订单的 `filled_quantity` 记为 0、状态为 `rejected`**：此前已成交的部分仍记录在 `executions` 中并已入账，两处口径不一致；开启成交量限制后订单更容易跨多根 bar 成交，因此更容易遇到；后续修复。
- **IOC/FOK 订单在量限截断量大于 0 但小于剩余量时，IOC 的剩余量不会撤销，FOK 会部分成交**：与 IOC/FOK 的语义不符，目前只有截断量取整后为 0 时才当根撤销；后续修复。

## [0.3.73] - 2026-10-28

仅文档与发布流程变更，无代码改动，行为与 0.3.72 完全一致；下游无需为此升级。

### Fixed
- **PyPI 项目页的 logo、报表截图与文档链接失效**：README 用的是仓库内相对路径，PyPI 无法解析；改为绝对地址（图片指向 GitHub 原始文件，文档链接指向文档站）。

### Changed
- 发布流程：构建前校验 tag、`pyproject.toml`、`Cargo.toml`、`Cargo.lock`、`CHANGELOG.md` 版本一致，发布后自动创建 GitHub Release（正文取自本文件）；发布 job 绑定 `pypi` 环境走 Trusted Publishing；预热 main 编译缓存，发布耗时约减半。

## [0.3.72] - 2026-10-25

> **规则版本 2.0.0：交易时段、交易日与 bar 区间重构，含破坏性变更，升级前请对照下方迁移表**。
> 回测结果会因日终结算挪到收盘、按真实时段撮合、利息按自然日计提等变化；akquant-klinedata 须同时升到 0.4.0。

### Changed
- **破坏性：`TradingSession` 重新定义为 7 个值**：`Closed`、`OpeningAuction`、`AuctionHold`、`Continuous`、`Break`、`ClosingAuction`、`PostClose`；删除 `CallAuction`、`PreOpen`，比较这两个值的代码需改写（见迁移表）。
- **破坏性：旧的时段配置全部删除，改用 `sessions=`**：`ChinaFuturesConfig.enforce_sessions/session_profile/sessions`、`ChinaOptionsConfig.sessions` 传入即报中文迁移错误，导入 `ChinaFuturesSessionConfig`/`ChinaOptionsSessionConfig` 报 `ImportError`；`Engine.set_market_sessions`、`Engine.set_force_session_continuous` 已删除。
- **破坏性：删除 `enable_precise_day_boundary_hooks`**：交易日钩子总是由引擎按时段表精确触发；策略属性、类属性或运行时配置里读写该字段都报错，删掉即可。
- **破坏性：低层 `Engine` + `SimpleMarket` 不再隐含全天可交易**：中国时区按资产类型取默认时段表，需要全天可交易时调用 `engine.configure_sessions(sessions={"default": "ALWAYS_OPEN"})`；非中国时区默认仍是 `ALWAYS_OPEN`。
- **破坏性：不带时区的 DataFrame 时间按 `timezone=` 本地化（原固定按上海）**：`catalog.read` 与 `FeedSlice.timezone` 同样生效；非中国时区回测若数据其实是北京时间，先 `tz_localize("Asia/Shanghai")`。
- **破坏性：`BarAggregator` 封闭 bar 一律打区间终点戳并带 `interval_start`，分桶改为右闭 `(S, E]`**：`stamp_bar_at_interval_end=False` 报错（传 `True` 静默接受）；恰在整分的 tick 归以它结尾的那根，tick 输入回测的分钟 bar 可能因此变化。
- **破坏性：`BarGenerator` 改为包装 Rust 窗口聚合器**：`interval="day"` 只支持 `window=1`（多日聚合改用数据适配器的 `.resample()` 预先聚合）；“基础周期未知”告警改由 logger `akquant.data.window` 发出。
- **破坏性：回测与实盘都按真实时段撮合**（原回测默认全天按连续竞价撮合，只有传 `ChinaFuturesConfig` 时才按时段）：任何时段都接单，闭市、午休排队到下一可成交时段，集合竞价按竞价价统一撮合；期货不传 `sessions=` 默认 `CN_FUTURES_DAY`，夜盘 bar 判为闭市；日期落在非交易日的 bar 也判为闭市。恢复旧行为传 `sessions={"default": "ALWAYS_OPEN"}`。
- **日终结算从“次日首根 bar”挪到交易日收盘**：快照时间戳为收盘时刻，顺序为收盘竞价收尾→到期→利息/强平→T+1 解冻→Day 单过期→快照；夜盘归下一交易日，周一 15:00 结算后 21:00 起属周二。
- **只有日期的数据（全部为本地 0 点）改写到该交易日收盘时刻**（会话级收盘，多张时段表取最晚），区间为整个交易日；首日不再触发盘中定时器。只对 DataFrame 与 Bar 列表输入改写；`DataFeed` 输入按原样使用，只有日期的数据请改用 DataFrame/Bar 列表，或把时间戳打在交易日收盘并传 `freq="1d"`。
- **数据在盘中结束时最后一天不结算**，权益曲线止于末根 bar，`on_after_trading` 也不触发（到期合约仍在收尾时补结算）。
- **利息按两次结算之间的自然日天数计提（周五到周一记 3 天）**，`daily_interest` 字段含义改为“本次结算计提”。
- **公司行动在除权日开日时处理**；落在非交易日的行动顺延到下一交易日。
- **风控每日预算、日收益、Sharpe 等按交易日分组**（夜盘归下一交易日），不再按自然日。
- **开盘竞价单的成交时间记在首个连续竞价事件上**：成交价为竞价价（如 09:25 bar 的价格），成交时间为首根连续竞价 bar（A 股分钟线为 09:31）。
- **Day 单在所属交易日收盘过期**：收盘后在非连续竞价时段（收盘竞价结束的 15:00 bar、`on_after_trading`、实盘收盘宽限期）下的单属下一交易日，不在当日过期。
- **带区间的 bar 不撮合同一时刻、先于它处理的同品种单**（同刻 tick 或定时器下的单），留给下一事件，避免用到下单前的区间高低价；恰在整分的定时器单因此晚一根成交。
- **钩子时点改为生命周期事件**：`on_pre_open` 在首个时段前 1ns，`on_before_trading` 在连续竞价开始时，`on_after_trading` 在结算之后（实盘为收盘 + `day_close_delay`）、停止时不补发；回测只在有行情的交易日触发，未重写的钩子不派发。
- **日线数据下 `on_pre_open`/`on_before_trading` 里按 `NextOpen()` 下的单当日开盘成交**（原为次日）；实盘 `on_pre_open` 现在可以触发。
- **`schedule_daily/weekly/monthly` 按交易日历触发**：停牌日不再顺延；回测 `on_start` 里登记的 weekly/monthly 生效；`ALWAYS_OPEN` 且未传日历时回测只取有数据的日子、实盘告警。
- **多周期窗口按交易日与交易块切分**：日线窗口标签为交易日收盘时刻，日内窗口不跨午休，日终结算前先闭合已结束的窗口。
- **多槽位派发按归属**：定时器与 `on_order` 只派给所属槽位；引擎撤掉的 OCO 另一腿收到终态 `on_order`；`on_expiry` 广播给所有槽位；`broker_live` 柜台回报按槽位派发。
- **融资账户的空头敞口计入维持担保比例**：多空混合账户的比例变低，可能比以前更早强平。
- **实盘不再强制连续竞价**：`ctx.session` 与 paper/replay 撮合按真实时段，与回测一致；`broker_live` 不拦截，委托直接发柜台。
- **实盘收盘宽限（含 replay）**：收盘后 `day_close_delay` 内、早于下一交易日首段的行情仍归当日（时段为 `Closed`/`PostClose`），不撮合、不记权益点、不提前开下一交易日；结算仍在收盘 + `day_close_delay`，结算价只取不晚于收盘的原始行情。回测不变。
- **实盘 tick 合成的收盘 bar 并入收盘后 `day_close_delay − 5s` 内的 tick**，在钳制宽限后 +2s 补发（`day_close_delay` 不足 5 秒不钳制）；会话在收盘后结束时期末点钳到收盘、按结算价计价。
- **golden 基线迁移到规则 2.0.0**：旧场景数据改为交易日；新增 A 股分钟线集合竞价（`stock_minute_auction`）与期货夜盘跨周末（`futures_night_weekend`）两个场景；runner 逐笔比对订单并比对 `trading_day_ends`。
- **约 50 个示例与教材示例的数据改到交易日与交易时段**：原 25、33 号与 `pb_mock` 等示例的订单因落在闭市而永不成交，现已恢复；`strategies/07`、`strategies/09` 改为 0.95 仓位（满仓加佣金被拒）。

### Added
- **`sessions=` / `trading_calendar=`**（`run_backtest`、`run_live`、`run_from_checkpoint`）：值为内置模板名（`aq.SessionResolver.templates()`）或自定义时段表 `[(start, end, session[, anchor]), ...]`，键按代码前缀最长匹配；商品期权（`underlying_symbol` 为已登记期货、自身未配置前缀）跟随标的期货的时段表，其余期权用 `CN_OPTION`。
- **策略接口**：`ctx.session` 报真实时段；`self.is_market_open()`、`self.session_of(symbol)`、`self.trading_day`；`ctx.is_trading_day()`、`ctx.next_trading_day()`、`ctx.recent_finalized_orders`；`Bar.interval_start`；`Engine.trading_day_at()`、`current_trading_day()`、`last_settled_trading_day()`；`BacktestResult.trading_day_ends`；`aq.SessionResolver`、`aq.WindowAggregator`；`Instrument.underlying_symbol` 只读属性。
- **`run_backtest(freq=)` 可声明 bar 周期（含 `"1d"`）**：区间为 `(ts − 周期, ts]`；固定在非 0 点的日线未传 `freq` 时告警一次。
- **`run_live(day_close_delay=60, timezone=)`**：实盘按交易日历登记日终结算，当日无行情也结算；`day_close_delay` 取 0～86400 秒。
- **replay 生命周期**：锚定首个事件、数据到收盘时结算后收尾；`gateway_options["trading_day_hints"]`、`DataFeed.add_trading_day_hint()` 上报行情源交易日；CTP 上报 `TradingDay`。
- **`BarAggregator.flush_due(now_ns, grace_ns=2s)`、`late_tick_count()`、`set_session_clamp(resolver, grace_ns)` / `clear_session_clamp()`**：区间结束加宽限后仍无新 tick 时补发 bar、统计迟到 tick；开启或关闭收盘宽限钳制（默认关闭）。
- **行情网关可选钩子 `configure_session_clamp(resolver, grace_ns)`**：自己用 `BarAggregator` 合成 bar 的第三方网关实现它即可让收盘后宽限内的 tick 计入当日收盘 bar，不实现则不钳制。
- **未传 `trading_calendar` 时每次运行告警一次**：中国市场表与自定义表按工作日推算交易日，节假日会被当作交易日；全是 `ALWAYS_OPEN` 时不告警。
- **`akquant.live` 公开导出 `StreamingIndicatorSink`**；`akquant.pyi` 补齐 `StrategyContext.recent_rejected_orders`。

### Fixed
- **下单中的策略可以存档**：续跑重新登记在途单，并恢复 `timezone`、`risk_config`、`t_plus_one`、`sessions`、`trading_calendar`，结果带 `resolved_config`；续跑首根 bar 不再多结算一次。
- **日终过期的单回调 `on_order(Expired)` 并发出 order 流事件**。
- **纯 tick 回测里跨时间片的 `NextOpen()` 单被误判为停牌拒单**。
- **多品种 tick 驱动（回测与 paper 实盘）市价单不再因同刻无该品种 tick 被以 Missing market data 拒单**：“本时间片没有该品种可成交行情就拒单”的停牌判据只对含 bar 的时间片生效；收到过 tick 的品种在本时间片没有它的任何 bar 时不据此拒单，订单留待其下一笔行情撮合（0.3.71 起即有此问题）。本时间片有它的零量 bar（停牌占位）时仍按停牌拒单，日线/分钟 bar 的停牌拒单不变。
- **实盘会话在收盘宽限期内结束、且策略重写了 `on_after_trading` 时，期末权益点按宽限价计价**：期末时刻落在收盘前最后一根 bar，原先只有期末时刻不早于收盘才按结算价计价。现在实盘当日已结算或时钟已过收盘时，期末点一律按结算价计价，D 的日末值与收盘快照一致。
- **期货时段模板 `21:00–23:59 + 00:00–01:00` 拼接留下的 23:59 缺口与 15:00 端点误判**。
- **akquant-klinedata 起点戳导致多周期窗口错位一根**（配合 klinedata 0.4.0 终点戳）。
- **示例 06 止损价未按最小变动价位对齐**；示例 36 跟踪止损触发价、45 默认标的与合成数据不一致。

### Known Issues
- **期货不传 `sessions=` 时按 `CN_FUTURES_DAY`（回测与实盘 paper 都是），夜盘行情判为闭市、订单排到日盘才撮合**：有夜盘的品种必须传 `sessions=`（回测会对闭市时段行情告警一次）。
- **长期运行的实盘必须传 `trading_calendar=`**：缺省工作日历会把节假日当交易日开日、结算，行情源修正只对尚未开日的日子有效；live_server 0.12.0 起 klinedata 会话自动下发沪深日历。
- **期货交易日历不在本版范围**：qmf_market 只提供沪深日历，期货会话仍需自行传入。
- **实盘收盘宽限期内下的 Day 单挂到下一交易日**（即使此时 `ctx.trading_day` 仍为当日）；`day_close_delay` 建议不小于 5 秒，否则不钳制、收盘 bar 可能晚于结算。
- **宽限期内存档不保存收盘价**，续跑后按当时最新价结算；收盘前没有 tick、只有宽限 tick 时结算价为宽限价。
- **双流下同品种的宽限 tick 先于收盘 bar 推出**，收盘 bar 时间戳为收盘，回调与权益曲线的时间戳会倒退一次。
- **多张时段表时宽限按会话级收盘判**：早收盘品种（如 15:00 收盘的股票与 15:15 收盘的国债期货同会话）在其自身收盘后、会话收盘前的行情不属宽限，照常计入当日与结算价，并报一次“闭市时段”告警。
- **结算后才到的钳制收盘 bar 仍派发 `on_bar` 并进窗口**；`__akq_close_price` 标记只在结构校验通过时采用，否则忽略并告警一次。
- **tick 驱动品种真实停牌时订单不会被拒**：收到过 tick 的品种在本时间片没有它的 bar 时，不因“本片无行情”拒单（同刻没有它的 tick 不代表停牌），真实停牌也一样，没有运行期告警。默认的 GTC 单会一直挂着，直到该品种复牌后的下一笔行情撮合；Day 单仍在所属交易日收盘过期。存档续跑后，该品种在续跑后的第一个 tick 到来前仍按 bar 的停牌判据处理。
- **`run_live` 遇会话级错误只记 CRITICAL、不抛异常**，调用方需检查日志或返回状态。
- **replay**：末日是 hint 补入的交易日时不收尾；晚于全部行情的 hint 不生效；同刻 bar 先于 tick；锚点晚于墙钟时退回墙钟排程；中间无数据的交易日按实盘语义开日、结算并触发钩子。
- **live_server 的 replay 会话不取交易日历**：默认演示回放会在 09:14:59 触发 `on_pre_open`；回放数据落在元旦等节假日时按缺省工作日历照常开日并触发盘前。
- **行情源交易日**：`on_pre_open` 发出后才到的 hint 会多发一次 `on_pre_open`；双流下跨品种时间戳可能倒退；klinedata 补发宽限固定 2 秒；CTP tick 用本地接收时间。
- **竞价状态与 `order_creation_sessions` 不入存档**；结算后到下一事件之间存档会丢失过期回调。
- **`NightNeedsPreviousDay` 报错里的“前一交易日”实为前一自然日**；首日有夜盘时日历要往前多给一天。
- **自定义时段表的 `"prev"` 锚定前一交易日，写不出 CME 式时段**；`SHFE.au2406` 类代码须整体大写，否则下单失败。
- **独立 `BarGenerator`/replay 默认按 A 股交易块切分**：商品期权按 `CN_OPTION` 取表，非中国市场须传 `timezone`/`sessions`/`asset_type`；续跑不传 `instruments_config` 时期货被当作股票。
- **HTML 报告“当日利息 (Daily Interest)”列名仍为旧称**，字段含义已是本次结算计提。
- **非中国时区下只在 `on_start` 里订阅自定义时段表标的时，漏发缺省日历告警**。
- **竞价价来源③未实现**：无竞价行情时（如定时器在 09:15～09:30 下单）不做统一撮合，按普通排队在下一连续竞价事件成交。

### 迁移对照表

| 旧写法 | 新写法 |
|---|---|
| `TradingSession.CallAuction` | `OpeningAuction`（A 股 09:15～09:25）/ `ClosingAuction`（14:57～15:00） |
| `TradingSession.PreOpen` | `AuctionHold`（A 股 09:25～09:30，接单不撮合）；开盘前的时刻仍为 `Closed` |
| `ChinaFuturesConfig(session_profile="CN_FUTURES_NIGHT_23")` | `run_backtest(sessions={"<品种前缀>": "CN_FUTURES_NIGHT_23"})`（如 `"rb"`，每个夜盘品种一项） |
| `ChinaFuturesConfig(sessions=[ChinaFuturesSessionConfig(...)])` / `ChinaOptionsConfig(sessions=...)` | `sessions={"<前缀>": [("21:00", "23:00", "continuous"), ...]}`：时刻为 HH:MM，时段名 `call_auction` 改写 `opening_auction`/`closing_auction`，`pre_open` 改写 `auction_hold` |
| `ChinaFuturesConfig(enforce_sessions=False)` / `engine.set_force_session_continuous(True)` | `sessions={"default": "ALWAYS_OPEN"}` |
| `engine.set_market_sessions([("09:30:00", "11:30:00", TradingSession.Continuous), ...])` | `engine.configure_sessions(sessions={"default": [("09:30", "11:30", "continuous"), ...]})`：时刻写 HH:MM（不带秒），时段写字符串名 |
| 低层 `Engine` + `SimpleMarket` 默认全天可交易 | `engine.configure_sessions(sessions={"default": "ALWAYS_OPEN"})` |
| `enable_precise_day_boundary_hooks = ...`（True/False） | 删除（钩子总是精确触发） |
| 非中国 `timezone=` 下 naive 时间按上海解释 | naive 时间按 `timezone=` 解释；北京时间数据先 `tz_localize("Asia/Shanghai")` |
| `BarAggregator(..., stamp_bar_at_interval_end=False)` | 去掉该参数；bar 起点读 `bar.interval_start` |
| `BarGenerator(interval="day", window=N)`（N>1） | 用数据适配器的 `.resample("2D")` 预先聚合（`akquant.feed_adapter`，离线预聚合，非流式） |
| 日终快照在次日首根 bar、`on_after_trading` 在次日首 bar 前 | 快照在当日收盘；`on_after_trading` 在结算后（实盘收盘 + `day_close_delay`），其中下的单属下一交易日 |
| 回测默认全天按连续竞价撮合（闭市/午休/集合竞价期间也成交） | 排队到下一可成交时段，集合竞价期内按竞价价统一撮合；要恢复旧行为传 `sessions={"default": "ALWAYS_OPEN"}` |
| `on_pre_open` 实盘不触发、`on_after_trading` 次日首 bar 前 | `on_pre_open` 首个时段前 1ns（实盘可触发）；`on_before_trading` 连续竞价开始 |
| 实盘一律按连续竞价撮合 | 按真实时段；收盘后 `day_close_delay` 内的行情仍归当日 |
| 期货回测/实盘 paper 不传 `sessions`（夜盘照常撮合） | 夜盘品种传 `sessions={"rb": "CN_FUTURES_NIGHT_23"}` |
| 实盘不传 `trading_calendar` | `run_live(trading_calendar=ak.tool_trade_date_hist_sina()["trade_date"])`（`import akshare as ak`）；live_server 0.12.0 的 klinedata 会话自动下发 |

### 发版顺序

AKQuant 0.3.72（规则版本 2.0.0）→ akquant-klinedata 0.4.0（bar 终点戳与 `interval_start`、到期补发、交易日上报、`fetch_trading_calendar`、收盘钳制钩子）→ live_server 0.12.0（指标标签对齐前端契约、klinedata 会话自动下发沪深日历、钉 `qmfquant==0.3.72`）。三者须成对升级：klinedata 0.3.x 与 AKQuant 0.3.72 不兼容。

## [0.3.71] - 2026-10-22

### Fixed
- **`freq=` 窗口指标的确认值快照（`indicator_snapshot`）晚一拍，末尾窗口的快照完全缺失**：窗口 bar 在基础事件回调之后才派发，而窗口回调内不发快照，确认值只能等下一个事件顺带发出——实盘只推 bar 时，5min 指标的确认值要等下一根 1min bar 才到前端；回测数据结束或实盘会话停止时强制闭合的末尾窗口后面没有事件，只发了 `indicator_point`、快照永远发不出去，只按快照落库的消费方会丢这一点。现在窗口回调结束时即发快照。`indicator_point`、`indicator_df()` 与导出不受影响。
- **tick/bar 双流下，未开 `intrabar` 的基础周期 `self.I()` 指标被 tick 与 bar 各推进一次，值静默算错**（规则版本 1.7.2）：tick 与基础 bar 的 `freq` 都是 `None`，指标分发据此把两者都当作输入，bar 收盘时的值混进了逐笔价（例如 `SMA(2)` 变成“最后一笔 tick 与收盘价”的均值）。现在双流标的上这类指标只由 bar 推进，tick 回调里读到的是上一根 bar 的确认值；纯 tick 会话（没有 bar）里 tick 照旧推进。双流按标的判定：回测为 `run_backtest(data=[Tick, ...], freq=...)` 的全部标的，或混合 `[Bar, Tick]` 输入里同时有 bar 与 tick 的标的；实盘取行情网关在 `GatewayBundle.metadata["dual_stream"]` 的声明（`True` 为全部标的，集合为这些标的），`replay`、`ctp` 与 akquant-klinedata 已声明，**第三方网关推双流时需自行声明**，否则仍按旧行为。双流回测里用了这类指标的结果会变化。

## [0.3.70] - 2026-10-22

### Added
- **复盘页可隐藏价格 K 线：`result.viz.review(hide_price=)` 与页面“隐藏 K 线”按钮**：当前标的带 candle 指标（如平均 K 线）时出现按钮，可随时切换，`hide_price=True` 指定初始隐藏；只隐藏价格 K 线，买卖点、成交量与其他指标照常显示，无 candle 指标的标的不受影响。

## [0.3.69] - 2026-10-21

### Added
- **实盘自动预加载历史：`run_live(preload_bars=)` 与 `GatewayBundle.history_provider`**：行情 broker 可在 bundle 上提供历史拉取函数，不传 `preload_history` 时 `run_live` 默认按策略需要自动预加载——每标的 `min(10000, max(3 × 推断 warmup, 500, warmup_period, 历史深度))` 根，走与 `preload_history` 相同的路径（历史缓冲、窗口聚合、warmup 计数、`self.I` 回放带 `phase="preload"`）。`preload_bars=0` 关闭、`N` 指定根数；tick 驱动的行情源默认不开启（避免既有 tick 策略变成双流）；拉取失败告警后照常启动。行情/交易分开指定时 provider 随行情侧保留。不提供 provider 的 broker 行为不变。

### Fixed
- **有界 live 会话（如 `broker="replay"`）里 slot 收不到最后一个行情事件**：会话按事件总数自动结束时，中断在主策略处理完第 N 个事件后就抛出，而同一事件随后才派发给 slot 1..k，于是指标脚本与多策略 slot 总是少最后一根 bar（回测不受影响）。现在等最后一个 slot 处理完才结束会话。
- **`aq.HeikinAshi` 遇 NaN/inf 输入后所有后续值都变成 NaN**：现在非有限值的 bar 返回 `None`、不推进状态，下一根有效 bar 接着上一根有效 bar 计算。
- **`strategy_source=` 加载的策略，类定义行的 `id=` 被静默忽略**：`run_backtest` 与 `run_live` 现在在加载后同样把类 `id` 与 `strategy_id` 对账（不一致报错，与已有 slot key 重复报错）。

### Docs
- **示例 73 与自定义指标指南改为“历史段一次 `setData()` 下发、实时段才逐点 `update()`”**：此前示例把预热点逐个推给页面并每条 sleep 20ms，照此接入会出现“预热两三分钟、从左往右画”。

## [0.3.68] - 2026-10-21

> **含破坏性改名，升级前请对照下方迁移表**：`Study` / `studies=` / 预计算 `Indicator` /
> `IndicatorSet` 均已移除且不保留兼容别名；策略里 `self.I` 的绘图参数不再隐含 `plot=True`。

### Changed
- **破坏性：指标脚本 `Study` 重做为 `aq.Indicator`，对标 Pine v5 的 `indicator()`**。写法 `class DualMA(aq.Indicator, title="双均线", overlay=True, id="dual_ma")`；`overlay` 默认 `False`（附图），`title` 只用于显示（省略为类名），`id` 省略为类名 snake_case。`aq.Strategy` 同样支持类定义行 `title=`/`id=`，写 `overlay=` 报错；类上的 `id` 与 `strategy_id=` 不一致时报错。迁移对照：

  | 旧 | 新 |
  |---|---|
  | `aq.Study` | `aq.Indicator` |
  | `study_id = "x"` 类属性 | 类定义行 `id="x"` |
  | `run_backtest/run_live(studies=[...])` | `indicators=[...]` |
  | `StudyCannotTradeError` | `IndicatorCannotTradeError` |
  | 预计算 `aq.Indicator(name, fn)` | `aq.PrecomputedIndicator(name, fn)` |
  | `akquant.indicator` 模块 | `akquant.precomputed` |
  | `aq.IndicatorSet` | 已删除 |
- **破坏性：`self.I` 画不画改由脚本类型决定**。`aq.Indicator` 里默认画（`overlay=False` 时默认 `pane=1`），`aq.Strategy` 里默认不画；`plot=True/False` 显式覆盖。`pane`/`color`/`label` 等绘图参数**不再隐含 `plot=True`**——策略里只写了 `pane=` 想画图的，需补 `plot=True`。

### Added
- **K 线形态指标 `render_type="candle"` 与内置 `aq.HeikinAshi()`，`STREAM_SCHEMA_VERSION` 升至 `1.6`**（对应 Pine 的 `plotcandle`）。写法 `self.I(aq.HeikinAshi(), name="ha", input_mode="ohlc", outputs=("open","high","low","close"), render_type="candle")`：四个分量仍各自上报单值点（`ha.open` 等），定义行（`indicator_definitions` 新增 `group`、`role` 两列）、流的 point 与 snapshot item 新增 `group`（组名）与 `role`（open/high/low/close），非 candle 为空串，1.5 事件缺失按空串处理。`outputs` 必须恰好是这四个名字（顺序不限），`record_indicator` 不接受 `render_type="candle"`。`aq.HeikinAshi`（Rust）：`update(o, h, l, c) -> (ha_open, ha_high, ha_low, ha_close)`，第一根即有值，带 `value`、`update_many_ohlc`，支持 `clone_indicator` 与 `intrabar=True`。出口：LWC 复盘每个 `(owner, group)` 画一条 Candlestick；plotly（`plot_indicators` 与报告）画 `go.Candlestick`；d3Kline 没有 K 线型指标，**降级**为只输出 close 分量的一条 line（带 `render_type="candle"`）；`to_raw_panes()` 的每个条目新增 `group`、`role`、`group_series_key`；`to_lwc_update()` 新增 `group`、`role`，candle 分量的 `series_type` 为 `"Candlestick"`，前端按 `(owner_strategy_id, group, symbol, time)` 收齐四个分量再更新。LWC/plotly 的 candle 指标不用主题涨跌色，单色（`color` 或指标色板）、涨实心跌空心，避免与价格 K 线混淆；某时刻缺分量时 LWC/plotly 跳过该时刻。组的 series 键由新增的 `akquant.indicator_identity.chart_series_keys()` 计算：candle 组 `(owner, group)` 与普通线 `(owner, indicator_key)` 同一命名空间，冲突时加 `owner:` 前缀；同一 owner 的普通线与 candle 组同名时普通线改为 `{key}:line` 并告警一次；流里分量的 `series_key` 仍按分量键计算。新示例 `examples/77_heikin_ashi_indicator.py`。
- **类定义行 `replaces_price=True`**：`class HA(aq.Indicator, overlay=True, replaces_price=True)` 声明本指标替代价格 K 线，只是给前端的提示（隐藏原 K 线由前端决定）；只能用在 `aq.Indicator` 上且必须同时 `overlay=True`，可被子类继承；新增 `Indicator.resolve_replaces_price()`，`aq.inspect_strategy` 的类信息新增 `replaces_price` 字段（策略为 `None`，指标默认 `False`）。
- **`aq.inspect_strategy(path_or_source)` 静态检查接口**：纯 `ast` 解析、不执行用户代码，返回每个类的 `kind`（indicator/strategy/unknown）、`title`、`id`、`overlay`、`draws_indicators` 与每条 `self.I` 的 `name/pane/plot/outputs/label`；参数化、循环、`factory` 等识别不了的项标记在 `dynamic` 里。同时识别 `akquant` 与 `qmfquant` 导入。供平台在不运行文件的前提下区分指标与策略、标注主图/附图。
- **指标流 `series_key` 字段，`STREAM_SCHEMA_VERSION` 升至 `1.5`**：point 的 `indicator` 新增 `series_key`；snapshot 的每个 item 新增 `owner_strategy_id` 与 `series_key`，snapshot 新增 `series_keys`（与 `indicator_keys` 一一对应）；`akquant.lwc.to_lwc_update()` 输出新增 `owner_strategy_id` 与 `series_key`。`series_key` 与历史接口 `akquant.indicator_identity.series_keys()` 同规则（单 owner 时就是 `indicator_key`，多 owner 同名时为 `"{owner}:{key}"`），由新增的 `resolve_series_key(owner, key, owners_by_key)` 统一计算，`series_keys()` 也改为复用它。录制器（`IndicatorRecorder`、`StreamingIndicatorSink`）维护会话级登记表：挂载时补登各策略/指标脚本已有的 `plot=True` 声明（覆盖 `__init__` 里的 `self.I`），挂载后 `self.I(plot=True)` 即时登记，每次 `record` 也登记。`IndicatorSink` 新增**可选**方法 `declare(owner_strategy_id, indicator_key)`，框架用 `getattr` 探测，第三方 sink 不实现也不受影响，`record()` 协议不变。读到 1.4 事件时桥接把 `series_key` 回落为 `indicator_key`。已知差异：运行中途才出现的同名 owner 从那一刻起两边都改为加前缀、已发出的点不追溯（每个键告警一次）；声明了 `plot=True` 但整场无点的指标会参与实时侧冲突判断、却不在历史定义表里。

### Fixed
- **主策略与指标脚本同名指标键串线**：主策略的 `ema`（EMA5、主图、红色）与 `aq.Indicator` 脚本的 `ema`（EMA50、附图、蓝色）同时存在时，`indicator_definitions` 只剩先写入的一行（主图、红色），`viz.review()` 只画出一条主图红线、数值却是 EMA50（点按时间去重，后来者覆盖前者）；`indicator_df()` 的点位本身一直是完整的。现在指标定义的身份改为 `(owner_strategy_id, indicator_key)`：`indicator_definitions` **新增 `owner_strategy_id` 列**（第一列，按 `(owner, key)` 排序），`indicator_outputs["definitions"]` 的每条定义同样带该字段；LWC（`to_lwc_indicator_series`）、d3Kline（`akquant.chart.to_d3kline_options` / `to_raw_panes`）、plotly（`plot_indicators` 与报告）三个出口统一按 `(owner, key)` 关联定义与点位。图上的 series 键**只在冲突时加前缀**：同一 `indicator_key` 被多个 owner 使用时为 `"{owner}:{key}"`（如 `_default:ema`、`sub:ema`），不冲突时仍是 `indicator_key`，现有图与前端不变；未写 label 时图例显示名随之变为 series 键。单一来源是新模块 `akquant.indicator_identity`（`series_keys()` / `display_label()`）。LWC series 与 `to_raw_panes()` 的每个指标新增 `owner_strategy_id`、`series_key` 字段。**破坏性**：`to_d3kline_options(defs, points_by_identity)` / `to_raw_panes(defs, points_by_identity)` 的第二个参数改为以 `(owner_strategy_id, indicator_key)` 为键（原为 `indicator_key`），扁平点位可用新增的 `akquant.chart.group_points_by_identity()` 分组；plotly trace 名不再在多 owner 时统一追加 `<owner>`，只在同名冲突且用户写了 label 时追加。一并修复 `merge_results` 定义去重按不存在的 `name` 字段、从未生效的问题，去重键改为 `(owner_strategy_id, indicator_key)`。该条修复本身未改指标流消息格式，实时流的对应修复见下一条。
- **实时指标流里主策略与指标脚本的同名指标互相覆盖**：上一条只修了回测/历史出口，实时流仍按 `indicator_key` 区分——snapshot 的 item 不带 owner，`items_by_key`、`value_by_key` 按 `indicator_key` 作键，`to_lwc_update()` 不带 owner，前端实时侧把两个 owner 的 `ema` 合成一条线。现在 `items_by_key`、`value_by_key` 改按 `series_key` 作键（单 owner 时键名不变），流消息与 `to_lwc_update()` 都带上与历史接口一致的 `series_key`（见 Added 中 `1.5` 一条）。

### Docs
- 移除文档、注释与测试替身中对已归档 `akquant-qmf`（`broker='qmf'`）的引用，示例改用 `middleware` / `akquant_klinedata`。
- 教材第 5、13、15、16 章与中英文指南、API 参考同步指标脚本、`candle`、`replaces_price` 与流 schema 1.6。

## [0.2.15 – 0.3.67] - 未逐版拆分

> 以下为 0.2.15 至 0.3.67 期间累积在 `[Unreleased]` 下、未按版本拆分的条目，按原样保留。

### Added
- **`run_live(preload_history=...)` 实盘历史预热**：接收与 `run_backtest(data=)` 同形态的历史 bar（DataFrame / `{symbol: DataFrame}` / `list[Bar]`），会话启动前灌入历史缓冲与 `subscribe_bars` 窗口聚合器，首根实盘 bar 里 `get_history` 即可用（未显式设深度时自动抬到预热深度），预热根数计入 per-symbol `warmup_period`；并在 `on_start` 之后逐根回放 `self.I()` 指标（含 `freq=` 窗口指标），历史段与实时段由同一批指标实例连续算出，取代“先回测再接实盘”的拼接做法。不触发 `on_bar`、不撮合、不动账户；晚于会话启动的行裁掉并告警，首根实盘 bar 与预热末尾重叠时告警但照常派发；热启动恢复的策略跳过指标回放。`examples/73_lwc_live_indicators.py` 改为“40 根预热 + 20 根实时”的连续图。
- **指标流 `phase` 字段，`STREAM_SCHEMA_VERSION` 升至 `1.4`**：point、snapshot 及 snapshot 的每个 item 新增 `phase`，`"preload"` 表示预热回放产出的点，其余为 `"run"`，缺失按 `"run"` 处理；`akquant.lwc.to_lwc_update()` 原样带出。`IndicatorSink.record()` 协议新增可选关键字 `phase`，按旧签名实现的第三方 sink 自动探测、不传该参数，预热点照常送达。
- **`Engine.preload_history()` 返回回放序列**（基础 bar 与其闭合出的窗口 bar 交错，顺序同实盘派发），此前返回 `None`；`akquant.pyi` 补上 `Engine.configure_history_depth` 存根。

### Fixed
- **一期遗留项修复（R1–R5，`__engine_rule_version__` 升至 1.7.1）**：
  - R1 `InstrumentConfig.slippage` 接入撮合（此前是死字段）：优先级订单级 `slippage=` > 品种级 `InstrumentConfig.slippage` > 策略级 `strategy_slippage` > 全局 `StrategyConfig.slippage`；`run_from_checkpoint` 续跑同样生效。
  - R2 `run_from_checkpoint` 续跑段补齐期权市场规则（默认 ChinaMarket、全局与前缀期权费率）与按品种费用 / 滑点覆盖；期权判定同时看调用方传入的 `instruments` 与已登记的合约快照（含续跑阶段一新注册的）。
  - R3 回测收尾补结算现在也触发 `on_expiry` 与流式 `expiry` 事件；此前 checkpoint 拆分运行会永久丢失这笔回调。
  - R4 到期平仓记为一笔合成平仓成交送入 `TradeTracker`：`order_tag="__expiry__"`、`order_id="expiry:<symbol>:<trading_date>"`，成交价期权取每单位内在价值、其余取结算价，手续费为行权结算费；`trades_df` 因此出现到期行、`total_commission` 因此包含行权结算费；合成成交不进入 `orders_df` / `executions`。
  - R5 保证金账户期货到期改为记入平仓盈亏（`estimate_futures_realized_pnl`），不再把名义金额记入现金。复现：110 买入 1 手（乘数 10），按 110 结算到期——旧逻辑权益凭空 +1100，新逻辑权益不变；现金账户同场景结果不变。
  - 一并修复：到期结算从 `process_daily_settlement` 中抽出单独调用，且移到保证金利息 / 强平 / T+1 处理 / 当日挂单过期**之前**执行，消除了强平与到期结算在同一日重复平掉同一持仓、留下反向幻影仓位的 bug（副作用：到期日当天的保证金利息按到期结算后的现金计算）。因到期结算先于 T+1 释放执行，T+1 标的在可用仓尚未释放时到期，可用持仓不再被减成负数残留（持仓清零即一并删除可用仓，否则夹在 `[0, 剩余持仓]` 内）。

### Changed
- **`trades_df` 出现到期平仓行**（`order_tag="__expiry__"`），胜率等统计口径随之包含到期平仓；到期行的 `mae` / `mfe` 恒为 `0`（合成成交未传入价格历史）。
- **`total_commission` 现在包含行权结算费**（此前只体现在 `ExpiryEvent.fee` 与现金里）。

### Added
- **期权费用按沪深 ETF 期权实际口径拆成四项，卖出开仓减免经手费与结算费**。此前 `ChinaOptionsConfig` 只有一个 `fee_per_contract`，且没配 `china_options`、`t_plus_one=False` 时引擎走 SimpleMarket，期权按成交额百分比收费，按张规则根本不生效。现在 `ChinaOptionsConfig` / `ChinaOptionsFeeConfig` 字段为（元/张）：`commission_per_contract`（券商佣金，缺省 5.0）、`exchange_fee_per_contract`（1.3）、`clearing_fee_per_contract`（0.3）、`exercise_fee_per_contract`（0.6）、`sell_open_exempt`（`True`）。口径：

  | 费用项 | 标准 | 卖出开仓（含备兑开仓） |
  |---|---|---|
  | 交易经手费 | 1.3 元/张，双向收取 | 暂免 |
  | 交易结算费 | 0.3 元/张，双向收取 | 暂免 |
  | 券商佣金 | 由券商与客户约定 | 照收 |
  | 行权结算费 | 0.6 元/张，只向行权方收取 | — |

  出处：[上交所收费管理规则适用指引第 1 号（2023 年 8 月修订）](https://www.sse.com.cn/lawandrules/sselawsrules2025/charge/c/c_20250610_10781461.shtml)；[信达证券 2022-09 关于沪深 500ETF / 创业板 ETF 期权上市的通知](https://www.cindasc.com/osoa/views/a/20220919/46254.html)（沪深同标准）。`MarketModel::calculate_commission` 新增 `position_before` 参数，卖单按成交前持仓拆成"平多"（全额收费）与"卖出开仓"（`sell_open_exempt` 时只收佣金）两段；`position_effect="auto"` 下穿越零持仓的卖单本来就会拆成平仓单与开仓单。
- **期权行权结算费与 `ExpiryEvent.fee`**：到期时只对实值被行权的多头按 `张数 × exercise_fee_per_contract` 收取，虚值放弃与空头不收。`ExpiryEvent.fee` / `on_expiry` 事件字典新增 `fee`；`cash_flow` 保持毛额，账户实收 `cash_flow - fee`。`examples/07_option_test.py` 期末权益随之变为 99892.8。
- **品种预设 `asset_type="ETF_OPTION"` / `"CONVERTIBLE_BOND"`**：在 `InstrumentConfig.__post_init__` 展开，显式传入的字段一律优先。`ETF_OPTION` → OPTION、乘数 10000、tick 0.0001、1 张一手、T+0、`CHINA_SINGLE_LEG` 保证金；`CONVERTIBLE_BOND` → FUND、乘数 1（按每张计价）、tick 0.001、1 手 10 张、T+0。新增 `InstrumentConfig.product_preset`（展开前的预设名）与 `defaulted_fields`（由缺省值填充的字段名），类型新增 `InstrumentProductPreset`。
- **`Engine.set_instrument_fee_override(symbol, commission_rate=, min_commission=, stamp_tax_rate=, transfer_fee_rate=)`** 与 `FundConfig.stamp_tax`（基金卖出印花税，缺省 0，用于接住按品种的印花税覆盖）。

### Changed
- **只要回测里有期权合约，默认使用 ChinaMarket**；只有显式 `ChinaOptionsConfig(use_china_market=False)` 才走 SimpleMarket（此时行权结算费为 0）。副作用：同一回测里的 ETF 等基金改按 ChinaMarket 的 FUND 费率计费；同一回测里的期货沿用用户的百分比佣金率（见下方 Fixed），非百分比佣金策略无法应用到 ChinaMarket 下的期货（回退为期货缺省费率并打一条 warning）。
- **`InstrumentConfig.multiplier` / `margin_ratio` / `tick_size` 默认值改为 `None`**，在 `__post_init__` 中按"预设 → 1.0（`tick_size` 按资产类型）"填充并记入 `defaulted_fields`；期货模板不再用 `== 1` / `== 0.01` 猜测"用户没传"，改为查 `defaulted_fields`（此前显式传 `multiplier=1` 会被模板静默覆盖）。
- **破坏性变更**：`ChinaOptionsConfig.fee_per_contract` 改名为 `commission_per_contract`（不保留别名）；删除无文档、无测试的 `run_backtest(option_commission=)`；`Engine.set_option_fee_rules(commission_per_contract, exchange_fee_per_contract, clearing_fee_per_contract, exercise_fee_per_contract, sell_open_exempt)` 与 `Engine.set_options_fee_rules_by_prefix(symbol_prefix, ...同上)` 签名变化。
- **已知限制**：一期所列 5 条限制已在 1.7.1 修复（续跑按品种费用覆盖生效、续跑下发 `china_options` 配置、行权结算费计入 `total_commission`、会话收尾补结算触发 `on_expiry` 与流式事件、`InstrumentConfig.slippage` 接入撮合，见上方 Unreleased / Fixed）。仍存在的限制：期权到期仍按现金结算内在价值近似（不做实物交割、不支持主动行权）；`run_from_checkpoint` 若第二阶段完全不传 `instruments`，第一阶段仅由数据键重新登记的期权会被判定为 STOCK；期货市场规则（`ChinaFuturesConfig`、交易时段、期货前缀费率规则）续跑时仍不会重新下发；若第一阶段有期权，续跑可能因识别到期权而切到 ChinaMarket（股票缺省 T+1 语义）；到期平仓合成成交的 `mae` / `mfe` 恒为 0。

### Fixed
- **期权 / 期货到期结算提前一天（`__engine_rule_version__` 升至 1.7.0）**：结算在"进入新交易日"时触发，判定条件却是 `当前日期 >= 到期日`，于是一进入到期日就用**前一天的收盘价**结算，策略在到期日当天也无法再交易该合约。复现：认购期权行权价 100、乘数 100、到期日 12/01，标的 11/30 收 101、12/01 收 120——旧逻辑按 101 结算每张得 100 元，新逻辑按 120 结算每张得 2000 元（扣行权结算费后 1999.4）。期权与期货 / 股票到期统一改为 `当前日期 > 到期日`，即到期日之后第一个交易日开始时、用到期日收盘价结算；数据在到期日（或之后无新交易日）结束时，会话收尾对 `到期日 <= 最后交易日` 的持仓补结算并计入最终权益（broker 实盘不做，到期由柜台处理；`run_live` 的 paper/replay 会话结束时同样会补结算，若在到期日当天停止则用当时已知的最新价而非真正的到期日收盘价）。
  同时修正**期权缺标的价时按 0 静默作废**：结算用的标的价格依次取合约配置的 `settlement_price`（含义为到期日标的结算价，此前 Python 构建 `Instrument` 时对非期货清空、Rust `OptionInstrument` 也没有该字段，链路不通）→ 标的最近已知价格 → 都没有则本次不结算、持仓保留、同一合约只告警一次并每日重试，回测结束仍未结算的再打一条汇总告警。未配置 `expiry_date` 的期权视为不到期（此前按到期日 0 处理，首次换日即以 0 作废）。
  Golden 基线仅 `option_basic` 变化：手续费 0 → 6.6（期权改走 ChinaMarket 按张计费：佣金 5 + 经手费 1.3 + 结算费 0.3），`total_return_pct` -40 → 29.934（该合约无 `expiry_date`，旧逻辑首次换日即按 0 作废，现在不到期、按市价估值），期末卖单由 `rejected` 变为未成交 `new`；其余三个场景只有 `metrics.json` 中的版本号变化（重新生成的订单文件仅 UUID 与行序不同，未提交）。
- **`InstrumentConfig` 的按品种费用字段此前被静默忽略**：`commission_rate` / `min_commission` / `stamp_tax_rate` / `transfer_fee_rate` 文档写"覆盖全局"，但回测主路径构建 `Instrument` 时从未读取。现在 `run_backtest` 注册合约后对设置了任一字段的标的调用 `set_instrument_fee_override`，覆盖表存进 `ChinaMarketConfig` / `SimpleMarketConfig.fee_overrides`，切换市场（`use_*_market`）时一并带过去。ChinaMarket 下股票 / 基金四项全部生效、期货只认 `commission_rate`（优先于按前缀配置）；SimpleMarket 下四项对所有资产生效。ChinaMarket 下期权按张计费不受这些字段影响；但显式 `use_china_market=False` 走 SimpleMarket 时，覆盖同样会作用于期权（按成交额百分比与其它资产一视同仁）。
- **期权把回测切到 ChinaMarket 后，同场的期货沿用用户设置的百分比佣金率**：此前没有期权时期货走 SimpleMarket、按 `StrategyConfig.commission_rate` 计费；一旦加入期权合约触发 `engine.use_china_market()`，期货若不显式下发费率会静默回落到 ChinaMarket 期货的缺省费率 `0.000023`（复现：RB2401 `commission_rate=0.001` 买 1 手，不含期权时手续费 40.0，含期权后仅 0.92）。现在 `run_backtest` 在这条路径上对百分比佣金策略调用 `engine.set_futures_fee_rules()` 下发用户费率；非百分比佣金策略（`fixed`/`per_unit`）无法应用到 ChinaMarket 期货，回退为缺省费率并打一条 warning 提示改用 `ChinaFuturesConfig.fee_by_symbol_prefix` 或 `InstrumentConfig.commission_rate`。按品种覆盖（`InstrumentConfig.commission_rate`）不受影响，仍然优先于全局费率与前缀规则。新增 `tests/test_option_market_side_effects.py` 2 条。

### Added
- **声明式指标层：`Strategy.I()` 一次声明 = 自动增量更新 + 序列回溯 + 自动绘图（对标 TradingView Pine Script，**破坏性变更**：删除 `indicator_mode` 与两个 `register_*` 方法）**。此前指标能力分散在三套互不相通的机制里：`register_precomputed_indicator` 的向量化预计算（实盘用不了，没有完整 DataFrame）、`register_incremental_indicator` 的有状态增量、以及在 `on_bar` 里 `get_history(N)` 全量重算；前两者还被 `indicator_mode` 这个**互斥**开关锁死，只能二选一。更关键的是**计算与绘图完全脱钩**——算出一个值和把它画出来是两件毫不相干的事，用户得在每根 bar 手写 `record_indicator` 并重传一遍 pane/color 等元数据；而指标本身只暴露 `.value`，判断金叉这种最基本的形态还要自己维护 `deque`。
  现在只有一个入口 `self.I()`，按传入对象**自动分派**：有 `update()` 的走增量（`src/indicators/*.rs` 已有的 100+ 个 Rust 有状态指标类 `aq.SMA`/`aq.EMA`/`aq.RSI`/`aq.MACD`/`aq.ATR` 等即 Pine `ta.*` 的等价物），`Indicator(name, fn)` 实例走向量化预计算。删掉互斥开关的直接收益是**两类指标可以共存于同一个策略**。返回的 `IndicatorBinding` 支持 `ind[0]`（当前 bar，`.value` 是别名）/ `ind[1]`（上一根）/ `ind[n]` 回溯，与 Pine 的 `sma[0]`/`sma[1]` 一致；**越界返回 `None` 而非抛异常**——预热期天然越界，抛错会逼每个策略都写 `try`。回溯深度由 `lookback` 界定（默认 128），底层 `deque(maxlen=)` **有界**：实盘是无限流，无界缓冲必然泄漏。未就绪的取值统一归一成 `None`（原生指标未满窗返回 `None`、预计算 asof 落空返回 `NaN`，两条路对用户必须长一个样）。
  **自动绘图**：传了任一绘图参数（`pane`/`color`/`label`/`render_type`/`reference_lines`/`scale_group`）或显式 `plot=True` 即自动上报，消灭每 bar 的 `record_indicator` 样板。**默认不上报**——与 Pine 一致（`ta.sma()` 只算、`plot()` 才画），且实盘 `StreamingIndicatorSink` 是每点一个事件，多标的 × 多指标默认全开会淹没前端链路；未就绪的点不上报，对应 Pine 预热期的 `na`。上报时机在指标 `update()` 之后、`on_bar` **之前**，于是用户手写的 `record_indicator` 与自动上报落在同一个 `flush_stream_snapshot` 周期，时间戳一致。**多值指标**用 `outputs=("dif","dea","hist")` 拆成多条独立的线（`indicator_key` 形如 `macd.dif`），而不是把元组丢给前端去解析——前端的渲染单元是"一条线"；`self.macd[0]` 仍取整个元组，`self.macd.dif[0]` 取分量且同样支持回溯，个数与实际分量数不符时 fail-fast。
  **迁移**：`self.indicator_mode = "incremental"` + `register_incremental_indicator("x", obj, source="close")` → `self.x = self.I(obj, name="x", source="close")`；`register_precomputed_indicator("x", ind)` → `self.x = self.I(ind, name="x")`；`indicator_factory=f` → `factory=f`。`StrategyRuntimeConfig.indicator_mode` 与 `BacktestConfig.indicator_mode` 两个字段一并删除。`record_indicator` **保留**为底层逃生口，用于记录非指标类的自定义值（仓位、信号强度、风控中间量）。**已知约束**：热启动下 `factory` 不能是 lambda（快照要 pickle 策略实例，局部对象序列化不了），须用模块级函数 + `functools.partial`；预计算路径实盘用不了、含 Tick 的输入会报错、不支持 `freq=`。声明位置 `__init__` 与 `on_start` 都支持，但**推荐 `on_start`**——`self.params` 在 `__init__` 之后才注入，参数化指标（`run_grid_search` 要扫的那些）只有在 `on_start` 里才拿得到参数值。
  Golden 基线**数值零变化**，即删除 `indicator_mode` 未波及任何回测行为。新增 `tests/test_indicator_declaration.py` 18 条（序列回溯与越界、多值 outputs 拆分与分量回溯、plot 触发条件、预热期不上报、per-symbol 状态隔离、共享实例跨标的 fail-fast、`freq=` 绑定窗口周期、`lookback` 有界、预计算与增量共存）。三次回退验证确认测试非恒真：破坏 `lookback` 有界、破坏越界保护、破坏分量下标映射，各自被对应测试抓出——其中"分量下标恒取 0"**最初未被抓到**（断言只验了第 0 个分量 `dif`，而它恰好就是下标 0，恒真），补强为三分量全验 + 分量互不相等后才抓住。指标事件流同时新增 `confirmed` 字段(`STREAM_SCHEMA_VERSION` 升至 `1.3`):当前恒为 `true`(指标都在 bar 闭合后计算),提前占住字段位是为了让后续"未闭合 bar 的实时指标"能发 `false` 而**不必升 MAJOR**——前端一旦按"无此字段 = 永远确认"写死,再加就是破坏性的;消费端约定同 `(indicator_key, symbol, timestamp)` 的后来者覆盖先前者。设计与后续 L2/L3/L4 路线见 [RFC](https://github.com/akfamily/akquant/blob/512f74eda4645f8039392e89eb99100f2548e4fc/docs/zh/meta/indicator-tradingview-rfc.md),示例 `examples/72_declarative_indicators.py`。
- **LWC 复盘补指标渲染 + 实时增量适配(`result.viz.review(include_indicators=True)`、`akquant.lwc.to_lwc_update()`)**。此前 `akquant.lwc` 的静态复盘完全不画指标(`grep -i indicator lwc/` 零命中)——刚落地的 `self.I()` 自动上报的点,在 LWC 图上根本看不到,这是比"实时"更基础的缺口。新增 `lwc/_indicators.py` 作为 `chart/d3kline.py` 的镜像:同一份指标契约(7 值 `render_type`、整数 `pane`、`timestamp_ms`)面向第二个具体前端 lightweight-charts v5。映射:`line→Line`、`area→Area`、`bar/column/histogram→Histogram`、`scatter→Line(lineVisible=false, pointMarkersVisible=true)`、`signal→` 主图 K 线 marker(不建 series,它的契约本就是"标记类渲染")。**pane 映射刻意 +1**:akquant `pane 0` 叠主图 → LWC pane 0,akquant `pane k≥1` → LWC pane **k+1**——LWC pane 1 已被成交量占用,量纲不同的指标不该被成交量压扁;前端按出现顺序把不连续的 pane 压实,用户只声明 `pane=3` 也不会撞上 LWC 的连续下标要求。时间值与 K 线 candles 同一套(日频 `YYYY-MM-DD` / 日内 UTC 秒),否则画不到同一根 bar 上;点位丢 `None/NaN`、按 time 去重(留最后)+ 排序——LWC `setData` 对乱序/重复 time 直接报错。`reference_lines` 透传为 `priceLine`;无 `color` 的指标按主题色板轮转,明暗切换只 `applyOptions` 重上色不重建数据。`include_indicators` **默认 True**:复盘看不到自己声明的指标才反直觉。实时路径:`to_lwc_update()` 吃 `to_indicator_message()` 的 point 消息产出 `series.update()` 可直接消费的增量,`confirmed` 原样带出——临时点与确认点同 time,LWC `update()` 按 time 覆盖,未闭合 bar 实时指标(L2)落地后前端零改动;新增公开 `load_lwc_js()` 供自建页面内联。**HTTP/WS 传输刻意不进核心**(守 viz RFC),闭环演示放在 `examples/73_lwc_live_indicators.py`:`run_live(broker="replay")` + stdlib `http.server` 轮询 + LWC 惰性建 series,实测 60 根 K 线 / 174 条增量 / 3 个指标 key,exit 0。新增 `tests/test_lwc_indicators.py` 17 条;5 项回退验证均抓住(pane 不偏移、去重留首个、忽略 `include_indicators=False`、`draw()` 不调 `drawIndicators`、NaN 不过滤)。模板测试刻意断言 `curSignals = drawIndicators(s)` 这一调用点而不只是函数存在——光有定义没被调用,指标 payload 就是白带的。
- **可插拔 study:`akquant.Study` + `run_backtest(studies=[...])` / `run_live(studies=[...])` + `indicator_df(owner=)`**。对标 TradingView 里 indicator 脚本与 strategy 脚本的分野:一张图叠 N 个只画图的单元。先做 spike 证明**多 slot 拓扑今天就能承载它**——只声明 `self.I()` 的类通过 `strategies_by_slot` 挂进去,回测与实盘 replay 都产出带独立 `owner_strategy_id` 的指标点、主策略交易不受影响——所以 L3 **不新建管线**,增量只有护栏与入口糖:`Study(Strategy)` 把 19 个交易 API(`buy`/`sell`/`short`/`cover`/`submit_order`/`place_*`/`order_target*`/`rebalance_*`/`close_position`/`cancel_*`)全部换成抛 `StudyCannotTradeError`,这是**硬保证而非约定**——study 在 `on_bar` 里误写 `self.buy` 会在引擎回调里当场报错,不会静默成交;`studies=` 在风控校验**之前**经 `merge_studies_into_slots()` 并入 `strategies_by_slot`,让后续所有按 slot key 的校验/归属/窗口订阅合并对它一视同仁,key 取 `study_id`(省略为类名 snake_case),撞 `strategy_id` 或已有 slot key 抛 `ValueError`、混入非 `Study` 抛 `TypeError`(否则"不交易"的保证就没了);`indicator_df()` 新增 `owner=` 过滤。新增 `tests/test_study.py` 27 条(19 个交易 API 参数化拦截 + id 生成/冲突/类型校验 + 回测与实盘 replay 端到端 + 引擎循环内误下单冒错);5 项回退验证均抓住(不装拦截、不查冲突、不查类型、owner 过滤失效、实盘门面不合并)。示例 `examples/74_pluggable_studies.py`。
- **窗口周期指标的实时值(intrabar):`self.I(..., freq="5min", intrabar=True)` + `binding.confirmed` + 流事件 `confirmed=false`;新增 Rust `clone_indicator()`**。对标 Pine 的 `barstate.isrealtime` / `isconfirmed`:每根基础 bar 闭合时,用 `ctx.current_window()` 的未闭合窗口快照在指标**副本**上试算一个临时值,真实状态不受污染;窗口闭合时真 `update()`。下标语义与 Pine 完全一致——有临时值时它占据 `[0]`,已确认序列整体后移一位(`[1]` 是上一根已确认)。临时点只走流事件、**不进** `indicator_df()` / `export_indicators()`;其时间戳就是该窗口将来闭合的标签(基础周期已知时,Rust `WindowAggregator::current` 的快照 `timestamp == label`),确认点随后以同一 `time` 到达,前端按 `(indicator_key, symbol, timestamp)` 覆盖——正是 `STREAM_SCHEMA_VERSION` 1.3 预留 `confirmed` 字段位时定下的契约,L4 的 `to_lwc_update()` 零改动。**`IndicatorSink` 协议同步新增 `record(..., confirmed: bool = True)` 参数**,但对按 1.2 版签名实现的第三方 sink **向后兼容**:`Strategy.record_indicator` 先用 `inspect.signature` 探测 sink 是否接受 `confirmed`(显式参数或 `**kwargs`,按 sink 缓存),不接受则确认点照常送达、临时点跳过并告警一次——旧 sink 分不清临时点,给它只会在图上留下永不被覆盖的脏点。内置 `IndicatorRecorder` / `StreamingIndicatorSink` 已同步。默认 `intrabar=False`,既有行为零变化。**RFC 里「clone()+update() 零改动」的假设被 spike 推翻**:Rust 侧确有 `#[derive(Clone)]`,但 pyo3 不会因此暴露 `__copy__`,`copy` / `deepcopy` / `pickle` 对全部 103 个内建指标一律 TypeError。最终只加**一个** pyfunction `akquant.clone_indicator(obj)`(72 个类型的 `cast` 链由宏生成,非内建指标抛 TypeError 指向 `copy.deepcopy`),Python 侧 `peek_indicator = clone → update → value`;用户自写 Python 指标走 `deepcopy`。`akquant.pyi` 经 `cargo run --bin stub_gen` 重新生成。**范围刻意收在窗口周期指标**:`intrabar=True` 而 `freq=None` 直接 `ValueError`。基础 bar 在 tick 上的实时值后置——它要给 `ctx` 暴露 `BarAggregator` 的未闭合 bar,更要先裁定双流下 tick 是否继续 `update()` 基础指标(纯 tick 策略依赖现状),那是破坏性选择。基础周期未知时窗口标签随每根基础 bar 漂移,只算 `[0]` 不发流事件并告警一次。实施中挖出并修掉两个 bug:① **跳窗**——引擎顺序是 `on_bar` 先、`on_window_bar` 后,闭合那根基础 bar 上 `current_window()` 已是下一窗口而上一窗口确认值未入账,照常试算会漏掉一整根(流里表现为 `09:45 …false` 出现在 `09:40 …true` 之前);修法按快照标签跟踪,标签变了但确认未到就跳过这一帧。② **L1 遗留**——窗口指标确认点的时间戳取自 `current_bar`(基础 bar),而 `on_window_bar_event` 里指标推进发生在 `current_bar = 窗口 bar` 之前;正常闭合时两者恰好相等而被掩盖,尾部 flush 时窗口标签(ceil)≠最后一根基础 bar 就露馅。修法是上报时显式传事件自身的 `timestamp`。新增 `tests/test_indicator_intrabar.py` 14 条(peek 不污染 Rust/Python 指标、多值 peek、intrabar 需 freq、回测 tick→1min→5min 端到端的 `[0]`/`[1]`/`confirmed`/流序列/DataFrame 只含确认点/默认关时行为不变、确认点时间戳=窗口标签、实盘 replay 端到端);5 项回退验证均抓住(peek 污染原对象、不跳过窗口滚动帧、`[0]` 不返回临时值、临时点进 DataFrame、确认点时间戳退回 `current_bar`)。示例 `examples/75_intrabar_indicators.py`。**同轮补齐基础周期(Tier B):`intrabar=True` 不再要求 `freq=`,基础周期指标在每笔 tick 上试算。**此前认为它有两个前置问题,实施时都绕开了:① 不需要 Rust 暴露 `BarAggregator.active_bars`——spike 证实双流回测里同一分钟的 tick 先到、闭合 bar(区间末 −1ns 打戳)后到,于是 Python 侧从 tick 自己累一根 `PartialBar`(真实 open/high/low/close,bar 闭合即重置),H/L 类指标(ATR)在 tick 上因此**首次**能算出值(纯 tick 路径只能跳过);临时点时间戳用聚合器自己的公式 `end_stamp_label = (ts // 间隔 + 1) * 间隔 − 1ns` 直接预测——双流下 bar 必须打区间末戳(否则与 tick 混推时间戳倒退),公式按绝对时间取整,跨午休/跨日成立;bar 真闭合时与 `bar.timestamp` 比对**自校验**,不符(行情源按起点打戳)则该 symbol 停发临时点并告警一次,`[0]` 仍可读。② 不需要裁定破坏性语义——tick 从 `update` 改为 `peek` **只对显式 `intrabar=True` 的基础周期指标生效**;默认 False 时 tick 照旧 `update()` 基础指标,纯 tick 策略零变化(有测试钉住)。已知尾部现象:回测数据末尾最后一笔 tick 开出的 bar 永不闭合(没有下一笔 tick 触发),它的临时点没有确认点;实盘下一笔 tick 就会闭合。另一个实施中确认的事实:`run_backtest(warmup_period=0)` 压不住源码推断的 warmup(`SMA(2)` → 2),首根 bar 的 `on_bar` 会被吞而指标照常更新——测试期望因此改为从 tick 序列推导而非从 `on_bar` 记录反推。新增 8 条测试(允许无 freq / 拒绝预计算 / 标签公式与 Rust 打戳一致 / tick 临时值 = SMA(上一根 close, 最新价) / bar 闭合确认且状态未被 tick 污染 / `[1]` 为上一根确认 / 流标签与闭合 bar 同 time / DataFrame 只含确认点 / ATR 的 H/L 试算 / 默认关时 tick 照旧驱动)。示例 `examples/76_tick_intrabar_indicators.py`。
- **声明式指标层 code-review 收口(同轮)**:① 省略 `name` 的 `self.I()` 自动命名改为**按声明顺序计数**(首跑记下 `on_start` 起点的计数,恢复时拨回),此前"查字典是否已占用"在 warm start 恢复时永远追加后缀 `_2`,让恢复的预热状态被孤立、用户拿到冷启动的 binding;② pickle 改为按**持有 binding 的属性名**重建(`_indicator_binding_attrs`),此前 `__setstate__` 按声明名 `setattr` 会覆盖用户的同名属性(`self.period = 20` 被换成 binding),且 `__getstate__` 那段删除逻辑对 `self.I()` 返回值赋到别名属性的写法是死码;③ 向量化预计算 `Indicator` 传 `warmup_bars>0` 直接 `ValueError`(它没有增量状态,此前会在数据准备阶段撞 `Indicator.update` 的 `NotImplementedError`),bootstrap 循环同时跳过 `precomputed`;④ 预计算 `Indicator` 自己按 symbol 缓存整段结果,多标的下 `get_instance()`/代理属性不再套"共享实例不可跨 symbol"校验(此前第二只标的直接抛错,而 `[0]` 却正常,同一 binding 两个属性行为不一致),报错文案里过期的 `indicator_factory` 改为 `factory=`;⑤ 纯 tick 会话(无 bar)开 `intrabar=True` 的基础周期指标会永远只试算不确认,且试算分支绕过了 H/L 覆盖率记账——现在记 `intrabar_symbols`,会话末与 `bar_seen_symbols` 做差报 `StrategyConfigurationError`,H/L 模式同时补记 `tick_only_symbols`;⑥ 没有任何基础周期 `intrabar` 声明时不再逐 tick 维护 `PartialBar`(`_has_base_intrabar` 标志),纯 tick 高频策略零额外开销;⑦ 实盘 sink 的快照级 `confirmed` 判定改为复用 `indicator_recording.all_items_confirmed`,两侧口径不再各写一份。新增 `tests/test_indicator_declaration_review.py` 7 条,每条对应一个 finding,修复前全部失败;4 项回退验证(计数不回拨、预计算套共享实例校验、不记 `intrabar_symbols`、临时点仍推给旧 sink)均抓住。同时补上**实盘多 slot 各自订阅不同窗口周期**的测试(`tests/test_live_multi_slot_windows.py`,4 条):主策略 15min(全标的)+ study A 5min(全标的)+ study B 5min(只限一个标的)在 `broker="replay"` 下同跑——B 与 A 同周期、标的范围重叠但不完全相同,正是 `_merge_scoped_specs` 必须合并成一条 spec 的场景,不合并会被 Rust 侧拒绝、会话起不来。实盘 runner 走的是与回测同一个 `configure_engine_window_subscriptions(engine, targets, ...)`,此前没有测试钉住 `targets` 含全部 slot。断言各 slot 只收到自己订阅的周期、B 收不到第二只标的、窗口回调次数与 5min/15min 网格逐一对上(含尾部 flush)、流事件里各 slot 指标点带自己的 owner 且点数与窗口回调数一致。3 项回退验证均抓住:只下发主策略订阅(3 败)、窗口派发不按 `symbols` 过滤(1 败)、同周期重叠订阅不合并(4 败,会话起不来)。
- **引擎原生多周期：`Strategy.subscribe_bars(freq)` + `on_window_bar`，同一 symbol 可持有多条周期序列（`__engine_rule_version__` 升至 1.6.0）**。此前只有 `feed.resample`/`feed.replay` 的伪标的拼接与 `BarGenerator` 策略内运行时聚合两条组合式路径，`get_history(freq=)` 的取值域此前"为多周期留了口子"但一直没有真正落地。现在窗口聚合由 Rust `WindowAggregator` 从基础 bar 直接完成，窗口 bar 不进 feed、不参与撮合；`get_history(count, symbol, field, freq=)`/`get_history_multi(...)`、`register_incremental_indicator(..., freq=)`、`current_window(symbol, freq)` 均可读取已订阅的窗口周期；`Bar` 新增 `freq` 字段标注其所属周期。窗口闭合分两种口径：基础周期已知（`run_backtest(freq=)` 或实盘/replay 网关声明 `metadata["freq"]`）时零延迟闭合，未知时晚一根基础 bar 闭合并打一次性 `WARNING`。日线窗口的标签取**当日最后一根基础 bar**（与 `BarGenerator` 的"次日零点" pandas 口径刻意不同，两条路径不能混用同一时间戳假设）。同一周期、标的范围重叠但 `session_windows` 不一致的订阅在引擎配置阶段抛 `ValueError`。`get_history`/`get_history_multi` 在同一 symbol 同时存在多条历史序列（如 bar+tick、或多个窗口周期）且未显式指定 `freq` 时，报错文案改为"同时存在多条历史序列"以覆盖窗口场景。checkpoint 新增 `history_window_series` 标记；用旧版本存档 `run_from_checkpoint` 时会告警提示窗口序列特征缺失。**取舍与限制**：`freq` 仅支持整数分钟/小时与 `1d`，不支持秒级/周/月周期；`extra` 字段不参与窗口聚合；窗口 bar 从不进入撮合（仍需在基础行情回调里下单）；CTP 网关合成 bar 默认打区间起点戳，多周期聚合需要同时开启 `emit_ticks` 与 `emit_bars` 才能拿到对齐的结束戳；会话结束 flush 尾部未闭合窗口后若续跑 checkpoint，尾部区间会重新形成一根同标签窗口（历史里出现两根同标签 bar，是已知且刻意保留的行为）。详见 [多周期策略：三条路径](docs/zh/advanced/multi_timeframe_feed_api.md)、示例 `examples/14_multi_frequency.py`（回测）与 `examples/71_native_multi_timeframe_live.py`（实盘/replay）。
- **`akquant.chart` 新增 `to_d3kline_options()` / `to_raw_panes()`：指标定义与点位到 d3Kline `IndicatorOption` 的转换，作为回测服务与实盘服务共用的单一实现**。此前 backtest_server3.0 与 live_server 各自维护了一份语义必须一致的转换代码（前端用同一套渲染逻辑消费两边数据），任何一边漂移都会让前端收到结构不一致的指标。现在两个服务都改为 `from akquant.chart import to_d3kline_options`，契约只有一个出处。
  这是 AKQuant 面向一个**具体前端**的适配层，与 `indicator_stream` 产出"前端友好消息"同一性质，不改变"指标数据生产者不耦合前端"的定位——`to_raw_panes()` 同时保留 akquant 原生语义供其它消费方使用。输入刻意用 `Mapping[str, Any]` 而非 pydantic 模型：两个消费方一个传 sqlite Row 转的裸 dict、一个传 `model_dump()`，最低公分母是 Mapping；缺失字段按契约默认值处理（`pane=0`、`render_type="line"`），`pane` 可为字符串（sqlite/JSON 常见）。
  五条刻意为之的转换规则均有测试钉住：同一 pane 的多个指标打包成**一个** option（缓解前端 `MAX_SUB_INDICATORS=3` 的静默丢弃）；主图不带 `style.height`（避免挤压价格图）；无颜色时**省略整个 `style` 字段**而非传 `null`（前端 `_mergeIndicator` 用 `...s.style` 合并，`null` 会覆盖默认色导致无色）；`render_type` 七值降级到 d3Kline 的 `line|bar` 且降级时保留原值；series `name` 用 `indicator_key` 而非展示名（前端以 name 做 merge 身份）。新增 `tests/test_chart_d3kline.py` 16 条。

### Fixed
- **纯减仓卖单的手续费不再要求现金预付，费用从成交款净额中抵扣（`__engine_rule_version__` 升至 1.5.5，issue #400）**：满仓策略在现金趋零后，所有卖单被 `Risk: Insufficient margin` 拒绝——实测 100,100 元账户以 10 元买入 10,000 股后余现金 68 元，全量卖出费用合计 132 元，卖单提交即被拒（`Required: 132.00000, Available: 67.9932`）。后果是**账户彻底冻结**：卖不出去 ⇒ 没有资金回款 ⇒ 后续调仓全部失效。这与真实 A 股规则相悖：卖出的佣金、印花税、过户费都从成交款净额中扣除，卖出永远不需要预先持有现金。
  报告归因为"手续费被计入成交前现金需求"，但根因在一层之下：`required = margin_delta + commission` 中的 `margin_delta` 在算出后被 **`.max(0)` 夹断**，把减仓**释放**的保证金/现金整个丢掉，于是纯减仓单的资金需求退化成"裸手续费"，再去和**成交前**的可用资金比较。三处夹断分别位于 `risk/common.rs::stock_margin_delta`（两融股票/基金路径）、`risk/common.rs::calc_required_margin_delta`（现金账户路径）与 `execution/simulated.rs` 的 `margin_required`（成交时闸门）。因此修法不是"给减仓豁免手续费"，而是**不夹断增量、只夹断最终和**：内层返回带符号的增量（减仓为负），外层取 `(margin_delta + commission).max(0)`。现金账户股票的占用保证金恰等于名义额，该增量天然就是现金流，**买入侧的验资数值一分不变**。
  提交闸门与成交闸门是**两道彼此独立**的检查，必须同步修改：实测只修 `risk/common.rs` 时，拒单会原地转移到撮合器（`Risk: Insufficient margin at execution`）。
  同时修掉一个**独立的、更容易撞上的缺陷**：成交闸门的判定新增 `total_required > 0` 前置条件。可用资金允许为负（两融账户水下），此前任何**零成本订单**都满足 `required > free_margin`——包括此时唯一的自救手段减仓卖单——被以 `Required: 0, Available: -19943` 这种自相矛盾的理由**永久**拒绝。该场景与手续费无关，且所有费率取库默认值 0 即可复现。
  **豁免的边界刻意不放宽**：语义是"费用从成交款净额中扣除"，而非"平仓一律放过"。卖出所得盖不住费用时（如持 100 股 0.01 元的股票，所得 1 元而最低佣金 5 元），`required` 仍为正值并照常验资——放过它等于让现金透支，而只有 `check_cash=False` 才允许透支（#280）。另有两点保持原状：卖出超过持仓的订单仍是**全单拒绝**而非拆成"减仓部分放过 + 反向开仓部分验资"（现金账户由 `StockAvailablePositionRule` 兜住，不会裸空）；`risk/manager.rs` 的提交时自动缩量仍为买入侧独有。
  Golden 四个基线**数值零变化**，即本次改动未波及既有的期货、期权、撤单与 T+1 路径。新增 5 个 Python 端到端测试（主场景成交、水下账户减仓成交、费用超所得仍拒、买入侧仍拒、现金账户不裸空）与 3 个 Rust 单测（现金账户与两融账户两条 margin 路径各一，外加费用超所得的拒单护栏）。四处回退验证均确认测试非恒真：恢复 `common.rs` 夹断、恢复 `simulated.rs` 夹断、去掉 `total_required > 0`、以及"卖单一律放过"的过度修复，各自都被对应测试抓出失败。
- **指标事件流补齐 `timestamp_ms`，三个消费出口的字段口径重新一致（`STREAM_SCHEMA_VERSION` 升至 `1.2`）**：`record_indicator` 的契约是同一次调用在三个出口——stream 事件、`indicator_df()` DataFrame、`export_indicators()` JSON/parquet——字段与编码保持一致。采集层四个发射点（回测 `indicator_recording.py` 的 point/snapshot、实盘 `live/_stream_sink.py` 的 point/snapshot）**都已填** `timestamp_ms`，但桥接函数 `to_indicator_message()` 的两个分支在组装消息时**双双漏掉了这个字段**，只透出纳秒 `timestamp`。于是 DataFrame 与 export 两个出口有毫秒、stream 出口没有，契约在流式路径上是破的。
  影响面正落在这个字段存在的唯一理由上：`timestamp_ms` 就是为"前端图表库直接可用、无需换算单位"而加的，而需要它的恰恰是 stream 这条实时路径（批量路径读 DataFrame 本来就有）。因此每个消费 WebSocket / SSE 指标流的前端都得自己写一次 `// 1_000_000`，而这正是该字段想消除的样板代码；纳秒值在 JavaScript 里还超出 `Number.MAX_SAFE_INTEGER`，换算前后都有精度隐患。
  修法是在 point 与 snapshot 两个分支各透出 `timestamp_ms`，并对**只带纳秒的 payload 自动派生**而不是填 0：早期版本抓下来的事件、以及第三方 `IndicatorSink` 实现都可能只填 `timestamp`，派生口径与 `BacktestResult._indicator_points_df` 给历史 payload 兜底的 `fillna(timestamp // 1_000_000)` 完全一致。payload 里有显式值时以显式值为准。snapshot 的 `items[]` 内**不重复**该字段——一个 snapshot 内所有 item 共享同一时刻，snapshot 级别给一次即可。
  `STREAM_SCHEMA_VERSION` 按既有约定升 MINOR（`1.1` → `1.2`，与 `fill.position_effect` 那次同类）：前端靠信封里的 `schema_version` 协商可选字段，不升版则无法判断 `timestamp_ms` 是否该存在。纯新增字段、向后兼容，旧消费者继续读纳秒 `timestamp` 即可，无需改动。
  新增 4 个回归测试：回测流的 point/snapshot 均带该字段且等于 `timestamp // 1_000_000`、旧 payload 能派生、显式值优先于派生、schema 版本不低于 `1.2`。前三个均已确认在修复前复现失败（`KeyError: 'timestamp_ms'`），非恒真断言。另用 `run_live(broker="replay", trading_mode="paper")` 实跑实盘路径，确认实盘桥接消息同样带该字段、且与回测同一批 bar 的取值一致。
- **回测结果确定性修复：相同数据不同 symbol 顺序现在产生相同的回测结果（issue #211）**：当以 `Dict[str, DataFrame]` 形式传入 `data_map` 时，不同的标的遍历顺序会导致相同时间戳的 bar 以不同顺序进入引擎，虽然按时间戳排序是稳定的（保持插入顺序），但相同时间戳的不同标的 bar 的处理顺序不同，在有资金/持仓约束时可能导致不同的撮合结果和指标。修复方式是在 `BarColumns::sort_by_timestamp()` 和 `SimulatedDataClient::sort()` 中增加**二级排序键（symbol 字典序）**：时间戳相等时按 symbol 排序，确保回测结果的完全确定性。此修复确保了：① 无论 `data_map` 中 key 的顺序如何，相同数据总是产生完全相同的回测指标（`total_return`、`sharpe_ratio`、`max_drawdown` 等）；② 成交记录的数量和内容完全一致；③ 不影响单标的回测或已按 symbol 排序的多标的数据。
- **T+1 下 `NextOpen` 卖单不再按下单时刻校验可用持仓，改为按实际成交时刻（`__engine_rule_version__` 升至 1.5.4，issue #391）**：`t_plus_one=True` + 默认 `NextOpen` 成交策略下，在 `on_cross_section`（当根 bar 收盘时刻）提交的卖单会在**下一根 bar 开盘**成交，但可用持仓风控读的是**下单时刻**的账户快照。若卖的是前一交易日买入的持仓，该快照里它仍被 T+1 锁定（`Available: 0`），卖单当场被拒——尽管等到它真正成交的次日开盘，日终结算早已把这笔持仓解禁。这也与真实 A 股规则相悖：T 日收盘后为 T+1 交易日挂的卖单，对 T 日买入的股票是合法委托。
  影响面不是边缘场景而是**整条日频调仓链路**：`on_cross_section` + `rebalance_weights` / `rebalance_to_topn` 只要有换手，就会有大量标的只持有一天，每个这样的标的在卖出时都被拒；卖出腿被拒 ⇒ 没有资金回款 ⇒ 配对的买入腿紧接着以 `Insufficient margin` 被拒，组合直接无法调仓。实测复现脚本里 `t_plus_one=True` 产生 2 笔拒单（1 卖 + 1 连锁买），`t_plus_one=False` 则 0 笔——这个"关掉 T+1 就好了"的现象正是问题被发现的方式。
  修法是把该规则的**校验时点**对齐到成交时点，而不是放宽规则：`RiskRule` 新增 `defer_for_delayed_execution()`，`StockAvailablePositionRule` 声明选入；提交时若订单是**股票/基金的卖单**且成交策略为延迟撮合（`bar_offset >= 1`），跳过提交时校验，改由 `execution::simulated` 在撮合时按成交时点的可用持仓复查。撮合侧维护一份 slice 内逐笔推进的 `projected_available_positions`，**同一 slice 内的多笔卖单会累计扣减**，因此延后校验不会退化成"不校验"——裸卖（从未买入）与累积超卖（一份持仓卖两次）都仍会被拒，只是拒单时点从当根收盘挪到次日开盘。
  **三处边界刻意不放宽**：① `bar_offset == 0`（`CurrentClose` 等同周期成交）提交即成交、中间没有结算，仍按下单时刻校验，日内 T+0 转卖照旧被拒；② 买单不查可用持仓，不进延后路径；③ **实盘不延后**——柜台在报单时就要校验，且实盘没有模拟撮合器来复查，故延后开关仅由回测通道（`!execution_model.is_live()`）开启，公开的 `RiskManager.check_and_adjust` 保持提交时校验语义不变。
  **一处行为变更需注意**：受影响卖单的拒单时点后移一根 bar，`on_reject` 回调因此更晚触发，拒单原因文案也从 `Insufficient available position for X. Available: ...` 变为带 `at execution` 标记的 `Insufficient available position for X at execution. Available: ...`——按原文案做字符串匹配的策略需同步调整。
  Golden 基线 `stock_t1` 相应更新：该用例原有 2 笔拒单中，**「01-02 挂单 / 01-03 成交」与「01-04 挂单 / 01-05 成交」两笔转为成交**（持仓在成交时点确已解禁），而策略注释明确期望失败的那笔**日内 T+0 转卖仍为拒单**——关键不变量未被破坏。另外三个基线（`futures_margin` / `option_basic` / `order_cancel`）仅版本元数据变化，`total_commission` / `net_pnl` / `end_market_value` 全部数值不变，即本次改动未波及期货、期权与撤单路径。新增 4 个 Python 回归测试（调仓不再被拒、裸卖仍拒、累积超卖仍拒、同周期策略仍在提交时拒）与 4 个 Rust 单测（公开 API 保持提交时校验、延后路径放行、同周期不延后、买单不延后）；前三个 Python 测试均已用"改坏实现"验证过可复现失败，非恒真断言。
- **`daily_returns` 不再给非交易日补出 0.0 伪收益，Python 侧口径与 Rust `metrics` 对齐（`__engine_rule_version__` 升至 1.5.3）**：日频收益此前用 `resample("D").last().ffill()`，把周末与节假日也补成一个权益点，`pct_change()` 后产生大量 0.0 的**伪收益**。实测一年期日线回测：262 个交易日被拉成 366 个点，其中 **28.7% 是人造零**，年化波动率从 0.194 稀释到 0.164、Sharpe 从 0.662 掉到 0.560（**偏差 15.5%**）。
  这不是"少数场景的精度问题"，而是**同一份回测里存在两个互相矛盾的 Sharpe**：Rust 侧 `src/analysis/result.rs::calculate` 用 `BTreeMap<NaiveDate, _>` 按实际出现的本地自然日聚合权益，非交易日根本不进 map、从来没有伪零，所以 `metrics.sharpe_ratio` 一直是对的；而 HTML 报告里的滚动 Sharpe、收益率分布图、QuantStats 报告全部走 Python 的 `daily_returns`，读到的是被稀释的那一套。报告顶部摘要卡（读 `metrics`）与报告体内的图（读 `daily_returns`）因此**此前就对不上**，本次修改是消除这个既存分歧，不是引入新口径。
  同时修正另外三处相同写法：`build_daily_returns_from_equity()`（喂 HTML 报告全部收益图与结构化基准分析）、`MergedResult.daily_returns`（该文件 `_recompute_metrics` 早已按 `dropna` 对齐 Rust，同文件内自相矛盾）、`plot_dashboard` 的月度热力图（仅影响外观，月度值因连乘 `(1+x).prod()` 不受影响），以及 `examples/01_quickstart.py` 里演示"Manual vs Rust"对比的手算波动率——该示例此前恰好在教一个比 Rust 低 15% 的错误数字。
  **两项行为变更需注意**：一是首日不再产生收益点（对齐 Rust 侧从第二日开始的循环），因此序列长度为「交易日数 − 1」，`benchmark_analysis()` 的 `meta.aligned_points`、`meta.start_date` 与 `series[0].date` 都会相应后移一格；二是只含单个交易日的回测，`daily_returns` 从「1 个值为 0.0 的点」变为**空序列**（下游 `plot_*` / `to_quantstats` / `build_benchmark_analysis` 均有 empty 守卫，不会报错，退化为"暂无数据"）。`plot_rolling_metrics` 的 126 窗口从此覆盖真实的约 6 个月交易日，与其文档声明一致。
  Golden 基线零影响（其中 `sharpe_ratio` 取自 Rust `metrics`，不经由本序列）。新增两个回归测试锁定口径：一个用跨周末的 bar 序列断言周末不进索引且点数为交易日数 − 1，另一个直接断言由 `daily_returns` 手算的 Sharpe 与 `metrics.sharpe_ratio` 数值一致（回退实现可复现失败：旧口径 2.050 vs Rust 2.620）。

### Added
- **`run_live()` 新增 `session_tag=` 参数，支持多任务交易同一标的时的委托回报隔离**：0824 反馈第 1 点——平台多个任务交易**同一标的**时，各任务此前会收到彼此的 `on_order`/`on_trade`/`on_execution_report` 推送（v0.3.50 已解决「交易不同标的」的隔离，同标的这条此前判定为「需柜台在推送帧补任务标识才能解决」，该判定是错的）。条件其实已经具备：本框架生成的 `client_order_id` 格式是 `{broker}-{session_tag}-{run_salt}{seq}`，`session_tag` 默认随机 8 位 hex；中间件推送帧本就带 `client_order_id` 回传——比对前缀即可判定归属，**不需要改中间件**。传入 `session_tag`（推荐传平台任务 ID）后替代随机值作为前缀段，且**同时启用严格拒绝**：前缀不匹配的推送会被主动丢弃，计入新的 `foreign_task` 计数（与既有的 `foreign_symbol` 分开计，见下方 Changed）。校验 fail-fast：只允许 `[A-Za-z0-9_]`、长度 ≤ 32、不能含 `-`（它是 `client_order_id` 的字段分隔符），违反直接 `raise ValueError` 并给出可照抄的正确写法，不做静默归一化改写。
  序号段（`{run_salt}{seq}`）仍每次 `run_live` 独立生成 4 位随机盐：固定 `session_tag` 会让前缀跨重启保持稳定（这正是隔离要的），但序号本身每次运行都从 0 起——若序号段不带盐，重启后第一笔单会生成与上一轮完全相同的 `client_order_id`，一是与柜台里同名的历史委托撞号（把 `client_order_id` 当幂等键的柜台直接拒单，实测中间件返回 409 Conflict），二是若上一轮该 id 仍在本地映射里指向一笔非终态挂单，本地去重判定会直接拒绝提交、单据根本到不了柜台。加盐后前缀识别、跨重启认旧单、序号唯一性三者不再互斥。
  自定义 broker 要支持该能力，必须在推送帧里**原样回传** `client_order_id`（不截断、不改写字符），详见 `docs/zh/advanced/adding_a_broker.md`「委托回报的标的过滤」一节；**内置的 `ctp` broker 不满足这个前提**——其 `client_order_id` 是本地 `order_ref` 反查出来的，不会发给柜台，外来单推回来时该字段恒为空，因此严格拒绝对 `ctp` 实际是空操作（不会报错，也不会拒绝任何外来单），传了 `session_tag` 也不会产生隔离效果，务必据此设定预期。
- **新增 `examples/70_csv_multi_symbol_import_demo.py`：从 CSV 文件导入多品种数据的回测示例**。补的是平台测试反馈里「品种通过文件导入需要补充示例」这一缺口——`docs/zh/guide/data.md` 早有「从 CSV 加载」的文字说明，但 `examples/` 73 个脚本里此前零个覆盖文件导入这条链路，尤其缺平台实际在用的那个固定 7 列格式（`date`/`symbol`/`open`/`high`/`low`/`close`/`volume`，`symbol` 去后缀纯数字、`date` 为按东八区解析后再去时区的 naive datetime、多标的 `pd.concat` 成一张表后 `run_backtest(symbols=[...])` 显式传白名单）。示例自带临时 CSV（跑完清理），覆盖读文件到回测的完整链路，并记录了一个实测坑：`pd.read_csv` 对纯数字 `symbol` 列（如 `"002202"`）默认推断成 `int64` 会丢前导 0，须显式 `dtype={"symbol": str}`。`docs/zh/guide/data.md`「2.1 从 CSV 加载」与 `examples/README.md` 已同步登记指向该示例。
- **成交事件流新增 `position_effect`（开平仓标志），前端可以区分开仓与平仓箭头**：`to_trade_message()` 产出的 `fill` 此前只有 `side`（buy/sell），拿不到开平语义 —— 前端只能画统一的买卖箭头，画不出「开仓 / 平仓」的区别（实测反馈是「开仓并没有画箭头」）。数据其实两侧都已就绪：回测侧 Rust `Trade` 结构本来就带 `position_effect`，实盘侧 `UnifiedTrade.position_effect` 也早有（middleware 已填真实值），缺的只是流出口没把它透出来。现在补上，取值是与下单入参**同一套**规范词：`auto` / `open` / `close` / `close_today` / `close_yesterday`。
  两侧词表统一小写。回测侧走 `PositionEffect::as_canonical_str()` 而**不是** `format!("{:?}").to_lowercase()`：后者会把 `CloseToday` 粘连成 `closetoday`，而入参与全仓其余口径都是 `close_today`，按规范词筛选会静默匹配不到（`src/model/types.rs` 里对这个写法有专门的警告注释）。实盘侧出口保留一次小写归一，兜住 middleware 字符串路径。老 broker 不填该字段时落 `auto`。`STREAM_SCHEMA_VERSION` 同步升到 `1.1`（新增可选字段，向后兼容加法），前端可据此协商识别新字段。
- **实盘会话收尾摘要新增事件丢弃计数与被挡标的名单**：`Dropped (foreign symbol)` / `Dropped (duplicate order)` / `Dropped (foreign task)`，分别对应标的过滤、委托去重、会话标记严格拒绝丢掉的事件数。这些过滤本身按标的点名一次 WARNING 后就降级成 DEBUG，日志里很快看不见 —— 而万一标的匹配出错把**本会话自己的**回报也挡掉了，现象是「下单成功却收不到回调」这种极难排查的形态。计数挂在不会被日志级别关掉的地方，并在 `Dropped (foreign symbol)` 行后**列出被挡掉的标的代码**：三个计数在稳态下都会持续增长（计数点在事件入队处、早于去重，而柜台的全量 sync 返回全账户数据 ⇒ 同一笔委托每轮重复 +1），因此**数值大小不是故障判据**，判据是名单里有没有本任务挂载的标的。计数读取与格式化都做了异常隔离，不会因为一个可观测性字段而拖掉摘要主体（收益率、回撤、成交数）。
- **`UnifiedOrderStatus` 新增 `EXPIRED`，实盘终态口径与回测对齐（`__engine_rule_version__` 升至 1.5.2）**：回测侧 Rust `OrderStatus` 早有 `Expired`（日内单收盘未成、柜台把单判废），`strategy_order_events` 的终态集也一直含它；但实盘侧的 `UnifiedOrderStatus` 只有六个值，柜台报来的 `expired` 无处可落，只能被各 broker 的映射表兜底成 `SUBMITTED`（非终态）。后果不是"少显示一个状态"：该委托会一直出现在 `sync_open_orders()` 的结果里，`BrokerExecution.cancel_all_orders` 每轮恢复周期都对它撤一次，柜台回「委托状态错误不能撤单」，告警刷屏且永不收敛；`get_order()` 读到的也是一张永远活着的单。现在 `expired` 有了终态归属，`live/_payload_utils._TERMINAL_STATUSES`、`broker_event_adapter`（→ `OrderStatus.Expired`）、`create_default_mapper()` 的状态表、以及 ctp/miniqmt/ptrade 三个内置 broker 的 `_is_terminal_status()` 全部对齐同一口径。**自定义 broker 请检查自己的状态映射表**：柜台若有"过期/作废"这类状态，现在应映射到 `UnifiedOrderStatus.EXPIRED` 而不是继续兜底。不产生该状态的 broker 行为完全不变。
- **`docs/zh/advanced/adding_a_broker.md` 新增「委托状态映射：终态与非终态」一节**：列全两类状态的落点，并写明三条踩过的坑——未识别状态要兜底成非终态但**必须记 warning**（静默兜底会让柜台的新终态码值永远卡在挂单表里）；不要用 `status == Filled` 判成交（IOC / 最优五档即成剩撤类委托正常收尾就是 `Cancelled`，成交量在 `filled_quantity` 上）；不要复用 `create_default_mapper()` 的单字符码值（那是 CTP 口径，与恒生《数据词典》1203「委托状态」的数字码完全冲突，`0` 在两边分别是"全部成交"和"未报"）。
- **`run_live()` 新增 `strategy_runtime_config=` / `runtime_config_override=`，与 `run_backtest` 逐字对称（`__engine_rule_version__` 升至 1.5.1）**：`runtime_config` 的五个开关在实盘**本来就生效**——消费点直读 `strategy.runtime_config`，与运行模式无关，所以策略内部写 `self.runtime_config = StrategyRuntimeConfig(...)` 在实盘照常工作。缺的是**从入口统一下发**的能力：回测有 `run_backtest(strategy_runtime_config=...)`，实盘此前零参数，于是「同一份策略代码在两侧用不同口径」做不到——典型场景是回测用 `error_mode="raise"` 让问题尽早暴露、实盘用 `"continue"` 避免单个回调异常中断交易，此前只能改策略代码或在策略里按运行模式写分支。现在配置会下发到主策略**与每个槽位子策略**（对齐回测），冲突检测、`runtime_config_override` 取舍语义与告警去重都与回测共用同一份实现。下发时点刻意排在任何 `on_start` 之前：`runtime_config` 含 `indicator_mode`，它决定指标走增量还是预计算，而指标在 `on_start` 里注册。**不传该参数时行为完全不变**，策略自设值原样保留。与回测的一处差异：实盘入口没有 config 对象参数，因此没有回测那条从 `strategy_config.indicator_mode` 的兜底注入链路，实盘要改 `indicator_mode` 必须显式传 `strategy_runtime_config`。
- **`symbols` 里零数据的标的会发出告警**：白名单内的标的若全程没有任何行情事件（标的代码写错、数据源未覆盖、或所选时间范围内无交易），此前完全静默——回测照常跑完，结果里也看不出区别（`BacktestResult` 没有 `symbols`/`instruments` 属性，`trades_df` 为空时「没成交」与「没数据」无法区分）。现在能枚举输入集合的形态（`DataFrame`、`Dict[str, DataFrame]`、`List[Bar]`/`List[Tick]`）在运行前就逐标的告警；`DataFeed` 对象这种运行前无法枚举的形态由会话结束时的检查兜底；同一标的只报一次（运行前报过的不会在会话末重复报）。用 warning 不用 error：某标的在所选时间范围内确实无交易是合理场景。
- **`on_bar` 与 `on_tick` 可同时触发（回测 + 实盘）**：引擎把 bar 与 tick 拆成两条并列的历史序列，此前二者共用一个缓冲区，tick 以退化 OHLC 写入会把历史 bar 挤出窗口——双流下 `get_history` 会静默返回混入 tick 价的错误序列。回测侧 `run_backtest(data=[Tick, ...], freq="1min")` 在照常投递 tick 的同时把它们聚合成 bar 投给 `on_bar`（`freq` 只在 `data` 为含 `Tick` 的列表时有意义，DataFrame 传 `freq` 会报错而非静默忽略）。实盘侧 klinedata 与 CTP 网关均新增 `emit_ticks` / `emit_bars`（`use_aggregator` 保留为兼容别名，按参数逐个回退——只显式传其一不会静默关掉另一路），双流下合成 bar 打区间结束戳以保证与 tick 混推时时间戳单调不倒退。
- **`get_history` / `get_history_map` / `get_history_multi` / `get_history_df` / `get_rolling_data` 新增 `freq` 参数**：取值 `'tick'` / `'bar'` / `None`。粒度做成参数而非新增 `get_tick_history` 方法，与 `run_backtest(freq=...)` 术语一致，并为将来的多周期（如 `'5min'`）留开取值域。省略 `freq` 时按**当前所处的回调**自动定档（`on_bar` 里取 bar、`on_tick` 里取 tick，见下方「双流下 `on_bar` / `on_tick` 内省略 `freq` 不再报歧义错误」）；行情回调之外的双流场景仍要求显式指定——不静默选一条序列。未识别的 `freq` 取值同样报错，不会兜底成 `'bar'`。纯 bar / 纯 tick 单流下行为不变（`None` 时照旧取该 symbol 唯一存在的那条序列）。
- **新增策略只读属性 `self.freq`：策略终于能知道自己跑在什么周期上**。`run_backtest(freq=)` 此前只用于 tick→bar 聚合、用完即弃，klinedata 网关的 `period` 是纯网关内部参数，从未传给 `run_live` / `StrategyContext` / `Strategy`——策略**没有任何途径**读到数据周期，只能把周期写死在策略代码里或从外部参数重复传一遍。

    ```python
    def on_bar(self, bar):
        if self.freq == "1d":
            ...                      # 日线逻辑
        elif self.freq is None:
            ...                      # 周期未知：显式处理，不要假设
    ```

    取值**统一用回测侧口径**（`"1min"` / `"5min"` / `"1d"`）：klinedata 的 `"M1"` 由网关侧转换后注入，同一个策略在回测与实盘读到的是同一个值，策略代码因此不必按 broker 写兼容分支。回测侧由 `run_backtest(freq=)` 注入，实盘侧由行情网关经 `GatewayBundle.metadata["freq"]` 声明（`broker='replay'` 也支持 `gateway_options={"freq": "1min"}`）。

    **拿不到周期时为 `None`**，常见于：纯 bar 回测未传 `freq`、CTP 等只有逐笔源的网关、trader-only broker（无行情通道）、klinedata 的周线（回测侧 `freq` 只认整数分钟，周线没有对应写法，故声明 `None` 而不是编一个 `"10080min"`）。此时**刻意不从数据推断**——相邻 bar 的时间戳差会被停牌、跨日、午休误导，而一个错误的周期比未知的周期更危险（按周期折年化会静默错一个数量级）。属性只读，写入抛 `AttributeError` 并指向 `run_backtest(freq=)` / `gateway_options={"period": ...}`：数据粒度由数据源决定，允许策略写只会制造「我设了但没生效」的幻觉。
- **新增委托价 tick 对齐工具与股票侧校验开关**。配合下面「股票/基金委托价开始校验 tick 对齐」的行为变更，提供显式对齐手段与逃生开关：

    - `Strategy.round_to_tick(symbol, price, direction)`：按标的的 `tick_size` 对齐委托价，`direction` 取 `"down"`（买入侧保守）/ `"up"`（卖出侧保守）/ `"nearest"`（默认）。底层工具函数为 `akquant.utils.price.round_to_tick(price, tick, direction)`，不依赖策略上下文，可单测直接调用。
    - `ChinaStockConfig.enforce_tick_size`（缺省 `True`）：关掉股票/基金的 tick 校验。与 `ChinaFuturesConfig.enforce_tick_size` 对称。

    ```python
    # 策略内：买入向下取整，卖出向上取整，都不朝不利方向滑价
    price = self.round_to_tick(symbol, raw_price, "down")
    self.buy(symbol, 100, price=price)
    ```

    详见 [tick size 对齐指南](docs/zh/advanced/tick_size_alignment.md)。
- **`orders_df` / `executions_df` 现在导出开平语义**。#361 争的就是 `position_effect`，而这两张最常用的表原先都不导出它，使用者只能自行遍历 `Order` / `Trade` 对象才看得到。现在：

    - `executions_df` 新增 `position_effect`、`timestamp_iso`
    - `orders_df` 新增 `position_effect`、`reduce_only`、`created_at_iso`、`updated_at_iso`

    委托表比成交表更早暴露拆腿结果——`auto` 拆腿在下单时就定了，无需等成交。`reduce_only` 与 `position_effect` 成对：为真时不产生开仓腿，只看 effect 会看不懂为什么少了一条腿。ISO 列是 UTC 归一的稳定字符串，与已本地化的 `timestamp` / `created_at` 并存，便于跨系统对账与导出。

    导出词表与下单**入参同一套**（`auto` / `open` / `close` / `close_today` / `close_yesterday`），可直接用于筛选。这一点是刻意的：若沿用仓库既有的 `format!("{:?}").to_lowercase()` 惯例，`CloseToday` 会导出成 `closetoday`，而 API 接受的是 `close_today`，`df[df.position_effect == "close_today"]` 会**静默匹配不到**。`status` 那类只读列可以这么做，但 `position_effect` 是可回传值，入参与导出必须同词表，故新增 `PositionEffect::as_canonical_str()` 作为唯一词表源。

- `StrategyContext` 新增 `get_closable_position(symbol)` 与 `get_projected_position(symbol)`，分别是「还能平多少」与「仓位将落在哪」两个口径，供开平推断与目标仓位使用（详见 Fixed 中 #361 条目）。同时 `ExecutionBackend` 协议新增这两个方法；协议是公开且 `runtime_checkable` 的，故调用点按名取值、缺失则退回 `get_position()`，第三方自定义后端不会因此崩溃（代价是维持旧行为，需自行实现新方法才能获得修复）。`broker_live` 下这两个方法退回结算仓：柜台挂单快照 `UnifiedOrderSnapshot` 只有 `position_effect` 与 `filled_quantity`，没有 `side` 和 `quantity`，算不出剩余量也判不了方向。

- **实盘 `subscribe()` 现在真正下发到行情网关**。`MarketGateway` 协议一直定义着 `subscribe(symbols)`，各内置网关（`ctp` / `replay` / `miniqmt` / `ptrade`）也都实现了它，但 `LiveRunner` 从不调用——订阅链路只接了一半：`instruments` 进得去，`Strategy.subscribe()` 出不来。此前用户在 `on_start` 里 `subscribe()` 一个标的只会拿到一条 warning。现在 `run_live` 会给主策略与各 slot 策略装上转发器，`subscribe()` 调用即刻把订阅集下发到行情网关。

    下发的是 **`instruments` 与全部 slot 的 `_subscriptions` 的并集**：各网关的 `subscribe()` 是整集替换语义（`self.symbols = list(symbols)`），只下发增量会把其余标的静默退订。转发在 `subscribe()` 发生的当刻进行而非装配期——行情网关先于策略 `on_start` 启动，装配时还不知道策略要订什么。

    没有行情网关的 broker（`market_gateway=None`）不装转发器，`subscribe()` 退回记录 warning（措辞已更新为「该 broker 未提供行情网关」），因为那类 broker 确实无处可下发。回测语义完全不变。

- **行情源与交易源可分开指定**：`create_gateway_bundle` 与 `run_live` 新增 `market_broker` / `trader_broker` 两个可选参数。两种模式二选一——只传 `broker` 时由它同时提供两侧（原语义不变）；同时传 `market_broker` 与 `trader_broker` 时各供一侧，**`broker` 完全不参与构建**。只传其中一个会报错，要求把另一侧也写明：若让 `broker` 兼任缺失的那侧，它就一词双义了（读 `broker='qmf', market_broker='replay'` 必须先知道「qmf 只有交易通道」才能推出 `broker` 在此指交易源）。

    这补齐了两类「单边 broker」的组合——`GatewayBundle` 的 `market_gateway` / `trader_gateway` 本就是两个独立可选字段，`replay` 只有行情（不能下单），而某些券商/柜台插件只有交易通道（收不到任何行情、`current_tick` 恒为 `None`），此前二者无法拼接：

    ```python
    run_live(..., market_broker="replay", trader_broker="my_trade_only_broker")
    ```

    要点：`gateway_options` 同时传给两个 builder；两侧同名时只构建一次（builder 可能连柜台、起线程）；`metadata` 记录 `market_broker` / `trader_broker` 便于排障，且行情侧声明的会话级信息（如 `replay` 的 `bounded_event_total`，`LiveRunner` 据此在事件放完后结束会话）不会因分开指定而丢失；未注册的名字会报错并点名具体参数，而非静默缺失某一侧通道。副产品是「回放行情 + 真实柜台下单」的联调组合现在可行。

    另外，`create_gateway_bundle` 的 `broker` 参数由必填改为可选（分开指定时无需传）。所有既有调用点都以关键字传参，不受影响。

- `get_account()` 账户快照新增 `free_margin` 字段（= `equity - used_margin`），表示真正可用于新开仓的可用保证金，与下单因保证金不足被拒时日志里的 `Available` 口径一致；期货保证金账户下 `cash`（现金余额）通常大于 `free_margin`，股票现金账户下二者相等。同时修正了 `cash` 在文档与 docstring 中「可用资金」的误导性表述，明确其为「现金余额」。
- `BacktestConfig` 新增 `days_per_year`（年化天数因子，默认 252；数字货币 24/7 市场可设 365）与 `risk_free_rate`（年化无风险利率，默认 0.0）两个字段，用于参数化 Sharpe/Sortino/波动率等风险指标的年化口径。`risk_free_rate` 默认 0 不改变任何现有数值。
- **新增内置 broker `replay`：确定性回放行情源**。用于在没有真实柜台、也没有 `openctp-ctp` 等可选依赖的环境下跑通实盘数据通路（`DataFeed` → 引擎 → `on_bar` / `on_tick`），此前这条通路没有任何测试覆盖。行情数据经 `gateway_options` 传入，支持 `list[Bar]`、`list[Tick]` 与 `DataFrame`（DataFrame 走 `normalize.dataframe_to_bars`，多品种需提供 `股票代码` 列，否则退化为单标的）：

    ```python
    run_live(
        strategy_cls=MyStrategy,
        instruments=[...],
        broker="replay",
        trading_mode="paper",
        gateway_options={"bars": bars},   # 或 {"bars": df} / {"ticks": ticks}
    )
    ```

    事件按时间戳升序推送（多品种全局交错——live feed 无法排序，推送顺序即引擎所见顺序），数据放完后会话自行结束，通常无需依赖 `duration`。**限制**：该 broker 只提供行情，`trader_gateway=None`，不模拟撮合成交，因此不能用于 `trading_mode="broker_live"`；并且**不覆盖 timer 语义**——回放数据带历史时间戳，而 live 引擎用墙钟判定 timer 到期，两条时间线错位，`on_timer` / `schedule_daily` 在回放会话中的行为不作保证。`build_replay_bundle` 会在构建时校验每条事件的时间戳为正数（非正时间戳会被引擎静默丢弃，导致声明的事件总数永远达不到、会话挂死），常见诱因是数据源日期列存在 `pd.to_datetime(errors="coerce")` 无法解析的值；若数据本身不受控，仍建议保留 `duration` 作为安全网。`examples/38_live_functional_strategy_demo.py` 已改用该 broker（并显式传入 `duration` 作为安全网），现可离线实跑。
- **`run_backtest` 支持 tick 输入**。`data=` 现接受 `list[Tick]` 与 `list[Bar | Tick]` 混合列表（此前只接受 `list[Bar]`，传 Tick 会在 Rust 层抛 `TypeError`）。纯 tick 回测下 `get_history()` 与**单值**增量指标（SMA/EMA/RSI 等）现在可用——tick 以退化 bar 写入历史（`open=high=low=close=price`），故 `get_history(sym, "close", n)` 返回成交价序列：

    ```python
    run_backtest(data=ticks, strategy=MyStrategy(), symbols=["600000"], ...)
    ```

    **限制**：tick 的 OHLC 恒等，因此需要真实最高/最低价的指标模式（`input_mode` 为 `"hl"` / `"hlc"` / `"ohlc"`，如 ATR、振幅类）在有 bar 来源（混合输入，或配合 `freq` 把 tick 聚合成 bar）时由 bar 驱动正常工作，tick 本身对它们静默跳过；只有当某个标的**全程只有 tick、从未有过任何 bar** 时，才会在会话结束时抛 `StrategyConfigurationError`（`ValueError` 子类）而非静默返回 0。`source` 单值模式（`open`/`high`/`low`/`close` 均映射为成交价，`volume` 为单笔量）与 `close_volume` 模式正常可用。

- **`run_backtest` 新增 `freq` 参数：把 tick 聚合成 bar**。传入后原始 tick 仍照常投递给 `on_tick`，同时额外合成 bar 投递给 `on_bar`，从而拿到完整 OHLC 语义与全部指标（含 ATR 等 H/L 类）：

    ```python
    run_backtest(data=ticks, freq="1min", strategy=MyStrategy(), symbols=["600000"], ...)
    ```

    `freq` 词汇与 `akquant.feed_adapter` 的 `resample(freq=...)` 一致，但聚合走 `BarAggregator`，**只支持整数分钟**（`"1min"` / `"5min"` / `"1h"`）；`"30s"` 之类会抛 `ValueError` 并指向 `feed_adapter.resample`，不会静默取整。**成交量口径**：回测中 `Tick.volume` 是单笔量，适配层显式声明单笔口径（`volume_is_cumulative=False`）并把每笔量原样交给聚合器，由聚合器直接求和，故合成 bar 的成交量等于区间内 tick 量之和、一笔不落。**时间戳口径**：合成 bar 打在**区间结束**（下一区间起点前 1 纳秒）而非区间起点——回测因果顺序要求：合成 bar 与源 tick 会被放进同一个 feed 再按时间戳排序，若打区间起点，bar 会排到形成它的 tick 之前，策略读到的是尚未发生的未来数据。末尾未满周期不产生 bar。`freq` 在数据不含 tick 时抛 `ValueError`（参数无意义）。
- **策略参数可迁移性改善（非破坏性）**：仍在用已废弃的构造函数签名写法（`def __init__(self, fast=10)`）声明参数的策略，现在在**类定义期**就会收到 `UserWarning` 点名参数与迁移路径，不必等到跑回测才发现参数没生效；`run_backtest` / `run_grid_search` 的 `Unknown strategy param(s)` 报错按成因分流——未声明任何内联字段时给出完整迁移写法，键名不匹配时列出该策略可用的字段清单。参数语义未变，内联字段仍是唯一入口。
- **新增 `ListParam`**：补上列表型参数的声明入口。此前 `run_backtest` 的 `symbols` 自动注入要求策略把 `symbols` 声明为参数字段，但 DSL 没有任何能声明 list 的函数，该机制实际不可达。
- **官方示例全部迁移**：`examples/` 下 17 个仍在演示构造函数签名写法的示例已改为内联字段声明（含教材配套 ch05/ch10/ch12）。
- **迁移提醒：`__init__` 搬到 `on_start` 会改变热启动（resume）下的执行次数**。「把派生初始化从 `__init__` 移到 `on_start`」是本次给出的推荐迁移写法，但两者生命周期不同——`__init__` 每个对象只跑一次，`on_start` 每次运行都会跑一次，**包括从快照恢复（resume）**（即 `self.is_restored` 为真时也会调用）。这带来两点实际影响：

    - 构造后立即可读的属性（如 `warmup_period`）迁移后不再能在 `__init__` 期读到，需等 `on_start` 执行完。
    - 更容易踩坑的是**累积状态**——计数器、缓存、已建仓记录等 per-object 状态若直接搬进 `on_start` 顶层，热启动时会被静默重新初始化，破坏跨阶段的连续性。这类初始化请收在 `if not self.is_restored:` 分支内；与运行历史无关的纯重建逻辑（如重新注册指标对象本身）才适合放在 `on_start` 顶层无条件执行。完整用法见 `examples/21_warm_start_demo.py`、`docs/zh/guide/strategy.md` §6.4。

### Changed
- **委托回报的标的过滤新增会话标记判据，优先级高于原有的订单归属/标的判据**：`gateway/broker_event_bridge.py::_accepts_symbol` 之前只有两级（订单归属映射 → 标的白名单），现在前面加了两层，仅作用于 `order`/`trade`/`execution_report` 三类事件（`account` 事件没有 `client_order_id` 概念，不经过该判据，恒由原有逻辑放行）——`client_order_id` 前缀命中本会话 `{broker}-{session_tag}-` 一律放行（即便标的不在挂载列表内，覆盖 `BrokerOrderSink` 经外部信号源直调下单能合法报出挂载集合之外标的的场景），前缀不匹配且**显式传了 `run_live(session_tag=...)`**（严格模式）时主动拒绝，计入独立的 `foreign_task` 计数（与 `foreign_symbol` 分开计：前者是多任务稳态下必然增长的正常工作量，后者异常增长才指向标的配置错误）。**未传 `session_tag` 时严格拒绝完全不生效，但行为并非与升级前逐字一致**——前缀命中本会话时（第 1 层）仍会跳过标的判据直接放行，这在「自己的单 + 订单归属映射已被清理（如已 `pop`）+ 标的不在挂载集」这一具体组合下，会让升级前本会丢弃的回报改为放行；方向上只会让本会话更不容易丢自己的回报（不会更严格），但严格来说不是逐字不变。会话收尾摘要新增一行 `Dropped (foreign task)`；盘中周期性丢弃计数汇总（`_report_dropped_event_counts_if_changed`）的触发条件**不变**，仍只看 `foreign_symbol`，刻意不把 `foreign_task` 纳入，避免重现此前刚修掉的「稳态刷屏」。
- **实盘恢复循环从单一 1 秒节奏拆成三层，不再每秒全量轮询柜台**：原先 heartbeat、`sync_open_orders()`、`sync_today_trades()`、`query_account()` 四个调用共用同一个 1 秒节拍，每轮无条件全跑 —— 挂单存在时就是每秒四次柜台请求，实测反馈是「后端在频繁调用接口」。现在按各自的必要频率分开：**heartbeat 每拍**（便宜，要快速发现断线）、**`query_account` 默认 5 秒**（策略要读 `get_account()`，不能太陈旧）、**两个全量 sync 默认 30 秒兜底**（恢复的本意是断线补齐，平时靠推送）。三档都可由 `gateway_options` 覆盖：`recovery_interval_sec` / `recovery_account_interval_sec` / `recovery_sync_interval_sec` —— 柜台的限流阈值是部署期才知道的外部约束，各家不同，硬编码不合适。越界只**钳制并告警**（约束是 tick ≤ account ≤ sync），非法值（负数、非数字、`nan`、`inf`）回退默认并告警，**都不抛异常**：让运维在启动时吃 `ValueError` 是最差的处理方式。
  两个配套行为：**断线重连成功后本轮立刻跑一次全量 sync**，不等 30 秒兜底 —— 这才是「断线补齐」真正该触发的时机；30 秒那档带 **±10% 抖动**，避免平台并发起多个任务时各自的全量 sync 对齐到同一秒打柜台。触发判断用单调时钟而非取模计数（循环 sleep 有漂移，取模会累积误差，也不受系统时间回拨影响）。**降频只针对重复轮询，没有给非交易时段加闸门** —— 盘后有合法事件（撤单确认、批量拒单、日终结算态变化、隔夜委托状态更新），粗暴挡掉会吞真实回报。
- **`UnifiedOrderSnapshot.timestamp_ns` 现在可以正常填写真实时间**：委托事件的去重键此前含 `timestamp_ns`，于是「插件**不要**给委托快照填真实时间」成了一条靠插件作者自觉遵守的**脆弱约定** —— 柜台的 `update_time` 每帧都变，填进去就等于让去重彻底失效（历史上「盘后还在推 `on_order`」正是这么来的）。现在键不再含该字段（跨轮去重改由状态指纹承担），这条约定随之解除，插件可以照常填真实时间，对订单审计有价值。
- **（破坏性）实盘柜台拒单不再从 `buy()`/`sell()`/`order_target_*` 抛异常**：改为返回空回执并触发
  `on_reject`（与回测口径一致）。原先靠 `try/except` 捕获柜台错误的策略需改用 `on_reject`。
- **（破坏性）`run_backtest(symbols=...)` / `run_from_checkpoint(symbols=...)` 从「注册哪些合约」改为「只跑哪些标的」（`__engine_rule_version__` 升至 1.5.0）**：此前不同数据输入形态对 `symbols` 的处理并不一致——`DataFrame`（含 `symbol` 列）、`Dict[str, DataFrame]`、`DataFeedAdapter` 三种形态本就按 `symbols` 过滤数据；但 `List[Bar]` / `List[Tick]` 与直接传入的 `DataFeed` 对象两种形态完全不过滤，数据里出现的任何标的都会正常触发 `on_bar` / `on_tick`，与传的 `symbols` 无关。这不只是「多算了几笔」——合约注册循环只遍历 `symbols`，于是这两种形态下数据里多出来的标的会带着**默认合约参数**参与撮合：期货乘数按 1 算（真实常为 10~300，持仓市值与权益错出几个数量级）、期货风控被整个跳过。极端情形是把全市场 `List[Bar]` 数据喂给策略而 `symbols` 只列了几个标的，其余标的照样建仓、照样计入统计。现在传了 `symbols` 就只有白名单内的标的进入引擎，五种输入形态行为统一；**不传 `symbols` 时行为完全不变**（沿用「数据即订阅」）。白名单为 `symbols` ∪ `config.instruments` ∪ `__init__` 阶段 `subscribe()` 已订阅的标的。**影响**：传了 `symbols` 的多标的回测结果会变（原先混进来的标的不再参与撮合与统计）。显式传空集合改为报错（那样会得到一个不放行任何标的的空回测，而不是静默退化为不过滤）。实盘不受影响——网关只推送已订阅的标的，「数据即订阅」在实盘天然成立。**迁移提示**：改动前 `symbol`/`symbols` 的签名默认值就是字面量 `"BENCHMARK"`（本仓库个别热启动示例也这么显式写过）。升级后显式传入的值一律按真实过滤条件处理，不再等价于「未传」，且不同数据形态下会向**相反方向**出错——`List[Bar]` / `DataFeed` 形态因数据里没有标的字面量等于 `"BENCHMARK"`，白名单谁都不放行，回测直接空跑（只有一条 WARNING）；`DataFrame` / `Dict[str, DataFrame]` 形态则反而完全不过滤。升级方式：把显式的 `symbols="BENCHMARK"` 直接**删掉（省略该参数）**。
- **（破坏性）传了 `symbols` 后，`on_start` 里 `subscribe()` 白名单外的标的会抛 `ValueError`**：时序上无法自动并入——`Engine::run` 内部先调 `on_start`，而数据加载与 `add_data` 发生在 `run()` 之前，前置过滤执行时 `_subscriptions` 尚为空。且「声明只跑 X，又订阅 Y」本身自相矛盾，报错比静默择一更清晰。迁移：把该标的加进 `symbols`，或去掉这次 `subscribe`。不传 `symbols` 时 `subscribe()` 不受任何约束；实盘的 `subscribe()` 是正常的动态订阅手段，同样不校验。
- **（破坏性）实盘网关 `Tick.volume` 语义改为单笔量，与回测口径对齐**：CTP、klinedata 两个行情网关此前把柜台/上游推的**当日累计成交量**原样塞进 `Tick.volume`，而回测侧 `Tick.volume` 一直是单笔量——同一策略读 `tick.volume`，回测和实盘拿到的量级能差出几个数量级，且是**静默**的，不报错也不告警。现在两个网关都按 symbol 记录上一次累计量并换算成单笔量（差分规则：`delta = 本次累计量 - 上一次累计量`；跨日重置/断线重连导致的负差分退回 `delta = 本次累计量`，因为此时它本身就约等于当日第一笔的单笔量）。**若你此前为了对齐语义已经自行加了「累计量转单笔量」的临时补丁，升级后必须移除，否则会被双重换算。** 分工未变：喂给内部 `BarAggregator`（`freq` 聚合 tick 为 bar 时用到）的仍是原始累计量（其 `volume_is_cumulative=True` 自己会处理），只有网关推给 `on_tick` / `add_tick` 的 `Tick.volume` 改成单笔量。**已知代价**：进程盘中启动时，某 symbol 收到的第一帧无法得知上一次累计量，换算规则记 `delta = 0`（而非误用累计量冒充单笔量），若策略里有「`volume == 0` 即跳过」式的防御逻辑，会连带跳过每个 symbol 的第一笔行情。
- **（破坏性）`freq='tick'` 时 `get_history` 系列的 `field` 限 `price`/`close`/`volume`**：tick 没有 `open`/`high`/`low`，此前请求这些字段会静默返回退化 OHLC（`price` 冒充 `high`），现改为显式抛 `ValueError`。`get_history_df` / `get_rolling_data` 固定取 OHLCV 五字段，故它们在 `freq='tick'` 下必然报错，报错文案会指向 `get_history(freq='tick', field='price')` 取成交价序列。仅影响显式传 `freq='tick'` 的调用；`freq='bar'` 与省略 `freq`（单流场景）不受影响。
- **股票/基金委托价开始校验 tick 对齐（行为变更，`__engine_rule_version__` 升至 1.4.0）**：此前只有期货侧校验最小变动价位，股票/基金的非对齐委托价（如 `tick_size=0.01` 却传 `2.8314`）在回测里会照常成交，到了实盘却被柜台风控拒单（`RISK_PRICE_TICK_INVALID`）——同一笔单回测通过、实盘失败。现在两侧口径统一：

    - **回测**：`StockMatcher` 对非对齐委托价 **reject**（与 `FuturesMatcher` 一致），不是静默取整。
    - **实盘**：`broker_live` 路径在报单前本地校验，报错文案直接给出可用的对齐价与 `round_to_tick` 用法，不必等柜台回一个难解的 400。
    - **作用范围**：仅 `stock` / `fund` 资产类型；标的未登记、拿不到 `tick_size` 或 `tick_size<=0` 时**跳过**校验（柜台自己也会校验，总比让没配 `instruments` 的用户完全下不了单好）。市价单（不传 `price`）不受影响。

    **不是**「悄悄把价格取整」——那会让回测拒单、实盘成交的分裂反向出现一次。需要自动对齐请显式调用 `Strategy.round_to_tick()`；要完全关掉校验用 `ChinaStockConfig(enforce_tick_size=False)`。golden 基线**零漂移**（既有基线用的都是对齐价），但规则版本已 bump，自建基线请重新生成。
- **标的未登记的报错文案给出成因与登记入口**：`get_instrument()` 原先只说 `Instrument config not found for symbol: X`，看不出成因，用户普遍误判为「broker 侧缺该标的配置」（实测反馈即如此），而真实原因几乎总是该标的没进 `run_live(instruments=[...])` / `BacktestConfig(instruments_config=[...])`。现在报错会附上**已登记标的清单**（超过 20 个截断）与登记入口。
- **trader-only broker 无行情时启动阶段给出告警**：`broker='middleware'` / `'qmf'` 这类只有交易通道的 broker 会让 `bundle.market_gateway is None`，于是 `on_bar` / `on_tick` 永不触发、`current_tick` 恒为 `None`。这是预期行为（`run_live` docstring 早已写明），但此前启动阶段完全静默，用户只看到「策略没反应」，无从判断是配置问题还是当时没行情。现在会记录一条 warning，并给出补救办法（`run_live(market_broker='<行情源>', trader_broker='<交易源>')` 的分离写法）。显式配置了 `market_broker` 时不告警。
- **策略参数声明改为内联字段（破坏性）**：策略参数的单一事实来源现在是类体内联字段——直接用 `IntParam` / `FloatParam` / `BoolParam` / `ChoiceParam` / `DateRangeParam` 赋值（如 `fast = IntParam(10, ge=2, le=200)`），经 `self.params.fast` 只读访问；`self.params` 在实例构造期即已校验就绪且 frozen，不支持运行期赋值。
    - **移除**：构造函数签名参数风格（`__init__(self, fast=10): self.fast=fast` 不再作为参数声明入口）、`PARAM_MODEL = XxxParams` 间接层（不再需要单独定义 `ParamModel` 子类）、适配层内部的 `_validate_with_signature` / `_build_signature_schema` 签名回退路径。`get_strategy_param_schema` / `validate_strategy_params` 现在只读取内联字段，不再回退到 `__init__` 签名推断。
    - **行为变更**：`start_time` / `symbols` / `end_time` 现在仅在策略显式声明为对应字段时才会被注入，不再隐式兜底；`strict_strategy_params=True`（默认）下，`param_grid` 或运行期 payload 中的未知键、越界取值（超出 `ge`/`le`、不在 `choices` 内）会直接报错，不再静默忽略；`strict_strategy_params=False` 时未知键会回退到字段默认值构造。
    - **迁移指引**：`def __init__(self, fast=10): self.fast = fast` 改为类体字段 `fast = IntParam(10)`；原先读取 `self.fast` 的地方改为 `self.fast` -> `self.params.fast`；派生初始化（如指标构造）从 `__init__` 移到 `on_start`。示例见 `examples/02_parameter_optimization.py`、`docs/zh/guide/strategy.md` §6.4「参数声明」。
- **策略钩子收敛（破坏性，硬改名/移除，不保留兼容别名）**：(0) **移除 `on_session_start` / `on_session_end`**——调研显示二者近乎零真实用例（无任何真实策略/plugin 使用），且同类框架均不向策略暴露会话级回调；session 概念在引擎内部仍承重，需要按会话（如期货日/夜盘）分支的策略请在 `on_bar` / `on_tick` 内读取 `self.ctx.session`（`TradingSession` 枚举）。连带回滚了为 `on_session_end` 正确时序而加的"会话终定时器"机制。(1) **移除 `on_daily_rebalance`**——它与 `on_before_trading` 同阶段、同"前一交易日信息可见"窗口，属于按用户意图（调仓）而非按触发时刻命名的冗余钩子；调仓逻辑请迁入 `on_before_trading`。(2) **`on_daily_rebalance_after_bar` 更名为 `on_cross_section`**——按语义（当日首个跨标的完整 bar 切片就绪后触发的横截面同周期调仓）命名，避免 `daily` 隐含周/月频钩子家族的伪需求（频率应在回调内用日历判断）、以及旧名过长；触发时机、可见窗口与成交语义不变。函数式入口、`LiveRunner` 与内部 timer payload（Python 与 Rust `src/**` 同步）一并更新。详见 [hooks-rfc.md](https://github.com/akfamily/akquant/blob/512f74eda4645f8039392e89eb99100f2548e4fc/docs/zh/meta/hooks-rfc.md)。
- **`buy`/`sell`/`submit_order` 返回类型变更（破坏性）**：三者现统一返回 `OrderReceipt`（原为 `str` 订单号），回测与实盘（`broker_live`）两种模式返回类型一致；实盘 `submit_order` 此前会将多腿委托（如反手拆分的平仓+开仓、开平分离）收窄为单一 id 字符串，现已修复为返回携带全部腿 id 的完整 `OrderReceipt`。取单个订单 id 用 `receipt.primary`（首腿 broker_order_id，兼容旧用法），取全部腿 id 用 `receipt.order_ids`；`str(receipt)` 取 `group_id`（逻辑委托的客户端订单号），关联成交请用 `trade.group_id` 而非逐个 order_id 比对；新增 `cancel_group(group_id)` 用于一次性撤销一个逻辑委托的全部腿。
- **回测指标口径变更（破坏性）**：Sharpe / Sortino 比率的分子改为「日收益算术均值 × `days_per_year`」做年化，替代原先的 CAGR（复合年化），与 pyfolio/empyrical/quantstats 等主流实现一致，并与分母 `√days_per_year` 的年化口径匹配。升级后历史报告的 Sharpe/Sortino 数值会变化，不可直接与旧版逐值对比；UPI 与 Calmar 仍沿用 CAGR 口径。
- 策略交易日边界回调已硬切改名：`before_trading(trading_date, timestamp)` 更名为 `on_before_trading(trading_date, timestamp)`，`after_trading(trading_date, timestamp)` 更名为 `on_after_trading(trading_date, timestamp)`。
- 旧回调名不再保留兼容别名；升级到当前版本后，若策略仍实现 `before_trading` / `after_trading`，将不会再被框架触发，请同步迁移到新名称。
- 新增 `on_pre_open(event)` 框架回调，用于表达“盘前决策，本次 open 成交”；该回调默认下单语义会自动解析为 `price_basis=open, bar_offset=1, temporal=same_cycle`，不再要求用户自行用 `on_timer` 拼装开盘成交时序。
- 中英文策略指南与 API 参考现已补齐 `on_pre_open` 的语义说明、使用边界、相邻回调对比与示例入口。
- 教材第 5 章与教材目录页现已同步补充完整 `on_xxx` 回调地图、学习路径与相关示例入口，便于用户从教材直接理解各类回调的职责边界，并新增 `on_pre_open` 的推荐用法。
- 示例体系已补充 `examples/50_framework_hooks_demo.py` 与 `examples/51_class_tick_callbacks_demo.py`，分别覆盖框架边界钩子与类风格 `on_tick` 的最小可运行案例。
- 示例体系新增 `examples/52_pre_open_demo.py`，用于演示 `on_pre_open -> on_order/on_trade -> on_bar` 的触发顺序与当日 open 成交语义。
- **策略 API 批量改名与硬删（破坏性，不保留兼容别名）**：0.3.x 期间对 `Strategy` 公开面做了一轮收敛，以下旧名**已从 `Strategy` 移除**，旧调用会直接 `AttributeError`。此前这些变更未记入本文件，特此补齐——从 0.2.x / 0.3.早期升级请按下表逐项迁移。

    | 旧 API | 新 API | 迁移写法 |
    | --- | --- | --- |
    | `get_cash()` | `cash` 属性 | `self.get_cash()` → `self.cash` |
    | `get_portfolio_value()` | `equity` 属性 | `self.get_portfolio_value()` → `self.equity` |
    | `get_positions()` | `positions` 属性 | `self.get_positions()` → `self.positions` |
    | `hold_bar(symbol)` | `get_holding_bars(symbol)` | 仅改名，签名不变 |
    | `order_target_positions(...)` | `rebalance_positions(...)` | 仅改名，签名不变 |
    | `order_target_weights(...)` | `rebalance_weights(...)` | 仅改名，签名不变 |
    | `place_bracket_order(...)` | `place_bracket(...)` | 仅改名，签名不变 |
    | `create_oco_order_group(a, b)` | `place_oco(a, b)` | 仅改名；新版两个入参同时接受订单 id 与 `OrderReceipt` |
    | `register_indicator(name, ind)` | `register_precomputed_indicator(name, ind)` | 旧名本就是该方法的薄别名，去别名后请直接用全名 |
    | `stop_buy(symbol, trigger_price, quantity, price)` | `submit_order(...)` | `submit_order(symbol=..., side="Buy", quantity=..., trigger_price=..., price=...)`；`price=None` 即触发后转市价 |
    | `stop_sell(...)` | `submit_order(...)` | 同上，`side="Sell"` |
    | `buy_all(symbol)` | `order_target_percent(...)` | `order_target_percent(symbol=..., target_percent=1.0)` |

    注：`cash` / `equity` / `positions` 现为**只读属性**（`property`），不能再当方法调用——`self.cash()` 会抛 `TypeError`。执行后端（`strategy.execution`）层的同名方法未改动，自定义 broker 无需跟随调整。
- **回测成交策略从 dict 收敛为 `FillMode` 对象（破坏性）**：`fill_policy` 不再接受 dict，`make_fill_policy()` 已移除（保留为抛 `TypeError` 的报错壳，错误信息内嵌完整迁移映射）；引擎侧 `set_fill_policy(price_basis, bar_offset, temporal)` 重塑为 `set_fill_mode(mode: ExecutionMode, timer_timing: str)`，非法的 `(basis, offset)` 组合在枚举层已不可表达。`get_fill_policy()` 保留不变（checkpoint 反查依赖）。**迁移映射**：

    | 旧 dict | 新 `FillMode` |
    | --- | --- |
    | `{"price_basis": "open"}` | `NextOpen()` |
    | `{"price_basis": "close", "bar_offset": 0}` | `CurrentClose()` |
    | `{"price_basis": "close", "bar_offset": 0, "temporal": "next_event"}` | `CurrentClose(timer_fill_timing="deferred")` |
    | `{"price_basis": "close", "bar_offset": 1}` | `NextClose()` |
    | `{"price_basis": "ohlc4"}` | `NextAverage()` |
    | `{"price_basis": "hl2"}` | `NextHighLowMid()` |
- **`LiveRunner` 从公开 API 移除（破坏性）**：实盘入口统一为 `run_live(...)` 函数门面，与 `run_backtest` 对称。`from akquant import LiveRunner` 会 `ImportError`；原先 `LiveRunner(...).run(cash=..., duration=...)` 的两步用法改为单次 `run_live(..., cash=..., duration=...)` 调用，配置参数一一对应。
- **`add_daily_timer` 已移除，更名为 `schedule_daily`（破坏性，不保留兼容别名）**：定时器注册端统一为 `schedule` / `schedule_daily` / `schedule_weekly` / `schedule_monthly` 家族（回调端 `on_timer` 不变）。升级后旧调用会直接 `AttributeError`。**迁移**：`self.add_daily_timer("14:55:00", "rebalance")` 改为 `self.schedule_daily("14:55:00", "rebalance")`，参数与触发语义完全一致。注意 `schedule_weekly` / `schedule_monthly` 依赖回测交易日历（`_trading_days`），在**实盘**下会记录一条 warning 并被忽略；实盘的周期性任务请用 `schedule_daily` 配合回调内的日历判断。详见 [timer-api-rfc.md](https://github.com/akfamily/akquant/blob/512f74eda4645f8039392e89eb99100f2548e4fc/docs/zh/meta/timer-api-rfc.md)。
- **实盘 `subscribe()` 不再静默无效**：`Strategy.subscribe()` 只把标的写入 `_subscriptions`，而该列表**仅**被回测消费——实盘（`run_live`）的订阅集在会话启动时由 `instruments` 一次性交给行情网关，此后调用 `subscribe()` 不会触达任何网关。此前这一调用完全无声，用户以为订阅成功却收不到行情。现在实盘下调用 `subscribe()` 会记录一条 warning，指明应把该标的加入 `run_live(instruments=[...])`（每个标的只告警一次）。行为本身未变（仍会记录进 `_subscriptions`），回测语义完全不受影响。
- **`supports_short_sell` 在 `broker_live` 下开始真正生效**：该字段此前在实盘下单路径上没有任何消费者（仅服务 `order_target*` 的目标仓位计算），broker 声明了 `False` 也照样把开空单发给柜台，只能等柜台报错。现在 `side=Sell` + `position_effect=open` 会在下单前被本地拒绝。内置 CTP 声明 `True`，不受影响；`ptrade` / `miniqmt` 只声明支持 `auto`，其显式 `open` 早已被 `supported_position_effects` 拦截，行为不变。若自定义 broker 实际支持融券却被拦，请修正其 `get_capabilities()` 中的 `supports_short_sell` 声明。
- **tick 事件开始写入历史缓冲区、并推进增量指标（行为变更）**：此前 `Event::Tick` 只更新当前事件快照，既不进历史也不推进指标，且是**静默**的——不报错也不工作。现在两者都会发生。若既有策略在 tick 路径注册了增量指标并依赖它「不更新」，结果会变。`__engine_rule_version__` 已相应 bump。
- **回测数据列表改为逐元素类型校验（破坏性）**：`run_backtest(data=[...])` 此前只检查首元素类型，`[Bar, "garbage"]` 会漏到 Rust 层抛出难以定位的错误。现在在 Python 层逐元素校验，抛 `TypeError` 并指名位置索引与实际类型；空列表抛 `ValueError`。

### Fixed
- **（实盘）收到 `SIGTERM` 时也会触发 `on_stop`（平台「停止任务」按钮的常见实现）**：`run()` 的 `finally` 此前覆盖三条路径 —— 正常结束、`KeyboardInterrupt`（`Ctrl+C` / `duration` 到点）、异常中止；但全仓零个 `signal.signal` / `atexit`，平台若用 `terminate()` 停任务，进程直接死在默认 `SIGTERM` 处理里，`finally` 根本不执行，`on_stop` 里的撤单/平仓全部落空（0821 起的反馈，此前一直卡在「先问平台是怎么停的」上 —— 那个前置问题其实不必等：注册 handler 对 `SIGTERM` 通用有效，真正无解的只有 `kill -9`）。现在会话主循环期间注册 handler，把 `SIGTERM` 转成 `KeyboardInterrupt`，复用已被 `duration` 与 `Ctrl+C` 验证过的那条收尾路径 —— handler 里**只抛异常**，不跑用户的 `on_stop`（撤单、平仓、打摘要都得在正常栈上跑）。
  三处刻意的边界：① handler **只包主循环**，进入收尾就恢复原 handler —— 收尾期间再来一个 `SIGTERM` 按原行为处理（通常即终止），对齐「再按一次强制退出」的惯例，否则第二个信号会把撤单打断在半路；② 退出时**原样恢复**原 handler，`run_live` 可能被嵌进宿主进程，留着不还就是污染全局状态；③ 非主线程（平台用线程池承载多个任务）`signal.signal` 会抛 `ValueError`，此时只打一条 WARNING 并照常运行 —— 收不到 `SIGTERM` 收尾远好过让任务根本起不来。**仍然覆盖不到** `kill -9`（`SIGKILL`）与 Windows `TerminateProcess`：进程不经用户态代码即被回收，需要调度方改用优雅停止。
- **（实盘）盘中丢弃汇总不再稳态刷屏，也不再把排查引向一个不存在的归一化缺陷**：上面那条盘中汇总（挂在全量 sync 那一档）此前用 `foreign_symbol` 的**计数增量**作触发条件，文案还断言「若配置正确应恒为 0，出现增长请怀疑标的归一化把自己的回报也挡掉了」—— 两处都是错的。该计数的计数点在事件入队处、**早于一切去重**，而柜台的 `sync_open_orders()` / `sync_today_trades()` 返回的是全账户数据 ⇒ 同账户下只要存在非挂载标的的挂单（别的任务、人工下单终端、隔夜挂单），同一笔每轮就 +1；且未传 `session_tag` 时**不启用**严格任务隔离，别的任务的委托不走 `foreign_task` 而是落进 `foreign_symbol`。于是它在默认配置下必然线性增长，日志每 30 秒准时刷一条 —— 与当初要修的「挂单每秒被重复推送」是同形的失败模式（同一个函数里已经为 `duplicate_order` 逐字论证过这一点，却对 `foreign_symbol` 犯了同样的错）；而那句文案会让人去查一个并不存在的缺陷（2026-08-26 平台测试反馈原文就是照抄它在怀疑）。
  现在触发条件改为「**被挡掉的标的集合出现新成员**」，与逐条丢弃日志（首次 WARNING 点名、之后同标的降 DEBUG）同一套防刷屏口径：稳态完全静默，出现新的外来标的才报一条、且只点名新出现的那个。两个累计值退化成日志里的上下文，并明确写出「会随每轮全量 sync 对同一笔委托重复累加，不代表故障；仅当点名的标的**是本任务挂载的标的**时，才说明标的匹配或配置有问题」。`BrokerEventBridge` 新增 `dropped_foreign_symbol_names()` 提供被挡标的名的快照（返回副本，避免调用方的集合运算污染防刷屏状态），会话收尾摘要据此在 `Dropped (foreign symbol)` 行后列出名单。该集合的读写一并纳入事件锁：它现在由 recovery 线程读、行情/推送线程写，无锁复制会在「复制期间另一线程 add」时抛 `Set changed size during iteration`；顺带修掉一处既有竞态 —— 并发下同一标的此前可能各打一条首次 WARNING。
- **`get_history` / `get_history_multi` 对未登记标的不再静默返回全 NaN**：`ctx.history()` 在 Rust 侧 history 缓冲里完全找不到该 symbol 时返回 `None`，此前 Python 侧原样兜成 `np.full(count, np.nan)`，没有任何日志——策略拿到一串 NaN，却完全不知道是标的没订阅/登记错了还是别的原因（0821 平台测试反馈，回测、实盘两侧各报过一次）。现在这条分支(`arr is None`)会记一条 WARNING 并点名该 symbol，提示「通常意味着它没有被登记/订阅（检查 `instruments_config`/`symbols` 配置或标的代码是否写错），而不是数据源当天没数据」；同一 `(symbol, field)` 组合第二次起降为 DEBUG，避免策略每根 bar 都调用 `get_history` 时刷屏（去重集合挂在 strategy 实例上惰性建，与 `gateway/broker_event_bridge.py` 的 `_log_foreign_symbol` 同一套模式）。
  **刻意没有改的分支**：`len(arr) < count`（有数据但不够长）是预热不足的正常语义——函数契约本来就是左侧补 NaN，策略预热期每根 bar 都会触发这条路径，绝不能告警，否则会比原来的静默更糟（回测开头刷屏）。`get_history_df` / `get_rolling_data` / `get_history_map` 均转发自这两个入口，无需单独改。
- **broker recovery 的错误在默认 `compatible` 模式下不再完全静默**：`BrokerRecovery.handle_error` 此前第一行就是 `if recovery_mode != "strict": return`，而默认 `recovery_mode` 正是 `compatible`——心跳失败、重连失败、`sync_open_orders` / `sync_today_trades` / `query_account` 报错在默认配置下完全不打日志、不通知策略、不发 `recovery_error` observer 事件，柜台已经掉线而用户毫无感知（这也是「账户退出后任务仍显示运行中」这条反馈的一半根因）。现在把 strict 判断下移到既有的 `error_key` 去重之后，插入一条**两种模式都打**的 WARNING（带 `source` 与异常信息，如 `broker_recovery.heartbeat: ConnectionError: ...`），复用现成的去重键（同一错误连续发生只报一次，`run_cycle` 成功收尾会重置、恢复后再犯会再报）。**只补可见性，不改容错语义**：`compatible` 模式依旧不通知策略 `on_error`、不发 observer 事件，即依旧不中断交易；`strict` 模式原有的通知与事件行为不变。日志级别用 WARNING 而非 ERROR——单次 sync 失败下一轮会重试，够不上错误级别。
- **（实盘）修复账户存在挂单时策略每秒被重复推送同一个 `on_order`**：恢复循环每轮都会把柜台的全部未完成委托重新入队，而事件桥的去重集在每次 `drain_events` 后被清空 —— 那层去重只在「同一批」内生效，跨轮完全失效，配合每秒一轮的恢复节奏就成了每秒重推一次。表现是策略回调被同状态的挂单刷屏、订单审计日志每秒一条、接了 `on_broker_event` 的前端也跟着每秒收一次。现在新增**会话级委托状态指纹**（`status` + `filled_quantity` + `avg_fill_price` + `reject_reason`，**刻意不含时间戳** —— 含时间戳的键每次重推都会变、去重必然失效，这是这类缺陷最常见的写法），补上了成交侧早有、委托侧一直缺失的那处不对称。状态一变立刻放行，`New → PartiallyFilled → Filled` 这类真实推进一次都不会被吞；有界 FIFO 上限 50000，终态委托**不移除**（移除后下一轮重放会再推一次）。批内去重（`_event_keys`）保留不动，两层各管一段。
  去重键按 **`事件类型:委托号`** 建立独立命名空间，而不是裸委托号：ctp / miniqmt / ptrade 三个内置 broker 对同一次状态变化是**用同一个 payload 成对派发** `order` 与 `execution_report` 的（`ingest_order_event` 先 `order_callback` 再 `execution_callback`），而两者的四个指纹字段取值逐字相同 —— 共用命名空间会让 `on_execution_report` 被永久吞掉。同批内 `execution_report` 的键也补上了 `filled_quantity`：`UnifiedExecutionReport` 没有单独的「本次成交量」字段，它是区分连续两次部分成交的唯一信息，缺了它两条 `partially_filled` 会被误判成重复。
- **（实盘，破坏性）策略不再收到不属于本会话挂载标的的委托与成交回报**：柜台的 `sync_open_orders()` / `sync_today_trades()` 返回的是**全账户**数据，不限于本会话订阅的标的，此前这些回报会原样派发给策略 —— 策略因此看到别人的委托、`get_order()` 读到不属于自己的单。现在在事件桥入口按 `run_live(instruments=...)` 过滤（`order` / `execution_report` / `trade` 三类；`account` 无标的概念不过滤）。
  判据是两级的：**先认「这单是不是本会话自己报出来的」**（按 `broker_order_id`、再按 `client_order_id` 查会话内的委托映射），命中一律放行；查不到才按标的判。这一层是必需的——外部信号源经 `BrokerOrderSink` 直接下单时不经引擎的合约登记表，可以合法报出 `instruments` 之外的标的；它同时把「判据写错」的后果从「吞掉自己的回报」降级成「多派发一条」。标的比较在订阅集构建与回报比对**两侧都做后缀归一化**（只规整最后一段后缀，期货合约代码里有意义的小写如 `ag2612` 不受影响）：平台用 `000012.sz` 登记、柜台推 `000012.SZ` 是真实存在的写法差异，精确字符串比较会把自己的回报判成外来的并静默丢弃。所有边界一律**放行**（订阅集为空、载荷无 `symbol`、访问器抛异常），吞掉真实回报的代价远大于多派发一条；丢弃会按标的点名一次 WARNING、之后降 DEBUG，并计入会话丢弃计数。
  **仍然无法区分「同标的、不同任务」**：那需要柜台在推送帧里带任务或账户子标识，我们这侧没有可用判据。若同一账户下多个任务交易同一标的，彼此的回报仍会互相可见。
- **修复 `runtime_config` 读取侧默认值与配置类定义漂移**：`StrategyRuntimeConfig` 有五个字段，但读取侧兜底用的是一份**手写的四键字典**，漏了 `indicator_mode`——于是读取侧解析该字段会直接 `KeyError`（当前无调用点命中，故对用户不可见，但新增字段时同样的漏项会再次发生，且下一次可能就是可见的）。根因是这套东西散在三个文件：配置类在 `strategy.py`、写入侧 helper 在 `backtest/engine.py`（与回测毫无关系，只操作策略实例的属性）、读取侧默认值又在 `strategy_framework_hooks.py` 里手写第三份。现在配置类与写入侧统一收进新模块 `akquant/strategy_runtime_config.py`，读取侧默认值改为从 `dataclass` 的 `fields()` 派生，结构上不再可能漂移。`StrategyRuntimeConfig` 由 `akquant` 与 `akquant.strategy` 重新导出，`from akquant import StrategyRuntimeConfig` 等既有写法**不受影响**。
- 修复实盘会话（`run_live` / `LiveRunner.run`）结束时不触发策略 `on_stop` 的问题：三条停止路径（duration 到期、手动中断、异常中止）现在都会补发 `on_stop`，并在断开 broker 通道之前触发；同时补上实盘 slot 子策略此前从未触发的 `on_start`。
- **双流下 `on_bar` / `on_tick` 内省略 `freq` 不再报歧义错误**。tick 序列由引擎**无条件**写入历史缓冲区（`HistoryBuffer::update_tick`，与策略是否覆写 `on_tick` **无关**），因此只要订阅了 tick 流（实盘 `gateway_options={"emit_ticks": True}`、回测 `run_backtest(data=[Tick, ...], freq="1min")`），哪怕策略**只写了 `on_bar`**、从不读 tick，该标的也同时存在 bar 与 tick 两条序列。此前这种情形下 `get_history(...)` 不传 `freq` 会抛 `ValueError: symbol X 同时存在 bar 与 tick 两条历史序列`，实盘直接中止会话——用户被要求在一个「他不知道存在」的维度上做选择，而按单流写法写的策略代码本身毫无问题：

    ```python
    def on_bar(self, bar):                                  # 只有 on_bar
        close = self.get_history(20, bar.symbol, "close")    # 此前在双流下崩掉
    ```

    「双流下必须显式指定」这条规则对**同时挂 `on_bar` 与 `on_tick`** 的策略仍然必要（取哪条确实无从推断），但在 `on_bar` / `on_tick` 回调内部，调用点的意图并无歧义。现按**当前所处的回调**自动定档：`on_bar` 里省略 `freq` 等价于 `freq='bar'`，`on_tick` 里等价于 `freq='tick'`。**行情回调之外**（`on_timer`、`on_before_trading`、用户自建线程等）维持既有的歧义报错——那些位置推断不出该取哪条，不放宽成「全局默认取 bar」。五个历史入口（`get_history` / `get_history_multi` / `get_history_df` / `get_rolling_data` / `get_history_map`）全部覆盖。显式传入的 `freq` 优先，单流场景行为完全不变。字段合法性校验仍按**用户显式传入的** `freq` 判定，不按推断值——否则纯 tick 单流下既有的 `get_history(field='open')` 调用（一直是返回退化 OHLC）会突然开始报错。
- **并行参数优化在 worker 进程死亡时不再挂死，失败组合也不再静默丢失**。`run_grid_search(max_workers>1)`
  原先用 `multiprocessing.Pool.imap`，遇到 worker 进程级死亡（OOM、被 OOM-killer 杀、
  `os._exit`）会**永久挂起**——这是 CPython 的已知缺陷（[bpo-22393](https://bugs.python.org/issue22393)，
  十余年未修），跑几百个组合的网格时表现为「优化跑了几小时没有任何输出也不退出」。
  即便侥幸抛出异常，原代码 `except` 之后迭代器不再产出，**已提交但未取回的任务全部丢失**，
  用户既拿不到结果也不知道丢了多少。

    现改用 `concurrent.futures.ProcessPoolExecutor` + `as_completed` 逐 future 收结果：
    进程死亡会抛 `BrokenExecutor`（标准库刻意的快速失败设计，见
    [bpo-14148](https://bugs.python.org/issue14148)：worker 崩溃后队列与同步对象状态不可信，
    故整池置 broken 而不尝试恢复），该异常被捕获后落成带 `error` 字段的 `OptimizationResult`
    进入结果列表，**每个参数组合都有交代**。

    **注意池语义**：一个 worker 异常终止后整池进入 broken 状态，同批**尚未执行**的任务会一并
    失败（都落 error 列，不丢）。这不是「单任务失败其余照常跑完」——要做到那个需要池重建与
    任务重投。**刻意不做**：调研 QuantConnect LEAN / vnpy / backtrader / backtesting.py /
    PyAlgoTrade 后确认，量化框架**无一**做任务级重试，唯一商业级实现（LEAN）明确选择
    「记录失败、继续、不重试」；且优化场景下 worker 死亡的主因是内存不足，同参数重试大概率
    再次 OOM，只是把一次失败变成 N 次失败加 N 倍耗时。正确应对是调小 `max_workers` 或分批跑，
    而这需要的正是下面那条汇总信息。

    策略级异常（参数越界、数据不足、策略内部报错）的处理**未变**：一直由
    `_run_single_backtest` 内部兜住并落 `error` 列，从来不经过这条路径。
- **参数优化结束时汇总成功/失败数**。此前崩溃信息只逐条打 `logger.error`，几百个组合的网格里
  会被淹没，用户无从判断「崩了 3 个」还是「崩了 200 个」——而这两种情况的应对完全不同。
  现在收尾打一行 `优化完成: 成功 197, 失败 3 (worker 崩溃 3), 共 200 组, 耗时 412.5s`
  （`worker 崩溃 N` 仅在确有崩溃时出现；`db_path` 跳过的历史结果不计入，只反映本轮实跑）。
  失败占比 ≥50% 时追加一条 warning 指向排查方向——个别组合失败是正常的，过半失败几乎总意味着
  策略或数据本身有问题，而不是参数不好。口径对齐 LEAN 的 `_completedBacktest` /
  `_failedBacktest` 分列。单线程（`max_workers=1`）路径同样输出。
- 实盘报单被柜台回绝时不再抛穿策略回调，改为落成 `Rejected` 委托事件 + `order_reject`
  审计（`origin="broker"`）。
- 报单超时/连接断开时不再谎报拒单，改为 `on_error` + `order_submit_unknown` 审计——
  该情形下订单可能已在柜台，谎报拒单会诱导策略重复下单。
- 本地止损单在柜台返回「状态未知」（超时/断连）时不再自动重试。此前每次重试都会生成新的
  client_order_id，柜台无从去重，若报文其实已经到达柜台即造成真实的重复委托；现改为放弃该单并打
  CRITICAL + `on_error(..., "stop_trigger", ...)`。柜台明确拒单仍照旧重试（订单确定不存在）。
- `OrderReceipt` 新增只读字段 `failure`（`None` / `"rejected"` / `"unknown"`），使调用方能区分空回执
  是「无需交易」、「订单确定不存在」还是「状态不可知」。
- 多腿单（平今/平昨、反手）中途失败时保留已成功腿的回执，策略得以撤掉已发出的腿。
- 撤单失败不再抛异常并中断整轮 `cancel_all_orders`，改为逐单隔离 + `order_cancel_failed`
  审计；单笔失败不影响其余单撤销。
- **`instruments_config` 配了却在数据里找不到的标的会告警，不再静默丢弃**：合约快照与撮合层的合约表都按**数据里实际出现的** symbol 建，配置里 symbol 与数据对不上的条目会被完全静默丢弃，该标的回退到默认合约参数。最典型的撞法是数据用去后缀写法（`600487`）而配置写带后缀（`600487.SH`）：实测 `lot_size` 从配置的 100 变回默认 **1.0**（`tick_size` 恰好与股票默认值 0.01 相同，唯一露马脚的就是 `lot_size`），A 股下单数量随之不再整百，而用户以为配置已生效。现在运行前会点名这些标的、说明后果并列出数据里实际出现的标的供比对；冷启动（`run_backtest`）与热启动（`run_from_checkpoint`）共用同一检查。它与既有的三个集合（`filtered_out_symbols` 主动排除 / `symbols` 里有但数据没有 / adapter 泄漏）互不相交——这一条比的是「配置 vs 数据」，与 `symbols` 白名单无关，因此不受是否显式传 `symbols` 影响；`DataFeed` 对象输入无从枚举标的，跳过检查。
- **`on_order` 不再重复推送同一订单的同一状态**：`check_order_events` 每个 bar/tick 事件都会重扫在途与终态订单，而 `_emit_order_callback` 对 `on_order` 是**无条件调用**（`on_reject` 早有 `_framework_rejected_order_ids` 去重，`on_order` 没有等价物）。于是一张单只要还留在 `ctx.recent_rejected_orders` / `ctx.orders` 里，它每一拍都会再触发一次 `on_order`——表现为「回调全量推送」「同一张单跨交易日反复出现，看起来盘后还在推新回报」，写在 `on_order` 里的逻辑会被反复误触发。现在按**状态指纹**去重：键为「订单号 + 状态 + 已成交量 + 成交均价 + 拒单原因」，**刻意不含时间戳**——含 `updated_at` / `timestamp_ns` 的键每次重推都会变、去重完全失效；而只按订单号去重又会把 `New → PartiallyFilled → Filled` 这些真实状态推进整批吞掉。去重缓存有界（FIFO，上限 5 万条，模式与成交侧 `remember_trade_key` 一致），且**不随 checkpoint 落盘**：热启动后宁可把当前订单状态重推一轮，也不要因旧 key 残留而吞掉恢复后的第一次状态通报。
- **实盘会话因错误中止时，收尾摘要不再自称 "Manual Stop"**：策略回调抛异常时 `run_live` 会打 `CRITICAL` + traceback 并停止事件处理（设计如此，实盘不把异常继续上抛），但紧随其后的摘要标题此前硬编码为 `TRADING SUMMARY (Manual Stop)`——一次因故障中止的会话看起来像正常手动停止，而那条 `CRITICAL` 往往已被几十行日志淹没。现在该情形下标题为 `TRADING SUMMARY (ABORTED ON ERROR)`；正常结束与手动中断（含 `duration` 到期）的输出保持不变。
- **回测 DataFrame 的标的列识别改用项目统一的别名表，多标的不再被静默压成单标的**：`run_backtest(data=DataFrame)` 判断"是不是多标的数据"的判据此前是 `if "symbol" in df.columns`，**只认英文列名**。而 **AKShare 的标准输出列名是 `股票代码`**，项目自己的别名表 `schema.COLUMN_ALIASES` 也早已包含 `股票代码` / `symbol` / `code` / `ticker`（`normalize.resolve_columns` 与 `dataframe_to_arrays` 都在用），实盘侧的 `dataframe_to_bars` 更是**只认 `股票代码`**——两侧要求的列名正好相反。于是"从 AKShare 取多标的数据直接丢进 `run_backtest`"这个最自然的用法会被**静默**压成单标的：所有标的的 bar 混进一条时间序列（指标与撮合结果均不正确），`instruments_config` 里按真实标的配置的 `tick_size` / `lot_size` 整体失效，下单真实 symbol 只拿到 `Instrument not found`。

    现在判据改用 `resolve_columns(df)`，识别到的标的列统一重命名为 `symbol` 后走既有多标的路径；`symbol` 列的既有行为完全不变。另外，**未识别到标的列却检测到同一时间戳存在多行**时会打 `WARNING` 点出退化、给出可用的列名清单与替代输入（`Dict[str, DataFrame]` / `list[Bar]`）——同一时间戳多行是多标的被压平的可靠信号，真单标的数据每个时间戳只有一行，因此不会给单标的用法刷屏。三套标的列口径的彻底合并仍在 `docs/zh/meta/columnar-rfc.md` 挂账，此处只收敛回测入口这一条。golden 基线零漂移。
- **`order_target` / `order_target_value` / `order_target_percent` 的取整口径改为与撮合层一致**：下单侧取整此前只读**策略属性** `self.lot_size`（缺省 **1**），而撮合层校验读的是**标的登记值** `Instrument.lot_size`（`execution/common.rs` 对买单校验）。于是登记了 `lot_size=100` 的 A 股标的，`order_target_percent(0.2)` 仍按 1 股取整，算出的非整百数量必然被自己的风控拒掉——`Quantity 19743 is not a multiple of lot size 100`。**实盘尤其无解**：`run_live` 没有 `lot_size` 参数（实盘只接 `Instrument` 对象），除了在策略里手写 `self.lot_size = 100`，没有任何途径让取整逻辑知道登记值。

    现在两处取整（`_target_to_orders` 与 `calculate_max_buy_qty`）共用一个 `_resolve_lot_size()`，优先级为：

    1. 标的**未登记** `lot_size`（拿不到或 `<=0`）→ 用 `self.lot_size`，既有行为不变；
    2. `self.lot_size` 比登记值**更粗且是其整数倍**（如登记 100 而策略想按 200 下单）→ 尊重策略的显式意图（200 的倍数必然也是 100 的倍数，不会被拒）；
    3. 其余情况（含缺省的 1、以及与登记值不成倍数的值）→ 用登记值。

    `lot_size=1` 的标的（美股/加密）不会被凭空取整到整百。golden 基线零漂移（回测路径的 `self.lot_size` 由券商模板灌入，本就是 100）。
- **`Instrument` 构造期把交易所后缀归一化为大写，修复小写后缀导致的三处静默失败**：`Instrument("600028.sh", ...)` 这类写法此前被原样保留，而 `instruments` 是所有下游的**唯一源头**（实盘订阅集来自 `[inst.symbol for inst in instruments]`、标的属性快照字典、Rust 撮合层的合约登记都从它派生）。于是同一个小写会在三个下游各自以毫不相干的面貌炸开，使用者几乎不可能反推到同一个成因：

    - `get_instrument("600028.SH")` 抛 `KeyError`（快照字典的 key 是小写），报错文案会误导使用者以为标的没登记；
    - 实盘订阅集变成小写，而 broker 推送帧反解出的 symbol 恒为大写（如 middleware 的 `instrument_to_symbol`），按标的过滤时精确比较不命中 ⇒ **本任务自己的 order/trade 回报被静默丢弃**（只留一行 debug），表现为「下单成功却收不到回调」；
    - Rust 撮合层按小写登记合约，大写行情下单时查不到 ⇒ 该标的的**所有**订单被拒，`reject_reason` 为 `Instrument not found for 600028.SH`，且因拿不到 `tick_size` / `lot_size`，本地的价格对齐与整手校验一并失效。

    现在在构造期一次性归一化（与既有的 `symbol.trim()` 同属输入清洗），并在改写时打 `WARNING` 点出原值与新值，提示上游统一写法。**只规整最后一个 `.` 之后的后缀，证券代码段原样保留**——上期所/大商所的期货合约代码本身含有意义的小写（`ag2612`、`rb2601`）且柜台大小写敏感，对整个 symbol 取大写会把它改坏；无 `.` 的写法原样返回。已经使用大写后缀的用户零影响（不改写、不告警），golden 基线零漂移。
- **修复热启动省略 `symbols` 时会沿用上一段 checkpoint 里 pickle 残留的白名单的问题**：`Strategy._symbol_whitelist` 是普通实例属性，随策略对象整体 pickle 落盘。若阶段一 `run_backtest(..., symbols=[...])` 传了白名单，阶段二 `run_from_checkpoint(...)` 不再传 `symbols`，引擎层因未显式传入而正确「不过滤」，但策略层的 `_symbol_whitelist` 会通过 pickle 沿用阶段一的旧值——造成「引擎放行、策略层 `subscribe()` 仍按旧白名单拦截」的自相矛盾，且报错文案里的白名单是本次调用根本没传的值。现在改为无条件赋值：显式传了 `symbols` 就写入本次的白名单，没传就显式置 `None` 覆盖掉恢复出来的旧值。
- **修复 `symbols` 传字符串时白名单被按字符拆分的问题**：如 `symbols="600519"` 这种受支持的写法，下发给策略层用于 `subscribe()` 校验的白名单曾直接对未归一的原始参数取 `set(...)`，导致 `set("600519")` 按字符拆成 `{'6','0','0','5','1','9'}`，策略在 `on_start` 里 `subscribe("600519")` 自身标的反而被误判为「白名单外」并抛 `ValueError`。现在改用 `_resolve_effective_symbols` 已归一的标的列表构造白名单，字符串、元组、集合等写法均不受影响。
- **修复 `warmup_period` 在多标的下每个标的只预热约 `N / 标的数` 根的问题（行为变更，会改变多标的回测数值，`__engine_rule_version__` 升至 1.4.1）**：预热门槛此前用的是一个**跨标的的全局** bar 计数器，而历史缓冲区是按标的各自维护的。于是 `warmup_period = 60` 配 3 个标的时，每个标的只攒到 20 根就跨过门槛开始交易，`get_history(60, ...)` 里混入 `nan` 占位，指标用不足的数据计算——且**完全静默**，不报错也不告警。官方示例一律写 `self.warmup_period = self.params.long_window + 1`（指标窗口），而指标是按标的各自计算的，因此这些用法在多标的下全部失效。现在门槛按标的**独立**计数：标的 A 自己攒够 `warmup_period` 根就开始交易，不必等标的 B，`warmup_period` 无需乘以标的数量。**影响**：多标的策略（轮动、横截面、配对）的 `on_bar` 首次触发时间点后移，其后指标数值随之变化，既有回测结果与修复前不再可比——变化本身即修复生效的证据（此前是用不足的数据算出来的）。纯 tick 路径（`on_tick` 从来不受预热门槛约束）不受影响，golden 基线未变化；单标的策略的冷启动回测行为同样不受影响，但按标的计数需要新增 `_symbol_bar_counts` 字段随策略一起落盘——早于该字段存在的旧检查点（单标的与多标的都可能受影响）热启动恢复后，若不做兼容处理会把已经攒够的预热期重新走一遍，即使 Rust 历史缓冲区其实已经完整恢复。现在恢复旧检查点时改为查询实际恢复的历史深度而非从 0 重新计数：预热已攒满的直接放行，存档时真正处于预热期中途的会按剩余量继续预热，新格式检查点不受影响。ML 滚动训练仍按全局 bar 计数触发（`_rolling_step` 针对的是全局模型，语义未变）；但未配置 `validation_config` 时的取模触发在 per-symbol warmup 门槛导致部分 bar 事件被跳过后可能**永久错过**某次训练（而非仅仅延后），已在下方独立条目中修复为阈值语义。

    **收尾补充（会话结束告警）**：per-symbol 计数带来一个新的静默场景——若某标的的累计 bar 数在整个会话内始终不足 `warmup_period`（新上市标的历史太短、长期停牌、数据源对该标的覆盖不全，或 `warmup_period` 设得比该标的可用历史还长），它的 `on_bar` 会全程一次都不触发，策略对它没做任何决策，此前用户毫无提示，只会看到"这个标的怎么一直没信号"。放行逻辑本身没有问题（数据不足就不该拿它决策），问题只在于不可见。现在会话结束时（`_on_stop_internal`）会用 `WARNING`（不抛错，数据不足是常见且合理的情况）点名这类标的、它的累计 bar 数与 `warmup_period`，并给出可操作建议（调小 `warmup_period` 或为该标的补充历史数据）；已经触发过 `on_bar`（哪怕只有一次）的标的不受影响，避免噪音。

    **已知限制**：per-symbol 门槛的 `return` 只挡住了 `on_bar_event` 里的 `analyzer_manager.on_bar`，`on_trade` 路径（`strategy_order_events.py`）不受该门槛约束——预热期内产生的成交回报仍会正常到达 `analyzer_manager.on_trade`。这是修复前已存在的结构性不一致（此前预热期很短，不易暴露；per-symbol 化后某些标的的预热期可能等于其全部历史，不一致更容易被放大）。若自定义 `AnalyzerPlugin`（见 `docs/zh/advanced/analyzer_plugin_spec.md`）按"收到的 `on_bar` 次数"做分母或索引，在多标的 + 预热场景下会偏小，需要自行按标的维护计数，不能假设 bar 数与成交数同步递增。修复这一点需要改动 analyzer 的调度架构，超出本次范围，暂不改行为。
- **修复未配置 `validation_config` 时 ML 滚动训练触发用取模判断、遇到被跳过的 bar 事件会永久丢失一次训练的问题**：`should_trigger_training` 在没有 `validation_config` 的分支此前用 `_bar_count % _rolling_step == 0` 判断是否触发训练，这对"任何一次被跳过的 bar 事件"都不健壮——per-symbol warmup 门槛（见上一条目）会让某个标的在预热完成前的部分 bar 事件不经过训练判断就直接返回；若全局 `_bar_count` 恰好在被跳过的那次到达 `_rolling_step` 的倍数，下一次事件时模值已经错过 0，这次训练**永久丢失**、而非像 `validation_config` 分支那样只是顺延（该分支本就用 `>=` 阈值判断，不受影响）。极端情形下（`_rolling_step` 与预热跳过窗口重合）可导致 `model.fit` 全程一次都不会被调用，回测在没有任何训练过的模型下悄悄跑完全程，不报错也不告警。这不是本次改动引入的新缺陷——旧的全局计数器同样会在跳过窗口内丢失边界重合的触发，只是此前触发概率低很多，per-symbol warmup 生效后跳过窗口变长，缺陷更容易暴露，故一并修复。现在改为阈值语义：新增 `_last_train_bar_count` 状态（初值 0），触发条件为 `_bar_count - _last_train_bar_count >= _rolling_step`，消费触发时推进为当前 `_bar_count`——跳过的 bar 只会让触发顺延到下一根满足条件的 bar，不会丢；没有任何跳过时首次触发时机与取模完全一致。
- 修复 `freq='tick'` 下 `get_history` 系列 `field='price'` 报 `Invalid field` 的问题。`price` 是 tick 唯一的迁移出口（`open`/`high`/`low`/`close` 之外，tick 没有真正的开高低价），Python 侧白名单、报错文案与文档都已把它当作合法字段推荐给用户，但 Rust 侧字段解析只认 OHLCV，导致照文档改的用户反而撞上报错。现在 `price` 在实际取 tick 容器时等价于 `close`（tick 容器里 `close` 存的就是成交价）；bar 容器不受影响。
- 修复纯 tick 回测下 `ClosedTrade.mae` / `mfe` / `max_drawdown_pct` 静默恒为 0 的问题（回归修复）。`mae`/`mfe` 本身就是百分数（相对入场价的百分比），并没有对应的绝对值字段。tick/bar 历史序列拆分后，引擎内部计算这几个指标时仍只读 bar 容器，纯 tick 回测下该容器恒为空，取不到历史后按初值 0 写入成交记录，且不报错——若你此前跑过纯 tick 回测（`run_backtest(data=[Tick, ...])`，未配合 `freq` 聚合出 bar），报告里这几列为 0 很可能是本 bug 所致，并非策略本身盈亏波动为零，建议重新跑一次核对。混合输入（tick + bar 同时存在）与纯 bar 回测不受影响，golden 基线未变化。
- 修复 `run_live(broker="ctp", gateway_options={"emit_ticks": True, "emit_bars": True})` 被静默丢弃、`on_tick` 永不触发的问题。CTP 的 builder 链路（`_build_ctp` → `CTPMarketAdapter`）此前没有转发这两个参数，底层 `CTPMarketGateway` 始终拿到默认值（`emit_ticks=False`），且没有任何报错或告警提示配置未生效。现已补齐转发；逐参数回退、两者都为 `False` 时报错的语义仍由 `CTPMarketGateway` 统一实现，与 klinedata 网关保持同构。
- 修复双流（同一 symbol 同时存在 bar 与 tick 历史）下 ML 自动训练被歧义报错静默吞掉的问题：`on_train_signal` 此前调用不带 `freq` 的 `get_rolling_data()`，双流下撞上"两条历史序列同时存在"的 `ValueError`，被外层 `except Exception` 降级为一行 WARNING 后放过——训练一次都没跑，回测却照常出报告，指标全部来自未训练的模型。现在遇到这个特定的歧义错误会自动退回 `freq='bar'` 重试（ML 训练需要真实 OHLCV，tick 序列没有意义），且该分支单独用 ERROR 级别记录并点破"本次训练窗口已跳过"，与其它训练失败场景的 WARNING 区分开。单流场景行为不变。
- 缓解检查点跨版本恢复时含 tick 数据的策略被静默破坏的问题：tick/bar 历史序列拆分之前的存档里，bar 与 tick 共用同一个历史容器，用当前版本恢复这类旧存档会把整个旧容器当作 bar 序列装载，新写入的 tick 数据落入独立的 `tick_data` 容器——若原策略含 tick 数据，续跑后该 symbol 会同时拥有两条历史序列，取历史时可能报"两条历史序列同时存在"，或改传 `freq='tick'` 后只拿到续跑后的新 tick、历史窗口偏短。不改快照格式（Rust `HistoryBufferSnapshot::tick_data` 已用 `#[serde(default)]` 兼容旧存档，字段缺失与字段为空本身无法区分），改为在 `snapshot_features` 新增 `history_tick_split` 标记：`load_checkpoint` 遇到有 `history_buffer_snapshot` 但缺这个新标记的旧存档时，会发出 `RuntimeWarning` 并记录日志告警，提示重新用当前版本生成检查点。
- 修复同一根 bar 内「先平后开」反手时开平语义标错的问题（#361）。`buy()` / `sell()` 在默认 `position_effect="auto"` 下按**结算持仓**拆开平腿，而结算持仓不含同周期已提交未成交的平仓单——`close_position()` 紧跟 `buy()` 的写法里，第二笔看到的仓位仍是反向的，于是被判成平仓：反手两笔都标 `close`，本该是 `close + open`。做空方向不暴露此问题只是因为 `short()` / `cover()` 把 `position_effect` 硬编码为 `open` / `close`，从不走 auto 推断。

    不止是标签错。落账层（`order_manager`）只看 `side` 无条件加减，所以最终净仓与净值曲线一直是对的（这也是它长期未被发现的原因）；但风控与保证金层按 `position_effect` 投影，那条假 `close` 腿的仓位变化算作 0，**保证金需求为 0**——一笔实质开仓的单子零保证金过闸。同时 `is_reduce_first_order` 会把它排到开仓单之前参与 reduce-first 撮合排序。

    现改为按**可平仓**拆腿：结算持仓扣除在途平仓/减仓单占用（状态取 `New` / `Submitted` / `PartiallyFilled`，按 `quantity - filled_quantity` 折算，并对平仓量封顶）。刻意**不**投影在途开仓单——在途开仓单未必成交，不投影它使拆腿偏向判为开仓，即偏向多预留保证金（安全侧）。此口径与 vn.py `OffsetConverter`、RQAlpha `closable` 一致。`__engine_rule_version__` 相应升至 `1.3.7`。

- 修复 `order_target*` / `close_position()` 在同一根 bar 内重复下单造成超卖的问题（与 #361 同源）。它们同样按结算持仓算差额，先 `close_position()` 再 `order_target_percent()` 会在全平单之外再补一笔同向单——卖出量超过持仓。现改为按**投影持仓**（结算持仓叠加**全部**在途单的预期效果）算差额：目标仓位问的是「仓位最终落在哪」，开仓与平仓在途单都要计入，否则目标不收敛。同一根 bar 内重复调用 `close_position()` 现在是幂等的。

    与 `auto` 拆腿只扣在途平仓单的取舍不同，两者问的问题不同，故分为 `get_closable_position()` 与 `get_projected_position()` 两个口径，共用同一投影核心。

- 修复多策略下同周期跨策略挂单不可见的问题。`ctx.positions` 是账户级全局，但 `active_orders` 在 slot 循环**之前**只快照一次，slot 0 本周期提交的单要到循环体末尾才发给事件管理器，slot 1 因此看不到——两边口径不一致会让开平推断漏掉别的策略的减仓意图。现在 slot 之间累加已提交单（仅多策略时累加，单策略不多付克隆开销）。

- 修复 `examples/textbook/ch07_futures.py` 从不触发反手分支的问题：`warmup_period = 10` 少于 `get_history(count=ma_window + 1)` 要求的 11 根，返回数组首位为 `NaN`，示例又取 `closes[:-1][-10:]` 正好圈入该 `NaN`，均线恒为 `NaN`、比较恒为假、信号永久锁在初值。同时修正期末权益取错 metrics 键的问题：`end_portfolio_value` 从不存在，正确键是 `end_market_value`，原写法有 `if key in index else 0.0` 兜底，故静默打印 `0.00` 而不报错。

- 修复 `executions_df` 的 Python 兜底路径与 Rust 快路径 `side` 列取值不一致的问题：兜底路径用 `str(t.side).lower()` 产出 `orderside.sell`，而快路径产出 `sell`——同一列的值随走哪条路而变。

- 修复 `broker_live` 下 `buy()` / `sell()` 缺省参数不解析的问题：`quantity=None` 原先直接透传到拆腿逻辑并以 `TypeError` 崩掉——等价于 `set_sizer()` 在实盘静默失效；`symbol=None` 原先会把 `None` 送进柜台请求。现按回测同口径解析：`symbol` 取当前 bar/tick，买入量走 `strategy.sizer`，卖出量全平持仓。另外解析后 `quantity <= 0` 时不再向柜台发 0 手单，改为返回空回执（与回测一致）。一处有意偏离：卖出全平在实盘取**可用**持仓而非总持仓，因为 A 股 T+1 下按总量报单会被柜台整单拒绝，取可用量退化为部分卖出。
- 修复 `broker_live` 下 `get_instrument()` / `get_instruments()` / `get_instrument_field()` 对**任何**标的都抛 `KeyError` 的问题：`run_live` 原先从不调用 `_set_instrument_snapshots`，策略侧快照字典恒为空。现由 `LiveRunner` 从传入的 `Instrument` 列表灌入。受实盘入口形态限制，`Instrument` 仅能回读 9 个字段，`option_type` / `strike_price` / `expiry_date` / `underlying_symbol` / `settlement_*` 在实盘快照中为 `None`（回测不受影响，仍由 `InstrumentConfig` 灌入完整字段）。
- 修复 `client_order_id` 跨会话撞号的问题：原格式 `{broker}-coid-{序号}` 的序号每次 `run_live` 从 0 起，重启后第一笔单又是 `...-coid-1`，与柜台里同名历史委托冲突——把 `client_order_id` 当幂等键的柜台会直接拒单（实测中间件返回 409 Conflict）。现格式为 `{broker}-{8 位会话标记}-{会话内序号}`，会话标记每次启动重新生成，跨重启与多进程并行均不撞号。
- 修复 `on_after_trading` 里下 next-open（`bar_offset=1`）单晚一格成交的问题（#324）。它原先在「下一根 bar」到来时才惰性补触发，引擎时钟已越过日界，其中提交的 next-open 单被撮合守卫推迟一格（盘后下单期望次日开盘成交，实际到第三日）。现改为按日终边界定时器在「当日收盘点」的独立事件里触发（早于下一根 bar），使其中提交的次日开盘单落在下一根 bar，而非晚一格。默认（非 precise）与 precise 模式下均已修正；`on_before_trading` 等开始型钩子本就与 `on_bar` 同拍触发，不受影响。`__engine_rule_version__` 相应升至 `1.3.1`。
- 修复 `on_pre_open` 未兑现「本次 open 成交」契约的问题（#324 家族）。其盘前定时器原先排在当日首根 bar 的同一时刻，订单 `created_at` 与该 bar 同拍、被 next-open 守卫拦截，导致实际成交在**下一日 open**（可由 `examples/52_pre_open_demo.py` 复现）。现将盘前定时器排在首根 bar 之前 1ns，使 `on_pre_open` 中下的默认开盘单落在**当日 open**，与文档承诺一致。
- 修复短回测区间下 Sharpe/Sortino 因「分子用 CAGR、分母用日波动 × √252」口径不一致而出现异常巨大值（如期货场景 Sharpe 高达数千万）的问题；改用日收益算术均值年化后数值回归合理量级。
- 修复 `on_timer` / `schedule_daily`（原 `add_daily_timer`）场景下，订单级 `fill_policy={"price_basis":"close","bar_offset":0,"temporal":"same_cycle"}` 未在当日 timer 事件内生效的问题；相关卖单现在会按当日 timer 时间与当日 close 成交，不再延后到下一交易日。
- 修复 framework 内部 `__framework_rebalance__` / `__framework_boundary__` timer 被误参与 same-cycle 撮合与终态统计的问题，避免出现 `+1ns` 的伪成交、partial fill 被过早补满，以及权益曲线尾部多出额外采样点。
- 修复 `on_pre_open` 首个交易日可能因延迟注册 timer 而不触发的问题；相关 framework timer 现会在回测事件循环开始前直接注入引擎，从而保证首日也能按预期开盘语义执行。

- 修复函数式策略（`strategy=on_bar` 入口）无法复用「回调未重写就跳过」快路径，导致回测慢一个数量级的问题。判定函数 `_strategy_overrides_callback` 是**按类**比较的（`type(strategy)` 上的方法 vs 框架基类 `Strategy` 的默认实现），而内部包装器 `FunctionalStrategy` 在类体里**无条件**定义了全部回调转发方法（未提供对应函数时方法体只是 `if self._on_xxx_func is not None` 的空转）——于是 `on_before_trading` / `on_after_trading` / `on_portfolio_update` / `on_pre_open` / `on_cross_section` / `on_timer` 六个钩子一律被判为「已重写」，快路径全线失效。

    后果是引擎为**每根 Bar** 注册并分发整套框架钩子（pre-open / cross-section / time-hooks / portfolio-update），而下游无人消费：1000 根 Bar 的回测里空转分发 3000 次 timer 事件，占总耗时约 2/3。实测第 11 章 12 组合网格搜索：类风格约 1.0 秒，函数式约 11.8 秒（约 13 倍）。回测数值一直是对的（两版结果逐值一致），这也是它长期未被发现的原因。

    现给 `FunctionalStrategy` 加类标记 `_is_functional_wrapper`，判定函数在「该方法正是包装器自身那份」时改看用户是否真的提供了对应回调（`_on_<name>_func is not None`）；子类若二次重写该方法，`method` 不再是包装器那份，仍走原有的通用比较，因此继承 `FunctionalStrategy` 自定义钩子的写法不受影响。用类标记而非 `isinstance` 是为了避开 `strategy_framework_hooks` → `backtest.engine` 的循环导入。

    修复后同一网格搜索降至约 1.6 秒（1.62x），剩余差距是函数式每次回调多一跳 Python 转发的固有成本。**回测数值不变**（golden 基线通过、网格结果与类风格逐值一致），故 `__engine_rule_version__` 不变。

## [0.2.14] - 2026-04-21

### Added
- 新增 `on_expiry` / `on_expiry(ctx, event)` 回调与流式 `expiry` 事件；当引擎实际执行 `expiry_date` 驱动的到期结算或到期移除后，策略与 `run_backtest(..., on_event=...)` 均可收到通知。
- 新增 `examples/49_on_expiry_demo.py`，演示 `on_expiry` 回调、流式 `expiry` 事件以及结算后读取最新持仓状态。

### Changed
- 中英文 API 文档、策略指南、Quickstart、教材与示例总览已补充 `on_expiry` 的能力说明、使用边界与示例入口。

### Fixed
- 修复 `StrategyContext` / `ExpiryEvent` 类型声明错位问题，并同步完善 `BacktestStreamEvent`、函数式策略 `on_expiry` 与相关示例的类型签名，使 `mypy` / `pre-commit` 校验重新通过。

## [0.2.13] - 2026-04-20

### Fixed
- 修复日内调仓时机与行情数据跨符号排序问题，减少多标的同周期调仓时的执行顺序偏差。

## [0.2.12] - 2026-04-20

### Added
- 新增显式滑点策略写法，`run_backtest`、`StrategyConfig`、策略级 `strategy_slippage` 与订单级下单接口现支持 `{"type": "percent"|"fixed"|"ticks"|"zero", "value": ...}`。
- `short()` / `cover()` 现支持 `tag`、`fill_policy`、`slippage` 与 `commission`，与 `buy()` / `sell()` 的下单覆盖能力保持一致。

### Changed
- 期货教材示例与相关中文文档已切换为显式滑点 policy 写法，优先推荐 `percent` / `fixed` / `ticks`，并补充了成交时点与滑点语义的防踩坑说明。
- 内置 `broker_profile` 的滑点模板已迁移到显式 policy 表示，避免继续依赖裸数值语义。

### Deprecated
- 裸 `float` / `int` 形式的 `slippage` 仍保持兼容，但已进入弃用路径；当前会触发 `DeprecationWarning`，且对可疑的大滑点值给出明确提示。

### Fixed
- 为 `ticks` 滑点补充了 `tick_size` 解析与校验逻辑，避免多标的或缺少合约最小变动价位时静默使用错误滑点。

## [0.2.11] - 2026-04-16

### Fixed
- Fixed non-deterministic backtest metrics in multi-symbol runs when bars share the same timestamp.
- Ensured terminal equity/cash/margin snapshots are overwritten with the fully updated portfolio state before final metric calculation.

## [0.2.10] - 2026-04-15

### Added
- `run_backtest` now supports optional `on_event` callback and can emit stream events directly.
- Added `ChinaOptionsConfig` with prefix-level option fee configuration (`fee_by_symbol_prefix`).
- Added Engine API `set_options_fee_rules_by_prefix(symbol_prefix, commission_per_contract)`.
- Added readable time-string properties for `Trade.timestamp`, `Order.created_at`, and `Order.updated_at`.

### Changed
- `run_backtest_stream` is removed; stream scenarios should call `run_backtest(..., on_event=...)`.
- `run_backtest` always uses the unified stream core; runtime rollback flag `_engine_mode` is removed.
- Futures fee Engine API naming is standardized to `set_futures_fee_rules*`; legacy `set_future_fee_rules*` is removed.

## [0.2.9] - 2026-04-15

### Fixed
- Fixed benchmark return series index normalization and improved validation for report generation.

## [0.2.8] - 2026-04-14

### Added
- Added strategy start-time configuration support to the engine.

### Changed
- Improved futures margin risk handling.

## [0.2.7] - 2026-04-09

### Fixed
- Applied conditional open-price optimization according to the configured price-basis policy.

## [0.2.6] - 2026-04-09

### Added
- Added walk-forward model lifecycle management for the ML workflow.
- Added multi-symbol backtesting support and improved backtest window configuration.
- Added dictionary-based multi-symbol input support to the optimization workflow.

### Changed
- Improved rolling-training scheduling in parameter optimization.

## [0.2.5] - 2026-04-08

### Fixed
- Fixed missing `ctx.orders` in order-event callbacks.

## [0.2.4] - 2026-04-07

### Added
- Added same-bar cash reuse for sell-then-buy flows.

### Changed
- Distinguished automatic quantity adjustment from explicitly sized orders.

## [0.2.3] - 2026-04-06

### Fixed
- Fixed cross-category operator conflict detection in the factor-expression parser.

### Changed
- Cleaned up completed migration docs and outdated links.
- Refined examples by removing unused imports and obsolete configuration parameters.

## [0.2.2] - 2026-04-03

### Added
- Added `catalog_path` support for specifying the data directory in backtests.
- Added Top 8 rejected-order reason summaries in backtest output.

## [0.2.1] - 2026-04-02

### Added
- Added order-level execution overrides and strategy-level default execution settings.
- Added `NextClose` execution mode and unified the `symbols` parameter behavior.

### Changed
- Replaced `ExecutionMode` with `ExecutionPolicyCore`.
- Simplified the `price_basis` options under `fill_policy`.
- Updated the execution-semantics documentation and migration guidance.
