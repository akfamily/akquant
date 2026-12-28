# Examples 索引

本文档用于快速浏览 `examples/` 目录中的可执行示例脚本。

## 最短执行路径

- 5 分钟入门: [01_quickstart.py](./01_quickstart.py) -> [17_readme_demo.py](./17_readme_demo.py)
- 页面化参数配置: [02_parameter_optimization.py](./02_parameter_optimization.py) -> 内联参数字段（如 `fast_period = IntParam(...)`）+ `get_strategy_param_schema` + `validate_strategy_params`
- 报告与分析: [11_plot_visualization.py](./11_plot_visualization.py) -> [33_report_and_analysis_outputs.py](./33_report_and_analysis_outputs.py)
- 流式监控: [26_streaming_quickstart.py](./26_streaming_quickstart.py) -> [27_streaming_monitoring_console.py](./27_streaming_monitoring_console.py)
- 实时可视化: [31_streaming_live_console.py](./31_streaming_live_console.py) -> [32_streaming_live_web.py](./32_streaming_live_web.py)
- 高级目标仓位: [strategies/08_target_positions_long_short.py](./strategies/08_target_positions_long_short.py) -> `rebalance_positions` + `get_last_target_positions_plan`

## 基础与能力示例

- [01_quickstart.py](./01_quickstart.py): 多标的快速开始回测。
- [02_parameter_optimization.py](./02_parameter_optimization.py): 参数优化基础示例（含内联参数字段声明、schema 导出、参数校验演示）。
- [03_parameter_optimization_advanced.py](./03_parameter_optimization_advanced.py): 参数优化进阶示例。
- [04_mixed_assets.py](./04_mixed_assets.py): 混合资产回测示例。
- [05_live_trading_ctp.py](./05_live_trading_ctp.py): CTP 实盘接口示例。
- [06_complex_orders.py](./06_complex_orders.py): 复杂订单助手示例（`place_bracket` + 自动 OCO 联动）。
- [07_option_test.py](./07_option_test.py): 期权回测示例。
- [08_event_callbacks.py](./08_event_callbacks.py): 统一事件回调示例（`on_start/on_bar/on_order/on_trade/on_reject/on_timer/on_portfolio_update/on_stop`）。
- [09_ml_framework.py](./09_ml_framework.py): 机器学习框架基础示例。
- [10_ml_walk_forward.py](./10_ml_walk_forward.py): Walk-Forward 训练评估示例。
- [11_plot_visualization.py](./11_plot_visualization.py): 可视化报告生成示例。
- [12_wfo_integrated.py](./12_wfo_integrated.py): WFO 一体化示例。
- [13_quantstats_report.py](./13_quantstats_report.py): QuantStats 报告示例。
- [14_multi_frequency.py](./14_multi_frequency.py): 引擎原生多周期示例，`subscribe_bars("1d")` 由日线窗口驱动 SMA 定趋势、分钟线执行，不再需要伪标的。
- [15_plot_intraday.py](./15_plot_intraday.py): 日内绘图与回测示例。
- [16_adj_returns_signal.py](./16_adj_returns_signal.py): 复权收益信号示例。
- [82_point_in_time_join.py](./82_point_in_time_join.py): 外部数据（情绪分数、公告、评级等）按“可得时间”对齐到 K 线：用 `pandas.merge_asof` 让每根 K 线只匹配它结束之前已采集到的最新记录，与按日期拼接的结果逐行对比，展示后者如何提前用到数据；对齐后的数值列经 `bar.extra` 在策略里读取，缺失保留 `NaN`、实测的 `0` 保留 `0`；合成数据，不联网。
- [17_readme_demo.py](./17_readme_demo.py): README 演示脚本。
- [18_benchmark_multisymbol.py](./18_benchmark_multisymbol.py): 多标的基准对比示例。
- [19_factor_expression.py](./19_factor_expression.py): 因子表达式示例。
- [20_risk_management_demo.py](./20_risk_management_demo.py): 风险管理示例。
- [21_warm_start_demo.py](./21_warm_start_demo.py): 热启动示例。
- [22_strategy_runtime_config_demo.py](./22_strategy_runtime_config_demo.py): 策略运行时配置示例。
- [23_functional_callbacks_demo.py](./23_functional_callbacks_demo.py): 函数式回调示例。
- [24_functional_tick_simulation_demo.py](./24_functional_tick_simulation_demo.py): 函数式 Tick 回调示例。
- [34_multi_strategy_demo.py](./34_multi_strategy_demo.py): 多策略 slot 与策略级风控对照示例。
- [35_custom_broker_registry_demo.py](./35_custom_broker_registry_demo.py): 自定义 Broker 注册与工厂创建示例。
- [36_trailing_orders.py](./36_trailing_orders.py): Trailing Stop/StopLimit 助手示例。
- [37_feed_replay_alignment_demo.py](./37_feed_replay_alignment_demo.py): replay 的 session/global 对齐差异与交易日/全局日线示例。
- [38_live_functional_strategy_demo.py](./38_live_functional_strategy_demo.py): run_live 函数式策略入口示例。
- [39_live_mixed_broker_demo.py](./39_live_mixed_broker_demo.py): 行情源与交易源分开指定（market_broker / trader_broker）示例。
- [39_live_broker_submit_order_demo.py](./39_live_broker_submit_order_demo.py): broker_live 下函数式 submit_order 最小闭环示例。
- [40_functional_multi_slot_risk_demo.py](./40_functional_multi_slot_risk_demo.py): 函数式 + 多策略 slot + 风控限制端到端示例。
- [41_live_multi_slot_orchestration_demo.py](./41_live_multi_slot_orchestration_demo.py): run_live 多策略 slot 编排示例（paper）。
- [42_live_broker_event_audit_demo.py](./42_live_broker_event_audit_demo.py): broker 事件审计与 owner_strategy_id 追踪示例。
- [43_target_weights_rebalance.py](./43_target_weights_rebalance.py): TopN 动态权重调仓示例（横截面动量 + `rebalance_weights`）。
- [44_strategy_source_loader_demo.py](./44_strategy_source_loader_demo.py): strategy_source + strategy_loader 动态加载示例（明文 + 外部解密）。
- [45_talib_indicator_playbook_demo.py](./45_talib_indicator_playbook_demo.py): TA-Lib 指标组合模板示例（趋势跟随 + 均值回归 + 风险过滤，支持 `--data-source synthetic|akshare`）。
- [46_broker_profile_demo.py](./46_broker_profile_demo.py): `broker_profile` 模板注入示例（默认费率/滑点/手数一键生效）。
- [47_margin_liquidation_audit_demo.py](./47_margin_liquidation_audit_demo.py): 信用账户强平审计示例（`margin` 模式 + `liquidation_audit_df` + 报告输出）。
- [48_margin_liquidation_priority_compare.py](./48_margin_liquidation_priority_compare.py): 强平顺序对比示例（`short_first` vs `long_first`）。
- [49_on_expiry_demo.py](./49_on_expiry_demo.py): `on_expiry` 回调与流式 `expiry` 事件最小示例（期货到期结算后通知）。
- [50_framework_hooks_demo.py](./50_framework_hooks_demo.py): `on_before_trading/on_after_trading/on_portfolio_update/on_reject` 框架级钩子最小示例。
- [51_class_tick_callbacks_demo.py](./51_class_tick_callbacks_demo.py): 类风格 `on_tick` 最小示例（含 `on_order/on_trade/on_timer` 相邻回调）。
- [52_pre_open_demo.py](./52_pre_open_demo.py): `on_pre_open` 最小示例，演示“盘前决策，本次 open 成交”的推荐写法。
- [53_timer_to_pre_open_demo.py](./53_timer_to_pre_open_demo.py): “前一交易日更晚的 `on_timer` 准备，下一交易日 `on_pre_open` 执行”的双阶段示例。
- [55_functional_ml_walk_forward.py](./55_functional_ml_walk_forward.py): 函数式 `on_train_signal(ctx)` + Walk-Forward 训练评估示例。
- [56_functional_warm_start_demo.py](./56_functional_warm_start_demo.py): 函数式 `on_resume(ctx)` 热启动续跑最小示例。
- [57_functional_multi_slot_warm_start_demo.py](./57_functional_multi_slot_warm_start_demo.py): 函数式多 slot `on_resume(ctx)` 热启动续跑示例。
- [58_incremental_bootstrap_demo.py](./58_incremental_bootstrap_demo.py): 增量指标“历史预热 + 实时更新”最小示例，演示 `self.I(factory=...)` 与 `warmup_bars`。
- [59_akshare_etf_rotation.py](./59_akshare_etf_rotation.py): AKShare + ETF 轮动最小示例，演示单个拼接后 `DataFrame` 的推荐多标输入方式。
- [60_custom_indicator_demo.py](./60_custom_indicator_demo.py): 自定义指标最小示例，演示 `self.I()` 的三种用法：`PrecomputedIndicator(name, fn)` 向量化预计算、自定义增量对象、以及两者共存于同一策略。
- [70_csv_multi_symbol_import_demo.py](./70_csv_multi_symbol_import_demo.py): 从 CSV 文件导入多品种数据的回测示例，覆盖平台对接的固定 7 列格式（`date`/`symbol`/`open`/`high`/`low`/`close`/`volume`，symbol 去后缀纯数字、date naive 东八区、多标 `concat` 后显式传 `symbols=[...]`）；含 `pd.read_csv` 对纯数字 symbol 丢前导 0 的实测坑。
- [72_declarative_indicators.py](./72_declarative_indicators.py): TradingView / Pine 风格的声明式指标示例，`self.I()` 声明一次即自动更新 + 自动绘图，含 `ind[0]`/`ind[1]` 序列回溯判金叉、MACD 多值 `outputs` 拆线、以及“只算不画”的默认行为。
- [73_lwc_live_indicators.py](./73_lwc_live_indicators.py): 「`self.I()` 声明一行 → 浏览器 K 线上多一条实时线」的闭环示例：`run_live(broker="replay")` + `akquant.lwc.to_lwc_update()` 增量消息 + 内联 lightweight-charts 的轮询页（`load_lwc_js()`，无 CDN）；前 40 根经 `run_live(preload_history=)` 预热、后 20 根实时到达，图上是一条不间断的指标线（预热段点带 `phase="preload"`）；历史段收集后一次 `setData()` 下发、实时段才逐点 `update()`；HTTP 传输刻意留在示例层不进核心。
- [74_indicator_scripts.py](./74_indicator_scripts.py): 指标脚本示例（对标 Pine `indicator()`）：`aq.Indicator` 子类在类定义行写 `title`/`overlay`/`id`，只声明指标不交易，`run_backtest(indicators=[...])` 把它们挂成独立 slot，`indicator_df(owner=)` 按归属取点；含 `IndicatorCannotTradeError` 护栏演示（指标脚本里误写 `self.buy` 当场报错），以及用 `aq.inspect_strategy(__file__)` 静态识别每个类的类别与 pane。
- [75_intrabar_indicators.py](./75_intrabar_indicators.py): 窗口周期指标的实时值（对标 Pine 的 realtime bar）：`self.I(..., freq="5min", intrabar=True)` 后每根 1min bar 上 `[0]` 是未闭合 5min 窗口的试算值、`[1]` 是上一根已确认、`binding.confirmed` 标明状态；流事件临时点 `confirmed=false` 与确认点同 time。`run_live(broker="replay")` + 网关声明 `freq`。
- [76_tick_intrabar_indicators.py](./76_tick_intrabar_indicators.py): 基础周期指标在 **tick** 上的实时值：`self.I(aq.SMA(3), intrabar=True)` 后 tick 只试算不提交、bar 闭合才推进状态，框架从 tick 累出形成中 bar（含真实 H/L，ATR 可用）；临时点时间戳按区间末打戳公式预测并与闭合 bar 自校验。`run_backtest(data=[Tick,...], freq="1min")`。
- [77_heikin_ashi_indicator.py](./77_heikin_ashi_indicator.py): K 线形态指标（对标 Pine `plotcandle`）：内置 `aq.HeikinAshi()` 经 `self.I(..., input_mode="ohlc", outputs=("open","high","low","close"), render_type="candle")` 声明成一组，定义带 `group`/`role`；`viz.review` 画成一条空心/实心单色 Candlestick，d3kline 降级为 close 一条线；类定义行 `replaces_price=True` 给前端提示，`aq.inspect_strategy` 静态读出。
- [78_chart_drawings.py](./78_chart_drawings.py): 策略绘图与统计表：双均线策略用 `self.draw` 画金叉/死叉标注（`label`）、近 20 根区间（`box`）、趋势线（`line(extend="right")`）、斐波那契回撤（`fib`）、最近 5 根收盘连线（`polyline`），并用 `self.stats.as_rows()` 做全局统计表（`table(symbol="*")`）和带单元格底色的标的表；回测结束读 `result.drawings`，`viz.review` 复盘页渲染（HTML 写到临时目录，路径会打印）。
- [79_multi_symbol_indicator_timer.py](./79_multi_symbol_indicator_timer.py): 多标的指标在定时器里按标的取值：ETF 轮动策略用 `PrecomputedIndicator` 算 20 日动量（直接传实例，天然多标的）、`factory=` 声明 20 日均线，每周一 14:50 的 `on_timer` 里用 `self.mom.of(symbol)[0]` / `self.ma.of(symbol)[5]` 读各标的、排序调仓；先卖后买（`on_trade` 里等卖单成交再买）。合成数据，不联网。
- [84_weekly_monthly_window_preload.py](./84_weekly_monthly_window_preload.py): 周线、月线窗口与日线预热示例，1 分钟线执行、`subscribe_bars("1w" / "1mon")` 上的均线定方向；对比不预热、`run_backtest(window_preload={"1d": 日线})` 与传函数按需取数三种跑法，预热后指标在第一根分钟线上就有值。
- [85_sub_pane_drawings.py](./85_sub_pane_drawings.py): 在附图上绘图示例，RSI 指标脚本（`overlay=False`）用 `self.draw` 在自己的附图上画超买/超卖区间（`box`）、70/30 阈值线（`line`）和进入区间的标注（`label`），并用 `pane=0` 把同一个信号标在主图 K 线上；演示 `pane` 省略时跟随脚本的默认规则。
- [86_cn_stock_board_rules.py](./86_cn_stock_board_rules.py): A 股分板块申报数量规则示例，`CNStockRules` 规则表下验证主板/创业板/科创板/北交所的最低买入量、递增单位、卖出零股豁免与拒单分类。
- [87_option_physical_delivery.py](./87_option_physical_delivery.py): 期权到期实物交割示例，`settlement_type="physical"` 下实值认购多头到期按行权价转成标的期货持仓，打印 `on_expiry` 的 `delivery_symbol`/`delivery_quantity`/`delivery_price` 与交收后的持仓、现金。
- [88_option_portfolio_margin.py](./88_option_portfolio_margin.py): 期权组合保证金示例，同一组跨式空头、宽跨式空头、认购牛市价差分别在 `option_portfolio_margin=False/True` 下回测，对比保证金占用（如跨式空头 2900 → 1700）。
- [71_native_multi_timeframe_live.py](./71_native_multi_timeframe_live.py): 实盘（`broker="replay"`）多周期示例，行情网关声明 `metadata["freq"]` 后 `subscribe_bars("5min")` 零延迟闭合，`on_window_bar` 与 `run_backtest` 同一份策略代码不改一行。
- [80_live_replace_history.py](./80_live_replace_history.py): 实盘（`broker="replay"`）运行中替换历史：除权日的 `on_pre_open` 里调用 `self.replace_history(...)` 把历史换成新的前复权口径，`self.I()` 指标随之重建；替换与不替换各跑一遍，对比除权日前后的 SMA；最后改用 `run_live(history_refresh="pre_open")`，策略里不写替换代码，由框架在开盘前自动重拉、比对并替换。

- [81_option_chain_greeks.py](./81_option_chain_greeks.py): 策略侧期权方法：`self.option.select` 选平值做多跨式，`chain` 的隐含波动率与 Greeks 列（商品期权取标的期货价、指数期权按平价反推远期），每个交易日用 `portfolio_greeks` 与 `hedge_delta` 把组合 Delta 对冲回中性；合成数据，不联网。
- [83_option_greek_limits.py](./83_option_greek_limits.py): 期权 Greeks 限额：`pre_trade_checks` 在下单前按 `delta` / `vega` 上限检查，下单后敞口取 `self.option.portfolio_greeks()` 加本笔合约的 Greeks；同一回调第二笔计入第一笔的在途量，超限只拒加仓、减仓照常放行，收紧上限立即生效、减到限额内恢复加仓；合成数据，不联网。

## 流式回测与实时报告

- [25_streaming_backtest_demo.py](./25_streaming_backtest_demo.py): 流式回测回调错误模式示例。
- [26_streaming_quickstart.py](./26_streaming_quickstart.py): 流式快速开始示例。
- [27_streaming_monitoring_console.py](./27_streaming_monitoring_console.py): 终端监控示例。
- [28_streaming_alerts_and_persist.py](./28_streaming_alerts_and_persist.py): 告警与事件落盘示例。
- [29_streaming_event_report.py](./29_streaming_event_report.py): 事件 CSV 报告生成示例。
- [30_streaming_report_oneclick.py](./30_streaming_report_oneclick.py): 一键生成流式报告示例。
- [31_streaming_live_console.py](./31_streaming_live_console.py): 终端实时曲线示例。
- [32_streaming_live_web.py](./32_streaming_live_web.py): 浏览器实时曲线示例。
- [33_report_and_analysis_outputs.py](./33_report_and_analysis_outputs.py): 回测报告与结构化分析输出示例。

## 其他文件

- [benchmark_utils.py](./benchmark_utils.py): 基准辅助函数。
- [pb_mock.py](./pb_mock.py): 数据结构模拟辅助文件。

## 相关子目录

- [strategies/README.md](./strategies/README.md): 策略示例集合。
- [strategies/08_target_positions_long_short.py](./strategies/08_target_positions_long_short.py): 高级目标仓位与多空切换最小示例，演示 `rebalance_positions()`、`allow_short=True` 与调仓计划解释输出。
- [textbook/ch15_strategy_loader.py](./textbook/ch15_strategy_loader.py): 教程章节动态策略加载示例。
