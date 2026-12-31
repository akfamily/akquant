use super::*;

/// 窗口订阅参数：`(代码, 周期, 时段过滤)`。
type WindowSpecArg = (Option<String>, String, Option<Vec<(String, String)>>);

#[gen_stub_pymethods]
#[pymethods]
impl Engine {
    /// 设置历史数据长度
    ///
    /// :param depth: 历史数据长度
    fn set_history_depth(&mut self, depth: usize) {
        self.history_buffer.write().expect("history_buffer 写锁被污染").set_capacity(depth);
    }

    /// 设置历史缓冲容量, 保留已有数据(按新容量裁剪最旧的).
    ///
    /// 与 ``set_history_depth`` 不同, 它不清空缓冲, 可在 ``preload_history`` 之后调用。
    ///
    /// :param depth: 历史数据长度
    #[pyo3(name = "configure_history_depth")]
    pub fn py_configure_history_depth(&mut self, depth: usize) {
        self.configure_history_depth(depth);
    }

    /// 批量灌入历史 K 线, 只写历史缓冲, 不进 pipeline.
    ///
    /// 与行情事件路径的唯一共同点是最终都落到 `HistoryBuffer::update`:
    /// **不触发策略回调、不撮合、不动账户与结算**。用于实盘会话启动时补历史
    /// 窗口(见 docs/superpowers/specs/2026-08-27-live-history-preload-design.md)。
    ///
    /// 调用方须保证 bars 已按 (symbol, timestamp) 升序: 缓冲不排序,
    /// 推入顺序即历史顺序。
    ///
    /// **前置条件**:
    /// 1. 必须在 `set_history_depth()` 之后调用。后者会调 `HistoryBuffer::set_capacity`
    ///    (src/history.rs:179), 执行 `data.clear()` 将已灌入的所有历史数据清空, 且无任何日志。
    ///    安全的做法是调 `configure_history_depth()`, 它调 `set_capacity_preserve_existing`,
    ///    不会清空现有数据。
    /// 2. 容量不能为 0。缓冲容量为 0 时 `HistoryBuffer::update` (src/history.rs:229)
    ///    直接返回, 预热数据会被整批丢弃且同样无声。
    ///
    /// 3. 同时喂窗口聚合器: 须在 `configure_window_subscriptions()` **之后**调用,
    ///    否则预加载期间不会产生任何窗口历史(订阅表为空时聚合器直接返回)。
    ///
    /// 返回回放序列: 每根基础 bar 之后紧跟它闭合出的窗口 bar(`freq` 为窗口周期),
    /// 与实盘 `on_bar` 先于 `on_window_bar` 的派发顺序一致。Python 侧据此在策略
    /// `on_start` 之后逐根回放声明式指标(含 `freq=` 窗口指标), 让历史段与实时段
    /// 由同一批指标实例连续算出。
    ///
    /// :param bars: 历史 K 线列表
    /// :return: 回放序列(基础 bar 与窗口 bar 交错)
    pub fn preload_history(&mut self, bars: Vec<Bar>) -> Vec<Bar> {
        // 窗口按交易日/交易块切分需要会话解析器; 构造失败(配置错误)时只告警,
        // 窗口退回本地时钟切分, 错误会在 run() 开始时报出。
        if let Err(e) = self.ensure_session_resolver() {
            log::warn!(target: "akquant.engine.python",
                "预加载历史: 会话解析器构造失败({e}), 多周期窗口退回按本地时钟切分; 请检查 sessions / trading_calendar 配置"
            );
        }
        let mut buffer = self.history_buffer.write().expect("history_buffer 写锁被污染");
        let mut aggregator = self
            .window_aggregator
            .write()
            .expect("window_aggregator 写锁被污染");
        // 预加载也要喂窗口聚合器, 否则启动时窗口历史为空、按周期注册的指标要
        // 重新预热(规格 7.2)。闭合出的窗口 bar 只写历史, 不派发回调。
        let trade_tracker = &mut self.state.order_manager.trade_tracker;
        crate::history::feed_bars(&mut buffer, &mut aggregator, bars, |bar, ts, high, low| {
            trade_tracker.observe_history_row(
                &bar.symbol,
                crate::analysis::HistorySeries::Bar,
                ts,
                high,
                low,
            );
        })
    }

    /// 用现成的日线给日线、周线、月线窗口预热, 只写窗口历史与聚合器, 不进 pipeline.
    ///
    /// 每根日线先归一到所属交易日(时间戳改为该日收盘时刻), 再喂给不细于日线的窗口
    /// 订阅: 日线窗口当根闭合, 周、月窗口照常聚合; 末尾在形成的周、月窗口留在聚合器
    /// 里, 由随后的基础 bar 接着并入。**不写基础周期历史、不触发策略回调、不撮合、
    /// 不动账户**。
    ///
    /// 须在 `configure_window_subscriptions()`、`add_data()` 与历史容量设置之后、
    /// `run()` 之前调用。行情源不是实盘数据源时, 时间戳不早于行情源第一个事件的
    /// 日线丢弃(那一天由基础数据自己聚合, 不能算两遍)。
    ///
    /// :param bars: 日线列表(各品种可交错, 内部按时间排序)
    /// :param before: 品种 -> 截止时间戳(UTC 纳秒): 该品种不早于它的日线丢弃。给出的
    ///     品种以它为准, 其余品种按行情源第一个事件(实盘数据源不截断)
    /// :param keep_ledger: 保留预热日线账本, 供会话中 `replace_bar_history` 重建
    ///     窗口历史(实盘会话传 True)
    /// :param through: 品种 -> 随后要灌入的基础历史的末尾时间戳。给出时, `before`
    ///     所在的那个交易日若已被基础历史走完, 该日的日线也采用, 并且该日的基础 bar
    ///     不再并入日线、周线、月线窗口(基础历史常从盘中开始, 这一天以日线为准)
    /// :return: `(闭合的窗口 bar 序列, 因不早于基础数据而丢弃的根数, 因不是交易日、
    ///     无法归属或同品种时间不递增而跳过的根数)`
    /// :raises ValueError: 会话解析器构造失败(sessions / trading_calendar 配置错误)
    #[pyo3(signature = (bars, before=None, keep_ledger=false, through=None))]
    pub fn preload_window_history(
        &mut self,
        mut bars: Vec<Bar>,
        before: Option<HashMap<String, i64>>,
        keep_ledger: bool,
        through: Option<HashMap<String, i64>>,
    ) -> PyResult<(Vec<Bar>, usize, usize)> {
        self.ensure_session_resolver()?;
        let before = before.unwrap_or_default();
        let through = through.unwrap_or_default();
        let boundary = if self.state.feed.is_live() {
            None
        } else {
            self.state.feed.peek_timestamp()
        };
        bars.sort_by(|a, b| {
            a.timestamp
                .cmp(&b.timestamp)
                .then_with(|| a.symbol.cmp(&b.symbol))
        });
        let mut buffer = self.history_buffer.write().expect("history_buffer 写锁被污染");
        let mut aggregator = self
            .window_aggregator
            .write()
            .expect("window_aggregator 写锁被污染");
        if keep_ledger {
            aggregator.enable_seed_ledger();
        }
        let mut last_seen: HashMap<String, i64> = HashMap::new();
        let mut events = Vec::new();
        let (mut clipped, mut skipped) = (0usize, 0usize);
        for bar in &bars {
            let Some(seed) = aggregator.normalize_daily_seed(bar) else {
                skipped += 1;
                continue;
            };
            let limit = before.get(&seed.symbol).copied().or(boundary);
            if let Some(first) = limit {
                let last = through.get(&seed.symbol).copied();
                if !crate::data::WindowAggregator::seed_admitted(&seed, first, last) {
                    clipped += 1;
                    continue;
                }
                if seed.timestamp >= first {
                    aggregator.set_seed_floor(&seed.symbol, seed.timestamp);
                }
            }
            if last_seen
                .get(&seed.symbol)
                .is_some_and(|last| seed.timestamp <= *last)
            {
                skipped += 1;
                continue;
            }
            last_seen.insert(seed.symbol.clone(), seed.timestamp);
            aggregator.record_seed(&seed);
            for window_bar in aggregator.update_seed(&seed) {
                buffer.update_window(&window_bar);
                events.push(window_bar);
            }
        }
        Ok((events, clipped, skipped))
    }

    /// 配置多周期窗口订阅(由 Python 侧 `Strategy.subscribe_bars` 收集后下发)。
    ///
    /// :param specs: `(symbol 或 None=全部, freq, session_windows 或 None)` 列表
    /// :param base_interval_min: 基础数据周期(分钟); 已知时窗口在标签时刻即时闭合,
    ///     未知时退到「下一根落入新窗口的 bar 到达才闭合」。
    /// 不清空仍被订阅周期的在形成窗口(checkpoint 恢复后再配置时要保留)。
    ///
    /// **必须在 `run()` 之前调用**: `run()` 期间 Rust 持有 Engine 的可变借用,
    /// 从策略回调里再入本方法会 `Already borrowed`。
    #[pyo3(signature = (specs, base_interval_min=None))]
    pub fn configure_window_subscriptions(
        &mut self,
        specs: Vec<WindowSpecArg>,
        base_interval_min: Option<u32>,
    ) -> PyResult<()> {
        let mut subs = Vec::with_capacity(specs.len());
        for (symbol, freq, sessions) in specs {
            subs.push(
                crate::data::WindowSubscription::parse(symbol, &freq, sessions)
                    .map_err(PyValueError::new_err)?,
            );
        }
        let mut aggregator = self
            .window_aggregator
            .write()
            .expect("window_aggregator 写锁被污染");
        aggregator
            .configure(subs, base_interval_min)
            .map_err(PyValueError::new_err)?;
        // 基础周期未知时, 第一根不带 interval_start 的 bar 到达才告警(带区间的 bar
        // 照样即时闭合, 不该报)。
        aggregator.set_warn_deferred_close(true);
        Ok(())
    }

    /// 设置标的白名单: 只有集合内的标的会被分发给策略。
    ///
    /// 空列表折叠为「未设置」(放行全部) —— Python 侧已在参数解析阶段拒绝空
    /// `symbols`, 此处是防御, 不能让空集合变成「什么都不放行」的静默空回测。
    ///
    /// :param symbols: 白名单标的列表
    fn set_symbol_whitelist(&mut self, symbols: Vec<String>) {
        self.symbol_whitelist = if symbols.is_empty() {
            None
        } else {
            Some(symbols.into_iter().collect())
        };
    }

    /// 回测用 K 线模拟 tick 的开关.
    ///
    /// 打开后, 数据阶段在每根 K 线之前排出四个模拟 tick(开、两个极值、收)驱动
    /// ``on_tick``。只用于回测, 行情源里不得有真实 tick。
    ///
    /// :param enabled: 是否打开
    /// :raises RuntimeError: 行情源是实盘数据源
    fn set_simulate_ticks(&mut self, enabled: bool) -> PyResult<()> {
        if enabled && self.state.feed.is_live() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "simulate_ticks 只用于回测: 行情源是实盘数据源时不能打开",
            ));
        }
        self.simulate_ticks = enabled;
        self.execution_model.set_simulated_ticks(enabled);
        Ok(())
    }

    /// 零量 bar 上排队的订单是否继续挂着.
    ///
    /// 缺省(关闭)按停牌处理: 下一根 bar 成交的订单遇到该标的的零量 bar 被拒。
    /// 打开后, 当前交易日内创建的订单留到下一根有量的 bar 撮合; 更早交易日留下的
    /// 订单照旧拒单。该标的完全没有行情的时间片不受影响, 仍然拒单。
    ///
    /// :param enabled: 是否继续挂着
    fn set_keep_orders_on_zero_volume(&mut self, enabled: bool) {
        self.keep_orders_on_zero_volume = enabled;
    }
}
