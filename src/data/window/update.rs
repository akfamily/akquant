use super::*;

impl WindowAggregator {
    /// 喂入一根基础 bar, 归属交易日由引擎给定: `Some(D)` 时(实盘收盘宽限期内归
    /// 当日的 bar)按交易日 D 分组, 否则同 [`Self::update`]。
    pub fn update_in_day(&mut self, bar: &Bar, day: Option<NaiveDate>) -> Vec<Bar> {
        self.forced_day = day;
        let closed = self.update(bar);
        self.forced_day = None;
        closed
    }

    /// 把一根预热日线归一到所属交易日: 时间戳改为该交易日的日线标签(收盘时刻),
    /// `interval_start` 为前一交易日的标签。只有日期(本地 0 点)的按该日期归属, 其余
    /// 按时间戳前 1ns 所在的交易日归属。没有解析器、解析出错或只有日期的那天不是
    /// 交易日时返回 `None`。
    pub fn normalize_daily_seed(&mut self, bar: &Bar) -> Option<Bar> {
        let local = self.clock.to_local(bar.timestamp);
        let span = if local.time() == NaiveTime::MIN {
            let day = local.date();
            let asset_type = self.asset_types.get(&bar.symbol).copied();
            let is_trading_day =
                self.resolver
                    .as_ref()?
                    .0
                    .is_trading_day_for(&bar.symbol, asset_type, day);
            if !is_trading_day {
                return None;
            }
            self.forced_day = Some(day);
            let span = self.day_for(&bar.symbol, bar.timestamp);
            self.forced_day = None;
            span
        } else {
            self.day_for(&bar.symbol, bar.timestamp.saturating_sub(1))
        }?;
        let mut out = bar.clone();
        out.timestamp = span.label;
        out.interval_start = span.prev_label;
        out.freq = None;
        Some(out)
    }

    /// 一根已归一的预热日线是否该采用。`first`、`last` 是随后要喂入的基础数据的首、
    /// 末时间戳(`last` 未知为 `None`)。早于 `first` 的采用; 基础数据第一根 bar 所在
    /// 的那个交易日, 在基础数据已走完这一天(`last` 不早于该日收盘)时也采用 —— 基础
    /// 数据常从盘中开始, 这一天以日线为准, 调用方须随后 [`Self::set_seed_floor`]。
    pub fn seed_admitted(seed: &Bar, first: i64, last: Option<i64>) -> bool {
        seed.timestamp < first
            || (last.is_some_and(|l| l >= seed.timestamp)
                && seed.interval_start.is_none_or(|start| start < first))
    }

    /// 记下预热日线已覆盖到的时刻(见 `seed_floor` 字段)。
    pub fn set_seed_floor(&mut self, symbol: &str, timestamp: i64) {
        self.seed_floor.insert(symbol.to_string(), timestamp);
    }

    /// 打开预热日线账本(只开不关): 之后 [`Self::record_seed`] 才真正记账。
    pub fn enable_seed_ledger(&mut self) {
        self.keep_seed_ledger = true;
    }

    /// 把一根已归一的预热日线记入账本(未打开账本时不做事)。
    pub fn record_seed(&mut self, seed: &Bar) {
        if !self.keep_seed_ledger {
            return;
        }
        let ledger = self.seed_ledger.entry(seed.symbol.clone()).or_default();
        if ledger
            .last()
            .is_none_or(|last| last.timestamp < seed.timestamp)
        {
            ledger.push(seed.clone());
            if ledger.len() > SEED_LEDGER_LIMIT {
                let excess = ledger.len() - SEED_LEDGER_LIMIT;
                ledger.drain(..excess);
            }
        }
    }

    /// 基础 bar 并入账本里正在形成的那一天; 换日时把上一天记入账本。
    pub(super) fn track_ledger(&mut self, bar: &Bar, point: i64) {
        let Some(span) = self.day_for(&bar.symbol, point) else {
            return;
        };
        if let Some(forming) = self.ledger_forming.get_mut(&bar.symbol)
            && forming.timestamp == span.label
        {
            if bar.high > forming.high {
                forming.high = bar.high;
            }
            if bar.low < forming.low {
                forming.low = bar.low;
            }
            forming.close = bar.close;
            forming.volume += bar.volume;
            return;
        }
        let day = Bar {
            timestamp: span.label,
            open: bar.open,
            high: bar.high,
            low: bar.low,
            close: bar.close,
            volume: bar.volume,
            symbol: bar.symbol.clone(),
            extra: BarExtra::default(),
            freq: None,
            interval_start: span.prev_label,
        };
        if let Some(done) = self.ledger_forming.insert(bar.symbol.clone(), day) {
            self.record_seed(&done);
        }
    }

    /// 历史被整体替换后, 用账本重建某品种的日线、周线、月线窗口: 返回闭合的窗口 bar。
    ///
    /// 须在该品种的窗口历史已清空、在形成窗口已丢弃之后, 新的基础 bar 喂入之前调用。
    /// `boundary`、`through` 是新基础数据首、末两根 bar 的时间戳: 账本里按
    /// [`Self::seed_admitted`] 不采用的日线丢弃(那些交易日由新基础数据聚合)。`fresh`
    /// 给出时先用它整体换掉该品种的账本(重新拉取的日线, 复权口径与新基础数据一致)。
    /// 该品种没做过预热且没给 `fresh` 时返回空。
    pub fn reseed(
        &mut self,
        symbol: &str,
        boundary: i64,
        through: i64,
        fresh: Option<Vec<Bar>>,
    ) -> Vec<Bar> {
        self.seed_floor.remove(symbol);
        if let Some(mut fresh) = fresh {
            self.ledger_forming.remove(symbol);
            fresh.sort_by_key(|b| b.timestamp);
            let mut ledger: Vec<Bar> = Vec::with_capacity(fresh.len());
            for bar in &fresh {
                if let Some(seed) = self.normalize_daily_seed(bar)
                    && ledger
                        .last()
                        .is_none_or(|last| last.timestamp < seed.timestamp)
                {
                    ledger.push(seed);
                }
            }
            self.keep_seed_ledger = true;
            self.seed_ledger.insert(symbol.to_string(), ledger);
        } else if let Some(done) = self.ledger_forming.remove(symbol) {
            self.record_seed(&done);
        }
        let Some(ledger) = self.seed_ledger.get_mut(symbol) else {
            return Vec::new();
        };
        ledger.retain(|b| Self::seed_admitted(b, boundary, Some(through)));
        let seeds = ledger.clone();
        if let Some(last) = seeds.last()
            && last.timestamp >= boundary
        {
            self.seed_floor.insert(symbol.to_string(), last.timestamp);
        }
        let mut closed = Vec::new();
        for seed in &seeds {
            closed.extend(self.update_seed(seed));
        }
        closed
    }

    /// 喂入一根预热日线(须先经 [`Self::normalize_daily_seed`] 归一, 同一品种按时间
    /// 升序), 返回闭合的窗口 bar。只喂日线、周线、月线订阅: 日线推不出日内窗口。
    /// 末尾在形成的周、月窗口留在聚合器里, 由随后的基础 bar 接着并入。
    pub fn update_seed(&mut self, bar: &Bar) -> Vec<Bar> {
        self.seed_mode = true;
        let closed = self.update(bar);
        self.seed_mode = false;
        closed
    }

    /// 喂入一根基础 bar, 返回本步闭合的窗口 bar(按周期从小到大)。
    pub fn update(&mut self, bar: &Bar) -> Vec<Bar> {
        if self.subscriptions.is_empty() {
            return Vec::new();
        }
        let local_ts = self.clock.to_local(bar.timestamp);
        // 区间内一点: 终点戳 bar 的 ts 是区间右端, 归属看 ts 前 1ns。
        let point = bar.timestamp.saturating_sub(1);
        let end = bar_end(bar);
        let base_known =
            self.seed_mode || self.base_interval_min.is_some() || bar.interval_start.is_some();
        let covered = !self.seed_mode
            && self
                .seed_floor
                .get(&bar.symbol)
                .is_some_and(|floor| bar.timestamp <= *floor);
        if !self.seed_mode {
            self.check_out_of_block(&bar.symbol, point, bar.timestamp);
            if !covered && self.keep_seed_ledger && self.seed_ledger.contains_key(&bar.symbol) {
                self.track_ledger(bar, point);
            }
        }
        if !base_known && self.warn_deferred_close && !self.deferred_close_warned {
            self.deferred_close_warned = true;
            log::warn!(target: "akquant.data.window",
                "已订阅窗口周期 {:?} 但基础数据周期未知(self.freq=None)且 bar 不带 interval_start(标的 {}): 窗口将在下一根落入新窗口的 bar 到达时才闭合(晚一根基础 bar)。回测请传 run_backtest(freq=), 实盘请让行情网关声明 metadata['freq'] 或给 bar 带上 interval_start",
                self.subscribed_freqs(),
                bar.symbol
            );
        }
        // (总分钟数, freq_label, bar); label 作 tie-break, 保证 "1h" 与 "60min"
        // 这类分钟数相同但标签不同的周期有确定顺序(否则顺序依赖 HashMap 迭代,
        // 对 golden baseline 是隐患)。
        let mut closed: Vec<(u32, String, Bar)> = Vec::new();

        for idx in 0..self.subscriptions.len() {
            if !self.subscriptions[idx].matches(&bar.symbol) {
                continue;
            }
            let freq = self.subscriptions[idx].freq;
            if self.seed_mode && freq.period_seconds().is_some() {
                continue;
            }
            if covered && freq.period_seconds().is_none() {
                continue;
            }
            let freq_label = self.subscriptions[idx].freq_label.clone();
            let daily = freq.period_seconds().is_none();
            let place = match (freq.period_seconds(), freq.calendar_unit()) {
                (Some(period), _) => self.place_intraday(idx, &bar.symbol, point, local_ts, period),
                (None, Some(unit)) => self.place_calendar(idx, bar, point, local_ts, unit),
                (None, None) => self.place_daily(idx, bar, point, local_ts),
            };
            let key = (bar.symbol.clone(), freq_label.clone());
            if let Some(st) = self.states.get(&key) {
                // 日内窗口按 (交易日, 标签) 判断是否换窗: 块内标签不超出块且块互不重叠,
                // 不同块的标签必然不同; 块外 bar(时段表与数据不符, 如期货用了股票表)
                // 按时钟标签并入同标签的块内窗口, 不会出两根同标签窗口。
                let changed = if daily {
                    st.local_date != place.date
                } else {
                    st.label_ns != place.label
                        || st.session_key.map(|k| k.0) != place.session_key.map(|k| k.0)
                };
                if changed {
                    closed.push((
                        freq.total_minutes(),
                        freq_label.clone(),
                        st.to_bar(&bar.symbol, &freq_label),
                    ));
                    self.states.remove(&key);
                }
            }
            let st = self
                .states
                .entry(key.clone())
                .and_modify(|s| {
                    s.merge(bar);
                    if daily {
                        // 日线标签与起点随交易日确定; 无解析器时标签跟随最后一根 bar。
                        s.label_ns = place.label;
                        s.interval_start = place.interval_start;
                        if freq.calendar_unit().is_some() {
                            // 周、月: 最后交易日随解析结果更新(日终闭合的判据)。
                            s.trading_day = place.trading_day;
                        }
                    } else {
                        // 块外与块内 bar 合并时: 起点取两者较早者, 分组键取块内的。
                        if let (Some(a), Some(b)) = (s.interval_start, place.interval_start) {
                            s.interval_start = Some(a.min(b));
                        }
                        if s.session_key.is_some_and(|k| k.1 < 0)
                            && place.session_key.is_some_and(|k| k.1 >= 0)
                        {
                            s.session_key = place.session_key;
                        }
                    }
                })
                .or_insert_with(|| WindowState::open_from(bar, freq, &place));
            // 即时闭合: bar 区间 (point, end] 到达闭合时刻。日线手写时段且无解析器时,
            // 要求区间覆盖闭合时刻, 免得同一本地日期收盘后的 bar 一来就闭合。
            let reaches = place.close_at.is_some_and(|c| end >= c && point < c);
            if base_known && reaches {
                closed.push((
                    freq.total_minutes(),
                    freq_label.clone(),
                    st.to_bar(&bar.symbol, &freq_label),
                ));
                self.states.remove(&key);
            }
        }
        closed.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        closed.into_iter().map(|(_, _, b)| b).collect()
    }

    /// 闭合全部在形成窗口(会话结束)。按 (symbol, 周期, freq_label) 排序;
    /// freq_label 作 tie-break 原因同 [`Self::update`]。
    pub fn flush(&mut self) -> Vec<Bar> {
        let affected = self.out_of_block_warned.len();
        if affected > OUT_OF_BLOCK_WARN_LIMIT && affected != self.out_of_block_summarized {
            self.out_of_block_summarized = affected;
            log::warn!(target: "akquant.data.window",
                "时段表之外的 bar 汇总：共 {affected} 个标的的 bar 落在时段表之外，窗口按时钟切分；只逐一告警了前 {OUT_OF_BLOCK_WARN_LIMIT} 个标的，其余 {} 个未逐一告警。改法见上面的告警（传 asset_type= 或 sessions=，或用 session_windows= 手写时段）",
                affected - OUT_OF_BLOCK_WARN_LIMIT
            );
        }
        let mut out: Vec<(String, u32, String, Bar)> = Vec::new();
        for ((symbol, label), st) in self.states.drain() {
            out.push((
                symbol.clone(),
                st.freq.total_minutes(),
                label.clone(),
                st.to_bar(&symbol, &label),
            ));
        }
        out.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        out.into_iter().map(|(_, _, _, b)| b).collect()
    }

    /// 交易日 `day` 日终(收盘 `close_ts`)时闭合已结束的在形成窗口: 标签不晚于收盘的
    /// 日内窗口(所在块已结束), 以及交易日不晚于 `day` 的日线窗口。收盘时刻的 bar
    /// 缺失时, 这些窗口不必等到下一交易日第一根 bar 才闭合。排序同 [`Self::flush`]。
    pub fn close_through_day(&mut self, day: NaiveDate, close_ts: i64) -> Vec<Bar> {
        let ended: Vec<(String, String)> = self
            .states
            .iter()
            .filter(|(_, st)| match st.freq {
                // 周、月窗口的 `trading_day` 是该周期的最后一个交易日。
                WindowFreq::Day | WindowFreq::Week | WindowFreq::Month => {
                    st.trading_day.is_some_and(|d| d <= day)
                }
                // 标签晚于收盘、但归 `day` 的日内窗口(实盘收盘宽限期内的 bar)同样闭合。
                _ => st.label_ns <= close_ts || st.trading_day.is_some_and(|d| d <= day),
            })
            .map(|(k, _)| k.clone())
            .collect();
        let mut out: Vec<(String, u32, String, Bar)> = Vec::with_capacity(ended.len());
        for key in ended {
            if let Some(st) = self.states.remove(&key) {
                let (symbol, label) = key;
                let bar = st.to_bar(&symbol, &label);
                out.push((symbol, st.freq.total_minutes(), label, bar));
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        out.into_iter().map(|(_, _, _, b)| b).collect()
    }

    /// 丢弃某标的全部在形成窗口(不闭合、不产出窗口 bar); 其他标的不动。
    /// 该标的的历史被整体替换时用: 旧数据攒出的半截窗口不能与新数据拼在一起。
    pub fn discard_forming(&mut self, symbol: &str) {
        self.states.retain(|(s, _), _| s != symbol);
    }

    /// 品种在 `freq` 上是否有正在形成的窗口(不克隆快照)。
    pub fn is_forming(&self, symbol: &str, freq: &str) -> bool {
        self.states
            .contains_key(&(symbol.to_string(), freq.trim().to_ascii_lowercase()))
    }

    pub fn current(&self, symbol: &str, freq: &str) -> Option<Bar> {
        let label = freq.trim().to_ascii_lowercase();
        self.states
            .get(&(symbol.to_string(), label.clone()))
            .map(|st| st.to_bar(symbol, &label))
    }

    pub fn snapshot(&self) -> WindowAggregatorSnapshot {
        let mut states: Vec<WindowStateSnapshot> = self
            .states
            .iter()
            .map(|((symbol, freq_label), st)| WindowStateSnapshot {
                symbol: symbol.clone(),
                freq_label: freq_label.clone(),
                label_ns: st.label_ns,
                session_key: st.session_key,
                local_date: st.local_date,
                open: st.open,
                high: st.high,
                low: st.low,
                close: st.close,
                volume: st.volume,
                block_index: st.session_key.map(|k| k.1),
                trading_day: st.trading_day,
                interval_start: st.interval_start,
            })
            .collect();
        states.sort_by(|a, b| {
            a.symbol
                .cmp(&b.symbol)
                .then(a.freq_label.cmp(&b.freq_label))
        });
        WindowAggregatorSnapshot { states }
    }

    /// 恢复在形成窗口。旧存档(无 `trading_day`)的分组键按原样恢复: 与新规则下的键
    /// 不一致时, 该窗口在下一根 bar 到达时闭合(不报错)。
    pub fn restore(&mut self, snapshot: WindowAggregatorSnapshot) {
        self.states.clear();
        for s in snapshot.states {
            // 正常情况下 freq_label 一定是我们自己 `snapshot()` 时写入的合法值,
            // 解析失败(数据损坏/来自未来版本)时退化为 Minutes(0), 只影响
            // `flush()` 的排序, 不影响已恢复的 OHLCV 数据。
            let freq = WindowFreq::parse(&s.freq_label).unwrap_or(WindowFreq::Minutes(0));
            self.states.insert(
                (s.symbol, s.freq_label),
                WindowState {
                    freq,
                    label_ns: s.label_ns,
                    session_key: s.session_key,
                    local_date: s.local_date,
                    trading_day: s.trading_day,
                    interval_start: s.interval_start,
                    open: s.open,
                    high: s.high,
                    low: s.low,
                    close: s.close,
                    volume: s.volume,
                },
            );
        }
    }
}
