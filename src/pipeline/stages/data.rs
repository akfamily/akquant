use super::shared::{
    apply_execution_report, cancel_bracket_exits_without_position,
    effective_execution_policy_for_order, flush_accumulated_trades,
};
use crate::calendar::trading_calendar::CalendarError;
use crate::context::{EngineContext, SessionView};
use crate::data::FeedAction;
use crate::engine::Engine;
use crate::event::Event;
use crate::model::{Bar, BarExtra, Order, OrderStatus, Tick, TradingSession};
use crate::pipeline::processor::{Processor, ProcessorResult};
use chrono::NaiveDate;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rust_decimal::Decimal;
use rust_decimal::prelude::*;
use std::collections::{HashMap, HashSet, VecDeque};

pub struct DataProcessor {
    last_timestamp: i64,
    finalized_timestamp: i64,
    seen_symbols: HashSet<String>,
    // Symbols with a *tradable* bar this slice (volume > 0). `seen_symbols`
    // tracks "did a bar appear at all" (drives synthetic-bar backfill); this
    // tracks "was it matchable". A suspended symbol emits a volume=0 placeholder
    // bar — present in `seen_symbols` but absent here — so it must not look
    // tradable to the terminal-state path (issue #334).
    tradable_symbols: HashSet<String>,
    // 本时间片是否有 bar 事件。"本片无该品种可成交行情就拒单"是 bar 的停牌语义
    // (#329/#334): 纯 tick 时间片不据此拒单。
    slice_has_bar: bool,
    // 本次运行收到过 tick 的品种(tick 驱动标的)。tick 互不同刻, 同刻没有该品种的
    // tick 不代表停牌: 本片没有它的任何 bar 时, 其订单留待该品种下一个事件撮合,
    // 不走停牌拒单; 本片有它的零量 bar 时仍按 #334 拒单。
    tick_symbols: HashSet<String>,
    current_symbol_events: HashMap<String, Event>,
    // simulate_ticks: 已从行情源取出、尚未处理的事件。每次预取一组同时间戳的 K 线,
    // 它们的模拟 tick 排在前面; 模拟 tick 带着所属 K 线的时段。
    pending_sim: VecDeque<(Event, Option<TradingSession>)>,
    // simulate_ticks: 是否已处理过 K 线。关闭开关时首个行情事件(last_timestamp
    // 为 0)不计 bar_count; 打开时首根 K 线前面有模拟 tick, 用它补上同一口径。
    sim_bar_seen: bool,
    // simulate_ticks: 本组模拟 tick 改写最新价之前各标的的最新价(None 为当时没有)。
    // 同刻全部标的的模拟 tick 都排在 K 线之前, 本组第一根 K 线到来时还原: K 线路径
    // (撮合、账户口径、on_bar 里其余标的的价格)与关闭开关时相同(spec S14、S15)。
    sim_saved_prices: HashMap<String, Option<Decimal>>,
}

impl Default for DataProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl DataProcessor {
    #[must_use]
    pub fn new() -> Self {
        Self {
            last_timestamp: 0,
            finalized_timestamp: 0,
            seen_symbols: HashSet::new(),
            tradable_symbols: HashSet::new(),
            slice_has_bar: false,
            tick_symbols: HashSet::new(),
            current_symbol_events: HashMap::new(),
            pending_sim: VecDeque::new(),
            sim_bar_seen: false,
            sim_saved_prices: HashMap::new(),
        }
    }

    /// simulate_ticks: 队列空时从行情源预取一组同时间戳的事件。
    ///
    /// 这一组里每根有资格的 K 线(spec S6)各生成四个模拟 tick; 全部模拟 tick 按
    /// (时间戳, 标的)排在前面, K 线按原顺序排在后面。行情源里出现真实 tick 即报错。
    fn refill_pending_sim(&mut self, engine: &mut Engine) -> PyResult<()> {
        if !self.pending_sim.is_empty() {
            return Ok(());
        }
        let Some(first) = engine.state.feed.next() else {
            return Ok(());
        };
        let group_ts = match &first {
            Event::Bar(b) => b.timestamp,
            Event::Tick(_) => return Err(real_tick_error()),
            _ => {
                self.pending_sim.push_back((first, None));
                return Ok(());
            }
        };
        let mut group = vec![first];
        while engine.state.feed.peek_timestamp() == Some(group_ts) {
            match engine.state.feed.next() {
                Some(Event::Tick(_)) => return Err(real_tick_error()),
                Some(event) => group.push(event),
                None => break,
            }
        }
        let mut ticks: Vec<(Tick, TradingSession)> = Vec::new();
        for event in &group {
            let Event::Bar(bar) = event else { continue };
            if bar.volume <= Decimal::ZERO
                || bar.timestamp <= engine.snapshot_time
                || !engine.is_active_timestamp(bar.timestamp)
                || engine
                    .symbol_whitelist
                    .as_ref()
                    .is_some_and(|whitelist| !whitelist.contains(bar.symbol.as_str()))
            {
                continue;
            }
            let session = engine.event_session(&bar.symbol, bar.interval_start, bar.timestamp)?;
            if session != TradingSession::Continuous {
                continue;
            }
            let floor = sim_tick_floor(engine, bar.timestamp, self.last_timestamp)?;
            for tick in super::sim_ticks::simulated_ticks(bar, floor) {
                ticks.push((tick, session));
            }
        }
        ticks.sort_by(|a, b| {
            a.0.timestamp
                .cmp(&b.0.timestamp)
                .then_with(|| a.0.symbol.cmp(&b.0.symbol))
        });
        for (tick, session) in ticks {
            self.pending_sim
                .push_back((Event::Tick(tick), Some(session)));
        }
        for event in group {
            self.pending_sim.push_back((event, None));
        }
        Ok(())
    }

    /// 下一个真实行情事件(K 线)的时间戳: simulate_ticks 下看队列里的第一根 K 线,
    /// 队列里没有 K 线时看行情源。生命周期排程与"数据是否耗尽"的判断用它, 使其
    /// 与关闭开关时一致(不受模拟 tick 的时间戳影响)。
    fn peek_market_timestamp(&self, engine: &Engine) -> Option<i64> {
        self.pending_sim
            .iter()
            .find_map(|(event, _)| match event {
                Event::Bar(b) => Some(b.timestamp),
                _ => None,
            })
            .or_else(|| engine.state.feed.peek_timestamp())
    }

    fn fill_missing_bars(&self, engine: &mut Engine) {
        if self.last_timestamp == 0 {
            return;
        }
        if let Ok(mut buffer) = engine.history_buffer.write() {
            let prices = engine.last_prices.read().expect("last_prices 读锁被污染");
            for symbol in engine.instruments.keys() {
                // 跑 tick 流的 symbol 不补合成 bar: 双流下合成 bar 打区间结束戳,
                // 与 tick 时间戳天然错开, 于是每个 bar 事件都会让其余 symbol 显得
                // "本批次缺失"。此时用 last_prices(成交价)合成退化 bar 写进 bar
                // 序列, 等于用 tick 价冒充 bar, 且完全静默。该 symbol 的 bar 应当
                // 只来自真实聚合, 故此处直接跳过。
                // NOTE: 该排除条件具有永久性: 一旦 symbol 曾经产生过一个 tick 事件,
                // has_tick_history 的记录就再也不会清零, 此后该 symbol 永远不再获得
                // fill_missing_bars 的合成补偿——若行情源后来切换为纯 bar 模式, 其
                // 停牌缺失 bar 将不再被填补。
                if buffer.has_tick_history(symbol) {
                    continue;
                }
                if !self.seen_symbols.contains(symbol)
                    && let Some(&last_price) = prices.get(symbol)
                {
                    // Create synthetic bar
                    let bar = Bar {
                        timestamp: self.last_timestamp,
                        symbol: symbol.clone(),
                        open: last_price,
                        high: last_price,
                        low: last_price,
                        close: last_price,
                        volume: Decimal::ZERO,
                        extra: BarExtra::default(),
                        freq: None,
                        interval_start: None,
                    };
                    // 历史被整体替换过、且新历史已含这一刻: 不再补写(持仓的最大浮盈、
                    // 浮亏照常按这根合成 bar 统计)。
                    let row = if buffer.covered_by_replacement(symbol, bar.timestamp) {
                        let price = last_price.to_f64().unwrap_or(0.0);
                        Some((bar.timestamp, price, price))
                    } else {
                        buffer.update(&bar)
                    };
                    if let Some((ts, high, low)) = row {
                        engine
                            .state
                            .order_manager
                            .trade_tracker
                            .observe_history_row(
                                symbol,
                                crate::analysis::HistorySeries::Bar,
                                ts,
                                high,
                                low,
                            );
                    }
                }
            }
        }
    }

    fn reject_missing_symbol_orders(&self, engine: &mut Engine) {
        // 停牌拒单只对 bar 时间片生效: 纯 tick 时间片(多品种 tick 互不同刻)里
        // "本片没有该品种的 tick"不代表停牌。
        if self.last_timestamp == 0 || !self.slice_has_bar {
            return;
        }

        let rejected_orders: Vec<Order> = engine
            .state
            .order_manager
            .active_orders
            .iter()
            .filter(|order| {
                matches!(order.status, OrderStatus::New | OrderStatus::Submitted)
                    // `<=` (not `==`): a timer-created order carries the timer's
                    // timestamp (e.g. 09:00) while the day's bar timestamp is
                    // 00:00, so `== last_timestamp` never matched timer orders —
                    // a suspended symbol's order then lived forever as New,
                    // piling into free-margin projection until trading froze
                    // (issue #329). Rejecting once its matchable slice has passed
                    // without a bar gives it a terminal state instead.
                    && order.created_at <= self.last_timestamp
                    // Was there a *tradable* (volume>0) bar this slice, not merely
                    // any bar? A suspended symbol emits a volume=0 placeholder bar
                    // that the matcher skips (execution/common.rs volume<=0 => None)
                    // but that still landed in `seen_symbols`, so the old check let
                    // the order live forever until the symbol resumed (issue #334).
                    // Keying off tradability aligns this terminal-state path with
                    // the matcher and generalizes the #329 "no bar at all" case.
                    && !self.tradable_symbols.contains(&order.symbol)
                    // tick 驱动标的(本次运行收到过它的 tick)在本片**完全没有它的 bar**
                    // 时不按 bar 停牌语义拒单: 留待该品种下一个事件撮合(与 GTC 挂单
                    // 一致)。本片有它的零量 bar 是明确的停牌信号, 仍按 #334 拒单。
                    // 走到这里说明本片没有它的 tick(tick 会登记 tradable_symbols),
                    // 所以 seen_symbols 里有它只可能是因为本片有它的 bar。
                    && !(self.tick_symbols.contains(&order.symbol)
                        && !self.seen_symbols.contains(&order.symbol))
                    // zero_volume_orders="keep_intraday": 本片有它的零量 bar、且订单是
                    // 当前交易日内创建的, 不拒, 留到下一根有量的 bar 撮合。更早交易日
                    // 留下的订单照旧拒单: 日线停牌(#334)的行为不变, 订单最多多挂到
                    // 下一交易日的第一根 bar, 不会无限期占用资金投影。
                    && !(engine.keep_orders_on_zero_volume
                        && self.seen_symbols.contains(&order.symbol)
                        && engine.current_day_span.is_some_and(|(prev_end, end)| {
                            prev_end < order.created_at && order.created_at <= end
                        }))
                    && effective_execution_policy_for_order(engine, order).bar_offset == 1
            })
            .cloned()
            .map(|mut order| {
                order.status = OrderStatus::Rejected;
                order.updated_at = self.last_timestamp;
                // Distinguish the two untradable causes so audit/log analysis is
                // not misled: a symbol present in `seen_symbols` did emit a bar
                // this slice — it was just not tradable (volume=0 suspension,
                // issue #334); one absent from it had no market data at all
                // (issue #329).
                order.reject_reason = if self.seen_symbols.contains(&order.symbol) {
                    format!(
                        "Symbol {} not tradable (zero volume, suspension) at execution timestamp {}",
                        order.symbol, self.last_timestamp
                    )
                } else {
                    format!(
                        "Missing market data for symbol {} at execution timestamp {}",
                        order.symbol, self.last_timestamp
                    )
                };
                order
            })
            .collect();

        for order in rejected_orders {
            engine.execution_model.on_cancel(&order.id);
            let _ = engine
                .event_manager
                .send(Event::ExecutionReport(order, None));
        }
    }

    fn finalize_current_timestamp(&mut self, engine: &mut Engine, py: Python<'_>) {
        if self.last_timestamp == 0 || self.finalized_timestamp == self.last_timestamp {
            return;
        }
        let current_events: Vec<Event> = self.current_symbol_events.values().cloned().collect();
        if !current_events.is_empty() {
            // 注意:此读锁会跨越下面的 finalize_timestamp 调用,自定义撮合器
            // (register_custom_matcher)会经此路径调回用户 Python 代码。
            // 安全性同 core.rs Engine.last_prices 字段注释:写锁只有 3 处
            // 且都要求 &mut Engine,run() 期间该借用被占用,再入会
            // PyBorrowMutError 而非阻塞。
            // 无解析器(构造失败)时 SessionView 按连续竞价; 配置错误已在 run() 开始时报出。
            let _ = engine.ensure_session_resolver();
            let prices = engine.last_prices.read().expect("last_prices 读锁被污染");
            let ctx = EngineContext {
                instruments: &engine.instruments,
                portfolio: &engine.state.portfolio,
                last_prices: &prices,
                trade_tracker: &engine.state.order_manager.trade_tracker,
                market_model: engine.market_manager.model.as_ref(),
                execution_policy_core: engine.execution_policy_core(),
                bar_index: engine.bar_count,
                current_time: self.last_timestamp,
                session: engine.clock.session,
                active_orders: &engine.state.order_manager.active_orders,
                risk_config: &engine.risk_manager.config,
                timezone_name: engine.timezone_name.as_deref(),
                timezone_offset: engine.timezone_offset,
                trading_day: engine.current_trading_day,
                sessions: SessionView {
                    slice: Some(&*engine.slice_sessions),
                    resolver: engine.session_resolver.as_deref(),
                    instruments: Some(&engine.instruments),
                },
            };
            let reports = engine
                .execution_model
                .finalize_timestamp(&current_events, &ctx);
            drop(ctx);
            drop(prices);
            let mut trades_to_process = Vec::new();
            let mut oco_suppressed_fill_order_ids: HashSet<String> = HashSet::new();
            for report in reports {
                if let Event::ExecutionReport(order, trade) = report {
                    apply_execution_report(
                        engine,
                        py,
                        order,
                        trade,
                        &mut oco_suppressed_fill_order_ids,
                        &mut trades_to_process,
                    );
                }
            }
            flush_accumulated_trades(engine, py, &mut trades_to_process);
        }
        // 模拟 tick 的时间片里没有 K 线: 不据此给其余品种补合成 bar。
        if !(engine.simulate_ticks && !self.slice_has_bar) {
            self.fill_missing_bars(engine);
        }
        self.reject_missing_symbol_orders(engine);
        self.finalized_timestamp = self.last_timestamp;
        self.current_symbol_events.clear();
    }
}

impl Processor for DataProcessor {
    fn process(
        &mut self,
        engine: &mut Engine,
        py: Python<'_>,
        strategy: &crate::engine::strategy_handler::StrategyHandle,
    ) -> PyResult<ProcessorResult> {
        // 可编程停止(StopFlag): 与下面的墙钟兜底同理, 必须放在 feed 等待**之前**,
        // 否则行情停摆时会一直阻塞在 `wait_peek` 上, `set()` 永远等不到下一轮。
        // 按正常收尾路径结束: 先 finalize 当前时刻, 再 Break(尾部窗口由
        // `Engine::run_with_strategy` 在管线返回后 flush)。
        if engine.stop_requested() {
            self.finalize_current_timestamp(engine, py);
            return Ok(ProcessorResult::Break);
        }

        // 墙钟兜底: 到点即结束, 不依赖行情事件到达。放在 feed 等待**之前**,
        // 因为等待本身可能长达 1 秒, 而行情停摆时 `Wait` 会无限循环下去。
        if let Some(deadline) = engine.session_deadline_ns
            && chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0) >= deadline
        {
            self.finalize_current_timestamp(engine, py);
            return Ok(ProcessorResult::Break);
        }

        // replay 数据结束收尾(见 `Engine::live_replay_close`): 末日结算并派发
        // on_after_trading 后的下一轮结束会话; 最后事件处理完、行情已取空后开始计时,
        // 超时未结算则告警并结束。
        if let Some(close) = engine.live_replay_close {
            if close.settled {
                engine.live_replay_close = None;
                self.finalize_current_timestamp(engine, py);
                return Ok(ProcessorResult::Break);
            }
            if close.last_event_seen {
                let now = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
                match close.deadline_ns {
                    None if engine.state.feed.peek_timestamp().is_none() => {
                        // 末日没有待触发的收盘定时器(该日未开日、不在交易日历内等)时
                        // 等不到结算, 直接结束, 不空等。
                        if !engine.has_day_close_timer(close.day) {
                            log::warn!(
                                "回放数据已结束，但最后一个交易日 {} 没有待触发的日终结算（该日未开日或不在交易日历内），不等待结算，会话直接结束（该日不触发 on_after_trading）；请检查 trading_calendar= 是否覆盖回放数据的日期",
                                close.day
                            );
                            engine.live_replay_close = None;
                            self.finalize_current_timestamp(engine, py);
                            return Ok(ProcessorResult::Break);
                        }
                        if let Some(state) = engine.live_replay_close.as_mut() {
                            state.deadline_ns = Some(
                                now.saturating_add(crate::engine::core::LiveReplayClose::WAIT_NS),
                            );
                        }
                    }
                    Some(deadline) if now >= deadline => {
                        log::warn!(
                            "回放数据已结束，但等待 {} 秒仍未完成交易日 {} 的日终结算，会话直接结束（该日不触发 on_after_trading）；请检查 trading_calendar= / sessions= 是否覆盖回放数据的最后一个交易日",
                            crate::engine::core::LiveReplayClose::WAIT_NS / 1_000_000_000,
                            close.day
                        );
                        engine.live_replay_close = None;
                        self.finalize_current_timestamp(engine, py);
                        return Ok(ProcessorResult::Break);
                    }
                    _ => {}
                }
            }
        }

        let next_timer_time = engine.timers.peek().map(|t| t.timestamp);
        // 把内部事件通道的接收端交给 feed 一起等: 外部线程注入的 OrderRequest
        // 可立刻打断行情等待(否则最坏要等满 1 秒 timeout)。ChannelProcessor 是
        // pipeline 首位, Wait→Loop 后即被它排空。
        let mut sim_session: Option<TradingSession> = None;
        let action = if engine.simulate_ticks {
            // 预取一组并自行在定时器与队首之间取舍, 规则同 next_action 的回测分支
            // (定时器不晚于行情事件就先触发定时器)。
            self.refill_pending_sim(engine)?;
            let front_ts = self.pending_sim.front().map(|(event, _)| match event {
                Event::Bar(b) => b.timestamp,
                Event::Tick(t) => t.timestamp,
                _ => 0,
            });
            match (front_ts, next_timer_time) {
                (Some(et), Some(tt)) if tt <= et => FeedAction::Timer(tt),
                (Some(_), _) => {
                    let (event, session) = self.pending_sim.pop_front().expect("队首存在");
                    sim_session = session;
                    FeedAction::Event(Box::new(event))
                }
                (None, Some(tt)) => FeedAction::Timer(tt),
                (None, None) => FeedAction::End,
            }
        } else {
            let wakeup = engine.event_manager.receiver();
            engine.state.feed.next_action(next_timer_time, py, wakeup)
        };

        match action {
            FeedAction::Wait => Ok(ProcessorResult::Loop),
            FeedAction::End => {
                self.finalize_current_timestamp(engine, py);
                Ok(ProcessorResult::Break)
            }
            FeedAction::Timer(_timestamp) => {
                if let Some(timer) = engine.timers.pop() {
                    // 引擎内部的日终结算定时器: 本身不转给策略; 真的结算了当日时, 发出
                    // 收盘后生命周期事件(after_trading)交给策略。
                    if timer.is_day_close() {
                        if timer.timestamp > self.last_timestamp {
                            self.finalize_current_timestamp(engine, py);
                        }
                        // payload 格式由引擎自己写入; 用户定时器不能使用该前缀
                        // (add_timer/schedule 会拒绝), 解析失败就忽略。
                        if let Ok(day) = NaiveDate::parse_from_str(
                            &timer.payload[crate::model::timer::DAY_CLOSE_TIMER_PREFIX.len()..],
                            "%Y-%m-%d",
                        ) && engine.last_settled_trading_day.is_none_or(|s| s < day)
                        {
                            // 只结算晚于已结算进度的交易日: 残留的旧交易日定时器不回头
                            // 结算、不让进度回退。
                            //
                            // 实盘按日历登记的收盘定时器所属交易日没有任何行情(未开日)时,
                            // 先按行情开日的同一流程开日(推进当前交易日、记入已开交易日),
                            // 再与有行情日一样结算: 结算了就算开过。
                            if engine.state.feed.is_live()
                                && engine.current_trading_day.is_none_or(|cur| cur < day)
                            {
                                open_trading_day(engine, py, strategy, day, timer.timestamp)?;
                                if let Some((_, end)) = engine.current_day_span
                                    && engine.trading_day_ends.last().map(|(d, _)| *d) != Some(day)
                                {
                                    engine.trading_day_ends.push((day, end));
                                }
                                engine.scheduled_day_close = Some(day);
                            }
                            // 结算时刻是会话收盘, 不是定时器时刻(实盘有宽限)。
                            let close_ts =
                                match (engine.current_trading_day, engine.current_day_span) {
                                    (Some(cur), Some((_, end))) if cur == day => end,
                                    _ => engine
                                        .session_resolver
                                        .as_ref()
                                        .and_then(|r| r.session_day_end(day).ok())
                                        .unwrap_or(timer.timestamp - 1),
                                };
                            // 回测数据在盘中耗尽(没有收盘时刻的行情)时当日并未收盘:
                            // 不结算, 留给收尾路径记期末快照; 同日续跑时由续跑段收盘结算。
                            let feed_exhausted = !engine.state.feed.is_live()
                                && self.peek_market_timestamp(engine).is_none();
                            if day_close_reached(
                                feed_exhausted,
                                engine.current_trading_day,
                                engine.last_event_ts_in_day,
                                day,
                                close_ts,
                            ) {
                                // 收盘时刻的 bar 缺失时, 当日已结束的窗口在结算前闭合派发
                                // (窗口 → 结算 → on_after_trading)。
                                dispatch_day_close_windows(engine, py, strategy, day, close_ts)?;
                                run_day_close_settlement(engine, py, day, close_ts);
                                engine.last_settled_trading_day = Some(day);
                                // replay 收尾: 末日已结算, on_after_trading 派发后结束会话。
                                if let Some(close) = engine.live_replay_close.as_mut()
                                    && day >= close.day
                                {
                                    close.settled = true;
                                }
                                // 没有策略要收盘后事件(未重写钩子且无过期单/到期事件
                                // 要送达)时不发出, 省一次 Python 派发。
                                let dispatch = engine.should_dispatch_lifecycle(
                                    crate::model::timer::LIFECYCLE_AFTER_TRADING,
                                );
                                if dispatch {
                                    emit_after_trading(engine, day, timer.timestamp)?;
                                }
                                // 回测: 按下一个行情事件所属交易日串联生命周期(数据耗尽
                                // 则不排); 实盘在 before_trading 触发时排下一交易日。
                                if !engine.state.feed.is_live()
                                    && let Some(next_ts) = self.peek_market_timestamp(engine)
                                {
                                    engine
                                        .schedule_lifecycle_for_event(next_ts, timer.timestamp)?;
                                }
                                return Ok(if dispatch {
                                    ProcessorResult::Next
                                } else {
                                    ProcessorResult::Loop
                                });
                            }
                        }
                        return Ok(ProcessorResult::Loop);
                    }
                    // 回测数据耗尽后不再触发盘前/开始交易(只为有数据的交易日、且在数据
                    // 结束前触发; 收盘后事件只在当日真的结算时发出)。
                    if !engine.state.feed.is_live()
                        && self.peek_market_timestamp(engine).is_none()
                        && timer.lifecycle().is_some_and(|(kind, _)| {
                            kind != crate::model::timer::LIFECYCLE_AFTER_TRADING
                        })
                    {
                        return Ok(ProcessorResult::Loop);
                    }
                    // Invariant: finalize the current timestamp before any timer
                    // advances the clock past it. Previously only framework
                    // cross-section timers did this; user timers
                    // (add_daily_timer / schedule) skipped it, so same-cycle
                    // deferred orders were stranded — the timer's on_event wiped
                    // the slice-tracking registry before the slice was ever
                    // finalized, leaving phantom New buys that zeroed out free
                    // margin and froze trading permanently (issue #329). Framework
                    // cross-section timers are scheduled at source_ts + 1, so they
                    // always satisfy this condition and keep their prior behavior.
                    if timer.timestamp > self.last_timestamp {
                        self.finalize_current_timestamp(engine, py);
                    }
                    // 属于当前时间片的定时器(不晚于本片时间戳, 或框架截面定时器
                    // source_ts + 1 且 source_ts 即本片)沿用本片各品种按 bar 区间求得的
                    // 时段: ctx.session 取其中优先级最高者, 与撮合(SessionView 先查本片)
                    // 一致。其余定时器(用户 schedule 等)在本片之后, 清空本片后
                    // ctx.session 取定时器时刻的会话级时段, 撮合按订单品种在定时器时刻
                    // 解析(上一片已在上面 finalize)。
                    //
                    // 生命周期定时器(盘前/开始交易)不属于任何时间片, 同样清空后按时刻求。
                    let belongs = timer_belongs_to_slice(&timer, self.last_timestamp);
                    if !belongs {
                        std::sync::Arc::make_mut(&mut engine.slice_sessions).clear();
                    }
                    let session = timer_session(engine, timer.timestamp, timer.is_lifecycle())?;
                    if engine.state.feed.is_live() {
                        engine.chain_live_lifecycle(&timer)?;
                    }
                    // 生命周期事件只在有策略要它时派发(见 should_dispatch_lifecycle);
                    // 否则在引擎内消费掉(上面已完成实盘串联), 不推进时钟。
                    if let Some((kind, _)) = timer.lifecycle()
                        && !engine.should_dispatch_lifecycle(kind)
                    {
                        return Ok(ProcessorResult::Loop);
                    }
                    engine.clock.update(timer.timestamp, session);
                    engine.current_event = Some(Event::Timer(timer));
                }
                Ok(ProcessorResult::Next)
            }
            FeedAction::Event(event) => {
                let event = *event;
                let is_sim_tick = engine.simulate_ticks && matches!(event, Event::Tick(_));

                // 未收盘 K 线: 不是行情, 就地交给策略做指标试算后丢弃。必须在下面
                // 任何时间片/时钟/计数逻辑之前返回——它的时间戳是这一桶将来的收盘
                // 时刻, 晚于当前时刻。白名单口径与下面的行情事件一致。
                if let Event::FormingBar(bar) = &event {
                    let allowed = engine
                        .symbol_whitelist
                        .as_ref()
                        .is_none_or(|whitelist| whitelist.contains(bar.symbol.as_str()));
                    if allowed {
                        engine.dispatch_forming_bar(py, strategy, bar)?;
                    }
                    return Ok(ProcessorResult::Loop);
                }

                // 行情源交易日: 与前后行情同序在此处理(校验/修正日历), 不是行情,
                // 不进时间片、不派发给策略。修正只发生在所涉交易日尚未开日时, 被改动
                // 的日子都晚于当前时间片, 故本片 slice_sessions 不受影响、无需清空。
                if let Event::TradingDayHint {
                    timestamp,
                    trading_day,
                    source,
                } = &event
                {
                    engine.apply_source_trading_day(*timestamp, *trading_day, source)?;
                    return Ok(ProcessorResult::Loop);
                }

                // 标的白名单: 用户显式传了 symbols 时只放行白名单内的标的。
                // 返回 Loop = 丢弃本事件、去取下一个, 与下面
                // `timestamp <= engine.snapshot_time` 的处理方式一致。
                // 放在最前面是有意的: 白名单外的事件不该影响 last_timestamp、
                // seen_symbols、bar_count 等任何时间片状态, 否则它们仍会
                // 参与批次边界与进度计算。
                if let Some(whitelist) = &engine.symbol_whitelist {
                    let event_symbol = match &event {
                        Event::Bar(b) => Some(b.symbol.as_str()),
                        Event::Tick(t) => Some(t.symbol.as_str()),
                        _ => None,
                    };
                    if let Some(symbol) = event_symbol
                        && !whitelist.contains(symbol)
                    {
                        // 只计数, 不逐事件打日志(见 `whitelist_filtered_event_count`
                        // 字段文档) —— 会话结束时 `Engine::run` 汇总报一条 info。
                        engine.whitelist_filtered_event_count += 1;
                        return Ok(ProcessorResult::Loop);
                    }
                }

                let timestamp = match &event {
                    Event::Bar(b) => b.timestamp,
                    Event::Tick(t) => t.timestamp,
                    _ => 0,
                };

                if timestamp <= engine.snapshot_time {
                    return Ok(ProcessorResult::Loop);
                }

                if let Some(close) = engine.live_replay_close.as_mut()
                    && timestamp >= close.last_event_ns
                {
                    close.last_event_seen = true;
                }

                if self.last_timestamp != 0 && timestamp > self.last_timestamp {
                    self.finalize_current_timestamp(engine, py);
                    self.seen_symbols.clear();
                    self.tradable_symbols.clear();
                    self.slice_has_bar = false;
                    self.current_symbol_events.clear();

                    // 模拟 tick 不计 bar_count、不发进度(spec S13); 首根 K 线与关闭开关时
                    // 一样不计(见 sim_bar_seen)。
                    if engine.is_active_timestamp(timestamp)
                        && !is_sim_tick
                        && !(engine.simulate_ticks && !self.sim_bar_seen)
                    {
                        engine.bar_count += 1;
                        if let Some(pb) = &engine.progress_bar {
                            pb.inc(1);
                        }
                        let mut progress_payload = HashMap::new();
                        progress_payload.insert("processed", engine.bar_count.to_string());
                        progress_payload.insert("total", engine.progress_total_steps.to_string());
                        engine.emit_stream_event(py, "progress", None, "info", progress_payload);
                    }
                }
                if timestamp > self.last_timestamp {
                    // 新时间片(上一片已 finalize): 上一片各品种的时段作废。
                    std::sync::Arc::make_mut(&mut engine.slice_sessions).clear();
                }
                self.last_timestamp = timestamp;

                // 本事件品种的时段: 按 bar 区间 (interval_start, ts] 求(tick 按时刻)。
                let (event_symbol, interval_start) = match &event {
                    Event::Bar(b) => (b.symbol.as_str(), b.interval_start),
                    Event::Tick(t) => (t.symbol.as_str(), None),
                    _ => ("", None),
                };
                // 模拟 tick 的时段取所属 K 线的(spec S7), 不按时刻另算。
                let session = match sim_session {
                    Some(session) => session,
                    None => engine.event_session(event_symbol, interval_start, timestamp)?,
                };
                // 每个品种最多告警一次, 全局最多 CLOSED_SESSION_WARN_LIMIT 条; 其余品种
                // 只记入集合, 由 Engine::run 结束时汇总一条(多品种回测不刷屏)。
                // 实盘收盘宽限期内的行情本就在收盘后、归当日, 不是时间戳问题, 不告警。
                if session == TradingSession::Closed && engine.live_grace_day(timestamp).is_none() {
                    engine.closed_session_event_count += 1;
                    if !engine.closed_session_warned.contains(event_symbol) {
                        engine
                            .closed_session_warned
                            .insert(event_symbol.to_string());
                        if engine.closed_session_warned.len()
                            <= crate::engine::core::CLOSED_SESSION_WARN_LIMIT
                        {
                            // 期货默认表无夜盘、行情在夜盘时间: 换成列出夜盘模板的提示。
                            let tail = engine
                                .futures_night_hint(event_symbol, timestamp)
                                .unwrap_or_else(|| {
                                    "如确为夜盘等时段，请用 sessions= 指定时段模板（如 {\"au\": \"CN_FUTURES_NIGHT_0230\"}）".to_string()
                                });
                            log::warn!(
                                "标的 {} 在 {} 的行情落在闭市时段，期间不会撮合成交。请检查时间戳：DataFrame 中无时区的时间按 timezone= 指定的时区解释（默认 Asia/Shanghai），时区不符时请改 timezone= 或先 tz_localize 到交易所时区；手工构造的 Bar 与整数时间戳是 UTC 纳秒，请由带时区的时间换算（如 pd.Timestamp(\"2024-01-02 15:00\", tz=\"Asia/Shanghai\").value）；日期不在交易日历内、时刻落在夜间或午休也会如此。{}",
                                event_symbol,
                                engine.local_datetime_text(timestamp),
                                tail
                            );
                        }
                    }
                }
                let slice = std::sync::Arc::make_mut(&mut engine.slice_sessions);
                match slice.get_mut(event_symbol) {
                    Some(slot) => *slot = session,
                    None => {
                        slice.insert(event_symbol.to_string(), session);
                    }
                }
                engine.clock.update(timestamp, session);

                // 开日: 第一个属于新会话交易日的(活跃)事件。日终结算不在这里做,
                // 而是挂在该交易日收盘后的内部定时器上(回测 +1ns, 实盘留宽限;
                // 见 Timer 分支与 `day_close_timer_timestamp`)。
                //
                // 实盘收盘宽限期内到达的行情仍归当日(`Engine::live_grace_day`, 由
                // `trading_day_for` 判定), 不开下一交易日; 记下归属的交易日供窗口聚合。
                let mut grace_day = None;
                engine.trusted_close_marker = None;
                engine.current_event_day_settled = false;
                if engine.is_active_timestamp(timestamp) {
                    // 事件自己解析出的交易日(含 Task 1 宽限归属), 乱序改判之前
                    let resolved_day = engine.trading_day_for(timestamp)?;
                    let day = event_trading_day(engine.current_trading_day, resolved_day);
                    if engine.current_trading_day != Some(day) {
                        open_trading_day(engine, py, strategy, day, timestamp)?;
                    }
                    if engine.current_day_span.is_none() {
                        // 从存档恢复后同一交易日内续跑：重建当日跨度以登记收盘定时器
                        engine.current_day_span =
                            Some(session_day_span_for(engine, day, timestamp)?);
                    }
                    // 记下开过的交易日与收盘时刻，供日收益/日权益按交易日分组
                    if let Some((_, end)) = engine.current_day_span
                        && engine.trading_day_ends.last().map(|(d, _)| *d) != Some(day)
                    {
                        engine.trading_day_ends.push((day, end));
                    }
                    // 实盘已按交易日历为当日登记过收盘定时器时按键去重, 不重复登记。
                    if engine.scheduled_day_close != Some(day)
                        && engine.last_settled_trading_day != Some(day)
                        && let Some((_, end)) = engine.current_day_span
                    {
                        let close_timer = engine.day_close_timer_timestamp(end);
                        engine.push_day_close_timer(day, close_timer);
                        engine.scheduled_day_close = Some(day);
                    }
                    // 实盘: 当日已结算后才到的(收盘前)行情, 不再改动当日的结算价与权益
                    engine.current_event_day_settled =
                        engine.state.feed.is_live() && engine.last_settled_trading_day == Some(day);
                    // 聚合器收盘钳制的收盘 bar: 结构校验通过才信任其收盘价标记
                    if let Event::Bar(b) = &event {
                        engine.trusted_close_marker =
                            accept_close_marker(engine, b, Some((resolved_day, day)));
                    }
                    // 归当日但晚于收盘: 只有实盘收盘宽限期内的行情如此。
                    if engine.event_in_live_grace(timestamp) {
                        // 结算价仍取收盘时刻的最新价(Ruling S8-1): 首个宽限行情更新
                        // 最新价之前留一份, 结算时按它计价。
                        if engine.day_close_prices.as_ref().map(|(d, _)| *d) != Some(day) {
                            let prices = engine
                                .last_prices
                                .read()
                                .expect("last_prices 读锁被污染")
                                .clone();
                            engine.day_close_prices = Some((day, prices));
                        }
                        grace_day = Some(day);
                    } else {
                        // 宽限期内的行情处于闭市、不参与当日撮合: 不算"当日最后一个
                        // 行情事件"(NextOpen Day 单的过期豁免按它判)。
                        engine.last_event_ts_in_day = Some(timestamp);
                        // 聚合器收盘钳制的 bar(实盘, 已通过结构校验): 时间戳是收盘,
                        // close 却含收盘后宽限期内的价格; 它携带不晚于收盘的最后价格,
                        // 结算价取该值。宽限期内没有别的行情时快照还不存在: 先按当前
                        // 最新价建立。
                        let clamped_close = engine.trusted_close_marker;
                        if clamped_close.is_some()
                            && engine.day_close_prices.as_ref().map(|(d, _)| *d) != Some(day)
                        {
                            let prices = engine
                                .last_prices
                                .read()
                                .expect("last_prices 读锁被污染")
                                .clone();
                            engine.day_close_prices = Some((day, prices));
                        }
                        // 结算价快照建立后才到的收盘前行情(乱序到达): 它仍是收盘时刻
                        // 之前的价格, 写进快照, 结算价取不晚于收盘的最后价格。当日已
                        // 结算后才到的不再写: 快照此后只用于期末点计价。
                        if !engine.current_event_day_settled
                            && let Some((d, prices)) = engine.day_close_prices.as_mut()
                            && *d == day
                        {
                            let priced = match &event {
                                Event::Bar(b) => {
                                    Some((b.symbol.as_str(), clamped_close.unwrap_or(b.close)))
                                }
                                Event::Tick(t) => Some((t.symbol.as_str(), t.price)),
                                _ => None,
                            };
                            if let Some((symbol, price)) = priced {
                                match prices.get_mut(symbol) {
                                    Some(slot) => *slot = price,
                                    None => {
                                        prices.insert(symbol.to_string(), price);
                                    }
                                }
                            }
                        }
                    }
                } else if let Event::Bar(b) = &event {
                    // 不在会话运行区间内的 bar: 标记无从生效, 带保留键时只告警
                    accept_close_marker(engine, b, None);
                }

                if let Event::Bar(ref b) = event {
                    self.slice_has_bar = true;
                    if engine.simulate_ticks {
                        self.sim_bar_seen = true;
                        restore_prices_before_sim_ticks(engine, &mut self.sim_saved_prices);
                    }
                    self.seen_symbols.insert(b.symbol.clone());
                    // 集合竞价时段的零量 bar(竞价期快照、09:25～09:30 静默期)不是停牌:
                    // 本就不连续撮合, 不能据此把排队的单当作停牌拒掉。
                    if b.volume > Decimal::ZERO
                        || matches!(
                            session,
                            TradingSession::OpeningAuction
                                | TradingSession::AuctionHold
                                | TradingSession::ClosingAuction
                        )
                    {
                        self.tradable_symbols.insert(b.symbol.clone());
                    }
                    self.current_symbol_events
                        .insert(b.symbol.clone(), Event::Bar(b.clone()));
                    // Update History Buffer, 并把基础 bar 喂给窗口聚合器。闭合的窗口 bar
                    // 只写历史 + 暂存待派发: 不进 feed、不成为 Event、不动 last_prices。
                    // 该标的的历史被 replace_bar_history 整体替换过、且新历史已含这根
                    // bar 时不再写历史、不再喂聚合器; 它仍是一根真实送达的行情, 事件照常
                    // 派发给策略, 持仓的最大浮盈、浮亏照常统计。
                    if let Ok(mut buffer) = engine.history_buffer.write() {
                        let covered = buffer.covered_by_replacement(&b.symbol, b.timestamp);
                        let row = if covered {
                            Some((
                                b.timestamp,
                                b.high.to_f64().unwrap_or(0.0),
                                b.low.to_f64().unwrap_or(0.0),
                            ))
                        } else {
                            buffer.update(b)
                        };
                        if let Some((ts, high, low)) = row {
                            engine
                                .state
                                .order_manager
                                .trade_tracker
                                .observe_history_row(
                                    &b.symbol,
                                    crate::analysis::HistorySeries::Bar,
                                    ts,
                                    high,
                                    low,
                                );
                        }
                        if !covered {
                            let closed = engine
                                .window_aggregator
                                .write()
                                .expect("window_aggregator 写锁被污染")
                                .update_in_day(b, grace_day);
                            for window_bar in &closed {
                                buffer.update_window(window_bar);
                            }
                            engine.pending_window_bars.extend(closed);
                        }
                    }
                    // println!("DataProcessor: Bar Symbol={}, TS={}", b.symbol, b.timestamp);
                } else if let Event::Tick(ref t) = event {
                    // 模拟 tick 的价格由策略阶段写进最新价; 先记下写之前的值。
                    if is_sim_tick && !self.sim_saved_prices.contains_key(&t.symbol) {
                        let before = engine
                            .last_prices
                            .read()
                            .expect("last_prices 读锁被污染")
                            .get(&t.symbol)
                            .copied();
                        self.sim_saved_prices.insert(t.symbol.clone(), before);
                    }
                    self.current_symbol_events
                        .insert(t.symbol.clone(), Event::Tick(t.clone()));
                    // tick 撮合不看成交量(execution/common.rs), 有 tick 即本片可成交:
                    // 否则纯 tick 回测里跨片排队的 NextOpen 单(如竞价时段下的单)会在
                    // reject_missing_symbol_orders 被当作停牌拒掉。
                    if !self.tradable_symbols.contains(&t.symbol) {
                        self.tradable_symbols.insert(t.symbol.clone());
                    }
                    // 模拟 tick 不登记为 tick 驱动标的(停牌拒单照 bar 语义)。
                    if !is_sim_tick && !self.tick_symbols.contains(&t.symbol) {
                        self.tick_symbols.insert(t.symbol.clone());
                    }
                    // tick 是本时间戳该 symbol 的真实行情, 必须登记为"已见"——否则
                    // fill_missing_bars 会把它当成缺失并合成一根退化 bar, 导致每个
                    // tick 被双写历史(一次 update_tick, 一次合成 bar)。
                    self.seen_symbols.insert(t.symbol.clone());
                    // tick 也写入历史缓冲区: 否则纯 tick 回测下 get_history 恒为空,
                    // 且是静默的(不报错也不工作)。tick 以退化 bar 写入。
                    // 模拟 tick 不写: 历史只有 K 线序列(spec S13)。
                    if !is_sim_tick
                        && let Ok(mut buffer) = engine.history_buffer.write()
                        && let Some((ts, high, low)) = buffer.update_tick(t)
                    {
                        engine
                            .state
                            .order_manager
                            .trade_tracker
                            .observe_history_row(
                                &t.symbol,
                                crate::analysis::HistorySeries::Tick,
                                ts,
                                high,
                                low,
                            );
                    }
                }

                engine.current_event = Some(event);
                if engine.is_active_timestamp(timestamp)
                    && let Some(current) = engine.current_event.clone()
                {
                    match current {
                        Event::Bar(b) => {
                            let mut payload = HashMap::new();
                            payload.insert("timestamp", b.timestamp.to_string());
                            payload.insert("close", b.close.to_string());
                            payload.insert("volume", b.volume.to_string());
                            engine.emit_stream_event(
                                py,
                                "bar",
                                Some(b.symbol.as_str()),
                                "info",
                                payload,
                            );
                        }
                        // 模拟 tick 不发 tick 流事件。
                        Event::Tick(t) if !is_sim_tick => {
                            let mut payload = HashMap::new();
                            payload.insert("timestamp", t.timestamp.to_string());
                            payload.insert("price", t.price.to_string());
                            payload.insert("volume", t.volume.to_string());
                            engine.emit_stream_event(
                                py,
                                "tick",
                                Some(t.symbol.as_str()),
                                "info",
                                payload,
                            );
                        }
                        _ => {}
                    }
                }
                Ok(ProcessorResult::Next)
            }
        }
    }
}

/// simulate_ticks: 传给 `simulated_ticks` 的"上一个行情事件时间"。K 线晚于当前交易日
/// 收盘(或尚未开过交易日)时取它与这根 K 线所属交易日区间起点(上一交易日收盘)的较大者,
/// 四个模拟 tick 于是都严格晚于该收盘, 不会落进前一交易日、夹在它的日终结算前后
/// (spec S5)。取不到区间(日历越界)时退回当前交易日的收盘时刻。
fn sim_tick_floor(engine: &mut Engine, bar_ts: i64, last_ts: i64) -> PyResult<i64> {
    let current_end = engine.current_day_span.map(|(_, end)| end);
    if current_end.is_some_and(|end| bar_ts <= end) {
        return Ok(last_ts);
    }
    engine.ensure_session_resolver()?;
    let resolver = engine.session_resolver.as_ref().expect("刚构造");
    let day_start = resolver
        .session_trading_day(bar_ts)
        .and_then(|day| resolver.session_day_span(day))
        .map(|(start, _)| start)
        .ok()
        .or(current_end);
    Ok(day_start.map_or(last_ts, |start| last_ts.max(start)))
}

/// simulate_ticks: 本组第一根 K 线到来时, 把模拟 tick 写过的最新价还原成它们之前
/// 的值(之前没有的删去)。随后各 K 线照常在策略阶段写入收盘价。
fn restore_prices_before_sim_ticks(
    engine: &mut Engine,
    saved: &mut HashMap<String, Option<Decimal>>,
) {
    if saved.is_empty() {
        return;
    }
    let mut prices = engine.last_prices.write().expect("last_prices 写锁被污染");
    for (symbol, before) in saved.drain() {
        match before {
            Some(price) => {
                prices.insert(symbol, price);
            }
            None => {
                prices.remove(&symbol);
            }
        }
    }
    drop(prices);
    engine.prices_revision.bump();
}

/// simulate_ticks 打开时行情源里出现真实 tick 的报错。
fn real_tick_error() -> PyErr {
    PyValueError::new_err(
        "simulate_ticks=True 时数据里不能有真实 tick: 模拟 tick 由引擎按 K 线生成",
    )
}

/// 定时器事件的会话时段: 本时间片有品种时段时取其中优先级最高者(与撮合先查本片
/// 一致), 否则取定时器时刻的会话级时段。
///
/// 普通定时器按时刻前 1ns 求(与行情同口径); 生命周期事件(`at_instant`)按事件时刻
/// 本身求——收盘后事件在收盘 + 1ns, 应为闭市而不是收盘竞价/连续竞价。
fn timer_session(engine: &mut Engine, ts: i64, at_instant: bool) -> PyResult<TradingSession> {
    if let Some(best) = engine
        .slice_sessions
        .values()
        .copied()
        .max_by_key(|s| crate::calendar::resolver::rank(*s))
    {
        return Ok(best);
    }
    engine.ensure_session_resolver()?;
    Ok(engine
        .session_resolver
        .as_ref()
        .map_or(TradingSession::Continuous, |r| {
            // session_level_instant 取前 1ns, 按事件时刻本身求时传 ts + 1。
            r.session_level_instant(if at_instant { ts.saturating_add(1) } else { ts })
        }))
}

/// 日终结算完成后发出交易日 `day` 的收盘后生命周期事件(策略可见的定时器事件),
/// 时刻为收盘定时器时刻 `ts`。它晚于本时间片, 清空本片时段后按时刻求。
fn emit_after_trading(engine: &mut Engine, day: NaiveDate, ts: i64) -> PyResult<()> {
    std::sync::Arc::make_mut(&mut engine.slice_sessions).clear();
    let session = timer_session(engine, ts, true)?;
    engine.clock.update(ts, session);
    engine.current_event = Some(Event::Timer(crate::model::Timer {
        timestamp: ts,
        payload: crate::model::timer::lifecycle_payload(
            crate::model::timer::LIFECYCLE_AFTER_TRADING,
            day,
        ),
        owner: None,
    }));
    Ok(())
}

/// 定时器是否属于时间戳为 `slice_ts` 的时间片(撮合时沿用该片各品种的时段)。
fn timer_belongs_to_slice(timer: &crate::model::Timer, slice_ts: i64) -> bool {
    if timer.timestamp <= slice_ts {
        return true;
    }
    // 框架截面定时器: `__framework_cross_section__|<day>|<source_ts>`, 在 source_ts + 1
    // 触发, 成交时刻按 source_ts 计(见 execution/common.rs)。
    timer
        .payload
        .strip_prefix("__framework_cross_section__|")
        .and_then(|rest| rest.rsplit('|').next())
        .and_then(|v| v.parse::<i64>().ok())
        == Some(slice_ts)
}

/// 收盘价标记被忽略的原因: 不是钳制的收盘 bar(用户数据同名列、第三方网关等)。
const MARKER_NOT_CLAMPED: &str = "not_clamped";
/// 收盘价标记被忽略的原因: 钳制 bar 在当日结算或下一交易日开始之后才到达。
const MARKER_LATE: &str = "late";

/// 校验 bar 携带的收盘价标记 `extra["__akq_close_price"]`, 通过时返回标记价。
///
/// 只有实盘 BarAggregator 收盘钳制的收盘 bar 才信任, 结构上须全部满足: 实盘行情;
/// 标记为有限正数; 有 `interval_start` 且早于时间戳; 时间戳恰为该品种所属交易日的
/// 收盘; 当前交易日就是这根 bar 自己解析出的交易日(未被乱序改判); 当日尚未结算。
/// 不满足时忽略标记(bar 按普通行情处理), 每个(品种, 原因)告警一次。
/// `days` 为 `(解析出的交易日, 归属的交易日)`; 不在会话运行区间内的 bar 传 `None`。
fn accept_close_marker(
    engine: &mut Engine,
    bar: &Bar,
    days: Option<(NaiveDate, NaiveDate)>,
) -> Option<Decimal> {
    use crate::data::aggregator::BAR_CLOSE_PRICE_KEY;
    let raw = *bar.extra.get(BAR_CLOSE_PRICE_KEY)?;
    let not_clamped = || {
        format!(
            "{} 的 bar（时间戳 {}）带有框架保留的 extra 键 {BAR_CLOSE_PRICE_KEY}（实盘 BarAggregator 收盘钳制专用），但它不是收盘钳制的收盘 bar（须为实盘行情、带 interval_start、时间戳恰为该品种交易日收盘），已忽略该键；如果是数据里的同名列，请改用其他列名",
            bar.symbol, bar.timestamp
        )
    };
    let symbol_close = engine.session_resolver.as_ref().and_then(|r| {
        let asset_type = r.registered_asset_type(&bar.symbol);
        r.symbol_day_span(&bar.symbol, asset_type, bar.timestamp)
            .ok()
            .map(|(_, _, close, _)| close)
    });
    let price = Decimal::from_f64(raw).filter(|p| raw.is_finite() && *p > Decimal::ZERO);
    let verdict: Result<Decimal, (&'static str, String)> = match (days, price) {
        (Some((resolved, day)), Some(price))
            if engine.state.feed.is_live()
                && bar.interval_start.is_some_and(|s| s < bar.timestamp)
                && symbol_close == Some(bar.timestamp) =>
        {
            if engine.last_settled_trading_day == Some(day) {
                Err((
                    MARKER_LATE,
                    format!(
                        "{} 的收盘钳制 bar（交易日 {day}）在当日结算之后才到达，已忽略其收盘价标记，当日已按收盘时刻的价格结算；如经常出现，请调大 run_live(day_close_delay=)",
                        bar.symbol
                    ),
                ))
            } else if resolved != day || engine.current_trading_day != Some(day) {
                Err((
                    MARKER_LATE,
                    format!(
                        "{} 的收盘钳制 bar（交易日 {resolved}）在交易日 {day} 开始之后才到达，已忽略其收盘价标记；请调大 run_live(day_close_delay=)，或检查自定义时段表收盘后到下一交易日开盘的间隔",
                        bar.symbol
                    ),
                ))
            } else {
                Ok(price)
            }
        }
        _ => Err((MARKER_NOT_CLAMPED, not_clamped())),
    };
    match verdict {
        Ok(price) => Some(price),
        Err((reason, message)) => {
            if engine
                .close_marker_warned
                .insert((bar.symbol.clone(), reason))
            {
                log::warn!("{message}");
            }
            None
        }
    }
}

/// 事件所属的交易日。乱序到达(解析出的交易日早于当前交易日, 如实盘迟到的上一
/// 交易日行情)时按当前交易日处理: 不让 `current_trading_day` 倒退, 也不触发结算。
fn event_trading_day(current: Option<NaiveDate>, resolved: NaiveDate) -> NaiveDate {
    match current {
        Some(cur) if resolved < cur => cur,
        _ => resolved,
    }
}

/// 开交易日 `day`(时刻 `timestamp`): 上一交易日未结算时先补结算, 处理公司行动,
/// 推进 `current_trading_day` 与当日跨度。行情事件开日与实盘按日历结算无行情日
/// (见 Timer 分支)共用。
fn open_trading_day(
    engine: &mut Engine,
    py: Python<'_>,
    strategy: &crate::engine::strategy_handler::StrategyHandle,
    day: NaiveDate,
    timestamp: i64,
) -> PyResult<()> {
    // 上一交易日未结算(实盘漏触发等): 先补结算。已结算进度晚于它
    // (实盘按日历结算了其后无行情的交易日)时不回头重复结算。
    if let Some(prev) = engine.current_trading_day
        && engine.last_settled_trading_day.is_none_or(|s| s < prev)
    {
        // 收盘时刻: 优先用已登记的跨度; 从存档恢复后跨度为空,
        // 取该交易日的会话收盘, 不退化为本事件时间戳。
        let close = match engine.current_day_span {
            Some((_, end)) => end,
            None => engine
                .session_resolver
                .as_ref()
                .expect("run() 已构造")
                .session_day_end(prev)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        };
        dispatch_day_close_windows(engine, py, strategy, prev, close)?;
        run_day_close_settlement(engine, py, prev, close);
        engine.last_settled_trading_day = Some(prev);
        // 收盘后生命周期事件以本事件时刻压入, 在本事件处理之后触发
        // (比正常路径晚一个事件, Ruling S4-1)。
        engine.timers.push(crate::model::Timer {
            timestamp,
            payload: crate::model::timer::lifecycle_payload(
                crate::model::timer::LIFECYCLE_AFTER_TRADING,
                prev,
            ),
            owner: None,
        });
    }
    // 公司行动(拆股/分红): 处理日期落在 (上次处理到的日期, day] 的全部
    // 行动, 落在非交易日(周末、节假日)的顺延到其后第一个交易日开日。
    // 首个交易日从首个事件的本地日期起算(不回溯数据开始前的行动)。
    let corp_from = match engine.last_corp_action_date {
        Some(last) => last.succ_opt().unwrap_or(last),
        None => engine.local_date_from_ns(timestamp).min(day),
    };
    engine.corporate_action_manager.process_range(
        corp_from,
        day,
        &mut engine.state.portfolio,
        &mut engine.state.order_manager.trade_tracker,
    );
    engine.last_corp_action_date = Some(day);
    engine.current_trading_day = Some(day);
    engine.current_day_span = Some(session_day_span_for(engine, day, timestamp)?);
    engine.last_event_ts_in_day = None;
    Ok(())
}

/// 交易日 `day` 的区间 `(上一交易日收盘, 本交易日收盘]`。本交易日收盘取不到(如日历
/// 越界)时报错; 只有"上一交易日"不在用户日历里(日历恰从首个数据日开始)时, 下界
/// 退化为本事件时间戳 - 1 —— 下界只用于 `trading_day_for` 的区间缓存, 时间单调前进,
/// 不会再有更早的事件需要命中它。
fn session_day_span_for(engine: &Engine, day: NaiveDate, ts: i64) -> PyResult<(i64, i64)> {
    let resolver = engine.session_resolver.as_ref().expect("run() 已构造");
    let end = resolver
        .session_day_end(day)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    match resolver.session_day_span(day) {
        Ok(span) => Ok(span),
        Err(CalendarError::OutOfRange { .. }) => Ok((ts - 1, end)),
        Err(e) => Err(PyValueError::new_err(e.to_string())),
    }
}

/// 日终结算前闭合交易日 `day` 已结束的在形成窗口(日内窗口标签不晚于收盘、当日
/// 日线窗口)并派发: 收盘时刻的 bar 缺失(如数据止于 14:56)时, 窗口不拖到下一交易日
/// 第一根 bar 才派发。闭合的窗口从聚合器移除, 只派发一次; 写历史先于派发, 与数据
/// 阶段同序。
fn dispatch_day_close_windows(
    engine: &mut Engine,
    py: Python<'_>,
    strategy: &crate::engine::strategy_handler::StrategyHandle,
    day: NaiveDate,
    close_ts: i64,
) -> PyResult<()> {
    let closed = engine
        .window_aggregator
        .write()
        .expect("window_aggregator 写锁被污染")
        .close_through_day(day, close_ts);
    if closed.is_empty() && engine.pending_window_bars.is_empty() {
        return Ok(());
    }
    if let Ok(mut buffer) = engine.history_buffer.write() {
        for bar in &closed {
            buffer.update_window(bar);
        }
    }
    // 尚未派发的(同一时间步更早闭合的)在前
    let mut bars = std::mem::take(&mut engine.pending_window_bars);
    bars.extend(closed);
    // 派发期间时钟与当前事件置为收盘时刻(时段沿用最后事件的时段): 策略上下文的
    // 当前时刻取自当前事件, 窗口回调里的 now 是窗口标签, 回调中下的单按收盘时刻计
    // 创建时间, 与收盘 bar 存在时的行为一致。派发后还原(原因同
    // run_day_close_settlement), 派发出错时也还原。
    let previous_clock = (engine.clock.timestamp(), engine.clock.session);
    let previous_event = engine.current_event.take();
    engine.clock.update(close_ts, engine.clock.session);
    engine.current_event = Some(Event::Timer(crate::model::Timer {
        timestamp: close_ts,
        payload: "__day_close_windows__".to_string(),
        owner: None,
    }));
    let result = engine.dispatch_window_bars(py, strategy, bars);
    engine.current_event = previous_event;
    if let (Some(prev_ts), prev_session) = previous_clock {
        engine.clock.update(prev_ts, prev_session);
    }
    result
}

/// 交易日 `day` 的日终结算：到期 → 利息与强平 → T+1 → Day 单过期 → 流事件 → 快照。
/// `close_ts` 为会话收盘时刻（快照与流事件时间戳）。
fn run_day_close_settlement(engine: &mut Engine, py: Python<'_>, day: NaiveDate, close_ts: i64) {
    // 流事件信封的 ts 取 flush 时的 clock: 先把结算前已缓冲的事件按原时钟发出,
    // 结算期间把 clock 置为收盘时刻, 结算结束再 flush 一次, 结算产生的
    // settlement/risk/expiry 事件就都带收盘时刻。
    engine.flush_stream_events(py);
    let previous_clock = (engine.clock.timestamp(), engine.clock.session);
    let session = engine.clock.session;
    engine.clock.update(close_ts, session);

    // 实盘收盘宽限期内已有行情更新了最新价: 结算期间换回收盘时刻的最新价
    // (Ruling S8-1), 结算后再换回最新价。
    // 快照保留(不 take): 会话在收盘后结束时, 结果期末点仍按它计价。
    // 实盘宽限期内没有行情(尚无快照)时, 以结算时的最新价补一份: 结算后才到的
    // 当日行情(晚到的钳制 bar 等)会更新最新价, 期末点不能按它计价。
    if engine.state.feed.is_live() && engine.day_close_prices.as_ref().map(|(d, _)| *d) != Some(day)
    {
        let prices = engine
            .last_prices
            .read()
            .expect("last_prices 读锁被污染")
            .clone();
        engine.day_close_prices = Some((day, prices));
    }
    let close_prices = engine
        .day_close_prices
        .as_ref()
        .filter(|(d, _)| *d == day)
        .map(|(_, prices)| prices.clone());
    let latest_prices = close_prices.map(|prices| {
        engine.prices_revision.bump();
        std::mem::replace(
            &mut *engine.last_prices.write().expect("last_prices 写锁被污染"),
            prices,
        )
    });

    settle_day_close(engine, py, day, close_ts);

    if let Some(latest) = latest_prices {
        *engine.last_prices.write().expect("last_prices 写锁被污染") = latest;
        engine.prices_revision.bump();
    }

    engine.flush_stream_events(py);
    // 结算结束后还原 clock(而不是停在收盘时刻): clock 是"最后处理到的事件时刻",
    // save_checkpoint 把它存为 current_time, 续跑时丢弃不晚于它的行情; 停在收盘会
    // 让同一交易日内续跑的行情被整段丢弃(test_window_checkpoint 等)。补结算路径
    // (开日时补上一交易日)发生在新事件已更新 clock 之后, 不还原则本事件的处理会
    // 倒退到上一交易日收盘。流事件已在上面 flush, 信封时间不受还原影响。
    if let (Some(prev_ts), prev_session) = previous_clock {
        engine.clock.update(prev_ts, prev_session);
    }
}

/// [`run_day_close_settlement`] 的结算步骤本体。
fn settle_day_close(engine: &mut Engine, py: Python<'_>, day: NaiveDate, close_ts: i64) {
    // 收盘竞价收尾(缺收盘时刻行情时按最后一个收盘竞价价统一撮合): 先于到期结算与
    // Day 单过期, 成交就地落地, 使收盘快照包含竞价成交。
    finalize_closing_auctions(engine, py, day, close_ts);
    // Settlement Manager (T+1, Option Expiry, Day Order Expiry)
    let mut expired_orders = Vec::new();
    // NextOpen(bar_offset == 1) 的 Day 单若创建于本交易日最后一个已处理行情事件
    // 当时或之后, 唯一的撮合机会是下一交易日的第一个事件, 本次结算不过期(当日没有
    // 行情事件时不适用)。
    // 同周期(bar_offset == 0)单在创建时的事件上已有撮合机会, 照常过期。
    // 收盘时刻及之后下的 Day 单(如收盘竞价结束的 15:00 bar 上下的单)属于下一交易日,
    // 不论成交模式都不在本次结算过期。
    let exempt_day_orders: HashSet<String> = engine
        .state
        .order_manager
        .active_orders
        .iter()
        .filter(|order| {
            order.time_in_force == crate::model::TimeInForce::Day
                && ((effective_execution_policy_for_order(engine, order).bar_offset == 1
                    // 当日没有任何行情(实盘按日历结算的无行情日)时 NextOpen 单在当日
                    // 也没有撮合机会可等, 不豁免, 与有行情日一样在所属交易日收盘过期。
                    && engine
                        .last_event_ts_in_day
                        .is_some_and(|last| order.created_at >= last))
                    // 收盘时刻及之后、在非连续竞价时段(如收盘竞价结束的 15:00 分钟 bar)
                    // 下的单当日没有撮合机会, 属于下一交易日。日线(整日区间, 连续竞价)
                    // 上下的单当日有撮合机会, 照常过期。
                    || (order.created_at >= close_ts
                        && engine.order_creation_sessions.contains_key(&order.id)))
        })
        .map(|order| order.id.clone())
        .collect();
    // 到期结算必须先于日终结算(利息/强平/T+1/挂单过期): 强平按当时的
    // 组合选仓, 而它生成的强平成交要到 apply_execution_report 才落地;
    // 若先强平后到期, 到期会立刻清掉持仓与 tracker 库存, 排队的强平成交
    // 再平一次就留下反向幻影仓位。强平必须看到到期后的组合。
    // 单独调用是因为它要写 TradeTracker(合成平仓成交), 而
    // SettlementContext 只持有只读引用。
    let expiry_prices = engine
        .last_prices
        .read()
        .expect("last_prices 读锁被污染")
        .clone();
    // settle_expiries 的 date 是"正在进入的交易日"(到期日严格小于它才结算; 也是
    // 到期事件的 trading_date): 收盘时传会话日历上的下一交易日, 结算到期日早于它
    // (含 day 当天与其后的非交易日)的持仓。日历越界(用户日历最后一天)时退化为次日。
    let entering_day = engine
        .session_resolver
        .as_ref()
        .and_then(|r| r.next_session_day(day).ok())
        .or_else(|| day.succ_opt())
        .unwrap_or(day);
    let expiry_settlement = engine.settlement_manager.settle_expiries(
        entering_day,
        &mut engine.state.portfolio,
        &mut engine.state.order_manager.trade_tracker,
        &engine.instruments,
        &expiry_prices,
        &engine.market_manager,
        &engine.risk_manager.config,
        close_ts,
        engine.bar_count,
    );
    // 到期结算清掉的持仓与成交入账同样处理: 该品种上不再有持仓可平的 bracket
    // 出场子单随之撤销。
    for event in &expiry_settlement.events {
        cancel_bracket_exits_without_position(engine, py, &event.symbol, close_ts);
    }
    let settlement_prices = engine.last_prices.read().expect("last_prices 读锁被污染");
    let settlement_ctx = crate::settlement::manager::SettlementContext {
        date: day,
        instruments: &engine.instruments,
        last_prices: &settlement_prices,
        market_manager: &engine.market_manager,
        trade_tracker: &engine.state.order_manager.trade_tracker,
        risk_config: &engine.risk_manager.config,
        timestamp: close_ts,
        bar_index: engine.bar_count,
        default_strategy_id: engine.default_strategy_id.clone(),
        exempt_day_orders: &exempt_day_orders,
        accrual_days: engine
            .last_settled_trading_day
            .map(|p| (day - p).num_days())
            .unwrap_or(1)
            .max(1),
    };
    let settlement_outcome = engine.settlement_manager.process_daily_settlement(
        &mut engine.state.portfolio,
        &mut engine.state.order_manager.active_orders,
        &mut expired_orders,
        &settlement_ctx,
    );
    drop(settlement_ctx);
    drop(settlement_prices);
    // 只保留仍在途订单的创建时段记录
    if !engine.order_creation_sessions.is_empty() {
        let active: HashSet<&str> = engine
            .state
            .order_manager
            .active_orders
            .iter()
            .map(|o| o.id.as_str())
            .collect();
        engine
            .order_creation_sessions
            .retain(|id, _| active.contains(id.as_str()));
    }
    engine.recent_expiry_events = expiry_settlement
        .events
        .iter()
        .map(crate::context::ExpiryEvent::from_executed)
        .collect();
    engine.margin_daily_interest = settlement_outcome.daily_interest;
    engine.margin_accrued_interest += settlement_outcome.daily_interest;
    if settlement_outcome.daily_interest > Decimal::ZERO {
        let mut settlement_payload = HashMap::new();
        settlement_payload.insert("date", day.to_string());
        settlement_payload.insert(
            "daily_interest",
            settlement_outcome.daily_interest.to_string(),
        );
        settlement_payload.insert(
            "accrued_interest",
            engine.margin_accrued_interest.to_string(),
        );
        engine.emit_stream_event(py, "settlement", None, "info", settlement_payload);
    }
    if settlement_outcome.forced_liquidation {
        let liquidated_symbols = settlement_outcome.liquidated_symbols.clone();
        let priority = engine.risk_manager.config.liquidation_priority.clone();
        engine
            .statistics_manager
            .record_liquidation_audit(crate::analysis::LiquidationAudit {
                timestamp: close_ts,
                date: day.to_string(),
                daily_interest: settlement_outcome
                    .daily_interest
                    .to_f64()
                    .unwrap_or_default(),
                liquidated_count: liquidated_symbols.len(),
                liquidated_symbols: liquidated_symbols.clone(),
                priority: priority.clone(),
            });
        let mut risk_payload = HashMap::new();
        risk_payload.insert("date", day.to_string());
        risk_payload.insert("liquidated_count", liquidated_symbols.len().to_string());
        risk_payload.insert("liquidated_symbols", liquidated_symbols.join(","));
        risk_payload.insert("priority", priority);
        if let Some(owner_strategy_id) = engine
            .default_strategy_id
            .clone()
            .filter(|text| !text.trim().is_empty())
        {
            risk_payload.insert("owner_strategy_id", owner_strategy_id);
        }
        engine.emit_stream_event(py, "risk", None, "warn", risk_payload);
    }
    // 强平成交就地落地(与 finalize_current_timestamp 落地撮合回报的方式相同),
    // 而不是投进事件通道等下一轮 ChannelProcessor: 收盘快照要反映强平后的组合。
    // 回调(on_order/on_trade)仍按原路径在下一个回调入口派发。
    let mut liquidation_trades = Vec::new();
    let mut oco_suppressed_fill_order_ids: HashSet<String> = HashSet::new();
    for event in settlement_outcome.forced_liquidation_events {
        if let Event::ExecutionReport(order, trade) = event {
            apply_execution_report(
                engine,
                py,
                order,
                trade,
                &mut oco_suppressed_fill_order_ids,
                &mut liquidation_trades,
            );
        }
    }
    flush_accumulated_trades(engine, py, &mut liquidation_trades);
    engine.emit_expiry_stream_events(py);

    for o in expired_orders {
        // Tell the execution client to drop the order too. Daily
        // settlement only flips the order-manager copy to Expired;
        // without this the simulated client keeps it New in its own
        // book and a later bar crossing the limit fills the zombie
        // long after it should have died (issue #329 hygiene item).
        // Mirrors the reject path above (reject_missing_symbol_orders).
        engine.execution_model.on_cancel(&o.id);
        // 日终定时器不转给策略: 过期单留到下一个策略事件(或会话收尾)回调 on_order。
        engine
            .state
            .order_manager
            .current_step_expired_orders
            .push(o.clone());
        // 与拒单/撤单回报对称发 order 流事件, on_event 与指标流消费方也能看到 Expired。
        let mut order_payload = HashMap::new();
        order_payload.insert("order_id", o.id.clone());
        order_payload.insert("status", format!("{:?}", o.status));
        order_payload.insert("filled_qty", o.filled_quantity.to_string());
        order_payload.insert("symbol", o.symbol.clone());
        order_payload.insert(
            "owner_strategy_id",
            o.owner_strategy_id.clone().unwrap_or_default(),
        );
        engine.emit_stream_event(py, "order", Some(o.symbol.as_str()), "info", order_payload);
        engine.state.order_manager.orders.push(o);
    }

    // 当日收盘快照: 记在全部结算步骤之后, 反映结算后的组合(spec §4.2)。
    let prices = engine.last_prices.read().expect("last_prices 读锁被污染");
    engine.statistics_manager.record_snapshot(
        close_ts,
        &engine.state.portfolio,
        &engine.instruments,
        &prices,
        &engine.state.order_manager.trade_tracker,
        &engine.risk_manager.config,
    );
}

/// 日终结算前收尾 `day` 的收盘集合竞价, 撮合回报按强平成交的方式就地落地。
fn finalize_closing_auctions(engine: &mut Engine, py: Python<'_>, day: NaiveDate, close_ts: i64) {
    // 无解析器(构造失败)时 SessionView 按连续竞价; 配置错误已在 run() 开始时报出。
    let _ = engine.ensure_session_resolver();
    let prices = engine.last_prices.read().expect("last_prices 读锁被污染");
    let ctx = EngineContext {
        instruments: &engine.instruments,
        portfolio: &engine.state.portfolio,
        last_prices: &prices,
        trade_tracker: &engine.state.order_manager.trade_tracker,
        market_model: engine.market_manager.model.as_ref(),
        execution_policy_core: engine.execution_policy_core(),
        bar_index: engine.bar_count,
        current_time: close_ts,
        session: engine.clock.session,
        active_orders: &engine.state.order_manager.active_orders,
        risk_config: &engine.risk_manager.config,
        timezone_name: engine.timezone_name.as_deref(),
        timezone_offset: engine.timezone_offset,
        trading_day: Some(day),
        sessions: SessionView {
            slice: Some(&*engine.slice_sessions),
            resolver: engine.session_resolver.as_deref(),
            instruments: Some(&engine.instruments),
        },
    };
    let reports = engine.execution_model.finalize_closing_auctions(&ctx);
    drop(ctx);
    drop(prices);
    if reports.is_empty() {
        return;
    }
    let mut trades = Vec::new();
    let mut oco_suppressed_fill_order_ids: HashSet<String> = HashSet::new();
    for report in reports {
        if let Event::ExecutionReport(order, trade) = report {
            apply_execution_report(
                engine,
                py,
                order,
                trade,
                &mut oco_suppressed_fill_order_ids,
                &mut trades,
            );
        }
    }
    flush_accumulated_trades(engine, py, &mut trades);
}

/// 收盘定时器触发时交易日 `day` 是否真的走到了收盘。
///
/// 回测数据耗尽(`feed_exhausted`)且 `day` 最后处理的行情事件早于会话收盘 `close_ts`
/// 时, 数据是在盘中结束的, 当日没有收盘, 返回 `false`; 其余情况(后面还有数据、
/// 实盘、末根事件已到收盘)返回 `true`。
fn day_close_reached(
    feed_exhausted: bool,
    current_trading_day: Option<NaiveDate>,
    last_event_ts_in_day: Option<i64>,
    day: NaiveDate,
    close_ts: i64,
) -> bool {
    if !feed_exhausted || current_trading_day != Some(day) {
        return true;
    }
    // 只有日期的数据在全天连续时段表下改写为收盘前 1ns(保持本地日期), 视同已到收盘。
    last_event_ts_in_day.is_some_and(|ts| ts.saturating_add(1) >= close_ts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn day_close_not_reached_when_backtest_data_ends_mid_day() {
        let day = NaiveDate::from_ymd_opt(2024, 1, 4).unwrap();
        let close = 1_000;
        // 数据耗尽、末根事件在收盘前: 未收盘
        assert!(!day_close_reached(true, Some(day), Some(998), day, close));
        assert!(!day_close_reached(true, Some(day), None, day, close));
        // 末根事件恰在收盘或之后: 已收盘
        assert!(day_close_reached(true, Some(day), Some(1_000), day, close));
        // 收盘前 1ns(ALWAYS_OPEN 日线改写口径): 已收盘
        assert!(day_close_reached(true, Some(day), Some(999), day, close));
        // 后面还有数据(或实盘): 照常结算
        assert!(day_close_reached(false, Some(day), Some(998), day, close));
        // 定时器不属于当前交易日: 照常结算
        let other = NaiveDate::from_ymd_opt(2024, 1, 3).unwrap();
        assert!(day_close_reached(true, Some(day), Some(999), other, close));
    }

    #[test]
    fn out_of_order_event_does_not_regress_trading_day() {
        let d = |m, day| NaiveDate::from_ymd_opt(2024, m, day).unwrap();
        // 迟到的上一交易日事件归当前交易日
        assert_eq!(event_trading_day(Some(d(1, 3)), d(1, 2)), d(1, 3));
        // 正常推进与首日
        assert_eq!(event_trading_day(Some(d(1, 3)), d(1, 4)), d(1, 4));
        assert_eq!(event_trading_day(Some(d(1, 3)), d(1, 3)), d(1, 3));
        assert_eq!(event_trading_day(None, d(1, 2)), d(1, 2));
    }
}
