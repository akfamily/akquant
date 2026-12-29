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

mod close;
mod event;
mod processor;
mod sim;
mod timer;
