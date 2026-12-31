use super::shared::{
    ExecutionPhase, apply_execution_report, cancel_bracket_exits_without_position,
    flush_accumulated_trades, has_orders_matching_phase,
};
use crate::context::{EngineContext, SessionView};
use crate::engine::Engine;
use crate::event::Event;
use crate::model::{ExecutionPolicyCore, Order, OrderStatus, PriceBasis, TemporalPolicy};
use crate::pipeline::processor::{Processor, ProcessorResult};
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};

pub struct ChannelProcessor;
fn process_order_request(engine: &mut Engine, py: Python<'_>, mut order: Order) {
    let current_time = engine.context_timestamp();
    engine.maybe_reset_risk_budget_usage(current_time);
    let mut strategy_limit_err = engine.check_strategy_risk_cooldown_mode(&order);
    let mut triggers_risk_fallback = false;
    if strategy_limit_err.is_none() {
        strategy_limit_err = engine.check_strategy_reduce_only_mode(&order);
    }
    if strategy_limit_err.is_none() {
        strategy_limit_err = engine
            .check_strategy_order_size_limit(&order)
            .or_else(|| engine.check_strategy_position_size_limit(&order))
            .or_else(|| engine.check_strategy_order_value_limit(&order));
        triggers_risk_fallback = strategy_limit_err.is_some();
    }
    if strategy_limit_err.is_none() {
        strategy_limit_err = engine.check_strategy_daily_loss_limit(&order, current_time);
        triggers_risk_fallback = strategy_limit_err.is_some();
    }
    if strategy_limit_err.is_none() {
        strategy_limit_err = engine.check_strategy_drawdown_limit(&order);
        triggers_risk_fallback = strategy_limit_err.is_some();
    }
    if strategy_limit_err.is_none() {
        strategy_limit_err = engine.check_strategy_risk_budget_limit(&order);
    }
    if strategy_limit_err.is_none() {
        strategy_limit_err = engine.check_portfolio_risk_budget_limit(&order);
    }
    if triggers_risk_fallback {
        engine.activate_strategy_reduce_only_if_configured(&order);
        engine.activate_strategy_risk_cooldown_if_configured(&order);
    }
    let strategy_limit_err = strategy_limit_err.map(crate::error::AkQuantError::OrderError);
    let check_result = if let Some(err) = strategy_limit_err {
        Err(err)
    } else {
        let trading_day = engine.risk_trading_day(current_time);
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
            current_time,
            session: engine.clock.session,
            active_orders: &engine.state.order_manager.active_orders,
            risk_config: &engine.risk_manager.config,
            timezone_name: engine.timezone_name.as_deref(),
            timezone_offset: engine.timezone_offset,
            trading_day,
            sessions: SessionView {
                slice: Some(&*engine.slice_sessions),
                resolver: engine.session_resolver.as_deref(),
                instruments: Some(&engine.instruments),
            },
        };
        // 回测撮合器会在成交时点重跑可用持仓校验(execution/simulated.rs),
        // 因此这里允许把该规则延后;实盘由柜台在报单时校验,不能延后。
        // 模拟 tick 步上的单按"当根、同周期"在提交时校验(含 bracket 子单),
        // 不延后。
        engine
            .risk_manager
            .check_and_adjust_with_delayed_position_check(
                &mut order,
                &ctx,
                !engine.execution_model.is_live() && !engine.on_simulated_tick(),
            )
    };
    if let Err(err) = check_result {
        reject_order_request(engine, py, order, err.to_string(), current_time);
    } else {
        let mut order_payload = HashMap::new();
        order_payload.insert("order_id", order.id.clone());
        order_payload.insert("status", format!("{:?}", OrderStatus::New));
        order_payload.insert("symbol", order.symbol.clone());
        order_payload.insert(
            "owner_strategy_id",
            order.owner_strategy_id.clone().unwrap_or_default(),
        );
        engine.emit_stream_event(
            py,
            "order",
            Some(order.symbol.as_str()),
            "info",
            order_payload,
        );
        if !engine.risk_budget_use_trade_mode() {
            engine.apply_risk_budget_usage(&order);
        }
        let _ = engine.event_manager.send(Event::OrderValidated(order));
    }
}
/// 把一张订单请求按拒单了结: 发 `risk` 流事件, 再发拒单的执行回报(由订单账本
/// 产出 `on_order` + `on_reject`)。内置风控拒单与下单前检查拒单共用。
fn reject_order_request(
    engine: &mut Engine,
    py: Python<'_>,
    mut order: Order,
    reason: String,
    current_time: i64,
) {
    order.status = OrderStatus::Rejected;
    order.reject_reason = reason;
    order.updated_at = current_time;

    let mut risk_payload = HashMap::new();
    risk_payload.insert("order_id", order.id.clone());
    risk_payload.insert("symbol", order.symbol.clone());
    risk_payload.insert("reason", order.reject_reason.clone());
    risk_payload.insert(
        "owner_strategy_id",
        order.owner_strategy_id.clone().unwrap_or_default(),
    );
    engine.emit_stream_event(
        py,
        "risk",
        Some(order.symbol.as_str()),
        "warn",
        risk_payload,
    );
    let _ = engine
        .event_manager
        .send(Event::ExecutionReport(order, None));
}

/// 记下订单品种在创建时间片的时段(只记非连续竞价), 供日终 Day 单豁免判断:
/// 收盘时刻及之后、在非连续竞价时段下的单属于下一交易日。
fn record_creation_session(engine: &mut Engine, order: &Order) {
    let _ = engine.ensure_session_resolver();
    let view = SessionView {
        slice: Some(&*engine.slice_sessions),
        resolver: engine.session_resolver.as_deref(),
        instruments: Some(&engine.instruments),
    };
    // 生命周期事件(如收盘后)里下的单按事件时刻本身求时段(收盘后为闭市), 与
    // ctx.session 同口径。
    let session = if engine.lifecycle_event_at_instant() {
        view.session_at_point(&order.symbol, order.created_at)
    } else {
        view.session_for(&order.symbol, order.created_at)
    };
    if session != crate::model::TradingSession::Continuous {
        engine
            .order_creation_sessions
            .insert(order.id.clone(), session);
    }
}

fn should_run_post_strategy_match_now(engine: &Engine, orders: &[Order]) -> bool {
    has_orders_matching_phase(engine, &ExecutionPhase::PostStrategy, orders)
}

fn is_reduce_first_order(order: &Order) -> bool {
    crate::model::is_reduce_first_order(order.side, order.position_effect)
}

fn emit_execution_reports_for_current_event(engine: &mut Engine) {
    let Some(event) = engine.current_event.clone() else {
        return;
    };

    if !matches!(event, Event::Bar(_) | Event::Tick(_) | Event::Timer(_)) {
        return;
    }

    // 注意:此读锁会跨越下面的 on_event 调用,而 on_event 在装了自定义撮合器
    // (register_custom_matcher)时会一路调进用户 Python 代码。这是安全的——
    // 详见 core.rs Engine.last_prices 字段上的锁纪律说明:写锁只有 3 处且都
    // 要求 &mut Engine,run() 期间该借用被占用,任何再入都会 PyBorrowMutError
    // 而非阻塞,不会与本处的读锁死锁。
    let current_time = engine.context_timestamp();
    let trading_day = engine.risk_trading_day(current_time);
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
        current_time,
        session: engine.clock.session,
        active_orders: &engine.state.order_manager.active_orders,
        risk_config: &engine.risk_manager.config,
        timezone_name: engine.timezone_name.as_deref(),
        timezone_offset: engine.timezone_offset,
        trading_day,
        sessions: SessionView {
            slice: Some(&*engine.slice_sessions),
            resolver: engine.session_resolver.as_deref(),
            instruments: Some(&engine.instruments),
        },
    };

    let reports = engine.execution_model.on_event(&event, &ctx);
    drop(prices);
    for report in reports {
        let _ = engine.event_manager.send(report);
    }
}
impl Processor for ChannelProcessor {
    fn process(
        &mut self,
        engine: &mut Engine,
        py: Python<'_>,
        _strategy: &crate::engine::strategy_handler::StrategyHandle,
    ) -> PyResult<ProcessorResult> {
        let mut trades_to_process = Vec::new();
        let mut pending_order_requests = Vec::new();
        let mut oco_suppressed_fill_order_ids: HashSet<String> = HashSet::new();
        let mut settle_reductions_before_increases = false;
        let mut run_intermediate_reduce_match = false;
        loop {
            let mut drained_event = false;
            while let Some(event) = engine.event_manager.try_recv() {
                drained_event = true;
                match event {
                    Event::OrderRequest(mut order) => {
                        // 模拟 tick 上创建的订单(spec S8/S9): 进 tick 通道, 并按
                        // "当根、同周期"成交——策略回调之后在这个 tick 上立即撮合,
                        // 不看运行级成交模式。显式给了成交模式的订单同样改写: tick
                        // 通道里没有"下一根 K 线"。在风控之前改写, 提交时的风控按
                        // 改写后的成交模式检查(如 T+1 可用持仓不延后到成交时)。
                        // 同时登记为 tick 通道里未了结的单(含随后被风控拒掉的)。
                        if engine.on_simulated_tick() {
                            order.fill_policy_override = Some(ExecutionPolicyCore {
                                price_basis: PriceBasis::Close,
                                bar_offset: 0,
                                temporal: TemporalPolicy::SameCycle,
                            });
                            engine.sim_tick_open_orders.insert(order.id.clone());
                        }
                        // 下单前检查已经拒掉的单(提交时就带着拒单原因): 直接按拒单
                        // 了结, 不进策略级限额与内置风控规则, 也不参与下面的排序
                        // 与分阶段撮合。
                        if !order.reject_reason.is_empty() {
                            let reason = std::mem::take(&mut order.reject_reason);
                            let current_time = engine.context_timestamp();
                            reject_order_request(engine, py, order, reason, current_time);
                        } else {
                            pending_order_requests.push(order)
                        }
                    }
                    // 当场登记, 不等本批排空: 同一通道里随后到达的委托在排空之后才过
                    // 风控, 那时合约已在表里, 不会因合约不存在被拒。
                    Event::RegisterInstruments(instruments) => {
                        engine.register_running_instruments(py, instruments)?;
                    }
                    Event::OrderValidated(order) => {
                        record_creation_session(engine, &order);
                        engine.execution_model.on_order(order.clone());
                        // 与上面 OrderRequest 同一次 ChannelProcessor, 当前事件不变
                        if engine.on_simulated_tick() {
                            engine.execution_model.mark_created_on_sim_tick(&order.id);
                        }
                        // tick/定时器回调里下的单: 同刻、同品种的带区间 bar 不撮合它
                        if matches!(
                            engine.current_event,
                            Some(Event::Tick(_)) | Some(Event::Timer(_))
                        ) {
                            engine.execution_model.mark_created_off_bar(&order.id);
                        }
                        let order_id = order.id.clone();
                        let bracket_exit = order
                            .is_bracket_exit()
                            .then(|| (order.symbol.clone(), order.updated_at));
                        engine.state.order_manager.add_active_order(order);
                        // 同一次回调里下单又撤单(issue #440): 撮合之前立即撤掉。
                        engine.apply_deferred_cancel(&order_id);
                        // bracket 子单挂出时持仓可能已经为 0 或反向(进场单只是平掉了
                        // 原有的反向持仓): 成交入账后的那次检查发生在子单登记之前,
                        // 这里补一次, 否则它们会一直挂着、作用到之后的新持仓上。
                        if let Some((symbol, updated_at)) = bracket_exit {
                            cancel_bracket_exits_without_position(
                                engine, py, &symbol, updated_at,
                            );
                        }
                    }
                    Event::ExecutionReport(order, trade) => {
                        // 风控拒单等已结束的单: 同回调里的撤单不必再做, 也不告警。
                        if matches!(
                            order.status,
                            OrderStatus::Filled
                                | OrderStatus::Cancelled
                                | OrderStatus::Rejected
                                | OrderStatus::Expired
                        ) {
                            engine.deferred_cancels.remove(&order.id);
                        }
                        apply_execution_report(
                            engine,
                            py,
                            order,
                            trade,
                            &mut oco_suppressed_fill_order_ids,
                            &mut trades_to_process,
                        );
                    }
                    _ => {}
                }
            }

            if !pending_order_requests.is_empty() {
                // 成交触发的子单(place_bracket 的止损止盈)随进场成交回报提交,
                // 这时进场成交还在待入账列表里; 先把已累积的成交入账, 子单的
                // 风控才看得到刚成交的持仓。当根成交模式下进场单与子单在同一步
                // 里成交、提交; 模拟 tick 步上的单都在该 tick 当场成交, 同理。
                // 只由策略下的普通订单请求不提前入账: 它们看到的状态与处理顺序
                // 不变(如同一根 K 线里先卖后买的两阶段撮合)。
                if engine.on_simulated_tick()
                    || pending_order_requests.iter().any(Order::is_bracket_exit)
                {
                    flush_accumulated_trades(engine, py, &mut trades_to_process);
                }
                if settle_reductions_before_increases {
                    flush_accumulated_trades(engine, py, &mut trades_to_process);
                    settle_reductions_before_increases = false;
                }
                if run_intermediate_reduce_match {
                    emit_execution_reports_for_current_event(engine);
                    run_intermediate_reduce_match = false;
                    settle_reductions_before_increases = true;
                    continue;
                }

                pending_order_requests.sort_by(|left, right| {
                    let left_phase_rank =
                        crate::model::reduction_priority_rank(left.side, left.position_effect);
                    let right_phase_rank =
                        crate::model::reduction_priority_rank(right.side, right.position_effect);
                    let left_priority = engine.strategy_priority_for_order(left);
                    let right_priority = engine.strategy_priority_for_order(right);
                    left_phase_rank
                        .cmp(&right_phase_rank)
                        .then_with(|| right_priority.cmp(&left_priority))
                        .then_with(|| {
                            let left_id =
                                Engine::normalized_order_strategy_id(left).unwrap_or_default();
                            let right_id =
                                Engine::normalized_order_strategy_id(right).unwrap_or_default();
                            left_id.cmp(&right_id)
                        })
                });

                let has_reduce = pending_order_requests.iter().any(is_reduce_first_order);
                let has_increase = pending_order_requests
                    .iter()
                    .any(|order| !is_reduce_first_order(order));
                let can_do_two_phase = has_reduce
                    && has_increase
                    && should_run_post_strategy_match_now(engine, &pending_order_requests);

                if can_do_two_phase {
                    let mut reduce_orders = Vec::new();
                    let mut increase_orders = Vec::new();
                    for order in pending_order_requests.drain(..) {
                        if is_reduce_first_order(&order) {
                            reduce_orders.push(order);
                        } else {
                            increase_orders.push(order);
                        }
                    }

                    for order in reduce_orders {
                        process_order_request(engine, py, order);
                    }

                    if !increase_orders.is_empty() {
                        pending_order_requests.extend(increase_orders);
                        run_intermediate_reduce_match = true;
                    }
                } else if has_reduce && has_increase {
                    // Next-open (bar_offset=1) path: two-phase intra-bar matching is
                    // unavailable, so without this branch the increase's affordability
                    // check runs in the same drain pass — before the reduce's
                    // OrderValidated event lands in active_orders — and a buy funded by a
                    // same-bar sell is wrongly rejected (issue #307). Validate the reduces
                    // now, re-queue the increases, and `continue`: the next loop turn
                    // drains the reduce OrderValidated events into active_orders so the
                    // increase projection (risk/common.rs project_active_orders_into) can
                    // credit the freed cash. Reduces stay `New` (they match next bar), so
                    // the projection sees them as pending sells.
                    let mut reduce_orders = Vec::new();
                    let mut increase_orders = Vec::new();
                    for order in pending_order_requests.drain(..) {
                        if is_reduce_first_order(&order) {
                            reduce_orders.push(order);
                        } else {
                            increase_orders.push(order);
                        }
                    }
                    for order in reduce_orders {
                        process_order_request(engine, py, order);
                    }
                    pending_order_requests.extend(increase_orders);
                    continue;
                } else {
                    for order in pending_order_requests.drain(..) {
                        process_order_request(engine, py, order);
                    }
                }
                continue;
            }

            if !drained_event {
                break;
            }
        }

        // 事件全部处理完仍不认识的撤单订单号: 按原样告警并清空。
        engine.flush_deferred_cancels();

        flush_accumulated_trades(engine, py, &mut trades_to_process);

        Ok(ProcessorResult::Next)
    }
}

#[cfg(test)]
mod tests {
    use super::record_creation_session;
    use crate::engine::Engine;
    use crate::event::Event;
    use crate::model::timer::{LIFECYCLE_AFTER_TRADING, lifecycle_payload};
    use crate::model::{Order, OrderSide, OrderStatus, OrderType, Timer, TradingSession};
    use crate::pipeline::processor::Processor;
    use chrono::NaiveDate;
    use pyo3::prelude::*;
    use pyo3::types::PyList;
    use rust_decimal::Decimal;
    use rust_decimal_macros::dec;

    fn stock_engine() -> Engine {
        use crate::model::instrument::{Instrument, InstrumentCore, InstrumentKind, ValidationFlags};
        use crate::model::types::AssetType;
        let mut engine = Engine::new();
        engine.add_instrument(Instrument {
            core: InstrumentCore {
                symbol: "600000.SH".to_string(),
                asset_type: AssetType::Stock,
                market: None,
                board: None,
                multiplier: Decimal::ONE,
                margin_ratio: Decimal::ONE,
                tick_size: dec!(0.01),
                lot_size: dec!(100),
                min_quantity: None,
                quantity_step: None,
                sellable_after_days: Some(1),
                validation: ValidationFlags::default(),
                round_fill_price: None,
                volume_limit_pct: None,
            },
            kind: InstrumentKind::Stock {
                expiry_date: None,
            },
        });
        engine
    }

    #[test]
    fn creation_session_inside_after_trading_is_closed() {
        let day = NaiveDate::from_ymd_opt(2024, 1, 2).unwrap();
        let close = crate::calendar::clock::LocalClock::new(Some("Asia/Shanghai"), 8 * 3600)
            .local_to_nanos(day.and_hms_opt(15, 0, 0).unwrap());
        let mut order = Order::test_new(
            "o1",
            "600000.SH",
            OrderSide::Buy,
            OrderType::Market,
            dec!(100),
        );
        order.created_at = close + 1;

        // 普通定时器（收盘 + 1ns）：按前 1ns 得收盘集合竞价
        let mut engine = stock_engine();
        engine.current_event = Some(Event::Timer(Timer {
            timestamp: close + 1,
            payload: "user".to_string(),
            owner: None,
        }));
        record_creation_session(&mut engine, &order);
        assert_eq!(
            engine.order_creation_sessions.get("o1"),
            Some(&TradingSession::ClosingAuction)
        );

        // 收盘后生命周期事件里下的单：按事件时刻本身记为闭市
        let mut engine = stock_engine();
        engine.current_event = Some(Event::Timer(Timer {
            timestamp: close + 1,
            payload: lifecycle_payload(LIFECYCLE_AFTER_TRADING, day),
            owner: None,
        }));
        record_creation_session(&mut engine, &order);
        assert_eq!(
            engine.order_creation_sessions.get("o1"),
            Some(&TradingSession::Closed)
        );
    }

    /// 只记录撤单调用的撮合器替身: 用来观察 ChannelProcessor 对延迟撤单的处理。
    struct RecordingClient {
        cancels: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl crate::execution::ExecutionClient for RecordingClient {
        fn on_order(&mut self, _order: Order) {}
        fn on_cancel(&mut self, order_id: &str) {
            self.cancels.lock().unwrap().push(order_id.to_string());
        }
        fn on_event(&mut self, _event: &Event, _ctx: &crate::context::EngineContext) -> Vec<Event> {
            Vec::new()
        }
    }

    type Cancels = std::sync::Arc<std::sync::Mutex<Vec<String>>>;

    /// 装上撤单记录替身与收集流事件的回调, 返回 (撤单记录, 流事件列表)。
    fn instrumented_engine(py: pyo3::Python<'_>) -> (Engine, Cancels, pyo3::Py<PyList>) {
        let mut engine = stock_engine();
        let cancels: Cancels = Default::default();
        engine.execution_model = Box::new(RecordingClient {
            cancels: cancels.clone(),
        });
        let events = PyList::empty(py);
        engine.stream_callback = Some(events.getattr("append").unwrap().unbind());
        engine.stream_run_id = Some("test".to_string());
        (engine, cancels, events.unbind())
    }

    fn run_channel(engine: &mut Engine, py: pyo3::Python<'_>) {
        let strategy = crate::engine::strategy_handler::PyStrategy::handle(py.None());
        super::ChannelProcessor
            .process(engine, py, &strategy)
            .unwrap();
    }

    /// 流事件里 order 类事件的状态序列(按发出顺序)。
    fn order_stream_statuses(py: pyo3::Python<'_>, events: &pyo3::Py<PyList>) -> Vec<String> {
        events
            .bind(py)
            .iter()
            .filter(|ev| {
                ev.get_item("event_type")
                    .and_then(|t| t.extract::<String>())
                    .is_ok_and(|t| t == "order")
            })
            .map(|ev| {
                ev.get_item("payload")
                    .and_then(|p| p.get_item("status"))
                    .and_then(|s| s.extract::<String>())
                    .unwrap()
            })
            .collect()
    }

    fn market_buy(id: &str) -> Order {
        Order::test_new(id, "600000.SH", OrderSide::Buy, OrderType::Market, dec!(100))
    }

    fn futures(symbol: &str, margin_ratio: rust_decimal::Decimal) -> crate::model::Instrument {
        use crate::model::instrument::{Instrument, InstrumentCore, InstrumentKind, ValidationFlags};
        Instrument {
            core: InstrumentCore {
                symbol: symbol.to_string(),
                asset_type: crate::model::AssetType::Futures,
                market: None,
                board: None,
                multiplier: dec!(10),
                margin_ratio,
                tick_size: dec!(1),
                lot_size: Decimal::ONE,
                min_quantity: None,
                quantity_step: None,
                sellable_after_days: Some(0),
                validation: ValidationFlags::default(),
                round_fill_price: None,
                volume_limit_pct: None,
            },
            kind: InstrumentKind::Futures {
                expiry_date: None,
                settlement_type: None,
                settlement_price: None,
            },
        }
    }

    #[test]
    fn register_instruments_event_adds_and_overrides_while_running() {
        pyo3::Python::initialize();
        pyo3::Python::attach(|py| {
            let mut engine = stock_engine();
            engine.add_instrument(futures("m2601", dec!(0.09)));
            // 模拟 run() 期间: 运行期合约表快照存在
            engine.run_instruments = Some(std::sync::Arc::new(engine.instruments.clone()));
            engine
                .event_manager
                .send(Event::RegisterInstruments(vec![
                    futures("m2605", dec!(0.08)),
                    futures("m2601", dec!(0.12)),
                ]))
                .unwrap();

            run_channel(&mut engine, py);

            let run_instruments = engine.run_instruments.clone().expect("运行期快照仍在");
            for table in [&engine.instruments, run_instruments.as_ref()] {
                assert!(table.contains_key("m2605"));
                assert_eq!(table["m2601"].margin_ratio(), dec!(0.12));
                assert!(table.contains_key("600000.SH"));
            }
            // 会话解析器按新的合约表重建(新合约已设为在用)
            assert!(engine.session_resolver.is_some());
        });
    }

    #[test]
    fn register_instruments_outside_run_leaves_no_run_snapshot() {
        pyo3::Python::initialize();
        pyo3::Python::attach(|py| {
            let mut engine = stock_engine();
            engine
                .event_manager
                .send(Event::RegisterInstruments(vec![futures("m2605", dec!(0.08))]))
                .unwrap();

            run_channel(&mut engine, py);

            assert!(engine.instruments.contains_key("m2605"));
            assert!(engine.run_instruments.is_none());
        });
    }

    /// 同一批里对 `symbol` 下一张单, 返回它被拒的原因(没被拒为 None)。
    fn reject_reason_of_order_on(
        py: pyo3::Python<'_>,
        symbol: &str,
        register_first: bool,
    ) -> Option<String> {
        let (mut engine, _cancels, _events) = instrumented_engine(py);
        if register_first {
            engine
                .event_manager
                .send(Event::RegisterInstruments(vec![futures(symbol, dec!(0.1))]))
                .unwrap();
        }
        let order = Order::test_new("n1", symbol, OrderSide::Buy, OrderType::Market, dec!(1));
        engine
            .event_manager
            .send(Event::OrderRequest(order))
            .unwrap();

        run_channel(&mut engine, py);

        engine
            .state
            .order_manager
            .current_step_rejected_orders
            .iter()
            .find(|o| o.id == "n1")
            .map(|o| o.reject_reason.clone())
    }

    #[test]
    fn order_sent_after_registration_is_not_rejected_as_unknown_instrument() {
        pyo3::Python::initialize();
        pyo3::Python::attach(|py| {
            // 对照: 没登记的合约, 委托因合约不存在被拒
            let unknown = reject_reason_of_order_on(py, "m2605", false).expect("未登记应被拒");
            assert!(unknown.contains("Instrument not found"), "{unknown}");
            // 登记事件排在委托之前(同一批): 委托不再因合约不存在被拒
            let registered = reject_reason_of_order_on(py, "m2605", true);
            assert!(
                !registered
                    .as_deref()
                    .is_some_and(|r| r.contains("Instrument not found")),
                "{registered:?}"
            );
        });
    }

    #[test]
    fn deferred_cancel_applies_when_order_is_validated() {
        pyo3::Python::initialize();
        pyo3::Python::attach(|py| {
            let (mut engine, cancels, events) = instrumented_engine(py);
            engine.deferred_cancels.insert("o1".to_string());
            engine
                .event_manager
                .send(Event::OrderValidated(market_buy("o1")))
                .unwrap();

            run_channel(&mut engine, py);

            let order = engine
                .state
                .order_manager
                .active_orders
                .iter()
                .find(|o| o.id == "o1")
                .expect("订单已登记为挂单");
            assert_eq!(order.status, OrderStatus::Cancelled);
            // 撤单回报经 apply_execution_report 处理后发出 order 流事件
            assert_eq!(order_stream_statuses(py, &events), vec!["Cancelled"]);
            assert_eq!(*cancels.lock().unwrap(), vec!["o1".to_string()]);
            assert!(engine.deferred_cancels.is_empty());
        });
    }

    #[test]
    fn deferred_cancel_of_rejected_order_is_dropped_silently() {
        pyo3::Python::initialize();
        pyo3::Python::attach(|py| {
            let (mut engine, cancels, _events) = instrumented_engine(py);
            engine.deferred_cancels.insert("o2".to_string());
            let mut rejected = market_buy("o2");
            rejected.status = OrderStatus::Rejected;
            engine
                .event_manager
                .send(Event::ExecutionReport(rejected, None))
                .unwrap();

            run_channel(&mut engine, py);

            // 拒单已结束: 不再交给撮合器撤单(否则会告警 unknown order)
            assert!(cancels.lock().unwrap().is_empty());
            assert!(engine.deferred_cancels.is_empty());
            assert_eq!(
                engine.state.order_manager.current_step_rejected_orders.len(),
                1
            );
        });
    }

    /// 流事件里 risk 类事件的拒单原因(按发出顺序)。
    fn risk_stream_reasons(py: pyo3::Python<'_>, events: &pyo3::Py<PyList>) -> Vec<String> {
        events
            .bind(py)
            .iter()
            .filter(|ev| {
                ev.get_item("event_type")
                    .and_then(|t| t.extract::<String>())
                    .is_ok_and(|t| t == "risk")
            })
            .map(|ev| {
                ev.get_item("payload")
                    .and_then(|p| p.get_item("reason"))
                    .and_then(|s| s.extract::<String>())
                    .unwrap()
            })
            .collect()
    }

    #[test]
    fn pre_rejected_order_request_is_rejected_without_builtin_checks() {
        pyo3::Python::initialize();
        pyo3::Python::attach(|py| {
            let (mut engine, _cancels, events) = instrumented_engine(py);
            // 内置的策略级限额也会拒这张单(100 股 > 上限 1): 原因必须是带进来的那一条,
            // 且限额触发后的"只减仓"不被激活。
            engine
                .strategy_max_order_size_limits
                .insert("_default".to_string(), dec!(1));
            engine
                .strategy_reduce_only_after_risk
                .insert("_default".to_string());
            let mut order = market_buy("p1");
            order.owner_strategy_id = Some("_default".to_string());
            order.reject_reason = "max_lots: too many".to_string();
            engine
                .event_manager
                .send(Event::OrderRequest(order))
                .unwrap();

            run_channel(&mut engine, py);

            let rejected = &engine.state.order_manager.current_step_rejected_orders;
            assert_eq!(rejected.len(), 1);
            assert_eq!(rejected[0].id, "p1");
            assert_eq!(rejected[0].status, OrderStatus::Rejected);
            assert_eq!(rejected[0].reject_reason, "max_lots: too many");
            // 没有交给撮合器: 在途列表里没有这张单的未了结记录
            assert!(
                engine
                    .state
                    .order_manager
                    .active_orders
                    .iter()
                    .all(|o| o.status == OrderStatus::Rejected)
            );
            assert_eq!(
                risk_stream_reasons(py, &events),
                vec!["max_lots: too many".to_string()]
            );
            // 没有"已受理"(New)的 order 流事件, 只有拒单回报那一条
            assert_eq!(order_stream_statuses(py, &events), vec!["Rejected"]);
            assert!(engine.strategy_reduce_only_active.is_empty());
        });
    }

    #[test]
    fn order_request_without_reason_still_runs_builtin_checks() {
        pyo3::Python::initialize();
        pyo3::Python::attach(|py| {
            let (mut engine, _cancels, events) = instrumented_engine(py);
            engine
                .strategy_max_order_size_limits
                .insert("_default".to_string(), dec!(1));
            let mut order = market_buy("b1");
            order.owner_strategy_id = Some("_default".to_string());
            engine
                .event_manager
                .send(Event::OrderRequest(order))
                .unwrap();

            run_channel(&mut engine, py);

            let rejected = &engine.state.order_manager.current_step_rejected_orders;
            assert_eq!(rejected.len(), 1);
            assert_ne!(rejected[0].reject_reason, "");
            assert_eq!(
                risk_stream_reasons(py, &events),
                vec![rejected[0].reject_reason.clone()]
            );
        });
    }

    #[test]
    fn deferred_cancel_of_unknown_order_is_flushed_to_execution_model() {
        pyo3::Python::initialize();
        pyo3::Python::attach(|py| {
            let (mut engine, cancels, events) = instrumented_engine(py);
            engine.deferred_cancels.insert("ghost".to_string());

            run_channel(&mut engine, py);

            // 事件处理完仍不认识: 交给撮合器(由它照旧告警), 然后清空
            assert_eq!(*cancels.lock().unwrap(), vec!["ghost".to_string()]);
            assert!(engine.deferred_cancels.is_empty());
            assert!(order_stream_statuses(py, &events).is_empty());
        });
    }
}
