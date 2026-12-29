use super::*;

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
pub(super) fn accept_close_marker(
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
                log::warn!(target: "akquant::pipeline::stages::data", "{message}");
            }
            None
        }
    }
}

/// 事件所属的交易日。乱序到达(解析出的交易日早于当前交易日, 如实盘迟到的上一
/// 交易日行情)时按当前交易日处理: 不让 `current_trading_day` 倒退, 也不触发结算。
pub(super) fn event_trading_day(current: Option<NaiveDate>, resolved: NaiveDate) -> NaiveDate {
    match current {
        Some(cur) if resolved < cur => cur,
        _ => resolved,
    }
}

/// 开交易日 `day`(时刻 `timestamp`): 上一交易日未结算时先补结算, 处理公司行动,
/// 推进 `current_trading_day` 与当日跨度。行情事件开日与实盘按日历结算无行情日
/// (见 Timer 分支)共用。
pub(super) fn open_trading_day(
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
pub(super) fn session_day_span_for(
    engine: &Engine,
    day: NaiveDate,
    ts: i64,
) -> PyResult<(i64, i64)> {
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
pub(super) fn dispatch_day_close_windows(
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
pub(super) fn run_day_close_settlement(
    engine: &mut Engine,
    py: Python<'_>,
    day: NaiveDate,
    close_ts: i64,
) {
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
pub(super) fn day_close_reached(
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
