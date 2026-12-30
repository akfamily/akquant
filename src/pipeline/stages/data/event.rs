use super::close::*;
use super::sim::*;
use super::*;

impl DataProcessor {
    pub(super) fn handle_event(
        &mut self,
        engine: &mut Engine,
        py: Python<'_>,
        strategy: &crate::engine::strategy_handler::StrategyHandle,
        event: Event,
        sim_session: Option<TradingSession>,
    ) -> PyResult<ProcessorResult> {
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
                        target: "akquant::pipeline::stages::data",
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
                engine.current_day_span = Some(session_day_span_for(engine, day, timestamp)?);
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
                    engine.emit_stream_event(py, "bar", Some(b.symbol.as_str()), "info", payload);
                }
                // 模拟 tick 不发 tick 流事件。
                Event::Tick(t) if !is_sim_tick => {
                    let mut payload = HashMap::new();
                    payload.insert("timestamp", t.timestamp.to_string());
                    payload.insert("price", t.price.to_string());
                    payload.insert("volume", t.volume.to_string());
                    engine.emit_stream_event(py, "tick", Some(t.symbol.as_str()), "info", payload);
                }
                _ => {}
            }
        }
        Ok(ProcessorResult::Next)
    }
}
