use super::close::*;
use super::*;

/// 定时器事件的会话时段: 本时间片有品种时段时取其中优先级最高者(与撮合先查本片
/// 一致), 否则取定时器时刻的会话级时段。
///
/// 普通定时器按时刻前 1ns 求(与行情同口径); 生命周期事件(`at_instant`)按事件时刻
/// 本身求——收盘后事件在收盘 + 1ns, 应为闭市而不是收盘竞价/连续竞价。
fn timer_session(
    engine: &mut Engine,
    ts: i64,
    at_instant: bool,
) -> crate::error::Result<TradingSession> {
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
fn emit_after_trading(engine: &mut Engine, day: NaiveDate, ts: i64) -> crate::error::Result<()> {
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

impl DataProcessor {
    pub(super) fn handle_timer(
        &mut self,
        engine: &mut Engine,
        strategy: &crate::engine::strategy_handler::StrategyHandle,
    ) -> crate::error::Result<ProcessorResult> {
        if let Some(timer) = engine.timers.pop() {
            // 引擎内部的日终结算定时器: 本身不转给策略; 真的结算了当日时, 发出
            // 收盘后生命周期事件(after_trading)交给策略。
            if timer.is_day_close() {
                if timer.timestamp > self.last_timestamp {
                    self.finalize_current_timestamp(engine);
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
                        open_trading_day(engine, strategy, day, timer.timestamp)?;
                        if let Some((_, end)) = engine.current_day_span
                            && engine.trading_day_ends.last().map(|(d, _)| *d) != Some(day)
                        {
                            engine.trading_day_ends.push((day, end));
                        }
                        engine.scheduled_day_close = Some(day);
                    }
                    // 结算时刻是会话收盘, 不是定时器时刻(实盘有宽限)。
                    let close_ts = match (engine.current_trading_day, engine.current_day_span) {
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
                        dispatch_day_close_windows(engine, strategy, day, close_ts)?;
                        run_day_close_settlement(engine, day, close_ts);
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
                            engine.schedule_lifecycle_for_event(next_ts, timer.timestamp)?;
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
                && timer
                    .lifecycle()
                    .is_some_and(|(kind, _)| kind != crate::model::timer::LIFECYCLE_AFTER_TRADING)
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
                self.finalize_current_timestamp(engine);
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
}
