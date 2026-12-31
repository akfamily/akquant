use super::*;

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
                                target: "akquant::pipeline::stages::data",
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
                            target: "akquant::pipeline::stages::data",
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
                (Some(et), Some(tt)) if tt <= et => FeedAction::Timer,
                (Some(_), _) => {
                    let (event, session) = self.pending_sim.pop_front().expect("队首存在");
                    sim_session = session;
                    FeedAction::Event(Box::new(event))
                }
                (None, Some(_)) => FeedAction::Timer,
                (None, None) => FeedAction::End,
            }
        } else {
            let wakeup = engine.event_manager.receiver();
            engine.state.feed.next_action(next_timer_time, engine.wait_policy.as_ref(), wakeup)
        };

        match action {
            FeedAction::Wait => Ok(ProcessorResult::Loop),
            FeedAction::End => {
                self.finalize_current_timestamp(engine, py);
                Ok(ProcessorResult::Break)
            }
            FeedAction::Timer => self.handle_timer(engine, py, strategy),
            FeedAction::Event(event) => {
                self.handle_event(engine, py, strategy, *event, sim_session)
            }
        }
    }
}
