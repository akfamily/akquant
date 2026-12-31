use super::*;

impl DataProcessor {
    /// simulate_ticks: 队列空时从行情源预取一组同时间戳的事件。
    ///
    /// 这一组里每根有资格的 K 线(spec S6)各生成四个模拟 tick; 全部模拟 tick 按
    /// (时间戳, 标的)排在前面, K 线按原顺序排在后面。行情源里出现真实 tick 即报错。
    pub(super) fn refill_pending_sim(&mut self, engine: &mut Engine) -> crate::error::Result<()> {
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
            for tick in crate::pipeline::stages::sim_ticks::simulated_ticks(bar, floor) {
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
}

/// simulate_ticks: 传给 `simulated_ticks` 的"上一个行情事件时间"。K 线晚于当前交易日
/// 收盘(或尚未开过交易日)时取它与这根 K 线所属交易日区间起点(上一交易日收盘)的较大者,
/// 四个模拟 tick 于是都严格晚于该收盘, 不会落进前一交易日、夹在它的日终结算前后
/// (spec S5)。取不到区间(日历越界)时退回当前交易日的收盘时刻。
pub(super) fn sim_tick_floor(
    engine: &mut Engine,
    bar_ts: i64,
    last_ts: i64,
) -> crate::error::Result<i64> {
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
pub(super) fn restore_prices_before_sim_ticks(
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
fn real_tick_error() -> crate::error::AkQuantError {
    crate::error::AkQuantError::DataError(
        "simulate_ticks=True 时数据里不能有真实 tick: 模拟 tick 由引擎按 K 线生成".to_string(),
    )
}
