use super::*;

impl WindowAggregator {
    /// `point` 所在的交易块(按品种缓存)。外层 `None` = 无解析器或解析出错(退回本地
    /// 时钟), 内层 `None` = 落在块外(午休、闭市)。
    pub(super) fn block_for(&mut self, symbol: &str, point: i64) -> Option<Option<TradingBlock>> {
        if let Some(b) = self.block_cache.get(symbol)
            && b.start <= point
            && point < b.end
        {
            return Some(Some(*b));
        }
        let resolver = &self.resolver.as_ref()?.0;
        let asset_type = self.asset_types.get(symbol).copied();
        let block = resolver.block_at(symbol, asset_type, point).ok()?;
        if let Some(b) = block {
            self.block_cache.insert(symbol.to_string(), b);
        }
        Some(block)
    }

    /// `point` 所属的交易日区间(按品种缓存); 无解析器或解析出错返回 `None`。
    /// 引擎指定了归属交易日(实盘收盘宽限期内的 bar, 见 [`Self::update_in_day`])时
    /// 取该交易日的区间, 不查也不写缓存。
    pub(super) fn day_for(&mut self, symbol: &str, point: i64) -> Option<DaySpan> {
        if self.forced_day.is_none()
            && let Some(s) = self.day_cache.get(symbol)
            && s.lower < point
            && point <= s.close
        {
            return Some(*s);
        }
        let resolver = &self.resolver.as_ref()?.0;
        let asset_type = self.asset_types.get(symbol).copied();
        let day = match self.forced_day {
            Some(day) => day,
            None => {
                resolver
                    .resolve_instant(symbol, asset_type, point)
                    .ok()?
                    .trading_day
            }
        };
        let (open, close) = resolver.day_bounds(symbol, asset_type, day).ok()?;
        let prev = resolver
            .previous_trading_day(symbol, asset_type, day)
            .ok()
            .and_then(|prev| {
                resolver
                    .day_bounds(symbol, asset_type, prev)
                    .ok()
                    .map(|(_, c)| (prev, c))
            });
        let span = DaySpan {
            day,
            // 前一交易日未知(日历首日)时只缓存开盘后的部分
            lower: prev.map_or(open - 1, |(_, c)| c),
            close,
            label: self.day_label(day, close),
            prev_label: prev.map(|(d, c)| self.day_label(d, c)),
        };
        if self.forced_day.is_none() {
            self.day_cache.insert(symbol.to_string(), span);
        }
        Some(span)
    }

    /// 交易日 `day` 的日线窗口标签: 收盘恰为次日本地 0 点时取前 1ns。
    pub(super) fn day_label(&self, day: NaiveDate, close: i64) -> i64 {
        let next_midnight = (day + Duration::days(1))
            .and_hms_opt(0, 0, 0)
            .map(|t| self.clock.local_to_nanos(t));
        if next_midnight == Some(close) {
            close - 1
        } else {
            close
        }
    }

    /// 日内窗口(`period` 秒)的归属。
    pub(super) fn place_intraday(
        &mut self,
        sub_idx: usize,
        symbol: &str,
        point: i64,
        local_ts: NaiveDateTime,
        period: i64,
    ) -> Placement {
        let period_ns = period * NS_PER_SEC;
        let clock_label = self.clock.ceil_label(local_ts, period);
        if self.subscriptions[sub_idx].sessions.is_empty() {
            match self.block_for(symbol, point) {
                Some(Some(block)) => {
                    if let Some((label, start)) = block.bucket(point + 1, period_ns) {
                        return Placement {
                            label,
                            session_key: Some((block.trading_day, block.index as i32)),
                            date: block.trading_day,
                            trading_day: Some(block.trading_day),
                            interval_start: Some(start),
                            close_at: Some(label),
                        };
                    }
                    return Placement {
                        label: clock_label.min(block.end),
                        session_key: Some((block.trading_day, block.index as i32)),
                        date: block.trading_day,
                        trading_day: Some(block.trading_day),
                        interval_start: Some((clock_label - period_ns).max(block.start)),
                        close_at: Some(clock_label.min(block.end)),
                    };
                }
                Some(None) => {
                    if let Some(span) = self.day_for(symbol, point) {
                        return Placement {
                            label: clock_label,
                            session_key: Some((span.day, -1)),
                            date: span.day,
                            trading_day: Some(span.day),
                            interval_start: Some(clock_label - period_ns),
                            close_at: Some(clock_label),
                        };
                    }
                }
                None => {}
            }
            return Placement {
                label: clock_label,
                session_key: None,
                date: local_ts.date(),
                trading_day: None,
                interval_start: Some(clock_label - period_ns),
                close_at: Some(clock_label),
            };
        }
        // 手写时段: 序号按用户列表, 交易日由解析器求(没有时取时段起点的本地日期)。
        let local_point = self.clock.to_local(point);
        let hit = self.subscriptions[sub_idx].session_at(local_point);
        let span = self.day_for(symbol, point);
        match hit {
            Some((idx, start, end)) => {
                let start_ns = self.clock.local_to_nanos(start);
                let end_ns = self.clock.local_to_nanos(end);
                let day = span.map_or(start.date(), |s| s.day);
                let label = clock_label.min(end_ns);
                Placement {
                    label,
                    session_key: Some((day, idx)),
                    date: day,
                    trading_day: span.map(|s| s.day),
                    interval_start: Some((clock_label - period_ns).max(start_ns)),
                    close_at: Some(label),
                }
            }
            None => {
                let day = span.map_or(local_point.date(), |s| s.day);
                Placement {
                    label: clock_label,
                    session_key: Some((day, -1)),
                    date: day,
                    trading_day: span.map(|s| s.day),
                    interval_start: Some(clock_label - period_ns),
                    close_at: Some(clock_label),
                }
            }
        }
    }

    /// 交易日 `day` 所在周/月的区间(按品种缓存); 无解析器、解析出错或周期的最后一个
    /// 交易日超出日历范围时返回 `None`。
    pub(super) fn period_for(
        &mut self,
        symbol: &str,
        unit: CalendarUnit,
        day: NaiveDate,
    ) -> Option<PeriodSpan> {
        let start = unit.start_of(day);
        if let Some(p) = self
            .period_cache
            .get(symbol)
            .and_then(|slots| slots[unit.slot()])
            && p.start == start
        {
            return Some(p);
        }
        let resolver = &self.resolver.as_ref()?.0;
        let asset_type = self.asset_types.get(symbol).copied();
        let mut last_day = day;
        loop {
            let next = resolver
                .next_trading_day(symbol, asset_type, last_day)
                .ok()?;
            if unit.start_of(next) != start {
                break;
            }
            last_day = next;
        }
        let mut first_day = day;
        let prev_day = loop {
            match resolver.previous_trading_day(symbol, asset_type, first_day) {
                Ok(prev) if unit.start_of(prev) == start => first_day = prev,
                Ok(prev) => break Some(prev),
                // 日历首日之前没有交易日: 起点未知
                Err(_) => break None,
            }
        };
        let (_, close) = resolver.day_bounds(symbol, asset_type, last_day).ok()?;
        let prev_label = prev_day.and_then(|prev| {
            resolver
                .day_bounds(symbol, asset_type, prev)
                .ok()
                .map(|(_, c)| self.day_label(prev, c))
        });
        let span = PeriodSpan {
            start,
            last_day,
            label: self.day_label(last_day, close),
            prev_label,
        };
        self.period_cache.entry(symbol.to_string()).or_default()[unit.slot()] = Some(span);
        Some(span)
    }

    /// 手写时段下日线(及周、月)窗口的闭合时刻: 外层 `None` = 没有手写时段; 内层为 bar
    /// 落在"最后一段"内时该段这一次的结束时刻, 否则 `None`。段终点按段起点所在日期
    /// 换算(跨午夜段的终点在起点次日), 不按交易日 D 的日期。
    pub(super) fn manual_day_close(&self, sub_idx: usize, point: i64) -> Option<Option<i64>> {
        let sub = &self.subscriptions[sub_idx];
        sub.last_session.map(|last| {
            sub.session_at(self.clock.to_local(point))
                .filter(|(idx, _, _)| *idx as usize == last)
                .map(|(_, _, end)| self.clock.local_to_nanos(end))
        })
    }

    /// 周、月窗口的归属。
    pub(super) fn place_calendar(
        &mut self,
        sub_idx: usize,
        bar: &Bar,
        point: i64,
        local_ts: NaiveDateTime,
        unit: CalendarUnit,
    ) -> Placement {
        let span = self.day_for(&bar.symbol, point);
        // 无解析器时按 bar 时间戳的本地日期所在的周/月分组。
        let day = span.map_or(local_ts.date(), |s| s.day);
        let period = span.and_then(|_| self.period_for(&bar.symbol, unit, day));
        match (span, period) {
            (Some(s), Some(p)) => {
                // 只在周期的最后一个交易日收盘时即时闭合。
                let close_at = (s.day == p.last_day)
                    .then(|| {
                        self.manual_day_close(sub_idx, point)
                            .unwrap_or(Some(s.close))
                    })
                    .flatten();
                Placement {
                    label: p.label,
                    session_key: None,
                    date: p.start,
                    trading_day: Some(p.last_day),
                    interval_start: p.prev_label,
                    close_at,
                }
            }
            // 不知道周期的最后一个交易日: 标签跟随最后一根 bar(有交易日时取其收盘),
            // 等下一周期的第一根 bar 到达才闭合。
            _ => Placement {
                label: span.map_or(bar.timestamp, |s| s.label),
                session_key: None,
                date: unit.start_of(day),
                trading_day: None,
                interval_start: None,
                close_at: None,
            },
        }
    }

    /// 日线窗口的归属。
    pub(super) fn place_daily(
        &mut self,
        sub_idx: usize,
        bar: &Bar,
        point: i64,
        local_ts: NaiveDateTime,
    ) -> Placement {
        let span = self.day_for(&bar.symbol, point);
        // 无解析器时按 bar 时间戳的本地日期分组(旧行为)。
        let date = span.map_or(local_ts.date(), |s| s.day);
        // 手写时段: bar 落在"最后一段"内时, 在该段这一次的结束时刻闭合。
        let manual = self.manual_day_close(sub_idx, point);
        match span {
            Some(s) => Placement {
                label: s.label,
                session_key: None,
                date,
                trading_day: Some(s.day),
                interval_start: s.prev_label,
                // 闭合判据用收盘本身(不是减 1ns 的标签), 次日 0 点那根 bar 也能闭合。
                close_at: manual.unwrap_or(Some(s.close)),
            },
            // 无解析器: 本地日期分组, 标签 = 当日最后一根基础 bar 的时间戳(旧行为)。
            None => Placement {
                label: bar.timestamp,
                session_key: None,
                date,
                trading_day: None,
                interval_start: None,
                close_at: manual.flatten(),
            },
        }
    }
}
