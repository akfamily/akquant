use super::*;

impl SessionResolver {
    pub(super) fn day_window(
        &self,
        schedule: &Arc<SessionSchedule>,
        day: NaiveDate,
    ) -> Result<Arc<DayWindow>, CalendarError> {
        // 按时段表实例（Arc 指针）缓存：name 由调用方指定，可能重名。
        let key = (Arc::as_ptr(schedule) as usize, day);
        if let Some(w) = self.windows.lock().expect("缓存锁").get(&key) {
            return Ok(w.clone());
        }
        let cal = self.calendar_for(schedule);
        let prev = if schedule.has_night() {
            match cal.before(day) {
                Ok(p) => Some(p),
                // 日历首日没有前一交易日：只展开日盘段，夜盘归属未知
                Err(_) if cal.first_day() == Some(day) => None,
                Err(e) => return Err(e),
            }
        } else {
            None
        };
        let night_known = prev.is_some() || !schedule.has_night();
        let mut segments = Vec::with_capacity(schedule.segments.len());
        for seg in &schedule.segments {
            let anchor_date = match seg.anchor {
                Anchor::PrevTradingDay => match prev {
                    Some(p) => p,
                    None => continue,
                },
                Anchor::TradingDay => day,
            };
            segments.push((
                self.local_ns(anchor_date, seg.start_sec),
                self.local_ns(anchor_date, seg.end_sec),
                seg.session,
            ));
        }
        if segments.is_empty() {
            return Err(CalendarError::NightNeedsPreviousDay { first: day });
        }
        segments.sort_by_key(|s| s.0);
        let window = Arc::new(DayWindow {
            start: segments.first().expect("非空").0,
            end: segments.iter().map(|s| s.1).max().expect("非空"),
            segments,
            night_known,
        });
        self.windows
            .lock()
            .expect("缓存锁")
            .insert(key, window.clone());
        Ok(window)
    }

    /// 交易日 T 的结束时刻。只用锚定在 T 当天的时段计算，不需要前一交易日：
    /// 交易日总以日盘收盘结束（夜盘段锚定前一交易日，结束得更早）。这样查找
    /// 时经过日历首日也不会因为“首日的前一交易日不在日历里”而报错。
    /// 全部时段都锚定前一交易日（不现实的自定义表）时退回完整窗口。
    pub(super) fn day_end(
        &self,
        schedule: &Arc<SessionSchedule>,
        day: NaiveDate,
    ) -> Result<i64, CalendarError> {
        let same_day_end = schedule
            .segments
            .iter()
            .filter(|s| s.anchor == Anchor::TradingDay)
            .map(|s| s.end_sec)
            .max();
        match same_day_end {
            Some(end_sec) => Ok(self.local_ns(day, end_sec)),
            None => Ok(self.day_window(schedule, day)?.end),
        }
    }

    /// 找出时间点 ts 所属交易日：第一个满足 ts <= day_end(T) 的交易日。
    pub(super) fn trading_day_of(
        &self,
        schedule: &Arc<SessionSchedule>,
        ts: i64,
    ) -> Result<(NaiveDate, Arc<DayWindow>), CalendarError> {
        let cal = self.calendar_for(schedule);
        let local_date = self.clock.to_local(ts).date();
        let mut search_from = local_date - Duration::days(1);
        if let Some(first) = cal.first_day() {
            if search_from < first && local_date >= first {
                search_from = first;
            }
        }
        let mut day = match cal.on_or_after(search_from) {
            Ok(d) => d,
            // 夜盘表在日历首日前一天的数据：落在首日的夜盘里，缺前一交易日无法判断
            Err(_)
                if schedule.has_night()
                    && cal.first_day() == Some(local_date + Duration::days(1)) =>
            {
                return Err(CalendarError::NightNeedsPreviousDay {
                    first: local_date + Duration::days(1),
                });
            }
            Err(e) => return Err(e),
        };
        for _ in 0..MAX_DAY_STEPS {
            if ts <= self.day_end(schedule, day)? {
                let w = self.day_window(schedule, day)?;
                // 首日窗口缺夜盘段：早于日盘首段的时间点可能属于未知的夜盘
                if !w.night_known && ts < w.start {
                    return Err(CalendarError::NightNeedsPreviousDay { first: day });
                }
                return Ok((day, w));
            }
            day = cal.after(day)?;
        }
        // 不变量：搜索从 on_or_after(local_date - 1) 起；local_date 之后的任何交易日，
        // 其 day_end 不小于当天本地 0 点，必大于 ts，故最多 3 步命中（全部时段都锚定
        // 前一交易日时 4 步）。
        unreachable!(
            "交易日查找超过 {MAX_DAY_STEPS} 步：时段表 {}",
            schedule.name
        )
    }

    pub(super) fn session_at(w: &DayWindow, ts: i64) -> TradingSession {
        if ts < w.start {
            return TradingSession::Closed;
        }
        if let Some(s) = w.segments.iter().find(|s| s.0 <= ts && ts < s.1) {
            return s.2;
        }
        // 恰好等于某段结束、且没有段从该时刻开始：归入该段（收盘那一笔）。
        if !w.segments.iter().any(|s| s.0 == ts) {
            if let Some(s) = w.segments.iter().find(|s| s.1 == ts) {
                return s.2;
            }
        }
        TradingSession::Closed
    }

    pub fn resolve_instant(
        &self,
        symbol: &str,
        asset_type: Option<AssetType>,
        ts: i64,
    ) -> Result<Resolution, CalendarError> {
        let schedule = self.schedule_for(symbol, asset_type);
        let (trading_day, w) = self.trading_day_of(&schedule, ts)?;
        Ok(Resolution {
            trading_day,
            session: Self::session_at(&w, ts),
        })
    }

    /// 品种在时间点 `ts` 的时段（同 [`Self::resolve_instant`]，只取时段），解析出错
    /// 返回 `None`。结果只取决于（时段表, 时刻），按此缓存：定时器清空时间片后，
    /// 同一时刻同一时段表上的多笔订单只解析一次。
    pub fn session_at_instant(
        &self,
        symbol: &str,
        asset_type: Option<AssetType>,
        ts: i64,
    ) -> Option<TradingSession> {
        let schedule = self.schedule_for(symbol, asset_type);
        let key = Arc::as_ptr(&schedule) as usize;
        let mut cache = self.instant_cache.lock().expect("缓存锁");
        if cache.0 != ts {
            cache.0 = ts;
            cache.1.clear();
        } else if let Some((_, hit)) = cache.1.iter().find(|(k, _)| *k == key) {
            return *hit;
        }
        #[cfg(test)]
        self.instant_resolves
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let session = self
            .trading_day_of(&schedule, ts)
            .ok()
            .map(|(_, w)| Self::session_at(&w, ts));
        cache.1.push((key, session));
        session
    }

    pub fn resolve_bar(
        &self,
        symbol: &str,
        asset_type: Option<AssetType>,
        interval_start: Option<i64>,
        end: i64,
    ) -> Result<Resolution, CalendarError> {
        let point = end.saturating_sub(1);
        let start = match interval_start {
            Some(s) if s >= end => return Err(CalendarError::InvalidInterval { start: s, end }),
            Some(s) => s,
            None => return self.resolve_instant(symbol, asset_type, point),
        };
        let schedule = self.schedule_for(symbol, asset_type);
        let (trading_day, _) = self.trading_day_of(&schedule, point)?;
        // 区间左开：从 start + 1 所属交易日扫起；它落在日历外时只扫 bar 自己的交易日。
        let mut day = match self.trading_day_of(&schedule, start + 1) {
            Ok((d, _)) => d,
            Err(_) => trading_day,
        };
        let cal = self.calendar_for(&schedule);
        let mut best = TradingSession::Closed;
        for _ in 0..MAX_SPAN_DAYS {
            let w = self.day_window(&schedule, day)?;
            for &(s, e, sess) in &w.segments {
                // 时段 [s, e) 与 bar 区间 (start, end] 有正长度交集
                if s.max(start) < e.min(end) && rank(sess) > rank(best) {
                    best = sess;
                }
            }
            if day >= trading_day {
                break;
            }
            day = cal.after(day)?;
        }
        Ok(Resolution {
            trading_day,
            session: best,
        })
    }

    /// 包含时刻 `instant` 的时段区间 `[start, end)` 与其时段；落在两段之间
    /// （午休以外的间隙、收盘后到下一交易日开盘前）时返回间隙与 `Closed`。
    ///
    /// 区间按半开处理：`instant` 恰为某段结束时返回其后的间隙（与 `session_at`
    /// 把收盘那一笔归入最后一段不同）。调用方须传严格落在所求区间内的时刻——
    /// 终点戳事件（bar、收盘 tick）传 `ts - 1`。
    pub fn segment_span_at(
        &self,
        symbol: &str,
        asset_type: Option<AssetType>,
        instant: i64,
    ) -> Result<(i64, i64, TradingSession), CalendarError> {
        let schedule = self.schedule_for(symbol, asset_type);
        let (day, w) = self.trading_day_of(&schedule, instant)?;
        if let Some(&(s, e, sess)) = w.segments.iter().find(|s| s.0 <= instant && instant < s.1) {
            return Ok((s, e, sess));
        }
        // 间隙：左界 = 不晚于 instant 的最近段结束（没有则取前一交易日结束），
        // 右界 = 晚于 instant 的最近段开始（没有则取下一交易日的第一段开始）。
        let cal = self.calendar_for(&schedule);
        let left = match w
            .segments
            .iter()
            .map(|s| s.1)
            .filter(|&e| e <= instant)
            .max()
        {
            Some(e) => e,
            None => match cal.before(day) {
                Ok(prev) => self.day_end(&schedule, prev)?,
                // 日历首日之前没有交易日：间隙左界无界
                Err(_) => i64::MIN,
            },
        };
        let right = match w
            .segments
            .iter()
            .map(|s| s.0)
            .filter(|&s| s > instant)
            .min()
        {
            Some(s) => s,
            None => {
                let next = cal.after(day)?;
                self.day_window(&schedule, next)?.start
            }
        };
        Ok((left, right, TradingSession::Closed))
    }

    /// 会话级时段：在用时段表中优先级最高者（见 `rank`），按“`ts` 前 1ns”判断。
    /// 用于不属于任何品种的事件（定时器）；任一表解析出错按 `Closed` 计。
    pub fn session_level_instant(&self, ts: i64) -> TradingSession {
        let point = ts.saturating_sub(1);
        let mut best = TradingSession::Closed;
        for s in self.active_schedules() {
            // 解析出错（时刻超出交易日历等）按连续竞价，与撮合的回退
            // （SessionView::session_for）一致：日历缺口不应阻断撮合，数据层的
            // 闭市/日历告警已提示用户。
            let sess = match self.trading_day_of(&s, point) {
                Ok((_, w)) => Self::session_at(&w, point),
                Err(_) => TradingSession::Continuous,
            };
            if rank(sess) > rank(best) {
                best = sess;
            }
        }
        best
    }
}
