use super::*;

impl SessionResolver {
    /// 解析器使用的本地时钟（时区）。
    pub(crate) fn clock(&self) -> &LocalClock {
        &self.clock
    }

    pub(crate) fn new(
        clock: LocalClock,
        calendar: Option<TradingCalendar>,
        sessions: Vec<(String, SessionSchedule)>,
    ) -> Result<Self, String> {
        let builtin = |n: &str| Arc::new(template(n).expect("内置模板"));
        let mut explicit_default = None;
        let mut by_prefix = Vec::new();
        for (key, schedule) in sessions {
            let k = key.trim().to_ascii_lowercase();
            if k.is_empty() {
                return Err("sessions 的键不能为空字符串".to_string());
            }
            if k == "default" {
                explicit_default = Some(Arc::new(schedule));
            } else {
                by_prefix.push((k, Arc::new(schedule)));
            }
        }
        by_prefix.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        Ok(Self {
            weekdays: Self::weekday_base(&clock),
            all_days: TradingCalendar::AllDays,
            clock,
            calendar,
            explicit_default,
            by_prefix,
            stock_default: builtin("CN_STOCK"),
            futures_default: builtin("CN_FUTURES_DAY"),
            option_default: builtin("CN_OPTION"),
            always_open: builtin("ALWAYS_OPEN"),
            windows: Mutex::new(HashMap::new()),
            blocks: Mutex::new(HashMap::new()),
            active: Vec::new(),
            active_symbols: Vec::new(),
            asset_types: HashMap::new(),
            option_underlyings: HashMap::new(),
            instant_cache: Mutex::new((i64::MIN, Vec::new())),
            #[cfg(test)]
            instant_resolves: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// 非全天候时段表的缺省日历：中国时区用内置交易所日历，其余按工作日。
    pub(super) fn weekday_base(clock: &LocalClock) -> TradingCalendar {
        if clock.is_china() {
            TradingCalendar::ChinaExchange
        } else {
            TradingCalendar::Weekdays
        }
    }

    /// 会话日历是否为内置的中国交易所日历（未传交易日历、中国时区、且不是全日历兜底）。
    pub fn uses_builtin_calendar(&self) -> bool {
        self.calendar.is_none() && self.clock.is_china() && !self.uses_all_days_fallback()
    }

    /// 会话日历在 `day` 是否有内置交易所日历的数据：否则该日按“周一至周五”推算。
    pub fn builtin_calendar_covers(&self, day: NaiveDate) -> bool {
        self.uses_builtin_calendar() && crate::calendar::cn_exchange::covers(day)
    }

    /// 缺省日历（未传交易日历时的工作日 / 每天 / 内置交易所日历）应用修正量；显式日历
    /// 不受影响。只在构造后、使用前调用（缓存随之清空）。
    pub(crate) fn set_calendar_overrides(
        &mut self,
        overrides: &crate::calendar::trading_calendar::CalendarOverrides,
    ) {
        self.weekdays = Self::weekday_base(&self.clock).with_overrides(overrides);
        self.all_days = TradingCalendar::AllDays.with_overrides(overrides);
        self.windows.lock().expect("windows 锁被污染").clear();
        self.blocks.lock().expect("blocks 锁被污染").clear();
        *self.instant_cache.lock().expect("instant_cache 锁被污染") = (i64::MIN, Vec::new());
    }

    pub fn uses_fallback_calendar(&self) -> bool {
        self.calendar.is_none()
    }

    /// 会话日历是否为全日历兜底：未传交易日历，且在用时段表的缺省日历全是 AllDays
    /// （如非中国时区的 ALWAYS_OPEN）。此时每个自然日（含周末）都算交易日。
    pub fn uses_all_days_fallback(&self) -> bool {
        self.calendar.is_none()
            && self
                .active_schedules()
                .iter()
                .all(|s| s.fallback_calendar == FallbackCalendar::AllDays)
    }

    pub fn set_active(&mut self, symbols: &[(String, Option<AssetType>)]) {
        self.active_symbols = symbols.to_vec();
        self.asset_types = symbols
            .iter()
            .filter_map(|(s, t)| t.map(|t| (s.trim().to_ascii_lowercase(), t)))
            .collect();
        self.recompute_active();
    }

    /// 设置期权 → 标的映射：期权未命中 sessions 前缀、且标的在 set_active 中登记为期货时，
    /// 期权使用标的的时段表（否则仍用 CN_OPTION）。与 set_active 的调用先后无关。
    pub fn set_option_underlyings(&mut self, mapping: &[(String, String)]) {
        self.option_underlyings = mapping
            .iter()
            .map(|(o, u)| (o.trim().to_ascii_lowercase(), u.trim().to_ascii_lowercase()))
            .collect();
        self.recompute_active();
    }

    pub(super) fn recompute_active(&mut self) {
        let mut active: Vec<Arc<SessionSchedule>> = Vec::new();
        for (symbol, asset_type) in &self.active_symbols {
            let s = self.schedule_for(symbol, *asset_type);
            if !active.iter().any(|a| Arc::ptr_eq(a, &s)) {
                active.push(s);
            }
        }
        self.active = active;
    }

    pub(super) fn active_schedules(&self) -> Vec<Arc<SessionSchedule>> {
        if !self.active.is_empty() {
            return self.active.clone();
        }
        vec![
            self.explicit_default
                .clone()
                .unwrap_or_else(|| self.stock_default.clone()),
        ]
    }

    /// 会话日历：用户日历；否则在用表全为 AllDays 缺省时用 AllDays，否则按时区取
    /// 内置交易所日历（中国时区）或工作日。
    pub(super) fn session_calendar(&self) -> &TradingCalendar {
        if let Some(c) = &self.calendar {
            return c;
        }
        if self.uses_all_days_fallback() {
            &self.all_days
        } else {
            &self.weekdays
        }
    }

    pub fn session_day_end(&self, day: NaiveDate) -> Result<i64, CalendarError> {
        let mut end = i64::MIN;
        for s in self.active_schedules() {
            end = end.max(self.day_end(&s, day)?);
        }
        Ok(end)
    }

    /// `day` 是否为会话日历上的交易日。
    pub fn is_session_day(&self, day: NaiveDate) -> bool {
        self.session_calendar().is_trading_day(day)
    }

    /// 会话日历上 `day` 之后的下一个交易日。
    pub fn next_session_day(&self, day: NaiveDate) -> Result<NaiveDate, CalendarError> {
        self.session_calendar().after(day)
    }

    pub fn session_day_span(&self, day: NaiveDate) -> Result<(i64, i64), CalendarError> {
        let prev = self.session_calendar().before(day)?;
        Ok((self.session_day_end(prev)?, self.session_day_end(day)?))
    }

    /// 会话日历上 `day` 之前的上一个交易日。
    pub fn session_calendar_before(&self, day: NaiveDate) -> Result<NaiveDate, CalendarError> {
        self.session_calendar().before(day)
    }

    /// 交易日 `day` 在用时段表中的最早时段起点（UTC 纳秒，含已展开的夜盘段）。
    ///
    /// 日历首日的夜盘未展开（缺前一交易日）时只看锚定当日的时段。
    pub fn session_day_first_start(&self, day: NaiveDate) -> Result<i64, CalendarError> {
        let mut best = i64::MAX;
        for s in self.active_schedules() {
            let w = self.day_window(&s, day)?;
            if let Some(start) = w.segments.iter().map(|x| x.0).min() {
                best = best.min(start);
            }
        }
        Ok(best)
    }

    /// 交易日 `day` 在用时段表中最早的连续竞价段起点；没有连续竞价段时为 `None`。
    pub fn session_day_first_continuous_start(
        &self,
        day: NaiveDate,
    ) -> Result<Option<i64>, CalendarError> {
        let mut best: Option<i64> = None;
        for s in self.active_schedules() {
            let w = self.day_window(&s, day)?;
            if let Some(start) = w
                .segments
                .iter()
                .filter(|x| x.2 == TradingSession::Continuous)
                .map(|x| x.0)
                .min()
            {
                best = Some(best.map_or(start, |b| b.min(start)));
            }
        }
        Ok(best)
    }

    /// ts 所属的会话交易日：第一个满足 ts <= session_day_end(T) 的交易日。
    pub fn session_trading_day(&self, ts: i64) -> Result<NaiveDate, CalendarError> {
        let cal = self.session_calendar();
        let local_date = self.clock.to_local(ts).date();
        let mut search_from = local_date - Duration::days(1);
        if let Some(first) = cal.first_day()
            && search_from < first
            && local_date >= first
        {
            search_from = first;
        }
        let mut day = cal.on_or_after(search_from)?;
        // 不变量同 trading_day_of：最多 3~4 步。
        for _ in 0..MAX_DAY_STEPS {
            if ts <= self.session_day_end(day)? {
                return Ok(day);
            }
            day = cal.after(day)?;
        }
        unreachable!("会话交易日查找超过 {MAX_DAY_STEPS} 步")
    }

    pub fn schedule_for(
        &self,
        symbol: &str,
        asset_type: Option<AssetType>,
    ) -> Arc<SessionSchedule> {
        let lower = symbol.trim().to_ascii_lowercase();
        if let Some((_, s)) = self
            .by_prefix
            .iter()
            .find(|(p, _)| lower.starts_with(p.as_str()))
        {
            return s.clone();
        }
        // 商品期权：标的是已登记的期货时跟随标的（标的自己再按前缀/默认取表）。
        if asset_type == Some(AssetType::Option)
            && let Some(underlying) = self.option_underlyings.get(&lower)
            && self.asset_types.get(underlying) == Some(&AssetType::Futures)
        {
            return self.schedule_for(underlying, Some(AssetType::Futures));
        }
        if let Some(s) = &self.explicit_default {
            return s.clone();
        }
        match asset_type {
            Some(AssetType::Stock) | Some(AssetType::Fund) => self.stock_default.clone(),
            Some(AssetType::Futures) => self.futures_default.clone(),
            Some(AssetType::Option) => self.option_default.clone(),
            _ => self.always_open.clone(),
        }
    }

    pub(super) fn calendar_for(&self, schedule: &SessionSchedule) -> &TradingCalendar {
        match &self.calendar {
            Some(c) => c,
            None => match schedule.fallback_calendar {
                FallbackCalendar::Weekdays => &self.weekdays,
                FallbackCalendar::AllDays => &self.all_days,
            },
        }
    }

    pub(super) fn local_ns(&self, date: NaiveDate, secs: u32) -> i64 {
        let midnight = date.and_hms_opt(0, 0, 0).expect("0 点合法");
        self.clock
            .local_to_nanos(midnight + Duration::seconds(i64::from(secs)))
    }

    /// `set_active` 登记的标的资产类型（键按 `trim().lower()` 匹配）；未登记为 `None`。
    pub(crate) fn registered_asset_type(&self, symbol: &str) -> Option<AssetType> {
        self.asset_types
            .get(&symbol.trim().to_ascii_lowercase())
            .copied()
    }

    /// 品种在 `ts` 所属交易日 D 的 `(前一交易日收盘, D 首段起点, D 收盘, 下一交易日
    /// 首段起点)`（UTC 纳秒，按该品种自己的时段表）。前一/下一交易日不在日历内时
    /// 对应项为 `None`。
    ///
    /// `ts` 落在 `(前一交易日收盘, D 收盘]` 内；`ts < D 首段起点` 即处于前一交易日
    /// 收盘后的闭市间隙。
    pub(crate) fn symbol_day_span(
        &self,
        symbol: &str,
        asset_type: Option<AssetType>,
        ts: i64,
    ) -> Result<(Option<i64>, i64, i64, Option<i64>), CalendarError> {
        let schedule = self.schedule_for(symbol, asset_type);
        let (day, w) = self.trading_day_of(&schedule, ts)?;
        let close = self.day_end(&schedule, day)?;
        let cal = self.calendar_for(&schedule);
        let prev_close = match cal.before(day) {
            Ok(prev) => Some(self.day_end(&schedule, prev)?),
            Err(_) => None,
        };
        let next_start = match cal.after(day) {
            Ok(next) => self.day_window(&schedule, next).ok().map(|nw| nw.start),
            Err(_) => None,
        };
        Ok((prev_close, w.start, close, next_start))
    }

    pub fn day_bounds(
        &self,
        symbol: &str,
        asset_type: Option<AssetType>,
        trading_day: NaiveDate,
    ) -> Result<(i64, i64), CalendarError> {
        let schedule = self.schedule_for(symbol, asset_type);
        let w = self.day_window(&schedule, trading_day)?;
        Ok((w.start, w.end))
    }
}
