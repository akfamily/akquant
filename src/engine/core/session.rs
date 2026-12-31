use super::*;

impl Engine {
    /// 作废会话解析器（时区、时段表、标的变化或载入存档后），窗口聚合器同步退回
    /// 无解析器状态，直到下次 [`Self::ensure_session_resolver`] 重建。
    pub(crate) fn invalidate_session_resolver(&mut self) {
        self.session_resolver = None;
        self.window_aggregator
            .write()
            .expect("window_aggregator 写锁被污染")
            .set_resolver(None, HashMap::new());
    }

    /// 运行中登记合约(同名按新参数覆盖), 见 `Event::RegisterInstruments`。
    ///
    /// 合约表在 `run()` 期间本是不变的, 依赖它的几处要一起换掉: 运行期合约表快照
    /// 与各策略上下文持有的那份、账户指标缓存(乘数、保证金率可能变了)、会话解析器
    /// (在用标的集合、期权跟随标的期货的时段表都由合约表推导)。解析器与它的区间
    /// 缓存是时段配置与合约表的纯函数, 重建不丢会话状态; 策略上下文每次回调重新取
    /// 解析器。不在 `run()` 期间调用时等同于逐个 `add_instrument` 后立即重建解析器。
    ///
    /// 两处不随之更新(接入 `run_live` 时要处理):
    /// - 当前交易日已排程的生命周期定时器(盘前、收盘等)按登记前的在用标的集合
    ///   算出, 不重排; 新合约的时段若晚于原有标的(如给纯股票会话加入有夜盘的期货),
    ///   当日收盘时点仍是原来的, 下一个交易日起按新的集合排程。
    /// - 行情网关的聚合器用的是会话启动时按当时的合约表另建的解析器(Python 侧
    ///   `LiveRunner._session_clamp_resolver`), 不是引擎这一份; 新合约在那边按
    ///   前缀/默认时段表分桶。
    pub(crate) fn register_running_instruments(
        &mut self,
        instruments: Vec<Instrument>,
    ) -> crate::error::Result<()> {
        if instruments.is_empty() {
            return Ok(());
        }
        for instrument in instruments {
            self.instruments
                .insert(instrument.symbol().to_string(), instrument);
        }
        if self.run_instruments.is_some() {
            let run_instruments = Arc::new(self.instruments.clone());
            for ctx in self.strategy_contexts.iter().flatten() {
                ctx.lock().expect("strategy context 锁被污染").instruments =
                    Arc::clone(&run_instruments);
            }
            self.run_instruments = Some(run_instruments);
        }
        self.account_metrics_memo = None;
        self.invalidate_session_resolver();
        self.ensure_session_resolver().map_err(Into::into)
    }

    /// 首次调用时按 `session_config`、引擎时区与规则 B 构造会话解析器，并把全部
    /// 已登记标的设为在用。
    pub(crate) fn ensure_session_resolver(&mut self) -> crate::error::Result<()> {
        if self.session_resolver.is_some() {
            return Ok(());
        }
        let clock = crate::calendar::clock::LocalClock::new(
            self.timezone_name.as_deref(),
            self.timezone_offset,
        );
        let user = match self.session_config.session_specs() {
            Some(specs) => Some(
                crate::calendar::resolver::build_sessions(specs).map_err(|e| crate::error::AkQuantError::ConfigError(e.to_string()))?,
            ),
            None => None,
        };
        let sessions = crate::calendar::resolver::effective_sessions(
            user,
            self.timezone_name.as_deref(),
            self.timezone_offset,
        );
        let calendar = match &self.session_config.trading_calendar {
            Some(days) => Some(
                crate::calendar::trading_calendar::TradingCalendar::explicit(days.clone())
                    .map_err(|e| crate::error::AkQuantError::ConfigError(e.to_string()))?,
            ),
            None => None,
        };
        let mut resolver =
            crate::calendar::resolver::SessionResolver::new(clock, calendar, sessions)
                .map_err(|e| crate::error::AkQuantError::ConfigError(e.to_string()))?;
        // 行情源对缺省日历的修正（显式日历不受影响）。
        resolver.set_calendar_overrides(&self.session_config.calendar_overrides);
        let active: Vec<(String, Option<crate::model::AssetType>)> = self
            .instruments
            .values()
            .map(|i| (i.symbol().to_string(), Some(i.asset_type())))
            .collect();
        // 期权 → 标的：标的为已登记期货的商品期权跟随期货时段表（由 instruments 推导，不入存档）。
        let mut underlyings: Vec<(String, String)> = self
            .instruments
            .values()
            .filter(|i| i.asset_type() == crate::model::AssetType::Option)
            .filter_map(|i| {
                i.underlying_symbol()
                    .filter(|u| !u.trim().is_empty())
                    .map(|u| (i.symbol().to_string(), u.clone()))
            })
            .collect();
        underlyings.sort();
        resolver.set_option_underlyings(&underlyings);
        resolver.set_active(&active);
        let resolver = Arc::new(resolver);
        // 多周期窗口按同一解析器切分交易日与交易块。
        let asset_types = self
            .instruments
            .values()
            .map(|i| (i.symbol().to_string(), i.asset_type()))
            .collect();
        self.window_aggregator
            .write()
            .expect("window_aggregator 写锁被污染")
            .set_resolver(Some(resolver.clone()), asset_types);
        self.session_resolver = Some(resolver);
        // 缓存的时段区间来自旧解析器（时区、时段表或标的变化后失效）。
        self.session_span_cache.clear();
        self.last_interval_session = None;
        Ok(())
    }

    /// 缺省日历告警（每次运行一次，由 `run()` 开头在解析器构造后调用）。只在交易日
    /// 确实要靠“周一至周五”推算时告警：
    ///
    /// - 传了 `trading_calendar`、在用时段表全是 ALWAYS_OPEN、或缺省日历已按回测数据
    ///   修正（`calendar_from_data`）：不告警；
    /// - 中国时区用内置交易所日历：回测不告警；实盘在内置日历将在
    ///   [`BUILTIN_CALENDAR_WARN_DAYS`] 天内到期（或已过期）时告警；
    /// - 其余（非中国时区的非全天候时段表）：按工作日推算，告警。
    ///
    /// 与闭市时段告警走同一 logger。
    pub(crate) fn warn_if_default_calendar(&self) {
        let Some(resolver) = self.session_resolver.as_ref() else {
            return;
        };
        if self.session_config.trading_calendar.is_some()
            || !resolver.uses_fallback_calendar()
            || resolver.uses_all_days_fallback()
            || self.calendar_from_data
        {
            return;
        }
        if resolver.uses_builtin_calendar() {
            if !self.state.feed.is_live() {
                return;
            }
            let (_, last) = crate::calendar::cn_exchange::coverage();
            let now_ns = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(i64::MAX);
            let today = resolver.clock().to_local(now_ns).date();
            if let Some(text) = builtin_calendar_expiry_warning(today, last) {
                log::warn!(target: "akquant::pipeline::stages::data", "{text}");
            }
            return;
        }
        log::warn!(
            target: "akquant::pipeline::stages::data",
            "未传 trading_calendar，按工作日推算交易日：节假日会被当作交易日（照常开日、结算并触发 on_pre_open / on_before_trading / on_after_trading 等钩子）。内置交易所日历只用于中国时区；其他市场请用 trading_calendar= 传入交易日列表"
        );
    }

    /// 行情事件的时段：bar 区间 `(interval_start, ts]`（无区间按 `ts` 前 1ns）落在
    /// 缓存的同一时段区间内时直接复用，否则查解析器并刷新缓存。
    pub(crate) fn event_session(
        &mut self,
        symbol: &str,
        interval_start: Option<i64>,
        ts: i64,
    ) -> crate::error::Result<crate::model::TradingSession> {
        self.ensure_session_resolver()?;
        let point = ts.saturating_sub(1);
        if let Some(&span) = self.session_span_cache.get(symbol)
            && span_covers_event(span, interval_start, ts)
        {
            return Ok(span.2);
        }
        let resolver = self.session_resolver.as_ref().expect("已构造");
        let asset_type = self.instruments.get(symbol).map(|i| i.asset_type());
        // 跨多段的区间（如只有日期的日线覆盖整个交易日）不落在单个时段区间内，上面的
        // 品种缓存永不命中。解析结果只取决于（时段表, 区间），同一时间戳上同一时段表
        // 的各品种共享：缓存最近一次的 (时段表指针, interval_start, ts) → 时段。
        let schedule_key = Arc::as_ptr(&resolver.schedule_for(symbol, asset_type)) as usize;
        let key = (schedule_key, interval_start, ts);
        if let Some((k, session)) = self.last_interval_session
            && k == key
        {
            return Ok(session);
        }
        let session = resolver
            .resolve_bar(symbol, asset_type, interval_start, ts)
            .map_err(|e| crate::error::AkQuantError::ConfigError(e.to_string()))?
            .session;
        // 只缓存与本次解析结果一致、且确实覆盖本事件的区间；多段 bar、恰在段结束的
        // 时刻等情形改记到按区间的缓存。
        match resolver.segment_span_at(symbol, asset_type, point) {
            Ok(span) if span.2 == session && span_covers_event(span, interval_start, ts) => {
                self.session_span_cache.insert(symbol.to_string(), span);
            }
            _ => self.last_interval_session = Some((key, session)),
        }
        Ok(session)
    }

    /// `ts` 所属的会话交易日。命中当前交易日区间时直接返回；实盘收盘宽限期内的
    /// 时刻归当前交易日（[`Engine::live_grace_day`]）；否则交给解析器。
    pub(crate) fn trading_day_for(&mut self, ts: i64) -> crate::error::Result<NaiveDate> {
        if let (Some(day), Some((prev_end, end))) =
            (self.current_trading_day, self.current_day_span)
            && prev_end < ts
            && ts <= end
        {
            return Ok(day);
        }
        // run() 开始时已构造; 直接驱动 pipeline 的调用方(单测)在这里补建。
        self.ensure_session_resolver()?;
        if let Some(day) = self.live_grace_day(ts) {
            return Ok(day);
        }
        let resolver = self.session_resolver.as_ref().expect("刚构造");
        let day = resolver
            .session_trading_day(ts)
            .map_err(|e| crate::error::AkQuantError::ConfigError(e.to_string()))?;
        Ok(day)
    }

    /// 风控（每日亏损、风险预算）使用的交易日：`now` 所属的会话交易日。
    ///
    /// `now` 落在当前交易日区间内、或在实盘收盘宽限期内（[`Engine::live_grace_day`]）
    /// 时为当前交易日；超出时（如次日开盘前的定时器，当日尚未开日）用解析器求，但
    /// 不开日。尚未开过日（`current_trading_day` 为空）或解析失败时退回
    /// `current_trading_day`，由调用方按本地日期兜底。
    pub(crate) fn risk_trading_day(&mut self, now: i64) -> Option<NaiveDate> {
        let current = self.current_trading_day?;
        if let Some((prev_end, end)) = self.current_day_span
            && prev_end < now
            && now <= end
        {
            return Some(current);
        }
        if self.ensure_session_resolver().is_err() {
            return Some(current);
        }
        if let Some(day) = self.live_grace_day(now) {
            return Some(day);
        }
        self.session_resolver
            .as_ref()
            .and_then(|r| r.session_trading_day(now).ok())
            .or(Some(current))
    }

    /// 实盘收盘宽限：当前交易日 D 尚未结算，且 `ts` 在 D 的会话收盘之后、收盘定时器
    /// （收盘 + `live_day_close_delay_ns`）之内（含），并早于 D 的下一交易日首段起点
    /// 时返回 `Some(D)`——该时刻的事件仍归 D，不开下一交易日。回测（feed 非 live）、
    /// 宽限为 0、D 已结算或解析器未构造时为 `None`。只改事件归属，不改结算时刻与
    /// 结算价（Ruling S8-1）；`trading_day_at` 是纯日历查询，不经过这里。
    pub(crate) fn live_grace_day(&self, ts: i64) -> Option<NaiveDate> {
        if !self.state.feed.is_live() || self.live_day_close_delay_ns <= 0 {
            return None;
        }
        let day = self.current_trading_day?;
        if self.last_settled_trading_day.is_some_and(|s| s >= day) {
            return None;
        }
        let resolver = self.session_resolver.as_ref()?;
        let close = match self.current_day_span {
            Some((_, end)) => end,
            None => resolver.session_day_end(day).ok()?,
        };
        in_close_grace(resolver, day, close, ts, self.live_day_close_delay_ns).then_some(day)
    }

    /// 已归当前交易日、但晚于其收盘的事件时刻：只有实盘收盘宽限期内的行情如此
    /// （数据阶段开日之后判断）。这些行情不撮合、不记权益点，也不进结算价。
    pub(crate) fn event_in_live_grace(&self, ts: i64) -> bool {
        self.state.feed.is_live()
            && self.current_trading_day.is_some()
            && self.last_settled_trading_day != self.current_trading_day
            && self.current_day_span.is_some_and(|(_, end)| ts > end)
    }

    pub(crate) fn is_active_timestamp(&self, timestamp: i64) -> bool {
        self.active_start_time_ns
            .is_none_or(|start_ns| timestamp >= start_ns)
    }

    /// 当前事件是否为模拟 tick。
    #[inline]
    pub(crate) fn on_simulated_tick(&self) -> bool {
        self.simulate_ticks && matches!(self.current_event, Some(Event::Tick(_)))
    }

    /// 本步(模拟 tick)是否把订单回调留到下一步: tick 通道没有未了结的订单时不派发,
    /// `on_tick` 为空的策略的订单回调于是永远落在 K 线步或定时器步(spec S8)。
    #[inline]
    pub(crate) fn hold_order_events_on_step(&self) -> bool {
        self.on_simulated_tick() && self.sim_tick_open_orders.is_empty()
    }

    pub(crate) fn current_event_timestamp(&self) -> Option<i64> {
        match self.current_event.as_ref() {
            Some(Event::Bar(bar)) => Some(bar.timestamp),
            Some(Event::Tick(tick)) => Some(tick.timestamp),
            Some(Event::Timer(timer)) => Some(timer.timestamp),
            _ => None,
        }
    }

    fn effective_terminal_timestamp_for_timer(&self, timer: &Timer) -> Option<i64> {
        if let Some(source_ts) = timer
            .payload
            .strip_prefix("__framework_cross_section__|")
            .and_then(|payload| payload.rsplit('|').next())
            .and_then(|value| value.parse::<i64>().ok())
        {
            return Some(source_ts);
        }
        // 收盘后生命周期事件不是行情：期末时刻仍取当日最后一个行情事件，不在收盘之后
        // 多补一个权益点/持仓快照。
        if let Some((crate::model::timer::LIFECYCLE_AFTER_TRADING, _)) = timer.lifecycle() {
            return Some(
                self.last_event_ts_in_day
                    .unwrap_or_else(|| timer.timestamp.saturating_sub(1)),
            );
        }
        Some(timer.timestamp)
    }

    pub(crate) fn terminal_result_timestamp(&self) -> Option<i64> {
        match self.current_event.as_ref() {
            Some(Event::Bar(bar)) => Some(bar.timestamp),
            Some(Event::Tick(tick)) => Some(tick.timestamp),
            Some(Event::Timer(timer)) => self.effective_terminal_timestamp_for_timer(timer),
            _ => self.clock.timestamp(),
        }
    }

    /// 结果的期末点 `(时刻, 计价用的价格表)`。价格表为 `None` 时按 `last_prices` 计价。
    ///
    /// 实盘会话在当前交易日 D 收盘后、下一交易日首个行情前结束（含宽限期内与收盘
    /// 定时器之后）：期末点按收盘时刻的最新价（结算价快照，宽限期内没有行情时即
    /// `last_prices`）计价——D 的日末值与收盘结算快照一致，不含宽限期内的行情价。
    /// “已过收盘”指期末时刻不早于收盘、D 已结算或时钟已过收盘，三者任一即可：最后
    /// 一个事件是 `on_after_trading` 生命周期定时器时，期末时刻取收盘前最后一个行情
    /// 事件，但最新价可能已含宽限价，仍须按快照计价。期末时刻晚于收盘时钳到收盘，
    /// 早于收盘时保持不变。期末时刻恰为收盘（最后一个事件是聚合器收盘钳制的收盘
    /// bar，其 close 含宽限价）时同样按结算价快照计价；没有快照时与原先相同。其余
    /// 情形（含回测）取 [`Engine::terminal_result_timestamp`]。
    pub(crate) fn terminal_result_point(&self) -> (Option<i64>, Option<HashMap<String, Decimal>>) {
        let ts = self.terminal_result_timestamp();
        if !self.state.feed.is_live() {
            return (ts, None);
        }
        let (Some(t), Some(day), Some((_, close))) =
            (ts, self.current_trading_day, self.current_day_span)
        else {
            return (ts, None);
        };
        let past_close = t >= close
            || self.last_settled_trading_day.is_some_and(|s| s >= day)
            || self.clock.timestamp().is_some_and(|now| now > close);
        if !past_close {
            return (ts, None);
        }
        let prices = self
            .day_close_prices
            .as_ref()
            .filter(|(d, _)| *d == day)
            .map(|(_, p)| p.clone());
        (Some(t.min(close)), prices)
    }

    /// 交给策略上下文、风控与撮合的“当前时刻”。生命周期事件取其触发时刻（收盘后
    /// 事件在收盘之后，其中下的单属于下一交易日）。
    pub(crate) fn context_timestamp(&self) -> i64 {
        if let Some(Event::Timer(timer)) = self.current_event.as_ref()
            && timer.is_lifecycle()
        {
            return timer.timestamp;
        }
        self.terminal_result_timestamp()
            .or_else(|| self.clock.timestamp())
            .unwrap_or(0)
    }

    /// 交易日 `day` 收盘定时器的触发时刻：回测为会话收盘 + 1ns，实盘为收盘 + 宽限。
    pub(crate) fn close_timer_ts(&mut self, day: NaiveDate) -> crate::error::Result<i64> {
        self.ensure_session_resolver()?;
        let end = self
            .session_resolver
            .as_ref()
            .expect("已构造")
            .session_day_end(day)
            .map_err(|e| crate::error::AkQuantError::ConfigError(e.to_string()))?;
        Ok(self.day_close_timer_timestamp(end))
    }

    /// 会话收盘时刻 `session_day_end` 对应的收盘定时器触发时刻（回测 + 1ns，
    /// 实盘 + `live_day_close_delay_ns`）。
    pub(crate) fn day_close_timer_timestamp(&self, session_day_end: i64) -> i64 {
        crate::model::timer::day_close_timer_timestamp(
            session_day_end,
            self.state.feed.is_live(),
            self.live_day_close_delay_ns,
        )
    }

    /// 续跑：存档所在交易日尚未结算时补登记它的收盘定时器（见 `run()` 中的说明）。
    /// 与实盘日历登记、开日登记按定时器键去重。
    pub(crate) fn schedule_resumed_day_close(&mut self) -> crate::error::Result<()> {
        if let Some(day) = self.current_trading_day
            && self
                .last_settled_trading_day
                .is_none_or(|settled| settled < day)
            && self.scheduled_day_close != Some(day)
        {
            let close_timer = self.close_timer_ts(day)?;
            self.push_day_close_timer(day, close_timer);
            self.scheduled_day_close = Some(day);
        }
        Ok(())
    }

    /// 当前交易日是否已开日但尚未结算（会话收尾据此补做到期结算与期末快照）。
    pub(crate) fn current_day_unsettled(&self) -> bool {
        self.current_trading_day.is_some()
            && self.last_settled_trading_day != self.current_trading_day
    }

    /// 堆中是否已有交易日 `day` 的收盘定时器（按定时器键 `__akq_day_close__|day`）。
    pub(crate) fn has_day_close_timer(&self, day: NaiveDate) -> bool {
        let key = format!("{}{day}", crate::model::timer::DAY_CLOSE_TIMER_PREFIX);
        self.timers.iter().any(|t| t.payload == key)
    }

    /// 登记交易日 `day` 的收盘定时器（触发时刻 `timestamp`）。`day` 已结算或堆中已有
    /// 同键定时器时不重复登记；返回是否新登记。
    pub(crate) fn push_day_close_timer(&mut self, day: NaiveDate, timestamp: i64) -> bool {
        if self.last_settled_trading_day.is_some_and(|s| s >= day) || self.has_day_close_timer(day)
        {
            return false;
        }
        self.timers.push(Timer {
            timestamp,
            payload: format!("{}{day}", crate::model::timer::DAY_CLOSE_TIMER_PREFIX),
            owner: None,
        });
        true
    }

    /// 实盘按交易日历登记 `day` 的收盘定时器（会话收盘 + 宽限），使当日没有任何行情
    /// 也会结算并触发 on_after_trading；触发时刻不晚于 `not_before`（已过）时不登记。
    /// 与开日路径按定时器键去重。
    pub(super) fn schedule_live_day_close(
        &mut self,
        day: NaiveDate,
        not_before: i64,
    ) -> crate::error::Result<()> {
        let ts = self.close_timer_ts(day)?;
        if ts > not_before {
            self.push_day_close_timer(day, ts);
        }
        Ok(())
    }

    /// 为交易日 `day` 排程盘前（pre_open）与开始交易（before_trading）生命周期定时器，
    /// 时刻不晚于 `not_before` 的跳过；已为 `day` 或更晚的交易日排程过时不重复。
    ///
    /// - `pre_open(D) = max(D 最早时段起点 - 1, 上一交易日收盘定时器 + 1)`
    /// - `before_trading(D) = max(D 最早连续竞价起点 + 1, pre_open(D) + 1)`；D 没有
    ///   连续竞价段时不排。
    ///
    /// 日历首日的夜盘未展开（缺前一交易日）时最早时段只看锚定当日的时段。
    pub(crate) fn schedule_lifecycle(&mut self, day: NaiveDate, not_before: i64) -> crate::error::Result<()> {
        use crate::model::timer::{
            LIFECYCLE_BEFORE_TRADING, LIFECYCLE_PRE_OPEN, lifecycle_payload,
        };
        if self.lifecycle_scheduled_for.is_some_and(|d| d >= day) {
            return Ok(());
        }
        self.ensure_session_resolver()?;
        let resolver = self.session_resolver.clone().expect("已构造");
        let err = |e: crate::calendar::trading_calendar::CalendarError| {
            crate::error::AkQuantError::ConfigError(e.to_string())
        };
        let first = resolver.session_day_first_start(day).map_err(err)?;
        let prev_close = match resolver.session_calendar_before(day) {
            Ok(prev) => self.close_timer_ts(prev)?,
            Err(_) => i64::MIN,
        };
        let pre_open = first.saturating_sub(1).max(prev_close.saturating_add(1));
        let mut planned = vec![(pre_open, LIFECYCLE_PRE_OPEN)];
        if let Some(cont) = resolver
            .session_day_first_continuous_start(day)
            .map_err(err)?
        {
            planned.push((
                cont.saturating_add(1).max(pre_open.saturating_add(1)),
                LIFECYCLE_BEFORE_TRADING,
            ));
        }
        for (ts, kind) in planned {
            if ts > not_before {
                self.timers.push(Timer {
                    timestamp: ts,
                    payload: lifecycle_payload(kind, day),
                    owner: None,
                });
            }
        }
        self.lifecycle_scheduled_for = Some(day);
        Ok(())
    }

    /// 回测：为时刻 `ts` 所属的交易日排程生命周期定时器。`ts` 不在交易日历内时
    /// 不排（行情事件本身会在数据阶段报出日历错误）。
    pub(crate) fn schedule_lifecycle_for_event(
        &mut self,
        ts: i64,
        not_before: i64,
    ) -> crate::error::Result<()> {
        self.ensure_session_resolver()?;
        let day = self
            .session_resolver
            .as_ref()
            .expect("已构造")
            .session_trading_day(ts);
        match day {
            Ok(day) => self.schedule_lifecycle(day, not_before),
            Err(_) => Ok(()),
        }
    }

    /// 实盘：会话开始时按墙钟 `now` 排程——当日时刻已过的跳过；当日开始交易
    /// （before_trading）已过时改排下一交易日。`now` 不在交易日历内时不排并告警。
    /// 排到的每个交易日同时登记收盘定时器（已过的跳过），当日无行情也结算。
    pub(crate) fn schedule_live_lifecycle(&mut self, now: i64) -> crate::error::Result<()> {
        self.schedule_live_lifecycle_inner(now, false)
    }

    /// replay：按锚点 `anchor`（首个回放事件 - 1ns）所属交易日排程。与
    /// [`Engine::schedule_live_lifecycle`] 的区别只在锚点当日早于锚点的 pre_open /
    /// before_trading 照常登记（在首个事件之前触发，同回测），不按“已过”跳过。
    pub(crate) fn schedule_live_lifecycle_anchored(&mut self, anchor: i64) -> crate::error::Result<()> {
        self.schedule_live_lifecycle_inner(anchor, true)
    }

    pub(super) fn schedule_live_lifecycle_inner(
        &mut self,
        now: i64,
        anchored: bool,
    ) -> crate::error::Result<()> {
        self.ensure_session_resolver()?;
        let resolver = self.session_resolver.clone().expect("已构造");
        let day = match resolver.session_trading_day(now) {
            Ok(day) => day,
            Err(e) if anchored => {
                log::warn!(target: "akquant.engine.core",
                    "回放首个事件不在交易日历内（{e}），本次回放不会触发 on_pre_open / on_before_trading；请检查 trading_calendar= 是否覆盖回放数据的日期"
                );
                return Ok(());
            }
            Err(e) => {
                log::warn!(target: "akquant.engine.core",
                    "实盘当前时刻不在交易日历内（{e}），本次会话不会触发 on_pre_open / on_before_trading；请检查 trading_calendar= 是否覆盖当前日期"
                );
                return Ok(());
            }
        };
        self.schedule_lifecycle(day, if anchored { i64::MIN } else { now })?;
        self.schedule_live_day_close(day, now)?;
        let has_before_trading = self.timers.iter().any(|t| {
            matches!(
                t.lifecycle(),
                Some((crate::model::timer::LIFECYCLE_BEFORE_TRADING, d)) if d == day
            )
        });
        if !has_before_trading {
            self.schedule_next_session_lifecycle(day, now)?;
        }
        Ok(())
    }

    /// 实盘按日历串联：before_trading(D) 触发时排下一交易日；D 没有连续竞价段
    /// （不排 before_trading）时改在 pre_open(D) 触发时排。
    pub(crate) fn chain_live_lifecycle(&mut self, timer: &Timer) -> crate::error::Result<()> {
        use crate::model::timer::{LIFECYCLE_BEFORE_TRADING, LIFECYCLE_PRE_OPEN};
        let Some((kind, day)) = timer.lifecycle() else {
            return Ok(());
        };
        let chain = match kind {
            LIFECYCLE_BEFORE_TRADING => true,
            LIFECYCLE_PRE_OPEN => {
                self.ensure_session_resolver()?;
                self.session_resolver
                    .as_ref()
                    .is_some_and(|r| matches!(r.session_day_first_continuous_start(day), Ok(None)))
            }
            _ => false,
        };
        if chain {
            self.schedule_next_session_lifecycle(day, timer.timestamp)?;
        }
        Ok(())
    }

    /// 实盘：为 `day` 的下一个会话交易日排程生命周期并登记其收盘定时器；交易日历
    /// 已到尽头时告警一次。
    pub(super) fn schedule_next_session_lifecycle(
        &mut self,
        day: NaiveDate,
        not_before: i64,
    ) -> crate::error::Result<()> {
        self.ensure_session_resolver()?;
        let next = self
            .session_resolver
            .as_ref()
            .expect("已构造")
            .next_session_day(day);
        match next {
            Ok(next) => {
                self.schedule_lifecycle(next, not_before)?;
                self.schedule_live_day_close(next, not_before)
            }
            Err(e) => {
                if !self.lifecycle_chain_warned {
                    self.lifecycle_chain_warned = true;
                    log::warn!(target: "akquant.engine.core",
                        "实盘交易日历在 {day} 之后没有交易日（{e}），之后不会再触发 on_pre_open / on_before_trading；请检查 trading_calendar= 是否覆盖会话期间"
                    );
                }
                Ok(())
            }
        }
    }
}
