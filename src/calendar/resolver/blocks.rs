use super::*;

impl SessionResolver {
    pub(super) fn blocks_of(
        &self,
        schedule: &Arc<SessionSchedule>,
        day: NaiveDate,
    ) -> Result<Arc<Vec<TradingBlock>>, CalendarError> {
        let key = (Arc::as_ptr(schedule) as usize, day);
        if let Some(b) = self.blocks.lock().expect("缓存锁").get(&key) {
            return Ok(b.clone());
        }
        let w = self.day_window(schedule, day)?;
        let mut blocks: Vec<TradingBlock> = Vec::new();
        // 当前块是否还能被下一段延长（上一段是非 Break/Closed 段）
        let mut open = false;
        for &(s, e, sess) in &w.segments {
            if matches!(sess, TradingSession::Break | TradingSession::Closed) {
                open = false;
                continue;
            }
            match blocks.last_mut() {
                Some(cur) if open && s == cur.end => cur.end = e,
                _ => blocks.push(TradingBlock {
                    trading_day: day,
                    index: blocks.len(),
                    start: s,
                    end: e,
                    anchor: None,
                }),
            }
            if schedule.anchor_bars_at_session_start
                && sess == TradingSession::Continuous
                && let Some(cur) = blocks.last_mut()
                && cur.anchor.is_none()
            {
                cur.anchor = Some(s);
            }
            open = true;
        }
        let blocks = Arc::new(blocks);
        self.blocks
            .lock()
            .expect("缓存锁")
            .insert(key, blocks.clone());
        Ok(blocks)
    }

    /// 品种在交易日 `day` 的交易块，按时间顺序。
    pub fn trading_blocks(
        &self,
        symbol: &str,
        asset_type: Option<AssetType>,
        day: NaiveDate,
    ) -> Result<Vec<TradingBlock>, CalendarError> {
        let schedule = self.schedule_for(symbol, asset_type);
        Ok(self.blocks_of(&schedule, day)?.as_ref().clone())
    }

    /// `point` 所在的交易块（半开区间 `[start, end)`）；落在块外（午休、闭市）返回
    /// `None`。终点戳事件（bar、收盘 tick）应传区间内一点（`ts - 1`）。
    pub fn block_at(
        &self,
        symbol: &str,
        asset_type: Option<AssetType>,
        point: i64,
    ) -> Result<Option<TradingBlock>, CalendarError> {
        let schedule = self.schedule_for(symbol, asset_type);
        let (day, _) = self.trading_day_of(&schedule, point)?;
        let blocks = self.blocks_of(&schedule, day)?;
        Ok(blocks
            .iter()
            .find(|b| b.start <= point && point < b.end)
            .copied())
    }

    /// 时刻 `ts` 的 tick 所属 K 线（周期 `period_ns`）的 `(终点, 起点)`。
    ///
    /// 按时段起点起算的时段表（股票、基金、期权）在交易块内用
    /// [`TradingBlock::tick_bucket`]；其余情况（块外、其他时段表、解析出错）用
    /// [`epoch_bucket`]。`BarAggregator` 的分桶与此一致。
    pub fn tick_bar_bounds(
        &self,
        symbol: &str,
        asset_type: Option<AssetType>,
        ts: i64,
        period_ns: i64,
    ) -> (i64, i64) {
        self.block_at(symbol, asset_type, ts - 1)
            .ok()
            .flatten()
            .and_then(|block| block.tick_bucket(ts, period_ns))
            .unwrap_or_else(|| epoch_bucket(ts, period_ns))
    }

    /// 品种所用交易日历上 `day` 的前一个交易日（日历首日之前没有时返回错误）。
    pub fn previous_trading_day(
        &self,
        symbol: &str,
        asset_type: Option<AssetType>,
        day: NaiveDate,
    ) -> Result<NaiveDate, CalendarError> {
        let schedule = self.schedule_for(symbol, asset_type);
        self.calendar_for(&schedule).before(day)
    }

    /// `day` 是否为品种所用交易日历上的交易日。
    pub fn is_trading_day_for(
        &self,
        symbol: &str,
        asset_type: Option<AssetType>,
        day: NaiveDate,
    ) -> bool {
        let schedule = self.schedule_for(symbol, asset_type);
        self.calendar_for(&schedule).is_trading_day(day)
    }

    /// 品种所用交易日历上 `day` 的下一个交易日（超出日历范围时返回错误）。
    pub fn next_trading_day(
        &self,
        symbol: &str,
        asset_type: Option<AssetType>,
        day: NaiveDate,
    ) -> Result<NaiveDate, CalendarError> {
        let schedule = self.schedule_for(symbol, asset_type);
        self.calendar_for(&schedule).after(day)
    }
}
