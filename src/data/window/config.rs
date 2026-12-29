use super::*;

impl WindowAggregator {
    pub fn with_clock(tz_name: Option<&str>, offset_secs: i32) -> Self {
        Self {
            clock: LocalClock::new(tz_name, offset_secs),
            ..Self::default()
        }
    }

    /// 用给定本地时钟新建(与会话解析器共用同一时区)。
    pub(crate) fn with_local_clock(clock: LocalClock) -> Self {
        Self {
            clock,
            ..Self::default()
        }
    }

    pub fn set_clock(&mut self, tz_name: Option<&str>, offset_secs: i32) {
        self.clock = LocalClock::new(tz_name, offset_secs);
        self.block_cache.clear();
        self.day_cache.clear();
        self.period_cache.clear();
    }

    /// 设置会话解析器与各品种资产类型(决定时段表)。`None` 退回本地时钟切分。
    pub fn set_resolver(
        &mut self,
        resolver: Option<Arc<SessionResolver>>,
        asset_types: HashMap<String, AssetType>,
    ) {
        self.resolver = resolver.map(ResolverHandle);
        self.asset_types = asset_types;
        self.block_cache.clear();
        self.day_cache.clear();
        self.period_cache.clear();
    }

    /// 运行中补登记(或改写)单个品种的资产类型, 只作废该品种的区间缓存。
    pub fn set_asset_type(&mut self, symbol: &str, asset_type: AssetType) {
        if self.asset_types.get(symbol) == Some(&asset_type) {
            return;
        }
        self.asset_types.insert(symbol.to_string(), asset_type);
        self.block_cache.remove(symbol);
        self.day_cache.remove(symbol);
        self.period_cache.remove(symbol);
    }

    /// 品种是否已登记资产类型。
    pub fn has_asset_type(&self, symbol: &str) -> bool {
        self.asset_types.contains_key(symbol)
    }

    /// 已登记的品种资产类型。
    pub fn asset_types(&self) -> &HashMap<String, AssetType> {
        &self.asset_types
    }

    /// 打开"基础周期未知且 bar 不带 interval_start、窗口只能延迟闭合"告警(一次)。
    pub fn set_warn_deferred_close(&mut self, enabled: bool) {
        self.warn_deferred_close = enabled;
    }

    /// 打开"bar 落在时段表之外"告警(每个品种一次)。
    pub fn set_warn_out_of_block(&mut self, enabled: bool) {
        self.warn_out_of_block = enabled;
    }

    /// bar 落在品种时段表全部交易块之外(且有订阅按时段表切分)时告警一次。
    pub(super) fn check_out_of_block(&mut self, symbol: &str, point: i64, ts: i64) {
        // 引擎指定归属交易日的 bar(实盘收盘宽限期内)本就在收盘后, 不告警。
        if !self.warn_out_of_block
            || self.forced_day.is_some()
            || self.out_of_block_warned.contains(symbol)
        {
            return;
        }
        let uses_schedule = self
            .subscriptions
            .iter()
            .any(|s| s.matches(symbol) && s.sessions.is_empty());
        if uses_schedule && matches!(self.block_for(symbol, point), Some(None)) {
            self.out_of_block_warned.insert(symbol.to_string());
            // 全局最多逐条告警 OUT_OF_BLOCK_WARN_LIMIT 个品种, 其余只记入集合,
            // 由 flush 汇总一条(多品种不刷屏)。
            if self.out_of_block_warned.len() <= OUT_OF_BLOCK_WARN_LIMIT {
                log::warn!(target: "akquant.data.window",
                    "标的 {symbol} 的 bar 落在时段表之外，窗口按时钟切分（首次：{}）；期货/期权请传 asset_type= 或 sessions=（如 {{\"rb\": \"CN_FUTURES_NIGHT_23\"}}），手写时段可用 session_windows=",
                    self.clock.to_local(ts).format("%Y-%m-%d %H:%M:%S")
                );
            }
        }
    }

    /// 替换订阅表。**不清空**仍被订阅的在形成窗口(checkpoint 恢复后再配置时要保留),
    /// 只丢掉不再订阅的周期。
    ///
    /// 同一 `freq_label` 下, 两条订阅的 symbol 范围若有重叠(`None` 与任何范围
    /// 重叠; 两个 `Some` 仅在相等时重叠), 会共享同一个 `(symbol, freq_label)`
    /// state key: `update()` 会对匹配到的每条订阅各跑一次 merge/session 判断,
    /// 重叠但配置不同(sessions 或 symbol 范围不完全一致)时会重复 merge 或用
    /// 不同的 `session_key` 互相打架, 产生错误数据 —— 因此完全相同(scope +
    /// sessions 都一致)的订阅静默去重, 其余重叠一律拒绝。
    pub fn configure(
        &mut self,
        subs: Vec<WindowSubscription>,
        base_interval_min: Option<u32>,
    ) -> Result<(), String> {
        let deduped = Self::dedup_and_validate(subs)?;
        self.subscriptions = deduped;
        self.base_interval_min = base_interval_min;
        let keep: Vec<String> = self
            .subscriptions
            .iter()
            .map(|s| s.freq_label.clone())
            .collect();
        self.states.retain(|(_, f), _| keep.contains(f));
        Ok(())
    }

    /// 见 [`Self::configure`] 的重叠规则说明。
    pub(super) fn dedup_and_validate(
        subs: Vec<WindowSubscription>,
    ) -> Result<Vec<WindowSubscription>, String> {
        let mut kept: Vec<WindowSubscription> = Vec::with_capacity(subs.len());
        for sub in subs {
            let mut is_duplicate = false;
            for existing in &kept {
                if existing.freq_label != sub.freq_label {
                    continue;
                }
                if existing.symbol == sub.symbol && existing.sessions == sub.sessions {
                    is_duplicate = true;
                    break;
                }
                if Self::scopes_overlap(&existing.symbol, &sub.symbol) {
                    return Err(format!(
                        "订阅冲突: freq={:?} 的 symbol 范围重叠(已有 symbol={:?}, 新增 \
                         symbol={:?})但配置不一致(session_windows 或 symbol 范围不完全相同); \
                         请让重叠的订阅保持完全一致(session_windows 须逐项相同且顺序相同), 或改成互斥的 symbol 范围",
                        sub.freq_label, existing.symbol, sub.symbol
                    ));
                }
            }
            if !is_duplicate {
                kept.push(sub);
            }
        }
        Ok(kept)
    }

    /// `None` 覆盖全部标的, 与任何范围都重叠; 两个 `Some` 仅在标的相等时重叠。
    pub(super) fn scopes_overlap(a: &Option<String>, b: &Option<String>) -> bool {
        match (a, b) {
            (None, _) | (_, None) => true,
            (Some(x), Some(y)) => x == y,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.subscriptions.is_empty()
    }

    pub fn subscribed_freqs(&self) -> Vec<String> {
        let mut v: Vec<String> = self
            .subscriptions
            .iter()
            .map(|s| s.freq_label.clone())
            .collect();
        v.sort();
        v.dedup();
        v
    }
}
