use crate::account::{
    calculate_account_metrics, estimate_futures_realized_pnl, is_futures_margin_account,
};
use crate::event::Event;
use crate::execution::matcher::{ExecutionMatcher, MatchContext, PriceLimitMode, PriceLimitSpec};
use crate::execution::slippage::{SlippageModel, ZeroSlippage};
use crate::execution::{ExecutionClient, crypto, forex, futures, option, stock};
use crate::log_context::{AkqLogContext, execution_order_context, render_log_message};
use crate::model::{
    AssetType, BarExtra, ExecutionPolicyCore, Order, OrderStatus, PriceBasis, TemporalPolicy,
    TradingSession,
};
use rust_decimal::Decimal;
use rust_decimal::prelude::*;
use std::collections::{HashMap, HashSet};

/// 竞价期内记录的一笔行情。
#[derive(Debug, Clone, Copy)]
struct AuctionQuote {
    price: Decimal,
    /// 最近一笔非零成交量(零量快照只更新价格, 不覆盖已记录的量)。
    volume: Decimal,
    /// 设定该价格的事件时间戳: 开盘统一撮合只纳入在它之前下的单。
    ts: i64,
    /// 价格来自 tick: tick 撮合不看成交量, 合成事件的量不约束成交。
    from_tick: bool,
}

impl AuctionQuote {
    fn updated(
        prev: Option<Self>,
        price: Decimal,
        volume: Decimal,
        ts: i64,
        from_tick: bool,
    ) -> Self {
        let volume = if volume > Decimal::ZERO {
            volume
        } else {
            prev.map_or(Decimal::ZERO, |q| q.volume)
        };
        Self {
            price,
            volume,
            ts,
            from_tick,
        }
    }

    /// 合成事件不做成交量检查: 竞价价来自 tick(tick 撮合本就不看成交量), 或
    /// 竞价期行情成交量全为 0(否则合成事件按停牌处理, 统一撮合静默失效)。
    fn ignores_volume(&self) -> bool {
        self.from_tick || self.volume <= Decimal::ZERO
    }
}

/// 单个品种当日的集合竞价状态。交易日变化时重置。
#[derive(Debug, Clone, Default)]
struct AuctionState {
    trading_day: Option<chrono::NaiveDate>,
    /// 开盘竞价期内设定的竞价价(竞价价来源 ①)。
    opening: Option<AuctionQuote>,
    opening_done: bool,
    /// 收盘竞价期内最后一笔行情。
    closing: Option<AuctionQuote>,
    closing_done: bool,
}

/// 一次集合竞价统一撮合: 价格全为竞价价的合成事件, 只纳入 `symbol` 在 `cutoff`
/// 之前下的在途订单, 撮合时该品种视为连续竞价。
struct Uncross {
    event: Event,
    symbol: String,
    cutoff: i64,
    /// 撮合时跳过成交量检查(见 [`AuctionQuote::ignores_volume`])。
    ignore_volume: bool,
}

/// 涨跌停撮合拦截配置(来自 Python 侧 `ChinaStockConfig`)。
#[derive(Debug, Clone)]
struct StockPriceLimitConfig {
    enabled: bool,
    mode: PriceLimitMode,
    /// `Bar.extra` 里的涨停价字段名。
    limit_up_key: String,
    /// `Bar.extra` 里的跌停价字段名。
    limit_down_key: String,
}

impl Default for StockPriceLimitConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: PriceLimitMode::Strict,
            limit_up_key: "limit_up".to_string(),
            limit_down_key: "limit_down".to_string(),
        }
    }
}

/// 模拟交易所执行器 (Simulated Execution Client)
/// 负责在内存中撮合订单 (回测模式)
pub struct SimulatedExecutionClient {
    slippage_model: Box<dyn SlippageModel>,
    volume_limit_pct: Decimal, // 成交量限制比例 (0.0 = 不限制)
    /// 各品种当前这根 bar 上已成交的数量: `品种 → (bar 时间戳, 已成交量)`。量限按
    /// 整根 bar 共用, 同一根 bar 可能分几次撮合(上一根下的单先撮合, 本根回调里下的
    /// 单后撮合), 所以记在这里而不是单次撮合的局部变量里; 时间戳变了即作废。
    bar_volume_used: HashMap<String, (i64, Decimal)>,
    // Map order_id -> Order (O(1) access)
    orders: HashMap<String, Order>,
    // List of order_ids to maintain submission order (for matching fairness)
    order_queue: Vec<String>,
    /// 品种 -> 该品种在途订单 id(按提交顺序), 供 `match_with_events` 按事件品种取
    /// 候选订单, 免去每个行情事件遍历全部在途订单。与 `order_queue` 同步维护:
    /// `on_order` 追加, `cleanup_finished_orders` 移除; 订单的 symbol 不会变。
    symbol_orders: HashMap<String, Vec<String>>,
    /// 是否注册过自定义撮合器。`PyExecutionMatcher` 不校验事件与订单的品种
    /// (由用户 Python 代码决定), 注册过时 `match_with_events` 退回遍历整个队列。
    has_custom_matcher: bool,
    // Matchers
    matchers: HashMap<AssetType, Box<dyn ExecutionMatcher>>,
    stock_price_limit: StockPriceLimitConfig,
    /// 股票/基金 bar 撮合时把含滑点的成交价钳在当根 `[最低价, 最高价]` 内。
    stock_clamp_slippage_to_bar: bool,
    slice_tracking_timestamp: Option<i64>,
    attempted_same_cycle_order_ids: HashSet<String>,
    deferred_same_cycle_order_ids: HashSet<String>,
    /// 本次运行里被延后的同周期订单笔数。多标的策略一次回测可达数千笔, 逐条告警会
    /// 淹没日志: 只有第一笔按 WARNING 输出(带完整订单上下文), 其余降为 DEBUG,
    /// 运行结束时汇总一条(见 `flush_run_summary`)。
    deferred_same_cycle_total: u64,
    /// 在 tick/定时器回调里下的订单(见 [`ExecutionClient::mark_created_off_bar`])。
    /// 同一时刻、同品种的带区间 bar 在它们之后处理, 其 OHLC 来自
    /// `(interval_start, timestamp]`, 早于下单时刻, 故不由这根 bar 撮合。
    created_off_bar_ids: HashSet<String>,
    /// 品种 -> 最近一根已处理的带区间 bar 的时间戳。下单时该品种同刻 bar 已撮合过
    /// (如同刻顺序 tick(A) -> bar(A) -> tick(B) 中在 tick(B) 上下 A 的单), 不再登记。
    last_interval_bar_ts: HashMap<String, i64>,
    /// 品种 -> 当日集合竞价状态。
    auctions: HashMap<String, AuctionState>,
    /// 回测用 K 线模拟 tick 是否打开。
    simulated_ticks: bool,
    /// 在模拟 tick 上创建的订单: 只由 tick 事件撮合(spec S8)。
    sim_tick_order_ids: HashSet<String>,
    /// 已提示过"竞价期成交量为 0"的品种。
    zero_volume_auction_warned: HashSet<String>,
}

impl SimulatedExecutionClient {
    fn order_log_context(order: &Order, event_time: i64) -> AkqLogContext {
        execution_order_context(order, event_time)
    }

    fn insufficient_margin_warning(
        order: &Order,
        current_time: i64,
        total_required: Decimal,
        current_free_margin: Decimal,
    ) -> String {
        render_log_message(
            format!(
                "Rejected order due to insufficient margin during execution. Required: {total_required}, Available: {current_free_margin}"
            ),
            Self::order_log_context(order, current_time),
        )
    }

    /// 成交时验资不过、本次不成交时的回报。
    ///
    /// 以撮合前的快照为底: 撮合器已在订单上原地累加了本次(被拒的)成交量与均价,
    /// 沿用它会把没发生的成交记进去; 而清零又会抹掉此前几根 bar 已入账的成交
    /// (成交记录与持仓都在, 订单却显示成交 0)。此前有成交的订单只撤剩余部分,
    /// 状态记为撤销(与即成剩撤一致, 成交量留在 filled_quantity 上), 原因写在
    /// reject_reason; 一股未成交的才是拒单。
    fn execution_time_rejection(order_snapshot: &Order, reason: String, now: i64) -> Order {
        let mut order = order_snapshot.clone();
        order.status = if order.filled_quantity > Decimal::ZERO {
            OrderStatus::Cancelled
        } else {
            OrderStatus::Rejected
        };
        order.updated_at = now;
        order.reject_reason = reason;
        order
    }

    /// bracket 出场子单触发时已无持仓可平: 撤销剩余部分, 不成交(之前的成交量保留)。
    fn bracket_exit_cancellation(order_snapshot: &Order, now: i64) -> Order {
        let mut order = order_snapshot.clone();
        order.status = OrderStatus::Cancelled;
        order.updated_at = now;
        order.reject_reason = crate::model::BRACKET_EXIT_POSITION_CLOSED.to_string();
        order
    }

    fn ignored_unknown_cancel_warning(order_id: &str) -> String {
        render_log_message(
            "Ignored cancel request for unknown order",
            AkqLogContext::new()
                .phase("execution")
                .order_id(order_id.to_string()),
        )
    }

    fn ignored_non_cancellable_cancel_warning(order: &Order) -> String {
        let event_time = if order.updated_at != 0 {
            order.updated_at
        } else {
            order.created_at
        };
        render_log_message(
            format!(
                "Ignored cancel request because order is not cancellable in status {:?}",
                order.status
            ),
            Self::order_log_context(order, event_time),
        )
    }

    fn deferred_same_cycle_order_warning(order: &Order, event_time: i64) -> String {
        render_log_message(
            "Deferred same-cycle order until cross-symbol reduce-first orders finish in current slice",
            Self::order_log_context(order, event_time),
        )
    }

    fn deferred_same_cycle_summary(total: u64) -> String {
        format!(
            "Deferred {total} same-cycle orders in this run until cross-symbol reduce-first orders finished in their slice (only the first was logged at WARNING; the rest are at DEBUG)"
        )
    }

    /// 由 bar 的自定义字段构造本根 bar 的涨跌停价。
    ///
    /// 未启用、或该 bar 没带涨跌停列时返回 `None`(放行)。
    fn price_limit_spec(
        config: &StockPriceLimitConfig,
        bar: &crate::model::Bar,
    ) -> Option<PriceLimitSpec> {
        if !config.enabled {
            return None;
        }
        let limit_up = Self::extra_price(bar, &config.limit_up_key);
        let limit_down = Self::extra_price(bar, &config.limit_down_key);
        if limit_up.is_none() && limit_down.is_none() {
            return None;
        }
        Some(PriceLimitSpec {
            mode: config.mode,
            limit_up,
            limit_down,
        })
    }

    /// 读取 `Bar.extra` 里的价格字段: 缺失、非有限数或非正数都按缺失处理。
    fn extra_price(bar: &crate::model::Bar, key: &str) -> Option<Decimal> {
        bar.extra.get(key).and_then(|value| {
            if value.is_finite() && *value > 0.0 {
                Decimal::from_f64(*value)
            } else {
                None
            }
        })
    }

    pub fn new() -> Self {
        let mut matchers: HashMap<AssetType, Box<dyn ExecutionMatcher>> = HashMap::new();
        matchers.insert(AssetType::Stock, Box::new(stock::StockMatcher::default()));
        matchers.insert(AssetType::Fund, Box::new(stock::StockMatcher::default())); // Fund uses StockMatcher
        matchers.insert(
            AssetType::Futures,
            Box::new(futures::FuturesMatcher::default()),
        );
        matchers.insert(AssetType::Option, Box::new(option::OptionMatcher));
        matchers.insert(AssetType::Crypto, Box::new(crypto::CryptoMatcher));
        matchers.insert(AssetType::Forex, Box::new(forex::ForexMatcher));

        SimulatedExecutionClient {
            slippage_model: Box::new(ZeroSlippage),
            volume_limit_pct: Decimal::ZERO,
            bar_volume_used: HashMap::new(),
            orders: HashMap::new(),
            order_queue: Vec::new(),
            symbol_orders: HashMap::new(),
            has_custom_matcher: false,
            matchers,
            stock_price_limit: StockPriceLimitConfig::default(),
            stock_clamp_slippage_to_bar: false,
            slice_tracking_timestamp: None,
            attempted_same_cycle_order_ids: HashSet::new(),
            created_off_bar_ids: HashSet::new(),
            last_interval_bar_ts: HashMap::new(),
            deferred_same_cycle_order_ids: HashSet::new(),
            deferred_same_cycle_total: 0,
            auctions: HashMap::new(),
            zero_volume_auction_warned: HashSet::new(),
            simulated_ticks: false,
            sim_tick_order_ids: HashSet::new(),
        }
    }

    /// 价格全为竞价价的合成 bar: 复用 match_order 的手续费、滑点、保证金、成交量限制。
    fn auction_event(symbol: &str, ts: i64, quote: &AuctionQuote) -> Event {
        Event::Bar(crate::model::Bar {
            timestamp: ts,
            open: quote.price,
            high: quote.price,
            low: quote.price,
            close: quote.price,
            volume: quote.volume,
            symbol: symbol.to_string(),
            extra: BarExtra::default(),
            freq: None,
            interval_start: None,
        })
    }

    /// 在 `ts` 按 `quote` 对 `symbol` 在 `cutoff` 之前下的订单统一撮合; 没有这样的
    /// 在途订单时返回 None(不必构造合成事件、不跑撮合)。
    fn build_uncross(
        &mut self,
        symbol: &str,
        ts: i64,
        cutoff: i64,
        quote: &AuctionQuote,
    ) -> Option<Uncross> {
        let has_candidates = self.orders.values().any(|order| {
            Self::is_order_active(order) && order.symbol == symbol && order.created_at < cutoff
        });
        if !has_candidates {
            return None;
        }
        if !quote.from_tick
            && quote.volume <= Decimal::ZERO
            && self.zero_volume_auction_warned.insert(symbol.to_string())
        {
            log::warn!(
                "标的 {symbol} 竞价期行情成交量为 0，按竞价价统一撮合且不受成交量限制（同一标的不再提示）"
            );
        }
        Some(Uncross {
            event: Self::auction_event(symbol, ts, quote),
            symbol: symbol.to_string(),
            cutoff,
            ignore_volume: quote.ignores_volume(),
        })
    }

    /// 记录本事件的竞价行情, 返回本事件要做的统一撮合。
    fn auction_action(
        &mut self,
        symbol: &str,
        ts: i64,
        price: Decimal,
        volume: Decimal,
        from_tick: bool,
        ctx: &crate::context::EngineContext,
    ) -> Option<Uncross> {
        let session = ctx.sessions.session_for(symbol, ts);
        if !matches!(
            session,
            TradingSession::OpeningAuction
                | TradingSession::AuctionHold
                | TradingSession::ClosingAuction
                | TradingSession::Continuous
        ) {
            return None;
        }
        // 收盘竞价是否在本事件结束(15:00 bar / 15:00 tick): 终点戳事件取 ts - 1
        // 所在段, 本事件到达段终点即结束。
        let closing_ends_here = session == TradingSession::ClosingAuction
            && ctx
                .sessions
                .resolver
                .and_then(|r| {
                    let asset_type = ctx
                        .sessions
                        .instruments
                        .and_then(|m| m.get(symbol))
                        .map(|i| i.asset_type());
                    r.segment_span_at(symbol, asset_type, ts.saturating_sub(1))
                        .ok()
                })
                .is_some_and(|(_, end, _)| ts >= end);
        // 每个事件都会走到这里: 命中时不为键分配 String, 只在首次出现时插入。
        if !self.auctions.contains_key(symbol) {
            self.auctions
                .insert(symbol.to_string(), AuctionState::default());
        }
        let state = self.auctions.get_mut(symbol).expect("上面已插入");
        if state.trading_day != ctx.trading_day {
            *state = AuctionState {
                trading_day: ctx.trading_day,
                ..Default::default()
            };
        }
        // (报价, 只纳入此前下的单的截止时刻)
        let pending: Option<(AuctionQuote, i64)> = match session {
            TradingSession::OpeningAuction => {
                state.opening = Some(AuctionQuote::updated(
                    state.opening,
                    price,
                    volume,
                    ts,
                    from_tick,
                ));
                None
            }
            TradingSession::AuctionHold => {
                // 09:25～09:30 不形成新价: 只在尚无竞价价时设定(Ruling S3-T3-3)
                if state.opening.is_none() {
                    state.opening = Some(AuctionQuote::updated(None, price, volume, ts, from_tick));
                }
                None
            }
            TradingSession::ClosingAuction => {
                let quote = AuctionQuote::updated(state.closing, price, volume, ts, from_tick);
                state.closing = Some(quote);
                if closing_ends_here && !state.closing_done {
                    state.closing_done = true;
                    // 结束收盘竞价的事件上新下的单不参加(Ruling S3-5)
                    Some((quote, ts))
                } else {
                    None
                }
            }
            _ => {
                // 连续竞价: 首个连续竞价事件结束开盘竞价。只在观察到竞价期行情时统一
                // 撮合(Ruling S3-1); 没有竞价期行情时, 本事件上的常规撮合即来源 ②。
                // 竞价价已知后下的单进入连续竞价(Ruling S3-T3-3)。
                if state.opening_done {
                    None
                } else {
                    state.opening_done = true;
                    state.opening.map(|q| (q, q.ts))
                }
            }
        };
        pending.and_then(|(quote, cutoff)| self.build_uncross(symbol, ts, cutoff, &quote))
    }

    fn prepare_slice_tracking(&mut self, timestamp: i64) {
        if self.slice_tracking_timestamp == Some(timestamp) {
            return;
        }
        self.slice_tracking_timestamp = Some(timestamp);
        self.attempted_same_cycle_order_ids.clear();
        self.deferred_same_cycle_order_ids.clear();
    }

    fn clear_slice_tracking(&mut self) {
        self.attempted_same_cycle_order_ids.clear();
        self.deferred_same_cycle_order_ids.clear();
        self.slice_tracking_timestamp = None;
    }

    fn event_symbol(event: &Event) -> Option<&str> {
        match event {
            Event::Bar(bar) => Some(bar.symbol.as_str()),
            Event::Tick(tick) => Some(tick.symbol.as_str()),
            _ => None,
        }
    }

    /// 同刻带区间 bar 不得撮合该单: bar 的 `interval_start < timestamp`、与订单
    /// 同品种、`timestamp == created_at`, 且订单是在 tick/定时器回调里下的(在这根
    /// bar 之前处理)。`on_bar` 里下的单不受影响; 留给后续事件(含本时间片的 tick)。
    fn skips_same_time_interval_bar(&self, order: &Order, event: &Event) -> bool {
        matches!(
            event,
            Event::Bar(bar)
                if bar.symbol == order.symbol
                    && bar.timestamp == order.created_at
                    && bar.interval_start.is_some_and(|s| s < bar.timestamp)
        ) && self.created_off_bar_ids.contains(&order.id)
    }

    /// 两条互不相交的撮合通道(simulate_ticks): 模拟 tick 上创建的订单只由 tick
    /// 事件撮合, 其余订单只由非 tick 事件(K 线、定时器、集合竞价统一撮合的合成
    /// 事件)撮合。返回 true 表示该事件不得撮合该订单。开关关闭时恒为 false。
    fn in_other_lane(&self, order: &Order, event: &Event) -> bool {
        self.simulated_ticks
            && (matches!(event, Event::Tick(_)) != self.sim_tick_order_ids.contains(&order.id))
    }

    fn event_timestamp(event: &Event) -> Option<i64> {
        match event {
            Event::Bar(bar) => Some(bar.timestamp),
            Event::Tick(tick) => Some(tick.timestamp),
            _ => None,
        }
    }

    fn is_order_active(order: &Order) -> bool {
        !matches!(
            order.status,
            OrderStatus::Cancelled
                | OrderStatus::Filled
                | OrderStatus::Rejected
                | OrderStatus::Expired
        )
    }

    fn effective_policy(order: &Order, ctx: &crate::context::EngineContext) -> ExecutionPolicyCore {
        order
            .fill_policy_override
            .unwrap_or(ctx.execution_policy_core)
    }

    fn is_same_cycle_close_policy(policy: ExecutionPolicyCore) -> bool {
        policy.price_basis == PriceBasis::Close
            && policy.bar_offset == 0
            && matches!(policy.temporal, TemporalPolicy::SameCycle)
    }

    fn is_same_cycle_close_order(
        &self,
        order: &Order,
        ctx: &crate::context::EngineContext,
    ) -> bool {
        Self::is_same_cycle_close_policy(Self::effective_policy(order, ctx))
    }

    /// Whether the order is scheduled to attempt its fill during the current
    /// timestamp. Same-cycle-close orders fill at the close of their creation
    /// bar (created_at == now); next-open orders fill at the open of the first
    /// bar after submission (created_at < now while still active).
    fn fills_current_cycle(&self, order: &Order, ctx: &crate::context::EngineContext) -> bool {
        let policy = Self::effective_policy(order, ctx);
        if Self::is_same_cycle_close_policy(policy) {
            order.created_at == ctx.current_time
        } else {
            order.created_at < ctx.current_time
        }
    }

    /// A co-submitted (same created_at) cross-symbol reduce/close order that
    /// also fills this cycle — its proceeds should fund `order` before it fills.
    fn has_cosubmitted_cross_symbol_reduce_pending(
        &self,
        order: &Order,
        ctx: &crate::context::EngineContext,
    ) -> bool {
        self.orders.values().any(|candidate| {
            Self::is_order_active(candidate)
                && candidate.symbol != order.symbol
                && candidate.created_at == order.created_at
                && self.fills_current_cycle(candidate, ctx)
                && crate::model::is_reduce_first_order(candidate.side, candidate.position_effect)
        })
    }

    fn should_defer_order_on_current_event(
        &self,
        order: &Order,
        event: &Event,
        ctx: &crate::context::EngineContext,
    ) -> bool {
        if !self.fills_current_cycle(order, ctx) {
            return false;
        }
        if crate::model::is_reduce_first_order(order.side, order.position_effect) {
            return false;
        }
        Self::event_symbol(event)
            .map(|symbol| order.symbol == symbol)
            .unwrap_or(false)
            && self.has_cosubmitted_cross_symbol_reduce_pending(order, ctx)
    }

    fn should_finalize_order(&self, order: &Order, ctx: &crate::context::EngineContext) -> bool {
        // bracket 止损止盈子单在进场单按收盘价成交之后才生成, 这根 K 线的区间
        // 已经走完, 不能再拿它撮合子单(否则进场前出现过的最低价会当场触发止损)。
        // 子单从下一根 K 线开始撮合, 与下一根成交的模式一致。
        Self::is_order_active(order)
            && (self.deferred_same_cycle_order_ids.contains(&order.id)
                || (order.created_at == ctx.current_time
                    && !order.is_bracket_exit()
                    && self.is_same_cycle_close_order(order, ctx)
                    && !self.attempted_same_cycle_order_ids.contains(&order.id)))
    }

    fn sorted_queue(&self) -> Vec<String> {
        let mut queue: Vec<String> = self.order_queue.clone();
        queue.sort_by_key(|order_id| {
            self.orders
                .get(order_id)
                .map(|order| match order.side {
                    crate::model::OrderSide::Sell => 0_u8,
                    crate::model::OrderSide::Buy => 1_u8,
                })
                .unwrap_or(2_u8)
        });
        queue
    }

    /// 单个品种的在途订单队列, 排序口径与 [`Self::sorted_queue`] 相同。
    /// `match_with_events` 的 Bar/Tick 事件只可能撮合同品种订单, 按事件品种取
    /// 候选即可; 顺序(先卖后买, 同方向按提交顺序)与全量队列里的相对顺序一致。
    fn sorted_symbol_queue(&self, symbol: &str) -> Vec<String> {
        let mut queue: Vec<String> = match self.symbol_orders.get(symbol) {
            Some(ids) => ids.clone(),
            None => return Vec::new(),
        };
        queue.sort_by_key(|order_id| {
            self.orders
                .get(order_id)
                .map(|order| match order.side {
                    crate::model::OrderSide::Sell => 0_u8,
                    crate::model::OrderSide::Buy => 1_u8,
                })
                .unwrap_or(2_u8)
        });
        queue
    }

    fn sync_order_from_report(&mut self, report: &Event) {
        if let Event::ExecutionReport(updated_order, _) = report
            && let Some(existing) = self.orders.get_mut(&updated_order.id)
        {
            existing.status = updated_order.status;
            // 成交时缩量会改写订单数量
            existing.quantity = updated_order.quantity;
            existing.filled_quantity = updated_order.filled_quantity;
            existing.average_filled_price = updated_order.average_filled_price;
            existing.commission = updated_order.commission;
            existing.updated_at = updated_order.updated_at;
        }
    }

    fn cleanup_finished_orders(&mut self) {
        let mut finished_ids = Vec::new();
        for id in &self.order_queue {
            if let Some(order) = self.orders.get(id) {
                if !Self::is_order_active(order) {
                    finished_ids.push(id.clone());
                }
            } else {
                finished_ids.push(id.clone());
            }
        }
        for id in finished_ids {
            if let Some(order) = self.orders.remove(&id) {
                let mut empty = false;
                if let Some(ids) = self.symbol_orders.get_mut(&order.symbol) {
                    ids.retain(|queued| queued != &id);
                    empty = ids.is_empty();
                }
                if empty {
                    self.symbol_orders.remove(&order.symbol);
                }
            }
            self.created_off_bar_ids.remove(&id);
            // 只有打开 simulate_ticks 时才登记过(关闭时不多做一次集合删除)
            if self.simulated_ticks {
                self.sim_tick_order_ids.remove(&id);
            }
        }
        self.order_queue.retain(|id| self.orders.contains_key(id));
    }

    fn match_with_events<F>(
        &mut self,
        events: &[Event],
        ctx: &crate::context::EngineContext,
        mut order_filter: F,
        defer_cross_symbol_increase: bool,
        uncrosses: &[Uncross],
    ) -> Vec<Event>
    where
        F: FnMut(&Order, &Event) -> bool,
    {
        // 没有在途订单: 下面的资金推演(复制可用持仓表、算一遍账户指标)只为撮合服务,
        // 直接返回。绝大多数行情事件都走这里。
        if self.order_queue.is_empty() {
            return Vec::new();
        }
        let mut reports = Vec::new();
        let mut projected_portfolio = ctx.portfolio.clone();
        // Fill-time mirror of `portfolio.available_positions`, advanced by each
        // fill in this slice so cumulative sells cannot oversell a position
        // whose submission-time check was deferred (issue #391).
        //
        // 这份镜像和下面的可用保证金只在有订单撮合出成交时才用得上, 而多数事件上
        // 在途订单都不成交(别的品种的行情、未到价的限价单), 所以推迟到第一笔成交
        // 出现时再建(见 `funds_projection_ready`)。在那之前 `projected_portfolio`
        // 没被改过, 建出来的值与进函数时就建完全相同。
        let mut projected_available_positions: HashMap<String, Decimal> = HashMap::new();
        // 本次撮合里各品种、各方向已由减仓单(bracket 出场子单、平仓单、reduce_only)
        // 平掉的数量; 只用于给同一次撮合里排在后面的平仓单封顶。
        let mut closed_in_match: HashMap<(String, crate::model::OrderSide), Decimal> =
            HashMap::new();
        let mut current_free_margin = Decimal::ZERO;
        let mut funds_projection_ready = false;

        // 集合竞价统一撮合的合成事件排在真实事件之前, 与之共享同一份资金推演
        // (projected_portfolio / current_free_margin), 不会超额成交。
        let passes = uncrosses
            .iter()
            .map(|u| (&u.event, Some(u)))
            .chain(events.iter().map(|e| (e, None)));
        for (event, uncross) in passes {
            // Bar/Tick 事件只撮合同品种订单(集合竞价统一撮合也只选本品种), 按事件
            // 品种取候选即可; 定时器等无品种事件、或注册过自定义撮合器时仍遍历
            // 全量队列。排序口径不变(先卖后买, 同方向按提交顺序)。
            let queue = match uncross {
                Some(u) => self.sorted_symbol_queue(&u.symbol),
                None => match Self::event_symbol(event) {
                    Some(symbol) if !self.has_custom_matcher => self.sorted_symbol_queue(symbol),
                    _ => self.sorted_queue(),
                },
            };
            for order_id in &queue {
                let mut synced_report: Option<Event> = None;
                // 先按引用做只读筛选, 过了筛选再克隆快照: 多数订单在这里就被跳过
                // (别的品种的竞价撮合、未到可成交时点), 不必为它们复制整个订单。
                let Some(order_ref) = self.orders.get(order_id) else {
                    continue;
                };
                let selected = match uncross {
                    Some(u) => order_ref.symbol == u.symbol && order_ref.created_at < u.cutoff,
                    None => order_filter(order_ref, event),
                };
                if !Self::is_order_active(order_ref) || !selected {
                    continue;
                }

                if uncross.is_none() && self.skips_same_time_interval_bar(order_ref, event) {
                    continue;
                }
                // 统一撮合的合成事件也要查通道: 它属于 K 线通道, 不撮合 tick 通道的单。
                if self.in_other_lane(order_ref, event) {
                    continue;
                }
                let order_snapshot = order_ref.clone();

                // A next-open (bar_offset>=1) order must not fill on any event at or
                // before its submission timestamp — including a same-timestamp bar of a
                // different symbol processed after the order was queued (e.g. a strategy
                // that submits a cross-symbol order inside another symbol's bar callback).
                // Without this, such an order fills on its own creation-timestamp bar
                // instead of the next one, skewing cross-symbol switch timing (#307).
                let order_policy = Self::effective_policy(&order_snapshot, ctx);
                if order_policy.bar_offset >= 1
                    && Self::event_timestamp(event)
                        .map(|ts| ts <= order_snapshot.created_at)
                        .unwrap_or(false)
                {
                    continue;
                }

                // 非连续竞价时段(竞价、午休、闭市、盘后): 订单排队, 等下一可成交时段
                // (竞价时段的统一撮合见集合竞价撮合)。只对本品种的行情与定时器判断;
                // 其他品种的行情撮合器本就不会让它成交, 不必查时段。
                // 统一撮合的合成事件上该品种视为连续竞价。
                let own_event = uncross.is_none()
                    && Self::event_symbol(event)
                        .is_none_or(|symbol| symbol == order_snapshot.symbol);
                if own_event {
                    let event_ts = Self::event_timestamp(event).unwrap_or(ctx.current_time);
                    if ctx.sessions.session_for(&order_snapshot.symbol, event_ts)
                        != TradingSession::Continuous
                    {
                        continue;
                    }
                }

                let defer_current = uncross.is_none()
                    && defer_cross_symbol_increase
                    && self.should_defer_order_on_current_event(&order_snapshot, event, ctx);
                let mark_attempted = order_snapshot.created_at == ctx.current_time
                    && self.is_same_cycle_close_order(&order_snapshot, ctx)
                    && Self::event_symbol(event)
                        .map(|symbol| order_snapshot.symbol == symbol)
                        .unwrap_or(false);

                if defer_current {
                    let event_time = Self::event_timestamp(event).unwrap_or(ctx.current_time);
                    let first_defer = self
                        .deferred_same_cycle_order_ids
                        .insert(order_snapshot.id.clone());
                    self.attempted_same_cycle_order_ids
                        .insert(order_snapshot.id.clone());
                    if first_defer {
                        self.deferred_same_cycle_total += 1;
                        let message =
                            Self::deferred_same_cycle_order_warning(&order_snapshot, event_time);
                        if self.deferred_same_cycle_total == 1 {
                            log::warn!("{message}");
                        } else {
                            log::debug!("{message}");
                        }
                    }
                    continue;
                }

                if mark_attempted {
                    self.attempted_same_cycle_order_ids
                        .insert(order_snapshot.id.clone());
                }

                if let Some(order) = self.orders.get_mut(order_id) {
                    if let Some(instrument) = ctx.instruments.get(&order.symbol)
                        && let Some(matcher) = self.matchers.get(&instrument.asset_type())
                    {
                        let match_ctx = MatchContext {
                            event,
                            instrument,
                            execution_policy_core: Self::effective_policy(order, ctx),
                            slippage: self.slippage_model.as_ref(),
                            volume_limit_pct: self.volume_limit_pct,
                            volume_used: match event {
                                Event::Bar(bar) => self
                                    .bar_volume_used
                                    .get(&bar.symbol)
                                    .filter(|(timestamp, _)| *timestamp == bar.timestamp)
                                    .map_or(Decimal::ZERO, |(_, used)| *used),
                                _ => Decimal::ZERO,
                            },
                            ignore_volume: uncross.is_some_and(|u| u.ignore_volume),
                            bar_index: ctx.bar_index,
                            last_price: ctx.last_prices.get(&order.symbol).copied(),
                            simulated_ticks: self.simulated_ticks
                                && matches!(event, Event::Tick(_)),
                            // 涨跌停拦截须品种级 validation.price_limit 为真, 且行情
                            // bar 带涨跌停列(limit_up / limit_down); 股票、基金与期货
                            // 一致生效, 期权等不拦(期权撮合本就不做 tick 校验)。
                            price_limit: match event {
                                Event::Bar(bar)
                                    if instrument.validation().price_limit
                                        && matches!(
                                            instrument.asset_type(),
                                            AssetType::Stock
                                                | AssetType::Fund
                                                | AssetType::Futures
                                        ) =>
                                {
                                    Self::price_limit_spec(&self.stock_price_limit, bar)
                                }
                                _ => None,
                            },
                            clamp_slippage_to_bar: self.stock_clamp_slippage_to_bar
                                && matches!(
                                    instrument.asset_type(),
                                    AssetType::Stock | AssetType::Fund | AssetType::Futures
                                ),
                        };
                        let report_opt = matcher.match_order(order, &match_ctx);
                        if let Some(mut report) = report_opt {
                            let mut replacement_report: Option<Event> = None;
                            let mut hold_until_sellable = false;
                            if let Event::ExecutionReport(
                                ref mut report_order,
                                Some(ref mut trade),
                            ) = report
                            {
                                if !funds_projection_ready {
                                    projected_available_positions =
                                        ctx.portfolio.available_positions.as_ref().clone();
                                    current_free_margin = calculate_free_margin(
                                        &projected_portfolio,
                                        ctx.last_prices,
                                        ctx.instruments,
                                        ctx.trade_tracker,
                                        ctx.risk_config,
                                    );
                                    funds_projection_ready = true;
                                }

                                // bracket 出场子单只减仓(股票、期货同一口径): 成交量不超过
                                // 本次撮合推演到此刻的总持仓里它能平的那部分, 余量随订单
                                // 了结; 已无持仓可平(为 0 或已反向)时撤销、不成交。看的是
                                // 总持仓而非当日可卖数量: T+1 当日可卖为 0 的仍由下面的
                                // 可用持仓校验拒掉。
                                //
                                // 普通的平仓单(开平标志为平仓, 或 reduce_only): 同一次撮合里
                                // 排在前面的减仓单(如止损)已经平掉一部分时, 它只能平撮合
                                // 开始时的持仓里还没被平掉的那部分, 无仓可平则拒掉——否则
                                // 同一份持仓被平两次, 开出反向仓位。只在本次撮合里前面确有
                                // 减仓成交时才封顶: 开仓方向的成交(如反手的开仓腿先成交)
                                // 不扣减可平量, 其余情形与以前相同。股票类按可用持仓校验的
                                // 品种不走这里, 仍由下面的校验整单拒绝。
                                let stock_available_checked = matches!(
                                    instrument.asset_type(),
                                    AssetType::Stock | AssetType::Fund
                                ) && ctx.risk_config.active
                                    && !(ctx.risk_config.is_margin_account()
                                        && ctx.risk_config.enable_short_sell);
                                let is_bracket_exit = order_snapshot.is_bracket_exit();
                                let closed_before = closed_in_match
                                    .get(&(trade.symbol.clone(), trade.side))
                                    .copied();
                                let capped_plain_close = !is_bracket_exit
                                    && !stock_available_checked
                                    && closed_before.is_some()
                                    && crate::model::is_position_reducing_order(&order_snapshot);
                                if is_bracket_exit || capped_plain_close {
                                    let closable = if is_bracket_exit {
                                        order_snapshot.closable_quantity(
                                            projected_portfolio
                                                .positions
                                                .get(&trade.symbol)
                                                .copied()
                                                .unwrap_or(Decimal::ZERO),
                                        )
                                    } else {
                                        order_snapshot.closable_quantity(
                                            ctx.portfolio
                                                .positions
                                                .get(&trade.symbol)
                                                .copied()
                                                .unwrap_or(Decimal::ZERO),
                                        ) - closed_before.unwrap_or(Decimal::ZERO)
                                    };
                                    if closable <= Decimal::ZERO {
                                        let closed = if is_bracket_exit {
                                            Self::bracket_exit_cancellation(
                                                &order_snapshot,
                                                ctx.current_time,
                                            )
                                        } else {
                                            Self::execution_time_rejection(
                                                &order_snapshot,
                                                format!(
                                                    "Risk: No position left to close for {} at execution",
                                                    trade.symbol
                                                ),
                                                ctx.current_time,
                                            )
                                        };
                                        replacement_report =
                                            Some(Event::ExecutionReport(closed, None));
                                    } else if trade.quantity > closable {
                                        // 与成交时按资金缩量同样按快照重算回报, 订单数量
                                        // 收为实际成交总量
                                        trade.quantity = closable;
                                        let prev_filled = order_snapshot.filled_quantity;
                                        let filled = prev_filled + closable;
                                        let prev_avg = order_snapshot
                                            .average_filled_price
                                            .unwrap_or(Decimal::ZERO);
                                        report_order.quantity = filled;
                                        report_order.filled_quantity = filled;
                                        report_order.average_filled_price = Some(
                                            (prev_avg * prev_filled + trade.price * closable)
                                                / filled,
                                        );
                                        report_order.status = crate::model::OrderStatus::Filled;
                                    }
                                }

                                let mut prices_for_margin = ctx.last_prices.clone();
                                prices_for_margin.insert(trade.symbol.clone(), trade.price);

                                let commission = ctx.market_model.calculate_commission_on(
                                    instrument,
                                    trade.side,
                                    trade.price,
                                    trade.quantity,
                                    projected_portfolio
                                        .positions
                                        .get(&trade.symbol)
                                        .copied()
                                        .unwrap_or(Decimal::ZERO),
                                    ctx.trade_date(trade.timestamp),
                                );

                                let base_used_margin = projected_portfolio
                                    .calculate_used_margin_with_risk_config(
                                        &prices_for_margin,
                                        ctx.instruments,
                                        ctx.risk_config,
                                    );
                                let mut margin_projection = projected_portfolio.clone();
                                let current_pos = margin_projection
                                    .positions
                                    .get(&trade.symbol)
                                    .copied()
                                    .unwrap_or(Decimal::ZERO);
                                let next_pos = crate::model::project_position_after(
                                    trade.side,
                                    trade.position_effect,
                                    current_pos,
                                    trade.quantity,
                                );
                                margin_projection
                                    .adjust_position(&trade.symbol, next_pos - current_pos);
                                let next_used_margin = margin_projection
                                    .calculate_used_margin_with_risk_config(
                                        &prices_for_margin,
                                        ctx.instruments,
                                        ctx.risk_config,
                                    );
                                // Signed: negative when this fill releases margin.
                                // Clamping it here instead of the sum would drop
                                // the released funds and leave a reduce-only sell
                                // demanding its commission in cash up front —
                                // rejecting sells in a fully-invested account
                                // (#400). Mirrors risk::common::check_affordability.
                                let margin_required = next_used_margin - base_used_margin;
                                let total_required =
                                    (margin_required + commission).max(Decimal::ZERO);

                                // Execution-time affordability intentionally does
                                // NOT reuse risk::common::check_affordability: it
                                // gates on `current_free_margin` derived from
                                // calculate_account_metrics (equity incl. futures
                                // unrealized PnL, futures-accurate) at the real
                                // fill price with no safety haircut. The submission
                                // gate uses portfolio free margin at the last/limit
                                // price with a safety buffer — a deliberate
                                // forecast-vs-actual split, not duplicated logic.
                                //
                                // When check_cash is disabled the account owner has
                                // opted into overdrafting (negative cash/margin) so
                                // the backtest can run to completion — the submission
                                // gate already skips its check (risk::common /
                                // risk::futures), so this execution gate must skip
                                // too. Both auto-resize and rejection are bypassed:
                                // there is no affordability budget to size against,
                                // so the order fills in full (#280).
                                //
                                // `total_required > 0` is load-bearing, not
                                // decoration: free margin can legitimately be
                                // negative (an underwater margin account), and
                                // without this guard EVERY zero-cost order —
                                // including the reduce-only sells that are the
                                // account's only way out — is rejected with the
                                // nonsensical `Required: 0, Available: -20007`
                                // and the account stays frozen forever (#400).
                                if replacement_report.is_none()
                                    && ctx.risk_config.check_cash
                                    && total_required > Decimal::ZERO
                                    && total_required > current_free_margin
                                {
                                    if report_order.allow_quantity_auto_resize {
                                        let lot_size = instrument.lot_size();
                                        let safety_factor =
                                            Decimal::from_f64(0.9999).unwrap_or(Decimal::ONE);
                                        let mut new_qty = if total_required > Decimal::ZERO
                                            && current_free_margin > Decimal::ZERO
                                        {
                                            (trade.quantity * current_free_margin * safety_factor
                                                / total_required)
                                                .floor()
                                        } else {
                                            Decimal::ZERO
                                        };
                                        if lot_size > Decimal::ZERO {
                                            new_qty = new_qty - (new_qty % lot_size);
                                        }
                                        if new_qty >= trade.quantity && lot_size > Decimal::ZERO {
                                            new_qty -= lot_size;
                                        }

                                        while new_qty > Decimal::ZERO {
                                            let new_comm = ctx.market_model.calculate_commission_on(
                                                instrument,
                                                trade.side,
                                                trade.price,
                                                new_qty,
                                                projected_portfolio
                                                    .positions
                                                    .get(&trade.symbol)
                                                    .copied()
                                                    .unwrap_or(Decimal::ZERO),
                                                ctx.trade_date(trade.timestamp),
                                            );
                                            let mut resized_projection =
                                                projected_portfolio.clone();
                                            let current_pos = resized_projection
                                                .positions
                                                .get(&trade.symbol)
                                                .copied()
                                                .unwrap_or(Decimal::ZERO);
                                            let next_pos = crate::model::project_position_after(
                                                trade.side,
                                                trade.position_effect,
                                                current_pos,
                                                new_qty,
                                            );
                                            resized_projection.adjust_position(
                                                &trade.symbol,
                                                next_pos - current_pos,
                                            );
                                            let resized_used_margin = resized_projection
                                                .calculate_used_margin_with_risk_config(
                                                    &prices_for_margin,
                                                    ctx.instruments,
                                                    ctx.risk_config,
                                                );
                                            let resized_required = (resized_used_margin
                                                - base_used_margin)
                                                .max(Decimal::ZERO);
                                            if resized_required + new_comm <= current_free_margin {
                                                break;
                                            }
                                            if new_qty >= lot_size && lot_size > Decimal::ZERO {
                                                new_qty -= lot_size;
                                            } else {
                                                new_qty = Decimal::ZERO;
                                            }
                                        }

                                        trade.quantity = new_qty;
                                        if new_qty > Decimal::ZERO {
                                            // 撮合器按缩量前的成交量累加过 report_order,
                                            // 按快照重算; 订单数量随之收为实际成交总量,
                                            // 与下单时缩量改写数量的口径一致。
                                            let prev_filled = order_snapshot.filled_quantity;
                                            let filled = prev_filled + new_qty;
                                            let prev_avg = order_snapshot
                                                .average_filled_price
                                                .unwrap_or(Decimal::ZERO);
                                            report_order.quantity = filled;
                                            report_order.filled_quantity = filled;
                                            report_order.average_filled_price = Some(
                                                (prev_avg * prev_filled + trade.price * new_qty)
                                                    / filled,
                                            );
                                            report_order.status = crate::model::OrderStatus::Filled;
                                        }
                                    }
                                    // 缩到 0 与不允许缩量同样按拒单处理: 若只丢弃回报,
                                    // 执行端的订单已被撮合器原地记成成交而被清理,
                                    // 订单管理器却永远收不到终态。
                                    if !report_order.allow_quantity_auto_resize
                                        || trade.quantity <= Decimal::ZERO
                                    {
                                        let rejected_order = Self::execution_time_rejection(
                                            &order_snapshot,
                                            format!(
                                                "Risk: Insufficient margin at execution. Required: {total_required}, Available: {current_free_margin}"
                                            ),
                                            ctx.current_time,
                                        );
                                        log::warn!(
                                            "{}",
                                            Self::insufficient_margin_warning(
                                                &rejected_order,
                                                ctx.current_time,
                                                total_required,
                                                current_free_margin,
                                            )
                                        );
                                        replacement_report =
                                            Some(Event::ExecutionReport(rejected_order, None));
                                    }
                                }
                            }

                            // Fill-time counterpart of StockAvailablePositionRule,
                            // which the channel stage defers for delayed orders
                            // (issue #391). Availability is read from the
                            // slice-local projection, so settlement has already
                            // unlocked T+1 positions here.
                            if replacement_report.is_none()
                                && let Event::ExecutionReport(_, Some(trade)) = &report
                                && trade.quantity > Decimal::ZERO
                                && trade.side == crate::model::OrderSide::Sell
                                && matches!(
                                    instrument.asset_type(),
                                    AssetType::Stock | AssetType::Fund
                                )
                                && ctx.risk_config.active
                                && !(ctx.risk_config.is_margin_account()
                                    && ctx.risk_config.enable_short_sell)
                            {
                                let available = projected_available_positions
                                    .get(&trade.symbol)
                                    .copied()
                                    .unwrap_or(Decimal::ZERO);
                                if available < trade.quantity && order_snapshot.is_bracket_exit() {
                                    // bracket 止损止盈保护的是当日买入、当日还不能卖的持仓
                                    // (T+1): 不拒单, 订单恢复到撮合前的状态继续挂着, 之后
                                    // 每次撮合按价格重新判断, 可卖时成交。拒掉的话当日
                                    // 触及止损后持仓就只剩止盈一侧。
                                    hold_until_sellable = true;
                                } else if available < trade.quantity {
                                    let t1_hint = if instrument.sellable_after_days() >= 1 {
                                        " (T+1: shares bought today become sellable on the next trading day)"
                                    } else {
                                        ""
                                    };
                                    let rejected_order = Self::execution_time_rejection(
                                        &order_snapshot,
                                        format!(
                                            "Risk: Insufficient available position for {} at execution. Available: {}, Required: {}{}",
                                            trade.symbol, available, trade.quantity, t1_hint
                                        ),
                                        ctx.current_time,
                                    );
                                    log::warn!(
                                        "{}",
                                        render_log_message(
                                            format!(
                                                "Rejected order: {}",
                                                rejected_order.reject_reason
                                            ),
                                            Self::order_log_context(
                                                &rejected_order,
                                                ctx.current_time,
                                            ),
                                        )
                                    );
                                    replacement_report =
                                        Some(Event::ExecutionReport(rejected_order, None));
                                }
                            }

                            if hold_until_sellable {
                                *order = order_snapshot.clone();
                                continue;
                            }

                            if let Some(new_report) = replacement_report {
                                report = new_report;
                            }

                            if let Event::ExecutionReport(_, Some(ref trade)) = report
                                && trade.quantity > Decimal::ZERO
                            {
                                debug_assert!(
                                    funds_projection_ready,
                                    "带成交的回报必先经过上面的资金检查分支"
                                );
                                if order_snapshot.is_bracket_exit()
                                    || crate::model::is_position_reducing_order(&order_snapshot)
                                {
                                    *closed_in_match
                                        .entry((trade.symbol.clone(), trade.side))
                                        .or_insert(Decimal::ZERO) += trade.quantity;
                                }
                                // 记入这根 bar 的已成交量(成交时缩量后的实际成交量)
                                if let Event::Bar(bar) = event {
                                    let used = self
                                        .bar_volume_used
                                        .entry(bar.symbol.clone())
                                        .or_insert((bar.timestamp, Decimal::ZERO));
                                    if used.0 != bar.timestamp {
                                        *used = (bar.timestamp, Decimal::ZERO);
                                    }
                                    used.1 += trade.quantity;
                                }
                                if matches!(
                                    instrument.asset_type(),
                                    AssetType::Stock | AssetType::Fund
                                ) {
                                    ctx.market_model.update_available_position(
                                        &mut projected_available_positions,
                                        instrument,
                                        trade.quantity,
                                        trade.side,
                                    );
                                }
                                let mut prices_for_margin = ctx.last_prices.clone();
                                prices_for_margin.insert(trade.symbol.clone(), trade.price);
                                let commission = ctx.market_model.calculate_commission_on(
                                    instrument,
                                    trade.side,
                                    trade.price,
                                    trade.quantity,
                                    projected_portfolio
                                        .positions
                                        .get(&trade.symbol)
                                        .copied()
                                        .unwrap_or(Decimal::ZERO),
                                    ctx.trade_date(trade.timestamp),
                                );
                                projected_portfolio.adjust_cash(-commission);
                                if is_futures_margin_account(instrument, ctx.risk_config) {
                                    let realized = estimate_futures_realized_pnl(
                                        ctx.trade_tracker,
                                        &trade.symbol,
                                        trade.side,
                                        trade.quantity,
                                        trade.price,
                                        instrument.multiplier(),
                                    );
                                    projected_portfolio.adjust_cash(realized);
                                } else {
                                    let cost =
                                        trade.price * trade.quantity * instrument.multiplier();
                                    if trade.side == crate::model::OrderSide::Buy {
                                        projected_portfolio.adjust_cash(-cost);
                                    } else {
                                        projected_portfolio.adjust_cash(cost);
                                    }
                                }
                                let current_pos = projected_portfolio
                                    .positions
                                    .get(&trade.symbol)
                                    .copied()
                                    .unwrap_or(Decimal::ZERO);
                                let next_pos = crate::model::project_position_after(
                                    trade.side,
                                    trade.position_effect,
                                    current_pos,
                                    trade.quantity,
                                );
                                projected_portfolio
                                    .adjust_position(&trade.symbol, next_pos - current_pos);
                                current_free_margin = calculate_free_margin(
                                    &projected_portfolio,
                                    &prices_for_margin,
                                    ctx.instruments,
                                    ctx.trade_tracker,
                                    ctx.risk_config,
                                );
                            }

                            let keep_report = !matches!(
                                &report,
                                Event::ExecutionReport(_, Some(trade))
                                    if trade.quantity <= Decimal::ZERO
                            );
                            if keep_report {
                                synced_report = Some(report);
                            }
                        }
                    }
                }
                if let Some(report) = synced_report {
                    self.sync_order_from_report(&report);
                    reports.push(report);
                }
            }
        }

        self.cleanup_finished_orders();
        reports
    }
}

impl Default for SimulatedExecutionClient {
    fn default() -> Self {
        Self::new()
    }
}

impl ExecutionClient for SimulatedExecutionClient {
    fn set_slippage_model(&mut self, model: Box<dyn SlippageModel>) {
        self.slippage_model = model;
    }

    fn set_volume_limit(&mut self, limit: f64) {
        self.volume_limit_pct = Decimal::from_f64(limit).unwrap_or_else(|| {
            log::warn!(
                "{}",
                render_log_message(
                    format!("Invalid volume limit {limit}, defaulting to 0.0"),
                    AkqLogContext::new().phase("execution"),
                )
            );
            Decimal::ZERO
        });
    }

    fn register_matcher(&mut self, asset_type: AssetType, matcher: Box<dyn ExecutionMatcher>) {
        self.matchers.insert(asset_type, matcher);
        self.has_custom_matcher = true;
    }

    fn set_stock_slippage_price_bounds(&mut self, clamp_to_bar: bool) {
        self.stock_clamp_slippage_to_bar = clamp_to_bar;
    }

    fn set_stock_price_limit_options(
        &mut self,
        enabled: bool,
        mode: &str,
        limit_up_key: &str,
        limit_down_key: &str,
    ) {
        let mode = match mode.trim().to_ascii_lowercase().as_str() {
            "strict" => PriceLimitMode::Strict,
            "one_word" | "oneword" | "one-word" => PriceLimitMode::OneWord,
            other => {
                log::warn!("未知的涨跌停撮合模式 '{other}', 按 strict 处理");
                PriceLimitMode::Strict
            }
        };
        let key_or_default = |key: &str, default: &str| {
            let trimmed = key.trim();
            if trimmed.is_empty() {
                default.to_string()
            } else {
                trimmed.to_string()
            }
        };
        self.stock_price_limit = StockPriceLimitConfig {
            enabled,
            mode,
            limit_up_key: key_or_default(limit_up_key, "limit_up"),
            limit_down_key: key_or_default(limit_down_key, "limit_down"),
        };
    }

    fn on_order(&mut self, order: Order) {
        // 模拟交易所接收订单
        let mut order = order;
        if order.status == OrderStatus::New {
            order.status = OrderStatus::Submitted;
        }
        let id = order.id.clone();
        let symbol = order.symbol.clone();
        self.orders.insert(id.clone(), order);
        self.order_queue.push(id.clone());
        self.symbol_orders.entry(symbol).or_default().push(id);
    }

    fn knows_order(&self, order_id: &str) -> bool {
        self.orders.contains_key(order_id)
    }

    fn mark_created_off_bar(&mut self, order_id: &str) {
        let Some(order) = self.orders.get(order_id) else {
            return;
        };
        // 同品种同刻的 bar 已在下单前处理: 它之后不会再出现, 无需跳过
        if self.last_interval_bar_ts.get(&order.symbol) == Some(&order.created_at) {
            return;
        }
        self.created_off_bar_ids.insert(order_id.to_string());
    }

    fn set_simulated_ticks(&mut self, enabled: bool) {
        self.simulated_ticks = enabled;
    }

    fn mark_created_on_sim_tick(&mut self, order_id: &str) {
        self.sim_tick_order_ids.insert(order_id.to_string());
    }

    fn on_cancel(&mut self, order_id: &str) {
        match self.orders.get_mut(order_id) {
            Some(order)
                if order.status == OrderStatus::Submitted
                    || order.status == OrderStatus::PartiallyFilled
                    || order.status == OrderStatus::New =>
            {
                order.status = OrderStatus::Cancelled;
            }
            Some(order) => {
                log::warn!("{}", Self::ignored_non_cancellable_cancel_warning(order));
            }
            None => {
                log::warn!("{}", Self::ignored_unknown_cancel_warning(order_id));
            }
        }
    }

    fn flush_run_summary(&mut self) {
        let total = std::mem::take(&mut self.deferred_same_cycle_total);
        if total > 1 {
            log::warn!("{}", Self::deferred_same_cycle_summary(total));
        }
    }

    fn on_event(&mut self, event: &Event, ctx: &crate::context::EngineContext) -> Vec<Event> {
        self.prepare_slice_tracking(ctx.current_time);
        if let Event::Bar(bar) = event
            && bar.interval_start.is_some_and(|s| s < bar.timestamp)
        {
            self.last_interval_bar_ts
                .insert(bar.symbol.clone(), bar.timestamp);
        }
        // 集合竞价: 竞价时段只记价; 开盘竞价在首个连续竞价事件上、收盘竞价在结束它的
        // 事件上按竞价价统一撮合(与本事件的常规撮合同一次调用, 排在它之前)。
        // 模拟 tick 只在连续竞价时段生成, 不参与竞价: 结束开盘竞价的仍是随后的
        // K 线(与关闭开关时同一时刻), 否则 K 线通道的竞价单会在模拟 tick 的时刻成交。
        // 这一行为 S15 不变量而设: golden 场景 stock_minute_auction 在"开关打开、
        // on_tick 为空"下, 09:25 竞价价的统一撮合须落在 09:31 的 K 线上(而不是其前
        // 4 秒的模拟 tick 上)。
        let quote = match event {
            Event::Bar(b) => Some((b.symbol.as_str(), b.timestamp, b.close, b.volume, false)),
            Event::Tick(_) if self.simulated_ticks => None,
            Event::Tick(t) => Some((t.symbol.as_str(), t.timestamp, t.price, t.volume, true)),
            _ => None,
        };
        let uncross = quote.and_then(|(symbol, ts, price, volume, from_tick)| {
            self.auction_action(symbol, ts, price, volume, from_tick, ctx)
        });
        // 时段按订单品种在 match_with_events 里判断(非连续竞价时段排队), 统一撮合
        // 之后对本事件的常规撮合不会让竞价时段的订单重复成交;
        // Day 单只在日终结算过期, 不因闭市时段的行情作废。
        self.match_with_events(
            std::slice::from_ref(event),
            ctx,
            |_order, _event| true,
            true,
            uncross.as_slice(),
        )
    }

    fn finalize_closing_auctions(&mut self, ctx: &crate::context::EngineContext) -> Vec<Event> {
        // 当日收盘竞价有行情但没有结束它的事件(缺收盘时刻的 bar/tick):
        // 按最后一个收盘竞价事件的价格在收盘时刻(ctx.current_time)统一撮合。
        let mut pending: Vec<(String, AuctionQuote)> = self
            .auctions
            .iter_mut()
            .filter(|(_, s)| s.trading_day == ctx.trading_day && !s.closing_done)
            .filter_map(|(sym, s)| {
                s.closing.map(|q| {
                    s.closing_done = true;
                    (sym.clone(), q)
                })
            })
            .collect();
        // HashMap 迭代无序: 按品种排序, 撮合顺序可复现
        pending.sort_by(|a, b| a.0.cmp(&b.0));
        let close_ts = ctx.current_time;
        let uncrosses: Vec<Uncross> = pending
            .iter()
            .filter_map(|(sym, q)| self.build_uncross(sym, close_ts, close_ts, q))
            .collect();
        if uncrosses.is_empty() {
            return Vec::new();
        }
        // 所有品种的合成事件一次撮合, 共享资金推演
        self.match_with_events(&[], ctx, |_order, _event| false, false, &uncrosses)
    }

    fn finalize_timestamp(
        &mut self,
        events: &[Event],
        ctx: &crate::context::EngineContext,
    ) -> Vec<Event> {
        if events.is_empty() {
            self.clear_slice_tracking();
            return Vec::new();
        }
        self.prepare_slice_tracking(ctx.current_time);
        let mut ordered_events: Vec<Event> = events.to_vec();
        let reduce_symbols: HashSet<String> = self
            .orders
            .values()
            .filter(|order| {
                Self::is_order_active(order)
                    && order.created_at == ctx.current_time
                    && self.is_same_cycle_close_order(order, ctx)
                    && crate::model::is_reduce_first_order(order.side, order.position_effect)
            })
            .map(|order| order.symbol.clone())
            .collect();
        ordered_events.sort_by_key(|event| {
            let symbol = Self::event_symbol(event).unwrap_or_default().to_string();
            (
                if reduce_symbols.contains(&symbol) {
                    0_u8
                } else {
                    1_u8
                },
                symbol,
            )
        });
        let finalize_ids: HashSet<String> = self
            .orders
            .values()
            .filter(|order| self.should_finalize_order(order, ctx))
            .map(|order| order.id.clone())
            .collect();
        let reports = self.match_with_events(
            &ordered_events,
            ctx,
            |order, _event| finalize_ids.contains(&order.id),
            false,
            &[],
        );
        self.clear_slice_tracking();
        reports
    }
}

fn calculate_free_margin(
    portfolio: &crate::portfolio::Portfolio,
    prices: &HashMap<String, Decimal>,
    instruments: &HashMap<String, crate::model::Instrument>,
    trade_tracker: &crate::analysis::TradeTracker,
    risk_config: &crate::risk::RiskConfig,
) -> Decimal {
    let metrics =
        calculate_account_metrics(portfolio, prices, instruments, trade_tracker, risk_config);
    metrics.equity - metrics.used_margin
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        AssetType, Bar, ExecutionPolicyCore, Instrument, PriceBasis, TemporalPolicy, TimeInForce,
    };
    use std::collections::HashMap;

    fn create_test_instruments() -> HashMap<String, Instrument> {
        let mut map = HashMap::new();
        map.insert(
            "AAPL".to_string(),
            crate::model::instrument::test_support::stock("AAPL"),
        );
        map
    }

    fn create_two_stock_instruments() -> HashMap<String, Instrument> {
        let mut map = create_test_instruments();
        map.insert(
            "MSFT".to_string(),
            crate::model::instrument::test_support::stock("MSFT"),
        );
        map
    }

    fn create_test_order(
        symbol: &str,
        side: crate::model::OrderSide,
        order_type: crate::model::OrderType,
        quantity: Decimal,
        price: Option<Decimal>,
    ) -> Order {
        use uuid::Uuid;
        let mut order = Order::test_new(
            &Uuid::new_v4().to_string(),
            symbol,
            side,
            order_type,
            quantity,
        );
        order.price = price;
        order.time_in_force = TimeInForce::Day;
        order.status = OrderStatus::New;
        order
    }

    fn create_test_bar(
        symbol: &str,
        open: Decimal,
        high: Decimal,
        low: Decimal,
        close: Decimal,
    ) -> Bar {
        Bar {
            symbol: symbol.to_string(),
            timestamp: 1000,
            open,
            high,
            low,
            close,
            volume: Decimal::from(1000),
            extra: BarExtra::default(),
            freq: None,
            interval_start: None,
        }
    }

    #[test]
    fn test_execution_market_order() {
        let mut sim = SimulatedExecutionClient::new();
        let instruments = create_test_instruments();
        let order = create_test_order(
            "AAPL",
            crate::model::OrderSide::Buy,
            crate::model::OrderType::Market,
            Decimal::from(100),
            None,
        );
        sim.on_order(order);

        let bar = create_test_bar(
            "AAPL",
            Decimal::from(100),
            Decimal::from(105),
            Decimal::from(95),
            Decimal::from(102),
        );
        let event = Event::Bar(bar);

        let portfolio = crate::portfolio::Portfolio {
            cash: Decimal::from(100000),
            positions: HashMap::new().into(),
            available_positions: HashMap::new().into(),
        };
        let last_prices = HashMap::new();
        let risk_manager = crate::risk::RiskManager::new();
        let trade_tracker = crate::analysis::TradeTracker::new();

        let china_config = crate::market::ChinaMarketConfig {
            stock: Some(crate::market::stock::StockConfig::default()),
            option: Some(crate::market::option::OptionConfig::default()),
            ..Default::default()
        };
        let market_config = crate::market::MarketConfig::China(china_config);

        let market_model = market_config.create_model();

        let ctx = crate::context::EngineContext {
            instruments: &instruments,
            portfolio: &portfolio,
            last_prices: &last_prices,
            trade_tracker: &trade_tracker,
            market_model: market_model.as_ref(),
            execution_policy_core: ExecutionPolicyCore::default(),
            bar_index: 0,
            current_time: 0,
            session: TradingSession::Continuous,
            active_orders: &[],
            risk_config: &risk_manager.config,
            timezone_name: None,
            timezone_offset: 0,
            trading_day: None,
            sessions: crate::context::SessionView::continuous(),
        };

        let events = sim.on_event(&event, &ctx);

        let trades: Vec<crate::model::Trade> = events
            .iter()
            .filter_map(|e| {
                if let Event::ExecutionReport(_, Some(trade)) = e {
                    Some(trade.clone())
                } else {
                    None
                }
            })
            .collect();

        assert_eq!(trades.len(), 1);
        assert_eq!(trades[0].price, Decimal::from(100)); // Open price

        let _last_order = events
            .iter()
            .filter_map(|e| {
                if let Event::ExecutionReport(o, _) = e {
                    Some(o)
                } else {
                    None
                }
            })
            .next_back()
            .unwrap();
    }

    #[test]
    fn test_execution_market_order_next_close() {
        let mut sim = SimulatedExecutionClient::new();
        let instruments = create_test_instruments();
        let order = create_test_order(
            "AAPL",
            crate::model::OrderSide::Buy,
            crate::model::OrderType::Market,
            Decimal::from(100),
            None,
        );
        sim.on_order(order);

        let bar = create_test_bar(
            "AAPL",
            Decimal::from(100),
            Decimal::from(105),
            Decimal::from(95),
            Decimal::from(102),
        );
        let event = Event::Bar(bar);

        let portfolio = crate::portfolio::Portfolio {
            cash: Decimal::from(100000),
            positions: HashMap::new().into(),
            available_positions: HashMap::new().into(),
        };
        let last_prices = HashMap::new();
        let risk_manager = crate::risk::RiskManager::new();
        let trade_tracker = crate::analysis::TradeTracker::new();

        let china_config = crate::market::ChinaMarketConfig {
            stock: Some(crate::market::stock::StockConfig::default()),
            option: Some(crate::market::option::OptionConfig::default()),
            ..Default::default()
        };
        let market_config = crate::market::MarketConfig::China(china_config);
        let market_model = market_config.create_model();

        let ctx = crate::context::EngineContext {
            instruments: &instruments,
            portfolio: &portfolio,
            last_prices: &last_prices,
            trade_tracker: &trade_tracker,
            market_model: market_model.as_ref(),
            execution_policy_core: ExecutionPolicyCore {
                price_basis: PriceBasis::Close,
                bar_offset: 1,
                temporal: TemporalPolicy::SameCycle,
            },
            bar_index: 0,
            current_time: 0,
            session: TradingSession::Continuous,
            active_orders: &[],
            risk_config: &risk_manager.config,
            timezone_name: None,
            timezone_offset: 0,
            trading_day: None,
            sessions: crate::context::SessionView::continuous(),
        };

        let events = sim.on_event(&event, &ctx);
        let trades: Vec<crate::model::Trade> = events
            .iter()
            .filter_map(|e| {
                if let Event::ExecutionReport(_, Some(trade)) = e {
                    Some(trade.clone())
                } else {
                    None
                }
            })
            .collect();

        assert_eq!(trades.len(), 1);
        assert_eq!(trades[0].price, Decimal::from(102));
    }

    #[test]
    fn test_execution_limit_buy() {
        let mut sim = SimulatedExecutionClient::new();
        let instruments = create_test_instruments();
        // Buy Limit @ 99.0
        let order = create_test_order(
            "AAPL",
            crate::model::OrderSide::Buy,
            crate::model::OrderType::Limit,
            Decimal::from(100),
            Some(Decimal::from(99)),
        );
        sim.on_order(order);

        let bar = create_test_bar(
            "AAPL",
            Decimal::from(100),
            Decimal::from(105),
            Decimal::from(95),
            Decimal::from(102),
        );
        let event = Event::Bar(bar);

        let portfolio = crate::portfolio::Portfolio {
            cash: Decimal::from(100000),
            positions: HashMap::new().into(),
            available_positions: HashMap::new().into(),
        };
        let last_prices = HashMap::new();
        let risk_manager = crate::risk::RiskManager::new();
        let trade_tracker = crate::analysis::TradeTracker::new();

        let china_config = crate::market::ChinaMarketConfig {
            stock: Some(crate::market::stock::StockConfig::default()),
            option: Some(crate::market::option::OptionConfig::default()),
            ..Default::default()
        };
        let market_config = crate::market::MarketConfig::China(china_config);

        let market_model = market_config.create_model();

        let ctx = crate::context::EngineContext {
            instruments: &instruments,
            portfolio: &portfolio,
            last_prices: &last_prices,
            trade_tracker: &trade_tracker,
            market_model: market_model.as_ref(),
            execution_policy_core: ExecutionPolicyCore::default(),
            bar_index: 0,
            current_time: 0,
            session: TradingSession::Continuous,
            active_orders: &[],
            risk_config: &risk_manager.config,
            timezone_name: None,
            timezone_offset: 0,
            trading_day: None,
            sessions: crate::context::SessionView::continuous(),
        };

        let events = sim.on_event(&event, &ctx);

        // Should be filled at Limit Price (99)
        let trades: Vec<_> = events
            .iter()
            .filter_map(|e| {
                if let Event::ExecutionReport(_, Some(t)) = e {
                    Some(t)
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(trades.len(), 1);
        assert_eq!(trades[0].price, Decimal::from(99));
    }

    #[test]
    fn test_execution_limit_buy_no_fill() {
        let mut sim = SimulatedExecutionClient::new();
        let instruments = create_test_instruments();
        // Buy Limit @ 90.0 (Below Low 95)
        let order = create_test_order(
            "AAPL",
            crate::model::OrderSide::Buy,
            crate::model::OrderType::Limit,
            Decimal::from(100),
            Some(Decimal::from(90)),
        );
        sim.on_order(order);

        let bar = create_test_bar(
            "AAPL",
            Decimal::from(100),
            Decimal::from(105),
            Decimal::from(95),
            Decimal::from(102),
        );
        let event = Event::Bar(bar);

        let portfolio = crate::portfolio::Portfolio {
            cash: Decimal::from(100000),
            positions: HashMap::new().into(),
            available_positions: HashMap::new().into(),
        };
        let last_prices = HashMap::new();
        let risk_manager = crate::risk::RiskManager::new();
        let trade_tracker = crate::analysis::TradeTracker::new();

        let china_config = crate::market::ChinaMarketConfig {
            stock: Some(crate::market::stock::StockConfig::default()),
            ..Default::default()
        };
        let market_config = crate::market::MarketConfig::China(china_config);

        let market_model = market_config.create_model();

        let ctx = crate::context::EngineContext {
            instruments: &instruments,
            portfolio: &portfolio,
            last_prices: &last_prices,
            trade_tracker: &trade_tracker,
            market_model: market_model.as_ref(),
            execution_policy_core: ExecutionPolicyCore::default(),
            bar_index: 0,
            current_time: 0,
            session: TradingSession::Continuous,
            active_orders: &[],
            risk_config: &risk_manager.config,
            timezone_name: None,
            timezone_offset: 0,
            trading_day: None,
            sessions: crate::context::SessionView::continuous(),
        };

        let events = sim.on_event(&event, &ctx);

        let trades: Vec<_> = events
            .iter()
            .filter_map(|e| {
                if let Event::ExecutionReport(_, Some(t)) = e {
                    Some(t)
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(trades.len(), 0);
    }

    #[test]
    fn test_dynamic_position_sizing() {
        let mut sim = SimulatedExecutionClient::new();
        let instruments = create_test_instruments();

        // Buy 1000 shares @ 100 = 100,000 value.
        // But cash is only 50,000.
        let order = create_test_order(
            "AAPL",
            crate::model::OrderSide::Buy,
            crate::model::OrderType::Market,
            Decimal::from(1000),
            None,
        );
        let mut order = order;
        order.allow_quantity_auto_resize = true;
        sim.on_order(order);

        let bar = create_test_bar(
            "AAPL",
            Decimal::from(100),
            Decimal::from(105),
            Decimal::from(95),
            Decimal::from(102),
        );
        let event = Event::Bar(bar);

        let portfolio = crate::portfolio::Portfolio {
            cash: Decimal::from(50000), // Only 50k
            positions: HashMap::new().into(),
            available_positions: HashMap::new().into(),
        };
        let last_prices = HashMap::new();
        let risk_manager = crate::risk::RiskManager::new();
        let trade_tracker = crate::analysis::TradeTracker::new();

        let china_config = crate::market::ChinaMarketConfig {
            stock: Some(crate::market::stock::StockConfig::default()),
            ..Default::default()
        };
        let market_config = crate::market::MarketConfig::China(china_config);

        let market_model = market_config.create_model();

        let ctx = crate::context::EngineContext {
            instruments: &instruments,
            portfolio: &portfolio,
            last_prices: &last_prices,
            trade_tracker: &trade_tracker,
            market_model: market_model.as_ref(),
            execution_policy_core: ExecutionPolicyCore::default(),
            bar_index: 0,
            current_time: 0,
            session: TradingSession::Continuous,
            active_orders: &[],
            risk_config: &risk_manager.config,
            timezone_name: None,
            timezone_offset: 0,
            trading_day: None,
            sessions: crate::context::SessionView::continuous(),
        };

        let events = sim.on_event(&event, &ctx);

        let trades: Vec<_> = events
            .iter()
            .filter_map(|e| {
                if let Event::ExecutionReport(_, Some(t)) = e {
                    Some(t)
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(trades.len(), 1);

        // Should be reduced to approx 400 shares (due to lot size 100 and safety margin)
        // 50000 / 100 = 500. 500 * 0.9999 = 499.95 -> floor to 400 (lot size 100)
        assert_eq!(trades[0].quantity, Decimal::from(400));
    }

    #[test]
    fn test_dynamic_position_sizing_for_short_option_margin() {
        use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
        use crate::model::{OptionMarginModel, OptionType};
        use rust_decimal_macros::dec;

        let mut sim = SimulatedExecutionClient::new();
        let mut instruments = HashMap::new();
        instruments.insert(
            "OPT_P".to_string(),
            Instrument {
                core: InstrumentCore {
                    symbol: "OPT_P".to_string(),
                    asset_type: AssetType::Option,
                    market: None,
                    board: None,
                    multiplier: dec!(100),
                    margin_ratio: dec!(0.2),
                    tick_size: dec!(0.01),
                    lot_size: Decimal::ONE,
                    min_quantity: None,
                    quantity_step: None,
                    sellable_after_days: Some(0),
                    validation: ValidationFlags::default(),
                },
                kind: InstrumentKind::Option {
                    option_margin_model: OptionMarginModel::USBrokerSingleLegVolAdjusted,
                    option_type: OptionType::Put,
                    strike_price: dec!(100),
                    expiry_date: Some(20260101),
                    underlying_symbol: "UL".to_string(),
                    settlement_type: None,
                    settlement_price: None,
                    implied_volatility: Some(dec!(0.3)),
                    reference_volatility: Some(dec!(0.2)),
                },
            },
        );
        instruments.insert(
            "UL".to_string(),
            Instrument {
                core: InstrumentCore {
                    symbol: "UL".to_string(),
                    asset_type: AssetType::Stock,
                    market: None,
                    board: None,
                    multiplier: Decimal::ONE,
                    margin_ratio: Decimal::ONE,
                    tick_size: Decimal::new(1, 2),
                    lot_size: Decimal::from(100),
                    min_quantity: None,
                    quantity_step: None,
                    sellable_after_days: Some(1),
                    validation: ValidationFlags::default(),
                },
                kind: InstrumentKind::Stock {
                    expiry_date: None,
                },
            },
        );

        let mut order = create_test_order(
            "OPT_P",
            crate::model::OrderSide::Sell,
            crate::model::OrderType::Market,
            Decimal::from(2),
            None,
        );
        order.allow_quantity_auto_resize = true;
        sim.on_order(order);

        let bar = create_test_bar(
            "OPT_P",
            Decimal::from(4),
            Decimal::from(4),
            Decimal::from(4),
            Decimal::from(4),
        );
        let event = Event::Bar(bar);

        let portfolio = crate::portfolio::Portfolio {
            cash: Decimal::from(6000),
            positions: HashMap::new().into(),
            available_positions: HashMap::new().into(),
        };
        let mut last_prices = HashMap::new();
        last_prices.insert("UL".to_string(), Decimal::from(95));
        let risk_manager = crate::risk::RiskManager::new();
        let trade_tracker = crate::analysis::TradeTracker::new();

        let china_config = crate::market::ChinaMarketConfig {
            stock: Some(crate::market::stock::StockConfig::default()),
            option: Some(crate::market::option::OptionConfig::default()),
            ..Default::default()
        };
        let market_config = crate::market::MarketConfig::China(china_config);
        let market_model = market_config.create_model();

        let ctx = crate::context::EngineContext {
            instruments: &instruments,
            portfolio: &portfolio,
            last_prices: &last_prices,
            trade_tracker: &trade_tracker,
            market_model: market_model.as_ref(),
            execution_policy_core: ExecutionPolicyCore::default(),
            bar_index: 0,
            current_time: 0,
            session: TradingSession::Continuous,
            active_orders: &[],
            risk_config: &risk_manager.config,
            timezone_name: None,
            timezone_offset: 0,
            trading_day: None,
            sessions: crate::context::SessionView::continuous(),
        };

        let events = sim.on_event(&event, &ctx);

        let trades: Vec<_> = events
            .iter()
            .filter_map(|e| {
                if let Event::ExecutionReport(_, Some(t)) = e {
                    Some(t)
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(trades.len(), 1);
        assert_eq!(trades[0].quantity, Decimal::ONE);
        assert_eq!(trades[0].price, Decimal::from(4));
    }

    #[test]
    fn test_short_option_rejected_when_margin_insufficient_without_resize() {
        use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
        use crate::model::{OptionMarginModel, OptionType};
        use rust_decimal_macros::dec;

        let mut sim = SimulatedExecutionClient::new();
        let mut instruments = HashMap::new();
        instruments.insert(
            "OPT_P".to_string(),
            Instrument {
                core: InstrumentCore {
                    symbol: "OPT_P".to_string(),
                    asset_type: AssetType::Option,
                    market: None,
                    board: None,
                    multiplier: dec!(100),
                    margin_ratio: dec!(0.2),
                    tick_size: dec!(0.01),
                    lot_size: Decimal::ONE,
                    min_quantity: None,
                    quantity_step: None,
                    sellable_after_days: Some(0),
                    validation: ValidationFlags::default(),
                },
                kind: InstrumentKind::Option {
                    option_margin_model: OptionMarginModel::USBrokerSingleLegVolAdjusted,
                    option_type: OptionType::Put,
                    strike_price: dec!(100),
                    expiry_date: Some(20260101),
                    underlying_symbol: "UL".to_string(),
                    settlement_type: None,
                    settlement_price: None,
                    implied_volatility: Some(dec!(0.3)),
                    reference_volatility: Some(dec!(0.2)),
                },
            },
        );
        instruments.insert(
            "UL".to_string(),
            Instrument {
                core: InstrumentCore {
                    symbol: "UL".to_string(),
                    asset_type: AssetType::Stock,
                    market: None,
                    board: None,
                    multiplier: Decimal::ONE,
                    margin_ratio: Decimal::ONE,
                    tick_size: Decimal::new(1, 2),
                    lot_size: Decimal::from(100),
                    min_quantity: None,
                    quantity_step: None,
                    sellable_after_days: Some(1),
                    validation: ValidationFlags::default(),
                },
                kind: InstrumentKind::Stock {
                    expiry_date: None,
                },
            },
        );

        let order = create_test_order(
            "OPT_P",
            crate::model::OrderSide::Sell,
            crate::model::OrderType::Market,
            Decimal::from(2),
            None,
        );
        sim.on_order(order);

        let bar = create_test_bar(
            "OPT_P",
            Decimal::from(4),
            Decimal::from(4),
            Decimal::from(4),
            Decimal::from(4),
        );
        let event = Event::Bar(bar);

        let portfolio = crate::portfolio::Portfolio {
            cash: Decimal::from(6000),
            positions: HashMap::new().into(),
            available_positions: HashMap::new().into(),
        };
        let mut last_prices = HashMap::new();
        last_prices.insert("UL".to_string(), Decimal::from(95));
        let risk_manager = crate::risk::RiskManager::new();
        let trade_tracker = crate::analysis::TradeTracker::new();

        let china_config = crate::market::ChinaMarketConfig {
            stock: Some(crate::market::stock::StockConfig::default()),
            option: Some(crate::market::option::OptionConfig::default()),
            ..Default::default()
        };
        let market_config = crate::market::MarketConfig::China(china_config);
        let market_model = market_config.create_model();

        let ctx = crate::context::EngineContext {
            instruments: &instruments,
            portfolio: &portfolio,
            last_prices: &last_prices,
            trade_tracker: &trade_tracker,
            market_model: market_model.as_ref(),
            execution_policy_core: ExecutionPolicyCore::default(),
            bar_index: 0,
            current_time: 0,
            session: TradingSession::Continuous,
            active_orders: &[],
            risk_config: &risk_manager.config,
            timezone_name: None,
            timezone_offset: 0,
            trading_day: None,
            sessions: crate::context::SessionView::continuous(),
        };

        let events = sim.on_event(&event, &ctx);

        let reports: Vec<_> = events
            .iter()
            .filter_map(|e| {
                if let Event::ExecutionReport(order, trade) = e {
                    Some((order, trade))
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(reports.len(), 1);
        assert!(reports[0].1.is_none());
        assert_eq!(reports[0].0.status, OrderStatus::Rejected);
        assert!(
            reports[0]
                .0
                .reject_reason
                .contains("Insufficient margin at execution")
        );
    }

    #[test]
    fn test_short_option_fills_when_check_cash_disabled_despite_insufficient_margin() {
        // #280: with check_cash=false the account owner opts into overdrafting,
        // so the execution-time margin gate must not reject — the order fills in
        // full and cash/margin is allowed to go negative. Mirrors the rejection
        // test above but flips check_cash off.
        use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};
        use crate::model::{OptionMarginModel, OptionType};
        use rust_decimal_macros::dec;

        let mut sim = SimulatedExecutionClient::new();
        let mut instruments = HashMap::new();
        instruments.insert(
            "OPT_P".to_string(),
            Instrument {
                core: InstrumentCore {
                    symbol: "OPT_P".to_string(),
                    asset_type: AssetType::Option,
                    market: None,
                    board: None,
                    multiplier: dec!(100),
                    margin_ratio: dec!(0.2),
                    tick_size: dec!(0.01),
                    lot_size: Decimal::ONE,
                    min_quantity: None,
                    quantity_step: None,
                    sellable_after_days: Some(0),
                    validation: ValidationFlags::default(),
                },
                kind: InstrumentKind::Option {
                    option_margin_model: OptionMarginModel::USBrokerSingleLegVolAdjusted,
                    option_type: OptionType::Put,
                    strike_price: dec!(100),
                    expiry_date: Some(20260101),
                    underlying_symbol: "UL".to_string(),
                    settlement_type: None,
                    settlement_price: None,
                    implied_volatility: Some(dec!(0.3)),
                    reference_volatility: Some(dec!(0.2)),
                },
            },
        );
        instruments.insert(
            "UL".to_string(),
            Instrument {
                core: InstrumentCore {
                    symbol: "UL".to_string(),
                    asset_type: AssetType::Stock,
                    market: None,
                    board: None,
                    multiplier: Decimal::ONE,
                    margin_ratio: Decimal::ONE,
                    tick_size: Decimal::new(1, 2),
                    lot_size: Decimal::from(100),
                    min_quantity: None,
                    quantity_step: None,
                    sellable_after_days: Some(1),
                    validation: ValidationFlags::default(),
                },
                kind: InstrumentKind::Stock {
                    expiry_date: None,
                },
            },
        );

        let order = create_test_order(
            "OPT_P",
            crate::model::OrderSide::Sell,
            crate::model::OrderType::Market,
            Decimal::from(2),
            None,
        );
        sim.on_order(order);

        let bar = create_test_bar(
            "OPT_P",
            Decimal::from(4),
            Decimal::from(4),
            Decimal::from(4),
            Decimal::from(4),
        );
        let event = Event::Bar(bar);

        let portfolio = crate::portfolio::Portfolio {
            cash: Decimal::from(6000),
            positions: HashMap::new().into(),
            available_positions: HashMap::new().into(),
        };
        let mut last_prices = HashMap::new();
        last_prices.insert("UL".to_string(), Decimal::from(95));
        let mut risk_manager = crate::risk::RiskManager::new();
        risk_manager.config.check_cash = false;
        let trade_tracker = crate::analysis::TradeTracker::new();

        let china_config = crate::market::ChinaMarketConfig {
            stock: Some(crate::market::stock::StockConfig::default()),
            option: Some(crate::market::option::OptionConfig::default()),
            ..Default::default()
        };
        let market_config = crate::market::MarketConfig::China(china_config);
        let market_model = market_config.create_model();

        let ctx = crate::context::EngineContext {
            instruments: &instruments,
            portfolio: &portfolio,
            last_prices: &last_prices,
            trade_tracker: &trade_tracker,
            market_model: market_model.as_ref(),
            execution_policy_core: ExecutionPolicyCore::default(),
            bar_index: 0,
            current_time: 0,
            session: TradingSession::Continuous,
            active_orders: &[],
            risk_config: &risk_manager.config,
            timezone_name: None,
            timezone_offset: 0,
            trading_day: None,
            sessions: crate::context::SessionView::continuous(),
        };

        let events = sim.on_event(&event, &ctx);

        let reports: Vec<_> = events
            .iter()
            .filter_map(|e| {
                if let Event::ExecutionReport(order, trade) = e {
                    Some((order, trade))
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(reports.len(), 1);
        // Order fills in full (quantity 2), not rejected, not resized.
        let (_, trade) = &reports[0];
        let trade = trade.as_ref().expect("order should fill, not reject");
        assert_eq!(trade.quantity, Decimal::from(2));
        assert_eq!(trade.price, Decimal::from(4));
    }

    #[test]
    fn test_insufficient_margin_warning_includes_order_context() {
        let mut order = create_test_order(
            "OPT_P",
            crate::model::OrderSide::Sell,
            crate::model::OrderType::Market,
            Decimal::from(2),
            None,
        );
        order.owner_strategy_id = Some("alpha".to_string());

        let rendered = SimulatedExecutionClient::insufficient_margin_warning(
            &order,
            1_000_000_000,
            Decimal::from(7000),
            Decimal::from(6000),
        );

        assert!(rendered.contains("Rejected order due to insufficient margin during execution"));
        assert!(rendered.contains("\"phase\":\"execution\""));
        assert!(rendered.contains("\"symbol\":\"OPT_P\""));
        assert!(rendered.contains(&format!("\"order_id\":\"{}\"", order.id)));
        assert!(rendered.contains("\"strategy_id\":\"alpha\""));
        assert!(rendered.contains("\"slot\":\"alpha\""));
        assert!(rendered.contains("\"event_time_iso\":\"1970-01-01T00:00:01Z\""));
    }

    /// 以给定的本时间片品种时段跑一次 `on_event`(AAPL 开盘 100 的 bar)。
    fn on_event_in_session(
        sim: &mut SimulatedExecutionClient,
        session: Option<TradingSession>,
    ) -> Vec<Event> {
        let instruments = create_test_instruments();
        let event = Event::Bar(create_test_bar(
            "AAPL",
            Decimal::from(100),
            Decimal::from(105),
            Decimal::from(95),
            Decimal::from(102),
        ));
        let portfolio = crate::portfolio::Portfolio {
            cash: Decimal::from(100000),
            positions: HashMap::new().into(),
            available_positions: HashMap::new().into(),
        };
        let last_prices = HashMap::new();
        let risk_manager = crate::risk::RiskManager::new();
        let trade_tracker = crate::analysis::TradeTracker::new();
        let market_model = crate::market::MarketConfig::China(crate::market::ChinaMarketConfig {
            stock: Some(crate::market::stock::StockConfig::default()),
            ..Default::default()
        })
        .create_model();
        let mut slice = HashMap::new();
        if let Some(s) = session {
            slice.insert("AAPL".to_string(), s);
        }
        let ctx = crate::context::EngineContext {
            instruments: &instruments,
            portfolio: &portfolio,
            last_prices: &last_prices,
            trade_tracker: &trade_tracker,
            market_model: market_model.as_ref(),
            execution_policy_core: ExecutionPolicyCore::default(),
            bar_index: 0,
            current_time: 1000,
            session: TradingSession::Continuous,
            active_orders: &[],
            risk_config: &risk_manager.config,
            timezone_name: None,
            timezone_offset: 0,
            trading_day: None,
            sessions: crate::context::SessionView {
                slice: Some(&slice),
                resolver: None,
                instruments: Some(&instruments),
            },
        };
        sim.on_event(&event, &ctx)
    }

    fn fills(events: &[Event]) -> Vec<Decimal> {
        events
            .iter()
            .filter_map(|e| match e {
                Event::ExecutionReport(_, Some(trade)) => Some(trade.price),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn non_continuous_session_queues_order_until_continuous() {
        let mut sim = SimulatedExecutionClient::new();
        sim.on_order(create_test_order(
            "AAPL",
            crate::model::OrderSide::Buy,
            crate::model::OrderType::Market,
            Decimal::from(100),
            None,
        ));
        for session in [
            TradingSession::Break,
            TradingSession::ClosingAuction,
            TradingSession::OpeningAuction,
            TradingSession::PostClose,
        ] {
            let events = on_event_in_session(&mut sim, Some(session));
            assert!(events.is_empty(), "{session:?} 时段不应成交: {events:?}");
        }
        // 途经开盘竞价时段的 bar(收盘 102): 首个连续竞价事件上按竞价价统一成交
        let events = on_event_in_session(&mut sim, Some(TradingSession::Continuous));
        assert_eq!(fills(&events), vec![Decimal::from(102)]);
    }

    #[test]
    fn closed_session_event_does_not_expire_day_order() {
        let mut sim = SimulatedExecutionClient::new();
        let order = create_test_order(
            "AAPL",
            crate::model::OrderSide::Buy,
            crate::model::OrderType::Market,
            Decimal::from(100),
            None,
        );
        assert_eq!(order.time_in_force, TimeInForce::Day);
        sim.on_order(order);
        let events = on_event_in_session(&mut sim, Some(TradingSession::Closed));
        assert!(events.is_empty(), "闭市时段不作废 Day 单: {events:?}");
        // 仍在队列中, 下一连续竞价事件成交
        let events = on_event_in_session(&mut sim, None);
        assert_eq!(fills(&events), vec![Decimal::from(100)]);
    }

    fn day(d: u32) -> Option<chrono::NaiveDate> {
        chrono::NaiveDate::from_ymd_opt(2024, 1, d)
    }

    fn auction_bar(ts: i64, open: i64, close: i64) -> Event {
        let mut bar = create_test_bar(
            "AAPL",
            Decimal::from(open),
            Decimal::from(open.max(close)),
            Decimal::from(open.min(close)),
            Decimal::from(close),
        );
        bar.timestamp = ts;
        Event::Bar(bar)
    }

    fn market_buy_at(created_at: i64) -> Order {
        let mut order = create_test_order(
            "AAPL",
            crate::model::OrderSide::Buy,
            crate::model::OrderType::Market,
            Decimal::from(100),
            None,
        );
        order.created_at = created_at;
        order
    }

    /// 以给定时段与交易日跑 `on_event`(`finalize` 为真时改调 `finalize_closing_auctions`)。
    fn run_auction_step(
        sim: &mut SimulatedExecutionClient,
        event: &Event,
        session: TradingSession,
        trading_day: Option<chrono::NaiveDate>,
        finalize: bool,
    ) -> Vec<Event> {
        let instruments = create_test_instruments();
        let portfolio = crate::portfolio::Portfolio {
            cash: Decimal::from(100000),
            positions: HashMap::new().into(),
            available_positions: HashMap::new().into(),
        };
        let last_prices = HashMap::new();
        let risk_manager = crate::risk::RiskManager::new();
        let trade_tracker = crate::analysis::TradeTracker::new();
        let market_model = crate::market::MarketConfig::China(crate::market::ChinaMarketConfig {
            stock: Some(crate::market::stock::StockConfig::default()),
            ..Default::default()
        })
        .create_model();
        let mut slice = HashMap::new();
        slice.insert("AAPL".to_string(), session);
        let ctx = crate::context::EngineContext {
            instruments: &instruments,
            portfolio: &portfolio,
            last_prices: &last_prices,
            trade_tracker: &trade_tracker,
            market_model: market_model.as_ref(),
            execution_policy_core: ExecutionPolicyCore::default(),
            bar_index: 0,
            current_time: SimulatedExecutionClient::event_timestamp(event).unwrap_or(0),
            session,
            active_orders: &[],
            risk_config: &risk_manager.config,
            timezone_name: None,
            timezone_offset: 0,
            trading_day,
            sessions: crate::context::SessionView {
                slice: Some(&slice),
                resolver: None,
                instruments: Some(&instruments),
            },
        };
        if finalize {
            sim.finalize_closing_auctions(&ctx)
        } else {
            sim.on_event(event, &ctx)
        }
    }

    fn fill_points(events: &[Event]) -> Vec<(i64, Decimal)> {
        events
            .iter()
            .filter_map(|e| match e {
                Event::ExecutionReport(_, Some(trade)) => Some((trade.timestamp, trade.price)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn opening_auction_records_price_and_uncrosses_on_first_continuous_event() {
        let mut sim = SimulatedExecutionClient::new();
        sim.on_order(market_buy_at(500));
        // 竞价时段事件只记价(收盘价 50), 不成交
        let events = run_auction_step(
            &mut sim,
            &auction_bar(1000, 48, 50),
            TradingSession::OpeningAuction,
            day(2),
            false,
        );
        assert!(events.is_empty(), "竞价时段不成交: {events:?}");
        // 首个连续竞价事件(开盘 100)上按记录的竞价价 50 统一成交, 时间戳为该事件
        let events = run_auction_step(
            &mut sim,
            &auction_bar(2000, 100, 101),
            TradingSession::Continuous,
            day(2),
            false,
        );
        assert_eq!(fill_points(&events), vec![(2000, Decimal::from(50))]);
    }

    #[test]
    fn opening_auction_uncrosses_only_once_per_trading_day() {
        let mut sim = SimulatedExecutionClient::new();
        sim.on_order(market_buy_at(500));
        run_auction_step(
            &mut sim,
            &auction_bar(1000, 48, 50),
            TradingSession::OpeningAuction,
            day(2),
            false,
        );
        let events = run_auction_step(
            &mut sim,
            &auction_bar(2000, 100, 101),
            TradingSession::Continuous,
            day(2),
            false,
        );
        assert_eq!(fills(&events), vec![Decimal::from(50)]);
        // 同一交易日再来一段竞价时段行情(脏数据)与连续竞价事件: 不再统一撮合,
        // 新单按连续竞价事件的开盘价成交
        sim.on_order(market_buy_at(2500));
        run_auction_step(
            &mut sim,
            &auction_bar(3000, 58, 60),
            TradingSession::OpeningAuction,
            day(2),
            false,
        );
        let events = run_auction_step(
            &mut sim,
            &auction_bar(4000, 100, 101),
            TradingSession::Continuous,
            day(2),
            false,
        );
        assert_eq!(fills(&events), vec![Decimal::from(100)]);
    }

    #[test]
    fn auction_state_resets_when_trading_day_changes() {
        let mut sim = SimulatedExecutionClient::new();
        // 01-02 只有竞价时段行情(开盘竞价未结束)
        run_auction_step(
            &mut sim,
            &auction_bar(1000, 48, 50),
            TradingSession::OpeningAuction,
            day(2),
            false,
        );
        sim.on_order(market_buy_at(1500));
        // 01-03 的首个连续竞价事件: 昨天的竞价价不用于今天, 按本事件开盘价成交
        let events = run_auction_step(
            &mut sim,
            &auction_bar(2000, 100, 101),
            TradingSession::Continuous,
            day(3),
            false,
        );
        assert_eq!(fills(&events), vec![Decimal::from(100)]);
    }

    fn bar_with_volume(ts: i64, close: i64, volume: i64) -> Event {
        let mut event = auction_bar(ts, close, close);
        if let Event::Bar(ref mut b) = event {
            b.volume = Decimal::from(volume);
        }
        event
    }

    #[test]
    fn zero_volume_auction_event_keeps_recorded_volume() {
        let mut sim = SimulatedExecutionClient::new();
        sim.on_order(market_buy_at(500));
        let session = TradingSession::OpeningAuction;
        run_auction_step(
            &mut sim,
            &bar_with_volume(1000, 50, 1000),
            session,
            day(2),
            false,
        );
        // 末笔零量快照: 价格更新为 51, 量沿用 1000(否则合成事件零量按停牌不成交)
        run_auction_step(
            &mut sim,
            &bar_with_volume(1100, 51, 0),
            session,
            day(2),
            false,
        );
        let quote = sim.auctions["AAPL"].opening.expect("已记录竞价价");
        assert_eq!(
            (quote.price, quote.volume, quote.ts),
            (Decimal::from(51), Decimal::from(1000), 1100)
        );
        let events = run_auction_step(
            &mut sim,
            &auction_bar(2000, 100, 101),
            TradingSession::Continuous,
            day(2),
            false,
        );
        assert_eq!(fills(&events), vec![Decimal::from(51)]);
    }

    #[test]
    fn auction_hold_sets_price_only_when_none_recorded() {
        let mut sim = SimulatedExecutionClient::new();
        run_auction_step(
            &mut sim,
            &auction_bar(1000, 50, 50),
            TradingSession::OpeningAuction,
            day(2),
            false,
        );
        run_auction_step(
            &mut sim,
            &auction_bar(1100, 55, 55),
            TradingSession::AuctionHold,
            day(2),
            false,
        );
        let quote = sim.auctions["AAPL"].opening.expect("已记录竞价价");
        assert_eq!((quote.price, quote.ts), (Decimal::from(50), 1000));
        // 只见到 AuctionHold 行情时由它设定
        let mut sim = SimulatedExecutionClient::new();
        run_auction_step(
            &mut sim,
            &auction_bar(1100, 55, 55),
            TradingSession::AuctionHold,
            day(2),
            false,
        );
        let quote = sim.auctions["AAPL"].opening.expect("已记录竞价价");
        assert_eq!((quote.price, quote.ts), (Decimal::from(55), 1100));
    }

    #[test]
    fn opening_uncross_excludes_orders_placed_after_auction_price_known() {
        let mut sim = SimulatedExecutionClient::new();
        run_auction_step(
            &mut sim,
            &auction_bar(1000, 50, 50),
            TradingSession::OpeningAuction,
            day(2),
            false,
        );
        // 竞价价(1000 时刻)已知后下的单: 进入连续竞价, 按首个连续事件开盘价 100 成交
        sim.on_order(market_buy_at(1000));
        let events = run_auction_step(
            &mut sim,
            &auction_bar(2000, 100, 101),
            TradingSession::Continuous,
            day(2),
            false,
        );
        assert_eq!(fills(&events), vec![Decimal::from(100)]);
    }

    #[test]
    fn tick_fill_after_partial_fill_uses_weighted_average_price() {
        let mut sim = SimulatedExecutionClient::new();
        let mut order = market_buy_at(500);
        order.status = OrderStatus::PartiallyFilled;
        order.filled_quantity = Decimal::from(30);
        order.average_filled_price = Some(Decimal::from(10));
        let id = order.id.clone();
        sim.on_order(order);
        let tick = Event::Tick(crate::model::Tick {
            timestamp: 1000,
            price: Decimal::new(105, 1),
            volume: Decimal::from(1000),
            symbol: "AAPL".to_string(),
            book: Default::default(),
        });
        let events = run_auction_step(&mut sim, &tick, TradingSession::Continuous, day(2), false);
        let avg = events.iter().find_map(|e| match e {
            Event::ExecutionReport(o, Some(_)) if o.id == id => o.average_filled_price,
            _ => None,
        });
        // (30 x 10.0 + 70 x 10.5) / 100
        assert_eq!(avg, Some(Decimal::new(1035, 2)));
    }

    /// 两个同品种市价单, 第一个登记为在模拟 tick 上创建; 返回 (登记的, 未登记的) 订单号。
    fn two_lane_orders(sim: &mut SimulatedExecutionClient) -> (String, String) {
        let on_tick = market_buy_at(500);
        let on_bar = market_buy_at(500);
        let ids = (on_tick.id.clone(), on_bar.id.clone());
        sim.on_order(on_tick);
        sim.on_order(on_bar);
        sim.mark_created_on_sim_tick(&ids.0);
        ids
    }

    fn sim_tick_at(ts: i64) -> Event {
        Event::Tick(crate::model::Tick {
            timestamp: ts,
            price: Decimal::new(105, 1),
            volume: Decimal::from(1000),
            symbol: "AAPL".to_string(),
            book: Default::default(),
        })
    }

    fn filled_ids(events: &[Event]) -> Vec<String> {
        events
            .iter()
            .filter_map(|e| match e {
                Event::ExecutionReport(o, Some(_)) => Some(o.id.clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn simulated_tick_lane_only_matches_orders_created_on_ticks() {
        let mut sim = SimulatedExecutionClient::new();
        sim.set_simulated_ticks(true);
        let (on_tick, on_bar) = two_lane_orders(&mut sim);

        let tick = sim_tick_at(1000);
        let events = run_auction_step(&mut sim, &tick, TradingSession::Continuous, day(2), false);
        assert_eq!(filled_ids(&events), vec![on_tick.clone()]);

        let bar = auction_bar(2000, 10, 10);
        let events = run_auction_step(&mut sim, &bar, TradingSession::Continuous, day(2), false);
        assert_eq!(filled_ids(&events), vec![on_bar]);
        // 已结束的订单连同通道登记一并清理
        assert!(!sim.sim_tick_order_ids.contains(&on_tick));
    }

    #[test]
    fn lanes_are_inactive_when_switch_is_off() {
        let mut sim = SimulatedExecutionClient::new();
        let (on_tick, on_bar) = two_lane_orders(&mut sim);

        let tick = sim_tick_at(1000);
        let events = run_auction_step(&mut sim, &tick, TradingSession::Continuous, day(2), false);
        let mut ids = filled_ids(&events);
        ids.sort();
        let mut expected = vec![on_tick, on_bar];
        expected.sort();
        assert_eq!(ids, expected);
    }

    #[test]
    fn simulated_tick_does_not_end_opening_auction() {
        let mut sim = SimulatedExecutionClient::new();
        sim.set_simulated_ticks(true);
        sim.on_order(market_buy_at(500));
        run_auction_step(
            &mut sim,
            &auction_bar(1000, 48, 50),
            TradingSession::OpeningAuction,
            day(2),
            false,
        );
        // 首根连续竞价 K 线之前的模拟 tick: 不结束开盘竞价, K 线通道的单不成交
        let tick = sim_tick_at(1996);
        let events = run_auction_step(&mut sim, &tick, TradingSession::Continuous, day(2), false);
        assert!(events.is_empty(), "模拟 tick 不做统一撮合: {events:?}");
        // 与关闭开关时相同: 在 K 线上按竞价价 50 统一成交, 时间戳为 K 线
        let events = run_auction_step(
            &mut sim,
            &auction_bar(2000, 100, 101),
            TradingSession::Continuous,
            day(2),
            false,
        );
        assert_eq!(fill_points(&events), vec![(2000, Decimal::from(50))]);
    }

    #[test]
    fn closing_uncross_skips_orders_created_on_simulated_ticks() {
        let mut sim = SimulatedExecutionClient::new();
        sim.set_simulated_ticks(true);
        let (on_tick, on_bar) = two_lane_orders(&mut sim);
        run_auction_step(
            &mut sim,
            &auction_bar(1000, 69, 70),
            TradingSession::ClosingAuction,
            day(2),
            false,
        );
        let close = auction_bar(1500, 0, 0);
        let events = run_auction_step(&mut sim, &close, TradingSession::Closed, day(2), true);
        // 统一撮合属于 K 线通道: 只成交 K 线通道的单
        assert_eq!(filled_ids(&events), vec![on_bar]);
        assert!(sim.orders.contains_key(&on_tick));
    }

    #[test]
    fn finalize_closing_auctions_handles_only_todays_unfinished_auction() {
        let mut sim = SimulatedExecutionClient::new();
        sim.on_order(market_buy_at(500));
        // 收盘竞价时段行情(无解析器 → 判不出结束于本事件), 只记价 70
        let events = run_auction_step(
            &mut sim,
            &auction_bar(1000, 69, 70),
            TradingSession::ClosingAuction,
            day(2),
            false,
        );
        assert!(events.is_empty(), "收盘竞价期间不成交: {events:?}");
        // 别的交易日收尾: 不处理
        let close_next_day = auction_bar(9000, 0, 0);
        let events = run_auction_step(
            &mut sim,
            &close_next_day,
            TradingSession::Closed,
            day(3),
            true,
        );
        assert!(events.is_empty(), "非当日收盘竞价不收尾: {events:?}");
        // 当日收尾: 收盘时刻按最后一个收盘竞价价成交
        let close = auction_bar(1500, 0, 0);
        let events = run_auction_step(&mut sim, &close, TradingSession::Closed, day(2), true);
        assert_eq!(fill_points(&events), vec![(1500, Decimal::from(70))]);
        // 已完成: 再次收尾不重复撮合
        sim.on_order(market_buy_at(1200));
        let events = run_auction_step(&mut sim, &close, TradingSession::Closed, day(2), true);
        assert!(events.is_empty(), "收盘竞价只收尾一次: {events:?}");
    }

    #[test]
    fn test_ignored_unknown_cancel_warning_includes_order_id() {
        let rendered = SimulatedExecutionClient::ignored_unknown_cancel_warning("ghost-order");

        assert!(rendered.contains("Ignored cancel request for unknown order"));
        assert!(rendered.contains("\"phase\":\"execution\""));
        assert!(rendered.contains("\"order_id\":\"ghost-order\""));
    }

    #[test]
    fn test_ignored_non_cancellable_cancel_warning_includes_order_context() {
        let mut order = create_test_order(
            "AAPL",
            crate::model::OrderSide::Buy,
            crate::model::OrderType::Limit,
            Decimal::from(100),
            Some(Decimal::from(10)),
        );
        order.owner_strategy_id = Some("gamma".to_string());
        order.status = OrderStatus::Filled;
        order.updated_at = 3_000_000_000;

        let rendered = SimulatedExecutionClient::ignored_non_cancellable_cancel_warning(&order);

        assert!(
            rendered.contains(
                "Ignored cancel request because order is not cancellable in status Filled"
            )
        );
        assert!(rendered.contains("\"phase\":\"execution\""));
        assert!(rendered.contains("\"symbol\":\"AAPL\""));
        assert!(rendered.contains(&format!("\"order_id\":\"{}\"", order.id)));
        assert!(rendered.contains("\"strategy_id\":\"gamma\""));
        assert!(rendered.contains("\"slot\":\"gamma\""));
        assert!(rendered.contains("\"event_time_iso\":\"1970-01-01T00:00:03Z\""));
    }

    #[test]
    fn test_flush_run_summary_resets_deferred_counter() {
        // 同一个撮合客户端可跨多次 run() 复用: 汇总后计数清零, 下一次运行重新从首笔
        // 告警起算。
        let mut sim = SimulatedExecutionClient::new();
        sim.deferred_same_cycle_total = 5;
        sim.flush_run_summary();
        assert_eq!(sim.deferred_same_cycle_total, 0);
        assert!(
            SimulatedExecutionClient::deferred_same_cycle_summary(5)
                .starts_with("Deferred 5 same-cycle orders in this run")
        );
    }

    #[test]
    fn test_deferred_same_cycle_order_warning_includes_order_context() {
        let mut order = create_test_order(
            "MSFT",
            crate::model::OrderSide::Buy,
            crate::model::OrderType::Limit,
            Decimal::from(50),
            Some(Decimal::from(20)),
        );
        order.owner_strategy_id = Some("delta".to_string());

        let rendered =
            SimulatedExecutionClient::deferred_same_cycle_order_warning(&order, 4_000_000_000);

        assert!(rendered.contains(
            "Deferred same-cycle order until cross-symbol reduce-first orders finish in current slice"
        ));
        assert!(rendered.contains("\"phase\":\"execution\""));
        assert!(rendered.contains("\"symbol\":\"MSFT\""));
        assert!(rendered.contains(&format!("\"order_id\":\"{}\"", order.id)));
        assert!(rendered.contains("\"strategy_id\":\"delta\""));
        assert!(rendered.contains("\"slot\":\"delta\""));
        assert!(rendered.contains("\"event_time_iso\":\"1970-01-01T00:00:04Z\""));
    }

    /// 带一笔「此前已部分成交」的订单(1000 股, 已成交 300 股, 均价 90),
    /// 在 AAPL 开盘 100 的 bar 上跑一次撮合。
    fn run_after_prior_fill(
        side: crate::model::OrderSide,
        allow_resize: bool,
        cash: Decimal,
        position: Decimal,
        available: Decimal,
    ) -> (SimulatedExecutionClient, Vec<Event>) {
        let mut order = create_test_order(
            "AAPL",
            side,
            crate::model::OrderType::Market,
            Decimal::from(1000),
            None,
        );
        order.status = OrderStatus::PartiallyFilled;
        order.filled_quantity = Decimal::from(300);
        order.average_filled_price = Some(Decimal::from(90));
        order.commission = Decimal::from(5);
        order.allow_quantity_auto_resize = allow_resize;
        run_stock_order_at_100(order, cash, position, available)
    }

    fn run_stock_order_at_100(
        order: Order,
        cash: Decimal,
        position: Decimal,
        available: Decimal,
    ) -> (SimulatedExecutionClient, Vec<Event>) {
        let mut sim = SimulatedExecutionClient::new();
        let instruments = create_test_instruments();
        sim.on_order(order);

        let bar = create_test_bar(
            "AAPL",
            Decimal::from(100),
            Decimal::from(100),
            Decimal::from(100),
            Decimal::from(100),
        );
        let mut positions = HashMap::new();
        let mut available_positions = HashMap::new();
        if position > Decimal::ZERO {
            positions.insert("AAPL".to_string(), position);
            available_positions.insert("AAPL".to_string(), available);
        }
        let portfolio = crate::portfolio::Portfolio {
            cash,
            positions: positions.into(),
            available_positions: available_positions.into(),
        };
        let last_prices = HashMap::new();
        let risk_manager = crate::risk::RiskManager::new();
        let trade_tracker = crate::analysis::TradeTracker::new();
        let market_model = crate::market::MarketConfig::China(crate::market::ChinaMarketConfig {
            stock: Some(crate::market::stock::StockConfig::default()),
            ..Default::default()
        })
        .create_model();
        let ctx = crate::context::EngineContext {
            instruments: &instruments,
            portfolio: &portfolio,
            last_prices: &last_prices,
            trade_tracker: &trade_tracker,
            market_model: market_model.as_ref(),
            execution_policy_core: ExecutionPolicyCore::default(),
            bar_index: 0,
            current_time: 0,
            session: TradingSession::Continuous,
            active_orders: &[],
            risk_config: &risk_manager.config,
            timezone_name: None,
            timezone_offset: 0,
            trading_day: None,
            sessions: crate::context::SessionView::continuous(),
        };
        let events = sim.on_event(&Event::Bar(bar), &ctx);
        (sim, events)
    }

    fn single_report(events: &[Event]) -> (&Order, Option<&crate::model::Trade>) {
        assert_eq!(events.len(), 1, "expected exactly one report: {events:?}");
        match &events[0] {
            Event::ExecutionReport(order, trade) => (order, trade.as_ref()),
            other => panic!("unexpected event {other:?}"),
        }
    }

    #[test]
    fn test_margin_reject_after_partial_fill_keeps_filled_quantity() {
        // 剩余 700 股 @100 需 70000, 只有 50000: 剩余部分被拒,
        // 但此前已成交的 300 股(均价 90)必须保留, 状态为撤销而非拒单。
        let (sim, events) = run_after_prior_fill(
            crate::model::OrderSide::Buy,
            false,
            Decimal::from(50000),
            Decimal::ZERO,
            Decimal::ZERO,
        );
        let (order, trade) = single_report(&events);
        assert!(trade.is_none());
        assert_eq!(order.status, OrderStatus::Cancelled);
        assert_eq!(order.filled_quantity, Decimal::from(300));
        assert_eq!(order.average_filled_price, Some(Decimal::from(90)));
        assert_eq!(order.commission, Decimal::from(5));
        assert!(
            order
                .reject_reason
                .contains("Insufficient margin at execution")
        );
        assert!(sim.orders.is_empty());
    }

    #[test]
    fn test_position_reject_after_partial_fill_keeps_filled_quantity() {
        // 剩余 700 股要卖, 可用只有 200: 同上, 保留已成交的 300 股。
        let (sim, events) = run_after_prior_fill(
            crate::model::OrderSide::Sell,
            false,
            Decimal::from(50000),
            Decimal::from(700),
            Decimal::from(200),
        );
        let (order, trade) = single_report(&events);
        assert!(trade.is_none());
        assert_eq!(order.status, OrderStatus::Cancelled);
        assert_eq!(order.filled_quantity, Decimal::from(300));
        assert_eq!(order.average_filled_price, Some(Decimal::from(90)));
        assert!(
            order
                .reject_reason
                .contains("Insufficient available position")
        );
        assert!(sim.orders.is_empty());
    }

    #[test]
    fn test_terminal_order_in_queue_is_skipped_and_dropped() {
        // 队列里已终结的订单(同一次撮合里前一个事件刚成交/被撤、尚未清理)不能再撮合:
        // 没有回报, 调用结束后被清出队列。
        for status in [
            OrderStatus::Cancelled,
            OrderStatus::Filled,
            OrderStatus::Rejected,
            OrderStatus::Expired,
        ] {
            let mut order = create_test_order(
                "AAPL",
                crate::model::OrderSide::Buy,
                crate::model::OrderType::Market,
                Decimal::from(100),
                None,
            );
            order.status = status;
            let (sim, events) =
                run_stock_order_at_100(order, Decimal::from(50000), Decimal::ZERO, Decimal::ZERO);
            assert!(events.is_empty(), "{status:?}: {events:?}");
            assert!(sim.orders.is_empty(), "{status:?}");
            assert!(sim.order_queue.is_empty(), "{status:?}");
        }
    }

    #[test]
    fn test_symbol_index_isolates_pending_orders() {
        // 按品种索引后, 某一品种的行情事件只撮合它自己的在途订单; 别的品种订单
        // 原样留在队列与索引里。成交清理后索引同步收缩。
        let mut sim = SimulatedExecutionClient::new();
        let instruments = create_two_stock_instruments();
        let aapl = create_test_order(
            "AAPL",
            crate::model::OrderSide::Buy,
            crate::model::OrderType::Market,
            Decimal::from(100),
            None,
        );
        let msft = create_test_order(
            "MSFT",
            crate::model::OrderSide::Buy,
            crate::model::OrderType::Market,
            Decimal::from(100),
            None,
        );
        let aapl_id = aapl.id.clone();
        let msft_id = msft.id.clone();
        sim.on_order(aapl);
        sim.on_order(msft);
        assert_eq!(sim.symbol_orders.get("AAPL"), Some(&vec![aapl_id.clone()]));
        assert_eq!(sim.symbol_orders.get("MSFT"), Some(&vec![msft_id.clone()]));

        let portfolio = crate::portfolio::Portfolio {
            cash: Decimal::from(100000),
            positions: HashMap::new().into(),
            available_positions: HashMap::new().into(),
        };
        let last_prices = HashMap::new();
        let risk_manager = crate::risk::RiskManager::new();
        let trade_tracker = crate::analysis::TradeTracker::new();
        let market_model = crate::market::MarketConfig::China(crate::market::ChinaMarketConfig {
            stock: Some(crate::market::stock::StockConfig::default()),
            ..Default::default()
        })
        .create_model();
        let ctx = crate::context::EngineContext {
            instruments: &instruments,
            portfolio: &portfolio,
            last_prices: &last_prices,
            trade_tracker: &trade_tracker,
            market_model: market_model.as_ref(),
            execution_policy_core: ExecutionPolicyCore::default(),
            bar_index: 0,
            current_time: 0,
            session: TradingSession::Continuous,
            active_orders: &[],
            risk_config: &risk_manager.config,
            timezone_name: None,
            timezone_offset: 0,
            trading_day: None,
            sessions: crate::context::SessionView::continuous(),
        };

        // MSFT 的行情只成交 MSFT
        let msft_bar = create_test_bar(
            "MSFT",
            Decimal::from(100),
            Decimal::from(100),
            Decimal::from(100),
            Decimal::from(100),
        );
        let events = sim.on_event(&Event::Bar(msft_bar), &ctx);
        assert_eq!(events.len(), 1, "{events:?}");
        match &events[0] {
            Event::ExecutionReport(order, Some(trade)) => {
                assert_eq!(order.symbol, "MSFT");
                assert_eq!(trade.symbol, "MSFT");
            }
            other => panic!("unexpected event {other:?}"),
        }
        assert!(sim.orders.contains_key(&aapl_id));
        assert!(!sim.orders.contains_key(&msft_id));
        assert_eq!(sim.order_queue, vec![aapl_id.clone()]);
        assert!(sim.symbol_orders.get("MSFT").is_none());
        assert_eq!(sim.symbol_orders.get("AAPL"), Some(&vec![aapl_id.clone()]));

        // 随后 AAPL 的行情成交 AAPL, 索引与队列一起清空
        let aapl_bar = create_test_bar(
            "AAPL",
            Decimal::from(100),
            Decimal::from(100),
            Decimal::from(100),
            Decimal::from(100),
        );
        let events = sim.on_event(&Event::Bar(aapl_bar), &ctx);
        assert_eq!(events.len(), 1, "{events:?}");
        match &events[0] {
            Event::ExecutionReport(order, Some(trade)) => {
                assert_eq!(order.symbol, "AAPL");
                assert_eq!(trade.symbol, "AAPL");
            }
            other => panic!("unexpected event {other:?}"),
        }
        assert!(sim.orders.is_empty());
        assert!(sim.order_queue.is_empty());
        assert!(sim.symbol_orders.is_empty());
    }

    #[test]
    fn test_timer_event_scans_all_symbols() {
        // 定时器没有品种, 仍须遍历全部在途订单: 两个品种的市价单都在定时器上成交。
        let mut sim = SimulatedExecutionClient::new();
        let instruments = create_two_stock_instruments();
        let aapl = create_test_order(
            "AAPL",
            crate::model::OrderSide::Buy,
            crate::model::OrderType::Market,
            Decimal::from(100),
            None,
        );
        let msft = create_test_order(
            "MSFT",
            crate::model::OrderSide::Buy,
            crate::model::OrderType::Market,
            Decimal::from(100),
            None,
        );
        sim.on_order(aapl);
        sim.on_order(msft);

        let portfolio = crate::portfolio::Portfolio {
            cash: Decimal::from(1000000),
            positions: HashMap::new().into(),
            available_positions: HashMap::new().into(),
        };
        let mut last_prices = HashMap::new();
        last_prices.insert("AAPL".to_string(), Decimal::from(100));
        last_prices.insert("MSFT".to_string(), Decimal::from(200));
        let risk_manager = crate::risk::RiskManager::new();
        let trade_tracker = crate::analysis::TradeTracker::new();
        let market_model = crate::market::MarketConfig::China(crate::market::ChinaMarketConfig {
            stock: Some(crate::market::stock::StockConfig::default()),
            ..Default::default()
        })
        .create_model();
        let ctx = crate::context::EngineContext {
            instruments: &instruments,
            portfolio: &portfolio,
            last_prices: &last_prices,
            trade_tracker: &trade_tracker,
            market_model: market_model.as_ref(),
            execution_policy_core: ExecutionPolicyCore {
                price_basis: PriceBasis::Close,
                bar_offset: 0,
                temporal: TemporalPolicy::SameCycle,
            },
            bar_index: 0,
            current_time: 0,
            session: TradingSession::Continuous,
            active_orders: &[],
            risk_config: &risk_manager.config,
            timezone_name: None,
            timezone_offset: 0,
            trading_day: None,
            sessions: crate::context::SessionView::continuous(),
        };
        let timer = crate::model::Timer {
            timestamp: 0,
            payload: String::new(),
            owner: None,
        };
        let events = sim.on_event(&Event::Timer(timer), &ctx);
        let filled_symbols: Vec<String> = events
            .iter()
            .filter_map(|e| match e {
                Event::ExecutionReport(order, Some(_)) => Some(order.symbol.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(filled_symbols, vec!["AAPL".to_string(), "MSFT".to_string()]);
        assert!(sim.orders.is_empty());
        assert!(sim.order_queue.is_empty());
        assert!(sim.symbol_orders.is_empty());
    }

    #[test]
    fn test_sell_within_available_position_fills() {
        // 可用持仓够卖: 成交。撮合里的可用持仓镜像是首笔成交出现时才从组合复制的,
        // 没复制到的话这里会被当成可用为 0 而拒单。
        let order = create_test_order(
            "AAPL",
            crate::model::OrderSide::Sell,
            crate::model::OrderType::Market,
            Decimal::from(100),
            None,
        );
        let (_, events) = run_stock_order_at_100(
            order,
            Decimal::from(50000),
            Decimal::from(100),
            Decimal::from(100),
        );
        let (order, trade) = single_report(&events);
        assert_eq!(order.status, OrderStatus::Filled);
        assert_eq!(
            trade.map(|t| t.quantity),
            Some(Decimal::from(100)),
            "reject_reason={}",
            order.reject_reason
        );
    }

    #[test]
    fn test_margin_reject_without_prior_fill_stays_rejected() {
        let order = create_test_order(
            "AAPL",
            crate::model::OrderSide::Buy,
            crate::model::OrderType::Market,
            Decimal::from(1000),
            None,
        );
        let (_, events) =
            run_stock_order_at_100(order, Decimal::from(50000), Decimal::ZERO, Decimal::ZERO);
        let (order, trade) = single_report(&events);
        assert!(trade.is_none());
        assert_eq!(order.status, OrderStatus::Rejected);
        assert_eq!(order.filled_quantity, Decimal::ZERO);
        assert_eq!(order.average_filled_price, None);
    }

    #[test]
    fn test_resize_after_partial_fill_reports_consistent_order() {
        // 剩余 700 股只买得起 400 股: 订单数量收为 300 + 400, 成交量与成交记录一致。
        let (sim, events) = run_after_prior_fill(
            crate::model::OrderSide::Buy,
            true,
            Decimal::from(50000),
            Decimal::ZERO,
            Decimal::ZERO,
        );
        let (order, trade) = single_report(&events);
        let trade = trade.expect("resized order should still fill");
        assert_eq!(trade.quantity, Decimal::from(400));
        assert_eq!(order.status, OrderStatus::Filled);
        assert_eq!(order.quantity, Decimal::from(700));
        assert_eq!(order.filled_quantity, Decimal::from(700));
        let expected_avg = (Decimal::from(300) * Decimal::from(90)
            + Decimal::from(400) * Decimal::from(100))
            / Decimal::from(700);
        assert_eq!(order.average_filled_price, Some(expected_avg));
        assert!(sim.orders.is_empty());
    }

    #[test]
    fn test_resize_to_zero_after_partial_fill_reports_cancel() {
        // 一手都买不起: 不能静默丢掉回报(订单会从执行端消失, 订单管理器却永远收不到终态)。
        let (sim, events) = run_after_prior_fill(
            crate::model::OrderSide::Buy,
            true,
            Decimal::from(50),
            Decimal::ZERO,
            Decimal::ZERO,
        );
        let (order, trade) = single_report(&events);
        assert!(trade.is_none());
        assert_eq!(order.status, OrderStatus::Cancelled);
        assert_eq!(order.filled_quantity, Decimal::from(300));
        assert_eq!(order.average_filled_price, Some(Decimal::from(90)));
        assert!(
            order
                .reject_reason
                .contains("Insufficient margin at execution")
        );
        assert!(sim.orders.is_empty());
    }

    /// 1000 股的卖出单, 标成 bracket 止损子单或普通卖单。
    fn sell_1000(bracket_exit: bool) -> Order {
        let mut order = create_test_order(
            "AAPL",
            crate::model::OrderSide::Sell,
            crate::model::OrderType::Market,
            Decimal::from(1000),
            None,
        );
        if bracket_exit {
            order.parent_order_id = Some("entry".to_string());
            order.graph_id = Some("bracket-entry".to_string());
            order.order_role = crate::model::OrderRole::StopLoss;
        }
        order
    }

    #[test]
    fn test_bracket_exit_fill_is_capped_at_position() {
        // 持仓 400(可卖 400)、子单 1000: 按持仓成交 400, 订单数量收为 400; 普通卖单
        // 照旧整单被拒。
        let (sim, events) = run_stock_order_at_100(
            sell_1000(true),
            Decimal::from(50000),
            Decimal::from(400),
            Decimal::from(400),
        );
        let (order, trade) = single_report(&events);
        assert_eq!(trade.map(|t| t.quantity), Some(Decimal::from(400)));
        assert_eq!(order.status, OrderStatus::Filled);
        assert_eq!(order.quantity, Decimal::from(400));
        assert_eq!(order.filled_quantity, Decimal::from(400));
        assert_eq!(order.average_filled_price, Some(Decimal::from(100)));
        assert!(sim.orders.is_empty());

        let (_, events) = run_stock_order_at_100(
            sell_1000(false),
            Decimal::from(50000),
            Decimal::from(400),
            Decimal::from(400),
        );
        let (order, trade) = single_report(&events);
        assert!(trade.is_none());
        assert_eq!(order.status, OrderStatus::Rejected);
    }

    #[test]
    fn test_bracket_exit_without_position_is_cancelled_not_filled() {
        // 已无持仓可平: 撤销、不成交, 原因写明持仓已了结。
        let (sim, events) = run_stock_order_at_100(
            sell_1000(true),
            Decimal::from(50000),
            Decimal::ZERO,
            Decimal::ZERO,
        );
        let (order, trade) = single_report(&events);
        assert!(trade.is_none());
        assert_eq!(order.status, OrderStatus::Cancelled);
        assert_eq!(order.filled_quantity, Decimal::ZERO);
        assert_eq!(order.reject_reason, crate::model::BRACKET_EXIT_POSITION_CLOSED);
        assert!(sim.orders.is_empty());
    }

    #[test]
    fn test_bracket_exit_t1_unavailable_position_stays_working() {
        // 总持仓 1000 但当日可卖 0(T+1): 不成交、不拒单, 订单按撮合前的状态继续挂着;
        // 普通卖单照旧被拒。
        let (sim, events) = run_stock_order_at_100(
            sell_1000(true),
            Decimal::from(50000),
            Decimal::from(1000),
            Decimal::ZERO,
        );
        assert!(events.is_empty());
        assert_eq!(sim.orders.len(), 1);
        let order = sim.orders.values().next().expect("订单仍在簿上");
        assert_eq!(order.status, OrderStatus::Submitted);
        assert_eq!(order.filled_quantity, Decimal::ZERO);

        let (_, events) = run_stock_order_at_100(
            sell_1000(false),
            Decimal::from(50000),
            Decimal::from(1000),
            Decimal::ZERO,
        );
        let (order, trade) = single_report(&events);
        assert!(trade.is_none());
        assert_eq!(order.status, OrderStatus::Rejected);
        assert!(
            order
                .reject_reason
                .contains("Insufficient available position")
        );
    }

    /// 在 `symbol` 的一根 bar 上撮合 `quantity` 手、限价 `price` 的买单,
    /// 已启用 strict 口径的涨跌停拦截。
    fn run_limit_buy_on_bar(
        symbol: &str,
        quantity: Decimal,
        instruments: &HashMap<String, Instrument>,
        bar: Bar,
        price: Decimal,
    ) -> (SimulatedExecutionClient, Vec<Event>) {
        let mut sim = SimulatedExecutionClient::new();
        sim.set_stock_price_limit_options(true, "strict", "limit_up", "limit_down");
        let order = create_test_order(
            symbol,
            crate::model::OrderSide::Buy,
            crate::model::OrderType::Limit,
            quantity,
            Some(price),
        );
        sim.on_order(order);

        let portfolio = crate::portfolio::Portfolio {
            cash: Decimal::from(100_000),
            positions: HashMap::new().into(),
            available_positions: HashMap::new().into(),
        };
        let last_prices = HashMap::new();
        let risk_manager = crate::risk::RiskManager::new();
        let trade_tracker = crate::analysis::TradeTracker::new();
        let market_model = crate::market::MarketConfig::China(crate::market::ChinaMarketConfig {
            stock: Some(crate::market::stock::StockConfig::default()),
            futures: Some(crate::market::futures::FuturesConfig::default()),
            ..Default::default()
        })
        .create_model();
        let ctx = crate::context::EngineContext {
            instruments,
            portfolio: &portfolio,
            last_prices: &last_prices,
            trade_tracker: &trade_tracker,
            market_model: market_model.as_ref(),
            execution_policy_core: ExecutionPolicyCore::default(),
            bar_index: 0,
            current_time: 0,
            session: TradingSession::Continuous,
            active_orders: &[],
            risk_config: &risk_manager.config,
            timezone_name: None,
            timezone_offset: 0,
            trading_day: None,
            sessions: crate::context::SessionView::continuous(),
        };
        let events = sim.on_event(&Event::Bar(bar), &ctx);
        (sim, events)
    }

    #[test]
    fn test_price_limit_requires_instrument_validation_flag() {
        // 涨跌停拦截只在品种级 validation.price_limit 为真时生效: 同一根一字涨停
        // bar 上, 开关开着买单不成交, 关掉则正常成交。
        use rust_decimal_macros::dec;

        let mut bar = create_test_bar("600000.SH", dec!(11.0), dec!(11.0), dec!(11.0), dec!(11.0));
        bar.extra.insert("limit_up".to_string(), 11.0);
        bar.extra.insert("limit_down".to_string(), 9.0);

        let mut blocked = crate::model::instrument::test_support::stock("600000.SH");
        blocked.core.validation.price_limit = true;
        let mut blocked_instruments = HashMap::new();
        blocked_instruments.insert("600000.SH".to_string(), blocked);
        let (sim, events) = run_limit_buy_on_bar(
            "600000.SH",
            Decimal::from(100),
            &blocked_instruments,
            bar.clone(),
            dec!(11.0),
        );
        assert!(events.is_empty(), "{events:?}");
        let order = sim.orders.values().next().expect("被板拦住, 订单应仍挂着");
        assert_ne!(order.status, OrderStatus::Filled);
        assert_eq!(order.status, OrderStatus::Submitted);
        assert_eq!(order.filled_quantity, Decimal::ZERO);

        let mut relaxed = crate::model::instrument::test_support::stock("600000.SH");
        relaxed.core.validation.price_limit = false;
        let mut relaxed_instruments = HashMap::new();
        relaxed_instruments.insert("600000.SH".to_string(), relaxed);
        let (sim, events) = run_limit_buy_on_bar(
            "600000.SH",
            Decimal::from(100),
            &relaxed_instruments,
            bar,
            dec!(11.0),
        );
        let (order, trade) = single_report(&events);
        assert_eq!(order.status, OrderStatus::Filled);
        assert_eq!(trade.map(|t| t.quantity), Some(Decimal::from(100)));
        assert!(sim.orders.is_empty());
    }

    #[test]
    fn test_price_limit_applies_to_futures() {
        // 期货与股票/基金同口径: 品种级 validation.price_limit 为真且 bar 带涨跌停
        // 列时, 一字涨停价上的限价买单不成交; 关掉开关则正常成交。
        use rust_decimal_macros::dec;

        let mut bar = create_test_bar(
            "RB2310",
            dec!(3500.0),
            dec!(3500.0),
            dec!(3500.0),
            dec!(3500.0),
        );
        bar.extra.insert("limit_up".to_string(), 3500.0);
        bar.extra.insert("limit_down".to_string(), 3000.0);

        let futures = crate::model::instrument::test_support::futures("RB2310");
        let mut blocked_instruments = HashMap::new();
        blocked_instruments.insert("RB2310".to_string(), futures);
        let (sim, events) = run_limit_buy_on_bar(
            "RB2310",
            Decimal::from(10),
            &blocked_instruments,
            bar.clone(),
            dec!(3500.0),
        );
        assert!(events.is_empty(), "{events:?}");
        let order = sim.orders.values().next().expect("被板拦住, 订单应仍挂着");
        assert_ne!(order.status, OrderStatus::Filled);
        assert_eq!(order.status, OrderStatus::Submitted);

        let mut relaxed = crate::model::instrument::test_support::futures("RB2310");
        relaxed.core.validation.price_limit = false;
        let mut relaxed_instruments = HashMap::new();
        relaxed_instruments.insert("RB2310".to_string(), relaxed);
        let (sim, events) = run_limit_buy_on_bar(
            "RB2310",
            Decimal::from(10),
            &relaxed_instruments,
            bar,
            dec!(3500.0),
        );
        let (order, trade) = single_report(&events);
        assert_eq!(order.status, OrderStatus::Filled);
        assert_eq!(trade.map(|t| t.quantity), Some(Decimal::from(10)));
        assert!(sim.orders.is_empty());
    }
}
