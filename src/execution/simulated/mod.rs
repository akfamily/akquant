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
#[cfg(feature = "python")]
use pyo3::prelude::*;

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
    /// 集合竞价行情成交量为 0 时严格不成交(bar 来源且明确零量时不统一撮合)。
    strict_zero_volume_auction: bool,
    /// 滑点后的成交价按标的 tick_size 向不利方向取整。
    round_fill_price: bool,
    /// 按品种覆盖: 滑点后成交价是否按 tick_size 向不利方向取整。
    round_fill_price_overrides: HashMap<String, bool>,
    /// 按品种覆盖: 成交量限制比例(0 = 不限制)。
    volume_limit_overrides: HashMap<String, Decimal>,
    /// 执行时不可交易的 `标的 → bar 时间戳(ns)` 集合(仅 bar 事件): 命中时
    /// 该根 bar 不撮合该标的的在途订单。
    execution_trade_state_blocks: HashMap<String, HashSet<i64>>,
    /// 执行时交易状态复核回调(实盘 paper): 按 bar 的 `(symbol, timestamp_ns)` 现查,
    /// 返回真表示该根 bar 不可交易。未设置时只用上面的静态表(回测预解析结果)。
    #[cfg(feature = "python")]
    execution_trade_state_check_callback: Option<Py<PyAny>>,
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
        matchers.insert(AssetType::Stock, Box::new(stock::StockMatcher));
        matchers.insert(AssetType::Fund, Box::new(stock::StockMatcher)); // Fund uses StockMatcher
        matchers.insert(AssetType::Futures, Box::new(futures::FuturesMatcher));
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
            strict_zero_volume_auction: false,
            round_fill_price: false,
            round_fill_price_overrides: HashMap::new(),
            volume_limit_overrides: HashMap::new(),
            execution_trade_state_blocks: HashMap::new(),
            #[cfg(feature = "python")]
            execution_trade_state_check_callback: None,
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

mod auction;
mod executor;
mod matching;
mod routing;

#[cfg(test)]
mod tests;
