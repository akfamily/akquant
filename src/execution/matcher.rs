use crate::event::Event;
use crate::execution::slippage::SlippageModel;
use crate::model::{ExecutionPolicyCore, Instrument, Order};
use rust_decimal::Decimal;

/// 涨跌停撮合模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PriceLimitMode {
    /// 触板即拦: 买盘成交价达到涨停价(或卖盘达到跌停价)时本根 bar 不成交。
    /// 与 RQAlpha 的 `price_limit` 口径一致, 是缺省模式。
    Strict,
    /// 一字板才拦: 只有整根 bar 贴在板上(买盘: 最低价仍在涨停; 卖盘: 最高价
    /// 仍在跌停)才不成交; bar 内有脱离板的价格即视为可以成交。
    OneWord,
}

/// 本根 bar 的涨跌停价, 来自 `Bar.extra` 里的数值列(缺列即不拦该方向)。
#[derive(Debug, Clone, Copy)]
pub struct PriceLimitSpec {
    pub mode: PriceLimitMode,
    pub limit_up: Option<Decimal>,
    pub limit_down: Option<Decimal>,
}

/// 撮合上下文
pub struct MatchContext<'a> {
    pub event: &'a Event,
    pub instrument: &'a Instrument,
    pub execution_policy_core: ExecutionPolicyCore,
    pub slippage: &'a dyn SlippageModel,
    pub volume_limit_pct: Decimal,
    /// 这根 bar 上该品种已被先撮合的委托用掉的成交量。量限是整根 bar 共用的:
    /// 本笔最多成交 `成交量 × 比例 − 已用量`。
    pub volume_used: Decimal,
    /// 不做成交量检查(停牌判断与成交量限制都跳过)。集合竞价统一撮合的合成事件:
    /// 竞价价来自 tick(tick 撮合本就不看成交量), 或竞价期行情成交量全为 0。
    pub ignore_volume: bool,
    pub bar_index: usize,
    pub last_price: Option<Decimal>,
    /// 当前事件是模拟 tick(simulate_ticks): 挂着的限价单被越过时按限价成交,
    /// 不按 tick 价给价格改善(相邻模拟 tick 之间的价格路径视为连续)。
    pub simulated_ticks: bool,
    /// 本根 bar 的涨跌停价。仅 `Event::Bar` 且启用了 `ChinaStockConfig`
    /// 的涨跌停拦截时才有值; tick / 定时器事件及未提供涨跌停列的数据为 `None`。
    pub price_limit: Option<PriceLimitSpec>,
    /// bar 撮合时把含滑点的成交价钳在当根 `[最低价, 最高价]` 内(滑点不产生当根
    /// 没出现过的价格)。只作用于 `Event::Bar`。
    pub clamp_slippage_to_bar: bool,
    /// 滑点后的成交价按标的 `tick_size` 向不利方向取整(买向上、卖向下),
    /// 取整后再校验委托限价、涨跌停与 bar 高低边界。
    pub round_fill_price: bool,
    /// 本事件上该标的处于不可交易状态(执行时按 state_provider 复核):
    /// 本根 bar 不成交, 订单保留并按原 TIF 处理。
    pub trade_state_blocked: bool,
}

/// 撮合器接口
pub trait ExecutionMatcher: Send + Sync {
    fn match_order(&self, order: &mut Order, ctx: &MatchContext) -> Option<Event>;
}
