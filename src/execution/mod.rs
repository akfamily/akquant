pub mod common;
pub mod crypto;
pub mod forex;
pub mod futures;
pub mod matcher;
pub mod option;
#[cfg(feature = "python")]
pub mod python;
pub mod realtime;
pub mod simulated;
pub mod slippage;
pub mod stock;
pub mod validation;

pub use common::CommonMatcher;
pub use matcher::ExecutionMatcher;
#[cfg(feature = "python")]
pub use python::PyExecutionMatcher;
pub use realtime::RealtimeExecutionClient;
pub use simulated::SimulatedExecutionClient;
pub use slippage::{FixedSlippage, PercentSlippage, SlippageModel, TickSlippage, ZeroSlippage};

use crate::context::EngineContext;
use crate::event::Event;
use crate::model::Order;
#[cfg(feature = "python")]
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};

/// 交易执行接口 (Execution Client Trait)
pub trait ExecutionClient: Send + Sync {
    /// 接收新订单
    fn on_order(&mut self, order: Order);

    /// 撮合器是否已登记该订单。续跑时用它找出尚未登记的在途订单;
    /// 不在本地撮合的客户端(实盘)默认视为已知, 不重复登记。
    fn knows_order(&self, _order_id: &str) -> bool {
        true
    }

    /// 登记: 该订单是在 tick/定时器回调里下的(不是在 bar 回调里)。同一时刻、
    /// 同品种的带区间 bar 不撮合它(区间 OHLC 早于下单时刻)。须在 `on_order` 之后调用;
    /// 不在本地撮合的客户端(实盘)无需处理。
    fn mark_created_off_bar(&mut self, _order_id: &str) {}

    /// 回测用 K 线模拟 tick 的开关(见 `Engine.simulate_ticks`)。
    fn set_simulated_ticks(&mut self, _enabled: bool) {}

    /// 该订单是在模拟 tick 上创建的: 只由模拟 tick 撮合, 不由 K 线撮合。
    /// 须在 `on_order` 之后调用。
    fn mark_created_on_sim_tick(&mut self, _order_id: &str) {}

    /// 取消订单请求
    fn on_cancel(&mut self, order_id: &str);

    /// 处理市场事件并返回执行报告
    fn on_event(&mut self, event: &Event, ctx: &EngineContext) -> Vec<Event>;

    /// 一次 `Engine::run()` 结束时调用: 输出本次运行攒下的汇总日志并清零计数。
    fn flush_run_summary(&mut self) {}

    /// 在一个时间片结束时补充处理延迟的 same-cycle 订单。
    fn finalize_timestamp(&mut self, _events: &[Event], _ctx: &EngineContext) -> Vec<Event> {
        Vec::new()
    }

    /// 日终结算前收尾当日未完成的收盘集合竞价(缺收盘时刻行情时按最后一个
    /// 收盘竞价事件的价格统一撮合)。
    fn finalize_closing_auctions(&mut self, _ctx: &EngineContext) -> Vec<Event> {
        Vec::new()
    }

    /// 设置滑点模型 (仅回测有效)
    fn set_slippage_model(&mut self, _model: Box<dyn SlippageModel>) {}

    /// 设置成交量限制 (仅回测有效)
    fn set_volume_limit(&mut self, _limit: f64) {}

    /// 注册自定义撮合器 (仅回测有效)
    fn register_matcher(
        &mut self,
        _asset_type: crate::model::AssetType,
        _matcher: Box<dyn ExecutionMatcher>,
    ) {
    }

    /// 股票/基金 bar 撮合时是否把含滑点的成交价钳在当根 `[最低价, 最高价]` 内
    /// (仅回测有效)。
    fn set_stock_slippage_price_bounds(&mut self, _clamp_to_bar: bool) {}

    /// 设置涨跌停撮合拦截(仅回测有效)。`mode` 为 `"strict"` / `"one_word"`,
    /// 涨跌停价从 bar 自定义字段 `limit_up_key` / `limit_down_key` 读取。
    fn set_stock_price_limit_options(
        &mut self,
        _enabled: bool,
        _mode: &str,
        _limit_up_key: &str,
        _limit_down_key: &str,
    ) {
    }

    /// 集合竞价行情成交量为 0 时是否严格不成交(仅回测有效)。
    ///
    /// `false`(缺省)沿用兼容行为: 零量竞价照常按竞价价统一撮合且不受成交量限制;
    /// `true` 时 bar 来源的零量竞价不统一撮合, 在途订单保留并按原 TIF 处理。
    fn set_stock_auction_options(&mut self, _strict_zero_volume: bool) {}

    /// 滑点后的成交价是否按标的 `tick_size` 向不利方向取整(仅回测有效)。
    fn set_round_fill_price(&mut self, _round: bool) {}

    /// 按品种覆盖滑点后成交价是否按 `tick_size` 向不利方向取整(仅回测有效)。
    ///
    /// 键为标的代码; 未列出的标的回落到 [`Self::set_round_fill_price`] 的全局开关。
    fn set_round_fill_price_overrides(&mut self, _overrides: HashMap<String, bool>) {}

    /// 按品种覆盖成交量限制比例(仅回测有效)。
    ///
    /// 键为标的代码, 值为比例(0 表示不限制); 未列出的标的回落到
    /// [`Self::set_volume_limit`] 的全局值。
    fn set_volume_limit_overrides(&mut self, _overrides: HashMap<String, f64>) {}

    /// 设置执行时不可交易的 `标的 → bar 时间戳(ns)` 表(仅回测有效)。
    ///
    /// 命中时该根 bar 不撮合该标的的在途订单: 不成交、不释放资金,
    /// 余单按原 TIF 处理。
    fn set_execution_trade_state_blocks(&mut self, _blocks: HashMap<String, HashSet<i64>>) {}

    /// 注册执行时交易状态复核回调(仅实盘 paper 有效): ``callback(symbol, timestamp_ns)``
    /// 返回真表示该根 bar 不可交易, 与静态 blocks 同口径(仅 bar 事件, 回调异常按可交易处理)。
    ///
    /// 实盘行情实时到达、无法像回测那样预解析, 改为撮合时按 bar 现查。
    #[cfg(feature = "python")]
    fn set_execution_trade_state_check_callback(&mut self, _callback: Option<Py<PyAny>>) {}

    /// 是否为实盘模式
    fn is_live(&self) -> bool {
        false
    }
}
