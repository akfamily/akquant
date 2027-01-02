#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3_stub_gen::define_stub_info_gatherer;

mod account;
mod analysis;
mod calendar;
mod clock;
mod context;
mod data;
mod engine;
mod error;
mod event;
pub mod event_manager;
pub mod execution;
pub mod history;
pub mod indicators;
pub mod instrument_port;
mod log_context;
pub mod margin;
pub mod market;
pub mod model;
#[doc(hidden)]
pub mod native_example;
mod option_pricing;
pub mod order_manager;
pub mod order_ledger;
pub mod pipeline;
mod portfolio;
mod revision;
mod risk;
pub mod settlement;
pub mod signal_port;
pub mod statistics;

/// 无 Python 调用方（独立二进制、集成测试）的公开门面。
pub mod native {
    pub use crate::context::ContextHandle;
    pub use crate::data::feed::DataFeed as Feed;
    pub use crate::engine::core::PendingEnginePlans;
    pub use crate::engine::strategy_handler::{StrategyCallback, StrategyHandler, StrategyHandle};
    pub use crate::engine::Engine;
    pub use crate::error::{AkQuantError, Result};
    pub use crate::model::Order;
    pub use crate::native_example::{stock_for_test, BuyOnFirstBar};
}

#[cfg(feature = "python")]
use analysis::{
    BacktestResult, ClosedTrade, LiquidationAudit, LiveTradeStats, PerformanceMetrics, TradePnL,
};
#[cfg(feature = "python")]
use context::{ExpiryEvent, PyStrategyContext};
#[cfg(feature = "python")]
use data::{
    BarAggregator, DataFeed, from_arrays, vec_cumsum, vec_ema, vec_log_returns, vec_returns,
    vec_rolling_max, vec_rolling_min, vec_rolling_std, vec_rolling_sum, vec_sma, vec_wma,
    vec_zscore,
};
#[cfg(feature = "python")]
use engine::Engine;
#[cfg(feature = "python")]
use engine::python::bookkeeping::StrategyBookkeeping;
#[cfg(feature = "python")]
use model::{
    AssetType, Bar, ExecutionMode, Instrument, OptionMarginModel, OptionType, Order, OrderRole,
    OrderSide, OrderStatus, OrderType, PositionEffect, SettlementType, Tick, TimeInForce, Trade,
    TradingSession,
    corporate_action::{CorporateAction, CorporateActionType},
};
#[cfg(feature = "python")]
use portfolio::Portfolio;
#[cfg(feature = "python")]
use risk::{RiskConfig, RiskManager};

/// 使用 Rust 实现的 Python 模块
#[cfg(feature = "python")]
#[pymodule]
fn akquant(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = pyo3_log::init();
    m.add_class::<Bar>()?;
    m.add_function(wrap_pyfunction!(model::_restore_order, m)?)?;
    m.add_function(wrap_pyfunction!(model::_restore_trade, m)?)?;
    m.add_function(wrap_pyfunction!(model::_restore_bar, m)?)?;
    m.add_function(wrap_pyfunction!(model::_restore_tick, m)?)?;
    m.add_function(wrap_pyfunction!(from_arrays, m)?)?;
    // broker_live 报单前的策略级限额前置风控(见 512f74ed:docs/zh/meta/signal-ingestion-rfc.md 3.3)
    m.add_function(wrap_pyfunction!(
        risk::strategy_limits::check_strategy_limits,
        m
    )?)?;
    // B2′ 向量化列计算原语
    m.add_function(wrap_pyfunction!(vec_sma, m)?)?;
    m.add_function(wrap_pyfunction!(vec_ema, m)?)?;
    m.add_function(wrap_pyfunction!(vec_wma, m)?)?;
    m.add_function(wrap_pyfunction!(vec_rolling_sum, m)?)?;
    m.add_function(wrap_pyfunction!(vec_rolling_min, m)?)?;
    m.add_function(wrap_pyfunction!(vec_rolling_max, m)?)?;
    m.add_function(wrap_pyfunction!(vec_rolling_std, m)?)?;
    m.add_function(wrap_pyfunction!(vec_zscore, m)?)?;
    m.add_function(wrap_pyfunction!(vec_returns, m)?)?;
    m.add_function(wrap_pyfunction!(vec_log_returns, m)?)?;
    m.add_function(wrap_pyfunction!(vec_cumsum, m)?)?;
    // akquant.option 的 Black-76 批量计算
    m.add_function(wrap_pyfunction!(option_pricing::_option_black76_price, m)?)?;
    m.add_function(wrap_pyfunction!(option_pricing::_option_black76_greeks, m)?)?;
    m.add_function(wrap_pyfunction!(
        option_pricing::_option_black76_implied_vol,
        m
    )?)?;
    m.add_class::<Tick>()?;
    m.add_class::<DataFeed>()?;
    m.add_class::<signal_port::SignalPort>()?;
    m.add_class::<instrument_port::InstrumentPort>()?;
    m.add_class::<engine::stop_flag::StopFlag>()?;
    m.add_class::<StrategyBookkeeping>()?;
    m.add_class::<BarAggregator>()?;
    m.add_class::<Engine>()?;
    m.add_class::<PyStrategyContext>()?;
    m.add_class::<ExpiryEvent>()?;
    m.add_class::<Order>()?;
    m.add_class::<Trade>()?;
    m.add_class::<OrderType>()?;
    m.add_class::<ExecutionMode>()?;
    m.add_class::<OrderRole>()?;
    m.add_class::<OrderSide>()?;
    m.add_class::<PositionEffect>()?;
    m.add_class::<OrderStatus>()?;
    m.add_class::<TimeInForce>()?;
    m.add_class::<AssetType>()?;
    m.add_class::<OptionType>()?;
    m.add_class::<OptionMarginModel>()?;
    m.add_class::<SettlementType>()?;
    m.add_class::<Instrument>()?;
    m.add_class::<CorporateAction>()?;
    m.add_class::<CorporateActionType>()?;
    m.add_class::<TradingSession>()?;
    m.add_class::<calendar::python::PySessionResolver>()?;
    m.add_class::<data::python_window::PyWindowAggregator>()?;
    m.add_class::<Portfolio>()?;
    m.add_class::<PerformanceMetrics>()?;
    m.add_class::<BacktestResult>()?;
    m.add_class::<TradePnL>()?;
    m.add_class::<ClosedTrade>()?;
    m.add_class::<LiveTradeStats>()?;
    m.add_class::<LiquidationAudit>()?;
    m.add_class::<RiskManager>()?;
    m.add_class::<RiskConfig>()?;
    indicators::python::register_py_classes(m)?;
    Ok(())
}

#[cfg(feature = "python")]
define_stub_info_gatherer!(stub_info);
