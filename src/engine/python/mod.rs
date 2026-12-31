use chrono::{NaiveDate, Offset, Utc};
use chrono_tz::Tz;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};
use pyo3_stub_gen::derive::*;
use rust_decimal::prelude::*;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::{Arc, Mutex, RwLock};

use crate::account::calculate_account_metrics;
use crate::analysis::{BacktestResult, PositionSnapshot};
use crate::clock::Clock;
use crate::data::DataFeed;
use crate::event_manager::EventManager;
use crate::execution::{RealtimeExecutionClient, SimulatedExecutionClient};
use crate::history::HistoryBuffer;
use crate::market::corporate_action::CorporateActionManager;
use crate::market::manager::MarketManager;
use crate::model::{
    Bar, ExecutionMode, ExecutionPolicyCore, Instrument, Order, PriceBasis, Timer, Trade,
    corporate_action::CorporateAction,
};
use crate::portfolio::Portfolio;
use crate::risk::{RiskConfig, RiskManager};
use crate::settlement::SettlementManager;
use crate::statistics::StatisticsManager;

use super::core::{Engine, StrategySlot};
use super::state::SharedState;
use super::stop_flag::StopFlag;
use super::strategy_handler::{PyStrategy, StrategyHandle};

mod calendar;
mod execution;
mod init;
mod live;
mod preload;
mod query;
mod risk;
mod runtime;
mod slots;
pub(crate) mod strategy;
pub(crate) mod stream;
mod stream_bridge;
