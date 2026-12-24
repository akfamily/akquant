use chrono::NaiveDate;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::data::DataFeed;
use crate::history::HistoryBufferSnapshot;
use crate::model::Instrument;
use crate::order_manager::OrderManager;
use crate::portfolio::Portfolio;

/// 引擎状态二进制格式的 schema 版本。
///
/// 版本 3：`Instrument` 改为 `core` + `kind` 布局，此前无版本头的快照无法可靠解码。
pub const ENGINE_STATE_SCHEMA_VERSION: u32 = 3;

/// 引擎状态字节的魔数前缀，用于区分带版本头的新格式与旧的无头 msgpack。
const ENGINE_STATE_MAGIC: &[u8; 4] = b"AKQS";

/// 引擎状态解码错误。
#[derive(Debug)]
pub enum EngineStateDecodeError {
    /// 缺少版本头或版本不是当前支持的版本。
    Unsupported { found: Option<u32> },
    /// 版本头正确但载荷无法按 msgpack 解码。
    Corrupt(String),
}

impl std::fmt::Display for EngineStateDecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported { found: None } => write!(
                f,
                "引擎状态 schema 版本不兼容：存档缺少版本头（可能为第二期及更早的 checkpoint）。当前需要 schema {ENGINE_STATE_SCHEMA_VERSION}，请用旧版本 AKQuant 读取，或重新运行回测生成 checkpoint"
            ),
            Self::Unsupported { found: Some(v) } => write!(
                f,
                "引擎状态 schema 版本不兼容：存档为 {v}，当前需要 {ENGINE_STATE_SCHEMA_VERSION}。请用旧版本 AKQuant 读取，或重新运行回测生成 checkpoint"
            ),
            Self::Corrupt(e) => write!(f, "引擎状态解码失败: {e}"),
        }
    }
}

/// 将引擎快照编码为 `MAGIC + version(LE u32) + msgpack`。
pub fn encode_engine_state(snapshot: &EngineSnapshot) -> Result<Vec<u8>, String> {
    let payload = rmp_serde::to_vec(snapshot).map_err(|e| e.to_string())?;
    let mut bytes = Vec::with_capacity(ENGINE_STATE_MAGIC.len() + 4 + payload.len());
    bytes.extend_from_slice(ENGINE_STATE_MAGIC);
    bytes.extend_from_slice(&ENGINE_STATE_SCHEMA_VERSION.to_le_bytes());
    bytes.extend_from_slice(&payload);
    Ok(bytes)
}

/// 解码带版本头的引擎状态字节。
pub fn decode_engine_state(bytes: &[u8]) -> Result<EngineSnapshot, EngineStateDecodeError> {
    if bytes.len() < 8 || bytes[..4] != ENGINE_STATE_MAGIC[..] {
        return Err(EngineStateDecodeError::Unsupported { found: None });
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != ENGINE_STATE_SCHEMA_VERSION {
        return Err(EngineStateDecodeError::Unsupported {
            found: Some(version),
        });
    }
    rmp_serde::from_slice(&bytes[8..]).map_err(|e| EngineStateDecodeError::Corrupt(e.to_string()))
}

/// Shared state container for Engine
pub struct SharedState {
    pub portfolio: Portfolio,
    pub order_manager: OrderManager,
    pub feed: DataFeed,
}

impl SharedState {
    pub fn new(initial_cash: Decimal) -> Self {
        Self {
            portfolio: Portfolio {
                cash: initial_cash,
                positions: Arc::new(HashMap::new()),
                available_positions: Arc::new(HashMap::new()),
            },
            order_manager: OrderManager::new(),
            feed: DataFeed::new(),
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct EngineSnapshot {
    pub current_time: i64,
    pub portfolio: Portfolio,
    pub order_manager: OrderManager,
    #[serde(default)]
    pub last_prices: HashMap<String, Decimal>,
    #[serde(default)]
    pub instruments: HashMap<String, Instrument>,
    #[serde(default)]
    pub initial_cash: Option<Decimal>,
    #[serde(default)]
    pub margin_accrued_interest: Decimal,
    #[serde(default)]
    pub margin_daily_interest: Decimal,
    #[serde(default)]
    pub history_state: Option<HistoryBufferSnapshot>,
    #[serde(default)]
    pub window_aggregator_state: Option<crate::data::WindowAggregatorSnapshot>,
    #[serde(default)]
    pub strategy_risk_state: StrategyRiskStateSnapshot,
    /// 存档时所在的交易日（旧存档无此字段）。
    #[serde(default)]
    pub current_trading_day: Option<NaiveDate>,
    /// 已完成日终结算的最后交易日（旧存档无此字段）。
    #[serde(default)]
    pub last_settled_trading_day: Option<NaiveDate>,
    /// 公司行动已处理到的日期（旧存档无此字段）。
    #[serde(default)]
    pub last_corp_action_date: Option<NaiveDate>,
    /// 交易时段表与交易日历配置（旧存档无此字段，按未配置处理）。
    #[serde(default)]
    pub session_config: crate::engine::core::SessionConfig,
    /// 当日最后一个已处理行情事件的时间（旧存档无此字段，续跑时退回 `current_time`）。
    /// 定时器会把时钟推过最后一根行情，不能用 `current_time` 代替。
    #[serde(default)]
    pub last_event_ts_in_day: Option<i64>,
    /// 各策略槽的订单账本(在途订单与已通知成交); 旧存档无此字段, 恢复为空。
    #[serde(default)]
    pub order_ledgers: HashMap<String, crate::order_ledger::OrderLedgerSnapshot>,
}

#[derive(Debug, Serialize, Deserialize, Clone, Default)]
#[serde(default)]
pub struct StrategyRiskStateSnapshot {
    pub default_strategy_id: Option<String>,
    pub strategy_slots: Vec<String>,
    pub active_strategy_slot: usize,
    pub strategy_priorities: HashMap<String, i32>,
    pub strategy_risk_budget_limits: HashMap<String, Decimal>,
    pub portfolio_risk_budget_limit: Option<Decimal>,
    pub strategy_risk_budget_used: HashMap<String, Decimal>,
    pub portfolio_risk_budget_used: Decimal,
    pub risk_budget_mode: String,
    pub risk_budget_reset_daily: bool,
    pub risk_budget_usage_day: Option<NaiveDate>,
    pub strategy_max_order_value_limits: HashMap<String, Decimal>,
    pub strategy_max_order_size_limits: HashMap<String, Decimal>,
    pub strategy_max_position_size_limits: HashMap<String, Decimal>,
    pub strategy_max_daily_loss_limits: HashMap<String, Decimal>,
    pub strategy_max_drawdown_limits: HashMap<String, Decimal>,
    pub strategy_risk_cooldown_bars: HashMap<String, usize>,
    pub strategy_risk_cooldown_until_bar: HashMap<String, usize>,
    pub strategy_reduce_only_after_risk: HashSet<String>,
    pub strategy_positions: HashMap<String, HashMap<String, Decimal>>,
    pub strategy_cashflows: HashMap<String, Decimal>,
    pub strategy_daily_loss_day: HashMap<String, NaiveDate>,
    pub strategy_daily_loss_baseline_pnl: HashMap<String, Decimal>,
    pub strategy_last_pnl: HashMap<String, Decimal>,
    pub strategy_peak_pnl: HashMap<String, Decimal>,
    pub strategy_reduce_only_active: HashSet<String>,
}
