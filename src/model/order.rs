#[cfg(feature = "python")]
use super::market_data::extract_decimal;
use super::types::{
    ExecutionPolicyCore, OrderRole, OrderSide, OrderStatus, OrderType, PositionEffect, TimeInForce,
};
#[cfg(any(feature = "python", test))]
use chrono::{SecondsFormat, TimeZone, Utc};
#[cfg(feature = "python")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyBytes;
#[cfg(feature = "python")]
use pyo3_stub_gen::derive::*;
use rust_decimal::Decimal;
#[cfg(feature = "python")]
use rust_decimal::prelude::*;
use serde::{Deserialize, Serialize};

#[cfg(feature = "python")]
const ORDER_VALIDATION_PREFIX: &str = "AKQ-ORDER-VALIDATION";

#[cfg(feature = "python")]
fn validation_err(message: &str) -> PyErr {
    PyValueError::new_err(format!("[{ORDER_VALIDATION_PREFIX}] {message}"))
}

#[cfg(feature = "python")]
fn ensure_positive(value: Decimal, field: &str) -> PyResult<()> {
    if value <= Decimal::ZERO {
        return Err(validation_err(&format!("{field} must be > 0")));
    }
    Ok(())
}

#[cfg(feature = "python")]
fn ensure_non_negative(value: Decimal, field: &str) -> PyResult<()> {
    if value < Decimal::ZERO {
        return Err(validation_err(&format!("{field} must be >= 0")));
    }
    Ok(())
}

#[cfg(feature = "python")]
fn validate_order_inputs(
    quantity: Decimal,
    price: Option<Decimal>,
    trigger_price: Option<Decimal>,
    trail_offset: Option<Decimal>,
    trail_reference_price: Option<Decimal>,
) -> PyResult<()> {
    ensure_positive(quantity, "quantity")?;
    if let Some(v) = price {
        ensure_positive(v, "price")?;
    }
    if let Some(v) = trigger_price {
        ensure_positive(v, "trigger_price")?;
    }
    if let Some(v) = trail_offset {
        ensure_non_negative(v, "trail_offset")?;
    }
    if let Some(v) = trail_reference_price {
        ensure_positive(v, "trail_reference_price")?;
    }
    Ok(())
}

#[cfg(any(feature = "python", test))]
pub(crate) fn format_timestamp_iso(timestamp: i64) -> String {
    let secs = timestamp.div_euclid(1_000_000_000);
    let nanos = timestamp.rem_euclid(1_000_000_000) as u32;

    if let Some(dt) = Utc.timestamp_opt(secs, nanos).single() {
        dt.to_rfc3339_opts(SecondsFormat::AutoSi, true)
    } else {
        timestamp.to_string()
    }
}

pub fn project_position_after(
    side: OrderSide,
    position_effect: PositionEffect,
    current_pos: Decimal,
    quantity: Decimal,
) -> Decimal {
    match position_effect {
        PositionEffect::Close | PositionEffect::CloseToday | PositionEffect::CloseYesterday => {
            match side {
                OrderSide::Buy => {
                    if current_pos < Decimal::ZERO {
                        current_pos + quantity.min(-current_pos)
                    } else {
                        current_pos
                    }
                }
                OrderSide::Sell => {
                    if current_pos > Decimal::ZERO {
                        current_pos - quantity.min(current_pos)
                    } else {
                        current_pos
                    }
                }
            }
        }
        PositionEffect::Open | PositionEffect::Auto => match side {
            OrderSide::Buy => current_pos + quantity,
            OrderSide::Sell => current_pos - quantity,
        },
    }
}

pub fn position_delta(
    side: OrderSide,
    position_effect: PositionEffect,
    current_pos: Decimal,
    quantity: Decimal,
) -> Decimal {
    project_position_after(side, position_effect, current_pos, quantity) - current_pos
}

pub fn reduction_priority_rank(side: OrderSide, position_effect: PositionEffect) -> u8 {
    match position_effect {
        PositionEffect::Close | PositionEffect::CloseToday | PositionEffect::CloseYesterday => 0,
        PositionEffect::Open => 1,
        PositionEffect::Auto => {
            if side == OrderSide::Sell {
                0
            } else {
                1
            }
        }
    }
}

pub fn is_reduce_first_order(side: OrderSide, position_effect: PositionEffect) -> bool {
    reduction_priority_rank(side, position_effect) == 0
}

/// `place_oco` 登记的组写进成员 `graph_id` 时用的前缀。
pub const OCO_GRAPH_PREFIX: &str = "oco:";

/// bracket 出场子单因所保护的持仓已了结(为 0 或已反向)而撤销时写入的原因。
pub const BRACKET_EXIT_POSITION_CLOSED: &str =
    "Bracket exit cancelled: position closed (flat or reversed)";

/// 在途量统计里同一 OCO 组只算一次。
///
/// 组内只会成交一条腿, 逐张累加会把同一份持仓或资金重复计入。`orders` 是调用方
/// 按自己的口径(状态、品种等)筛过的在途订单; 同一组(见 [`Order::oco_group_key`])
/// 里同所属策略、同品种、同方向的腿只保留一条, 由 `prefer(候选, 当前保留)` 决定是否
/// 替换, 先出现的优先; 其余订单原样保留, 顺序不变。不同品种、方向相反或属于不同
/// 策略的腿不合并(组号在登记时已按策略槽位区分, 这里再按所属策略兜一道)。
pub fn dedup_oco_legs<'a>(
    orders: Vec<&'a Order>,
    prefer: impl Fn(&Order, &Order) -> bool,
) -> Vec<&'a Order> {
    if !orders.iter().any(|order| order.oco_group_key().is_some()) {
        return orders;
    }
    type LegKey<'k> = (&'k str, Option<&'k str>, &'k str, OrderSide);
    let leg_key = |group: &'a str, order: &'a Order| -> LegKey<'a> {
        (
            group,
            order.owner_strategy_id.as_deref(),
            order.symbol.as_str(),
            order.side,
        )
    };
    let mut kept: std::collections::HashMap<LegKey<'a>, usize> =
        std::collections::HashMap::new();
    for (index, order) in orders.iter().enumerate() {
        let Some(group) = order.oco_group_key() else {
            continue;
        };
        let key = leg_key(group, order);
        match kept.get(&key) {
            Some(&current) if !prefer(order, orders[current]) => {}
            _ => {
                kept.insert(key, index);
            }
        }
    }
    orders
        .iter()
        .enumerate()
        .filter(|(index, order)| {
            order
                .oco_group_key()
                .is_none_or(|group| kept.get(&leg_key(group, order)) == Some(index))
        })
        .map(|(_, order)| *order)
        .collect()
}

/// [`dedup_oco_legs`] 的缺省取舍: 保留剩余量最大的一条腿。
pub fn larger_remaining(candidate: &Order, current: &Order) -> bool {
    candidate.quantity - candidate.filled_quantity > current.quantity - current.filled_quantity
}

/// 在途订单是否会减少持仓敞口(用于可平仓投影)。
///
/// 与 [`is_reduce_first_order`] 的区别:后者判定撮合排序优先级,把
/// `(Sell, Auto)` 也算作 reduce;此处只认**显式**平仓语义与 `reduce_only`,
/// 避免把 `Auto` 单误算成减仓,从而低估可开量。
pub fn is_position_reducing_order(order: &Order) -> bool {
    if order.reduce_only {
        return true;
    }
    matches!(
        order.position_effect,
        PositionEffect::Close | PositionEffect::CloseToday | PositionEffect::CloseYesterday
    )
}

#[cfg_attr(feature = "python", gen_stub_pyclass)]
#[cfg_attr(feature = "python", pyclass(from_py_object))]
#[derive(Debug, Clone, Serialize, Deserialize)]
/// 订单.
///
/// :ivar id: 订单ID
/// :ivar symbol: 标的代码
/// :ivar side: 交易方向
/// :ivar order_type: 订单类型
/// :ivar quantity: 数量
/// :ivar price: 价格 (限价单有效)
/// :ivar time_in_force: 订单有效期
/// :ivar trigger_price: 触发价格 (止损/止盈单)
/// :ivar trail_offset: 跟踪止损偏移量
/// :ivar trail_reference_price: 跟踪止损参考价
/// :ivar graph_id: 复杂订单图 ID
/// :ivar parent_order_id: 父订单 ID
/// :ivar order_role: 复杂订单节点角色
/// :ivar status: 订单状态
/// :ivar filled_quantity: 已成交数量
/// :ivar average_filled_price: 成交均价
pub struct Order {
    pub id: String,
    pub symbol: String,
    pub side: OrderSide,
    pub order_type: OrderType,
    pub quantity: Decimal,
    pub price: Option<Decimal>,
    pub time_in_force: TimeInForce,
    pub trigger_price: Option<Decimal>,
    #[serde(default)]
    pub trail_offset: Option<Decimal>,
    #[serde(default)]
    pub trail_reference_price: Option<Decimal>,
    #[serde(default)]
    pub fill_policy_override: Option<ExecutionPolicyCore>,
    #[serde(default)]
    pub slippage_type_override: Option<String>,
    #[serde(default)]
    pub slippage_value_override: Option<Decimal>,
    #[serde(default)]
    pub commission_type_override: Option<String>,
    #[serde(default)]
    pub commission_value_override: Option<Decimal>,
    #[serde(default)]
    pub graph_id: Option<String>,
    #[serde(default)]
    pub parent_order_id: Option<String>,
    #[serde(default)]
    pub order_role: OrderRole,
    #[serde(default)]
    pub position_effect: PositionEffect,
    pub status: OrderStatus,
    pub filled_quantity: Decimal,
    pub average_filled_price: Option<Decimal>,
    pub created_at: i64,
    pub updated_at: i64,
    pub commission: Decimal,
    pub tag: String,
    /// 拒单原因。订单请求(`Event::OrderRequest`)到达引擎时已带原因的, 是下单前检查
    /// 拒掉的单: 引擎直接按拒单处理(见 `ChannelProcessor`)。
    pub reject_reason: String,
    #[serde(default)]
    pub owner_strategy_id: Option<String>,
    #[serde(default)]
    pub allow_quantity_auto_resize: bool,
    #[serde(default)]
    pub reduce_only: bool,
}

/// pickle 还原函数: 由 `Order.__reduce__` 引用.
#[cfg(feature = "python")]
#[pyfunction]
pub fn _restore_order(data: &[u8]) -> PyResult<Order> {
    rmp_serde::from_slice(data)
        .map_err(|e| PyValueError::new_err(format!("Order 反序列化失败: {e}")))
}

#[cfg(feature = "python")]
#[gen_stub_pymethods]
#[pymethods]
impl Order {
    // 原先字段上的 `#[pyo3(get)]` / `#[pyo3(get, set)]`: pyo3 的字段属性不能写在
    // `cfg_attr` 里(pyclass 宏看不到 cfg_attr 内的 pyo3 选项, 展开后会报未知属性),
    // 而 `#[pyclass]` 本身在无 python feature 时被门控掉, 所以改为 pymethods 里的
    // getter/setter —— Python 侧属性名与行为不变。
    #[getter]
    fn get_id(&self) -> String {
        self.id.clone()
    }

    #[getter]
    fn get_symbol(&self) -> String {
        self.symbol.clone()
    }

    #[getter]
    fn get_side(&self) -> OrderSide {
        self.side
    }

    #[getter]
    fn get_order_type(&self) -> OrderType {
        self.order_type
    }

    #[getter]
    fn get_time_in_force(&self) -> TimeInForce {
        self.time_in_force
    }

    #[getter]
    fn get_graph_id(&self) -> Option<String> {
        self.graph_id.clone()
    }

    #[getter]
    fn get_parent_order_id(&self) -> Option<String> {
        self.parent_order_id.clone()
    }

    #[getter]
    fn get_order_role(&self) -> OrderRole {
        self.order_role
    }

    #[getter]
    fn get_position_effect(&self) -> PositionEffect {
        self.position_effect
    }

    #[getter]
    fn get_status(&self) -> OrderStatus {
        self.status
    }

    #[setter]
    fn set_status(&mut self, value: OrderStatus) {
        self.status = value;
    }

    #[getter]
    fn get_created_at(&self) -> i64 {
        self.created_at
    }

    #[getter]
    fn get_updated_at(&self) -> i64 {
        self.updated_at
    }

    #[getter]
    fn get_tag(&self) -> String {
        self.tag.clone()
    }

    #[setter]
    fn set_tag(&mut self, value: String) {
        self.tag = value;
    }

    #[getter]
    fn get_reject_reason(&self) -> String {
        self.reject_reason.clone()
    }

    #[getter]
    fn get_owner_strategy_id(&self) -> Option<String> {
        self.owner_strategy_id.clone()
    }

    #[getter]
    fn get_reduce_only(&self) -> bool {
        self.reduce_only
    }

    /// pickle 支持: 以具名 MessagePack 编码还原.
    fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, (Py<PyBytes>,))> {
        let data = rmp_serde::to_vec_named(self)
            .map_err(|e| PyValueError::new_err(format!("Order 序列化失败: {e}")))?;
        let restore = py
            .import("akquant.akquant")?
            .getattr("_restore_order")?
            .unbind();
        Ok((restore, (PyBytes::new(py, &data).unbind(),)))
    }

    /// 创建订单.
    ///
    /// :param id: 订单ID
    /// :param symbol: 标的代码
    /// :param side: 交易方向
    /// :param order_type: 订单类型
    /// :param quantity: 数量
    /// :param price: 价格
    /// :param time_in_force: 订单有效期 (可选，默认 Day)
    /// :param trigger_price: 触发价格 (可选)
    /// :param created_at: 创建时间戳 (可选，默认 0)
    /// :param tag: 订单标签 (可选，默认 "")
    #[new]
    #[pyo3(signature = (id, symbol, side, order_type, quantity, price=None, time_in_force=None, trigger_price=None, created_at=None, tag=None, owner_strategy_id=None, graph_id=None, parent_order_id=None, order_role=None, trail_offset=None, trail_reference_price=None, position_effect=None, reduce_only=false))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: String,
        symbol: String,
        side: OrderSide,
        order_type: OrderType,
        quantity: &Bound<'_, PyAny>,
        price: Option<&Bound<'_, PyAny>>,
        time_in_force: Option<TimeInForce>,
        trigger_price: Option<&Bound<'_, PyAny>>,
        created_at: Option<i64>,
        tag: Option<String>,
        owner_strategy_id: Option<String>,
        graph_id: Option<String>,
        parent_order_id: Option<String>,
        order_role: Option<OrderRole>,
        trail_offset: Option<&Bound<'_, PyAny>>,
        trail_reference_price: Option<&Bound<'_, PyAny>>,
        position_effect: Option<PositionEffect>,
        reduce_only: bool,
    ) -> PyResult<Self> {
        let created_at_ts = created_at.unwrap_or(0);
        let quantity_dec = extract_decimal(quantity)?;
        let price_dec = match price {
            Some(p) => Some(extract_decimal(p)?),
            None => None,
        };
        let trigger_dec = match trigger_price {
            Some(p) => Some(extract_decimal(p)?),
            None => None,
        };
        let trail_offset_dec = match trail_offset {
            Some(v) => Some(extract_decimal(v)?),
            None => None,
        };
        let trail_reference_dec = match trail_reference_price {
            Some(v) => Some(extract_decimal(v)?),
            None => None,
        };
        validate_order_inputs(
            quantity_dec,
            price_dec,
            trigger_dec,
            trail_offset_dec,
            trail_reference_dec,
        )?;
        Ok(Order {
            id,
            symbol,
            side,
            order_type,
            quantity: quantity_dec,
            price: price_dec,
            time_in_force: time_in_force.unwrap_or(TimeInForce::Day),
            trigger_price: trigger_dec,
            trail_offset: trail_offset_dec,
            trail_reference_price: trail_reference_dec,
            fill_policy_override: None,
            slippage_type_override: None,
            slippage_value_override: None,
            commission_type_override: None,
            commission_value_override: None,
            graph_id,
            parent_order_id,
            order_role: order_role.unwrap_or_default(),
            position_effect: position_effect.unwrap_or_default(),
            status: OrderStatus::New,
            filled_quantity: Decimal::ZERO,
            average_filled_price: None,
            created_at: created_at_ts,
            updated_at: created_at_ts,
            commission: Decimal::ZERO,
            tag: tag.unwrap_or_default(),
            reject_reason: String::new(),
            owner_strategy_id,
            allow_quantity_auto_resize: false,
            reduce_only,
        })
    }

    #[getter]
    /// 获取手续费.
    /// :return: 手续费
    fn get_commission(&self) -> f64 {
        self.commission.to_f64().unwrap_or_default()
    }

    #[getter]
    /// 获取创建时间 ISO 8601 字符串 (UTC).
    /// :return: 格式化时间字符串 YYYY-MM-DDTHH:MM:SS[.nnnnnnnnn]Z
    fn created_at_iso(&self) -> String {
        format_timestamp_iso(self.created_at)
    }

    #[getter]
    /// 获取更新时间 ISO 8601 字符串 (UTC).
    /// :return: 格式化时间字符串 YYYY-MM-DDTHH:MM:SS[.nnnnnnnnn]Z
    fn updated_at_iso(&self) -> String {
        format_timestamp_iso(self.updated_at)
    }

    #[getter]
    /// 获取订单数量.
    /// :return: 订单数量
    fn get_quantity(&self) -> f64 {
        self.quantity.to_f64().unwrap_or_default()
    }

    #[getter]
    /// 获取订单价格.
    /// :return: 订单价格 (如果为市价单则返回 None)
    fn get_price(&self) -> Option<f64> {
        self.price.map(|d| d.to_f64().unwrap_or_default())
    }

    #[getter]
    /// 获取触发价格.
    /// :return: 触发价格 (如果未设置则返回 None)
    fn get_trigger_price(&self) -> Option<f64> {
        self.trigger_price.map(|d| d.to_f64().unwrap_or_default())
    }

    #[getter]
    /// 获取跟踪止损偏移量.
    /// :return: 跟踪止损偏移量 (如果未设置则返回 None)
    fn get_trail_offset(&self) -> Option<f64> {
        self.trail_offset.map(|d| d.to_f64().unwrap_or_default())
    }

    #[setter]
    fn set_trail_offset(&mut self, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        if let Some(v) = value {
            let dec = extract_decimal(v)?;
            ensure_non_negative(dec, "trail_offset")?;
            self.trail_offset = Some(dec);
        } else {
            self.trail_offset = None;
        }
        Ok(())
    }

    #[getter]
    /// 获取跟踪止损参考价.
    /// :return: 跟踪止损参考价 (如果未设置则返回 None)
    fn get_trail_reference_price(&self) -> Option<f64> {
        self.trail_reference_price
            .map(|d| d.to_f64().unwrap_or_default())
    }

    #[setter]
    fn set_trail_reference_price(&mut self, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        if let Some(v) = value {
            let dec = extract_decimal(v)?;
            ensure_positive(dec, "trail_reference_price")?;
            self.trail_reference_price = Some(dec);
        } else {
            self.trail_reference_price = None;
        }
        Ok(())
    }

    #[getter]
    /// 获取已成交数量.
    /// :return: 已成交数量
    fn get_filled_quantity(&self) -> f64 {
        self.filled_quantity.to_f64().unwrap_or_default()
    }

    #[setter]
    fn set_filled_quantity(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let dec = extract_decimal(value)?;
        ensure_non_negative(dec, "filled_quantity")?;
        self.filled_quantity = dec;
        Ok(())
    }

    #[getter]
    /// 获取成交均价.
    /// :return: 成交均价 (如果未成交则返回 None)
    fn get_average_filled_price(&self) -> Option<f64> {
        self.average_filled_price
            .map(|d| d.to_f64().unwrap_or_default())
    }

    #[setter]
    fn set_average_filled_price(&mut self, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        if let Some(v) = value {
            let dec = extract_decimal(v)?;
            ensure_positive(dec, "average_filled_price")?;
            self.average_filled_price = Some(dec);
        } else {
            self.average_filled_price = None;
        }
        Ok(())
    }

    pub fn __repr__(&self) -> String {
        format!(
            "Order(id={}, symbol={}, side={:?}, type={:?}, qty={}, price={:?}, trigger={:?}, trail_offset={:?}, trail_ref={:?}, graph_id={:?}, parent_order_id={:?}, role={:?}, effect={:?}, reduce_only={}, tif={:?}, status={:?}, tag={}, reject_reason={})",
            self.id,
            self.symbol,
            self.side,
            self.order_type,
            self.quantity,
            self.price,
            self.trigger_price,
            self.trail_offset,
            self.trail_reference_price,
            self.graph_id,
            self.parent_order_id,
            self.order_role,
            self.position_effect,
            self.reduce_only,
            self.time_in_force,
            self.status,
            self.tag,
            self.reject_reason
        )
    }
}

impl Order {
    /// 进场单成交时由引擎按 bracket 计划生成的止损/止盈子单
    /// (见 `OrderManager::consume_bracket_activation_on_fill`)。
    pub fn is_bracket_exit(&self) -> bool {
        self.parent_order_id.is_some()
            && matches!(self.order_role, OrderRole::StopLoss | OrderRole::TakeProfit)
    }

    /// 持仓为 `position` 时这张单最多能平掉的数量: 卖单平多头、买单平空头,
    /// 持仓为 0 或与之同向时为 0。bracket 出场子单只减仓, 成交量以此为上限。
    pub fn closable_quantity(&self, position: Decimal) -> Decimal {
        match self.side {
            OrderSide::Sell => position.max(Decimal::ZERO),
            OrderSide::Buy => (-position).max(Decimal::ZERO),
        }
    }

    /// 在途量统计用的 OCO 组号; 只认登记为 OCO 同伴的两类订单:
    ///
    /// - bracket 止损止盈子单: 同一张进场单生成的子单带同一个
    ///   `graph_id`(`bracket-<进场单号>`), 两张都有时由引擎登记为 OCO 组。
    /// - `place_oco` 登记的组: 订单管理器给 `graph_id` 为空的成员写入
    ///   [`OCO_GRAPH_PREFIX`] 加组号(见 `OrderManager::register_oco_group`)。
    ///
    /// 其余带 `graph_id` 的订单不合并, 各算一次。
    pub fn oco_group_key(&self) -> Option<&str> {
        let graph = self.graph_id.as_deref()?;
        (self.is_bracket_exit() || graph.starts_with(OCO_GRAPH_PREFIX)).then_some(graph)
    }

    /// 市价单的公开构造（原生调用方与集成测试用）。
    pub fn market_order(
        id: impl Into<String>,
        symbol: impl Into<String>,
        side: OrderSide,
        quantity: Decimal,
        timestamp: i64,
    ) -> Self {
        Order {
            id: id.into(),
            symbol: symbol.into(),
            side,
            order_type: OrderType::Market,
            quantity,
            price: None,
            time_in_force: TimeInForce::Day,
            trigger_price: None,
            trail_offset: None,
            trail_reference_price: None,
            fill_policy_override: None,
            slippage_type_override: None,
            slippage_value_override: None,
            commission_type_override: None,
            commission_value_override: None,
            graph_id: None,
            parent_order_id: None,
            order_role: OrderRole::Standalone,
            position_effect: PositionEffect::Auto,
            status: OrderStatus::New,
            filled_quantity: Decimal::ZERO,
            average_filled_price: None,
            created_at: timestamp,
            updated_at: timestamp,
            commission: Decimal::ZERO,
            tag: String::new(),
            reject_reason: String::new(),
            owner_strategy_id: None,
            allow_quantity_auto_resize: false,
            reduce_only: false,
        }
    }

    #[cfg(test)]
    pub fn test_new(
        id: &str,
        symbol: &str,
        side: OrderSide,
        order_type: OrderType,
        quantity: Decimal,
    ) -> Self {
        Order {
            id: id.to_string(),
            symbol: symbol.to_string(),
            side,
            order_type,
            quantity,
            price: None,
            time_in_force: TimeInForce::Day,
            trigger_price: None,
            trail_offset: None,
            trail_reference_price: None,
            fill_policy_override: None,
            slippage_type_override: None,
            slippage_value_override: None,
            commission_type_override: None,
            commission_value_override: None,
            graph_id: None,
            parent_order_id: None,
            order_role: OrderRole::Standalone,
            position_effect: PositionEffect::Auto,
            status: OrderStatus::New,
            filled_quantity: Decimal::ZERO,
            average_filled_price: None,
            created_at: 0,
            updated_at: 0,
            commission: Decimal::ZERO,
            tag: String::new(),
            reject_reason: String::new(),
            owner_strategy_id: None,
            allow_quantity_auto_resize: false,
            reduce_only: false,
        }
    }
}

#[cfg_attr(feature = "python", gen_stub_pyclass)]
#[cfg_attr(feature = "python", pyclass(from_py_object))]
#[derive(Debug, Clone, Serialize, Deserialize)]
/// 成交记录.
///
/// :ivar id: 成交ID
/// :ivar order_id: 订单ID
/// :ivar symbol: 标的代码
/// :ivar side: 交易方向
/// :ivar quantity: 成交数量
/// :ivar price: 成交价格
/// :ivar commission: 手续费
/// :ivar timestamp: Unix 时间戳 (纳秒)
/// :ivar raw_price: 滑点前的撮合基准价; 实盘回报、交割等没有这个概念的成交为 None
pub struct Trade {
    pub id: String,
    pub order_id: String,
    pub symbol: String,
    pub side: OrderSide,
    #[serde(default)]
    pub position_effect: PositionEffect,
    pub quantity: Decimal,
    pub price: Decimal,
    pub commission: Decimal,
    pub timestamp: i64,
    pub bar_index: usize,
    #[serde(default)]
    pub owner_strategy_id: Option<String>,
    /// 滑点前的撮合基准价(也在涨跌停与 bar 高低价钳制之前). 回测内置撮合填写;
    /// 实盘回报、交割与到期、自定义撮合器未给出时为 None.
    #[serde(default)]
    pub raw_price: Option<Decimal>,
}

/// pickle 还原函数: 由 `Trade.__reduce__` 引用.
#[cfg(feature = "python")]
#[pyfunction]
pub fn _restore_trade(data: &[u8]) -> PyResult<Trade> {
    rmp_serde::from_slice(data)
        .map_err(|e| PyValueError::new_err(format!("Trade 反序列化失败: {e}")))
}

#[cfg(feature = "python")]
#[gen_stub_pymethods]
#[pymethods]
impl Trade {
    // 字段上的 `#[pyo3(get)]` 改为 getter 方法, 原因同 `Order`。
    #[getter]
    fn get_id(&self) -> String {
        self.id.clone()
    }

    #[getter]
    fn get_order_id(&self) -> String {
        self.order_id.clone()
    }

    #[getter]
    fn get_symbol(&self) -> String {
        self.symbol.clone()
    }

    #[getter]
    fn get_side(&self) -> OrderSide {
        self.side
    }

    #[getter]
    fn get_position_effect(&self) -> PositionEffect {
        self.position_effect
    }

    #[getter]
    fn get_timestamp(&self) -> i64 {
        self.timestamp
    }

    #[getter]
    fn get_bar_index(&self) -> usize {
        self.bar_index
    }

    #[getter]
    fn get_owner_strategy_id(&self) -> Option<String> {
        self.owner_strategy_id.clone()
    }

    /// pickle 支持: 以具名 MessagePack 编码还原.
    fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, (Py<PyBytes>,))> {
        let data = rmp_serde::to_vec_named(self)
            .map_err(|e| PyValueError::new_err(format!("Trade 序列化失败: {e}")))?;
        let restore = py
            .import("akquant.akquant")?
            .getattr("_restore_trade")?
            .unbind();
        Ok((restore, (PyBytes::new(py, &data).unbind(),)))
    }

    /// 创建成交记录.
    ///
    /// :param id: 成交ID
    /// :param order_id: 订单ID
    /// :param symbol: 标的代码
    /// :param side: 交易方向
    /// :param quantity: 成交数量
    /// :param price: 成交价格
    /// :param commission: 手续费
    /// :param timestamp: Unix 时间戳 (纳秒)
    /// :param bar_index: K线索引
    /// :param raw_price: 滑点前的撮合基准价, 可不传
    #[new]
    #[pyo3(signature = (id, order_id, symbol, side, quantity, price, commission, timestamp, bar_index, owner_strategy_id=None, position_effect=None, raw_price=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: String,
        order_id: String,
        symbol: String,
        side: OrderSide,
        quantity: &Bound<'_, PyAny>,
        price: &Bound<'_, PyAny>,
        commission: &Bound<'_, PyAny>,
        timestamp: i64,
        bar_index: usize,
        owner_strategy_id: Option<String>,
        position_effect: Option<PositionEffect>,
        raw_price: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Ok(Trade {
            id,
            order_id,
            symbol,
            side,
            position_effect: position_effect.unwrap_or_default(),
            quantity: extract_decimal(quantity)?,
            price: extract_decimal(price)?,
            commission: extract_decimal(commission)?,
            timestamp,
            bar_index,
            owner_strategy_id,
            raw_price: raw_price.map(extract_decimal).transpose()?,
        })
    }

    #[getter]
    /// 获取成交数量.
    /// :return: 成交数量
    fn get_quantity(&self) -> f64 {
        self.quantity.to_f64().unwrap_or_default()
    }

    #[getter]
    /// 获取成交价格.
    /// :return: 成交价格
    fn get_price(&self) -> f64 {
        self.price.to_f64().unwrap_or_default()
    }

    #[getter]
    /// 获取手续费.
    /// :return: 手续费
    fn get_commission(&self) -> f64 {
        self.commission.to_f64().unwrap_or_default()
    }

    #[getter]
    /// 滑点前的撮合基准价.
    /// :return: 基准价; 没有这个概念的成交(实盘回报、交割等)为 None
    fn get_raw_price(&self) -> Option<f64> {
        self.raw_price.and_then(|price| price.to_f64())
    }

    #[getter]
    /// 获取格式化的成交时间 ISO 8601 字符串 (UTC).
    /// :return: 格式化时间字符串 YYYY-MM-DDTHH:MM:SS[.nnnnnnnnn]Z
    fn timestamp_iso(&self) -> String {
        format_timestamp_iso(self.timestamp)
    }

    pub fn __repr__(&self) -> String {
        format!(
            "Trade(id={}, order_id={}, symbol={}, side={:?}, qty={}, price={}, time={}, bar={})",
            self.id,
            self.order_id,
            self.symbol,
            self.side,
            self.quantity,
            self.price,
            self.timestamp,
            self.bar_index
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Serialize)]
    struct LegacyOrder {
        id: String,
        symbol: String,
        side: OrderSide,
        order_type: OrderType,
        quantity: Decimal,
        price: Option<Decimal>,
        time_in_force: TimeInForce,
        trigger_price: Option<Decimal>,
        status: OrderStatus,
        filled_quantity: Decimal,
        average_filled_price: Option<Decimal>,
        created_at: i64,
        updated_at: i64,
        commission: Decimal,
        tag: String,
        reject_reason: String,
    }

    #[derive(Serialize)]
    struct LegacyTrade {
        id: String,
        order_id: String,
        symbol: String,
        side: OrderSide,
        quantity: Decimal,
        price: Decimal,
        commission: Decimal,
        timestamp: i64,
        bar_index: usize,
    }

    #[test]
    fn test_order_deserialize_legacy_without_owner_strategy_id() {
        let legacy = LegacyOrder {
            id: "o1".to_string(),
            symbol: "AAPL".to_string(),
            side: OrderSide::Buy,
            order_type: OrderType::Limit,
            quantity: Decimal::from(10),
            price: Some(Decimal::from(100)),
            time_in_force: TimeInForce::Day,
            trigger_price: None,
            status: OrderStatus::New,
            filled_quantity: Decimal::ZERO,
            average_filled_price: None,
            created_at: 1,
            updated_at: 1,
            commission: Decimal::ZERO,
            tag: String::new(),
            reject_reason: String::new(),
        };
        let bytes = rmp_serde::to_vec_named(&legacy).expect("serialize legacy order");
        let order: Order =
            rmp_serde::from_slice(&bytes).expect("deserialize order from legacy payload");
        assert!(order.owner_strategy_id.is_none());
        assert!(order.trail_offset.is_none());
        assert!(order.trail_reference_price.is_none());
        assert!(order.graph_id.is_none());
        assert!(order.parent_order_id.is_none());
        assert_eq!(order.order_role, OrderRole::Standalone);
    }

    #[test]
    fn test_trade_deserialize_legacy_without_owner_strategy_id() {
        let legacy = LegacyTrade {
            id: "t1".to_string(),
            order_id: "o1".to_string(),
            symbol: "AAPL".to_string(),
            side: OrderSide::Buy,
            quantity: Decimal::from(10),
            price: Decimal::from(100),
            commission: Decimal::ZERO,
            timestamp: 1,
            bar_index: 0,
        };
        let bytes = rmp_serde::to_vec_named(&legacy).expect("serialize legacy trade");
        let trade: Trade =
            rmp_serde::from_slice(&bytes).expect("deserialize trade from legacy payload");
        assert!(trade.owner_strategy_id.is_none());
    }

    #[cfg(feature = "python")]
    #[test]
    fn test_order_new_rejects_non_positive_quantity() {
        let result = validate_order_inputs(Decimal::ZERO, None, None, None, None);
        assert!(result.is_err());
    }

    #[cfg(feature = "python")]
    #[test]
    fn test_order_new_rejects_non_positive_price() {
        let result = validate_order_inputs(Decimal::from(1), Some(Decimal::ZERO), None, None, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_format_timestamp_iso_uses_utc() {
        let timestamp = 1_735_801_200_000_000_000_i64; // 2025-01-02 15:00:00+08:00
        assert_eq!(format_timestamp_iso(timestamp), "2025-01-02T07:00:00Z");
    }

    #[cfg(feature = "python")]
    #[test]
    fn test_order_time_iso_getters() {
        let mut order = Order::test_new(
            "o1",
            "AAPL",
            OrderSide::Buy,
            OrderType::Limit,
            Decimal::from(10),
        );
        let timestamp = 1_735_801_200_000_000_000_i64;
        order.created_at = timestamp;
        order.updated_at = timestamp;

        assert_eq!(order.created_at_iso(), "2025-01-02T07:00:00Z");
        assert_eq!(order.updated_at_iso(), "2025-01-02T07:00:00Z");
    }

    #[cfg(feature = "python")]
    #[test]
    fn test_trade_timestamp_iso_getter() {
        let trade = Trade {
            id: "t1".to_string(),
            order_id: "o1".to_string(),
            symbol: "AAPL".to_string(),
            side: OrderSide::Buy,
            position_effect: PositionEffect::Auto,
            quantity: Decimal::from(10),
            price: Decimal::from(100),
            commission: Decimal::ZERO,
            timestamp: 1_735_801_200_000_000_000_i64,
            bar_index: 0,
            owner_strategy_id: None,
            raw_price: None,
        };

        assert_eq!(trade.timestamp_iso(), "2025-01-02T07:00:00Z");
    }

    fn pending_leg(id: &str, symbol: &str, side: OrderSide, graph: Option<&str>) -> Order {
        let mut order = Order::test_new(id, symbol, side, OrderType::Limit, Decimal::from(1000));
        order.graph_id = graph.map(str::to_string);
        order
    }

    fn kept_ids(orders: &[Order]) -> Vec<String> {
        dedup_oco_legs(orders.iter().collect(), larger_remaining)
            .into_iter()
            .map(|order| order.id.clone())
            .collect()
    }

    /// 同一 OCO 组同品种同方向的腿只留一条, 部分成交后取剩余量最大的那条。
    #[test]
    fn dedup_oco_legs_keeps_the_leg_with_the_largest_remaining() {
        let mut partly = pending_leg("a", "X", OrderSide::Sell, Some("oco:g"));
        partly.filled_quantity = Decimal::from(400);
        let whole = pending_leg("b", "X", OrderSide::Sell, Some("oco:g"));
        let plain = pending_leg("c", "X", OrderSide::Sell, None);

        assert_eq!(kept_ids(&[partly.clone(), whole.clone(), plain.clone()]), ["b", "c"]);
        assert_eq!(kept_ids(&[whole, partly, plain]), ["b", "c"]);
    }

    /// bracket 子单按进场单生成的 graph_id 合并; 同图但不是 OCO 组员(没有
    /// oco: 前缀、也不是 bracket 子单)的订单各算一次; 方向或品种不同不合并。
    #[test]
    fn dedup_oco_legs_only_merges_registered_oco_peers() {
        let mut stop = pending_leg("s", "X", OrderSide::Sell, Some("bracket-e"));
        stop.parent_order_id = Some("e".to_string());
        stop.order_role = OrderRole::StopLoss;
        let mut take = pending_leg("t", "X", OrderSide::Sell, Some("bracket-e"));
        take.parent_order_id = Some("e".to_string());
        take.order_role = OrderRole::TakeProfit;
        assert_eq!(kept_ids(&[stop, take]), ["s"]);

        let first = pending_leg("p1", "X", OrderSide::Sell, Some("plan-1"));
        let second = pending_leg("p2", "X", OrderSide::Sell, Some("plan-1"));
        assert_eq!(kept_ids(&[first, second]), ["p1", "p2"]);

        let mut mine = pending_leg("m", "X", OrderSide::Sell, Some("oco:g"));
        mine.owner_strategy_id = Some("a".to_string());
        let mut theirs = pending_leg("t", "X", OrderSide::Sell, Some("oco:g"));
        theirs.owner_strategy_id = Some("b".to_string());
        assert_eq!(kept_ids(&[mine, theirs]), ["m", "t"]);

        let buy = pending_leg("b", "X", OrderSide::Buy, Some("oco:g"));
        let sell = pending_leg("s", "X", OrderSide::Sell, Some("oco:g"));
        let other = pending_leg("o", "Y", OrderSide::Sell, Some("oco:g"));
        assert_eq!(kept_ids(&[buy, sell, other]), ["b", "s", "o"]);
    }
}
