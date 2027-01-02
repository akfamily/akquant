use super::*;

#[gen_stub_pymethods]
#[pymethods]
impl PyStrategyContext {
    /// 本次订单事件检查要通知策略的回调(框架内部使用).
    ///
    /// ``stage=0`` 处理主动撤单 / 拒单 / 过期; 这一段没有要通知的订单时, 在同一次
    /// 调用里接着处理新单 / 在途变化 / 离开在途 / 成交并返回 ``done=True``。
    /// ``stage=1`` 处理后一段(此时读本轮新单, 含第一段回调里下的单)。
    ///
    /// :param stage: 0 或 1
    /// :param finalized_limit: 终态留档上限
    /// :param trade_limit: 成交去重上限
    /// :return: None(无事件) 或 (``[(order, fire_reject), ...]``, ``[trade, ...]``, done)
    #[allow(clippy::type_complexity)]
    fn order_events(
        &self,
        stage: u8,
        finalized_limit: usize,
        trade_limit: usize,
    ) -> PyResult<Option<(Vec<(Order, bool)>, Vec<Trade>, bool)>> {
        self.with(|ctx| ctx.order_events(stage, finalized_limit, trade_limit))
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// 注册定时器.
    ///
    /// :param timestamp: 触发时间戳 (纳秒)
    /// :param payload: 携带的数据 (如回调函数名)
    fn schedule(&self, timestamp: i64, payload: String) -> PyResult<()> {
        // payload 校验(可能构造 Python 异常)在锁外做。
        crate::model::timer::check_user_timer_payload(&payload)?;
        self.with_mut(move |ctx| ctx.schedule(timestamp, payload));
        Ok(())
    }

    /// 记下一组刚登记的 OCO 订单, 让本次回调里的投影持仓立即按一组计算.
    ///
    /// 引擎要等回调返回后才登记 OCO 组并给成员写组号; 在那之前同一回调里接着调用
    /// ``close_position`` / ``order_target*`` 会把两张互斥的单各算一次。只记在本
    /// 上下文里、只影响投影持仓(可平持仓与 auto 拆腿不变), 下一次回调起以引擎
    /// 写入的组号为准。
    ///
    /// :param first_order_id: 第一张订单 ID
    /// :param second_order_id: 第二张订单 ID
    fn note_oco_group(&self, first_order_id: String, second_order_id: String) {
        self.with_mut(move |ctx| ctx.note_oco_group(first_order_id, second_order_id));
    }

    /// 取消订单.
    ///
    /// :param order_id: 订单 ID
    fn cancel_order(&self, order_id: String) {
        self.with_mut(move |ctx| ctx.cancel_order(order_id));
    }

    /// 买入下单.
    ///
    /// :param symbol: 标的代码
    /// :param quantity: 买入数量 (正数)
    /// :param price: 限价 (可选, 默认为 Market 单)
    /// :param time_in_force: 订单有效期 (可选, 默认 GTC)
    /// :param trigger_price: 触发价格 (可选, 用于止损/止盈单)
    /// :param tag: 订单标签 (可选)
    /// :param pre_reject_reason: 下单前检查给出的拒单原因 (可选); 给了则这张订单
    ///     直接登记为拒单, 不过风控、不撮合
    /// :return: 订单 ID
    #[pyo3(signature = (symbol, quantity, price=None, time_in_force=None, trigger_price=None, tag=None, order_type=None, trail_offset=None, trail_reference_price=None, fill_mode=None, fill_timer_timing=None, fill_slippage_type=None, fill_slippage_value=None, fill_commission_type=None, fill_commission_value=None, allow_quantity_auto_resize=false, position_effect=None, reduce_only=false, pre_reject_reason=None))]
    #[allow(clippy::too_many_arguments)]
    fn buy(
        &self,
        symbol: String,
        quantity: &Bound<'_, PyAny>,
        price: Option<&Bound<'_, PyAny>>,
        time_in_force: Option<TimeInForce>,
        trigger_price: Option<&Bound<'_, PyAny>>,
        tag: Option<String>,
        order_type: Option<OrderType>,
        trail_offset: Option<&Bound<'_, PyAny>>,
        trail_reference_price: Option<&Bound<'_, PyAny>>,
        fill_mode: Option<ExecutionMode>,
        fill_timer_timing: Option<String>,
        fill_slippage_type: Option<String>,
        fill_slippage_value: Option<&Bound<'_, PyAny>>,
        fill_commission_type: Option<String>,
        fill_commission_value: Option<&Bound<'_, PyAny>>,
        allow_quantity_auto_resize: bool,
        position_effect: Option<PositionEffect>,
        reduce_only: bool,
        pre_reject_reason: Option<String>,
    ) -> PyResult<String> {
        // 参数解析会调进 Python(extract_decimal), 全部在取上下文锁之前完成。
        let qty_decimal = extract_decimal(quantity)?;
        let price_decimal = if let Some(p) = price {
            Some(extract_decimal(p)?)
        } else {
            None
        };
        let trigger_decimal = if let Some(t) = trigger_price {
            Some(extract_decimal(t)?)
        } else {
            None
        };
        let trail_offset_decimal = if let Some(v) = trail_offset {
            Some(extract_decimal(v)?)
        } else {
            None
        };
        let trail_reference_decimal = if let Some(v) = trail_reference_price {
            Some(extract_decimal(v)?)
        } else {
            None
        };
        let resolved_order_type =
            order_type.unwrap_or(match (price.is_some(), trigger_price.is_some()) {
                (true, true) => OrderType::StopLimit,
                (false, true) => OrderType::StopMarket,
                (true, false) => OrderType::Limit,
                (false, false) => OrderType::Market,
            });
        let fill_policy_override = parse_order_fill_policy_override(fill_mode, fill_timer_timing)?;
        let (slippage_type_override, slippage_value_override) =
            parse_order_slippage_override(fill_slippage_type, fill_slippage_value)?;
        let (commission_type_override, commission_value_override) =
            parse_order_commission_override(fill_commission_type, fill_commission_value)?;

        let id = Uuid::new_v4().to_string();
        let order_id = id.clone();
        self.with_mut(move |ctx| {
            let order = Order {
                id: order_id,
                symbol,
                side: OrderSide::Buy,
                order_type: resolved_order_type,
                quantity: qty_decimal,
                price: price_decimal,
                time_in_force: time_in_force.unwrap_or(TimeInForce::GTC),
                trigger_price: trigger_decimal,
                trail_offset: trail_offset_decimal,
                trail_reference_price: trail_reference_decimal,
                fill_policy_override,
                slippage_type_override,
                slippage_value_override,
                commission_type_override,
                commission_value_override,
                graph_id: None,
                parent_order_id: None,
                order_role: crate::model::OrderRole::Standalone,
                position_effect: position_effect.unwrap_or_default(),
                status: crate::model::OrderStatus::New,
                filled_quantity: Decimal::ZERO,
                average_filled_price: None,
                created_at: ctx.current_time,
                updated_at: ctx.current_time,
                commission: Decimal::ZERO,
                tag: tag.unwrap_or_default(),
                reject_reason: String::new(),
                owner_strategy_id: ctx.strategy_id.clone(),
                allow_quantity_auto_resize,
                reduce_only,
            };
            ctx.submit_new_order(order, pre_reject_reason);
        });
        Ok(id)
    }

    /// 卖出下单.
    ///
    /// :param symbol: 标的代码
    /// :param quantity: 卖出数量 (正数)
    /// :param price: 限价 (可选, 默认为 Market 单)
    /// :param time_in_force: 订单有效期 (可选, 默认 GTC)
    /// :param trigger_price: 触发价格 (可选, 用于止损/止盈单)
    /// :param tag: 订单标签 (可选)
    /// :param pre_reject_reason: 下单前检查给出的拒单原因 (可选); 给了则这张订单
    ///     直接登记为拒单, 不过风控、不撮合
    /// :return: 订单 ID
    #[pyo3(signature = (symbol, quantity, price=None, time_in_force=None, trigger_price=None, tag=None, order_type=None, trail_offset=None, trail_reference_price=None, fill_mode=None, fill_timer_timing=None, fill_slippage_type=None, fill_slippage_value=None, fill_commission_type=None, fill_commission_value=None, position_effect=None, reduce_only=false, pre_reject_reason=None))]
    #[allow(clippy::too_many_arguments)]
    fn sell(
        &self,
        symbol: String,
        quantity: &Bound<'_, PyAny>,
        price: Option<&Bound<'_, PyAny>>,
        time_in_force: Option<TimeInForce>,
        trigger_price: Option<&Bound<'_, PyAny>>,
        tag: Option<String>,
        order_type: Option<OrderType>,
        trail_offset: Option<&Bound<'_, PyAny>>,
        trail_reference_price: Option<&Bound<'_, PyAny>>,
        fill_mode: Option<ExecutionMode>,
        fill_timer_timing: Option<String>,
        fill_slippage_type: Option<String>,
        fill_slippage_value: Option<&Bound<'_, PyAny>>,
        fill_commission_type: Option<String>,
        fill_commission_value: Option<&Bound<'_, PyAny>>,
        position_effect: Option<PositionEffect>,
        reduce_only: bool,
        pre_reject_reason: Option<String>,
    ) -> PyResult<String> {
        let qty_decimal = extract_decimal(quantity)?;
        let price_decimal = if let Some(p) = price {
            Some(extract_decimal(p)?)
        } else {
            None
        };
        let trigger_decimal = if let Some(t) = trigger_price {
            Some(extract_decimal(t)?)
        } else {
            None
        };
        let trail_offset_decimal = if let Some(v) = trail_offset {
            Some(extract_decimal(v)?)
        } else {
            None
        };
        let trail_reference_decimal = if let Some(v) = trail_reference_price {
            Some(extract_decimal(v)?)
        } else {
            None
        };
        let resolved_order_type =
            order_type.unwrap_or(match (price.is_some(), trigger_price.is_some()) {
                (true, true) => OrderType::StopLimit,
                (false, true) => OrderType::StopMarket,
                (true, false) => OrderType::Limit,
                (false, false) => OrderType::Market,
            });
        let fill_policy_override = parse_order_fill_policy_override(fill_mode, fill_timer_timing)?;
        let (slippage_type_override, slippage_value_override) =
            parse_order_slippage_override(fill_slippage_type, fill_slippage_value)?;
        let (commission_type_override, commission_value_override) =
            parse_order_commission_override(fill_commission_type, fill_commission_value)?;

        let id = Uuid::new_v4().to_string();
        let order_id = id.clone();
        self.with_mut(move |ctx| {
            let order = Order {
                id: order_id,
                symbol,
                side: OrderSide::Sell,
                order_type: resolved_order_type,
                quantity: qty_decimal,
                price: price_decimal,
                time_in_force: time_in_force.unwrap_or(TimeInForce::GTC),
                trigger_price: trigger_decimal,
                trail_offset: trail_offset_decimal,
                trail_reference_price: trail_reference_decimal,
                fill_policy_override,
                slippage_type_override,
                slippage_value_override,
                commission_type_override,
                commission_value_override,
                graph_id: None,
                parent_order_id: None,
                order_role: crate::model::OrderRole::Standalone,
                position_effect: position_effect.unwrap_or_default(),
                status: crate::model::OrderStatus::New,
                filled_quantity: Decimal::ZERO,
                average_filled_price: None,
                created_at: ctx.current_time,
                updated_at: ctx.current_time,
                commission: Decimal::ZERO,
                tag: tag.unwrap_or_default(),
                reject_reason: String::new(),
                owner_strategy_id: ctx.strategy_id.clone(),
                allow_quantity_auto_resize: false,
                reduce_only,
            };
            ctx.submit_new_order(order, pre_reject_reason);
        });
        Ok(id)
    }
}
