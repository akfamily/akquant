//! `StrategyContext` 的纯 Rust 核心方法。
//!
//! Python 侧的 [`PyStrategyContext`](crate::context::PyStrategyContext) 只是
//! `Arc<Mutex<StrategyContext>>` 的薄包装：pymethod 先锁句柄，再调用这里的方法。
//! 本文件不依赖 pyo3（不构造 `PyErr`、不碰 Python 对象），无 Python 构建下同样可用。

use super::*;

impl StrategyContext {
    // ---------------------------------------------------------------------
    // 订单 / 定时器 / 撤单（原 `context/py/orders.rs`）
    // ---------------------------------------------------------------------

    /// 本次订单事件检查要通知策略的回调(框架内部使用).
    ///
    /// ``stage=0`` 处理主动撤单 / 拒单 / 过期; 这一段没有要通知的订单时, 在同一次
    /// 调用里接着处理新单 / 在途变化 / 离开在途 / 成交并返回 ``done=True``。
    /// ``stage=1`` 处理后一段(此时读本轮新单, 含第一段回调里下的单)。
    ///
    /// 返回 ``Err(msg)`` 表示 ``stage`` 非法（Python 侧映射为 ValueError）。
    #[allow(clippy::type_complexity)]
    pub fn order_events(
        &self,
        stage: u8,
        finalized_limit: usize,
        trade_limit: usize,
    ) -> Result<Option<(Vec<(Order, bool)>, Vec<Trade>, bool)>, String> {
        use crate::order_ledger::{LedgerLimits, StageAInput, StageBInput};
        // simulate_ticks 的模拟 tick 步: 待派发的内容原样留到下一步(引擎不清空每步列表)。
        if self.hold_order_events && self.orders.is_empty() {
            return Ok(None);
        }
        let limits = LedgerLimits {
            finalized: finalized_limit,
            trade: trade_limit,
        };
        let ownership = self.slot_ownership.as_ref();
        let mut ledger = self.order_ledger.lock().expect("order_ledger 锁被污染");
        let stage_b = |ledger: &mut crate::order_ledger::OrderLedger| {
            ledger.stage_b(
                StageBInput {
                    new_orders: &self.orders,
                    active: &self.active_orders_arc,
                    trades: &self.recent_trades,
                    finalized: &self.recent_finalized_orders,
                },
                ownership,
                limits,
            )
        };
        let pack = |events: Vec<crate::order_ledger::OrderEvent>| {
            events
                .into_iter()
                .map(|e| (e.order, e.fire_reject))
                .collect::<Vec<_>>()
        };
        match stage {
            0 => {
                let first = ledger.stage_a(
                    StageAInput {
                        canceled_ids: &self.canceled_order_ids,
                        active: &self.active_orders_arc,
                        rejected: &self.recent_rejected_orders,
                        expired: &self.recent_expired_orders,
                    },
                    ownership,
                    limits,
                );
                if !first.is_empty() {
                    return Ok(Some((pack(first), Vec::new(), false)));
                }
                let (events, trades) = stage_b(&mut ledger);
                if events.is_empty() && trades.is_empty() {
                    return Ok(None);
                }
                Ok(Some((pack(events), trades, true)))
            }
            1 => {
                let (events, trades) = stage_b(&mut ledger);
                if events.is_empty() && trades.is_empty() {
                    return Ok(None);
                }
                Ok(Some((pack(events), trades, true)))
            }
            other => Err(format!("order_events 的 stage 只能是 0 或 1, 收到 {other}")),
        }
    }

    /// 注册定时器（`payload` 的保留前缀校验由 Python 入口在锁外完成）。
    pub fn schedule(&mut self, timestamp: i64, payload: String) {
        let normalized = if timestamp.abs() < 1_000_000_000_000 {
            timestamp * 1_000_000_000
        } else {
            timestamp
        };
        if let Ok(mut timers) = self.timers_arc.write() {
            timers.push(Timer {
                timestamp: normalized,
                payload,
                owner: self.strategy_id.clone(),
            });
        }
    }

    /// 记下一组刚登记的 OCO 订单, 让本次回调里的投影持仓立即按一组计算.
    pub fn note_oco_group(&mut self, first_order_id: String, second_order_id: String) {
        self.noted_oco_pairs.push((first_order_id, second_order_id));
    }

    /// 取消订单.
    pub fn cancel_order(&mut self, order_id: String) {
        if !self
            .canceled_order_ids
            .iter()
            .any(|existing| existing == &order_id)
        {
            self.canceled_order_ids.push(order_id.clone());
        }
        if let Ok(mut canceled) = self.canceled_order_ids_arc.write()
            && !canceled.iter().any(|existing| existing == &order_id)
        {
            canceled.push(order_id);
        }
    }

    // ---------------------------------------------------------------------
    // 账户视图 / 绩效统计（原 `context/py/accounts.rs`）
    // ---------------------------------------------------------------------

    /// 运行时绩效统计的数值（`PyStrategyContext::strategy_stats` 转成 dict）。
    pub fn strategy_stats_values(&self) -> crate::analysis::StrategyStatsValues {
        crate::analysis::compute_strategy_stats(
            &self.stats_state,
            Some(self.current_time),
            self.stats_equity,
            self.account_unrealized_pnl,
        )
    }

    /// 在途订单预占的资金。延后计算的情形下第一次读取时算出并记住。
    pub fn account_frozen_cash(&self) -> f64 {
        *self.frozen_cash_value.get_or_init(|| {
            let Some(inputs) = &self.frozen_cash_inputs else {
                return 0.0;
            };
            let prices = self.last_prices.read().expect("last_prices 读锁被污染");
            let value = crate::account::frozen_cash(
                &self.positions,
                &self.active_orders_arc,
                &prices,
                &inputs.instruments,
                inputs.stock_margin_ratio_override,
                inputs.option_portfolio_margin,
            )
            .to_f64()
            .unwrap_or_default();
            #[cfg(debug_assertions)]
            debug_assert_eq!(
                value, inputs.expected,
                "延后计算的冻结资金与引擎当场算出的不一致"
            );
            value
        })
    }

    /// 可用买入力:现金 + 本回调及既有挂单的净预期回笼,投影后按风控口径
    /// 计算 free_margin × (1 - safety_margin)。用于在同一 on_bar 内、卖出后
    /// 为买单定量(卖出资金当日可复用)。
    pub fn buying_power(&self) -> f64 {
        let portfolio = crate::portfolio::Portfolio {
            cash: self.cash,
            positions: self.positions.clone(),
            available_positions: self.available_positions.clone(),
        };
        let mut pending: Vec<Order> =
            Vec::with_capacity(self.active_orders_arc.len() + self.orders.len());
        pending.extend(self.active_orders_arc.iter().cloned());
        // 被下单前检查拒掉的订单不会成交, 不占买入力
        pending.extend(
            self.orders
                .iter()
                .filter(|order| !self.pre_rejected_order_ids.contains(&order.id))
                .cloned(),
        );
        let prices = self.last_prices.read().expect("last_prices 读锁被污染");
        let projected = crate::risk::common::project_active_orders_into(
            &portfolio,
            &pending,
            &prices,
            &self.instruments,
        );
        let stock_ratio_override = if self.risk_config.is_margin_account() {
            Some(self.risk_config.stock_initial_margin_ratio())
        } else {
            None
        };
        // 保证金账户里已有的期货持仓只计浮动盈亏, 不计名义市值(与 get_account 同口径)
        let futures_notional = crate::account::futures_margin_notional(
            &self.positions,
            &prices,
            &self.instruments,
            &self.risk_config,
        );
        let futures_correction = if self.risk_config.is_margin_account() {
            Decimal::from_f64(self.account_unrealized_pnl).unwrap_or(Decimal::ZERO)
                - futures_notional
        } else {
            Decimal::ZERO
        };
        let free_margin = projected.calculate_free_margin_with_stock_ratio(
            &prices,
            &self.instruments,
            stock_ratio_override,
        ) + futures_correction;
        let safety = Decimal::from_f64(self.risk_config.safety_margin).unwrap_or(Decimal::ZERO);
        let factor = (Decimal::ONE - safety).max(Decimal::ZERO);
        free_margin
            .checked_mul(factor)
            .unwrap_or(Decimal::ZERO)
            .max(Decimal::ZERO)
            .to_f64()
            .unwrap_or_default()
    }

    /// 获取投影持仓:结算仓叠加**全部**在途单的预期效果.
    pub(in crate::context) fn get_projected_position(&self, symbol: String) -> f64 {
        self.project_pending_position(&symbol, false, false)
            .to_f64()
            .unwrap_or_default()
    }

    /// 投影持仓, 但不计给定订单号的在途单: 等于"先撤掉这些单"之后的投影持仓.
    pub(in crate::context) fn get_projected_position_excluding(
        &self,
        symbol: String,
        order_ids: Vec<String>,
    ) -> f64 {
        self.project_pending_position_excluding(&symbol, false, false, &order_ids)
            .to_f64()
            .unwrap_or_default()
    }

    // ---------------------------------------------------------------------
    // 历史查询 / 订单查询（原 `context/py/history_api.rs`）
    // ---------------------------------------------------------------------

    /// 按订单号查订单(本槽账本在途 → 上下文在途 → 终态留档).
    pub fn find_order(&self, order_id: &str) -> Option<Order> {
        self.order_ledger
            .lock()
            .expect("order_ledger 锁被污染")
            .find(order_id, &self.active_orders_arc)
    }

    /// 把历史缓冲区的保留长度加到至少 ``capacity``(只增不减, 已有数据保留).
    pub fn ensure_history_capacity(&self, capacity: usize) -> bool {
        match &self.history_buffer {
            Some(buffer) => buffer
                .write()
                .expect("history_buffer 写锁被污染")
                .ensure_capacity(capacity),
            None => false,
        }
    }

    /// 整体替换若干标的的 K 线历史, 返回回放序列.
    ///
    /// 详见 `PyStrategyContext::replace_bar_history`（Python 文档）。
    #[allow(clippy::type_complexity)]
    pub(in crate::context) fn replace_bar_history(
        &self,
        bars: Vec<Bar>,
        window_seed: Option<Vec<Bar>>,
    ) -> crate::error::Result<(Vec<Bar>, Vec<(String, Option<String>, i64, usize)>)> {
        let (Some(buffer_lock), Some(aggregator_lock)) =
            (&self.history_buffer, &self.window_aggregator)
        else {
            return Err(crate::error::AkQuantError::Unknown(
                "replace_bar_history: 上下文未绑定引擎的历史缓冲".to_string(),
            ));
        };
        let mut depth_by_symbol: HashMap<&str, usize> = HashMap::new();
        let mut first_ts: HashMap<String, i64> = HashMap::new();
        let mut last_ts: HashMap<String, i64> = HashMap::new();
        for bar in &bars {
            *depth_by_symbol.entry(bar.symbol.as_str()).or_insert(0) += 1;
            last_ts
                .entry(bar.symbol.clone())
                .and_modify(|ts| *ts = (*ts).max(bar.timestamp))
                .or_insert(bar.timestamp);
            first_ts
                .entry(bar.symbol.clone())
                .and_modify(|ts| *ts = (*ts).min(bar.timestamp))
                .or_insert(bar.timestamp);
        }
        let mut fresh_seed: HashMap<String, Vec<Bar>> = HashMap::new();
        for bar in window_seed.unwrap_or_default() {
            fresh_seed.entry(bar.symbol.clone()).or_default().push(bar);
        }
        let depth = depth_by_symbol.values().copied().max().unwrap_or(0);
        // 加锁顺序与引擎写入路径一致: 先历史缓冲, 后窗口聚合器。
        let mut buffer = buffer_lock.write().expect("history_buffer 写锁被污染");
        let mut aggregator = aggregator_lock
            .write()
            .expect("window_aggregator 写锁被污染");
        buffer.ensure_capacity(depth);
        let mut symbols: Vec<String> = depth_by_symbol.keys().map(|s| s.to_string()).collect();
        symbols.sort();
        drop(depth_by_symbol);
        let mut taken = Vec::new();
        for symbol in &symbols {
            for (freq, timestamps) in buffer.take_bar_history(symbol) {
                taken.push((symbol.clone(), freq, timestamps));
            }
            aggregator.discard_forming(symbol);
        }
        // 做过日线预热的标的: 先由账本重建新数据之前的日线、周线、月线窗口。
        let mut events = Vec::new();
        for symbol in &symbols {
            let boundary = first_ts.get(symbol).copied().unwrap_or(i64::MAX);
            let through = last_ts.get(symbol).copied().unwrap_or(boundary);
            for window_bar in
                aggregator.reseed(symbol, boundary, through, fresh_seed.remove(symbol))
            {
                buffer.update_window(&window_bar);
                events.push(window_bar);
            }
        }
        events.extend(crate::history::feed_bars(
            &mut buffer,
            &mut aggregator,
            bars,
            |_, _, _, _| {},
        ));
        let mut tails: HashMap<(&str, Option<&str>), i64> = HashMap::new();
        for event in &events {
            tails.insert(
                (event.symbol.as_str(), event.freq.as_deref()),
                event.timestamp,
            );
        }
        for symbol in &symbols {
            if let Some(&tail) = tails.get(&(symbol.as_str(), None)) {
                buffer.mark_replaced(symbol, tail);
            }
        }
        let previous = taken
            .into_iter()
            .map(|(symbol, freq, timestamps)| {
                let last = timestamps.back().copied().unwrap_or(i64::MIN);
                let dropped = match tails.get(&(symbol.as_str(), freq.as_deref())) {
                    Some(&tail) => timestamps.iter().filter(|ts| **ts > tail).count(),
                    None => timestamps.len(),
                };
                (symbol, freq, last, dropped)
            })
            .collect();
        Ok((events, previous))
    }

    /// 某个标的基础周期 K 线历史的全部时间戳(纳秒, 升序).
    pub(in crate::context) fn bar_history_timestamps(&self, symbol: &str) -> Option<Vec<i64>> {
        let buffer = self
            .history_buffer
            .as_ref()?
            .read()
            .expect("history_buffer 读锁被污染");
        let history = buffer.get_history(symbol)?;
        Some(history.view().timestamps().collect())
    }

    /// 某标的某周期正在形成、尚未闭合的窗口快照; 无则 None。不触发回调。
    pub fn current_window(&self, symbol: &str, freq: &str) -> Option<Bar> {
        let lock = self.window_aggregator.as_ref()?;
        let aggregator = lock.read().ok()?;
        aggregator.current(symbol, freq)
    }

    // ---------------------------------------------------------------------
    // 交易日 / 交易时段（原 `context/py/session.rs`）
    // ---------------------------------------------------------------------

    /// 品种此刻的交易时段，与撮合同口径：本时间片已解析的优先（含 bar 区间信息）；
    /// 否则当前事件为 bar 时按其区间解析（假定同周期），其他事件按当前时刻解析；
    /// 解析失败或无解析器时为 Continuous。
    pub fn session_of(&self, symbol: &str) -> TradingSession {
        self.with_session_view(|view| {
            if self.sessions.event_at_instant {
                return view.session_at_point(symbol, self.current_time);
            }
            view.session_for_interval(
                symbol,
                self.sessions.event_interval_start,
                self.current_time,
            )
        })
    }

    /// 是否为会话交易日历上的交易日（无解析器时为 False）。
    pub fn is_trading_day(&self, day: chrono::NaiveDate) -> bool {
        self.sessions
            .session_resolver
            .as_deref()
            .is_some_and(|r| r.is_session_day(day))
    }

    /// 会话交易日历上 ``day`` 之后的下一个交易日；超出日历范围或无解析器时为 None。
    pub fn next_trading_day(&self, day: chrono::NaiveDate) -> Option<chrono::NaiveDate> {
        self.sessions
            .session_resolver
            .as_deref()
            .and_then(|r| r.next_session_day(day).ok())
    }

    /// 会话日历是否为全日历兜底（未传 ``trading_calendar`` 且在用时段表全是
    /// ALWAYS_OPEN 这类每天都开的表，周末也算交易日）；无解析器时为 False。
    pub fn uses_all_days_calendar(&self) -> bool {
        self.sessions
            .session_resolver
            .as_deref()
            .is_some_and(|r| r.uses_all_days_fallback())
    }
}
