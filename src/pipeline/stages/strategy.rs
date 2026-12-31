use crate::engine::Engine;
use crate::event::Event;
use crate::pipeline::processor::{Processor, ProcessorResult};
use pyo3::prelude::*;
use rust_decimal::prelude::*;
use std::sync::Arc;

pub struct StrategyProcessor;

pub(crate) fn apply_pending_engine_plans(
    engine: &mut Engine,
    plans: Option<crate::engine::core::PendingEnginePlans>,
) {
    let Some(plans) = plans else {
        return;
    };
    for (group_id, first_order_id, second_order_id) in plans.oco_groups {
        engine
            .state
            .order_manager
            .register_oco_group(group_id, first_order_id, second_order_id);
    }
    for (
        entry_order_id,
        stop_trigger_price,
        take_profit_price,
        time_in_force,
        stop_tag,
        take_profit_tag,
    ) in plans.bracket_plans
    {
        let stop_trigger_decimal = stop_trigger_price.and_then(rust_decimal::Decimal::from_f64);
        let take_profit_decimal = take_profit_price.and_then(rust_decimal::Decimal::from_f64);
        engine.state.order_manager.register_bracket_plan(
            entry_order_id,
            stop_trigger_decimal,
            take_profit_decimal,
            time_in_force.unwrap_or(crate::model::TimeInForce::GTC),
            stop_tag,
            take_profit_tag,
        );
    }
}

/// 带所属策略的定时器应派给哪个槽位。`owner` 为 `None`(引擎生成或
/// `Engine.add_timer` 登记)时返回 `None`, 表示派给所有槽位; 所属策略不在任何
/// 槽位时派给默认槽位, 并对每个 owner 告警一次。
pub(crate) fn timer_target_slot(engine: &mut Engine, event: &Event) -> Option<usize> {
    let Event::Timer(timer) = event else {
        return None;
    };
    let owner = timer.owner.as_deref()?;
    if let Some(index) = engine
        .strategy_slots
        .iter()
        .position(|slot| slot.strategy_id == owner)
    {
        return Some(index);
    }
    let default_index = engine
        .default_strategy_id
        .as_deref()
        .and_then(|id| {
            engine
                .strategy_slots
                .iter()
                .position(|slot| slot.strategy_id == id)
        })
        .unwrap_or(0);
    if engine.warned_orphan_timer_owners.insert(owner.to_string()) {
        log::warn!(
            "定时器 {:?} 的所属策略 {:?} 不在任何策略槽位中, 已改派给默认槽位; 请确认该策略 id 已通过 strategies_by_slot 登记",
            timer.payload,
            owner
        );
    }
    Some(default_index)
}

impl Processor for StrategyProcessor {
    fn process(
        &mut self,
        engine: &mut Engine,
        py: Python<'_>,
        strategy: &crate::engine::strategy_handler::StrategyHandle,
    ) -> PyResult<ProcessorResult> {
        // 上一次策略回调留下的延迟撤单已由紧随其后的 ChannelProcessor 处理完。
        debug_assert!(
            engine.deferred_cancels.is_empty(),
            "deferred_cancels 应在每次策略回调之后的 ChannelProcessor 里清空"
        );
        if let Some(event) = engine.current_event.clone() {
            engine.ensure_strategy_slot_exists();
            engine.ensure_strategy_context_capacity();
            let slot_count = engine.strategy_slots.len();
            // 本周期内已知的挂单:引擎既有 active_orders,加上**前面 slot 刚提交**
            // 的单。后者要在 slot 之间累加,否则多策略下 slot 1 看不到 slot 0 本
            // 周期的平仓单——而 ctx.positions 是账户级全局,两边口径必须一致,
            // 否则 auto 拆腿/目标仓位的投影会漏掉别的策略的减仓意图。
            // 单策略槽不需要跨槽累加: 直接克隆一次进 `Arc`, 省掉 `cycle_orders` 那份副本。
            let mut cycle_orders = if slot_count > 1 {
                engine.state.order_manager.active_orders.clone()
            } else {
                Vec::new()
            };
            let mut active_orders = Arc::new(if slot_count > 1 {
                cycle_orders.clone()
            } else {
                engine.state.order_manager.active_orders.clone()
            });
            let step_trades = engine.state.order_manager.current_step_trades.clone();
            let step_rejected_orders = engine
                .state
                .order_manager
                .current_step_rejected_orders
                .clone();

            // 带所属策略的定时器只调所属槽位的 on_timer; 其余槽位只刷订单回调。
            let timer_target = timer_target_slot(engine, &event);
            // simulate_ticks: 本步(模拟 tick)是否把订单回调留到下一步(spec S8)。
            let hold = engine.hold_order_events_on_step();

            for slot_index in 0..slot_count {
                let deliver_timer = timer_target.is_none_or(|target| target == slot_index);
                let slot_strategy = engine.strategy_for_slot(slot_index, strategy);
                let (new_orders, new_timers, canceled_ids, plans) = engine.call_strategy_for_slot(
                    py,
                    &slot_strategy,
                    &event,
                    slot_index,
                    active_orders.clone(),
                    step_trades.clone(),
                    step_rejected_orders.clone(),
                    deliver_timer,
                )?;
                apply_pending_engine_plans(engine, plans);

                for id in canceled_ids {
                    engine.request_strategy_cancel(id);
                }
                // 只有多策略才需要在 slot 间累加(单策略下无后续 slot 会读它),
                // 避免为单策略回测多付一次 Vec 克隆。
                //
                // 取本 slot Context 的 `orders` 而非上面的 `new_orders`:回测下
                // Context 带 `event_tx`,下单直接进事件通道,`orders_arc` 恒空,
                // `new_orders` 因此取不到东西;而 `StrategyContext::buy/sell` 无论
                // 走哪条路都会先 push 进 `orders`(每周期由 update_state 清空)。
                if slot_count > 1 {
                    if let Some(Some(slot_ctx)) = engine.strategy_contexts.get(slot_index) {
                        let ctx_ref = slot_ctx.lock().expect("strategy context 锁被污染");
                        cycle_orders.extend(ctx_ref.orders.iter().cloned());
                    }
                    active_orders = Arc::new(cycle_orders.clone());
                }
                for order in new_orders {
                    let _ = engine.event_manager.send(Event::OrderRequest(order));
                }
                for t in new_timers {
                    engine.timers.push(t);
                }
            }
            // 基础事件回调之后、同一时间步内派发本步闭合的窗口 bar(规格 5.4)。
            if !engine.pending_window_bars.is_empty() {
                let bars = std::mem::take(&mut engine.pending_window_bars);
                engine.dispatch_window_bars(py, strategy, bars)?;
            }
            // 有槽位把订单回调留到了下一步(回调里没下单): 每步列表原样留给下一步。
            // 已派发过的槽位下一步再看到同样的内容不会重复回调(订单账本按状态指纹
            // 与成交指纹去重)。
            let held = hold
                && engine
                    .strategy_contexts
                    .iter()
                    .flatten()
                    .any(|ctx| {
                        ctx.lock()
                            .expect("strategy context 锁被污染")
                            .orders
                            .is_empty()
                    });
            if !held {
                engine.state.order_manager.current_step_trades.clear();
                engine
                    .state
                    .order_manager
                    .current_step_rejected_orders
                    .clear();
                engine
                    .state
                    .order_manager
                    .current_step_expired_orders
                    .clear();
                engine
                    .state
                    .order_manager
                    .current_step_finalized_orders
                    .clear();
            }
            // 本步派发过订单回调: 已离开在途的 tick 通道订单, 终态已随本步送达。
            if !hold && !engine.sim_tick_open_orders.is_empty() {
                let active: std::collections::HashSet<&str> = engine
                    .state
                    .order_manager
                    .active_orders
                    .iter()
                    .map(|o| o.id.as_str())
                    .collect();
                engine
                    .sim_tick_open_orders
                    .retain(|id| active.contains(id.as_str()));
            }
        }
        Ok(ProcessorResult::Next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::core::StrategySlot;
    use crate::model::Timer;

    fn timer(owner: Option<&str>) -> Event {
        Event::Timer(Timer {
            timestamp: 1,
            payload: "t".to_string(),
            owner: owner.map(ToOwned::to_owned),
        })
    }

    #[test]
    fn timer_target_slot_follows_owner() {
        let mut engine = Engine::new();
        engine.strategy_slots = ["main", "b"]
            .iter()
            .map(|id| StrategySlot {
                strategy_id: id.to_string(),
            })
            .collect();
        engine.default_strategy_id = Some("main".to_string());
        // 无 owner(引擎生成/add_timer): 派给所有槽位
        assert_eq!(timer_target_slot(&mut engine, &timer(None)), None);
        assert_eq!(timer_target_slot(&mut engine, &timer(Some("b"))), Some(1));
        assert_eq!(
            timer_target_slot(&mut engine, &timer(Some("main"))),
            Some(0)
        );
        // 不在任何槽位: 改派默认槽位, 只告警一次
        assert_eq!(timer_target_slot(&mut engine, &timer(Some("zzz"))), Some(0));
        assert_eq!(timer_target_slot(&mut engine, &timer(Some("zzz"))), Some(0));
        assert_eq!(engine.warned_orphan_timer_owners.len(), 1);
    }
}
