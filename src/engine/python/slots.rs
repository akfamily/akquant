use super::*;

#[gen_stub_pymethods]
#[pymethods]
impl Engine {
    fn get_default_strategy_id(&self) -> Option<String> {
        self.default_strategy_id.clone()
    }

    fn register_oco_group(
        &mut self,
        group_id: String,
        first_order_id: String,
        second_order_id: String,
    ) {
        self.state
            .order_manager
            .register_oco_group(group_id, first_order_id, second_order_id);
    }

    #[allow(clippy::too_many_arguments)]
    fn register_bracket_plan(
        &mut self,
        entry_order_id: String,
        stop_trigger_price: Option<f64>,
        take_profit_price: Option<f64>,
        time_in_force: Option<crate::model::TimeInForce>,
        stop_tag: Option<String>,
        take_profit_tag: Option<String>,
    ) {
        let stop_trigger_decimal = stop_trigger_price.and_then(rust_decimal::Decimal::from_f64);
        let take_profit_decimal = take_profit_price.and_then(rust_decimal::Decimal::from_f64);
        self.state.order_manager.register_bracket_plan(
            entry_order_id,
            stop_trigger_decimal,
            take_profit_decimal,
            time_in_force.unwrap_or(crate::model::TimeInForce::GTC),
            stop_tag,
            take_profit_tag,
        );
    }

    fn get_strategy_slot_ids(&self) -> Vec<String> {
        self.strategy_slots
            .iter()
            .map(|slot| slot.strategy_id.clone())
            .collect()
    }

    fn get_strategy_slots(&self) -> Vec<String> {
        self.get_strategy_slot_ids()
    }

    fn get_active_strategy_slot(&self) -> usize {
        self.active_strategy_slot
    }

    fn set_strategy_slots(&mut self, slot_ids: Vec<String>) -> PyResult<()> {
        if slot_ids.is_empty() {
            return Err(PyValueError::new_err("slot_ids cannot be empty"));
        }
        let mut normalized = Vec::with_capacity(slot_ids.len());
        for id in slot_ids {
            let trimmed = id.trim();
            if trimmed.is_empty() {
                return Err(PyValueError::new_err("slot id cannot be empty"));
            }
            if normalized.iter().any(|v: &String| v == trimmed) {
                return Err(PyValueError::new_err(format!(
                    "duplicated slot id: {}",
                    trimmed
                )));
            }
            normalized.push(trimmed.to_string());
        }
        self.strategy_slots = normalized
            .into_iter()
            .map(|strategy_id| StrategySlot { strategy_id })
            .collect();
        self.active_strategy_slot = 0;
        self.default_strategy_id = self
            .strategy_slots
            .first()
            .map(|slot| slot.strategy_id.clone());
        self.strategy_contexts = (0..self.strategy_slots.len()).map(|_| None).collect();
        self.strategy_context_py = (0..self.strategy_slots.len()).map(|_| None).collect();
        self.strategy_slot_strategies = (0..self.strategy_slots.len()).map(|_| None).collect();
        Ok(())
    }

    fn set_strategy_for_slot(&mut self, slot_index: usize, strategy: Py<PyAny>) -> PyResult<()> {
        self.ensure_strategy_context_capacity();
        if slot_index >= self.strategy_slots.len() {
            return Err(PyValueError::new_err(format!(
                "slot_index out of range: {}",
                slot_index
            )));
        }
        self.strategy_slot_strategies[slot_index] = Some(PyStrategy::handle(strategy));
        self.strategy_contexts[slot_index] = None;
        self.strategy_context_py[slot_index] = None;
        Ok(())
    }

    fn clear_strategy_for_slot(&mut self, slot_index: usize) -> PyResult<()> {
        self.ensure_strategy_context_capacity();
        if slot_index >= self.strategy_slots.len() {
            return Err(PyValueError::new_err(format!(
                "slot_index out of range: {}",
                slot_index
            )));
        }
        self.strategy_slot_strategies[slot_index] = None;
        self.strategy_contexts[slot_index] = None;
        self.strategy_context_py[slot_index] = None;
        Ok(())
    }
}
