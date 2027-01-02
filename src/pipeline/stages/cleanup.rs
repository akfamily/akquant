use crate::engine::Engine;
use crate::pipeline::processor::{Processor, ProcessorResult};

pub struct CleanupProcessor;

impl Processor for CleanupProcessor {
    fn process(
        &mut self,
        engine: &mut Engine,
        _strategy: &crate::engine::strategy_handler::StrategyHandle,
    ) -> crate::error::Result<ProcessorResult> {
        engine.state.order_manager.cleanup_finished_orders();
        Ok(ProcessorResult::Next)
    }
}
