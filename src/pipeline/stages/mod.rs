mod channel;
mod cleanup;
mod data;
mod execution;
mod shared;
mod sim_ticks;
mod statistics;
pub(crate) mod strategy;

pub use channel::ChannelProcessor;
pub use cleanup::CleanupProcessor;
pub use data::DataProcessor;
pub use execution::ExecutionProcessor;
pub use shared::ExecutionPhase;
pub use statistics::StatisticsProcessor;
pub use strategy::StrategyProcessor;

#[cfg(test)]
#[cfg(feature = "python")]
mod tests;
