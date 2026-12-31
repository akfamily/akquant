pub mod aggregator;
pub mod batch;
pub mod client;
pub mod columns;
pub mod compute;
pub mod feed;
pub mod parquet_stream;
#[cfg(feature = "python")]
pub mod python;
#[cfg(feature = "python")]
pub(crate) mod python_wait;
#[cfg(feature = "python")]
pub(crate) mod python_window;
pub mod window;

pub use aggregator::BarAggregator;
#[cfg(feature = "python")]
pub use batch::from_arrays;
pub use client::FeedAction;
#[cfg(feature = "python")]
pub use compute::{
    vec_cumsum, vec_ema, vec_log_returns, vec_returns, vec_rolling_max, vec_rolling_min,
    vec_rolling_std, vec_rolling_sum, vec_sma, vec_wma, vec_zscore,
};
pub use feed::DataFeed;
#[cfg_attr(not(any(feature = "python", test)), allow(unused_imports))]
pub use window::{WindowAggregator, WindowAggregatorSnapshot, WindowSubscription};
