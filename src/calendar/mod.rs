//! 交易时段、交易日与 bar 区间的统一底座。
//!
//! 设计见 `docs/superpowers/specs/2026-10-23-trading-session-calendar-design.md` §4.1。

pub(crate) mod clock;
pub mod cn_exchange;
#[cfg(feature = "python")]
pub(crate) mod python;
pub mod resolver;
pub mod schedule;
pub mod trading_calendar;
