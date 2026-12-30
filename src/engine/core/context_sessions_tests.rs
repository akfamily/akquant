use super::Engine;
use crate::model::TradingSession;
use chrono::NaiveDate;

fn local_ns(y: i32, m: u32, d: u32, h: u32, mi: u32) -> i64 {
    crate::calendar::clock::LocalClock::new(Some("Asia/Shanghai"), 8 * 3600).local_to_nanos(
        NaiveDate::from_ymd_opt(y, m, d)
            .unwrap()
            .and_hms_opt(h, mi, 0)
            .unwrap(),
    )
}

#[test]
fn trading_day_before_first_open_resolves_instant_and_none_without_time() {
    let mut engine = Engine::new();
    // 无上下文时刻：None
    assert_eq!(engine.context_sessions().trading_day, None);
    // 首个交易日开日前（current_trading_day 为空）的 09:00：属当日
    engine
        .clock
        .update(local_ns(2024, 1, 2, 9, 0), TradingSession::Closed);
    assert!(engine.current_trading_day.is_none());
    assert_eq!(
        engine.context_sessions().trading_day,
        NaiveDate::from_ymd_opt(2024, 1, 2)
    );
    // 首日收盘后 15:30（仍未开日）：属下一交易日
    engine
        .clock
        .update(local_ns(2024, 1, 2, 15, 30), TradingSession::Closed);
    assert_eq!(
        engine.context_sessions().trading_day,
        NaiveDate::from_ymd_opt(2024, 1, 3)
    );
    // 查询不开日
    assert!(engine.current_trading_day.is_none());
}
