use super::span_covers_event;
use crate::model::TradingSession;

#[test]
fn span_covers_whole_bar_interval_only() {
    let seg = (100, 200, TradingSession::Continuous);
    // (100, 200] 整个落在 [100, 200) 的时段内（终点戳 bar 的最后一笔在 199）
    assert!(span_covers_event(seg, Some(100), 200));
    assert!(span_covers_event(seg, Some(150), 160));
    // 区间起点早于时段开始：与前一段有交集
    assert!(!span_covers_event(seg, Some(99), 150));
    // 区间终点越过时段结束
    assert!(!span_covers_event(seg, Some(150), 201));
    // 非法区间不命中缓存（交给解析器报错）
    assert!(!span_covers_event(seg, Some(160), 160));
}

#[test]
fn span_covers_point_but_not_closing_print_of_gap() {
    let seg = (100, 200, TradingSession::ClosingAuction);
    assert!(span_covers_event(seg, None, 101));
    assert!(span_covers_event(seg, None, 200));
    assert!(!span_covers_event(seg, None, 201));
    let gap = (200, 300, TradingSession::Closed);
    // ts - 1 = 200 恰是上一段结束：解析器归入上一段，缓存的间隙不算覆盖
    assert!(!span_covers_event(gap, None, 201));
    assert!(span_covers_event(gap, None, 202));
    assert!(span_covers_event(gap, None, 300));
    assert!(!span_covers_event(gap, None, 301));
}
