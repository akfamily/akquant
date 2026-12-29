use super::*;
use chrono::TimeZone;
use rust_decimal::Decimal;
use std::collections::HashMap;

/// 窗口订阅参数：(周期, 时段过滤)。
type SubSpec<'a> = (&'a str, Option<Vec<(String, String)>>);

fn ns(y: i32, mo: u32, d: u32, h: u32, mi: u32) -> i64 {
    chrono_tz::Asia::Shanghai
        .with_ymd_and_hms(y, mo, d, h, mi, 0)
        .unwrap()
        .timestamp_nanos_opt()
        .unwrap()
}

fn bar(ts: i64, close: i64, symbol: &str) -> Bar {
    let mut extra = HashMap::new();
    extra.insert("factor".to_string(), 1.0);
    Bar {
        timestamp: ts,
        open: Decimal::from(close),
        high: Decimal::from(close + 1),
        low: Decimal::from(close - 1),
        close: Decimal::from(close),
        volume: Decimal::from(10),
        symbol: symbol.to_string(),
        extra: extra.into(),
        freq: None,
        interval_start: None,
    }
}

fn agg(subs: &[SubSpec<'_>], base: Option<u32>) -> WindowAggregator {
    let mut a = WindowAggregator::with_clock(Some("Asia/Shanghai"), 28800);
    let parsed = subs
        .iter()
        .map(|(f, s)| WindowSubscription::parse(None, f, s.clone()).unwrap())
        .collect();
    a.configure(parsed, base).unwrap();
    a
}

#[test]
fn parse_accepts_min_hour_day_and_rejects_others() {
    assert_eq!(WindowFreq::parse("5min").unwrap(), WindowFreq::Minutes(5));
    assert_eq!(WindowFreq::parse("1H").unwrap(), WindowFreq::Hours(1));
    assert_eq!(WindowFreq::parse("1d").unwrap(), WindowFreq::Day);
    assert!(WindowFreq::parse("30s").is_err());
    assert!(WindowFreq::parse("2d").is_err());
    assert!(WindowFreq::parse("1q").is_err());
    assert!(WindowFreq::parse("0min").is_err());
}

#[test]
fn parse_accepts_week_and_month_only_as_single_period() {
    assert_eq!(WindowFreq::parse("1w").unwrap(), WindowFreq::Week);
    assert_eq!(WindowFreq::parse("1MON").unwrap(), WindowFreq::Month);
    assert!(WindowFreq::parse("2w").is_err());
    assert!(WindowFreq::parse("3mon").is_err());
    assert!(WindowFreq::parse("1m").is_err());
    assert!(WindowFreq::parse("1q").is_err());
}

/// 喂入各日 15:00 的日线 bar(收盘价 = 日期号), 返回闭合窗口。
fn feed_days(a: &mut WindowAggregator, symbol: &str, days: &[(i32, u32, u32)]) -> Vec<Bar> {
    let mut out = Vec::new();
    for &(y, m, d) in days {
        out.extend(a.update(&bar(ns(y, m, d, 15, 0), i64::from(d), symbol)));
    }
    out
}

#[test]
fn week_window_closes_at_last_trading_day_close() {
    let mut a = resolved_agg(&[("1w", None)], vec![], "S", AssetType::Stock);
    // 2024-01-01 元旦休市: 当周交易日为 01-02 ～ 01-05
    let closed = feed_days(&mut a, "S", &[(2024, 1, 2), (2024, 1, 3), (2024, 1, 4)]);
    assert!(closed.is_empty());
    let cur = a.current("S", "1w").unwrap();
    assert_eq!(
        cur.timestamp,
        ns(2024, 1, 5, 15, 0),
        "标签为当周最后交易日收盘"
    );
    let closed = feed_days(&mut a, "S", &[(2024, 1, 5)]);
    assert_eq!(closed.len(), 1, "周五收盘那根即时闭合");
    let w = &closed[0];
    assert_eq!(w.freq.as_deref(), Some("1w"));
    assert_eq!(w.timestamp, ns(2024, 1, 5, 15, 0));
    assert_eq!(w.interval_start, Some(ns(2023, 12, 29, 15, 0)));
    assert_eq!(w.open, Decimal::from(2));
    assert_eq!(w.high, Decimal::from(6));
    assert_eq!(w.low, Decimal::from(1));
    assert_eq!(w.close, Decimal::from(5));
    assert_eq!(w.volume, Decimal::from(40));
    assert!(a.current("S", "1w").is_none());
}

#[test]
fn week_window_closes_early_before_holiday() {
    // 2024-04-04(周四)、04-05(周五)清明休市: 当周在周三 04-03 收盘
    let mut a = resolved_agg(&[("1w", None)], vec![], "S", AssetType::Stock);
    let closed = feed_days(&mut a, "S", &[(2024, 4, 1), (2024, 4, 2), (2024, 4, 3)]);
    assert_eq!(closed.len(), 1);
    assert_eq!(closed[0].timestamp, ns(2024, 4, 3, 15, 0));
    assert_eq!(closed[0].interval_start, Some(ns(2024, 3, 29, 15, 0)));
}

#[test]
fn month_window_from_minute_bars() {
    let mut a = resolved_agg(&[("1mon", None)], vec![], "S", AssetType::Stock);
    assert!(a.update(&bar(ns(2024, 1, 2, 9, 31), 10, "S")).is_empty());
    assert!(a.update(&bar(ns(2024, 1, 30, 14, 59), 12, "S")).is_empty());
    assert!(a.update(&bar(ns(2024, 1, 31, 14, 59), 11, "S")).is_empty());
    assert_eq!(
        a.current("S", "1mon").unwrap().timestamp,
        ns(2024, 1, 31, 15, 0)
    );
    let closed = a.update(&bar(ns(2024, 1, 31, 15, 0), 13, "S"));
    assert_eq!(closed.len(), 1);
    assert_eq!(closed[0].timestamp, ns(2024, 1, 31, 15, 0));
    assert_eq!(closed[0].interval_start, Some(ns(2023, 12, 29, 15, 0)));
    assert_eq!(closed[0].volume, Decimal::from(40));
    // 02-01 开新的月窗口, 标签为 02-29 收盘
    assert!(a.update(&bar(ns(2024, 2, 1, 9, 31), 14, "S")).is_empty());
    assert_eq!(
        a.current("S", "1mon").unwrap().timestamp,
        ns(2024, 2, 29, 15, 0)
    );
}

#[test]
fn friday_night_session_belongs_to_next_week() {
    let mut a = resolved_agg(
        &[("1w", None)],
        vec![("au", "CN_FUTURES_NIGHT_0230")],
        "au2406",
        AssetType::Futures,
    );
    assert!(
        a.update(&bar(ns(2024, 1, 5, 14, 59), 10, "au2406"))
            .is_empty()
    );
    let closed = a.update(&bar(ns(2024, 1, 5, 15, 0), 11, "au2406"));
    assert_eq!(closed.len(), 1);
    assert_eq!(closed[0].timestamp, ns(2024, 1, 5, 15, 0));
    // 周五夜盘归下一交易日 01-08, 属于下一周
    assert!(
        a.update(&bar(ns(2024, 1, 5, 21, 1), 12, "au2406"))
            .is_empty()
    );
    let cur = a.current("au2406", "1w").unwrap();
    assert_eq!(cur.timestamp, ns(2024, 1, 12, 15, 0));
    assert_eq!(cur.interval_start, Some(ns(2024, 1, 5, 15, 0)));
}

#[test]
fn close_through_day_closes_week_only_on_its_last_trading_day() {
    let mut a = resolved_agg(&[("1w", None)], vec![], "S", AssetType::Stock);
    // 数据止于周五 14:56(收盘 bar 缺失)
    a.update(&bar(ns(2024, 1, 4, 15, 0), 10, "S"));
    a.update(&bar(ns(2024, 1, 5, 14, 56), 11, "S"));
    let thu = NaiveDate::from_ymd_opt(2024, 1, 4).unwrap();
    let fri = NaiveDate::from_ymd_opt(2024, 1, 5).unwrap();
    assert!(
        a.close_through_day(thu, ns(2024, 1, 4, 15, 0)).is_empty(),
        "周四日终不闭合周窗口"
    );
    let closed = a.close_through_day(fri, ns(2024, 1, 5, 15, 0));
    assert_eq!(closed.len(), 1);
    assert_eq!(closed[0].timestamp, ns(2024, 1, 5, 15, 0));
    assert_eq!(closed[0].volume, Decimal::from(20));
    assert!(a.flush().is_empty());
}

#[test]
fn week_window_without_resolver_closes_on_first_bar_of_next_week() {
    let mut a = agg(&[("1w", None)], Some(1440));
    let closed = feed_days(&mut a, "S", &[(2024, 1, 2), (2024, 1, 5)]);
    assert!(closed.is_empty(), "无解析器不知道哪天是当周最后交易日");
    let closed = feed_days(&mut a, "S", &[(2024, 1, 8)]);
    assert_eq!(closed.len(), 1);
    assert_eq!(
        closed[0].timestamp,
        ns(2024, 1, 5, 15, 0),
        "标签为当周最后一根 bar"
    );
    assert_eq!(closed[0].volume, Decimal::from(20));
    assert!(a.current("S", "1w").is_some());
}

#[test]
fn day_week_month_closing_on_same_bar_are_ordered_by_period() {
    // 2024-05-31 是周五, 也是当月最后交易日
    let mut a = resolved_agg(
        &[("1mon", None), ("1w", None), ("1d", None)],
        vec![],
        "S",
        AssetType::Stock,
    );
    a.update(&bar(ns(2024, 5, 31, 14, 59), 10, "S"));
    let closed = a.update(&bar(ns(2024, 5, 31, 15, 0), 11, "S"));
    let got: Vec<Option<&str>> = closed.iter().map(|b| b.freq.as_deref()).collect();
    assert_eq!(got, vec![Some("1d"), Some("1w"), Some("1mon")]);
    assert!(closed.iter().all(|b| b.timestamp == ns(2024, 5, 31, 15, 0)));
}

#[test]
fn daily_seed_feeds_day_week_month_but_not_intraday() {
    let mut a = resolved_agg(
        &[("1h", None), ("1d", None), ("1w", None), ("1mon", None)],
        vec![],
        "S",
        AssetType::Stock,
    );
    let midnight = |d: u32| {
        chrono_tz::Asia::Shanghai
            .with_ymd_and_hms(2024, 1, d, 0, 0, 0)
            .unwrap()
            .timestamp_nanos_opt()
            .unwrap()
    };
    // 只有日期的 01-06(周六)不是交易日
    assert!(a.normalize_daily_seed(&bar(midnight(6), 1, "S")).is_none());
    let mut closed = Vec::new();
    // 01-04 只有日期, 01-05 打在 15:00, 01-08 打在 09:00(按前 1ns 归 01-08)
    for (ts, px) in [
        (midnight(4), 4),
        (ns(2024, 1, 5, 15, 0), 5),
        (ns(2024, 1, 8, 9, 0), 8),
    ] {
        let seed = a.normalize_daily_seed(&bar(ts, px, "S")).unwrap();
        closed.extend(a.update_seed(&seed));
    }
    let got: Vec<(Option<&str>, i64)> = closed
        .iter()
        .map(|b| (b.freq.as_deref(), b.timestamp))
        .collect();
    assert_eq!(
        got,
        vec![
            (Some("1d"), ns(2024, 1, 4, 15, 0)),
            (Some("1d"), ns(2024, 1, 5, 15, 0)),
            (Some("1w"), ns(2024, 1, 5, 15, 0)),
            (Some("1d"), ns(2024, 1, 8, 15, 0)),
        ]
    );
    assert_eq!(closed[0].interval_start, Some(ns(2024, 1, 3, 15, 0)));
    assert!(a.current("S", "1h").is_none(), "日线不喂日内窗口");
    assert!(a.current("S", "1d").is_none(), "日线窗口当根闭合");
    // 衔接: 01-09 起的分钟线接着并入在形成的周、月窗口
    assert!(a.update(&bar(ns(2024, 1, 9, 9, 31), 9, "S")).is_empty());
    let week = a.current("S", "1w").unwrap();
    assert_eq!(week.open, Decimal::from(8));
    assert_eq!(week.volume, Decimal::from(20));
    assert_eq!(week.timestamp, ns(2024, 1, 12, 15, 0));
    let month = a.current("S", "1mon").unwrap();
    assert_eq!(month.open, Decimal::from(4));
    assert_eq!(month.volume, Decimal::from(40));
}

#[test]
fn reseed_rebuilds_windows_from_ledger_and_tracked_days() {
    let mut a = resolved_agg(&[("1d", None), ("1w", None)], vec![], "S", AssetType::Stock);
    a.enable_seed_ledger();
    // 预热日线 01-02 ～ 01-04
    for d in [2, 3, 4] {
        let seed = a
            .normalize_daily_seed(&bar(ns(2024, 1, d, 15, 0), i64::from(d), "S"))
            .unwrap();
        a.record_seed(&seed);
        a.update_seed(&seed);
    }
    // 运行中: 01-05、01-08 的分钟线(账本接着记这两天)
    a.update(&bar(ns(2024, 1, 5, 9, 31), 50, "S"));
    a.update(&bar(ns(2024, 1, 5, 15, 0), 51, "S"));
    a.update(&bar(ns(2024, 1, 8, 9, 31), 80, "S"));
    // 历史整体替换: 新基础数据从 01-08 09:31 起
    a.discard_forming("S");
    let closed = a.reseed("S", ns(2024, 1, 8, 9, 31), ns(2024, 1, 8, 9, 31), None);
    let got: Vec<(Option<&str>, i64, Decimal)> = closed
        .iter()
        .map(|b| (b.freq.as_deref(), b.timestamp, b.close))
        .collect();
    assert_eq!(
        got,
        vec![
            (Some("1d"), ns(2024, 1, 2, 15, 0), Decimal::from(2)),
            (Some("1d"), ns(2024, 1, 3, 15, 0), Decimal::from(3)),
            (Some("1d"), ns(2024, 1, 4, 15, 0), Decimal::from(4)),
            (Some("1d"), ns(2024, 1, 5, 15, 0), Decimal::from(51)),
            (Some("1w"), ns(2024, 1, 5, 15, 0), Decimal::from(51)),
        ],
        "01-05 来自账本里由分钟线攒出的日线, 01-08 不早于新数据起点被丢弃"
    );
    assert_eq!(closed[3].volume, Decimal::from(20));
    // 没做过预热的品种不重建
    assert!(
        a.reseed("T", ns(2024, 1, 8, 9, 31), ns(2024, 1, 8, 9, 31), None)
            .is_empty()
    );
    // 重新拉取的日线整体换掉账本
    a.discard_forming("S");
    let fresh = vec![bar(ns(2024, 1, 5, 15, 0), 500, "S")];
    let closed = a.reseed(
        "S",
        ns(2024, 1, 8, 9, 31),
        ns(2024, 1, 8, 9, 31),
        Some(fresh),
    );
    assert_eq!(closed.len(), 2);
    assert_eq!(closed[0].close, Decimal::from(500));
}

#[test]
fn seed_covers_first_base_day_when_base_starts_mid_day() {
    let mut a = resolved_agg(&[("1d", None), ("1h", None)], vec![], "S", AssetType::Stock);
    // 基础数据从 01-03 14:59 起、走到 01-04: 01-03 这一天以日线为准
    let first = ns(2024, 1, 3, 14, 59);
    let last = ns(2024, 1, 4, 9, 31);
    let mut closed = Vec::new();
    for d in [2, 3, 4] {
        let seed = a
            .normalize_daily_seed(&bar(ns(2024, 1, d, 15, 0), i64::from(d), "S"))
            .unwrap();
        if WindowAggregator::seed_admitted(&seed, first, Some(last)) {
            a.set_seed_floor("S", seed.timestamp);
            closed.extend(a.update_seed(&seed));
        }
    }
    let days: Vec<i64> = closed.iter().map(|b| b.timestamp).collect();
    assert_eq!(
        days,
        vec![ns(2024, 1, 2, 15, 0), ns(2024, 1, 3, 15, 0)],
        "01-04 未走完, 不采用它的日线"
    );
    // 01-03 的基础 bar 不再并入日线窗口, 但照常聚合小时线
    let mut later = Vec::new();
    later.extend(a.update(&bar(first, 30, "S")));
    later.extend(a.update(&bar(ns(2024, 1, 3, 15, 0), 31, "S")));
    later.extend(a.update(&bar(ns(2024, 1, 4, 9, 31), 40, "S")));
    later.extend(a.update(&bar(ns(2024, 1, 5, 9, 31), 50, "S")));
    let daily: Vec<(i64, Decimal)> = later
        .iter()
        .filter(|b| b.freq.as_deref() == Some("1d"))
        .map(|b| (b.timestamp, b.open))
        .collect();
    assert_eq!(daily, vec![(ns(2024, 1, 4, 15, 0), Decimal::from(40))]);
    assert!(later.iter().any(|b| b.freq.as_deref() == Some("1h")));
    // 基础数据没走完第一天: 那一天的日线不采用
    let seed = a
        .normalize_daily_seed(&bar(ns(2024, 1, 3, 15, 0), 3, "S"))
        .unwrap();
    assert!(!WindowAggregator::seed_admitted(&seed, first, Some(first)));
    assert!(!WindowAggregator::seed_admitted(&seed, first, None));
}

#[test]
fn week_snapshot_restore_keeps_forming_window() {
    let mut a = resolved_agg(&[("1w", None)], vec![], "S", AssetType::Stock);
    feed_days(&mut a, "S", &[(2024, 1, 2), (2024, 1, 3)]);
    let snap = a.snapshot();
    let mut b = resolved_agg(&[("1w", None)], vec![], "S", AssetType::Stock);
    b.restore(snap);
    let closed = feed_days(&mut b, "S", &[(2024, 1, 4), (2024, 1, 5)]);
    assert_eq!(closed.len(), 1);
    assert_eq!(closed[0].volume, Decimal::from(40));
    assert_eq!(closed[0].open, Decimal::from(2));
}

#[test]
fn five_minute_window_closes_immediately_when_base_known() {
    // 1min bar 打右缘: 09:31..09:35 五根 → 一根 5min, 标签 09:35, 在 09:35 那步闭合
    let mut a = agg(&[("5min", None)], Some(1));
    let mut out = Vec::new();
    for (i, m) in (31..=35).enumerate() {
        let closed = a.update(&bar(ns(2024, 1, 2, 9, m), 10 + i as i64, "X"));
        if m < 35 {
            assert!(closed.is_empty(), "minute {m} must not close");
        } else {
            out = closed;
        }
    }
    assert_eq!(out.len(), 1);
    let w = &out[0];
    assert_eq!(w.timestamp, ns(2024, 1, 2, 9, 35));
    assert_eq!(w.freq.as_deref(), Some("5min"));
    assert_eq!(w.open, Decimal::from(10));
    assert_eq!(w.high, Decimal::from(15));
    assert_eq!(w.low, Decimal::from(9));
    assert_eq!(w.close, Decimal::from(14));
    assert_eq!(w.volume, Decimal::from(50));
    assert!(w.extra.is_empty(), "extra 不聚合");
    assert!(a.current("X", "5min").is_none(), "闭合后不应残留在形成窗口");
}

#[test]
fn deferred_close_when_base_unknown() {
    let mut a = agg(&[("5min", None)], None);
    for m in 31..=35 {
        assert!(a.update(&bar(ns(2024, 1, 2, 9, m), 10, "X")).is_empty());
    }
    // 09:36 落入下一窗口才闭合上一窗口
    let closed = a.update(&bar(ns(2024, 1, 2, 9, 36), 10, "X"));
    assert_eq!(closed.len(), 1);
    assert_eq!(closed[0].timestamp, ns(2024, 1, 2, 9, 35));
}

#[test]
fn hour_and_day_labels() {
    let mut a = agg(&[("1h", None), ("1d", None)], Some(1));
    let mut hours = Vec::new();
    let mut days = Vec::new();
    for (h, m) in [(9, 31), (9, 59), (10, 0), (10, 30), (11, 0)] {
        for b in a.update(&bar(ns(2024, 1, 2, h, m), 10, "X")) {
            match b.freq.as_deref() {
                Some("1h") => hours.push(b.timestamp),
                Some("1d") => days.push(b.timestamp),
                _ => panic!(),
            }
        }
    }
    assert_eq!(hours, vec![ns(2024, 1, 2, 10, 0), ns(2024, 1, 2, 11, 0)]);
    assert!(days.is_empty(), "日线未跨日不闭合");
    // 跨日: 日线标签 = 当日最后一根基础 bar 时间戳(11:00), 不是次日零点
    let closed = a.update(&bar(ns(2024, 1, 3, 9, 31), 10, "X"));
    let day = closed
        .iter()
        .find(|b| b.freq.as_deref() == Some("1d"))
        .unwrap();
    assert_eq!(day.timestamp, ns(2024, 1, 2, 11, 0));
}

#[test]
fn day_closes_immediately_at_last_session_end_when_sessions_given() {
    let sessions = Some(vec![
        ("09:30".to_string(), "11:30".to_string()),
        ("13:00".to_string(), "15:00".to_string()),
    ]);
    let mut a = agg(&[("1d", sessions)], Some(1));
    assert!(a.update(&bar(ns(2024, 1, 2, 14, 59), 10, "X")).is_empty());
    let closed = a.update(&bar(ns(2024, 1, 2, 15, 0), 11, "X"));
    assert_eq!(closed.len(), 1);
    assert_eq!(closed[0].timestamp, ns(2024, 1, 2, 15, 0));
    assert_eq!(closed[0].close, Decimal::from(11));
}

#[test]
fn session_windows_split_across_lunch_but_clock_only_merges() {
    let sessions = Some(vec![
        ("09:30".to_string(), "11:30".to_string()),
        ("13:00".to_string(), "15:00".to_string()),
    ]);
    // 11:29, 11:30 在上午段; 13:01 在下午段。用 4h 窗口(以本地零点为锚: 边界
    // 0/4/8/12/16/20)不行——12:00 本就是 4h 网格线, 11:29(→12:00)与 13:01
    // (→16:00)天然落在不同桶, 不管有没有 sessions 都会闭合, 测不出 sessions
    // 单独的分裂效果(已用脚本核实: ((41340+14399)//14400)*14400=43200=12:00,
    // ((46860+14399)//14400)*14400=57600=16:00, 二者不同)。改用 5h 窗口:
    // 边界 0/5/10/15/20 不含 12:00, 11:29 与 13:01 同属 ceil(5h)=15:00 桶
    // (((41340+17999)//18000)*18000=54000=15:00, ((46860+17999)//18000)*18000
    // =54000=15:00, 二者相同), 无 sessions 会合并; 有 sessions 则因跨时段
    // (上午段 idx0 → 下午段 idx1)在 13:01 处闭合上午窗口。
    let mut with = agg(&[("5h", sessions)], Some(1));
    with.update(&bar(ns(2024, 1, 2, 11, 29), 10, "X"));
    let closed = with.update(&bar(ns(2024, 1, 2, 13, 1), 20, "X"));
    assert_eq!(closed.len(), 1, "跨时段必须闭合");
    assert_eq!(closed[0].close, Decimal::from(10));

    let mut without = agg(&[("5h", None)], Some(1));
    without.update(&bar(ns(2024, 1, 2, 11, 29), 10, "X"));
    assert!(
        without
            .update(&bar(ns(2024, 1, 2, 13, 1), 20, "X"))
            .is_empty()
    );
}

#[test]
fn flush_emits_all_partial_windows_sorted_by_period() {
    let mut a = agg(&[("1d", None), ("5min", None)], Some(1));
    a.update(&bar(ns(2024, 1, 2, 9, 31), 10, "X"));
    let out = a.flush();
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].freq.as_deref(), Some("5min"));
    assert_eq!(out[1].freq.as_deref(), Some("1d"));
    assert!(a.flush().is_empty());
}

#[test]
fn symbols_are_independent_and_symbol_filter_applies() {
    let mut a = WindowAggregator::with_clock(Some("Asia/Shanghai"), 28800);
    a.configure(
        vec![WindowSubscription::parse(Some("X".to_string()), "5min", None).unwrap()],
        Some(1),
    )
    .unwrap();
    for m in 31..=35 {
        a.update(&bar(ns(2024, 1, 2, 9, m), 10, "Y")); // 未订阅, 应忽略
        let closed = a.update(&bar(ns(2024, 1, 2, 9, m), 20, "X"));
        if m == 35 {
            assert_eq!(closed.len(), 1);
            assert_eq!(closed[0].symbol, "X");
        }
    }
    assert!(a.current("Y", "5min").is_none());
}

#[test]
fn current_returns_partial_without_side_effects() {
    let mut a = agg(&[("5min", None)], Some(1));
    a.update(&bar(ns(2024, 1, 2, 9, 31), 10, "X"));
    a.update(&bar(ns(2024, 1, 2, 9, 32), 12, "X"));
    let cur = a.current("X", "5min").unwrap();
    assert_eq!(cur.timestamp, ns(2024, 1, 2, 9, 35));
    assert_eq!(cur.close, Decimal::from(12));
    assert_eq!(cur.freq.as_deref(), Some("5min"));
    assert!(a.current("X", "5min").is_some(), "current 不触发闭合");
}

#[test]
fn snapshot_roundtrip_restores_partial_window() {
    let mut a = agg(&[("5min", None)], Some(1));
    a.update(&bar(ns(2024, 1, 2, 9, 31), 10, "X"));
    let snap = a.snapshot();
    let bytes = rmp_serde::to_vec(&snap).unwrap();
    let decoded: WindowAggregatorSnapshot = rmp_serde::from_slice(&bytes).unwrap();
    let mut b = agg(&[("5min", None)], Some(1));
    b.restore(decoded);
    let closed = b.update(&bar(ns(2024, 1, 2, 9, 35), 14, "X"));
    assert_eq!(closed.len(), 1);
    assert_eq!(
        closed[0].open,
        Decimal::from(10),
        "恢复的窗口应保留 09:31 的 open"
    );
}

#[test]
fn configure_drops_states_of_unsubscribed_freqs_but_keeps_others() {
    let mut a = agg(&[("5min", None), ("1h", None)], Some(1));
    a.update(&bar(ns(2024, 1, 2, 9, 31), 10, "X"));
    a.configure(
        vec![WindowSubscription::parse(None, "1h", None).unwrap()],
        Some(1),
    )
    .unwrap();
    assert!(a.current("X", "5min").is_none());
    assert!(a.current("X", "1h").is_some());
}

#[test]
fn utc_clock_changes_day_boundary() {
    // 北京 07:00 = UTC 前一日 23:00: 用 UTC 时钟时, 08:00 已跨 UTC 日
    let mut a = WindowAggregator::with_clock(Some("UTC"), 0);
    a.configure(
        vec![WindowSubscription::parse(None, "1d", None).unwrap()],
        Some(60),
    )
    .unwrap();
    assert!(a.update(&bar(ns(2024, 1, 2, 7, 0), 10, "X")).is_empty());
    let closed = a.update(&bar(ns(2024, 1, 2, 8, 0), 11, "X"));
    assert_eq!(closed.len(), 1, "UTC 日界在北京 08:00");
}

#[test]
fn dst_gap_label_does_not_panic_and_lands_after_gap() {
    // 美东 2024-03-10 因夏令时"春季跳变", 当地 02:00-02:59:59 整体不存在
    // (01:59:59 EST 直接跳到 03:00:00 EDT)。1h 窗口在本地 01:59 输入后,
    // ceil 到的标签正是不存在的 02:00 —— 曾经会在这里 panic。
    let mut a = WindowAggregator::with_clock(Some("America/New_York"), 0);
    a.configure(
        vec![WindowSubscription::parse(None, "1h", None).unwrap()],
        Some(1),
    )
    .unwrap();
    let ts = chrono_tz::America::New_York
        .with_ymd_and_hms(2024, 3, 10, 1, 59, 0)
        .unwrap()
        .timestamp_nanos_opt()
        .unwrap();
    let closed = a.update(&bar(ts, 10, "X"));
    assert!(closed.is_empty(), "不应 panic, 且尚未闭合");
    let expected_label = chrono_tz::America::New_York
        .with_ymd_and_hms(2024, 3, 10, 3, 0, 0)
        .unwrap()
        .timestamp_nanos_opt()
        .unwrap();
    assert_eq!(
        a.current("X", "1h").unwrap().timestamp,
        expected_label,
        "缺口后应落在缺口结束的第一个合法瞬间(本地 03:00)"
    );
}

#[test]
fn configure_rejects_overlapping_same_label_with_different_sessions() {
    let sessions = Some(vec![("09:30".to_string(), "11:30".to_string())]);
    let mut a = WindowAggregator::with_clock(Some("Asia/Shanghai"), 28800);
    let err = a
        .configure(
            vec![
                WindowSubscription::parse(None, "5min", None).unwrap(),
                WindowSubscription::parse(Some("X".to_string()), "5min", sessions).unwrap(),
            ],
            Some(1),
        )
        .unwrap_err();
    assert!(err.contains("5min"), "错误信息应指出冲突的 freq: {err}");
}

#[test]
fn configure_collapses_identical_duplicates() {
    let mut a = agg(&[("5min", None), ("5min", None)], Some(1));
    assert_eq!(a.subscribed_freqs(), vec!["5min".to_string()]);
    let mut out = Vec::new();
    for m in 31..=35 {
        out = a.update(&bar(ns(2024, 1, 2, 9, m), 10, "X"));
    }
    assert_eq!(out.len(), 1, "重复订阅去重后只应闭合一根窗口 bar");
}

fn resolved_agg(
    subs: &[SubSpec<'_>],
    sessions: Vec<(&str, &str)>,
    symbol: &str,
    asset_type: AssetType,
) -> WindowAggregator {
    let mut a = agg(subs, Some(1));
    let clock = LocalClock::new(Some("Asia/Shanghai"), 28800);
    let sessions = sessions
        .into_iter()
        .map(|(k, t)| {
            (
                k.to_string(),
                crate::calendar::schedule::template(t).unwrap(),
            )
        })
        .collect();
    let resolver = SessionResolver::new(clock, None, sessions).unwrap();
    let mut types = HashMap::new();
    types.insert(symbol.to_string(), asset_type);
    a.set_resolver(Some(Arc::new(resolver)), types);
    a
}

#[test]
fn stock_hour_window_clamps_at_lunch_and_closes_immediately() {
    let mut a = resolved_agg(&[("1h", None)], vec![], "S", AssetType::Stock);
    assert!(a.update(&bar(ns(2024, 1, 2, 11, 1), 10, "S")).is_empty());
    // 10:31～11:30 的窗口在 11:30 那根即时闭合, 不等午休后
    let closed = a.update(&bar(ns(2024, 1, 2, 11, 30), 11, "S"));
    assert_eq!(closed.len(), 1);
    assert_eq!(closed[0].timestamp, ns(2024, 1, 2, 11, 30));
    assert_eq!(closed[0].interval_start, Some(ns(2024, 1, 2, 10, 30)));
    // 下午块: 13:01 开新窗口, 起点为块起点 13:00
    assert!(a.update(&bar(ns(2024, 1, 2, 13, 1), 12, "S")).is_empty());
    let cur = a.current("S", "1h").unwrap();
    assert_eq!(cur.timestamp, ns(2024, 1, 2, 14, 0));
    assert_eq!(cur.interval_start, Some(ns(2024, 1, 2, 13, 0)));
}

/// 喂入 `times` (时, 分) 的 1 分钟 bar, 返回闭合窗口的 (标签, 起点, 量)。
fn feed_minutes(
    a: &mut WindowAggregator,
    symbol: &str,
    times: &[(u32, u32)],
) -> Vec<(i64, Option<i64>, Decimal)> {
    let mut out = Vec::new();
    for &(h, m) in times {
        for b in a.update(&bar(ns(2024, 1, 2, h, m), 10, symbol)) {
            out.push((b.timestamp, b.interval_start, b.volume));
        }
    }
    out
}

#[test]
fn stock_hour_windows_anchor_at_continuous_session_start() {
    // A 股 1h 从 09:30 / 13:00 起算: 10:30、11:30、14:00、15:00, 一天 4 根
    let mut a = resolved_agg(&[("1h", None)], vec![], "S", AssetType::Stock);
    let closed = feed_minutes(
        &mut a,
        "S",
        &[
            (9, 31),
            (10, 0),
            (10, 30),
            (10, 31),
            (11, 30),
            (13, 1),
            (14, 0),
            (14, 1),
            (15, 0),
        ],
    );
    let t = |h, m| ns(2024, 1, 2, h, m);
    assert_eq!(
        closed
            .iter()
            .map(|c| (c.0, c.1))
            .collect::<Vec<(i64, Option<i64>)>>(),
        vec![
            (t(10, 30), Some(t(9, 30))),
            (t(11, 30), Some(t(10, 30))),
            (t(14, 0), Some(t(13, 0))),
            (t(15, 0), Some(t(14, 0))),
        ]
    );
}

#[test]
fn stock_opening_auction_bar_merges_into_first_window() {
    // 打在 09:30 的开盘集合竞价 bar 并入首个窗口, 不单独成一根 09:30 的窗口
    let mut a = resolved_agg(&[("5min", None)], vec![], "S", AssetType::Stock);
    let closed = feed_minutes(
        &mut a,
        "S",
        &[(9, 30), (9, 31), (9, 32), (9, 33), (9, 34), (9, 35)],
    );
    assert_eq!(
        closed,
        vec![(
            ns(2024, 1, 2, 9, 35),
            Some(ns(2024, 1, 2, 9, 30)),
            Decimal::from(60)
        )]
    );
}

#[test]
fn futures_hour_windows_keep_clock_alignment() {
    // 期货时段表不按时段起点起算: 股指期货 1h 仍是 10:00、11:00、11:30
    let mut a = resolved_agg(
        &[("1h", None)],
        vec![("if", "CN_FUTURES_CFFEX_STOCK_INDEX_DAY")],
        "IF2401",
        AssetType::Futures,
    );
    let closed = feed_minutes(
        &mut a,
        "IF2401",
        &[(9, 31), (10, 0), (10, 1), (11, 0), (11, 1), (11, 30)],
    );
    let t = |h, m| ns(2024, 1, 2, h, m);
    assert_eq!(
        closed.iter().map(|c| c.0).collect::<Vec<i64>>(),
        vec![t(10, 0), t(11, 0), t(11, 30)]
    );
}

#[test]
fn night_futures_windows_group_by_trading_day_across_midnight() {
    let mut a = resolved_agg(
        &[("1d", None), ("1h", None)],
        vec![("au", "CN_FUTURES_NIGHT_0230")],
        "au2406",
        AssetType::Futures,
    );
    // 周五日盘收盘: 日线(交易日 01-05)在 15:00 即时闭合
    let closed = a.update(&bar(ns(2024, 1, 5, 15, 0), 10, "au2406"));
    let day = closed
        .iter()
        .find(|b| b.freq.as_deref() == Some("1d"))
        .unwrap();
    assert_eq!(day.timestamp, ns(2024, 1, 5, 15, 0));
    assert_eq!(day.interval_start, Some(ns(2024, 1, 4, 15, 0)));
    // 周五夜盘跨午夜到周六 02:30: 同一块, 1h 窗口在 00:00 闭合, 不因换自然日断开
    a.update(&bar(ns(2024, 1, 5, 23, 30), 11, "au2406"));
    let closed = a.update(&bar(ns(2024, 1, 6, 0, 0), 12, "au2406"));
    assert_eq!(closed.len(), 1);
    assert_eq!(closed[0].freq.as_deref(), Some("1h"));
    a.update(&bar(ns(2024, 1, 6, 2, 30), 13, "au2406"));
    // 周一日盘: 与周五夜盘同属交易日 01-08, 日线不在此处闭合
    let closed = a.update(&bar(ns(2024, 1, 8, 9, 1), 14, "au2406"));
    assert!(closed.iter().all(|b| b.freq.as_deref() != Some("1d")));
    let closed = a.update(&bar(ns(2024, 1, 8, 15, 0), 15, "au2406"));
    let day = closed
        .iter()
        .find(|b| b.freq.as_deref() == Some("1d"))
        .unwrap();
    assert_eq!(day.timestamp, ns(2024, 1, 8, 15, 0));
    assert_eq!(day.interval_start, Some(ns(2024, 1, 5, 15, 0)));
    assert_eq!(day.open, Decimal::from(11), "开盘取周五夜盘第一根");
    assert_eq!(day.close, Decimal::from(15));
}

#[test]
fn tick_synthesized_bar_closes_window_at_boundary() {
    // 旧口径（旧存档/外部数据）的终点戳 bar: ts = 边界 - 1ns, interval_start =
    // 起点 - 1ns; 基础周期未配置时也按 bar 区间即时闭合。
    let mut a = agg(&[("5min", None)], None);
    let mut synth = |m: u32| {
        let mut b = bar(ns(2024, 1, 2, 9, m) - 1, 10, "X");
        b.interval_start = Some(ns(2024, 1, 2, 9, m - 1) - 1);
        a.update(&b)
    };
    // synth(m) = 区间 [m-1, m) 的合成 bar; 09:30～09:35 窗口含 synth(31..=35)
    for m in 31..=34 {
        assert!(synth(m).is_empty(), "minute {m} must not close");
    }
    let closed = synth(35);
    assert_eq!(closed.len(), 1);
    assert_eq!(closed[0].timestamp, ns(2024, 1, 2, 9, 35));
    assert_eq!(closed[0].volume, Decimal::from(50));
}

#[test]
fn right_closed_aggregator_bar_closes_window_at_boundary() {
    // BarAggregator 现行口径: 右闭区间 (S, E], ts = E(整分), interval_start = S;
    // bar_end 取 ts 本身, 窗口在边界即时闭合且不把 E 那根归入下一窗口。
    let mut a = agg(&[("5min", None)], None);
    let mut synth = |m: u32| {
        let mut b = bar(ns(2024, 1, 2, 9, m), 10, "X");
        b.interval_start = Some(ns(2024, 1, 2, 9, m - 1));
        a.update(&b)
    };
    for m in 31..=34 {
        assert!(synth(m).is_empty(), "minute {m} must not close");
    }
    let closed = synth(35);
    assert_eq!(closed.len(), 1);
    assert_eq!(closed[0].timestamp, ns(2024, 1, 2, 9, 35));
    assert_eq!(closed[0].interval_start, Some(ns(2024, 1, 2, 9, 30)));
    assert_eq!(closed[0].volume, Decimal::from(50));
    assert!(synth(36).is_empty(), "09:36 属于下一窗口");
}

#[test]
fn manual_sessions_accept_cross_midnight_and_pick_last_session() {
    let sessions = vec![
        ("21:00".to_string(), "02:30".to_string()),
        ("09:00".to_string(), "10:15".to_string()),
        ("13:30".to_string(), "15:00".to_string()),
        ("10:30".to_string(), "11:30".to_string()),
    ];
    let sub = WindowSubscription::parse(None, "1d", Some(sessions)).unwrap();
    assert_eq!(sub.last_session, Some(2), "不跨午夜的段中结束最晚者");
    let err = WindowSubscription::parse(
        None,
        "1d",
        Some(vec![("09:00".to_string(), "09:00".to_string())]),
    )
    .unwrap_err();
    assert!(err.contains("长度为 0"), "{err}");
    let only_night = WindowSubscription::parse(
        None,
        "1d",
        Some(vec![("21:00".to_string(), "02:30".to_string())]),
    )
    .unwrap();
    assert_eq!(only_night.last_session, Some(0));
    // 跨午夜段: 00:30 归入前一日 21:00 起的那一段
    let local = NaiveDate::from_ymd_opt(2024, 1, 6)
        .unwrap()
        .and_hms_opt(0, 30, 0)
        .unwrap();
    let (idx, start, end) = sub.session_at(local).unwrap();
    assert_eq!(idx, 0);
    assert_eq!(start.date(), NaiveDate::from_ymd_opt(2024, 1, 5).unwrap());
    assert_eq!(end.date(), NaiveDate::from_ymd_opt(2024, 1, 6).unwrap());
}

#[test]
fn legacy_snapshot_without_new_fields_restores_and_closes_on_key_change() {
    // 0.3.71 存档的窗口状态只有前 11 个字段(rmp_serde 按数组编码)
    #[derive(Serialize)]
    struct LegacyState {
        symbol: String,
        freq_label: String,
        label_ns: i64,
        session_key: Option<(NaiveDate, i32)>,
        local_date: NaiveDate,
        open: Decimal,
        high: Decimal,
        low: Decimal,
        close: Decimal,
        volume: Decimal,
    }
    #[derive(Serialize)]
    struct LegacySnapshot {
        states: Vec<LegacyState>,
    }
    let legacy = LegacySnapshot {
        states: vec![LegacyState {
            symbol: "S".to_string(),
            freq_label: "5min".to_string(),
            label_ns: ns(2024, 1, 2, 9, 35),
            session_key: None,
            local_date: NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(),
            open: Decimal::from(7),
            high: Decimal::from(8),
            low: Decimal::from(6),
            close: Decimal::from(7),
            volume: Decimal::from(10),
        }],
    };
    let bytes = rmp_serde::to_vec(&legacy).unwrap();
    let decoded: WindowAggregatorSnapshot = rmp_serde::from_slice(&bytes).unwrap();
    assert_eq!(decoded.states[0].trading_day, None);
    assert_eq!(decoded.states[0].interval_start, None);
    let mut a = resolved_agg(&[("5min", None)], vec![], "S", AssetType::Stock);
    a.restore(decoded);
    // 新键为 (交易日, 块 0), 与旧键 None 不一致: 下一根 bar 到达时闭合旧窗口, 不报错
    let closed = a.update(&bar(ns(2024, 1, 2, 9, 33), 10, "S"));
    assert_eq!(closed.len(), 1);
    assert_eq!(closed[0].open, Decimal::from(7));
    assert_eq!(closed[0].timestamp, ns(2024, 1, 2, 9, 35));
    // 新窗口带新键, 快照往返保留新字段
    let snap = a.snapshot();
    assert_eq!(
        snap.states[0].trading_day,
        NaiveDate::from_ymd_opt(2024, 1, 2)
    );
    assert_eq!(snap.states[0].block_index, Some(0));
    assert_eq!(snap.states[0].interval_start, Some(ns(2024, 1, 2, 9, 30)));
}

#[test]
fn all_cross_midnight_manual_daily_closes_at_segment_end_after_start_date() {
    // 只有夜盘一段: 交易日 01-08(周一)的夜盘从周五 21:00 到周六 02:30,
    // 闭合时刻按段起点日期换算为周六 02:30, 而不是交易日 D(周一)的 02:30。
    let night = Some(vec![("21:00".to_string(), "02:30".to_string())]);
    let mut a = resolved_agg(
        &[("1d", night)],
        vec![("au", "CN_FUTURES_NIGHT_0230")],
        "au2406",
        AssetType::Futures,
    );
    assert!(
        a.update(&bar(ns(2024, 1, 5, 21, 30), 10, "au2406"))
            .is_empty()
    );
    let closed = a.update(&bar(ns(2024, 1, 6, 2, 30), 11, "au2406"));
    assert_eq!(closed.len(), 1, "周六 02:30 夜盘结束即闭合");
    assert_eq!(closed[0].timestamp, ns(2024, 1, 8, 15, 0));
    assert_eq!(closed[0].close, Decimal::from(11));
}

#[test]
fn always_open_daily_label_is_one_ns_before_next_midnight() {
    let mut a = WindowAggregator::with_clock(Some("America/New_York"), 0);
    a.configure(
        vec![WindowSubscription::parse(None, "1d", None).unwrap()],
        Some(1),
    )
    .unwrap();
    let clock = LocalClock::new(Some("America/New_York"), 0);
    let ny = |d: u32, h: u32, m: u32| {
        chrono_tz::America::New_York
            .with_ymd_and_hms(2024, 1, d, h, m, 0)
            .unwrap()
            .timestamp_nanos_opt()
            .unwrap()
    };
    let resolver = SessionResolver::new(
        clock,
        None,
        crate::calendar::resolver::effective_sessions(None, Some("America/New_York"), 0),
    )
    .unwrap();
    a.set_resolver(Some(Arc::new(resolver)), HashMap::new());
    assert!(a.update(&bar(ny(2, 15, 0), 10, "AAPL")).is_empty());
    // 00:00 那根 bar 的区间终点恰为收盘(次日 0 点): 按收盘判据即时闭合
    let closed = a.update(&bar(ny(3, 0, 0), 11, "AAPL"));
    assert_eq!(closed.len(), 1);
    assert_eq!(
        closed[0].timestamp,
        ny(3, 0, 0) - 1,
        "标签 = 01-02 23:59:59.999999999"
    );
    assert_eq!(closed[0].interval_start, Some(ny(2, 0, 0) - 1));
    assert_eq!(closed[0].close, Decimal::from(11));
}

#[test]
fn out_of_block_bars_merge_with_same_label_in_block_window() {
    // 期货 rb2405 误用股票时段表: 09:01～09:15 落在块外(块 0 = 09:15 起), 按时钟
    // 标签出一根 09:30 窗口; 09:16～09:30 在块内连续竞价之前, 归首个窗口(10:00)。
    let mut a = resolved_agg(&[("30min", None)], vec![], "rb2405", AssetType::Stock);
    let mut out = Vec::new();
    for m in 1..=30 {
        out.extend(a.update(&bar(ns(2024, 1, 2, 9, m), 10, "rb2405")));
    }
    assert_eq!(out.len(), 1, "同标签不得出两根窗口: {out:?}");
    assert_eq!(out[0].timestamp, ns(2024, 1, 2, 9, 30));
    assert_eq!(out[0].volume, Decimal::from(150));
    let forming = a.current("rb2405", "30min").unwrap();
    assert_eq!(forming.timestamp, ns(2024, 1, 2, 10, 0));
    assert_eq!(forming.volume, Decimal::from(150));
    // 5min: 块外 09:05/09:10/09:15 各一根; 块内 09:16～09:30 都在形成中的 09:35 窗口
    let mut a = resolved_agg(&[("5min", None)], vec![], "rb2405", AssetType::Stock);
    let mut labels = Vec::new();
    for m in 1..=30 {
        labels.extend(
            a.update(&bar(ns(2024, 1, 2, 9, m), 10, "rb2405"))
                .into_iter()
                .map(|b| b.timestamp),
        );
    }
    let expected: Vec<i64> = (1..=3).map(|k| ns(2024, 1, 2, 9, 5 * k)).collect();
    assert_eq!(labels, expected);
    assert_eq!(
        a.current("rb2405", "5min").unwrap().timestamp,
        ns(2024, 1, 2, 9, 35)
    );
}

#[test]
fn close_through_day_closes_only_ended_windows() {
    let mut a = resolved_agg(
        &[("5min", None), ("1d", None)],
        vec![("au", "CN_FUTURES_NIGHT_0230")],
        "au2406",
        AssetType::Futures,
    );
    // 交易日 01-05 止于 14:56(收盘 bar 缺失)
    a.update(&bar(ns(2024, 1, 5, 14, 56), 10, "au2406"));
    let day = NaiveDate::from_ymd_opt(2024, 1, 5).unwrap();
    let closed = a.close_through_day(day, ns(2024, 1, 5, 15, 0));
    let got: Vec<(Option<&str>, i64)> = closed
        .iter()
        .map(|b| (b.freq.as_deref(), b.timestamp))
        .collect();
    assert_eq!(
        got,
        vec![
            (Some("5min"), ns(2024, 1, 5, 15, 0)),
            (Some("1d"), ns(2024, 1, 5, 15, 0)),
        ]
    );
    assert!(a.flush().is_empty(), "已闭合的窗口不再由 flush 重复产出");
    // 下一交易日(01-08)的夜盘窗口不受 01-05 日终影响
    a.update(&bar(ns(2024, 1, 5, 21, 1), 11, "au2406"));
    assert!(a.close_through_day(day, ns(2024, 1, 5, 15, 0)).is_empty());
    assert!(a.current("au2406", "5min").is_some());
    assert!(a.current("au2406", "1d").is_some());
}

#[test]
fn grace_bar_in_forced_day_joins_that_days_windows() {
    let mut a = resolved_agg(
        &[("5min", None), ("1d", None)],
        vec![],
        "S",
        AssetType::Stock,
    );
    let day = NaiveDate::from_ymd_opt(2024, 1, 2).unwrap();
    let close = ns(2024, 1, 2, 15, 0);
    assert!(a.update(&bar(ns(2024, 1, 2, 14, 58), 10, "S")).is_empty());
    // 实盘收盘宽限期内的 bar 由引擎指定归 01-02: 并入当日日线, 不开 01-03 的窗口
    let grace = bar(close + 30 * NS_PER_SEC, 12, "S");
    let closed = a.update_in_day(&grace, Some(day));
    assert!(closed.iter().all(|b| b.freq.as_deref() != Some("1d")));
    let daily = a.current("S", "1d").unwrap();
    assert_eq!(daily.volume, Decimal::from(20));
    assert_eq!(daily.close, Decimal::from(12));
    // 当日日终闭合全部归当日的窗口(含标签晚于收盘的日内窗口)
    let closed = a.close_through_day(day, close);
    let got: Vec<Option<&str>> = closed.iter().map(|b| b.freq.as_deref()).collect();
    assert_eq!(got, vec![Some("5min"), Some("1d")]);
    assert_eq!(closed[1].timestamp, close);
    assert_eq!(closed[1].volume, Decimal::from(20));
    assert!(a.flush().is_empty());
    // 不指定时按日历归下一交易日: 当日日线在这根 bar 处闭合
    let mut b = resolved_agg(&[("1d", None)], vec![], "S", AssetType::Stock);
    b.update(&bar(ns(2024, 1, 2, 14, 58), 10, "S"));
    let closed = b.update(&grace);
    assert_eq!(closed.len(), 1);
    assert_eq!(closed[0].volume, Decimal::from(10));
}

#[test]
fn flush_order_is_deterministic_for_equal_periods() {
    let mut a = agg(&[("1h", None), ("60min", None)], Some(1));
    a.update(&bar(ns(2024, 1, 2, 9, 31), 10, "X"));
    let out_a = a.flush();
    let mut b = agg(&[("1h", None), ("60min", None)], Some(1));
    b.update(&bar(ns(2024, 1, 2, 9, 31), 10, "X"));
    let out_b = b.flush();
    let labels_a: Vec<&str> = out_a
        .iter()
        .map(|bar| bar.freq.as_deref().unwrap())
        .collect();
    let labels_b: Vec<&str> = out_b
        .iter()
        .map(|bar| bar.freq.as_deref().unwrap())
        .collect();
    assert_eq!(labels_a, labels_b, "相同周期数量下顺序必须确定");
    assert_eq!(
        labels_a,
        vec!["1h", "60min"],
        "按 freq_label 字典序 tie-break"
    );
}
