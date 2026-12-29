use super::*;
use crate::calendar::schedule::template;

const NS: i64 = 1_000_000_000;

fn sh() -> LocalClock {
    LocalClock::new(Some("Asia/Shanghai"), 8 * 3600)
}

fn d(y: i32, m: u32, day: u32) -> NaiveDate {
    NaiveDate::from_ymd_opt(y, m, day).unwrap()
}

/// 上海本地时间 → UTC 纳秒。
fn at(y: i32, m: u32, day: u32, h: u32, mi: u32, s: u32) -> i64 {
    sh().from_local(d(y, m, day).and_hms_opt(h, mi, s).unwrap())
}

fn resolver(sessions: Vec<(&str, &str)>, calendar: Option<TradingCalendar>) -> SessionResolver {
    let sessions = sessions
        .into_iter()
        .map(|(k, t)| (k.to_string(), template(t).unwrap()))
        .collect();
    SessionResolver::new(sh(), calendar, sessions).unwrap()
}

fn stock() -> Option<AssetType> {
    Some(AssetType::Stock)
}

#[test]
fn trading_blocks_merge_adjacent_non_break_segments() {
    let r = resolver(vec![], None);
    let stock = Some(AssetType::Stock);
    let blocks = r.trading_blocks("600000.SH", stock, d(2024, 1, 2)).unwrap();
    let spans: Vec<(i64, i64)> = blocks.iter().map(|b| (b.start, b.end)).collect();
    assert_eq!(
        spans,
        vec![
            (at(2024, 1, 2, 9, 15, 0), at(2024, 1, 2, 11, 30, 0)),
            (at(2024, 1, 2, 13, 0, 0), at(2024, 1, 2, 15, 0, 0)),
        ]
    );
    assert_eq!(blocks[1].index, 1);
}

#[test]
fn trading_blocks_night_futures_first_block_starts_previous_evening() {
    let r = resolver(vec![("au", "CN_FUTURES_NIGHT_0230")], None);
    let fut = Some(AssetType::Futures);
    // 周一交易日：夜盘从上周五 20:55 起
    let blocks = r.trading_blocks("au2406", fut, d(2024, 1, 8)).unwrap();
    assert_eq!(blocks[0].start, at(2024, 1, 5, 20, 55, 0));
    assert_eq!(blocks[0].end, at(2024, 1, 6, 2, 30, 0));
    assert_eq!(blocks.len(), 4);
}

#[test]
fn block_at_returns_none_in_lunch_break_and_block_otherwise() {
    let r = resolver(vec![], None);
    let stock = Some(AssetType::Stock);
    assert!(
        r.block_at("600000.SH", stock, at(2024, 1, 2, 12, 0, 0))
            .unwrap()
            .is_none()
    );
    let b = r
        .block_at("600000.SH", stock, at(2024, 1, 2, 14, 58, 0))
        .unwrap()
        .unwrap();
    assert_eq!((b.trading_day, b.index), (d(2024, 1, 2), 1));
    // 收盘时刻那一刻（end 本身）不属于块：调用方按区间内一点（ts-1）查询
    assert!(
        r.block_at("600000.SH", stock, at(2024, 1, 2, 15, 0, 0))
            .unwrap()
            .is_none()
    );
}

#[test]
fn stock_intraday_instants() {
    let r = resolver(vec![], None);
    let cases = [
        ((9, 14, 0), TradingSession::Closed),
        ((9, 15, 0), TradingSession::OpeningAuction),
        ((9, 25, 0), TradingSession::AuctionHold),
        ((9, 30, 0), TradingSession::Continuous),
        ((11, 30, 0), TradingSession::Break),
        ((13, 0, 0), TradingSession::Continuous),
        ((14, 57, 0), TradingSession::ClosingAuction),
        ((15, 0, 0), TradingSession::ClosingAuction), // 收盘那一笔归入最后一段
    ];
    for ((h, m, s), want) in cases {
        let got = r
            .resolve_instant("600000.SH", stock(), at(2024, 1, 2, h, m, s))
            .unwrap();
        assert_eq!(got.session, want, "{h}:{m}:{s}");
        assert_eq!(got.trading_day, d(2024, 1, 2));
    }
    // 15:00:01 属于下一个交易日的闭市间隙
    let after = r
        .resolve_instant("600000.SH", stock(), at(2024, 1, 2, 15, 0, 1))
        .unwrap();
    assert_eq!(
        after,
        Resolution {
            trading_day: d(2024, 1, 3),
            session: TradingSession::Closed
        }
    );
}

#[test]
fn end_stamped_minute_bars_without_interval() {
    let r = resolver(vec![], None);
    // 时间戳=区间终点，未知区间时按终点前 1ns 判断
    let bar = |h, m| {
        r.resolve_bar("600000.SH", stock(), None, at(2024, 1, 2, h, m, 0))
            .unwrap()
            .session
    };
    assert_eq!(bar(9, 31), TradingSession::Continuous);
    assert_eq!(bar(9, 30), TradingSession::AuctionHold);
    assert_eq!(bar(11, 30), TradingSession::Continuous);
    assert_eq!(bar(15, 0), TradingSession::ClosingAuction);
}

#[test]
fn daily_bar_interval_is_continuous() {
    let r = resolver(vec![], None);
    let (start, end) = r.day_bounds("600000.SH", stock(), d(2024, 1, 2)).unwrap();
    assert_eq!(start, at(2024, 1, 2, 9, 15, 0));
    assert_eq!(end, at(2024, 1, 2, 15, 0, 0));
    let got = r
        .resolve_bar("600000.SH", stock(), Some(start), end)
        .unwrap();
    assert_eq!(
        got,
        Resolution {
            trading_day: d(2024, 1, 2),
            session: TradingSession::Continuous
        }
    );
}

#[test]
fn auction_only_bar_reports_auction() {
    let r = resolver(vec![], None);
    // 9:15-9:25 的竞价 bar
    let got = r
        .resolve_bar(
            "600000.SH",
            stock(),
            Some(at(2024, 1, 2, 9, 15, 0)),
            at(2024, 1, 2, 9, 25, 0),
        )
        .unwrap();
    assert_eq!(got.session, TradingSession::OpeningAuction);
}

#[test]
fn friday_night_belongs_to_monday() {
    let r = resolver(vec![("rb", "CN_FUTURES_NIGHT_23")], None);
    let fut = Some(AssetType::Futures);
    // 2024-01-05 周五 22:00 → 交易日 2024-01-08 周一
    let got = r
        .resolve_instant("rb2405", fut, at(2024, 1, 5, 22, 0, 0))
        .unwrap();
    assert_eq!(
        got,
        Resolution {
            trading_day: d(2024, 1, 8),
            session: TradingSession::Continuous
        }
    );
    // 周五 15:00:01（日盘收盘后、夜盘前）→ 周一的闭市间隙
    let gap = r
        .resolve_instant("rb2405", fut, at(2024, 1, 5, 15, 0, 1))
        .unwrap();
    assert_eq!(
        gap,
        Resolution {
            trading_day: d(2024, 1, 8),
            session: TradingSession::Closed
        }
    );
    // 夜盘集合竞价
    let auction = r
        .resolve_instant("rb2405", fut, at(2024, 1, 5, 20, 56, 0))
        .unwrap();
    assert_eq!(auction.session, TradingSession::OpeningAuction);
    // 周六 01:00 → 夜盘已结束，仍属周一的闭市间隙
    let sat = r
        .resolve_instant("rb2405", fut, at(2024, 1, 6, 1, 0, 0))
        .unwrap();
    assert_eq!(
        sat,
        Resolution {
            trading_day: d(2024, 1, 8),
            session: TradingSession::Closed
        }
    );
}

#[test]
fn cross_midnight_night_session() {
    let r = resolver(vec![("au", "CN_FUTURES_NIGHT_0230")], None);
    let fut = Some(AssetType::Futures);
    // 周二 01:30 属于周二交易日的夜盘（锚定周一晚）
    let got = r
        .resolve_instant("au2406", fut, at(2024, 1, 9, 1, 30, 0))
        .unwrap();
    assert_eq!(
        got,
        Resolution {
            trading_day: d(2024, 1, 9),
            session: TradingSession::Continuous
        }
    );
    // 23:59:30 不再有缺口
    let late = r
        .resolve_instant("au2406", fut, at(2024, 1, 8, 23, 59, 30))
        .unwrap();
    assert_eq!(late.session, TradingSession::Continuous);
}

#[test]
fn builtin_calendar_is_default_for_china_timezone_only() {
    let fut = Some(AssetType::Futures);
    // 中国时区：内置交易所日历。元旦（2024-01-01 周一）休市，夜盘锚定上一交易日
    // 2023-12-29，周二 01:30 不在任何时段内
    let cn = resolver(vec![("au", "CN_FUTURES_NIGHT_0230")], None);
    assert!(cn.uses_builtin_calendar());
    assert!(cn.builtin_calendar_covers(d(2024, 1, 2)));
    assert!(!cn.is_session_day(d(2024, 1, 1)));
    assert_eq!(cn.next_session_day(d(2023, 12, 29)).unwrap(), d(2024, 1, 2));
    let got = cn
        .resolve_instant("au2406", fut, at(2024, 1, 2, 1, 30, 0))
        .unwrap();
    assert_eq!(got.session, TradingSession::Closed);
    // 覆盖范围之外不算“有数据”
    let (_, last) = crate::calendar::cn_exchange::coverage();
    assert!(!cn.builtin_calendar_covers(last.succ_opt().unwrap()));
    // 修正量叠加在内置日历上
    let mut adjusted = cn.clone();
    adjusted.set_calendar_overrides(&crate::calendar::trading_calendar::CalendarOverrides {
        added: vec![d(2024, 1, 1)],
        removed: vec![],
    });
    assert!(adjusted.is_session_day(d(2024, 1, 1)));
    assert!(!adjusted.is_session_day(d(2024, 2, 12)));
    // 显式日历、全日历兜底都不是内置日历
    let explicit = TradingCalendar::explicit([d(2024, 1, 1), d(2024, 1, 2)]).unwrap();
    assert!(!resolver(vec![], Some(explicit)).uses_builtin_calendar());
    assert!(!resolver(vec![("default", "ALWAYS_OPEN")], None).uses_builtin_calendar());
    // 非中国时区的非全天候表：仍按工作日，节假日照算交易日
    let clock = LocalClock::new(Some("Asia/Singapore"), 0);
    let pairs = vec![("default".to_string(), template("CN_STOCK").unwrap())];
    let other = SessionResolver::new(clock, None, pairs).unwrap();
    assert!(!other.uses_builtin_calendar());
    assert!(!other.builtin_calendar_covers(d(2024, 1, 2)));
    assert!(other.is_session_day(d(2024, 1, 1)));
}

#[test]
fn holiday_calendar_moves_night_to_next_session() {
    // 春节：2024-02-08 周四后休市，2024-02-19 周一复市
    let cal = TradingCalendar::explicit([
        d(2024, 2, 7),
        d(2024, 2, 8),
        d(2024, 2, 19),
        d(2024, 2, 20),
    ])
    .unwrap();
    let r = resolver(vec![("rb", "CN_FUTURES_NIGHT_23")], Some(cal));
    let got = r
        .resolve_instant(
            "rb2405",
            Some(AssetType::Futures),
            at(2024, 2, 8, 21, 30, 0),
        )
        .unwrap();
    assert_eq!(got.trading_day, d(2024, 2, 19));
}

#[test]
fn explicit_calendar_out_of_range_errors() {
    let cal = TradingCalendar::explicit([d(2024, 1, 2), d(2024, 1, 3)]).unwrap();
    let r = resolver(vec![], Some(cal));
    assert!(
        r.resolve_instant("600000.SH", stock(), at(2024, 1, 10, 10, 0, 0))
            .is_err()
    );
}

#[test]
fn prefix_and_asset_defaults() {
    let r = resolver(
        vec![
            ("IF", "CN_FUTURES_CFFEX_STOCK_INDEX_DAY"),
            ("i", "CN_FUTURES_NIGHT_23"),
        ],
        None,
    );
    assert_eq!(
        r.schedule_for("IF2401", Some(AssetType::Futures)).name,
        "CN_FUTURES_CFFEX_STOCK_INDEX_DAY"
    );
    assert_eq!(
        r.schedule_for("i2405", Some(AssetType::Futures)).name,
        "CN_FUTURES_NIGHT_23"
    );
    assert_eq!(r.schedule_for("600000.SH", stock()).name, "CN_STOCK");
    assert_eq!(
        r.schedule_for("ag2406", Some(AssetType::Futures)).name,
        "CN_FUTURES_DAY"
    );
    assert_eq!(r.schedule_for("BTCUSDT", None).name, "ALWAYS_OPEN");
    let with_default = resolver(vec![("default", "ALWAYS_OPEN")], None);
    assert_eq!(
        with_default.schedule_for("600000.SH", stock()).name,
        "ALWAYS_OPEN"
    );
}

#[test]
fn always_open_counts_weekends() {
    let r = resolver(vec![], None);
    let got = r
        .resolve_instant("BTCUSDT", None, at(2024, 1, 6, 12, 0, 0))
        .unwrap();
    assert_eq!(
        got,
        Resolution {
            trading_day: d(2024, 1, 6),
            session: TradingSession::Continuous
        }
    );
}

#[test]
fn same_name_schedules_do_not_share_cache() {
    let stock_segs = template("CN_STOCK").unwrap().segments;
    let open_segs = template("ALWAYS_OPEN").unwrap().segments;
    let a = SessionSchedule::new("X", stock_segs, FallbackCalendar::Weekdays).unwrap();
    let b = SessionSchedule::new("X", open_segs, FallbackCalendar::AllDays).unwrap();
    let r = SessionResolver::new(
        sh(),
        None,
        vec![("aaa".to_string(), a), ("bbb".to_string(), b)],
    )
    .unwrap();
    // 周一凌晨 3 点：两张表都归交易日 2024-01-08，缓存键只差表实例
    let ts = at(2024, 1, 8, 3, 0, 0);
    let ra = r.resolve_instant("aaa1", None, ts).unwrap();
    let rb = r.resolve_instant("bbb1", None, ts).unwrap();
    assert_eq!(ra.trading_day, d(2024, 1, 8));
    assert_eq!(ra.session, TradingSession::Closed);
    assert_eq!(rb.trading_day, d(2024, 1, 8));
    assert_eq!(rb.session, TradingSession::Continuous);
}

#[test]
fn bar_interval_starting_before_calendar_night() {
    let cal = TradingCalendar::explicit([d(2024, 1, 2), d(2024, 1, 3), d(2024, 1, 4)]).unwrap();
    let r = resolver(vec![("rb", "CN_FUTURES_NIGHT_23")], Some(cal));
    let got = r
        .resolve_bar(
            "rb2405",
            Some(AssetType::Futures),
            Some(at(2024, 1, 2, 15, 0, 0)),
            at(2024, 1, 3, 15, 0, 0),
        )
        .unwrap();
    assert_eq!(
        got,
        Resolution {
            trading_day: d(2024, 1, 3),
            session: TradingSession::Continuous
        }
    );
}

#[test]
fn bar_interval_starting_before_calendar_stock() {
    let cal = TradingCalendar::explicit([d(2024, 1, 2), d(2024, 1, 3)]).unwrap();
    let r = resolver(vec![], Some(cal));
    let got = r
        .resolve_bar(
            "600000.SH",
            stock(),
            Some(at(2024, 1, 1, 15, 0, 0)),
            at(2024, 1, 2, 15, 0, 0),
        )
        .unwrap();
    assert_eq!(
        got,
        Resolution {
            trading_day: d(2024, 1, 2),
            session: TradingSession::Continuous
        }
    );
}

fn first_day_night_resolver() -> SessionResolver {
    let cal = TradingCalendar::explicit([d(2024, 1, 2), d(2024, 1, 3), d(2024, 1, 4)]).unwrap();
    resolver(vec![("rb", "CN_FUTURES_NIGHT_23")], Some(cal))
}

#[test]
fn night_schedule_first_day_daytime_resolves() {
    let r = first_day_night_resolver();
    let fut = Some(AssetType::Futures);
    let got = r
        .resolve_instant("rb2405", fut, at(2024, 1, 2, 10, 0, 0))
        .unwrap();
    assert_eq!(
        got,
        Resolution {
            trading_day: d(2024, 1, 2),
            session: TradingSession::Continuous
        }
    );
    // 首日 day_bounds：只含日盘段（模板里第一个锚定当日的段起点 ~ 15:00）
    let first_same_day = template("CN_FUTURES_NIGHT_23")
        .unwrap()
        .segments
        .iter()
        .filter(|s| s.anchor == Anchor::TradingDay)
        .map(|s| s.start_sec)
        .min()
        .unwrap();
    let (start, end) = r.day_bounds("rb2405", fut, d(2024, 1, 2)).unwrap();
    assert_eq!(start, r.local_ns(d(2024, 1, 2), first_same_day));
    assert_eq!(end, at(2024, 1, 2, 15, 0, 0));
    // 第二天夜盘有前一交易日（首日），正常解析
    let night = r
        .resolve_instant("rb2405", fut, at(2024, 1, 2, 22, 0, 0))
        .unwrap();
    assert_eq!(night.trading_day, d(2024, 1, 3));
}

#[test]
fn night_schedule_first_day_night_needs_previous_day() {
    let r = first_day_night_resolver();
    let fut = Some(AssetType::Futures);
    // 日历首日前一晚（属首日交易日的夜盘）：缺前一交易日
    let err = r
        .resolve_instant("rb2405", fut, at(2024, 1, 1, 22, 0, 0))
        .unwrap_err();
    assert_eq!(
        err,
        CalendarError::NightNeedsPreviousDay {
            first: d(2024, 1, 2)
        }
    );
    assert!(err.to_string().contains("2024-01-01"), "{err}");
    // 首日凌晨早于日盘首段，同样无法确定
    let err = r
        .resolve_instant("rb2405", fut, at(2024, 1, 2, 3, 0, 0))
        .unwrap_err();
    assert!(matches!(err, CalendarError::NightNeedsPreviousDay { .. }));
}

#[test]
fn resolve_bar_rejects_non_positive_interval() {
    let r = resolver(vec![], None);
    let end = at(2024, 1, 2, 10, 0, 0);
    for s in [end, end + 1] {
        assert_eq!(
            r.resolve_bar("600000.SH", stock(), Some(s), end),
            Err(CalendarError::InvalidInterval { start: s, end })
        );
    }
    // i64::MIN 终点不得溢出 panic
    let _ = r.resolve_bar("BTCUSDT", None, None, i64::MIN);
}

#[test]
fn always_open_midnight_belongs_to_previous_day() {
    let r = resolver(vec![], None);
    let got = |ts| r.resolve_instant("BTCUSDT", None, ts).unwrap();
    // 0 点整 = 前一日的区间终点
    let exact = got(at(2024, 1, 3, 0, 0, 0));
    assert_eq!(
        exact,
        Resolution {
            trading_day: d(2024, 1, 2),
            session: TradingSession::Continuous
        }
    );
    // 0 点后 1ns 起属于当日
    let after = got(at(2024, 1, 3, 0, 0, 0) + 1);
    assert_eq!(
        after,
        Resolution {
            trading_day: d(2024, 1, 3),
            session: TradingSession::Continuous
        }
    );
}

#[test]
fn many_lookups_hit_cache() {
    let r = resolver(vec![], None);
    let base = at(2024, 1, 2, 9, 30, 0);
    for i in 0..200_000_i64 {
        let ts = base + (i % 14_400) * NS;
        assert!(r.resolve_instant("600000.SH", stock(), ts).is_ok());
    }
    assert!(r.windows.lock().unwrap().len() <= 3);
}

#[test]
fn china_timezone_detection() {
    assert!(is_china_timezone(Some("Asia/Shanghai"), 0));
    assert!(is_china_timezone(Some("Asia/Urumqi"), 0));
    assert!(is_china_timezone(Some("Asia/Chungking"), 0));
    assert!(is_china_timezone(Some("PRC"), 0));
    assert!(is_china_timezone(None, 8 * 3600));
    assert!(!is_china_timezone(Some("America/New_York"), 8 * 3600));
    assert!(!is_china_timezone(None, 0));
}

#[test]
fn effective_sessions_rule_b() {
    // 中国时区、未传：空（按资产类型取默认）
    assert!(effective_sessions(None, Some("Asia/Shanghai"), 8 * 3600).is_empty());
    // 非中国时区、未传：default = ALWAYS_OPEN
    let ny = effective_sessions(None, Some("America/New_York"), 0);
    assert_eq!(ny.len(), 1);
    assert_eq!(ny[0].0, "default");
    assert_eq!(ny[0].1.name, "ALWAYS_OPEN");
    // 非中国时区、传了但没有 default：补 default
    let user = vec![("rb".to_string(), template("CN_FUTURES_NIGHT_23").unwrap())];
    let got = effective_sessions(Some(user), Some("Europe/London"), 0);
    assert!(
        got.iter()
            .any(|(k, s)| k == "default" && s.name == "ALWAYS_OPEN")
    );
    assert!(got.iter().any(|(k, _)| k == "rb"));
    // 非中国时区、传了 default（大小写不敏感）：不覆盖
    let user = vec![("DEFAULT".to_string(), template("CN_STOCK").unwrap())];
    let got = effective_sessions(Some(user), Some("Europe/London"), 0);
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].1.name, "CN_STOCK");
}

#[test]
fn session_day_uses_latest_close_across_active_schedules() {
    // 股票 15:00 收盘、国债期货 15:15 收盘：会话日结束取 15:15
    let mut r = resolver(vec![("T", "CN_FUTURES_CFFEX_BOND_DAY")], None);
    r.set_active(&[
        ("600000.SH".to_string(), Some(AssetType::Stock)),
        ("T2412".to_string(), Some(AssetType::Futures)),
    ]);
    assert_eq!(
        r.session_day_end(d(2024, 1, 2)).unwrap(),
        at(2024, 1, 2, 15, 15, 0)
    );
    // 15:10 的股票迟到 tick 仍属当日会话（单品种解析会归下一交易日）
    assert_eq!(
        r.session_trading_day(at(2024, 1, 2, 15, 10, 0)).unwrap(),
        d(2024, 1, 2)
    );
    assert_eq!(
        r.session_trading_day(at(2024, 1, 2, 15, 15, 1)).unwrap(),
        d(2024, 1, 3)
    );
    let (prev_end, end) = r.session_day_span(d(2024, 1, 3)).unwrap();
    assert_eq!(prev_end, at(2024, 1, 2, 15, 15, 0));
    assert_eq!(end, at(2024, 1, 3, 15, 15, 0));
}

#[test]
fn session_day_with_night_futures_and_weekend() {
    let mut r = resolver(vec![("rb", "CN_FUTURES_NIGHT_23")], None);
    r.set_active(&[("rb2405".to_string(), Some(AssetType::Futures))]);
    // 周五 21:30 → 下周一
    assert_eq!(
        r.session_trading_day(at(2024, 1, 5, 21, 30, 0)).unwrap(),
        d(2024, 1, 8)
    );
    // 下周一的会话区间从上周五 15:00 开始
    let (prev_end, end) = r.session_day_span(d(2024, 1, 8)).unwrap();
    assert_eq!(prev_end, at(2024, 1, 5, 15, 0, 0));
    assert_eq!(end, at(2024, 1, 8, 15, 0, 0));
    // 周五之后的下一会话交易日是下周一
    assert_eq!(r.next_session_day(d(2024, 1, 5)).unwrap(), d(2024, 1, 8));
}

#[test]
fn session_day_first_start_and_first_continuous_start() {
    // 股票：首段 09:15 开盘集合竞价，首个连续竞价段 09:30
    let mut stock = resolver(vec![], None);
    stock.set_active(&[("600000.SH".to_string(), Some(AssetType::Stock))]);
    assert_eq!(
        stock.session_day_first_start(d(2024, 1, 2)).unwrap(),
        at(2024, 1, 2, 9, 15, 0)
    );
    assert_eq!(
        stock
            .session_day_first_continuous_start(d(2024, 1, 2))
            .unwrap(),
        Some(at(2024, 1, 2, 9, 30, 0))
    );
    // 夜盘期货：周一交易日从上周五 20:55 夜盘集合竞价开始、21:00 连续竞价
    let mut night = resolver(vec![("au", "CN_FUTURES_NIGHT_0230")], None);
    night.set_active(&[("au2406".to_string(), Some(AssetType::Futures))]);
    assert_eq!(
        night.session_day_first_start(d(2024, 1, 8)).unwrap(),
        at(2024, 1, 5, 20, 55, 0)
    );
    assert_eq!(
        night
            .session_day_first_continuous_start(d(2024, 1, 8))
            .unwrap(),
        Some(at(2024, 1, 5, 21, 0, 0))
    );
    // 混合在用表取最小值
    let mut mixed = resolver(vec![("au", "CN_FUTURES_NIGHT_0230")], None);
    mixed.set_active(&[
        ("600000.SH".to_string(), Some(AssetType::Stock)),
        ("au2406".to_string(), Some(AssetType::Futures)),
    ]);
    assert_eq!(
        mixed.session_day_first_start(d(2024, 1, 8)).unwrap(),
        at(2024, 1, 5, 20, 55, 0)
    );
    assert_eq!(
        mixed.session_calendar_before(d(2024, 1, 8)).unwrap(),
        d(2024, 1, 5)
    );
}

#[test]
fn session_calendar_all_days_only_when_every_active_schedule_is_always_open() {
    let mut r = resolver(vec![("default", "ALWAYS_OPEN")], None);
    r.set_active(&[("BTCUSDT".to_string(), None)]);
    // 周六 12:00 属于周六
    assert_eq!(
        r.session_trading_day(at(2024, 1, 6, 12, 0, 0)).unwrap(),
        d(2024, 1, 6)
    );
    let mut mixed = resolver(vec![("BTC", "ALWAYS_OPEN")], None);
    mixed.set_active(&[
        ("BTCUSDT".to_string(), None),
        ("600000.SH".to_string(), Some(AssetType::Stock)),
    ]);
    // 混合时会话日历为工作日：周六 12:00 归下周一
    assert_eq!(
        mixed.session_trading_day(at(2024, 1, 6, 12, 0, 0)).unwrap(),
        d(2024, 1, 8)
    );
    assert!(!mixed.is_session_day(d(2024, 1, 6)));
    assert!(mixed.is_session_day(d(2024, 1, 8)));
}

#[test]
fn is_session_day_follows_session_calendar() {
    let mut crypto = resolver(vec![("default", "ALWAYS_OPEN")], None);
    crypto.set_active(&[("BTCUSDT".to_string(), None)]);
    assert!(crypto.is_session_day(d(2024, 1, 6)));
    let explicit = TradingCalendar::explicit([d(2024, 1, 5), d(2024, 1, 8)]).unwrap();
    let r = resolver(vec![], Some(explicit));
    assert!(r.is_session_day(d(2024, 1, 5)));
    assert!(!r.is_session_day(d(2024, 1, 4)));
}

#[test]
fn segment_span_at_returns_segment_and_gap() {
    let r = resolver(vec![], None);
    let stock = Some(AssetType::Stock);
    // 10:00 在上午连续竞价 [09:30, 11:30)
    let (s, e, sess) = r
        .segment_span_at("600000.SH", stock, at(2024, 1, 2, 10, 0, 0))
        .unwrap();
    assert_eq!(
        (s, e, sess),
        (
            at(2024, 1, 2, 9, 30, 0),
            at(2024, 1, 2, 11, 30, 0),
            TradingSession::Continuous
        )
    );
    // 14:58 在收盘竞价 [14:57, 15:00)
    let (s, e, sess) = r
        .segment_span_at("600000.SH", stock, at(2024, 1, 2, 14, 58, 0))
        .unwrap();
    assert_eq!(
        (s, e, sess),
        (
            at(2024, 1, 2, 14, 57, 0),
            at(2024, 1, 2, 15, 0, 0),
            TradingSession::ClosingAuction
        )
    );
    // 20:00 在收盘后到次日开盘前的间隙：Closed，区间 [15:00, 次日 09:15)
    let (s, e, sess) = r
        .segment_span_at("600000.SH", stock, at(2024, 1, 2, 20, 0, 0))
        .unwrap();
    assert_eq!(sess, TradingSession::Closed);
    assert_eq!(s, at(2024, 1, 2, 15, 0, 0));
    assert_eq!(e, at(2024, 1, 3, 9, 15, 0));
}

#[test]
fn uses_all_days_fallback_only_without_calendar_and_all_always_open() {
    let mut crypto = resolver(vec![("default", "ALWAYS_OPEN")], None);
    crypto.set_active(&[("BTCUSDT".to_string(), None)]);
    assert!(crypto.uses_all_days_fallback());
    // 混有中国股票（工作日缺省日历）时不是全日历兜底
    let mut mixed = resolver(vec![("BTC", "ALWAYS_OPEN")], None);
    mixed.set_active(&[
        ("BTCUSDT".to_string(), None),
        ("600000.SH".to_string(), Some(AssetType::Stock)),
    ]);
    assert!(!mixed.uses_all_days_fallback());
    // 显式交易日历：不是兜底
    let cal = TradingCalendar::explicit([d(2024, 1, 2)]).unwrap();
    let mut explicit = resolver(vec![("default", "ALWAYS_OPEN")], Some(cal));
    explicit.set_active(&[("BTCUSDT".to_string(), None)]);
    assert!(!explicit.uses_all_days_fallback());
}

#[test]
fn session_level_instant_takes_highest_rank_across_active_schedules() {
    let mut r = resolver(vec![], None);
    r.set_active(&[
        ("600000.SH".to_string(), Some(AssetType::Stock)),
        ("rb2405".to_string(), Some(AssetType::Futures)),
    ]);
    // 08:57：期货开盘竞价、股票闭市 → OpeningAuction
    assert_eq!(
        r.session_level_instant(at(2024, 1, 2, 8, 57, 0)),
        TradingSession::OpeningAuction
    );
    // 10:20：期货小节休息、股票连续 → Continuous
    assert_eq!(
        r.session_level_instant(at(2024, 1, 2, 10, 20, 0)),
        TradingSession::Continuous
    );
}

#[test]
fn session_level_instant_out_of_calendar_falls_back_to_continuous() {
    let cal = TradingCalendar::explicit([d(2024, 1, 2), d(2024, 1, 3)]).unwrap();
    let r = resolver(vec![], Some(cal));
    // 01-04 超出日历：与撮合的回退一致，按连续竞价
    assert_eq!(
        r.session_level_instant(at(2024, 1, 4, 10, 0, 0)),
        TradingSession::Continuous
    );
    // 日历内的闭市时刻照常是 Closed
    assert_eq!(
        r.session_level_instant(at(2024, 1, 2, 20, 0, 0)),
        TradingSession::Closed
    );
}

#[test]
fn session_at_instant_caches_per_schedule_and_instant() {
    use std::sync::atomic::Ordering;
    let r = resolver(vec![], None);
    let ts = at(2024, 1, 2, 10, 0, 0);
    // 两只股票共用 CN_STOCK 时段表：同一时刻只解析一次
    let a = r.session_at_instant("600000.SH", stock(), ts);
    let b = r.session_at_instant("000001.SZ", stock(), ts);
    assert_eq!(a, Some(TradingSession::Continuous));
    assert_eq!(b, a);
    assert_eq!(r.instant_resolves.load(Ordering::Relaxed), 1);
    // 不同时段表、不同时刻各解析一次；结果与 resolve_instant 一致
    let fut = r.session_at_instant("rb2405", Some(AssetType::Futures), ts);
    assert_eq!(r.instant_resolves.load(Ordering::Relaxed), 2);
    assert_eq!(
        fut,
        Some(
            r.resolve_instant("rb2405", Some(AssetType::Futures), ts)
                .unwrap()
                .session
        )
    );
    let noon = at(2024, 1, 2, 12, 0, 0);
    assert_eq!(
        r.session_at_instant("600000.SH", stock(), noon),
        Some(TradingSession::Break)
    );
    assert_eq!(r.instant_resolves.load(Ordering::Relaxed), 3);
}

#[test]
fn session_at_instant_caches_errors_as_none() {
    use std::sync::atomic::Ordering;
    let cal = TradingCalendar::explicit([d(2024, 1, 2), d(2024, 1, 3)]).unwrap();
    let r = resolver(vec![], Some(cal));
    let ts = at(2024, 1, 4, 10, 0, 0);
    assert_eq!(r.session_at_instant("600000.SH", stock(), ts), None);
    assert_eq!(r.session_at_instant("000001.SZ", stock(), ts), None);
    assert_eq!(r.instant_resolves.load(Ordering::Relaxed), 1);
}

#[test]
fn segment_span_at_weekend_gap() {
    let r = resolver(vec![], None);
    // 周五 20:00：间隙跨周末，[周五 15:00, 下周一 09:15)
    let got = r
        .segment_span_at("600000.SH", stock(), at(2024, 1, 5, 20, 0, 0))
        .unwrap();
    assert_eq!(
        got,
        (
            at(2024, 1, 5, 15, 0, 0),
            at(2024, 1, 8, 9, 15, 0),
            TradingSession::Closed
        )
    );
}

#[test]
fn segment_span_at_night_futures_gap_ends_at_night_auction() {
    let r = resolver(vec![("rb", "CN_FUTURES_NIGHT_23")], None);
    // 周五 20:00：日盘收盘后、夜盘集合竞价前，右界为周五 20:55
    let got = r
        .segment_span_at("rb2405", Some(AssetType::Futures), at(2024, 1, 5, 20, 0, 0))
        .unwrap();
    assert_eq!(
        got,
        (
            at(2024, 1, 5, 15, 0, 0),
            at(2024, 1, 5, 20, 55, 0),
            TradingSession::Closed
        )
    );
}

#[test]
fn segment_span_at_explicit_calendar_edges() {
    let cal = TradingCalendar::explicit([d(2024, 1, 2), d(2024, 1, 3)]).unwrap();
    let r = resolver(vec![], Some(cal));
    // 日历首日开盘前：没有前一交易日，左界无界
    let got = r
        .segment_span_at("600000.SH", stock(), at(2024, 1, 2, 8, 0, 0))
        .unwrap();
    assert_eq!(
        got,
        (i64::MIN, at(2024, 1, 2, 9, 15, 0), TradingSession::Closed)
    );
    // 早于日历首日当天：与 resolve_instant 一致，超出日历范围报错
    assert!(
        r.segment_span_at("600000.SH", stock(), at(2024, 1, 1, 20, 0, 0))
            .is_err()
    );
    // 日历末日收盘之后：找不到下一交易日，报错
    assert!(
        r.segment_span_at("600000.SH", stock(), at(2024, 1, 3, 20, 0, 0))
            .is_err()
    );
}

fn custom(segs: &[(&str, &str, &str)]) -> SessionSpec {
    SessionSpec::Custom(
        segs.iter()
            .map(|(a, b, c)| CustomSegment {
                start: a.to_string(),
                end: b.to_string(),
                session: c.to_string(),
                anchor: None,
            })
            .collect(),
    )
}

#[test]
fn build_sessions_normalizes_keys_and_rejects_duplicates() {
    let built = build_sessions(vec![
        (
            " RB ".to_string(),
            SessionSpec::Template("cn_futures_night_23".to_string()),
        ),
        (
            "xx".to_string(),
            custom(&[("21:00", "02:30", "continuous")]),
        ),
    ])
    .unwrap();
    let keys: Vec<&str> = built.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(keys, vec!["rb", "xx"]);
    assert_eq!(built[1].1.fallback_calendar, FallbackCalendar::Weekdays);

    let dup = build_sessions(vec![
        (
            "default".to_string(),
            SessionSpec::Template("CN_STOCK".to_string()),
        ),
        (
            " DEFAULT ".to_string(),
            SessionSpec::Template("ALWAYS_OPEN".to_string()),
        ),
    ])
    .unwrap_err();
    assert!(dup.contains("重复"), "{dup}");
    let empty = build_sessions(vec![(
        "  ".to_string(),
        SessionSpec::Template("CN_STOCK".to_string()),
    )])
    .unwrap_err();
    assert!(empty.contains("不能为空"), "{empty}");
    let unknown = build_sessions(vec![(
        "rb".to_string(),
        SessionSpec::Template("NOPE".to_string()),
    )])
    .unwrap_err();
    assert!(unknown.contains("未知时段模板"), "{unknown}");
}

#[test]
fn custom_night_schedule_resolves_to_next_trading_day() {
    let sessions = build_sessions(vec![(
        "xx".to_string(),
        custom(&[
            ("21:00", "02:30", "continuous"),
            ("09:00", "10:15", "continuous"),
            ("10:30", "11:30", "continuous"),
        ]),
    )])
    .unwrap();
    let r = SessionResolver::new(sh(), None, sessions).unwrap();
    let fut = Some(AssetType::Futures);
    // 周五 21:30 属下周一交易日
    let got = r
        .resolve_instant("xx2405", fut, at(2024, 1, 5, 21, 30, 0))
        .unwrap();
    assert_eq!(got.trading_day, d(2024, 1, 8));
    assert_eq!(got.session, TradingSession::Continuous);
    let gap = r
        .resolve_instant("xx2405", fut, at(2024, 1, 8, 10, 20, 0))
        .unwrap();
    assert_eq!(gap.session, TradingSession::Closed);
}

#[test]
fn option_follows_registered_futures_underlying() {
    let opt = Some(AssetType::Option);
    let fut = Some(AssetType::Futures);
    let mut r = resolver(vec![("au", "CN_FUTURES_NIGHT_0230")], None);
    // 14:58：CN_OPTION 为收盘集合竞价，期货日盘为连续竞价
    let ts = at(2024, 1, 8, 14, 58, 0);
    r.set_active(&[
        ("ag2406".to_string(), fut),
        ("10007000".to_string(), opt),
        ("m2405-C-3000".to_string(), opt),
    ]);
    r.set_option_underlyings(&[
        ("m2405-C-3000".to_string(), "AG2406".to_string()),
        ("10007000".to_string(), "510050.SH".to_string()),
    ]);
    let s = r.resolve_instant("m2405-C-3000", opt, ts).unwrap();
    assert_eq!(s.session, TradingSession::Continuous);
    // ETF 期权：标的未登记为期货，保持 CN_OPTION
    let s = r.resolve_instant("10007000", opt, ts).unwrap();
    assert_eq!(s.session, TradingSession::ClosingAuction);
    // 标的命中 sessions 前缀：期权随标的用夜盘表；在用表随映射重算
    r.set_option_underlyings(&[("m2405-C-3000".to_string(), "au2406".to_string())]);
    assert!(!r.active_schedules().iter().any(|s| s.has_night()));
    r.set_active(&[
        ("au2406".to_string(), fut),
        ("m2405-C-3000".to_string(), opt),
    ]);
    let night = r
        .resolve_instant("m2405-C-3000", opt, at(2024, 1, 5, 21, 30, 0))
        .unwrap();
    assert_eq!(night.session, TradingSession::Continuous);
    assert_eq!(night.trading_day, d(2024, 1, 8));
    // 克隆体保留映射
    let c = r.clone();
    let night = c
        .resolve_instant("m2405-C-3000", opt, at(2024, 1, 5, 21, 30, 0))
        .unwrap();
    assert_eq!(night.session, TradingSession::Continuous);
    // 期权自身命中前缀时前缀优先
    let mut r2 = resolver(
        vec![("au", "CN_FUTURES_NIGHT_0230"), ("m", "CN_FUTURES_DAY")],
        None,
    );
    r2.set_active(&[("au2406".to_string(), fut)]);
    r2.set_option_underlyings(&[("m2405-C-3000".to_string(), "au2406".to_string())]);
    let s = r2
        .resolve_instant("m2405-C-3000", opt, at(2024, 1, 5, 21, 30, 0))
        .unwrap();
    assert_eq!(s.session, TradingSession::Closed);
}
