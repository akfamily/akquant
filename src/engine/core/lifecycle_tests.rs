use super::Engine;
use crate::model::Timer;
use crate::model::timer::{LIFECYCLE_PRE_OPEN, LIFECYCLE_TIMER_PREFIX};
use chrono::NaiveDate;

fn d(m: u32, day: u32) -> NaiveDate {
    NaiveDate::from_ymd_opt(2024, m, day).unwrap()
}

/// 上海本地时间 → UTC 纳秒。
fn sh(m: u32, day: u32, h: u32, mi: u32) -> i64 {
    crate::calendar::clock::LocalClock::new(Some("Asia/Shanghai"), 8 * 3600)
        .local_to_nanos(d(m, day).and_hms_opt(h, mi, 0).unwrap())
}

fn lifecycle_timers(engine: &Engine) -> Vec<(i64, String)> {
    let mut out: Vec<(i64, String)> = engine
        .timers
        .iter()
        .filter(|t| t.is_lifecycle())
        .map(|t: &Timer| {
            (
                t.timestamp,
                t.payload[LIFECYCLE_TIMER_PREFIX.len()..].to_string(),
            )
        })
        .collect();
    out.sort();
    out
}

fn always_open(engine: &mut Engine) {
    engine.session_config.sessions = Some(vec![("default".to_string(), "ALWAYS_OPEN".to_string())]);
    engine.invalidate_session_resolver();
}

#[test]
fn backtest_stock_schedule_follows_formula_and_dedupes() {
    let mut engine = Engine::new();
    engine.schedule_lifecycle(d(1, 3), i64::MIN).unwrap();
    assert_eq!(
        lifecycle_timers(&engine),
        vec![
            (sh(1, 3, 9, 15) - 1, "pre_open|2024-01-03".to_string()),
            (sh(1, 3, 9, 30) + 1, "before_trading|2024-01-03".to_string()),
        ]
    );
    // 同一交易日或更早的交易日不重复排程
    engine.schedule_lifecycle(d(1, 3), i64::MIN).unwrap();
    engine.schedule_lifecycle(d(1, 2), i64::MIN).unwrap();
    assert_eq!(lifecycle_timers(&engine).len(), 2);
    // 不晚于 not_before 的时刻跳过（续跑同日）
    engine.schedule_lifecycle(d(1, 4), sh(1, 4, 9, 20)).unwrap();
    let timers = lifecycle_timers(&engine);
    assert_eq!(timers.len(), 3);
    assert_eq!(
        timers[2],
        (sh(1, 4, 9, 30) + 1, "before_trading|2024-01-04".to_string())
    );
}

#[test]
fn always_open_pre_open_waits_for_previous_close_timer() {
    // 全天连续：D 的首段起点即 D-1 收盘；盘前取上一交易日收盘定时器 + 1ns
    let mut backtest = Engine::new();
    always_open(&mut backtest);
    backtest.schedule_lifecycle(d(1, 3), i64::MIN).unwrap();
    let midnight = sh(1, 3, 0, 0);
    assert_eq!(
        lifecycle_timers(&backtest),
        vec![
            (midnight + 2, "pre_open|2024-01-03".to_string()),
            (midnight + 3, "before_trading|2024-01-03".to_string()),
        ]
    );
    // 实盘收盘定时器有宽限：盘前在宽限之后
    let mut live = Engine::new();
    live.state.feed = crate::data::DataFeed::create_live();
    always_open(&mut live);
    live.schedule_lifecycle(d(1, 3), i64::MIN).unwrap();
    let grace = live.live_day_close_delay_ns;
    assert_eq!(
        lifecycle_timers(&live),
        vec![
            (midnight + grace + 1, "pre_open|2024-01-03".to_string()),
            (
                midnight + grace + 2,
                "before_trading|2024-01-03".to_string()
            ),
        ]
    );
}

#[test]
fn lifecycle_dispatch_gated_per_hook_and_by_pending_deliveries() {
    use crate::model::timer::{
        LIFECYCLE_AFTER_TRADING, LIFECYCLE_BEFORE_TRADING, LIFECYCLE_PRE_OPEN,
    };
    let mut engine = Engine::new();
    // 缺省（直接驱动引擎）全部派发
    for kind in [
        LIFECYCLE_PRE_OPEN,
        LIFECYCLE_BEFORE_TRADING,
        LIFECYCLE_AFTER_TRADING,
    ] {
        assert!(engine.should_dispatch_lifecycle(kind));
    }
    engine.lifecycle_hooks_dispatch = super::LifecycleHooksDispatch {
        pre_open: false,
        before_trading: true,
        after_trading: false,
    };
    assert!(!engine.should_dispatch_lifecycle(LIFECYCLE_PRE_OPEN));
    assert!(engine.should_dispatch_lifecycle(LIFECYCLE_BEFORE_TRADING));
    assert!(!engine.should_dispatch_lifecycle(LIFECYCLE_AFTER_TRADING));
    // 有过期单要送达时收盘后事件照常派发
    engine
        .state
        .order_manager
        .current_step_expired_orders
        .push(crate::model::Order::test_new(
            "o1",
            "600000.SH",
            crate::model::OrderSide::Buy,
            crate::model::OrderType::Market,
            rust_decimal::Decimal::ONE,
        ));
    assert!(engine.should_dispatch_lifecycle(LIFECYCLE_AFTER_TRADING));
    assert!(!engine.should_dispatch_lifecycle(LIFECYCLE_PRE_OPEN));
}

#[test]
fn live_chain_schedules_next_trading_day_on_before_trading() {
    let mut engine = Engine::new();
    engine.state.feed = crate::data::DataFeed::create_live();
    engine.schedule_lifecycle(d(1, 5), i64::MIN).unwrap();
    // 弹出周五的 before_trading 后，堆中出现下周一的 pre_open / before_trading
    let timers = lifecycle_timers(&engine);
    let before = Timer {
        timestamp: timers[1].0,
        payload: format!("{LIFECYCLE_TIMER_PREFIX}{}", timers[1].1),
        owner: None,
    };
    engine.timers.clear();
    engine.chain_live_lifecycle(&before).unwrap();
    assert_eq!(
        lifecycle_timers(&engine),
        vec![
            (sh(1, 8, 9, 15) - 1, "pre_open|2024-01-08".to_string()),
            (sh(1, 8, 9, 30) + 1, "before_trading|2024-01-08".to_string()),
        ]
    );
    // pre_open（当日有连续竞价段）不串联
    let mut engine = Engine::new();
    engine.state.feed = crate::data::DataFeed::create_live();
    let pre_open = Timer {
        timestamp: sh(1, 5, 9, 15) - 1,
        payload: format!("{LIFECYCLE_TIMER_PREFIX}pre_open|2024-01-05"),
        owner: None,
    };
    engine.chain_live_lifecycle(&pre_open).unwrap();
    assert!(lifecycle_timers(&engine).is_empty());
}

#[test]
fn live_chain_at_calendar_end_warns_instead_of_failing() {
    // 显式交易日历到 01-04 为止：01-04 的 before_trading 串联不到下一交易日，
    // 只告警（一次）不报错。内置时段表都有连续竞价段，pre_open 串联分支无法用
    // 内置模板构造，由 before_trading 分支覆盖同一排程函数。
    let mut engine = Engine::new();
    engine.state.feed = crate::data::DataFeed::create_live();
    engine.session_config.trading_calendar = Some(vec![d(1, 2), d(1, 3), d(1, 4)]);
    engine.invalidate_session_resolver();
    let before = Timer {
        timestamp: sh(1, 4, 9, 30) + 1,
        payload: format!("{LIFECYCLE_TIMER_PREFIX}before_trading|2024-01-04"),
        owner: None,
    };
    engine.chain_live_lifecycle(&before).unwrap();
    assert!(lifecycle_timers(&engine).is_empty());
    assert!(engine.lifecycle_chain_warned);
    // 01-03 的 before_trading 串联到 01-04
    let before = Timer {
        timestamp: sh(1, 3, 9, 30) + 1,
        payload: format!("{LIFECYCLE_TIMER_PREFIX}before_trading|2024-01-03"),
        owner: None,
    };
    engine.chain_live_lifecycle(&before).unwrap();
    assert_eq!(
        lifecycle_timers(&engine)[0],
        (sh(1, 4, 9, 15) - 1, "pre_open|2024-01-04".to_string())
    );
}

#[cfg(feature = "python")]
#[test]
fn prestart_context_reads_account_without_touching_engine_state() {
    let mut engine = Engine::new();
    engine.set_cash(123_456.0);
    let slots_before = engine.strategy_slots.len();
    let contexts_before = engine.strategy_contexts.len();

    let ctx = engine.build_prestart_context();

    assert_eq!(ctx.cash, rust_decimal::Decimal::from(123_456));
    assert_eq!(ctx.account_equity, 123_456.0);
    assert!(ctx.positions.is_empty());
    // 只读: 不建槽位、不留上下文、不登记订单台账、不解析交易日
    assert_eq!(engine.strategy_slots.len(), slots_before);
    assert_eq!(engine.strategy_contexts.len(), contexts_before);
    assert!(engine.order_ledgers.is_empty());
    assert!(engine.session_resolver.is_none());
    assert_eq!(
        engine.state.portfolio.cash,
        rust_decimal::Decimal::from(123_456)
    );
}

#[cfg(feature = "python")]
#[test]
fn prestart_context_reflects_restored_positions() {
    let mut engine = Engine::new();
    engine.set_cash(50_000.0);
    std::sync::Arc::make_mut(&mut engine.state.portfolio.positions)
        .insert("AAA".to_string(), rust_decimal::Decimal::from(1000));
    std::sync::Arc::make_mut(&mut engine.state.portfolio.available_positions)
        .insert("AAA".to_string(), rust_decimal::Decimal::from(1000));

    let ctx = engine.build_prestart_context();

    assert_eq!(
        ctx.positions.get("AAA"),
        Some(&rust_decimal::Decimal::from(1000))
    );
    assert_eq!(
        ctx.available_positions.get("AAA"),
        Some(&rust_decimal::Decimal::from(1000))
    );
}

#[test]
fn live_session_start_schedules_today_or_next_trading_day() {
    // 09:20 开始：当日盘前已过，只排当日开始交易
    let mut engine = Engine::new();
    engine.state.feed = crate::data::DataFeed::create_live();
    engine.schedule_live_lifecycle(sh(1, 2, 9, 20)).unwrap();
    assert_eq!(
        lifecycle_timers(&engine),
        vec![(sh(1, 2, 9, 30) + 1, "before_trading|2024-01-02".to_string())]
    );
    // 10:00 开始：当日开始交易已过，改排下一交易日
    let mut engine = Engine::new();
    engine.state.feed = crate::data::DataFeed::create_live();
    engine.schedule_live_lifecycle(sh(1, 2, 10, 0)).unwrap();
    assert_eq!(
        lifecycle_timers(&engine),
        vec![
            (sh(1, 3, 9, 15) - 1, "pre_open|2024-01-03".to_string()),
            (sh(1, 3, 9, 30) + 1, "before_trading|2024-01-03".to_string()),
        ]
    );
    // 周六：属下周一交易日
    let mut engine = Engine::new();
    engine.state.feed = crate::data::DataFeed::create_live();
    engine.schedule_live_lifecycle(sh(1, 6, 12, 0)).unwrap();
    let timers = lifecycle_timers(&engine);
    assert_eq!(
        timers[0],
        (
            sh(1, 8, 9, 15) - 1,
            format!("{LIFECYCLE_PRE_OPEN}|2024-01-08")
        )
    );
}

#[test]
fn live_session_start_registers_day_close_timers_by_calendar() {
    let day_closes = |engine: &Engine| {
        let mut v: Vec<(i64, String)> = engine
            .timers
            .iter()
            .filter(|t| t.is_day_close())
            .map(|t| (t.timestamp, t.payload.clone()))
            .collect();
        v.sort();
        v
    };
    let grace = crate::model::timer::LIVE_DAY_CLOSE_GRACE_NS;
    // 10:00 开始：当日开始交易已过、改排下一交易日；两日的收盘定时器都登记
    let mut engine = Engine::new();
    engine.state.feed = crate::data::DataFeed::create_live();
    engine.schedule_live_lifecycle(sh(1, 2, 10, 0)).unwrap();
    assert_eq!(
        day_closes(&engine),
        vec![
            (
                sh(1, 2, 15, 0) + grace,
                "__akq_day_close__|2024-01-02".to_string()
            ),
            (
                sh(1, 3, 15, 0) + grace,
                "__akq_day_close__|2024-01-03".to_string()
            ),
        ]
    );
    // 重复排程（如续跑补登记后再排）按键去重
    engine.schedule_live_lifecycle(sh(1, 2, 10, 0)).unwrap();
    assert_eq!(day_closes(&engine).len(), 2);
    // 宽限可配置：收盘定时器与下一交易日盘前同步后移
    let mut engine = Engine::new();
    engine.state.feed = crate::data::DataFeed::create_live();
    engine.live_day_close_delay_ns = 5_000_000_000;
    engine.schedule_live_lifecycle(sh(1, 2, 9, 0)).unwrap();
    assert_eq!(
        day_closes(&engine),
        vec![(
            sh(1, 2, 15, 0) + 5_000_000_000,
            "__akq_day_close__|2024-01-02".to_string()
        )]
    );
    // 已结算的交易日不再登记
    let mut engine = Engine::new();
    engine.state.feed = crate::data::DataFeed::create_live();
    engine.last_settled_trading_day = Some(d(1, 2));
    engine.schedule_live_lifecycle(sh(1, 2, 9, 0)).unwrap();
    assert!(day_closes(&engine).is_empty());
    // 续跑补登记（存档日 01-02 未结算）与日历登记同键：只存一个
    let mut engine = Engine::new();
    engine.state.feed = crate::data::DataFeed::create_live();
    engine.current_trading_day = Some(d(1, 2));
    engine.last_settled_trading_day = Some(d(1, 1));
    engine.schedule_resumed_day_close().unwrap();
    engine.schedule_live_lifecycle(sh(1, 2, 10, 0)).unwrap();
    let closes = day_closes(&engine);
    assert_eq!(
        closes
            .iter()
            .filter(|(_, p)| p == "__akq_day_close__|2024-01-02")
            .count(),
        1
    );
    // 回测不按日历登记（schedule_lifecycle 只排盘前/开始交易）
    let mut backtest = Engine::new();
    backtest.schedule_lifecycle(d(1, 2), i64::MIN).unwrap();
    assert!(day_closes(&backtest).is_empty());
}
#[test]
fn live_anchor_registers_whole_anchor_day_lifecycle() {
    // replay 锚点 10:00 - 1ns：锚点当日早于锚点的盘前/开始交易照常登记，
    // 当日收盘定时器登记；下一交易日留给 before_trading 串联（不提前排）。
    let mut engine = Engine::new();
    engine.state.feed = crate::data::DataFeed::create_live();
    engine.live_day_close_delay_ns = 0;
    engine
        .schedule_live_lifecycle_anchored(sh(1, 2, 10, 0) - 1)
        .unwrap();
    assert_eq!(
        lifecycle_timers(&engine),
        vec![
            (sh(1, 2, 9, 15) - 1, "pre_open|2024-01-02".to_string()),
            (sh(1, 2, 9, 30) + 1, "before_trading|2024-01-02".to_string()),
        ]
    );
    let closes: Vec<String> = engine
        .timers
        .iter()
        .filter(|t| t.is_day_close())
        .map(|t| t.payload.clone())
        .collect();
    assert_eq!(closes, vec!["__akq_day_close__|2024-01-02".to_string()]);
}

#[cfg(feature = "python")]
#[test]
fn live_replay_end_awaits_close_only_when_last_event_reaches_close() {
    let mut engine = Engine::new();
    engine.state.feed = crate::data::DataFeed::create_live();
    // 末事件在收盘时刻：等末日结算
    assert!(engine.set_live_replay_end(Some(sh(1, 3, 15, 0))).unwrap());
    let close = engine.live_replay_close.expect("应设置收尾状态");
    assert_eq!(close.day, d(1, 3));
    assert_eq!(close.last_event_ns, sh(1, 3, 15, 0));
    assert!(!close.last_event_seen && !close.settled && close.deadline_ns.is_none());
    // 末事件在盘中：不等结算，并清除先前状态
    assert!(!engine.set_live_replay_end(Some(sh(1, 3, 10, 0))).unwrap());
    assert!(engine.live_replay_close.is_none());
    // None 清除
    assert!(engine.set_live_replay_end(Some(sh(1, 3, 15, 0))).unwrap());
    assert!(!engine.set_live_replay_end(None).unwrap());
    assert!(engine.live_replay_close.is_none());
}

fn day_close_keys(engine: &Engine) -> Vec<String> {
    let mut keys: Vec<String> = engine
        .timers
        .iter()
        .filter(|t| t.is_day_close())
        .map(|t| t.payload.clone())
        .collect();
    keys.sort();
    keys
}

/// replay 锚定 `m-day` 10:00，before_trading 已串联排好下一交易日的生命周期与
/// 收盘定时器；当日已开日，当日盘前/开始交易已触发。
///
/// 用新加坡时区（同为 UTC+8、无夏令时）加 CN_STOCK 时段表：非中国时区不启用内置
/// 交易所日历，缺省日历按工作日推算，行情源交易日的修正才有可修正的对象。
fn chained_engine(m: u32, day: u32) -> Engine {
    let mut engine = Engine::new();
    engine.timezone_name = Some("Asia/Singapore".to_string());
    engine.session_config.sessions = Some(vec![("default".to_string(), "CN_STOCK".to_string())]);
    engine.state.feed = crate::data::DataFeed::create_live();
    engine.live_day_close_delay_ns = 0;
    let anchor = sh(m, day, 10, 0) - 1;
    engine.live_lifecycle_anchor_ns = Some(anchor);
    engine.schedule_live_lifecycle_anchored(anchor).unwrap();
    engine
        .schedule_next_session_lifecycle(d(m, day), sh(m, day, 9, 30) + 1)
        .unwrap();
    engine.current_trading_day = Some(d(m, day));
    engine
        .timers
        .retain(|t| !t.lifecycle().is_some_and(|(_, x)| x == d(m, day)));
    engine
}

/// 09-30（国庆前最后一个交易日）已串联排好 10-01。
fn holiday_engine() -> Engine {
    chained_engine(9, 30)
}

#[test]
fn source_trading_day_corrects_default_calendar_and_reschedules() {
    let mut engine = holiday_engine();
    assert!(
        lifecycle_timers(&engine)
            .iter()
            .any(|(_, p)| p == "pre_open|2024-10-01")
    );
    engine
        .apply_source_trading_day(sh(9, 30, 20, 0), d(10, 8), "test")
        .unwrap();
    // 10-01～10-04、10-07（工作日）剔除；10-08 本就是工作日，不补入
    assert_eq!(
        engine.session_config.calendar_overrides.removed,
        vec![d(10, 1), d(10, 2), d(10, 3), d(10, 4), d(10, 7)]
    );
    assert!(engine.session_config.calendar_overrides.added.is_empty());
    // 10-01 的生命周期与收盘定时器删除，按事件时刻（replay 锚点语义）重排 10-08
    assert_eq!(
        lifecycle_timers(&engine),
        vec![
            (sh(10, 8, 9, 15) - 1, "pre_open|2024-10-08".to_string()),
            (
                sh(10, 8, 9, 30) + 1,
                "before_trading|2024-10-08".to_string()
            ),
        ]
    );
    assert_eq!(
        day_close_keys(&engine),
        vec![
            "__akq_day_close__|2024-09-30".to_string(),
            "__akq_day_close__|2024-10-08".to_string(),
        ]
    );
    let resolver = engine.session_resolver.clone().expect("已重建");
    assert_eq!(resolver.next_session_day(d(9, 30)).unwrap(), d(10, 8));
    assert_eq!(
        resolver.session_trading_day(sh(10, 1, 10, 0)).unwrap(),
        d(10, 8)
    );
    // 修正后同一报告一致，不再变化
    engine
        .apply_source_trading_day(sh(9, 30, 21, 0), d(10, 8), "test")
        .unwrap();
    assert_eq!(engine.session_config.calendar_overrides.removed.len(), 5);
    assert_eq!(lifecycle_timers(&engine).len(), 2);
}

#[test]
fn builtin_calendar_expiry_warning_fires_inside_window_only() {
    let last = NaiveDate::from_ymd_opt(2026, 12, 31).unwrap();
    let day = |m, d| NaiveDate::from_ymd_opt(2026, m, d).unwrap();
    // 剩余不少于 30 天：不告警
    assert!(super::builtin_calendar_expiry_warning(day(6, 1), last).is_none());
    assert!(super::builtin_calendar_expiry_warning(day(12, 1), last).is_none());
    // 不足 30 天：告警并给出剩余天数
    let soon = super::builtin_calendar_expiry_warning(day(12, 2), last).unwrap();
    assert!(
        soon.contains("2026-12-31") && soon.contains("还剩 29 天"),
        "{soon}"
    );
    // 已过期
    let expired =
        super::builtin_calendar_expiry_warning(NaiveDate::from_ymd_opt(2027, 1, 4).unwrap(), last)
            .unwrap();
    assert!(expired.contains("已过期"), "{expired}");
}

#[cfg(feature = "python")]
#[test]
fn calendar_adjustments_merge_into_overrides_and_rebuild_resolver() {
    let mut engine = Engine::new();
    engine.ensure_session_resolver().unwrap();
    let resolver = engine.session_resolver.clone().unwrap();
    // 中国时区缺省即内置交易所日历：国庆休市
    assert!(resolver.uses_builtin_calendar());
    assert!(!resolver.is_session_day(d(10, 1)));
    assert!(!engine.calendar_from_data);
    engine.set_calendar_adjustments(vec![d(10, 1)], vec![d(10, 8)]);
    assert!(engine.calendar_from_data);
    assert!(engine.session_resolver.is_none());
    engine.ensure_session_resolver().unwrap();
    let resolver = engine.session_resolver.clone().unwrap();
    assert!(resolver.is_session_day(d(10, 1)));
    assert!(!resolver.is_session_day(d(10, 8)));
    assert_eq!(
        engine.session_config.calendar_overrides.added,
        vec![d(10, 1)]
    );
    assert_eq!(
        engine.session_config.calendar_overrides.removed,
        vec![d(10, 8)]
    );
    // 再次调用是合并：同一天后一次为准
    engine.set_calendar_adjustments(vec![d(10, 8)], vec![]);
    assert_eq!(
        engine.session_config.calendar_overrides.added,
        vec![d(10, 1), d(10, 8)]
    );
    assert!(engine.session_config.calendar_overrides.removed.is_empty());
}

#[test]
fn source_trading_day_adds_non_weekday_trading_day() {
    // 周五 before_trading 已串联排好周一 10-14；周五夜间行情源报告属周六（调休
    // 补班）：周六补入，不剔除任何日；已排的 10-14 生命周期作废，按新日历补排
    // 周六的盘前/开始交易（周一留给周六 before_trading 串联）。
    let mut engine = chained_engine(10, 11);
    assert!(
        lifecycle_timers(&engine)
            .iter()
            .any(|(_, p)| p == "pre_open|2024-10-14")
    );
    engine
        .apply_source_trading_day(sh(10, 11, 20, 0), d(10, 12), "test")
        .unwrap();
    assert_eq!(
        engine.session_config.calendar_overrides.added,
        vec![d(10, 12)]
    );
    assert!(engine.session_config.calendar_overrides.removed.is_empty());
    let resolver = engine.session_resolver.clone().expect("已重建");
    assert!(resolver.is_session_day(d(10, 12)));
    assert_eq!(
        lifecycle_timers(&engine),
        vec![
            (sh(10, 12, 9, 15) - 1, "pre_open|2024-10-12".to_string()),
            (
                sh(10, 12, 9, 30) + 1,
                "before_trading|2024-10-12".to_string()
            ),
        ]
    );
    assert!(day_close_keys(&engine).contains(&"__akq_day_close__|2024-10-12".to_string()));
}

#[test]
fn source_trading_day_reporting_ended_off_calendar_day_only_warns() {
    // 周六收盘后才报告属周六（已结束、不在缺省日历内）：不回溯补入，只告警
    let mut engine = chained_engine(10, 11);
    let before = lifecycle_timers(&engine);
    engine
        .apply_source_trading_day(sh(10, 12, 20, 0), d(10, 12), "test")
        .unwrap();
    assert!(engine.session_config.calendar_overrides.is_empty());
    assert_eq!(lifecycle_timers(&engine), before);
    assert!(
        engine
            .source_trading_day_warned
            .contains(&(d(10, 14), d(10, 12)))
    );
}

#[test]
fn source_trading_day_after_close_report_is_consistent_with_explicit_calendar() {
    // 显式日历下收盘后仍报告刚结束的 09-30：与日历不矛盾，不告警
    let mut engine = holiday_engine();
    engine.session_config.trading_calendar = Some(vec![d(9, 27), d(9, 30), d(10, 8)]);
    engine.invalidate_session_resolver();
    engine
        .apply_source_trading_day(sh(9, 30, 16, 0), d(9, 30), "test")
        .unwrap();
    assert!(engine.source_trading_day_warned.is_empty());
    // 真不一致仍告警
    engine
        .apply_source_trading_day(sh(9, 30, 16, 0), d(10, 9), "test")
        .unwrap();
    assert_eq!(engine.source_trading_day_warned.len(), 1);
}

#[test]
fn source_trading_day_with_explicit_calendar_only_records_warning() {
    let mut engine = holiday_engine();
    engine.session_config.trading_calendar =
        Some(vec![d(9, 27), d(9, 30), d(10, 1), d(10, 8), d(10, 9)]);
    engine.invalidate_session_resolver();
    let before = lifecycle_timers(&engine);
    engine
        .apply_source_trading_day(sh(9, 30, 20, 0), d(10, 8), "test")
        .unwrap();
    assert!(engine.session_config.calendar_overrides.is_empty());
    assert_eq!(lifecycle_timers(&engine), before);
    assert!(
        engine
            .source_trading_day_warned
            .contains(&(d(10, 1), d(10, 8)))
    );
}

#[test]
fn source_trading_day_after_day_opened_or_after_close_does_not_correct() {
    let mut engine = holiday_engine();
    // 09-30 盘中（已开日）报告属 10-08：只告警
    engine
        .apply_source_trading_day(sh(9, 30, 11, 0), d(10, 8), "test")
        .unwrap();
    assert!(engine.session_config.calendar_overrides.is_empty());
    assert!(
        engine
            .source_trading_day_warned
            .contains(&(d(9, 30), d(10, 8)))
    );
    // 收盘后行情源仍报告刚结束的 09-30：与日历不矛盾，不告警
    engine
        .apply_source_trading_day(sh(9, 30, 16, 0), d(9, 30), "test")
        .unwrap();
    assert!(engine.session_config.calendar_overrides.is_empty());
    assert_eq!(engine.source_trading_day_warned.len(), 1);
    // 相差超过一个月：疑为行情源异常，不修正
    engine
        .apply_source_trading_day(sh(9, 30, 20, 0), d(12, 2), "test")
        .unwrap();
    assert!(engine.session_config.calendar_overrides.is_empty());
}
