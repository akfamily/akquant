use super::history::*;
use super::*;
use crate::model::BarExtra;

#[test]
fn session_view_prefers_slice_then_resolver() {
    let mut slice = HashMap::new();
    slice.insert("A".to_string(), TradingSession::ClosingAuction);
    let view = SessionView {
        slice: Some(&slice),
        resolver: None,
        instruments: None,
    };
    assert_eq!(view.session_for("A", 0), TradingSession::ClosingAuction);
    // 无解析器、不在时间片表中：按连续竞价（兼容无时段信息的单测与旧路径）
    assert_eq!(view.session_for("B", 0), TradingSession::Continuous);
    assert_eq!(
        SessionView::continuous().session_for("X", 0),
        TradingSession::Continuous
    );
}

fn ctx_with(sessions: ContextSessions, current_time: i64) -> StrategyContext {
    StrategyContext::new(ContextInit {
        cash: Decimal::ZERO,
        previous_cash: Decimal::ZERO,
        positions: Arc::default(),
        available_positions: Arc::default(),
        position_entry_prices: Arc::default(),
        session: TradingSession::Continuous,
        current_time,
        active_orders: Arc::default(),
        closed_trades: AppendLog::default(),
        recent_trades: Vec::new(),
        recent_rejected_orders: Vec::new(),
        recent_expired_orders: Vec::new(),
        recent_finalized_orders: Vec::new(),
        recent_expiry_events: Vec::new(),
        history_buffer: None,
        window_aggregator: None,
        event_tx: None,
        risk_config: RiskConfig::default(),
        strategy_id: None,
        account_equity: 0.0,
        account_market_value: 0.0,
        account_notional_value: 0.0,
        account_used_margin: 0.0,
        account_unrealized_pnl: 0.0,
        account_maintenance_ratio: 0.0,
        account_short_market_value: 0.0,
        account_frozen_cash: FrozenCash::Known(0.0),
        previous_account_equity: 0.0,
        previous_account_market_value: 0.0,
        previous_account_notional_value: 0.0,
        previous_account_used_margin: 0.0,
        previous_account_unrealized_pnl: 0.0,
        previous_account_maintenance_ratio: 0.0,
        margin_accrued_interest: 0.0,
        margin_daily_interest: 0.0,
        instruments: Arc::default(),
        last_prices: Arc::default(),
        sessions,
        stats_state: Default::default(),
        stats_equity: Decimal::ZERO,
        order_ledger: None,
        slot_ownership: None,
    })
}

fn day(y: i32, m: u32, d: u32) -> chrono::NaiveDate {
    chrono::NaiveDate::from_ymd_opt(y, m, d).unwrap()
}

fn sh() -> crate::calendar::clock::LocalClock {
    crate::calendar::clock::LocalClock::new(Some("Asia/Shanghai"), 8 * 3600)
}

/// 上海本地时间 → UTC 纳秒。
fn at(d: chrono::NaiveDate, h: u32, mi: u32) -> i64 {
    sh().local_to_nanos(d.and_hms_opt(h, mi, 0).unwrap())
}

fn futures_resolver(
    calendar: Option<crate::calendar::trading_calendar::TradingCalendar>,
) -> Arc<crate::calendar::resolver::SessionResolver> {
    let sessions = vec![(
        "rb".to_string(),
        crate::calendar::schedule::template("CN_FUTURES_DAY").unwrap(),
    )];
    Arc::new(crate::calendar::resolver::SessionResolver::new(sh(), calendar, sessions).unwrap())
}

#[test]
fn session_of_prefers_slice_then_resolver_before_now() {
    let resolver = futures_resolver(None);
    let mut slice = HashMap::new();
    slice.insert("rb2405".to_string(), TradingSession::ClosingAuction);
    let slice = Arc::new(slice);
    let sessions = ContextSessions {
        trading_day: Some(day(2024, 1, 2)),
        session_resolver: Some(resolver.clone()),
        slice_sessions: Arc::downgrade(&slice),
        event_interval_start: None,
        event_at_instant: false,
    };
    let now = at(day(2024, 1, 2), 10, 20);
    let ctx = ctx_with(sessions.clone(), now);
    // 本时间片表优先
    assert_eq!(ctx.session_of("rb2405"), TradingSession::ClosingAuction);
    // 不在表中：解析器按当前时刻（10:15～10:30 休息）
    assert_eq!(ctx.session_of("rb2410"), TradingSession::Break);
    assert_eq!(ctx.trading_day, Some(day(2024, 1, 2)));
    // 按 current_time 前 1ns：恰在 10:15 时仍属上一段连续竞价
    let edge = ctx_with(sessions.clone(), at(day(2024, 1, 2), 10, 15));
    assert_eq!(edge.session_of("rb2410"), TradingSession::Continuous);
    // 当前事件是 bar：未命中时按其区间解析（10:00～10:20 含连续竞价段）
    let bar_ctx = ctx_with(
        ContextSessions {
            event_interval_start: Some(at(day(2024, 1, 2), 10, 0)),
            ..sessions.clone()
        },
        now,
    );
    assert_eq!(bar_ctx.session_of("rb2410"), TradingSession::Continuous);
    assert_eq!(bar_ctx.session_of("rb2405"), TradingSession::ClosingAuction);
    // 区间整段落在休息内时仍是 Break
    let in_break = ctx_with(
        ContextSessions {
            event_interval_start: Some(at(day(2024, 1, 2), 10, 16)),
            ..sessions
        },
        now,
    );
    assert_eq!(in_break.session_of("rb2410"), TradingSession::Break);
    // 表被引擎替换（弱引用失效）后按空表处理
    drop(slice);
    assert_eq!(ctx.session_of("rb2405"), TradingSession::Break);
    // 无解析器
    let bare = ctx_with(ContextSessions::default(), now);
    assert_eq!(bare.session_of("rb2410"), TradingSession::Continuous);
    assert_eq!(bare.trading_day, None);
}

#[test]
fn session_of_at_event_instant_for_lifecycle_events() {
    let resolver = futures_resolver(None);
    let slice = Arc::new(HashMap::new());
    let sessions = ContextSessions {
        session_resolver: Some(resolver),
        slice_sessions: Arc::downgrade(&slice),
        ..ContextSessions::default()
    };
    // 收盘后事件：收盘 15:00 + 1ns
    let after_close = at(day(2024, 1, 2), 15, 0) + 1;
    // 普通定时器口径（前 1ns）恰在收盘那一刻，仍属连续竞价
    let timer_ctx = ctx_with(sessions.clone(), after_close);
    assert_eq!(timer_ctx.session_of("rb2410"), TradingSession::Continuous);
    // 生命周期事件按事件时刻本身：闭市
    let lifecycle_ctx = ctx_with(
        ContextSessions {
            event_at_instant: true,
            ..sessions.clone()
        },
        after_close,
    );
    assert_eq!(lifecycle_ctx.session_of("rb2410"), TradingSession::Closed);
    // 开始交易事件（连续竞价开始 + 1ns）两种口径都是连续竞价
    let before_trading = at(day(2024, 1, 2), 9, 0) + 1;
    let lifecycle_open = ctx_with(
        ContextSessions {
            event_at_instant: true,
            ..sessions
        },
        before_trading,
    );
    assert_eq!(
        lifecycle_open.session_of("rb2410"),
        TradingSession::Continuous
    );
}

#[test]
fn trading_day_queries_use_session_calendar() {
    let cal = crate::calendar::trading_calendar::TradingCalendar::explicit([
        day(2024, 1, 2),
        day(2024, 1, 3),
        day(2024, 1, 5),
    ])
    .unwrap();
    let ctx = ctx_with(
        ContextSessions {
            session_resolver: Some(futures_resolver(Some(cal))),
            ..ContextSessions::default()
        },
        0,
    );
    assert!(ctx.is_trading_day(day(2024, 1, 3)));
    assert!(!ctx.is_trading_day(day(2024, 1, 4)));
    assert_eq!(ctx.next_trading_day(day(2024, 1, 3)), Some(day(2024, 1, 5)));
    assert_eq!(ctx.next_trading_day(day(2024, 1, 4)), Some(day(2024, 1, 5)));
    assert_eq!(ctx.next_trading_day(day(2024, 1, 5)), None);
    let bare = ctx_with(ContextSessions::default(), 0);
    assert!(!bare.is_trading_day(day(2024, 1, 3)));
    assert_eq!(bare.next_trading_day(day(2024, 1, 3)), None);
}

const REPLACE_BASE: i64 = 1_704_159_060_000_000_000; // 2024-01-02 09:31:00 +08:00
const REPLACE_MINUTE: i64 = 60_000_000_000;

fn replace_bar(symbol: &str, minute: i64, close: i64) -> Bar {
    Bar {
        timestamp: REPLACE_BASE + minute * REPLACE_MINUTE,
        open: Decimal::from(close),
        high: Decimal::from(close),
        low: Decimal::from(close),
        close: Decimal::from(close),
        volume: Decimal::from(1),
        symbol: symbol.to_string(),
        extra: BarExtra::default(),
        freq: None,
        interval_start: None,
    }
}

/// 带历史缓冲(容量 `capacity`)与 5 分钟窗口订阅的上下文, 已灌入 X、Y 各 7 根
/// (09:31～09:37, X 收盘 10～16, Y 收盘 50～56)与 X 的一个 tick。
fn replace_ctx(capacity: usize) -> StrategyContext {
    let mut ctx = ctx_with(ContextSessions::default(), 0);
    let mut buffer = HistoryBuffer::new(capacity);
    let mut aggregator = crate::data::WindowAggregator::with_clock(None, 8 * 3600);
    aggregator
        .configure(
            vec![crate::data::WindowSubscription::parse(None, "5min", None).unwrap()],
            Some(1),
        )
        .unwrap();
    let bars: Vec<Bar> = (0..7)
        .flat_map(|i| [replace_bar("X", i, 10 + i), replace_bar("Y", i, 50 + i)])
        .collect();
    crate::history::feed_bars(&mut buffer, &mut aggregator, bars, |_, _, _, _| {});
    buffer.update_tick(&crate::model::Tick {
        timestamp: REPLACE_BASE,
        price: Decimal::from(9),
        volume: Decimal::from(1),
        symbol: "X".to_string(),
        book: Default::default(),
    });
    ctx.history_buffer = Some(Arc::new(RwLock::new(buffer)));
    ctx.window_aggregator = Some(Arc::new(RwLock::new(aggregator)));
    ctx
}

fn closes(ctx: &StrategyContext, symbol: &str) -> Vec<f64> {
    let buffer = ctx.history_buffer.as_ref().unwrap().read().unwrap();
    buffer
        .get_history(symbol)
        .map(|h| h.closes.iter().copied().collect())
        .unwrap_or_default()
}

fn window_closes(ctx: &StrategyContext, symbol: &str) -> Vec<f64> {
    let buffer = ctx.history_buffer.as_ref().unwrap().read().unwrap();
    buffer
        .get_window_history(symbol, "5min")
        .map(|h| h.closes.iter().copied().collect())
        .unwrap_or_default()
}

#[test]
fn replace_bar_history_swaps_base_window_and_forming_of_given_symbols_only() {
    let ctx = replace_ctx(100);
    assert_eq!(window_closes(&ctx, "X"), vec![14.0]);
    assert_eq!(
        ctx.current_window("X", "5min").unwrap().close,
        Decimal::from(16)
    );

    // 新数据: 09:31～09:42 共 12 根, 收盘 100～111
    let bars: Vec<Bar> = (0..12).map(|i| replace_bar("X", i, 100 + i)).collect();
    let (events, previous) = ctx.replace_bar_history(bars, None).unwrap();
    // 旧序列的末尾: 基础 09:37、5 分钟窗口 09:35; 新数据都覆盖到了, 没有丢行
    assert_eq!(
        previous,
        vec![
            ("X".to_string(), None, REPLACE_BASE + 6 * REPLACE_MINUTE, 0),
            (
                "X".to_string(),
                Some("5min".to_string()),
                REPLACE_BASE + 4 * REPLACE_MINUTE,
                0
            ),
        ]
    );
    // 新历史末尾(09:42)之前的基础 bar 之后再到达时视为已有
    {
        let mut buffer = ctx.history_buffer.as_ref().unwrap().write().unwrap();
        assert!(buffer.covered_by_replacement("X", REPLACE_BASE + 11 * REPLACE_MINUTE));
        assert!(!buffer.covered_by_replacement("Y", REPLACE_BASE));
    }

    // 回放序列: 基础 bar 之后紧跟它闭合出的窗口 bar(09:35、09:40 各一根)
    let window_at: Vec<usize> = events
        .iter()
        .enumerate()
        .filter(|(_, b)| b.freq.is_some())
        .map(|(i, _)| i)
        .collect();
    assert_eq!(events.len(), 14);
    assert_eq!(window_at, vec![5, 11]);

    let expected: Vec<f64> = (0..12).map(|i| (100 + i) as f64).collect();
    assert_eq!(closes(&ctx, "X"), expected);
    // 窗口历史由新数据聚合得到, 在形成窗口(09:41、09:42)被重建
    assert_eq!(window_closes(&ctx, "X"), vec![104.0, 109.0]);
    let forming = ctx.current_window("X", "5min").unwrap();
    assert_eq!(forming.open, Decimal::from(110));
    assert_eq!(forming.close, Decimal::from(111));
    assert_eq!(forming.volume, Decimal::from(2));

    // 其他标的不变: 基础历史、窗口历史、在形成窗口
    let y: Vec<f64> = (0..7).map(|i| (50 + i) as f64).collect();
    assert_eq!(closes(&ctx, "Y"), y);
    assert_eq!(window_closes(&ctx, "Y"), vec![54.0]);
    assert_eq!(
        ctx.current_window("Y", "5min").unwrap().close,
        Decimal::from(56)
    );
    // tick 历史不变
    let buffer = ctx.history_buffer.as_ref().unwrap().read().unwrap();
    let ticks = buffer.get_tick_history("X").unwrap();
    assert_eq!(ticks.closes.iter().copied().collect::<Vec<_>>(), vec![9.0]);
}

#[test]
fn replace_bar_history_drops_stale_forming_window_when_new_data_ends_on_boundary() {
    let ctx = replace_ctx(100);
    assert!(ctx.current_window("X", "5min").is_some());
    // 新数据止于 09:35, 恰好闭合一根窗口: 旧的在形成窗口(09:36、09:37)不得残留
    let bars: Vec<Bar> = (0..5).map(|i| replace_bar("X", i, 100 + i)).collect();
    let (_, previous) = ctx.replace_bar_history(bars, None).unwrap();
    assert!(ctx.current_window("X", "5min").is_none());
    assert_eq!(window_closes(&ctx, "X"), vec![104.0]);
    // 旧基础序列止于 09:37, 新数据止于 09:35: 丢了 2 根; 窗口序列没有丢
    assert_eq!(
        previous,
        vec![
            ("X".to_string(), None, REPLACE_BASE + 6 * REPLACE_MINUTE, 2),
            (
                "X".to_string(),
                Some("5min".to_string()),
                REPLACE_BASE + 4 * REPLACE_MINUTE,
                0
            ),
        ]
    );
}

#[test]
fn replace_bar_history_grows_capacity_but_never_shrinks_it() {
    let ctx = replace_ctx(8);
    let capacity = |ctx: &StrategyContext| {
        ctx.history_buffer
            .as_ref()
            .unwrap()
            .read()
            .unwrap()
            .default_capacity
    };
    // 新数据 12 根 > 容量 8: 加长到 12, 一根不丢; 其他标的不被清空
    let bars: Vec<Bar> = (0..12).map(|i| replace_bar("X", i, 100 + i)).collect();
    ctx.replace_bar_history(bars, None).unwrap();
    assert_eq!(capacity(&ctx), 12);
    assert_eq!(closes(&ctx, "X").len(), 12);
    assert_eq!(closes(&ctx, "Y").len(), 7);
    // 再换成更短的数据: 容量不缩
    let bars: Vec<Bar> = (0..3).map(|i| replace_bar("X", i, 200 + i)).collect();
    ctx.replace_bar_history(bars, None).unwrap();
    assert_eq!(capacity(&ctx), 12);
    assert_eq!(closes(&ctx, "X"), vec![200.0, 201.0, 202.0]);
}

#[test]
fn bar_history_timestamps_lists_the_base_series_in_order() {
    let ctx = replace_ctx(100);
    let expected: Vec<i64> = (0..7).map(|i| REPLACE_BASE + i * REPLACE_MINUTE).collect();
    assert_eq!(ctx.bar_history_timestamps("X"), Some(expected));
    // 只有 tick、没有 K 线历史的标的与未知标的: None
    assert_eq!(ctx.bar_history_timestamps("Z"), None);
    let bare = ctx_with(ContextSessions::default(), 0);
    assert_eq!(bare.bar_history_timestamps("X"), None);
}

#[test]
fn history_slices_align_base_window_tick_and_cutoff_timestamps() {
    let ctx = replace_ctx(3);
    let buffer = ctx.history_buffer.as_ref().unwrap().read().unwrap();
    let stamps = |slice: &HistorySlice<'_>| -> Vec<i64> {
        slice
            .view
            .timestamps()
            .skip(slice.start)
            .take(slice.end - slice.start)
            .collect()
    };
    let closes = |slice: &HistorySlice<'_>| -> Vec<f64> {
        slice
            .view
            .field("close")
            .unwrap()
            .skip(slice.start)
            .take(slice.end - slice.start)
            .collect()
    };

    // 基础 bar: 容量 3 已把最早的 4 根挤掉, 返回最后 3 根; 数值与时间戳同切片。
    let base = resolve_history_slice(&buffer, "X", 3, None, Some("bar"))
        .unwrap()
        .unwrap();
    let base_stamps: Vec<i64> = (4..7).map(|i| REPLACE_BASE + i * REPLACE_MINUTE).collect();
    assert_eq!(stamps(&base), base_stamps);
    assert_eq!(closes(&base), vec![14.0, 15.0, 16.0]);

    // tick 与窗口序列走各自容器, 返回各自的时间戳与数值。
    let tick = resolve_history_slice(&buffer, "X", 3, None, Some("tick"))
        .unwrap()
        .unwrap();
    assert_eq!(stamps(&tick), vec![REPLACE_BASE]);
    assert_eq!(closes(&tick), vec![9.0]);
    let window = resolve_history_slice(&buffer, "X", 3, None, Some("5min"))
        .unwrap()
        .unwrap();
    assert_eq!(stamps(&window), vec![REPLACE_BASE + 4 * REPLACE_MINUTE]);
    assert_eq!(closes(&window), vec![14.0]);

    // cutoff 落在最新一根之前时改用上一视图: 刚被挤掉的 09:34 行仍在,
    // 09:37 不可见, 返回 [09:34, 09:35, 09:36], 数值 [13, 14, 15]。
    let cutoff = REPLACE_BASE + 6 * REPLACE_MINUTE;
    let previous = resolve_history_slice(&buffer, "X", 3, Some(cutoff), Some("bar"))
        .unwrap()
        .unwrap();
    assert_eq!(
        stamps(&previous),
        (3..6)
            .map(|i| REPLACE_BASE + i * REPLACE_MINUTE)
            .collect::<Vec<_>>()
    );
    assert_eq!(closes(&previous), vec![13.0, 14.0, 15.0]);

    // 可见行不足 count 时只返回已有行(左侧补齐在 Python 层), 不混入不可见行。
    let mid_cutoff = REPLACE_BASE + 5 * REPLACE_MINUTE;
    let short = resolve_history_slice(&buffer, "X", 3, Some(mid_cutoff), Some("bar"))
        .unwrap()
        .unwrap();
    assert_eq!(
        stamps(&short),
        (3..5)
            .map(|i| REPLACE_BASE + i * REPLACE_MINUTE)
            .collect::<Vec<_>>()
    );
    assert_eq!(closes(&short), vec![13.0, 14.0]);

    // 无记录、无可见行: None(与 history/history_fields 的 FFI 返回值一致)。
    assert!(
        resolve_history_slice(&buffer, "Z", 3, None, Some("bar"))
            .unwrap()
            .is_none()
    );
    assert!(
        resolve_history_slice(&buffer, "X", 3, Some(REPLACE_BASE), Some("bar"))
            .unwrap()
            .is_none()
    );
    assert!(
        resolve_history_slice(&buffer, "X", 3, None, Some("1h"))
            .unwrap()
            .is_none()
    );
    // 区分三类空结果: symbol 完全无记录是 MissingSymbol(FFI 返回 None);
    // 标的已有记录但请求窗口尚未建立是 MissingSeries(返回空数组, 正常预热);
    // 序列存在但被 cutoff 隐藏全部行是 Empty(返回空数组, 不误报缺失)。
    assert!(matches!(
        resolve_history(&buffer, "Z", 3, None, Some("bar")).unwrap(),
        HistoryResolution::MissingSymbol
    ));
    assert!(matches!(
        resolve_history(&buffer, "Z", 3, None, Some("1w")).unwrap(),
        HistoryResolution::MissingSymbol
    ));
    assert!(matches!(
        resolve_history(&buffer, "X", 3, Some(REPLACE_BASE), Some("bar")).unwrap(),
        HistoryResolution::Empty
    ));
    assert!(matches!(
        resolve_history(&buffer, "X", 3, None, Some("1h")).unwrap(),
        HistoryResolution::MissingSeries
    ));
}

#[test]
fn replace_bar_history_requires_engine_bound_context() {
    let ctx = ctx_with(ContextSessions::default(), 0);
    assert!(
        ctx.replace_bar_history(vec![replace_bar("X", 0, 1)], None)
            .is_err()
    );
}

#[test]
fn projected_position_excluding_ignores_only_the_listed_orders() {
    use rust_decimal_macros::dec;
    let sell =
        |id: &str, qty: Decimal| Order::test_new(id, "X", OrderSide::Sell, OrderType::Market, qty);
    let ctx_holding = |orders: Vec<Order>| {
        let mut ctx = ctx_with(ContextSessions::default(), 0);
        ctx.positions = Arc::new(HashMap::from([("X".to_string(), dec!(100))]));
        ctx.active_orders_arc = Arc::new(orders);
        ctx
    };
    let x = || "X".to_string();

    let both = ctx_holding(vec![sell("a", dec!(30)), sell("b", dec!(50))]);
    let only_b = ctx_holding(vec![sell("b", dec!(50))]);
    assert_eq!(both.get_projected_position(x()), 20.0);
    assert_eq!(only_b.get_projected_position(x()), 50.0);

    // 不排除: 与 get_projected_position 相同
    assert_eq!(
        both.get_projected_position_excluding(x(), Vec::new()),
        both.get_projected_position(x())
    );
    // 排除 a: 等于 a 不存在时的投影持仓
    assert_eq!(
        both.get_projected_position_excluding(x(), vec!["a".to_string()]),
        only_b.get_projected_position(x())
    );
    // 不认识的订单号不影响结果
    assert_eq!(
        both.get_projected_position_excluding(x(), vec!["zzz".to_string()]),
        both.get_projected_position(x())
    );
}

#[test]
fn pre_rejected_order_is_not_projected_as_pending() {
    use rust_decimal_macros::dec;
    let mut ctx = ctx_with(ContextSessions::default(), 0);
    ctx.positions = Arc::new(HashMap::from([("X".to_string(), dec!(0))]));
    let rejected = Order::test_new("r", "X", OrderSide::Buy, OrderType::Market, dec!(10));
    ctx.submit_pre_rejected_order(rejected, "too big".to_string());
    // 拒单在提交时命运已定: 不计入投影持仓
    assert_eq!(ctx.get_projected_position("X".to_string()), 0.0);
    // 同一回调里正常提交的委托照常计入
    let normal = Order::test_new("n", "X", OrderSide::Buy, OrderType::Market, dec!(10));
    ctx.orders.push(normal);
    assert_eq!(ctx.get_projected_position("X".to_string()), 10.0);
}
