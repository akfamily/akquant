use super::result::BacktestResult;
use super::tracker::TradeTracker;
use super::types::{ClosedTrade, TradePnL};
use crate::model::{OrderSide, PositionEffect, Trade};
use chrono::{TimeZone, Utc};
use chrono_tz::Tz;
use rust_decimal::Decimal;
use std::collections::HashMap;

fn create_trade(
    symbol: &str,
    side: OrderSide,
    quantity: Decimal,
    price: Decimal,
    commission: Decimal,
) -> Trade {
    Trade {
        id: "trade_id".to_string(),
        order_id: "order_id".to_string(),
        symbol: symbol.to_string(),
        side,
        quantity,
        price,
        commission,
        timestamp: 0,
        bar_index: 0,
        position_effect: PositionEffect::Auto,
        owner_strategy_id: None,
        raw_price: None,
    }
}

fn analyze_trades(
    trades: Vec<Trade>,
    current_prices: Option<HashMap<String, Decimal>>,
) -> (TradePnL, Vec<ClosedTrade>) {
    analyze_trades_with_multiplier(trades, current_prices, Decimal::ONE)
}

fn analyze_trades_with_multiplier(
    trades: Vec<Trade>,
    current_prices: Option<HashMap<String, Decimal>>,
    multiplier: Decimal,
) -> (TradePnL, Vec<ClosedTrade>) {
    let mut tracker = TradeTracker::new();
    for trade in trades {
        tracker.process_trade(&trade, multiplier, None, None, Decimal::ZERO);
    }
    (
        tracker.calculate_pnl(current_prices),
        tracker.closed_trades.to_vec(),
    )
}

#[test]
fn test_trade_analyzer_long_profit() {
    // Buy 100 @ 10, Sell 100 @ 12
    let t1 = create_trade(
        "AAPL",
        OrderSide::Buy,
        Decimal::from(100),
        Decimal::from(10),
        Decimal::ZERO,
    );
    let t2 = create_trade(
        "AAPL",
        OrderSide::Sell,
        Decimal::from(100),
        Decimal::from(12),
        Decimal::ZERO,
    );

    let (pnl, _) = analyze_trades(vec![t1, t2], None);

    assert_eq!(pnl.total_closed_trades, 1);
    assert_eq!(pnl.won_count, 1);
    assert_eq!(pnl.gross_pnl, 200.0); // (12-10)*100
    assert_eq!(pnl.win_rate, 100.0);
}

#[test]
fn test_trade_analyzer_short_loss() {
    // Sell 100 @ 10, Buy 100 @ 12
    let t1 = create_trade(
        "AAPL",
        OrderSide::Sell,
        Decimal::from(100),
        Decimal::from(10),
        Decimal::ZERO,
    );
    let t2 = create_trade(
        "AAPL",
        OrderSide::Buy,
        Decimal::from(100),
        Decimal::from(12),
        Decimal::ZERO,
    );

    let (pnl, _) = analyze_trades(vec![t1, t2], None);

    assert_eq!(pnl.total_closed_trades, 1);
    assert_eq!(pnl.lost_count, 1);
    assert_eq!(pnl.gross_pnl, -200.0); // (10-12)*100
    assert_eq!(pnl.loss_rate, 100.0);
}

#[test]
fn test_trade_analyzer_respects_contract_multiplier_for_closed_trade() {
    let t1 = create_trade(
        "RB2310",
        OrderSide::Buy,
        Decimal::ONE,
        Decimal::from(4000),
        Decimal::ZERO,
    );
    let t2 = create_trade(
        "RB2310",
        OrderSide::Sell,
        Decimal::ONE,
        Decimal::from(4010),
        Decimal::ZERO,
    );

    let (pnl, closed_trades) =
        analyze_trades_with_multiplier(vec![t1, t2], None, Decimal::from(10));

    assert_eq!(pnl.gross_pnl, 100.0);
    assert_eq!(pnl.net_pnl, 100.0);
    assert_eq!(closed_trades.len(), 1);
    assert_eq!(closed_trades[0].pnl, 100.0);
    assert_eq!(closed_trades[0].net_pnl, 100.0);
    assert!((closed_trades[0].return_pct - 0.25).abs() < 1e-9);
}

#[test]
fn test_trade_analyzer_fifo() {
    // Buy 100 @ 10
    // Buy 100 @ 12
    // Sell 150 @ 11
    let t1 = create_trade(
        "AAPL",
        OrderSide::Buy,
        Decimal::from(100),
        Decimal::from(10),
        Decimal::ZERO,
    );
    let t2 = create_trade(
        "AAPL",
        OrderSide::Buy,
        Decimal::from(100),
        Decimal::from(12),
        Decimal::ZERO,
    );
    let t3 = create_trade(
        "AAPL",
        OrderSide::Sell,
        Decimal::from(150),
        Decimal::from(11),
        Decimal::ZERO,
    );

    let (pnl, _) = analyze_trades(vec![t1, t2, t3], None);

    assert_eq!(pnl.gross_pnl, 50.0);
    assert_eq!(pnl.total_closed_trades, 2);
}

#[test]
fn test_unrealized_pnl() {
    // Buy 100 @ 10
    let t1 = create_trade(
        "AAPL",
        OrderSide::Buy,
        Decimal::from(100),
        Decimal::from(10),
        Decimal::ZERO,
    );

    let mut prices = HashMap::new();
    prices.insert("AAPL".to_string(), Decimal::from(15));

    let (pnl, _) = analyze_trades(vec![t1], Some(prices));

    assert_eq!(pnl.total_closed_trades, 0);
    assert_eq!(pnl.unrealized_pnl, 500.0); // (15-10)*100
}

#[test]
fn test_unrealized_pnl_respects_contract_multiplier() {
    let t1 = create_trade(
        "RB2310",
        OrderSide::Buy,
        Decimal::ONE,
        Decimal::from(4000),
        Decimal::ZERO,
    );

    let mut prices = HashMap::new();
    prices.insert("RB2310".to_string(), Decimal::from(4010));

    let (pnl, _) = analyze_trades_with_multiplier(vec![t1], Some(prices), Decimal::from(10));

    assert_eq!(pnl.total_closed_trades, 0);
    assert_eq!(pnl.unrealized_pnl, 100.0);
}

#[test]
fn test_max_drawdown_logic() {
    let empty_pnl = TradeTracker::new().calculate_pnl(None);

    // Case 1: Standard Drawdown
    // 100 -> 120 -> 90 -> 110
    let equity_curve = vec![
        (1, Decimal::from(100)),
        (2, Decimal::from(120)), // Peak
        (3, Decimal::from(90)),  // Drawdown: (120-90)/120 = 0.25
        (4, Decimal::from(110)),
    ];

    let result = BacktestResult::calculate(crate::analysis::CalculatorInput {
        equity_curve_decimal: equity_curve,
        cash_curve_decimal: vec![],
        margin_curve_decimal: vec![],
        snapshots: vec![],
        timezone_name: Some("UTC".to_string()),
        timezone_offset: 0,
        trade_pnl: empty_pnl.clone(),
        trades: vec![],
        initial_cash: Decimal::from(100),
        orders: vec![],
        executions: vec![],
        liquidation_audits: vec![],
        trading_day_ends: vec![],
        days_per_year: 252.0,
        risk_free_rate: 0.0,
    });
    assert_eq!(result.metrics.max_drawdown, 0.25);

    // Case 2: No Drawdown (Monotonic Increase)
    // 100 -> 110 -> 120
    let equity_curve_2 = vec![
        (1, Decimal::from(100)),
        (2, Decimal::from(110)),
        (3, Decimal::from(120)),
    ];
    let result_2 = BacktestResult::calculate(crate::analysis::CalculatorInput {
        equity_curve_decimal: equity_curve_2,
        cash_curve_decimal: vec![],
        margin_curve_decimal: vec![],
        snapshots: vec![],
        timezone_name: Some("UTC".to_string()),
        timezone_offset: 0,
        trade_pnl: empty_pnl.clone(),
        trades: vec![],
        initial_cash: Decimal::from(100),
        orders: vec![],
        executions: vec![],
        liquidation_audits: vec![],
        trading_day_ends: vec![],
        days_per_year: 252.0,
        risk_free_rate: 0.0,
    });
    assert_eq!(result_2.metrics.max_drawdown, 0.0);

    // Case 3: Immediate Drawdown
    // 100 -> 80 -> 90
    let equity_curve_3 = vec![
        (1, Decimal::from(100)), // Peak
        (2, Decimal::from(80)),  // Drawdown: (100-80)/100 = 0.2
        (3, Decimal::from(90)),
    ];
    let result_3 = BacktestResult::calculate(crate::analysis::CalculatorInput {
        equity_curve_decimal: equity_curve_3,
        cash_curve_decimal: vec![],
        margin_curve_decimal: vec![],
        snapshots: vec![],
        timezone_name: Some("UTC".to_string()),
        timezone_offset: 0,
        trade_pnl: empty_pnl.clone(),
        trades: vec![],
        initial_cash: Decimal::from(100),
        orders: vec![],
        executions: vec![],
        liquidation_audits: vec![],
        trading_day_ends: vec![],
        days_per_year: 252.0,
        risk_free_rate: 0.0,
    });
    assert_eq!(result_3.metrics.max_drawdown, 0.2);

    // Case 4: Multiple Peaks
    // 100 -> 90 (0.1) -> 100 -> 110 -> 55 (0.5) -> 110
    let equity_curve_4 = vec![
        (1, Decimal::from(100)),
        (2, Decimal::from(90)), // DD 0.1
        (3, Decimal::from(100)),
        (4, Decimal::from(110)), // New Peak
        (5, Decimal::from(55)),  // DD (110-55)/110 = 0.5
        (6, Decimal::from(110)),
    ];
    let result_4 = BacktestResult::calculate(crate::analysis::CalculatorInput {
        equity_curve_decimal: equity_curve_4,
        cash_curve_decimal: vec![],
        margin_curve_decimal: vec![],
        snapshots: vec![],
        timezone_name: Some("UTC".to_string()),
        timezone_offset: 0,
        trade_pnl: empty_pnl.clone(),
        trades: vec![],
        initial_cash: Decimal::from(100),
        orders: vec![],
        executions: vec![],
        liquidation_audits: vec![],
        trading_day_ends: vec![],
        days_per_year: 252.0,
        risk_free_rate: 0.0,
    });
    assert_eq!(result_4.metrics.max_drawdown, 0.5);
}

#[test]
fn test_ulcer_index_logic() {
    let empty_pnl = TradeTracker::new().calculate_pnl(None);

    // Equity Curve: [100, 100, 90, 90, 100]
    // DDs: [0, 0, 0.1, 0.1, 0]
    // Squares: [0, 0, 0.01, 0.01, 0]
    // Sum = 0.02
    // Mean = 0.02 / 5 = 0.004
    // UI = sqrt(0.004) = 0.0632455532

    let equity_curve = vec![
        (1, Decimal::from(100)),
        (2, Decimal::from(100)),
        (3, Decimal::from(90)),
        (4, Decimal::from(90)),
        (5, Decimal::from(100)),
    ];

    let result = BacktestResult::calculate(crate::analysis::CalculatorInput {
        equity_curve_decimal: equity_curve,
        cash_curve_decimal: vec![],
        margin_curve_decimal: vec![],
        snapshots: vec![],
        timezone_name: Some("UTC".to_string()),
        timezone_offset: 0,
        trade_pnl: empty_pnl.clone(),
        trades: vec![],
        initial_cash: Decimal::from(100),
        orders: vec![],
        executions: vec![],
        liquidation_audits: vec![],
        trading_day_ends: vec![],
        days_per_year: 252.0,
        risk_free_rate: 0.0,
    });
    let expected_ui = 0.004f64.sqrt();
    assert!((result.metrics.ulcer_index - expected_ui).abs() < 1e-9);
}

#[test]
fn test_calmar_uses_raw_drawdown_ratio_not_pct() {
    let empty_pnl = TradeTracker::new().calculate_pnl(None);
    let equity_curve = vec![
        (0, Decimal::from(100)),
        (15_768_000_000_000_000, Decimal::from(110)),
        (31_536_000_000_000_000, Decimal::from(105)),
    ];

    let result = BacktestResult::calculate(crate::analysis::CalculatorInput {
        equity_curve_decimal: equity_curve,
        cash_curve_decimal: vec![],
        margin_curve_decimal: vec![],
        snapshots: vec![],
        timezone_name: Some("UTC".to_string()),
        timezone_offset: 0,
        trade_pnl: empty_pnl,
        trades: vec![],
        initial_cash: Decimal::from(100),
        orders: vec![],
        executions: vec![],
        liquidation_audits: vec![],
        trading_day_ends: vec![],
        days_per_year: 252.0,
        risk_free_rate: 0.0,
    });

    let expected_raw_calmar = result.metrics.annualized_return / result.metrics.max_drawdown;
    let wrong_pct_calmar = result.metrics.annualized_return / result.metrics.max_drawdown_pct;

    assert!((result.metrics.calmar_ratio - expected_raw_calmar).abs() < 1e-12);
    assert!((result.metrics.calmar_ratio - wrong_pct_calmar).abs() > 1e-3);
}

#[test]
fn test_daily_metrics_resample_by_local_timezone_day() {
    let empty_pnl = TradeTracker::new().calculate_pnl(None);
    let tz: Tz = "Asia/Shanghai".parse().unwrap();
    let local_ns = |year, month, day, hour, minute| {
        tz.with_ymd_and_hms(year, month, day, hour, minute, 0)
            .single()
            .unwrap()
            .with_timezone(&Utc)
            .timestamp()
            * 1_000_000_000
    };

    let equity_curve = vec![
        (local_ns(2024, 1, 1, 23, 0), Decimal::from(100)),
        (local_ns(2024, 1, 2, 2, 0), Decimal::from(110)),
        (local_ns(2024, 1, 2, 23, 0), Decimal::from(121)),
        (
            local_ns(2024, 1, 3, 2, 0),
            Decimal::from_str_exact("133.1").unwrap(),
        ),
    ];

    let result = BacktestResult::calculate(crate::analysis::CalculatorInput {
        equity_curve_decimal: equity_curve,
        cash_curve_decimal: vec![],
        margin_curve_decimal: vec![],
        snapshots: vec![],
        timezone_name: Some("Asia/Shanghai".to_string()),
        timezone_offset: 8 * 3600,
        trade_pnl: empty_pnl,
        trades: vec![],
        initial_cash: Decimal::from(100),
        orders: vec![],
        executions: vec![],
        liquidation_audits: vec![],
        trading_day_ends: vec![],
        days_per_year: 252.0,
        risk_free_rate: 0.0,
    });

    let expected_returns = [0.21_f64, 0.10_f64];
    let mean = expected_returns.iter().sum::<f64>() / expected_returns.len() as f64;
    let variance = expected_returns
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (expected_returns.len() - 1) as f64;
    let expected_volatility = variance.sqrt() * (252.0f64).sqrt();

    assert!((result.metrics.volatility - expected_volatility).abs() < 1e-12);
}

/// 构造一段每日权益曲线（日收益 [0.21, 0.10]），用指定的 days_per_year / risk_free_rate 计算结果。
fn build_sharpe_fixture(days_per_year: f64, risk_free_rate: f64) -> BacktestResult {
    let empty_pnl = TradeTracker::new().calculate_pnl(None);
    let day_ns = 86_400_000_000_000_i64;
    let equity_curve = vec![
        (0, Decimal::from(100)),
        (day_ns, Decimal::from(121)),
        (2 * day_ns, Decimal::from_str_exact("133.1").unwrap()),
    ];

    BacktestResult::calculate(crate::analysis::CalculatorInput {
        equity_curve_decimal: equity_curve,
        cash_curve_decimal: vec![],
        margin_curve_decimal: vec![],
        snapshots: vec![],
        timezone_name: Some("UTC".to_string()),
        timezone_offset: 0,
        trade_pnl: empty_pnl,
        trades: vec![],
        initial_cash: Decimal::from(100),
        orders: vec![],
        executions: vec![],
        liquidation_audits: vec![],
        trading_day_ends: vec![],
        days_per_year,
        risk_free_rate,
    })
}

#[test]
fn test_sharpe_uses_arithmetic_mean_not_cagr() {
    let dpy = 252.0_f64;
    let result = build_sharpe_fixture(dpy, 0.0);

    // 期望：分子为日收益算术均值年化 (mean * dpy)，与分母 std * sqrt(dpy) 口径匹配。
    let returns = [0.21_f64, 0.10_f64];
    let mean = returns.iter().sum::<f64>() / returns.len() as f64;
    let variance =
        returns.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (returns.len() - 1) as f64;
    let std = variance.sqrt();
    let expected_sharpe = (mean * dpy) / (std * dpy.sqrt());

    assert!((result.metrics.sharpe_ratio - expected_sharpe).abs() < 1e-9);

    // 反向断言：旧的 CAGR 口径 (annualized_return / volatility) 在这种短回测下会爆炸，
    // 新口径必须显著不同于它，以防回归到 PR #305 修复前的行为。
    let old_cagr_sharpe = result.metrics.annualized_return / result.metrics.volatility;
    assert!((result.metrics.sharpe_ratio - old_cagr_sharpe).abs() > 1.0);
}

#[test]
fn test_days_per_year_scales_annualization() {
    let sharpe_252 = build_sharpe_fixture(252.0, 0.0).metrics.sharpe_ratio;
    let sharpe_365 = build_sharpe_fixture(365.0, 0.0).metrics.sharpe_ratio;

    // sharpe = mean * sqrt(dpy) / std，故比值应为 sqrt(365/252)。
    let expected_ratio = (365.0_f64 / 252.0_f64).sqrt();
    assert!((sharpe_365 / sharpe_252 - expected_ratio).abs() < 1e-9);
}

#[test]
fn test_risk_free_rate_lowers_sharpe() {
    let dpy = 252.0_f64;
    let rf = 0.5_f64; // 年化无风险利率
    let base = build_sharpe_fixture(dpy, 0.0);
    let with_rf = build_sharpe_fixture(dpy, rf);

    // rf=0 与默认行为一致，保证基线不动。
    let returns = [0.21_f64, 0.10_f64];
    let mean = returns.iter().sum::<f64>() / returns.len() as f64;
    let variance =
        returns.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (returns.len() - 1) as f64;
    let annualized_vol = variance.sqrt() * dpy.sqrt();

    // Sharpe 下降量应恰为 rf / annualized_volatility。
    let expected_drop = rf / annualized_vol;
    assert!(
        (base.metrics.sharpe_ratio - with_rf.metrics.sharpe_ratio - expected_drop).abs() < 1e-9
    );
}

fn shanghai_ns(y: i32, m: u32, d: u32, hh: u32, mm: u32) -> i64 {
    let tz: Tz = "Asia/Shanghai".parse().unwrap();
    tz.with_ymd_and_hms(y, m, d, hh, mm, 0)
        .single()
        .unwrap()
        .timestamp_nanos_opt()
        .unwrap()
}

fn night_session_result(ends: Vec<(chrono::NaiveDate, i64)>) -> BacktestResult {
    let empty_pnl = TradeTracker::new().calculate_pnl(None);
    // 夜盘：周一 21:30 的点属周二交易日、周二 21:30 的点属周三交易日。
    // 按交易日日末权益 [100, 110, 121] → 日收益恒为 10%，波动率为 0；
    // 按自然日日末权益 [200, 300, 121] → 波动率不为 0。
    let equity_curve = vec![
        (shanghai_ns(2024, 1, 8, 14, 0), Decimal::from(100)),
        (shanghai_ns(2024, 1, 8, 21, 30), Decimal::from(200)),
        (shanghai_ns(2024, 1, 9, 10, 0), Decimal::from(110)),
        (shanghai_ns(2024, 1, 9, 21, 30), Decimal::from(300)),
        (shanghai_ns(2024, 1, 10, 10, 0), Decimal::from(121)),
    ];
    BacktestResult::calculate(crate::analysis::CalculatorInput {
        equity_curve_decimal: equity_curve,
        cash_curve_decimal: vec![],
        margin_curve_decimal: vec![],
        snapshots: vec![],
        timezone_name: Some("Asia/Shanghai".to_string()),
        timezone_offset: 0,
        trade_pnl: empty_pnl,
        trades: vec![],
        initial_cash: Decimal::from(100),
        orders: vec![],
        executions: vec![],
        liquidation_audits: vec![],
        trading_day_ends: ends,
        days_per_year: 252.0,
        risk_free_rate: 0.0,
    })
}

#[test]
fn test_daily_returns_group_night_points_into_next_trading_day() {
    let d = |day: u32| chrono::NaiveDate::from_ymd_opt(2024, 1, day).unwrap();
    let ends = vec![
        (d(8), shanghai_ns(2024, 1, 8, 15, 0)),
        (d(9), shanghai_ns(2024, 1, 9, 15, 0)),
        (d(10), shanghai_ns(2024, 1, 10, 15, 0)),
    ];
    let key = |ts: i64| BacktestResult::trading_day_key(ts, &ends, Some("Asia/Shanghai"), 0);
    assert_eq!(key(shanghai_ns(2024, 1, 8, 21, 30)), d(9));
    // 收盘时刻本身属当日（区间右闭）
    assert_eq!(key(shanghai_ns(2024, 1, 9, 15, 0)), d(9));
    // 晚于全部已开交易日：退回本地自然日
    assert_eq!(key(shanghai_ns(2024, 1, 10, 21, 30)), d(10));
    assert_eq!(key(shanghai_ns(2024, 1, 11, 9, 0)), d(11));

    let result = night_session_result(ends.clone());
    assert_eq!(result.trading_day_ends, ends);
    assert!(result.metrics.volatility.abs() < 1e-12);
}

#[test]
fn test_daily_returns_without_trading_day_ends_fall_back_to_local_date() {
    let result = night_session_result(vec![]);
    assert!(result.metrics.volatility > 0.1);
}

#[test]
fn test_summary_matches_calculate_pnl() {
    use rust_decimal::prelude::ToPrimitive;
    let d = Decimal::from;
    let trades = vec![
        // 多头：赚 200
        create_trade("A", OrderSide::Buy, d(100), d(10), d(1)),
        create_trade("A", OrderSide::Sell, d(100), d(12), d(1)),
        // 多头：亏 300
        create_trade("A", OrderSide::Buy, d(100), d(12), d(1)),
        create_trade("A", OrderSide::Sell, d(100), d(9), d(1)),
        // 空头：赚 50
        create_trade("B", OrderSide::Sell, d(10), d(20), d(0)),
        create_trade("B", OrderSide::Buy, d(10), d(15), d(0)),
        // 空头：亏 80
        create_trade("B", OrderSide::Sell, d(10), d(20), d(0)),
        create_trade("B", OrderSide::Buy, d(10), d(28), d(0)),
    ];
    let mut tracker = TradeTracker::new();
    for t in &trades {
        tracker.process_trade(t, Decimal::ONE, None, None, Decimal::ZERO);
    }
    let pnl = tracker.calculate_pnl(None);
    let s = tracker.summary();
    let f = |x: Decimal| x.to_f64().unwrap();
    assert_eq!(s.won_count, 2);
    assert_eq!(s.lost_count, 2);
    assert_eq!(f(s.largest_win), pnl.largest_win);
    assert_eq!(f(s.largest_win), 200.0);
    assert_eq!(f(s.largest_loss), pnl.largest_loss);
    assert_eq!(f(s.largest_loss), -300.0);
    let n = (s.won_count + s.lost_count) as f64;
    assert_eq!(f(s.sum_closed_pnl) / n, pnl.avg_pnl);
    assert_eq!(f(s.total_commission), pnl.total_commission);
    assert_eq!(s.max_wins, pnl.max_wins as usize);
    assert_eq!(s.max_losses, pnl.max_losses as usize);
}

#[test]
fn test_rebuild_summary_fields_from_old_snapshot() {
    let d = Decimal::from;
    let mut tracker = TradeTracker::new();
    for t in [
        create_trade("A", OrderSide::Buy, d(100), d(10), d(0)),
        create_trade("A", OrderSide::Sell, d(100), d(12), d(0)),
        create_trade("A", OrderSide::Buy, d(100), d(12), d(0)),
        create_trade("A", OrderSide::Sell, d(100), d(9), d(0)),
    ] {
        tracker.process_trade(&t, Decimal::ONE, None, None, Decimal::ZERO);
    }
    let expected = tracker.summary();
    assert_ne!(expected.largest_win, Decimal::ZERO);

    // 模拟旧快照：JSON 里没有三个新字段
    let mut v = serde_json::to_value(&tracker).unwrap();
    let obj = v.as_object_mut().unwrap();
    for k in ["sum_closed_pnl", "largest_win", "largest_loss"] {
        assert!(obj.remove(k).is_some());
    }
    let mut restored: TradeTracker = serde_json::from_value(v).unwrap();
    assert_eq!(restored.summary().sum_closed_pnl, Decimal::ZERO);
    restored.rebuild_summary_fields();
    assert_eq!(restored.summary(), expected);
}
