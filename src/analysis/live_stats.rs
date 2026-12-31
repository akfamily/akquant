//! broker_live 会话级统计：柜台成交驱动 TradeTracker，算法与回测共用（spec 5.5）。

use super::strategy_stats::{
    DrawdownState, StatsState, StrategyStatsValues, compute_strategy_stats,
};
use super::tracker::{TradeEntry, TradeTracker};
use crate::error::AkQuantError;
use crate::model::{OrderSide, PositionEffect, Trade};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyDict;
#[cfg(feature = "python")]
use pyo3_stub_gen::derive::*;
use rust_decimal::prelude::*;
use std::collections::{HashMap, VecDeque};

/// 实盘会话级统计累加器.
///
/// 由柜台真实成交驱动 `TradeTracker`，回撤与汇总公式和回测共用同一套实现。
#[cfg_attr(feature = "python", gen_stub_pyclass)]
#[cfg_attr(feature = "python", pyclass(module = "akquant.akquant"))]
pub struct LiveTradeStats {
    tracker: TradeTracker,
    drawdown: DrawdownState,
    initial: Decimal,
    seq: usize,
}

fn dec(v: f64, name: &str) -> crate::error::Result<Decimal> {
    Decimal::from_f64(v)
        .ok_or_else(|| AkQuantError::ConfigError(format!("{name} 不是有限数: {v}")))
}

fn positive(v: f64, name: &str) -> crate::error::Result<Decimal> {
    let d = dec(v, name)?;
    if d <= Decimal::ZERO {
        return Err(AkQuantError::ConfigError(format!("{name} 必须大于 0: {v}")));
    }
    Ok(d)
}

/// `bar_index` 是逐笔成交计数器，所以 `ClosedTrade.duration_bars` 在这里数的是成交笔数而非 K 线数
/// （快照字段不使用该值）。
fn build_trade(
    symbol: &str,
    side: OrderSide,
    quantity: Decimal,
    price: Decimal,
    commission: Decimal,
    timestamp_ns: i64,
    seq: usize,
) -> Trade {
    Trade {
        id: format!("live-{seq}"),
        order_id: format!("live-{seq}"),
        symbol: symbol.to_string(),
        side,
        position_effect: PositionEffect::Auto,
        quantity,
        price,
        commission,
        timestamp: timestamp_ns,
        bar_index: seq,
        owner_strategy_id: None,
        raw_price: None,
    }
}

impl LiveTradeStats {
    #[allow(clippy::too_many_arguments)]
    pub fn on_fill_inner(
        &mut self,
        symbol: &str,
        side: &str,
        quantity: f64,
        price: f64,
        timestamp_ns: i64,
        multiplier: f64,
        commission: f64,
    ) -> crate::error::Result<()> {
        let side = match side.to_ascii_lowercase().as_str() {
            "buy" => OrderSide::Buy,
            "sell" => OrderSide::Sell,
            other => {
                return Err(AkQuantError::ConfigError(format!(
                    "side 须为 buy/sell: {other}"
                )));
            }
        };
        // 先校验再改状态：负数量会跳过 process_trade 的平仓循环并被当成负库存，污染统计
        let quantity = positive(quantity, "quantity")?;
        let price = positive(price, "price")?;
        let multiplier = positive(multiplier, "multiplier")?;
        let commission = dec(commission, "commission")?;
        if commission.is_sign_negative() {
            return Err(AkQuantError::ConfigError(format!(
                "commission 不能为负: {commission}"
            )));
        }
        let trade = build_trade(
            symbol,
            side,
            quantity,
            price,
            commission,
            timestamp_ns,
            self.seq + 1,
        );
        self.seq += 1;
        let equity = self.drawdown.summary().last_equity.unwrap_or(self.initial);
        self.tracker
            .process_trade(&trade, multiplier, None, None, equity);
        Ok(())
    }

    /// 带符号净持仓：多头库存减空头库存（TradeEntry.quantity 两侧都为正）。
    pub fn position_inner(&self, symbol: &str) -> f64 {
        let sum = |m: &HashMap<String, VecDeque<TradeEntry>>| {
            m.get(symbol)
                .map(|q| q.iter().map(|e| e.quantity).sum::<Decimal>())
                .unwrap_or_default()
        };
        let net = sum(&self.tracker.long_inventory) - sum(&self.tracker.short_inventory);
        net.to_f64().unwrap_or_default()
    }

    pub fn snapshot_inner(
        &self,
        timestamp_ns: i64,
        equity: f64,
        last_prices: &HashMap<String, f64>,
    ) -> StrategyStatsValues {
        let prices: HashMap<String, Decimal> = last_prices
            .iter()
            .filter_map(|(k, v)| Decimal::from_f64(*v).map(|d| (k.clone(), d)))
            .collect();
        let unrealized = self.tracker.calculate_pnl(Some(prices)).unrealized_pnl;
        let state = StatsState {
            trades: self.tracker.summary(),
            drawdown: self.drawdown,
            initial_cash: self.initial,
        };
        compute_strategy_stats(
            &state,
            Some(timestamp_ns),
            Decimal::from_f64(equity).unwrap_or(self.initial),
            unrealized,
        )
    }
}

impl LiveTradeStats {
    /// 创建实盘会话级统计累加器.
    pub fn new(initial_equity: f64) -> crate::error::Result<Self> {
        let initial = dec(initial_equity, "initial_equity")?;
        Ok(Self {
            tracker: TradeTracker::new(),
            drawdown: DrawdownState::new(initial),
            initial,
            seq: 0,
        })
    }

    /// 记录一个权益点（用于回撤）.
    pub fn on_equity(&mut self, timestamp_ns: i64, equity: f64) -> crate::error::Result<()> {
        self.drawdown.push(timestamp_ns, dec(equity, "equity")?);
        Ok(())
    }
}

#[cfg(feature = "python")]
#[gen_stub_pymethods]
#[pymethods]
impl LiveTradeStats {
    #[new]
    pub fn py_new(initial_equity: f64) -> PyResult<Self> {
        Self::new(initial_equity).map_err(Into::into)
    }

    /// 记录一笔成交（side 取 "buy" 或 "sell"）.
    #[pyo3(name = "on_fill", signature = (symbol, side, quantity, price, timestamp_ns, multiplier=1.0, commission=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn py_on_fill(
        &mut self,
        symbol: &str,
        side: &str,
        quantity: f64,
        price: f64,
        timestamp_ns: i64,
        multiplier: f64,
        commission: f64,
    ) -> PyResult<()> {
        self.on_fill_inner(
            symbol,
            side,
            quantity,
            price,
            timestamp_ns,
            multiplier,
            commission,
        )
        .map_err(Into::into)
    }

    /// 记录一个权益点（用于回撤）.
    #[pyo3(name = "on_equity")]
    fn py_on_equity(&mut self, timestamp_ns: i64, equity: f64) -> PyResult<()> {
        self.on_equity(timestamp_ns, equity).map_err(Into::into)
    }

    /// tracker 库存的带符号净持仓.
    #[pyo3(name = "position")]
    fn py_position(&self, symbol: &str) -> f64 {
        self.position_inner(symbol)
    }

    /// 当前统计快照，键与 `ctx.strategy_stats()` 相同.
    ///
    /// equity 非有限数会抛 ValueError；last_prices 中的非有限价格会被静默忽略.
    #[pyo3(name = "snapshot")]
    fn py_snapshot<'py>(
        &self,
        py: Python<'py>,
        timestamp_ns: i64,
        equity: f64,
        last_prices: HashMap<String, f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        dec(equity, "equity")?;
        self.snapshot_inner(timestamp_ns, equity, &last_prices)
            .to_pydict(py)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_counts_one_win() {
        let mut s = LiveTradeStats::new(100_000.0).unwrap();
        s.on_fill_inner("AAA", "buy", 100.0, 10.0, 1, 1.0, 0.0)
            .unwrap();
        s.on_fill_inner("AAA", "sell", 100.0, 11.0, 2, 1.0, 0.0)
            .unwrap();
        let v = s.snapshot_inner(3, 100_100.0, &Default::default());
        assert_eq!(v.winning_trades, 1.0);
        assert_eq!(v.win_rate, 100.0);
        assert_eq!(s.position_inner("AAA"), 0.0);
    }

    #[test]
    fn multiplier_scales_pnl() {
        let mut s = LiveTradeStats::new(1_000_000.0).unwrap();
        s.on_fill_inner("IF", "buy", 1.0, 3800.0, 1, 300.0, 0.0)
            .unwrap();
        s.on_fill_inner("IF", "sell", 1.0, 3810.0, 2, 300.0, 0.0)
            .unwrap();
        let v = s.snapshot_inner(3, 1_003_000.0, &Default::default());
        assert_eq!(v.largest_win, 3000.0);
    }

    #[test]
    fn bad_side_rejected() {
        let mut s = LiveTradeStats::new(1.0).unwrap();
        assert!(
            s.on_fill_inner("AAA", "hold", 1.0, 1.0, 1, 1.0, 0.0)
                .is_err()
        );
    }

    #[test]
    fn non_positive_or_non_finite_inputs_rejected_without_state_change() {
        let cases: [(f64, f64, f64, f64); 8] = [
            (-1.0, 10.0, 1.0, 0.0),
            (0.0, 10.0, 1.0, 0.0),
            (f64::NAN, 10.0, 1.0, 0.0),
            (1.0, 0.0, 1.0, 0.0),
            (1.0, -3.0, 1.0, 0.0),
            (1.0, 10.0, 0.0, 0.0),
            (1.0, 10.0, f64::INFINITY, 0.0),
            (1.0, 10.0, 1.0, -0.1),
        ];
        for (q, p, m, c) in cases {
            let mut s = LiveTradeStats::new(1.0).unwrap();
            assert!(s.on_fill_inner("AAA", "buy", q, p, 1, m, c).is_err());
            assert_eq!(s.seq, 0);
            assert_eq!(s.position_inner("AAA"), 0.0);
        }
    }

    #[test]
    fn non_finite_initial_equity_rejected() {
        assert!(LiveTradeStats::new(f64::NAN).is_err());
        assert!(LiveTradeStats::new(f64::INFINITY).is_err());
    }

    #[test]
    fn unrealized_pnl_uses_multiplier() {
        let mut s = LiveTradeStats::new(1_000_000.0).unwrap();
        s.on_fill_inner("IF", "buy", 2.0, 3800.0, 1, 300.0, 0.0)
            .unwrap();
        let mut prices = HashMap::new();
        prices.insert("IF".to_string(), 3810.0);
        let v = s.snapshot_inner(2, 1_006_000.0, &prices);
        assert_eq!(v.unrealized_pnl, 6000.0);
        assert_eq!(s.position_inner("IF"), 2.0);
    }

    #[test]
    fn on_equity_feeds_portfolio_value_like_plain_tracker() {
        let mut live = LiveTradeStats::new(100_000.0).unwrap();
        let mut plain = TradeTracker::new();
        let mk = |side, q: i64, p: i64, i: usize| {
            build_trade(
                "AAA",
                side,
                Decimal::from(q),
                Decimal::from(p),
                Decimal::ZERO,
                i as i64,
                i,
            )
        };
        live.on_equity(1, 120_000.0).unwrap();
        live.on_fill_inner("AAA", "buy", 10.0, 10.0, 1, 1.0, 0.0)
            .unwrap();
        plain.process_trade(
            &mk(OrderSide::Buy, 10, 10, 1),
            Decimal::ONE,
            None,
            None,
            Decimal::from(120_000),
        );
        live.on_equity(2, 90_000.0).unwrap();
        live.on_fill_inner("AAA", "sell", 10.0, 12.0, 2, 1.0, 0.0)
            .unwrap();
        plain.process_trade(
            &mk(OrderSide::Sell, 10, 12, 2),
            Decimal::ONE,
            None,
            None,
            Decimal::from(90_000),
        );
        assert_eq!(live.tracker.summary(), plain.summary());
        let a = &live.tracker.closed_trades[0];
        let b = &plain.closed_trades[0];
        assert_eq!(a.entry_portfolio_value, b.entry_portfolio_value);
        assert_eq!(a.entry_portfolio_value, 120_000.0);
    }

    #[test]
    fn short_position_is_negative() {
        let mut s = LiveTradeStats::new(1.0).unwrap();
        s.on_fill_inner("AAA", "sell", 5.0, 10.0, 1, 1.0, 0.0)
            .unwrap();
        assert_eq!(s.position_inner("AAA"), -5.0);
    }

    #[test]
    fn same_summary_as_plain_tracker() {
        let fills = [
            ("AAA", "buy", 100.0, 10.0, 1, 0.5),
            ("AAA", "sell", 60.0, 12.0, 2, 0.3),
            ("AAA", "sell", 80.0, 11.0, 3, 0.4),
            ("AAA", "buy", 20.0, 13.0, 4, 0.1),
            ("BBB", "sell", 10.0, 50.0, 5, 0.2),
            ("BBB", "buy", 10.0, 55.0, 6, 0.2),
        ];
        let mut live = LiveTradeStats::new(100_000.0).unwrap();
        let mut plain = TradeTracker::new();
        for (i, (sym, side, q, p, ts, c)) in fills.iter().enumerate() {
            live.on_fill_inner(sym, side, *q, *p, *ts, 1.0, *c).unwrap();
            let sd = if *side == "buy" {
                OrderSide::Buy
            } else {
                OrderSide::Sell
            };
            let t = build_trade(
                sym,
                sd,
                Decimal::from_f64(*q).unwrap(),
                Decimal::from_f64(*p).unwrap(),
                Decimal::from_f64(*c).unwrap(),
                *ts,
                i + 1,
            );
            plain.process_trade(&t, Decimal::ONE, None, None, Decimal::from(100_000));
        }
        assert_eq!(live.tracker.summary(), plain.summary());
        let v = live.snapshot_inner(7, 100_000.0, &Default::default());
        let s = plain.summary();
        assert_eq!(v.winning_trades, s.won_count as f64);
        assert_eq!(v.losing_trades, s.lost_count as f64);
        assert_eq!(v.total_commission, s.total_commission.to_f64().unwrap());
        assert_eq!(v.largest_win, s.largest_win.to_f64().unwrap());
        assert_eq!(v.largest_loss, s.largest_loss.to_f64().unwrap());
    }
}
