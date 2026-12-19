use crate::model::{Instrument, OrderSide};
use chrono::NaiveDate;
use rust_decimal::Decimal;
use rust_decimal::prelude::*;
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CommissionMode {
    Percent,
    Fixed,
    PerUnit,
}

#[derive(Clone, Debug)]
pub struct StockConfig {
    pub commission_mode: CommissionMode,
    pub commission_rate: Decimal,
    pub stamp_tax: Decimal,
    /// 印花税时间表 `(生效日, 税率)`, 按生效日升序。非空且知道成交日时按成交日
    /// 查表(早于第一项的取第一项的税率), 否则用 `stamp_tax`。
    pub stamp_tax_schedule: Vec<(NaiveDate, Decimal)>,
    pub transfer_fee: Decimal,
    pub min_commission: Decimal,
    pub t_plus_one: bool,
}

/// 成交日适用的印花税率: 时间表(按生效日升序)里生效日不晚于成交日的最后一项,
/// 早于第一项的取第一项; 时间表为空或不知道成交日时用 `fallback`。
pub fn stamp_tax_rate_on(
    schedule: &[(NaiveDate, Decimal)],
    fallback: Decimal,
    trade_date: Option<NaiveDate>,
) -> Decimal {
    let (Some(date), Some(first)) = (trade_date, schedule.first()) else {
        return fallback;
    };
    schedule
        .iter()
        .rev()
        .find(|(effective, _)| *effective <= date)
        .map_or(first.1, |(_, rate)| *rate)
}

impl StockConfig {
    /// 成交日适用的印花税率。
    pub fn stamp_tax_on(&self, trade_date: Option<NaiveDate>) -> Decimal {
        stamp_tax_rate_on(&self.stamp_tax_schedule, self.stamp_tax, trade_date)
    }
}

impl Default for StockConfig {
    fn default() -> Self {
        Self {
            commission_mode: CommissionMode::Percent,
            commission_rate: Decimal::from_str("0.0003").unwrap(),
            stamp_tax: Decimal::from_str("0.0005").unwrap(),
            stamp_tax_schedule: Vec::new(),
            transfer_fee: Decimal::from_str("0.00001").unwrap(),
            min_commission: Decimal::from(5),
            t_plus_one: true,
        }
    }
}

/// 未套最低佣金的佣金部分(不含印花税、过户费)。
pub fn raw_brokerage(
    config: &StockConfig,
    price: Decimal,
    quantity: Decimal,
    multiplier: Decimal,
) -> Decimal {
    match config.commission_mode {
        CommissionMode::Percent => price * quantity * multiplier * config.commission_rate,
        CommissionMode::Fixed => config.commission_rate,
        CommissionMode::PerUnit => quantity * config.commission_rate,
    }
}

/// 计算股票交易费用 (佣金 + 印花税 + 过户费)
pub fn calculate_commission(
    config: &StockConfig,
    _instrument: &Instrument,
    side: OrderSide,
    price: Decimal,
    quantity: Decimal,
    multiplier: Decimal,
    trade_date: Option<NaiveDate>,
) -> Decimal {
    let transaction_value = price * quantity * multiplier;
    let mut commission = Decimal::ZERO;

    // 1. 佣金
    let mut brokerage = raw_brokerage(config, price, quantity, multiplier);
    if brokerage < config.min_commission {
        brokerage = config.min_commission;
    }
    commission += brokerage;

    // 2. 印花税 (仅卖出收取)
    if side == OrderSide::Sell {
        commission += transaction_value * config.stamp_tax_on(trade_date);
    }

    // 3. 过户费
    commission += transaction_value * config.transfer_fee;

    commission
}

/// 更新股票可用持仓 (按 per-instrument sellable_after_days 处理 T+0/T+1)
pub fn update_available_position(
    sellable_after_days: u32,
    available_positions: &mut HashMap<String, Decimal>,
    symbol: &str,
    quantity: Decimal,
    side: OrderSide,
) {
    match side {
        OrderSide::Buy => {
            available_positions
                .entry(symbol.to_string())
                .or_insert(Decimal::ZERO);

            // T+0(==0)买入立即可卖;T+N(>=1)不立即增加可用持仓,待 on_day_close 解锁
            if sellable_after_days == 0
                && let Some(pos) = available_positions.get_mut(symbol)
            {
                *pos += quantity;
            }
        }
        OrderSide::Sell => {
            // 卖出立即扣减可用持仓
            if let Some(pos) = available_positions.get_mut(symbol) {
                *pos -= quantity;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{AssetType, Instrument};

    fn create_stock_instrument(symbol: &str) -> Instrument {
        use crate::model::instrument::{InstrumentEnum, StockInstrument};
        Instrument {
            asset_type: AssetType::Stock,
            inner: InstrumentEnum::Stock(StockInstrument {
                symbol: symbol.to_string(),
                lot_size: Decimal::from(100),
                min_quantity: None,
                quantity_step: None,
                tick_size: Decimal::from_str("0.01").unwrap(),
                expiry_date: None,
                sellable_after_days: 1,
            }),
        }
    }

    #[test]
    fn test_stock_commission() {
        let config = StockConfig::default();
        let instr = create_stock_instrument("600000");

        // Case 1: Minimum Commission (5 RMB)
        // Buy 100 @ 10. Value = 1000.
        // Brokerage = 1000 * 0.0003 = 0.3 < 5 -> 5.
        // Transfer = 1000 * 0.00001 = 0.01.
        // Total = 5.01.
        let comm_buy = calculate_commission(
            &config,
            &instr,
            OrderSide::Buy,
            Decimal::from(10),
            Decimal::from(100),
            instr.multiplier(),
            None,
        );
        assert_eq!(comm_buy, Decimal::from_str("5.01").unwrap());

        // Case 2: Sell (Add Stamp Tax)
        // Sell 100 @ 10. Value = 1000.
        // Brokerage = 5.
        // Stamp Tax = 1000 * 0.0005 = 0.5.
        // Transfer = 0.01.
        // Total = 5.51.
        let comm_sell = calculate_commission(
            &config,
            &instr,
            OrderSide::Sell,
            Decimal::from(10),
            Decimal::from(100),
            instr.multiplier(),
            None,
        );
        assert_eq!(comm_sell, Decimal::from_str("5.51").unwrap());
    }

    #[test]
    fn stamp_tax_schedule_picks_rate_by_trade_date() {
        let day = |y, m, d| NaiveDate::from_ymd_opt(y, m, d).unwrap();
        let rate = |s: &str| Decimal::from_str(s).unwrap();
        let config = StockConfig {
            stamp_tax_schedule: vec![
                (day(2008, 9, 19), rate("0.001")),
                (day(2023, 8, 28), rate("0.0005")),
            ],
            ..StockConfig::default()
        };
        // 生效日当天起用新税率, 前一天仍是旧税率
        assert_eq!(config.stamp_tax_on(Some(day(2023, 8, 25))), rate("0.001"));
        assert_eq!(config.stamp_tax_on(Some(day(2023, 8, 28))), rate("0.0005"));
        assert_eq!(config.stamp_tax_on(Some(day(2026, 1, 5))), rate("0.0005"));
        // 早于第一项: 取第一项
        assert_eq!(config.stamp_tax_on(Some(day(2005, 1, 4))), rate("0.001"));
        // 不知道成交日、或没有时间表: 用标量
        assert_eq!(config.stamp_tax_on(None), rate("0.0005"));
        assert_eq!(
            StockConfig::default().stamp_tax_on(Some(day(2010, 1, 4))),
            rate("0.0005")
        );

        // 卖出 100 股 @ 10: 佣金 5 + 过户费 0.01 + 印花税(1 / 0.5)
        let instr = create_stock_instrument("600000");
        let sell = |date| {
            calculate_commission(
                &config,
                &instr,
                OrderSide::Sell,
                Decimal::from(10),
                Decimal::from(100),
                instr.multiplier(),
                Some(date),
            )
        };
        assert_eq!(sell(day(2023, 8, 25)), rate("6.01"));
        assert_eq!(sell(day(2023, 8, 28)), rate("5.51"));
    }

    #[test]
    fn test_stock_t_plus_one() {
        let instr = create_stock_instrument("600000");
        let mut available = HashMap::new();

        // Buy 100 under T+1 (sellable_after_days=1): available shouldn't increase immediately.
        update_available_position(
            1,
            &mut available,
            instr.symbol(),
            Decimal::from(100),
            OrderSide::Buy,
        );
        assert!(available.get("600000").unwrap_or(&Decimal::ZERO).is_zero());
    }
}
