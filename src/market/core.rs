use crate::model::{Instrument, OrderSide};
use chrono::{NaiveDate, TimeZone, Utc};
use rust_decimal::Decimal;
use std::collections::HashMap;

use super::china::{ChinaMarket, ChinaMarketConfig};
use super::simple::{SimpleMarket, SimpleMarketConfig};

#[derive(Clone, Debug)]
pub enum MarketConfig {
    China(ChinaMarketConfig),
    Simple(SimpleMarketConfig),
}

impl Default for MarketConfig {
    fn default() -> Self {
        MarketConfig::China(ChinaMarketConfig::default())
    }
}

impl MarketConfig {
    pub fn create_model(&self) -> Box<dyn MarketModel> {
        match self {
            MarketConfig::China(c) => Box::new(ChinaMarket::from_config(c.clone())),
            MarketConfig::Simple(c) => Box::new(SimpleMarket::from_config(c.clone())),
        }
    }
}

/// 时间戳在引擎时区下的本地日期(按成交日查费率表用)。时区名解析不了时按固定偏移。
pub fn local_trade_date(
    timestamp_ns: i64,
    timezone_name: Option<&str>,
    timezone_offset: i32,
) -> Option<NaiveDate> {
    let secs = timestamp_ns.div_euclid(1_000_000_000);
    let nanos = timestamp_ns.rem_euclid(1_000_000_000) as u32;
    let utc = Utc.timestamp_opt(secs, nanos).single()?;
    if let Some(tz) = timezone_name.and_then(|name| name.parse::<chrono_tz::Tz>().ok()) {
        return Some(utc.with_timezone(&tz).date_naive());
    }
    Some((utc + chrono::Duration::seconds(i64::from(timezone_offset))).date_naive())
}

pub trait MarketModel: Send + Sync {
    /// 计算一笔成交的费用。
    ///
    /// `position_before` 是成交前该标的的带符号持仓(调用方从投影组合或实际组合取)。
    /// 目前只有期权用它区分卖出开仓, 其余资产忽略。
    fn calculate_commission(
        &self,
        instrument: &Instrument,
        side: OrderSide,
        price: Decimal,
        quantity: Decimal,
        position_before: Decimal,
    ) -> Decimal;

    /// 带成交日的费用计算。费率随日期变化的市场(A 股印花税时间表)覆写它, 缺省
    /// 忽略日期。`trade_date` 为 `None` 表示调用方不知道成交日。
    fn calculate_commission_on(
        &self,
        instrument: &Instrument,
        side: OrderSide,
        price: Decimal,
        quantity: Decimal,
        position_before: Decimal,
        trade_date: Option<NaiveDate>,
    ) -> Decimal {
        let _ = trade_date;
        self.calculate_commission(instrument, side, price, quantity, position_before)
    }

    /// 一笔成交里受最低佣金约束的那部分: `(未套最低佣金的佣金, 最低佣金)`。
    ///
    /// 最低佣金按委托收而不是按成交收: 一笔委托被拆成多笔成交时, 调用方用它把
    /// [`MarketModel::calculate_commission`] 里逐笔套上的最低佣金换成按委托累计的
    /// 口径(见 `OrderManager::process_trades`)。没有最低佣金的品种返回 `None`。
    fn brokerage_floor(
        &self,
        _instrument: &Instrument,
        _price: Decimal,
        _quantity: Decimal,
    ) -> Option<(Decimal, Decimal)> {
        None
    }

    fn update_available_position(
        &self,
        available_positions: &mut HashMap<String, Decimal>,
        instrument: &Instrument,
        quantity: Decimal,
        side: OrderSide,
    );

    fn on_day_close(
        &self,
        positions: &HashMap<String, Decimal>,
        available_positions: &mut HashMap<String, Decimal>,
        instruments: &HashMap<String, Instrument>,
    );
}
