use crate::model::OrderSide;
use rust_decimal::Decimal;

/// 滑点模型特征
pub trait SlippageModel: Send + Sync {
    /// 计算滑点后的成交价
    ///
    /// `tick_size` 是成交标的的最小变动价位, 供按跳数计算的模型使用。
    fn calculate_price(
        &self,
        price: Decimal,
        quantity: Decimal,
        side: OrderSide,
        tick_size: Decimal,
    ) -> Decimal;
}

/// 零滑点模型 (默认)
#[derive(Debug, Clone, Copy, Default)]
pub struct ZeroSlippage;

impl SlippageModel for ZeroSlippage {
    fn calculate_price(
        &self,
        price: Decimal,
        _quantity: Decimal,
        _side: OrderSide,
        _tick_size: Decimal,
    ) -> Decimal {
        price
    }
}

/// 固定值滑点模型
#[derive(Debug, Clone, Copy)]
pub struct FixedSlippage {
    pub delta: Decimal,
}

impl SlippageModel for FixedSlippage {
    fn calculate_price(
        &self,
        price: Decimal,
        _quantity: Decimal,
        side: OrderSide,
        _tick_size: Decimal,
    ) -> Decimal {
        match side {
            OrderSide::Buy => price + self.delta,
            OrderSide::Sell => price - self.delta,
        }
    }
}

/// 百分比滑点模型
#[derive(Debug, Clone, Copy)]
pub struct PercentSlippage {
    pub rate: Decimal,
}

impl SlippageModel for PercentSlippage {
    fn calculate_price(
        &self,
        price: Decimal,
        _quantity: Decimal,
        side: OrderSide,
        _tick_size: Decimal,
    ) -> Decimal {
        match side {
            OrderSide::Buy => price * (Decimal::ONE + self.rate),
            OrderSide::Sell => price * (Decimal::ONE - self.rate),
        }
    }
}

/// 按跳数滑点模型: 价差 = 跳数 × 成交标的自己的最小变动价位。
///
/// 多品种组合里股票(0.01)与 ETF(0.001)的 tick 不同, 同一个跳数设置按各自的
/// tick 换算, 不要求所有标的 tick 相同。
#[derive(Debug, Clone, Copy)]
pub struct TickSlippage {
    pub ticks: Decimal,
}

impl SlippageModel for TickSlippage {
    fn calculate_price(
        &self,
        price: Decimal,
        _quantity: Decimal,
        side: OrderSide,
        tick_size: Decimal,
    ) -> Decimal {
        let delta = self.ticks * tick_size;
        match side {
            OrderSide::Buy => price + delta,
            OrderSide::Sell => price - delta,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    #[test]
    fn test_tick_slippage_uses_instrument_tick_size() {
        // 同一个 "2 跳" 设置, 股票(0.01)与 ETF(0.001)各按自己的最小变动价位换算
        let model = TickSlippage { ticks: dec!(2) };
        assert_eq!(
            model.calculate_price(dec!(10), dec!(100), OrderSide::Buy, dec!(0.01)),
            dec!(10.02)
        );
        assert_eq!(
            model.calculate_price(dec!(1.5), dec!(100), OrderSide::Sell, dec!(0.001)),
            dec!(1.498)
        );
    }
}
