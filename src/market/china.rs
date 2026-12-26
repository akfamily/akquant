use crate::model::{AssetType, Instrument, OrderSide};
use rust_decimal::Decimal;
use std::borrow::Cow;
use std::collections::HashMap;

use super::core::MarketModel;
use super::fee_override::FeeOverride;
use super::{fund, futures, option, stock};

#[derive(Clone, Debug)]
pub struct ChinaMarketConfig {
    pub stock: Option<stock::StockConfig>,
    pub futures: Option<futures::FuturesConfig>,
    pub fund: Option<fund::FundConfig>,
    pub option: Option<option::OptionConfig>,
    pub futures_fee_by_prefix: Vec<(String, futures::FuturesConfig)>,
    pub options_fee_by_prefix: Vec<(String, option::OptionConfig)>,
    /// 按品种费用覆盖(Stock/Fund 四项, Futures 仅佣金率), 键为归一化后的 symbol
    pub fee_overrides: HashMap<String, FeeOverride>,
}

impl Default for ChinaMarketConfig {
    fn default() -> Self {
        Self {
            stock: None,
            futures: None,
            fund: None,
            option: None,
            futures_fee_by_prefix: Vec::new(),
            options_fee_by_prefix: Vec::new(),
            fee_overrides: HashMap::new(),
        }
    }
}

pub struct ChinaMarket {
    pub config: ChinaMarketConfig,
}

impl Default for ChinaMarket {
    fn default() -> Self {
        Self::new()
    }
}

impl ChinaMarket {
    #[allow(dead_code)]
    pub fn new() -> Self {
        Self {
            config: ChinaMarketConfig::default(),
        }
    }
    pub fn from_config(config: ChinaMarketConfig) -> Self {
        Self { config }
    }

    fn futures_config_for_symbol(&self, symbol: &str) -> Option<&futures::FuturesConfig> {
        longest_prefix_match(&self.config.futures_fee_by_prefix, symbol)
    }
}

/// 按 symbol 取最长前缀匹配的配置项。
///
/// `symbol` 与各前缀都转大写比较，前缀先 `trim`；空前缀忽略；长度相同时保留先
/// 出现的一项（严格 `>` 才替换）。
fn longest_prefix_match<'a, T>(prefixes: &'a [(String, T)], symbol: &str) -> Option<&'a T> {
    let mut best_match: Option<&'a T> = None;
    let mut best_len = 0usize;
    let symbol_upper = symbol.to_uppercase();
    for (prefix, cfg) in prefixes {
        let normalized = prefix.trim().to_uppercase();
        if normalized.is_empty() {
            continue;
        }
        if symbol_upper.starts_with(&normalized) && normalized.len() > best_len {
            best_match = Some(cfg);
            best_len = normalized.len();
        }
    }
    best_match
}

/// 按 symbol 取期权费用配置: 最长前缀匹配优先, 其次全局配置。
pub(crate) fn resolve_option_config<'a>(
    config: &'a ChinaMarketConfig,
    symbol: &str,
) -> Option<&'a option::OptionConfig> {
    longest_prefix_match(&config.options_fee_by_prefix, symbol).or(config.option.as_ref())
}

impl MarketModel for ChinaMarket {
    fn brokerage_floor(
        &self,
        instrument: &Instrument,
        price: Decimal,
        quantity: Decimal,
    ) -> Option<(Decimal, Decimal)> {
        let ov = self.config.fee_overrides.get(instrument.symbol());
        let multiplier = instrument.multiplier();
        match instrument.asset_type() {
            AssetType::Stock => {
                let config = self.config.stock.as_ref()?;
                let cfg: Cow<'_, stock::StockConfig> = match ov {
                    Some(o) => Cow::Owned(o.apply_stock(config)),
                    None => Cow::Borrowed(config),
                };
                Some((
                    stock::raw_brokerage(&cfg, price, quantity, multiplier),
                    cfg.min_commission,
                ))
            }
            AssetType::Fund => {
                let config = self.config.fund.as_ref()?;
                let cfg: Cow<'_, fund::FundConfig> = match ov {
                    Some(o) => Cow::Owned(o.apply_fund(config)),
                    None => Cow::Borrowed(config),
                };
                Some((
                    fund::raw_brokerage(&cfg, price, quantity, multiplier),
                    cfg.min_commission,
                ))
            }
            _ => None,
        }
    }

    fn calculate_commission(
        &self,
        instrument: &Instrument,
        side: OrderSide,
        price: Decimal,
        quantity: Decimal,
        position_before: Decimal,
    ) -> Decimal {
        self.calculate_commission_on(instrument, side, price, quantity, position_before, None)
    }

    fn calculate_commission_on(
        &self,
        instrument: &Instrument,
        side: OrderSide,
        price: Decimal,
        quantity: Decimal,
        position_before: Decimal,
        trade_date: Option<chrono::NaiveDate>,
    ) -> Decimal {
        let ov = self.config.fee_overrides.get(instrument.symbol());
        match instrument.asset_type() {
            AssetType::Stock => {
                if let Some(config) = &self.config.stock {
                    let cfg: Cow<'_, stock::StockConfig> = match ov {
                        Some(o) => Cow::Owned(o.apply_stock(config)),
                        None => Cow::Borrowed(config),
                    };
                    stock::calculate_commission(
                        &cfg,
                        instrument,
                        side,
                        price,
                        quantity,
                        instrument.multiplier(),
                        trade_date,
                    )
                } else {
                    panic!("Stock market configuration not found but received stock order");
                }
            }
            AssetType::Futures => {
                if let Some(config) = self
                    .futures_config_for_symbol(instrument.symbol())
                    .or(self.config.futures.as_ref())
                {
                    let cfg: Cow<'_, futures::FuturesConfig> = match ov {
                        Some(o) => Cow::Owned(o.apply_futures(config)),
                        None => Cow::Borrowed(config),
                    };
                    futures::calculate_commission(
                        &cfg,
                        instrument,
                        side,
                        price,
                        quantity,
                        instrument.multiplier(),
                    )
                } else {
                    panic!("Futures market configuration not found but received futures order");
                }
            }
            AssetType::Fund => {
                if let Some(config) = &self.config.fund {
                    let cfg: Cow<'_, fund::FundConfig> = match ov {
                        Some(o) => Cow::Owned(o.apply_fund(config)),
                        None => Cow::Borrowed(config),
                    };
                    fund::calculate_commission(
                        &cfg,
                        instrument,
                        side,
                        price,
                        quantity,
                        instrument.multiplier(),
                    )
                } else {
                    panic!("Fund market configuration not found but received fund order");
                }
            }
            AssetType::Option => {
                if let Some(config) = resolve_option_config(&self.config, instrument.symbol()) {
                    option::calculate_commission(config, side, quantity, position_before)
                } else {
                    panic!("Option market configuration not found but received option order");
                }
            }
            AssetType::Crypto | AssetType::Forex => {
                panic!("Crypto/Forex not supported in ChinaMarket");
            }
        }
    }

    fn update_available_position(
        &self,
        available_positions: &mut HashMap<String, Decimal>,
        instrument: &Instrument,
        quantity: Decimal,
        side: OrderSide,
    ) {
        let symbol = &instrument.symbol();
        match instrument.asset_type() {
            AssetType::Stock | AssetType::Fund => {
                super::core::update_available_position_by_rule(
                    available_positions,
                    instrument,
                    quantity,
                    side,
                );
            }
            AssetType::Futures => {
                if let Some(config) = &self.config.futures {
                    futures::update_available_position(
                        config,
                        available_positions,
                        symbol,
                        quantity,
                        side,
                    );
                } else {
                    panic!("Futures market configuration not found for position update");
                }
            }
            AssetType::Option => {
                if let Some(config) = &self.config.option {
                    option::update_available_position(
                        config,
                        available_positions,
                        symbol,
                        quantity,
                        side,
                    );
                } else {
                    panic!("Option market configuration not found for position update");
                }
            }
            AssetType::Crypto | AssetType::Forex => {
                panic!("Crypto/Forex not supported in ChinaMarket");
            }
        }
    }

    fn on_day_close(
        &self,
        positions: &HashMap<String, Decimal>,
        available_positions: &mut HashMap<String, Decimal>,
        instruments: &HashMap<String, Instrument>,
    ) {
        super::core::release_locked_positions_on_day_close(
            positions,
            available_positions,
            instruments,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prefixes() -> Vec<(String, u32)> {
        vec![
            ("rb".to_string(), 1),
            (" rb2405 ".to_string(), 2),
            ("RB2405".to_string(), 3),
            ("  ".to_string(), 4),
            ("IF".to_string(), 5),
        ]
    }

    #[test]
    fn longest_prefix_match_prefers_longest_and_is_case_insensitive() {
        let p = prefixes();
        // 归一化后 rb2405 与 RB2405 等长（6），保留先出现的第 2 项
        assert_eq!(longest_prefix_match(&p, "rb2405"), Some(&2));
        assert_eq!(longest_prefix_match(&p, "RB2405"), Some(&2));
        // 只匹配 rb 前缀
        assert_eq!(longest_prefix_match(&p, "rb2501"), Some(&1));
        assert_eq!(longest_prefix_match(&p, "if2406"), Some(&5));
        // 空前缀不参与匹配，无匹配返回 None
        assert_eq!(longest_prefix_match(&p, "cu2406"), None);
        assert_eq!(longest_prefix_match(&p, ""), None);
    }

    #[test]
    fn resolve_option_config_falls_back_to_global() {
        let mut config = ChinaMarketConfig::default();
        config.option = Some(option::OptionConfig::default());
        assert!(resolve_option_config(&config, "10009001").is_some());
        config.options_fee_by_prefix = vec![
            ("1000".to_string(), option::OptionConfig::default()),
            ("100090".to_string(), option::OptionConfig::default()),
        ];
        assert!(resolve_option_config(&config, "10009001").is_some());
        assert!(resolve_option_config(&config, "99999999").is_some());
    }
}
