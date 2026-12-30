use super::append_log::AppendLog;
use super::types::{ClosedTrade, TradePnL};
use crate::history::SymbolHistory;
use crate::model::{OrderSide, Trade};
use rust_decimal::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TradeEntry {
    pub quantity: Decimal,
    pub price: Decimal,
    pub multiplier: Decimal,
    pub commission: Decimal,
    pub bar_idx: usize,
    pub timestamp: i64,
    pub tag: String,
    pub entry_portfolio_value: Decimal,
    /// 持仓期间在 bar / tick 序列上累计的极值(见 [`Excursion`]); 放在末尾并带
    /// default, 旧快照仍可反序列化(缺失时平仓只按开仓价与平仓价计)。
    #[serde(default)]
    pub bar_excursion: Option<Excursion>,
    #[serde(default)]
    pub tick_excursion: Option<Excursion>,
}

/// 历史序列种类: MAE / MFE 只看 bar 与 tick 序列(不看多周期窗口序列)。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistorySeries {
    Bar,
    Tick,
}

/// 成交时该标的可用的历史序列, 不存在为 None。
///
/// 开仓时用它补上"时间戳不早于开仓时刻、已写入历史"的行(通常就是成交所在的那根
/// bar); 平仓时按改造前的取法选序列: 有 bar 序列用 bar, 否则用 tick。
#[derive(Debug, Clone, Copy, Default)]
pub struct ExcursionHistories<'a> {
    pub bar: Option<&'a SymbolHistory>,
    pub tick: Option<&'a SymbolHistory>,
}

/// 一笔未平持仓在一条序列上的累计极值, 用于平仓时算 MAE / MFE / 持仓内最大回撤。
///
/// 改造前是平仓时回头扫描历史缓冲区, 而缓冲区只保留 `history_depth` 根(默认
/// 10000), 持仓更久时开仓后那段行情已被淘汰, 结果被悄悄截断。现在从开仓起每写入
/// 一行就累计一次, 算法与原扫描逐位相同: 初值取开仓价, 依次吸收每行的最高 / 最低价,
/// 平仓时再吸收平仓价。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Excursion {
    max_high: f64,
    min_low: f64,
    /// 多头: 持仓以来的最高价(回撤从它算起); 空头: 最低价。
    extreme: f64,
    max_drawdown: f64,
}

impl Excursion {
    fn new(entry_price: f64) -> Self {
        Self {
            max_high: entry_price,
            min_low: entry_price,
            extreme: entry_price,
            max_drawdown: 0.0,
        }
    }

    /// 吸收一行行情(最高价 `high`、最低价 `low`)。
    fn observe(&mut self, long: bool, high: f64, low: f64) {
        if high > self.max_high {
            self.max_high = high;
        }
        if low < self.min_low {
            self.min_low = low;
        }
        if long {
            // 多头回撤: 从持仓以来的最高价回落到本行最低价
            if high > self.extreme {
                self.extreme = high;
            }
            if self.extreme > 0.0 {
                let dd = (self.extreme - low) / self.extreme;
                if dd > self.max_drawdown {
                    self.max_drawdown = dd;
                }
            }
        } else {
            // 空头回撤: 从持仓以来的最低价反弹到本行最高价
            if low < self.extreme {
                self.extreme = low;
            }
            if self.extreme > 0.0 {
                let dd = (high - self.extreme) / self.extreme;
                if dd > self.max_drawdown {
                    self.max_drawdown = dd;
                }
            }
        }
    }

    /// 吸收平仓价后返回 (MAE %, MFE %, 持仓内最大回撤 %)。
    fn finish(mut self, long: bool, entry_price: f64, exit_price: f64) -> (f64, f64, f64) {
        self.observe(long, exit_price, exit_price);
        if long {
            (
                (self.min_low - entry_price) / entry_price * 100.0,
                (self.max_high - entry_price) / entry_price * 100.0,
                self.max_drawdown * 100.0,
            )
        } else {
            (
                (entry_price - self.max_high) / entry_price * 100.0,
                (entry_price - self.min_low) / entry_price * 100.0,
                self.max_drawdown * 100.0,
            )
        }
    }

    /// 拆股: 价格按比例换算(回撤是比例, 不变), 与开仓价的换算一致。
    fn rescale(&mut self, ratio: f64) {
        if ratio > 0.0 {
            self.max_high /= ratio;
            self.min_low /= ratio;
            self.extreme /= ratio;
        }
    }
}

/// 开仓时的初始累计状态: 从开仓价起, 吸收序列里时间戳不早于开仓时刻的行。
fn opening_excursion(
    history: Option<&SymbolHistory>,
    long: bool,
    entry_price: f64,
    entry_time: i64,
) -> Excursion {
    let mut excursion = Excursion::new(entry_price);
    if let Some(hist) = history {
        let start = match hist.timestamps.binary_search(&entry_time) {
            Ok(i) | Err(i) => i,
        };
        for i in start..hist.timestamps.len() {
            excursion.observe(long, hist.highs[i], hist.lows[i]);
        }
    }
    excursion
}

/// 平仓时的 (MAE %, MFE %, 持仓内最大回撤 %)。没有传历史(到期结算、强制平仓)
/// 时记 0, 与改造前一致; 序列选择同改造前: 有 bar 序列用 bar, 否则用 tick。
fn closing_excursion(
    entry: &TradeEntry,
    histories: Option<&ExcursionHistories<'_>>,
    long: bool,
    exit_price: f64,
) -> (f64, f64, f64) {
    let Some(histories) = histories else {
        return (0.0, 0.0, 0.0);
    };
    let state = if histories.bar.is_some() {
        entry.bar_excursion.as_ref()
    } else if histories.tick.is_some() {
        entry.tick_excursion.as_ref()
    } else {
        return (0.0, 0.0, 0.0);
    };
    let entry_price = entry.price.to_f64().unwrap_or_default();
    state
        .cloned()
        .unwrap_or_else(|| Excursion::new(entry_price))
        .finish(long, entry_price, exit_price)
}

/// 一笔平仓的汇总更新；两个方向的平仓分支共用（以前是两段相同的代码）。
/// largest_* 的比较规则与 calculate_pnl 的循环相同：初值 0，只有严格更大（更小）才替换。
///
/// 用宏而不是 `&mut self` 方法：调用点持有 `self.long_inventory`/`short_inventory` 的
/// 可变借用，方法会借走整个 `self`；宏直接访问字段，借用检查器能看出字段互不相交。
macro_rules! record_close {
    ($self:ident, $pnl:expr, $ret_pct:expr, $bars:expr) => {{
        let (pnl, ret_pct, bars) = ($pnl, $ret_pct, $bars);
        $self.sum_closed_pnl += pnl;
        if pnl > Decimal::ZERO {
            $self.won_count += 1;
            $self.won_pnl += pnl;
            $self.closed_trades_stats.push((pnl, ret_pct, bars, true));
            if pnl > $self.largest_win {
                $self.largest_win = pnl;
            }
            $self.current_wins += 1;
            $self.current_losses = 0;
            if $self.current_wins > $self.max_wins {
                $self.max_wins = $self.current_wins;
            }
        } else {
            $self.lost_count += 1;
            $self.lost_pnl += pnl;
            $self.closed_trades_stats.push((pnl, ret_pct, bars, false));
            if pnl < $self.largest_loss {
                $self.largest_loss = pnl;
            }
            $self.current_losses += 1;
            $self.current_wins = 0;
            if $self.current_losses > $self.max_losses {
                $self.max_losses = $self.current_losses;
            }
        }
    }};
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TradeTracker {
    // (qty, price, commission, bar_idx, timestamp, tag, entry_portfolio_value)
    pub long_inventory: HashMap<String, VecDeque<TradeEntry>>,
    pub short_inventory: HashMap<String, VecDeque<TradeEntry>>,
    /// 已平仓交易, 只追加。策略上下文每个回调都拿一份快照, 所以用 [`AppendLog`]
    /// (快照与追加的代价都与总笔数无关); 存档编码与原先的 `Arc<Vec<_>>` 相同。
    pub closed_trades: AppendLog<ClosedTrade>,
    pub closed_trades_stats: Vec<(Decimal, Decimal, Decimal, bool)>, // (pnl, return_pct, bars, is_win)

    // Aggregate stats
    pub total_pnl: Decimal,
    pub total_commission: Decimal,
    pub won_count: usize,
    pub lost_count: usize,
    pub won_pnl: Decimal,
    pub lost_pnl: Decimal,
    pub max_wins: usize,
    pub max_losses: usize,
    pub current_wins: usize,
    pub current_losses: usize,

    // 运行时统计用的增量汇总；放在末尾并带 default，旧快照仍可反序列化
    #[serde(default)]
    pub sum_closed_pnl: Decimal,
    #[serde(default)]
    pub largest_win: Decimal,
    #[serde(default)]
    pub largest_loss: Decimal,

    /// 持仓批次(`long_inventory` / `short_inventory`)的修订号: 成交、拆股改动批次
    /// 后换新值。按批次算出的结果(持仓均价、期货浮动盈亏)可凭它判断是否需要
    /// 重算。逐 bar 累计的 MAE / MFE 极值不算改动。不入存档。
    #[serde(skip)]
    inventory_revision: crate::revision::Revision,
}

mod pnl;
mod trade;
