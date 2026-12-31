#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3_stub_gen::derive::*;
use serde::{Deserialize, Serialize};

#[cfg_attr(feature = "python", gen_stub_pyclass)]
#[cfg_attr(feature = "python", pyclass(from_py_object))]
#[derive(Debug, Clone, Serialize, Deserialize)]
/// 平仓交易记录.
///
/// :ivar symbol: 标的代码
/// :ivar entry_time: 开仓时间戳 (纳秒)
/// :ivar exit_time: 平仓时间戳 (纳秒)
/// :ivar entry_price: 开仓价格
/// :ivar exit_price: 平仓价格
/// :ivar quantity: 交易数量
/// :ivar side: 方向 ("long" 或 "short")
/// :ivar pnl: 毛利 (扣除佣金前)
/// :ivar net_pnl: 净利 (扣除佣金后)
/// :ivar return_pct: 收益率 (如 0.05 表示 5%)
/// :ivar commission: 佣金
/// :ivar duration_bars: 持仓 K 线数
/// :ivar duration: 持仓时长 (纳秒)
/// :ivar mae: 最大不利变动 (MAE)
/// :ivar mfe: 最大有利变动 (MFE)
/// :ivar entry_tag: 开仓订单标签
/// :ivar exit_tag: 平仓订单标签
/// :ivar entry_portfolio_value: 开仓时账户权益
/// :ivar max_drawdown_pct: 交易期间最大回撤 (%)
pub struct ClosedTrade {
    pub symbol: String,
    pub entry_time: i64,
    pub exit_time: i64,
    pub entry_price: f64,
    pub exit_price: f64,
    pub quantity: f64,
    pub side: String, // "long" or "short"
    pub pnl: f64, // Gross PnL (aligned with Backtrader)
    pub net_pnl: f64, // Net PnL (pnl - commission)
    pub return_pct: f64,
    pub commission: f64,
    pub duration_bars: usize,
    pub duration: u64, // Duration in nanoseconds
    pub mae: f64, // Maximum Adverse Excursion
    pub mfe: f64, // Maximum Favorable Excursion
    pub entry_tag: String, // Entry order tag
    pub exit_tag: String, // Exit order tag
    pub entry_portfolio_value: f64, // Portfolio value at entry
    pub max_drawdown_pct: f64, // Max drawdown percentage during trade
}

#[cfg(feature = "python")]
#[gen_stub_pymethods]
#[pymethods]
impl ClosedTrade {
    #[getter]
    pub fn get_symbol(&self) -> String {
        self.symbol.clone()
    }

    #[getter]
    pub fn get_entry_time(&self) -> i64 {
        self.entry_time
    }

    #[getter]
    pub fn get_exit_time(&self) -> i64 {
        self.exit_time
    }

    #[getter]
    pub fn get_entry_price(&self) -> f64 {
        self.entry_price
    }

    #[getter]
    pub fn get_exit_price(&self) -> f64 {
        self.exit_price
    }

    #[getter]
    pub fn get_quantity(&self) -> f64 {
        self.quantity
    }

    #[getter]
    pub fn get_side(&self) -> String {
        self.side.clone()
    }

    #[getter]
    pub fn get_pnl(&self) -> f64 {
        self.pnl
    }

    #[getter]
    pub fn get_net_pnl(&self) -> f64 {
        self.net_pnl
    }

    #[getter]
    pub fn get_return_pct(&self) -> f64 {
        self.return_pct
    }

    #[getter]
    pub fn get_commission(&self) -> f64 {
        self.commission
    }

    #[getter]
    pub fn get_duration_bars(&self) -> usize {
        self.duration_bars
    }

    #[getter]
    pub fn get_duration(&self) -> u64 {
        self.duration
    }

    #[getter]
    pub fn get_mae(&self) -> f64 {
        self.mae
    }

    #[getter]
    pub fn get_mfe(&self) -> f64 {
        self.mfe
    }

    #[getter]
    pub fn get_entry_tag(&self) -> String {
        self.entry_tag.clone()
    }

    #[getter]
    pub fn get_exit_tag(&self) -> String {
        self.exit_tag.clone()
    }

    #[getter]
    pub fn get_entry_portfolio_value(&self) -> f64 {
        self.entry_portfolio_value
    }

    #[getter]
    pub fn get_max_drawdown_pct(&self) -> f64 {
        self.max_drawdown_pct
    }

    pub fn __repr__(&self) -> String {
        format!("{:?}", self)
    }
}

#[cfg_attr(feature = "python", gen_stub_pyclass)]
#[cfg_attr(feature = "python", pyclass(from_py_object))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiquidationAudit {
    pub timestamp: i64,
    pub date: String,
    pub daily_interest: f64,
    pub liquidated_count: usize,
    pub liquidated_symbols: Vec<String>,
    pub priority: String,
}

#[cfg(feature = "python")]
#[gen_stub_pymethods]
#[pymethods]
impl LiquidationAudit {
    #[getter]
    pub fn get_timestamp(&self) -> i64 {
        self.timestamp
    }

    #[getter]
    pub fn get_date(&self) -> String {
        self.date.clone()
    }

    #[getter]
    pub fn get_daily_interest(&self) -> f64 {
        self.daily_interest
    }

    #[getter]
    pub fn get_liquidated_count(&self) -> usize {
        self.liquidated_count
    }

    #[getter]
    pub fn get_liquidated_symbols(&self) -> Vec<String> {
        self.liquidated_symbols.clone()
    }

    #[getter]
    pub fn get_priority(&self) -> String {
        self.priority.clone()
    }

    pub fn __repr__(&self) -> String {
        format!("{:?}", self)
    }
}

#[cfg_attr(feature = "python", gen_stub_pyclass)]
#[cfg_attr(feature = "python", pyclass(from_py_object))]
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
/// 绩效指标.
///
/// :ivar total_return: 总收益 (数值)
/// :ivar annualized_return: 年化收益率
/// :ivar max_drawdown: 最大回撤比率 (小数, 如 0.15 表示 15%)
/// :ivar max_drawdown_value: 最大回撤金额
/// :ivar max_drawdown_pct: 最大回撤百分比 (如 15.0 表示 15%)
/// :ivar sharpe_ratio: 夏普比率
/// :ivar sortino_ratio: 索提诺比率
/// :ivar calmar_ratio: 卡玛比率
/// :ivar volatility: 年化波动率
/// :ivar ulcer_index: 溃疡指数
/// :ivar upi: 溃疡绩效指数 (UPI)
/// :ivar equity_r2: 权益曲线 R^2 (拟合度)
/// :ivar std_error: 标准误差
/// :ivar win_rate: 胜率 (%)
/// :ivar initial_market_value: 初始市值
/// :ivar end_market_value: 结束市值
/// :ivar total_return_pct: 总收益率 (%)
/// :ivar start_time: 开始时间戳 (纳秒)
/// :ivar end_time: 结束时间戳 (纳秒)
/// :ivar duration: 持续时间 (纳秒)
/// :ivar total_bars: 总 K 线数
/// :ivar exposure_time_pct: 市场暴露时间百分比
/// :ivar var_95: 95% VaR (在风险价值)
/// :ivar var_99: 99% VaR
/// :ivar cvar_95: 95% CVaR (条件在风险价值)
/// :ivar cvar_99: 99% CVaR
pub struct PerformanceMetrics {
    pub total_return: f64,
    pub annualized_return: f64,
    pub max_drawdown: f64,
    pub max_drawdown_value: f64,
    pub max_drawdown_pct: f64, // max_drawdown * 100
    pub sharpe_ratio: f64,
    pub sortino_ratio: f64,
    pub calmar_ratio: f64,
    pub volatility: f64,
    pub ulcer_index: f64,
    pub upi: f64,
    pub equity_r2: f64,
    pub std_error: f64,
    pub win_rate: f64,
    pub initial_market_value: f64,
    pub end_market_value: f64,
    pub total_return_pct: f64,
    pub start_time: i64,
    pub end_time: i64,
    pub duration: u64,
    pub total_bars: usize,

    // New risk metrics
    pub exposure_time_pct: f64,
    pub var_95: f64,
    pub var_99: f64,
    pub cvar_95: f64,
    pub cvar_99: f64,
}

#[cfg(feature = "python")]
#[gen_stub_pymethods]
#[pymethods]
impl PerformanceMetrics {
    #[getter]
    pub fn get_total_return(&self) -> f64 {
        self.total_return
    }

    #[getter]
    pub fn get_annualized_return(&self) -> f64 {
        self.annualized_return
    }

    #[getter]
    pub fn get_max_drawdown(&self) -> f64 {
        self.max_drawdown
    }

    #[getter]
    pub fn get_max_drawdown_value(&self) -> f64 {
        self.max_drawdown_value
    }

    #[getter]
    pub fn get_max_drawdown_pct(&self) -> f64 {
        self.max_drawdown_pct
    }

    #[getter]
    pub fn get_sharpe_ratio(&self) -> f64 {
        self.sharpe_ratio
    }

    #[getter]
    pub fn get_sortino_ratio(&self) -> f64 {
        self.sortino_ratio
    }

    #[getter]
    pub fn get_calmar_ratio(&self) -> f64 {
        self.calmar_ratio
    }

    #[getter]
    pub fn get_volatility(&self) -> f64 {
        self.volatility
    }

    #[getter]
    pub fn get_ulcer_index(&self) -> f64 {
        self.ulcer_index
    }

    #[getter]
    pub fn get_upi(&self) -> f64 {
        self.upi
    }

    #[getter]
    pub fn get_equity_r2(&self) -> f64 {
        self.equity_r2
    }

    #[getter]
    pub fn get_std_error(&self) -> f64 {
        self.std_error
    }

    #[getter]
    pub fn get_win_rate(&self) -> f64 {
        self.win_rate
    }

    #[getter]
    pub fn get_initial_market_value(&self) -> f64 {
        self.initial_market_value
    }

    #[getter]
    pub fn get_end_market_value(&self) -> f64 {
        self.end_market_value
    }

    #[getter]
    pub fn get_total_return_pct(&self) -> f64 {
        self.total_return_pct
    }

    #[getter]
    pub fn get_start_time(&self) -> i64 {
        self.start_time
    }

    #[getter]
    pub fn get_end_time(&self) -> i64 {
        self.end_time
    }

    #[getter]
    pub fn get_duration(&self) -> u64 {
        self.duration
    }

    #[getter]
    pub fn get_total_bars(&self) -> usize {
        self.total_bars
    }

    #[getter]
    pub fn get_exposure_time_pct(&self) -> f64 {
        self.exposure_time_pct
    }

    #[getter]
    pub fn get_var_95(&self) -> f64 {
        self.var_95
    }

    #[getter]
    pub fn get_var_99(&self) -> f64 {
        self.var_99
    }

    #[getter]
    pub fn get_cvar_95(&self) -> f64 {
        self.cvar_95
    }

    #[getter]
    pub fn get_cvar_99(&self) -> f64 {
        self.cvar_99
    }

    pub fn __repr__(&self) -> String {
        format!("{:?}", self)
    }

    pub fn __getitem__(&self, py: Python, key: &str) -> PyResult<Py<PyAny>> {
        let v = match key {
            "total_return" => self
                .total_return
                .into_pyobject(py)
                .unwrap()
                .into_any()
                .unbind(),
            "annualized_return" => self
                .annualized_return
                .into_pyobject(py)
                .unwrap()
                .into_any()
                .unbind(),
            "max_drawdown" => self
                .max_drawdown
                .into_pyobject(py)
                .unwrap()
                .into_any()
                .unbind(),
            "max_drawdown_value" => self
                .max_drawdown_value
                .into_pyobject(py)
                .unwrap()
                .into_any()
                .unbind(),
            "max_drawdown_pct" => self
                .max_drawdown_pct
                .into_pyobject(py)
                .unwrap()
                .into_any()
                .unbind(),
            "sharpe_ratio" => self
                .sharpe_ratio
                .into_pyobject(py)
                .unwrap()
                .into_any()
                .unbind(),
            "sortino_ratio" => self
                .sortino_ratio
                .into_pyobject(py)
                .unwrap()
                .into_any()
                .unbind(),
            "calmar_ratio" => self
                .calmar_ratio
                .into_pyobject(py)
                .unwrap()
                .into_any()
                .unbind(),
            "volatility" => self
                .volatility
                .into_pyobject(py)
                .unwrap()
                .into_any()
                .unbind(),
            "ulcer_index" => self
                .ulcer_index
                .into_pyobject(py)
                .unwrap()
                .into_any()
                .unbind(),
            "upi" => self.upi.into_pyobject(py).unwrap().into_any().unbind(),
            "equity_r2" => self
                .equity_r2
                .into_pyobject(py)
                .unwrap()
                .into_any()
                .unbind(),
            "std_error" => self
                .std_error
                .into_pyobject(py)
                .unwrap()
                .into_any()
                .unbind(),
            "win_rate" => self.win_rate.into_pyobject(py).unwrap().into_any().unbind(),
            "initial_market_value" => self
                .initial_market_value
                .into_pyobject(py)
                .unwrap()
                .into_any()
                .unbind(),
            "end_market_value" => self
                .end_market_value
                .into_pyobject(py)
                .unwrap()
                .into_any()
                .unbind(),
            "total_return_pct" => self
                .total_return_pct
                .into_pyobject(py)
                .unwrap()
                .into_any()
                .unbind(),
            "start_time" => self
                .start_time
                .into_pyobject(py)
                .unwrap()
                .into_any()
                .unbind(),
            "end_time" => self.end_time.into_pyobject(py).unwrap().into_any().unbind(),
            "duration" => self.duration.into_pyobject(py).unwrap().into_any().unbind(),
            "total_bars" => self
                .total_bars
                .into_pyobject(py)
                .unwrap()
                .into_any()
                .unbind(),
            "exposure_time_pct" => self
                .exposure_time_pct
                .into_pyobject(py)
                .unwrap()
                .into_any()
                .unbind(),
            "var_95" => self.var_95.into_pyobject(py).unwrap().into_any().unbind(),
            "var_99" => self.var_99.into_pyobject(py).unwrap().into_any().unbind(),
            "cvar_95" => self.cvar_95.into_pyobject(py).unwrap().into_any().unbind(),
            "cvar_99" => self.cvar_99.into_pyobject(py).unwrap().into_any().unbind(),
            _ => {
                return Err(pyo3::exceptions::PyKeyError::new_err(format!(
                    "Key '{}' not found",
                    key
                )));
            }
        };
        Ok(v)
    }
}

#[cfg_attr(feature = "python", gen_stub_pyclass)]
#[cfg_attr(feature = "python", pyclass(from_py_object))]
#[derive(Debug, Clone, Serialize, Deserialize)]
/// 交易盈亏统计 (FIFO).
///
/// :ivar gross_pnl: 总毛利 (扣除佣金前)
/// :ivar net_pnl: 总净利 (扣除佣金后)
/// :ivar total_commission: 总佣金
/// :ivar total_closed_trades: 总平仓交易次数
/// :ivar won_count: 盈利次数
/// :ivar lost_count: 亏损次数
/// :ivar won_pnl: 盈利总额
/// :ivar lost_pnl: 亏损总额
/// :ivar win_rate: 胜率 (%)
/// :ivar loss_rate: 亏损率 (%)
/// :ivar unrealized_pnl: 未实现盈亏
/// :ivar avg_pnl: 平均单笔盈亏
/// :ivar avg_return_pct: 平均单笔收益率 (%)
/// :ivar avg_trade_bars: 平均持仓 K 线数
/// :ivar avg_profit: 平均单笔盈利
/// :ivar avg_profit_pct: 平均单笔盈利百分比
/// :ivar avg_winning_trade_bars: 平均盈利交易持仓 K 线数
/// :ivar avg_loss: 平均单笔亏损
/// :ivar avg_loss_pct: 平均单笔亏损百分比
/// :ivar avg_losing_trade_bars: 平均亏损交易持仓 K 线数
/// :ivar largest_win: 最大单笔盈利
/// :ivar largest_win_pct: 最大单笔盈利百分比
/// :ivar largest_win_bars: 最大单笔盈利持仓 K 线数
/// :ivar largest_loss: 最大单笔亏损
/// :ivar largest_loss_pct: 最大单笔亏损百分比
/// :ivar largest_loss_bars: 最大单笔亏损持仓 K 线数
/// :ivar max_wins: 最大连胜次数
/// :ivar max_losses: 最大连败次数
/// :ivar profit_factor: 盈亏比
/// :ivar total_profit: 总盈利 (同 won_pnl)
/// :ivar total_loss: 总亏损 (同 lost_pnl)
/// :ivar sqn: 系统质量数 (System Quality Number)
/// :ivar kelly_criterion: 凯利公式比例
pub struct TradePnL {
    pub gross_pnl: f64,
    pub net_pnl: f64,
    pub total_commission: f64,
    pub total_closed_trades: usize,
    pub won_count: usize,
    pub lost_count: usize,
    pub won_pnl: f64,
    pub lost_pnl: f64,
    pub win_rate: f64,
    pub loss_rate: f64,
    pub unrealized_pnl: f64,

    // New fields
    pub avg_pnl: f64,
    pub avg_return_pct: f64,
    pub avg_trade_bars: f64,
    pub avg_profit: f64,
    pub avg_profit_pct: f64,
    pub avg_winning_trade_bars: f64,
    pub avg_loss: f64,
    pub avg_loss_pct: f64,
    pub avg_losing_trade_bars: f64,
    pub largest_win: f64,
    pub largest_win_pct: f64,
    pub largest_win_bars: f64,
    pub largest_loss: f64,
    pub largest_loss_pct: f64,
    pub largest_loss_bars: f64,
    pub max_wins: usize,
    pub max_losses: usize,
    pub profit_factor: f64,
    pub total_profit: f64, // Same as won_pnl
    pub total_loss: f64, // Same as lost_pnl
    pub sqn: f64,
    pub kelly_criterion: f64,
}

#[cfg(feature = "python")]
#[gen_stub_pymethods]
#[pymethods]
impl TradePnL {
    #[getter]
    pub fn get_gross_pnl(&self) -> f64 {
        self.gross_pnl
    }

    #[getter]
    pub fn get_net_pnl(&self) -> f64 {
        self.net_pnl
    }

    #[getter]
    pub fn get_total_commission(&self) -> f64 {
        self.total_commission
    }

    #[getter]
    pub fn get_total_closed_trades(&self) -> usize {
        self.total_closed_trades
    }

    #[getter]
    pub fn get_won_count(&self) -> usize {
        self.won_count
    }

    #[getter]
    pub fn get_lost_count(&self) -> usize {
        self.lost_count
    }

    #[getter]
    pub fn get_won_pnl(&self) -> f64 {
        self.won_pnl
    }

    #[getter]
    pub fn get_lost_pnl(&self) -> f64 {
        self.lost_pnl
    }

    #[getter]
    pub fn get_win_rate(&self) -> f64 {
        self.win_rate
    }

    #[getter]
    pub fn get_loss_rate(&self) -> f64 {
        self.loss_rate
    }

    #[getter]
    pub fn get_unrealized_pnl(&self) -> f64 {
        self.unrealized_pnl
    }

    #[getter]
    pub fn get_avg_pnl(&self) -> f64 {
        self.avg_pnl
    }

    #[getter]
    pub fn get_avg_return_pct(&self) -> f64 {
        self.avg_return_pct
    }

    #[getter]
    pub fn get_avg_trade_bars(&self) -> f64 {
        self.avg_trade_bars
    }

    #[getter]
    pub fn get_avg_profit(&self) -> f64 {
        self.avg_profit
    }

    #[getter]
    pub fn get_avg_profit_pct(&self) -> f64 {
        self.avg_profit_pct
    }

    #[getter]
    pub fn get_avg_winning_trade_bars(&self) -> f64 {
        self.avg_winning_trade_bars
    }

    #[getter]
    pub fn get_avg_loss(&self) -> f64 {
        self.avg_loss
    }

    #[getter]
    pub fn get_avg_loss_pct(&self) -> f64 {
        self.avg_loss_pct
    }

    #[getter]
    pub fn get_avg_losing_trade_bars(&self) -> f64 {
        self.avg_losing_trade_bars
    }

    #[getter]
    pub fn get_largest_win(&self) -> f64 {
        self.largest_win
    }

    #[getter]
    pub fn get_largest_win_pct(&self) -> f64 {
        self.largest_win_pct
    }

    #[getter]
    pub fn get_largest_win_bars(&self) -> f64 {
        self.largest_win_bars
    }

    #[getter]
    pub fn get_largest_loss(&self) -> f64 {
        self.largest_loss
    }

    #[getter]
    pub fn get_largest_loss_pct(&self) -> f64 {
        self.largest_loss_pct
    }

    #[getter]
    pub fn get_largest_loss_bars(&self) -> f64 {
        self.largest_loss_bars
    }

    #[getter]
    pub fn get_max_wins(&self) -> usize {
        self.max_wins
    }

    #[getter]
    pub fn get_max_losses(&self) -> usize {
        self.max_losses
    }

    #[getter]
    pub fn get_profit_factor(&self) -> f64 {
        self.profit_factor
    }

    #[getter]
    pub fn get_total_profit(&self) -> f64 {
        self.total_profit
    }

    #[getter]
    pub fn get_total_loss(&self) -> f64 {
        self.total_loss
    }

    #[getter]
    pub fn get_sqn(&self) -> f64 {
        self.sqn
    }

    #[getter]
    pub fn get_kelly_criterion(&self) -> f64 {
        self.kelly_criterion
    }

    pub fn __repr__(&self) -> String {
        format!("{:?}", self)
    }
}

#[cfg_attr(feature = "python", gen_stub_pyclass)]
#[cfg_attr(feature = "python", pyclass(from_py_object))]
#[derive(Debug, Clone, Serialize, Deserialize)]
/// 每日持仓快照.
///
/// :ivar symbol: 标的代码
/// :ivar quantity: 持仓数量
/// :ivar entry_price: 开仓均价
/// :ivar long_shares: 多头持仓数量
/// :ivar short_shares: 空头持仓数量
/// :ivar close: 收盘价
/// :ivar equity: 账户权益
/// :ivar market_value: 市值
/// :ivar margin: 保证金
/// :ivar unrealized_pnl: 未实现盈亏
pub struct PositionSnapshot {
    pub symbol: String,
    pub quantity: f64,
    pub entry_price: f64,
    pub long_shares: f64,
    pub short_shares: f64,
    pub close: f64,
    pub equity: f64,
    pub market_value: f64,
    pub margin: f64,
    pub unrealized_pnl: f64,
}

#[cfg(feature = "python")]
#[gen_stub_pymethods]
#[pymethods]
impl PositionSnapshot {
    #[getter]
    pub fn get_symbol(&self) -> String {
        self.symbol.clone()
    }

    #[getter]
    pub fn get_quantity(&self) -> f64 {
        self.quantity
    }

    #[getter]
    pub fn get_entry_price(&self) -> f64 {
        self.entry_price
    }

    #[getter]
    pub fn get_long_shares(&self) -> f64 {
        self.long_shares
    }

    #[getter]
    pub fn get_short_shares(&self) -> f64 {
        self.short_shares
    }

    #[getter]
    pub fn get_close(&self) -> f64 {
        self.close
    }

    #[getter]
    pub fn get_equity(&self) -> f64 {
        self.equity
    }

    #[getter]
    pub fn get_market_value(&self) -> f64 {
        self.market_value
    }

    #[getter]
    pub fn get_margin(&self) -> f64 {
        self.margin
    }

    #[getter]
    pub fn get_unrealized_pnl(&self) -> f64 {
        self.unrealized_pnl
    }

    pub fn __repr__(&self) -> String {
        format!("{:?}", self)
    }
}
