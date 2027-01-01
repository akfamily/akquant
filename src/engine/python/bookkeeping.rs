//! 策略逐 bar 簿记状态（持仓 bar 计数、上一根持仓方向、per-symbol warmup 计数、
//! 全局 bar 计数）。
//!
//! 这些状态此前是 Python 侧 `Strategy` 上的三个 `defaultdict` 与一个 `int`
//! （见 `python/akquant/strategy/state.py`），每根 bar 都要在 `on_bar_event`
//! 里做多次 dict 查找/赋值与属性读写。状态搬到 Rust 后，热路径每根 bar 只需
//! 两次方法调用（`update_holding_bars`、`count_bar`）；Python 侧通过
//! `Strategy._hold_bars` / `_last_position_signs` / `_symbol_bar_counts`
//! 只读快照属性与 `_bar_count` 读写属性保持原有可见语义。
//!
//! 语义与旧 Python 实现逐项一致：
//! - 持仓为 0 时 `hold_bars[symbol] = 0`、方向记 0.0；
//! - 持仓非 0 时方向取 `np.sign(position)` 的等价（正 1、负 -1、NaN 保持 NaN），
//!   与上一根方向不同（含首次出现、NaN）记 1，相同则 +1；
//! - `symbol_bar_counts` 缺键视为 0；`bar_count` 是跨 symbol 的全局计数。

use std::collections::HashMap;

use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

/// 策略逐 bar 簿记状态（内部使用，Python 名 ``_StrategyBookkeeping``）。
#[gen_stub_pyclass]
#[pyclass(module = "akquant.akquant", name = "_StrategyBookkeeping")]
#[derive(Debug, Default, Clone)]
pub struct StrategyBookkeeping {
    hold_bars: HashMap<String, i64>,
    last_position_signs: HashMap<String, f64>,
    symbol_bar_counts: HashMap<String, i64>,
    bar_count: i64,
}

fn bump_count(map: &mut HashMap<String, i64>, symbol: &str) -> i64 {
    if let Some(count) = map.get_mut(symbol) {
        *count += 1;
        *count
    } else {
        map.insert(symbol.to_owned(), 1);
        1
    }
}

fn set_i64(map: &mut HashMap<String, i64>, key: &str, value: i64) {
    if let Some(slot) = map.get_mut(key) {
        *slot = value;
    } else {
        map.insert(key.to_owned(), value);
    }
}

fn set_f64(map: &mut HashMap<String, f64>, key: &str, value: f64) {
    if let Some(slot) = map.get_mut(key) {
        *slot = value;
    } else {
        map.insert(key.to_owned(), value);
    }
}

/// 与 `np.sign(position)` 等价的符号：正 1、负 -1、NaN 保持 NaN、其余 0。
fn position_sign(position: f64) -> f64 {
    if position.is_nan() {
        f64::NAN
    } else if position > 0.0 {
        1.0
    } else if position < 0.0 {
        -1.0
    } else {
        0.0
    }
}

impl StrategyBookkeeping {
    /// 新建空簿记。
    pub fn new() -> Self {
        Self::default()
    }

    /// 按本根 bar 的持仓更新该标的的持仓 bar 数与方向。
    pub fn update_holding_bars(&mut self, symbol: &str, position: f64) {
        if position == 0.0 {
            set_i64(&mut self.hold_bars, symbol, 0);
            set_f64(&mut self.last_position_signs, symbol, 0.0);
            return;
        }
        let current_sign = position_sign(position);
        let prev_sign = self.last_position_signs.get(symbol).copied().unwrap_or(0.0);
        let hold = self.hold_bars.get(symbol).copied().unwrap_or(0);
        let next_hold = if current_sign != prev_sign {
            1
        } else {
            hold + 1
        };
        set_i64(&mut self.hold_bars, symbol, next_hold);
        set_f64(&mut self.last_position_signs, symbol, current_sign);
    }

    /// 该标的当前连续持仓 bar 数；缺键返回 0。
    pub fn holding_bars(&self, symbol: &str) -> i64 {
        self.hold_bars.get(symbol).copied().unwrap_or(0)
    }

    /// 记一根 bar：全局计数 +1，并（按需）推进该标的 warmup 计数；返回该标的最新计数。
    pub fn count_bar(&mut self, symbol: &str, count_for_symbol: bool) -> i64 {
        self.bar_count += 1;
        if count_for_symbol {
            return bump_count(&mut self.symbol_bar_counts, symbol);
        }
        if let Some(count) = self.symbol_bar_counts.get(symbol) {
            *count
        } else {
            self.symbol_bar_counts.insert(symbol.to_owned(), 0);
            0
        }
    }

    /// 全局 bar 计数 +1。
    pub fn inc_bar_count(&mut self) {
        self.bar_count += 1;
    }

    /// 该标的 warmup 计数 +1 并返回新值（缺键从 0 起）。
    pub fn bump_symbol_bar_count(&mut self, symbol: &str) -> i64 {
        bump_count(&mut self.symbol_bar_counts, symbol)
    }

    /// 该标的 warmup 计数；缺键返回 0。
    pub fn symbol_bar_count(&self, symbol: &str) -> i64 {
        self.symbol_bar_counts.get(symbol).copied().unwrap_or(0)
    }

    /// 该标的是否已有 warmup 计数条目。
    pub fn has_symbol_bar_count(&self, symbol: &str) -> bool {
        self.symbol_bar_counts.contains_key(symbol)
    }

    /// 直接设置该标的 warmup 计数。
    pub fn set_symbol_bar_count(&mut self, symbol: &str, count: i64) {
        set_i64(&mut self.symbol_bar_counts, symbol, count);
    }

    /// 全局 bar 计数。
    pub fn bar_count_value(&self) -> i64 {
        self.bar_count
    }

    /// 设置全局 bar 计数。
    pub fn assign_bar_count(&mut self, value: i64) {
        self.bar_count = value;
    }

    /// 持仓 bar 计数的快照副本。
    pub fn hold_bars_snapshot(&self) -> HashMap<String, i64> {
        self.hold_bars.clone()
    }

    /// 上一根持仓方向的快照副本。
    pub fn last_position_signs_snapshot(&self) -> HashMap<String, f64> {
        self.last_position_signs.clone()
    }

    /// per-symbol warmup 计数的快照副本。
    pub fn symbol_bar_counts_snapshot(&self) -> HashMap<String, i64> {
        self.symbol_bar_counts.clone()
    }

    /// 从快照重建簿记（`None` 即空表）。
    pub fn restore(
        hold_bars: Option<HashMap<String, i64>>,
        last_position_signs: Option<HashMap<String, f64>>,
        symbol_bar_counts: Option<HashMap<String, i64>>,
        bar_count: i64,
    ) -> Self {
        Self {
            hold_bars: hold_bars.unwrap_or_default(),
            last_position_signs: last_position_signs.unwrap_or_default(),
            symbol_bar_counts: symbol_bar_counts.unwrap_or_default(),
            bar_count,
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl StrategyBookkeeping {
    #[new]
    fn py_new() -> Self {
        Self::new()
    }

    /// 按本根 bar 的持仓更新该标的的持仓 bar 数与方向。
    #[pyo3(name = "update_holding_bars")]
    fn py_update_holding_bars(&mut self, symbol: &str, position: f64) {
        self.update_holding_bars(symbol, position);
    }

    /// 该标的当前连续持仓 bar 数；缺键返回 0。
    #[pyo3(name = "holding_bars")]
    fn py_holding_bars(&self, symbol: &str) -> i64 {
        self.holding_bars(symbol)
    }

    /// 记一根 bar：全局计数 +1，并按需推进该标的 warmup 计数；返回该标的最新计数。
    #[pyo3(name = "count_bar")]
    fn py_count_bar(&mut self, symbol: &str, count_for_symbol: bool) -> i64 {
        self.count_bar(symbol, count_for_symbol)
    }

    /// 全局 bar 计数 +1。
    #[pyo3(name = "inc_bar_count")]
    fn py_inc_bar_count(&mut self) {
        self.inc_bar_count();
    }

    /// 该标的 warmup 计数 +1 并返回新值（缺键从 0 起）。
    #[pyo3(name = "bump_symbol_bar_count")]
    fn py_bump_symbol_bar_count(&mut self, symbol: &str) -> i64 {
        self.bump_symbol_bar_count(symbol)
    }

    /// 该标的 warmup 计数；缺键返回 0。
    #[pyo3(name = "symbol_bar_count")]
    fn py_symbol_bar_count(&self, symbol: &str) -> i64 {
        self.symbol_bar_count(symbol)
    }

    /// 该标的是否已有 warmup 计数条目。
    #[pyo3(name = "has_symbol_bar_count")]
    fn py_has_symbol_bar_count(&self, symbol: &str) -> bool {
        self.has_symbol_bar_count(symbol)
    }

    /// 直接设置该标的 warmup 计数。
    #[pyo3(name = "set_symbol_bar_count")]
    fn py_set_symbol_bar_count(&mut self, symbol: &str, count: i64) {
        self.set_symbol_bar_count(symbol, count);
    }

    /// 全局 bar 事件计数。
    #[getter]
    fn get_bar_count(&self) -> i64 {
        self.bar_count_value()
    }

    /// 设置全局 bar 事件计数。
    #[setter]
    fn set_bar_count(&mut self, value: i64) {
        self.assign_bar_count(value);
    }

    /// 持仓 bar 计数的快照副本（dict[str, int]）。
    #[pyo3(name = "hold_bars_snapshot")]
    fn py_hold_bars_snapshot(&self) -> HashMap<String, i64> {
        self.hold_bars_snapshot()
    }

    /// 上一根持仓方向的快照副本（dict[str, float]）。
    #[pyo3(name = "last_position_signs_snapshot")]
    fn py_last_position_signs_snapshot(&self) -> HashMap<String, f64> {
        self.last_position_signs_snapshot()
    }

    /// per-symbol warmup 计数的快照副本（dict[str, int]）。
    #[pyo3(name = "symbol_bar_counts_snapshot")]
    fn py_symbol_bar_counts_snapshot(&self) -> HashMap<String, i64> {
        self.symbol_bar_counts_snapshot()
    }

    /// 从快照重建簿记（缺省值即空簿记）。
    #[staticmethod]
    #[pyo3(signature = (hold_bars=None, last_position_signs=None, symbol_bar_counts=None, bar_count=0))]
    fn from_snapshot(
        hold_bars: Option<HashMap<String, i64>>,
        last_position_signs: Option<HashMap<String, f64>>,
        symbol_bar_counts: Option<HashMap<String, i64>>,
        bar_count: i64,
    ) -> Self {
        Self::restore(hold_bars, last_position_signs, symbol_bar_counts, bar_count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holding_bars_increments_and_resets_on_flat() {
        let mut bk = StrategyBookkeeping::new();
        assert_eq!(bk.holding_bars("A"), 0);
        bk.update_holding_bars("A", 0.0);
        assert_eq!(bk.holding_bars("A"), 0);
        bk.update_holding_bars("A", 100.0);
        assert_eq!(bk.holding_bars("A"), 1);
        bk.update_holding_bars("A", 100.0);
        assert_eq!(bk.holding_bars("A"), 2);
        bk.update_holding_bars("A", 0.0);
        assert_eq!(bk.holding_bars("A"), 0);
        assert_eq!(bk.last_position_signs.get("A").copied(), Some(0.0));
        bk.update_holding_bars("A", 100.0);
        assert_eq!(bk.holding_bars("A"), 1);
    }

    #[test]
    fn holding_bars_flip_resets_to_one() {
        let mut bk = StrategyBookkeeping::new();
        bk.update_holding_bars("A", 100.0);
        bk.update_holding_bars("A", 100.0);
        assert_eq!(bk.holding_bars("A"), 2);
        bk.update_holding_bars("A", -100.0);
        assert_eq!(bk.holding_bars("A"), 1);
        bk.update_holding_bars("A", -50.0);
        assert_eq!(bk.holding_bars("A"), 2);
        bk.update_holding_bars("A", 100.0);
        assert_eq!(bk.holding_bars("A"), 1);
    }

    #[test]
    fn holding_bars_nan_counts_as_sign_change_each_bar() {
        let mut bk = StrategyBookkeeping::new();
        bk.update_holding_bars("A", 100.0);
        bk.update_holding_bars("A", 100.0);
        bk.update_holding_bars("A", f64::NAN);
        assert_eq!(bk.holding_bars("A"), 1);
        bk.update_holding_bars("A", f64::NAN);
        assert_eq!(bk.holding_bars("A"), 1);
        assert!(
            bk.last_position_signs
                .get("A")
                .copied()
                .unwrap_or(0.0)
                .is_nan()
        );
    }

    #[test]
    fn holding_bars_negative_zero_is_flat() {
        let mut bk = StrategyBookkeeping::new();
        bk.update_holding_bars("A", 100.0);
        bk.update_holding_bars("A", -0.0);
        assert_eq!(bk.holding_bars("A"), 0);
    }

    #[test]
    fn holding_bars_is_per_symbol() {
        let mut bk = StrategyBookkeeping::new();
        bk.update_holding_bars("A", 100.0);
        bk.update_holding_bars("B", 100.0);
        bk.update_holding_bars("A", 100.0);
        assert_eq!(bk.holding_bars("A"), 2);
        assert_eq!(bk.holding_bars("B"), 1);
        assert_eq!(bk.holding_bars("UNKNOWN"), 0);
    }

    #[test]
    fn count_bar_global_and_per_symbol() {
        let mut bk = StrategyBookkeeping::new();
        assert_eq!(bk.count_bar("A", true), 1);
        assert_eq!(bk.count_bar("B", true), 1);
        assert_eq!(bk.count_bar("A", true), 2);
        assert_eq!(bk.count_bar("A", false), 2);
        assert_eq!(bk.bar_count, 4);
        assert_eq!(bk.count_bar("C", false), 0);
        assert!(bk.has_symbol_bar_count("C"));
        assert!(!bk.has_symbol_bar_count("D"));
    }

    #[test]
    fn mutators_and_snapshot_roundtrip() {
        let mut bk = StrategyBookkeeping::new();
        bk.assign_bar_count(7);
        assert_eq!(bk.bar_count, 7);
        bk.inc_bar_count();
        assert_eq!(bk.bar_count, 8);
        assert_eq!(bk.bump_symbol_bar_count("A"), 1);
        assert_eq!(bk.bump_symbol_bar_count("A"), 2);
        bk.set_symbol_bar_count("A", 10);
        assert_eq!(bk.symbol_bar_count("A"), 10);
        assert_eq!(bk.symbol_bar_count("MISSING"), 0);

        bk.update_holding_bars("A", 100.0);
        let restored = StrategyBookkeeping::restore(
            Some(bk.hold_bars_snapshot()),
            Some(bk.last_position_signs_snapshot()),
            Some(bk.symbol_bar_counts_snapshot()),
            bk.bar_count,
        );
        assert_eq!(restored.holding_bars("A"), 1);
        assert_eq!(restored.symbol_bar_count("A"), 10);
        assert_eq!(restored.bar_count, 8);
        assert_eq!(
            restored.last_position_signs_snapshot(),
            bk.last_position_signs_snapshot()
        );

        let empty = StrategyBookkeeping::restore(None, None, None, 0);
        assert_eq!(empty.bar_count, 0);
        assert_eq!(empty.holding_bars("A"), 0);
        assert_eq!(empty.symbol_bar_count("A"), 0);
        assert!(empty.symbol_bar_counts_snapshot().is_empty());
    }
}
