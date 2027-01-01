//! `trend_oscillators` 指标的 Python 绑定（仅 `python` feature 下编译）。

use crate::indicators::trend::{AROON, AROONOSC, SAR, STOCH, ULTOSC};
use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

/// 双输出指标 `update_many_*` 的返回：两条等长的 numpy 数组。
type TwoArrayResult<'py> = PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)>;

#[gen_stub_pymethods]
#[pymethods]
impl STOCH {
    #[new]
    pub fn py_new(fastk_period: usize, slowk_period: usize, slowd_period: usize) -> Self {
        Self::new(fastk_period, slowk_period, slowd_period)
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, high: f64, low: f64, close: f64) -> Option<(f64, f64)> {
        self.update(high, low, close)
    }

    #[pyo3(name = "update_many_hlc_pair")]
    pub fn update_many_hlc_pair<'py>(
        &mut self,
        py: Python<'py>,
        highs: Vec<f64>,
        lows: Vec<f64>,
        closes: Vec<f64>,
    ) -> TwoArrayResult<'py> {
        if highs.len() != lows.len() || highs.len() != closes.len() {
            return Err(PyValueError::new_err("highs/lows/closes length mismatch"));
        }
        let mut out_first = Vec::with_capacity(highs.len());
        let mut out_second = Vec::with_capacity(highs.len());
        for (high, (low, close)) in highs.into_iter().zip(lows.into_iter().zip(closes)) {
            if let Some((first, second)) = self.update(high, low, close) {
                out_first.push(first);
                out_second.push(second);
            } else {
                out_first.push(f64::NAN);
                out_second.push(f64::NAN);
            }
        }
        Ok((
            PyArray1::from_vec(py, out_first),
            PyArray1::from_vec(py, out_second),
        ))
    }

    #[getter]
    pub fn get_value(&self) -> Option<(f64, f64)> {
        self.value()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl AROON {
    #[new]
    pub fn py_new(period: usize) -> Self {
        Self::new(period)
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, high: f64, low: f64) -> Option<(f64, f64)> {
        self.update(high, low)
    }

    #[pyo3(name = "update_many_hl_pair")]
    pub fn update_many_hl_pair<'py>(
        &mut self,
        py: Python<'py>,
        highs: Vec<f64>,
        lows: Vec<f64>,
    ) -> TwoArrayResult<'py> {
        if highs.len() != lows.len() {
            return Err(PyValueError::new_err("highs/lows length mismatch"));
        }
        let mut first = Vec::with_capacity(highs.len());
        let mut second = Vec::with_capacity(highs.len());
        for (high, low) in highs.into_iter().zip(lows) {
            if let Some((f, s)) = self.update(high, low) {
                first.push(f);
                second.push(s);
            } else {
                first.push(f64::NAN);
                second.push(f64::NAN);
            }
        }
        Ok((
            PyArray1::from_vec(py, first),
            PyArray1::from_vec(py, second),
        ))
    }

    #[getter]
    pub fn get_value(&self) -> Option<(f64, f64)> {
        self.value()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl AROONOSC {
    #[new]
    pub fn py_new(period: usize) -> Self {
        Self::new(period)
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, high: f64, low: f64) -> Option<f64> {
        self.update(high, low)
    }

    #[pyo3(name = "update_many_hl")]
    pub fn update_many_hl<'py>(
        &mut self,
        py: Python<'py>,
        highs: Vec<f64>,
        lows: Vec<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if highs.len() != lows.len() {
            return Err(PyValueError::new_err("highs/lows length mismatch"));
        }
        let mut out = Vec::with_capacity(highs.len());
        for (high, low) in highs.into_iter().zip(lows) {
            out.push(self.update(high, low).unwrap_or(f64::NAN));
        }
        Ok(PyArray1::from_vec(py, out))
    }

    #[getter]
    pub fn get_value(&self) -> Option<f64> {
        self.value()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl SAR {
    #[new]
    pub fn py_new(acceleration: f64, maximum: f64) -> Self {
        Self::new(acceleration, maximum)
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, high: f64, low: f64) -> Option<f64> {
        self.update(high, low)
    }

    #[pyo3(name = "update_many_hl")]
    pub fn update_many_hl<'py>(
        &mut self,
        py: Python<'py>,
        highs: Vec<f64>,
        lows: Vec<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if highs.len() != lows.len() {
            return Err(PyValueError::new_err("highs/lows length mismatch"));
        }
        let mut out = Vec::with_capacity(highs.len());
        for (high, low) in highs.into_iter().zip(lows) {
            out.push(self.update(high, low).unwrap_or(f64::NAN));
        }
        Ok(PyArray1::from_vec(py, out))
    }

    #[getter]
    pub fn get_value(&self) -> Option<f64> {
        self.value()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl ULTOSC {
    #[new]
    pub fn py_new(period1: usize, period2: usize, period3: usize) -> Self {
        Self::new(period1, period2, period3)
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, high: f64, low: f64, close: f64) -> Option<f64> {
        self.update(high, low, close)
    }

    #[pyo3(name = "update_many_hlc")]
    pub fn update_many_hlc<'py>(
        &mut self,
        py: Python<'py>,
        highs: Vec<f64>,
        lows: Vec<f64>,
        closes: Vec<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if highs.len() != lows.len() || highs.len() != closes.len() {
            return Err(PyValueError::new_err("highs/lows/closes length mismatch"));
        }
        let mut out = Vec::with_capacity(highs.len());
        for (high, (low, close)) in highs.into_iter().zip(lows.into_iter().zip(closes)) {
            out.push(self.update(high, low, close).unwrap_or(f64::NAN));
        }
        Ok(PyArray1::from_vec(py, out))
    }

    #[getter]
    pub fn get_value(&self) -> Option<f64> {
        self.value()
    }
}
