//! `volatility_price` 指标的 Python 绑定（仅 `python` feature 下编译）。

use crate::indicators::volatility::{AVGPRICE, MEDPRICE, MIDPRICE, TYPPRICE, WCLPRICE};
use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

#[gen_stub_pymethods]
#[pymethods]
impl MEDPRICE {
    #[new]
    pub fn py_new() -> Self {
        Self::new()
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
impl TYPPRICE {
    #[new]
    pub fn py_new() -> Self {
        Self::new()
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

#[gen_stub_pymethods]
#[pymethods]
impl WCLPRICE {
    #[new]
    pub fn py_new() -> Self {
        Self::new()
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

#[gen_stub_pymethods]
#[pymethods]
impl AVGPRICE {
    #[new]
    pub fn py_new() -> Self {
        Self::new()
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, open: f64, high: f64, low: f64, close: f64) -> Option<f64> {
        self.update(open, high, low, close)
    }

    #[pyo3(name = "update_many_ohlc")]
    pub fn update_many_ohlc<'py>(
        &mut self,
        py: Python<'py>,
        opens: Vec<f64>,
        highs: Vec<f64>,
        lows: Vec<f64>,
        closes: Vec<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if opens.len() != highs.len() || opens.len() != lows.len() || opens.len() != closes.len() {
            return Err(PyValueError::new_err(
                "opens/highs/lows/closes length mismatch",
            ));
        }
        let mut out = Vec::with_capacity(opens.len());
        for ((open, high), (low, close)) in opens
            .into_iter()
            .zip(highs)
            .zip(lows.into_iter().zip(closes))
        {
            out.push(self.update(open, high, low, close).unwrap_or(f64::NAN));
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
impl MIDPRICE {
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
