//! `volume` 指标的 Python 绑定（仅 `python` feature 下编译）。

use crate::indicators::volume::{AD, ADOSC, BOP, MFI, OBV};
use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

#[gen_stub_pymethods]
#[pymethods]
impl OBV {
    #[new]
    pub fn py_new() -> Self {
        Self::new()
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, close: f64, volume: f64) -> Option<f64> {
        self.update(close, volume)
    }

    #[pyo3(name = "update_many_dual")]
    pub fn update_many_dual<'py>(
        &mut self,
        py: Python<'py>,
        closes: Vec<f64>,
        volumes: Vec<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if closes.len() != volumes.len() {
            return Err(PyValueError::new_err("closes/volumes length mismatch"));
        }
        let mut out = Vec::with_capacity(closes.len());
        for (close, volume) in closes.into_iter().zip(volumes) {
            out.push(self.update(close, volume).unwrap_or(f64::NAN));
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
impl MFI {
    #[new]
    pub fn py_new(period: usize) -> Self {
        Self::new(period)
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, high: f64, low: f64, close: f64, volume: f64) -> Option<f64> {
        self.update(high, low, close, volume)
    }

    #[pyo3(name = "update_many_hlcv")]
    pub fn update_many_hlcv<'py>(
        &mut self,
        py: Python<'py>,
        highs: Vec<f64>,
        lows: Vec<f64>,
        closes: Vec<f64>,
        volumes: Vec<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if highs.len() != lows.len() || highs.len() != closes.len() || highs.len() != volumes.len()
        {
            return Err(PyValueError::new_err(
                "highs/lows/closes/volumes length mismatch",
            ));
        }
        let mut out = Vec::with_capacity(highs.len());
        for ((high, low), (close, volume)) in highs
            .into_iter()
            .zip(lows)
            .zip(closes.into_iter().zip(volumes))
        {
            out.push(self.update(high, low, close, volume).unwrap_or(f64::NAN));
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
impl BOP {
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
impl AD {
    #[new]
    pub fn py_new() -> Self {
        Self::new()
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, high: f64, low: f64, close: f64, volume: f64) -> Option<f64> {
        self.update(high, low, close, volume)
    }

    #[pyo3(name = "update_many_hlcv")]
    pub fn update_many_hlcv<'py>(
        &mut self,
        py: Python<'py>,
        highs: Vec<f64>,
        lows: Vec<f64>,
        closes: Vec<f64>,
        volumes: Vec<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if highs.len() != lows.len() || highs.len() != closes.len() || highs.len() != volumes.len()
        {
            return Err(PyValueError::new_err(
                "highs/lows/closes/volumes length mismatch",
            ));
        }
        let mut out = Vec::with_capacity(highs.len());
        for ((high, low), (close, volume)) in highs
            .into_iter()
            .zip(lows)
            .zip(closes.into_iter().zip(volumes))
        {
            out.push(self.update(high, low, close, volume).unwrap_or(f64::NAN));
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
impl ADOSC {
    #[new]
    pub fn py_new(fast_period: usize, slow_period: usize) -> Self {
        Self::new(fast_period, slow_period)
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, high: f64, low: f64, close: f64, volume: f64) -> Option<f64> {
        self.update(high, low, close, volume)
    }

    #[pyo3(name = "update_many_hlcv")]
    pub fn update_many_hlcv<'py>(
        &mut self,
        py: Python<'py>,
        highs: Vec<f64>,
        lows: Vec<f64>,
        closes: Vec<f64>,
        volumes: Vec<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if highs.len() != lows.len() || highs.len() != closes.len() || highs.len() != volumes.len()
        {
            return Err(PyValueError::new_err(
                "highs/lows/closes/volumes length mismatch",
            ));
        }
        let mut out = Vec::with_capacity(highs.len());
        for ((high, low), (close, volume)) in highs
            .into_iter()
            .zip(lows)
            .zip(closes.into_iter().zip(volumes))
        {
            out.push(self.update(high, low, close, volume).unwrap_or(f64::NAN));
        }
        Ok(PyArray1::from_vec(py, out))
    }

    #[getter]
    pub fn get_value(&self) -> Option<f64> {
        self.value()
    }
}
