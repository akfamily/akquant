//! `moving_average_core` 指标的 Python 绑定（仅 `python` feature 下编译）。

use crate::indicators::moving_average::{EMA, SMA, TRIMA, WMA};
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

#[gen_stub_pymethods]
#[pymethods]
impl SMA {
    #[new]
    pub fn py_new(period: usize) -> Self {
        Self::new(period)
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, value: f64) -> Option<f64> {
        self.update(value)
    }

    #[pyo3(name = "update_many")]
    pub fn update_many<'py>(
        &mut self,
        py: Python<'py>,
        values: Vec<f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        let mut out = Vec::with_capacity(values.len());
        for value in values {
            out.push(self.update(value).unwrap_or(f64::NAN));
        }
        PyArray1::from_vec(py, out)
    }

    #[getter]
    pub fn get_value(&self) -> Option<f64> {
        self.value()
    }

    #[getter]
    pub fn get_is_ready(&self) -> bool {
        self.is_ready()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl EMA {
    #[new]
    pub fn py_new(period: usize) -> Self {
        Self::new(period)
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, value: f64) -> Option<f64> {
        self.update(value)
    }

    #[pyo3(name = "update_many")]
    pub fn update_many<'py>(
        &mut self,
        py: Python<'py>,
        values: Vec<f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        let mut out = Vec::with_capacity(values.len());
        for value in values {
            out.push(self.update(value).unwrap_or(f64::NAN));
        }
        PyArray1::from_vec(py, out)
    }

    #[getter]
    pub fn get_value(&self) -> Option<f64> {
        self.value()
    }

    #[getter]
    pub fn get_is_ready(&self) -> bool {
        self.is_ready()
    }

    #[getter]
    pub fn get_period(&self) -> usize {
        self.period()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl WMA {
    #[new]
    pub fn py_new(period: usize) -> Self {
        Self::new(period)
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, value: f64) -> Option<f64> {
        self.update(value)
    }

    #[pyo3(name = "update_many")]
    pub fn update_many<'py>(
        &mut self,
        py: Python<'py>,
        values: Vec<f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        let mut out = Vec::with_capacity(values.len());
        for value in values {
            out.push(self.update(value).unwrap_or(f64::NAN));
        }
        PyArray1::from_vec(py, out)
    }

    #[getter]
    pub fn get_value(&self) -> Option<f64> {
        self.value()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl TRIMA {
    #[new]
    pub fn py_new(period: usize) -> Self {
        Self::new(period)
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, value: f64) -> Option<f64> {
        self.update(value)
    }

    #[pyo3(name = "update_many")]
    pub fn update_many<'py>(
        &mut self,
        py: Python<'py>,
        values: Vec<f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        let mut out = Vec::with_capacity(values.len());
        for value in values {
            out.push(self.update(value).unwrap_or(f64::NAN));
        }
        PyArray1::from_vec(py, out)
    }

    #[getter]
    pub fn get_value(&self) -> Option<f64> {
        self.value()
    }
}
