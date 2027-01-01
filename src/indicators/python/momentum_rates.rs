//! `momentum_rates` 指标的 Python 绑定（仅 `python` feature 下编译）。

use crate::indicators::momentum::{MOM, ROC, ROCP, ROCR, ROCR100};
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

#[gen_stub_pymethods]
#[pymethods]
impl ROC {
    #[new]
    pub fn py_new(period: usize) -> Self {
        Self::new(period)
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, value: f64) -> Option<f64> {
        self.update(value)
    }

    #[pyo3(name = "update_many")]
    pub fn py_update_many<'py>(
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
impl ROCP {
    #[new]
    pub fn py_new(period: usize) -> Self {
        Self::new(period)
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, value: f64) -> Option<f64> {
        self.update(value)
    }

    #[pyo3(name = "update_many")]
    pub fn py_update_many<'py>(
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
impl ROCR {
    #[new]
    pub fn py_new(period: usize) -> Self {
        Self::new(period)
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, value: f64) -> Option<f64> {
        self.update(value)
    }

    #[pyo3(name = "update_many")]
    pub fn py_update_many<'py>(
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
impl ROCR100 {
    #[new]
    pub fn py_new(period: usize) -> Self {
        Self::new(period)
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, value: f64) -> Option<f64> {
        self.update(value)
    }

    #[pyo3(name = "update_many")]
    pub fn py_update_many<'py>(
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
impl MOM {
    #[new]
    pub fn py_new(period: usize) -> Self {
        Self::new(period)
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, value: f64) -> Option<f64> {
        self.update(value)
    }

    #[pyo3(name = "update_many")]
    pub fn py_update_many<'py>(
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
