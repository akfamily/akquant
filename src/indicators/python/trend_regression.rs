//! `trend_regression` 指标的 Python 绑定（仅 `python` feature 下编译）。

use crate::indicators::trend::{
    BETA, CORREL, COVAR, LINEARREG, LINEARREG_ANGLE, LINEARREG_INTERCEPT, LINEARREG_R2,
    LINEARREG_SLOPE, TSF,
};
use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

#[gen_stub_pymethods]
#[pymethods]
impl LINEARREG {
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
impl LINEARREG_SLOPE {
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
impl LINEARREG_INTERCEPT {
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
impl LINEARREG_ANGLE {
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
impl TSF {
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
impl CORREL {
    #[new]
    pub fn py_new(period: usize) -> Self {
        Self::new(period)
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, x: f64, y: f64) -> Option<f64> {
        self.update(x, y)
    }

    #[pyo3(name = "update_many_dual")]
    pub fn update_many_dual<'py>(
        &mut self,
        py: Python<'py>,
        xs: Vec<f64>,
        ys: Vec<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if xs.len() != ys.len() {
            return Err(PyValueError::new_err("xs/ys length mismatch"));
        }
        let mut out = Vec::with_capacity(xs.len());
        for (x, y) in xs.into_iter().zip(ys) {
            out.push(self.update(x, y).unwrap_or(f64::NAN));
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
impl BETA {
    #[new]
    pub fn py_new(period: usize) -> Self {
        Self::new(period)
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, x: f64, y: f64) -> Option<f64> {
        self.update(x, y)
    }

    #[pyo3(name = "update_many_dual")]
    pub fn update_many_dual<'py>(
        &mut self,
        py: Python<'py>,
        xs: Vec<f64>,
        ys: Vec<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if xs.len() != ys.len() {
            return Err(PyValueError::new_err("xs/ys length mismatch"));
        }
        let mut out = Vec::with_capacity(xs.len());
        for (x, y) in xs.into_iter().zip(ys) {
            out.push(self.update(x, y).unwrap_or(f64::NAN));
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
impl COVAR {
    #[new]
    pub fn py_new(period: usize) -> Self {
        Self::new(period)
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, x: f64, y: f64) -> Option<f64> {
        self.update(x, y)
    }

    #[pyo3(name = "update_many_dual")]
    pub fn update_many_dual<'py>(
        &mut self,
        py: Python<'py>,
        xs: Vec<f64>,
        ys: Vec<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if xs.len() != ys.len() {
            return Err(PyValueError::new_err("xs/ys length mismatch"));
        }
        let mut out = Vec::with_capacity(xs.len());
        for (x, y) in xs.into_iter().zip(ys) {
            out.push(self.update(x, y).unwrap_or(f64::NAN));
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
impl LINEARREG_R2 {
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
