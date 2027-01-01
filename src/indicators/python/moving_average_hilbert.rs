//! `moving_average_hilbert` 指标的 Python 绑定（仅 `python` feature 下编译）。

use crate::indicators::moving_average::{HT_TRENDLINE, MAMA};
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

#[gen_stub_pymethods]
#[pymethods]
impl MAMA {
    #[new]
    pub fn py_new(fast_limit: f64, slow_limit: f64) -> Self {
        Self::new(fast_limit, slow_limit)
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, value: f64) -> Option<(f64, f64)> {
        self.update(value)
    }

    #[pyo3(name = "update_many_pair")]
    pub fn update_many_pair<'py>(
        &mut self,
        py: Python<'py>,
        values: Vec<f64>,
    ) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
        let mut first = Vec::with_capacity(values.len());
        let mut second = Vec::with_capacity(values.len());
        for value in values {
            if let Some((f, s)) = self.update(value) {
                first.push(f);
                second.push(s);
            } else {
                first.push(f64::NAN);
                second.push(f64::NAN);
            }
        }
        (
            PyArray1::from_vec(py, first),
            PyArray1::from_vec(py, second),
        )
    }

    #[getter]
    pub fn get_value(&self) -> Option<(f64, f64)> {
        self.value()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl HT_TRENDLINE {
    #[new]
    pub fn py_new() -> Self {
        Self::new()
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
