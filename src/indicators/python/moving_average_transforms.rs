//! `moving_average_transforms` 指标的 Python 绑定（仅 `python` feature 下编译）。

use crate::indicators::moving_average::CLIP;
use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

#[gen_stub_pymethods]
#[pymethods]
impl CLIP {
    #[new]
    pub fn py_new() -> Self {
        Self::new()
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, value: f64, min_value: f64, max_value: f64) -> Option<f64> {
        self.update(value, min_value, max_value)
    }

    #[pyo3(name = "update_many_clip")]
    pub fn update_many_clip<'py>(
        &mut self,
        py: Python<'py>,
        values: Vec<f64>,
        min_values: Vec<f64>,
        max_values: Vec<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if values.len() != min_values.len() || values.len() != max_values.len() {
            return Err(PyValueError::new_err(
                "values/min_values/max_values length mismatch",
            ));
        }
        let mut out = Vec::with_capacity(values.len());
        for (value, (min_value, max_value)) in values
            .into_iter()
            .zip(min_values.into_iter().zip(max_values))
        {
            out.push(self.update(value, min_value, max_value).unwrap_or(f64::NAN));
        }
        Ok(PyArray1::from_vec(py, out))
    }

    #[getter]
    pub fn get_value(&self) -> Option<f64> {
        self.value()
    }
}
