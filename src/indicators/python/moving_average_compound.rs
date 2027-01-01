//! `moving_average_compound` 指标的 Python 绑定（仅 `python` feature 下编译）。

use crate::indicators::moving_average::{APO, DEMA, KAMA, MACD, PPO, T3, TEMA, TRIX};
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

/// 多输出指标 `update_many` 的返回：三条等长的 numpy 数组。
type ThreeArrays<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

#[gen_stub_pymethods]
#[pymethods]
impl MACD {
    #[new]
    pub fn py_new(fast_period: usize, slow_period: usize, signal_period: usize) -> Self {
        Self::new(fast_period, slow_period, signal_period)
    }

    #[pyo3(name = "update")]
    pub fn py_update(&mut self, value: f64) -> Option<(f64, f64, f64)> {
        self.update(value)
    }

    #[pyo3(name = "update_many")]
    pub fn update_many<'py>(&mut self, py: Python<'py>, values: Vec<f64>) -> ThreeArrays<'py> {
        let mut macd = Vec::with_capacity(values.len());
        let mut signal = Vec::with_capacity(values.len());
        let mut hist = Vec::with_capacity(values.len());
        for value in values {
            let out = self.update(value);
            if let Some((m, s, h)) = out {
                macd.push(m);
                signal.push(s);
                hist.push(h);
            } else {
                macd.push(f64::NAN);
                signal.push(f64::NAN);
                hist.push(f64::NAN);
            }
        }
        (
            PyArray1::from_vec(py, macd),
            PyArray1::from_vec(py, signal),
            PyArray1::from_vec(py, hist),
        )
    }

    #[getter]
    pub fn get_value(&self) -> Option<(f64, f64, f64)> {
        self.value()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl DEMA {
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
impl TRIX {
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
impl TEMA {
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
impl KAMA {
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
impl APO {
    #[new]
    pub fn py_new(fast_period: usize, slow_period: usize) -> Self {
        Self::new(fast_period, slow_period)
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
impl PPO {
    #[new]
    pub fn py_new(fast_period: usize, slow_period: usize) -> Self {
        Self::new(fast_period, slow_period)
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
impl T3 {
    #[new]
    pub fn py_new(period: usize, vfactor: f64) -> Self {
        Self::new(period, vfactor)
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
