//! `volatility_candle` 指标的 Python 绑定（仅 `python` feature 下编译）。

use crate::indicators::volatility::HeikinAshi;
use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

#[gen_stub_pymethods]
#[pymethods]
impl HeikinAshi {
    #[new]
    pub fn py_new() -> Self {
        Self::new()
    }

    #[pyo3(name = "update")]
    pub fn py_update(
        &mut self,
        open: f64,
        high: f64,
        low: f64,
        close: f64,
    ) -> Option<(f64, f64, f64, f64)> {
        self.update(open, high, low, close)
    }

    #[allow(clippy::type_complexity)]
    #[pyo3(name = "update_many_ohlc")]
    pub fn update_many_ohlc<'py>(
        &mut self,
        py: Python<'py>,
        opens: Vec<f64>,
        highs: Vec<f64>,
        lows: Vec<f64>,
        closes: Vec<f64>,
    ) -> PyResult<(
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    )> {
        let n = opens.len();
        if highs.len() != n || lows.len() != n || closes.len() != n {
            return Err(PyValueError::new_err(
                "opens/highs/lows/closes length mismatch",
            ));
        }
        let mut o = Vec::with_capacity(n);
        let mut h = Vec::with_capacity(n);
        let mut l = Vec::with_capacity(n);
        let mut c = Vec::with_capacity(n);
        for i in 0..n {
            let (ao, ah, al, ac) = self
                .update(opens[i], highs[i], lows[i], closes[i])
                .unwrap_or((f64::NAN, f64::NAN, f64::NAN, f64::NAN));
            o.push(ao);
            h.push(ah);
            l.push(al);
            c.push(ac);
        }
        Ok((
            PyArray1::from_vec(py, o),
            PyArray1::from_vec(py, h),
            PyArray1::from_vec(py, l),
            PyArray1::from_vec(py, c),
        ))
    }

    #[getter]
    pub fn get_value(&self) -> Option<(f64, f64, f64, f64)> {
        self.value()
    }
}
