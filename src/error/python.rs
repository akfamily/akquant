use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use super::AkQuantError;

impl From<AkQuantError> for PyErr {
    fn from(err: AkQuantError) -> PyErr {
        match err {
            AkQuantError::DataError(msg) => PyValueError::new_err(msg),
            AkQuantError::OrderError(msg) => PyRuntimeError::new_err(msg),
            AkQuantError::ConfigError(msg) => PyValueError::new_err(msg),
            AkQuantError::MarketError(msg) => PyRuntimeError::new_err(msg),
            AkQuantError::ExecutionError(msg) => PyRuntimeError::new_err(msg),
            AkQuantError::IoError(e) => PyIOError::new_err(e.to_string()),
            AkQuantError::CsvError(e) => PyValueError::new_err(e.to_string()),
            AkQuantError::PythonError(e) => e,
            AkQuantError::Unknown(msg) => PyRuntimeError::new_err(msg),
        }
    }
}
