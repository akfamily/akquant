use thiserror::Error;

#[derive(Error, Debug)]
pub enum AkQuantError {
    #[error("Data error: {0}")]
    DataError(String),

    #[error("Order error: {0}")]
    OrderError(String),

    #[error("Configuration error: {0}")]
    ConfigError(String),

    #[error("Market error: {0}")]
    MarketError(String),

    #[error("Execution error: {0}")]
    ExecutionError(String),

    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),

    #[error("CSV error: {0}")]
    CsvError(#[from] csv::Error),

    #[cfg(feature = "python")]
    #[error("Python error: {0}")]
    PythonError(#[from] pyo3::PyErr),

    #[error("Unknown error: {0}")]
    Unknown(String),
}

#[allow(dead_code)]
pub type Result<T> = std::result::Result<T, AkQuantError>;

#[cfg(feature = "python")]
mod python;
