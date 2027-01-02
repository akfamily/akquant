#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3_stub_gen::derive::*;
use std::collections::VecDeque;

#[cfg_attr(feature = "python", gen_stub_pyclass)]
#[cfg_attr(feature = "python", pyclass(from_py_object))]
#[derive(Debug, Clone)]
pub struct MEDPRICE {
    current_value: Option<f64>,
}

impl MEDPRICE {
    pub fn new() -> Self {
        MEDPRICE {
            current_value: None,
        }
    }

    pub fn update(&mut self, high: f64, low: f64) -> Option<f64> {
        skip_non_finite!(high, low);
        self.current_value = Some((high + low) / 2.0);
        self.current_value
    }

    pub fn value(&self) -> Option<f64> {
        self.current_value
    }
}

impl Default for MEDPRICE {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg_attr(feature = "python", gen_stub_pyclass)]
#[cfg_attr(feature = "python", pyclass(from_py_object))]
#[derive(Debug, Clone)]
pub struct TYPPRICE {
    current_value: Option<f64>,
}

impl TYPPRICE {
    pub fn new() -> Self {
        TYPPRICE {
            current_value: None,
        }
    }

    pub fn update(&mut self, high: f64, low: f64, close: f64) -> Option<f64> {
        skip_non_finite!(high, low, close);
        self.current_value = Some((high + low + close) / 3.0);
        self.current_value
    }

    pub fn value(&self) -> Option<f64> {
        self.current_value
    }
}

impl Default for TYPPRICE {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg_attr(feature = "python", gen_stub_pyclass)]
#[cfg_attr(feature = "python", pyclass(from_py_object))]
#[derive(Debug, Clone)]
pub struct WCLPRICE {
    current_value: Option<f64>,
}

impl WCLPRICE {
    pub fn new() -> Self {
        WCLPRICE {
            current_value: None,
        }
    }

    pub fn update(&mut self, high: f64, low: f64, close: f64) -> Option<f64> {
        skip_non_finite!(high, low, close);
        self.current_value = Some((high + low + 2.0 * close) / 4.0);
        self.current_value
    }

    pub fn value(&self) -> Option<f64> {
        self.current_value
    }
}

impl Default for WCLPRICE {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg_attr(feature = "python", gen_stub_pyclass)]
#[cfg_attr(feature = "python", pyclass(from_py_object))]
#[derive(Debug, Clone)]
pub struct AVGPRICE {
    current_value: Option<f64>,
}

impl AVGPRICE {
    pub fn new() -> Self {
        AVGPRICE {
            current_value: None,
        }
    }

    pub fn update(&mut self, open: f64, high: f64, low: f64, close: f64) -> Option<f64> {
        skip_non_finite!(open, high, low, close);
        self.current_value = Some((open + high + low + close) / 4.0);
        self.current_value
    }

    pub fn value(&self) -> Option<f64> {
        self.current_value
    }
}

impl Default for AVGPRICE {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg_attr(feature = "python", gen_stub_pyclass)]
#[cfg_attr(feature = "python", pyclass(from_py_object))]
#[derive(Debug, Clone)]
pub struct MIDPRICE {
    period: usize,
    highs: VecDeque<f64>,
    lows: VecDeque<f64>,
    current_value: Option<f64>,
}

impl MIDPRICE {
    pub fn new(period: usize) -> Self {
        MIDPRICE {
            period,
            highs: VecDeque::with_capacity(period),
            lows: VecDeque::with_capacity(period),
            current_value: None,
        }
    }

    pub fn update(&mut self, high: f64, low: f64) -> Option<f64> {
        skip_non_finite!(high, low);
        self.highs.push_back(high);
        self.lows.push_back(low);
        if self.highs.len() > self.period {
            self.highs.pop_front();
            self.lows.pop_front();
        }
        if self.highs.len() < self.period {
            self.current_value = None;
            return None;
        }
        let max_h = self.highs.iter().fold(f64::NEG_INFINITY, |a, b| a.max(*b));
        let min_l = self.lows.iter().fold(f64::INFINITY, |a, b| a.min(*b));
        self.current_value = Some((max_h + min_l) / 2.0);
        self.current_value
    }

    pub fn value(&self) -> Option<f64> {
        self.current_value
    }
}
