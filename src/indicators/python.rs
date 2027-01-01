//! `indicators` 模块的 Python 绑定（仅 `python` feature 下编译）。
//!
//! 核心结构在各叶子模块里只保留纯 Rust 方法；这里的 `#[pymethods]` 包装保持 Python
//! 可见的类名、方法名、参数与异常类型不变。

use pyo3::prelude::*;
use pyo3_stub_gen::derive::gen_stub_pyfunction;

use super::{
    ABS, ACOS, AD, ADD, ADOSC, ADX, ADXR, APO, AROON, AROONOSC, ASIN, ATAN, ATR, AVGDEV, AVGPRICE,
    BETA, BOP, BollingerBands, CCI, CEIL, CLAMP01, CLIP, CMO, CORREL, COS, COSH, COVAR, CUBE,
    DEG2RAD, DEMA, DIV, DX, EMA, EXP, EXPM1, FLOOR, HT_TRENDLINE, HeikinAshi, INV_SQRT, KAMA,
    LINEARREG, LINEARREG_ANGLE, LINEARREG_INTERCEPT, LINEARREG_R2, LINEARREG_SLOPE, LN, LOG1P,
    LOG10, MACD, MAMA, MAX, MAX2, MAXINDEX, MEDPRICE, MFI, MIDPOINT, MIDPRICE, MIN, MIN2, MININDEX,
    MINMAX, MINMAXINDEX, MINUS_DI, MOD, MOM, MULT, NATR, OBV, PLUS_DI, POW, PPO, RANGE, RECIP, ROC,
    ROCP, ROCR, ROCR100, ROUND, RSI, SAR, SIGN, SIN, SINH, SMA, SQ, SQRT, STDDEV, STOCH, SUB, SUM,
    T3, TAN, TANH, TEMA, TRANGE, TRIMA, TRIX, TSF, TYPPRICE, ULTOSC, VAR, WCLPRICE, WILLR, WMA,
};

#[path = "python/momentum_oscillators.rs"]
mod momentum_oscillators;
#[path = "python/momentum_rates.rs"]
mod momentum_rates;
#[path = "python/moving_average_compound.rs"]
mod moving_average_compound;
#[path = "python/moving_average_core.rs"]
mod moving_average_core;
#[path = "python/moving_average_hilbert.rs"]
mod moving_average_hilbert;
#[path = "python/moving_average_transforms.rs"]
mod moving_average_transforms;
#[path = "python/moving_average_windowed.rs"]
mod moving_average_windowed;
#[path = "python/trend.rs"]
mod trend;
#[path = "python/trend_directional.rs"]
mod trend_directional;
#[path = "python/trend_oscillators.rs"]
mod trend_oscillators;
#[path = "python/trend_regression.rs"]
mod trend_regression;
#[path = "python/volatility_candle.rs"]
mod volatility_candle;
#[path = "python/volatility_price.rs"]
mod volatility_price;
#[path = "python/volatility_stats.rs"]
mod volatility_stats;
#[path = "python/volume.rs"]
mod volume;

/// 复制一个内建增量指标的完整状态, 返回同类型的新对象.
///
/// 服务于"试算不提交"(intrabar peek): 用未闭合窗口的快照喂副本算出临时值, 原对象
/// 状态不受污染。所有内建指标都 `#[derive(Clone)]`, 但 pyo3 不会为此暴露
/// `__copy__`, Python 侧 `copy.copy` / `deepcopy` / `pickle` 一律 TypeError —— 这里是
/// 唯一的复制入口。非内建指标(用户自写的 Python 类)请走 `copy.deepcopy`。
///
/// :param indicator: 任一内建增量指标实例(``SMA`` / ``EMA`` / ``MACD`` …)
/// :return: 状态完全相同的新实例
/// :raises TypeError: 传入对象不是内建增量指标
#[gen_stub_pyfunction]
#[pyfunction]
pub fn clone_indicator(py: Python<'_>, indicator: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    macro_rules! try_clone {
        ($($t:ty),+ $(,)?) => {
            $(
                if let Ok(cell) = indicator.cast::<$t>() {
                    let cloned: $t = cell.borrow().clone();
                    return Ok(Py::new(py, cloned)?.into_any());
                }
            )+
        };
    }
    try_clone!(
        CMO,
        MOM,
        ROC,
        ROCP,
        ROCR,
        ROCR100,
        RSI,
        WILLR,
        ABS,
        ACOS,
        ADD,
        APO,
        ASIN,
        ATAN,
        AVGDEV,
        CEIL,
        CLAMP01,
        CLIP,
        COS,
        COSH,
        CUBE,
        DEG2RAD,
        DEMA,
        DIV,
        EMA,
        EXP,
        EXPM1,
        FLOOR,
        HT_TRENDLINE,
        INV_SQRT,
        KAMA,
        LN,
        LOG1P,
        LOG10,
        MACD,
        MAMA,
        MAX,
        MAX2,
        MAXINDEX,
        MIDPOINT,
        MIN,
        MIN2,
        MININDEX,
        MINMAX,
        MINMAXINDEX,
        MOD,
        MULT,
        POW,
        PPO,
        RANGE,
        RECIP,
        ROUND,
        SIGN,
        SIN,
        SINH,
        SMA,
        SQ,
        SQRT,
        SUB,
        SUM,
        T3,
        TAN,
        TANH,
        TEMA,
        TRIMA,
        TRIX,
        WMA,
        ADX,
        ADXR,
        AROON,
        AROONOSC,
        BETA,
        CCI,
        CORREL,
        COVAR,
        DX,
        LINEARREG,
        LINEARREG_ANGLE,
        LINEARREG_INTERCEPT,
        LINEARREG_R2,
        LINEARREG_SLOPE,
        MINUS_DI,
        PLUS_DI,
        SAR,
        STOCH,
        TSF,
        ULTOSC,
        ATR,
        AVGPRICE,
        BollingerBands,
        HeikinAshi,
        MEDPRICE,
        MIDPRICE,
        NATR,
        STDDEV,
        TRANGE,
        TYPPRICE,
        VAR,
        WCLPRICE,
        AD,
        ADOSC,
        BOP,
        MFI,
        OBV,
    );
    Err(pyo3::exceptions::PyTypeError::new_err(format!(
        "clone_indicator 只接受内建增量指标, 收到 {}; 用户自写的指标请用 copy.deepcopy",
        indicator.get_type().name()?
    )))
}

pub fn register_py_classes(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(clone_indicator, m)?)?;
    m.add_class::<RSI>()?;
    m.add_class::<WILLR>()?;
    m.add_class::<CMO>()?;
    m.add_class::<ROC>()?;
    m.add_class::<ROCP>()?;
    m.add_class::<ROCR>()?;
    m.add_class::<ROCR100>()?;
    m.add_class::<MOM>()?;
    m.add_class::<MACD>()?;
    m.add_class::<DEMA>()?;
    m.add_class::<TRIX>()?;
    m.add_class::<TEMA>()?;
    m.add_class::<KAMA>()?;
    m.add_class::<APO>()?;
    m.add_class::<PPO>()?;
    m.add_class::<T3>()?;
    m.add_class::<SMA>()?;
    m.add_class::<EMA>()?;
    m.add_class::<WMA>()?;
    m.add_class::<TRIMA>()?;
    m.add_class::<MAMA>()?;
    m.add_class::<HT_TRENDLINE>()?;
    m.add_class::<LOG10>()?;
    m.add_class::<SQRT>()?;
    m.add_class::<CEIL>()?;
    m.add_class::<FLOOR>()?;
    m.add_class::<SIN>()?;
    m.add_class::<COS>()?;
    m.add_class::<TAN>()?;
    m.add_class::<ASIN>()?;
    m.add_class::<ACOS>()?;
    m.add_class::<ATAN>()?;
    m.add_class::<SINH>()?;
    m.add_class::<COSH>()?;
    m.add_class::<TANH>()?;
    m.add_class::<EXP>()?;
    m.add_class::<ABS>()?;
    m.add_class::<SIGN>()?;
    m.add_class::<ADD>()?;
    m.add_class::<SUB>()?;
    m.add_class::<MULT>()?;
    m.add_class::<DIV>()?;
    m.add_class::<MAX2>()?;
    m.add_class::<MIN2>()?;
    m.add_class::<CLIP>()?;
    m.add_class::<ROUND>()?;
    m.add_class::<POW>()?;
    m.add_class::<MOD>()?;
    m.add_class::<CLAMP01>()?;
    m.add_class::<SQ>()?;
    m.add_class::<CUBE>()?;
    m.add_class::<RECIP>()?;
    m.add_class::<INV_SQRT>()?;
    m.add_class::<LOG1P>()?;
    m.add_class::<EXPM1>()?;
    m.add_class::<DEG2RAD>()?;
    m.add_class::<MIDPOINT>()?;
    m.add_class::<MAX>()?;
    m.add_class::<MIN>()?;
    m.add_class::<MAXINDEX>()?;
    m.add_class::<MININDEX>()?;
    m.add_class::<MINMAXINDEX>()?;
    m.add_class::<MINMAX>()?;
    m.add_class::<SUM>()?;
    m.add_class::<AVGDEV>()?;
    m.add_class::<RANGE>()?;
    m.add_class::<LN>()?;
    m.add_class::<CCI>()?;
    m.add_class::<ADX>()?;
    m.add_class::<DX>()?;
    m.add_class::<ADXR>()?;
    m.add_class::<PLUS_DI>()?;
    m.add_class::<MINUS_DI>()?;
    m.add_class::<AROON>()?;
    m.add_class::<AROONOSC>()?;
    m.add_class::<STOCH>()?;
    m.add_class::<SAR>()?;
    m.add_class::<ULTOSC>()?;
    m.add_class::<LINEARREG>()?;
    m.add_class::<LINEARREG_SLOPE>()?;
    m.add_class::<LINEARREG_INTERCEPT>()?;
    m.add_class::<LINEARREG_ANGLE>()?;
    m.add_class::<TSF>()?;
    m.add_class::<CORREL>()?;
    m.add_class::<BETA>()?;
    m.add_class::<COVAR>()?;
    m.add_class::<LINEARREG_R2>()?;
    m.add_class::<HeikinAshi>()?;
    m.add_class::<MEDPRICE>()?;
    m.add_class::<TYPPRICE>()?;
    m.add_class::<WCLPRICE>()?;
    m.add_class::<AVGPRICE>()?;
    m.add_class::<MIDPRICE>()?;
    m.add_class::<BollingerBands>()?;
    m.add_class::<ATR>()?;
    m.add_class::<NATR>()?;
    m.add_class::<TRANGE>()?;
    m.add_class::<STDDEV>()?;
    m.add_class::<VAR>()?;
    m.add_class::<OBV>()?;
    m.add_class::<MFI>()?;
    m.add_class::<BOP>()?;
    m.add_class::<AD>()?;
    m.add_class::<ADOSC>()?;
    Ok(())
}
