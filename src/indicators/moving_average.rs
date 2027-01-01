#[path = "moving_average_compound.rs"]
mod moving_average_compound;
#[path = "moving_average_core.rs"]
mod moving_average_core;
#[path = "moving_average_hilbert.rs"]
mod moving_average_hilbert;
#[cfg(feature = "python")]
#[path = "moving_average_transforms.rs"]
mod moving_average_transforms;
#[cfg(feature = "python")]
#[path = "moving_average_windowed.rs"]
mod moving_average_windowed;

pub use moving_average_compound::{APO, DEMA, KAMA, MACD, PPO, T3, TEMA, TRIX};
pub use moving_average_core::{EMA, SMA, TRIMA, WMA};
pub use moving_average_hilbert::{HT_TRENDLINE, MAMA};
#[cfg(feature = "python")]
pub use moving_average_transforms::{
    ABS, ACOS, ADD, ASIN, ATAN, CEIL, CLAMP01, CLIP, COS, COSH, CUBE, DEG2RAD, DIV, EXP, EXPM1,
    FLOOR, INV_SQRT, LOG1P, LOG10, MAX2, MIN2, MOD, MULT, POW, RECIP, ROUND, SIGN, SIN, SINH, SQ,
    SQRT, SUB, TAN, TANH,
};
#[cfg(feature = "python")]
pub use moving_average_windowed::{
    AVGDEV, LN, MAX, MAXINDEX, MIDPOINT, MIN, MININDEX, MINMAX, MINMAXINDEX, RANGE, SUM,
};
