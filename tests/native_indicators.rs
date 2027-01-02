#![cfg(not(feature = "python"))]

use akquant::indicators::{
    AD, ADD, ADOSC, ADX, APO, ATR, AVGPRICE, BOP, BollingerBands, CCI, CLAMP01, CLIP, CMO, CORREL,
    DEMA, EMA, HT_TRENDLINE, HeikinAshi, KAMA, LINEARREG, LOG10, MACD, MAMA, MAX, MAXINDEX, MFI,
    MIDPOINT, MINMAX, MINMAXINDEX, MOM, OBV, PPO, RANGE, ROC, ROCP, ROCR, ROCR100, RSI, SMA, SQRT,
    STDDEV, STOCH, T3, TEMA, TRIMA, TRIX, ULTOSC, WILLR, WMA,
};

#[test]
fn momentum_indicators_are_constructible_without_python() {
    // 只验证类型可构造：构造参数与改造前 Python 侧一致（period: usize）
    let _ = (
        RSI::new(14),
        WILLR::new(14),
        CMO::new(14),
        ROC::new(12),
        ROCP::new(12),
        ROCR::new(12),
        ROCR100::new(12),
        MOM::new(10),
    );
}

#[test]
fn rsi_native_matches_hand_computed() {
    // Wilder 平滑, period=2: 输入 1,2,3
    // 1: 无前值 -> None; 2: 首个变化 +1, count=1 < 2 -> None;
    // 3: 变化 +1, gain=2, loss=0, 除以 2 -> gain=1, loss=0 -> 100*1/1 = 100
    let mut rsi = RSI::new(2);
    assert_eq!(rsi.value(), None);
    assert_eq!(rsi.update(1.0), None);
    assert_eq!(rsi.update(2.0), None);
    assert_eq!(rsi.update(3.0), Some(100.0));
    assert_eq!(rsi.value(), Some(100.0));
}

#[test]
fn rsi_native_skips_non_finite_without_poisoning_state() {
    let mut rsi = RSI::new(2);
    rsi.update(1.0);
    rsi.update(2.0);
    assert_eq!(rsi.update(3.0), Some(100.0));
    assert_eq!(rsi.update(f64::NAN), None);
    assert_eq!(rsi.value(), Some(100.0));
    // 下一根有效值接着上一根有效值(3.0)算: 变化 +1 -> gain=1, loss=0 -> 仍 100
    assert_eq!(rsi.update(4.0), Some(100.0));
}

#[test]
fn moving_average_core_native() {
    let mut sma = SMA::new(2);
    assert!(!sma.is_ready());
    assert_eq!(sma.update(1.0), None);
    assert!(!sma.is_ready());
    assert_eq!(sma.update(2.0), Some(1.5));
    assert!(sma.is_ready());
    assert_eq!(sma.value(), Some(1.5));

    let mut ema = EMA::new(2);
    assert_eq!(ema.period(), 2);
    assert_eq!(ema.update(1.0), None);
    assert_eq!(ema.update(3.0), Some(2.0)); // 种子 = 前 2 个值的均值
    assert_eq!(ema.update(5.0), Some(2.0 * 1.0 + (5.0 - 2.0) * (2.0 / 3.0))); // k = 2/(2+1)

    let _ = (WMA::new(3), TRIMA::new(3));
}

#[test]
fn moving_average_compound_and_hilbert_native() {
    let mut macd = MACD::new(2, 3, 2);
    for v in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] {
        macd.update(v);
    }
    let (_, _, hist) = macd.value().expect("MACD 在 6 根之后应有值");
    assert!(hist.is_finite());
    let _ = (
        DEMA::new(3),
        TRIX::new(3),
        TEMA::new(3),
        KAMA::new(3),
        APO::new(2, 3),
        PPO::new(2, 3),
        T3::new(3, 0.7),
        MAMA::new(0.5, 0.05),
        HT_TRENDLINE::new(),
    );
}

#[test]
fn moving_average_windowed_native() {
    let mut mid = MIDPOINT::new(2);
    assert_eq!(mid.update(1.0), None);
    assert_eq!(mid.update(3.0), Some(2.0));
    assert_eq!(mid.value(), Some(2.0));

    let mut hi = MAX::new(2);
    assert_eq!(hi.update(1.0), None);
    assert_eq!(hi.update(3.0), Some(3.0));
    assert_eq!(hi.update(2.0), Some(3.0));

    let mut idx = MAXINDEX::new(2);
    idx.update(1.0);
    idx.update(3.0);
    assert!(idx.value().is_some());

    let mut rng = RANGE::new(2);
    rng.update(1.0);
    assert_eq!(rng.update(4.0), Some(3.0));

    let mut mm = MINMAX::new(2);
    mm.update(1.0);
    assert_eq!(mm.update(4.0), Some((1.0, 4.0)));

    let mut mmi = MINMAXINDEX::new(2);
    mmi.update(1.0);
    assert!(mmi.update(4.0).is_some());
}

#[test]
fn moving_average_transforms_native() {
    let mut log10 = LOG10::new();
    assert_eq!(log10.update(100.0), Some(2.0));
    assert_eq!(log10.value(), Some(2.0));
    // 非正输入按宏内实现返回 NaN，不出值但状态照写（与改造前一致）
    let mut sqrt = SQRT::new();
    assert_eq!(sqrt.update(9.0), Some(3.0));

    let mut add = ADD::new();
    assert_eq!(add.update(2.0, 3.0), Some(5.0));
    assert_eq!(add.value(), Some(5.0));

    let mut clip = CLIP::new();
    assert_eq!(clip.update(15.0, 0.0, 10.0), Some(10.0));
    assert_eq!(clip.value(), Some(10.0));

    let mut c = CLAMP01::new();
    assert_eq!(c.update(1.5), Some(1.0));
}

#[test]
fn trend_indicators_native() {
    let mut cci = CCI::new(2, 0.015);
    assert_eq!(cci.update(10.0, 8.0, 9.0), None);
    let v = cci.update(11.0, 9.0, 10.0);
    assert!(v.is_some());
    assert_eq!(cci.value(), v);

    let mut adx = ADX::new(2);
    for (h, l, c) in [(10.0, 8.0, 9.0), (11.0, 9.0, 10.0), (12.0, 10.0, 11.0)] {
        adx.update(h, l, c);
    }
    let _ = (ADX::new(2),);

    let mut lr = LINEARREG::new(3);
    for v in [1.0, 2.0, 3.0] {
        lr.update(v);
    }
    assert!(lr.value().is_some());

    let mut corr = CORREL::new(2);
    corr.update(1.0, 2.0);
    assert!(corr.update(2.0, 4.0).is_some());

    let _ = (STOCH::new(2, 2, 2), ULTOSC::new(2, 2, 2));
}

#[test]
fn volatility_indicators_native() {
    let mut ha = HeikinAshi::new();
    let (o, h, l, c) = ha.update(10.0, 14.0, 8.0, 12.0).expect("第一根即有值");
    assert_eq!((o, h, l, c), (11.0, 14.0, 8.0, 11.0));

    let mut atr = ATR::new(2);
    // 首根只记前收; 第二根起累计 seed, period=2 时第三根才出首值
    assert_eq!(atr.update(10.0, 8.0, 9.0), None);
    assert_eq!(atr.update(11.0, 9.0, 10.0), None);
    assert_eq!(atr.update(12.0, 10.0, 11.0), Some(2.0));

    let mut bb = BollingerBands::new(2, 2.0);
    bb.update(1.0);
    assert!(bb.update(3.0).is_some());

    let mut sd = STDDEV::new(2, 1.0);
    sd.update(1.0);
    assert!(sd.update(3.0).is_some());

    let mut avg = AVGPRICE::new();
    assert_eq!(avg.update(10.0, 14.0, 8.0, 12.0), Some(11.0));
}

#[test]
fn volume_indicators_native() {
    let mut obv = OBV::new();
    obv.update(10.0, 100.0);
    assert_eq!(obv.update(11.0, 150.0), Some(250.0));
    assert_eq!(obv.value(), Some(250.0));

    let mut bop = BOP::new();
    assert!(bop.update(12.0, 10.0, 8.0, 11.0).is_some());

    let mut mfi = MFI::new(2);
    for (h, l, c, v) in [
        (10.0, 8.0, 9.0, 100.0),
        (11.0, 9.0, 10.0, 100.0),
        (12.0, 10.0, 11.0, 100.0),
    ] {
        mfi.update(h, l, c, v);
    }
    let _ = (AD::new(), ADOSC::new(2, 3));
}
