#![cfg(not(feature = "python"))]

use akquant::indicators::{CMO, MOM, ROC, ROCP, ROCR, ROCR100, RSI, WILLR};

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
