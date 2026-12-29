use super::futures_product_key;

#[test]
fn product_key_skips_exchange_prefix_only_when_exchange_comes_first() {
    assert_eq!(futures_product_key("au2406"), "au");
    assert_eq!(futures_product_key(" AU2406 "), "au");
    assert_eq!(futures_product_key("au2406.SHFE"), "au");
    assert_eq!(futures_product_key("SHFE.au2406"), "shfe.au");
    assert_eq!(futures_product_key("SHFE.2406"), "shfe.2406");
    assert_eq!(futures_product_key("2406"), "2406");
}
