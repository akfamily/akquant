"""Rust Instrument core+kind 暴露的 board 与校验开关."""

from akquant import AssetType, Instrument


def test_instrument_defaults_enable_validation_and_board_none() -> None:
    """默认校验开关全部开启, 未设置 board 时为 None."""
    inst = Instrument("600000.SH", AssetType.Stock)
    assert inst.asset_type == AssetType.Stock
    assert inst.board is None
    assert inst.enforce_tick_size is True
    assert inst.enforce_lot_size is True
    assert inst.enforce_price_limit is True


def test_instrument_accepts_board_and_validation_flags() -> None:
    """构造时接受 board 与三个校验开关."""
    inst = Instrument(
        "688001.SH",
        AssetType.Stock,
        tick_size=0.01,
        lot_size=200,
        board="star",
        enforce_tick_size=False,
        enforce_lot_size=True,
        enforce_price_limit=False,
    )
    assert inst.board == "star"
    assert inst.enforce_tick_size is False
    assert inst.enforce_lot_size is True
    assert inst.enforce_price_limit is False
    assert inst.tick_size == 0.01
    assert inst.lot_size == 200.0


def test_with_sellable_after_days_preserves_validation_flags() -> None:
    """with_sellable_after_days 只改 T+N, 保留 board 与校验开关."""
    inst = Instrument(
        "600000.SH",
        AssetType.Stock,
        board="main",
        enforce_price_limit=False,
    )
    resolved = inst.with_sellable_after_days(1)
    assert resolved.sellable_after_days == 1
    assert resolved.board == "main"
    assert resolved.enforce_price_limit is False
    assert inst.sellable_after_days is None


def test_futures_instrument_keeps_core_defaults() -> None:
    """期货的 core 默认值与显式参数一致."""
    inst = Instrument(
        "RB2401",
        AssetType.Futures,
        multiplier=10.0,
        margin_ratio=0.1,
        tick_size=0.2,
    )
    assert inst.multiplier == 10.0
    assert inst.margin_ratio == 0.1
    assert inst.lot_size == 1.0
    assert inst.min_quantity is None
    assert inst.quantity_step is None
    assert inst.sellable_after_days == 0
    assert inst.sellable_after_days_explicit is True
