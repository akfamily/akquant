# Tick Size Alignment

Order prices must be an integer multiple of the instrument's tick size. AKQuant **validates and rejects**
misaligned prices; it never rounds them for you. The full rationale (including the QuantConnect Lean and
CCXT incidents behind this choice) is in the [Chinese version](../../zh/advanced/tick_size_alignment.md).

## Rounding explicitly

Use `Strategy.round_to_tick(symbol, price, direction)`:

| `direction` | Rounding | Use for |
|---|---|---|
| `"down"` | floor | buy orders (never pay more than intended) |
| `"up"` | ceiling | sell orders (never receive less than intended) |
| `"nearest"` (default) | half-up | display / logging only |

It raises `KeyError` for an unregistered symbol instead of guessing a tick. Misaligned prices are rejected
locally before submission in live trading and by the matcher in backtests.

Floating-point noise is not misalignment. A price such as `3.1690000000000005` (from `3.168 + 0.001`-style
arithmetic) is within tolerance (one millionth of a tick) and is accepted in both backtests and live
trading. Before a live order is sent, such a price is snapped back onto the tick grid (`3.169`), because
brokers validate with exact decimal arithmetic. This only strips the noise; it never moves the price to a
different tick. Nothing is changed when the symbol is unregistered or `tick_size <= 0`.

## Default tick sizes

| Instrument | Tick |
|---|---|
| A-share stocks | 0.01 |
| ETFs / funds | 0.001 |
| Bonds incl. convertible bonds (SSE and SZSE) | 0.001 |
| SSE/SZSE ETF options | 0.0001 |

Without an explicit `tick_size`, `InstrumentConfig` defaults to `0.001` for `FUND`, `0.0001` for `OPTION`, and
`0.01` for everything else. Two product presets carry the right tick (explicitly passed fields still win):

| `asset_type` | Expands to | Tick | Other defaults |
|---|---|---|---|
| `"CONVERTIBLE_BOND"` | FUND | 0.001 | lot of 10, T+0 |
| `"ETF_OPTION"` | OPTION | 0.0001 | multiplier 10000, T+0, China single-leg margin |

Pitfalls: the option default is 0.0001 (ETF options match it); if a contract's actual tick differs, pass
`tick_size` explicitly — the `"ETF_OPTION"` preset also sets multiplier 10000 and the margin model.
ETFs or convertible bonds configured as `"STOCK"` get 0.01; use `"FUND"` /
`"CONVERTIBLE_BOND"` instead.

## Convertible bonds

```python
from akquant import InstrumentConfig

InstrumentConfig(symbol="113050.SH", asset_type="CONVERTIBLE_BOND")
```

This models trading and fees only (T+0, lot of 10, no stamp duty). Conversion, put, call and first-day
suspension are not modeled. Price-limit interception (`MarketRulesConfig(enforce_price_limit=True)`,
on by default) only reads `limit_up` / `limit_down` columns or derives ratios from the built-in
A-share stock board table; convertible bonds are not in that table, so the exchange's ±20% band
(first day ±57.3%/±44.5%) is not applied automatically — with no limit columns the order passes (with
a warning under the default `price_limit_missing="warn"`). Supply `limit_up` / `limit_down` columns
or set `InstrumentConfig.price_limit_pct` explicitly to model convertible-bond limits.

## Disabling validation

Tick validation is on by default; the master switch is `MarketRulesConfig.enforce_tick_size`. Setting it to `False` disables validation globally. Granularity:

- Run-level `MarketRulesConfig.enforce_tick_size=False`: immediately disables tick validation for every instrument; per-instrument switches cannot turn it back on;
- Run-level `MarketRulesConfig(enforce_lot_size=False)`: disables quantity (whole-lot) validation globally, including for stocks;
- Futures prefix rule `FuturesValidationRule(enforce_tick_size=False)` (`CNFuturesRules.validation_by_symbol_prefix`): disables validation per product prefix (`CNFuturesRules.enforce_tick_size` is a table-level default, bounded by the master switch too);
- Per-instrument `InstrumentConfig.enforce_tick_size=False` (or a prebuilt `Instrument(enforce_tick_size=False)`): written onto the `Instrument` and enforced per instrument in the matching layer for backtests, checkpoint resume and live paper matching; with the global switch on, disabling it for an instrument skips tick validation for that instrument. The same applies to per-instrument `enforce_lot_size` / `enforce_price_limit`; explicit `enforce_price_limit=False` also suppresses price-limit derivation and missing-column handling (see the [Runtime Config Guide](runtime_config.md)).

```python
from akquant import BacktestConfig, MarketRulesConfig, StrategyConfig

config = BacktestConfig(
    strategy_config=StrategyConfig(initial_cash=100000.0),
    market_rules=MarketRulesConfig(enforce_tick_size=False),  # disable tick validation globally
)
```

To disable only one futures product prefix:

```python
from akquant import CNFuturesRules, FuturesValidationRule, MarketRulesConfig

market_rules = MarketRulesConfig(
    rule_tables=(
        CNFuturesRules(
            validation_by_symbol_prefix=(
                FuturesValidationRule(symbol_prefix="rb", enforce_tick_size=False),
            ),
        ),
    ),
)
```

Not recommended: the broker or exchange will reject the order later, where it is more expensive to diagnose. Local paper / replay matching reads the per-instrument switches described above; the broker-side gateway check `_validate_price_tick` still has no separate off switch and only skips when the instrument is unregistered, `tick_size <= 0`, or the asset type is not `STOCK` / `FUND`.
