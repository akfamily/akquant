# Runtime Config Guide

This page explains how to control strategy runtime behavior from backtest and live entry points, without editing strategy class code.

## 1. What It Solves

`strategy_runtime_config` lets you inject runtime switches at call-site:

- Error handling mode (`error_mode`)
- Portfolio update threshold (`portfolio_update_eps`)
- Legacy fallback flag (`re_raise_on_error`)

It works for all of:

- `run_backtest(...)`
- `run_from_checkpoint(...)`
- `run_live(...)`

## 2. Basic Usage

```python
from akquant import StrategyRuntimeConfig, run_backtest

result = run_backtest(
    data=data,
    strategy=MyStrategy,
    strategy_runtime_config=StrategyRuntimeConfig(
        error_mode="continue",
        portfolio_update_eps=1.0,
    ),
)
```

You can also pass a `dict`:

```python
result = run_backtest(
    data=data,
    strategy=MyStrategy,
    strategy_runtime_config={"error_mode": "continue"},
)
```

## 3. Parameter Matrix

| Field | Type | Default | Typical Use | Invalid Input Behavior |
|---|---|---|---|---|
| `error_mode` | `"raise" \| "continue" \| "legacy"` | `"raise"` | Control callback exception policy | Raises `ValueError` |
| `portfolio_update_eps` | `float` (`>= 0`) | `0.0` | Skip tiny equity/cash update noise | Raises `ValueError` |
| `re_raise_on_error` | `bool` | `True` | Legacy fallback when `error_mode="legacy"` | Coerced by bool conversion |

## 4. Conflict Priority

When strategy-side config and external config conflict, behavior is controlled by `runtime_config_override`:

- `runtime_config_override=True` (default): apply external config
- `runtime_config_override=False`: keep strategy-side config

Identical conflict warnings are deduplicated per strategy instance.

## 5. Common Pitfalls

- Passing unknown keys in `strategy_runtime_config` fails fast with field-level error.
- Passing negative `portfolio_update_eps` fails fast with validation error.
- Repeated runs on the same strategy instance may not repeat identical warnings due to deduplication.
- `runtime_config_override=False` preserves strategy-side config even if external values are provided.

## 6. Warm Start Injection

You can override runtime behavior when resuming from snapshot:

```python
result = run_from_checkpoint(
    checkpoint_path="snapshot.pkl",
    data=new_data,
    symbols="TEST",
    strategy_runtime_config={"error_mode": "continue"},
)
```

Conflict rules are exactly the same as `run_backtest`.

See also: [Warm Start Guide](warm_start.md).

## 7. Live Dispatch (`run_live`)

`run_live(...)` accepts the same two parameter names as `run_backtest(...)`. The config is dispatched to the primary strategy **and every slot strategy**:

```python
from akquant import StrategyRuntimeConfig
from akquant.live import run_live

run_live(
    strategy_cls=MyStrategy,
    instruments=instruments,
    broker="ctp",
    strategy_runtime_config=StrategyRuntimeConfig(error_mode="continue"),
)
```

The typical use is running one strategy under different error policies on each side — `error_mode="raise"` in backtests to surface bugs early, `"continue"` live so a single callback error does not halt trading:

```python
run_backtest(data=data, strategy=MyStrategy,
             strategy_runtime_config={"error_mode": "raise"})
run_live(strategy_cls=MyStrategy, instruments=instruments, broker="ctp",
         gateway_options=ctp_options,
         strategy_runtime_config={"error_mode": "continue"})
```

One difference from backtests is worth noting:

- **Omitting it changes nothing.** A `self.runtime_config` the strategy assigns itself already takes effect live (the consumer reads that attribute directly, independent of run mode); leaving the parameter unset keeps it untouched.

Conflict detection, warning deduplication, and `runtime_config_override` semantics share one implementation with the backtest path, so behavior is identical.

## 8. End-to-End Demo

See runnable demo:

- [22_strategy_runtime_config_demo.py](https://github.com/akfamily/akquant/blob/main/examples/22_strategy_runtime_config_demo.py)
- [44_strategy_source_loader_demo.py](https://github.com/akfamily/akquant/blob/main/examples/44_strategy_source_loader_demo.py)
- [69_live_runtime_config_dispatch_demo.py](https://github.com/akfamily/akquant/blob/main/examples/69_live_runtime_config_dispatch_demo.py) — live dispatch, including slot strategies and `runtime_config_override=False` (uses `broker="replay"`, no venue connection needed)

Expected output markers (demo 22):

- `scenario1_done`
- `scenario2_exception=...`
- `scenario3_done`

Expected output markers (demo 69):

- `scenario1_done bars_seen=3` — live `error_mode="continue"` swallows the per-bar exception and the session completes
- `scenario2_exception=RuntimeError: ...` — the same strategy under backtest `error_mode="raise"` throws on the first bar
- `slot on_start error_mode=continue` — the config really reached the slot strategy
- `scenario4_kept=continue` — `runtime_config_override=False` preserved the strategy's own value

## 9. Troubleshooting Cheat Sheet

| Symptom / Error | Likely Cause | Fast Fix |
|---|---|---|
| `strategy_runtime_config contains unknown fields: ...` | Unknown key in injected dict | Remove unsupported keys and keep only documented fields |
| `invalid strategy_runtime_config: portfolio_update_eps must be >= 0` | Negative `portfolio_update_eps` | Set `portfolio_update_eps` to `0` or a positive float |
| Runtime config passed but strategy behavior unchanged | `runtime_config_override=False` is enabled | Set `runtime_config_override=True` or remove the flag |
| Conflict warning appears only once | Warning dedup is per strategy instance and conflict payload | This is expected; create a new strategy instance if you need repeated warning output |
| Warm-start resume still raises callback exceptions | Restored strategy config remains active and override not applied | Pass `strategy_runtime_config={"error_mode": "continue"}` with `runtime_config_override=True` |

## 10. Dynamic Strategy Loading (`strategy_source` / `strategy_loader`)

`run_backtest(...)` supports loading strategy implementation dynamically at call time:

- `strategy_source`: strategy input, supports file path (`str` / `PathLike`) or `bytes`
- `strategy_loader`: loader name, defaults to `python_plain`
- `strategy_loader_options`: loader options dict

Built-in loaders:

- `python_plain`: load strategy from a local Python source file
- `encrypted_external`: delegate decryption and loading to external callback

### 10.1 `python_plain` example

```python
result = run_backtest(
    data=data,
    strategy=None,
    strategy_source="my_strategy.py",
    strategy_loader="python_plain",
    strategy_loader_options={"strategy_attr": "MyStrategy"},
)
```

### 10.2 `encrypted_external` example

```python
def decrypt_and_load(source, options):
    ...
    return MyStrategy

result = run_backtest(
    data=data,
    strategy=None,
    strategy_source=b"...encrypted-bytes...",
    strategy_loader="encrypted_external",
    strategy_loader_options={"decrypt_and_load": decrypt_and_load},
)
```

### 10.3 Relation to `run_from_checkpoint`

`run_from_checkpoint(...)` currently restores strategy instance from checkpoint and does not
reload strategy implementation via `strategy_source` / `strategy_loader`.

## 11. broker_profile Selection Guide

`run_backtest(..., broker_profile=...)` injects a preset of fee/slippage/lot defaults, useful when you want to align execution assumptions quickly before finalizing broker-specific params.

Priority rule:

- Explicit arguments override `broker_profile` template values
- Template values override system defaults

| Template | Recommended Scenario | Main Characteristics | Typical Risk |
|---|---|---|---|
| `cn_stock_standard` | General A-share simulation with typical retail-account fees | Default commission + stamp duty + transfer fee + minimum commission + 100-share lot | Can be optimistic under extreme impact conditions |
| `cn_stock_t1_low_fee` | Low-fee account sensitivity tests, net-return stress checks | Lower commission/transfer fee and lower minimum commission | Can overestimate high-turnover strategy performance |
| `cn_stock_sim_high_slippage` | Intraday impact/liquidity stress scenarios, robustness replay | Higher slippage and more conservative turnover assumptions | Can underestimate low-impact strategy performance |

Template parameter details (current built-in values):

| Template | commission_rate | stamp_tax_rate | transfer_fee_rate | min_commission | slippage | volume_limit_pct | lot_size |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cn_stock_standard` | 0.0003 | 0.0005 | 0.00001 | 5.0 | 0.0002 | 0.2 | 100 |
| `cn_stock_t1_low_fee` | 0.0002 | 0.0005 | 0.000005 | 3.0 | 0.0001 | 0.25 | 100 |
| `cn_stock_sim_high_slippage` | 0.0003 | 0.0005 | 0.00001 | 5.0 | 0.001 | 0.1 | 100 |

> Stamp tax is looked up by the trade date of each sell in `aq.CN_STOCK_STAMP_TAX_SCHEDULE`: 0.1% before 2023-08-28 and 0.05% from that day on, so backtests spanning the change need no manual split. The schedule starts at 2008-09-19 (when the tax became sell-side only); earlier trades are charged 0.1% on sells, and the two-sided tax of those years is not modelled. Passing `stamp_tax_rate` explicitly fixes the rate for the whole run and disables the lookup; pass `stamp_tax_schedule=[(effective_date, rate), ...]` for a custom schedule (it cannot be combined with `stamp_tax_rate`). All three templates cover fees and execution costs only; they do not carry trading rules. STOCK/FUND in the CN market (explicit `market="CN"`, `.SH`/`.SZ`/`.BJ` suffix, or China-timezone fallback) default to T+1; HK/US/OTHER and futures/options default to T+0. Override per instrument with `InstrumentConfig.sellable_after_days` (0 = T+0, 1 = T+1), or override the run-level default with `run_backtest(default_sellable_after_days=0)`; one backtest can mix T+0 and T+1.
>
> Since 0.3.74, `volume_limit_pct=0.25` of `cn_stock_t1_low_fee` actually takes effect (it was previously skipped by a default-value check). For `cn_stock_standard` (0.2) and `cn_stock_sim_high_slippage` (0.1), capped fills are now also floored to whole lots by `lot_size`.

Quick example:

```python
result = run_backtest(
    data=data,
    strategy=MyStrategy,
    symbols="000001.SZ",
    broker_profile="cn_stock_t1_low_fee",
    show_progress=False,
)
```

If you already have broker-confirmed live parameters, prefer explicit values such as `commission_rate`, `slippage`, and `lot_size` as your final baseline.

## 12. `MarketRulesConfig` and `BrokerProfile`

`run_backtest`, `run_from_checkpoint`, and `run_live` all accept two run-level configuration parameters:

- `market_rules=MarketRulesConfig(...)`: market rules (tick/quantity validation switches, price-limit interception, daily trade state, rule tables);
- `broker_profile=...`: broker cost/execution template (built-in template name or a `BrokerProfile` object).

`BacktestConfig` exposes the same `market_rules` and `broker_profile` fields; an explicit function argument takes precedence over the value on `config`. `broker_profile` accepts only a built-in template name or a `BrokerProfile` object — passing a dict raises `TypeError`.

### 12.1 `MarketRulesConfig`

| Field | Default | Description |
|---|---|---|
| `enforce_tick_size` | `True` | Master switch for tick-alignment validation |
| `enforce_lot_size` | `True` | Master switch for quantity (lot, minimum quantity, step) validation |
| `enforce_price_limit` | `True` | Master switch for price-limit matching interception |
| `price_limit_mode` | `"strict"` | `"strict"` blocks on any touch of the limit (RQAlpha semantics); `"one_word"` blocks only when the whole bar sits at the limit |
| `price_limit_missing` | `"warn"` | When a CN instrument has neither limit columns nor a derivable ratio: `"allow"` passes silently, `"warn"` logs a warning and passes, `"error"` raises `ValueError` |
| `limit_up_key` / `limit_down_key` | `"limit_up"` / `"limit_down"` | Column names of the per-bar price limits in the market data frame; numeric extra columns reach the engine through `Bar.extra` |
| `slippage_price_bounds` | `"limit_only"` | `"limit_only"` bounds the slipped fill price only by the price limits; `"bar_hl"` clamps it into the bar's `[low, high]` |
| `state_provider` | `None` | `fn(symbol, timestamp) -> TradeState \| None` providing per-trading-day state such as suspensions or risk warnings |
| `state_provider_strict` | `False` | Whether a `None` from `state_provider` (or no provider configured) means non-tradeable |
| `rule_tables` | `()` | Tuple of rule tables; built-ins are `CNStockRules()`, `CNFuturesRules(...)`, `CNOptionsRules(...)`; custom tables implementing `resolve_rule(symbol, timestamp)` and/or `resolve_trade_state(symbol, timestamp)` are accepted too |
| `price_limit_table` | `CNStockPriceLimitTable()` | Board/effective-date price-limit table; replaceable with a custom table |

Notes:

- `rule_tables` is empty by default: **no** board-level order-quantity rules are enabled and quantity validation falls back to whole-lot divisibility; add `CNStockRules()` explicitly to enable board minimums and steps.
- Futures prefix templates, prefix fees and prefix validation switches live in `CNFuturesRules(...)` (fields `instrument_templates_by_symbol_prefix`, `fee_by_symbol_prefix`, `validation_by_symbol_prefix`, plus global `enforce_tick_size` / `enforce_lot_size` / `use_china_futures_market`). The table-level `enforce_tick_size` / `enforce_lot_size` act as the default for futures validation switches during per-instrument resolution (below an explicit `InstrumentConfig` and template/prefix rules).
- Options per-contract fees live in `CNOptionsRules(...)` (`commission_per_contract` and the other three fees, `fee_by_symbol_prefix`, `sell_open_exempt`, `use_china_market`); prefix overrides are `OptionsFeeRule(...)` entries.
- The global `enforce_*` switches are upper bounds: when a global switch is off, a per-instrument switch cannot turn it back on; when on, `InstrumentConfig.enforce_*` can disable it per instrument. Run-level and per-instrument switches jointly decide matching: the resolver writes each instrument's `enforce_tick_size` / `enforce_lot_size` / `enforce_price_limit` into `trading.validation` and the board into `identity.board`, both carried on the `Instrument` into backtest, resume and live paper matching, where tick, quantity and price-limit checks read the per-instrument flags. Futures validation priority: explicit `InstrumentConfig` > `FuturesInstrumentTemplate` / `FuturesValidationRule` > `CNFuturesRules.enforce_*` table-level default > `True`, then ANDed with the run-level switch (this priority applies only to the tick/quantity switches `enforce_tick_size` / `enforce_lot_size`, not to `enforce_price_limit`). Live `run_live` resolves instrument specs with the same resolver (quantity rules, trade state, option metadata and strategy-side snapshots) and writes the resolved switches into the `Instrument` objects used by local matching (`paper` / `replay`); pre-order checks on the broker gateway side still follow the gateway's own rules.

### 12.2 `BrokerProfile`

| Field | Description |
|---|---|
| `name` | Template name (required, non-empty string) |
| `commission_rate` | Commission rate |
| `stamp_tax_rate` | Stamp tax rate (fixed value, sell side only) |
| `transfer_fee_rate` | Transfer fee rate |
| `stamp_tax_schedule` | Stamp tax schedule `((effective_date, rate), ...)`; when given together with `stamp_tax_rate`, the schedule wins |
| `min_commission` | Minimum commission per order |
| `slippage` | Slippage policy dict, same format as `run_backtest(slippage=...)` |
| `volume_limit_pct` | Volume limit ratio |
| `lot_size` | Shares per lot |

A template carries cost and execution defaults only, not market rules; explicit arguments take precedence over template values. Build a custom template with `BrokerProfile(name="my_broker", commission_rate=0.0002, ...)`. `BrokerProfile.lot_size` is currently used only as the run-level fallback for instruments without an explicit `lot_size` in backtest/resume (source recorded as `broker_profile`); live resolution does not use it (live `Instrument.lot_size` is authoritative), and it is not dispatched to matching on its own. Live paper matching shares the same execution-parameter resolution as backtest and resume (`resolve_execution_params`): explicit `run_live(commission_rate=..., slippage=...)` arguments win, then an explicit `broker_profile` template, then `strategy_config`, and zero cost when none is given; `broker_profile` also participates in live instrument-spec resolution and strategy-side snapshots.

### 12.3 Common Combination

```python
from akquant import (
    CNStockRules,
    MarketRulesConfig,
    run_backtest,
)

result = run_backtest(
    data=data,
    strategy=MyStrategy,
    symbols="688001.SH",
    market_rules=MarketRulesConfig(
        rule_tables=(CNStockRules(),),
        enforce_price_limit=True,
        price_limit_missing="error",
    ),
    broker_profile="cn_stock_standard",
)
```

## 13. A-Share Board Quantity Rules, Trade State and Price-Limit Interception

> **Board quantity rules**: `broker_profile`'s `lot_size=100` only expresses "100 shares per lot". To apply board-specific minimum buy quantities and steps, pass `market_rules=MarketRulesConfig(rule_tables=(CNStockRules(),))` to `run_backtest` / `run_live` / `run_from_checkpoint`: main board and ChiNext start at 100 shares with step 100; STAR Market (`688` / `689`) starts at 200 shares with step 1; BSE (`920` and legacy codes starting with `4` / `8`) starts at 100 shares with step 1. The default `rule_tables=()` does not enable quantity rules; add `CNStockRules()` explicitly. Explicit `InstrumentConfig.min_quantity` / `quantity_step` take precedence over the rule table. Reducing sells (`auto` / `close`) are exempt from the minimum buy quantity, and an odd-lot sell may sell the entire odd-lot remainder when the remaining position becomes zero or a round lot (e.g. holding 179 shares may sell 79, 100, or 179); if the closable position is unknown the order is left to the broker. Explicit opening sells (`position_effect="open"` / `short`) follow the strict buy-side minimum and step checks. Without a rule table and with no quantity fields set, the old whole-lot `lot_size` divisibility check remains. Rejected orders are counted under the `Quantity Rule` category.

> **Per-trading-day trade state**: Suspensions, risk warnings and similar states come from the data side. Pass `MarketRulesConfig(state_provider=fn)` where `fn(symbol, timestamp) -> TradeState | None` (`timestamp` is the market time at order submission, or `None`). Returning `TradeState(tradeable=False, reason=...)` rejects new orders for that day in pre-trade checks (classified as `Trade State`); returning `None` allows orders unless `state_provider_strict=True`. The framework does not bundle historical ST or suspension schedules. `run_backtest`, `run_live` and `run_from_checkpoint(market_rules=...)` all enforce the same protocol.

> **Price-limit linkage**: `MarketRulesConfig(enforce_price_limit=True)` is enabled by default. When the input data (DataFrame or `{symbol: DataFrame}`) lacks `limit_up` / `limit_down` columns, `run_backtest` derives them (`round(prev_close x (1 +/- pct))`, rounded to `tick_size`) and only fills missing cells; it does not require `CNStockRules` in `rule_tables`. Previous-close priority: `prev_close` / `pre_close` data columns > last bar close of the previous trading day > previous row close for daily bars (a missing `prev_close` falls back per row). Ratio priority: explicit `InstrumentConfig.price_limit_pct` > the day's `TradeState.price_limit_pct` > the effective-date board rule table (board inferred from the symbol prefix when omitted); explicit `price_limit_pct=0` disables limits for that instrument. Explicit `InstrumentConfig.enforce_price_limit=False` likewise suppresses price-limit derivation for that instrument, makes `price_limit_missing` (`warn` / `error`) skip it, and turns off matching-level price-limit interception for that instrument (limit columns present in the data no longer block it either). An instrument with no built-in ratio (`price_limit_pct=None`, e.g. a fund) can still be gated by `limit_up` / `limit_down` columns supplied in the data; only an explicit or day-state `price_limit_pct=0` means the instrument has no price limits and disables interception. When no source provides a ratio, `price_limit_missing` decides: `"allow"` passes silently, `"warn"` (default) logs one warning and passes, `"error"` raises `ValueError`. You can also precompute the limit columns yourself. This derivation is backtest-only: `run_live` does not derive limit columns, and `List[Bar]` input is not covered. When the global `enforce_price_limit` is off, a per-instrument switch cannot turn it back on.

## 14. Per-Instrument Trading Rules Audit (`instrument_rules`)

`run_backtest` / `run_from_checkpoint` write each instrument's resolved rules to `result.resolved_config["instrument_rules"]`, which contains `default_sellable_after_days`, `default_source`, and `instruments` (keyed by symbol). Each `instruments[symbol]` entry is a full `InstrumentSpec.to_dict()`:

- `identity`: market, exchange, board and other identity fields;
- `contract`: tick size, lot size, minimum quantity, step, multiplier and other contract specs;
- `trading`: T+N, price-limit ratio, margin ratio and validation flags (`validation` is the effective per-instrument tick / quantity / price-limit switch set dispatched to matching, already ANDed with the run-level switches);
- `cost` / `execution`: cost and execution preferences;
- `sources` / `rule_ids` / `rule_version`: per-field source, matched rule IDs and rule-table version;
- `explicit_switches`: raw validation switches explicitly set on the instrument config or object (e.g. `{"price_limit": false}`), distinguishing an explicit disable from a resolved effective value of false.

`price_limit_pct` source priority: explicit instrument config > daily trade state > effective-date rule table > none.

`resolved_config["execution_param_sources"]` records the resolution source of each execution parameter in this run (`commission_rate`, `stamp_tax_rate`, `stamp_tax_schedule`, `transfer_fee_rate`, `min_commission`, `slippage`, `volume_limit_pct`): `explicit` (explicit argument), `broker_profile` (template), `strategy_config` (`StrategyConfig`), `checkpoint` (resume snapshot) or `default` (zero cost). All three entry points (`run_backtest`, `run_from_checkpoint`, `run_live` paper) share the single resolver `akquant.execution_params.resolve_execution_params`, with priority explicit arguments > explicit `broker_profile` > `strategy_config` > checkpoint snapshot > `broker_profile` inherited from the snapshot > default zero cost.

`resolved_config` also stores `market_rules` (`MarketRulesConfig.policy_dict()`) and `broker_profile` (`BrokerProfile.to_dict()`). On resume the rule priority is: **explicit new config > checkpoint-saved rules > rule tables/defaults**. An explicit new `broker_profile` overrides the checkpoint template and re-resolves global fees/slippage/volume limit plus per-instrument cost/execution (audit source `broker_profile`); when no config is passed again, saved per-instrument fee overrides and slippage are still dispatched to the engine, and the audit cost/execution defaults for symbols added on resume match the engine's actual values. `state_provider` and custom `price_limit_table` are not serialized into the checkpoint and must be passed again on resume (see the [Warm Start notes](warm_start.md)). The checkpoint schema is now v3 (`CHECKPOINT_SCHEMA_VERSION = 3`); engine state bytes carry an `AKQS` version header (`b"AKQS"` + u32 little-endian schema version + msgpack). v2-or-earlier checkpoints (or ones without the header) are not accepted and raise `ValueError` on read; read old checkpoints with the old version or rerun the backtest to regenerate.

## 15. Migrating from Old Configs

| Old | New |
|---|---|
| `ChinaStockConfig(...)` | `MarketRulesConfig(...)` |
| `ChinaFuturesConfig(...)` | `MarketRulesConfig(rule_tables=(CNFuturesRules(...),))` |
| `ChinaFuturesInstrumentTemplateConfig(...)` | `FuturesInstrumentTemplate(...)` |
| `ChinaFuturesFeeConfig(...)` | `FuturesFeeRule(...)` |
| `ChinaFuturesValidationConfig(...)` | `FuturesValidationRule(...)` |
| `ChinaOptionsConfig(...)` | `MarketRulesConfig(rule_tables=(CNOptionsRules(...),))` |
| `ChinaOptionsFeeConfig(...)` | `OptionsFeeRule(...)` |
| `board_rules="cn_stock"` | `MarketRulesConfig(rule_tables=(CNStockRules(),))` |
| `CNStockBoardRules(state_provider=fn, strict=True)` | `MarketRulesConfig(state_provider=fn, state_provider_strict=True)` |
| `broker_profile={...}` dict | `BrokerProfile(name=..., ...)` object |

The old config classes (`ChinaStockConfig`, etc.) and parameters (`BacktestConfig.china_stock` / `china_futures` / `china_options`, the `board_rules` argument of `run_backtest` / `run_from_checkpoint` / `run_live`) have been removed; passing or accessing them raises `TypeError` with a migration hint. `Strategy.board_rules`, `order_rules.CNStockBoardRules` and `order_rules.resolve_board_rules` are deleted outright with no compatibility alias.
