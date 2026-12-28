# Warm Start Guide

AKQuant provides a powerful **Warm Start** workflow that lets you save current backtest state (snapshot) and resume later. This is useful for long-horizon segmented backtests, rolling workflows, and production-like continuation runs.

## 1. What Is Warm Start?

In a traditional event-driven backtest, each run is a cold start, and all state (positions, cash, indicator history) is rebuilt from scratch.

With warm start, you can:

1. **Save (Snapshot)**: Serialize in-memory engine and strategy state (positions, open orders, strategy attributes, indicator state) to disk.
2. **Resume**: Load the snapshot and continue with new data as if execution was not interrupted.

## 2. Basic Usage

### 2.1 Save Snapshot (Phase 1)

At the end of phase 1 (or at any strategy checkpoint), save state with `save_checkpoint`.

```python
from akquant.checkpoint import save_checkpoint

# Run phase 1
result1 = run_backtest(data=data_phase1, strategy=MyStrategy, ...)

# Save snapshot file
checkpoint_file = "checkpoint_phase1.pkl"
save_checkpoint(result1.engine, result1.strategy, checkpoint_file, config=result1)
print(f"Snapshot saved to {checkpoint_file}")
```

### 2.2 Resume and Continue (Phase 2)

Use `run_from_checkpoint` with the snapshot path and phase-2 data.

Important: snapshots store dynamic runtime state (`Portfolio`, `Orders`, strategy attributes) and the resolved configuration (`instrument_specs`, `market_rules`, `broker_profile`, fees and risk settings); on resume they are restored and merged with priority "explicit new config > checkpoint config > defaults". The `MarketModel` object itself is not persisted (resolved fee settings are restored from `resolved_config`), and runtime parameters such as `pre_trade_checks` must still be passed again to `run_from_checkpoint`. The checkpoint schema is currently v3 (`CHECKPOINT_SCHEMA_VERSION = 3`); v2-or-earlier (or headerless) checkpoints raise `ValueError` on read, telling you to use an older AKQuant or rerun to regenerate.

```python
import akquant as aq

# Prepare phase-2 data
data_phase2 = ...

config = aq.BacktestConfig(
    strategy_config=aq.StrategyConfig(
        strategy_id="alpha",
        strategies_by_slot={"beta": BetaStrategy},
        strategy_max_order_size={"alpha": 10, "beta": 20},
    )
)

# Resume from snapshot and continue
result2 = aq.run_from_checkpoint(
    checkpoint_path="checkpoint_phase1.pkl",
    data=data_phase2,
    symbols="AAPL",
    commission_rate=0.0003,
    stamp_tax_rate=0.001,
    transfer_fee_rate=0.00001,
    config=config,
    default_sellable_after_days=0,  # non-A-share or force T+0; omit for A-share default T+1
)
```

## 3. Strategy Adaptation

To support warm start correctly, strategy code should separate initialization from restoration behavior.

### 3.1 Lifecycle Hooks

AKQuant provides two startup hooks:

- `on_start()`: Called for both cold start and warm start.
- `on_resume()`: Called only in warm start, before `on_start()`.

### 3.2 Avoid Overwriting Restored State

A common mistake is unconditional indicator reinitialization in `on_start`, which overwrites restored indicator state.

Incorrect:

```python
def on_start(self):
    self.sma = SMA(30)
    self.subscribe(self.symbol)
```

Correct:

```python
from functools import partial

import akquant as aq


# The indicator factory must be a module-level function: the snapshot pickles the
# strategy instance, and a lambda defined inside on_start is a local object.
def _make_sma(window: int):
    return aq.SMA(window)


class MyStrategy(Strategy):
    def on_start(self):
        if not self.is_restored:
            self.buy_count = 0
        else:
            self.log("Resumed from snapshot. Indicators retained.")

        # self.I short-circuits on is_restored, so it never overwrites the
        # indicator state recovered from the snapshot.
        self.sma = self.I(factory=partial(_make_sma, 30), name="sma", source="close")
        self.subscribe(self.symbol)
```

!!! warning "`factory` must not be a lambda"
    The snapshot pickles the whole strategy instance, and a `lambda: SMA(30)` written
    inside `on_start` is a local object that cannot be pickled — `save_checkpoint`
    fails outright. For warm start always use a **module-level function plus
    `functools.partial`**, as in `partial(_make_sma, 30)` above. See
    [21_warm_start_demo.py](https://github.com/akfamily/akquant/blob/main/examples/21_warm_start_demo.py)
    for the complete runnable form.

### 3.3 Indicator Serialization

Built-in indicators (`SMA`, `EMA`, etc.) support pickle serialization. For custom indicators or third-party objects (for example TA-Lib wrappers), ensure they are pickle-compatible or implement state handling explicitly. For the full custom-indicator workflow, see the [Custom Indicator Guide](../guide/custom_indicator.md).

## 4. Notes

1. **Instrument re-registration**: `run_from_checkpoint` auto-registers default instrument info for symbols in new data. If your strategy depends on custom `lot_size` or `multiplier`, verify and override in `on_start`. **Note**: if a `symbols` whitelist is passed, data for symbols outside it is never loaded at all, so no default instrument registration happens for them either — `symbols` means "only run these symbols", and anything not in it simply does not exist in this resumed run.
2. **Fees and rules restored from the checkpoint**: fee settings (`commission_policy` / `commission_rate`, `stamp_tax_rate`, `transfer_fee_rate`, `min_commission`) plus `market_rules` / `broker_profile` are persisted in `resolved_config` and restored on resume; explicit arguments (or `config.strategy_config`) and an explicitly passed new `broker_profile` take precedence over the checkpoint, and omitted ones fall back to it. Without re-passing config, per-instrument fee overrides and slippage saved in the checkpoint are still re-dispatched to the engine (source labelled `checkpoint`); when an explicit new `broker_profile` is passed, its global fees/slippage/volume limit and per-instrument cost override the saved template (source labelled `broker_profile`). Per-instrument T+1 rules (`sellable_after_days`) are persisted in the checkpoint's `resolved_config["instrument_rules"]` (the per-instrument full-spec audit structure; see the [Runtime Config Guide](runtime_config.md)) and reused on resume; an explicit `InstrumentConfig.sellable_after_days` or prebuilt `Instrument.sellable_after_days` overrides the checkpoint; when unset, the checkpoint rule is reused, and checkpoints without that field fall back to the market/asset-class default (the removed `t_plus_one` field is no longer read). Per-instrument validation switches explicitly disabled in the checkpoint (tick/quantity/price-limit checks) stay disabled by default on resume, and explicit new configuration takes precedence. New symbols added on resume resolve from this call's explicit defaults (`commission_rate` / `min_commission` / `slippage` / `volume_limit_pct`, etc.), and the audit matches the engine's actual values.
3. **Initial cash display**: `result2.metrics.initial_cash` is adjusted to resumed-phase starting cash, so phase-2 return metrics remain interpretable.
4. **Data continuity**: Keep phase-1 end and phase-2 start continuous to avoid indicator jumps.
5. **`get_history()` continuity**: New snapshots also persist the history buffer, so `get_history()` and `get_history_symbols()` resume with the phase-1 rolling window intact. In the normal warm-start path you no longer need to manually prepend extra lookback bars.
6. **Runtime config injection**: Use `strategy_runtime_config` in `run_from_checkpoint` to override runtime behavior at resume.
7. **Strategy-level risk state continuity**: Strategy limits, strategy cashflow, daily-loss baseline, drawdown peak, and reduce-only activation state are persisted and restored.
8. **Default timezone**: If `timezone` is not explicitly provided to `run_from_checkpoint`, default is `Asia/Shanghai`.
9. **`self.I(factory=...)` factories must be picklable**: the snapshot serializes the strategy instance, and a local `lambda` cannot be pickled. Use a module-level function plus `functools.partial`.
10. **`get_order` cannot see pre-checkpoint open orders until the first bar**: in `on_resume` / `on_start`, `get_order` for an order that was still open at checkpoint time returns `None` (just as `get_open_orders()` returns an empty list at that moment); it becomes queryable again from the first bar. Do not treat that `None` as "the order is gone" and submit it again.
11. **`state_provider` is not serialized with the checkpoint**: `MarketRulesConfig.state_provider` is a callable; `policy_dict()` / the checkpoint store only the policy fields (`state_provider_strict`, etc.), not the function itself. If phase 1 used a `state_provider` (for example a provider of daily price-limit ratios or sellable quantities), resume must pass `market_rules=MarketRulesConfig(state_provider=...)` (or `config.market_rules`) again; without it, resume resolves with `state_provider=None` and dynamic `TradeState` supplied by the provider is missing.
12. **A custom `price_limit_table` is not serialized with the checkpoint**: `MarketRulesConfig.price_limit_table` likewise lives only in memory; `policy_dict()` records only `price_limit_table_version` (the default table carries a version), not the custom table object, and rebuilding always uses the default `CNStockPriceLimitTable`. When using a custom price-limit rule table, re-pass `market_rules=MarketRulesConfig(price_limit_table=...)` on resume; otherwise the default table is used.
13. **Live paper fees follow explicit arguments and `broker_profile`**: simulated matching under `run_live(..., trading_mode="paper")` shares the backtest resolution — explicit `run_live(commission_rate=..., slippage=...)` arguments win over the `broker_profile` template, and zero cost applies when neither is given; `broker_profile` also participates in instrument-spec resolution and the strategy-side snapshot.
14. **`BrokerProfile.lot_size` is currently a backtest fallback only**: it only acts as the run-level `lot_size` fallback in backtests/resume for instruments without an explicit lot size (source labelled `broker_profile`) and is not dispatched to matching on its own; live resolution uses `Instrument.lot_size`.

## 5. Full Example

See [21_warm_start_demo.py](https://github.com/akfamily/akquant/blob/main/examples/21_warm_start_demo.py) for a complete runnable example.

```python
from functools import partial


def _make_sma(window: int):
    return aq.SMA(window)


class MyStrategy(Strategy):
    def on_start(self):
        if not self.is_restored:
            self.buy_count = 0
        self.sma = self.I(factory=partial(_make_sma, 10), name="sma", source="close")

# ... run phase 1 ...
save_checkpoint(engine, strategy, "checkpoint.pkl", config=result)

# ... run phase 2 ...
run_from_checkpoint("checkpoint.pkl", data_new, ...)
```

## 5.x Merging Multi-Phase Results (`merge_results`)

Each segment's `BacktestResult` only covers its own window. Use `merge_results`
to stitch multiple segments into one continuous result instead of hand-rolling a
concatenation loop:

```python
import akquant as aq

r1 = aq.run_backtest(data=phase1, strategy=MyStrategy, symbols="X", initial_cash=1e6)
aq.save_checkpoint(r1.engine, r1.strategy, "ckpt.pkl", config=r1)
r2 = aq.run_from_checkpoint("ckpt.pkl", data=phase2, symbols="X")

merged = aq.merge_results(r1, r2)
print(merged.equity_curve)           # full curve across both segments
print(merged.metrics.total_return_pct)
returns = merged.to_quantstats()     # feed quantstats for reporting
```

Notes:

- Segments must be **time-ordered and non-overlapping** (gaps allowed);
  overlapping segments raise `ValueError`.
- `dedupe_boundary=True` (default) drops duplicated boundary timestamps between
  adjacent segments.
- `drop_expired_instruments=True` (default) removes expired-instrument position
  rows using each segment's instrument-snapshot `expiry_date`, preventing asset
  blow-up over long ranges.
- `merged.metrics` is a **core subset** (total_return / max_drawdown / sharpe /
  sortino / calmar / win_rate / profit_factor, matching the single-run definitions).
  Engine-internal-state metrics are not provided on merged results; read the full
  60-field metrics from a single-run `BacktestResult`.

## 6. Further Reading

- API reference for `run_from_checkpoint`: [API Reference](../reference/api.md#akquantrun_from_checkpoint)
- Runtime behavior overrides during resume: [Runtime Config Guide](runtime_config.md)
- Multi-slot continuity and strategy-level risk mapping: [Multi-Strategy Guide](multi_strategy_guide.md)
