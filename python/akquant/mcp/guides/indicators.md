# 指标：self.I() 声明式指标

指标统一用 `self.I(...)` 在 `on_start` 里声明一次，框架负责每根 bar 自动推进；取值时 `ind[0]` 是当前值，`ind[1]` 是上一根的值。

## 规则

- **在 `on_start` 里声明**，不要放进 `on_bar`。`check_strategy` 遇到 `on_start`/`__init__` 以外的 `self.I` 调用会报 `i-call-outside-init`。参数化的指标（比如周期来自 `self.params`）在 `__init__` 里也能读到参数，但推荐写在 `on_start` 里：热启动恢复会重跑 `on_start` 而不重跑 `__init__`，引擎上下文也在 `on_start` 才就绪。
- **用 `name=` 命名**。同一个策略里有多个同类指标时，名字不能重复，重复声明会直接报错。
- **取值**：`ind[0]` 是当前 bar 的值（`ind.value` 是它的别名），`ind[n]` 是前 n 根的值。预热期或越界时返回 `None`，不抛异常，所以判空统一写 `if value is None`。
- **多标的**：`on_bar` / `on_tick` 里 `ind[0]` 取当前标的。在 `on_timer`、`on_cross_section`、`on_bars` 等不属于某个标的的回调里，必须写 `ind.of(symbol)[0]`（支持 `[n]` 与多值分量），不写标的会报错。
- **多标的声明**：内置的增量指标（`EMA`、`MACD` 等）一个实例只能服务一个标的。回测或实盘的标的多于一个时，必须写成 `self.I(factory=lambda: EMA(20), name=...)`，让每个标的各建一个实例；直接传实例 `self.I(EMA(20), ...)` 会在第二个标的出现时报错。`PrecomputedIndicator` 天然多标的，直接传实例。完整写法见文末“多标的”一节。
- **内置指标**：`EMA`、`SMA`、`RSI`、`MACD`、`ATR`、`BollingerBands` 等 100 多个，都是 Rust 实现的增量指标。写之前用 `list_indicators()` 查全量目录（可按名称子串过滤），返回构造签名、`update` 输入列、输出分量数与多输出指标的建议 `outputs=` 分量名；`search_api("EMA")` / `get_api("EMA")` 查完整文档。
- **自定义向量化指标**：`self.I(PrecomputedIndicator("名", lambda df: ...), name="名")`，函数接收整段行情 DataFrame。
- 回溯深度由 `lookback` 决定，默认 128。
- **静态检查**：`check_strategy` 会检查 `self.I` 的声明位置、重复的 `name=`、`outputs=` 分量数与内置指标是否一致，以及是否误把常量或指标类（而不是实例）传给 `self.I`。

## 示例：双均线交叉

下面是单标的写法（直接传指标实例）。多个标的要改用 `factory=`，见文末“多标的”一节。

```python
from akquant import EMA, Bar, IntParam, Strategy


class EmaCrossStrategy(Strategy):
    """快线上穿慢线买入, 下穿卖出."""

    fast = IntParam(10, ge=2)
    slow = IntParam(30, ge=3)

    def on_start(self) -> None:
        self.ema_fast = self.I(EMA(self.params.fast), name="ema_fast")
        self.ema_slow = self.I(EMA(self.params.slow), name="ema_slow")

    def on_bar(self, bar: Bar) -> None:
        values = (
            self.ema_fast[0],
            self.ema_slow[0],
            self.ema_fast[1],
            self.ema_slow[1],
        )
        if any(v is None for v in values):
            return  # 预热期
        fast_now, slow_now, fast_prev, slow_prev = values
        position = self.get_position(bar.symbol)
        if fast_prev <= slow_prev and fast_now > slow_now and position == 0:
            self.order_target_percent(target_percent=0.9, symbol=bar.symbol)
        elif fast_prev >= slow_prev and fast_now < slow_now and position > 0:
            self.order_target_percent(target_percent=0.0, symbol=bar.symbol)
```

## 多值指标：布林带、MACD 等

一次给出几条线的指标，声明时用 `outputs=` 给各分量起名，再按名字取值，写法与单值指标相同（`[0]` 当前值、`[1]` 上一根、预热期为 `None`）。分量的个数和顺序由指标决定，名字自己起：

- `BollingerBands(period, multiplier)`：依次是上轨、中轨、下轨。
- `MACD(fast_period, slow_period, signal_period)`：依次是 DIF、DEA、柱。

其他多值指标同样用 `outputs=` 起名后按名字取，不需要另查分量的属性名。

下面的示例同样是单标的写法；多标的时把指标实例换成 `factory=lambda: MACD(12, 26, 9)`，`outputs=` 照常写。

```python
from akquant import MACD, Bar, BollingerBands, Strategy


class BollMacdStrategy(Strategy):
    """收盘跌破下轨且 MACD 柱回升时买入, 突破上轨卖出."""

    def on_start(self) -> None:
        self.boll = self.I(
            BollingerBands(20, 2.0), name="boll", outputs=("upper", "middle", "lower")
        )
        self.macd = self.I(MACD(12, 26, 9), name="macd", outputs=("dif", "dea", "hist"))

    def on_bar(self, bar: Bar) -> None:
        upper, lower = self.boll.upper[0], self.boll.lower[0]
        hist_now, hist_prev = self.macd.hist[0], self.macd.hist[1]
        if upper is None or lower is None or hist_prev is None:
            return  # 预热期
        position = self.get_position(bar.symbol)
        if bar.close < lower and hist_now > hist_prev and position == 0:
            self.order_target_percent(target_percent=0.9, symbol=bar.symbol)
        elif bar.close > upper and position > 0:
            self.order_target_percent(target_percent=0.0, symbol=bar.symbol)
```

## 多标的：用 factory= 声明

标的多于一个时，增量指标用 `factory=` 声明，取值分两种情况：

- 在 `on_bar` / `on_tick` 里，`self.ema[0]` 就是当前这根 bar 所属标的的值，写法与单标的相同。
- 在 `on_bars`、`on_timer`、`on_cross_section` 里，用 `self.ema.of(symbol)[0]` 指明标的；多值指标写 `self.macd.of(symbol).hist[0]`。

```python
from akquant import EMA, BarBatch, Strategy


class MultiSymbolTrendStrategy(Strategy):
    """每个标的各算一条均线: 收盘在均线上方持有, 跌破则清仓."""

    def on_start(self) -> None:
        # 每个标的各建一个 EMA(20); 写成 self.I(EMA(20), name="ema") 会报错
        self.ema = self.I(factory=lambda: EMA(20), name="ema")

    def on_bars(self, batch: BarBatch) -> None:
        for bar in batch.bars:
            value = self.ema.of(bar.symbol)[0]
            if value is None:
                continue  # 该标的还在预热期
            position = self.get_position(bar.symbol)
            if bar.close > value and position == 0:
                self.order_target_percent(target_percent=0.2, symbol=bar.symbol)
            elif bar.close < value and position > 0:
                self.order_target_percent(target_percent=0.0, symbol=bar.symbol)
```
