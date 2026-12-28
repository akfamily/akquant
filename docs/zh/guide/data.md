# 数据准备与加载指南 (Data Guide)

数据是量化回测的基石。AKQuant 作为一个高性能回测框架，对数据的格式和质量有一定的要求。本文档将详细介绍如何准备、清洗和加载数据，以确保回测的顺利进行。

## 1. 数据格式标准 (Data Format)

AKQuant 的核心引擎（Rust）和 Python 接口层主要通过 `pandas.DataFrame` 或 `List[Bar]` 进行交互。最推荐的方式是使用 **Pandas DataFrame**。

除 pandas 外，`run_backtest(data=...)` 也接受 **`polars.DataFrame` / `polars.LazyFrame` / `pyarrow.Table`** 作为一等输入（内部会零成本转为 pandas 数据路径），无需你手动 `.to_pandas()`。polars 是选装依赖，需另行安装 `pip install "akquant[factor]"`（或 `pip install polars`）；未安装时只会影响 polars 输入与因子引擎：

```python
import polars as pl
from akquant import run_backtest

pldf = pl.read_parquet("000001.parquet")
result = run_backtest(data=pldf, strategy=MyStrategy, symbols="000001.SZ")
```

### 1.1 必需列 (Required Columns)

你的 DataFrame **必须** 包含以下列（列名不区分大小写，但在内部会被转换为小写）：

| 列名 (Column) | 类型 (Type) | 说明 |
| :--- | :--- | :--- |
| `date` / `time` / `datetime` | `datetime64[ns]` | 时间戳索引。必须是 Pandas 的 datetime 类型。时间戳是 bar 的**区间终点**（如 09:31 的分钟 bar 覆盖 (09:30, 09:31]）。 |
| `open` | `float` | 开盘价 |
| `high` | `float` | 最高价 |
| `low` | `float` | 最低价 |
| `close` | `float` | 收盘价 |
| `volume` | `float` | 成交量 |
| `symbol` | `str` | 标的代码 (如 "000001", "AAPL") |

**注意：**

1.  **列名标准化**：建议在传入前将列名统一重命名为英文小写（如 `open`, `close`）。
2.  **日线时间戳**：只有日期（本地 0 点）的日线会自动改写到该交易日的收盘时刻（A 股 15:00），bar 区间覆盖整个交易日，无需传 `freq`；日期里含非交易日（如周末）时告警一次，该行改写后归入下一交易日，且时段为闭市、不撮合，挂单顺延到下一交易日的 bar 成交。这一改写只针对 DataFrame 与 Bar 列表输入；`DataFeed` 输入按原样使用，只有日期的数据请改用 DataFrame/Bar 列表，或把时间戳打在交易日收盘并传 `freq="1d"`。打在 15:00 等非 0 点时刻的日线不传 `freq` 时也会自动识别，补“时间戳−24h”的 bar 区间（与只有日期的数据同口径）：时段按连续竞价，市价单按下一根开盘价成交，与传 `freq="1d"` 一致，并告警一次建议显式声明周期。判据是同一标的行数 ≥2、相邻时间戳间隔 ≥20 小时、没有本地 0 点的行，且出现过的每个时刻都不落在连续竞价（期货日盘 15:00 不触发）；各根的时刻不必相同，半日市提前收盘的数据同样识别。单根数据、混有本地 0 点或盘中时刻的数据识别不了，仍按“时间戳前 1ns”判时段。时间戳不改写：打在 08:00、16:00 等非收盘时刻的日线同样补区间并按下一根开盘价成交（此前落在闭市、订单不成交）。调用方自建的 `DataFeed` 里没带区间的这类 K 线同样识别并补区间，自带 `interval_start` 的不覆盖。
3.  **分钟线等其他周期**：可传 `run_backtest(freq="1min")` 等声明周期，引擎据此填 bar 的区间起点 `interval_start`，`subscribe_bars` 窗口也能即时闭合。
4.  **周、月、季、年线**：不必先 resample，直接传 `run_backtest(freq="1w")`（月、季、年为 `"1mon"`、`"1q"`、`"1y"`）。时间戳打在该周期最后一个交易日的收盘时刻（如周五 15:00；节假日提前收盘的周打在当周最后一个交易日），只有日期的数据同样先改写到收盘时刻。每根 bar 的区间取同一品种上一根 bar 的时间戳到本根时间戳，第一根取名义长度（周 7 天、月 31 天、季 92 天、年 366 天），因此整根按连续竞价撮合：市价单按下一根开盘价成交，挂单按最高、最低价比对。不传 `freq` 时 15:00 打戳的周、月线同样识别并补“时间戳−24h”的区间：时段按连续竞价，市价单按下一根开盘价成交、挂单按最高最低价比对，与显式传周期一致（引擎告警一次）；但区间长度不等于真实周期，需要按周、月窗口聚合时仍应显式传 `freq`。这类数据上不支持再用 `subscribe_bars` 声明窗口周期。
5.  **Symbol 列**：**多标的数据必须带标的列**，否则所有标的的 bar 会被压进一条时间序列（指标与撮合结果都不正确）。列名可以是 `symbol`、`股票代码`、`code`、`ticker` 之一（AKShare 原生的 `股票代码` 直接可用，无需重命名）；推荐统一用 `symbol`。识别不到标的列、却检测到同一时间戳存在多行时，回测会打 `WARNING` 提示已退化为单标的。单标的数据可以省略该列（此时引擎按单一标的处理，不会告警）。

### 1.2 索引 (Index)

*   DataFrame 的索引可以是默认的整数索引，也可以是 `DatetimeIndex`。
*   如果使用 `DatetimeIndex`，AKQuant 会自动将其作为时间列。
*   **排序**：数据必须按时间**升序**排列（旧 -> 新）。

---

## 2. 数据获取与加载示例

### 2.1 从 CSV 加载

这是最常见的方式。假设你有一个 `data.csv` 文件。

```python
import pandas as pd
from akquant import run_backtest

# 1. 读取 CSV
df = pd.read_csv("data.csv")

# 2. 转换时间列
# 必须确保时间列是 datetime 类型，而不是字符串
df['date'] = pd.to_datetime(df['date'])

# 3. 确保列名正确
# 假设 CSV 列名是 "Date", "Open", ...
df.columns = [c.lower() for c in df.columns]

# 4. 添加 symbol 列 (如果 CSV 中没有)
if 'symbol' not in df.columns:
    df['symbol'] = "DEMO_TICKER"

# 5. 排序
df = df.sort_values('date').reset_index(drop=True)

# 6. 传入回测
# result = run_backtest(data=df, ...)
```

多品种文件导入（如对接平台导出的固定 7 列格式：`date`/`symbol`/`open`/`high`/
`low`/`close`/`volume`，`symbol` 去后缀纯数字、`date` 为 naive 东八区时间）的完整
可运行示例见 [`examples/70_csv_multi_symbol_import_demo.py`](https://github.com/akfamily/akquant/blob/main/examples/70_csv_multi_symbol_import_demo.py)：脚本会自带一份临时 CSV，演示「文件长什么样」与「怎么读」，并点出
`symbol` 去后缀口径、naive 时区、多标 `concat`、以及 `pd.read_csv` 对纯数字
symbol 丢前导 0 这几个常见坑。

### 2.2 使用 AKShare (A股数据)

[AKShare](https://github.com/akfamily/akshare) 是一个非常强大的开源财经数据接口库。

```python
import akshare as ak
import pandas as pd

# 1. 下载数据 (以前复权为例)
# 新浪数据源，代码需带市场前缀 (sh/sz/bj); adjust="qfq" 前复权
# 返回英文列名 date/open/high/low/close/volume/...，成交量单位是“股”
df = ak.stock_zh_a_hist_sina(symbol="sz000001", start_date="20200101", end_date="20231231", adjust="qfq")

# 2. 类型转换
df['date'] = pd.to_datetime(df['date'])
df['symbol'] = "000001"

# 3. 筛选列
df = df[["date", "open", "high", "low", "close", "volume", "symbol"]]
```

### 2.3 使用 yfinance (美股数据)

```python
import yfinance as yf

# 1. 下载数据
df = yf.download("AAPL", start="2020-01-01", end="2023-12-31")

# yfinance 返回 MultiIndex 列 (如果下载多股) 或大写列名
# 这里简化处理单股情况
df.columns = [c.lower() for c in df.columns]
df = df.reset_index() # 将 Date 索引变成列
df = df.rename(columns={"date": "date"}) # 确保是 date

df['symbol'] = "AAPL"
```

### 2.4 使用 DataFeedAdapter + 多时间框聚合

如果你希望把“数据加载 + 重采样/重放”封装在同一入口，可以直接使用 `DataFeedAdapter`：
若要在**策略内**消费多周期（含实盘），请用 `subscribe_bars`，见 [多周期策略](../advanced/multi_timeframe_feed_api.md)；本节的 resample/replay 是离线数据编排。

```python
import akquant as aq

base = aq.CSVFeedAdapter(path_template="/data/{symbol}.csv")

feed_15m = base.resample(freq="15min", emit_partial=False)  # 引擎窗口聚合，与 subscribe_bars 一致
feed_1h = base.replay(
    freq="1h",
    align="session",            # session（引擎窗口聚合）| global（pandas 全局时钟）
    emit_partial=False,
    # 不传 session_windows：按品种时段表的交易块切分，与 subscribe_bars 一致
)

result = aq.run_backtest(
    data=feed_1h,
    strategy=MyStrategy,
    symbols="000001",
    show_progress=False,
)
```

参数语义：

*   `resample` 与 `align="session"` 走引擎窗口聚合器（与 `subscribe_bars`、`BarGenerator` 同一实现）：日内按交易日与交易块切分，日/周/月按交易日切分；`freq` 支持 `Nmin`/`Nh`/`1d`/`1w`/`1mon`（也接受 `1D`/`1W`/`1ME`），固定右闭右标。
*   `align="session"`：按交易日与交易块分区（默认按品种时段表）；手写 `session_windows` 同样交给引擎聚合器（覆盖时段表）。
*   `align="global"`：按 pandas 全局时钟在请求时区聚合，不按交易日/时段切段，支持任意 pandas 周期与 `label`/`closed`；不接受时段相关参数。

### 2.5 直接使用 `DataFeed`

如果你希望显式控制“数据如何进入引擎”，可以直接使用 `DataFeed`，而不必先转成 `DataFrame`：

```python
import akquant as aq

feed = aq.DataFeed.from_csv("/data/000001.csv", "000001.SZ")

result = aq.run_backtest(
    data=feed,
    strategy=MyStrategy,
    symbols="000001.SZ",
    show_progress=False,
)
```

实时场景则可以创建可写入的 live feed：

```python
import akquant as aq

feed = aq.DataFeed.create_live()
feed.add_tick(aq.Tick(...))
```

补充说明：

*   `DataFeed.from_csv(...)` 适合让 AKQuant 直接从 CSV 事件流读取数据。
*   `DataFeed.from_parquet(...)` 适合**超大数据集的有界内存（out-of-core）流式回测**（见 2.6）。
*   `add_bar(...)` / `add_bars(...)` / `add_arrays(...)` 适合你已经在 Python 侧拿到标准化行情对象或数组。
*   如果 CSV 或数组里出现非法浮点值，Rust 侧会发出 warning，并通过 AKQuant 的 Python `logging` 输出，而不是静默吞掉。

### 2.6 超大数据集：out-of-core 流式回测

当数据大到无法一次性放进内存（例如全市场多年分钟线）时，可用 **流式 Parquet 数据源**：数据按块从磁盘读取，回测**峰值内存与数据总量无关**（有界内存）。

第一步，用 `write_canonical_parquet` 把任意来源（pandas / polars / pyarrow / `List[Bar]`）规范化为可流式读取的 Parquet（列 `timestamp` 为纳秒 UTC 整数、按时间升序、zstd 压缩；含 `symbol` 列即天然支持多标的）：

```python
import akquant as aq

# 任意来源 -> 规范 parquet（可多标的，单文件按时间全局排序）
aq.write_canonical_parquet(df, "market.parquet")
```

第二步，用 `DataFeed.from_parquet` 流式喂给回测：

```python
import akquant as aq

feed = aq.DataFeed.from_parquet("market.parquet", chunk_size=65536)
result = aq.run_backtest(
    data=feed,
    strategy=MyStrategy,
    symbols=["000001.SZ", "600000.SH"],  # 多标的
    show_progress=False,
)
```

要点：

*   规范 Parquet 需**按 `timestamp` 升序**；`write_canonical_parquet` 会自动排序。
*   `chunk_size` 控制每次读取的行数（默认 65536），即内存上界的量级。
*   多标的只需在同一个按时间排序、带 `symbol` 列的文件里；流式源会按时间序跨标的产出。
*   流式模式下**结果仍在内存累积**（资金曲线、成交等），若要跑到"数千万根 bar"，数据侧已有界，引擎侧吞吐是另一维度的优化。
*   仓库内 `scripts/stress_out_of_core.py` 提供了峰值内存实测脚本。

### 2.7 Tick 输入

`run_backtest(data=...)` 除了 `Bar` 列表，还接受三种形态：

*   **纯 bar**：`data=[Bar, Bar, ...]`（既有用法）。
*   **纯 tick**：`data=[Tick, Tick, ...]`。
*   **混合列表**：`data=[Bar, Tick, ...]`，`Bar` 与 `Tick` 任意顺序排列，AKQuant 会各自按时间戳升序拆分后再送入引擎。

```python
import akquant as aq

# 时间戳必须是真实纳秒；Bar/Tick 构造器会把 < 1e10 的时间戳乘 1e9，
# 传小整数(如 100)会被静默改写，不要图省事。
ticks = [
    aq.Tick(timestamp=1704164400_000000000, price=10.00, volume=100, symbol="600000"),
    aq.Tick(timestamp=1704164403_000000000, price=10.02, volume=200, symbol="600000"),
    aq.Tick(timestamp=1704164407_000000000, price=10.01, volume=150, symbol="600000"),
]


class TickStrategy(aq.Strategy):
    def on_start(self):
        self.set_history_depth(5)

    def on_tick(self, tick):
        prices = self.get_history(2, tick.symbol, "close")
        print(tick.symbol, tick.price, prices)


result = aq.run_backtest(
    data=ticks,
    strategy=TickStrategy(),
    symbols=["600000"],
    show_progress=False,
)
```

**纯 tick 模式的能力边界：**

*   触发 `on_tick`，**不**触发 `on_bar`。
*   `get_history` / `get_history_fields` / `get_history_timestamps` / `get_history_df` / `get_rolling_data` 可用，返回**成交价序列**：tick 有自己独立的一条历史序列（不再与 bar 共用缓冲区），省略 `freq`（纯 tick 场景没有歧义，不要求显式指定）等价于 `freq='tick'` 的默认取数路径，`get_history(count, symbol, "close")` 等价于取最近若干笔成交价。`get_history_timestamps(freq='tick')`（或纯 tick 会话省略 `freq`）返回逐笔时间；纯 tick 会话省略 `freq` 时 `get_history_df(..., include_timestamp=True)` 也可附上逐笔时间列。
    该独立序列内部仍按 `open=high=low=close=price` 存储（历史包袱：与 bar 共用同一存储结构），但**只有显式传 `freq='tick'` 时**才会在 Python 层校验 `field`——此时请求 `open`/`high`/`low` 会抛 `ValueError`（tick 没有真正的高低开盘价，可用字段为 `price`/`close`/`volume`）；`get_history_df` / `get_rolling_data` 固定取 OHLCV 五字段，故显式传 `freq='tick'` 调用它们必然报错，纯 tick 场景请省略 `freq` 或改用 `get_history(freq='tick', field='price')`。若该 symbol 同时存在 bar 来源（见下面的 `freq` 聚合，或 [API 参考](../reference/api.md) 中 `get_history` 关于 `freq` 参数的双流说明），省略 `freq` 时按当前所处的回调自动定档（`on_bar` 里取 bar、`on_tick` 里取 tick）；在行情回调之外（如 `on_timer`）则因两条序列并存而报错，要求显式传 `freq='tick'` / `freq='bar'`。
*   增量指标（`self.I(aq.SMA(20), ...)` 这类有 `update()` 的对象）的**单值模式**可用：`source` 取 `open`/`high`/`low`/`close` 均返回成交价，取 `volume` 返回单笔量；`close_volume` 模式同样可用。
*   增量指标的 `input_mode` 为 `"hl"` / `"hlc"` / `"ohlc"` 时，tick 的最高/最低价恒等于成交价，ATR、振幅等依赖真实 H/L 的指标在这类数据上只会恒为 0。若该标的**同时**有 bar 来源（混合输入，或配合下面的 `freq` 把 tick 聚合成 bar），这类指标由 bar 驱动正常工作，tick 本身对它们静默跳过；只有当某个标的**全程只有 tick、从未有过任何 bar** 时，AKQuant 才会在会话结束时抛 `StrategyConfigurationError`（`ValueError` 的子类，异常会穿透到 `run_backtest` 的调用方，不会被日志吞掉）——此时才是真正只能拿到恒为 0 的误导结果，故显式报错而非静默给出。
*   输入含任意 `Tick`（**纯 tick 或混合皆然**）+ 策略里**声明过向量化预计算指标**（即 `self.I(PrecomputedIndicator(...))`）会抛 `ValueError`：归一后走 `DataFeed` 分支，该分支不构建预计算指标所需的 DataFrame。护栏有两条判据，都满足才报错：一是「是否有 tick」（与是否同时有 bar 无关），二是「是否真的声明过向量化预计算指标」（只传增量指标的策略不受影响）。报错文案为「已声明的向量化预计算指标不支持含 Tick 的输入: ...请改用增量指标 self.I(aq.SMA(20), ...)...」。需要指标时改用增量指标，或用下面的 `freq` 把 tick 聚合成 bar。

**用 `freq` 把 tick 聚合成 bar：**

```python
result = aq.run_backtest(
    data=ticks,
    freq="1min",
    strategy=MyStrategy(),
    symbols=["600000"],
    show_progress=False,
)
```

传入 `freq` 后，原始 tick 仍照常投递给 `on_tick`，同时把 tick 聚合成 bar 投递给 `on_bar`，从而拿到完整 OHLC 语义与全部指标（含 ATR 等 H/L 类）。要点：

*   词汇与 `feed_adapter.resample(freq=...)` 一致，但 tick 聚合**只支持整数分钟**（`"1min"` / `"5min"` / `"1h"`）；`"30s"` 等非整分周期会抛 `ValueError` 并指向 `feed_adapter.replay(freq=..., align="global")`，不会静默取整。（bar 数据传 `freq` 是声明周期，还支持 `"1d"` 与 `"1w"`、`"1mon"`、`"1q"`、`"1y"`，见本页 1.1 节。）
*   适配层按**单笔口径**声明 `volume`（即每个 `Tick.volume` 就是这一笔的成交量，不是累计量），聚合器把区间内所有 tick 的 volume 直接求和写入合成 bar 的 `volume`。
*   分桶右闭：区间为 `(S, E]`，恰在整分 `E` 的 tick 归以它结尾的 bar（09:31:00 的 tick 属于 09:30～09:31 这根）。桶边界按交易时段切：股票、基金、期权从连续竞价起点（09:30、13:00）起算、不跨午休，`freq="60min"` 得到 10:30、11:30、14:00、15:00 四根，与 `subscribe_bars("1h")`、实盘网关合成的 bar 一致；开盘集合竞价的 tick 并入首根，`freq="1min"` 时单独成一根 09:30 的 bar。期货与自定义时段表、交易时段之外的 tick 按整点切。合成 bar 的时间戳打在**区间终点 E**，并带 `interval_start = S`，而非区间起点：回测把合成 bar 与源 tick 放进同一个 feed 再按时间戳排序，若用区间起点，bar 会排到形成它的 tick **之前**，策略读到的 high/low/close 会是尚未发生的未来数据；打在区间终点保证 bar 不早于其所有源 tick。
*   回测里数据在区间中途结束时，末尾未满一个周期的 tick 不会产生 bar（回测不做收尾 flush）。实盘网关迟迟没有下一区间的 tick 时，在区间终点后宽限 2 秒补发；收盘那根 bar 例外，会并入收盘后 `day_close_delay − 5` 秒内的 tick，在这段宽限结束后 2 秒补发（见 [API 参考](../reference/api.md#live-timezone-sessions)）。tick 与 bar 双流下，同品种的宽限 tick 先于这根收盘 bar 推给策略，于是收盘 bar（时间戳为收盘）晚于时间戳更大的宽限 tick 到达，回调里看到的时间戳会倒退一次。

---

## 3. 多标的数据 (Multi-Symbol Data)

如果你需要同时回测多只股票（例如全市场选股策略），有两种方式传入数据：

### 方式 A：单一 DataFrame (推荐)

将所有股票的数据拼接成一个巨大的 DataFrame。

```python
# 假设 df_a, df_b 是两只股票的数据
df_all = pd.concat([df_a, df_b])

# 必须按时间排序！AKQuant 是事件驱动引擎，按时间流推送数据
df_all = df_all.sort_values(['date', 'symbol'])

# run_backtest(data=df_all, ...)
```

### 方式 B：字典 (Dict of DataFrames)

```python
data_map = {
    "AAPL": df_aapl,
    "MSFT": df_msft
}

# run_backtest(data=data_map, ...)
# 引擎内部会自动将其合并并排序
```

---

## 4. 高级话题

### 4.1 预热期数据 (Warmup Period)

在计算技术指标（如 MA60, MACD）时，通过 `warmup_period` 机制，AKQuant 允许策略在正式交易前先“消化”一段历史数据。

*   **问题**：如果策略第一天就要计算 MA60，但只传入了从回测开始日期的数据，前 59 天是无法计算指标的。
*   **解决**：确保传入的数据比 `start_time` (回测开始时间) 更早一些。
*   **配置**：在策略中设置 `warmup_period = 60`，引擎会让**每个标的各自**先积累 60 根 Bar 仅用于更新指标，期间不触发 `on_bar` 交易逻辑。
*   **多标的**：门槛按标的**独立**计算——标的 A 自己攒够 60 根就开始交易，不必等标的 B。因此 `warmup_period` 直接按指标窗口设定（如 `self.warmup_period = self.params.long_window + 1`），**不需要**乘以标的数量。

### 4.2 历史数据获取 (`get_history`)

在策略中，你可以随时获取过去 N 天的行情数据。

*   `self.get_history(count, symbol, field)`: 返回 `numpy.ndarray`，是对 Rust 滚动缓冲的一次**安全快照拷贝**（并非零拷贝——底层为可变环形缓冲，返回视图会在下一根 Bar 后失效，故按拷贝返回）。窗口通常很小，拷贝开销可忽略。
*   `self.get_history_fields(count, symbol, fields)` / `self.get_history_df(count, symbol)`: 一次跨界批量取回多字段，避免逐字段多次调用的边界开销，语义与逐字段 `get_history` 完全一致。
*   `self.get_history_df(count, symbol)`: 返回 `pd.DataFrame`，方便使用 Pandas 计算。
*   `self.get_history_timestamps(count, symbol)`: 返回策略时区的 `pd.DatetimeIndex`，与历史数值逐行对齐；支持 bar、tick 和已订阅的全部窗口周期，`freq` 语义同 `get_history`。
*   `self.get_history_df(count, symbol, *, include_timestamp=False)`: 默认仍返回 OHLCV 五列 + `RangeIndex`；显式开启后在首列增加 `timestamp` 列，方便在 Pandas 里按时间对齐或展示。

**注意**：`get_history` 获取的是**当前时刻之前**的数据，不包含当前 Bar（为了避免未来函数）。如果需要包含当前 Bar 的数据参与计算，可以手动 append。

取时间戳与带时间列的 DataFrame 示例（周线窗口需先用 `subscribe_bars("1w")` 订阅）：

```python
class WeeklyLabelStrategy(Strategy):
    def on_start(self) -> None:
        self.subscribe_bars("1w")

    def on_bar(self, bar: Bar) -> None:
        # 与 get_history 逐行对齐, 预热不足时左侧补 NaT
        labels = self.get_history_timestamps(3, bar.symbol, freq="1w")
        closes = self.get_history(3, bar.symbol, "close", freq="1w")
        # 等价写法: 直接在 DataFrame 首列带上 timestamp
        df = self.get_history_df(3, bar.symbol, freq="1w", include_timestamp=True)
        if len(df) and df["timestamp"].iloc[-1] == labels[-1]:
            print(df, closes[-1])
```

### 4.3 时区 (Timezone)

AKQuant 内部统一使用 UTC 时间戳。
如果你的数据是本地时间（如北京时间），请在 `run_backtest` 中指定 `timezone="Asia/Shanghai"`。
如果你直接调用 `ParquetDataCatalog.read(start_time=..., end_time=...)`，传入的 naive 时间边界以及 Parquet 中存的 naive 索引，都会按该 `timezone`（未显式传入时默认为 `Asia/Shanghai`）解释。
更多详情请参考 [时区处理指南](../advanced/timezone.md)。

### 4.4 外部数据按可得时间对齐 (Point-in-Time Join)

情绪分数、公告、财报、评级这类外部数据有两个时间：它**描述的日期**，和它**实际被拿到的时刻**。按日期把它拼到 K 线上，会把收盘之后才出现的数据贴到当天的 K 线上，回测就用到了当时还不知道的信息（前视偏差）。

正确做法是按可得时间对齐：每根 K 线只匹配在它**结束之前**已经拿到的、最新的一条记录。准备两样东西：

*   **K 线的结束时刻**：日线的时间戳只有日期，需要自己补一列（如 A 股日线为当天 15:00），并带时区。
*   **外部数据的采集时刻**：数据落地时就打上时间戳（建议 UTC），只追加、不改写。数据供应商给出的统计日期、统计区间不是可得时间，不能用来对齐。

```python
import pandas as pd

# bars: timestamp/open/high/low/close/volume/symbol
bars["bar_end"] = (
    (bars["timestamp"] + pd.Timedelta(hours=15))
    .dt.tz_localize("Asia/Shanghai")
    .dt.tz_convert("UTC")
)

# snapshots: symbol / observed_at(UTC 采集时刻) / sentiment(可为空)
joined = pd.merge_asof(
    bars.sort_values("bar_end"),
    snapshots.sort_values("observed_at")[["symbol", "observed_at", "sentiment"]],
    left_on="bar_end",
    right_on="observed_at",
    by="symbol",                      # 各标的各自匹配
    direction="backward",             # 只往回找
    allow_exact_matches=False,        # 采集时刻必须严格早于 K 线结束
    tolerance=pd.Timedelta(days=3),   # 太旧的记录不再沿用
)

# 回测只需要 OHLCV 与数值列，对齐用的时间列去掉
data = joined.drop(columns=["bar_end", "observed_at"]).sort_values(
    ["symbol", "timestamp"]
)
```

几点约定：

*   15:05 才采到的记录不会匹配到当天 15:00 收盘的 K 线，只能从下一根开始生效。
*   没匹配上、或匹配到的记录本身没有分数，结果都是 `NaN`；实测为 `0` 的仍是 `0`。不要用 `fillna(0)` 把两者混在一起。
*   `merge_asof` 要求两边都按对齐键升序排列，且两边时区一致。

对齐后的数值列会随 K 线进入引擎，策略里从 `bar.extra` 读取：

```python
import math

def on_bar(self, bar):
    score = bar.extra.get("sentiment", float("nan"))
    if math.isnan(score):
        return  # 这根 K 线没有可用分数
    ...
```

在 `on_bar` 里据此下单，订单按默认撮合规则在下一根 K 线成交，时间上是自洽的。完整可运行的对比示例（含按日期拼接的反例）见 [82_point_in_time_join.py](https://github.com/akfamily/akquant/blob/main/examples/82_point_in_time_join.py)。
