# 期权：self.option 与 Greeks

`self.option` 是绑定当前策略实例的期权入口，回测、模拟盘、实盘共用：定价、隐含波动率、Greeks、选合约都走它，不要自己重算。

## 前提：合约元数据

期权合约必须带元数据：`InstrumentConfig(symbol=..., asset_type="OPTION", option_type="CALL" 或 "PUT", strike_price=..., expiry_date=YYYYMMDD, underlying_symbol=..., multiplier=...)`，标的期货也要登记（`asset_type="FUTURES"`）：

- Python 回测：`run_backtest(..., config=BacktestConfig(instruments_config=[...]))`；
- 实盘：`run_live(instruments=...)`。

完整写法见 `examples/81_option_chain_greeks.py`（期权链与 Greeks）和 `examples/83_option_greek_limits.py`（Greeks 限额）。本服务的 `run_backtest` 只接受 JSON 配置，暂不能传合约元数据；期权策略可以照本篇写法编写，验证请在 Python API 里跑。

## 读取合约与希腊值

| 方法 | 用途 |
|---|---|
| `self.option.expiries(underlying)` | 该标的已登记期权的到期日（YYYYMMDD），升序 |
| `self.option.contracts(underlying, expiry=None, option_type=None)` | 合约列表，`option_type` 取 `"CALL"` / `"PUT"` |
| `self.option.chain(underlying, expiry=None)` | 期权链 DataFrame，一行一个合约 |
| `self.option.days_to_expiry(symbol)` | 当前交易日到到期日的自然日数，已过期为负 |
| `self.option.greeks(symbol)` | 单个合约的 `delta/gamma/vega/theta/rho/price/implied_vol` |
| `self.option.portfolio_greeks(underlying=None)` | 组合 `delta/gamma/vega/theta/net_position_value` |
| `self.option.positions(underlying=None)` | 当前期权持仓（数量不为 0） |
| `self.option.select(underlying, expiry, delta=..., atm=...)` | 按目标 Delta 或平值档位选合约（两者只能给一个） |
| `self.option.hedge_delta(symbol, target_delta=0, ...)` | 用期货把组合 Delta 调到目标值，返回要交易的手数 |

`portfolio_greeks` 与 `positions` 都是**投影口径**：已结算持仓 + 在途委托 + 本回调刚提交的委托，同一根 bar 里连续下单不会按旧持仓重复计算。持仓里任一期权算不出 Greeks 时 `portfolio_greeks` 抛 `ValueError` 并列出每个合约的原因，不会把算不出的按 0 计入。

## 定价参数

`self.option` 的四个配置可在回调里赋值，只影响后续调用：

- `rate`：无风险利率（连续复利、年化），默认 `0.03`；
- `price_source`：`"last"`（默认）或 `"mid"`（买一卖一中间价）；
- `model`：`"black76"`（默认，欧式）或 `"baw"`（美式近似）；
- `refresh_interval`：整批定价的缓存间隔（按行情时间，秒），默认 `1.0`，设 `0` 不缓存。

## 示例：按组合 Delta 限额加仓

```python
from akquant import FloatParam, Strategy, StrParam


class DeltaBoundedStrategy(Strategy):
    """组合 Delta 超过上限时不再加仓; 减仓与对冲照常."""

    underlying = StrParam("m2701")
    delta_limit = FloatParam(150.0)

    def on_bar(self, bar) -> None:
        greeks = self.option.portfolio_greeks(self.params.underlying)
        if abs(greeks["delta"]) >= self.params.delta_limit:
            return  # 超限: 只允许减仓, 这里不再加
        if self.get_position(bar.symbol) == 0:
            self.buy(symbol=bar.symbol, quantity=100)
```

`delta` 的单位是标的报价单位（已乘持仓数量与合约乘数），`vega` 是波动率变化 1.0 时的金额（按 1 个波动率点算请除以 100）。上例在标的期货上用普通买卖演示限额开关，真实期权策略把下单标换成 `select(...)` 选出的合约即可。

## 下单前检查（Python API）

需要在下单那一刻拦截时，Python API 还提供 `run_backtest(..., pre_trade_checks=[check])` / `run_live(..., pre_trade_checks=[check])`：一条检查是 `check(order, strategy) -> Optional[str]`，返回 `None` 放行、返回字符串拒单。它在数量定出、拆开平腿之前执行，看到的是整笔逻辑委托，能拿到 `order.reduce_only` 区分减仓。完整实现（下单后敞口 = 组合投影 Greeks + 本笔委托的 Greeks，减仓与对冲放行）见 `examples/83_option_greek_limits.py`。本服务的 `run_backtest` 不能把函数作为 JSON 配置传入，等效做法是在策略里先查限额再下单（如上例）。
