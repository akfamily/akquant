# 风险限额：strategy_max_* 与 risk_config

限价单、止损、仓位管理之外，AKQuant 还有两层运行级风控，都在 `run_backtest` / `run_live` 的参数里；本服务的 `run_backtest` 可以把它们放进 `config` 字典。

## 策略级限额（按策略 id）

`strategy_max_order_value`、`strategy_max_order_size`、`strategy_max_position_size`、`strategy_max_daily_loss`、`strategy_max_drawdown` 都是「策略 id → 上限」的字典：

```json
{
  "strategy_id": "demo",
  "strategy_max_order_value": {"demo": 200000},
  "strategy_max_position_size": {"demo": 10000},
  "strategy_max_daily_loss": {"demo": 5000},
  "strategy_max_drawdown": {"demo": 20000}
}
```

- 键必须是本次运行已配置的策略 id：单策略不传 `strategy_id` 时是 `"_default"`，传了就是传入的值；写错的键会直接报错（含未知 id 列表），不会静默忽略。
- `strategy_max_order_value` 是单笔下单金额上限（按委托价或最新价折成金额），`strategy_max_order_size` 是单笔数量上限，`strategy_max_position_size` 是净持仓数量上限。
- `strategy_max_daily_loss` 与 `strategy_max_drawdown` 的单位是**金额**，不是比例：分别是当日亏损额、从策略盈亏峰值回撤的金额。
- 这两项超限后，该策略的**所有**委托都被拒绝，**平仓单也不例外**（拒单原因形如 `Risk: Strategy _default drawdown 2000 exceeds strategy limit 500`），所以它们不是止损：持仓会留在手里。日亏损按交易日重置，次日恢复下单；回撤要等盈亏回到峰值附近才恢复。要在亏损时平仓，请在策略里自己止损，或用账户级 `risk_config`。
- 被拒的委托不抛异常，状态为 `rejected`；用 `get_run_details(run_id, "orders")` 看 `reject_reason`。

## 账户级风控（risk_config）

`risk_config` 传一个字典，覆盖 `RiskConfig` 的字段（未给的取默认值），作用于整个账户：

- 资金与下单：`active`（总开关）、`check_cash`、`safety_margin`、`max_order_size`、`max_order_value`、`max_position_size`；
- 仓位与回撤：`max_position_pct`、`max_account_drawdown`、`max_daily_loss`、`stop_loss_threshold`（这里的回撤/亏损是比例，如 `0.2` 表示 20%）；
- 限制名单：`restricted_list`（禁止交易的标的列表）；
- 账户模式：`account_mode`（`"cash"` / `"margin"`）、`enable_short_sell` 与融资融券相关参数。

策略级限额按策略 id 分别计算；`risk_config` 是账户级，策略级限额不会因为 `risk_config` 有值而失效，两层同时生效。

## 策略内自检

需要在「下单之前」按自己的口径判断（例如组合 Greeks、价差、资金占用）时，最直接的做法是在策略里先算再决定是否下单：

```python
from akquant import FloatParam, Strategy


class CapPositionStrategy(Strategy):
    """持仓市值超过总权益的 max_weight 时不再加仓."""

    max_weight = FloatParam(0.5)

    def on_bar(self, bar) -> None:
        equity = self.stats.equity or 0.0
        position = self.get_position(bar.symbol)
        if equity <= 0 or position * bar.close >= equity * self.params.max_weight:
            return
        self.buy(symbol=bar.symbol, quantity=100)
```

这些判断只能看到本策略自己的视角；需要在下单那一刻统一拦截（含 bracket 子单、本地止损转报）时，Python API 提供 `run_backtest(..., pre_trade_checks=[check])` / `run_live(..., pre_trade_checks=[check])`，一条检查是 `check(order, strategy) -> Optional[str]`，返回字符串即拒单原因。本服务的 `run_backtest` 不能把函数作为 JSON 配置传入，如需这一层请在 Python API 里跑；写法见 `examples/83_option_greek_limits.py`。
