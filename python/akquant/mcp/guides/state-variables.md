# 实盘状态变量：state_variables 与 save_state

实盘进程重启后，策略自己的变量默认从头开始。把要跨会话保留的属性名列进 `state_variables`，并给 `run_live` 传 `state_store`，框架会在会话结束时、以及每批成交回调之后自动保存，下一次会话在 `on_start` 之后恢复。回测里 `state_variables` 不起作用，`save_state()` 返回 `False`。

## 写法

```python
from akquant import Strategy


class PhaseStrategy(Strategy):
    """用 phase 记录进度; 重启后从上次的位置继续."""

    state_variables = ("phase",)

    def on_start(self) -> None:
        self.phase = "idle"  # 初值; 上次会话保存过时会被覆盖

    def on_bar(self, bar) -> None:
        if self.phase == "idle":
            self.buy(symbol=bar.symbol, quantity=100)
            self.phase = "entered"
            self.save_state()  # 下单后立即落盘, 不等成交回调
```

启动实盘时把存储位置一起传进去：

```text
run_live(strategy_cls=PhaseStrategy, ..., state_store="state/phase.json")
```

`state_store` 也可以是实现了 `StateStore` 协议（`load()` / `save()`）的对象；内置的 `JsonFileStateStore` 用临时文件 + 原子替换写入，进程中途被杀不会留下半个文件。

## 规则与限制

- **只保存列出的属性**。没列进 `state_variables` 的变量重启后回到 `on_start` 里的初值。
- **取值须能无损写入 JSON**：数、字符串、布尔、`None`、列表、字符串键的字典。元组、整数键的字典、`NaN`、numpy 标量、枚举都不能保存；启动时校验不通过会中止会话并记一条 CRITICAL 日志（已有存档保持原样，不会被覆盖）。
- **持仓与资金以柜台为准**：状态存储不保存持仓、资金、委托。重启后先用 `self.get_position()` 与状态变量核对，再决定是否补单。
- **手动保存的时机**：默认在每批成交回调后保存。改了状态但没有成交（如刚下单、阶段标记已变）时，调 `self.save_state()` 立即落盘。
- **多槽位策略各自独立**：每个策略实例按自己的 `state_variables` 保存与恢复。

完整的行为与限制（含启动失败处理、存储格式版本）见 API 参考的 `run_live(state_store=...)` 一节。
