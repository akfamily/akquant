# 绘图：self.draw 与 self.stats

`self.draw` 画 K 线图上的对象（线段、框、标注、折线、斐波那契、表格），`self.stats` 是当前策略的统计快照，可直接喂给 `draw.table` 做绩效表。回测复盘页面与实盘前端都能显示。

绘图对象**不是时间序列**：每个对象有 id，同 id 整体覆盖，只保留最终状态；内容没变时不会发事件，逐 bar 调用成本很低。需要每根 bar 一个新标记时，把时间戳写进 id（如 `f"x-{bar.timestamp}"`）。

## 方法

- `self.draw.line(id, p1, p2, *, symbol=None, extend="none", color=None, width=1, style="solid", pane=None)`：线段 / 射线 / 直线；`extend` 取 `"none"` / `"right"` / `"both"`，`style` 取 `"solid"` / `"dashed"` / `"dotted"`。
- `self.draw.box(id, top_left, bottom_right, *, symbol=None, border_color=None, fill_color=None, width=1, text="", pane=None)`：矩形框。
- `self.draw.label(id, point, text, *, symbol=None, style="down", color=None, text_color=None, size="normal", pane=None)`：文字标注；`style` 取 `"up"` / `"down"` / `"left"` / `"right"` / `"none"`，`size` 取 `"small"` / `"normal"` / `"large"`。
- `self.draw.polyline(id, points, *, symbol=None, closed=False, color=None, width=1, fill_color=None, style="solid", pane=None)`：折线 / 多边形。
- `self.draw.fib(id, p1, p2, *, symbol=None, color=None, pane=None)`：斐波那契回撤（0～1 的固定档位）。
- `self.draw.table(id, rows, *, header=None, symbol=None, position="top_right", precision=2, bg_color=None, border_color=None)`：屏幕固定位置的表格；`symbol="*"` 为全局表，`position` 取 `top_left` / `top_center` / `top_right` / `middle_*` / `bottom_*`。
- 图形方法的 `pane`：`0` 主图，`>=1` 本脚本内的附图编号（与 `self.I(pane=)` 同义，此时点的 `price` 是该附图刻度上的数值）。省略时 `overlay=False` 的 `aq.Indicator` 脚本取 `1`（画在自己的附图上），策略和 `overlay=True` 的脚本取 `0`。附图上必须有本脚本的指标曲线，否则图形不显示并告警；附图脚本要画在 K 线上请显式写 `pane=0`。`table` 没有 `pane`，始终在主图。
- `self.draw.delete(id, *, symbol=None)` 删除单个对象（不存在时静默）；`self.draw.clear(kind=None, *, symbol=None)` 按类型 / 标的批量清除。

坐标点写 `(时间, 价格)` 元组，如 `(bar.timestamp, bar.low)`；也可以写字典 `{"time": ..., "price": ..., "offset": 根数}`，`offset` 按根数把点向右（未来）外推，用于画预测线。多标的策略不传 `symbol` 时默认画在当前标的上。

## 未收盘 K 线（实盘）

实时会话可以重写 `on_forming_bar(bar)`，在正在形成的那一根上画图。它在 `intrabar` 指标试算之后执行：开启了 `intrabar` 的基础周期指标（`aq.Indicator` 里省略时默认开启，`aq.Strategy` 里要写 `intrabar=True`）`self.I(...)[0]` 是临时值（其余指标仍是上一根已收盘值）；`bar.timestamp` 与收盘后 `on_bar` 收到的一致。里面画的图形是临时的：下一帧没再画的会被删除、改过的恢复原样，收盘前全部回滚，再由 `on_bar` 画确认图形（多标的会话按标的隔离）。这里不能下单（抛 `RuntimeError`），回测、`replay`、历史回放不触发。

```python
import akquant as aq


class Probe(aq.Indicator, overlay=True):
    def on_forming_bar(self, bar) -> None:
        self.draw.label("now", (bar.timestamp, bar.high), "…")

    def on_bar(self, bar) -> None:
        if bar.close > bar.open:
            self.draw.label("now", (bar.timestamp, bar.high), "确认")
```

## self.stats

`self.stats` 是一次读取的快照，常用字段有 `total_return_pct`、`total_pnl`、`max_drawdown_pct`、`win_rate`、`profit_factor`、`trade_count`、`equity` 等（全部字段用 `search_api("StrategyStats")` 查）。`self.stats.as_rows()` 返回 `[名称, 数值]` 两列的二维单元格，正是 `draw.table` 的 `rows` 格式。

## 示例：标注信号并显示绩效表

```python
from akquant import Strategy


class AnnotatedStrategy(Strategy):
    """每根 bar 标一个点, 并维护一张全局绩效表."""

    def on_bar(self, bar) -> None:
        self.draw.label(
            f"mark-{bar.timestamp}",
            (bar.timestamp, bar.low),
            "信号",
            style="up",
            color="#e03131",
        )
        self.draw.table(
            "perf",
            self.stats.as_rows(),
            header=["指标", "数值"],
            symbol="*",
            position="top_right",
        )
```

需要更完整的对象组合（区间框、趋势线、斐波那契、预测虚线、按标的着色的表格）时，参考 `examples/78_chart_drawings.py`；它会把复盘页面写到临时目录并打印路径。
