"""多市场多费率 golden 策略."""

from typing import Any, Dict

from akquant import Bar, Strategy


class MultiMarketMultiFeeStrategy(Strategy):
    """每个标的按 bar 计数循环: 计数 1 买 100, 计数 2 卖 100, 计数 3 不发单."""

    def __init__(self) -> None:
        """初始化每个标的的 bar 计数."""
        super().__init__()
        self._counts: Dict[str, int] = {}

    def on_bar(self, bar: Bar) -> None:
        """按标的自身的 bar 序号下单.

        每 3 根 bar 一轮: 第 1 根买 100, 第 2 根卖 100, 第 3 根不发单。买卖分属
        不同 bar, NextOpen 下也在不同批撮合, 不触发同批 reduce-first 排序。

        Args:
            bar: K 线数据.
        """
        count = self._counts.get(bar.symbol, 0) + 1
        self._counts[bar.symbol] = count
        slot = (count - 1) % 3
        if slot == 0:
            self.buy(bar.symbol, 100)
        elif slot == 1:
            self.sell(bar.symbol, 100)

    def on_order(self, order: Any) -> None:
        """打印被拒订单原因.

        Args:
            order: 订单更新.
        """
        if str(order.status).lower().endswith("rejected"):
            print(f"Order Rejected: {order.reject_reason}")
