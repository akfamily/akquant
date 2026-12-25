"""CN 多板块涨跌停 golden 策略."""

from typing import Any, Dict

from akquant import Bar, Strategy


class CnMultiBoardPriceLimitStrategy(Strategy):
    """每个标的第一根 bar 买 100, 第三根 bar 卖 100."""

    def __init__(self) -> None:
        """初始化每个标的的 bar 计数."""
        super().__init__()
        self._counts: Dict[str, int] = {}

    def on_bar(self, bar: Bar) -> None:
        """按标的自身的 bar 序号下单.

        Args:
            bar: K 线数据.
        """
        count = self._counts.get(bar.symbol, 0) + 1
        self._counts[bar.symbol] = count
        if count == 1:
            self.buy(bar.symbol, 100)
        elif count == 3:
            self.sell(bar.symbol, 100)

    def on_order(self, order: Any) -> None:
        """打印被拒订单原因.

        Args:
            order: 订单更新.
        """
        if str(order.status).lower().endswith("rejected"):
            print(f"Order Rejected: {order.reject_reason}")
