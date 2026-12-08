#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
AKQuant strategy drawings on a sub pane: ``self.draw.*(pane=)``.

An RSI indicator script (``aq.Indicator`` with the default ``overlay=False``)
plots its curve on its own sub pane and annotates that same pane:

- ``draw.box``: the overbought (70-100) and oversold (0-30) zones;
- ``draw.line``: dashed threshold lines at 70 and 30;
- ``draw.label``: a marker every time RSI enters a zone;
- ``draw.label(pane=0)``: the same signal on the price chart, to show that one
  script can draw on both panes.

``pane`` follows the same rule as ``self.I(pane=)``: ``0`` is the main chart,
``>= 1`` is a sub pane number local to the script. When omitted, a script with
``overlay=False`` draws on its sub pane ``1`` and everything else (strategies,
``overlay=True`` scripts) draws on the main chart. On a sub pane the points'
``price`` is a value on that pane's scale (here: RSI 0-100), not a price.

运行方式::

    python examples/85_sub_pane_drawings.py

输出：控制台打印主图与附图上的绘图对象数量；复盘页面写到临时目录下的
``sub_pane_drawings_review.html``（路径会打印出来），用浏览器打开即可。
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Optional

import akquant as aq
import pandas as pd
from akquant import Bar, run_backtest

SYMBOL = "PANE_DEMO"
RED = "#e03131"
GREEN = "#2f9e44"
OVERBOUGHT = 70.0
OVERSOLD = 30.0


def make_demo_data(periods: int = 160) -> pd.DataFrame:
    """Build a synthetic daily series with several swings (fixed, offline)."""
    timestamps = pd.date_range("2024-01-01", periods=periods, freq="D", tz="UTC")
    rows = []
    for i, ts in enumerate(timestamps):
        close = 100.0 + 0.04 * i + 9.0 * math.sin(i / 11.0) + 1.5 * math.sin(i / 2.7)
        rows.append(
            {
                "timestamp": ts,
                "symbol": SYMBOL,
                "open": close - 0.4 * math.cos(i / 2.0),
                "high": close + 1.0,
                "low": close - 1.0,
                "close": close,
                "volume": 1000.0 + 10.0 * (i % 7),
            }
        )
    return pd.DataFrame(rows)


class RsiZones(aq.Indicator, title="RSI 区间"):
    """RSI on its own sub pane, with zones, thresholds and signal labels."""

    def on_start(self) -> None:
        """Declare the RSI curve; it lands on this script's sub pane 1."""
        self.rsi = self.I(aq.RSI(14), name="rsi", label="RSI(14)")
        self._first_ts: Optional[int] = None
        self._zone = ""

    def on_bar(self, bar: Bar) -> None:
        """Redraw the zones up to the current bar and mark zone entries."""
        value = self.rsi[0]
        if value is None or math.isnan(value):
            return
        if self._first_ts is None:
            self._first_ts = bar.timestamp
        start, now = self._first_ts, bar.timestamp

        # pane 省略：本脚本 overlay=False，图形落在 RSI 所在的附图上，
        # 纵坐标是 RSI 的数值。固定 id，每根 bar 覆盖一次。
        self.draw.box(
            "overbought", (start, 100.0), (now, OVERBOUGHT), fill_color=RED + "22"
        )
        self.draw.box(
            "oversold", (start, OVERSOLD), (now, 0.0), fill_color=GREEN + "22"
        )
        self.draw.line(
            "line-70", (start, OVERBOUGHT), (now, OVERBOUGHT), color=RED, style="dashed"
        )
        self.draw.line(
            "line-30", (start, OVERSOLD), (now, OVERSOLD), color=GREEN, style="dashed"
        )

        zone = "ob" if value >= OVERBOUGHT else ("os" if value <= OVERSOLD else "")
        if zone and zone != self._zone:
            text, color = ("超买", RED) if zone == "ob" else ("超卖", GREEN)
            style = "down" if zone == "ob" else "up"
            self.draw.label(f"rsi-{now}", (now, value), text, color=color, style=style)
            # 显式 pane=0：同一个信号也标在主图的 K 线上，纵坐标是价格。
            anchor = bar.high if zone == "ob" else bar.low
            self.draw.label(
                f"px-{now}", (now, anchor), text, color=color, style=style, pane=0
            )
        self._zone = zone


def main() -> None:
    """Run the script and write the review page."""
    data = make_demo_data()
    result = run_backtest(
        strategy=RsiZones,
        data=data,
        symbols=[SYMBOL],
        initial_cash=100000.0,
        show_progress=False,
        timezone="UTC",
    )

    on_main = sum(1 for d in result.drawings if d["pane"] == 0)
    on_sub = sum(1 for d in result.drawings if d["pane"] == 1)
    print(f"drawings_main={on_main}")
    print(f"drawings_sub={on_sub}")

    out_dir = Path(tempfile.mkdtemp(prefix="akq_sub_pane_drawings_"))
    html_path = result.viz.review(
        data,
        filename=str(out_dir / "sub_pane_drawings_review.html"),
        include_drawings=True,
    )
    print(f"review_html={html_path}")
    print("done_sub_pane_drawings")


if __name__ == "__main__":
    main()
