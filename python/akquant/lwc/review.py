"""LWC 交易复盘入口:``plot_kline_review``."""

from __future__ import annotations

import webbrowser
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd

from ..plot._market_data import extract_symbol_market_data
from ..plot.utils import THEMES
from ._payload import _is_intraday, build_review_payload
from ._template import render_review_html


def _detect_intraday(
    market_data: Union[pd.DataFrame, dict[str, pd.DataFrame]],
    symbols: list[str],
) -> bool:
    """探测任一标的行情是否为日内频率."""
    for sym in symbols:
        df = extract_symbol_market_data(market_data, sym)
        if not df.empty and isinstance(df.index, pd.DatetimeIndex):
            if _is_intraday(df.index):
                return True
    return False


def plot_kline_review(
    result: Any,
    market_data: Union[pd.DataFrame, dict[str, pd.DataFrame]],
    *,
    symbols: Optional[list[str]] = None,
    title: str = "AKQuant 交易复盘",
    filename: str = "akquant_review.html",
    theme: str = "light",
    initial_symbol: Optional[str] = None,
    symbol_names: Optional[Mapping[str, str]] = None,
    show: bool = False,
    include_indicators: bool = True,
    hide_price: bool = False,
    include_drawings: bool = True,
    indicator_freqs: Optional[Sequence[Optional[str]]] = None,
    indicator_filter: Optional[Callable[[Mapping[str, Any]], bool]] = None,
) -> str:
    """生成离线自包含的 LWC 交互式 K 线买卖点复盘 HTML.

    :param result: BacktestResult(提供 ``trades_df``).
    :param market_data: 单个 DataFrame 或 ``{symbol: df}`` 行情;必填.
    :param symbols: 可选,限定并排序要复盘的标的;默认全部可用标的.
    :param title: 报告标题(将被 HTML 转义).
    :param filename: 输出 HTML 路径.
    :param theme: ``"light"`` 或 ``"dark"``.
    :param initial_symbol: 初始展示的标的;缺省为首个.
    :param symbol_names: 可选, ``{标的代码: 名称}`` 映射。命中的标的在下拉框里
        显示为 ``代码 · 名称``; 未命中的照旧只显示代码, 不传时行为不变.
    :param show: 是否在浏览器中打开.
    :param include_indicators: 是否把策略上报的指标按 pane 画成副图/主图叠加.
    :param hide_price: 初始是否隐藏价格 K 线(买卖点照常显示); 只对带 candle 指标
        (如平均 K 线)的标的生效, 页面上的「隐藏 K 线」按钮可随时切换.
    :param include_drawings: 是否画出策略 self.draw 的绘图对象与表格;默认开。
    :param indicator_freqs: 可选, 只画驱动周期在该集合里的指标;默认 ``None`` 全画。
        元素是 ``indicator_definitions`` 的 ``freq`` 值, ``None`` 表示基础行情周期:
        日线复盘传 ``("1d",)``、1min 复盘传 ``(None,)``, 两张页面各画各的口径。
    :param indicator_filter: 可选, 自定义谓词(收到指标定义行 dict, 返回是否画),
        给"周期不短于图周期"这类比枚举更细的规则用。
    :return: 写出的 HTML 文件绝对路径.
    :raises ValueError: ``market_data`` 为空,或无有效行情可复盘.
    """
    if market_data is None:
        raise ValueError("plot_kline_review 需要 market_data(K 线复盘的行情来源)。")
    initial_theme = theme if theme in THEMES else "light"
    payload = build_review_payload(
        result,
        market_data,
        symbols=symbols,
        symbol_names=symbol_names,
        include_indicators=include_indicators,
        include_drawings=include_drawings,
        indicator_freqs=indicator_freqs,
        indicator_filter=indicator_filter,
    )
    rendered_symbols = [s["symbol"] for s in payload["symbols"]]
    initial_index = 0
    if initial_symbol is not None:
        target = str(initial_symbol).strip()
        if target in rendered_symbols:
            initial_index = rendered_symbols.index(target)
    intraday = _detect_intraday(market_data, rendered_symbols)
    html_text = render_review_html(
        payload,
        title=title,
        themes=THEMES,
        initial_theme=initial_theme,
        intraday=intraday,
        initial_symbol_index=initial_index,
        hide_price=hide_price,
    )
    out_path = Path(filename).resolve()
    out_path.write_text(html_text, encoding="utf-8")
    if show:
        webbrowser.open(out_path.as_uri())
    return str(out_path)
