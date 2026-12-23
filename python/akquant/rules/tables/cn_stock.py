from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional, Tuple

CN_STOCK_PRICE_LIMIT_TABLE_VERSION = "2026-12-24"


@dataclass(frozen=True)
class PriceLimitRule:
    """某板块在某生效区间内的涨跌幅比例规则."""

    board: str
    pct: float
    effective_from: date
    effective_to: Optional[date]
    rule_id: str


CN_STOCK_PRICE_LIMIT_RULES: Tuple[PriceLimitRule, ...] = (
    PriceLimitRule(
        board="main",
        pct=0.10,
        effective_from=date(1996, 12, 16),
        effective_to=None,
        rule_id="cn_stock:main:price_limit:1996-12-16",
    ),
    PriceLimitRule(
        board="chinext",
        pct=0.10,
        effective_from=date(2009, 10, 30),
        effective_to=date(2020, 8, 23),
        rule_id="cn_stock:chinext:price_limit:2009-10-30",
    ),
    PriceLimitRule(
        board="chinext",
        pct=0.20,
        effective_from=date(2020, 8, 24),
        effective_to=None,
        rule_id="cn_stock:chinext:price_limit:2020-08-24",
    ),
    PriceLimitRule(
        board="star",
        pct=0.20,
        effective_from=date(2019, 7, 22),
        effective_to=None,
        rule_id="cn_stock:star:price_limit:2019-07-22",
    ),
    PriceLimitRule(
        board="bse",
        pct=0.30,
        effective_from=date(2021, 11, 15),
        effective_to=None,
        rule_id="cn_stock:bse:price_limit:2021-11-15",
    ),
)


class CNStockPriceLimitTable:
    """按板块与交易日查询 A 股股票涨跌幅比例."""

    version = CN_STOCK_PRICE_LIMIT_TABLE_VERSION

    def __init__(self, rules: Tuple[PriceLimitRule, ...] = CN_STOCK_PRICE_LIMIT_RULES):
        """初始化规则表，默认使用内置规则."""
        self._rules = rules

    def lookup(self, board: str, trading_date: date) -> Optional[PriceLimitRule]:
        """查询板块在指定交易日生效的涨跌幅规则，无匹配返回 None."""
        for rule in self._rules:
            if rule.board != board:
                continue
            if rule.effective_from > trading_date:
                continue
            if rule.effective_to is not None and trading_date > rule.effective_to:
                continue
            return rule
        return None
