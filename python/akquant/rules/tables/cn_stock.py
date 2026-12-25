from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, Mapping, Optional, Tuple

from ..market import infer_board
from ..models import InstrumentRule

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


@dataclass(frozen=True)
class CNStockRules:
    """A 股分板块申报数量规则表（不含每日状态）."""

    price_limit_table: CNStockPriceLimitTable = field(
        default_factory=CNStockPriceLimitTable
    )
    overrides: Mapping[str, InstrumentRule] = field(default_factory=dict)
    version: str = CN_STOCK_PRICE_LIMIT_TABLE_VERSION

    def resolve_rule(
        self, symbol: str, timestamp: Any = None
    ) -> Optional[InstrumentRule]:
        """按证券代码解析数量规则; 显式 overrides 优先, 无法归类返回 None."""
        override = self.overrides.get(symbol)
        if override is not None:
            return override
        board = infer_board(symbol, "CN")
        if board is None:
            return None
        if board == "star":
            return InstrumentRule(min_quantity=200, quantity_step=1)
        if board == "bse":
            return InstrumentRule(min_quantity=100, quantity_step=1)
        return InstrumentRule(min_quantity=100, quantity_step=100)

    def to_dict(self) -> Dict[str, Any]:
        """序列化为 checkpoint / 审计用字典."""
        return {
            "type": "cn_stock",
            "version": self.version,
            "overrides": {
                str(sym): {
                    "min_quantity": rule.min_quantity,
                    "quantity_step": rule.quantity_step,
                    "sell_odd_lot_exempt": bool(rule.sell_odd_lot_exempt),
                }
                for sym, rule in self.overrides.items()
            },
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CNStockRules":
        """从 ``to_dict`` 结果重建规则表."""
        raw = payload.get("overrides") or {}
        overrides = {
            str(sym): InstrumentRule(
                min_quantity=item.get("min_quantity"),
                quantity_step=item.get("quantity_step"),
                sell_odd_lot_exempt=bool(item.get("sell_odd_lot_exempt", True)),
            )
            for sym, item in raw.items()
        }
        return cls(
            overrides=overrides,
            version=str(payload.get("version", CN_STOCK_PRICE_LIMIT_TABLE_VERSION)),
        )
