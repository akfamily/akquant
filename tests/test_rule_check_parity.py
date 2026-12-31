"""Python 预检与 Rust 撮合校验的共享用例向量对拍.

``tests/rule_check_vectors.json`` 同时被本测试与 Rust 侧
``src/execution/common.rs`` 的单元测试读取: 同一批数量/规则输入,
``order_rules.quantity_rule_violation`` 与
``CommonMatcher::quantity_rule_reject_reason`` 的判定结论必须一致。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest
from akquant.order_rules import InstrumentRule, quantity_rule_violation

_VECTORS_PATH = Path(__file__).with_name("rule_check_vectors.json")


def _load_vectors() -> List[Dict[str, Any]]:
    payload = json.loads(_VECTORS_PATH.read_text(encoding="utf-8"))
    return list(payload["quantity_rule"])


@pytest.mark.parametrize(
    "vector",
    _load_vectors(),
    ids=lambda v: str(v["name"]),
)
def test_quantity_rule_matches_shared_rust_vectors(vector: Dict[str, Any]) -> None:
    """Python 预检与 Rust 撮合校验在同一批向量上判定一致."""
    side = str(vector["side"])
    effect = str(vector["position_effect"])
    assert side == "buy" or (side == "sell" and effect == "open"), (
        "vectors must be opening orders"
    )
    rule = InstrumentRule(
        min_quantity=(
            float(vector["min_quantity"])
            if vector["min_quantity"] is not None
            else None
        ),
        quantity_step=(
            float(vector["quantity_step"])
            if vector["quantity_step"] is not None
            else None
        ),
    )
    reason = quantity_rule_violation(
        rule,
        side,
        float(vector["quantity"]),
        lot_size=float(vector["lot_size"]),
        position_effect=effect,
    )
    assert (reason is not None) == bool(vector["violation"]), (
        f"{vector['name']}: {reason}"
    )
