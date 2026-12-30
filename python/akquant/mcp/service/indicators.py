"""list_indicators: 内置增量指标的目录与元数据.

目录从已安装的 ``akquant`` 运行时内省: 指标类、构造签名、``update()`` 的输入列。
多输出指标的分量数与建议的 ``outputs=`` 名称来自 ``_MULTI_OUTPUT``(顺序与 Rust
指标的 ``update``/``value`` 返回值一致); 其余指标为单输出。

元数据只描述内置增量指标类(有 ``update()`` 与 ``value`` 的导出类), 不含
``PrecomputedIndicator`` 与用户自写指标。
"""

from __future__ import annotations

import inspect
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple, cast

from . import ServiceError
from .api_index import first_sentence

#: 多输出内置指标: 类名 -> (输出分量数, 建议的 outputs= 名称).
_MULTI_OUTPUT: Dict[str, Tuple[int, Tuple[str, ...]]] = {
    "MACD": (3, ("dif", "dea", "hist")),
    "BollingerBands": (3, ("upper", "middle", "lower")),
    "MAMA": (2, ("mama", "fama")),
    "MINMAX": (2, ("min", "max")),
    "MINMAXINDEX": (2, ("minidx", "maxidx")),
    "AROON": (2, ("aroondown", "aroonup")),
    "STOCH": (2, ("slowk", "slowd")),
    "HeikinAshi": (4, ("open", "high", "low", "close")),
}

#: 类名与 ``akquant.talib`` 函数名不一致时, 取函数 docstring 的别名.
_DOC_ALIASES: Dict[str, str] = {"BollingerBands": "BBANDS"}


def _is_indicator_class(obj: Any) -> bool:
    """有 ``update()`` 与 ``value`` 的导出类才算内置增量指标."""
    return (
        inspect.isclass(obj)
        and hasattr(obj, "update")
        and hasattr(obj, "value")
        and obj.__name__ != "IndicatorBinding"
    )


@lru_cache(maxsize=1)
def _indicator_classes() -> Dict[str, type]:
    import akquant

    from ...indicator_declaration import IndicatorBinding

    out: Dict[str, type] = {}
    for name in getattr(akquant, "__all__", []):
        if name in out:
            continue
        obj = getattr(akquant, name, None)
        if obj is IndicatorBinding or not _is_indicator_class(obj):
            continue
        out[name] = cast(type, obj)
    return out


def _update_inputs(cls: type) -> List[str]:
    try:
        params = inspect.signature(getattr(cls, "update")).parameters
    except (TypeError, ValueError):
        return []
    return [name for name in params if name != "self"]


def _doc(cls: type, name: str) -> str:
    from importlib import import_module

    text = inspect.getdoc(cls) or ""
    if not text:
        talib = import_module("akquant.talib")
        alias = _DOC_ALIASES.get(name, name)
        fn = getattr(talib, alias, None)
        if callable(fn):
            text = inspect.getdoc(fn) or ""
    return first_sentence(text) if text else ""


def _entry(name: str, cls: type) -> Dict[str, Any]:
    multi = _MULTI_OUTPUT.get(name)
    outputs, output_names = multi if multi is not None else (1, None)
    return {
        "name": name,
        "signature": str(inspect.signature(cls)),
        "inputs": _update_inputs(cls),
        "outputs": outputs,
        "output_names": list(output_names) if output_names else None,
        "doc": _doc(cls, name),
    }


@lru_cache(maxsize=1)
def _catalog() -> Tuple[Dict[str, Any], ...]:
    entries = [_entry(name, cls) for name, cls in _indicator_classes().items()]
    entries.sort(key=lambda e: e["name"])
    return tuple(entries)


def list_indicators(query: Optional[str] = None) -> Dict[str, Any]:
    """列出内置增量指标; ``query`` 按名称子串过滤(不区分大小写)."""
    q = ""
    if query is not None:
        q = query.strip().lower()
        if not q:
            raise ServiceError("query 不能为空")
    items = [
        dict(entry) for entry in _catalog() if not q or q in str(entry["name"]).lower()
    ]
    return {"indicators": items, "count": len(items)}


def indicator_meta(name: str) -> Optional[Dict[str, Any]]:
    """按类名取单条指标元数据; 不是内置增量指标时返回 ``None``."""
    cls = _indicator_classes().get(name)
    if cls is None:
        return None
    return dict(_entry(name, cls))


def indicator_names() -> Tuple[str, ...]:
    """全部内置增量指标类名."""
    return tuple(sorted(_indicator_classes()))


def indicators_markdown() -> str:
    """``akquant://indicators`` resource 的 Markdown 全量目录."""
    entries = list(_catalog())
    lines = [
        f"# AKQuant 内置增量指标（{len(entries)} 个）",
        "",
        "用 `self.I(...)` 在 `on_start` 里声明；取值 `ind[0]` 是当前值、"
        "`ind[1]` 是上一根。",
        "多标的策略里内置增量指标须用 `factory=lambda: EMA(20)` 为每个标的各建一个实例"
        "（`PrecomputedIndicator` 直接传实例）。多输出指标用 `outputs=` 给各分量命名。",
        "",
        "| 指标 | 构造参数 | update 输入 | 输出 | 说明 |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for entry in entries:
        inputs = ", ".join(entry["inputs"]) or "—"
        if entry["outputs"] == 1:
            output = "单序列"
        else:
            names = ", ".join(entry["output_names"] or [])
            output = f"{entry['outputs']} 序列（{names}）"
        doc = str(entry["doc"]).replace("|", "\\|")
        lines.append(
            f"| {entry['name']} | `{entry['signature']}` | `{inputs}` "
            f"| {output} | {doc} |"
        )
    return "\n".join(lines) + "\n"
