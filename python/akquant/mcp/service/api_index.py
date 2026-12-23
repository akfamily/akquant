"""search_api / get_api: 运行时内省 akquant 的公开 API.

内容来自已安装版本的签名与 docstring, 与框架版本天然一致。
索引范围: ``akquant.__all__``(跳过子模块)、``Strategy`` 的公开成员、
``run_backtest`` 的每个参数, 以及其余导出类的成员(``Bar.close``、
``BarBatch.missing`` 等, 见 ``members.class_members``)。
"""

from __future__ import annotations

import difflib
import inspect
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from . import ServiceError
from .members import class_members

SUMMARY_MAX = 120
_PARAM_RE = re.compile(r"^:param\s+(\w+):", re.MULTILINE)
_FIELD_RE = re.compile(r"^:\w+", re.MULTILINE)


@dataclass(frozen=True)
class ApiEntry:
    """索引里的一条 API."""

    name: str
    kind: str
    signature: Optional[str]
    doc: str
    source_module: Optional[str]


def first_sentence(text: str) -> str:
    """取首段的第一句, 压缩空白, 最多 SUMMARY_MAX 字."""
    para = text.strip().split("\n\n", 1)[0]
    flat = " ".join(para.split())
    for sep in ("。", ". "):
        idx = flat.find(sep)
        if idx != -1:
            flat = flat[: idx + len(sep)].rstrip()
            break
    return flat[:SUMMARY_MAX]


def _param_docs(doc: str) -> Dict[str, str]:
    """把 reST ``:param name:`` 段落拆成 {name: 文本}."""
    out: Dict[str, str] = {}
    matches = list(_PARAM_RE.finditer(doc))
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(doc)
        body = doc[match.end() : end]
        cut = _FIELD_RE.search(body)
        if cut:
            body = body[: cut.start()]
        out[match.group(1)] = " ".join(body.split())
    return out


def _signature(obj: Any) -> Optional[str]:
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError):
        return None


def _top_level_entry(name: str, obj: Any) -> Optional[ApiEntry]:
    if obj is None or inspect.ismodule(obj):
        return None
    if inspect.isclass(obj):
        kind = "class"
    elif callable(obj):
        kind = "function"
    else:
        return ApiEntry(name, "constant", None, f"值: {obj!r}", None)
    doc = inspect.getdoc(obj) or ""
    module = getattr(obj, "__module__", None)
    return ApiEntry(name, kind, _signature(obj), doc, module)


def _strategy_entries(strategy: type) -> List[ApiEntry]:
    entries: List[ApiEntry] = []
    for name in dir(strategy):
        if name.startswith("_"):
            continue
        static = inspect.getattr_static(strategy, name)
        full = f"Strategy.{name}"
        if isinstance(static, property) or inspect.isdatadescriptor(static):
            fget = getattr(static, "fget", None)
            module = getattr(fget, "__module__", None)
            doc = inspect.getdoc(static) or ""
            entries.append(ApiEntry(full, "property", None, doc, module))
        elif inspect.isroutine(static) or isinstance(
            static, (staticmethod, classmethod)
        ):
            obj = getattr(strategy, name)
            doc = inspect.getdoc(obj) or ""
            module = getattr(obj, "__module__", None)
            entries.append(ApiEntry(full, "method", _signature(obj), doc, module))
    return entries


def _run_backtest_params(func: Any) -> List[ApiEntry]:
    docs = _param_docs(inspect.getdoc(func) or "")
    entries: List[ApiEntry] = []
    for pname, param in inspect.signature(func).parameters.items():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            continue
        full = f"run_backtest.{pname}"
        doc = docs.get(pname, "")
        entries.append(ApiEntry(full, "parameter", str(param), doc, func.__module__))
    return entries


def _class_member_entries(name: str, cls: type) -> List[ApiEntry]:
    return [
        ApiEntry(f"{name}.{attr}", m.kind, m.signature, m.doc, m.source_module)
        for attr, m in class_members(cls).items()
    ]


def _module_entries(module: Any) -> List[ApiEntry]:
    """子模块的公开函数与类, 名称带模块短名前缀(如 option.black76_price).

    ``talib``、``option`` 这类子模块本身在 ``akquant.__all__`` 里, 但
    ``_top_level_entry`` 会跳过模块对象; 它们的函数此前只能靠私有导出
    (``_option_black76_price``) 间接搜到。
    """
    prefix = module.__name__.rsplit(".", 1)[-1]
    names = getattr(module, "__all__", None) or dir(module)
    entries: List[ApiEntry] = []
    for name in names:
        if name.startswith("_"):
            continue
        obj = getattr(module, name, None)
        if obj is None or inspect.ismodule(obj):
            continue
        entry = _top_level_entry(f"{prefix}.{name}", obj)
        if entry is None:
            continue
        entries.append(entry)
        if inspect.isclass(obj):
            entries.extend(_class_member_entries(entry.name, obj))
    return entries


def _accessor_entries() -> List[ApiEntry]:
    """``self.option`` / ``self.draw`` 上的方法, 名称形如 Strategy.option.greeks.

    这两个访问器的类不在 ``akquant.__all__`` 里, 不单列就搜不到
    ``portfolio_greeks``、``draw.label``。``self.stats`` 的类 ``StrategyStats`` 是
    顶层导出, 已按 ``StrategyStats.<字段>`` 收录。
    """
    from ...strategy_drawing import DrawingApi
    from ...strategy_option import OptionApi

    entries: List[ApiEntry] = []
    for attr, cls in (("option", OptionApi), ("draw", DrawingApi)):
        entries.extend(_class_member_entries(f"Strategy.{attr}", cls))
    return entries


@lru_cache(maxsize=1)
def _index() -> Dict[str, ApiEntry]:
    import akquant

    entries: Dict[str, ApiEntry] = {}
    for name in getattr(akquant, "__all__", []):
        obj = getattr(akquant, name, None)
        if inspect.ismodule(obj):
            for member in _module_entries(obj):
                entries[member.name] = member
            continue
        # 下划线开头的只是内部别名(如 _option_black76_price), 公开名在子模块里
        if name.startswith("_"):
            continue
        entry = _top_level_entry(name, obj)
        if entry is None:
            continue
        entries[name] = entry
        # Strategy 及其子类的成员走下面的 _strategy_entries, 不重复列
        if inspect.isclass(obj) and not issubclass(obj, akquant.Strategy):
            for member in _class_member_entries(name, obj):
                entries[member.name] = member
    for entry in _strategy_entries(akquant.Strategy):
        entries[entry.name] = entry
    # 类体里的数据属性(如 state_variables)不在 dir() 的例程里, 由 class_members 补;
    # 只收有文档的, 没写说明的内部注解(ctx、sizer 等)不进索引
    for attr, info in class_members(akquant.Strategy).items():
        full = f"Strategy.{attr}"
        if info.doc and full not in entries:
            entries[full] = ApiEntry(
                full, info.kind, info.signature, info.doc, info.source_module
            )
    for entry in _accessor_entries():
        entries[entry.name] = entry
    for entry in _run_backtest_params(akquant.run_backtest):
        entries[entry.name] = entry
    return entries


def search_api(
    query: str, limit: int = 20, kind: Optional[str] = None
) -> Dict[str, Any]:
    """按关键词搜索: 名称命中优先, 其次 docstring 首段命中.

    ``kind`` 可限定条目类型(如 ``class``、``method``、``parameter``),
    取值见 ``_index()`` 里实际出现的 ``kind``。
    """
    q = query.strip().lower()
    if not q:
        raise ServiceError("query 不能为空")
    if not 1 <= limit <= 200:
        raise ServiceError("limit 取值范围 1~200")
    index = _index()
    kind_filter: Optional[str] = None
    if kind is not None:
        kind_filter = kind.strip()
        if not kind_filter:
            raise ServiceError("kind 不能为空")
        kinds = sorted({entry.kind for entry in index.values()})
        if kind_filter not in kinds:
            raise ServiceError(f"未知的 kind: {kind}; 可选: {', '.join(kinds)}")
    hits: List[Tuple[int, int, str, ApiEntry]] = []
    for entry in index.values():
        if kind_filter is not None and entry.kind != kind_filter:
            continue
        if q in entry.name.lower():
            rank = 0
        elif q in entry.doc.split("\n\n", 1)[0].lower():
            rank = 1
        else:
            continue
        hits.append((rank, len(entry.name), entry.name, entry))
    hits.sort(key=lambda h: (h[0], h[1], h[2]))
    results = [
        {"name": e.name, "kind": e.kind, "summary": first_sentence(e.doc)}
        for _, _, _, e in hits[:limit]
    ]
    return {"results": results, "truncated": len(hits) > limit}


def get_api(name: str) -> Dict[str, Any]:
    """返回一个 API 的完整签名与 docstring; 找不到时给相近名称."""
    index = _index()
    key = name.strip()
    entry = index.get(key)
    if entry is None:
        close = difflib.get_close_matches(key, list(index), n=5, cutoff=0.6)
        if close:
            tip = "相近的名称: " + ", ".join(close)
        else:
            tip = "可先用 search_api 搜索"
        raise ServiceError(f"找不到 API: {name}; {tip}")
    return {
        "name": entry.name,
        "kind": entry.kind,
        "signature": entry.signature,
        "doc": entry.doc,
        "source_module": entry.source_module,
    }
