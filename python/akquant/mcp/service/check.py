"""check_strategy: 只做 ast 静态分析, 不 import、不执行用户代码.

诊断码见 spec §2.4。``unknown-self-method`` 只是 warning: 动态属性
(setattr、mixin)静态看不出来, 不能阻断。

``unresolved-base``(warning): 类的基类无法静态确认(来自其他文件、或
``from akquant import *``)。这类类按"可能的策略"处理, 不报 no-strategy;
对它不做 unknown-self-method 检查(方法可能定义在看不到的基类里)。

``bad-call-args``(error): ``self.<Strategy 方法>(...)`` 的实参与签名对不上
(位置参数过多、缺必填参数、同一参数传了两次)。``unknown-attribute``(error):
回调入参(``on_bar`` 的 ``bar``、``on_bars`` 的 ``batch``、``on_tick`` 的
``tick``)上访问了该类型没有的属性; 入参在函数里被重新赋值时不检查。
"""

from __future__ import annotations

import ast
import difflib
import inspect
from dataclasses import asdict
from functools import lru_cache
from typing import Any, Dict, FrozenSet, List, Optional, Set, cast

from ...strategy_inspect import inspect_strategy
from . import ServiceError
from .members import member_names
from .paths import PathArg, ServiceConfig, resolve_in_root

_INIT_METHODS = frozenset({"__init__", "on_start"})
_FuncDef = (ast.FunctionDef, ast.AsyncFunctionDef)


def _diag(
    severity: str,
    code: str,
    line: int,
    col: int,
    message: str,
    hint: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "severity": severity,
        "code": code,
        "line": line,
        "col": col,
        "message": message,
        "hint": hint,
    }


@lru_cache(maxsize=1)
def _base_attrs() -> FrozenSet[str]:
    import akquant

    return frozenset(dir(akquant.Strategy))


def _strategy_signature(name: str) -> Optional[inspect.Signature]:
    import akquant

    obj = getattr(akquant.Strategy, name, None)
    if obj is None or not callable(obj):
        return None
    try:
        return inspect.signature(obj)
    except (TypeError, ValueError):
        return None


_BIND_MESSAGES = (
    ("too many positional arguments", "位置参数过多"),
    ("missing a required argument: ", "缺少必填参数 "),
    ("multiple values for argument ", "同一个参数传了两次: "),
)


def _bind_problem(sig: inspect.Signature, call: ast.Call) -> Optional[str]:
    """按签名试绑定实参, 返回对不上的原因(用了 ``*args`` / ``**kw`` 时不查)."""
    if any(isinstance(a, ast.Starred) for a in call.args):
        return None
    if any(kw.arg is None for kw in call.keywords):
        return None
    first = next(iter(sig.parameters), None)
    positional = [None] * (len(call.args) + (1 if first == "self" else 0))
    try:
        sig.bind(*positional, **{str(kw.arg): None for kw in call.keywords})
    except TypeError as exc:
        text = str(exc)
        for needle, label in _BIND_MESSAGES:
            if needle in text:
                return label + text.split(needle, 1)[1].strip("'")
        return text
    return None


@lru_cache(maxsize=None)
def _callback_param_names(callback: str) -> Optional[FrozenSet[str]]:
    """Strategy 回调首个入参的类型有哪些公开属性; 类型不明确时返回 None."""
    import akquant

    sig = _strategy_signature(callback)
    if sig is None:
        return None
    params = [p for p in sig.parameters.values() if p.name != "self"]
    if not params:
        return None
    annotation: Any = params[0].annotation
    if isinstance(annotation, str):
        annotation = getattr(akquant, annotation.strip("'\""), None)
    if not isinstance(annotation, type) or annotation.__module__ == "typing":
        return None
    if getattr(akquant, annotation.__name__, None) is not annotation:
        return None
    return frozenset(member_names(cast(type, annotation)))


def _rebinds(func: ast.AST, name: str) -> bool:
    """函数体里是否重新绑定了 name(赋值、循环变量、内层函数的同名参数等)."""
    args = 0
    for sub in ast.walk(func):
        if isinstance(sub, ast.Name) and sub.id == name:
            if not isinstance(sub.ctx, ast.Load):
                return True
        elif isinstance(sub, ast.arg) and sub.arg == name:
            args += 1
        elif isinstance(sub, (ast.Global, ast.Nonlocal)) and name in sub.names:
            return True
    return args > 1


def _check_callback_param(func: Any, cls: str) -> List[Dict[str, Any]]:
    """回调入参上访问了该类型没有的属性(如 ``bar.clsoe``)."""
    if len(func.args.args) < 2:
        return []
    allowed = _callback_param_names(func.name)
    if allowed is None:
        return []
    param = func.args.args[1].arg
    if _rebinds(func, param):
        return []
    out: List[Dict[str, Any]] = []
    for sub in ast.walk(func):
        if not (
            isinstance(sub, ast.Attribute)
            and isinstance(sub.ctx, ast.Load)
            and isinstance(sub.value, ast.Name)
            and sub.value.id == param
        ):
            continue
        if sub.attr.startswith("_") or sub.attr in allowed:
            continue
        close = difflib.get_close_matches(sub.attr, sorted(allowed), n=3, cutoff=0.6)
        if close:
            tip = "相近的属性: " + ", ".join(close)
        else:
            tip = "可用属性: " + ", ".join(sorted(allowed))
        out.append(
            _diag(
                "error",
                "unknown-attribute",
                sub.lineno,
                sub.col_offset,
                f"{cls}.{func.name} 的入参 {param} 没有属性 {sub.attr}",
                tip,
            )
        )
    return out


def _self_call_attr(node: ast.AST) -> Optional[str]:
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    if (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "self"
    ):
        return func.attr
    return None


def _flatten(target: ast.expr) -> List[ast.expr]:
    if isinstance(target, (ast.Tuple, ast.List)):
        return [x for elt in target.elts for x in _flatten(elt)]
    return [target]


def _defined_names(
    node: ast.ClassDef, by_name: Dict[str, ast.ClassDef], seen: Set[str]
) -> Set[str]:
    """类及其同文件父类里的方法、类属性、``self.x = ...`` 属性名."""
    if node.name in seen:
        return set()
    seen.add(node.name)
    names: Set[str] = set()
    for stmt in node.body:
        if isinstance(stmt, _FuncDef):
            names.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                names.update(t.id for t in _flatten(target) if isinstance(t, ast.Name))
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            names.add(stmt.target.id)
    for sub in ast.walk(node):
        targets: List[ast.expr] = []
        if isinstance(sub, ast.Assign):
            targets = [t for target in sub.targets for t in _flatten(target)]
        elif isinstance(sub, (ast.AnnAssign, ast.AugAssign)):
            targets = [sub.target]
        for t in targets:
            if (
                isinstance(t, ast.Attribute)
                and isinstance(t.value, ast.Name)
                and t.value.id == "self"
            ):
                names.add(t.attr)
    for base in node.bases:
        if isinstance(base, ast.Name) and base.id in by_name:
            names |= _defined_names(by_name[base.id], by_name, seen)
    return names


def _signature_hint(attr: str, sig: inspect.Signature, call: ast.Call) -> str:
    """``bad-call-args`` 的短提示: 位置参数边界 + 关键字参数名 + 查完整签名."""
    params = [p for name, p in sig.parameters.items() if name != "self"]
    positional = [
        p.name
        for p in params
        if p.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    keyword_only = [p.name for p in params if p.kind is inspect.Parameter.KEYWORD_ONLY]
    parts: List[str] = []
    if positional:
        parts.append("可用位置参数: " + ", ".join(positional))
        if len(call.args) > len(positional):
            parts.append(f"这里传了 {len(call.args)} 个位置参数, 多出的要改用关键字")
    if keyword_only:
        shown = ", ".join(keyword_only[:6])
        if len(keyword_only) > 6:
            shown += f" 等共 {len(keyword_only)} 个"
        parts.append("关键字参数: " + shown)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        parts.append("其余参数用关键字传入")
    parts.append(f'完整签名见 get_api("Strategy.{attr}")')
    return "; ".join(parts)


def _check_call(
    call: ast.Call,
    attr: str,
    method: str,
    defined: Set[str],
    cls: str,
    resolvable: bool = True,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if attr == "I" and method not in _INIT_METHODS:
        out.append(
            _diag(
                "warning",
                "i-call-outside-init",
                call.lineno,
                call.col_offset,
                f"self.I(...) 写在 {method} 里",
                "self.I() 是声明式指标, 应在 on_start 里声明一次",
            )
        )
    if attr in defined:
        return out
    if attr not in _base_attrs():
        if not resolvable:
            return out
        out.append(
            _diag(
                "warning",
                "unknown-self-method",
                call.lineno,
                call.col_offset,
                f"self.{attr}(...) 在 {cls} 与 akquant.Strategy 上都找不到",
                "用 search_api 查正确的方法名",
            )
        )
        return out
    sig = _strategy_signature(attr)
    if sig is None:
        return out
    params = sig.parameters.values()
    allowed = [p for p in sig.parameters if p != "self"]
    unknown = 0
    if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        for kw in call.keywords:
            if kw.arg is not None and kw.arg not in sig.parameters:
                unknown += 1
                out.append(
                    _diag(
                        "error",
                        "unknown-kwarg",
                        call.lineno,
                        call.col_offset,
                        f"Strategy.{attr} 没有参数 {kw.arg}",
                        "可用参数: " + ", ".join(allowed),
                    )
                )
    problem = None if unknown else _bind_problem(sig, call)
    if problem:
        out.append(
            _diag(
                "error",
                "bad-call-args",
                call.lineno,
                call.col_offset,
                f"self.{attr}(...) 的参数与签名不符: {problem}",
                _signature_hint(attr, sig, call),
            )
        )
    return out


def _is_strategy_ref(base: ast.expr) -> bool:
    if isinstance(base, ast.Name):
        return base.id == "Strategy"
    return isinstance(base, ast.Attribute) and base.attr == "Strategy"


def _is_object(base: ast.expr) -> bool:
    return isinstance(base, ast.Name) and base.id == "object"


_HELPER_BASES = frozenset(
    {
        "Enum",
        "IntEnum",
        "StrEnum",
        "Flag",
        "IntFlag",
        "Exception",
        "BaseException",
        "NamedTuple",
        "TypedDict",
        "Protocol",
        "Generic",
        "ABC",
        "BaseModel",
    }
)


def _is_helper_base(base: ast.expr) -> bool:
    """基类是枚举、异常、NamedTuple、Protocol 等不可能是策略的辅助类型."""
    if isinstance(base, ast.Subscript):  # Generic[T]、Protocol[T]
        base = base.value
    if isinstance(base, ast.Name):
        name = base.id
    elif isinstance(base, ast.Attribute):  # enum.Enum、typing.NamedTuple
        name = base.attr
    else:
        return False
    return name in _HELPER_BASES or name.endswith(("Error", "Exception"))


def _mentions_strategy(
    node: ast.ClassDef, by_name: Dict[str, ast.ClassDef], seen: Set[str]
) -> bool:
    """基类链上出现名为 Strategy 的基类(如 ``from akquant import *`` 引入)."""
    if node.name in seen:
        return False
    seen = seen | {node.name}
    for base in node.bases:
        if _is_strategy_ref(base):
            return True
        if isinstance(base, ast.Name) and base.id in by_name:
            if _mentions_strategy(by_name[base.id], by_name, seen):
                return True
    return False


def _fully_resolvable(
    node: ast.ClassDef, by_name: Dict[str, ast.ClassDef], seen: Set[str]
) -> bool:
    """基类链上每个基类都是 Strategy、辅助类型或同文件类(递归)."""
    if node.name in seen:
        return True
    seen = seen | {node.name}
    for base in node.bases:
        if _is_strategy_ref(base) or _is_object(base) or _is_helper_base(base):
            continue
        if isinstance(base, ast.Name) and base.id in by_name:
            if not _fully_resolvable(by_name[base.id], by_name, seen):
                return False
            continue
        return False
    return True


def _check_class(
    node: ast.ClassDef, by_name: Dict[str, ast.ClassDef]
) -> List[Dict[str, Any]]:
    diags: List[Dict[str, Any]] = []
    defined = _defined_names(node, by_name, set())
    resolvable = _fully_resolvable(node, by_name, set())
    for stmt in node.body:
        if not isinstance(stmt, _FuncDef):
            continue
        diags.extend(_check_callback_param(stmt, node.name))
        for sub in ast.walk(stmt):
            attr = _self_call_attr(sub)
            if attr is not None and isinstance(sub, ast.Call):
                diags.extend(
                    _check_call(sub, attr, stmt.name, defined, node.name, resolvable)
                )
    return diags


def _unresolved_warning(names: List[str]) -> Dict[str, Any]:
    return _diag(
        "warning",
        "unresolved-base",
        1,
        0,
        "基类无法静态确认, 可能的策略类: " + (", ".join(names) or "无"),
        "基类无法静态确认; 本文件只定义一个策略类时加载器会自动选中它, "
        "定义了多个时才需传 strategy_attr 指定类名",
    )


def _extra_candidates_warning(selected: str, unknown: List[str]) -> Dict[str, Any]:
    return _diag(
        "warning",
        "unresolved-base",
        1,
        0,
        f"除 {selected} 外, 基类无法静态确认的类: " + ", ".join(unknown),
        "这些类基类来自其他文件, 静态分析认不出是不是 Strategy 子类; 它们也是本文件"
        f"定义的类, 若是策略, 运行期会与 {selected} 一起报 multiple Strategy "
        "subclasses, 此时请传 strategy_attr 指定类名",
    )


def _select(
    tree: ast.Module,
    names: List[str],
    strategy_attr: Optional[str],
    unknown: Optional[List[str]] = None,
) -> tuple[Optional[str], List[Dict[str, Any]]]:
    unknown = unknown or []
    possible = names + unknown
    if strategy_attr:
        if strategy_attr in names:
            return strategy_attr, []
        if strategy_attr in unknown:
            return strategy_attr, [_unresolved_warning([strategy_attr])]
        tip = "可选: " + (", ".join(possible) or "无")
        msg = f"文件里没有名为 {strategy_attr} 的 Strategy 子类"
        return None, [_diag("error", "no-strategy", 1, 0, msg, tip)]
    if len(names) == 1:
        if unknown:
            return names[0], [_extra_candidates_warning(names[0], unknown)]
        return names[0], []
    if not names and unknown:
        return None, [_unresolved_warning(unknown)]
    if not names:
        functional = any(
            isinstance(n, _FuncDef) and n.name == "on_bar" for n in tree.body
        )
        if functional:
            tip = "一期只支持类式策略: 把 on_bar 等函数改写为 Strategy 子类的方法"
        else:
            tip = "定义一个继承 akquant.Strategy 的类"
        return None, [
            _diag("error", "no-strategy", 1, 0, "文件里没有 Strategy 子类", tip)
        ]
    msg = "文件里有多个 Strategy 子类: " + ", ".join(names)
    tip = "传 strategy_attr 指定要用的类"
    return None, [_diag("error", "ambiguous-strategy", 1, 0, msg, tip)]


def check_strategy(
    cfg: ServiceConfig, path: PathArg, strategy_attr: Optional[str] = None
) -> Dict[str, Any]:
    """静态检查策略文件, 返回类信息与诊断列表."""
    file = resolve_in_root(cfg, path)
    if not file.is_file():
        raise ServiceError(f"策略文件不存在: {path}")
    try:
        text = file.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        diag = _diag(
            "error",
            "syntax-error",
            1,
            0,
            "文件不是 UTF-8 编码",
            "请把策略文件另存为 UTF-8",
        )
        return {"ok": False, "classes": [], "selected": None, "diagnostics": [diag]}
    try:
        tree = ast.parse(text, filename=str(file))
    except ValueError as exc:  # 3.10/3.11 对 NUL 字节抛 ValueError
        diag = _diag("error", "syntax-error", 1, 0, f"语法错误: {exc}")
        return {"ok": False, "classes": [], "selected": None, "diagnostics": [diag]}
    except SyntaxError as exc:
        diag = _diag(
            "error",
            "syntax-error",
            exc.lineno or 1,
            max((exc.offset or 1) - 1, 0),
            f"语法错误: {exc.msg}",
            exc.text.strip() if exc.text else None,
        )
        return {"ok": False, "classes": [], "selected": None, "diagnostics": [diag]}
    infos = inspect_strategy(file).classes
    names = [c.name for c in infos if c.kind == "strategy"]
    by_name = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    # inspect_strategy 会丢掉没有 self.I 调用的 unknown 类, 这里自己补
    known = {c.name for c in infos if c.kind != "unknown"}
    unknown = [
        n
        for n, node in by_name.items()
        if n not in known
        and n not in names
        and any(not _is_object(b) for b in node.bases)
        and (
            not _fully_resolvable(node, by_name, set())
            or _mentions_strategy(node, by_name, set())
        )
    ]
    selected, diags = _select(tree, names, strategy_attr, unknown)
    for name in [selected] if selected else names + unknown:
        node = by_name.get(name)
        if node is not None:
            diags.extend(_check_class(node, by_name))
    diags.sort(key=lambda d: (d["line"], d["col"]))
    return {
        "ok": not any(d["severity"] == "error" for d in diags),
        "classes": [asdict(c) for c in infos],
        "selected": selected,
        "diagnostics": diags,
    }
