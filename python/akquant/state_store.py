"""实盘策略状态变量的保存与恢复: ``run_live(state_store=...)``.

策略用类属性 ``state_variables`` 列出要保存的属性名(阶段标记、计数器等策略自己的
变量)。持仓、资金、委托以柜台(paper 模式为引擎)为准, 指标靠历史预热重算, 都不在
这里保存。

分工:

- :class:`StateStore` 是存储的协议: 只有 ``load()`` 与 ``save(data)``。内置
  :class:`JsonFileStateStore` 写本地 JSON 文件; 平台侧可以传自己的对象(如写数据库)。
- :class:`LiveStateSession` 是一次实盘会话的协调者(内部类): 校验声明、在各策略的
  ``on_start`` 之后恢复、在成交回调之后与会话结束时保存。

存储的内容是一个 JSON 对象::

    {
      "version": 1,
      "saved_at": "2026-12-06T10:00:00+08:00",
      "slots": {
        "<策略槽位>": {"strategy": "<策略类名>", "variables": {"<属性名>": <值>}}
      }
    }

只接受存取一次后不变样的值: 数、字符串、布尔、``None``, 以及由它们组成的列表与
字符串键的字典。整数键的字典、元组、NaN、时间戳等在 JSON 里存取一次后类型或取值会
变, 启动时即报错并指明变量名, 不静默改写。
"""

from __future__ import annotations

import datetime as dt
import json
import keyword
import os
import threading
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Protocol, Tuple, runtime_checkable

from .log import get_logger

logger = get_logger("live.state")

#: 存储内容的格式版本
STATE_FORMAT_VERSION = 1

#: 策略实例上挂会话协调者的属性名(不入存档, 见 ``Strategy.__getstate__``)
STATE_SESSION_ATTR = "_framework_state_session"


@runtime_checkable
class StateStore(Protocol):
    """策略状态的存储: ``run_live(state_store=...)`` 接受的对象."""

    def load(self) -> Optional[Mapping[str, Any]]:
        """读出上一次保存的内容; 从未保存过时返回 ``None``."""
        ...

    def save(self, data: Mapping[str, Any]) -> None:
        """保存内容(可直接写成 JSON 的字典); 失败时抛异常."""
        ...


class JsonFileStateStore:
    """把策略状态写成本地 JSON 文件.

    写入时先写同目录的临时文件并 ``fsync``, 再原子替换目标文件: 写到一半断电或
    进程被杀, 原文件保持完整。
    """

    def __init__(self, path: "str | os.PathLike[str]") -> None:
        """绑定状态文件的路径(目录不存在时在首次保存时创建)."""
        self.path = Path(path)

    def __repr__(self) -> str:
        """便于日志里认出是哪个文件."""
        return f"JsonFileStateStore({str(self.path)!r})"

    def load(self) -> Optional[Mapping[str, Any]]:
        """读出文件内容; 文件不存在时返回 ``None``.

        :raises ValueError: 文件存在但不是合法的 JSON 对象
        """
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise ValueError(
                f"策略状态文件 {self.path} 不是合法的 JSON({exc}); 请修复或移走它"
                "后再启动, 框架不会当作没有文件而覆盖"
            ) from exc
        if not isinstance(data, dict):
            raise ValueError(
                f"策略状态文件 {self.path} 的内容不是 JSON 对象; 请修复或移走它后再启动"
            )
        return data

    def save(self, data: Mapping[str, Any]) -> None:
        """写入文件(临时文件 → fsync → 原子替换)."""
        text = json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        try:
            with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise


def resolve_state_store(state_store: object) -> Optional[StateStore]:
    """把 ``run_live(state_store=)`` 的取值归一成存储对象.

    :param state_store: ``None``(不启用)、路径(字符串或 ``os.PathLike``, 用内置的
        JSON 文件存储)或带 ``load()`` / ``save(data)`` 的对象
    :raises TypeError: 其他取值
    """
    if state_store is None:
        return None
    if isinstance(state_store, (str, os.PathLike)):
        return JsonFileStateStore(state_store)
    if callable(getattr(state_store, "load", None)) and callable(
        getattr(state_store, "save", None)
    ):
        return state_store  # type: ignore[return-value]
    raise TypeError(
        "state_store 须为 None、状态文件路径或带 load() / save(data) 方法的对象, "
        f"收到 {type(state_store).__name__}"
    )


def declared_state_variables(strategy: object) -> Tuple[str, ...]:
    """校验并返回策略类声明的 ``state_variables``.

    :raises ValueError: 不是属性名序列(如写成了单个字符串)、含非法或重复的名字
    """
    cls = type(strategy)
    declared = getattr(cls, "state_variables", ())
    if declared is None:
        return ()
    if isinstance(declared, (str, bytes)) or not isinstance(declared, (tuple, list)):
        raise ValueError(
            f"{cls.__name__}.state_variables 须是属性名的元组或列表, 如 "
            f'("phase", "count"); 收到 {declared!r}'
        )
    names: list[str] = []
    for name in declared:
        if (
            not isinstance(name, str)
            or not name.isidentifier()
            or keyword.iskeyword(name)
        ):
            raise ValueError(
                f"{cls.__name__}.state_variables 里的 {name!r} 不是合法的属性名"
            )
        if name in names:
            raise ValueError(f"{cls.__name__}.state_variables 里 {name!r} 重复出现")
        names.append(name)
    return tuple(names)


def _lossless_problem(value: Any) -> Optional[str]:
    """值不能无损写入 JSON 时返回原因, 否则返回 ``None``."""
    try:
        text = json.dumps(value, allow_nan=False)
    except Exception as exc:  # noqa: BLE001 - 任何编码失败都只是"不能保存"
        return f"不能写入 JSON({type(exc).__name__}: {exc})"
    restored = json.loads(text)
    if not _same(restored, value):
        return (
            "写入 JSON 再读回后与原值不同(整数键的字典会变成字符串键、元组会变成"
            "列表、numpy 标量与枚举会变成内置的数); 请改用字符串键的字典与列表, "
            "数值先用 float() / int() 转成内置类型"
        )
    return None


def _same(restored: Any, original: Any) -> bool:
    """读回的值与原值是否类型、取值都一致(``True == 1`` 这类不算一致)."""
    if type(restored) is not type(original):
        return False
    if isinstance(original, dict):
        return restored.keys() == original.keys() and all(
            _same(restored[key], original[key]) for key in original
        )
    if isinstance(original, list):
        return len(restored) == len(original) and all(
            _same(a, b) for a, b in zip(restored, original)
        )
    return bool(restored == original)


class LiveStateSession:
    """一次实盘会话的状态保存与恢复(Internal).

    由 ``LiveRunner`` 在任何 ``on_start`` 之前创建并挂到各策略实例上, 会话结束
    (含起不来)时摘掉。线程: 恢复在引擎线程; 保存可能来自引擎线程(paper 成交、
    ``save_state()``)、柜台回调线程(柜台成交)与收尾线程, 由一把锁串行。
    """

    def __init__(self, store: StateStore, targets: Mapping[str, Any]) -> None:
        """绑定存储与 ``{策略槽位: 策略实例}``, 并校验各策略的声明.

        :raises ValueError: 某个策略的 ``state_variables`` 声明不合法
        """
        self.store = store
        self._targets: Dict[str, Any] = dict(targets)
        self._declared: Dict[str, Tuple[str, ...]] = {
            slot: declared_state_variables(strategy)
            for slot, strategy in self._targets.items()
        }
        self._lock = threading.Lock()
        # 已完成恢复的槽位: 只有它们的变量才会被保存。没恢复完(启动失败)就保存,
        # 会用 on_start 里的初值覆盖上一次的状态。
        self._ready: set[str] = set()
        # 存储里上一次的内容: 首次恢复时读一次; 保存时沿用其中本次没有恢复的槽位。
        self._loaded: Optional[Dict[str, Any]] = None
        self._load_attempted = False

    @property
    def has_declarations(self) -> bool:
        """本次会话里是否有策略声明了状态变量."""
        return any(self._declared.values())

    def _slot_of(self, strategy: Any) -> Optional[str]:
        for slot, target in self._targets.items():
            if target is strategy:
                return slot
        return None

    def _saved_slots(self) -> Dict[str, Any]:
        if not self._load_attempted:
            loaded = self.store.load()
            if loaded is not None and not isinstance(loaded, Mapping):
                raise ValueError(
                    f"状态存储 {self.store!r} 的 load() 须返回字典或 None, 收到 "
                    f"{type(loaded).__name__}"
                )
            self._loaded = dict(loaded) if loaded is not None else None
            self._load_attempted = True
            if self._loaded is not None:
                version = self._loaded.get("version")
                if isinstance(version, bool) or version != STATE_FORMAT_VERSION:
                    raise ValueError(
                        f"状态存储 {self.store!r} 的格式版本为 {version!r}，当前只支持 "
                        f"version={STATE_FORMAT_VERSION}；请用生成该存储的版本继续，"
                        "或移走它后再启动"
                    )
            if self._loaded is None:
                logger.info("状态存储 %r 里还没有内容, 从初始状态开始", self.store)
        slots = (self._loaded or {}).get("slots", {})
        return dict(slots) if isinstance(slots, Mapping) else {}

    def restore(self, strategy: Any) -> None:
        """在某个策略的 ``on_start`` 之后恢复它声明的变量(每个策略一次).

        先校验声明的属性都已赋值、取值能无损写入 JSON, 再用存储里的值覆盖。

        :raises ValueError: 声明的属性没有赋值、取值不能无损保存, 或存储内容读不出
        """
        slot = self._slot_of(strategy)
        if slot is None or slot in self._ready:
            return
        names = self._declared[slot]
        cls_name = type(strategy).__name__
        if not names:
            return
        for name in names:
            if not hasattr(strategy, name):
                raise ValueError(
                    f"{cls_name}.state_variables 里的 {name} 还没有赋值: 状态变量须"
                    "在 __init__ 或 on_start 里给出初值"
                )
            problem = _lossless_problem(getattr(strategy, name))
            if problem is not None:
                raise ValueError(
                    f"{cls_name} 的状态变量 {name}(类型 "
                    f"{type(getattr(strategy, name)).__name__}){problem}"
                )
        with self._lock:
            saved = self._saved_slots().get(slot)
            if isinstance(saved, Mapping):
                self._apply(strategy, slot, names, saved)
            self._ready.add(slot)

    def _apply(
        self, strategy: Any, slot: str, names: Tuple[str, ...], saved: Mapping[str, Any]
    ) -> None:
        cls_name = type(strategy).__name__
        saved_cls = saved.get("strategy")
        if saved_cls is not None and saved_cls != cls_name:
            logger.warning(
                "状态存储 %r 里槽位 %s 的状态来自策略类 %s, 本次是 %s: 不恢复, 从"
                "初始状态开始(下次保存会覆盖它)",
                self.store,
                slot,
                saved_cls,
                cls_name,
            )
            return
        values = saved.get("variables", {})
        if not isinstance(values, Mapping):
            return
        restored = [name for name in names if name in values]
        for name in restored:
            setattr(strategy, name, values[name])
        missing = [name for name in names if name not in values]
        logger.info(
            "策略 %s(槽位 %s)从 %r 恢复状态变量 %s(保存于 %s)%s",
            cls_name,
            slot,
            self.store,
            restored,
            (self._loaded or {}).get("saved_at", "未知时间"),
            f"; 存储里没有 {missing}, 保持初值" if missing else "",
        )

    def save(self) -> bool:
        """保存已恢复完成的各槽位的状态变量.

        :return: 写入成功为 ``True``; 还没有槽位完成恢复、有变量不能无损保存或存储
            写入失败时记日志并返回 ``False``(存储里上一次的内容不变)
        """
        with self._lock:
            ready = [slot for slot in self._targets if slot in self._ready]
            if not ready:
                return False
            slots: Dict[str, Any] = {}
            try:
                slots = self._saved_slots()
            except Exception as exc:  # noqa: BLE001 - 读不出旧内容时不覆盖
                logger.error(
                    "策略状态未保存: 读不出状态存储 %r 里上一次的内容: %s",
                    self.store,
                    exc,
                )
                return False
            for slot in ready:
                strategy = self._targets[slot]
                variables: Dict[str, Any] = {}
                for name in self._declared[slot]:
                    value = getattr(strategy, name, None)
                    problem = _lossless_problem(value)
                    if problem is not None:
                        logger.error(
                            "策略状态未保存, 存储里保留上一次的内容: %s 的状态变量 "
                            "%s(类型 %s)%s",
                            type(strategy).__name__,
                            name,
                            type(value).__name__,
                            problem,
                        )
                        return False
                    variables[name] = value
                slots[slot] = {
                    "strategy": type(strategy).__name__,
                    "variables": variables,
                }
            payload = {
                "version": STATE_FORMAT_VERSION,
                "saved_at": dt.datetime.now().astimezone().isoformat(),
                "slots": slots,
            }
            try:
                self.store.save(payload)
            except Exception as exc:  # noqa: BLE001 - 保存失败不让会话中止
                logger.error(
                    "策略状态保存到 %r 失败: %s: %s",
                    self.store,
                    type(exc).__name__,
                    exc,
                )
                return False
            self._loaded = payload
            return True
