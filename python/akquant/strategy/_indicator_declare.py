"""指标声明期的命名、重名检查与参数归一化.

从 ``strategy/indicators.py`` 拆出: candle 分量键撞键检查、声明轮次内的重名
登记、省略 ``name`` 时的自动命名、``symbols`` 与 ``input_mode`` 的归一化。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple, Union


def _check_candle_key_collision(
    strategy: Any, name: str, outs: Optional[Tuple[str, ...]], candle: bool
) -> None:
    """同一 owner 内, candle 分量键不能与其他声明的上报键重名(先后顺序都查).

    否则 ``ha.open`` 这条普通线和 candle 组 ``ha`` 的 open 分量会落到同一个
    ``(owner, indicator_key)`` 定义上, 前端拼 K 线时混进别的指标的点。

    :raises ValueError: 重名
    """
    if outs:
        new_keys = {f"{name}.{out}" for out in outs}
    else:
        new_keys = {name}
    for other_name, other in strategy._incremental_indicators.items():
        if other_name == name:
            continue  # 同名重声明是覆盖, 不是撞键
        other_candle = other.render_type == "candle"
        if not (candle or other_candle):
            continue
        other_keys = {entry.key for entry in other.report_entries(other_name, None)}
        clash = sorted(new_keys & other_keys)
        if clash:
            group = name if candle else other_name
            raise ValueError(
                f"I(name={name!r}) 的上报键 {clash!r} 与本策略 candle 指标 "
                f"{group!r} 的分量键重名; 请换一个 name"
            )


def _claim_indicator_name(
    strategy: Any,
    indicator_name: str,
    indicator: Any,
    factory: Optional[Callable[[], Any]],
) -> None:
    """登记本轮声明的指标名, 同一轮里第二次出现则报错.

    "一轮"指首跑的 ``__init__`` + ``on_start``, 或 warm start 恢复时重跑的
    那一遍 ``on_start``(``_on_start_internal`` 在恢复开始时清空登记)。
    不能用 ``_incremental_indicators`` 的键判断: 恢复时字典里本来就有首跑
    的声明, 重跑 ``on_start`` 的同名声明是合法的。
    """
    declared: Dict[str, str] = strategy.__dict__.setdefault(
        "_declared_indicator_names", {}
    )
    if indicator is not None:
        kind = type(indicator).__name__
    else:
        kind = str(getattr(factory, "__name__", "") or "factory")
    previous = declared.get(indicator_name)
    if previous is not None:
        raise ValueError(
            f"指标名 {indicator_name!r} 重复声明: 第一次是 {previous}, "
            f"第二次是 {kind}。同名声明会互相覆盖, 两个指标读到同一组值; "
            f"请给其中一个换一个 name=(省略 name 时按类名自动编号, "
            f"显式名字也不能与自动编号 ema、ema_2 等撞名)。"
            f"指标声明应放在 on_start（或 __init__）里, 不要写在 on_bar 等"
            f"回调中: 在回调里声明会从第二根 bar 起因重名而报错"
        )
    declared[indicator_name] = kind


def _resolve_indicator_name(
    strategy: Any,
    name: Optional[str],
    indicator: Any,
    factory: Optional[Callable[[], Any]],
) -> str:
    """省略 ``name`` 时按指标类名生成一个稳定且不重名的标识.

    稳定很重要: warm start 恢复时 ``on_start`` 会重跑一遍声明, 生成的名字
    必须与存档里的一致才能命中 ``is_restored`` 分支。同一个策略里声明顺序
    不变, 生成的序号就不变。
    """
    explicit = str(name or "").strip()
    if explicit:
        return explicit
    if indicator is not None:
        base = type(indicator).__name__.lower()
    else:
        factory_name = str(getattr(factory, "__name__", "")).strip("_").lower()
        base = (
            factory_name if factory_name and factory_name != "<lambda>" else "indicator"
        )
    # 按声明顺序计数而非查字典是否已占用: 后者在 warm start 恢复时(字典已
    # 含首跑的声明)会永远追加后缀, 让恢复的状态被孤立。
    counts: Dict[str, int] = strategy.__dict__.setdefault(
        "_indicator_auto_name_counts", {}
    )
    ordinal = counts.get(base, 0) + 1
    counts[base] = ordinal
    return base if ordinal == 1 else f"{base}_{ordinal}"


def _normalize_indicator_symbols(
    strategy: Any,
    symbols: Optional[Union[str, List[str], Tuple[str, ...], set[str]]],
) -> Optional[set[str]]:
    if symbols is None:
        return None
    if isinstance(symbols, str):
        symbol_text = symbols.strip()
        if not symbol_text:
            raise ValueError("symbols cannot contain empty symbol")
        return {symbol_text}
    if isinstance(symbols, (list, tuple, set)):
        normalized: set[str] = set()
        for symbol in symbols:
            symbol_text = str(symbol).strip()
            if not symbol_text:
                raise ValueError("symbols cannot contain empty symbol")
            normalized.add(symbol_text)
        if not normalized:
            raise ValueError("symbols cannot be empty")
        return normalized
    raise TypeError("symbols must be str, list[str], tuple[str, ...], set[str]")


def _normalize_incremental_input_mode(
    strategy: Any, source: str, input_mode: str
) -> str:
    input_mode_key = str(input_mode).strip().lower()
    valid_modes = {"source", "hl", "hlc", "ohlc", "close_volume"}
    if input_mode_key not in valid_modes:
        raise ValueError(
            "input_mode must be one of: source, hl, hlc, ohlc, close_volume"
        )
    if input_mode_key == "source" and source not in {
        "open",
        "high",
        "low",
        "close",
        "volume",
    }:
        raise ValueError("source must be one of: open, high, low, close, volume")
    return input_mode_key
