"""回测执行语义（成交价基准 / 时序策略）的解析.

从 :mod:`akquant.backtest.engine` 抽出的执行策略辅助：运行期 ``ExecutionMode``
枚举外观、``ResolvedExecutionPolicy``、``fill_policy`` 与旧
``execution_mode`` / ``timer_execution_policy`` 的解析。``engine`` 继续以原名
导出这些符号，外部导入与行为不变。
"""

import logging
from dataclasses import dataclass
from typing import Any, Literal, Optional, Union, cast

from .. import akquant as _akquant_module
from ._rule_dispatch import FillPolicy

_LEGACY_FILL_POLICY_DICT_MSG = (
    "fill_policy no longer accepts a dict. Use a FillMode object instead:\n"
    '  {"price_basis": "open"}                                   -> NextOpen()\n'
    '  {"price_basis": "close", "bar_offset": 0}                 -> CurrentClose()\n'
    '  {"price_basis": "close", "bar_offset": 0,\n'
    '   "temporal": "next_event"}                                -> '
    'CurrentClose(timer_fill_timing="deferred")\n'
    '  {"price_basis": "close", "bar_offset": 1}                 -> NextClose()\n'
    '  {"price_basis": "ohlc4"}                                  -> NextAverage()\n'
    '  {"price_basis": "hl2"}                                    -> NextHighLowMid()'
)

_RUNTIME_EXECUTION_MODE = getattr(cast(Any, _akquant_module), "ExecutionMode", None)
_RUNTIME_MODE_NEXT_OPEN = getattr(_RUNTIME_EXECUTION_MODE, "NextOpen", "next_open")
_RUNTIME_MODE_CURRENT_CLOSE = getattr(
    _RUNTIME_EXECUTION_MODE, "CurrentClose", "current_close"
)
_RUNTIME_MODE_NEXT_CLOSE = getattr(_RUNTIME_EXECUTION_MODE, "NextClose", "next_close")
_RUNTIME_MODE_NEXT_AVERAGE = getattr(
    _RUNTIME_EXECUTION_MODE, "NextAverage", "next_average"
)
_RUNTIME_MODE_NEXT_HIGH_LOW_MID = getattr(
    _RUNTIME_EXECUTION_MODE, "NextHighLowMid", "next_high_low_mid"
)


@dataclass(frozen=True)
class ResolvedExecutionPolicy:
    """Resolved execution semantics for matching."""

    price_basis: str
    bar_offset: int
    temporal: str
    execution_mode: Any
    source: Literal["fill_policy", "legacy"]


_SUPPORTED_FILL_TEMPORAL: set[str] = {"same_cycle", "next_event"}


def _basis_offset_to_mode(price_basis: str, bar_offset: int) -> Any:
    """Map an already-validated (price_basis, bar_offset) pair to a mode enum.

    No validation, no raise: callers must pass a triple that FillMode._to_core()
    already produced (see FillMode/fill_mode_from_core for the legality rules).
    """
    if price_basis == "open":
        return _RUNTIME_MODE_NEXT_OPEN
    if price_basis == "close":
        return (
            _RUNTIME_MODE_CURRENT_CLOSE if bar_offset == 0 else _RUNTIME_MODE_NEXT_CLOSE
        )
    if price_basis == "ohlc4":
        return _RUNTIME_MODE_NEXT_AVERAGE
    return _RUNTIME_MODE_NEXT_HIGH_LOW_MID


def _resolve_execution_policy(
    execution_mode: Union[Any, str],
    timer_execution_policy: str,
    fill_policy: Optional[FillPolicy],
    logger: logging.Logger,
) -> ResolvedExecutionPolicy:
    resolved_execution_mode = execution_mode
    resolved_timer_policy = str(timer_execution_policy).strip().lower()
    resolved_price_basis = "open"
    resolved_bar_offset = 1
    resolved_source: Literal["fill_policy", "legacy"] = "legacy"
    if fill_policy is not None:
        if not isinstance(fill_policy, dict):
            raise TypeError("internal: fill_policy must be pre-translated to dict")
        resolved_price_basis = str(fill_policy["price_basis"])
        resolved_bar_offset = int(fill_policy["bar_offset"])
        resolved_timer_policy = str(fill_policy["temporal"])
        resolved_execution_mode = _basis_offset_to_mode(
            resolved_price_basis, resolved_bar_offset
        )
        resolved_source = "fill_policy"

    if isinstance(resolved_execution_mode, str):
        mode_text = str(resolved_execution_mode).strip()
        mode_raw = mode_text.split(".", 1)[-1] if "." in mode_text else mode_text
        mode_compact = mode_raw.replace(" ", "").replace("-", "_")
        mode_key = mode_compact.lower()
        mode_map = {
            "open": (_RUNTIME_MODE_NEXT_OPEN, "open", 1),
            "close": (_RUNTIME_MODE_CURRENT_CLOSE, "close", 0),
            "next_open": (_RUNTIME_MODE_NEXT_OPEN, "open", 1),
            "nextopen": (_RUNTIME_MODE_NEXT_OPEN, "open", 1),
            "current_close": (_RUNTIME_MODE_CURRENT_CLOSE, "close", 0),
            "currentclose": (_RUNTIME_MODE_CURRENT_CLOSE, "close", 0),
            "next_close": (_RUNTIME_MODE_NEXT_CLOSE, "close", 1),
            "nextclose": (_RUNTIME_MODE_NEXT_CLOSE, "close", 1),
            "next_average": (_RUNTIME_MODE_NEXT_AVERAGE, "ohlc4", 1),
            "nextaverage": (_RUNTIME_MODE_NEXT_AVERAGE, "ohlc4", 1),
            "next_high_low_mid": (_RUNTIME_MODE_NEXT_HIGH_LOW_MID, "hl2", 1),
            "nexthighlowmid": (_RUNTIME_MODE_NEXT_HIGH_LOW_MID, "hl2", 1),
            "ohlc4": (_RUNTIME_MODE_NEXT_AVERAGE, "ohlc4", 1),
            "hl2": (_RUNTIME_MODE_NEXT_HIGH_LOW_MID, "hl2", 1),
        }
        mode_tuple = mode_map.get(mode_key)
        if not mode_tuple:
            logger.warning(
                "Unknown execution mode '%s', defaulting to NextOpen",
                resolved_execution_mode,
            )
            mode_tuple = (_RUNTIME_MODE_NEXT_OPEN, "open", 1)
        resolved_mode_enum, mapped_basis, mapped_offset = mode_tuple
        if fill_policy is None:
            resolved_price_basis = mapped_basis
            resolved_bar_offset = mapped_offset
    else:
        resolved_mode_enum = resolved_execution_mode
        if fill_policy is None:
            reverse_mode_map = {
                _RUNTIME_MODE_NEXT_OPEN: ("open", 1),
                _RUNTIME_MODE_CURRENT_CLOSE: ("close", 0),
                _RUNTIME_MODE_NEXT_CLOSE: ("close", 1),
                _RUNTIME_MODE_NEXT_AVERAGE: ("ohlc4", 1),
                _RUNTIME_MODE_NEXT_HIGH_LOW_MID: ("hl2", 1),
            }
            mapped_basis, mapped_offset = reverse_mode_map.get(
                resolved_mode_enum, ("open", 1)
            )
            resolved_price_basis = mapped_basis
            resolved_bar_offset = mapped_offset

    if resolved_timer_policy not in _SUPPORTED_FILL_TEMPORAL:
        raise ValueError(
            "timer_execution_policy must be one of: same_cycle, next_event"
        )

    return ResolvedExecutionPolicy(
        price_basis=resolved_price_basis,
        bar_offset=resolved_bar_offset,
        temporal=resolved_timer_policy,
        execution_mode=resolved_mode_enum,
        source=resolved_source,
    )


def _raise_if_legacy_execution_policy_used(
    *, legacy_mode_used: bool, legacy_timer_used: bool, api_name: str
) -> None:
    if not (legacy_mode_used or legacy_timer_used):
        return
    raise ValueError(
        f"{api_name} no longer accepts execution_mode/timer_execution_policy; "
        "please use fill_policy"
    )
