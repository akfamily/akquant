"""券商桥接共享常量与恢复节奏解析.

``live/_broker_bridge.py`` 及其拆分出的派发 / 订单映射 mixin 共用；
``_broker_bridge.py`` 再导出 ``_resolve_recovery_intervals`` 与
``_CLOSED_ORDER_ID_LIMIT`` 供 ``live/_runner.py`` 使用。
"""

from __future__ import annotations

import math
from typing import Any

from ..log import get_logger

logger = get_logger("gateway.live")


#: recovery 三档节奏的默认间隔(秒): 心跳每拍 / 资金中频 / 全量 sync 低频兜底。
_DEFAULT_RECOVERY_TICK_SEC = 1.0
_DEFAULT_RECOVERY_ACCOUNT_SEC = 5.0
_DEFAULT_RECOVERY_SYNC_SEC = 30.0
#: `_closed_broker_order_ids` 会话级有界 FIFO 上限。它只需要覆盖"委托进终态
#: 之后还会收到多久的后续回报"这个时间窗(内置 broker 是同一 payload 成对
#: 派发 order 与 execution_report, 成交回报最多晚到几秒), 不是"永久记住",
#: 故取一个数量级余量即可, 无需像 recovery 层的去重表那样撑到 5 万/10 万单。
_CLOSED_ORDER_ID_LIMIT = 10000


def _positive_interval(value: Any, default: float, name: str) -> float:
    """把配置值读成正浮点数; 非法值回退默认并告警(不抛异常).

    :param value: 原始配置值,可能是 ``None``/字符串/负数等非法输入。
    :param default: 校验失败时回退的默认值。
    :param name: 配置项名(用于告警信息)。
    :return: 校验通过的正浮点数,或回退的 ``default``。
    """
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        if value is not None:
            logger.warning(
                "gateway_options.%s is not a number (%r), falling back to %s",
                name,
                value,
                default,
            )
        return default
    if not math.isfinite(parsed):
        logger.warning(
            "gateway_options.%s must be finite (got %s), falling back to %s",
            name,
            parsed,
            default,
        )
        return default
    if parsed <= 0:
        logger.warning(
            "gateway_options.%s must be positive (got %s), falling back to %s",
            name,
            parsed,
            default,
        )
        return default
    return parsed


def _resolve_recovery_intervals(options: dict[str, Any]) -> tuple[float, float, float]:
    """解析 recovery 三档间隔并钳制成 tick <= account <= sync.

    柜台限流阈值是部署期才知道的外部约束(不同券商不同), 故三档都可由
    ``gateway_options`` 覆盖 —— 与 ``recovery_mode`` 走同一入口。

    越界**只钳制 + WARNING, 不抛异常**: 参数间有隐含约束(资金刷新不该比心跳还
    密、全量 sync 不该比资金刷新还密), 但让运维在启动时吃 ``ValueError`` 是最差
    的处理方式。风格与 ``normalize_broker_recovery_mode`` 的归一化一致。

    :param options: ``gateway_options`` 字典。
    :return: ``(tick, account, sync)`` 三个间隔(秒)。
    """
    tick = _positive_interval(
        options.get("recovery_interval_sec"),
        _DEFAULT_RECOVERY_TICK_SEC,
        "recovery_interval_sec",
    )
    account = _positive_interval(
        options.get("recovery_account_interval_sec"),
        _DEFAULT_RECOVERY_ACCOUNT_SEC,
        "recovery_account_interval_sec",
    )
    sync = _positive_interval(
        options.get("recovery_sync_interval_sec"),
        _DEFAULT_RECOVERY_SYNC_SEC,
        "recovery_sync_interval_sec",
    )
    if account < tick:
        logger.warning(
            "recovery_account_interval_sec (%s) < recovery_interval_sec (%s); "
            "clamped to the tick interval",
            account,
            tick,
        )
        account = tick
    if sync < account:
        logger.warning(
            "recovery_sync_interval_sec (%s) < recovery_account_interval_sec (%s); "
            "clamped to the account interval",
            sync,
            account,
        )
        sync = account
    return tick, account, sync
