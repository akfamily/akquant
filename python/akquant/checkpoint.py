import os
import pickle
from importlib import metadata
from typing import Any, Optional, Tuple

from .akquant import DataFeed, Engine
from .log import get_logger

logger = get_logger("checkpoint")

#: 当前 checkpoint 快照 schema 版本 (v3：引擎状态带 AKQS 版本头，Instrument 改为
#: core + kind 布局)。旧版本存档不再支持静默推断。
CHECKPOINT_SCHEMA_VERSION = 3

#: 迁移到 ``akquant.strategy`` 子包后改过名的模块: 旧名 -> 新名.
_LEGACY_STRATEGY_MODULE_RENAMES = {
    "inspect": "inspection",
    "logging": "log",
    "time": "timing",
}


def _remap_legacy_strategy_module(module: str) -> str:
    """把旧存档 pickle 里记录的 ``akquant.strategy_*`` 模块名映射到子包路径."""
    prefix = "akquant.strategy_"
    if not module.startswith(prefix):
        return module
    suffix = module[len(prefix) :]
    suffix = _LEGACY_STRATEGY_MODULE_RENAMES.get(suffix, suffix)
    return f"akquant.strategy.{suffix}"


class _CheckpointUnpickler(pickle.Unpickler):
    """兼容旧存档: 策略模块迁入 ``akquant.strategy`` 子包前的 pickle 引用仍可解析."""

    def find_class(self, module: str, name: str) -> Any:
        return super().find_class(_remap_legacy_strategy_module(module), name)


def _ensure_supported_schema(schema_version: Any) -> None:
    """校验存档 schema 版本; 不兼容时给出重新生成存档的提示."""
    if schema_version != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            "Checkpoint schema 版本不兼容："
            f"存档为 {schema_version!r}，当前需要 {CHECKPOINT_SCHEMA_VERSION}。"
            "旧存档不再支持静默推断，请用旧版本 AKQuant 读取，"
            "或重新运行回测生成 checkpoint"
        )


try:
    _VERSION = metadata.version("akquant")
except metadata.PackageNotFoundError:
    _VERSION = "0.0.0+unknown"


def _iter_strategy_graph(root_strategy: Any) -> list[Any]:
    """Collect primary and slot strategies for transient attr stripping."""
    stack = [root_strategy]
    collected: list[Any] = []
    seen: set[int] = set()
    while stack:
        current = stack.pop()
        current_id = id(current)
        if current_id in seen:
            continue
        seen.add(current_id)
        collected.append(current)
        raw_slots = getattr(current, "_slot_strategies", None)
        if isinstance(raw_slots, dict):
            for slot_strategy in raw_slots.values():
                stack.append(slot_strategy)
    return collected


def _extract_resolved_config(config: Any) -> Optional[dict[str, Any]]:
    """Normalize the save_checkpoint config argument into a plain dict or None.

    Accepts a BacktestResult (reads .resolved_config), a plain dict, or None.
    """
    if config is None:
        return None
    resolved = getattr(config, "resolved_config", None)
    if isinstance(resolved, dict):
        return dict(resolved)
    if isinstance(config, dict):
        return dict(config)
    return None


def save_checkpoint(
    engine: Engine,
    strategy: Any,
    filepath: str,
    *,
    config: Any = None,
) -> None:
    """
    保存当前运行状态到检查点文件 (checkpoint).

    :param engine: akquant.Engine 实例
    :param strategy: 策略实例
    :param filepath: 保存路径 (包含文件名)
    :param config: 必传。已解析运行时配置来源，用于保存 `InstrumentSpec`、
        `MarketRulesConfig` 与 broker_profile 等，续跑时据此继承规则 (issue #282)。
        可传 BacktestResult (自动读取 ``result.resolved_config``) 或含
        ``instrument_rules.instruments`` 的配置 dict；为 None 或缺少品种规格时抛
        ``ValueError``。续跑要继承风控配置 (RiskConfig) 与时区，须传
        ``config=result``：引擎状态本身不含这两项。
    """
    # 1. Get binary state from Rust Engine
    # Note: engine.get_state_bytes returns bytes directly in Python
    engine_bytes = engine.get_state_bytes()  # type: ignore[attr-defined]

    default_strategy_id = str(getattr(strategy, "_owner_strategy_id", "") or "").strip()
    if not default_strategy_id:
        default_strategy_id = str(engine.get_default_strategy_id() or "").strip()
    if not default_strategy_id:
        default_strategy_id = "_default"

    slot_ids: list[str] = []
    try:
        slot_ids = [
            str(slot_id).strip()
            for slot_id in engine.get_strategy_slot_ids()
            if str(slot_id).strip()
        ]
    except Exception:
        slot_ids = []
    if not slot_ids:
        raw_slot_ids = getattr(strategy, "_strategy_slot_ids", [])
        if isinstance(raw_slot_ids, list):
            slot_ids = [
                str(slot_id).strip() for slot_id in raw_slot_ids if str(slot_id).strip()
            ]
    if default_strategy_id not in slot_ids:
        slot_ids.insert(0, default_strategy_id)

    backtest_config = _extract_resolved_config(config)
    instrument_specs: dict[str, Any] = {}
    market_rules_payload: Any = None
    broker_profile_payload: Any = None
    if isinstance(backtest_config, dict):
        rules_payload = backtest_config.get("instrument_rules")
        if isinstance(rules_payload, dict) and isinstance(
            rules_payload.get("instruments"), dict
        ):
            instrument_specs = dict(rules_payload["instruments"])
        market_rules_payload = backtest_config.get("market_rules")
        broker_profile_payload = backtest_config.get("broker_profile")
    if not instrument_specs:
        raise ValueError(
            "save_checkpoint 需要传入 config=result（或含 instrument_rules 的 "
            "resolved_config 字典）以保存 InstrumentSpec 与 MarketRulesConfig"
        )

    snapshot = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "engine_state": engine_bytes,
        "strategy": strategy,
        "strategy_topology": {
            "default_strategy_id": default_strategy_id,
            "slot_ids": slot_ids,
        },
        "backtest_config": backtest_config,
        "instrument_specs": instrument_specs,
        "market_rules": market_rules_payload,
        "broker_profile": broker_profile_payload,
        "version": _VERSION,
    }

    transient_backups: list[tuple[Any, dict[str, Any]]] = []
    for current_strategy in _iter_strategy_graph(strategy):
        attr_backup: dict[str, Any] = {}
        # _framework_run_info(self.run_info)属于这一次运行, 存档里不保存; 续跑时以
        # run_from_checkpoint(run_info=) 为准。Strategy.__getstate__ 也会去掉它,
        # 这里再去一次, 覆盖子类自己重写 __getstate__ 的情况。
        for attr_name in ("_engine", "_analyzer_manager", "_framework_run_info"):
            if hasattr(current_strategy, attr_name):
                attr_backup[attr_name] = getattr(current_strategy, attr_name)
                delattr(current_strategy, attr_name)
        transient_backups.append((current_strategy, attr_backup))
    try:
        with open(filepath, "wb") as f:
            pickle.dump(snapshot, f)
    finally:
        for current_strategy, attr_backup in transient_backups:
            for attr_name, attr_value in attr_backup.items():
                setattr(current_strategy, attr_name, attr_value)
    logger.info("Checkpoint saved to %s", filepath)


def load_checkpoint(
    filepath: str, data_feed: Optional[DataFeed] = None
) -> Tuple[Engine, Any]:
    """
    从检查点文件恢复引擎与策略状态 (checkpoint restore).

    :param filepath: 检查点文件路径
    :param data_feed: 新的数据源 (可选). 如果为 None，则引擎无数据源，需后续手动添加.
    :return: (engine, strategy)
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint file not found: {filepath}")

    with open(filepath, "rb") as f:
        snapshot = _CheckpointUnpickler(f).load()

    schema_version = snapshot.get("schema_version")
    _ensure_supported_schema(schema_version)

    # 1. Restore Strategy
    strategy = snapshot["strategy"]
    topology = snapshot.get("strategy_topology", {})
    if not isinstance(topology, dict):
        topology = {}

    # 2. Initialize new Engine
    engine = Engine()

    # 3. Set DataFeed if provided
    if data_feed:
        engine.add_data(data_feed)

    # 4. Load Rust State
    # This restores portfolio, orders, and sets snapshot_time
    engine.load_state_bytes(snapshot["engine_state"])  # type: ignore[attr-defined]

    # 5. Restore Strategy reference to Engine if necessary
    # Note: Strategy class in akquant doesn't hold 'engine' reference explicitly.
    # But if user strategy does, they should handle it or we can try.
    if hasattr(strategy, "engine"):
        strategy.engine = engine
    default_strategy_id = str(topology.get("default_strategy_id", "") or "").strip()
    if default_strategy_id:
        setattr(strategy, "_owner_strategy_id", default_strategy_id)
    slot_ids = topology.get("slot_ids", [])
    if isinstance(slot_ids, list):
        normalized_slot_ids = [
            str(slot_id).strip() for slot_id in slot_ids if str(slot_id).strip()
        ]
        if normalized_slot_ids:
            setattr(strategy, "_strategy_slot_ids", normalized_slot_ids)
    setattr(strategy, "_warm_start_checkpoint_schema", schema_version)
    # 携带检查点持久化的运行时配置，供 run_from_checkpoint 自动继承 (issue #282)
    restored_config = snapshot.get("backtest_config")
    setattr(
        strategy,
        "_warm_start_backtest_config",
        dict(restored_config) if isinstance(restored_config, dict) else None,
    )
    # print(f"Warm start loaded from {filepath}. Snapshot time: {engine.snapshot_time}")

    return engine, strategy
