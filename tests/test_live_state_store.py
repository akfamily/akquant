"""run_live(state_store=...): 实盘策略状态变量的保存与恢复.

策略用类属性 ``state_variables`` 声明要保存的属性名。会话里每批成交回调之后、会话
结束时、策略调用 ``save_state()`` 时保存; 下一次会话在 ``on_start`` 之后恢复。
"""

import enum
import json
import logging
import os
import pickle
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import pytest
from akquant import (
    AssetType,
    Instrument,
    JsonFileStateStore,
    Strategy,
    run_backtest,
    run_live,
)
from akquant.akquant import Bar
from akquant.gateway.broker_event_bridge import BrokerEventBridge
from akquant.live._payload_utils import payload_field
from akquant.live._runner import _StrategyCallbackFanout

SYM = "600000.SH"
DAYS = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]


def _instrument(symbol: str = SYM) -> Instrument:
    return Instrument(
        symbol=symbol,
        asset_type=AssetType.Stock,
        multiplier=1.0,
        margin_ratio=1.0,
        tick_size=0.01,
        lot_size=1,
        option_type=None,
        strike_price=None,
        expiry_date=None,
    )


def _bars(days: Sequence[str] = DAYS) -> List[Bar]:
    return [
        Bar(
            timestamp=int(pd.Timestamp(f"{day} 15:00", tz="Asia/Shanghai").value),
            open=10.0,
            high=10.5,
            low=9.5,
            close=10.0,
            volume=100000.0,
            symbol=SYM,
        )
        for day in days
    ]


def _run(strategy: Any, **kwargs: Any) -> Any:
    run_live(
        strategy_cls=strategy,
        instruments=[_instrument()],
        broker="replay",
        trading_mode="paper",
        gateway_options={"bars": _bars(), "freq": "1d"},
        cash=1_000_000.0,
        show_progress=False,
        duration="60s",
        **kwargs,
    )
    return strategy


def _slot(path: Path, slot: str = "_default") -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return dict(data["slots"][slot]["variables"])


class _Counter(Strategy):
    """数 bar、数成交; 首根 bar 买入一次."""

    state_variables = ("bars", "fills", "phase")

    #: 每根 bar 开头读到的 (bars, fills, phase)
    seen: List[Any]
    #: 每根 bar 开头状态文件里的 fills(文件不存在为 None)
    fills_on_disk: List[Optional[int]]
    path: Optional[Path] = None

    def on_start(self) -> None:
        self.bars = 0
        self.fills = 0
        self.phase = "idle"
        self.seen = []
        self.fills_on_disk = []

    def on_bar(self, bar: Bar) -> None:
        self.seen.append((self.bars, self.fills, self.phase))
        if self.path is not None:
            self.fills_on_disk.append(
                _slot(self.path)["fills"] if self.path.exists() else None
            )
        self.bars += 1
        if self.phase == "idle":
            self.phase = "entered"
            self.buy(symbol=bar.symbol, quantity=100)

    def on_trade(self, trade: Any) -> None:
        self.fills += 1


# --- 保存与恢复 -------------------------------------------------------------


def test_state_is_saved_at_stop_and_restored_after_on_start(tmp_path: Path) -> None:
    """第一段会话结束时落盘; 第二段会话在 on_start 之后恢复, 接着往下数."""
    path = tmp_path / "state.json"
    first = _run(_Counter(), state_store=str(path))
    assert first.bars == 4 and first.fills == 1
    assert _slot(path) == {"bars": 4, "fills": 1, "phase": "entered"}

    second = _run(_Counter(), state_store=path)
    # on_start 里赋的初值被文件里的值覆盖
    assert second.seen[0] == (4, 1, "entered")
    # 已经进过场, 不再买入
    assert second.fills == 1
    assert _slot(path) == {"bars": 8, "fills": 1, "phase": "entered"}


def test_state_is_saved_right_after_trade_callbacks(tmp_path: Path) -> None:
    """成交回调之后立即保存: 下一根 bar 开头文件里已经是成交后的值."""
    path = tmp_path / "state.json"
    strategy = _Counter()
    strategy.path = path
    _run(strategy, state_store=path)

    assert strategy.fills == 1
    # 成交之前文件还不存在; 成交之后的每根 bar 开头, 文件里 fills 已是 1
    assert None in strategy.fills_on_disk
    after = strategy.fills_on_disk[strategy.fills_on_disk.index(None) + 1 :]
    assert after and set(after) == {1}
    assert strategy.fills_on_disk[-1] == 1


class _Explicit(Strategy):
    state_variables = ("stage",)
    path: Path
    saved: List[bool]
    on_disk: List[Any]

    def on_start(self) -> None:
        self.stage = 0
        self.saved = []
        self.on_disk = []

    def on_bar(self, bar: Bar) -> None:
        self.stage += 1
        self.saved.append(self.save_state())
        self.on_disk.append(_slot(self.path)["stage"])


def test_save_state_writes_immediately(tmp_path: Path) -> None:
    """没有成交时, 策略调用 save_state() 立即落盘并返回 True."""
    strategy = _Explicit()
    strategy.path = tmp_path / "state.json"
    _run(strategy, state_store=strategy.path)

    assert strategy.saved == [True, True, True, True]
    assert strategy.on_disk == [1, 2, 3, 4]


def test_save_state_is_a_no_op_in_backtest_and_without_a_store(tmp_path: Path) -> None:
    """回测、以及没传 state_store 的实盘会话: save_state() 返回 False, 不写文件."""

    class _Probe(Strategy):
        state_variables = ("n",)
        results: List[bool]

        def on_start(self) -> None:
            self.n = 0
            self.results = []

        def on_bar(self, bar: Bar) -> None:
            self.results.append(self.save_state())

    live = _run(_Probe())
    assert live.results and not any(live.results)

    frame = pd.DataFrame(
        {
            "open": 10.0,
            "high": 10.5,
            "low": 9.5,
            "close": 10.0,
            "volume": 1000.0,
            "symbol": SYM,
        },
        index=pd.date_range("2024-01-02", periods=3, freq="B", tz="Asia/Shanghai"),
    )
    backtest = _Probe()
    run_backtest(data=frame, strategy=backtest, symbols=SYM, show_progress=False)
    assert backtest.results and not any(backtest.results)
    assert list(tmp_path.iterdir()) == []


def test_missing_variables_in_the_file_keep_their_initial_values(
    tmp_path: Path,
) -> None:
    """文件里没有的变量(新版本策略新增的)保持 on_start 里的初值."""
    path = tmp_path / "state.json"
    JsonFileStateStore(path).save(
        {
            "version": 1,
            "slots": {"_default": {"strategy": "_Counter", "variables": {"bars": 7}}},
        }
    )
    strategy = _run(_Counter(), state_store=path)
    assert strategy.seen[0] == (7, 0, "idle")


@pytest.mark.parametrize("bad_version", [2, "1", None, True])
def test_unsupported_state_version_is_rejected(
    tmp_path: Path, bad_version: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """存储格式版本不匹配(或缺失)时会话起不来, 文件原样保留."""
    path = tmp_path / "state.json"
    payload: Dict[str, Any] = {
        "slots": {"_default": {"strategy": "_Counter", "variables": {"bars": 7}}},
    }
    if bad_version is not None:
        payload["version"] = bad_version
    JsonFileStateStore(path).save(payload)
    before = path.read_text(encoding="utf-8")
    with caplog.at_level(logging.CRITICAL):
        strategy = _run(_Counter(), state_store=path)
    assert _aborted_with(caplog, "格式版本")
    assert strategy.seen == []
    assert path.read_text(encoding="utf-8") == before


def test_state_saved_by_another_strategy_class_is_not_restored(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """文件里该槽位的状态来自另一个策略类: 不恢复并告警(不把别的策略的值装进来)."""
    path = tmp_path / "state.json"
    JsonFileStateStore(path).save(
        {
            "version": 1,
            "slots": {
                "_default": {
                    "strategy": "SomethingElse",
                    "variables": {"bars": 7, "fills": 3, "phase": "entered"},
                }
            },
        }
    )
    with caplog.at_level(logging.WARNING):
        strategy = _run(_Counter(), state_store=path)

    assert strategy.seen[0] == (0, 0, "idle")
    assert any(
        "SomethingElse" in r.getMessage() and r.levelno == logging.WARNING
        for r in caplog.records
    )


class _Volatile(Strategy):
    """第二根 bar 起把状态变量改成不能无损保存的值."""

    state_variables = ("payload",)
    bad_value: Any = (1, 2)
    results: List[bool]

    def on_start(self) -> None:
        self.payload = "ok"
        self.results = []

    def on_bar(self, bar: Bar) -> None:
        if self.results:
            self.payload = self.bad_value
        self.results.append(self.save_state())


class _ExplodingDict(Dict[str, Any]):
    def items(self) -> Any:
        raise RuntimeError("changed size during iteration")


@pytest.mark.parametrize(
    "bad", [(1, 2), _ExplodingDict(a=1)], ids=["tuple", "encoder-raises"]
)
def test_unsavable_value_at_runtime_skips_the_save_and_keeps_the_old_state(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, bad: Any
) -> None:
    """运行中变量变成不能无损保存的值: 该次不保存并记 ERROR, 会话继续, 旧内容保留."""
    path = tmp_path / "state.json"
    strategy = _Volatile()
    strategy.bad_value = bad
    with caplog.at_level(logging.ERROR):
        _run(strategy, state_store=path)

    assert strategy.results == [True, False, False, False]
    assert _slot(path) == {"payload": "ok"}
    assert any(
        r.levelno == logging.ERROR and "payload" in r.getMessage()
        for r in caplog.records
    )
    assert not any(r.levelno == logging.CRITICAL for r in caplog.records)


# --- 启动时的严格校验 ---------------------------------------------------------
#
# 实盘会话里 on_start 阶段的异常不会从 run_live 抛出: runner 记一条 CRITICAL、以
# "ABORTED ON ERROR" 收尾。下面按这个口径断言: 有 CRITICAL、一根 bar 都没跑。


def _aborted_with(caplog: pytest.LogCaptureFixture, text: str) -> bool:
    return any(
        r.levelno == logging.CRITICAL and text in r.getMessage() for r in caplog.records
    )


def _strategy_with(value: Any) -> Any:
    class _Holder(Strategy):
        state_variables = ("payload",)

        bars_seen = 0

        def on_start(self) -> None:
            self.payload = value

        def on_bar(self, bar: Bar) -> None:
            self.bars_seen += 1

    return _Holder()


class _Phase(enum.IntEnum):
    IDLE = 0


@pytest.mark.parametrize(
    "value",
    [
        {1: "a"},
        (1, 2),
        float("nan"),
        {"when": pd.Timestamp("2024-01-02")},
        {1, 2},
        np.float64(1.5),
        [_Phase.IDLE],
    ],
    ids=["int-key", "tuple", "nan", "timestamp", "set", "numpy-scalar", "int-enum"],
)
def test_values_that_do_not_survive_json_are_rejected_at_start(
    tmp_path: Path, value: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """存取一次后会变样(整数键、元组、NaN、numpy 标量、枚举)或写不进 JSON 的值.

    会话起不来, 不写文件。
    """
    path = tmp_path / "state.json"
    with caplog.at_level(logging.CRITICAL):
        strategy = _run(_strategy_with(value), state_store=path)
    assert _aborted_with(caplog, "payload")
    assert strategy.bars_seen == 0
    assert not path.exists()


@pytest.mark.parametrize(
    "value",
    [0, 1.5, "text", True, None, [1, [2, "x"]], {"a": {"b": [1, 2.0, None]}}],
)
def test_plain_json_values_are_accepted(tmp_path: Path, value: Any) -> None:
    """JSON 原生的值(数、字符串、布尔、None、列表、字符串键的字典)照常保存."""
    path = tmp_path / "state.json"
    strategy = _run(_strategy_with(value), state_store=path)
    assert strategy.bars_seen == 4
    assert _slot(path) == {"payload": value}


def test_declared_variable_never_assigned_is_rejected_at_start(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """声明了却没有在 __init__ / on_start 里赋值的变量: 会话起不来."""

    class _Forgetful(Strategy):
        state_variables = ("never_set",)
        bars_seen = 0

        def on_bar(self, bar: Bar) -> None:
            self.bars_seen += 1

    path = tmp_path / "state.json"
    with caplog.at_level(logging.CRITICAL):
        strategy = _run(_Forgetful(), state_store=path)
    assert _aborted_with(caplog, "never_set 还没有赋值")
    assert strategy.bars_seen == 0
    assert not path.exists()


@pytest.mark.parametrize("bad", ["bars", ("bars", 1), ("bars", "bars"), ("not ok",)])
def test_malformed_declaration_is_rejected_at_the_entry(
    tmp_path: Path, bad: Any
) -> None:
    """state_variables 须是不重复的属性名序列; 否则在连接行情之前抛 ValueError."""

    class _Bad(Strategy):
        state_variables = bad
        started = False

        def on_start(self) -> None:
            type(self).started = True

    with pytest.raises(ValueError, match="state_variables"):
        _run(_Bad(), state_store=tmp_path / "state.json")
    assert _Bad.started is False


def test_store_without_load_and_save_is_rejected_at_the_entry() -> None:
    """state_store 须是路径或带 load() / save() 的对象."""
    with pytest.raises(TypeError, match="state_store"):
        _run(_Counter(), state_store=object())


def test_corrupt_file_stops_the_session_and_is_left_untouched(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """状态文件读不出来: 会话起不来, 文件原样保留(不当作没有文件而覆盖)."""
    path = tmp_path / "state.json"
    path.write_text("{ not json", encoding="utf-8")
    with caplog.at_level(logging.CRITICAL):
        strategy = _run(_Counter(), state_store=path)
    assert _aborted_with(caplog, "state.json")
    assert strategy.seen == []
    assert path.read_text(encoding="utf-8") == "{ not json"


def test_failed_start_does_not_overwrite_the_previous_state(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """on_start 抛错的会话: 收尾时不保存, 上一次的状态文件不被初值覆盖."""
    path = tmp_path / "state.json"
    _run(_Counter(), state_store=path)
    before = path.read_text(encoding="utf-8")

    class _Broken(_Counter):
        def on_start(self) -> None:
            super().on_start()
            raise RuntimeError("boom in on_start")

    with caplog.at_level(logging.CRITICAL):
        strategy = _run(_Broken(), state_store=path)
    assert _aborted_with(caplog, "boom in on_start")
    assert strategy.seen == []
    assert path.read_text(encoding="utf-8") == before


def test_store_given_but_nothing_declared_warns_and_writes_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """传了 state_store 而没有策略声明 state_variables: 告警一次, 不写文件."""

    class _Plain(Strategy):
        def on_bar(self, bar: Bar) -> None:
            pass

    path = tmp_path / "state.json"
    with caplog.at_level(logging.WARNING):
        _run(_Plain(), state_store=path)
    assert not path.exists()
    assert any("state_variables" in r.getMessage() for r in caplog.records)


# --- 会话结束后的实例 ---------------------------------------------------------


def test_binding_is_removed_when_the_session_ends(tmp_path: Path) -> None:
    """会话结束后实例不再绑着状态存储: save_state() 返回 False, 文件不再变."""
    path = tmp_path / "state.json"
    strategy = _run(_Counter(), state_store=path)
    before = path.read_text(encoding="utf-8")

    strategy.bars = 999
    assert strategy.save_state() is False
    assert path.read_text(encoding="utf-8") == before


def test_binding_is_not_pickled() -> None:
    """状态存储的绑定属于那一次会话(内含锁), 不随策略实例进存档."""
    strategy = _Counter()
    strategy.__dict__["_framework_state_session"] = threading.Lock()
    state = strategy.__getstate__()
    assert "_framework_state_session" not in state
    pickle.dumps(state.get("state_variables", ()))


# --- 多槽位 ------------------------------------------------------------------


class _Tally(Strategy):
    state_variables = ("ticks",)
    first: Optional[int] = None

    def on_start(self) -> None:
        self.ticks = 0

    def on_bar(self, bar: Bar) -> None:
        if self.first is None:
            self.first = self.ticks
        self.ticks += 1


def test_each_slot_keeps_its_own_state(tmp_path: Path) -> None:
    """多槽位: 各槽位的变量分开保存、分开恢复."""
    path = tmp_path / "state.json"
    _run(_Counter(), state_store=path, strategies_by_slot={"aux": _Tally()})
    assert _slot(path, "aux") == {"ticks": 4}
    assert _slot(path)["bars"] == 4

    main, aux = _Counter(), _Tally()
    _run(main, state_store=path, strategies_by_slot={"aux": aux})
    assert main.seen[0][0] == 4
    assert aux.first == 4


def test_slots_absent_from_this_session_are_kept_in_the_file(tmp_path: Path) -> None:
    """文件里有、本次会话没有的槽位: 保存时原样保留, 不被丢掉."""
    path = tmp_path / "state.json"
    _run(_Counter(), state_store=path, strategies_by_slot={"aux": _Tally()})

    _run(_Counter(), state_store=path)
    assert _slot(path, "aux") == {"ticks": 4}
    assert _slot(path)["bars"] == 8


# --- 存储对象 ----------------------------------------------------------------


class _MemoryStore:
    """自定义存储: 只要有 load() / save(data) 即可."""

    def __init__(self) -> None:
        self.data: Optional[Dict[str, Any]] = None
        self.saves = 0

    def load(self) -> Optional[Dict[str, Any]]:
        return self.data

    def save(self, data: Dict[str, Any]) -> None:
        self.data = json.loads(json.dumps(data))
        self.saves += 1


def test_custom_store_object_is_used_instead_of_a_file() -> None:
    """传入自定义存储对象: 保存与恢复都经它, 不落本地文件."""
    store = _MemoryStore()
    _run(_Counter(), state_store=store)
    assert store.data is not None
    assert store.data["slots"]["_default"]["variables"]["bars"] == 4
    # 一批成交之后一次, 会话结束一次
    assert store.saves == 2

    second = _run(_Counter(), state_store=store)
    assert second.seen[0] == (4, 1, "entered")


def test_store_save_failure_is_logged_and_does_not_stop_the_session(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """存储的 save() 抛错: 记 ERROR, 会话照常跑完."""

    class _Failing(_MemoryStore):
        def save(self, data: Dict[str, Any]) -> None:
            raise OSError("disk full")

    with caplog.at_level(logging.ERROR):
        strategy = _run(_Counter(), state_store=_Failing())
    assert strategy.bars == 4
    assert any("disk full" in r.getMessage() for r in caplog.records)


def test_json_file_store_round_trip_is_atomic_and_synced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """内置文件存储: 不存在时 load() 为 None; 写入经 fsync, 不留临时文件."""
    path = tmp_path / "nested" / "state.json"
    store = JsonFileStateStore(path)
    assert store.load() is None

    synced: List[int] = []
    real_fsync = os.fsync

    def recording_fsync(fd: int) -> None:
        synced.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", recording_fsync)
    store.save({"version": 1, "slots": {"a": {"variables": {"中文": [1, 2]}}}})

    assert synced, "写入后应 fsync"
    assert [p.name for p in path.parent.iterdir()] == ["state.json"]
    assert store.load() == {
        "version": 1,
        "slots": {"a": {"variables": {"中文": [1, 2]}}},
    }
    assert "中文" in path.read_text(encoding="utf-8")


def test_json_file_store_keeps_the_old_file_when_writing_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """写到一半失败: 原文件不变, 临时文件被清掉."""
    path = tmp_path / "state.json"
    store = JsonFileStateStore(path)
    store.save({"version": 1, "slots": {}})
    before = path.read_text(encoding="utf-8")

    def boom(fd: int) -> None:
        raise OSError("fsync failed")

    monkeypatch.setattr(os, "fsync", boom)
    with pytest.raises(OSError, match="fsync failed"):
        store.save({"version": 1, "slots": {"x": {}}})
    assert path.read_text(encoding="utf-8") == before
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]


# --- 柜台成交路径 -------------------------------------------------------------


class _Recorder:
    def __init__(self) -> None:
        self.calls: List[str] = []

    def on_trade(self, trade: Any) -> None:
        self.calls.append("on_trade")

    def on_order(self, order: Any) -> None:
        self.calls.append("on_order")

    def _process_order_groups(self, trade: Any) -> None:
        self.calls.append("groups")

    def _framework_save_state_after_trades(self, trade: Any = None) -> None:
        self.calls.append("save")


def _bridge(owner: str = "") -> BrokerEventBridge:
    def safe(strategy: object, name: str, payload: object) -> None:
        getattr(strategy, name)(payload)

    return BrokerEventBridge(
        event_lock=threading.Lock(),
        event_store=[],
        event_keys=set(),
        get_on_broker_event=lambda: None,
        make_event_key=lambda n, p: f"{n}:{id(p)}",
        update_broker_state=lambda n, p: None,
        resolve_owner_strategy_id=lambda p: owner,
        payload_to_dict=lambda p: {},
        safe_strategy_callback=safe,
        adapt_strategy_payload=lambda n, p: p,
        payload_field=payload_field,
    )


def test_broker_trade_saves_state_after_the_trade_callbacks() -> None:
    """柜台成交回报: on_trade 与委托组协调之后保存; 委托回报不触发保存."""
    strategy = _Recorder()
    bridge = _bridge()
    bridge.queue_event("order", {"broker_order_id": "B0"})
    bridge.queue_event("trade", {"broker_order_id": "B1"})
    bridge.drain_events(strategy)
    assert strategy.calls == ["on_order", "on_trade", "groups", "save"]


def test_broker_trade_without_the_hook_is_skipped() -> None:
    """没有保存钩子的策略替身(精简桩): 跳过, 不报错."""

    class _Bare:
        def __init__(self) -> None:
            self.trades = 0

        def on_trade(self, trade: Any) -> None:
            self.trades += 1

        def _process_order_groups(self, trade: Any) -> None:
            pass

    bare = _Bare()
    bridge = _bridge()
    bridge.queue_event("trade", {"broker_order_id": "B1"})
    bridge.drain_events(bare)
    assert bare.trades == 1


def test_fanout_routes_the_save_to_the_owning_slot() -> None:
    """多槽位: 成交后的保存交给成交所属的槽位触发."""
    main, aux = _Recorder(), _Recorder()

    def safe(strategy: Any, name: str, payload: Any) -> None:
        getattr(strategy, name)(payload)

    fanout = _StrategyCallbackFanout(
        {"_default": main, "aux": aux},  # type: ignore[dict-item]
        "_default",
        lambda payload: payload["owner"],
        safe,
    )
    fanout._framework_save_state_after_trades({"owner": "aux"})
    assert aux.calls == ["save"] and main.calls == []
