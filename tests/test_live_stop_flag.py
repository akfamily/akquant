"""``StopFlag``：从任意线程温和结束实盘会话.

实盘会话此前的停止手段只有两个：进程信号（SIGTERM / SIGBREAK 转成
``KeyboardInterrupt``）与 ``duration`` 的墙钟兜底。两者都无法表达"现在就停"：
前者依赖进程级信号，Shell 与嵌入方（如 live_server 的会话子进程）没法在
同一进程里安全地按会话触发；后者只能给定未来时刻。进程内嵌会话需要的是
可编程、可跨线程置位的停止入口。

因此引擎新增 ``StopFlag``：任意线程 ``set()``，``DataProcessor`` 在行情
等待前检查，命中后按 ``duration`` 相同的收尾路径（``finalize_current_timestamp``
→ ``Break`` → ``run()`` 正常返回并 flush 尾部窗口），不再依赖下一个行情事件。

**本测试必须自带超时**：若停止入口失效，会话会阻塞在 ``wait_peek`` 上永不
返回；用子线程 + ``Event.wait(timeout)`` 把它变成断言失败而非测试套件卡死。
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, List, Sequence

import pandas as pd
from akquant import AssetType, Instrument, StopFlag, Strategy, run_live
from akquant.akquant import Bar
from akquant.gateway import register_broker, unregister_broker
from akquant.gateway.protocols import GatewayBundle

SYMBOL = "STOPTEST"
BROKER = "stop-flag-quiet"


def _instrument() -> Instrument:
    """构造股票标的."""
    return Instrument(
        symbol=SYMBOL,
        asset_type=AssetType.Stock,
        multiplier=1.0,
        margin_ratio=1.0,
        tick_size=0.01,
        lot_size=1,
        option_type=None,
        strike_price=None,
        expiry_date=None,
    )


def _one_bar() -> Bar:
    """构造一根可推入 feed 的日线 bar."""
    now = pd.Timestamp.now(tz="Asia/Shanghai")
    return Bar(
        timestamp=int(now.value),
        open=10.0,
        high=10.5,
        low=9.5,
        close=10.0,
        volume=100_000.0,
        symbol=SYMBOL,
    )


class _QuietAfterFirstGateway:
    """推一根 bar 就退出的行情网关 —— 之后行情彻底停摆.

    刻意**不**声明 ``bounded_event_total``：有界会话会在事件放完后自行结束，
    掩盖"停止入口在等待中生效"这个要验证的行为。行情停摆后引擎会无限
    阻塞在 ``wait_peek`` 上，正是 ``StopFlag`` 要覆盖的场景。
    """

    def __init__(self, feed: Any, symbols: Sequence[str], bar: Bar) -> None:
        """记录 feed 与待推的唯一一根 bar."""
        self._feed = feed
        self._symbols = [str(s) for s in symbols]
        self._bar = bar

    def connect(self) -> None:
        """no-op."""

    def disconnect(self) -> None:
        """no-op."""

    def subscribe(self, symbols: Sequence[str]) -> None:
        """替换订阅集."""
        self._symbols = [str(s) for s in symbols]

    def unsubscribe(self, symbols: Sequence[str]) -> None:
        """移除订阅."""

    def on_tick(self, callback: Callable[[dict], None]) -> None:
        """仅存引用."""

    def on_bar(self, callback: Callable[[dict], None]) -> None:
        """仅存引用."""

    def start(self) -> None:
        """推一根就返回, 线程随即结束."""
        if str(self._bar.symbol) in set(self._symbols):
            self._feed.add_bar(self._bar)


class _CountingStrategy(Strategy):
    """只计数, 不下单."""

    def __init__(self) -> None:
        """初始化计数器与首根 bar 事件."""
        self.bars_seen = 0
        self.first_bar = threading.Event()

    def on_bar(self, bar: Bar) -> None:
        """计数并唤醒测试线程."""
        self.bars_seen += 1
        self.first_bar.set()


def _register_quiet_broker() -> None:
    """注册只推一根 bar 的行情网关."""
    bar = _one_bar()
    register_broker(
        BROKER,
        lambda **kw: GatewayBundle(
            market_gateway=_QuietAfterFirstGateway(kw["feed"], kw["symbols"], bar),
            trader_gateway=None,
            trader_capabilities=None,
            metadata={"broker": BROKER},
        ),
    )


def _run_in_thread(
    strategy: Strategy,
    *,
    stop_flag: StopFlag,
    finished: threading.Event,
    errors: List[BaseException],
) -> threading.Thread:
    """在子线程里跑会话; 结束(无论正常与否)置位 ``finished``."""

    def session() -> None:
        try:
            run_live(
                strategy_cls=strategy,
                instruments=[_instrument()],
                broker=BROKER,
                trading_mode="paper",
                cash=1_000_000.0,
                show_progress=False,
                stop_flag=stop_flag,
            )
        except BaseException as exc:  # noqa: BLE001 — 带回主线程断言
            errors.append(exc)
        finally:
            finished.set()

    thread = threading.Thread(target=session, daemon=True)
    thread.start()
    return thread


def test_stop_flag_ends_session_while_waiting_for_market_data() -> None:
    """行情停摆时, 另一线程 set() 应让会话在等待中结束(而非挂死)."""
    strategy = _CountingStrategy()
    _register_quiet_broker()
    flag = StopFlag()
    finished = threading.Event()
    errors: List[BaseException] = []
    elapsed_after_set: List[float] = []
    try:
        _run_in_thread(strategy, stop_flag=flag, finished=finished, errors=errors)
        assert strategy.first_bar.wait(timeout=15.0), "会话未在 15 秒内收到首根 bar"
        set_at = time.monotonic()
        flag.set()
        assert finished.wait(timeout=10.0), "set() 后会话未在 10 秒内结束"
        elapsed_after_set.append(time.monotonic() - set_at)
    finally:
        unregister_broker(BROKER)

    assert not errors, f"会话异常退出: {errors}"
    assert strategy.bars_seen == 1, f"应只收到 1 根 bar, 实际 {strategy.bars_seen}"
    # 等待循环的超时上限是 1 秒, 停止延迟应远小于这个宽松上限。
    assert elapsed_after_set[0] <= 5.0, f"停止延迟过长: {elapsed_after_set[0]:.2f}s"


def test_stop_flag_set_before_start_ends_without_consuming_events() -> None:
    """开跑前已置位的标志应让会话在首个管线步就结束, 不消费行情."""
    strategy = _CountingStrategy()
    _register_quiet_broker()
    flag = StopFlag()
    flag.set()
    finished = threading.Event()
    errors: List[BaseException] = []
    try:
        _run_in_thread(strategy, stop_flag=flag, finished=finished, errors=errors)
        assert finished.wait(timeout=10.0), "预置停止标志后会话未在 10 秒内结束"
    finally:
        unregister_broker(BROKER)

    assert not errors, f"会话异常退出: {errors}"
    assert strategy.bars_seen == 0, f"停止后仍消费了 {strategy.bars_seen} 根 bar"


def test_stop_flag_exposes_set_and_is_set() -> None:
    """标志初始为未置位; set() 之后 is_set() 为真."""
    flag = StopFlag()
    assert not flag.is_set()
    flag.set()
    assert flag.is_set()
    # 重复 set() 幂等
    flag.set()
    assert flag.is_set()


def test_engine_set_stop_flag_accepts_none() -> None:
    """引擎暴露 set_stop_flag, 传入 None 表示不启用停止标志."""
    from akquant import Engine

    engine = Engine()
    assert hasattr(engine, "set_stop_flag")
    engine.set_stop_flag(None)
