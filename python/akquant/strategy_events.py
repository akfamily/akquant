from typing import Any, Dict, Optional, Tuple

import numpy as np

from .akquant import Bar, StrategyContext, Tick
from .bar_batch import (
    collect_bar,
    dispatch_bar_slice_timer,
    flush_if_complete,
    mark_bar_ready,
    note_bar_symbol,
)
from .log import build_log_extra, get_logger
from .strategy_framework_hooks import (
    call_user_callback,
    dispatch_cross_section_timer,
    dispatch_lifecycle_timer,
    dispatch_portfolio_update,
    ensure_framework_state,
    is_lifecycle_payload,
    mark_portfolio_dirty,
    register_cross_section_timers,
    wants_bar_callback,
    wants_tick_callback,
)
from .strategy_ml import (
    activate_pending_model,
    begin_training_cycle,
    consume_training_trigger,
    finalize_training_cycle,
    should_trigger_training,
)
from .strategy_order_events import check_expiry_events
from .strategy_preload import check_preload_overlap
from .strategy_scheduler import (
    PERIODIC_TIMER_PREFIXES,
    flush_pending_schedules,
    live_now,
    next_occurrence,
)

logger = get_logger("strategy.events")


def _periodic_timer_kind(payload: str) -> str | None:
    """周期定时器 payload（``__daily__|``/``__weekly__|``/``__monthly__|``）的种类."""
    for kind, prefix in PERIODIC_TIMER_PREFIXES.items():
        if payload.startswith(prefix):
            return kind
    return None


def _is_before_active_start(strategy: Any, timestamp: int) -> bool:
    """Return whether the event timestamp is still in the preload-only window."""
    active_start_time = getattr(strategy, "_active_start_time_ns", None)
    return active_start_time is not None and timestamp < int(active_start_time)


def _flush_indicator_snapshots(strategy: Any) -> None:
    """Flush one callback cycle of pending indicator snapshot events."""
    recorder = getattr(strategy, "_indicator_recorder", None)
    if recorder is not None:
        recorder.flush_stream_snapshot()


def _has_forming_bar_callback(strategy: Any) -> bool:
    """类是否覆盖了 ``Strategy.on_forming_bar``（基础实现为空, 不派发）."""
    return bool(getattr(strategy, "_has_forming_callback", False))


def _close_forming_drawings(strategy: Any, symbol: Optional[str] = None) -> None:
    """收盘/收尾: 还原形成期的临时图形（没有画过图时是空操作）.

    ``symbol`` 限定只回滚该标的; 不传时回滚全部标的（会话结束/收尾）。
    """
    api = strategy.__dict__.get("_drawing_api")
    if api is not None:
        api.close_forming(symbol)


def _next_symbol_warmup_count(strategy: Any, symbol: str) -> int:
    """返回该 symbol 处理完当前 bar 后的 warmup 计数.

    正常路径就是"在上次计数基础上 +1"。

    热启动兼容: 若当前快照缺 ``_symbol_bar_counts`` 字段(早于 per-symbol
    warmup 计数落地的旧存档, 见 ``Strategy.__setstate__`` 里
    ``_symbol_bar_counts_needs_history_backfill`` 的置位逻辑), 该 symbol
    在本次会话第一次出现时(用 ``in`` 判断 ``symbol`` 是否已作为 key 出现在
    ``_symbol_bar_counts`` 里, 避免 defaultdict 的 ``__getitem__`` 副作用把
    它误判为"已出现过") 改为查询 Rust 历史缓冲区(checkpoint 的
    history_buffer_snapshot 已经把它完整恢复)里该 symbol **实际**有多少根
    bar, 而不是从 0 重新计数——否则会白白重放一遍其实已经攒够的 warmup。
    若该 symbol 在存档时历史本就不足 warmup_period 根(快照恰好存在预热期
    内), 这里查到的实际深度同样小于 warmup_period, 预热会正确地从此处
    继续、而不是直接放行。

    新快照(带 ``_symbol_bar_counts``)不受影响: 该 symbol 只要在存档前出现
    过, key 就已经存在, 不会走到这条回填分支。
    """
    if symbol not in strategy._symbol_bar_counts and getattr(
        strategy, "_symbol_bar_counts_needs_history_backfill", False
    ):
        warmup_period = int(getattr(strategy, "warmup_period", 0) or 0)
        if warmup_period > 0:
            try:
                history = strategy.get_history(
                    count=warmup_period, symbol=symbol, field="close", freq="bar"
                )
                return int(np.count_nonzero(~np.isnan(history)))
            except Exception as exc:
                logger.warning(
                    "热启动 warmup 回填失败(symbol=%s), 该标的将从 0 重新计数: %s",
                    symbol,
                    exc,
                )
    return int(strategy._symbol_bar_counts[symbol]) + 1


def _drive_local_stops(
    strategy: Any,
    symbol: str,
    last: float,
    high: float | None = None,
    low: float | None = None,
) -> None:
    """broker_live: 每 bar/tick 盯价触发本地止损(回测无该方法则跳过)."""
    execution = getattr(strategy, "execution", None)
    check = getattr(execution, "check_stop_triggers", None)
    if callable(check):
        check(symbol, last, high=high, low=low)


def _feed_broker_stats_equity(strategy: Any, timestamp: int) -> None:
    """broker_live: 每根 bar 用柜台权益给会话级统计器记一个权益点(spec 5.5 第 4 条).

    与回测"每 bar 一个权益点"同口径, 在用户 on_bar 之前执行。**只读已缓存的
    账户快照, 从不查柜台**(``BrokerStateCache.account_if_loaded``): 每次成交/委托
    回报都会让缓存过期, 若在这里重查, 每个 slot 每根 bar 都可能多一次柜台查询,
    柜台断线时还会每 bar 重查并打异常日志。没有缓存值时跳过本 bar 的权益点。
    回测执行后端没有 ``trade_stats``, 直接跳过。
    """
    execution = getattr(strategy, "execution", None)
    stats = getattr(execution, "trade_stats", None)
    if execution is None or stats is None or not getattr(stats, "initialized", False):
        return
    peek = getattr(getattr(execution, "state_cache", None), "account_if_loaded", None)
    if not callable(peek):
        return
    try:
        account = peek()
        equity = getattr(account, "equity", None) if account is not None else None
        if equity is None:
            return
        stats.on_equity(int(timestamp), float(equity))
    except Exception:  # noqa: BLE001 统计出错不能打断 bar 派发
        logger.warning("broker_live 统计权益采样失败", exc_info=True)


def _position_for_holding_bars(
    strategy: Any, ctx: StrategyContext, symbol: str
) -> float:
    """持有 bar 数按哪份持仓计: 回测读引擎上下文, 经柜台交易时读柜台持仓.

    经柜台交易时引擎不记成交, 上下文里的持仓恒为 0; 按它计的话持有 bar 数永远是 0,
    按持仓时长离场的逻辑在实盘不会触发。回测直接读上下文, 不多绕一层(每根 bar 都走)。
    """
    execution = getattr(strategy, "execution", None)
    if execution is not None and getattr(execution, "tracks_broker_positions", False):
        return float(execution.get_position(symbol))
    return float(ctx.get_position(symbol))


#: 本组模拟 tick 写之前的(各标的最新价, 组合快照去重状态, 组合脏标记,
#: current_bar, current_tick), 见 on_tick_event
_SimTickSaved = Tuple[Dict[str, Optional[float]], Any, Any, Any, Any]


def _restore_before_simulated_ticks(strategy: Any, saved: _SimTickSaved) -> None:
    """把模拟 tick 改写过的状态还原成本组 tick 之前的值.

    含最新价、组合快照去重状态与 current_bar / current_tick: K 线步在本根
    行情写入之前派发订单回调, 关闭开关时回调里看到的是上一根 K 线。
    """
    saved_prices, portfolio_state, portfolio_dirty, current_bar, current_tick = saved
    prices = strategy._last_prices
    for symbol, price in saved_prices.items():
        if price is None:
            prices.pop(symbol, None)
        else:
            prices[symbol] = price
    strategy._framework_last_portfolio_state = portfolio_state
    strategy._framework_portfolio_dirty = portfolio_dirty
    strategy.current_bar = current_bar
    strategy.current_tick = current_tick
    # 基础周期 intrabar 指标在模拟 tick 上写的临时值: 要到本标的的 K 线推进指标时才
    # 清, 而订单回调在那之前派发。这类指标的临时值只可能来自本组模拟 tick, 清掉即
    # 还原(窗口周期指标的临时值由基础 K 线闭合写入, 关闭开关时同样存在, 不动)。
    indicators = strategy._incremental_indicators
    if indicators:
        for name in indicators:
            item = strategy._get_incremental_registration(name)
            if item.intrabar and item.freq is None and not item.precomputed:
                for symbol in list(item.provisional):
                    item.clear_provisional(symbol)


def on_bar_event(strategy: Any, bar: Bar, ctx: StrategyContext) -> None:
    """引擎调用的 Bar 回调 (Internal)."""
    ensure_framework_state(strategy)
    _close_forming_drawings(strategy, getattr(bar, "symbol", None))
    strategy.ctx = ctx
    # simulate_ticks: 本组第一根 K 线到来时还原模拟 tick 写过的最新价、组合快照去重
    # 状态与 current_bar / current_tick(见 on_tick_event): 订单回调里看到的行情、
    # on_bar 里按最新价定量与 K 线步的 on_portfolio_update 都与关闭开关时相同。
    if strategy._framework_simulated_ticks:
        saved = strategy.__dict__.pop("_sim_tick_saved_state", None)
        if saved is not None:
            _restore_before_simulated_ticks(strategy, saved)
    flush_pending_schedules(strategy)
    register_cross_section_timers(strategy)
    strategy._last_event_type = "bar"

    strategy._check_order_events()
    check_expiry_events(strategy)

    symbol = bar.symbol
    current_pos = _position_for_holding_bars(strategy, ctx, symbol)

    if current_pos == 0:
        strategy._hold_bars[symbol] = 0
        strategy._last_position_signs[symbol] = 0.0
    else:
        current_sign = np.sign(current_pos)
        prev_sign = strategy._last_position_signs[symbol]

        if current_sign != prev_sign:
            strategy._hold_bars[symbol] = 1
        else:
            strategy._hold_bars[symbol] += 1

        strategy._last_position_signs[symbol] = current_sign

    if not strategy._model_configured:
        strategy._auto_configure_model()

    previous_price = strategy._last_prices.get(bar.symbol)
    strategy.current_bar = None
    strategy.current_tick = None

    check_preload_overlap(strategy, str(symbol), int(bar.timestamp))
    if _is_before_active_start(strategy, int(bar.timestamp)):
        note_bar_symbol(strategy, str(symbol))
        return

    # on_bars: 收进当前时间片(实盘先见到更晚的时间片时, 上一片在此先行派发,
    # 须在本 bar 推进指标之前)。
    in_batch = collect_bar(strategy, bar)

    if current_pos != 0 and previous_price is not None and previous_price != bar.close:
        mark_portfolio_dirty(strategy)
    strategy.current_bar = bar
    _drive_local_stops(strategy, bar.symbol, bar.close, high=bar.high, low=bar.low)
    _feed_broker_stats_equity(strategy, bar.timestamp)
    # replace_history 时已入账的 bar(见 Strategy._update_incremental_indicators):
    # 不再计入 warmup; 只有用过 replace_history 的会话里这张表才非空。该标的出现
    # 更晚的 bar 后记录清除(与引擎侧一致: 此后迟到的旧 bar 照常入账)。
    replaced_tails = strategy.__dict__.get("_replaced_history_tails")
    already_counted = False
    if replaced_tails:
        replaced_tail = replaced_tails.get((symbol, None))
        already_counted = replaced_tail is not None and (
            int(bar.timestamp) <= replaced_tail
        )
    if hasattr(strategy, "_update_incremental_indicators"):
        strategy._update_incremental_indicators(bar)
    strategy._last_prices[bar.symbol] = bar.close
    strategy._bar_count += 1
    if not already_counted:
        if replaced_tails:
            # 窗口序列的记录一并清掉: 它只为挡住"替换时已闭合、尚未派发"的旧窗口
            # bar, 那些在替换所在的时间步里就派发完了; 留着会把新数据聚出的、
            # 标签不晚于旧末尾的窗口 bar 也挡在指标之外。
            for key in [key for key in replaced_tails if key[0] == symbol]:
                del replaced_tails[key]
        strategy._symbol_bar_counts[symbol] = _next_symbol_warmup_count(
            strategy, symbol
        )
    dispatch_portfolio_update(strategy)

    if strategy._symbol_bar_counts[symbol] < strategy.warmup_period:
        return

    activate_pending_model(strategy)
    should_train = should_trigger_training(strategy)

    if in_batch:
        mark_bar_ready(strategy, bar)
    if wants_bar_callback(strategy):
        call_user_callback(strategy, "on_bar", bar, payload=bar)
    if in_batch:
        flush_if_complete(strategy)
    if should_train:
        consume_training_trigger(strategy)
        training_cycle = begin_training_cycle(strategy)
        try:
            call_user_callback(strategy, "on_train_signal", strategy, payload=strategy)
        finally:
            finalize_training_cycle(strategy, training_cycle)
    analyzer_manager = getattr(strategy, "_analyzer_manager", None)
    if analyzer_manager is not None:
        analyzer_manager.on_bar(
            {
                "strategy": strategy,
                "bar": bar,
                "engine": getattr(strategy, "_engine", None),
                "ctx": ctx,
                "owner_strategy_id": str(
                    getattr(ctx, "strategy_id", None)
                    or getattr(strategy, "_owner_strategy_id", "_default")
                ),
            }
        )
    _flush_indicator_snapshots(strategy)


def on_tick_event(strategy: Any, tick: Tick, ctx: StrategyContext) -> None:
    """引擎调用的 Tick 回调 (Internal)."""
    ensure_framework_state(strategy)
    strategy.ctx = ctx
    simulated = strategy._framework_simulated_ticks
    if not simulated:
        # 模拟 tick 上不刷: on_start 里登记的定时任务按首根 K 线跳过已过的时点,
        # 与关闭开关时相同(模拟 tick 早于它所属的 K 线)。
        flush_pending_schedules(strategy)
    register_cross_section_timers(strategy)
    strategy._last_event_type = "tick"
    # 收到过 tick(真实与模拟都算), 供回测结束时判断 on_tick 是否从未触发; 只写一次。
    if not strategy._framework_tick_seen:
        strategy._framework_tick_seen = True
    strategy._check_order_events()
    check_expiry_events(strategy)
    previous_price = strategy._last_prices.get(tick.symbol)
    if simulated:
        # 记下本组模拟 tick 改写之前的最新价、组合快照去重状态与 current_bar /
        # current_tick(后三者每组只记第一个 tick 之前的), 本组第一根 K 线到来时
        # 还原(on_bar_event)。
        saved = strategy.__dict__.get("_sim_tick_saved_state")
        if saved is None:
            saved = (
                {},
                getattr(strategy, "_framework_last_portfolio_state", None),
                getattr(strategy, "_framework_portfolio_dirty", True),
                strategy.current_bar,
                strategy.current_tick,
            )
            strategy.__dict__["_sim_tick_saved_state"] = saved
        saved[0].setdefault(tick.symbol, previous_price)
    strategy.current_bar = None
    strategy.current_tick = None

    if _is_before_active_start(strategy, int(tick.timestamp)):
        return

    current_pos = ctx.get_position(tick.symbol)
    if current_pos != 0 and previous_price is not None and previous_price != tick.price:
        mark_portfolio_dirty(strategy)
    strategy.current_tick = tick
    _drive_local_stops(strategy, tick.symbol, tick.price)
    if hasattr(strategy, "_update_incremental_indicators"):
        strategy._update_incremental_indicators(tick)
    strategy._last_prices[tick.symbol] = tick.price
    if not simulated:
        # 盘口缓存惰性维护: 只有用过期权入口(或直接读过 _last_quotes)的策略才有
        # 存储, 其余策略每笔 tick 只多一次字典查找。模拟 tick 不含盘口, 不写。
        quotes = strategy.__dict__.get("_last_quotes_store")
        if quotes is not None:
            quotes[tick.symbol] = (tick.bid_price, tick.ask_price)
    dispatch_portfolio_update(strategy)
    if wants_tick_callback(strategy):
        call_user_callback(strategy, "on_tick", tick, payload=tick)
    _flush_indicator_snapshots(strategy)


def on_forming_bar_event(strategy: Any, bar: Bar) -> None:
    """引擎调用的未收盘 K 线入口 (Internal).

    先给 ``intrabar=True`` 的基础周期指标试算临时值, 再调用用户回调
    ``on_forming_bar``（只画图, 不能下单）。不是行情: 不设 ``current_bar``、
    不更新最新价、不撮合。
    """
    ensure_framework_state(strategy)
    if _is_before_active_start(strategy, int(bar.timestamp)):
        return
    has_callback = _has_forming_bar_callback(strategy)
    if not has_callback and not getattr(strategy, "_incremental_indicators", None):
        return
    if not strategy._peek_forming_bar(bar):
        return
    if has_callback:
        api = strategy.draw
        strategy._forming_bar_active = True
        api.begin_forming(getattr(bar, "symbol", None))
        try:
            call_user_callback(
                strategy, "on_forming_bar", bar, payload=bar, dedupe_errors=True
            )
        except Exception:
            # on_error 已转发第一次; 纯显示回调出错不中断实盘会话
            pass
        finally:
            api.end_forming()
            strategy._forming_bar_active = False
    _flush_indicator_snapshots(strategy)


def _flushes_schedules_on_timer(strategy: Any, payload: str) -> bool:
    """定时器事件上是否刷出 on_start 里登记的定时任务.

    回测(有 ``_trading_days``)的生命周期事件(盘前/开始交易/收盘后)不刷: 首次登记
    仍在首个行情或用户定时器事件上进行, "跳过早于当前时刻的时点"以它为准(只有
    日期的日线改写到 15:00 后, 首日 09:35 等定时器不补登记)。实盘按墙钟登记下一次,
    没有首日规则的顾虑, 生命周期事件上也刷——否则开盘前没有行情时, on_start 里
    登记的任务要等首个行情才生效。
    """
    return not is_lifecycle_payload(payload) or not strategy._trading_days


def on_foreign_timer_event(strategy: Any, payload: str, ctx: StrategyContext) -> None:
    """别的槽位所属的定时器事件 (Internal).

    与 :func:`on_timer_event` 的前半段相同(刷出延后登记的定时任务、刷订单与到期
    回调、组合更新), 但不派发 on_timer / 截面 / 生命周期回调。
    """
    ensure_framework_state(strategy)
    strategy.ctx = ctx
    if _flushes_schedules_on_timer(strategy, payload):
        flush_pending_schedules(strategy)
    register_cross_section_timers(strategy)
    strategy._check_order_events()
    check_expiry_events(strategy)

    current_time = int(getattr(ctx, "current_time", 0))
    if _is_before_active_start(strategy, current_time):
        return

    dispatch_portfolio_update(strategy)
    _flush_indicator_snapshots(strategy)


def on_timer_event(strategy: Any, payload: str, ctx: StrategyContext) -> None:
    """引擎调用的 Timer 回调 (Internal)."""
    ensure_framework_state(strategy)
    strategy.ctx = ctx
    if _flushes_schedules_on_timer(strategy, payload):
        flush_pending_schedules(strategy)
    register_cross_section_timers(strategy)
    strategy._check_order_events()
    # 到期事件也在定时器上送达（按 key 去重）：日终结算后的 on_after_trading
    # 应已看到当日的到期结果，不必等下一交易日首根 bar。
    check_expiry_events(strategy)

    current_time = int(getattr(ctx, "current_time", 0))
    if _is_before_active_start(strategy, current_time):
        return

    dispatch_portfolio_update(strategy)

    if dispatch_lifecycle_timer(strategy, payload):
        _flush_indicator_snapshots(strategy)
        return

    # 批次定时器与截面定时器同前缀, 须先判
    if dispatch_bar_slice_timer(strategy, payload):
        _flush_indicator_snapshots(strategy)
        return

    if dispatch_cross_section_timer(strategy, payload):
        _flush_indicator_snapshots(strategy)
        return

    periodic_kind = _periodic_timer_kind(payload)
    if periodic_kind is not None:
        parts = payload.split("|", 2)
        if len(parts) == 3:
            _, time_str, user_payload = parts

            call_user_callback(strategy, "on_timer", user_payload, payload=user_payload)

            # 回测已按交易日逐日预登记; 实盘(无 _trading_days)按交易日历重排下一次
            if not strategy._trading_days:
                try:
                    target = next_occurrence(
                        periodic_kind,
                        time_str,
                        live_now(strategy),
                        ctx.is_trading_day,
                        ctx.next_trading_day,
                        strategy.timezone,
                    )
                    if target is None:
                        logger.warning(
                            "定时任务 %r（%s %s）在交易日历中找不到下一次触发日，"
                            "已停止重排；请在 trading_calendar 中补充后续交易日",
                            user_payload,
                            periodic_kind,
                            time_str,
                        )
                    else:
                        strategy.schedule(target, payload)
                except Exception as exc:
                    owner_strategy_id = (
                        str(getattr(strategy, "_owner_strategy_id", "_default")).strip()
                        or "_default"
                    )
                    logger.warning(
                        "Failed to reschedule live daily timer",
                        exc_info=exc,
                        extra=build_log_extra(
                            phase="strategy",
                            strategy_id=owner_strategy_id,
                            slot=(
                                owner_strategy_id
                                if owner_strategy_id != "_default"
                                else None
                            ),
                        ),
                    )
            _flush_indicator_snapshots(strategy)
            return

    call_user_callback(strategy, "on_timer", payload, payload=payload)
    _flush_indicator_snapshots(strategy)


def flush_pending_order_events(strategy: Any, ctx: StrategyContext) -> None:
    """Flush pending order/trade callbacks without invoking a user market callback."""
    ensure_framework_state(strategy)
    strategy.ctx = ctx
    strategy._check_order_events()
