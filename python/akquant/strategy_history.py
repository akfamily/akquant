from typing import Any, Optional, cast

import numpy as np
import pandas as pd

from .log import build_log_extra, get_logger
from .strategy_time import to_local_index

logger = get_logger("strategy")

#: 自动加长的保底上限(0.3.82 的默认容量)。实际上限取它与策略显式声明的
#: ``history_depth`` / ``warmup_period`` 中的最大值; 超过上限不再加长, 防止
#: ``get_history(self.bars_held)`` 这类随时间增长的 count 让缓冲区在实盘里无界增长
#: (加长是对全部标的、bar / tick / 窗口序列一起加长)。
AUTO_GROW_LIMIT = 10000

#: tick 序列可用的字段。tick 没有 open/high/low, 请求它们会静默返回退化 OHLC
#: (price 冒充 high), 故显式拒绝。
_TICK_ALLOWED_FIELDS = frozenset({"price", "close", "volume"})


def _validate_field_for_freq(field: str, freq: Optional[str]) -> None:
    """Tick 粒度下拒绝 bar 专有字段.

    :param field: 字段名(已小写)
    :param freq: 粒度, 'tick' / 'bar' / None
    :raises ValueError: tick 粒度下请求了 open/high/low
    """
    if freq == "tick" and field not in _TICK_ALLOWED_FIELDS:
        raise ValueError(
            f"freq='tick' 时不支持 field={field!r}: tick 没有 open/high/low, "
            f"可用字段为 {sorted(_TICK_ALLOWED_FIELDS)}; "
            "如需成交价序列请改用 get_history(freq='tick', field='price') 或 "
            "field='close'"
        )


#: 从当前回调名推断历史粒度。只有 on_bar / on_tick 这两个行情回调能确定意图:
#: 在 on_bar 里取历史显然是要 bar, 在 on_tick 里显然是要 tick。
_CALLBACK_FREQ = {"on_bar": "bar", "on_tick": "tick"}


def _infer_freq(strategy: Any, freq: Optional[str]) -> Optional[str]:
    """`freq` 省略时按当前所处的回调推断粒度.

    双流(同一 symbol 同时存在 bar 与 tick 两条历史序列)下省略 ``freq`` 会让
    Rust 侧 ``resolve_history_source`` 抛歧义错误, 要求显式指定。该规则对
    「策略同时挂 on_bar 与 on_tick」是必要的, 但**对只挂 on_bar 的策略是误伤**:
    tick 序列由 ``HistoryBuffer::update_tick`` **无条件**写入(与策略是否覆写
    ``on_tick`` 无关, 见 src/pipeline/stages/data.rs), 于是用户只要订阅了 tick
    流(实盘 ``emit_ticks=True``, 回测 ``run_backtest(data=[Tick,...], freq=...)``)
    就会中招 —— 他从不读 tick, 却被要求在一个"他不知道存在"的维度上做选择,
    且报错直接中止会话。

    在 ``on_bar`` / ``on_tick`` 回调内, 调用点的意图毫无歧义, 故这里按当前回调
    定档。**回调之外(on_timer / on_before_trading / 用户自建线程等)仍返回原值**,
    让既有的歧义报错生效 —— 那些位置确实推断不出该取哪条。

    与 ``freq`` 已显式传入时不做任何干预(显式优先), 单流场景也完全不受影响
    (单流下 ``freq=None`` 本就直接命中唯一存在的那条序列, 推断出的值与它一致)。

    ``simulate_ticks`` 打开时 ``on_tick`` 里不按回调定档为 tick 序列, 因为模拟 tick
    不写历史。

    窗口回调(``on_window_bar`` 或 ``subscribe_bars(callback=)``)内省略 ``freq``
    时取该窗口的周期(``_framework_current_callback`` 形如 ``"window:5min"``)。

    显式或推断出的窗口周期必须已 ``subscribe_bars``, 否则报 ``ValueError`` 并指向
    ``subscribe_bars`` —— 否则 Rust 侧只会返回空序列, 用户看到一列 NaN 却不知为何。

    :param strategy: 策略实例
    :param freq: 用户传入的粒度, ``None`` 表示未指定
    :return: 推断后的粒度; 无法推断时原样返回 ``freq``
    """
    resolved = freq
    if resolved is None:
        callback = getattr(strategy, "_framework_current_callback", None)
        if isinstance(callback, str):
            if callback.startswith("window:"):
                resolved = callback[len("window:") :]
            else:
                resolved = _CALLBACK_FREQ.get(callback, None)
            # 模拟 tick(run_backtest(simulate_ticks=True))不写历史: on_tick 里不按
            # 回调定档为 tick, 交给引擎取唯一存在的 K 线序列。
            if resolved == "tick" and getattr(
                strategy, "_framework_simulated_ticks", False
            ):
                resolved = None
    if resolved is not None and resolved not in ("bar", "tick"):
        from .strategy_window import window_freqs

        label = str(resolved).strip().lower()
        if label not in window_freqs(strategy):
            raise ValueError(
                f"get_history(freq={resolved!r}) 未订阅该周期, 请先在策略 __init__ 里 "
                f"subscribe_bars({label!r})"
            )
        return label
    return resolved


def _resolve_history_cutoff(strategy: Any) -> Optional[int]:
    """Return a history cutoff for day-boundary phases."""
    phase = getattr(strategy, "_framework_phase", None)
    if phase not in {"pre_open", "before_trading"}:
        return None
    cutoff = getattr(strategy, "_framework_history_cutoff_ns", None)
    if cutoff is None:
        return None
    return int(cutoff)


def _ensured_history_capacity(strategy: Any, ctx: Any) -> int:
    """在 ``ctx`` 上已确保过的历史容量; 换了上下文(新一次运行)时为 0."""
    ensured = strategy.__dict__.get("_history_capacity_ensured")
    if ensured is None or ensured[0] is not ctx:
        return 0
    return int(ensured[1])


def _note_history_capacity(strategy: Any, ctx: Any, capacity: int) -> None:
    """记下在 ``ctx`` 上已确保过的历史容量(只增不减, 与缓冲区一致)."""
    capacity = max(int(capacity), _ensured_history_capacity(strategy, ctx))
    strategy._history_capacity_ensured = (ctx, capacity)


def _ensure_history_depth(strategy: Any, count: int) -> None:
    """取的历史比缓冲区保留的多时自动加长.

    门槛是"在当前上下文上已确保过的容量", 不是 ``_history_depth``: 声明的深度
    不一定已落到缓冲区, 而确保过的不再碰缓冲区, 免得每次取历史都拿写锁。

    - 声明够(``count <= history_depth``)而容量没跟上: 静默补齐;
    - 声明不够: 把保留长度加到 ``count`` 并告警一次(加长之前的数据补不回来,
      此后满 ``count`` 根的 bar 起拿到完整数据)。多个策略共用一份缓冲区,
      别的策略已加长过时不告警;
    - 超过自动加长上限 ``max(AUTO_GROW_LIMIT, history_depth, warmup_period)``:
      不加长, 单独告警一次, 照旧前面补 NaN/NaT。
    """
    needed = int(count)
    ctx = strategy.ctx
    if needed <= _ensured_history_capacity(strategy, ctx):
        return
    ensure = getattr(ctx, "ensure_history_capacity", None)
    if ensure is None:
        return
    declared = int(strategy._history_depth)
    limit = max(
        AUTO_GROW_LIMIT, declared, int(getattr(strategy, "warmup_period", 0) or 0)
    )
    if needed > limit:
        _warn_history_grow_limit(strategy, needed, limit)
        return
    grew = bool(ensure(needed))
    _note_history_capacity(strategy, ctx, needed)
    if needed <= declared:
        return
    strategy._history_depth = needed
    if not grew or getattr(strategy, "_warned_history_depth_grown", False):
        return
    strategy._warned_history_depth_grown = True
    logger.warning(
        "取历史 count=%d 超过保留长度 %d: 已自动加长到 %d。加长之前的数据补不回来, "
        "此后满 %d 根 bar 起才是完整数据; 请在 on_start 里调用 "
        "self.set_history_depth(%d)(或回测传 history_depth=%d)提前设置",
        needed,
        declared,
        needed,
        needed,
        needed,
        needed,
        extra=build_log_extra(phase="strategy"),
    )


def _warn_history_grow_limit(strategy: Any, needed: int, limit: int) -> None:
    """要的历史超过自动加长上限: 只告警一次."""
    if getattr(strategy, "_warned_history_grow_limit", False):
        return
    strategy._warned_history_grow_limit = True
    logger.warning(
        "取历史 count=%d 超过自动加长上限 %d: 不再自动加长, 超出保留长度的部分"
        "补 NaN/NaT。确实需要这么长的历史, 请在 on_start 里调用 "
        "self.set_history_depth(%d)(或回测传 history_depth=%d)显式设置",
        needed,
        limit,
        needed,
        needed,
        extra=build_log_extra(phase="strategy"),
    )


def _log_missing_history_symbol(
    strategy: Any, symbol: str, field: str, *, missing_value: str = "全 NaN"
) -> None:
    """未登记 symbol 的空历史留痕: 首次 WARNING 点名, 之后同 key 降 DEBUG.

    只应在 ``arr is None``(Rust 侧 history 缓冲对该 symbol 完全没有记录)时调用
    —— 这通常是配置错误(标的没进 ``instruments_config``/``symbols``, 或代码写
    错了标的), 值得告警并点名。**绝不能**用在"有数据但不够长"(预热不足)的
    分支: 那是每根 bar 都会触发的正常语义, 告警会刷屏。

    去重集合挂在 strategy 实例上惰性建, 与 ``gateway/broker_event_bridge.py``
    的 ``_log_foreign_symbol`` 同一套防刷屏模式。

    :param strategy: 策略实例, 用于挂载去重集合
    :param symbol: 未登记的标的代码
    :param field: 请求的字段名(已小写)
    :param missing_value: 返回空值的描述, 数值列用「全 NaN」, 时间戳用「全 NaT」
    """
    warned = getattr(strategy, "_warned_missing_history_symbols", None)
    if warned is None:
        warned = set()
        strategy._warned_missing_history_symbols = warned
    key = (symbol, field)
    first_time = key not in warned
    warned.add(key)
    log = logger.warning if first_time else logger.debug
    log(
        # 文案刻意不写具体函数名: 本函数同时服务 get_history 与 get_history_fields,
        # 写死其中一个会让另一路的用户按错误的调用点去排查。
        "历史查询(symbol=%s, field=%s) 无记录, 返回%s: 该 symbol 在历史缓冲中"
        "无任何记录, 通常意味着它没有被登记/订阅(检查 instruments_config/"
        "symbols 配置或标的代码是否写错), 而不是数据源当天没数据",
        symbol,
        field,
        missing_value,
        extra=build_log_extra(phase="strategy", symbol=symbol),
    )


def set_history_depth(strategy: Any, depth: int) -> None:
    """设置历史数据回溯长度.

    运行中(已有上下文的回调里)调用时立即把共享历史缓冲区加到 ``depth``
    (只增不减)。开跑前与 ``on_start`` 里设的深度由引擎在全部 ``on_start``
    之后统一补齐, 那时策略还没有上下文。
    """
    strategy._history_depth = depth
    ctx = getattr(strategy, "ctx", None)
    ensure = getattr(ctx, "ensure_history_capacity", None)
    if ensure is None or int(depth) <= 0:
        return
    ensure(int(depth))
    _note_history_capacity(strategy, ctx, int(depth))


def set_rolling_window(strategy: Any, train_window: int, step: int) -> None:
    """设置滚动训练窗口参数."""
    strategy._rolling_train_window = train_window
    strategy._rolling_step = step
    if strategy._history_depth < train_window:
        strategy._history_depth = train_window


def get_history(
    strategy: Any,
    count: int,
    symbol: Optional[str] = None,
    field: str = "close",
    freq: Optional[str] = None,
) -> np.ndarray:
    """获取历史数据 (类似 Zipline data.history).

    :param freq: 粒度, ``'tick'`` / ``'bar'`` / ``None``。``None`` 时若该 symbol
        同时存在两条序列会报错, 要求显式指定(不静默选一条)。
    """
    if strategy._history_depth == 0:
        raise RuntimeError(
            "History tracking is not enabled. Call set_history_depth() first."
        )

    if strategy.ctx is None:
        raise RuntimeError("Context not ready")

    symbol = strategy._resolve_symbol(symbol)
    normalized_field = field.lower()
    # 字段校验用**用户显式传入的** freq, 不用推断值: 推断只为在双流下选对容器,
    # 不应改变字段合法性。纯 tick 单流下 `get_history(field='open')` 一直是
    # "静默返回退化 OHLC", 若这里拿推断出的 'tick' 去校验, 那些既有调用会突然
    # 开始报错(该退化行为的取舍见 _TICK_ALLOWED_FIELDS 注释, 属独立议题)。
    _validate_field_for_freq(normalized_field, freq)
    resolved_freq = _infer_freq(strategy, freq)
    history_cutoff = _resolve_history_cutoff(strategy)
    _ensure_history_depth(strategy, count)
    arr = strategy.ctx.history(
        symbol, normalized_field, count, history_cutoff, resolved_freq
    )

    if arr is None:
        # Rust 只在 symbol 没有任何历史记录时返回 None; 窗口未闭合或 cutoff
        # 隐藏全部行会返回空数组, 走下方补齐分支, 不告警。
        _log_missing_history_symbol(strategy, symbol, normalized_field)
        return cast(np.ndarray, np.full(count, np.nan))

    if len(arr) < count:
        padding = np.full(count - len(arr), np.nan)
        return cast(np.ndarray, np.concatenate((padding, arr)))

    return cast(np.ndarray, arr)


def get_history_fields(
    strategy: Any,
    count: int,
    symbol: Optional[str] = None,
    fields: tuple[str, ...] = ("open", "high", "low", "close", "volume"),
    freq: Optional[str] = None,
) -> dict[str, np.ndarray]:
    """批量获取多个字段的历史数据 (单次跨界).

    行为与逐字段调用 :func:`get_history` 完全一致(相同的左侧 NaN 填充与
    截断语义),但只锁一次 Rust 缓冲、只跨一次 FFI 边界。返回按 ``fields``
    顺序建键的 ``{field: np.ndarray}``。

    :param freq: 粒度, ``'tick'`` / ``'bar'`` / ``None``。``None`` 时若该 symbol
        同时存在两条序列会报错, 要求显式指定(不静默选一条)。
    """
    if strategy._history_depth == 0:
        raise RuntimeError(
            "History tracking is not enabled. Call set_history_depth() first."
        )

    if strategy.ctx is None:
        raise RuntimeError("Context not ready")

    symbol = strategy._resolve_symbol(symbol)
    normalized_fields = [field.lower() for field in fields]
    # 同 get_history: 字段校验用显式 freq, 容器选择用推断后的 freq。
    for normalized_field in normalized_fields:
        _validate_field_for_freq(normalized_field, freq)
    resolved_freq = _infer_freq(strategy, freq)
    history_cutoff = _resolve_history_cutoff(strategy)
    _ensure_history_depth(strategy, count)
    raw = strategy.ctx.history_fields(
        symbol, normalized_fields, count, history_cutoff, resolved_freq
    )

    out: dict[str, np.ndarray] = {}
    for field in normalized_fields:
        arr = None if raw is None else raw.get(field)
        if arr is None:
            _log_missing_history_symbol(strategy, symbol, field)
            out[field] = np.full(count, np.nan)
        elif len(arr) < count:
            padding = np.full(count - len(arr), np.nan)
            out[field] = np.concatenate((padding, arr))
        else:
            out[field] = arr
    return out


def _nat_local_index(strategy: Any, count: int) -> pd.DatetimeIndex:
    """构造指定长度的全 NaT 索引, 显式保持纳秒精度与策略时区."""
    nat = np.full(count, np.datetime64("NaT", "ns"))
    return cast(
        pd.DatetimeIndex, pd.DatetimeIndex(nat, tz="UTC").tz_convert(strategy.timezone)
    )


def _as_local_datetime_index(
    strategy: Any, raw: Optional[Any], count: int
) -> pd.DatetimeIndex:
    """把 Rust 返回的 UTC 纳秒时间戳转为策略时区索引, 左侧不足补 NaT."""
    if raw is None:
        return _nat_local_index(strategy, count)
    local = to_local_index(strategy, raw)
    missing = count - len(local)
    if missing > 0:
        prefix = _nat_local_index(strategy, missing)
        return cast(pd.DatetimeIndex, pd.DatetimeIndex(prefix).append(local))
    return local


def get_history_timestamps(
    strategy: Any,
    count: int,
    symbol: Optional[str] = None,
    freq: Optional[str] = None,
) -> pd.DatetimeIndex:
    """获取与历史数值逐行对齐的时间戳.

    ``freq`` / ``symbol`` / ``count`` 与 :func:`get_history` 完全一致: 支持基础
    bar、tick 以及已订阅的全部窗口周期; 双流下省略 ``freq`` 按当前行情回调自动
    定档, 窗口回调内省略 ``freq`` 取当前窗口周期, 盘前阶段沿用同一可见性 cutoff。
    返回策略时区(``strategy.timezone``)的 ``pandas.DatetimeIndex``, 长度恒为
    ``count``, 预热不足时左侧补 ``NaT``; 未登记 symbol 返回全 ``NaT``。

    时间戳是每根 bar/tick 的标签时刻(与对应回调里 ``bar.timestamp`` /
    ``tick.timestamp`` 转本地时间后一致): 窗口序列取窗口标签, 周/月取该周期最后
    一个交易日的收盘标签, tick 取逐笔时间。它们不保证是最后一条实际数据的时刻。

    :param count: 数据长度
    :param symbol: 标的代码, 默认当前回调的标的
    :param freq: 粒度, ``'tick'`` / ``'bar'`` / 已订阅的窗口周期(如 ``'5min'`` /
        ``'1w'`` / ``'1mon'``) / ``None``; 语义同 :func:`get_history`
    :return: 带策略时区的 ``pandas.DatetimeIndex``
    """
    if strategy._history_depth == 0:
        raise RuntimeError(
            "History tracking is not enabled. Call set_history_depth() first."
        )

    if strategy.ctx is None:
        raise RuntimeError("Context not ready")

    symbol = strategy._resolve_symbol(symbol)
    resolved_freq = _infer_freq(strategy, freq)
    history_cutoff = _resolve_history_cutoff(strategy)
    _ensure_history_depth(strategy, count)
    raw = strategy.ctx.history_timestamps(symbol, count, history_cutoff, resolved_freq)
    # Rust 仅在 symbol 没有任何历史记录时返回 None; 窗口尚未闭合/无可见行返回
    # 空数组, 走 NaT 补齐但不按「未登记标的」告警。
    if raw is None:
        _log_missing_history_symbol(
            strategy, symbol, "timestamp", missing_value="全 NaT"
        )
    return _as_local_datetime_index(strategy, raw, count)


def get_history_df(
    strategy: Any,
    count: int,
    symbol: Optional[str] = None,
    freq: Optional[str] = None,
    *,
    include_timestamp: bool = False,
) -> pd.DataFrame:
    """获取历史数据 DataFrame (Open, High, Low, Close, Volume).

    :param freq: 粒度, ``'tick'`` / ``'bar'`` / ``None``。``None`` 时若该 symbol
        同时存在两条序列会报错, 要求显式指定(不静默选一条)。默认取的
        open/high/low/close/volume 五个字段在 ``freq='tick'`` 下必然报错
        (tick 没有 OHLC), 此时请改用 :func:`get_history` 配合
        ``field='price'`` 或 ``'close'`` 取成交价序列。
    :param include_timestamp: 为 True 时在首列增加 ``timestamp`` 列(策略时区,
        与 :func:`get_history_timestamps` 同值、逐行对齐), 保留默认 ``RangeIndex``。
        默认 False 时输出与旧版完全一致(五列 OHLCV)。
    :return: ``pd.DataFrame``; ``include_timestamp=True`` 时列为
        ``timestamp, open, high, low, close, volume``
    """
    symbol = strategy._resolve_symbol(symbol)
    data = get_history_fields(
        strategy, count, symbol, ("open", "high", "low", "close", "volume"), freq
    )
    # 两次读取都在当前回调的引擎线程内完成: 历史缓冲只由引擎线程写入
    # (pipeline/context 的写锁路径), 因此数值列与时间戳逐行对齐, 不会
    # 读到两次查询之间新追加的 bar。
    df = pd.DataFrame(data)
    if include_timestamp:
        df.insert(
            0,
            "timestamp",
            get_history_timestamps(strategy, count, symbol, freq),
        )
    return df


def get_rolling_data(
    strategy: Any,
    count: Optional[int] = None,
    symbol: Optional[str] = None,
    freq: Optional[str] = None,
) -> pd.DataFrame:
    """获取滚动训练数据.

    :param count: 数据长度, 默认取 ``set_rolling_window`` 设置的 train_window
    :param freq: 粒度, ``'tick'`` / ``'bar'`` / ``None``, 透传给
        :func:`get_history_df`; 语义与限制同上。
    """
    if count is None:
        count = strategy._rolling_train_window

    if count <= 0:
        raise ValueError("Invalid rolling window length")

    return get_history_df(strategy, count, symbol, freq)
