"""策略历史数据读取/替换/滚动窗口 mixin.

从 ``strategy.py`` 拆出, 由 :class:`akquant.strategy.Strategy` 继承; 方法实现仍在
``strategy_history.py`` / ``strategy_replace_history.py``, 本模块只承载公开方法的
定义与文档。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .strategy_history import get_history as _get_history_impl
from .strategy_history import get_history_df as _get_history_df_impl
from .strategy_history import get_history_fields as _get_history_fields_impl
from .strategy_history import get_history_timestamps as _get_history_timestamps_impl
from .strategy_history import get_rolling_data as _get_rolling_data_impl
from .strategy_history import set_history_depth as _set_history_depth_impl
from .strategy_history import set_rolling_window as _set_rolling_window_impl
from .strategy_replace_history import replace_history as _replace_history_impl


class _HistoryMixin:
    """历史数据深度、滚动窗口、读取与替换 (公开 API 的 mixin 宿主)."""

    if TYPE_CHECKING:

        def rebalance_weights(
            self,
            target_weights: Dict[str, float],
            price_map: Optional[Dict[str, float]] = None,
            liquidate_unmentioned: bool = False,
            allow_leverage: bool = False,
            rebalance_tolerance: float = 0.0,
            **kwargs: Any,
        ) -> List[str]: ...

        def _normalize_indicator_symbols(
            self,
            symbols: Optional[Union[str, List[str], Tuple[str, ...], set[str]]],
        ) -> Optional[set[str]]: ...

    def set_history_depth(self, depth: int) -> None:
        """
        设置历史数据回溯长度.

        :param depth: 保留的 Bar 数量 (0 表示不保留)
        """
        _set_history_depth_impl(self, depth)

    def set_rolling_window(self, train_window: int, step: int) -> None:
        """
        设置滚动训练窗口参数.

        :param train_window: 训练数据长度 (Bars)
        :param step: 滚动步长 (每隔多少个 Bar 触发一次训练)
        """
        _set_rolling_window_impl(self, train_window, step)

    def get_history(
        self,
        count: int,
        symbol: Optional[str] = None,
        field: str = "close",
        freq: Optional[str] = None,
    ) -> np.ndarray:
        """
        获取历史数据 (类似 Zipline data.history).

        :param count: 获取的数据长度 (必须 <= history_depth)
        :param symbol: 标的代码 (默认当前 Bar 的 symbol)
        :param field: 字段名 (open, high, low, close, volume)
        :param freq: 粒度, ``'tick'`` / ``'bar'`` / ``None``。同一 symbol 若
            同时存在 bar 与 tick 两条历史序列, 省略 freq 会报错, 要求显式指定
            (不静默选一条); freq='tick' 时 field 只支持 price/close/volume。
        :return: Numpy 数组
        """
        return _get_history_impl(self, count, symbol, field, freq)

    def get_history_timestamps(
        self,
        count: int,
        symbol: Optional[str] = None,
        freq: Optional[str] = None,
    ) -> pd.DatetimeIndex:
        """
        获取与历史数值逐行对齐的时间戳.

        ``freq`` / ``symbol`` / ``count`` 与 ``get_history`` 一致, 支持基础 bar、
        tick 与已订阅的全部窗口周期(``Nmin`` / ``Nh`` / ``1d`` / ``1w`` / ``1mon``)。
        双流下省略 ``freq`` 按当前行情回调自动定档, 窗口回调内省略 ``freq`` 取当前
        窗口周期, 盘前阶段沿用同一可见性 cutoff。

        返回策略时区(``self.timezone``)的 ``pandas.DatetimeIndex``, 长度恒为
        ``count``, 预热不足时左侧补 ``NaT``。时间戳为每根 bar/tick 的标签时刻:
        窗口取窗口标签, 周/月取该周期最后一个交易日的收盘标签, tick 取逐笔时间;
        与对应回调里把 ``bar.timestamp`` / ``tick.timestamp`` 转为本地时间一致,
        不保证是最后一条实际数据的时刻。

        :param count: 获取的数据长度
        :param symbol: 标的代码 (默认当前 Bar 的 symbol)
        :param freq: 粒度, ``'tick'`` / ``'bar'`` / 已订阅的窗口周期 / ``None``,
            语义同 ``get_history``
        :return: 带策略时区的 ``pandas.DatetimeIndex``
        """
        return _get_history_timestamps_impl(self, count, symbol, freq)

    def get_history_symbols(
        self,
        count: int,
        symbols: Union[str, List[str], Tuple[str, ...], set[str]],
        field: str = "close",
        freq: Optional[str] = None,
    ) -> Dict[str, np.ndarray]:
        """
        批量获取多个标的的历史数据.

        :param count: 获取的数据长度
        :param symbols: 标的代码或标的列表
        :param field: 字段名 (open, high, low, close, volume)
        :param freq: 粒度, ``'tick'`` / ``'bar'`` / ``None``。同一 symbol 若
            同时存在 bar 与 tick 两条历史序列, 省略 freq 会报错, 要求显式指定
            (不静默选一条); freq='tick' 时 field 只支持 price/close/volume。
        :return: {symbol: np.ndarray}
        """
        normalized = self._normalize_indicator_symbols(symbols)
        if normalized is None:
            raise ValueError("symbols cannot be None")
        normalized_symbols = sorted(normalized)
        history_map: Dict[str, np.ndarray] = {}
        for symbol in normalized_symbols:
            # freq 只在显式指定时才透传, 兼容子类覆写 get_history 沿用旧 3
            # 参签名(不接受 freq)的既有用法。
            history_kwargs: Dict[str, Any] = {
                "count": count,
                "symbol": symbol,
                "field": field,
            }
            if freq is not None:
                history_kwargs["freq"] = freq
            history_map[symbol] = self.get_history(**history_kwargs)
        return history_map

    def rebalance_to_topn(
        self,
        scores: Dict[str, float],
        top_n: int,
        *,
        weight_mode: Literal["equal", "score"] = "equal",
        long_only: bool = True,
        min_score: Optional[float] = None,
        liquidate_unmentioned: bool = True,
        allow_leverage: bool = False,
        rebalance_tolerance: float = 0.0,
        **kwargs: Any,
    ) -> List[str]:
        """
        根据打分结果选取 TopN 并执行调仓.

        :param scores: 打分字典 {symbol: score}
        :param top_n: 选取数量
        :param weight_mode: 权重模式，"equal" 为等权，"score" 为按分数归一化
        :param long_only: 是否仅允许做多（默认仅保留正分）
        :param min_score: 最低分数阈值（None 时 long_only=True 默认阈值为 0）
        :param liquidate_unmentioned: 是否清仓未入选标的
        :param allow_leverage: 是否允许总权重超过 1.0
        :param rebalance_tolerance: 调仓容忍阈值（按组合市值比例）
        :param kwargs: 透传到 rebalance_weights 的下单参数
        :return: 入选标的列表（按分数从高到低）
        """
        if top_n <= 0:
            raise ValueError("top_n must be greater than 0")
        if weight_mode not in {"equal", "score"}:
            raise ValueError("weight_mode must be one of: equal, score")

        if not scores:
            if liquidate_unmentioned:
                self.rebalance_weights(
                    target_weights={},
                    liquidate_unmentioned=True,
                    allow_leverage=allow_leverage,
                    rebalance_tolerance=rebalance_tolerance,
                    **kwargs,
                )
            return []

        ranking = sorted(
            scores.items(),
            key=lambda item: (-float(item[1]), str(item[0])),
        )
        threshold = min_score
        if threshold is None and long_only:
            threshold = 0.0

        selected: List[str] = []
        for symbol, score in ranking:
            if threshold is not None and score < threshold:
                continue
            selected.append(symbol)
            if len(selected) >= top_n:
                break

        if not selected:
            if liquidate_unmentioned:
                self.rebalance_weights(
                    target_weights={},
                    liquidate_unmentioned=True,
                    allow_leverage=allow_leverage,
                    rebalance_tolerance=rebalance_tolerance,
                    **kwargs,
                )
            return []

        target_weights: Dict[str, float]
        if weight_mode == "equal":
            target_weight = 1.0 / float(len(selected))
            target_weights = {symbol: target_weight for symbol in selected}
        else:
            clipped_scores = {
                symbol: max(float(scores[symbol]), 0.0) for symbol in selected
            }
            score_sum = float(sum(clipped_scores.values()))
            if score_sum <= 0:
                target_weight = 1.0 / float(len(selected))
                target_weights = {symbol: target_weight for symbol in selected}
            else:
                target_weights = {
                    symbol: clipped_scores[symbol] / score_sum for symbol in selected
                }
        self.rebalance_weights(
            target_weights=target_weights,
            liquidate_unmentioned=liquidate_unmentioned,
            allow_leverage=allow_leverage,
            rebalance_tolerance=rebalance_tolerance,
            **kwargs,
        )
        return selected

    def get_history_fields(
        self,
        count: int,
        symbol: Optional[str] = None,
        fields: Tuple[str, ...] = ("open", "high", "low", "close", "volume"),
        freq: Optional[str] = None,
    ) -> Dict[str, np.ndarray]:
        """
        批量获取多个字段的历史数据 (单次跨界).

        行为等价于对每个字段分别调用 get_history, 但只锁一次 Rust 缓冲、
        只跨一次 FFI 边界, 用于降低 get_history_df / 滚动训练等多字段场景的开销.

        :param count: 获取的数据长度 (必须 <= history_depth)
        :param symbol: 标的代码 (默认当前 Bar 的 symbol)
        :param fields: 字段名列表 (open/high/low/close/volume 或额外数值字段)
        :param freq: 粒度, ``'tick'`` / ``'bar'`` / ``None``。同一 symbol 若
            同时存在 bar 与 tick 两条历史序列, 省略 freq 会报错, 要求显式指定
            (不静默选一条); freq='tick' 时 fields 只支持 price/close/volume,
            含 open/high/low 会报错。
        :return: {field: np.ndarray}, 按 fields 顺序建键
        """
        # freq 只在显式指定时才透传, 兼容子类覆写本方法沿用旧签名(不接受
        # freq)的既有用法, 与 get_history_symbols 的处理方式一致。
        call_kwargs: Dict[str, Any] = {
            "count": count,
            "symbol": symbol,
            "fields": fields,
        }
        if freq is not None:
            call_kwargs["freq"] = freq
        return _get_history_fields_impl(self, **call_kwargs)

    def get_history_df(
        self,
        count: int,
        symbol: Optional[str] = None,
        freq: Optional[str] = None,
        *,
        include_timestamp: bool = False,
    ) -> pd.DataFrame:
        """
        获取历史数据 DataFrame (Open, High, Low, Close, Volume).

        :param count: 数据长度
        :param symbol: 标的代码
        :param freq: 粒度, ``'tick'`` / ``'bar'`` / ``None``。同一 symbol 若
            同时存在 bar 与 tick 两条历史序列, 省略 freq 会报错, 要求显式指定
            (不静默选一条)。默认取的 OHLCV 五个字段在 ``freq='tick'`` 下必然
            报错(tick 没有 open/high/low), 如需成交价序列请改用
            ``get_history(freq='tick', field='price')`` 或 ``field='close'``。
        :param include_timestamp: 为 True 时在首列增加 ``timestamp`` 列(策略时区,
            与 ``get_history_timestamps`` 同值、逐行对齐), 保留默认 ``RangeIndex``;
            默认 False 时输出与旧版完全一致(五列 OHLCV)。tick 没有 OHLC,
            显式 ``freq='tick'`` 仍按原规则报错,
            取 tick 时间戳请用 ``get_history_timestamps``。
        :return: pd.DataFrame
        """
        # 同 get_history_fields: 仅在显式指定时透传 freq, 兼容旧签名覆写。
        call_kwargs: Dict[str, Any] = {"count": count, "symbol": symbol}
        if freq is not None:
            call_kwargs["freq"] = freq
        if include_timestamp:
            call_kwargs["include_timestamp"] = True
        return _get_history_df_impl(self, **call_kwargs)

    def replace_history(self, data: Any) -> None:
        """
        实盘会话运行中替换指定标的的历史, 并重建相关指标.

        前复权口径下, 除权除息后整段历史被重算, 常驻进程里的历史缓冲与
        ``self.I()`` 指标还停在旧口径; 调用本方法换成新口径, 不必重启进程。

        对 ``data`` 里出现的每个标的: 基础周期历史清空后按新数据重灌; 多周期窗口
        历史(``subscribe_bars`` 订阅的周期)与正在形成的窗口由新数据重新聚合(启动
        时用日线预热过的日线、周线、月线窗口, 新数据之前的那段由会话保留的日线重建);
        会话内**所有**策略实例(主策略、各槽位策略、``indicators=`` 的指标脚本)
        里与它有关的 ``self.I()`` 指标换成全新状态的实例, 再按新历史逐根推进;
        warmup 计数改为新基础 bar 的根数。返回后 ``get_history`` /
        ``current_window`` 即为新数据。其余标的、tick 历史不受影响。

        不触发 ``on_bar`` / ``on_tick`` / ``on_bars`` / ``on_window_bar``, 不撮合,
        不动账户、持仓与订单, 不重跑 ``on_start``。回放产出的指标点带
        ``phase="preload"``。

        推荐在 ``on_pre_open`` 里调用; 盘中也可以, 但替换瞬间指标会跳变。限制:
        已有持仓按历史最高、最低价统计过的最大浮盈、浮亏不重算; 策略自己缓存的
        历史与手写的指标状态需自行处理; 不适用于后复权(最新价不是真实价格);
        tick 与 bar 同开时只换 bar 一侧。

        :param data: 新的历史, 形态与 ``run_live(preload_history=)`` 相同:
            ``{symbol: DataFrame}``、带 symbol 列的 ``DataFrame`` 或 ``list[Bar]``。
            不在本会话订阅集里的标的逐条告警后忽略, 晚于当前时刻的行裁掉。
        :raises RuntimeError: 在回测里调用; 在策略回调之外调用(``__init__``、
            ``on_start`` 里还没有引擎上下文); 直接传实例声明的指标没有留下初始
            状态、无法重建(请改用 ``self.I(factory=...)``)
        :raises ValueError: 一个标的都对不上, 或规范化后没有可用数据
        """
        _replace_history_impl(self, data)

    def get_rolling_data(
        self,
        count: Optional[int] = None,
        symbol: Optional[str] = None,
        freq: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        获取滚动训练数据.

        :param count: 数据长度 (默认使用 set_rolling_window 设置的 train_window)
        :param symbol: 标的代码
        :param freq: 粒度, ``'tick'`` / ``'bar'`` / ``None``, 透传给
            get_history_df; 语义与限制同上。
        :return: OHLCV 的 DataFrame
        """
        # 同上: 仅在显式指定时透传 freq, 兼容旧签名覆写。
        call_kwargs: Dict[str, Any] = {"count": count, "symbol": symbol}
        if freq is not None:
            call_kwargs["freq"] = freq
        return _get_rolling_data_impl(self, **call_kwargs)
