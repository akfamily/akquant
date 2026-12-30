"""CTP 行情网关.

原 ``gateway/brokers/ctp/native.py`` 的 ``CTPMarketGateway`` 与盘口辅助函数
``_book_side`` 原样迁入。
"""

import datetime
import threading
import time
from typing import Any, Dict, List, Optional

from ....akquant import BarAggregator, DataFeed, Tick
from ....log import build_log_extra, get_logger
from ._ctp_api import HAS_OPENCTP, mdapi

logger = get_logger("gateway.ctp_native")


def _book_side(price: Any, volume: Any) -> tuple[float | None, float | None]:
    """CTP 一档盘口的一侧 (价格, 挂单量); 无报价时为 (None, None).

    CTP 以 DBL_MAX 或 0 表示该侧无报价, 判定与 ``LastPrice`` 相同: 大于 1e7 或不为正。
    """
    value = float(price)
    if value > 1e7 or value <= 0:
        return None, None
    return value, float(volume)


class CTPMarketGateway(mdapi.CThostFtdcMdSpi):  # type: ignore
    """
    CTP Market Data Gateway.

    Subscribes to market data and pushes Bars and/or Ticks to AKQuant DataFeed,
    depending on ``emit_ticks``/``emit_bars`` (see :meth:`__init__`).
    """

    def __init__(
        self,
        feed: DataFeed,
        front_url: str,
        symbols: List[str],
        use_aggregator: bool = True,
        emit_ticks: Optional[bool] = None,
        emit_bars: Optional[bool] = None,
    ):
        """
        Initialize the Market Gateway.

        :param feed: AKQuant DataFeed instance
        :param front_url: CTP Front URL (e.g., tcp://180.168.146.187:10131)
        :param symbols: List of symbols to subscribe (e.g., ["au2310", "rb2310"])
        :param use_aggregator: Legacy either-or switch, kept as a compat alias:
            True (default) is equivalent to bar-only, False is equivalent to
            tick-only. Superseded by ``emit_ticks``/``emit_bars`` when those are
            given explicitly — the two can then both be True (dual stream).
        :param emit_ticks: Whether to push raw Ticks into the feed (drives
            ``on_tick``). ``None`` falls back to the ``use_aggregator`` alias
            *per-parameter* (see note below), so passing only ``emit_bars``
            does not silently flip this one to False.
        :param emit_bars: Whether to push aggregated Bars into the feed (drives
            ``on_bar``). ``None`` falls back to the ``use_aggregator`` alias the
            same way as ``emit_ticks``.

            The per-parameter fallback (rather than "fall back only when both
            are None") matters: if a caller passes ``emit_ticks=True`` alone,
            wanting to *add* tick delivery on top of the existing bar stream,
            resolving the untouched ``emit_bars`` from ``bool(None)`` would
            silently turn off ``on_bar`` — the opposite of what they asked for.
        :raises ImportError: openctp-ctp is not installed.
        :raises ValueError: ``emit_ticks`` and ``emit_bars`` both resolve to
            False — that configuration would push no market data at all.
        """
        if not HAS_OPENCTP:
            raise ImportError(
                "openctp-ctp is not installed. Please run `pip install openctp-ctp`."
            )

        mdapi.CThostFtdcMdSpi.__init__(self)
        self.feed = feed
        self.front_url = front_url
        self.symbols = symbols
        self.use_aggregator = use_aggregator

        self.api: Any = None
        self.req_id = 0
        self.connected = False
        # 已登录行情前置: 此后订阅集的变化要立即向前置订阅、退订(见
        # update_subscriptions); 登录前与断线期间只记下, 登录回报时整体订阅。
        self.logged_in = False
        # 订阅集由策略线程改(update_subscriptions)、由 CTP 回调线程读(登录回报里的
        # 整体订阅): 两边都在这把锁里做"读写订阅集 + 发请求", 否则登录恰好夹在
        # "改订阅集"与"判断是否已登录"之间时, 新合约两边都不会去订阅。
        self._subscription_lock = threading.Lock()

        # use_aggregator 是旧的二选一开关, 保留为兼容别名: True(默认) -> 只出
        # bar, False -> 只出 tick。新参数 emit_ticks / emit_bars 显式且可同时
        # 为真(双流), 优先级更高。
        # 逐参数回退(而非"两者都 None 才回退"): 只显式表态一个参数时, 另一个
        # 仍按 use_aggregator 别名推导, 不会被 bool(None) 静默压成 False——
        # 否则单独传 emit_ticks=True 会悄悄关掉 on_bar, 而用户的意图是
        # "加上 tick"而非"关掉 bar"。
        if emit_ticks is None:
            emit_ticks = not use_aggregator
        if emit_bars is None:
            emit_bars = bool(use_aggregator)
        emit_ticks = bool(emit_ticks)
        emit_bars = bool(emit_bars)
        if not emit_ticks and not emit_bars:
            raise ValueError(
                "emit_ticks 与 emit_bars 不能同时为 False: 那样网关不会推任何行情"
            )
        self.emit_ticks = emit_ticks
        self.emit_bars = emit_bars

        # 实盘与回测统一终点戳: 合成 bar 按右闭区间 (S, E] 分桶, timestamp 为
        # 区间终点 E 并带 interval_start=S, 只出 bar 与双流同一口径。双流下这
        # 也保证 bar 与 tick 混推时间戳不倒退: 恰在 E 的 tick 只并入在形成
        # bar, bar 要等下一区间(> E)的 tick 到达或补发才推出, 故总在 E 处
        # tick 之后(实盘无 sort 兜底, 见 OnRtnDepthMarketData 里的顺序注释)。
        self.aggregator: Optional[BarAggregator] = None
        if self.emit_bars:
            self.aggregator = BarAggregator(feed)
        # 到期补发线程: 某品种下一区间迟迟没有 tick 时, 由它按墙钟封闭本区间
        # 的 bar(见 _start_bar_flush_thread)。
        self._bar_flush_stop = threading.Event()
        self._bar_flush_thread: Optional[threading.Thread] = None

        # CTP 的 pDepthMarketData.Volume 是当日累计成交量, 而回测里
        # Tick.volume 的语义是单笔成交量——同一个策略读 tick.volume, 回测拿
        # 单笔、实盘拿累计, 量级能差好几个数量级, 且是静默的。这里按 symbol
        # 记录上一次推送的累计量, 在 _cumulative_volume_to_delta 里换算成
        # 单笔量再塞进 Tick, 与回测语义对齐。注意这只影响 add_tick 推的
        # Tick——喂给 aggregator.on_tick 的仍是原始累计量, 见该方法调用处的
        # 说明, 两者是有意的不同分工, 不要合并。
        self._last_cum_volume: Dict[str, float] = {}

        # 行情源交易日(TradingDay): 按品种记上次见到的原始值(含空值/非法值, 只在
        # 变化时才解析, 避免逐笔解析与刷 debug), 以及最近推入 feed 的交易日(登录与
        # 各品种共用, 同一交易日只推一次, 重新登录后不重复推)。变化时经
        # feed.add_trading_day_hint 送入引擎, 由引擎校验/修正交易日历。
        self._last_raw_trading_day: Dict[str, str] = {}
        self._last_hint_day: Optional[datetime.date] = None

    def _log_extra(self, *, symbol: str | None = None) -> dict[str, Any]:
        return build_log_extra(phase="gateway", symbol=symbol)

    def _push_trading_day_hint(self, raw: Any, now_ns: int) -> bool:
        """把 CTP 的 ``TradingDay``(``YYYYMMDD``)作为行情源交易日推入 feed.

        空值或无法解析时忽略并记 debug 日志; 与最近推入的交易日相同时不重复推。
        返回是否推入。
        """
        text = str(raw or "").strip()
        if not text:
            logger.debug("CTP TradingDay 为空, 忽略", extra=self._log_extra())
            return False
        try:
            day = datetime.datetime.strptime(text, "%Y%m%d").date()
        except ValueError:
            logger.debug(
                "CTP TradingDay 无法解析: %r, 忽略", text, extra=self._log_extra()
            )
            return False
        if day == self._last_hint_day:
            return False
        self.feed.add_trading_day_hint(now_ns, day, "ctp")
        self._last_hint_day = day
        return True

    def start(self) -> None:
        """Start the CTP Market API in a blocking way (should be run in a thread)."""
        logger.info(
            "Connecting native CTP market gateway to %s",
            self.front_url,
            extra=self._log_extra(),
        )
        try:
            self.api = mdapi.CThostFtdcMdApi.CreateFtdcMdApi()
            self.api.RegisterFront(self.front_url)
            self.api.RegisterSpi(self)
            self.api.Init()
            self._start_bar_flush_thread()
            logger.info(
                "Native CTP market API initialized; joining event loop",
                extra=self._log_extra(),
            )
            self.api.Join()
        except Exception:
            logger.exception(
                "Failed to start native CTP market gateway",
                extra=self._log_extra(),
            )
        finally:
            self._stop_bar_flush_thread()

    def configure_session_clamp(self, resolver: Any, grace_ns: int) -> None:
        """开启聚合器的收盘宽限钳制(实盘 runner 在启动网关前调用).

        收盘后 ``grace_ns`` 内到达的 tick 计入当日收盘 bar, 该 bar 推迟到收盘 +
        ``grace_ns`` 之后由补发线程推出; 见 ``BarAggregator.set_session_clamp``。
        只出 tick(没有聚合器)时什么也不做。

        :param resolver: 与引擎同配置的 ``SessionResolver``
        :param grace_ns: 收盘后宽限(纳秒)
        """
        if self.aggregator is not None:
            self.aggregator.set_session_clamp(resolver, grace_ns)

    def stop(self) -> None:
        """Stop the bar flush thread and release the CTP market API."""
        self._stop_bar_flush_thread()
        api = self.api
        if api:
            api.Release()

    def _start_bar_flush_thread(self) -> None:
        """启动到期补发守护线程 ``ctp-bar-flush``(只出 bar 或双流时).

        每 1 秒调用 ``aggregator.flush_due(time.time_ns())``: 区间终点 + 宽限
        (默认 2 秒)已过而下一区间仍没有 tick 的品种, 也能按时收到本区间的
        bar。已在运行时重复调用无副作用。
        """
        if self.aggregator is None:
            return
        thread = self._bar_flush_thread
        if thread is not None and thread.is_alive():
            return
        self._bar_flush_stop.clear()
        thread = threading.Thread(
            target=self._bar_flush_loop, name="ctp-bar-flush", daemon=True
        )
        self._bar_flush_thread = thread
        thread.start()

    def _stop_bar_flush_thread(self) -> None:
        """停止到期补发线程(重复调用安全)."""
        self._bar_flush_stop.set()
        thread = self._bar_flush_thread
        self._bar_flush_thread = None
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=2.0)

    def _bar_flush_loop(self) -> None:
        aggregator = self.aggregator
        if aggregator is None:
            return
        while not self._bar_flush_stop.wait(1.0):
            try:
                aggregator.flush_due(time.time_ns())
            except Exception:
                logger.exception(
                    "CTP bar flush failed",
                    extra=self._log_extra(),
                )

    def OnFrontConnected(self) -> None:
        """Handle front connection event."""
        logger.info(
            "CTP market front connected: %s",
            self.front_url,
            extra=self._log_extra(),
        )
        self.connected = True

        req = mdapi.CThostFtdcReqUserLoginField()
        self.req_id += 1
        logger.info(
            "Requesting CTP market user login (req_id=%s)",
            self.req_id,
            extra=self._log_extra(),
        )
        if self.api:
            self.api.ReqUserLogin(req, self.req_id)

    def OnFrontDisconnected(self, nReason: int) -> None:
        """Handle front disconnection event."""
        logger.warning(
            "CTP market front disconnected: reason=%s",
            nReason,
            extra=self._log_extra(),
        )
        self.connected = False
        with self._subscription_lock:
            self.logged_in = False

    def OnRspUserLogin(
        self, pRspUserLogin: Any, pRspInfo: Any, nRequestID: int, bIsLast: bool
    ) -> None:
        """Handle login response."""
        if pRspInfo is not None and pRspInfo.ErrorID != 0:
            logger.error(
                "CTP market login failed: error_id=%s msg=%s",
                pRspInfo.ErrorID,
                pRspInfo.ErrorMsg,
                extra=self._log_extra(),
            )
            return

        logger.info(
            "CTP market login succeeded: trading_day=%s broker_id=%s user_id=%s",
            pRspUserLogin.TradingDay,
            pRspUserLogin.BrokerID,
            pRspUserLogin.UserID,
            extra=self._log_extra(),
        )
        self._push_trading_day_hint(
            getattr(pRspUserLogin, "TradingDay", ""), time.time_ns()
        )

        with self._subscription_lock:
            self.logged_in = True
            logger.info(
                "Subscribing CTP market data for symbols=%s",
                self.symbols,
                extra=self._log_extra(),
            )
            self.req_id += 1
            if self.api:
                ret = self.api.SubscribeMarketData(
                    [s.encode("utf-8") for s in self.symbols], len(self.symbols)
                )
                if ret == 0:
                    logger.info(
                        "CTP market subscribe request sent successfully",
                        extra=self._log_extra(),
                    )
                else:
                    logger.error(
                        "CTP market subscribe request failed: code=%s",
                        ret,
                        extra=self._log_extra(),
                    )

    def update_subscriptions(self, symbols: List[str]) -> None:
        """替换订阅集(整集替换语义), 已登录时立即向前置订阅新增、退订移除的合约.

        登录前与断线期间只记下订阅集, 登录回报时整体订阅。运行中
        ``Strategy.subscribe()`` 走这里: 此前只改了本地列表, 新合约要等到断线重连
        才有行情。请求没有发出(返回非 0)时记 ERROR, 不抛异常。

        :param symbols: 新的完整订阅集
        """
        new = list(dict.fromkeys(str(symbol) for symbol in symbols))
        with self._subscription_lock:
            current = set(self.symbols)
            wanted = set(new)
            added = [symbol for symbol in new if symbol not in current]
            removed = [symbol for symbol in self.symbols if symbol not in wanted]
            self.symbols = new
            if not (self.logged_in and self.api):
                return
            for method, part in (
                ("SubscribeMarketData", added),
                ("UnSubscribeMarketData", removed),
            ):
                if not part:
                    continue
                ret = getattr(self.api, method)(
                    [symbol.encode("utf-8") for symbol in part], len(part)
                )
                if ret != 0:
                    logger.error(
                        "CTP market %s request failed: code=%s symbols=%s",
                        method,
                        ret,
                        part,
                        extra=self._log_extra(),
                    )

    def OnRspSubMarketData(
        self,
        pSpecificInstrument: Any,
        pRspInfo: Any,
        nRequestID: int,
        bIsLast: bool,
    ) -> None:
        """Handle subscribe response."""
        symbol = str(getattr(pSpecificInstrument, "InstrumentID", "")).strip() or None
        if pRspInfo is not None and pRspInfo.ErrorID != 0:
            logger.error(
                "CTP market subscribe failed for [%s]: %s",
                getattr(pSpecificInstrument, "InstrumentID", ""),
                pRspInfo.ErrorMsg,
                extra=self._log_extra(symbol=symbol),
            )
            return
        logger.info(
            "CTP market subscribe succeeded for [%s]",
            getattr(pSpecificInstrument, "InstrumentID", ""),
            extra=self._log_extra(symbol=symbol),
        )

    def _cumulative_volume_to_delta(self, symbol: str, cum_volume: float) -> float:
        """把 CTP 逐笔行情里的当日累计量换算成单笔成交量.

        ``pDepthMarketData.Volume`` 是当日累计成交量, 而 ``Tick.volume`` 在
        回测语义里是单笔成交量。三条规则(状态按 symbol 隔离于
        ``self._last_cum_volume``):

        - 正常: ``delta = cum_volume - 上一次该 symbol 的累计量``。
        - 首帧(该 symbol 还没有前值): ``delta = 0``, **不是** ``cum_volume``。
          进程可能在盘中启动, 此时 ``cum_volume`` 是当日至今的累计(可能几十万
          手), 当成单笔量会严重失真、甚至触发策略里的成交量异常检测; 用 0
          表示"这一笔的单笔量未知"比编造一个错得离谱的大数更安全。
        - 负差分(跨日重置或断线重连后累计量归零): ``delta = cum_volume``。
          此时 ``cum_volume`` 本身就是新一天/新连接下第一笔的累计量, 约等于
          单笔量, 用它比用 0 更准。
        """
        last = self._last_cum_volume.get(symbol)
        self._last_cum_volume[symbol] = cum_volume
        if last is None:
            return 0.0
        delta = cum_volume - last
        if delta < 0:
            return cum_volume
        return delta

    def OnRtnDepthMarketData(self, pDepthMarketData: Any) -> None:
        """Process market data tick."""
        symbol = pDepthMarketData.InstrumentID
        price = pDepthMarketData.LastPrice
        volume = pDepthMarketData.Volume

        if price > 1e7 or price <= 0:
            return

        now_ns = time.time_ns()

        # 顺序: 先喂聚合器(可能吐出上一区间已收盘的 bar), 再推当前 tick,
        # 保证时间戳单调。实盘没有回测那层 feed.sort() 兜底
        # (RealtimeDataClient::sort 是空实现, "Live data cannot be sorted"),
        # 推入顺序即引擎所见顺序——反了会让 bar 排在更晚的 tick 之后造成时间戳
        # 倒退, 且这个倒退是静默的, 不会报错, 只会破坏批次边界。
        if self.aggregator is not None:
            self.aggregator.on_tick(symbol, price, float(volume), now_ns)

        # 行情源交易日: 本品种原始值变化时才解析, 交易日变化时先于本笔 tick 推入,
        # 使引擎在这笔行情开日之前按它校验/修正日历。
        raw_day = str(getattr(pDepthMarketData, "TradingDay", "") or "").strip()
        if raw_day != self._last_raw_trading_day.get(symbol):
            self._last_raw_trading_day[symbol] = raw_day
            self._push_trading_day_hint(raw_day, now_ns)

        # 引入真 add_tick 之前, use_aggregator=False 下曾把每笔 tick 包装成
        # 退化 bar(open=high=low=close=price)推入 feed, 作为 on_bar 的替代品
        # ——那正是 fill_missing_bars 曾用成交价合成假 bar 污染 bar 序列的
        # 同一类问题(见本计划 Task 5)。现在逐笔以真 Tick 形式推送, 该替代
        # 路径已删除; emit_ticks/emit_bars 都不出的组合在构造期就被
        # ValueError 拒绝, 不存在"两者都不出"需要兜底的状态。
        #
        # 分工: 上面喂给 aggregator.on_tick 的仍是原始累计量(它的
        # volume_is_cumulative=True 自己会差分), 这里推给 add_tick 的
        # Tick.volume 则换算成单笔量(见 _cumulative_volume_to_delta)——两者
        # 故意不同, 别为了"统一"把这里也改回累计量。
        if self.emit_ticks:
            delta_volume = self._cumulative_volume_to_delta(symbol, float(volume))
            md = pDepthMarketData
            bid, bid_volume = _book_side(
                getattr(md, "BidPrice1", 0.0), getattr(md, "BidVolume1", 0)
            )
            ask, ask_volume = _book_side(
                getattr(md, "AskPrice1", 0.0), getattr(md, "AskVolume1", 0)
            )
            self.feed.add_tick(
                Tick(
                    timestamp=now_ns,
                    symbol=symbol,
                    price=price,
                    volume=delta_volume,
                    bid_price=bid,
                    ask_price=ask,
                    bid_volume=bid_volume,
                    ask_volume=ask_volume,
                )
            )
