"""实盘网关装配 mixin 与无状态线程启动 helper.

从 ``live/_runner.py`` 拆出, 由 :class:`akquant.live._runner.LiveRunner` 继承:
引擎/网关/会话时区的装配、网关 bundle 参数构建、行情与交易网关启动, 以及柜台
连接与启动。状态字段仍挂在 runner 实例上。``start_gateway_thread`` 保持无状态
函数, 供 runner 与 ``run_live`` 门面直接调用。
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, Dict, Optional, cast

from ..execution_switches import (
    LIVE_DISPATCH_SOURCES,
    apply_execution_trade_state_check,
    apply_instrument_execution_overrides,
)
from ..gateway.registry import list_registered_brokers
from ..log import get_logger
from ..rules import CHINA_MARKET_TIMEZONES, MarketRulesConfig
from ..schema import DEFAULT_INPUT_TIMEZONE
from ._instrument_resolution import (
    _apply_market_rules_to_instrument,
    _resolve_live_instrument_specs,
)
from ._paper_execution import apply_paper_execution_params

logger = get_logger("gateway.live")

# 中国交易所所在时区(IANA 名与别名); 真实行情源配其他时区时构造期告警。
# 与规则层共用同一份名单, 不在实盘侧另抄一份。
_CHINA_TIMEZONES = CHINA_MARKET_TIMEZONES


def start_gateway_thread(target: Any, name: str) -> threading.Thread:
    """Start ``target`` on a named daemon thread and return it."""
    thread = threading.Thread(target=target, name=name, daemon=True)
    thread.start()
    return thread


class _GatewaySetupMixin:
    """引擎/网关/会话时区装配与网关启停(由 LiveRunner 继承)."""

    if TYPE_CHECKING:
        broker: str
        market_broker: Any
        day_close_delay_ns: int
        engine: Any
        feed: Any
        gateway_options: Any
        instruments: Any
        sessions: Any
        trading_calendar: Any
        trading_mode: str
        _paper_execution: Any
        _broker_profile: Any
        _market_rules: Any

        def _configure_replay_lifecycle(self, bundle: Any) -> bool: ...
        def _configure_session_clamp(self, bundle: Any) -> None: ...
        def _runner_log_extra(self, *, phase: str) -> dict[str, Any]: ...

    def _all_instruments_are_futures(self) -> bool:
        """本次会话的标的是否全为期货.

        决定用哪种中国市场配置: ``use_china_futures_market()`` 只配期货费率,
        ``stock`` / ``fund`` / ``option`` 均为 ``None``, Rust 侧撮合遇到非期货
        订单会 panic(``src/market/china.rs``); ``use_china_market()`` 配齐四类。
        与回测的资产类型分支(``backtest/engine.py``)对齐。

        无标的时返回 True, 保持改动前的行为不变。
        """
        from ..backtest.engine import _asset_type_to_upper_name

        instruments = getattr(self, "instruments", None) or []
        if not instruments:
            return True
        return all(
            _asset_type_to_upper_name(inst.asset_type) == "FUTURES"
            for inst in instruments
        )

    def _configure_live_engine(
        self, cash: float, market_rules: MarketRulesConfig
    ) -> None:
        """下发引擎时区、行情源、资金、合约规则、执行模式与市场配置、交易日历与日终结算宽限."""
        # 引擎时区最先下发: 交易日划分、日终结算时刻、默认时段表(规则 B: 非中国
        # 时区全天连续)都按它算; 非法时区名在此报 ValueError, 尚未连任何网关。
        self.engine.set_timezone_name(self._session_timezone())
        self.engine.add_data(self.feed)
        self.engine.set_cash(cash)

        market_rules = getattr(self, "_market_rules", None) or MarketRulesConfig()
        live_specs = _resolve_live_instrument_specs(
            self.instruments,
            market_rules=market_rules,
            broker_profile=getattr(self, "_broker_profile", None),
            timezone=self._session_timezone(),
        )
        for instrument in self.instruments:
            symbol = str(instrument.symbol)
            instrument = _apply_market_rules_to_instrument(
                instrument, live_specs[symbol]
            )
            if hasattr(instrument, "with_sellable_after_days"):
                instrument = instrument.with_sellable_after_days(
                    live_specs[symbol].trading.sellable_after_days
                )
            self.engine.add_instrument(instrument)

        if self.trading_mode == "broker_live":
            self.engine.use_realtime_execution()
        else:
            self.engine.use_simulated_execution()

        # 市场配置按资产类型分支: 只配期货费率时, 股票/基金/期权订单会在 Rust
        # 撮合层 panic(找不到对应配置)。回测早有此分支, live 此前一直无条件用
        # 期货配置, 导致任何含股票标的的 paper 会话下单即 panic。
        if self._all_instruments_are_futures():
            self.engine.use_china_futures_market()
        else:
            self.engine.use_china_market()
        # 涨跌停/滑点边界配置须在执行模式与市场配置之后: use_simulated_execution()
        # 会新建撮合器并把涨跌停配置重置为默认关闭, 先下发会被冲掉。
        self.engine.set_stock_price_limit_options(
            bool(market_rules.enforce_price_limit),
            market_rules.price_limit_mode,
            market_rules.limit_up_key,
            market_rules.limit_down_key,
        )
        if market_rules.slippage_price_bounds == "bar_hl":
            self.engine.set_stock_slippage_price_bounds(True)
        self.engine.set_stock_auction_options(
            market_rules.auction_zero_volume == "no_fill"
        )
        # paper 撮合参数(费率/滑点/量限/取整)与品种级执行覆盖须在市场配置之后:
        # use_china_market() 会重建市场配置, 先下发会被冲掉。broker_live 由柜台
        # 撮合, 不下发。
        if self.trading_mode != "broker_live":
            apply_paper_execution_params(self.engine, self._paper_execution)
            apply_instrument_execution_overrides(
                self.engine,
                live_specs,
                dispatch_sources=LIVE_DISPATCH_SOURCES,
            )
            # 执行时交易状态复核(state_provider_execution_check): 实盘行情实时到达,
            # 由撮合层逐 bar 回调 Python 侧现查, 与回测的静态预解析表同口径。
            apply_execution_trade_state_check(
                self.engine, market_rules, timezone=self._session_timezone()
            )
        # 交易日划分与日终结算时刻(按上面下发的引擎时区)
        self.engine.configure_sessions(self.sessions, self.trading_calendar)
        # 实盘日终结算宽限(收盘 + day_close_delay 秒), 运行参数不入存档, 每次下发
        self.engine._set_live_day_close_delay_ns(self.day_close_delay_ns)

    def _configure_gateway_session_semantics(self, bundle: Any) -> bool:
        """下发 replay 交易日生命周期与收盘宽限钳制; 返回数据结束时是否等末日结算."""
        # replay: 生命周期锚定首个回放事件、按最后事件判定收尾(同回测), 须在
        # engine.run() 之前下发; 真实行情源不设, 生命周期仍按墙钟。
        replay_awaits_close = self._configure_replay_lifecycle(bundle)
        # 收盘宽限钳制(行情网关的可选钩子): 收盘后宽限期内的 tick 计入当日收盘
        # bar。须在网关线程启动、开始推行情之前下发。
        self._configure_session_clamp(bundle)
        return replay_awaits_close

    def _start_live_gateways(self, bundle: Any) -> None:
        """启动行情网关线程; broker_live 下连接并启动交易网关(不等就绪)."""
        if bundle.market_gateway is not None:
            logger.info(
                "Starting %s market gateway",
                self.broker,
                extra=self._runner_log_extra(phase="gateway"),
            )
            self._start_gateway_thread(
                bundle.market_gateway.start, f"{self.broker}-market"
            )
        else:
            self._warn_if_no_market_gateway(bundle)

        if self.trading_mode == "broker_live":
            if bundle.trader_gateway is None:
                raise ValueError(
                    "trading_mode='broker_live' requires a trader gateway configuration"
                )
            logger.info(
                "Connecting+starting %s trader gateway",
                self.broker,
                extra=self._runner_log_extra(phase="gateway"),
            )
            self._connect_and_start_trader(bundle.trader_gateway)

    def _warn_if_no_market_gateway(self, bundle: Any) -> None:
        """trader-only broker 无行情网关时告警.

        ``broker='middleware'`` 这类只有交易通道的 broker 会让
        ``market_gateway`` 为 ``None``: ``on_bar``/``on_tick`` 永不触发,
        ``current_tick`` 恒为 ``None``。这是**预期行为**(见 ``run_live``
        docstring), 但启动阶段此前完全静默, 用户只看到"策略没反应", 无从判断
        是配置错了还是本就没有行情。

        已显式配 ``market_broker`` 却仍没有行情网关时不告警: 那说明所配的行情
        broker 自己没给出网关, 属于配置错误, 该由 factory/该 broker 报, 这里
        再劝一句"去配 market_broker"只会误导。
        """
        if getattr(bundle, "market_gateway", None) is not None:
            return
        if str(getattr(self, "market_broker", "") or "").strip():
            logger.warning(
                "broker '%s' 未提供行情网关: on_bar/on_tick 不会触发, "
                "current_tick 恒为 None",
                self.broker,
                extra=self._runner_log_extra(phase="gateway"),
            )
            return
        logger.warning(
            "broker '%s' 只提供交易通道(无行情网关): on_bar/on_tick 不会触发, "
            "current_tick 恒为 None。若策略依赖行情, 用 "
            "run_live(market_broker='<行情源>', trader_broker='%s') "
            "把行情与交易分开指定",
            self.broker,
            self.broker,
            extra=self._runner_log_extra(phase="gateway"),
        )

    @staticmethod
    def _resolve_broker_label(
        broker: Optional[str],
        market_broker: Optional[str],
        trader_broker: Optional[str],
    ) -> str:
        """校验接口来源已写明, 返回 ``self.broker`` 用的名字.

        ``broker`` 没有默认值: 要么传它, 要么成对传 ``market_broker`` /
        ``trader_broker``。成对指定时 ``broker`` 不参与构建(见
        ``create_gateway_bundle``), 但 ``self.broker`` 仍要有值——它是
        ``client_order_id`` 前缀的一部分(见 ``_broker_name_for_cid``), 所以取
        交易侧的名字: 委托是发给它的, 且不引入额外字符。只传了一侧的情形留给
        ``create_gateway_bundle`` 报错, 那里的提示更具体。
        """
        for value in (broker, trader_broker, market_broker):
            name = str(value or "").strip()
            if name:
                return name
        available = ", ".join(sorted(list_registered_brokers()))
        raise ValueError(
            "run_live 需要指定 broker（或同时指定 market_broker 与 "
            f"trader_broker），可用的 broker: {available}"
        )

    def _warn_non_china_timezone(self) -> None:
        """真实行情源配了非中国时区时告警一次(replay 回放的数据可来自任意市场)."""
        market_key = str(
            getattr(self, "market_broker", None) or getattr(self, "broker", "") or ""
        )
        if market_key.strip().lower() == "replay":
            return
        timezone = self._session_timezone()
        if timezone in _CHINA_TIMEZONES:
            return
        logger.warning(
            "实盘行情源按中国交易所时间切交易日，timezone=%s 会让交易日、日终结算与 "
            "Day 单过期按该时区划分；接中国市场请保持默认 Asia/Shanghai",
            timezone,
            extra=self._runner_log_extra(phase="live"),
        )

    def _session_timezone(self) -> str:
        """会话时区(``run_live(timezone=)``); 未经构造器的实例取默认值."""
        return str(getattr(self, "timezone", DEFAULT_INPUT_TIMEZONE))

    def _build_gateway_kwargs(self) -> Dict[str, Any]:
        kwargs = cast(Dict[str, Any], dict(self.gateway_options))
        # replay 把 naive DataFrame 转 Bar 时按会话时区本地化。只下发给 replay:
        # 其他 broker 收到未识别的键会告警(klinedata)或透传给构造器。
        market_key = (
            getattr(self, "market_broker", None) or getattr(self, "broker", "") or ""
        )
        if str(market_key).strip().lower() == "replay":
            timezone = self._session_timezone()
            given = kwargs.get("timezone")
            if given is not None and str(given).strip() != timezone:
                logger.warning(
                    "gateway_options['timezone']=%r 与 run_live(timezone=%r) 不一致，"
                    "以 run_live 的 timezone 为准（请只在 run_live 传 timezone）",
                    given,
                    timezone,
                    extra=self._runner_log_extra(phase="gateway"),
                )
            kwargs["timezone"] = timezone
            # 只有日期的 bar 按与引擎相同的时段配置改写到收盘时刻(同 run_backtest)
            kwargs["session_context"] = {
                "sessions": getattr(self, "sessions", None),
                "trading_calendar": getattr(self, "trading_calendar", None),
                "instruments": list(getattr(self, "instruments", None) or []),
            }
        return kwargs

    def _start_gateway_thread(self, target: Any, name: str) -> None:
        start_gateway_thread(target, name)

    def _connect_and_start_trader(self, trader_gateway: Any) -> None:
        """Run connect() then start() on the gateway thread.

        connect() may block (CTP's connect() == start() enters the event loop
        via Join()), so it must NOT run on the main thread. Running both on the
        daemon thread covers brokers whose connect() logs in before start() opens WS
        without blocking run(); readiness is confirmed by the heartbeat poll.
        """

        def _run() -> None:
            try:
                connect = getattr(trader_gateway, "connect", None)
                if callable(connect):
                    connect()
                trader_gateway.start()
            except Exception:
                # 登录/启动失败：记清晰日志（否则仅一条泛化的"未就绪"告警）；
                # 就绪由 heartbeat 轮询裁定，broker_ready 保持 False。
                logger.exception(
                    "trader gateway connect/start failed",
                    extra=self._runner_log_extra(phase="gateway"),
                )

        self._start_gateway_thread(_run, f"{self.broker}-trader")
