"""实盘收盘钳制与 replay 生命周期 mixin.

从 ``live/_runner.py`` 拆出, 由 :class:`akquant.live._runner.LiveRunner` 继承:
与引擎同配置的时段解析器、行情网关的收盘宽限钳制 (含日历修正回调重建), 以及
replay 行情源的交易日生命周期锚定与推送等待。状态字段仍挂在 runner 实例上。
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Dict

from ..akquant import AssetType
from ..log import get_logger
from ..sessions_config import build_session_resolver

logger = get_logger("gateway.live")


# replay: engine.run() 之前等推送线程推完全部行情的上限(秒), 见 _await_replay_pushed
_REPLAY_PUSH_WAIT_SECONDS = 60.0

#: 收盘钳制宽限比 ``day_close_delay`` 少的余量(纳秒)。钳制的收盘 bar 在
#: 收盘 + 钳制宽限 + 补发宽限(2 秒)之后、补发线程下一次轮询(≤1 秒)时推出, 须早于
#: 收盘定时器(收盘 + ``day_close_delay``), 否则推到时当日已结算(引擎会忽略其收盘价
#: 标记并告警)。余下约 2 秒留给线程调度与 GIL 等待。``day_close_delay`` 不足它时
#: 不开启钳制。
_SESSION_CLAMP_MARGIN_NS = 5_000_000_000


class _SessionClampMixin:
    """收盘钳制解析器与 replay 生命周期(由 LiveRunner 继承)."""

    if TYPE_CHECKING:
        sessions: Any
        trading_calendar: Any
        instruments: Any
        day_close_delay_ns: int
        engine: Any
        market_broker: Any
        broker: Any
        _tick_bar_resolver: Any
        _session_clamp_hook: Any
        _session_clamp_grace_ns: int
        _session_clamp_base_resolver: Any
        _session_clamp_targets: Any

        def _session_timezone(self) -> str: ...
        def _runner_log_extra(self, *, phase: str) -> dict[str, Any]: ...

    def _is_replay_market(self) -> bool:
        market_key = (
            getattr(self, "market_broker", None) or getattr(self, "broker", "") or ""
        )
        return str(market_key).strip().lower() == "replay"

    def _session_clamp_resolver(self) -> Any:
        """与引擎同配置的时段解析器, 供行情网关的收盘钳制使用.

        口径同引擎 ``ensure_session_resolver``: 同一 ``sessions`` /
        ``trading_calendar`` / 时区, 在用合约为全部合约, 期权 → 标的映射取期权
        合约的 ``underlying_symbol``。

        这里返回的是基准解析器: 引擎按行情源交易日提示对缺省日历的修正
        (``calendar_overrides``)会回调 ``_on_calendar_overrides``, 用
        ``with_calendar_adjustments`` 叠加累计修正重建解析器并重新交给网关钩子,
        修正后的日历对后续行情生效。传了 ``trading_calendar`` 时不受影响。
        """
        resolver = build_session_resolver(
            self.sessions, self.trading_calendar, self._session_timezone()
        )
        instruments = list(getattr(self, "instruments", None) or [])
        underlyings: Dict[str, str] = {}
        for inst in instruments:
            if inst.asset_type != AssetType.Option:
                continue
            underlying = getattr(inst, "underlying_symbol", None)
            if underlying is not None and str(underlying).strip():
                underlyings[str(inst.symbol)] = str(underlying)
        resolver.set_option_underlyings(underlyings)
        resolver.set_active(
            [(str(inst.symbol), inst.asset_type) for inst in instruments]
        )
        return resolver

    def _configure_session_clamp(self, bundle: Any) -> None:
        """行情网关有 ``configure_session_clamp`` 钩子时开启收盘宽限钳制.

        钳制宽限 = ``day_close_delay`` − 5 秒(见 ``_SESSION_CLAMP_MARGIN_NS``),
        ``day_close_delay`` 不足 5 秒时宽限为 0(不钳制)。钩子同时把时段解析器交给
        网关的聚合器按交易时段分桶, 所以宽限为 0 时也调用; 同一个解析器记在
        ``_tick_bar_resolver``, 供策略预测 intrabar 临时点的标签。钩子失败只告警,
        会话照常运行(聚合器按绝对时间分桶, 收盘后宽限期内的 tick 进下一根 bar)。

        开启成功后向引擎注册日历修正回调(``_on_calendar_overrides``): 引擎按行情源
        交易日提示修正缺省日历后, 用基准解析器叠加累计修正重建解析器并重新调用
        钩子, 网关与引擎的日历保持同步。
        """
        self._tick_bar_resolver = None
        self._session_clamp_hook = None
        self._session_clamp_grace_ns = 0
        self._session_clamp_base_resolver = None
        gateway = getattr(bundle, "market_gateway", None)
        hook = getattr(gateway, "configure_session_clamp", None)
        if not callable(hook):
            return
        grace_ns = (
            int(getattr(self, "day_close_delay_ns", 0)) - _SESSION_CLAMP_MARGIN_NS
        )
        grace_ns = max(grace_ns, 0)
        try:
            resolver = self._session_clamp_resolver()
            hook(resolver, grace_ns)
            self._tick_bar_resolver = resolver
            self._session_clamp_hook = hook
            self._session_clamp_grace_ns = grace_ns
            self._session_clamp_base_resolver = resolver
        except Exception as exc:
            logger.warning(
                "行情网关开启收盘钳制失败（%s），收盘后宽限期内的 tick 不计入当日"
                "收盘 bar，会话继续运行；请检查 sessions/trading_calendar 配置，"
                "或行情网关的 configure_session_clamp 实现",
                exc,
                extra=self._runner_log_extra(phase="gateway"),
            )
            return
        self.engine.set_calendar_override_callback(self._on_calendar_overrides)

    def _on_calendar_overrides(self, added: Any, removed: Any) -> None:
        """引擎修正缺省日历后, 重建收盘钳制解析器并同步给网关与策略.

        在引擎事件处理线程上被调用(引擎持有 GIL)。基准解析器是开启钳制时构造的
        那个, 叠加引擎累计的 ``added`` / ``removed`` 得到新解析器: 重新交给网关
        钩子, 更新 ``_tick_bar_resolver`` 与各策略的 ``_framework_tick_bar_resolver``
        (策略用它预测 intrabar 临时点的标签)。失败只告警, 会话继续运行。
        """
        base = getattr(self, "_session_clamp_base_resolver", None)
        hook = getattr(self, "_session_clamp_hook", None)
        if base is None or not callable(hook):
            return
        try:
            resolver = base.with_calendar_adjustments(list(added), list(removed))
            hook(resolver, getattr(self, "_session_clamp_grace_ns", 0))
        except Exception as exc:
            logger.warning(
                "日历修正后重建收盘钳制解析器失败（%s），行情网关仍按修正前的日历"
                "分桶；请检查 sessions/trading_calendar 配置或行情网关的"
                "configure_session_clamp 实现",
                exc,
                extra=self._runner_log_extra(phase="gateway"),
            )
            return
        self._tick_bar_resolver = resolver
        for target in getattr(self, "_session_clamp_targets", ()):
            if "_framework_tick_bar_resolver" in getattr(target, "__dict__", {}):
                setattr(target, "_framework_tick_bar_resolver", resolver)

    def _configure_replay_lifecycle(self, bundle: Any) -> bool:
        """Replay 的交易日生命周期按回测语义, 返回数据结束时是否等末日结算.

        - 锚定首个回放事件(``first_event_ns() - 1``): 引擎按它所属交易日排程,
          该日盘前/开始交易在首个事件之前触发; 墙钟当日不排。
        - 最后事件已到其交易日收盘时, 引擎在最后事件后等该日收盘定时器结算、
          派发 on_after_trading 再自行结束会话(返回 ``True``, 有界计数不再在
          最后事件后中断); 否则末日不结算(同回测数据在盘中结束)。

        真实行情源不调用, 生命周期仍按墙钟。引擎或网关缺对应接口(替身)时跳过。
        """
        if not self._is_replay_market():
            return False
        gateway = bundle.market_gateway
        first_event_ns = getattr(gateway, "first_event_ns", None)
        last_event_ns = getattr(gateway, "last_event_ns", None)
        if not callable(first_event_ns) or not callable(last_event_ns):
            return False
        first = first_event_ns()
        last = last_event_ns()
        if first is not None and int(first) - 1 >= time.time_ns():
            # 引擎按 min(墙钟, 锚点) 排程: 锚点晚于墙钟时退回墙钟排程(已知限制),
            # 末日收盘定时器在未来、会话内到不了, 不设收尾以免空等。
            logger.warning(
                "replay 首个事件晚于当前时刻（回放的是未来时间的数据），交易日生命周期"
                "退回按墙钟排程，盘前/开始交易/日终结算与同数据回测不一致，数据结束时"
                "也不等待末日结算；如需与回测一致，请回放早于当前时刻的数据",
                extra=self._runner_log_extra(phase="gateway"),
            )
            return False
        if first is not None:
            self.engine._set_live_lifecycle_anchor(int(first) - 1)
        if last is not None:
            return bool(self.engine._set_live_replay_end(int(last)))
        return False

    def _await_replay_pushed(self, bundle: Any) -> None:
        """replay: engine.run() 之前等推送线程把事件全部推入 feed.

        replay 的生命周期定时器落在历史时刻, 按墙钟恒已到期; feed 暂空时引擎会
        先触发它们(末日收盘结算可能跑到当日行情之前)。推送是内存操作, 正常很快;
        超时只告警(会话照常开始, 生命周期可能与回测不一致)。
        """
        if not self._is_replay_market():
            return
        wait = getattr(bundle.market_gateway, "wait_until_pushed", None)
        if not callable(wait):
            return
        if not wait(_REPLAY_PUSH_WAIT_SECONDS):
            logger.warning(
                "replay 推送线程 %s 秒内未把行情全部推入，会话照常开始；"
                "交易日生命周期（盘前/日终结算）可能早于对应行情触发。"
                "请减少单次回放的数据量",
                _REPLAY_PUSH_WAIT_SECONDS,
                extra=self._runner_log_extra(phase="gateway"),
            )
