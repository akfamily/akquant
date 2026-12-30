"""券商桥接的订单号映射、归属与回报适配 mixin.

从 ``live/_broker_bridge.py`` 拆出, 经 :class:`_BrokerBridgeMixin` 由
:class:`akquant.live.LiveRunner` 继承: client_order_id / broker_order_id /
group_id 互查与终态留档、owner 策略归属、挂载标的与合约元信息查询、
回报进入策略前的 payload 适配。
"""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Any, Dict, Optional

from ..gateway.broker_event_adapter import map_order_snapshot, map_trade
from ..gateway.symbol_match import normalize_symbol_for_match
from ..log import build_log_extra
from ..sessions_config import parse_asset_type_name
from ._broker_bridge_common import _CLOSED_ORDER_ID_LIMIT, logger
from ._payload_utils import is_terminal_status, payload_field, payload_to_dict


class _BrokerOrderMappingMixin:
    """订单号映射、归属绑定与回报适配."""

    if TYPE_CHECKING:
        broker: str
        instruments: Any
        _broker_account_state: Any
        _broker_order_states: dict[str, Any]
        _broker_submit_lock: Any
        _broker_submit_seq: int
        _broker_to_client_order_ids: dict[str, str]
        _broker_to_local_stop_id: dict[str, str]
        _broker_to_strategy_ids: dict[str, str]
        _client_to_broker_order_ids: dict[str, str]
        _client_to_group_ids: dict[str, str]
        _client_to_strategy_ids: dict[str, str]
        _closed_broker_order_ids: set[str]
        _closed_order_id_fifo: deque[str]
        _closed_order_owner_fifo: deque[str]
        _closed_order_owners: dict[str, str]
        _instrument_stats_meta_cache: Optional[Dict[str, tuple[float, str]]]
        _order_requests: dict[str, Any]
        _subscribed_symbols_cache: Optional[set[str]]

    def _update_broker_state(self, event_name: str, payload: Any) -> None:
        if event_name == "order":
            broker_order_id = str(self._payload_field(payload, "broker_order_id"))
            client_order_id = str(self._payload_field(payload, "client_order_id"))
            if not client_order_id and broker_order_id:
                client_order_id = self._resolve_client_order_id(broker_order_id)
            self._sync_order_id_mapping(client_order_id, broker_order_id)
            if broker_order_id:
                self._broker_order_states[broker_order_id] = payload
                status = self._payload_field(payload, "status")
                if self._is_terminal_status(status):
                    self._close_order_mapping(client_order_id, broker_order_id)
        elif event_name == "trade":
            broker_order_id = str(self._payload_field(payload, "broker_order_id"))
            client_order_id = str(self._payload_field(payload, "client_order_id"))
            if not client_order_id and broker_order_id:
                client_order_id = self._resolve_client_order_id(broker_order_id)
            self._sync_order_id_mapping(client_order_id, broker_order_id)
        elif event_name == "execution_report":
            broker_order_id = str(self._payload_field(payload, "broker_order_id"))
            client_order_id = str(self._payload_field(payload, "client_order_id"))
            self._sync_order_id_mapping(client_order_id, broker_order_id)
            status = self._payload_field(payload, "status")
            if self._is_terminal_status(status):
                self._close_order_mapping(client_order_id, broker_order_id)
        elif event_name == "account":
            self._broker_account_state = payload

    def _subscribed_symbol_set(self) -> set[str]:
        """本会话挂载标的的归一化集合(惰性构建并缓存).

        数据源是 ``self.instruments``, 与网关订阅集同源(``symbols`` 就是从它
        派生的), 保证过滤口径与订阅口径一致。``run_live`` 只要求
        ``instruments`` 非 ``None``(见 ``_facade.py:181-182``), ``[]`` 能合法
        通过校验, 因此空集合是可能出现的边界而非纯异常路径; 首次构建出空
        集合时打一条 WARNING, 否则标的过滤会悄悄退化成"全放行"却无人知晓。

        用 ``getattr`` 兜底缺失属性: 部分测试用
        ``LiveRunner.__new__(LiveRunner)`` + ``_init_broker_bridge_state()``
        绕开 ``__init__`` 直接构造替身, ``instruments`` / 缓存字段不存在;
        按裁决三"无访问器场景一律放行", 缺失时当空集处理。

        :return: 归一化后的标的集合。
        """
        cached = getattr(self, "_subscribed_symbols_cache", None)
        if cached is None:
            cached = {
                normalize_symbol_for_match(getattr(inst, "symbol", ""))
                for inst in (getattr(self, "instruments", None) or [])
            }
            cached.discard("")
            if not cached:
                logger.warning(
                    "Subscribed symbol set is empty; broker event symbol "
                    "filter has no effect (everything will pass through)",
                    extra=build_log_extra(phase="gateway"),
                )
            self._subscribed_symbols_cache = cached
        return cached

    def _is_known_broker_order(
        self, broker_order_id: str, client_order_id: str
    ) -> bool:
        """判断委托是否为本会话已知(已建立 id 映射)的订单.

        ``order_submitter.py`` 报单成功即调用 ``_sync_order_id_mapping`` 建立
        broker_order_id/client_order_id 互查映射; 命中即视为"这是我自己报出
        的单", 不论其标的是否落在 ``instruments`` 挂载集合内——外部信号源经
        ``BrokerOrderSink`` 直调 ``submitter.submit_order`` 天然会报出挂载
        集合之外的标的(不经引擎合约登记表), 见 ``signal/sinks.py:69``。
        跨会话恢复的老挂单不在映射表里, 交给标的判据兜底, 行为不变。

        委托进终态后 ``_close_order_mapping`` 会把这两张活跃映射表 pop 掉,
        因此这里再兜底查 ``_closed_broker_order_ids``("最近的终态单"记录,
        由 ``_CLOSED_ORDER_ID_LIMIT`` 按插入序有界淘汰, **不是永久保留**)
        —— 否则终态委托之后到达的同一 ``broker_order_id`` 的成交/执行回报会
        因为查不到活跃映射而被误判成外来标的丢弃。上限只需覆盖"终态之后还会
        收到多久后续回报"的时间窗(内置 broker 成对派发 order 与
        execution_report, 成交回报最多晚几秒), 故淘汰不会影响本兜底的有效性。

        :param broker_order_id: 柜台委托号(可能为空)。
        :param client_order_id: 客户端委托号(可能为空)。
        :return: 是否命中本会话已知订单映射。
        """
        broker_to_client = getattr(self, "_broker_to_client_order_ids", None) or {}
        client_to_broker = getattr(self, "_client_to_broker_order_ids", None) or {}
        closed_broker_order_ids = (
            getattr(self, "_closed_broker_order_ids", None) or set()
        )
        if broker_order_id and broker_order_id in broker_to_client:
            return True
        if client_order_id and client_order_id in client_to_broker:
            return True
        if broker_order_id and broker_order_id in closed_broker_order_ids:
            return True
        return False

    def _has_bound_order_owner(
        self, broker_order_id: str, client_order_id: str
    ) -> bool:
        """委托是否由本会话报出: 下单时经 ``_bind_order_owner`` 绑定过归属策略.

        交易统计的归属判据(spec 5.5 第 2 条)。与 ``_resolve_owner_strategy_id``
        查同几张表, 但不落 ``"_default"`` 兜底——兜底值分不清"单策略会话的单"
        和"外来单"。也不能用 ``_is_known_broker_order``: 它查的 id 映射表会被
        ``_update_broker_state`` 对任何放行的回报写入(含同标的的前端手动单)。

        :param broker_order_id: 柜台委托号(可能为空)。
        :param client_order_id: 客户端委托号(可能为空)。
        :return: 活动归属表或终态归属留档中有记录时 True。
        """
        client_owners = getattr(self, "_client_to_strategy_ids", None) or {}
        broker_owners = getattr(self, "_broker_to_strategy_ids", None) or {}
        closed = getattr(self, "_closed_order_owners", None) or {}
        if client_order_id and (
            client_order_id in client_owners or f"c:{client_order_id}" in closed
        ):
            return True
        if broker_order_id and (
            broker_order_id in broker_owners or f"b:{broker_order_id}" in closed
        ):
            return True
        return False

    def _instrument_stats_meta(self) -> Dict[str, tuple[float, str]]:
        """{归一化标的: (合约乘数, 资产类型名)}, 取自 ``instruments``(惰性缓存)."""
        cached: Optional[Dict[str, tuple[float, str]]] = getattr(
            self, "_instrument_stats_meta_cache", None
        )
        if cached is not None:
            return cached
        cached = {}
        for inst in getattr(self, "instruments", None) or []:
            symbol = normalize_symbol_for_match(getattr(inst, "symbol", ""))
            if not symbol:
                continue
            try:
                asset = str(parse_asset_type_name(inst.asset_type))
            except ValueError:
                asset = ""  # 统计不认识的类型(如 Crypto)按"未知"处理
            cached[symbol] = (float(inst.multiplier), asset)
        self._instrument_stats_meta_cache = cached
        return cached

    def _instrument_multiplier(self, symbol: str) -> Optional[float]:
        """标的的合约乘数; 不在 ``instruments`` 中时返回 None(统计按 1 计并告警)."""
        meta = self._instrument_stats_meta().get(normalize_symbol_for_match(symbol))
        return meta[0] if meta is not None else None

    def _instrument_asset_type(self, symbol: str) -> str:
        """标的的资产类型名; 不在 ``instruments`` 中时返回空串(类型未知).

        未知类型时统计器先认成交的明确开平标志, ``auto`` 才按现货处理,
        见 ``BrokerTradeStats._truncate_excess_close``。
        """
        meta = self._instrument_stats_meta().get(normalize_symbol_for_match(symbol))
        return meta[1] if meta is not None else ""

    def _make_event_key(self, event_name: str, payload: Any) -> str:
        if event_name == "trade":
            trade_id = str(self._payload_field(payload, "trade_id"))
            if trade_id:
                return f"trade:{trade_id}"
        if event_name == "order":
            broker_order_id = str(self._payload_field(payload, "broker_order_id"))
            status = str(self._payload_field(payload, "status"))
            filled_quantity = str(self._payload_field(payload, "filled_quantity"))
            # 刻意不含 timestamp_ns: 含它则每次重推键都变、批内去重也失效。
            # 跨轮去重由 BrokerEventBridge._seen_order_states 承担。
            return f"order:{broker_order_id}:{status}:{filled_quantity}"
        if event_name == "execution_report":
            broker_order_id = str(self._payload_field(payload, "broker_order_id"))
            status = str(self._payload_field(payload, "status"))
            filled_quantity = str(self._payload_field(payload, "filled_quantity"))
            # 与 order 键对称补回 filled_quantity: UnifiedExecutionReport 没有
            # 单独的本次成交量字段, 缺它同批内两条 status 相同但成交量不同的
            # 执行回报(连续部分成交)会被误判批内重复丢弃第二条。
            return f"execution_report:{broker_order_id}:{status}:{filled_quantity}"
        if event_name == "account":
            account_id = str(self._payload_field(payload, "account_id"))
            timestamp_ns = str(self._payload_field(payload, "timestamp_ns"))
            return f"account:{account_id}:{timestamp_ns}"
        return f"{event_name}:{id(payload)}"

    def _payload_field(self, payload: Any, field: str) -> Any:
        return payload_field(payload, field)

    def _broker_name_for_cid(self) -> str:
        """``client_order_id``/``own_session_prefix`` 共用的 broker 名读法.

        两处必须完全一致: 若各自读法不同(比如一处用 ``self.broker``、另一处
        用 ``getattr(self, "broker", "") or ""``), 当 ``broker`` 恰好是
        ``None`` 时会生成互不匹配的前缀与 id——本会话自己下的单会被自己的
        第 2 层严格判据当成"别的任务"拒收, 是最坏情况(参见 review C 系列
        Minor #1)。
        """
        return getattr(self, "broker", "") or ""

    def _next_client_order_id(self) -> str:
        """生成 client_order_id: ``{broker}-{会话标记}-{运行盐}{会话内序号}``.

        序号是实例字段, 每次 run_live 从 0 起。若只用"标记+序号"而不带运行盐
        (即 ``{broker}-{tag}-{seq}``), 在 ``session_tag`` 被固定传入(而非随机
        uuid)的场景下, 重启后第一笔单又会生成与上一轮完全相同的
        ``{broker}-{tag}-1``: 一是会与柜台里同名的历史委托撞号——把
        client_order_id 当幂等键的柜台直接拒单(实测中间件返回 409
        Conflict); 二是若上一轮该 id 仍在 `_client_to_broker_order_ids`
        里指向一笔非终态挂单, `can_submit_client_order` 会判定为重复而在本
        地就拒绝提交, 根本到不了柜台。

        修法是序号段(而非前缀段)拼入每次 run_live 独立生成的 4 位随机盐
        (``_broker_run_salt``): 前缀 ``{broker}-{tag}-`` 保持稳定, 供第 1/2
        层会话判据识别; 序号段整体因为带了盐而每次运行必然不同, 恢复跨
        重启唯一性; 同时前缀不变意味着重启后仍能通过旧 client_order_id 的
        前缀认出历史挂单属于本任务——三者(前缀识别、去重、跨重启唯一)
        并存, 不再互斥。
        """
        with self._broker_submit_lock:
            self._broker_submit_seq += 1
            tag = getattr(self, "_broker_session_tag", "") or "nosess"
            salt = getattr(self, "_broker_run_salt", "") or ""
            return (
                f"{self._broker_name_for_cid()}-{tag}-{salt}{self._broker_submit_seq}"
            )

    def _sync_order_id_mapping(
        self,
        client_order_id: str,
        broker_order_id: str,
    ) -> None:
        if client_order_id and broker_order_id:
            self._client_to_broker_order_ids[client_order_id] = broker_order_id
            self._broker_to_client_order_ids[broker_order_id] = client_order_id

    def _sync_group_mapping(self, client_order_id: str, group_id: str) -> None:
        if client_order_id and group_id:
            self._client_to_group_ids[client_order_id] = group_id

    def _lookup_group_id(self, payload: Any) -> str:
        cid = str(self._payload_field(payload, "client_order_id") or "").strip()
        if not cid:
            bid = str(self._payload_field(payload, "broker_order_id") or "").strip()
            cid = self._broker_to_client_order_ids.get(bid, "") if bid else ""
        return self._client_to_group_ids.get(cid, cid)

    def _broker_order_ids_for_group(self, group_id: str) -> list[str]:
        gid = str(group_id)
        result: list[str] = []
        # 用 list(...) 对 dict 做一次性快照: list() 构造在 CPython 下是单个
        # C 级原子操作, 中途不会释放 GIL, 因此不会观察到 broker 派发线程
        # (_close_order_mapping) 并发 pop 导致的 "dictionary changed size
        # during iteration"; 直接 for 一个存活的 dict 则会在每次迭代之间让出
        # GIL, 存在竞态崩溃风险。与本文件其余映射表的单操作原子性约定一致,
        # 无需额外加锁。
        for cid, mapped in list(self._client_to_group_ids.items()):
            if mapped != gid:
                continue
            bid = self._client_to_broker_order_ids.get(cid, "")
            if bid:
                result.append(bid)
        # group_id 本身即根 client id: 正常情况下 Task 5 已将根 leg 自身的
        # client_order_id 同步进 _client_to_group_ids, 上面的主循环即可收集到
        # 其 broker id; 这里保留作为防御性兜底 (belt-and-suspenders), 以防
        # 未来同步路径变化导致根 leg 未被计入, 而非当前逻辑所必需。
        root_bid = self._client_to_broker_order_ids.get(gid, "")
        if root_bid and root_bid not in result:
            result.insert(0, root_bid)
        return result

    def _bind_order_owner(
        self, client_order_id: str, broker_order_id: str, owner_strategy_id: str
    ) -> None:
        if client_order_id:
            self._client_to_strategy_ids[client_order_id] = owner_strategy_id
        if broker_order_id:
            self._broker_to_strategy_ids[broker_order_id] = owner_strategy_id

    def _resolve_owner_strategy_id(self, payload: Any) -> str:
        owner_strategy_id = str(
            self._payload_field(payload, "owner_strategy_id")
        ).strip()
        if owner_strategy_id:
            return owner_strategy_id
        broker_order_id = str(self._payload_field(payload, "broker_order_id")).strip()
        client_order_id = str(self._payload_field(payload, "client_order_id")).strip()
        if not client_order_id and broker_order_id:
            client_order_id = self._resolve_client_order_id(broker_order_id)
        if client_order_id:
            mapped = self._client_to_strategy_ids.get(client_order_id, "").strip()
            if mapped:
                return mapped
        if broker_order_id:
            mapped = self._broker_to_strategy_ids.get(broker_order_id, "").strip()
            if mapped:
                return mapped
        # 活动表查不到时查已终结订单: 终态回报之后到达的执行回报/成交。
        # getattr 兜底: 部分测试替身绕开 _init_broker_bridge_state。
        closed = getattr(self, "_closed_order_owners", None) or {}
        for key in (f"c:{client_order_id}", f"b:{broker_order_id}"):
            mapped = closed.get(key, "") if key[2:] else ""
            if mapped:
                return mapped
        return "_default"

    def _remember_closed_order_owner(
        self, client_order_id: str, broker_order_id: str, owner_strategy_id: str
    ) -> None:
        """终态清表前把订单归属移入有界留档, 供迟到回报路由(见上)."""
        if not owner_strategy_id:
            return
        for key in (f"c:{client_order_id}", f"b:{broker_order_id}"):
            if not key[2:]:
                continue
            if key not in self._closed_order_owners:
                self._closed_order_owner_fifo.append(key)
            self._closed_order_owners[key] = owner_strategy_id
        while len(self._closed_order_owner_fifo) > 2 * _CLOSED_ORDER_ID_LIMIT:
            stale = self._closed_order_owner_fifo.popleft()
            self._closed_order_owners.pop(stale, None)

    def _payload_to_dict(self, payload: Any) -> Dict[str, Any]:
        return payload_to_dict(payload)

    def _resolve_client_order_id(self, broker_order_id: str) -> str:
        return self._broker_to_client_order_ids.get(broker_order_id, "")

    def _resolve_broker_order_id(self, client_order_id: str) -> str:
        return self._client_to_broker_order_ids.get(client_order_id, "")

    def _close_order_mapping(self, client_order_id: str, broker_order_id: str) -> None:
        owner = (
            self._client_to_strategy_ids.get(client_order_id, "")
            if client_order_id
            else ""
        ) or (
            self._broker_to_strategy_ids.get(broker_order_id, "")
            if broker_order_id
            else ""
        )
        if owner and hasattr(self, "_closed_order_owners"):
            self._remember_closed_order_owner(client_order_id, broker_order_id, owner)
        if client_order_id:
            self._client_to_broker_order_ids.pop(client_order_id, None)
            self._client_to_strategy_ids.pop(client_order_id, None)
            self._order_requests.pop(str(client_order_id), None)
            # 注意: 不弹出 _client_to_group_ids —— 乱序到达的末笔成交仍需据此
            # 解析 group_id; 条目极小且随会话生命周期存在, 保留以保证 group
            # 关联正确 (见 #317 反手 open 腿)。
        if broker_order_id:
            self._broker_to_client_order_ids.pop(broker_order_id, None)
            self._broker_to_strategy_ids.pop(broker_order_id, None)
            if broker_order_id not in self._closed_broker_order_ids:
                self._closed_broker_order_ids.add(broker_order_id)
                self._closed_order_id_fifo.append(broker_order_id)
                while len(self._closed_order_id_fifo) > _CLOSED_ORDER_ID_LIMIT:
                    stale = self._closed_order_id_fifo.popleft()
                    self._closed_broker_order_ids.discard(stale)
            self._broker_to_local_stop_id.pop(str(broker_order_id), None)

    def _record_order_request(self, client_order_id: str, request: Any) -> None:
        self._order_requests[str(client_order_id)] = request

    def _lookup_order_request(self, payload: Any) -> Any:
        cid = self._payload_field(payload, "client_order_id")
        if not cid:
            bid = self._payload_field(payload, "broker_order_id")
            cid = self._broker_to_client_order_ids.get(str(bid)) if bid else None
        return self._order_requests.get(str(cid)) if cid else None

    def _record_stop_remap(self, local_id: str, broker_order_id: str) -> None:
        self._broker_to_local_stop_id[str(broker_order_id)] = str(local_id)

    def _lookup_stop_local_id(self, payload: Any) -> Any:
        bid = self._payload_field(payload, "broker_order_id")
        return self._broker_to_local_stop_id.get(str(bid)) if bid else None

    def _adapt_strategy_payload(self, event_name: str, payload: Any) -> Any:
        if event_name == "order":
            return map_order_snapshot(
                payload,
                request=self._lookup_order_request(payload),
                owner_strategy_id=self._resolve_owner_strategy_id(payload),
                local_id=self._lookup_stop_local_id(payload),
                group_id=self._lookup_group_id(payload),
            )
        if event_name == "trade":
            return map_trade(
                payload,
                request=self._lookup_order_request(payload),
                owner_strategy_id=self._resolve_owner_strategy_id(payload),
                local_id=self._lookup_stop_local_id(payload),
                group_id=self._lookup_group_id(payload),
            )
        return payload

    def _is_terminal_status(self, status: Any) -> bool:
        return is_terminal_status(status)

    def can_submit_client_order(self, client_order_id: str) -> bool:
        """Check whether a client order id can be submitted again."""
        broker_order_id = self._resolve_broker_order_id(client_order_id)
        if not broker_order_id:
            return True
        if broker_order_id in self._closed_broker_order_ids:
            return True
        snapshot = self._broker_order_states.get(broker_order_id)
        if snapshot is None:
            return False
        status = self._payload_field(snapshot, "status")
        return self._is_terminal_status(status)
