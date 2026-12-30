"""券商扩展通道：网关可选方法、执行后端委托与策略公开 API."""

from typing import Any

import pytest
from akquant.execution.sim import SimExecution
from akquant.gateway.broker_execution import BrokerExecution
from akquant.gateway.trader_base import TraderGatewayBase
from akquant.strategy import trading_api as api


class _GatewayWithExtension(TraderGatewayBase):
    """声明了 business 扩展的网关."""

    def __init__(self) -> None:
        super().__init__()
        self.service = object()

    def list_broker_extensions(self) -> tuple[str, ...]:
        return ("business",)

    def get_broker_extension(self, name: str) -> Any:
        if name == "business":
            return self.service
        raise KeyError(name)


class _LegacyGateway(TraderGatewayBase):
    """未实现扩展通道的旧式网关."""


class _BareGateway:
    """未继承 TraderGatewayBase 的极简网关."""


def _broker_exec(gateway: Any) -> BrokerExecution:
    return BrokerExecution(object(), gateway, None, object())  # type: ignore[arg-type]


class _FakeExec:
    def list_broker_extensions(self) -> tuple[str, ...]:
        return ("business",)

    def get_broker_extension(self, name: str) -> Any:
        return {"name": name}


class _S:
    execution = _FakeExec()
    ctx = None


def test_broker_execution_exposes_declared_extension() -> None:
    """BrokerExecution 把扩展查询委托给网关并返回同一对象."""
    gw = _GatewayWithExtension()
    exec_backend = _broker_exec(gw)
    assert exec_backend.list_broker_extensions() == ("business",)
    assert exec_backend.get_broker_extension("business") is gw.service


def test_broker_execution_unknown_extension_raises_value_error() -> None:
    """名字未声明时抛 ValueError，消息列出可用扩展名."""
    exec_backend = _broker_exec(_GatewayWithExtension())
    with pytest.raises(ValueError, match="business"):
        exec_backend.get_broker_extension("nope")


def test_broker_execution_without_gateway_support() -> None:
    """旧式网关或未实现通道的网关：列表为空，取用报 ValueError."""
    for gw in (_LegacyGateway(), _BareGateway()):
        exec_backend = _broker_exec(gw)
        assert exec_backend.list_broker_extensions() == ()
        with pytest.raises(ValueError, match="nope"):
            exec_backend.get_broker_extension("nope")


def test_broker_execution_handles_gateway_returning_none() -> None:
    """网关声明了扩展但返回 None 时视为不可用."""

    class _NoneGateway(_LegacyGateway):
        def list_broker_extensions(self) -> tuple[str, ...]:
            return ("business",)

        def get_broker_extension(self, name: str) -> Any:
            return None

    with pytest.raises(ValueError, match="business"):
        _broker_exec(_NoneGateway()).get_broker_extension("business")


def test_sim_execution_rejects_broker_extension() -> None:
    """回测/paper 的 SimExecution 不提供券商扩展."""
    sim = SimExecution(_S())
    assert sim.list_broker_extensions() == ()
    with pytest.raises(RuntimeError, match="broker_live"):
        sim.get_broker_extension("business")


def test_trading_api_delegates_broker_extension() -> None:
    """策略公开 API 经 strategy.execution 委托，可被 fake execution 拦截."""
    assert api.list_broker_extensions(_S()) == ("business",)
    assert api.get_broker_extension(_S(), "business") == {"name": "business"}


def test_strategy_class_has_broker_extension_methods() -> None:
    """Strategy 公开方法已挂载."""
    from akquant.strategy import Strategy

    assert hasattr(Strategy, "list_broker_extensions")
    assert hasattr(Strategy, "get_broker_extension")
