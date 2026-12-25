"""回测入口的 symbols 归一化与策略参数拆分辅助.

从 :mod:`akquant.backtest.engine` 抽出的纯函数：normalize/resolve symbols、合并
标的订阅白名单、按 ``__param_model__`` 字段拆分策略参数并拒绝无法识别的参数。
``engine`` 继续以原名导出这些符号，外部导入与行为不变。
"""

from typing import Any, Callable, Dict, List, Sequence, Tuple, Type, Union, cast

from ..akquant import Bar
from ..strategy import Strategy
from ..strategy import _legacy_init_arg_names as _legacy_init_arg_names_impl


def _normalize_symbols_argument(
    symbols: Union[str, List[str], Tuple[str, ...], set[str]],
    *,
    api_name: str,
) -> List[str]:
    """Normalize symbols input."""
    if isinstance(symbols, str):
        normalized = [symbols]
    elif isinstance(symbols, (list, tuple, set)):
        normalized = [str(item) for item in symbols]
    else:
        raise TypeError("symbols must be str, list, tuple, or set")

    cleaned: List[str] = []
    seen: set[str] = set()
    for item in normalized:
        value = str(item).strip()
        if not value:
            raise ValueError("symbols cannot contain empty values")
        if value in seen:
            continue
        seen.add(value)
        cleaned.append(value)

    # 传空集合(cleaned 为空)时不在此处报错: 调用方 _resolve_effective_symbols
    # 紧接着会用 api_name 拼出更具体的中文报错(说明后果与两条可选修法), 这里
    # 若先行抛出英文短消息("symbols cannot be empty"), 会让那条更有用的报错
    # 永远拿不到执行机会(死代码)。空字符串等"非空集合但含空值"的情形仍在上面
    # 的循环内单独报错, 不受此影响。
    return cleaned


def _resolve_effective_symbols(
    *,
    symbols: Union[str, List[str], Tuple[str, ...], set[str], None],
    kwargs: Dict[str, Any],
    api_name: str,
) -> Tuple[Union[str, List[str], Tuple[str, ...], set[str]], List[str], bool]:
    """解析 symbols 参数.

    第三个返回值 `symbols_explicit` 表示用户是否**显式**传入了 `symbols`。
    过滤只在显式传入时启用 —— 注意本函数在未传时会填入默认值
    `"BENCHMARK"`, 若照它字面去过滤会把所有真实数据都滤掉。
    """
    if "symbol" in kwargs:
        raise ValueError(
            f"{api_name} no longer accepts `symbol`; please use `symbols` only"
        )

    if symbols is None and "symbols" in kwargs:
        symbols = cast(
            Union[str, List[str], Tuple[str, ...], set[str]],
            kwargs.pop("symbols"),
        )
    elif "symbols" in kwargs:
        kwargs.pop("symbols")
    symbols_explicit = symbols is not None
    if symbols is None:
        symbols = "BENCHMARK"
    effective_symbols = _normalize_symbols_argument(
        symbols=symbols,
        api_name=api_name,
    )
    if symbols_explicit and not effective_symbols:
        raise ValueError(
            f"{api_name} 的 symbols 不能为空: 传空集合会得到一个不放行任何标的的"
            "空回测。要跑全部数据请省略 symbols(沿用「数据即订阅」), "
            "要跑指定标的请至少给一个。"
        )
    return symbols, effective_symbols, symbols_explicit


def _merge_symbol_whitelist_sources(
    effective_symbols: List[str],
    config: Any,
    *strategy_instances: Any,
) -> List[str]:
    """合并 effective_symbols、config.instruments、各策略当前的 _subscriptions.

    刻意从**已归一化**的 `effective_symbols`(`List[str]`)出发, 不接受
    `_resolve_effective_symbols` 第一个返回值(原始 `symbols`, 可能是未归一的
    `str`/`tuple`/`set`)——`set("600519")` 会把字符串拆成单字符集合
    `{'6','0','0','5','1','9'}`, 这类误用曾使 subscribe() 白名单校验把
    合法的自身标的都拦下来(见调用点注释)。

    调用时机决定了合并范围: 在 on_start 之前调用只能看到 __init__ 里已完成的
    subscribe; 在 on_start 之后调用能看到 on_start 里新增的 subscribe。两处
    调用都复用这同一份逻辑, 避免分别手写而漂移出不一致的合并顺序。
    """
    merged: List[str] = list(effective_symbols)
    if config and getattr(config, "instruments", None):
        for s in config.instruments:
            if s not in merged:
                merged.append(s)
    for strategy_instance in strategy_instances:
        if hasattr(strategy_instance, "_subscriptions"):
            for s in strategy_instance._subscriptions:
                if s not in merged:
                    merged.append(s)
    return merged


def _strategy_param_field_names(
    strategy_input: Union[Type[Strategy], Strategy, Callable[[Any, Bar], None], None],
) -> set[str]:
    """Return the declared __param_model__ field names for a Strategy subclass.

    任一 Strategy 子类都由 __init_subclass__/基类保证 __param_model__ 恒存在, 故
    返回空集只意味着**该策略没有声明任何内联参数字段**(通常是仍在用已废弃的构造
    函数签名写法), 不是「豁免校验」的信号——调用方应据此拒绝其全部 kwargs。
    """
    if isinstance(strategy_input, type) and issubclass(strategy_input, Strategy):
        return set(strategy_input.__param_model__.model_fields)
    return set()


def _strategy_own_init_arg_names(
    strategy_input: Union[Type[Strategy], Strategy, Callable[[Any, Bar], None], None],
) -> List[str]:
    """Return the named args of a Strategy subclass's own ``__init__``, if any.

    只看该类自身命名空间里的 ``__init__``(不含继承而来的), 与
    ``strategy.py`` 的 ``__init_subclass__`` 告警判据保持一致口径; 用于把
    "该 key 是否出现在 __init__ 签名里但未迁移为内联字段"这一判断结果传给
    ``unknown_param_message``——``params.py`` 不能反向导入 ``strategy.py``
    (会成环), 故由本模块算好后传参。
    """
    if not (isinstance(strategy_input, type) and issubclass(strategy_input, Strategy)):
        return []
    own_init = vars(strategy_input).get("__init__")
    if own_init is None:
        return []
    return _legacy_init_arg_names_impl(own_init)


def _accepts_strategy_kwarg(
    strategy_input: Union[Type[Strategy], Strategy, Callable[[Any, Bar], None], None],
    kwarg_name: str,
) -> bool:
    """Return whether the strategy declares this kwarg as a __param_model__ field."""
    return kwarg_name in _strategy_param_field_names(strategy_input)


#: ``run_backtest`` 经 ``**kwargs`` 读取的引擎参数(签名里没有单列的那些)。这些键
#: 归引擎, 不是策略参数: 既不当成"未知策略参数"报错, 也不注入策略(策略自己声明了
#: 同名参数字段时除外)。新增一个经 ``kwargs`` 读取的引擎参数时要同步登记到这里。
_ENGINE_KWARG_NAMES = frozenset(
    {
        "instruments",
        "stamp_tax_schedule",
        "zero_volume_orders",
        "asset_type",
        "multiplier",
        "margin_ratio",
        "tick_size",
        "option_type",
        "option_margin_model",
        "strike_price",
        "expiry_date",
        "implied_volatility",
        "reference_volatility",
        "settlement_type",
        "settlement_price",
        "fund_commission",
        "fund_transfer_fee",
        "fund_min_commission",
    }
)

#: 常被误当成 ``run_backtest`` 直接参数的名字 -> 正确的传法。
_MISPLACED_KWARG_HINTS = {
    "instruments_config": (
        "instruments_config 不是 run_backtest 的直接参数, 请放进 "
        "BacktestConfig(instruments_config=...) 后经 config= 传入"
    ),
}


def _misplaced_kwarg_hint(keys: Sequence[str]) -> str:
    """给出误传参数的正确传法(没有对应提示时返回空串)."""
    hints = [_MISPLACED_KWARG_HINTS[k] for k in keys if k in _MISPLACED_KWARG_HINTS]
    return "; " + "; ".join(hints) if hints else ""


def _split_strategy_kwargs(
    strategy_input: Union[Type[Strategy], Strategy, Callable[[Any, Bar], None], None],
    strategy_kwargs: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[str]]:
    """把 kwargs 拆成"策略接受的"与"无法识别的"两部分.

    引擎参数(:data:`_ENGINE_KWARG_NAMES`)两边都不进, 除非策略类自己声明了同名
    参数字段。策略类按 ``__param_model__`` 字段判断; 策略实例与函数式策略不再接受
    外部参数, 剩下的键全部算无法识别。
    """
    if not isinstance(strategy_input, type) or not issubclass(strategy_input, Strategy):
        unknown = sorted(k for k in strategy_kwargs if k not in _ENGINE_KWARG_NAMES)
        return {}, unknown
    field_names = _strategy_param_field_names(strategy_input)
    accepted = {k: v for k, v in strategy_kwargs.items() if k in field_names}
    unknown = sorted(
        k
        for k in strategy_kwargs
        if k not in field_names and k not in _ENGINE_KWARG_NAMES
    )
    return accepted, unknown


def _reject_unusable_kwargs(
    strategy: Any,
    strategy_kwargs: Dict[str, Any],
    strict_strategy_params: bool,
    logger: Any,
) -> None:
    """策略实例或函数式策略收到用不上的参数时报错(非严格模式下告警).

    这两种写法没有"构造策略"这一步, 多余的参数既不是引擎参数也注入不了策略,
    过去被静默丢弃: 参数名拼错、或把只能经 ``config`` 传入的配置直接传进来时,
    回测照常跑完但配置没有生效。
    """
    _, unknown_keys = _split_strategy_kwargs(strategy, strategy_kwargs)
    if not unknown_keys:
        return
    if isinstance(strategy, Strategy):
        kind = "策略实例"
        how = "策略参数请在构造实例时给出, 或改传策略类"
    else:
        kind = "函数式策略"
        how = "要交给策略的值请放进 context={...}"
    message = (
        f"Unknown run_backtest argument(s): {', '.join(unknown_keys)}. 传入的是"
        f"{kind}, 这些参数既不是引擎参数, 也无法作为策略参数注入; 请检查参数名"
        f"拼写, {how}{_misplaced_kwarg_hint(unknown_keys)}"
    )
    if strict_strategy_params:
        raise TypeError(message)
    logger.warning("%s (已忽略这些参数)", message)
