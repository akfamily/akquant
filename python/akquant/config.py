import functools
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    List,
    Literal,
    Optional,
    Tuple,
    TypeVar,
    Union,
    cast,
)

from .rules.market import normalize_board
from .rules.resolver import validate_price_limit_pct
from .trading_rules import normalize_market, validate_sellable_after_days

"""
AKQuant Configuration System.

This module defines the configuration hierarchy for backtests.
It provides a structured way to define simulation parameters, asset properties,
execution rules, and risk constraints.

**Configuration Hierarchy:**

1.  **BacktestConfig** (Top Level): Defines the **Simulation Scenario**.
    *   **"When?"**: `start_time`, `end_time`
    *   **"What assets?"**: `instruments`, `instruments_config`
    *   **"How?"**: `strategy_config` (Strategy & Account settings)
    *   **"Analysis?"**: `bootstrap_samples`, `analysis_config`

2.  **InstrumentConfig** (Asset Level): Defines **Asset Properties**.
    *   **"What is it?"**: `symbol`, `asset_type`, `multiplier`
    *   **"How much leverage?"**: `margin_ratio`
    *   **"What costs?"**: `commission_rate` (overrides global), `slippage`

3.  **StrategyConfig** (Account Level): Defines **Account & Execution**.
    *   **"How much money?"**: `initial_cash`
    *   **"How to execute?"**: `slippage`, `volume_limit_pct`
    *   **"What constraints?"**: `max_long_positions`, `risk`

4.  **RiskConfig** (Risk Level): Defines **Safety Constraints**.
    *   **"How large?"**: `max_position_pct`, `max_order_size`
    *   **"When to stop?"**: `max_account_drawdown`, `stop_loss_threshold`
    *   **"What is forbidden?"**: `restricted_list`

**Usage Example:**

```python
# 1. Define Risk Rules
risk = RiskConfig(max_position_pct=0.1, stop_loss_threshold=0.8)

# 2. Configure Strategy & Account
strategy_conf = StrategyConfig(
    initial_cash=1_000_000,
    commission_rate=0.0003,
    slippage={"type": "percent", "value": 0.0002},  # 2 bps
    risk=risk
)

# 3. Configure Specific Instruments (Optional)
rb_conf = InstrumentConfig(symbol="RB", asset_type="FUTURES", multiplier=10)

# 4. Create Backtest Configuration
config = BacktestConfig(
    start_time="2023-01-01",
    end_time="2023-12-31",
    strategy_config=strategy_conf,
    instruments=["AAPL", "GOOG"],
    instruments_config={"RB": rb_conf}
)
```
"""


InstrumentSettlementType = Literal["cash", "settlement_price", "force_close"]
InstrumentAssetType = Literal["STOCK", "FUTURES", "FUND", "OPTION"]
InstrumentProductPreset = Literal["ETF_OPTION", "CONVERTIBLE_BOND"]
InstrumentOptionType = Literal["CALL", "PUT"]
InstrumentOptionMarginModel = Literal[
    "RATIO",
    "CHINA_SINGLE_LEG",
    "US_BROKER_SINGLE_LEG",
    "US_BROKER_SINGLE_LEG_VOL_ADJUSTED",
]


def bare_slippage_error(scope: str, value: Any) -> TypeError:
    """Build the TypeError raised when slippage is given as a bare number."""
    return TypeError(
        f"{scope} slippage must be an explicit policy dict, got bare number "
        f"{value!r}. Use {{'type': 'percent', 'value': {value!r}}} or "
        "{'type': 'fixed', 'value': ...}; to disable slippage (including "
        "overriding a broker_profile template), pass {'type': 'zero'}. "
        "Omitting it or passing None means no override: the broker_profile "
        "template's slippage applies if one is set, otherwise no slippage."
    )


class InstrumentAssetTypeEnum(str, Enum):
    """Instrument asset type enum."""

    STOCK = "STOCK"
    FUTURES = "FUTURES"
    FUND = "FUND"
    OPTION = "OPTION"


class InstrumentOptionTypeEnum(str, Enum):
    """Instrument option type enum."""

    CALL = "CALL"
    PUT = "PUT"


class InstrumentSettlementTypeEnum(str, Enum):
    """Instrument settlement type enum."""

    CASH = "cash"
    SETTLEMENT_PRICE = "settlement_price"
    FORCE_CLOSE = "force_close"


class InstrumentOptionMarginModelEnum(str, Enum):
    """Instrument option margin model enum."""

    RATIO = "RATIO"
    CHINA_SINGLE_LEG = "CHINA_SINGLE_LEG"
    US_BROKER_SINGLE_LEG = "US_BROKER_SINGLE_LEG"
    US_BROKER_SINGLE_LEG_VOL_ADJUSTED = "US_BROKER_SINGLE_LEG_VOL_ADJUSTED"


InstrumentAssetTypeInput = Union[
    InstrumentAssetType, InstrumentAssetTypeEnum, InstrumentProductPreset
]
InstrumentOptionTypeInput = Union[InstrumentOptionType, InstrumentOptionTypeEnum]
InstrumentOptionMarginModelInput = Union[
    InstrumentOptionMarginModel, InstrumentOptionMarginModelEnum
]
InstrumentSettlementTypeInput = Union[
    InstrumentSettlementType, InstrumentSettlementTypeEnum
]

# 品种预设: asset_type 写预设名时, 展开成底层资产类型并补上该品种的缺省规则。
# 用户显式传入的字段一律优先。Rust 侧只认底层类型。
_PRODUCT_PRESETS: Dict[str, Dict[str, Any]] = {
    # 沪深 ETF 期权: 合约单位 10000, 最小变动 0.0001, T+0, 中国单腿保证金
    "ETF_OPTION": {
        "asset_type": "OPTION",
        "multiplier": 10000.0,
        "tick_size": 0.0001,
        "lot_size": 1,
        "sellable_after_days": 0,
        "option_margin_model": "CHINA_SINGLE_LEG",
    },
    # 沪深可转债: 价格按每张(面值 100)计, 1 手 = 10 张, 最小变动 0.001, T+0
    "CONVERTIBLE_BOND": {
        "asset_type": "FUND",
        "multiplier": 1.0,
        "tick_size": 0.001,
        "lot_size": 10,
        "sellable_after_days": 0,
    },
    # 股票型 ETF / LOF: 1 手 = 100 份, 最小变动 0.001, T+1
    "STOCK_ETF": {
        "asset_type": "FUND",
        "multiplier": 1.0,
        "tick_size": 0.001,
        "lot_size": 100,
        "sellable_after_days": 1,
    },
    # 债券 ETF / 黄金 ETF / 跨境 ETF / 货币 ETF: 1 手 = 100 份, 最小变动 0.001, T+0
    "BOND_ETF": {
        "asset_type": "FUND",
        "multiplier": 1.0,
        "tick_size": 0.001,
        "lot_size": 100,
        "sellable_after_days": 0,
    },
    "GOLD_ETF": {
        "asset_type": "FUND",
        "multiplier": 1.0,
        "tick_size": 0.001,
        "lot_size": 100,
        "sellable_after_days": 0,
    },
    "CROSS_BORDER_ETF": {
        "asset_type": "FUND",
        "multiplier": 1.0,
        "tick_size": 0.001,
        "lot_size": 100,
        "sellable_after_days": 0,
    },
    "MONEY_ETF": {
        "asset_type": "FUND",
        "multiplier": 1.0,
        "tick_size": 0.001,
        "lot_size": 100,
        "sellable_after_days": 0,
    },
}


@dataclass
class InstrumentConfig:
    """
    [Asset Level] Configuration for a specific instrument.

    Defines **Asset Properties**.

    *   **"What is it?"**: `symbol`, `asset_type`, `multiplier`
    *   **"How much leverage?"**: `margin_ratio` / `option_margin_model`
    *   **"What costs?"**: `commission_rate` (overrides global), `slippage`

    **Core Properties:**
    :param symbol: Instrument symbol (e.g., "AAPL", "RB2305").
    :param asset_type: Asset type ("STOCK", "FUTURES", "FUND", "OPTION"),
                       or a product preset ("ETF_OPTION", "CONVERTIBLE_BOND")
                       that expands to OPTION / FUND with market defaults.
                       Default "STOCK".
    :param multiplier: Contract multiplier.
                       Default None → 1.0 (or preset value).
    :param margin_ratio: Margin ratio (e.g., 0.1 for 10% margin).
                         主要用于期货/线性资产；期权仅在 `RATIO` 模式下使用。
                         Default None → 1.0 (or preset value).
    :param tick_size: Minimum price movement. Default is asset-type-dependent:
                      0.01 for stocks/others, 0.001 for funds/ETFs
                      (including convertible bonds).
    :param lot_size: Minimum trading unit (round lot). Default None.

    **Cost & Execution Overrides:**
    These fields override the global settings in `StrategyConfig` for
    this specific asset. ChinaMarket 下期权按张计费，不受这四个费用字段影响；
    但显式 `use_china_market=False` 走 SimpleMarket 时，覆盖同样作用于期权。
    `run_from_checkpoint` 续跑时这些覆盖同样生效，`china_options` 配置
    （取自调用方传入的 `config.china_options`）也会下发到续跑段。
    :param commission_rate: Commission rate (e.g., 0.0003).
    :param min_commission: Minimum commission per order.
    :param stamp_tax_rate: Stamp tax rate (sell side only).
    :param transfer_fee_rate: Transfer fee rate.
    :param slippage: Asset-specific slippage policy. 必须显式写为
                     {"type": "percent", "value": 0.0002}、
                     {"type": "fixed", "value": 0.2} 或
                     {"type": "ticks", "value": 1}；不再接受裸数字。

    **Option Specific:**
    :param option_type: "CALL" or "PUT".
    :param strike_price: Strike price.
    :param expiry_date: Expiry date. Supports int (YYYYMMDD), date/datetime.
    :param underlying_symbol: Underlying asset symbol.
    :param option_margin_model: 期权保证金模型，默认 "CHINA_SINGLE_LEG"。
    :param implied_volatility: 当前隐含波动率，用于波动率调整模式。
    :param reference_volatility: 参考波动率，用于波动率调整模式。
    :param settlement_type: Settlement mode for expiry handling.
    :param settlement_price: Settlement price for expiry settlement mode.
    :param sellable_after_days: 买入后需等待的交易日数：0 表示 T+0（当日可卖），
        1 表示 T+1（次日可卖）；只有 STOCK/FUND 支持，期货/期权恒为 T+0。
        不传时沿用运行级默认（`run_backtest(default_sellable_after_days=...)`）；
        未传运行级默认时按市场与资产类别推导：CN 市场的 STOCK/FUND 默认 T+1，
        HK/US/OTHER 及期货/期权默认 T+0。
    :param market: 市场归属（"CN" / "HK" / "US" / "OTHER"）。决定默认交易制度，
        不等同于交易所；不传时按代码后缀（.SH/.SZ/.BJ -> CN，.HK -> HK）推断，
        仍无法判断时再按时区兜底。
    :param board: 板块覆盖（"main" / "star" / "chinext" / "bse" / "fund" /
        "bond" / "other"）；不传时按代码前缀推断。
    :param price_limit_pct: 涨跌幅限制比例覆盖，取值 ``[0, 1)``；``0`` 表示显式
        关闭涨跌停约束，不传时按板块与交易日查规则表。
    """

    symbol: str
    asset_type: InstrumentAssetTypeInput = InstrumentAssetTypeEnum.STOCK
    # None 表示"没传": __post_init__ 按预设或 1.0 填充, 并记入 defaulted_fields。
    # 注解保持 float——__post_init__ 之后恒非 None, 下游不必处理 Optional。
    multiplier: float = None  # type: ignore[assignment]
    margin_ratio: float = None  # type: ignore[assignment]
    tick_size: Optional[float] = None
    lot_size: Optional[int] = None
    # 申报数量规则: 最低买入量与递增单位分离(未设置时回落到 lot_size)。
    min_quantity: Optional[float] = None
    quantity_step: Optional[float] = None

    # Costs & Execution (Asset Specific)
    commission_rate: Optional[float] = None
    min_commission: Optional[float] = None
    stamp_tax_rate: Optional[float] = None
    transfer_fee_rate: Optional[float] = None
    slippage: Optional[Dict[str, Any]] = None

    # Option specific
    option_type: Optional[InstrumentOptionTypeInput] = None
    strike_price: Optional[float] = None
    expiry_date: Optional[Union[int, date, datetime]] = None
    underlying_symbol: Optional[str] = None
    option_margin_model: Optional[InstrumentOptionMarginModelInput] = None
    implied_volatility: Optional[float] = None
    reference_volatility: Optional[float] = None
    settlement_type: Optional[InstrumentSettlementTypeInput] = None
    settlement_price: Optional[float] = None
    sellable_after_days: Optional[int] = None
    market: Optional[str] = None
    board: Optional[str] = None
    price_limit_pct: Optional[float] = None
    static_attrs: Dict[str, Union[str, int, float, bool]] = field(default_factory=dict)
    # 展开前的品种预设名(ETF_OPTION / CONVERTIBLE_BOND), 没用预设时为 None
    product_preset: Optional[str] = field(default=None, init=False)
    # 由缺省值填充(而非用户显式传入)的字段名, 供期货模板等判断"用户没传"
    defaulted_fields: FrozenSet[str] = field(
        default=frozenset(), init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Validate and normalize instrument config."""
        asset_raw = (
            self.asset_type.value
            if isinstance(self.asset_type, Enum)
            else self.asset_type
        )
        asset_name = str(asset_raw).strip().upper()
        preset = _PRODUCT_PRESETS.get(asset_name)
        if preset is not None:
            self.product_preset = asset_name
            asset_name = str(preset["asset_type"])
            for key, value in preset.items():
                if key != "asset_type" and getattr(self, key) is None:
                    setattr(self, key, value)
        self.asset_type = cast(InstrumentAssetType, asset_name)
        if self.asset_type not in {"STOCK", "FUTURES", "FUND", "OPTION"}:
            raise ValueError(f"Unsupported asset_type: {self.asset_type}")
        defaulted: set[str] = set()
        if self.multiplier is None:
            self.multiplier = 1.0
            defaulted.add("multiplier")
        if self.margin_ratio is None:
            self.margin_ratio = 1.0
            defaulted.add("margin_ratio")
        if self.tick_size is None:
            self.tick_size = 0.001 if self.asset_type == "FUND" else 0.01
            defaulted.add("tick_size")
        self.defaulted_fields = frozenset(defaulted)
        if self.option_type is not None:
            option_raw = (
                self.option_type.value
                if isinstance(self.option_type, Enum)
                else self.option_type
            )
            self.option_type = cast(
                InstrumentOptionType, str(option_raw).strip().upper()
            )
            if self.option_type not in {"CALL", "PUT"}:
                raise ValueError(f"Unsupported option_type: {self.option_type}")
        if self.option_margin_model is not None:
            margin_model_raw = (
                self.option_margin_model.value
                if isinstance(self.option_margin_model, Enum)
                else self.option_margin_model
            )
            self.option_margin_model = cast(
                InstrumentOptionMarginModel, str(margin_model_raw).strip().upper()
            )
            if self.option_margin_model not in {
                "RATIO",
                "CHINA_SINGLE_LEG",
                "US_BROKER_SINGLE_LEG",
                "US_BROKER_SINGLE_LEG_VOL_ADJUSTED",
            }:
                raise ValueError(
                    f"Unsupported option_margin_model: {self.option_margin_model}"
                )
        if self.settlement_type is not None:
            settlement_raw = (
                self.settlement_type.value
                if isinstance(self.settlement_type, Enum)
                else self.settlement_type
            )
            self.settlement_type = cast(
                InstrumentSettlementType, str(settlement_raw).strip().lower()
            )
            if self.settlement_type not in {"cash", "settlement_price", "force_close"}:
                raise ValueError(f"Unsupported settlement_type: {self.settlement_type}")
        if self.lot_size is not None and self.lot_size <= 0:
            raise ValueError("lot_size must be > 0")
        if self.min_quantity is not None and self.min_quantity <= 0:
            raise ValueError("min_quantity must be > 0")
        if self.quantity_step is not None and self.quantity_step <= 0:
            raise ValueError("quantity_step must be > 0")
        if self.reference_volatility is not None and self.reference_volatility <= 0:
            raise ValueError("reference_volatility must be > 0")
        self.market = normalize_market(self.market)
        if self.sellable_after_days is not None:
            self.sellable_after_days = validate_sellable_after_days(
                self.asset_type, self.sellable_after_days, symbol=self.symbol
            )
        self.board = normalize_board(self.board)
        if self.price_limit_pct is not None:
            self.price_limit_pct = validate_price_limit_pct(
                self.price_limit_pct, symbol=self.symbol
            )


@dataclass
class ChinaFuturesFeeConfig:
    """中国期货费率配置."""

    symbol_prefix: str
    commission_rate: float

    def __post_init__(self) -> None:
        """Validate and normalize fee config."""
        self.symbol_prefix = self.symbol_prefix.strip().upper()
        if not self.symbol_prefix:
            raise ValueError("symbol_prefix must not be empty")
        if self.commission_rate < 0:
            raise ValueError("commission_rate must be >= 0")


@dataclass
class ChinaFuturesValidationConfig:
    """中国期货校验开关配置."""

    symbol_prefix: str
    enforce_tick_size: Optional[bool] = None
    enforce_lot_size: Optional[bool] = None

    def __post_init__(self) -> None:
        """Validate and normalize validation switch config."""
        self.symbol_prefix = self.symbol_prefix.strip().upper()
        if not self.symbol_prefix:
            raise ValueError("symbol_prefix must not be empty")
        if self.enforce_tick_size is None and self.enforce_lot_size is None:
            raise ValueError(
                "must set enforce_tick_size or enforce_lot_size "
                "in ChinaFuturesValidationConfig"
            )


@dataclass
class ChinaFuturesInstrumentTemplateConfig:
    """中国期货品种模板配置."""

    symbol_prefix: str
    multiplier: Optional[float] = None
    margin_ratio: Optional[float] = None
    tick_size: Optional[float] = None
    lot_size: Optional[float] = None
    commission_rate: Optional[float] = None
    enforce_tick_size: Optional[bool] = None
    enforce_lot_size: Optional[bool] = None

    def __post_init__(self) -> None:
        """Validate and normalize template config."""
        self.symbol_prefix = self.symbol_prefix.strip().upper()
        if not self.symbol_prefix:
            raise ValueError("symbol_prefix must not be empty")
        if self.multiplier is not None and self.multiplier <= 0:
            raise ValueError("multiplier must be > 0")
        if self.margin_ratio is not None and self.margin_ratio <= 0:
            raise ValueError("margin_ratio must be > 0")
        if self.tick_size is not None and self.tick_size <= 0:
            raise ValueError("tick_size must be > 0")
        if self.lot_size is not None and self.lot_size <= 0:
            raise ValueError("lot_size must be > 0")
        if self.commission_rate is not None and self.commission_rate < 0:
            raise ValueError("commission_rate must be >= 0")


_ConfigT = TypeVar("_ConfigT", bound=type)

_SESSION_MIGRATION_HINT = (
    "时段改由 run_backtest(sessions=...) 配置，例如 "
    'sessions={"rb": "CN_FUTURES_NIGHT_23"}（按品种前缀指定时段模板）；'
    '不受时段约束请用 sessions={"default": "ALWAYS_OPEN"}；'
    "期权默认用 CN_OPTION，商品期权未单独配置时跟随其标的期货的时段表"
)


def _reject_removed_fields(
    removed: Dict[str, Callable[[Any], str]],
) -> Callable[[_ConfigT], _ConfigT]:
    """给 dataclass 的 ``__init__`` 加前置拦截：已删除字段给出中文迁移报错.

    :param removed: 字段名到“迁移说明生成函数（入参为传入值）”的映射。
    """

    def decorator(cls: _ConfigT) -> _ConfigT:
        original_init = cls.__init__  # type: ignore[misc]

        @functools.wraps(original_init)
        def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
            for name, hint in removed.items():
                if name in kwargs:
                    raise TypeError(
                        f"{cls.__name__}.{name} 已删除：{hint(kwargs[name])}"
                    )
            original_init(self, *args, **kwargs)

        cls.__init__ = __init__  # type: ignore[misc]
        return cls

    return decorator


def _futures_session_profile_hint(value: Any) -> str:
    template = str(value).strip().upper()
    return (
        f"{_SESSION_MIGRATION_HINT}；原 session_profile 的值对应 "
        f'sessions={{"<品种前缀>": "{template}"}}'
    )


@_reject_removed_fields(
    {
        "enforce_sessions": lambda _v: _SESSION_MIGRATION_HINT,
        "session_profile": _futures_session_profile_hint,
        "sessions": lambda _v: _SESSION_MIGRATION_HINT,
    }
)
@dataclass
class ChinaFuturesConfig:
    """中国期货增强配置."""

    use_china_futures_market: bool = True
    enforce_tick_size: bool = True
    enforce_lot_size: bool = True
    fee_by_symbol_prefix: Optional[List[ChinaFuturesFeeConfig]] = None
    validation_by_symbol_prefix: Optional[List[ChinaFuturesValidationConfig]] = None
    instrument_templates_by_symbol_prefix: Optional[
        List[ChinaFuturesInstrumentTemplateConfig]
    ] = None

    def __post_init__(self) -> None:
        """Validate duplicate prefixes across config lists."""
        if self.fee_by_symbol_prefix:
            seen_fee: Dict[str, int] = {}
            for idx, fee in enumerate(self.fee_by_symbol_prefix):
                if fee.symbol_prefix in seen_fee:
                    prev_idx = seen_fee[fee.symbol_prefix]
                    raise ValueError(
                        "fee_by_symbol_prefix"
                        f"[{idx}] duplicates symbol_prefix '{fee.symbol_prefix}' "
                        f"already used at fee_by_symbol_prefix[{prev_idx}]"
                    )
                seen_fee[fee.symbol_prefix] = idx
        if self.validation_by_symbol_prefix:
            seen_validation: Dict[str, int] = {}
            for idx, rule in enumerate(self.validation_by_symbol_prefix):
                if rule.symbol_prefix in seen_validation:
                    prev_idx = seen_validation[rule.symbol_prefix]
                    raise ValueError(
                        "validation_by_symbol_prefix"
                        f"[{idx}] duplicates symbol_prefix '{rule.symbol_prefix}' "
                        "already used at "
                        f"validation_by_symbol_prefix[{prev_idx}]"
                    )
                seen_validation[rule.symbol_prefix] = idx
        if self.instrument_templates_by_symbol_prefix:
            seen_template: Dict[str, int] = {}
            for idx, template in enumerate(self.instrument_templates_by_symbol_prefix):
                if template.symbol_prefix in seen_template:
                    prev_idx = seen_template[template.symbol_prefix]
                    raise ValueError(
                        "instrument_templates_by_symbol_prefix"
                        f"[{idx}] duplicates symbol_prefix "
                        f"'{template.symbol_prefix}' already used at "
                        f"instrument_templates_by_symbol_prefix[{prev_idx}]"
                    )
                seen_template[template.symbol_prefix] = idx


def _check_non_negative(**values: float) -> None:
    for name, value in values.items():
        if value < 0:
            raise ValueError(f"{name} must be >= 0")


@dataclass
class ChinaOptionsFeeConfig:
    """中国期权按品种前缀的费率配置(元/张).

    缺省值取沪深 ETF 期权现行口径, 字段含义见 ``ChinaOptionsConfig``。
    """

    symbol_prefix: str
    commission_per_contract: float
    exchange_fee_per_contract: float = 1.3
    clearing_fee_per_contract: float = 0.3
    exercise_fee_per_contract: float = 0.6
    sell_open_exempt: bool = True

    def __post_init__(self) -> None:
        """Validate and normalize option fee config."""
        self.symbol_prefix = self.symbol_prefix.strip().upper()
        if not self.symbol_prefix:
            raise ValueError("symbol_prefix must not be empty")
        _check_non_negative(
            commission_per_contract=self.commission_per_contract,
            exchange_fee_per_contract=self.exchange_fee_per_contract,
            clearing_fee_per_contract=self.clearing_fee_per_contract,
            exercise_fee_per_contract=self.exercise_fee_per_contract,
        )


@_reject_removed_fields({"sessions": lambda _v: _SESSION_MIGRATION_HINT})
@dataclass
class ChinaOptionsConfig:
    """中国期权增强配置."""

    use_china_market: bool = True
    # 券商佣金(元/张), 卖出开仓照收
    commission_per_contract: float = 5.0
    # 交易所交易经手费(元/张), 双向收取
    exchange_fee_per_contract: float = 1.3
    # 中国结算交易结算费(元/张), 双向收取
    clearing_fee_per_contract: float = 0.3
    # 行权结算费(元/张), 到期时向实值被行权的多头收取
    exercise_fee_per_contract: float = 0.6
    # 卖出开仓(含备兑)免收经手费与结算费; 交易所恢复收费时设为 False
    sell_open_exempt: bool = True
    fee_by_symbol_prefix: Optional[List[ChinaOptionsFeeConfig]] = None

    def __post_init__(self) -> None:
        """Validate china options config fields."""
        _check_non_negative(
            commission_per_contract=self.commission_per_contract,
            exchange_fee_per_contract=self.exchange_fee_per_contract,
            clearing_fee_per_contract=self.clearing_fee_per_contract,
            exercise_fee_per_contract=self.exercise_fee_per_contract,
        )
        if self.fee_by_symbol_prefix:
            seen_fee: Dict[str, int] = {}
            for idx, fee in enumerate(self.fee_by_symbol_prefix):
                if fee.symbol_prefix in seen_fee:
                    prev_idx = seen_fee[fee.symbol_prefix]
                    raise ValueError(
                        "fee_by_symbol_prefix"
                        f"[{idx}] duplicates symbol_prefix '{fee.symbol_prefix}' "
                        f"already used at fee_by_symbol_prefix[{prev_idx}]"
                    )
                seen_fee[fee.symbol_prefix] = idx


#: A 股证券交易印花税时间表 ``(生效日, 税率)``, 卖出单边征收。2008-09-19 起改为
#: 卖出单边 0.1%, 2023-08-28 起减半为 0.05%。更早的年份为买卖双边征收且税率多次
#: 调整, 引擎只在卖出时收印花税, 未收录; 早于第一项的成交按第一项的税率计。
CN_STOCK_STAMP_TAX_SCHEDULE: Tuple[Tuple[str, float], ...] = (
    ("2008-09-19", 0.001),
    ("2023-08-28", 0.0005),
)


@dataclass
class ChinaStockConfig:
    """中国股票/基金撮合增强配置.

    ``enforce_tick_size`` 与 ChinaFuturesConfig 对称, 缺省开启: A 股股票 0.01、
    基金/债券 0.001 的规则是确定的, 且 Instrument 缺省 tick 已按 asset_type
    分流, 不会出现"元数据缺失就默认 0.01"导致的误拒。

    ``enforce_price_limit`` 缺省关闭, 开启后按 bar 自定义数值列(默认
    ``limit_up`` / ``limit_down``)里的涨跌停价拦截撮合:

    * 买单成交价达到涨停价、卖单达到跌停价时本根 bar 不成交; 成交价先被钳制到
      ``[跌停价, 涨停价]``, 滑点不会产生板外成交价。
    * 命中时不拒单、不成交: 订单继续挂着(受 TIF 约束, IOC/FOK 当根撤销)。
    * 该方向的涨跌停价缺失、为 NaN 或非正数时放行; 不模拟排队位置。
    * ``price_limit_mode="strict"``(缺省)触板即拦, 与 RQAlpha 口径一致;
      ``"one_word"`` 只在整根 bar 贴板时才拦, bar 内打开过板即放行。
    * 只作用于 bar 撮合: tick 事件、以及 ``simulate_ticks`` 生成的模拟 tick
      不带涨跌停信息, 不拦截。

    ``slippage_price_bounds`` 决定含滑点的成交价允许落在哪里:

    * ``"limit_only"``(缺省): 只受涨跌停板约束(启用了涨跌停拦截时)。窄幅 bar 上
      滑点可以把成交价推到当根最高价之上或最低价之下, 视为冲击成本。
    * ``"bar_hl"``: 成交价钳在当根 bar 的 ``[最低价, 最高价]`` 内, 滑点不产生当根
      没有出现过的价格; 一字 bar(最高价等于最低价)上滑点为零。只作用于股票/基金
      的 bar 撮合, tick 撮合不受影响。
    """

    enforce_tick_size: bool = True
    enforce_price_limit: bool = False
    price_limit_mode: Literal["strict", "one_word"] = "strict"
    limit_up_key: str = "limit_up"
    limit_down_key: str = "limit_down"
    slippage_price_bounds: Literal["limit_only", "bar_hl"] = "limit_only"

    def __post_init__(self) -> None:
        """Validate price limit options."""
        if self.slippage_price_bounds not in ("limit_only", "bar_hl"):
            raise ValueError(
                "slippage_price_bounds must be 'limit_only' or 'bar_hl', "
                f"got {self.slippage_price_bounds!r}"
            )
        if self.price_limit_mode not in ("strict", "one_word"):
            raise ValueError(
                "price_limit_mode must be 'strict' or 'one_word', "
                f"got {self.price_limit_mode!r}"
            )
        for field_name in ("limit_up_key", "limit_down_key"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")


@dataclass
class RiskConfig:
    """
    [Risk Level] Configuration for Risk Management.

    Defines **Safety Constraints**.

    *   **"How large?"**: `max_position_pct`, `max_order_size`
    *   **"When to stop?"**: `max_account_drawdown`, `stop_loss_threshold`
    *   **"What is forbidden?"**: `restricted_list`

    **Order & Position Limits:**
    :param active: Master switch to enable/disable risk checks. Default True.
    :param check_cash: Enable cash/margin sufficiency checks at order time.
                       Default True. This gates BOTH the submission-time and the
                       execution-time (fill) affordability checks, for stock,
                       futures and option orders alike. When set to False the
                       account may overdraft (cash/margin can go negative) so the
                       backtest runs to completion. Note it only affects order-time
                       checks: it does NOT disable the day-end forced liquidation
                       of a margin account, which is governed independently by
                       ``allow_force_liquidation``. To let a margin account run
                       fully underwater, also set ``allow_force_liquidation=False``.

                       What gets checked is ``max(margin_delta + fees, 0)``, where
                       ``margin_delta`` is SIGNED. A reducing/closing order releases
                       margin, so its delta is negative and nets off its own fees —
                       sells need no cash up front, matching A-share rules where
                       sell-side fees come out of the net proceeds. A sell whose
                       fees exceed its proceeds still needs funding and is gated
                       normally; funding it would overdraft cash, which only
                       ``check_cash=False`` may do.
    :param safety_margin: Cash buffer to reserve (e.g., 0.0001 to avoid precision
                          issues).
    :param max_order_size: Max quantity per order.
    :param max_order_value: Max value per order.
    :param max_position_size: Max quantity per position.
    :param max_position_pct: Max position value as a percentage of total equity
                             (e.g., 0.1 for 10%).
    :param restricted_list: List of symbols forbidden to trade.
    :param sector_concentration: Tuple (limit, sector_map) to limit sector exposure.

    **Account Level Protections:**
    :param max_account_drawdown: Max allowed drawdown percentage (e.g., 0.2 for 20%).
                                 If breached, may trigger liquidations or stop trading.
    :param max_daily_loss: Max allowed daily loss percentage.
    :param stop_loss_threshold: Net value threshold (e.g., 0.8). If equity drops below
                                initial_cash * threshold, trading is stopped.
    :param account_mode: Account mode. "cash" (default) or "margin".
    :param enable_short_sell: Whether margin account allows opening short stock
                              positions.
    :param initial_margin_ratio: Initial margin ratio for stock/fund in margin mode.
    :param maintenance_margin_ratio: Maintenance margin ratio reference for
                                     margin account.
    :param financing_rate_annual: Annual financing rate for margin buying.
    :param borrow_rate_annual: Annual borrow rate for short selling.
    :param allow_force_liquidation: Whether to force-liquidate positions when
                                    maintenance ratio is breached.
    :param liquidation_priority: Forced-liquidation order, "short_first" (default)
                                 or "long_first".
    """

    active: bool = True
    check_cash: bool = True
    safety_margin: float = 0.0001
    max_order_size: Optional[float] = None
    max_order_value: Optional[float] = None
    max_position_size: Optional[float] = None
    restricted_list: Optional[List[str]] = None
    max_position_pct: Optional[float] = None
    sector_concentration: Optional[Union[float, tuple]] = None

    # Account Level Risk
    max_account_drawdown: Optional[float] = None
    max_daily_loss: Optional[float] = None
    stop_loss_threshold: Optional[float] = (
        None  # e.g., 0.8 means stop if equity < 0.8 * initial
    )
    account_mode: str = "cash"
    enable_short_sell: bool = False
    initial_margin_ratio: float = 1.0
    maintenance_margin_ratio: float = 0.3
    financing_rate_annual: float = 0.08
    borrow_rate_annual: float = 0.10
    allow_force_liquidation: bool = True
    liquidation_priority: str = "short_first"


@dataclass
class StrategyConfig:
    """
    [Account Level] Configuration for strategy execution environment.

    Defines **Account & Execution**.

    *   **"How much money?"**: `initial_cash`
    *   **"How to execute?"**: `slippage`, `volume_limit_pct`
    *   **"What constraints?"**: `max_long_positions`, `risk`

    **Capital & Costs:**
    :param initial_cash: Initial capital for the backtest. Default 100,000.0.
    :param commission_rate: Default commission rate (e.g., 0.0003).
    :param commission_policy: Optional default commission policy dict.
                              Supported types: `percent`, `fixed`, `per_unit`.
                              When provided, it takes precedence over
                              `commission_rate`.
    :param stamp_tax_rate: Default stamp tax rate (sell side).
    :param stamp_tax_schedule: 按成交日查表的印花税时间表
        ``[(生效日, 税率), ...]``；与 ``stamp_tax_rate`` 含义冲突，
        两者都设时以时间表为准。
    :param zero_volume_orders: 下一根 bar 成交的订单遇到零量 bar 时怎么办，
        ``"reject"``（默认）或 ``"keep_intraday"``。
    :param transfer_fee_rate: Default transfer fee rate.
    :param min_commission: Default minimum commission.

    **Execution Behavior:**
    :param enable_fractional_shares: Allow fractional share trading. Default False.
    :param round_fill_price: Round execution price to tick size. Default True.
    :param slippage: Global slippage policy. 必须显式写为
                     {"type": "percent", "value": 0.0002}、
                     {"type": "fixed", "value": 0.2} 或
                     {"type": "ticks", "value": 1}。
                     不再接受裸数字（含 0），传入会抛 TypeError。要关掉滑点
                     （包括覆盖 broker_profile 模板里的滑点）传
                     {"type": "zero"}；不传或传 None 表示不覆盖：设了
                     broker_profile 时沿用模板滑点，否则不加滑点。
    :param volume_limit_pct: Max participation rate. 0.25 means a fill is capped
                             at 25% of the bar's volume, rounded down to whole
                             lots. 0 (default) means unlimited. The bar volume
                             must use the same unit as order quantity (AKShare's
                             ``stock_zh_a_hist_em`` reports volume in lots of 100
                             shares; ``stock_zh_a_hist_sina`` reports shares).
    :param exit_on_last_bar: Auto-close all positions at the end of backtest.
                             Default True.

    **Constraints & Risk:**
    :param max_long_positions: Max number of simultaneous long positions.
    :param max_short_positions: Max number of simultaneous short positions.
    :param risk: `RiskConfig` object containing detailed risk rules.
    """

    # Capital Management
    initial_cash: float = 100000.0

    # Fees & Commission (Default / Fallback)
    commission_rate: float = 0.0  # Commission rate (e.g. 0.0003 for 0.03%)
    commission_policy: Optional[Dict[str, Any]] = None
    stamp_tax_rate: float = 0.0  # Stamp tax rate (e.g. 0.0005, sell only)
    # 按成交日查表; 与 stamp_tax_rate 冲突时以时间表为准
    stamp_tax_schedule: Optional[List[Tuple[Any, float]]] = None
    transfer_fee_rate: float = 0.0  # Transfer fee rate
    min_commission: float = 0.0  # Minimum commission per order (e.g. 5.0)

    # Execution
    enable_fractional_shares: bool = False
    round_fill_price: bool = True
    slippage: Optional[Dict[str, Any]] = None
    volume_limit_pct: float = 0.0  # 0 表示不限制; 0.25 即最多成交 bar 成交量的 25%
    zero_volume_orders: Optional[Literal["reject", "keep_intraday"]] = None

    # Position Sizing Constraints
    max_long_positions: Optional[int] = None
    max_short_positions: Optional[int] = None

    # Other
    exit_on_last_bar: bool = True

    # Risk Config
    risk: Optional[RiskConfig] = None

    # Multi-Strategy Topology & Risk Controls
    strategy_id: Optional[str] = None
    strategies_by_slot: Optional[Dict[str, Any]] = None
    strategy_source: Optional[str] = None
    strategy_loader: Optional[str] = None
    strategy_loader_options: Optional[Dict[str, Any]] = None
    strategy_max_order_value: Optional[Dict[str, float]] = None
    strategy_max_order_size: Optional[Dict[str, float]] = None
    strategy_max_position_size: Optional[Dict[str, float]] = None
    strategy_max_daily_loss: Optional[Dict[str, float]] = None
    strategy_max_drawdown: Optional[Dict[str, float]] = None
    strategy_reduce_only_after_risk: Optional[Dict[str, bool]] = None
    strategy_risk_cooldown_bars: Optional[Dict[str, int]] = None
    strategy_priority: Optional[Dict[str, int]] = None
    strategy_risk_budget: Optional[Dict[str, float]] = None
    strategy_fill_policy: Optional[Dict[str, Dict[str, Any]]] = None
    strategy_slippage: Optional[Dict[str, Dict[str, Any]]] = None
    strategy_commission: Optional[Dict[str, Dict[str, Any]]] = None
    portfolio_risk_budget: Optional[float] = None


@dataclass
class BacktestConfig:
    """
    [Top Level] Configuration for the entire Backtest Simulation.

    Defines the **SIMULATION SCENARIO**.

    *   **"When?"**: `start_time`, `end_time`
    *   **"What assets?"**: `instruments`, `instruments_config`
    *   **"How?"**: `strategy_config` (Strategy & Account settings)
    *   **"Analysis?"**: `bootstrap_samples`, `analysis_config`

    **Time & Scope:**
    :param start_time: Backtest start time (e.g., "2020-01-01").
    :param end_time: Backtest end time.
    :param strategy_config: Configuration for the strategy/account.

    **Asset Selection:**
    :param instruments: Quick list of symbols to trade (using default properties).
                        Example: `["AAPL", "MSFT"]`.
    :param instruments_config: Detailed configuration for specific assets.
                               List of `InstrumentConfig` or Dict
                               `{symbol: InstrumentConfig}`.
                               Use this for Futures, Options, or non-standard Stocks.

    **Environment:**
    :param benchmark: Benchmark symbol for performance comparison.
    :param timezone: Exchange timezone. Default "Asia/Shanghai".
    :param days_per_year: Annualization factor for risk metrics (Sharpe/Sortino/
                          volatility). Traditional markets use 252; crypto 24/7
                          markets use 365. Default 252.0.
    :param risk_free_rate: Annualized risk-free rate subtracted from annualized
                           return in Sharpe/Sortino/UPI. Default 0.0.
    :param show_progress: Show progress bar. Default True.
    :param history_depth: Auto-load N bars of history before strategy starts.

    **Analysis:**
    :param bootstrap_samples: Number of bootstrap samples for statistical significance.
    :param bootstrap_sample_size: Size of each bootstrap sample.
    :param analysis_config: Dictionary for extra analysis settings (e.g., plotting).
    """

    strategy_config: StrategyConfig
    start_time: Optional[str] = None
    end_time: Optional[str] = None

    # Asset Selection
    instruments: Optional[List[str]] = None  # Quick list of symbols (Default props)
    instruments_config: Optional[
        Union[List[InstrumentConfig], Dict[str, InstrumentConfig]]
    ] = None  # Detailed props (Overrides defaults)
    china_futures: Optional[ChinaFuturesConfig] = None
    china_options: Optional[ChinaOptionsConfig] = None
    china_stock: Optional[ChinaStockConfig] = None

    benchmark: Optional[str] = None
    timezone: str = "Asia/Shanghai"
    days_per_year: float = 252.0
    risk_free_rate: float = 0.0
    show_progress: bool = True
    history_depth: int = 0

    # Analysis & Bootstrap
    bootstrap_samples: int = 1000
    bootstrap_sample_size: Optional[int] = None
    analysis_config: Optional[Dict[str, Any]] = None


# Global instance
strategy_config = StrategyConfig()
