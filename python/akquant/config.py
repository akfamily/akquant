import functools
import math
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    TypeVar,
    Union,
    cast,
)

from .execution.asset_type import parse_asset_type_name
from .rules.config import (
    CN_STOCK_STAMP_TAX_SCHEDULE as CN_STOCK_STAMP_TAX_SCHEDULE,
)
from .rules.market import normalize_board, validate_default_sellable_after_days
from .rules.models import UNSET
from .rules.presets import resolve_product_preset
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


InstrumentSettlementType = Literal[
    "cash", "settlement_price", "force_close", "physical"
]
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
    PHYSICAL = "physical"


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
                       不传时由解析器按板块/市场推断，推断失败抛 ValueError。
    :param multiplier: Contract multiplier. 不传时解析期取预设值或 1.0。
    :param margin_ratio: Margin ratio (e.g., 0.1 for 10% margin).
                         主要用于期货/线性资产；期权仅在 `RATIO` 模式下使用。
                         不传时解析期取预设值或 1.0。
    :param tick_size: Minimum price movement. 不传时解析期按资产类型取
                      0.01（股票/其他）或 0.001（基金/ETF/可转债）。
    :param lot_size: Minimum trading unit (round lot). 不传时解析期取 1。

    **Cost & Execution Overrides:**
    These fields override the global settings in `StrategyConfig` for
    this specific asset. ChinaMarket 下期权按张计费，不受这四个费用字段影响；
    但显式 `use_china_market=False` 走 SimpleMarket 时，覆盖同样作用于期权。
    `run_from_checkpoint` 续跑时这些覆盖同样生效，`CNOptionsRules`
    配置（经 `market_rules=MarketRulesConfig(rule_tables=[...])` 传入）也会
    下发到续跑段。
    :param commission_rate: Commission rate (e.g., 0.0003).
    :param min_commission: Minimum commission per order.
    :param stamp_tax_rate: Stamp tax rate (sell side only).
    :param transfer_fee_rate: Transfer fee rate.
    :param slippage: Asset-specific slippage policy. 必须显式写为
                     {"type": "percent", "value": 0.0002}、
                     {"type": "fixed", "value": 0.2} 或
                     {"type": "ticks", "value": 1}；不再接受裸数字。
    :param volume_limit_pct: 该品种的成交量限制比例（0 表示不限制），覆盖
                             `StrategyConfig.volume_limit_pct` / 运行级入参。
    :param round_fill_price: 该品种滑点后成交价是否按 tick_size 向不利方向取整
                             （bool），覆盖 `StrategyConfig.round_fill_price`。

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
    asset_type: Any = UNSET
    multiplier: Any = UNSET
    margin_ratio: Any = UNSET
    tick_size: Any = UNSET
    lot_size: Any = UNSET
    # 申报数量规则: 最低买入量与递增单位分离(未设置时回落到 lot_size)。
    min_quantity: Any = UNSET
    quantity_step: Any = UNSET

    # Costs & Execution (Asset Specific)
    commission_rate: Any = UNSET
    min_commission: Any = UNSET
    stamp_tax_rate: Any = UNSET
    transfer_fee_rate: Any = UNSET
    slippage: Any = UNSET
    volume_limit_pct: Any = UNSET
    round_fill_price: Any = UNSET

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
    sellable_after_days: Any = UNSET
    market: Any = UNSET
    board: Any = UNSET
    price_limit_pct: Any = UNSET
    enforce_tick_size: Any = UNSET
    enforce_lot_size: Any = UNSET
    enforce_price_limit: Any = UNSET
    static_attrs: Dict[str, Union[str, int, float, bool]] = field(default_factory=dict)
    # 构造期识别到的品种预设名(ETF_OPTION / CONVERTIBLE_BOND), 没用预设时为 None
    product_preset: Optional[str] = field(default=None, init=False)

    def __post_init__(self) -> None:
        """仅校验显式设置的值；预设与默认值留到解析期展开."""
        preset_name = resolve_product_preset(self.asset_type)
        if preset_name is not None:
            self.product_preset = preset_name
            self.asset_type = UNSET
        elif self.asset_type is None:
            self.asset_type = UNSET
        elif self.asset_type is not UNSET:
            asset_name = parse_asset_type_name(self.asset_type)
            self.asset_type = (
                "FUTURES" if asset_name == "futures" else asset_name.upper()
            )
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
            option_like = self.asset_type == "OPTION" or (
                self.product_preset == "ETF_OPTION"
            )
            if self.settlement_type == "physical" and not option_like:
                raise ValueError(f"Unsupported settlement_type: {self.settlement_type}")
            if self.settlement_type not in {
                "cash",
                "settlement_price",
                "force_close",
                "physical",
            }:
                raise ValueError(f"Unsupported settlement_type: {self.settlement_type}")
        if (
            self.lot_size is not None
            and self.lot_size is not UNSET
            and self.lot_size <= 0
        ):
            raise ValueError("lot_size must be > 0")
        if (
            self.min_quantity is not None
            and self.min_quantity is not UNSET
            and self.min_quantity <= 0
        ):
            raise ValueError("min_quantity must be > 0")
        if (
            self.quantity_step is not None
            and self.quantity_step is not UNSET
            and self.quantity_step <= 0
        ):
            raise ValueError("quantity_step must be > 0")
        if self.reference_volatility is not None and self.reference_volatility <= 0:
            raise ValueError("reference_volatility must be > 0")
        if self.market is not UNSET:
            self.market = normalize_market(self.market)
        if self.board is not UNSET:
            self.board = normalize_board(self.board)
        if self.price_limit_pct is not UNSET and self.price_limit_pct is not None:
            self.price_limit_pct = validate_price_limit_pct(
                self.price_limit_pct, symbol=self.symbol
            )
        if (
            self.sellable_after_days is not UNSET
            and self.sellable_after_days is not None
        ):
            if self.asset_type is UNSET or self.asset_type is None:
                self.sellable_after_days = validate_default_sellable_after_days(
                    self.sellable_after_days
                )
            else:
                self.sellable_after_days = validate_sellable_after_days(
                    self.asset_type, self.sellable_after_days, symbol=self.symbol
                )
        if self.volume_limit_pct is not UNSET and self.volume_limit_pct is not None:
            volume_limit = float(self.volume_limit_pct)
            if not math.isfinite(volume_limit) or volume_limit < 0:
                raise ValueError(
                    "volume_limit_pct must be a finite number >= 0, "
                    f"got {self.volume_limit_pct!r}"
                )
            self.volume_limit_pct = volume_limit
        if self.round_fill_price is not UNSET and self.round_fill_price is not None:
            if not isinstance(self.round_fill_price, bool):
                raise ValueError(
                    "round_fill_price must be bool or UNSET, "
                    f"got {self.round_fill_price!r}"
                )
        for flag_name in (
            "enforce_tick_size",
            "enforce_lot_size",
            "enforce_price_limit",
        ):
            flag = getattr(self, flag_name)
            if flag is not UNSET and flag is not None and not isinstance(flag, bool):
                raise ValueError(f"{flag_name} must be bool or UNSET, got {flag!r}")


_ConfigT = TypeVar("_ConfigT", bound=type)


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


#: 回测与实盘(paper) 共用的缺省初始资金。
DEFAULT_INITIAL_CASH = 100000.0

#: A 股证券交易印花税时间表 ``(生效日, 税率)``, 卖出单边征收。定义在
#: ``akquant.rules.config.CN_STOCK_STAMP_TAX_SCHEDULE``, 这里重导出保持旧导入路径。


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
    :param option_portfolio_margin: 期权组合保证金开关(缺省 False)。开启后, 同标的、
                                    同到期日的期权持仓按交易所组合策略(垂直价差、跨式
                                    空头、宽跨式空头)合并计保证金; 账户指标、下单前校验
                                    与挂单冻结共用同一口径。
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
    option_portfolio_margin: bool = False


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
                              Supported types: `percent`, `fixed`, `per_unit`
                              (futures `per_unit` means CNY per lot).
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
    :param round_fill_price: Round slippage-adjusted fill price to tick size in the
                             adverse direction (buy up, sell down). Default False.
                             After rounding, a fill that would violate the order's
                             limit price does not execute.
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
    initial_cash: float = DEFAULT_INITIAL_CASH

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
    round_fill_price: bool = False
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


@_reject_removed_fields(
    {
        "china_stock": lambda _v: (
            "请改用 market_rules=MarketRulesConfig(enforce_tick_size=..., "
            "enforce_price_limit=..., price_limit_mode=..., limit_up_key=..., "
            "limit_down_key=..., slippage_price_bounds=...)"
        ),
        "china_futures": lambda _v: (
            "请改用 market_rules=MarketRulesConfig(rule_tables=[CNFuturesRules(...)])，"
            "模板/前缀费率/前缀校验都放到 CNFuturesRules 里"
        ),
        "china_options": lambda _v: (
            "请改用 market_rules=MarketRulesConfig(rule_tables=[CNOptionsRules(...)])，"
            "按前缀费率放到 CNOptionsRules.fee_by_symbol_prefix"
        ),
    }
)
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
    market_rules: Optional[Any] = None  # MarketRulesConfig, 避免循环导入用 Any
    broker_profile: Optional[Union[str, Any]] = None  # str | BrokerProfile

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


_REMOVED_CONFIG_CLASSES: Dict[str, str] = {
    "ChinaStockConfig": (
        "请改用 market_rules=MarketRulesConfig(enforce_tick_size=..., "
        "enforce_price_limit=..., price_limit_mode=..., limit_up_key=..., "
        "limit_down_key=..., slippage_price_bounds=...)"
    ),
    "ChinaFuturesConfig": (
        "请改用 market_rules=MarketRulesConfig(rule_tables=[CNFuturesRules(...)])，"
        "模板/前缀费率/前缀校验分别放到 FuturesInstrumentTemplate / "
        "FuturesFeeRule / FuturesValidationRule"
    ),
    "ChinaFuturesFeeConfig": "请改用 FuturesFeeRule",
    "ChinaFuturesValidationConfig": "请改用 FuturesValidationRule",
    "ChinaFuturesInstrumentTemplateConfig": "请改用 FuturesInstrumentTemplate",
    "ChinaOptionsConfig": (
        "请改用 market_rules=MarketRulesConfig(rule_tables=[CNOptionsRules(...)])"
    ),
    "ChinaOptionsFeeConfig": "请改用 OptionsFeeRule",
}


def __getattr__(name: str) -> Any:
    """已删除的配置类给出中文迁移提示."""
    if name in _REMOVED_CONFIG_CLASSES:
        raise TypeError(f"{name} 已删除：{_REMOVED_CONFIG_CLASSES[name]}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
