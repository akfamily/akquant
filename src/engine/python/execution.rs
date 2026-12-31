use super::*;

#[gen_stub_pymethods]
#[pymethods]
impl Engine {
    /// 启用模拟执行 (回测模式)
    ///
    /// 默认模式。在内存中撮合订单。
    fn use_simulated_execution(&mut self) {
        self.execution_model = Box::new(SimulatedExecutionClient::new());
        // 换撮合器不丢 simulate_ticks 开关
        self.execution_model
            .set_simulated_ticks(self.simulate_ticks);
    }

    /// 启用实盘执行 (CTP/Broker 模式)
    ///
    /// 模拟对接 CTP 或其他 Broker API。
    /// 在此模式下，订单会被标记为 Submitted 并等待回调 (目前仅模拟发送)。
    fn use_realtime_execution(&mut self) {
        self.execution_model = Box::new(RealtimeExecutionClient::new());
        self.execution_model
            .set_simulated_ticks(self.simulate_ticks);
    }

    /// 注册自定义撮合器 (Python)
    ///
    /// :param asset_type: 资产类型
    /// :param matcher: Python 撮合器对象 (需实现 match 方法)
    fn register_custom_matcher(&mut self, asset_type: crate::model::AssetType, matcher: Py<PyAny>) {
        use crate::execution::PyExecutionMatcher;
        let py_matcher = Box::new(PyExecutionMatcher::new(matcher));
        self.execution_model
            .register_matcher(asset_type, py_matcher);
    }

    fn set_fill_mode(&mut self, mode: ExecutionMode, timer_timing: &str) -> PyResult<()> {
        let timing = timer_timing.trim().to_ascii_lowercase();
        if timing != "same_cycle" && timing != "next_event" {
            return Err(PyValueError::new_err(
                "timer_timing must be one of: same_cycle, next_event",
            ));
        }
        self.set_execution_policy_core(ExecutionPolicyCore::from_legacy(mode, &timing));
        Ok(())
    }

    fn get_fill_policy(&self) -> (String, u8, String) {
        let policy = self.execution_policy_core();
        let basis = match policy.price_basis {
            PriceBasis::Open => "open",
            PriceBasis::Close => "close",
            PriceBasis::Ohlc4 => "ohlc4",
            PriceBasis::Hl2 => "hl2",
        }
        .to_string();
        (
            basis,
            policy.bar_offset,
            policy.temporal_as_str().to_string(),
        )
    }

    /// 启用 SimpleMarket (7x24小时, T+0, 无税, 简单佣金)
    ///
    /// :param commission_rate: 佣金率
    fn use_simple_market(&mut self, commission_rate: f64) {
        self.market_manager.use_simple_market(commission_rate);
    }

    fn use_simple_market_policy(&mut self, commission_type: String, commission_value: f64) {
        self.market_manager
            .use_simple_market_policy(commission_type, commission_value);
    }

    /// 启用 ChinaMarket (支持 T+1/T+0, 印花税, 过户费, 交易时段等)
    fn use_china_market(&mut self) {
        self.market_manager.use_china_market();
    }

    /// 启用中国期货市场默认配置
    /// - 切换到 ChinaMarket
    /// - 设置 T+0
    fn use_china_futures_market(&mut self) {
        self.market_manager.use_china_futures_market();
    }

    fn process_option_expiry(&mut self, _local_date: NaiveDate) {
        // Deprecated: logic moved to SettlementManager
    }

    /// 设置股票费率规则 (按交易金额比例)
    ///
    /// :param commission_rate: 佣金率 (如 0.0003)
    /// :param stamp_tax: 印花税率 (如 0.001)
    /// :param transfer_fee: 过户费率 (如 0.00002)
    /// :param min_commission: 最低佣金 (如 5.0)
    pub fn set_stock_fee_rules(
        &mut self,
        commission_rate: f64,
        stamp_tax: f64,
        transfer_fee: f64,
        min_commission: f64,
    ) {
        self.market_manager.set_stock_fee_rules(
            commission_rate,
            stamp_tax,
            transfer_fee,
            min_commission,
        );
    }

    pub fn set_stock_fee_policy(
        &mut self,
        commission_type: String,
        commission_value: f64,
        stamp_tax: f64,
        transfer_fee: f64,
        min_commission: f64,
    ) {
        self.market_manager.set_stock_fee_policy(
            commission_type,
            commission_value,
            stamp_tax,
            transfer_fee,
            min_commission,
        );
    }

    /// 设置股票印花税时间表
    ///
    /// 按成交日(引擎时区下的日期)取税率: 取生效日不晚于成交日的最后一项, 早于
    /// 第一项的取第一项。空表即只用 ``set_stock_fee_rules`` 给的固定税率。须在
    /// ``use_china_market`` / ``use_simple_market`` 之后调用(切换市场会重置)。
    ///
    /// :param schedule: ``(生效日, 税率)`` 列表, 顺序不限
    pub fn set_stock_stamp_tax_schedule(&mut self, schedule: Vec<(NaiveDate, f64)>) {
        self.market_manager.set_stock_stamp_tax_schedule(schedule);
    }

    /// 设置期货费率规则.
    ///
    /// :param commission_rate: 佣金数值: ``percent`` 时为费率(如 0.0001),
    ///                         ``fixed`` 时为每笔固定金额(元),
    ///                         ``per_unit`` 时为每手固定金额(元/手)
    /// :param commission_type: 佣金口径: "percent"(按成交额, 缺省) /
    ///                         "fixed"(每笔) / "per_unit"(按手)
    #[pyo3(signature = (commission_rate, commission_type=None))]
    pub fn set_futures_fee_rules(&mut self, commission_rate: f64, commission_type: Option<String>) {
        self.market_manager.set_futures_fee_rules(
            commission_rate,
            commission_type.unwrap_or_else(|| "percent".to_string()),
        );
    }

    /// 设置期货品种前缀费率规则.
    ///
    /// :param symbol_prefix: 品种前缀 (如 RB, IF)
    /// :param commission_rate: 佣金数值, 含义同 ``set_futures_fee_rules``
    /// :param commission_type: 佣金口径, 含义同 ``set_futures_fee_rules``
    #[pyo3(signature = (symbol_prefix, commission_rate, commission_type=None))]
    pub fn set_futures_fee_rules_by_prefix(
        &mut self,
        symbol_prefix: String,
        commission_rate: f64,
        commission_type: Option<String>,
    ) {
        self.market_manager.set_futures_fee_rules_by_prefix(
            symbol_prefix,
            commission_rate,
            commission_type.unwrap_or_else(|| "percent".to_string()),
        );
    }

    /// 设置股票/基金含滑点成交价的边界
    ///
    /// :param clamp_to_bar: 为真时 bar 撮合的成交价钳在当根 ``[最低价, 最高价]`` 内
    fn set_stock_slippage_price_bounds(&mut self, clamp_to_bar: bool) {
        self.execution_model
            .set_stock_slippage_price_bounds(clamp_to_bar);
    }

    /// 设置涨跌停撮合拦截
    ///
    /// :param enabled: 是否启用; 启用后从 bar 的自定义数值列读取涨跌停价
    /// :param mode: ``"strict"`` 触板即拦(缺省) / ``"one_word"`` 一字板才拦
    /// :param limit_up_key: 涨停价在 bar 自定义字段里的列名
    /// :param limit_down_key: 跌停价在 bar 自定义字段里的列名
    fn set_stock_price_limit_options(
        &mut self,
        enabled: bool,
        mode: &str,
        limit_up_key: &str,
        limit_down_key: &str,
    ) {
        self.execution_model.set_stock_price_limit_options(
            enabled,
            mode,
            limit_up_key,
            limit_down_key,
        );
    }

    /// 设置集合竞价零量处理
    ///
    /// :param strict_zero_volume: 为真时 bar 来源的零量竞价不统一撮合(在途订单保留,
    ///     按原 TIF 处理); 缺省为假, 沿用不受成交量限制的兼容行为
    fn set_stock_auction_options(&mut self, strict_zero_volume: bool) {
        self.execution_model
            .set_stock_auction_options(strict_zero_volume);
    }

    /// 设置滑点后成交价是否按 tick_size 向不利方向取整
    ///
    /// :param round: 为真时滑点后的成交价按标的 tick_size 向不利方向取整
    ///     (买向上、卖向下), 取整后再校验委托限价、涨跌停与 bar 高低边界
    fn set_round_fill_price(&mut self, round: bool) {
        self.execution_model.set_round_fill_price(round);
    }

    /// 按品种覆盖滑点后成交价是否按 tick_size 向不利方向取整
    ///
    /// :param overrides: 字典, 键为标的代码, 值为是否取整; 未列出的标的沿用
    ///     ``set_round_fill_price`` 的全局开关
    fn set_round_fill_price_overrides(&mut self, overrides: HashMap<String, bool>) {
        self.execution_model
            .set_round_fill_price_overrides(overrides);
    }

    /// 按品种覆盖成交量限制比例
    ///
    /// :param overrides: 字典, 键为标的代码, 值为比例(0 表示不限制); 未列出的
    ///     标的沿用 ``set_volume_limit`` 的全局值
    fn set_volume_limit_overrides(&mut self, overrides: HashMap<String, f64>) {
        self.execution_model.set_volume_limit_overrides(overrides);
    }

    /// 设置执行时不可交易的 `标的 → bar 时间戳(ns)` 表
    ///
    /// :param blocks: 字典, 键为标的代码, 值为不可交易的 bar 时间戳(UTC 纳秒)列表;
    ///     命中时该根 bar 不撮合该标的的在途订单(不成交、不释放资金, 余单按原 TIF 处理)
    fn set_execution_trade_state_blocks(&mut self, blocks: HashMap<String, Vec<i64>>) {
        let blocks = blocks
            .into_iter()
            .map(|(symbol, stamps)| (symbol, stamps.into_iter().collect()))
            .collect();
        self.execution_model
            .set_execution_trade_state_blocks(blocks);
    }

    /// 注册执行时交易状态复核回调(仅实盘 paper 用, 回测用静态表)
    ///
    /// :param callback: ``callback(symbol, timestamp_ns) -> bool``, 返回真表示该根
    ///     bar 不可交易(不撮合该标的在途订单); 传 ``None`` 清除回调
    fn set_execution_trade_state_check_callback(&mut self, callback: Option<Py<PyAny>>) {
        self.execution_model
            .set_execution_trade_state_check_callback(callback);
    }

    /// 设置基金费率规则
    ///
    /// :param commission_rate: 佣金率
    /// :param transfer_fee: 过户费率
    /// :param min_commission: 最低佣金
    fn set_fund_fee_rules(&mut self, commission_rate: f64, transfer_fee: f64, min_commission: f64) {
        self.market_manager
            .set_fund_fee_rules(commission_rate, transfer_fee, min_commission);
    }

    /// 设置基金费率策略(佣金口径同 ``set_stock_fee_policy``)
    ///
    /// 只作用于中国市场配置; 简单市场下所有资产共用一份费率。基金印花税不变。
    ///
    /// :param commission_type: 佣金口径: "percent"(按成交额) / "fixed"(每笔) / "per_unit"(按数量)
    /// :param commission_value: 佣金数值
    /// :param transfer_fee: 过户费率
    /// :param min_commission: 最低佣金
    fn set_fund_fee_policy(
        &mut self,
        commission_type: String,
        commission_value: f64,
        transfer_fee: f64,
        min_commission: f64,
    ) {
        self.market_manager.set_fund_fee_policy(
            commission_type,
            commission_value,
            transfer_fee,
            min_commission,
        );
    }

    /// 设置单个标的的费用覆盖(对应 InstrumentConfig 的四个费用字段), 未传的项沿用市场配置
    ///
    /// :param symbol: 标的代码
    /// :param commission_rate: 佣金率
    /// :param min_commission: 最低佣金
    /// :param stamp_tax_rate: 印花税率(卖出)
    /// :param transfer_fee_rate: 过户费率
    #[pyo3(signature = (symbol, commission_rate=None, min_commission=None, stamp_tax_rate=None, transfer_fee_rate=None))]
    fn set_instrument_fee_override(
        &mut self,
        symbol: String,
        commission_rate: Option<f64>,
        min_commission: Option<f64>,
        stamp_tax_rate: Option<f64>,
        transfer_fee_rate: Option<f64>,
    ) {
        let d = |v: Option<f64>| v.and_then(Decimal::from_f64);
        self.market_manager.set_instrument_fee_override(
            &symbol,
            crate::market::fee_override::FeeOverride {
                commission_rate: d(commission_rate),
                min_commission: d(min_commission),
                stamp_tax: d(stamp_tax_rate),
                transfer_fee: d(transfer_fee_rate),
            },
        );
    }

    /// 设置期权费率规则(元/张)
    ///
    /// :param commission_per_contract: 券商佣金
    /// :param exchange_fee_per_contract: 交易经手费
    /// :param clearing_fee_per_contract: 交易结算费
    /// :param exercise_fee_per_contract: 行权结算费
    /// :param sell_open_exempt: 卖出开仓是否免收经手费与结算费
    fn set_option_fee_rules(
        &mut self,
        commission_per_contract: f64,
        exchange_fee_per_contract: f64,
        clearing_fee_per_contract: f64,
        exercise_fee_per_contract: f64,
        sell_open_exempt: bool,
    ) {
        self.market_manager
            .set_option_fee_rules(crate::market::manager::option_fee_config(
                commission_per_contract,
                exchange_fee_per_contract,
                clearing_fee_per_contract,
                exercise_fee_per_contract,
                sell_open_exempt,
            ));
    }

    /// 设置按品种前缀的期权费率规则(元/张), 参数含义同 set_option_fee_rules
    #[allow(clippy::too_many_arguments)]
    fn set_options_fee_rules_by_prefix(
        &mut self,
        symbol_prefix: String,
        commission_per_contract: f64,
        exchange_fee_per_contract: f64,
        clearing_fee_per_contract: f64,
        exercise_fee_per_contract: f64,
        sell_open_exempt: bool,
    ) {
        self.market_manager.set_options_fee_rules_by_prefix(
            symbol_prefix,
            crate::market::manager::option_fee_config(
                commission_per_contract,
                exchange_fee_per_contract,
                clearing_fee_per_contract,
                exercise_fee_per_contract,
                sell_open_exempt,
            ),
        );
    }

    /// 设置加密货币费率规则 (按金额比例)
    ///
    /// :param commission_rate: 佣金率 (如 0.001)
    fn set_crypto_fee_rules(&mut self, commission_rate: f64) {
        // Crypto fees are usually percentage based, similar to Stock/Future
        // For now, reuse stock fee rules logic or future logic?
        // Let's assume simple percentage fee for now.
        // Actually, we should probably add specific methods in MarketManager.
        // For now, let's map it to stock rules but with zero tax/transfer fee.
        self.market_manager
            .set_stock_fee_rules(commission_rate, 0.0, 0.0, 0.0);
    }

    /// 设置外汇费率规则 (按金额比例)
    ///
    /// :param commission_rate: 佣金率 (如 0.00005)
    fn set_forex_fee_rules(&mut self, commission_rate: f64) {
        self.market_manager
            .set_stock_fee_rules(commission_rate, 0.0, 0.0, 0.0);
    }

    /// 设置滑点模型
    ///
    /// :param type: 滑点类型 ("fixed"、"percent"、"ticks" 或 "zero")
    /// :param value: 滑点值 (固定金额、比例如 0.001、或跳数; "ticks" 按各标的
    ///               自己的 tick_size 换算)
    fn set_slippage(&mut self, type_: String, value: f64) -> PyResult<()> {
        let val = Decimal::from_f64(value).unwrap_or(Decimal::ZERO);
        match type_.as_str() {
            "fixed" => {
                self.execution_model
                    .set_slippage_model(Box::new(crate::execution::FixedSlippage { delta: val }));
            }
            "percent" => {
                self.execution_model
                    .set_slippage_model(Box::new(crate::execution::PercentSlippage { rate: val }));
            }
            "ticks" => {
                self.execution_model
                    .set_slippage_model(Box::new(crate::execution::TickSlippage { ticks: val }));
            }
            "zero" | "none" => {
                self.execution_model
                    .set_slippage_model(Box::new(crate::execution::ZeroSlippage));
            }
            _ => {
                return Err(PyValueError::new_err(
                    "Invalid slippage type. Use 'fixed', 'percent', 'ticks', or 'zero'",
                ));
            }
        }
        Ok(())
    }

    /// 设置成交量限制
    ///
    /// :param limit: 限制比例 (0.0-1.0), 0.0 为不限制
    fn set_volume_limit(&mut self, limit: f64) {
        self.execution_model.set_volume_limit(limit);
    }
}
