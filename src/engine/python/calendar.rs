use super::*;

#[gen_stub_pymethods]
#[pymethods]
impl Engine {
    /// 设置时区偏移 (秒)
    ///
    /// :param offset: 偏移秒数 (例如 UTC+8 为 28800)
    pub fn set_timezone(&mut self, offset: i32) {
        self.timezone_offset = offset;
        self.timezone_name = None;
        self.invalidate_session_resolver();
        self.window_aggregator
            .write()
            .expect("window_aggregator 写锁被污染")
            .set_clock(self.timezone_name.as_deref(), self.timezone_offset);
    }

    /// 配置交易时段表与交易日历。
    ///
    /// :param sessions: 代码前缀 → 时段模板名或自定义段列表
    ///     ``[(start, end, session[, anchor]), ...]``；"default" 为全局默认。不传按规则 B
    ///     （中国时区按资产类型取默认，其他时区全天连续）。
    /// :param trading_calendar: 交易日列表；不传时中国时区用内置交易所日历，其他时区的
    ///     非全天候时段表按工作日推算。
    #[pyo3(signature = (sessions=None, trading_calendar=None))]
    fn configure_sessions(
        &mut self,
        sessions: Option<Bound<'_, PyAny>>,
        trading_calendar: Option<Vec<NaiveDate>>,
    ) -> PyResult<()> {
        let specs = match sessions.as_ref().filter(|s| !s.is_none()) {
            Some(obj) => Some(crate::calendar::python::extract_session_specs(obj)?),
            None => None,
        };
        if let Some(specs) = &specs {
            // 只做校验（未知模板名、非法自定义段、重复键）；解析器在 run() 时构造。
            crate::calendar::resolver::build_sessions(specs.clone())
                .map_err(PyValueError::new_err)?;
        }
        if let Some(days) = &trading_calendar
            && days.is_empty()
        {
            return Err(PyValueError::new_err("trading_calendar 不能为空"));
        }
        let (templates, custom) = match specs {
            None => (None, None),
            Some(specs) => {
                let mut templates = Vec::new();
                let mut custom = Vec::new();
                for (key, spec) in specs {
                    match spec {
                        crate::calendar::resolver::SessionSpec::Template(name) => {
                            templates.push((key, name))
                        }
                        crate::calendar::resolver::SessionSpec::Custom(segs) => {
                            custom.push((key, segs))
                        }
                    }
                }
                templates.sort();
                custom.sort_by(|a, b| a.0.cmp(&b.0));
                // 只有自定义项时模板项仍记为 Some(空)，表示用户给了 sessions。
                (Some(templates), (!custom.is_empty()).then_some(custom))
            }
        };
        // 行情源对缺省日历的修正量保留（续跑时由存档载入后再次 configure_sessions）；
        // 只作用于缺省日历，显式日历不受影响。
        let calendar_overrides = std::mem::take(&mut self.session_config.calendar_overrides);
        self.session_config = crate::engine::core::SessionConfig {
            sessions: templates,
            trading_calendar,
            custom_sessions: custom,
            calendar_overrides,
        };
        self.invalidate_session_resolver();
        Ok(())
    }

    /// 按回测数据修正缺省日历.
    ///
    /// 在 :meth:`configure_sessions` 之后、``run()`` 之前调用：``added`` 并入交易日，
    /// ``removed`` 从交易日中剔除，叠加在缺省日历（内置交易所日历或工作日）上，并随
    /// 存档保存。传了 ``trading_calendar`` 时不生效（显式日历以用户为准）。调用后本次
    /// 运行不再发“按工作日推算交易日”的告警。
    ///
    /// :param added: 数据里有行情、缺省日历却不是交易日的日期
    /// :param removed: 缺省日历按工作日推算、数据里所有标的都没有行情的日期
    pub fn set_calendar_adjustments(&mut self, added: Vec<NaiveDate>, removed: Vec<NaiveDate>) {
        let overrides = &mut self.session_config.calendar_overrides;
        for day in removed {
            overrides.remove(day);
        }
        for day in added {
            overrides.add(day);
        }
        self.calendar_from_data = true;
        self.invalidate_session_resolver();
    }

    /// 时刻所属的交易日.
    ///
    /// 按当前时段表与交易日历（含行情源对缺省日历的修正）求 ``timestamp_ns`` 所属的
    /// 会话交易日：收盘之后的时刻属于下一交易日。只读，可在 ``run()`` 之前或之后调用。
    /// 纯日历查询：不考虑实盘收盘宽限（宽限期内的行情在运行中仍归当日，见
    /// ``run_live(day_close_delay=)``；此处按日历属下一交易日）。
    ///
    /// :param timestamp_ns: 时刻（UTC 纳秒）
    /// :return: 所属交易日
    /// :raises ValueError: 时段配置非法，或时刻超出 ``trading_calendar`` 覆盖范围
    fn trading_day_at(&mut self, timestamp_ns: i64) -> PyResult<NaiveDate> {
        self.ensure_session_resolver()?;
        self.session_resolver
            .as_ref()
            .expect("已构造")
            .session_trading_day(timestamp_ns)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// 设置时区名称.
    ///
    /// :param timezone: IANA 时区名称 (例如 "Asia/Shanghai", "UTC", "US/Eastern")
    pub fn set_timezone_name(&mut self, timezone: &str) -> PyResult<()> {
        let tz_name = timezone.trim();
        let tz: Tz = tz_name
            .parse()
            .map_err(|_| PyValueError::new_err(format!("Invalid timezone: {}", timezone)))?;
        self.timezone_offset = Utc::now()
            .with_timezone(&tz)
            .offset()
            .fix()
            .local_minus_utc();
        self.timezone_name = Some(tz_name.to_string());
        self.invalidate_session_resolver();
        self.window_aggregator
            .write()
            .expect("window_aggregator 写锁被污染")
            .set_clock(self.timezone_name.as_deref(), self.timezone_offset);
        Ok(())
    }

    /// 设置年化天数因子.
    ///
    /// :param days: 年化使用的天数。A 股等传统市场用 252，数字货币 24/7 市场用 365。
    pub fn set_days_per_year(&mut self, days: f64) {
        self.days_per_year = days;
    }

    /// 设置年化无风险利率.
    ///
    /// :param rate: 年化无风险利率 (例如 0.02 表示 2%)。默认 0.0。
    pub fn set_risk_free_rate(&mut self, rate: f64) {
        self.risk_free_rate = rate;
    }
}
