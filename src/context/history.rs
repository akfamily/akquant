use super::*;

/// 按 `freq` 决定历史查询该走 bar、tick 还是窗口容器.
///
/// `freq` 缺省(`None`)时若同一 symbol 的 bar 与 tick 历史序列同时非空,说明策略
/// 同时挂了 `on_bar` 与 `on_tick`,取哪一条无法从调用点本身推断——这里选择显式
/// 报错而不是悄悄挑一条(比如固定优先 tick 或优先 bar):静默选错会让返回值悄悄
/// 混入另一条流的数据且完全没有报错信号,比报错危险得多。未识别的 `freq` 取值
/// (例如将来的 "1min"/"5min")同样显式报错,不兜底成 bar。
///
/// 注意:此 helper 同时被 `history()` / `history_fields()` / `history_timestamps()`
/// (以及它们背后更多的 Python 侧入口,如 `get_history_df`/`get_history_timestamps`/
/// `get_rolling_data`)调用,报错文案里不写具体的方法名——写死一个方法名会在从
/// 另一个入口触发时指错调用者实际调用的 API。
/// 历史序列来源。
pub(super) enum HistorySource {
    Bar,
    Tick,
    /// 引擎聚合出的窗口序列, 值为周期标签(如 "5min")。
    Window(String),
}

/// `freq` 解析规则:
/// - `"bar"` / `"tick"` 显式选桶;
/// - `None` 只在 bar / tick 之间解析(窗口序列是 opt-in 且有名字, 永不被隐式选中);
///   二者并存则报错, 文案列出该 symbol 现有的**全部**序列;
/// - 其他取值若能被 `WindowFreq::parse` 接受, 视为窗口周期(是否订阅由 Python 侧
///   在调用前校验); 否则报错。
///
/// 注意:此 helper 同时被 `history()` 与 `history_fields()`(以及它们背后更多的
/// Python 侧入口,如 `get_history_df`/`get_rolling_data`)调用,报错文案里不写
/// 具体的方法名——写死一个方法名会在从另一个入口触发时指错调用者实际调用的 API。
pub(super) fn resolve_history_source(
    buffer: &HistoryBuffer,
    symbol: &str,
    freq: Option<&str>,
) -> crate::error::Result<HistorySource> {
    match freq {
        Some("tick") => Ok(HistorySource::Tick),
        Some("bar") => Ok(HistorySource::Bar),
        None => {
            let has_bar = buffer.has_bar_history(symbol);
            let has_tick = buffer.has_tick_history(symbol);
            if has_bar && has_tick {
                let mut series = vec!["bar".to_string(), "tick".to_string()];
                series.extend(buffer.window_freqs(symbol));
                return Err(crate::error::AkQuantError::DataError(format!(
                    "symbol {symbol} 同时存在多条历史序列 {series:?}, 无法判断该取哪条; \
                     请在取历史数据时显式指定 freq(如 'bar' / 'tick' / '5min')"
                )));
            }
            Ok(if has_tick {
                HistorySource::Tick
            } else {
                HistorySource::Bar
            })
        }
        Some(other) => match crate::data::window::WindowFreq::parse(other) {
            Ok(_) => Ok(HistorySource::Window(other.trim().to_ascii_lowercase())),
            Err(_) => Err(crate::error::AkQuantError::DataError(format!(
                "不支持的 freq={other:?}; 当前支持 'tick' / 'bar' / 已订阅的窗口周期(如 '5min' / '1h' / '1d' / '1w' / '1mon')"
            ))),
        },
    }
}

/// 一次历史查询解析出的只读切片.
///
/// 各粒度和 `history()` / `history_fields()` / `history_timestamps()` 共用同一份
/// 来源、可见性(previous_view + cutoff)与尾部 `count` 截断结果, 避免数值列和时间戳
/// 列各自复制一套规则后悄悄错位.
pub(super) struct HistorySlice<'a> {
    pub(super) view: HistoryView<'a>,
    pub(super) start: usize,
    /// 可见行的右开区间终点(不含 cutoff 及之后的行).
    pub(super) end: usize,
    pub(super) use_tick: bool,
}

/// 一次历史查询的解析结果.
///
/// 区分「该标的没有任何历史记录」与「标的已有记录但这条序列尚未建立」以及
/// 「序列存在但当前无可见行」, 让 FFI 调用方只在真正未登记标的时告警, 同时避免把
/// 未闭合窗口的正常预热误报为缺失.
pub(super) enum HistoryResolution<'a> {
    MissingSymbol,
    MissingSeries,
    Empty,
    Slice(HistorySlice<'a>),
}

/// 解析历史查询, 完整区分缺失序列、无可见行与可读切片.
///
/// `freq` 不合法或双流歧义时与 `resolve_history_source` 一样报错.
pub(super) fn resolve_history<'a>(
    buffer: &'a HistoryBuffer,
    symbol: &str,
    count: usize,
    end_before_ns: Option<i64>,
    freq: Option<&str>,
) -> crate::error::Result<HistoryResolution<'a>> {
    let source = resolve_history_source(buffer, symbol, freq)?;
    let use_tick = matches!(source, HistorySource::Tick);
    let current = match &source {
        HistorySource::Tick => buffer.get_tick_history(symbol),
        HistorySource::Bar => buffer.get_history(symbol),
        HistorySource::Window(label) => buffer.get_window_history(symbol, label),
    };
    let Some(history) = current else {
        let symbol_known = buffer.has_bar_history(symbol)
            || buffer.has_tick_history(symbol)
            || !buffer.window_freqs(symbol).is_empty();
        return Ok(if symbol_known {
            HistoryResolution::MissingSeries
        } else {
            HistoryResolution::MissingSymbol
        });
    };
    // 截止时刻不早于最新一行时改用上一视图(最近一次写入之前的序列):
    // 环形缓冲刚挤掉最老的一行, 上一视图还保留着它, 取够 count 行。
    let view = match end_before_ns {
        Some(cutoff)
            if history
                .timestamps
                .back()
                .is_some_and(|timestamp| *timestamp >= cutoff) =>
        {
            history.previous_view().unwrap_or_else(|| history.view())
        }
        _ => history.view(),
    };
    let len = match end_before_ns {
        Some(cutoff) => view
            .timestamps()
            .take_while(|timestamp| *timestamp < cutoff)
            .count(),
        None => view.len(),
    };
    if len == 0 {
        return Ok(HistoryResolution::Empty);
    }
    Ok(HistoryResolution::Slice(HistorySlice {
        view,
        start: len.saturating_sub(count),
        end: len,
        use_tick,
    }))
}

#[cfg(test)]
/// 测试用便捷包装: 无记录或 cutoff 过滤后没有可见行时返回 None.
pub(super) fn resolve_history_slice<'a>(
    buffer: &'a HistoryBuffer,
    symbol: &str,
    count: usize,
    end_before_ns: Option<i64>,
    freq: Option<&str>,
) -> crate::error::Result<Option<HistorySlice<'a>>> {
    match resolve_history(buffer, symbol, count, end_before_ns, freq)? {
        HistoryResolution::Slice(slice) => Ok(Some(slice)),
        HistoryResolution::MissingSymbol
        | HistoryResolution::MissingSeries
        | HistoryResolution::Empty => Ok(None),
    }
}
