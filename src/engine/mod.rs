pub mod core;
#[cfg(feature = "python")]
pub mod python;
pub mod state;
pub mod stop_flag;
pub mod strategy_handler;

pub use core::Engine;
// pub use state::SharedState;

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "python")]
    use crate::model::types::AssetType;
    use crate::model::{PriceBasis, TemporalPolicy};
    #[cfg(feature = "python")]
    use crate::model::Instrument;
    #[cfg(feature = "python")]
    use chrono::NaiveTime;
    use rust_decimal::Decimal;

    #[test]
    fn test_engine_new() {
        let engine = Engine::new();
        assert_eq!(engine.state.portfolio.cash, Decimal::from(100_000));
        assert!(engine.state.order_manager.orders.is_empty());
        assert!(engine.state.order_manager.trades.is_empty());
        assert_eq!(
            engine.execution_policy_core_state.price_basis,
            PriceBasis::Open
        );
        assert_eq!(engine.execution_policy_core_state.bar_offset, 1);
        assert_eq!(
            engine.execution_policy_core_state.temporal,
            TemporalPolicy::SameCycle
        );
    }

    #[cfg(feature = "python")]
    #[test]
    fn test_engine_set_cash() {
        let mut engine = Engine::new();
        engine.set_cash(50000.0);
        assert_eq!(engine.state.portfolio.cash, Decimal::from(50000));
    }

    #[cfg(feature = "python")]
    #[test]
    fn test_engine_add_instrument() {
        use crate::model::instrument::{InstrumentCore, InstrumentKind, ValidationFlags};

        let mut engine = Engine::new();
        let instr = Instrument {
            core: InstrumentCore {
                symbol: "AAPL".to_string(),
                asset_type: AssetType::Stock,
                market: None,
                board: None,
                multiplier: Decimal::ONE,
                margin_ratio: Decimal::ONE,
                tick_size: Decimal::new(1, 2),
                lot_size: Decimal::from(100),
                min_quantity: None,
                quantity_step: None,
                sellable_after_days: Some(1),
                validation: ValidationFlags::default(),
                round_fill_price: None,
                volume_limit_pct: None,
            },
            kind: InstrumentKind::Stock {
                expiry_date: None,
            },
        };
        engine.add_instrument(instr);
        assert!(engine.instruments.contains_key("AAPL"));
    }

    #[cfg(feature = "python")]
    #[test]
    fn test_engine_fee_rules() {
        let mut engine = Engine::new();
        engine.set_stock_fee_rules(0.001, 0.002, 0.003, 5.0);

        // Since market_config is private but used in market_model, we can't check it directly easily
        // unless we expose getters or check behavior.
        // But we can check if it compiles and runs without error.
        // Actually, we can check market_config if we make it pub or add a getter for test.
        // But for now, let's trust the setter sets the internal state.
        // We can verify via commission calculation if we had a way to invoke it without full run.

        // Let's at least verify future fee rules
        engine.set_futures_fee_rules(0.0005, Some("percent".to_string()));
    }

    #[cfg(feature = "python")]
    #[test]
    fn test_engine_timezone() {
        let mut engine = Engine::new();
        engine.set_timezone(3600); // UTC+1
        assert_eq!(engine.timezone_offset, 3600);
        assert!(engine.timezone_name.is_none());
    }

    #[cfg(feature = "python")]
    #[test]
    fn test_engine_timezone_name_respects_dst_by_timestamp() {
        let mut engine = Engine::new();
        engine.set_timezone_name("US/Eastern").unwrap();

        let jan_ts = 1_705_329_000_000_000_000; // 2024-01-15T14:30:00Z
        let jul_ts = 1_721_050_200_000_000_000; // 2024-07-15T13:30:00Z

        assert_eq!(
            engine.local_time_from_ns(jan_ts),
            NaiveTime::from_hms_opt(9, 30, 0).unwrap()
        );
        assert_eq!(
            engine.local_time_from_ns(jul_ts),
            NaiveTime::from_hms_opt(9, 30, 0).unwrap()
        );
    }

    #[cfg(feature = "python")]
    #[test]
    fn preload_history_feeds_window_aggregator_without_dispatch() {
        use crate::model::{Bar, BarExtra};
        use rust_decimal::Decimal;
        let mut engine = Engine::new();
        engine.configure_history_depth(100);
        engine
            .configure_window_subscriptions(vec![(None, "5min".to_string(), None)], Some(1))
            .unwrap();
        let base = 1_704_159_060_000_000_000_i64; // 2024-01-02 09:31:00 +08:00
        let bars: Vec<Bar> = (0..10)
            .map(|i| Bar {
                timestamp: base + i * 60_000_000_000,
                open: Decimal::from(10 + i),
                high: Decimal::from(11 + i),
                low: Decimal::from(9 + i),
                close: Decimal::from(10 + i),
                volume: Decimal::from(1),
                symbol: "X".to_string(),
                extra: BarExtra::default(),
                freq: None,
                interval_start: None,
            })
            .collect();
        let events = engine.preload_history(bars);
        // 返回值是回放序列: 每根基础 bar 之后紧跟它闭合出的窗口 bar,
        // 与实盘 on_bar 先于 on_window_bar 的派发顺序一致。
        let shape: Vec<(i64, Option<String>)> = events
            .iter()
            .map(|b| (b.timestamp, b.freq.clone()))
            .collect();
        assert_eq!(shape.len(), 12);
        let window_at: Vec<usize> = shape
            .iter()
            .enumerate()
            .filter(|(_, (_, f))| f.is_some())
            .map(|(i, _)| i)
            .collect();
        assert_eq!(window_at, vec![5, 11]);
        assert_eq!(shape[5].1.as_deref(), Some("5min"));
        assert_eq!(events[5].close, Decimal::from(14));
        let buffer = engine.history_buffer.read().unwrap();
        let w = buffer
            .get_window_history("X", "5min")
            .expect("预加载必须同时产出窗口历史");
        assert_eq!(w.closes.len(), 2);
        assert_eq!(w.closes[0], 14.0);
        assert!(engine.pending_window_bars.is_empty(), "预加载不派发");
        // 第 10 根(09:40)恰好闭合第二根窗口, 因此不应残留在形成窗口
        assert!(
            engine
                .window_aggregator
                .read()
                .unwrap()
                .current("X", "5min")
                .is_none()
        );
    }

    #[cfg(feature = "python")]
    #[test]
    fn configure_window_subscriptions_rejects_bad_freq() {
        let mut engine = Engine::new();
        assert!(
            engine
                .configure_window_subscriptions(vec![(None, "30s".to_string(), None)], None)
                .is_err()
        );
    }

    #[test]
    fn test_engine_snapshot_serialization() {
        use crate::engine::state::EngineSnapshot;
        use crate::history::HistoryBufferSnapshot;
        use crate::order_manager::OrderManager;
        use crate::portfolio::Portfolio;
        use chrono::NaiveDate;
        use std::collections::HashMap;
        use std::sync::Arc;

        let portfolio = Portfolio {
            cash: Decimal::from(50000),
            positions: Arc::new(HashMap::new()),
            available_positions: Arc::new(HashMap::new()),
        };

        // Test Portfolio
        let encoded_p: Vec<u8> = rmp_serde::to_vec(&portfolio).unwrap();
        let decoded_p: Portfolio =
            rmp_serde::from_slice(&encoded_p).expect("Portfolio deserialize failed");
        assert_eq!(decoded_p.cash, Decimal::from(50000));

        let order_manager = OrderManager::new();
        // Test OrderManager
        let encoded_o: Vec<u8> = rmp_serde::to_vec(&order_manager).unwrap();
        let _decoded_o: OrderManager =
            rmp_serde::from_slice(&encoded_o).expect("OrderManager deserialize failed");

        let snapshot = EngineSnapshot {
            current_time: 123456789,
            portfolio,
            order_manager,
            last_prices: HashMap::new(),
            instruments: HashMap::new(),
            initial_cash: Some(Decimal::from(50000)),
            margin_accrued_interest: Decimal::ZERO,
            margin_daily_interest: Decimal::ZERO,
            history_state: Some(HistoryBufferSnapshot {
                data: HashMap::new(),
                tick_data: HashMap::new(),
                window_data: Vec::new(),
                default_capacity: 3,
            }),
            window_aggregator_state: None,
            strategy_risk_state: Default::default(),
            current_trading_day: Some(NaiveDate::from_ymd_opt(2024, 1, 5).unwrap()),
            last_settled_trading_day: None,
            last_corp_action_date: None,
            session_config: crate::engine::core::SessionConfig {
                sessions: Some(vec![(
                    "au".to_string(),
                    "CN_FUTURES_NIGHT_0230".to_string(),
                )]),
                trading_calendar: Some(vec![NaiveDate::from_ymd_opt(2024, 1, 5).unwrap()]),
                custom_sessions: Some(vec![(
                    "xx".to_string(),
                    vec![crate::calendar::schedule::CustomSegment {
                        start: "21:00".to_string(),
                        end: "02:30".to_string(),
                        session: "continuous".to_string(),
                        anchor: Some("prev".to_string()),
                    }],
                )]),
                calendar_overrides: crate::calendar::trading_calendar::CalendarOverrides {
                    added: vec![NaiveDate::from_ymd_opt(2024, 10, 12).unwrap()],
                    removed: vec![
                        NaiveDate::from_ymd_opt(2024, 10, 1).unwrap(),
                        NaiveDate::from_ymd_opt(2024, 10, 2).unwrap(),
                    ],
                },
            },
            last_event_ts_in_day: Some(123456000),
            order_ledgers: HashMap::new(),
        };

        let encoded: Vec<u8> = rmp_serde::to_vec(&snapshot).unwrap();
        let decoded: EngineSnapshot = rmp_serde::from_slice(&encoded).unwrap();

        assert_eq!(decoded.current_time, 123456789);
        assert_eq!(
            decoded.current_trading_day,
            NaiveDate::from_ymd_opt(2024, 1, 5)
        );
        assert_eq!(decoded.last_settled_trading_day, None);
        assert_eq!(decoded.last_event_ts_in_day, Some(123456000));
        assert_eq!(decoded.session_config, snapshot.session_config);
        assert_eq!(
            decoded.session_config.calendar_overrides.removed,
            vec![
                NaiveDate::from_ymd_opt(2024, 10, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 10, 2).unwrap(),
            ]
        );
        assert_eq!(decoded.portfolio.cash, Decimal::from(50000));
        assert_eq!(decoded.initial_cash, Some(Decimal::from(50000)));
        assert!(decoded.last_prices.is_empty());
        assert!(decoded.instruments.is_empty());
        assert_eq!(
            decoded
                .history_state
                .as_ref()
                .map(|snapshot| snapshot.default_capacity),
            Some(3)
        );
    }

    #[test]
    fn test_engine_state_envelope_round_trip_and_rejects_legacy() {
        use crate::engine::state::{
            ENGINE_STATE_SCHEMA_VERSION, EngineSnapshot, EngineStateDecodeError,
            decode_engine_state, encode_engine_state,
        };
        use crate::portfolio::Portfolio;
        use std::collections::HashMap;
        use std::sync::Arc;

        let snapshot = EngineSnapshot {
            current_time: 123,
            portfolio: Portfolio {
                cash: Decimal::from(50000),
                positions: Arc::new(HashMap::new()),
                available_positions: Arc::new(HashMap::new()),
            },
            order_manager: crate::order_manager::OrderManager::new(),
            last_prices: HashMap::new(),
            instruments: HashMap::new(),
            initial_cash: Some(Decimal::from(50000)),
            margin_accrued_interest: Decimal::ZERO,
            margin_daily_interest: Decimal::ZERO,
            history_state: None,
            window_aggregator_state: None,
            strategy_risk_state: Default::default(),
            current_trading_day: None,
            last_settled_trading_day: None,
            last_corp_action_date: None,
            session_config: Default::default(),
            last_event_ts_in_day: None,
            order_ledgers: HashMap::new(),
        };
        let encoded = encode_engine_state(&snapshot).expect("encode");
        assert_eq!(&encoded[..4], b"AKQS");
        assert_eq!(
            u32::from_le_bytes(encoded[4..8].try_into().unwrap()),
            ENGINE_STATE_SCHEMA_VERSION
        );
        let decoded = decode_engine_state(&encoded).expect("decode");
        assert_eq!(decoded.current_time, 123);
        assert_eq!(decoded.initial_cash, Some(Decimal::from(50000)));

        // 旧版本头: 明确报不支持并带上发现的版本
        let mut old = encoded.clone();
        old[4..8].copy_from_slice(&2u32.to_le_bytes());
        match decode_engine_state(&old) {
            Err(EngineStateDecodeError::Unsupported { found }) => assert_eq!(found, Some(2)),
            other => panic!("expected Unsupported, got {:?}", other),
        }

        // 无头的旧 msgpack 快照
        let legacy = rmp_serde::to_vec(&snapshot).unwrap();
        match decode_engine_state(&legacy) {
            Err(EngineStateDecodeError::Unsupported { found }) => assert_eq!(found, None),
            other => panic!("expected Unsupported, got {:?}", other),
        }

        // 头正确但载荷损坏
        let mut corrupt = encoded.clone();
        corrupt.truncate(10);
        assert!(matches!(
            decode_engine_state(&corrupt),
            Err(EngineStateDecodeError::Corrupt(_))
        ));
    }

    #[test]
    fn test_session_config_custom_sessions_compat() {
        use crate::engine::core::SessionConfig;
        use chrono::NaiveDate;
        let days = Some(vec![NaiveDate::from_ymd_opt(2024, 1, 5).unwrap()]);
        let templates = Some(vec![("rb".to_string(), "CN_FUTURES_NIGHT_23".to_string())]);
        // 旧格式（无 custom_sessions）读入时为 None
        let old: Vec<u8> = rmp_serde::to_vec(&(&templates, &days)).unwrap();
        let decoded: SessionConfig = rmp_serde::from_slice(&old).unwrap();
        assert_eq!(decoded.sessions, templates);
        assert_eq!(decoded.trading_calendar, days);
        assert_eq!(decoded.custom_sessions, None);
        assert!(decoded.calendar_overrides.is_empty());
        // 阶段 7 之前的格式（有 custom_sessions、无 calendar_overrides）读入时修正量为空
        let custom: Option<Vec<(String, Vec<crate::calendar::schedule::CustomSegment>)>> = None;
        let before_overrides: Vec<u8> = rmp_serde::to_vec(&(&templates, &days, &custom)).unwrap();
        let decoded: SessionConfig = rmp_serde::from_slice(&before_overrides).unwrap();
        assert_eq!(decoded.sessions, templates);
        assert!(decoded.calendar_overrides.is_empty());
        // 新格式往返
        let cfg = SessionConfig {
            sessions: Some(Vec::new()),
            trading_calendar: None,
            custom_sessions: Some(vec![(
                "600000".to_string(),
                vec![crate::calendar::schedule::CustomSegment {
                    start: "10:00".to_string(),
                    end: "11:00".to_string(),
                    session: "continuous".to_string(),
                    anchor: None,
                }],
            )]),
            calendar_overrides: crate::calendar::trading_calendar::CalendarOverrides {
                added: vec![NaiveDate::from_ymd_opt(2024, 10, 12).unwrap()],
                removed: vec![NaiveDate::from_ymd_opt(2024, 10, 1).unwrap()],
            },
        };
        let back: SessionConfig = rmp_serde::from_slice(&rmp_serde::to_vec(&cfg).unwrap()).unwrap();
        assert_eq!(back, cfg);
        // 合并后的规格能构造出时段表
        let built =
            crate::calendar::resolver::build_sessions(cfg.session_specs().unwrap()).unwrap();
        assert_eq!(built.len(), 1);
        assert_eq!(built[0].0, "600000");
    }

    /// 订单账本按槽位策略 id 由引擎持有: 上下文重建后仍是同一本账, 并随存档往返。
    #[cfg(feature = "python")]
    #[test]
    fn order_ledger_is_shared_per_slot_and_checkpointed() {
        use crate::model::{Order, OrderSide, OrderType};
        use rust_decimal_macros::dec;
        pyo3::Python::initialize();
        let mut engine = Engine::new();
        let ledger = engine.order_ledger_for("_default");
        let again = engine.order_ledger_for("_default");
        assert!(std::sync::Arc::ptr_eq(&ledger, &again));

        let order = Order::test_new("A", "X", OrderSide::Buy, OrderType::Limit, dec!(100));
        {
            let mut l = ledger.lock().unwrap();
            l.stage_b(
                crate::order_ledger::StageBInput {
                    new_orders: std::slice::from_ref(&order),
                    active: &[],
                    trades: &[],
                    finalized: &[],
                },
                None,
                crate::order_ledger::LedgerLimits {
                    finalized: 10,
                    trade: 10,
                },
            );
        }
        pyo3::Python::attach(|py| {
            let bytes = engine.get_state_bytes(py).unwrap();
            let mut restored = Engine::new();
            restored.load_state_bytes(&bytes).unwrap();
            let l = restored.order_ledger_for("_default");
            let l = l.lock().unwrap();
            assert_eq!(l.find("A", &[]).map(|o| o.id), Some("A".to_string()));
        });
    }
}
