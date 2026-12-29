use super::*;

impl StrategyContext {
    pub fn update_state(&mut self, update: ContextUpdate) {
        self.cash = update.cash;
        self.previous_cash = update.previous_cash;
        self.positions = update.positions;
        self.available_positions = update.available_positions;
        self.position_entry_prices = update.position_entry_prices;
        self.last_prices = update.last_prices;
        self.session = update.session;
        self.current_time = update.current_time;
        self.active_orders_arc = update.active_orders.clone();
        self.closed_trades = update.closed_trades;

        self.recent_trades = update.recent_trades;
        self.recent_rejected_orders = update.recent_rejected_orders;
        self.recent_expired_orders = update.recent_expired_orders;
        self.recent_finalized_orders = update.recent_finalized_orders;
        self.recent_expiry_events = update.recent_expiry_events;
        self.account_equity = update.account_equity;
        self.account_market_value = update.account_market_value;
        self.account_notional_value = update.account_notional_value;
        self.account_used_margin = update.account_used_margin;
        self.account_unrealized_pnl = update.account_unrealized_pnl;
        self.account_maintenance_ratio = update.account_maintenance_ratio;
        self.account_short_market_value = update.account_short_market_value;
        (self.frozen_cash_inputs, self.frozen_cash_value) = update.account_frozen_cash.into_state();
        self.previous_account_equity = update.previous_account_equity;
        self.previous_account_market_value = update.previous_account_market_value;
        self.previous_account_notional_value = update.previous_account_notional_value;
        self.previous_account_used_margin = update.previous_account_used_margin;
        self.previous_account_unrealized_pnl = update.previous_account_unrealized_pnl;
        self.previous_account_maintenance_ratio = update.previous_account_maintenance_ratio;
        self.margin_accrued_interest = update.margin_accrued_interest;
        self.margin_daily_interest = update.margin_daily_interest;
        self.trading_day = update.sessions.trading_day;
        self.sessions = update.sessions;
        self.stats_state = update.stats_state;
        self.stats_equity = update.stats_equity;

        self.hold_order_events = false;

        // Reset accumulators
        self.orders.clear();
        self.canceled_order_ids.clear();
        self.noted_oco_pairs.clear();
        self.pre_rejected_order_ids.clear();
        self.timers.clear();

        // Reset Arc accumulators (internal mutability)
        if let Ok(mut orders) = self.orders_arc.write() {
            orders.clear();
        }
        if let Ok(mut canceled) = self.canceled_order_ids_arc.write() {
            canceled.clear();
        }
        if let Ok(mut timers) = self.timers_arc.write() {
            timers.clear();
        }
    }
}
