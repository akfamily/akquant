# 市场规则与默认值

`run_backtest` 不传任何参数时是“无摩擦”回测：佣金、印花税都是 0，最小交易单位是 1；交易制度按市场/资产类别推导（CN 市场股票/基金默认 T+1，其余默认 T+0）。做 A 股回测时，应该传 `broker_profile` 或显式设置费率。`run_live` 的 `paper` 模式默认费率同样为 0，并接受同一个 `broker_profile` 解析参数；显式参数优先于模板。

## 默认值

| 参数 | 默认 |
|---|---|
| `initial_cash` | 100000 |
| `commission_rate` / `stamp_tax_rate` / `min_commission` | 0 |
| `default_sellable_after_days` | 不传：按 `market`（显式 / 代码后缀 / 中国时区兜底）解析，CN 市场 STOCK/FUND 默认 T+1，其余 T+0 |
| `lot_size` | 1 |
| `timezone` | `Asia/Shanghai` |
| 成交量限制 | 不限制 |

## A 股：用券商模板

`broker_profile="cn_stock_standard"` 的设置是：佣金 0.0003、最低 5 元，印花税 0.0005（只在卖出时收），过户费 0.00001，滑点 0.02%，`lot_size` 100，单笔成交不超过当根 bar 成交量的 20%（超出部分转为部分成交）。模板只负责费率与执行成本，不包含交易制度。另外两个模板是 `cn_stock_t1_low_fee` 和 `cn_stock_sim_high_slippage`。显式传入的参数优先于模板。

```json
{"broker_profile": "cn_stock_standard", "initial_cash": 1000000}
```

- **印花税**：模板按每笔卖出的成交日查时间表，2023-08-28 之前 0.001，当日起 0.0005，跨这一天的回测不用手工分段。显式传 `"stamp_tax_rate"` 时全程用该固定税率、不查表。
- **T+1**：CN 市场股票/基金默认 T+1，当日买入当日不能卖出，卖单会被拒，原因写在 `orders` 明细的 `reject_reason` 里。按品种用 `InstrumentConfig(symbol=..., market="CN"|"HK"|"US"|"OTHER", sellable_after_days=0|1)` 覆盖（0=T+0，1=T+1，仅 STOCK/FUND 可设 1）；市场归属优先取显式 `market`，其次代码后缀（`.SH`/`.SZ`/`.BJ` -> CN，`.HK` -> HK），最后才按时区兜底。也可用 `default_sellable_after_days=0` 覆盖整次运行的默认值；同一次回测可混合 T+0 与 T+1。
- **手数**：`lot_size` 为 100 时，买单数量必须是 100 的整数倍，否则会被拒；`order_target_*` 和 sizer 会自动向下取整到整手。
- 拒单不会抛异常，回测会照常跑完。用 `get_run_details(run_id, "orders")` 查看 `status` 和 `reject_reason`。

## 期货

一期 MCP 的 `config` 不开放期货合约参数（合约乘数、保证金率等）。期货回测请直接写脚本调用 `run_backtest`，相关参数用 `search_api("futures")` 或 `search_api("margin")` 查询。
