## 06b The backtest dashboard
Covers: the tables `trade_log`, `round_trips` and `decision_log`, the optional log, the report of `backtest.run_full_backtest`, the plotly charts in `backtest.charts` and the HTML dashboard.
Terms: trade log = one row per trade; round trip = one trade from entry to exit, ending when the position returns to flat or changes sign; decision log = one row per timestamp with price, target, held and traded units and PnL; Sharpe interval = a 95% range for the Sharpe ratio from a block bootstrap of the PnL rows.
Method:
1. The three tables follow the booking of `run_backtest` (lecture 06), so their totals equal its totals.
2. `backtest.set_logging(True)` prints one line per function call, `every_trade=True` adds one line per trade row, and `set_logging(False)` switches it off.
3. The report is a dict with the keys `result`, `metrics`, `sharpe_interval` (`sharpe`, `ci_low`, `ci_high`, `prob_positive`, `block_length`), `trades`, `round_trips`, `asset_pnl`, `log`, `prices`, `positions`, `signals`, `settings`. Every row given is scored, so slice all inputs to start after the warm-up.
4. For a hedged pair, run `round_trips` on the spread with the spread units to get one row per trade. Costs come from the report.
5. Read a report in this order: the Sharpe interval (if it contains 0, stop), PnL before costs against costs, then the average winning against the average losing spread round trip.
6. Each function in `charts` returns one plotly Figure. `save_dashboard` writes a report to one HTML file, `show_dashboard` draws it in the notebook, and `report_from_pnl` makes a report from a PnL series alone.
Calls:
```python
import pandas as pd
from systematic import backtest, data, signals, strategies
from systematic.backtest import charts
pair = data.cointegrated_pair(2000, hedge_ratio=1.5, seed=0)
spread = (pair["A"] - 1.5 * pair["B"]).rename("spread")
spread_zscore = signals.zscore(spread, 100).rename("zscore")
spread_units = strategies.band_state_machine(spread_zscore, 2.0, 0.5)
positions = pd.DataFrame({"A": spread_units, "B": -1.5 * spread_units})
report = backtest.run_full_backtest(pair, positions, signals=spread_zscore, cost_bps=1)
spread_trips = backtest.round_trips(spread, spread_units)
figure = charts.equity_chart(report["result"]["pnl"], report["result"]["gross_pnl"])
late_report = backtest.report_from_pnl(report["result"]["pnl"].iloc[100:])
```
Breaks when: a strategy is judged by its share of winning round trips; per-leg round trips of a hedged pair are read as trade results; `target` and `pnl` on one decision-log row are read as cause and effect (the PnL comes from `held`); the signal passed is not the one the strategy used; warm-up rows are scored; Sharpe ratios with different `periods_per_year` are compared.
On the sample data: planted pair at 1 bp: total 78.122, Sharpe 1.135 on all rows and 1.164 from row 100, interval 0.474 to 1.767, 26 of 27 spread round trips won. Two random walks: total -72.345, interval -1.176 to 0.084, 11 of 18 round trips won. Prosperity basket, window 200: 173.0 before costs, 320.004 of costs, total -147.004, interval -6.189 to 0.667, so no evidence of a profitable strategy.
