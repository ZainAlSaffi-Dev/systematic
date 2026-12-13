## 06 Backtesting
Covers: how `backtest.run_backtest` books PnL from target positions, costs and limits; the `backtest.performance_metrics` numbers; the perfect-foresight ceiling.
Terms: position $q_t$ = signed units held after trading at row $t$; trade = $q_t - q_{t-1}$, with $q_{-1}=0$; look-ahead bias = a decision using data not available when it was made; basis point (bp) = $1/10\,000$; turnover = $|q_t - q_{t-1}|\,p_t$, money traded; max drawdown = worst fall of equity below its running peak (peak floored at 0); capture ratio = strategy PnL over ceiling PnL.
Method:
1. A strategy returns target positions, same shape as prices, from rows up to $t$ only. NaN positions are refused: `.fillna(0)`.
2. Booking: clip to $\pm$`max_position` per asset, then $\text{PnL}_t = q_{t-1}(p_t - p_{t-1}) - |q_t - q_{t-1}|\,p_t\,c/10\,000$, $c$ = `cost_bps`. The one-row shift is inside. Equity is the cumsum in money, never compounded. Columns: `gross_pnl`, `cost`, `pnl`, `equity`, `turnover`.
3. Set `cost_bps` at least the half-spread in bp of the mid.
4. Score after the longest rolling window. Keys: `total_pnl`, `mean_pnl`, `std_pnl` (ddof 1), `sharpe` $=\sqrt{N}\bar{x}/s$ with $N$ = `periods_per_year` (0 if $s=0$), `max_drawdown` (positive), `hit_rate` (positive share of nonzero-PnL rows), `n_periods`. Turnover: sum the `turnover` column.
5. Tick data: `periods_per_year` = ticks per day (10,000 for Prosperity), a daily Sharpe. Daily Sharpe above 3 or 4: look for a missing shift. $\sqrt{N}$ assumes independent rows; autocorrelated PnL inflates it.
Calls:
```python
import numpy as np
import pandas as pd
from systematic import backtest, data, signals
pair = data.cointegrated_pair(2000, hedge_ratio=1.5, seed=0)
spread_zscore = signals.zscore(pair["A"] - 1.5 * pair["B"], 100)
spread_units = pd.Series(np.nan, index=pair.index)
spread_units[spread_zscore > 2.0] = -1.0
spread_units[spread_zscore < -2.0] = 1.0
spread_units[spread_zscore.abs() < 0.5] = 0.0
spread_units = spread_units.ffill().fillna(0.0)
positions = pd.DataFrame({"A": spread_units, "B": -1.5 * spread_units})
result = backtest.run_backtest(pair, positions, cost_bps=1)
metrics = backtest.performance_metrics(result["pnl"].iloc[100:], periods_per_year=252)
legs = backtest.per_asset_pnl(pair, positions, cost_bps=1).sum()
ceiling = backtest.perfect_foresight_positions(pair, max_position=1.0)
```
Breaks when: positions shifted again before the call (one row late); the signal uses `shift(-1)`, `center=True` or a full-sample mean; trades passed as positions; zero costs; per-asset `max_position` breaks a hedge ratio; per-order fees (not modelled); one `cost_bps` for legs with different spreads; legs judged alone; hedge ratio or window chosen on the same data.
On the sample data: follow-the-last-move on a random walk: equity -7.9 honest, 782.4 without the shift (the sum of absolute moves). Planted pair at 1 bp: 78.12, Sharpe 1.16, max drawdown 12.19, hit rate 0.544, 1,900 rows; 79.39, 73.07, 54.11 at 0, 5, 20 bp; 1.6% of a ceiling of 5,004.3. Prosperity basket, window 200: 173.0 at 0 bp (daily Sharpe 3.79), -147.0 at 1 bp (-2.93); the window was picked in-sample.
