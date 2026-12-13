## 07 Validation
Covers: selection luck, time-ordered splits, grid search, walk-forward with embargo, block bootstrap intervals, paired bootstrap, Monte Carlo on resampled prices. Purging is not taught.
Terms: in-sample = data used for any choice; out-of-sample = data no choice saw; multiple testing = trying $k$ options and reporting the best; Bonferroni = use confidence $1 - 0.05/k$; embargo = rows skipped between train and test; block bootstrap = resample runs of $b$ consecutive rows, keeping autocorrelation inside each run.
Method:
1. No-edge Sharpe noise: $\text{sd}(\hat{S}) \approx \sqrt{N/n}$. Compare a winner with the best of $k$ coin flips.
2. Never shuffle: a shuffled test row has a nearly equal train neighbour. Use `validation.train_test_split_time` (first `train_frac` of rows).
3. `validation.grid_search` picks the winner on train (`warmup` rows unscored) and runs it on test once. A sharp peak or a winner on the grid edge is suspect.
4. `validation.walk_forward_backtest`: rolling or `expanding=True` folds; stitched out-of-sample PnL in `["pnl"]`, fold table in `["folds"]`. Read `train_metric`: a grid returns a winner even when all lose.
5. Embargo $e \ge H$ when a target looks $H$ rows ahead (`embargo=` in `walk_forward_splits`).
6. i.i.d. bootstrap understates the spread by $\sqrt{(1+\phi)/(1-\phi)}$ on an AR(1). Block length $n^{1/3}$ (`choose_block_length`). Interval includes 0: no edge shown.
7. Compare two settings with `backtest.paired_bootstrap` (same blocks for both); `prob_a_beats_b` of 0.97 or more is decent evidence.
Calls:
```python
import numpy as np
import pandas as pd
from systematic import backtest, data, signals, validation
def pair_strategy(prices, window=100, entry=2.0):
    spread_zscore = signals.zscore(prices["A"] - 1.5 * prices["B"], window)
    units = pd.Series(np.nan, index=prices.index)
    units[spread_zscore > entry] = -1.0
    units[spread_zscore < -entry] = 1.0
    units[spread_zscore.abs() < 0.5] = 0.0
    units = units.ffill().fillna(0.0)
    return pd.DataFrame({"A": units, "B": -1.5 * units})
pair = data.cointegrated_pair(2000, hedge_ratio=1.5, seed=0)
grid = {"window": [50, 100, 200], "entry": [1.5, 2.0, 2.5]}
walk = validation.walk_forward_backtest(pair_strategy, grid, pair, train_len=500,
                                        test_len=250, cost_bps=1, warmup=200)
interval = backtest.bootstrap_sharpe_ci(walk["pnl"])
```
Breaks when: sklearn `train_test_split` (shuffles by default); tweaking after seeing test; reporting the winner's in-sample number; anything fitted on all rows; i.i.d. bootstrap on autocorrelated PnL; very short test folds (costs understated); Monte Carlo block joins break cointegration (pessimistic for pairs).
On the sample data: best of 100 coin flips: Sharpe 2.03 on 500 rows, -1.09 on the next 500. Shuffled split error 0.81 against 15.72 time-ordered. Grid on two random walks: train 1.58, test -0.47. Planted pair: walk-forward 0.93 against 1.41 in-sample; interval 0.19 to 1.61; window 100 vs 50 `prob_a_beats_b` 0.53. Prosperity basket at 1 bp: every fold's train Sharpe negative, loss 132.95, daily Sharpe -3.62, interval -7.93 to 0.36; at 0 bp 43.50, interval -3.27 to 5.52.
