## A3 Overfitting statistics
Covers: telling a Sharpe ratio earned by skill from one found by trying many strategies and keeping the best: PSR, MinTRL, DSR, PBO and CPCV.
Terms: PSR (probabilistic Sharpe ratio) = probability the true Sharpe is above a benchmark, allowing for sample length, skew and kurtosis; MinTRL (minimum track record length) = rows needed for PSR to reach a confidence level; DSR (deflated Sharpe ratio) = PSR with the benchmark raised to the best Sharpe expected from $N$ trials of noise; PBO (probability of backtest overfitting) = share of train/test splits where the in-sample best is below the median out of sample; CPCV (combinatorial purged cross-validation) = all combinations of test groups, purged and embargoed so no training row overlaps a test label.
Method:
1. All functions take per-period Sharpe. An annual benchmark of 1 on daily data is passed as $1/\sqrt{252} = 0.063$.
2. `probabilistic_sharpe_ratio(pnl, benchmark_sharpe)`: above 0.95 means evidence the Sharpe beats the benchmark.
3. `deflated_sharpe_ratio(pnl, n_trials)` counting everything tried; a DSR under 0.95 means the search explains the Sharpe.
4. `probability_of_backtest_overfitting(pnl_matrix, n_blocks)` on the matrix of all tried strategies: near 0 means the in-sample winner holds up; about 0.5 means picking it tells you nothing; above 0.5 means picking it hurts. A single PBO between about 0.3 and 0.7 is not evidence either way.
5. Score the selection rule on the paths from `combinatorial_purged_cv_splits` and `cpcv_paths`; report the range of path Sharpes.
Calls:
```python
import numpy as np
import pandas as pd
from systematic.advanced import overfitting
generator = np.random.default_rng(0)
trials = pd.DataFrame(generator.normal(0.0, 1.0, size=(1000, 100)))
best_pnl = trials[trials.mean().idxmax()]
psr = overfitting.probabilistic_sharpe_ratio(best_pnl, benchmark_sharpe=0.0)
dsr = overfitting.deflated_sharpe_ratio(best_pnl, n_trials=100)
track_record = overfitting.minimum_track_record_length(best_pnl, benchmark_sharpe=1 / np.sqrt(252), confidence=0.95)
pbo = overfitting.probability_of_backtest_overfitting(trials, n_blocks=10)["pbo"]
splits = overfitting.combinatorial_purged_cv_splits(1000, n_groups=6, n_test_groups=2, embargo=10)
paths = overfitting.cpcv_paths(6, 2)
```
Breaks when: an annual Sharpe is passed where a per-period one is expected; the trial count leaves out discarded ideas; one PBO is trusted (on noise it ranges 0.08 to 0.86 over 20 seeds); CPCV runs without purging and embargo.
On the sample data: the best of 100 noise strategies has an annual Sharpe of 1.92 (1.85 expected), PSR 0.996, DSR 0.543. A real edge (daily Sharpe 0.15) deflates to DSR 0.997, 0.872, 0.571, 0.293 at 1, 10, 100, 1000 trials. MinTRL (`minimum_track_record_length`) at annual Sharpe 1 is 2.7 years, at 0.5 it is 10.8. PBO: zero-mean noise 1.000, real edge 0.048. Algothon z-score window search (10 windows, 1.51 years, no costs): best window 10 at Sharpe 1.31 with standard error 0.82, PSR 0.945, DSR 0.893, MinTRL 1.6 years, PBO 0.671, CPCV path Sharpes 0.29 to 1.01. Every window made money (lowest 0.77): reversion may be real, the choice of window is overfit.
