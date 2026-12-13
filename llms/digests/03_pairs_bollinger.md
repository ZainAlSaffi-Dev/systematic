## 03 Pairs trading with Bollinger bands
Covers: the full pairs trade on a spread $A_t - \hat\beta B_t$: hedge ratio by OLS, rolling z-score and Bollinger bands, an entry/exit state machine, share sizing, and the checks that expose a false edge.
Terms: hedge ratio $\hat\beta$ = OLS slope of A on B, $\mathrm{Cov}(A,B)/\mathrm{Var}(B)$, fitted on price levels, not symmetric (B on A is not $1/\hat\beta$); spread = $A_t - \hat\beta B_t$, the value of long 1 A, short $\hat\beta$ B; z-score = (spread minus rolling mean) over rolling std, window $w$; Bollinger bands = rolling mean $\pm k$ rolling std, the same rule as $|z| > k$; hysteresis = separate entry and exit levels; control group = the same procedure run on pairs the screen rejected.
Method:
1. Split in time; fit everything on train. Test the pair with `engle_granger_test` (lecture 02b).
2. `ols_hedge_ratio(train A, train B)`, passed in as a number. A negative ratio for co-moving assets means the fit is junk.
3. `pairs_bollinger`: rolling z-score of the spread into `band_state_machine`: flat and $z > z_{entry}$ go short ($-1$); $z < -z_{entry}$ go long; close a short at $z \le z_{exit}$, a long at $z \ge -z_{exit}$; flip if it crosses the far band; NaN keeps state. Needs $z_{entry} > z_{exit} \ge 0$.
4. Shares: A $= u q_t$, B $= -\hat\beta u q_t$; PnL equals held spreads times the change in spread.
5. Many pairs: `find_cointegrated_pairs` on train rows (Benjamini-Hochberg), then compare top-ranked with bottom-ranked pairs, then walk-forward (`rolling_hedge_ratio` for the hedge).
Calls:
```python
from systematic import backtest, data, signals, stats_tests, strategies, validation

pair = data.cointegrated_pair(2000, hedge_ratio=1.5, half_life=20, seed=0)
train, test = validation.train_test_split_time(pair, train_frac=0.5)
print(stats_tests.engle_granger_test(train["A"], train["B"])["verdict"])
hedge_ratio = signals.ols_hedge_ratio(train["A"], train["B"])
positions = strategies.pairs_bollinger(test, "A", "B", hedge_ratio=hedge_ratio,
                                       window=50, entry_z=2.0, exit_z=0.5)
result = backtest.run_backtest(test, positions, cost_bps=1)
print(backtest.performance_metrics(result["pnl"].iloc[50:]))
```
Breaks when: wrong-sign hedge ($A + \hat\beta B$, from `abs()` of a ratio) gives a random walk; `hedge_ratio=None` fits on the traded rows (look-ahead); window too short: $|z| \le (w-1)/\sqrt{w}$, so $w \le 5$ never reaches 2; no stop-loss; trends; constant patches give infinite $z$; warm-up rows counted; returns measured on net instead of gross value; screening without correction or control group.
On the sample data: planted pair (seed 0): $\hat\beta = 1.479$ (true 1.5); state machine 21 trades vs 38 memoryless; test `total_pnl` 49.79, `sharpe` 1.468. Wrong sign: spread std 36.61 vs 3.57, ADF p 0.72, loses 12.91. Test-fitted ratio 1.441 inflates PnL to 58.6. Algothon: 1,225 pairs, 67 with $p < 0.05$ (61 by luck), 0 pass FDR. SMAH/ILVX $\hat\beta = 1.449$, test Sharpe 2.78, but bottom-20 pairs returned 5.1% vs 0.2% for top-20, so the screen is not the source; walk-forward Sharpe 0.47.
