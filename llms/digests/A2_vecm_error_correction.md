## A2 VECM error correction
Covers: the vector error correction model (VECM) for two or more cointegrated prices: which combinations are stationary ($\beta$), how fast each asset corrects towards them ($\alpha$), and a trading signal from the model's forecast of each asset's next change.
Terms: cointegration rank $r$ = number of independent stationary combinations; $\beta$ (`hedge_portfolios`) = weights of each stationary combination, normalised to an identity block; $\alpha$ (`adjustment_speeds`) = how much each asset moves per unit of spread, negative on the asset that corrects; $\Pi = \alpha\beta^\top$ = the matrix that links today's spread to tomorrow's changes; $c$ (`constants`) = minus the long-run level of each spread.
Method:
1. Check each price is a random walk (ADF does not reject), then find the rank with `johansen_test` (trace statistic above the 95% critical value means reject "rank at most $r$").
2. `fit_vecm(prices, rank)` gives $\beta$, $\alpha$, $c$ and the spreads. The asset with negative $\alpha$ is the one that does the correcting; $\alpha$ near 0 means it does not respond.
3. The spread's half-life comes from $\beta^\top\alpha$.
4. `error_correction_signal(prices, rank, window)` refits on a rolling window of past rows and forecasts each asset's change; trade in the direction of the forecast.
5. Treat a rank found by Johansen as a candidate: it over-detects on finite samples.
Calls:
```python
from systematic import data, stats_tests
from systematic.advanced import vecm
pair = data.cointegrated_pair(n_steps=1000, hedge_ratio=1.5, half_life=20.0, seed=0)
johansen = stats_tests.johansen_test(pair)
model = vecm.fit_vecm(pair, rank=johansen["rank"])
beta, alpha = model["hedge_portfolios"], model["adjustment_speeds"]
constants, spreads = model["constants"], model["spreads"]
signal = vecm.error_correction_signal(pair, rank=1, window=250)
panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv").drop(columns="ALGO")
screen = stats_tests.find_cointegrated_pairs(panel.iloc[:250], fdr=0.10)
```
Breaks when: statsmodels VECM with `k_ar_diff=0` misaligns rows (the library uses at least 1 lag in the rank test); the rank is trusted without a planted check; $c$ is read as the level instead of minus the level; a slow speed makes $c$ poorly determined; the signal is fitted on the rows it trades.
On the sample data: a random walk gives ADF p 0.982; a cointegrated spread gives 0.002 against 0.891 for independent walks. Planted three-asset system: trace 64.67 against 29.80 and 3.78 against 15.49, so rank 1; $\alpha_X$ $-0.126$ (planted $-0.129$); half-life 5.6 (planted 5). For the last null the library compares with 8.19, not 3.84. Over-detection: on 3 independent walks rank of at least 1 is found 7.0% of the time with the library and 9.7% with statsmodels at 0 lags, against a nominal 5%. Signal Sharpe 1.44 on the planted relation, 0.02 on walks. Real panel: of 1,225 pairs screened on the first 250 days only AENO/NWIG passes (adjusted p 0.053655 at 10% FDR); its $\beta$ and $\alpha$ differ between halves, and window 60, 120, 200 give Sharpe 0.17, 3.18, 2.36. A lead, not a result.
