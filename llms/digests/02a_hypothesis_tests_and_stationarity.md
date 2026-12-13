## 02a Hypothesis tests and stationarity
Covers: p-values, errors and power; stationarity and unit roots; the ADF and KPSS tests and how to combine them.
Terms: null $H_0$ = the no-effect claim tested; p-value = probability under $H_0$ of a statistic at least this extreme, not the probability $H_0$ is true; type I error = rejecting a true $H_0$ (rate at most $\alpha$); power = chance of rejecting when a given effect is real; stationary = constant mean, finite constant variance, autocovariance depends only on the lag; unit root = AR(1) with $\phi = 1$, a random walk, variance $t\,\sigma_\varepsilon^2$; half-life = $\ln 0.5 / \ln \phi$.
Method:
1. ADF regresses $\Delta y_t$ on $y_{t-1}$ plus lagged changes (lags by AIC, max from the Schwert rule). $H_0$: unit root ($\gamma = \phi - 1 = 0$). Reject when p < 0.05: evidence of mean reversion. Its statistic follows the Dickey-Fuller distribution (5% point $-2.86$), not the t-table ($-1.65$).
2. KPSS: $H_0$: stationary. A small p-value is evidence AGAINST stationarity; `rejects_null` has the opposite sense to `adf_test`. The p-value is only tabulated between 0.01 and 0.10: when `p_value_is_bound` is True, 0.01 means at most 0.01, 0.1 means at least 0.1.
3. `stationarity_check` gives a quadrant: ADF rejects and KPSS does not = stationary (go to half-life and backtest); ADF fails and KPSS rejects = unit root (use returns or find a cointegrated partner); both reject = conflicting (often a level shift, plot it); neither rejects = low power (usually too little data, not proof of stationarity).
Calls:
```python
from systematic import data, orderbook
from systematic import stats_tests
spread = data.ou_process(1000, half_life=20, seed=1)
adf = stats_tests.adf_test(spread)        # stat, p_value, rejects_null, verdict, n_lags_used, critical_values
kpss = stats_tests.kpss_test(spread)      # same keys plus p_value_is_bound
both = stats_tests.stationarity_check(spread)
print(adf["p_value"], kpss["p_value"], kpss["p_value_is_bound"], both["quadrant"])
```
Breaks when: ADF without lags on tick data (bouncing random walks rejected 38% of the time, 6.0% with AIC lags); slow reversion (500 points, ADF rejects 71% at half-life 20, 24% at 50, 10% at 100); a structural break fools both tests; reading a large ADF p-value as proof of a random walk; ADF on a spread whose hedge ratio came from the same data (use Engle-Granger, 02b); ADF on returns says nothing about prices.
On the sample data: Prosperity basket premium (PICNIC_BASKET1 minus 6 CROISSANTS, 3 JAMS, 1 DJEMBES, 2,000 ticks): ADF $\tau = -1.09$, 1 lag, p 0.719; KPSS $\eta = 5.19$, p at most 0.01; quadrant unit root; half-life estimate 257 ticks. No evidence it reverts on this day. Planted half-life 20 series: ADF p 0.0016, quadrant stationary.
