## 02c Diagnostics and multiple testing
Covers: Hurst, variance ratio, Ljung-Box, Jarque-Bera; Benjamini-Hochberg; the pair screen and the tradeable-spread flow.
Terms: Hurst $H$ = slope of log std of $\tau$-step moves against $\log\tau$, 0.5 random walk, below 0.5 mean-reverting, no p-value; variance ratio $VR(q)$ = variance of $q$-step moves over $q$ times 1-step variance, 1 under a random walk; Ljung-Box $Q$ = weighted sum of squared autocorrelations up to lag $h$, compared with $\chi^2_h$; excess kurtosis = kurtosis minus 3, above 0 means fat tails; FDR = expected fraction of false discoveries among kept results.
Method:
1. Variance ratio: $H_0$ random walk. Reject and $VR < 1$ = reversal at horizon $q$ (default 10); `p_value` is the heteroskedasticity-robust $z^*$ (13.0% vs 4.8% false rejections under switching volatility).
2. Ljung-Box: $H_0$ no autocorrelation up to `lags` (default Schwert rule). Run on changes or residuals, never levels; gives no direction. Jarque-Bera: $H_0$ normal.
3. Many tests: count every test run. Use `benjamini_hochberg`; rank $k$ passes if $p_{(k)} \le kq/m$, keep all ranks up to the largest pass. Bonferroni ($\alpha/m$) loses real effects.
4. Flow: cointegration test, BH if screened, `stationarity_check` ("stationary" only), half-life fits holding period and under a tenth of the sample, Hurst below 0.5 and VR below 1, then out-of-sample backtest with costs.
Calls:
```python
import numpy as np
from systematic import data
from systematic import stats_tests
spread = data.ou_process(1000, half_life=20, seed=1)
print(stats_tests.hurst_exponent(spread, max_lag=50)["hurst"], stats_tests.variance_ratio_test(spread, lag=10)["variance_ratio"])
changes = spread.diff().dropna()
print(stats_tests.ljung_box_test(changes)["p_value"], stats_tests.normality_test(changes)["excess_kurtosis"])
panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv")
battery = stats_tests.run_test_battery(np.log(panel))
print(stats_tests.benjamini_hochberg(battery["adf_p_value"], fdr=0.05)["n_discoveries"])
pairs = stats_tests.find_cointegrated_pairs(panel[panel.columns[1:21]], fdr=0.10)
print(pairs[pairs["passes_fdr"]])
```
Breaks when: Hurst slope of std multiplied by 2 (random walk reads 1.11); Hurst on returns; Hurst on 50 random walks ranges 0.36 to 0.59; scanning VR lags and reporting the best; Ljung-Box or Jarque-Bera on levels; price changes on a price that doubles fake autocorrelation and fat tails (use log returns); correcting only over kept tests; checking a spread on the rows that fitted its hedge ratio; `kpss_p_value` small means NOT stationary.
On the sample data: 45 of 1,000 random walks pass ADF at 0.05, 0 survive BH. Planted mix: raw keeps 138 (40 false), BH 85 (2 false). Prosperity premium: Hurst 0.47, $VR(10) = 0.70$ with p 0.0001 (short-term reversal, not a stable mean; still unit root). Algothon battery on log prices: 45 unit root, 4 conflicting, 2 low power; nothing survives BH in any column. Pair screen of 190 pairs: 8 raw passes (9.5 expected), only AENO/NWIG survives FDR 0.10 (adjusted p 0.0004, hedge ratio 0.9048, half-life 3.5117); hedge ratio 0.65 in the first half, 0.88 in the second; with the first-half ratio the second-half spread is unit root (ADF p 0.14).
