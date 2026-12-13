## 02b Cointegration
Covers: spurious regression; Engle-Granger for two assets; Johansen for several; a borderline real pair.
Terms: spurious regression = a "significant" OLS slope between unrelated random walks; $I(1)$ = has a unit root but its changes are stationary; cointegrated = two or more $I(1)$ prices with a mix $A_t - \beta B_t$ that is stationary; hedge ratio $\beta$ = units of B per unit of A; VECM = $\Delta X_t = c + \Pi X_{t-1} + \sum_i \Gamma_i \Delta X_{t-i} + \varepsilon_t$ with $\Pi = \alpha\beta^\top$; rank $r$ of $\Pi$ = number of independent stationary mixes; $\alpha$ = adjustment speeds.
Method:
1. Never judge a pair by correlation or a levels regression: 91% of independent random-walk pairs give $|t| > 1.96$ in levels (4.8% in changes); unrelated pairs can show correlation 0.90.
2. Engle-Granger: OLS of A on B for $\hat\beta$, then ADF on the residual. $H_0$: no cointegration. Reject when p < 0.05. Critical values are stricter than ADF (5% about $-3.34$, not $-2.86$) because OLS made the residual look stationary; plain ADF on that residual gave 14% false positives, Engle-Granger 6%.
3. Plain ADF is correct only when the weights are fixed in advance (basket definition), not fitted.
4. Johansen: test rank 0, then rank at most 1, and so on; the rank is the FIRST row whose trace statistic is at or below its 95% critical value. `p_value` is NaN. Rank 0 means the weights are noise; rank $N$ means each series looks stationary alone, not cointegration. The last row uses 8.19 (squared Dickey-Fuller), not 3.84.
Calls:
```python
from systematic import data
from systematic import stats_tests
pair = data.cointegrated_pair(1000, hedge_ratio=1.5, seed=0)
engle_granger = stats_tests.engle_granger_test(pair["A"], pair["B"])
print(engle_granger["p_value"], engle_granger["hedge_ratio"], engle_granger["naive_adf_p_value"])
basket = data.etf_basket(1000, seed=2)[["ETF", "X", "Y", "Z"]]
johansen = stats_tests.johansen_test(basket, det_order=0, k_ar_diff=1)
print(johansen["rank"], johansen["trace_stats"], johansen["critical_values_95"], johansen["hedge_weights"])
print(stats_tests.stationarity_check(johansen["spread"])["quadrant"])
```
Breaks when: order matters (A on B differs from B on A; put the asset you hold one unit of first); the hedge ratio is fitted on the whole sample, so backtesting on it is look-ahead (fit on a training window); cointegration can break; Johansen over-detects the rank on finite samples (true rank 1 on 8 `etf_basket` seeds: 3, 2, 1, 2, 1, 1, 1, 1), so trust the first vector more than the rank and check its `spread` with `stationarity_check`; `k_ar_diff=0` raises ValueError.
On the sample data: planted pair $\hat\beta = 1.479$ (true 1.5), p 0.0076 (naive ADF 0.0015). Prosperity basket vs component value: p 0.37, hedge ratio $-0.150$, meaningless. Johansen on the four Prosperity mids: rank 0 (30.9 below 47.9). ADF, Engle-Granger and Johansen agree: one day does not show the basket tied to its components. OAK and ELM (anonymised practice data, 25,383 5-minute rows): Engle-Granger hedge ratio 0.8334, p 0.0458 (plain ADF 0.0120), Johansen rank 1 (18.2499 vs 15.4943), borderline; with frozen rows removed (lecture 09) p becomes 0.0641.
