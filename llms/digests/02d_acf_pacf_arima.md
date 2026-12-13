## 02d ACF, PACF and ARIMA
Covers: lag-by-lag memory; fitting and checking ARIMA; forecasts; the Granger test (section 13); `plots.plot_series_summary` (section 14).
Terms: autocorrelation at lag $k$ = sum of deviation times deviation $k$ rows earlier over the sum of squared deviations; band = $\pm 1.96/\sqrt{n}$, 1 bar in 20 outside on white noise; PACF at lag $k$ = weight on lag $k$ with shorter lags included; MA($q$) = weights on past shocks; ARIMA($p$, $d$, $q$) = ARMA on the series differenced $d$ times; ARIMA(1, 0, 0) = the OU model; BIC = $m \ln n - 2\ln L$, lower is better.
Method:
1. Choose $d$ with ADF: prices 1, a cointegrated spread 0. ACF near $-0.5$ at lag 1 after differencing = one difference too many.
2. AR($p$): ACF tails off, PACF cuts off after $p$. MA($q$): the reverse. ARMA: both tail off. Price: ACF near 1 at every lag.
3. Fit orders 0 to 2, keep the lowest BIC (on 20 white-noise series AIC picked a model 4 times, BIC never); gaps under about 2 do not separate models; residuals must pass Ljung-Box; a weight whose interval contains 0 is not shown.
4. A one-row forecast explains $1 - \sigma^2/\text{variance}$ ($\rho_1^2$ for an AR(1)). Compare the predicted move with the half spread.
5. Granger: $H_0$ every driver weight is 0 (driver's past adds nothing beyond the target's own). Small p = helps predict, not causes. Test both directions, on changes; read `extra_r_squared` for size.
Calls:
```python
import matplotlib
matplotlib.use("Agg")
from statsmodels.tsa.arima.model import ARIMA
from systematic import data, orderbook, plots
from systematic import stats_tests
spread = data.ou_process(1000, half_life=20, seed=1)
fitted = ARIMA(spread.to_numpy(), order=(1, 0, 0)).fit()
print(fitted.params, fitted.conf_int(), fitted.bic, stats_tests.ljung_box_test(fitted.resid)["p_value"])
book_path = data.SAMPLE_DIR / "prosperity_basket_day.csv"
mids = {name: orderbook.mid_price(data.load_order_book(book_path, name)) for name in ["PICNIC_BASKET1", "CROISSANTS", "JAMS", "DJEMBES"]}
basket = mids["PICNIC_BASKET1"].diff().dropna()
contents = (6 * mids["CROISSANTS"] + 3 * mids["JAMS"] + mids["DJEMBES"]).diff().dropna()
granger = stats_tests.granger_causality_test(contents, basket, lags=1)
summary = plots.plot_series_summary(basket, lags=20, window=50)
print(granger["p_value"], granger["extra_r_squared"], summary.loc["excess kurtosis", "value"])
```
Breaks when: Granger on price levels (unrelated walks rejected 18.8%); same-row link plus recording error rejects 95.5% with no lead; fitting and judging on the same rows; `plot_series_summary` on a price without `from_prices=True`; its histogram and kurtosis are not valid on tick changes.
On the sample data: planted AR(2) 0.5, 0.3 fitted as 0.5175, 0.2859. AENO daily returns: BIC and AIC choose (0, 0), Ljung-Box p 0.0517, no usable memory. CROISSANTS tick changes: ACF $-0.1688$ at lag 1, MA(1) predicted move 0.0552 vs half spread 0.6112. AENO/NWIG spread: AR(1) weight 0.8214 (`fit_ou` 0.8209). Basket past predicts contents changes: p 0.0013, extra share 0.0051; reverse p 0.0608. Predicted move 0.17 vs cost 6.71, about a fortieth. Same-row link plus bid-ask bounce gives the same rejection; no lead is claimed.
