## 04 Ornstein-Uhlenbeck
Covers: the OU (mean-reverting AR(1)) model of a spread, fitted by OLS of today on yesterday, giving a mean, a half-life and an equilibrium std for constant bands and holding times.
Terms: AR(1) = $X_t = c + \phi X_{t-1} + \varepsilon_t$; persistence $\phi$ = share of the gap from the mean kept each row ($\phi = 1$ is a random walk); mean $\mu = c/(1-\phi)$; OU SDE = $dX_t = \theta(\mu - X_t)dt + \sigma dW_t$, sampled per row it is the AR(1) with $\phi = e^{-\theta}$; half-life $h = -\ln 2/\ln\phi$ rows; equilibrium std $\sigma_{eq} = \sigma_\varepsilon/\sqrt{1-\phi^2}$; shock size $\sigma_\varepsilon$ = residual std (`sigma`); OU z-score = $(X_t - \mu)/\sigma_{eq}$.
Method:
1. Run ADF first; `fit_ou` alone cannot tell $\phi$ = 0.99 from 1.
2. `ou.fit_ou(train_spread)` on train only (needs at least 10 values, no NaNs). $\phi \ge 1$ gives `half_life` inf, `mean` nan; $\phi \le 0$ gives `half_life` 0.
3. Accept only a half-life well under a third of the sample (want 10 to 20 half-lives) and shorter than you can hold.
4. Bands: `ou_bands` gives $\mu \pm k\sigma_{eq}$, constant. Trade `ou_zscore` with `band_state_machine` (exit 0), or `pairs_ou` on two legs.
5. Expected holding time $h\log_2(z_{in}/z_{out})$; exit 0 gives infinity, use e.g. 0.25.
6. Check: `simulate_ou` with the fit's `sigma` (not `equilibrium_std`) should look like the real spread.
Calls:
```python
from systematic import backtest, data, ou, stats_tests, strategies

spread = data.ou_process(5000, half_life=20, mean=3.0, vol=1.0, seed=1)
train_spread, test_spread = spread.iloc[:2500], spread.iloc[2500:]
print(stats_tests.adf_test(train_spread)["verdict"])
train_fit = ou.fit_ou(train_spread)  # mean, persistence, half_life, sigma, equilibrium_std
print(ou.ou_bands(train_spread, entry_std=2.0, exit_std=0.0))
print(ou.expected_holding_time(2.0, 0.25, train_fit["half_life"]))
test_zscore = ou.ou_zscore(test_spread, train_fit)
spread_position = strategies.band_state_machine(test_zscore, entry=2.0, exit=0.0)
result = backtest.run_backtest(test_spread, spread_position, cost_bps=0.0)
print(result["pnl"].sum())
```
Breaks when: fit on the traded rows; $-\ln 2/(\phi - 1)$ used for the half-life (always too long: +5% at $\phi = 0.9$, +39% at 0.5); half-life units mixed (rows, not days); $\sigma$ per $\sqrt{time}$ confused with per-row $\sigma_\varepsilon$; bands from $\sigma_\varepsilon$; dropping NaNs joins non-adjacent rows; fixed $\mu$ kept after the mean shifts; bps costs charged on a spread's level (can be near 0 or negative).
On the sample data: planted spread ($h$ 20, $\mu$ 3): $\hat\phi$ 0.967, $h$ 20.59, `sigma` 1.001, $\hat\mu$ 2.57 (least precise), `equilibrium_std` 3.922 vs 3.864 true. Random walk: $\hat\phi$ 0.9996, $h$ 1,547 (finite, Dickey-Fuller bias). Test half: 6.2% of rows outside OU bands vs 10.8% for Bollinger (window 50); 14 trades, median 34 rows vs 60 expected, PnL 111.4. SMAH - 1.449 ILVX: train $h$ 4.56 days, $\sigma_{eq}$ 2.273; test refit $h$ 6.2 but test Engle-Granger p 0.139, not confirmed. Prosperity basket premium: $\hat\phi$ 0.9973, $h$ 257 ticks of 2,000, ADF p 0.72: not stationary, not tradeable.
