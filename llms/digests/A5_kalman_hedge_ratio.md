## A5 Kalman hedge ratio
Covers: a Kalman filter that re-estimates a pair's hedge ratio $h_t$ and intercept $c_t$ every row from past rows only, so the spread stays centred when the ratio drifts.
Terms: state = hidden numbers being tracked, here $[h_t, c_t]$, each a random walk; process noise $Q = \delta I$ (`delta`) = variance of one daily step of each state number; observation noise $R$ (`observation_noise`) = variance of $A_t$ around $h_t B_t + c_t$; innovation $e_t$ (`spread`) = $A_t$ minus the predicted $h_t B_t + c_t$; $S_t$ = innovation variance, `spread_std` its root; gain $K_t$ = share of each surprise added to the state, $K_t = P_{t|t-1} H_t^\top / S_t$.
Method:
1. Check the pair is cointegrated on a training period first (lecture 03).
2. Set $R$ to the OLS spread variance on the training rows. Only $\delta/R$ sets the speed: bigger means a hedge ratio that adapts faster and is noisier.
3. Run `kalman_hedge_ratio(price_a, price_b, delta, observation_noise)`. Skip the first 10 to 20 rows (warm-up).
4. Trade the z-score `spread / spread_std`; hold minus the capped z in A and the opposite times `hedge_ratio` in B.
5. Try a few $\delta$ values; no single one should decide. Deflate the Sharpe for the search (lecture A3) and add costs before trusting its size.
6. Read hedge ratio and intercept together: with one $\delta$ on both, the relationship can move into the intercept.
Calls:
```python
from systematic import data, signals
from systematic.advanced import kalman
from systematic.backtest import run_backtest, performance_metrics
panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv")
pair = panel[["AENO", "NWIG"]]
price_a, price_b = pair["AENO"], pair["NWIG"]
train_hedge = signals.ols_hedge_ratio(price_a.iloc[:250], price_b.iloc[:250])
noise = float(signals.make_spread(price_a.iloc[:250], price_b.iloc[:250], train_hedge).var())
filtered = kalman.kalman_hedge_ratio(price_a, price_b, delta=1e-6, observation_noise=noise)
units_a = (-filtered["spread"] / filtered["spread_std"]).clip(-2, 2) * 10
positions = pair.assign(AENO=units_a, NWIG=-units_a * filtered["hedge_ratio"]).fillna(0)
pnl = run_backtest(pair, positions)["pnl"].iloc[250:]
print(performance_metrics(pnl)["sharpe"])
```
Breaks when: warm-up rows are trusted; $\delta$ is too big (any two prices then look like a pair); units are ignored ($\delta$ applies to a unitless ratio and a price-unit intercept); the Kalman smoother is used for signals (it uses future rows); the daily rebalancing of the hedge leg is left out of costs.
On the sample data: synthetic ratio drifting from 1.0 to 2.0, mean absolute error after day 300: fixed OLS 0.829, rolling OLS 0.265, Kalman 0.068; Sharpe $-0.42$, 0.45, and 1.28, 2.57, 2.58 for $\delta$ of $10^{-6}$, $10^{-5}$, $10^{-4}$. Constant ratio 1.5 with tiny $\delta$: Kalman 1.5004, OLS 1.499. AENO/NWIG: OLS ratio 0.655 on the first 250 days, 0.885 on the last 250. Test half, no costs: fixed OLS Sharpe 0.29, Kalman 1.83 to 2.99 over four $\delta$ values. One pair from a screen over 1,225 pairs. At $\delta = 10^{-4}$ the hedge ratio ends at 0.24 while the intercept swings between 27 and 69 dollars: the intercept absorbs the relationship.
