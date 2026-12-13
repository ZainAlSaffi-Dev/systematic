## A1 PCA factor stat arb
Covers: splitting many assets' returns into a few common factors by PCA, keeping only factors above the noise edge, and trading the residual each asset has left after the factors (eigenportfolio stat arb).
Terms: eigenvalue = variance carried by one principal component of the correlation matrix; Marchenko-Pastur edge = largest eigenvalue pure noise reaches for $N$ assets and $T$ days, $(1 + \sqrt{N/T})^2$; factor = component above the edge; residual = return minus the part the factors explain; eigenportfolio signal = z-score of an asset's cumulative residual over a rolling window.
Method:
1. Drop any index column (it is a mix of the others), compute log returns.
2. `count_factors(returns)`: number of eigenvalues above `marchenko_pastur_edge(n_assets, n_days)`. An eigenvalue above 1 is not evidence of a factor.
3. Check on a planted panel (known factor count) and on pure noise (should give 0).
4. `eigenportfolio_signal(prices, n_factors, window)` refits on past rows only. Hold minus the clipped z-score; size by price so each asset carries similar money.
5. Backtest several (factors, window) settings; call an edge real only if it holds across them.
Calls:
```python
import numpy as np
from systematic import data
from systematic.advanced import factors
from systematic.backtest import run_backtest, performance_metrics
panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv").drop(columns="ALGO")
returns = np.log(panel).diff().dropna()
n_days, n_assets = returns.shape
edge = factors.marchenko_pastur_edge(n_assets, n_days)
n_factors = factors.count_factors(returns)
residuals = factors.pca_residuals(returns, n_factors)
signal = factors.eigenportfolio_signal(panel, n_factors=1, window=60)
positions = -signal.clip(-3, 3) * 100 / panel
metrics = performance_metrics(run_backtest(panel, positions.fillna(0))["pnl"])
```
Breaks when: the index stays in the panel; PCA is fitted on the full history (look-ahead); the window is shorter than the number of assets; eigenvalues above 1 are counted as factors; the sign of an eigenvector is read as meaningful; positions are equal units instead of equal money; fat tails inflate the top eigenvalue.
On the sample data: 499 returns of 50 assets (the dropped `ALGO` column is an index of the other 50; its return correlation with their average is 0.993). Top eigenvalues 10.61, 2.82, 1.95, 1.27 against an edge of 1.733, so 3 factors (2 on the first 250 days, edge 2.094); the market factor carries 21% of the variance. On noise with $T = 500$ the largest eigenvalue crosses the edge 7.0% of the time. Planted 3 factors are found as 3, noise as 0. Synthetic signal Sharpe 5.95 on OU residuals against $-0.56$ on random walks. Real panel, no costs: Sharpe 0.70 (1 factor, window 60), $-0.05$ (1, 100), 0.28 (3, 60), 0.20 (3, 100). No robust edge.
