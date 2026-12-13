## 08b Nonlinear models, PCA and trading the forecast
Covers: trees, bias-variance, random forests, gradient boosting, SVM/SVR (regression and classification), PCA (unsupervised), forecasts as backtested positions.
Terms: impurity = SSE (regression) or Gini $1 - \sum_c q_c^2$ (classification) of a leaf; test error = bias$^2$ + variance (forecast spread across training sets) + noise; bagging = trees on bootstrap samples, averaged; boosting = $F_m = F_{m-1} + \eta h_m$, each tree fitted to residuals; hinge loss = $\max(0, 1 - y_t z_t)$; PCA = eigenvectors of the return covariance $\Sigma v = \lambda v$; residual return = return minus the $K$-factor part.
Method:
1. Start with ridge or logistic. Switch to trees only if they beat linear out of sample by more than $2/\sqrt{N}$.
2. Trees: limit `max_depth` and `min_samples_leaf`. Suit thresholds and interactions, not smooth linear effects.
3. Forest variance $\rho\sigma^2 + (1-\rho)\sigma^2/B$: more trees stop helping at the $\rho\sigma^2$ floor.
4. Boosting: low $\eta$; on returns later trees fit noise. `early_stopping=False` (else a shuffled 10% holdout).
5. SVM/SVR (RBF kernel) need standardised features and target; slow past about 10,000 rows.
6. PCA via `ml.pca_factors` on returns, fitted with `train_len` only; keep factors until the explained-variance bars flatten.
7. `ml.predictions_to_positions` then `backtest.run_backtest` with `cost_bps`; choose `threshold` on training rows.
Calls:
```python
from systematic import backtest, data, ml, signals
prices = data.random_walk(3000, start=1000.0, seed=3)
features, target = ml.align_features_and_target(ml.make_lag_features(prices), ml.make_target(prices))
predictions = ml.walk_forward_predict(ml.get_model("random_forest_regression"), features,
                                      target, train_len=1000, test_len=250)
positions = ml.predictions_to_positions(predictions, threshold=0.0, max_position=1)
result = backtest.run_backtest(prices.loc[positions.index], positions, cost_bps=10)
panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv")
stock_returns = signals.simple_returns(panel).dropna().drop(columns="ALGO")
factors = ml.pca_factors(stock_returns, n_components=10, train_len=250)
residuals = factors["residual_returns"]
```
Breaks when: unlimited trees (variance near the noise); out-of-bag score on time series (leaks); tuning $\eta$, $C$, $\gamma$ or the threshold on test rows; SVR $\epsilon = 0.1$ on unscaled returns; PCA on prices or fitted on all days; reporting the best of ten models; no costs.
On the sample data: planted AR(1) IC: linear, ridge, lasso 0.12, forest 0.081, SVR 0.077, boosting 0.049 (no hit-rate edge). Bias-variance ($10^{-6}$): linear variance 0.49, unlimited tree 99.70, forest of 50 of them 47.20. CROISSANTS IC: linear, ridge 0.317, forest 0.300, boosting 0.291, SVR 0.225; nothing nonlinear beats linear. Algothon: factor 1 explains 19.0%, correlates 0.985 with `ALGO` on unseen days; average pair correlation 0.200 falls to -0.017 after 10 factors. Planted linear forecast: Sharpe 1.61 at 0 bp, 0.21 at 10 bp; threshold 0.002 made it worse (0.06). CROISSANTS ridge: gross 75.0, cost 432.6 at 1.16 bp, net -357.6.
