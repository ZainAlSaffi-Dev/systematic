## 08a ML foundations and linear models
Covers: features, target, $R^2$, IC, hit rate, leakage, walk-forward; OLS, ridge, lasso (regression) and logistic regression (classification).
Terms: feature = value known at row $t$; target = forward return $y_t = P_{t+h}/P_t - 1$; IC = Spearman rank correlation of forecast and realised return; edge = hit rate minus $\max(\pi_{\text{up}}, 1-\pi_{\text{up}})$, $\pi_{\text{up}}$ the share of up rows; leakage = test information reaching training.
Method:
1. Predict returns, never prices: on levels $R^2 \approx 1 - \sigma^2_{\text{step}}/\text{Var}(P)$ for any model.
2. `ml.make_target` is the only `shift(-h)` (`kind="classification"`: sign, zero moves dropped). `ml.make_lag_features` uses rows up to $t$: `return_lag_k`, `zscore_20`, `volatility_20`, optional `imbalance`. Align with `ml.align_features_and_target`, not two `dropna()`.
3. Score with `ml.walk_forward_predict`, `embargo >= horizon - 1`.
4. Regression: IC, noise band $\pm 2/\sqrt{N}$. Classification: `ml.classification_report_simple` keys `hit_rate`, `always_up_hit_rate`, `edge`.
5. OLS $\hat\beta = (X^\top X)^{-1}X^\top y$: weak linear signal, few features; unstable when features correlate. Ridge adds $\lambda\sum\beta_j^2$, shrinks, never zero (many correlated features). Lasso adds $\lambda\sum|\beta_j|$, zeroes weak weights (few features matter). Logistic: weighted sum = log-odds of up, log loss, `C` is the inverse penalty. `get_model` standardises inside a pipeline.
Calls:
```python
from systematic import data, ml, orderbook
book = data.load_order_book(data.SAMPLE_DIR / "prosperity_basket_day.csv", "CROISSANTS")
mid = orderbook.mid_price(book)
lagged = ml.make_lag_features(mid, imbalance=orderbook.book_imbalance(book))
features, target = ml.align_features_and_target(lagged, ml.make_target(mid, horizon=1))
predictions = ml.walk_forward_predict(ml.get_model("ridge"), features, target,
                                      train_len=800, test_len=200)
rank_correlation = ml.information_coefficient(predictions, target.loc[predictions.index])
up_features, up_target = ml.align_features_and_target(
    lagged, ml.make_target(mid, kind="classification"))
directions = ml.walk_forward_predict(ml.get_model("logistic"), up_features, up_target,
                                     train_len=300, test_len=50)
report = ml.classification_report_simple(directions, up_target.loc[directions.index])
```
Breaks when: sklearn `train_test_split` shuffles; a feature uses `shift(-k)`, `center=True` or a full-sample statistic; scaler or $\lambda$ fitted on all rows; raw coefficients compared across units; overlapping targets shrink effective $N$; high IC read as profit.
On the sample data: random walk levels, shuffled split: $R^2$ 0.9962, persistence 0.9963; on returns -0.0084. Planted AR(1), $\phi = 0.15$: OLS slope 0.151; linear, ridge, lasso IC 0.12, hit rate 0.532 to 0.535 against a bar of 0.514; true-model IC 0.136. Shuffled split IC 0.467 on a random walk (walk-forward -0.009). CROISSANTS ridge IC 0.317, mostly `imbalance`, but predicted move 0.04 against a half-spread of 0.50: not tradeable by crossing. Logistic, 200 test moves: hit rate 0.715, always-up 0.435.
