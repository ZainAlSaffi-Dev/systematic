## A4 Shrinkage
Covers: pulling noisy estimates towards a common value to lower total error (James-Stein, Tweedie), and cleaning a covariance matrix (Marchenko-Pastur clipping, Ledoit-Wolf) before building a minimum-variance portfolio.
Terms: shrinkage = moving each estimate part of the way towards a common target; James-Stein = one shrinkage factor (share of the way moved) for all estimates, set by how spread out they are against the noise; Tweedie = a separate correction for each z-score, read off the shape of the whole set of z-scores; denoised covariance = eigenvalues inside the Marchenko-Pastur noise band replaced by their average; Ledoit-Wolf = covariance pulled towards a scaled identity by an estimated weight $\delta$.
Method:
1. The biggest of many noisy estimates overstate their true values; shrink before ranking or sizing.
2. `james_stein_shrink(estimates, noise_variance)` needs at least 3 estimates and the noise variance. If the sum of squared z-scores is below $(p - 2)\sigma^2$ ($p$ estimates, noise variance $\sigma^2$), their spread is no bigger than noise and every estimate is shrunk to 0.
3. `tweedie_shrink(z_scores)` assumes each input has noise variance 1: standardise first. It does better than James-Stein when few effects are large (sparse), worse when all are small.
4. Covariance: `denoise_covariance(returns)` on the training rows, then minimum-variance weights from its inverse. Judge on realised test volatility.
Calls:
```python
import numpy as np
from systematic import data
from systematic.advanced import shrinkage
generator = np.random.default_rng(0)
true_effects = generator.normal(0.0, 0.5, size=50)
estimates = true_effects + generator.normal(0.0, 1.0, size=50)
james_stein = shrinkage.james_stein_shrink(estimates, noise_variance=1.0)
tweedie = shrinkage.tweedie_shrink(estimates)
panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv").drop(columns="ALGO")
returns = np.log(panel).diff().dropna()
denoised = shrinkage.denoise_covariance(returns.iloc[: len(returns) // 2])
inverse = np.linalg.inv(np.asarray(denoised))
weights = inverse.sum(axis=1) / inverse.sum()
```
Breaks when: z-scores are not standardised before Tweedie; fewer than 3 estimates; the noise variance is guessed; shrinkage is fitted on the test rows; the sample-covariance portfolio's predicted volatility is believed (lowest predicted, it leans on underestimated noise eigenvalues).
On the sample data: with ideal factor 0.2 the James-Stein factor is 0.154 and mean squared error falls from 1.018 to 0.188. Over 300 repeats (mean squared error), small effects: raw 1.004, James-Stein 0.222, Tweedie 0.361; sparse effects: raw 0.999, James-Stein 0.638, Tweedie 0.359. Real panel: the sum of squared t-statistics is 40.7, below 48, so James-Stein shrinks all means to 0; train and test means correlate at $-0.05$. Covariance on the train half: 2 eigenvalues above the edge, Ledoit-Wolf $\delta$ 0.1052. Realised test daily volatility: sample covariance 0.923% (predicted 0.695%, largest weight 0.317), denoised 0.847% (largest weight 0.232), Ledoit-Wolf 0.885% (0.176), equal weights 1.002%. One split: read it as both help, not as denoised beating Ledoit-Wolf.
