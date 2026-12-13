# A3 · Overfitting statistics: how much of that Sharpe is luck?

You try 10 versions of a strategy, keep the one with the best backtest, and it shows an annual Sharpe ratio of 1.31. This lecture builds, from zero, the tools that say how much of that 1.31 you should believe: the standard error of a Sharpe ratio, the probabilistic Sharpe ratio, the minimum track record length, the deflated Sharpe ratio, the probability of backtest overfitting, and combinatorial purged cross-validation.

**What you'll be able to do after this lecture**

- Compute the standard error of a Sharpe ratio by hand, including the correction for skewed and fat-tailed PnL.
- Turn "Sharpe plus sample size" into a probability (PSR) and into a required track record length (MinTRL).
- Say how big the best of $N$ useless Sharpe ratios is expected to be, and deflate a Sharpe for the number of variants you tried (DSR).
- Count train/test splits with $\binom{n}{k}$ and run CSCV by hand to get a PBO.
- Build purged, embargoed CPCV splits and stitch them into backtest paths, and count them by hand for $N = 6$, $k = 2$.
- Read all of these numbers on a real parameter search and say which conclusion they support.

**What you need first**

- Lecture 06, backtesting: `run_backtest`, `performance_metrics`, what a Sharpe ratio is.
- Lecture 07, validation: train/test splits, walk-forward, the embargo.
- Lecture 02a, statistical tests: what a p-value and a z-score are.
- Mean, variance and standard deviation of a list of numbers. Everything else (the normal distribution, skewness, kurtosis, combinations) is built here.

```python
import itertools
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from systematic import data, signals
from systematic.backtest import run_backtest, performance_metrics
from systematic.advanced import overfitting

%matplotlib inline
```

## 1. The problem in one picture: the best of 100 useless strategies

Here are 100 strategies whose daily PnL is pure noise: every day's PnL is a draw from a normal distribution with mean exactly 0, so the true Sharpe ratio of every one of them is 0. Each gets 504 days (two years of trading days). We compute each one's annualised Sharpe ratio and look at the biggest.

```python
n_days, n_strategies = 504, 100
noise_pnl = pd.DataFrame(np.random.default_rng(0).normal(0, 1, size=(n_days, n_strategies)))
annual_sharpes = noise_pnl.mean() / noise_pnl.std() * np.sqrt(252)
print("best annual Sharpe of 100 strategies with true Sharpe 0:", round(annual_sharpes.max(), 2))
print("worst:", round(annual_sharpes.min(), 2), "| median:", round(annual_sharpes.median(), 2))

annual_sharpes.plot.hist(bins=25, figsize=(8, 3), color="grey", title="Annualised Sharpe of 100 useless strategies")
plt.axvline(annual_sharpes.max(), color="red", ls="--", label=f"best: {annual_sharpes.max():.2f}")
plt.legend();
```

The best useless strategy shows an annual Sharpe of 1.92. If it were the only one you showed anyone, it would look like a real strategy. This is **selection bias**: the statistic you report was chosen because it was the largest, so it is biased upwards. Every section below measures one part of that bias.

> ⚠️ **Convention for the whole lecture.** Every Sharpe ratio inside a formula is **per period** (per day here): the mean of daily PnL divided by its standard deviation, with the standard deviation computed with `ddof=1` (divide by $n-1$). We multiply by $\sqrt{252}$ only when we print an annual number. The library functions (`probabilistic_sharpe_ratio` and the rest) all take and return per-period Sharpe ratios.

## 2. The Sharpe ratio is an estimate, and it has a standard error

**The problem.** In section 12 the best mean-reversion window has an annual Sharpe of 1.31 from about 1.5 years of daily PnL. A second, independent 1.5 years of the same strategy would give a different number. How different? Without that number you can't tell 1.31 apart from 0.5 or from 2.

**Prerequisites.** Lecture 06 (the Sharpe ratio), and the mean and variance of a list of numbers.

### 2.1 True values and estimates

Think of each day's PnL $X_t$ as a draw from a fixed distribution. That distribution has a **true mean** $\mu$ (the average PnL per day you'd get over infinitely many days) and a **true standard deviation** $\sigma$. The **true Sharpe ratio** is

$$SR = \frac{\mu}{\sigma}.$$

You never see $\mu$ or $\sigma$. From $n$ days you compute the **estimates**

$$\hat\mu = \frac{1}{n}\sum_{t=1}^{n} X_t, \qquad \hat\sigma = \sqrt{\frac{1}{n-1}\sum_{t=1}^{n} (X_t - \hat\mu)^2}, \qquad \widehat{SR} = \frac{\hat\mu}{\hat\sigma}.$$

The hat ($\hat{\ }$) always means "estimated from the sample". $\widehat{SR}$ is a random number: a different sample of days gives a different value. Its **standard error** is the standard deviation of $\widehat{SR}$ across many hypothetical samples of the same length, so it measures the size of a typical estimation error.

We assume the days are **i.i.d.**, which stands for independent and identically distributed: every day is a fresh draw from the same distribution, and today's PnL tells you nothing about tomorrow's. The "When it breaks" list at the end of this section says what goes wrong when that's false.

### 2.2 Step one: pretend $\sigma$ is known

If $\sigma$ were known, the only random part of $\hat\mu / \sigma$ would be $\hat\mu$. The variance of an average of $n$ independent draws is the variance of one draw divided by $n$, so $\text{Var}(\hat\mu) = \sigma^2 / n$. Dividing $\hat\mu$ by the constant $\sigma$ divides its variance by $\sigma^2$:

$$\text{Var}\!\left(\frac{\hat\mu}{\sigma}\right) = \frac{\sigma^2 / n}{\sigma^2} = \frac{1}{n}.$$

So the standard error is $1/\sqrt{n}$. For $n = 504$ days that's $0.045$ per day, or $0.045 \times \sqrt{252} = 0.71$ per year. That's already big: a measured annual Sharpe of 1 is 1.4 standard errors from 0.

### 2.3 Step two: $\sigma$ is estimated too

Step one ignored the noise in $\hat\sigma$. To include it we use the **delta method**: write the estimation error of a function of two estimates as a first-order Taylor expansion (keep the straight-line part, drop squares of small errors). The function is $SR = \mu / \sigma$; its partial derivatives are $\partial SR / \partial \mu = 1/\sigma$ and $\partial SR / \partial \sigma = -\mu / \sigma^2$. So

$$\widehat{SR} - SR \approx \frac{1}{\sigma}(\hat\mu - \mu) - \frac{\mu}{\sigma^2}(\hat\sigma - \sigma).$$

The variance of $aU + bV$ is $a^2\,\text{Var}(U) + b^2\,\text{Var}(V) + 2ab\,\text{Cov}(U, V)$. Apply it with $a = 1/\sigma$, $b = -\mu/\sigma^2$:

$$\text{Var}(\widehat{SR}) \approx \frac{1}{\sigma^2}\text{Var}(\hat\mu) + \frac{\mu^2}{\sigma^4}\text{Var}(\hat\sigma) - \frac{2\mu}{\sigma^3}\text{Cov}(\hat\mu, \hat\sigma).$$

We need three ingredients, and two of them depend on the shape of the PnL distribution. That shape is described by its **moments**.

### 2.4 The moments: skewness and kurtosis

- The **third central moment** is $\mu_3 = E[(X - \mu)^3]$, the average cubed distance from the mean. Cubing keeps the sign, so big losses push it negative and big gains push it positive. Divided by $\sigma^3$ it has no units, and it is the **skewness** $\gamma_3 = \mu_3 / \sigma^3$. A normal distribution has $\gamma_3 = 0$. A strategy that earns small amounts most days and has a rare big loss (selling insurance, a stop-loss-free mean reversion) has $\gamma_3 < 0$.
- The **fourth central moment** is $\mu_4 = E[(X - \mu)^4]$. Raising to the fourth power makes the rare far-out days dominate. Divided by $\sigma^4$ it is the **kurtosis** $\gamma_4 = \mu_4 / \sigma^4$. A normal distribution has $\gamma_4 = 3$. Bigger means **fat tails**: more days far from the mean than a normal distribution with the same $\sigma$ would give. This is the **Pearson kurtosis**; the **excess kurtosis** is $\gamma_4 - 3$ (normal $= 0$). `scipy.stats.kurtosis` returns excess kurtosis unless you pass `fisher=False`; the library passes `fisher=False`.

Skewness and kurtosis play the same role for the shape of a distribution as the mean and variance play for its location and width: they're the third and fourth entries in the same list of moments.

The three ingredients, each with the rule that gives it:

1. $\text{Var}(\hat\mu) = \sigma^2 / n$ (variance of an average of $n$ independent draws, as above).
2. $\hat\sigma^2$ is close to the average of the $n$ numbers $(X_t - \mu)^2$. One such number has variance $E[(X-\mu)^4] - \sigma^4 = \mu_4 - \sigma^4 = \sigma^4(\gamma_4 - 1)$, so the average has variance $\sigma^4(\gamma_4 - 1)/n$. Then $\hat\sigma = \sqrt{\hat\sigma^2}$, and the delta method on the square root (derivative $1/(2\sigma)$) gives $\text{Var}(\hat\sigma) \approx \frac{\sigma^4(\gamma_4 - 1)}{n} \cdot \frac{1}{4\sigma^2} = \frac{\sigma^2(\gamma_4 - 1)}{4n}$.
3. $\hat\mu$ is the average of $(X_t - \mu)$ plus $\mu$, and $\hat\sigma^2$ is close to the average of $(X_t - \mu)^2$. The covariance of two averages of $n$ independent pairs is the covariance of one pair divided by $n$: $E[(X-\mu)^3]/n = \gamma_3 \sigma^3 / n$. The square-root step divides by $2\sigma$: $\text{Cov}(\hat\mu, \hat\sigma) \approx \gamma_3 \sigma^2 / (2n)$.

### 2.5 Put the pieces together

Substitute the three ingredients and use $SR = \mu/\sigma$ to tidy each term:

$$\begin{aligned}
\text{Var}(\widehat{SR}) &\approx \frac{1}{\sigma^2}\cdot\frac{\sigma^2}{n} + \frac{\mu^2}{\sigma^4}\cdot\frac{\sigma^2(\gamma_4 - 1)}{4n} - \frac{2\mu}{\sigma^3}\cdot\frac{\gamma_3\sigma^2}{2n} \\
&= \frac{1}{n}\left(1 + \frac{\gamma_4 - 1}{4}\,SR^2 - \gamma_3\, SR\right).
\end{aligned}$$

**The i.i.d. normal case** has $\gamma_3 = 0$ and $\gamma_4 = 3$, so $(\gamma_4 - 1)/4 = 1/2$ and

$$\text{Var}(\widehat{SR}) \approx \frac{1 + \tfrac{1}{2}SR^2}{n}.$$

The extra $\tfrac12 SR^2$ is the noise in $\hat\sigma$. For daily Sharpe ratios around 0.1 it adds only 0.5%, so $1/\sqrt{n}$ is a good first guess. **The general case** says: negative skew ($\gamma_3 < 0$ with $SR > 0$) and fat tails ($\gamma_4 > 3$) both make the standard error bigger. The bracket

$$V = 1 - \gamma_3\,\widehat{SR} + \frac{\gamma_4 - 1}{4}\,\widehat{SR}^2$$

is computed by the library's helper `_sharpe_variance_term`, and it appears in the PSR, the MinTRL and the DSR below. Bailey and López de Prado divide by $n - 1$ instead of $n$; with hundreds of days the difference is invisible, and we follow them.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $X_t$ | PnL on day $t$ | one row of `pnl` | dollars, around $\pm 1$ in the toy |
| $n$ | sample size | number of PnL rows | 504 (synthetic), about 380 (real) |
| $\mu$, $\hat\mu$ | true / estimated mean | average PnL per row | |
| $\sigma$, $\hat\sigma$ | true / estimated std | `ddof=1` standard deviation | |
| $SR$, $\widehat{SR}$ | true / estimated Sharpe | $\mu/\sigma$, per row | 0.08 per day = 1.31 per year (real) |
| $\gamma_3$ | skewness | $E[(X-\mu)^3]/\sigma^3$ | 0 for normal |
| $\gamma_4$ | Pearson kurtosis | $E[(X-\mu)^4]/\sigma^4$ | 3 for normal |
| $V$ | variance term | $1 - \gamma_3 SR + \frac{\gamma_4 - 1}{4}SR^2$ | close to 1 for daily data |
| $\sqrt{V/(n-1)}$ | standard error of $\widehat{SR}$ | typical estimation error | 0.045 per day for $n = 504$ |

### 2.6 Worked example by hand

Five days of PnL: $X = (4, 0, 1, -1, 1)$.

1. Mean: $\hat\mu = (4 + 0 + 1 - 1 + 1)/5 = 1$.
2. Deviations from the mean: $(3, -1, 0, -2, 0)$.
3. Squares: $(9, 1, 0, 4, 0)$, sum $14$. Sample variance with `ddof=1`: $14/4 = 3.5$, so $\hat\sigma = \sqrt{3.5} = 1.8708$.
4. Sharpe: $\widehat{SR} = 1 / 1.8708 = 0.5345$.
5. Skewness and kurtosis use the population moments (divide by $n = 5$, which is what `scipy.stats.skew` and `kurtosis` do by default): $m_2 = 14/5 = 2.8$. Cubes $(27, -1, 0, -8, 0)$ sum to $18$, so $m_3 = 3.6$. Fourth powers $(81, 1, 0, 16, 0)$ sum to $98$, so $m_4 = 19.6$. Then $\gamma_3 = 3.6 / 2.8^{1.5} = 3.6/4.6853 = 0.7684$ and $\gamma_4 = 19.6 / 2.8^2 = 19.6/7.84 = 2.5$.
6. Variance term: $V = 1 - 0.7684 \times 0.5345 + \frac{2.5 - 1}{4} \times 0.5345^2 = 1 - 0.4107 + 0.1071 = 0.6964$.
7. Standard error: $\sqrt{V/(n-1)} = \sqrt{0.6964/4} = 0.4173$.

So this toy Sharpe is $0.53 \pm 0.42$: one standard error is almost as big as the estimate. The positive skew (one big winning day) shrinks $V$ below 1 here; a big losing day would have grown it.

```python
toy_pnl = np.array([4.0, 0.0, 1.0, -1.0, 1.0])
toy_sharpe = toy_pnl.mean() / toy_pnl.std(ddof=1)
toy_skew = stats.skew(toy_pnl)                       # gamma_3, population moments
toy_kurtosis = stats.kurtosis(toy_pnl, fisher=False)  # gamma_4, Pearson (normal = 3)
# V = 1 - gamma_3 * SR + (gamma_4 - 1) / 4 * SR^2
toy_variance_term = 1 - toy_skew * toy_sharpe + (toy_kurtosis - 1) / 4 * toy_sharpe**2
toy_standard_error = np.sqrt(toy_variance_term / (len(toy_pnl) - 1))
print(f"Sharpe {toy_sharpe:.4f} | skew {toy_skew:.4f} | kurtosis {toy_kurtosis:.4f}")
print(f"V {toy_variance_term:.4f} | standard error {toy_standard_error:.4f}")
print("library helper V:", round(overfitting._sharpe_variance_term(toy_pnl, toy_sharpe), 4))
```

### 2.7 Synthetic check: does the formula match the actual spread of Sharpe estimates?

We plant the answer: 2,000 independent samples of 504 days, true daily Sharpe exactly 0.1. Once with normal PnL, once with negatively skewed PnL (1 minus an exponential draw, rescaled; skewness $-2$, kurtosis 9). For each sample we compute $\widehat{SR}$, then compare the standard deviation of the 2,000 estimates with the formula.

```python
n_samples, n_days_each, true_daily_sharpe = 2000, 504, 0.1
random_generator = np.random.default_rng(42)

normal_draws = random_generator.normal(size=(n_samples, n_days_each))                  # mean 0, std 1
skewed_draws = 1.0 - random_generator.exponential(size=(n_samples, n_days_each))       # mean 0, std 1, skew -2
for label, draws, skewness, kurtosis in [("normal", normal_draws, 0.0, 3.0), ("negative skew", skewed_draws, -2.0, 9.0)]:
    pnl_samples = draws + true_daily_sharpe            # std 1, so the true Sharpe is the mean, 0.1
    sharpe_estimates = pnl_samples.mean(axis=1) / pnl_samples.std(axis=1, ddof=1)
    variance_term = 1 - skewness * true_daily_sharpe + (kurtosis - 1) / 4 * true_daily_sharpe**2
    print(f"{label:14s} spread of 2,000 estimates {sharpe_estimates.std():.4f} | formula {np.sqrt(variance_term / (n_days_each - 1)):.4f}"
          f" | plain 1/sqrt(n) {1 / np.sqrt(n_days_each):.4f}")
```

**How to read it.** For normal PnL the simulated spread and the formula agree (both about 0.045 per day, 0.71 per year). For the negatively skewed PnL the plain $1/\sqrt{n} = 0.0445$ understates the error: the simulated spread is 0.0508. The corrected formula gives 0.0492, most of the way there (the rest is the delta method's first-order approximation, which is rougher for skewness $-2$). The two strategies have the same mean, standard deviation and sample size, yet the skewed strategy's Sharpe is 10 to 15% less certain.

**When it breaks.**

- **Autocorrelated PnL.** If today's PnL predicts tomorrow's (common for slow strategies that hold positions for weeks), the $n$ days carry less information than $n$ independent days, and the formula's standard error is too small. Aggregate to weekly PnL or use a longer sampling interval.
- **Tiny samples.** The skewness and kurtosis are themselves estimated, and with 20 rows they're very noisy. One extreme day can move $\gamma_4$ a lot.
- **Annual Sharpe in the formula.** The formula is per row. Plugging in 1.31 instead of $1.31/\sqrt{252}$ makes the $SR^2$ term 252 times too big.

**Check your understanding (section 2)**

1. A strategy has $n = 100$ normal i.i.d. daily PnL rows. Roughly what is the standard error of its daily Sharpe ratio, and of its annual Sharpe?
2. Why does negative skewness increase the standard error only when $SR > 0$?
3. Two strategies have the same $\widehat{SR}$ and $n$, one with $\gamma_4 = 3$ and one with $\gamma_4 = 15$. Which Sharpe is more trustworthy?

## 3. The normal CDF $\Phi$ and its inverse $\Phi^{-1}$

**The problem.** Section 2 gives a standard error. To say "the probability the true Sharpe is above 0 is 0.90" we need to turn a number of standard errors into a probability. The function that does this is the normal CDF.

**Prerequisites.** Lecture 02a (z-scores and p-values).

**Building it up.**

1. The **standard normal distribution** $\mathcal{N}(0, 1)$ is the bell curve with mean 0 and standard deviation 1. Its **density** is
$$\varphi(z) = \frac{1}{\sqrt{2\pi}}\, e^{-z^2/2}.$$
A density is not a probability; the probability of landing between $a$ and $b$ is the area under $\varphi$ between $a$ and $b$. The constant $1/\sqrt{2\pi}$ makes the total area 1.
2. The **cumulative distribution function** (CDF) adds up all the area to the left of $z$:
$$\Phi(z) = \int_{-\infty}^{z} \varphi(u)\, du = P(Z \le z) \quad \text{for } Z \sim \mathcal{N}(0, 1).$$
It rises from 0 (far left) to 1 (far right). Values worth knowing: $\Phi(0) = 0.5$ (half the area is left of the middle), $\Phi(1) = 0.841$, $\Phi(1.645) = 0.95$, $\Phi(1.96) = 0.975$. The curve is symmetric, so $\Phi(-z) = 1 - \Phi(z)$. In code: `scipy.stats.norm.cdf`.
3. The **inverse CDF** (also called the **quantile function** or **ppf**, percent point function) goes the other way: you give it a probability $p$ and it gives the $z$ with $\Phi(z) = p$. $\Phi^{-1}(0.5) = 0$, $\Phi^{-1}(0.95) = 1.645$, $\Phi^{-1}(0.99) = 2.326$. In code: `scipy.stats.norm.ppf`.

**Why it applies to $\widehat{SR}$.** By the **central limit theorem**, an average of many independent draws is close to normally distributed, whatever the shape of one draw. $\widehat{SR}$ is built from averages, so $(\widehat{SR} - SR)/\text{SE}$ is close to $\mathcal{N}(0, 1)$, and $\Phi$ converts it into probabilities.

**Nearest related concept.** The one-sided p-value of lecture 02a. For a z-statistic $z$, the one-sided p-value is $1 - \Phi(z)$: the probability of a statistic at least this large if the true value were 0. The PSR in section 4 is $\Phi(z)$, the complement. Both use the same function read from opposite sides, so when the evidence is strong the p-value is small and the PSR is close to 1.

**Worked example by hand.** In section 2.6 the toy Sharpe was $0.5345$ with standard error $0.4173$, so it sits $z = 0.5345 / 0.4173 = 1.281$ standard errors above 0. From the table values above, $\Phi(1.281)$ is between $\Phi(1) = 0.841$ and $\Phi(1.645) = 0.95$. The code gives 0.900. Going back, $\Phi^{-1}(0.900) = 1.2816$.

```python
# Phi(z) as an area: add up density * width over a fine grid from -10 (far enough left) to z.
def normal_density(points):
    return np.exp(-points**2 / 2) / np.sqrt(2 * np.pi)   # phi(z) = exp(-z^2 / 2) / sqrt(2 pi)

z_value = 1.281
grid = np.linspace(-10, z_value, 200_001)
area_left_of_z = np.trapezoid(normal_density(grid), grid)     # numerical integral of phi up to z
print(f"Phi({z_value}) by numerical area: {area_left_of_z:.4f} | scipy norm.cdf: {stats.norm.cdf(z_value):.4f}")
print("Phi(0), Phi(1), Phi(1.645), Phi(1.96):", np.round(stats.norm.cdf([0, 1, 1.645, 1.96]), 3))
print("Phi^-1(0.5), Phi^-1(0.9), Phi^-1(0.95), Phi^-1(0.99):", np.round(stats.norm.ppf([0.5, 0.9, 0.95, 0.99]), 4))
```

**When it breaks.** The normal approximation is poor for tiny samples (the 5-row toy is for arithmetic only) and in the far tails: $\Phi(4) = 0.99997$ claims a precision that the moments of a short PnL series can't deliver. Treat PSR values above 0.99 as "very high", not as exact.

**Check your understanding (section 3)**

1. What is $\Phi(-1.645)$?
2. Why is $\Phi^{-1}(1)$ infinite?
3. A test statistic is $z = 2.326$. What are $\Phi(z)$ and the one-sided p-value?

## 4. The probabilistic Sharpe ratio (PSR)

**The problem.** "Annual Sharpe 1.31" says nothing about whether the sample was long enough to trust it. We want one number between 0 and 1: the probability that the true Sharpe is above some benchmark, given the measured Sharpe, the sample size, and the shape of the PnL.

**Prerequisites.** Section 2 (the standard error) and section 3 ($\Phi$).

**Building it up.** Section 2 says $\widehat{SR}$ is approximately normal around the true $SR$ with standard error $\sqrt{V/(n-1)}$. Pick a **benchmark** Sharpe $SR^*$ that you want to beat ($SR^* = 0$ asks "is it positive at all?"). The number of standard errors by which the measured Sharpe exceeds the benchmark is

$$z = \frac{\widehat{SR} - SR^*}{\sqrt{V/(n-1)}} = \frac{(\widehat{SR} - SR^*)\sqrt{n-1}}{\sqrt{1 - \gamma_3\,\widehat{SR} + \frac{\gamma_4 - 1}{4}\widehat{SR}^2}}.$$

(The second form multiplies top and bottom by $\sqrt{n-1}$.) Then

$$\text{PSR}(SR^*) = \Phi(z).$$

Term by term:

- $\widehat{SR} - SR^*$: how far above the benchmark the measurement is, in Sharpe units. Negative means below, and then $\text{PSR} < 0.5$.
- $\sqrt{n-1}$: more data makes the same gap more convincing, but only with the square root: 4 times the data doubles $z$.
- $\sqrt{V}$ in the denominator: negative skew and fat tails make $V$ bigger, so $z$ smaller.
- $\Phi$: turns the z-score into a probability.

Strictly, $\Phi(z)$ is the probability, under the normal approximation, that the measured Sharpe would be at most this far above the benchmark if the true Sharpe were at the benchmark. Bailey and López de Prado read it as the confidence that the true Sharpe exceeds $SR^*$. Above 0.95 is the usual "convincing" bar. A PnL with mean exactly 0 gives $z = 0$ and $\text{PSR} = 0.5$.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $\widehat{SR}$ | measured Sharpe | per-row mean / std of PnL | 0.0825 per day (real best window) |
| $SR^*$ | benchmark Sharpe | the per-row Sharpe to beat, `benchmark_sharpe` | 0 for PSR, the luckiest noise Sharpe for DSR |
| $n$ | number of rows | `len(pnl)` | about 380 (real) |
| $\gamma_3$, $\gamma_4$ | skewness, Pearson kurtosis | shape of the PnL | |
| $V$ | variance term | $1 - \gamma_3\widehat{SR} + \frac{\gamma_4 - 1}{4}\widehat{SR}^2$ | close to 1 |
| $z$ | z-score | standard errors above the benchmark | 1.6 (real) |
| $\Phi$ | normal CDF | turns $z$ into a probability | |
| PSR | probabilistic Sharpe ratio | $\Phi(z)$, between 0 and 1 | 0.945 (real) |

**Nearest related concept.** The t-test on the mean PnL (lecture 02a): $t = \hat\mu / (\hat\sigma/\sqrt{n}) = \widehat{SR}\sqrt{n}$. With $SR^* = 0$ and normal PnL ($V \approx 1$) the PSR is $\Phi$ of almost exactly that $t$. They differ in two ways: the PSR allows a non-zero benchmark, and its $V$ corrects for skew and fat tails, which the t-test ignores.

**Worked example by hand.** The toy from section 2.6 with $SR^* = 0$: $z = 0.5345 \times \sqrt{4} / \sqrt{0.6964} = 1.0690 / 0.8345 = 1.281$, and $\text{PSR} = \Phi(1.281) = 0.900$.

```python
z_score = (toy_sharpe - 0.0) * np.sqrt(len(toy_pnl) - 1) / np.sqrt(toy_variance_term)
print(f"by hand: z = {z_score:.3f}, PSR = {stats.norm.cdf(z_score):.3f}")
print(f"library: PSR = {overfitting.probabilistic_sharpe_ratio(toy_pnl):.3f}")
```

**The code, line by line.** The body of `probabilistic_sharpe_ratio` is five lines:

```python
pnl_values = _check_pnl(pnl)                       # float array; raises ValueError on NaNs, inf, zero variance
n_rows = len(pnl_values)                           # n
sharpe = pnl_values.mean() / pnl_values.std(ddof=1)   # per-row Sharpe, std with n - 1
variance_term = _sharpe_variance_term(pnl_values, sharpe)   # V = 1 - skew * SR + (kurtosis - 1) / 4 * SR^2
z_score = (sharpe - benchmark_sharpe) * np.sqrt(n_rows - 1) / np.sqrt(variance_term)
return float(stats.norm.cdf(z_score))              # Phi(z)
```

`_sharpe_variance_term` computes `stats.skew(pnl_values)` and `stats.kurtosis(pnl_values, fisher=False)` and returns the bracket $V$.

**Synthetic data with a planted answer.** Three PnL series of 504 days: one with mean exactly 0 (planted answer: PSR 0.5), one with a real edge of true daily Sharpe 0.15 (about 2.4 a year; planted answer: close to 1), and the best of the 100 noise strategies from section 1.

```python
zero_mean_pnl = noise_pnl[0] - noise_pnl[0].mean()            # mean exactly 0
real_edge_pnl = pd.Series(np.random.default_rng(1).normal(0.15, 1, size=n_days))   # true daily Sharpe 0.15
best_noise_pnl = noise_pnl[annual_sharpes.idxmax()]

for label, pnl in [("zero mean", zero_mean_pnl), ("real edge", real_edge_pnl), ("best of 100 noise", best_noise_pnl)]:
    print(f"{label:18s} PSR = {overfitting.probabilistic_sharpe_ratio(pnl):.3f}")
```

**How to read the output.** Zero mean gives exactly 0.500, a coin flip. The real edge gives 0.997, convincing. The best of the 100 noise strategies gives 0.996, which looks just as convincing and is completely wrong, because the PSR is computed from one PnL series and has no way of knowing that this series was the maximum of 100. Section 7 fixes that.

**When it breaks / common mistakes.**

- **Selection.** The PSR of the best of many variants is biased upwards (shown above). Use the DSR.
- **Autocorrelation.** Same as section 2: it makes $n$ look bigger than it is, so the PSR is too high.
- **Annual benchmark.** To test "annual Sharpe above 1", pass `benchmark_sharpe` equal to $1/\sqrt{252} = 0.063$, not 1.
- **Tick data.** Thousands of rows that are mostly zero PnL give a huge $n$ and a huge kurtosis. Aggregate to daily PnL first.

**Check your understanding (section 4)**

1. What PSR does a PnL with a negative mean get against $SR^* = 0$: above or below 0.5?
2. You double the length of a backtest and the Sharpe stays the same. By what factor does $z$ grow?
3. Why does the PSR of the best noise strategy come out at 0.996 even though its true Sharpe is 0?

## 5. The minimum track record length (MinTRL)

**The problem.** Someone shows you 6 months of backtest with an annual Sharpe of 1. Is 6 months enough? The MinTRL answers "how many rows would you need for the PSR to reach a confidence level $c$ (say 0.95)?"

**Prerequisites.** Section 4 (PSR) and section 3 ($\Phi^{-1}$).

**Derivation.** Set the PSR equal to $c$ and solve for $n$, one step at a time:

$$\begin{aligned}
\Phi(z) &= c && \text{the PSR reaches the confidence level} \\
z &= \Phi^{-1}(c) && \text{apply } \Phi^{-1} \text{ to both sides} \\
\frac{(\widehat{SR} - SR^*)\sqrt{n-1}}{\sqrt{V}} &= \Phi^{-1}(c) && \text{write out } z \\
\sqrt{n-1} &= \frac{\sqrt{V}\,\Phi^{-1}(c)}{\widehat{SR} - SR^*} && \text{multiply by } \sqrt{V}\text{, divide by } \widehat{SR} - SR^* \\
n &= 1 + V \left(\frac{\Phi^{-1}(c)}{\widehat{SR} - SR^*}\right)^2 && \text{square both sides, add 1}
\end{aligned}$$

$$\text{MinTRL} = 1 + \left(1 - \gamma_3\widehat{SR} + \frac{\gamma_4 - 1}{4}\widehat{SR}^2\right)\left(\frac{\Phi^{-1}(c)}{\widehat{SR} - SR^*}\right)^2$$

- $c$: the confidence you want, `confidence` in the code. $\Phi^{-1}(0.95) = 1.645$.
- The squared fraction is why small Sharpe ratios are so expensive: halve the Sharpe and you need 4 times the data.
- If $\widehat{SR} \le SR^*$ no amount of data helps, and the library returns `inf`.
- The answer is in rows. For daily PnL divide by 252 for years.

**Nearest related concept.** A power or sample-size calculation for a t-test: "how many observations to detect an effect of this size". Both have the effect size squared in the denominator. They differ in that the MinTRL plugs in the measured Sharpe as if it were the truth and adds the skew/kurtosis correction $V$.

**Worked example by hand.** The toy: $V = 0.6964$, $\widehat{SR} = 0.5345$, $c = 0.95$. $\left(1.6449/0.5345\right)^2 = 3.0773^2 = 9.470$; times $V$ gives $6.595$; plus 1 gives $7.59$ rows. We have 5 rows, which is fewer, and that agrees with the PSR of 0.900 being below 0.95.

```python
z_needed = stats.norm.ppf(0.95)
by_hand_rows = 1 + toy_variance_term * (z_needed / (toy_sharpe - 0.0)) ** 2
print(f"by hand: {by_hand_rows:.2f} rows | library: {overfitting.minimum_track_record_length(toy_pnl, confidence=0.95):.2f} rows")

# Planted answer: PnL rescaled so its daily Sharpe is exactly annual_sharpe / sqrt(252).
for annual_sharpe in [0.5, 1.0, 2.0]:
    daily_mean = annual_sharpe / np.sqrt(252)
    pnl = pd.Series(np.random.default_rng(2).normal(size=5000))
    pnl = (pnl - pnl.mean()) / pnl.std() + daily_mean          # std exactly 1, mean exactly daily_mean
    rows_needed = overfitting.minimum_track_record_length(pnl, confidence=0.95)
    print(f"annual Sharpe {annual_sharpe}: need about {rows_needed / 252:.1f} years of daily PnL")
```

**How to read the output.** With near-normal PnL, an annual Sharpe of 2 needs 0.7 years, a Sharpe of 1 needs 2.7 years, and a Sharpe of 0.5 needs 10.8 years: halving the Sharpe from 1 to 0.5 multiplies the requirement by about 4, as the squared fraction says. Six months of backtest at Sharpe 1 proves very little.

**When it breaks.** It treats the measured Sharpe as the true one. If the Sharpe is inflated by selection (section 6), the true Sharpe is smaller and the real MinTRL is longer than the formula says.

**Check your understanding (section 5)**

1. A strategy needs 3 years at Sharpe 1. Roughly how long at Sharpe 3?
2. What does `minimum_track_record_length` return for a strategy with negative mean PnL, and why?
3. Raising $c$ from 0.95 to 0.99 changes $\Phi^{-1}(c)$ from 1.645 to 2.326. By what factor does $\text{MinTRL} - 1$ grow?

## 6. The multiple-trials problem: the expected maximum of $N$ noise Sharpes

**The problem.** In section 1 the best of 100 zero-Sharpe strategies showed 1.92 a year. Before we can correct for selection we need to know how big that maximum is expected to be, as a function of the number of trials $N$.

**Prerequisites.** Sections 2 and 3.

**Building it up.**

1. **One useless strategy.** If its true Sharpe is 0, section 2 says its measured per-row Sharpe is approximately $\mathcal{N}(0, \sigma_{SR}^2)$, with $\sigma_{SR} \approx 1/\sqrt{n-1}$. Here $\sigma_{SR}$ is the standard deviation of the measured Sharpe ratios across trials. Dividing by $\sigma_{SR}$ turns each Sharpe into a standard normal draw, so we can study the maximum of $N$ standard normals $Z_1, \dots, Z_N$ and multiply by $\sigma_{SR}$ at the end.
2. **The exact distribution of the maximum.** The maximum is at most $x$ exactly when every one of the $N$ draws is at most $x$. For independent draws the probabilities multiply:
$$P(\max_i Z_i \le x) = \Phi(x)^N.$$
3. **Where the maximum typically sits.** Write $1 - \Phi(x)$ for the probability that one draw lands above $x$. For large $N$, $\Phi(x)^N = (1 - (1-\Phi(x)))^N \approx e^{-N(1-\Phi(x))}$ (the rule $(1 - u)^N \approx e^{-Nu}$ for small $u$). Define the level $a_N$ that one of $N$ draws exceeds on average: $N(1 - \Phi(a_N)) = 1$, which is
$$a_N = \Phi^{-1}\!\left(1 - \tfrac{1}{N}\right).$$
At $x = a_N$ the probability that the max is below is $e^{-1} = 0.37$.
4. **How spread out the maximum is.** Define a second level $a_N + b_N$ with $N(1 - \Phi(a_N + b_N)) = e^{-1}$, which is
$$a_N + b_N = \Phi^{-1}\!\left(1 - \tfrac{1}{Ne}\right),$$
where $e = 2.71828$ is Euler's number. At that level the probability that the max is below is $e^{-e^{-1}} = 0.69$.
5. **The Gumbel limit.** A theorem from extreme value theory (Fisher-Tippett-Gnedenko) says that for large $N$ the maximum of $N$ normals, recentred by $a_N$ and rescaled by $b_N$, follows the **Gumbel distribution**: $P(\max \le a_N + b_N u) \approx e^{-e^{-u}}$. Check: $u = 0$ gives $e^{-1}$ and $u = 1$ gives $e^{-e^{-1}}$, matching steps 3 and 4. The mean of a standard Gumbel distribution is the **Euler-Mascheroni constant**
$$\gamma = \lim_{m \to \infty}\left(1 + \tfrac12 + \tfrac13 + \dots + \tfrac1m - \ln m\right) = 0.5772\ldots$$
(the gap between the harmonic sum and the natural log; `np.euler_gamma` in code). So the expected maximum is location plus $\gamma$ times scale:
$$E[\max_i Z_i] \approx a_N + \gamma\, b_N = (1 - \gamma)\,\Phi^{-1}\!\left(1 - \tfrac1N\right) + \gamma\,\Phi^{-1}\!\left(1 - \tfrac{1}{Ne}\right).$$
The second form just regroups $a_N + \gamma b_N = (1-\gamma)a_N + \gamma(a_N + b_N)$: a weighted average of the two levels with weights $1 - \gamma = 0.4228$ and $\gamma = 0.5772$.
6. **Back to Sharpe units.** Multiply by $\sigma_{SR}$:
$$SR_{\text{luckiest}} = \sigma_{SR}\left((1 - \gamma)\,\Phi^{-1}\!\left(1 - \tfrac1N\right) + \gamma\,\Phi^{-1}\!\left(1 - \tfrac{1}{Ne}\right)\right).$$
With $N = 1$ there is no "best of", and the library returns 0.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $N$ | number of trials | strategy variants you tried, `n_trials` | 100 (synthetic), 10 (real) |
| $\sigma_{SR}$ | spread of trial Sharpes | std of the per-row Sharpe across variants, `trials_sharpe_std` | 0.046 per day (synthetic) |
| $a_N$ | typical max level | $\Phi^{-1}(1 - 1/N)$ | 2.326 for $N = 100$ |
| $a_N + b_N$ | upper level | $\Phi^{-1}(1 - 1/(Ne))$ | 2.680 for $N = 100$ |
| $\gamma$ | Euler-Mascheroni constant | mean of the standard Gumbel | 0.5772 |
| $e$ | Euler's number | base of the natural log | 2.71828 |
| $SR_{\text{luckiest}}$ | expected max noise Sharpe | the bar a selected Sharpe has to clear | 0.116 per day for $N = 100$ |

**Nearest related concept.** The Bonferroni correction from lecture 02c: with $N$ tests, require each p-value below $\alpha/N$. Both raise the bar as $N$ grows. Bonferroni raises the significance threshold to the $1 - \alpha/N$ quantile; the expected maximum raises the benchmark to roughly the $1 - 1/N$ quantile, the place the best noise result is expected to land.

**Worked example by hand.** $N = 10$: $a_{10} = \Phi^{-1}(0.9) = 1.2816$. $1 - 1/(10e) = 1 - 0.03679 = 0.96321$, and $\Phi^{-1}(0.96321) = 1.7892$. So $E[\max] \approx 0.4228 \times 1.2816 + 0.5772 \times 1.7892 = 0.5419 + 1.0327 = 1.5746$. With $N = 100$: $0.4228 \times 2.3263 + 0.5772 \times 2.6802 = 2.5306$. Ten times more trials only raises the expected maximum by about 1 standard deviation: the maximum grows like $\sqrt{2\ln N}$, slowly.

```python
euler_gamma = np.euler_gamma   # 0.5772...
simulation = np.random.default_rng(7)
for n_trials in [3, 10, 100]:
    typical_level = stats.norm.ppf(1 - 1 / n_trials)              # a_N
    upper_level = stats.norm.ppf(1 - 1 / (n_trials * np.e))       # a_N + b_N
    formula = (1 - euler_gamma) * typical_level + euler_gamma * upper_level
    simulated = simulation.normal(size=(20_000, n_trials)).max(axis=1).mean()   # average max over 20,000 repeats
    print(f"N = {n_trials:3d}: a_N {typical_level:.4f}, a_N + b_N {upper_level:.4f}, formula {formula:.4f}, simulated {simulated:.4f}")

# The library's helper does the same, times sigma_SR (here 1).
print("library _expected_max_sharpe(10, 1.0):", round(overfitting._expected_max_sharpe(10, 1.0), 4))
```

**How to read the output.** The formula is close to the simulated average maximum, a little high (by about 0.02 at $N = 3$ and 0.03 at $N = 10$ and $N = 100$) because the Gumbel limit is only exact for very large $N$. A slightly too-high bar errs on the side of caution.

Now the 100 noise strategies of section 1. Their per-day Sharpe ratios have a spread $\sigma_{SR}$ that we can measure directly, and $1/\sqrt{n-1}$ is the theory.

```python
daily_sharpes_noise = noise_pnl.mean() / noise_pnl.std()   # per-period Sharpe of every variant we tried
trials_std = daily_sharpes_noise.std()
expected_best = overfitting._expected_max_sharpe(100, trials_std)
print(f"spread of the 100 Sharpes: measured {trials_std:.4f}, theory 1/sqrt(n-1) = {1 / np.sqrt(n_days - 1):.4f}")
print(f"expected best of 100: {expected_best:.4f} per day = {expected_best * np.sqrt(252):.2f} per year")
print(f"actual best of 100:   {daily_sharpes_noise.max():.4f} per day = {daily_sharpes_noise.max() * np.sqrt(252):.2f} per year")
```

The theory says the best of 100 useless strategies should show about 1.85 a year and we saw 1.92, so the 1.92 of section 1 is what selection alone produces.

**When it breaks.** The formula assumes the $N$ trials are independent. Variants that are near-copies (window 20 vs window 21) are strongly correlated, and their maximum is smaller than for $N$ independent ones. Count clusters of similar variants as one trial each, or measure $\sigma_{SR}$ from your actual grid.

**Check your understanding (section 6)**

1. What is $P(\max \le 0)$ for $N = 10$ independent standard normals?
2. Why does $SR_{\text{luckiest}}$ scale with $\sigma_{SR}$?
3. Going from 100 to 1,000 trials, does the expected maximum grow by more or less than going from 10 to 100?

## 7. The deflated Sharpe ratio (DSR)

**The problem.** The PSR of the best noise strategy was 0.996. We need a PSR that knows how many variants were tried.

**Prerequisites.** Sections 4 and 6.

**Building it up.** The PSR asks "is the true Sharpe above $SR^*$?" With $SR^* = 0$ it compares against a useless strategy. But we didn't pick a random useless strategy, we picked the best of $N$. So compare against the best of $N$ useless ones: set the benchmark to section 6's expected maximum.

$$\text{DSR} = \text{PSR}\!\left(SR^* = SR_{\text{luckiest}}\right) = \Phi\!\left(\frac{(\widehat{SR} - SR_{\text{luckiest}})\sqrt{n-1}}{\sqrt{1 - \gamma_3\,\widehat{SR} + \frac{\gamma_4 - 1}{4}\widehat{SR}^2}}\right)$$

All the symbols are from the PSR table (section 4) and the expected-maximum table (section 6). The DSR is always at most the PSR, it equals the PSR when $N = 1$, and it falls as $N$ grows. Read it as the probability that the strategy beats the luckiest useless strategy you'd expect from this search.

In `deflated_sharpe_ratio`, `trials_sharpe_std` is $\sigma_{SR}$. If you leave it as `None`, the library uses $1/\sqrt{n-1}$, the spread pure noise would give. Better: measure it from your grid search, as we do below.

**Nearest related concept.** The PSR itself: the DSR is the same formula with a moving benchmark. Compared with PBO (section 9): the DSR needs only the winner's PnL plus two summary numbers ($N$, $\sigma_{SR}$); PBO needs the PnL of every variant but no formula for the maximum.

**Worked example by hand.** The toy PnL, pretending it was the best of $N = 3$ variants whose Sharpe ratios had spread $\sigma_{SR} = 0.2$:

1. $E[\max]$ for $N = 3$: $\Phi^{-1}(2/3) = 0.4307$, $\Phi^{-1}(1 - 1/(3e)) = \Phi^{-1}(0.8774) = 1.1620$, so $0.4228 \times 0.4307 + 0.5772 \times 1.1620 = 0.8528$.
2. $SR_{\text{luckiest}} = 0.2 \times 0.8528 = 0.1706$.
3. $z = (0.5345 - 0.1706) \times 2 / 0.8345 = 0.8723$.
4. $\text{DSR} = \Phi(0.8723) = 0.808$, down from the PSR of 0.900.

```python
luckiest = 0.2 * ((1 - euler_gamma) * stats.norm.ppf(1 - 1 / 3) + euler_gamma * stats.norm.ppf(1 - 1 / (3 * np.e)))
z_deflated = (toy_sharpe - luckiest) * np.sqrt(len(toy_pnl) - 1) / np.sqrt(toy_variance_term)
print(f"by hand: SR_luckiest {luckiest:.4f}, z {z_deflated:.4f}, DSR {stats.norm.cdf(z_deflated):.3f}")
print(f"library: DSR {overfitting.deflated_sharpe_ratio(toy_pnl, n_trials=3, trials_sharpe_std=0.2):.3f}")
```

**The code.** The body of `deflated_sharpe_ratio` checks the inputs, sets $\sigma_{SR} = 1/\sqrt{n-1}$ if you left `trials_sharpe_std` as `None`, then:

```python
luckiest_useless_sharpe = _expected_max_sharpe(int(n_trials), trials_sharpe_std)   # section 6
return probabilistic_sharpe_ratio(pnl_values, benchmark_sharpe=luckiest_useless_sharpe)   # section 4
```

`_expected_max_sharpe` returns 0 for one trial and otherwise `trials_sharpe_std * ((1 - euler_gamma) * norm.ppf(1 - 1/N) + euler_gamma * norm.ppf(1 - 1/(N e)))`.

**Synthetic data with a planted answer.** The best of 100 noise strategies (true Sharpe 0, so the right answer is "not convincing"), and the real-edge PnL (true daily Sharpe 0.15) deflated as if we'd tried 1, 10, 100 or 1,000 variants to find it.

```python
print("best of 100 noise:  PSR", round(overfitting.probabilistic_sharpe_ratio(best_noise_pnl), 3),
      "-> DSR", round(overfitting.deflated_sharpe_ratio(best_noise_pnl, n_trials=100, trials_sharpe_std=trials_std), 3))
print()
for n_trials in [1, 10, 100, 1000]:
    print(f"real edge, if we'd tried {n_trials:4d} variants: DSR = {overfitting.deflated_sharpe_ratio(real_edge_pnl, n_trials):.3f}")
```

**How to read the output.** The best noise strategy drops from a PSR of 0.996 to a DSR of 0.543: once you admit it was the best of 100, it's a coin flip. The real edge keeps 0.997 with one trial, falls to 0.872 with 10, 0.571 with 100 and 0.293 with 1,000. The same PnL is convincing as one pre-planned test and doubtful as the winner of a big search, because the evidence depends on the search as well as on the PnL.

**When it breaks / common mistakes.**

- **Counting trials dishonestly.** The DSR deflates only for the trials you tell it about. Every idea you tried and dropped counts.
- **Correlated trials.** Near-identical variants overstate $N$ and make the DSR too harsh; count clusters instead.
- **Default $\sigma_{SR}$.** `None` assumes the variants' Sharpe ratios spread like pure noise. If your variants are very similar, the real spread is smaller; pass the measured one.

**Check your understanding (section 7)**

1. What is the DSR with `n_trials=1`?
2. Why does a bigger $\sigma_{SR}$ lower the DSR?
3. You tried 50 variants but only report the DSR with `n_trials=5`. Is the reported DSR too high or too low?

## 8. Counting splits: $\binom{n}{k}$ by hand

**The problem.** Sections 9 and 11 use every possible way of choosing some time chunks as the test set. We need to count those ways, and know which chunk lands in how many of them.

**Prerequisites.** None.

**Building it up.**

1. **Ordered choices.** Picking $k$ things out of $n$ one at a time, with the order mattering: $n$ options for the first, $n-1$ for the second, down to $n-k+1$ for the $k$-th. That's $n(n-1)\cdots(n-k+1) = \frac{n!}{(n-k)!}$, where $n! = n \times (n-1) \times \dots \times 1$ is the **factorial** (and $0! = 1$).
2. **Unordered choices.** A test set $\{0, 2\}$ is the same set as $\{2, 0\}$. Every set of $k$ things was counted once per ordering, and there are $k!$ orderings of $k$ things. Divide:
$$\binom{n}{k} = \frac{n!}{k!\,(n-k)!},$$
read "$n$ choose $k$" (`math.comb(n, k)` in Python, `itertools.combinations` lists them).
3. **How many sets contain one particular item.** Fix item $g$. The rest of the set is $k-1$ items picked from the other $n-1$: $\binom{n-1}{k-1}$ sets.

**Worked example by hand.** $\binom{4}{2}$: ordered pairs $4 \times 3 = 12$, each set counted $2! = 2$ times, so $6$. Listed: $\{0,1\}, \{0,2\}, \{0,3\}, \{1,2\}, \{1,3\}, \{2,3\}$. Item 0 appears in $\binom{3}{1} = 3$ of them, and so does every other item. Then the two counts the rest of the lecture uses:

- $\binom{10}{5} = \frac{10 \times 9 \times 8 \times 7 \times 6}{5 \times 4 \times 3 \times 2 \times 1} = \frac{30240}{120} = 252$.
- $\binom{6}{2} = \frac{6 \times 5}{2} = 15$, and $\binom{5}{1} = 5$.

**Nearest related concept.** The number of walk-forward splits in lecture 07, which grows linearly with the data length (one split per step). $\binom{n}{k}$ grows much faster with $n$ because it uses every subset, not only the ones that respect time order.

```python
four_choose_two = list(itertools.combinations(range(4), 2))
print("all ways to pick 2 of 4:", four_choose_two, "->", len(four_choose_two), "| math.comb(4, 2) =", math.comb(4, 2))
print("sets containing item 0:", [pick for pick in four_choose_two if 0 in pick], "| comb(3, 1) =", math.comb(3, 1))
print("comb(10, 5) =", math.comb(10, 5), "| comb(6, 2) =", math.comb(6, 2), "| comb(5, 1) =", math.comb(5, 1),
      "| comb(16, 8) =", math.comb(16, 8))
```

**Check your understanding (section 8)**

1. Compute $\binom{5}{2}$ by hand and list the sets.
2. In $\binom{6}{2} = 15$ test sets, how many contain chunk 3?
3. Why is $\binom{n}{k} = \binom{n}{n-k}$?

## 9. CSCV and the probability of backtest overfitting (PBO)

**The problem.** The DSR needs a formula for the luckiest noise Sharpe and assumes independent trials. In section 12 the 10 windows are strongly related. We want a direct test that uses the PnL of every variant: does picking the best variant on one part of the data give a good variant on the other part?

**Prerequisites.** Section 8 ($\binom{n}{k}$), lecture 07 (in-sample vs out-of-sample).

### 9.1 One split

Take $N$ variants (columns of a PnL matrix). Split the rows into an **in-sample** (IS) half and an **out-of-sample** (OOS) half. Pick the variant with the best IS Sharpe, then look at where it ranks OOS, because if selection works it should be in the top half OOS. One split gives one yes/no answer, which is one noisy draw.

### 9.2 Many symmetric splits: CSCV

**Combinatorially symmetric cross-validation** (CSCV) does the one-split experiment for every possible half:

1. Cut the rows into $S$ contiguous chunks in time order ($S$ even; `n_blocks`; we use $S = 10$). Never shuffle.
2. For each of the $\binom{S}{S/2}$ ways of choosing half the chunks: those chunks are IS, the rest are OOS. With $S = 10$ that's 252 splits. "Symmetric" because every IS half is some other split's OOS half.
3. Pick $n^* =$ the variant with the highest IS Sharpe.
4. Rank all $N$ variants by OOS Sharpe: rank 1 = worst, rank $N$ = best (`scipy.stats.rankdata`; ties get the average rank).
5. **Relative rank** $\omega = \text{rank}(n^*) / (N + 1)$. Dividing by $N+1$ (not $N$) keeps $\omega$ strictly between 0 and 1: the best possible is $N/(N+1)$, the worst $1/(N+1)$, and the middle is $0.5$.
6. **Logit** $\lambda = \ln\!\left(\frac{\omega}{1 - \omega}\right)$. The logit maps $(0, 1)$ onto the whole number line, with $0.5 \mapsto 0$, and it is symmetric: $\omega$ and $1 - \omega$ give $\pm$ the same $\lambda$. $\lambda > 0$ means the IS winner landed above the OOS median, $\lambda \le 0$ at or below it.
7. $\text{PBO} = \frac{1}{\#\text{splits}}\,\#\{\text{splits with } \lambda \le 0\}$, the fraction of splits where the IS winner did no better than the median OOS.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $S$ | number of chunks | `n_blocks`, even | 10 |
| $\binom{S}{S/2}$ | number of splits | every IS half | 252 |
| $N$ | number of variants | columns of `pnl_matrix` | 10 windows (real) |
| $n^*$ | IS winner | `np.argmax` of IS Sharpe | |
| $\omega$ | relative rank | $\text{rank}/(N+1)$ | between $1/11$ and $10/11$ |
| $\lambda$ | logit of $\omega$ | $\ln(\omega/(1-\omega))$ | between $-2.3$ and $2.3$ |
| PBO | probability of backtest overfitting | fraction of splits with $\lambda \le 0$ | 0.5 for noise, 0.67 (real) |

**How to read PBO.** A PBO of about 0.5 means picking the IS winner is a coin flip that tells you nothing. A PBO near 0 means the IS winner really is good OOS. A PBO above 0.5 means picking the IS winner actively hurts, which happens when the variants are fitted to noise that reverses.

**Nearest related concept.** The DSR (section 7). Both answer "is the selected strategy's performance due to selection?" The DSR uses a formula and only the winner's PnL; PBO uses every variant's PnL and no distributional formula, so it copes with correlated variants. The cost is that each half has only half the rows, so every Sharpe in it is noisier.

### 9.3 Worked example by hand: 4 strategies, 4 chunks

PnL matrix, 8 rows, 4 strategies (A to D). Chunks of 2 rows: chunk 0 = rows 0-1, chunk 1 = rows 2-3, chunk 2 = rows 4-5, chunk 3 = rows 6-7.

| row | A | B | C | D |
|---|---|---|---|---|
| 0 | 3 | 1 | 0 | -1 |
| 1 | 1 | 0 | 2 | 0 |
| 2 | 2 | 1 | -1 | -2 |
| 3 | 2 | 0 | 1 | 1 |
| 4 | -1 | 1 | 2 | 2 |
| 5 | 1 | 0 | 0 | 2 |
| 6 | -2 | 1 | 1 | 3 |
| 7 | 0 | 0 | -1 | 1 |

$S = 4$, so there are $\binom{4}{2} = 6$ splits. Take the first one: IS = chunks $\{0, 1\}$ = rows 0-3, OOS = chunks $\{2, 3\}$ = rows 4-7.

**IS Sharpe ratios** (mean / `ddof=1` std of 4 numbers):

- A: $(3, 1, 2, 2)$, mean 2, deviations $(1, -1, 0, 0)$, variance $2/3$, std 0.8165, Sharpe $2.449$.
- B: $(1, 0, 1, 0)$, mean 0.5, deviations $\pm 0.5$, variance $1/3$, std 0.5774, Sharpe $0.866$.
- C: $(0, 2, -1, 1)$, mean 0.5, squared deviations sum to 5, variance $5/3$, std 1.2910, Sharpe $0.387$.
- D: $(-1, 0, -2, 1)$, mean $-0.5$, std 1.2910, Sharpe $-0.387$.

The IS winner is A.

**OOS Sharpe ratios** (rows 4-7): A $(-1, 1, -2, 0)$: $-0.387$. B $(1, 0, 1, 0)$: $0.866$. C $(2, 0, 1, -1)$: $0.387$. D $(2, 2, 3, 1)$: $2.449$.

**Rank** of A out of sample: it's the worst, rank 1. $\omega = 1/(4+1) = 0.2$. $\lambda = \ln(0.2/0.8) = \ln 0.25 = -1.386 \le 0$: this split counts as overfit. With $N = 4$ the only possible values are $\omega \in \{0.2, 0.4, 0.6, 0.8\}$ and $\lambda \in \{-1.386, -0.405, 0.405, 1.386\}$.

The code below does all 6 splits; check one more row by hand, then count the $\lambda \le 0$ rows.

```python
toy_matrix = pd.DataFrame({
    "A": [3, 1, 2, 2, -1, 1, -2, 0],
    "B": [1, 0, 1, 0, 1, 0, 1, 0],
    "C": [0, 2, -1, 1, 2, 0, 1, -1],
    "D": [-1, 0, -2, 1, 2, 2, 3, 1],
}, dtype=float)
toy_values = toy_matrix.to_numpy()
n_chunks = 4
chunks = np.array_split(np.arange(len(toy_matrix)), n_chunks)   # [rows 0-1], [2-3], [4-5], [6-7]

table = []
for in_sample_chunks in itertools.combinations(range(n_chunks), n_chunks // 2):
    in_sample_rows = np.concatenate([chunks[chunk] for chunk in in_sample_chunks])
    out_of_sample_rows = np.concatenate([chunks[chunk] for chunk in range(n_chunks) if chunk not in in_sample_chunks])
    in_sample_sharpe = toy_values[in_sample_rows].mean(axis=0) / toy_values[in_sample_rows].std(axis=0, ddof=1)
    out_of_sample_sharpe = toy_values[out_of_sample_rows].mean(axis=0) / toy_values[out_of_sample_rows].std(axis=0, ddof=1)
    picked = int(np.argmax(in_sample_sharpe))
    rank = stats.rankdata(out_of_sample_sharpe)[picked]          # 1 = worst OOS, 4 = best
    relative_rank = rank / (toy_values.shape[1] + 1)              # omega
    table.append({"IS chunks": in_sample_chunks, "IS winner": toy_matrix.columns[picked],
                  "IS Sharpes": np.round(in_sample_sharpe, 3), "OOS Sharpes": np.round(out_of_sample_sharpe, 3),
                  "OOS rank": rank, "omega": relative_rank, "lambda": round(np.log(relative_rank / (1 - relative_rank)), 3)})
toy_table = pd.DataFrame(table)
print("PBO by hand:", (toy_table["lambda"] <= 0).mean(),
      "| library:", overfitting.probability_of_backtest_overfitting(toy_matrix, n_blocks=4)["pbo"])
toy_table
```

Read the table. A is great early and bad late, D is the reverse. In the two splits where the IS half is the first half (chunks 0, 1) or the second half (chunks 2, 3), the IS winner is A or D and it is the worst OOS: $\lambda = -1.386$. In the other four splits B wins IS (its Sharpe is 0.866 in every chunk because its PnL pattern repeats) and ranks 4 or 3.5 out of 4 OOS: $\lambda > 0$. So 2 of 6 splits have $\lambda \le 0$ and $\text{PBO} = 2/6 = 0.333$. The by-hand loop and the library agree.

**The code.** The body of `probability_of_backtest_overfitting` is the loop above with three differences: it validates the inputs (at least 2 strategies, no NaNs, an even `n_blocks`, at least 2 rows per block), it computes Sharpe ratios with `_sharpe_per_column` (which returns 0 for a column that never moves instead of dividing by 0), and it returns `{"pbo": ..., "n_splits": ..., "logits": ...}` so you can plot the $\lambda$ histogram. The two key lines:

```python
relative_rank = out_of_sample_ranks[picked] / (n_strategies + 1)   # "omega", strictly between 0 and 1
logits.append(np.log(relative_rank / (1 - relative_rank)))          # "lambda"
```

**Synthetic data with a planted answer.** 30 variants, 1,000 rows, three cases:

- plain noise (planted answer: PBO near 0.5);
- zero-mean noise, every column's full-sample mean forced to exactly 0 (planted answer: PBO near 1, because a good IS half forces a bad OOS half);
- one real edge, variant 0 gets $+0.15$ per row (planted answer: PBO near 0).

```python
noise_30 = pd.DataFrame(np.random.default_rng(3).normal(size=(1000, 30)))
zero_mean_noise = noise_30 - noise_30.mean()      # every variant's full-sample mean is exactly 0
with_edge = noise_30.copy()
with_edge[0] = with_edge[0] + 0.15                # variant 0 has a real edge

figure, charts = plt.subplots(1, 3, figsize=(13, 3), sharey=True)
for chart, (label, pnl_matrix_case) in zip(charts, [("plain noise", noise_30), ("zero-mean noise", zero_mean_noise), ("one real edge", with_edge)]):
    result = overfitting.probability_of_backtest_overfitting(pnl_matrix_case, n_blocks=10)
    print(f"{label:16s} PBO = {result['pbo']:.3f} over {result['n_splits']} splits")
    chart.hist(result["logits"], bins=20, color="grey")
    chart.axvline(0, color="red", ls="--")
    chart.set_title(f"{label}: PBO = {result['pbo']:.2f}")
    chart.set_xlabel("logit lambda (right of red = winner stays above median)")
plt.tight_layout();

# One noisy PBO is one draw: repeat plain noise with 20 different seeds.
repeat_pbos = [overfitting.probability_of_backtest_overfitting(pd.DataFrame(np.random.default_rng(100 + seed).normal(size=(1000, 30))), 10)["pbo"]
               for seed in range(20)]
print(f"plain noise, 20 seeds: mean PBO {np.mean(repeat_pbos):.2f}, range {min(repeat_pbos):.2f} to {max(repeat_pbos):.2f}")
```

**How to read the output.**

- **Plain noise**: the logits spread on both sides of 0. This run gives 0.417. Over 20 seeds the PBO averages 0.43, and single runs range from 0.08 to 0.86: the 252 splits share the same data, so they are far from 252 independent experiments. So one PBO on pure noise is about 0.5 with a wide spread, and a single PBO between about 0.3 and 0.7 is not evidence either way.
- **Zero-mean noise**: PBO 1, which means picking the winner always hurts. This is the extreme form of tuning on noise that reverses.
- **One real edge**: PBO near 0: the IS winner is variant 0 nearly every time, and it stays on top OOS.

**When it breaks / common mistakes.**

- **Short data.** Each half has $n/2$ rows; noisy halves push the PBO towards 0.5.
- **Near-identical variants.** Ranks are decided by tiny differences, and the PBO is noisy.
- **Shuffling rows.** Never: the chunks must be contiguous in time.

**Check your understanding (section 9)**

1. With $N = 9$ variants, what is $\omega$ for the median rank 5, and what is $\lambda$?
2. Why does zero-mean noise give PBO = 1?
3. A PBO of 0.1 from 252 splits: what does it say about the rule "pick the best IS variant"?

## 10. Purging and the embargo

**The problem.** Our strategy's position on day $t$ is $-\text{zscore}$ of the price over the last `window` days. A test row at the start of a test chunk uses prices from the training chunk just before it, and a training row just after a test chunk uses prices from inside the test chunk. Information leaks across the boundary in both directions, so test results look better than they would on truly unseen data.

**Prerequisites.** Lecture 07 (the embargo in `walk_forward_splits`).

### Building it up

1. **Information window.** Every row has a span of time it depends on: a rolling feature looks back `window` rows; a target such as "the 5-day forward return" looks forward 5 rows.
2. **Purging** (López de Prado's term) removes from the training set every row whose information window overlaps a test row.
3. **The embargo** removes an extra gap of rows right after each test chunk, because serial correlation means rows just after the test period still carry information about it.
4. `combinatorial_purged_cv_splits` does both with one number, `embargo`: it drops `embargo` rows from training on each side of every test chunk. Set it to at least your longest lookback window or target horizon.

**Nearest related concept.** The `embargo` of `walk_forward_splits` in lecture 07. It is the same idea, a gap between training and test rows. The difference is that in walk-forward all training rows come before the test rows, so only the gap before the test chunk matters; in CPCV training rows can sit on both sides of a test chunk, so both sides need a gap.

**Worked example by hand.** 12 rows, 3 chunks (rows 0-3, 4-7, 8-11), test chunk = the middle one, embargo 1. Test rows: 4 to 7. Remove rows $4 - 1 = 3$ to $7 + 1 = 8$ from training. Training rows: 0, 1, 2, 9, 10, 11.

```python
splits_12 = overfitting.combinatorial_purged_cv_splits(n_rows=12, n_groups=3, n_test_groups=1, embargo=1)
for train_rows, test_rows in splits_12:
    print("test:", test_rows, "| train:", train_rows)
```

The middle line is the hand example. The first and last test chunks only lose rows on one side, because there is nothing on the other side.

**The code.** For each test set, the body starts with every row allowed in training and knocks out each test chunk plus `embargo` rows on both sides:

```python
allowed_in_training = np.ones(n_rows, dtype=bool)
for group in test_groups:
    first_row, last_row = groups[group][0], groups[group][-1]
    allowed_in_training[max(0, first_row - embargo) : last_row + embargo + 1] = False
train_rows = np.flatnonzero(allowed_in_training)   # the row numbers still True
```

`max(0, ...)` stops a negative start index (which in numpy would count from the end). If the embargo removes every training row it raises `ValueError`.

**When it breaks.** Too small an embargo leaks; too big an embargo throws away training data (and can empty the training set). Purging handles overlap from your own features and targets, not information that leaks through a third asset or a market-wide event.

**Check your understanding (section 10)**

1. With 12 rows, 3 chunks, embargo 2, and the first chunk as the test set, what are the training rows?
2. Your target is the 5-day forward return and your longest feature window is 20 days. Which side of the test chunk needs the 20-row gap, and which the 5-row gap?

## 11. CPCV: many backtest paths instead of one

**The problem.** Walk-forward (lecture 07) gives one out-of-sample history and so one Sharpe ratio, which is a single draw of luck. We want several full-length out-of-sample histories from the same data, so we can see a spread of Sharpe ratios.

**Prerequisites.** Sections 8 and 10.

**Building it up.**

1. **Splits.** Cut the rows into $N$ chunks (`n_groups`). Use every choice of $k$ chunks (`n_test_groups`) as the test set, the rest (minus the embargo) as training. That's $\binom{N}{k}$ splits. With $k = 1$ it's ordinary purged $k$-fold cross-validation.
2. **How often each chunk is tested.** By section 8, chunk $g$ is in $\binom{N-1}{k-1}$ of the test sets.
3. **Paths.** A **path** is one full-length out-of-sample history: for every chunk, one test result. Since every chunk has $\binom{N-1}{k-1}$ test results, we can line them up into $\binom{N-1}{k-1}$ paths, each using every (split, chunk) test result exactly once. Counting another way: there are $\binom{N}{k}$ splits with $k$ test chunks each, so $k\binom{N}{k}$ test results in total, and each path uses $N$ of them: $\#\text{paths} = k\binom{N}{k}/N = \binom{N-1}{k-1}$.
4. **The assignment rule** (López de Prado, AFML chapter 12, as `cpcv_paths` implements it): for chunk $g$, list the splits that test $g$ in the order they're generated. Path $p$ uses the $p$-th one.

**Worked example by hand: $N = 6$, $k = 2$.**

- Splits: $\binom{6}{2} = 15$. In order: 0 $\{0,1\}$, 1 $\{0,2\}$, 2 $\{0,3\}$, 3 $\{0,4\}$, 4 $\{0,5\}$, 5 $\{1,2\}$, 6 $\{1,3\}$, 7 $\{1,4\}$, 8 $\{1,5\}$, 9 $\{2,3\}$, 10 $\{2,4\}$, 11 $\{2,5\}$, 12 $\{3,4\}$, 13 $\{3,5\}$, 14 $\{4,5\}$.
- Each chunk is tested $\binom{5}{1} = 5$ times, so there are 5 paths. Check: $2 \times 15 / 6 = 5$.
- Chunk 0 is tested by splits 0, 1, 2, 3, 4. Chunk 1 by splits 0, 5, 6, 7, 8. Chunk 2 by 1, 5, 9, 10, 11. Chunk 3 by 2, 6, 9, 12, 13. Chunk 4 by 3, 7, 10, 12, 14. Chunk 5 by 4, 8, 11, 13, 14.
- Path 0 takes the first entry of each list: $(0, 0, 1, 2, 3, 4)$. Path 1 the second: $(1, 5, 5, 6, 7, 8)$. And so on. These lists are the columns of the printed array below.

**Nearest related concept.** Walk-forward (lecture 07) gives exactly one path, and its training rows always come before its test rows. CPCV gives $\binom{N-1}{k-1}$ paths, but some training rows come after the test rows, so it checks whether a selection rule generalises; it is not a simulation of live trading.

```python
n_rows_demo, n_groups, n_test_groups, embargo = 600, 6, 2, 15
splits = overfitting.combinatorial_purged_cv_splits(n_rows_demo, n_groups, n_test_groups, embargo)
paths = overfitting.cpcv_paths(n_groups, n_test_groups)
print("splits:", len(splits), "= comb(6, 2) | paths:", paths.shape[0], "= comb(5, 1)")
print("each path is a row of split numbers, one per chunk:")
print(paths)

# Picture: one row per split. Dark = test, grey = train, white = embargo (dropped).
picture = np.full((len(splits), n_rows_demo), 0.5)
for split_number, (train_rows, test_rows) in enumerate(splits):
    picture[split_number, train_rows] = 0.15
    picture[split_number, test_rows] = 1.0
picture[picture == 0.5] = 0.0
plt.figure(figsize=(10, 3))
plt.imshow(picture, aspect="auto", cmap="Greys", interpolation="nearest")
plt.xlabel("row"); plt.ylabel("split number"); plt.title("CPCV splits: dark = test, grey = train, white = embargo");
```

**The code.** `cpcv_paths` lists all test sets with `itertools.combinations(range(n_groups), n_test_groups)`, then for each chunk collects the split numbers whose test set contains it and writes them down the chunk's column:

```python
for group in range(n_groups):
    splits_testing_group = [split_number for split_number, test_set in enumerate(all_test_sets) if group in test_set]
    paths[:, group] = splits_testing_group   # path p gets the p-th one
```

To build path $p$'s PnL: for each chunk $g$, take the test PnL of split `paths[p, g]` on chunk $g$'s rows, and glue the chunks together in time order. Section 12 does exactly this.

**When it breaks.** The paths share training data, so their Sharpe ratios are correlated and their spread understates the true uncertainty a bit. Large $N$ and $k$ give many paths but small training sets.

**Check your understanding (section 11)**

1. How many splits and paths for $N = 10$, $k = 2$?
2. Which splits test chunk 3 when $N = 6$, $k = 2$?
3. Why does $k = 1$ give exactly one path?

## 12. Real data: tuning a mean-reversion window on the Algothon panel

This is a typical research loop, per-stock mean reversion on the 50 Algothon stocks, with position $= -\text{zscore}(\text{price}, \text{window})$, capped at $\pm 2$, times about 100 dollars per unit of signal. We try 10 windows and keep the best, then we ask every question from this lecture about the winner. All PnL is scored from row 120, when even the longest window has warmed up, and with no trading costs.

```python
panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv")
stocks = panel.drop(columns="ALGO")   # ALGO is a basket of the other 50
windows = [5, 10, 15, 20, 30, 40, 60, 80, 100, 120]

def mean_reversion_pnl(window):
    z_scores = signals.zscore(stocks, window=window)
    positions = (-z_scores.clip(-2, 2) * 100 / stocks).fillna(0)   # about $100 per unit of z, in shares
    return run_backtest(stocks, positions)["pnl"]

# Score every variant on the same rows (from row 120, when even the longest window is warmed up).
pnl_matrix = pd.DataFrame({window: mean_reversion_pnl(window) for window in windows}).iloc[120:]
daily_sharpes = pnl_matrix.mean() / pnl_matrix.std()
print("rows scored:", len(pnl_matrix), "=", round(len(pnl_matrix) / 252, 2), "years")
(daily_sharpes * np.sqrt(252)).round(2).rename("annual Sharpe").to_frame().T
```

```python
best_window = daily_sharpes.idxmax()
best_pnl = pnl_matrix[best_window]
best_daily_sharpe = daily_sharpes[best_window]
best_standard_error = np.sqrt(overfitting._sharpe_variance_term(best_pnl.to_numpy(), best_daily_sharpe) / (len(best_pnl) - 1))
print("best window:", best_window, "| annual Sharpe", round(best_daily_sharpe * np.sqrt(252), 2),
      "| standard error (annual)", round(best_standard_error * np.sqrt(252), 2))
print("skewness", round(stats.skew(best_pnl), 2), "| kurtosis", round(stats.kurtosis(best_pnl, fisher=False), 2))
print("spread of the 10 daily Sharpes (sigma_SR):", round(daily_sharpes.std(), 4))
print("PSR (is it > 0?):          ", round(overfitting.probabilistic_sharpe_ratio(best_pnl), 3))
print("DSR (10 trials):           ", round(overfitting.deflated_sharpe_ratio(best_pnl, n_trials=10, trials_sharpe_std=daily_sharpes.std()), 3))
print("MinTRL (years at 95%):     ", round(overfitting.minimum_track_record_length(best_pnl) / 252, 1))
print("PBO over the 10 windows:   ", round(overfitting.probability_of_backtest_overfitting(pnl_matrix, n_blocks=10)["pbo"], 3))
```

And CPCV: in every split, pick the window with the best Sharpe on the training rows only (purged with a 10-row embargo), and keep its PnL on the test chunks. Stitch those into the 5 paths and compute each path's Sharpe.

```python
n_groups, n_test_groups = 6, 2
splits = overfitting.combinatorial_purged_cv_splits(len(pnl_matrix), n_groups, n_test_groups, embargo=10)
paths = overfitting.cpcv_paths(n_groups, n_test_groups)
chunks = np.array_split(np.arange(len(pnl_matrix)), n_groups)
pnl_values = pnl_matrix.to_numpy()

# For each split: which window wins on the training rows?
picked_window_column = []
for train_rows, test_rows in splits:
    train_sharpes = pnl_values[train_rows].mean(axis=0) / pnl_values[train_rows].std(axis=0, ddof=1)
    picked_window_column.append(int(np.argmax(train_sharpes)))

path_sharpes = []
for path in range(paths.shape[0]):
    # For each chunk, use the test PnL of the split that this path assigns to it.
    path_pnl = np.concatenate([pnl_values[chunks[chunk], picked_window_column[paths[path, chunk]]] for chunk in range(n_groups)])
    path_sharpes.append(path_pnl.mean() / path_pnl.std(ddof=1) * np.sqrt(252))

print("windows picked per split:", [windows[column] for column in picked_window_column])
print("annual Sharpe of each CPCV path:", np.round(path_sharpes, 2))
```

**How to read the output, honestly.** Put the numbers side by side:

- **Sharpe and its standard error.** The best window is 10 days, with an annual Sharpe of 1.31 over 1.51 years. Its standard error is about 0.82 a year (section 2): the true Sharpe could plausibly be anywhere from about 0.5 to 2.1 even before we think about selection.
- **PSR** 0.945: just below the 0.95 bar, so on its own it looks almost acceptable.
- **DSR** 0.893 with 10 trials and the measured spread of the 10 Sharpe ratios: deflated for the search, it falls further below the bar. Ten correlated windows are fewer than 10 independent trials, so the true deflation is somewhere between the PSR and the DSR; neither clears 0.95.
- **MinTRL** 1.6 years of PnL; we have 1.51.
- **PBO** 0.671: across the 252 CSCV splits, the window that won in-sample was at or below the median out of sample two times in three. "Pick the best window" is not a rule that works here.
- **CPCV paths.** The splits pick very different windows (from 5 to 120), and the 5 path Sharpe ratios range from 0.29 to 1.01, all below the 1.31 of the single best backtest. That range is the honest estimate of what "tune the window, then trade it" would deliver.

Every window made money in this sample (the smallest annual Sharpe in the table is 0.77), so mean reversion on these stocks might be real, and what's overfit is the choice of window. All of this is also before costs, and rebalancing 50 stocks every day would lose a chunk of it.

**Check your understanding (section 12)**

1. The PSR is 0.945 but the PBO is 0.67. Do these contradict each other?
2. Which number would you report to someone deciding whether to trade this: 1.31, or the CPCV range?

## Summary

- A Sharpe ratio is an estimate with standard error about $\sqrt{V/(n-1)}$, where $V = 1 - \gamma_3\widehat{SR} + \frac{\gamma_4 - 1}{4}\widehat{SR}^2$; negative skew and fat tails make it bigger.
- $\Phi$ turns a z-score into a probability and $\Phi^{-1}$ goes back; $\Phi^{-1}(0.95) = 1.645$.
- PSR $= \Phi(z)$ is the probability the true Sharpe beats a benchmark; it knows nothing about how many variants you tried.
- MinTRL is the PSR solved for $n$: halving the Sharpe quadruples the data you need.
- The best of $N$ noise Sharpe ratios is about $\sigma_{SR}\left((1-\gamma)\Phi^{-1}(1 - 1/N) + \gamma\Phi^{-1}(1 - 1/(Ne))\right)$, from the Gumbel limit; the DSR is the PSR against that bar.
- CSCV runs the "pick the IS winner, rank it OOS" experiment on all $\binom{S}{S/2}$ symmetric splits; PBO is the fraction where the winner lands at or below the OOS median, about 0.5 for pure noise.
- Purging and the embargo stop rolling windows and forward targets leaking across train/test boundaries.
- CPCV gives $\binom{N}{k}$ splits and $\binom{N-1}{k-1}$ full-length paths; on the real window search the paths gave 0.29 to 1.01 against a headline of 1.31.

## Answers

**Section 2.** (1) $1/\sqrt{100} = 0.1$ per day, $0.1 \times \sqrt{252} = 1.59$ per year: a measured annual Sharpe of 1.5 from 100 days is about one standard error from 0. (2) The term is $-\gamma_3\,SR$; with $SR > 0$ and $\gamma_3 < 0$ it is positive and adds to $V$. With $SR = 0$ the term vanishes. (3) The one with $\gamma_4 = 3$: higher kurtosis increases $V$ and the standard error.

**Section 3.** (1) $1 - \Phi(1.645) = 0.05$. (2) $\Phi(z) < 1$ for every finite $z$; it only reaches 1 in the limit $z \to \infty$. (3) $\Phi(2.326) = 0.99$, one-sided p-value $0.01$.

**Section 4.** (1) Below 0.5, because $z < 0$. (2) $\sqrt{2n - 1}/\sqrt{n - 1} \approx \sqrt{2} = 1.41$. (3) Its measured Sharpe was the maximum of 100, so it sits far out in the tail of the noise distribution; the PSR treats it as if it were a single pre-planned test.

**Section 5.** (1) Sharpe 3 is 3 times Sharpe 1, so about $1/9$ of the data: about 4 months (ignoring the small change in $V$). (2) `inf`: with $\widehat{SR} \le SR^*$ no value of $n$ makes $z$ positive. (3) $(2.326/1.645)^2 = 2.0$: about twice as much data.

**Section 6.** (1) $\Phi(0)^{10} = 0.5^{10} = 0.00098$. (2) Each noise Sharpe is $\sigma_{SR}$ times a standard normal, so their maximum is $\sigma_{SR}$ times the maximum of standard normals. (3) Less: $E[\max]$ goes from 1.57 ($N = 10$) to 2.53 ($N = 100$) to about 3.2 ($N = 1000$); it grows like $\sqrt{2\ln N}$.

**Section 7.** (1) The PSR: with one trial $SR_{\text{luckiest}} = 0$. (2) $SR_{\text{luckiest}} = \sigma_{SR} \times E[\max]$, so a bigger spread raises the benchmark and lowers $z$. (3) Too high: the benchmark is set for 5 trials, lower than for 50.

**Section 8.** (1) $\binom{5}{2} = 5 \times 4/2 = 10$: $\{0,1\},\{0,2\},\{0,3\},\{0,4\},\{1,2\},\{1,3\},\{1,4\},\{2,3\},\{2,4\},\{3,4\}$. (2) $\binom{5}{1} = 5$. (3) Choosing the $k$ items to include is the same as choosing the $n - k$ items to leave out.

**Section 9.** (1) $\omega = 5/10 = 0.5$, $\lambda = \ln 1 = 0$, which counts as overfit ($\lambda \le 0$). (2) Each column sums to 0 over all rows, so its IS sum and OOS sum are equal and opposite; the IS winner has a high IS mean and therefore a low OOS mean. (3) In 90% of splits the IS winner landed above the OOS median: selection works for this set of variants.

**Section 10.** (1) Test rows 0 to 3; remove up to row $3 + 2 = 5$; training rows 6 to 11. (2) The 20-day look-back feature leaks through training rows just after the test chunk (they look back into it), and the 5-day forward target leaks through training rows just before it (their targets look forward into it). `combinatorial_purged_cv_splits` uses one gap on both sides, so set `embargo=20`.

**Section 11.** (1) $\binom{10}{2} = 45$ splits, $\binom{9}{1} = 9$ paths. (2) Splits 2 $\{0,3\}$, 6 $\{1,3\}$, 9 $\{2,3\}$, 12 $\{3,4\}$, 13 $\{3,5\}$. (3) $\binom{N-1}{0} = 1$: each chunk is tested exactly once, so there is exactly one way to line them up.

**Section 12.** (1) No. The PSR says the best window's PnL is probably positive on this sample. The PBO says that choosing the window by in-sample Sharpe doesn't pick a better-than-median window out of sample. Both can hold: all windows made money, and the ranking among them is noise. (2) The CPCV range, 0.29 to 1.01, and say it's before costs.

Next: lecture A4, Shrinkage.