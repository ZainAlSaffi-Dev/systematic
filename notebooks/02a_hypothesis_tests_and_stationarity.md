# 02a · Hypothesis tests and stationarity

Every mean-reversion strategy is a bet that some series (a spread, a basket premium, a hedged portfolio) keeps coming back to its average. This lecture builds the two tools you need to check that bet before you put money on it. It starts with the logic of a statistical test, using a coin flip with no finance in it at all, and then moves to the property we actually want a spread to have, **stationarity**, and the two standard tests for it, ADF and KPSS.

## What you'll be able to do after this lecture

- State a null and an alternative hypothesis, compute a test statistic and its p-value by hand, and say what the p-value is and what it is not.
- Explain type I and type II errors and power, and compute the power of a simple test for two sample sizes.
- Write down the mean, variance and autocovariance of a time series, and show which of white noise, a random walk and an AR(1) are stationary.
- Derive the Dickey-Fuller regression from the AR(1) model, compute its t-statistic on six numbers, and explain why it does not follow a t-distribution.
- Run ADF and KPSS with `systematic.stats_tests`, read every number they print, and combine them into one of four verdicts.

## What you need first

- Lecture 00 and 00b, the Python and pandas crash courses: arrays, Series, `.diff()`, `.shift()`.
- Lecture 01, data and order books: where the Prosperity mid prices and the Algothon price panel come from.
- From any intro statistics course: the mean, the standard deviation and the normal distribution. We restate each one when it is used.

Then lecture 02b uses all of this to test whether two or more prices are tied together (cointegration), and lecture 02c covers the remaining diagnostics and what to do when you run hundreds of tests at once.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss

from systematic import data, orderbook
from systematic import stats_tests as st
from systematic.ou import half_life

%matplotlib inline
```

## 1. Hypothesis testing from zero

**The problem.** A strategy made money on 60 of its last 100 trades. Is it good, or would a strategy that wins each trade with probability exactly one half also hit 60 sometimes? Every test in lectures 02a to 02c answers a question of this shape: "could plain luck have produced what I see?" If you skip the question, you trade on noise. Lecture 02c shows that of 1,000 pure random walks, 45 "pass" a stationarity test at the usual threshold, so this is not a rare event.

**Prerequisites.** None. We use a coin flip first, so no finance is needed.

### Step 1: the null and the alternative hypothesis

Write $p$ for the true probability that one trade wins. We never see $p$; we only see the outcomes.

- The **null hypothesis** $H_0$ is the "nothing is going on" claim we test against. Here $H_0: p = 0.5$, a strategy with no edge.
- The **alternative hypothesis** $H_1$ is what we would conclude if the data contradicts $H_0$. Here $H_1: p > 0.5$, the strategy has an edge.

$H_1$ only looks in one direction (above 0.5), so this is a **one-sided** test. A losing streak is not evidence of an edge, so we don't count it. A **two-sided** test, $H_1: p \neq 0.5$, counts surprises in both directions.

The test never proves $H_1$, because all it measures is how badly the data fits $H_0$.

### Step 2: the test statistic

A **test statistic** is one number computed from the data that measures the distance from $H_0$. The obvious one here is the number of wins:

$$W = \sum_{i=1}^{n} X_i$$

- $n$ is the number of trades (100).
- $X_i$ is 1 if trade $i$ won and 0 if it lost.
- $W$ is the count of wins, an integer from 0 to $n$. We saw $W = 60$.

### Step 3: the distribution of the statistic under the null

If $H_0$ is true, each $X_i$ is an independent coin flip with probability 0.5, so $W$ follows a **binomial distribution**: the probability of exactly $w$ wins is

$$P(W = w) = \binom{n}{w}\, p^{w}\, (1 - p)^{n - w}$$

- $\binom{n}{w} = \frac{n!}{w!\,(n-w)!}$ counts the number of different orders in which $w$ wins can appear among $n$ trades.
- $p^{w}(1-p)^{n-w}$ is the probability of any one such order, because independent probabilities multiply.

This distribution is the **null distribution** of $W$: the spread of values $W$ takes when $H_0$ is true. Its mean is $np = 50$ and its variance is $np(1-p) = 25$, so its standard deviation is 5. Every test in this course has a null distribution, and most of the work in ADF, KPSS and Johansen is finding it.

### Step 4: the p-value

The **p-value** is the probability, computed under $H_0$, of a test statistic at least as extreme as the one observed:

$$\text{p-value} = P(W \ge 60 \mid H_0) = \sum_{w=60}^{100} \binom{100}{w}\, 0.5^{100}$$

The bar $\mid$ reads "given": the probability is computed in the world where $H_0$ holds. "At least as extreme" means in the direction of $H_1$, so for a one-sided test we add up the right tail.

### Step 5: the normal approximation and the z-score

For large $n$ the binomial is close to a normal distribution with the same mean and variance (the central limit theorem). Subtract the mean and divide by the standard deviation to get a **z-score**:

$$Z = \frac{W - np_0}{\sqrt{n\,p_0\,(1 - p_0)}} = \frac{60 - 50}{5} = 2$$

- $p_0 = 0.5$ is the value of $p$ under $H_0$.
- Under $H_0$, $Z$ is approximately standard normal, written $N(0, 1)$: mean 0, standard deviation 1.

So the observed count is 2 standard deviations above what a no-edge strategy averages. The normal right-tail probability beyond 2 is about 0.023.

### Step 6: the significance level and the decision

Before looking at the data you pick a **significance level** $\alpha$, usually 0.05. The rule is to reject $H_0$ when $\text{p-value} < \alpha$. Equivalently, there is a **critical value**, which is the smallest $W$ whose p-value is below $\alpha$. Here that is 59 wins (computed below).

### Step 7: the two ways to be wrong, and power

| | $H_0$ true (no edge) | $H_0$ false (real edge) |
|---|---|---|
| reject $H_0$ | **type I error** (false positive) | correct |
| don't reject | correct | **type II error** (false negative) |

- The probability of a type I error is at most $\alpha$. That is the whole meaning of $\alpha$: if you test 100 strategies with no edge at $\alpha = 0.05$, about 5 get rejected by luck.
- The probability of a type II error is written $\beta_{\text{II}}$ here (textbooks call it $\beta$, but $\beta$ is the hedge ratio in lecture 02b, so we add a subscript).
- **Power** is $1 - \beta_{\text{II}}$: the probability the test rejects $H_0$ when a specific alternative is true. Power depends on how big the real effect is and on $n$.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $H_0$, $H_1$ | null, alternative | the claim tested and the conclusion if it fails | $p = 0.5$ vs $p > 0.5$ |
| $n$ | sample size | number of observations | 100 trades |
| $W$ | test statistic | number of wins | 60 |
| $Z$ | z-score | $W$ standardised under $H_0$ | 2.0 |
| $\alpha$ | significance level | type I error rate you accept | 0.05 |
| $1 - \beta_{\text{II}}$ | power | chance of detecting a real effect | 0.24 at $p = 0.55$, $n = 100$ |

**Nearest relative: the confidence interval.** A 95% confidence interval for $p$ is the set of values $p_0$ that a two-sided test at $\alpha = 0.05$ would not reject. Similarity: both come from the same null distribution. Difference: the test gives a yes/no answer about one value, the interval reports the whole range of values the data is consistent with.

### Worked example by hand

Flip a coin 5 times and get 5 heads. Is the coin biased towards heads?

- $H_0: p = 0.5$, $H_1: p > 0.5$, statistic $W$ = number of heads $= 5$.
- There are $2^5 = 32$ equally likely sequences under $H_0$. Exactly one is all heads, so $P(W \ge 5) = 1/32 = 0.03125$. Reject at $\alpha = 0.05$.
- Had we seen 4 heads: 5 sequences have exactly 4 heads ($\binom{5}{4} = 5$) and 1 has 5, so $P(W \ge 4) = 6/32 = 0.1875$. Don't reject.

```python
# The 5-flip example: P(W >= w) for a binomial(5, 0.5). binom.sf(k) is P(W > k), so pass w - 1.
print(f"P(W >= 5 of 5) = {stats.binom.sf(4, 5, 0.5):.5f}")
print(f"P(W >= 4 of 5) = {stats.binom.sf(3, 5, 0.5):.5f}")

# The trading example: 60 wins out of 100.
n_trades, n_wins = 100, 60
exact_p_value = stats.binomtest(n_wins, n_trades, p=0.5, alternative="greater").pvalue
z_score = (n_wins - n_trades * 0.5) / np.sqrt(n_trades * 0.5 * 0.5)
print(f"exact binomial p-value: {exact_p_value:.4f}")
print(f"z-score: {z_score:.2f}, normal approximation p-value: {stats.norm.sf(z_score):.4f}")

# Critical value: the smallest number of wins with p-value below 0.05.
for wins in (58, 59, 60):
    print(f"P(W >= {wins}) = {stats.binom.sf(wins - 1, n_trades, 0.5):.4f}")
```

**The code.** `stats.binom.sf(k, n, p)` is the **survival function** $P(W > k)$, so $P(W \ge w)$ is `sf(w - 1, ...)`. `stats.binomtest` does the same sum and returns it as `.pvalue`; `alternative="greater"` makes it one-sided. `stats.norm.sf(z)` is the standard normal right tail $P(Z > z)$.

**Reading the output.** The exact p-value is 0.0284 and the normal approximation gives 0.0228, which are close and both below 0.05, so a no-edge strategy hits 60 or more wins about 3% of the time. The critical value is 59 wins ($P(W \ge 59) = 0.0443$; 58 wins gives 0.0666). Because $W$ is a whole number, the actual type I error rate of "reject when $W \ge 59$" is 0.0443, a little under $\alpha$.

Now check the two error rates by simulation, and see how power depends on $n$.

```python
random_generator = np.random.default_rng(0)

# Type I error: 10,000 strategies with NO edge, each making 100 trades.
no_edge_wins = random_generator.binomial(100, 0.5, size=10_000)
no_edge_p_values = stats.binom.sf(no_edge_wins - 1, 100, 0.5)
print(f"no-edge strategies rejected at 0.05: {(no_edge_p_values < 0.05).mean():.4f}  (theory 0.0443)")

# Power against a real but small edge, p = 0.55, for two sample sizes.
for n_trades in (100, 1000):
    critical_wins = int(stats.binom.isf(0.05, n_trades, 0.5)) + 1   # smallest W with P(W >= W_crit) < 0.05
    type_one_rate = stats.binom.sf(critical_wins - 1, n_trades, 0.5)
    power = stats.binom.sf(critical_wins - 1, n_trades, 0.55)
    print(f"n = {n_trades:4d}: reject when W >= {critical_wins}, type I rate {type_one_rate:.4f}, power at p = 0.55: {power:.3f}")
```

**Reading the output.** 4.37% of the no-edge strategies get rejected, matching the theoretical 4.43% up to simulation noise. Against a real edge of $p = 0.55$, 100 trades detect it only 24% of the time, so three times out of four a genuinely good strategy fails the test. With 1,000 trades the power is 93%. Low power is the most common reason a test "finds nothing" on financial data, and it comes back with ADF in section 3.

### The same logic for a mean: the t-test

ADF (section 3) is a t-statistic, so we need the t-test too. The question is whether the mean of some numbers, say daily returns, is different from 0.

$$t = \frac{\bar x - \mu_0}{s / \sqrt{n}}$$

- $x_1, \dots, x_n$ are the observations; $\bar x = \frac{1}{n}\sum_i x_i$ is their **sample mean**.
- $\mu_0$ is the mean under $H_0$ (here 0).
- $s = \sqrt{\frac{1}{n-1}\sum_i (x_i - \bar x)^2}$ is the **sample standard deviation**. Dividing by $n - 1$ instead of $n$ corrects for having used $\bar x$ (estimated from the same data) instead of the true mean.
- $s/\sqrt{n}$ is the **standard error** of $\bar x$: the standard deviation of the sample mean across repeated samples. It shrinks like $1/\sqrt{n}$ because averaging cancels noise.

So $t$ counts how many standard errors $\bar x$ sits from $\mu_0$. If the $x_i$ are independent normal draws, $t$ follows a **Student t-distribution** with $n - 1$ **degrees of freedom** (the number of independent pieces of information left after estimating $\bar x$). It has fatter tails than $N(0, 1)$ for small $n$ and becomes $N(0, 1)$ as $n$ grows. Compared with the z-score, both divide a distance by a standard deviation, but the t-statistic uses an estimated standard deviation $s$, and the extra uncertainty is what fattens the tails.

**By hand.** Five daily returns (in %): 0.4, $-0.1$, 0.3, 0.2, 0.5.

- $\bar x = 1.3 / 5 = 0.26$.
- Deviations: 0.14, $-0.36$, 0.04, $-0.06$, 0.24. Squares sum to $0.0196 + 0.1296 + 0.0016 + 0.0036 + 0.0576 = 0.212$.
- $s = \sqrt{0.212 / 4} = \sqrt{0.053} = 0.2302$, standard error $0.2302 / \sqrt 5 = 0.1030$.
- $t = 0.26 / 0.1030 = 2.525$ with 4 degrees of freedom. Two-sided p-value about 0.065: not significant at 0.05, even though every number but one is positive. Five observations is very little data.

```python
five_returns = np.array([0.4, -0.1, 0.3, 0.2, 0.5])
sample_mean = five_returns.mean()
sample_std = five_returns.std(ddof=1)            # ddof=1 divides by n - 1
t_by_hand = sample_mean / (sample_std / np.sqrt(len(five_returns)))
print(f"mean {sample_mean:.2f}, s {sample_std:.4f}, t {t_by_hand:.3f}")
print(stats.ttest_1samp(five_returns, 0.0))

# Synthetic data with a known answer: 500 returns with true mean 0.2 and std 1.
known_mean_returns = np.random.default_rng(1).normal(0.2, 1.0, size=500)
print("planted mean 0.2:", stats.ttest_1samp(known_mean_returns, 0.0))

# Real data: AENO daily log returns from the Algothon panel.
panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv")
aeno_log_returns = np.log(panel["AENO"]).diff().dropna()
print(f"AENO: {len(aeno_log_returns)} returns, mean {aeno_log_returns.mean():.5f}, std {aeno_log_returns.std():.4f}")
print("AENO mean = 0?", stats.ttest_1samp(aeno_log_returns, 0.0))
```

**Reading the output.** `ttest_1samp` returns the same $t = 2.525$ and a two-sided p-value of 0.065, with `df=4` degrees of freedom. On the 500 synthetic returns with a planted mean of 0.2 (one fifth of a standard deviation) the test rejects clearly. (With a planted mean of 0.1 and the same 500 draws it does not: an effect of a tenth of a standard deviation needs more data, the same power problem as the coin.) On AENO's 499 daily log returns the mean is $-0.00126$ with a standard deviation of 0.0187: $t = -1.51$, p-value 0.13. We can't tell AENO's average daily return apart from zero, which is normal for daily returns: the mean is tiny next to the day-to-day noise.

### The p-value of a true null is uniform

One fact we lean on in lecture 02c: when $H_0$ is true and the null distribution is exact, the p-value is equally likely to land anywhere between 0 and 1. That's why exactly a fraction $\alpha$ of true nulls get rejected. Check it with 2,000 t-tests on pure noise:

```python
noise_generator = np.random.default_rng(2)
noise_p_values = np.array([stats.ttest_1samp(noise_generator.normal(size=50), 0.0).pvalue for _ in range(2000)])
print(f"fraction below 0.05: {(noise_p_values < 0.05).mean():.3f}, below 0.50: {(noise_p_values < 0.5).mean():.3f}")
pd.Series(noise_p_values).plot.hist(bins=20, figsize=(7, 2.5), title="p-values of 2,000 t-tests where the null is true");
```

The histogram is flat: about 5% of p-values sit below 0.05 and about half below 0.5.

**How to read any p-value.**

- It is the probability of data at least this extreme **if $H_0$ is true**. It is not the probability that $H_0$ is true, and it is not the probability your strategy works.
- A small p-value says the data fits $H_0$ badly. A large p-value says the data is consistent with $H_0$, which is a weaker statement: with low power, a real effect also gives large p-values (the 76% of good strategies missed above).

**When it breaks / common mistakes.**

- Choosing $\alpha$ or the direction of $H_1$ after seeing the data.
- Testing many things and reporting the one that passed. With 20 independent tests of true nulls, the chance at least one passes at 0.05 is $1 - 0.95^{20} = 0.64$. Lecture 02c handles this.
- Independence. The binomial and t null distributions assume independent observations. Time series are usually not independent, and that is exactly why ADF needs its own distribution (section 3).

**Check your understanding.**

- Q1.1. You flip a coin 6 times and get 6 heads. What is the one-sided p-value for $H_0: p = 0.5$?
- Q1.2. A test has $\alpha = 0.05$ and power 0.3 against the effect you care about. Out of 100 strategies that truly have that effect, about how many does it miss?
- Q1.3. A p-value is 0.40. Does this show the null is true?
- Q1.4. Why does the t-distribution have fatter tails than $N(0, 1)$ when $n$ is small?

## 2. Stationarity: white noise, random walks, AR(1) and unit roots

**The problem.** Lecture 01 built the Prosperity basket premium, PICNIC_BASKET1 minus $(6 \times \text{CROISSANTS} + 3 \times \text{JAMS} + 1 \times \text{DJEMBES})$. Over one day of 2,000 ticks it starts at $-90$, falls to $-131$, rises to $+61$ and ends at $+30$. The average of the first 1,000 ticks is $-87.4$ and of the last 1,000 is $-22.5$. "Sell the premium when it is above its average" only works if there is one average to come back to. The property that guarantees one is **stationarity**, and this section defines it exactly.

**Prerequisites.** Section 1 (mean, variance, the normal distribution). Lecture 00b (`.cumsum()`, `.diff()`).

### Step 1: a time series and its moments

A **time series** is a sequence of random values $y_1, y_2, \dots, y_T$, one per time step $t$. Each $y_t$ is a random variable: if history were re-run, it would come out differently. Three numbers describe how it behaves:

$$\mu_t = E[y_t], \qquad \sigma_t^2 = \operatorname{Var}(y_t) = E\big[(y_t - \mu_t)^2\big], \qquad \gamma_t(k) = \operatorname{Cov}(y_t, y_{t-k}) = E\big[(y_t - \mu_t)(y_{t-k} - \mu_{t-k})\big]$$

- $E[\cdot]$ is the **expectation**: the average over all the possible re-runs of history, not over time.
- $\mu_t$ is the **mean** at time $t$: where $y_t$ is centred.
- $\sigma_t^2$ is the **variance** at time $t$: how spread out $y_t$ is around $\mu_t$.
- $\gamma_t(k)$ is the **autocovariance** at lag $k$: how much $y_t$ and the value $k$ steps earlier move together. $k$ is a whole number, the **lag**. At $k = 0$ it is the variance.

All three carry a subscript $t$ because in general they can change over time.

### Step 2: the definition

A series is **(weakly) stationary** when none of the three depends on $t$:

$$E[y_t] = \mu, \qquad \operatorname{Var}(y_t) = \sigma^2 < \infty, \qquad \operatorname{Cov}(y_t, y_{t-k}) = \gamma(k) \quad \text{for every } t$$

The autocovariance may depend on the gap $k$ but not on where in time you are. Each part of the definition has a reason. A fixed $\mu$ is the average to come back to, a fixed, finite $\sigma^2$ means a gap from $\mu$ can't keep growing, and a fixed $\gamma(k)$ means the speed of coming back is the same in the training data as in the future. Drop any one and the trading rule fitted on the past has no reason to work tomorrow.

The **autocorrelation** is the autocovariance scaled to lie between $-1$ and 1: $\rho(k) = \gamma(k) / \gamma(0)$.

### Step 3: white noise, the simplest stationary series

**White noise** $\varepsilon_t$ is a sequence of independent draws with mean 0 and variance $\sigma_\varepsilon^2$:

$$E[\varepsilon_t] = 0, \qquad \operatorname{Var}(\varepsilon_t) = \sigma_\varepsilon^2, \qquad \operatorname{Cov}(\varepsilon_t, \varepsilon_{t-k}) = 0 \text{ for } k \ge 1$$

White noise is stationary by construction, and it is the building block of every model below, because it supplies each step's new random **shock**. It can't describe a spread on its own, because it has no memory: a high value today says nothing about tomorrow.

### Step 4: the random walk, not stationary

Add the shocks up:

$$y_t = y_{t-1} + \varepsilon_t$$

Substitute the same equation for $y_{t-1}$, then for $y_{t-2}$, and so on back to the start value $y_0$:

$$y_t = y_0 + \varepsilon_1 + \varepsilon_2 + \dots + \varepsilon_t$$

The mean is $E[y_t] = y_0$ because every shock has mean 0. The variance: the shocks are independent, so the variance of the sum is the sum of the variances,

$$\operatorname{Var}(y_t) = t\,\sigma_\varepsilon^2$$

It grows without limit, so a random walk is **not stationary**. Every shock stays in $y_t$ forever: there is no pull back. This is the standard model for a single price, and `data.random_walk` builds it as the start value plus a cumulative sum (`np.cumsum`) of normal shocks.

### Step 5: AR(1), memory that fades

Keep only a fraction $\phi$ of yesterday's value:

$$y_t = c + \phi\, y_{t-1} + \varepsilon_t$$

- $\phi$ is the **persistence** or AR coefficient: the fraction of yesterday's value that survives into today. It has no units.
- $c$ is a constant that sets the level.
- This is an **autoregressive model of order 1**, AR(1): "auto-regressive" because $y_t$ is regressed on its own past, "order 1" because only one lag appears.

**Its mean.** If the series is stationary, $E[y_t] = E[y_{t-1}] = \mu$. Take expectations of both sides ($E[\varepsilon_t] = 0$):

$$\mu = c + \phi\,\mu \quad\Longrightarrow\quad \mu = \frac{c}{1 - \phi}$$

Substituting $c = (1 - \phi)\mu$ back in and rearranging gives the form lecture 04 uses: $y_t - \mu = \phi\,(y_{t-1} - \mu) + \varepsilon_t$. Today's gap from the mean is $\phi$ times yesterday's gap plus a shock.

**Its variance.** Take the variance of both sides. $\varepsilon_t$ is independent of $y_{t-1}$, so the variances add, and $\operatorname{Var}(\phi\,y_{t-1}) = \phi^2 \operatorname{Var}(y_{t-1})$. With $\operatorname{Var}(y_t) = \operatorname{Var}(y_{t-1}) = \sigma^2$:

$$\sigma^2 = \phi^2 \sigma^2 + \sigma_\varepsilon^2 \quad\Longrightarrow\quad \sigma^2 = \frac{\sigma_\varepsilon^2}{1 - \phi^2}$$

This is finite and positive only when $|\phi| < 1$.

**Its autocovariance.** Multiply the gap form by $(y_{t-k} - \mu)$ and take expectations. The shock $\varepsilon_t$ is independent of the past, so its term drops out, leaving $\gamma(k) = \phi\,\gamma(k-1)$. Apply it $k$ times:

$$\gamma(k) = \phi^{k}\,\sigma^2, \qquad \rho(k) = \phi^{k}$$

The memory of a shock decays geometrically. The number of steps until half of a gap is gone, the **half-life** $h$, solves $\phi^{h} = 0.5$, so $h = \ln 0.5 / \ln \phi$. `data.ou_process` simulates exactly this model with $\phi = 0.5^{1/h}$; for half-life 20, $\phi = 0.9659$.

### Step 6: the unit root

Set $\phi = 1$ (and $c = 0$): the AR(1) becomes the random walk of step 4. The variance formula $\sigma_\varepsilon^2 / (1 - \phi^2)$ divides by zero, so there is no finite stationary variance. The name comes from writing the model with a lag operator $L$ (where $L\,y_t = y_{t-1}$) as $(1 - \phi L)\,y_t = c + \varepsilon_t$. The polynomial $1 - \phi z$ has its root at $z = 1/\phi$, and with $\phi = 1$ that root equals 1: a **unit root**. "Has a unit root" and "is a random walk (possibly with extra short-term patterns)" mean the same thing in this course.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $y_t$ | the series | the spread or price at step $t$ | premium: $-131$ to $+61$ |
| $\mu$ | mean | the level a stationary series returns to | 0 in `ou_process` |
| $\sigma^2$ | variance | spread of $y_t$ around $\mu$ | $5.26\,\sigma_\varepsilon^2$ at $\phi = 0.9$ |
| $\gamma(k)$, $\rho(k)$ | autocovariance, autocorrelation | co-movement of $y_t$ and $y_{t-k}$ | $\rho(k) = 0.9^{k}$ at $\phi = 0.9$ |
| $\varepsilon_t$ | shock (white noise) | new randomness each step | std 1 in the simulations |
| $\phi$ | persistence | fraction of yesterday's gap kept | 0.9659 for half-life 20 |
| $h$ | half-life | steps to halve a gap | $\ln 0.5 / \ln \phi$ |

**Nearest relative: the OU process (lecture 04).** The Ornstein-Uhlenbeck process is the continuous-time version of this AR(1). Similarity: same mean reversion to $\mu$, same half-life. Difference: OU is written with a speed $\kappa$ per unit of time, and $\phi = e^{-\kappa\,\Delta t}$ links the two; on evenly spaced ticks or days they are the same model.

### Worked example by hand

Start at $y_0 = 0$ with $c = 0$, and feed the shocks $\varepsilon_1, \dots, \varepsilon_5 = 1, 0, 0, 0, 2$ into a random walk and into an AR(1) with $\phi = 0.5$:

| $t$ | $\varepsilon_t$ | random walk $y_{t-1} + \varepsilon_t$ | AR(1) $0.5\,y_{t-1} + \varepsilon_t$ |
|---|---|---|---|
| 1 | 1 | 1 | 1 |
| 2 | 0 | 1 | 0.5 |
| 3 | 0 | 1 | 0.25 |
| 4 | 0 | 1 | 0.125 |
| 5 | 2 | 3 | 2.0625 |

The random walk keeps the first shock forever. The AR(1) halves it every step (half-life exactly 1), so by $t = 4$ only an eighth is left.

```python
shocks = np.array([1.0, 0.0, 0.0, 0.0, 2.0])
walk_by_hand = np.cumsum(shocks)          # y_t = y_{t-1} + shock, starting at 0
ar_by_hand = np.empty(len(shocks))
previous_value = 0.0
for step, shock in enumerate(shocks):
    previous_value = 0.5 * previous_value + shock   # y_t = 0.5 * y_{t-1} + shock
    ar_by_hand[step] = previous_value
display(pd.DataFrame({"shock": shocks, "random walk": walk_by_hand, "AR(1), phi 0.5": ar_by_hand}, index=range(1, 6)))
```

**Synthetic data with a known answer.** The definition talks about the variance across re-runs of history. With simulations we can re-run history: 2,000 independent random walks and 2,000 independent AR(1) paths with $\phi = 0.9$, all with shock standard deviation 1. Theory says the random walk's variance at step $t$ is $t$ and the AR(1)'s settles at $1/(1 - 0.81) = 5.26$.

```python
n_paths, n_steps, persistence = 2000, 400, 0.9      # persistence is phi
path_generator = np.random.default_rng(3)
all_shocks = path_generator.normal(0.0, 1.0, size=(n_paths, n_steps))

walk_paths = np.cumsum(all_shocks, axis=1)          # each row is one random walk
ar_paths = np.zeros((n_paths, n_steps))
ar_paths[:, 0] = all_shocks[:, 0]
for step in range(1, n_steps):
    ar_paths[:, step] = persistence * ar_paths[:, step - 1] + all_shocks[:, step]

for step in (10, 100, 400):
    print(f"t = {step:3d}: variance across paths, random walk {walk_paths[:, step - 1].var():6.1f} (theory {step}),"
          f"  AR(1) {ar_paths[:, step - 1].var():.2f} (theory {1 / (1 - persistence**2):.2f})")

lag_one_correlation = np.corrcoef(ar_paths[:, -1], ar_paths[:, -2])[0, 1]
print(f"AR(1) autocorrelation at lag 1 across paths: {lag_one_correlation:.3f} (theory {persistence})")
```

**Reading the output.** The random walk's variance across paths tracks $t$ (about 10, 100 and 400 at the three dates, within simulation noise); the AR(1)'s is 4.67 at $t = 10$ (still filling up from its start near 0) and then stays near 5.26, and its lag-1 autocorrelation is close to 0.9. Now one path of each, plus the real premium:

```python
book_path = data.SAMPLE_DIR / "prosperity_basket_day.csv"
products = ["PICNIC_BASKET1", "CROISSANTS", "JAMS", "DJEMBES"]
mids = pd.DataFrame({product: orderbook.mid_price(data.load_order_book(book_path, product)) for product in products})
premium = mids["PICNIC_BASKET1"] - (6 * mids["CROISSANTS"] + 3 * mids["JAMS"] + 1 * mids["DJEMBES"])

walk = data.random_walk(1000, seed=1)                     # unit root
ou_spread = data.ou_process(1000, half_life=20, seed=1)   # AR(1), phi = 0.5 ** (1 / 20)

figure, charts = plt.subplots(1, 3, figsize=(13, 3))
walk.plot(ax=charts[0], title="Random walk (unit root)")
ou_spread.plot(ax=charts[1], title="AR(1), half-life 20")
premium.plot(ax=charts[2], title="Prosperity basket premium")
plt.tight_layout()
print(f"premium: start {premium.iloc[0]:.0f}, min {premium.min():.0f}, max {premium.max():.0f}, end {premium.iloc[-1]:.0f}")
print(f"mean of first 1,000 ticks {premium.iloc[:1000].mean():.1f}, last 1,000 ticks {premium.iloc[1000:].mean():.1f}")
```

**Reading the plots.** The AR(1) crosses its mean of 0 again and again. The random walk wanders with no level it returns to. The premium looks more like the random walk: its two half-day averages differ by about 65. One picture is not a test, though, because a slow AR(1) over a short window also looks like this, so section 3 builds the test.

**When it breaks / common mistakes.**

- Confusing "the series moves up and down" with stationarity. A random walk moves up and down too.
- Thinking stationarity is about the time-average of one path. It is about the distribution at each date; in practice we only have one path, so every test assumes the time-average estimates it.
- Prices are almost never stationary. Returns (lecture 03) and good spreads are the stationary objects.

**Check your understanding.**

- Q2.1. An AR(1) has $\phi = 0.8$ and $\sigma_\varepsilon = 1$. What is its stationary variance?
- Q2.2. What is the half-life of an AR(1) with $\phi = 0.5$?
- Q2.3. A random walk starts at 100 with shock standard deviation 2. What is the variance of $y_{25}$?
- Q2.4. Is white noise plus a constant stationary? Is a random walk with $\sigma_\varepsilon = 0.001$ stationary?

## 3. The ADF test, built from the Dickey-Fuller regression

**The problem.** The premium plot looks like a random walk but could be a slow AR(1). We need a test with null hypothesis "unit root" ($\phi = 1$) and alternative "stationary" ($\phi < 1$). The standard one is the **Augmented Dickey-Fuller (ADF)** test, and on the premium it gives $p \approx 0.72$: no evidence of mean reversion over this day. This section derives it in three pieces.

**Prerequisites.** Section 1 (t-statistic, null distribution), section 2 (AR(1), unit root). Least squares regression (lecture 03 derives it in full; here we only need its formulas).

### Step 1: the Dickey-Fuller regression

Start from the AR(1), $y_t = c + \phi\,y_{t-1} + \varepsilon_t$, and subtract $y_{t-1}$ from both sides:

$$y_t - y_{t-1} = c + (\phi - 1)\,y_{t-1} + \varepsilon_t$$

Write $\Delta y_t = y_t - y_{t-1}$ for the one-step **change** and $\gamma = \phi - 1$:

$$\Delta y_t = c + \gamma\, y_{t-1} + \varepsilon_t$$

- $\Delta y_t$ is today's change, the left-hand variable of the regression.
- $y_{t-1}$ is yesterday's **level**, the right-hand variable.
- $\gamma$ (gamma) is the slope: how much today's change depends on yesterday's level.
- $c$ is the intercept, needed so the series can revert to a non-zero mean.

The reason to subtract is that now the unit-root null is $\gamma = 0$ ("yesterday's level says nothing about today's change") and stationarity is $\gamma < 0$ ("a high level predicts a fall"). Testing "is a slope zero" is the standard regression t-test. On the half-life 20 spread, $\gamma = 0.9659 - 1 = -0.034$: 3.4% of the gap closes per step.

### Step 2: the t-statistic of $\gamma$

Fit by ordinary least squares on the $n$ rows $t = 2, \dots, T$. With $x_t = y_{t-1}$ and $z_t = \Delta y_t$, the slope and its standard error are

$$\hat\gamma = \frac{\sum_t (x_t - \bar x)(z_t - \bar z)}{\sum_t (x_t - \bar x)^2}, \qquad \hat c = \bar z - \hat\gamma\,\bar x$$

$$s^2 = \frac{1}{n - 2}\sum_t \hat e_t^{\,2}, \quad \hat e_t = z_t - \hat c - \hat\gamma\,x_t, \qquad \operatorname{SE}(\hat\gamma) = \sqrt{\frac{s^2}{\sum_t (x_t - \bar x)^2}}$$

- $\hat\gamma$, $\hat c$ (with hats) are estimates from the data; $\gamma$, $c$ are the unknown true values.
- $\hat e_t$ are the **residuals**, the part of each change the line does not explain; $s^2$ is their variance, divided by $n - 2$ because two parameters were estimated.
- $\operatorname{SE}(\hat\gamma)$ is the standard error of the slope.

The **Dickey-Fuller statistic** is the usual t-ratio:

$$\tau = \frac{\hat\gamma}{\operatorname{SE}(\hat\gamma)}$$

Reject the unit root when $\tau$ is far enough below 0. Only the left tail counts: $\gamma > 0$ would be an explosive series, which no one trades as mean reversion.

### Worked example by hand

Six values $y = 0, 2, 1, -1, 0, 1$ give five regression rows:

| $t$ | $x_t = y_{t-1}$ | $z_t = \Delta y_t$ | $x_t - \bar x$ | $z_t - \bar z$ | product | $(x_t - \bar x)^2$ |
|---|---|---|---|---|---|---|
| 1 | 0 | 2 | $-0.4$ | 1.8 | $-0.72$ | 0.16 |
| 2 | 2 | $-1$ | 1.6 | $-1.2$ | $-1.92$ | 2.56 |
| 3 | 1 | $-2$ | 0.6 | $-2.2$ | $-1.32$ | 0.36 |
| 4 | $-1$ | 1 | $-1.4$ | 0.8 | $-1.12$ | 1.96 |
| 5 | 0 | 1 | $-0.4$ | 0.8 | $-0.32$ | 0.16 |
| sum | | | | | $-5.40$ | 5.20 |

- $\bar x = 0.4$, $\bar z = 0.2$, so $\hat\gamma = -5.40 / 5.20 = -1.0385$ and $\hat c = 0.2 + 1.0385 \times 0.4 = 0.6154$.
- Residuals: $1.385, 0.462, -1.577, -0.654, 0.385$. Squares sum to $5.192$, so $s^2 = 5.192 / 3 = 1.731$.
- $\operatorname{SE}(\hat\gamma) = \sqrt{1.731 / 5.20} = 0.577$ and $\tau = -1.0385 / 0.577 = -1.80$.

With an ordinary t-table (3 degrees of freedom) the one-sided 10% point is $-1.64$, so $-1.80$ would look like weak evidence. Step 3 shows why that table is the wrong one.

```python
levels = np.array([0.0, 2.0, 1.0, -1.0, 0.0, 1.0])
yesterday = levels[:-1]                  # x_t = y_{t-1}
change = np.diff(levels)                 # z_t = y_t - y_{t-1}

x_dev = yesterday - yesterday.mean()
z_dev = change - change.mean()
gamma_hat = (x_dev * z_dev).sum() / (x_dev**2).sum()
intercept_hat = change.mean() - gamma_hat * yesterday.mean()
residuals = change - intercept_hat - gamma_hat * yesterday
residual_variance = (residuals**2).sum() / (len(change) - 2)
standard_error = np.sqrt(residual_variance / (x_dev**2).sum())
print(f"gamma_hat {gamma_hat:.4f}, c_hat {intercept_hat:.4f}, SE {standard_error:.4f}, tau {gamma_hat / standard_error:.3f}")

# statsmodels' adfuller with no lagged changes (maxlag=0, autolag=None) runs exactly this regression.
print("adfuller statistic:", round(adfuller(levels, maxlag=0, autolag=None, regression="c", result_object=True).statistic, 3))
```

### Step 3: why $\tau$ does not follow a t-distribution

Section 1's t-test assumed the right-hand variable is fixed or stationary. Under the unit-root null, $x_t = y_{t-1}$ is a random walk: its variance grows like $t$, so the denominator $\sum_t (x_t - \bar x)^2$ grows like $n^2$ instead of $n$, and early and late rows carry very different weight. The central limit theorem behind the t-distribution does not apply. Dickey and Fuller (1979) worked out the actual null distribution, now called the **Dickey-Fuller distribution**, by simulation; MacKinnon (1994, 2010) fitted formulas to it that statsmodels uses for p-values.

We can find it ourselves: simulate 5,000 random walks of 200 steps (so $H_0$ is true), run the regression of step 2 on each, and look at where the $\tau$ values land.

```python
simulation_generator = np.random.default_rng(1)
df_statistics = []
for _ in range(5000):
    random_walk_levels = np.cumsum(simulation_generator.normal(size=200))
    changes = np.diff(random_walk_levels)
    regressors = np.column_stack([np.ones(199), random_walk_levels[:-1]])   # columns: constant, y_{t-1}
    coefficients = np.linalg.lstsq(regressors, changes, rcond=None)[0]
    fit_residuals = changes - regressors @ coefficients
    slope_variance = (fit_residuals @ fit_residuals) / (199 - 2) * np.linalg.inv(regressors.T @ regressors)[1, 1]
    df_statistics.append(coefficients[1] / np.sqrt(slope_variance))
df_statistics = np.array(df_statistics)

print("lower quantiles      1%      5%     10%")
print("Dickey-Fuller      ", np.round(np.quantile(df_statistics, [0.01, 0.05, 0.10]), 2))
print("t-distribution     ", np.round(stats.t.ppf([0.01, 0.05, 0.10], df=197), 2))
print(f"mean of tau under the null: {df_statistics.mean():.2f}")
print(f"share of random walks below the t-table 5% point (-1.65): {(df_statistics < -1.653).mean():.2f}")

figure, chart = plt.subplots(figsize=(7, 3))
chart.hist(df_statistics, bins=60, density=True, alpha=0.6, label="tau from 5,000 random walks")
grid = np.linspace(-5, 3, 200)
chart.plot(grid, stats.t.pdf(grid, df=197), "k--", label="t-distribution")
chart.legend()
chart.set_title("The Dickey-Fuller distribution sits left of the t");
```

**Reading the output.** The simulated 5% point is $-2.86$, the t-table's is $-1.65$. The whole distribution is shifted left (mean about $-1.52$ instead of 0), because OLS estimates of $\gamma$ are biased downwards when the true series is a random walk. 45% of pure random walks fall below $-1.65$, so using the t-table would call nearly half of all random walks stationary. The ADF critical values statsmodels prints in section 3's real-data cell below ($-3.44$ at 1% and $-2.86$ at 5%, for 1,000 points) match this simulation up to the different sample length. The hand example's $\tau = -1.80$ is nowhere near $-2.86$.

### Step 4: the augmented lags

The Dickey-Fuller distribution assumes the shocks $\varepsilon_t$ are white noise. Real changes often have short-term patterns: tick data bounces between bid and ask, so a rise is often followed by a fall. Then $\Delta y_t$ is autocorrelated, the residuals of step 1 inherit that, and the null distribution is wrong. The fix is to add $p$ lagged changes to the regression:

$$\Delta y_t = c + \gamma\, y_{t-1} + \delta_1\,\Delta y_{t-1} + \dots + \delta_p\,\Delta y_{t-p} + \varepsilon_t$$

- $\delta_1, \dots, \delta_p$ (delta) are the weights on the last $p$ changes. They absorb the short-term pattern so that what is left in $\varepsilon_t$ is white noise again.
- $p$ is the number of lags, `n_lags_used` in the output.
- The statistic is still the t-ratio of $\hat\gamma$, and with the lags included it follows the same Dickey-Fuller distribution. That is the "augmented" in ADF.

To show the size of the problem: build unit-root series whose changes bounce, $\Delta y_t = -0.5\,\Delta y_{t-1} + \varepsilon_t$, so $H_0$ is true. A correct 5% test rejects about 5% of them.

```python
def bouncing_random_walk(n_steps, generator):
    # Unit root whose changes are negatively autocorrelated: change_t = -0.5 * change_{t-1} + shock.
    changes = np.zeros(n_steps)
    shocks = generator.normal(size=n_steps)
    for step in range(1, n_steps):
        changes[step] = -0.5 * changes[step - 1] + shocks[step]
    return 100 + np.cumsum(changes)

lag_generator = np.random.default_rng(3)
no_lag_rejections, adf_rejections = [], []
for _ in range(300):
    series = bouncing_random_walk(500, lag_generator)
    no_lag_rejections.append(adfuller(series, maxlag=0, autolag=None, regression="c", result_object=True).pvalue < 0.05)
    adf_rejections.append(st.adf_test(series)["p_value"] < 0.05)
print(f"rejection rate with 0 lags:          {np.mean(no_lag_rejections):.3f}")
print(f"rejection rate with AIC-chosen lags: {np.mean(adf_rejections):.3f}")
```

**Reading the output.** Without lags, the test rejects 38% of these random walks, because the bouncing looks like a pull back to the mean. With lags chosen by `adf_test`, the rejection rate is 6.0%, within simulation noise of the promised 5% (300 samples give a standard error of about 1.3 percentage points).

**How many lags.** Too few leaves the pattern in the residuals (the 38% above). Too many wastes rows and parameters and lowers power. `adf_test` lets the **Akaike information criterion (AIC)** choose: for each $p$ from 0 to a maximum it computes $\text{AIC} = 2k - 2\ln \hat L$, where $k$ is the number of parameters and $\hat L$ the maximised likelihood (how probable the data is under the fitted model), and keeps the $p$ with the smallest AIC. The first term is a penalty per parameter; the second rewards fit. The maximum is the **Schwert rule** $p_{\max} = \lceil 12\,(n/100)^{1/4} \rceil$, where $\lceil \cdot \rceil$ rounds up: 22 for 1,000 points, 26 for 2,000.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $\Delta y_t$ | change | $y_t - y_{t-1}$ | premium: mostly a few price units per tick |
| $\gamma$ | DF slope | $\phi - 1$ | $-0.034$ for half-life 20 |
| $c$ | intercept | sets the mean, $\mu = -c/\gamma$ | 0 for `ou_process` |
| $\delta_i$ | lag weights | absorb short-term autocorrelation | $p = 1$ on the premium |
| $\tau$ | ADF statistic | $\hat\gamma / \operatorname{SE}(\hat\gamma)$ | $-3.97$ on the OU spread |
| $p$ | number of lags | chosen by AIC up to $p_{\max}$ | 0 to 26 |

**Nearest relative: the half-life regression (lecture 04).** `ou.half_life` fits the same regression of $\Delta y_t$ on $y_{t-1}$ and turns $\hat\gamma$ into $h = \ln 0.5 / \ln(1 + \hat\gamma)$. Similarity: same regression, same $\hat\gamma$. Difference: the half-life reports the size of $\hat\gamma$; ADF reports whether $\hat\gamma$ is distinguishable from 0. A half-life of 300 can come with an ADF p-value of 0.7.

### The code

`adf_test` is short. The lines that matter:

```python
adf_result = adfuller(values, maxlag=_schwert_max_lag(len(values)), regression="c", autolag="AIC", result_object=True)
p_value = float(adf_result.pvalue)
rejects_null = p_value < alpha
```

- `_clean_series` first refuses NaNs, infinities, constant series and fewer than 20 values.
- `maxlag` is the Schwert maximum; `autolag="AIC"` tries every $p$ up to it and keeps the best.
- `regression="c"` includes the intercept $c$ and no time trend.
- `result_object=True` returns named fields (`.statistic`, `.pvalue`, `.lags`, `.nobs`, `.critical_values`).
- The p-value comes from MacKinnon's fitted Dickey-Fuller distribution, not from a t-table.

### Synthetic data, then the real premium

```python
for name, series in [("random walk", walk), ("OU spread", ou_spread), ("premium", premium)]:
    result = st.adf_test(series)
    print(f"{name:12s} tau {result['stat']:6.2f}  lags {result['n_lags_used']:2d}  p {result['p_value']:.4f}  "
          f"critical 1% {result['critical_values']['1%']:.2f}, 5% {result['critical_values']['5%']:.2f}")
print()
print(st.adf_test(premium)["verdict"])
print(f"premium half-life from the same regression: {half_life(premium):.0f} ticks out of {len(premium)}")
```

**Reading the output.**

- `stat` is $\tau$. Compare it with the critical values: below the 5% one ($-2.86$) means reject at 5%. The OU spread's $-3.97$ is below even the 1% value ($-3.44$); the random walk's $-1.17$ is nowhere close.
- `p_value`: 0.0016 for the OU spread (reject, correct), 0.687 for the random walk (don't reject, correct).
- `n_lags_used`: AIC picked 0 lags for both synthetic series, which is right because their shocks are white noise. On the premium it picked 1, which absorbs the tick bounce.
- The premium: $\tau = -1.09$, $p = 0.72$. **We cannot reject a unit root.** Over this day the premium shows no evidence of returning to a fixed average. That is the honest result, and every later lecture that trades this premium has to live with it.

**Power: how often ADF finds mean reversion that is really there.** The premium could still be a slow AR(1) that 2,000 ticks can't distinguish. Simulate AR(1) series of 500 points with known half-lives and count how often ADF rejects:

```python
for planted_half_life in (5, 20, 50, 100, 200):
    detected = [st.adf_test(data.ou_process(500, half_life=planted_half_life, seed=seed))["p_value"] < 0.05 for seed in range(100)]
    print(f"half-life {planted_half_life:3d} on 500 points: ADF rejects in {np.mean(detected):.0%} of 100 samples")
```

With a half-life of 5, ADF always finds it. At 20 it finds it 71% of the time, at 50 only 24%, at 100 10%, and at 200 (a series that is truly stationary) 5%, no better than on a random walk. The working rule is that ADF needs the sample to hold many half-lives. The premium's half-life estimate, printed above, is about 257 ticks, so 2,000 ticks hold under 8 of them, and the $p = 0.72$ is consistent both with a random walk and with a very slow reversion.

**When it breaks / common mistakes.**

- Reading $p = 0.72$ as "proven random walk". It means "no evidence of stationarity", and the power table shows how weak ADF is on slow reversion. KPSS (next section) gives the other side.
- A **structural break**: a stationary series that jumps to a new level halfway looks like a random walk to ADF.
- Running `adf_test` on a spread whose hedge ratio you estimated from the same data. The estimation makes the spread look more stationary than it is; lecture 02b's Engle-Granger test fixes the critical values.
- Running it on returns: returns are almost always stationary, so a small p-value there tells you nothing about the price.

**Check your understanding.**

- Q3.1. Starting from $y_t = c + \phi\,y_{t-1} + \varepsilon_t$, what operation gives the Dickey-Fuller regression, and what is $\gamma$ in terms of $\phi$?
- Q3.2. An ADF statistic is $-2.5$ on 1,000 points. Do you reject at 5%? Would a t-table have said the same?
- Q3.3. Why does adding lagged changes fix the 38% rejection rate on the bouncing random walk?
- Q3.4. A spread has half-life 100 and you have 500 points. ADF gives $p = 0.4$. What does that tell you?

## 4. The KPSS test: the null the other way round

**The problem.** ADF's null is "unit root". When ADF doesn't reject (the premium, $p = 0.72$), we can't tell "random walk" from "slow reversion that the test was too weak to see". A test whose null is **stationary** gives evidence from the other side: if it rejects, that is positive evidence of a unit root. That test is **KPSS** (Kwiatkowski, Phillips, Schmidt and Shin, 1992).

**Prerequisites.** Section 2 (white noise, random walk, autocovariance), section 3 (ADF).

### Step 1: the model behind the null

KPSS writes the series as a constant plus a random walk plus stationary noise:

$$y_t = \mu + r_t + u_t, \qquad r_t = r_{t-1} + v_t$$

- $\mu$ is the fixed level.
- $r_t$ is a random walk component with $r_0 = 0$, driven by shocks $v_t$ of variance $\sigma_v^2$.
- $u_t$ is a stationary noise term (it may be autocorrelated).

If $\sigma_v^2 = 0$, the random walk never moves, so $y_t = \mu + u_t$ is stationary. So

$$H_0: \sigma_v^2 = 0 \ (\text{stationary}), \qquad H_1: \sigma_v^2 > 0 \ (\text{unit root})$$

### Step 2: residuals and their running sum

Estimate $\mu$ by the sample mean $\bar y$ and take the residuals $e_t = y_t - \bar y$. They sum to zero over the whole sample. Now add them up step by step:

$$S_t = \sum_{s=1}^{t} e_s, \qquad t = 1, \dots, n$$

$S_t$ is the **partial sum**. Under $H_0$ the residuals are stationary noise around 0, positive and negative values cancel, and $S_t$ stays of size about $\sqrt{t}$. Under $H_1$ the series spends long stretches on one side of $\bar y$, the residuals pile up, and $S_t$ swings far away from 0.

### Step 3: the statistic

$$\eta = \frac{1}{n^2\,\hat\sigma^2_{\text{LR}}} \sum_{t=1}^{n} S_t^2$$

- $\sum_t S_t^2$ measures how far the running sum wanders. Squaring makes positive and negative swings both count.
- Dividing by $n^2$: under $H_0$, $S_t^2$ is of size $t$, and $\sum_{t=1}^{n} t \approx n^2/2$, so after dividing by $n^2$ the statistic does not grow with the sample. Under $H_1$ it keeps growing with $n$, which is what gives the test its power.
- $\hat\sigma^2_{\text{LR}}$ is the **long-run variance** of $e_t$. It puts $\eta$ in units that don't depend on the scale of $y$ (multiply $y$ by 10 and both numerator and denominator grow by 100).

The long-run variance includes autocovariances, because autocorrelated residuals make $S_t$ wander further even under $H_0$. The **Newey-West** estimator with bandwidth $L$:

$$\hat\sigma^2_{\text{LR}} = \hat\gamma(0) + 2\sum_{j=1}^{L} \left(1 - \frac{j}{L + 1}\right) \hat\gamma(j), \qquad \hat\gamma(j) = \frac{1}{n}\sum_{t=j+1}^{n} e_t\, e_{t-j}$$

- $\hat\gamma(j)$ is the sample autocovariance of the residuals at lag $j$ (section 2's $\gamma(k)$, estimated from one path).
- The weights $1 - j/(L+1)$ fall linearly to 0; they guarantee the estimate is never negative.
- $L$ is `n_lags_used` in the output. `kpss_test` lets statsmodels choose it from the data (`nlags="auto"`, the Hobijn et al. 1998 rule). With $L = 0$ the long-run variance is just $\hat\gamma(0)$, the ordinary variance.

Large $\eta$ rejects stationarity. Its null distribution is again non-standard; the asymptotic critical values are 0.347 (10%), 0.463 (5%), 0.574 (2.5%) and 0.739 (1%).

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $r_t$, $\sigma_v^2$ | random walk part, its shock variance | 0 under $H_0$ | |
| $e_t$ | residual | $y_t - \bar y$ | |
| $S_t$ | partial sum | running total of residuals | |
| $\hat\sigma^2_{\text{LR}}$ | long-run variance | variance plus weighted autocovariances | |
| $L$ | bandwidth | lags in the long-run variance | 19 on 1,000 points |
| $\eta$ | KPSS statistic | $\sum_t S_t^2 / (n^2 \hat\sigma^2_{\text{LR}})$ | 0.24 on the OU spread, 3.58 on the walk |

**Nearest relative: ADF.** Similarity: both use the same series and answer "stationary or unit root?". Difference: the null is swapped. A small ADF p-value is evidence **for** stationarity; a small KPSS p-value is evidence **against** it. ADF looks at one regression slope; KPSS looks at how far the running sum of deviations wanders.

### Worked example by hand

Five values $y = 1, 3, 2, 4, 5$ with $L = 0$:

| $t$ | $y_t$ | $e_t = y_t - 3$ | $S_t$ | $S_t^2$ |
|---|---|---|---|---|
| 1 | 1 | $-2$ | $-2$ | 4 |
| 2 | 3 | 0 | $-2$ | 4 |
| 3 | 2 | $-1$ | $-3$ | 9 |
| 4 | 4 | 1 | $-2$ | 4 |
| 5 | 5 | 2 | 0 | 0 |

- $\bar y = 15/5 = 3$; $\sum S_t^2 = 21$.
- $\hat\sigma^2_{\text{LR}} = \hat\gamma(0) = (4 + 0 + 1 + 1 + 4)/5 = 2$.
- $\eta = 21 / (5^2 \times 2) = 0.42$, below the 5% critical value 0.463 (but five points have almost no power).

```python
five_levels = np.array([1.0, 3.0, 2.0, 4.0, 5.0])
residuals_from_mean = five_levels - five_levels.mean()
partial_sums = np.cumsum(residuals_from_mean)                    # S_t
long_run_variance = (residuals_from_mean**2).mean()              # L = 0: just gamma(0)
eta_by_hand = (partial_sums**2).sum() / (len(five_levels) ** 2 * long_run_variance)
print("partial sums:", partial_sums, " eta by hand:", round(eta_by_hand, 3))
print("statsmodels kpss with nlags=0:", round(kpss(five_levels, regression="c", nlags=0, result_object=True).statistic, 3))
```

### The code

`kpss_test` calls `kpss(values, regression="c", nlags="auto", result_object=True)`. Two details matter:

- statsmodels only has the p-value as a lookup table between 0.01 and 0.10. Outside it, it returns the edge of the table and raises an `InterpolationWarning`. `kpss_test` catches that warning inside a `warnings.catch_warnings` block (not globally) and sets `p_value_is_bound=True`. So $p = 0.01$ with the flag set means $p \le 0.01$, and $p = 0.1$ means $p \ge 0.1$.
- `rejects_null` is True when the series looks **not** stationary: the opposite sense to `adf_test`.

```python
for name, series in [("random walk", walk), ("OU spread", ou_spread), ("premium", premium)]:
    result = st.kpss_test(series)
    print(f"{name:12s} eta {result['stat']:5.2f}  bandwidth {result['n_lags_used']:2d}  p {result['p_value']:.2f}  "
          f"edge of table: {result['p_value_is_bound']}")
```

**Reading the output.** The random walk's $\eta = 3.58$ is far above the 1% value 0.739, so $p \le 0.01$: reject stationarity, correct. The OU spread's $\eta = 0.24$ is below the 10% value 0.347, so $p \ge 0.10$: don't reject, correct. The premium's $\eta = 5.19$ gives $p \le 0.01$: KPSS rejects stationarity. So both tests point the same way on the premium: ADF finds no mean reversion and KPSS finds positive evidence against a stable mean.

**When it breaks / common mistakes.**

- Mixing up the direction: a small KPSS p-value means **not** stationary.
- KPSS over-rejects on stationary but very persistent series (half-lives of a few hundred steps), and on short samples.
- Quoting "$p = 0.01$" as an exact number when `p_value_is_bound` is True.

**Check your understanding.**

- Q4.1. What is the null hypothesis of KPSS, written in terms of $\sigma_v^2$?
- Q4.2. Compute $\eta$ with $L = 0$ for $y = 2, 2, 4, 4$.
- Q4.3. Why does $\eta$ divide by $n^2$ and not by $n$?

## 5. ADF and KPSS together: the four quadrants

**The problem.** Each test alone has a blind spot: ADF can't separate "random walk" from "too little data", and KPSS over-rejects on slow series. Because their nulls are opposite, running both gives four combinations, and each one means something different for a trader.

**Prerequisites.** Sections 3 and 4.

| ADF rejects unit root? | KPSS rejects stationarity? | quadrant | what to do |
|---|---|---|---|
| yes | no | **stationary** | both agree: go on to the half-life (lecture 04) and a backtest |
| no | yes | **unit root** | both agree it wanders: don't mean-revert it; use returns or find a cointegrated partner (lecture 02b) |
| yes | yes | **conflicting** | each rejects its own null: often fast reversion around a level that shifted; plot it |
| no | no | **low power** | neither can decide: usually too little data |

`stationarity_check` runs `adf_test` and `kpss_test` at the same $\alpha$ and reads off the box. The only logic is the flip on KPSS:

```python
adf_says_stationary = adf_result["rejects_null"]
kpss_says_stationary = not kpss_result["rejects_null"]   # KPSS's null IS stationarity
```

**Synthetic data, one example per quadrant.** Stationary: the half-life 20 AR(1). Unit root: the random walk. Conflicting: a half-life 5 AR(1) whose mean jumps by 4 halfway through. Low power: a half-life 20 AR(1) with only 150 points.

```python
shift_at_halfway = np.where(np.arange(1000) >= 500, 4.0, 0.0)
quadrant_examples = {
    "AR(1), half-life 20": ou_spread,
    "random walk": walk,
    "AR(1) + level jump": data.ou_process(1000, half_life=5, seed=0) + shift_at_halfway,
    "AR(1), 150 points": data.ou_process(150, half_life=20, seed=5),
    "premium (real)": premium,
}
for name, series in quadrant_examples.items():
    result = st.stationarity_check(series)
    print(f"{name:22s} ADF p {result['adf_p_value']:.3f}   KPSS p {result['kpss_p_value']:.3f}   ->  {result['quadrant']}")
print()
print(st.stationarity_check(premium)["verdict"])
```

**Reading the output.** Each planted example lands in its quadrant. The jump example shows why "conflicting" says "plot it": ADF detects the fast reversion within each half ($p$ near 0), while KPSS detects that the mean is not the same in both halves ($p \le 0.01$). The 150-point example is a stationary series that neither test can classify: ADF $p = 0.78$, KPSS $p \ge 0.10$.

The premium is in the **unit root** quadrant: ADF $p = 0.719$, KPSS $p \le 0.01$. On this one day, the basket premium does not pass as a stationary spread. Lecture 02c adds two more angles (the variance ratio finds short-term reversal at lag 10) and lecture 05 comes back to what that means for a basket trade.

**When it breaks / common mistakes.**

- Treating "low power" as "stationary". It means "not proven either way".
- Trading a "conflicting" series without looking at it. A level shift means the mean your bands are built on is out of date.
- Forgetting that both tests share the same sample: a structural break fools both.

**Check your understanding.**

- Q5.1. ADF $p = 0.03$ and KPSS $p = 0.10$ (edge of table). Which quadrant?
- Q5.2. ADF $p = 0.40$, KPSS $p = 0.08$, at $\alpha = 0.05$. Which quadrant, and what would you do?
- Q5.3. Why is "conflicting" common for a series with a level shift?

## Summary

- A test has a null $H_0$, a statistic, and the statistic's **null distribution**; the p-value is the probability, under $H_0$, of a statistic at least as extreme as the observed one. 60 wins out of 100 gives $p = 0.028$ against "no edge".
- $\alpha$ is the type I error rate you accept; power is the chance of detecting a real effect. 100 trades detect a 55% win rate only 24% of the time.
- **Stationary** means constant mean, finite constant variance, and autocovariances that depend only on the lag. White noise and an AR(1) with $|\phi| < 1$ are stationary; a random walk ($\phi = 1$, a unit root) has variance $t\,\sigma_\varepsilon^2$ and is not.
- **ADF** regresses $\Delta y_t$ on $y_{t-1}$ (plus lagged changes) and tests $\gamma = \phi - 1 = 0$. Its t-ratio follows the Dickey-Fuller distribution (5% point $-2.86$, not $-1.65$). The lags stop bouncing changes from faking mean reversion (38% false rejections without them, 6.0% with).
- ADF is weak on slow reversion: at half-life 50 on 500 points it finds it 24% of the time.
- **KPSS** has the opposite null (stationary) and measures how far the running sum of deviations from the mean wanders.
- Together they give four quadrants. The Prosperity basket premium is **unit root** on this day: ADF $p \approx 0.72$, KPSS $p \le 0.01$.

## Answers

**Q1.1.** $P(W \ge 6) = 1/2^6 = 1/64 = 0.0156$.

**Q1.2.** Power 0.3 means it detects 30 of them, so it misses about 70.

**Q1.3.** No. It means data like this is common when the null is true. The test may have low power against the effect that is really there.

**Q1.4.** The denominator uses the estimated $s$, which is itself noisy for small $n$; when $s$ comes out small by chance, $t$ is large. That extra variation fattens the tails.

**Q2.1.** $1 / (1 - 0.64) = 2.78$.

**Q2.2.** $h = \ln 0.5 / \ln 0.5 = 1$ step.

**Q2.3.** $t\,\sigma_\varepsilon^2 = 25 \times 4 = 100$. The start value does not add variance.

**Q2.4.** Yes: adding a constant shifts the mean and leaves variance and autocovariances unchanged. No: a random walk's variance is $t \times 10^{-6}$, still growing without limit, however small the shocks.

**Q3.1.** Subtract $y_{t-1}$ from both sides; $\gamma = \phi - 1$.

**Q3.2.** No: $-2.5$ is above the 5% Dickey-Fuller value $-2.86$ (it is below the 10% value $-2.57$). A t-table (5% point $-1.65$) would have rejected, wrongly.

**Q3.3.** The lagged changes absorb the bounce, so the residuals are white noise again and the Dickey-Fuller distribution applies. Without them the bounce shows up as a negative $\hat\gamma$.

**Q3.4.** Very little. The power table shows ADF rejects only about 10% of the time in that setting, so a large p-value is expected even though the spread is stationary.

**Q4.1.** $H_0: \sigma_v^2 = 0$, the random walk component never moves.

**Q4.2.** $\bar y = 3$, $e = -1, -1, 1, 1$, $S = -1, -2, -1, 0$, $\sum S^2 = 6$, $\hat\gamma(0) = 1$, $\eta = 6 / (16 \times 1) = 0.375$.

**Q4.3.** Under $H_0$, $S_t^2$ is of size $t$ and $\sum_t t \approx n^2/2$, so dividing by $n^2$ keeps the statistic from growing with the sample when the null is true.

**Q5.1.** Stationary (ADF rejects, KPSS does not).

**Q5.2.** Low power: neither rejects. Get more data, or accept you can't tell; don't trade it as stationary.

**Q5.3.** Within each segment the series reverts fast, which ADF detects. The running sum of deviations from the overall mean grows steadily within each segment (all on one side of the mean), which KPSS detects.

Next: lecture 02b, Cointegration.