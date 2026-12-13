# A4 · Shrinkage: when you estimate many numbers, pull them in

You estimate the average daily return of each of the 50 Algothon stocks from 250 days. The biggest estimates are biggest partly because their noise happened to be big, so trading on them as they are means betting on luck. The same thing happens with a $50 \times 50$ covariance matrix: some directions look nearly riskless only because of noise, and a portfolio optimiser piles into them. **Shrinkage** pulls estimates in towards zero (or towards something simpler). It adds a small bias, removes a lot of noise, and the total error goes down. This lecture builds it from zero, for means first and then for covariance matrices.

The lecture opens with the idea in small numbers: the top of a ranking is partly luck, and you can work out how much (**Start here**). Sections 1 to 11 then build the exact methods.

**What you'll be able to do after this lecture**

- Work out by hand how much of the spread in a set of estimates is noise, and shrink the estimates by that share.
- Explain, with a two-line variance calculation, why a set of noisy estimates is more spread out than the true values behind it.
- Derive the James-Stein shrinkage factor step by step, compute it by hand, and say when it shrinks everything to 0.
- Derive Tweedie's formula $E[\theta \mid z] = z + \sigma^2 \frac{d}{dz}\log f(z)$, build the density $f$ with a kernel density estimate, and compute one shrunk value by hand.
- Clean a covariance matrix by eigenvalue clipping at the Marchenko-Pastur edge, and by Ledoit-Wolf shrinkage.
- Derive the minimum-variance portfolio $w = \Sigma^{-1}\mathbf{1}/(\mathbf{1}^\top\Sigma^{-1}\mathbf{1})$ with a Lagrange multiplier, and use it to compare covariance estimates out of sample.

**What you need first**

- Lecture 02a: z-scores, t-statistics, the normal distribution.
- Lecture A1: eigenvalues and eigenvectors of a correlation matrix, and the Marchenko-Pastur edge.
- Lecture A3, section 3: the standard normal density $\varphi$.
- Mean, variance and covariance of a list of numbers; matrix multiplication and the matrix inverse.
- The **Start here** section needs only averaging and squaring.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from scipy import stats
from scipy.stats import gaussian_kde
from sklearn.covariance import LedoitWolf

from systematic import data
from systematic.advanced import shrinkage
from systematic.advanced.factors import marchenko_pastur_edge

%matplotlib inline
```

## Start here: the top of a ranking is partly luck

**The problem.** You measure 50 things, such as the average return of 50 stocks or the Sharpe ratio of 50 strategies. You rank them and trade the top few. Every measurement is the true value plus some noise. The ones at the top are there partly because their true value is high, and partly because their noise happened to be positive. So the top of the ranking looks better than it is, by an amount you can estimate and take off. Here it is in small numbers.

**Prerequisites:** averaging and squaring. Nothing else.

**The words.**

- The **true value** of an item is what you would measure with unlimited data. You never see it.
- An **estimate** is what you did measure: the true value plus **noise**, the part that would come out differently on another sample.
- To **shrink** an estimate is to multiply it by a number between 0 and 1, the **shrinkage factor**. That pulls it towards 0.

**The example.** Five estimates, measured on a scale where the noise in each has a typical size of 1 (a z-score, lecture 02a):

$$
+2, \quad +1, \quad 0, \quad -1, \quad -2
$$

**Step 1: how spread out are the estimates?** Average their squares: $(4 + 1 + 0 + 1 + 4)/5 = 2$.

**Step 2: how spread out would noise alone make them?** Noise with a typical size of 1 has an average square of 1.

**Step 3: split the spread.** The spread of the estimates is the spread of the true values plus the spread of the noise (section 2 shows why the two add). So $2 = \text{true part} + 1$, and the true part is 1. Half of what you see is real, and half is noise.

**Step 4: keep the real share.** The shrinkage factor is the real part over the total: $1/2$. Multiply every estimate by it:

| estimate | $+2$ | $+1$ | 0 | $-1$ | $-2$ |
|---|---|---|---|---|---|
| shrunk estimate | $+1$ | $+0.5$ | 0 | $-0.5$ | $-1$ |

In one line:

$$
\text{shrinkage factor} = 1 - \frac{\text{spread from noise alone}}{\text{spread of the estimates}}, \quad \text{and never below } 0
$$

**Two more cases.**

- The estimates' squares average 10. Factor $1 - 1/10 = 0.9$. The estimates differ far more than noise could explain, so they are mostly real and barely change.
- The estimates' squares average 1. Factor $1 - 1/1 = 0$. The estimates are exactly as spread out as noise alone would make them. There is no evidence that any item is different from the others, and every estimate is shrunk to 0.

| piece of the example | where the lecture builds it |
|---|---|
| why the spread of the estimates is the true spread plus the noise spread | sections 1 and 2 |
| the exact factor when the spread is itself estimated (James-Stein) | section 3 |
| a different factor for each estimate, learned from all of them (empirical Bayes, Tweedie) | sections 4 and 5 |
| real data | section 6 |
| the same problem and the same cure for a covariance matrix | sections 7 to 11 |

**Nearest related concept:** the multiple-testing correction of lecture 02c (Benjamini-Hochberg). The similarity: both deal with the best of many noisy results being partly luck. The difference: Benjamini-Hochberg decides which results to believe, yes or no. Shrinkage keeps every result and reduces its size.

The code below does the same four steps on 50 simulated items whose true values we know.

```python
random_generator = np.random.default_rng(5)
true_values = random_generator.normal(0.0, 0.5, 50)                # what unlimited data would show: small
estimates = true_values + random_generator.normal(0.0, 1.0, 50)    # what we measure: true value + noise of size 1

spread_of_estimates = (estimates ** 2).mean()                      # step 1
spread_from_noise = 1.0                                             # step 2: noise of size 1
shrinkage_factor = max(0.0, 1.0 - spread_from_noise / spread_of_estimates)   # steps 3 and 4
shrunk = shrinkage_factor * estimates
print(f"spread of the estimates: {spread_of_estimates:.2f}   shrinkage factor: {shrinkage_factor:.2f}")

ranking = pd.DataFrame({"estimate": estimates, "shrunk estimate": shrunk, "true value": true_values})
ranking = ranking.sort_values("estimate", ascending=False)
display(ranking.head(5).round(2))
print("average of the top 5:", ranking.head(5).mean().round(2).to_dict())
print(f"average squared error, raw estimates: {((estimates - true_values) ** 2).mean():.2f}"
      f"   shrunk estimates: {((shrunk - true_values) ** 2).mean():.2f}")

figure, chart = plt.subplots(figsize=(6.5, 4.2))
chart.scatter(estimates, true_values, s=18, color="tab:gray", label="one item")
line_ends = np.array([estimates.min(), estimates.max()])
chart.plot(line_ends, line_ends, color="tab:red", ls="--", label="if estimates were exact")
chart.plot(line_ends, shrinkage_factor * line_ends, color="tab:blue", label="shrunk estimate")
chart.set_xlabel("estimate"); chart.set_ylabel("true value"); chart.legend()
chart.set_title("True values are much closer to 0 than the estimates say");
```

**The code, line by line.**

- The first `random_generator.normal(0.0, 0.5, 50)` draws 50 true values with a typical size of 0.5. The second adds noise with a typical size of 1 to each. In real work you only ever have `estimates`.
- Squaring the estimates and calling `.mean()` is step 1, the average of the squares.
- `max(0.0, ...)` stops the factor going below 0, which would flip the sign of every estimate.
- `sort_values("estimate", ascending=False)` ranks the items from the biggest estimate down, and `.head(5)` takes the top five.

**How to read the output.**

- The spread of the estimates is 1.25, only a little more than the 1 that noise alone gives. So the factor is 0.20: about a fifth of what you see is real.
- The top five have estimates averaging 1.72. Their true values average 0.28. The shrunk estimates average 0.34, close to the truth.
- Over all 50 items the average squared error falls from 0.81 to 0.13.
- In the chart, the dashed line is where the points would lie if estimates were exact. The points lie along a much flatter line, which the shrunk estimate follows.

**When it breaks / common mistakes.**

- **Trading the raw top of a ranking.** A position sized on an estimate of 1.72 when the truth is near 0.28 is about six times too big.
- **Thinking shrinkage changes the ranking.** Multiplying everything by one factor keeps the order. It changes the sizes, which is what position sizes and comparisons with costs depend on.
- **Getting the noise size wrong.** The factor depends on what noise alone would give. If the estimates are not on a scale where noise has size 1, step 2 needs the right number.
- **Few items.** With 5 or 10 estimates the spread in step 1 is itself noisy. Section 3's James-Stein factor corrects for that.

### Check your understanding (start here)

1. Four estimates with noise of size 1: $+3, -3, +1, -1$. What is the shrinkage factor, and what are the shrunk estimates?
2. The squares of a set of estimates average 0.8. What is the shrinkage factor, and what does that say?
3. Nothing about a strategy changes, yet the top-ranked strategy of last year is expected to do worse this year. Why?
4. Does shrinking with one factor change which item is ranked first? What does it change?

## 1. The problem: estimating many means at once

**The problem.** You have $p$ items (stocks, strategies, signals). Each has a **true value** $\theta_i$ (its true average daily return, say) that you never see. From data you get one **estimate** $z_i$ per item. Each estimate is the true value plus estimation noise:

$$z_i = \theta_i + \varepsilon_i, \qquad i = 1, \dots, p.$$

- $\theta_i$ (theta): the true value of item $i$. Fixed, unknown.
- $z_i$: the estimate of item $i$, the number your code prints. In this lecture it is usually a t-statistic or z-score, so it has no units.
- $\varepsilon_i$ (epsilon): the estimation noise, the part of $z_i$ that a different sample of days would change. Mean 0, variance $\sigma^2$.
- $\sigma^2$: the **noise variance** of each estimate. For a z-score or t-statistic it is about 1, because dividing an estimate by its standard error scales its noise to standard deviation 1 (lecture 02a).
- $p$: the number of items. 50 for the Algothon stocks.

The question this lecture answers is whether $z_i$ is the best guess of $\theta_i$. Below, 50 items have small true values (drawn with standard deviation 0.5) and each estimate has noise with standard deviation 1. We look at the 5 items with the biggest estimates.

```python
random_generator = np.random.default_rng(0)
true_values = random_generator.normal(0, 0.5, size=50)          # theta_i: small true effects, spread 0.5
estimates = true_values + random_generator.normal(size=50)       # z_i = theta_i + noise with variance 1

top_five = np.argsort(estimates)[-5:]                            # positions of the 5 biggest estimates
print("5 biggest estimates:      ", estimates[top_five].round(2))
print("their true values:        ", true_values[top_five].round(2))
print(f"variance of true values {true_values.var(ddof=1):.3f} | variance of estimates {estimates.var(ddof=1):.3f}")
```

The 5 biggest estimates are between 1.37 and 2.44, but their true values are between 0.11 and 0.76. Every one of them overstates its true value, by 1.5 on average. And the estimates as a whole have variance 1.148, more than five times the variance of the true values, 0.212. Picking the biggest estimate and trusting it is the same selection bias as picking the best backtest in lecture A3: the winners won partly by noise.

## 2. Why the estimates are too spread out, and the best single shrinkage factor

**Prerequisites.** Variance of a sum of independent numbers; the OLS slope from lecture 03.

**Step 1: the spread of the estimates.** Treat the $p$ true values as draws from a distribution with mean 0 and variance $\tau^2$ (tau squared: the **spread of the true values**, 0.25 in the simulation). The noise is independent of the true value. The variance of a sum of two independent numbers is the sum of their variances, so

$$\text{Var}(z_i) = \text{Var}(\theta_i) + \text{Var}(\varepsilon_i) = \tau^2 + \sigma^2.$$

That's the whole reason: noise adds spread. With $\tau^2 = 0.25$ and $\sigma^2 = 1$ the estimates should have variance $1.25$; the sample above gave 1.148 for estimates and 0.212 for true values (both are themselves noisy estimates from 50 numbers).

**Step 2: the best guess of the form $b\,z_i$.** Look for one number $b$ that makes $b\,z_i$ as close as possible to $\theta_i$ on average, measured by the **mean squared error** $E[(\theta_i - b z_i)^2]$. Expand the square:

$$E[(\theta - b z)^2] = E[\theta^2] - 2b\,E[\theta z] + b^2 E[z^2].$$

This is a parabola in $b$. Set its derivative with respect to $b$ to zero:

$$-2E[\theta z] + 2b\,E[z^2] = 0 \quad\Longrightarrow\quad b = \frac{E[\theta z]}{E[z^2]}.$$

Now fill in the two expectations. $E[\theta z] = E[\theta(\theta + \varepsilon)] = E[\theta^2] + E[\theta\varepsilon] = \tau^2 + 0$ (the noise is independent of $\theta$ and has mean 0). $E[z^2] = \text{Var}(z) = \tau^2 + \sigma^2$ (mean 0). So

$$b = \frac{\tau^2}{\tau^2 + \sigma^2} = 1 - \frac{\sigma^2}{\tau^2 + \sigma^2}.$$

- $b$ is the **shrinkage factor**, between 0 and 1. The guess $b\,z_i$ sits between 0 and $z_i$.
- $\frac{\sigma^2}{\tau^2 + \sigma^2}$ is the **fraction of the spread of the estimates that is noise**. The more of it is noise, the harder you shrink.
- If $\tau^2 = 0$ (no item differs from 0), $b = 0$: every estimate is pure noise. If $\sigma^2 = 0$ (no noise), $b = 1$: keep the estimates.

In the simulation $b = 0.25/1.25 = 0.2$: the best guess for an item with $z = 2.44$ is $0.2 \times 2.44 = 0.49$, much closer to its true 0.75 than 2.44 was.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $\theta_i$ | true value | what you want to know about item $i$ | spread 0.5 (simulation) |
| $z_i$ | estimate | true value plus noise | between $-2.5$ and $2.5$ |
| $\varepsilon_i$ | noise | $z_i - \theta_i$ | standard deviation 1 |
| $\sigma^2$ | noise variance | $\text{Var}(\varepsilon_i)$ | 1 for z-scores |
| $\tau^2$ | spread of true values | $\text{Var}(\theta_i)$ | 0.25 (simulation) |
| $p$ | number of items | how many estimates | 50 |
| $b$ | shrinkage factor | $\tau^2/(\tau^2 + \sigma^2)$ | 0.2 (simulation) |

**Nearest related concept.** $b$ is the OLS slope from regressing the true values on the estimates: slope $= \text{Cov}(\theta, z)/\text{Var}(z)$, the same formula as the hedge ratio in lecture 03 (covariance over variance). They differ in what you can compute: a hedge ratio regresses two observed prices, but here $\theta$ is never observed, so $\tau^2$ has to be estimated from the $z$'s themselves. That is what James-Stein does next.

**Worked example by hand.** Three items with $\tau^2 = 1$ and $\sigma^2 = 1$: $b = 1/2$. Estimates $(3, -1, 0.4)$ become $(1.5, -0.5, 0.2)$. With $\tau^2 = 4$, $b = 4/5 = 0.8$ and the same estimates become $(2.4, -0.8, 0.32)$: real differences between items are bigger, so less of each estimate is noise and less is removed.

**When it breaks.** $b$ needs $\tau^2$, which you don't know, and using the wrong $\tau^2$ shrinks the estimates too much or too little.

**Check your understanding (section 2)**

1. True values have variance 0.5 and the noise has variance 1.5. What is $b$?
2. Why is $E[\theta\varepsilon] = 0$?
3. If every true value is 0, what should you do with the estimates, and what does the formula for $b$ say?

## 3. James-Stein: estimating the shrinkage factor from the estimates

**The problem.** Section 2's $b = 1 - \sigma^2/(\tau^2 + \sigma^2)$ needs $\tau^2 + \sigma^2$. You know $\sigma^2$ (1 for z-scores), but not $\tau^2$.

**Prerequisites.** Section 2.

**Step 1: estimate $\tau^2 + \sigma^2$ from the data.** Section 2 says $E[z_i^2] = \tau^2 + \sigma^2$. The average of the $p$ squared estimates is an estimate of it:

$$\tau^2 + \sigma^2 \approx \frac{1}{p}\sum_{j=1}^{p} z_j^2.$$

Plug it into $b$:

$$\hat b = 1 - \frac{p\,\sigma^2}{\sum_{j} z_j^2}.$$

**Step 2: replace $p$ by $p - 2$.** We need $\frac{1}{\tau^2 + \sigma^2}$, and $\frac{p}{\sum_j z_j^2}$ estimates it with a bias. When the $z_j$ are normal, $\sum_j z_j^2 / (\tau^2 + \sigma^2)$ is a sum of $p$ squared standard normal numbers, which is called a **chi-square** variable with $p$ degrees of freedom, $\chi^2_p$. A known fact about it is $E[1/\chi^2_p] = 1/(p - 2)$ for $p \ge 3$. So

$$E\!\left[\frac{p - 2}{\sum_j z_j^2}\right] = \frac{p - 2}{\tau^2 + \sigma^2}\cdot\frac{1}{p - 2} = \frac{1}{\tau^2 + \sigma^2},$$

with no bias. Hence the James-Stein factor uses $p - 2$:

$$\hat b_{\text{JS}} = 1 - \frac{(p - 2)\,\sigma^2}{\sum_{j=1}^{p} z_j^2}.$$

**Step 3: the positive part.** If $\sum_j z_j^2 < (p - 2)\sigma^2$, the estimates are less spread out than noise alone would make them, and $\hat b_{\text{JS}}$ comes out negative. A negative factor flips every sign, which is never a better guess than 0. So clip at 0. The **positive-part James-Stein estimator** is

$$\hat\theta_i = \max\!\left(0,\; 1 - \frac{(p - 2)\,\sigma^2}{\sum_{j=1}^{p} z_j^2}\right) z_i.$$

- $\hat\theta_i$: the shrunk estimate of item $i$.
- $\sum_j z_j^2$: the total squared size of all the estimates. Pure noise gives about $p\sigma^2$.
- $(p - 2)\sigma^2$: how big $\sum_j z_j^2$ would be from noise alone, after the bias correction.
- $\max(0, \cdot)$: the positive part.

The ratio compares "how spread out are the estimates" with "how spread out would pure noise be". If they're about the same, the factor is near 0 and everything gets shrunk to near 0.

**Stein's result (1956).** For $p \ge 3$ and normal noise, the James-Stein estimate has a lower total squared error $\sum_i (\hat\theta_i - \theta_i)^2$ on average than the raw estimates, whatever the true values are. The raw estimate is the obvious choice and it is beaten everywhere; that is why this result surprised statisticians.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $z_i$ | estimate | raw z-score or t-statistic | `estimates` |
| $\sigma^2$ | noise variance | `noise_variance` | 1.0 |
| $p$ | number of estimates | `n_estimates` in the code | 50 |
| $\sum_j z_j^2$ | total squared size | `total_squared` | about 57 (simulation), 40.7 (real) |
| $\hat b_{\text{JS}}$ | James-Stein factor | `shrink_factor` | 0.15 (simulation), 0 (real) |
| $\hat\theta_i$ | shrunk estimate | the output | |

**Nearest related concept.** Section 2's $b$ is the same formula, with the unknown $\tau^2 + \sigma^2$ replaced by an estimate from the data. The difference is that $b$ is a fixed number while $\hat b_{\text{JS}}$ is itself noisy, so James-Stein does a bit worse than the ideal $b$.

**Worked example by hand.** Five z-scores $z = (2, -1, 0.5, 1.5, -0.5)$, $\sigma^2 = 1$, $p = 5$.

1. Squares: $4, 1, 0.25, 2.25, 0.25$; sum $7.75$.
2. $(p - 2)\sigma^2 = 3$.
3. Factor: $1 - 3/7.75 = 1 - 0.3871 = 0.6129$. Positive, so no clipping.
4. Shrunk: $0.6129 \times (2, -1, 0.5, 1.5, -0.5) = (1.2258, -0.6129, 0.3065, 0.9194, -0.3065)$.

```python
toy_z_scores = np.array([2.0, -1.0, 0.5, 1.5, -0.5])
toy_factor = max(0.0, 1 - (len(toy_z_scores) - 2) * 1.0 / np.sum(toy_z_scores ** 2))
print("by hand: factor", round(toy_factor, 4), "->", (toy_factor * toy_z_scores).round(4))
print("library:              ", shrinkage.james_stein_shrink(toy_z_scores).round(4))

# The simulation from section 1: James-Stein factor vs the ideal b = tau^2 / (tau^2 + sigma^2) = 0.2
simulation_factor = 1 - (len(estimates) - 2) / np.sum(estimates ** 2)
shrunk = shrinkage.james_stein_shrink(estimates)
print(f"simulation: sum of z^2 {np.sum(estimates ** 2):.1f} | James-Stein factor {simulation_factor:.3f} (ideal 0.2)")
print(f"mean squared error: raw {np.mean((estimates - true_values) ** 2):.3f} | James-Stein {np.mean((shrunk - true_values) ** 2):.3f}")
```

**The code, line by line.** The body of `james_stein_shrink`:

```python
values = _check_estimates(estimates)            # 1-D float array; ValueError on NaN or inf
n_estimates = len(values)                       # p
total_squared = float(values @ values)          # sum of z_i^2 (a dot product of the array with itself)
if n_estimates < 3 or total_squared == 0:
    return _same_type_as(estimates, values.copy())   # Stein's result needs p >= 3; all zeros: nothing to shrink
shrink_factor = max(0.0, 1.0 - (n_estimates - 2) * noise_variance / total_squared)
return _same_type_as(estimates, shrink_factor * values)   # a Series comes back as a Series with its index
```

**Synthetic data with a planted answer.** In the section 1 simulation the ideal factor is $0.2$; James-Stein estimates 0.154 from the data and cuts the mean squared error from 1.018 to 0.188. Next, a bigger check: 300 repeats of 50 items, in two worlds:

- **small effects everywhere**: every true value is drawn with spread 0.5 (James-Stein's ideal case);
- **5 big effects, 45 zeros**: 5 items have true value 4, the other 45 are exactly 0.

Each cell is the mean squared error per item, averaged over the 300 repeats. The third column, Tweedie, is section 5.

```python
def average_squared_errors(make_truth, n_simulations=300, n_items=50, seed=0):
    random_generator = np.random.default_rng(seed)
    errors = {"raw": [], "james_stein": [], "tweedie": []}
    for _ in range(n_simulations):
        truth = make_truth(random_generator, n_items)
        noisy_estimates = truth + random_generator.normal(size=n_items)    # noise variance 1, like z-scores
        errors["raw"].append(np.mean((noisy_estimates - truth) ** 2))
        errors["james_stein"].append(np.mean((shrinkage.james_stein_shrink(noisy_estimates) - truth) ** 2))
        errors["tweedie"].append(np.mean((shrinkage.tweedie_shrink(noisy_estimates) - truth) ** 2))
    return {method: round(float(np.mean(values)), 3) for method, values in errors.items()}

def small_effects(random_generator, n_items):
    return random_generator.normal(0, 0.5, size=n_items)       # every item has a small true effect

def sparse_effects(random_generator, n_items):
    truth = np.zeros(n_items)
    truth[:5] = 4.0                                             # 5 big real effects, 45 exact zeros
    return truth

pd.DataFrame({"small effects everywhere": average_squared_errors(small_effects),
              "5 big effects, 45 zeros": average_squared_errors(sparse_effects)}).T
```

**How to read the output.** The raw estimates always have mean squared error about 1: that's $\sigma^2$, the noise variance.

- **Small effects everywhere**: James-Stein gets 0.222. The best possible with one factor is the ideal $b$, whose error is $\frac{\tau^2\sigma^2}{\tau^2 + \sigma^2} = \frac{0.25}{1.25} = 0.2$, so James-Stein is close to the best a single factor can do.
- **5 big effects, 45 zeros**: James-Stein only gets 0.638, because it has to use one factor for everyone: the 5 big values make $\sum_j z_j^2$ large, so the factor stays near 1 and the 45 zeros are barely shrunk. Tweedie (0.359) does much better here, because it shrinks each value by a different amount.

**When it breaks / common mistakes.**

- **Different noise levels.** If one stock has 1,000 days of data and another 50, their estimates have different $\sigma^2$. Standardise first (divide each by its standard error), shrink, then multiply back.
- **Shrinking towards 0 when the items share a common mean.** If all 50 stocks went up, shrink towards the average instead: subtract the mean, shrink with $p - 3$ instead of $p - 2$ (one more degree of freedom used up by the mean), add the mean back.
- **Fewer than 3 items.** Stein's result needs $p \ge 3$; the library returns the estimates unchanged.

**Check your understanding (section 3)**

1. $p = 10$, $\sigma^2 = 1$, $\sum_j z_j^2 = 16$. What is the factor?
2. $p = 10$, $\sigma^2 = 1$, $\sum_j z_j^2 = 6$. What is the factor, and what does it say about the 10 items?
3. Why does James-Stein do badly on "5 big effects, 45 zeros"?

## 4. Empirical Bayes: learn the prior from the crowd

**The problem.** James-Stein multiplies every estimate by the same number. In the "5 big, 45 zeros" world we'd want to crush the 45 near 0 and leave the 5 near 4 alone. To do that we need the general rule behind section 2's formula.

**Prerequisites.** Sections 2 and 3; conditional probability.

**Building it up.**

1. **The prior.** The **prior** $g(\theta)$ is the distribution of true values across the items: how many items have a true value near 0, near 4, and so on. In section 2 we assumed $g$ is normal with variance $\tau^2$; in the sparse world $g$ puts 90% of its mass on 0 and 10% on 4.
2. **Bayes' rule.** Given an estimate $z$, the **posterior** $p(\theta \mid z)$ is the distribution of the true value among items that produced this $z$. Bayes' rule says
$$p(\theta \mid z) = \frac{\varphi_\sigma(z - \theta)\, g(\theta)}{f(z)},$$
where $\varphi_\sigma(z - \theta)$ is the normal density of the noise (how likely the estimate $z$ is if the truth is $\theta$) and $f(z)$ is the density of the estimates (the next section builds it).
3. **The posterior mean.** The best guess under squared error is the average of the posterior, $E[\theta \mid z]$. With a normal prior it equals section 2's $b\,z$. With another prior it is a curve, not a straight line.
4. **Empirical Bayes.** Ordinary Bayes needs $g$ chosen in advance. **Empirical Bayes** estimates what it needs about $g$ from the $p$ estimates themselves: with 50 items, the crowd of 50 estimates tells you what the prior looks like. James-Stein is empirical Bayes with a normal prior: the only thing it estimates is the spread, through $\sum_j z_j^2$.

**Nearest related concept.** The Marchenko-Pastur edge in lecture A1. Both judge one number (one eigenvalue there, one estimate here) by comparing it with what the whole crowd looks like under pure noise. They differ in what they output, because the MP edge makes a yes/no call (signal or noise) while empirical Bayes gives a shrunk value for each item.

**Check your understanding (section 4)**

1. In the sparse world, what is $g$?
2. Which quantity does James-Stein estimate from the data, and which does it assume?

## 5. Tweedie's formula and the kernel density estimate

**The problem.** We want $E[\theta \mid z]$ without assuming a shape for the prior $g$.

**Prerequisites.** Section 4; derivatives and the chain rule; the normal density $\varphi$ from lecture A3.

### 5.1 The density of the estimates $f(z)$

The estimate $z$ is a true value drawn from $g$ plus normal noise. Its density, called the **marginal density**, averages the noise density over all true values (the law of total probability):

$$f(z) = \int \varphi_\sigma(z - \theta)\, g(\theta)\, d\theta, \qquad \varphi_\sigma(u) = \frac{1}{\sigma\sqrt{2\pi}}\, e^{-u^2/(2\sigma^2)}.$$

$f(z)$ says how crowded each value of $z$ is. Unlike $g$, it describes things we observe: the histogram of the 50 estimates is a rough picture of $f$.

### 5.2 Deriving Tweedie's formula

1. Differentiate $\varphi_\sigma(z - \theta)$ with respect to $z$. The chain rule on $e^{-(z-\theta)^2/(2\sigma^2)}$ gives the exponent's derivative, $-(z - \theta)/\sigma^2$, times the same function:
$$\frac{d}{dz}\varphi_\sigma(z - \theta) = \frac{\theta - z}{\sigma^2}\,\varphi_\sigma(z - \theta).$$
2. Differentiate $f$ by differentiating inside the integral:
$$f'(z) = \int \frac{\theta - z}{\sigma^2}\,\varphi_\sigma(z - \theta)\, g(\theta)\, d\theta.$$
3. Divide both sides by $f(z)$. Inside the integral, $\varphi_\sigma(z - \theta)\,g(\theta)/f(z)$ is the posterior $p(\theta \mid z)$ from section 4:
$$\frac{f'(z)}{f(z)} = \frac{1}{\sigma^2}\int (\theta - z)\, p(\theta \mid z)\, d\theta = \frac{E[\theta \mid z] - z}{\sigma^2}.$$
The last step uses that the posterior integrates to 1, so $\int z\,p(\theta \mid z)\,d\theta = z$.
4. Multiply by $\sigma^2$, add $z$, and use $\frac{d}{dz}\log f(z) = f'(z)/f(z)$ (chain rule on the log):
$$E[\theta \mid z] = z + \sigma^2\,\frac{d}{dz}\log f(z).$$

This is **Tweedie's formula** (popularised by Efron). The prior $g$ has disappeared: the best guess needs only $f$, which we can estimate from the data.

- $E[\theta \mid z]$: the posterior mean, the best guess of the true value given estimate $z$.
- $z$: the raw estimate.
- $\sigma^2$: the noise variance (1 for z-scores; `tweedie_shrink` assumes 1).
- $\frac{d}{dz}\log f(z)$: the slope of the log-density, also called the **score**. Where $f$ falls away from a crowd centred on 0, the slope points back towards 0 and $z$ is pulled in. Where $z$ sits inside its own small cluster (the 5 values near 4), $f$ is roughly flat there and the pull is weak.

**Check with a normal prior.** If $g$ is normal with variance $\tau^2$, then $z$ is normal with variance $\tau^2 + \sigma^2$, so $\log f(z) = \text{const} - \frac{z^2}{2(\tau^2 + \sigma^2)}$. Its derivative is $-\frac{z}{\tau^2 + \sigma^2}$, and Tweedie gives $z - \frac{\sigma^2 z}{\tau^2 + \sigma^2} = \left(1 - \frac{\sigma^2}{\tau^2 + \sigma^2}\right)z$: exactly section 2's $b\,z$.

### 5.3 Estimating $f$: the kernel density estimate

A **kernel density estimate** (KDE) puts a small normal bell curve on every data point and averages them:

$$\hat f(z) = \frac{1}{p}\sum_{i=1}^{p} \frac{1}{h}\,\varphi\!\left(\frac{z - z_i}{h}\right).$$

- $\varphi$: the standard normal density (lecture A3).
- $h$: the **bandwidth**, the standard deviation of each bell curve. Small $h$ gives a spiky $\hat f$ that follows every point; large $h$ smooths everything into one bump.
- `scipy.stats.gaussian_kde` picks $h$ with **Scott's rule**: $h = \text{std}(z) \times p^{-1/5}$, with the `ddof=1` standard deviation.

Differentiating $\hat f$ the same way as in 5.2 step 1 gives a formula you can compute by hand:

$$\frac{d}{dz}\log \hat f(z) = \sum_{i=1}^{p} w_i\,\frac{z_i - z}{h^2}, \qquad w_i = \frac{\varphi\!\left((z - z_i)/h\right)}{\sum_{j}\varphi\!\left((z - z_j)/h\right)}.$$

The weights $w_i$ add up to 1 and are large for data points close to $z$. So Tweedie with a KDE moves $z$ towards a weighted average of its neighbours: $E[\theta \mid z] \approx z + \frac{\sigma^2}{h^2}\left(\sum_i w_i z_i - z\right)$.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $g(\theta)$ | prior | distribution of true values across items | unknown |
| $f(z)$ | marginal density | distribution of the estimates | estimated by a KDE |
| $\hat f$ | KDE | average of bell curves on the data | |
| $h$ | bandwidth | width of each bell curve | $0.803$ for the 3-point toy |
| $w_i$ | kernel weights | how close $z_i$ is to $z$, normalised | add up to 1 |
| $\frac{d}{dz}\log f$ | score | slope of the log-density | negative right of a crowd at 0 |
| $\sigma^2$ | noise variance | 1 for z-scores | 1 |

**Nearest related concept.** James-Stein (section 3). Both are empirical Bayes shrinkage towards 0, and both reduce to $b\,z$ for a normal prior. James-Stein estimates one number (the spread) and applies one factor; Tweedie estimates the whole density $f$ and gives each $z$ its own amount of shrinkage. The price: a density estimated from 50 points is noisy, especially in the tails.

### 5.4 Worked example by hand

Three estimates $(-1, 0, 1)$; shrink $z = 1$; $\sigma^2 = 1$.

1. With $h = 1$: distances $(z - z_i)/h = (2, 1, 0)$. Densities $\varphi(2) = 0.0540$, $\varphi(1) = 0.2420$, $\varphi(0) = 0.3989$; sum $0.6949$. Weights $w = (0.0777, 0.3482, 0.5741)$.
2. Score: $\sum_i w_i (z_i - z)/h^2 = 0.0777 \times (-2) + 0.3482 \times (-1) + 0.5741 \times 0 = -0.5036$.
3. Tweedie: $1 + 1 \times (-0.5036) = 0.4964$.
4. Scott's rule instead: $\text{std}(-1, 0, 1) = 1$ and $3^{-1/5} = 0.8027$, so $h = 0.8027$. Repeating steps 1 to 3 gives weights $(0.0298, 0.3058, 0.6644)$ and a shrunk value of $0.4329$. The narrower bell curves give the neighbour at 0 relatively more weight per unit distance, and the $1/h^2$ factor is bigger, so $z$ is pulled further.

```python
def tweedie_by_hand(data_points, z_value, bandwidth):
    kernel_values = stats.norm.pdf((z_value - data_points) / bandwidth)    # phi((z - z_i) / h)
    weights = kernel_values / kernel_values.sum()                         # w_i, add up to 1
    score = np.sum(weights * (data_points - z_value)) / bandwidth ** 2     # d/dz log f_hat(z)
    return z_value + 1.0 * score                                          # sigma^2 = 1

toy_points = np.array([-1.0, 0.0, 1.0])
scott_bandwidth = toy_points.std(ddof=1) * len(toy_points) ** (-1 / 5)
print(f"h = 1:      by hand {tweedie_by_hand(toy_points, 1.0, 1.0):.4f}")
print(f"h = {scott_bandwidth:.4f}: by hand {tweedie_by_hand(toy_points, 1.0, scott_bandwidth):.4f}"
      f" | scipy KDE bandwidth {np.sqrt(gaussian_kde(toy_points).covariance[0, 0]):.4f}")
print("library tweedie_shrink:", shrinkage.tweedie_shrink(toy_points).round(4))
```

The library agrees with the hand calculation using Scott's bandwidth. By symmetry, $-1$ is shrunk to $-0.4329$, and $0$ stays at 0.

**The code, line by line.** The body of `tweedie_shrink` computes the score on a grid instead of with the weights formula:

```python
density_estimate = gaussian_kde(values)                                  # f_hat, bandwidth by Scott's rule
grid = np.linspace(values.min() - 1.0, values.max() + 1.0, 512)          # 512 points covering the data plus a margin
density = np.maximum(density_estimate(grid), 1e-300)                     # floor so log never sees 0
score = np.gradient(np.log(density), grid)                               # numerical slope of log f_hat
shrunk = values + np.interp(values, grid, score)                         # z + score(z), sigma^2 = 1
shrunk = np.where(np.abs(shrunk) > np.abs(values), values, shrunk)       # safety 1: never move away from 0
shrunk = np.where(shrunk * values < 0, 0.0, shrunk)                      # safety 2: never cross 0, stop at 0
```

`np.gradient` takes differences between neighbouring grid points; `np.interp` reads the score at each $z$ by linear interpolation between grid points. The two safety rules are there because the KDE is unreliable where there is little data (the edges), and the formula can then push a value outwards or across 0.

**Synthetic data with a planted answer.** The sparse world: 45 true zeros and 5 true 4s, one draw of noise. The planted answer: values near 0 should end near 0, values near 4 should stay near 4.

```python
random_generator = np.random.default_rng(1)
sparse_truth = sparse_effects(random_generator, 50)
sparse_estimates = sparse_truth + random_generator.normal(size=50)

plt.figure(figsize=(6, 4))
plt.scatter(sparse_estimates, shrinkage.tweedie_shrink(sparse_estimates), label="Tweedie", s=20)
plt.scatter(sparse_estimates, shrinkage.james_stein_shrink(sparse_estimates), label="James-Stein", s=20, marker="x")
plt.plot([-3, 6], [-3, 6], color="k", lw=1, ls="--", label="no shrinkage")
plt.xlabel("raw estimate z"); plt.ylabel("shrunk estimate"); plt.legend()
plt.title("45 true zeros near 0, 5 true 4s near 4");
```

**How to read the plot.** James-Stein is a straight line through 0: everything is multiplied by the same factor. Tweedie is an S-shape: values near 0 (probably noise) are flattened almost to 0, while the cluster near 4 (probably real) is left nearly alone. That is why Tweedie's error in the sparse world of section 3 was 0.359 against James-Stein's 0.638. In the small-effects world James-Stein wins (0.222 against 0.361): when the prior really is normal, estimating one number beats estimating a whole density from 50 points.

**When it breaks / common mistakes.**

- **Few values.** With fewer than about 20 estimates $\hat f$ is a poor picture of $f$.
- **Reading the far tails.** A lone estimate far from the rest sits where $\hat f$ is built from its own bell curve alone; its shrinkage is set mostly by the bandwidth.
- **Estimates not on the z-score scale.** `tweedie_shrink` assumes $\sigma^2 = 1$. Divide by standard errors first.

**Check your understanding (section 5)**

1. In the formula $E[\theta \mid z] = z + \sigma^2 \frac{d}{dz}\log f(z)$, what is the sign of the correction for a $z$ just right of a single crowd centred on 0?
2. Why does Tweedie not need the prior $g$?
3. What happens to the KDE, and to the shrinkage, if $h$ is very large?

## 6. Real data: are any of the 50 stocks' average returns real?

Turn each stock's mean daily log return over the first 250 days into a t-statistic,

$$t_i = \frac{\bar r_i}{s_i/\sqrt{T}},$$

where $\bar r_i$ is the mean daily return of stock $i$, $s_i$ its `ddof=1` standard deviation, and $T = 250$ the number of days. If a stock has no edge, $t_i$ is approximately standard normal, so $\sigma^2 = 1$ and $p = 50$. Then shrink, and compare the training-half means with the test-half means.

```python
panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv")
stocks = panel.drop(columns="ALGO")       # ALGO is a basket of the other 50
returns = np.log(stocks).diff().dropna()
train_returns, test_returns = returns.iloc[:250], returns.iloc[250:]
print("days:", len(returns), "| train", len(train_returns), "| test", len(test_returns))

t_statistics = train_returns.mean() / train_returns.std() * np.sqrt(len(train_returns))
comparison = pd.DataFrame({"raw t-stat": t_statistics,
                           "James-Stein": shrinkage.james_stein_shrink(t_statistics),
                           "Tweedie": shrinkage.tweedie_shrink(t_statistics)})
print("sum of squared t-stats:", round(float((t_statistics ** 2).sum()), 1), "| (p - 2) * sigma^2 =", len(t_statistics) - 2)
print("correlation of train-half and test-half mean returns:", round(np.corrcoef(train_returns.mean(), test_returns.mean())[0, 1], 3))
comparison.sort_values("raw t-stat").iloc[[0, 1, 2, -3, -2, -1]].round(2)
```

**How to read the output, honestly.** The sum of the 50 squared t-statistics is 40.7, below the $(p - 2)\sigma^2 = 48$ that noise alone would give. The James-Stein factor is $1 - 48/40.7 < 0$, so the positive part sets it to 0 and **every t-statistic is shrunk to exactly 0**: the spread of these 50 means is no bigger than pure noise would produce, so there is no detectable difference in average return between the stocks. Tweedie leaves a few tail values partly standing (FARS at $-0.46$, ELLT at $0.56$), but those sit where its KDE is least reliable. The out-of-sample check agrees with James-Stein: the correlation between the train-half and test-half mean returns is $-0.05$, so the train-half means predict nothing. Don't build a portfolio on these raw means.

**Check your understanding (section 6)**

1. Why is $\sigma^2 = 1$ for a t-statistic of a stock with no edge?
2. A t-statistic of 2.08 (MDGI) looks significant at the 5% level. Why doesn't that survive here?

## 7. Covariance estimation error

**The problem.** A portfolio's risk depends on the **covariance matrix** $\Sigma$ of the assets' returns. With $N = 50$ stocks and $T = 250$ days, the sample covariance has to estimate $N(N+1)/2 = 1{,}275$ different numbers (50 variances and 1,225 covariances) from $N \times T = 12{,}500$ returns: fewer than 10 data points per number. Each entry is noisy, and the errors do not cancel when an optimiser combines them.

**Prerequisites.** Lecture A1 (eigenvalues, the Marchenko-Pastur edge).

**Building it up.**

1. **The sample covariance.** With $r_t$ the vector of $N$ returns on day $t$ and $\bar r$ the vector of means,
$$S = \frac{1}{T - 1}\sum_{t=1}^{T}(r_t - \bar r)(r_t - \bar r)^\top.$$
$S$ is $N \times N$; entry $(i, j)$ is the sample covariance of assets $i$ and $j$. Dividing each entry by $s_i s_j$ gives the **sample correlation matrix**.
2. **Eigenvalues as variances of portfolios.** Write the correlation matrix as $\sum_k \lambda_k v_k v_k^\top$, with eigenvalues $\lambda_k$ and eigenvectors $v_k$ (lecture A1). The portfolio with weights $v_k$ (on standardised returns) has variance $v_k^\top C v_k = \lambda_k$. So each eigenvalue is the variance of one particular portfolio.
3. **Noise spreads the eigenvalues.** If the assets are unrelated, every true eigenvalue is 1. The sample eigenvalues are not: the Marchenko-Pastur law of lecture A1 says they spread over $\left[(1 - \sqrt{q})^2,\ (1 + \sqrt{q})^2\right]$ with $q = N/T$ the **aspect ratio**. For $q = 50/250 = 0.2$ that is $[0.306, 2.094]$.
4. **The small ones are the dangerous ones.** An eigenvalue of 0.31 says "this portfolio has 31% of the variance of a single stock" when its true variance is 100%. An optimiser that minimises variance puts weight on exactly those portfolios.

```python
n_assets, n_days = 50, 250
unrelated_returns = np.random.default_rng(2).normal(size=(n_days, n_assets))   # true correlation = identity, all eigenvalues 1
noise_eigenvalues = np.linalg.eigvalsh(np.corrcoef(unrelated_returns.T))
aspect_ratio = n_assets / n_days
print(f"unrelated assets: sample eigenvalues from {noise_eigenvalues.min():.3f} to {noise_eigenvalues.max():.3f}"
      f" | MP range {(1 - np.sqrt(aspect_ratio)) ** 2:.3f} to {marchenko_pastur_edge(n_assets, n_days):.3f}")

real_eigenvalues = np.linalg.eigvalsh(train_returns.corr())
print(f"Algothon train half: eigenvalues from {real_eigenvalues.min():.3f} to {real_eigenvalues.max():.2f}"
      f" | above the MP edge: {(real_eigenvalues > marchenko_pastur_edge(n_assets, n_days)).sum()}")
```

**How to read the output.** For 50 unrelated assets the true eigenvalues are all 1, yet the sample ones run from 0.365 to 1.901, inside the Marchenko-Pastur range. On the real training half, 2 eigenvalues sit above the edge (the biggest is 10.07: the market-wide factor of lecture A1) and the other 48 are in the noise band, with the smallest at 0.259.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $\Sigma$ | true covariance | $N \times N$, unknown | |
| $S$ | sample covariance | estimate from $T$ days, `returns.cov()` | |
| $N$ | number of assets | columns | 50 |
| $T$ | number of days | rows | 250 (train half) |
| $q$ | aspect ratio | $N/T$ | 0.2 |
| $\lambda_k$ | eigenvalue $k$ | variance of eigen-portfolio $k$ | 0.26 to 10.07 (real) |
| $(1 + \sqrt q)^2$ | MP edge | largest eigenvalue pure noise gives | 2.094 |

**Check your understanding (section 7)**

1. How many distinct numbers does a $100 \times 100$ covariance matrix have?
2. With $N = 50$ and $T = 1{,}000$, what is the MP range?

## 8. Eigenvalue denoising (clipping at the MP edge)

**The problem.** The 48 noise eigenvalues of section 7 range from 0.26 up to somewhere below the edge at 2.09. We know they're noise, so their differences carry no information; only their total does.

**Prerequisites.** Section 7.

**The recipe** (Laloux et al., 1999), which `denoise_covariance` implements:

1. Turn $S$ into the correlation matrix $C$: divide entry $(i, j)$ by $s_i s_j$.
2. Eigen-decompose: $C = \sum_k \lambda_k v_k v_k^\top$.
3. Every $\lambda_k$ at or below the MP edge $(1 + \sqrt{N/T})^2$ is noise. Replace all the noise eigenvalues by their **average**. Their sum is unchanged, so the **trace** of $C$ (the sum of its diagonal, which is also the sum of its eigenvalues, $N$ for a correlation matrix) is unchanged.
4. Rebuild $\tilde C = \sum_k \tilde\lambda_k v_k v_k^\top$ with the cleaned eigenvalues $\tilde\lambda_k$. Its diagonal drifts a little from 1, so rescale it back to exactly 1.
5. Multiply the standard deviations back in: $\tilde\Sigma_{ij} = \tilde C_{ij}\, s_i s_j$.

The eigenvectors are kept. Only the noise eigenvalues change, so the portfolios that look safe only because of noise (small $\lambda$) get their variance raised to the average, and those that look risky only because of noise get it lowered.

**Nearest related concept.** James-Stein (section 3). Both shrink a set of noisy estimates towards a common value: James-Stein pulls means towards 0, clipping pulls noise eigenvalues all the way to their average. They differ in that clipping first sorts the eigenvalues into signal and noise with the MP edge, and leaves the signal ones untouched.

**Worked example by hand.** Two assets, 8 days of returns:

| day | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| asset A | 1 | 1 | 1 | 1 | $-1$ | $-1$ | $-1$ | $-1$ |
| asset B | 1 | 1 | 1 | $-1$ | $-1$ | $-1$ | $-1$ | 1 |

1. Both means are 0. Sum of squares 8 each, so both variances are $8/7 = 1.1429$. Sum of products $1 + 1 + 1 - 1 + 1 + 1 + 1 - 1 = 4$, so the covariance is $4/7 = 0.5714$ and the correlation is $0.5714/1.1429 = 0.5$.
2. For a $2 \times 2$ correlation matrix $\begin{bmatrix} 1 & r \\ r & 1 \end{bmatrix}$ the eigenvectors are $(1, 1)/\sqrt2$ and $(1, -1)/\sqrt2$ with eigenvalues $1 + r$ and $1 - r$ (multiply it out to check). Here: $1.5$ and $0.5$.
3. MP edge for $N = 2$, $T = 8$: $(1 + \sqrt{2/8})^2 = 1.5^2 = 2.25$. Both eigenvalues are below it: both are noise.
4. Average: $(1.5 + 0.5)/2 = 1$. Rebuilt correlation: $1 \cdot v_1 v_1^\top + 1 \cdot v_2 v_2^\top = I$, the identity.
5. Denoised covariance: $\begin{bmatrix} 1.1429 & 0 \\ 0 & 1.1429 \end{bmatrix}$. A correlation of 0.5 from 8 days is not distinguishable from noise, so it is removed.

```python
toy_returns = pd.DataFrame({"A": [1, 1, 1, 1, -1, -1, -1, -1],
                            "B": [1, 1, 1, -1, -1, -1, -1, 1]}, dtype=float)
print("sample covariance:\n", toy_returns.cov().round(4).to_numpy())
print("correlation eigenvalues:", np.linalg.eigvalsh(toy_returns.corr()).round(4), "| MP edge:", marchenko_pastur_edge(2, 8))
print("denoised covariance:\n", shrinkage.denoise_covariance(toy_returns).round(4).to_numpy())
```

**The code, line by line.** The body of `denoise_covariance`:

```python
sample_covariance = returns.cov().to_numpy()
stds = np.sqrt(np.diag(sample_covariance))                     # s_i
correlation = sample_covariance / np.outer(stds, stds)         # np.outer builds the N x N table of s_i * s_j
eigenvalues, eigenvectors = np.linalg.eigh(correlation)        # eigh: for symmetric matrices, eigenvalues ascending
edge = marchenko_pastur_edge(n_assets, n_days)                 # (1 + sqrt(N / T)) ** 2
is_noise = eigenvalues <= edge
cleaned_eigenvalues = eigenvalues.copy()
if is_noise.any():
    cleaned_eigenvalues[is_noise] = eigenvalues[is_noise].mean()          # same sum, so same trace
cleaned_correlation = (eigenvectors * cleaned_eigenvalues) @ eigenvectors.T   # V diag(lambda) V^T
diagonal_root = np.sqrt(np.diag(cleaned_correlation))
cleaned_correlation = cleaned_correlation / np.outer(diagonal_root, diagonal_root)   # diagonal back to exactly 1
cleaned_covariance = cleaned_correlation * np.outer(stds, stds)
```

`eigenvectors * cleaned_eigenvalues` multiplies column $k$ of the eigenvector matrix by $\tilde\lambda_k$, which is the same as multiplying by a diagonal matrix of eigenvalues, without building it.

**When it breaks.** The edge assumes the noise part has variance 1, so a weak real factor just below the edge gets flattened as if it were noise. And it removes estimation noise only: if correlations really change over time, a clean estimate of the past is still the past.

**Check your understanding (section 8)**

1. Why does replacing the noise eigenvalues by their average keep the trace?
2. In the 2-asset example, what would change with $T = 800$ days and the same correlation of 0.5?

## 9. Ledoit-Wolf: shrink the whole matrix towards a scaled identity

**The problem.** Clipping makes a hard signal/noise call at the edge. Ledoit and Wolf (2004) instead shrink every eigenvalue part of the way towards the average, by an amount estimated from the data, the same idea as James-Stein applied to a matrix.

**Prerequisites.** Sections 3 and 7.

**Building it up.**

1. **The target.** $\mu I$, where $I$ is the $N \times N$ identity matrix and $\mu = \text{trace}(S)/N$ is the average variance. It says "every asset has the average variance and no correlations". It has almost no estimation noise, because it is one number, but it is biased.
2. **The blend.** A weighted average of the sample covariance and the target:
$$\hat\Sigma_{\text{LW}} = (1 - \delta)\,S + \delta\,\mu I.$$
3. **What it does to eigenvalues.** $S$ and $\mu I$ have the same eigenvectors ($\mu I$ has every vector as an eigenvector, with eigenvalue $\mu$). So $\hat\Sigma_{\text{LW}}$ keeps the eigenvectors of $S$ and every eigenvalue becomes $(1 - \delta)\lambda_k + \delta\mu$: pulled a fraction $\delta$ of the way towards $\mu$.
4. **Choosing $\delta$.** Ledoit and Wolf pick the $\delta$ that minimises the expected squared distance to the true $\Sigma$, measured with the **Frobenius norm** $\|A\|^2 = \sum_{i,j} A_{ij}^2$. Their estimate is the ratio
$$\delta = \frac{\min(\bar b^2, d^2)}{d^2}, \qquad d^2 = \|S - \mu I\|^2, \qquad \bar b^2 = \frac{1}{T^2}\sum_{t=1}^{T}\left\|x_t x_t^\top - S\right\|^2,$$
where $x_t$ is day $t$'s demeaned return vector. $d^2$ is how far the sample is from the target; $\bar b^2$ estimates how noisy $S$ is (how much single days disagree with it, divided by $T$). Noisy $S$ relative to its distance from the target means a big $\delta$. (`sklearn` uses $S$ with divisor $T$, not $T - 1$, here.)

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $S$ | sample covariance | $N \times N$ | |
| $\mu$ | average variance | $\text{trace}(S)/N$ | |
| $I$ | identity matrix | 1 on the diagonal, 0 elsewhere | |
| $\delta$ | shrinkage intensity | weight on the target, `shrinkage_` | 0.105 (real train half) |
| $\hat\Sigma_{\text{LW}}$ | Ledoit-Wolf covariance | `covariance_` | |

**Nearest related concept.** James-Stein (section 3): both shrink towards a simple target by a data-chosen amount that grows with the noise. James-Stein's target is 0 and its intensity is $(p-2)\sigma^2/\sum z^2$; Ledoit-Wolf's target is $\mu I$ and its intensity is $\bar b^2/d^2$. Compared with clipping (section 8): clipping moves noise eigenvalues all the way to their average and leaves signal ones alone; Ledoit-Wolf moves all of them a fraction $\delta$ towards $\mu$.

**Worked example by hand.** $S = \begin{bmatrix} 4 & 1 \\ 1 & 2 \end{bmatrix}$, $\delta = 0.25$.

1. $\mu = (4 + 2)/2 = 3$.
2. $0.75\,S = \begin{bmatrix} 3 & 0.75 \\ 0.75 & 1.5 \end{bmatrix}$ and $0.25 \times 3\,I = \begin{bmatrix} 0.75 & 0 \\ 0 & 0.75 \end{bmatrix}$. Sum: $\begin{bmatrix} 3.75 & 0.75 \\ 0.75 & 2.25 \end{bmatrix}$.
3. Eigenvalues of $S$: $3 \pm \sqrt{2} = 4.414$ and $1.586$. After shrinkage: $0.75 \times 4.414 + 0.75 = 4.061$ and $0.75 \times 1.586 + 0.75 = 1.939$. The small one went up, the big one down.

```python
toy_covariance = np.array([[4.0, 1.0], [1.0, 2.0]])
average_variance = np.trace(toy_covariance) / 2                           # mu
toy_ledoit_wolf = 0.75 * toy_covariance + 0.25 * average_variance * np.eye(2)
print("by hand:\n", toy_ledoit_wolf, "\neigenvalues before", np.linalg.eigvalsh(toy_covariance).round(3),
      "after", np.linalg.eigvalsh(toy_ledoit_wolf).round(3))

# The real training half: recompute sklearn's delta from the formula above, then rebuild its matrix.
fitted = LedoitWolf().fit(train_returns)
demeaned = (train_returns - train_returns.mean()).to_numpy()            # x_t, one row per day
n_train_days = len(demeaned)
sample_covariance_biased = demeaned.T @ demeaned / n_train_days          # S with divisor T, as sklearn uses
target_level = np.trace(sample_covariance_biased) / n_assets             # mu
distance_squared = np.sum((sample_covariance_biased - target_level * np.eye(n_assets)) ** 2)   # d^2
noise_squared = sum(np.sum((np.outer(day, day) - sample_covariance_biased) ** 2) for day in demeaned) / n_train_days ** 2   # b^2
delta_by_formula = min(noise_squared, distance_squared) / distance_squared
rebuilt = (1 - delta_by_formula) * sample_covariance_biased + delta_by_formula * target_level * np.eye(n_assets)
print(f"\nreal train half: delta by formula {delta_by_formula:.4f} | sklearn shrinkage_ {fitted.shrinkage_:.4f}"
      f" | biggest difference from covariance_ {np.abs(rebuilt - fitted.covariance_).max():.1e}")
```

**How to read the output.** The formula reproduces `sklearn`'s $\delta = 0.105$ on the real training half, and the rebuilt matrix matches `covariance_` to rounding error. So Ledoit-Wolf moves each eigenvalue about 10% of the way towards the average variance.

**When it breaks.** The target $\mu I$ says "no correlations". On a panel with a strong market factor (the eigenvalue of 10.07 in section 7), it pulls the real factor down too. Other targets exist (a constant-correlation matrix, a one-factor model) for that case.

**Check your understanding (section 9)**

1. What is $\hat\Sigma_{\text{LW}}$ when $\delta = 0$, and when $\delta = 1$?
2. Why does Ledoit-Wolf keep the eigenvectors of $S$?

## 10. The minimum-variance portfolio, derived with a Lagrange multiplier

**The problem.** We want one test of covariance quality that matters for trading. The **minimum-variance portfolio** uses nothing but the covariance matrix, and it is very sensitive to the small eigenvalues, so it is a clean test.

**Prerequisites.** Section 7; partial derivatives; matrix inverse.

**Setting it up.**

- $w$: the vector of $N$ portfolio weights, the fraction of capital in each asset. A negative weight is a short position.
- **Portfolio variance**: the portfolio's daily return is $w^\top r_t$, and its variance is $w^\top \Sigma\, w = \sum_{i,j} w_i w_j \Sigma_{ij}$.
- **Constraint**: fully invested, the weights add up to 1: $\mathbf{1}^\top w = 1$, where $\mathbf{1}$ is a vector of $N$ ones.

The problem is: minimise $w^\top \Sigma\, w$ subject to $\mathbf{1}^\top w = 1$.

**The Lagrange multiplier.** To minimise a function subject to an equality constraint, add the constraint times a new unknown number $\eta$ (eta, the **Lagrange multiplier**) and set all partial derivatives to zero. At the constrained minimum, the slope of the objective must point in the same direction as the slope of the constraint, otherwise you could move along the constraint and lower the objective; $\eta$ is the ratio between the two slopes. The **Lagrangian** is

$$L(w, \eta) = w^\top \Sigma\, w - \eta\,(\mathbf{1}^\top w - 1).$$

**Step 1: derivative with respect to $w$.** The derivative of $w^\top \Sigma\, w$ with respect to the vector $w$ is $2\Sigma w$ (for symmetric $\Sigma$: each $w_i$ appears in row $i$ and column $i$, giving $\Sigma w + \Sigma^\top w$). The derivative of $\eta\,\mathbf{1}^\top w$ is $\eta\mathbf{1}$. Set the total to zero:

$$2\Sigma w - \eta\mathbf{1} = 0.$$

**Step 2: solve for $w$.** Add $\eta\mathbf{1}$ to both sides, multiply on the left by $\Sigma^{-1}$, divide by 2:

$$w = \frac{\eta}{2}\,\Sigma^{-1}\mathbf{1}.$$

**Step 3: use the constraint to find $\eta$.** The derivative with respect to $\eta$ gives back the constraint $\mathbf{1}^\top w = 1$. Substitute step 2:

$$\mathbf{1}^\top w = \frac{\eta}{2}\,\mathbf{1}^\top\Sigma^{-1}\mathbf{1} = 1 \quad\Longrightarrow\quad \frac{\eta}{2} = \frac{1}{\mathbf{1}^\top\Sigma^{-1}\mathbf{1}}.$$

**Step 4: substitute back** into step 2:

$$w = \frac{\Sigma^{-1}\mathbf{1}}{\mathbf{1}^\top\Sigma^{-1}\mathbf{1}}.$$

The top is a vector; the bottom is a number, the sum of the entries of the top, so the weights add up to 1. The minimum variance itself is $w^\top\Sigma w = 1/(\mathbf{1}^\top\Sigma^{-1}\mathbf{1})$ (substitute $w$ and cancel one $\Sigma^{-1}\Sigma$).

**Why noise in small eigenvalues wrecks it.** $\Sigma^{-1}$ has the same eigenvectors as $\Sigma$ and eigenvalues $1/\lambda_k$. A noise eigenvalue of 0.26 becomes 3.8 in the inverse, so the weights lean hardest on the portfolios whose variance was underestimated the most.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $w$ | weights | fraction of capital per asset, sum 1 | biggest 0.18 to 0.32 (real) |
| $\Sigma$ | covariance | $N \times N$, estimated | sample, clipped or LW |
| $\Sigma^{-1}$ | inverse covariance | $\Sigma^{-1}\Sigma = I$ | |
| $\mathbf{1}$ | ones vector | $N$ ones | |
| $\eta$ | Lagrange multiplier | enforces $\mathbf{1}^\top w = 1$ | $2/(\mathbf{1}^\top\Sigma^{-1}\mathbf{1})$ |
| $w^\top\Sigma w$ | portfolio variance | predicted risk | |

**Nearest related concept.** OLS regression (lecture 03) also minimises a quadratic, $\|y - X\beta\|^2$, by setting a derivative to zero, giving $\beta = (X^\top X)^{-1}X^\top y$. Both solutions contain a matrix inverse, so both blow up when that matrix has tiny eigenvalues (in OLS that is collinear regressors). The difference: OLS has no constraint, so it needs no multiplier.

**Worked example by hand.** $\Sigma = \begin{bmatrix} 4 & 1 \\ 1 & 2 \end{bmatrix}$ (daily variances in $\%^2$).

1. Inverse of a $2 \times 2$ matrix $\begin{bmatrix} a & b \\ c & d \end{bmatrix}$ is $\frac{1}{ad - bc}\begin{bmatrix} d & -b \\ -c & a \end{bmatrix}$. Here $ad - bc = 8 - 1 = 7$, so $\Sigma^{-1} = \frac17\begin{bmatrix} 2 & -1 \\ -1 & 4 \end{bmatrix}$.
2. $\Sigma^{-1}\mathbf{1}$ = row sums $= \frac17(1, 3)$.
3. $\mathbf{1}^\top\Sigma^{-1}\mathbf{1} = \frac{1 + 3}{7} = \frac47$.
4. $w = \frac{(1, 3)/7}{4/7} = (0.25, 0.75)$: most of the money in the less volatile asset.
5. Variance: $1/(4/7) = 1.75$, below both assets' own variances (4 and 2), because combining them diversifies.

```python
def minimum_variance_weights(covariance):
    inverse_times_ones = np.linalg.solve(covariance, np.ones(len(covariance)))   # Sigma^-1 @ 1 without forming the inverse
    return inverse_times_ones / inverse_times_ones.sum()                         # divide by 1^T Sigma^-1 1 so the weights add up to 1

toy_weights = minimum_variance_weights(toy_covariance)
print("weights:", toy_weights, "| variance:", toy_weights @ toy_covariance @ toy_weights)
```

`np.linalg.solve(covariance, ones)` finds the vector $x$ with $\Sigma x = \mathbf{1}$, which is $\Sigma^{-1}\mathbf{1}$, without computing the whole inverse (faster and numerically more accurate).

**Check your understanding (section 10)**

1. What are the minimum-variance weights when $\Sigma$ is diagonal with variances 1 and 4?
2. Why does the formula need $\Sigma$ to be invertible, and when is a sample covariance not invertible?
3. Why is $\eta/2$ equal to the minimum variance?

## 11. Real data: minimum-variance portfolios on the Algothon panel

Fit each covariance on the first 250 days, build the minimum-variance weights, then measure the realised daily volatility of those fixed weights on the last 249 days. "Predicted" is $\sqrt{w^\top \hat\Sigma w}$ from the training covariance. Equal weights ($1/50$ each, no model) is the baseline.

```python
covariances = {
    "sample covariance": train_returns.cov().to_numpy(),
    "denoised (MP clipping)": shrinkage.denoise_covariance(train_returns).to_numpy(),
    "Ledoit-Wolf (sklearn)": LedoitWolf().fit(train_returns).covariance_,
}
rows = []
for label, covariance in covariances.items():
    weights = minimum_variance_weights(covariance)
    rows.append({"covariance": label,
                 "predicted daily vol %": round(100 * np.sqrt(weights @ covariance @ weights), 3),
                 "realised test daily vol %": round(100 * (test_returns.to_numpy() @ weights).std(), 3),
                 "biggest weight": round(np.abs(weights).max(), 3)})
rows.append({"covariance": "equal weights (no model)", "predicted daily vol %": np.nan,
             "realised test daily vol %": round(100 * test_returns.mean(axis=1).std(), 3), "biggest weight": 0.02})
pd.DataFrame(rows)
```

**How to read the output.**

- The sample covariance *predicts* the lowest volatility, 0.695% a day (it has been fitted to the training noise), but realises 0.923% out of sample, the worst of the three models. Its biggest weight is 0.317: almost a third of the capital in one stock.
- Denoising realises 0.847%, the lowest here, with a biggest weight of 0.232. Ledoit-Wolf realises 0.885% with the most spread-out weights (biggest 0.176).
- All three beat equal weights (1.00%).
- Every model's realised volatility is above its prediction. Part of that is the optimiser exploiting training noise, part is that the test period is simply different.

This is one train/test split on one panel, so read the ranking of denoised against Ledoit-Wolf as "both help", not "denoised is better".

**Common mistakes (whole lecture).**

- **Shrinking estimates with different noise levels together.** Standardise first.
- **Shrinking a handful of numbers.** James-Stein needs $p \ge 3$; Tweedie's KDE needs a few dozen.
- **Reading Tweedie's extreme tails.** The KDE has almost no data there.
- **Treating a denoised matrix as the truth.** It removes estimation noise, not changes in the market.
- **Judging a covariance by its in-sample prediction.** The sample covariance always looks best in sample; compare out of sample.

**Check your understanding (section 11)**

1. Why is the sample covariance's predicted volatility the lowest of the three?
2. What does a biggest weight of 0.317 suggest about the sample-covariance portfolio?

**Further reading.** Fitting the Marchenko-Pastur noise variance to the eigenvalue histogram instead of assuming 1 (López de Prado, *Machine Learning for Asset Managers*, ch. 2); Ledoit and Wolf (2004); Efron, *Large-Scale Inference* (2010) for Tweedie and empirical Bayes; optimal singular-value shrinkage of a coefficient matrix (Gavish and Donoho).

## Summary

- Noisy estimates are more spread out than the truth: $\text{Var}(z) = \tau^2 + \sigma^2$. The best single factor is $b = \tau^2/(\tau^2 + \sigma^2)$.
- James-Stein estimates that factor from the data: $\max\!\left(0, 1 - (p - 2)\sigma^2/\sum_j z_j^2\right)$. For $p \ge 3$ it beats the raw estimates on average, whatever the truth.
- Empirical Bayes learns the prior from the crowd of estimates. Tweedie's formula $E[\theta \mid z] = z + \sigma^2\frac{d}{dz}\log f(z)$ needs only the density of the estimates, which a KDE supplies, and shrinks each value by its own amount.
- On the 50 Algothon stocks the t-statistics are no more spread out than noise (sum of squares 40.7 against 48), so James-Stein shrinks every one to 0, and train-half means don't predict test-half means (correlation $-0.05$).
- A sample covariance with $N/T = 0.2$ has noise eigenvalues spread over $[0.31, 2.09]$; the small ones belong to portfolios that look safe only because of noise.
- Clipping replaces the noise eigenvalues by their average; Ledoit-Wolf pulls every eigenvalue a fraction $\delta$ (0.105 here) towards the average variance.
- The minimum-variance portfolio $w = \Sigma^{-1}\mathbf{1}/(\mathbf{1}^\top\Sigma^{-1}\mathbf{1})$ comes from one Lagrange multiplier. Out of sample: sample 0.923%, clipped 0.847%, Ledoit-Wolf 0.885%, equal weights 1.00% daily volatility.

## Answers

**Start here.** (1) The squares average $(9 + 9 + 1 + 1)/4 = 5$, so the factor is $1 - 1/5 = 0.8$ and the shrunk estimates are $+2.4, -2.4, +0.8, -0.8$. (2) $1 - 1/0.8$ is negative, so the factor is 0. The estimates are less spread out than noise alone would make them, so there is no evidence that the items differ. (3) It was ranked first partly because its noise was positive last year. This year's noise is a fresh draw that is as likely to be negative, so its result is expected to fall back towards its true value. (4) No, the order stays the same. It changes the sizes, so it changes how big a position you take and whether the expected gain is bigger than the cost.

**Section 2.** (1) $b = 0.5/(0.5 + 1.5) = 0.25$. (2) The noise is independent of the true value and has mean 0, so $E[\theta\varepsilon] = E[\theta]\,E[\varepsilon] = 0$. (3) Replace every estimate by 0; the formula gives $\tau^2 = 0$, so $b = 0$.

**Section 3.** (1) $1 - 8/16 = 0.5$. (2) $1 - 8/6 < 0$, clipped to 0: the 10 estimates are less spread out than noise alone, so there is no evidence any item differs from 0. (3) One factor for everyone: the 5 big values make $\sum_j z_j^2$ large, the factor stays near 1, and the 45 zeros keep most of their noise.

**Section 4.** (1) 90% of the mass at $\theta = 0$ and 10% at $\theta = 4$. (2) It estimates the spread $\tau^2 + \sigma^2$ (through $\sum_j z_j^2$) and assumes the prior is normal with mean 0.

**Section 5.** (1) Negative: right of the crowd $f$ is falling, so the slope of $\log f$ is negative and $z$ moves towards 0. (2) Step 3 of the derivation turns the integral against $g$ into $f'(z)/f(z)$, and $f$ is the density of the observed estimates, which a KDE estimates directly. (3) $\hat f$ becomes one wide bump close to a normal density, the score becomes close to a straight line, and Tweedie behaves like a single shrinkage factor (James-Stein-like); the $1/h^2$ factor also makes the pull weak.

**Section 6.** (1) With no edge the true mean is 0, and a t-statistic is an estimate divided by its standard error, so it is approximately standard normal: variance 1. (2) It is the biggest of 50; among 50 noise t-statistics you expect about 2 or 3 beyond $\pm 1.96$. The crowd is no more spread than noise, so this one is most likely a noise winner (and its test-half mean does not follow).

**Section 7.** (1) $100 \times 101/2 = 5{,}050$. (2) $q = 0.05$, $\sqrt q = 0.2236$: from $(1 - 0.2236)^2 = 0.603$ to $(1 + 0.2236)^2 = 1.497$.

**Section 8.** (1) The trace is the sum of the eigenvalues; replacing $m$ numbers by their average keeps their sum. (2) The edge becomes $(1 + \sqrt{2/800})^2 = 1.10$; the eigenvalue $1.5$ is above it and is kept, so the correlation of 0.5 survives. Only $0.5$ is noise, and it is the only noise eigenvalue, so its average is itself: nothing changes.

**Section 9.** (1) $\delta = 0$: the sample covariance $S$. $\delta = 1$: the target $\mu I$, every asset with the average variance and no correlation. (2) The target $\mu I$ has every vector as an eigenvector, so adding it to $S$ only shifts $S$'s eigenvalues and leaves its eigenvectors alone.

**Section 10.** (1) $\Sigma^{-1}\mathbf{1} = (1, 0.25)$, sum 1.25, so $w = (0.8, 0.2)$. (2) The formula uses $\Sigma^{-1}$; a sample covariance is singular (an eigenvalue of 0) whenever $T \le N$, because $T$ demeaned return vectors span at most $T - 1$ directions. (3) From step 3, $\eta/2 = 1/(\mathbf{1}^\top\Sigma^{-1}\mathbf{1})$, which is the minimum variance found in step 4.

**Section 11.** (1) The weights were chosen to minimise variance measured by that same matrix, including its noise, so the in-sample number is biased downwards (the same selection bias as lecture A3). (2) The optimiser found a direction that looked safe, built on one stock; that is typical of exploiting a too-small noise eigenvalue, and it did not hold up out of sample.

Next: lecture A5, Kalman hedge ratio.