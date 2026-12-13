# 02c · Diagnostics and multiple testing

Lectures 02a and 02b gave the yes/no tests for stationarity and cointegration. This lecture adds four diagnostics that look at a series from other angles (how fast typical moves grow, whether multi-step moves add up like a random walk's, whether returns are autocorrelated, whether they are normal), then deals with the biggest trap in the whole subject: running hundreds of tests and believing the ones that pass. It ends by putting everything together into a battery, a pair screen and a step-by-step check of whether a spread is worth a backtest.

The lecture opens with its two main ideas in small numbers (**Start here**). Sections 1 to 6 then build each tool properly.

## What you'll be able to do after this lecture

- Tell a bouncing series from a trending one by comparing 1-row moves with 2-row moves, by hand.
- Say how many passes to expect from luck alone when many series are tested.
- Estimate the Hurst exponent as a log-log slope, and spot the "times 2" bug.
- Derive the variance ratio from autocorrelations, compute it by hand, and explain why the heteroskedasticity-robust z-score is needed.
- Compute sample autocorrelations and the Ljung-Box $Q$ by hand, and skew, kurtosis and Jarque-Bera from moments.
- Explain why 5% of true nulls pass any 5% test, and apply Benjamini-Hochberg by hand and in code.
- Run `run_test_battery` and `find_cointegrated_pairs`, and work through the "is my spread tradeable?" flow on real data.

## What you need first

- Lecture 02a: p-values, type I errors, stationarity, ADF and KPSS. In particular: the p-value of a true null is uniform between 0 and 1.
- Lecture 02b: cointegration and the Engle-Granger test.
- Lecture 03's distinction between price changes and log returns is restated here where needed.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera

from systematic import data, orderbook
from systematic import stats_tests as st
from systematic.ou import half_life

%matplotlib inline

walk = data.random_walk(1000, seed=1)                     # no mean reversion
ou_spread = data.ou_process(1000, half_life=20, seed=1)   # AR(1), half-life 20

book_path = data.SAMPLE_DIR / "prosperity_basket_day.csv"
products = ["PICNIC_BASKET1", "CROISSANTS", "JAMS", "DJEMBES"]
mids = pd.DataFrame({product: orderbook.mid_price(data.load_order_book(book_path, product)) for product in products})
premium = mids["PICNIC_BASKET1"] - (6 * mids["CROISSANTS"] + 3 * mids["JAMS"] + 1 * mids["DJEMBES"])

panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv")
```

## Start here: bouncing, running or neither, and the trap of testing many series

Two ideas carry this whole lecture, and both fit in small numbers.

**Prerequisites:** subtracting, squaring and averaging. Idea 2 uses the 5% threshold of lecture 02a.

### Idea 1: compare 1-row moves with 2-row moves

**The problem.** A spread trader wants a series whose moves tend to be undone. A trend follower wants one whose moves tend to continue. A random walk does neither. One comparison tells the three apart.

Here are three made-up series of 10 values. In all three, every move from one row to the next is $+2$ or $-2$.

| name | values | how the moves are arranged |
|---|---|---|
| bouncing | 10, 12, 10, 12, 10, 12, 10, 12, 10, 12 | every move is undone by the next one |
| neither | 10, 12, 14, 12, 10, 12, 10, 8, 10, 12 | the next move goes the same way half of the time |
| running | 10, 12, 14, 16, 14, 12, 10, 12, 14, 16 | moves come in runs of three |

A **1-row move** is a value minus the value one row earlier. A **2-row move** is a value minus the value two rows earlier.

- The 1-row moves have size 2 in all three series, so their square is always 4.
- Bouncing: every 2-row move is 0, because each move cancels the one before.
- Neither: the 2-row moves are $4, 0, -4, 0, 0, -4, 0, 4$. Their squares average $64 / 8 = 8$.
- Running: the 2-row moves are $4, 4, 0, -4, -4, 0, 4, 4$. Their squares average $96 / 8 = 12$.

Now divide by what you would get if each move had nothing to do with the one before. Two moves of size 2 either add up to a 2-row move of size 4 (same direction, square 16) or cancel to 0 (opposite directions). If each is equally likely, the average squared 2-row move is 8, which is 2 times the squared 1-row move. So the comparison is

$$
\text{ratio} = \frac{\text{average squared 2-row move}}{2 \times \text{average squared 1-row move}}
$$

| series | average squared 2-row move | ratio | what it means |
|---|---|---|---|
| bouncing | 0 | $0 / 8 = 0$ | moves are undone: **mean-reverting** |
| neither | 8 | $8 / 8 = 1$ | moves are unrelated: a **random walk** |
| running | 12 | $12 / 8 = 1.5$ | moves continue: **trending** |

Below 1 is what a spread trader is looking for. Sections 1 to 3 are three careful versions of this one comparison: the Hurst exponent measures how the size of a move grows as you look over more rows, the variance ratio is this ratio with a proper test attached, and Ljung-Box asks directly whether a move is related to the moves before it.

### Idea 2: test enough series and some pass by luck

**The problem.** A test "at the 5% level" is built so that, when nothing is going on, it still says "pass" 5 times in 100 (lecture 02a). That is fine for one test. It is a trap when you test many series and only look at the ones that pass.

- Test 20 series where nothing is going on: you expect $20 \times 0.05 = 1$ pass.
- The chance of at least one pass among the 20 is $1 - 0.95^{20} = 0.64$.
- Test 200: you expect 10 passes. Ten series now "look mean-reverting", and none of them is.

A pair screen does this at scale: 50 stocks make 1,225 pairs, so about 61 pairs pass a 5% test with no real relationship anywhere. Section 5 gives the correction (Benjamini-Hochberg), and section 6 uses it in the pair screen.

**Nearest related concept:** the p-value of lecture 02a. The similarity: both ask whether luck alone could have produced what you see. The difference: a p-value answers that for one test you decided on in advance. As soon as you run many tests and keep the best, the same p-value overstates the evidence, and the count of tests has to enter the answer.

The code below computes the ratio for the three series, then runs a stationarity test on 200 random walks.

```python
three_series = pd.DataFrame({
    "bouncing": [10.0, 12, 10, 12, 10, 12, 10, 12, 10, 12],
    "neither": [10.0, 12, 14, 12, 10, 12, 10, 8, 10, 12],
    "running": [10.0, 12, 14, 16, 14, 12, 10, 12, 14, 16],
})
one_row_moves = three_series.diff()       # value minus the value one row earlier
two_row_moves = three_series.diff(2)      # value minus the value two rows earlier
ratio_table = pd.DataFrame({
    "average squared 1-row move": (one_row_moves ** 2).mean(),
    "average squared 2-row move": (two_row_moves ** 2).mean(),
})
ratio_table["ratio"] = ratio_table["average squared 2-row move"] / (2 * ratio_table["average squared 1-row move"])
display(ratio_table)

three_series.plot(subplots=True, layout=(1, 3), figsize=(11, 2.6), marker="o", sharey=True, legend=False,
                  title=[f"{name}: ratio {ratio_table.loc[name, 'ratio']:.1f}" for name in three_series.columns]);
```

```python
# 200 random walks: series with no pull back to any level, by construction.
adf_p_values = pd.Series([st.adf_test(data.random_walk(300, seed=seed))["p_value"] for seed in range(200)])
passes = int((adf_p_values < 0.05).sum())
print(f"random walks that 'pass' a stationarity test at the 5% level: {passes} of 200 (expected from luck alone: 10)")

adf_p_values.plot.hist(bins=np.linspace(0, 1, 21), figsize=(8, 2.8), edgecolor="white", title="p-values of 200 random walks")
plt.axvline(0.05, color="tab:red", ls="--", lw=1); plt.xlabel("ADF p-value");
```

**The code, line by line.**

- `.diff()` subtracts the previous row from each row, and `.diff(2)` subtracts the row two back. On a DataFrame they work on every column at once.
- Squaring the moves and calling `.mean()` gives the average squared move, one result per series.
- `st.adf_test(...)["p_value"]` runs the ADF stationarity test of lecture 02a on one series and returns its p-value. The list comprehension does that for 200 different random walks.
- `(adf_p_values < 0.05).sum()` counts how many of the 200 p-values are below 5%.

**How to read the output.** The table repeats the by-hand ratios: 0, 1 and 1.5. In the second output, 12 of the 200 random walks pass the test, close to the 10 that luck alone predicts. In the histogram each bar is 0.05 wide, and the 12 are the first bar, to the left of the dashed line. Each of those 12 would look like a tradeable mean-reverting series if you saw it without the other 188.

**When it breaks / common mistakes.**

- **Reading the ratio off a short series.** Ten values are enough for an example, not for a decision. Section 2 attaches a test that says whether a ratio is far enough from 1 to mean anything.
- **Forgetting the average move.** The ratio here does not remove the series' average move first. A series that climbs steadily gets a high ratio from the climb alone. Section 2's version removes it.
- **Counting only the tests you report.** Every series you looked at counts, including the ones you dropped.

### Check your understanding (start here)

- Q0.1. Compute the ratio for the series 5, 8, 5, 8, 5. Is it bouncing, running or neither?
- Q0.2. Compute the ratio for 10, 12, 14, 16, 18. What does the result mean?
- Q0.3. You test 60 pairs at the 5% level and 4 pass. How many passes would you expect if no pair had any real relationship, and what does that say about the 4?
- Q0.4. Why is the average squared 2-row move of a random walk 2 times the average squared 1-row move?

## 1. The Hurst exponent

**The problem.** ADF answers yes or no, and on the Prosperity premium it says "no evidence" ($p \approx 0.72$, lecture 02a). A descriptive number for "how mean-reverting does this look" helps when the test has low power, and the Hurst exponent is that number: a value below 0.5 looks mean-reverting, 0.5 is a random walk, and above 0.5 is trending.

**Prerequisites.** Lecture 02a section 2 (random walk variance $t\,\sigma_\varepsilon^2$).

### Step 1: how far a random walk moves in $\tau$ steps

For a random walk, the move over $\tau$ steps is a sum of $\tau$ independent shocks:

$$y_{t+\tau} - y_t = \varepsilon_{t+1} + \dots + \varepsilon_{t+\tau}, \qquad \operatorname{Var}(y_{t+\tau} - y_t) = \tau\,\sigma_\varepsilon^2$$

Taking the square root, the typical size of a $\tau$-step move, its standard deviation, is $\sigma_\varepsilon\,\tau^{1/2}$, so moves grow like the square root of the horizon.

### Step 2: generalise the exponent

Replace the $1/2$ by a free exponent $H$:

$$\operatorname{std}(y_{t+\tau} - y_t) = C\,\tau^{H}$$

- $\tau$ (tau) is the lag in steps.
- $H$ is the **Hurst exponent**. At $H = 0.5$ the series is a random walk. When $H < 0.5$, moves grow slower than a random walk's, because the series keeps being pulled back. When $H > 0.5$, moves grow faster, because they tend to continue in the same direction.
- $C$ is a constant: the typical one-step move.

### Step 3: estimate $H$ as a slope

Take logs of both sides (the log turns a power into a product and a product into a sum):

$$\ln \operatorname{std}(y_{t+\tau} - y_t) = \ln C + H \ln \tau$$

That is a straight line in $\ln\tau$ with slope $H$. So for each lag $\tau = 2, \dots, \tau_{\max}$ you compute the standard deviation of all $\tau$-step moves, then fit a line through the points $(\ln\tau, \ln \operatorname{std})$.

### Worked example by hand

Suppose the typical moves at lags 2, 4 and 8 are 1.414, 2.000 and 2.828. Use base-2 logs (the slope is the same in any base, since changing base divides both axes by the same factor): $\log_2$ of the lags is 1, 2, 3 and $\log_2$ of the moves is 0.5, 1.0, 1.5. Each step of 1 on the horizontal axis adds 0.5 on the vertical, so $H = 0.5$: a random walk.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $\tau$ | lag | horizon of the move | 2 to `max_lag` $= 50$ |
| $C$ | scale | typical 1-step move | |
| $H$ | Hurst exponent | slope of log std against log lag | 0.53 random walk, 0.47 premium |

**Nearest relative: the variance ratio (next section).** Similarity: both compare how moves grow with the horizon against the random walk's $\tau^{1/2}$. Difference: Hurst fits one slope over many lags and has no p-value; the variance ratio looks at one horizon $q$ and has a proper test statistic.

```python
example_lags = np.array([2, 4, 8])
example_moves = np.array([1.414, 2.000, 2.828])
print(f"slope by hand: {np.polyfit(np.log(example_lags), np.log(example_moves), deg=1)[0]:.3f}")

figure, chart = plt.subplots(figsize=(7, 4))
for name, series in [("random walk", walk), ("OU spread", ou_spread)]:
    result = st.hurst_exponent(series)
    chart.loglog(result["lags"], result["typical_move"], "o-", ms=3, label=f"{name}: H = {result['hurst']:.2f}")
chart.set_xlabel("lag (steps)")
chart.set_ylabel("std of the move over that lag")
chart.legend()
chart.set_title("Hurst: slope of the log-log line");
```

**The code.** The body of `hurst_exponent` is three lines after the input checks:

```python
lags = np.arange(2, largest_lag + 1)
typical_move = np.array([np.std(levels[lag:] - levels[:-lag]) for lag in lags])
hurst, _log_c = np.polyfit(np.log(lags), np.log(typical_move), deg=1)
```

- `levels[lag:] - levels[:-lag]` is every overlapping $\tau$-step move.
- `np.polyfit(..., deg=1)` returns slope and intercept; the slope is $H$, the intercept $\ln C$.
- `largest_lag` is `max_lag` capped at half the series length.
- `p_value` is always NaN, because the sampling distribution of this slope has no simple formula, so the function reports none.

**Reading the plot.** The random walk's line is straight with slope 0.53. The OU line bends flat after about 20 steps, because further ahead than the half-life the spread has already been pulled back, so moves stop growing and the fitted slope is well below 0.5.

### The "times 2" bug

A version of this function in one of the source repositories fits the **standard deviation** of the moves but multiplies the slope by 2. The 2 belongs to a fit on the **variance**, which grows like $\tau^{2H}$. Fit the standard deviation and double it, and a random walk reads about 1.0:

```python
# DON'T copy this. It's here to show the bug.
def buggy_hurst(levels):
    lags = range(2, 100)
    typical_move = [np.std(levels[lag:] - levels[:-lag]) for lag in lags]
    slope = np.polyfit(np.log(lags), np.log(typical_move), 1)[0]
    return 2.0 * slope   # wrong: typical_move is a std, not a variance

print(f"random walk, buggy version: {buggy_hurst(walk.to_numpy()):.2f}   (should be about 0.5)")
print(f"random walk, correct:       {st.hurst_exponent(walk)['hurst']:.2f}")

hurst_values = [st.hurst_exponent(data.random_walk(1000, seed=seed))["hurst"] for seed in range(50)]
print(f"50 random walks of 1,000 steps (true H = 0.5): H from {min(hurst_values):.2f} to {max(hurst_values):.2f}")
print(f"premium: {st.hurst_exponent(premium)['verdict']}")
```

**Reading the output.** The buggy version gives 1.11 on a random walk, the correct one 0.53. Over 50 random walks with true $H = 0.5$ the estimate ranges from 0.36 to 0.59, so a reading of 0.45 means nothing on its own. The premium reads 0.47, which is indistinguishable from a random walk by this measure and consistent with ADF.

**When it breaks / common mistakes.**

- Multiplying by 2 when fitting the standard deviation.
- Running it on returns instead of levels. Returns of a random walk are white noise, whose $\tau$-step differences have the same std at every lag, so $H \approx 0$.
- A `max_lag` shorter than the half-life, so the fit only sees lags where reversion hasn't happened yet.

**Check your understanding.**

- Q1.1. Typical moves at lags 1, 4 and 16 are 1, 1.5 and 2.25. What is $H$?
- Q1.2. Why does a fit on the variance of moves give slope $2H$?
- Q1.3. Why does the OU curve flatten after about its half-life?

## 2. The variance ratio test (Lo-MacKinlay)

**The problem.** On the premium, ADF can't reject a unit root, yet the mid price visibly jumps up and back within a few ticks. A test aimed at one horizon can detect that short-term reversal even when the long-run mean wanders. The **variance ratio** compares the variance of $q$-step moves with $q$ times the variance of 1-step moves. On the premium it gives about 0.7 at lag 10, strongly significant.

**Prerequisites.** Section 1; lecture 02a sections 1 and 2 (z-score, autocovariance).

### Step 1: autocorrelation of the changes

Write $r_t = y_t - y_{t-1}$ for the one-step changes (log returns if $y$ is a log price). Their **autocorrelation** at lag $k$ is

$$\rho_k = \frac{\operatorname{Cov}(r_t, r_{t-k})}{\operatorname{Var}(r_t)}$$

- $k$ is the lag, a whole number $\ge 1$.
- $\rho_k$ lies between $-1$ and 1. A positive value means a rise tends to follow a rise ($k$ steps later), and a negative value means a rise tends to be followed by a fall. Zero for every $k$ means the changes are uncorrelated, as for a random walk.

From one sample, the **sample autocorrelation** is

$$\hat\rho_k = \frac{\sum_{t=k+1}^{n} (r_t - \bar r)(r_{t-k} - \bar r)}{\sum_{t=1}^{n} (r_t - \bar r)^2}$$

where $n$ is the number of changes and $\bar r$ their mean. This is the same $\rho(k)$ as lecture 02a section 2, applied to the changes instead of the levels.

### Step 2: the variance of a $q$-step move

A $q$-step move is a sum of $q$ one-step changes. The variance of a sum is the sum of all variances and covariances. There are $q$ variance terms, and the pair of changes $k$ steps apart appears $q - k$ times (twice, once in each order):

$$\operatorname{Var}(r_{t+1} + \dots + r_{t+q}) = q\,\sigma^2 + 2\sum_{k=1}^{q-1} (q - k)\,\gamma_k$$

where $\sigma^2 = \operatorname{Var}(r_t)$ and $\gamma_k = \rho_k\,\sigma^2$.

### Step 3: the ratio

Divide by $q\,\sigma^2$, the value for uncorrelated changes:

$$VR(q) = \frac{\operatorname{Var}(q\text{-step move})}{q\,\operatorname{Var}(1\text{-step move})} = 1 + 2\sum_{k=1}^{q-1}\left(1 - \frac{k}{q}\right)\rho_k$$

- For a random walk all $\rho_k = 0$, so $VR(q) = 1$, and this is $H_0$.
- Negative autocorrelations, where moves partly reverse, give $VR(q) < 1$, which is mean reversion at horizon $q$.
- Positive autocorrelations give $VR(q) > 1$, which is momentum.
- The weights $1 - k/q$ give near lags more influence; $q$ is `lag` in the code.

### Step 4: the estimate

Lo and MacKinlay (1988) use every overlapping $q$-step move and correct both variances for small-sample bias:

$$\hat\sigma_1^2 = \frac{1}{n - 1}\sum_{t=1}^{n} (r_t - \bar r)^2, \qquad \hat\sigma_q^2 = \frac{1}{m}\sum_{t=q}^{n} \Big(\sum_{j=0}^{q-1} r_{t-j} - q\,\bar r\Big)^2, \qquad m = q\,(n - q + 1)\left(1 - \frac{q}{n}\right)$$

and $\widehat{VR}(q) = \hat\sigma_q^2 / \hat\sigma_1^2$. The divisor $m$ already contains the factor $q$.

### Step 5: the z-score, and heteroskedasticity

Under $H_0$ with independent changes of **constant** variance, $\widehat{VR}(q) - 1$ is approximately normal with variance

$$\theta = \frac{2\,(2q - 1)(q - 1)}{3\,q\,n}, \qquad z = \frac{\widehat{VR}(q) - 1}{\sqrt{\theta}}$$

Constant variance is called **homoskedasticity**. Real markets are **heteroskedastic**: the variance of the changes moves over time (quiet days, then volatile days; big moves cluster together). Under heteroskedasticity the changes can still be uncorrelated, so a random walk is still the right null, but $\theta$ is wrong and the z-score rejects too often. The robust version replaces $\theta$ by an estimate that measures how much large squared changes line up $j$ steps apart:

$$\hat\delta_j = \frac{n \sum_{t=j+1}^{n} (r_t - \bar r)^2 (r_{t-j} - \bar r)^2}{\Big[\sum_{t=1}^{n} (r_t - \bar r)^2\Big]^2}, \qquad \hat\theta^* = \sum_{j=1}^{q-1}\left[\frac{2\,(q - j)}{q}\right]^2 \hat\delta_j, \qquad z^* = \frac{\sqrt{n}\,\big(\widehat{VR}(q) - 1\big)}{\sqrt{\hat\theta^*}}$$

- $\hat\delta_j$ is about 1 when volatility is constant and larger when big moves cluster $j$ steps apart.
- $z^*$ is approximately $N(0, 1)$ under a random walk with changing volatility. The p-value is two-sided, $2\,P(Z > |z^*|)$.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $r_t$ | change | $y_t - y_{t-1}$ | |
| $\rho_k$ | autocorrelation | correlation of $r_t$ with $r_{t-k}$ | |
| $q$ | horizon | `lag` | 10 by default |
| $VR(q)$ | variance ratio | $q$-step variance over $q$ times 1-step | 0.80 OU at $q = 10$, 0.70 premium |
| $\theta$, $\hat\theta^*$ | variance of $\widehat{VR} - 1$ | constant-volatility and robust versions | |
| $z$, $z^*$ | z-scores | homoskedastic and robust | |

**Nearest relative: the Hurst exponent.** Similarity: both compare the growth of move sizes with a random walk's. Difference: the variance ratio is a test at one horizon with a known null distribution; Hurst is a slope over many horizons with none.

### Worked example by hand

Six changes $r = 2, -1, 1, 0, -2, 0$, horizon $q = 2$:

- $\bar r = 0$, so deviations equal the changes. $\hat\sigma_1^2 = (4 + 1 + 1 + 0 + 4 + 0)/5 = 2$.
- Overlapping 2-step moves: $2 - 1 = 1$, $-1 + 1 = 0$, $1 + 0 = 1$, $0 - 2 = -2$, $-2 + 0 = -2$. Squares sum to $1 + 0 + 1 + 4 + 4 = 10$.
- $m = 2 \times (6 - 2 + 1) \times (1 - 2/6) = 6.667$, so $\hat\sigma_2^2 = 10 / 6.667 = 1.5$.
- $\widehat{VR}(2) = 1.5 / 2 = 0.75$: the 2-step moves are smaller than two independent steps would give, because consecutive changes partly cancel.

```python
six_changes = np.array([2.0, -1.0, 1.0, 0.0, -2.0, 0.0])
horizon, n_changes = 2, len(six_changes)
deviations = six_changes - six_changes.mean()
one_step_variance = (deviations**2).sum() / (n_changes - 1)
two_step_moves = six_changes[1:] + six_changes[:-1]
divisor_m = horizon * (n_changes - horizon + 1) * (1 - horizon / n_changes)
q_step_variance = ((two_step_moves - horizon * six_changes.mean()) ** 2).sum() / divisor_m
print(f"one-step variance {one_step_variance}, m {divisor_m:.3f}, q-step variance {q_step_variance:.3f}, VR {q_step_variance / one_step_variance:.3f}")
```

`variance_ratio_test` computes exactly these lines (it refuses fewer than 20 values, so the six-number example can't go through it). It builds every $q$-step move with a cumulative sum, `running_total[lag:] - running_total[:-lag]`, then computes both z-scores; the comment in its body warns that the $n$ inside $\hat\delta_j$ and the $\sqrt{n}$ in $z^*$ must go together.

**Why the robust version matters.** Simulate random walks (so $H_0$ is true) whose volatility switches between 0.5 and 3 every 100 steps, and count rejections at 5%:

```python
def regime_switching_walk(n_steps, seed):
    # Random walk whose shock std alternates 0.5 and 3.0 every 100 steps: uncorrelated, heteroskedastic.
    generator = np.random.default_rng(seed)
    shock_std = np.where((np.arange(n_steps) // 100) % 2 == 0, 0.5, 3.0)
    return 100 + np.cumsum(generator.normal(size=n_steps) * shock_std)

robust_rejections, constant_vol_rejections = [], []
for seed in range(400):
    result = st.variance_ratio_test(regime_switching_walk(1000, seed), lag=10)
    robust_rejections.append(result["p_value"] < 0.05)
    constant_vol_rejections.append(result["p_value_homoskedastic"] < 0.05)
print(f"homoskedastic z rejects {np.mean(constant_vol_rejections):.1%} of 400 random walks")
print(f"robust z* rejects       {np.mean(robust_rejections):.1%} of 400 random walks")
```

**Reading the output.** The constant-volatility z-score rejects 13% of these random walks, more than twice the promised 5%. The robust $z^*$ rejects 4.8%.

### Synthetic data, then the real premium

```python
rows = []
for lag in (2, 5, 10, 20):
    for name, series in [("random walk", walk), ("OU spread", ou_spread)]:
        result = st.variance_ratio_test(series, lag=lag)
        rows.append({"series": name, "lag": lag, "VR": result["variance_ratio"], "p_value": result["p_value"]})
display(pd.DataFrame(rows).pivot(index="lag", columns="series", values=["VR", "p_value"]).round(3))
print()
print("premium:", st.variance_ratio_test(premium, lag=10)["verdict"])
```

**Reading the output.**

- The OU spread's VR falls further below 1 as the lag grows (0.964 at lag 2, 0.704 at lag 20); the random walk stays near 1. At lag 2 there is almost nothing to see, because a half-life 20 spread barely reverses from one step to the next, which is why the default lag is 10.
- The OU spread's p-values only reach about 0.06, not below 0.05, on 1,000 points. The variance ratio has low power here, while ADF found the same spread easily ($p = 0.0016$, lecture 02a). Not rejecting does not mean nothing is there.
- The premium: $VR(10) = 0.70$, $p = 0.0001$. The short-term wiggles do reverse, as the mid jumps between prices and undoes the jump within a few ticks.

So on the premium, "it reverts over 10 ticks" is supported and "it has a stable average" (ADF, KPSS) is not. They are different claims, and a strategy needs the second.

**When it breaks / common mistakes.**

- Testing 4 lags is 4 tests, so don't scan lags and report only the one that passed (section 5).
- With $q$ close to the sample size there are few non-overlapping moves and the estimate is junk. Keep $q$ well under $n/10$.
- A one-off level jump looks like momentum at short lags.

**Check your understanding.**

- Q2.1. Changes have $\rho_1 = -0.2$ and all other $\rho_k = 0$. What is $VR(2)$? $VR(10)$?
- Q2.2. What is heteroskedasticity, and why doesn't it change the null hypothesis of the variance ratio test?
- Q2.3. Why is $VR(1)$ always exactly 1?

## 3. The Ljung-Box test: autocorrelation at many lags

**The problem.** On returns, autocorrelation is a possible signal: if today's return predicts tomorrow's, you can trade it. On the residuals of a model (the part it didn't explain), autocorrelation means the model missed a pattern. Looking at $\hat\rho_1, \hat\rho_2, \dots$ one at a time is many tests at once. **Ljung-Box** combines the first $h$ lags into one statistic.

**Prerequisites.** Section 2, step 1 (the autocorrelation $\rho_k$ and its sample estimate $\hat\rho_k$).

### Step 1: one lag

Under $H_0$ (independent values), $\hat\rho_k$ is approximately normal with mean 0 and variance $1/n$. So $\sqrt{n}\,\hat\rho_k$ is approximately $N(0, 1)$, and its square $n\,\hat\rho_k^2$ follows a **chi-squared distribution with 1 degree of freedom**, written $\chi^2_1$: the distribution of the square of one standard normal.

### Step 2: many lags

The $\hat\rho_k$ at different lags are approximately independent under $H_0$. A sum of $h$ independent squared standard normals is $\chi^2_h$, **chi-squared with $h$ degrees of freedom**, which has mean $h$. So the Box-Pierce statistic $n\sum_{k=1}^{h} \hat\rho_k^2$ is approximately $\chi^2_h$. Ljung and Box (1978) improved the small-sample fit by weighting each lag with $(n+2)/(n-k)$:

$$Q = n\,(n + 2) \sum_{k=1}^{h} \frac{\hat\rho_k^2}{n - k}$$

- $h$ is the number of lags tested together, `lags` in the code (default: the Schwert rule from lecture 02a, 18 for about 500 values).
- Squaring makes positive and negative autocorrelations both push $Q$ up.
- $H_0$: $\rho_1 = \dots = \rho_h = 0$. Reject when $Q$ is large: p-value $= P(\chi^2_h > Q)$.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $\hat\rho_k$ | sample autocorrelation | correlation of the series with itself $k$ steps back | |
| $h$ | number of lags | lags tested together | 18 |
| $Q$ | Ljung-Box statistic | weighted sum of squared autocorrelations | about 18 under $H_0$ |
| $\chi^2_h$ | chi-squared | null distribution, mean $h$ | |

**Nearest relative: the variance ratio.** Similarity: both are built from the autocorrelations of the changes. Difference: the variance ratio adds them with signs and weights $1 - k/q$, so negative ones push it below 1 and it says which direction; Ljung-Box squares them, so it detects any pattern but not its direction.

### Worked example by hand

Values $1, -1, 2, 0, -2$ ($n = 5$, mean 0, $\sum x_t^2 = 10$):

- Lag 1 products $x_t x_{t-1}$: $(-1)(1) + (2)(-1) + (0)(2) + (-2)(0) = -3$, so $\hat\rho_1 = -0.3$.
- Lag 2 products $x_t x_{t-2}$: $(2)(1) + (0)(-1) + (-2)(2) = -2$, so $\hat\rho_2 = -0.2$.
- $Q = 5 \times 7 \times \left(\frac{0.09}{4} + \frac{0.04}{3}\right) = 35 \times 0.03583 = 1.254$, and $P(\chi^2_2 > 1.254) = 0.534$.

```python
five_values = np.array([1.0, -1.0, 2.0, 0.0, -2.0])
n_values = len(five_values)
centred = five_values - five_values.mean()
sample_autocorrelations = [(centred[lag:] * centred[:-lag]).sum() / (centred**2).sum() for lag in (1, 2)]
q_by_hand = n_values * (n_values + 2) * sum(rho**2 / (n_values - lag) for lag, rho in zip((1, 2), sample_autocorrelations))
print(f"rho_1 {sample_autocorrelations[0]:.2f}, rho_2 {sample_autocorrelations[1]:.2f}, Q {q_by_hand:.3f}, p {stats.chi2.sf(q_by_hand, df=2):.3f}")
display(acorr_ljungbox(five_values, lags=[2], return_df=True))

# Synthetic: white noise (no autocorrelation) vs an AR(1) with phi = 0.2.
synthetic_generator = np.random.default_rng(0)
white_noise = pd.Series(synthetic_generator.normal(size=500))
ar_shocks = synthetic_generator.normal(size=500)
ar_values = np.zeros(500)
for step in range(1, 500):
    ar_values[step] = 0.2 * ar_values[step - 1] + ar_shocks[step]
print("white noise: ", st.ljung_box_test(white_noise)["verdict"])
print("AR(1), 0.2:  ", st.ljung_box_test(pd.Series(ar_values))["verdict"])
```

**The code.** `ljung_box_test` calls statsmodels' `acorr_ljungbox(values, lags=[lags], return_df=True)` and reads the single row it asks for. It refuses `lags` outside $1$ to $n - 1$.

**Reading the output.** The hand numbers match statsmodels ($Q = 1.254$, $p = 0.534$). White noise gives $p = 0.52$, no autocorrelation, which is correct. AR(1) with $\phi = 0.2$ gives $p = 0.0002$, also correct.

### Real data: AENO

Two kinds of "returns" for the Algothon stock AENO: the **price change** $P_t - P_{t-1}$ and the **log return** $\ln P_t - \ln P_{t-1}$ (roughly the percentage change; lecture 03 covers why it is the better scale).

```python
aeno_prices = panel["AENO"]
print(f"AENO goes from {aeno_prices.min():.0f} to {aeno_prices.max():.0f} over the sample")
dollar_changes = aeno_prices.diff().dropna()        # first row has no yesterday, so drop it
log_returns = np.log(aeno_prices).diff().dropna()   # roughly the % change each day
print("price changes:", st.ljung_box_test(dollar_changes)["verdict"])
print("log returns:  ", st.ljung_box_test(log_returns)["verdict"])
```

**Reading the output.** Price changes give $p = 0.008$, log returns $p = 0.052$. The difference comes from scale: AENO's price moves between 52 and 134, so a price change of 1 is a big move at 52 and a small one at 134. Periods of high price have larger price changes, and that slow change in size leaks into the autocorrelations. On the log-return scale the evidence is borderline, and section 5 shows that across all 51 Algothon assets, this kind of result doesn't survive the multiple-testing correction.

**When it breaks / common mistakes.**

- Running it on price levels, which are always autocorrelated, so it always rejects and tells you nothing.
- With lots of data, tiny autocorrelations that can't pay for trading costs come out significant.
- For volatility clustering, pass the squared returns to `ljung_box_test`.

**Check your understanding.**

- Q3.1. Compute $\hat\rho_1$ for $2, 0, -2, 0$.
- Q3.2. Under $H_0$ with $h = 18$, what value of $Q$ do you expect on average?
- Q3.3. Why can't Ljung-Box tell you whether the returns trend or revert?

## 4. The Jarque-Bera test: are returns normal?

**The problem.** A z-score entry rule "trade at 2 standard deviations" assumes a 2-standard-deviation move is rare (about 5% two-sided for a normal). If returns have **fat tails**, such moves happen more often, and so do the losses beyond them. Jarque-Bera checks the two features that distinguish a distribution from the normal one: lopsidedness and tail weight.

**Prerequisites.** Section 3 (chi-squared). Mean and variance.

### Step 1: moments

The **$j$-th central moment** of a sample is the average $j$-th power of the deviations from the mean:

$$m_j = \frac{1}{n}\sum_{t=1}^{n} (x_t - \bar x)^{j}$$

$m_2$ is the variance (dividing by $n$). Odd powers keep the sign of a deviation; even powers don't, and large powers are dominated by the largest deviations.

### Step 2: skew and kurtosis

$$S = \frac{m_3}{m_2^{3/2}}, \qquad K = \frac{m_4}{m_2^{2}}$$

- $S$ is the **skewness**: the third moment in units of the standard deviation cubed, so it has no units. A normal distribution has $S = 0$, and a negative $S$ means big drops are more common than big jumps.
- $K$ is the **kurtosis**: the fourth moment in units of the variance squared. A normal has $K = 3$, so $K - 3$ is the **excess kurtosis**, and a value above 0 means fat tails.

### Step 3: the statistic

Under $H_0$ (normal data), $S$ is approximately $N(0, 6/n)$ and $K - 3$ approximately $N(0, 24/n)$, independent of each other. Standardise each, square, and add (section 3: two squared standard normals make $\chi^2_2$):

$$JB = \frac{S^2}{6/n} + \frac{(K - 3)^2}{24/n} = \frac{n}{6}\left(S^2 + \frac{(K - 3)^2}{4}\right)$$

The p-value is $P(\chi^2_2 > JB)$.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $m_j$ | central moment | average $j$-th power of deviations | |
| $S$ | skewness | lopsidedness, 0 for a normal | AENO log returns $-0.12$ |
| $K - 3$ | excess kurtosis | tail weight, 0 for a normal | AENO log returns 0.5 |
| $JB$ | Jarque-Bera statistic | $\frac{n}{6}(S^2 + (K-3)^2/4)$ | |

**Nearest relative: the Q-Q plot.** Similarity: both compare a sample with the normal distribution. Difference: Jarque-Bera compresses the comparison into two moments and a p-value; the Q-Q plot shows every quantile, so you see where the departure is (one tail, both tails, the middle).

### Worked example by hand

Values $-2, -1, 0, 1, 7$:

- $\bar x = 1$, deviations $-3, -2, -1, 0, 6$.
- $m_2 = (9 + 4 + 1 + 0 + 36)/5 = 10$; $m_3 = (-27 - 8 - 1 + 0 + 216)/5 = 36$; $m_4 = (81 + 16 + 1 + 0 + 1296)/5 = 278.8$.
- $S = 36 / 10^{1.5} = 1.138$ (the 7 drags the right tail out); $K = 278.8 / 100 = 2.788$.
- $JB = \frac{5}{6}\left(1.296 + \frac{0.045}{4}\right) = 1.089$, $p = 0.58$. Five values can't reject normality even with one obvious outlier.

```python
five_values = np.array([-2.0, -1.0, 0.0, 1.0, 7.0])
deviations = five_values - five_values.mean()
moment_2, moment_3, moment_4 = [(deviations**power).mean() for power in (2, 3, 4)]
skew_by_hand = moment_3 / moment_2**1.5
kurtosis_by_hand = moment_4 / moment_2**2
jb_by_hand = len(five_values) / 6 * (skew_by_hand**2 + (kurtosis_by_hand - 3) ** 2 / 4)
print(f"m2 {moment_2}, m3 {moment_3}, m4 {moment_4}: S {skew_by_hand:.3f}, K {kurtosis_by_hand:.3f}, JB {jb_by_hand:.3f}, p {stats.chi2.sf(jb_by_hand, df=2):.2f}")
print("statsmodels jarque_bera (JB, p, skew, kurtosis):", np.round(jarque_bera(five_values), 3))

# Synthetic: 1,000 normal draws vs 1,000 Student-t draws with 4 degrees of freedom (fat tails).
print("normal:   ", st.normality_test(pd.Series(np.random.default_rng(2).normal(size=1000)))["verdict"])
print("t, 4 df:  ", st.normality_test(pd.Series(stats.t.rvs(df=4, size=1000, random_state=1)))["verdict"])
```

**The code.** `normality_test` calls statsmodels' `jarque_bera(values)`, which returns $JB$, the p-value, $S$ and $K$; the function reports $K - 3$ as `excess_kurtosis` and turns both into words in the verdict.

**Reading the output.** The hand numbers match statsmodels. The normal sample gives $p = 0.23$ and excess kurtosis 0.0, so normality can't be rejected, which is correct. The Student-t sample gives excess kurtosis 2.8 and $p \approx 10^{-72}$, so it is rejected, also correct.

### Real data: AENO, and a Q-Q plot

A **Q-Q plot** (quantile-quantile) sorts the standardised returns and plots them against where a normal distribution says the $k$-th smallest of $n$ values should be, the $(k - 0.5)/n$ quantile. On normal data the dots sit on the line $y = x$; fat tails curl away at both ends.

```python
for label, changes in [("price changes", dollar_changes), ("log returns  ", log_returns)]:
    print(label, st.normality_test(changes)["verdict"])

figure, charts = plt.subplots(1, 2, figsize=(11, 4))
for chart, label, changes in zip(charts, ["AENO price changes", "AENO log returns"], [dollar_changes, log_returns]):
    standardised = np.sort((changes - changes.mean()) / changes.std())   # a normal would now be N(0, 1)
    n_returns = len(standardised)
    normal_quantiles = stats.norm.ppf((np.arange(1, n_returns + 1) - 0.5) / n_returns)
    chart.scatter(normal_quantiles, standardised, s=6, alpha=0.6)
    chart.plot(normal_quantiles, normal_quantiles, "k--", lw=1)
    chart.set_xlabel("normal quantile")
    chart.set_ylabel("standardised return")
    chart.set_title(label)
plt.tight_layout();
```

**Reading the output.** Same asset, two answers:

- **Price changes** look fat-tailed (excess kurtosis 1.6, $p \approx 2 \times 10^{-12}$). That is mostly the same scale artefact as in section 3: mixing days at a price of 55 with days at 130 makes the size of a 1-unit move vary, and a mixture of normals with different variances has fat tails.
- **Log returns** put every day on the same percentage scale, and excess kurtosis drops to 0.5. Jarque-Bera still rejects for AENO alone ($p = 0.027$), but section 5 shows that across all 51 assets that kind of result doesn't survive the correction.

Real stock returns are usually fat-tailed; the Algothon data turns out close to normal on the log scale. Always look at the Q-Q plot before trusting "2 standard deviations covers 95%".

**When it breaks / common mistakes.**

- With thousands of points it rejects tiny, harmless departures; with 30 it misses big ones (the 5-value example).
- Running it on price levels, which are never normal.
- Mixing scales (price changes on a price that doubles) manufactures fat tails.

**Check your understanding.**

- Q4.1. Compute $S$ and $K$ for $-1, -1, 1, 1$.
- Q4.2. A sample of 600 returns has $S = 0$ and $K = 4$. What is $JB$? Is it significant at 5% ($\chi^2_2$ 5% critical value 5.99)?
- Q4.3. Why does a mixture of two normals with different variances have excess kurtosis above 0?

## 5. Multiple testing and Benjamini-Hochberg

**The problem.** With 51 Algothon assets there are 1,275 pairs. At $\alpha = 0.05$, about 64 would pass a cointegration test even if no pair were cointegrated, because that's what $\alpha$ means (lecture 02a section 1). Trade the best-looking one and you are likely trading a fluke. Here is the size of the problem on 1,000 pure random walks:

```python
random_walk_p_values = np.array([st.adf_test(data.random_walk(500, seed=seed))["p_value"] for seed in range(1000)])
n_passed = int((random_walk_p_values < 0.05).sum())
print(f"{n_passed} of 1000 random walks 'pass' ADF at 0.05")
pd.Series(random_walk_p_values).plot.hist(bins=20, figsize=(7, 2.5), title="ADF p-values of 1,000 random walks: roughly flat");
```

45 of 1,000 random walks pass, and the histogram of their p-values is roughly flat, because a true null's p-value is uniform (lecture 02a), so 5% land below 0.05 by luck.

**Prerequisites.** Lecture 02a section 1 (type I error, uniform p-values under the null).

### Step 1: the family-wise error rate

Run $m$ independent tests, all with true nulls, each at level $\alpha$. The probability that none rejects is $(1 - \alpha)^m$, so the probability of at least one false rejection, the **family-wise error rate (FWER)**, is

$$\text{FWER} = 1 - (1 - \alpha)^m$$

For $m = 20$ and $\alpha = 0.05$ that's 0.64; for $m = 190$ it's essentially 1.

### Step 2: Bonferroni, the strict fix

Test each at $\alpha / m$ instead. Then FWER $\le m \cdot \alpha/m = \alpha$ (the probability of a union is at most the sum of the probabilities). It controls the chance of even one false discovery, which makes it very strict: with 1,000 tests each p-value must beat 0.00005, and real effects get thrown away.

### Step 3: the false discovery rate

A weaker and more useful target is to control, among the results you keep, the **fraction** that are false. Let $R$ be the number of tests rejected (discoveries) and $V$ the number of those whose null was true (false discoveries). The **false discovery rate** is

$$\text{FDR} = E\left[\frac{V}{\max(R, 1)}\right]$$

the average fraction of flukes among your discoveries ($\max(R, 1)$ avoids dividing by zero when nothing is rejected). FDR at $q = 0.10$ means that, on average, at most 1 in 10 of the pairs you flag is a fluke.

### Step 4: the Benjamini-Hochberg rule

Benjamini and Hochberg (1995) showed this procedure keeps FDR $\le q$ for independent tests:

1. Sort the $m$ p-values: $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$. The subscript in brackets is the rank.
2. Find the largest $k$ with $p_{(k)} \le \frac{k}{m}\,q$.
3. Reject the $k$ hypotheses with the smallest p-values (all ranks $1, \dots, k$, even if some of them missed their own threshold).

The smallest p-value must beat $q/m$ (the Bonferroni threshold), the second $2q/m$, and so on; the thresholds loosen as more small p-values pile up, because many small p-values are unlikely under the null. The **adjusted p-value** of rank $k$ is $\min_{j \ge k} \min(1, \frac{m}{j} p_{(j)})$; reject exactly when it is $\le q$.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $m$ | number of tests | every test run, including discarded ones | 51 assets, 190 pairs |
| $V$, $R$ | false and total discoveries | | |
| $q$ | target FDR | `fdr` | 0.05 or 0.10 |
| $p_{(k)}$ | $k$-th smallest p-value | | |
| $k$ | BH cut-off | number of discoveries | 0 on the Algothon battery |

**Nearest relative: Bonferroni.** Similarity: both raise the bar as $m$ grows, and both use $q/m$ for the single best p-value. Difference: Bonferroni uses $q/m$ for every test and controls the chance of any false discovery; BH loosens the threshold with rank and controls the fraction of false discoveries, so it keeps more real effects.

### Worked example by hand

Six p-values, $q = 0.05$:

| rank $k$ | $p_{(k)}$ | threshold $\frac{k}{6} \times 0.05$ | $p_{(k)} \le$ threshold? | adjusted |
|---|---|---|---|---|
| 1 | 0.001 | 0.0083 | yes | 0.006 |
| 2 | 0.008 | 0.0167 | yes | 0.024 |
| 3 | 0.039 | 0.0250 | no | 0.0504 |
| 4 | 0.041 | 0.0333 | no | 0.0504 |
| 5 | 0.042 | 0.0417 | no (0.042 > 0.04167) | 0.0504 |
| 6 | 0.600 | 0.0500 | no | 0.600 |

The largest $k$ that passes is 2: keep two. Raw $p < 0.05$ would keep five; Bonferroni ($p < 0.0083$) keeps one. Adjusted values: rank 1 is $6 \times 0.001 = 0.006$; rank 3 is the minimum of $6 \times 0.039/3 = 0.078$, $6 \times 0.041/4 = 0.0615$, $6 \times 0.042/5 = 0.0504$ and $0.6$, so 0.0504.

```python
six_p_values = np.array([0.039, 0.001, 0.600, 0.041, 0.008, 0.042])   # unsorted on purpose
correction = st.benjamini_hochberg(six_p_values, fdr=0.05)
display(pd.DataFrame({"p": six_p_values, "adjusted": correction["adjusted_p_values"].round(4), "keep": correction["reject"]}))
print(correction["verdict"])
```

**The code.** The body of `benjamini_hochberg` follows the three steps:

```python
order = np.argsort(p_array)
sorted_p = p_array[order]
ranks = np.arange(1, n_tests + 1)
thresholds = ranks / n_tests * fdr
passes = sorted_p <= thresholds
n_discoveries = int(ranks[passes].max()) if passes.any() else 0
```

- `np.argsort` remembers where each p-value came from, so `reject[order] = reject_sorted` can put the answer back in the input order (the output above is in the unsorted input order).
- The adjusted p-values are `sorted_p * n_tests / ranks` with a running minimum taken from the end, `np.minimum.accumulate(scaled_p[::-1])[::-1]`, capped at 1.
- It refuses NaNs and p-values outside 0 to 1, since either means a test upstream failed.

### Synthetic data with a planted answer

On the 1,000 random walks there is nothing to find. Then plant 100 real effects: take the first 900 random-walk p-values and add 100 ADF p-values from AR(1) series with half-life 10.

```python
print("1,000 random walks:", st.benjamini_hochberg(random_walk_p_values, fdr=0.05)["verdict"])

planted_p_values = np.array([st.adf_test(data.ou_process(500, half_life=10, seed=5000 + seed))["p_value"] for seed in range(100)])
mixed_p_values = np.concatenate([random_walk_p_values[:900], planted_p_values])
is_real = np.concatenate([np.zeros(900, dtype=bool), np.ones(100, dtype=bool)])

for name, kept in [("raw p < 0.05", mixed_p_values < 0.05),
                   ("Bonferroni  ", mixed_p_values < 0.05 / len(mixed_p_values)),
                   ("BH, q = 0.05", st.benjamini_hochberg(mixed_p_values, fdr=0.05)["reject"])]:
    print(f"{name}: keeps {kept.sum():3d}, of which {(kept & ~is_real).sum():2d} false ({(kept & ~is_real).sum() / max(kept.sum(), 1):.0%})")
```

**Reading the output.**

- On 1,000 random walks, 45 pass raw and 0 survive BH, which is correct, because there was nothing there.
- On the mixed set, raw $p < 0.05$ keeps 138 of which 40 are false (29% flukes). Bonferroni keeps 17, all real, but misses 83 of the 100 real effects. BH keeps 85 with 2 false (2%), below the 5% target.

### Real data: the Algothon battery

`run_test_battery` runs ADF, KPSS, the quadrant, Hurst, the variance ratio (lag 10) and the half-life on each column's **levels**, and Ljung-Box and Jarque-Bera on its one-step **changes**. Passing **log prices** makes the changes log returns (sections 3 and 4).

```python
battery = st.run_test_battery(np.log(panel))
print(battery["stationarity"].value_counts().to_string())
print(f"median Hurst {battery['hurst'].median():.2f}, median variance ratio {battery['variance_ratio'].median():.2f}")
for column in ["adf_p_value", "variance_ratio_p_value", "ljung_box_p_value", "jarque_bera_p_value"]:
    print(f"{column:24s}", st.benjamini_hochberg(battery[column], fdr=0.05)["verdict"])
battery.head(8).round(3)
```

**Reading the output.**

- 45 of the 51 prices are **unit root**, which is what prices normally are; 4 are "conflicting" and 2 "low power". None is cleanly stationary.
- Median Hurst 0.44 and median variance ratio 0.91, a bit on the mean-reverting side, but section 1 showed Hurst ranges from 0.36 to 0.59 on pure random walks.
- In every column the raw passes at 0.05 (4, 3, 1 and 3 of 51) are about what luck alone gives (2.6), and **nothing survives Benjamini-Hochberg**: no stationarity, no variance-ratio reversion, no autocorrelation, no fat tails. AENO's Ljung-Box $p = 0.052$ and Jarque-Bera $p = 0.027$ from sections 3 and 4 are part of this table, and neither survives.

That is a useful result: there is nothing to trade in any single Algothon price on its own.

> ⚠️ **KPSS's sense is flipped.** In `kpss_p_value`, *small* means NOT stationary. Don't count it as a "pass" alongside ADF.

**When it breaks / common mistakes.**

- Correcting only over the tests you kept. If you tried 3 lookback windows on 100 pairs, $m = 300$.
- BH assumes independent or positively related tests. Pairs that share an asset are related, which is usually fine in practice, but treat survivors as "worth a backtest".
- Reporting raw p-values next to a screen of hundreds of tests.

**Check your understanding.**

- Q5.1. You run 40 independent tests of true nulls at 0.05. What is the probability at least one rejects?
- Q5.2. Apply BH at $q = 0.10$ to the p-values 0.01, 0.02, 0.03, 0.20.
- Q5.3. Why does Bonferroni keep fewer real effects than BH in the mixed example?
- Q5.4. Your screen tested 190 pairs and you report the best one with $p = 0.003$. What do you need to tell the reader?

## 6. The pair screen and "is my spread tradeable?"

**The problem.** Single Algothon prices have nothing to trade. Pairs might, so the screen runs Engle-Granger (lecture 02b) on every pair and then Benjamini-Hochberg. With 20 instruments that's 190 pairs.

**Prerequisites.** Lecture 02b (Engle-Granger), section 5 (BH), lecture 02a (stationarity check).

`find_cointegrated_pairs(prices, fdr)` loops over every pair of columns with `itertools.combinations`, runs `engle_granger_test(prices[asset_a], prices[asset_b])`, records the hedge ratio, statistic, p-value and the spread's half-life (lecture 04), then runs `benjamini_hochberg` on the p-value column and sorts by p-value. We skip `ALGO`, the first column, because it is a fixed-share basket of the other 50 (lecture 01).

```python
twenty_assets = panel.columns[1:21]
pairs = st.find_cointegrated_pairs(panel[twenty_assets], fdr=0.10)
n_raw = int((pairs["p_value"] < 0.05).sum())
print(f"{len(pairs)} pairs tested, {n_raw} with p < 0.05 before correction (about {0.05 * len(pairs):.1f} expected by luck)")
print(f"{int(pairs['passes_fdr'].sum())} survive Benjamini-Hochberg at FDR 0.10")
pairs.head(5).round(4)
```

**Reading the output.** There are 8 raw passes against 9.5 expected by luck, so most of them are noise. One pair survives at FDR 0.10: **AENO and NWIG**, adjusted p-value 0.0004, hedge ratio about 0.90, half-life about 3.5 days. The second best (DUCT/NWIG) has an adjusted p-value of 0.29, nowhere near.

A survivor is a candidate, not a result, so two checks follow: does it hold in each half of the sample separately, and is the hedge ratio stable?

```python
halfway = len(panel) // 2
for label, rows in [("first half ", slice(None, halfway)), ("second half", slice(halfway, None))]:
    half_result = st.engle_granger_test(panel["AENO"].iloc[rows], panel["NWIG"].iloc[rows])
    print(f"{label}: p {half_result['p_value']:.2g}, hedge ratio {half_result['hedge_ratio']:.2f}")

best_pair = st.engle_granger_test(panel["AENO"], panel["NWIG"])
best_pair["spread"].plot(figsize=(10, 2.5), title=f"AENO - {best_pair['hedge_ratio']:.2f} * NWIG");
```

**Reading the output.** Cointegrated in both halves separately ($p = 4.4 \times 10^{-5}$ and $0.00049$), which is good. But the hedge ratio moves from 0.65 to 0.88. A ratio fitted on the first half leaves the wrong hedge in the second, and part of the "spread" becomes an unhedged position in NWIG.

### The flow

```
          your spread (or a pair / basket of prices)
                            │
         ┌──────────────────┴──────────────────┐
     two assets                         three or more
 engle_granger_test                     johansen_test
         └──────────────────┬──────────────────┘
                            │  screened many? → benjamini_hochberg
                            ▼
                stationarity_check(spread)
        "stationary"? ── no ──► stop (or get more data if "low power")
                            │ yes
                            ▼
             half_life(spread) vs your holding period
  much longer than you can hold, or than the sample? ── yes ──► stop
                            │ no
                            ▼
           hurst_exponent < 0.5 and variance ratio < 1?
                    ── no ──► be suspicious, look again
                            │ yes
                            ▼
      backtest out of sample, with costs (lecture 06)
```

1. **Stationarity check** on the spread. Only "stationary" moves on.
2. **Half-life** (lecture 04) must fit your holding period and leave many half-lives in the sample. A 200-day half-life on 500 days is 2.5 cycles: too few to trust and too slow to trade.
3. **Hurst below 0.5** and **variance ratio below 1** back it up from another angle.
4. If you screened many candidates, only those surviving **Benjamini-Hochberg** go on.
5. Then **backtest** out of sample with costs. Passing the tests is necessary, not sufficient.

Here is the flow as a small function, run on the planted pair, the Prosperity premium, and AENO/NWIG done properly: hedge ratio fitted on the first half only, spread checked on the second half.

```python
def tradeable_report(spread, max_half_life):
    # Runs the flow above on one spread and returns the numbers plus where it stopped.
    stationarity = st.stationarity_check(spread)
    spread_half_life = half_life(spread)
    hurst = st.hurst_exponent(spread)["hurst"]
    variance_ratio = st.variance_ratio_test(spread, lag=10)["variance_ratio"]
    if stationarity["quadrant"] != "stationary":
        decision = f"stop: {stationarity['quadrant']}"
    elif spread_half_life > max_half_life or spread_half_life > len(spread) / 10:
        decision = "stop: half-life too long"
    elif hurst >= 0.5 or variance_ratio >= 1:
        decision = "suspicious: Hurst or variance ratio disagree"
    else:
        decision = "go on to an out-of-sample backtest"
    return {"quadrant": stationarity["quadrant"], "adf_p": round(stationarity["adf_p_value"], 3),
            "kpss_p": round(stationarity["kpss_p_value"], 3), "half_life": round(spread_half_life, 1),
            "hurst": round(hurst, 2), "variance_ratio": round(variance_ratio, 2), "decision": decision}

pair = data.cointegrated_pair(1000, hedge_ratio=1.5, seed=0)
planted_spread = st.engle_granger_test(pair["A"], pair["B"])["spread"]

first_half_ratio = st.engle_granger_test(panel["AENO"].iloc[:halfway], panel["NWIG"].iloc[:halfway])["hedge_ratio"]
aeno_nwig_test_spread = (panel["AENO"] - first_half_ratio * panel["NWIG"]).iloc[halfway:]

reports = {
    "planted pair": tradeable_report(planted_spread, max_half_life=50),
    "Prosperity premium": tradeable_report(premium, max_half_life=200),
    "AENO/NWIG, 2nd half": tradeable_report(aeno_nwig_test_spread, max_half_life=20),
}
pd.DataFrame(reports).T
```

**Reading the output.**

- The planted pair passes every step, as it should.
- The Prosperity premium stops at the first step (unit root), as in lecture 02a.
- AENO/NWIG with the hedge ratio fitted on the first half (0.65) and the spread checked on the second half: **unit root** (ADF $p = 0.14$, KPSS $p \le 0.01$). The short-term numbers look excellent (half-life 10.9 days, Hurst 0.11, variance ratio 0.43), but the level drifts, because the second half needs a hedge ratio of 0.88 and the spread built with 0.65 carries a leftover piece of NWIG's random walk. So the screen's only survivor fails the first step of the flow once the hedge ratio is fitted without look-ahead. A rolling hedge ratio (lecture 03) is the obvious next thing to try, and the backtest with costs decides.

**When it breaks / common mistakes.**

- Skipping the correction because "it's only 20 assets": 190 pairs is 190 tests.
- Checking the spread on the same rows used to fit the hedge ratio (look-ahead; lecture 07).
- Treating a pass as a strategy: costs, the stability of the hedge ratio and the half-life against the holding period all come after.

**Check your understanding.**

- Q6.1. Why does the screen skip the `ALGO` column?
- Q6.2. Why fit the AENO/NWIG hedge ratio on the first half and test the spread on the second?
- Q6.3. A spread is "stationary" with a half-life of 150 steps on 600 steps of data. What does the flow say?

## Summary

- **Hurst** is the slope of log typical move against log lag: 0.5 for a random walk, below for mean reversion. Don't multiply a std-based slope by 2 (a random walk reads 1.11). On 1,000 points it ranges 0.36 to 0.59 for random walks; the premium reads 0.47.
- **Variance ratio** $VR(q) = 1 + 2\sum_k (1 - k/q)\rho_k$; below 1 means reversal at horizon $q$. Use the heteroskedasticity-robust $z^*$ (13% vs 4.8% false rejections under switching volatility). The premium's $VR(10) = 0.70$, $p = 0.0001$: short-term reversal, which is not the same as a stable mean.
- **Ljung-Box** $Q = n(n+2)\sum_k \hat\rho_k^2/(n-k)$, compared with $\chi^2_h$, tests autocorrelation at $h$ lags together. **Jarque-Bera** $\frac{n}{6}(S^2 + (K-3)^2/4)$, compared with $\chi^2_2$, tests skew and excess kurtosis. On AENO, price changes look autocorrelated and fat-tailed mostly because of scale; log returns are close to normal.
- Under the null, 5% of tests pass at 0.05 (45 of 1,000 random walks). **Benjamini-Hochberg** controls the fraction of false discoveries: 85 kept with 2 false in the planted mix, versus 138 with 40 false uncorrected.
- Algothon battery: **nothing survives BH** in any column. Pair screen: **AENO/NWIG is the only pair passing FDR 0.10**, cointegrated in both halves, with a hedge ratio that drifts from 0.65 to 0.88; with the first-half ratio, the second-half spread is a unit root.
- The flow: cointegration test, BH if screened, stationarity check, half-life, Hurst and variance ratio, then an out-of-sample backtest with costs.

## Answers

**Q0.1.** The 1-row moves are $3, -3, 3, -3$, squares 9. The 2-row moves are all 0. Ratio $0 / 18 = 0$: bouncing.

**Q0.2.** The 1-row moves are all 2 (square 4) and the 2-row moves are all 4 (square 16). Ratio $16 / 8 = 2$: every move is continued by the next one, the strongest possible trend.

**Q0.3.** $60 \times 0.05 = 3$. Finding 4 is about what luck alone gives, so the 4 are not evidence of a real relationship.

**Q0.4.** The two moves are unrelated, so half of the time they have the same direction and add up (squared size 4 times the single move's square) and half of the time they cancel (0). The average is 2 times the single move's square.

**Q1.1.** Base-4 logs of the lags are 0, 1, 2 and of the moves $0, \log_4 1.5, 2\log_4 1.5$, so the slope is $\log_4 1.5 = \ln 1.5 / \ln 4 = 0.29$.

**Q1.2.** Variance is the std squared: $\ln(C^2\tau^{2H}) = 2\ln C + 2H\ln\tau$.

**Q1.3.** After about one half-life a gap is half gone, so moves over longer horizons stop growing: the spread can't get further from its mean than its stationary spread allows.

**Q2.1.** $VR(2) = 1 + 2(1 - 1/2)(-0.2) = 0.8$. $VR(10) = 1 + 2(1 - 1/10)(-0.2) = 0.64$.

**Q2.2.** It is variance of the changes that varies over time. The null is "uncorrelated changes" (a random walk), which can hold with any pattern of variances; only the standard error of $\widehat{VR}$ changes.

**Q2.3.** A 1-step move is a 1-step move: numerator and denominator are the same variance (the sum over $k$ is empty).

**Q3.1.** Mean 0, $\sum x^2 = 8$, lag-1 products $0 + 0 + 0 = 0$, so $\hat\rho_1 = 0$.

**Q3.2.** About 18, the mean of $\chi^2_{18}$.

**Q3.3.** It squares the autocorrelations, so positive and negative ones contribute the same.

**Q4.1.** Mean 0, $m_2 = 1$, $m_3 = 0$, $m_4 = 1$: $S = 0$, $K = 1$ (thin tails, excess kurtosis $-2$).

**Q4.2.** $JB = \frac{600}{6}(0 + 1/4) = 25$, far above 5.99: significant.

**Q4.3.** Most values come from the narrow normal (a sharp centre) and a few from the wide one (long tails); relative to one normal with the same overall variance, that is more mass in the centre and the tails.

**Q5.1.** $1 - 0.95^{40} = 0.87$.

**Q5.2.** Thresholds $0.025, 0.05, 0.075, 0.10$; 0.01, 0.02 and 0.03 pass, 0.20 does not. Keep three.

**Q5.3.** Bonferroni requires every p-value to beat $0.05/1000 = 0.00005$; BH lets the $k$-th smallest beat $k \times 0.00005$, which is much looser once many small p-values pile up.

**Q5.4.** That it was the best of 190 tests, and its BH-adjusted p-value (or the number expected by luck, 9.5 at 0.05).

**Q6.1.** It is a fixed basket of the other 50, so it is mechanically tied to them; a "discovery" involving it says nothing new.

**Q6.2.** Testing on the rows used to fit the ratio is look-ahead: OLS made that spread look stationary in-sample (lecture 02b). The second half is data the ratio has not seen.

**Q6.3.** Stop: 600 steps hold only 4 half-lives, so the estimate is unreliable and ADF has little power (the function above stops when the half-life exceeds a tenth of the sample).

Next: lecture 02d, ACF, PACF and ARIMA.