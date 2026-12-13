# 04 · The Ornstein-Uhlenbeck model

Lecture 03 traded a spread with a rolling z-score: it re-estimated the spread's mean and standard deviation on every row and never said anything about *how* the spread moves. This lecture builds a model of that movement, the **Ornstein-Uhlenbeck (OU) model**, from nothing. The model gives three numbers you can trade on: the level the spread is pulled back to, how fast it comes back (the **half-life**), and how far it normally strays. All three come out of one linear regression.

The lecture opens with the model's one rule worked in small numbers (**Start here**). Sections 1 to 10 then write the rule with symbols, fit it to data and trade it.

## What you'll be able to do after this lecture

- Apply the rule "keep a fixed share of the gap, then add a shock" by hand, and read a half-life off a table.
- Write down a random walk and a mean-reverting AR(1) process, simulate both by hand for three steps, and say why the variance of one grows forever while the other's settles.
- Read the OU equation $dX_t = \theta(\mu - X_t)\,dt + \sigma\,dW_t$ symbol by symbol, including what the Brownian increment $dW_t$ is, and turn it into the AR(1) $X_t = c + \phi X_{t-1} + \varepsilon_t$ with $\phi = e^{-\theta\Delta t}$ and $c = \mu(1-\phi)$.
- Fit $c$, $\phi$ and the shock size by OLS, by hand on four rows and with `ou.fit_ou` on real data.
- Derive the half-life $h = -\ln 2/\ln\phi$, explain why the common $-\ln 2/\beta$ is too long, and say by how much.
- Derive the equilibrium variance $\sigma_\varepsilon^2/(1-\phi^2)$ and use it to build OU bands; compare them with Bollinger bands; estimate how long a trade lasts.

## What you need first

- Lecture 00, the pandas crash course (`.shift`, `.rolling`).
- Lectures 02a to 02c, statistical tests: stationarity, the ADF test, Engle-Granger, multiple testing.
- Lecture 03, pairs trading: the OLS slope $\hat\beta = \mathrm{Cov}/\mathrm{Var}$ (section 2), the spread (section 3), the rolling z-score and Bollinger bands (sections 5 and 6), the entry/exit state machine (section 7). This lecture reuses the OLS derivation instead of repeating it.
- From any intro stats course: mean, variance, the normal distribution, and the two variance rules $\mathrm{Var}(aY) = a^2\,\mathrm{Var}(Y)$ and $\mathrm{Var}(Y + Z) = \mathrm{Var}(Y) + \mathrm{Var}(Z)$ when $Y$ and $Z$ are independent.

The **Start here** section needs none of these.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from IPython.display import display

from systematic import backtest, data, orderbook, ou, signals, stats_tests, strategies

%matplotlib inline
```

## Start here: a gap that shrinks by a fixed share each row

**The problem.** Lecture 03 traded a spread that "comes back to its level". It never said how fast the spread comes back, or how far it usually gets from the level. Both questions have a number as the answer once you write down one rule for how the spread moves from one row to the next. This section works that rule with small numbers. The rest of the lecture gives it symbols, fits it to data and trades it.

**Prerequisites:** multiplying and adding. Nothing else.

**The words.**

- The **level** is the value the spread is pulled towards. Here it is 100.
- The **gap** is the spread minus the level. A spread at 108 has a gap of 8. A spread at 97 has a gap of $-3$.
- The **share kept** is the fraction of the gap that is still there one row later. It is a number between 0 and 1.
- A **shock** is a random number added on every row. It stands for whatever new buying and selling arrived on that row, and it is as likely to be negative as positive.

**The rule.**

$$
\text{new gap} = \text{share kept} \times \text{old gap} + \text{shock}
$$

### First with no shocks

Start with a gap of 8 and apply the rule with three different shares kept.

| row | gap, share kept 0.5 | gap, share kept 0.8 | gap, share kept 1 |
|---|---|---|---|
| 0 | 8 | 8 | 8 |
| 1 | 4 | 6.4 | 8 |
| 2 | 2 | 5.12 | 8 |
| 3 | 1 | 4.10 | 8 |
| 4 | 0.5 | 3.28 | 8 |

- With a share kept of 0.5 the gap halves on every row.
- With 0.8 the gap is 4.10 after 3 rows, so it takes a little over 3 rows to halve.
- With 1 the gap never shrinks. Nothing pulls this spread back.

The number of rows the gap takes to halve is the **half-life**. It is the first thing a trader wants from the model, because it says how long a trade that waits for the gap to close will take.

### Now with shocks

Three rows by hand: share kept 0.5, starting gap 8, shocks of $+1$, $-2$ and $+1$.

| row | 0.5 times the old gap | shock | new gap |
|---|---|---|---|
| 1 | 4 | $+1$ | 5 |
| 2 | 2.5 | $-2$ | 0.5 |
| 3 | 0.25 | $+1$ | 1.25 |

The gap no longer goes to 0 and stays there. Each shock pushes the spread away from the level, and the rule pulls it part of the way back. The two balance, so the spread ends up moving inside a range around the level. The share kept sets the width of that range: the closer it is to 1, the weaker the pull and the wider the range. With a share kept of exactly 1 there is no pull at all, the shocks pile up, and there is no range.

### The three numbers the rule gives a trader

| number | what it tells you | where the lecture builds it |
|---|---|---|
| the level | where the spread is heading, so which side is "high" and which is "low" | sections 2 and 4 |
| the share kept, and the half-life it implies | how long a trade takes | sections 2 and 5 |
| the usual distance from the level | how far is unusually far, so where to open a trade | sections 6 and 7 |

From section 2 on, the share kept is called the **persistence** and written $\phi$ (the Greek letter phi). The rule with symbols is called an **AR(1)**, and the **Ornstein-Uhlenbeck model** of section 3 is the same rule written for time that flows continuously. A share kept of 1 is the **random walk** of section 1, the case with nothing to trade.

**Nearest related concept:** the rolling z-score of lecture 03. The similarity: both say how far the spread is from its level, measured in usual distances. The difference: the rolling z-score re-measures the level and the usual distance on a moving window and says nothing about speed. This rule has one fixed level and one fixed usual distance, and it adds the speed.

The code below runs the rule for 200 rows with random shocks, once for each share kept, using the same shocks every time.

```python
level = 100.0
shocks = np.random.default_rng(0).normal(0.0, 1.0, 200)   # 200 random shocks; every share kept gets the same ones

paths, summary = {}, {}
for share_kept in [0.5, 0.8, 1.0]:
    gap = 8.0
    gaps = [gap]
    for shock in shocks:
        gap = share_kept * gap + shock                      # the rule
        gaps.append(gap)
    gaps = np.array(gaps)
    paths[f"share kept {share_kept}"] = level + gaps
    # Rows for a gap to halve: the number of rows that solves  share_kept ** rows = 0.5.
    half_life_rows = np.inf if share_kept == 1.0 else np.log(0.5) / np.log(share_kept)
    summary[f"share kept {share_kept}"] = {"half-life (rows)": half_life_rows,
                                            "usual distance from the level": gaps[20:].std(),
                                            "gap on the last row": gaps[-1]}
display(pd.DataFrame(summary).T.round(2))

pd.DataFrame(paths).plot(figsize=(10, 3.8), lw=0.9, title="The same 200 shocks with three different shares kept")
plt.axhline(level, color="k", lw=0.8, ls="--"); plt.xlabel("row"); plt.ylabel("spread");
```

**The code, line by line.**

- `np.random.default_rng(0).normal(0.0, 1.0, 200)` draws 200 random numbers with average 0 and typical size 1. The `0` in `default_rng(0)` is a **seed**: it makes the same 200 numbers come out on every run.
- The inner `for` loop applies the rule once per shock and stores every gap in the list `gaps`.
- `np.log(0.5) / np.log(share_kept)` is the half-life. After $n$ rows with no shocks the gap has been multiplied by the share kept $n$ times, and this is the $n$ that makes that product one half. Section 5 derives it.
- `gaps[20:].std()` is the **standard deviation** of the gap from row 20 on: the typical size of the gap. The first 20 rows are left out because they still contain the starting gap of 8.

**How to read the output.**

- Share kept 0.5: half-life 1 row, usual distance 1.15. The line stays tight around 100.
- Share kept 0.8: half-life 3.11 rows, usual distance 1.66. The pull is weaker, so the same shocks carry the spread further.
- Share kept 1: there is no half-life (the table shows `inf`, for infinite), and the line never comes back to 100. It ends 11.05 above the level. Its "usual distance" of 4.23 is not a property of the series: run it for more rows and the number keeps growing.

The first two lines are spreads you can trade back towards 100. The third is not.

**When it breaks / common mistakes.**

- **Treating a share kept of 1 as a slow version of the same thing.** It is a different kind of series: there is no level, so "far above the level" means nothing.
- **Reading the half-life as the time to close the whole gap.** After one half-life half of the gap is left, after two a quarter. With shocks arriving it never closes exactly.
- **Expecting each trade to follow the no-shock table.** The table is the average path. On any one trade the shocks can push the gap further away first.

### Check your understanding (start here)

- Q0.1. The gap is 10, the share kept is 0.7 and there are no shocks. What is the gap after 2 rows?
- Q0.2. The spread is 6 below its level, the share kept is 0.5 and the next shock is $+1$. What is the new gap?
- Q0.3. Two spreads receive the same shocks. One has a share kept of 0.6, the other 0.95. Which has the longer half-life, and which gets further from its level?
- Q0.4. Why is a spread with a share kept of 1 not something to trade back to its level?

## 1. The random walk

**The problem.** In lecture 03 the planted spread on the test rows had a mean of 2.04 while its training mean was 0.30, and the rolling z-score fired on 9.5% of rows instead of the 4.6% a fixed normal distribution gives. To say whether that is normal behaviour for a mean-reverting spread, or a sign that it isn't mean-reverting at all, you need a model of how a spread moves from one row to the next. The simplest model is the one with **no** pull back at all, and everything else is measured against it.

**Prerequisites.** None beyond the variance rules above.

### The equation

$$X_t = X_{t-1} + \varepsilon_t$$

- $X_t$ is the value of the series at row $t$ (a spread, a price). Units: price units.
- $\varepsilon_t$ is the **shock** at row $t$: a random number drawn fresh on every row from a normal distribution with mean 0 and standard deviation $\sigma_\varepsilon$, written $\varepsilon_t \sim N(0, \sigma_\varepsilon^2)$. "Drawn fresh" means the shocks are **independent**: knowing $\varepsilon_1, \dots, \varepsilon_{t-1}$ tells you nothing about $\varepsilon_t$.
- $\sigma_\varepsilon$ is the shock size, in price units per row. It is the `vol` argument of `data.random_walk`.

Each row keeps all of yesterday's value and adds a shock, so nothing pulls the series anywhere.

### Where it ends up: the variance grows with $t$

Unroll the equation by substituting it into itself: $X_t = X_{t-1} + \varepsilon_t = X_{t-2} + \varepsilon_{t-1} + \varepsilon_t = \dots = X_0 + \varepsilon_1 + \dots + \varepsilon_t$. With a fixed start $X_0$, the variance of a sum of $t$ independent shocks is the sum of their variances:

$$\mathrm{Var}(X_t) = t\,\sigma_\varepsilon^2, \qquad \text{std}(X_t) = \sqrt{t}\,\sigma_\varepsilon$$

After 100 rows with $\sigma_\varepsilon = 1$ the typical distance from the start is 10; after 400 rows it is 20. There is no level the series stays near, which is what **non-stationary** means (lecture 02a). A spread like this has no mean to trade back to.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $X_t$ | series value | value at row $t$ | starts at 100 in `data.random_walk` |
| $\varepsilon_t$ | shock | independent $N(0, \sigma_\varepsilon^2)$ draw | |
| $\sigma_\varepsilon$ | shock size | std of one shock | 1 |
| $t\,\sigma_\varepsilon^2$ | variance after $t$ rows | grows without limit | 100 at $t = 100$ |

**Nearest relative: the stock price itself.** Lecture 03's SMAH and ILVX each behave like random walks over 500 days. The similarity is the equation, because a price is also yesterday's price plus a move. The difference is that a stock's moves scale with its price level (a 2% day on a 44 stock is 0.88), so prices are closer to a random walk in **log** price, while a spread's moves don't scale with its level, which can be 0 or negative, so the plain version is the right one for spreads.

### Worked example by hand

Start at $X_0 = 0$, shocks $\varepsilon_1 = 1$, $\varepsilon_2 = -2$, $\varepsilon_3 = 0.5$: $X_1 = 0 + 1 = 1$, $X_2 = 1 - 2 = -1$, $X_3 = -1 + 0.5 = -0.5$.

```python
hand_shocks = [1.0, -2.0, 0.5]
walk_value = 0.0
for step, shock in enumerate(hand_shocks, start=1):
    walk_value = walk_value + shock          # X_t = X_{t-1} + epsilon_t
    print(f"row {step}: X = {walk_value}")

# Many random walks at once: 2,000 paths of 400 rows, shock std 1, all starting at 0.
# Each column of `shocks` is one path; the cumulative sum down the rows is the walk.
shocks = np.random.default_rng(0).normal(0.0, 1.0, size=(400, 2000))
walks = shocks.cumsum(axis=0)
for row_count in [25, 100, 400]:
    print(f"after {row_count:>3} rows: variance across paths {walks[row_count - 1].var():6.1f}   (theory t * sigma^2 = {row_count})")
```

**The code.** `data.random_walk(n_steps, start, vol, seed)` draws `n_steps` normal shocks with std `vol`, sets the first one to 0 so the series starts exactly at `start`, and returns `start + np.cumsum(price_changes)`. A cumulative sum is the unrolled equation $X_0 + \varepsilon_1 + \dots + \varepsilon_t$.

**How to read the output.** The hand example matches. Across 2,000 simulated paths the variance after 25, 100 and 400 rows is close to 25, 100 and 400, so it grows in proportion to $t$, with no ceiling.

**When it breaks / common mistakes.**

- Thinking a random walk "should come back" because its shocks have mean 0. The **expected** value stays at $X_0$, but the typical distance from it grows like $\sqrt t$.
- Calling a long stretch above the start a trend. Random walks produce long one-sided stretches by construction.

**Check your understanding.**

- Q1.1. With $\sigma_\varepsilon = 2$, what is the std of $X_{100}$ around $X_0$?
- Q1.2. Redo the hand example with shocks $-1, -1, 3$.

## 2. Adding a pull towards the mean: the AR(1)

**The problem.** A tradeable spread is not a random walk: when it is far above its usual level it tends to come down. The random walk keeps 100% of yesterday's value, so the fix is to keep only a fraction of yesterday's **distance from the mean**.

**Prerequisites.** Section 1.

### Step 1: measure from the mean

Write the gap from a fixed level $\mu$ as $X_t - \mu$.

- $\mu$ is the **long-run mean**: the level the series is pulled back to. Units: price units. In lecture 03's planted spread $\mu = 0$; in the synthetic spread below $\mu = 3$.

### Step 2: keep a fraction $\phi$ of yesterday's gap

$$X_t - \mu = \phi\,(X_{t-1} - \mu) + \varepsilon_t$$

- $\phi$ is the **persistence**: the fraction of yesterday's gap that survives to today. It has no units, and `persistence` in the code is $\phi$.
- $\varepsilon_t$ is the same independent $N(0, \sigma_\varepsilon^2)$ shock as in section 1.

What each range of $\phi$ does:

- $\phi = 1$: the gap is kept in full, and this is the random walk of section 1 (the $\mu$ terms cancel).
- $0 < \phi < 1$: the gap shrinks by the factor $\phi$ every row before the new shock lands. This is **mean reversion**. With $\phi = 0.966$ a gap of 10 becomes 9.66 on average after one row.
- $\phi = 0$: no memory at all, each row is $\mu$ plus fresh noise.
- $\phi < 0$: the gap flips sign every row (overshooting the mean). `fit_ou` reports a half-life of 0 for this.
- $\phi > 1$: the gap grows every row: an explosive series.

### Step 3: expand into a regression form

Multiply out the bracket and move the $\mu$ terms together:

$$\begin{aligned}
X_t &= \mu + \phi X_{t-1} - \phi\mu + \varepsilon_t && \text{add } \mu \text{ to both sides, expand } \phi(X_{t-1} - \mu) \\
&= \mu(1 - \phi) + \phi X_{t-1} + \varepsilon_t && \text{collect the two } \mu \text{ terms}
\end{aligned}$$

Name the constant $c = \mu(1 - \phi)$:

$$X_t = c + \phi\,X_{t-1} + \varepsilon_t$$

This is an **AR(1)** model: **a**uto**r**egressive of order 1, a regression of the series on its own value one row back. $c$ is the **intercept**. Going the other way, $\mu = c/(1 - \phi)$ whenever $\phi \ne 1$. That's the form we fit in section 4, because it is a plain straight-line regression of today on yesterday.

Why $c$ is not $\mu$: if you set $X_t = X_{t-1} = \mu$ and the shock to 0, the equation must balance, $\mu = c + \phi\mu$. Solving gives $c = \mu(1-\phi)$. With $\mu = 3$ and $\phi = 0.966$, $c = 0.103$: a small intercept can sit on top of a large mean when $\phi$ is near 1.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $\mu$ | long-run mean | level the gap is measured from | 3 (synthetic), 0 (lecture 03 pair) |
| $\phi$ | persistence | share of the gap that survives one row | 0.966 for a half-life of 20 rows |
| $c$ | intercept | $\mu(1-\phi)$ | 0.103 |
| $\varepsilon_t$ | shock | independent $N(0, \sigma_\varepsilon^2)$ | |
| $\sigma_\varepsilon$ | shock size | std of $\varepsilon_t$ | 1 |

**Nearest relative: the rolling mean of lecture 03.** The similarity is that both describe a centre the spread is compared with. The difference is that the rolling mean is a statistic recomputed from the last $w$ rows, with no claim about how the spread moves, while $\mu$ is a parameter of a model of the movement, fixed for all rows, and $\phi$ says how fast the gap to it closes.

### Worked example by hand

Same shocks as section 1 ($1, -2, 0.5$), $\mu = 0$, $\phi = 0.5$, start at $X_0 = 0$:

| Row | $\phi\,X_{t-1}$ | $\varepsilon_t$ | $X_t$ | random walk |
|---|---|---|---|---|
| 1 | $0.5 \cdot 0 = 0$ | 1 | 1 | 1 |
| 2 | $0.5 \cdot 1 = 0.5$ | $-2$ | $-1.5$ | $-1$ |
| 3 | $0.5 \cdot (-1.5) = -0.75$ | 0.5 | $-0.25$ | $-0.5$ |

The pull halves every gap before the shock is added, so the series stays nearer 0.

```python
pulled_value = 0.0
for step, shock in enumerate(hand_shocks, start=1):
    pulled_value = 0.0 + 0.5 * (pulled_value - 0.0) + shock   # X_t = mu + phi * (X_{t-1} - mu) + epsilon_t
    print(f"row {step}: X = {pulled_value}")

# The same 2,000 x 400 shocks as section 1, now with a pull: phi = 0.5 ** (1 / 20), a half-life of 20 rows.
persistence = 0.5 ** (1 / 20)
pulled = np.zeros_like(shocks)
pulled[0] = shocks[0]
for step in range(1, len(shocks)):
    pulled[step] = persistence * pulled[step - 1] + shocks[step]
print(f"\npersistence phi = {persistence:.4f}")
for row_count in [25, 100, 400]:
    print(f"after {row_count:>3} rows: variance across paths, random walk {walks[row_count - 1].var():6.1f}   with the pull {pulled[row_count - 1].var():5.1f}")

figure, charts = plt.subplots(1, 2, figsize=(12, 3), sharey=True)
charts[0].plot(walks[:, :5], lw=0.7)
charts[0].set_title("Random walk: 5 paths")
charts[1].plot(pulled[:, :5], lw=0.7)
charts[1].set_title("AR(1) with phi = 0.966 (half-life 20): same shocks")
plt.tight_layout()
```

**The code.** `data.ou_process(n_steps, half_life, mean, vol, seed)` and `ou.simulate_ou(n_steps, mean, persistence, sigma, start, seed)` both run exactly this loop:

```python
values[0] = start                         # data.ou_process starts at the mean
for step in range(1, n_steps):
    gap_yesterday = values[step - 1] - mean
    values[step] = mean + persistence * gap_yesterday + shocks[step]
```

`data.ou_process` takes a half-life and converts it with `persistence = 0.5 ** (1.0 / half_life)` (section 5 derives why); `ou.simulate_ou` takes the persistence directly.

**How to read the output.** The hand example matches. With the pull, the variance across paths stops growing: 14.4 after 100 rows and 15.5 after 400, while the random walk's reaches 101 and 401. Section 6 derives the level it settles at, $1/(1 - 0.966^2) = 14.9$.

**When it breaks / common mistakes.**

- Reading the intercept $c$ as the mean. They differ by the factor $1 - \phi$, which is 0.034 at a half-life of 20.
- Assuming $\phi$ near 1 means "nearly mean-reverting enough". At $\phi = 0.999$ the half-life is 693 rows.

**Check your understanding.**

- Q2.1. $\mu = 10$, $\phi = 0.8$, $X_{t-1} = 15$, $\varepsilon_t = 0$. What is $X_t$?
- Q2.2. Compute $c$ for $\mu = 10$ and $\phi = 0.8$, and check $c + \phi\mu = \mu$.
- Q2.3. Which value of $\phi$ turns the AR(1) into the random walk?

## 3. The continuous-time OU equation

**The problem.** Papers and textbooks write the OU model in continuous time, with a speed $\theta$ per unit of time instead of a persistence per row. Its parameters don't depend on the row length: a spread with a half-life of 2 hours has the same $\theta$ whether you sample it every minute or every hour, while $\phi$ changes. To read those sources and to convert between sampling frequencies, you need the link between the two forms.

**Prerequisites.** Section 2. A derivative $dx/dt$ and the exponential function.

### Step 1: time as a continuous variable

Let time $t$ be a real number (in rows, days or seconds) instead of a row count. Over a short interval of length $dt$, the series changes by $dX_t = X_{t+dt} - X_t$.

- $dt$ is a **small time step**, eventually taken to zero. Units: time (rows here).
- $dX_t$ is the change of the series over that step. Units: price units.

### Step 2: the pull, as a rate

Ask for the change to be proportional to the gap and to the length of the step:

$$dX_t = \theta\,(\mu - X_t)\,dt$$

- $\theta$ ("theta") is the **speed of mean reversion**. Units: 1 per unit of time. $\theta = 0.0347$ per row means the gap closes at 3.47% of its size per row at that instant.
- $\mu - X_t$ is the gap with the sign that points back to the mean: positive below the mean (push up), negative above it (push down).

This term is the **drift**: the predictable part of the change. Without any noise, write $g(t) = X_t - \mu$ for the gap. Then $dg/dt = -\theta g$, whose solution is $g(t) = g(0)\,e^{-\theta t}$ (differentiate $g(0)e^{-\theta t}$ and you get $-\theta$ times itself). The gap decays exponentially and never quite reaches 0.

### Step 3: the noise, a Brownian increment

Add a random term:

$$dX_t = \theta\,(\mu - X_t)\,dt + \sigma\,dW_t$$

- $W_t$ is a **Brownian motion** (also called a Wiener process): the continuous-time version of the random walk of section 1. It starts at $W_0 = 0$; its change over any interval of length $\Delta$ is normal with mean 0 and **variance $\Delta$**; changes over non-overlapping intervals are independent.
- $dW_t = W_{t+dt} - W_t$ is the **Brownian increment** over the step $dt$: a normal random number with mean 0, variance $dt$, so standard deviation $\sqrt{dt}$.
- $\sigma$ is the **volatility** of the noise. Units: price units per $\sqrt{\text{time}}$. It is not the same number as the per-row shock size $\sigma_\varepsilon$ of section 2; step 5 gives the conversion.

Why the variance of $dW_t$ is $dt$ and not $dt^2$: cut one unit of time into $n$ steps of length $dt = 1/n$. The total noise is the sum of $n$ independent increments. If each has variance $dt$, the sum has variance $n \cdot dt = 1$, whatever $n$ is: slicing time more finely doesn't change the noise over a fixed time. If each had standard deviation $dt$ (variance $dt^2$), the sum would have variance $n\,dt^2 = 1/n$, which goes to 0 as the steps get finer, and the noise would disappear from the model.

The whole equation is a **stochastic differential equation (SDE)**: drift times $dt$ plus volatility times a random increment. This one is the **Ornstein-Uhlenbeck process**.

### Step 4: from the SDE to the AR(1)

Sample the process every $\Delta t$ (one row, so $\Delta t = 1$ when time is counted in rows). Step 2 showed that over a time $\Delta t$ the drift shrinks the gap by the factor $e^{-\theta\Delta t}$. The noise that arrives during the interval adds a normal shock with mean 0 that is independent of the past. So the sampled series obeys

$$X_t - \mu = e^{-\theta\Delta t}\,(X_{t-1} - \mu) + \varepsilon_t$$

which is section 2's equation with

$$\phi = e^{-\theta\,\Delta t}, \qquad c = \mu\,(1 - \phi), \qquad \theta = -\frac{\ln\phi}{\Delta t}$$

The third form takes $\ln$ of both sides of the first and divides by $-\Delta t$. The shock size of the sampled series is a standard result for the OU process (it needs Itô calculus, which this course doesn't cover; we check it numerically below):

$$\sigma_\varepsilon^2 = \sigma^2\,\frac{1 - e^{-2\theta\Delta t}}{2\theta}$$

### Step 5: the small-step approximation

For a small $\theta\Delta t$, the Taylor series $e^{-x} = 1 - x + x^2/2 - \dots$ gives $\phi \approx 1 - \theta\Delta t$ and $\sigma_\varepsilon \approx \sigma\sqrt{\Delta t}$. Plugging $\phi \approx 1 - \theta\Delta t$ into section 2 gives $X_t = X_{t-1} + \theta(\mu - X_{t-1})\Delta t + \varepsilon_t$: the SDE with $dt$ replaced by $\Delta t$. Simulating an SDE this way, one small step at a time, is the **Euler-Maruyama** method.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $t$ | time | continuous, in rows | |
| $dt$, $\Delta t$ | time step | tiny step in the SDE; one row when sampling | $\Delta t = 1$ row |
| $dX_t$ | change | $X_{t+dt} - X_t$ | |
| $\theta$ | mean-reversion speed | rate at which the gap closes, per unit time | $\ln 2 / 20 = 0.0347$ per row |
| $\mu$ | long-run mean | level the drift points to | 3 |
| $W_t$ | Brownian motion | continuous random walk, $\mathrm{Var}(W_t) = t$ | |
| $dW_t$ | Brownian increment | $N(0, dt)$, independent over steps | std $\sqrt{dt}$ |
| $\sigma$ | volatility | scales the noise, per $\sqrt{\text{time}}$ | 1 |
| $\phi$ | persistence | $e^{-\theta\Delta t}$ | 0.966 |
| $\sigma_\varepsilon$ | per-row shock size | $\sigma\sqrt{(1 - e^{-2\theta\Delta t})/(2\theta)}$ | 0.983 |

**Nearest relative: Brownian motion with drift**, $dX_t = a\,dt + \sigma\,dW_t$. The similarity is that both have the same noise term and are simulated the same way, with Euler-Maruyama. The difference is that its drift $a$ is a constant, so it pushes the same way at every level and the series trends away, while the OU drift $\theta(\mu - X_t)$ changes sign at $\mu$, which is what creates a level to come back to.

### Worked example by hand

Half-life 20 rows means (section 5) $\theta = \ln 2/20 = 0.6931/20 = 0.03466$ per row. Then $\phi = e^{-0.03466} = 0.9659$, and with $\mu = 3$, $c = 3 \cdot 0.0341 = 0.102$. With $\sigma = 1$: $\sigma_\varepsilon^2 = (1 - e^{-0.06931})/0.06931 = 0.06697/0.06931 = 0.9662$, so $\sigma_\varepsilon = 0.983$. The Euler approximation would give $\phi \approx 1 - 0.03466 = 0.9653$ and $\sigma_\varepsilon \approx 1$.

Below we simulate the SDE with Euler-Maruyama on a fine grid ($dt = 0.05$ rows, 20 steps per row) for 20,000 rows, keep one value per row, and fit the AR(1) to it with `ou.fit_ou` (section 4 explains the fit). The fitted $\phi$ and shock size should match $e^{-\theta}$ and $0.983$.

```python
speed = np.log(2) / 20          # theta, per row
long_run_mean = 3.0             # mu
volatility = 1.0                # sigma in the SDE
print(f"theta = {speed:.5f}   phi = exp(-theta) = {np.exp(-speed):.4f}   c = {long_run_mean * (1 - np.exp(-speed)):.3f}")
print(f"per-row shock std from the formula: {np.sqrt(volatility**2 * (1 - np.exp(-2 * speed)) / (2 * speed)):.3f}")

# Euler-Maruyama: X_{next} = X + theta * (mu - X) * dt + sigma * sqrt(dt) * Z,  Z ~ N(0, 1)
time_step = 0.05                 # dt, in rows
steps_per_row = 20
n_rows = 20000
brownian_increments = np.random.default_rng(7).normal(0.0, np.sqrt(time_step), size=n_rows * steps_per_row)
fine_path = np.empty(n_rows * steps_per_row)
level = long_run_mean
for step, increment in enumerate(brownian_increments):
    level = level + speed * (long_run_mean - level) * time_step + volatility * increment
    fine_path[step] = level
sampled = pd.Series(fine_path[steps_per_row - 1::steps_per_row])   # one value per row

sde_fit = ou.fit_ou(sampled)
print(f"fitted on the sampled path: phi {sde_fit['persistence']:.4f}, shock std {sde_fit['sigma']:.3f}, mean {sde_fit['mean']:.2f}, half-life {sde_fit['half_life']:.1f}")
```

**How to read the output.** The SDE simulated on a fine grid and sampled once per row gives back a fitted $\phi = 0.9668$ against $e^{-\theta} = 0.9659$, a half-life of 20.5 against 20, and a shock std of 0.985 against the formula's 0.983 (the Euler shortcut $\sigma\sqrt{\Delta t}$ would say 1). The continuous model and the AR(1) are the same model seen at different time resolutions.

**When it breaks / common mistakes.**

- Mixing $\sigma$ and $\sigma_\varepsilon$. Papers quote $\sigma$ per $\sqrt{\text{time}}$; `fit_ou` returns the per-row $\sigma_\varepsilon$ (its `sigma` key).
- Converting $\theta$ between frequencies without the units. $\theta = 0.0347$ per row on daily rows is 0.0347 per day; on 5-minute bars it would be per 5 minutes.
- Simulating with Euler-Maruyama and a large step: with $\theta\Delta t$ near 1 the approximation $\phi \approx 1 - \theta\Delta t$ is poor, and above 2 it explodes.

**Check your understanding.**

- Q3.1. What are the mean and standard deviation of $dW_t$ over a step $dt = 0.04$?
- Q3.2. $\theta = 0.1$ per day and you sample daily. What is $\phi$? What would it be on 2-day rows?
- Q3.3. Why would the noise vanish if $dW_t$ had standard deviation $dt$?

## 4. Fitting the AR(1) by OLS

**The problem.** On real data you have a spread and nothing else: no $\mu$, no $\phi$, no shock size. You need to estimate them from the rows you have, and the AR(1) form of section 2 makes that a straight-line regression.

**Prerequisites.** Lecture 03, section 2 (the OLS slope and intercept). Section 2 of this lecture.

### Step 1: line every row up with the row before it

Make two columns from the spread: "yesterday" $X_{t-1}$ for rows $t = 1, \dots, n$ and "today" $X_t$ for the same rows. A spread with $n + 1$ values gives $n$ pairs. Then $X_t = c + \phi X_{t-1} + \varepsilon_t$ is a regression of today on yesterday with intercept $c$, slope $\phi$ and residual $\varepsilon_t$.

### Step 2: reuse the OLS formulas

Lecture 03 derived, from minimising the sum of squared residuals, that the slope is covariance over variance and the line passes through the point of means. With "yesterday" as the horizontal variable and "today" as the vertical one:

$$\hat\phi = \frac{\sum_t (X_{t-1} - \bar X_{\text{yest}})(X_t - \bar X_{\text{today}})}{\sum_t (X_{t-1} - \bar X_{\text{yest}})^2}, \qquad \hat c = \bar X_{\text{today}} - \hat\phi\,\bar X_{\text{yest}}$$

- $\bar X_{\text{yest}}$ is the average of the "yesterday" column (rows 0 to $n-1$) and $\bar X_{\text{today}}$ the average of the "today" column (rows 1 to $n$). They differ by the first and last values only.

### Step 3: turn $\hat c$ and $\hat\phi$ into the model's numbers

$$\hat\mu = \frac{\hat c}{1 - \hat\phi}, \qquad \hat\sigma_\varepsilon = \sqrt{\frac{1}{n - 2}\sum_t \hat\varepsilon_t^2}, \qquad \hat\varepsilon_t = X_t - \hat c - \hat\phi X_{t-1}$$

- $\hat\mu$ inverts $c = \mu(1 - \phi)$ from section 2.
- $\hat\sigma_\varepsilon$ is the residual standard deviation. The divisor $n - 2$ is the sample correction for having fitted two numbers ($c$ and $\phi$) from the same rows, the same idea as the $w - 1$ in lecture 03's rolling std.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $n$ | number of pairs | rows minus 1 | 4,999 (synthetic spread) |
| $\hat\phi$ | fitted persistence | OLS slope of today on yesterday | 0.967 (truth 0.966) |
| $\hat c$ | fitted intercept | OLS intercept | |
| $\hat\mu$ | fitted mean | $\hat c/(1 - \hat\phi)$ | 2.57 (truth 3) |
| $\hat\varepsilon_t$ | residual | today minus the fitted line | |
| $\hat\sigma_\varepsilon$ | fitted shock size | residual std, divisor $n - 2$ | 1.001 (truth 1) |

**Nearest relative: the hedge-ratio regression of lecture 03.** The similarity is the OLS formula, where the slope equals covariance over variance. The difference is that there the two columns are two different assets at the same row, while here they're the same series at two neighbouring rows, so the slope measures how much of the series carries over, not how two assets move together.

### Worked example by hand

Spread values $X = 4, 2, 2, 0, 1$ (rows 0 to 4), so $n = 4$ pairs.

| $t$ | yesterday $X_{t-1}$ | today $X_t$ | dev. yesterday | dev. today | product | dev. yesterday squared |
|---|---|---|---|---|---|---|
| 1 | 4 | 2 | 2 | 0.75 | 1.5 | 4 |
| 2 | 2 | 2 | 0 | 0.75 | 0 | 0 |
| 3 | 2 | 0 | 0 | $-1.25$ | 0 | 0 |
| 4 | 0 | 1 | $-2$ | $-0.25$ | 0.5 | 4 |
| sum | mean 2 | mean 1.25 | | | 2 | 8 |

So $\hat\phi = 2/8 = 0.25$ and $\hat c = 1.25 - 0.25 \cdot 2 = 0.75$, giving $\hat\mu = 0.75/0.75 = 1$. Residuals: $2 - (0.75 + 0.25 \cdot 4) = 0.25$, then $2 - 1.25 = 0.75$, $0 - 1.25 = -1.25$, $1 - 0.75 = 0.25$ (they sum to 0). Squared: $0.0625 + 0.5625 + 1.5625 + 0.0625 = 2.25$, divided by $n - 2 = 2$ is 1.125, so $\hat\sigma_\varepsilon = 1.061$.

```python
hand_spread = pd.Series([4.0, 2.0, 2.0, 0.0, 1.0])
spread_yesterday = hand_spread.iloc[:-1].to_numpy()
spread_today = hand_spread.iloc[1:].to_numpy()

slope_by_hand = ((spread_yesterday - spread_yesterday.mean()) * (spread_today - spread_today.mean())).sum() / (
    (spread_yesterday - spread_yesterday.mean()) ** 2).sum()
intercept_by_hand = spread_today.mean() - slope_by_hand * spread_yesterday.mean()
residuals = spread_today - intercept_by_hand - slope_by_hand * spread_yesterday
print(f"by hand:     phi {slope_by_hand:.3f}   c {intercept_by_hand:.3f}   mu {intercept_by_hand / (1 - slope_by_hand):.3f}   "
      f"shock std {np.sqrt((residuals**2).sum() / (len(residuals) - 2)):.3f}")

# The same regression with statsmodels, which is what ou.fit_ou calls.
regression = sm.OLS(spread_today, sm.add_constant(spread_yesterday)).fit()
print(f"statsmodels: c, phi = {np.round(regression.params, 3)}   shock std {np.sqrt(regression.scale):.3f}")

# ou.fit_ou refuses fewer than 10 values: four pairs is far too few to trust.
try:
    ou.fit_ou(hand_spread)
except ValueError as error:
    print("fit_ou on 5 values:", error)
```

**The code.** The core of `ou.fit_ou`, after `_check_spread` has refused NaNs, infinities, constant series and fewer than 10 values:

```python
spread_yesterday = values[:-1]
spread_today = values[1:]
regression = sm.OLS(spread_today, sm.add_constant(spread_yesterday)).fit()
intercept = float(regression.params[0])    # c
persistence = float(regression.params[1])  # phi
sigma = float(np.sqrt(regression.scale))   # shock std, divisor n - 2
```

- `values[:-1]` drops the last value (the "yesterday" column), `values[1:]` drops the first (the "today" column), so position $k$ of each holds a neighbouring pair.
- `sm.add_constant` adds a column of 1s so the regression fits an intercept $c$ as well as a slope.
- `regression.scale` is the residual variance with divisor $n - 2$.

It then computes the half-life (section 5), and, only if $|\hat\phi| < 1$, the mean `intercept / (1 - persistence)` and the equilibrium std (section 6). For $\hat\phi \ge 1$ it returns `half_life = inf`, `mean = nan` and `equilibrium_std = inf`. It refuses NaNs rather than dropping them, because dropping one would make two values that weren't next to each other look like one step.

### On a spread with a planted answer

`data.ou_process(5000, half_life=20, mean=3.0, vol=1.0)` uses $\phi = 0.5^{1/20} = 0.966$, $\mu = 3$ and $\sigma_\varepsilon = 1$. Section 6 shows the equilibrium std should then be $1/\sqrt{1 - 0.966^2} = 3.864$.

```python
planted_half_life = 20
spread = data.ou_process(5000, half_life=planted_half_life, mean=3.0, vol=1.0, seed=1)
fit = ou.fit_ou(spread)

# What the true values are, from the way data.ou_process builds the series.
true_persistence = 0.5 ** (1 / planted_half_life)
true_equilibrium_std = 1.0 / np.sqrt(1 - true_persistence**2)
pd.DataFrame({
    "true": [3.0, true_persistence, planted_half_life, 1.0, true_equilibrium_std],
    "fitted": [fit["mean"], fit["persistence"], fit["half_life"], fit["sigma"], fit["equilibrium_std"]],
}, index=["mean", "persistence", "half_life", "sigma", "equilibrium_std"]).round(3)
```

**How to read the output.** Persistence, half-life, shock size and equilibrium std land within a few percent of the truth on 5,000 rows. The mean is the least precise (2.57 against 3). A spread with a half-life of 20 stays on one side of its mean for tens of rows at a time, so 5,000 rows hold far fewer independent looks at the mean than 5,000; the error of $\hat\mu$ is about $\sigma_{\text{eq}}/\sqrt{n_{\text{eff}}}$ with an effective sample size $n_{\text{eff}}$ much smaller than $n$. The error of $\hat\mu$ is also amplified by the division by $1 - \hat\phi = 0.033$.

### The no-effect check: a random walk

A method that finds mean reversion everywhere is useless. On a random walk ($\phi = 1$) the fit should **not** report a short half-life.

```python
walk = data.random_walk(5000, seed=2)
walk_fit = ou.fit_ou(walk)
print(f"random walk: persistence = {walk_fit['persistence']:.4f}, half-life = {walk_fit['half_life']:.0f} steps")
```

**How to read the output.** The persistence comes out at 0.9996, just under 1, so the half-life is 1,547 steps: huge but finite. That is a known property of OLS on a random walk: in a finite sample the fitted $\hat\phi$ is biased below 1 (the **Dickey-Fuller bias**, the reason the ADF test of lecture 02a needs its own critical values instead of an ordinary t-test). A half-life that is a sizeable fraction of the sample length means "not mean-reverting", whatever the exact number.

**When it breaks / common mistakes.**

- Trusting $\hat\phi$ without a stationarity test. Run ADF first (lecture 02a).
- Fitting on the whole sample and then trading the same rows: the mean and std already know the future (lecture 03, section 10).
- Filling gaps by dropping NaNs. Two values that were 3 rows apart then look like one step.

**Check your understanding.**

- Q4.1. Fit $\hat\phi$ and $\hat c$ by hand for $X = 3, 1, 2, 0$.
- Q4.2. Why does `fit_ou` use $n - 2$ in the shock variance?
- Q4.3. $\hat c = 0.2$ and $\hat\phi = 0.95$. What is $\hat\mu$? If $\hat\phi$ were 0.96 instead, how much would $\hat\mu$ change?

## 5. The half-life

**The problem.** $\phi = 0.966$ and $\phi = 0.999$ look almost the same, but one spread closes half its gap in 20 rows and the other in 693. You need the persistence in a unit you can plan a trade with: rows (or days) until half of a gap is gone.

**Prerequisites.** Sections 2 and 3. Logarithm rules: $\ln(a^h) = h\ln a$.

### Step 1: the expected gap after $k$ rows

Take section 2's equation, $X_t - \mu = \phi(X_{t-1} - \mu) + \varepsilon_t$, and take the expected value given what you know at row $t-1$. The shock has mean 0, so $\mathrm{E}[X_t - \mu] = \phi\,(X_{t-1} - \mu)$. Apply the same step to the next row: the expected gap is multiplied by $\phi$ again. After $k$ rows:

$$\mathrm{E}[X_{t+k} - \mu \mid X_t] = \phi^k\,(X_t - \mu)$$

- $\mathrm{E}[\,\cdot \mid X_t]$ is the **conditional expectation**: the average over all possible future shocks, given today's value.
- $k$ is the number of rows ahead.

### Step 2: set the remaining fraction to one half and solve

The **half-life** $h$ is the $k$ at which half the gap is left:

$$\begin{aligned}
\phi^h &= \tfrac{1}{2} \\
h\,\ln\phi &= \ln\tfrac{1}{2} = -\ln 2 && \text{take } \ln \text{ of both sides; } \ln(a^h) = h\ln a \\
h &= -\frac{\ln 2}{\ln\phi} && \text{divide by } \ln\phi \text{, which is negative for } 0 < \phi < 1
\end{aligned}$$

Since $\ln\phi = -\theta\Delta t$ (section 3), this is also $h = \ln 2/(\theta\Delta t)$, or $\ln 2/\theta$ in rows. Going backwards, $\phi = 0.5^{1/h}$, which is how `data.ou_process` builds its spread.

- $h$ is in **rows**. On daily data it's days; on tick data it's ticks.
- For $\phi \ge 1$ there is no solution (the gap never shrinks) and `fit_ou` returns `inf`. For $\phi \le 0$ the gap flips sign each row and `fit_ou` returns 0.

### Step 3: the common approximation, and why it's too long

A lot of code online fits the **change** instead of the level. Subtract $X_{t-1}$ from both sides of $X_t = c + \phi X_{t-1} + \varepsilon_t$:

$$X_t - X_{t-1} = c + (\phi - 1)\,X_{t-1} + \varepsilon_t = c + \beta\,X_{t-1} + \varepsilon_t, \qquad \beta = \phi - 1$$

This is the ADF regression of lecture 02a without lags. Then it writes $h \approx -\ln 2/\beta$. Compare with the exact $h = -\ln 2/\ln\phi = -\ln 2/\ln(1 + \beta)$: the shortcut replaces $\ln(1 + \beta)$ by $\beta$. The Taylor series is $\ln(1 + \beta) = \beta - \beta^2/2 + \beta^3/3 - \dots$. For $-1 < \beta < 0$ every term is negative, so $|\ln(1 + \beta)| > |\beta|$, and dividing $\ln 2$ by the smaller number $|\beta|$ gives a **longer** half-life. The shortcut always overstates $h$, and the error grows as $\phi$ moves away from 1.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $h$ | half-life | rows until the expected gap halves | 20 (planted), 4.6 days (SMAH/ILVX) |
| $\phi$ | persistence | from the fit | 0.967 |
| $\beta$ | change-regression slope | $\phi - 1$ | $-0.033$ |
| $\theta$ | speed | $-\ln\phi$ per row | 0.034 |

**Nearest relative: the decay constant $\theta$.** The similarity is that both measure the same speed, linked by $h\,\theta = \ln 2$. The difference is that $\theta$ is a rate (per unit time, bigger is faster) and enters the SDE, while $h$ is a time (bigger is slower) and is the number you compare with your sample length and your holding period.

### Worked example by hand

$\phi = 0.9$: $\ln 0.9 = -0.10536$, so $h = 0.6931/0.10536 = 6.58$ rows. The shortcut uses $\beta = -0.1$: $0.6931/0.1 = 6.93$ rows, 5% too long. Check: $0.9^{6.58} = e^{6.58 \cdot (-0.10536)} = e^{-0.693} = 0.5$.

```python
change_slope = fit["persistence"] - 1     # "beta" in the change regression
print(f"planted spread: correct -ln2 / ln(phi) = {-np.log(2) / np.log(fit['persistence']):.2f}   "
      f"shortcut -ln2 / beta = {-np.log(2) / change_slope:.2f}")

# The error grows as the spread gets faster (phi further from 1).
for persistence in [0.99, 0.9, 0.7, 0.5]:
    correct = -np.log(2) / np.log(persistence)
    approx = -np.log(2) / (persistence - 1)
    print(f"phi = {persistence}:  correct {correct:6.2f}   approx {approx:6.2f}   ({approx / correct - 1:+.0%})")

print(f"check: 0.9 ** 6.58 = {0.9 ** 6.58:.4f}")
```

**The code.** In `fit_ou`:

```python
if persistence >= 1.0:
    half_life = np.inf            # gaps never shrink
elif persistence <= 0.0:
    half_life = 0.0               # the gap flips sign every row
else:
    half_life = float(-np.log(2.0) / np.log(persistence))
```

`ou.half_life(spread)` returns just this number from `fit_ou`.

**How to read the output.** On the planted spread the shortcut gives 20.94 against the correct 20.59, a 2% error that hardly matters. At $\phi = 0.9$ it's 5% too long, at 0.7 it's 19%, at 0.5 it's 39%, so fast spreads (half-life of a few rows, common on tick data) are where the shortcut misleads.

What should worry you: a half-life longer than about a third of your sample (you see too few round trips to trust it), or a half-life longer than you can afford to hold a position.

**When it breaks / common mistakes.**

- Using $-\ln 2/\beta$ (always too long).
- Comparing half-lives from data with different row lengths without converting to the same time unit.
- Treating the half-life as the length of a trade. It is the time for the **expected** gap to halve; section 8 measures real trades.

**Check your understanding.**

- Q5.1. $\phi = 0.8$. What is the exact half-life, and what does the shortcut give?
- Q5.2. A spread has a half-life of 10 rows. What is $\phi$?
- Q5.3. Why is the shortcut always too long, never too short, for $0 < \phi < 1$?

## 6. The equilibrium variance

**The problem.** To put entry bands at "2 standard deviations from the mean" you need the spread's standard deviation around $\mu$. The per-row shock size $\sigma_\varepsilon$ is not it: shocks pile up over many rows before the pull removes them. A random walk's variance grows forever (section 1), while a mean-reverting series' variance settles at a finite level, and that level is the one you need.

**Prerequisites.** Sections 1 and 2. The variance rules from the "What you need first" list.

### Step 1: the variance one row ahead

Take the variance of both sides of $X_t = c + \phi X_{t-1} + \varepsilon_t$:

$$\begin{aligned}
\mathrm{Var}(X_t) &= \mathrm{Var}(\phi X_{t-1} + \varepsilon_t) && \text{adding the constant } c \text{ doesn't change a variance} \\
&= \mathrm{Var}(\phi X_{t-1}) + \mathrm{Var}(\varepsilon_t) && \varepsilon_t \text{ is drawn after } X_{t-1} \text{, so they're independent} \\
&= \phi^2\,\mathrm{Var}(X_{t-1}) + \sigma_\varepsilon^2 && \mathrm{Var}(aY) = a^2\,\mathrm{Var}(Y)
\end{aligned}$$

Each row keeps the fraction $\phi^2$ of the old variance and adds $\sigma_\varepsilon^2$ of new.

### Step 2: the level where the two balance

If the series has settled, its variance is the same on every row: $\mathrm{Var}(X_t) = \mathrm{Var}(X_{t-1}) = v$. Substitute:

$$\begin{aligned}
v &= \phi^2 v + \sigma_\varepsilon^2 \\
v\,(1 - \phi^2) &= \sigma_\varepsilon^2 && \text{subtract } \phi^2 v \text{ from both sides} \\
v &= \frac{\sigma_\varepsilon^2}{1 - \phi^2} && \text{divide by } 1 - \phi^2 \text{, positive when } |\phi| < 1
\end{aligned}$$

The **equilibrium standard deviation** is its square root:

$$\sigma_{\text{eq}} = \frac{\sigma_\varepsilon}{\sqrt{1 - \phi^2}}$$

- $v$ (or $\sigma_{\text{eq}}^2$) is the **equilibrium (stationary) variance**: the variance of the spread around $\mu$ in the long run. `equilibrium_std` in the code is $\sigma_{\text{eq}}$.
- With $\phi = 1$ the denominator is 0 and there is no finite answer, which matches the random walk's ever-growing variance.

### Step 3: how fast it gets there

Starting from a fixed value, apply step 1 repeatedly: after $t$ rows $\mathrm{Var}(X_t) = \sigma_\varepsilon^2(1 + \phi^2 + \phi^4 + \dots + \phi^{2(t-1)}) = \sigma_\varepsilon^2\,(1 - \phi^{2t})/(1 - \phi^2)$, the sum of a geometric series. As $t$ grows $\phi^{2t} \to 0$ and the variance approaches $v$. With $\phi = 0.966$ it's at 94% of $v$ after 40 rows (two half-lives) and 99.9% after 100.

In continuous time (section 3) the same quantity is $\sigma^2/(2\theta)$: substitute $\phi = e^{-\theta\Delta t}$ and section 3's $\sigma_\varepsilon^2$ and the $(1 - e^{-2\theta\Delta t})$ terms cancel.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $v$ | equilibrium variance | $\sigma_\varepsilon^2/(1 - \phi^2)$ | 14.93 for $\phi = 0.966$, $\sigma_\varepsilon = 1$ |
| $\sigma_{\text{eq}}$ | equilibrium std | $\sqrt v$ | 3.864 (planted), 2.27 (SMAH/ILVX) |
| $\sigma_\varepsilon$ | shock size | per-row std of $\varepsilon_t$ | 1 |

**Nearest relative: the rolling std of lecture 03.** The similarity is that both estimate how far the spread strays from its centre, and both feed a z-score. The difference is that the rolling std is measured on the last $w$ rows around a moving centre, so with a window of a few half-lives it misses part of the slow swings and comes out smaller, while $\sigma_{\text{eq}}$ is a model property, one constant for all rows, covering swings of every length.

### Worked example by hand

$\phi = 0.9$, $\sigma_\varepsilon = 1$: $1 - 0.81 = 0.19$, $v = 1/0.19 = 5.26$, $\sigma_{\text{eq}} = 2.29$. Even though each shock has std 1, the spread typically sits 2.29 from its mean, because each shock's effect lasts several rows.

```python
print(f"phi = 0.9, shock std 1: equilibrium std {1 / np.sqrt(1 - 0.9**2):.2f}")
persistence_planted = 0.5 ** (1 / 20)   # phi for a half-life of 20 rows
print(f"phi = {persistence_planted:.4f}: equilibrium variance {1 / (1 - persistence_planted**2):.2f}, "
      f"std {1 / np.sqrt(1 - persistence_planted**2):.3f}")

# Section 2's 2,000 paths: variance across paths vs the formula sigma^2 (1 - phi^(2t)) / (1 - phi^2).
for row_count in [20, 40, 100, 400]:
    theory = (1 - persistence_planted ** (2 * row_count)) / (1 - persistence_planted**2)
    print(f"after {row_count:>3} rows: simulated variance {pulled[row_count - 1].var():5.2f}   formula {theory:5.2f}")

print(f"\nplanted spread: sample std {spread.std():.3f}   fitted equilibrium_std {fit['equilibrium_std']:.3f}   true {true_equilibrium_std:.3f}")
```

**How to read the output.** The simulated variance across 2,000 paths follows the formula and levels off near 14.93; the differences (14.69 against 14.00 at 40 rows, 15.49 against 14.93 at 400) are about the sampling error of a variance estimated from 2,000 paths, $14.93\sqrt{2/2000} \approx 0.5$. On the planted spread, the plain sample std, the fitted `equilibrium_std` and the true $\sigma_{\text{eq}}$ agree to within a few percent.

### Using it: simulate from the fit and compare

If the OU model describes your spread, a fake spread made from the fitted numbers should look like the real one. `ou.simulate_ou` takes the fit's `mean`, `persistence` and `sigma`: the **shock** std $\sigma_\varepsilon$, not $\sigma_{\text{eq}}$. Refit the fake path and you should get similar numbers back.

```python
simulated = ou.simulate_ou(len(spread), fit["mean"], fit["persistence"], fit["sigma"], seed=3)
refit = ou.fit_ou(simulated)

figure, charts = plt.subplots(1, 2, figsize=(13, 3), sharey=True)
spread.plot(ax=charts[0], title="The spread we fitted", lw=0.7)
simulated.plot(ax=charts[1], title="Simulated from the fit", lw=0.7, color="C1")
plt.tight_layout()

pd.DataFrame({"fit": fit, "refit of simulated": refit}).round(3)
```

**How to read the output.** The fake spread looks like the real one and gives similar numbers. The refit's half-life (17.9 against 20.6) shows how much two samples of 5,000 rows from the same model can differ. On real data this comparison is where a bad fit shows: big jumps (fat tails) in the real spread that the simulated one never has, or a real spread that drifts while the simulated one doesn't.

**When it breaks / common mistakes.**

- Passing `equilibrium_std` to `simulate_ou` as the shock size. With $\phi = 0.966$ that's 3.9 times too big, and the paths come out 3.9 times too wide.
- Building bands from $\sigma_\varepsilon$ instead of $\sigma_{\text{eq}}$: the bands are far too narrow and fire constantly.
- Expecting the equilibrium std on a short sample. Over a few half-lives the spread hasn't explored its full range, so the sample std comes out smaller.

**Check your understanding.**

- Q6.1. $\phi = 0.8$ and $\sigma_\varepsilon = 3$. What is $\sigma_{\text{eq}}$?
- Q6.2. Which step of the derivation needs $\varepsilon_t$ independent of $X_{t-1}$?
- Q6.3. What happens to $\sigma_{\text{eq}}$ as $\phi \to 1$ with $\sigma_\varepsilon$ fixed?

## 7. OU bands vs Bollinger bands

**The problem.** Lecture 03 built Bollinger bands from a rolling mean and std; on its planted pair $|z| > 2$ fired on 9.5% of rows instead of the 4.6% a normal distribution gives. The OU fit gives a second way to set bands, from constants. You need to know how the two differ before choosing one.

**Prerequisites.** Section 6. Lecture 03, sections 4 to 6.

### The OU bands

$$\text{upper entry} = \mu + k\,\sigma_{\text{eq}}, \qquad \text{lower entry} = \mu - k\,\sigma_{\text{eq}}, \qquad z^{\text{OU}}_t = \frac{X_t - \mu}{\sigma_{\text{eq}}}$$

- $\mu$ and $\sigma_{\text{eq}}$ are fitted **once** on a training block and then held constant.
- $k$ is the band width in equilibrium stds (`entry_std` in `ou.ou_bands`, 2 here). An exit level uses `exit_std` the same way.
- $z^{\text{OU}}_t$ is the **OU z-score** (`ou.ou_zscore`). As in lecture 03, section 6, "outside the band" and "$|z^{\text{OU}}_t| > k$" are the same condition.

| | Bollinger (lecture 03) | OU |
|---|---|---|
| centre | rolling mean $m_t$ of the last $w$ rows | fitted $\mu$, constant |
| width | rolling std $\sigma_t$ | $\sigma_{\text{eq}}$, constant |
| warm-up NaNs | first $w - 1$ rows | none |
| largest possible $\lvert z \rvert$ | $(w-1)/\sqrt w$ | no limit |
| follows a shift in the mean | yes, with a lag of about $w$ rows | no, until you refit |

**Nearest relative: Bollinger bands.** The similarity is that both are "centre plus or minus $k$ stds" and both turn into a z-score threshold. The difference is in the table above. If the spread is OU with a fixed mean, the OU bands use the right centre and width; if the mean drifts, only the rolling bands follow.

We fit the OU bands on the first half of the synthetic spread and draw both band types on the second half (no look-ahead: the Bollinger bands at each row only use earlier rows).

```python
train_spread = spread.iloc[:2500]
test_spread = spread.iloc[2500:]

ou_levels = ou.ou_bands(train_spread, entry_std=2.0, exit_std=0.0)
print({name: round(value, 3) for name, value in ou_levels.items()})
# Bollinger is rolling, so it can be computed on the whole series: each row only uses the past.
rolling_bands = signals.bollinger_bands(spread, window=50, n_std=2.0).iloc[2500:]

zoom = slice(2500, 3300)   # 800 rows, so the lines are readable
chart = test_spread.loc[zoom].plot(figsize=(12, 4), color="0.4", lw=0.8, label="spread")
rolling_bands.loc[zoom, ["upper", "lower"]].plot(ax=chart, color="C0", lw=1, legend=False)
for level_name in ["upper_entry", "lower_entry"]:
    chart.axhline(ou_levels[level_name], color="C3", ls="--", lw=1.2)
chart.axhline(ou_levels["mean"], color="C3", lw=0.8)
chart.set_title("Test period: Bollinger bands (blue, rolling 50) vs OU bands (red dashed, fitted on train)");
```

```python
# How often is the spread outside each set of bands on the test period?
outside_ou = ((test_spread > ou_levels["upper_entry"]) | (test_spread < ou_levels["lower_entry"])).mean()
outside_bollinger = ((test_spread > rolling_bands["upper"]) | (test_spread < rolling_bands["lower"])).mean()
print(f"outside OU bands:        {outside_ou:.1%}")
print(f"outside Bollinger bands: {outside_bollinger:.1%}")
```

**The code.** `ou.ou_bands(spread, entry_std, exit_std)` calls `fit_ou`, refuses a non-mean-reverting fit, and returns `mean + entry_std * equilibrium_std` and `mean - entry_std * equilibrium_std` (plus the exit levels). `ou.ou_zscore(spread, fit)` is one line, `(spread - fit["mean"]) / fit["equilibrium_std"]`.

**How to read the output.** For a normal distribution 4.6% of values lie more than 2 stds from the mean. The OU bands put 6.2% of test rows outside, close to that, because their width is the long-run std. The Bollinger bands put 10.8% outside, because a 50-row window is only 2.5 half-lives, so the rolling mean partly follows the spread and the rolling std misses the slow swings and comes out too small. The chart shows the rolling bands tracking the spread while the OU bands stay flat.

**When it breaks / common mistakes.**

- Fitting the OU bands on the rows you then trade (look-ahead).
- Keeping OU bands for months on real data without refitting. If $\mu$ shifts, the z-score stays on one side.
- Comparing hit rates of the two band types without matching the entry level: 2 OU stds and 2 rolling stds are different distances.

**Check your understanding.**

- Q7.1. $\mu = 3$, $\sigma_{\text{eq}} = 3.9$, $k = 2$. Where are the entry bands?
- Q7.2. Why do the Bollinger bands put more rows outside than the OU bands on this spread?

## 8. A band strategy and the expected holding time

**The problem.** With the OU z-score you can run lecture 03's state machine: short when $z^{\text{OU}}_t > 2$, close when it's back at 0; long when it's below $-2$, close at 0. Before trading, you also want to know how long a trade lasts: it decides how long your money is tied up and how many trades fit in your data.

**Prerequisites.** Section 5. Lecture 03, section 7 (the state machine).

### Step 1: the expected z-score after $k$ rows

Divide section 5's step 1 by the constant $\sigma_{\text{eq}}$: the expected OU z-score after $k$ rows is $\phi^k$ times today's,

$$\mathrm{E}[z^{\text{OU}}_{t+k} \mid z^{\text{OU}}_t] = \phi^k\,z^{\text{OU}}_t = 0.5^{k/h}\,z^{\text{OU}}_t$$

The second form uses $\phi = 0.5^{1/h}$ from section 5.

### Step 2: solve for the time from entry to exit

Enter at $z_{\text{in}}$ and exit at $z_{\text{out}}$ (both positive, $z_{\text{out}} < z_{\text{in}}$). Set the expected z-score equal to the exit level:

$$\begin{aligned}
0.5^{k/h}\,z_{\text{in}} &= z_{\text{out}} \\
\frac{k}{h}\,\ln 0.5 &= \ln\frac{z_{\text{out}}}{z_{\text{in}}} && \text{divide by } z_{\text{in}} \text{, take } \ln \\
k &= h\,\log_2\frac{z_{\text{in}}}{z_{\text{out}}} && \text{multiply by } h/\ln 0.5 \text{ and use } \log_2 a = \ln a/\ln 2
\end{aligned}$$

- $k$ is the **expected holding time** in rows (`ou.expected_holding_time(entry_std, exit_std, half_life)`).
- $\log_2(z_{\text{in}}/z_{\text{out}})$ counts the halvings: from 2 to 0.5 is two halvings, so two half-lives.
- With $z_{\text{out}} = 0$ the formula gives infinity: the expected path halves forever and never reaches 0. Real paths cross 0 because of the noise. For a ballpark, plug in a small exit such as 0.25.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $z_{\text{in}}$ | entry level | OU z-score at which a trade opens | 2 |
| $z_{\text{out}}$ | exit level | OU z-score at which it closes | 0 (strategy), 0.25 (formula) |
| $k$ | expected holding time | $h\log_2(z_{\text{in}}/z_{\text{out}})$ | 60 rows for $h = 20$, 2 to 0.25 |

**Nearest relative: the half-life.** The similarity is that both are times derived from $\phi$. The difference is that the half-life is the time for **one** halving of any gap, while the holding time is the number of halvings your entry and exit levels require, times the half-life.

### Worked example by hand

$h = 20$: from 2 to 1 is one halving, 20 rows; from 2 to 0.5 is $\log_2 4 = 2$ halvings, 40 rows; from 2 to 0.25 is $\log_2 8 = 3$ halvings, 60 rows.

```python
print("expected holding times for h = 20:", [ou.expected_holding_time(2.0, exit_level, 20) for exit_level in [1.0, 0.5, 0.25]])

train_fit = ou.fit_ou(train_spread)
test_zscore = ou.ou_zscore(test_spread, train_fit)                         # fitted on train only
test_positions = strategies.band_state_machine(test_zscore, entry=2.0, exit=0.0)   # lecture 03, section 7

# The spread is the price of the portfolio (+1 A, -hedge B), so we backtest it as one "asset".
# run_backtest shifts positions by one row inside, so row t's decision earns the move from t to t+1.
# Costs are 0 here: cost_bps is a % of price, and a spread's "price" can be near 0 or negative.
result = backtest.run_backtest(test_spread, test_positions, cost_bps=0.0)

figure, charts = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
test_zscore.plot(ax=charts[0], lw=0.7, color="0.4", title="OU z-score (test) and position")
test_positions.plot(ax=charts[0], color="C3", lw=1.2)
result["equity"].plot(ax=charts[1], title="Cumulative PnL of the band strategy (no costs)")
plt.tight_layout()
print(f"test PnL: {result['pnl'].sum():.1f}")
```

```python
# A new trade starts on every row where the position goes from 0 to non-zero.
in_trade = test_positions != 0
trade_number = (in_trade & ~in_trade.shift(1, fill_value=False)).cumsum()
trade_lengths = in_trade.groupby(trade_number[in_trade]).sum()

print(f"half-life fitted on train: {train_fit['half_life']:.1f}")
print(f"number of trades:          {len(trade_lengths)}")
print(f"median trade length:       {trade_lengths.median():.0f} steps")
print(f"longest trade:             {trade_lengths.max():.0f} steps")
print(f"expected (2 -> 0.25 std):  {ou.expected_holding_time(2.0, 0.25, train_fit['half_life']):.0f} steps")
```

**The code.** `strategies.band_state_machine(score, entry, exit)` is the loop from lecture 03, section 7. Here `exit=0.0`, so a short closes once $z^{\text{OU}}_t \le 0$. The trade counter marks the rows where `in_trade` switches on, numbers them with a cumulative sum, and counts the rows per number. `ou.expected_holding_time` is one line, `half_life * np.log2(entry_std / exit_std)`, after refusing $z_{\text{out}} \le 0$ or $z_{\text{out}} \ge z_{\text{in}}$.

**How to read the output.** The strategy makes money on the test half, as it should on a planted OU spread. The formula's ballpark of 60 rows gets the order of magnitude, but the median real trade is shorter: the noise often carries the spread across the mean before the **expected** path would arrive. The longest trade is several times the median, because some paths drift further away first. Size positions for the long trades, not the typical one.

(For the best entry and exit levels, the topic is "optimal stopping for OU processes", e.g. Leung and Li. It's beyond this course.)

**When it breaks / common mistakes.**

- Using the expected holding time as a timeout. It's an average for the average path.
- Putting an exit of exactly 0 into the formula, which gives an infinite time.
- Charging costs as basis points of a spread's "price": the spread can be near 0 or negative. Charge costs on the two legs, as section 9 does.

**Check your understanding.**

- Q8.1. $h = 5$ days, entry 2, exit 0.5. What is the expected holding time?
- Q8.2. Why is the median real trade shorter than the formula's ballpark?

## 9. Real data: an Algothon pair

**The problem.** On real data none of the numbers are planted. We pick a pair, fit the OU model on the training days only, and check on the untouched test days whether the fitted half-life and the trade survive.

**Prerequisites.** Lectures 02b and 02c (Engle-Granger, multiple testing). Lecture 03, section 13 (the same screen). Sections 4 to 8.

We screen all 1,225 pairs of the 50 Algothon stocks with `stats_tests.find_cointegrated_pairs` on the first 350 days, exactly as in lecture 03, and keep the last 150 days for testing.

```python
panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv")
stocks = panel.drop(columns="ALGO")                # ALGO is an index of the others
train_prices, test_prices = stocks.iloc[:350], stocks.iloc[350:]

screen = stats_tests.find_cointegrated_pairs(train_prices, fdr=0.10)
print(f"{len(screen)} pairs tested, {(screen['p_value'] < 0.05).sum()} with p < 0.05, "
      f"{screen['passes_fdr'].sum()} surviving the FDR correction")
print(f"Bonferroni cut-off for 5% overall: p < {0.05 / len(screen):.1e}")
screen.head(5).round(6)
```

> ⚠️ **Read this before getting excited.** With 1,225 pairs you'd expect about 61 to pass $p < 0.05$ by pure luck, and 67 do. The best p-value does **not** pass a Bonferroni correction (0.05 divided by the number of tests), and no pair survives the false-discovery-rate correction. So we can't claim this pair is cointegrated; it's the best candidate. The test period is the honest check.

```python
stock_a, stock_b = screen.loc[0, "asset_a"], screen.loc[0, "asset_b"]

# Hedge ratio and OU fit on train only.
hedge_ratio = signals.ols_hedge_ratio(train_prices[stock_a], train_prices[stock_b])
pair_spread = signals.make_spread(stocks[stock_a], stocks[stock_b], hedge_ratio)
pair_fit = ou.fit_ou(pair_spread.iloc[:350])
print(f"{stock_a} - {hedge_ratio:.3f} * {stock_b}")
print({name: round(value, 3) for name, value in pair_fit.items()})

# The honest checks on the test period.
test_check = stats_tests.engle_granger_test(test_prices[stock_a], test_prices[stock_b])
print(f"test-period Engle-Granger p-value: {test_check['p_value']:.3f}")
print(f"test-period half-life (refit):     {ou.half_life(pair_spread.iloc[350:]):.1f} days")
```

**How to read the output.** The training fit says SMAH $- 1.449\,$ILVX has $\hat\phi = 0.859$, a half-life of 4.56 days and an equilibrium std of 2.27. Refit on the test days alone, the half-life is 6.2 days: still a few days, which is encouraging. But the Engle-Granger p-value on the 150 test days is 0.139, not below 0.05. That doesn't show the pair broke (150 rows is little data for that test), but you can't call it confirmed either.

Now trade it on the test period. The spread is $+1$ share of A and $-\hat\beta$ shares of B (lecture 03, section 8); we hold 100 spreads, give `run_backtest` the two real prices and two position columns, and charge 5 bps on each leg.

```python
pair_zscore = ou.ou_zscore(pair_spread.iloc[350:], pair_fit)
spread_position = strategies.band_state_machine(pair_zscore, entry=2.0, exit=0.0)   # +1 = long the spread
leg_positions = pd.DataFrame({
    stock_a: 100 * spread_position,                           # 100 shares of A per unit of spread
    stock_b: -100 * hedge_ratio * spread_position,            # short hedge_ratio times as many of B
})
pair_result = backtest.run_backtest(test_prices[[stock_a, stock_b]], leg_positions, cost_bps=5)

figure, charts = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
pair_zscore.plot(ax=charts[0], lw=0.8, color="0.4", title=f"{stock_a}/{stock_b} OU z-score on the test period")
spread_position.plot(ax=charts[0], color="C3")
pair_result["equity"].plot(ax=charts[1], title="Cumulative PnL, 5 bp costs")
plt.tight_layout()
pd.Series(backtest.performance_metrics(pair_result["pnl"])).round(3).to_frame("value")
```

**How to read the output.** Whatever the PnL says, 150 days and one pair chosen out of 1,225 is not evidence of an edge. The pair was chosen **because** it looked best on the training period, and part of that was luck. Lecture 03, section 13 ran the control group on this same screen and found the bottom-20 pairs did better than the top-20, so the screen's ranking is not what makes money on this data. Lectures 06 and 07 cover how to tell a real edge from luck (e.g. `backtest.bootstrap_sharpe_ci`).

**Check your understanding.**

- Q9.1. The training half-life is 4.56 days. With entry 2 and exit 0.5, about how long should a trade last?
- Q9.2. Why is a test-period Engle-Granger p-value of 0.139 not proof that the pair broke?

## 10. Real data: the Prosperity basket premium

**The problem.** The basket premium from lecture 01, $\text{basket} - (6\,\text{CROISSANTS} + 3\,\text{JAMS} + 1\,\text{DJEMBES})$ with `PICNIC_BASKET1` as the basket, on 2,000 ticks, should mean-revert in principle: the basket is worth its contents. Does the OU fit see that on one day of data?

**Prerequisites.** Lecture 01 (mid prices), lecture 02a (ADF), sections 4 to 6.

```python
book_path = data.SAMPLE_DIR / "prosperity_basket_day.csv"
products = ["PICNIC_BASKET1", "CROISSANTS", "JAMS", "DJEMBES"]
mids = pd.DataFrame({product: orderbook.mid_price(data.load_order_book(book_path, product)) for product in products})
premium = signals.basket_spread(mids, {"CROISSANTS": 6, "JAMS": 3, "DJEMBES": 1}, etf_column="PICNIC_BASKET1")

premium_fit = ou.fit_ou(premium)
print({name: round(value, 4) for name, value in premium_fit.items()})
print(f"ADF p-value: {stats_tests.adf_test(premium)['p_value']:.2f}   sample length: {len(premium)} ticks")

premium_simulated = ou.simulate_ou(len(premium), premium_fit["mean"], premium_fit["persistence"],
                                   premium_fit["sigma"], start=premium.iloc[0], seed=4)
premium_simulated.index = premium.index
chart = premium.plot(figsize=(12, 3), label="real premium")
premium_simulated.plot(ax=chart, label="simulated from the OU fit", alpha=0.7)
chart.legend();
```

**How to read the output.** Be honest about this one:

- The half-life is 257 ticks on a sample of 2,000 ticks: under 8 half-lives, so the fit has very few round trips to learn from.
- The ADF test can't reject a random walk ($p = 0.72$). There is no evidence the premium mean-reverts **on this window**.
- The persistence 0.9973 is just under 1, which is what a random walk gives in a finite sample (section 4's no-effect check gave 0.9996).

So these OU numbers are not something to trade on. It doesn't mean basket arbitrage fails in Prosperity (the fair value is real, so the premium can't wander off forever). It means 2,000 ticks of one day aren't enough to see it, and the premium may have a drifting mean that a fixed-mean OU model doesn't capture.

**Check your understanding.**

- Q10.1. Using the rule "half-life under a third of the sample", is 257 ticks on 2,000 ticks acceptable? Is that enough on its own?

## How to read the output of `fit_ou`

| Key | Symbol | What to look at |
|---|---|---|
| `persistence` | $\hat\phi$ | Must be clearly below 1. 0.99 and 1.00 are hard to tell apart without a lot of data; run ADF. |
| `half_life` | $h$ | In **rows**. You want many half-lives in your data (at least 10 to 20), and short enough that a trade closes before you need the money. `inf` means not mean-reverting. |
| `mean` | $\hat\mu$ | The level to trade around. The least precise number when the half-life is long. |
| `sigma` | $\hat\sigma_\varepsilon$ | The shock size per row. This is what you pass to `simulate_ou`. |
| `equilibrium_std` | $\sigma_{\text{eq}}$ | The long-run spread around the mean. Bands and z-scores are built from this. |

## Common mistakes

- **Fitting on the whole sample, then trading the same sample.** Fit on train, trade on test (sections 8 and 9).
- **A half-life longer than your data.** A half-life of 800 on 2,000 rows means about two round trips: the estimate is mostly noise. A random walk gives a big but finite half-life (section 4).
- **Mixing units.** The half-life is in rows. A "half-life of 5" from tick data is not 5 days.
- **Using $-\ln 2/\beta$.** Always too long; use $-\ln 2/\ln\phi$ (section 5).
- **Passing `equilibrium_std` to `simulate_ou`.** The simulator takes the per-row shock `sigma` (section 6).
- **Confusing $\sigma$ (SDE, per $\sqrt{\text{time}}$) with $\sigma_\varepsilon$ (per row).** Section 3 gives the conversion.
- **Trusting a fixed mean on real data.** Real spreads drift. Refit regularly (walk-forward, lecture 07), or use rolling bands.

## Summary

- A random walk $X_t = X_{t-1} + \varepsilon_t$ has variance $t\,\sigma_\varepsilon^2$, growing forever; it has no mean to trade back to.
- The AR(1) $X_t - \mu = \phi(X_{t-1} - \mu) + \varepsilon_t$, or $X_t = c + \phi X_{t-1} + \varepsilon_t$ with $c = \mu(1-\phi)$, keeps a fraction $\phi$ of the gap each row.
- The OU SDE $dX_t = \theta(\mu - X_t)\,dt + \sigma\,dW_t$ sampled every $\Delta t$ is that AR(1), with $\phi = e^{-\theta\Delta t}$; $dW_t$ is a normal increment with variance $dt$.
- OLS of today on yesterday fits $c$ and $\phi$; $\hat\mu = \hat c/(1 - \hat\phi)$ and the shock size is the residual std. On a random walk the fit gives $\hat\phi$ just under 1, not 1.
- The half-life is $h = -\ln 2/\ln\phi$; the shortcut $-\ln 2/\beta$ is always too long (5% at $\phi = 0.9$, 39% at $\phi = 0.5$).
- The equilibrium std $\sigma_\varepsilon/\sqrt{1 - \phi^2}$ sets OU bands, which are constant; Bollinger bands are rolling. On the planted spread the OU bands put 6.2% of rows outside $\pm 2$, the Bollinger bands 10.8%.
- The expected holding time is $h\log_2(z_{\text{in}}/z_{\text{out}})$; real trades vary a lot around it.
- On real data: the best Algothon pair has a half-life of a few days on both train and test but is not confirmed by Engle-Granger on the test days; the Prosperity premium is not stationary on its 2,000 ticks ($p = 0.72$), so its OU numbers aren't tradeable.

## Answers

**Q0.1.** $10 \times 0.7 = 7$, then $7 \times 0.7 = 4.9$.

**Q0.2.** The old gap is $-6$, so the new gap is $0.5 \times (-6) + 1 = -2$.

**Q0.3.** The one with 0.95, for both. A weaker pull takes longer to halve a gap and lets the same shocks carry the spread further.

**Q0.4.** Nothing pulls it back. Its gap is expected to stay where it is, so a position that waits for the gap to close has no reason to make money.

**Q1.1.** $\sqrt{100} \cdot 2 = 20$.

**Q1.2.** $X_1 = -1$, $X_2 = -2$, $X_3 = 1$.

**Q2.1.** $X_t = 10 + 0.8 \cdot (15 - 10) = 14$.

**Q2.2.** $c = 10 \cdot 0.2 = 2$; $2 + 0.8 \cdot 10 = 10 = \mu$.

**Q2.3.** $\phi = 1$: the $\mu$ terms cancel and $X_t = X_{t-1} + \varepsilon_t$.

**Q3.1.** Mean 0, variance 0.04, standard deviation $\sqrt{0.04} = 0.2$.

**Q3.2.** $\phi = e^{-0.1} = 0.905$ on daily rows; $e^{-0.2} = 0.819$ on 2-day rows. $\theta$ is the same; $\phi$ depends on the row length.

**Q3.3.** Over one unit of time cut into $n$ steps, the variance of the sum would be $n \cdot dt^2 = 1/n$, which goes to 0 as the steps shrink.

**Q4.1.** Yesterday $3, 1, 2$ (mean 2), today $1, 2, 0$ (mean 1). Deviations $1, -1, 0$ and $0, 1, -1$; products $0, -1, 0$, sum $-1$; squares sum 2. $\hat\phi = -0.5$, $\hat c = 1 - (-0.5)(2) = 2$. (A negative $\hat\phi$: on three pairs this is noise, and `fit_ou` would refuse fewer than 10 values anyway.)

**Q4.2.** Two numbers ($c$ and $\phi$) were fitted from the same rows, which makes the residuals a bit smaller than the true shocks on average; dividing by $n - 2$ corrects that.

**Q4.3.** $\hat\mu = 0.2/0.05 = 4$. With $\hat\phi = 0.96$: $0.2/0.04 = 5$. A change of 0.01 in $\hat\phi$ moves $\hat\mu$ by 25%.

**Q5.1.** Exact: $0.6931/0.2231 = 3.11$ rows. Shortcut: $0.6931/0.2 = 3.47$ rows.

**Q5.2.** $\phi = 0.5^{1/10} = 0.933$.

**Q5.3.** For $-1 < \beta < 0$ every term of $\ln(1+\beta) = \beta - \beta^2/2 + \dots$ is negative, so $|\ln(1 + \beta)| > |\beta|$; dividing $\ln 2$ by the smaller $|\beta|$ gives a bigger number.

**Q6.1.** $3/\sqrt{1 - 0.64} = 3/0.6 = 5$.

**Q6.2.** The second line, $\mathrm{Var}(\phi X_{t-1} + \varepsilon_t) = \mathrm{Var}(\phi X_{t-1}) + \mathrm{Var}(\varepsilon_t)$. Without independence a covariance term $2\phi\,\mathrm{Cov}(X_{t-1}, \varepsilon_t)$ would appear.

**Q6.3.** $1 - \phi^2 \to 0$, so $\sigma_{\text{eq}} \to \infty$: the random walk's unbounded variance.

**Q7.1.** $3 \pm 2 \cdot 3.9$: upper 10.8, lower $-4.8$.

**Q7.2.** The 50-row window is only 2.5 half-lives: the rolling mean partly follows the spread and the rolling std misses the slow swings, so it's smaller than $\sigma_{\text{eq}}$ and the bands are narrower.

**Q8.1.** $5 \cdot \log_2(2/0.5) = 5 \cdot 2 = 10$ days.

**Q8.2.** The formula follows the expected path, which approaches 0 ever more slowly. Individual paths have noise of size $\sigma_\varepsilon$ per row on top, which often carries them across the exit level early.

**Q9.1.** $4.56 \cdot \log_2 4 = 9.1$ days.

**Q9.2.** With 150 rows the test has little power: a truly cointegrated pair can easily give $p > 0.05$ on so few rows. A high p-value means "not shown", not "shown false".

**Q10.1.** $2000/3 = 667$, so 257 passes that rule. It's not enough on its own: the ADF test can't reject a random walk ($p = 0.72$), and $\hat\phi = 0.9973$ is what a random walk gives in a finite sample.

Next: lecture 05, Basket and ETF arbitrage.