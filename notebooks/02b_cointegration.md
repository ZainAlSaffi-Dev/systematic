# 02b · Cointegration

Single prices are random walks (lecture 02a): they have no level they come back to, so you can't mean-revert them. But two or more random walks can be tied together so that some mix of them, say $A_t - \beta B_t$, is stationary. That mix is the spread every pairs and basket trade in this course is built on, and the property is called **cointegration**. This lecture shows why the obvious way to find such a mix (a regression of one price on the other) is badly misleading on its own, then builds the two standard tests: Engle-Granger for two assets and Johansen for several.

The lecture opens with the idea itself on six rows of made-up prices (**Start here**). Sections 1 to 3 then build the tests.

## What you'll be able to do after this lecture

- Say what cointegration is using a small table of prices, and tell it apart from two prices that only rose over the same period.
- Explain spurious regression, and show by simulation that a regression of one independent random walk on another reports a "significant" slope most of the time.
- Define cointegration, and run the two-step Engle-Granger test by hand and with `engle_granger_test`.
- Explain why Engle-Granger needs stricter critical values than plain ADF, and show the difference by simulation.
- Derive the vector error-correction model from a VAR, write $\Pi = \alpha\beta^\top$, and say what the rank of $\Pi$ means.
- Compute Johansen trace statistics from eigenvalues by hand, apply the sequential rule, and read `johansen_test`'s output, including when its rank should not be trusted.

## What you need first

- Lecture 02a: hypothesis tests, stationarity, the unit root, ADF and KPSS. This lecture uses the ADF statistic and the Dickey-Fuller distribution without re-deriving them.
- Least squares regression: we restate the slope formula; lecture 03 derives it from scratch.
- Matrices: multiplying a matrix by a vector. We explain rank and eigenvalues when they appear.

The **Start here** section needs none of these.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from systematic import data, orderbook
from systematic import stats_tests as st

%matplotlib inline
```

## Start here: two prices that wander, and a mix of them that doesn't

**The problem.** A pairs trade needs a spread with a level it comes back to. One price on its own has no such level. This section shows, on six rows of made-up prices, what it means for a mix of two prices to have one, and why "the two prices go up and down together" is not the same thing.

**Prerequisites:** subtraction. Nothing else.

**The words.**

- A price **wanders** when it has no level it is pulled back to: wherever it is now is the best guess for where it will be next. The technical name is a **random walk** (lecture 02a).
- A **mix** of two prices is one price minus a fixed number times the other, such as A minus 2 times B. It is what the position "long 1 A, short 2 B" is worth. The fixed number is called the **hedge ratio**. In this example it is given: 2, because the made-up prices of A are built to stay close to 2 times B. On real data the number is unknown, and section 2 estimates it.
- Two prices are **cointegrated** when each one wanders but some mix of them does not: the mix stays near a level.

**The data.** Three assets over six rows. B wanders upwards, and A and C both rise as well. A and C both start at 100, which is 2 times B's 50, so both are compared with 2 times B.

| row | B | 2 times B | A | A minus 2 times B | C | C minus 2 times B |
|---|---|---|---|---|---|---|
| 0 | 50 | 100 | 100 | 0 | 100 | 0 |
| 1 | 52 | 104 | 105 | 1 | 103 | $-1$ |
| 2 | 51 | 102 | 101 | $-1$ | 104 | 2 |
| 3 | 55 | 110 | 112 | 2 | 102 | $-8$ |
| 4 | 58 | 116 | 116 | 0 | 105 | $-11$ |
| 5 | 57 | 114 | 113 | $-1$ | 109 | $-5$ |

**Reading the table.**

- A went from 100 to 113 and B from 50 to 57. Neither has a level it returns to.
- "A minus 2 times B" stays between $-1$ and 2 on every row. Wherever B goes, A stays close to 2 times B. A and B are cointegrated, and this column is the spread a pairs trade uses.
- C also rose, from 100 to 109. But "C minus 2 times B" falls to $-11$ and shows no level. C and B rose over the same rows, and nothing ties them together.

**Why a trader cares.** Selling the A mix at 2 works because something keeps pulling it back towards 0. Buying the C mix at $-8$ "because it looks low" does not work: it goes on to $-11$, and nothing says it has to come back.

**What six rows cannot tell you.** Both A and C "moved with B". Over these six rows the correlation between A and B is 0.98, and between C and B it is 0.69, which also looks like a relationship. On real data, with noise, the cointegrated case and the other case can look alike in a chart and in a correlation. Telling them apart needs a test, and that is the rest of the lecture.

| question the example leaves open | where it is answered |
|---|---|
| why a regression or a correlation between two prices cannot be trusted | section 1 |
| how to test whether a mix really has a level, and how to find the 2 | section 2 |
| what to do with three or more prices | section 3 |

**Nearest related concept:** correlation. The similarity: both describe two series that move together. The difference: correlation between two prices measures whether they are high at the same times and low at the same times. Cointegration asks whether the distance between them, after scaling one, stays within bounds. Two unrelated wandering prices often have a high correlation and still drift apart without limit.

The code below rebuilds the table, then shows the same two cases on 1,000 rows of simulated prices.

```python
six_rows = pd.DataFrame({"B": [50.0, 52, 51, 55, 58, 57],
                         "A": [100.0, 105, 101, 112, 116, 113],
                         "C": [100.0, 103, 104, 102, 105, 109]})
six_rows["A minus 2 B"] = six_rows["A"] - 2 * six_rows["B"]
six_rows["C minus 2 B"] = six_rows["C"] - 2 * six_rows["B"]
display(six_rows)
print("correlation of A with B:", round(six_rows["A"].corr(six_rows["B"]), 2),
      "   correlation of C with B:", round(six_rows["C"].corr(six_rows["B"]), 2))
```

```python
# Tied by construction: A = 2 B + a mix that is pulled back to 0.
tied_pair = data.cointegrated_pair(1000, hedge_ratio=2.0, half_life=10, seed=1)
# Not tied: two random walks drawn separately. Nothing connects them.
untied_pair = pd.DataFrame({"A": data.random_walk(1000, start=200.0, vol=2.0, seed=197),
                            "B": data.random_walk(1000, start=100.0, seed=1197)})

comparison = {}
figure, charts = plt.subplots(2, 2, figsize=(11, 5.5), sharex=True, sharey="row")
for column, (label, pair) in enumerate([("tied pair", tied_pair), ("unrelated pair", untied_pair)]):
    mix = pair["A"] - 2.0 * pair["B"]
    comparison[label] = {"correlation of A with B": pair["A"].corr(pair["B"]),
                         "range of A": pair["A"].max() - pair["A"].min(),
                         "range of B": pair["B"].max() - pair["B"].min(),
                         "range of the mix A - 2 B": mix.max() - mix.min()}
    pair.plot(ax=charts[0, column], lw=0.8, title=f"{label}: prices")
    mix.plot(ax=charts[1, column], lw=0.8, color="k", title=f"{label}: A - 2 B")
    charts[1, column].axhline(0, color="gray", lw=0.8)
plt.tight_layout()
display(pd.DataFrame(comparison).round(2))
```

**The code, line by line.**

- `six_rows["A"] - 2 * six_rows["B"]` subtracts on every row at once and stores the result as a new column.
- `.corr(...)` is the correlation between two columns: a number between $-1$ and 1 that is near 1 when the two are high together and low together.
- `data.cointegrated_pair` builds two prices that are tied by construction, and `data.random_walk` builds one wandering price. The two random walks use different seeds, so they share nothing.
- `.max() - .min()` is the **range**: the distance between the highest and the lowest value a column reached.

**How to read the output.**

- **Tied pair:** A covers a range of about 131 and B about 65, but the mix covers only about 14. The bottom-left chart stays in a narrow strip around 0.
- **Unrelated pair:** the correlation between the two prices is 0.90, high enough to look like a strong relationship. The mix covers a range of about 76 and goes wherever it likes. These two walks were picked out of several hundred because they happen to look related. Section 1 measures how often that happens, and the answer is: often.

A high correlation appears in both columns of the table. Only the range of the mix separates them.

**When it breaks / common mistakes.**

- **Using correlation to pick pairs.** Two unrelated wandering prices can show a correlation of 0.9.
- **Using the wrong multiplier.** A minus 1 times B wanders even though A minus 2 times B does not. The multiplier is part of the relationship (section 2 estimates it).
- **Expecting the level to be 0.** A mix can stay near any fixed number.
- **Judging from a short sample.** Six rows, or sixty, are not enough to tell the two cases apart.

### Check your understanding (start here)

- Q0.1. Asset D has prices 60, 64, 62, 70, 76, 74 on the six rows. Compute D minus B and D minus 2 times B on every row. Which one stays at a level, and what is the level?
- Q0.2. At row 3, "C minus 2 times B" is $-8$, far below where it started. Why is that not a reason to buy it?
- Q0.3. Two prices have a correlation of 0.9. Does that show they are cointegrated?

## 1. Spurious regression: why a regression of prices on prices lies

**The problem.** The natural first idea for a pairs trade is: regress price A on price B, and if the slope is significant, the two are related. On two random walks that have nothing to do with each other, this regression reports a "significant" slope most of the time. Granger and Newbold (1974) called this **spurious regression**. Every test in this lecture exists to avoid it.

**Prerequisites.** Lecture 02a sections 1 to 3 (t-statistic, random walk, why the Dickey-Fuller distribution is not a t).

### Step 1: the regression and its t-statistic

Fit by ordinary least squares (OLS)

$$A_t = c + \beta\, B_t + u_t$$

- $A_t$, $B_t$ are the two prices at step $t$, $t = 1, \dots, n$.
- $\beta$ is the slope, which will become the **hedge ratio**: units of B per unit of A.
- $c$ is the intercept.
- $u_t$ is the **residual**, what is left of $A_t$ after the line.

The usual t-statistic of $\hat\beta$ is $\hat\beta / \operatorname{SE}(\hat\beta)$, and a regression program compares it with $\pm 1.96$ for a two-sided 5% test. The **coefficient of determination** $R^2 = 1 - \sum_t \hat u_t^2 / \sum_t (A_t - \bar A)^2$ is the fraction of A's variance the line explains, between 0 and 1.

### Step 2: why it fails on random walks

The t-test assumes the residuals $u_t$ are independent with a fixed variance. If A and B are independent random walks, no $\beta$ makes $A_t - \beta B_t$ stationary, so the residual $u_t$ is itself a random walk: it drifts, its variance grows, and it is strongly autocorrelated. OLS then treats 1,000 heavily dependent rows as 1,000 independent pieces of evidence. The standard error comes out far too small and $|t|$ far too big. This is the same failure as in lecture 02a section 3: a random-walk regressor breaks the usual null distribution.

### Step 3: the check

The code below regresses one independent random walk on another, in levels and in changes:

```python
def ols_slope_t_and_r2(left_values, right_values):
    # OLS of left on [1, right]; returns slope, its t-statistic and R^2.
    regressors = np.column_stack([np.ones(len(right_values)), right_values])
    coefficients = np.linalg.lstsq(regressors, left_values, rcond=None)[0]
    residuals = left_values - regressors @ coefficients
    residual_variance = residuals @ residuals / (len(left_values) - 2)
    slope_standard_error = np.sqrt(residual_variance * np.linalg.inv(regressors.T @ regressors)[1, 1])
    r_squared = 1 - residuals @ residuals / ((left_values - left_values.mean()) @ (left_values - left_values.mean()))
    return coefficients[1], coefficients[1] / slope_standard_error, r_squared

walk_a = data.random_walk(1000, seed=3).to_numpy()
walk_b = data.random_walk(1000, seed=4).to_numpy()
slope, t_stat, r_squared = ols_slope_t_and_r2(walk_a, walk_b)
print(f"levels:  slope {slope:.3f}, t {t_stat:.2f}, R^2 {r_squared:.3f}")
slope, t_stat, r_squared = ols_slope_t_and_r2(np.diff(walk_a), np.diff(walk_b))
print(f"changes: slope {slope:.4f}, t {t_stat:.2f}, R^2 {r_squared:.6f}")

figure, charts = plt.subplots(1, 2, figsize=(11, 3))
charts[0].plot(walk_a, label="A")
charts[0].plot(walk_b, label="B")
charts[0].legend()
charts[0].set_title("Two independent random walks")
charts[1].scatter(walk_b, walk_a, s=3)
charts[1].set_xlabel("B")
charts[1].set_ylabel("A")
charts[1].set_title("A against B: looks like a relationship")
plt.tight_layout();
```

**Reading the output.** In levels, the slope is $-0.32$ with $t = -6.76$, which by the usual table is overwhelming evidence that A falls when B rises. It is false, because the two series were generated independently. In changes, the slope is 0.003 with $t = 0.09$, which correctly shows nothing. One pair could be bad luck, so the next cell repeats this with 500 independent pairs:

```python
level_rejections, change_rejections = [], []
for pair_number in range(500):
    independent_a = data.random_walk(500, seed=2 * pair_number + 100).to_numpy()
    independent_b = data.random_walk(500, seed=2 * pair_number + 101).to_numpy()
    level_rejections.append(abs(ols_slope_t_and_r2(independent_a, independent_b)[1]) > 1.96)
    change_rejections.append(abs(ols_slope_t_and_r2(np.diff(independent_a), np.diff(independent_b))[1]) > 1.96)
print(f"|t| > 1.96 in levels:  {np.mean(level_rejections):.0%} of 500 independent pairs")
print(f"|t| > 1.96 in changes: {np.mean(change_rejections):.1%} of 500 independent pairs")
```

**Reading the output.** In levels, 91% of independent pairs show a "significant" slope at 5%. In changes the share is 4.8%, which is what a correct 5% test gives.

So why not always regress changes? Because changes throw away the level information. A pairs trade bets that the **level** gap $A_t - \beta B_t$ returns to its mean, and two series can have correlated changes and still drift apart forever. The next section defines the level relationship we actually need.

**When it breaks / common mistakes.**

- Reading a high $R^2$ or a big t-statistic on price levels as evidence of a relationship.
- Picking pairs by correlation of price levels. Two trending prices have level correlation near $\pm 1$ whatever their relationship.

**Check your understanding.**

- Q1.1. Why is the residual of a regression of one independent random walk on another itself a random walk?
- Q1.2. Name the assumption of the OLS t-test that the residual breaks.
- Q1.3. Two prices have daily-change correlation 0.8. Does that make $A - \beta B$ stationary for some $\beta$?

## 2. Cointegration and the Engle-Granger test

**The problem.** We need a test for: "there is a $\beta$ such that $A_t - \beta B_t$ is stationary". If yes, the spread has a fixed mean and we can trade deviations from it. If no, the regression of section 1 is spurious and any spread we build will drift.

**Prerequisites.** Section 1; lecture 02a section 3 (ADF).

### Step 1: the definition

A series is **integrated of order 1**, written $I(1)$, if it has a unit root but its changes are stationary: a random walk is $I(1)$. A stationary series is $I(0)$. Two $I(1)$ series $A_t$ and $B_t$ are **cointegrated** if some linear combination of them is $I(0)$:

$$s_t = A_t - \beta B_t \ \text{ is stationary for some } \beta \neq 0$$

- $s_t$ is the **spread**.
- $(1, -\beta)$ is the **cointegrating vector**: the weights that turn two wandering prices into one stationary series. Any multiple of it works too, so we fix the weight on A at 1.

`data.cointegrated_pair` builds exactly this: B is a random walk, $s_t$ is an AR(1) with half-life 20 (lecture 02a section 2), and $A_t = 1.5\,B_t + s_t$. So A and B each wander, but $A_t - 1.5\,B_t$ is stationary.

### Step 2: Engle-Granger, two steps

Engle and Granger (1987):

1. Estimate $\beta$ by OLS of A on B (section 1's regression): $\hat\beta = \sum_t (B_t - \bar B)(A_t - \bar A) / \sum_t (B_t - \bar B)^2$, $\hat c = \bar A - \hat\beta \bar B$. The residual $\hat u_t = A_t - \hat c - \hat\beta B_t$ is the estimated spread (minus its mean).
2. Run the ADF regression of lecture 02a on $\hat u_t$: $\Delta \hat u_t = \gamma\,\hat u_{t-1} + \sum_i \delta_i\,\Delta\hat u_{t-i} + \varepsilon_t$, and take the t-ratio of $\hat\gamma$.

$H_0$: no cointegration (the residual has a unit root, $\gamma = 0$). $H_1$: cointegrated ($\gamma < 0$).

When $A$ and $B$ are cointegrated, OLS finds $\beta$ very precisely: any wrong $\beta$ leaves a piece of B's random walk in the residual, whose variance grows with $n$, so the sum of squared residuals is dominated by it. This property is called **superconsistency**: the error in $\hat\beta$ shrinks like $1/n$ instead of the usual $1/\sqrt{n}$.

### Worked example by hand (step 1)

| $t$ | $B_t$ | $A_t$ | $B_t - \bar B$ | $A_t - \bar A$ | product |
|---|---|---|---|---|---|
| 1 | 1 | 2.1 | $-1.5$ | $-1.95$ | 2.925 |
| 2 | 2 | 3.4 | $-0.5$ | $-0.65$ | 0.325 |
| 3 | 3 | 4.6 | 0.5 | 0.55 | 0.275 |
| 4 | 4 | 6.1 | 1.5 | 2.05 | 3.075 |

- $\bar B = 2.5$, $\bar A = 4.05$, $\sum (B_t - \bar B)^2 = 5$, $\sum$ products $= 6.6$.
- $\hat\beta = 6.6 / 5 = 1.32$ and $\hat c = 4.05 - 1.32 \times 2.5 = 0.75$.
- Residuals: $2.1 - 0.75 - 1.32 = 0.03$, then $0.01$, $-0.11$, $0.07$. They sum to 0, as OLS residuals with an intercept always do.

Step 2 is lecture 02a's ADF on these residuals (four points are far too few for it, so we stop here).

```python
example_b = np.array([1.0, 2.0, 3.0, 4.0])
example_a = np.array([2.1, 3.4, 4.6, 6.1])
slope_by_hand = ((example_b - example_b.mean()) * (example_a - example_a.mean())).sum() / ((example_b - example_b.mean()) ** 2).sum()
intercept_by_hand = example_a.mean() - slope_by_hand * example_b.mean()
print(f"by hand: hedge ratio {slope_by_hand:.2f}, intercept {intercept_by_hand:.2f}")
print("np.polyfit(B, A, 1) ->", np.round(np.polyfit(example_b, example_a, deg=1), 2), " (slope first, then intercept)")
print("residuals:", np.round(example_a - intercept_by_hand - slope_by_hand * example_b, 2))
```

### Step 3: why the critical values are stricter than plain ADF

In step 1, OLS chose $\hat\beta$ to make $\sum_t \hat u_t^2$ as small as possible. A residual with small squared values stays close to 0, and a series that stays close to 0 looks mean-reverting. So even when A and B are independent random walks, the residual looks more stationary than a raw random walk does, and its ADF statistic is pushed to the left. Compared with the ordinary ADF table, the test then rejects too often.

The fix is to keep the same statistic and compare it with a different null distribution, the one for "ADF on the residual of an OLS regression on $N$ random walks". MacKinnon (1991, 2010) simulated it and fitted formulas. For two series with an intercept the 5% critical value is about $-3.34$, against $-2.86$ for plain ADF. statsmodels' `coint` uses these values.

Check by simulation: on the 500 independent pairs of section 1, how often does each version reject at 5%?

```python
naive_rejections, engle_granger_rejections = [], []
for pair_number in range(500):
    independent_a = data.random_walk(500, seed=2 * pair_number + 100)
    independent_b = data.random_walk(500, seed=2 * pair_number + 101)
    result = st.engle_granger_test(independent_a, independent_b)
    naive_rejections.append(result["naive_adf_p_value"] < 0.05)
    engle_granger_rejections.append(result["p_value"] < 0.05)
print(f"plain ADF on the residual rejects:   {np.mean(naive_rejections):.0%} of 500 independent pairs")
print(f"Engle-Granger critical values:       {np.mean(engle_granger_rejections):.0%} of 500 independent pairs")
```

**Reading the output.** Plain ADF on the OLS residual calls 14% of independent pairs cointegrated, almost three times the promised 5%. With the Engle-Granger critical values it is 6%, within simulation noise of 5% (standard error about 1 percentage point).

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $A_t$, $B_t$ | prices | the two $I(1)$ series | planted pair starts at about 150 and 100 |
| $\beta$ | hedge ratio | units of B per unit of A | true 1.5, estimated 1.479 |
| $c$ | intercept | the spread's mean level | 0.30 on the planted pair |
| $s_t$ or $\hat u_t$ | spread, residual | $A_t - \beta B_t$ (minus $c$) | std about 3.9, from $1/\sqrt{1 - \phi^2}$ |
| $(1, -\beta)$ | cointegrating vector | weights making the mix stationary | $(1, -1.5)$ |
| $\tau_{EG}$ | Engle-Granger statistic | ADF t-ratio on $\hat u_t$ | $-3.98$ on the planted pair |

**Nearest relative: ADF on a known spread.** If the weights are fixed in advance (the Prosperity premium uses 6, 3 and 1 from the basket's definition), nothing was fitted, and plain ADF with its ordinary critical values is the right test (lecture 02a). Similarity: same regression, same statistic. Difference: Engle-Granger also estimated $\beta$ from the same data, which costs stricter critical values.

### The code

`engle_granger_test(price_a, price_b)`:

```python
hedge_ratio, intercept = np.polyfit(values_b, values_a, deg=1)
spread_values = values_a - hedge_ratio * values_b
coint_stat, coint_p_value, critical_values = coint(values_a, values_b, trend="c")
naive_p_value = adf_test(spread_values, alpha=alpha)["p_value"]
```

- It first refuses Series with different indexes (unaligned timestamps) and series of different lengths.
- `np.polyfit(..., deg=1)` is step 1, returning slope then intercept.
- `coint` redoes step 1, runs ADF (lags chosen by AIC) on the residual, and turns the statistic into a p-value with MacKinnon's Engle-Granger distribution.
- `naive_adf_p_value` is the wrong p-value, returned only so you can see the gap.
- `spread` is $A_t - \hat\beta B_t$ as a Series (without subtracting the intercept, so its mean is $\hat c$).

### Synthetic data with a planted answer

```python
pair = data.cointegrated_pair(1000, hedge_ratio=1.5, seed=0)    # A = 1.5 * B + AR(1) spread, half-life 20
planted = st.engle_granger_test(pair["A"], pair["B"])
independent = st.engle_granger_test(data.random_walk(1000, seed=3), data.random_walk(1000, seed=4))

print("planted pair:     ", planted["verdict"])
print(f"   stat {planted['stat']:.2f}, intercept {planted['intercept']:.2f}, Engle-Granger 5% critical value {planted['critical_values']['5%']:.2f}")
print(f"   Engle-Granger p {planted['p_value']:.4f} vs naive ADF p {planted['naive_adf_p_value']:.4f}")
print("independent walks:", independent["verdict"])

figure, charts = plt.subplots(1, 2, figsize=(12, 3))
pair.plot(ax=charts[0], title="Planted pair: both wander")
planted["spread"].plot(ax=charts[1], title=f"A - {planted['hedge_ratio']:.3f} * B: stationary (true hedge ratio 1.5)")
plt.tight_layout();
```

**Reading the output.**

- `hedge_ratio` is 1.479 against a true 1.5.
- `stat` $-3.98$ is below the Engle-Granger 5% critical value $-3.34$, so `p_value` is 0.0076 and the verdict is cointegrated, which is correct.
- `naive_adf_p_value` 0.0015 is five times smaller, because the plain ADF table overstates the evidence, as step 3 predicts.
- The independent walks (the same pair as section 1, whose levels regression had $t = -6.76$) get $p = 0.806$, so no cointegration, which is correct.

### Real data: the Prosperity basket against its components

PICNIC_BASKET1 contains 6 CROISSANTS, 3 JAMS and 1 DJEMBES. Lecture 02a tested the premium with those fixed weights ($p \approx 0.72$). Here we let Engle-Granger estimate the weight on the component value $6 \times \text{CROISSANTS} + 3 \times \text{JAMS} + \text{DJEMBES}$ instead:

```python
book_path = data.SAMPLE_DIR / "prosperity_basket_day.csv"
products = ["PICNIC_BASKET1", "CROISSANTS", "JAMS", "DJEMBES"]
mids = pd.DataFrame({product: orderbook.mid_price(data.load_order_book(book_path, product)) for product in products})
component_value = 6 * mids["CROISSANTS"] + 3 * mids["JAMS"] + 1 * mids["DJEMBES"]

basket_result = st.engle_granger_test(mids["PICNIC_BASKET1"], component_value)
print(basket_result["verdict"])
print(f"hedge ratio {basket_result['hedge_ratio']:.3f}, naive ADF p {basket_result['naive_adf_p_value']:.3f}")
print(f"correlation of basket and component value over the day: {mids['PICNIC_BASKET1'].corr(component_value):.3f}")
```

**Reading the output.** $p = 0.37$: no evidence of cointegration. The estimated hedge ratio is $-0.15$, which makes no economic sense (the basket contains the components, so the true ratio should be near 1). Over this day the basket and its component value even have a correlation of $-0.13$. Over one day, the basket and the component value drifted in ways that are not tied together at the tick level, so OLS fits a meaningless slope. This agrees with lecture 02a: on this sample the premium is not shown to be stationary, whether the weights are fixed or estimated. With more days the result could change; with this one it doesn't.

**When it breaks / common mistakes.**

- Using plain `adf_test` on a spread whose hedge ratio was fitted on the same data (14% false positives above instead of 5%).
- Order matters: regressing A on B and B on A give different $\hat\beta$ and slightly different p-values. Put the asset you hold one unit of first.
- The hedge ratio is fitted on the whole sample. Backtesting on the same sample uses the future to pick $\beta$; fit it on a training window (lecture 07).
- Cointegration can break (a merger, a product change). The test only describes the past.

**Check your understanding.**

- Q2.1. A and B are cointegrated with $\beta = 2$. Is $2A - 4B$ stationary? Is $A + B$?
- Q2.2. Compute $\hat\beta$ for $B = 0, 1, 2$ and $A = 1, 2, 6$.
- Q2.3. Why does OLS make the residual of two independent random walks look more stationary than a raw random walk?
- Q2.4. When is plain ADF the right test on a spread built from two prices?

## 3. Johansen: cointegration among several assets

**The problem.** An ETF and the three stocks it holds, or a basket and its components, or four related stocks: there can be more than one stationary mix, and Engle-Granger only handles one regression at a time with one asset on the left. **Johansen's test** (1988, 1991) treats all $N$ assets symmetrically and answers two questions at once: how many independent stationary mixes exist (the **cointegration rank** $r$), and what their weights are.

**Prerequisites.** Section 2; lecture 02a section 3 (the Dickey-Fuller regression, which this generalises to vectors). Matrix-vector multiplication.

### Step 1: one asset, one regression (recap)

Lecture 02a turned an AR(1) into $\Delta y_t = c + \gamma\,y_{t-1} + \varepsilon_t$: today's change responds to yesterday's level. $\gamma = 0$ is a unit root, $\gamma < 0$ is mean reversion.

### Step 2: stack $N$ assets into a vector

Put the $N$ prices at time $t$ into a column vector $X_t = (X_{1,t}, \dots, X_{N,t})^\top$ ($^\top$ is the **transpose**, turning a row into a column). The **vector autoregression** VAR(1) lets each price depend on all prices yesterday:

$$X_t = c + A\, X_{t-1} + \varepsilon_t$$

- $A$ is an $N \times N$ matrix: entry $A_{ij}$ is how much asset $j$'s price yesterday moves asset $i$'s price today.
- $c$ is a vector of $N$ constants and $\varepsilon_t$ a vector of $N$ shocks.

Subtract $X_{t-1}$ from both sides, exactly as in the one-asset case, and write $I$ for the $N \times N$ identity matrix (1 on the diagonal, 0 elsewhere, so $I X = X$):

$$\Delta X_t = c + (A - I)\, X_{t-1} + \varepsilon_t = c + \Pi\, X_{t-1} + \varepsilon_t, \qquad \Pi = A - I$$

$\Pi$ (capital pi) is the matrix version of $\gamma$: it says how today's changes respond to yesterday's levels. With $p$ lagged changes added to absorb short-term patterns (the matrix version of ADF's augmented lags):

$$\Delta X_t = c + \Pi\, X_{t-1} + \sum_{i=1}^{p} \Gamma_i\, \Delta X_{t-i} + \varepsilon_t$$

This is the **vector error-correction model (VECM)**. $\Gamma_i$ are $N \times N$ matrices on the lagged changes; $p$ is `k_ar_diff` in the code.

### Step 3: the rank of $\Pi$

The **rank** of a matrix is the number of linearly independent rows (equivalently columns): rows that can't be built by adding up multiples of the others. Three cases:

- **Rank 0**: $\Pi = 0$. Levels don't affect changes at all; every asset is a random walk and nothing is cointegrated. This is $N$ copies of the one-asset $\gamma = 0$.
- **Rank $N$** (full rank): every direction is pulled back, so every price is stationary on its own. Not cointegration, and not what prices look like.
- **Rank $r$ with $0 < r < N$**: there are $r$ independent stationary mixes. This is cointegration.

### Step 4: $\Pi = \alpha\beta^\top$

A matrix of rank $r$ can always be written as the product of an $N \times r$ matrix and an $r \times N$ matrix:

$$\Pi = \alpha\, \beta^\top$$

- $\beta$ is $N \times r$. Each column is a **cointegrating vector**: weights $w$ such that $\beta^\top X_t$, the portfolio value $\sum_i w_i X_{i,t}$, is stationary. These are the spreads.
- $\alpha$ is $N \times r$. Entry $\alpha_{ij}$ is the **adjustment speed**: how much asset $i$'s price moves per step in response to yesterday's value of spread $j$.

Substituting gives $\Delta X_t = c + \alpha\,(\beta^\top X_{t-1}) + \dots$: each asset's change responds to yesterday's spreads, with speeds $\alpha$. The spread that is out of line gets "corrected", hence "error correction".

### Worked example by hand: the planted pair

`cointegrated_pair` has $s_t = A_t - 1.5\,B_t$ with $s_t = \phi\,s_{t-1} + e_t$, $\phi = 0.5^{1/20} = 0.9659$, and B a random walk, $\Delta B_t = v_t$. Then:

- $\Delta B_t = v_t$: B does not respond to the spread at all.
- $\Delta A_t = 1.5\,\Delta B_t + \Delta s_t$ (difference both sides of $A_t = 1.5 B_t + s_t$), and $\Delta s_t = (\phi - 1)\,s_{t-1} + e_t$ (lecture 02a's subtraction). So $\Delta A_t = (\phi - 1)(A_{t-1} - 1.5\,B_{t-1}) + 1.5\,v_t + e_t$.

In matrix form, with $\phi - 1 = -0.0341$:

$$\begin{bmatrix} \Delta A_t \\ \Delta B_t \end{bmatrix} = \underbrace{\begin{bmatrix} -0.0341 \\ 0 \end{bmatrix}}_{\alpha} \underbrace{\begin{bmatrix} 1 & -1.5 \end{bmatrix}}_{\beta^\top} \begin{bmatrix} A_{t-1} \\ B_{t-1} \end{bmatrix} + \text{shocks}, \qquad \Pi = \alpha\beta^\top = \begin{bmatrix} -0.0341 & 0.0511 \\ 0 & 0 \end{bmatrix}$$

The second row of $\Pi$ is all zeros and the first is not, so the rank is 1: one cointegrating vector, $(1, -1.5)$. $\alpha$ says all the correction happens in A: 3.41% of yesterday's spread is removed from A's price each step.

### Step 5: eigenvalues

An **eigenvector** of a square matrix $M$ is a non-zero vector $v$ that $M$ only stretches, without turning: $M v = \lambda v$. The number $\lambda$ is the matching **eigenvalue**: the stretch factor. An $N \times N$ matrix has $N$ eigenvalues, and for the matrices here the number of non-zero ones equals the rank.

For the $\Pi$ above: $v = (1, 0)^\top$ gives $\Pi v = (-0.0341, 0)^\top = -0.0341\,v$, so $-0.0341$ is an eigenvalue; $v = (1.5, 1)^\top$ gives $\Pi v = (-0.0511 + 0.0511, 0)^\top = 0$, so 0 is the other. One non-zero eigenvalue, rank 1. The non-zero one is the reversion speed $\phi - 1$.

Johansen does not take the eigenvalues of an estimated $\Pi$ directly (they have no clean null distribution). It solves a related eigenvalue problem whose eigenvalues $\hat\lambda_1 \ge \hat\lambda_2 \ge \dots \ge \hat\lambda_N$ are **squared canonical correlations**: $\hat\lambda_1$ is the largest squared correlation achievable between some portfolio of yesterday's levels and some combination of today's changes (after removing the lagged changes); $\hat\lambda_2$ is the largest one using a portfolio uncorrelated with the first, and so on. Each lies between 0 and 1. A clearly non-zero $\hat\lambda_i$ means that portfolio's level predicts changes, which is mean reversion; $\hat\lambda_i \approx 0$ means it doesn't. The matching eigenvectors are the estimated columns of $\beta$, sorted strongest first.

```python
persistence = 0.5 ** (1 / 20)                         # phi of the planted spread
adjustment = np.array([[persistence - 1], [0.0]])     # alpha, N x r = 2 x 1
cointegrating_vector = np.array([[1.0], [-1.5]])      # beta, N x r = 2 x 1
pi_matrix = adjustment @ cointegrating_vector.T       # Pi = alpha beta^T, 2 x 2
print("Pi =\n", pi_matrix.round(4))
print("rank:", np.linalg.matrix_rank(pi_matrix), "  eigenvalues:", np.linalg.eigvals(pi_matrix).round(4))

# Estimate Pi from the simulated pair: regress each column of Delta X_t on [1, X_{t-1}] by OLS.
levels = pair[["A", "B"]].to_numpy()
changes = np.diff(levels, axis=0)
regressors = np.column_stack([np.ones(len(levels) - 1), levels[:-1]])
coefficients = np.linalg.lstsq(regressors, changes, rcond=None)[0]
pi_estimate = coefficients[1:].T                       # drop the constants, transpose to rows = equations
print("estimated Pi =\n", pi_estimate.round(4))
print("eigenvalues of the estimate:", np.linalg.eigvals(pi_estimate).round(4))
```

**Reading the output.** The true $\Pi$ has rank 1 and eigenvalues $-0.0341$ and 0. The estimate from 1,000 simulated steps has eigenvalues $-0.0311$ and 0.0010: one clearly non-zero, one close to 0. But the estimate is noisy (its bottom-left entry is 0.0056 instead of 0), and "close to 0" needs a test. That's the trace statistic.

### Step 6: the trace statistic

To test $H_0$: rank $\le r$ against $H_1$: rank $> r$, Johansen's likelihood-ratio statistic adds up the $N - r$ smallest eigenvalues:

$$\text{trace}(r) = -T \sum_{i=r+1}^{N} \ln\!\left(1 - \hat\lambda_i\right)$$

- $T$ is the number of time steps used in the regression (the sample length minus the lags).
- $\hat\lambda_{r+1}, \dots, \hat\lambda_N$ are the eigenvalues that $H_0$ says are really 0.
- $-\ln(1 - \lambda) \approx \lambda$ for small $\lambda$, so the statistic is about $T$ times the sum of the supposedly-zero eigenvalues. Under $H_0$ they are noise of size about $1/T$, so the statistic stays bounded; a real cointegrating relation gives a $\hat\lambda$ that does not shrink with $T$, and the statistic grows.

Its null distribution is non-standard for the same reason as Dickey-Fuller (random-walk regressors), so the critical values come from simulation tables (Osterwald-Lenum 1992), and statsmodels gives no p-value.

**The sequential rule.** Test $r = 0$. If rejected, test $r \le 1$. Continue, and stop at the **first** $r$ you can't reject: that is the rank. Counting how many rows reject is wrong: a later row can reject by luck after an earlier one did not, and the tests are only valid in sequence.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $X_t$ | price vector | $N$ prices at step $t$ | $N = 3$ or 4 |
| $\Pi$ | long-run matrix | response of changes to levels, $A - I$ | entries about $-0.03$ to 0.05 |
| $r$ | cointegration rank | number of independent stationary mixes | 1 in the planted examples |
| $\beta$ | cointegrating vectors | $N \times r$, portfolio weights | $(1, -1.5)$ for the pair |
| $\alpha$ | adjustment speeds | $N \times r$, response to each spread | $(-0.0341, 0)$ for the pair |
| $\Gamma_i$ | short-run matrices | response to lagged changes | `k_ar_diff` $= 1$ of them |
| $\hat\lambda_i$ | eigenvalues | squared canonical correlations, 0 to 1 | 0.0299 for the 3-asset example |
| $T$ | regression length | sample minus lags | 1,998 |

**Nearest relative: Engle-Granger.** Similarity: both look for weights that make a mix of prices stationary, and both need simulated critical values. Difference: Engle-Granger fixes one asset on the left, finds one vector by OLS, then tests it; Johansen estimates all vectors and their number in one symmetric step, and its $\alpha$ also says which assets do the correcting.

### Worked example by hand: trace statistics

Three assets, $T = 1998$, eigenvalues $0.0299$, $0.0024$, $0.0000$ (we'll get these from the code below):

- $\text{trace}(2) = -1998 \ln(1 - 0.0000) \approx 0.0$.
- $\text{trace}(1) = -1998 \ln(1 - 0.0024) + 0.0 = 1998 \times 0.00240 = 4.8$.
- $\text{trace}(0) = -1998 \ln(1 - 0.0299) + 4.8 = 1998 \times 0.03036 + 4.8 = 60.7 + 4.8 = 65.5$.

With 95% critical values 29.8, 15.5 and 8.2 (the last one is explained after the code below): $65.5 > 29.8$ rejects rank 0; $4.8 < 15.5$ does not reject rank $\le 1$; stop. Rank 1. (The code's 65.4 differs only by the rounding of $\hat\lambda_1$.)

### Synthetic data with a planted answer

Plant one relation among three random walks: $A = B + 0.5\,C + \text{AR(1)}$, so the true weights are $(1, -1, -0.5)$ and the true rank is 1.

```python
price_b = data.random_walk(2000, seed=5)
price_c = data.random_walk(2000, seed=6)
three_assets = pd.DataFrame({"A": price_b + 0.5 * price_c + data.ou_process(2000, half_life=10, seed=7),
                             "B": price_b, "C": price_c})

raw = coint_johansen(three_assets.to_numpy(), 0, 1)   # det_order 0 = constant, k_ar_diff 1 = one lagged change
regression_length = raw.rkt.shape[0]                    # T
print(f"T = {regression_length}, eigenvalues {raw.eig.round(4)}")
print("trace by hand from the eigenvalues:", [round(-regression_length * np.log(1 - raw.eig[rank:]).sum(), 1) for rank in range(3)])

johansen = st.johansen_test(three_assets)
print(johansen["verdict"])
print("trace stats:      ", johansen["trace_stats"].round(1))
print("95% crit values:  ", johansen["critical_values_95"].round(1))
print("hedge weights:    ", johansen["hedge_weights"].round(3).to_dict())

walks_only = pd.DataFrame({name: data.random_walk(2000, seed=seed) for seed, name in enumerate("XYZ", start=20)})
print("\nindependent walks:", st.johansen_test(walks_only)["verdict"])
```

**Reading the output.**

- The eigenvalues are 0.0299, 0.0024 and 0.0000, and the trace statistics recomputed from them by hand (65.4, 4.8, 0.0) match `trace_stats` exactly.
- Row 0 has 65.4 > 29.8, so it rejects "rank 0". Row 1 has 4.8 < 15.5, so it can't reject "rank $\le 1$". The rule stops there at **rank 1**, the planted answer.
- `hedge_weights` $(1, -1.035, -0.478)$ means hold 1 A, short 1.035 B and 0.478 C, against true weights $(1, -1, -0.5)$.
- Three independent random walks get rank 0, which is correct.

### The code

`johansen_test(prices, det_order=0, k_ar_diff=1)`:

```python
johansen_result = coint_johansen(price_values, det_order, k_ar_diff)
trace_stats = np.asarray(johansen_result.trace_stat, dtype=float)
critical_values = np.asarray(johansen_result.trace_stat_crit_vals, dtype=float)[:, column].copy()
if det_order in (0, 1):
    dickey_fuller_values = mackinnoncrit(N=1, regression="c" if det_order == 0 else "ct", nobs=np.inf)
    critical_values[-1] = max(critical_values[-1], float(dickey_fuller_values[2 - column]) ** 2)
rank = n_assets
for candidate_rank in range(n_assets):
    if trace_stats[candidate_rank] <= critical_values[candidate_rank]:
        rank = candidate_rank
        break
first_vector = np.real(np.asarray(johansen_result.evec, dtype=complex))[:, 0]
hedge_weights = pd.Series(first_vector / first_vector[0], index=clean_prices.columns, name="hedge_weights")
```

- Before any of this, `_clean_panel` refuses non-DataFrames, NaNs, constant columns and more than 12 assets (statsmodels only has critical values up to 12).
- `det_order=0` puts a constant in the model; `k_ar_diff` is $p$, the number of lagged changes. It must be at least 1, and the function raises a ValueError for 0: with no lagged changes, statsmodels' `coint_johansen` lines up today's price change with today's level instead of yesterday's, and the test then rejects too often (about 9% of random walks at the 5% level, against about 7% with 1 lag).
- The critical-value table has columns for 90%, 95% and 99%; `column` is 1, the 95% column.
- The `if det_order in (0, 1)` block replaces the last critical value with the squared Dickey-Fuller one. The next subsection explains why.
- The loop is the sequential rule: it stops at the first row that does not reject. If every row rejects, the rank stays at $N$.
- The eigenvectors are sorted strongest first; the first one, divided by its first entry, gives weights with asset 1 at exactly 1.
- `p_value` is NaN because statsmodels gives critical values, not p-values.

### The last row uses a different critical value

The last row tests "rank $\le N-1$" against "rank $N$" (every price stationary on its own). The statsmodels table gives 3.84 for it at 95%. That number is correct only when the prices have a **drift**: a steady trend, meaning the average change per step is not 0. Prices with no drift, which is what most short samples look like, give a larger last trace statistic. Under the null there is exactly one random walk left in the system, and the last trace statistic equals the square of that walk's Dickey-Fuller $t$-statistic from lecture 02a. The 5% Dickey-Fuller critical value with a constant is $-2.86$, so the 95% critical value for the last row is $(-2.86)^2 = 8.19$.

Measured on 300 simulated `cointegrated_pair` samples with no drift (true rank 1 out of $N = 2$): with 3.84 the test reports rank 2, "both prices are stationary", on 28% to 30% of them. With 8.19 it does so on 4% to 8%. `johansen_test` therefore uses 8.19 for the last row, and `critical_values_95` ends in 8.2 where other software prints 3.8. A system where every series really is stationary is still detected: 97 of 100 simulated pairs of stationary series came out as rank 2.

Nearest related concept: the Engle-Granger critical values of section 2. Both replace a standard table with one that matches how the statistic was produced. They differ in the cause. The Engle-Granger table corrects for the hedge ratio being fitted before the test. This one corrects for a table that assumes a drift the prices do not have.

### How reliable is the rank?

`data.etf_basket` builds an ETF priced at $6X + 3Y + 1Z$ plus an AR(1) mispricing: true rank 1. Run Johansen on eight seeds:

```python
etf_ranks = [st.johansen_test(data.etf_basket(1000, seed=seed)[["ETF", "X", "Y", "Z"]])["rank"] for seed in range(8)]
print("rank found per seed (true rank 1):", etf_ranks)
print("weights (seed 2):", st.johansen_test(data.etf_basket(1000, seed=2)[["ETF", "X", "Y", "Z"]])["hedge_weights"].round(2).to_dict())
```

**Reading the output.** The weights are good, about $(1, -6, -3, -1)$. The rank is right on 5 of 8 seeds, 2 on two seeds, and 3 on one. No seed reports rank 4, which would claim every one of the four series is stationary on its own. Johansen over-detects cointegration rank on finite samples: the trace test with these asymptotic critical values rejects too often when $N$ is larger and $T$ moderate. So trust the first vector more than the exact rank, and always check the resulting spread with `stationarity_check` (lecture 02a).

### Real data: the Prosperity basket and its components

If the basket were tied to its components over this day, Johansen on the four mid prices should find rank at least 1, with weights near $(1, -6, -3, -1)$.

```python
prosperity_johansen = st.johansen_test(mids)
print(prosperity_johansen["verdict"])
print("trace stats:    ", prosperity_johansen["trace_stats"].round(1))
print("95% crit values:", prosperity_johansen["critical_values_95"].round(1))
print("weights:        ", prosperity_johansen["hedge_weights"].round(2).to_dict())
```

**Reading the output.** The first trace statistic, 30.9, is below its 95% critical value 47.9, so rank 0: no cointegrating mix of the four mids at 95% on this day. The printed weights are therefore noise (they don't resemble $(1, -6, -3, -1)$ at all). All three tests in lectures 02a and 02b (ADF on the fixed-weight premium, Engle-Granger on the component value, Johansen on all four) agree that one day of ticks does not show the basket tied to its components.

**When it breaks / common mistakes.**

- Rank equal to $N$ means every series looks stationary on its own (or the test is confused), not that you found $N$ trades.
- Counting rejections instead of stopping at the first non-rejection.
- Trusting the exact rank: 3 of 8 planted ETF samples got it wrong, all upwards.
- The weights are fitted on the whole sample, so a backtest on the same sample has look-ahead.
- Too many assets for the data: each extra asset adds $N$ parameters per matrix, and power drops.

**Check your understanding.**

- Q3.1. Starting from $X_t = c + A X_{t-1} + \varepsilon_t$, what is $\Pi$, and what does $\Pi = 0$ mean?
- Q3.2. $N = 4$ and $r = 1$. What are the shapes of $\alpha$ and $\beta$?
- Q3.3. Trace statistics are 40, 12, 2 with 95% critical values 29.8, 15.5, 8.2. What rank? What if they were 40, 12, 5?
- Q3.4. Find the eigenvalues of $\begin{bmatrix} -0.1 & 0.2 \\ 0 & 0 \end{bmatrix}$ and its rank.

## 4. Practice data: a real pair that is a borderline case

**The problem.** The planted pair of section 2 passes clearly and the Prosperity basket fails clearly. Real research is mostly neither. `pair_quotes_5min.csv` in `data/sample` holds about 13 months of 5-minute quotes for two related assets, called OAK and ELM. The file is anonymised practice data: the names are made up, and the prices and dates are altered. It is here so you can run the two tests of this lecture on a case where the answer is not obvious.

The file has a bid and an ask for each asset. The mid (lecture 01) is their average.

```python
pair_quotes = pd.read_csv(data.SAMPLE_DIR / "pair_quotes_5min.csv", parse_dates=["Time"], index_col="Time")
pair_mids = pd.DataFrame({
    "OAK": (pair_quotes["OAK_BID"] + pair_quotes["OAK_ASK"]) / 2,
    "ELM": (pair_quotes["ELM_BID"] + pair_quotes["ELM_ASK"]) / 2,
})
pair_result = st.engle_granger_test(pair_mids["ELM"], pair_mids["OAK"])
pair_johansen = st.johansen_test(pair_mids[["ELM", "OAK"]])

display(pd.DataFrame({"value": [
    len(pair_mids), pair_mids["OAK"].corr(pair_mids["ELM"]), pair_result["hedge_ratio"], pair_result["stat"],
    pair_result["critical_values"]["5%"], pair_result["p_value"], pair_result["naive_adf_p_value"],
    pair_johansen["trace_stats"][0], pair_johansen["critical_values_95"][0], pair_johansen["hedge_weights"]["OAK"],
]}, index=[
    "rows", "correlation of the two mids", "Engle-Granger hedge ratio", "Engle-Granger statistic",
    "Engle-Granger 5% critical value", "Engle-Granger p-value", "plain ADF p-value on the same spread",
    "Johansen trace statistic, rank 0", "Johansen 95% critical value", "Johansen weight on OAK (ELM is 1)",
]).round(4))

figure, axis = plt.subplots(figsize=(10, 3))
axis.plot(pair_result["spread"].to_numpy(), linewidth=0.7)
axis.axhline(pair_result["spread"].mean(), color="black", linewidth=0.8)
axis.set_title("ELM minus 0.83 times OAK, 5-minute rows")
axis.set_xlabel("row number")
axis.set_ylabel("price units")
plt.show()
```

**Reading the output.**

- The correlation of the two mids is 0.9789, and section 1 showed why that settles nothing.
- Engle-Granger: the statistic $-3.3702$ is just below the 5% critical value $-3.3364$, so the p-value is 0.0458. A pass, by a small margin.
- The plain ADF p-value on the same spread is 0.0120, about a quarter of that. This is the gap of section 2, step 3, on real data.
- Johansen: the trace statistic 18.2499 is above its 95% critical value 15.4943, so rank 1, also by a small margin. Its weight on OAK is $-0.7588$ where Engle-Granger's hedge ratio is 0.8334. Two methods that disagree by 9% on the mix are a sign the relationship is loose.
- In the chart the spread crosses its average many times and also stays on one side of it for thousands of rows.

**Do not stop here.** A p-value of 0.0458 is the kind of result that changes when you look harder. Lecture 09 takes this file through a full research process and finds that a third of its rows are quotes that never move, because the market was shut. With those rows removed the Engle-Granger p-value becomes 0.0641.

**Things to try.** Each is one or two lines.

- Take every 2nd row (`pair_mids.iloc[::2]`) and every 6th row and run `engle_granger_test` again. Does the verdict at 5% stay the same?
- Swap the order: `st.engle_granger_test(pair_mids["OAK"], pair_mids["ELM"])`. Compare the hedge ratio with 1 divided by 0.8334, and compare the p-value.
- Split the rows into a first half and a second half with `.iloc`. Test each half. Compare the two hedge ratios.
- Run `st.adf_test` on the plain difference `pair_mids["ELM"] - pair_mids["OAK"]`. The prices are close in level. Is a hedge ratio of 1 good enough?

Lecture 09 works through all four, and lecture 09b shows the mistake each one guards against.

## Summary

- Regressing one random walk on another gives **spurious** significance: 91% of independent pairs show $|t| > 1.96$ in levels, 4.8% in changes.
- Two $I(1)$ prices are **cointegrated** if $A_t - \beta B_t$ is stationary for some $\beta$; $(1, -\beta)$ is the cointegrating vector.
- **Engle-Granger**: OLS for $\hat\beta$, then ADF on the residual, scored against stricter critical values (5% point $-3.34$ vs $-2.86$) because OLS made the residual look stationary. Plain ADF on the residual gives 14% false positives; Engle-Granger gives 6%.
- Planted pair: $\hat\beta = 1.479$ (true 1.5), $p = 0.0076$. Prosperity basket against its component value: $p = 0.37$ with a meaningless hedge ratio of $-0.15$.
- **Johansen** writes the VAR in differences, $\Delta X_t = \Pi X_{t-1} + \dots$, with $\Pi = \alpha\beta^\top$; the rank $r$ of $\Pi$ is the number of stationary mixes, tested with the trace statistic $-T\sum_{i > r} \ln(1 - \hat\lambda_i)$ and the sequential rule.
- Johansen recovers good weights but **over-detects the rank** across seeds (ranks 3, 2, 1, 2, 1, 1, 1, 1 for a true rank of 1). On the four Prosperity mids it finds rank 0.
- The OAK and ELM practice pair is a borderline case: Engle-Granger $p = 0.0458$ and Johansen rank 1, both by small margins. Lecture 09 shows what happens to that result under a closer look.

## Answers

**Q0.1.** D minus B is 10, 12, 11, 15, 18, 17, which keeps growing. D minus 2 times B is $-40$ on every row. So the mix with multiplier 2 has a level, and the level is $-40$, not 0.

**Q0.2.** That mix has no level it is pulled back to, so being low says nothing about where it goes next. It went on to $-11$.

**Q0.3.** No. Unrelated wandering prices often show correlations that high. Cointegration is about the mix staying near a level, and it needs its own test.

**Q1.1.** No $\beta$ cancels A's random walk with B's (they are driven by independent shocks), so $u_t = A_t - c - \beta B_t$ still contains a sum of shocks that never dies out.

**Q1.2.** Independent residuals with constant variance (no autocorrelation). The residual is a random walk, strongly autocorrelated with growing variance.

**Q1.3.** No. Correlated changes say the two move together day by day; cointegration is about the levels staying tied. Two series can have correlated changes and still drift apart forever.

**Q2.1.** Yes, $2A - 4B = 2(A - 2B)$ is a multiple of the stationary spread. $A + B$ is not (in general): it contains $3B$ plus the spread, and B is a random walk.

**Q2.2.** $\bar B = 1$, $\bar A = 3$; deviations $b = -1, 0, 1$, $a = -2, -1, 3$; $\sum ba = 2 + 0 + 3 = 5$; $\sum b^2 = 2$; $\hat\beta = 2.5$.

**Q2.3.** OLS picks $\hat\beta$ to minimise the sum of squared residuals, so the residual is kept as close to 0 as possible in-sample, which is what a mean-reverting series looks like.

**Q2.4.** When the weights are fixed in advance and not estimated from the data being tested, e.g. the Prosperity premium with weights 6, 3 and 1 from the basket's definition.

**Q3.1.** $\Pi = A - I$. $\Pi = 0$ means today's changes don't depend on yesterday's levels: every asset is a random walk, rank 0, no cointegration.

**Q3.2.** Both are $4 \times 1$.

**Q3.3.** 40 > 29.8 rejects rank 0; 12 < 15.5 does not reject rank $\le 1$; rank 1. With 40, 12, 5: still rank 1, because the rule stops at the first non-rejection and never looks at the third row.

**Q3.4.** It's upper triangular, so the eigenvalues are the diagonal entries, $-0.1$ and 0; rank 1 (the second row is zero, the first is not).

Next: lecture 02c, Diagnostics and multiple testing.