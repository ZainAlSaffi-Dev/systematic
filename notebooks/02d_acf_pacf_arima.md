# 02d · ACF, PACF and ARIMA

Lectures 02a to 02c asked yes-or-no questions of a series: is it stationary, is it cointegrated, is there any autocorrelation at all. This lecture looks at the memory of a series lag by lag, and then at the family of models built from that memory.

- The **autocorrelation function** (ACF) is one number for each lag: how strongly a value is related to the value that many rows earlier.
- The **partial autocorrelation function** (PACF) is the same question with the shorter lags taken out first.
- **ARIMA** is a family of models that writes the next value of a series from its own past. The name has three parts: AR (autoregressive, weights on past values), I (integrated, the series is differenced first) and MA (moving average, weights on past shocks).

A stat-arb trader meets all three, because the Ornstein-Uhlenbeck model of lecture 04 is the smallest AR model, and the ACF and PACF are the check that it is enough for a given spread. The residuals of any model are also checked with an ACF, and the most common pattern in tick data, a price that jumps and jumps back, is the smallest MA model.

The lecture opens with the arithmetic on eight made-up values (**Start here**), and sections 1 to 12 then build each piece. Section 13 takes the idea to two series, where the **Granger causality test** asks whether the past of one series helps predict another. Section 14 puts the charts of lectures 02a to 02d on one page with `plots.plot_series_summary`.

## What you'll be able to do after this lecture

- Compute an autocorrelation by hand and with `acf`.
- Read an ACF chart: what the shaded band is, and how many bars fall outside it by luck.
- Explain what the PACF removes, and compute it at lag 2 by hand.
- Write down the AR, MA and ARMA models and recognise each from its two charts.
- Say what the $d$ in ARIMA($p$, $d$, $q$) does, choose it with the ADF test, and recognise a series that was differenced once too often.
- Fit an ARIMA with statsmodels, read the table of fitted numbers, choose the order with the BIC and check the residuals.
- Produce a forecast with its interval, and work out how much of the next move it explains.
- Test whether one series moves before another with the Granger causality test, and name the situations where it rejects with no lead.
- Draw one page that describes a series with `plot_series_summary`, and read each of its panels.

## What you need first

- Lecture 02a, sections 2 and 3: white noise, the random walk, the AR(1), stationarity and the ADF test.
- Lecture 02c, section 3: the Ljung-Box test.
- Lecture 00b, section 4: `shift` and `diff`.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from scipy.stats import f as f_distribution
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, pacf

from systematic import data, orderbook, plots, signals
from systematic import stats_tests as st
from systematic.ou import fit_ou

%matplotlib inline
```

## Start here: does this row tell you anything about the next one?

**The problem.** A series has memory when knowing its recent values helps to guess the next one. A trader needs to know whether a spread, or a series of returns, has any, at which lags, and in which direction. The measurement is one multiplication per pair of rows.

**Prerequisites:** averaging, subtracting and multiplying. Nothing else.

**The words.**

- A **lag** is a number of rows back. Lag 1 pairs each row with the row before it. Lag 2 pairs each row with the row two before it.
- A **deviation** is a value minus the average of the whole series.
- The **autocorrelation at lag $k$** multiplies each deviation by the deviation $k$ rows earlier, adds the products up, and divides by the sum of the squared deviations. It is a number between $-1$ and 1.
- The **ACF** is the list of those numbers for lag 1, lag 2, lag 3 and so on, usually drawn as bars.

**The data.** Eight made-up values. Their average is $40 / 8 = 5$.

| row | value | deviation | deviation 1 row earlier | product |
|---|---|---|---|---|
| 0 | 6 | 1 | none | none |
| 1 | 7 | 2 | 1 | 2 |
| 2 | 6 | 1 | 2 | 2 |
| 3 | 4 | $-1$ | 1 | $-1$ |
| 4 | 3 | $-2$ | $-1$ | 2 |
| 5 | 4 | $-1$ | $-2$ | 2 |
| 6 | 5 | 0 | $-1$ | 0 |
| 7 | 5 | 0 | 0 | 0 |

**By hand, lag 1.**

- The squared deviations add up to $1 + 4 + 1 + 1 + 4 + 1 + 0 + 0 = 12$.
- The products add up to $2 + 2 - 1 + 2 + 2 + 0 + 0 = 7$.
- The autocorrelation at lag 1 is $7 / 12 = 0.583$.

A product is positive when a row and the row before it are on the same side of the average. Four of the seven products are positive, one is negative and two are 0, so the sum is positive, which says that a value above 5 tends to be followed by a value above 5.

**By hand, lags 2 and 3.** Pair each deviation with the one 2 rows earlier: the products are $1, -2, -2, 1, 0, 0$, which add up to $-2$, and $-2 / 12 = -0.167$. With the one 3 rows earlier: $-1, -4, -1, 0, 0$, which add up to $-6$, and $-6 / 12 = -0.5$. Three rows later this series tends to be on the other side of its average.

**What 8 rows are worth.** Very little. Section 2 gives the size an autocorrelation can reach by luck on $n$ rows, which is $1.96 / \sqrt{n}$. For 8 rows that is 0.69, and none of the three numbers is larger. The example shows the arithmetic, and it does not show a finding.

### The second idea: a lag-2 link that is only two lag-1 links

Take the rule of lecture 04: each row keeps a share of 0.5 of the previous row's deviation, and nothing else connects the rows.

- Lag 1: the autocorrelation is 0.5.
- Lag 2: row $t$ keeps 0.5 of row $t-1$, which kept 0.5 of row $t-2$. So row $t$ carries $0.5 \times 0.5 = 0.25$ of row $t-2$. The autocorrelation at lag 2 is 0.25.
- Lag 3: $0.5 \times 0.5 \times 0.5 = 0.125$.

The ACF shows three bars, although the rule has only one link, between neighbouring rows. The **partial autocorrelation** at lag 2 is what is left of the lag-2 relationship after the part that travels through row $t-1$ has been taken out. For this rule nothing is left.

| lag | autocorrelation | partial autocorrelation |
|---|---|---|
| 1 | 0.5 | 0.5 |
| 2 | 0.25 | 0 |
| 3 | 0.125 | 0 |

The ACF says how much a value has in common with each earlier value. The PACF says how many earlier values a model needs, and here it needs one.

| piece of the example | where the lecture builds it |
|---|---|
| the autocorrelation at one lag | section 1 |
| the size that luck alone produces, and the chart | section 2 |
| the partial autocorrelation | section 3 |
| models with weights on past values (AR) | section 4 |
| models with weights on past shocks (MA) | section 5 |
| both together, and the table for reading the two charts | section 6 |
| differencing a price first (the I) | section 7 |
| fitting, choosing the order, checking the residuals | sections 8 to 10 |
| forecasts and what they are worth | section 11 |
| real data | section 12 |

**Nearest related concept:** the correlation between two series (lecture 00b, section 5.4). The similarity: both multiply deviations of paired values and scale the sum to lie between $-1$ and 1. The difference: an ordinary correlation pairs two different series row by row and gives one number, while an autocorrelation pairs one series with a copy of itself moved down by $k$ rows, so there is one number for every $k$.

The code below builds the table, computes the three autocorrelations and draws them.

```python
toy_values = pd.Series([6.0, 7, 6, 4, 3, 4, 5, 5], name="value")
toy_table = pd.DataFrame({"value": toy_values})
toy_table["deviation"] = toy_table["value"] - toy_table["value"].mean()        # distance from the average, which is 5
toy_table["deviation 1 row earlier"] = toy_table["deviation"].shift(1)         # the same column moved down by one row
toy_table["product"] = toy_table["deviation"] * toy_table["deviation 1 row earlier"]
display(toy_table)

sum_of_squares = (toy_table["deviation"] ** 2).sum()
toy_autocorrelations = {}
for lag in (1, 2, 3):
    products = toy_table["deviation"] * toy_table["deviation"].shift(lag)       # pair each row with the row `lag` rows earlier
    toy_autocorrelations[lag] = products.sum() / sum_of_squares                 # .sum() skips the rows that have no partner
toy_result = pd.Series(toy_autocorrelations, name="autocorrelation").rename_axis("lag").to_frame()
display(toy_result.round(3))

figure, charts = plt.subplots(1, 3, figsize=(12, 3))
toy_values.plot(ax=charts[0], marker="o", title="the 8 values")
charts[0].axhline(toy_values.mean(), color="grey", linestyle="--")
charts[0].set_xlabel("row")
charts[1].scatter(toy_table["deviation 1 row earlier"], toy_table["deviation"])
charts[1].axhline(0, color="grey", linewidth=0.8); charts[1].axvline(0, color="grey", linewidth=0.8)
charts[1].set_xlabel("deviation 1 row earlier"); charts[1].set_ylabel("deviation"); charts[1].set_title("each row against the row before")
charts[2].bar(toy_result.index, toy_result["autocorrelation"])
charts[2].axhline(0, color="grey", linewidth=0.8)
charts[2].set_xticks([1, 2, 3]); charts[2].set_xlabel("lag"); charts[2].set_title("autocorrelation at lags 1, 2, 3")
plt.tight_layout()
```

**The code, line by line.**

- `toy_table["deviation"].shift(1)` moves the column down by one row, so each row sits next to the row before it. Row 0 has no row before it and gets `NaN`, the pandas marker for a missing value.
- In the loop, `shift(lag)` does the same for 2 and 3 rows. `products.sum()` skips the missing rows, so lag 1 adds 7 products, lag 2 adds 6 and lag 3 adds 5.
- Every lag is divided by the same `sum_of_squares`, 12, which uses all 8 rows.

**How to read the output.**

- The first table is the hand table, with product sum 7. The second table repeats the three hand results: 0.583, $-0.167$ and $-0.5$.
- Left chart: the series stays on one side of its average for a few rows at a time. That is what a positive lag-1 autocorrelation looks like.
- Middle chart: each dot is one row (vertical) against the row before it (horizontal). Dots in the top-right and bottom-left quarters are pairs on the same side of the average. The cloud slopes upwards, which is the 0.583.
- Right chart: the three autocorrelations as bars. This is an ACF chart with three lags.

**Common mistakes.**

- **Reading bars from a short series.** On 8 rows a bar of 0.58 is inside what luck produces.
- **Subtracting a different average for each lag.** The definition uses the average of the whole series for every pair. Section 1 shows a function that does not, and how far it lands from this one.

## 1. The autocorrelation at one lag

**The problem.** The Start here section did the calculation on eight rows. Here it gets its symbols and a function, so the same number can be computed on any series and compared with what the libraries return.

**Prerequisites.** Start here.

$$
\hat\rho_k = \frac{\sum_{t=k+1}^{n} (x_t - \bar x)(x_{t-k} - \bar x)}{\sum_{t=1}^{n} (x_t - \bar x)^2}
$$

| Symbol | Name | What it is | Value in the example |
|---|---|---|---|
| $x_t$ | value | the series at row $t$ | 6, 7, 6, 4, 3, 4, 5, 5 |
| $n$ | number of rows | length of the series | 8 |
| $\bar x$ | mean | the average of all $n$ values | 5 |
| $k$ | lag | how many rows back the partner is | 1, 2, 3 |
| $x_t - \bar x$ | deviation | distance of row $t$ from the mean | 1, 2, 1, $-1$, ... |
| $\hat\rho_k$ | sample autocorrelation at lag $k$ | the number computed from the data. The hat marks an estimate | 0.583 at lag 1 |

Three facts follow from the formula.

- At lag 0 the top and the bottom are the same sum, so $\hat\rho_0 = 1$. Libraries return it as the first entry.
- The top adds $n - k$ products and the bottom adds $n$ squares. At long lags the top has fewer terms, so the estimate is pulled towards 0, which is why the largest lag should stay far below $n$.
- The value lies between $-1$ and 1.

**Which series to use.** The formula assumes one fixed mean $\bar x$ and a spread of values around it that does not change, which is what a stationary series is (lecture 02a, section 2): returns, price changes, or a spread that has passed its tests. Section 2 shows what the formula gives on a price.

```python
def autocorrelation(series, lag):
    """Correlation of a series with itself `lag` rows earlier."""
    deviation = series - series.mean()                 # distance of every value from the average
    products = deviation * deviation.shift(lag)        # each row times the row `lag` rows earlier
    return products.sum() / (deviation ** 2).sum()     # divide by the sum of squared deviations of all rows


lag_numbers = pd.Index([1, 2, 3], name="lag")
comparison = pd.DataFrame({
    "the function above": [autocorrelation(toy_values, lag) for lag in lag_numbers],
    "statsmodels acf": acf(toy_values, nlags=3)[1:],                       # position 0 is lag 0, which is always 1
    "pandas autocorr": [toy_values.autocorr(lag) for lag in lag_numbers],
}, index=lag_numbers)
display(comparison.round(4))
```

**The code, line by line.**

- `autocorrelation` is the formula: deviations, products with the shifted copy, divided by the sum of squares.
- `acf(toy_values, nlags=3)` is the statsmodels function. It returns lags 0 to 3, and `[1:]` drops lag 0.
- `toy_values.autocorr(lag)` is the pandas method.

**How to read the output.** The function and `acf` agree to 4 decimals: 0.5833, $-0.1667$ and $-0.5$. The pandas column is different, 0.6133, $-0.2462$ and $-0.9456$, because pandas computes an ordinary correlation between the column and its shifted copy. It keeps only the rows where both exist, and gives each of the two shortened columns its own mean and its own standard deviation. At lag 3 that leaves 5 pairs, and the result is $-0.95$ where the definition gives $-0.5$.

**What to look for.** On a long series the two agree closely. Use `acf` anyway, because the band of section 2 and every model in this lecture are built on its definition.

## 2. The ACF chart and its band

**The problem.** No sample autocorrelation is exactly 0, even for a series with no memory. Before reading a bar as memory, you need to know the size that luck alone produces.

**Prerequisites.** Section 1. Lecture 02c, section 3, step 1.

**White noise** is a series in which every value is drawn on its own, with the same mean and the same standard deviation, unrelated to every other value (lecture 02a, section 2). Its true autocorrelation is 0 at every lag. For such a series each $\hat\rho_k$ is approximately normal with mean 0 and standard deviation $1/\sqrt{n}$, and 95% of a normal distribution lies within 1.96 standard deviations of its mean, which gives the band:

$$
\pm \frac{1.96}{\sqrt{n}}
$$

| Symbol | Name | What it is | Value here |
|---|---|---|---|
| $n$ | number of rows | length of the series | 3,000 |
| $1.96/\sqrt{n}$ | band | the size a bar reaches by luck 1 time in 20 on white noise | 0.0358 |

A bar inside the band is what white noise would give. A bar outside is evidence of memory at that lag, with one condition: **on white noise 5% of the bars are outside by construction**, so a chart with 40 lags has 2 bars outside on average and no memory at all.

**Nearest related concept:** the Ljung-Box test (lecture 02c, section 3). The similarity: both judge sample autocorrelations against what white noise gives. The difference: the band judges one lag at a time, so looking at 40 bars is 40 tests, while Ljung-Box combines the lags into one statistic and one p-value.

The cell draws the ACF of three series of 3,000 rows: white noise, a random walk made by adding that noise up, and the changes of the random walk.

```python
n_rows = 3000
generator = np.random.default_rng(1)
white_noise = pd.Series(generator.normal(size=n_rows))     # every value is drawn on its own: no memory
random_walk = white_noise.cumsum()                         # the running total of the noise: a made-up price
band = 1.96 / np.sqrt(n_rows)

figure, charts = plt.subplots(1, 3, figsize=(13, 3))
chart_settings = dict(lags=40, zero=False, bartlett_confint=False, auto_ylims=True)
plot_acf(white_noise, ax=charts[0], title="white noise", **chart_settings)
plot_acf(random_walk, ax=charts[1], title="random walk: the levels", **chart_settings)
plot_acf(random_walk.diff().dropna(), ax=charts[2], title="random walk: the changes", **chart_settings)
for chart in charts:
    chart.set_xlabel("lag")
plt.tight_layout()

noise_bars = acf(white_noise, nlags=40)[1:]
walk_bars = acf(random_walk, nlags=40)
band_table = pd.DataFrame({
    "value": [band, (np.abs(noise_bars) > band).sum(), np.abs(noise_bars).max(), walk_bars[1], walk_bars[10], walk_bars[40]],
}, index=["band: 1.96 / sqrt(3000)", "white noise: bars outside the band, of 40", "white noise: largest bar",
          "random walk levels: lag 1", "random walk levels: lag 10", "random walk levels: lag 40"])
display(band_table.round(4))
print("white noise: lags outside the band:", (np.flatnonzero(np.abs(noise_bars) > band) + 1).tolist())
```

**The code, line by line.**

- `white_noise.cumsum()` is the running total of the noise. That is a random walk: each value is the previous value plus a new shock.
- `plot_acf(series, lags=40, zero=False, bartlett_confint=False, auto_ylims=True)` draws the bars for lags 1 to 40. `zero=False` leaves out lag 0, which is always 1 and would flatten the rest of the chart. `bartlett_confint=False` draws the band of this section, the same width at every lag. Without that argument statsmodels draws a band that widens with the lag, which is the right one for a different question (whether a moving-average model of a given order is enough). `auto_ylims=True` fits the vertical axis to the bars.

**How to read the output.**

- **White noise (left).** The band is $\pm 0.0358$. Two of the 40 bars are outside it, at lags 8 and 20, and the largest is 0.0432. Two of 40 is the 5% that luck gives.
- **Random walk, the levels (middle).** Every bar is near 1: 0.9975 at lag 1, 0.9749 at lag 10 and 0.9065 at lag 40. A random walk has no fixed mean, so "deviation from the mean" in the formula has no meaning for it. The bars say only that the series is at a similar level for long stretches, which is true of any price.
- **Random walk, the changes (right).** The same picture as white noise, because the changes of this walk are that noise.

**What to look for.** An ACF that starts near 1 and falls very slowly means the series is not stationary, so take changes, or log returns, and draw the chart again.

**Common mistakes.**

- **Drawing the ACF of a price and reading it as momentum.** Every price gives the middle chart.
- **Counting every bar outside the band as a finding.** Expect 1 in 20 from luck, and run `stats_tests.ljung_box_test` for one answer over all the lags.
- **Too many lags on a short series.** The bars at long lags are computed from few pairs.

## 3. The PACF: what is left at a lag after the shorter lags are removed

**The problem.** The ACF of the "share kept" rule has a bar at every lag, although the rule links only neighbouring rows. To choose a model you need to know how many direct links there are, and the PACF counts them.

**Prerequisites.** Sections 1 and 2. Lecture 02a, section 2 (the AR(1)).

**Definition.** The **partial autocorrelation at lag $k$**, written $\phi_{kk}$, is the weight on $x_{t-k}$ when $x_t$ is regressed on the $k$ values before it:

$$
x_t = c + \phi_{k1}\, x_{t-1} + \phi_{k2}\, x_{t-2} + \dots + \phi_{kk}\, x_{t-k} + \text{error}
$$

| Symbol | Name | What it is |
|---|---|---|
| $c$ | constant | the intercept of the regression |
| $\phi_{kj}$ | weight on lag $j$ | the weight on $x_{t-j}$ in the regression that uses $k$ lags |
| $\phi_{kk}$ | partial autocorrelation at lag $k$ | the last of those weights: what lag $k$ adds once lags 1 to $k-1$ are already in the regression |

A regression weight measures what one input adds with the other inputs held fixed (lecture 03, section 2 for one input; lecture 08a, section 7 for several). So $\phi_{kk}$ is the relationship between $x_t$ and $x_{t-k}$ that does not travel through the rows in between.

At lag 1 there are no rows in between, so the PACF and the ACF are the same number: $\phi_{11} = \rho_1$. At lag 2 the regression has a closed form in terms of the ACF:

$$
\phi_{22} = \frac{\rho_2 - \rho_1^2}{1 - \rho_1^2}
$$

$\rho_1^2$ is the lag-2 autocorrelation that two lag-1 links produce on their own. The top of the fraction is what the data shows beyond that.

**By hand.**

- The rule of Start here: $\rho_1 = 0.5$, $\rho_2 = 0.25$. Then $\phi_{22} = (0.25 - 0.25)/(1 - 0.25) = 0$, so there is nothing beyond the chain.
- A series with $\rho_1 = 0.6$ and $\rho_2 = 0.5$: two lag-1 links give only $0.36$. Then $\phi_{22} = (0.5 - 0.36)/(1 - 0.36) = 0.14/0.64 = 0.219$, so there is a direct link at lag 2.

**Nearest related concept:** the ACF. The similarity: both give one number per lag between $-1$ and 1, with the same band $\pm 1.96/\sqrt{n}$. The difference: the ACF at lag $k$ is the total relationship between rows $k$ apart, including what is passed along through the rows in between, while the PACF at lag $k$ is only the part that is not passed along.

The cell simulates an **AR(1)**: each value is 0.7 times the previous value plus a new shock. Its true ACF at lag $k$ is $0.7^k$, by the chain argument. It then computes the PACF at lag 2 in three ways.

```python
shocks = generator.normal(size=n_rows)
ar_one_values = np.zeros(n_rows)
for row in range(1, n_rows):
    ar_one_values[row] = 0.7 * ar_one_values[row - 1] + shocks[row]      # keep 0.7 of the last value, add a new shock
ar_one = pd.Series(ar_one_values)

memory_table = pd.DataFrame({
    "ACF": acf(ar_one, nlags=5)[1:],
    "0.7 to the power of the lag": 0.7 ** np.arange(1, 6),
    "PACF": pacf(ar_one, nlags=5, method="ywm")[1:],
}, index=pd.Index(range(1, 6), name="lag"))
display(memory_table.round(3))

# The PACF at lag 2, two more ways.
rho_one, rho_two = acf(ar_one, nlags=2)[1:]
from_the_formula = (rho_two - rho_one ** 2) / (1 - rho_one ** 2)
lagged = pd.DataFrame({"now": ar_one, "1 row earlier": ar_one.shift(1), "2 rows earlier": ar_one.shift(2)}).dropna()
columns = np.column_stack([np.ones(len(lagged)), lagged["1 row earlier"], lagged["2 rows earlier"]])
weights = np.linalg.lstsq(columns, lagged["now"], rcond=None)[0]         # least squares: constant, weight on lag 1, weight on lag 2
display(pd.DataFrame({"PACF at lag 2": [memory_table.loc[2, "PACF"], from_the_formula, weights[2]]},
                     index=["statsmodels pacf", "formula from the ACF", "regression weight on the value 2 rows earlier"]).round(4))


def memory_charts(series, title, lags=20):
    """Draw the ACF and the PACF of one series next to each other."""
    figure, charts = plt.subplots(1, 2, figsize=(11, 2.8))
    plot_acf(series, lags=lags, zero=False, bartlett_confint=False, auto_ylims=True, ax=charts[0], title=f"{title}: ACF")
    plot_pacf(series, lags=lags, zero=False, method="ywm", auto_ylims=True, ax=charts[1], title=f"{title}: PACF")
    for chart in charts:
        chart.set_xlabel("lag")
    plt.tight_layout()


memory_charts(ar_one, "AR(1) with weight 0.7")
```

**The code, line by line.**

- The loop builds the AR(1) one row at a time: `0.7 * ar_one_values[row - 1] + shocks[row]`.
- `pacf(ar_one, nlags=5, method="ywm")` returns the partial autocorrelations for lags 0 to 5. `method="ywm"` computes them from the sample ACF, which is the same method `plot_pacf` uses by default.
- `from_the_formula` is the lag-2 formula above with the sample values of $\rho_1$ and $\rho_2$.
- `np.linalg.lstsq(columns, lagged["now"], rcond=None)[0]` is ordinary least squares: the three weights (constant, value 1 row earlier, value 2 rows earlier) that make the squared errors smallest. `weights[2]` is the weight on the value 2 rows earlier.
- `memory_charts` draws the ACF and the PACF of one series next to each other. The rest of the lecture reuses it.

**How to read the output.**

- The ACF column is 0.699, 0.492, 0.343, 0.245, 0.176. The chain argument gives 0.700, 0.490, 0.343, 0.240, 0.168. The sample follows $0.7^k$ closely.
- The PACF column is 0.699 at lag 1 and then 0.007, $-0.007$, 0.010 and 0.003. The band is 0.0358, so lags 2 to 5 are indistinguishable from 0.
- The three routes to the PACF at lag 2 give 0.0072, 0.0072 and 0.0074. The regression is a slightly different estimate of the same number, because it drops the first two rows, and it differs in the fourth decimal.
- In the charts the ACF falls away gradually over about 10 lags, and the PACF has one bar.

**What to look for.** A PACF with one bar and an ACF that fades by a constant factor is the mark of an AR(1), and the factor is the weight.

**Common mistake.** Reading the long row of ACF bars as "this series depends on its value 8 rows ago". The series depends on the row before it, and the earlier rows matter only through that one.

## 4. AR($p$): the next value from the last $p$ values

**The problem.** The AR(1) uses one past value, but some series need more, for example a spread whose last move tends to continue for a row before it reverses. The model then has to allow a weight on each of several past values.

**Prerequisites.** Section 3.

An **autoregressive model of order $p$**, AR($p$), writes each value as a constant level plus weights on the last $p$ deviations from that level, plus a new shock:

$$
x_t - \mu = \phi_1 (x_{t-1} - \mu) + \phi_2 (x_{t-2} - \mu) + \dots + \phi_p (x_{t-p} - \mu) + \varepsilon_t
$$

| Symbol | Name | What it is | Value in the example |
|---|---|---|---|
| $\mu$ | mean | the level the series stays around | 0 |
| $p$ | AR order | how many past values have a weight | 2 |
| $\phi_i$ | AR weight | the weight on the value $i$ rows earlier | $\phi_1 = 0.5$, $\phi_2 = 0.3$ |
| $\varepsilon_t$ | shock | new at row $t$, white noise with standard deviation $\sigma$ | $\sigma = 1$ |

"Autoregressive" means a regression of the series on its own past.

**The mark of an AR($p$) in the two charts.**

- **ACF: tails off.** Every past value is passed along through the chain, so the bars fade gradually and never stop at a fixed lag.
- **PACF: cuts off after lag $p$.** There are $p$ direct links, so the PACF has $p$ bars and is 0 from lag $p + 1$ on. The last bar equals the last weight: $\phi_{pp} = \phi_p$.

**By hand for the example.** The lag-1 autocorrelation of an AR(2) satisfies $\rho_1 = \phi_1 + \phi_2 \rho_1$: the direct weight, plus the weight on lag 2 times the link between rows $t-2$ and $t-1$. So $\rho_1 = \phi_1 / (1 - \phi_2) = 0.5 / 0.7 = 0.714$. The PACF at lag 2 is $\phi_2 = 0.3$, and it is 0 after that.

**When the series is stationary.** The weights must not make the series grow without limit. For an AR(1) the condition is $\lvert \phi_1 \rvert < 1$. With $\phi_1 = 1$ the model is the random walk of lecture 02a, and the ADF test is the test of that boundary. For higher orders the condition involves all the weights together, and statsmodels keeps the fitted weights inside the range that satisfies it.

**Nearest related concept:** the Ornstein-Uhlenbeck model of lecture 04. It is the AR(1): the "share kept" is $\phi_1$, the "level" is $\mu$, and the half-life is $\ln 0.5 / \ln \phi_1$. The difference is one of description, because lecture 04 writes the model in continuous time and reads trading quantities from it, while this lecture treats it as the first member of a family and asks whether the data needs a larger member.

The cell defines a function that simulates any model of this family, and uses it for an AR(2) with weights 0.5 and 0.3.

```python
def simulate_arma(ar_weights, ma_weights, n_rows, seed):
    """Make a series from weights on its own past values and weights on its past shocks."""
    generator = np.random.default_rng(seed)
    shocks = generator.normal(size=n_rows)                 # one new random number per row
    values = np.zeros(n_rows)
    for row in range(n_rows):
        # enumerate(..., start=1) pairs the first weight with lag 1, the second with lag 2, and so on.
        from_past_values = sum(weight * values[row - lag] for lag, weight in enumerate(ar_weights, start=1) if row >= lag)
        from_past_shocks = sum(weight * shocks[row - lag] for lag, weight in enumerate(ma_weights, start=1) if row >= lag)
        values[row] = from_past_values + shocks[row] + from_past_shocks
    return pd.Series(values)


ar_two = simulate_arma(ar_weights=[0.5, 0.3], ma_weights=[], n_rows=n_rows, seed=3)
display(pd.DataFrame({"ACF": acf(ar_two, nlags=6)[1:], "PACF": pacf(ar_two, nlags=6, method="ywm")[1:]},
                     index=pd.Index(range(1, 7), name="lag")).round(3))
memory_charts(ar_two, "AR(2) with weights 0.5 and 0.3")
```

**The code, line by line.**

- `shocks = generator.normal(size=n_rows)` draws one random number per row.
- `enumerate(ar_weights, start=1)` hands out the weights with their lags: `(1, 0.5)` and `(2, 0.3)`. `values[row - lag]` is the value that many rows earlier, and `if row >= lag` skips lags that would reach before row 0.
- `from_past_shocks` does the same with weights on earlier shocks. The list is empty here, and section 5 uses it.
- `values[row] = from_past_values + shocks[row] + from_past_shocks` is the model equation with $\mu = 0$.

**How to read the output.**

- ACF: 0.724, 0.660, 0.550, 0.472, 0.398, 0.328. It tails off, and lag 1 is close to the 0.714 computed by hand.
- PACF: 0.724 at lag 1, 0.285 at lag 2, then 0.004, $-0.005$, $-0.007$ and $-0.026$. Two bars, and the second is close to the planted weight 0.3. From lag 3 on the bars are inside the band of 0.0358.

**What to look for.** Count the PACF bars outside the band before the first one inside it. That count is the candidate for $p$.

**Common mistake.** Reading the first PACF bar as the first weight. It is $\rho_1 = 0.714$, while the planted $\phi_1$ is 0.5, because only the last bar equals a weight. The weights themselves come from the fit in section 8.

## 5. MA($q$): the next value from the last $q$ shocks

**The problem.** Some memory does not come from the level of the series. A shock arrives, part of it is still felt on the next row, and then it is gone. A recording error in a price does this: it enters one change with one sign and the next change with the other sign. An AR model describes that badly, while a model with weights on past shocks describes it in one number.

**Prerequisites.** Section 4.

A **moving-average model of order $q$**, MA($q$), writes each value as a level, a new shock, and weights on the last $q$ shocks:

$$
x_t = \mu + \varepsilon_t + \theta_1 \varepsilon_{t-1} + \dots + \theta_q \varepsilon_{t-q}
$$

| Symbol | Name | What it is | Value in the example |
|---|---|---|---|
| $q$ | MA order | how many past shocks have a weight | 1 |
| $\theta_j$ | MA weight | the weight on the shock $j$ rows earlier | $\theta_1 = 0.6$ |
| $\varepsilon_t$ | shock | white noise with standard deviation $\sigma$. It is never observed directly | $\sigma = 1$ |

**Nearest related concept:** the rolling mean of lecture 00b, section 4.3, which is also called a moving average. The similarity is the name and the idea of a weighted sum over a short window. The difference: a rolling mean averages past **values** of the series, which you can see, and it is a way of smoothing data, while an MA model is a statement about how the series is produced from past **shocks**, which you cannot see and which the fit has to work out.

**By hand, MA(1) with $\theta_1 = 0.6$.**

- $x_t = \varepsilon_t + 0.6\,\varepsilon_{t-1}$ and $x_{t-1} = \varepsilon_{t-1} + 0.6\,\varepsilon_{t-2}$.
- The variance of $x_t$ is $\sigma^2 (1 + 0.6^2) = 1.36\,\sigma^2$, because the two shocks are unrelated and variances of unrelated terms add.
- $x_t$ and $x_{t-1}$ share exactly one shock, $\varepsilon_{t-1}$, with weights 0.6 and 1. Their covariance is $0.6\,\sigma^2$.
- So $\rho_1 = 0.6 / 1.36 = 0.441$. In general $\rho_1 = \theta_1 / (1 + \theta_1^2)$.
- $x_t$ and $x_{t-2}$ share no shock, so $\rho_2 = 0$, and the same holds for every longer lag.

**The mark of an MA($q$) in the two charts.**

- **ACF: cuts off after lag $q$.** Rows more than $q$ apart share no shock.
- **PACF: tails off.** Removing the shorter lags leaves a remainder at every lag, which shrinks and, for a positive weight, alternates in sign.

It is the AR picture with the two charts exchanged.

```python
ma_one = simulate_arma(ar_weights=[], ma_weights=[0.6], n_rows=n_rows, seed=4)
display(pd.DataFrame({"ACF": acf(ma_one, nlags=6)[1:], "PACF": pacf(ma_one, nlags=6, method="ywm")[1:]},
                     index=pd.Index(range(1, 7), name="lag")).round(3))
print("lag 1 by hand: 0.6 / (1 + 0.6 ** 2) =", round(0.6 / (1 + 0.6 ** 2), 3))
memory_charts(ma_one, "MA(1) with weight 0.6")
```

**How to read the output.**

- ACF: 0.438 at lag 1, against 0.441 by hand. Then 0.015, 0.007, $-0.010$, $-0.008$ and $-0.018$, all inside the band of 0.0358. One bar, and nothing after it.
- PACF: 0.438, $-0.218$, 0.123, $-0.083$, 0.045, $-0.048$. The size shrinks at each lag and the sign alternates.

### The MA(1) a trader meets: a price recorded with an error

Suppose the true value of an asset is a random walk, and each recorded price is the true value plus a small error that is unrelated from row to row. A trade that prints at the bid on one row and at the ask on the next does this, and so does a quote that flickers by a tick.

- The recorded change is the true change, plus the new error, minus the previous error.
- Two neighbouring recorded changes share one error, with weight $-1$ in the first and $+1$ in the second. Their covariance is minus the variance of the error.
- Take true changes with variance 1 and an error of $+0.5$ or $-0.5$, which has variance 0.25. The variance of a recorded change is $1 + 2 \times 0.25 = 1.5$, and the lag-1 autocorrelation is $-0.25 / 1.5 = -0.167$.
- Changes two rows apart share no error, so every longer lag is 0.

The name for this in market data is **bid-ask bounce**, and its mark is one negative ACF bar at lag 1 in the changes.

```python
bounce_generator = np.random.default_rng(6)
true_value = 100 + pd.Series(bounce_generator.normal(size=n_rows)).cumsum()        # a random walk: changes with no memory
price_error = pd.Series(bounce_generator.choice([-0.5, 0.5], size=n_rows))        # each row is recorded 0.5 too high or 0.5 too low
observed_price = true_value + price_error

bounce_table = pd.DataFrame({
    "changes of the true value": acf(true_value.diff().dropna(), nlags=4)[1:],
    "changes of the observed price": acf(observed_price.diff().dropna(), nlags=4)[1:],
}, index=pd.Index(range(1, 5), name="lag"))
display(bounce_table.round(3))
print("lag 1 by hand: -0.25 / (1 + 2 * 0.25) =", round(-0.25 / 1.5, 3), "| band:", round(band, 3))
memory_charts(observed_price.diff().dropna(), "changes of the observed price", lags=12)
```

**The code, line by line.**

- `true_value` is 100 plus the running total of normal shocks: a random walk.
- `bounce_generator.choice([-0.5, 0.5], size=n_rows)` picks $-0.5$ or $+0.5$ for each row with equal chance. That is the recording error.
- `.diff().dropna()` takes the change from one row to the next and removes the first row, which has no change.

**How to read the output.**

- The changes of the true value have no autocorrelation: $-0.000$, 0.016, 0.001, 0.015, all inside the band of 0.036.
- The changes of the recorded price have $-0.176$ at lag 1, against $-0.167$ by hand, and then $-0.002$, 0.012 and 0.007.
- The charts show the MA(1) mark. The ACF has one bar, and it is negative. The PACF has the same first bar and a much smaller second bar of the same sign, about $-0.03$. With a weight this small the tail of the PACF is short.

**What to look for.** A single negative bar at lag 1 in price changes is more often a property of how the price was recorded than a reversal to trade. Section 12.2 measures it on real ticks and compares it with the cost of trading.

**Common mistake.** Building a strategy that sells after an up-tick and buys after a down-tick because the lag-1 autocorrelation is negative. The error is about the size of the half spread, and trading against it means paying that half spread.

## 6. ARMA($p$, $q$), and the table for reading the two charts

**The problem.** A series can have both kinds of memory: a level that fades, and shocks that are still felt for a row or two, so the two models are added together.

**Prerequisites.** Sections 4 and 5.

An **ARMA($p$, $q$)** has $p$ weights on past values and $q$ weights on past shocks:

$$
x_t - \mu = \sum_{i=1}^{p} \phi_i (x_{t-i} - \mu) + \varepsilon_t + \sum_{j=1}^{q} \theta_j \varepsilon_{t-j}
$$

The symbols are those of sections 4 and 5. An AR($p$) is an ARMA($p$, 0) and an MA($q$) is an ARMA(0, $q$). White noise is ARMA(0, 0).

**The table.** This is what the two charts are for.

| the series is | ACF | PACF |
|---|---|---|
| white noise | every bar inside the band | every bar inside the band |
| AR($p$) | tails off | cuts off after lag $p$ |
| MA($q$) | cuts off after lag $q$ | tails off |
| ARMA($p$, $q$) with both above 0 | tails off | tails off |
| not stationary, such as a price | starts near 1 and falls very slowly | one bar near 1 at lag 1 |

"Cuts off" means the bars drop inside the band at one lag and stay there. "Tails off" means they shrink gradually.

When both charts tail off, the charts cannot give $p$ and $q$, so section 9 chooses them by fitting several candidates.

The cell simulates an ARMA(1, 1) with $\phi_1 = 0.7$ and $\theta_1 = 0.4$.

```python
arma_series = simulate_arma(ar_weights=[0.7], ma_weights=[0.4], n_rows=n_rows, seed=5)
display(pd.DataFrame({"ACF": acf(arma_series, nlags=6)[1:], "PACF": pacf(arma_series, nlags=6, method="ywm")[1:]},
                     index=pd.Index(range(1, 7), name="lag")).round(3))
memory_charts(arma_series, "ARMA(1, 1) with weights 0.7 and 0.4")
```

**How to read the output.**

- ACF: 0.826, 0.584, 0.421, 0.305, 0.212, 0.147. It tails off. From lag 1 on, each bar is about 0.7 times the one before ($0.584 / 0.826 = 0.71$, $0.421 / 0.584 = 0.72$). That factor is the AR weight, while the MA weight changes only the height of the first bar.
- PACF: 0.826, $-0.309$, 0.155, $-0.072$, 0.003, 0.010. It also tails off, with alternating signs, as in the MA(1).

**What to look for.** Read the table from the bottom row up. First rule out a series that is not stationary. Then look for a clean cut-off in one of the two charts. If neither chart cuts off, the candidate is a small ARMA.

**Common mistakes.**

- **Forcing a cut-off that is not there.** A bar just outside the band at lag 7 after six bars inside it is more likely the 1 in 20 from luck than a seventh weight.
- **Large orders.** In practice $p$ and $q$ above 2 are rarely supported by financial data, and every extra weight is one more number estimated from the same rows.

## 7. The I in ARIMA: differencing

**The problem.** Sections 3 to 6 need a stationary series. A price is not one, but the models can still be used on a price if it is turned into a stationary series first.

**Prerequisites.** Lecture 02a, sections 2 and 3 (unit roots and the ADF test). Lecture 00b, section 4.2 (`diff`).

**Differencing** replaces a series by its changes: $\Delta x_t = x_t - x_{t-1}$. A series that becomes stationary after being differenced $d$ times is called **integrated of order $d$**. A random walk is integrated of order 1, because its changes are white noise.

An **ARIMA($p$, $d$, $q$)** is an ARMA($p$, $q$) fitted to the series after differencing it $d$ times.

| Symbol | Name | What it is | Usual value |
|---|---|---|---|
| $p$ | AR order | weights on past values of the differenced series | 0 to 2 |
| $d$ | order of differencing | how many times the series is differenced first | 0 for a stationary spread, 1 for a price |
| $q$ | MA order | weights on past shocks | 0 to 2 |

Three members worth knowing by name:

- ARIMA(0, 0, 0) is white noise around a level.
- ARIMA(0, 1, 0) is the random walk.
- ARIMA(1, 0, 0) is the AR(1), which is the OU model of lecture 04.

**Choosing $d$.** Use the tests of lecture 02a. If the ADF test does not reject a unit root on the series, difference once and test again. Prices need $d = 1$ almost always, and differencing a log price gives log returns. A spread that passed its cointegration test uses $d = 0$, because differencing it would throw away the level, which is the thing a spread trade uses.

**Differencing once too often.** Differencing a series that was already stationary does damage that has a recognisable mark. Take white noise $\varepsilon_t$. Its change is $\varepsilon_t - \varepsilon_{t-1}$, which is an MA(1) with $\theta_1 = -1$. By the formula of section 5, $\rho_1 = -1 / (1 + 1) = -0.5$, and the variance doubles.

```python
candidates = {
    "random walk": random_walk,
    "random walk, differenced once": random_walk.diff().dropna(),
    "white noise": white_noise,
    "white noise, differenced once": white_noise.diff().dropna(),
}
differencing_table = pd.DataFrame({
    name: {"ADF p-value": st.adf_test(series)["p_value"],
           "ACF at lag 1": acf(series, nlags=1)[1],
           "standard deviation": series.std()}
    for name, series in candidates.items()
}).T
display(differencing_table.round(4))
```

**How to read the output.**

- **Random walk.** The ADF p-value is 0.4066, so a unit root is not rejected, and the ACF at lag 1 is 0.9975. The series is not stationary.
- **Random walk, differenced once.** The ADF p-value prints as 0.0000 and the ACF at lag 1 is 0.0002. One difference was needed, and it was enough: $d = 1$.
- **White noise.** It is already stationary, with a p-value of 0.0000 and an ACF at lag 1 of 0.0003, so here $d = 0$.
- **White noise, differenced once.** The ACF at lag 1 is $-0.4955$, the $-0.5$ computed by hand, and the standard deviation rose from 0.9958 to 1.4082, which is a factor of $\sqrt 2$.

**What to look for.** After differencing, an ACF at lag 1 close to $-0.5$ and a larger standard deviation than before mean the series did not need that difference, so go back one step.

**Common mistakes.**

- **Differencing a spread.** A cointegrated spread is stationary in its level, so its changes are close to over-differenced, and the model fitted to them no longer knows where the level is.
- **Differencing twice "to be safe".** It adds noise and an artificial negative autocorrelation.
- **Differencing across a session break.** The change from one day's close to the next day's open is not a move of one row (lecture 09b, the start).

## 8. Fitting an ARIMA and reading the result

**The problem.** The charts suggest an order, but the weights themselves, and how precisely the data pins them down, come from fitting the model.

**Prerequisites.** Sections 4 to 7.

statsmodels fits the model by **maximum likelihood**: it searches for the weights, the level and the shock variance under which the observed series is most probable. For a pure AR model the result is close to what the least-squares regression of section 3 gives. For a model with MA terms there is no regression to run, because the shocks are not observed, so the search is needed.

```python
fitted = ARIMA(series, order=(p, d, q)).fit()
```

The result has these numbers:

| Name in the output | Symbol | What it is |
|---|---|---|
| `const` | $\mu$ | the level of the series. It is the mean, not the intercept of the regression in section 3. Fitted only when $d = 0$ |
| `ar.L1`, `ar.L2`, ... | $\phi_1, \phi_2, \dots$ | the AR weights, one per lag |
| `ma.L1`, `ma.L2`, ... | $\theta_1, \theta_2, \dots$ | the MA weights, one per lag |
| `sigma2` | $\sigma^2$ | the variance of the shocks |

Each number comes with a **95% confidence interval**: a range that would contain the true number in 95% of repeated samples of this length (lecture 02a, section 1). An interval that contains 0 means the data cannot tell that weight from 0.

The cell fits an AR(2) to the series of section 4, where the planted answer is known: weights 0.5 and 0.3, level 0, shock variance 1.

```python
fitted_ar_two = ARIMA(ar_two, order=(2, 0, 0)).fit()        # order = (AR order, times differenced, MA order)
intervals = fitted_ar_two.conf_int()                         # 95% interval for each number
parameter_table = pd.DataFrame({
    "estimate": fitted_ar_two.params,
    "low (95%)": intervals[0],
    "high (95%)": intervals[1],
    "planted": [0.0, 0.5, 0.3, 1.0],
})
display(parameter_table.round(4))
```

**The code, line by line.**

- `ARIMA(ar_two, order=(2, 0, 0))` describes the model: 2 AR weights, no differencing, no MA weights. `.fit()` runs the search and returns the result.
- `fitted_ar_two.params` holds the fitted numbers by name.
- `fitted_ar_two.conf_int()` returns a table with the lower end of each interval in column `0` and the upper end in column `1`.

**How to read the output.**

- `ar.L1` is 0.5175 with interval 0.4824 to 0.5526, which contains the planted 0.5.
- `ar.L2` is 0.2859 with interval 0.2507 to 0.3212, which contains the planted 0.3. The interval is far from 0, so the second lag is needed.
- `const` is 0.1048 with interval $-0.0775$ to 0.2871. The interval contains the planted 0.
- `sigma2` is 1.0096, against the planted 1.

On 3,000 rows each weight is known to about $\pm 0.035$.

**What to look for.** Read the intervals before the estimates, because a weight whose interval contains 0 has not been shown to be there.

**Changing this for your data.**

- Pass a pandas Series with a plain row-number index, or a numpy array with `series.to_numpy()`. A time index with gaps (nights, weekends) makes statsmodels print a warning about a missing frequency.
- For a price use `order=(p, 1, q)` on the price or the log price. statsmodels then differences inside the model and fits no constant.
- For numbers as small as daily log returns, multiply by 100 first so they are in percent. The search works on the scale of the data, and on very small numbers it can stop early with a warning that it did not converge.

## 9. Choosing the order, then checking the residuals

**The problem.** A larger model always fits the rows it was fitted on at least as well as a smaller one, because it has more numbers to adjust. Choosing the model that fits best therefore always chooses the largest, so the comparison has to charge for each extra number.

**Prerequisites.** Section 8. Lecture 02c, section 3.

Two standard scores do that. Both start from the **log-likelihood** $\ln L$, the logarithm of how probable the fitted model makes the observed series. Higher is a better fit.

$$
\text{AIC} = 2m - 2 \ln L \qquad\qquad \text{BIC} = m \ln n - 2 \ln L
$$

| Symbol | Name | What it is |
|---|---|---|
| $\ln L$ | log-likelihood | fit of the model to the rows. Higher is better |
| $m$ | number of fitted numbers | weights, plus the level, plus the shock variance |
| $n$ | number of rows | length of the series |
| AIC | Akaike information criterion | lower is better. Each extra number costs 2 |
| BIC | Bayesian information criterion | lower is better. Each extra number costs $\ln n$ |

For 3,000 rows $\ln n = 8.0$, so the BIC charges four times as much per number as the AIC and chooses smaller models. Only differences between models on the same data mean anything. A difference of less than about 2 is not a reason to prefer one model.

**Nearest related concept:** the train and test split of lecture 07. The similarity: both exist because the fit on the fitting rows flatters a large model. The difference: AIC and BIC correct the in-sample fit with a formula and need no held-back rows, while a test period measures the forecast directly on rows the model has not seen. For a trading decision the test period is the stronger evidence.

**Then the residuals.** A **residual** is a value minus the model's one-step forecast of it. If the model has captured the memory of the series, its residuals are white noise: every ACF bar inside the band, and a Ljung-Box test that does not reject. If bars remain, the model is missing something.

The first cell fits all nine models with $p$ and $q$ from 0 to 2 to the planted AR(2).

```python
def order_table(values, max_order=2, differences=0):
    """Fit every ARIMA with AR and MA orders from 0 to max_order and return the AIC and BIC of each."""
    rows = []
    for ar_order in range(max_order + 1):
        for ma_order in range(max_order + 1):
            fitted = ARIMA(np.asarray(values), order=(ar_order, differences, ma_order)).fit()
            rows.append({"AR order": ar_order, "MA order": ma_order, "AIC": fitted.aic, "BIC": fitted.bic})
    return pd.DataFrame(rows)


planted_orders = order_table(ar_two)
display(planted_orders.pivot(index="AR order", columns="MA order", values="BIC").round(1))
display(pd.DataFrame({"lowest BIC": planted_orders.loc[planted_orders["BIC"].idxmin(), ["AR order", "MA order"]],
                      "lowest AIC": planted_orders.loc[planted_orders["AIC"].idxmin(), ["AR order", "MA order"]]}).astype(int))
```

**The code, line by line.**

- The two loops go through AR orders 0, 1, 2 and MA orders 0, 1, 2. Each fit stores its `aic` and `bic`.
- `np.asarray(values)` turns whatever was passed in into a plain array, so the function accepts a Series with any index.
- `.pivot(index="AR order", columns="MA order", values="BIC")` rearranges the nine rows into a grid.
- `idxmin()` gives the row with the lowest score.

**How to read the output.**

- The lowest BIC in the grid is 8575.2, at AR order 2 and MA order 0: the planted model. The AIC chooses the same one.
- The neighbours with one extra weight are close: 8583.2 for ARMA(2, 1) and 8584.8 for ARMA(1, 2). They fit as well, but they pay for one more number.
- Models that are too small are far away: 8822.1 for the AR(1) and 11047.3 for white noise.

```python
too_small = ARIMA(ar_two, order=(1, 0, 0)).fit()            # one lag short of the planted model
residual_checks = {}
figure, charts = plt.subplots(1, 2, figsize=(11, 2.8))
for chart, (label, fitted) in zip(charts, {"AR(1): one lag short": too_small, "AR(2): the planted order": fitted_ar_two}.items()):
    plot_acf(fitted.resid, lags=20, zero=False, bartlett_confint=False, auto_ylims=True, ax=chart, title=f"residuals of {label}")
    chart.set_xlabel("lag")
    ljung_box = st.ljung_box_test(fitted.resid)
    residual_checks[label] = {"Ljung-Box statistic": ljung_box["stat"], "p-value": ljung_box["p_value"],
                              "residual standard deviation": fitted.resid.std()}
plt.tight_layout()
display(pd.DataFrame(residual_checks).T.round(4))
```

**The code, line by line.**

- `too_small` is an AR(1) fitted to the AR(2) series, one lag short on purpose.
- `fitted.resid` holds the residuals of a fit.
- `st.ljung_box_test(fitted.resid)` is the library's Ljung-Box test. It returns a dictionary with the statistic, the p-value and a verdict.

**How to read the output.**

- **AR(1), one lag short.** The residual ACF has clear bars outside the band at the first lags. Ljung-Box gives a statistic of 289.2 and a p-value that prints as 0.000. The model left memory behind.
- **AR(2), the planted order.** The residual bars are inside the band apart from what luck gives. Ljung-Box gives 35.2 with a p-value of 0.199, so there is no evidence of memory left.
- The residual standard deviation is 1.0489 for the AR(1) and 1.0054 for the AR(2). The gap is small in size, and the test still finds it without difficulty on 3,000 rows.

**What to look for.** The order is chosen in two steps that must agree: the lowest BIC among small models, and residuals that pass. If the lowest-BIC model fails the residual check, try the next model up.

**Common mistakes.**

- **Choosing by the fit alone.** The largest model always wins that comparison.
- **Searching a large grid.** Nine models are nine chances for a spurious winner, so keep the orders at 2 or below unless the charts give a reason.
- **Skipping the residual check.** A low BIC says the model is the best of those tried, but it does not say the model is adequate.

## 10. Data with nothing in it

**The problem.** Sections 8 and 9 checked the tools on a planted answer. The second check is data with no memory at all, because a tool that finds structure there will find it everywhere.

**Prerequisites.** Sections 2 and 9. Lecture 02c, section 5 (multiple testing).

The cell makes 20 white-noise series of 500 rows each. For every series it fits AR models of order 0 to 3 and records the order each score chooses, and how many of the first 20 ACF bars are outside the band.

```python
choices = []
for seed in range(20):
    noise = np.random.default_rng(100 + seed).normal(size=500)                  # 500 rows with no memory at all
    fits = [ARIMA(noise, order=(ar_order, 0, 0)).fit() for ar_order in range(4)]    # AR orders 0, 1, 2 and 3
    noise_bars = acf(noise, nlags=20)[1:]
    choices.append({
        "AR order with the lowest AIC": int(np.argmin([fitted.aic for fitted in fits])),
        "AR order with the lowest BIC": int(np.argmin([fitted.bic for fitted in fits])),
        "ACF bars outside the band, of 20": int((np.abs(noise_bars) > 1.96 / np.sqrt(500)).sum()),
    })
choices = pd.DataFrame(choices)
display(pd.DataFrame({column: choices[column].value_counts() for column in choices.columns}).fillna(0).astype(int).rename_axis("value"))
print("series out of 20 where the AIC chooses an order above 0:", (choices["AR order with the lowest AIC"] > 0).sum())
print("series out of 20 where the BIC chooses an order above 0:", (choices["AR order with the lowest BIC"] > 0).sum())
print("series out of 20 with at least one ACF bar outside the band:", (choices["ACF bars outside the band, of 20"] > 0).sum())
```

**How to read the output.**

- **AIC.** It chooses order 0 on 16 of the 20 series and a model with 1, 2 or 3 weights on the other 4. On a fifth of pure noise series the AIC reports an AR model.
- **BIC.** It chooses order 0 on all 20.
- **ACF bars.** 9 of the 20 series have at least one of 20 bars outside the band, and one series has 3. With 20 bars and a 5% chance each, about 1 bar per series is the average.

**What to look for.** On a series of a few hundred rows, one or two bars outside the band and an AIC that prefers a small AR model are what noise looks like. Evidence of memory is a Ljung-Box rejection, a BIC that prefers the model, and a weight whose interval is clear of 0, together.

**Common mistake.** Running the order search on many assets and keeping those where a model was chosen. That is the multiple-testing trap of lecture 02c, section 5, with a model fit in place of a test.

## 11. Forecasts, and what they are worth

**The problem.** A fitted model gives a forecast for the next row and for every row after it. A trader needs to know two things about it: what it converges to, and how much of the actual move it explains.

**Prerequisites.** Section 8.

**How the forecast is built.** For one row ahead the model equation is used with the unknown new shock replaced by its average, 0. For two rows ahead the one-row forecast is fed back in as if it were data, and so on, which has two consequences:

- For a stationary model the forecast moves from the last values towards the level $\mu$, and reaches it after enough rows. Far ahead the model has no information beyond the level.
- The **forecast interval**, the range that should contain the value 95% of the time, widens with the horizon. For a stationary model it stops widening at $\pm 1.96$ standard deviations of the series itself. For a random walk it never stops: its width grows with the square root of the number of rows ahead.

**How much the forecast explains.** The share of the variance of the next value that a one-row forecast accounts for is

$$
1 - \frac{\sigma^2}{\text{variance of the series}}
$$

where $\sigma^2$ is the shock variance. For an AR(1) this share is $\phi_1^2$, the square of the lag-1 autocorrelation. By hand: a series of returns with a lag-1 autocorrelation of 0.05 has a forecast that explains $0.05^2 = 0.0025$ of the variance of the next return, a quarter of one percent.

```python
horizon = 20
ar_forecast = fitted_ar_two.get_forecast(steps=horizon)
ar_path = ar_forecast.predicted_mean                          # the forecast for each of the next 20 rows
ar_interval = ar_forecast.conf_int()                          # the 95% interval around each forecast

walk_fit = ARIMA(random_walk, order=(0, 1, 0)).fit()          # a random walk: difference once, nothing else
walk_forecast = walk_fit.get_forecast(steps=horizon)
walk_path, walk_interval = walk_forecast.predicted_mean, walk_forecast.conf_int()

figure, charts = plt.subplots(1, 2, figsize=(12, 3.2))
for chart, series, path, interval, title in [(charts[0], ar_two, ar_path, ar_interval, "AR(2): the forecast returns to the mean"),
                                             (charts[1], random_walk, walk_path, walk_interval, "random walk: the forecast is flat")]:
    series.iloc[-60:].plot(ax=chart, label="last 60 rows")
    path.plot(ax=chart, label="forecast")
    chart.fill_between(interval.index, interval.iloc[:, 0], interval.iloc[:, 1], alpha=0.25, label="95% interval")
    chart.set_title(title); chart.set_xlabel("row"); chart.legend(loc="upper left")
plt.tight_layout()

steps_shown = [1, 2, 5, 20]
forecast_table = pd.DataFrame({
    "AR(2) forecast": ar_path.iloc[[step - 1 for step in steps_shown]].to_numpy(),
    "AR(2) interval width": (ar_interval.iloc[:, 1] - ar_interval.iloc[:, 0]).iloc[[step - 1 for step in steps_shown]].to_numpy(),
    "random walk forecast": walk_path.iloc[[step - 1 for step in steps_shown]].to_numpy(),
    "random walk interval width": (walk_interval.iloc[:, 1] - walk_interval.iloc[:, 0]).iloc[[step - 1 for step in steps_shown]].to_numpy(),
}, index=pd.Index(steps_shown, name="rows ahead"))
display(forecast_table.round(3))
print("last two values of the AR(2) series:", ar_two.iloc[-2:].round(3).tolist(), "| its mean:", round(fitted_ar_two.params["const"], 3),
      "| its standard deviation:", round(ar_two.std(), 3))
print("last value of the random walk:", round(random_walk.iloc[-1], 3))
print("share of the variance of the next value that the AR(2) forecast explains:",
      round(1 - fitted_ar_two.params["sigma2"] / ar_two.var(), 3))
```

**The code, line by line.**

- `fitted_ar_two.get_forecast(steps=20)` forecasts the next 20 rows. `.predicted_mean` is the forecast for each row and `.conf_int()` is the 95% interval, lower end in the first column and upper end in the second.
- `ARIMA(random_walk, order=(0, 1, 0))` is the random walk model: difference once, no weights.
- `chart.fill_between(...)` shades the region between the lower and upper ends of the interval.

**How to read the output.**

- **AR(2).** The last two values are 2.585 and 2.185, well above the fitted level of 0.105. The forecast starts at 1.891, is 1.048 after 5 rows and 0.191 after 20, so it returns to the level. The interval is 3.939 wide at one row and 5.961 wide at 20 rows. That is close to $2 \times 1.96 \times 1.522 = 5.97$, the width for a value drawn from the series with no knowledge of its recent past.
- **Random walk.** The forecast is the last value, $-7.069$, at every horizon. The interval is 3.903 wide at one row and 17.456 at 20 rows: $3.903 \times \sqrt{20} = 17.455$.
- The AR(2) forecast explains 0.564 of the variance of the next value, which is high because the series was built with strong memory.

**What to look for.** Compare the forecast move with the interval. One row ahead the AR(2) forecasts a move from 2.185 to 1.891, which is 0.29, inside an interval 3.9 wide. Even with 56% of the variance explained, a single forecast is far from certain. With the autocorrelations found in real returns the explained share is below 1%.

**Common mistakes.**

- **Reading a forecast without its interval.**
- **Forecasting a price many rows ahead with $d = 1$ and no MA or AR terms.** The answer is the last price.
- **Trusting the interval on fat-tailed data.** It assumes normal shocks, which lecture 02c, section 4, tests.
- **Judging the forecast on the rows it was fitted on.** Fit on a training period and score on later rows (lecture 07).

## 12. Real data

**The problem.** The tools have passed on a planted answer and on noise, so this section turns to three real series, chosen because they give three different answers.

**Prerequisites.** Sections 1 to 11. Lecture 01 for the order book, lecture 03 for the hedge ratio.

### 12.1 Daily returns of a stock

The series is the daily log return of `AENO` from the Algothon sample, 499 rows. Returns are in percent, as section 8 advised.

```python
panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv")
daily_returns = 100 * np.log(panel["AENO"]).diff().dropna()    # log price differenced once, times 100: daily log returns in percent
memory_charts(daily_returns, "AENO daily log returns")

returns_bars = acf(daily_returns, nlags=20)[1:]
returns_band = 1.96 / np.sqrt(len(daily_returns))
returns_orders = order_table(daily_returns)
display(pd.DataFrame({"value": [
    len(daily_returns), returns_band, int((np.abs(returns_bars) > returns_band).sum()), np.abs(returns_bars).max(),
    st.ljung_box_test(daily_returns)["p_value"],
    str(tuple(returns_orders.loc[returns_orders["BIC"].idxmin(), ["AR order", "MA order"]].astype(int))),
    str(tuple(returns_orders.loc[returns_orders["AIC"].idxmin(), ["AR order", "MA order"]].astype(int))),
]}, index=["rows", "band", "ACF bars outside the band, of 20", "largest ACF bar", "Ljung-Box p-value",
           "(AR order, MA order) with the lowest BIC", "(AR order, MA order) with the lowest AIC"]))
```

**How to read the output.**

- The band is 0.0877 for 499 rows. Three of the 20 ACF bars are outside it, and the largest is 0.0961, just beyond the band. Luck alone gives one bar in 20 on average.
- The Ljung-Box p-value is 0.0517. At the 5% level it does not reject "no autocorrelation".
- The BIC and the AIC both choose (0, 0), which means no model with weights beats white noise around a level.

**What it means.** There is no usable memory in these daily returns. Three bars slightly outside the band with a p-value of 0.05 is a borderline picture, and section 10 showed that noise produces pictures like it. This is the usual result for daily returns of a single asset, and it is a finding: there is nothing here for an ARIMA to forecast.

### 12.2 Tick-by-tick changes of a mid price

The series is the mid price of `CROISSANTS` on the Prosperity sample day, 2,000 ticks. A mid price is not stationary, so the model uses $d = 1$.

```python
book = data.load_order_book(data.SAMPLE_DIR / "prosperity_basket_day.csv", "CROISSANTS")
mid = orderbook.mid_price(book)
mid_changes = mid.diff().dropna()
memory_charts(mid_changes, "CROISSANTS mid changes", lags=12)

mid_orders = order_table(mid, differences=1)                               # difference once inside the model
display(mid_orders.pivot(index="AR order", columns="MA order", values="BIC").round(1))

fitted_mid = ARIMA(mid.to_numpy(), order=(0, 1, 1)).fit()                   # changes with one MA weight
ma_weight = fitted_mid.params[0]
shock_std = np.sqrt(fitted_mid.params[1])
display(pd.DataFrame({"value": [
    acf(mid_changes, nlags=1)[1], 1.96 / np.sqrt(len(mid_changes)), ma_weight, shock_std,
    abs(ma_weight) * shock_std, orderbook.spread(book).mean() / 2,
]}, index=["ACF of the changes at lag 1", "band", "fitted MA weight", "standard deviation of a shock",
           "typical size of the predicted next change", "average half spread"]).round(4))
```

**The code, line by line.**

- `orderbook.mid_price(book)` turns the order book into one price per tick (lecture 01, section 2).
- `order_table(mid, differences=1)` fits the nine small models to the mid with one difference taken inside the model.
- `ARIMA(mid.to_numpy(), order=(0, 1, 1))` is an MA(1) on the changes. With a numpy array as input, `params` is an array: the MA weight first, the shock variance second.
- The forecast of the next change from an MA(1) is the MA weight times the latest shock. Its typical size is the size of the weight times the standard deviation of a shock.

**How to read the output.**

- The ACF of the changes has one clear bar: $-0.1688$ at lag 1, against a band of 0.0438. The PACF shrinks over the first lags with the same sign. This is the picture of section 5: an MA(1) with a negative weight.
- The BIC grid agrees. The lowest value is 820.1 for AR order 0 and MA order 1. The AR(1) is at 826.1 and white noise at 876.3.
- The fitted MA weight is $-0.1865$ and the standard deviation of a shock is 0.2959.
- The typical size of the predicted next change is 0.0552. The average half spread is 0.6112.

**What it means.** The memory is real, because the bar at lag 1 is nearly four times the band, but it is not tradable by crossing the spread. The model predicts a move of about 0.06, and acting on it costs about 0.61, about 11 times as much. This is the quote moving by a tick and moving back, the recording effect of section 5.

### 12.3 The level of a spread

The series is the spread of the `AENO` and `NWIG` pair, the one pair that the screen of lecture 02c, section 6, kept. It is used in levels, with $d = 0$.

```python
hedge_ratio = signals.ols_hedge_ratio(panel["AENO"], panel["NWIG"])        # units of NWIG per 1 AENO, lecture 03
pair_spread = panel["AENO"] - hedge_ratio * panel["NWIG"]
memory_charts(pair_spread, "AENO / NWIG spread")

fitted_spread = ARIMA(pair_spread, order=(1, 0, 0)).fit()
ou_fit = fit_ou(pair_spread)                                               # lecture 04's fit of the same model
display(pd.DataFrame({
    "ARIMA(1, 0, 0)": [fitted_spread.params["ar.L1"], fitted_spread.params["const"], np.sqrt(fitted_spread.params["sigma2"])],
    "fit_ou": [ou_fit["persistence"], ou_fit["mean"], ou_fit["sigma"]],
}, index=["weight on the last value", "level", "standard deviation of a shock"]).round(4))

spread_orders = order_table(pair_spread)
display(spread_orders.pivot(index="AR order", columns="MA order", values="BIC").round(1))
print("hedge ratio:", round(hedge_ratio, 4), "| band:", round(1.96 / np.sqrt(len(pair_spread)), 3),
      "| PACF at lags 1 to 3:", pacf(pair_spread, nlags=3, method="ywm")[1:].round(3),
      "| Ljung-Box p-value of the AR(1) residuals:", round(st.ljung_box_test(fitted_spread.resid)["p_value"], 4))
```

**The code, line by line.**

- `signals.ols_hedge_ratio(panel["AENO"], panel["NWIG"])` is the hedge ratio of lecture 03, section 2: the units of `NWIG` per 1 unit of `AENO`, estimated by least squares.
- `fit_ou(pair_spread)` is lecture 04's fit. Its `persistence` is the AR(1) weight, its `mean` is the level and its `sigma` is the standard deviation of a shock.

**How to read the output.**

- **The charts.** The ACF tails off from 0.82. The PACF has one large bar, 0.821 at lag 1. At lag 2 it is 0.117, just outside the band of 0.088, and at lag 3 it is $-0.049$, inside.
- **The two fits.** The ARIMA(1, 0, 0) gives a weight of 0.8214, a level of 3.1637 and a shock standard deviation of 2.3040. `fit_ou` gives 0.8209, 3.0698 and 2.3079. They are the same model fitted by two methods. A weight of 0.82 is a half-life of $\ln 0.5 / \ln 0.8214 = 3.5$ days.
- **The BIC grid.** Three models are within 0.6 of each other: 2273.0 for the AR(2), 2273.3 for the AR(1) and 2273.6 for the ARMA(1, 1). A difference that small does not separate them.
- **The residuals of the AR(1).** The Ljung-Box p-value is 0.0848, which does not reject at 5%.

**What it means.** One past value carries nearly all of the memory of this spread. There is a hint of a second lag, in one PACF bar and a BIC that is level between the two models, and it is too weak to act on. The AR(1), which is the OU model, is an adequate description of this spread. This is a check to run before trusting an OU fit on any spread.

**What it does not mean.** The hedge ratio of 0.9048 was estimated on all 500 rows, and lecture 02c, section 6, found that it differs between the two halves of the sample. The charts describe the spread inside the sample it was built on, so they are not evidence that trading it pays.

## 13. Two series: does one move first? The Granger causality test

**The problem.** Sections 1 to 12 related one series to its own past. With two series there is a second question: does the past of one help predict the other? If asset X tends to move one row before asset Y, the last move of X says something about the next move of Y. This is a **lead-lag relationship**. The series that moves first is called the **driver** in this section, and the series that follows is the **target**.

**Prerequisites.** Section 3 (a regression weight with the other lags included), section 4 (the AR model) and section 5 (a price recorded with an error). Lecture 05, section 2, for the basket of section 13.4.

### 13.1 The idea on eight made-up rows

The example uses two made-up series of changes, 8 rows each.

- The **driver** is a list of made-up whole numbers.
- The **target** is built from the driver: each target value is 0.5 times the driver's value one row earlier, plus a made-up error of $-0.5$, 0 or 0.5. The 0.5 is given. It is the lead planted in this example, and section 13.2 estimates such a weight from data. Row 0 has no earlier row, so its target is empty (`NaN`).

The measure is the **cross-correlation at lag $k$**: the correlation between one series and the other series $k$ rows earlier.

**Nearest related concept:** the autocorrelation of section 1. The similarity: both pair each row with a row $k$ earlier and measure whether the two move together. The difference: an autocorrelation pairs a series with itself, so there is one number per lag. A cross-correlation pairs two series, so "the target with the earlier driver" and "the driver with the earlier target" are two different numbers. Comparing those two numbers is what shows a direction.

```python
def cross_correlation(first, second, lag):
    """Correlation of `first` with the values of `second` from `lag` rows earlier."""
    return first.corr(second.shift(lag))                   # shift(lag) moves `second` down, so each row holds its earlier value


lead_example = pd.DataFrame({
    "driver": [1.0, 4.0, -1.0, -2.0, -4.0, 3.0, 0.0, 4.0],
    "made-up error": [0.5, 0.5, 0.5, -0.5, 0.5, 0.0, -0.5, 0.5],
})
lead_example["driver one row earlier"] = lead_example["driver"].shift(1)
lead_example["target"] = 0.5 * lead_example["driver one row earlier"] + lead_example["made-up error"]
display(lead_example[["driver", "driver one row earlier", "made-up error", "target"]])

display(pd.DataFrame({"correlation": [
    cross_correlation(lead_example["target"], lead_example["driver"], 0),
    cross_correlation(lead_example["target"], lead_example["driver"], 1),
    cross_correlation(lead_example["driver"], lead_example["target"], 1),
]}, index=["target with the driver in the same row", "target with the driver one row earlier",
           "driver with the target one row earlier"]).round(3))

figure, charts = plt.subplots(1, 3, figsize=(12, 3))
lead_example[["driver", "target"]].plot(ax=charts[0], marker="o", title="The two series, row by row")
charts[0].set_xlabel("row")
charts[1].scatter(lead_example["driver one row earlier"], lead_example["target"])
charts[1].set(title="Target against the driver one row earlier", xlabel="driver one row earlier", ylabel="target")
charts[2].scatter(lead_example["target"].shift(1), lead_example["driver"])
charts[2].set(title="Driver against the target one row earlier", xlabel="target one row earlier", ylabel="driver")
plt.tight_layout()
```

**The code, line by line.**

- `cross_correlation(first, second, lag)` moves `second` down by `lag` rows with `shift`, so each row holds the earlier value, and takes the correlation of the two columns. pandas leaves out the rows where one of the two is empty.
- `lead_example["driver"].shift(1)` is the driver one row earlier.
- `0.5 * lead_example["driver one row earlier"] + lead_example["made-up error"]` builds the target.

**How to read the output.**

- **The table.** In row 2 the driver one row earlier is 4, so the target is $0.5 \times 4 + 0.5 = 2.5$. Every target value is made the same way.
- **The three correlations.** The target with the driver in the same row: 0.023. The target with the driver one row earlier: 0.948. The driver with the target one row earlier: 0.020.
- **The charts.** In the left chart the orange line repeats the shape of the blue line one row later, at half the height. In the middle chart the dots lie close to a line. In the right chart they do not.

**What it means.** The driver's last value predicts the target's next value closely, and the target's last value does not predict the driver's next one. The lead runs one way.

**What to look for.** Two series can have a same-row correlation near 0 and still be strongly related one row apart. A correlation table of returns, which is a same-row measure, does not show a lead.

### 13.2 The test: two regressions

**The problem.** A cross-correlation leaves out what the target's own past already says about its next value. Section 13.3 shows a pair where the cross-correlation is large and the driver adds nothing, and a pair where it is small and the driver adds a lot. A test of a lead has to ask what the driver adds once the target's own past is already used.

The **Granger causality test** fits two regressions of the target and compares their errors.

Without the driver:

$$
y_t = c + a_1 y_{t-1} + \dots + a_p y_{t-p} + e_t
$$

With the driver:

$$
y_t = c + a_1 y_{t-1} + \dots + a_p y_{t-p} + b_1 x_{t-1} + \dots + b_p x_{t-p} + u_t
$$

| Symbol | Name | What it is |
|---|---|---|
| $y_t$ | target | the series to predict, at row $t$ |
| $x_t$ | driver | the series that might move first, at row $t$ |
| $p$ | lags | how many earlier rows of each series are used. It is the argument `lags` of the function |
| $c$ | constant | the intercept of the regression |
| $a_i$ | own weight | the weight on the target $i$ rows earlier |
| $b_i$ | driver weight | the weight on the driver $i$ rows earlier |
| $e_t$, $u_t$ | errors | what each regression leaves unexplained at row $t$ |

The first regression is the AR($p$) of section 4 with a constant, fitted by least squares. The second adds the driver's last $p$ values. The **null hypothesis** is that every driver weight $b_i$ is 0, which means the driver's past adds nothing.

**The statistic.** Let $S_0$ be the sum of squared errors of the regression without the driver and $S_1$ the sum with it. Let $n$ be the number of rows the regressions use. The larger regression fits $2p + 1$ numbers, so it has $n - 2p - 1$ rows to spare.

$$
F = \frac{(S_0 - S_1)/p}{S_1/(n - 2p - 1)}
$$

The top is the error removed per added weight, and the bottom is the error left per spare row. Adding any $p$ columns removes some error, even columns of noise, and under the null hypothesis $F$ is near 1. The p-value is the probability of an $F$ at least this large under the null hypothesis. It is read from the **F distribution**, the distribution of a ratio of this form when the added weights are all 0.

**The size of the effect.** The p-value says whether the driver's past adds anything. How much it adds is the **extra share of variance explained**:

$$
\frac{S_0 - S_1}{\text{sum of squared deviations of } y_t \text{ from its mean}}
$$

It is the $R^2$ of the second regression minus the $R^2$ of the first, where $R^2$ is the share of the target's variance a regression explains.

**Nearest related concept:** the PACF of section 3. The similarity: both ask what one more lagged input adds when the other lags are already in the regression. The difference: the PACF adds an earlier value of the same series and reports its weight. The Granger test adds earlier values of a second series and tests all $p$ of them with one statistic.

**The name.** The test is named after the economist Clive Granger. "Causality" in the name means only "helps predict". Section 13.3 shows a pair where the test rejects and neither series acts on the other.

**The check.** The cell plants a lead and runs the test by hand and with the library function. The driver is 1,000 rows of white noise. The target is its own white noise plus 0.3 times the driver one row earlier. The 0.3 is the planted weight, chosen so that the lead is clear and still small next to the noise.

```python
lead_generator = np.random.default_rng(17)
driver_series = pd.Series(lead_generator.normal(size=1000))
# The planted lead: each target value is its own noise plus 0.3 times the driver one row earlier.
target_series = pd.Series(lead_generator.normal(size=1000)) + 0.3 * driver_series.shift(1, fill_value=0)

regression_rows = pd.DataFrame({
    "target": target_series,
    "target one row earlier": target_series.shift(1),
    "driver one row earlier": driver_series.shift(1),
}).dropna()                                                # the first row has no earlier row, so it is dropped
constant = np.ones(len(regression_rows))                   # a column of ones gives the regression its level


def fit_by_least_squares(columns):
    """Fit the target on the given columns. Return the weights and the errors, one per row."""
    inputs = np.column_stack(columns)
    weights = np.linalg.lstsq(inputs, regression_rows["target"], rcond=None)[0]
    return weights, regression_rows["target"] - inputs @ weights


weights_without, errors_without = fit_by_least_squares([constant, regression_rows["target one row earlier"]])
weights_with, errors_with = fit_by_least_squares(
    [constant, regression_rows["target one row earlier"], regression_rows["driver one row earlier"]])

squares_without, squares_with = (errors_without ** 2).sum(), (errors_with ** 2).sum()
spare_rows = len(regression_rows) - 3                      # rows minus the 3 fitted numbers of the larger regression
f_by_hand = (squares_without - squares_with) / (squares_with / spare_rows)
total_squares = ((regression_rows["target"] - regression_rows["target"].mean()) ** 2).sum()
from_library = st.granger_causality_test(target_series, driver_series, lags=1)

by_hand_table = pd.DataFrame({
    "by hand": [squares_without, squares_with, weights_with[2], f_by_hand, f_distribution.sf(f_by_hand, 1, spare_rows),
                (squares_without - squares_with) / total_squares],
    "granger_causality_test": [np.nan, np.nan, np.nan, from_library["stat"], from_library["p_value"], from_library["extra_r_squared"]],
}, index=["sum of squared errors without the driver", "sum of squared errors with the driver",
          "fitted weight on the driver one row earlier", "F statistic", "p-value", "extra share of variance explained"])
# Show 4 significant digits, and an empty cell where the function does not report the number.
display(by_hand_table.map(lambda value: "" if pd.isna(value) else f"{value:.4g}"))
print(from_library["verdict"])
print("other direction:", st.granger_causality_test(driver_series, target_series)["verdict"])

figure, chart = plt.subplots(figsize=(6, 3.2))
chart.scatter(regression_rows["driver one row earlier"], errors_without, s=6, alpha=0.5)
slope, level = np.polyfit(regression_rows["driver one row earlier"], errors_without, deg=1)    # the straight line through the dots
chart.plot([-3, 3], [level - 3 * slope, level + 3 * slope], color="black", label=f"fitted line, slope {slope:.3f}")
chart.set(title="Errors of the regression without the driver", xlabel="driver one row earlier", ylabel="error")
chart.legend()
plt.tight_layout()
```

**The code, line by line.**

- `regression_rows` holds one row per usable row: the target, the target one row earlier and the driver one row earlier. `dropna()` removes row 0, which has no earlier row. That leaves 999 rows.
- `fit_by_least_squares(columns)` stacks the columns side by side, finds the weights with `np.linalg.lstsq`, and returns the weights and the error of each row.
- `spare_rows = len(regression_rows) - 3` is $n - 2p - 1$ with $n = 999$ and $p = 1$: 996.
- `f_distribution.sf(f_by_hand, 1, spare_rows)` is the probability that an F with 1 and 996 degrees of freedom is larger than the one computed. `sf` stands for survival function, the probability of a larger value.
- `st.granger_causality_test(target_series, driver_series, lags=1)` does all of it in one call. The target goes first and the driver second.

**How to read the output.**

- The sum of squared errors falls from 1137 to 1044 when the driver's last value is added.
- The fitted weight on the driver one row earlier is 0.3049. The planted weight is 0.3.
- $F = (1137.3 - 1044.1) / (1044.1 / 996) = 88.88$, by hand and from the function. The p-value is $2.8 \times 10^{-20}$.
- The extra share of variance explained is 0.0818. The planted share is $0.3^2 / (1 + 0.3^2) = 0.083$: the driver's part has variance 0.09 and the target's own noise has variance 1.
- In the other direction the p-value is 0.617. The target's past does not help predict the driver.
- **The chart.** Each dot is one row: the error of the regression without the driver, against the driver one row earlier. The dots slope upward, and the fitted line has a slope of 0.305. What the first regression could not explain is partly explained by the driver's last value.

**What to look for.** Read three numbers together: the p-value in one direction, the p-value in the other, and the extra share of variance. A lead has a small p-value in one direction only. The share tells you whether it is large enough to matter.

### 13.3 Data with no lead, and ways to be misled

**The problem.** A test is only useful if it does not reject when there is nothing, and if you know which situations produce a rejection without a lead. The cell simulates eight kinds of pair, 400 pairs of 500 rows for each kind, and counts how often the test rejects at the 5% level with 1 lag. It also reports the average size of the cross-correlation at lag 1, for comparison.

```python
def make_pair(kind, seed, n_rows=500):
    """One simulated (target, driver) pair of the named kind."""
    generator = np.random.default_rng(seed)
    noise_one, noise_two, noise_three = (pd.Series(values) for values in generator.normal(size=(3, n_rows)))
    if kind == "the driver leads by one row":
        return noise_one + 0.3 * noise_two.shift(1, fill_value=0), noise_two
    if kind == "the same pairs, tested in the other direction":
        return noise_two, noise_one + 0.3 * noise_two.shift(1, fill_value=0)
    if kind == "two unrelated series":
        return noise_one, noise_two
    if kind == "both move in the same row, neither first":
        return noise_three + noise_one, noise_three + noise_two
    if kind == "same-row link, and the target has its own memory":
        target = noise_one.to_numpy().copy()
        for row in range(1, n_rows):
            target[row] += 0.7 * target[row - 1]            # an AR(1) with weight 0.7 built from the shocks noise_one
        return pd.Series(target), noise_one + noise_two     # the driver shares each shock in the same row
    if kind == "same-row link, and the target is recorded with an error":
        # The recording error enters one change with one sign and the next change with the other (section 5).
        return noise_three + noise_one.diff().fillna(0), noise_three + noise_two
    if kind == "a third series moves both, the target one row later":
        return noise_three.shift(1, fill_value=0) + noise_one, noise_three + noise_two
    if kind == "two unrelated prices, tested in levels":
        return noise_one.cumsum(), noise_two.cumsum()


kinds = ["the driver leads by one row", "the same pairs, tested in the other direction", "two unrelated series",
         "both move in the same row, neither first", "same-row link, and the target has its own memory",
         "same-row link, and the target is recorded with an error",
         "a third series moves both, the target one row later", "two unrelated prices, tested in levels"]
misled_rows = []
for kind in kinds:
    pairs = [make_pair(kind, seed) for seed in range(400)]
    misled_rows.append({
        "pair": kind,
        "average size of the cross-correlation at lag 1": np.mean([abs(cross_correlation(target, driver, 1)) for target, driver in pairs]),
        "share of 400 pairs where the test rejects": np.mean([st.granger_causality_test(target, driver)["rejects_null"] for target, driver in pairs]),
    })
misled_table = pd.DataFrame(misled_rows).set_index("pair")
display(misled_table.round(3))

figure, chart = plt.subplots(figsize=(9, 3.6))
misled_table["share of 400 pairs where the test rejects"].iloc[::-1].plot.barh(ax=chart)
chart.axvline(0.05, color="black", linestyle="--")       # 5%: the share expected when the driver's past adds nothing
chart.set(title="Dashed line: 5%, the share expected when the driver's past adds nothing",
          xlabel="share of 400 pairs where the test rejects", ylabel="")
plt.tight_layout()
```

**The code, line by line.**

- `make_pair(kind, seed)` draws three independent white-noise series and combines them into a target and a driver according to `kind`.
- `noise_two.shift(1, fill_value=0)` is the driver one row earlier, with 0 in the first row.
- `noise_three + noise_one.diff().fillna(0)` is a change that contains a recording error: the error `noise_one` enters this row with a plus sign and leaves in the next row with a minus sign, as in section 5.
- `noise_one.cumsum()` adds the noise up into a random walk, which is a price level.

**How to read the output.** With 400 pairs, a test that rejects 5% of the time by luck gives a share between about 0.03 and 0.07.

| pair | cross-correlation at lag 1 | test rejects | what it shows |
|---|---|---|---|
| the driver leads by one row | 0.288 | 1.000 | The planted lead is found every time |
| the same pairs, other direction | 0.036 | 0.050 | The lead is not reported backwards |
| two unrelated series | 0.036 | 0.048 | With nothing there, the test rejects at its 5% rate |
| both move in the same row, neither first | 0.032 | 0.032 | A same-row link is not a lead, and the test does not report one |
| same-row link, and the target has its own memory | 0.355 | 0.060 | A large cross-correlation with no lead |
| same-row link, and the target is recorded with an error | 0.034 | 0.955 | A rejection with no lead |
| a third series moves both, the target one row later | 0.502 | 1.000 | A rejection with no cause |
| two unrelated prices, tested in levels | 0.423 | 0.188 | The test is not valid on prices |

**The four rows that mislead.**

- **The target has its own memory.** The target is an AR(1) with weight 0.7, and the driver shares each of its shocks in the same row. The driver one row earlier is correlated with the target's next value, at 0.355 on average, only because the target's last value carries over into its next one. With the target's own last value in the regression, the driver adds nothing, and the test rejects at 6%. This is the reason the target's own lags are in both regressions.
- **The target is recorded with an error.** Neither series moves first. Part of the target's last change is a recording error, and that part reverses in the next change. The target's own last change cannot say how much of it was error. The driver moved in the same row without that error, so it shows how much of the target's last change was a true move. That improves the prediction of the reversal, and the test rejects 95.5% of the time. Mid prices and last-traded prices are recorded this way (section 12.2), so on tick data a rejection is expected even with no lead.
- **A third series moves both.** The driver does not act on the target. Both follow a third series, and the target follows it one row later. The test rejects every time, and correctly, because the driver's past does help predict the target. The prediction lasts only while the delay of the third series lasts.
- **Prices in levels.** Two unrelated random walks are rejected 18.8% of the time instead of 5%. Run the test on changes or returns, never on prices. This is the same problem as the regression of one price on another in lecture 02b.

### 13.4 Real data: a basket and its contents

**The problem.** `PICNIC_BASKET1` holds 6 `CROISSANTS`, 3 `JAMS` and 1 `DJEMBES` (lecture 05, section 2). The basket and its contents are priced by the same information, so a trader would like to know whether one of the two prices moves first. The series are the tick-by-tick changes of the basket's mid price and of the value of its contents at mid prices, 1,999 changes on the Prosperity sample day.

```python
recipe = {"CROISSANTS": 6, "JAMS": 3, "DJEMBES": 1}       # units of each product inside one PICNIC_BASKET1 (lecture 05)
books = {product: data.load_order_book(data.SAMPLE_DIR / "prosperity_basket_day.csv", product)
         for product in ["PICNIC_BASKET1", *recipe]}
mids = pd.DataFrame({product: orderbook.mid_price(product_book) for product, product_book in books.items()})
half_spreads = pd.Series({product: orderbook.spread(product_book).mean() / 2 for product, product_book in books.items()})

levels = pd.DataFrame({"basket": mids["PICNIC_BASKET1"],
                       "contents": sum(units * mids[product] for product, units in recipe.items())})
changes = levels.diff().dropna()                           # tick-by-tick changes: the test is run on these, not on the levels
cost_to_cross = {"basket": half_spreads["PICNIC_BASKET1"],
                 "contents": sum(units * half_spreads[product] for product, units in recipe.items())}

real_rows = []
for target_name, driver_name in [("contents", "basket"), ("basket", "contents")]:
    result = st.granger_causality_test(changes[target_name], changes[driver_name], lags=1)
    real_rows.append({
        "question": f"does the {driver_name} help predict the {target_name}?",
        "F statistic": result["stat"], "p-value": result["p_value"], "extra share of variance explained": result["extra_r_squared"],
        "typical size of the predicted part": np.sqrt(result["extra_r_squared"]) * changes[target_name].std(),
        "half spread of the target": cost_to_cross[target_name],
    })
display(pd.DataFrame(real_rows).set_index("question").round(4))

lags = list(range(-5, 6))
correlations = [cross_correlation(changes["contents"], changes["basket"], lag) for lag in lags]
figure, chart = plt.subplots(figsize=(8, 3))
chart.bar(lags, correlations)
chart.axhspan(-1.96 / np.sqrt(len(changes)), 1.96 / np.sqrt(len(changes)), color="grey", alpha=0.3)
chart.set(title="Contents changes against basket changes from earlier rows",
          xlabel="lag (positive: the basket moved first, negative: the contents moved first)", ylabel="correlation")
plt.tight_layout()
print("correlation in the same row:", round(correlations[5], 3), "| basket one row earlier:", round(correlations[6], 3),
      "| contents one row earlier:", round(correlations[4], 3), "| band:", round(1.96 / np.sqrt(len(changes)), 3),
      "| bar at lag 4:", round(correlations[9], 3))
print("lag-1 autocorrelation of the contents changes:", round(acf(changes["contents"], nlags=1)[1], 3),
      "| of the basket changes:", round(acf(changes["basket"], nlags=1)[1], 3))
```

**The code, line by line.**

- `recipe` is the number of units of each product in one basket. The values come from lecture 05, where they are the published recipe.
- `sum(units * mids[product] for product, units in recipe.items())` is the value of the contents of one basket at mid prices.
- `levels.diff().dropna()` turns the two price levels into changes. Section 13.3 showed why the test is not run on the levels.
- `cost_to_cross` is the cost of acting on a prediction at once: half the bid-ask spread of the basket, and for the contents the half spreads of the three products added up in recipe units.
- The column "typical size of the predicted part" is the size of the part of the target's next change that the driver's past predicts. The code takes the square root of the extra share of variance and multiplies it by the standard deviation of the target's changes.

**How to read the output.**

- **Does the basket help predict the contents?** $F = 10.40$ and the p-value is 0.0013, so the test rejects. The extra share of variance explained is 0.0051, about half of one percent.
- **Does the contents help predict the basket?** $F = 3.52$ and the p-value is 0.0608. The test does not reject at 5%.
- **The size.** The predicted part of the next change of the contents is about 0.17. Crossing the spread on the contents costs 6.71, about 40 times as much.
- **The chart.** The bar at lag 0 is 0.335: the two prices move together in the same row. The bars at lag 1 and lag $-1$ are 0.017 and 0.007, inside the band of 0.044. The bar at lag 4 is $-0.046$, just outside the band. One bar of ten that close to the band is not a finding (section 2).
- **The memory of each series.** The lag-1 autocorrelation is $-0.149$ for the contents' changes and $-0.095$ for the basket's changes. Both are negative, the mark of a price recorded with an error (section 5).

**What it means.** The test rejects in one direction, and the result is not evidence that the basket moves first. The pattern is the "recorded with an error" row of section 13.3: a strong same-row link, changes with negative lag-1 autocorrelation, a cross-correlation at lag 1 inside the band, and a rejection all the same. The test cannot separate that explanation from a true lead of the basket. For trading the two explanations give the same answer, because the predicted move is 0.17 and acting on it costs 6.71.

**What to look for.** Two tests were run here, one per direction, and each number of lags tried is another test. Correct the p-values as in lecture 02c, section 5, before reporting a lead. Lecture 09, section 9, runs the same test on 10-second returns of a pair and reaches the same kind of result: a p-value near 0 and a predicted move smaller than the half spread.

**Common mistakes.**

- **Reading "Granger causes" as "causes".** The test is about prediction. A third series with a delay gives the same rejection.
- **Running the test on prices.** Unrelated random walks were rejected 18.8% of the time. Use changes or returns.
- **Reading a rejection on tick data as a lead.** A same-row link and bid-ask bounce produce one with no lead.
- **Reporting the p-value without the size.** Compare the predicted move with the half spread.
- **Returns taken across session breaks.** Compute them inside each session, so that no row pairs one day's close with the next day's open (lecture 09b).

## 14. One page for a first look at a series

**The problem.** The checks of lectures 02a and 02c and of this lecture are each one call and one chart. Before choosing a test or a model it helps to see all of them next to each other. `plots.plot_series_summary` draws them on one page and returns the numbers it shows. This section reads the page panel by panel: first on a made-up series with one planted feature, then on two real series.

**Prerequisites.** Lecture 02a, section 3 (the ADF test). Lecture 02c, sections 3 and 4 (Ljung-Box, Jarque-Bera and the Q-Q plot). Sections 2 and 3 of this lecture.

**The panels.**

| panel | what it shows | where it is taught | what a series with nothing in it shows |
|---|---|---|---|
| The values over time | the series, with a dashed line at its mean | lecture 02a, section 2 | values on both sides of the mean, of a steady size |
| Summary numbers | the four moments, the range and three p-values | below | skew and excess kurtosis near 0 |
| Histogram and fitted distributions | the bars, a fitted normal curve and a fitted Student t curve, with the four moments of the whole sample marked | below | both curves on the bars |
| Q-Q plot against a normal | the sorted values against the values a normal distribution would give | lecture 02c, section 4 | dots on the line |
| The four moments over time | the mean, the standard deviation, the skew and the excess kurtosis of the last 50 rows, one panel each | lecture 00b, section 4.3 | four lines that stay near their dashed whole-sample values |
| ACF and PACF | the memory of the series | sections 2 and 3 | bars inside the band |
| ACF of the squared values | whether large moves follow large moves | below | bars inside the band |

**Three terms the page uses.**

- **The four moments.** A moment is an average of a power of the values. The first four describe a distribution: the **mean** (where it is centred), the **standard deviation** (how wide it is), the **skew** (whether the larger moves are on one side, 0 for a symmetric distribution) and the **kurtosis** (how much of the variance comes from rare large values). The page reports **excess kurtosis**, which is the kurtosis minus 3. It is 0 for a normal distribution, and a value above 0 is called **fat tails**. Lecture 02c, section 4, covers the skew and the kurtosis. The page plots the four moments twice. On the histogram they are the moments of the whole sample: a solid line at the mean, a dotted line one standard deviation either side of it, and the skew and the excess kurtosis in the title. In the third row each moment is computed on the last 50 rows and drawn over time, which shows whether it holds still.
- **The Student t distribution.** It is a bell-shaped distribution with one more number than the normal: its **degrees of freedom**, which sets how fat the tails are. **Nearest related concept:** the normal distribution. The similarity: both are symmetric around a centre and have a width. The difference: the tails of a normal have one fixed shape. In a Student t a small number of degrees of freedom gives fat tails, and as the number grows the curve becomes the normal. Above 100 the page prints "over 100", because there the curve is the normal. The function fits both curves by maximum likelihood (section 8).
- **Volatility clustering.** Large moves, of either sign, tend to follow large moves. Squaring a value removes its sign and keeps its size, so the ACF of the squared values measures whether the size of the moves has memory. **Nearest related concept:** the ACF of the values (section 2). The similarity: the same calculation and the same band. The difference: the ACF of the values asks whether the direction has memory, and the ACF of the squares asks whether the size has. Lecture 09, section 12, studies it on a real pair.

### 14.1 A series with one planted feature

The series is 2,000 independent draws from a Student t distribution with 5 degrees of freedom. The 5 is given: it is small enough for the fat tails to be clear on 2,000 rows. Nothing else is planted. The draws are independent and their volatility is constant, so the distribution panels should show something and the memory panels should show nothing.

```python
page_generator = np.random.default_rng(14)
# Planted: fat tails and nothing else. Each value is one independent draw from a Student t with 5 degrees of freedom.
fat_tailed = pd.Series(page_generator.standard_t(5, size=2000), name="made-up fat-tailed returns")
planted_summary = plots.plot_series_summary(fat_tailed)
plt.show()                                                 # draw the page here, so it appears above the table
display(planted_summary.round(4))
```

**The code, line by line.**

- `page_generator.standard_t(5, size=2000)` draws the 2,000 values.
- `plots.plot_series_summary(fat_tailed)` draws the page and returns the table of numbers. The name of the Series becomes the heading.
- `plt.show()` draws the page at that point, so it appears above the table.
- `display(planted_summary.round(4))` shows the returned table. It holds the same numbers as the "Summary numbers" panel, as a DataFrame you can use in code: `planted_summary.loc["excess kurtosis", "value"]`.

**How to read the page.**

- **The values over time.** Most values are between $-2$ and 2, with isolated spikes. The largest is 8.38 and the smallest is $-6.01$.
- **Summary numbers.** The excess kurtosis is 3.42, against 0 for a normal. The fitted Student t has 4.7 degrees of freedom, and 5 were planted. The Jarque-Bera p-value is 0 to more than 200 decimal places, so the series is not normal. The skew is 0.216 although the planted distribution is symmetric: with fat tails, a few large values move the skew of a sample.
- **Histogram.** The dashed Student t curve follows the bars. The normal curve is too low in the centre and too wide on both sides of it. The solid vertical line is the mean, $-0.012$. The dotted lines are one standard deviation either side of it, at about $-1.32$ and 1.30. The title gives the other two moments.
- **Q-Q plot.** The dots are on the line in the middle and bend away from it at both ends. The largest value is 8.38 where the line is at about 4.4.
- **The four moments over time.** None of the four holds still, although all four are constant in the planted distribution. The mean moves between about $-0.45$ and 0.61, the standard deviation between about 0.9 and 2.0, the skew between about $-1.9$ and 3.1 and the excess kurtosis between about $-0.8$ and 15.2. Each jump is a large value entering the 50-row window, and each drop is that value leaving it 50 rows later. The largest value of the series, 8.38 near row 1,550, lifts the standard deviation, the skew and the kurtosis together.
- **ACF and PACF.** The lag-1 autocorrelation is 0.0023 and the Ljung-Box p-value is 0.9291. One bar of 20, at lag 2, is just outside the band.
- **ACF of the squared values.** One bar of 20, at lag 7, is outside the band.

**What it means.** The page shows the planted fat tails in four places: the excess kurtosis, the fitted degrees of freedom, the histogram and the Q-Q plot. In the panels where nothing was planted it shows one bar of 20 outside the band, which is the rate luck gives (section 2).

**What to look for.** On fat-tailed data, moments over 50 rows that jump are not evidence that the distribution changes. The skew and the kurtosis are the noisiest of the four, because they depend most on the few largest values. Pass a larger `window` to steady them. For the volatility, the ACF of the squared values is the check, and here it shows nothing.

### 14.2 A real price: `AENO`

The series is the daily price of `AENO` from the Algothon sample, the series of section 12.1. With `from_prices=True` the price is drawn in its own panel and every other panel describes its log returns.

```python
price_summary = plots.plot_series_summary(panel["AENO"], from_prices=True)     # a price: the page describes its log returns
```

**How to read the page.**

- **Price.** It rises from about 115 to about 133 and ends near 62. A price has no fixed mean, which is why no other panel is computed from it.
- **Summary numbers.** There are 499 log returns with a standard deviation of 0.0187, about 1.9% a day. The skew is $-0.1195$ and the excess kurtosis is 0.5383. The Jarque-Bera p-value is 0.02713, so normality is rejected at the 5% level, and the departure is mild.
- **Histogram and Q-Q plot.** The mean line is at $-0.0013$ and the dotted lines are at about $-0.020$ and 0.017. The fitted Student t has 14.5 degrees of freedom and its curve lies almost on the normal curve. The dots of the Q-Q plot are on the line except for the few smallest returns, the lowest of which is $-0.0768$.
- **The four moments over time.** The mean of the last 50 days is above its dashed line between about days 100 and 230 and mostly below it between about days 240 and 370: the rise and the fall of the price panel. It moves between about $-0.007$ and 0.004. A 50-day mean of returns with this standard deviation has a standard error of $0.0187/\sqrt{50} = 0.0026$, so these swings are within about two standard errors of the whole-sample mean. The standard deviation moves between about 0.016 and 0.023 and is highest between days 250 and 300. The skew falls to about $-1.4$ and the excess kurtosis rises to about 4.4 near day 240, when the smallest return of the sample enters the window, and both return 50 days later.
- **ACF and PACF.** Three bars of 20 are just outside the band, as in section 12.1. The Ljung-Box p-value is 0.0794.
- **ACF of the squared values.** Every bar is inside the band.
- **ADF p-value.** It is 0 to four decimal places: the returns are stationary. The price is not, which is the $d = 1$ of section 7.

**Why the Ljung-Box p-value differs from section 12.1.** Section 12.1 reported 0.0517. That call used the default of 18 lags, and the page tests the 20 lags it draws. Neither rejects at the 5% level.

**What it means.** These daily returns have no usable memory, mildly fat tails and no volatility clustering. There is nothing here for an ARIMA to fit. The one adjustment the page suggests is not to size positions as if the returns were exactly normal (lecture 02c, section 4).

### 14.3 Real tick changes: `CROISSANTS`

The series is the tick-by-tick change of the `CROISSANTS` mid price from section 12.2. The changes are passed as they are, in price units, because that is the unit the half spread is measured in.

```python
tick_summary = plots.plot_series_summary(mid_changes.rename("CROISSANTS mid changes"))   # the changes of section 12.2
```

**How to read the page.**

- **The values over time.** The changes take only six values, from $-1.5$ to 1 in steps of 0.5, and most of them are 0. A mid price moves in half ticks.
- **Histogram and Q-Q plot.** The bars are separate spikes and neither fitted curve describes them. The Q-Q plot is a staircase. The fitted Student t reports 1.1 degrees of freedom, which describes the pile of zeros and not the tails.
- **Summary numbers.** The excess kurtosis of 2.887 and the Jarque-Bera p-value near 0 come from the same pile of zeros. They are not evidence of rare large moves.
- **ACF and PACF.** The ACF has one clear bar, $-0.1689$ at lag 1. The PACF is negative at lags 1 and 2 and shrinks. This is the bid-ask bounce of section 12.2.
- **ACF of the squared values.** The bars at lags 1 and 2 are outside the band: ticks on which the mid moves tend to come close together.
- **The four moments over time.** The standard deviation moves between about 0.07 and 0.43, so the amount of movement changes through the day. The skew and the excess kurtosis have isolated spikes, the largest an excess kurtosis of 50 near timestamp 176,000. That is the quietest stretch, where the standard deviation is at its lowest and a window holds almost only zeros. Like the histogram, these two panels are not valid on tick changes.

**What it means.** On tick data the memory panels are the ones to read. The distribution panels assume values that can fall anywhere on a scale, and tick changes sit on a few numbers.

**What to do after the page.**

| the page shows | next step |
|---|---|
| ADF p-value above 0.05 | The series is not stationary. Difference it, or build a spread (lectures 02a and 02b) |
| fat tails | Do not use thresholds that assume a normal distribution (lecture 02c, section 4) |
| ACF or PACF bars outside the band | Read the pattern with the table of section 6 and fit a small model (sections 8 and 9) |
| ACF of the squares outside the band | The volatility changes over time (lecture 09, section 12) |
| a moment over time that stays away from its dashed line for a long stretch | The distribution is not the same in every period. Fit on one period and test on a later one (lecture 07) |
| nothing | There is nothing in this series for a model of its own past to use. That is a finding |

**Common mistakes.**

- **Passing a price without `from_prices=True`.** The histogram, the moments and the ACF of a price describe nothing, because a price has no fixed mean.
- **Reading the fitted curves and the kurtosis on tick data.** They are not valid on values that sit on a few numbers.
- **Reading jumps in the moments over time as a changing distribution.** On fat-tailed data all four jump with a constant distribution. Look for long stretches away from the dashed line, and check the volatility with the ACF of the squared values.
- **Running the page on many series and believing every small p-value.** Correct them as in lecture 02c, section 5.
- **Stopping at the page.** It describes one sample of one series. It does not test a trading rule.

## 15. Where ARIMA sits among the other lectures

**The problem.** The same model appears in this library under several names. Knowing which is which stops you fitting the same thing twice, and tells you which lecture has the tool you need.

| lecture | what it uses | how it relates to this lecture |
|---|---|---|
| 02a, section 3: the ADF test | a regression of the change on the lagged level and lagged changes | It is an AR model rewritten so that one weight being 0 means a unit root. It chooses $d$ |
| 02c, section 3: Ljung-Box | several ACF bars combined into one statistic | The test to run on returns and on residuals |
| 04: the OU model | an AR(1) on a spread | ARIMA(1, 0, 0). The ACF and PACF check that one lag is enough |
| 08a, section 3: lagged features | a regression of a return on its own lags and on other inputs | An AR model with extra inputs |
| 09, section 9: lead-lag | the Granger test of section 13 on 10-second returns of a pair | The same two regressions on a second real data set |
| A2: the VECM | several series, each regressed on the lagged levels and changes of all of them | The AR idea for many series at once, with cointegration built in |
| A5: the Kalman filter | weights that change over time | An ARIMA has fixed weights for the whole sample |

**What ARIMA is for in stat arb.** It is mostly a tool for diagnosis: reading the memory of a spread, choosing between an AR(1) and something larger, recognising bid-ask bounce, and checking residuals. As a forecaster of single-asset returns it rarely finds anything, as section 12.1 showed.

## Common mistakes

- **The ACF of a price.** It starts near 1 and falls slowly for every price. Difference first, or use a stationary spread.
- **Every bar outside the band read as a finding.** 1 bar in 20 is outside on white noise. Use Ljung-Box for one answer over many lags.
- **Confusing the ACF bars with the number of lags the model needs.** An AR(1) has ACF bars at many lags. The PACF counts the lags.
- **Confusing an MA model with a rolling mean.** An MA model has weights on past shocks. A rolling mean averages past values.
- **Differencing a series that was already stationary.** The mark is an ACF near $-0.5$ at lag 1 and a larger standard deviation.
- **Choosing the order by fit, or by AIC on a short series.** Use the BIC over small orders, then check the residuals.
- **A negative lag-1 autocorrelation in tick changes read as a reversal to trade.** Compare the predicted move with the half spread.
- **Changes taken across session breaks.** Compute `diff` inside each session, as in lecture 09b.
- **A significant autocorrelation read as a large one.** On a long series a bar of 0.03 can be far outside the band and explain less than 0.1% of the next move.
- **Fitting and judging on the same rows.** The order search and the forecast score need rows the model has not seen (lecture 07).
- **A Granger rejection read as a cause, or as a lead worth trading.** The test is about prediction, it rejects on tick data with no lead, and its p-value says nothing about size (section 13).

## Summary

- The autocorrelation at lag $k$ multiplies each deviation from the mean by the deviation $k$ rows earlier, adds up, and divides by the sum of squared deviations. On eight made-up values it was $7/12 = 0.583$ at lag 1.
- On white noise a bar lies inside $\pm 1.96/\sqrt{n}$ 19 times in 20. On 3,000 rows the band is 0.0358, and 2 of 40 bars were outside it.
- The PACF at lag $k$ is the regression weight on the value $k$ rows earlier with the lags in between included. At lag 2 it is $(\rho_2 - \rho_1^2)/(1 - \rho_1^2)$. For an AR(1) with weight 0.7 it was 0.699 at lag 1 and 0.007 at lag 2.
- AR($p$): ACF tails off, PACF cuts off after $p$. MA($q$): ACF cuts off after $q$, PACF tails off. ARMA: both tail off. A series that is not stationary: ACF near 1 at every lag.
- A price recorded with an error gives changes with one negative ACF bar at lag 1: $-0.176$ in the simulation, $-0.169$ on the `CROISSANTS` mid.
- ARIMA($p$, $d$, $q$) differences $d$ times, then fits an ARMA. Choose $d$ with ADF. Differencing white noise gave an ACF of $-0.4955$ at lag 1.
- `ARIMA(series, order=(p, d, q)).fit()` recovered planted weights of 0.5 and 0.3 as 0.5175 and 0.2859. The BIC chose the planted order, and Ljung-Box on the residuals separated the right model ($p = 0.199$) from one lag short ($p = 0.000$).
- On 20 white-noise series the AIC chose a model with weights 4 times and the BIC never.
- A stationary forecast returns to the level and a random-walk forecast stays at the last value. A one-row forecast explains $1 - \sigma^2/\text{variance}$ of the next value, which is $\rho_1^2$ for an AR(1).
- Real data: daily returns of `AENO` show no usable memory. `CROISSANTS` tick changes are an MA(1) whose predicted move, 0.06, is about a tenth of the half spread, 0.61. The `AENO`/`NWIG` spread is an AR(1) with weight 0.82, the same as `fit_ou`, with a weak hint of a second lag.
- The Granger causality test compares a regression of the target on its own past with one that adds the driver's past. On a planted lead of 0.3 it gave $F = 88.88$ and an extra share of variance of 0.0818, and it rejected in 5% of 400 unrelated pairs. It rejected in 95.5% of pairs with a same-row link and a recording error, where neither series leads.
- On the `PICNIC_BASKET1` sample the basket's past helps predict the contents with a p-value of 0.0013, the predicted move is 0.17 against a cost of 6.71, and the pattern is the one that bounce produces.
- `plots.plot_series_summary` draws the series, its distribution, its four moments and its memory on one page. On 2,000 draws from a Student t with 5 degrees of freedom it reported an excess kurtosis of 3.42 and a fitted 4.7 degrees of freedom, and nothing in the memory panels. On tick changes its distribution panels are not valid.

## Check your understanding

1. A series of 6 values is 2, 4, 2, 4, 2, 4. Compute the autocorrelation at lag 1 by hand.
2. A series has 400 rows. What is the band? An ACF chart with 20 lags shows one bar at 0.11 and the rest inside the band. What do you conclude?
3. A series has $\rho_1 = 0.8$ and $\rho_2 = 0.64$. Compute the PACF at lag 2. Which model does that point to?
4. The ACF of a series has bars at lags 1 and 2 and nothing after. The PACF shrinks slowly. Which model?
5. An MA(1) has $\theta_1 = -0.5$. What is its autocorrelation at lag 1 and at lag 2?
6. You difference a spread and its ACF at lag 1 becomes $-0.48$. What happened, and what should you do?
7. A fitted ARMA(1, 1) has `ma.L1` equal to 0.04 with a 95% interval from $-0.03$ to 0.11. What does the interval say, and which model would you try next?
8. Returns have a lag-1 autocorrelation of 0.08 on 10,000 rows. Is it outside the band? How much of the variance of the next return does an AR(1) forecast explain?
9. Why does the BIC choose smaller models than the AIC on 3,000 rows?
10. The ACF of a tick-price change series has one bar, $-0.2$ at lag 1. Name the likely cause and the number to compare the forecast with before trading it.
11. A Granger test of Y's returns on the past of X's returns gives a p-value of 0.001 and an extra share of variance of 0.002. The standard deviation of Y's returns is 0.5 and Y's half spread is 0.1. Is there a lead worth trading by crossing the spread?
12. Two return series are each a shared factor plus their own noise, all in the same row. What does the Granger test report, and which number shows that the two are related? What changes if the target is a mid price with bid-ask bounce?
13. A summary page shows an excess kurtosis of 4, a fitted Student t with 4 degrees of freedom, every ACF and PACF bar inside the band, and a standard deviation over the last 50 rows that jumps several times. The ACF of the squared values is inside the band at every lag. Does the volatility of this series change over time?

## Answers

**Q1.** The mean is 3 and the deviations are $-1, 1, -1, 1, -1, 1$. The squares add up to 6. The five lag-1 products are all $-1$ and add up to $-5$. The autocorrelation is $-5/6 = -0.833$. Every value is followed by one on the other side of the mean.

**Q2.** The band is $1.96/\sqrt{400} = 0.098$. One bar of 20 slightly outside the band is what white noise gives on average ($20 \times 0.05 = 1$), so it gives no conclusion of memory. Run Ljung-Box over the 20 lags.

**Q3.** $(0.64 - 0.8^2)/(1 - 0.8^2) = 0/0.36 = 0$. The lag-2 autocorrelation is exactly what two lag-1 links produce, so there is no direct link at lag 2. That points to an AR(1) with weight 0.8.

**Q4.** An MA(2). The ACF cuts off after lag 2 and the PACF tails off.

**Q5.** $\rho_1 = -0.5/(1 + 0.25) = -0.4$. $\rho_2 = 0$, because values two rows apart share no shock.

**Q6.** The spread was already stationary and has been differenced once too often. Changes of a stationary series have an ACF near $-0.5$ at lag 1. Go back to the level and model it with $d = 0$.

**Q7.** The interval contains 0, so the data cannot tell the MA weight from 0. Try the AR(1) without the MA term, compare the BIC of the two, and check the residuals of the smaller model.

**Q8.** The band is $1.96/\sqrt{10000} = 0.0196$, so 0.08 is four times the band and far outside it. The forecast explains $0.08^2 = 0.0064$, about 0.6% of the variance. It is certainly there and it is small.

**Q9.** The AIC charges 2 for each fitted number and the BIC charges $\ln n$, which is 8.0 for 3,000 rows. An extra weight has to improve the fit four times as much to be kept by the BIC.

**Q10.** Bid-ask bounce: the price is recorded with an error that enters one change with one sign and the next change with the other. Compare the typical size of the predicted move with the half spread, the cost of acting on it.

**Q11.** The p-value says the driver's past adds something. The typical size of the predicted part is $\sqrt{0.002} \times 0.5 = 0.022$. Crossing the spread costs 0.1, more than four times as much, so it is not a lead worth trading by crossing the spread.

**Q12.** The test rejects at its 5% rate, because neither series' past helps with the other. The cross-correlation at lag 0, the same-row correlation, shows that they are related. With bounce in the target the test rejects most of the time although neither leads: the driver shows how much of the target's last change was recording error, and that part reverses.

**Q13.** The page gives no evidence that it does. The ACF of the squared values is the check for volatility that changes, and it shows nothing. The standard deviation of the last 50 rows jumps on fat-tailed data with constant volatility, because one large value enters the window and later leaves it.

Next: lecture 03, Pairs trading with Bollinger bands.