# A1 · PCA factors and eigenportfolio stat-arb

**What you'll be able to do after this lecture**

- Remove the shared move from a small table of returns by hand, and say what trade the leftover suggests.
- Read a returns table as a matrix, and compute a portfolio's return and variance with vectors.
- Build the correlation matrix of $N$ assets and say what each entry means.
- Find the eigenvalues and eigenvectors of a $2 \times 2$ correlation matrix by hand, and explain why an eigenvalue is the variance of its eigenportfolio.
- Strip the top $k$ PCA factors out of 50 stocks and get each stock's residual return.
- Explain why pure noise gives eigenvalues well above 1, compute the Marchenko-Pastur edge $(1 + \sqrt{N/T})^2$, and use it to count factors.
- Build the eigenportfolio signal (cumulative residual z-score), trade it without look-ahead, and judge the real-data result honestly.

**What you need first**

- Lecture 03, pairs trading: the spread and the z-score.
- Lecture 06, backtesting: `run_backtest` and the Sharpe ratio.
- Mean, variance, standard deviation and correlation of one or two series (lecture 00b, section 5, computes them).
- Section 1 below covers all the vector and matrix algebra the lecture uses.
- The **Start here** section needs only averaging and subtracting.

**Why this lecture exists.** Most of a stock's daily move is not about the stock. On the Algothon panel, one common direction explains about a fifth of all the variance of 50 stocks. A mean-reversion bet on a single stock that ignores this is mostly a bet on that common move, and it loses whenever the common move trends. A pairs trade (lecture 03) removes one common driver, the partner stock, but you need a good partner for every stock and most stocks don't have one. PCA (principal component analysis) finds the common drivers of all 50 stocks at once, and what is left after removing them is what a stat-arb book bets will reverse.

The lecture opens with the idea on six days of made-up returns for three stocks (**Start here**). Sections 1 to 11 then build it with matrices, for 50 stocks.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from systematic import data
from systematic.backtest import run_backtest, performance_metrics
from systematic.advanced import factors

%matplotlib inline
```

## Start here: take the shared move out of each stock, by hand

**The problem.** Most of what a stock does on a given day it shares with every other stock: the whole market went up or down. That shared part says nothing about the stock itself. To bet that one stock has got ahead of the others and will fall back, you first have to remove the shared part. Here is that removal on six days of made-up returns for three stocks.

**Prerequisites:** averaging and subtracting. A **return** is a price change as a percentage of the price (lecture 03, section 1).

**The words.**

- The **common move** on a day is the part of the day's return that the stocks share. Here we use the simplest version: the average of the three returns on that day.
- A stock's **residual return** is its return minus the common move. It is the part of the day's move that belongs to the stock alone.
- The **cumulative residual** is the residual returns added up day after day. It says how far the stock has got ahead of the group, or fallen behind it.

**The data.** Returns in percent.

| day | P | Q | R | common move (the average) |
|---|---|---|---|---|
| 1 | 1.2 | 1.0 | 0.8 | 1.0 |
| 2 | $-1.8$ | $-2.0$ | $-2.2$ | $-2.0$ |
| 3 | 1.0 | 0.5 | 0.0 | 0.5 |
| 4 | 2.0 | 1.5 | 1.0 | 1.5 |
| 5 | $-0.5$ | $-1.0$ | $-1.5$ | $-1.0$ |
| 6 | $-0.9$ | 0.0 | 0.9 | 0.0 |

Read across any of the first five rows and the three stocks do nearly the same thing: they all go up on day 1, down hard on day 2 and up again on days 3 and 4, so the common move is most of every return.

**Subtract the common move.** For P on day 1: $1.2 - 1.0 = 0.2$. Do that for every stock and day, then add the residuals up.

| day | P residual | Q residual | R residual | P cumulative | R cumulative |
|---|---|---|---|---|---|
| 1 | 0.2 | 0 | $-0.2$ | 0.2 | $-0.2$ |
| 2 | 0.2 | 0 | $-0.2$ | 0.4 | $-0.4$ |
| 3 | 0.5 | 0 | $-0.5$ | 0.9 | $-0.9$ |
| 4 | 0.5 | 0 | $-0.5$ | 1.4 | $-1.4$ |
| 5 | 0.5 | 0 | $-0.5$ | 1.9 | $-1.9$ |
| 6 | $-0.9$ | 0 | 0.9 | 1.0 | $-1.0$ |

Now the stocks look different. After day 5, P is 1.9% ahead of the group and R is 1.9% behind, which was invisible in the raw returns.

### The trade

After day 5, bet that the gaps close: short P and long R, with 100 of money in each.

- Day 6: P returns $-0.9\%$, so the short P position earns 0.9. R returns $+0.9\%$, so the long R position earns 0.9. Total: 1.8.
- The common move does not matter. Suppose the market had also fallen 3% on day 6, so P returned $-3.9\%$ and R returned $-2.1\%$. The short earns 3.9 and the long loses 2.1: still 1.8.

That is the whole strategy of this lecture: remove the common moves, add up what is left, and bet against the stocks whose leftover has gone unusually far.

### What the lecture does better than this example

| what the example did | what the lecture does instead | where |
|---|---|---|
| used the plain average as the common move | finds the common moves from the data, with **PCA** (principal component analysis) | sections 2 to 4 |
| assumed every stock follows the common move one for one | gives each stock its own sensitivity to each common move, called a **loading** | section 5 |
| removed one common move | removes several (the market, then groups of stocks that move together) | section 6 |
| did not ask how many common moves are real | counts them with the Marchenko-Pastur edge | sections 7 to 9 |
| said "1.9% looks far" | turns the cumulative residual into a z-score and trades it | section 10 |

**Nearest related concept:** the spread of a pairs trade (lecture 03). The similarity: both subtract something that moves with the stock, so that what is left has a level to come back to. The difference: a pair subtracts one partner stock, and you have to find a good partner. Here you subtract the common moves of the whole group, so every stock gets a leftover to trade without needing a partner.

The code below does the subtraction and the day-6 trade.

```python
toy_returns = pd.DataFrame({"P": [1.2, -1.8, 1.0, 2.0, -0.5, -0.9],
                            "Q": [1.0, -2.0, 0.5, 1.5, -1.0, 0.0],
                            "R": [0.8, -2.2, 0.0, 1.0, -1.5, 0.9]}, index=range(1, 7)).rename_axis("day")

common_move = toy_returns.mean(axis=1)                  # the average across the three stocks: one number per day
toy_residuals = toy_returns.sub(common_move, axis=0)    # each stock's return minus that day's common move
cumulative_residuals = toy_residuals.cumsum()           # running total: how far ahead of, or behind, the group

# Adding 0.0 after rounding shows a rounded -0.0 as 0.0.
display(pd.concat({"return (%)": toy_returns, "residual (%)": toy_residuals,
                   "cumulative residual (%)": cumulative_residuals}, axis=1).round(2) + 0.0)

# The trade after day 5: short P and long R, 100 of money in each, held over day 6.
money_per_side = 100.0
day_six_profit = money_per_side * (toy_returns.loc[6, "R"] - toy_returns.loc[6, "P"]) / 100
print(f"profit on day 6 from short P, long R: {day_six_profit:.1f}")

figure, (left_chart, right_chart) = plt.subplots(1, 2, figsize=(11, 3.4))
toy_returns.cumsum().plot(ax=left_chart, marker="o", title="Returns added up: the three stocks look alike")
cumulative_residuals.plot(ax=right_chart, marker="o", title="Residuals added up: P runs ahead, R falls behind")
right_chart.axhline(0, color="gray", lw=0.8)
for chart in (left_chart, right_chart):
    chart.set_xlabel("day"); chart.set_ylabel("percent")
plt.tight_layout()
```

**The code, line by line.**

- `toy_returns.mean(axis=1)` averages across the columns, so it gives one number per day. (`axis=0` would average down the rows and give one number per stock.)
- `toy_returns.sub(common_move, axis=0)` subtracts that day's number from every stock on the same day.
- `.cumsum()` is the running total down each column.
- `pd.concat({...}, axis=1)` puts the three tables side by side under three headings.
- `toy_returns.loc[6, "R"]` reads one cell: day 6, stock R. The long R position earns R's return and the short P position earns minus P's return, each on 100 of money, so the profit is 100 times their difference in percent.

**How to read the output.** The table repeats the hand calculation, and the trade makes 1.8. In the left chart the three lines move together: that is the common move. In the right chart it has been removed, and what is left is P climbing to 1.9, R falling to $-1.9$, and both turning back on day 6.

**When it breaks / common mistakes.**

- **Trading the raw returns.** A stock that is "up a lot" is usually up because the market is. Only the leftover says anything about the stock.
- **Assuming every stock follows the market one for one.** If R really moves twice as much as the market, subtracting the plain average leaves one whole market move inside R's "residual", and it trends with the market. Section 5 fixes this with loadings.
- **Expecting every gap to close.** A stock can be ahead of the group because something about the company changed. Then the leftover does not come back.

### Check your understanding (start here)

1. On one day P returns 0.6%, Q returns 0.3% and R returns $-0.3\%$. What is the common move, and what are the three residuals?
2. On every day the three residuals add up to 0. Why?
3. In the day-6 trade, why does the profit not depend on the common move?
4. Suppose R really moves twice as much as the market every day. What goes wrong when you subtract the plain average?

## 1. Vectors and matrices, as used here

**The problem.** With 50 stocks, "the return of my portfolio" and "the risk of my portfolio" are sums over 50 or 2,500 terms. Writing them with vectors and matrices makes them one short formula, and it is the notation every later section uses.

**Prerequisites.** None beyond mean and variance.

- A **vector** is an ordered list of $N$ numbers, written as a column, and here it holds one entry per asset. The portfolio weights $w = \begin{bmatrix} w_1 \\ w_2 \end{bmatrix}$ hold $w_i$ units of money in asset $i$; one day's returns $r_t = \begin{bmatrix} r_{1,t} \\ r_{2,t} \end{bmatrix}$ hold each asset's return on day $t$.
- A **matrix** is a rectangular table of numbers. The **returns table** $R$ has $T$ rows (days) and $N$ columns (assets), so its size is $T \times N$. On the Algothon panel $T = 499$ days of returns and $N = 50$ stocks. In code it is a DataFrame with one column per stock.
- The **transpose** $w^\top$ turns a column into a row (and a $T \times N$ matrix into an $N \times T$ one).
- The **dot product** of two vectors of the same length is the sum of entry-by-entry products: $w^\top r_t = \sum_{i=1}^{N} w_i r_{i,t}$. Here it is the portfolio's return on day $t$, and in numpy it is written `weights @ returns_today`.
- A **matrix times a vector**: each entry of the result is the dot product of one row of the matrix with the vector. $R w$ is a $T \times 1$ vector: the portfolio return on every day.

**Portfolio variance.** The variance of a sum is the sum of all the pairwise covariances: $\operatorname{Var}(\sum_i w_i r_i) = \sum_i \sum_j w_i w_j \operatorname{Cov}(r_i, r_j)$. Put the covariances in an $N \times N$ matrix $\Sigma$ (sigma), entry $(i, j) = \operatorname{Cov}(r_i, r_j)$, and the double sum is

$$
\operatorname{Var}(w^\top r) = w^\top \Sigma\, w
$$

(the $\Sigma w$ part does the inner sum over $j$, the $w^\top$ part does the outer sum over $i$).

Nearest related concept: the hedge ratio of lecture 03. A spread $A - hB$ is a portfolio with weight vector $(1, -h)$, and its variance is $w^\top\Sigma w$ with that $w$. The difference is the number of assets: here every formula works the same for 2 or 50 assets.

## 2. The correlation matrix of $N$ assets

**The problem.** A 300-dollar stock that moves 3% a day and a 10-dollar stock that moves 0.5% a day have covariances on very different scales, so the covariance matrix is dominated by the most volatile assets. To find *shared* moves, we put every asset on the same scale first.

**Prerequisites.** Section 1; correlation of two series.

**Standardise** each column: subtract its mean $\bar{r}_i$ and divide by its standard deviation $s_i$:

$$
z_{t,i} = \frac{r_{t,i} - \bar{r}_i}{s_i}
$$

- $z_{t,i}$: the standardised return of asset $i$ on day $t$. Every column of $Z$ (the $T \times N$ table of $z$s) now has mean 0 and standard deviation 1, so no asset counts more just because it is more volatile.

The **correlation matrix** is the covariance matrix of the standardised returns:

$$
C = \frac{1}{T - 1} Z^\top Z
$$

- $C$ is $N \times N$. Entry $(i, j)$ is $\frac{1}{T-1}\sum_t z_{t,i} z_{t,j}$, the correlation of asset $i$ with asset $j$, between $-1$ and $1$.
- The diagonal is all 1 (each asset is perfectly correlated with itself), so the diagonal sums to $N$. That sum is the **total variance** of the standardised assets.
- $C$ is **symmetric**: entry $(i, j)$ equals entry $(j, i)$.
- $T - 1$ rather than $T$ is the usual sample correction, the same one pandas `.std()` and `.corr()` use.

**Worked example (used through the whole lecture).** Two stocks, five days, returns in percent:

| day | S1 | S2 |
|---|---|---|
| 1 | 1 | 1 |
| 2 | $-1$ | $-1$ |
| 3 | 1 | 0 |
| 4 | $-1$ | $-1$ |
| 5 | 0 | 1 |

- Means: S1 $(1 - 1 + 1 - 1 + 0)/5 = 0$, S2 $(1 - 1 + 0 - 1 + 1)/5 = 0$.
- Variances: S1 $(1 + 1 + 1 + 1 + 0)/4 = 1$, S2 $(1 + 1 + 0 + 1 + 1)/4 = 1$. Both standard deviations are 1%, so $Z$ is just the table above in percent.
- Covariance: products day by day are $1, 1, 0, 1, 0$, sum 3, divided by 4 gives $0.75$.

$$
C = \begin{bmatrix} 1 & 0.75 \\ 0.75 & 1 \end{bmatrix}
$$

Nearest related concept: the covariance matrix $\Sigma$ of section 1. Both are $N \times N$, symmetric, and hold pairwise co-movement. They differ in scale: $\Sigma$ is in return units squared and its diagonal holds each asset's variance; $C$ is unit-free and its diagonal is all 1. $C$ is $\Sigma$ for the standardised returns.

```python
example_returns = pd.DataFrame({"S1": [1, -1, 1, -1, 0], "S2": [1, -1, 0, -1, 1]}) / 100   # percent -> decimal
standardised = (example_returns - example_returns.mean()) / example_returns.std()
correlation_by_formula = standardised.T @ standardised / (len(standardised) - 1)          # Z'Z / (T - 1)
print("C from the formula:")
display(correlation_by_formula.round(4))
print("C from pandas .corr():")
display(example_returns.corr().round(4))
```

## 3. Eigenvectors and eigenvalues, by hand on a $2 \times 2$ matrix

**The problem.** $C$ has $N^2$ entries, 2,500 for 50 stocks, so we want a few portfolios that capture the shared moves instead. Eigenvectors are exactly those portfolios.

**Prerequisites.** Sections 1 and 2.

An **eigenvector** of the square matrix $C$ is a nonzero vector $v$ that $C$ only stretches, without turning:

$$
C v = \lambda v
$$

- $v$: an $N \times 1$ vector, one weight per asset. We always scale it to length 1, $v^\top v = 1$, because $2v$ satisfies the same equation and we need one fixed choice.
- $\lambda$ (lambda): the **eigenvalue**, the stretch factor, a single number.

**Solving the $2 \times 2$ case.** Move everything to one side: $(C - \lambda I) v = 0$, where $I$ is the identity matrix (1 on the diagonal, 0 elsewhere). A nonzero $v$ can only solve this if $C - \lambda I$ squashes some direction to zero, which happens exactly when its determinant is 0. For a $2 \times 2$ matrix $\begin{bmatrix} a & b \\ c & d \end{bmatrix}$ the determinant is $ad - bc$. With our $C$:

$$
\begin{aligned}
\det(C - \lambda I) = (1 - \lambda)(1 - \lambda) - 0.75 \times 0.75 &= 0 && \text{(determinant of } \begin{bmatrix} 1-\lambda & 0.75 \\ 0.75 & 1-\lambda \end{bmatrix}\text{)} \\
(1 - \lambda)^2 &= 0.5625 && \text{(move the constant across)} \\
1 - \lambda &= \pm 0.75 && \text{(square root of both sides)} \\
\lambda_1 = 1.75, \quad \lambda_2 &= 0.25 && \text{(the two signs)}
\end{aligned}
$$

**The eigenvectors.** Put $\lambda_1 = 1.75$ into the first row of $(C - \lambda I)v = 0$: $(1 - 1.75)v_1 + 0.75 v_2 = 0$, so $v_1 = v_2$. Scaled to length 1: $v^{(1)} = \frac{1}{\sqrt{2}}(1, 1) = (0.707, 0.707)$. For $\lambda_2 = 0.25$: $0.75 v_1 + 0.75 v_2 = 0$, so $v_2 = -v_1$, and $v^{(2)} = (0.707, -0.707)$. (The sign of an eigenvector is arbitrary: $-v$ works too. Software picks one.)

**What they mean for a portfolio.** Hold the weights $v$ on the standardised returns. That portfolio is an **eigenportfolio**, and by section 1 its variance is

$$
\operatorname{Var}(v^\top z) = v^\top C v = v^\top (\lambda v) = \lambda\, v^\top v = \lambda
$$

(use $Cv = \lambda v$, then $v^\top v = 1$). So **the eigenvalue is the variance of its eigenportfolio**. Here:

- $v^{(1)} = (0.707, 0.707)$, long both stocks equally: the "both move together" portfolio. Variance 1.75.
- $v^{(2)} = (0.707, -0.707)$, long S1 short S2: the "spread" portfolio. Variance 0.25, because the shared move cancels out.

Two more facts, both used later:

- **The eigenvalues add up to $N$**, the sum of the diagonal of $C$: $1.75 + 0.25 = 2$. The eigenportfolios split the total variance between them.
- **Different eigenvectors are perpendicular**, $v^{(1)\top} v^{(2)} = 0.5 - 0.5 = 0$, and their portfolio returns are uncorrelated: $\operatorname{Cov}(v^{(1)\top} z, v^{(2)\top} z) = v^{(1)\top} C v^{(2)} = \lambda_2 v^{(1)\top} v^{(2)} = 0$.

Nearest related concept: the spread of lecture 03. $v^{(2)}$ is a spread with hedge ratio 1 (scaled by $0.707$). Both are long one asset and short another. They differ in how the weights are chosen: lecture 03 picks the hedge ratio by regression of one price on the other; the eigenvector comes out of $C$ as the minimum-variance unit-length direction, treating both assets the same.

```python
correlation = example_returns.corr().to_numpy()
# eigh is numpy's eigen-solver for symmetric matrices. It returns eigenvalues in INCREASING order
# and the eigenvectors as COLUMNS, column j going with eigenvalue j.
eigenvalues, eigenvectors = np.linalg.eigh(correlation)
print("eigenvalues:", eigenvalues.round(4))
print("eigenvectors (columns):\n", eigenvectors.round(4))

# The eigenvalue is the variance of the eigenportfolio: check v' C v and the variance of the daily portfolio returns.
standardised_values = standardised.to_numpy()
for column in range(2):
    weights = eigenvectors[:, column]
    portfolio_returns = standardised_values @ weights            # one return per day
    print(f"v'Cv = {weights @ correlation @ weights:.4f}   variance of the portfolio's daily returns = {portfolio_returns.var(ddof=1):.4f}")
```

**How to read this.** numpy lists $0.25$ first because `eigh` sorts from smallest to largest, and it may flip the sign of a column (for example $(-0.707, 0.707)$ instead of $(0.707, -0.707)$): the same eigenportfolio, held short. Both variance checks give exactly the eigenvalues.

## 4. PCA: the eigenvectors, sorted by variance

**The problem.** Section 3 found two portfolios for two stocks. With 50 stocks there are 50 eigenportfolios; we need to know which few matter.

**Prerequisites.** Section 3.

**Principal component analysis** (PCA) on standardised returns is: compute $C$, find all $N$ eigenvectors, and sort them by eigenvalue from largest to smallest. The eigenvector with the largest eigenvalue is the **first principal component**.

**Why the first one is special.** Any unit-length weight vector $w$ can be written as a mix of the eigenvectors, $w = \sum_j a_j v^{(j)}$ with $\sum_j a_j^2 = 1$ (they are perpendicular and of length 1, so they form a coordinate system). Using the two facts of section 3, its variance is

$$
w^\top C w = \sum_j a_j^2 \lambda_j \le \lambda_1 \sum_j a_j^2 = \lambda_1
$$

(cross terms vanish because the eigenportfolios are uncorrelated; then replace every $\lambda_j$ by the largest one). So the first principal component is the unit-length portfolio with the **most variance**: the direction in which the $N$ stocks move together the most. The second has the most variance among portfolios uncorrelated with the first, and so on.

**Share of variance.** Eigenvalue $j$ divided by $N$ is the fraction of total variance that direction explains. In the worked example: $1.75 / 2 = 87.5\%$ for "both move together".

**Reading the size of an eigenvalue.** If the $N$ assets were completely unrelated, $C$ would be the identity and every eigenvalue would be 1: each direction explains one asset's worth of variance. An eigenvalue of 10 means one direction carries as much variance as 10 stocks. That is a market factor.

Nearest related concept: OLS regression (lecture 03). Both fit a line through a cloud of points. They differ in what they minimise: OLS minimises the vertical distances (the errors in one chosen variable), so the answer depends on which asset you call $y$; the first principal component minimises perpendicular distances, treating every asset the same.

## 5. Factors and loadings

**The problem.** We now have the directions. To remove them from each stock we need a model that says how much of each stock's return comes from each direction.

**Prerequisites.** Section 4.

A **factor model** says every asset's (standardised) return is a weighted sum of a few common returns plus a part of its own:

$$
z_{t,i} = \sum_{j=1}^{k} L_{i,j}\, f_{t,j} + e_{t,i}
$$

- $f_{t,j}$: the **factor return** of factor $j$ on day $t$, one number per factor per day. "The market went up 1% today" is a factor return.
- $L_{i,j}$: the **loading** of asset $i$ on factor $j$, how strongly asset $i$ responds to factor $j$. Fixed over the window.
- $k$: the number of factors, small compared with $N$ (3 on the Algothon panel).
- $e_{t,i}$: the **residual** or **idiosyncratic return**, the part of asset $i$'s move that no factor explains.

**PCA's choice of factors.** Take the loadings to be the top $k$ eigenvectors (stacked as the columns of the $N \times k$ matrix $L$), and the factor returns to be the eigenportfolio returns:

$$
f_{t,j} = \sum_{i=1}^{N} z_{t,i}\, L_{i,j}, \qquad \text{as matrices } F = Z L
$$

So each factor is a portfolio (the eigenportfolio), and each asset's loading on it is that asset's weight in the portfolio. That double role is special to PCA: because the eigenvectors are perpendicular and of length 1, the same vector both builds the factor from the assets and maps the factor back onto the assets.

Nearest related concept: the market beta of an asset (regress its return on an index's return). Both are loadings on a common return. They differ in where the factor comes from: a beta needs an index chosen in advance; PCA builds the factor from the assets themselves, which is why it works on a panel like Algothon where we have no outside index.

## 6. Residual returns after removing $k$ factors

**The problem.** The trade is on the residuals, so we have to compute them exactly, and check that they really are free of the factors.

**Prerequisites.** Section 5.

Rearranging the factor model, the residual is the standardised return minus what the factors explain, then scaled back to return units:

$$
\begin{aligned}
E &= Z - F L^\top && \text{($T \times N$: standardised residuals)} \\
\text{residual}_{t,i} &= E_{t,i}\, s_i && \text{(multiply by asset $i$'s standard deviation, back to return units)}
\end{aligned}
$$

- $F L^\top$ is $T \times N$: on each day, each factor return times each asset's loading, summed over the $k$ factors.
- $E$, $T \times N$: the standardised residuals.
- $s_i$: the standard deviation of asset $i$'s returns, from section 2.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $N$ | number of assets | columns of the returns table | 50 (Algothon), 2 (worked example) |
| $T$ | number of days | rows of the returns table | 499 (Algothon), 60 to 100 in the signal window |
| $R$ | returns table | $T \times N$ daily log returns | about $\pm 0.01$ to $0.02$ |
| $s_i$ | standard deviation | of asset $i$'s returns | 1% in the worked example |
| $Z$ | standardised returns | $T \times N$, each column mean 0, sd 1 | about $\pm 1$ |
| $C$ | correlation matrix | $N \times N$, $Z^\top Z / (T-1)$ | diagonal 1, off-diagonal 0.75 in the example |
| $v$ | eigenvector | $N \times 1$, unit length, $Cv = \lambda v$ | $(0.707, 0.707)$ in the example |
| $\lambda$ | eigenvalue | variance of the eigenportfolio $v$ | 1.75 and 0.25 (example); 10.61 top (Algothon) |
| $k$ | number of factors | eigenvectors kept | 1 or 3 |
| $L$ | loadings | $N \times k$, the top $k$ eigenvectors as columns | entries about $\pm 0.14$ for 50 stocks |
| $F$ | factor returns | $T \times k$, $F = ZL$ | sd $\sqrt{\lambda_j}$ |
| $E$ | standardised residuals | $T \times N$, $Z - FL^\top$ | sd below 1 |

**Worked example, $k = 1$.** $L = (0.707, 0.707)$ and $Z$ is the returns table in percent (means 0, sds 1).

- Factor return $f_t = 0.707\,(z_{t,1} + z_{t,2})$: days 1 to 5 give $1.414, -1.414, 0.707, -1.414, 0.707$. Its sample variance is $(2 + 2 + 0.5 + 2 + 0.5)/4 = 1.75 = \lambda_1$, as section 3 promised.
- Explained part $f_t L^\top = f_t \times (0.707, 0.707)$: day 1 gives $(1, 1)$, day 3 gives $(0.5, 0.5)$.
- Residual $E_t = z_t - f_t L^\top$:
  - day 1: $(1, 1) - (1, 1) = (0, 0)$; days 2 and 4 likewise $(0, 0)$. Both stocks moved together, and the factor explains all of it.
  - day 3: $(1, 0) - (0.5, 0.5) = (0.5, -0.5)$. S1 moved and S2 did not: half of that is a shared move, the other half is S1-specific.
  - day 5: $(0, 1) - (0.5, 0.5) = (-0.5, 0.5)$.
- Times $s_i = 1\%$: residual returns of $\pm 0.5\%$ on days 3 and 5, 0 on the other days.

```python
first_loading = np.array([1.0, 1.0]) / np.sqrt(2)              # L: the top eigenvector, N x 1
factor_return = standardised_values @ first_loading            # F = Z L, one number per day
residual_standardised = standardised_values - np.outer(factor_return, first_loading)   # E = Z - F L'
residual_by_hand = residual_standardised * example_returns.std().to_numpy()            # back to return units
print("factor returns:", factor_return.round(3), "  variance:", round(factor_return.var(ddof=1), 4))
print("residuals by hand (percent):\n", (residual_by_hand * 100).round(3))
print("factors.pca_residuals (percent):")
display((factors.pca_residuals(example_returns, n_factors=1) * 100).round(3))
```

The hand numbers, the code and the library agree (values like `-0.0` are rounding of numbers around $10^{-16}$).

**The library code, line by line.** The body of `factors.pca_residuals` is the formula above:

1. `standardised = ((returns - means) / stds).to_numpy()`: $Z$.
2. `eigenvalues, eigenvectors = np.linalg.eigh(correlation)`: all eigenvalues and eigenvectors of $C$, smallest first.
3. `biggest_first = np.argsort(eigenvalues)[::-1][:n_factors]` then `loadings = eigenvectors[:, biggest_first]`: the $k$ columns with the largest eigenvalues, so `loadings` is $L$.
4. `factor_returns = standardised @ loadings`: $F = ZL$.
5. `residual_standardised = standardised - factor_returns @ loadings.T`: $E = Z - FL^\top$.
6. `residuals = residual_standardised * stds.to_numpy()`: back to return units.

**Synthetic data with a planted answer.** We build 500 days of 50 stocks driven by exactly 3 factors: `returns = factor_returns @ loadings.T + noise`, with factor returns and noise both of sd 1% and loadings drawn at random. If the residuals are right, they should be nearly uncorrelated with the 3 planted factors, while the raw returns are strongly correlated with them.

```python
def planted_factor_returns(n_days=500, n_assets=50, n_factors=3, seed=0):
    # returns = factor_returns @ loadings.T + noise, with exactly n_factors real factors
    random_generator = np.random.default_rng(seed)
    loadings = random_generator.normal(0, 1, size=(n_assets, n_factors))       # how much each stock feels each factor
    factor_returns = random_generator.normal(0, 0.01, size=(n_days, n_factors))
    noise = random_generator.normal(0, 0.01, size=(n_days, n_assets))           # stock-specific part
    return pd.DataFrame(factor_returns @ loadings.T + noise), factor_returns

planted_returns, planted_factors = planted_factor_returns()
residuals = factors.pca_residuals(planted_returns, n_factors=3)

def biggest_correlation_with_factors(table):
    # correlation of every column of `table` with every planted factor, then the biggest in size
    stacked = np.column_stack([table.to_numpy(), planted_factors])
    correlations = np.corrcoef(stacked, rowvar=False)[:50, 50:]
    return np.abs(correlations).max()

print("raw returns vs factors:  max |correlation| =", round(biggest_correlation_with_factors(planted_returns), 3))
print("residuals vs factors:    max |correlation| =", round(biggest_correlation_with_factors(residuals), 3))
```

**How to read this.** The raw returns have correlations up to 0.888 with a planted factor; after removing 3 PCA factors the largest is 0.04. The residuals are not *exactly* uncorrelated with the planted factors, because PCA estimates the factors from 500 noisy days. In-sample they are exactly uncorrelated with the factors PCA *found* (section 3's perpendicularity).

## 7. Why random correlations produce large spurious eigenvalues

**The problem.** To pick $k$ we need to know which eigenvalues are real factors. A tempting rule is "keep eigenvalues above 1". It is wrong: with a finite number of days, completely unrelated stocks produce eigenvalues well above 1.

**Prerequisites.** Sections 3 and 4.

**Two unrelated assets.** If S1 and S2 are independent, their true correlation is 0. The sample correlation $\hat\rho$ (rho hat) from $T$ days is not 0: it is a random number with mean about 0 and standard deviation about $1/\sqrt{T}$. Repeating section 3 with $C = \begin{bmatrix} 1 & \hat\rho \\ \hat\rho & 1 \end{bmatrix}$ gives eigenvalues $1 \pm \hat\rho$. So with $T = 100$ days, the larger eigenvalue is $1 + |\hat\rho|$, about $1.08$ on average, although nothing connects the two assets.

**$N$ unrelated assets.** Every one of the $N(N-1)/2$ off-diagonal correlations carries noise of size $1/\sqrt{T}$, and the eigenvalues add these up. Two exact identities let us measure how spread out the eigenvalues get:

$$
\begin{aligned}
\frac{1}{N}\sum_i \lambda_i &= \frac{1}{N}\operatorname{tr}(C) = 1 && \text{(eigenvalues sum to the diagonal sum, which is } N\text{)} \\
\frac{1}{N}\sum_i \lambda_i^2 &= \frac{1}{N}\operatorname{tr}(C^2) = \frac{1}{N}\sum_{i,j} C_{ij}^2 = 1 + \frac{1}{N}\sum_{i \ne j} \hat\rho_{ij}^2 && \text{(eigenvalues of } C^2 \text{ are } \lambda_i^2\text{)}
\end{aligned}
$$

Here $\operatorname{tr}$ is the **trace**, the sum of a matrix's diagonal. For noise each $\hat\rho_{ij}^2$ averages about $1/T$, and there are $N(N-1)$ off-diagonal entries, so the mean of $\lambda^2$ is about $1 + (N-1)/T$. The mean of $\lambda$ is 1, so the **variance of the eigenvalues around 1 is about $(N-1)/T \approx N/T$**. Fixed $T$ and more assets means more spread, so the largest noise eigenvalue climbs further above 1.

The cell checks both claims by simulation.

```python
# Two independent assets, 100 days, 1,000 repeats: how big is the larger eigenvalue on average?
sample_correlations = [np.corrcoef(np.random.default_rng(seed).normal(size=(100, 2)), rowvar=False)[0, 1] for seed in range(1000)]
print(f"2 assets, T=100: sd of sample correlation {np.std(sample_correlations):.3f} (1/sqrt(T) = 0.100), "
      f"average larger eigenvalue {1 + np.mean(np.abs(sample_correlations)):.3f}")

# 50 independent assets: mean of eigenvalue squared versus 1 + (N - 1) / T.
for n_days in [500, 250, 100]:
    squared_means = []
    for seed in range(200):
        noise_returns = np.random.default_rng(seed).normal(size=(n_days, 50))
        noise_eigenvalues = np.linalg.eigvalsh(np.corrcoef(noise_returns, rowvar=False))
        squared_means.append((noise_eigenvalues ** 2).mean())
    print(f"N=50, T={n_days}: mean of lambda^2 = {np.mean(squared_means):.3f}   1 + (N-1)/T = {1 + 49 / n_days:.3f}")
```

## 8. The Marchenko-Pastur edge

**The problem.** Section 7 says noise spreads the eigenvalues around 1 with variance about $N/T$. We need the exact top of that spread, so that "above it" means "too big to be noise".

**Prerequisites.** Section 7.

The **aspect ratio** is

$$
q = \frac{N}{T}
$$

the number of assets per day of data. In this library it always means assets divided by days (some papers flip it). For the Algothon panel, $q = 50/499 \approx 0.1$; on the first 250 days only, $q = 0.2$.

The **Marchenko-Pastur law** (Marchenko and Pastur, 1967) is a theorem about the eigenvalues of the correlation matrix of pure noise when $N$ and $T$ both grow with $q$ fixed: the eigenvalues fill the interval from $\lambda_- = (1 - \sqrt{q})^2$ to

$$
\lambda_+ = \sigma^2 \left(1 + \sqrt{q}\right)^2 = \sigma^2\left(1 + \sqrt{N/T}\right)^2
$$

with density $p(\lambda) = \frac{\sqrt{(\lambda_+ - \lambda)(\lambda - \lambda_-)}}{2\pi q \lambda}$ in between, and nothing outside.

- $\lambda_+$: the **Marchenko-Pastur edge**, the largest eigenvalue pure noise produces.
- $\sigma^2$: the variance of the noise in each standardised asset. For a correlation matrix of pure noise it is 1, which is the default in `factors.marchenko_pastur_edge`.

**Why this formula.** The proof is beyond this lecture, but section 7 shows where its pieces come from. Expanding, $(1 + \sqrt{q})^2 = 1 + 2\sqrt{q} + q$. The eigenvalues are centred near 1 with standard deviation about $\sqrt{q}$ (section 7), so the edge sits roughly two standard deviations above the centre, plus a correction $q$ that comes from the spread being lopsided (eigenvalues cannot go below 0, so the distribution stretches further upward). With $q = 0.1$: $1 + 0.632 + 0.1 = 1.73$.

**What it means for trading.** An eigenvalue above $\lambda_+$ is too big to be noise: probably a real factor. Below it, the direction cannot be told apart from noise. The edge also depends on how much data you have, because more days make $q$ smaller and so bring the edge closer to 1.

Nearest related concept: a critical value of a test (lecture 02a). Both are a threshold that pure chance rarely crosses. They differ in how exact they are: a test critical value comes with a stated false-positive rate (5%); the MP edge is a limit as $N$ and $T$ grow, and in finite samples the largest noise eigenvalue crosses it a few percent of the time, as the cell below measures.

```python
def marchenko_pastur_density(eigenvalue_grid, aspect_ratio):
    # p(lambda) = sqrt((upper - lambda)(lambda - lower)) / (2 pi q lambda), zero outside [lower, upper]
    lower = (1 - np.sqrt(aspect_ratio)) ** 2
    upper = (1 + np.sqrt(aspect_ratio)) ** 2
    inside = np.clip((upper - eigenvalue_grid) * (eigenvalue_grid - lower), 0, None)
    return np.sqrt(inside) / (2 * np.pi * aspect_ratio * eigenvalue_grid)

figure, charts = plt.subplots(1, 3, figsize=(14, 3.3))
for chart, n_days in zip(charts, [500, 250, 100]):
    pooled, top_eigenvalues = [], []
    for seed in range(200):
        noise_eigenvalues = np.linalg.eigvalsh(np.corrcoef(np.random.default_rng(seed).normal(size=(n_days, 50)), rowvar=False))
        pooled.extend(noise_eigenvalues)
        top_eigenvalues.append(noise_eigenvalues[-1])        # eigvalsh sorts increasing, so the last is the largest
    edge = factors.marchenko_pastur_edge(50, n_days)
    grid = np.linspace(0.01, edge + 0.5, 400)
    chart.hist(pooled, bins=60, density=True, color="grey")
    chart.plot(grid, marchenko_pastur_density(grid, 50 / n_days), color="black", label="MP density")
    chart.axvline(edge, color="red", ls="--", label=f"edge {edge:.2f}")
    chart.set_title(f"N=50, T={n_days}, q={50 / n_days:.1f}")
    chart.legend()
    print(f"T={n_days}: edge {edge:.3f}   average largest noise eigenvalue {np.mean(top_eigenvalues):.3f}   "
          f"largest above the edge in {np.mean(np.array(top_eigenvalues) > edge):.1%} of draws")
plt.tight_layout();
```

**How to read this.** The grey histogram (all eigenvalues of 200 pure-noise correlation matrices) follows the black MP curve, and stops at the red edge. With 500 days the edge is 1.73; with 100 days it is 2.91, so with little data noise alone produces an eigenvalue near 3. The average largest noise eigenvalue sits just under the edge (1.67, 1.99, 2.72), and in finite samples it crosses the edge in a few percent of draws (7%, 6%, 3.5%). So treat an eigenvalue just above the edge as "maybe".

## 9. Counting factors

**The problem.** Too few factors and the residuals still contain market moves; too many and you remove the stock-specific moves you wanted to trade.

**Prerequisites.** Section 8.

`factors.count_factors(returns)` counts the eigenvalues of the correlation matrix above `marchenko_pastur_edge(n_assets, n_days)`. Its body is three lines: `correlation = returns.corr().to_numpy()`, `eigenvalues = np.linalg.eigvalsh(correlation)`, and `int((eigenvalues > edge).sum())`. Check it on section 6's planted 3-factor data and on pure noise.

```python
pure_noise = pd.DataFrame(np.random.default_rng(1).normal(size=(500, 50)))
print("planted 3 factors -> count_factors says", factors.count_factors(planted_returns))
print("pure noise        -> count_factors says", factors.count_factors(pure_noise))
print("MP edge for N=50, T=500:", round(factors.marchenko_pastur_edge(50, 500), 3))


def plot_spectrum(returns, title, chart):
    # Eigenvalues of the correlation matrix, as a histogram, with the MP edge as a red line.
    eigenvalues = np.linalg.eigvalsh(returns.corr().to_numpy())
    edge = factors.marchenko_pastur_edge(returns.shape[1], returns.shape[0])
    chart.hist(eigenvalues, bins=40, color="grey")
    chart.axvline(edge, color="red", ls="--", label=f"MP edge {edge:.2f}")
    chart.set_title(f"{title}: {int((eigenvalues > edge).sum())} above the edge")
    chart.set_xlabel("eigenvalue")
    chart.legend()

figure, charts = plt.subplots(1, 2, figsize=(12, 3.5))
plot_spectrum(pure_noise, "Pure noise", charts[0])
plot_spectrum(planted_returns, "3 planted factors", charts[1])
plt.tight_layout();
```

**How to read this.** On pure noise every eigenvalue is below the edge, even though some are well above 1, so "bigger than 1" does not mean "real". On the planted factors three eigenvalues sit far to the right, with a noise bulk below the edge.

The bulk on the right sits further left than on the left chart. The eigenvalues always add up to $N = 50$ (section 3), and the factors took a large share, so less variance is left for the noise. The edge with $\sigma^2 = 1$ assumes all the variance is noise, which makes it **conservative**: a weak real factor can hide just under it. If you know the factors take, say, 40% of the variance, `marchenko_pastur_edge(50, 500, noise_variance=0.6)` gives the lower edge.

## 10. The eigenportfolio signal: cumulative residual z-score

**The problem.** A residual return says how much a stock moved against its factors *today*. A mean-reversion trade needs a level: how far the stock has drifted against its factors *in total*, compared with normal.

**Prerequisites.** Section 6; lecture 03 (z-score); lecture 04 (OU).

The approach of Avellaneda and Lee (2010): add each stock's residual returns into a running total, and z-score that total. For each day $t$, using only the last $W$ days ($W$ is `window`, for example 60):

$$
\begin{aligned}
e_{i,u} &= \text{residual of asset } i \text{ on day } u && \text{(section 6, fitted on the window's log returns)} \\
X_{i,u} &= \sum_{v \le u} e_{i,v} && \text{(cumulative residual: running total inside the window)} \\
s_{i,t} &= \frac{X_{i,t} - \bar{X}_i}{\sigma_{X_i}} && \text{(z-score of today's total)}
\end{aligned}
$$

- $e_{i,u}$: asset $i$'s residual log return on day $u$ inside the window.
- $X_{i,u}$: the **cumulative residual**, the stock's price against its factors: its "spread against the factor portfolio". It plays the role of the pairs spread of lecture 03.
- $\bar{X}_i$, $\sigma_{X_i}$: mean and standard deviation of $X_i$ over the window.
- $s_{i,t}$: the **signal**. Positive means the stock sits high against its factors compared with the rest of the window.

One consequence of the construction: the residuals are demeaned inside the window (standardising subtracts the mean), so they sum to 0 and $X_{i,t} = 0$ on the last day. The signal is therefore $-\bar{X}_i / \sigma_{X_i}$: if the running total spent the window below today's level, the stock has just risen against its factors, and the signal is positive.

**The trade.** Bet on the stretch closing: `positions = -signal`. We cap the signal at $\pm 3$ (one-off news makes huge residuals that do not revert) and hold about 100 dollars per unit of signal in each stock, $-s_{i,t} \times 100 / \text{price}_{i,t}$ units.

**Worked example.** The section 6 residuals of S1 in percent are $(0, 0, 0.5, 0, -0.5)$. Running total: $X = (0, 0, 0.5, 0.5, 0)$. Mean $\bar{X} = 1/5 = 0.2$. Deviations $-0.2, -0.2, 0.3, 0.3, -0.2$, squares sum to $0.3$, divided by $4$ gives $0.075$, so $\sigma_X = 0.2739$. Signal $s = (0 - 0.2)/0.2739 = -0.730$. S2's residuals are the opposite, so its signal is $+0.730$. The trade buys S1 and sells S2: S1 has spent the window above where it ends, so it has just fallen against the factor.

`eigenportfolio_signal` needs prices, so we turn the five returns into prices starting at 100 (log returns equal to the table) and use a 5-day window, which means the first signal is on row 5.

```python
cumulative = np.array([0, 0, 0.5, 0.5, 0])                        # X for S1, percent
print("by hand: S1 signal =", round((cumulative[-1] - cumulative.mean()) / cumulative.std(ddof=1), 4))

# Prices whose log returns are exactly the example table: start at 100, add the returns up, exponentiate.
start_row = pd.DataFrame({"S1": [0.0], "S2": [0.0]})
example_prices = 100 * np.exp(pd.concat([start_row, example_returns]).reset_index(drop=True).cumsum())
display(factors.eigenportfolio_signal(example_prices, n_factors=1, window=5).round(4))
```

**The library code, line by line.** `factors.eigenportfolio_signal`:

1. `returns = np.log(prices).diff()`: daily log returns; row 0 is NaN.
2. `for end_row in range(window, n_rows):` then `window_returns = returns.iloc[end_row - window + 1 : end_row + 1]`: the last $W$ returns up to and including today, so no future row is used.
3. `residuals = pca_residuals(window_returns, n_factors)`: section 6, refitted every day.
4. `cumulative_residual = residuals.cumsum()`: $X$.
5. `z_scores[end_row] = (latest_level - cumulative_residual.mean()) / cumulative_residual.std()`: $s_{i,t}$, with `latest_level` the last row of $X$.

**Synthetic data with a planted answer.** Two fake markets of 30 stocks, 600 days, with the same 3 factors (each a random walk in log price):

- **with edge**: each stock's log price is factors plus an OU stock-specific part with a half-life of 5 days. The residual level mean-reverts, so the signal should earn.
- **no edge**: same, but the stock-specific part is a random walk. Nothing reverts, so the signal should earn nothing.

```python
def fake_market(mean_reverting, n_days=600, n_assets=30, n_factors=3, seed=2):
    random_generator = np.random.default_rng(seed)
    loadings = random_generator.normal(0, 1, size=(n_assets, n_factors))
    # The factors themselves are random walks (the market wanders).
    factor_levels = np.cumsum(random_generator.normal(0, 0.01, size=(n_days, n_factors)), axis=0)
    stock_specific = np.empty((n_days, n_assets))
    for asset in range(n_assets):
        if mean_reverting:
            part = data.ou_process(n_days, half_life=5, vol=0.01, seed=seed * 100 + asset)
        else:
            part = data.random_walk(n_days, start=0.0, vol=0.01, seed=seed * 100 + asset)
        stock_specific[:, asset] = part.to_numpy()
    log_prices = np.log(100) + factor_levels @ loadings.T + stock_specific
    return pd.DataFrame(np.exp(log_prices), columns=[f"S{asset}" for asset in range(n_assets)])

def eigenportfolio_backtest(prices, n_factors, window):
    signal = factors.eigenportfolio_signal(prices, n_factors=n_factors, window=window)
    # -signal, capped at +-3, turned into units so each stock gets about $100 per unit of signal.
    positions = (-signal.clip(-3, 3) * 100 / prices).fillna(0)
    return run_backtest(prices, positions)["pnl"]

for label, mean_reverting in [("with edge (OU residuals)", True), ("no edge (random-walk residuals)", False)]:
    pnl = eigenportfolio_backtest(fake_market(mean_reverting), n_factors=3, window=60)
    metrics = performance_metrics(pnl)
    print(f"{label:34s} Sharpe {metrics['sharpe']:6.2f}   total PnL {metrics['total_pnl']:8.1f}")
```

**How to read this.** A Sharpe of 5.95 where we planted reverting residuals, and $-0.56$ where we did not. The no-edge number is not exactly 0 because it is one noisy draw of a strategy whose true Sharpe is 0; a draw of $-0.56$ (or $+0.56$ on another seed) is normal noise for 540 trading days.

Nearest related concept: the pairs z-score of lecture 03. Both z-score a spread and bet against it. They differ in what the spread is hedged against: the pairs spread removes one partner stock with one hedge ratio; the cumulative residual removes $k$ factor portfolios built from all $N$ stocks, so every stock gets a hedge even without a natural partner.

## 11. Real data: the Algothon panel

The panel has 500 days and 51 instruments. The first column, `ALGO`, is a fixed-share basket of the other 50 (an index): its return correlation with their average is 0.993. It is the market factor itself and is an exact mix of the other columns, so we **drop it** before PCA.

```python
panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv")
stocks = panel.drop(columns="ALGO")
real_returns = np.log(stocks).diff().dropna()   # row 0 has no return, so drop it
print("returns table:", real_returns.shape)

for label, returns in [("all 499 days", real_returns), ("first 250 days", real_returns.iloc[:250])]:
    real_eigenvalues = np.sort(np.linalg.eigvalsh(returns.corr().to_numpy()))[::-1]
    edge = factors.marchenko_pastur_edge(50, len(returns))
    print(f"{label}: top 5 eigenvalues {real_eigenvalues[:5].round(2)}   edge {edge:.3f}   "
          f"count_factors {factors.count_factors(returns)}   top share {real_eigenvalues[0] / 50:.2f}")

figure, charts = plt.subplots(1, 2, figsize=(12, 3.5))
plot_spectrum(real_returns, "Algothon, all 499 days", charts[0])
plot_spectrum(real_returns.iloc[:250], "Algothon, first 250 days", charts[1])
plt.tight_layout();
```

**How to read this.** One large eigenvalue, 10.61, is a market factor explaining 21% of all the variance (10.61 out of 50). Then 2.82 and 1.95 are also above the edge of 1.73, which gives 3 factors on the full sample. The next one, 1.27, is inside the noise bulk. On the first 250 days alone the edge rises to 2.09 and the third eigenvalue (1.85) falls below it, which leaves 2 factors. So "3 factors" is a reasonable choice, but the third is not a firm finding: it only clears the edge with all the data.

Now the backtest on the real stocks, with 1 and 3 factors and windows of 60 and 100 days. No trading costs.

```python
results = []
for n_factors in [1, 3]:
    for window in [60, 100]:
        metrics = performance_metrics(eigenportfolio_backtest(stocks, n_factors, window))
        results.append({"n_factors": n_factors, "window": window,
                        "sharpe": round(metrics["sharpe"], 2), "total_pnl": round(metrics["total_pnl"], 1)})
pd.DataFrame(results)
```

**No robust edge.** The Sharpes run from $-0.05$ to $0.70$ and jump between settings that differ only a little: 1 factor with a 60-day window gives 0.70, the same with 100 days gives $-0.05$. If you pick the best row and report it, you are reporting the maximum of 4 noisy numbers. Lecture A3 shows how to correct for exactly that (deflated Sharpe, probability of backtest overfitting). There are no costs here either (`cost_bps=0`), and this strategy trades every stock every day, so costs would push all four rows down.

### When it breaks / common mistakes

- **Leaving an index in the universe.** `ALGO` is a basket of the other 50. Keep it and one column is an exact mix of the others.
- **Fitting PCA on the whole history, then trading it.** The loadings would use the future. `eigenportfolio_signal` refits every day on the past `window` days only.
- **Too short a window.** With fewer days than stocks ($q > 1$) the correlation matrix is singular (some eigenvalues are exactly 0) and the eigenvectors are mostly noise. Keep $W$ a few times $N$ if you can.
- **Trusting "bigger than 1".** Pure noise gives eigenvalues well above 1 (2.7 on average for $N = 50$, $T = 100$). Compare with the MP edge.
- **Reading an eigenvector's sign.** $-v$ is as good an eigenvector as $v$; the factor return just flips sign. The residuals do not change.
- **Equal units instead of equal money.** `-signal` in units puts 30 times more money into a 300-dollar stock than a 10-dollar one. Divide by price.
- **Non-normal returns.** The MP law assumes independent, roughly normal returns. Fat tails and volatility clustering push a few noise eigenvalues past the edge.

**Further reading:** fit the noise variance instead of assuming 1 (`shrinkage.denoise_covariance`, lecture A4); fit an OU model to each cumulative residual (`ou.fit_ou`) and trade the Avellaneda-Lee "s-score"; shrink the factor scores for eigenvector noise (spike theory, Benaych-Georges and Nadakuditi).

### Check your understanding

1. A correlation matrix is $\begin{bmatrix} 1 & 0.5 \\ 0.5 & 1 \end{bmatrix}$. Find its eigenvalues and eigenvectors, and the variance of each eigenportfolio.
2. Why do the eigenvalues of a $50 \times 50$ correlation matrix always add up to 50?
3. You have 40 stocks and 160 days. What is $q$, and what is the Marchenko-Pastur edge? Is an eigenvalue of 2.0 evidence of a factor?
4. In the worked example, why is the residual exactly 0 on days 1, 2 and 4?
5. The real-data table has its best Sharpe, 0.70, at 1 factor and 60 days. Why is that not a reason to trade 1 factor with 60 days?

## Summary

- A returns table is a $T \times N$ matrix; a portfolio's return is $w^\top r_t$ and its variance is $w^\top \Sigma w$.
- The correlation matrix $C = Z^\top Z/(T-1)$ is the covariance matrix of standardised returns: diagonal 1, total variance $N$.
- An eigenvector solves $Cv = \lambda v$; the eigenvalue $\lambda = v^\top C v$ is the variance of that eigenportfolio. Eigenvalues add up to $N$, and eigenportfolios are uncorrelated.
- PCA sorts the eigenvectors by eigenvalue. The top $k$ are the factors (loadings $L$, factor returns $F = ZL$), and the residual $E = Z - FL^\top$ is the stock-specific move.
- Sampling noise spreads the eigenvalues around 1 with variance about $N/T$; the Marchenko-Pastur edge $(1 + \sqrt{N/T})^2$ is the top of that spread. Eigenvalues above it count as factors.
- The eigenportfolio signal z-scores each stock's cumulative residual over a rolling window, and the trade is `-signal`.
- On the Algothon panel, 3 eigenvalues clear the edge (2 on the first 250 days), the market factor explains 21% of the variance, and the signal's Sharpe ranges from $-0.05$ to $0.70$ across four nearby settings: no robust edge.

## Answers

**Start here.** (1) The common move is $(0.6 + 0.3 - 0.3)/3 = 0.2$. Residuals: 0.4, 0.1 and $-0.5$. (2) The common move is their average, and numbers minus their own average always add up to 0. (3) The trade is long and short the same amount of money. The common move adds the same return to both stocks, so the long side gains what the short side loses. (4) R's return contains two market moves and the average removes only one. R's "residual" then rises and falls with the market, so it trends instead of coming back to a level.

**Section answers.**

1. $(1 - \lambda)^2 = 0.25$, so $\lambda = 1.5$ and $0.5$. Eigenvectors $(0.707, 0.707)$ for 1.5 and $(0.707, -0.707)$ for 0.5. The eigenportfolio variances are the eigenvalues, 1.5 and 0.5.
2. The eigenvalues add up to the trace (diagonal sum) of the matrix, and every diagonal entry of a correlation matrix is 1, so the sum is 50.
3. $q = 40/160 = 0.25$, $\sqrt{q} = 0.5$, edge $= 1.5^2 = 2.25$. An eigenvalue of 2.0 is below the edge, so it is not evidence of a factor.
4. On those days both stocks had the same standardised return ($1, 1$ or $-1, -1$). That is exactly a multiple of the factor's loading vector $(0.707, 0.707)$, so the factor explains all of it and nothing is left.
5. It is the best of 4 noisy results, the neighbouring setting (1 factor, 100 days) gives $-0.05$, there are no costs, and there is no second period showing the same thing. Picking the maximum inflates the Sharpe; lecture A3 measures by how much.

Next: lecture A2, VECM: error correction for several assets at once.