# 03 · Pairs trading with Bollinger bands

This is the core stat-arb trade, end to end. Two prices wander around, but they're tied together, so the gap between them (the **spread**) keeps coming back to its average. You sell the spread when it's unusually high, buy it when it's unusually low, and wait. Every piece of that sentence is a concept with its own maths, and this lecture builds each one from zero.

The lecture opens with the whole trade done by hand on eight rows of made-up prices (**Start here**). Sections 1 to 14 then take one piece of that trade each and build it properly.

## What you'll be able to do after this lecture

- Carry out one pairs trade by hand: compute the spread, decide when to open and close, and add up the cash.
- Compute simple and log returns by hand, and say which one adds up over time and which one adds up across assets.
- Derive the least-squares hedge ratio $\hat\beta = \mathrm{Cov}(A,B)/\mathrm{Var}(B)$ from "minimise the squared residuals", and compute it on four rows with a pencil.
- Build a spread, its rolling mean and standard deviation, its z-score and its Bollinger bands, and explain why "z above 2" and "spread above the upper band" are the same rule.
- Run the entry/exit state machine row by row and turn its output into share positions in A and B.
- Spot the three classic pairs bugs: a wrong-sign hedge, a hedge ratio fitted on the test data, and a screen with no control group.
- Say why one train/test split is not enough, and what walk-forward (lecture 07) does about it.

## What you need first

- Lecture 00, the pandas crash course: Series, DataFrames, `.rolling`, `.shift`.
- Lecture 01, data and order books: where the price columns come from.
- Lectures 02a to 02c, statistical tests: stationarity, the ADF test, the Engle-Granger cointegration test and the multiple-testing correction (Benjamini-Hochberg). This lecture uses their results without re-deriving them.

The **Start here** section needs none of these.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from systematic import backtest, data, ou, signals, stats_tests, strategies, validation

%matplotlib inline
```

## Start here: one pairs trade by hand

**The problem.** A single price has no level it has to come back to, so "it looks high" is not a reason to sell it. Two prices that are tied together are different: the gap between them does have a usual level. A pairs trade bets that the gap goes back to that level, and on nothing else. Here is the whole trade on eight rows of made-up prices, before any formula.

**Prerequisites:** buying and selling at a price. Nothing else.

**The words.**

- **Long** an asset: you own it, and you gain when its price rises.
- **Short** an asset: you sold units you borrowed, and you gain when its price falls, because you buy them back for less.
- The **hedge ratio** is how many units of B go with 1 unit of A. Here it is given: 2, because the made-up prices below keep A close to 2 times B. On real data the number is unknown. Section 2 shows how to estimate it.
- The **spread** is the price of A minus the hedge ratio times the price of B: here, A minus 2 times B. It is the price of the package "long 1 A, short 2 B".
- **Long the spread** means holding that package: long 1 A, short 2 B. **Short the spread** is the reverse: short 1 A, long 2 B.

**The data.** A trades near 100 and B near 50, and A stays close to 2 times B. The usual level of the spread is 0.

| row | A | B | 2 times B | spread = A minus 2 times B |
|---|---|---|---|---|
| 0 | 100 | 50 | 100 | 0 |
| 1 | 103 | 51 | 102 | 1 |
| 2 | 99 | 50 | 100 | $-1$ |
| 3 | 108 | 52 | 104 | 4 |
| 4 | 108 | 53 | 106 | 2 |
| 5 | 108 | 54 | 108 | 0 |
| 6 | 103 | 53 | 106 | $-3$ |
| 7 | 104 | 52 | 104 | 0 |

**The rule.** Open a trade when the spread is more than 2.5 away from 0. Close it when the spread is back at 0.

### Trade 1: the spread is too high, so sell it

At row 3 the spread is 4, which means A is expensive compared with B, so you sell the expensive side and buy the cheap side.

| row | what you do | cash in or out | what you hold afterwards |
|---|---|---|---|
| 3 | sell 1 A at 108, buy 2 B at 52 each | $+108 - 104 = +4$ | short 1 A, long 2 B |
| 4 | nothing: the spread is 2, not back at 0 yet | 0 | short 1 A, long 2 B |
| 5 | buy back 1 A at 108, sell 2 B at 54 each | $-108 + 108 = 0$ | nothing |

Cash at the end: $+4$. That is the spread when the trade opened (4) minus the spread when it closed (0).

### Trade 2: the spread is too low, so buy it

At row 6 the spread is $-3$. Now A is the cheap side.

| row | what you do | cash in or out | what you hold afterwards |
|---|---|---|---|
| 6 | buy 1 A at 103, sell 2 B at 53 each | $-103 + 106 = +3$ | long 1 A, short 2 B |
| 7 | sell 1 A at 104, buy back 2 B at 52 each | $+104 - 104 = 0$ | nothing |

Cash at the end: $+3$. Over the eight rows the two trades made 7.

### What the trade bet on

In trade 1, A did not move at all (108 at row 3 and at row 5). B rose from 52 to 54, and the 2 units of B you owned made the 4. In trade 2 both legs made money: A rose by 1 and B fell by 1. You did not need to know which price would move, because you only needed the gap to close.

A move that both prices share does nothing to the trade. Suppose that during trade 1 A had risen by 10 and B by 5. The short A leg loses 10, the 2 long B units gain $2 \times 5 = 10$, and the total is 0. That is what the hedge ratio is for.

### What this example assumed

Each of these was handed to you in the example, and the rest of the lecture builds them.

| what the example assumed | where the lecture builds it |
|---|---|
| a way to compare moves of assets with different prices | section 1, returns |
| the hedge ratio of 2 | section 2 |
| the spread, and why its change is the profit | section 3 |
| "more than 2.5 away" and "usual level 0" | sections 4 to 6: rolling mean, rolling standard deviation, z-score, Bollinger bands |
| the open, hold and close rule | section 7 |
| how many shares of each asset | section 8 |
| that the two prices really are tied, and that the result is not luck | sections 9 to 14 |

**Nearest related concept:** buying one asset because it looks cheap, which is a **directional trade**. The similarity: both buy what looks cheap and sell what looks expensive. The difference: a directional trade gains only if that one price rises. A pairs trade gains if the gap closes, whichever price does the moving, and it is not affected when both prices move together.

The code below builds the same table, applies the rule row by row, and adds up the profit.

```python
toy_pair = pd.DataFrame({"A": [100.0, 103, 99, 108, 108, 108, 103, 104],
                         "B": [50.0, 51, 50, 52, 53, 54, 53, 52]})
units_of_b_per_a = 2.0     # the hedge ratio: how many units of B go with 1 unit of A
entry_gap = 2.5            # open a trade when the spread is further than this from 0

toy_pair["spread"] = toy_pair["A"] - units_of_b_per_a * toy_pair["B"]

# +1 = long the spread (long 1 A, short 2 B).  -1 = short the spread.  0 = no trade open.
spread_position = 0
position_per_row = []
for spread_now in toy_pair["spread"]:
    if spread_position == 0 and spread_now > entry_gap:
        spread_position = -1      # spread too high: sell 1 A, buy 2 B
    elif spread_position == 0 and spread_now < -entry_gap:
        spread_position = 1       # spread too low: buy 1 A, sell 2 B
    elif spread_position == -1 and spread_now <= 0:
        spread_position = 0       # back at its usual level: close
    elif spread_position == 1 and spread_now >= 0:
        spread_position = 0
    position_per_row.append(spread_position)
toy_pair["position"] = position_per_row

# Profit on a row = the position held coming into the row, times how far the spread moved on the row.
toy_pair["profit"] = toy_pair["position"].shift(1) * toy_pair["spread"].diff()
# 0 times a negative move is stored as -0.0; show it as 0.0.
toy_pair["profit"] = toy_pair["profit"].where(toy_pair["profit"] != 0, 0.0)
display(toy_pair)
print("total profit:", toy_pair["profit"].sum())
```

**The code, line by line.**

- `pd.DataFrame({...})` builds a table with one column per asset and one row per time step.
- `toy_pair["A"] - units_of_b_per_a * toy_pair["B"]` does the subtraction on every row at once and stores the result as a new column, `spread`.
- The `for` loop visits the spread one row at a time. `spread_position` remembers whether a trade is open, and the four `if` / `elif` branches are the rule: open short above 2.5, open long below $-2.5$, close at 0.
- `.shift(1)` moves a column down by one row, so each row sees the position that was already held when the row started. `.diff()` is this row's spread minus the previous row's. Their product is the profit made on that row.

**How to read the output.** The `position` column is $-1$ on rows 3 and 4 (trade 1), 0 on row 5 (closed), $+1$ on row 6 (trade 2) and 0 on row 7. The `profit` column shows 2 on row 4 and 2 on row 5, which is trade 1's total of 4 arriving in two steps, and 3 on row 7 for trade 2. The total is 7, the same as the cash tables. Row 0 has no profit because there is no earlier row to compare with.

The chart shows the two prices on top and the spread underneath.

```python
figure, (price_chart, spread_chart) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
toy_pair["A"].plot(ax=price_chart, marker="o", label="A")
(units_of_b_per_a * toy_pair["B"]).plot(ax=price_chart, marker="o", label="2 x B")
price_chart.set_title("The two sides of the pair: A and 2 x B"); price_chart.legend()

toy_pair["spread"].plot(ax=spread_chart, marker="o", color="k", label="spread = A - 2 x B")
for level in (-entry_gap, entry_gap):
    spread_chart.axhline(level, color="tab:red", ls="--", lw=0.8)
spread_chart.axhline(0, color="gray", lw=0.8)
spread_chart.axvspan(3, 5, color="tab:orange", alpha=0.25, label="trade 1: short the spread")
spread_chart.axvspan(6, 7, color="tab:green", alpha=0.25, label="trade 2: long the spread")
spread_chart.set_title("The spread, the entry levels (dashed) and the two trades")
spread_chart.set_xlabel("row"); spread_chart.legend(loc="lower left")
plt.tight_layout()
```

**How to read the chart.** On top, the two lines stay close and cross each other: neither price has a level, but they move together. Underneath, the spread is the distance between those two lines. It leaves the dashed entry levels twice and comes back to 0 both times. The shaded areas are the rows where a trade is open.

**When it breaks / common mistakes.**

- **The two prices are not really tied.** Then the spread has no usual level, it can keep moving away, and the trade never closes at a profit. Lecture 02b tests for this, and sections 9 to 13 show what it looks like.
- **A wrong hedge ratio.** With 1.5 instead of 2, a move that both prices share no longer cancels, and the trade becomes partly a bet on the market.
- **Trading only one leg.** Selling A without buying B is a directional trade on A.
- **Ignoring costs.** Each trade here buys or sells 3 units twice. If that costs more than the 3 or 4 the gap gives, the trade loses.

### Check your understanding (start here)

- Q0.1. A is at 110 and B at 53, with no trade open. What is the spread, and what does the rule tell you to do?
- Q0.2. You sell the spread at 4. It goes to 6 before coming back to 0. What is your profit when you close, and what was it while the spread was at 6?
- Q0.3. While you are short the spread, A and B both fall, A by 6 and B by 3. How much do you gain or lose?
- Q0.4. Why is "A looks high at 108" not enough on its own to sell A?

## 1. Returns: simple and log

**The problem.** The Algothon stock SMAH trades around 44 on day 0 and ILVX around 30 to 60. A move of 1 price unit means something different on each. To compare moves across assets and to add moves up over many days you need a scale-free number: a **return**. There are two definitions in common use, and they behave differently when you add them up. Use the wrong one and a 500-day total comes out wrong by several percentage points (we'll measure exactly how many on SMAH below).

**Prerequisites.** Lecture 00 (`.shift`, `.diff`). Nothing else.

### Step 1: the price change

The simplest measure of a move is the **price change** $P_t - P_{t-1}$.

- $P_t$ is the price at row $t$ (one row is one day on the Algothon data, one tick on the Prosperity data). Units: price units.
- $t-1$ is the row before.

It is in price units, so a change of 1 on a stock at 44 and a change of 1 on a stock at 400 look the same, and the next step fixes that.

### Step 2: the simple return

Divide the change by the starting price:

$$R_t = \frac{P_t - P_{t-1}}{P_{t-1}} = \frac{P_t}{P_{t-1}} - 1$$

- $R_t$ is the **simple return** from row $t-1$ to row $t$. It has no units: $R_t = 0.01$ means the price went up 1%.
- The second form comes from splitting the fraction: $\frac{P_t - P_{t-1}}{P_{t-1}} = \frac{P_t}{P_{t-1}} - \frac{P_{t-1}}{P_{t-1}}$.

The simple return is what a holder actually earns: put 100 in, get $100\,(1 + R_t)$ back. It also adds up **across assets**: a portfolio holding 60% in one stock and 40% in another earns $0.6\,R^{(1)}_t + 0.4\,R^{(2)}_t$, because value is additive.

What it can't do is add up **over time**. Two days at $+10\%$ and $-10\%$ sum to 0, but the price goes 100, 110, 99: you lost 1%. Multi-day simple returns multiply:

$$1 + R_{0 \to 2} = \frac{P_2}{P_0} = \frac{P_2}{P_1} \cdot \frac{P_1}{P_0} = (1 + R_2)(1 + R_1)$$

The middle step multiplies and divides by $P_1$, which changes nothing.

### Step 3: the log return

Take the natural logarithm of the price ratio:

$$r_t = \ln\frac{P_t}{P_{t-1}} = \ln P_t - \ln P_{t-1} = \ln(1 + R_t)$$

- $r_t$ is the **log return** (also called the continuously compounded return). No units.
- The second form uses the log rule $\ln(a/b) = \ln a - \ln b$, so a log return is just the change in log price. That's why the code is `np.log(prices).diff()`.
- The third form substitutes $P_t / P_{t-1} = 1 + R_t$ from step 2.

Now apply the log to the two-day product from step 2. The rule $\ln(ab) = \ln a + \ln b$ turns the product into a sum:

$$\ln\frac{P_2}{P_0} = \ln\!\left(\frac{P_2}{P_1}\cdot\frac{P_1}{P_0}\right) = \ln\frac{P_2}{P_1} + \ln\frac{P_1}{P_0} = r_2 + r_1$$

The same argument with $n$ days gives $\ln(P_n / P_0) = r_1 + r_2 + \dots + r_n$. **Log returns add over time.** That is the whole reason they exist: a cumulative sum of log returns is the log of the total growth, with no multiplying.

### Step 4: how far apart are they?

For a small return the two are nearly equal. The Taylor series of the log around 1 is $\ln(1 + R) = R - R^2/2 + R^3/3 - \dots$, so the gap is about $R^2/2$. A 1% day gives a gap of $0.00005$; a 10% day gives about $0.005$. The gap is always in the same direction ($r_t \le R_t$), so over many days it builds up.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $P_t$ | price | price at row $t$ | SMAH: 44.08 on day 0 |
| $R_t$ | simple return | $P_t / P_{t-1} - 1$ | SMAH: daily std about 2.1% |
| $r_t$ | log return | $\ln(P_t / P_{t-1})$ | within 0.0018 of $R_t$ on every SMAH day |

**Nearest relative: the price difference.** The backtester in lecture 06 computes PnL as units held times the price change $P_t - P_{t-1}$, not times a return. The similarity is that all three measure the same move. The difference is that the price change keeps the price units, which is what you want for PnL in money, while the two returns divide the units out, which is what you want for comparing assets. In this lecture the hedge ratio is fitted on **price levels**, not returns, because cointegration (lecture 02b) is a statement about levels: a regression on returns throws away exactly the level information the spread is built from.

### Worked example by hand

Prices 100, 110, 99.

| Row | $P_t$ | $R_t$ | $r_t$ |
|---|---|---|---|
| 0 | 100 | | |
| 1 | 110 | $110/100 - 1 = 0.10$ | $\ln 1.1 = 0.09531$ |
| 2 | 99 | $99/110 - 1 = -0.10$ | $\ln 0.9 = -0.10536$ |
| total | | sum $= 0$, true total $99/100 - 1 = -0.01$ | sum $= -0.01005 = \ln 0.99$ |

The sum of simple returns says "no change"; the sum of log returns is exactly the log of the true two-day ratio.

```python
example_prices = pd.Series([100.0, 110.0, 99.0])
returns_table = pd.DataFrame({
    "price": example_prices,
    "simple return": signals.simple_returns(example_prices),
    "log return": signals.log_returns(example_prices),
})
display(returns_table.round(5))
print(f"sum of simple returns: {returns_table['simple return'].sum():.5f}   true total: {99 / 100 - 1:.5f}")
print(f"sum of log returns:    {returns_table['log return'].sum():.5f}   ln(99/100): {np.log(99 / 100):.5f}")
```

**The code.** Both library functions are one line after the input check:

- `simple_returns` is `prices.pct_change()`: pandas computes $P_t / P_{t-1} - 1$ for every row. Row 0 has no previous row, so it's NaN.
- `log_returns` is `np.log(prices).diff()`: take the log of every price, then the row-to-row difference, which is the second form of $r_t$ above. Before that it refuses any price $\le 0$, because $\ln$ of 0 or a negative number is undefined. That matters for spreads: a spread like $A_t - \beta B_t$ can be negative, so **never take log returns of a spread**. Use its plain difference.

The next cell runs both on the real SMAH prices, 500 days.

```python
panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv")
smah = panel["SMAH"]
smah_simple = signals.simple_returns(smah)
smah_log = signals.log_returns(smah)

print("first four prices:", smah.iloc[:4].round(2).tolist())
print(f"day 1: simple {smah_simple.iloc[1]:.5f}   log {smah_log.iloc[1]:.5f}")
print(f"largest daily move: simple {smah_simple.abs().max():.4f}, biggest gap simple - log: {(smah_simple - smah_log).abs().max():.4f}")
print(f"daily std: simple {smah_simple.std():.4f}   log {smah_log.std():.4f}")
print()
print(f"true 500-day growth  P_last / P_first - 1 = {smah.iloc[-1] / smah.iloc[0] - 1:.4f}")
print(f"sum of simple returns                      = {smah_simple.sum():.4f}   (wrong)")
print(f"sum of log returns                         = {smah_log.sum():.4f}")
print(f"ln(P_last / P_first)                       = {np.log(smah.iloc[-1] / smah.iloc[0]):.4f}")
```

**How to read the output.** Day by day the two returns are almost identical: the biggest gap over 500 days is 0.0017, on the day SMAH moved about 6%. The standard deviations agree to 4 decimals. But added up over 500 days, the simple returns give 0.372 while the true growth was 0.295: summing simple returns over time overstates the total by about 7.7 percentage points. The sum of log returns equals $\ln(P_{\text{last}}/P_{\text{first}}) = 0.2586$ to every printed digit.

**When it breaks / common mistakes.**

- Summing simple returns over time (`returns.sum()` or `returns.cumsum()` on `pct_change`) to get a total. Either compound them, `(1 + returns).prod() - 1`, or sum log returns.
- Averaging log returns across assets to get a portfolio return. Across assets, use simple returns.
- Taking log returns of a spread or any series that can be 0 or negative. `log_returns` raises a ValueError for this.

**Check your understanding.**

- Q1.1. A price goes 50, 55, 50. Write both simple returns and both log returns, and their sums.
- Q1.2. Why is $r_t$ never bigger than $R_t$? (Hint: compare $\ln(1 + R)$ with $R$.)
- Q1.3. You hold two stocks, half your money in each. Which return do you average to get the portfolio's one-day return?

## 2. The hedge ratio from least squares

**The problem.** SMAH and ILVX go up and down together. If you buy 1 SMAH and short 1 ILVX, you are still exposed to their common moves: on the 350 training days SMAH moves about 1.45 price units for every 1 unit ILVX moves, so a 1-for-1 position is a bet that SMAH will rise relative to ILVX, plus whatever the market does. You need the number of ILVX shares per SMAH share that cancels the common part. That number is the **hedge ratio**, and the standard way to get it is a least-squares regression.

**Prerequisites.** Lecture 02b (the Engle-Granger test runs this exact regression before testing the leftover for stationarity). Sample mean, variance and covariance from any intro stats course; we restate them below.

### Step 1: a straight line through the price pairs

Plot every row as a point with B's price on the horizontal axis and A's on the vertical. If the two move together the points lie near a line:

$$A_t = \alpha + \beta\,B_t + e_t$$

- $A_t$, $B_t$ are the two prices at row $t$, $t = 1, \dots, n$.
- $n$ is the number of rows used for the fit (1,000 in the planted pair below, 350 on the Algothon data).
- $\beta$ is the **slope**: how many units A moves per unit move in B. This is the hedge ratio. Units: (price of A) per (price of B).
- $\alpha$ is the **intercept**: the value of the line when $B_t = 0$. It sets the average level of the spread later. (It is unrelated to the $\alpha$ in the VECM of lecture 05.)
- $e_t$ is the **residual**: the vertical distance from the point to the line, $e_t = A_t - \alpha - \beta B_t$.

Any choice of $\alpha$ and $\beta$ gives some residuals, so we need a rule that picks one line.

### Step 2: the rule, minimise the sum of squared residuals

Ordinary least squares (**OLS**) picks the $\alpha$ and $\beta$ that make the total squared miss as small as possible:

$$S(\alpha, \beta) = \sum_{t=1}^{n} e_t^2 = \sum_{t=1}^{n} \left(A_t - \alpha - \beta B_t\right)^2$$

The residuals are squared because a plain sum of residuals can be made 0 by a terrible line (big positive misses cancel big negative ones), while squares are all positive, so they can't cancel. Squares are also smooth, so we can find the minimum with derivatives. Absolute values $|e_t|$ also can't cancel, and they give least-absolute-deviations regression, which is less sensitive to outliers but has no closed-form answer.

### Step 3: set the derivative with respect to $\alpha$ to zero

At a minimum the slope of $S$ in every direction is zero. Differentiate with respect to $\alpha$ (chain rule: the derivative of $(\dots)^2$ is $2(\dots)$ times the derivative of the inside, and the inside's derivative with respect to $\alpha$ is $-1$):

$$\frac{\partial S}{\partial \alpha} = -2 \sum_{t=1}^{n} \left(A_t - \alpha - \beta B_t\right) = 0$$

Divide both sides by $-2n$ and split the sum into its three pieces. Write $\bar A = \frac{1}{n}\sum_t A_t$ and $\bar B = \frac{1}{n}\sum_t B_t$ for the sample means:

$$\bar A - \alpha - \beta \bar B = 0 \quad\Longrightarrow\quad \alpha = \bar A - \beta \bar B$$

So the line always passes through the point of means $(\bar B, \bar A)$, and once we know $\beta$ we know $\alpha$. This condition also says the residuals sum to zero: $\sum_t e_t = 0$.

### Step 4: substitute $\alpha$ back in

Put $\alpha = \bar A - \beta \bar B$ into the residual and group the A terms and the B terms:

$$e_t = A_t - (\bar A - \beta \bar B) - \beta B_t = (A_t - \bar A) - \beta\,(B_t - \bar B)$$

Now every price appears as a deviation from its mean. Write $a_t = A_t - \bar A$ and $b_t = B_t - \bar B$ for short, so $e_t = a_t - \beta b_t$.

### Step 5: set the derivative with respect to $\beta$ to zero

$S$ is now a function of $\beta$ only: $S(\beta) = \sum_t (a_t - \beta b_t)^2$. Differentiate (chain rule again, the inside's derivative is $-b_t$):

$$\frac{dS}{d\beta} = -2 \sum_{t=1}^{n} b_t\,(a_t - \beta b_t) = 0$$

Divide by $-2$, multiply out the bracket, and move the $\beta$ term to the right-hand side:

$$\begin{aligned}
\sum_t b_t a_t - \beta \sum_t b_t^2 &= 0 \\
\beta \sum_t b_t^2 &= \sum_t b_t a_t \\
\hat\beta &= \frac{\sum_t (B_t - \bar B)(A_t - \bar A)}{\sum_t (B_t - \bar B)^2}
\end{aligned}$$

The hat on $\hat\beta$ means "estimated from data". The second derivative is $2\sum_t b_t^2 > 0$ (unless B never moves), so this stationary point is a minimum, not a maximum.

### Step 6: recognise covariance over variance

The sample covariance and variance are $\mathrm{Cov}(A,B) = \frac{1}{n-1}\sum_t (A_t - \bar A)(B_t - \bar B)$ and $\mathrm{Var}(B) = \frac{1}{n-1}\sum_t (B_t - \bar B)^2$. Divide the top and bottom of $\hat\beta$ by $n - 1$; the fraction doesn't change:

$$\hat\beta = \frac{\mathrm{Cov}(A, B)}{\mathrm{Var}(B)}, \qquad \hat\alpha = \bar A - \hat\beta\,\bar B$$

Read it as: the part of B's variation that A shares (the covariance), per unit of B's own variation (the variance).

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $A_t$, $B_t$ | prices | the two price series at row $t$ | planted pair: about 150 and 100 |
| $n$ | sample size | rows used for the fit | 1,000 (planted), 350 (Algothon) |
| $\bar A$, $\bar B$ | sample means | averages over the $n$ rows | |
| $\hat\beta$ | hedge ratio, OLS slope | $\mathrm{Cov}(A,B)/\mathrm{Var}(B)$ | 1.479 (planted, truth 1.5); 1.449 (SMAH/ILVX) |
| $\hat\alpha$ | intercept | $\bar A - \hat\beta \bar B$ | 0.299 (planted) |
| $e_t$ | residual | $A_t - \hat\alpha - \hat\beta B_t$, sums to 0 | std about 4 (planted) |
| $S$ | sum of squared residuals | the quantity OLS minimises | |

**Nearest relative: the correlation $\rho$.** The correlation is $\rho = \mathrm{Cov}(A,B) / (\sigma_A \sigma_B)$, so $\hat\beta = \rho\,\sigma_A / \sigma_B$. The similarity is that both are built from the covariance and both have the sign of the covariance. The difference is that $\rho$ has no units and is symmetric ($\rho_{AB} = \rho_{BA}$, always between $-1$ and $1$); $\hat\beta$ has units (A per B) and is **not** symmetric. The slope of B on A is $\mathrm{Cov}/\mathrm{Var}(A)$, which is not $1/\hat\beta$; the two slopes multiply to $\rho^2$. So "regress A on B" and "regress B on A" give two different hedges. We check this on the planted pair below.

### Worked example by hand

Four rows: $B = 10, 12, 11, 13$ and $A = 15, 18, 17, 20$. Means $\bar B = 46/4 = 11.5$ and $\bar A = 70/4 = 17.5$.

| Row | $B_t$ | $A_t$ | $b_t = B_t - \bar B$ | $a_t = A_t - \bar A$ | $b_t a_t$ | $b_t^2$ |
|---|---|---|---|---|---|---|
| 1 | 10 | 15 | $-1.5$ | $-2.5$ | 3.75 | 2.25 |
| 2 | 12 | 18 | 0.5 | 0.5 | 0.25 | 0.25 |
| 3 | 11 | 17 | $-0.5$ | $-0.5$ | 0.25 | 0.25 |
| 4 | 13 | 20 | 1.5 | 2.5 | 3.75 | 2.25 |
| sum | | | 0 | 0 | 8 | 5 |

So $\hat\beta = 8/5 = 1.6$ and $\hat\alpha = 17.5 - 1.6 \cdot 11.5 = -0.9$. With $n - 1 = 3$: $\mathrm{Cov} = 8/3 = 2.667$ and $\mathrm{Var}(B) = 5/3 = 1.667$, ratio 1.6 again. The residuals are $15 - (-0.9 + 16) = -0.1$, then $-0.3$, $0.3$, $0.1$: they sum to 0, as step 3 promised.

```python
small_b = pd.Series([10.0, 12.0, 11.0, 13.0])
small_a = pd.Series([15.0, 18.0, 17.0, 20.0])

# By hand: deviations from the means, then sum of products over sum of squares.
deviation_b = small_b - small_b.mean()
deviation_a = small_a - small_a.mean()
slope_by_hand = (deviation_b * deviation_a).sum() / (deviation_b**2).sum()
intercept_by_hand = small_a.mean() - slope_by_hand * small_b.mean()
print(f"by hand:          slope {slope_by_hand:.3f}   intercept {intercept_by_hand:.3f}")
print(f"cov / var:        slope {small_a.cov(small_b) / small_b.var():.3f}")
print(f"np.polyfit:       slope, intercept = {np.round(np.polyfit(small_b, small_a, 1), 3)}")
print(f"library:          signals.ols_hedge_ratio = {signals.ols_hedge_ratio(small_a, small_b):.3f}")
print("residuals:", (small_a - intercept_by_hand - slope_by_hand * small_b).round(3).tolist())
```

**The code.** The body of `signals.ols_hedge_ratio` after its input checks is:

```python
slope, intercept = np.polyfit(np.asarray(price_b, dtype=float), np.asarray(price_a, dtype=float), 1)
return float(slope)
```

`np.polyfit(x_values, y_values, 1)` fits a degree-1 polynomial (a straight line) by least squares and returns `[slope, intercept]`. The argument order is the trap: the **first** argument is the horizontal variable. We pass `price_b` first because we regress A on B. Before the fit, the function checks the two series have the same length and index, no NaNs, at least 3 rows, and that B isn't constant (if $\mathrm{Var}(B) = 0$ the formula divides by zero).

### On a pair with a planted answer

`data.cointegrated_pair` makes B a random walk starting at 100, and $A = 1.5\,B + \text{spread}$, where the spread is a mean-reverting series with mean 0 and half-life 20 (lecture 04 builds that model). So the true hedge ratio is 1.5 and the true intercept is 0.

First rule of backtesting: **split in time**. Everything you estimate comes from the first half; the second half is only for judging. `validation.train_test_split_time` cuts at row 1,000 without shuffling.

```python
pair = data.cointegrated_pair(2000, hedge_ratio=1.5, half_life=20, seed=0)
train, test = validation.train_test_split_time(pair, train_frac=0.5)

hedge_ratio = signals.ols_hedge_ratio(train["A"], train["B"])
reverse_slope = signals.ols_hedge_ratio(train["B"], train["A"])   # B regressed on A
correlation = train["A"].corr(train["B"])
print(f"hedge ratio fitted on train: {hedge_ratio:.3f}   (true value 1.5)")
print(f"intercept fitted on train:   {np.polyfit(train['B'], train['A'], 1)[1]:.3f}   (true value 0)")
print(f"slope of B on A: {reverse_slope:.3f}, so 1 / that = {1 / reverse_slope:.3f}, not {hedge_ratio:.3f}")
print(f"product of the two slopes: {hedge_ratio * reverse_slope:.4f}   correlation squared: {correlation**2:.4f}")
print(stats_tests.engle_granger_test(train["A"], train["B"])["verdict"])
```

**How to read the output.** The fitted ratio 1.479 is within 0.021 of the planted 1.5, from 1,000 rows. The intercept comes out at 0.299 rather than 0: the spread's sample mean over 1,000 rows of a slow-reverting series is not exactly its true mean (lecture 04 explains why). Regressing the other way gives a slope of 0.643, whose inverse 1.554 is a different hedge; the two slopes multiply to $\rho^2 = 0.9515$ exactly. Engle-Granger on the training rows says the pair is cointegrated, as planted.

Values that should worry you: a negative $\hat\beta$ for two assets you think move together (section 9), or a $\hat\beta$ that changes a lot when you move the training window by a few weeks (section 11).

**When it breaks / common mistakes.**

- Swapping the arguments of `np.polyfit` (or of `ols_hedge_ratio`): you get the slope of B on A, a different number.
- Fitting on the whole sample and then trading the same sample: look-ahead (section 10).
- Fitting on returns instead of levels: you get the ratio that hedges daily moves, which is not the ratio that makes the level stationary.
- Outliers: one bad print far from the line pulls the slope hard, because its residual is squared.

**Check your understanding.**

- Q2.1. In step 3, what does $\partial S / \partial \alpha = 0$ say about the residuals?
- Q2.2. Compute $\hat\beta$ by hand for $B = 1, 2, 3$ and $A = 2, 5, 5$.
- Q2.3. If $\rho = 0.9$, $\sigma_A = 18$ and $\sigma_B = 12$, what is $\hat\beta$?
- Q2.4. Why is the slope of B on A not $1/\hat\beta$ unless $\rho = \pm 1$?

## 3. The spread

**The problem.** Each price on its own is a random walk: on the planted pair, A's standard deviation over the 1,000 training rows is 18.1 and B's is 11.9, and neither has a level it returns to. There's nothing to trade there. The **spread** is the combination of the two that does have a level it returns to.

**Prerequisites.** Section 2 (the hedge ratio). Lectures 02a and 02b (stationarity, cointegration).

### Building it

Hold $+1$ unit of A and $-\hat\beta$ units of B. The value of that holding at row $t$ is

$$s_t = A_t - \hat\beta\,B_t$$

- $s_t$ is the **spread** at row $t$. Units: price units of A.
- $\hat\beta$ is the hedge ratio from section 2, fitted once on train and then held fixed.

Compare with the residual of section 2: $e_t = A_t - \hat\alpha - \hat\beta B_t = s_t - \hat\alpha$. So the spread **is** the regression residual plus the constant $\hat\alpha$. On the training rows its mean is exactly $\hat\alpha$ (the residuals sum to zero). We don't subtract $\hat\alpha$: the rolling mean in section 4 removes the level anyway, and keeping $s_t$ equal to the holding's value makes the PnL in section 7 come out right.

Why this particular $\hat\beta$: if A and B are **cointegrated** (lecture 02b), there's a ratio that makes $s_t$ stationary even though $A_t$ and $B_t$ are not. On the planted pair it's 1.5 by construction. Any other ratio leaves some of B's random walk in the spread: $A_t - \beta' B_t = s_t + (\hat\beta - \beta') B_t$, and the second term wanders.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $s_t$ | spread | $A_t - \hat\beta B_t$, value of $+1$ A and $-\hat\beta$ B | planted: mean 0.30, std 3.98 on train |
| $\hat\beta$ | hedge ratio | from section 2, fitted on train | 1.479 |
| $\hat\alpha$ | intercept | the spread's training mean | 0.299 |

**Nearest relative: the regression residual $e_t$.** The similarity is that they are the same series up to a constant, with the same standard deviation. The difference is that $e_t$ has mean exactly 0 on the fit rows, while $s_t$ has mean $\hat\alpha$, and $s_t$ is the value of an actual position you can hold.

**Worked example.** With the four rows from section 2 and $\hat\beta = 1.6$: $s = 15 - 16 = -1.0$, then $18 - 19.2 = -1.2$, $17 - 17.6 = -0.6$, $20 - 20.8 = -0.8$. Their mean is $-0.9 = \hat\alpha$.

```python
print("worked example spread:", signals.make_spread(small_a, small_b, 1.6).round(2).tolist())

train_spread = signals.make_spread(train["A"], train["B"], hedge_ratio)
test_spread = signals.make_spread(test["A"], test["B"], hedge_ratio)
print(f"planted pair: A std {train['A'].std():.1f}, B std {train['B'].std():.1f} on train")
print(f"spread on train: mean {train_spread.mean():.3f}, std {train_spread.std():.3f}")
print(f"spread on test:  mean {test_spread.mean():.3f}, std {test_spread.std():.3f}")
```

**The code.** `signals.make_spread(price_a, price_b, hedge_ratio)` checks the two prices line up, then returns `price_a - hedge_ratio * price_b`. If `hedge_ratio` is a Series (the rolling ratio of section 11), pandas multiplies row by row, matching on the index, so it first checks the Series has the same index as the prices; otherwise pandas would fill the mismatched rows with NaN.

**How to read the output.** The spread's std (about 4) is a quarter of B's (11.9) and less than a quarter of A's (18.1): most of the common random walk has cancelled. On the test rows the spread's mean is 2.04, not 0.30. The spread is stationary, but over 1,000 rows of a series with half-life 20 the sample mean still moves around. That's one reason the next section uses a **rolling** mean.

**When it breaks / common mistakes.** Using $A_t + \hat\beta B_t$ (section 9), using a ratio fitted on the test rows (section 10), and taking log returns of a spread, which fails because a spread can be negative.

**Check your understanding.**

- Q3.1. Show that the spread's mean over the training rows equals $\hat\alpha$.
- Q3.2. If the true hedge ratio is 1.5 and you use 1.4, what is left in the spread that wasn't there before?

## 4. Rolling mean and rolling standard deviation

**The problem.** To say the spread is "unusually high" you need its normal level and its normal size of wiggle. The full-sample mean uses the future (at row 300 it already averages rows 301 to 999), and on the planted pair the mean shifted from 0.30 on train to 2.04 on test. You need a mean and a standard deviation that, at each row, use only rows up to that row and keep up when the level moves.

**Prerequisites.** Lecture 00 (`.rolling`). Section 3.

### Step 1: the rolling mean

Average the last $w$ values, including the current one:

$$m_t = \frac{1}{w}\sum_{k=0}^{w-1} s_{t-k}$$

- $w$ is the **window**: how many rows go into each average (`window` in the code; 50 on the planted pair, 20 on the Algothon data).
- $k$ counts back from the current row: $k = 0$ is row $t$, $k = w - 1$ is the oldest row in the window.
- $m_t$ is the **rolling mean** at row $t$. Units: same as the spread.

Rows $t < w - 1$ don't have $w$ values yet, so $m_t$ is NaN there: the **warm-up**.

### Step 2: the rolling standard deviation

Over the same $w$ values, the sample standard deviation:

$$\sigma_t = \sqrt{\frac{1}{w-1}\sum_{k=0}^{w-1} \left(s_{t-k} - m_t\right)^2}$$

- $\sigma_t$ is the **rolling standard deviation** at row $t$. Units: same as the spread. (This $\sigma_t$ is a rolling statistic. The OU model in lecture 04 has a different $\sigma$, the size of one shock.)
- The divisor $w - 1$ instead of $w$ is the sample correction: the deviations are measured from $m_t$, which was computed from the same $w$ values, so they are on average a bit too small; dividing by $w - 1$ fixes the bias. pandas `.std()` uses $w - 1$ by default; numpy `np.std` uses $w$. On a window of 3 the two differ by a factor $\sqrt{3/2} = 1.22$.

### Step 3: the window trade-off

A small $w$ reacts fast to a level shift but is noisy (few values per average). A large $w$ is smooth but slow, and if $w$ is many half-lives long, it behaves like the full-sample mean. A common starting point is a window of a few half-lives of the spread.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $w$ | window | rows per rolling statistic | 50 (planted), 20 (Algothon) |
| $m_t$ | rolling mean | average of $s_{t-w+1}, \dots, s_t$ | follows the spread's level |
| $\sigma_t$ | rolling std | sample std of the same rows, divisor $w-1$ | around 3 on the planted test spread |

**Nearest relative: the exponential moving average** (`signals.ema`). The similarity is that both are averages of past values only, with no look-ahead. The difference is that the rolling mean gives equal weight $1/w$ to the last $w$ rows and zero to everything older, so a big value has a sudden effect when it enters and another when it leaves the window $w$ rows later. The EMA gives geometrically decaying weights with no cut-off, so there's no exit jump.

### Worked example by hand

Spread values 2, 4, 3, 9, 5 with $w = 3$.

| Row $t$ | window | $m_t$ | squared deviations | $\sigma_t$ |
|---|---|---|---|---|
| 0, 1 | not full | NaN | | NaN |
| 2 | 2, 4, 3 | 3 | 1, 1, 0: sum 2, divided by 2 is 1 | 1 |
| 3 | 4, 3, 9 | 16/3 = 5.333 | 1.778, 5.444, 13.444: sum 20.667, divided by 2 is 10.333 | 3.215 |
| 4 | 3, 9, 5 | 17/3 = 5.667 | 7.111, 11.111, 0.444: sum 18.667, divided by 2 is 9.333 | 3.055 |

```python
small_spread = pd.Series([2.0, 4.0, 3.0, 9.0, 5.0])
small_window = 3
display(pd.DataFrame({
    "spread": small_spread,
    "rolling mean": small_spread.rolling(small_window).mean(),
    "rolling std (pandas, divide by w-1)": small_spread.rolling(small_window).std(),
    "rolling std (divide by w)": small_spread.rolling(small_window).std(ddof=0),
}).round(3))
```

**The code.** There's no separate library function: `signals.zscore` and `signals.bollinger_bands` both compute `prices.rolling(window).mean()` and `prices.rolling(window).std()`. `.rolling(window)` makes, at each row, the block of that row and the `window - 1` rows before it; `.mean()` and `.std()` reduce each block to one number. Nothing after row $t$ is ever in the block at row $t$.

**How to read the output.** The first two rows are NaN (warm-up). The two std columns differ by the factor $\sqrt{2/3}$ on every row; the library uses the first.

**When it breaks / common mistakes.**

- `.rolling(window, center=True)`: the block is centred on row $t$, so it includes future rows. Never use it for signals.
- Comparing a rolling std from pandas with one from numpy without matching the divisor.
- Forgetting the warm-up: the first $w - 1$ rows have no signal and should not be counted in performance metrics.

**Check your understanding.**

- Q4.1. With $w = 50$, how many NaN rows does `rolling(50).mean()` produce at the start?
- Q4.2. Compute $m_t$ and $\sigma_t$ by hand for the window 1, 1, 4.
- Q4.3. Why does a rolling window of 1,000 rows on the planted pair behave almost like the full-sample mean?

## 5. The z-score

**The problem.** A spread 5 units above its rolling mean is huge if the spread usually wiggles by 1 and nothing if it usually wiggles by 20. You need one number that says how unusual the current value is, on the same scale for every pair: the distance from the mean in units of the standard deviation.

**Prerequisites.** Section 4.

### The formula

$$z_t = \frac{s_t - m_t}{\sigma_t}$$

- $z_t$ is the **rolling z-score** at row $t$. No units: the spread's units cancel between top and bottom.
- $s_t - m_t$ is how far the spread is from its recent average, in price units.
- Dividing by $\sigma_t$ rescales that distance to "how many typical wiggles". $z_t = 2$ means two rolling standard deviations above the rolling mean.

You divide by the std and not, say, the mean, because the mean of a spread can be 0 or negative (the planted spread's mean is near 0), so a percentage distance is meaningless. The std is always positive and has the spread's units, so the ratio is unit-free and defined.

If the spread were normally distributed with a fixed mean and std, $|z_t| > 2$ would happen on about 4.6% of rows. With a rolling mean and std, that number is only a rough guide (section 4 of lecture 04 measures how far off it is).

**A ceiling you might not expect.** Because $s_t$ itself is one of the $w$ values in the window, $|z_t|$ can never exceed $(w - 1)/\sqrt{w}$ (this is Samuelson's inequality). For $w = 3$ that's $2/\sqrt{3} = 1.155$; for $w = 5$ it's 1.789. So a window of 5 or less **can never reach** $z = 2$, and an entry rule at 2 never fires. You need $w \ge 7$ (ceiling 2.268).

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $z_t$ | rolling z-score | $(s_t - m_t)/\sigma_t$ | between about $-3$ and $3$ |
| $s_t$ | spread | section 3 | |
| $m_t$, $\sigma_t$ | rolling mean and std | section 4, same window $w$ | |

**Nearest relative: the OU z-score** $(s_t - \mu)/\sigma_{\text{eq}}$ of lecture 04 (and section 12 below). The similarity is the shape, a distance from a centre over a spread size. The difference is that the OU version uses a mean $\mu$ and std $\sigma_{\text{eq}}$ fitted once on train and then held constant; the rolling version re-estimates both on every row, so it adapts to level shifts but is noisier and has the ceiling above.

**Worked example.** From the table in section 4: row 2, $z = (3 - 3)/1 = 0$. Row 3, $z = (9 - 5.333)/3.215 = 1.141$, close to the ceiling 1.155 for $w = 3$, even though 9 is by far the biggest value. Row 4, $z = (5 - 5.667)/3.055 = -0.218$.

```python
print("worked example:", signals.zscore(small_spread, window=small_window).round(3).tolist())

for window_length in [3, 5, 7, 20, 50]:
    print(f"window {window_length:>2}: largest possible |z| = {(window_length - 1) / np.sqrt(window_length):.3f}")

# Check the ceiling on 10,000 rows of pure noise with a window of 3.
noise = pd.Series(np.random.default_rng(0).normal(size=10_000))
print(f"largest |z| seen on noise, window 3: {signals.zscore(noise, window=3).abs().max():.4f}")
```

**The code.** The body of `signals.zscore`, after checking the input is a pandas object and the window is a whole number $\ge 2$:

```python
rolling_mean = prices.rolling(window).mean()
rolling_std = prices.rolling(window).std()
return (prices - rolling_mean) / rolling_std
```

Three lines, one per symbol: $m_t$, $\sigma_t$, then $z_t$. The first `window - 1` rows come out NaN. If a window happens to be constant, $\sigma_t = 0$ and pandas returns `inf` or NaN for that row.

**How to read the output.** The worked example matches the table. On 10,000 rows of noise, window 3 never produced $|z|$ above 1.1547, the ceiling.

**When it breaks / common mistakes.**

- Windows too short for the threshold (the ceiling above).
- Trends: on a trending spread the rolling mean lags behind, so $z_t$ stays at one extreme for a long time and a "sell when $z > 2$" rule keeps selling into the trend.
- A constant patch (e.g. a stale price) gives $\sigma_t = 0$ and an infinite $z_t$.

**Check your understanding.**

- Q5.1. The spread is 7, its rolling mean 4 and its rolling std 1.5. What is $z_t$?
- Q5.2. Can a window of 6 rows ever produce $z_t = 2.1$?
- Q5.3. Why is a percentage distance from the mean a bad choice for a spread?

## 6. Bollinger bands

**The problem.** Traders draw the z-score rule on a price chart, as two lines around the spread. That picture is the **Bollinger bands**. You need to know that the bands and the z-score are one rule, so you can move between the chart and the code without changing the strategy.

**Prerequisites.** Sections 4 and 5.

### The bands

$$\text{upper}_t = m_t + k\,\sigma_t, \qquad \text{lower}_t = m_t - k\,\sigma_t$$

- $k$ is the band width in standard deviations (`n_std` in the code, 2 here).
- $m_t$ is the middle band; $\sigma_t$ is the rolling std, same window $w$ as the mean.

### Why they're the same as a z-score threshold

Start from "the spread is above the upper band" and do the same thing to both sides:

$$\begin{aligned}
s_t &> m_t + k\,\sigma_t \\
s_t - m_t &> k\,\sigma_t && \text{subtract } m_t \text{ from both sides} \\
\frac{s_t - m_t}{\sigma_t} &> k && \text{divide by } \sigma_t \text{, which is positive, so the inequality keeps its direction} \\
z_t &> k && \text{the left side is the definition of } z_t
\end{aligned}$$

Every step can be reversed, so the two statements are true on exactly the same rows, and the same holds for the lower band and $z_t < -k$.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $\text{upper}_t$, $\text{lower}_t$ | Bollinger bands | $m_t \pm k\,\sigma_t$ | |
| $k$ | band width | number of rolling stds | 2 |

**Nearest relative: the z-score.** The similarity is that they give identical trading signals. The difference is that the bands are in the spread's price units (you can draw them on the spread chart), while the z-score is unit-free (you can use one threshold for every pair).

**Worked example.** Section 4, row 3: $m = 5.333$, $\sigma = 3.215$, so the upper band is $5.333 + 2 \cdot 3.215 = 11.76$. The spread is 9, below the band, and $z = 1.141 < 2$: both say "not unusual".

```python
display(signals.bollinger_bands(small_spread, window=small_window, n_std=2.0).round(3))

window = 50
bands = signals.bollinger_bands(test_spread, window=window, n_std=2.0)
test_zscore = signals.zscore(test_spread, window)
print(f"test rows above the upper band: {(test_spread > bands['upper']).sum()}   rows with z > 2: {(test_zscore > 2).sum()}")
print(f"test rows below the lower band: {(test_spread < bands['lower']).sum()}   rows with z < -2: {(test_zscore < -2).sum()}")
print(f"share of scored rows with |z| > 2: {(test_zscore.abs() > 2).sum() / test_zscore.notna().sum():.3f}")
```

```python
figure, charts = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
test[["A", "B"]].plot(ax=charts[0], title="Test period: the two prices wander off together", lw=0.8)
test_spread.plot(ax=charts[1], color="k", lw=0.7, label="spread A - beta * B")
bands.plot(ax=charts[1], style=["--", ":", ":"], color=["tab:blue", "tab:red", "tab:green"], lw=1)
charts[1].set_title("The spread and its Bollinger bands (window 50, 2 std)")
charts[1].legend(loc="upper left", fontsize=8)
plt.tight_layout();
```

**The code.** `signals.bollinger_bands` computes the same `rolling(window).mean()` and `rolling(window).std()` as `zscore`, then returns a DataFrame with columns `middle`, `upper` and `lower`. It refuses `n_std <= 0`.

**How to read the output.** The counts match row for row: 51 rows above the upper band and 51 rows with $z > 2$; 39 below and 39 under $-2$. About 9% of scored rows have $|z| > 2$, about twice the 4.6% a fixed normal distribution would give. The rolling mean follows the spread part of the way, and the rolling std over 50 rows underestimates how far a half-life-20 spread strays, so the z-score is more often extreme. In the chart, the top panel shows two random walks, which give nothing to trade on their own, while the bottom panel shows the spread moving outside the bands and coming back.

**When it breaks / common mistakes.** The same as for the z-score, because the bands are built from the same rolling mean and std: trends, windows that are too short, and constant patches.

**Check your understanding.**

- Q6.1. In the derivation, which step would flip the inequality if $\sigma_t$ were negative, and why can't that happen?
- Q6.2. The middle band is 10, the rolling std 0.5 and $k = 2$. The spread is 10.8. Is it outside the bands? What's $z_t$?

## 7. The entry/exit state machine

**The problem.** "Short when $z_t > 2$" says when to open a trade but not when to close it. The memoryless rule "short while $z_t > 2$, flat otherwise" closes the moment $z_t$ dips back to 1.99, and reopens at 2.01. On the planted test period that rule opens 38 trades; the rule below opens 21 for the same entry level and holds each one until the spread has actually come back. Every extra open and close pays the cost twice.

**Prerequisites.** Section 5.

### Step 1: a state

Give the strategy a memory: the **state** $q_t$, the position in the spread at row $t$.

- $q_t = +1$: long the spread (long A, short B).
- $q_t = -1$: short the spread.
- $q_t = 0$: flat.

### Step 2: two thresholds

- $z_{\text{entry}}$ (`entry_z`, 2 here): open a trade when $|z_t|$ goes beyond it.
- $z_{\text{exit}}$ (`exit_z`, 0.5 here): close the trade when $z_t$ comes back inside it.

They must satisfy $z_{\text{entry}} > z_{\text{exit}} \ge 0$. With $z_{\text{exit}} \ge z_{\text{entry}}$ the close condition is already true at the moment of opening; `pairs_bollinger` raises a ValueError for that.

### Step 3: the transition rule

The new state depends on the previous state and the current score:

$$q_t = \begin{cases}
-1 & \text{if } q_{t-1} = 0 \text{ and } z_t > z_{\text{entry}} \\
+1 & \text{if } q_{t-1} = 0 \text{ and } z_t < -z_{\text{entry}} \\
0 & \text{if } q_{t-1} = -1 \text{ and } -z_{\text{entry}} \le z_t \le z_{\text{exit}} \\
0 & \text{if } q_{t-1} = +1 \text{ and } -z_{\text{exit}} \le z_t \le z_{\text{entry}} \\
+1 & \text{if } q_{t-1} = -1 \text{ and } z_t < -z_{\text{entry}} \quad \text{(flip)} \\
-1 & \text{if } q_{t-1} = +1 \text{ and } z_t > z_{\text{entry}} \quad \text{(flip)} \\
q_{t-1} & \text{otherwise (hold)}
\end{cases}$$

The "otherwise" row is the memory: for $z_t$ between $z_{\text{exit}}$ and $z_{\text{entry}}$ the answer depends on $q_{t-1}$. A rule with a finite set of states and transitions like this is a **state machine**. Two different thresholds for "on" and "off" are called **hysteresis**. A NaN score (warm-up) keeps the previous state, which starts at 0.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $q_t$ | state | position in spreads, $-1$, $0$ or $+1$ | |
| $z_{\text{entry}}$ | entry threshold | open beyond this $\lvert z \rvert$ | 2 |
| $z_{\text{exit}}$ | exit threshold | close inside this $\lvert z \rvert$ | 0.5 |

**Nearest relative: the memoryless threshold rule** $q_t = -\mathrm{sign}(z_t)$ if $|z_t| > z_{\text{entry}}$, else 0. Similarity: both open at the same level. Difference: the memoryless rule is a function of $z_t$ alone, so it closes as soon as $|z_t|$ drops below $z_{\text{entry}}$; the state machine is a function of $z_t$ and $q_{t-1}$, so it holds until the exit level.

### Worked example, row by row

$z_{\text{entry}} = 2$, $z_{\text{exit}} = 0.5$, start flat.

| Row | $z_t$ | $q_{t-1}$ | Which case | $q_t$ |
|---|---|---|---|---|
| 0 | 0.0 | 0 | flat, $\lvert z \rvert < 2$: hold | 0 |
| 1 | 2.5 | 0 | flat and $2.5 > 2$: open short | $-1$ |
| 2 | 1.0 | $-1$ | short, $1.0$ is above $0.5$: hold | $-1$ |
| 3 | 0.3 | $-1$ | short and $0.3 \le 0.5$: close | 0 |
| 4 | $-2.5$ | 0 | flat and $-2.5 < -2$: open long | $+1$ |
| 5 | $-1.0$ | $+1$ | long, $-1.0$ is below $-0.5$: hold | $+1$ |
| 6 | 2.2 | $+1$ | long and $2.2 > 2$: flip to short | $-1$ |
| 7 | $-2.1$ | $-1$ | short and $-2.1 < -2$: flip to long | $+1$ |
| 8 | $-0.2$ | $+1$ | long and $-0.2 \ge -0.5$: close | 0 |

```python
score = pd.Series([0.0, 2.5, 1.0, 0.3, -2.5, -1.0, 2.2, -2.1, -0.2])
pd.DataFrame({"z": score, "state": strategies.band_state_machine(score, entry=2.0, exit=0.5)}).T
```

**The code.** The main part of `strategies.band_state_machine` is a plain loop over the rows, one `if` per case of the transition rule:

```python
state = 0.0  # we start flat
for step, current_score in enumerate(score_values):
    if np.isnan(current_score):
        pass  # no score yet (warm-up) or a gap: keep the state we had
    elif state == 0.0:
        if current_score > entry:
            state = -1.0  # too high: short it
        elif current_score < -entry:
            state = 1.0  # too low: buy it
    elif state == -1.0:
        if current_score < -entry:
            state = 1.0  # overshot from too high to too low in one go: flip
        elif current_score <= exit:
            state = 0.0  # came back down: close the short
    ...                  # the long case mirrors the short case
    states[step] = state
```

`state` is $q_{t-1}$ on entry to the loop body and $q_t$ after it. A loop is slower than a vectorised pandas expression, but each row only reads the current score and the previous state, so you can see that nothing from a later row gets in.

Now on the planted test spread, against the memoryless rule:

```python
state_machine = strategies.band_state_machine(test_zscore, entry=2.0, exit=0.5)
memoryless = pd.Series(np.where(test_zscore > 2, -1.0, np.where(test_zscore < -2, 1.0, 0.0)), index=test_zscore.index)


def count_trades(states):
    # A trade opens on every row where the state goes from 0 to non-zero.
    return int(((states != 0) & (states.shift(1, fill_value=0) == 0)).sum())


print(f"trades opened: state machine {count_trades(state_machine)}, memoryless rule {count_trades(memoryless)}")
print(f"rows in a trade: state machine {(state_machine != 0).sum()}, memoryless rule {(memoryless != 0).sum()}")
```

**How to read the output.** With the same entry level the memoryless rule opens 38 trades and is in a trade on only 90 rows (exactly the 51 + 39 rows beyond the bands); the state machine opens 21 trades and stays in for 299 rows, until the spread has come back to within 0.5 std of its mean. The extra rows in the trade are where the profit is made: the spread's move from 2 back to 0.5 std.

**When it breaks / common mistakes.**

- No stop-loss. If the relationship breaks, $z_t$ can stay beyond the entry level forever and the machine holds the losing trade forever. Decide what "broken" means before you trade.
- $z_{\text{exit}}$ negative, or $\ge z_{\text{entry}}$. The library refuses both.
- Vectorising it wrong: `np.where` on $z_t$ alone gives the memoryless rule, not this one. The memory needs either a loop or a forward-fill trick.

**Check your understanding.**

- Q7.1. Run the machine by hand on $z = 0, 2.1, 1.9, 0.6, 0.4$ with entry 2 and exit 0.5.
- Q7.2. Why does the memoryless rule spend exactly as many rows in a trade as there are rows beyond the bands?
- Q7.3. What does an exit of 0 mean in words?

## 8. Position sizing: what "long 1 spread" means in shares

**The problem.** The state machine says $+1$, $-1$ or $0$. An order to the exchange needs a number of shares of A and of B. You need the conversion, and you need to see that the PnL of those two share positions is exactly the change in the spread, otherwise the z-score you traded on isn't the thing you're making money from.

**Prerequisites.** Sections 3 and 7.

### From state to shares

Choose a size $u$, the number of spreads per trade (`units` in the code, default 1). The positions are

$$\text{shares of A}_t = u\,q_t, \qquad \text{shares of B}_t = -\hat\beta\,u\,q_t$$

So **long 1 spread** ($u = 1$, $q_t = +1$) is long 1 share of A and short $\hat\beta$ shares of B; on the planted pair, $+1$ A and $-1.479$ B. With $u = 100$: $+100$ A and $-147.9$ B. Shares usually come in whole units, so in practice you round the B leg, which leaves a small unhedged remainder.

### Why the PnL is the change in the spread

Hold those positions from row $t$ to row $t+1$. The PnL is units times price change, leg by leg:

$$\begin{aligned}
\text{PnL}_{t+1} &= u\,q_t\,(A_{t+1} - A_t) - \hat\beta\,u\,q_t\,(B_{t+1} - B_t) \\
&= u\,q_t\,\big[(A_{t+1} - \hat\beta B_{t+1}) - (A_t - \hat\beta B_t)\big] && \text{factor out } u\,q_t \text{ and regroup by row} \\
&= u\,q_t\,(s_{t+1} - s_t) && \text{definition of the spread}
\end{aligned}$$

The regrouping needs $\hat\beta$ to be the same number on both rows. With a rolling hedge ratio (section 11) it isn't, and the identity only holds approximately.

### How much money is in it

The **net** cash value of the position is $u\,q_t\,(A_t - \hat\beta B_t) = u\,q_t\,s_t$: the spread's own value, which is small when $A_t \approx \hat\beta B_t$. The **gross** value, the money tied up in both legs, is $u\,(A_t + |\hat\beta| B_t)$. Costs are charged on the gross value traded, and section 13 measures returns as PnL divided by the gross value of one spread.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $u$ | size | spreads per trade | 1 |
| $u\,q_t$ | A position | shares of A | $-1$, 0 or $+1$ |
| $-\hat\beta\,u\,q_t$ | B position | shares of B | $\pm 1.479$ or 0 |
| $\text{PnL}_{t+1}$ | one-row PnL | $u\,q_t\,(s_{t+1} - s_t)$ | price units |

**Nearest relative: dollar-neutral sizing**, which picks the B position so the two legs have equal cash value: $B$ shares $= -A_t / B_t$ per share of A. Similarity: both are long one leg and short the other. Difference: dollar-neutral sizing makes the net cash zero but its PnL is not the change in $s_t$, so it trades a different series from the one you tested for stationarity. Unit sizing with $\hat\beta$ keeps the PnL equal to $\Delta s_t$.

### Worked example by hand

$\hat\beta = 1.5$, $u = 1$, long the spread on every row. Prices: A $= 150, 152, 149$, B $= 100, 101, 100$. The spread is $s = 150 - 150 = 0$, then $152 - 151.5 = 0.5$, then $149 - 150 = -1$.

| Move | A leg: $+1 \cdot \Delta A$ | B leg: $-1.5 \cdot \Delta B$ | total | $\Delta s$ |
|---|---|---|---|---|
| row 0 to 1 | $+2$ | $-1.5$ | $+0.5$ | $+0.5$ |
| row 1 to 2 | $-3$ | $+1.5$ | $-1.5$ | $-1.5$ |

The gross value on row 0 is $150 + 1.5 \cdot 100 = 300$, so entering at 1 basis point (bp, 0.01%) of cost costs $300 \cdot 0.0001 = 0.03$.

```python
small_prices = pd.DataFrame({"A": [150.0, 152.0, 149.0], "B": [100.0, 101.0, 100.0]})
small_positions = pd.DataFrame({"A": [1.0, 1.0, 1.0], "B": [-1.5, -1.5, -1.5]})
small_result = backtest.run_backtest(small_prices, small_positions, cost_bps=1)
display(small_result[["gross_pnl", "cost", "pnl"]].round(3))
print("change in spread:", signals.make_spread(small_prices["A"], small_prices["B"], 1.5).diff().tolist())
```

**The code.** `strategies.pairs_bollinger` chains everything so far. After its checks, the body is:

```python
spread = signals.make_spread(prices[asset_a], prices[asset_b], hedge_ratio)   # section 3
spread_zscore = signals.zscore(spread, window)                                # sections 4-5
spread_units = band_state_machine(spread_zscore, entry_z, exit_z) * units      # section 7, times u
positions = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
positions[asset_a] = spread_units                                              # u * q_t shares of A
positions[asset_b] = (-hedge_ratio * spread_units).fillna(0.0)                 # -beta * u * q_t shares of B
```

The `fillna(0.0)` covers a rolling hedge ratio that is still NaN in its warm-up. `backtest.run_backtest` then shifts the positions down one row (`target_units.shift(1)`), so the state decided at row $t$ earns the move from $t$ to $t + 1$, which is the $q_t$ in the PnL formula. Row 0 holds nothing, which is why the worked example's row 0 has zero gross PnL and only the entry cost.

Now we run the whole thing on the planted pair, with the hedge ratio fitted on **train**:

```python
positions = strategies.pairs_bollinger(test, "A", "B", hedge_ratio=hedge_ratio, window=window, entry_z=2.0, exit_z=0.5)

figure, charts = plt.subplots(2, 1, figsize=(10, 4.5), sharex=True)
test_zscore.plot(ax=charts[0], lw=0.7, title="z-score of the spread")
for level, style in [(2, "--"), (-2, "--"), (0.5, ":"), (-0.5, ":")]:
    charts[0].axhline(level, color="k", ls=style, lw=0.8)
positions.plot(ax=charts[1], drawstyle="steps-post", title="Target positions (shares)")
plt.tight_layout()
print("rows long the spread:", (positions["A"] > 0).sum(), "  rows short:", (positions["A"] < 0).sum(),
      "  rows flat:", (positions["A"] == 0).sum())
print("B position when long 1 spread:", positions.loc[positions["A"] > 0, "B"].iloc[0].round(3))
```

```python
result = backtest.run_backtest(test, positions, cost_bps=1)
held_spreads = positions["A"].shift(1).fillna(0.0)
print("leg-by-leg gross PnL equals held spreads times the change in spread:",
      np.allclose(result["gross_pnl"], held_spreads * test_spread.diff().fillna(0.0)))

metrics = backtest.performance_metrics(result["pnl"].iloc[window:])   # skip the warm-up rows
result["equity"].plot(figsize=(10, 3), title="Test-period equity, 1 bp costs")
pd.Series(metrics).round(3).to_frame("value")
```

**How to read the output.** The worked example gives $+0.5$ and $-1.5$ of gross PnL, matching the change in spread, and the 0.03 entry cost on row 0. On the planted pair the B position is $-1.479$ whenever A is $+1$, and the leg-by-leg PnL equals held spreads times $\Delta s_t$ on every row.

The metrics (all on the 950 test rows after the warm-up, PnL in price units for one spread):

- `total_pnl` 49.79: the sum of the per-row PnL after costs.
- `sharpe` 1.468: mean PnL over its std, times $\sqrt{252}$. The $\sqrt{252}$ treats one row as one trading day; lecture 06 derives it.
- `max_drawdown` 7.90: the biggest fall of equity from a previous peak.
- `hit_rate` 0.533: the share of non-zero PnL rows that were positive.

It makes money out of sample, which it should, because we planted the edge. A Sharpe around 1 to 1.5 is what a real, clean edge looks like after a rolling z-score that lags the spread, so if you see 5, look for a bug.

**When it breaks / common mistakes.**

- Forgetting the B leg's minus sign, or using $1/\hat\beta$ for it.
- Measuring a pair's return as PnL over the net value $s_t$: it can be near 0, so the "return" explodes. Use the gross value.
- Counting the warm-up rows in the metrics.

**Check your understanding.**

- Q8.1. $\hat\beta = 0.8$, $u = 50$, short the spread. How many shares of A and of B?
- Q8.2. In the worked example, what would the two PnL rows be if you were short the spread instead?
- Q8.3. Why does the PnL identity need $\hat\beta$ to be constant?

## 9. The wrong-sign hedge

**The problem.** The old IMC Prosperity code had a pair trade on CROISSANTS and DJEMBES. The cointegration vector (the mix of the two that is stationary, from the Johansen test of lecture 05) said the stationary combination was

$$1 \cdot \text{CROISSANTS} - 1.687 \cdot \text{DJEMBES}$$

but the code computed `hedge_ratio = abs(c_0 / c_1)` and then `spread = CROISSANTS + hedge_ratio * DJEMBES`. Two mistakes: the ratio was flipped (0.593 instead of 1.687) and the **minus became a plus**. That "spread" was essentially the sum of two random walks, which never comes back, so the strategy sat on one side the whole time.

**Prerequisites.** Sections 3 and 8.

### Why a plus sign destroys the spread

Look at the variance. For any two series, $\mathrm{Var}(A + cB) = \mathrm{Var}(A) + c^2\,\mathrm{Var}(B) + 2c\,\mathrm{Cov}(A, B)$. With the right sign, $c = -\hat\beta$, the covariance term is $-2\hat\beta\,\mathrm{Cov}(A,B)$: it is negative for a positively related pair, and with $\hat\beta = \mathrm{Cov}/\mathrm{Var}(B)$ it cancels as much of A's variance as a straight line can. With the wrong sign, $c = +\hat\beta$, the covariance term is **added**: the "spread" has more variance than A on its own. In the planted pair, $A + \hat\beta B = 2 \cdot 1.5\,B + \text{spread}$ roughly, a scaled copy of B's random walk.

The rule to remember: **for two assets that move together, the hedge ratio is positive, and you're long one leg and short the other.** If both legs have the same sign, you've built a bet on the market, not a spread.

**Nearest relative: a basket.** A position long both assets is a basket (lecture 05). Similarity: both are linear combinations of prices. Difference: a basket's weights are chosen to track a market, so it carries the common random walk; a spread's weights are chosen to cancel it.

Let's make the mistake on purpose by passing $-\hat\beta$, so the "spread" is $A + \hat\beta B$.

```python
wrong_spread = signals.make_spread(test["A"], test["B"], -hedge_ratio)
print(f"std on test: right spread {test_spread.std():.2f}, wrong-sign spread {wrong_spread.std():.2f}")
print(f"ADF p-value on test: right spread {stats_tests.adf_test(test_spread)['p_value']:.4f}, "
      f"wrong-sign spread {stats_tests.adf_test(wrong_spread)['p_value']:.2f}")

wrong_positions = strategies.pairs_bollinger(test, "A", "B", hedge_ratio=-hedge_ratio, window=window)
wrong_result = backtest.run_backtest(test, wrong_positions, cost_bps=1)

figure, charts = plt.subplots(1, 2, figsize=(11, 3.2))
pd.DataFrame({"correct: A - beta * B": test_spread, "wrong sign: A + beta * B": wrong_spread}).plot(
    ax=charts[0], subplots=False, secondary_y="wrong sign: A + beta * B", lw=0.8, title="The two 'spreads'")
pd.DataFrame({"right sign": result["equity"], "wrong sign": wrong_result["equity"]}).plot(ax=charts[1], title="Equity")
plt.tight_layout()

pd.DataFrame({
    "right sign": backtest.performance_metrics(result["pnl"].iloc[window:]),
    "wrong sign": backtest.performance_metrics(wrong_result["pnl"].iloc[window:]),
}).loc[["total_pnl", "sharpe", "max_drawdown", "hit_rate"]].round(2)
```

One seed is one draw, so here is the same comparison on ten different planted pairs:

```python
seed_rows = []
for seed in range(10):
    seed_pair = data.cointegrated_pair(2000, hedge_ratio=1.5, half_life=20, seed=seed)
    seed_train, seed_test = validation.train_test_split_time(seed_pair, train_frac=0.5)
    seed_hedge = signals.ols_hedge_ratio(seed_train["A"], seed_train["B"])
    seed_metrics = {}
    for label, sign in [("right", 1.0), ("wrong", -1.0)]:
        seed_positions = strategies.pairs_bollinger(seed_test, "A", "B", hedge_ratio=sign * seed_hedge, window=window)
        seed_pnl = backtest.run_backtest(seed_test, seed_positions, cost_bps=1)["pnl"].iloc[window:]
        seed_metrics[label] = backtest.performance_metrics(seed_pnl)
    seed_rows.append({
        "seed": seed,
        "sharpe right": seed_metrics["right"]["sharpe"],
        "sharpe wrong": seed_metrics["wrong"]["sharpe"],
        "drawdown wrong / right": seed_metrics["wrong"]["max_drawdown"] / seed_metrics["right"]["max_drawdown"],
    })
seed_table = pd.DataFrame(seed_rows).set_index("seed")
print(f"wrong sign has the lower Sharpe on {(seed_table['sharpe wrong'] < seed_table['sharpe right']).sum()} of 10 seeds")
seed_table.round(2).T
```

**How to read the output.** On seed 0 the wrong-sign "spread" has a std of 36.6 against 3.57, and ADF can't reject a random walk for it (p about 0.72) while the right spread rejects strongly. The strategy loses 12.91 with a drawdown of 90.99, against a gain of 49.79 with a drawdown of 7.90. Over ten seeds the result is luck: the wrong sign even makes money on some seeds, but its drawdown is 2.6 to 18.9 times bigger, and its Sharpe is lower on 9 of the 10 (seed 9 is the exception). A strategy whose result depends on the seed this much has no edge.

**When it breaks / common mistakes.** Taking `abs()` of a ratio "to be safe". Reading a cointegration vector $(c_A, c_B)$ and forgetting the hedge ratio is $-c_B / c_A$, sign included.

**Check your understanding.**

- Q9.1. A Johansen vector is $(1, -1.687)$. What is the hedge ratio, and what is the spread?
- Q9.2. Using the variance formula, why does $A + \hat\beta B$ have a bigger variance than $A$ when $\mathrm{Cov}(A, B) > 0$?

## 10. Look-ahead in the hedge ratio

**The problem.** `pairs_bollinger(..., hedge_ratio=None)` fits $\hat\beta$ on whatever prices you hand it. If you hand it the test period, the ratio is chosen knowing the test prices, which is **look-ahead**: using information you wouldn't have had at the time of the trade. The backtest then looks better than any strategy you could have run.

**Prerequisites.** Sections 2 and 8.

### Why it biases the result upward

OLS picks the $\hat\beta$ that makes the residuals' sum of squares on the fit rows as small as possible (section 2). The spread on those rows is the residual plus a constant, so the test-fitted ratio is, by construction, the one that makes the test spread as tight around its own mean as any straight-line hedge can. A tighter, more mean-reverting spread on exactly the rows you score is a better backtest that no one could have traded.

**Nearest relative: overfitting a parameter.** Similarity: both choose a number using the rows that are then used to judge it. Difference: overfitting is usually about choosing among many settings (lecture 07); this is one number fitted once, and the bias comes from the fit itself, not from a search.

```python
test_fitted_ratio = signals.ols_hedge_ratio(test["A"], test["B"])
print(f"fitted on train:             {hedge_ratio:.3f}")
print(f"fitted on test (look-ahead): {test_fitted_ratio:.3f}")
peeking = strategies.pairs_bollinger(test, "A", "B", hedge_ratio=None, window=window)
print(f"test PnL, train hedge: {result['pnl'].sum():.1f}   test PnL, test-fitted hedge: "
      f"{backtest.run_backtest(test, peeking, cost_bps=1)['pnl'].sum():.1f}")
```

**How to read the output.** On this clean planted pair both ratios land near 1.5 (1.479 and 1.441), and still the peeking version makes 58.6 against 49.8 on the same rows, which is a sixth more from a 0.04 change in the ratio. On real data the in-sample ratio can be far from anything you'd have known at the time, and the gap is bigger. **Fit on train, pass the number in.** Or use a rolling ratio that only uses past rows (next section).

**When it breaks / common mistakes.** `hedge_ratio=None` in any backtest you intend to believe. Fitting the ratio on train plus test "to use all the data".

**Check your understanding.**

- Q10.1. Why does the test-fitted ratio give the smallest possible sum of squared spread deviations on the test rows, among all fixed ratios?
- Q10.2. Name two other numbers in this lecture that would be look-ahead if fitted on the test rows.

## 11. Rolling hedge ratio

**The problem.** One ratio fitted on train goes stale if the relationship drifts, and fitting on test is look-ahead. A middle ground is to re-fit $\hat\beta$ at every row on the last $w_\beta$ rows only.

**Prerequisites.** Sections 2 and 4.

### The formula

Apply section 2's result to a rolling window:

$$\hat\beta_t = \frac{\mathrm{Cov}_{w_\beta}(A, B)_t}{\mathrm{Var}_{w_\beta}(B)_t}$$

- $w_\beta$ is the hedge window (`window` in `signals.rolling_hedge_ratio`, 100 here). It is not the same as the z-score window $w$.
- $\mathrm{Cov}_{w_\beta}(A,B)_t$ and $\mathrm{Var}_{w_\beta}(B)_t$ are the sample covariance and variance over rows $t - w_\beta + 1$ to $t$.
- $\hat\beta_t$ is a new hedge ratio on every row; the first $w_\beta - 1$ rows are NaN.

The spread becomes $s_t = A_t - \hat\beta_t B_t$, with the ratio changing row by row.

### What it costs

- **Noise.** A regression on 100 rows of a pair whose spread has half-life 20 has only a few independent round trips to learn from. On the planted test period below, $\hat\beta_t$ swings between about 0.5 and 2.2 around a truth of 1.5.
- **Turnover.** The B position $-\hat\beta_t\,u\,q_t$ changes on every row you're in a trade, so you pay costs on rebalancing B even when the state doesn't change.
- **The PnL identity of section 8 no longer holds exactly**, because $\hat\beta$ differs between row $t$ and row $t+1$.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $w_\beta$ | hedge window | rows per rolling regression | 100 |
| $\hat\beta_t$ | rolling hedge ratio | covariance over variance on the last $w_\beta$ rows | 0.52 to 2.19 on the planted test rows |

**Nearest relative: the fixed train ratio.** Similarity: both are OLS slopes using only past data. Difference: the fixed ratio uses one long block (1,000 rows, so a small std error, but it never updates); the rolling ratio uses a short block that moves (it adapts to drift but is much noisier). A longer $w_\beta$ trades adaptivity for precision: below, going from 100 to 300 rows halves the std of $\hat\beta_t$.

### Worked example by hand

$A = 15, 18, 17, 20$ and $B = 10, 12, 11, 13$ with $w_\beta = 3$. Row 2 uses rows 0 to 2: $\bar B = 11$, $\bar A = 50/3$; deviations $b = -1, 1, 0$ and $a = -1.667, 1.333, 0.333$; $\sum b a = 1.667 + 1.333 + 0 = 3$, $\sum b^2 = 2$, so $\hat\beta_2 = 1.5$. Row 3 uses rows 1 to 3: $\bar B = 12$, $\bar A = 55/3$; $b = 0, -1, 1$, $a = -0.333, -1.333, 1.667$; $\sum b a = 0 + 1.333 + 1.667 = 3$, $\sum b^2 = 2$, so $\hat\beta_3 = 1.5$.

```python
print("worked example:", signals.rolling_hedge_ratio(small_a, small_b, window=3).round(3).tolist())

rolling_ratios = signals.rolling_hedge_ratio(pair["A"], pair["B"], window=100)
test_part = rolling_ratios.iloc[len(train):]
print(f"rolling ratio (window 100) on the test rows: mean {test_part.mean():.2f}, std {test_part.std():.2f}, "
      f"min {test_part.min():.2f}, max {test_part.max():.2f}")
longer_window_std = signals.rolling_hedge_ratio(pair["A"], pair["B"], window=300).iloc[len(train):].std()
print(f"std with window 300: {longer_window_std:.2f}")

chart = rolling_ratios.plot(figsize=(10, 2.8), lw=0.8, label="rolling ratio, window 100")
chart.axhline(1.5, color="k", ls="--", lw=0.8, label="true 1.5")
chart.axhline(hedge_ratio, color="tab:red", lw=0.8, label="fixed, fitted on train")
chart.set_title("Rolling hedge ratio on the planted pair")
chart.legend(fontsize=8);
```

**The code.** The body of `signals.rolling_hedge_ratio` after its checks:

```python
rolling_covariance = price_a.rolling(window).cov(price_b)
rolling_variance = price_b.rolling(window).var()
hedge_ratios = rolling_covariance / rolling_variance
```

This is section 2's covariance-over-variance formula, applied to each block of `window` rows. pandas `.rolling(window).cov(other)` computes the sample covariance of the two series over the same block. Passing the resulting Series as `hedge_ratio` to `pairs_bollinger` makes `make_spread` use row $t$'s ratio at row $t$.

**How to read the output.** The worked example gives NaN, NaN, 1.5, 1.5. On the planted pair the rolling ratio has mean 1.33 on the test rows (below the true 1.5) and swings from 0.52 to 2.19; the fixed train ratio 1.479 is much closer to the truth here, because the planted relationship never drifts. Window 300 cuts the std from 0.33 to 0.15. On a pair whose relationship really drifts, the comparison can go the other way, so it has to be checked on the data for each pair. Section 13 uses the rolling ratio for walk-forward, where a fixed ratio isn't available for the early folds.

**When it breaks / common mistakes.** A short $w_\beta$ fits the noise: the rolling regression absorbs part of the spread's own swings into $\hat\beta_t$, so the spread looks more mean-reverting than any fixed hedge would make it. Another mistake is forgetting the extra B-leg turnover in the cost estimate.

**Check your understanding.**

- Q11.1. Why is $\hat\beta_t$ NaN for the first $w_\beta - 1$ rows?
- Q11.2. Which way does a longer $w_\beta$ move the noise and the speed of adaptation?

## 12. Constant OU bands instead of rolling ones

**The problem.** The rolling z-score re-estimates the mean and std on every row, which makes it noisy (section 6 found $|z| > 2$ on 9% of rows instead of 4.6%). If the spread really has one fixed mean, you can estimate it once on train and hold it constant. Lecture 04 builds the Ornstein-Uhlenbeck (OU) model that gives those constants; here we only use them.

**Prerequisites.** Sections 5 and 7. Lecture 04 for the derivations.

$$z_t = \frac{s_t - \mu}{\sigma_{\text{eq}}}$$

- $\mu$ is the level the OU model says the spread is pulled back to (`ou_fit["mean"]`), fitted on train.
- $\sigma_{\text{eq}}$ is the spread's long-run (equilibrium) standard deviation from the same fit (`ou_fit["equilibrium_std"]`).

Both are fixed numbers, so the bands don't move. `strategies.pairs_ou` has the same body as `pairs_bollinger` with one line changed: `ou.ou_zscore(spread, ou_fit)` instead of `signals.zscore(spread, window)`. We close when the spread crosses the mean (`exit_std=0`).

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $\mu$ | OU mean | the fitted long-run level of the spread, from train | 0.225 |
| $\sigma_{\text{eq}}$ | equilibrium std | the spread's long-run std implied by the OU fit | 3.983 |
| $z_t$ | OU z-score | $(s_t - \mu)/\sigma_{\text{eq}}$ | unbounded |

**Nearest relative: the rolling z-score.** Similarity: same state machine, same positions per state. Difference: the centre and the scale are constants from train, not rolling statistics.

```python
ou_fit = ou.fit_ou(train_spread)
print({name: round(value, 3) for name, value in ou_fit.items()})

ou_positions = strategies.pairs_ou(test, "A", "B", hedge_ratio, ou_fit, entry_std=2.0, exit_std=0.0)
ou_result = backtest.run_backtest(test, ou_positions, cost_bps=1)
pd.DataFrame({
    "Bollinger (rolling)": backtest.performance_metrics(result["pnl"].iloc[window:]),
    "OU (constant)": backtest.performance_metrics(ou_result["pnl"].iloc[window:]),
}).loc[["total_pnl", "sharpe", "max_drawdown"]].round(2)
```

**How to read the output.** The fitted half-life is 21.9, close to the planted 20. Both band types make money, because the planted spread really has one fixed mean. The OU version made less on this seed (22.49 against 49.79): it waits for the spread to cross the mean before closing, so it does fewer round trips, and the test spread's mean (2.04) sits above the train mean $\mu$ (0.23), so the constant bands are off-centre for the whole test period. That's the general risk on real data: if the mean shifts after the fit, constant bands never notice, while rolling bands follow the new level.

**When it breaks / common mistakes.**

- A level shift after the fit: the constant bands stay centred on the old $\mu$, so the strategy sits on one side.
- Fitting $\mu$ and $\sigma_{\text{eq}}$ on the test rows is look-ahead, the same as in section 10.
- A spread with a half-life close to the length of the training block: $\mu$ is then estimated from one or two swings and is unreliable.

**Check your understanding.**

- Q12.1. Why can't the OU z-score suffer from the window ceiling of section 5?

## 13. Real data, multiple testing and control groups

**The problem.** On real data you don't know which pairs are tied together. The Algothon panel has 50 stocks over 500 days, so $50 \cdot 49 / 2 = 1225$ possible pairs. Test them all at $p < 0.05$ and about 61 pass by pure luck even if none is cointegrated. Then, if you trade the best one and it makes money, you still don't know whether the screen found something real or whether almost any pair would have made money. The tool for that second question is a **control group**.

**Prerequisites.** Lectures 02b and 02c (Engle-Granger, Benjamini-Hochberg). Sections 2 to 8.

### Step 1: screen on train only

`stats_tests.find_cointegrated_pairs` runs Engle-Granger on every pair, using only the training rows (the first 70%, 350 days), then the Benjamini-Hochberg correction for multiple testing at a false discovery rate of 10%. We leave out `ALGO`: it's an index built from the other 50 (lecture 05), so it's "cointegrated" with them by construction.

```python
stocks = panel.drop(columns="ALGO")
train_stocks, test_stocks = validation.train_test_split_time(stocks, train_frac=0.7)

screen = stats_tests.find_cointegrated_pairs(train_stocks, fdr=0.10)
n_pairs = len(screen)
print(f"pairs tested: {n_pairs}")
print(f"pairs with p < 0.05: {(screen['p_value'] < 0.05).sum()}   expected by pure luck: {0.05 * n_pairs:.0f}")
print(f"pairs surviving the FDR correction: {screen['passes_fdr'].sum()}")
print(f"best p-value {screen['p_value'].iloc[0]:.6f} vs Bonferroni threshold 0.05 / {n_pairs} = {0.05 / n_pairs:.6f}")
screen.head(8).round(4)
```

> ⚠️ **This is the multiple-testing problem in one cell.** About 5% of 1,225 pairs (61) should show $p < 0.05$ even if *no* pair were cointegrated, and we got 67. None survive the correction, and even the best p-value (0.000093) doesn't pass Bonferroni ($0.05 / 1225 = 0.000041$). So the screen can't tell us any of these pairs is real.

Look at the `hedge_ratio` column too: some are negative (GARI/EELT $-0.0898$, CTGI/GARI $-7.79$). A negative ratio means "long both" or "short both", which is section 9 again. Unless you have a reason to believe the two stocks move in opposite directions, a negative ratio usually means the fit is junk.

### Step 2: trade the top pair honestly

The pair choice and the hedge ratio come from train, the result is judged on test, and the cost is 5 bps. We feed the strategy train plus test so the rolling window is warm on the first test day, then set the train rows to flat and score only the test rows.

```python
asset_a, asset_b = screen.loc[0, "asset_a"], screen.loc[0, "asset_b"]
real_hedge = signals.ols_hedge_ratio(train_stocks[asset_a], train_stocks[asset_b])
print(f"pair: {asset_a} / {asset_b}   hedge ratio (train): {real_hedge:.3f}   "
      f"half-life (train): {screen.loc[0, 'half_life']:.1f} days")
first_test_a, first_test_b = test_stocks[asset_a].iloc[0], test_stocks[asset_b].iloc[0]
print(f"long 1 spread on the first test day: +1 {asset_a} at {first_test_a:.2f}, "
      f"-{real_hedge:.3f} {asset_b} at {first_test_b:.2f}; gross value {first_test_a + real_hedge * first_test_b:.2f}, "
      f"net value {first_test_a - real_hedge * first_test_b:.2f}")

real_window = 20
real_positions = strategies.pairs_bollinger(stocks[[asset_a, asset_b]], asset_a, asset_b, real_hedge, window=real_window)
real_positions.iloc[:len(train_stocks)] = 0.0
real_result = backtest.run_backtest(stocks[[asset_a, asset_b]], real_positions, cost_bps=5)
test_pnl = real_result["pnl"].iloc[len(train_stocks):]

real_spread = signals.make_spread(stocks[asset_a], stocks[asset_b], real_hedge)
figure, charts = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
real_spread.plot(ax=charts[0], color="k", lw=0.7, title=f"{asset_a} - {real_hedge:.2f} * {asset_b}")
signals.bollinger_bands(real_spread, real_window).plot(ax=charts[0], style=["--", ":", ":"], lw=0.8, legend=False)
charts[0].axvline(len(train_stocks), color="tab:red", lw=1)   # where the test period starts
test_pnl.cumsum().plot(ax=charts[1], title="Test-period equity, 5 bps costs")
plt.tight_layout()
pd.Series(backtest.performance_metrics(test_pnl, periods_per_year=252)).round(3).to_frame("value")
```

It makes 15.35 over the 150 test days for one spread, with a Sharpe of 2.78. The gross value of one spread on the first test day is the money tied up, so that's a return of $15.35 / 141.68 = 10.8\%$ over 150 days. That is still only one pair and one split, though.

### Step 3: the control group

Before believing that, ask: **is that because the screen found a real pair, or because almost any pair would have done it?** A **control group** answers it: run the identical procedure on cases that didn't get the "treatment" (here, pairs the screen ranked worst) and compare. If the treated group doesn't beat the control, the treatment isn't what's making the money.

We measure each pair's test PnL as a fraction of its gross value (section 8), so pairs at different price levels are comparable:

$$\text{return}_{\text{pair}} = \frac{\sum_{t \in \text{test}} \text{PnL}_t}{A_{t_0} + |\hat\beta|\,B_{t_0}}$$

where $t_0$ is the first test day.

**Nearest relative: a placebo test** (shuffle or randomise the signal and re-run). Similarity: both build a "no real effect" baseline with the same machinery. Difference: a control group uses real cases the method rejected; a placebo uses an artificial signal. Lecture 07 uses both.

```python
def test_return_of_pair(asset_a, asset_b):
    pair_hedge_ratio = signals.ols_hedge_ratio(train_stocks[asset_a], train_stocks[asset_b])
    two_stocks = stocks[[asset_a, asset_b]]
    pair_positions = strategies.pairs_bollinger(two_stocks, asset_a, asset_b, pair_hedge_ratio, window=real_window)
    pair_positions.iloc[:len(train_stocks)] = 0.0
    pair_pnl = backtest.run_backtest(two_stocks, pair_positions, cost_bps=5)["pnl"].iloc[len(train_stocks):]
    money_in_one_spread = test_stocks[asset_a].iloc[0] + abs(pair_hedge_ratio) * test_stocks[asset_b].iloc[0]
    return pair_pnl.sum() / money_in_one_spread


groups = {"top 20 (best p-values)": screen.head(20), "bottom 20 (worst p-values)": screen.tail(20)}
comparison = {}
for group_name, group in groups.items():
    pair_returns = pd.Series([test_return_of_pair(pair_row.asset_a, pair_row.asset_b) for pair_row in group.itertuples()])
    comparison[group_name] = {"mean test return": pair_returns.mean(), "share of pairs that made money": (pair_returns > 0).mean()}
pd.DataFrame(comparison).T.round(3)
```

**How to read the output.** The top 20 pairs return 0.2% on average over the test period, with 60% of them profitable. The bottom 20, the pairs the screen liked **least**, return 5.1% with 85% profitable. So whatever is making money here, it isn't the cointegration screen. My guess (not tested in this notebook) is that many Algothon stocks have short-term mean reversion of their own, which a 20-day Bollinger rule on almost any two of them would catch. To check it, run `strategies.zscore_reversion` on the single stocks and see if it makes money too. That would be a different edge from pairs, and you'd test it directly, not through a pairs screen.

That's the honest reading: **a profitable backtest of a screened pair is not evidence the screen works.** Always compare against a control.

**When it breaks / common mistakes.**

- Screening hundreds of pairs and trading the best p-value without a correction.
- Screening on the full sample (look-ahead in the pair choice itself).
- Reporting the top pair's result with no control group.
- Comparing PnL across pairs at different price levels without dividing by the gross value.

**Check your understanding.**

- Q13.1. With 1,225 tests at 5% and no real effect, how many false positives do you expect?
- Q13.2. What would it mean if the top 20 had clearly beaten the bottom 20?
- Q13.3. Why divide by $A_{t_0} + |\hat\beta|\,B_{t_0}$ and not by the net value $A_{t_0} - \hat\beta B_{t_0}$?

## 14. Walk-forward, a preview

**The problem.** One train/test split is one draw: a different cut date gives a different answer, and the parameters (window 20, entry 2) were picked once. **Walk-forward** repeats the split along the data: train on a block, trade the next block, slide forward, and glue the traded blocks together. Lecture 07 builds it properly; here is the result on our pair.

**Prerequisites.** Sections 11 and 13.

`validation.walk_forward_backtest` re-picks `window` and `entry_z` from a small grid on every 150-day training block (the pair with the best training Sharpe wins), trades the next 50 days, and repeats. The strategy function uses `signals.rolling_hedge_ratio` (section 11) with a 100-day hedge window, because a single fixed ratio would come from the future for the early blocks.

> ⚠️ The pair itself was picked with the first 350 days. So blocks that trade inside those days aren't fully out of sample. Only the last blocks (days 350 and later) are clean.

```python
def rolling_hedge_pairs(prices, window=20, entry_z=2.0):
    # Hedge ratio re-fitted every row on the last 100 rows only: no look-ahead.
    hedge_ratios = signals.rolling_hedge_ratio(prices[asset_a], prices[asset_b], window=100)
    return strategies.pairs_bollinger(prices, asset_a, asset_b, hedge_ratios, window=window, entry_z=entry_z)


walk_forward_result = validation.walk_forward_backtest(
    rolling_hedge_pairs, {"window": [10, 20, 50], "entry_z": [1.5, 2.0]},
    stocks[[asset_a, asset_b]], train_len=150, test_len=50, cost_bps=5,
)
walk_forward_result["pnl"].cumsum().plot(figsize=(10, 3), title="Walk-forward out-of-sample equity, 5 bps")
display(pd.Series(walk_forward_result["metrics"]).round(3).to_frame("value"))
walk_forward_result["folds"][["fold", "test_start", "test_end", "window", "entry_z", "train_metric", "test_metric"]].round(2)
```

**How to read the output.** Each row of the table is one **fold**: one training block and the 50 days traded after it. `train_metric` is the best Sharpe on the training block, `test_metric` the Sharpe on the traded block. The stitched Sharpe is 0.47, against 2.78 for the single test split, and the fold-by-fold test Sharpes swing from $-2.78$ to $2.99$. The chosen window jumps between 10, 20 and 50. Training Sharpes don't predict test Sharpes (fold 1 trains at 1.57 and trades at $-2.78$). That's what a weak or noisy edge looks like when you stop giving it the benefit of the doubt.

**When it breaks / common mistakes.**

- Treating the folds inside the screening period (test start before day 350) as out of sample: the pair was chosen with those days.
- Reading one fold's Sharpe on 50 days as meaningful: with 50 rows the Sharpe's standard error is large, so only the stitched result counts.
- A big parameter grid: the more settings each fold picks from, the bigger the gap between `train_metric` and `test_metric`. Lecture 07 measures this.

**Check your understanding.**

- Q14.1. Why can't `rolling_hedge_pairs` use one hedge ratio fitted on days 0 to 349?
- Q14.2. Which folds in the table are fully out of sample, and why?

## Summary

- Simple returns add across assets; log returns add over time. Never sum simple returns over time, never take logs of a spread.
- The hedge ratio is the OLS slope $\hat\beta = \mathrm{Cov}(A,B)/\mathrm{Var}(B)$, from setting the derivatives of the squared-residual sum to zero. It's not symmetric: A on B is not the inverse of B on A.
- The spread $s_t = A_t - \hat\beta B_t$ is the value of $+1$ A and $-\hat\beta$ B, and its change is the PnL of that position.
- The rolling z-score $(s_t - m_t)/\sigma_t$ and the Bollinger bands $m_t \pm k\sigma_t$ are one rule. Windows of 5 or less can never reach $|z| = 2$.
- The state machine adds memory: open beyond $z_{\text{entry}}$, hold, close inside $z_{\text{exit}}$. It opened 21 trades on the planted pair where the memoryless rule opened 38.
- The planted pair makes money out of sample; a wrong-sign hedge or a test-fitted ratio turns the result into luck or flattery.
- On the Algothon panel the screen finds about as many pairs as luck would, none survive correction, and the worst-ranked pairs beat the best-ranked ones. Walk-forward cuts the Sharpe from 2.78 to 0.47. That smaller, wobblier number is the one to quote.

## Answers

**Q0.1.** $110 - 2 \times 53 = 4$, which is more than 2.5 above 0. Sell the spread: sell 1 A and buy 2 B.

**Q0.2.** 4 when you close, because the spread went from 4 to 0. While it was at 6 you were losing 2: the position was worth 2 less than when you opened it. The trade only pays if you can hold through that.

**Q0.3.** Nothing. The short A leg gains 6 and the 2 long B units lose $2 \times 3 = 6$.

**Q0.4.** A single price has no level it must return to, so 108 can be followed by 120 as easily as by 100. Only the gap between A and 2 times B has a usual level.

**Q1.1.** Simple: $55/50 - 1 = 0.10$ and $50/55 - 1 = -0.0909$, sum $0.0091$. Log: $\ln 1.1 = 0.0953$ and $\ln(50/55) = -0.0953$, sum exactly 0, which matches no net change.

**Q1.2.** $r_t = \ln(1 + R_t)$ and $\ln(1 + R) \le R$ for every $R > -1$ (the log curve lies below its tangent line at 0, which is the line $R$). Equality only at $R = 0$.

**Q1.3.** The simple returns, weighted 0.5 and 0.5. Portfolio value is a sum of the two values, and simple returns are proportional to value changes.

**Q2.1.** The residuals sum to zero (equivalently, the line passes through the point of means $(\bar B, \bar A)$).

**Q2.2.** $\bar B = 2$, $\bar A = 4$. $b = -1, 0, 1$, $a = -2, 1, 1$. $\sum ba = 2 + 0 + 1 = 3$, $\sum b^2 = 2$, $\hat\beta = 1.5$, $\hat\alpha = 4 - 1.5 \cdot 2 = 1$.

**Q2.3.** $\hat\beta = \rho\,\sigma_A/\sigma_B = 0.9 \cdot 18 / 12 = 1.35$.

**Q2.4.** A on B is $\mathrm{Cov}/\mathrm{Var}(B)$ and B on A is $\mathrm{Cov}/\mathrm{Var}(A)$. Their product is $\mathrm{Cov}^2/(\mathrm{Var}(A)\mathrm{Var}(B)) = \rho^2$, which is 1 only when $\rho = \pm 1$. Each regression minimises vertical misses in its own direction, so they're different lines.

**Q3.1.** On the training rows $s_t = \hat\alpha + e_t$, and the $e_t$ sum to zero (Q2.1), so the mean of $s_t$ is $\hat\alpha$.

**Q3.2.** $A_t - 1.4 B_t = (A_t - 1.5 B_t) + 0.1 B_t$: one tenth of B's random walk, so the spread now wanders.

**Q4.1.** 49.

**Q4.2.** $m = 2$; deviations $-1, -1, 2$; squares sum to 6; divided by 2 is 3; $\sigma = \sqrt 3 = 1.732$.

**Q4.3.** The planted spread has half-life 20, so 1,000 rows hold about 50 half-lives; the window average is close to the long-run average and barely moves between neighbouring rows.

**Q5.1.** $(7 - 4)/1.5 = 2$.

**Q5.2.** No. The ceiling for $w = 6$ is $5/\sqrt 6 = 2.041$.

**Q5.3.** The spread's mean can be 0 or negative, so dividing by it is undefined or flips the sign. The std is always positive.

**Q6.1.** The division step: dividing an inequality by a negative number reverses it. A standard deviation is a square root, so it's never negative (and the code gives NaN or inf when it's 0).

**Q6.2.** Upper band $10 + 2 \cdot 0.5 = 11$; 10.8 is inside. $z = 0.8/0.5 = 1.6$.

**Q7.1.** 0 (flat), $-1$ ($2.1 > 2$), $-1$ (1.9 is above 0.5, hold), $-1$ (0.6 is above 0.5, hold), 0 ($0.4 \le 0.5$, close).

**Q7.2.** The memoryless rule is non-zero exactly when $|z_t| > z_{\text{entry}}$, which section 6 showed is exactly when the spread is outside the bands.

**Q7.3.** Close the trade when the spread gets back to its rolling mean.

**Q8.1.** $q = -1$: A $= 50 \cdot (-1) = -50$ shares; B $= -0.8 \cdot 50 \cdot (-1) = +40$ shares.

**Q8.2.** $-0.5$ and $+1.5$: every sign flips.

**Q8.3.** The regrouping step writes $u q_t[(A_{t+1} - \hat\beta B_{t+1}) - (A_t - \hat\beta B_t)]$, which needs the same $\hat\beta$ on both rows to be $s_{t+1} - s_t$.

**Q9.1.** The stationary mix is $1 \cdot A - 1.687 \cdot B$, so $\hat\beta = 1.687$ and the spread is $A_t - 1.687\,B_t$: long A, short 1.687 B.

**Q9.2.** $\mathrm{Var}(A + \hat\beta B) = \mathrm{Var}(A) + \hat\beta^2\mathrm{Var}(B) + 2\hat\beta\,\mathrm{Cov}(A,B)$. With $\hat\beta > 0$ and $\mathrm{Cov} > 0$, the last two terms are both positive.

**Q10.1.** OLS on the test rows minimises $\sum (A_t - \alpha - \beta B_t)^2$ over $\alpha$ and $\beta$. For a fixed $\beta$ the best $\alpha$ is the spread's mean, so that sum is the sum of squared deviations of $A_t - \beta B_t$ from its own mean, and OLS minimises it over $\beta$.

**Q10.2.** Any two of: the OU mean $\mu$ and std $\sigma_{\text{eq}}$ of section 12; the choice of pair from the screen; the window and entry level.

**Q11.1.** The covariance and variance need $w_\beta$ rows; before row $w_\beta - 1$ the block isn't full.

**Q11.2.** Longer $w_\beta$: less noise (std 0.33 to 0.15 going from 100 to 300 rows here), slower to follow a real change in the relationship.

**Q12.1.** The OU z-score divides by a constant $\sigma_{\text{eq}}$ fitted on train, not by a std computed from a window that contains $s_t$ itself, so there's no bound on how large it can get.

**Q13.1.** $0.05 \cdot 1225 = 61.25$, about 61.

**Q13.2.** It would be evidence that the screen's ranking carries information about future profitability. It still wouldn't prove cointegration, and you'd want it to hold across several splits.

**Q13.3.** The net value is $s_{t_0}$, which can be near 0 or negative, so the "return" could be huge or have the wrong sign. The gross value is the money actually tied up in the two legs.

**Q14.1.** For the folds that trade days 150 to 349, a ratio fitted on days 0 to 349 uses prices from after the trade.

**Q14.2.** The folds with `test_start` 350 and later (folds 4, 5 and 6), because the pair was chosen using days 0 to 349.

Next: lecture 04, The Ornstein-Uhlenbeck model.