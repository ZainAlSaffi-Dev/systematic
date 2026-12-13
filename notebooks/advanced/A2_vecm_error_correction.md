# A2 · VECM: error correction for several assets at once

**What you'll be able to do after this lecture**

- Work out by hand how two prices move when a gap between them closes, given each one's adjustment speed.
- Say what a random walk, a stationary series and cointegration are, and test each one.
- Write the error-correction equation for one pair, say what every symbol in it is, and read the sign of each adjustment speed.
- Rewrite a VAR in price levels as a VECM in price changes, justify every algebra step, and explain why the matrix $\Pi$ must have reduced rank.
- Read the output of `vecm.fit_vecm`: the rank $r$, the hedge portfolios $\beta$, the adjustment speeds $\alpha$ and the constants $c$.
- Explain what the Johansen trace test computes and apply its sequential rule by hand.
- Turn a fitted VECM into a one-step forecast $\alpha(\beta^\top y_t + c)$, trade it without look-ahead, and judge the result honestly.

**What you need first**

- Lecture 02a, statistical tests: the ADF test and p-values.
- Lecture 03, pairs trading: the hedge ratio and the spread $A - hB$.
- Lecture 04, the Ornstein-Uhlenbeck model: persistence $\phi$ and the half-life.
- Lecture 06, backtesting: `run_backtest` and `performance_metrics`.
- Matrix multiplication with small matrices (a $2 \times 2$ matrix times a $2 \times 1$ vector). Section 5 does every product it needs by hand.
- The **Start here** section needs only the spread of a pair, from the start of lecture 03.

**Why this lecture exists.** A pairs trade bets that two tied prices come back together. Lecture 03 found the tie with Engle-Granger: regress A on B, then test the leftover. That method finds at most one relation, gives a different hedge ratio depending on which asset you put on the left, and cannot say whether three assets share one tie or two. It also never says *which* asset moves to close the gap. The VECM (vector error correction model) answers all four questions in one model, for 2 to 12 assets.

The lecture opens with the central idea in small numbers: when a gap closes, which price does the closing (**Start here**). Sections 1 to 12 then build the model and estimate it from data.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from systematic import data, signals, stats_tests
from systematic.backtest import run_backtest, performance_metrics
from systematic.advanced import vecm

%matplotlib inline
```

## Start here: when a gap closes, which price does the closing?

**The problem.** A pairs trade bets that the gap between two tied prices closes. It does not say which of the two prices will move to close it. That matters to a trader, because the price that does the moving is the leg the money comes from, and the other leg is in the trade only as a hedge. This section works that out in small numbers. The rest of the lecture estimates it from data, for up to 12 assets.

**Prerequisites:** the spread of a pair, and long and short, from the start of lecture 03.

**The words.**

- The **hedge ratio** is the number of units of B that go with 1 unit of A (lecture 03). Here it is given: 2. The made-up prices keep A close to 2 times B, with A near 100 and B near 50. When B moves by 1 and the tie holds, A moves by 2, so A minus 2 times B does not change. On real data the number is unknown and has to be estimated (section 9).
- The **gap** is the spread minus its usual level. Here the spread is A minus 2 times B and its usual level is 0, so the gap is the spread.
- An **adjustment speed** says how far a price moves on the next row for each unit of gap. Each asset has its own. A speed of $-0.3$ for A means: on the next row, A moves by $-0.3$ times the gap.
- **Error correction** is the name for this behaviour. The gap is the "error", and price moves that shrink it "correct" it.

**The example.** A is at 104 and B at 50, so the gap is $104 - 2 \times 50 = 4$. A's speed is $-0.3$ and B's speed is $+0.1$. Both speeds are made up for this example, as the hedge ratio is. Section 4 estimates them from data. There are no random shocks yet.

| row | A | B | gap = A minus 2 times B | A's next move ($-0.3$ times the gap) | B's next move ($+0.1$ times the gap) |
|---|---|---|---|---|---|
| 0 | 104 | 50 | 4 | $-1.2$ | $+0.4$ |
| 1 | 102.8 | 50.4 | 2 | $-0.6$ | $+0.2$ |
| 2 | 102.2 | 50.6 | 1 | $-0.3$ | $+0.1$ |
| 3 | 101.9 | 50.7 | 0.5 | $-0.15$ | $+0.05$ |

The gap halves on every row. A's move takes 0.3 of the gap away. B's move of $+0.1$ times the gap takes away $2 \times 0.1 = 0.2$ of it, because B counts twice in the spread. Together that is 0.5, so half of the gap is left each row. In the words of lecture 04, the share kept is 0.5.

### Three ways to close the same gap

The same halving can come from A alone, from B alone, or from both.

| who adjusts | A's speed | B's speed | where the prices end up |
|---|---|---|---|
| only A | $-0.5$ | 0 | A falls by 4 to 100, B stays at 50 |
| only B | 0 | $+0.25$ | A stays at 104, B rises by 2 to 52 |
| both | $-0.3$ | $+0.1$ | A falls to 101.6, B rises to 50.8 |

In all three the gap goes from 4 to 0 at the same pace, and a chart of the spread looks the same.

### Why a trader cares

Sell the spread at 4: short 1 A, long 2 B. In all three cases the trade makes 4 when the gap has closed. Where the 4 comes from differs:

- **Only A adjusts:** all 4 comes from the short A leg. The B leg earns nothing from the gap. It is there to cancel moves that A and B share.
- **Only B adjusts:** all 4 comes from the 2 units of B.
- **Both adjust:** 2.4 from A and 1.6 from B.

The speeds also give a forecast for each asset on its own. On row 0 with both adjusting, A is expected to move by $-1.2$ and B by $+0.4$. A pairs trade only knows that "the spread should fall by 2", while the per-asset forecast is what this lecture trades.

| piece of the example | name in the lecture | where it is built |
|---|---|---|
| the gap closing in one pair | the error-correction equation | section 3 |
| the two speeds | $\alpha$ (alpha), the adjustment speeds | section 4 |
| the weights 1 and $-2$ that define the spread | $\beta$ (beta), the hedge portfolio | sections 5 to 7 |
| how many separate gaps a group of assets has | the cointegration rank, from the Johansen test | sections 6, 9 and 10 |
| speed times gap, for each asset | the one-step forecast | section 11 |
| trading that forecast | | section 12 |

The whole model is called a **VECM**, a vector error correction model.

**Nearest related concept:** the "share kept" rule at the start of lecture 04. The similarity: both say a gap shrinks by a fixed share each row. The difference: lecture 04 describes the gap alone, as one number. Here each asset has its own speed, so you can see which asset produces the shrinking.

The code below runs the three cases for 12 rows each and splits the short-spread profit between the two legs.

```python
cases = {"only A adjusts": (-0.5, 0.0), "only B adjusts": (0.0, 0.25), "both adjust": (-0.3, 0.1)}

leg_profits = {}
figure, charts = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
for chart, (label, (speed_of_a, speed_of_b)) in zip(charts, cases.items()):
    price_a, price_b = 104.0, 50.0
    path = [(price_a, price_b)]
    for step in range(12):
        gap = price_a - 2.0 * price_b
        # Each price moves by its own speed times the gap. No shocks in this example.
        price_a, price_b = price_a + speed_of_a * gap, price_b + speed_of_b * gap
        path.append((price_a, price_b))
    path = pd.DataFrame(path, columns=["A", "B"])
    path["A"].plot(ax=chart, marker="o", ms=3, label="A")
    (2.0 * path["B"]).plot(ax=chart, marker="o", ms=3, label="2 x B")
    chart.set_title(label); chart.set_xlabel("row"); chart.legend()
    # Short 1 A and long 2 B from row 0 to the last row: what each leg earned.
    leg_profits[label] = {"A's speed": speed_of_a, "B's speed": speed_of_b,
                          "A ends at": path["A"].iloc[-1], "B ends at": path["B"].iloc[-1],
                          "profit from the short A leg": 104.0 - path["A"].iloc[-1],
                          "profit from the long 2 B leg": 2.0 * (path["B"].iloc[-1] - 50.0)}
plt.tight_layout()
leg_table = pd.DataFrame(leg_profits).T
leg_table["total profit"] = leg_table["profit from the short A leg"] + leg_table["profit from the long 2 B leg"]
display(leg_table.round(2))
```

**The code, line by line.**

- `cases` is a dictionary from a label to a pair of speeds. `cases.items()` gives each label with its pair, and `zip(charts, ...)` hands each case one of the three charts.
- Inside the loop, `gap` is the current spread, and the next line moves both prices at once: each by its own speed times the gap.
- `path` collects the two prices after every row, and `pd.DataFrame(path, columns=["A", "B"])` turns the list into a table.
- `.iloc[-1]` is the last row. The short A leg earns the price A started at minus the price it ended at. The long B leg earns 2 times B's rise.

**How to read the output.** In each chart the two lines start 4 apart and meet. In the first chart only the A line moves, in the second only the B line, in the third both. The table shows the same total profit of 4 in every case, split 4 and 0, then 0 and 4, then 2.4 and 1.6.

**When it breaks / common mistakes.**

- **Assuming both prices move towards each other equally.** Often one asset does nearly all the adjusting.
- **A speed with the wrong sign.** With a positive gap, A must move down or B up. A speed of $+0.3$ for A would widen the gap on every row. Always check the signs of estimated speeds.
- **Forgetting the weights when adding the speeds.** B counts twice in this spread, so B's speed of 0.1 closes 0.2 of the gap.
- **Expecting the no-shock path.** Real prices also get a random shock on every row, usually much bigger than the expected move. The speeds describe the average pull.

### Check your understanding (start here)

1. The gap is 6, A's speed is $-0.2$ and B's speed is $+0.1$, with the spread A minus 2 times B. What are the two expected moves, and what is the gap on the next row?
2. A's speed is 0 and B's is $+0.25$. You are short the spread. Which leg earns the profit as the gap closes?
3. A's speed is $+0.3$ and B's is 0, and the gap is positive. What happens to the gap?
4. Why does B's speed count twice when you work out how fast the gap closes?

## 1. One random walk

**The problem.** Every model in this lecture is about prices that wander. If you treat a wandering price as if it had a fixed average, you sell it "because it is high" and it keeps going up. So the first thing to define exactly is what "wanders" means.

**Prerequisites.** Lecture 02a (ADF test).

A **random walk** is a series where today's value is yesterday's value plus a fresh random shock:

$$
y_t = y_{t-1} + \varepsilon_t
$$

- $y_t$ is the price at time step $t$ (here one row of data, so a day for the Algothon panel). Units: price units, for example 100.
- $t$ is the time index, $t = 1, 2, \dots, T$, and $T$ is the number of rows. In this lecture $T$ is usually 1,000 for synthetic data and 500 for the real panel.
- $\varepsilon_t$ is the **shock** (the letter is epsilon): a random number drawn fresh at each step, with mean 0 and standard deviation $\sigma$ (the letter is sigma). Shocks at different steps are independent. In `data.random_walk`, $\sigma = 1$.

The **change** of a series is written with $\Delta$ (a capital Greek D):

$$
\Delta y_t = y_t - y_{t-1}
$$

Subtracting $y_{t-1}$ from both sides of the random-walk equation gives $\Delta y_t = \varepsilon_t$. So the changes of a random walk are pure noise: knowing today's price tells you nothing about tomorrow's change. In code, $\Delta y_t$ is `prices.diff()`.

Add up $t$ independent shocks and the variance adds up too: $\operatorname{Var}(y_t - y_0) = t\sigma^2$, so the standard deviation of where the walk has got to is $\sigma\sqrt{t}$. It grows without limit. There is no average the price returns to.

A series is **stationary** when its mean and variance do not change over time (so it keeps returning to one level). A random walk is not stationary, but its changes are. A series whose changes are stationary but whose level is not is called **integrated of order 1**, written $I(1)$. A stationary series is $I(0)$. Prices are usually $I(1)$.

Nearest related concept: the OU process of lecture 04, $s_t = \phi s_{t-1} + \varepsilon_t$ (taking the mean as 0). Both are one equation with one shock per step. They differ in $\phi$: OU has $\phi < 1$, so a fraction $1-\phi$ of every gap disappears each step and the variance settles at $\sigma^2 / (1-\phi^2)$. A random walk is the OU equation with $\phi = 1$: nothing disappears, and the variance keeps growing.

```python
# 500 independent random walks of 1,000 steps each (shock sd = 1), all starting at 0.
random_generator = np.random.default_rng(0)
many_walks = np.cumsum(random_generator.normal(size=(1000, 500)), axis=0)

# The spread of the walks across the 500 copies, at a few points in time.
for step in [100, 400, 900]:
    print(f"step {step}: sd across walks {many_walks[step - 1].std():5.1f}   sqrt(step) = {np.sqrt(step):5.1f}")

one_walk = data.random_walk(1000, seed=0)
print("\nADF on one random walk:", stats_tests.adf_test(one_walk)["verdict"])
print("ADF on its changes:     ", stats_tests.adf_test(one_walk.diff().dropna())["verdict"])
```

**How to read this.** The standard deviation across walks tracks $\sqrt{t}$: about 10 at step 100, 20 at step 400, 30 at step 900. The ADF test (lecture 02a) cannot reject a unit root for the level (p-value 0.98) but rejects it strongly for the changes. That is the $I(1)$ pattern, a level that wanders with changes that are stationary.

## 2. Two random walks and a stationary spread: cointegration

**The problem.** Two random walks on their own give you nothing to trade: neither has a level to return to. A pairs trade needs a combination of them that *does* return to a level.

**Prerequisites.** Section 1; lecture 03 (the spread $A - hB$).

Take two $I(1)$ prices $A_t$ and $B_t$ and a number $h$ (the hedge ratio). The **spread** is the portfolio "long 1 unit of A, short $h$ units of B":

$$
s_t = A_t - h B_t
$$

If $A$ and $B$ are unrelated random walks, $s_t$ is a sum of random walks, so it is a random walk too, for every $h$. If there is one $h$ that makes $s_t$ stationary, the two prices are **cointegrated** and $(1, -h)$ is their **cointegrating vector**. In words: each price wanders, but they wander together, and the gap between them keeps returning to a fixed level.

`data.cointegrated_pair` builds exactly this: $B$ is a random walk, and $A = 1.5 B + s$, where $s$ is an OU process with a half-life of 20 steps. So the planted hedge ratio is $h = 1.5$.

Nearest related concept: correlation of returns. Both describe two assets that move together. They differ in what they constrain: correlated returns only say today's moves tend to share a sign, and the two prices can still drift arbitrarily far apart. Cointegration constrains the *levels*: the gap $A - hB$ cannot drift away. Two independent random walks have return correlation about 0 and no cointegration; you can also build pairs with high return correlation and no cointegration.

```python
independent = pd.DataFrame({"A": data.random_walk(1000, seed=16), "B": data.random_walk(1000, seed=17)})
pair = data.cointegrated_pair(1000, hedge_ratio=1.5, seed=0)

for label, two_prices in [("independent walks", independent), ("cointegrated pair", pair)]:
    spread = two_prices["A"] - 1.5 * two_prices["B"]
    print(f"{label:18s} ADF p-value of A: {stats_tests.adf_test(two_prices['A'])['p_value']:.3f}"
          f"   of A - 1.5 B: {stats_tests.adf_test(spread)['p_value']:.3f}")

figure, charts = plt.subplots(1, 2, figsize=(12, 3.2))
pair.plot(ax=charts[0], title="Cointegrated pair: both prices wander")
(pair["A"] - 1.5 * pair["B"]).plot(ax=charts[1], title="A - 1.5 B: returns to one level")
plt.tight_layout();
```

**How to read this.** On the independent walks both the price (0.66) and the spread (0.89) have large ADF p-values, so there is no tie. (The ADF test wrongly rejects on about 5% of random walks, so another seed can give a small p-value for one walk by luck.) On the cointegrated pair the price $A$ alone still looks like a random walk, but the spread $A - 1.5B$ has a p-value near 0, so it is stationary. The right-hand chart shows the series a pairs trade sells when it is high and buys when it is low.

## 3. The error-correction equation for one pair

**The problem.** Section 2 says the spread returns to its level. A trader needs more: *how much* will $A$ move tomorrow, given today's spread? That turns "the spread is stretched" into an expected price change.

**Prerequisites.** Sections 1 and 2; lecture 04 (OU persistence).

Regress today's change in $A$ on yesterday's spread:

$$
\Delta A_t = \alpha_A \left( A_{t-1} - \beta B_{t-1} - c \right) + \varepsilon_{A,t}
$$

Every symbol:

- $\Delta A_t = A_t - A_{t-1}$: the change in $A$ from yesterday to today, in price units. This is what the equation predicts.
- $A_{t-1}$, $B_{t-1}$: yesterday's prices. Yesterday, because a forecast may only use what is already known; using $A_t$ on the right would put the answer inside the question.
- $\beta$ (beta): the hedge ratio, a single number here (1.5 in the planted pair). It is the $h$ of section 2. From section 7 on, $\beta$ becomes a vector whose entries are $1$ and $-\beta$.
- $c$: the **long-run level** of the spread, the value $A - \beta B$ keeps returning to. Units: price units. Without $c$ the equation would claim the spread returns to 0, and prices around 100 almost never give a spread centred on 0.
- $A_{t-1} - \beta B_{t-1} - c$: the **error-correction term**, yesterday's distance of the spread from its long-run level. Zero means "exactly at equilibrium". "Error" here means this gap, not a mistake.
- $\alpha_A$ (alpha): the **adjustment speed** of $A$, the fraction of yesterday's gap that shows up in today's change of $A$. Units: none (price change per unit of gap). Typical size: $-0.01$ to $-0.3$ per step.
- $\varepsilon_{A,t}$: the shock to $A$ today, the part of the change the gap does not explain.

**Reading the sign of $\alpha_A$.** Suppose the spread is 2 above its level yesterday (the term in brackets is $+2$):

- $\alpha_A < 0$, say $-0.3$: the expected change is $-0.3 \times 2 = -0.6$. $A$ falls, which lowers the spread back towards its level. $A$ **corrects** the error.
- $\alpha_A = 0$: $A$ ignores the gap. It moves as a random walk, and if the spread closes at all, something else (here $B$) has to close it.
- $\alpha_A > 0$: $A$ rises when the spread is already too high, pushing it further away. If both assets did this, the spread would explode and there would be no cointegration.

This is the equation's name: the change is driven by the previous **error**, and a negative $\alpha_A$ **corrects** it.

Nearest related concept: the OU equation from lecture 04 written in changes, $\Delta s_t = (\phi - 1)(s_{t-1} - \mu) + \varepsilon_t$. Both regress a change on yesterday's gap from a level, and both need a negative coefficient for the gap to close. They differ in what is on the left: OU predicts the change of the *spread*; the error-correction equation predicts the change of *one price*. That is the extra information: it says which asset moves.

**Checking it on the planted pair.** In `data.cointegrated_pair`, $B$ is a pure random walk and all the pulling is done by the OU spread inside $A$. A half-life of 20 means $\phi = 0.5^{1/20} = 0.9659$, so the planted $\alpha_A = \phi - 1 = -0.0341$ and the planted $\alpha_B = 0$. The cell below estimates both with ordinary least squares (`np.polyfit` with degree 1: slope and intercept), using the planted $\beta = 1.5$.

```python
spread_yesterday = (pair["A"] - 1.5 * pair["B"]).shift(1)   # A_(t-1) - beta * B_(t-1)
change_a = pair["A"].diff()                                  # Delta A_t
change_b = pair["B"].diff()                                  # Delta B_t
usable = change_a.notna()                                    # row 0 has no yesterday

slope_a, intercept_a = np.polyfit(spread_yesterday[usable], change_a[usable], deg=1)
slope_b, intercept_b = np.polyfit(spread_yesterday[usable], change_b[usable], deg=1)
print(f"planted alpha_A = {0.5 ** (1 / 20) - 1:.4f}   estimated alpha_A = {slope_a:.4f}")
print(f"planted alpha_B =  0.0000   estimated alpha_B = {slope_b:.4f}")
print(f"long-run level c = -intercept / slope = {-intercept_a / slope_a:.2f}")
```

**How to read this.** The estimated $\alpha_A$ is $-0.023$ against the planted $-0.034$, and $\alpha_B$ is $0.005$, close to 0, so $A$ does the correcting, as built. The regression has an intercept, and the equation $\alpha_A(\text{spread} - c)$ expands to $\alpha_A \cdot \text{spread} - \alpha_A c$, so the intercept is $-\alpha_A c$ and $c = -\text{intercept}/\text{slope}$. The planted OU has mean 0, so $c$ should be near 0; we get $-4.77$. Dividing by a small slope like $-0.023$ amplifies the noise in the intercept, so $c$ is poorly pinned down when the speed is slow. One sample of 1,000 steps is noisy in general: on seeds 0 to 4 of this same generator the fitted speed of the spread itself ranges from about $-0.028$ to $-0.061$.

## 4. Both assets: two $\alpha$s, and who does the correcting

**The problem.** Section 3 predicted $A$ only. A pair trade holds both legs, so it needs the expected move of $B$ too, and the answer to "which leg closes the gap" changes how you should hedge.

**Prerequisites.** Section 3.

Write one error-correction equation per asset, with the same spread inside both:

$$
\begin{aligned}
\Delta A_t &= \alpha_A \left( A_{t-1} - \beta B_{t-1} - c \right) + \varepsilon_{A,t} \\
\Delta B_t &= \alpha_B \left( A_{t-1} - \beta B_{t-1} - c \right) + \varepsilon_{B,t}
\end{aligned}
$$

$\alpha_B$ is the adjustment speed of $B$. Its correcting sign is the opposite of $A$'s, because the spread is $A - \beta B$ with $\beta > 0$, so when the spread is too high, $B$ *rising* closes it. So $\alpha_A < 0$ and $\alpha_B > 0$ both mean "this asset corrects".

**How fast does the spread itself close?** Call the error-correction term $e_t = A_t - \beta B_t - c$. Its change is

$$
\begin{aligned}
\Delta e_t &= \Delta A_t - \beta \Delta B_t && \text{($c$ is constant, so it drops out of the change)} \\
&= \alpha_A e_{t-1} + \varepsilon_{A,t} - \beta\left(\alpha_B e_{t-1} + \varepsilon_{B,t}\right) && \text{(substitute the two equations)} \\
&= (\alpha_A - \beta \alpha_B)\, e_{t-1} + (\varepsilon_{A,t} - \beta \varepsilon_{B,t}) && \text{(collect the $e_{t-1}$ terms)}
\end{aligned}
$$

So the spread is an OU process with $\phi - 1 = \alpha_A - \beta\alpha_B$. The spread closes when this number is negative, and it can be negative through $A$ falling ($\alpha_A < 0$), through $B$ rising ($\alpha_B > 0$), or both. Both asset speeds add into one spread speed.

An asset with $\alpha = 0$ is called **weakly exogenous**: it does not react to the gap at all, and the other asset does all the correcting. $B$ in `data.cointegrated_pair` is weakly exogenous by construction.

**Why it matters for trading.** If only $A$ corrects, the profit of the pair trade comes from the $A$ leg, while the $B$ leg is a hedge that removes the random walk common to both. If both correct, both legs earn.

Nearest related concept: the hedge ratio $\beta$ of lecture 03. Both are numbers per asset in the pair. They differ in what they describe: $\beta$ says *which combination* is stationary (a property of the levels), while $\alpha_A, \alpha_B$ say *who moves* to restore it (a property of the changes). The same $\beta$ can come with $\alpha = (-0.3, 0)$ or with $\alpha = (0, 0.15)$; both give the same spread speed $-0.3$.

## 5. From a VAR in levels to a VECM in differences

**The problem.** Sections 3 and 4 wrote two equations by hand, with $\beta$ and $c$ assumed known. With 3 or 5 assets you need a model that starts from no assumption about the ties and finds them. That model starts from a VAR.

**Prerequisites.** Section 4; matrix-vector multiplication.

**Stack the prices into a vector.** For $N$ assets,

$$
y_t = \begin{bmatrix} y_{1,t} \\ y_{2,t} \\ \vdots \\ y_{N,t} \end{bmatrix}
$$

is the $N \times 1$ column of all prices at time $t$ (one row of the price DataFrame, turned on its side). $N$ is the number of assets: 2 for a pair, 3 in section 9's planted system. $\Delta y_t = y_t - y_{t-1}$ is the $N \times 1$ vector of changes, and $\varepsilon_t$ is an $N \times 1$ vector of shocks, one per asset.

**A VAR in levels.** A **vector autoregression** with 2 lags, VAR(2), says each price today is a linear combination of every price yesterday and the day before:

$$
y_t = \mu + A_1 y_{t-1} + A_2 y_{t-2} + \varepsilon_t
$$

- $\mu$ (mu): an $N \times 1$ vector of constants.
- $A_1$, $A_2$: $N \times N$ matrices of coefficients. Entry $(i, j)$ of $A_1$ is how much asset $j$'s price yesterday feeds into asset $i$'s price today.

It is the multi-asset version of the AR(1) model behind OU (lecture 04), with every asset allowed to depend on every other one. Its weakness for prices is that the levels are $I(1)$, so regressing levels on levels mixes wandering series, and the coefficient matrices hide where the stationary ties are. The rewrite below makes the ties visible.

**The rewrite, one step at a time.**

$$
\begin{aligned}
y_t - y_{t-1} &= \mu + A_1 y_{t-1} - y_{t-1} + A_2 y_{t-2} + \varepsilon_t
  && \text{(subtract $y_{t-1}$ from both sides)} \\
\Delta y_t &= \mu + (A_1 - I)\, y_{t-1} + A_2 y_{t-2} + \varepsilon_t
  && \text{(left side is $\Delta y_t$; $y_{t-1} = I y_{t-1}$, $I$ the $N \times N$ identity)} \\
\Delta y_t &= \mu + (A_1 - I)\, y_{t-1} + A_2 y_{t-1} - A_2 y_{t-1} + A_2 y_{t-2} + \varepsilon_t
  && \text{(add and subtract $A_2 y_{t-1}$, which changes nothing)} \\
\Delta y_t &= \mu + (A_1 + A_2 - I)\, y_{t-1} - A_2 (y_{t-1} - y_{t-2}) + \varepsilon_t
  && \text{(group the $y_{t-1}$ terms; factor $-A_2$ out of the last two)} \\
\Delta y_t &= \mu + \Pi\, y_{t-1} + \Gamma\, \Delta y_{t-1} + \varepsilon_t
  && \text{(name $\Pi = A_1 + A_2 - I$, $\Gamma = -A_2$; and $y_{t-1} - y_{t-2} = \Delta y_{t-1}$)}
\end{aligned}
$$

Nothing was assumed or approximated: this is the same model, written in changes. Dropping $\mu$ for now (section 8 puts the constant back), it is

$$
\Delta y_t = \Pi\, y_{t-1} + \Gamma\, \Delta y_{t-1} + \varepsilon_t
$$

- $\Pi$ (capital pi): the $N \times N$ **long-run matrix**. It multiplies yesterday's *levels*, so it holds everything about the ties between levels.
- $\Gamma$ (capital gamma): the $N \times N$ **short-run matrix**. It multiplies yesterday's *changes*: short-term momentum or reversal in the moves themselves. With more lags in the VAR you get more $\Gamma$ terms, one per extra lag; `k_ar_diff` in `fit_vecm` is the number of $\Gamma$ terms. This lecture uses `k_ar_diff=0`, so $\Gamma$ is absent and the model is $\Delta y_t = \Pi y_{t-1} + \varepsilon_t$ (plus the constant).

**Check on the made-up pair of the Start here section.** Put the two equations of section 4 in matrix form with its numbers: the speeds $\alpha_A = -0.3$ and $\alpha_B = 0.1$, and the hedge ratio $\beta = 2$:

$$
\begin{bmatrix} \Delta A_t \\ \Delta B_t \end{bmatrix}
= \begin{bmatrix} -0.3 \\ 0.1 \end{bmatrix}
  \begin{bmatrix} 1 & -2 \end{bmatrix}
  \begin{bmatrix} A_{t-1} \\ B_{t-1} \end{bmatrix} + \dots
= \begin{bmatrix} -0.3 & 0.6 \\ 0.1 & -0.2 \end{bmatrix}
  \begin{bmatrix} A_{t-1} \\ B_{t-1} \end{bmatrix} + \dots
$$

(each entry of the $2 \times 2$ matrix is a row entry of the column times a column entry of the row: $-0.3 \times 1$, $-0.3 \times -2$, $0.1 \times 1$, $0.1 \times -2$). So $\Pi = \begin{bmatrix} -0.3 & 0.6 \\ 0.1 & -0.2 \end{bmatrix}$, and the VAR(1) behind it has $A_1 = I + \Pi = \begin{bmatrix} 0.7 & 0.6 \\ 0.1 & 0.8 \end{bmatrix}$. The pair model of section 4 is a VECM.

```python
long_run_matrix = np.array([[-0.3, 0.6], [0.1, -0.2]])       # Pi
var_matrix = np.eye(2) + long_run_matrix                       # A_1 = I + Pi
print("A_1 =\n", var_matrix)
print("eigenvalues of A_1:", np.round(np.linalg.eigvals(var_matrix), 4))
print("determinant of Pi:", round(np.linalg.det(long_run_matrix), 10), "  rank of Pi:", np.linalg.matrix_rank(long_run_matrix))
```

**How to read this.** $A_1$ has eigenvalues 1 and 0.5. An eigenvalue of exactly 1 is a direction in which the VAR is a random walk (the shared trend of $A$ and $B$). The eigenvalue 0.5 is the persistence $\phi$ of the spread: section 4's formula gives $\phi = 1 + \alpha_A - \beta\alpha_B = 1 - 0.3 - 2 \times 0.1 = 0.5$. The determinant of $\Pi$ is $(-0.3)(-0.2) - (0.6)(0.1) = 0$, so $\Pi$ has rank 1, not 2. Section 6 shows this is not a coincidence.

## 6. Why $\Pi$ must have reduced rank

**The problem.** $\Pi$ has $N^2$ entries. Estimated freely, it says nothing directly about how many stationary spreads exist. The fact that prices are $I(1)$ forces a structure on it, and that structure is what we test.

**Prerequisites.** Section 5; the rank of a matrix (the number of linearly independent rows, equivalently columns).

Take the VECM $\Delta y_t = \Pi y_{t-1} + \Gamma \Delta y_{t-1} + \varepsilon_t$ and ask which terms are stationary, assuming every price is $I(1)$:

- $\Delta y_t$: stationary, because the changes of an $I(1)$ series are stationary (section 1).
- $\Gamma \Delta y_{t-1}$: stationary, because it is a fixed combination of stationary changes.
- $\varepsilon_t$: stationary, because it is noise.

An equation has to balance, so the remaining term $\Pi y_{t-1}$ must be stationary too. Three cases:

1. **$\Pi$ has full rank $N$.** Then $\Pi$ is invertible and $y_{t-1} = \Pi^{-1}(\Pi y_{t-1})$ is a combination of stationary series, so every price is stationary. That contradicts "prices are $I(1)$". (If your rank test returns $N$, this is what it is saying: no price wanders, or the test is confused.)
2. **$\Pi = 0$ (rank 0).** Then the model is $\Delta y_t = \Gamma \Delta y_{t-1} + \varepsilon_t$, which holds only changes, so no level appears and there is no tie between levels. There is no cointegration, so there is nothing for a pairs trade.
3. **$\Pi$ has rank $r$ with $0 < r < N$.** Then $\Pi y_{t-1}$ contains exactly $r$ independent combinations of prices that are stationary. These are the cointegrating relations. This is the case we trade.

So cointegration among $N$ prices is the statement "$\Pi$ has **reduced rank** $r$, with $0 < r < N$". The number $r$ is the **cointegration rank**. With $N = 2$ the only useful value is $r = 1$, as in section 5's $\Pi$ with determinant 0.

Nearest related concept: the ADF regression of lecture 02a, $\Delta s_t = \gamma s_{t-1} + \dots$, which tests $\gamma = 0$ (random walk) against $\gamma < 0$ (stationary). Both ask whether yesterday's level helps predict today's change. They differ in dimension: ADF has one number $\gamma$, so the only question is "zero or not"; with $N$ assets the coefficient is the matrix $\Pi$, and "how far from zero" becomes "what rank".

## 7. $\Pi = \alpha \beta^\top$: hedge portfolios and adjustment speeds

**The problem.** Section 6 says $\Pi$ has rank $r$. A rank number alone does not give you a spread to trade or a direction to trade it. Splitting $\Pi$ into two thin matrices gives both.

**Prerequisites.** Sections 4 to 6.

Every $N \times N$ matrix of rank $r$ can be written as the product of an $N \times r$ matrix and the transpose of another $N \times r$ matrix:

$$
\Pi = \alpha \beta^\top
\qquad\Longrightarrow\qquad
\Delta y_t = \alpha \left( \beta^\top y_{t-1} \right) + \Gamma \Delta y_{t-1} + \varepsilon_t
$$

Read the product from the right:

- $\beta$ (beta) is $N \times r$. **Each column is a cointegrating vector**: one weight per asset. $\beta^\top$ (beta transposed) is $r \times N$, so $\beta^\top y_{t-1}$ is an $r \times 1$ vector: the value of each of the $r$ portfolios yesterday. Read a column as a hedge portfolio: $(1, -0.5, -1.0)$ means long 1 unit of asset 1, short 0.5 of asset 2, short 1.0 of asset 3. These $r$ portfolio values are the stationary spreads.
- $\alpha$ (alpha) is $N \times r$. **Entry $(i, j)$ is the adjustment speed of asset $i$ to spread $j$**: how much asset $i$'s price moves per step for each unit that spread $j$ is off. Multiplying the $N \times r$ matrix $\alpha$ by the $r \times 1$ vector of spreads gives an $N \times 1$ vector: one expected move per asset.
- $r$ is the cointegration rank: the number of columns of both. The shapes agree with this, since $(N \times r)(r \times N) = N \times N$, which is the shape of $\Pi$.

The reason for splitting it this way is that $\beta$ describes the levels (which combinations are stationary), while $\alpha$ describes the changes (who reacts). Section 4's pair is the case $N = 2$, $r = 1$:

$$
\beta = \begin{bmatrix} 1 \\ -\beta_{\text{pair}} \end{bmatrix},
\qquad
\alpha = \begin{bmatrix} \alpha_A \\ \alpha_B \end{bmatrix}
$$

with $\beta_{\text{pair}}$ the hedge ratio of section 3. Pairs trading is the VECM with $N = 2$ and $r = 1$.

**What $N - r$ means.** $N$ wandering prices with $r$ stationary combinations leave $N - r$ **common stochastic trends**: independent random walks that drive all the prices. In section 9's planted system, $N = 3$ and $r = 1$, so 2 random walks (built as Y and Z) drive the three prices.

**The spread's own speed.** Multiply the VECM (with $\Gamma = 0$) on the left by $\beta^\top$. As in section 4, $\Delta(\beta^\top y_t) = \beta^\top \alpha\, (\beta^\top y_{t-1}) + \beta^\top \varepsilon_t$. So the $r \times r$ matrix $\beta^\top \alpha$ plays the role of $\phi - 1$ for the spreads. For a single relation it is one number, and $\phi = 1 + \beta^\top\alpha$. In section 5: $\beta^\top\alpha = (1)(-0.3) + (-2)(0.1) = -0.5$, so $\phi = 0.5$, the eigenvalue we saw.

Nearest related concept: the PCA loadings of lecture A1. Both describe $N$ assets through a few $N \times 1$ weight vectors. They differ in what makes a vector special: a PCA vector is the direction with the most *variance*; a cointegrating vector $\beta$ is a direction with *bounded* variance (stationary), which is usually a low-variance direction, close to the opposite of PCA's first component.

## 8. The deterministic term $c$

**The problem.** Prices sit around 50 or 100, not 0. A spread like $A - 2B$ might settle at 10. If the model has no constant, it reads that 10 as a permanent error and predicts corrections that never come.

**Prerequisites.** Sections 3 and 7.

A constant can enter the VECM in two places:

$$
\begin{aligned}
&\text{inside the spreads:} && \Delta y_t = \alpha \left( \beta^\top y_{t-1} + c \right) + \varepsilon_t \\
&\text{outside, as a drift:} && \Delta y_t = \alpha \beta^\top y_{t-1} + \mu + \varepsilon_t
\end{aligned}
$$

- $c$ is $r \times 1$: one constant per relation. $\beta^\top y_{t-1} + c$ is the error-correction term, zero exactly at equilibrium. **Sign convention:** in section 3 the level was subtracted ($A - \beta B - c$); here it is added. So the $c$ printed by the library is *minus* the long-run level of the spread. A printed constant of $-10$ means the portfolio $\beta^\top y$ settles at $+10$. Units: price units.
- $\mu$ is $N \times 1$: a constant change per step in every price, so prices trend up or down on average.

`fit_vecm` uses the first form (`deterministic="ci"` in statsmodels: "constant inside the cointegrating relation"). The reason is that over a few hundred days our prices have no reliable trend, and a drift $\mu$ fitted on a short sample mostly fits noise. The cost is that if your prices really do trend, the model puts the trend into the spread. Use log prices, or detrend, or fit the second form with `deterministic="co"` if that is your data.

One detail of the library worth knowing: the rank test in `fit_vecm` (`select_coint_rank` with `det_order=0`) subtracts the mean from the levels and changes, which corresponds to the drift form; the fit itself uses the constant-inside form. The two differ only in where the constant sits, and with no trend in the data they pick the same rank in practice, but they are not the identical model.

Nearest related concept: the mean $\mu$ of the OU model in lecture 04. Both are the level the spread returns to. They differ in sign convention (OU subtracts $\mu$, the library adds $c$) and in count: one OU mean per spread, $r$ constants for $r$ spreads.

### The full model and its symbols

Putting sections 5 to 8 together, the model this library fits (with `k_ar_diff=0`, so no $\Gamma$ term) is

$$
\Delta y_t = \alpha \left( \beta^\top y_{t-1} + c \right) + \varepsilon_t
$$

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $N$ | number of assets | columns of the price DataFrame | 2 (pair), 3 (planted system) |
| $T$ | number of time steps | rows used in the fit | 1,000 synthetic, 250 real |
| $t$ | time index | row number | $1, \dots, T$ |
| $y_t$ | price vector | $N \times 1$, all prices at time $t$ | around 50 to 100 |
| $\Delta y_t$ | change vector | $y_t - y_{t-1}$, $N \times 1$ | about $\pm 1$ per step |
| $\varepsilon_t$ | shock vector | $N \times 1$, the unpredictable part of $\Delta y_t$ | sd about 1 (synthetic) |
| $\Pi$ | long-run matrix | $N \times N$, coefficient on $y_{t-1}$, $\Pi = \alpha\beta^\top$ | rank 1 |
| $\Gamma$ | short-run matrix | $N \times N$, coefficient on $\Delta y_{t-1}$ | absent (`k_ar_diff=0`) |
| $r$ | cointegration rank | number of independent stationary spreads, $0 < r < N$ | 1 |
| $\beta$ | cointegrating vectors | $N \times r$; column $j$ = weights of hedge portfolio $j$ | $(1, -0.46, -0.99)$ in section 9 |
| $\beta^\top y_{t-1}$ | spread values | $r \times 1$, value of each hedge portfolio | wanders with no constant |
| $c$ | constants | $r \times 1$, minus the long-run level of each spread | $-11.8$ in section 9 |
| $\beta^\top y_{t-1} + c$ | error-correction term | $r \times 1$, distance of each spread from equilibrium | about $\pm 3$ |
| $\alpha$ | adjustment speeds | $N \times r$; entry $(i,j)$ = move of asset $i$ per unit of spread $j$ | $-0.126$ for X in section 9 |
| $\beta^\top \alpha$ | spread speed | $r \times r$; equals $\phi - 1$ of the spreads when $r = 1$ | $-0.12$ in section 9 |
| $N - r$ | common trends | number of independent random walks driving the prices | 2 in section 9 |

### Worked example by hand: 2 assets, 4 time steps

Take the pair model with $\alpha = \begin{bmatrix} -0.3 \\ 0.1 \end{bmatrix}$, $\beta = \begin{bmatrix} 1 \\ -2 \end{bmatrix}$ and $c = -10$ (so $A - 2B$ settles at $+10$). The speeds and the hedge ratio of 2 are the made-up numbers of the Start here section, and the level of 10 is made up as well. The prices are:

| $t$ | $A_t$ | $B_t$ |
|---|---|---|
| 0 | 52.00 | 20.00 |
| 1 | 51.50 | 20.50 |
| 2 | 51.00 | 20.00 |
| 3 | 50.00 | 20.25 |

**Step 1, the error-correction term** $e_t = \beta^\top y_t + c = A_t - 2B_t - 10$:

- $e_0 = 52 - 40 - 10 = 2$
- $e_1 = 51.5 - 41 - 10 = 0.5$
- $e_2 = 51 - 40 - 10 = 1$
- $e_3 = 50 - 40.5 - 10 = -0.5$

**Step 2, the forecast for the next step** $\alpha e_t$: multiply each $e_t$ by $-0.3$ for $A$ and by $0.1$ for $B$.

- after $t = 0$: $(-0.6, +0.2)$; after $t = 1$: $(-0.15, +0.05)$; after $t = 2$: $(-0.3, +0.1)$; after $t = 3$: $(+0.15, -0.05)$.

At $t = 0$ the spread is 2 above its level, so $A$ is expected to fall 0.6 and $B$ to rise 0.2; both moves shrink the spread. At $t = 3$ the spread is 0.5 *below* its level, so the signs flip.

**Step 3, the shocks** $\varepsilon_t = \Delta y_t - \alpha e_{t-1}$ (what actually happened minus what was forecast):

- $t = 1$: $\Delta y_1 = (-0.5, +0.5)$, forecast $(-0.6, +0.2)$, shock $(0.1, 0.3)$
- $t = 2$: $\Delta y_2 = (-0.5, -0.5)$, forecast $(-0.15, +0.05)$, shock $(-0.35, -0.55)$
- $t = 3$: $\Delta y_3 = (-1.0, +0.25)$, forecast $(-0.3, +0.1)$, shock $(-0.7, 0.15)$

**Step 4, the spread follows its own OU equation** $e_t = (1 + \beta^\top\alpha)\, e_{t-1} + \beta^\top \varepsilon_t$ with $1 + \beta^\top\alpha = 0.5$:

- $e_1 = 0.5 \times 2 + (0.1 - 2 \times 0.3) = 1 - 0.5 = 0.5$
- $e_2 = 0.5 \times 0.5 + (-0.35 + 2 \times 0.55) = 0.25 + 0.75 = 1$
- $e_3 = 0.5 \times 1 + (-0.7 - 2 \times 0.15) = 0.5 - 1 = -0.5$

These match step 1, so the VECM and the spread's OU equation are the same model seen from two sides.

```python
hand_prices = pd.DataFrame({"A": [52.0, 51.5, 51.0, 50.0], "B": [20.0, 20.5, 20.0, 20.25]})
adjustment_speeds = np.array([-0.3, 0.1])   # alpha, one entry per asset
hedge_portfolio = np.array([1.0, -2.0])     # beta, one weight per asset
constant = -10.0                            # c: minus the long-run level of A - 2B

error_term = hand_prices.to_numpy() @ hedge_portfolio + constant      # e_t = beta' y_t + c
forecast = np.outer(error_term, adjustment_speeds)                    # alpha * e_t, one row per t
shocks = hand_prices.diff().to_numpy()[1:] - forecast[:-1]            # actual change minus forecast

print("error term e_t:", error_term)
print("forecast for next step (A, B):\n", forecast)
print("shocks for t = 1..3:\n", shocks.round(2))
spread_speed = hedge_portfolio @ adjustment_speeds                    # beta' alpha
rebuilt = (1 + spread_speed) * error_term[:-1] + shocks @ hedge_portfolio
print("beta' alpha =", spread_speed, "  e_t rebuilt from the OU form:", rebuilt)
```

The code reproduces every hand number. Now the library. We simulate 2,000 steps from exactly this model (shock sd 0.5), fit `vecm.fit_vecm`, and check that it recovers $\alpha$, $\beta$ and $c$. Then we check that the library's forecast, `vecm.error_correction_signal`, is literally $\alpha(\beta^\top y_t + c)$ with the fitted values.

```python
random_generator = np.random.default_rng(0)
n_steps = 2000
simulated = np.zeros((n_steps, 2))
simulated[0] = [52.0, 20.0]
for step in range(1, n_steps):
    # Delta y_t = alpha (beta' y_(t-1) + c) + shock
    yesterday = simulated[step - 1]
    simulated[step] = yesterday + adjustment_speeds * (hedge_portfolio @ yesterday + constant) + random_generator.normal(0, 0.5, 2)
simulated = pd.DataFrame(simulated, columns=["A", "B"])

simulated_fit = vecm.fit_vecm(simulated)
print("rank picked:", simulated_fit["rank"])
print("beta  (planted 1, -2):    ", simulated_fit["hedge_portfolios"]["relation_1"].round(3).tolist())
print("alpha (planted -0.3, 0.1):", simulated_fit["adjustment_speeds"]["relation_1"].round(3).tolist())
print("c     (planted -10):      ", round(simulated_fit["constants"]["relation_1"], 3))

# The library's signal on the last row, versus the formula with the fitted numbers.
library_forecast = vecm.error_correction_signal(simulated, rank=1, window=n_steps).iloc[-1].to_numpy()
fitted_alpha = simulated_fit["adjustment_speeds"].to_numpy()
fitted_beta = simulated_fit["hedge_portfolios"].to_numpy()
formula_forecast = fitted_alpha @ (fitted_beta.T @ simulated.iloc[-1].to_numpy() + simulated_fit["constants"].to_numpy())
print("library forecast:", library_forecast.round(5), "  formula:", formula_forecast.round(5))
```

## 9. What Johansen estimates, and the trace test

**The problem.** Everything so far assumed you know $r$. With real data you don't. Pick $r$ too low and you miss a spread; too high and you trade a "spread" that is a random walk, betting on a gap that never closes.

**Prerequisites.** Sections 6 and 7; eigenvalues (lecture A1 works one by hand). An **eigenvalue** $\lambda$ of a square matrix $M$ is a number for which some nonzero vector $v$ satisfies $Mv = \lambda v$.

**What Johansen computes.** The Johansen procedure fits $\Delta y_t = \alpha\beta^\top y_{t-1} + \varepsilon_t$ by maximum likelihood with $r$ fixed. The likelihood is maximised by asking: which combinations $\beta^\top y_{t-1}$ of yesterday's levels are most correlated with today's changes $\Delta y_t$? After subtracting the mean from both:

$$
S_{00} = \frac{1}{T}\sum_t \Delta y_t \Delta y_t^\top, \qquad
S_{11} = \frac{1}{T}\sum_t y_{t-1} y_{t-1}^\top, \qquad
S_{10} = \frac{1}{T}\sum_t y_{t-1} \Delta y_t^\top
$$

- $S_{00}$ ($N \times N$): covariance matrix of the changes.
- $S_{11}$ ($N \times N$): covariance matrix of yesterday's levels.
- $S_{10}$ ($N \times N$): cross-covariance, level yesterday with change today.

The answer is the eigenvalues $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_N$ of the matrix $S_{11}^{-1} S_{10} S_{00}^{-1} S_{10}^\top$. Each $\lambda_i$ is between 0 and 1 and is the **squared canonical correlation** of one combination of levels with the changes: $\lambda_i$ near 0 means "this combination of levels predicts nothing about tomorrow" (a random-walk direction), $\lambda_i$ clearly above 0 means "this combination predicts the changes" (a stationary, error-correcting spread). The eigenvectors that go with the $r$ largest eigenvalues are the columns of $\beta$, and $\alpha$ then comes from regressing $\Delta y_t$ on $\beta^\top y_{t-1}$.

**The trace test.** The maximised log-likelihood with rank $r$ is a constant plus $-\frac{T}{2}\sum_{i=1}^{r}\ln(1-\lambda_i)$. The likelihood-ratio statistic for "rank is at most $r$" against "rank is $N$" is twice the gap:

$$
\text{trace}(r) = -T \sum_{i=r+1}^{N} \ln\left(1 - \lambda_i\right)
$$

It adds up the eigenvalues you are claiming are zero. If they really are near 0, each $\ln(1-\lambda_i)$ is near 0 and the statistic is small; one clearly nonzero $\lambda_i$ among them makes it large. Its distribution under the null is not a standard one, so the critical values come from tables (statsmodels has them for up to 12 assets, which is why `fit_vecm` refuses more).

**The sequential rule.** Test $r = 0$; if the statistic is above its critical value, reject and test $r \le 1$; continue until the first null you cannot reject. That $r$ is the estimate. Stopping at the first non-rejection matters, because once a test fails to reject, testing larger $r$ asks about relations the data has not shown.

Nearest related concept: Engle-Granger (lecture 03). Both test for cointegration. They differ in method and output: Engle-Granger runs one OLS regression and an ADF test on the leftover, so it finds one relation and depends on which asset is on the left; Johansen treats all $N$ assets symmetrically and returns a count $r$ plus all $r$ vectors.

**The planted three-asset system.** Y and Z are independent random walks, and $X = 0.5Y + 1.0Z + 10 + s$ with $s$ an OU spread of half-life 5. So $N = 3$, the one true cointegrating vector is $(1, -0.5, -1.0)$ with long-run level 10 (constant $c = -10$), and $r = 1$. Only X is pulled back: the planted speeds are $\alpha_X = 0.5^{1/5} - 1 = -0.129$ and $\alpha_Y = \alpha_Z = 0$.

The cell computes the eigenvalues and trace statistics by hand from the $S$ matrices, then compares them with statsmodels' `coint_johansen`.

```python
def planted_three_asset_system(n_steps=1000, half_life=5, seed=0):
    random_generator = np.random.default_rng(seed)
    walk_y = 50 + np.cumsum(random_generator.normal(size=n_steps))
    walk_z = 50 + np.cumsum(random_generator.normal(size=n_steps))
    spread = data.ou_process(n_steps, half_life=half_life, seed=seed + 7).to_numpy()
    return pd.DataFrame({"X": 0.5 * walk_y + 1.0 * walk_z + 10 + spread, "Y": walk_y, "Z": walk_z})


def johansen_by_hand(levels, level_row="yesterday"):
    # Delta y_t paired with the level y_(t-1) (textbook) or with y_t (what statsmodels does when k_ar_diff=0).
    changes = np.diff(levels, axis=0)
    paired_levels = levels[:-1] if level_row == "yesterday" else levels[1:]
    changes = changes - changes.mean(axis=0)              # subtract the means (the constant)
    paired_levels = paired_levels - paired_levels.mean(axis=0)
    n_rows = len(changes)
    s00 = changes.T @ changes / n_rows                    # covariance of changes
    s11 = paired_levels.T @ paired_levels / n_rows        # covariance of levels
    s10 = paired_levels.T @ changes / n_rows              # levels with changes
    product = np.linalg.solve(s11, s10 @ np.linalg.solve(s00, s10.T))   # S11^-1 S10 S00^-1 S01
    eigenvalues = np.sort(np.linalg.eigvals(product).real)[::-1]
    trace = [-n_rows * np.log(1 - eigenvalues[rank:]).sum() for rank in range(len(eigenvalues))]
    return eigenvalues, np.array(trace)


prices = planted_three_asset_system()
statsmodels_result = coint_johansen(prices.to_numpy(), det_order=0, k_ar_diff=0)   # 0 lagged changes
statsmodels_one_lag = coint_johansen(prices.to_numpy(), det_order=0, k_ar_diff=1)  # 1 lagged change, what fit_vecm uses
critical_5pct = statsmodels_result.cvt[:, 1]              # column 1 = the 5% critical values

eigenvalues, trace_textbook = johansen_by_hand(prices.to_numpy(), "yesterday")
_, trace_today = johansen_by_hand(prices.to_numpy(), "today")
print(pd.DataFrame({
    "null": ["r = 0", "r <= 1", "r <= 2"],
    "eigenvalue (textbook)": eigenvalues.round(4),
    "trace textbook": trace_textbook.round(2),
    "statsmodels, 0 lags": statsmodels_result.lr1.round(2),
    "trace by hand, level y_t": trace_today.round(2),
    "statsmodels, 1 lag": statsmodels_one_lag.lr1.round(2),
    "5% critical value": critical_5pct.round(2),
}).to_string(index=False))
```

**How to read this.** Apply the sequential rule to the textbook column: for $r = 0$ the trace 64.67 is far above 29.80, so reject "no relation". For $r \le 1$ the trace 3.78 is below 15.49, so stop: $r = 1$, the planted answer. The largest eigenvalue, about 0.06, is the one error-correcting spread; the other two are near 0, the two random walks.

**A lesson from statsmodels: check which rows a function lines up.** The "statsmodels, 0 lags" column (76.19, 14.77, 0.92) does not match the textbook column. It is reproduced *exactly* by the hand version that pairs $\Delta y_t$ with today's level $y_t$ instead of yesterday's $y_{t-1}$. So with `k_ar_diff=0`, `coint_johansen` (statsmodels 0.15) lines the levels up one row later than the Johansen formula. $\Delta y_t = y_t - y_{t-1}$ and $y_t$ both contain today's shock $\varepsilon_t$, so they are correlated even when nothing error-corrects, and the trace statistics come out too large. Here it turns a clear non-rejection of $r \le 1$ (3.78 against 15.49) into a close call (14.77), and on pure random walks it finds false relations more often (measured below).

With 1 or more lagged changes, statsmodels lines the rows up correctly. That is why `fit_vecm` runs its rank test with `rank_test_lags = max(k_ar_diff, 1)`: even when the model itself has no $\Gamma$ term, the test gets 1 lagged change. The "statsmodels, 1 lag" column is what the library actually tests. It differs a little from the textbook column because the extra lag is partialled out of both sides first, but it gives the same decision: $r = 1$. The general habit: when a library result does not match the formula, reproduce it by hand on a small case until you know exactly what it computes. That is how this was found.

Now the library on the same data, which runs the rank test and then fits $\alpha$, $\beta$, $c$:

```python
fit = vecm.fit_vecm(prices)   # rank=None: Johansen trace test at 5% picks r
print("rank picked by Johansen:", fit["rank"])
print("\nhedge portfolio beta (planted 1, -0.5, -1.0):")
display(fit["hedge_portfolios"].round(3))
print("\nadjustment speeds alpha (planted -0.129, 0, 0):")
display(fit["adjustment_speeds"].round(3))
print("\nconstant c:", round(fit["constants"]["relation_1"], 2))

spread_speed = (fit["hedge_portfolios"].to_numpy().T @ fit["adjustment_speeds"].to_numpy()).item()   # beta' alpha
print(f"spread speed beta' alpha = {spread_speed:.3f}  ->  phi = {1 + spread_speed:.3f}, "
      f"half-life = {np.log(0.5) / np.log(1 + spread_speed):.1f} steps (planted 5)")
```

```python
figure, charts = plt.subplots(1, 2, figsize=(12, 3.2))
prices.plot(ax=charts[0], title="The three prices: they all wander")
fit["spreads"].plot(ax=charts[1], title="error-correction term beta' y + c", legend=False)
charts[1].axhline(0, color="k", lw=1)
plt.tight_layout();
```

**How to read this.**

- Rank 1, and $\beta \approx (1, -0.46, -0.99)$, close to the planted $(1, -0.5, -1.0)$.
- $\alpha_X = -0.126$, close to the planted $-0.129$: X does the correcting. $\alpha_Y = 0.006$ and $\alpha_Z = -0.013$ are close to 0: they are the weakly exogenous random walks, as built. In real data several assets usually share the correcting.
- The constant is $-11.83$ rather than $-10$. It is not wrong, because $\beta$ is slightly off (Y weight $-0.458$ instead of $-0.5$), and with Y around 50 the portfolio's level shifts by about $0.04 \times 50 = 2$. The constant always goes with its $\beta$; never mix a $c$ from one fit with a $\beta$ from another.
- $\beta^\top\alpha = -0.116$, so the fitted spread has a half-life of about 5.6 steps, against 5 planted.
- On the right, the error-correction term bounces around 0 while every price on the left wanders. That is what cointegration looks like on a chart.

**The library code, line by line.** The body of `fit_vecm` does four things:

1. `rank_test_lags = max(k_ar_diff, 1)`, then `select_coint_rank(price_values, det_order=0, k_ar_diff=rank_test_lags, method="trace", signif=signif)` runs the trace test and the sequential rule, and `.rank` is $r$. This step runs only when you pass `rank=None`. The `max(..., 1)` is the fix from the lesson above.
2. `VECM(price_values, k_ar_diff=k_ar_diff, coint_rank=rank, deterministic="ci").fit()` fits $\alpha$, $\beta$ and $c$ by maximum likelihood with that $r$, with the constant inside the spreads (section 8).
3. `fitted.beta`, `fitted.alpha` and `fitted.det_coef_coint` become the DataFrames `hedge_portfolios`, `adjustment_speeds` and the Series `constants`, labelled with your asset names.
4. `spreads = prices @ hedge_portfolios + constants` computes $\beta^\top y_t + c$ for every row.

With rank 0 it returns empty tables: no relation, nothing to trade.

**When the trace test is wrong, measured.** Two checks with a known answer:

- 300 sets of three *independent* random walks (1,000 rows each). The true rank is 0, so at the 5% level the test should wrongly find $r \ge 1$ about 5% of the time.
- 100 re-draws of the planted system. The true rank is 1; we count how often it finds $r \ge 2$.

We run three versions: `fit_vecm` (the library, rank test with 1 lag), the textbook hand version, and statsmodels' rank test with 0 lags (the row misalignment above).

```python
def rank_from_trace(trace, critical_values):
    # Sequential rule: the first null (r = 0, r <= 1, ...) that is NOT rejected.
    for rank in range(len(trace)):
        if trace[rank] < critical_values[rank]:
            return rank
    return len(trace)

walk_ranks_library, walk_ranks_textbook, walk_ranks_zero_lags = [], [], []
for seed in range(300):
    walks = pd.DataFrame(50 + np.cumsum(np.random.default_rng(1000 + seed).normal(size=(1000, 3)), axis=0), columns=["X", "Y", "Z"])
    walk_ranks_library.append(vecm.fit_vecm(walks)["rank"])
    walk_ranks_textbook.append(rank_from_trace(johansen_by_hand(walks.to_numpy())[1], critical_5pct))
    walk_ranks_zero_lags.append(rank_from_trace(coint_johansen(walks.to_numpy(), 0, 0).lr1, critical_5pct))

planted_ranks_library, planted_ranks_textbook, planted_ranks_zero_lags = [], [], []
for seed in range(100):
    planted = planted_three_asset_system(seed=seed)
    planted_ranks_library.append(vecm.fit_vecm(planted)["rank"])
    planted_ranks_textbook.append(rank_from_trace(johansen_by_hand(planted.to_numpy())[1], critical_5pct))
    planted_ranks_zero_lags.append(rank_from_trace(coint_johansen(planted.to_numpy(), 0, 0).lr1, critical_5pct))

print(f"independent walks, rank >= 1 found: library {np.mean(np.array(walk_ranks_library) >= 1):.1%}"
      f"   textbook {np.mean(np.array(walk_ranks_textbook) >= 1):.1%}"
      f"   statsmodels 0 lags {np.mean(np.array(walk_ranks_zero_lags) >= 1):.1%}   (should be 5%)")
print(f"planted system,    rank >= 2 found: library {np.mean(np.array(planted_ranks_library) >= 2):.0%}"
      f"   textbook {np.mean(np.array(planted_ranks_textbook) >= 2):.0%}"
      f"   statsmodels 0 lags {np.mean(np.array(planted_ranks_zero_lags) >= 2):.0%}")
```

> ⚠️ **Johansen over-detects in samples like ours.** Through `fit_vecm`, the test finds a relation among three independent random walks 7.0% of the time instead of the advertised 5%; the textbook version gives 6.7%. That excess is the usual small-sample problem: the critical values are only exact as $T$ grows without limit. Statsmodels' 0-lag rank test, with its row misalignment, gives 9.7%, which is why the library does not use it. On the planted system every version finds a spurious second relation about 1 run in 7 (14% to 15%); the lag fix does not help there. Treat a rank of $N - 1$ or $N$ with suspicion, and confirm a relation on a second period of data before trading it.
>
> One row is treated differently by the library. For the last null, $r \le N - 1$, `fit_vecm` and `johansen_test` compare the trace statistic with 8.19, not with the 3.84 in the table above. The 3.84 assumes the prices have a steady drift; on prices without one it reports rank $N$ for a correctly cointegrated pair about 3 times in 10. Lecture 02b section 3 has the derivation and the measurement.

## 10. Normalisation: the identity block of $\beta$

**The problem.** If you fit the same data twice with two programs, you can get two different-looking $\beta$s that are both correct. You need to know which part of $\beta$ carries information.

**Prerequisites.** Section 7.

$\Pi = \alpha\beta^\top$ does not pin down $\alpha$ and $\beta$ separately. For any invertible $r \times r$ matrix $Q$,

$$
\alpha \beta^\top = \alpha Q Q^{-1} \beta^\top = (\alpha Q)\left(\beta Q^{-\top}\right)^\top
$$

(insert $Q Q^{-1} = I$, then use $(Q^{-1})^\top\beta^\top = (\beta Q^{-\top})^\top$ with $Q^{-\top}$ the transpose of $Q^{-1}$). So $\alpha Q$ and $\beta Q^{-\top}$ give exactly the same $\Pi$, the same fit and the same forecasts. For $r = 1$, $Q$ is one number $q$: multiply $\beta$ by $1/q$ and $\alpha$ by $q$, and nothing changes. The portfolio "long 1 X, short 0.5 Y" is the same trade as "long 2 X, short 1 Y".

To report one answer, statsmodels picks $Q$ so that the **top $r \times r$ block of $\beta$ is the identity matrix**: asset 1 has weight 1 in relation 1 and weight 0 in the others, asset 2 has weight 1 in relation 2, and so on. For $r = 1$ that just means "weight 1 on the first asset", so the other weights read as minus hedge ratios. The cell fits the planted system with $r = 2$ forced, to show the block.

```python
display(vecm.fit_vecm(prices, rank=2)["hedge_portfolios"].round(3))
```

**How to read this.** The X and Y rows form the $2 \times 2$ identity. Relation 1 is "X plus 1.97 Z" and relation 2 is "Y plus 6.45 Z". Neither looks like the planted $(1, -0.5, -1.0)$, because the planted system only has one relation: forcing $r = 2$ adds a second portfolio that is a random walk, and the normalisation then mixes the planted one with it. The planted vector is still inside the span of the two columns (relation 1 minus 0.5 times relation 2 gives $(1, -0.5, 1.97 - 3.23) = (1, -0.5, -1.26)$, near the truth), but no single column shows it. Two practical consequences:

- Put the asset you would naturally price first, because relation 1 is scaled to weight 1 on it.
- With $r \ge 2$, read the relations as a set, not one by one.

Nearest related concept: the sign of a PCA eigenvector (lecture A1). Both are arbitrary choices that the software fixes by a convention. They differ in size: for an eigenvector only the sign (and length) is free, while for $\beta$ with $r \ge 2$ any invertible mixing $Q$ is free.

## 11. The one-step forecast signal $\alpha(\beta^\top y_t + c)$

**The problem.** `fit_vecm` uses every row, including the future, so a backtest on its spreads is look-ahead (lecture 06). We need the forecast a trader could actually have made at each time $t$.

**Prerequisites.** Sections 7 and 8; lecture 06 (look-ahead).

Take the VECM one step forward: $\Delta y_{t+1} = \alpha(\beta^\top y_t + c) + \varepsilon_{t+1}$. The shock has mean 0 and is unknown at time $t$, so the best forecast of tomorrow's change, given today's prices, is

$$
\widehat{\Delta y}_{t+1} = \alpha \left( \beta^\top y_t + c \right)
$$

- $\widehat{\Delta y}_{t+1}$ (the hat means "forecast"): $N \times 1$, the expected change of each asset from $t$ to $t+1$, in price units.
- $\alpha$, $\beta$, $c$: fitted on rows $t - W + 1, \dots, t$ only, where $W$ is the window length (`window` in the code, for example 250 rows). Refitting every day on a rolling window means no row after $t$ is ever used.

Since `k_ar_diff=0` there is no $\Gamma \Delta y_t$ term, so this is the model's whole one-step forecast. The worked example's step 2 is this formula with fixed parameters.

**The library code.** `error_correction_signal` loops over `end_row` from `window - 1` to the last row. For each one:

1. `window_prices = price_values[end_row - window + 1 : end_row + 1]`: the last $W$ rows up to and including today.
2. `VECM(window_prices, k_ar_diff=0, coint_rank=rank, deterministic="ci").fit()`: fit $\alpha$, $\beta$, $c$ on that window, with the rank you fixed in advance.
3. The line below computes today's $\beta^\top y_t + c$, $r$ numbers.
4. The line after it multiplies by $\alpha$, giving $N$ numbers.

```python
error_term = fitted.beta.T @ todays_prices + np.ravel(fitted.det_coef_coint)
expected_moves[end_row] = fitted.alpha @ error_term
```

The first `window - 1` rows stay NaN. You choose the rank once, on a training period, and pass it in; re-picking it every day makes the signal jump.

Nearest related concept: the z-score signal of lecture 03. Both say "the spread is stretched, bet on it closing". They differ in output: the z-score is one number for the spread, and you decide the legs by hand with the hedge ratio; the VECM forecast is one number per asset, in price units, and already says which leg is expected to move and by how much.

## 12. Trading it

**The problem.** A forecast is not a P&L. We have to turn it into positions, run them through the backtester with the one-row delay, and ask whether the profit is real.

**Prerequisites.** Section 11; lecture 06 (`run_backtest`, Sharpe).

The rule: hold 10 units long of each asset expected to rise and 10 short of each asset expected to fall, $\text{position}_{i,t} = 10 \cdot \operatorname{sign}(\widehat{\Delta y}_{i,t+1})$. `run_backtest` shifts positions by one row, so the position decided at $t$ earns the price change from $t$ to $t+1$. For the real data, where prices differ a lot between assets, we hold about 100 dollars in each asset instead: $\operatorname{sign}(\cdot) \times 100 / \text{price}$ units. The first 250 rows are the warm-up window, so we score the rest. There are no trading costs in these numbers.

```python
def error_correction_backtest(prices, window, dollars_per_asset=None):
    signal = vecm.error_correction_signal(prices, rank=1, window=window)
    if dollars_per_asset is None:
        positions = (10 * np.sign(signal)).fillna(0)                              # 10 units long or short
    else:
        positions = (np.sign(signal) * dollars_per_asset / prices).fillna(0)      # same money in each asset
    return run_backtest(prices, positions)["pnl"]

walks = pd.DataFrame(50 + np.cumsum(np.random.default_rng(4).normal(size=(1000, 3)), axis=0), columns=["X", "Y", "Z"])
for label, test_prices in [("planted relation", prices), ("random walks", walks)]:
    pnl = error_correction_backtest(test_prices, window=250).iloc[250:]
    metrics = performance_metrics(pnl)
    print(f"{label:17s} Sharpe {metrics['sharpe']:5.2f}   total PnL {metrics['total_pnl']:8.1f}")
```

**How to read this.** On the planted relation the Sharpe ratio is 1.44: the forecast has a real, positive edge. On three independent random walks it is 0.02, which is nothing, as it should be. (Rank 1 is forced on the walks here; the signal has to fit a relation that does not exist, and it earns nothing from it.)

### Real data: one Algothon pair

There is no obvious group of tied assets in the Algothon panel, so the pairs screen from lecture 02c (`stats_tests.find_cointegrated_pairs`: Engle-Granger on every pair, with a Benjamini-Hochberg correction at a 10% false discovery rate) picks one, using the **first 250 days only**. The last 250 days are kept for testing.

```python
panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv")
stocks = panel.drop(columns="ALGO")   # ALGO is a basket of the others, not a stock
screen = stats_tests.find_cointegrated_pairs(stocks.iloc[:250])
print("pairs screened:", stocks.shape[1] * (stocks.shape[1] - 1) // 2)
screen[["asset_a", "asset_b", "hedge_ratio", "p_value_adjusted", "passes_fdr", "half_life"]].head(4)
```

```python
real_pair = stocks[["AENO", "NWIG"]]
for label, rows in [("first 250 days", slice(0, 250)), ("last 250 days", slice(250, 500))]:
    real_fit = vecm.fit_vecm(real_pair.iloc[rows])
    print(label, "-> rank", real_fit["rank"],
          "| beta", real_fit["hedge_portfolios"]["relation_1"].round(3).tolist(),
          "| alpha", real_fit["adjustment_speeds"]["relation_1"].round(3).tolist())
```

**How to read this.** Out of 1,225 pairs, one survives the screen, AENO/NWIG, and only just: its adjusted p-value is about 0.054, so it passes at the 10% false discovery rate but would fail at 5%. Johansen agrees there is one relation in both halves, but the NWIG weight moves from $-0.726$ to $-0.897$. A hedge ratio that drifts like that is what lecture A5 (Kalman) handles. The $\alpha$s say both stocks do the correcting in both halves (section 4's sign rule): AENO has $\alpha = -0.093$ then $-0.128$ (it falls when the spread is high), NWIG has $\alpha = 0.174$ then $0.093$ (it rises). Unlike the synthetic pair, neither stock is weakly exogenous here, so both legs of the trade carry part of the expected profit.

Now the rolling signal on this pair, scored on the last 250 days only, for three window lengths, about 100 dollars per asset.

```python
rows = []
for window in [60, 120, 200]:
    metrics = performance_metrics(error_correction_backtest(real_pair, window, dollars_per_asset=100).iloc[250:])
    rows.append({"window": window, "sharpe": round(metrics["sharpe"], 2), "total_pnl": round(metrics["total_pnl"], 1)})
pd.DataFrame(rows)
```

**This is a lead, not a result.** Two of the three windows look very good out of sample (Sharpe 3.18 at 120 days, 2.36 at 200), but:

- the pair was the single winner of a screen over 1,225 pairs on the same panel, and only passed at the looser 10% rate;
- the result swings with the window: 60 days gives a Sharpe of 0.17, about nothing;
- there are no trading costs, and the forecast is small next to the daily noise, so costs reduce it quickly;
- 250 test days is short, and the hedge weights drift between the halves.

Lecture A3 gives the tools to check how much of this is luck (deflated Sharpe, probability of backtest overfitting).

### When it breaks / common mistakes

- **Trading `fit_vecm`'s spread on the same data you fitted it on.** That is look-ahead. Use `error_correction_signal`, or fit on a training period and trade a later one.
- **Re-picking the rank every day.** The rank jumps and so does the signal. Pick it once on a training period.
- **Believing a high rank.** Section 9 measured over-detection: about 7% false relations on random walks (at a 5% level), a spurious extra relation about 1 run in 7. A rank of $N$ means every price looks stationary, not that you found $N$ spreads.
- **Reading $\beta$ without its normalisation.** The first $r$ rows are an identity block by convention (section 10). Put the asset you would price first, and read relations as a set when $r \ge 2$.
- **Mixing a constant from one fit with a $\beta$ from another.** $c$ is only meaningful with the $\beta$ it was fitted with.
- **Too many assets.** The trace test needs a lot of data per asset and is only tabulated up to 12. Group assets first (a pairs screen, a sector) and fit one small VECM per group.
- **Mixing levels and logs.** Fit on prices and the spread is in price units; fit on log prices and it is roughly in percent. Don't mix them in one model.
- **Short samples.** With a few hundred rows the fitted speeds $\alpha$ look faster than they are (Pope, 1990). The original competition code corrected $\alpha$ for this and shrank each entry by its t-statistic; lecture A4 covers shrinkage.

### Check your understanding

1. On the planted three-asset system, $\alpha_Y \approx 0$. What does that say about Y, and would a trade that only holds Y earn anything from the spread?
2. Why can $\Pi$ not have full rank if every price is $I(1)$?
3. A two-asset fit prints $\beta = (1, -0.8)$, $c = -4$, $\alpha = (-0.05, 0.02)$, and today $A = 20$, $B = 20$. Compute the forecast change of each asset.
4. The trace statistics for $N = 3$ are 40.1, 12.0 and 5.0, with 5% critical values 29.80, 15.49 and 3.84. What rank does the sequential rule give, and why is the third statistic not used?
5. One program reports $\beta = (1, -0.5)$ and $\alpha = (-0.2, 0)$; another reports $\beta = (-2, 1)$. What $\alpha$ must the second report for the two fits to be the same model?

## Summary

- A random walk has stationary changes but a wandering level ($I(1)$). Two $I(1)$ prices are cointegrated when some combination $A - \beta B$ is stationary.
- The error-correction equation $\Delta A_t = \alpha_A(A_{t-1} - \beta B_{t-1} - c) + \varepsilon_t$ predicts a price change from yesterday's spread gap. $\alpha_A < 0$ (or $\alpha_B > 0$ for the short leg) means that asset corrects; the spread's own speed is $\beta^\top\alpha$.
- A VAR in levels rewrites exactly, step by step, into $\Delta y_t = \Pi y_{t-1} + \Gamma\Delta y_{t-1} + \varepsilon_t$. $I(1)$ prices force $\Pi$ to have reduced rank $r$, and $\Pi = \alpha\beta^\top$ splits it into hedge portfolios $\beta$ ($N \times r$) and adjustment speeds $\alpha$ ($N \times r$).
- The constant $c$ sits inside the spreads and is minus each spread's long-run level.
- Johansen finds $\beta$ from the eigenvalues of $S_{11}^{-1}S_{10}S_{00}^{-1}S_{10}^\top$; the trace test with the sequential rule picks $r$. Through the library it over-detects: about 7% false relations on random walks at the 5% level, a spurious second relation about 1 run in 7. With 0 lagged changes, statsmodels' rank test pairs today's change with today's level and over-detects more (about 10%), so the library always gives the test 1 lag.
- $\beta$ is normalised so its top $r \times r$ block is the identity; only the span of its columns is unique.
- The trading signal is the one-step forecast $\alpha(\beta^\top y_t + c)$, refitted on a rolling window. On the one real pair that survives the screen (AENO/NWIG, adjusted p about 0.054), out-of-sample Sharpes of 0.17, 3.18 and 2.36 for windows 60, 120, 200 are a lead to check with lecture A3, not a result.

## Answers

**Start here.** (1) A moves by $-0.2 \times 6 = -1.2$ and B by $+0.1 \times 6 = +0.6$. The gap falls by $1.2 + 2 \times 0.6 = 2.4$, to 3.6. (2) The long B leg. A is not expected to move, so the short A leg is only a hedge. (3) A moves up by 0.3 times the gap, so the gap grows by 30% every row. The prices move apart instead of together: this is not error correction. (4) The spread holds 2 units of B for each unit of A, so a move of 1 in B changes the spread by 2.

**Section answers.**

1. Y does not react to the spread: it is weakly exogenous and moves as a random walk. A trade holding only Y has expected profit 0 from the spread; the profit comes from X, and Y (and Z) are in the trade only to hedge away the random walks that X shares with them.
2. If $\Pi$ had full rank it would be invertible, and $y_{t-1} = \Pi^{-1}(\Pi y_{t-1})$ would be a combination of stationary terms (everything else in the VECM is stationary), so every price would be stationary, contradicting $I(1)$.
3. $\beta^\top y + c = 20 - 0.8 \times 20 - 4 = 0$. The spread is exactly at equilibrium, so the forecast is $(0, 0)$ for both assets.
4. $r = 0$: $40.1 > 29.80$, reject. $r \le 1$: $12.0 < 15.49$, cannot reject, stop. So $r = 1$. The third statistic tests "$r \le 2$", a question the rule never reaches because it already stopped at the first non-rejection.
5. $(-2, 1) = -2 \times (1, -0.5)$: $\beta$ was multiplied by $-2$, so $\alpha$ must be divided by $-2$ (section 10 with $r = 1$), giving $\alpha = (0.1, 0)$. Check: $\alpha\beta^\top$ is the same, $(-0.2)(1) = (0.1)(-2)$.

Next: lecture A3, Overfitting statistics: how much of that Sharpe is luck?