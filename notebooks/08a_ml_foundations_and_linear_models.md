# 08a · Machine learning foundations and linear models

This is the first of two lectures on machine learning (ML) for trading. This one builds the setup every model shares (features, target, loss, scoring, honest validation) and then the linear models: ordinary least squares, ridge, lasso and logistic regression. Lecture 08b does the nonlinear models (support vector machines, trees, random forests, gradient boosting), principal component analysis (PCA), and turns predictions into trades.

The lecture opens with a prediction rule made by hand from 16 price moves, with no model at all (**Start here**). Sections 1 to 9 then build the same steps properly.

## What you'll be able to do after this lecture

- Make a prediction rule by hand from a small table, score it on rows it has not seen, and compare it with a baseline.
- Write any prediction problem as a features matrix $X$ of shape $n \times p$, a target $y$, a model $f$ and a loss, and say whether it is regression or classification.
- Derive $R^2$, and explain why a model of tomorrow's **price** gets $R^2 \approx 0.99$ while knowing nothing.
- Build lagged features and a forward target with `shift(-h)` without leaking the future, and show what a shuffled split does to a random walk.
- Score a forecast with the information coefficient (IC, a Spearman rank correlation) and a classifier with its hit rate next to the always-up baseline.
- Derive the least-squares solution $\hat\beta = (X^\top X)^{-1} X^\top y$ by hand, and explain what ridge, lasso and logistic regression change about it.

## What you need first

- Lecture 00 (Python crash course): pandas Series, DataFrames, `.shift`, `.rolling`.
- Lecture 01 (data and order books): the mid price, the bid-ask spread and the book imbalance.
- Lecture 04 (the OU model): the AR(1) recursion with persistence $\phi$. We reuse it to plant a signal.
- Lecture 06 (backtesting) and lecture 07 (validation): walk-forward splits and the embargo.
- Vectors and matrices at the level of "a matrix is a table of numbers and you can multiply a row by a column". Everything past that is built here.

The **Start here** section needs none of these.

> ⚠️ **The rule for both ML lectures:** a model that looks amazing on price data is almost always leaking the future. Treat it as a bug until you have proved it isn't.

```python
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from scipy import stats
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import log_loss, r2_score
from sklearn.model_selection import train_test_split

from systematic import data, ml, orderbook, signals

%matplotlib inline
```

## Start here: a prediction rule made by hand

**The problem.** Machine learning for trading comes down to three steps: look at rows where you already know what happened next, find a rule that would have predicted it, and check the rule on rows it has not seen. Every model in lectures 08a and 08b does those three steps, and the models differ only in how they find the rule. Here are the three steps on 16 price moves, with no model at all.

**Prerequisites:** counting. Nothing else.

**The words.**

- A **feature** is something you know at the moment you make a forecast. Here: whether the price just went up or down.
- The **target** is what you are trying to predict. Here: whether the price goes up or down on the next row.
- A **model** is a rule that turns features into a forecast.
- **Training rows** are the rows used to find the rule. **Test rows** are later rows the rule has never seen, kept back to check it.
- The **hit rate** is the share of forecasts that were right.
- A **baseline** is a rule that needs no skill, such as "always predict up". A model is only worth having if it beats one.

**The data.** Sixteen moves in a row, where U means the price went up and D means it went down:

U U D D U D U D U D D D U D D U

### Step 1: put each move next to the move that followed it

Each row of the working table is one forecast: the move you have just seen (the feature) and the move that came next (the target). Sixteen moves give 15 such rows, numbered 0 to 14. The first is "U, then U" and the second is "U, then D", while the last move has nothing after it, so it gets no row.

### Step 2: find a rule on the training rows

Use rows 0 to 9 for training. Count what followed each kind of move.

| the move you just saw | next move was up | next move was down |
|---|---|---|
| up (5 rows) | 1 | 4 |
| down (5 rows) | 3 | 2 |

After an up move the next move was down 4 times in 5. After a down move it was up 3 times in 5. So the rule is: **predict the opposite of the last move**. On the training rows it is right $4 + 3 = 7$ times in 10, a hit rate of 70%.

### Step 3: check the rule on the test rows

Rows 10 to 14 were not used to make the rule.

| row | the move you just saw | the rule predicts | what happened | right? |
|---|---|---|---|---|
| 10 | down | up | down | no |
| 11 | down | up | up | yes |
| 12 | up | down | down | yes |
| 13 | down | up | down | no |
| 14 | down | up | up | yes |

The rule is right 3 times in 5, a hit rate of 60%, while the baseline "always predict up" is right 2 times in 5 on the same rows, which is 40%.

### What the example shows

1. **The training score is flattering.** The rule was chosen because it fitted rows 0 to 9, so it scores well on them (70%). The number to report is the one from rows it has not seen (60%).
2. **A score needs a baseline next to it.** 60% means something only because "always predict up" gets 40% on the same rows.
3. **Five rows prove nothing.** A coin flip gets 3 or more right out of 5 half of the time. The lecture works with thousands of rows for this reason, and section 5 shows how to judge a hit rate.
4. **The feature has to be known at forecast time.** The rule uses the move that has already happened. A rule that used the next move as its feature would score 100% and be useless, because that number is not known yet. Using information from the future by mistake is called **leakage** (section 6).

| piece of the example | where the lecture builds it |
|---|---|
| features, target, model, and how wrong a forecast is | section 1 |
| why we predict moves and never prices | section 2 |
| building the feature and target columns without using the future | section 3 |
| scoring a forecast and a classifier | sections 4 and 5 |
| training rows before test rows, never shuffled | section 6 |
| models that find the rule for you | sections 7 to 9 |

**Nearest related concept:** the grid search of lecture 07. The similarity: both choose something on earlier data and check it on later data. The difference: a grid search picks among a handful of settings for a strategy a person designed. A model picks the rule itself out of the data, so it has far more freedom to fit noise, and the check on unseen rows matters even more.

The code below does the three steps on the same 16 moves.

```python
moves = pd.Series([1, 1, -1, -1, 1, -1, 1, -1, 1, -1, -1, -1, 1, -1, -1, 1])   # +1 = up, -1 = down

# Step 1. One row per forecast: what you know now (the feature) next to what happened next (the target).
# .shift(-1) moves the column up by one row, so each move is paired with the move after it.
forecast_rows = pd.DataFrame({"move now": moves, "next move": moves.shift(-1)}).dropna().astype(int)
training_rows, test_rows = forecast_rows.iloc[:10], forecast_rows.iloc[10:]

# Step 2. On the training rows, count what followed each kind of move, and keep the most common answer.
counts = pd.crosstab(training_rows["move now"], training_rows["next move"])
display(counts)
rule = counts.idxmax(axis=1)
print("rule (move now -> forecast):", rule.to_dict())

# Step 3. Apply the rule to rows it has not seen.
checked = test_rows.assign(forecast=test_rows["move now"].map(rule))
checked["right"] = checked["forecast"] == checked["next move"]
display(checked)

hit_rates = pd.Series({
    "the rule, on its training rows": (training_rows["move now"].map(rule) == training_rows["next move"]).mean(),
    "the rule, on the test rows": checked["right"].mean(),
    "always predict up, on the test rows": (test_rows["next move"] == 1).mean(),
})
hit_rates.plot.barh(figsize=(8, 2.4), color=["tab:gray", "tab:blue", "tab:orange"], title="Hit rates")
plt.axvline(0.5, color="k", lw=0.8, ls="--"); plt.xlim(0, 1); plt.gca().invert_yaxis();
```

**The code, line by line.**

- `moves.shift(-1)` is the same column moved up by one row, so row 0 holds move 1, row 1 holds move 2, and so on. Next to `moves` it gives "move now" and "next move" on the same row. The last row has no next move, and `.dropna()` removes it.
- `.iloc[:10]` takes the first 10 rows and `.iloc[10:]` the rest. The split is by position, in time order, with the training rows first.
- `pd.crosstab(...)` counts how often each pair of values occurs: it is the count table of step 2, with $-1$ for down and $1$ for up.
- `counts.idxmax(axis=1)` picks, for each row of the count table, the column with the biggest count. That is the rule: after $-1$ forecast $1$, after $1$ forecast $-1$.
- `.map(rule)` looks up the forecast for every test row, and comparing it with `next move` gives `True` where the forecast was right. The `.mean()` of a column of `True` and `False` is the share of `True`, which is the hit rate.

**How to read the output.** The count table and the checked table repeat steps 2 and 3. The bars are the three hit rates: 70% on the training rows, 60% on the test rows, 40% for always-up on the test rows. The dashed line is 50%, what a coin flip gets on average.

**When it breaks / common mistakes.**

- **Reporting the training score.** It measures how well the rule fits rows it was built from, not how well it forecasts.
- **No baseline.** In a market that goes up on 60% of rows, "always up" scores 60% with no skill.
- **Shuffling the rows before splitting.** Then test rows sit between training rows and the rule has seen their neighbours, so split by time instead.
- **A feature from the future.** If any column uses information from after the forecast time, the score is meaningless.
- **Too few test rows.** A hit rate from 5 rows, or 50, is mostly luck.

### Check your understanding (start here)

1. In this example, what is the feature, what is the target, and what is the model?
2. Why is 70% not the number to report for this rule?
3. Someone uses the next move as the feature by mistake. What hit rate do they get, and why is it useless?
4. The rule got 3 of 5 test rows right. Why is that not evidence that it works?

## 1. The supervised learning setup

**The problem.** On the Prosperity CROISSANTS order book (2,000 snapshots, lecture 01) the mid price moves on only about 27% of rows, and when it moves it moves by half a tick or a tick. You want a rule that looks at what you know right now (the last few returns, the book imbalance) and outputs a forecast of the next move. Without a fixed setup for "inputs, answer, rule, score" you cannot compare two rules, and you cannot tell a real forecast from one that copied the answer.

**Prerequisites.** Lecture 00 (DataFrames), lecture 01 (mid price, imbalance).

### Step 1: one row of inputs and one answer

Pick a row $t$ (one timestamp). The **features** on that row are the numbers you know at time $t$, for example the return that just happened and the book imbalance. Write them as a row vector

$$x_t = \begin{bmatrix} x_{t,1} & x_{t,2} & \cdots & x_{t,p} \end{bmatrix}$$

- $x_t$ is the feature vector of row $t$. A **vector** is an ordered list of numbers; here it has $p$ entries.
- $x_{t,j}$ is feature number $j$ on row $t$, for example $x_{t,1}$ = the last return.
- $p$ is the number of features. In this lecture $p = 5$ or $p = 6$.

The **target** $y_t$ is the one number you want to predict for that row, for example the return from $t$ to $t+1$. It is a future value, so you do not know it at time $t$; you only know it later, when you grade the forecast.

### Step 2: stack the rows into a matrix

One row is not enough to learn from, so stack $n$ rows on top of each other:

$$X = \begin{bmatrix} x_{1,1} & x_{1,2} & \cdots & x_{1,p} \\ x_{2,1} & x_{2,2} & \cdots & x_{2,p} \\ \vdots & & & \vdots \\ x_{n,1} & x_{n,2} & \cdots & x_{n,p} \end{bmatrix}, \qquad y = \begin{bmatrix} y_1 \\ y_2 \\ \vdots \\ y_n \end{bmatrix}$$

- $X$ is the **features matrix**: $n$ rows (timestamps) by $p$ columns (features), written $n \times p$. In pandas it is a DataFrame with one column per feature, and in sklearn it is the first argument of `.fit`.
- $y$ is the **target vector**, $n$ entries, one per row of $X$. In pandas it is a Series with the same index as $X$.
- $n$ is the number of rows. Here $n$ is a few thousand.

Row $t$ of $X$ and entry $t$ of $y$ must describe the same timestamp. Section 3 shows what happens when they drift apart by one row.

### Step 3: a model is a function from a row to a forecast

A **model** is a function $f$ that takes one row of features and outputs a forecast:

$$\hat y_t = f(x_t)$$

- $\hat y_t$ ("y hat") is the forecast for row $t$. The hat always marks "estimated by a model".
- $f$ is the model. It has adjustable numbers inside (the **parameters**, for example the weights of a weighted sum). **Fitting** or **training** means choosing those parameters using rows where you already know $y_t$.

### Step 4: a loss says how wrong one forecast is

To choose the parameters you need a number that says how bad a forecast is. That number is the **loss** $L(y_t, \hat y_t)$. The most common one is the **squared error**

$$L(y_t, \hat y_t) = (y_t - \hat y_t)^2$$

It is zero for a perfect forecast and grows with the square of the miss, so a miss of 2 costs four times a miss of 1. Training means choosing the parameters of $f$ that make the **average loss over the training rows** as small as possible:

$$\text{average loss} = \frac{1}{n} \sum_{t=1}^{n} L(y_t, \hat y_t)$$

The squared error is used because it is differentiable everywhere (it has a slope at every point, so calculus finds the minimum, section 7) and because its minimiser for a constant forecast is the average of the targets. The absolute error $\lvert y_t - \hat y_t \rvert$ is the nearest alternative: it also measures the miss, but its minimiser is the median and it has no slope at zero, so there is no closed-form solution.

### Step 5: regression or classification

The type of $y_t$ decides the type of problem:

| | Regression | Classification |
|---|---|---|
| Target $y_t$ | a number, e.g. the next return $+0.0012$ | a label, here up $(+1)$ or down $(-1)$ |
| Forecast $\hat y_t$ | a number | a label, or a probability of "up" |
| Typical loss | squared error | log loss (section 9) |
| Score we use here | IC (section 4) | hit rate vs always-up (section 5) |
| Turned into a trade | size by how big the forecast is | long if up, short if down |

Both are **supervised** learning, because every training row comes with its answer $y_t$. PCA in lecture 08b is **unsupervised**: it gets only $X$, no $y$.

### Worked example by hand

Four rows, $p = 2$ features (last return in %, imbalance), and the next return in % as the target:

| row $t$ | $x_{t,1}$ (last return, %) | $x_{t,2}$ (imbalance) | $y_t$ (next return, %) |
|---|---|---|---|
| 1 | 0.2 | 0.5 | 0.3 |
| 2 | -0.1 | -0.4 | -0.2 |
| 3 | 0.0 | 0.1 | 0.1 |
| 4 | 0.3 | -0.2 | -0.1 |

So $X$ is $4 \times 2$ and $y$ has 4 entries. Take the model $f(x_t) = 0.5\, x_{t,2}$ (half the imbalance). The forecasts are $0.25, -0.2, 0.05, -0.1$, the misses $y_t - \hat y_t$ are $0.05, 0, 0.05, 0$, the squared errors are $0.0025, 0, 0.0025, 0$, and the average loss is $0.005 / 4 = 0.00125$. The model $f(x_t) = 0$ ("nothing happens") has squared errors $0.09, 0.04, 0.01, 0.01$ and average loss $0.0375$, thirty times worse. That comparison against a trivial model is the idea behind $R^2$ in section 2.

```python
# The worked example: 4 rows, 2 features, 1 target. Rows are timestamps, columns are features.
toy_features = pd.DataFrame({"last_return_pct": [0.2, -0.1, 0.0, 0.3], "imbalance": [0.5, -0.4, 0.1, -0.2]})
toy_target = pd.Series([0.3, -0.2, 0.1, -0.1], name="next_return_pct")
print("shape of the features matrix X (n rows, p columns):", toy_features.shape)

half_imbalance_forecast = 0.5 * toy_features["imbalance"]        # the model f(x) = 0.5 * imbalance
squared_errors = (toy_target - half_imbalance_forecast) ** 2      # the loss on each row
print("squared errors:", squared_errors.round(4).tolist(), " average loss:", round(squared_errors.mean(), 5))
print("average loss of the forecast 0:", round((toy_target ** 2).mean(), 5))
```

**On real data** the features matrix is built by `ml.make_lag_features` (section 3). For CROISSANTS it has these dimensions:

```python
book = data.load_order_book(data.SAMPLE_DIR / "prosperity_basket_day.csv", "CROISSANTS")
mid = orderbook.mid_price(book)
imbalance = orderbook.book_imbalance(book)
croissant_features, croissant_target = ml.align_features_and_target(
    ml.make_lag_features(mid, imbalance=imbalance), ml.make_target(mid))
print("X is", croissant_features.shape[0], "rows by", croissant_features.shape[1], "features:", list(croissant_features.columns))
print("y has", len(croissant_target), "entries; fraction of rows where the mid did not move:",
      round((croissant_target == 0).mean(), 3))
```

**How to read it.** $n = 1{,}933$ rows and $p = 6$ features. On 73% of rows the target is exactly 0 because the mid did not move. That matters later, because a classification target (up or down) has to drop those rows, which leaves only about 500.

**When it breaks / common mistakes.**

- Putting something into $X$ that you would not know at time $t$ (any future value). Section 3.
- Rows of $X$ and entries of $y$ that belong to different timestamps. Section 3.
- More features than you have rows to support: with $p$ close to $n$ a model can fit the training rows exactly and learn nothing (section 8 and lecture 08b on bias and variance).

### Check your understanding (section 1)

1. A DataFrame of features has 2,500 rows and 8 columns. What are $n$ and $p$, and what is the shape of $y$?
2. Is "predict whether the next mid move is up or down" regression or classification? What about "predict the next return"?
3. Why does fitting a model need rows where $y_t$ is already known?
4. In the worked example, what average loss does the model $f(x_t) = x_{t,1}$ (copy the last return) get?

## 2. $R^2$, and why we predict returns and never prices

**The problem.** The old IMC Prosperity analysis this library replaces reported a test $R^2$ of 0.9915 for predicting KELP's next mid price. That number sounds like a near-perfect model, but it is what any model gets on any price series, including one that is unpredictable by construction. To see why, you need to know exactly what $R^2$ measures.

**Prerequisites.** Section 1 (loss, average loss). Lecture 02a (a random walk: each step is independent noise, so nothing predicts the next step).

### Step 1: score a model against the trivial forecast

The squared error alone has units (returns squared, or price units squared), so "average loss 0.00125" means nothing until you compare it with something. The natural comparison is the laziest forecast that still uses the data: always predict the average of the targets,

$$\bar y = \frac{1}{n} \sum_{t=1}^{n} y_t$$

- $\bar y$ ("y bar") is the **sample mean** of the targets.

### Step 2: two sums of squared errors

The total squared error of the model is the **residual sum of squares**, and the total squared error of the always-the-average forecast is the **total sum of squares**:

$$\text{SS}_{\text{res}} = \sum_{t=1}^{n} (y_t - \hat y_t)^2, \qquad \text{SS}_{\text{tot}} = \sum_{t=1}^{n} (y_t - \bar y)^2$$

- $\text{SS}_{\text{res}}$: what is left unexplained after the model's forecast. A **residual** is $y_t - \hat y_t$, the miss on row $t$.
- $\text{SS}_{\text{tot}}$: how much the targets vary around their mean. Divided by $n - 1$ it is the sample variance of $y$.

### Step 3: the ratio

$R^2$ (the **coefficient of determination**) is one minus the ratio of the two:

$$R^2 = 1 - \frac{\text{SS}_{\text{res}}}{\text{SS}_{\text{tot}}}$$

Read it term by term. The ratio is "the model's squared error as a fraction of the mean-forecast's squared error". If the model is perfect, $\text{SS}_{\text{res}} = 0$ and $R^2 = 1$. If the model is exactly as good as predicting $\bar y$, the ratio is 1 and $R^2 = 0$. If the model is worse than the mean (possible on test rows), the ratio exceeds 1 and $R^2 < 0$. On the training rows of a least-squares fit with an intercept, $R^2$ also equals the squared correlation between $\hat y_t$ and $y_t$, which is why it is sometimes read as "share of variance explained".

$R^2$ is the nearest relative of the mean squared error (MSE, the average loss from section 1). Both are built from the same $\text{SS}_{\text{res}}$. They differ in that MSE has units and no reference point, while $R^2$ divides by $\text{SS}_{\text{tot}}$, so it is unit-free and compares against the mean forecast.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $y_t$ | target | true value on row $t$ | a return, about $\pm 0.01$ on the synthetic data |
| $\hat y_t$ | forecast | model output for row $t$ | same units as $y_t$ |
| $\bar y$ | sample mean | average of the targets | close to 0 for returns |
| $\text{SS}_{\text{res}}$ | residual sum of squares | model's total squared miss | |
| $\text{SS}_{\text{tot}}$ | total sum of squares | mean-forecast's total squared miss | |
| $R^2$ | coefficient of determination | $1 - \text{SS}_{\text{res}} / \text{SS}_{\text{tot}}$ | 0.001 to 0.02 for a decent return model; 0.99 for any price-level model |

### Worked example by hand

Four targets $y = (1, 3, 4, 6)$ and forecasts $\hat y = (1.1, 2.7, 4.3, 5.9)$.

- The mean: $\bar y = (1 + 3 + 4 + 6) / 4 = 3.5$.
- Residuals $y_t - \hat y_t$: $-0.1, 0.3, -0.3, 0.1$, so $\text{SS}_{\text{res}} = 0.01 + 0.09 + 0.09 + 0.01 = 0.2$.
- Deviations from the mean $y_t - \bar y$: $-2.5, -0.5, 0.5, 2.5$, so $\text{SS}_{\text{tot}} = 6.25 + 0.25 + 0.25 + 6.25 = 13$.
- $R^2 = 1 - 0.2 / 13 = 0.9846$.

(These forecasts come from the least-squares line we derive in section 7.)

```python
toy_true = np.array([1.0, 3.0, 4.0, 6.0])
toy_forecast = np.array([1.1, 2.7, 4.3, 5.9])
residual_sum_of_squares = ((toy_true - toy_forecast) ** 2).sum()        # SS_res
total_sum_of_squares = ((toy_true - toy_true.mean()) ** 2).sum()        # SS_tot
print("by hand: SS_res =", round(residual_sum_of_squares, 4), " SS_tot =", total_sum_of_squares,
      " R^2 =", round(1 - residual_sum_of_squares / total_sum_of_squares, 4))
print("sklearn r2_score:", round(r2_score(toy_true, toy_forecast), 4))
```

### Step 4: the trap, on data with a planted answer

Take a pure **random walk**, $P_{t+1} = P_t + \varepsilon_{t+1}$ with independent steps $\varepsilon$ of standard deviation 1. By construction nothing predicts the next step. Regress tomorrow's price $P_{t+1}$ on today's price $P_t$, with the shuffled split the old notebook used:

```python
random_walk_prices = data.random_walk(2000, start=2000.0, vol=1.0, seed=0)
levels = pd.DataFrame({"price_now": random_walk_prices, "price_next": random_walk_prices.shift(-1)}).dropna()

# Exactly what the old IMC notebook did (wrong twice: price levels AND a shuffled split, section 6).
shuffled_train_table, shuffled_test_table = train_test_split(levels, test_size=0.2, random_state=42)
level_model = LinearRegression().fit(shuffled_train_table[["price_now"]], shuffled_train_table["price_next"])
r2_model = r2_score(shuffled_test_table["price_next"], level_model.predict(shuffled_test_table[["price_now"]]))
# "Persistence" = guess that tomorrow's price is today's price. No model at all.
r2_persistence = r2_score(shuffled_test_table["price_next"], shuffled_test_table["price_now"])
print(f"R^2 of the model on price levels: {r2_model:.4f}")
print(f"R^2 of 'tomorrow = today':        {r2_persistence:.4f}")

# Where the 0.99 comes from: SS_res / n is about the variance of one step,
# SS_tot / n is the variance of the price LEVEL across the test rows.
step_variance = random_walk_prices.diff().var()
level_variance = shuffled_test_table["price_next"].var()
print(f"one-step variance {step_variance:.2f}, variance of the level {level_variance:.1f}, "
      f"1 - ratio = {1 - step_variance / level_variance:.4f}")
```

### Step 5: why the trap happens, from the formula

$R^2 \approx 0.996$ on a series with nothing to predict. The model learnt $\hat P_{t+1} \approx P_t$, which the no-model persistence forecast already gets. Now use the definition. With the persistence forecast, the residual is $P_{t+1} - P_t = \varepsilon_{t+1}$, one step, so

$$\frac{\text{SS}_{\text{res}}}{n} \approx \sigma^2_{\text{step}}, \qquad \frac{\text{SS}_{\text{tot}}}{n} \approx \text{Var}(P), \qquad R^2 \approx 1 - \frac{\sigma^2_{\text{step}}}{\text{Var}(P)}$$

- $\sigma^2_{\text{step}}$ is the variance of one step, 1.00 here.
- $\text{Var}(P)$ is the variance of the price level across the test rows. A random walk wanders, so over 2,000 steps the level spreads out a lot: about 300 here.

The first line divides each sum by $n$ to turn it into an average; the second line substitutes those averages into the definition of $R^2$. So $R^2 \approx 1 - 1/300 \approx 0.997$, and the printed check agrees with the fitted 0.9962. The number is large because the denominator measures how far the price wandered over the whole sample, not because the forecast is good. Any series that wanders far compared with one step gives $R^2$ near 1, whatever the model.

### Step 6: the fix is to predict the return

The one-row **return** is $r_{t+1} = P_{t+1} / P_t - 1$. It does not wander: its variance is the variance of one step, so $\text{SS}_{\text{tot}}$ no longer contains the wandering of the level, and $R^2$ measures only what the model adds. Same random walk, now on returns, with a time-ordered split (first 80% train, last 20% test):

```python
returns = signals.simple_returns(random_walk_prices)
return_table = pd.DataFrame({"return_now": returns, "return_next": returns.shift(-1)}).dropna()
n_train_rows = int(0.8 * len(return_table))   # time-ordered cut: first 80% train, last 20% test
train_table = return_table.iloc[:n_train_rows]
test_table = return_table.iloc[n_train_rows:]
return_model = LinearRegression().fit(train_table[["return_now"]], train_table["return_next"])
test_prediction = return_model.predict(test_table[["return_now"]])
print(f"R^2 on returns: {r2_score(test_table['return_next'], test_prediction):.4f}")
```

The result is about zero and slightly negative (a little worse than predicting the training mean on the test rows), which is the honest answer for a random walk.

### On real data

The CROISSANTS mid, time-ordered split, same two regressions on the price level:

```python
croissant_levels = pd.DataFrame({"mid_now": mid, "mid_next": mid.shift(-1)}).dropna()
n_level_train = int(0.8 * len(croissant_levels))
level_train, level_test = croissant_levels.iloc[:n_level_train], croissant_levels.iloc[n_level_train:]
croissant_level_model = LinearRegression().fit(level_train[["mid_now"]], level_train["mid_next"])
print(f"CROISSANTS, R^2 of a model on the mid level: "
      f"{r2_score(level_test['mid_next'], croissant_level_model.predict(level_test[['mid_now']])):.4f}")
print(f"CROISSANTS, R^2 of 'next mid = this mid':    {r2_score(level_test['mid_next'], level_test['mid_now']):.4f}")
```

**How to read it.** Both are about 0.94, and the model is no better than persistence in the fourth decimal. They are lower than 0.996 because the CROISSANTS mid only wandered between 4,316.5 and 4,328.5 over the day, so $\text{Var}(P)$ is small compared with one tick. Whatever the value, the model's $R^2$ minus the persistence $R^2$ is the only part that would mean anything, and here it is zero.

A good $R^2$ on returns is 0.001 to 0.02, which looks tiny, but returns are mostly noise, and section 4 gives a better score for them.

**When it breaks / common mistakes.**

- Reporting $R^2$ on price levels. Always print the persistence $R^2$ next to it; if they match, the model learnt nothing.
- Reading $R^2$ on the training rows, where it can only go up as you add features. Out of sample is what counts.
- Comparing $R^2$ across different targets (horizon 1 vs horizon 10): $\text{SS}_{\text{tot}}$ changes, so the numbers are on different scales.

### Check your understanding (section 2)

1. A model has $\text{SS}_{\text{res}} = 26$ and $\text{SS}_{\text{tot}} = 13$ on the test rows. What is $R^2$, and what does its sign tell you?
2. Using $R^2 \approx 1 - \sigma^2_{\text{step}} / \text{Var}(P)$: a random walk with step variance 1 has a test-set level variance of 1,000. What $R^2$ does persistence get?
3. Why does switching the target from $P_{t+1}$ to $r_{t+1}$ remove the trap?
4. Your price model has test $R^2 = 0.985$ and persistence has 0.985. How much has the model learnt?

## 3. Lagged features and the target made with `shift(-h)`

**The problem.** A model can only learn from the columns you give it, and every column must be something you would actually know at the moment you trade. One wrong sign in a `.shift` puts tomorrow's price into today's features. Nothing crashes, the model looks brilliant, and it loses money live.

**Prerequisites.** Lecture 00 (`.shift`, `.rolling`), lecture 03 (the rolling z-score), section 1.

### Step 1: the target

The target on row $t$ is the return from now to $h$ rows ahead:

$$y_t = \frac{P_{t+h}}{P_t} - 1$$

- $P_t$: the price on row $t$ (now), for example the mid.
- $P_{t+h}$: the price $h$ rows later, a future value.
- $h$: the **horizon**, a whole number of rows. $h = 1$ is the next row.
- $y_t$: the **forward return**, unit-free, about $\pm 0.01$ on the synthetic data and about $\pm 0.0001$ on CROISSANTS ticks.

In pandas, "the value $h$ rows later" is `prices.shift(-h)`: a negative shift moves values **up** the table, so row $t$ receives the value from row $t+h$. That is the only place in the library that looks into the future, inside `ml.make_target`, and it is allowed only because the target is the answer the model is graded against, never an input:

```python
future_price = prices.shift(-horizon)
future_return = future_price / prices - 1
```

For classification, `make_target(..., kind="classification")` keeps only the sign, $+1$ or $-1$, and turns a return of exactly 0 into NaN (no direction to learn).

### Step 2: lagged features

A **lagged feature** is a past value placed on the current row. `.shift(k)` with $k \ge 0$ moves values **down**, so row $t$ receives the value from row $t-k$, which is the past. The one-step return is $r_t = P_t / P_{t-1} - 1$ (from row $t-1$ to row $t$). `ml.make_lag_features` builds:

- `return_lag_1` $= r_t$, the return that just happened; `return_lag_2` $= r_{t-1}$; `return_lag_5` $= r_{t-4}$. In the code this is `one_step_returns.shift(lag - 1)`, because $r_t$ is already one step before the target $y_t$.
- `zscore_20`: how many standard deviations $P_t$ sits from its average over rows $t-19$ to $t$ (lecture 03).
- `volatility_20`: the standard deviation of $r_{t-19}, \dots, r_t$.
- `imbalance` if you pass one: the book imbalance at row $t$ (lecture 01).

Every one of these uses rows $\le t$ only.

### Step 3: line them up

The features have NaNs at the **start** (a 20-row window needs 20 rows of history) and the target has NaNs at the **end** (the last $h$ rows have no future). `ml.align_features_and_target` glues them side by side by index label and drops every row with a NaN in either, in one step:

```python
both = pd.concat([features, target.rename("target")], axis=1, join="inner")
both = both.dropna()
return both.drop(columns="target"), both["target"]
```

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $P_t$ | price | mid or close on row $t$ | 100 (synthetic), 4,322 (CROISSANTS) |
| $h$ | horizon | rows ahead for the target | 1, or 10 in section 6 |
| $y_t$ | target | forward return $P_{t+h}/P_t - 1$ | $\pm 0.01$ synthetic |
| $r_t$ | one-step return | $P_t / P_{t-1} - 1$, known at $t$ | $\pm 0.01$ synthetic |
| $k$ | lag | rows back for a feature | 1, 2, 5 |

### Worked example by hand

Six prices: $P = (100, 101, 99, 100, 102, 101)$ on rows 0 to 5, horizon $h = 1$.

- One-step returns $r_t$: row 0 NaN; row 1 $101/100 - 1 = 0.0100$; row 2 $99/101 - 1 = -0.0198$; row 3 $100/99 - 1 = 0.0101$; row 4 $0.0200$; row 5 $101/102 - 1 = -0.0098$.
- Target $y_t = P_{t+1}/P_t - 1$ is the return of the **next** row placed on this row: row 0 $0.0100$, row 1 $-0.0198$, row 2 $0.0101$, row 3 $0.0200$, row 4 $-0.0098$, row 5 NaN.
- `return_lag_1` on row $t$ is $r_t$: row 0 NaN, row 1 $0.0100$, ..., row 5 $-0.0098$.

So `return_lag_1` on row 2 is $-0.0198$ (what just happened) and the target on row 2 is $0.0101$ (what happens next). The target on row $t$ equals `return_lag_1` on row $t+1$: they are the same series one row apart. After aligning, rows 1 to 4 survive (row 0 has no feature, row 5 has no target).

```python
six_prices = pd.Series([100.0, 101.0, 99.0, 100.0, 102.0, 101.0], name="price")
by_hand = pd.DataFrame({
    "return_lag_1": six_prices / six_prices.shift(1) - 1,     # looks back one row: safe
    "target": six_prices.shift(-1) / six_prices - 1,          # looks forward one row: only allowed for the target
})
display(by_hand.round(4))

# The library versions give the same columns (zscore and volatility need 20 rows, so we ask for a window of 2).
library_features = ml.make_lag_features(six_prices, lags=(1,), zscore_window=2, vol_window=2)
library_target = ml.make_target(six_prices, horizon=1)
aligned_features, aligned_target = ml.align_features_and_target(library_features, library_target)
display(pd.concat([aligned_features["return_lag_1"], aligned_target], axis=1).round(4))
```

The library drops row 1 as well, because the volatility over a 2-row window needs two returns, and row 1 has only one.

### Synthetic data with a planted signal

We need data where we know exactly how much there is to find. The returns follow an AR(1) (autoregressive of order 1) recursion, the same recursion as the discrete OU model of lecture 04:

$$r_t = \phi \, r_{t-1} + \varepsilon_t$$

- $r_t$: the one-step return on row $t$.
- $\phi$: the **persistence**, the fraction of the last return that carries into the next one. We plant $\phi = 0.15$.
- $\varepsilon_t$: an independent normal shock with standard deviation 0.01 (1%).

In lecture 04, $\phi$ multiplied the gap of a spread from its mean and was close to 1 (slow mean reversion). Here it multiplies a return and is small, so most of each return is fresh noise. The correlation between $r_{t-1}$ and $r_t$ is $\phi$, so the best possible forecast, $\hat y_t = 0.15\, r_t$, has a correlation of 0.15 with the target and no model can beat that. A realistic signal is that weak.

```python
def ar1_prices(n_steps, persistence, seed):
    # Returns follow r_t = persistence * r_{t-1} + shock, shock ~ normal(0, 0.01).
    # persistence is "phi" in the formula above.
    random_generator = np.random.default_rng(seed)
    shocks = random_generator.normal(0.0, 0.01, size=n_steps)
    returns = np.zeros(n_steps)
    for step in range(1, n_steps):
        returns[step] = persistence * returns[step - 1] + shocks[step]
    # Turn returns into prices: start at 100 and compound.
    return pd.Series(100.0 * np.exp(np.cumsum(returns)), name="price")

prices = ar1_prices(3000, persistence=0.15, seed=0)

features = ml.make_lag_features(prices, lags=(1, 2, 5))
target = ml.make_target(prices, horizon=1, kind="regression")
print("before aligning:", len(features), "feature rows,", len(target), "target rows,",
      features.isna().any(axis=1).sum(), "+", target.isna().sum(), "NaN rows")

# Drop the warm-up rows (NaN features) and the last row (NaN target) from BOTH at once.
features, target = ml.align_features_and_target(features, target)
print("after aligning: ", len(features), "rows")
print("correlation of return_lag_1 with the target:", round(features["return_lag_1"].corr(target), 3))
pd.concat([features, target], axis=1).head()
```

**How to read it.** 20 warm-up rows plus the last row are dropped, leaving 2,979. The sample correlation of `return_lag_1` with the target comes out near the planted $\phi = 0.15$ (the printed value). The table shows the target on row 20 equal to `return_lag_1` on row 21: the one-row offset from the worked example.

**On real data**, the CROISSANTS features from section 1 were built the same way, with the book imbalance added as a sixth column.

**When it breaks / common mistakes.**

> ⚠️ **Never `dropna()` the features and the target separately** and then pass `.values` to sklearn. They lose different rows, the arrays shift against each other, and row $t$ of the features gets paired with some other row's target. Nothing crashes. `align_features_and_target` matches by index in one go.

- A feature built with `.shift(-k)`, `.rolling(..., center=True)`, or a statistic of the whole series (`prices.mean()`): the future is in the features.
- The raw price level as a feature for a tree model: it identifies "which part of the sample is this" instead of something that repeats (section 6 uses exactly this to make leakage visible).
- With $h > 1$, neighbouring targets share $h - 1$ price moves. Section 6.

### Check your understanding (section 3)

1. Is `prices.shift(3)` safe to use in a feature? Is `prices.shift(-3)`?
2. With $h = 5$, how many rows at the end of the target are NaN?
3. In the worked example, which feature value on which row equals the target on row 3?
4. Why can no model reach a correlation above about 0.15 with the target on the planted data?

## 4. Scoring a forecast: the information coefficient (IC)

**The problem.** On returns, $R^2$ of a good model is 0.01, and one day with a huge move can swing it from positive to negative. You need a score that asks the question a trader cares about, "when I forecast a bigger return, was the return actually bigger?", and that a few outlier rows cannot dominate.

**Prerequisites.** Lecture 00b, section 5.4 (correlation), section 3.

### Step 1: correlation

The **Pearson correlation** of two series $a$ and $b$ over $N$ rows is

$$\text{corr}(a, b) = \frac{\sum_t (a_t - \bar a)(b_t - \bar b)}{\sqrt{\sum_t (a_t - \bar a)^2}\, \sqrt{\sum_t (b_t - \bar b)^2}}$$

It is between $-1$ and $1$. The numerator is positive when $a$ and $b$ are above their means on the same rows; the denominator rescales so the units cancel. Its weakness is that one row with a huge $b_t$ contributes a huge product and can decide the sign on its own.

### Step 2: replace values by ranks

The **rank** of a value is its position when the series is sorted from smallest (rank 1) to largest (rank $N$). Ranks are always $1, 2, \dots, N$, whatever the size of the outliers. Tied values get the average of the ranks they span (two values tied for places 3 and 4 both get 3.5).

### Step 3: the Spearman correlation is the Pearson correlation of the ranks

$$\text{IC} = \rho_S = \text{corr}\big(\text{rank}(\hat y),\ \text{rank}(y)\big)$$

- $\hat y$: the out-of-sample forecasts, one per test row.
- $y$: the returns that actually happened on those rows.
- $\rho_S$: the **Spearman rank correlation**. In trading, when it is computed between forecasts and realised returns, it is called the **information coefficient**.

When there are no ties, this simplifies to a formula you can do by hand:

$$\rho_S = 1 - \frac{6 \sum_t d_t^2}{N (N^2 - 1)}$$

- $d_t$: the rank of $\hat y_t$ minus the rank of $y_t$ on row $t$.
- $N$: the number of rows scored.

The derivation: for ranks $1, \dots, N$ the mean is $(N+1)/2$ and the sum of squared deviations is $N(N^2-1)/12$ on both sides, so the Pearson denominator is a fixed number; expanding $\sum d_t^2 = \sum (\text{rank}_a - \text{rank}_b)^2$ shows the Pearson numerator equals $N(N^2-1)/12 - \frac{1}{2}\sum d_t^2$, and dividing gives the line above.

### Step 4: how big is big

- IC near 0: no skill. Negative: the forecast works backwards.
- On the planted data the ceiling is about 0.15 (section 3).
- On real markets an IC of 0.02 to 0.05, used on thousands of trades, can be worth money: the edge per trade is small, but the noise averages out over many trades.
- **Noise band:** with $N$ independent forecasts, an IC within about $\pm 2/\sqrt{N}$ of zero is consistent with luck. For $N = 1{,}750$ that is $\pm 0.048$.

The IC is the nearest relative of $R^2$. Both measure how well the forecast tracks the outcome, and for a least-squares fit in sample $R^2$ is the squared Pearson correlation. They differ in that the IC ignores the scale of the forecast (a forecast ten times too big has the same IC) and uses ranks, so it only scores the ordering.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $\hat y_t$ | forecast | model output on test row $t$ | |
| $y_t$ | realised return | what happened | |
| $d_t$ | rank difference | rank of $\hat y_t$ minus rank of $y_t$ | integers |
| $N$ | rows scored | test rows | 1,750 synthetic, about 1,100 CROISSANTS |
| $\rho_S$ | Spearman correlation, the IC | correlation of ranks | 0.12 synthetic linear, 0.32 CROISSANTS |

### Worked example by hand

Five rows. Forecasts $\hat y = (0.3, -0.1, 0.2, 0.0, -0.4)$, realised $y = (0.5, 0.1, -0.2, 0.3, -0.6)$.

- Ranks of $\hat y$ (smallest is 1): $-0.4 \to 1$, $-0.1 \to 2$, $0.0 \to 3$, $0.2 \to 4$, $0.3 \to 5$, so in row order $(5, 2, 4, 3, 1)$.
- Ranks of $y$: $-0.6 \to 1$, $-0.2 \to 2$, $0.1 \to 3$, $0.3 \to 4$, $0.5 \to 5$, so in row order $(5, 3, 2, 4, 1)$.
- Differences $d = (0, -1, 2, -1, 0)$, squares $(0, 1, 4, 1, 0)$, sum 6.
- $\rho_S = 1 - 6 \cdot 6 / (5 \cdot 24) = 1 - 36/120 = 0.7$.

```python
toy_forecasts = pd.Series([0.3, -0.1, 0.2, 0.0, -0.4])
toy_realised = pd.Series([0.5, 0.1, -0.2, 0.3, -0.6])
forecast_ranks = toy_forecasts.rank()      # 1 = smallest
realised_ranks = toy_realised.rank()
rank_differences = forecast_ranks - realised_ranks
n_rows = len(toy_forecasts)
print("ranks of forecasts:", forecast_ranks.tolist(), " ranks of realised:", realised_ranks.tolist())
print("by hand:", 1 - 6 * (rank_differences ** 2).sum() / (n_rows * (n_rows ** 2 - 1)))
print("Pearson correlation of the ranks:", round(np.corrcoef(forecast_ranks, realised_ranks)[0, 1], 4))
print("scipy spearmanr:", round(stats.spearmanr(toy_forecasts, toy_realised).statistic, 4),
      " ml.information_coefficient:", round(ml.information_coefficient(toy_forecasts, toy_realised), 4))
```

The library function matches by index, drops NaNs, and calls `scipy.stats.spearmanr`:

```python
both = pd.concat([predictions.rename("prediction"), realised.rename("realised")], axis=1, join="inner")
both = both.dropna()
...
return float(stats.spearmanr(both["prediction"], both["realised"]).statistic)
```

It skips scipy's p-value on purpose: that p-value assumes independent rows, and overlapping targets are not independent (section 6).

### Planted data: the IC of the best possible forecast

On the AR(1) data the best forecast is $0.15\, r_t$, which we can write down without fitting anything because we planted $\phi$. Its IC on the last 1,750 rows is the ceiling for every model in these two lectures:

```python
last_rows = target.index[-1750:]
oracle_forecast = 0.15 * features["return_lag_1"]     # the true conditional mean, phi * r_t
oracle_ic = ml.information_coefficient(oracle_forecast.loc[last_rows], target.loc[last_rows])
print(f"IC of the true-model forecast on the last 1,750 rows: {oracle_ic:.3f}")
print(f"noise band 2 / sqrt(N) for N = 1,750: {2 / np.sqrt(1750):.3f}")
```

### On real data: a signal with no model at all

On CROISSANTS, take the raw book imbalance as the forecast (more volume on the bid than the ask means "up"). No fitting, so nothing can leak:

```python
raw_signal_table = pd.concat([imbalance.rename("imbalance"), ml.make_target(mid)], axis=1).dropna()
raw_imbalance_ic = ml.information_coefficient(raw_signal_table["imbalance"], raw_signal_table["target"])
print(f"IC of the raw imbalance vs the next mid return on CROISSANTS: {raw_imbalance_ic:.3f} over {len(raw_signal_table)} rows")
```

**How to read it.** The planted ceiling comes out near 0.15, more than three times the noise band. The raw CROISSANTS imbalance has an IC of about 0.31 with no model: when the best bid has more volume than the best ask, the mid tends to tick up next. That is a known order-book effect and a large IC. Whether it makes money is a separate question that section 8 answers (it does not, after the spread).

**When it breaks / common mistakes.**

- Overlapping targets ($h > 1$): neighbouring rows are nearly the same observation, so the effective $N$ is about $N/h$ and the noise band is wider than $2/\sqrt{N}$.
- Ties: on CROISSANTS 73% of targets are exactly 0, so many ranks are tied. scipy uses average ranks, which is correct, but the hand formula with $d_t^2$ no longer applies.
- Trying 20 models and reporting the best IC overstates it (lecture 07, multiple testing).
- High IC is not profit. It ignores the size of the move relative to costs.

### Check your understanding (section 4)

1. Forecasts $(1, 2, 3)$ and realised $(10, 30, 20)$. Compute the IC by hand.
2. You multiply every forecast by 100. What happens to the IC? To $R^2$?
3. You score 400 independent forecasts and get IC = 0.06. Is that clearly more than luck?
4. Why can one huge outlier day change a Pearson correlation a lot but a Spearman correlation only a little?

## 5. Scoring a classifier: hit rate vs the always-up baseline

**The problem.** A classifier outputs up or down. "It was right 53% of the time" sounds like an edge, but if the price went up on 54% of the test rows, the rule "always say up" scores 54% and needs no model. The hit rate means nothing until it sits next to that baseline.

**Prerequisites.** Section 1 (classification), section 4.

### Step 1: the hit rate

$$H = \frac{1}{N} \sum_{t=1}^{N} \mathbf{1}\big[\operatorname{sign}(\hat y_t) = \operatorname{sign}(y_t)\big]$$

- $H$: the **hit rate**, the fraction of test rows where the predicted direction was right.
- $\mathbf{1}[\cdot]$: the **indicator**, 1 if the statement inside is true and 0 if false.
- $\operatorname{sign}(\cdot)$: $+1$ for a positive number, $-1$ for a negative one. Rows where the price did not move ($y_t = 0$) are skipped: there is no direction to get right.

### Step 2: the trivial baselines

$$\pi_{\text{up}} = \frac{\#\{t : y_t > 0\}}{N}$$

- $\pi_{\text{up}}$: the fraction of test rows that went up. This is exactly the hit rate of "always predict up", and $1 - \pi_{\text{up}}$ is the hit rate of "always predict down".

### Step 3: the edge

$$\text{edge} = H - \max(\pi_{\text{up}},\ 1 - \pi_{\text{up}})$$

Positive means the model beat the better of the two trivial rules. This bar is a little unfair to the model, because the baseline knows which way the test period went, and the model does not. That is fine, because a model that cannot clear it has not shown an edge.

The hit rate is the classification counterpart of the IC. Both ask whether forecast and outcome move together. They differ in that the hit rate only uses the sign, so it ignores both the size of the forecast and the size of the move; a model that is right on many tiny moves and wrong on the big ones has a good hit rate and loses money.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $H$ | hit rate | fraction of right directions | 0.51 to 0.54 synthetic, 0.71 CROISSANTS |
| $\pi_{\text{up}}$ | up fraction | hit rate of always-up | 0.486 synthetic test rows |
| edge | edge | $H$ minus the better trivial hit rate | 0.01 to 0.02 synthetic |

### Worked example by hand

Six rows. Predicted signs $(+, +, -, +, -, +)$, realised signs $(+, -, -, +, +, +)$.

- Right on rows 1, 3, 4, 6, wrong on rows 2 and 5: $H = 4/6 = 0.667$.
- Realised up on rows 1, 4, 5, 6: $\pi_{\text{up}} = 4/6 = 0.667$.
- Edge $= 0.667 - \max(0.667, 0.333) = 0$. A 67% hit rate, and no edge at all.

```python
toy_predicted_sign = np.array([1, 1, -1, 1, -1, 1])
toy_realised_sign = np.array([1, -1, -1, 1, 1, 1])
hit_rate_by_hand = (toy_predicted_sign == toy_realised_sign).mean()
up_fraction_by_hand = (toy_realised_sign > 0).mean()
print("by hand: hit rate", round(hit_rate_by_hand, 3), " always-up", round(up_fraction_by_hand, 3),
      " edge", round(hit_rate_by_hand - max(up_fraction_by_hand, 1 - up_fraction_by_hand), 3))
print(ml.classification_report_simple(toy_predicted_sign, toy_realised_sign))
```

`fraction_predicted_up` is extra: if it is near 1.0, the model has learnt "always up" and its hit rate is just $\pi_{\text{up}}$.

**Planted data and real data.** Every classifier in these lectures is scored this way. On the planted data the always-up hit rate of the test rows is 0.486 (they went down slightly more often), so the bar is $\max(0.486, 0.514) = 0.514$. The logistic regression in section 9 and the tree models in lecture 08b report their edge over it.

**When it breaks / common mistakes.**

- Reporting a hit rate without $\pi_{\text{up}}$ next to it.
- Using it to judge profit: it ignores how big the moves are. Backtest the PnL (lecture 08b, the section on turning predictions into positions).
- On tick data most rows do not move, so the classification target drops them, and $N$ becomes much smaller than the row count (519 of 1,933 on CROISSANTS).

### Check your understanding (section 5)

1. A model has hit rate 0.55 on a test period where 58% of rows went up. What is its edge?
2. A model predicts "up" on every row. What are its hit rate and edge?
3. Why are rows with $y_t = 0$ skipped?

## 6. Leakage, and the shuffled-split demo

**The problem.** sklearn's `train_test_split` **shuffles rows by default**. On time series that puts row $t+1$ in the training set and row $t$ in the test set. The model can then look up the answer from a neighbour instead of learning anything. This is the second error in the old IMC notebook, and on a random walk it produces an IC that would be world-class if it were real.

**Prerequisites.** Section 3 (targets with $h > 1$), section 4 (IC), lecture 07 (walk-forward splits, embargo).

### Step 1: what leakage is

**Leakage** is any path by which information from the test rows (their targets, or values from after them) reaches the model during training. The test score then measures memory, not prediction.

### Step 2: why a shuffled split leaks on time series

The leak comes through two separate channels:

1. **Neighbouring rows look alike.** Slow features (the price level, a 20-row z-score) are nearly identical on rows $t$ and $t+1$, so a flexible model can identify "this is the stretch around row $t$" and return the targets it saw there.
2. **Overlapping targets.** With horizon $h$, the target on row $t$ is built from the moves $t \to t+1, \dots, t+h-1 \to t+h$, and the target on row $t+1$ from $t+1 \to t+2, \dots, t+h \to t+h+1$. They share $h - 1$ of their $h$ moves. If row $t+1$ is in training and row $t$ in test, the model has already seen most of the test answer.

### Step 3: the fix: walk forward, with an embargo

`ml.walk_forward_predict` trains on rows strictly before each test block, predicts the block, then refits with more history:

```
fold 1: [ train: rows 0-999 ][ embargo ][ test 250 rows ]
fold 2: [ train: rows 0-1249           ][ embargo ][ test 250 rows ]
...
```

The **embargo** is a gap of skipped rows between the last training row and the first test row. The last training row's target uses prices up to $t_{\text{last}} + h$, so with an $h$-row target an embargo of at least $h - 1$ rows removes every overlap. Inside the function, every fold is checked:

```python
assert train_rows.max() + embargo < test_rows.min(), "training rows overlap the test block"
fold_model = clone(model)
fold_model.fit(feature_values[train_rows], target_values[train_rows])
```

`clone` makes a fresh unfitted copy of the model with the same settings, so nothing learnt in one fold carries into the next.

### Planted data: a random walk, where the true IC is 0

The setup uses horizon $h = 10$, the usual features plus the price level, and a random forest with no depth limit. (Lecture 08b builds random forests from zero. Here, treat it as a flexible model that can memorise training rows.)

```python
walk = data.random_walk(3000, start=1000.0, vol=1.0, seed=3)
horizon = 10
walk_features = ml.make_lag_features(walk)
walk_features["price_level"] = walk   # a slow-moving feature that identifies "when" a row is
walk_features, walk_target = ml.align_features_and_target(walk_features, ml.make_target(walk, horizon=horizon))

def big_forest():
    return ml.get_model("random_forest_regression", max_depth=None, min_samples_leaf=1)

# WRONG: shuffled split.
shuffled_train_features, shuffled_test_features, shuffled_train_target, shuffled_test_target = train_test_split(
    walk_features, walk_target, test_size=0.2, random_state=42)
shuffled_model = big_forest().fit(shuffled_train_features, shuffled_train_target)
shuffled_prediction = pd.Series(shuffled_model.predict(shuffled_test_features), index=shuffled_test_target.index)
shuffled_ic = ml.information_coefficient(shuffled_prediction, shuffled_test_target)

# RIGHT: walk forward in time, with an embargo of horizon - 1 rows so no target overlaps the test block.
walk_prediction = ml.walk_forward_predict(big_forest(), walk_features, walk_target,
                                          train_len=1000, test_len=250, embargo=horizon - 1)
honest_ic = ml.information_coefficient(walk_prediction, walk_target.loc[walk_prediction.index])

print(f"IC with a shuffled split:   {shuffled_ic:+.3f}")
print(f"IC walking forward in time: {honest_ic:+.3f}")
```

**How to read it.** The shuffled split "finds" an IC of about 0.47 in a random walk. Walking forward, the same model on the same data gets about 0, which is the truth.

### On real data: shuffling inflates a real signal too

CROISSANTS has a real signal (section 4), so we run the same experiment on it, with $h = 10$ and the price level added:

```python
croissant_h10_features, croissant_h10_target = ml.align_features_and_target(
    ml.make_lag_features(mid, imbalance=imbalance), ml.make_target(mid, horizon=10))
croissant_h10_features["price_level"] = mid.loc[croissant_h10_features.index]

shuffled_parts = train_test_split(croissant_h10_features, croissant_h10_target, test_size=0.2, random_state=42)
shuffled_train_x, shuffled_test_x, shuffled_train_y, shuffled_test_y = shuffled_parts
croissant_shuffled_model = big_forest().fit(shuffled_train_x, shuffled_train_y)
croissant_shuffled_ic = ml.information_coefficient(
    pd.Series(croissant_shuffled_model.predict(shuffled_test_x), index=shuffled_test_y.index), shuffled_test_y)

croissant_walk_prediction = ml.walk_forward_predict(big_forest(), croissant_h10_features, croissant_h10_target,
                                                    train_len=800, test_len=200, embargo=9)
croissant_walk_ic = ml.information_coefficient(croissant_walk_prediction,
                                               croissant_h10_target.loc[croissant_walk_prediction.index])
print(f"CROISSANTS, horizon 10: shuffled IC {croissant_shuffled_ic:+.3f}, walk-forward IC {croissant_walk_ic:+.3f}")
```

**How to read it.** Walking forward, the forest gets an IC of about 0.14 at horizon 10, a real effect (the imbalance). The shuffled split reports about 0.54, nearly four times as much. Leakage creates fake signals and it also inflates real ones, so you cannot use a shuffled score even as a rough guide.

**When it breaks / common mistakes.**

- `train_test_split` with its default `shuffle=True`. Use `walk_forward_predict`, or `validation.train_test_split_time`.
- No embargo with a multi-step target. Use `embargo >= horizon - 1`.
- A feature that is a shifted copy of the target. If $y_t$ is the return from $t$ to $t+5$ and a feature is the return from $t-5$ to $t$, then the feature on row $t+5$ equals $y_t$. That is harmless when walking forward with an embargo, and a disaster with a shuffled split. The old IMC notebook had both.
- Fitting anything (a scaler, PCA, a hedge ratio, hyperparameters) on all rows before splitting. `get_model` puts scalers inside a sklearn `Pipeline` so they refit on each fold's training rows.

### Check your understanding (section 6)

1. With $h = 20$, what is the smallest embargo that removes target overlap?
2. Why does adding the price level make the shuffled-split leak worse for a tree model?
3. A shuffled split gives IC 0.30 and walk-forward gives 0.05. Which do you report, and what does the gap tell you?
4. Why does `walk_forward_predict` call `clone(model)` on every fold?

## 7. Linear regression (ordinary least squares)

**The problem.** On the planted data the next return is $0.15$ times the last return plus noise. A model that weights each feature by a number and adds them up can find that 0.15, but only if we have a rule for choosing the weights from data. Least squares is that rule, and every other model in these lectures is compared with it.

**Prerequisites.** Section 1 (features matrix, squared loss), section 3. From algebra: a derivative is zero at a minimum.

### Step 1: one feature, a weighted sum

The model is a straight line:

$$\hat y_t = \beta_0 + \beta_1 x_{t,1}$$

- $\beta_0$: the **intercept**, the forecast when the feature is 0.
- $\beta_1$: the **slope** or **coefficient**, how much the forecast changes per unit of the feature. On the planted data with $x_{t,1} = r_t$ we hope for $\beta_1 \approx 0.15$.

### Step 2: many features, in matrix form

With $p$ features, $\hat y_t = \beta_0 + \beta_1 x_{t,1} + \dots + \beta_p x_{t,p}$. To handle the intercept the same way as the other weights, add a column of ones to the left of $X$, so $X$ becomes $n \times (p + 1)$ and $\beta_0$ multiplies 1 on every row. Then all $n$ forecasts at once are one **matrix-vector product**:

$$\hat y = X \beta, \qquad \beta = \begin{bmatrix} \beta_0 \\ \beta_1 \\ \vdots \\ \beta_p \end{bmatrix}$$

- $\beta$: the **coefficient vector**, $p + 1$ entries.
- $X\beta$: entry $t$ is row $t$ of $X$ times $\beta$, multiplied entry by entry and summed, which is exactly $\beta_0 + \beta_1 x_{t,1} + \dots$. The result has $n$ entries, one forecast per row.

### Step 3: the transpose

The **transpose** $X^\top$ flips a matrix over its diagonal: row $t$ of $X$ becomes column $t$ of $X^\top$, so an $n \times (p+1)$ matrix becomes $(p+1) \times n$. Two products matter here:

- $X^\top X$ is $(p+1) \times (p+1)$. Entry $(j, k)$ is $\sum_t x_{t,j}\, x_{t,k}$, the sum of products of feature $j$ and feature $k$ over all rows. It summarises how the features vary together.
- $X^\top y$ is $(p+1) \times 1$. Entry $j$ is $\sum_t x_{t,j}\, y_t$, how feature $j$ varies with the target.

For a vector $v$, $v^\top v = \sum_t v_t^2$, the sum of its squared entries. Transposes reverse products: $(AB)^\top = B^\top A^\top$.

### Step 4: the loss in matrix form

The residual vector is $y - X\beta$, and the sum of squared residuals is

$$J(\beta) = \sum_{t=1}^{n} (y_t - \hat y_t)^2 = (y - X\beta)^\top (y - X\beta)$$

The second form uses $v^\top v = \sum v_t^2$ with $v = y - X\beta$. **Least squares** chooses the $\beta$ that makes $J(\beta)$ as small as possible.

### Step 5: expand

Multiply out the product, using $(X\beta)^\top = \beta^\top X^\top$ (transposes reverse products):

$$\begin{aligned}
J(\beta) &= y^\top y - y^\top X\beta - \beta^\top X^\top y + \beta^\top X^\top X \beta \\
&= y^\top y - 2\, \beta^\top X^\top y + \beta^\top X^\top X \beta
\end{aligned}$$

The second line uses the fact that $y^\top X \beta$ is a single number ($1 \times 1$), and a single number equals its own transpose, $\beta^\top X^\top y$, so the two middle terms are the same and combine into $-2\,\beta^\top X^\top y$.

### Step 6: set the gradient to zero

The **gradient** $\partial J / \partial \beta$ is the vector of slopes of $J$, one per coefficient. At the minimum every slope is zero. Two rules from matrix calculus: the gradient of $\beta^\top a$ is $a$, and the gradient of $\beta^\top A \beta$ is $2A\beta$ when $A$ is symmetric ($X^\top X$ is: entry $(j,k)$ equals entry $(k,j)$). The term $y^\top y$ does not contain $\beta$, so its gradient is 0:

$$\frac{\partial J}{\partial \beta} = -2\, X^\top y + 2\, X^\top X \beta = 0$$

Divide by 2 and move $X^\top y$ to the right side:

$$X^\top X \beta = X^\top y$$

These are the **normal equations**: $p + 1$ linear equations in $p + 1$ unknowns.

### Step 7: the inverse

The **identity matrix** $I$ is the square matrix with 1 on the diagonal and 0 elsewhere; $I\beta = \beta$ for any $\beta$. The **inverse** $A^{-1}$ of a square matrix $A$ is the matrix with $A^{-1} A = I$, so multiplying by $A^{-1}$ undoes multiplying by $A$. For a $2 \times 2$ matrix:

$$\begin{bmatrix} a & b \\ c & d \end{bmatrix}^{-1} = \frac{1}{ad - bc} \begin{bmatrix} d & -b \\ -c & a \end{bmatrix}$$

The number $ad - bc$ is the **determinant**. If it is 0 there is no inverse. For $X^\top X$ that happens when one feature column is an exact combination of others (for example the same feature in two units), because then many different $\beta$ give the same forecasts. Multiply both sides of the normal equations on the left by $(X^\top X)^{-1}$:

$$\hat\beta = (X^\top X)^{-1} X^\top y$$

That is the **ordinary least squares (OLS)** estimate. The hat on $\beta$ marks it as estimated from data. In code you solve $X^\top X \beta = X^\top y$ with `np.linalg.solve` instead of forming the inverse: it gives the same answer with less rounding error.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $X$ | features matrix | $n \times (p+1)$, first column all ones | $1{,}000 \times 6$ on the first training fold |
| $y$ | target vector | $n$ forward returns | |
| $\beta$ | coefficients | $p + 1$ weights, $\beta_0$ the intercept | $\beta_1 \approx 0.15$ planted |
| $X^\top$ | transpose | rows and columns swapped | |
| $X^\top X$ | cross-product matrix | sums of products of feature pairs | $(p+1) \times (p+1)$ |
| $(X^\top X)^{-1}$ | inverse | undoes multiplication by $X^\top X$ | exists if no feature is a combination of others |
| $J(\beta)$ | sum of squared residuals | the loss being minimised | |
| $\hat\beta$ | OLS estimate | $(X^\top X)^{-1} X^\top y$ | |

### Worked example by hand

Four rows, one feature $x = (0, 1, 2, 3)$, target $y = (1, 3, 4, 6)$. With the column of ones:

$$X = \begin{bmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \\ 1 & 3 \end{bmatrix}, \qquad X^\top X = \begin{bmatrix} 4 & 6 \\ 6 & 14 \end{bmatrix}, \qquad X^\top y = \begin{bmatrix} 14 \\ 29 \end{bmatrix}$$

- $X^\top X$: top-left is $\sum 1 \cdot 1 = 4$ (the row count), off-diagonal $\sum 1 \cdot x_t = 0+1+2+3 = 6$, bottom-right $\sum x_t^2 = 0+1+4+9 = 14$.
- $X^\top y$: $\sum y_t = 14$ and $\sum x_t y_t = 0 + 3 + 8 + 18 = 29$.
- Determinant $4 \cdot 14 - 6 \cdot 6 = 20$, so $(X^\top X)^{-1} = \frac{1}{20}\begin{bmatrix} 14 & -6 \\ -6 & 4 \end{bmatrix}$.
- $\hat\beta = \frac{1}{20}\begin{bmatrix} 14 \cdot 14 - 6 \cdot 29 \\ -6 \cdot 14 + 4 \cdot 29 \end{bmatrix} = \frac{1}{20}\begin{bmatrix} 22 \\ 32 \end{bmatrix} = \begin{bmatrix} 1.1 \\ 1.6 \end{bmatrix}$.

So $\hat y_t = 1.1 + 1.6\, x_t$: forecasts $1.1, 2.7, 4.3, 5.9$, the ones that gave $R^2 = 0.9846$ in section 2.

```python
design_matrix = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])   # column of ones, then the feature
toy_targets = np.array([1.0, 3.0, 4.0, 6.0])
cross_products = design_matrix.T @ design_matrix          # X^T X  (".T" is the transpose, "@" is matrix multiplication)
feature_target_products = design_matrix.T @ toy_targets   # X^T y
print("X^T X =\n", cross_products, "\nX^T y =", feature_target_products)
print("inverse of X^T X =\n", np.linalg.inv(cross_products))
print("beta from the inverse:", np.linalg.inv(cross_products) @ feature_target_products)
print("beta from solve:      ", np.linalg.solve(cross_products, feature_target_products))

# sklearn adds the intercept itself, so give it only the feature column.
toy_linear = LinearRegression().fit(design_matrix[:, [1]], toy_targets)
print("sklearn LinearRegression: intercept", round(toy_linear.intercept_, 4), " slope", round(toy_linear.coef_[0], 4))
```

### Planted data: does OLS recover $\phi = 0.15$?

First the normal equations by hand on the first 1,000 rows with only `return_lag_1`, then sklearn with all five features:

```python
first_fold_rows = slice(0, 1000)
one_feature_design = np.column_stack([np.ones(1000), features["return_lag_1"].iloc[first_fold_rows]])
first_fold_target = target.iloc[first_fold_rows].to_numpy()
ols_by_hand = np.linalg.solve(one_feature_design.T @ one_feature_design, one_feature_design.T @ first_fold_target)
print("normal equations, return_lag_1 only: intercept", round(ols_by_hand[0], 5), " slope", round(ols_by_hand[1], 4))

all_feature_linear = LinearRegression().fit(features.iloc[first_fold_rows], target.iloc[first_fold_rows])
print("sklearn, all five features:")
display(pd.Series(all_feature_linear.coef_, index=features.columns).round(4).to_frame("weight"))
```

The slope on `return_lag_1` is about 0.15 in both, the planted $\phi$. The other coefficients are small and are fitted noise (nothing else was planted). Now score it honestly, walking forward:

```python
results = {}

def score(name, model_features=None, model_target=None):
    # Walk-forward predictions for one model, then IC (regression only) and hit rate vs always-up.
    is_classifier = name in ml.CLASSIFICATION_MODELS
    if model_features is None:
        model_features, model_target = (direction_features, direction_target) if is_classifier else (features, target)
    start_time = time.time()
    predictions = ml.walk_forward_predict(ml.get_model(name), model_features, model_target, train_len=1000, test_len=250)
    realised = model_target.loc[predictions.index]
    hits = ml.classification_report_simple(np.sign(predictions), np.sign(realised))
    results[name] = {
        "IC": np.nan if is_classifier else ml.information_coefficient(predictions, realised),
        "hit_rate": hits["hit_rate"],
        "always_up": hits["always_up_hit_rate"],
        "edge_vs_trivial": hits["edge"],
        "seconds": time.time() - start_time,
    }
    return pd.Series(results[name]).round(3).to_frame(name)   # a 1-column table, so it renders as a table

linear_walk_predictions = ml.walk_forward_predict(ml.get_model("linear"), features, target, train_len=1000, test_len=250)
print(f"out-of-sample R^2 of the linear model: {r2_score(target.loc[linear_walk_predictions.index], linear_walk_predictions):.4f}")
score("linear")
```

```python
# Every out-of-sample forecast against the return that followed it.
realised_returns = target.loc[linear_walk_predictions.index]
slope, intercept = np.polyfit(linear_walk_predictions, realised_returns, deg=1)
forecast_ends = np.array([linear_walk_predictions.min(), linear_walk_predictions.max()])
figure, chart = plt.subplots(figsize=(6, 4.5))
chart.scatter(linear_walk_predictions, realised_returns, s=5, alpha=0.3, label="one test row")
chart.plot(forecast_ends, intercept + slope * forecast_ends, color="C1", lw=2, label=f"least-squares line, slope {slope:.2f}")
chart.axhline(0, color="k", lw=0.8)
chart.axvline(0, color="k", lw=0.8)
chart.set_xlabel("forecast return")
chart.set_ylabel("realised return")
chart.legend()
chart.set_title("Linear model, out of sample: forecast against what happened");
```

**How to read it.** Out-of-sample $R^2$ about 0.015 and IC about 0.12, against a ceiling near 0.15 (section 4). The gap is the fitted noise in the other four coefficients. The hit rate beats the 0.514 bar by about 2 percentage points.

**Read the chart.** Each dot is one test row. The cloud is close to round, because the forecast explains only about 1.5% of the variance of the realised return, and the horizontal spread (forecasts) is much narrower than the vertical spread (realised returns). The edge is the tilt of the orange line: rows with a higher forecast have a slightly higher realised return on average. An $R^2$ this small still gives a usable IC, which is why section 5 scores forecasts by rank correlation.

### On real data

On CROISSANTS we train on 800 ticks and predict 200 at a time:

```python
croissant_linear_predictions = ml.walk_forward_predict(ml.get_model("linear"), croissant_features, croissant_target,
                                                       train_len=800, test_len=200)
croissant_realised = croissant_target.loc[croissant_linear_predictions.index]
print(f"CROISSANTS linear: IC {ml.information_coefficient(croissant_linear_predictions, croissant_realised):.3f}, "
      f"out-of-sample R^2 {r2_score(croissant_realised, croissant_linear_predictions):.3f}, "
      f"{len(croissant_realised)} test rows")
croissant_linear_fit = LinearRegression().fit(croissant_features.iloc[:800], croissant_target.iloc[:800])
print("raw coefficients on the first 800 rows:")
display(pd.Series(croissant_linear_fit.coef_, index=croissant_features.columns).to_frame("weight"))
```

**How to read it.** IC about 0.32 and out-of-sample $R^2$ about 0.11, both large for returns, because the imbalance carries real information about the next tick. Now look at the raw coefficients: `imbalance` gets a weight of about 0.00008 and `return_lag_1` about $-0.04$. That does not mean the lagged return matters 500 times more. A coefficient is "change in forecast per one unit of the feature", and one unit of imbalance (it ranges over about $\pm 0.9$) is a huge move compared with one unit of a tick return (about 0.0001). Raw coefficients of features in different units cannot be compared, and section 8 fixes this with scaling.

### Model card: linear regression

| Question | Answer |
|---|---|
| How it works | Forecast is a weighted sum of the features; weights $\hat\beta = (X^\top X)^{-1}X^\top y$ minimise the squared error |
| Works when | The signal is roughly linear and weak, which on returns is most of the time; few features compared with rows |
| Fails when | Features are highly correlated (then $X^\top X$ is close to having no inverse and the weights become huge and unstable); the effect is a threshold or an interaction (lecture 08b) |
| Data that suits it | Thousands of rows, a handful of features, roughly symmetric noise; outliers pull it hard because errors are squared |
| Regression or classification | Regression. Its classification counterpart is logistic regression (section 9) |

**When it breaks / common mistakes.**

- Two features that carry the same information (a return in % and in decimal): $X^\top X$ has determinant 0, the inverse does not exist, and sklearn returns one of many equivalent answers.
- Reading raw coefficients as importance when features have different units.
- Comparing in-sample $R^2$ (here 0.024 on the first 1,000 rows) with out-of-sample (0.015). In-sample is always flattering.

### Check your understanding (section 7)

1. If $X$ is $1{,}000 \times 6$ (with the ones column), what are the shapes of $X^\top$, $X^\top X$ and $X^\top y$?
2. In the step from $J(\beta)$ to the normal equations, why do $y^\top X\beta$ and $\beta^\top X^\top y$ combine?
3. Redo the worked example with $y = (2, 4, 6, 8)$. What are $\hat\beta_0$ and $\hat\beta_1$?
4. Why does `LinearRegression` fail to give a unique answer if you include the same feature twice?

## 8. Ridge and lasso: penalties, $\lambda$, and why scaling matters

**The problem.** In section 7 OLS spent four of its five coefficients fitting noise, which cost IC (0.12 against a ceiling of 0.15). With more features, or features that are correlated with each other (`return_lag_1` and `zscore_20` have a correlation of 0.45 here), the fitted noise grows and the weights become unstable from one training window to the next. We want a model that pays a price for large weights, so a weight only gets big when the data clearly supports it.

**Prerequisites.** Section 7 (the OLS loss and its derivation).

### Step 1: add a penalty to the loss

Keep the squared error and add a term that grows with the size of the coefficients:

$$J_{\text{ridge}}(\beta) = \sum_{t=1}^{n} (y_t - \hat y_t)^2 + \lambda \sum_{j=1}^{p} \beta_j^2$$

$$J_{\text{lasso}}(\beta) = \sum_{t=1}^{n} (y_t - \hat y_t)^2 + \lambda \sum_{j=1}^{p} \lvert \beta_j \rvert$$

- $\lambda$: the **penalty strength**, a number $\ge 0$ you choose. $\lambda = 0$ gives back OLS. Larger $\lambda$ pushes the weights harder towards 0. In sklearn it is called `alpha`.
- $\sum \beta_j^2$: the **L2 penalty**, the squared length of the coefficient vector, written $\lVert\beta\rVert_2^2$. Ridge uses it.
- $\sum \lvert\beta_j\rvert$: the **L1 penalty**, the sum of absolute values, written $\lVert\beta\rVert_1$. Lasso uses it.
- The intercept $\beta_0$ is not penalised, because shrinking it would bias every forecast towards 0 for no reason.

Adding a penalty is called **regularisation**. It trades a little systematic error (the weights are pulled below their true size, called **bias**) for less sensitivity to the particular training rows (less **variance**). Lecture 08b builds that trade-off from zero.

### Step 2: ridge has a closed form

Repeat the derivation of section 7 with the extra term. The gradient of $\lambda \beta^\top \beta$ is $2\lambda\beta$ (the rule $\beta^\top A\beta \to 2A\beta$ with $A = \lambda I$), so

$$-2X^\top y + 2X^\top X\beta + 2\lambda\beta = 0 \quad\Rightarrow\quad (X^\top X + \lambda I)\,\beta = X^\top y \quad\Rightarrow\quad \hat\beta_{\text{ridge}} = (X^\top X + \lambda I)^{-1} X^\top y$$

The middle step collects the $\beta$ terms using $\lambda\beta = \lambda I \beta$. Adding $\lambda$ to the diagonal also guarantees the inverse exists for any $\lambda > 0$, even when features are perfectly correlated, which is why ridge is stable where OLS is not.

### Step 3: one feature, to see the shrinkage

With one centred feature (mean 0) and no intercept, $X^\top X = \sum x_t^2$ and $X^\top y = \sum x_t y_t$ are single numbers, so

$$\hat\beta_{\text{OLS}} = \frac{\sum x_t y_t}{\sum x_t^2}, \qquad \hat\beta_{\text{ridge}} = \frac{\sum x_t y_t}{\sum x_t^2 + \lambda}$$

The ridge weight is the OLS weight with a bigger denominator, so it is always smaller in size but never exactly 0 for any finite $\lambda$.

### Step 4: why lasso sets weights to exactly zero

Lasso has no closed form in general, but with one centred feature it does. Look at the slope of each penalty near $\beta = 0$:

- Ridge penalty $\lambda\beta^2$ has slope $2\lambda\beta$, which goes to 0 as $\beta$ goes to 0. Near zero the penalty pushes back almost nothing, so any feature with some correlation to $y$ keeps a small nonzero weight.
- Lasso penalty $\lambda\lvert\beta\rvert$ has slope $+\lambda$ for $\beta > 0$ and $-\lambda$ for $\beta < 0$, constant all the way to zero. The squared-error term pulls $\beta$ away from 0 with slope $-2\sum x_t y_t$ at $\beta = 0$. If that pull is weaker than $\lambda$, that is $2\lvert\sum x_t y_t\rvert \le \lambda$, the loss is lowest at exactly $\beta = 0$.

Setting the slope to zero on the side where $\beta$ has the sign of $\sum x_t y_t$ gives the **soft-threshold** formula:

$$\hat\beta_{\text{lasso}} = \frac{\operatorname{sign}\!\big(\sum x_t y_t\big)\, \max\!\big(\lvert \sum x_t y_t \rvert - \lambda/2,\ 0\big)}{\sum x_t^2}$$

So lasso subtracts a fixed amount from the evidence for a feature and sets the weight to 0 when nothing is left. That makes it a **feature selector**: weak features drop out entirely.

sklearn's `Lasso` scales the squared-error term by $1/(2n)$, minimising $\frac{1}{2n}\sum(y_t - \hat y_t)^2 + \alpha \sum\lvert\beta_j\rvert$. Multiplying by $2n$ shows that its `alpha` equals $\lambda / (2n)$ in our notation. sklearn's `Ridge` uses our form directly, so its `alpha` is $\lambda$.

### Step 5: why scaling matters

The penalty adds up $\beta_j^2$ or $\lvert\beta_j\rvert$ across features as if they were in the same units. They are not. A coefficient is "forecast change per unit of feature", so a feature measured in small units (a return, about 0.01) needs a large coefficient, and a feature in large units (imbalance, about 0.3; a price, about 100) needs a small one. The penalty then crushes the small-unit feature and barely touches the large-unit one, purely because of units.

The fix is to **standardise** each feature before fitting: subtract its mean and divide by its standard deviation, computed on the training rows only:

$$z_{t,j} = \frac{x_{t,j} - m_j}{s_j}$$

- $m_j$, $s_j$: mean and standard deviation of feature $j$ over the training rows.
- $z_{t,j}$: the standardised feature, mean 0 and standard deviation 1. Every coefficient is now "forecast change per one standard deviation of the feature", so all coefficients are comparable and the penalty treats them equally.

`ml.get_model("ridge")` is `make_pipeline(StandardScaler(), Ridge(alpha=1.0))`. A **pipeline** runs its steps in order on every `.fit`, so inside `walk_forward_predict` the scaler learns $m_j$ and $s_j$ from each fold's training rows only. `get_model("lasso")` also standardises the target (so `alpha=0.01` means "0.01 standard deviations of the target" whatever its units).

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $\lambda$ | penalty strength | weight on the penalty term; sklearn `alpha` | ridge `alpha` 1.0, lasso `alpha` 0.01 (library defaults) |
| $\lVert\beta\rVert_2^2$ | L2 penalty | $\sum_j \beta_j^2$ | |
| $\lVert\beta\rVert_1$ | L1 penalty | $\sum_j \lvert\beta_j\rvert$ | |
| $I$ | identity matrix | 1 on the diagonal, 0 elsewhere | $(p+1) \times (p+1)$ |
| $\hat\beta_{\text{ridge}}$ | ridge estimate | $(X^\top X + \lambda I)^{-1}X^\top y$ | |
| $m_j$, $s_j$ | training mean and std of feature $j$ | used to standardise | |
| $z_{t,j}$ | standardised feature | $(x_{t,j} - m_j)/s_j$ | mean 0, std 1 |

### Worked example by hand

The section 7 data, centred: $x = (-1.5, -0.5, 0.5, 1.5)$, $y = (-2.5, -0.5, 0.5, 2.5)$. Then $\sum x_t y_t = 3.75 + 0.25 + 0.25 + 3.75 = 8$ and $\sum x_t^2 = 2.25 + 0.25 + 0.25 + 2.25 = 5$.

- OLS: $8 / 5 = 1.6$ (the slope from section 7).
- Ridge, $\lambda = 5$: $8 / (5 + 5) = 0.8$, half the OLS slope.
- Lasso, $\lambda = 6$: $(8 - 3)/5 = 1.0$.
- Lasso, $\lambda = 16$: $8 - 8 = 0$, so the weight is exactly $0$. Ridge with $\lambda = 16$ gives $8/21 = 0.381$, small but not zero.

For sklearn's `Lasso`, $\alpha = \lambda / (2n)$ with $n = 4$: $\lambda = 6$ is `alpha=0.75` and $\lambda = 16$ is `alpha=2.0`.

```python
centred_feature = np.array([[-1.5], [-0.5], [0.5], [1.5]])
centred_target = np.array([-2.5, -0.5, 0.5, 2.5])
evidence = (centred_feature[:, 0] * centred_target).sum()   # sum of x * y
feature_size = (centred_feature[:, 0] ** 2).sum()           # sum of x^2
for penalty in (5.0, 6.0, 16.0):
    ridge_by_hand = evidence / (feature_size + penalty)
    lasso_by_hand = np.sign(evidence) * max(abs(evidence) - penalty / 2, 0.0) / feature_size
    ridge_sklearn = Ridge(alpha=penalty, fit_intercept=False).fit(centred_feature, centred_target).coef_[0]
    lasso_sklearn = Lasso(alpha=penalty / (2 * len(centred_target)), fit_intercept=False).fit(centred_feature, centred_target).coef_[0]
    print(f"lambda {penalty:>4}: ridge by hand {ridge_by_hand:.3f}, sklearn {ridge_sklearn:.3f} | "
          f"lasso by hand {lasso_by_hand:.3f}, sklearn {lasso_sklearn:.3f}")
```

### The scaling problem, shown

The same feature twice over: `return_lag_1` in decimal units, and the same thing in percent (times 100). Plain OLS gives the same forecasts either way, just a coefficient 100 times smaller in percent units. Ridge with `alpha=1` and no scaling:

```python
first_fold_features = features.iloc[first_fold_rows]
same_feature_two_units = pd.DataFrame({"return_lag_1": first_fold_features["return_lag_1"],
                                       "return_lag_1_percent": first_fold_features["return_lag_1"] * 100})
ols_slope = LinearRegression().fit(same_feature_two_units[["return_lag_1"]], target.iloc[first_fold_rows]).coef_[0]
print(f"OLS slope (decimal units): {ols_slope:.4f}")
for column, units_per_decimal in (("return_lag_1", 1), ("return_lag_1_percent", 100)):
    unscaled_ridge = Ridge(alpha=1.0).fit(same_feature_two_units[[column]], target.iloc[first_fold_rows])
    # Convert back to "per unit of decimal return" so the two numbers are comparable.
    print(f"unscaled ridge on {column:>21}: slope per decimal return = {unscaled_ridge.coef_[0] * units_per_decimal:.4f}")
```

**How to read it.** In decimal units the ridge slope is crushed from 0.151 to about 0.013, because $\sum x_t^2$ is tiny (returns are about 0.01, so $\sum x_t^2 \approx 0.1$) and $\lambda = 1$ swamps it in the denominator $\sum x_t^2 + \lambda$. In percent units $\sum x_t^2$ is $10{,}000$ times bigger and the same $\lambda$ barely matters. The information is the same and the answer is different, purely because of units, and standardising removes the problem.

### Planted data: ridge shrinks, lasso selects

Add five columns of pure noise to the planted features, standardise everything (features and target) on the first 1,000 rows, and compare the weights:

```python
noise_generator = np.random.default_rng(1)
features_with_noise = features.copy()
for noise_number in range(1, 6):
    features_with_noise[f"noise_{noise_number}"] = noise_generator.normal(size=len(features))

train_part = features_with_noise.iloc[first_fold_rows]
standardised_features = (train_part - train_part.mean()) / train_part.std(ddof=0)
train_target = target.iloc[first_fold_rows]
standardised_target = (train_target - train_target.mean()) / train_target.std(ddof=0)

weight_table = pd.DataFrame({"OLS": LinearRegression().fit(standardised_features, standardised_target).coef_},
                            index=features_with_noise.columns)
for penalty in (100.0, 1000.0):
    weight_table[f"ridge alpha={penalty:g}"] = Ridge(alpha=penalty).fit(standardised_features, standardised_target).coef_
for penalty in (0.01, 0.03):
    weight_table[f"lasso alpha={penalty:g}"] = Lasso(alpha=penalty).fit(standardised_features, standardised_target).coef_
weight_table.round(3)
```

```python
chart = weight_table.plot.bar(figsize=(11, 3.8), width=0.85)
chart.axhline(0, color="k", lw=1)
chart.set_ylabel("weight (standardised units)")
chart.set_title("The same 10 weights fitted by OLS, ridge (2 penalties) and lasso (2 penalties)");
```

**How to read it.** Each weight is "standard deviations of target per standard deviation of feature", so for `return_lag_1` it is the correlation-sized number 0.15. OLS gives every noise column a nonzero weight (up to about 0.03). Ridge shrinks all of them, including the real one, and sets none to exactly 0. Lasso at `alpha=0.03` keeps `return_lag_1` (shrunk to about 0.12) and sets 4 of the 5 noise columns to exactly 0, along with most of the weak real-but-unplanted features; only `noise_3` and `return_lag_5` survive, at about $-0.004$ each. That is the soft threshold of step 4 at work.

**Read the chart.** Each group of bars is one feature and each colour is one model. The `return_lag_1` group is the only tall one. Moving from the blue bar (OLS) to the ridge bars, every bar gets shorter but none disappears. In the lasso bars most groups have no visible bar at all: those weights are exactly 0.

Walk-forward scores with the library defaults:

```python
score("ridge")
```

```python
score("lasso")
```

With only five features and 1,000+ training rows, the penalty has little noise to remove, so ridge and lasso land at the same IC as OLS (about 0.12). Regularisation pays off when $p$ is large compared with $n$, or features are strongly correlated.

### On real data: CROISSANTS, the IC of 0.32 that cannot be traded

First ridge walks forward on the CROISSANTS ticks, and then we look at the standardised weights from one fit on the first 800 rows:

```python
tick_predictions = ml.walk_forward_predict(ml.get_model("ridge"), croissant_features, croissant_target, train_len=800, test_len=200)
print(f"ridge IC on CROISSANTS ticks: {ml.information_coefficient(tick_predictions, croissant_target.loc[tick_predictions.index]):.3f}")

# What did it learn? The features are scaled, so each weight is
# "predicted return, in basis points, per 1 standard deviation of that feature".
ridge = ml.get_model("ridge").fit(croissant_features.iloc[:800], croissant_target.iloc[:800])
# ridge[-1] is the last step of the pipeline (the Ridge model itself, after the scaler).
display(pd.Series(ridge[-1].coef_ * 10_000, index=croissant_features.columns).round(3).to_frame("weight (basis points)"))

# Is the predicted move big enough to trade? Compare it with the cost of crossing the spread.
typical_predicted_move = (tick_predictions.abs() * mid.loc[tick_predictions.index]).median()
print(f"typical predicted move: {typical_predicted_move:.2f}   half the bid-ask spread: {orderbook.spread(book).median() / 2:.2f}")
```

**How to read it.** The IC is about 0.32 on real data, double the synthetic ceiling. After standardising, the weights are comparable (compare with the raw coefficients in section 7): almost all of the weight is on `imbalance`, about 0.22 basis points of next return per standard deviation of imbalance, against at most 0.035 for anything else. When the best bid has more volume than the best ask, the mid tends to tick up next (the thin side gets taken first). Walking forward shows it holds out of sample here.

Now the last line. The typical predicted move is about 0.04 price units, and crossing the spread costs half of it, about 0.5, each way. Trading on this aggressively (buying at the ask, selling at the bid) pays more than ten times the expected gain on every trade. A market maker, who earns the spread instead of paying it, can use the forecast to adjust where they quote. **A high IC is not profit**: always compare the size of the predicted move with your costs.

### Model cards: ridge and lasso

| Question | Ridge | Lasso |
|---|---|---|
| How it works | OLS plus $\lambda\sum\beta_j^2$; closed form $(X^\top X + \lambda I)^{-1}X^\top y$ | OLS plus $\lambda\sum\lvert\beta_j\rvert$; soft-thresholds weak features to exactly 0 |
| Works when | Many correlated features, each carrying a little signal | Many features of which only a few matter |
| Fails when | Unscaled features; $\lambda$ chosen on test rows | Two features carry the same information (it keeps one more or less arbitrarily, and which one can change between folds) |
| Data that suits it | Standardised features, $p$ up to a sizeable fraction of $n$ | Standardised features, sparse true signal |
| Regression or classification | Regression; logistic regression in sklearn uses the same L2 penalty by default | Regression |

**When it breaks / common mistakes.**

- Fitting the scaler on all rows before splitting: the test rows' mean and standard deviation leak into training. Use a pipeline.
- Choosing $\lambda$ by looking at the test score. Tune it inside the training rows only (lecture 07).
- Reading a lasso zero as "this feature is useless": it may just be correlated with a feature lasso kept.

### Check your understanding (section 8)

1. In the worked example, what ridge slope does $\lambda = 15$ give? What lasso $\lambda$ is the smallest that sets the slope to 0?
2. Why can ridge never set a weight to exactly 0, while lasso can?
3. A feature is measured in dollars (values around 100) and another in returns (around 0.01). Without scaling, which one does ridge shrink more?
4. sklearn `Lasso(alpha=0.5)` on 200 rows corresponds to what $\lambda$ in our notation?
5. The CROISSANTS ridge has IC 0.32. Why is it still not a profitable aggressive strategy?

## 9. Logistic regression

**The problem.** Sometimes you only want the direction: should I be long or short for the next tick? A linear regression on a $+1/-1$ target outputs numbers like 0.07 or 1.8, which are not probabilities and are scored with squared error that punishes being "too right" (forecasting 1.8 for a $+1$ row). We want a linear model whose output is a probability between 0 and 1, and a loss suited to right/wrong answers.

**Prerequisites.** Section 7 (weighted sum), section 8 (the L2 penalty), section 5 (hit rate).

### Step 1: keep the weighted sum

$$z_t = \beta_0 + \beta_1 x_{t,1} + \dots + \beta_p x_{t,p} = x_t \beta$$

- $z_t$: the **score** of row $t$, any real number. Large positive means "strong evidence for up".

### Step 2: squash it into a probability

The **sigmoid** (logistic function) maps any real number to the interval from 0 to 1:

$$p_t = \sigma(z_t) = \frac{1}{1 + e^{-z_t}}$$

- $p_t$: the model's probability that row $t$ goes up.
- $\sigma(0) = 0.5$; as $z_t \to +\infty$, $e^{-z_t} \to 0$ and $p_t \to 1$; as $z_t \to -\infty$, $p_t \to 0$. The curve is S-shaped and symmetric: $\sigma(-z) = 1 - \sigma(z)$.

### Step 3: what the weighted sum means: log-odds

The **odds** of up are $p_t / (1 - p_t)$: odds of 3 mean up is three times as likely as down ($p = 0.75$). Solve the sigmoid for $z_t$: from $p_t (1 + e^{-z_t}) = 1$ we get $e^{-z_t} = (1 - p_t)/p_t$, and taking the logarithm of both sides,

$$z_t = \ln\frac{p_t}{1 - p_t}$$

So the weighted sum is the **log-odds** (the logit). A coefficient $\beta_j$ is "change in log-odds of up per unit of feature $j$". This is the precise link to linear regression: logistic regression is a linear model, but for the log-odds of the label instead of the label itself.

### Step 4: the log loss

Label the target $y_t = 1$ for up and $y_t = 0$ for down (sklearn maps $+1/-1$ to this internally). The probability the model gave to what actually happened is $p_t$ if $y_t = 1$ and $1 - p_t$ if $y_t = 0$. The **log loss** (binary cross-entropy) is minus the log of that probability, averaged:

$$\text{log loss} = -\frac{1}{n}\sum_{t=1}^{n} \Big[ y_t \ln p_t + (1 - y_t)\ln(1 - p_t) \Big]$$

Only one of the two terms is nonzero on each row ($y_t$ is 0 or 1). A confident right answer ($p_t = 0.99$ on an up row) costs $-\ln 0.99 = 0.01$; a confident wrong one ($p_t = 0.01$ on an up row) costs $-\ln 0.01 = 4.6$. Fitting chooses $\beta$ to minimise it. There is no closed form like OLS; sklearn finds the minimum numerically.

The reason for this loss is that minimising it is the same as maximising the **likelihood**, the probability the model assigns to the observed labels, because the log of a product of probabilities is the sum of their logs. Squared error on probabilities is the nearest alternative; both are smallest when $p_t$ matches the true frequency, but squared error caps the cost of a confident wrong answer at 1, while log loss grows without limit.

### Step 5: penalty and decision

sklearn's `LogisticRegression` adds an L2 penalty by default, the same as ridge, controlled by `C`, which is the **inverse** penalty strength: smaller `C` means more shrinkage ($C$ plays the role of $1/\lambda$). The library default is `C=1.0`, with standardised features. `.predict` returns $+1$ when $p_t > 0.5$ (equivalently $z_t > 0$), otherwise $-1$; `.predict_proba` returns $p_t$ itself.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $z_t$ | score, log-odds | weighted sum $x_t\beta$ | between about $-0.8$ and $+0.5$ on the planted test rows |
| $\sigma(z)$ | sigmoid | $1/(1+e^{-z})$ | |
| $p_t$ | probability of up | $\sigma(z_t)$ | 0.32 to 0.63 on the planted test rows |
| $y_t$ | label | 1 for up, 0 for down | |
| $C$ | inverse penalty | sklearn setting, about $1/\lambda$ | 1.0 |

```python
# The sigmoid of step 2, drawn. The three dots are the rows of the worked example below.
score_grid = np.linspace(-6, 6, 200)
example_scores = np.array([0.0, 2.0, -1.0])
figure, chart = plt.subplots(figsize=(7, 3.2))
chart.plot(score_grid, 1 / (1 + np.exp(-score_grid)), label="sigmoid: 1 / (1 + exp(-z))")
chart.scatter(example_scores, 1 / (1 + np.exp(-example_scores)), color="C1", zorder=3, label="z = 0, 2 and -1")
chart.axhline(0.5, color="k", lw=0.8, ls="--")
chart.axvline(0, color="k", lw=0.8, ls="--")
chart.set_xlabel("score z (the weighted sum)")
chart.set_ylabel("probability of an up move")
chart.legend()
chart.set_title("The sigmoid turns any score into a probability between 0 and 1");
```

**Read the chart.** A score of 0 gives probability 0.5 (the dashed lines cross on the curve). Large positive scores approach 1 and large negative scores approach 0, but never reach them. The curve is steepest at $z = 0$, so a change in the score moves the probability most when the model is undecided.

### Worked example by hand

Three rows with scores $z = (0, 2, -1)$ and labels $y = (1, 1, 0)$.

- $p_1 = 1/(1 + e^{0}) = 0.5$.
- $p_2 = 1/(1 + e^{-2}) = 1/(1 + 0.1353) = 0.8808$.
- $p_3 = 1/(1 + e^{1}) = 1/3.7183 = 0.2689$.
- Losses: row 1 ($y = 1$) $-\ln 0.5 = 0.6931$; row 2 ($y = 1$) $-\ln 0.8808 = 0.1269$; row 3 ($y = 0$) $-\ln(1 - 0.2689) = 0.3133$.
- Log loss $= (0.6931 + 0.1269 + 0.3133)/3 = 0.3778$.
- Check the log-odds on row 2: $\ln(0.8808 / 0.1192) = \ln 7.389 = 2$, the score we started from.

```python
toy_scores = np.array([0.0, 2.0, -1.0])
toy_labels = np.array([1, 1, 0])
toy_probabilities = 1 / (1 + np.exp(-toy_scores))          # the sigmoid
row_losses = -(toy_labels * np.log(toy_probabilities) + (1 - toy_labels) * np.log(1 - toy_probabilities))
print("probabilities:", toy_probabilities.round(4), " row losses:", row_losses.round(4), " log loss:", round(row_losses.mean(), 4))
print("sklearn log_loss:", round(log_loss(toy_labels, toy_probabilities), 4))
print("log-odds back from the probabilities:", np.log(toy_probabilities / (1 - toy_probabilities)).round(4))
```

### Planted data

The classification target is the sign of the same planted returns. Fit once on the first 1,000 rows to look at the weights, then score walking forward:

```python
# The +1 / -1 version of the same target, for the classifiers.
direction_features, direction_target = ml.align_features_and_target(
    ml.make_lag_features(prices, lags=(1, 2, 5)), ml.make_target(prices, horizon=1, kind="classification"))

logistic_fit = ml.get_model("logistic").fit(direction_features.iloc[:1000], direction_target.iloc[:1000])
print("classes:", logistic_fit[-1].classes_, " intercept:", logistic_fit[-1].intercept_.round(3))
print("log-odds per standard deviation of each feature:")
display(pd.Series(logistic_fit[-1].coef_[0], index=direction_features.columns).round(3).to_frame("weight (log-odds)"))
up_probabilities = logistic_fit.predict_proba(direction_features.iloc[1000:])[:, 1]
print("1st, 50th and 99th percentile of P(up) on later rows:", np.percentile(up_probabilities, [1, 50, 99]).round(2))
score("logistic")
```

**How to read it.** The weight on `return_lag_1` is about 0.29 log-odds per standard deviation; the others are near 0, the same picture as OLS. The probabilities stay between about 0.32 and 0.63, so the model is never confident, which is right for a signal this weak. Walking forward the hit rate is about 0.535 against the 0.514 bar, an edge of about 2 percentage points.

### On real data

On CROISSANTS we predict the direction only. Rows where the mid did not move are dropped, which leaves 519, so we train on 300 and predict 50 at a time:

```python
croissant_direction_features, croissant_direction_target = ml.align_features_and_target(
    ml.make_lag_features(mid, imbalance=imbalance), ml.make_target(mid, kind="classification"))
croissant_logistic = ml.walk_forward_predict(ml.get_model("logistic"), croissant_direction_features,
                                             croissant_direction_target, train_len=300, test_len=50)
print(len(croissant_direction_target), "rows with a move")
print(ml.classification_report_simple(croissant_logistic, croissant_direction_target.loc[croissant_logistic.index]))
```

**How to read it.** On the 200 test moves the hit rate is about 0.72 against an always-up rate of about 0.44, so the bar is about 0.57 and the edge about 15 percentage points. The source is the same as for the ridge IC, because the imbalance says which way the next move goes, and so is the caveat: a 72% hit rate on half-tick moves does not pay a full spread.

### Model card: logistic regression

| Question | Answer |
|---|---|
| How it works | Weighted sum of features is the log-odds of up; sigmoid turns it into a probability; weights minimise log loss plus an L2 penalty |
| Works when | Direction depends roughly linearly on the features; you want calibrated probabilities |
| Fails when | The effect is an interaction or a threshold (lecture 08b); classes are rare and the model just predicts the common one (check `fraction_predicted_up`) |
| Data that suits it | Standardised features, hundreds or more rows per class |
| Regression or classification | Classification. Its regression counterpart is ridge |

**When it breaks / common mistakes.**

- Treating $p_t = 0.53$ as "confident". On returns, probabilities stay near 0.5.
- Forgetting that `C` is inverse: raising `C` reduces the penalty.
- Dropping the no-move rows shrinks the data a lot on tick data (1,933 rows became 519).

### Check your understanding (section 9)

1. What probability does $z = \ln 3$ give? What are the odds?
2. A model says $p_t = 0.9$ and the row goes down. What does that row add to the log loss (before averaging)?
3. You change `C` from 1.0 to 0.01. Do the weights get bigger or smaller?
4. Why can a linear regression on a $+1/-1$ target not be read as a probability?

## The linear models side by side

```python
pd.DataFrame(results).T.round(3)
```

All four land at an IC of about 0.12 (regression) and an edge of about 2 percentage points over always-up, against a ceiling of about 0.15. The planted signal is linear, so a linear model is the right shape, and the penalties have little to remove with five features. Lecture 08b adds the nonlinear models to this table.

## Summary

- Supervised learning is a features matrix $X$ ($n \times p$), a target $y$, a model $f$ and a loss. Regression predicts a number, classification a label.
- $R^2 = 1 - \text{SS}_{\text{res}}/\text{SS}_{\text{tot}}$ compares the model with the always-the-mean forecast. On price levels it is about $1 - \sigma^2_{\text{step}}/\text{Var}(P)$, near 1 for any model (0.996 on a random walk, 0.94 on CROISSANTS). Predict returns.
- The target is the only place that uses `shift(-h)`. Features use `.shift(k)` with $k \ge 0$ and trailing windows. Align them with one index-matched `dropna`.
- Score regressions with the IC (Spearman rank correlation, noise band about $\pm 2/\sqrt{N}$) and classifiers with the hit rate next to the always-up baseline.
- A shuffled split turned a random walk into an IC of 0.47 and inflated a real CROISSANTS signal from 0.14 to 0.54. Walk forward, with `embargo >= horizon - 1`.
- OLS is $\hat\beta = (X^\top X)^{-1}X^\top y$, from setting the gradient of the squared error to zero. Ridge adds $\lambda I$ and shrinks; lasso soft-thresholds and zeroes. Standardise features first.
- Logistic regression models the log-odds of up as a weighted sum and minimises log loss.
- CROISSANTS has a real IC of about 0.32 from the book imbalance, but the typical predicted move (0.04) is less than a tenth of half the spread (0.5). High IC is not profit.

## Answers

#### Start here
1. The feature is the move that just happened (up or down). The target is the next move. The model is the rule "predict the opposite of the last move".
2. The rule was chosen to fit the 10 training rows, so its score on them is too good. The 60% on rows it has not seen is the fair number.
3. 100%, because the feature is the answer. It is useless because the next move is not known at the moment the forecast has to be made.
4. A coin flip gets 3 or more out of 5 right half of the time, so 3 of 5 is what luck alone often produces.

#### Section 1
1. $n = 2{,}500$, $p = 8$, and $y$ has 2,500 entries (one per row).
2. Up or down is classification; the next return is regression.
3. Fitting chooses parameters that make the loss small, and the loss needs the true $y_t$ to compare with.
4. Forecasts $0.2, -0.1, 0.0, 0.3$; misses $0.1, -0.1, 0.1, -0.4$; squared errors $0.01, 0.01, 0.01, 0.16$; average $0.19/4 = 0.0475$, worse than predicting 0.

#### Section 2
1. $R^2 = 1 - 26/13 = -1$. Negative: the model is worse than predicting the mean.
2. $1 - 1/1000 = 0.999$.
3. A return does not wander, so $\text{SS}_{\text{tot}}$ is the variance of one step instead of the spread of the level over the sample; only real forecasting skill raises $R^2$ above 0.
4. Nothing: all of it is persistence.

#### Section 3
1. `prices.shift(3)` is safe (row $t$ gets row $t-3$). `prices.shift(-3)` looks 3 rows into the future: only for building a target.
2. 5.
3. `return_lag_1` on row 4 ($0.0200$).
4. The target is $0.15\, r_t$ plus independent noise; the noise cannot be predicted from anything known at $t$, so the best forecast $0.15\, r_t$ has correlation about $\phi = 0.15$ with the target.

#### Section 4
1. Forecast ranks $(1, 2, 3)$, realised ranks $(1, 3, 2)$, $d = (0, -1, 1)$, $\sum d^2 = 2$, $\rho_S = 1 - 12/24 = 0.5$.
2. The IC is unchanged (ranks do not change). $R^2$ changes, almost always for the worse, because the forecast is now 100 times too big.
3. The noise band is $2/\sqrt{400} = 0.1$. An IC of 0.06 is inside it, so not clearly more than luck.
4. Pearson multiplies raw values, so one huge value can dominate the sum; Spearman uses ranks, and the largest value is just rank $N$ however big it is.

#### Section 5
1. $0.55 - \max(0.58, 0.42) = -0.03$, worse than always-up.
2. Hit rate $= \pi_{\text{up}}$, and the edge is $\pi_{\text{up}} - \max(\pi_{\text{up}}, 1 - \pi_{\text{up}}) \le 0$.
3. A row with no move has no direction, so no prediction can be right or wrong on it.

#### Section 6
1. 19.
2. The price level is nearly the same on neighbouring rows, so a tree can split on it to find "the stretch of time around this row" and return the targets it saw there, which overlap the test target.
3. Report the walk-forward 0.05. The gap is leakage: most of the 0.30 was memory.
4. So each fold starts from an unfitted model and nothing learnt in one fold carries into the next.

#### Section 7
1. $X^\top$ is $6 \times 1{,}000$, $X^\top X$ is $6 \times 6$, $X^\top y$ is $6 \times 1$.
2. $y^\top X\beta$ is a single number, and a number equals its own transpose $\beta^\top X^\top y$, so they are the same term twice.
3. $X^\top y = (20, 40)$, $\hat\beta = \frac{1}{20}(14 \cdot 20 - 6 \cdot 40,\ -6 \cdot 20 + 4 \cdot 40) = (2, 2)$, so $\hat y = 2 + 2x$.
4. Two identical columns make $X^\top X$ have determinant 0, so it has no inverse: any split of the weight between the two copies gives the same forecasts.

#### Section 8
1. Ridge: $8/(5 + 15) = 0.4$. Lasso: the weight is 0 when $\lambda/2 \ge 8$, so $\lambda = 16$.
2. The ridge penalty's slope $2\lambda\beta$ vanishes as $\beta \to 0$, so any nonzero evidence keeps a small weight; the lasso penalty's slope stays $\lambda$ right up to 0, so weak evidence cannot overcome it.
3. The return feature: it needs a large coefficient (small units), and the penalty on $\beta^2$ punishes large coefficients.
4. $\lambda = 2n\alpha = 2 \cdot 200 \cdot 0.5 = 200$.
5. The typical predicted move is about 0.04 price units, while crossing half the spread costs about 0.5 per trade, so costs are more than ten times the expected gain.

#### Section 9
1. $p = 1/(1 + 1/3) = 0.75$; odds $= 0.75/0.25 = 3$.
2. $-\ln(1 - 0.9) = -\ln 0.1 = 2.303$.
3. Smaller: `C` is the inverse penalty strength, so a smaller `C` means a stronger penalty.
4. Its output is not limited to between 0 and 1 (it can be $-0.3$ or $1.4$), and the squared error does not treat it as a probability.

Next: lecture 08b, nonlinear models, PCA and trading the forecast.