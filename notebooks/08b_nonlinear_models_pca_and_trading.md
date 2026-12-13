# 08b · Nonlinear models, PCA and trading the forecast

This is the second of two lectures on machine learning for trading. Lecture 08a built the setup (features matrix $X$, target $y$, loss, IC, hit rate, walk-forward validation) and the linear models. This one adds the models that can bend: decision trees, random forests, gradient boosting and support vector machines. It then builds the bias-variance tradeoff, which explains why the flexible models do not win on our data, puts every model into one IC table, does principal component analysis (PCA) on a panel of 50 stocks, and finally turns a forecast into positions and runs it through the backtester with costs.

## What you'll be able to do after this lecture

- Grow a decision tree by hand: choose a split by impurity, and say what `max_depth` and `min_samples_leaf` stop.
- Write the bias-variance decomposition and measure bias and variance of a model by refitting it on many simulated training sets.
- Explain why averaging many trees (a random forest) cuts variance, and how gradient boosting fits residuals step by step with a learning rate.
- Explain a support vector machine through its margin, hinge loss, $C$, the $\epsilon$-insensitive loss of SVR, and what a kernel does.
- Compute PCA from a covariance matrix: eigenvectors, eigenvalues, explained variance ratio, factor returns and residual returns.
- Turn forecasts into positions, backtest them with costs, and read why a threshold can make things worse.

## What you need first

- Lecture 08a, all of it: $X$, $y$, the squared loss, $R^2$, the IC, the hit rate vs always-up, leakage and walk-forward, OLS, ridge, lasso and logistic regression. The planted AR(1) data with $\phi = 0.15$ and the CROISSANTS features are rebuilt below exactly as there.
- Lecture 00b, sections 5.2 and 5.4 (variance, covariance, correlation).
- Lecture 06 (backtesting): `run_backtest` shifts positions by one row and charges `cost_bps` on every unit traded.

> ⚠️ **Same rule as 08a:** a model that looks amazing on price data is almost always leaking the future. Every score in this lecture is out of sample, walking forward.

```python
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from systematic import backtest, data, ml, orderbook, signals

%matplotlib inline


def ar1_prices(n_steps, persistence, seed):
    # Same planted data as lecture 08a. Returns follow r_t = persistence * r_{t-1} + shock,
    # shock ~ normal(0, 0.01). persistence is "phi" in the formula, planted at 0.15.
    random_generator = np.random.default_rng(seed)
    shocks = random_generator.normal(0.0, 0.01, size=n_steps)
    returns = np.zeros(n_steps)
    for step in range(1, n_steps):
        returns[step] = persistence * returns[step - 1] + shocks[step]
    return pd.Series(100.0 * np.exp(np.cumsum(returns)), name="price")


prices = ar1_prices(3000, persistence=0.15, seed=0)
features, target = ml.align_features_and_target(
    ml.make_lag_features(prices, lags=(1, 2, 5)), ml.make_target(prices, horizon=1))
direction_features, direction_target = ml.align_features_and_target(
    ml.make_lag_features(prices, lags=(1, 2, 5)), ml.make_target(prices, horizon=1, kind="classification"))

book = data.load_order_book(data.SAMPLE_DIR / "prosperity_basket_day.csv", "CROISSANTS")
mid = orderbook.mid_price(book)
imbalance = orderbook.book_imbalance(book)
croissant_features, croissant_target = ml.align_features_and_target(
    ml.make_lag_features(mid, imbalance=imbalance), ml.make_target(mid))
croissant_direction_features, croissant_direction_target = ml.align_features_and_target(
    ml.make_lag_features(mid, imbalance=imbalance), ml.make_target(mid, kind="classification"))

results = {}


def score(name):
    # Walk-forward scores for one model on BOTH datasets, stored in `results` for the IC table.
    # Regression models: IC and the hit rate of the forecast's sign. Classifiers: hit rate only.
    is_classifier = name in ml.CLASSIFICATION_MODELS
    start_time = time.time()
    row = {}
    if is_classifier:
        datasets = {"planted": (direction_features, direction_target, 1000, 250),
                    "CROISSANTS": (croissant_direction_features, croissant_direction_target, 300, 50)}
    else:
        datasets = {"planted": (features, target, 1000, 250),
                    "CROISSANTS": (croissant_features, croissant_target, 800, 200)}
    for dataset_name, (model_features, model_target, train_len, test_len) in datasets.items():
        predictions = ml.walk_forward_predict(ml.get_model(name), model_features, model_target,
                                              train_len=train_len, test_len=test_len)
        realised = model_target.loc[predictions.index]
        hits = ml.classification_report_simple(np.sign(predictions), np.sign(realised))
        row[f"{dataset_name} IC"] = np.nan if is_classifier else ml.information_coefficient(predictions, realised)
        row[f"{dataset_name} hit rate"] = hits["hit_rate"]
        row[f"{dataset_name} edge"] = hits["edge"]
    row["seconds"] = time.time() - start_time
    results[name] = row
    return pd.Series(row).round(3).to_frame(name)   # a 1-column table, so it renders as a table


print("planted rows:", len(features), " CROISSANTS rows:", len(croissant_features),
      " CROISSANTS rows with a move:", len(croissant_direction_target))
```

`score` is the 08a helper extended to both datasets: the planted AR(1) data (train on 1,000 rows, predict 250 at a time) and the CROISSANTS ticks (800 and 200 for regression; 300 and 50 for the 519 rows that moved, for classification). The **edge** is the hit rate minus the better of always-up and always-down, from 08a section 5. Every model in this lecture goes through it, so the IC table in section 6 compares like with like.

The ceiling on the planted data is an IC of about 0.15 (08a section 4). The linear models in 08a reached 0.12 there and 0.32 on CROISSANTS.

## 1. Decision trees

**The problem.** Every model in 08a is a weighted sum of the features, so it can only say "more imbalance, proportionally more up". Order books have effects that are not proportional: "if the spread is wide AND the bid is heavy, the next move is up; otherwise nothing happens". A weighted sum cannot express an AND or a jump at a threshold. A decision tree can, by asking a chain of yes/no questions.

**Prerequisites.** Lecture 08a sections 1 (features, squared loss) and 2 ($\text{SS}_{\text{res}}$, the sum of squared residuals).

### Step 1: one question

A **split** is a yes/no question about one feature: "is $x_{t,j} \le s$?", where $j$ picks the feature and $s$ is the **threshold**. It cuts the training rows into a left group (yes) and a right group (no). The simplest tree, called a **stump**, is one split, and its forecast is the average target of the group a row falls into:

$$\hat y_t = \begin{cases} \bar y_{\text{left}} & \text{if } x_{t,j} \le s \\ \bar y_{\text{right}} & \text{otherwise} \end{cases}$$

- $\bar y_{\text{left}}$, $\bar y_{\text{right}}$: the mean target of the training rows in each group. Each group is called a **leaf** (an end point of the tree).
- The forecast is a step: flat on each side of $s$, with a jump at $s$. A weighted sum is a straight line; a stump is a single step.

### Step 2: score a split with impurity

To choose $j$ and $s$, the tree picks the split that leaves the two groups as pure as possible, which means as little spread of the target inside each group. For regression the **impurity** of a group is its sum of squared deviations from its own mean, the $\text{SS}_{\text{tot}}$ of 08a computed inside the group:

$$\text{SSE}(G) = \sum_{t \in G} (y_t - \bar y_G)^2$$

- $G$: a group of training rows. $\bar y_G$: its mean target.
- A split's quality is the **impurity decrease**: $\text{SSE}(\text{parent}) - \text{SSE}(\text{left}) - \text{SSE}(\text{right})$. The tree tries every feature and every threshold between neighbouring values and keeps the largest decrease. That is the same as choosing the step function with the smallest squared error, so a regression tree minimises the same loss as OLS, over step functions instead of straight lines.

For classification the leaf forecast is the majority label, and the impurity of a group is the **Gini impurity**

$$\text{Gini}(G) = 1 - \sum_{c} q_c^2$$

- $q_c$: the fraction of rows in $G$ with label $c$ (here $c$ is up or down).
- A pure group (all up) has $\text{Gini} = 1 - 1^2 = 0$. A 50/50 group has $1 - 0.5^2 - 0.5^2 = 0.5$, the maximum for two labels. The split score is the parent's Gini minus the row-weighted Gini of the children. Gini plays the role for labels that SSE plays for numbers: both are 0 for a group where every row has the same answer.

### Step 3: repeat inside each group

Apply step 2 again inside the left group and inside the right group, and so on. Each level of questions is one level of **depth**. A tree of depth $d$ has at most $2^d$ leaves. With no limit, it keeps splitting until each leaf holds one row and the training error is 0.

### Step 4: stop early

Two settings decide when splitting stops:

- `max_depth`: the most questions on any path. The library default for trees inside forests and boosting is 4 (forest) or 3 (boosting).
- `min_samples_leaf`: the fewest training rows a leaf may hold. The library default is 20, so every forecast is an average of at least 20 returns.

Both exist because a leaf with 1 row forecasts that one row's target, which on returns is noise. Section 2 measures exactly how much noise.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $j$ | split feature | which column the question asks about | `return_lag_1` or `imbalance` |
| $s$ | threshold | the cut point | a return like 0.002, an imbalance like 0.3 |
| $\bar y_G$ | leaf mean | forecast for rows in leaf $G$ | a return, about $\pm 0.003$ |
| $\text{SSE}(G)$ | regression impurity | squared deviations inside $G$ | |
| $q_c$ | class fraction | share of label $c$ in a group | 0.4 to 0.6 on returns |
| $\text{Gini}(G)$ | classification impurity | $1 - \sum_c q_c^2$ | at most 0.5 |
| $d$ | depth | questions per path | 3 or 4 |

### Worked example by hand

Four rows, one feature $x = (1, 2, 3, 4)$, target $y = (1, 2, 6, 7)$. The parent mean is $4$ and $\text{SSE}(\text{parent}) = 9 + 4 + 4 + 9 = 26$. The candidate thresholds sit halfway between neighbouring $x$ values:

- $s = 1.5$: left $\{1\}$, SSE 0; right $\{2, 6, 7\}$, mean 5, SSE $9 + 1 + 4 = 14$. Decrease $26 - 14 = 12$.
- $s = 2.5$: left $\{1, 2\}$, mean 1.5, SSE $0.25 + 0.25 = 0.5$; right $\{6, 7\}$, mean 6.5, SSE 0.5. Decrease $26 - 1 = 25$.
- $s = 3.5$: by symmetry the same as $s = 1.5$, decrease 12.

So the stump splits at $s = 2.5$ and forecasts 1.5 for $x \le 2.5$ and 6.5 above.

Gini example: a group with 6 up and 4 down has $\text{Gini} = 1 - 0.6^2 - 0.4^2 = 1 - 0.36 - 0.16 = 0.48$. Split it into $(5 \text{ up}, 1 \text{ down})$ and $(1 \text{ up}, 3 \text{ down})$: Ginis $1 - (5/6)^2 - (1/6)^2 = 0.278$ and $1 - 0.25^2 - 0.75^2 = 0.375$, weighted $0.6 \cdot 0.278 + 0.4 \cdot 0.375 = 0.317$, a decrease of $0.163$.

```python
tree_feature = np.array([[1.0], [2.0], [3.0], [4.0]])
tree_target = np.array([1.0, 2.0, 6.0, 7.0])


def sum_of_squared_errors(values):
    # SSE of a group: squared distance of each value from the group's own mean.
    return ((values - values.mean()) ** 2).sum() if len(values) else 0.0


parent_sse = sum_of_squared_errors(tree_target)
for threshold in (1.5, 2.5, 3.5):
    goes_left = tree_feature[:, 0] <= threshold
    children_sse = sum_of_squared_errors(tree_target[goes_left]) + sum_of_squared_errors(tree_target[~goes_left])
    print(f"threshold {threshold}: impurity decrease {parent_sse - children_sse:.1f}")

stump = DecisionTreeRegressor(max_depth=1).fit(tree_feature, tree_target)
print("sklearn stump threshold:", stump.tree_.threshold[0], " leaf forecasts:", stump.predict([[2.0], [3.0]]))


def gini(n_up, n_down):
    total = n_up + n_down
    return 1 - (n_up / total) ** 2 - (n_down / total) ** 2


weighted_children = 0.6 * gini(5, 1) + 0.4 * gini(1, 3)
print(f"Gini parent {gini(6, 4):.3f}, children weighted {weighted_children:.3f}, decrease {gini(6, 4) - weighted_children:.3f}")
```

### Planted data and real data: one tree, walking forward

`ml.get_model` has no single-tree entry (single trees are the building block, not something you trade), but `walk_forward_predict` accepts any sklearn model, so we pass `DecisionTreeRegressor` directly. The code fits two trees, a depth-4 tree with at least 20 rows per leaf and a tree with no limits:

```python
for label, tree in (("depth 4, leaf >= 20", DecisionTreeRegressor(max_depth=4, min_samples_leaf=20, random_state=0)),
                    ("no limits", DecisionTreeRegressor(random_state=0))):
    planted_predictions = ml.walk_forward_predict(tree, features, target, train_len=1000, test_len=250)
    croissant_predictions = ml.walk_forward_predict(tree, croissant_features, croissant_target, train_len=800, test_len=200)
    print(f"single tree, {label:>20}: planted IC "
          f"{ml.information_coefficient(planted_predictions, target.loc[planted_predictions.index]):+.3f}, "
          f"CROISSANTS IC {ml.information_coefficient(croissant_predictions, croissant_target.loc[croissant_predictions.index]):+.3f}")

shallow_tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=20).fit(croissant_features.iloc[:800], croissant_target.iloc[:800])
first_split_feature = croissant_features.columns[shallow_tree.tree_.feature[0]]
print(f"first question of a depth-2 tree on CROISSANTS: is {first_split_feature} <= {shallow_tree.tree_.threshold[0]:.3f}?")
```

**How to read it.** On the planted data both trees get an IC of about 0.04, a third of the 0.12 of OLS. The true relation is a straight line, $0.15\, r_t$, and a tree can only build it from steps, each step's height estimated from a few dozen noisy returns. On CROISSANTS the first question the tree asks is about `imbalance`, the same feature ridge put its weight on in 08a, and the limited tree keeps most of the signal (about 0.26 against ridge's 0.32). The unlimited tree memorises single ticks and falls to about 0.08.

### Model card: decision tree

| Question | Answer |
|---|---|
| How it works | Splits the rows by yes/no questions chosen to reduce impurity (SSE or Gini); forecasts the leaf mean or majority label |
| Works when | The effect is a threshold or an interaction ("heavy bid AND wide spread"); features in any units (no scaling needed, a split only compares values) |
| Fails when | The effect is smooth and linear (it needs many steps to draw a line); leaves are small, so their means are noise |
| Data that suits it | Many rows per leaf; mixed feature types |
| Regression or classification | Both: SSE impurity and leaf mean, or Gini impurity and majority label |

**When it breaks / common mistakes.**

- Setting no `max_depth` or `min_samples_leaf` gives a training error of 0 and a low test IC, about 0.08 on CROISSANTS against 0.26 for the limited tree.
- Reading one tree's splits as the rules of the market is a mistake, because when you refit on the next fold the thresholds move.
- Using price levels as a feature makes a tree split on which part of the day it is, instead of on something that repeats (08a section 6).

### Check your understanding (section 1)

1. In the worked example, what is $\text{SSE}$ of the right group for $s = 1.5$, and why is $s = 2.5$ better?
2. What is the Gini impurity of a group with 3 up and 1 down?
3. A depth-5 tree has at most how many leaves?
4. Why does a tree not need standardised features, while ridge does?

## 2. The bias-variance tradeoff

**The problem.** The unlimited tree has the lowest training error of any model so far (zero) and one of the worst test scores. Ridge in 08a pulled its weights below the true values on purpose and did not get worse. We need a way to split a model's test error into parts that explain both facts.

**Prerequisites.** Section 1, lecture 08a section 8 (regularisation). From lecture 02a: the expected value $E[\cdot]$ (the average over many repeats) and the variance $\text{Var}(\cdot)$.

### Step 1: the model is random because the training rows are random

Fix one input $x_0$ (one row of features). The truth is $y = g(x_0) + \varepsilon$, where $g$ is the **true function** (on the planted data, $g(r) = 0.15\, r$) and $\varepsilon$ is noise with variance $\sigma^2_\varepsilon$ that nothing can predict. Draw a training set, fit the model, and get the forecast $\hat f(x_0)$. Draw a different training set from the same process, and the forecast changes. So $\hat f(x_0)$ is a random number, with an average $E[\hat f(x_0)]$ over training sets and a spread around that average.

### Step 2: the decomposition

The expected squared error at $x_0$, averaged over training sets and noise, is

$$E\big[(y - \hat f(x_0))^2\big] = \underbrace{\big(E[\hat f(x_0)] - g(x_0)\big)^2}_{\text{bias}^2} + \underbrace{E\big[(\hat f(x_0) - E[\hat f(x_0)])^2\big]}_{\text{variance}} + \underbrace{\sigma^2_\varepsilon}_{\text{noise}}$$

- **Bias**: how far the average forecast is from the truth. A model too rigid for the truth (a stump drawing a line) has bias no matter how much data you give it.
- **Variance**: how much the forecast moves when you swap the training set. A model that follows every wiggle of its training rows (the unlimited tree) has high variance.
- **Noise** $\sigma^2_\varepsilon$: the part of $y$ that no model can predict. On returns it is almost all of the error; it is the reason a perfect model of the planted data only reaches an IC of 0.15.

Derivation, one step per line. Write $f = \hat f(x_0)$, $\bar f = E[f]$, $g = g(x_0)$, and use $y = g + \varepsilon$:

$$\begin{aligned}
y - f &= \varepsilon + (g - \bar f) + (\bar f - f) \\
E[(y - f)^2] &= E[\varepsilon^2] + (g - \bar f)^2 + E[(\bar f - f)^2] + \text{cross terms} \\
&= \sigma^2_\varepsilon + \text{bias}^2 + \text{variance}
\end{aligned}$$

The first line adds and subtracts $g$ and $\bar f$, which changes nothing. The second squares the sum of three terms. The cross terms are 0: $\varepsilon$ is new noise, independent of the training set, with mean 0, so $E[\varepsilon \cdot (\text{anything from training})] = 0$; and $E[\bar f - f] = 0$ by the definition of $\bar f$, while $g - \bar f$ is a fixed number.

### Step 3: the tradeoff

Making a model more flexible (deeper trees, smaller $\lambda$ in ridge, more features) lowers bias and raises variance. Making it more rigid does the opposite. The test error is the sum, so it is smallest somewhere in between. On returns, where the noise is huge and the signal tiny, the best point is far towards the rigid end, because there is little signal to have bias about, and lots of noise to have variance about. That is why ridge's shrinkage did not hurt in 08a, and why the regularised linear model is the one to beat.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $x_0$ | test input | one row of features | a lagged return in $[-0.02, 0.02]$ |
| $g(x_0)$ | true function | the best possible forecast | $0.15\, x_0$ planted |
| $\hat f(x_0)$ | fitted forecast | depends on the training set | |
| $E[\hat f(x_0)]$ | average forecast | over many training sets | |
| $\sigma^2_\varepsilon$ | noise variance | unpredictable part | $10^{-4}$ (shock std 0.01) |

### Planted data: measure bias and variance directly

With a planted $g$ we can measure both terms. Draw 100 independent training sets of 500 rows from $y = 0.15\, x + \varepsilon$ with $x$ and $\varepsilon$ both normal with standard deviation 0.01. Fit each model on each set, forecast on a grid of 41 inputs from $-0.02$ to $0.02$, and compute, averaged over the grid: bias$^2$ = (mean forecast minus $0.15\, x$)$^2$, variance = the variance of the 100 forecasts. Numbers are in units of $10^{-6}$ (returns squared).

```python
evaluation_grid = np.linspace(-0.02, 0.02, 41).reshape(-1, 1)   # 41 test inputs x_0
true_forecast = 0.15 * evaluation_grid[:, 0]                    # g(x_0), the planted truth


def planted_training_set(seed, n_rows=500):
    # y = 0.15 * x + noise, x and noise both normal with standard deviation 0.01.
    random_generator = np.random.default_rng(seed)
    lagged_return = random_generator.normal(0.0, 0.01, size=(n_rows, 1))
    next_return = 0.15 * lagged_return[:, 0] + random_generator.normal(0.0, 0.01, size=n_rows)
    return lagged_return, next_return


candidate_models = {
    "linear": lambda: LinearRegression(),
    "stump (depth 1)": lambda: DecisionTreeRegressor(max_depth=1),
    "tree depth 3, leaf >= 20": lambda: DecisionTreeRegressor(max_depth=3, min_samples_leaf=20),
    "tree, no limits": lambda: DecisionTreeRegressor(random_state=0),
    "forest of 50 unlimited trees": lambda: RandomForestRegressor(n_estimators=50, random_state=0),
}
start_time = time.time()
decomposition = {}
for model_name, make_model in candidate_models.items():
    # One row of forecasts per training set: shape (100 training sets, 41 grid points).
    grid_forecasts = np.array([make_model().fit(*planted_training_set(seed)).predict(evaluation_grid)
                               for seed in range(100)])
    squared_bias = ((grid_forecasts.mean(axis=0) - true_forecast) ** 2).mean()
    variance = grid_forecasts.var(axis=0).mean()
    decomposition[model_name] = {"bias^2 (1e-6)": squared_bias * 1e6, "variance (1e-6)": variance * 1e6,
                                 "bias^2 + variance (1e-6)": (squared_bias + variance) * 1e6}
print(f"took {time.time() - start_time:.1f} s")
pd.DataFrame(decomposition).T.round(2)
```

**How to read it.** The noise variance is $\sigma^2_\varepsilon = 100 \times 10^{-6}$ and is the same for every model, so only the columns shown differ between them.

- **Linear** has almost no bias (the truth is a line) and the smallest variance: the best model, because its shape matches the truth.
- **Stump**: more bias than linear (a single step cannot draw a slope) and more variance (where the step sits moves between training sets).
- **Depth 3**: less bias than the stump (more steps) but more variance (each leaf mean comes from fewer rows).
- **No limits**: variance about the size of the noise itself. Each leaf is one training row, so the forecast is that row's noise. (Its bias$^2$ estimate also contains about $1/100$ of its variance, since the mean over 100 sets is itself noisy.)
- **Forest of unlimited trees**: the same trees, averaged, and the variance roughly halves. Section 3 explains why it does not drop further.

Every flexible model loses to the line here because the planted truth is a line and the noise is large. On data with a real threshold effect, the ranking can change; you only find out by scoring out of sample.

**When it breaks / common mistakes.**

- Judging flexibility by training error misleads you, because training error always falls as the model gets more flexible, while variance rises unseen.
- Believing more data removes bias is wrong, because more data shrinks variance, and a stump on a million rows is still a step.
- Forgetting the noise term is a mistake because on returns it dominates, so a model with half the variance of another may only gain 0.01 in IC.

### Check your understanding (section 2)

1. Which of the three terms can no model reduce?
2. You raise ridge's $\lambda$. Which way do bias and variance move?
3. Why do the cross terms in the derivation vanish?
4. In the table, why is the unlimited tree's variance close to $\sigma^2_\varepsilon$?

## 3. Random forests

**The problem.** A deep tree has low bias but high variance. If we could fit many deep trees whose errors do not line up and average them, the bias would stay low and the variance would fall. With one dataset, we need a way to make many different trees.

**Prerequisites.** Sections 1 and 2.

### Step 1: averaging cuts variance

Take $B$ forecasts $f_1, \dots, f_B$, each with variance $\sigma^2$, and average them: $\bar f = \frac{1}{B}\sum_b f_b$. If they are independent, the variance of a sum is the sum of the variances, so

$$\text{Var}(\bar f) = \frac{1}{B^2} \cdot B\sigma^2 = \frac{\sigma^2}{B}$$

The $1/B^2$ comes out because scaling a random number by $1/B$ scales its variance by $1/B^2$. Averaging leaves the mean, and so the bias, unchanged.

### Step 2: trees from one dataset are correlated

Trees fitted to the same rows are not independent. If every pair has correlation $\rho$, the covariance of any two is $\rho\sigma^2$, and summing all $B^2$ variance and covariance terms gives

$$\text{Var}(\bar f) = \frac{1}{B^2}\Big(B\sigma^2 + B(B-1)\rho\sigma^2\Big) = \rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2$$

The second form multiplies out and collects terms. As $B$ grows the second term goes to 0, but the first, $\rho\sigma^2$, stays. More trees only help down to a floor set by how alike the trees are. To lower the floor, make the trees less alike.

### Step 3: bagging: one bootstrap sample per tree

A **bootstrap sample** draws $n$ rows from the $n$ training rows **with replacement**: some rows appear twice, about 37% not at all. Each tree is grown on its own bootstrap sample, so each sees a different dataset. Growing trees on bootstrap samples and averaging is **bagging** (bootstrap aggregating).

### Step 4: random features at each split

A **random forest** adds one more source of difference: at each split, a tree may only choose among a random subset of the features. If one feature is strong (imbalance on CROISSANTS), plain bagging puts it at the top of every tree and the trees stay correlated; hiding it from some splits forces other trees to use other features, lowering $\rho$. sklearn's `max_features` sets the subset size (for regression the default uses all features, so the library's forests are bagged trees; for classification the default is $\sqrt{p}$).

The forest forecast is the average of the trees for regression, and the average of their predicted class probabilities for classification. `ml.get_model("random_forest_regression")` uses 100 trees, depth 4, at least 20 rows per leaf: shallow trees, so each one already has low variance on returns.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $B$ | number of trees | `n_estimators` | 100 |
| $\sigma^2$ | variance of one tree | | 100 (unlimited trees, units $10^{-6}$) |
| $\rho$ | correlation between two trees | how alike their errors are | about 0.4 to 0.5 for unlimited trees above |
| $\bar f$ | forest forecast | average of the trees | |

### Worked example by hand

One tree has variance $\sigma^2 = 100$ (units $10^{-6}$).

- 50 independent trees: $100/50 = 2$.
- 50 trees with $\rho = 0.45$: $0.45 \cdot 100 + 0.55 \cdot 100 / 50 = 45 + 1.1 = 46.1$.
- 1,000 trees with $\rho = 0.45$: $45 + 0.055 = 45.06$. Twenty times more trees, almost no gain.

The bias-variance table in section 2 shows the forest at roughly half the unlimited tree's variance, which is what $\rho$ near 0.45 predicts. The code below checks the formula by simulating correlated forecasts.

```python
def variance_of_average(single_variance, correlation, n_trees):
    # Var(average) = rho * sigma^2 + (1 - rho) * sigma^2 / B
    return correlation * single_variance + (1 - correlation) * single_variance / n_trees


for n_trees, correlation in ((50, 0.0), (50, 0.45), (1000, 0.45)):
    print(f"B = {n_trees:>4}, rho = {correlation}: formula {variance_of_average(100.0, correlation, n_trees):.2f}")

# Simulate: each tree's forecast = shared part + its own part, scaled so Var = 100 and corr = 0.45.
random_generator = np.random.default_rng(0)
n_repeats, n_trees, correlation = 20_000, 50, 0.45
shared_part = random_generator.normal(size=(n_repeats, 1)) * np.sqrt(correlation * 100)
own_part = random_generator.normal(size=(n_repeats, n_trees)) * np.sqrt((1 - correlation) * 100)
tree_forecasts = shared_part + own_part
print(f"simulated variance of the average of 50 correlated trees: {tree_forecasts.mean(axis=1).var():.1f}")
```

### Planted data and real data

```python
score("random_forest_regression")
```

```python
score("random_forest_classification")
```

**How to read it.** On the planted data the forest regression gets an IC near 0.08, below OLS's 0.12 and above the single depth-4 tree: averaging helped the tree, but the line is still the right shape. On CROISSANTS it reaches about 0.30, close to ridge's 0.32, because the information is in one feature (imbalance) whose effect a few splits capture. The classifier versions beat always-up on both datasets, but by less than logistic regression did in 08a.

### Model card: random forest

| Question | Answer |
|---|---|
| How it works | Many trees, each on a bootstrap sample and (for classification) random feature subsets at each split; forecasts averaged |
| Works when | Nonlinear effects and interactions; noisy features; little tuning wanted (100 trees, limited depth is a fine default) |
| Fails when | The truth is smooth and linear (steps again); the forest cannot forecast outside the range of training targets; slow with many deep trees |
| Data that suits it | Thousands of rows, features in any units, no scaling |
| Regression or classification | Both: average of forecasts, or average of class probabilities |

**When it breaks / common mistakes.**

- Adding more trees does not fix overfitting, because more trees lower the $(1-\rho)/B$ term only, and deep trees on returns still sit on the $\rho\sigma^2$ floor.
- Using sklearn's out-of-bag score on time series: it scores each tree on rows it did not see, but those rows sit between rows it did see, so it leaks like a shuffled split.
- Reading feature importances as truth is a mistake, because correlated features share importance in ways that change between folds.

### Check your understanding (section 3)

1. Ten independent forecasts each with variance 4 are averaged. What is the variance of the average?
2. With $\rho = 0.5$ and $\sigma^2 = 4$, what is the smallest variance any number of trees can reach?
3. What does random feature selection at each split change in the formula?
4. Why does averaging not reduce bias?

## 4. Gradient boosting

**The problem.** A forest averages trees grown independently; none of them knows what the others got wrong. A shallow tree alone has high bias. Boosting adds trees one at a time, each one aimed at the errors left by all the trees before it, so many high-bias trees add up to a low-bias model.

**Prerequisites.** Sections 1 to 3. Lecture 08a section 7 (residuals).

### Step 1: start from a constant

The starting model $F_0$ is the constant that minimises squared error: the mean of the training targets, $F_0(x) = \bar y$.

### Step 2: fit a tree to the residuals

Compute each row's residual $e_t = y_t - F_0(x_t)$, the part the current model gets wrong. Fit a small tree $h_1$ with the residuals as its target. Where $h_1$ forecasts a positive residual, the current model is too low.

### Step 3: add a shrunken step

$$F_m(x) = F_{m-1}(x) + \eta\, h_m(x)$$

- $F_m$: the model after $m$ trees.
- $h_m$: tree number $m$, fitted to the residuals of $F_{m-1}$.
- $\eta$: the **learning rate**, between 0 and 1. Each tree's correction is multiplied by $\eta$, so no single tree, fitted on noisy residuals, moves the model far. The library default is `learning_rate=0.05`.

Repeat for $m = 1, \dots, M$ (`max_iter`, 100 in the library). With squared loss, the residual $y_t - F(x_t)$ is minus the gradient of $\frac{1}{2}(y_t - F)^2$ with respect to $F$, so each tree takes a step in the downhill direction of the loss. That is the "gradient" in the name, and it is how boosting works for other losses (log loss for classification) too: fit each tree to minus the gradient of that loss.

### Step 4: learning rate against number of trees

A smaller $\eta$ needs more trees to reach the same training fit, but each step follows the noise less, so the final model has lower variance. Too many trees at any $\eta$ fits the training noise, because boosting's bias falls with every tree while its variance rises. On returns that point comes quickly.

The library uses sklearn's `HistGradientBoostingRegressor`, which first sorts each feature into at most 255 bins and only considers thresholds between bins. That is much faster on large data and gives nearly the same trees. Boosting is the nearest relative of the random forest: both add up shallow or deep trees. They differ in that forest trees are independent and averaged (cuts variance), while boosting trees are sequential and summed (cuts bias).

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $F_0$ | starting model | mean of training targets | about 0 for returns |
| $e_t$ | residual | $y_t - F_{m-1}(x_t)$ | |
| $h_m$ | tree $m$ | small tree fitted to residuals | depth 3, leaf $\ge 20$ |
| $\eta$ | learning rate | shrinkage per tree | 0.05 |
| $M$ | number of trees | `max_iter` | 100 |

### Worked example by hand

The section 1 data, $x = (1, 2, 3, 4)$, $y = (1, 2, 6, 7)$, with stumps and $\eta = 0.5$.

- $F_0 = 4$ (the mean). Residuals $(-3, -2, 2, 3)$.
- Tree 1: the best split of the residuals is $x \le 2.5$ (section 1), with leaf means $-2.5$ and $2.5$. $F_1 = 4 + 0.5 \cdot (-2.5, -2.5, 2.5, 2.5) = (2.75, 2.75, 5.25, 5.25)$. Residuals $(-1.75, -0.75, 0.75, 1.75)$.
- Tree 2: splits at 2.5 again (SSE 1.0, against 3.17 for the other thresholds), leaf means $-1.25$ and $1.25$. $F_2 = (2.125, 2.125, 5.875, 5.875)$. Residuals $(-1.125, -0.125, 0.125, 1.125)$.

Each step removes half ($\eta = 0.5$) of the gap between the two groups' means. The spread inside each group (1 versus 2, 6 versus 7) is never touched by these stumps, because they always split at 2.5.

```python
learning_rate = 0.5                                       # eta
boosted_forecast = np.full(4, tree_target.mean())         # F_0 = the mean
for tree_number in (1, 2):
    residuals = tree_target - boosted_forecast            # what the model still gets wrong
    residual_stump = DecisionTreeRegressor(max_depth=1).fit(tree_feature, residuals)
    boosted_forecast = boosted_forecast + learning_rate * residual_stump.predict(tree_feature)
    print(f"after tree {tree_number}: forecast {boosted_forecast}, residuals {tree_target - boosted_forecast}")

sklearn_boosting = GradientBoostingRegressor(n_estimators=2, learning_rate=0.5, max_depth=1).fit(tree_feature, tree_target)
print("sklearn GradientBoostingRegressor, stage by stage:", [stage.tolist() for stage in sklearn_boosting.staged_predict(tree_feature)])
```

### Planted data: the learning rate

The library default ($\eta = 0.05$, 100 trees) against a fast learner ($\eta = 0.5$):

```python
for rate in (0.05, 0.5):
    booster = ml.get_model("gradient_boosting_regression", learning_rate=rate)
    boosted_predictions = ml.walk_forward_predict(booster, features, target, train_len=1000, test_len=250)
    print(f"learning_rate {rate}: planted IC "
          f"{ml.information_coefficient(boosted_predictions, target.loc[boosted_predictions.index]):+.3f}")
```

```python
score("gradient_boosting_regression")
```

```python
score("gradient_boosting_classification")
```

**How to read it.** With the default rate, boosting regression gets the lowest planted IC of the tree models (about 0.05) and no edge in hit rate, and with $\eta = 0.5$ it gets worse. A hundred trees, each fitted to residuals that are almost pure noise, add noise to the forecast. On CROISSANTS, where the signal is strong, it reaches about 0.29, still below ridge. Boosting is often the strongest model on tabular data with a real nonlinear signal; on returns, it is the one most likely to fit noise.

### Model card: gradient boosting

| Question | Answer |
|---|---|
| How it works | Starts at the mean; adds shallow trees one at a time, each fitted to the current residuals (minus the gradient of the loss) and shrunk by $\eta$ |
| Works when | Strong nonlinear signal, many rows, features in any units |
| Fails when | Signal-to-noise is low (returns): later trees fit noise; too large $\eta$ or too many trees |
| Data that suits it | Large tabular data; a holdout inside the training rows to choose $\eta$ and $M$ |
| Regression or classification | Both: squared loss, or log loss with the sigmoid of lecture 08a section 9 |

**When it breaks / common mistakes.**

- Turning on early stopping (the `early_stopping` setting): sklearn then holds back a random 10% of training rows for validation, a shuffled split inside the fold. The library sets `early_stopping=False`.
- Tuning $\eta$ and $M$ on the test rows.
- Comparing it only to other trees. Compare with ridge.

### Check your understanding (section 4)

1. In the worked example, what would $F_1$ be with $\eta = 1$? What are its residuals?
2. Why is $F_0$ the mean and not 0?
3. What is the main difference between how a forest and a boosted model combine trees?
4. You halve $\eta$. Roughly what must happen to $M$ to reach the same training fit?

## 5. Support vector machines: SVM and SVR

**The problem.** Logistic regression (08a section 9) uses every training row to place its boundary, including rows far from it that are clearly up or clearly down. A support vector machine places the boundary using only the rows near it, and through kernels it can bend the boundary without building trees.

**Prerequisites.** Lecture 08a sections 7 to 9 (weighted sum, penalty, log loss), section 8 (standardising).

### Step 1: a separating line and its margin

For classification with labels $y_t \in \{-1, +1\}$, take the weighted sum $z_t = w^\top x_t + b$ and predict $\operatorname{sign}(z_t)$.

- $w$: the weight vector, one entry per feature (the $\beta$ of 08a without the intercept).
- $b$: the intercept.
- The **decision boundary** is where $z = 0$: a line for 2 features, a flat surface (a **hyperplane**) for more.

If the classes can be separated, many lines do it. The SVM picks the one with the widest **margin**: the band $-1 \le z \le 1$ around the boundary. Its width, measured in feature units, is $2 / \lVert w \rVert$, where $\lVert w \rVert = \sqrt{\sum_j w_j^2}$ is the length of $w$. So a wide margin is the same as a small $\lVert w \rVert$.

### Step 2: the hinge loss

Real data overlaps, so some rows sit inside the margin or on the wrong side. The quantity $y_t z_t$ is positive when the row is on the right side and at least 1 when it is outside the margin on the right side. The **hinge loss** charges a row only when $y_t z_t < 1$:

$$L_{\text{hinge}}(y_t, z_t) = \max(0,\ 1 - y_t z_t)$$

Rows with $y_t z_t \ge 1$ cost nothing and have no effect on the fit. The rows that do affect it, on or inside the margin, are the **support vectors**.

### Step 3: the objective and $C$

$$\min_{w, b}\ \frac{1}{2}\lVert w \rVert^2 + C \sum_{t=1}^{n} \max(0,\ 1 - y_t z_t)$$

- The first term is small when the margin is wide (small $\lVert w \rVert$), and it is the same L2 penalty as ridge.
- $C$: how much a margin violation costs relative to that penalty. Large $C$ makes violations expensive, so the fit allows as few as possible (narrow margin, follows the training rows, high variance); small $C$ accepts some violations in exchange for a wide margin (more bias, less variance). $C$ plays the role of $1/\lambda$, exactly as in sklearn's logistic regression. The library default is `C=1.0` on standardised features.

The hinge loss is the nearest relative of the log loss: both charge more the more wrong the score is, and both grow linearly for very wrong rows. They differ in that the hinge loss is exactly 0 beyond the margin, so confidently-right rows drop out of the fit, while the log loss is never 0 and every row counts a little.

### Step 4: SVR and the $\epsilon$-insensitive loss

For regression (SVR), the same idea is used with a band around the forecast instead of around the boundary:

$$L_{\epsilon}(y_t, \hat y_t) = \max(0,\ \lvert y_t - \hat y_t\rvert - \epsilon)$$

- $\epsilon$: the half-width of a band in which errors cost nothing. Outside it, the cost grows linearly with the miss (like the absolute error of 08a section 1, not the square).
- sklearn's default $\epsilon = 0.1$ is in target units. A return of 0.1 is 10%, bigger than every return in our data, so every row would be inside the band and nothing would be fitted. `ml.get_model("svm_regression")` standardises the target first, so $\epsilon = 0.1$ means 0.1 standard deviations.

### Step 5: kernels

The boundary $w^\top x + b = 0$ is straight. To bend it, one could add new features (squares, products) and fit a straight boundary in the bigger feature space. The fitted SVM only ever uses the features through dot products between rows, $x_s^\top x_t$, a single number saying how aligned two rows are. A **kernel** $k(x_s, x_t)$ replaces that dot product with another similarity number, which equals a dot product in some bigger feature space without ever building those features. The library default is the **RBF** (radial basis function) kernel

$$k(x_s, x_t) = \exp\!\big(-\gamma\, \lVert x_s - x_t\rVert^2\big)$$

- $\lVert x_s - x_t\rVert^2$: the squared distance between two rows' features.
- $\gamma$: how fast similarity falls with distance. sklearn's default `gamma="scale"` is $1 / (p \cdot \text{Var}(X))$.
- $k$ is 1 for identical rows and near 0 for distant ones. The forecast for a new row is a weighted sum of its similarities to the support vectors, so it is driven by the training rows that look like it. Large $\gamma$ means only very close rows count (a wiggly, high-variance fit).

Distances only mean something if features are in comparable units, which is why the SVMs in `get_model` sit behind a `StandardScaler`. Training cost grows between the square and the cube of $n$, so beyond about 10,000 rows SVMs become slow.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $w$, $b$ | weights, intercept | the boundary $w^\top x + b = 0$ | |
| $2/\lVert w\rVert$ | margin width | width of the band $-1 \le z \le 1$ | 2 in the worked example |
| $y_t z_t$ | functional margin | $\ge 1$ means right side, outside the band | |
| $C$ | violation cost | inverse penalty | 1.0 |
| $\epsilon$ | insensitive band | errors inside it cost 0 (SVR) | 0.1 target standard deviations |
| $k$ | kernel | similarity of two rows | RBF |
| $\gamma$ | RBF width | how fast similarity decays | $1/(p \cdot \text{Var}(X))$ |

### Worked example by hand

One feature, four rows: $x = (-2, -1, 1, 2)$ with labels $(-1, -1, +1, +1)$. By symmetry the boundary is at $x = 0$, so $b = 0$. The closest rows, $x = \pm 1$, must sit exactly on the margin, $y_t z_t = 1$: $1 \cdot w \cdot 1 = 1$ gives $w = 1$. Margin width $2/\lVert w \rVert = 2$, from $-1$ to $1$. The support vectors are the rows at $-1$ and $1$; the rows at $\pm 2$ have $y_t z_t = 2$ and hinge loss 0.

Hinge loss for three new rows with $w = 1$, $b = 0$: a row at $x = 0.5$ labelled $+1$ has $y z = 0.5$, loss $0.5$ (right side, inside the margin); a row at $x = -0.5$ labelled $+1$ has $y z = -0.5$, loss $1.5$ (wrong side); a row at $x = 3$ labelled $+1$ has loss 0.

$\epsilon$-insensitive loss with $\epsilon = 0.1$, for misses $(0.05, -0.3, 0.12)$: $(0, 0.2, 0.02)$.

```python
svm_feature = np.array([[-2.0], [-1.0], [1.0], [2.0]])
svm_labels = np.array([-1, -1, 1, 1])
# A very large C means "no violations allowed", the separable case worked out above.
linear_svm = SVC(kernel="linear", C=1000.0).fit(svm_feature, svm_labels)
weight = linear_svm.coef_[0, 0]
print(f"w = {weight:.3f}, b = {linear_svm.intercept_[0]:.3f}, margin width 2/|w| = {2 / abs(weight):.3f}, "
      f"support vectors at x = {svm_feature[linear_svm.support_, 0]}")

new_rows, new_labels = np.array([0.5, -0.5, 3.0]), np.array([1, 1, 1])
scores = weight * new_rows + linear_svm.intercept_[0]                 # z = w * x + b
print("hinge losses:", np.maximum(0.0, 1 - new_labels * scores).round(3))

misses, band = np.array([0.05, -0.3, 0.12]), 0.1
print("epsilon-insensitive losses:", np.maximum(0.0, np.abs(misses) - band).round(3))
```

### Planted data and real data

```python
score("svm_regression")
```

```python
score("svm_classification")
```

**How to read it.** SVR gets an IC near 0.08 on the planted data and about 0.22 on CROISSANTS, the lowest of the regressions on the real ticks. Part of the reason on CROISSANTS: 73% of the targets are exactly 0, so after standardising most rows sit inside the $\epsilon$ band and only the rows that moved shape the fit. The SVM classifier beats always-up on both datasets, by less than logistic regression. On this data the RBF kernel's flexibility adds variance, not signal.

### Model card: SVM and SVR

| Question | Answer |
|---|---|
| How it works | Widest-margin boundary with hinge loss (SVM), or a flat-as-possible fit with an $\epsilon$ band (SVR); kernels compare rows by similarity to bend the fit |
| Works when | Medium-sized data (hundreds to ~10,000 rows), a boundary that is curved but smooth, standardised features |
| Fails when | Unscaled features or target; large $n$ (slow); $C$ and $\gamma$ chosen badly; returns, where the RBF kernel fits noise |
| Data that suits it | Standardised features, moderate $n$, a real nonlinear structure |
| Regression or classification | Both: SVC (hinge loss) and SVR ($\epsilon$-insensitive loss) |

**When it breaks / common mistakes.**

- Leaving SVR's $\epsilon = 0.1$ with an unscaled return target puts every row inside the band, so the fit is flat.
- Treating `.decision_function` scores as probabilities: they are distances from the boundary. (`SVC(probability=True)` fits an extra calibration with internal cross-validation, which shuffles.)
- Raising $C$ or $\gamma$ until the training score is high moves the model to the variance side of section 2.

### Check your understanding (section 5)

1. A row with label $-1$ gets score $z = 0.3$. What is its hinge loss? Is it a support vector?
2. If $\lVert w \rVert = 4$, how wide is the margin?
3. With $\epsilon = 0.2$, what is the loss for a miss of $-0.5$?
4. Why does an RBF kernel need standardised features?

## 6. The IC table: every model, same folds

**The problem.** Ten model setups, two datasets. Without one table built the same way, it is easy to remember the best number and forget what it was compared against.

**Prerequisites.** Lecture 08a sections 4 and 5 (IC, hit rate, edge), sections 1 to 5 above.

The linear models from 08a go through the same `score` so the table is complete:

```python
for name in ("linear", "ridge", "lasso", "logistic"):
    score(name)
ic_table = pd.DataFrame(results).T.loc[list(ml.MODEL_NAMES)].round(3)
ic_table
```

**How to read it.**

- **Planted data, regression IC** (ceiling about 0.15): linear, ridge and lasso about 0.12; random forest and SVR about 0.08; boosting about 0.05. The truth is a line, so the line wins, and the more flexible the model, the more of its forecast is fitted noise (section 2).
- **Planted data, hit rate edge**: every model is between $-0.2$ and $+2.1$ percentage points from the bar, which is what a real but weak edge looks like. Boosting regression has no edge.
- **CROISSANTS, regression IC**: linear and ridge about 0.32, lasso about 0.31, forest about 0.30, boosting about 0.29, SVR about 0.22. The information is mostly one feature, imbalance, and a weighted sum captures it.
- **CROISSANTS, hit rate**: 0.67 to 0.74, edges of 11 to 21 percentage points over the better of always-up and always-down. The imbalance says which way the next move goes.
- Nothing nonlinear beats the linear models on either dataset. On returns, start with ridge or logistic, and move to trees only if they beat the linear model out of sample by more than the noise band ($2/\sqrt{N} \approx 0.05$ on the 1,750 planted test rows).

**The CROISSANTS IC of 0.32 cannot be traded through the spread.** Lecture 08a showed the typical predicted move is about 0.04 price units while crossing half the bid-ask spread costs about 0.5. Section 8 backtests it with that cost.

**When it breaks / common mistakes.**

- Trying many models and reporting the best IC overstates the result, because with ten tries the best of ten noisy scores is biased upwards (lecture 07, multiple testing). Pick a short list before looking.
- Comparing ICs from different folds, horizons or targets.
- Treating a 0.01 difference in IC as a ranking. On 1,750 rows the noise band is $\pm 0.05$.

### Check your understanding (section 6)

1. Which model would you choose for the CROISSANTS forecast, and why not the forest?
2. Why does a nonlinear model not win on the planted data even though it can draw a line from steps?
3. The forest's planted IC is 0.08 and OLS's is 0.12, on 1,750 rows. Is that difference clearly more than noise?

## 7. PCA from zero: factors and residual returns

**The problem.** The Algothon sample has 50 stocks over 500 days. On a day the market rises, most of them rise together. If you want to bet that one stock is cheap relative to the others, that common move has to be removed first, or the bet you meant as relative is a bet on the market. PCA finds the common moves from the returns alone, without a target: it is **unsupervised**.

**Prerequisites.** Lecture 00b, sections 5.2 and 5.4 (variance, covariance, correlation), lecture 08a section 7 (matrix products, transpose).

### Step 1: the returns matrix

Let $R$ be the $T \times N$ matrix of daily returns: $T$ days (rows), $N$ assets (columns), each column with its training mean subtracted, so every column averages 0. Entry $r_{t,i}$ is asset $i$'s demeaned return on day $t$.

### Step 2: the covariance matrix

$$\Sigma = \frac{1}{T - 1} R^\top R$$

- $\Sigma$: the **covariance matrix**, $N \times N$. Entry $(i, k)$ is $\frac{1}{T-1}\sum_t r_{t,i}\, r_{t,k}$, the covariance of assets $i$ and $k$. The diagonal entries are the variances.
- It is the $X^\top X$ of 08a, with assets in place of features, divided by $T - 1$. It is symmetric: entry $(i,k)$ equals entry $(k,i)$.

### Step 3: a portfolio's variance

Take weights $v = (v_1, \dots, v_N)$ and form the portfolio return $f_t = \sum_i v_i\, r_{t,i}$, written $f = Rv$. Its variance is

$$\text{Var}(f) = \frac{1}{T-1} (Rv)^\top (Rv) = v^\top \Sigma\, v$$

using $(Rv)^\top = v^\top R^\top$ (transposes reverse products) and then the definition of $\Sigma$.

### Step 4: the direction of largest variance

PCA asks: which weights $v$ of length 1 ($v^\top v = 1$) give the portfolio with the **largest** variance? The length must be fixed, otherwise doubling $v$ quadruples the variance and there is no maximum. The answer (using a Lagrange multiplier $\lambda$ for the length constraint and setting the gradient of $v^\top\Sigma v - \lambda(v^\top v - 1)$ to zero, the same gradient rules as 08a section 7) is

$$\Sigma v = \lambda v$$

- A vector $v$ that $\Sigma$ only stretches, without turning it, is an **eigenvector** of $\Sigma$. Multiplying by $\Sigma$ returns the same direction, scaled by the number $\lambda$.
- $\lambda$ is the **eigenvalue** belonging to $v$. Multiply both sides by $v^\top$ on the left: $v^\top \Sigma v = \lambda v^\top v = \lambda$. So the eigenvalue **is** the variance of that portfolio.
- An $N \times N$ symmetric matrix has $N$ eigenvectors, all at right angles to each other (**orthogonal**: $v_k^\top v_m = 0$), with eigenvalues $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_N \ge 0$. The first is the largest-variance portfolio; the second is the largest-variance portfolio at right angles to the first; and so on.

Here $\lambda$ is a variance and has nothing to do with the ridge penalty of 08a; the same letter is standard in both places.

### Step 5: factors, loadings and explained variance

- The eigenvector $v_k$ is the **loading** vector of factor $k$: entry $v_{k,i}$ says how much asset $i$ moves with factor $k$.
- The **factor return** on day $t$ is $f_{k,t} = \sum_i v_{k,i}\, r_{t,i}$: the return of the loading-weighted portfolio.
- The **explained variance ratio** of factor $k$ is $\lambda_k / \sum_m \lambda_m$. The sum of all eigenvalues equals the sum of the asset variances (the trace of $\Sigma$), so the ratio is factor $k$'s share of the total variance.

### Step 6: residual returns

Keep the first $K$ factors. Rebuild each return from them and call the rest the **residual**:

$$r_{t,i} = \sum_{k=1}^{K} v_{k,i}\, f_{k,t} + e_{t,i}$$

- $e_{t,i}$: asset $i$'s **residual return** on day $t$, the part the $K$ common factors do not explain. This is what PCA statistical arbitrage trades: when a stock's residuals add up to an unusually large move, bet on it coming back (lecture A1).

In the code: `factor_returns = demeaned_returns @ components.T` is $f = Rv$ for all factors at once, `explained_part = factor_returns @ components` is the first sum, and `residual_returns = demeaned_returns - explained_part` is $e$. `pca_factors` also flips each factor's sign so its loadings sum to a positive number, because $v$ and $-v$ are equally valid eigenvectors.

PCA is the nearest relative of OLS: both minimise a sum of squared errors. They differ in which errors. OLS measures misses in $y$ only, given $X$. PCA has no $y$; it minimises the squared distance of each day's return vector from its rebuild out of $K$ factors, treating all assets alike.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $R$ | returns matrix | $T \times N$, columns demeaned | $250 \times 50$ training days |
| $\Sigma$ | covariance matrix | $R^\top R / (T-1)$ | $50 \times 50$ |
| $v_k$ | eigenvector, loadings | weights of factor $k$, length 1 | factor 1: all 50 entries positive |
| $\lambda_k$ | eigenvalue | variance of factor $k$ | |
| $\lambda_k / \sum_m \lambda_m$ | explained variance ratio | share of total variance | 0.19 for factor 1 on Algothon |
| $f_{k,t}$ | factor return | $\sum_i v_{k,i} r_{t,i}$ | |
| $K$ | factors kept | | 1 to a few |
| $e_{t,i}$ | residual return | return minus the factor part | |

### Worked example by hand

Two assets, four days, already demeaned: $a = (2, -1, -1, 0)$ and $b = (1, 1, -2, 0)$.

- Variances: $\sum a_t^2 / 3 = 6/3 = 2$ and $\sum b_t^2 / 3 = 6/3 = 2$. Covariance: $\sum a_t b_t / 3 = (2 - 1 + 2 + 0)/3 = 1$. So $\Sigma = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$.
- Try $v_1 = \frac{1}{\sqrt 2}(1, 1)$: $\Sigma v_1 = \frac{1}{\sqrt 2}(3, 3) = 3\, v_1$, so $\lambda_1 = 3$. Try $v_2 = \frac{1}{\sqrt 2}(1, -1)$: $\Sigma v_2 = \frac{1}{\sqrt 2}(1, -1)$, so $\lambda_2 = 1$.
- Explained variance ratios: $3/4 = 0.75$ and $1/4 = 0.25$. The total, 4, is $2 + 2$, the sum of the variances.
- Factor 1 return: $f_{1,t} = (a_t + b_t)/\sqrt 2 = (3, 0, -3, 0)/\sqrt 2 = (2.121, 0, -2.121, 0)$. Its variance: $(4.5 + 4.5)/3 = 3 = \lambda_1$.
- Residual on day 1 with $K = 1$: $(2, 1) - f_{1,1}\, v_1 = (2, 1) - \frac{3}{\sqrt 2} \cdot \frac{1}{\sqrt 2}(1, 1) = (2, 1) - (1.5, 1.5) = (0.5, -0.5)$.

```python
two_asset_returns = pd.DataFrame({"asset_a": [2.0, -1.0, -1.0, 0.0], "asset_b": [1.0, 1.0, -2.0, 0.0]})
covariance_matrix = two_asset_returns.cov()          # divides by T - 1
print("covariance matrix:\n", covariance_matrix.to_numpy())

# eigh is numpy's eigen-solver for symmetric matrices; it returns eigenvalues smallest first.
eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix.to_numpy())
print("eigenvalues (largest first):", eigenvalues[::-1], " first eigenvector:", eigenvectors[:, -1].round(4))

two_asset_factors = ml.pca_factors(two_asset_returns, n_components=1)
print("explained variance ratio:", two_asset_factors["explained_variance_ratio"].round(3).tolist())
print("factor 1 returns:", two_asset_factors["factor_returns"]["factor_1"].round(3).tolist())
print("residual on day 1:", two_asset_factors["residual_returns"].iloc[0].round(3).tolist())
```

### Planted data: one market factor, known loadings

Twenty assets over 500 days. Each day a market return $m_t$ (standard deviation 0.01) hits every asset in proportion to a planted loading $\beta_i$ between 0.5 and 1.5, plus the asset's own noise (standard deviation 0.01): $r_{t,i} = \beta_i\, m_t + u_{t,i}$. PCA is fitted on the first 250 days only (`train_len=250`) and must find $m_t$ and the $\beta_i$ without being told.

```python
random_generator = np.random.default_rng(0)
n_days, n_assets = 500, 20
market_return = random_generator.normal(0.0, 0.01, n_days)                   # m_t
planted_loadings = random_generator.uniform(0.5, 1.5, n_assets)              # beta_i
own_noise = random_generator.normal(0.0, 0.01, (n_days, n_assets))          # u_{t,i}
planted_panel = pd.DataFrame(market_return[:, None] * planted_loadings + own_noise,
                             columns=[f"asset_{number}" for number in range(n_assets)])

planted_factors = ml.pca_factors(planted_panel, n_components=3, train_len=250)
print("explained variance ratio of the first 3 factors:", planted_factors["explained_variance_ratio"].round(3).tolist())
print("corr(factor 1, planted market) on the 250 days PCA never saw:",
      round(np.corrcoef(planted_factors["factor_returns"]["factor_1"].iloc[250:], market_return[250:])[0, 1], 3))
print("corr(factor 1 loadings, planted loadings):",
      round(np.corrcoef(planted_factors["loadings"]["factor_1"], planted_loadings)[0, 1], 3))
```

**How to read it.** Factor 1 explains about 57% of the variance, and factors 2 and 3 about 3% each, the level of pure noise (with 20 assets and no other structure, each leftover factor gets about $1/20$ of the noise variance). Factor 1's returns correlate about 0.98 with the planted market on unseen days, and its loadings correlate about 0.97 with the planted $\beta_i$. PCA found the planted factor.

### On real data: the Algothon panel

The 50 Algothon stocks, leaving out `ALGO` (a fixed-share basket of the other 50 set on day 0, so effectively an index). PCA is fitted on the first 250 days:

```python
panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv")
panel_returns = signals.simple_returns(panel).dropna()
stock_returns = panel_returns.drop(columns="ALGO")

factors = ml.pca_factors(stock_returns, n_components=10, train_len=250)
factors["explained_variance_ratio"].plot.bar(figsize=(9, 3), title="Share of variance explained by each factor (fit on first 250 days)")
plt.show()

factor_1 = factors["factor_returns"]["factor_1"]
later_days = factor_1.index[250:]   # the days PCA never saw
print(f"factor 1 explains {factors['explained_variance_ratio'].iloc[0]:.1%} of the variance; factor 2 {factors['explained_variance_ratio'].iloc[1]:.1%}")
print(f"correlation of factor 1 with ALGO on the days PCA never saw: "
      f"{np.corrcoef(factor_1.loc[later_days], panel_returns['ALGO'].loc[later_days])[0, 1]:.3f}")
print(f"all 50 loadings on factor 1 positive: {(factors['loadings']['factor_1'] > 0).all()}")

upper_triangle = np.triu_indices(stock_returns.shape[1], k=1)   # each pair of stocks once
raw_pair_correlation = stock_returns.iloc[250:].corr().to_numpy()[upper_triangle].mean()
residual_pair_correlation = factors["residual_returns"].iloc[250:].corr().to_numpy()[upper_triangle].mean()
print(f"average correlation between two stocks, unseen days: raw returns {raw_pair_correlation:.3f}, "
      f"residuals after 10 factors {residual_pair_correlation:.3f}")
```

**How to read it.**

- Factor 1 explains about 19% of the variance and factor 2 about 8%; after that the bars shrink slowly with no clear gap. Every stock loads positively on factor 1, and its returns correlate 0.985 with `ALGO` on days PCA never saw. So factor 1 **is** the market. PCA found the index without being told it exists.
- On the unseen days two stocks have an average return correlation of about 0.20; after removing 10 factors, their residuals average about $-0.02$. The common moves are gone, which is what a relative-value strategy needs.
- Choosing $K$ is a judgement call. A common rule: keep factors until the bars flatten out. Here that is 1 or 2.

### Model card: PCA

| Question | Answer |
|---|---|
| How it works | Eigenvectors of the covariance matrix of returns, ordered by eigenvalue (variance); factor returns are loading-weighted portfolios; residuals are what is left |
| Works when | Many assets driven by a few common moves; you want relative-value residuals |
| Fails when | Fitted on all days (the test days leak into the loadings); the covariance changes over time; $N$ close to $T$ makes the later eigenvectors noise |
| Data that suits it | A panel of returns (not prices), demeaned, many more days than assets |
| Regression or classification | Neither: unsupervised, no target |

**When it breaks / common mistakes.**

> ⚠️ **Fit PCA on training rows only** (`train_len=`). The old Algothon held-out figure fitted the factor model on all days and then "tested" on some of them, so every test fold had seen its own future.

- Running PCA on prices instead of returns fails because prices wander (08a section 2), so the first factor is the trend over the sample.
- Reading factor 2 or 3 as an economic story is unsafe, because below the first factor the loadings change from one window to the next.
- Mixing assets with very different volatility lets the most volatile assets dominate the first factors. Standardise the columns if that is not what you want.

### Check your understanding (section 7)

1. With $N = 50$ assets, what are the shapes of $\Sigma$ and of one eigenvector?
2. Why must the loadings have length 1 when we maximise portfolio variance?
3. Eigenvalues of a $3 \times 3$ covariance matrix are 6, 3 and 1. What is factor 1's explained variance ratio?
4. In the worked example, what is the residual on day 3 with $K = 1$?

## 8. From predictions to positions, and the threshold result

**The problem.** A forecast is not a trade. You need a rule that turns each forecast into a position, and then the backtester to charge costs. The rule decides how often you trade, and on returns the costs of trading often can be larger than the edge.

**Prerequisites.** Lecture 06 (`run_backtest`, `cost_bps`, Sharpe ratio), lecture 08a section 7 (the linear model on the planted data).

### Step 1: the sign rule with a threshold

$$\text{position}_t = \begin{cases} +Q & \text{if } \hat y_t > \tau \\ -Q & \text{if } \hat y_t < -\tau \\ 0 & \text{otherwise} \end{cases}$$

- $\hat y_t$: the forecast of the return from $t$ to $t+1$.
- $Q$: the position size (`max_position`), 1 unit here.
- $\tau$: the **threshold** (`threshold`). $\tau = 0$ means always in the market, long or short. A positive $\tau$ skips small forecasts, with the aim of trading less.

`ml.predictions_to_positions` is three lines of this:

```python
positions = pd.Series(0.0, index=predictions.index, name="position")
positions.loc[predictions > threshold] = max_position
positions.loc[predictions < -threshold] = -max_position
```

`run_backtest` shifts positions by one row, so the position chosen with the forecast at row $t$ earns the price move from $t$ to $t+1$, exactly what a horizon-1 target forecast.

### Step 2: costs

The backtester charges `cost_bps` basis points (1 bp = 0.0001 = 0.01%) of the traded value on every unit bought or sold. Going from $-1$ to $+1$ trades 2 units. The edge per trade is about the size of the typical forecast and the cost per trade is fixed, so the question is which of the two is larger.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $\hat y_t$ | forecast | walk-forward linear model | median size about 0.001 |
| $Q$ | position size | units held | 1 |
| $\tau$ | threshold | skip forecasts smaller than this | 0 or 0.002 |
| cost | cost per unit traded | `cost_bps` | 0 or 10 bp |

### Worked example by hand

Forecasts $(0.003, 0.001, -0.0005, -0.004)$, $Q = 1$.

- $\tau = 0$: positions $(+1, +1, -1, -1)$. Units traded after the first: $0, 2, 0$.
- $\tau = 0.002$: positions $(+1, 0, 0, -1)$. Units traded after the first: $1, 0, 1$.

Both trade 2 units after the first row here: going through flat costs the same as flipping directly. The threshold only saves trades when the forecast crosses zero and comes back without passing $\pm\tau$.

```python
toy_predictions = pd.Series([0.003, 0.001, -0.0005, -0.004])
for threshold in (0.0, 0.002):
    toy_positions = ml.predictions_to_positions(toy_predictions, threshold=threshold, max_position=1)
    print(f"threshold {threshold}: positions {toy_positions.tolist()}, units traded after row 0 {toy_positions.diff().abs().iloc[1:].tolist()}")
```

### Planted data: the linear model, with and without costs and a threshold

```python
linear_predictions = ml.walk_forward_predict(ml.get_model("linear"), features, target, train_len=1000, test_len=250)
test_prices = prices.loc[linear_predictions.index]
print(f"median |forecast|: {linear_predictions.abs().median():.5f}  (10 bps = 0.00100)")

backtest_rows = {}
for threshold in (0.0, 0.002):
    positions = ml.predictions_to_positions(linear_predictions, threshold=threshold, max_position=1)
    for cost_bps in (0, 10):
        result = backtest.run_backtest(test_prices, positions, cost_bps=cost_bps)
        metrics = backtest.performance_metrics(result["pnl"])
        backtest_rows[(threshold, cost_bps)] = {
            "gross PnL": result["gross_pnl"].sum(), "cost": result["cost"].sum(), "net PnL": metrics["total_pnl"],
            "Sharpe": metrics["sharpe"], "position changes": int((positions.diff().abs() > 0).sum()),
            "fraction flat": (positions == 0).mean()}
pd.DataFrame(backtest_rows).T.rename_axis(["threshold", "cost bps"]).round(2)
```

**How to read it.**

- **No threshold, no cost**: the planted signal makes money, Sharpe about 1.6.
- **No threshold, 10 bps**: Sharpe about 0.2. The median forecast is about 0.001, the same as the 10 bp cost, so most trades' expected gain is eaten by their cost: costs of about 93 against a gross PnL of about 108.
- **Threshold 0.002**: flat about 80% of the time, position changes down from 804 to 575, costs down from about 93 to 36. But the gross PnL falls even more, from about 108 to 38, so the Sharpe at 10 bps falls to about 0.06. **The threshold made things worse.** The skipped small forecasts still carried a small positive edge, and going through flat on the way from long to short costs as much as flipping (worked example).
- To trade less you need a signal that changes more slowly (a longer horizon), not a filter on a fast one. Whatever you try, choose $\tau$ on training rows, never by reading this table.

### On real data: the CROISSANTS IC of 0.32, through the spread

Ridge on CROISSANTS from 08a, traded with the sign rule. Buying at the ask and selling at the bid costs half the spread per unit against the mid; in basis points of the mid that is the `cost_bps` below:

```python
croissant_ridge_predictions = ml.walk_forward_predict(ml.get_model("ridge"), croissant_features, croissant_target,
                                                      train_len=800, test_len=200)
half_spread_bps = orderbook.spread(book).median() / 2 / mid.median() * 10_000
croissant_positions = ml.predictions_to_positions(croissant_ridge_predictions, threshold=0.0, max_position=1)
for cost_bps in (0.0, half_spread_bps):
    croissant_result = backtest.run_backtest(mid.loc[croissant_positions.index], croissant_positions, cost_bps=cost_bps)
    print(f"cost {cost_bps:.2f} bps: gross PnL {croissant_result['gross_pnl'].sum():+.1f}, "
          f"cost {croissant_result['cost'].sum():.1f}, net PnL {croissant_result['pnl'].sum():+.1f}")
```

**How to read it.** Half the spread is about 1.16 bp of the mid. Without costs the IC-0.32 forecast earns about 75 price units over 1,000 ticks. Paying half the spread on every unit traded costs about 433, so the net is about $-358$. The forecast is real and the strategy loses money: the gross profit is about a sixth of the cost of trading it. A market maker, who earns the spread instead of paying it, could use the same forecast to decide where to quote.

**When it breaks / common mistakes.**

- Backtesting without costs and reporting the Sharpe.
- Choosing the threshold that looks best in the backtest table, which is fitting on the test rows.
- Assuming a threshold reduces costs in proportion to the time flat, when here positions changed only about 30% less while the position was flat 80% of the time.
- Forgetting that `run_backtest` shifts positions and shifting them yourself as well, which delays the trade by two rows.

### Check your understanding (section 8)

1. Forecasts $(0.001, -0.001, 0.001)$, $\tau = 0$. How many units are traded after the first row?
2. Same forecasts with $\tau = 0.002$. Positions?
3. Why can a threshold lower the Sharpe even though it lowers costs?
4. A forecast's typical size is 0.5 bp and the cost is 1.16 bp. What do you expect from aggressive trading?

## Summary

- A decision tree splits rows by yes/no questions chosen to cut impurity (SSE for regression, Gini for classification) and forecasts the leaf mean; `max_depth` and `min_samples_leaf` limit how far it follows noise.
- Test error = bias$^2$ + variance + noise. Measured on planted data, the linear model had the least of both; an unlimited tree's variance was as large as the noise itself.
- A random forest averages trees on bootstrap samples: variance falls to $\rho\sigma^2 + (1-\rho)\sigma^2/B$, about half for unlimited trees here. Gradient boosting adds trees fitted to residuals, each shrunk by the learning rate $\eta$, which cuts bias and, on returns, adds noise.
- SVMs maximise the margin $2/\lVert w\rVert$ with the hinge loss and cost $C$; SVR ignores errors inside an $\epsilon$ band; the RBF kernel compares rows by distance, so features must be standardised.
- The IC table: on the planted data the linear models reach 0.12 (ceiling 0.15), the nonlinear ones 0.05 to 0.08. On CROISSANTS linear and ridge reach 0.32 and nothing nonlinear beats them.
- PCA is the eigen-decomposition of the covariance matrix; eigenvalues are factor variances. On Algothon factor 1 explains about 19% and correlates 0.985 with `ALGO` on unseen days; residuals lose the common moves.
- The planted forecast's Sharpe drops from about 1.6 to 0.2 at 10 bps, and a 0.002 threshold made it worse (0.06). The CROISSANTS IC of 0.32 earns 75 before costs and loses 358 after paying half the spread.

## Answers

#### Section 1
1. $\{2, 6, 7\}$ has mean 5 and SSE $9 + 1 + 4 = 14$. At $s = 2.5$ the children's SSE is $0.5 + 0.5 = 1$, a decrease of 25 against 12.
2. $1 - 0.75^2 - 0.25^2 = 1 - 0.5625 - 0.0625 = 0.375$.
3. $2^5 = 32$.
4. A split only compares one feature's values with a threshold, so rescaling a feature moves the threshold and changes nothing else. Ridge's penalty adds coefficients across features, which depends on their units.

#### Section 2
1. The noise $\sigma^2_\varepsilon$.
2. Bias rises, variance falls.
3. The new noise $\varepsilon$ has mean 0 and is independent of the training set, and $E[\bar f - f] = 0$ by the definition of $\bar f$, while $g - \bar f$ is a constant.
4. Each leaf holds one training row, so the forecast is that row's target, $0.15\, x$ plus one draw of noise with variance $\sigma^2_\varepsilon$; across training sets that noise draw changes.

#### Section 3
1. $4/10 = 0.4$.
2. $\rho\sigma^2 = 0.5 \cdot 4 = 2$.
3. It lowers $\rho$, the correlation between trees, which lowers the floor $\rho\sigma^2$.
4. The average of forecasts has the same mean as each forecast, and bias is about the mean.

#### Section 4
1. $F_1 = 4 + (-2.5, -2.5, 2.5, 2.5) = (1.5, 1.5, 6.5, 6.5)$; residuals $(-0.5, 0.5, -0.5, 0.5)$.
2. The mean is the constant with the smallest squared error, so boosting starts from the best model with no features.
3. Forest trees are fitted independently and averaged; boosting trees are fitted one after another to the previous residuals and summed.
4. Roughly double $M$, since each tree moves the model about half as far.

#### Section 5
1. $y z = -0.3$, loss $1 - (-0.3) = 1.3$. Yes: any row with $y z < 1$ is a support vector.
2. $2/4 = 0.5$.
3. $\lvert -0.5\rvert - 0.2 = 0.3$.
4. The kernel uses distances between rows, and a feature in large units would dominate the distance.

#### Section 6
1. Ridge (or plain linear): the highest IC, the fewest settings, and a weight vector you can read. The forest is slightly lower and harder to inspect.
2. It can, but each step's height is estimated from a few noisy returns, so it carries more variance than a line with two parameters (section 2).
3. No. The gap, 0.04, is inside the noise band of about $\pm 0.05$, so it is suggestive, not proven, on this sample.

#### Section 7
1. $\Sigma$ is $50 \times 50$; an eigenvector has 50 entries.
2. Without a fixed length, multiplying $v$ by any number multiplies the variance by its square, so there is no maximum.
3. $6/(6 + 3 + 1) = 0.6$.
4. Day 3 is $(-1, -2)$ with $f_{1,3} = -3/\sqrt 2$, so the factor part is $(-1.5, -1.5)$ and the residual $(0.5, -0.5)$.

#### Section 8
1. Positions $(+1, -1, +1)$, units traded 2 and 2, total 4.
2. All forecasts are inside $\pm 0.002$, so positions $(0, 0, 0)$, no trades.
3. It also removes gross PnL: the skipped small forecasts still had a small positive edge, and it may not cut trades much because going through flat costs as much as flipping.
4. Losing money: each trade's expected gain is less than half its cost.

Next: lecture A1, PCA factors (advanced): turning the residual returns from section 7 into a stat-arb strategy.