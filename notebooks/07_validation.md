# 07 · Validation: how much of your backtest is real?

Lecture 06 built a backtest whose accounting we can check row by row. This lecture is about whether its result means anything. Two things make a correctly booked backtest lie. First, **selection**: try 50 settings on some data, keep the best, and report its result on the same data, and part of "the best" is the luckiest draw. Second, **one history is one draw**: even with honest parameters, a Sharpe of 1 from 1,500 rows could have come out as 0.2 or 1.8 on another history that was just as likely. We build the tools for both, test them on coin flips and on a planted edge, and then run them on the Prosperity basket, where they say there's no evidence of an edge.

## What you'll be able to do after this lecture

- Explain in-sample vs out-of-sample, and show with coin-flip strategies how picking the best inflates its Sharpe.
- Split a time series without leaking the future, and say why shuffling leaks.
- Run a grid search, a rolling or expanding walk-forward, and set an embargo.
- Explain the bootstrap from zero, why resampling single rows breaks autocorrelation, and how the block bootstrap and the $n^{1/3}$ block length fix it.
- Compute a bootstrap confidence interval for a Sharpe, compare two strategies with the paired bootstrap, and run a Monte Carlo on resampled prices.

## What you need first

- Lecture 06: `run_backtest`, `performance_metrics`, the Sharpe ratio and its $\sqrt{N}$ annualisation.
- Lecture 03: the pair strategy (z-score of a spread, enter, hold, exit).
- Lecture 04: the AR(1)/OU model $x_t = \phi x_{t-1} + \varepsilon_t$.
- Variance of a sum, and covariance (lecture 05, section 6).

## The sections

1. In-sample vs out-of-sample, and overfitting with coin flips
2. The time-ordered split, and why shuffling leaks
3. Grid search
4. Walk-forward: rolling and expanding
5. The embargo
6. The bootstrap from zero
7. A bootstrap confidence interval for the Sharpe
8. The paired bootstrap
9. Monte Carlo on resampled prices
10. Real data: walk-forward on the Prosperity basket

```python
import itertools

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from systematic import backtest, data, orderbook, signals, validation

%matplotlib inline


def pair_strategy(prices, window=100, entry=2.0, exit=0.5, hedge_ratio=1.5):
    # Same strategy as lecture 06: trade the z-score of A - hedge_ratio * B.
    spread = prices["A"] - hedge_ratio * prices["B"]
    spread_zscore = signals.zscore(spread, window)
    spread_units = pd.Series(np.nan, index=prices.index)   # NaN = "keep what you had"
    spread_units[spread_zscore > entry] = -1.0        # spread too high: short it
    spread_units[spread_zscore < -entry] = 1.0        # spread too low: buy it
    spread_units[spread_zscore.abs() < exit] = 0.0    # back near the average: close
    spread_units = spread_units.ffill().fillna(0.0)
    return pd.DataFrame({"A": spread_units, "B": -hedge_ratio * spread_units})
```

## 1. In-sample vs out-of-sample, and overfitting with coin flips

**The problem.** Lecture 06 picked a window of 200 for the Prosperity basket because it made money at zero cost, then reported that money as the result. Windows 50 and 100 did worse. Was 200 better, or just luckier on those 2,000 ticks? Reporting a number on the same data it was chosen on can't tell the two apart.

**Prerequisites:** lecture 06 (Sharpe, $\sqrt{N}$ annualisation).

**Building it up.**

*In-sample and out-of-sample.* Data used to choose anything (parameters, the strategy itself, a hedge ratio) is **in-sample**. Data that played no part in any choice is **out-of-sample**. A result measured in-sample is a mix of edge and selection luck; out-of-sample, the selection luck is gone because the choice couldn't see that data.

*Overfitting.* Choosing in a way that fits the noise of the in-sample data instead of a pattern that repeats is **overfitting**. The more options you choose from, the more noise you can fit.

*The cleanest possible test: strategies with no edge at all.* Take a random walk (lecture 02a: each step independent of the past) and 100 strategies that each hold $+1$ or $-1$ on every row by a coin flip. None can have an edge. Score all of them on the first 500 rows, pick the best, and score that one on the last 500.

*How big should the best Sharpe be by luck?* With no edge, the true mean PnL per row is 0. The sample mean $\bar{x}$ of $n$ independent rows with standard deviation $\sigma$ has variance $\sigma^2/n$ (variances add over the $n$ rows, then dividing by $n$ divides the variance by $n^2$). So $\bar{x}/\sigma$ has standard deviation $1/\sqrt{n}$, and the annualised Sharpe $\hat{S} = \sqrt{N}\,\bar{x}/s$ has

$$
\text{sd}(\hat{S}) \approx \sqrt{\frac{N}{n}}
$$

- $\hat{S}$ (S-hat) is the Sharpe measured from the sample; the hat marks an estimate.
- $N$ is the number of rows per year (252), and $n$ is the number of rows in the backtest.

For $n = 500$ this is $\sqrt{252/500} = 0.71$, and for $n = 1000$ it is $0.50$. The largest of 100 independent draws from a normal distribution sits about 2.5 standard deviations above the mean, so the best coin flip on 500 rows should show a Sharpe around $2.5 \times 0.71 \approx 1.8$, with no edge anywhere.

**Nearest related concept:** the t-statistic of lecture 06, section 7. $\hat{S}\sqrt{n/N}$ is the t-statistic of the mean PnL, so $\text{sd}(\hat{S}) = \sqrt{N/n}$ is the statement "the t-statistic has standard deviation 1 under no effect". The difference is that a t-test with $p < 0.05$ assumes one test chosen in advance, and the best of 100 isn't one.

```python
coin_prices = data.random_walk(1000, seed=3)
random_generator = np.random.default_rng(0)
coin_pnls = []
for strategy_number in range(100):
    random_positions = pd.Series(random_generator.choice([-1.0, 1.0], size=1000), index=coin_prices.index)
    coin_pnls.append(backtest.run_backtest(coin_prices, random_positions)["pnl"])

full_sharpes = np.array([backtest.performance_metrics(pnl)["sharpe"] for pnl in coin_pnls])
first_half_sharpes = np.array([backtest.performance_metrics(pnl.iloc[:500])["sharpe"] for pnl in coin_pnls])
second_half_sharpes = np.array([backtest.performance_metrics(pnl.iloc[500:])["sharpe"] for pnl in coin_pnls])
best = first_half_sharpes.argmax()

print(f"best first-half Sharpe (in-sample):       {first_half_sharpes[best]:.2f}   theory about {2.5 * np.sqrt(252 / 500):.2f}")
print(f"the same strategy on the second half:     {second_half_sharpes[best]:.2f}")
print(f"average second-half Sharpe of all 100:    {second_half_sharpes.mean():.2f}")
print(f"correlation of first-half and second-half Sharpes: {np.corrcoef(first_half_sharpes, second_half_sharpes)[0, 1]:.2f}")
print(f"std of full-sample Sharpes: {full_sharpes.std():.2f}   theory sqrt(252/1000) = {np.sqrt(252 / 1000):.2f}"
      f"   best of 100 on 1,000 rows: {full_sharpes.max():.2f}")

plt.figure(figsize=(10, 3))
plt.scatter(first_half_sharpes, second_half_sharpes, s=12)
plt.scatter(first_half_sharpes[best], second_half_sharpes[best], color="r", label="picked on the first half")
plt.axhline(0, color="k", lw=0.5); plt.axvline(0, color="k", lw=0.5)
plt.xlabel("Sharpe, first 500 rows (in-sample)"); plt.ylabel("Sharpe, last 500 rows"); plt.legend()
plt.title("100 coin-flip strategies on a random walk");
```

**How to read the output.**

- The best of 100 on the first half has a Sharpe of 2.03, a bit above the theory's 1.77. Taken on its own, that would look like a strong strategy.
- On the second half the same strategy has $-1.09$. The average over all 100 is $-0.05$, and the correlation between first-half and second-half Sharpes is $-0.07$, so in-sample rank says nothing about out-of-sample rank, because there is nothing to find.
- On the full 1,000 rows the 100 Sharpes have standard deviation 0.50, exactly $\sqrt{252/1000}$, and the best is 1.27, about as good as the planted pair strategy of lecture 06.

**Multiple testing.** Testing many strategies and reporting the best is **multiple testing**, and there are two fixes:

- Count every try (each parameter combination, each strategy idea, each tweak after seeing a result) and compare the winner with "the best of that many coin flips", not with 0.
- The **Bonferroni correction**: with $k$ tries, require confidence $1 - 0.05/k$ instead of $0.95$ for each one, so the chance that any of the $k$ passes by luck stays at most 0.05 (the chances of $k$ events add up to at most the sum of their chances). For $k = 100$ that's 0.9995, for example `bootstrap_sharpe_ci(pnl, confidence=0.9995)` (section 7). It's conservative when the tries are correlated, like neighbouring parameter values.

**When it breaks / common mistakes.**

- **Reporting the winner's in-sample number.** It's the maximum of many noisy numbers, so it's biased upwards.
- **Forgetting the tries you threw away.** Ten ideas tested and one kept is $k = 10$, even if the other nine were never written down.

### Check your understanding (section 1)

1. What is $\text{sd}(\hat{S})$ for a no-edge strategy over 2,000 daily rows?
2. Why is the correlation between first-half and second-half Sharpes near 0 here?
3. You tried 20 parameter settings. What confidence level does Bonferroni ask for?

## 2. The time-ordered split, and why shuffling leaks

**The problem.** To get out-of-sample data, the sample has to be split into a **train** part (choose on it) and a **test** part (judge on it). The default split in most machine-learning tools (`sklearn.model_selection.train_test_split`) shuffles rows at random first. On prices that puts rows from tomorrow into the training set for today, and the test score becomes meaningless.

**Prerequisites:** section 1; lecture 02a (random walk).

**Building it up.**

*The time-ordered split.* Train is the first $\lfloor f \cdot n \rfloor$ rows and test the rest, where $f$ is the train fraction (`train_frac`, e.g. 0.7) and $\lfloor \cdot \rfloor$ rounds down. Every train row comes before every test row, which is the situation you face live: you have the past and are judged on the future.

*Why shuffling leaks.* Neighbouring rows of a price series are nearly equal, because a random walk moves by about 1 per row, so $p_{t+1} \approx p_t$. After a random shuffle, almost every test row has a training row right next to it in time. Any method that can match "a test row looks like that training row" then gets the answer from a neighbour, which isn't available when forecasting the future.

*A demo.* The crudest predictor takes the price of the closest-in-time training row as its prediction for a test row's price. On a shuffled 70/30 split of 1,000 rows, the nearest training row is usually 1 row away. On the time-ordered split, test rows are 1 to 300 rows past the end of train.

**Nearest related concept:** look-ahead bias (lecture 06, section 3). Both use the future. Look-ahead lets one decision see the next price; a shuffled split lets the fitted model see future rows. The fix for both is ordering by time.

```python
walk = data.random_walk(1000, seed=1)
all_rows = np.arange(1000)


def nearest_train_row_error(train_rows, test_rows):
    # Predict each test price with the price of the closest train row in time; return the mean error and distance.
    errors, distances = [], []
    for test_row in test_rows:
        nearest = train_rows[np.abs(train_rows - test_row).argmin()]
        errors.append(abs(walk.iloc[test_row] - walk.iloc[nearest]))
        distances.append(abs(test_row - nearest))
    return np.mean(errors), np.mean(distances)


shuffled = np.random.default_rng(0).permutation(1000)
print("shuffled split:      mean |error| %.2f, mean distance to a train row %.2f rows" % nearest_train_row_error(shuffled[:700], shuffled[700:]))
print("time-ordered split:  mean |error| %.2f, mean distance to a train row %.2f rows" % nearest_train_row_error(all_rows[:700], all_rows[700:]))

train_part, test_part = validation.train_test_split_time(walk, train_frac=0.7)
print("train_test_split_time: train rows", train_part.index[0], "to", train_part.index[-1], "| test rows", test_part.index[0], "to", test_part.index[-1])
```

**How to read the output.** Shuffled, the test rows sit 1.07 rows from a training row on average and the "forecast" misses by 0.81. Time-ordered, they're 150.5 rows away and the miss is 15.72, about 20 times bigger. The shuffled score looks great and is worthless, because nobody has tomorrow's price in their training set.

**The library code.** `validation.train_test_split_time` after its checks:

```python
n_train_rows = int(len(data) * train_frac)
n_train_rows = min(max(n_train_rows, 1), len(data) - 1)  # at least 1 row on each side
return data.iloc[:n_train_rows], data.iloc[n_train_rows:]
```

`int` rounds down, the `min`/`max` line keeps at least one row on each side, and `iloc` slices by position, so the order of the rows is never touched.

**When it breaks / common mistakes.**

- **`train_test_split` with its default `shuffle=True`.** Use `train_test_split_time` instead, or pass `shuffle=False`.
- **One split, one test period.** If the test period happens to be calm or unusual, the test number is luck too. Walk-forward (section 4) gives many test periods.

### Check your understanding (section 2)

1. 1,000 rows and `train_frac=0.7`: which rows are test?
2. Why does the shuffled split give such a small error on a random walk, which can't be forecast?
3. Is shuffling a problem for a dataset where rows are independent draws (say, coin flips)? Why?

## 3. Grid search

**The problem.** A strategy has parameters (window, entry, exit). We need a rule for choosing them that uses train data only, and we need to see how much better the in-sample result looks than the out-of-sample one.

**Prerequisites:** sections 1 and 2; lecture 06.

**Building it up.**

*The grid.* List candidate values for each parameter, e.g. window $\in \{20, 50, 100, 200\}$, entry $\in \{1.0, 1.5, 2.0, 2.5\}$, exit $\in \{0.0, 0.5, 1.0\}$. The **grid** is every combination: the **Cartesian product** of the lists, with $4 \times 4 \times 3 = 48$ combinations. In general $k = \prod_j m_j$, the product of the list lengths $m_j$, and this $k$ is the number of tries of section 1.

*The search.* Backtest every combination on train, score each one with a **metric** (Sharpe here) and keep the highest. Then run only the winner on test, once.

*The warm-up.* A 200-row window can't trade in its first 199 rows, so scoring those rows would penalise slow settings for something that isn't a loss. `warmup=200` skips the first 200 train rows when scoring.

### Worked example by hand

A grid of window $\in \{20, 50\}$ and entry $\in \{1.5, 2.0\}$ has $2 \times 2 = 4$ combinations: (20, 1.5), (20, 2.0), (50, 1.5), (50, 2.0). `itertools.product` writes them out in that order.

```python
small_example = {"window": [20, 50], "entry": [1.5, 2.0]}
print(list(itertools.product(*small_example.values())))

grid = {"window": [20, 50, 100, 200], "entry": [1.0, 1.5, 2.0, 2.5], "exit": [0.0, 0.5, 1.0]}
datasets = {
    "planted": data.cointegrated_pair(2000, hedge_ratio=1.5, seed=0),
    "no edge": pd.DataFrame({"A": data.random_walk(2000, start=150, seed=11).to_numpy(),
                             "B": data.random_walk(2000, seed=12).to_numpy()}),
}
gap_rows = {}
for name, prices in datasets.items():
    everything = validation.grid_search(pair_strategy, grid, prices, cost_bps=1, warmup=200)
    train_prices, test_prices = validation.train_test_split_time(prices, train_frac=0.5)
    split = validation.grid_search(pair_strategy, grid, train_prices, test_prices, cost_bps=1, warmup=200)
    gap_rows[name] = {
        "combinations": len(split["results"]),
        "in-sample Sharpe (all data)": round(everything["train_metrics"]["sharpe"], 2),
        "train Sharpe (first half)": round(split["train_metrics"]["sharpe"], 2),
        "test Sharpe (second half)": round(split["test_metrics"]["sharpe"], 2),
        "params chosen on train": split["best_params"],
    }
pd.DataFrame(gap_rows).T
```

The two datasets: **planted** is lecture 06's cointegrated pair (a real edge); **no edge** is two independent random walks, so their spread is a random walk too and any positive Sharpe is luck.

**The library code.** The core of `validation.grid_search`:

```python
param_names = list(param_grid)
combinations = list(itertools.product(*param_grid.values()))
for combination in combinations:
    params = dict(zip(param_names, combination))
    train_pnl = _scored_pnl(strategy_fn, params, train_prices, warmup, cost_bps, max_position)
    train_metrics_per_combo.append(performance_metrics(train_pnl, periods_per_year))
best_position = int(np.argmax([metrics[metric] for metrics in train_metrics_per_combo]))
```

- `itertools.product(*param_grid.values())` builds the 48 tuples; `dict(zip(...))` turns each into keyword arguments like `{"window": 20, "entry": 1.0, "exit": 0.0}`.
- `_scored_pnl` runs the strategy, sets the positions of the warm-up rows to flat, backtests, and keeps the PnL from row `warmup` on.
- `np.argmax` picks the winner. Then, only if `test_prices` is given, the winner is run on train + test prices (so its rolling windows are full) and only the test rows are scored. The test prices play no part in the choice.

**How to read the output.**

- **No edge:** the best of 48 on the first half has a train Sharpe of 1.58; on the second half it's $-0.47$. The in-sample Sharpe on all the data, 0.79, is just as fake. A grid search alone would have traded two independent random walks.
- **Planted:** the test Sharpe (2.14) is higher than the train one (1.08). That's luck in the other direction, because the second half happened to have larger swings. One test number is one draw.
- Both pick window 100, entry 1.0, exit 0.0, so the choice of parameters on its own says nothing about whether an edge exists.

> ⚠️ **Touch the test set once, at the end, for the winner only.** If you look at test results and then go back and change something, the test set has become training data.

**When it breaks / common mistakes.**

- **A winner on the edge of the grid** (the biggest window tried), where the real optimum may be outside it.
- **A sharp peak.** One combination great and its neighbours bad is usually luck. Look for a plateau of good combinations.
- **Tuning without costs.** The winner becomes the setting that trades the most.

### Check your understanding (section 3)

1. A grid has 5 windows, 3 entries and 4 exits. How many tries is that?
2. Why does the grid search on the no-edge data still find a positive train Sharpe?
3. Why is the planted test Sharpe higher than its train Sharpe, and should that be trusted?

## 4. Walk-forward: rolling and expanding

**The problem.** One train/test split gives one test number, and section 3 showed one test number can be lucky either way. A live strategy is also re-tuned from time to time. **Walk-forward** does both: fit on the past, trade the next chunk, move forward, repeat, and stitch the test chunks into one long out-of-sample PnL.

**Prerequisites:** sections 2 and 3.

**Building it up.**

*Fold $k$.* With train length $L_{\text{tr}}$ (`train_len`) and test length $L_{\text{te}}$ (`test_len`), fold $k = 0, 1, 2, \dots$ has

$$
\text{train} = [\,a_k,\ b_k\,), \qquad \text{test} = [\,b_k,\ b_k + L_{\text{te}}\,), \qquad b_k = L_{\text{tr}} + k\,L_{\text{te}}
$$

where $[a, b)$ means rows $a, a+1, \dots, b-1$. Each fold moves forward by $L_{\text{te}}$, so the test chunks sit back to back and never overlap. Folds stop when the next test chunk would run past the last row.

*Rolling vs expanding.* The start of train $a_k$ is the only difference:

- **rolling**: $a_k = b_k - L_{\text{tr}}$, so train is always the last $L_{\text{tr}}$ rows and old data is forgotten;
- **expanding**: $a_k = 0$, so train always starts at row 0 and keeps growing.

Rolling adapts when the market changes; expanding uses more data when the relationship is stable.

*Each fold, in `walk_forward_backtest`:* it runs a grid search on the train rows only, runs the winner on history + test rows (the history fills the rolling windows; signals at row $t$ still use rows up to $t$ only), scores only the test rows starting flat, and keeps that PnL.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $k$ | fold number | which train/test split | 0 to 5 |
| $L_{\text{tr}}$ | train length | rows used to choose | 500 (pair), 600 (basket) |
| $L_{\text{te}}$ | test length | rows traded with the chosen parameters, and how often we refit | 250 (pair), 200 (basket) |
| $a_k$, $b_k$ | train start, test start | row numbers | see the printout |

### Worked example by hand

20 rows, $L_{\text{tr}} = 8$, $L_{\text{te}} = 4$. Fold 0: $b_0 = 8$, test rows 8 to 11. Fold 1: $b_1 = 12$, test 12 to 15. Fold 2: $b_2 = 16$, test 16 to 19. Fold 3 would need rows 20 to 23, past the end, so there are 3 folds. Rolling train: rows 0 to 7, 4 to 11, 8 to 15. Expanding train: rows 0 to 7, 0 to 11, 0 to 15.

```python
for expanding in (False, True):
    print("expanding" if expanding else "rolling")
    for fold_number, (train_rows, test_rows) in enumerate(validation.walk_forward_splits(20, train_len=8, test_len=4, expanding=expanding)):
        print(f"  fold {fold_number}: train {train_rows[0]}..{train_rows[-1]}   test {test_rows.tolist()}")
```

**The library code.** The loop in `validation.walk_forward_splits` is the formula for $a_k$ and $b_k$:

```python
while True:
    train_end = train_len + fold_number * test_len
    train_start = 0 if expanding else train_end - train_len
    test_start = train_end + embargo
    test_end = test_start + test_len
    if test_end > n_rows:
        break
    splits.append((np.arange(train_start, train_end), np.arange(test_start, test_end)))
    fold_number += 1
```

`train_end` is $b_k$ (exclusive, like Python ranges), `train_start` is $a_k$, and `embargo` is section 5 (0 here). The function returns row numbers for `.iloc`, not data.

**On the planted pair.** We run it with train 500, test 250, a 9-combination grid and 1 bp of cost:

```python
pair = datasets["planted"]
small_grid = {"window": [50, 100, 200], "entry": [1.5, 2.0, 2.5]}
walk_result = validation.walk_forward_backtest(
    pair_strategy, small_grid, pair, train_len=500, test_len=250, cost_bps=1, warmup=200)
walk_result["folds"].round(2)
```

```python
in_sample = validation.grid_search(pair_strategy, small_grid, pair, cost_bps=1, warmup=200)
print("in-sample Sharpe, all data:     ", round(in_sample["train_metrics"]["sharpe"], 2), in_sample["best_params"])
print("walk-forward out-of-sample:     ", round(walk_result["metrics"]["sharpe"], 2))

walk_result["pnl"].cumsum().plot(figsize=(10, 3.5), title="Stitched out-of-sample equity (walk-forward, 1 bp costs)")
for fold_start in walk_result["folds"]["test_start"]:
    plt.axvline(fold_start, color="grey", lw=0.5, ls=":")
```

**How to read the output.**

- The fold table: `train_metric` is the winner's Sharpe on its own train window (in-sample, so optimistic), and `test_metric` is what it did next (out-of-sample). The test Sharpes (0.71, $-0.35$, 1.45, 1.55, 1.54, 0.93) are below the train ones in 5 of 6 folds and include one losing fold.
- The chosen window stays at 50 or 100 every time. A real edge tends to pick similar parameters fold after fold; if the winner jumped from 50 to 200 and back, the "edge" would probably be noise.
- In-sample on all the data the best Sharpe is 1.41, while the stitched out-of-sample Sharpe is 0.93. That gap is the selection luck of section 1.
- The stitched curve (dotted lines are refits) is the closest thing to a believable track record that one dataset can give.

**When it breaks / common mistakes.**

- **Test chunks too short.** Each fold starts flat and drops its last position without paying to close it, so with very short test windows costs are understated.
- **Parameters that jump between folds.** Read it as noise, not as the market changing.

### Check your understanding (section 4)

1. 2,000 rows, train 600, test 200: how many folds?
2. In fold 3 of a rolling walk-forward with train 500 and test 250, which rows are train and which are test?
3. When would you prefer expanding to rolling?

## 5. The embargo

**The problem.** Some quantities used in fitting look several rows ahead. A machine-learning target like the 5-row forward return $y_t = p_{t+5} - p_t$ (lecture 08a) is computed from a price 5 rows later. For the last train rows, those future prices are inside the test window, so the fit has seen test prices.

**Prerequisites:** section 4.

**Building it up.** If the quantity at row $t$ uses rows up to $t + H$ (a **horizon** of $H$ rows), then a train row $t \le b_k - 1$ touches rows up to $b_k - 1 + H$. To keep those out of the test window, the test must start at $b_k + H$ or later. The rows skipped between train and test are the **embargo**:

$$
\text{test} = [\,b_k + e,\ b_k + e + L_{\text{te}}\,), \qquad e \ge H
$$

with $e$ the embargo in rows (`embargo`). For a strategy whose parameters are fit on PnL up to the last train row (our pair strategy) $H = 0$ and no embargo is needed, although a small one costs only a few unused rows per fold.

**Worked example by hand.** 20 rows, train 8, test 4, horizon $H = 5$. Fold 0's last train row is 7, whose target uses $p_{12}$. Without an embargo the test is rows 8 to 11, and $p_8$ to $p_{11}$ are all inside train targets (rows 3 to 6 use them). With $e = 5$ the test starts at $8 + 5 = 13$: rows 13 to 16, none touched by any train target.

```python
horizon = 5
for train_rows, test_rows in validation.walk_forward_splits(20, train_len=8, test_len=4, embargo=horizon):
    rows_seen_by_train_targets = set(range(train_rows[0], train_rows[-1] + horizon + 1))
    print(f"train {train_rows[0]}..{train_rows[-1]} (targets reach row {train_rows[-1] + horizon})   "
          f"test {test_rows.tolist()}   overlap: {sorted(rows_seen_by_train_targets & set(test_rows))}")
```

**How to read the output.** With `embargo=5` only one fold fits in 20 rows: its train targets reach row 12, the test starts at 13, and the overlap is empty. The cost of the embargo is 5 unused rows per fold (here it also cost the second fold, which would need 21 rows).

**Nearest related concept:** the warm-up of section 3. Both skip rows. The warm-up skips rows at the **start** of a window because a rolling signal isn't ready; the embargo skips rows **between** train and test because a forward-looking quantity would leak.

### Check your understanding (section 5)

1. The target is a 20-row forward return. What is the smallest safe embargo?
2. Why doesn't the pair strategy need an embargo?

## 6. The bootstrap from zero

**The problem.** The walk-forward Sharpe of 0.93 is one number from one history of 1,500 rows. To know whether it's distinguishable from 0, we need its spread across histories we didn't get. The formula $\sqrt{N/n}$ of section 1 assumes independent rows; strategy PnL isn't independent (a mean-reversion trade makes money several rows in a row). The **bootstrap** estimates the spread from the data itself.

**Prerequisites:** section 1; lecture 04 (AR(1)).

**Building it up.**

*Step 1: resampling.* Take the $n$ observed values. Draw $n$ of them **with replacement** (each draw picks any of the $n$ rows, and a row can be picked more than once). That's one **bootstrap sample**, and we compute the statistic (mean, Sharpe) on it. Repeating this $B$ times (here 1,000 to 2,000) gives $B$ results, whose spread estimates how much the statistic would vary across new samples. The idea is that the observed rows are our best picture of the distribution they came from, so drawing from them imitates drawing new data. Drawing single rows independently is the **i.i.d. bootstrap** (i.i.d. = independent and identically distributed).

*Step 2: why the i.i.d. bootstrap fails on autocorrelated data.* For a series with autocorrelation $\rho_k$ at lag $k$ (the correlation between $x_t$ and $x_{t+k}$), the variance of the mean is

$$
\text{Var}(\bar{x}) = \frac{1}{n^2}\sum_{t=1}^{n}\sum_{u=1}^{n}\text{Cov}(x_t, x_u) = \frac{\sigma^2}{n}\Big[1 + 2\sum_{k=1}^{n-1}\Big(1 - \frac{k}{n}\Big)\rho_k\Big]
$$

The first equality is the variance of a sum (every pair of rows contributes its covariance) divided by $n^2$. The second groups the pairs by their distance $k = |t - u|$: there are $n$ pairs at distance 0 (each contributing $\sigma^2$) and $2(n - k)$ at distance $k$ (each contributing $\rho_k \sigma^2$). For an AR(1) with persistence $\phi$, $\rho_k = \phi^k$, and for large $n$ the bracket becomes $1 + 2\phi/(1-\phi) = (1+\phi)/(1-\phi)$. With $\phi = 0.5$ that's 3: the true standard deviation of the mean is $\sqrt{3} = 1.73$ times $\sigma/\sqrt{n}$. Resampling single rows scrambles the order, so every $\rho_k$ in the bootstrap samples is 0, and the i.i.d. bootstrap reports $\sigma/\sqrt{n}$, too small by that factor.

*Step 3: the block bootstrap.* Resample **blocks** of $b$ consecutive rows instead. Inside each block the original order, and so the autocorrelation up to lag $b - 1$, is kept; only the joins between blocks are scrambled. The **moving block bootstrap** picks each block's start at random from rows $0$ to $n - b$, glues blocks end to end, and cuts the result to $n$ rows.

*Step 4: the block length.* If the blocks are too short they lose the autocorrelation and the error of step 2 comes back, and the **bias** of the variance estimate shrinks roughly like $C_1/b$. If they are too long there are only about $n/b$ blocks, so few different samples, and the **variance** of the estimate grows roughly like $C_2\,b/n$. The mean squared error is about $C_1^2/b^2 + C_2\,b/n$ (bias squared plus variance). Setting its derivative in $b$ to 0:

$$
-\frac{2C_1^2}{b^3} + \frac{C_2}{n} = 0 \quad\Longrightarrow\quad b^3 = \frac{2C_1^2}{C_2}\,n \quad\Longrightarrow\quad b \propto n^{1/3}
$$

The first step differentiates each term ($1/b^2$ gives $-2/b^3$, $b$ gives 1); the second multiplies by $b^3 n / C_2$; the third takes the cube root. $C_1$ and $C_2$ depend on how strong the autocorrelation is, which the **Politis-White** method estimates; without it the usual default is $b = n^{1/3}$: 10 for 1,000 rows, 11 for 1,500. `backtest.choose_block_length` uses Politis-White if the `arch` package is installed, otherwise $n^{1/3}$ (this environment doesn't have `arch`, so the notebook uses $n^{1/3}$).

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $B$ | bootstrap samples | how many resamples | 1,000 to 2,000 |
| $\rho_k$ | autocorrelation at lag $k$ | correlation of $x_t$ and $x_{t+k}$ | $0.5^k$ (AR(1) demo) |
| $\phi$ | AR(1) persistence | lecture 04 | 0.5 |
| $b$ | block length | rows per block | 10 or 11 |

**Nearest related concept:** the standard error $s/\sqrt{n}$ of a mean. The i.i.d. bootstrap of the mean reproduces it (it's what step 2's formula gives with every $\rho_k = 0$). The difference: the bootstrap works for any statistic (a Sharpe, a drawdown) where no formula is at hand, and the block version handles autocorrelation, which $s/\sqrt{n}$ ignores.

### Worked example by hand

*i.i.d.* Data $x = 2, -1, 3, 0, 1$ (rows 0 to 4), mean 1. Drawing rows $0, 0, 3, 4, 2$ gives $2, 2, 0, 1, 3$, mean 1.6. Drawing rows $1, 4, 4, 2, 1$ gives $-1, 1, 1, 3, -1$, mean 0.6.

*Blocks.* Data $1, 2, 3, 4, 5, 6$ (rows 0 to 5), $b = 2$, so 3 blocks with starts between 0 and $6 - 2 = 4$. Starts $4, 0, 2$ give blocks (rows 4, 5), (0, 1), (2, 3), glued: $5, 6, 1, 2, 3, 4$. Neighbours inside a block stay neighbours.

```python
small_data = np.array([2.0, -1.0, 3.0, 0.0, 1.0])
for picked_rows in ([0, 0, 3, 4, 2], [1, 4, 4, 2, 1]):
    print("rows", picked_rows, "->", small_data[picked_rows], "mean", small_data[picked_rows].mean())

six_rows = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
block_length = 2
starts = np.array([[4, 0, 2]])                              # one sample, three blocks
row_numbers = starts[:, :, None] + np.arange(block_length)  # the same line as in backtest.block_bootstrap
row_numbers = row_numbers.reshape(1, -1)[:, :len(six_rows)]
print("block rows:", row_numbers.tolist(), "-> values", six_rows[row_numbers].tolist())
print("library, 3 random block resamples:\n", backtest.block_bootstrap(six_rows, block_length=2, n_samples=3, seed=0))
```

**The library code.** The body of `backtest.block_bootstrap` after its checks:

```python
n_blocks = int(np.ceil(n_rows / block_length))
starts = random_generator.integers(0, n_rows - block_length + 1, size=(n_samples, n_blocks))
row_numbers = starts[:, :, None] + np.arange(block_length)
row_numbers = row_numbers.reshape(n_samples, -1)[:, :n_rows]
return values[row_numbers]
```

- `n_blocks` is enough blocks to cover $n$ rows; the last one may be cut.
- `integers(0, n_rows - block_length + 1, ...)` draws starts from 0 to $n - b$ (the upper bound is exclusive), so no block runs off the end.
- `starts[:, :, None] + np.arange(block_length)` turns every start $s$ into $s, s+1, \dots, s+b-1$ by **broadcasting** (numpy adds a column of starts to a row of offsets and gets a full table).
- `reshape(n_samples, -1)` glues each sample's blocks end to end; `[:, :n_rows]` cuts to $n$.
- `values[row_numbers]` picks the rows. For a DataFrame each picked row brings all its columns, so every asset gets the same blocks. `block_length=1` is the i.i.d. bootstrap.

**The planted test: an AR(1) with $\phi = 0.5$.** We know the answer: the standard deviation of the mean of 1,000 rows should be about $\sqrt{3}$ times what the i.i.d. bootstrap says. We check it against 500 independent simulations of the same process.

```python
# OU with half-life 1 row: persistence phi = 0.5 ** (1 / 1) = 0.5, so each row keeps half of the previous one.
autocorrelated = data.ou_process(1000, half_life=1.0, vol=1.0, seed=4) + 0.1
print("lag-1 autocorrelation:", round(np.corrcoef(autocorrelated[1:], autocorrelated[:-1])[0, 1], 3))

iid_spread = backtest.block_bootstrap(autocorrelated, block_length=1, n_samples=2000, seed=0).mean(axis=1).std()
block_spread = backtest.block_bootstrap(autocorrelated, block_length=10, n_samples=2000, seed=0).mean(axis=1).std()
true_spread = np.std([data.ou_process(1000, half_life=1.0, seed=seed).mean() for seed in range(100, 600)])
formula_iid = autocorrelated.std() / np.sqrt(1000)
print(f"std of the mean: i.i.d. bootstrap {iid_spread:.4f} (formula s/sqrt(n) = {formula_iid:.4f}), "
      f"blocks of 10 {block_spread:.4f}, 500 fresh simulations {true_spread:.4f}, "
      f"theory sqrt(3) * s/sqrt(n) = {formula_iid * np.sqrt(3):.4f}")
print("choose_block_length for 1,000 rows:", backtest.choose_block_length(autocorrelated))
```

**How to read the output.** The lag-1 autocorrelation is 0.48, close to the planted 0.5. The i.i.d. bootstrap gives 0.0376, the same as $s/\sqrt{n}$ (0.0366). The truth from fresh simulations is 0.0615, and the theory gives 0.0634. Blocks of 10 give 0.0563: much closer, still a little low, because blocks of 10 cut the (small) correlations beyond lag 9 at every join. `choose_block_length` picks 10 $= 1000^{1/3}$.

**When it breaks / common mistakes.**

- **Bootstrapping price levels.** Gluing level chunks creates jumps at every join, so resample changes or PnL instead.
- **Thinking the bootstrap creates new information.** It only reshuffles what's in the sample. If the sample was one calm period, every resample is calm.
- **Too few rows.** With under about 30 rows, any block length is a guess.

### Check your understanding (section 6)

1. For an AR(1) with $\phi = 0.8$, by what factor does the i.i.d. bootstrap understate the standard deviation of the mean?
2. In the 6-row example, what sample do the starts $2, 2, 0$ give?
3. Why does the best block length grow with $n$, but slower than $n$?

## 7. A bootstrap confidence interval for the Sharpe

**The problem.** Section 6 gave a way to measure spread. We now turn it into the question that matters: is the walk-forward Sharpe of 0.93 distinguishable from 0?

**Prerequisites:** section 6.

**The method.** Block-bootstrap the PnL $B$ times, compute the annualised Sharpe $\hat{S}^{(j)}$ on each sample $j = 1, \dots, B$, and take the **percentile interval**: for 95% confidence, the 2.5% and 97.5% quantiles of the $\hat{S}^{(j)}$ (sort them and cut 2.5% off each end). If the interval includes 0, "no edge" can't be ruled out. `prob_positive` is the share of $\hat{S}^{(j)}$ above 0.

**Worked example by hand.** With $B = 1000$ sorted Sharpes, the 2.5% quantile is near the 25th smallest and the 97.5% quantile near the 25th largest; the 950 in between make the 95% interval.

**The library code.** `backtest.bootstrap_sharpe_ci`:

```python
pnl_samples = block_bootstrap(pnl, block_length, n_samples, seed)
sharpe_samples = _annualised_sharpe_of_samples(pnl_samples, periods_per_year)
tail = (1 - confidence) / 2
ci_low, ci_high = np.quantile(sharpe_samples, tail), np.quantile(sharpe_samples, 1 - tail)
```

`_annualised_sharpe_of_samples` computes mean over standard deviation times $\sqrt{N}$ for each row of `pnl_samples` at once (the same convention as `performance_metrics`). The block length defaults to `choose_block_length(pnl)`.

**Nearest related concept:** the Bonferroni correction of section 1. A single 95% interval is valid for one strategy chosen in advance; after choosing among $k$ strategies, use `confidence` $= 1 - 0.05/k$.

```python
interval = backtest.bootstrap_sharpe_ci(walk_result["pnl"], n_samples=1000, confidence=0.95)
print("walk-forward pair strategy:", {key: round(value, 3) for key, value in interval.items()})

random_walk_prices = data.random_walk(1500, seed=5)
random_generator = np.random.default_rng(5)
coin_flip_positions = pd.Series(random_generator.choice([-1.0, 1.0], size=1500), index=random_walk_prices.index)
coin_flip_pnl = backtest.run_backtest(random_walk_prices, coin_flip_positions)["pnl"]
print("coin flips:                ", {key: round(value, 3) for key, value in backtest.bootstrap_sharpe_ci(coin_flip_pnl).items()})
```

**How to read the output.**

- **Walk-forward pair:** Sharpe 0.93, 95% interval 0.19 to 1.61, 99.3% of resamples positive, blocks of 11 ($1500^{1/3} \approx 11.4$). The interval is wide (the Sharpe could plausibly be 0.2 or 1.6) but it stays above 0, so on this data the edge is probably real, which is right: it was planted.
- **Coin flips:** Sharpe 0.10, interval $-0.68$ to 0.80, 60% positive. The interval straddles 0, so it correctly says this can't be told apart from nothing.
- The widths, 1.42 and 1.49, are close to $2 \times 1.96 \times \sqrt{252/1500} = 1.61$, the no-autocorrelation formula of section 1.

**When it breaks / common mistakes.**

- **Reading the interval after 100 tries as if it were one.** Correct for the number of tries.
- **Calm samples.** The interval describes luck within this kind of market, not the risk that the market changes.

### Check your understanding (section 7)

1. With $B = 2000$, roughly which sorted Sharpes bound a 90% interval?
2. An interval of $-0.1$ to 2.3 with `prob_positive` 0.96: edge or not?

## 8. The paired bootstrap

**The problem.** Window 100 has a Sharpe of 1.15 on the planted pair and window 50 has 1.05. Is window 100 better? Each Sharpe has an interval about 1.4 wide, so the two separate intervals overlap almost entirely, but that comparison throws away the fact that both strategies trade the same rows.

**Prerequisites:** sections 6 and 7; covariance.

**Building it up.** Let $A_t$ and $B_t$ be the PnL of the two strategies on row $t$. The question is about the mean difference $\bar{d} = \bar{A} - \bar{B}$, with

$$
\text{Var}(A_t - B_t) = \text{Var}(A_t) + \text{Var}(B_t) - 2\,\text{Cov}(A_t, B_t)
$$

(the variance rule of lecture 05, with $-B$ in place of $B$, so the covariance term changes sign). Two settings of the same strategy are positively correlated, so the covariance term removes a large part of the variance that the difference would have if the two were independent. Comparing two separate intervals ignores that term. The **paired bootstrap** resamples the **same blocks of rows** for both strategies and computes $\bar{d}$ on each resample, so the shared ups and downs cancel and only the real difference is left. `prob_a_beats_b` is the share of resamples with $\bar{d} > 0$; it's not a p-value, and something like 0.97 or more is decent evidence.

**The library code.** The core of `backtest.paired_bootstrap`:

```python
both_pnls = pd.DataFrame({"strategy_a": pnl_a, "strategy_b": pnl_b}, dtype=float)
resampled_pnls = block_bootstrap(both_pnls, block_length, n_samples, seed)
mean_differences = resampled_pnls[:, :, 0].mean(axis=1) - resampled_pnls[:, :, 1].mean(axis=1)
```

One call on a two-column DataFrame gives the same rows to A and B (shape: samples, rows, 2). The block length defaults to `choose_block_length` of $A - B$.

```python
pnl_window_100 = backtest.run_backtest(pair, pair_strategy(pair, window=100), cost_bps=1)["pnl"].iloc[200:]
pnl_window_50 = backtest.run_backtest(pair, pair_strategy(pair, window=50), cost_bps=1)["pnl"].iloc[200:]
print("Sharpe, window 100:", round(backtest.performance_metrics(pnl_window_100)["sharpe"], 2))
print("Sharpe, window 50: ", round(backtest.performance_metrics(pnl_window_50)["sharpe"], 2))
print(f"correlation of their PnL: {pnl_window_100.corr(pnl_window_50):.2f}   std of A: {pnl_window_100.std():.3f}, "
      f"of B: {pnl_window_50.std():.3f}, of A - B: {(pnl_window_100 - pnl_window_50).std():.3f}")
{key: round(value, 4) for key, value in backtest.paired_bootstrap(pnl_window_100, pnl_window_50).items()}
```

**How to read the output.** The two PnLs have correlation 0.64. Their standard deviations are 0.564 and 0.598; if they were independent, $A - B$ would have variance $0.564^2 + 0.598^2 = 0.676$, but the covariance term brings it down to $0.493^2 = 0.243$, 64% less. That's the noise the paired bootstrap removes and two separate intervals keep. Even so, `prob_a_beats_b` is 0.53, a coin flip, and the interval for the mean difference per row ($-0.020$ to 0.023) comfortably includes 0. Window 100 isn't better, because they're the same strategy with slightly different noise. Pick the simpler or more stable one, not the one with the higher number.

**Nearest related concept:** the hedged basket of lecture 05, section 6. There, subtracting the components' moves cancelled the shared market variance and left the premium; here, pairing the resamples cancels the shared market variance and leaves the difference between strategies. Both use the same variance rule and the same cancellation.

### Check your understanding (section 8)

1. Two strategies have PnL standard deviations 1 and 1 and correlation 0.9. What is the standard deviation of $A - B$?
2. Why would resampling A and B with different blocks lose the benefit?
3. `prob_a_beats_b` is 0.53. What should you conclude?

## 9. Monte Carlo on resampled prices

**The problem.** `bootstrap_sharpe_ci` reshuffles the PnL the strategy already made. It can't tell whether the strategy would also have worked on price paths that look like ours but differ in detail: the positions themselves were computed on the one real path. A **Monte Carlo backtest** builds new price paths and lets the strategy trade each one from scratch.

**Prerequisites:** sections 6 and 7.

**Building it up.** For each path: take the price changes $\Delta p_t = p_t - p_{t-1}$ of every asset; block-bootstrap them with the same blocks for all assets (so correlations between assets survive); rebuild prices as $\tilde{p}_t = p_0 + \sum_{s \le t} \Delta\tilde{p}_s$ from the real first price; run the strategy on $\tilde{p}$ and score it after the warm-up. If the real result sits far out in the right tail of the fake ones, the real path was probably lucky.

**What it destroys.** Every join between two blocks breaks the link between the assets' levels. For this lecture's simulated pair, whose planted hedge ratio is 1.5, the spread $A - 1.5B$ is a sum of changes too, and gluing blocks of its changes turns it into something that drifts instead of reverting. Short blocks mean many joins and a pair that's barely cointegrated any more.

```python
real_sharpe = backtest.performance_metrics(
    backtest.run_backtest(pair, pair_strategy(pair), cost_bps=1)["pnl"].iloc[200:])["sharpe"]

auto_blocks = backtest.monte_carlo_backtest(pair_strategy, pair, n_paths=100, warmup=200, cost_bps=1)
long_blocks = backtest.monte_carlo_backtest(pair_strategy, pair, n_paths=100, block_length=100, warmup=200, cost_bps=1)

plt.figure(figsize=(10, 3.5))
plt.hist(auto_blocks["sharpe"], bins=20, alpha=0.6, label="automatic block length")
plt.hist(long_blocks["sharpe"], bins=20, alpha=0.6, label="blocks of 100 rows")
plt.axvline(real_sharpe, color="k", lw=2, label=f"real path ({real_sharpe:.2f})")
plt.xlabel("Sharpe on a resampled path"); plt.legend(); plt.title("Monte Carlo: 100 resampled price paths");
print("share of paths with Sharpe > 0:          ", (auto_blocks["sharpe"] > 0).mean(), "(auto),",
      (long_blocks["sharpe"] > 0).mean(), "(blocks of 100)")
print("share of paths that did worse than real:", (auto_blocks["sharpe"] < real_sharpe).mean(), "(auto),",
      (long_blocks["sharpe"] < real_sharpe).mean(), "(blocks of 100)")
```

**The library code.** The loop of `backtest.monte_carlo_backtest`:

```python
price_changes = price_table.diff().iloc[1:]
resampled_changes = block_bootstrap(price_changes, block_length, n_paths, seed)
for path_number in range(n_paths):
    rebuilt = first_prices + np.cumsum(resampled_changes[path_number], axis=0)
    fake_prices = pd.DataFrame(np.vstack([first_prices, rebuilt]), index=..., columns=...)
    fake_positions = strategy_fn(fake_prices, **strategy_params)
    fake_result = run_backtest(fake_prices, fake_positions, cost_bps, max_position)
    path_metrics.append(performance_metrics(fake_result["pnl"].iloc[warmup:]))
```

`np.cumsum(..., axis=0)` adds up the changes down each column, which is $\sum_{s \le t}\Delta\tilde{p}_s$; `np.vstack` puts the real first price on top.

**How to read the output.**

- **Automatic blocks** ($n^{1/3}$ of the 1,999 price changes, 13 rows): the real Sharpe (1.15) beats every fake path, and only 67% of paths make money. Taken at face value that says the real path was lucky, but it's mostly the method, because the short blocks broke the cointegration, so the fake spreads drift.
- **Blocks of 100 rows:** far fewer joins, so the fake spreads still revert. Every path makes money, and the real path sits above 66% of them, a little above the middle.

> ⚠️ **For mean-reversion strategies, a Monte Carlo on resampled prices is pessimistic**, more so with short blocks. For momentum or single-asset strategies it's a fair test. Always ask what the resampling keeps and what it destroys.

### Check your understanding (section 9)

1. Why do the price changes, and not the prices, get resampled?
2. Why are short blocks worse for a pairs strategy than for a single-asset one?

## 10. Real data: walk-forward on the Prosperity basket

**The problem.** In lecture 06 the basket strategy looked good at zero cost with window 200, but that window was picked by looking at the result. Here walk-forward chooses it, fold by fold, with and without the 1 bp of cost.

**Prerequisites:** lecture 06, section 9; sections 4 and 7.

The data has 2,000 ticks, and train 600 with test 200 gives 7 folds and 1,400 test ticks. `periods_per_year=10_000` makes the Sharpe a daily Sharpe.

```python
book_path = data.SAMPLE_DIR / "prosperity_basket_day.csv"
basket_weights = {"PICNIC_BASKET1": 1.0, "CROISSANTS": -6.0, "JAMS": -3.0, "DJEMBES": -1.0}
mids = pd.DataFrame({product: orderbook.mid_price(data.load_order_book(book_path, product)) for product in basket_weights})


def basket_strategy(prices, window=200, entry=2.0, exit=0.5):
    # Same as lecture 06: trade the z-score of basket - (6 croissants + 3 jams + 1 djembe).
    premium = sum(weight * prices[product] for product, weight in basket_weights.items())
    premium_zscore = signals.zscore(premium, window)
    basket_units = pd.Series(np.nan, index=prices.index)
    basket_units[premium_zscore > entry] = -1.0       # premium too high: sell the basket, buy the parts
    basket_units[premium_zscore < -entry] = 1.0       # premium too low: buy the basket, sell the parts
    basket_units[premium_zscore.abs() < exit] = 0.0   # back near the average: close
    basket_units = basket_units.ffill().fillna(0.0)
    return pd.DataFrame({product: weight * basket_units for product, weight in basket_weights.items()})


basket_rows = {}
for cost in [0, 1]:
    basket_walk = validation.walk_forward_backtest(
        basket_strategy, {"window": [50, 100, 200], "entry": [1.5, 2.0]}, mids,
        train_len=600, test_len=200, cost_bps=cost, warmup=200, periods_per_year=10_000)
    basket_rows[f"{cost} bps"] = {**basket_walk["metrics"],
                                  **backtest.bootstrap_sharpe_ci(basket_walk["pnl"], periods_per_year=10_000)}
    if cost == 1:
        basket_folds = basket_walk["folds"]
pd.DataFrame(basket_rows).T[["total_pnl", "sharpe", "ci_low", "ci_high", "n_periods"]].round(2)
```

```python
basket_folds.round(2)
```

**How to read the output.** Walk-forward doesn't rescue the basket strategy.

- With 1 bp of cost every fold picks window 200 and entry 2.0, but `train_metric` is negative in **every** fold (between $-1.14$ and $-5.98$). The grid search picked the least bad option. A grid search always returns a winner, even when every option loses, so always look at the winner's train number too.
- Out of sample at 1 bp it loses 132.95 over 1,400 ticks, daily Sharpe $-3.62$, interval $-7.93$ to 0.36.
- At zero cost it makes 43.50 with a Sharpe of 1.28, but the interval ($-3.27$ to 5.52) is so wide that it can't be called an edge.

That matches lecture 05: on this sample the premium isn't convincingly mean-reverting (ADF $p \approx 0.72$), and nothing like creation and redemption pulls it back. "No evidence of a tradeable edge here" is the honest conclusion, and it's a good result to report.

## Common mistakes (all sections)

- **Shuffling time series.** `sklearn.model_selection.train_test_split` shuffles by default. Use `validation.train_test_split_time` (or `shuffle=False`).
- **Peeking at the test set and then tweaking.** Once you've changed something because of a test result, that test set is training data.
- **Reporting the grid-search winner's in-sample number.** It's the maximum of many noisy numbers. Report the out-of-sample one.
- **Fitting anything on the whole sample.** Hedge ratios, z-score means, scaling: if it's estimated on data that includes the test period, it leaks.
- **Forgetting the embargo** when a target or feature looks ahead.
- **The i.i.d. bootstrap on autocorrelated PnL.** It understates the uncertainty; use blocks.
- **Reading one confidence interval after 100 tries.** Correct for the number of tries.
- **Trusting a Monte Carlo without asking what it destroys.** Block joins break cointegration.

## Summary

- In-sample results mix edge with selection luck. The best of 100 coin flips on 500 rows had a Sharpe of 2.03 and then $-1.09$ on the next 500; with no edge $\text{sd}(\hat{S}) \approx \sqrt{N/n}$.
- Split by time. A shuffled split put test rows 1.07 rows from a training row and cut a random walk's "forecast" error from 15.72 to 0.81.
- Grid search tries $\prod_j m_j$ combinations on train only and runs the winner on test once. On two independent random walks it found a train Sharpe of 1.58 and a test Sharpe of $-0.47$.
- Walk-forward refits fold by fold (rolling or expanding) and stitches an out-of-sample PnL: 0.93 on the planted pair against 1.41 in-sample. The embargo skips at least the horizon $H$ between train and test.
- The i.i.d. bootstrap understates uncertainty by $\sqrt{(1+\phi)/(1-\phi)}$ on an AR(1); blocks of length about $n^{1/3}$ keep the autocorrelation.
- Bootstrap Sharpe interval for the planted pair: 0.19 to 1.61. The paired bootstrap finds window 100 vs 50 is a coin flip (0.53).
- Monte Carlo on resampled prices is pessimistic for pairs, because block joins break cointegration.
- On the Prosperity basket every walk-forward fold's train Sharpe is negative at 1 bp, and the out-of-sample result is a loss of 132.95.

## Answers

**Section 1.** (1) $\sqrt{252/2000} = 0.35$. (2) Each coin-flip strategy's PnL on the two halves comes from independent coin flips and independent price moves, so a lucky first half says nothing about the second. (3) $1 - 0.05/20 = 0.9975$.

**Section 2.** (1) Rows 700 to 999. (2) Each test row has a training row next to it in time, and a random walk barely moves in one row, so the neighbour's price is almost the answer. (3) No: if rows are truly independent, a row's neighbours carry no information about it, so shuffling leaks nothing.

**Section 3.** (1) $5 \times 3 \times 4 = 60$. (2) It picks the maximum of 48 noisy Sharpes, and the maximum of 48 draws around 0 is well above 0. (3) The second half happened to have bigger swings of the spread; it's one draw, so no, it's luck in the good direction.

**Section 4.** (1) Test starts at 600, 800, ..., 1800: $(2000 - 600)/200 = 7$ folds. (2) $b_3 = 500 + 3 \times 250 = 1250$: train rows 750 to 1249, test rows 1250 to 1499. (3) When the relationship is stable and data is short, so more history helps more than forgetting old data.

**Section 5.** (1) 20 rows. (2) Its parameters are chosen from PnL booked up to the last train row, which uses no price after that row.

**Section 6.** (1) $\sqrt{(1 + 0.8)/(1 - 0.8)} = \sqrt{9} = 3$. (2) Rows (2, 3), (2, 3), (0, 1): values $3, 4, 3, 4, 1, 2$. (3) Longer data can afford longer blocks (less bias) while still having many blocks; the MSE trade-off gives $b \propto n^{1/3}$.

**Section 7.** (1) The 100th smallest and the 100th largest (5% in each tail). (2) Not established: the 95% interval includes 0, even if most resamples are positive.

**Section 8.** (1) $\sqrt{1 + 1 - 2 \times 0.9} = \sqrt{0.2} = 0.45$. (2) The shared ups and downs would no longer be on the same rows, so they wouldn't cancel in $A - B$. (3) No evidence either is better.

**Section 9.** (1) Changes are roughly stationary; gluing chunks of price levels creates jumps at every join. (2) The pair's profit depends on the link between the two levels, which every join breaks; a single asset's strategy has no such link to lose.

Next: lecture 08a, Machine learning foundations and linear models.