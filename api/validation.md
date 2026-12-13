# `systematic.validation`

```python
"""Checking a strategy on data it has never seen.

If you pick your parameters (window, entry threshold...) on some data and then
report how well they did on THAT SAME data, the number is too good. You tried
lots of settings and kept the luckiest one, so part of what you're reporting is
luck that won't come back. This is called **overfitting** (or in-sample bias).

The fix is always the same idea: choose on one chunk of time (**train**), then
judge on a later chunk you didn't touch (**test**). This file has:

- `train_test_split_time`: one split, train first, test after.
- `walk_forward_splits`: many train/test splits marching forward in time.
- `grid_search`: try every parameter combination on train, report the winner on test.
- `walk_forward_backtest`: redo the grid search on every fold and glue the
  test results together into one honest out-of-sample PnL.

Time series are NEVER shuffled here. Shuffling would put tomorrow's rows in
the training set for yesterday's test rows.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from systematic.backtest import performance_metrics, run_backtest

# Metrics where bigger = better, so "pick the best" means "pick the max".
# max_drawdown is not here on purpose: for it, smaller is better.
MAXIMISABLE_METRICS = ("sharpe", "total_pnl", "mean_pnl", "hit_rate")


def train_test_split_time(data: pd.Series | pd.DataFrame, train_frac: float = 0.7):
    """Split a time series into an earlier train part and a later test part.

    Why you'd use it: you choose parameters on train and only look at test
    once, at the end, to see what the strategy does on data it never saw.

    Args:
        data: a Series or DataFrame indexed by time, oldest row first.
        train_frac: share of rows that go into train. 0.7 = first 70% train,
            last 30% test. Bigger = more data to fit on, but a shorter, noisier test.

    Returns:
        A tuple `(train, test)` of the same type as `data`. Every train row comes
        before every test row. Nothing is shuffled.

    Note: Changing this for your data:
        If your data has natural chunks (days in Prosperity), split on a chunk
        boundary instead, e.g. `data[data["day"] < 2]` vs `data[data["day"] == 2]`.

    Warning: When it breaks:
        One split = one test period. If that period happens to be calm or
        weird, your test number is luck too. Use `walk_forward_splits` for many.

    Examples:
        >>> train_prices, test_prices = train_test_split_time(prices, 0.7)
    """
    if not isinstance(data, (pd.Series, pd.DataFrame)):
        raise ValueError(f"data must be a pandas Series or DataFrame, got {type(data).__name__}")
    if not 0 < train_frac < 1:
        raise ValueError("train_frac must be between 0 and 1, e.g. 0.7")
    if len(data) < 2:
        raise ValueError("need at least 2 rows to split into train and test")
    # NO SHUFFLE. sklearn's train_test_split shuffles by default, and an old
    # notebook of ours used it on prices: the "test" rows were scattered between
    # training rows, so the model had seen the day before AND the day after every
    # test day. That's leaking future data, and the test score was fake.
    # Cutting at one row number keeps all of train strictly before all of test.
    n_train_rows = int(len(data) * train_frac)
    n_train_rows = min(max(n_train_rows, 1), len(data) - 1)  # at least 1 row on each side
    return data.iloc[:n_train_rows], data.iloc[n_train_rows:]


def walk_forward_splits(
    n_rows: int, train_len: int, test_len: int, embargo: int = 0, expanding: bool = False
) -> list[tuple[np.ndarray, np.ndarray]]:
    r"""Row numbers for a sequence of train/test splits that march forward in time.

    Why you'd use it: this is how you'd actually run a strategy live. Fit on
    the past, trade the next chunk, then refit including that chunk, trade the
    next one, and so on. You get many test periods instead of one.

    Fold $k$ looks like this (rolling window):

        [ ... train_len rows ... ][ embargo ][ test_len rows ]
                      -> slide everything forward by test_len for fold k+1

    The test chunks sit back to back and never overlap.

    Args:
        n_rows: total rows in your data, e.g. `len(prices)`.
        train_len: rows in each training window (in the first fold, if expanding).
        test_len: rows in each test window. Smaller = more refits, more folds.
        embargo: rows skipped between the end of train and the start of test.
            Why: if your signal or target uses several rows (a 5-day forward
            return, a 20-row rolling mean), rows right next to the boundary
            share information with each other. Skipping a few makes sure
            nothing from the test period sneaks into training. 0 is fine for a
            strategy whose parameters are fit on PnL up to the last train row.
        expanding: False = rolling (train is always the last `train_len` rows).
            True = expanding (train always starts at row 0 and keeps growing).

    Returns:
        A list of `(train_rows, test_rows)` tuples of integer numpy arrays.
        Use them with `.iloc`, e.g. `prices.iloc[train_rows]`.

    Note: Changing this for your data:
        Rolling forgets old data, which helps if the market changes. Expanding
        uses everything, which helps if the relationship is stable and data is short.

    Warning: When it breaks:
        Rows that don't fill a whole test window at the end are dropped. If
        `train_len + embargo + test_len > n_rows`, there are no folds at all and
        this raises.

    Examples:
        >>> for train_rows, test_rows in walk_forward_splits(len(prices), 250, 50):
        ...     train_prices = prices.iloc[train_rows]
    """
    for name, value in (("n_rows", n_rows), ("train_len", train_len), ("test_len", test_len), ("embargo", embargo)):
        # 20.5 rows makes no sense, and float row numbers would break .iloc later.
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
            raise ValueError(f"{name} must be a whole number, got {value!r}")
    if min(n_rows, train_len, test_len) < 1 or embargo < 0:
        raise ValueError("n_rows, train_len and test_len must be at least 1, and embargo can't be negative")
    if train_len + embargo + test_len > n_rows:
        raise ValueError(
            f"not even one fold fits: train_len + embargo + test_len = {train_len + embargo + test_len} "
            f"but there are only {n_rows} rows"
        )
    splits = []
    fold_number = 0
    while True:
        # Train always ends test_len further along than in the previous fold.
        train_end = train_len + fold_number * test_len
        train_start = 0 if expanding else train_end - train_len
        # Skip `embargo` rows, then test.
        test_start = train_end + embargo
        test_end = test_start + test_len
        if test_end > n_rows:
            break
        # np.arange(a, b) = a, a+1, ..., b-1. So train_end itself is NOT a train row.
        splits.append((np.arange(train_start, train_end), np.arange(test_start, test_end)))
        fold_number += 1
    return splits


def _check_param_grid(param_grid: dict, metric: str) -> None:
    """Complain clearly if the grid isn't a dict of non-empty lists, or the metric can't be maximised."""
    if not isinstance(param_grid, dict) or not param_grid:
        raise ValueError('param_grid must be a dict of lists, e.g. {"window": [20, 50], "entry": [1.5, 2.0]}')
    for name, values in param_grid.items():
        if isinstance(values, str) or not hasattr(values, "__len__") or len(values) == 0:
            raise ValueError(f"param_grid[{name!r}] must be a non-empty list of values to try")
    if metric not in MAXIMISABLE_METRICS:
        raise ValueError(f"metric must be one of {MAXIMISABLE_METRICS} (bigger = better), got {metric!r}")


def _scored_pnl(strategy_fn, params, prices, first_scored_row, cost_bps, max_position) -> pd.Series:
    """Run the strategy on all of `prices` but only keep PnL from `first_scored_row` on.

    The rows before `first_scored_row` are history: the strategy uses them to
    fill its rolling windows (a 50-row z-score needs 50 rows before it can say
    anything). We set the positions there to flat, so every trade the scored
    rows profit from is also paid for (costs) inside the scored rows.
    """
    positions = strategy_fn(prices, **params)
    # Flat before the scored part. .iloc[:k] = 0 on the whole frame is fine with copy-on-write
    # (it's one assignment on one object, not a chained one).
    positions = positions.copy()
    positions.iloc[:first_scored_row] = 0.0
    result = run_backtest(prices, positions, cost_bps, max_position)
    return result["pnl"].iloc[first_scored_row:]


def grid_search(
    strategy_fn,
    param_grid: dict,
    train_prices: pd.Series | pd.DataFrame,
    test_prices: pd.Series | pd.DataFrame | None = None,
    metric: str = "sharpe",
    cost_bps: float = 0.0,
    max_position: float | None = None,
    warmup: int = 0,
    periods_per_year: float = 252,
) -> dict:
    r"""Try every parameter combination on train, pick the best, then (optionally) check it on test.

    Why you'd use it: the honest way to tune. The winner is chosen using
    `train_prices` only, and `test_prices` is touched exactly once, for the winner.

    The Prosperity grid searcher this is based on picked the best parameters by
    profit on a day AND reported that same profit as the result. That number is
    the best of hundreds of tries on the same data, so it's mostly luck. Always
    report the test number.

    Args:
        strategy_fn: `strategy_fn(prices, **params) -> positions` (no NaNs).
        param_grid: dict of lists, e.g. `{"window": [20, 50], "entry": [1.5, 2.0]}`.
            Every combination is tried (here $2 \times 2 = 4$). The count multiplies
            fast, and the more you try, the luckier the best one gets.
        train_prices: prices to choose on.
        test_prices: later prices to report on, or None to skip. Must come
            right after `train_prices` in time.
        metric: what "best" means, one of `sharpe`, `total_pnl`, `mean_pnl`,
            `hit_rate`. Bigger is better for all of them.
        cost_bps: passed to `run_backtest`. Tune WITH costs or the winner will
            be the one that trades the most.
        max_position: passed to `run_backtest`.
        warmup: rows at the start of train that aren't scored (your longest
            rolling window), so slow combos aren't punished for their warm-up.
        periods_per_year: passed to `performance_metrics`.

    Returns:
        A dict with:
        `results`: DataFrame, one row per combination, its parameters and train
        metrics, best first.
        `best_params`: dict of the winning parameters.
        `train_metrics`: the winner's metrics on train.
        `test_metrics`: the winner's metrics on test (None if no test_prices).
        On test the strategy is fed train + test prices so its rolling windows
        are warm, but only test rows are scored.

    Note: Changing this for your data:
        Too many combinations? Use a coarse grid first, then a finer grid
        around the winner (on train only!).

    Warning: When it breaks:
        If the best combination sits on the edge of your grid (e.g. the
        biggest window you tried), the real optimum may be outside it. And a
        sharp peak (one combo great, its neighbours bad) is usually luck: you
        want a plateau of good combos.

    Examples:
        >>> search = grid_search(my_strategy, {"window": [20, 50, 100]}, train_prices, test_prices)
        >>> search["best_params"], search["test_metrics"]["sharpe"]
    """
    _check_param_grid(param_grid, metric)
    if not 0 <= warmup < len(train_prices) - 2:
        raise ValueError(f"warmup={warmup} leaves fewer than 2 train rows to score out of {len(train_prices)}")

    param_names = list(param_grid)
    # itertools.product gives every combination: product([20, 50], [1.5, 2]) -> (20, 1.5), (20, 2), (50, 1.5), (50, 2).
    combinations = list(itertools.product(*param_grid.values()))
    train_metrics_per_combo = []
    for combination in combinations:
        params = dict(zip(param_names, combination))
        # Only train_prices goes in here. The test data doesn't exist as far as this loop knows.
        train_pnl = _scored_pnl(strategy_fn, params, train_prices, warmup, cost_bps, max_position)
        train_metrics_per_combo.append(performance_metrics(train_pnl, periods_per_year))

    # Position (in grid order) of the best combination. np.argmax picks the first one if there's a tie.
    best_position = int(np.argmax([metrics[metric] for metrics in train_metrics_per_combo]))
    best_params = dict(zip(param_names, combinations[best_position]))
    train_metrics = train_metrics_per_combo[best_position]

    # The results table: one row per combination, its parameters next to its train metrics, best first.
    results = pd.concat(
        [pd.DataFrame(combinations, columns=param_names), pd.DataFrame(train_metrics_per_combo)], axis=1
    )
    results = results.sort_values(metric, ascending=False, kind="stable").reset_index(drop=True)

    test_metrics = None
    if test_prices is not None:
        # Glue train in front of test so the rolling windows are warm on the first test row,
        # but only score the test rows. Signals at row t still only use rows <= t.
        history_and_test = pd.concat([train_prices, test_prices])
        if not history_and_test.index.is_unique:
            raise ValueError("train_prices and test_prices share index labels: test must come after train")
        test_pnl = _scored_pnl(strategy_fn, best_params, history_and_test, len(train_prices), cost_bps, max_position)
        test_metrics = performance_metrics(test_pnl, periods_per_year)

    return {
        "results": results,
        "best_params": best_params,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }


def walk_forward_backtest(
    strategy_fn,
    param_grid: dict,
    prices: pd.Series | pd.DataFrame,
    train_len: int,
    test_len: int,
    embargo: int = 0,
    expanding: bool = False,
    metric: str = "sharpe",
    cost_bps: float = 0.0,
    max_position: float | None = None,
    warmup: int | None = None,
    periods_per_year: float = 252,
) -> dict:
    """Refit the parameters on every training window, trade the next test window, repeat.

    Why you'd use it: it's the closest a backtest gets to how you'd really run
    the strategy. Every test row is traded with parameters chosen ONLY from
    data before it. Glue the test windows together and you get one long
    out-of-sample PnL series you can actually believe (more or less).

    Each fold:

    1. `grid_search` on the train rows only, which picks `best_params`.
    2. Run the strategy with `best_params` on history + test rows. The
       strategy needs history before the first test row to fill its rolling
       windows (a 50-row z-score is NaN for 49 rows). So we feed it the train
       window, the embargo rows and the test window, but SCORE only the test
       rows, starting flat. Signals still only use past rows, so feeding the
       history doesn't leak anything: it's what you'd have had on your screen.
    3. Keep the test-row PnL. Next fold.

    Args:
        strategy_fn: `strategy_fn(prices, **params) -> positions` (no NaNs).
        param_grid: dict of lists of parameter values to try each fold.
        prices: Series or DataFrame of prices, no NaNs, oldest first.
        train_len: rows per training window.
        test_len: rows per test window. Also how often you refit.
        embargo: rows skipped between train and test (see `walk_forward_splits`).
        expanding: True = train from row 0 each time; False = rolling window.
        metric: what the grid search maximises (see `grid_search`).
        cost_bps: passed to `run_backtest`.
        max_position: passed to `run_backtest`.
        warmup: rows of each train window not scored in the grid search, AND
            how much history to feed before each test window. `None` = no
            warm-up skip in train, and feed the whole train window as history.
        periods_per_year: passed to `performance_metrics`.

    Returns:
        A dict with:
        `pnl`: the stitched out-of-sample PnL Series (test rows only, in order).
        `folds`: DataFrame, one row per fold: `fold`, `train_start`,
        `train_end`, `test_start`, `test_end` (index labels, ends inclusive),
        one column per parameter (the chosen values), `train_metric`,
        `test_metric`.
        `metrics`: `performance_metrics` of the stitched PnL.

    Note: Changing this for your data:
        Make `test_len` match how often you'd really re-tune (e.g. 20 trading
        days = monthly). For tick data, use one day as the test window.

    Warning: When it breaks:
        Each fold starts flat and the last position of each test window is
        dropped without paying to close it, so with very short test windows
        the stitched PnL slightly understates costs. And if the chosen
        parameters jump around a lot from fold to fold, the "edge" is probably
        noise: a real one picks similar parameters every time.

    Examples:
        >>> walk = walk_forward_backtest(my_strategy, {"window": [20, 50]}, prices, 500, 100)
        >>> walk["pnl"].cumsum().plot(); walk["folds"]
    """
    _check_param_grid(param_grid, metric)
    if not isinstance(prices, (pd.Series, pd.DataFrame)):
        raise ValueError("prices must be a pandas Series or DataFrame")
    if prices.isna().to_numpy().any():
        raise ValueError("prices has NaNs: fill or drop them first (see data.load_price_panel)")
    train_warmup = 0 if warmup is None else warmup

    fold_rows = []
    test_pnl_pieces = []
    for fold_number, (train_rows, test_rows) in enumerate(
        walk_forward_splits(len(prices), train_len, test_len, embargo, expanding)
    ):
        train_prices = prices.iloc[train_rows]
        # Step 1: choose parameters using the train rows and nothing else.
        search = grid_search(
            strategy_fn, param_grid, train_prices, metric=metric, cost_bps=cost_bps,
            max_position=max_position, warmup=train_warmup, periods_per_year=periods_per_year,
        )
        best_params = search["best_params"]

        # Step 2: history to feed before the test rows. Whole train window by default,
        # or only the last `warmup` rows if you said how much the strategy needs.
        test_start, test_end = test_rows[0], test_rows[-1] + 1
        history_start = train_rows[0] if warmup is None else max(0, test_start - warmup)
        history_and_test = prices.iloc[history_start:test_end]
        n_history_rows = test_start - history_start
        test_pnl = _scored_pnl(strategy_fn, best_params, history_and_test, n_history_rows, cost_bps, max_position)

        # Step 3: keep the test PnL and write down what happened in this fold.
        test_pnl_pieces.append(test_pnl)
        fold_rows.append({
            "fold": fold_number,
            "train_start": prices.index[train_rows[0]],
            "train_end": prices.index[train_rows[-1]],
            "test_start": prices.index[test_rows[0]],
            "test_end": prices.index[test_rows[-1]],
            **best_params,
            "train_metric": search["train_metrics"][metric],
            "test_metric": performance_metrics(test_pnl, periods_per_year)[metric],
        })

    stitched_pnl = pd.concat(test_pnl_pieces)
    return {
        "pnl": stitched_pnl,
        "folds": pd.DataFrame(fold_rows),
        "metrics": performance_metrics(stitched_pnl, periods_per_year),
    }
```
