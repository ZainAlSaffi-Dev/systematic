"""Known-answer checks for validation.py: splits never leak, and the grid search never peeks at test."""

import numpy as np
import pandas as pd
import pytest

from systematic import backtest, data, validation


def follow_direction(prices, direction=1.0):
    """Hold `direction` units all the time. On an uptrend, +1 is obviously the best choice."""
    return pd.Series(direction, index=prices.index)


def moving_average_strategy(prices, window=20):
    """Long when the price is above its moving average, short when below."""
    return np.sign(prices - prices.rolling(window).mean()).fillna(0.0)


def test_time_split_never_shuffles():
    prices = data.random_walk(100)
    train, test = validation.train_test_split_time(prices, 0.7)
    assert len(train) == 70 and len(test) == 30
    assert train.index.max() < test.index.min()


@pytest.mark.parametrize("expanding", [False, True])
def test_walk_forward_splits_train_before_test_with_embargo_and_no_overlap(expanding):
    splits = validation.walk_forward_splits(200, train_len=50, test_len=30, embargo=5, expanding=expanding)
    assert len(splits) == 4   # test windows start at 55, 85, 115, 145; the next one would end past 200
    all_test_rows = np.concatenate([test_rows for _, test_rows in splits])
    assert len(all_test_rows) == len(set(all_test_rows))   # no row is tested twice
    for train_rows, test_rows in splits:
        assert train_rows.max() + 5 < test_rows.min()       # embargo of 5 rows is respected
        assert len(test_rows) == 30
        assert train_rows[0] == 0 if expanding else len(train_rows) == 50


def test_walk_forward_splits_raises_when_nothing_fits():
    with pytest.raises(ValueError, match="not even one fold"):
        validation.walk_forward_splits(50, train_len=40, test_len=20)


def test_grid_search_finds_the_planted_best():
    uptrend = pd.Series(np.linspace(100, 200, 300))
    search = validation.grid_search(follow_direction, {"direction": [-1.0, 0.5, 1.0]}, uptrend, metric="total_pnl")
    assert search["best_params"] == {"direction": 1.0}
    assert list(search["results"]["direction"]) == [1.0, 0.5, -1.0]   # best first


def test_grid_search_never_sees_test_data():
    prices = data.random_walk(600, seed=8)
    train, test = validation.train_test_split_time(prices, 0.5)
    grid = {"window": [5, 10, 20, 50]}
    honest = validation.grid_search(moving_average_strategy, grid, train, test)
    # Same index, completely different (NaN-free) prices for the test part.
    garbage = pd.Series(np.random.default_rng(0).uniform(1, 1000, len(test)), index=test.index)
    corrupted = validation.grid_search(moving_average_strategy, grid, train, garbage)
    assert honest["best_params"] == corrupted["best_params"]
    pd.testing.assert_frame_equal(honest["results"], corrupted["results"])
    assert honest["test_metrics"] != corrupted["test_metrics"]   # test was used, just not for choosing


def test_walk_forward_chooses_params_from_train_rows_only():
    prices = data.random_walk(800, seed=9)
    grid = {"window": [5, 10, 20, 50]}
    walk = validation.walk_forward_backtest(moving_average_strategy, grid, prices, train_len=300, test_len=100, embargo=10)
    splits = validation.walk_forward_splits(len(prices), 300, 100, embargo=10)
    assert len(walk["folds"]) == len(splits)
    for (train_rows, _), (_, fold) in zip(splits, walk["folds"].iterrows()):
        on_train_alone = validation.grid_search(moving_average_strategy, grid, prices.iloc[train_rows])
        assert fold["window"] == on_train_alone["best_params"]["window"]
    # The stitched PnL covers exactly the test rows, in order.
    expected_rows = np.concatenate([test_rows for _, test_rows in splits])
    assert walk["pnl"].index.equals(prices.index[expected_rows])


def test_walk_forward_on_a_random_walk_finds_no_edge():
    prices = data.random_walk(1500, seed=10)
    walk = validation.walk_forward_backtest(moving_average_strategy, {"window": [5, 20, 50]}, prices, 300, 100)
    interval = backtest.bootstrap_sharpe_ci(walk["pnl"])
    assert interval["ci_low"] < 0 < interval["ci_high"]


def test_bad_inputs_raise_helpful_errors():
    prices = data.random_walk(200)
    with pytest.raises(ValueError, match="bigger = better"):
        validation.grid_search(moving_average_strategy, {"window": [5]}, prices, metric="max_drawdown")
    with pytest.raises(ValueError, match="non-empty list"):
        validation.grid_search(moving_average_strategy, {"window": []}, prices)
    with pytest.raises(ValueError, match="NaNs"):
        validation.walk_forward_backtest(
            moving_average_strategy, {"window": [5]}, prices.where(prices.index != 50), 100, 50
        )
    with pytest.raises(ValueError, match="train_frac"):
        validation.train_test_split_time(prices, 1.5)


def test_float_lengths_and_numpy_arrays_raise_clear_errors():
    # Bug found in review: train_len=20.5 used to give float "row numbers" that broke .iloc later.
    with pytest.raises(ValueError, match="whole number"):
        validation.walk_forward_splits(100, 20.5, 10)
    with pytest.raises(ValueError, match="pandas"):
        validation.train_test_split_time(np.arange(10.0))
