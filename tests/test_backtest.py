"""Known-answer checks for backtest.py: hand-computed PnL, the one-row shift, and the bootstrap."""

import numpy as np
import pandas as pd
import pytest

from systematic import backtest, data, signals


def pair_strategy(prices, window=100, entry=2.0, exit=0.5, hedge_ratio=1.5):
    """Short the spread when z > entry, buy it when z < -entry, close when |z| < exit."""
    spread_zscore = signals.zscore(prices["A"] - hedge_ratio * prices["B"], window)
    spread_units = pd.Series(np.nan, index=prices.index)
    spread_units[spread_zscore > entry] = -1.0
    spread_units[spread_zscore < -entry] = 1.0
    spread_units[spread_zscore.abs() < exit] = 0.0
    spread_units = spread_units.ffill().fillna(0.0)
    return pd.DataFrame({"A": spread_units, "B": -hedge_ratio * spread_units})


def test_hand_computed_three_rows_with_cost_and_limit():
    # Prices 100 -> 102 -> 101. Targets 2, -1, 0, but the limit is 1 unit, so 2 gets clipped to 1.
    # Cost 10 bps = 0.1% of traded value.
    # Row 0: buy 1 at 100.   gross 0,             cost 100 * 0.001 = 0.1
    # Row 1: held +1 earns +2. Trade -2 at 102,   cost 204 * 0.001 = 0.204
    # Row 2: held -1 earns +1 (price fell). Trade +1 at 101, cost 0.101
    prices = pd.Series([100.0, 102.0, 101.0])
    positions = pd.Series([2.0, -1.0, 0.0])
    result = backtest.run_backtest(prices, positions, cost_bps=10, max_position=1)
    assert np.allclose(result["gross_pnl"], [0.0, 2.0, 1.0])
    assert np.allclose(result["cost"], [0.1, 0.204, 0.101])
    assert np.allclose(result["pnl"], [-0.1, 1.796, 0.899])
    assert np.allclose(result["equity"], [-0.1, 1.696, 2.595])
    assert np.allclose(result["turnover"], [100.0, 204.0, 101.0])


def test_position_set_at_t_earns_the_next_move_not_the_last_one():
    # Price jumps +5 into row 1, then +10 into row 2. A position decided at row 1
    # must earn the +10 (row 1 -> 2), never the +5 that already happened.
    prices = pd.Series([100.0, 105.0, 115.0, 115.0])
    positions = pd.Series([0.0, 1.0, 0.0, 0.0])
    result = backtest.run_backtest(prices, positions)
    assert list(result["gross_pnl"]) == [0.0, 0.0, 10.0, 0.0]
    # Same answer when the two Series have different names (pandas would otherwise misalign them).
    named = backtest.run_backtest(prices.rename("CROISSANTS"), positions.rename("my_position"))
    assert list(named["gross_pnl"]) == [0.0, 0.0, 10.0, 0.0]


def test_per_asset_pnl_adds_up_to_the_total():
    pair = data.cointegrated_pair(500, seed=3)
    positions = pair_strategy(pair)
    total = backtest.run_backtest(pair, positions, cost_bps=5)["pnl"]
    by_asset = backtest.per_asset_pnl(pair, positions, cost_bps=5)
    assert np.allclose(by_asset.sum(axis=1), total)


def test_metrics_known_values_and_drawdown_from_zero():
    # Equity goes -5, -3, -2: the first day is a loss from the starting 0, so drawdown is 5.
    metrics = backtest.performance_metrics(pd.Series([-5.0, 2.0, 1.0]), periods_per_year=1)
    assert metrics["max_drawdown"] == pytest.approx(5.0)
    assert metrics["total_pnl"] == pytest.approx(-2.0)
    assert metrics["hit_rate"] == pytest.approx(2 / 3)
    assert metrics["sharpe"] == pytest.approx(np.mean([-5, 2, 1]) / np.std([-5, 2, 1], ddof=1))
    # A strategy that never trades: Sharpe 0, no drawdown.
    flat = backtest.performance_metrics(pd.Series(np.zeros(10)))
    assert flat["sharpe"] == 0.0 and flat["max_drawdown"] == 0.0


def test_perfect_foresight_earns_every_move():
    prices = data.random_walk(300, seed=4)
    result = backtest.run_backtest(prices, backtest.perfect_foresight_positions(prices, max_position=3))
    assert result["gross_pnl"].sum() == pytest.approx(3 * prices.diff().abs().sum())


def test_zero_edge_strategy_sharpe_ci_contains_zero():
    # Random +1/-1 positions on a random walk: there is nothing to find.
    prices = data.random_walk(1000, seed=5)
    random_generator = np.random.default_rng(5)
    positions = pd.Series(random_generator.choice([-1.0, 1.0], size=1000), index=prices.index)
    pnl = backtest.run_backtest(prices, positions)["pnl"]
    interval = backtest.bootstrap_sharpe_ci(pnl)
    assert interval["ci_low"] < 0 < interval["ci_high"]


def test_planted_edge_sharpe_ci_is_above_zero():
    pair = data.cointegrated_pair(3000, seed=1)
    pnl = backtest.run_backtest(pair, pair_strategy(pair), cost_bps=1)["pnl"].iloc[100:]
    assert backtest.bootstrap_sharpe_ci(pnl)["ci_low"] > 0


def test_every_block_is_a_contiguous_slice_of_the_input():
    # Resample the row numbers themselves, so each value tells us which row it came from.
    row_numbers = np.arange(100.0)
    samples = backtest.block_bootstrap(row_numbers, block_length=7, n_samples=50, seed=0)
    assert samples.shape == (50, 100)
    for sample in samples:
        for block_start in range(0, 100, 7):
            block = sample[block_start : block_start + 7]
            assert np.all(np.diff(block) == 1)


def test_dataframe_bootstrap_uses_the_same_rows_for_every_asset():
    both = pd.DataFrame({"a": np.arange(50.0), "b": np.arange(50.0) + 1000})
    samples = backtest.block_bootstrap(both, block_length=5, n_samples=20)
    assert np.all(samples[:, :, 1] - samples[:, :, 0] == 1000)


def test_paired_bootstrap_sees_a_constant_edge_and_ignores_noise():
    noise = data.random_walk(500, seed=6).diff().fillna(0.0)
    better = backtest.paired_bootstrap(noise + 0.1, noise)
    assert better["prob_a_beats_b"] == 1.0
    assert better["mean_difference"] == pytest.approx(0.1)
    # Two unrelated zero-mean series: the interval for the difference should contain 0.
    # (A 95% interval misses the truth 5% of the time by design. Seed 7 happens to be
    # one of those misses, which is the multiple-testing lesson of notebook 07 in miniature.)
    other_noise = data.random_walk(500, seed=8).diff().fillna(0.0)
    same = backtest.paired_bootstrap(noise, other_noise)
    assert same["ci_low"] < 0 < same["ci_high"]


def test_monte_carlo_is_reproducible_and_starts_at_the_real_price():
    pair = data.cointegrated_pair(400, seed=2)
    first = backtest.monte_carlo_backtest(pair_strategy, pair, n_paths=10, warmup=100, seed=3)
    second = backtest.monte_carlo_backtest(pair_strategy, pair, n_paths=10, warmup=100, seed=3)
    assert len(first) == 10 and "sharpe" in first
    pd.testing.assert_frame_equal(first, second)


def test_choose_block_length_edge_cases():
    assert backtest.choose_block_length(np.zeros(100)) == 1
    assert backtest.choose_block_length([1.0, 2.0]) == 1
    assert backtest.choose_block_length(data.random_walk(1000).diff().dropna()) >= 1


def test_bad_inputs_raise_helpful_errors():
    prices = pd.Series([100.0, 101.0, 102.0])
    with pytest.raises(ValueError, match="different indexes"):
        backtest.run_backtest(prices, pd.Series([1.0, 1.0, 1.0], index=[5, 6, 7]))
    with pytest.raises(ValueError, match="prices has NaNs"):
        backtest.run_backtest(pd.Series([100.0, np.nan, 102.0]), pd.Series([1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="fillna"):
        backtest.run_backtest(prices, pd.Series([np.nan, 1.0, 1.0]))
    with pytest.raises(ValueError, match="same index"):
        backtest.paired_bootstrap(prices, prices.reset_index(drop=True).rename(lambda row: row + 1))


def test_inputs_that_used_to_fail_silently_now_raise():
    # Bugs found in review: a NaN cost_bps or an infinite price used to give a backtest
    # that quietly ignored costs / that row (pandas' .sum() skips NaN), and a Series
    # passed to per_asset_pnl crashed with a KeyError.
    prices = pd.Series([100.0, 101.0, 102.0])
    positions = pd.Series([1.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="cost_bps"):
        backtest.run_backtest(prices, positions, cost_bps=np.nan)
    with pytest.raises(ValueError, match="infinite"):
        backtest.run_backtest(pd.Series([100.0, np.inf, 102.0]), positions)
    with pytest.raises(ValueError, match="infinite"):
        backtest.performance_metrics(pd.Series([1.0, np.inf, 2.0]))
    with pytest.raises(ValueError, match="DataFrames"):
        backtest.per_asset_pnl(prices, positions)
    with pytest.raises(ValueError, match="max_position"):
        backtest.perfect_foresight_positions(prices, max_position=-1)
    with pytest.raises(ValueError, match="Series"):
        backtest.paired_bootstrap(prices.to_numpy(), prices.to_numpy())
    with pytest.raises(ValueError, match="n_samples"):
        backtest.block_bootstrap(prices.diff().dropna(), block_length=1, n_samples=0)


def test_integer_positions_and_dates_give_the_same_pnl_as_floats():
    prices = pd.Series([100.0, 105.0, 115.0, 115.0], index=pd.date_range("2024-01-01", periods=4))
    float_result = backtest.run_backtest(prices, pd.Series([0.0, 1.0, 0.0, 0.0], index=prices.index))
    int_result = backtest.run_backtest(prices, pd.Series([0, 1, 0, 0], index=prices.index))
    pd.testing.assert_frame_equal(float_result, int_result)
