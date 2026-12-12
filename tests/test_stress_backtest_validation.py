"""Stress tests for backtest.py and validation.py.

The backtester is the judge of every strategy in this repo, so it gets the
hardest checks:

1. **A second bookkeeping method.** `run_backtest` adds up "units held times
   price move". The tests redo every run as a cash ledger (pay cash to buy,
   receive cash to sell, value what's left at the current price). Two different
   methods, one answer.
2. **No future data.** Change every row after row t; nothing before t may move.
3. **Walk-forward honesty.** A strategy that records every row it is shown
   proves parameters are picked from the past only.
4. **Bootstrap behaviour.** Every resampled block is a real slice, the same
   seed gives the same answer, and a 95% interval covers the truth about 95%
   of the time.
"""

import itertools

import numpy as np
import pandas as pd
import pytest

from systematic import backtest, data, strategies, validation

SEEDS = range(10)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def random_market(seed: int, n_rows: int = 80, n_assets: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random prices and random target positions with a date index."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-01", periods=n_rows, freq="D")
    columns = [f"asset_{number}" for number in range(n_assets)]
    prices = pd.DataFrame(100 + rng.normal(0, 2, (n_rows, n_assets)).cumsum(axis=0), index=index, columns=columns)
    positions = pd.DataFrame(rng.integers(-5, 6, (n_rows, n_assets)).astype(float), index=index, columns=columns)
    positions[rng.random((n_rows, n_assets)) < 0.3] = 0.0
    return prices, positions


def cash_ledger_backtest(prices: pd.DataFrame, positions: pd.DataFrame, cost_bps: float, max_position: float | None) -> pd.DataFrame:
    """The slow, obvious backtest: track cash and holdings one row at a time."""
    cash, holdings = 0.0, np.zeros(prices.shape[1])
    rows = []
    for row_number in range(len(prices)):
        price_now = prices.iloc[row_number].to_numpy()
        target = positions.iloc[row_number].to_numpy()
        if max_position is not None:
            target = np.clip(target, -max_position, max_position)
        trade = target - holdings
        traded_value = float((np.abs(trade) * np.abs(price_now)).sum())
        cost = traded_value * cost_bps / 10_000
        cash -= float((trade * price_now).sum()) + cost      # buying costs cash, selling brings it in
        holdings = target
        rows.append({"equity": cash + float((holdings * price_now).sum()), "cost": cost, "turnover": traded_value})
    return pd.DataFrame(rows, index=prices.index)


def moving_average_side(prices: pd.Series, window: int = 5, flip: float = 1.0) -> pd.Series:
    """A tiny strategy for the validation tests: long above the rolling mean, short below."""
    return (np.sign(prices - prices.rolling(window).mean()) * flip).fillna(0.0)


# ---------------------------------------------------------------------------
# run_backtest
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("cost_bps,max_position", [(0.0, None), (7.5, None), (0.0, 2.0), (25.0, 3.0)])
def test_backtest_matches_a_cash_ledger(seed, cost_bps, max_position):
    prices, positions = random_market(seed)
    result = backtest.run_backtest(prices, positions, cost_bps=cost_bps, max_position=max_position)
    ledger = cash_ledger_backtest(prices, positions, cost_bps, max_position)
    np.testing.assert_allclose(result["equity"], ledger["equity"], atol=1e-8)
    np.testing.assert_allclose(result["cost"], ledger["cost"], atol=1e-10)
    np.testing.assert_allclose(result["turnover"], ledger["turnover"], atol=1e-8)
    np.testing.assert_allclose(result["pnl"], result["gross_pnl"] - result["cost"], atol=1e-12)
    np.testing.assert_allclose(result["equity"], result["pnl"].cumsum(), atol=1e-10)
    assert result.index.equals(prices.index)
    assert result["gross_pnl"].iloc[0] == 0.0            # nothing is held before the first row
    assert (result["cost"] >= 0).all()

    per_asset = backtest.per_asset_pnl(prices, positions, cost_bps=cost_bps, max_position=max_position)
    np.testing.assert_allclose(per_asset.sum(axis=1), result["pnl"], atol=1e-9)
    assert list(per_asset.columns) == list(prices.columns)


@pytest.mark.parametrize("seed", SEEDS)
def test_backtest_never_uses_future_rows(seed):
    prices, positions = random_market(seed)
    cut = 50
    later_prices, later_positions = prices.copy(), positions.copy()
    later_prices.iloc[cut:] = later_prices.iloc[cut:] * 1.7 - 11
    later_positions.iloc[cut:] = -3 * later_positions.iloc[cut:] + 1
    before = backtest.run_backtest(prices, positions, cost_bps=5, max_position=4)
    after = backtest.run_backtest(later_prices, later_positions, cost_bps=5, max_position=4)
    pd.testing.assert_frame_equal(before.iloc[:cut], after.iloc[:cut])
    # Row t's target earns nothing on row t: a position opened on the last row has zero gross PnL.
    only_last = positions * 0.0
    only_last.iloc[-1] = 9.0
    assert (backtest.run_backtest(prices, only_last)["gross_pnl"] == 0).all()
    # A position held for exactly one step earns exactly the next move.
    one_step = positions * 0.0
    one_step.iloc[20, 0] = 2.0
    expected = 2.0 * (prices.iloc[21, 0] - prices.iloc[20, 0])
    assert backtest.run_backtest(prices, one_step)["pnl"].sum() == pytest.approx(expected)


@pytest.mark.parametrize("seed", SEEDS)
def test_backtest_pnl_scales_and_adds_like_money_should(seed):
    prices, positions = random_market(seed)
    _, other_positions = random_market(seed + 50)
    other_positions.index = positions.index
    base = backtest.run_backtest(prices, positions)["pnl"]
    other = backtest.run_backtest(prices, other_positions)["pnl"]
    # No costs: two books side by side earn the sum, 3x the size earns 3x, the opposite book earns the opposite.
    np.testing.assert_allclose(backtest.run_backtest(prices, positions + other_positions)["pnl"], base + other, atol=1e-9)
    np.testing.assert_allclose(backtest.run_backtest(prices, positions * 3)["pnl"], base * 3, atol=1e-9)
    np.testing.assert_allclose(backtest.run_backtest(prices, -positions)["pnl"], -base, atol=1e-9)
    # Gross PnL only sees price CHANGES, so moving every price by a constant changes nothing.
    np.testing.assert_allclose(backtest.run_backtest(prices + 1000, positions)["gross_pnl"], base, atol=1e-8)
    # Costs only ever take money away, and more cost takes more.
    cheap = backtest.run_backtest(prices, positions, cost_bps=1)
    dear = backtest.run_backtest(prices, positions, cost_bps=10)
    assert dear["pnl"].sum() < cheap["pnl"].sum() < base.sum()
    np.testing.assert_allclose(dear["cost"], cheap["cost"] * 10, rtol=1e-12)
    # Column order is irrelevant as long as prices and positions agree.
    reordered = list(reversed(prices.columns))
    np.testing.assert_allclose(backtest.run_backtest(prices[reordered], positions[reordered])["pnl"], base, atol=1e-9)
    # One asset as a Series is the same as that asset as a one-column table.
    asset = prices.columns[0]
    pd.testing.assert_frame_equal(backtest.run_backtest(prices[asset], positions[asset]), backtest.run_backtest(prices[[asset]], positions[[asset]]))


@pytest.mark.parametrize("seed", SEEDS)
def test_costs_stay_positive_when_the_traded_series_goes_negative(seed):
    # A spread (A minus beta times B) is often traded as if it were one asset, and it crosses 0.
    spread = data.ou_process(200, half_life=10, mean=0.0, vol=1.0, seed=seed)
    assert (spread < 0).any() and (spread > 0).any()
    positions = strategies.zscore_reversion(spread, window=20, entry_z=1.0, exit_z=0.2)
    result = backtest.run_backtest(spread, positions, cost_bps=50)
    assert (result["cost"] >= 0).all() and (result["turnover"] >= 0).all()
    assert result["cost"].sum() > 0
    assert result["pnl"].sum() < result["gross_pnl"].sum()


@pytest.mark.parametrize("seed", SEEDS)
def test_perfect_foresight_is_a_ceiling_no_strategy_beats(seed):
    prices, positions = random_market(seed)
    limit = 5.0
    ceiling_positions = backtest.perfect_foresight_positions(prices, limit)
    ceiling = backtest.run_backtest(prices, ceiling_positions)["pnl"]
    np.testing.assert_allclose(ceiling.sum(), limit * prices.diff().abs().sum().sum(), rtol=1e-10)
    assert (ceiling >= 0).all()
    assert (ceiling_positions.iloc[-1] == 0).all() and ceiling_positions.abs().max().max() == limit
    # Row by row, nothing within the same limit earns more.
    for candidate in (positions, -positions, strategies.zscore_reversion(prices, window=10, units=limit)):
        pnl = backtest.run_backtest(prices, candidate, max_position=limit)["pnl"]
        assert (pnl <= ceiling + 1e-9).all()
    one_asset = backtest.perfect_foresight_positions(prices.iloc[:, 0], 2.0)
    assert isinstance(one_asset, pd.Series) and one_asset.index.equals(prices.index)


def test_backtest_refuses_inputs_that_would_give_a_silent_wrong_answer():
    prices, positions = random_market(0)
    with pytest.raises(ValueError):
        backtest.run_backtest(prices, positions.iloc[1:])
    with pytest.raises(ValueError):
        backtest.run_backtest(prices, positions[list(reversed(positions.columns))])
    with pytest.raises(ValueError):
        backtest.run_backtest(prices, positions.set_axis(prices.index.shift(1)))
    with pytest.raises(ValueError):
        backtest.run_backtest(prices.iloc[:, 0], positions)
    with pytest.raises(ValueError):
        backtest.run_backtest(prices.to_numpy(), positions.to_numpy())
    with pytest.raises(ValueError):
        backtest.run_backtest(prices.iloc[:0], positions.iloc[:0])
    for bad_cost in (-1.0, np.nan):
        with pytest.raises(ValueError):
            backtest.run_backtest(prices, positions, cost_bps=bad_cost)
    with pytest.raises(ValueError):
        backtest.run_backtest(prices, positions, max_position=-2)
    for broken_value in (np.nan, np.inf):
        broken = positions.copy()
        broken.iloc[5, 1] = broken_value
        with pytest.raises(ValueError):
            backtest.run_backtest(prices, broken)
        broken = prices.copy()
        broken.iloc[5, 1] = broken_value
        with pytest.raises(ValueError):
            backtest.run_backtest(broken, positions)
    # A one-row backtest is legal and earns nothing.
    assert backtest.run_backtest(prices.iloc[:1], positions.iloc[:1])["gross_pnl"].iloc[0] == 0.0


# ---------------------------------------------------------------------------
# performance_metrics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(25))
def test_metrics_match_a_row_by_row_calculation(seed):
    rng = np.random.default_rng(seed)
    pnl = pd.Series(rng.normal(0.05, 1.0, int(rng.integers(2, 120))))
    pnl[rng.random(len(pnl)) < 0.3] = 0.0                # rows with no trade
    metrics = backtest.performance_metrics(pnl, periods_per_year=100)

    equity, peak, worst_drop, wins, traded = 0.0, 0.0, 0.0, 0, 0
    for value in pnl:
        equity += value
        peak = max(peak, equity)                         # the peak starts at 0, the money you began with
        worst_drop = max(worst_drop, peak - equity)
        traded += value != 0
        wins += value > 0
    assert metrics["max_drawdown"] == pytest.approx(worst_drop, abs=1e-10)
    assert metrics["hit_rate"] == pytest.approx(wins / traded if traded else 0.0)
    assert metrics["total_pnl"] == pytest.approx(pnl.sum()) and metrics["n_periods"] == len(pnl)
    assert metrics["mean_pnl"] == pytest.approx(np.mean(pnl)) and metrics["std_pnl"] == pytest.approx(np.std(pnl, ddof=1))
    if metrics["std_pnl"] > 0:
        assert metrics["sharpe"] == pytest.approx(np.mean(pnl) / np.std(pnl, ddof=1) * 10.0)

    # Trading 4x the size changes the money numbers and leaves the Sharpe alone.
    bigger = backtest.performance_metrics(pnl * 4, periods_per_year=100)
    assert bigger["sharpe"] == pytest.approx(metrics["sharpe"]) and bigger["max_drawdown"] == pytest.approx(4 * worst_drop)
    assert backtest.performance_metrics(-pnl, periods_per_year=100)["sharpe"] == pytest.approx(-metrics["sharpe"])
    # Four times as many periods a year doubles the annualised Sharpe (square root of time).
    assert backtest.performance_metrics(pnl, periods_per_year=400)["sharpe"] == pytest.approx(2 * metrics["sharpe"])
    assert 0 <= metrics["hit_rate"] <= 1 and metrics["max_drawdown"] >= 0


def test_metrics_edge_cases():
    flat = backtest.performance_metrics(pd.Series([0.0] * 10))
    assert flat["sharpe"] == 0.0 and flat["hit_rate"] == 0.0 and flat["max_drawdown"] == 0.0
    only_losses = backtest.performance_metrics(pd.Series([-1.0, -2.0, -0.5]))
    assert only_losses["max_drawdown"] == pytest.approx(3.5) and only_losses["hit_rate"] == 0.0 and only_losses["sharpe"] < 0
    only_gains = backtest.performance_metrics([1.0, 2.0, 0.5])            # a plain list works too
    assert only_gains["max_drawdown"] == 0.0 and only_gains["hit_rate"] == 1.0
    for bad_pnl in ([1.0], [], [1.0, np.nan, 2.0], [1.0, np.inf]):
        with pytest.raises(ValueError):
            backtest.performance_metrics(pd.Series(bad_pnl, dtype=float))


# ---------------------------------------------------------------------------
# Block bootstrap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("n_rows,block_length", [(50, 1), (50, 7), (53, 10), (20, 20), (20, 500), (1, 1), (7, 3)])
def test_every_bootstrap_block_is_a_real_slice_of_the_data(seed, n_rows, block_length):
    # Resample the row NUMBERS, so each output value says which original row it came from.
    samples = backtest.block_bootstrap(np.arange(n_rows, dtype=float), block_length, n_samples=40, seed=seed)
    assert samples.shape == (40, n_rows)
    used_length = min(block_length, n_rows)
    for sample in samples:
        assert sample.min() >= 0 and sample.max() <= n_rows - 1
        for start in range(0, n_rows, used_length):
            block = sample[start: start + used_length]
            assert (np.diff(block) == 1).all()           # consecutive original rows, in order
    if block_length >= n_rows:
        assert (samples == np.arange(n_rows)).all()      # one block as long as the data = the data
    np.testing.assert_array_equal(samples, backtest.block_bootstrap(np.arange(n_rows, dtype=float), block_length, n_samples=40, seed=seed))


def test_bootstrap_keeps_assets_on_the_same_rows_and_uses_every_start():
    table = pd.DataFrame({"row": np.arange(60.0), "row_times_ten": np.arange(60.0) * 10, "row_plus_half": np.arange(60.0) + 0.5})
    samples = backtest.block_bootstrap(table, block_length=6, n_samples=500, seed=3)
    assert samples.shape == (500, 60, 3)
    np.testing.assert_array_equal(samples[:, :, 1], samples[:, :, 0] * 10)
    np.testing.assert_array_equal(samples[:, :, 2], samples[:, :, 0] + 0.5)
    # A block can start anywhere it fits (rows 0 to 54), and nowhere else.
    block_starts = samples[:, ::6, 0].ravel()
    assert set(block_starts) == set(range(55))
    assert not np.array_equal(samples, backtest.block_bootstrap(table, block_length=6, n_samples=500, seed=4))
    # A Series, an array and a list all work.
    np.testing.assert_array_equal(backtest.block_bootstrap(table["row"], 6, 5, seed=1), backtest.block_bootstrap(list(table["row"]), 6, 5, seed=1))
    for bad_arguments in ((np.array([]), 2, 10), (np.array([1.0, np.nan]), 1, 10), (np.arange(5.0), 0, 10), (np.arange(5.0), 2, 0)):
        with pytest.raises(ValueError):
            backtest.block_bootstrap(*bad_arguments)


def test_bootstrap_interval_covers_the_true_sharpe_about_as_often_as_it_says():
    true_sharpe = 0.08 * np.sqrt(252)
    covered = []
    for seed in range(200):
        pnl = pd.Series(np.random.default_rng(seed).normal(0.08, 1.0, 400))
        interval = backtest.bootstrap_sharpe_ci(pnl, n_samples=400, block_length=1, seed=seed)
        covered.append(interval["ci_low"] <= true_sharpe <= interval["ci_high"])
        assert interval["ci_low"] <= interval["ci_high"] and 0 <= interval["prob_positive"] <= 1
        assert interval["sharpe"] == pytest.approx(backtest.performance_metrics(pnl)["sharpe"])
    assert 0.90 <= np.mean(covered) <= 0.99, np.mean(covered)


def test_bootstrap_interval_reacts_to_confidence_sample_size_and_autocorrelation():
    pnl = pd.Series(np.random.default_rng(1).normal(0.05, 1.0, 500))
    wide = backtest.bootstrap_sharpe_ci(pnl, confidence=0.99, block_length=5)
    usual = backtest.bootstrap_sharpe_ci(pnl, confidence=0.95, block_length=5)
    narrow = backtest.bootstrap_sharpe_ci(pnl, confidence=0.50, block_length=5)
    assert wide["ci_low"] < usual["ci_low"] < narrow["ci_low"] < narrow["ci_high"] < usual["ci_high"] < wide["ci_high"]
    assert usual == backtest.bootstrap_sharpe_ci(pnl, confidence=0.95, block_length=5)       # same seed, same answer
    # More data, tighter interval.
    longer = pd.Series(np.random.default_rng(1).normal(0.05, 1.0, 8000))
    longer_interval = backtest.bootstrap_sharpe_ci(longer, block_length=5)
    assert longer_interval["ci_high"] - longer_interval["ci_low"] < 0.5 * (usual["ci_high"] - usual["ci_low"])
    # PnL that comes in streaks is less certain than its row count suggests. Blocks see that, single rows don't.
    widths = {"blocks": [], "single_rows": []}
    for seed in range(20):
        noise = np.random.default_rng(seed).normal(0, 1, 1500)
        streaky = np.zeros(1500)
        for step in range(1, 1500):
            streaky[step] = 0.7 * streaky[step - 1] + noise[step]
        for name, block_length in (("blocks", 30), ("single_rows", 1)):
            interval = backtest.bootstrap_sharpe_ci(pd.Series(streaky), n_samples=300, block_length=block_length, seed=seed)
            widths[name].append(interval["ci_high"] - interval["ci_low"])
    assert np.mean(widths["blocks"]) > 1.5 * np.mean(widths["single_rows"])
    automatic = backtest.bootstrap_sharpe_ci(pnl)["block_length"]
    assert automatic == backtest.choose_block_length(pnl) and 1 <= automatic <= len(pnl)
    for bad_confidence in (0, 1, 1.5):
        with pytest.raises(ValueError):
            backtest.bootstrap_sharpe_ci(pnl, confidence=bad_confidence)


@pytest.mark.parametrize("seed", SEEDS)
def test_paired_bootstrap_is_fair_to_both_sides(seed):
    rng = np.random.default_rng(seed)
    shared_luck = rng.normal(0, 1, 300)
    pnl_first = pd.Series(shared_luck + rng.normal(0.02, 0.2, 300))
    pnl_second = pd.Series(shared_luck + rng.normal(0.0, 0.2, 300))
    forwards = backtest.paired_bootstrap(pnl_first, pnl_second, n_samples=400, block_length=5, seed=seed)
    backwards = backtest.paired_bootstrap(pnl_second, pnl_first, n_samples=400, block_length=5, seed=seed)
    # Swapping the two strategies mirrors every number.
    assert backwards["mean_difference"] == pytest.approx(-forwards["mean_difference"])
    assert backwards["ci_low"] == pytest.approx(-forwards["ci_high"]) and backwards["ci_high"] == pytest.approx(-forwards["ci_low"])
    assert backwards["prob_a_beats_b"] == pytest.approx(1 - forwards["prob_a_beats_b"])
    assert forwards["mean_difference"] == pytest.approx((pnl_first - pnl_second).mean())
    assert forwards["ci_low"] <= forwards["mean_difference"] <= forwards["ci_high"]
    # Pairing removes the luck both strategies share: the interval is far tighter than either PnL's own noise.
    assert forwards["ci_high"] - forwards["ci_low"] < 0.2
    # A strategy that is the other one plus a fixed amount wins on every resample, by exactly that amount.
    fixed_edge = backtest.paired_bootstrap(pnl_first + 0.1, pnl_first, n_samples=100, seed=seed)
    assert fixed_edge["ci_low"] == pytest.approx(0.1) and fixed_edge["ci_high"] == pytest.approx(0.1) and fixed_edge["prob_a_beats_b"] == 1.0
    identical = backtest.paired_bootstrap(pnl_first, pnl_first, n_samples=100, seed=seed)
    assert identical["mean_difference"] == 0.0 and identical["prob_a_beats_b"] == 0.0
    with pytest.raises(ValueError):
        backtest.paired_bootstrap(pnl_first, pnl_second.iloc[1:])
    with pytest.raises(ValueError):
        backtest.paired_bootstrap(pnl_first.to_numpy(), pnl_second.to_numpy())


def test_choose_block_length_is_always_a_usable_whole_number():
    rng = np.random.default_rng(0)
    for n_rows in (1, 2, 3, 10, 100, 5000):
        chosen = backtest.choose_block_length(rng.normal(0, 1, n_rows))
        assert isinstance(chosen, int) and 1 <= chosen <= max(n_rows, 1)
    assert backtest.choose_block_length(np.full(100, 2.0)) == 1
    assert backtest.choose_block_length(pd.Series([np.nan, 1.0, np.nan])) == 1
    with_gaps = pd.Series(rng.normal(0, 1, 200))
    with_gaps.iloc[::7] = np.nan
    assert backtest.choose_block_length(with_gaps) >= 1


# ---------------------------------------------------------------------------
# Monte Carlo backtest
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("as_series", [True, False])
def test_monte_carlo_paths_are_built_from_real_price_changes(as_series):
    prices, _ = random_market(4, n_rows=120, n_assets=2)
    if as_series:
        prices = prices["asset_0"]
    real_changes = {tuple(np.round(np.atleast_1d(row), 9)) for row in prices.diff().iloc[1:].to_numpy()}
    seen_paths = []

    def recording_strategy(fake_prices, size=1.0):
        seen_paths.append(fake_prices)
        return fake_prices * 0.0 + size                   # always long `size` units

    table = backtest.monte_carlo_backtest(recording_strategy, prices, n_paths=30, block_length=8, seed=5, warmup=0, size=2.0)
    assert len(table) == 30 == len(seen_paths)
    assert {"total_pnl", "sharpe", "max_drawdown", "hit_rate"} <= set(table.columns)
    for path_number, fake_prices in enumerate(seen_paths):
        assert type(fake_prices) is type(prices) and fake_prices.index.equals(prices.index)
        if as_series:
            assert fake_prices.name == prices.name
        else:
            assert list(fake_prices.columns) == list(prices.columns)
        np.testing.assert_allclose(np.atleast_1d(fake_prices.iloc[0]), np.atleast_1d(prices.iloc[0]))
        # Every step of a fake path is a step the real prices took, with all assets moved together.
        fake_changes = {tuple(np.round(np.atleast_1d(row), 9)) for row in fake_prices.diff().iloc[1:].to_numpy()}
        assert fake_changes <= real_changes
        # Always long 2 units: the path's PnL is 2 times how far its prices moved in total.
        total_move = float(np.sum(np.atleast_1d(fake_prices.iloc[-1] - fake_prices.iloc[0])))
        assert table["total_pnl"].iloc[path_number] == pytest.approx(2.0 * total_move)
    again = backtest.monte_carlo_backtest(recording_strategy, prices, n_paths=30, block_length=8, seed=5, warmup=0, size=2.0)
    pd.testing.assert_frame_equal(table, again)
    different = backtest.monte_carlo_backtest(recording_strategy, prices, n_paths=30, block_length=8, seed=6, warmup=0, size=2.0)
    assert not np.allclose(table["total_pnl"], different["total_pnl"])


def test_monte_carlo_shows_no_edge_for_a_strategy_with_none_and_an_edge_for_one_that_has_it():
    walk = data.random_walk(600, start=100.0, seed=8)
    no_edge = backtest.monte_carlo_backtest(strategies.zscore_reversion, walk, n_paths=150, block_length=1, seed=1, window=20)
    assert abs(no_edge["sharpe"].mean()) < 0.5 and 0.3 < (no_edge["total_pnl"] > 0).mean() < 0.7
    reverting = data.ou_process(600, half_life=5, mean=100.0, seed=8)
    # Blocks longer than the half-life keep the pull back to the mean alive inside each block.
    with_edge = backtest.monte_carlo_backtest(strategies.zscore_reversion, reverting, n_paths=150, block_length=40, seed=1, window=20, entry_z=1.0)
    assert (with_edge["total_pnl"] > 0).mean() > 0.9
    for bad_warmup in (-1, 598, 10_000):
        with pytest.raises(ValueError):
            backtest.monte_carlo_backtest(strategies.zscore_reversion, walk, n_paths=2, warmup=bad_warmup)
    broken = walk.copy()
    broken.iloc[10] = np.nan
    with pytest.raises(ValueError):
        backtest.monte_carlo_backtest(strategies.zscore_reversion, broken, n_paths=2)


# ---------------------------------------------------------------------------
# validation.py: splits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_rows", [1, 2, 3, 10, 97, 1000])
@pytest.mark.parametrize("train_frac", [0.001, 0.3, 0.5, 0.7, 0.999])
def test_time_split_keeps_the_order_and_loses_nothing(n_rows, train_frac):
    series = pd.Series(np.arange(n_rows, dtype=float), index=pd.date_range("2024-01-01", periods=n_rows, freq="h"))
    if n_rows < 2:
        with pytest.raises(ValueError):
            validation.train_test_split_time(series, train_frac)
        return
    train, test = validation.train_test_split_time(series, train_frac)
    assert len(train) >= 1 and len(test) >= 1
    pd.testing.assert_series_equal(pd.concat([train, test]), series)
    assert train.index.max() < test.index.min()
    assert abs(len(train) - n_rows * train_frac) <= 1
    frame_train, frame_test = validation.train_test_split_time(series.to_frame("price"), train_frac)
    assert len(frame_train) == len(train) and len(frame_test) == len(test)


def test_walk_forward_splits_obey_every_rule_for_every_setting():
    settings_checked = 0
    for n_rows, train_len, test_len, embargo, expanding in itertools.product(
        (10, 37, 100, 251), (1, 5, 30, 100), (1, 4, 25), (0, 1, 7), (False, True)
    ):
        if train_len + embargo + test_len > n_rows:
            with pytest.raises(ValueError):
                validation.walk_forward_splits(n_rows, train_len, test_len, embargo, expanding)
            continue
        splits = validation.walk_forward_splits(n_rows, train_len, test_len, embargo, expanding)
        settings_checked += 1
        # As many folds as fit, and not one more.
        assert len(splits) == (n_rows - train_len - embargo) // test_len
        for fold_number, (train_rows, test_rows) in enumerate(splits):
            assert len(test_rows) == test_len and (np.diff(test_rows) == 1).all() and (np.diff(train_rows) == 1).all()
            # Exactly `embargo` rows are thrown away between train and test.
            assert test_rows[0] - train_rows[-1] == embargo + 1
            assert test_rows[-1] < n_rows and train_rows[0] >= 0
            assert train_rows[0] == (0 if expanding else fold_number * test_len)
            assert len(train_rows) == (train_len + fold_number * test_len if expanding else train_len)
            assert not set(train_rows) & set(test_rows)
        all_test_rows = np.concatenate([test_rows for _, test_rows in splits])
        # Test folds sit back to back: every row is tested at most once, none is skipped.
        np.testing.assert_array_equal(all_test_rows, np.arange(train_len + embargo, train_len + embargo + len(splits) * test_len))
        assert n_rows - all_test_rows[-1] - 1 < test_len      # what's left at the end is less than one fold
    assert settings_checked > 150


@pytest.mark.parametrize("bad_arguments", [
    (100, 0, 10), (100, 10, 0), (0, 10, 10), (100, 10, 10, -1), (100, 10.0, 10), (100, 10, 10, 1.5), (100, True, 10), ("100", 10, 10),
])
def test_walk_forward_splits_reject_bad_arguments(bad_arguments):
    with pytest.raises(ValueError):
        validation.walk_forward_splits(*bad_arguments)


# ---------------------------------------------------------------------------
# validation.py: grid search and walk-forward
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("metric", ["sharpe", "total_pnl", "mean_pnl", "hit_rate"])
def test_grid_search_matches_running_every_combination_by_hand(seed, metric):
    prices = data.ou_process(400, half_life=8, mean=100.0, seed=seed)
    train, test = prices.iloc[:280], prices.iloc[280:]
    grid = {"window": [3, 8, 20], "flip": [1.0, -1.0]}
    warmup = 20
    search = validation.grid_search(moving_average_side, grid, train, test, metric=metric, cost_bps=2, max_position=1, warmup=warmup, periods_per_year=100)

    by_hand = {}
    for window, flip in itertools.product(grid["window"], grid["flip"]):
        positions = moving_average_side(train, window=window, flip=flip)
        positions.iloc[:warmup] = 0.0
        pnl = backtest.run_backtest(train, positions, cost_bps=2, max_position=1)["pnl"].iloc[warmup:]
        by_hand[(window, flip)] = backtest.performance_metrics(pnl, periods_per_year=100)
    best_combination = max(by_hand, key=lambda combination: by_hand[combination][metric])
    assert (search["best_params"]["window"], search["best_params"]["flip"]) == best_combination
    assert search["train_metrics"] == by_hand[best_combination]
    table = search["results"]
    assert len(table) == 6 and table[metric].is_monotonic_decreasing
    assert (table.loc[0, "window"], table.loc[0, "flip"]) == best_combination
    for _, row in table.iterrows():
        assert row[metric] == pytest.approx(by_hand[(row["window"], row["flip"])][metric])

    # The test score: the winner trades the test rows, starting flat, with the train rows only as history.
    full_positions = moving_average_side(prices, **search["best_params"])
    full_positions.iloc[:280] = 0.0
    test_pnl = backtest.run_backtest(prices, full_positions, cost_bps=2, max_position=1)["pnl"].iloc[280:]
    assert search["test_metrics"] == backtest.performance_metrics(test_pnl, periods_per_year=100)
    assert search["test_metrics"]["n_periods"] == len(test)

    # Nothing about the test rows can change what was chosen or how train was scored.
    scrambled_test = test * 0.5 + np.random.default_rng(seed).normal(0, 5, len(test))
    repeat = validation.grid_search(moving_average_side, grid, train, scrambled_test, metric=metric, cost_bps=2, max_position=1, warmup=warmup, periods_per_year=100)
    assert repeat["best_params"] == search["best_params"] and repeat["train_metrics"] == search["train_metrics"]
    pd.testing.assert_frame_equal(repeat["results"], table)
    assert validation.grid_search(moving_average_side, grid, train, metric=metric)["test_metrics"] is None


def test_grid_search_ties_edge_cases_and_bad_input():
    prices = data.ou_process(200, half_life=8, mean=100.0, seed=0)

    def ignores_its_setting(series, unused=0):
        return moving_average_side(series, window=5)

    tied = validation.grid_search(ignores_its_setting, {"unused": [3, 1, 2]}, prices)
    # Every setting scores the same: keep the first one listed, in the table too.
    assert tied["best_params"] == {"unused": 3} and tied["results"].loc[0, "unused"] == 3
    one_combination = validation.grid_search(moving_average_side, {"window": [5]}, prices)
    assert one_combination["best_params"] == {"window": 5} and len(one_combination["results"]) == 1
    table_search = validation.grid_search(strategies.zscore_reversion, {"window": [5, 10]}, pd.DataFrame({"x": prices, "y": prices[::-1].to_numpy()}))
    assert table_search["best_params"]["window"] in (5, 10)
    for bad_grid in ({}, {"window": []}, {"window": 5}, {"window": "5"}, [("window", [5])]):
        with pytest.raises(ValueError):
            validation.grid_search(moving_average_side, bad_grid, prices)
    for bad_metric in ("max_drawdown", "std_pnl", "profit"):
        with pytest.raises(ValueError):
            validation.grid_search(moving_average_side, {"window": [5]}, prices, metric=bad_metric)
    for bad_warmup in (-1, 198, 500):
        with pytest.raises(ValueError):
            validation.grid_search(moving_average_side, {"window": [5]}, prices, warmup=bad_warmup)
    with pytest.raises(ValueError):
        validation.grid_search(moving_average_side, {"window": [5]}, prices.iloc[:100], prices.iloc[50:150])   # test overlaps train


@pytest.mark.parametrize("expanding", [False, True])
@pytest.mark.parametrize("embargo,warmup", [(0, None), (5, None), (0, 25), (3, 10)])
def test_walk_forward_only_ever_learns_from_the_past(expanding, embargo, warmup):
    prices = data.ou_process(420, half_life=8, mean=100.0, seed=3).set_axis(pd.date_range("2023-01-01", periods=420, freq="D"))
    grid = {"window": [3, 8, 20], "flip": [1.0, -1.0]}
    train_len, test_len = 120, 40
    calls = []

    def recording_strategy(series, window=5, flip=1.0):
        calls.append((series.index[0], series.index[-1], window, flip))
        return moving_average_side(series, window=window, flip=flip)

    outcome = validation.walk_forward_backtest(
        recording_strategy, grid, prices, train_len, test_len, embargo=embargo, expanding=expanding, cost_bps=1, max_position=1, warmup=warmup
    )
    splits = validation.walk_forward_splits(len(prices), train_len, test_len, embargo, expanding)
    folds = outcome["folds"]
    assert len(folds) == len(splits) and len(calls) == len(splits) * 7       # 6 combinations to choose from, then 1 test run

    pieces = []
    for fold_number, (train_rows, test_rows) in enumerate(splits):
        fold_calls = calls[fold_number * 7: fold_number * 7 + 7]
        train_end, test_end = prices.index[train_rows[-1]], prices.index[test_rows[-1]]
        # While choosing, the strategy is shown the train rows and nothing later.
        for first_seen, last_seen, _, _ in fold_calls[:6]:
            assert first_seen == prices.index[train_rows[0]] and last_seen == train_end
        # The test run sees up to the end of this fold's test rows, never beyond.
        assert fold_calls[6][1] == test_end

        # Redo the fold by hand: pick on train, then trade the test rows starting flat.
        by_hand = validation.grid_search(moving_average_side, grid, prices.iloc[train_rows], cost_bps=1, max_position=1, warmup=0 if warmup is None else warmup)
        fold = folds.iloc[fold_number]
        assert {"window": fold["window"], "flip": fold["flip"]} == by_hand["best_params"]
        assert fold_calls[6][2:] == (by_hand["best_params"]["window"], by_hand["best_params"]["flip"])
        assert fold["train_metric"] == pytest.approx(by_hand["train_metrics"]["sharpe"])
        assert (fold["train_start"], fold["train_end"], fold["test_start"], fold["test_end"]) == (
            prices.index[train_rows[0]], train_end, prices.index[test_rows[0]], test_end)
        history_start = train_rows[0] if warmup is None else max(0, test_rows[0] - warmup)
        history_and_test = prices.iloc[history_start: test_rows[-1] + 1]
        positions = moving_average_side(history_and_test, **by_hand["best_params"])
        positions.iloc[: test_rows[0] - history_start] = 0.0
        piece = backtest.run_backtest(history_and_test, positions, cost_bps=1, max_position=1)["pnl"].iloc[test_rows[0] - history_start:]
        assert fold["test_metric"] == pytest.approx(backtest.performance_metrics(piece)["sharpe"])
        pieces.append(piece)

    stitched = pd.concat(pieces)
    pd.testing.assert_series_equal(outcome["pnl"], stitched)
    assert outcome["pnl"].index.equals(prices.index[np.concatenate([test_rows for _, test_rows in splits])])
    assert outcome["metrics"] == backtest.performance_metrics(stitched)

    # Rewrite the prices from fold 2's test rows onwards: folds 0 and 1 must not notice.
    changed_from = splits[2][1][0]
    rewritten = prices.copy()
    rewritten.iloc[changed_from:] = rewritten.iloc[changed_from:] * 1.5 + np.random.default_rng(0).normal(0, 3, len(prices) - changed_from)
    again = validation.walk_forward_backtest(
        moving_average_side, grid, rewritten, train_len, test_len, embargo=embargo, expanding=expanding, cost_bps=1, max_position=1, warmup=warmup
    )
    pd.testing.assert_frame_equal(again["folds"].iloc[:2], folds.iloc[:2])
    pd.testing.assert_series_equal(again["pnl"].iloc[: 2 * test_len], outcome["pnl"].iloc[: 2 * test_len])
    # And fold 2 still chose the same parameters, because its train rows are untouched.
    assert tuple(again["folds"].loc[2, ["window", "flip"]]) == tuple(folds.loc[2, ["window", "flip"]])


def test_walk_forward_does_not_invent_an_edge_and_finds_a_real_one():
    grid = {"window": [5, 10, 20, 40], "entry_z": [1.0, 1.5, 2.0]}
    sharpes = []
    for seed in range(12):
        walk = data.random_walk(900, start=100.0, seed=100 + seed)
        outcome = validation.walk_forward_backtest(strategies.zscore_reversion, grid, walk, train_len=300, test_len=100)
        sharpes.append(outcome["metrics"]["sharpe"])
        # Picked on train, the winner always looks good there; that is selection, not skill.
        assert (outcome["folds"]["train_metric"] >= outcome["folds"]["train_metric"].min()).all()
    # Out of sample on random walks the average Sharpe is about 0, even though 12 parameter sets were tried per fold.
    assert abs(np.mean(sharpes)) < 0.5, sharpes
    reverting = data.ou_process(900, half_life=5, mean=100.0, seed=1)
    real_edge = validation.walk_forward_backtest(strategies.zscore_reversion, grid, reverting, train_len=300, test_len=100)
    assert real_edge["metrics"]["sharpe"] > 2 and real_edge["metrics"]["total_pnl"] > 0
    table_outcome = validation.walk_forward_backtest(
        strategies.zscore_reversion, {"window": [10, 20]}, pd.DataFrame({"x": reverting, "y": reverting.iloc[::-1].to_numpy()}), train_len=300, test_len=100
    )
    assert len(table_outcome["pnl"]) == 600
    broken = reverting.copy()
    broken.iloc[5] = np.nan
    with pytest.raises(ValueError):
        validation.walk_forward_backtest(strategies.zscore_reversion, grid, broken, train_len=300, test_len=100)
    with pytest.raises(ValueError):
        validation.walk_forward_backtest(strategies.zscore_reversion, grid, reverting, train_len=800, test_len=200)
    with pytest.raises(ValueError):
        validation.walk_forward_backtest(strategies.zscore_reversion, grid, reverting.to_numpy(), train_len=300, test_len=100)
