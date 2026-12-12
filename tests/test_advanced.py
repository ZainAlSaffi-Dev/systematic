"""Known-answer checks for systematic.advanced: factors, vecm, overfitting, shrinkage, kalman."""

import itertools
import warnings
from math import comb

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from systematic import data, signals
from systematic.advanced import factors, kalman, overfitting, shrinkage, vecm


# ---------------------------------------------------------------------------
# Fake data with a known answer
# ---------------------------------------------------------------------------


def planted_factor_returns(n_days=500, n_assets=50, n_factors=3, seed=0):
    """returns = factor_returns @ loadings.T + noise, with exactly `n_factors` real factors."""
    random_generator = np.random.default_rng(seed)
    loadings = random_generator.normal(0, 1, size=(n_assets, n_factors))
    factor_returns = random_generator.normal(0, 0.01, size=(n_days, n_factors))
    noise = random_generator.normal(0, 0.01, size=(n_days, n_assets))
    return pd.DataFrame(factor_returns @ loadings.T + noise), factor_returns


def planted_three_asset_system(n_steps=1000, half_life=10, seed=0):
    """Y and Z are random walks; X = 0.5 Y + 1.0 Z + 10 + OU. So [1, -0.5, -1.0] is the one cointegrating vector."""
    random_generator = np.random.default_rng(seed)
    walk_y = 50 + np.cumsum(random_generator.normal(size=n_steps))
    walk_z = 50 + np.cumsum(random_generator.normal(size=n_steps))
    spread = data.ou_process(n_steps, half_life=half_life, seed=seed + 7).to_numpy()
    return pd.DataFrame({"X": 0.5 * walk_y + 1.0 * walk_z + 10 + spread, "Y": walk_y, "Z": walk_z})


# ---------------------------------------------------------------------------
# factors.py
# ---------------------------------------------------------------------------


def test_marchenko_pastur_edge_formula():
    assert factors.marchenko_pastur_edge(50, 500) == pytest.approx((1 + np.sqrt(0.1)) ** 2)
    assert factors.marchenko_pastur_edge(50, 500, noise_variance=0.5) == pytest.approx(0.5 * (1 + np.sqrt(0.1)) ** 2)


def test_count_factors_finds_planted_factors():
    returns, _ = planted_factor_returns(n_factors=3, seed=0)
    assert factors.count_factors(returns) == 3


def test_count_factors_finds_nothing_in_pure_noise():
    noise = pd.DataFrame(np.random.default_rng(1).normal(size=(500, 50)))
    assert factors.count_factors(noise) == 0


def test_pca_residuals_are_uncorrelated_with_the_factors():
    returns, factor_returns = planted_factor_returns(n_factors=3, seed=2)
    residuals = factors.pca_residuals(returns, n_factors=3)
    assert residuals.shape == returns.shape
    # Correlation of every residual column with every planted factor: all close to 0.
    correlations = np.corrcoef(np.column_stack([residuals.to_numpy(), factor_returns]), rowvar=False)[:50, 50:]
    assert np.abs(correlations).max() < 0.15
    # Without removing factors, the raw returns are strongly correlated with them.
    raw_correlations = np.corrcoef(np.column_stack([returns.to_numpy(), factor_returns]), rowvar=False)[:50, 50:]
    assert np.abs(raw_correlations).max() > 0.5


def test_eigenportfolio_signal_has_no_look_ahead_and_warm_up():
    returns, _ = planted_factor_returns(n_days=150, n_assets=10, n_factors=1, seed=3)
    prices = 100 * np.exp(returns.cumsum())
    signal = factors.eigenportfolio_signal(prices, n_factors=1, window=40)
    assert signal.iloc[:40].isna().all().all()
    assert signal.iloc[40:].notna().all().all()
    # Changing a FUTURE price must not change any earlier signal.
    changed_prices = prices.copy()
    changed_prices.iloc[-1] *= 1.5
    changed_signal = factors.eigenportfolio_signal(changed_prices, n_factors=1, window=40)
    pd.testing.assert_frame_equal(signal.iloc[:-1], changed_signal.iloc[:-1])


def test_factors_bad_inputs_raise():
    returns, _ = planted_factor_returns(seed=0)
    with pytest.raises(ValueError):
        factors.pca_residuals(returns, n_factors=50)
    with_nan = returns.copy()
    with_nan.iloc[3, 2] = np.nan
    with pytest.raises(ValueError):
        factors.count_factors(with_nan)
    with pytest.raises(ValueError):
        factors.eigenportfolio_signal(-np.exp(returns.cumsum()), n_factors=1)


def test_factors_reject_infinite_returns_and_non_whole_n_factors():
    # Bugs found in review: inf slipped through (garbage eigenvalues + a RuntimeWarning),
    # and n_factors=2.0 crashed with a TypeError deep inside numpy slicing.
    returns, _ = planted_factor_returns(n_days=100, n_assets=10, seed=0)
    with_inf = returns.copy()
    with_inf.iloc[4, 1] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        factors.count_factors(with_inf)
    with pytest.raises(ValueError, match="whole number"):
        factors.pca_residuals(returns, n_factors=2.0)
    with pytest.raises(ValueError, match="whole number"):
        factors.eigenportfolio_signal(100 * np.exp(returns.cumsum()), n_factors=1.5, window=40)


def test_eigenportfolio_signal_names_the_window_where_an_asset_sits_still():
    returns, _ = planted_factor_returns(n_days=150, n_assets=6, n_factors=1, seed=3)
    prices = 100 * np.exp(returns.cumsum())
    prices.iloc[60:120, 0] = 100.0  # asset 0 doesn't move for 60 rows: some windows have zero variance
    with pytest.raises(ValueError, match="window ending at row"):
        factors.eigenportfolio_signal(prices, n_factors=1, window=40)


# ---------------------------------------------------------------------------
# vecm.py
# ---------------------------------------------------------------------------


def test_vecm_finds_rank_one_and_the_planted_vector():
    prices = planted_three_asset_system(seed=0)
    fit = vecm.fit_vecm(prices)
    assert fit["rank"] == 1
    # statsmodels scales the vector so X has weight 1, the same scaling as the planted [1, -0.5, -1.0].
    hedge_portfolio = fit["hedge_portfolios"]["relation_1"].to_numpy()
    assert np.allclose(hedge_portfolio, [1.0, -0.5, -1.0], atol=0.1)
    # X does the correcting: when the spread is too high, X falls (negative speed).
    assert fit["adjustment_speeds"].loc["X", "relation_1"] < 0


def test_vecm_on_a_pair_gives_the_hedge_ratio():
    pair = data.cointegrated_pair(1000, hedge_ratio=1.5, seed=1)
    fit = vecm.fit_vecm(pair, rank=1)
    # Pairs are the N=2, rank=1 case: beta = [1, -hedge_ratio].
    assert fit["hedge_portfolios"].loc["B", "relation_1"] == pytest.approx(-1.5, abs=0.1)


def test_vecm_finds_no_relation_in_random_walks():
    # Seed 2 is far from the cut-off (trace stat 10.5 against a critical value of 29.8).
    # The test rejects on about 7% of random walks by design, so some seeds (1, 4) give rank 1.
    walks = pd.DataFrame(100 + np.cumsum(np.random.default_rng(2).normal(size=(1000, 3)), axis=0), columns=list("ABC"))
    fit = vecm.fit_vecm(walks)
    assert fit["rank"] == 0
    assert fit["hedge_portfolios"].shape == (3, 0)


def test_error_correction_signal_predicts_the_next_move():
    prices = planted_three_asset_system(half_life=5, seed=0)
    signal = vecm.error_correction_signal(prices, rank=1, window=250)
    assert signal.iloc[:249].isna().all().all()
    # shift(-1) is allowed HERE because this is the test's answer key, not a signal:
    # we check that the signal made at t lines up with the move from t to t+1.
    next_move = prices.diff().shift(-1)
    profit = (signal * next_move).sum(axis=1).sum()
    assert profit > 0


def test_vecm_bad_inputs_raise():
    prices = planted_three_asset_system(seed=0)
    with pytest.raises(ValueError):
        vecm.fit_vecm(prices[["X"]])
    with pytest.raises(ValueError):
        vecm.error_correction_signal(prices, rank=3)
    with_nan = prices.copy()
    with_nan.iloc[5, 0] = np.nan
    with pytest.raises(ValueError):
        vecm.fit_vecm(with_nan)
    # Found in review: these used to crash with a TypeError or a statsmodels "maxlag" message.
    with pytest.raises(ValueError, match="whole number"):
        vecm.fit_vecm(prices, rank=1.0)
    with pytest.raises(ValueError, match="k_ar_diff"):
        vecm.fit_vecm(prices, k_ar_diff=-1)


def test_vecm_with_a_gappy_date_index_gives_no_warning():
    # Bug found in review: a DatetimeIndex with gaps (weekends) made statsmodels warn about
    # "frequency". We now hand statsmodels plain numbers and put our own index back.
    pair = data.cointegrated_pair(300, hedge_ratio=1.5, seed=1)
    pair.index = pd.bdate_range("2020-01-01", periods=300)
    pair = pair.drop(pair.index[100])  # a holiday: now the index has no regular frequency
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = vecm.fit_vecm(pair, rank=1)
        signal = vecm.error_correction_signal(pair.iloc[:80], rank=1, window=60)
    assert fit["spreads"].index.equals(pair.index)
    assert signal.index.equals(pair.index[:80])


def test_error_correction_signal_names_the_window_that_fails():
    # Bug found in review: an asset that sits still inside one window gave a bare "Singular matrix".
    pair = data.cointegrated_pair(200, hedge_ratio=1.5, seed=1)
    pair.iloc[50:120, 1] = 5.0
    with pytest.raises(ValueError, match="window ending at row"):
        vecm.error_correction_signal(pair, rank=1, window=40)


# ---------------------------------------------------------------------------
# overfitting.py
# ---------------------------------------------------------------------------


def test_psr_of_zero_mean_pnl_is_one_half():
    pnl = np.random.default_rng(5).normal(size=500)
    pnl = pnl - pnl.mean()  # mean exactly 0 -> Sharpe exactly 0 -> z = 0 -> Phi(0) = 0.5
    assert overfitting.probabilistic_sharpe_ratio(pnl) == pytest.approx(0.5)


def test_psr_is_high_for_a_real_edge():
    pnl = np.random.default_rng(6).normal(0.2, 1.0, size=1000)
    assert overfitting.probabilistic_sharpe_ratio(pnl) > 0.99


def test_dsr_is_below_psr_and_falls_with_more_trials():
    pnl = np.random.default_rng(7).normal(0.08, 1.0, size=500)
    psr = overfitting.probabilistic_sharpe_ratio(pnl)
    deflated = [overfitting.deflated_sharpe_ratio(pnl, n_trials) for n_trials in (1, 2, 10, 100, 1000)]
    assert deflated[0] == pytest.approx(psr)
    assert all(value <= psr for value in deflated)
    assert all(earlier > later for earlier, later in zip(deflated, deflated[1:]))


def test_minimum_track_record_length_matches_psr():
    pnl = np.random.default_rng(8).normal(0.1, 1.0, size=400)
    needed_rows = overfitting.minimum_track_record_length(pnl, confidence=0.9)
    # Plug MinTRL back into the PSR formula: the z-score must come out at Phi^-1(0.9).
    sharpe = pnl.mean() / pnl.std(ddof=1)
    variance_term = 1 - stats.skew(pnl) * sharpe + (stats.kurtosis(pnl, fisher=False) - 1) / 4 * sharpe**2
    z_score = sharpe * np.sqrt(needed_rows - 1) / np.sqrt(variance_term)
    assert z_score == pytest.approx(stats.norm.ppf(0.9))
    # A strategy that loses money never gets there.
    assert overfitting.minimum_track_record_length(pnl - pnl.mean() - 0.01) == np.inf


def test_pbo_is_high_for_noise_and_low_for_a_real_edge():
    noise = pd.DataFrame(np.random.default_rng(9).normal(size=(1000, 30)))
    # "Pure noise" with every strategy's full-sample mean exactly 0: whatever
    # looks good in one half MUST look bad in the other. Extreme overfitting.
    zero_mean_noise = noise - noise.mean()
    assert overfitting.probability_of_backtest_overfitting(zero_mean_noise)["pbo"] > 0.5
    # Plain iid noise: picking the in-sample winner is a coin flip, PBO around 0.5
    # (averaged over a few seeds, because one run is noisy).
    coin_flips = [
        overfitting.probability_of_backtest_overfitting(pd.DataFrame(np.random.default_rng(seed).normal(size=(600, 20))))["pbo"]
        for seed in range(6)
    ]
    assert 0.3 < np.mean(coin_flips) < 0.7
    # One strategy with a real edge: it wins in-sample and stays good out of sample.
    with_edge = noise.copy()
    with_edge[0] = with_edge[0] + 0.15
    result = overfitting.probability_of_backtest_overfitting(with_edge, n_blocks=10)
    assert result["pbo"] < 0.1
    assert result["n_splits"] == comb(10, 5)


def test_cpcv_split_counts_match_the_formulas():
    n_groups, n_test_groups = 6, 2
    splits = overfitting.combinatorial_purged_cv_splits(600, n_groups, n_test_groups, embargo=10)
    assert len(splits) == comb(n_groups, n_test_groups)
    groups = np.array_split(np.arange(600), n_groups)
    for group_rows in groups:
        # Each group is in exactly C(N-1, k-1) test sets.
        times_tested = sum(np.isin(group_rows, test_rows).all() for _, test_rows in splits)
        assert times_tested == comb(n_groups - 1, n_test_groups - 1)
    for train_rows, test_rows in splits:
        assert len(np.intersect1d(train_rows, test_rows)) == 0
        # Embargo: no training row within 10 rows of any test row.
        distances = np.abs(train_rows[:, None] - test_rows[None, :])
        assert distances.min() > 10


def test_cpcv_paths_use_every_test_result_once():
    n_groups, n_test_groups = 6, 2
    paths = overfitting.cpcv_paths(n_groups, n_test_groups)
    n_paths = n_test_groups * comb(n_groups, n_test_groups) // n_groups
    assert paths.shape == (n_paths, n_groups) == (comb(n_groups - 1, n_test_groups - 1), n_groups)
    test_sets = [set(test_set) for test_set in itertools.combinations(range(n_groups), n_test_groups)]
    used = set()
    for path in range(n_paths):
        for group in range(n_groups):
            split_number = paths[path, group]
            assert group in test_sets[split_number]  # that split really tested that group
            used.add((split_number, group))
    # Every (split, tested group) pair appears exactly once across all paths.
    assert len(used) == len(test_sets) * n_test_groups == paths.size


def test_overfitting_bad_inputs_raise():
    with pytest.raises(ValueError):
        overfitting.probabilistic_sharpe_ratio(np.zeros(100))
    with pytest.raises(ValueError):
        overfitting.deflated_sharpe_ratio(np.random.default_rng(0).normal(size=100), n_trials=0)
    with pytest.raises(ValueError):
        overfitting.probability_of_backtest_overfitting(pd.DataFrame(np.ones((100, 3))), n_blocks=5)
    with pytest.raises(ValueError):
        overfitting.combinatorial_purged_cv_splits(100, 4, 3, embargo=100)
    # Found in review: inf used to give NaN with a RuntimeWarning; a float n_groups a TypeError.
    with pytest.raises(ValueError, match="infinite"):
        overfitting.probabilistic_sharpe_ratio([1.0, np.inf, 2.0, 0.5])
    with pytest.raises(ValueError, match="whole number"):
        overfitting.cpcv_paths(6.0, 2)


# ---------------------------------------------------------------------------
# shrinkage.py
# ---------------------------------------------------------------------------


def test_james_stein_shrinks_towards_zero_and_never_adds_spread():
    random_generator = np.random.default_rng(10)
    true_values = random_generator.normal(0, 0.5, size=50)
    estimates = pd.Series(true_values + random_generator.normal(size=50))
    shrunk = shrinkage.james_stein_shrink(estimates)
    assert isinstance(shrunk, pd.Series) and shrunk.index.equals(estimates.index)
    assert (shrunk.abs() <= estimates.abs()).all()
    assert (np.sign(shrunk) == np.sign(estimates)).all()
    assert shrunk.std() <= estimates.std()
    # And it's closer to the truth on average (the whole point).
    assert ((shrunk - true_values) ** 2).sum() < ((estimates - true_values) ** 2).sum()


def test_james_stein_crushes_pure_noise():
    noise = np.random.default_rng(11).normal(size=200)
    assert np.abs(shrinkage.james_stein_shrink(noise)).max() < 0.5 * np.abs(noise).max()


def test_tweedie_never_flips_sign_and_shrinks_noise_more():
    random_generator = np.random.default_rng(12)
    z_scores = np.concatenate([random_generator.normal(size=45), 4 + random_generator.normal(size=5)])
    shrunk = shrinkage.tweedie_shrink(z_scores)
    assert np.all(shrunk * z_scores >= 0)  # never flips sign
    assert np.all(np.abs(shrunk) <= np.abs(z_scores))  # never grows
    # The 45 noise values lose more (as a fraction) than the 5 real effects.
    fraction_kept = np.abs(shrunk) / np.abs(z_scores)
    assert fraction_kept[:45].mean() < fraction_kept[45:].mean()


def test_denoise_covariance_keeps_trace_and_is_psd():
    returns, _ = planted_factor_returns(n_days=120, n_assets=40, n_factors=2, seed=13)
    cleaned = shrinkage.denoise_covariance(returns)
    sample = returns.cov().to_numpy()
    assert np.trace(cleaned.to_numpy()) == pytest.approx(np.trace(sample))
    assert np.allclose(cleaned.to_numpy(), cleaned.to_numpy().T)
    assert np.linalg.eigvalsh(cleaned.to_numpy()).min() > -1e-12
    # Pure noise: every eigenvalue is noise, so the cleaned correlation is the identity.
    noise = pd.DataFrame(np.random.default_rng(14).normal(size=(200, 20)))
    cleaned_noise = shrinkage.denoise_covariance(noise).to_numpy()
    stds = np.sqrt(np.diag(cleaned_noise))
    assert np.allclose(cleaned_noise / np.outer(stds, stds), np.eye(20))


def test_shrinkage_bad_inputs_raise():
    with pytest.raises(ValueError):
        shrinkage.tweedie_shrink([1.0, 2.0])
    with pytest.raises(ValueError):
        shrinkage.tweedie_shrink([1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        shrinkage.james_stein_shrink([1.0, np.nan, 2.0])
    # Found in review: inf came back unchanged (James-Stein) or blew up the KDE (Tweedie).
    with pytest.raises(ValueError, match="infinite"):
        shrinkage.james_stein_shrink([1.0, np.inf, 2.0])
    with pytest.raises(ValueError, match="infinite"):
        shrinkage.tweedie_shrink([1.0, np.inf, 2.0, 3.0])


# ---------------------------------------------------------------------------
# kalman.py
# ---------------------------------------------------------------------------


def drifting_pair(n_steps=1500, seed=0):
    """price_a = hedge_ratio_t * price_b + 5 + noise, with hedge_ratio_t drifting from 1.0 to 2.0."""
    price_b = data.random_walk(n_steps, start=100.0, vol=1.0, seed=seed)
    true_hedge_ratio = pd.Series(np.linspace(1.0, 2.0, n_steps))
    noise = np.random.default_rng(seed + 50).normal(0, 1.0, size=n_steps)
    return true_hedge_ratio * price_b + 5 + noise, price_b, true_hedge_ratio


def test_kalman_tracks_a_drifting_hedge_ratio_better_than_rolling_ols():
    price_a, price_b, true_hedge_ratio = drifting_pair(seed=0)
    filtered = kalman.kalman_hedge_ratio(price_a, price_b, delta=1e-5, observation_noise=1.0)
    rolling = signals.rolling_hedge_ratio(price_a, price_b, window=100)
    kalman_error = (filtered["hedge_ratio"] - true_hedge_ratio).abs().iloc[200:].mean()
    rolling_error = (rolling - true_hedge_ratio).abs().iloc[200:].mean()
    assert kalman_error < rolling_error
    assert kalman_error < 0.1


def test_kalman_converges_to_a_constant_hedge_ratio():
    price_b = data.random_walk(1000, start=100.0, vol=1.0, seed=1)
    price_a = 1.5 * price_b + 5 + np.random.default_rng(2).normal(0, 1.0, size=1000)
    filtered = kalman.kalman_hedge_ratio(price_a, price_b, delta=1e-8, observation_noise=1.0)
    assert filtered["hedge_ratio"].iloc[-1] == pytest.approx(1.5, abs=0.02)
    # With almost no drift allowed, the filter ends up at the full-sample OLS answer.
    assert filtered["hedge_ratio"].iloc[-1] == pytest.approx(signals.ols_hedge_ratio(price_a, price_b), abs=0.01)
    assert list(filtered.columns) == ["hedge_ratio", "intercept", "spread", "spread_std"]


def test_kalman_has_no_look_ahead():
    price_a, price_b, _ = drifting_pair(n_steps=300, seed=3)
    filtered = kalman.kalman_hedge_ratio(price_a, price_b)
    changed_a = price_a.copy()
    changed_a.iloc[-1] += 50
    changed = kalman.kalman_hedge_ratio(changed_a, price_b)
    pd.testing.assert_frame_equal(filtered.iloc[:-1], changed.iloc[:-1])


def test_kalman_bad_inputs_raise():
    price_a, price_b, _ = drifting_pair(n_steps=100)
    with pytest.raises(ValueError):
        kalman.kalman_hedge_ratio(price_a, price_b, delta=0)
    with pytest.raises(ValueError):
        kalman.kalman_hedge_ratio(price_a, price_b.iloc[:50])
    # Found in review: a one-column DataFrame gave a cryptic numpy error, and delta=NaN
    # silently returned all-NaN columns.
    with pytest.raises(ValueError, match="ONE column"):
        kalman.kalman_hedge_ratio(price_a.to_frame(), price_b.to_frame())
    with pytest.raises(ValueError, match="delta"):
        kalman.kalman_hedge_ratio(price_a, price_b, delta=np.nan)


def test_vecm_rank_test_does_not_overreject_on_random_walks():
    # Bug found while writing lecture A2: with 0 lagged changes, statsmodels'
    # Johansen test pairs today's change with today's level, and found a
    # relation in about 9% of independent random walks at the 5% level.
    # fit_vecm now always gives the rank test 1 lag. 200 seeds: about 7% here.
    n_trials = 200
    false_relations = 0
    for seed in range(n_trials):
        steps = np.random.default_rng(seed).normal(size=(500, 3))
        walks = pd.DataFrame(100.0 + np.cumsum(steps, axis=0), columns=["A", "B", "C"])
        false_relations += vecm.fit_vecm(walks)["rank"] > 0
    assert false_relations / n_trials < 0.08
