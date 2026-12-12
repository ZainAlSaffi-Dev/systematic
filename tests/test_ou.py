"""Known-answer checks for ou.py: plant an OU process, check we get its numbers back."""

import numpy as np
import pandas as pd
import pytest

from systematic import data, ou


def test_fit_ou_recovers_planted_parameters():
    spread = data.ou_process(20_000, half_life=20, mean=5.0, vol=1.0, seed=1)
    fit = ou.fit_ou(spread)
    assert abs(fit["persistence"] - 0.5 ** (1 / 20)) < 0.01
    assert abs(fit["half_life"] - 20) < 3
    assert abs(fit["mean"] - 5.0) < 1.0
    assert abs(fit["sigma"] - 1.0) < 0.03
    # Long-run std of an AR(1): sigma / sqrt(1 - phi^2), check it against the sample std too.
    assert abs(fit["equilibrium_std"] / spread.std() - 1) < 0.1
    assert ou.half_life(spread) == fit["half_life"]


def test_half_life_formula_is_log_phi_not_beta():
    # Planted phi = 0.9 on 50,000 rows, so the estimate lands very close to 0.9.
    # The half-life must then be -ln2/ln(0.9) = 6.58, not the approximate -ln2/(0.9 - 1) = 6.93.
    spread = ou.simulate_ou(50_000, mean=0.0, persistence=0.9, sigma=1.0, seed=2)
    assert abs(ou.half_life(spread) - (-np.log(2) / np.log(0.9))) < 0.3


def test_random_walk_has_no_useful_half_life():
    walk = data.random_walk(1000, seed=3)
    # Inf, or at least longer than the sample: you'd never see it revert.
    assert ou.half_life(walk) > 200


def test_explosive_and_flipping_series():
    growing = pd.Series(1.01 ** np.arange(200) + np.random.default_rng(0).normal(0, 0.01, 200))
    fit = ou.fit_ou(growing)
    assert fit["half_life"] == np.inf and np.isnan(fit["mean"])
    flipping = ou.simulate_ou(2000, mean=0.0, persistence=-0.5, sigma=1.0, seed=4)
    assert ou.half_life(flipping) == 0.0


def test_simulate_ou_matches_data_ou_process():
    planted = data.ou_process(500, half_life=15, mean=2.0, vol=0.5, seed=7)
    simulated = ou.simulate_ou(500, mean=2.0, persistence=0.5 ** (1 / 15), sigma=0.5, seed=7)
    assert np.allclose(planted, simulated)


def test_fit_simulate_refit_round_trip():
    original_fit = ou.fit_ou(data.ou_process(10_000, half_life=30, mean=-3.0, seed=8))
    simulated = ou.simulate_ou(
        10_000, original_fit["mean"], original_fit["persistence"], original_fit["sigma"], seed=9
    )
    refit = ou.fit_ou(simulated)
    assert abs(refit["half_life"] / original_fit["half_life"] - 1) < 0.25
    assert abs(refit["sigma"] / original_fit["sigma"] - 1) < 0.05


def test_ou_bands_and_zscore_agree():
    spread = data.ou_process(5000, half_life=10, mean=1.0, seed=5)
    bands = ou.ou_bands(spread, entry_std=2.0, exit_std=0.5)
    fit = ou.fit_ou(spread)
    zscores = ou.ou_zscore(spread, fit)
    assert np.isclose(bands["upper_entry"], fit["mean"] + 2 * fit["equilibrium_std"])
    # Above the upper entry band <=> OU z-score above 2.
    assert ((spread > bands["upper_entry"]) == (zscores > 2)).all()
    assert bands["lower_entry"] < bands["lower_exit"] < bands["mean"] < bands["upper_exit"] < bands["upper_entry"]


def test_expected_holding_time_by_hand():
    assert ou.expected_holding_time(2.0, 1.0, half_life=20) == pytest.approx(20.0)
    assert ou.expected_holding_time(2.0, 0.5, half_life=20) == pytest.approx(40.0)


def test_bad_inputs_raise():
    spread = data.ou_process(100, seed=6)
    with_nan = spread.copy()
    with_nan.iloc[10] = np.nan
    with pytest.raises(ValueError):
        ou.fit_ou(with_nan)
    with pytest.raises(ValueError):
        ou.fit_ou(spread.iloc[:5])
    with pytest.raises(ValueError):
        ou.fit_ou(pd.Series(np.ones(100)))
    with pytest.raises(ValueError):
        ou.ou_bands(spread, entry_std=1.0, exit_std=2.0)
    with pytest.raises(ValueError):
        ou.expected_holding_time(2.0, 0.0, half_life=10)
    with pytest.raises(ValueError):
        ou.simulate_ou(0, 0.0, 0.5, 1.0)


def test_infinite_values_raise_a_clear_error():
    # Bug found in review: an inf used to slip through and crash inside numpy
    # with "invalid value encountered in subtract".
    spread = data.ou_process(100, seed=6)
    spread.iloc[10] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        ou.fit_ou(spread)


def test_straight_line_is_not_mean_reverting():
    # A perfect trend fits phi = 1 up to float rounding. That rounding used to
    # give a "mean" of about 4e15 instead of saying "not mean-reverting".
    trend = pd.Series(np.arange(200, dtype=float))
    fit = ou.fit_ou(trend)
    assert fit["half_life"] == np.inf
    assert np.isnan(fit["mean"])
