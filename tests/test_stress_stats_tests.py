"""Stress tests for stats_tests.py.

Three kinds of check:

1. **Independent formula**: recompute the statistic from its textbook
   definition (or with a different library call) and compare.
2. **Calibration**: run the test on hundreds of simulated series where we know
   the truth. A 5% test must reject a true null about 5% of the time, and must
   reject a clearly false null nearly always.
3. **Robustness**: units don't matter, input type doesn't matter, and bad input
   raises a ValueError with a message instead of returning nonsense.

The calibration bounds are loose on purpose (a 5% test is allowed up to 10%),
so the suite doesn't fail by chance, but a test that is badly off still fails.
"""

import math
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import coint

from systematic import data, stats_tests

SEEDS = range(10)
SINGLE_SERIES_TESTS = [
    stats_tests.adf_test, stats_tests.kpss_test, stats_tests.stationarity_check, stats_tests.hurst_exponent,
    stats_tests.variance_ratio_test, stats_tests.ljung_box_test, stats_tests.normality_test,
]


def random_walks(n_series: int, n_steps: int, seed: int) -> np.ndarray:
    """`n_series` independent random walks, one per row."""
    return np.random.default_rng(seed).normal(0, 1, (n_series, n_steps)).cumsum(axis=1)


def ar1_series(n_steps: int, persistence: float, seed: int) -> np.ndarray:
    """x[t] = persistence * x[t-1] + noise. Stationary when |persistence| < 1."""
    noise = np.random.default_rng(seed).normal(0, 1, n_steps)
    values = np.zeros(n_steps)
    for step in range(1, n_steps):
        values[step] = persistence * values[step - 1] + noise[step]
    return values


def rejection_rate(test, many_series, **arguments) -> float:
    return float(np.mean([test(series, **arguments)["rejects_null"] for series in many_series]))


# ---------------------------------------------------------------------------
# Stationarity: ADF, KPSS and the combined check
# ---------------------------------------------------------------------------


def test_adf_rejects_a_true_random_walk_about_five_percent_of_the_time():
    rate = rejection_rate(stats_tests.adf_test, random_walks(300, 250, seed=1))
    assert 0.01 <= rate <= 0.10, rate


def test_adf_nearly_always_rejects_a_fast_mean_reverting_series():
    series = [data.ou_process(500, half_life=10, seed=seed) for seed in range(60)]
    assert rejection_rate(stats_tests.adf_test, series) >= 0.95


def test_kpss_has_the_opposite_null_to_adf():
    white_noise = np.random.default_rng(2).normal(0, 1, (200, 300))
    assert rejection_rate(stats_tests.kpss_test, white_noise) <= 0.12          # stationary: rarely rejected
    assert rejection_rate(stats_tests.kpss_test, random_walks(60, 500, seed=3)) >= 0.90   # random walk: rejected


@pytest.mark.parametrize("seed", SEEDS)
def test_stationarity_tests_ignore_the_units_of_the_series(seed):
    series = data.ou_process(400, half_life=25, seed=seed).to_numpy()
    rescaled = series * 250.0 - 9000.0
    for test in (stats_tests.adf_test, stats_tests.kpss_test):
        base, moved = test(series), test(rescaled)
        assert moved["stat"] == pytest.approx(base["stat"], rel=1e-6)
        assert moved["p_value"] == pytest.approx(base["p_value"], rel=1e-6, abs=1e-12)
        assert moved["n_lags_used"] == base["n_lags_used"]


@pytest.mark.parametrize("seed", SEEDS)
def test_stationarity_check_combines_the_two_tests_correctly(seed):
    kinds = {
        "walk": data.random_walk(400, seed=seed),
        "reverting": data.ou_process(400, half_life=5, seed=seed),
        "slow": data.ou_process(400, half_life=150, seed=seed),
    }
    for series in kinds.values():
        adf, kpss, both = stats_tests.adf_test(series), stats_tests.kpss_test(series), stats_tests.stationarity_check(series)
        expected = {
            (True, False): "stationary", (False, True): "unit root",
            (True, True): "conflicting", (False, False): "low power",
        }[(adf["rejects_null"], kpss["rejects_null"])]
        assert both["quadrant"] == expected
        assert both["adf_p_value"] == adf["p_value"] and both["kpss_p_value"] == kpss["p_value"]
        assert both["stat"] == adf["stat"] and both["p_value"] == adf["p_value"]


def test_kpss_flags_p_values_that_sit_on_the_edge_of_its_table():
    clearly_stationary = stats_tests.kpss_test(np.random.default_rng(0).normal(0, 1, 500))
    clearly_wandering = stats_tests.kpss_test(data.random_walk(2000, seed=1))
    assert clearly_wandering["p_value"] == pytest.approx(0.01) and clearly_wandering["p_value_is_bound"]
    assert clearly_stationary["p_value"] == pytest.approx(0.10) and clearly_stationary["p_value_is_bound"]
    for result in (clearly_stationary, clearly_wandering):
        assert 0.01 <= result["p_value"] <= 0.10


# ---------------------------------------------------------------------------
# Cointegration: Engle-Granger, Johansen, the pair search
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_engle_granger_pieces_match_independent_calculations(seed):
    pair = data.cointegrated_pair(400, hedge_ratio=0.6 + 0.3 * seed, half_life=20, seed=seed)
    result = stats_tests.engle_granger_test(pair["A"], pair["B"])
    slope, intercept = np.polyfit(pair["B"], pair["A"], 1)
    assert result["hedge_ratio"] == pytest.approx(slope, rel=1e-9)
    assert result["intercept"] == pytest.approx(intercept, rel=1e-7)
    np.testing.assert_allclose(result["spread"], pair["A"] - slope * pair["B"], rtol=1e-9)
    assert result["spread"].index.equals(pair.index)
    reference_stat, reference_p, _ = coint(pair["A"].to_numpy(), pair["B"].to_numpy(), trend="c")
    assert result["stat"] == pytest.approx(reference_stat) and result["p_value"] == pytest.approx(reference_p)
    assert result["rejects_null"] == (result["p_value"] < 0.05)
    # Lists, arrays and Series all give the same answer.
    from_arrays = stats_tests.engle_granger_test(pair["A"].to_numpy(), list(pair["B"]))
    assert from_arrays["stat"] == pytest.approx(result["stat"]) and from_arrays["hedge_ratio"] == pytest.approx(result["hedge_ratio"])


def test_engle_granger_is_calibrated_and_the_naive_adf_is_not():
    walks_a, walks_b = random_walks(300, 250, seed=11), random_walks(300, 250, seed=12)
    results = [stats_tests.engle_granger_test(walk_a, walk_b) for walk_a, walk_b in zip(walks_a, walks_b)]
    proper_rate = np.mean([result["p_value"] < 0.05 for result in results])
    naive_rate = np.mean([result["naive_adf_p_value"] < 0.05 for result in results])
    assert 0.01 <= proper_rate <= 0.10, proper_rate
    # Running a plain ADF on a fitted spread finds "cointegration" in unrelated walks far too often.
    assert naive_rate > 1.5 * proper_rate and naive_rate > 0.10, (naive_rate, proper_rate)


def test_engle_granger_finds_planted_pairs():
    found = [stats_tests.engle_granger_test(*[pair[name] for name in "AB"])["rejects_null"]
             for pair in (data.cointegrated_pair(500, hedge_ratio=1.3, half_life=5, seed=seed) for seed in range(40))]
    assert np.mean(found) >= 0.95


def test_engle_granger_refuses_misaligned_or_broken_input():
    pair = data.cointegrated_pair(200, seed=0)
    with pytest.raises(ValueError):
        stats_tests.engle_granger_test(pair["A"], pair["B"].set_axis(pair.index + 1))
    with pytest.raises(ValueError):
        stats_tests.engle_granger_test(pair["A"].to_numpy(), pair["B"].to_numpy()[:-5])
    broken = pair["B"].copy()
    broken.iloc[50] = np.nan
    with pytest.raises(ValueError):
        stats_tests.engle_granger_test(pair["A"], broken)


def test_johansen_counts_the_right_number_of_relations():
    n_trials, n_steps = 80, 1500
    ranks = {"none": [], "one": [], "two": []}
    for seed in range(n_trials):
        rng = np.random.default_rng(1000 + seed)
        shocks = rng.normal(0, 1, (n_steps, 3))
        trends = shocks.cumsum(axis=0)
        # Three unrelated walks: no stationary mix exists.
        ranks["none"].append(stats_tests.johansen_test(pd.DataFrame(trends, columns=list("xyz")))["rank"])
        # Two prices tied together plus one unrelated walk: exactly one stationary mix.
        pair = data.cointegrated_pair(n_steps, hedge_ratio=1.5, half_life=5, seed=seed)
        ranks["one"].append(stats_tests.johansen_test(pair.assign(C=trends[:, 2]))["rank"])
        # A chain: z wanders freely, y is pulled towards z / 4, x is pulled towards 2 * y.
        # Two independent stationary mixes (x - 2y and y - z / 4), one shared walk.
        chain = np.zeros((n_steps, 3))
        for step in range(1, n_steps):
            x_before, y_before, z_before = chain[step - 1]
            chain[step] = (
                x_before - 0.2 * (x_before - 2 * y_before) + shocks[step, 0],
                y_before - 0.2 * (y_before - 0.25 * z_before) + shocks[step, 1],
                z_before + shocks[step, 2],
            )
        ranks["two"].append(stats_tests.johansen_test(pd.DataFrame(chain, columns=list("xyz")))["rank"])
    # A 95% test should name the right rank about 9 times in 10.
    for name, true_rank in (("none", 0), ("one", 1), ("two", 2)):
        share_right = np.mean(np.array(ranks[name]) == true_rank)
        assert share_right >= 0.8, (name, np.bincount(ranks[name], minlength=4))


@pytest.mark.parametrize("seed", SEEDS)
def test_johansen_weights_recover_the_planted_hedge_ratio(seed):
    hedge_ratio = 0.8 + 0.2 * seed
    pair = data.cointegrated_pair(1500, hedge_ratio=hedge_ratio, half_life=10, seed=seed)
    result = stats_tests.johansen_test(pair)
    assert result["rank"] >= 1
    assert result["hedge_weights"]["A"] == 1.0
    assert result["hedge_weights"]["B"] == pytest.approx(-hedge_ratio, rel=0.05)
    np.testing.assert_allclose(result["spread"], pair["A"] + result["hedge_weights"]["B"] * pair["B"])
    assert stats_tests.adf_test(result["spread"])["rejects_null"]
    assert len(result["trace_stats"]) == 2 and len(result["critical_values_95"]) == 2
    assert result["stat"] == result["trace_stats"][0] and np.isnan(result["p_value"])
    # Listing the same two assets in the other order describes the same relation.
    swapped = stats_tests.johansen_test(pair[["B", "A"]])
    assert swapped["hedge_weights"]["A"] / swapped["hedge_weights"]["B"] == pytest.approx(-1 / hedge_ratio, rel=0.05)


def test_johansen_rejects_settings_it_cannot_handle():
    pair = data.cointegrated_pair(300, seed=0)
    for bad_lags in (0, -1, 1.5):
        with pytest.raises(ValueError):
            stats_tests.johansen_test(pair, k_ar_diff=bad_lags)
    too_many = pd.DataFrame(random_walks(stats_tests.MAX_JOHANSEN_ASSETS + 1, 300, seed=0).T)
    with pytest.raises(ValueError):
        stats_tests.johansen_test(too_many)
    with pytest.raises(ValueError):
        stats_tests.johansen_test(pair["A"])
    with pytest.raises(ValueError):
        stats_tests.johansen_test(pair.assign(flat=1.0))


@pytest.mark.parametrize("seed", range(5))
def test_pair_search_finds_the_planted_pair_and_corrects_for_the_rest(seed):
    pair = data.cointegrated_pair(1500, hedge_ratio=1.2, half_life=5, seed=seed)
    prices = pd.DataFrame(random_walks(5, 1500, seed=50 + seed).T, columns=[f"noise_{number}" for number in range(5)])
    prices["A"], prices["B"] = pair["A"], pair["B"]
    table = stats_tests.find_cointegrated_pairs(prices, fdr=0.1)
    assert len(table) == math.comb(7, 2)
    assert table["p_value"].is_monotonic_increasing
    assert {table.loc[0, "asset_a"], table.loc[0, "asset_b"]} == {"A", "B"}
    assert bool(table.loc[0, "passes_fdr"])
    assert (table["p_value_adjusted"] >= table["p_value"] - 1e-12).all()
    assert (table["passes_fdr"] == (table["p_value_adjusted"] <= 0.1)).all()
    assert np.isfinite(table.loc[0, "half_life"]) and table.loc[0, "half_life"] == pytest.approx(5, rel=0.5)
    # Every row agrees with running the pair test by hand.
    row = table.iloc[3]
    by_hand = stats_tests.engle_granger_test(prices[row["asset_a"]], prices[row["asset_b"]])
    assert row["p_value"] == pytest.approx(by_hand["p_value"]) and row["hedge_ratio"] == pytest.approx(by_hand["hedge_ratio"])


def test_pair_search_on_pure_noise_keeps_almost_nothing():
    kept, total = 0, 0
    for seed in range(8):
        table = stats_tests.find_cointegrated_pairs(pd.DataFrame(random_walks(8, 300, seed=200 + seed).T), fdr=0.1)
        kept += int(table["passes_fdr"].sum())
        total += len(table)
    # 224 unrelated pairs: uncorrected testing at 5% would "find" about 11.
    assert kept <= 3, (kept, total)


# ---------------------------------------------------------------------------
# Mean-reversion strength: Hurst and the variance ratio
# ---------------------------------------------------------------------------


def test_hurst_separates_reverting_random_and_trending_series():
    walk_values = [stats_tests.hurst_exponent(walk)["hurst"] for walk in random_walks(40, 1000, seed=21)]
    assert 0.45 <= np.mean(walk_values) <= 0.55, np.mean(walk_values)
    reverting = [stats_tests.hurst_exponent(data.ou_process(1000, half_life=5, seed=seed))["hurst"] for seed in range(20)]
    assert max(reverting) < 0.35
    # A walk whose steps are positively autocorrelated keeps going the way it was going.
    trending = [stats_tests.hurst_exponent(ar1_series(1000, 0.7, seed).cumsum(), max_lag=20)["hurst"] for seed in range(20)]
    assert min(trending) > 0.6


@pytest.mark.parametrize("seed", SEEDS)
def test_hurst_matches_its_definition_and_ignores_units(seed):
    levels = data.random_walk(600, seed=seed).to_numpy()
    result = stats_tests.hurst_exponent(levels, max_lag=30)
    lags = np.arange(2, 31)
    moves = [np.std(levels[lag:] - levels[:-lag]) for lag in lags]
    slope = np.polyfit(np.log(lags), np.log(moves), 1)[0]
    assert result["hurst"] == pytest.approx(slope, rel=1e-10) and result["stat"] == result["hurst"]
    np.testing.assert_array_equal(result["lags"], lags)
    np.testing.assert_allclose(result["typical_move"], moves)
    assert stats_tests.hurst_exponent(levels * 40 + 7, max_lag=30)["hurst"] == pytest.approx(slope, rel=1e-8)
    assert stats_tests.hurst_exponent(-levels, max_lag=30)["hurst"] == pytest.approx(slope, rel=1e-8)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("lag", [2, 5, 16])
def test_variance_ratio_matches_its_definition(seed, lag):
    levels = data.random_walk(500, seed=seed).to_numpy() + 0.3 * np.arange(500)     # with a drift
    result = stats_tests.variance_ratio_test(levels, lag=lag)
    changes = np.diff(levels)
    n_changes, drift = len(changes), np.diff(levels).mean()
    one_step = ((changes - drift) ** 2).sum() / (n_changes - 1)
    # Every overlapping lag-step change, minus the drift it should have had.
    q_step = np.array([levels[start + lag] - levels[start] - lag * drift for start in range(n_changes - lag + 1)])
    unbiased_divisor = lag * (n_changes - lag + 1) * (1 - lag / n_changes)
    expected_ratio = (q_step**2).sum() / unbiased_divisor / one_step
    assert result["variance_ratio"] == pytest.approx(expected_ratio, rel=1e-10)
    assert result["p_value"] == pytest.approx(2 * scipy_stats.norm.sf(abs(result["stat"])))
    assert result["p_value_homoskedastic"] == pytest.approx(2 * scipy_stats.norm.sf(abs(result["z_homoskedastic"])))
    # Units and a constant drift don't change the ratio.
    moved = stats_tests.variance_ratio_test(levels * 12 - 400 + 5.0 * np.arange(500), lag=lag)
    assert moved["variance_ratio"] == pytest.approx(expected_ratio, rel=1e-8)
    assert moved["stat"] == pytest.approx(result["stat"], rel=1e-6)


@pytest.mark.parametrize("seed", SEEDS)
def test_variance_ratio_at_lag_two_is_one_plus_the_first_autocorrelation(seed):
    changes = ar1_series(4000, persistence=[-0.5, -0.2, 0.0, 0.3, 0.6][seed % 5], seed=seed)
    ratio = stats_tests.variance_ratio_test(changes.cumsum(), lag=2)["variance_ratio"]
    assert ratio == pytest.approx(1 + pd.Series(changes).autocorr(1), abs=0.01)


def test_variance_ratio_z_scores_are_standard_normal_under_a_random_walk():
    results = [stats_tests.variance_ratio_test(walk, lag=5) for walk in random_walks(500, 400, seed=31)]
    for key in ("stat", "z_homoskedastic"):
        z_scores = np.array([result[key] for result in results])
        assert abs(z_scores.mean()) < 0.2 and 0.85 < z_scores.std() < 1.15, (key, z_scores.mean(), z_scores.std())
    assert 0.02 <= np.mean([result["rejects_null"] for result in results]) <= 0.09


def test_only_the_robust_variance_ratio_survives_changing_volatility():
    rejections = {"robust": [], "homoskedastic": []}
    for seed in range(300):
        rng = np.random.default_rng(4000 + seed)
        # Still a random walk (no step predicts the next), but volatility clusters: calm stretches and wild ones.
        volatility = np.exp(ar1_series(600, 0.97, seed=seed) * 0.5)
        result = stats_tests.variance_ratio_test((rng.normal(0, 1, 600) * volatility).cumsum(), lag=5)
        rejections["robust"].append(result["p_value"] < 0.05)
        rejections["homoskedastic"].append(result["p_value_homoskedastic"] < 0.05)
    assert np.mean(rejections["robust"]) <= 0.10, np.mean(rejections["robust"])
    assert np.mean(rejections["homoskedastic"]) > np.mean(rejections["robust"])


def test_variance_ratio_detects_reversion_and_momentum():
    for seed in range(15):
        reverting = stats_tests.variance_ratio_test(ar1_series(1500, -0.3, seed).cumsum(), lag=4)
        trending = stats_tests.variance_ratio_test(ar1_series(1500, 0.3, seed).cumsum(), lag=4)
        assert reverting["variance_ratio"] < 1 and reverting["rejects_null"] and reverting["stat"] < 0
        assert trending["variance_ratio"] > 1 and trending["rejects_null"] and trending["stat"] > 0
    with pytest.raises(ValueError):
        stats_tests.variance_ratio_test(data.random_walk(40, seed=0), lag=25)
    for bad_lag in (1, 0, 2.5):
        with pytest.raises(ValueError):
            stats_tests.variance_ratio_test(data.random_walk(200, seed=0), lag=bad_lag)


# ---------------------------------------------------------------------------
# Checks on returns: Ljung-Box and Jarque-Bera
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("lags", [1, 4, 12])
def test_ljung_box_matches_its_formula(seed, lags):
    values = ar1_series(300, 0.2, seed)
    result = stats_tests.ljung_box_test(values, lags=lags)
    centred = values - values.mean()
    autocorrelations = [(centred[gap:] * centred[:-gap]).sum() / (centred**2).sum() for gap in range(1, lags + 1)]
    n_values = len(values)
    statistic = n_values * (n_values + 2) * sum(rho**2 / (n_values - gap) for gap, rho in enumerate(autocorrelations, start=1))
    assert result["stat"] == pytest.approx(statistic, rel=1e-9)
    assert result["p_value"] == pytest.approx(scipy_stats.chi2.sf(statistic, lags), rel=1e-9, abs=1e-300)
    assert result["lags"] == lags


def test_ljung_box_is_calibrated_and_has_power():
    white_noise = np.random.default_rng(41).normal(0, 1, (400, 300))
    assert 0.02 <= rejection_rate(stats_tests.ljung_box_test, white_noise, lags=10) <= 0.09
    assert rejection_rate(stats_tests.ljung_box_test, [ar1_series(300, 0.3, seed) for seed in range(40)], lags=10) >= 0.95
    assert stats_tests.ljung_box_test(white_noise[0])["lags"] == math.ceil(12 * (300 / 100) ** 0.25)
    for bad_lags in (0, 300, 2.0):
        with pytest.raises(ValueError):
            stats_tests.ljung_box_test(white_noise[0], lags=bad_lags)


@pytest.mark.parametrize("seed", SEEDS)
def test_jarque_bera_matches_its_formula(seed):
    values = np.random.default_rng(seed).standard_t(df=5, size=800) * 3 + 2
    result = stats_tests.normality_test(values)
    skew, kurtosis = scipy_stats.skew(values), scipy_stats.kurtosis(values, fisher=False)
    statistic = len(values) / 6 * (skew**2 + (kurtosis - 3) ** 2 / 4)
    assert result["stat"] == pytest.approx(statistic, rel=1e-9)
    assert result["p_value"] == pytest.approx(scipy_stats.chi2.sf(statistic, 2), rel=1e-9, abs=1e-300)
    assert result["skew"] == pytest.approx(skew) and result["excess_kurtosis"] == pytest.approx(kurtosis - 3)
    moved = stats_tests.normality_test(values * 100 - 5)
    assert moved["stat"] == pytest.approx(statistic, rel=1e-6)
    assert stats_tests.normality_test(-values)["skew"] == pytest.approx(-skew)


def test_jarque_bera_accepts_normal_data_and_rejects_fat_tails():
    rng = np.random.default_rng(51)
    assert rejection_rate(stats_tests.normality_test, rng.normal(0, 1, (400, 500))) <= 0.08
    assert rejection_rate(stats_tests.normality_test, rng.standard_t(df=3, size=(40, 1000))) >= 0.95
    lopsided = stats_tests.normality_test(rng.exponential(1.0, 2000))
    assert lopsided["rejects_null"] and lopsided["skew"] > 1 and lopsided["excess_kurtosis"] > 1


# ---------------------------------------------------------------------------
# Lead and lag: Granger causality
# ---------------------------------------------------------------------------


def led_pair(n_steps: int, weight: float, seed: int, delay: int = 1):
    """Two noise series. The target also gets `weight` times the driver's value `delay` rows earlier."""
    generator = np.random.default_rng(seed)
    driver, target = generator.normal(0, 1, n_steps), generator.normal(0, 1, n_steps)
    target[delay:] += weight * driver[:-delay]
    return target, driver


def granger_rejection_rate(pairs, **arguments) -> float:
    return float(np.mean([stats_tests.granger_causality_test(target, driver, **arguments)["rejects_null"] for target, driver in pairs]))


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("lags", [1, 3])
def test_granger_matches_two_regressions_done_by_hand(seed, lags):
    target, driver = led_pair(300, 0.2, seed)
    result = stats_tests.granger_causality_test(target, driver, lags=lags)
    rows = np.arange(lags, len(target))
    constant = np.ones((len(rows), 1))
    own_past = np.column_stack([target[rows - gap] for gap in range(1, lags + 1)])
    driver_past = np.column_stack([driver[rows - gap] for gap in range(1, lags + 1)])

    def squared_errors(columns):
        weights = np.linalg.lstsq(columns, target[rows], rcond=None)[0]
        return float(((target[rows] - columns @ weights) ** 2).sum())

    errors_without = squared_errors(np.hstack([constant, own_past]))
    errors_with = squared_errors(np.hstack([constant, own_past, driver_past]))
    spare_rows = len(rows) - (2 * lags + 1)
    statistic = ((errors_without - errors_with) / lags) / (errors_with / spare_rows)
    assert result["stat"] == pytest.approx(statistic, rel=1e-8)
    assert result["p_value"] == pytest.approx(scipy_stats.f.sf(statistic, lags, spare_rows), rel=1e-8, abs=1e-300)
    total_squares = ((target[rows] - target[rows].mean()) ** 2).sum()
    assert result["extra_r_squared"] == pytest.approx((errors_without - errors_with) / total_squares, rel=1e-8)
    assert result["lags"] == lags


def test_granger_is_calibrated_and_has_power():
    generator = np.random.default_rng(43)
    unrelated = [(generator.normal(0, 1, 300), generator.normal(0, 1, 300)) for _ in range(400)]
    assert 0.02 <= granger_rejection_rate(unrelated) <= 0.09
    led = [led_pair(300, 0.3, seed) for seed in range(40)]
    assert granger_rejection_rate(led) >= 0.95
    # The lead runs one way only: the target's past says nothing about the driver.
    assert granger_rejection_rate([(driver, target) for target, driver in led]) <= 0.15
    # A lead of 2 rows is invisible with 1 lag and found with 2.
    slow = [led_pair(300, 0.3, seed, delay=2) for seed in range(40)]
    assert granger_rejection_rate(slow, lags=1) <= 0.15
    assert granger_rejection_rate(slow, lags=2) >= 0.95


def test_granger_on_price_levels_rejects_far_too_often():
    # Two unrelated random walks: the test is only valid on their changes.
    walks = random_walks(800, 300, seed=44)
    pairs = list(zip(walks[:400], walks[400:]))
    assert granger_rejection_rate(pairs) >= 0.10
    assert 0.02 <= granger_rejection_rate([(np.diff(first), np.diff(second)) for first, second in pairs]) <= 0.09


@pytest.mark.parametrize("seed", SEEDS)
def test_granger_ignores_units_and_input_type(seed):
    target, driver = led_pair(300, 0.2, seed)
    result = stats_tests.granger_causality_test(target, driver)
    rescaled = stats_tests.granger_causality_test(100 * target + 7, 0.01 * driver - 3)
    assert rescaled["stat"] == pytest.approx(result["stat"], rel=1e-6)
    assert rescaled["extra_r_squared"] == pytest.approx(result["extra_r_squared"], rel=1e-6)
    dates = pd.date_range("2024-01-01", periods=300, freq="D")
    from_series = stats_tests.granger_causality_test(pd.Series(target, index=dates), pd.Series(driver, index=dates))
    from_lists = stats_tests.granger_causality_test(list(target), list(driver))
    assert from_series["stat"] == result["stat"] == from_lists["stat"]
    assert {"stat", "p_value", "verdict"} <= set(result) and result["verdict"]


@pytest.mark.parametrize("position", ["target", "driver"])
@pytest.mark.parametrize("problem", ["nan", "infinite", "constant", "too short", "two columns", "empty"])
def test_granger_refuses_input_it_cannot_judge(position, problem):
    good, values = led_pair(200, 0.2, seed=1)
    values = values.copy()
    if problem == "nan":
        values[17] = np.nan
    elif problem == "infinite":
        values[17] = np.inf
    elif problem == "constant":
        values = np.full(200, 3.0)
    elif problem == "too short":
        values, good = values[:5], good[:5]
    elif problem == "two columns":
        values = values.reshape(100, 2)
    else:
        values = np.array([])
    arguments = (values, good) if position == "target" else (good, values)
    with pytest.raises(ValueError):
        stats_tests.granger_causality_test(*arguments)


# ---------------------------------------------------------------------------
# Multiple testing: Benjamini-Hochberg
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(40))
def test_benjamini_hochberg_matches_statsmodels_and_its_definition(seed):
    rng = np.random.default_rng(seed)
    n_tests = int(rng.integers(1, 60))
    p_values = np.concatenate([rng.uniform(0, 1, n_tests), rng.uniform(0, 0.01, int(rng.integers(0, 6)))])
    if seed % 4 == 0:
        p_values = np.round(p_values, 2)          # creates ties, and some exact 0s
    rng.shuffle(p_values)
    fdr = [0.01, 0.05, 0.1, 0.25][seed % 4]
    result = stats_tests.benjamini_hochberg(p_values, fdr=fdr)
    reference_reject, reference_adjusted, _, _ = multipletests(p_values, alpha=fdr, method="fdr_bh")
    np.testing.assert_array_equal(result["reject"], reference_reject)
    np.testing.assert_allclose(result["adjusted_p_values"], reference_adjusted, rtol=1e-12)

    # The definition: the largest k whose k-th smallest p-value is at most k / m * fdr.
    ordered = np.sort(p_values)
    passing = [rank for rank, p_value in enumerate(ordered, start=1) if p_value <= rank / len(ordered) * fdr]
    n_discoveries = max(passing) if passing else 0
    assert result["n_discoveries"] == n_discoveries == int(result["reject"].sum())
    if 0 < n_discoveries < len(ordered):
        # Kept p-values are the smallest ones.
        assert p_values[result["reject"]].max() <= p_values[~result["reject"]].min()
    np.testing.assert_array_equal(result["reject"], result["adjusted_p_values"] <= fdr)
    assert (result["adjusted_p_values"] >= p_values - 1e-15).all() and result["adjusted_p_values"].max() <= 1
    # Adjusting keeps the order of the p-values.
    order = np.argsort(p_values, kind="stable")
    assert (np.diff(result["adjusted_p_values"][order]) >= -1e-15).all()
    assert result["n_tests"] == len(p_values) and result["n_raw_significant"] == int((p_values < fdr).sum())
    assert result["expected_by_chance"] == pytest.approx(fdr * len(p_values))


def test_benjamini_hochberg_controls_the_false_discovery_rate():
    false_discovery_shares, power = [], []
    for seed in range(300):
        rng = np.random.default_rng(seed)
        # 80 tests where nothing is going on (p-values uniform) and 20 real effects (p-values tiny).
        p_values = np.concatenate([rng.uniform(0, 1, 80), rng.beta(0.05, 5.0, 20)])
        reject = stats_tests.benjamini_hochberg(p_values, fdr=0.1)["reject"]
        false_discovery_shares.append(reject[:80].sum() / max(reject.sum(), 1))
        power.append(reject[80:].mean())
    # The promise: on average at most fdr of what you keep is a fluke (here at most 0.1 * 80 / 100 = 0.08).
    assert np.mean(false_discovery_shares) <= 0.10, np.mean(false_discovery_shares)
    assert np.mean(power) > 0.5


def test_benjamini_hochberg_edge_cases_and_bad_input():
    assert list(stats_tests.benjamini_hochberg([0.03], fdr=0.05)["reject"]) == [True]
    assert list(stats_tests.benjamini_hochberg([0.07], fdr=0.05)["reject"]) == [False]
    everything = stats_tests.benjamini_hochberg([0.0, 0.0, 0.0])
    assert everything["reject"].all() and (everything["adjusted_p_values"] == 0).all()
    nothing = stats_tests.benjamini_hochberg([1.0, 1.0, 0.9])
    assert not nothing["reject"].any() and nothing["n_discoveries"] == 0
    # The classic trap: 0.04 alone would pass at 5%, but not as the best of 20.
    assert not stats_tests.benjamini_hochberg([0.04] + [0.5] * 19)["reject"].any()
    from_series = stats_tests.benjamini_hochberg(pd.Series([0.001, 0.8, 0.02], index=["x", "y", "z"]))
    assert list(from_series["reject"]) == [True, False, True]
    for bad_p_values in ([], [0.5, np.nan], [-0.1, 0.5], [0.5, 1.2], [[0.1, 0.2]]):
        with pytest.raises(ValueError):
            stats_tests.benjamini_hochberg(bad_p_values)
    for bad_fdr in (0, 1, -0.1, 1.5):
        with pytest.raises(ValueError):
            stats_tests.benjamini_hochberg([0.5], fdr=bad_fdr)


# ---------------------------------------------------------------------------
# Input handling shared by every test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("test", SINGLE_SERIES_TESTS, ids=lambda test: test.__name__)
def test_every_test_accepts_lists_arrays_and_series_alike(test):
    series = data.ou_process(300, half_life=20, seed=5)
    from_series, from_array, from_list = test(series), test(series.to_numpy()), test(list(series))
    assert from_series["stat"] == from_array["stat"] == from_list["stat"]
    assert isinstance(from_series["verdict"], str) and from_series["verdict"]
    assert {"stat", "p_value", "verdict"} <= set(from_series)
    # A date index changes nothing: only the order of the rows matters.
    dated = series.set_axis(pd.date_range("2024-01-01", periods=300, freq="D"))
    assert test(dated)["stat"] == from_series["stat"]


@pytest.mark.parametrize("test", SINGLE_SERIES_TESTS, ids=lambda test: test.__name__)
@pytest.mark.parametrize("problem", ["nan", "infinite", "constant", "straight line", "too short", "two columns", "empty"])
def test_every_test_refuses_input_it_cannot_judge(test, problem):
    values = data.random_walk(200, seed=1).to_numpy().copy()
    if problem == "nan":
        values[17] = np.nan
    elif problem == "infinite":
        values[17] = np.inf
    elif problem == "constant":
        values = np.full(200, 3.0)
    elif problem == "straight line":
        values = np.arange(200.0) * 0.5
    elif problem == "too short":
        values = values[:5]
    elif problem == "two columns":
        values = values.reshape(100, 2)
    else:
        values = np.array([])
    with pytest.raises(ValueError):
        test(values)


def test_battery_gives_one_row_per_asset_that_matches_the_single_tests():
    prices = pd.DataFrame({
        "walk": data.random_walk(600, seed=1),
        "reverting": data.ou_process(600, half_life=8, seed=2),
    })
    table = stats_tests.run_test_battery(prices)
    assert list(table.index) == ["walk", "reverting"]
    for asset in prices:
        assert table.loc[asset, "adf_p_value"] == pytest.approx(stats_tests.adf_test(prices[asset])["p_value"])
        assert table.loc[asset, "kpss_p_value"] == pytest.approx(stats_tests.kpss_test(prices[asset])["p_value"])
        assert table.loc[asset, "hurst"] == pytest.approx(stats_tests.hurst_exponent(prices[asset])["hurst"])
        assert table.loc[asset, "variance_ratio"] == pytest.approx(stats_tests.variance_ratio_test(prices[asset], lag=10)["variance_ratio"])
        assert table.loc[asset, "stationarity"] == stats_tests.stationarity_check(prices[asset])["quadrant"]
    assert table.loc["reverting", "stationarity"] == "stationary" and table.loc["reverting", "half_life"] == pytest.approx(8, rel=0.5)
    assert table.loc["walk", "stationarity"] != "stationary" and table.loc["walk", "half_life"] > 40
    assert stats_tests.run_test_battery(prices[["walk"]]).shape[0] == 1
    with pytest.raises(ValueError):
        stats_tests.run_test_battery(prices["walk"])
    with pytest.raises(ValueError):
        stats_tests.run_test_battery(prices.assign(broken=np.nan))
