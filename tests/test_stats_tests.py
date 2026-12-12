"""Tests for systematic.stats_tests, on fake data where we planted the answer.

Each test either checks a test FINDS an effect we planted (an OU spread, a
cointegrated pair) or checks it does NOT find one in a random walk or noise.
"""

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests

from systematic import data
from systematic import stats_tests as st


@pytest.fixture(scope="module")
def walk():
    return data.random_walk(1000, seed=1)


@pytest.fixture(scope="module")
def ou_spread():
    return data.ou_process(1000, half_life=20, seed=1)


def momentum_walk(n_steps, persistence=0.5, seed=0):
    """A walk whose steps are positively autocorrelated, so moves keep going the same way (H > 0.5)."""
    shocks = np.random.default_rng(seed).normal(size=n_steps)
    steps = np.zeros(n_steps)
    for step in range(1, n_steps):
        steps[step] = persistence * steps[step - 1] + shocks[step]
    return pd.Series(np.cumsum(steps))


# --- ADF, KPSS, quadrant -------------------------------------------------


def test_adf_rejects_unit_root_on_ou_but_not_on_random_walk(walk, ou_spread):
    assert st.adf_test(ou_spread)["rejects_null"]
    assert not st.adf_test(walk)["rejects_null"]


def test_kpss_rejects_stationarity_on_random_walk_but_not_on_ou(walk, ou_spread):
    assert st.kpss_test(walk)["rejects_null"]
    assert not st.kpss_test(ou_spread)["rejects_null"]


def test_kpss_flags_p_value_at_edge_of_table(walk):
    # A random walk's KPSS stat is far off the table, so the p-value is the 0.01 edge.
    result = st.kpss_test(walk)
    assert result["p_value_is_bound"] and result["p_value"] == pytest.approx(0.01)


def test_stationarity_check_quadrants(walk, ou_spread):
    assert st.stationarity_check(ou_spread)["quadrant"] == "stationary"
    assert st.stationarity_check(walk)["quadrant"] == "unit root"


def test_every_test_returns_stat_p_value_and_verdict(walk):
    for test in (st.adf_test, st.kpss_test, st.stationarity_check, st.hurst_exponent, st.variance_ratio_test):
        result = test(walk)
        assert {"stat", "p_value", "verdict"} <= result.keys()
        assert isinstance(result["verdict"], str) and len(result["verdict"]) > 20


# --- Engle-Granger and Johansen -----------------------------------------


def test_engle_granger_finds_planted_pair_and_hedge_ratio():
    pair = data.cointegrated_pair(1000, hedge_ratio=1.5, seed=0)
    result = st.engle_granger_test(pair["A"], pair["B"])
    assert result["rejects_null"]
    assert result["hedge_ratio"] == pytest.approx(1.5, abs=0.05)
    # The naive ADF p-value on an estimated spread is too optimistic (smaller).
    assert result["naive_adf_p_value"] < result["p_value"]
    assert isinstance(result["spread"], pd.Series) and len(result["spread"]) == 1000


def test_engle_granger_rejects_two_independent_random_walks():
    result = st.engle_granger_test(data.random_walk(1000, seed=3), data.random_walk(1000, seed=4))
    assert not result["rejects_null"]


def planted_three_asset_system(n_steps=2000):
    """B and C are independent random walks; A = B + 0.5 C + an OU spread. So exactly one stationary mix."""
    price_b = data.random_walk(n_steps, seed=5)
    price_c = data.random_walk(n_steps, seed=6)
    spread = data.ou_process(n_steps, half_life=10, seed=7)
    return pd.DataFrame({"A": price_b + 0.5 * price_c + spread, "B": price_b, "C": price_c})


def test_johansen_finds_rank_one_and_hedge_weights_on_planted_system():
    result = st.johansen_test(planted_three_asset_system())
    assert result["rank"] == 1
    # True hedge portfolio: 1 A, -1 B, -0.5 C.
    np.testing.assert_allclose(result["hedge_weights"].to_numpy(), [1.0, -1.0, -0.5], atol=0.15)


def test_johansen_finds_rank_zero_on_independent_walks():
    walks = pd.DataFrame({name: data.random_walk(2000, seed=seed) for seed, name in enumerate("XYZ", start=20)})
    assert st.johansen_test(walks)["rank"] == 0


# --- Hurst and variance ratio --------------------------------------------


def test_hurst_orders_ou_below_random_walk_below_momentum():
    hurst_ou = st.hurst_exponent(data.ou_process(2000, half_life=20, seed=1))["hurst"]
    hurst_walk = st.hurst_exponent(data.random_walk(2000, seed=1))["hurst"]
    hurst_momentum = st.hurst_exponent(momentum_walk(2000, persistence=0.8, seed=1))["hurst"]
    assert hurst_ou < 0.45
    # Random walk near 0.5, NOT near 1.0 (the "times 2" bug would give about 1.0).
    assert 0.4 < hurst_walk < 0.6
    assert hurst_ou < hurst_walk < hurst_momentum
    assert hurst_momentum > 0.55


def test_variance_ratio_near_one_on_random_walk_and_below_one_on_ou():
    walk_result = st.variance_ratio_test(data.random_walk(5000, seed=0), lag=10)
    ou_result = st.variance_ratio_test(data.ou_process(5000, half_life=20, seed=0), lag=10)
    assert walk_result["variance_ratio"] == pytest.approx(1.0, abs=0.1)
    assert not walk_result["rejects_null"]
    assert ou_result["variance_ratio"] < 0.9 and ou_result["rejects_null"]


def test_variance_ratio_robust_z_matches_homoskedastic_z_on_constant_volatility():
    # With constant volatility the two z-scores estimate the same thing, so they must agree.
    # (If the n factor in delta_j were mishandled they'd differ by about sqrt(5000) = 70x.)
    result = st.variance_ratio_test(data.random_walk(5000, seed=4), lag=5)
    assert result["stat"] == pytest.approx(result["z_homoskedastic"], rel=0.1, abs=0.05)


# --- Ljung-Box and normality --------------------------------------------


def test_ljung_box_finds_autocorrelation_only_when_planted():
    # At the 5% level about 1 noise seed in 20 rejects by pure luck; that's what 5% means. Seed 0 doesn't.
    noise = pd.Series(np.random.default_rng(0).normal(size=1000))
    autocorrelated = momentum_walk(1000, seed=5).diff().dropna()  # steps with 0.5 autocorrelation
    assert not st.ljung_box_test(noise)["rejects_null"]
    assert st.ljung_box_test(autocorrelated, lags=10)["rejects_null"]


def lead_lag_pair(n_rows, weight, seed=0):
    """Two noise series where each target value also gets `weight` times the driver's value one row earlier."""
    generator = np.random.default_rng(seed)
    driver = generator.normal(size=n_rows)
    target = generator.normal(size=n_rows)
    target[1:] += weight * driver[:-1]
    return pd.Series(target), pd.Series(driver)


def test_granger_finds_a_planted_lead_in_one_direction_only():
    target, driver = lead_lag_pair(1000, weight=0.3)
    driver_leads, target_leads = st.granger_causality_test(target, driver), st.granger_causality_test(driver, target)
    assert driver_leads["rejects_null"] and not target_leads["rejects_null"]
    assert {"stat", "p_value", "verdict"} <= driver_leads.keys() and len(driver_leads["verdict"]) > 20
    # Planted: the driver adds variance 0.3 ** 2 = 0.09 to a target of variance 1.09, a share of 0.083.
    assert driver_leads["extra_r_squared"] == pytest.approx(0.083, abs=0.03)
    assert target_leads["extra_r_squared"] < 0.01


def test_granger_ignores_moves_that_happen_in_the_same_row():
    # The two series share a shock in the same row and nothing else: correlated, but neither leads.
    generator = np.random.default_rng(1)
    shared = generator.normal(size=1000)
    first, second = shared + generator.normal(size=1000), shared + generator.normal(size=1000)
    assert np.corrcoef(first, second)[0, 1] > 0.4
    assert not st.granger_causality_test(first, second)["rejects_null"]


def test_granger_refuses_input_it_cannot_judge(walk):
    target, driver = lead_lag_pair(200, weight=0.3)
    with pytest.raises(ValueError, match="indexes"):
        st.granger_causality_test(target, driver.set_axis(range(5, 205)))
    with pytest.raises(ValueError, match="must match"):
        st.granger_causality_test(target.to_numpy(), driver.to_numpy()[:150])
    with pytest.raises(ValueError, match="lags"):
        st.granger_causality_test(target, driver, lags=2.5)
    with pytest.raises(ValueError, match="too many"):
        st.granger_causality_test(target, driver, lags=70)
    with pytest.raises(ValueError, match="same series"):
        st.granger_causality_test(target, 2 * target)


def test_normality_flags_fat_tails_but_not_a_bell_curve():
    random_generator = np.random.default_rng(6)
    bell_curve = random_generator.normal(size=2000)
    fat_tailed = random_generator.standard_t(df=3, size=2000)  # Student-t with 3 degrees of freedom: fat tails
    assert not st.normality_test(bell_curve)["rejects_null"]
    fat_result = st.normality_test(fat_tailed)
    assert fat_result["rejects_null"] and fat_result["excess_kurtosis"] > 1


# --- Multiple testing ---------------------------------------------------


def test_benjamini_hochberg_matches_statsmodels():
    random_generator = np.random.default_rng(7)
    p_values = np.concatenate([random_generator.uniform(size=90), random_generator.uniform(0, 0.002, size=10)])
    ours = st.benjamini_hochberg(p_values, fdr=0.05)
    reject, adjusted, _, _ = multipletests(p_values, alpha=0.05, method="fdr_bh")
    np.testing.assert_array_equal(ours["reject"], reject)
    np.testing.assert_allclose(ours["adjusted_p_values"], adjusted)
    assert ours["n_discoveries"] == reject.sum()


def test_benjamini_hochberg_keeps_nothing_from_pure_noise():
    p_values = np.random.default_rng(8).uniform(size=100)
    result = st.benjamini_hochberg(p_values, fdr=0.05)
    assert result["n_raw_significant"] > 0  # some pass by luck before correction...
    assert result["n_discoveries"] == 0  # ...but none survive it


def test_find_cointegrated_pairs_finds_planted_pair_among_noise():
    pair = data.cointegrated_pair(1000, hedge_ratio=1.5, seed=0)
    prices = pair.copy()
    for seed in range(3):
        prices[f"noise_{seed}"] = data.random_walk(1000, seed=100 + seed).to_numpy()
    pairs = st.find_cointegrated_pairs(prices, fdr=0.10)
    assert len(pairs) == 10  # 5 columns -> 5 * 4 / 2 pairs
    top_pair = pairs.iloc[0]
    assert (top_pair["asset_a"], top_pair["asset_b"]) == ("A", "B")
    assert top_pair["passes_fdr"] and top_pair["hedge_ratio"] == pytest.approx(1.5, abs=0.05)
    assert pairs["passes_fdr"].sum() == 1


# --- Battery ------------------------------------------------------------


def test_run_test_battery_one_row_per_column():
    prices = pd.DataFrame({"walk": data.random_walk(1000, seed=1), "ou": data.ou_process(1000, half_life=10, seed=9)})
    battery = st.run_test_battery(prices)
    assert list(battery.index) == ["walk", "ou"]
    assert battery.loc["ou", "stationarity"] == "stationary"
    assert battery.loc["walk", "stationarity"] == "unit root"
    assert battery.loc["ou", "half_life"] == pytest.approx(10, rel=0.4)


# --- Bad input ----------------------------------------------------------


def test_bad_input_raises_value_error(walk):
    with_gap = walk.copy()
    with_gap.iloc[10] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        st.adf_test(with_gap)
    with pytest.raises(ValueError, match="too short"):
        st.kpss_test(walk.iloc[:5])
    with pytest.raises(ValueError, match="constant"):
        st.hurst_exponent(pd.Series(np.ones(200)))
    with pytest.raises(ValueError, match="indexes"):
        st.engle_granger_test(walk, walk.reset_index(drop=True).set_axis(range(5, 1005)))
    with pytest.raises(ValueError, match="12"):
        st.johansen_test(pd.DataFrame({f"asset_{number}": data.random_walk(100, seed=number) for number in range(13)}))
    with pytest.raises(ValueError, match="NaN"):
        st.benjamini_hochberg([0.01, np.nan])


def test_degenerate_inputs_found_in_review_raise_clear_errors(walk):
    # Each of these used to crash with a numpy warning, a TypeError or "Singular matrix".
    straight_line = pd.Series(np.arange(1, 101))  # integer dtype, same step every row
    with pytest.raises(ValueError, match="straight line"):
        st.adf_test(straight_line)
    with pytest.raises(ValueError, match="straight line"):
        st.variance_ratio_test(straight_line)
    with pytest.raises(ValueError, match="max_lag"):
        st.hurst_exponent(walk, max_lag=1)
    with pytest.raises(ValueError, match="lag"):
        st.variance_ratio_test(walk, lag=2.5)
    with pytest.raises(ValueError, match="lags"):
        st.ljung_box_test(walk.diff().dropna(), lags=2.5)
    with pytest.raises(ValueError, match="never change"):
        st.johansen_test(pd.DataFrame({"moves": walk, "flat": 1.0}))
    with pytest.raises(ValueError, match="DataFrame"):
        st.johansen_test(walk)
    with pytest.raises(ValueError, match="fdr"):
        st.benjamini_hochberg([0.01, 0.2], fdr=2)


def test_battery_works_on_a_single_spread_with_dates():
    # The docstring promises "works for spreads too": one column, DatetimeIndex.
    spread = data.ou_process(500, half_life=10, seed=3)
    spread.index = pd.date_range("2024-01-01", periods=500, freq="D")
    battery = st.run_test_battery(spread.to_frame("spread"))
    assert list(battery.index) == ["spread"]
    assert battery.loc["spread", "stationarity"] == "stationary"


def test_johansen_refuses_zero_lagged_changes():
    # With k_ar_diff=0 statsmodels pairs today's change with today's level,
    # which makes the trace test reject too often. We refuse it outright.
    prices = data.etf_basket(500, seed=0)
    with pytest.raises(ValueError, match="k_ar_diff"):
        st.johansen_test(prices, k_ar_diff=0)
