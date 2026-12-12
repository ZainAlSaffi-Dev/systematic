"""Stress tests for the advanced modules: factors, kalman, vecm, overfitting, shrinkage.

These modules are statistics, so most checks are of two kinds:

1. **Formula**: recompute the number from its published formula, or with a
   second method (an eigen-decomposition by hand, recursive least squares,
   a brute-force loop), and compare.
2. **Calibration**: simulate data where the truth is known, hundreds of
   times, and check the claim the function makes. A "95% sure" must be wrong
   about 5% of the time. A shrinker must reduce the error on average. A
   filter must track a parameter that was planted.
"""

import itertools
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

from systematic import data
from systematic.advanced import factors, kalman, overfitting, shrinkage, vecm

SEEDS = range(8)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def factor_returns_table(seed: int, n_days: int = 500, n_assets: int = 20, n_factors: int = 2, strength: float = 1.0) -> pd.DataFrame:
    """Returns driven by `n_factors` shared factors plus each asset's own noise."""
    rng = np.random.default_rng(seed)
    loadings = rng.normal(0, 1, (n_assets, n_factors))
    shared = rng.normal(0, 1, (n_days, n_factors)) @ loadings.T * strength
    own_noise = rng.normal(0, 1, (n_days, n_assets))
    return pd.DataFrame(0.01 * (shared + own_noise), columns=[f"asset_{number}" for number in range(n_assets)])


def planted_pair(seed: int, n_rows: int = 800, hedge_ratio: float = 1.5, half_life: float = 6.0) -> pd.DataFrame:
    return data.cointegrated_pair(n_rows, hedge_ratio=hedge_ratio, half_life=half_life, seed=seed)


# ---------------------------------------------------------------------------
# factors.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_factors", [0, 1, 2, 4])
@pytest.mark.parametrize("seed", SEEDS)
def test_count_factors_finds_exactly_the_planted_number(seed, n_factors):
    returns = factor_returns_table(seed, n_days=600, n_assets=25, n_factors=max(n_factors, 1), strength=1.0 if n_factors else 0.0)
    found = factors.count_factors(returns)
    if n_factors == 0:
        assert found <= 1                                  # pure noise: at most one eigenvalue pokes over the edge by luck
    else:
        assert found == n_factors
    # The count reads the correlation matrix, so each asset's own volatility or units can't change it.
    assert factors.count_factors(returns * np.linspace(0.1, 50, 25)) == found
    assert factors.count_factors(returns[list(reversed(returns.columns))]) == found


def test_count_factors_rarely_sees_a_factor_in_pure_noise():
    rng = np.random.default_rng(0)
    false_alarms = [factors.count_factors(pd.DataFrame(rng.normal(0, 1, (300, 30)))) > 0 for _ in range(150)]
    assert np.mean(false_alarms) < 0.15, np.mean(false_alarms)
    # The edge itself: more days pulls it down to 1, more assets pushes it up.
    assert factors.marchenko_pastur_edge(10, 10**9) == pytest.approx(1.0, abs=1e-3)
    assert factors.marchenko_pastur_edge(100, 100) == pytest.approx(4.0)
    assert factors.marchenko_pastur_edge(50, 200) == pytest.approx((1 + math.sqrt(0.25)) ** 2)
    assert factors.marchenko_pastur_edge(50, 200, noise_variance=3.0) == pytest.approx(3 * 2.25)
    assert factors.marchenko_pastur_edge(60, 200) > factors.marchenko_pastur_edge(50, 200) > factors.marchenko_pastur_edge(50, 400)
    for bad_arguments in ((0, 100), (10, 0), (10, 100, 0.0), (10, 100, -1.0)):
        with pytest.raises(ValueError):
            factors.marchenko_pastur_edge(*bad_arguments)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("n_factors", [0, 1, 3, 7])
def test_pca_residuals_match_a_singular_value_decomposition(seed, n_factors):
    returns = factor_returns_table(seed, n_days=300, n_assets=8, n_factors=2)
    residuals = factors.pca_residuals(returns, n_factors)
    assert residuals.index.equals(returns.index) and list(residuals.columns) == list(returns.columns)

    # Second method: standardise, take the SVD, drop the top `n_factors` directions, undo the standardising.
    standardised = ((returns - returns.mean()) / returns.std()).to_numpy()
    left, sizes, right = np.linalg.svd(standardised, full_matrices=False)
    kept = (left[:, n_factors:] * sizes[n_factors:]) @ right[n_factors:]
    np.testing.assert_allclose(residuals, kept * returns.std().to_numpy(), atol=1e-12)

    if n_factors == 0:
        np.testing.assert_allclose(residuals, returns - returns.mean(), atol=1e-14)
    else:
        # What was removed is perpendicular to what is left, column by column in standardised units.
        removed = standardised - residuals.to_numpy() / returns.std().to_numpy()
        np.testing.assert_allclose(removed.T @ (residuals.to_numpy() / returns.std().to_numpy()), 0, atol=1e-9)
    np.testing.assert_allclose(residuals.mean(), 0, atol=1e-12)
    # Each factor removed takes one direction out of the 8 the assets can move in.
    assert np.linalg.matrix_rank(residuals.to_numpy(), tol=1e-10) == 8 - n_factors
    # Removing more factors can only leave less behind.
    if n_factors < 7:
        assert (factors.pca_residuals(returns, n_factors + 1).var() <= residuals.var() + 1e-15).all()
    # Quoting one asset in different units rescales its own residual and touches no other asset.
    rescaled = returns.copy()
    rescaled["asset_3"] = rescaled["asset_3"] * 40
    rescaled_residuals = factors.pca_residuals(rescaled, n_factors)
    np.testing.assert_allclose(rescaled_residuals["asset_3"], residuals["asset_3"] * 40, atol=1e-11)
    np.testing.assert_allclose(rescaled_residuals.drop(columns="asset_3"), residuals.drop(columns="asset_3"), atol=1e-12)


@pytest.mark.parametrize("seed", range(4))
def test_eigenportfolio_signal_matches_one_window_at_a_time_and_never_looks_ahead(seed):
    returns = factor_returns_table(seed, n_days=160, n_assets=6, n_factors=1)
    prices = 100 * np.exp(returns.cumsum())
    window, n_factors = 40, 1
    signal = factors.eigenportfolio_signal(prices, n_factors, window=window)
    assert signal.index.equals(prices.index) and list(signal.columns) == list(prices.columns)
    assert signal.iloc[:window].isna().all().all() and signal.iloc[window:].notna().all().all()

    log_returns = np.log(prices).diff()
    for row in (window, window + 1, 97, 159):
        # The signal on row t is built from the `window` returns ending on row t.
        window_residuals = factors.pca_residuals(log_returns.iloc[row - window + 1: row + 1], n_factors)
        level = window_residuals.cumsum()
        np.testing.assert_allclose(signal.iloc[row], (level.iloc[-1] - level.mean()) / level.std(), atol=1e-10)

    for cut in (60, 120):
        pd.testing.assert_frame_equal(factors.eigenportfolio_signal(prices.iloc[:cut], n_factors, window=window), signal.iloc[:cut])
    # Log returns ignore the units of each price, so the signal does too.
    pd.testing.assert_frame_equal(factors.eigenportfolio_signal(prices * np.linspace(0.01, 900, 6), n_factors, window=window), signal, atol=1e-8)
    # A z-score inside a window of w points can't exceed (w - 1) / sqrt(w).
    assert signal.abs().max().max() <= (window - 1) / math.sqrt(window) + 1e-9
    for bad_call in (
        lambda: factors.eigenportfolio_signal(prices, 6, window=window),
        lambda: factors.eigenportfolio_signal(prices, 1, window=3),
        lambda: factors.eigenportfolio_signal(prices, 1, window=160),
        lambda: factors.eigenportfolio_signal(prices - 200, 1, window=window),
        lambda: factors.eigenportfolio_signal(prices.mask(prices > prices.quantile(0.99)), 1, window=window),
    ):
        with pytest.raises(ValueError):
            bad_call()


def test_eigenportfolio_signal_sees_each_assets_own_mispricing():
    correlations, next_move_correlations = [], []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        n_days, n_assets = 400, 8
        market = rng.normal(0, 0.01, n_days).cumsum()
        # Each log price = its share of the market + its own mean-reverting mispricing.
        mispricing = np.column_stack([data.ou_process(n_days, half_life=8, vol=0.004, seed=seed * 50 + asset).to_numpy() for asset in range(n_assets)])
        prices = pd.DataFrame(100 * np.exp(np.outer(market, rng.uniform(0.7, 1.3, n_assets)) + mispricing))
        signal = factors.eigenportfolio_signal(prices, n_factors=1, window=60)
        valid = signal.notna().all(axis=1).to_numpy()
        correlations.append(np.corrcoef(signal.to_numpy()[valid].ravel(), mispricing[valid].ravel())[0, 1])
        # A high signal means "this asset is expensive against the rest": it should fall next, relative to the market.
        next_move = pd.DataFrame(mispricing).diff().shift(-1).to_numpy()[valid][:-1].ravel()
        next_move_correlations.append(np.corrcoef(signal.to_numpy()[valid][:-1].ravel(), next_move)[0, 1])
    assert min(correlations) > 0.25, correlations
    assert max(next_move_correlations) < 0 and np.mean(next_move_correlations) < -0.05, next_move_correlations


# ---------------------------------------------------------------------------
# kalman.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_kalman_with_a_frozen_ratio_is_recursive_least_squares(seed):
    pair = planted_pair(seed, n_rows=300)
    # delta close to 0 says "the ratio never changes". The filter then has to agree with ordinary
    # least squares on the rows seen so far (plus the tiny pull to 0 from its starting belief).
    result = kalman.kalman_hedge_ratio(pair["A"], pair["B"], delta=1e-13, observation_noise=1.0)
    design = np.column_stack([pair["B"], np.ones(len(pair))])
    for row in (2, 10, 80, 299):
        seen = slice(0, row + 1)
        least_squares = np.linalg.solve(design[seen].T @ design[seen] + np.eye(2) / 10_000.0, design[seen].T @ pair["A"].to_numpy()[seen])
        np.testing.assert_allclose(result[["hedge_ratio", "intercept"]].iloc[row], least_squares, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("seed", SEEDS)
def test_kalman_outputs_are_consistent_and_use_no_future_rows(seed):
    pair = planted_pair(seed, n_rows=400).set_axis(pd.date_range("2024-01-01", periods=400, freq="D"))
    result = kalman.kalman_hedge_ratio(pair["A"], pair["B"], delta=1e-4, observation_noise=2.0)
    assert result.index.equals(pair.index) and list(result.columns) == ["hedge_ratio", "intercept", "spread", "spread_std"]
    assert np.isfinite(result.to_numpy()).all()
    # The spread on row t is A minus the forecast made with the ratio from row t-1: a surprise, not a fitted residual.
    forecast = result["hedge_ratio"].shift(1) * pair["B"] + result["intercept"].shift(1)
    np.testing.assert_allclose(result["spread"].iloc[1:], (pair["A"] - forecast).iloc[1:], atol=1e-8)
    assert result["spread"].iloc[0] == pair["A"].iloc[0]         # before any data the forecast is 0
    # A surprise is never expected to be smaller than the measurement noise alone.
    assert (result["spread_std"] >= math.sqrt(2.0) - 1e-12).all()
    for cut in (50, 250):
        pd.testing.assert_frame_equal(kalman.kalman_hedge_ratio(pair["A"].iloc[:cut], pair["B"].iloc[:cut], delta=1e-4, observation_noise=2.0), result.iloc[:cut])
    wrecked = pair.copy()
    wrecked.iloc[250:] = wrecked.iloc[250:] * 2 + 30
    pd.testing.assert_frame_equal(kalman.kalman_hedge_ratio(wrecked["A"], wrecked["B"], delta=1e-4, observation_noise=2.0).iloc[:250], result.iloc[:250])


def test_kalman_surprises_are_sized_correctly_when_the_model_is_true():
    spread_ratios, tracking_errors = [], []
    for seed in range(30):
        rng = np.random.default_rng(seed)
        n_rows, delta, observation_noise = 1500, 1e-4, 0.5
        # Simulate exactly the world the filter assumes: ratio and intercept drift slowly, A is observed with noise.
        true_ratio = 1.0 + rng.normal(0, math.sqrt(delta), n_rows).cumsum()
        true_intercept = 5.0 + rng.normal(0, math.sqrt(delta), n_rows).cumsum()
        price_b = pd.Series(50 + rng.normal(0, 1, n_rows).cumsum() * 0.5)
        price_a = true_ratio * price_b + true_intercept + rng.normal(0, math.sqrt(observation_noise), n_rows)
        result = kalman.kalman_hedge_ratio(price_a, price_b, delta=delta, observation_noise=observation_noise)
        standardised = (result["spread"] / result["spread_std"]).iloc[200:]
        spread_ratios.append(standardised.std())
        assert abs(standardised.mean()) < 0.2
        tracking_errors.append(np.abs(result["hedge_ratio"] - true_ratio).iloc[200:].mean())
    # spread_std is the filter's own claim about how big a surprise should be. It has to be right: ratio near 1.
    assert np.mean(spread_ratios) == pytest.approx(1.0, abs=0.05), np.mean(spread_ratios)
    assert np.mean(tracking_errors) < 0.05


@pytest.mark.parametrize("seed", SEEDS)
def test_kalman_delta_sets_how_fast_the_ratio_adapts(seed):
    rng = np.random.default_rng(seed)
    price_b = pd.Series(100 + rng.normal(0, 1, 800).cumsum())
    true_ratio = np.where(np.arange(800) < 400, 1.0, 1.5)        # the ratio jumps half way
    price_a = pd.Series(true_ratio * price_b + rng.normal(0, 0.5, 800))
    slow = kalman.kalman_hedge_ratio(price_a, price_b, delta=1e-7)
    fast = kalman.kalman_hedge_ratio(price_a, price_b, delta=1e-3)
    # After the jump the fast filter is forecasting A correctly again within a few rows; the slow one is still
    # far off 100 rows later. (Compare forecasts, not ratios: over a short stretch a wrong ratio can be hidden
    # by a wrong intercept, so only the forecast of A is pinned down.)
    assert fast["spread"].iloc[410:500].abs().mean() < 0.2 * slow["spread"].iloc[410:500].abs().mean()
    assert abs(fast["hedge_ratio"].iloc[450] * price_b.iloc[450] + fast["intercept"].iloc[450] - 1.5 * price_b.iloc[450]) < 3.0
    # Before the jump, where the ratio is constant, the slow filter is the steadier one.
    assert slow["hedge_ratio"].iloc[200:400].std() < fast["hedge_ratio"].iloc[200:400].std()
    for bad_call in (
        lambda: kalman.kalman_hedge_ratio(price_a, price_b, delta=0),
        lambda: kalman.kalman_hedge_ratio(price_a, price_b, delta=-1e-4),
        lambda: kalman.kalman_hedge_ratio(price_a, price_b, observation_noise=0),
        lambda: kalman.kalman_hedge_ratio(price_a, price_b.iloc[:-1]),
        lambda: kalman.kalman_hedge_ratio(price_a.iloc[:2], price_b.iloc[:2]),
        lambda: kalman.kalman_hedge_ratio(price_a.to_frame(), price_b),
        lambda: kalman.kalman_hedge_ratio(price_a.where(price_a.index != 7), price_b),
    ):
        with pytest.raises(ValueError):
            bad_call()


# ---------------------------------------------------------------------------
# vecm.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_vecm_recovers_the_planted_relation_and_who_does_the_adjusting(seed):
    hedge_ratio = 0.8 + 0.3 * seed
    prices = planted_pair(seed, n_rows=1200, hedge_ratio=hedge_ratio, half_life=6.0)
    fit = vecm.fit_vecm(prices, rank=1)
    portfolio = fit["hedge_portfolios"]["relation_1"]
    assert portfolio["B"] / portfolio["A"] == pytest.approx(-hedge_ratio, rel=0.03)
    # The spread the model reports is the portfolio's value plus its constant, and it sits around 0.
    np.testing.assert_allclose(fit["spreads"]["relation_1"], prices @ portfolio + fit["constants"]["relation_1"], atol=1e-9)
    assert abs(fit["spreads"]["relation_1"].mean()) < 0.5 * fit["spreads"]["relation_1"].std()
    assert fit["spreads"].index.equals(prices.index)
    # In this data B wanders freely and A is pulled back to it. So A has the big adjustment speed, with the sign
    # that CLOSES the gap, and B's is about 0. Half-life 6 means about 11% of the gap closes per step.
    speeds = fit["adjustment_speeds"]["relation_1"] * portfolio["A"]          # per unit of (A - ratio * B)
    assert speeds["A"] == pytest.approx(-(1 - 0.5 ** (1 / 6.0)), abs=0.06)
    assert abs(speeds["B"]) < 0.03


def test_vecm_picks_the_right_rank_on_its_own():
    ranks = {"pair": [], "walks": [], "stationary": []}
    for seed in range(40):
        ranks["pair"].append(vecm.fit_vecm(planted_pair(seed, n_rows=1000))["rank"])
        walks = pd.DataFrame({"x": data.random_walk(1000, seed=seed), "y": data.random_walk(1000, seed=seed + 500)})
        ranks["walks"].append(vecm.fit_vecm(walks)["rank"])
        stationary = pd.DataFrame({"x": data.ou_process(1000, half_life=5, mean=100, seed=seed), "y": data.ou_process(1000, half_life=5, mean=50, seed=seed + 500)})
        ranks["stationary"].append(vecm.fit_vecm(stationary)["rank"])
    # A good pair must come out as rank 1, not as "both prices are stationary" (rank 2).
    assert np.mean(np.array(ranks["pair"]) == 1) >= 0.85, np.bincount(ranks["pair"], minlength=3)
    assert np.mean(np.array(ranks["walks"]) == 0) >= 0.85, np.bincount(ranks["walks"], minlength=3)
    assert np.mean(np.array(ranks["stationary"]) == 2) >= 0.9, np.bincount(ranks["stationary"], minlength=3)

    nothing = vecm.fit_vecm(pd.DataFrame({"x": data.random_walk(500, seed=1), "y": data.random_walk(500, seed=2)}), rank=0)
    assert nothing["rank"] == 0 and nothing["spreads"].shape == (500, 0) and nothing["hedge_portfolios"].shape == (2, 0)
    prices = planted_pair(0)
    for bad_call in (
        lambda: vecm.fit_vecm(prices, rank=3),
        lambda: vecm.fit_vecm(prices, rank=-1),
        lambda: vecm.fit_vecm(prices, rank=1.0),
        lambda: vecm.fit_vecm(prices, k_ar_diff=-1),
        lambda: vecm.fit_vecm(prices, signif=0.2),
        lambda: vecm.fit_vecm(prices.iloc[:20]),
        lambda: vecm.fit_vecm(prices["A"]),
        lambda: vecm.fit_vecm(prices.assign(flat=3.0)),
        lambda: vecm.fit_vecm(prices.mask(prices > prices.quantile(0.99))),
    ):
        with pytest.raises(ValueError):
            bad_call()


@pytest.mark.parametrize("seed", range(4))
def test_error_correction_signal_is_a_rolling_fit_with_no_future_rows(seed):
    prices = planted_pair(seed, n_rows=220).set_axis(pd.date_range("2024-01-01", periods=220, freq="D"))
    window = 120
    signal = vecm.error_correction_signal(prices, rank=1, window=window)
    assert signal.index.equals(prices.index) and list(signal.columns) == ["A", "B"]
    assert signal.iloc[: window - 1].isna().all().all() and signal.iloc[window - 1:].notna().all().all()
    for row in (window - 1, 170, 219):
        # Refit on exactly the window ending at this row: expected move = adjustment speeds times today's spread.
        fit = vecm.fit_vecm(prices.iloc[row - window + 1: row + 1], rank=1)
        expected = fit["adjustment_speeds"].to_numpy() @ fit["spreads"].iloc[-1].to_numpy()
        np.testing.assert_allclose(signal.iloc[row], expected, atol=1e-8)
    pd.testing.assert_frame_equal(vecm.error_correction_signal(prices.iloc[:180], rank=1, window=window), signal.iloc[:180])
    for bad_call in (
        lambda: vecm.error_correction_signal(prices, rank=2, window=window),
        lambda: vecm.error_correction_signal(prices, rank=0, window=window),
        lambda: vecm.error_correction_signal(prices, rank=1, window=20),
        lambda: vecm.error_correction_signal(prices, rank=1, window=500),
    ):
        with pytest.raises(ValueError):
            bad_call()


def test_error_correction_signal_predicts_the_direction_of_the_next_move():
    correlations = []
    for seed in range(6):
        prices = planted_pair(seed, n_rows=500, half_life=4.0)
        signal = vecm.error_correction_signal(prices, rank=1, window=200)
        next_move = prices.diff().shift(-1)
        valid = signal["A"].notna() & next_move["A"].notna()
        correlations.append(np.corrcoef(signal.loc[valid, "A"], next_move.loc[valid, "A"])[0, 1])
    # Most of A's next move is B's random step, which nothing can predict. The predictable part (the pull
    # back to the spread's mean) caps this correlation at about 0.16 for this data, before estimation error.
    assert min(correlations) > 0 and np.mean(correlations) > 0.07, correlations


# ---------------------------------------------------------------------------
# overfitting.py: Sharpe ratio statistics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(20))
def test_probabilistic_sharpe_matches_its_published_formula(seed):
    rng = np.random.default_rng(seed)
    pnl = rng.standard_t(df=5, size=int(rng.integers(30, 400))) * 0.01 + rng.uniform(-0.002, 0.004)
    benchmark = float(rng.choice([0.0, 0.05, -0.1]))
    sharpe = pnl.mean() / pnl.std(ddof=1)
    skew, kurtosis = scipy_stats.skew(pnl), scipy_stats.kurtosis(pnl, fisher=False)
    z_score = (sharpe - benchmark) * math.sqrt(len(pnl) - 1) / math.sqrt(1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2)
    result = overfitting.probabilistic_sharpe_ratio(pnl, benchmark_sharpe=benchmark)
    assert result == pytest.approx(scipy_stats.norm.cdf(z_score), rel=1e-10)
    assert 0 <= result <= 1
    # The Sharpe has no units: trading 100x the size changes nothing. The mirror-image PnL gets the mirror-image answer.
    assert overfitting.probabilistic_sharpe_ratio(pnl * 100, benchmark_sharpe=benchmark) == pytest.approx(result, rel=1e-9)
    assert overfitting.probabilistic_sharpe_ratio(-pnl) == pytest.approx(1 - overfitting.probabilistic_sharpe_ratio(pnl), abs=1e-12)
    # A higher bar is harder to clear.
    assert overfitting.probabilistic_sharpe_ratio(pnl, benchmark + 0.1) < result or result < 1e-12
    assert overfitting.probabilistic_sharpe_ratio(pd.Series(pnl)) == overfitting.probabilistic_sharpe_ratio(list(pnl))

    # Minimum track record length is the same formula solved for the number of rows.
    for confidence in (0.9, 0.95, 0.99):
        needed = overfitting.minimum_track_record_length(pnl, benchmark_sharpe=benchmark, confidence=confidence)
        if sharpe <= benchmark:
            assert needed == math.inf
        else:
            variance_term = 1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2
            reached = scipy_stats.norm.cdf((sharpe - benchmark) * math.sqrt(needed - 1) / math.sqrt(variance_term))
            assert reached == pytest.approx(confidence, abs=1e-9)
    if sharpe > benchmark:
        assert overfitting.minimum_track_record_length(pnl, benchmark, 0.99) > overfitting.minimum_track_record_length(pnl, benchmark, 0.9)
        # Enough rows already = PSR already above the bar, and the other way round.
        assert (len(pnl) >= overfitting.minimum_track_record_length(pnl, benchmark, 0.95)) == (result >= 0.95)


def test_probabilistic_sharpe_is_calibrated_when_there_is_no_edge():
    for label, draw in (("normal", lambda rng: rng.normal(0, 1, 250)), ("fat tails", lambda rng: rng.standard_t(4, 250)),
                        ("lopsided", lambda rng: rng.exponential(1.0, 250) - 1.0)):
        values = np.array([overfitting.probabilistic_sharpe_ratio(draw(np.random.default_rng(seed))) for seed in range(1500)])
        # With a true Sharpe of 0, "probability the Sharpe is above 0" should be spread evenly between 0 and 1.
        assert values.mean() == pytest.approx(0.5, abs=0.03), label
        assert 0.03 <= np.mean(values > 0.95) <= 0.075, (label, np.mean(values > 0.95))
        assert 0.03 <= np.mean(values < 0.05) <= 0.075, (label, np.mean(values < 0.05))


def test_deflated_sharpe_removes_the_luck_of_picking_the_best_of_many():
    best_psr, best_dsr = [], []
    for seed in range(300):
        trials = np.random.default_rng(seed).normal(0, 1, (250, 50))           # 50 strategies, none with any edge
        sharpes = trials.mean(axis=0) / trials.std(axis=0, ddof=1)
        best = trials[:, np.argmax(sharpes)]
        best_psr.append(overfitting.probabilistic_sharpe_ratio(best))
        best_dsr.append(overfitting.deflated_sharpe_ratio(best, n_trials=50))
    # The winner of 50 coin-flip strategies looks "95% convincing" most of the time if you ignore the 49 losers...
    assert np.mean(np.array(best_psr) > 0.95) > 0.8
    # ...and almost never once the selection is accounted for.
    assert np.mean(np.array(best_dsr) > 0.95) <= 0.06
    assert np.mean(best_dsr) == pytest.approx(0.5, abs=0.1)


@pytest.mark.parametrize("seed", SEEDS)
def test_deflated_sharpe_orders_and_limits(seed):
    pnl = np.random.default_rng(seed).normal(0.08, 1.0, 500)
    plain = overfitting.probabilistic_sharpe_ratio(pnl)
    assert overfitting.deflated_sharpe_ratio(pnl, n_trials=1) == pytest.approx(plain)
    previous = plain
    for n_trials in (2, 5, 20, 100, 10_000):
        deflated = overfitting.deflated_sharpe_ratio(pnl, n_trials=n_trials)
        assert deflated < previous and 0 <= deflated <= 1
        previous = deflated
    # If all the trials would have had the same Sharpe (spread 0), trying more of them costs nothing.
    assert overfitting.deflated_sharpe_ratio(pnl, n_trials=100, trials_sharpe_std=0.0) == pytest.approx(plain)
    assert overfitting.deflated_sharpe_ratio(pnl, n_trials=100, trials_sharpe_std=0.2) < overfitting.deflated_sharpe_ratio(pnl, n_trials=100, trials_sharpe_std=0.05)
    # The benchmark it deflates by is the expected best of N useless strategies. Check that against brute force.
    n_trials, spread = 30, 1 / math.sqrt(len(pnl) - 1)
    simulated_best = np.random.default_rng(seed).normal(0, spread, (20_000, n_trials)).max(axis=1).mean()
    sharpe = pnl.mean() / pnl.std(ddof=1)
    variance_term = 1 - scipy_stats.skew(pnl) * sharpe + (scipy_stats.kurtosis(pnl, fisher=False) - 1) / 4 * sharpe**2
    implied = scipy_stats.norm.cdf((sharpe - simulated_best) * math.sqrt(len(pnl) - 1) / math.sqrt(variance_term))
    assert overfitting.deflated_sharpe_ratio(pnl, n_trials=n_trials) == pytest.approx(implied, abs=0.02)


def test_sharpe_statistics_reject_pnl_they_cannot_judge():
    good = np.random.default_rng(0).normal(0.1, 1, 100)
    for bad_pnl in ([1.0, 2.0], [1.0, np.nan, 2.0, 3.0], [1.0, np.inf, 2.0, 3.0], [2.0, 2.0, 2.0, 2.0], np.ones((10, 2))):
        for function in (overfitting.probabilistic_sharpe_ratio, overfitting.minimum_track_record_length):
            with pytest.raises(ValueError):
                function(bad_pnl)
        with pytest.raises(ValueError):
            overfitting.deflated_sharpe_ratio(bad_pnl, n_trials=5)
    for bad_trials in (0, -3, 2.5):
        with pytest.raises(ValueError):
            overfitting.deflated_sharpe_ratio(good, n_trials=bad_trials)
    with pytest.raises(ValueError):
        overfitting.deflated_sharpe_ratio(good, n_trials=5, trials_sharpe_std=-0.1)
    for bad_confidence in (0, 1, 1.2):
        with pytest.raises(ValueError):
            overfitting.minimum_track_record_length(good, confidence=bad_confidence)
    # PnL that only ever takes two values is the hardest case for the formula: still a probability, no warnings.
    assert 0 <= overfitting.probabilistic_sharpe_ratio([1.0, -1.0, 1.0, 1.0, -1.0, 1.0]) <= 1


# ---------------------------------------------------------------------------
# overfitting.py: PBO and combinatorial purged cross-validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("n_blocks", [2, 4, 8])
def test_pbo_matches_a_hand_written_version(seed, n_blocks):
    rng = np.random.default_rng(seed)
    pnl_matrix = pd.DataFrame(rng.normal(0.02, 1, (203, 12)))
    result = overfitting.probability_of_backtest_overfitting(pnl_matrix, n_blocks=n_blocks)

    blocks = np.array_split(np.arange(203), n_blocks)
    logits = []
    for chosen in itertools.combinations(range(n_blocks), n_blocks // 2):
        in_sample = pnl_matrix.iloc[np.concatenate([blocks[block] for block in chosen])]
        out_of_sample = pnl_matrix.drop(index=in_sample.index)
        winner = (in_sample.mean() / in_sample.std()).idxmax()                 # best strategy on the first half...
        out_of_sample_sharpes = out_of_sample.mean() / out_of_sample.std()
        rank = out_of_sample_sharpes.rank()[winner]                            # ...and where it ranks on the other half
        relative_rank = rank / 13
        logits.append(math.log(relative_rank / (1 - relative_rank)))
    np.testing.assert_allclose(result["logits"], logits, atol=1e-12)
    assert result["n_splits"] == math.comb(n_blocks, n_blocks // 2) == len(result["logits"])
    assert result["pbo"] == pytest.approx(np.mean(np.array(logits) <= 0))
    # Strategy order and trade size are irrelevant.
    shuffled = pnl_matrix[list(rng.permutation(12))] * 50
    assert overfitting.probability_of_backtest_overfitting(shuffled, n_blocks=n_blocks)["pbo"] == pytest.approx(result["pbo"])


def test_pbo_is_a_coin_flip_for_noise_and_near_zero_for_a_real_winner():
    noise_values, winner_values = [], []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        noise = rng.normal(0, 1, (400, 20))
        noise_values.append(overfitting.probability_of_backtest_overfitting(pd.DataFrame(noise), n_blocks=8)["pbo"])
        with_winner = noise.copy()
        with_winner[:, 7] += 0.5                              # one strategy with a large, steady edge
        winner_values.append(overfitting.probability_of_backtest_overfitting(pd.DataFrame(with_winner), n_blocks=8)["pbo"])
    # All noise: the in-sample winner is a random strategy, so it lands in the bottom half out of sample half the time.
    assert np.mean(noise_values) == pytest.approx(0.5, abs=0.08), np.mean(noise_values)
    assert np.mean(winner_values) < 0.02 and max(winner_values) < 0.15, winner_values
    for bad_call in (
        lambda: overfitting.probability_of_backtest_overfitting(pd.DataFrame(np.ones((100, 1)))),
        lambda: overfitting.probability_of_backtest_overfitting(np.arange(100.0)),
        lambda: overfitting.probability_of_backtest_overfitting(pd.DataFrame(np.random.default_rng(0).normal(0, 1, (100, 3))), n_blocks=3),
        lambda: overfitting.probability_of_backtest_overfitting(pd.DataFrame(np.random.default_rng(0).normal(0, 1, (100, 3))), n_blocks=0),
        lambda: overfitting.probability_of_backtest_overfitting(pd.DataFrame(np.random.default_rng(0).normal(0, 1, (10, 3))), n_blocks=8),
        lambda: overfitting.probability_of_backtest_overfitting(pd.DataFrame([[1.0, np.nan], [2.0, 3.0], [1.0, 2.0], [0.0, 1.0]]), n_blocks=2),
    ):
        with pytest.raises(ValueError):
            bad_call()


def test_cpcv_splits_obey_every_rule_for_every_setting():
    settings_checked = 0
    for n_rows, n_groups, n_test_groups, embargo in itertools.product((12, 50, 103), (2, 3, 6, 10), (1, 2, 3), (0, 1, 5)):
        if n_test_groups >= n_groups or n_groups > n_rows:
            with pytest.raises(ValueError):
                overfitting.combinatorial_purged_cv_splits(n_rows, n_groups, n_test_groups, embargo)
            continue
        try:
            splits = overfitting.combinatorial_purged_cv_splits(n_rows, n_groups, n_test_groups, embargo)
        except ValueError:
            # Only allowed when the embargo really does leave nothing to train on for some split.
            assert embargo > 0
            continue
        settings_checked += 1
        assert len(splits) == math.comb(n_groups, n_test_groups)
        times_tested = np.zeros(n_rows, dtype=int)
        for train_rows, test_rows in splits:
            assert len(train_rows) > 0 and len(test_rows) > 0
            assert not set(train_rows) & set(test_rows)
            assert (np.diff(train_rows) > 0).all() and (np.diff(test_rows) > 0).all()
            # The embargo: every training row is MORE than `embargo` rows away from every test row.
            gaps = np.abs(train_rows[:, None] - test_rows[None, :])
            assert gaps.min() > embargo
            # ...and nothing more than that is thrown away.
            dropped = np.setdiff1d(np.arange(n_rows), np.concatenate([train_rows, test_rows]))
            assert all(np.abs(test_rows - row).min() <= embargo for row in dropped)
            times_tested[test_rows] += 1
        # Every row is in the test set of the same number of splits.
        assert (times_tested == math.comb(n_groups - 1, n_test_groups - 1)).all()

        paths = overfitting.cpcv_paths(n_groups, n_test_groups)
        assert paths.shape == (math.comb(n_groups - 1, n_test_groups - 1), n_groups)
        groups = np.array_split(np.arange(n_rows), n_groups)
        used = set()
        for path in paths:
            for group, split_number in enumerate(path):
                # The split that fills this chunk of the path really did test this chunk.
                assert set(groups[group]) <= set(splits[split_number][1])
                used.add((split_number, group))
        # Every (split, tested chunk) result is used in exactly one path: nothing wasted, nothing counted twice.
        assert len(used) == paths.size == math.comb(n_groups, n_test_groups) * n_test_groups
    assert settings_checked > 50
    for bad_arguments in ((100, 1, 1), (100, 5, 0), (100, 5, 5), (100, 5, 2, -1), (100, 5.0, 2), (3, 5, 2)):
        with pytest.raises(ValueError):
            overfitting.combinatorial_purged_cv_splits(*bad_arguments)
    for bad_arguments in ((5, 0), (5, 5), (5, 2.0)):
        with pytest.raises(ValueError):
            overfitting.cpcv_paths(*bad_arguments)


# ---------------------------------------------------------------------------
# shrinkage.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(20))
def test_james_stein_matches_its_formula(seed):
    rng = np.random.default_rng(seed)
    n_estimates = int(rng.integers(3, 60))
    noise_variance = float(rng.choice([0.25, 1.0, 4.0]))
    estimates = pd.Series(rng.normal(0, rng.uniform(0.2, 3.0), n_estimates), index=[f"asset_{number}" for number in range(n_estimates)], name="edge")
    shrunk = shrinkage.james_stein_shrink(estimates, noise_variance=noise_variance)
    factor = max(0.0, 1 - (n_estimates - 2) * noise_variance / float((estimates**2).sum()))
    np.testing.assert_allclose(shrunk, factor * estimates, atol=1e-14)
    assert isinstance(shrunk, pd.Series) and shrunk.index.equals(estimates.index) and shrunk.name == "edge"
    assert (shrunk.abs() <= estimates.abs() + 1e-15).all() and (np.sign(shrunk) * np.sign(estimates) >= 0).all()
    # The order of the estimates is kept, and so is their order relative to each other.
    assert (shrunk.rank() == estimates.rank()).all() or factor == 0
    # Same information in different units: estimates times 10 with noise variance times 100.
    np.testing.assert_allclose(shrinkage.james_stein_shrink(estimates * 10, noise_variance=noise_variance * 100), shrunk * 10, atol=1e-12)
    assert isinstance(shrinkage.james_stein_shrink(estimates.to_numpy()), np.ndarray)


def test_james_stein_beats_the_raw_estimates_on_average_whatever_the_truth_is():
    rng = np.random.default_rng(0)
    for label, truth in (
        ("all zero", np.zeros(20)), ("small", rng.normal(0, 0.5, 20)), ("large", rng.normal(0, 5, 20)),
        ("one big", np.array([8.0] + [0.0] * 19)), ("three only", np.array([1.0, -2.0, 0.5])),
    ):
        raw_error, shrunk_error = [], []
        for _ in range(3000):
            estimates = truth + rng.normal(0, 1, len(truth))                 # truth plus noise of variance 1
            raw_error.append(((estimates - truth) ** 2).sum())
            shrunk_error.append(((shrinkage.james_stein_shrink(estimates) - truth) ** 2).sum())
        # Stein's result: with 3 or more estimates, shrinking is better on average for ANY truth.
        assert np.mean(shrunk_error) < np.mean(raw_error), label
    # Pure noise is cut by far the most.
    assert np.mean(shrunk_error) > 0
    np.testing.assert_array_equal(shrinkage.james_stein_shrink([1.5, -0.5]), [1.5, -0.5])        # fewer than 3: left alone
    np.testing.assert_array_equal(shrinkage.james_stein_shrink([0.0, 0.0, 0.0, 0.0]), [0.0] * 4)
    np.testing.assert_array_equal(shrinkage.james_stein_shrink([0.1, -0.1, 0.1, 0.0]), [0.0] * 4)  # tiny values: all noise
    for bad_call in (
        lambda: shrinkage.james_stein_shrink([]),
        lambda: shrinkage.james_stein_shrink([1.0, np.nan, 2.0]),
        lambda: shrinkage.james_stein_shrink([1.0, np.inf, 2.0]),
        lambda: shrinkage.james_stein_shrink([[1.0, 2.0], [3.0, 4.0]]),
        lambda: shrinkage.james_stein_shrink([1.0, 2.0, 3.0], noise_variance=0),
    ):
        with pytest.raises(ValueError):
            bad_call()


@pytest.mark.parametrize("signal_spread", [0.5, 1.0, 2.0])
def test_tweedie_learns_how_much_to_shrink_from_the_z_scores_themselves(signal_spread):
    rng = np.random.default_rng(int(signal_spread * 10))
    truth = rng.normal(0, signal_spread, 4000)
    z_scores = truth + rng.normal(0, 1, 4000)
    shrunk = shrinkage.tweedie_shrink(z_scores)
    # When the true edges are bell-shaped with this spread, the best possible rule multiplies each z-score
    # by spread^2 / (spread^2 + 1). Tweedie is never told the spread and should land close to that anyway.
    best_multiplier = signal_spread**2 / (signal_spread**2 + 1)
    central = np.abs(z_scores) < 2 * math.sqrt(signal_spread**2 + 1)
    assert np.polyfit(z_scores[central], shrunk[central], 1)[0] == pytest.approx(best_multiplier, abs=0.12)
    raw_error, shrunk_error, best_error = ((z_scores - truth) ** 2).mean(), ((shrunk - truth) ** 2).mean(), ((best_multiplier * z_scores - truth) ** 2).mean()
    assert shrunk_error < raw_error
    assert shrunk_error < best_error + 0.25 * (raw_error - best_error)          # most of the possible gain is captured


@pytest.mark.parametrize("seed", range(25))
def test_tweedie_never_flips_or_inflates_a_z_score(seed):
    rng = np.random.default_rng(seed)
    kind = seed % 5
    if kind == 0:
        z_scores = rng.normal(0, 1, int(rng.integers(3, 200)))                    # pure noise
    elif kind == 1:
        z_scores = np.concatenate([rng.normal(0, 1, 100), rng.normal(6, 1, 5)])   # a few real effects
    elif kind == 2:
        z_scores = rng.standard_t(2, 150)                                          # wild outliers
    elif kind == 3:
        z_scores = np.round(rng.normal(0, 2, 60))                                  # many exact ties
    else:
        z_scores = np.concatenate([rng.normal(-3, 0.5, 40), rng.normal(3, 0.5, 40)])  # two separate clusters
    series = pd.Series(z_scores, index=[f"asset_{number}" for number in range(len(z_scores))], name="z")
    shrunk = shrinkage.tweedie_shrink(series)
    assert isinstance(shrunk, pd.Series) and shrunk.index.equals(series.index) and shrunk.name == "z"
    assert np.isfinite(shrunk).all()
    assert (shrunk.abs() <= series.abs() + 1e-12).all()
    assert (shrunk * series >= 0).all()
    np.testing.assert_allclose(shrinkage.tweedie_shrink(z_scores), shrunk.to_numpy())
    # Mirror the inputs and the outputs mirror too.
    np.testing.assert_allclose(shrinkage.tweedie_shrink(-z_scores), -shrunk.to_numpy(), atol=1e-8)
    if kind == 0 and len(z_scores) >= 50:
        assert np.abs(shrunk).sum() < 0.6 * np.abs(z_scores).sum()                # noise loses most of its size
    if kind == 1:
        # The five real effects (around 6) keep far more of their size than the typical noise z-score does.
        kept_real = (shrunk.iloc[100:] / series.iloc[100:]).mean()
        kept_noise = (shrunk.iloc[:100].abs().sum()) / series.iloc[:100].abs().sum()
        assert kept_real > kept_noise


def test_tweedie_rejects_inputs_with_no_distribution_to_learn_from():
    for bad_z_scores in ([1.0, 2.0], [], [2.0, 2.0, 2.0, 2.0], [1.0, np.nan, 2.0, 3.0], [1.0, np.inf, 2.0, 3.0], [[1.0, 2.0, 3.0]]):
        with pytest.raises(ValueError):
            shrinkage.tweedie_shrink(bad_z_scores)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("n_planted_factors", [0, 1, 3])
def test_denoised_covariance_is_a_valid_covariance_with_the_same_variances(seed, n_planted_factors):
    returns = factor_returns_table(seed, n_days=120, n_assets=30, n_factors=max(n_planted_factors, 1), strength=1.0 if n_planted_factors else 0.0)
    returns = returns * np.linspace(0.5, 3.0, 30)                # give every asset its own volatility
    sample = returns.cov()
    cleaned = shrinkage.denoise_covariance(returns)
    assert list(cleaned.index) == list(cleaned.columns) == list(returns.columns)
    np.testing.assert_allclose(cleaned, cleaned.T, atol=1e-15)
    np.testing.assert_allclose(np.diag(cleaned), np.diag(sample), rtol=1e-10)             # same variances, so same trace
    eigenvalues = np.linalg.eigvalsh(cleaned.to_numpy())
    assert eigenvalues.min() > -1e-12                           # no portfolio has a negative variance
    # With 120 days for 30 assets the sample matrix is badly conditioned: tiny eigenvalues that are pure noise.
    sample_eigenvalues = np.linalg.eigvalsh(sample.to_numpy())
    assert eigenvalues.max() / eigenvalues.min() < sample_eigenvalues.max() / sample_eigenvalues.min()
    # Units: asset j quoted 10x bigger scales its row and column by 10 and changes nothing else.
    rescaled = returns.copy()
    rescaled["asset_4"] = rescaled["asset_4"] * 10
    scale = np.where(returns.columns == "asset_4", 10.0, 1.0)
    np.testing.assert_allclose(shrinkage.denoise_covariance(rescaled), cleaned.to_numpy() * np.outer(scale, scale), rtol=1e-8, atol=1e-15)
    if n_planted_factors == 0:
        # No real structure: the cleaned matrix should say "uncorrelated", unlike the noisy sample.
        cleaned_correlation = cleaned.to_numpy() / np.sqrt(np.outer(np.diag(cleaned), np.diag(cleaned)))
        off_diagonal = cleaned_correlation[~np.eye(30, dtype=bool)]
        sample_off_diagonal = returns.corr().to_numpy()[~np.eye(30, dtype=bool)]
        assert np.abs(off_diagonal).mean() < 0.5 * np.abs(sample_off_diagonal).mean()


def test_denoised_covariance_inverts_better_and_gives_safer_portfolios():
    closer, safer = [], []
    for seed in range(30):
        rng = np.random.default_rng(seed)
        n_assets, n_days = 40, 100
        loadings = rng.normal(0, 1, (n_assets, 2))
        true_covariance = loadings @ loadings.T + np.eye(n_assets)
        returns = pd.DataFrame(rng.multivariate_normal(np.zeros(n_assets), true_covariance, n_days))
        sample, cleaned = returns.cov().to_numpy(), shrinkage.denoise_covariance(returns).to_numpy()
        # Portfolio maths uses the INVERSE of the covariance, and that is where the sample matrix's noise hurts.
        true_inverse = np.linalg.inv(true_covariance)
        closer.append(np.linalg.norm(np.linalg.inv(cleaned) - true_inverse) < np.linalg.norm(np.linalg.inv(sample) - true_inverse))
        # The portfolio with the lowest variance according to each matrix, judged by its TRUE variance.
        true_variances = []
        for estimate in (sample, cleaned):
            weights = np.linalg.solve(estimate, np.ones(n_assets))
            weights /= weights.sum()
            true_variances.append(weights @ true_covariance @ weights)
        safer.append(true_variances[1] < true_variances[0])
    assert np.mean(closer) >= 0.9 and np.mean(safer) >= 0.9, (np.mean(closer), np.mean(safer))
    returns = factor_returns_table(0, n_days=100, n_assets=5)
    for bad_call in (
        lambda: shrinkage.denoise_covariance(returns.to_numpy()),
        lambda: shrinkage.denoise_covariance(returns[["asset_0"]]),
        lambda: shrinkage.denoise_covariance(returns.assign(flat=0.0)),
        lambda: shrinkage.denoise_covariance(returns.mask(returns > 0.03)),
        lambda: shrinkage.denoise_covariance(returns.iloc[:2]),
    ):
        with pytest.raises(ValueError):
            bad_call()
