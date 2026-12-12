"""Tests for systematic.ml: no look-ahead anywhere, and the models find a planted signal (and not a fake one)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin

from systematic import data, ml


def ar1_prices(n_steps: int = 2000, persistence: float = 0.2, seed: int = 0) -> pd.Series:
    """Prices whose one-step returns follow an AR(1): return_t = persistence * return_{t-1} + noise.

    So the last return predicts the next one a little (that's the planted signal).
    With persistence = 0 there's no signal at all.
    """
    random_generator = np.random.default_rng(seed)
    shocks = random_generator.normal(0.0, 0.01, size=n_steps)
    returns = np.zeros(n_steps)
    for step in range(1, n_steps):
        returns[step] = persistence * returns[step - 1] + shocks[step]
    return pd.Series(100.0 * np.exp(np.cumsum(returns)), name="price")


# ---------------------------------------------------------------------------
# Target and features: the future only goes into the target, and correctly
# ---------------------------------------------------------------------------


def test_make_target_is_the_future_return_by_hand():
    prices = pd.Series([100.0, 110.0, 99.0, 99.0, 108.9])
    target = ml.make_target(prices, horizon=1)
    # Row 0: 100 -> 110 = +10%. Row 1: 110 -> 99 = -10%. Row 2: 99 -> 99 = 0. Row 3: 99 -> 108.9 = +10%.
    np.testing.assert_allclose(target.iloc[:4], [0.10, -0.10, 0.0, 0.10])
    assert np.isnan(target.iloc[4])  # last row has no future

    two_step = ml.make_target(prices, horizon=2)
    np.testing.assert_allclose(two_step.iloc[:3], [-0.01, -0.10, 0.10])
    assert two_step.iloc[3:].isna().all()

    direction = ml.make_target(prices, horizon=1, kind="classification")
    assert direction.iloc[0] == 1 and direction.iloc[1] == -1 and direction.iloc[3] == 1
    assert np.isnan(direction.iloc[2])  # no move = no direction


def test_lag_features_do_not_use_the_future():
    prices = ar1_prices(300, seed=1)
    features = ml.make_lag_features(prices, lags=(1, 2, 5), zscore_window=20, vol_window=20)

    # Change every price from row 200 onwards. Features up to row 199 must not change.
    changed_prices = prices.copy()
    changed_prices.iloc[200:] = changed_prices.iloc[200:] * 1.5 + 7.0
    changed_features = ml.make_lag_features(changed_prices, lags=(1, 2, 5), zscore_window=20, vol_window=20)

    pd.testing.assert_frame_equal(features.iloc[:200], changed_features.iloc[:200])
    # Sanity check that the test can fail: from row 200 on they do differ.
    assert not features.iloc[200:].equals(changed_features.iloc[200:])


def test_lag_1_is_the_latest_return():
    prices = pd.Series([100.0, 110.0, 121.0, 108.9])
    features = ml.make_lag_features(prices, lags=(1, 2), zscore_window=2, vol_window=2)
    np.testing.assert_allclose(features["return_lag_1"].iloc[1:], [0.10, 0.10, -0.10])
    np.testing.assert_allclose(features["return_lag_2"].iloc[2:], [0.10, 0.10])


def test_align_keeps_rows_matched():
    features = pd.DataFrame({"feature": [np.nan, 1.0, 2.0, 3.0]}, index=[10, 11, 12, 13])
    target = pd.Series([0.5, 0.6, 0.7, np.nan], index=[10, 11, 12, 13])
    aligned_features, aligned_target = ml.align_features_and_target(features, target)
    assert list(aligned_features.index) == [11, 12] and list(aligned_target.index) == [11, 12]
    assert list(aligned_target) == [0.6, 0.7]


# ---------------------------------------------------------------------------
# Walk-forward: never trains on the test rows or later
# ---------------------------------------------------------------------------


class RemembersLastTrainingRow(BaseEstimator, RegressorMixin):
    """A fake model whose only feature is the row number. It predicts the last row it was trained on."""

    def fit(self, features, target):
        self.last_training_row_ = features[:, 0].max()
        return self

    def predict(self, features):
        return np.full(len(features), self.last_training_row_)


@pytest.mark.parametrize("expanding", [True, False])
@pytest.mark.parametrize("embargo", [0, 4])
def test_walk_forward_never_trains_on_or_after_the_test_row(expanding, embargo):
    n_rows = 120
    features = pd.DataFrame({"row_number": np.arange(n_rows, dtype=float)})
    target = pd.Series(np.zeros(n_rows))
    predictions = ml.walk_forward_predict(
        RemembersLastTrainingRow(), features, target, train_len=40, test_len=10, embargo=embargo, expanding=expanding
    )
    test_rows = predictions.index.to_numpy()
    last_training_row = predictions.to_numpy()
    # Every prediction came from a model whose newest training row is strictly before the test row,
    # with at least `embargo` rows in between.
    assert (last_training_row + embargo < test_rows).all()
    # And the first prediction is right after the first training window plus the embargo.
    assert test_rows[0] == 40 + embargo


def test_linear_model_finds_planted_signal_out_of_sample():
    prices = ar1_prices(3000, persistence=0.2, seed=2)
    features, target = ml.align_features_and_target(ml.make_lag_features(prices), ml.make_target(prices))
    predictions = ml.walk_forward_predict(ml.get_model("linear"), features, target, train_len=1000, test_len=250)
    out_of_sample_ic = ml.information_coefficient(predictions, target.loc[predictions.index])
    # True IC is about 0.2. Noise level with ~2000 rows is about 2/sqrt(2000) = 0.045.
    assert out_of_sample_ic > 0.1


def test_no_signal_in_a_random_walk():
    prices = data.random_walk(3000, start=1000.0, vol=1.0, seed=3)  # nothing to predict, by construction
    features, target = ml.align_features_and_target(ml.make_lag_features(prices), ml.make_target(prices))
    predictions = ml.walk_forward_predict(ml.get_model("linear"), features, target, train_len=1000, test_len=250)
    out_of_sample_ic = ml.information_coefficient(predictions, target.loc[predictions.index])
    assert abs(out_of_sample_ic) < 0.06


# ---------------------------------------------------------------------------
# Models and scoring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ml.MODEL_NAMES)
def test_every_model_fits_and_predicts(name):
    prices = ar1_prices(400, seed=4)
    kind = "classification" if name in ml.CLASSIFICATION_MODELS else "regression"
    features, target = ml.align_features_and_target(ml.make_lag_features(prices), ml.make_target(prices, kind=kind))
    model = ml.get_model(name).fit(features.to_numpy(), target.to_numpy())
    predictions = model.predict(features.to_numpy())
    assert len(predictions) == len(target) and np.isfinite(predictions).all()
    if kind == "classification":
        assert set(np.unique(predictions)) <= {-1.0, 1.0}


def test_information_coefficient_on_known_cases():
    realised = pd.Series(np.arange(50, dtype=float))
    assert ml.information_coefficient(realised * 2, realised) == pytest.approx(1.0)
    assert ml.information_coefficient(-realised, realised) == pytest.approx(-1.0)
    assert np.isnan(ml.information_coefficient(pd.Series(np.ones(50)), realised))


def test_classification_report_against_always_up():
    realised = pd.Series([1, 1, 1, -1, 1, -1, 1, 1, -1, 1], dtype=float)  # 7 of 10 went up
    always_up = pd.Series(np.ones(10))
    report = ml.classification_report_simple(always_up, realised)
    assert report["hit_rate"] == pytest.approx(0.7)
    assert report["always_up_hit_rate"] == pytest.approx(0.7)
    assert report["edge"] == pytest.approx(0.0)
    perfect = ml.classification_report_simple(realised, realised)
    assert perfect["hit_rate"] == 1.0 and perfect["edge"] == pytest.approx(0.3)


def test_predictions_to_positions():
    predictions = pd.Series([0.002, -0.003, 0.0001, np.nan])
    positions = ml.predictions_to_positions(predictions, threshold=0.001, max_position=5)
    assert list(positions) == [5.0, -5.0, 0.0, 0.0]


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------


def test_pca_recovers_one_planted_factor():
    random_generator = np.random.default_rng(5)
    n_days, n_assets = 1000, 20
    market = random_generator.normal(0.0, 0.01, size=n_days)  # the planted factor
    betas = random_generator.uniform(0.5, 1.5, size=n_assets)  # how much each asset follows it
    noise = random_generator.normal(0.0, 0.003, size=(n_days, n_assets))
    returns = pd.DataFrame(np.outer(market, betas) + noise, columns=[f"asset_{number}" for number in range(n_assets)])

    factors = ml.pca_factors(returns, n_components=3)
    # Factor 1 explains most of the variance; the others are just noise.
    assert factors["explained_variance_ratio"].iloc[0] > 0.8
    # Its loadings line up with the planted betas, and its returns with the planted market.
    assert np.corrcoef(factors["loadings"]["factor_1"], betas)[0, 1] > 0.95
    assert np.corrcoef(factors["factor_returns"]["factor_1"], market)[0, 1] > 0.99
    # The sign convention: factor 1 goes up with the market, not down.
    assert (factors["loadings"]["factor_1"] > 0).all()
    # With 1 factor removed, residuals are basically the planted noise.
    one_factor = ml.pca_factors(returns, n_components=1)
    assert one_factor["residual_returns"].std().mean() == pytest.approx(0.003, rel=0.1)


def test_pca_train_len_fits_on_training_rows_only():
    returns = pd.DataFrame(np.random.default_rng(6).normal(size=(200, 5)))
    full = ml.pca_factors(returns, n_components=2, train_len=100)
    # Changing rows after the training window must not change the loadings.
    changed = returns.copy()
    changed.iloc[100:] = changed.iloc[100:] * 10.0
    pd.testing.assert_frame_equal(full["loadings"], ml.pca_factors(changed, n_components=2, train_len=100)["loadings"])


# ---------------------------------------------------------------------------
# Bad inputs
# ---------------------------------------------------------------------------


def test_bad_inputs_raise_value_error():
    prices = ar1_prices(200, seed=7)
    with pytest.raises(ValueError):
        ml.make_target(prices, horizon=0)
    with pytest.raises(ValueError):
        ml.make_target(prices, kind="levels")
    with pytest.raises(ValueError):
        ml.make_lag_features(prices.to_frame())  # a DataFrame, not a Series
    with_nan = prices.copy()
    with_nan.iloc[5] = np.nan
    with pytest.raises(ValueError):
        ml.make_lag_features(with_nan)
    with pytest.raises(ValueError):
        ml.get_model("deep_neural_net")
    features = ml.make_lag_features(prices)
    target = ml.make_target(prices)
    with pytest.raises(ValueError, match="align_features_and_target"):
        ml.walk_forward_predict(ml.get_model("linear"), features, target, train_len=50, test_len=10)
    features, target = ml.align_features_and_target(features, target)
    with pytest.raises(ValueError, match="not enough rows"):
        ml.walk_forward_predict(ml.get_model("linear"), features, target, train_len=500, test_len=10)
    with pytest.raises(ValueError):
        ml.pca_factors(pd.DataFrame(np.ones((10, 3))), n_components=5)


def test_lags_as_a_single_number_or_imbalance_as_an_array_raise_clear_errors():
    # Bug found in review: lags=1 crashed with "object of type 'int' has no len()" and a numpy
    # imbalance with "'numpy.ndarray' object has no attribute 'index'".
    prices = data.random_walk(100, seed=1) + 100
    with pytest.raises(ValueError, match="lags"):
        ml.make_lag_features(prices, lags=1)
    with pytest.raises(ValueError, match="imbalance"):
        ml.make_lag_features(prices, imbalance=np.zeros(100))
