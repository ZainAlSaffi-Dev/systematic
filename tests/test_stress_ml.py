"""Stress tests for ml.py.

The one way machine learning on prices goes wrong without anyone noticing is
a **leak**: the model is shown, directly or through a feature, something from
the future it is asked to predict. Most checks here hunt for leaks:

1. Features on row t may depend on prices up to row t and nothing later.
2. The target on row t is the return AFTER row t.
3. In walk-forward, the model that predicts a row was trained on earlier rows
   only (a recording model proves it).
4. On prices with nothing to predict, every model scores about zero.

The rest redo each calculation by hand or with a second library call.
"""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression

from systematic import backtest, ml

SEEDS = range(10)
REGRESSION_MODELS = [name for name in ml.MODEL_NAMES if name not in ml.CLASSIFICATION_MODELS]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def positive_prices(seed: int, n_rows: int = 300, momentum: float = 0.0) -> pd.Series:
    """Prices whose returns follow: next return = momentum * this return + noise."""
    noise = np.random.default_rng(seed).normal(0, 0.01, n_rows)
    returns = np.zeros(n_rows)
    for row in range(1, n_rows):
        returns[row] = momentum * returns[row - 1] + noise[row]
    return pd.Series(100 * np.exp(np.cumsum(returns)), index=pd.date_range("2024-01-01", periods=n_rows, freq="D"), name="price")


class RemembersLastTrainingRow(RegressorMixin, BaseEstimator):
    """A fake model. Its "prediction" is the largest value of the first feature it was trained on.

    Feed it a feature that is just the row number, and every prediction tells
    you the last row the model saw before predicting.
    """

    def fit(self, features, target):
        self.first_row_seen_ = features[:, 0].min()
        self.last_row_seen_ = features[:, 0].max()
        self.n_rows_seen_ = len(features)
        return self

    def predict(self, features):
        return np.full(len(features), self.last_row_seen_ * 1_000_000 + self.first_row_seen_ * 1_000 + 0.0)


# ---------------------------------------------------------------------------
# Features and target
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_features_match_a_row_by_row_calculation(seed):
    prices = positive_prices(seed)
    lags, zscore_window, vol_window = (1, 3, 7), 15, 10
    features = ml.make_lag_features(prices, lags=lags, zscore_window=zscore_window, vol_window=vol_window)
    assert list(features.columns) == ["return_lag_1", "return_lag_3", "return_lag_7", "zscore_15", "volatility_10"]
    assert features.index.equals(prices.index)
    values = prices.to_numpy()
    rng = np.random.default_rng(seed)
    for row in [0, 1, 6, 7, 14, 15, *rng.integers(16, 300, 12)]:
        for lag in lags:
            # "lag 1" is the newest return you know on row t: from row t-1 to row t.
            expected = values[row - lag + 1] / values[row - lag] - 1 if row - lag >= 0 else math.nan
            assert features[f"return_lag_{lag}"].iloc[row] == pytest.approx(expected, nan_ok=True)
        if row >= zscore_window - 1:
            chunk = values[row - zscore_window + 1: row + 1]
            assert features["zscore_15"].iloc[row] == pytest.approx((chunk[-1] - chunk.mean()) / chunk.std(ddof=1))
        else:
            assert math.isnan(features["zscore_15"].iloc[row])
        if row >= vol_window:
            recent_returns = values[row - vol_window + 1: row + 1] / values[row - vol_window: row] - 1
            assert features["volatility_10"].iloc[row] == pytest.approx(recent_returns.std(ddof=1))
        else:
            assert math.isnan(features["volatility_10"].iloc[row])
    # The first complete row is where the longest window fills up.
    assert features.dropna().index[0] == prices.index[max(max(lags), zscore_window - 1, vol_window)]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("cut", [40, 150, 299])
def test_features_never_use_prices_after_their_own_row(seed, cut):
    prices = positive_prices(seed)
    imbalance = pd.Series(np.random.default_rng(seed).uniform(-1, 1, len(prices)), index=prices.index)
    features = ml.make_lag_features(prices, imbalance=imbalance)
    # Wreck everything from `cut` onwards. Rows before the cut must not move at all.
    wrecked_prices, wrecked_imbalance = prices.copy(), imbalance.copy()
    wrecked_prices.iloc[cut:] = wrecked_prices.iloc[cut:] * 3 + 17
    wrecked_imbalance.iloc[cut:] = 0.0
    pd.testing.assert_frame_equal(ml.make_lag_features(wrecked_prices, imbalance=wrecked_imbalance).iloc[:cut], features.iloc[:cut])
    pd.testing.assert_frame_equal(ml.make_lag_features(prices.iloc[:cut], imbalance=imbalance.iloc[:cut]), features.iloc[:cut])
    pd.testing.assert_series_equal(features["imbalance"], imbalance, check_names=False)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("horizon", [1, 2, 10])
def test_target_is_the_return_after_the_row_and_nothing_else(seed, horizon):
    prices = positive_prices(seed)
    target = ml.make_target(prices, horizon=horizon)
    values = prices.to_numpy()
    expected = [values[row + horizon] / values[row] - 1 if row + horizon < len(values) else math.nan for row in range(len(values))]
    np.testing.assert_allclose(target, expected, equal_nan=True)
    assert target.name == "target" and target.index.equals(prices.index)
    assert target.iloc[-horizon:].isna().all() and target.iloc[:-horizon].notna().all()
    # The target on row t depends on two prices only: row t and row t + horizon.
    changed = prices.copy()
    changed.iloc[100] = changed.iloc[100] * 1.5
    moved = ml.make_target(changed, horizon=horizon)
    different = ~np.isclose(moved, target, equal_nan=True)
    assert set(np.flatnonzero(different)) == {100 - horizon, 100}

    direction = ml.make_target(prices, horizon=horizon, kind="classification")
    np.testing.assert_array_equal(direction.dropna(), np.sign(target.dropna()))
    assert set(direction.dropna().unique()) <= {-1.0, 1.0}


def test_classification_target_drops_rows_where_the_price_did_not_move():
    prices = pd.Series([10.0, 10.0, 11.0, 11.0, 9.0, 9.0])
    direction = ml.make_target(prices, kind="classification")
    np.testing.assert_array_equal(direction.to_numpy(), [np.nan, 1.0, np.nan, -1.0, np.nan, np.nan])
    for bad_call in (
        lambda: ml.make_target(prices, horizon=0),
        lambda: ml.make_target(prices, horizon=5),              # no row has a price 5 steps ahead and a row to spare
        lambda: ml.make_target(prices, kind="ranking"),
        lambda: ml.make_target(prices.to_numpy()),
        lambda: ml.make_target(pd.Series([10.0, 0.0, 11.0, 12.0])),
        lambda: ml.make_target(pd.Series([10.0, -3.0, 11.0, 12.0])),
        lambda: ml.make_target(pd.Series([10.0, np.nan, 11.0, 12.0])),
        lambda: ml.make_lag_features(prices, lags=()),
        lambda: ml.make_lag_features(prices, lags=(0,)),
        lambda: ml.make_lag_features(prices, lags=(1.5,)),
        lambda: ml.make_lag_features(prices, zscore_window=1),
        lambda: ml.make_lag_features(prices, vol_window=1),
        lambda: ml.make_lag_features(prices, imbalance=pd.Series([0.0] * 6, index=range(1, 7))),
        lambda: ml.make_lag_features(prices.to_frame()),
    ):
        with pytest.raises(ValueError):
            bad_call()


@pytest.mark.parametrize("seed", SEEDS)
def test_align_keeps_exactly_the_rows_where_everything_is_known(seed):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-01", periods=200, freq="D")
    features = pd.DataFrame(rng.normal(0, 1, (200, 3)), index=index, columns=["first", "second", "third"])
    target = pd.Series(rng.normal(0, 1, 200), index=index)
    features = features.mask(rng.random((200, 3)) < 0.1)
    target = target.mask(rng.random(200) < 0.1)
    # The target also covers a slightly different stretch of dates.
    target = target.iloc[5:].reindex(index[5:].append(pd.date_range("2025-01-01", periods=4, freq="D")))
    aligned_features, aligned_target = ml.align_features_and_target(features, target)

    expected_rows = [date for date in index if date in target.index and features.loc[date].notna().all() and not math.isnan(target.loc[date])]
    assert list(aligned_features.index) == expected_rows == list(aligned_target.index)
    pd.testing.assert_frame_equal(aligned_features, features.loc[expected_rows])
    np.testing.assert_array_equal(aligned_target, target.loc[expected_rows])
    assert aligned_target.name == "target" and aligned_features.index.is_monotonic_increasing
    with pytest.raises(ValueError):
        ml.align_features_and_target(features, target.set_axis(range(len(target))))     # no dates in common
    with pytest.raises(ValueError):
        ml.align_features_and_target(features.assign(target=1.0), target)


def test_features_on_prices_with_nothing_to_predict_do_not_predict():
    correlations = {name: [] for name in ("return_lag_1", "return_lag_2", "return_lag_5", "zscore_20", "volatility_20")}
    for seed in range(40):
        prices = positive_prices(seed, n_rows=800)
        features, target = ml.align_features_and_target(ml.make_lag_features(prices), ml.make_target(prices))
        for name in correlations:
            correlations[name].append(ml.information_coefficient(features[name], target))
    # A leak would show up as a correlation far from 0 on every seed. Honest features average out to nothing.
    for name, values in correlations.items():
        assert abs(np.mean(values)) < 0.03, (name, np.mean(values))
        assert np.max(np.abs(values)) < 0.2, (name, np.max(np.abs(values)))


# ---------------------------------------------------------------------------
# Walk-forward prediction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("expanding", [True, False])
@pytest.mark.parametrize("train_len,test_len,embargo", [(50, 10, 0), (50, 10, 4), (30, 1, 0), (97, 33, 10), (2, 1, 0)])
def test_walk_forward_model_has_only_seen_earlier_rows(expanding, train_len, test_len, embargo):
    n_rows = 240
    index = pd.date_range("2024-01-01", periods=n_rows, freq="D")
    features = pd.DataFrame({"row_number": np.arange(n_rows, dtype=float), "noise": np.random.default_rng(0).normal(0, 1, n_rows)}, index=index)
    target = pd.Series(np.random.default_rng(1).normal(0, 1, n_rows), index=index)
    model = RemembersLastTrainingRow()
    predictions = ml.walk_forward_predict(model, features, target, train_len, test_len, embargo=embargo, expanding=expanding)

    n_folds = (n_rows - train_len - embargo) // test_len
    expected_rows = np.arange(train_len + embargo, train_len + embargo + n_folds * test_len)
    assert predictions.name == "prediction" and predictions.index.equals(index[expected_rows])
    last_seen = (predictions.to_numpy() // 1_000_000).astype(int)
    first_seen = ((predictions.to_numpy() % 1_000_000) // 1_000).astype(int)
    for row, last_training_row, first_training_row in zip(expected_rows, last_seen, first_seen):
        fold_number = (row - train_len - embargo) // test_len
        # The newest training row sits `embargo` rows before this fold's first test row.
        assert last_training_row == train_len + fold_number * test_len - 1
        assert last_training_row < row - embargo
        assert first_training_row == (0 if expanding else fold_number * test_len)
    # The model you pass in is a template: it comes back unfitted.
    assert not hasattr(model, "last_row_seen_")


@pytest.mark.parametrize("seed", SEEDS)
def test_walk_forward_matches_a_hand_written_loop(seed):
    prices = positive_prices(seed, momentum=0.3)
    features, target = ml.align_features_and_target(ml.make_lag_features(prices), ml.make_target(prices))
    predictions = ml.walk_forward_predict(LinearRegression(), features, target, train_len=100, test_len=25, embargo=2, expanding=False)
    by_hand = []
    start = 0
    while start + 100 + 2 + 25 <= len(features):
        model = LinearRegression().fit(features.iloc[start: start + 100], target.iloc[start: start + 100])
        test_block = features.iloc[start + 102: start + 127]
        by_hand.append(pd.Series(model.predict(test_block), index=test_block.index))
        start += 25
    np.testing.assert_allclose(predictions, pd.concat(by_hand), rtol=1e-9, atol=1e-12)
    # Rewriting the targets of later rows cannot change earlier predictions.
    rewritten = target.copy()
    rewritten.iloc[180:] = 99.0
    again = ml.walk_forward_predict(LinearRegression(), features, rewritten, train_len=100, test_len=25, embargo=2, expanding=False)
    first_changed_row = features.index[180]
    np.testing.assert_allclose(again[again.index <= first_changed_row], predictions[predictions.index <= first_changed_row])


def test_walk_forward_predict_rejects_inputs_that_are_not_ready():
    prices = positive_prices(0)
    features, target = ml.align_features_and_target(ml.make_lag_features(prices), ml.make_target(prices))
    raw_features, raw_target = ml.make_lag_features(prices), ml.make_target(prices)
    for bad_call in (
        lambda: ml.walk_forward_predict(LinearRegression(), raw_features, raw_target, 50, 10),        # NaNs still in
        lambda: ml.walk_forward_predict(LinearRegression(), features, target.iloc[1:], 50, 10),
        lambda: ml.walk_forward_predict(LinearRegression(), features.to_numpy(), target, 50, 10),
        lambda: ml.walk_forward_predict(LinearRegression(), features, target, 1, 10),
        lambda: ml.walk_forward_predict(LinearRegression(), features, target, 50, 0),
        lambda: ml.walk_forward_predict(LinearRegression(), features, target, 50, 10, embargo=-1),
        lambda: ml.walk_forward_predict(LinearRegression(), features, target, 50.0, 10),
        lambda: ml.walk_forward_predict(LinearRegression(), features, target, len(features), 1),
    ):
        with pytest.raises(ValueError):
            bad_call()


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ml.MODEL_NAMES)
def test_every_model_is_repeatable_and_predicts_sensible_values(name):
    rng = np.random.default_rng(0)
    features = pd.DataFrame(rng.normal(0, 1, (300, 4)), columns=["first", "second", "third", "fourth"])
    signal = 0.8 * features["first"] - 0.5 * features["second"]
    is_classifier = name in ml.CLASSIFICATION_MODELS
    target = np.sign(signal + rng.normal(0, 0.3, 300)) if is_classifier else 0.01 * (signal + rng.normal(0, 0.3, 300))
    train, test = slice(0, 200), slice(200, 300)
    first_fit = ml.get_model(name).fit(features[train], target[train]).predict(features[test])
    second_fit = ml.get_model(name).fit(features[train], target[train]).predict(features[test])
    np.testing.assert_array_equal(first_fit, second_fit)          # same data, same model, same answer
    assert np.isfinite(first_fit).all() and len(first_fit) == 100
    if is_classifier:
        assert set(np.unique(first_fit)) <= {-1.0, 1.0}
        assert np.mean(first_fit == target[test]) > 0.8
    else:
        # A planted, strong, linear signal: every regression model should pick most of it up.
        assert np.corrcoef(first_fit, signal[test])[0, 1] > 0.8
        # Returns are tiny numbers (0.01 here). A model that only works on targets of size 1 would predict a constant.
        assert np.std(first_fit) > 0.3 * np.std(target[test])


@pytest.mark.parametrize("name", ["ridge", "lasso", "logistic", "svm_regression", "svm_classification"])
def test_scaled_models_ignore_the_units_of_the_features(name):
    rng = np.random.default_rng(1)
    features = pd.DataFrame(rng.normal(0, 1, (250, 3)), columns=["first", "second", "third"])
    signal = features["first"] - features["third"]
    target = np.sign(signal + rng.normal(0, 0.5, 250)) if name in ml.CLASSIFICATION_MODELS else signal + rng.normal(0, 0.5, 250)
    # One feature in dollars, one in cents, one in millions, each with an offset.
    rescaled = features * [1000.0, 0.01, 1e6] + [5.0, -3.0, 1e7]
    plain = ml.get_model(name).fit(features[:200], target[:200]).predict(features[200:])
    other_units = ml.get_model(name).fit(rescaled[:200], target[:200]).predict(rescaled[200:])
    if name in ml.CLASSIFICATION_MODELS:
        assert np.mean(plain == other_units) >= 0.98
    else:
        np.testing.assert_allclose(other_units, plain, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("name", REGRESSION_MODELS)
def test_regression_models_follow_the_units_of_the_target(name):
    rng = np.random.default_rng(2)
    features = pd.DataFrame(rng.normal(0, 1, (250, 3)), columns=["first", "second", "third"])
    target = features["first"] - features["third"] + rng.normal(0, 0.5, 250)
    in_fractions = ml.get_model(name).fit(features[:200], target[:200] * 0.001).predict(features[200:])
    in_percent = ml.get_model(name).fit(features[:200], target[:200] * 0.1).predict(features[200:])
    # Returns written as 0.001 or as 0.1 (percent) are the same information: the forecast just changes units.
    np.testing.assert_allclose(in_percent, in_fractions * 100, rtol=0.02, atol=1e-3 * np.abs(in_percent).max())


def test_get_model_passes_settings_through_and_rejects_unknown_names():
    assert ml.get_model("ridge", alpha=50.0).steps[-1][1].alpha == 50.0
    assert ml.get_model("random_forest_regression", n_estimators=7).n_estimators == 7
    assert ml.get_model("gradient_boosting_classification", max_iter=3).max_iter == 3
    assert ml.get_model("lasso").regressor.steps[-1][1].alpha == 0.01
    for bad_name in ("xgboost", "", "Linear", None):
        with pytest.raises(ValueError):
            ml.get_model(bad_name)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_information_coefficient_matches_scipy_and_behaves_like_a_rank_correlation(seed):
    rng = np.random.default_rng(seed)
    realised = pd.Series(rng.normal(0, 1, 150), index=pd.date_range("2024-01-01", periods=150, freq="D"))
    predictions = 0.3 * realised + pd.Series(rng.normal(0, 1, 150), index=realised.index)
    spearman = ml.information_coefficient(predictions, realised)
    assert spearman == pytest.approx(scipy_stats.spearmanr(predictions, realised).statistic)
    assert ml.information_coefficient(predictions, realised, method="pearson") == pytest.approx(np.corrcoef(predictions, realised)[0, 1])
    # Rank correlation only cares about the ORDER of the forecasts: any increasing reshaping gives the same score.
    assert ml.information_coefficient(np.exp(predictions), realised) == pytest.approx(spearman)
    assert ml.information_coefficient(predictions * 1000 + 5, realised**3) == pytest.approx(spearman)
    assert ml.information_coefficient(-predictions, realised) == pytest.approx(-spearman)
    assert ml.information_coefficient(realised, realised) == pytest.approx(1.0)
    assert ml.information_coefficient(predictions, realised) == pytest.approx(ml.information_coefficient(realised, predictions))
    # Two Series are matched by date, not by position: shuffling one of them changes nothing.
    shuffled = predictions.sample(frac=1.0, random_state=seed)
    assert ml.information_coefficient(shuffled, realised) == pytest.approx(spearman)
    # Rows missing on either side are left out, and only the overlap is scored.
    with_gaps = predictions.copy()
    with_gaps.iloc[::7] = np.nan
    kept = with_gaps.notna()
    assert ml.information_coefficient(with_gaps, realised) == pytest.approx(scipy_stats.spearmanr(predictions[kept], realised[kept]).statistic)
    assert ml.information_coefficient(predictions.iloc[30:], realised.iloc[:100]) == pytest.approx(
        scipy_stats.spearmanr(predictions.iloc[30:100], realised.iloc[30:100]).statistic)
    assert -1 <= spearman <= 1


def test_information_coefficient_edge_cases():
    assert math.isnan(ml.information_coefficient([1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0]))       # a constant forecast has no order
    assert math.isnan(ml.information_coefficient([1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 5.0]))
    assert ml.information_coefficient([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert ml.information_coefficient([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    for bad_call in (
        lambda: ml.information_coefficient([1.0, 2.0], [1.0, 2.0]),
        lambda: ml.information_coefficient([1.0, 2.0, 3.0], [1.0, 2.0]),
        lambda: ml.information_coefficient([1.0, np.nan, np.nan, 2.0], [1.0, 2.0, 3.0, 4.0]),
        lambda: ml.information_coefficient([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], method="kendall"),
    ):
        with pytest.raises(ValueError):
            bad_call()


@pytest.mark.parametrize("seed", SEEDS)
def test_classification_report_matches_a_row_by_row_count(seed):
    rng = np.random.default_rng(seed)
    realised = rng.choice([-1.0, 0.0, 1.0, np.nan], 300, p=[0.35, 0.1, 0.45, 0.1])
    predicted = rng.choice([-1.0, 1.0, np.nan], 300, p=[0.4, 0.5, 0.1])
    report = ml.classification_report_simple(predicted, realised)
    hits = scored = went_up = said_up = 0
    for guess, outcome in zip(predicted, realised):
        if math.isnan(guess) or math.isnan(outcome) or outcome == 0:
            continue                                        # no forecast, or no direction to score against
        scored += 1
        hits += (guess > 0) == (outcome > 0)
        went_up += outcome > 0
        said_up += guess > 0
    assert report["n_obs"] == scored
    assert report["hit_rate"] == pytest.approx(hits / scored)
    assert report["always_up_hit_rate"] == pytest.approx(went_up / scored)
    assert report["fraction_predicted_up"] == pytest.approx(said_up / scored)
    assert report["edge"] == pytest.approx(hits / scored - max(went_up, scored - went_up) / scored)
    # The naive forecasts score exactly zero edge or worse.
    always_up = ml.classification_report_simple(np.ones(300), realised)
    always_down = ml.classification_report_simple(-np.ones(300), realised)
    assert max(always_up["edge"], always_down["edge"]) == pytest.approx(0.0) and min(always_up["edge"], always_down["edge"]) <= 0
    perfect = ml.classification_report_simple(realised, realised)
    assert perfect["hit_rate"] == 1.0 and perfect["edge"] > 0
    with pytest.raises(ValueError):
        ml.classification_report_simple([1.0, -1.0], [0.0, np.nan])
    with pytest.raises(ValueError):
        ml.classification_report_simple([1.0, -1.0], [1.0])


@pytest.mark.parametrize("seed", SEEDS)
def test_predictions_to_positions_is_a_threshold_rule(seed):
    rng = np.random.default_rng(seed)
    predictions = pd.Series(rng.normal(0, 0.01, 200), index=pd.date_range("2024-01-01", periods=200, freq="D"))
    predictions.iloc[::9] = np.nan
    predictions.iloc[5] = 0.004                            # exactly on the threshold: not beyond it, so flat
    positions = ml.predictions_to_positions(predictions, threshold=0.004, max_position=7)
    expected = [7.0 if value > 0.004 else -7.0 if value < -0.004 else 0.0 for value in predictions]
    np.testing.assert_array_equal(positions, expected)
    assert positions.index.equals(predictions.index) and positions.notna().all() and positions.iloc[5] == 0.0
    no_threshold = ml.predictions_to_positions(predictions.fillna(0.0))
    np.testing.assert_array_equal(no_threshold, np.sign(predictions.fillna(0.0)))
    for bad_call in (
        lambda: ml.predictions_to_positions(predictions, threshold=-0.1),
        lambda: ml.predictions_to_positions(predictions, threshold=np.nan),
        lambda: ml.predictions_to_positions(predictions, max_position=0),
        lambda: ml.predictions_to_positions(predictions.to_numpy()),
    ):
        with pytest.raises(ValueError):
            bad_call()


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("n_components", [1, 3, 6])
def test_pca_factors_match_an_eigen_decomposition_by_hand(seed, n_components):
    rng = np.random.default_rng(seed)
    market = rng.normal(0, 0.01, (400, 1))
    returns = pd.DataFrame(market * rng.uniform(0.5, 1.5, 6) + rng.normal(0, 0.005, (400, 6)), columns=[f"asset_{number}" for number in range(6)])
    result = ml.pca_factors(returns, n_components)
    loadings, factor_returns, residuals = result["loadings"], result["factor_returns"], result["residual_returns"]

    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(returns.to_numpy(), rowvar=False))
    biggest_first = np.argsort(eigenvalues)[::-1]
    np.testing.assert_allclose(result["explained_variance_ratio"], eigenvalues[biggest_first][:n_components] / eigenvalues.sum(), rtol=1e-8)
    for number in range(n_components):
        by_hand = eigenvectors[:, biggest_first[number]]
        by_hand = by_hand if by_hand.sum() >= 0 else -by_hand          # same sign rule: loadings add up to a positive number
        np.testing.assert_allclose(loadings.iloc[:, number], by_hand, atol=1e-7)
    assert (loadings.sum() >= 0).all()
    np.testing.assert_allclose(loadings.T @ loadings, np.eye(n_components), atol=1e-10)      # factors are perpendicular, length 1

    demeaned = returns - returns.mean()
    np.testing.assert_allclose(factor_returns, demeaned @ loadings.to_numpy(), atol=1e-12)
    # Every return splits cleanly into "explained by the factors" plus "residual".
    np.testing.assert_allclose(factor_returns.to_numpy() @ loadings.to_numpy().T + residuals, demeaned, atol=1e-12)
    # The residual has nothing left along any factor, and factor returns don't overlap each other.
    np.testing.assert_allclose(residuals.to_numpy() @ loadings.to_numpy(), 0, atol=1e-12)
    if n_components > 1:
        correlation = np.corrcoef(factor_returns.to_numpy(), rowvar=False)
        np.testing.assert_allclose(correlation, np.eye(n_components), atol=1e-8)
    if n_components == 6:
        np.testing.assert_allclose(residuals, 0, atol=1e-12)           # six factors explain six assets completely
    assert result["explained_variance_ratio"].is_monotonic_decreasing and result["explained_variance_ratio"].sum() <= 1 + 1e-12
    assert loadings.index.equals(returns.columns) and factor_returns.index.equals(returns.index)
    assert result["explained_variance_ratio"].iloc[0] > 0.5            # the planted market factor dominates


@pytest.mark.parametrize("seed", SEEDS)
def test_pca_fitted_on_training_rows_ignores_everything_after_them(seed):
    rng = np.random.default_rng(seed)
    returns = pd.DataFrame(rng.normal(0, 0.01, (300, 5)) + rng.normal(0, 0.01, (300, 1)), columns=list("VWXYZ"))
    fitted = ml.pca_factors(returns, 2, train_len=200)
    changed = returns.copy()
    changed.iloc[200:] = rng.normal(0, 0.05, (100, 5))
    refitted = ml.pca_factors(changed, 2, train_len=200)
    pd.testing.assert_frame_equal(refitted["loadings"], fitted["loadings"])
    pd.testing.assert_series_equal(refitted["explained_variance_ratio"], fitted["explained_variance_ratio"])
    pd.testing.assert_frame_equal(refitted["factor_returns"].iloc[:200], fitted["factor_returns"].iloc[:200])
    pd.testing.assert_frame_equal(ml.pca_factors(returns.iloc[:200], 2)["loadings"], fitted["loadings"])
    # The test rows are projected with the TRAINING mean and loadings.
    training_mean = returns.iloc[:200].mean()
    np.testing.assert_allclose(fitted["factor_returns"].iloc[200:], (returns.iloc[200:] - training_mean) @ fitted["loadings"].to_numpy(), atol=1e-12)
    for bad_call in (
        lambda: ml.pca_factors(returns, 0),
        lambda: ml.pca_factors(returns, 6),
        lambda: ml.pca_factors(returns, 2, train_len=2),
        lambda: ml.pca_factors(returns, 2, train_len=301),
        lambda: ml.pca_factors(returns.to_numpy(), 2),
        lambda: ml.pca_factors(returns.mask(returns > 0.03), 2),
    ):
        with pytest.raises(ValueError):
            bad_call()


# ---------------------------------------------------------------------------
# The whole pipeline
# ---------------------------------------------------------------------------


def test_pipeline_finds_a_planted_edge_and_finds_nothing_where_there_is_none():
    scores = {"planted": [], "nothing": []}
    pnls = {"planted": [], "nothing": []}
    for seed in range(12):
        for label, momentum in (("planted", 0.35), ("nothing", 0.0)):
            prices = positive_prices(seed, n_rows=900, momentum=momentum)
            features, target = ml.align_features_and_target(ml.make_lag_features(prices), ml.make_target(prices))
            predictions = ml.walk_forward_predict(ml.get_model("ridge"), features, target, train_len=300, test_len=100)
            scores[label].append(ml.information_coefficient(predictions, target.loc[predictions.index]))
            positions = ml.predictions_to_positions(predictions)
            pnls[label].append(backtest.run_backtest(prices.loc[positions.index], positions)["pnl"].sum())
    # Next return = 0.35 * this return + noise: the out-of-sample score should be near 0.35 on every seed.
    assert min(scores["planted"]) > 0.2 and np.mean(scores["planted"]) == pytest.approx(0.35, abs=0.08)
    assert all(pnl > 0 for pnl in pnls["planted"])
    # No structure: scores scatter around 0 and the PnL is a coin flip.
    assert abs(np.mean(scores["nothing"])) < 0.05 and max(np.abs(scores["nothing"])) < 0.2
    assert 2 <= sum(pnl > 0 for pnl in pnls["nothing"]) <= 10
