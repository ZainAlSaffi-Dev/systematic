# `systematic.ml`

```python
r"""Basic machine learning on price data, done without fooling yourself.

So basically, ML on prices is easy to *run* and very easy to get *wrong*. The
models are one line each in scikit-learn (sklearn). The hard part is the
plumbing around them, and that's what most of this file is:

1. **Features** (`make_lag_features`): the inputs, built only from data you'd
   actually have at row $t$.
2. **Target** (`make_target`): the thing you predict, the FUTURE return. This
   is the one place in the whole library where we look forward in time, on
   purpose.
3. **Alignment** (`align_features_and_target`): drop the NaN rows from both at
   once, so row $t$ of the features always sits next to row $t$ of the target.
4. **Validation** (`walk_forward_predict`): train on the past, predict the next
   block, slide forward, repeat. Never shuffle.
5. **Scoring** (`information_coefficient`, `classification_report_simple`):
   how good are the out-of-sample predictions, compared with a trivial guess?
6. **Trading it** (`predictions_to_positions`): turn forecasts into positions
   for `backtest.run_backtest`.

Plus `pca_factors` for the unsupervised side (finding common factors like
"the market" in a panel of returns).

Three rules that the old competition code broke, and this file exists to stop:

- **Never predict price LEVELS.** Tomorrow's price is about today's price, so
  any model gets $R^2 \approx 0.99$ just by copying today's price ("persistence"). That
  number tells you nothing. Predict the *return* (or its sign) instead.
- **Never shuffle a time series** (no `train_test_split(..., shuffle=True)`,
  which is sklearn's default!). Shuffling puts rows from the future into your
  training set, right next to the rows you test on.
- **Never fit anything on the full sample** (scalers, PCA factors, the model)
  and then "test" on part of it. Fit on the training rows only.

## The models, in 2-3 lines each

Regression models predict a number (the next return). Classification models
predict a label (up = $+1$ or down = $-1$).

- **linear** (`LinearRegression`): fits a straight-line (weighted sum) of the
  features by least squares. Works when the signal is weak and roughly linear,
  which on returns is most of the time. Breaks with many correlated features
  (coefficients blow up).
- **ridge** (`Ridge`): linear regression plus a penalty on the size of the
  coefficients ($L_2$ penalty), which shrinks them towards 0. Same as linear but
  stable when features are correlated. Needs scaling.
- **lasso** (`Lasso`): linear regression with an $L_1$ penalty, which sets weak
  coefficients to exactly 0, so it picks features for you. Unstable when two
  features carry the same information (it picks one at random). Needs scaling.
- **logistic** (`LogisticRegression`): linear model for up/down. It squashes a
  weighted sum through an S-curve into a probability of "up". The
  classification twin of ridge (it has the same $L_2$ penalty by default).
- **svm_regression / svm_classification** (`SVR` / `SVC`): support vector
  machines. With the default RBF kernel they measure how similar a new row is
  to the training rows and predict from the most similar ones, so they can
  bend to non-linear patterns. Slow beyond ~10,000 rows and very sensitive to
  scaling and to `C`.
- **random_forest_regression / _classification**: averages many decision trees
  (each a sequence of yes/no splits like "is `return_lag_1` above 0.002?"), each grown
  on a random resample of the rows. Finds non-linear effects and interactions
  without scaling, but on noisy data deep trees memorise the noise.
- **gradient_boosting_regression / _classification**
  (`HistGradientBoosting...`): builds small trees one after another, each one
  fixing the errors of the ones before it. Usually the strongest model on
  tabular data, and also the easiest to overfit on returns.

**Which ones need scaling?** Anything that measures distances or penalises
coefficient size: ridge, lasso, logistic, SVM. A feature measured in dollars
(values around 100) would dominate one measured in returns (around 0.01) just
because its numbers are bigger. `StandardScaler` rescales every feature to mean
0, standard deviation 1, using the TRAINING rows only (it's inside a sklearn
`Pipeline`, so `fit` learns the mean and std from the rows you fit on). Trees
(random forest, boosting) split on thresholds, so scaling changes nothing for
them, and plain linear regression just rescales its coefficients.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from systematic import signals
from systematic.validation import walk_forward_splits

# Every name `get_model` understands. Handy for looping over all of them in a notebook.
MODEL_NAMES = (
    "linear",
    "ridge",
    "lasso",
    "logistic",
    "svm_regression",
    "svm_classification",
    "random_forest_regression",
    "random_forest_classification",
    "gradient_boosting_regression",
    "gradient_boosting_classification",
)

# The ones that predict an up/down label instead of a number.
CLASSIFICATION_MODELS = ("logistic", "svm_classification", "random_forest_classification", "gradient_boosting_classification")


# ---------------------------------------------------------------------------
# Input checks (private: the leading underscore means "not part of the API")
# ---------------------------------------------------------------------------


def _check_price_series(prices, min_length: int = 3) -> None:
    """Complain clearly if `prices` isn't a usable single-asset price Series."""
    if not isinstance(prices, pd.Series):
        raise ValueError(
            f"prices must be a pandas Series (one asset), got {type(prices).__name__}. "
            "For a table of assets, pick one column: prices['ASSET']"
        )
    if len(prices) < min_length:
        raise ValueError(f"prices is too short: need at least {min_length} rows, got {len(prices)}")
    if prices.isna().any():
        raise ValueError("prices has NaNs: fill or drop them first (see data.load_price_panel)")
    if (prices <= 0).any():
        raise ValueError("prices must be positive to compute returns. For a spread, use spread.diff() instead")


def _check_positive_int(value, name: str, minimum: int = 1) -> None:
    """Complain clearly if a length or horizon isn't a sensible whole number."""
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be a whole number >= {minimum}, got {value!r}")


# ---------------------------------------------------------------------------
# Features and target
# ---------------------------------------------------------------------------


def make_lag_features(
    prices: pd.Series,
    lags: tuple[int, ...] = (1, 2, 5),
    zscore_window: int = 20,
    vol_window: int = 20,
    imbalance: pd.Series | None = None,
) -> pd.DataFrame:
    r"""Build a table of model inputs (features) from one asset's prices, using only the past.

    Why you'd use it: a model can only learn from what you feed it. These are
    the standard starting features for short-horizon prediction: recent
    returns, how stretched the price is from its average, and how jumpy it's
    been. Every value on row $t$ uses prices up to and including row $t$, never
    after, so a model trained on them can't cheat.

    Args:
        prices: a pandas Series of one asset's prices (e.g. the mid price).
            Must be positive with no NaNs.
        lags: which past one-step returns to include. Lag 1 is the most recent
            return (from row $t-1$ to row $t$), lag 2 the one before that ($t-2$
            to $t-1$), and so on. More lags = more features = more ways to overfit.
        zscore_window: rows used for the rolling z-score of the price (how many
            standard deviations it sits from its recent average).
        vol_window: rows used for the rolling volatility (standard deviation of
            recent returns).
        imbalance: optional extra feature, e.g. `orderbook.book_imbalance(book)`.
            Must have the same index as `prices`. Only pass values that were
            known at each row (a snapshot of the book at row $t$ is fine).

    Returns:
        A DataFrame with the same index as `prices` and columns
        `return_lag_1`, `return_lag_2`, ..., `zscore_{zscore_window}`,
        `volatility_{vol_window}` (and `imbalance` if given). The first rows are
        NaN while the windows fill up (up to `max(max(lags), zscore_window,
        vol_window)` rows). `align_features_and_target` drops them for you.

    Note: Changing this for your data:
        Add your own columns the same way: anything computed with `.shift(k)`
        for $k \ge 0$, `.rolling(...)`, `.ewm(...)` or `.diff()` only looks
        backwards. For several assets, call this once per asset, or build
        cross-asset features (e.g. the market's return) and join them.

    Warning: When it breaks:
        If you add a column computed with `.shift(-k)`, a `.rolling(...,
        center=True)` window, or a statistic of the whole series (like
        `prices.mean()`), you've put the future into the features and every
        result downstream is fake. Also: don't add the raw price level as a
        feature for a tree model; it'll split on "what era is this" instead of
        anything that repeats.

    Examples:
        >>> features = make_lag_features(mid, lags=(1, 2, 5))
    """
    _check_price_series(prices)
    if not isinstance(lags, (tuple, list)) or len(lags) == 0:
        raise ValueError(f"lags must be a non-empty list or tuple of whole numbers, e.g. (1, 2, 5), got {lags!r}")
    for lag in lags:
        _check_positive_int(lag, "each lag")
    _check_positive_int(zscore_window, "zscore_window", minimum=2)
    _check_positive_int(vol_window, "vol_window", minimum=2)
    if imbalance is not None and not isinstance(imbalance, pd.Series):
        raise ValueError("imbalance must be a pandas Series with the same index as prices")
    if imbalance is not None and not imbalance.index.equals(prices.index):
        raise ValueError("imbalance must have the same index as prices: build it from the same book")

    # One-step returns: return[t] = price[t] / price[t-1] - 1. Uses rows t and t-1 only.
    one_step_returns = signals.simple_returns(prices)

    features = pd.DataFrame(index=prices.index)
    for lag in lags:
        # .shift(k) with k >= 0 moves values DOWN the table, i.e. row t gets the value
        # from row t-k. That's looking backwards, so it's safe.
        # Lag 1 = shift(0) = the return that just happened (t-1 to t). Our target is the
        # NEXT return (t to t+1), so this one is "1 step before the target", hence lag 1.
        features[f"return_lag_{lag}"] = one_step_returns.shift(lag - 1)

    # How many standard deviations the price is from its rolling average (rows t-window+1..t).
    features[f"zscore_{zscore_window}"] = signals.zscore(prices, window=zscore_window)

    # Rolling volatility: the standard deviation of the last `vol_window` returns.
    # Tells the model whether we're in a calm or a jumpy period.
    features[f"volatility_{vol_window}"] = one_step_returns.rolling(vol_window).std()

    if imbalance is not None:
        features["imbalance"] = imbalance
    return features


def make_target(prices: pd.Series, horizon: int = 1, kind: str = "regression") -> pd.Series:
    r"""The thing the model predicts: the return over the NEXT `horizon` rows (or its sign).

    It is the price `horizon` rows ahead divided by today's price, minus 1.
    For "classification" the target is the sign of that return.

    Why you'd use it: you trade on what happens next, so that's what you
    predict. We predict the *return*, not the price: predicting tomorrow's price
    level gets $R^2 \approx 0.99$ for free by copying today's price, which tells you
    nothing (see the module docstring).

    THIS IS THE ONLY PLACE IN THE LIBRARY THAT LOOKS INTO THE FUTURE. That's
    allowed here and only here, because the target is the *answer* the model
    is graded against, not something it gets to see when it makes a decision.
    It must never end up in the features.

    Args:
        prices: a pandas Series of one asset's prices. Positive, no NaNs.
        horizon: how many rows ahead. 1 = next row's return. Bigger horizons
            make the targets of neighbouring rows overlap (rows $t$ and $t+1$ share
            $h - 1$ of the same price moves), so use an embargo of at
            least $h - 1$ in `walk_forward_predict`.
        kind: "regression" for the return itself (a number), or
            "classification" for its direction: +1 if it went up, -1 if down.

    Returns:
        A pandas Series named "target" with the same index as `prices`.
        Row $t$ is the return from row $t$ to row $t+h$. The LAST $h$
        rows are NaN (there's no future to look at). For "classification",
        rows where the price didn't move at all are also NaN (there's no
        direction to learn), and get dropped by `align_features_and_target`.

    Note: Changing this for your data:
        For log returns use `np.log(prices.shift(-horizon) / prices)`. For a
        spread (which can be negative) use `spread.shift(-horizon) - spread`,
        the change instead of the return.

    Warning: When it breaks:
        On tick data with a big tick size the price often doesn't move, so
        "classification" drops lots of rows. Also, the overlap problem above:
        with horizon 10 and no embargo, the last training rows share 9 of
        their 10 price moves with the first test rows.

    Examples:
        >>> target = make_target(mid, horizon=1, kind="regression")
    """
    _check_positive_int(horizon, "horizon")
    _check_price_series(prices, min_length=horizon + 2)
    if kind not in ("regression", "classification"):
        raise ValueError(f'kind must be "regression" or "classification", got {kind!r}')

    # LOOK-AHEAD ON PURPOSE. .shift(-horizon) moves values UP the table: row t gets the
    # price from row t+horizon. That's the future. It's fine HERE because this is the
    # answer key the model is graded against, never an input. Don't copy it anywhere else.
    future_price = prices.shift(-horizon)
    future_return = future_price / prices - 1

    if kind == "regression":
        return future_return.rename("target")

    # Direction: +1 for up, -1 for down. A return of exactly 0 has no direction, so it's NaN.
    # (np.sign gives 0 for those; .replace turns that 0 into NaN. NaN stays NaN.)
    direction = np.sign(future_return).replace(0.0, np.nan)
    return direction.rename("target")


def align_features_and_target(features: pd.DataFrame, target: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Drop every row where the features OR the target is NaN, from both at the same time.

    Why you'd use it: features have NaNs at the start (warm-up of rolling
    windows) and the target has NaNs at the end (no future yet). If you
    `.dropna()` them separately they end up different lengths, and if you then
    pass `.values` to sklearn, row $t$ of the features gets paired with some
    other row's target. That bug is silent and ruins everything. Doing it
    together, matched by index, makes it impossible.

    Args:
        features: DataFrame of inputs, one row per timestamp (from `make_lag_features`).
        target: Series of targets with the same kind of index (from `make_target`).

    Returns:
        `(features, target)`: the same objects cut down to the rows where
        everything is present. They have exactly the same index, in time order.

    Note: Changing this for your data:
        Rows are matched by index label, not position, so the two inputs can
        have different lengths. If your indexes are different types (dates in
        one, integers in the other) nothing will match: fix that first.

    Warning: When it breaks:
        If one feature is NaN for most of the history (say a 500-row window),
        this throws away all those rows. Check `len(features)` before and after.

    Examples:
        >>> features, target = align_features_and_target(make_lag_features(mid), make_target(mid))
    """
    if not isinstance(features, pd.DataFrame):
        raise ValueError(f"features must be a pandas DataFrame, got {type(features).__name__}")
    if not isinstance(target, pd.Series):
        raise ValueError(f"target must be a pandas Series, got {type(target).__name__}")
    if "target" in features.columns:
        raise ValueError("features has a column called 'target': that's the answer, it can't be an input")

    # Stick them side by side, matched by index label. Rows that exist in only one get NaN.
    both = pd.concat([features, target.rename("target")], axis=1, join="inner")
    # Now one dropna on the combined table removes a row from both at once.
    both = both.dropna()
    if len(both) == 0:
        raise ValueError("no rows left after dropping NaNs: do features and target share the same index?")
    return both.drop(columns="target"), both["target"]


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def get_model(name: str, **params):
    """Build a fresh sklearn model by name, with scaling added where it's needed.

    Why you'd use it: so every model in a comparison is set up the same way
    (same scaling rules, same random seed), and you can loop over names. See
    the module docstring for 2-3 lines on how each model works.

    | name | what it predicts | scaled? |
    |---|---|---|
    | "linear" | number | no (doesn't change the predictions) |
    | "ridge", "lasso" | number | yes |
    | "logistic" | +1 / -1 | yes |
    | "svm_regression" | number | yes |
    | "svm_classification" | +1 / -1 | yes |
    | "random_forest_regression" / "_classification" | number / +1,-1 | no (trees) |
    | "gradient_boosting_regression" / "_classification" | number / +1,-1 | no (trees) |

    Args:
        name: one of `MODEL_NAMES` above.
        **params: settings passed to the sklearn model, overriding our
            defaults, e.g. `get_model("ridge", alpha=10.0)`. The key ones:
            ridge/lasso `alpha` (bigger = more shrinkage), logistic/SVM `C`
            (SMALLER = more shrinkage, it's the inverse), trees `max_depth`
            and `min_samples_leaf` (smaller depth / bigger leaves = simpler
            model), boosting `learning_rate` and `max_iter`.

    Returns:
        An unfitted sklearn estimator (sometimes a `Pipeline` of
        `StandardScaler` + model). Call `.fit(features, target)` and
        `.predict(features)` on it like any sklearn model.

    Note: Changing this for your data:
        Our tree defaults are deliberately small (`max_depth` 3-4, at least 20
        rows per leaf) because returns are mostly noise and deep trees just
        memorise it. With much more data, or a stronger signal, let them grow.
        For lasso and SVM regression the target is also standardised (rescaled
        to mean 0, std 1) inside, because their `alpha`/`epsilon` are measured
        in units of the target: returns are ~0.01, so sklearn's defaults would
        shrink everything to a flat line. Predictions come back in return units.

    Warning: When it breaks:
        Default settings are a starting point, not tuned. Tuning them on the
        same rows you test on is leakage too: tune inside the training window
        only (e.g. with `validation.walk_forward_backtest`, or a time-ordered
        split of the training rows).

    Examples:
        >>> model = get_model("ridge", alpha=10.0)
        >>> predictions = walk_forward_predict(model, features, target, train_len=500, test_len=100)
    """
    if name not in MODEL_NAMES:
        raise ValueError(f"unknown model {name!r}. Pick one of: {', '.join(MODEL_NAMES)}")

    # Our defaults first; anything the caller passes in `params` overwrites them.
    # random_state=0 makes the random parts (tree resampling) the same every run.
    if name == "linear":
        return LinearRegression(**params)
    if name == "ridge":
        # Pipeline = run the steps in order: first rescale the features, then fit the model.
        return make_pipeline(StandardScaler(), Ridge(**{"alpha": 1.0, **params}))
    if name == "lasso":
        model = make_pipeline(StandardScaler(), Lasso(**{"alpha": 0.01, **params}))
        # TransformedTargetRegressor rescales the TARGET too (fitted on training rows only),
        # so alpha=0.01 means "0.01 standard deviations of the target", whatever its units.
        return TransformedTargetRegressor(regressor=model, transformer=StandardScaler())
    if name == "logistic":
        # No penalty strength is set here: scikit-learn's own default is used (C=1.0). Newer
        # scikit-learn versions rename C, so naming it here would warn on them.
        return make_pipeline(StandardScaler(), LogisticRegression(**params))
    if name == "svm_regression":
        # Same target-scaling reason as lasso: epsilon (the "don't care" zone around the
        # prediction) defaults to 0.1, which is 10% in return units, bigger than every return.
        model = make_pipeline(StandardScaler(), SVR(**{"C": 1.0, **params}))
        return TransformedTargetRegressor(regressor=model, transformer=StandardScaler())
    if name == "svm_classification":
        return make_pipeline(StandardScaler(), SVC(**{"C": 1.0, **params}))

    tree_defaults = {"max_depth": 4, "min_samples_leaf": 20, "random_state": 0}
    if name == "random_forest_regression":
        return RandomForestRegressor(**{"n_estimators": 100, **tree_defaults, **params})
    if name == "random_forest_classification":
        return RandomForestClassifier(**{"n_estimators": 100, **tree_defaults, **params})

    # early_stopping=False: otherwise sklearn quietly holds back a random 10% of the
    # training rows on big datasets, which makes results depend on the row count.
    boosting_defaults = {"max_iter": 100, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 20,
                         "early_stopping": False, "random_state": 0}
    if name == "gradient_boosting_regression":
        return HistGradientBoostingRegressor(**{**boosting_defaults, **params})
    return HistGradientBoostingClassifier(**{**boosting_defaults, **params})


# ---------------------------------------------------------------------------
# Walk-forward prediction
# ---------------------------------------------------------------------------


def walk_forward_predict(
    model,
    features: pd.DataFrame,
    target: pd.Series,
    train_len: int,
    test_len: int,
    embargo: int = 0,
    expanding: bool = True,
) -> pd.Series:
    r"""Out-of-sample predictions: train on the past, predict the next block, slide forward, repeat.

    Why you'd use it: this is the honest way to test a model on time series.
    Every prediction is made by a model that was trained only on rows BEFORE
    the row it predicts, which is exactly the situation you'd be in live. A
    single shuffled train/test split (sklearn's `train_test_split` default)
    leaks the future into training and makes noise look like signal.

    How the folds go (with `expanding=True`):

        fold 1: train rows [0, train_len)            test the next test_len rows
        fold 2: train rows [0, train_len + test_len)  test the next test_len rows
        ...

    Each fold gets a fresh copy of the model (`sklearn.base.clone`) fitted from
    scratch, so nothing learnt on later data carries back.

    Args:
        model: an unfitted sklearn estimator, e.g. from `get_model`.
        features: DataFrame of inputs with no NaNs (run `align_features_and_target`).
        target: Series of targets with exactly the same index as `features`.
        train_len: rows in the first training window. Bigger = more stable fit
            but fewer test rows.
        test_len: rows predicted per fold before refitting. Smaller = refit more
            often (slower, adapts faster).
        embargo: rows skipped between the end of training and the start of the
            test block. Use at least $h - 1$ for an $h$-step target ($h$ = the
            target's `horizon`): the target of the last training row $T$ covers
            prices up to row $T + h$, so with a smaller gap it overlaps the
            first test row's target (the training set would contain part of
            the answer).
        expanding: True = each training window starts at row 0 and grows.
            False = a rolling window of exactly `train_len` rows (forgets old
            data, adapts to regime changes, but fits on less).

    Returns:
        A pandas Series named "prediction", indexed by the test rows only (the
        first `train_len + embargo` rows never get a prediction, since there's
        nothing before them to train on), and the last few rows that don't fill
        a whole `test_len` block are left out too. Line it up with the target using
        `target.loc[predictions.index]`.

    Note: Changing this for your data:
        For a probability of "up" instead of a hard +1/-1 from a classifier,
        swap `.predict` for `.predict_proba(...)[:, 1]` in the loop below.

    Warning: When it breaks:
        The model is clean, but your features might not be. If a feature was
        built with a full-sample statistic (a PCA, a scaler, a hedge ratio fit
        on all rows), the future already leaked in before this function ran.
        Also, running this 50 times with different settings and keeping the
        best is overfitting too, just slower.

    Examples:
        >>> predictions = walk_forward_predict(get_model("ridge"), features, target, train_len=500, test_len=100)
        >>> information_coefficient(predictions, target.loc[predictions.index])
    """
    if not isinstance(features, pd.DataFrame) or not isinstance(target, pd.Series):
        raise ValueError("features must be a DataFrame and target a Series (see align_features_and_target)")
    if not features.index.equals(target.index):
        raise ValueError("features and target have different indexes: run align_features_and_target first")
    if features.isna().to_numpy().any() or target.isna().any():
        raise ValueError("features or target has NaNs: run align_features_and_target first")
    _check_positive_int(train_len, "train_len", minimum=2)
    _check_positive_int(test_len, "test_len")
    _check_positive_int(embargo, "embargo", minimum=0)
    if train_len + embargo + test_len > len(features):
        raise ValueError(
            f"not enough rows: train_len + embargo + test_len = {train_len + embargo + test_len}, "
            f"but there are only {len(features)} rows"
        )

    # sklearn wants plain arrays. Positions (0, 1, 2, ...) from here on, not index labels.
    feature_values = features.to_numpy()
    target_values = target.to_numpy()

    # The fold layout (which row positions train, which test) comes from validation.py.
    folds = walk_forward_splits(len(features), train_len, test_len, embargo=embargo, expanding=expanding)

    all_predictions = []
    for train_rows, test_rows in folds:
        # The whole point of this function, checked on every fold: every training row
        # comes strictly before the test block, with at least `embargo` rows in between.
        assert train_rows.max() + embargo < test_rows.min(), "training rows overlap the test block"

        # clone = a brand-new copy of the model with the same settings but nothing learnt yet.
        fold_model = clone(model)
        fold_model.fit(feature_values[train_rows], target_values[train_rows])
        fold_predictions = fold_model.predict(feature_values[test_rows])
        # Put the predictions back on the original index (timestamps) of the test rows.
        all_predictions.append(pd.Series(fold_predictions, index=features.index[test_rows]))

    return pd.concat(all_predictions).rename("prediction")


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def information_coefficient(predictions, realised, method: str = "spearman") -> float:
    r"""The IC: correlation between what you predicted and what actually happened.

    It is the correlation between the forecasts and the realised returns
    (of ranks for Spearman, of raw values for Pearson).

    Why you'd use it: it's the standard score for return forecasts. Spearman
    (the default) is the correlation of the RANKS, so it only asks "when you
    predicted a bigger return, was the return actually bigger?" and isn't
    thrown off by a few huge outlier days.

    Don't expect big numbers. Returns are mostly noise, so even a good model
    explains a tiny slice of them: $R^2$ on returns of 0.001 to 0.01 is normal, and
    an IC of 0.02-0.05 can be worth real money, because you get to use it on
    thousands of trades (the edge per trade is small, but it adds up and the
    noise averages out). Rough noise level: an IC closer to zero than 2 divided by the square
    root of the number of independent predictions could be pure luck (that is
    0.04 for 2,500 predictions).

    This is the **time-series** IC (one asset, correlation across time). The
    cross-sectional IC (across assets, one day at a time, then averaged) is the
    same function applied to each row of a panel.

    Args:
        predictions: Series (or array) of forecasts.
        realised: Series (or array) of the returns that actually happened, same
            length. If both are Series they're matched by index.
        method: "spearman" (ranks, default) or "pearson" (raw values; more
            sensitive to outliers).

    Returns:
        A float between -1 and 1. Around 0 = no skill. Negative = your signal
        works backwards (flip it, but find out why first). NaN if either input
        is constant (no variation, so no correlation).

    Note: Changing this for your data:
        For a classifier's +1/-1 output, use `classification_report_simple`
        instead (an IC on two values is mostly a hit rate in disguise).

    Warning: When it breaks:
        With overlapping targets (`horizon` above 1) neighbouring rows are nearly the
        same observation, so the noise band above is too narrow: the number of independent
        predictions is really about the number of rows divided by `horizon`. And trying 20 models and reporting the best IC
        overstates it.

    Examples:
        >>> ic = information_coefficient(predictions, target.loc[predictions.index])
    """
    if method not in ("spearman", "pearson"):
        raise ValueError(f'method must be "spearman" or "pearson", got {method!r}')
    if isinstance(predictions, pd.Series) and isinstance(realised, pd.Series):
        # Match by index label and keep rows present in both.
        both = pd.concat([predictions.rename("prediction"), realised.rename("realised")], axis=1, join="inner")
    else:
        if len(predictions) != len(realised):
            raise ValueError(f"predictions and realised have different lengths ({len(predictions)} vs {len(realised)})")
        both = pd.DataFrame({"prediction": np.asarray(predictions, dtype=float),
                             "realised": np.asarray(realised, dtype=float)})
    both = both.dropna()
    if len(both) < 3:
        raise ValueError(f"need at least 3 rows where both predictions and realised exist, got {len(both)}")
    # A constant column has no ranks to compare, so the correlation is undefined.
    if both["prediction"].nunique() < 2 or both["realised"].nunique() < 2:
        return float("nan")

    if method == "spearman":
        # scipy returns (correlation, p_value). We skip the p-value on purpose: it assumes
        # independent rows, which overlapping returns aren't (see "When it breaks").
        return float(stats.spearmanr(both["prediction"], both["realised"]).statistic)
    return float(stats.pearsonr(both["prediction"], both["realised"]).statistic)


def classification_report_simple(predicted_sign, realised_sign) -> dict:
    r"""Hit rate of up/down predictions, next to the trivial guess of "always up".

    Why you'd use it: a 53% hit rate sounds good until you see the price went
    up 54% of the time, so "always predict up" beats your model. This puts the
    two numbers side by side.

    Args:
        predicted_sign: Series or array of predictions, +1 (up) or -1 (down).
            Anything positive counts as up, negative as down.
        realised_sign: what actually happened, +1 or -1 (e.g. a
            `make_target(..., kind="classification")`). Rows where it's 0 or NaN
            (no move) are skipped: there's no direction to hit.

    Returns:
        A dict with:
        `hit_rate`: fraction of rows where the predicted direction was right.
        `always_up_hit_rate`: the hit rate you'd get by always saying "up"
        (just the fraction of rows that went up).
        `edge`: `hit_rate` minus the better of `always_up_hit_rate` and one
        minus it, i.e. how much you beat the better of "always up" and "always down".
        Positive = better than the trivial guess. Note the trivial guess
        peeks a little (it knows which way the test period trended), so this is
        a tough bar.
        `fraction_predicted_up`: how often the model said "up". Near 1.0 means
        it just learnt "always up".
        `n_obs`: rows used.

    Note: Changing this for your data:
        If your realised values are returns, pass `np.sign(returns)`.

    Warning: When it breaks:
        Hit rate ignores how BIG the moves are. A model can be right 55% of the
        time on tiny moves and wrong on the big ones, and still lose money.
        Always backtest the PnL too.

    Examples:
        >>> classification_report_simple(predictions, target.loc[predictions.index])
    """
    if isinstance(predicted_sign, pd.Series) and isinstance(realised_sign, pd.Series):
        both = pd.concat([predicted_sign.rename("predicted"), realised_sign.rename("realised")], axis=1, join="inner")
    else:
        if len(predicted_sign) != len(realised_sign):
            raise ValueError(
                f"predicted_sign and realised_sign have different lengths ({len(predicted_sign)} vs {len(realised_sign)})"
            )
        both = pd.DataFrame({"predicted": np.asarray(predicted_sign, dtype=float),
                             "realised": np.asarray(realised_sign, dtype=float)})
    both = both.dropna()
    # Skip rows where nothing moved: you can't be right or wrong about a direction there.
    both = both[both["realised"] != 0]
    if len(both) == 0:
        raise ValueError("no rows with a realised direction (all NaN or 0)")

    predicted_up = both["predicted"] > 0
    realised_up = both["realised"] > 0
    hit_rate = float((predicted_up == realised_up).mean())
    always_up_hit_rate = float(realised_up.mean())
    return {
        "hit_rate": hit_rate,
        "always_up_hit_rate": always_up_hit_rate,
        "edge": hit_rate - max(always_up_hit_rate, 1.0 - always_up_hit_rate),
        "fraction_predicted_up": float(predicted_up.mean()),
        "n_obs": len(both),
    }


# ---------------------------------------------------------------------------
# PCA factors
# ---------------------------------------------------------------------------


def pca_factors(returns: pd.DataFrame, n_components: int, train_len: int | None = None) -> dict:
    r"""Find the few common factors that drive a panel of returns, and what's left after removing them.

    Why you'd use it: in a stock panel most of the daily movement is shared
    (everything goes up on a good day). PCA (principal component analysis)
    finds those shared patterns as **factors**: the first one is usually "the
    market", the next few are sectors or styles. What's left after removing
    them, the **residual returns**, is the asset-specific part, and that's the
    input to PCA stat arb (trade residuals that drifted too far).

    How it works in 2 lines: PCA finds the weighted average of the assets that
    moves the most (factor 1), then the one that moves the most while being
    uncorrelated with factor 1 (factor 2), and so on. The weights are the
    **loadings**.

    Args:
        returns: DataFrame of returns, one column per asset, one row per
            timestamp, no NaNs (e.g. `signals.simple_returns(prices).dropna()`).
        n_components: how many factors to keep. Look at
            `explained_variance_ratio` to choose: keep the ones that clearly
            stand out. More factors = smaller residuals but you start removing
            the very signal you want to trade.
        train_len: if given, PCA is fitted on the first `train_len` rows only
            and then applied to every row. Use this for anything you'll test
            out of sample: a factor model fitted on all rows has seen the test
            period (that was a real bug in the old competition code). `None` =
            fit on all rows, fine for exploring, NOT for backtesting.

    Returns:
        A dict with:
        `loadings`: DataFrame (assets $\times$ factors), how much each asset
        loads on each factor. Signs are flipped so each factor's loadings sum
        to a positive number (so factor 1 goes UP when the market goes up).
        `explained_variance_ratio`: Series, the fraction of total variance each
        factor explains (in the rows it was fitted on).
        `factor_returns`: DataFrame (time $\times$ factors), each factor's return
        per row (the demeaned asset returns times the loadings).
        `residual_returns`: DataFrame like `returns`: returns minus their mean
        minus the part explained by the factors (the factor returns times the
        loadings). The mean is taken over the fit rows.

    Note: Changing this for your data:
        Assets with big volatility dominate PCA on raw returns. To give every
        asset an equal say, divide each column by its (training) standard
        deviation first, i.e. PCA on the correlation matrix instead of the
        covariance matrix.

    Warning: When it breaks:
        With fewer rows than assets the factors are mostly noise. The factors
        also change over time, so a fit from 2 years ago can be stale: refit on
        a rolling window. Factor 2 onwards often flip sign or swap order
        between fits, so don't compare them blindly across windows.

    Examples:
        >>> factors = pca_factors(returns, n_components=3, train_len=250)
        >>> factors["explained_variance_ratio"]
    """
    if not isinstance(returns, pd.DataFrame):
        raise ValueError(f"returns must be a DataFrame (one column per asset), got {type(returns).__name__}")
    if returns.isna().to_numpy().any():
        raise ValueError("returns has NaNs (the first row of pct_change is NaN): use .dropna() first")
    n_rows, n_assets = returns.shape
    _check_positive_int(n_components, "n_components")
    if n_components > min(n_rows, n_assets):
        raise ValueError(f"n_components can be at most min(rows, assets) = {min(n_rows, n_assets)}, got {n_components}")
    if train_len is not None:
        _check_positive_int(train_len, "train_len", minimum=n_components + 1)
        if train_len > n_rows:
            raise ValueError(f"train_len ({train_len}) is longer than returns ({n_rows} rows)")
    fit_rows = returns if train_len is None else returns.iloc[:train_len]

    # sklearn's PCA subtracts each column's mean (from the fit rows) before finding the factors.
    pca = PCA(n_components=n_components)
    pca.fit(fit_rows.to_numpy())

    # components_ has one row per factor, one column per asset. A factor and minus itself
    # explain the same variance, so PCA's sign is arbitrary. Flip each so its loadings
    # sum to a positive number: then factor 1 rises when most assets rise.
    signs = np.where(pca.components_.sum(axis=1) < 0, -1.0, 1.0)
    components = pca.components_ * signs[:, None]
    factor_names = [f"factor_{number}" for number in range(1, n_components + 1)]

    # Factor return on row t = sum over assets of loading * (return - training mean).
    demeaned_returns = returns.to_numpy() - pca.mean_
    factor_returns = demeaned_returns @ components.T
    # The part of each asset's return the factors explain: factor returns times loadings.
    explained_part = factor_returns @ components
    residual_returns = demeaned_returns - explained_part

    return {
        "loadings": pd.DataFrame(components.T, index=returns.columns, columns=factor_names),
        "explained_variance_ratio": pd.Series(pca.explained_variance_ratio_, index=factor_names),
        "factor_returns": pd.DataFrame(factor_returns, index=returns.index, columns=factor_names),
        "residual_returns": pd.DataFrame(residual_returns, index=returns.index, columns=returns.columns),
    }


# ---------------------------------------------------------------------------
# From predictions to positions
# ---------------------------------------------------------------------------


def predictions_to_positions(predictions: pd.Series, threshold: float = 0.0, max_position: float = 1) -> pd.Series:
    r"""Turn forecasts into positions: long when the forecast is high, short when low, flat in between.

    Why you'd use it: a model gives you a number; a backtest needs a position.
    The threshold stops you trading on forecasts too small to beat your costs.

    The position is `+max_position` (long) when the forecast is above
    `threshold`, `-max_position` (short) when it is below `-threshold`, and 0
    (flat) otherwise.

    Args:
        predictions: Series of forecasts (returns, or +1/-1 from a classifier),
            e.g. from `walk_forward_predict`.
        threshold: how big a forecast must be before you trade it. 0 = always
            in the market. Bigger = fewer, more confident trades and lower costs.
            A good start is around the cost of a round trip, in return units
            (e.g. 0.001 for 10 bps).
        max_position: units to hold when you trade.

    Returns:
        A Series of positions with the same index as `predictions`. NaN
        forecasts become 0 (flat). Pass it to `backtest.run_backtest(prices.loc[positions.index], positions)`.
        The backtester shifts positions by one row, so the forecast made on
        row $t$ is held over the move from $t$ to $t+1$, which is exactly what a
        horizon-1 target predicted.

    Note: Changing this for your data:
        For sizing in proportion to confidence, use
        `(predictions / predictions.abs().max() * max_position)` instead, or
        scale by the forecast divided by its rolling standard deviation.

    Warning: When it breaks:
        With `threshold` 0 a forecast that wobbles around 0 flips long/short
        every row and costs eat everything. Check turnover in the backtest.

    Examples:
        >>> positions = predictions_to_positions(predictions, threshold=0.0005, max_position=10)
    """
    if not isinstance(predictions, pd.Series):
        raise ValueError(f"predictions must be a pandas Series, got {type(predictions).__name__}")
    # "not threshold >= 0" also catches NaN, which would silently make every position 0.
    if not threshold >= 0:
        raise ValueError(f"threshold must be 0 or more (it's used as +/- threshold), got {threshold}")
    if max_position <= 0:
        raise ValueError("max_position must be positive")
    positions = pd.Series(0.0, index=predictions.index, name="position")
    positions.loc[predictions > threshold] = max_position
    positions.loc[predictions < -threshold] = -max_position
    return positions
```
