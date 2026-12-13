# `systematic.stats_tests`

```python
r"""Statistical tests for stat arb: is this spread worth trading?

Every strategy in this library bets on one idea: some series (a spread, a
basket premium, a hedged portfolio) keeps coming back to its average. These
tests check that idea **before** you put money on it.

The tests come in groups:

1. **Stationarity** (`adf_test`, `kpss_test`, `stationarity_check`): does the
   series have a fixed average it keeps returning to?
2. **Cointegration** (`engle_granger_test`, `johansen_test`,
   `find_cointegrated_pairs`): do two or more prices that each wander off stay
   tied together, so that some mix of them is stationary?
3. **Mean reversion strength** (`hurst_exponent`, `variance_ratio_test`): how
   strongly does it snap back?
4. **Checks on returns and leftovers** (`ljung_box_test`, `normality_test`):
   is there autocorrelation left, and how fat are the tails?
5. **Lead and lag** (`granger_causality_test`): do the past moves of one
   series help predict the next move of another?
6. **Multiple testing** (`benjamini_hochberg`): if you run 100 tests at
   the 5% level, about 5 pass by luck. This tells you which "discoveries" survive.
7. **Everything at once** (`run_test_battery`): one row per asset.

Every test returns a plain dict with at least `stat`, `p_value` and `verdict`
(a sentence you can print). The **p-value** is the probability
of seeing a result at least this extreme if the null hypothesis (the boring
"nothing going on" explanation) were true. Small p-value = the boring
explanation doesn't fit the data well.
"""

from __future__ import annotations

import math
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.adfvalues import mackinnoncrit
from statsmodels.tsa.stattools import adfuller, coint, grangercausalitytests, kpss
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from systematic.ou import half_life

# Below this many values the tests have almost no power (they can't tell
# anything apart), so we refuse to run them instead of printing a fake answer.
MIN_LENGTH = 20

# statsmodels only has Johansen critical values for up to 12 series.
MAX_JOHANSEN_ASSETS = 12


# ---------------------------------------------------------------------------
# Small helpers (private: the leading underscore means "not part of the API")
# ---------------------------------------------------------------------------


def _clean_series(series, name: str = "series", min_length: int = MIN_LENGTH) -> np.ndarray:
    """Check one series is usable and turn it into a plain float numpy array."""
    values = np.asarray(series, dtype=float)
    if values.ndim != 1:
        raise ValueError(f"{name} must be one column of numbers (1-D), got shape {values.shape}: pass one column")
    if np.isnan(values).any():
        raise ValueError(f"{name} has NaNs: fill or drop them first (e.g. {name}.dropna(), see data.load_price_panel)")
    if np.isinf(values).any():
        raise ValueError(f"{name} has infinite values: check for a divide by zero or a log of 0 upstream")
    if len(values) < min_length:
        raise ValueError(f"{name} is too short: this test needs at least {min_length} values, got {len(values)}")
    if values.max() == values.min():
        raise ValueError(f"{name} is constant (zero variance): no test can say anything about it")
    # A perfect straight line (same step every row) has changes with zero variance,
    # which makes every regression below divide by zero.
    step_sizes = np.diff(values)
    if step_sizes.max() == step_sizes.min():
        raise ValueError(f"{name} moves by exactly the same amount every row (a perfect straight line): nothing to test")
    return values


def _check_whole_number(value, name: str, minimum: int) -> None:
    """Complain clearly if a lag or length isn't a sensible whole number (2.5 lags makes no sense)."""
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be a whole number >= {minimum}, got {value!r}")


def _clean_panel(
    prices: pd.DataFrame, name: str = "prices", min_length: int = MIN_LENGTH, min_columns: int = 2
) -> pd.DataFrame:
    """Check a table of prices (one column per asset) is usable."""
    if not isinstance(prices, pd.DataFrame):
        raise ValueError(
            f"{name} must be a pandas DataFrame with one column per asset, got {type(prices).__name__}. "
            "For one Series, use series.to_frame()"
        )
    if prices.shape[1] < min_columns:
        raise ValueError(f"{name} needs at least {min_columns} columns (assets), got {prices.shape[1]}")
    if prices.isna().to_numpy().any():
        raise ValueError(f"{name} has NaNs: fill or drop them first (see data.load_price_panel)")
    if len(prices) < min_length:
        raise ValueError(f"{name} is too short: need at least {min_length} rows, got {len(prices)}")
    # A column that never moves breaks the matrix maths (numpy says "Singular matrix"),
    # so name it here instead.
    constant_columns = [column for column in prices.columns if prices[column].nunique() == 1]
    if constant_columns:
        raise ValueError(f"{name} has columns that never change, drop them first: {constant_columns}")
    return prices.astype(float)


def _schwert_max_lag(n_obs: int) -> int:
    r"""Schwert (1989) rule for the most lags worth trying. It grows slowly with the number of rows (18 for 500 rows).

    We use the ceiling (round up), which is exactly what statsmodels' adfuller
    uses by default. On 500 values this gives 18, on 2,000 values 26.
    It's capped at half the number of rows minus 2 so short series still leave enough rows to fit.
    """
    return max(1, min(math.ceil(12.0 * (n_obs / 100.0) ** 0.25), n_obs // 2 - 2))


# ---------------------------------------------------------------------------
# 1. Stationarity: ADF, KPSS and the two together
# ---------------------------------------------------------------------------


def adf_test(series, alpha: float = 0.05) -> dict:
    r"""Augmented Dickey-Fuller test: is this series a random walk, or does it come back to a mean?

    Why you'd use it: it's the standard first check on any spread you want to
    mean-revert. The **null hypothesis** is "this series has a unit root",
    which means it is a random walk: every shock is permanent
    and it never comes back. A small p-value rejects that, so the series is
    probably **stationary** (a fixed average it keeps returning to).

    The regression it runs: today's change in the series, explained by
    yesterday's level, a constant, and the last few changes (those are there
    to soak up short-term patterns). The coefficient on yesterday's level is
    the one we test. If it is clearly below 0, a high level today predicts a
    fall tomorrow, which is mean reversion. The test statistic is that
    coefficient divided by its standard error ("how many standard errors
    below 0"). Lecture 02a writes the regression out.

    Args:
        series: one series of levels (prices or a spread), e.g. a pandas Series.
            Don't pass returns here unless you want to know if returns are
            stationary (they almost always are).
        alpha: the significance level $\alpha$. 0.05 means "reject the null when there's
            under a 5% chance of seeing this under a random walk".

    Returns:
        A dict with `stat` (ADF t-stat, more negative = more mean-reverting),
        `p_value`, `rejects_null` (True = looks stationary), `verdict`,
        `n_lags_used`, `n_obs` and `critical_values` (dict for 1%, 5%, 10%).

    Note: Changing this for your data:
        The lags (the past changes in the regression) soak up short-term autocorrelation
        in the changes. We let AIC choose how many, between 0 and the Schwert maximum. If your spread has a clear time trend, change
        `regression="c"` to `"ct"` (constant + trend), but think hard first:
        a trending spread isn't one you want to mean-revert trade.

    Warning: When it breaks:
        ADF has low power: on a short sample a slowly mean-reverting series
        (half-life 200 on 500 points) looks exactly like a random walk and the
        test can't reject. Also, a structural break (the spread jumps to a new
        level and stays there) makes a stationary series look like a random walk.
        And on an *estimated* spread use `engle_granger_test`, not this.

    Examples:
        >>> result = adf_test(spread)
        >>> print(result["verdict"])
    """
    values = _clean_series(series)
    # autolag="AIC": try every number of lags from 0 to maxlag and keep the one
    # with the best AIC (Akaike information criterion = fit quality minus a
    # penalty per extra parameter). Too few lags leaves autocorrelation in the
    # noise and biases the test; too many wastes data and lowers power.
    # result_object=True asks statsmodels for named fields instead of a tuple.
    adf_result = adfuller(
        values,
        maxlag=_schwert_max_lag(len(values)),
        regression="c",
        autolag="AIC",
        result_object=True,
    )
    p_value = float(adf_result.pvalue)
    rejects_null = p_value < alpha
    if rejects_null:
        verdict = (
            f"ADF p-value {p_value:.3g} < {alpha}: reject the unit root. "
            "The series looks stationary (it keeps coming back to its average)."
        )
    else:
        verdict = (
            f"ADF p-value {p_value:.3g} >= {alpha}: can't reject the unit root. "
            "No evidence it comes back to an average; treat it as a random walk."
        )
    return {
        "stat": float(adf_result.statistic),
        "p_value": p_value,
        "rejects_null": rejects_null,
        "verdict": verdict,
        "n_lags_used": int(adf_result.lags),
        "n_obs": int(adf_result.nobs),
        "critical_values": {level: float(value) for level, value in adf_result.critical_values.items()},
    }


def kpss_test(series, alpha: float = 0.05) -> dict:
    r"""KPSS test: the mirror image of ADF. Its null is "this series IS stationary".

    Why you'd use it: ADF can only ever say "I found evidence of mean
    reversion" or "I didn't". Not finding evidence isn't the same as proving a
    random walk. KPSS flips the question: its **null hypothesis** is
    "stationary", so a small p-value is evidence the series is NOT stationary.
    Running both and seeing if they agree is much stronger than either alone
    (see `stationarity_check`).

    The idea: subtract the mean, add up the leftovers over time (a running
    sum), and see how big that running sum gets. If the series is stationary
    the running sum stays small; if it's a random walk it wanders off.

    Args:
        series: one series of levels (prices or a spread).
        alpha: significance level.

    Returns:
        A dict with `stat`, `p_value`, `rejects_null` (True = NOT stationary,
        the opposite sense to ADF!), `verdict`, `n_lags_used`,
        `critical_values`, and `p_value_is_bound`.

    Note: Changing this for your data:
        The p-value comes from a small lookup table that only covers 0.01 to
        0.10. Outside that range statsmodels returns the edge of the table, so
        a reported 0.10 really means "0.10 or more" and 0.01 means "0.01 or less".
        `p_value_is_bound` tells you when that happened.

    Warning: When it breaks:
        KPSS over-rejects on very persistent but stationary series (a
        half-life of a few hundred steps): it'll call them non-stationary.
        Don't mix it in a table of "rejections" with ADF without flipping the
        sense: ADF reject = stationary, KPSS reject = NOT stationary.

    Examples:
        >>> kpss_test(spread)["verdict"]
    """
    values = _clean_series(series)
    # statsmodels warns (InterpolationWarning) when the statistic is off the end
    # of its p-value table. We catch it right here (not globally) and record it,
    # because it's information, not an error.
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always", InterpolationWarning)
        # nlags="auto" picks the bandwidth for the long-run variance from the
        # data (Hobijn et al. 1998). regression="c" = stationary around a constant.
        kpss_result = kpss(values, regression="c", nlags="auto", result_object=True)
    p_value_is_bound = any(issubclass(warning.category, InterpolationWarning) for warning in caught_warnings)
    p_value = float(kpss_result.pvalue)
    rejects_null = p_value < alpha
    p_text = f"{p_value:.3g}" + (" (edge of the table)" if p_value_is_bound else "")
    if rejects_null:
        verdict = f"KPSS p-value {p_text} < {alpha}: reject stationarity. The series looks like it wanders off."
    else:
        verdict = f"KPSS p-value {p_text} >= {alpha}: can't reject stationarity. Consistent with a stable average."
    return {
        "stat": float(kpss_result.statistic),
        "p_value": p_value,
        "rejects_null": rejects_null,
        "verdict": verdict,
        "n_lags_used": int(kpss_result.lags),
        "critical_values": {level: float(value) for level, value in kpss_result.critical_values.items()},
        "p_value_is_bound": p_value_is_bound,
    }


def stationarity_check(series, alpha: float = 0.05) -> dict:
    """Run ADF and KPSS together and read off one of four verdicts.

    Why you'd use it: the two tests have opposite nulls, so together they
    give a much clearer answer than either alone:

    | ADF rejects unit root? | KPSS rejects stationarity? | verdict |
    |---|---|---|
    | yes | no  | "stationary": both agree it comes back |
    | no  | yes | "unit root": both agree it's a random walk |
    | yes | yes | "conflicting": each test rejects its own null |
    | no  | no  | "low power": neither test can decide, usually too little data |

    Args:
        series: one series of levels (prices or a spread).
        alpha: significance level used for both tests.

    Returns:
        A dict with `quadrant` (one of the four labels above), `verdict` (a
        sentence), `stat`/`p_value` (the ADF ones, so this has the same keys as
        every other test), and `adf_stat`, `adf_p_value`, `kpss_stat`,
        `kpss_p_value`.

    Note: Changing this for your data:
        Only "stationary" means "go on to the half-life and a backtest".
        "low power" usually means: get more data, or accept you can't tell.

    Warning: When it breaks:
        "conflicting" often means a near-unit-root or a level shift in the
        middle of the sample. Plot the series before you believe anything.

    Examples:
        >>> stationarity_check(spread)["quadrant"]
        'stationary'
    """
    adf_result = adf_test(series, alpha=alpha)
    kpss_result = kpss_test(series, alpha=alpha)
    adf_says_stationary = adf_result["rejects_null"]
    # KPSS's null IS stationarity, so "not rejecting" is KPSS's vote for stationary.
    kpss_says_stationary = not kpss_result["rejects_null"]

    if adf_says_stationary and kpss_says_stationary:
        quadrant = "stationary"
        verdict = "Stationary: ADF rejects a random walk and KPSS can't reject stationarity. Both agree."
    elif not adf_says_stationary and not kpss_says_stationary:
        quadrant = "unit root"
        verdict = (
            "Unit root: ADF can't reject a random walk and KPSS rejects stationarity. Both agree it wanders off. "
            "Difference it (use returns) or look for a cointegrated partner."
        )
    elif adf_says_stationary and not kpss_says_stationary:
        quadrant = "conflicting"
        verdict = (
            "Conflicting: ADF rejects a random walk but KPSS also rejects stationarity. "
            "Often a very slow mean reversion or a level shift. Plot it and don't trade on this alone."
        )
    else:
        quadrant = "low power"
        verdict = (
            "Low power: neither test rejects its null, so the data can't tell stationary from random walk. "
            "Not proven stationary; get more data."
        )
    return {
        "stat": adf_result["stat"],
        "p_value": adf_result["p_value"],
        "quadrant": quadrant,
        "verdict": verdict,
        "adf_stat": adf_result["stat"],
        "adf_p_value": adf_result["p_value"],
        "kpss_stat": kpss_result["stat"],
        "kpss_p_value": kpss_result["p_value"],
    }


# ---------------------------------------------------------------------------
# 2. Cointegration
# ---------------------------------------------------------------------------


def engle_granger_test(price_a, price_b, alpha: float = 0.05) -> dict:
    r"""Engle-Granger test: are two wandering prices tied together (cointegrated)?

    Why you'd use it: this is THE pairs-trading test. Step 1: regress A on B
    to get the hedge ratio (how many units of B to short per unit of A).
    Step 2: test whether the leftover, the spread $A - \beta B$ (with $\beta$
    = `hedge_ratio`), is stationary. The **null hypothesis** is "no cointegration": the spread is a
    random walk too. Small p-value = the pair is tied together.

    Why not just run `adf_test` on the spread? Because OLS picked the hedge
    ratio that makes the spread as small and steady as possible *in this
    sample*. That makes any spread look more stationary than it really is, so
    the normal ADF p-value is too small (too optimistic). The fix is to compare
    the same ADF statistic against stricter critical values, worked out by
    MacKinnon (2010) for "a residual from a regression on 2 series".
    statsmodels' `coint` does exactly that. We also return the naive ADF
    p-value so you can see the difference.

    Args:
        price_a: prices of asset A (the one you hold 1 unit of).
        price_b: prices of asset B, same length and same timestamps as A.
        alpha: significance level.

    Returns:
        A dict with `stat` (Engle-Granger ADF t-stat), `p_value` (with the
        correct MacKinnon critical values), `rejects_null` (True =
        cointegrated), `verdict`, `hedge_ratio` ($\beta$), `intercept`, `spread` (a
        Series, $A - \beta B$), `naive_adf_p_value` (the wrong one, for
        comparison) and `critical_values` (1%, 5%, 10%).

    Note: Changing this for your data:
        The test is not symmetric: regressing A on B and B on A give slightly
        different answers. Put the asset you'd hold 1 unit of first. Many
        people use log prices so the hedge ratio is in % terms; if you do,
        pass `np.log(prices)` in.

    Warning: When it breaks:
        The hedge ratio is fitted on the whole sample, which is look-ahead if
        you then backtest on the same sample. Fit it on a training window
        (see validation.train_test_split_time). Also, a pair that was
        cointegrated for 2 years can break for good (a merger, a new product),
        and the test can't warn you about the future.

    Examples:
        >>> pair = data.cointegrated_pair(1000, hedge_ratio=1.5)
        >>> result = engle_granger_test(pair["A"], pair["B"])
        >>> result["hedge_ratio"]   # about 1.5
    """
    if isinstance(price_a, pd.Series) and isinstance(price_b, pd.Series) and not price_a.index.equals(price_b.index):
        raise ValueError(
            "price_a and price_b have different indexes (timestamps): line them up first, "
            "e.g. both = pd.concat([price_a, price_b], axis=1).dropna()"
        )
    values_a = _clean_series(price_a, name="price_a")
    values_b = _clean_series(price_b, name="price_b")
    if len(values_a) != len(values_b):
        raise ValueError(f"price_a has {len(values_a)} values but price_b has {len(values_b)}: they must match")

    # Step 1: OLS of A on B with an intercept:  A = intercept + hedge_ratio * B + leftover.
    # np.polyfit with deg=1 returns [slope, intercept].
    hedge_ratio, intercept = np.polyfit(values_b, values_a, deg=1)
    spread_values = values_a - hedge_ratio * values_b
    spread_index = price_a.index if isinstance(price_a, pd.Series) else None
    spread = pd.Series(spread_values, index=spread_index, name="spread")

    # Step 2: the proper test. coint() redoes the regression, runs ADF on the
    # leftover, and scores it with MacKinnon's 2-variable critical values.
    coint_stat, coint_p_value, critical_values = coint(values_a, values_b, trend="c")

    # The naive (wrong) version, only for comparison: plain ADF on our spread.
    naive_p_value = adf_test(spread_values, alpha=alpha)["p_value"]

    p_value = float(coint_p_value)
    rejects_null = p_value < alpha
    if rejects_null:
        verdict = (
            f"Engle-Granger p-value {p_value:.3g} < {alpha}: cointegrated. "
            f"A - {hedge_ratio:.3f} * B looks stationary, so the pair is tied together."
        )
    else:
        verdict = (
            f"Engle-Granger p-value {p_value:.3g} >= {alpha}: no evidence of cointegration. "
            "The spread could just be a random walk."
        )
    return {
        "stat": float(coint_stat),
        "p_value": p_value,
        "rejects_null": rejects_null,
        "verdict": verdict,
        "hedge_ratio": float(hedge_ratio),
        "intercept": float(intercept),
        "spread": spread,
        "naive_adf_p_value": naive_p_value,
        "critical_values": {"1%": float(critical_values[0]), "5%": float(critical_values[1]), "10%": float(critical_values[2])},
    }


def _johansen_rank(price_values: np.ndarray, det_order: int = 0, k_ar_diff: int = 1, signif: float = 0.05):
    """Run the Johansen trace test and pick the rank with the sequential rule.

    Returns `(rank, trace_stats, critical_values, johansen_result)`. Shared by
    `johansen_test` and `advanced.vecm.fit_vecm` so both pick the rank the same way.
    """
    # statsmodels gives critical values as columns for 90%, 95%, 99%.
    critical_value_columns = {0.1: 0, 0.05: 1, 0.01: 2}
    if signif not in critical_value_columns:
        raise ValueError(f"signif must be 0.1, 0.05 or 0.01 (the only levels with critical values), got {signif!r}")
    column = critical_value_columns[signif]

    johansen_result = coint_johansen(price_values, det_order, k_ar_diff)
    # trace_stat[r] tests the null "rank <= r" against "rank > r".
    # The trace stat is  -T * sum over the smaller eigenvalues of log(1 - eigenvalue):
    #   T          = number of time steps
    #   eigenvalue = how strongly each candidate mix mean-reverts (0 = not at all)
    trace_stats = np.asarray(johansen_result.trace_stat, dtype=float)
    critical_values = np.asarray(johansen_result.trace_stat_crit_vals, dtype=float)[:, column].copy()

    # The LAST step tests "rank <= n_assets - 1" against "every series is stationary".
    # statsmodels' critical value for that step (3.84 at 95%) assumes the prices
    # have a steady drift. Prices with no drift (most short samples) make the
    # statistic much bigger: on a perfectly good cointegrated pair it passes
    # 3.84 about 3 times in 10, and the test then says "rank 2, both stationary".
    # With one shared random walk left, that last statistic is exactly a
    # Dickey-Fuller t-stat squared, so we use the squared Dickey-Fuller critical
    # value (8.19 at 95% with a constant). Measured on simulated pairs, this
    # brings the false "everything is stationary" rate back to about 5%.
    if det_order in (0, 1):
        # mackinnoncrit returns the 1%, 5%, 10% values, the reverse of the column order above.
        dickey_fuller_values = mackinnoncrit(N=1, regression="c" if det_order == 0 else "ct", nobs=np.inf)
        critical_values[-1] = max(critical_values[-1], float(dickey_fuller_values[2 - column]) ** 2)

    # The sequential rule: walk up from rank 0, stop at the first null we can't reject.
    n_assets = len(trace_stats)
    rank = n_assets
    for candidate_rank in range(n_assets):
        if trace_stats[candidate_rank] <= critical_values[candidate_rank]:
            rank = candidate_rank
            break
    return rank, trace_stats, critical_values, johansen_result


def johansen_test(prices: pd.DataFrame, det_order: int = 0, k_ar_diff: int = 1) -> dict:
    r"""Johansen trace test: how many independent cointegrating mixes are there among several prices?

    Why you'd use it: Engle-Granger handles two assets. With three or more
    (an ETF and its components, three related stocks) you want to know how
    many stationary combinations exist, and what the weights are. Johansen
    answers both at once, and it treats every asset the same (no "A on B" order).

    How the rank is picked (the **sequential rule**): test "no
    cointegrating relation" first. If that's rejected, test "at most 1", and so on. Stop at the FIRST null
    you can't reject; that's the rank. (Just counting how many rows reject,
    which some code does, is wrong: a later row can reject by luck after an
    earlier one didn't.)

    Args:
        prices: DataFrame, one column per asset (2 to 12 columns), no NaNs.
        det_order: deterministic terms. -1 = none, 0 = a constant (the usual
            choice for prices), 1 = a linear trend.
        k_ar_diff: how many lagged price changes the model includes to soak
            up short-term autocorrelation. 1 is a fine start for daily data.
            Must be at least 1: with 0, statsmodels compares today's change
            with today's price level (the test needs yesterday's level), and
            the test then rejects too often.

    Returns:
        A dict with `rank` (number of cointegrating relations), `stat` (the
        trace statistic for the null of rank 0), `p_value` (always NaN: statsmodels only
        gives critical values, not p-values), `verdict`, `trace_stats` and
        `critical_values_95` (arrays, one per null: rank at most 0, at most 1, and so on;
        the last critical value is the driftless one described in the warning below),
        `hedge_weights` (Series: the first cointegrating vector, scaled so the
        first asset has weight 1) and `spread` (each price times its weight,
        added up).

    Note: Changing this for your data:
        Read `hedge_weights` as a portfolio: weights $(1, -0.8, -0.3)$ means
        "hold 1 of asset 1, short 0.8 of asset 2 and 0.3 of asset 3". That
        portfolio's value is the stationary spread you trade.

    Warning: When it breaks:
        Rank equal to the number of assets means every series is stationary
        on its own (or the test is confused), not that you found lots of
        pairs. The weights are fitted on the whole sample (look-ahead if you
        backtest on it), and statsmodels only has critical values up to 12 assets.

        The last step (the null "rank at most one less than the number of
        assets") does not use statsmodels' critical value. That value assumes
        the prices have a steady drift, and on prices without one it calls a
        good cointegrated pair "both stationary" about 3 times in 10. This
        function uses the squared Dickey-Fuller critical value there instead,
        which brings that back to about 5%. So the last entry of
        `critical_values_95` differs from other software (8.19, not 3.84).
        The earlier steps keep statsmodels' values and reject a little more
        often than 5% on driftless prices (roughly 7 to 12%).

    Examples:
        >>> result = johansen_test(prices[["ETF", "X", "Y", "Z"]])
        >>> result["rank"], result["hedge_weights"]
    """
    clean_prices = _clean_panel(prices)
    n_assets = clean_prices.shape[1]
    if n_assets > MAX_JOHANSEN_ASSETS:
        raise ValueError(f"Johansen critical values only exist for up to {MAX_JOHANSEN_ASSETS} assets, got {n_assets}")

    if not isinstance(k_ar_diff, (int, np.integer)) or k_ar_diff < 1:
        raise ValueError(
            f"k_ar_diff must be a whole number >= 1, got {k_ar_diff!r}. With 0, statsmodels lines up "
            "today's price change with today's price level, and the test rejects too often."
        )

    # The trace test and the sequential rule live in _johansen_rank (just above).
    rank, trace_stats, critical_values_95, johansen_result = _johansen_rank(clean_prices.to_numpy(), det_order, k_ar_diff)

    # The eigenvectors (columns of evec) are sorted strongest-reverting first.
    # Divide by the first entry so asset 1 has weight exactly 1.
    first_vector = np.real(np.asarray(johansen_result.evec, dtype=complex))[:, 0]
    hedge_weights = pd.Series(first_vector / first_vector[0], index=clean_prices.columns, name="hedge_weights")
    spread = (clean_prices * hedge_weights).sum(axis=1).rename("spread")

    if rank == 0:
        verdict = "Johansen rank 0: no cointegrating mix found at 95%. The weights below are just noise."
    elif rank == n_assets:
        verdict = (
            f"Johansen rank {rank} = number of assets: every series looks stationary on its own. "
            "That's not cointegration; check each series with stationarity_check."
        )
    else:
        verdict = (
            f"Johansen rank {rank}: {rank} independent stationary mix(es) of these {n_assets} assets at 95%. "
            "hedge_weights is the strongest one."
        )
    return {
        "stat": float(trace_stats[0]),
        "p_value": float("nan"),
        "rank": rank,
        "verdict": verdict,
        "trace_stats": trace_stats,
        "critical_values_95": critical_values_95,
        "hedge_weights": hedge_weights,
        "spread": spread,
    }


# ---------------------------------------------------------------------------
# 3. Strength of mean reversion: Hurst and variance ratio
# ---------------------------------------------------------------------------


def hurst_exponent(series, max_lag: int = 50) -> dict:
    r"""Hurst exponent: one number for "mean-reverting, random, or trending".

    Why you'd use it: a quick descriptive check on a spread. It measures how
    fast the typical move grows as you look further ahead: the standard
    deviation of the move over a lag grows like the lag raised to the power
    $H$, and $H$ is the Hurst exponent.

    - $H = 0.5$: random walk (moves grow like the square root of time).
    - $H < 0.5$: mean-reverting (moves grow slower, because it keeps getting pulled back).
    - $H > 0.5$: trending (moves grow faster, because moves keep going the same way).

    We estimate $H$ as the slope of the log of the std of moves against the log of the lag. This is
    the "variance of lagged differences" method, run on the LEVELS.

    There's no p-value on purpose. The sampling noise of this slope is big
    (on 1,000 points a pure random walk can read anywhere from about 0.35 to
    0.6) and has no simple formula, so any p-value would be made up. Treat it
    as a rough description and back it up with `adf_test` / `variance_ratio_test`.

    Args:
        series: one series of levels (prices or a spread), NOT returns.
        max_lag: the longest lag in the fit. It only "sees" mean reversion that
            happens within this many steps. Bigger = sees slower reversion but
            noisier, because there are fewer long moves to average over.

    Returns:
        A dict with `stat` and `hurst` (both the Hurst exponent), `p_value` (always NaN, see
        above), `verdict`, `lags` and `typical_move` (the std at each lag,
        so you can plot the log-log line yourself).

    Note: Changing this for your data:
        If your spread has a half-life of 100 steps, set `max_lag` to at least
        a few hundred, and have a few thousand points.

    Warning: When it breaks:
        Some code multiplies the slope by 2. That's only right if you fit the
        VARIANCE (which grows like the lag to the power $2H$). Fit the std and multiply by 2,
        and a random walk reads about 1.0, so everything looks "trending".
        We fit the std and don't multiply. On short samples $H$ is very noisy.

    Examples:
        >>> hurst_exponent(data.random_walk(2000))["hurst"]   # about 0.5
    """
    levels = _clean_series(series, min_length=MIN_LENGTH * 2)
    # We fit a line through (log lag, log typical move), so we need at least 2 lags: 2 and 3.
    _check_whole_number(max_lag, "max_lag", minimum=3)
    largest_lag = min(max_lag, len(levels) // 2)
    lags = np.arange(2, largest_lag + 1)
    # For each lag: take every move over `lag` steps and measure how big they typically are (their std).
    typical_move = np.array([np.std(levels[lag:] - levels[:-lag]) for lag in lags])
    # Fit  log(typical_move) = log(c) + H * log(lag). The slope is H. No factor of 2 (see Warning).
    hurst, _log_c = np.polyfit(np.log(lags), np.log(typical_move), deg=1)
    hurst = float(hurst)

    # The 0.05 band either side of 0.5 is a rule of thumb, not a significance test.
    if hurst < 0.45:
        reading = "below 0.5: mean-reverting (moves grow slower than a random walk's)"
    elif hurst > 0.55:
        reading = "above 0.5: trending (moves keep going the same way)"
    else:
        reading = "close to 0.5: looks like a random walk"
    verdict = f"Hurst {hurst:.2f}, {reading}. Rough descriptive number, no p-value."
    return {
        "stat": hurst,
        "hurst": hurst,
        "p_value": float("nan"),
        "verdict": verdict,
        "lags": lags,
        "typical_move": typical_move,
    }


def variance_ratio_test(series, lag: int = 10, alpha: float = 0.05) -> dict:
    r"""Lo-MacKinlay variance ratio test: do moves over `lag` steps add up like a random walk's?

    Why you'd use it: for a random walk, the variance of a 10-step move is
    exactly 10 times the variance of a 1-step move. If it's LESS (ratio below
    1), moves partly cancel out: mean reversion. If it's MORE, moves pile up:
    momentum. The **null hypothesis** is "random walk" (a ratio of 1).

    The ratio is the variance of a several-step change, divided by the number
    of steps times the variance of a 1-step change.

    The p-value uses the heteroskedasticity-robust z-score from Lo and
    MacKinlay (1988), which stays valid when volatility changes over time
    (it always does in real markets). The simpler homoskedastic (constant
    volatility) version is returned too.

    Args:
        series: one series of levels (prices or a spread). It's differenced
            inside to get the 1-step changes. Pass log prices for % returns.
        lag: the horizon in steps. 2 only checks next-step reversal, which
            a spread with a half-life of 20 barely shows (a ratio of about 0.98 at lag 2).
            10 catches half-lives from a few steps to a few dozen.
        alpha: significance level.

    Returns:
        A dict with `stat` (the robust z-score), `p_value` (robust, two-sided),
        `rejects_null`, `verdict`, `variance_ratio`, and
        `z_homoskedastic` / `p_value_homoskedastic`.

    Note: Changing this for your data:
        Try a few lags (2, 5, 10, 20). Testing several lags is multiple
        testing, so don't cherry-pick the one that passes.

    Warning: When it breaks:
        It uses overlapping `lag`-step changes, so with `lag` close to the sample size
        the estimate is junk; keep `lag` well under a tenth of the sample size. A one-off level jump
        looks like momentum at short lags.

    Examples:
        >>> variance_ratio_test(spread, lag=10)["variance_ratio"]   # below 1 if mean-reverting
    """
    levels = _clean_series(series)
    # lag 1 is always a ratio of exactly 1 (it compares 1-step moves with themselves).
    _check_whole_number(lag, "lag", minimum=2)
    changes = np.diff(levels)  # the 1-step changes ("returns" if you passed log prices)
    n_changes = len(changes)
    if n_changes <= 2 * lag:
        raise ValueError(f"series is too short for lag {lag}: need more than {2 * lag + 1} values, got {len(levels)}")

    mean_change = changes.mean()
    deviations = changes - mean_change
    # 1-step variance, divided by n - 1 to remove small-sample bias.
    variance_1_step = (deviations**2).sum() / (n_changes - 1)

    # Every overlapping q-step change: the sum of q consecutive 1-step changes.
    # A cumulative sum makes this quick: q-step change = cumsum[t + q] - cumsum[t].
    running_total = np.concatenate([[0.0], np.cumsum(changes)])
    q_step_changes = running_total[lag:] - running_total[:-lag]
    # Lo-MacKinlay's unbiased q-step variance: divide by m = q * (n - q + 1) * (1 - q / n).
    bias_correction = lag * (n_changes - lag + 1) * (1.0 - lag / n_changes)
    variance_q_step = ((q_step_changes - lag * mean_change) ** 2).sum() / bias_correction
    # Divided by q already through m above, so this is VR(q) directly.
    variance_ratio = variance_q_step / variance_1_step

    # Homoskedastic z: under a constant-volatility random walk, VR - 1 has
    # variance theta = 2 (2q - 1)(q - 1) / (3 q n).
    theta_homoskedastic = 2.0 * (2 * lag - 1) * (lag - 1) / (3.0 * lag * n_changes)
    z_homoskedastic = (variance_ratio - 1.0) / math.sqrt(theta_homoskedastic)

    # Robust z (Lo-MacKinlay 1988):  z* = sqrt(n) * (VR - 1) / sqrt(theta*), where
    #   theta*  = sum over j = 1..q-1 of [2 (q - j) / q]^2 * delta_j
    #   delta_j = n * sum_t (dev_t^2 * dev_{t-j}^2) / (sum_t dev_t^2)^2
    #   dev_t   = the 1-step change minus its mean
    # delta_j measures how much big moves cluster j steps apart (it's about 1
    # when volatility is constant). Careful: the n inside delta_j and the
    # sqrt(n) in z* go together. Drop one and you must drop the other, or the
    # z-score is off by a factor of sqrt(n). Our test checks z* matches the
    # homoskedastic z on constant-volatility data.
    squared_deviations = deviations**2
    sum_squared_deviations = squared_deviations.sum()
    theta_robust = 0.0
    for gap in range(1, lag):
        delta_at_gap = n_changes * (squared_deviations[gap:] * squared_deviations[:-gap]).sum() / sum_squared_deviations**2
        theta_robust += (2.0 * (lag - gap) / lag) ** 2 * delta_at_gap
    z_robust = math.sqrt(n_changes) * (variance_ratio - 1.0) / math.sqrt(theta_robust)

    # Two-sided p-values from the standard normal: P(|Z| >= |z|).
    p_value = float(2.0 * stats.norm.sf(abs(z_robust)))
    p_value_homoskedastic = float(2.0 * stats.norm.sf(abs(z_homoskedastic)))
    rejects_null = p_value < alpha
    if rejects_null and variance_ratio < 1:
        verdict = f"Variance ratio {variance_ratio:.2f} < 1 (p = {p_value:.3g}): moves partly cancel out, mean-reverting at lag {lag}."
    elif rejects_null:
        verdict = f"Variance ratio {variance_ratio:.2f} > 1 (p = {p_value:.3g}): moves pile up, trending/momentum at lag {lag}."
    else:
        verdict = f"Variance ratio {variance_ratio:.2f} (p = {p_value:.3g}): can't tell it apart from a random walk at lag {lag}."
    return {
        "stat": float(z_robust),
        "p_value": p_value,
        "rejects_null": rejects_null,
        "verdict": verdict,
        "variance_ratio": float(variance_ratio),
        "z_homoskedastic": float(z_homoskedastic),
        "p_value_homoskedastic": p_value_homoskedastic,
    }


# ---------------------------------------------------------------------------
# 4. Checks on returns and residuals
# ---------------------------------------------------------------------------


def ljung_box_test(series, lags: int | None = None, alpha: float = 0.05) -> dict:
    r"""Ljung-Box test: is there autocorrelation left in these returns or residuals?

    Why you'd use it: **autocorrelation** means today's value helps predict
    tomorrow's. On raw returns, that's a possible signal. On the leftover
    errors of a model (residuals), it means the model missed something. The
    **null hypothesis** is "no autocorrelation at any lag up to `lags`".
    Small p-value = there's some pattern over time.

    The statistic adds up the squared autocorrelations at lags 1 to `lags`,
    each scaled by the sample size. Squaring means positive and negative
    autocorrelations both push it up.

    Args:
        series: returns or residuals (NOT price levels: levels are always
            autocorrelated, so the test would trivially reject).
        lags: how many lags to test together. None = the Schwert rule,
            about 18 for 500 points.
        alpha: significance level.

    Returns:
        A dict with `stat`, `p_value`, `rejects_null`, `verdict`, `lags`.

    Note: Changing this for your data:
        For volatility clustering (big moves follow big moves) run it on
        squared returns ($r_t^2$): `ljung_box_test(returns ** 2)`.

    Warning: When it breaks:
        It says "there's a pattern", not which lag or whether it's big enough
        to trade after costs. With lots of data, tiny useless autocorrelations
        come out "significant".

    Examples:
        >>> ljung_box_test(prices.diff().dropna())["verdict"]
    """
    values = _clean_series(series)
    if lags is None:
        lags = _schwert_max_lag(len(values))
    _check_whole_number(lags, "lags", minimum=1)
    if not 1 <= lags < len(values):
        raise ValueError(f"lags must be between 1 and len(series) - 1, got {lags}")
    # acorr_ljungbox returns a table with one row per lag we ask for. We ask for just one.
    table = acorr_ljungbox(values, lags=[lags], return_df=True)
    statistic = float(table["lb_stat"].iloc[0])
    p_value = float(table["lb_pvalue"].iloc[0])
    rejects_null = p_value < alpha
    if rejects_null:
        verdict = f"Ljung-Box p-value {p_value:.3g} < {alpha}: there is autocorrelation somewhere in the first {lags} lags."
    else:
        verdict = f"Ljung-Box p-value {p_value:.3g} >= {alpha}: no evidence of autocorrelation up to lag {lags}."
    return {"stat": statistic, "p_value": p_value, "rejects_null": rejects_null, "verdict": verdict, "lags": lags}


def normality_test(series, alpha: float = 0.05) -> dict:
    r"""Jarque-Bera test: do these returns follow a bell curve (a normal distribution)?

    Why you'd use it: lots of risk maths (z-score thresholds, Sharpe ratio
    confidence, VaR) quietly assumes normal returns. Real returns almost never
    are: they have **fat tails** (big moves happen far more often than a bell
    curve says). The **null hypothesis** is "normal". Small p-value = not normal.

    The statistic combines two numbers:

    - the skew (lopsidedness). Negative = big drops more common than big jumps.
    - the kurtosis (tail weight). A normal has kurtosis 3, so "excess kurtosis"
      is the kurtosis minus 3. Above 0 = fat tails.

    It is 0 when the skew is 0 and the kurtosis is 3, and it grows as either
    one moves away from that.

    Args:
        series: returns or residuals (not price levels).
        alpha: significance level.

    Returns:
        A dict with `stat`, `p_value`, `rejects_null`, `verdict`,
        `skew` and `excess_kurtosis` (kurtosis minus 3).

    Note: Changing this for your data:
        If returns are fat-tailed, size positions off the real distribution
        (e.g. historical quantiles), not off "$2\sigma$ = 95%".

    Warning: When it breaks:
        With thousands of points it rejects for tiny, harmless departures.
        With 30 points it misses big ones. Always look at a Q-Q plot too.

    Examples:
        >>> normality_test(returns)["excess_kurtosis"]
    """
    values = _clean_series(series)
    statistic, p_value, skew, kurtosis = jarque_bera(values)
    excess_kurtosis = float(kurtosis) - 3.0
    p_value = float(p_value)
    rejects_null = p_value < alpha

    if excess_kurtosis > 1:
        tail_text = f"excess kurtosis {excess_kurtosis:.1f}: fat tails, big moves come more often than a bell curve says"
    elif excess_kurtosis < -1:
        tail_text = f"excess kurtosis {excess_kurtosis:.1f}: thin tails, fewer big moves than a bell curve"
    else:
        tail_text = f"excess kurtosis {excess_kurtosis:.1f}: tails close to a bell curve"
    if skew < -0.5:
        skew_text = f"skew {skew:.2f}: big drops more common than big jumps"
    elif skew > 0.5:
        skew_text = f"skew {skew:.2f}: big jumps more common than big drops"
    else:
        skew_text = f"skew {skew:.2f}: roughly symmetric"
    opening = "not normal" if rejects_null else "can't reject normal"
    verdict = f"Jarque-Bera p-value {p_value:.3g}: {opening}. {skew_text.capitalize()}; {tail_text}."
    return {
        "stat": float(statistic),
        "p_value": p_value,
        "rejects_null": rejects_null,
        "verdict": verdict,
        "skew": float(skew),
        "excess_kurtosis": excess_kurtosis,
    }


# ---------------------------------------------------------------------------
# 5. Multiple testing
# ---------------------------------------------------------------------------


def granger_causality_test(target, driver, lags: int = 1, alpha: float = 0.05) -> dict:
    r"""Granger causality test: do past values of one series help predict another?

    Why you'd use it: to check a lead-lag idea, such as "asset X moves first
    and asset Y follows a moment later". The test fits two regressions for
    the target. The first predicts it from its own last `lags` values. The
    second adds the last `lags` values of the driver. If the second one has
    clearly smaller errors, the past of the driver holds information about
    the target that the target's own past does not. The **null hypothesis**
    is "the driver's past adds nothing". Small p-value = it adds something.

    The name is misleading. The test is about prediction, not about cause:
    a third series that moves both, with a delay on one of them, gives the
    same result.

    Args:
        target: the series you want to predict, as returns or price changes
            (NOT price levels).
        driver: the series that might move first, same length and same
            timestamps as `target`.
        lags: how many past values of each series go into the regressions.
        alpha: significance level.

    Returns:
        A dict with `stat` (the F statistic), `p_value`, `rejects_null`
        (True = the driver's past helps), `verdict`, `lags` and
        `extra_r_squared`: how much more of the target's variance the second
        regression explains than the first. Read this one for the SIZE of
        the effect.

    Note: Changing this for your data:
        Pass returns or changes computed inside each trading session, so no
        row pairs yesterday's close with today's open. To test the other
        direction, swap the two arguments. Start with `lags=1` and go up
        only if you have a reason: every extra lag is another test.

    Warning: When it breaks:
        On price levels it rejects far too often, because two wandering
        prices look related by luck. With lots of data the p-value is tiny
        for effects too small to trade: compare the predicted move with your
        trading cost. Moves of the two series in the SAME row are not tested
        at all, only whether the past of one helps with the other.

    Examples:
        >>> returns = prices.diff().dropna()
        >>> granger_causality_test(returns["B"], returns["A"])["verdict"]   # does A lead B?
    """
    if isinstance(target, pd.Series) and isinstance(driver, pd.Series) and not target.index.equals(driver.index):
        raise ValueError(
            "target and driver have different indexes (timestamps): line them up first, "
            "e.g. both = pd.concat([target, driver], axis=1).dropna()"
        )
    target_values = _clean_series(target, name="target")
    driver_values = _clean_series(driver, name="driver")
    if len(target_values) != len(driver_values):
        raise ValueError(f"target has {len(target_values)} values but driver has {len(driver_values)}: they must match")
    _check_whole_number(lags, "lags", minimum=1)
    # Each regression needs a constant plus `lags` values of each series, and rows left over to judge the errors.
    if len(target_values) <= 3 * lags + 1:
        raise ValueError(f"lags={lags} is too many for {len(target_values)} rows: need more than 3 * lags + 1 rows")
    # If the driver is the target itself (or the target times a number), its past adds nothing by construction.
    if abs(np.corrcoef(target_values, driver_values)[0, 1]) > 1 - 1e-12:
        raise ValueError("driver is the same series as target (or an exact multiple of it): there is nothing to test")

    # statsmodels tests whether the SECOND column helps predict the FIRST, so the target goes first.
    both = np.column_stack([target_values, driver_values])
    # maxlag=[lags] runs the test for this one number of lags. The result is a dict keyed by the lag.
    tests, fitted_regressions = grangercausalitytests(both, maxlag=[lags])[lags]
    # "ssr_ftest" compares the summed squared errors of the two regressions: (F statistic, p-value, ...).
    statistic, p_value = float(tests["ssr_ftest"][0]), float(tests["ssr_ftest"][1])
    # The two fitted regressions: without the driver's past, then with it.
    without_driver, with_driver = fitted_regressions[0], fitted_regressions[1]
    extra_r_squared = float(with_driver.rsquared - without_driver.rsquared)

    rejects_null = p_value < alpha
    if rejects_null:
        verdict = (
            f"Granger p-value {p_value:.3g} < {alpha}: the last {lags} value(s) of the driver help predict the target. "
            f"They explain an extra {extra_r_squared:.2%} of its variance."
        )
    else:
        verdict = (
            f"Granger p-value {p_value:.3g} >= {alpha}: no evidence that the last {lags} value(s) of the driver "
            "help predict the target."
        )
    return {
        "stat": statistic,
        "p_value": p_value,
        "rejects_null": rejects_null,
        "verdict": verdict,
        "lags": lags,
        "extra_r_squared": extra_r_squared,
    }


def benjamini_hochberg(p_values, fdr: float = 0.05) -> dict:
    r"""Benjamini-Hochberg: which of many test results are real discoveries and not luck?

    Why you'd use it: run 100 tests on pure noise at the 5% level and about
    5 pass by luck. That's what 5% means. If you then trade the "best" pair
    out of 100, you're probably trading noise. BH controls the **false
    discovery rate (FDR)**: on average, at most `fdr` of the results you keep
    are flukes.

    The rule: sort the p-values from smallest to largest. The smallest has to
    be below `fdr` divided by the number of tests, the 2nd below twice that,
    the 3rd below three times that, and so on. Find the last one that passes
    its bar, and keep it and every p-value smaller than it.

    Args:
        p_values: a list/array/Series of p-values, one per test.
        fdr: the false discovery rate you'll accept. 0.05 or 0.10 are typical.

    Returns:
        A dict with `reject` (bool array, same order as the input: True = a
        discovery that survives), `adjusted_p_values` (compare these to `fdr`
        directly), `n_tests`, `n_raw_significant` (how many had a p-value below `fdr` before
        correction), `expected_by_chance` (`fdr` times the number of tests, how many would pass by
        luck if every null were true), `n_discoveries`, and `verdict`.

    Note: Changing this for your data:
        Correct over EVERY test you ran, including the ones you threw away.
        If you tried 3 lookback windows on 100 pairs, that's 300 tests.

    Warning: When it breaks:
        BH assumes the tests are independent or positively related. Pairs
        that share an asset are related, which is usually fine in practice,
        but treat survivors as "worth a backtest", not "proven".

    Examples:
        >>> result = benjamini_hochberg(pairs["p_value"], fdr=0.10)
        >>> result["n_discoveries"]
    """
    if not 0 < fdr < 1:
        raise ValueError(f"fdr must be between 0 and 1, e.g. 0.05 or 0.10, got {fdr}")
    p_array = np.asarray(p_values, dtype=float)
    if p_array.ndim != 1 or len(p_array) == 0:
        raise ValueError("p_values must be a non-empty 1-D list of numbers")
    if np.isnan(p_array).any():
        raise ValueError("p_values has NaNs: a test failed somewhere, drop or fix those first")
    if (p_array < 0).any() or (p_array > 1).any():
        raise ValueError("p_values must all be between 0 and 1")
    n_tests = len(p_array)

    # Sort the p-values, remembering where each came from.
    order = np.argsort(p_array)
    sorted_p = p_array[order]  # p_(1) <= p_(2) <= ... <= p_(m) in the formula above
    ranks = np.arange(1, n_tests + 1)  # k = 1, 2, ..., m
    # Each p-value's personal threshold: (k / m) * fdr.
    thresholds = ranks / n_tests * fdr
    passes = sorted_p <= thresholds
    # The largest k that passes. Everything ranked at or below it is kept,
    # even if some of those individually missed their own threshold.
    n_discoveries = int(ranks[passes].max()) if passes.any() else 0
    reject_sorted = ranks <= n_discoveries

    # Adjusted p-value for rank k: the smallest (m / j) * p_(j) over j >= k, capped at 1.
    # Running the minimum backwards from the end makes them never decrease with rank.
    scaled_p = sorted_p * n_tests / ranks  # (m / k) * p_(k) for every rank k
    adjusted_sorted = np.minimum(1.0, np.minimum.accumulate(scaled_p[::-1])[::-1])

    # Put everything back in the original order.
    reject = np.empty(n_tests, dtype=bool)
    reject[order] = reject_sorted
    adjusted_p_values = np.empty(n_tests)
    adjusted_p_values[order] = adjusted_sorted

    n_raw_significant = int((p_array < fdr).sum())
    expected_by_chance = fdr * n_tests
    verdict = (
        f"{n_raw_significant} of {n_tests} tests have p < {fdr} before correction "
        f"(about {expected_by_chance:.1f} would by pure luck). "
        f"{n_discoveries} survive Benjamini-Hochberg at FDR {fdr}."
    )
    return {
        "reject": reject,
        "adjusted_p_values": adjusted_p_values,
        "n_tests": n_tests,
        "n_raw_significant": n_raw_significant,
        "expected_by_chance": expected_by_chance,
        "n_discoveries": n_discoveries,
        "verdict": verdict,
    }


def find_cointegrated_pairs(prices: pd.DataFrame, fdr: float = 0.10) -> pd.DataFrame:
    r"""Run Engle-Granger on every pair of columns and keep the ones that survive multiple testing.

    Why you'd use it: this is the pairs-trading screen. With 20 assets there
    are 190 pairs; at the 5% level about 10 "pass" by pure luck. So we test
    them all, then apply `benjamini_hochberg` and only flag the pairs that
    survive. Each pair also gets its hedge ratio and half-life, so you can
    see straight away if the reversion is fast enough to trade.

    Args:
        prices: DataFrame, one column per asset, no NaNs.
        fdr: false discovery rate for the Benjamini-Hochberg step. 0.10 means
            "about 1 in 10 of my flagged pairs can be a fluke".

    Returns:
        A DataFrame with one row per pair, sorted by p-value (best first),
        columns `asset_a`, `asset_b`, `hedge_ratio` (units of b per unit of a),
        `stat`, `p_value`, `p_value_adjusted`, `passes_fdr` (True = survives),
        `half_life` (steps; inf if the spread doesn't mean-revert).

    Note: Changing this for your data:
        Each pair is tested one way round (earlier column on later column).
        For a big universe, pre-filter by sector or correlation first so you
        test fewer, more sensible pairs, and the correction costs you less.

    Warning: When it breaks:
        Speed: this calls statsmodels' `coint` once per pair, so it grows with
        $N^2$ for $N$ assets. About 60 assets (1,770 pairs) is the comfortable
        ceiling; past that, use a vectorised ADF. And the hedge ratios and
        p-values use the whole sample, so for a fair backtest run this on a
        training window only.

    Examples:
        >>> pairs = find_cointegrated_pairs(prices.iloc[:, :20], fdr=0.10)
        >>> pairs[pairs["passes_fdr"]]
    """
    clean_prices = _clean_panel(prices)
    rows = []
    # ponytail: one coint() per pair is O(n_assets^2) calls; vectorise the ADF regression past ~60 assets.
    for asset_a, asset_b in combinations(clean_prices.columns, 2):
        result = engle_granger_test(clean_prices[asset_a], clean_prices[asset_b])
        rows.append(
            {
                "asset_a": asset_a,
                "asset_b": asset_b,
                "hedge_ratio": result["hedge_ratio"],
                "stat": result["stat"],
                "p_value": result["p_value"],
                "half_life": half_life(result["spread"]),
            }
        )
    pairs = pd.DataFrame(rows)
    correction = benjamini_hochberg(pairs["p_value"], fdr=fdr)
    pairs["p_value_adjusted"] = correction["adjusted_p_values"]
    pairs["passes_fdr"] = correction["reject"]
    column_order = ["asset_a", "asset_b", "hedge_ratio", "stat", "p_value", "p_value_adjusted", "passes_fdr", "half_life"]
    return pairs[column_order].sort_values("p_value").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 6. Everything at once
# ---------------------------------------------------------------------------


def run_test_battery(prices: pd.DataFrame) -> pd.DataFrame:
    """Run the main tests on every column and put the answers in one table.

    Why you'd use it: before building any strategy, get a feel for the data.
    Are prices random walks (they usually are)? Are returns autocorrelated?
    How fat are the tails? One row per asset makes that a 10-second read.

    What runs on what:

    - On the levels (the prices as given): ADF, KPSS, the stationarity
      quadrant, Hurst, variance ratio (lag 10) and the OU half-life.
    - On the 1-step changes (`prices.diff()`): Ljung-Box and Jarque-Bera.

    Args:
        prices: DataFrame, one column per asset, no NaNs. Works for spreads
            too: for a single spread pass `spread.to_frame()`.

    Returns:
        A DataFrame indexed by column name, with columns `adf_p_value`,
        `kpss_p_value`, `stationarity` (quadrant label), `hurst`,
        `variance_ratio`, `variance_ratio_p_value`, `ljung_box_p_value`,
        `jarque_bera_p_value`, `half_life`.

    Note: Changing this for your data:
        For % returns instead of price changes, pass `np.log(prices)`.

    Warning: When it breaks:
        With 50 assets and 7 tests that's 350 p-values; around 17 will be
        under 0.05 by luck. Run `benjamini_hochberg` down a column before
        believing any single row. And remember KPSS's sense is flipped: a
        small `kpss_p_value` means NOT stationary.

    Examples:
        >>> battery = run_test_battery(prices)
        >>> battery["stationarity"].value_counts()
    """
    # One column is fine here (e.g. one spread): nothing below compares columns.
    clean_prices = _clean_panel(prices, min_length=MIN_LENGTH * 2, min_columns=1)
    rows = {}
    for asset_name in clean_prices.columns:
        levels = clean_prices[asset_name]
        changes = levels.diff().dropna()  # 1-step changes; the first row has no "yesterday", so drop it
        stationarity = stationarity_check(levels)
        variance_ratio_result = variance_ratio_test(levels, lag=10)
        rows[asset_name] = {
            "adf_p_value": stationarity["adf_p_value"],
            "kpss_p_value": stationarity["kpss_p_value"],
            "stationarity": stationarity["quadrant"],
            "hurst": hurst_exponent(levels)["hurst"],
            "variance_ratio": variance_ratio_result["variance_ratio"],
            "variance_ratio_p_value": variance_ratio_result["p_value"],
            "ljung_box_p_value": ljung_box_test(changes)["p_value"],
            "jarque_bera_p_value": normality_test(changes)["p_value"],
            "half_life": half_life(levels),
        }
    # orient="index": each dict key becomes a row label (the asset name).
    return pd.DataFrame.from_dict(rows, orient="index")
```
