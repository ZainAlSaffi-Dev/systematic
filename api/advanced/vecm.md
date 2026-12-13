# `systematic.advanced.vecm`

```python
r"""Multi-asset error correction (VECM): pairs trading for any number of assets at once.

What problem this solves: in a pairs trade you have two prices that wander
around but stay tied together, and you bet on the gap closing. Real groups of
assets are often tied together in more complicated ways: a stock tied to two
competitors at once, three currencies linked by a cross rate, an ETF and five
of its holdings. A **VECM** (vector error correction model) handles all of
them in one model.

The model in words (lecture A2 has the equation): each step, every asset's
price change is its adjustment speeds times how far each spread is from its
long-run level, plus noise.

- `beta`: each column is a **cointegrating vector**, a set of weights
  that turns the wandering prices into a stationary spread. Read each column
  as a hedge portfolio: weights [1, -0.5, -1.0] mean "long 1 of asset 1, short
  0.5 of asset 2 and 1.0 of asset 3".
- The **error-correction term** is the prices times `beta`, plus a constant:
  how far each spread is from its long-run level right now.
- `alpha`: the **adjustment speeds**, how much each asset moves per
  step to close each gap. A negative entry means "this asset falls when the
  spread is too high".
- The **cointegration rank** is how many independent stationary spreads
  exist. The Johansen test picks it. `beta` and `alpha` have one row per asset
  and one column per spread.

Pairs trading is the special case of 2 assets and rank 1: `beta` is
[1, -hedge ratio].

Why the basic version isn't enough: Engle-Granger (regress A on B, test the
residual) only finds one relation, depends on which asset you put on the left,
and can't tell you that three assets share two relations.

Prerequisites: lectures 02a and 02b (ADF and Johansen tests), 03 (pairs and hedge
ratios), 04 (OU, half-life). You can skip this if you only trade pairs or a
basket whose weights you already know (lecture 05 does that without a VECM).

Further reading (refinements we deliberately left out):

- Pope (1990) small-sample bias correction: in short samples the fitted
  adjustment speeds look faster than they really are. The original code
  corrected `alpha` for this, then shrank each entry by its t-statistic.
- Screening pairs with ADF plus Benjamini-Hochberg first, then grouping the
  surviving pairs into connected clusters and fitting one VECM per cluster.
- Picking `k_ar_diff` (extra lagged changes) by an information criterion with
  `statsmodels.tsa.vector_ar.vecm.select_order`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import VECM

from systematic.stats_tests import _johansen_rank


def _check_price_panel(prices: pd.DataFrame, min_rows: int) -> None:
    """Complain clearly if a price table can't go into a VECM."""
    if not isinstance(prices, pd.DataFrame):
        raise ValueError("prices must be a DataFrame: one column per asset, one row per time step")
    n_assets = prices.shape[1]
    if not 2 <= n_assets <= 12:
        raise ValueError(f"a VECM needs 2 to 12 assets (statsmodels has Johansen critical values up to 12), got {n_assets}")
    text_columns = [column for column in prices.columns if not pd.api.types.is_numeric_dtype(prices[column])]
    if text_columns:
        raise ValueError(f"these price columns aren't numbers, convert or drop them first: {text_columns}")
    if prices.isna().to_numpy().any():
        raise ValueError("prices has NaNs: fill or drop them first (see data.load_price_panel)")
    if len(prices) < min_rows:
        raise ValueError(f"need at least {min_rows} rows of prices, got {len(prices)}")
    if (prices.std() == 0).any():
        raise ValueError("at least one asset never moves (zero variance): drop it first")


def fit_vecm(prices: pd.DataFrame, rank: int | None = None, k_ar_diff: int = 0, signif: float = 0.05) -> dict:
    r"""Fit a VECM: find the hedge portfolios (cointegrating vectors) and how fast each asset corrects.

    Why you'd use it: give it a few related prices and it tells you how many
    stationary spreads exist among them (the rank), the weights of each spread
    (a hedge portfolio you can trade), and which assets do the correcting.

    Args:
        prices: DataFrame of prices, one column per asset (2 to 12), no NaNs.
            Log prices are fine too (then the spread is in percent-ish units).
        rank: how many cointegrating relations to fit. None = let the
            Johansen trace test pick (stop at the first "rank at most r" it can't reject).
        k_ar_diff: how many lagged price CHANGES to add to the model to soak
            up short-term momentum. 0 = none (the plain error-correction
            model, and what `error_correction_signal` uses).
        signif: significance level for the Johansen test, 0.10, 0.05 or 0.01.

    Returns:
        A dict with:

            - `rank`: int, the number of relations.
            - `hedge_portfolios`: DataFrame, assets $\times$ relations (`beta`).
              statsmodels scales it so the first `rank` rows form an identity
              matrix: asset 1 has weight 1 in relation 1 and weight 0 in the
              others, asset 2 has weight 1 in relation 2, and so on.
            - `adjustment_speeds`: DataFrame, assets $\times$ relations (`alpha`).
            - `constants`: Series, one long-run level per relation.
            - `spreads`: DataFrame, rows $\times$ relations: the prices times `beta` plus the constants,
              the error-correction terms, which should look stationary.

        With rank 0 the DataFrames are empty: no relation was found.

    Note: Changing this for your data:
        Put the asset you'd naturally "price" first: relation 1 is scaled so
        its weight is 1, which reads like a hedge ratio for the others.

    Warning: When it breaks:
        Fitted on the whole sample, so the weights use the future: for a
        backtest, fit on a training period or use `error_correction_signal`.
        Rank equal to the number of assets means every price looks
        stationary on its own (or the test is confused), not that you found
        lots of spreads. With fewer than a few hundred rows the speeds are
        biased towards "too fast" (see Pope in the module notes).

    Examples:
        >>> fit = fit_vecm(prices[["X", "Y", "Z"]])
        >>> fit["rank"], fit["hedge_portfolios"]
    """
    _check_price_panel(prices, min_rows=30)
    n_assets = prices.shape[1]
    if not isinstance(k_ar_diff, (int, np.integer)) or k_ar_diff < 0:
        raise ValueError(f"k_ar_diff must be a whole number >= 0, got {k_ar_diff!r}")
    # statsmodels gets plain numbers, not the DataFrame: with a date index that
    # has gaps (weekends, holidays) it would warn about "frequency", which we
    # don't need. We put our own index and column names back on below.
    price_values = prices.to_numpy(dtype=float)

    if rank is None:
        # Johansen trace test. det_order=0 = allow a constant (prices don't sit
        # around 0). It tests "rank = 0", then "rank <= 1", ... and stops at
        # the first one it can't reject.
        #
        # The rank test always gets at least 1 lagged change, even when the
        # model itself is fitted with k_ar_diff = 0. With 0 lags, statsmodels
        # compares today's price change with TODAY's price level, and the test
        # needs YESTERDAY's level. That mismatch finds a relation in about 9%
        # of pure random walks at the 5% level. With 1 lag it is about 7%.
        rank_test_lags = max(k_ar_diff, 1)
        #
        # _johansen_rank is the same rank picker `stats_tests.johansen_test`
        # uses. Its last step uses a stricter critical value, so a good
        # cointegrated pair is not mistaken for "every price is stationary".
        rank = _johansen_rank(price_values, det_order=0, k_ar_diff=rank_test_lags, signif=signif)[0]
    if not isinstance(rank, (int, np.integer)) or not 0 <= rank <= n_assets:
        raise ValueError(f"rank must be a whole number between 0 and the number of assets ({n_assets}), got {rank!r}")

    relation_names = [f"relation_{number + 1}" for number in range(rank)]
    if rank == 0:
        # No stationary spread at all: nothing to fit, nothing to trade.
        return {
            "rank": 0,
            "hedge_portfolios": pd.DataFrame(index=prices.columns),
            "adjustment_speeds": pd.DataFrame(index=prices.columns),
            "constants": pd.Series(dtype=float),
            "spreads": pd.DataFrame(index=prices.index),
        }

    # deterministic="ci" = the constant sits INSIDE the spread (each spread
    # has its own long-run level), not as a drift in the prices.
    fitted = VECM(price_values, k_ar_diff=k_ar_diff, coint_rank=rank, deterministic="ci").fit()
    hedge_portfolios = pd.DataFrame(fitted.beta, index=prices.columns, columns=relation_names)
    adjustment_speeds = pd.DataFrame(fitted.alpha, index=prices.columns, columns=relation_names)
    constants = pd.Series(np.ravel(fitted.det_coef_coint), index=relation_names)
    # The error-correction terms: value of each hedge portfolio, plus its constant.
    spreads = prices @ hedge_portfolios + constants
    return {
        "rank": rank,
        "hedge_portfolios": hedge_portfolios,
        "adjustment_speeds": adjustment_speeds,
        "constants": constants,
        "spreads": spreads,
    }


def error_correction_signal(prices: pd.DataFrame, rank: int = 1, window: int = 250) -> pd.DataFrame:
    r"""The expected next-step price move of each asset, from a VECM refitted every day on a rolling window.

    Why you'd use it: this is the trading version of `fit_vecm`. Every day it
    refits on the last `window` rows only (no look-ahead), measures how far
    each spread is from its level today, and turns that into "asset 1 should
    move by +0.3, asset 2 by -0.1, ...". Buy the ones expected to rise, sell
    the ones expected to fall.

    For each day, with `alpha`, `beta` and the constant fitted on the last
    `window` rows: the error term is today's prices times `beta`, plus the
    constant, and the expected move is `alpha` times the error term.

    The error term is one number per spread (how stretched each spread is); the
    expected move is one number per asset.

    The model has no lagged changes (`k_ar_diff` = 0), so this is the model's
    whole one-step forecast, not just part of it.

    Args:
        prices: DataFrame of prices, one column per asset (2 to 12), no NaNs.
        rank: how many cointegrating relations to use (pick it once with
            `fit_vecm` on a training period). Re-picking it every day makes the
            signal jump around.
        window: rows in each fit. Bigger = steadier weights but slower to adapt.

    Returns:
        A DataFrame of expected next-step moves, same index and columns as
        `prices`, in price units. The first `window - 1` rows are NaN.

    Note: Changing this for your data:
        For a long/short book, positions proportional to the signal work:
        `positions = signal / signal.abs().sum(axis=1).mean() * units`.
        Using `np.sign(signal)` is the cruder all-or-nothing version.

    Warning: When it breaks:
        If the relation isn't real (rank too high), the "spread" is a random
        walk and the signal keeps betting on a gap that never closes. The
        forecast is small next to the daily noise, so costs eat it quickly.

    Examples:
        >>> signal = error_correction_signal(prices[["X", "Y", "Z"]], rank=1, window=250)
        >>> positions = np.sign(signal).fillna(0)
    """
    _check_price_panel(prices, min_rows=window)
    n_rows, n_assets = prices.shape
    if not 1 <= rank < n_assets:
        raise ValueError(f"rank must be between 1 and n_assets - 1 = {n_assets - 1}, got {rank}")
    if not isinstance(window, (int, np.integer)) or window < 30:
        raise ValueError(f"window must be a whole number of at least 30 rows, got {window!r}")

    price_values = prices.to_numpy(dtype=float)  # plain numbers for statsmodels (see fit_vecm)
    expected_moves = np.full((n_rows, n_assets), np.nan)
    for end_row in range(window - 1, n_rows):
        # Only rows up to and including today: no look-ahead.
        window_prices = price_values[end_row - window + 1 : end_row + 1]
        try:
            fitted = VECM(window_prices, k_ar_diff=0, coint_rank=rank, deterministic="ci").fit()
        except np.linalg.LinAlgError as error:
            # "Singular matrix" = the fit can't separate the assets in this window,
            # usually because one of them doesn't move at all inside it.
            raise ValueError(
                f"the VECM fit failed on the window ending at row {end_row} ({error}): usually an asset "
                "that doesn't move inside that window, or two identical columns. Use a longer window."
            ) from error
        todays_prices = window_prices[-1]
        # How far each spread is from its long-run level today (r numbers).
        error_term = fitted.beta.T @ todays_prices + np.ravel(fitted.det_coef_coint)
        # alpha turns "spread is 2 too high" into "asset 1 falls 0.1, asset 2 rises 0.05".
        expected_moves[end_row] = fitted.alpha @ error_term

    return pd.DataFrame(expected_moves, index=prices.index, columns=prices.columns)
```
