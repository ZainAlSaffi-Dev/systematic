r"""PCA factors: how many common drivers a panel of stocks has, and what's left once you take them out.

What problem this solves: with 50 stocks, most of each stock's daily move is
"the market went up" or "the sector went up". Those common moves are
**factors**. A pairs trade removes one common driver (the other stock in the
pair). This file removes *all* of them at once, using **PCA** (principal
component analysis: find the directions in which the 50 returns move together
the most). What's left over, the **idiosyncratic** (stock-specific) return, is
what a stat-arb book actually bets will mean-revert.

Why the basic version isn't enough: pairs trading needs you to find good pairs
one at a time, and most stocks don't have a clean partner. PCA gives every
stock a "partner": the factor portfolio that explains it best.

Prerequisites: lecture 03 (pairs: spread, z-score) and the PCA part of
lecture 08b (ML). You can skip this file if you only trade a handful of
assets: with fewer than about 10 there are too few stocks for PCA to tell
factors apart from noise.

The one number to understand here is the **aspect ratio**:

$$
\text{aspect ratio} = \frac{N}{T}
$$

with $N$ = `n_assets` and $T$ = `n_days`. Throughout `systematic.advanced` it
ALWAYS means assets divided by days. Some papers (and the original competition
code) flip it to $T / N$. We don't.

Eigenvectors and eigenvalues: an **eigenvector** $v$ of the
$N \times N$ correlation matrix $C$ is a list of $N$ weights (one per stock) with
the special property $C v = \lambda v$ (in code `C @ v`), where the number
$\lambda$ is the matching eigenvalue, i.e. multiplying by $C$ only stretches it,
it doesn't turn it. Hold those weights as a portfolio and the matching
**eigenvalue** is that portfolio's variance (in standardised units): how much
of the total variance that one direction explains. The eigenvalues of a
correlation matrix always add up to $N$. `np.linalg.eigh` finds them all.

Random-matrix theory: with few days and many assets, even pure
noise produces some big eigenvalues (if 50 stocks were truly unrelated and
you had infinite data, every eigenvalue would be exactly 1). The
**Marchenko-Pastur (MP) edge** tells you how big an eigenvalue pure noise can
produce by luck. Anything above the edge is probably a real factor.

Further reading (refinements we deliberately left out):

- Fit the noise variance instead of assuming 1 (the edge moves down once real
  factors have eaten some of the variance). See `shrinkage.denoise_covariance`.
- Avellaneda & Lee (2010) fit an OU model (`systematic.ou.fit_ou`) to each
  stock's cumulative residual and trade the "s-score" instead of a plain z-score.
- Sample eigenvectors are noisy too: spike theory (Benaych-Georges &
  Nadakuditi) says how much of each factor score is real, and the original
  code shrank the scores by that amount before taking residuals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _check_returns(returns: pd.DataFrame, min_rows: int = 3) -> None:
    """Complain clearly if a returns table can't be used for PCA."""
    if not isinstance(returns, pd.DataFrame):
        raise ValueError("returns must be a pandas DataFrame: one column per asset, one row per day")
    if returns.shape[1] < 2:
        raise ValueError(f"PCA needs at least 2 assets (columns), got {returns.shape[1]}")
    if returns.shape[0] < min_rows:
        raise ValueError(f"need at least {min_rows} rows (days) of returns, got {returns.shape[0]}")
    text_columns = [column for column in returns.columns if not pd.api.types.is_numeric_dtype(returns[column])]
    if text_columns:
        raise ValueError(f"these columns aren't numbers, convert or drop them first: {text_columns}")
    if returns.isna().to_numpy().any():
        raise ValueError("returns has NaNs: drop the first row after .diff() and fill or drop gaps first")
    if np.isinf(returns.to_numpy(dtype=float)).any():
        raise ValueError("returns has infinite values: usually a log of a 0 price, or dividing by a 0 price")
    if (returns.std() == 0).any():
        flat_assets = list(returns.columns[returns.std() == 0])
        raise ValueError(f"these assets never move (zero variance), drop them first: {flat_assets}")


def _check_n_factors(n_factors, n_assets: int) -> None:
    """n_factors has to be a whole number from 0 to n_assets - 1 (taking out all N leaves nothing)."""
    if not isinstance(n_factors, (int, np.integer)) or not 0 <= n_factors < n_assets:
        raise ValueError(f"n_factors must be a whole number between 0 and n_assets - 1 = {n_assets - 1}, got {n_factors!r}")


def marchenko_pastur_edge(n_assets: int, n_days: int, noise_variance: float = 1.0) -> float:
    r"""The biggest eigenvalue pure noise can produce: anything above it is probably a real factor.

    Why you'd use it: if you compute the correlation matrix of 50 completely
    unrelated stocks from 100 days, you'd hope every eigenvalue is 1. It isn't:
    sampling noise spreads them out between roughly 0.2 and 2.0. The
    Marchenko-Pastur law says exactly how far they spread, so you can tell a
    real factor (eigenvalue 10) from a lucky noise direction (eigenvalue 1.9).

    The formula (Marchenko-Pastur upper edge):

    $$
    \lambda_{+} = \sigma^2 \left(1 + \sqrt{N / T}\right)^2
    $$

    with $\sigma^2$ = `noise_variance`, $N$ = `n_assets` and $T$ = `n_days`.
    For a correlation matrix of pure noise, $\sigma^2 = 1$.

    Args:
        n_assets: number of assets $N$ (columns of your returns table).
        n_days: number of days $T$ (rows of your returns table).
        noise_variance: variance of the noise part of each (standardised)
            asset. Leave it at 1.0 for a correlation matrix.

    Returns:
        The edge as a float. More days (or fewer assets) = edge closer to 1,
        because with lots of data noise eigenvalues all sit near 1.

    Note: Changing this for your data:
        If you already know a few factors explain, say, 40% of the variance,
        the noise only has the other 60%, so pass `noise_variance=0.6` for a
        lower (less conservative) edge.

    Warning: When it breaks:
        The law is for independent, roughly normal returns. Fat tails and
        volatility clustering push a few noise eigenvalues past the edge, so
        treat an eigenvalue just above it as "maybe".

    Examples:
        >>> marchenko_pastur_edge(n_assets=50, n_days=500)   # about 1.73
    """
    if n_assets < 1 or n_days < 1:
        raise ValueError(f"n_assets and n_days must both be at least 1, got {n_assets} and {n_days}")
    if not noise_variance > 0:  # written this way round so NaN fails too
        raise ValueError(f"noise_variance must be positive, got {noise_variance}")
    # The aspect ratio N / T: how many assets per day of data. Big = noisy matrix.
    aspect_ratio = n_assets / n_days
    return float(noise_variance * (1.0 + np.sqrt(aspect_ratio)) ** 2)


def count_factors(returns: pd.DataFrame) -> int:
    """How many real common factors drive these returns: the eigenvalues above the Marchenko-Pastur edge.

    Why you'd use it: PCA always gives you as many components as assets. You
    need to decide how many to keep as "factors". Too few and the residuals
    still contain market moves; too many and you've thrown away the
    stock-specific moves you wanted to trade. This picks the number by asking
    "which eigenvalues are too big to be noise?".

    Args:
        returns: DataFrame of returns (not prices), one column per asset, one
            row per day, no NaNs. E.g. `signals.log_returns(prices).dropna()`.

    Returns:
        The number of eigenvalues of the correlation matrix above
        `marchenko_pastur_edge(n_assets, n_days)`, as an int. Can be 0 (pure noise).

    Note: Changing this for your data:
        If an asset is itself an index of the others (the Algothon `ALGO`
        column), drop it first: it duplicates the market factor and adds an
        eigenvalue of nearly 0 at the bottom.

    Warning: When it breaks:
        The edge assumes every eigenvalue is noise (noise variance 1). Once a
        big market factor takes its share, the rest is smaller than 1, so this
        count is on the conservative side: a weak real factor can slip under
        the edge. It also uses the whole sample, so count on a training window.

    Examples:
        >>> returns = np.log(prices).diff().dropna()
        >>> count_factors(returns)
    """
    _check_returns(returns)
    n_days, n_assets = returns.shape
    # We use the CORRELATION matrix (covariance of standardised returns), so a
    # $300 stock and a $10 stock count the same, and pure noise has variance 1.
    correlation = returns.corr().to_numpy()
    # eigvalsh is the eigenvalue routine for symmetric matrices (the "h" is for
    # Hermitian). Each eigenvalue = variance explained by one direction.
    eigenvalues = np.linalg.eigvalsh(correlation)
    edge = marchenko_pastur_edge(n_assets, n_days)
    return int((eigenvalues > edge).sum())


def pca_residuals(returns: pd.DataFrame, n_factors: int) -> pd.DataFrame:
    r"""Each asset's return minus the part explained by the top `n_factors` PCA factors.

    Why you'd use it: the leftover (idiosyncratic) return is the stock-specific
    move. Market and sector moves are gone, so if a stock jumped today and its
    residual is big, it moved for its own reasons, and those moves are what
    tend to reverse.

    The maths, one step per line ($T$ = number of days, $N$ = number of
    assets, $k$ = `n_factors`; the names in backticks are the variables in the code).
    $R$ is the returns table, and $\bar{r}$ and $s$ are each column's mean and std:

    - `standardised` $Z = (R - \bar{r}) / s$, size $T \times N$: each asset now
      has mean 0, std 1.
    - `correlation` $C$, size $N \times N$: the correlation matrix of the returns.
    - `loadings` $L$, size $N \times k$: the top $k$ eigenvectors of $C$.
    - `factor_returns` $F = Z L$, size $T \times k$: one return per factor per day.
    - `residual_standardised` $E = Z - F L^\top$: what the factors don't explain.
    - `residuals` $= E \cdot s$: back to return units.

    Each column of `loadings` is an **eigenportfolio**: a set of weights on
    the $N$ assets whose return is one factor.

    Args:
        returns: DataFrame of returns, one column per asset, no NaNs.
        n_factors: how many factors to take out ($k$). 0 just demeans each
            column. Use `count_factors` to pick it.

    Returns:
        A DataFrame of residual returns, same index and columns as `returns`.
        In-sample, every column is exactly uncorrelated with every factor return.

    Note: Changing this for your data:
        This fits on whatever rows you pass in. For a trading signal, fit it
        on a rolling window that ends today (that's what
        `eigenportfolio_signal` does), never on the whole history.

    Warning: When it breaks:
        With fewer days than assets the correlation matrix is singular and the
        loadings are mostly noise. Keep the window at least as long as the
        number of assets, ideally a few times longer.

    Examples:
        >>> residuals = pca_residuals(returns, n_factors=3)
    """
    _check_returns(returns)
    n_days, n_assets = returns.shape
    _check_n_factors(n_factors, n_assets)

    # Standardise: every asset gets mean 0 and std 1, so no asset dominates
    # just because it's more volatile.
    means = returns.mean()
    stds = returns.std()
    standardised = ((returns - means) / stds).to_numpy()

    correlation = returns.corr().to_numpy()
    # eigh gives eigenvalues in INCREASING order, with matching eigenvector columns.
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    # argsort()[::-1] = the positions of the eigenvalues from biggest to smallest.
    biggest_first = np.argsort(eigenvalues)[::-1][:n_factors]
    loadings = eigenvectors[:, biggest_first]  # N x k, each column is one eigenportfolio

    # The return of each factor each day: a weighted sum of the standardised returns.
    factor_returns = standardised @ loadings  # T x k
    # Project the factors back onto the assets and subtract: what's left is
    # the part of each return that none of the k factors explains.
    residual_standardised = standardised - factor_returns @ loadings.T
    # Undo the standardisation (multiply by each asset's std) so the residual is in return units.
    residuals = residual_standardised * stds.to_numpy()
    return pd.DataFrame(residuals, index=returns.index, columns=returns.columns)


def eigenportfolio_signal(prices: pd.DataFrame, n_factors: int, window: int = 60) -> pd.DataFrame:
    r"""A z-score per asset per day: how stretched each stock is against its factors (Avellaneda-Lee style).

    Why you'd use it: this is the classic PCA stat-arb signal. Every day, take
    the last `window` days, strip out the factors, and add up each stock's
    residual returns into a running total (the **cumulative residual**, a kind
    of "spread against the factors"). If that spread is unusually high, the
    stock has outrun its factors and we bet it comes back. So trade
    `positions = -signal` (short the stretched-up ones, buy the stretched-down ones).

    For each day $t$ (using only rows up to $t$):

    - residuals $e_{i,u}$ = `pca_residuals` of the log returns of the last
      `window` days, with `n_factors` factors taken out ($i$ = asset, $u$ = day).
    - cumulative residual $X_{i,u} = \sum_{v \le u} e_{i,v}$, a running total
      per asset (`residuals.cumsum()`).
    - the signal:

    $$
    s_{i,t} = \frac{X_{i,t} - \bar{X}_i}{\sigma_{X_i}}
    $$

    where $\bar{X}_i$ and $\sigma_{X_i}$ are the mean and std of $X_i$ over
    the `window` days, separately for each asset.
    Because the residuals are demeaned inside the window, they add up to 0, so
    the cumulative residual on day $t$ is 0 by construction. The signal is then just "how far below today's
    level the cumulative residual sat on average": if it spent the window
    below today's level, the stock has just risen against its factors, and
    the signal is positive (sell).

    Args:
        prices: DataFrame of positive prices, one column per asset, no NaNs.
        n_factors: how many factors to strip out each day (see `count_factors`).
        window: days of returns in each PCA fit. Bigger = steadier factors, but
            slower to notice the factor structure changing. Keep it above the
            number of assets if you can.

    Returns:
        A DataFrame of z-scores, same index and columns as `prices`. The first
        `window` rows are NaN (one row is lost to the returns, the rest are warm-up).

    Note: Changing this for your data:
        Positions of `-signal` are in UNITS. To bet the same money on every
        stock, use `-signal * dollars_per_unit_of_signal / prices` instead.

    Warning: When it breaks:
        Earnings jumps and other one-off news put huge values in the residual
        that don't revert. Capping the signal (e.g. `.clip(-3, 3)`) helps. If
        two assets are copies of each other (or one is an index of the
        others), PCA gets confused: drop the duplicate.

    Examples:
        >>> signal = eigenportfolio_signal(prices, n_factors=3, window=60)
        >>> positions = (-signal).fillna(0)
    """
    if not isinstance(prices, pd.DataFrame):
        raise ValueError("prices must be a DataFrame: one column per asset")
    text_columns = [column for column in prices.columns if not pd.api.types.is_numeric_dtype(prices[column])]
    if text_columns:
        raise ValueError(f"these price columns aren't numbers, convert or drop them first: {text_columns}")
    if prices.isna().to_numpy().any():
        raise ValueError("prices has NaNs: fill or drop them first (see data.load_price_panel)")
    if (prices.to_numpy() <= 0).any():
        raise ValueError("prices must be positive (we take logs)")
    _check_n_factors(n_factors, prices.shape[1])
    if not isinstance(window, (int, np.integer)) or window < n_factors + 3:
        raise ValueError(f"window must be a whole number of at least n_factors + 3 = {n_factors + 3}, got {window!r}")
    if len(prices) <= window:
        raise ValueError(f"need more than window = {window} rows of prices, got {len(prices)}")

    # Log returns: row 0 is NaN because there's no yesterday.
    returns = np.log(prices).diff()
    n_rows, n_assets = prices.shape
    z_scores = np.full((n_rows, n_assets), np.nan)

    # Walk forward one day at a time. The window ending at `end_row` uses
    # returns rows end_row - window + 1 .. end_row, so the first full window
    # ends at row `window` (row 0 has no return).
    for end_row in range(window, n_rows):
        window_returns = returns.iloc[end_row - window + 1 : end_row + 1]
        try:
            residuals = pca_residuals(window_returns, n_factors)
        except ValueError as error:
            # Usually an asset that doesn't move at all inside this one window
            # (common with tick data). Say WHICH window, so it's easy to find.
            raise ValueError(
                f"PCA failed on the window ending at row {end_row} ({error}). "
                "Use a longer window, or drop assets that sit still for long stretches."
            ) from error
        # Running total of residual returns = the stock's "spread against its factors".
        cumulative_residual = residuals.cumsum()
        latest_level = cumulative_residual.iloc[-1]  # 0 by construction, kept so the formula reads plainly
        z_scores[end_row] = (latest_level - cumulative_residual.mean()) / cumulative_residual.std()

    return pd.DataFrame(z_scores, index=prices.index, columns=prices.columns)
