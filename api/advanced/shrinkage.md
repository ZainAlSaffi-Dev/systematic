# `systematic.advanced.shrinkage`

```python
r"""Shrinkage: pull noisy estimates towards zero (or towards something simpler) so they're less wrong on average.

What problem this solves: every number you estimate from data (a mean
return, a z-score, a covariance) is the truth plus noise. When you estimate
LOTS of numbers at once (50 stocks' alphas, a $50 \times 50$ covariance matrix), the
biggest estimates are biggest partly because their noise happened to be big.
If you trade on them as-is, you over-bet on luck. **Shrinkage** deliberately
pulls the estimates in. You add a small bias and remove a lot of noise, and
the total error goes down.

Three tools, from simplest to fanciest:

- `james_stein_shrink`: multiply every estimate by the same factor between 0
  and 1. How much depends on how spread out the estimates are compared to the noise.
- `tweedie_shrink`: shrink noisy estimates towards zero, and more for the
  ones that are probably noise. A z-score of 1 in a crowd of z-scores around
  0 gets pulled hard; a z-score of 4 standing on its own barely moves.
- `denoise_covariance`: clean a covariance matrix by flattening the
  eigenvalues that random-matrix theory says are pure noise.

Why the basic version isn't enough: the raw sample estimate is the "basic
version", and with many assets and few days it's dominated by noise. A
min-variance portfolio built from a raw $50 \times 50$ covariance from 250 days puts
big bets on directions that only look safe by luck.

Prerequisites: lecture 02a (z-scores, p-values) and A1 (eigenvalues and the
Marchenko-Pastur edge). You can skip this if you estimate only a few numbers
from lots of data: shrinkage matters when (number of estimates) / (number of
observations) isn't small.

The aspect ratio is $N / T$ (assets over days), the same as in `factors.py`.

Further reading (refinements we deliberately left out):

- Fit the Marchenko-Pastur noise variance to the eigenvalue histogram instead
  of assuming 1 (Lopez de Prado, "Machine Learning for Asset Managers", ch. 2).
- Ledoit-Wolf shrinkage of the covariance towards a simple target:
  `sklearn.covariance.LedoitWolf`, already installed.
- Optimal singular-value shrinkage of a whole coefficient matrix (Gavish &
  Donoho): the original competition code used it on its cross-asset
  autoregression.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from systematic.advanced.factors import _check_returns, marchenko_pastur_edge


def _check_estimates(estimates, min_length: int = 1) -> np.ndarray:
    """Turn the input into a 1-D float array and complain clearly if it's unusable."""
    values = np.asarray(estimates, dtype=float)
    if values.ndim != 1:
        raise ValueError("estimates must be one list of numbers (1-D), e.g. one z-score per asset")
    if len(values) < min_length:
        raise ValueError(f"need at least {min_length} estimates, got {len(values)}")
    if np.isnan(values).any():
        raise ValueError("estimates has NaNs: drop them first (e.g. .dropna())")
    if np.isinf(values).any():
        raise ValueError("estimates has infinite values: usually a t-stat with a zero standard error, drop it")
    return values


def _same_type_as(original, values: np.ndarray):
    """Give back a Series with the original index if a Series came in, otherwise an array."""
    if isinstance(original, pd.Series):
        return pd.Series(values, index=original.index, name=original.name)
    return values


def james_stein_shrink(estimates, noise_variance: float = 1.0):
    r"""Multiply every estimate by one factor between 0 and 1 (the positive-part James-Stein estimator).

    Why you'd use it: if you have a z-score for each of 50 stocks, the
    collection is more spread out than the true values, because noise adds
    spread. James-Stein measures how much of the spread is noise and shrinks
    everything by that much. It's provably better on average (lower total
    squared error) than the raw estimates whenever you have 3 or more.

    How it works (lecture A4 has the formula): every estimate is multiplied by
    the same factor between 0 and 1. The factor compares the total squared
    size of the estimates with what noise alone would give (the number of
    estimates times `noise_variance`). If the two are about equal, the
    estimates look like pure noise and the factor is near 0. If the estimates
    are much bigger than noise, the factor is near 1.

    The factor is never allowed below 0 (the **positive part**): without that,
    a tiny total would give a negative factor and flip every sign, which is silly.

    Args:
        estimates: a Series, list or 1-D array of estimates, all on the same
            noise scale. Standardise first (divide each by its standard error).
        noise_variance: the noise variance of each estimate. 1.0 for z-scores.

    Returns:
        The shrunk estimates, same type and index as the input. Every value
        keeps its sign and gets smaller (or stays the same). With fewer than
        3 estimates, they come back unchanged.

    Note: Changing this for your data:
        This shrinks towards 0. To shrink towards the average instead, pass
        `estimates - estimates.mean()`, and add the mean back afterwards.

    Warning: When it breaks:
        If the estimates have different noise levels (one stock has 1,000 days
        of data, another 50), standardise them first, or the noisy ones
        decide the factor for everyone.

    Examples:
        >>> shrunk_alphas = james_stein_shrink(alpha_t_stats)
    """
    values = _check_estimates(estimates)
    if not noise_variance > 0:  # written this way round so NaN fails too
        raise ValueError(f"noise_variance must be positive, got {noise_variance}")
    n_estimates = len(values)
    total_squared = float(values @ values)  # sum of z_i^2
    if n_estimates < 3 or total_squared == 0:
        # James-Stein only helps with 3 or more; with all zeros there's nothing to shrink.
        return _same_type_as(estimates, values.copy())
    shrink_factor = max(0.0, 1.0 - (n_estimates - 2) * noise_variance / total_squared)
    return _same_type_as(estimates, shrink_factor * values)


def tweedie_shrink(z_scores):
    r"""Empirical-Bayes shrinkage: pull each z-score towards zero, more for the ones that are probably noise.

    Why you'd use it: James-Stein shrinks everything by the same factor. But
    if 45 of your 50 stocks have no edge and 5 have a big one, you want to
    crush the 45 and leave the 5 alone. Tweedie's formula does that, using
    the shape of the whole crowd of z-scores to judge each one.

    How it works (Tweedie / Efron; lecture A4 has the formula): each z-score is
    a true value plus noise with variance 1. The best guess of the true value
    is the z-score plus the slope of the log-density at that point.

    - The density is that of ALL the z-scores together (how crowded each value
      is). We estimate it with a **Gaussian KDE** (kernel density estimate: a
      smooth histogram made by putting a little bell curve on each point).
    - The slope of the log-density: in a crowded region sloping down away from
      0, it points back towards 0, so the z-score gets pulled in. Far out in a
      quiet tail the density is flat-ish, so the pull is weak.

    Two safety rules on top (the formula is noisy at the edges):
    the result never gets further from 0 than the z-score was, and it never flips sign
    (it stops at 0 instead).

    Args:
        z_scores: a Series, list or 1-D array of at least 3 z-scores
            (estimate / standard error, so the noise variance is about 1).

    Returns:
        The shrunk z-scores, same type and index as the input. Each one has
        the same sign as before (or is 0) and is no bigger in size.

    Note: Changing this for your data:
        If your estimates aren't z-scores, divide by their standard errors
        first, shrink, then multiply back.

    Warning: When it breaks:
        With fewer than about 20 values the KDE is a poor guess of the true
        density, and the shrinkage is mostly guesswork. Values in the far
        tails sit where the KDE has almost no data, so their adjustment is
        unreliable: don't read much into it.

    Examples:
        >>> shrunk = tweedie_shrink(alpha_t_stats)
    """
    values = _check_estimates(z_scores, min_length=3)
    if np.std(values) == 0:
        raise ValueError("all z-scores are identical, so there's no distribution to learn from")

    # The KDE: a smooth estimate of the density f of all the z-scores.
    density_estimate = gaussian_kde(values)
    # Evaluate it on a fine grid that covers all the data plus a margin.
    grid = np.linspace(values.min() - 1.0, values.max() + 1.0, 512)
    # Floor at a tiny number so log() never sees a 0.
    density = np.maximum(density_estimate(grid), 1e-300)
    # np.gradient = numerical slope. Slope of log f = d/dz log f(z), the "score".
    score = np.gradient(np.log(density), grid)
    # Tweedie: best guess of the true value = z + score at z. (In Bayesian
    # language that's the "posterior mean": the average true value among all
    # the ones that could have produced this z.) np.interp reads the score off
    # the grid at each z.
    shrunk = values + np.interp(values, grid, score)

    # Safety rule 1: only ever shrink. If the formula pushed a value further out, keep the original.
    shrunk = np.where(np.abs(shrunk) > np.abs(values), values, shrunk)
    # Safety rule 2: never flip sign. If it crossed 0, stop at 0.
    shrunk = np.where(shrunk * values < 0, 0.0, shrunk)
    return _same_type_as(z_scores, shrunk)


def denoise_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    r"""A cleaned covariance matrix: the eigenvalues that look like pure noise are replaced by their average.

    Why you'd use it: a sample covariance from few days and many assets has
    some eigenvalues that are too small (directions that look riskless but
    aren't) and some too big, purely from noise. Portfolio optimisers love
    the too-small ones and pile into them. Flattening the noise eigenvalues
    removes those fake "safe" directions.

    The recipe (eigenvalue clipping, Laloux et al. 1999):

    1. Turn the covariance into a correlation matrix (divide by the stds).
    2. Eigen-decompose it. Any eigenvalue below the Marchenko-Pastur edge
       (`factors.marchenko_pastur_edge(N, T)`) is treated as noise.
    3. Replace all the noise eigenvalues by their average. The sum of the
       eigenvalues (the **trace**, here the number of assets) stays the same, so the total
       variance doesn't change.
    4. Rebuild the correlation, set its diagonal back to exactly 1, and
       multiply the stds back in.

    Args:
        returns: DataFrame of returns, one column per asset, no NaNs.

    Returns:
        The denoised covariance matrix as a DataFrame (assets $\times$ assets). Same
        variances as the sample covariance (so the same trace), and positive
        semi-definite (no negative eigenvalues: no portfolio has negative variance).

    Note: Changing this for your data:
        Want the correlation instead? Divide by the outer product of the
        stds: `stds = np.sqrt(np.diag(cleaned))`, then
        `cleaned / np.outer(stds, stds)`. For an optimiser, use this in
        place of `returns.cov()`.

    Warning: When it breaks:
        The edge assumes noise variance 1, so weak real factors just below
        the edge get flattened as if they were noise. It cleans estimation
        noise only: if the correlations really change over time, a clean
        estimate of the past is still a wrong estimate of the future.

    Examples:
        >>> clean_covariance = denoise_covariance(train_returns)
    """
    _check_returns(returns)
    n_days, n_assets = returns.shape

    sample_covariance = returns.cov().to_numpy()
    stds = np.sqrt(np.diag(sample_covariance))
    # Correlation = covariance divided by (std_i * std_j). np.outer builds that N x N table of products.
    correlation = sample_covariance / np.outer(stds, stds)

    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    edge = marchenko_pastur_edge(n_assets, n_days)
    is_noise = eigenvalues <= edge
    cleaned_eigenvalues = eigenvalues.copy()
    if is_noise.any():
        # Replacing by the average keeps their sum, so the trace (total variance) is unchanged.
        cleaned_eigenvalues[is_noise] = eigenvalues[is_noise].mean()

    # Rebuild: V @ diag(cleaned) @ V.T. (eigenvectors * cleaned) scales each column, same thing.
    cleaned_correlation = (eigenvectors * cleaned_eigenvalues) @ eigenvectors.T
    # The rebuilt diagonal drifts a bit away from 1; rescale so it's exactly 1 again.
    diagonal_root = np.sqrt(np.diag(cleaned_correlation))
    cleaned_correlation = cleaned_correlation / np.outer(diagonal_root, diagonal_root)

    cleaned_covariance = cleaned_correlation * np.outer(stds, stds)
    return pd.DataFrame(cleaned_covariance, index=returns.columns, columns=returns.columns)
```
