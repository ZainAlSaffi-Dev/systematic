r"""Is my backtest Sharpe real, or did I just try enough things until one looked good?

What problem this solves: if you try 100 strategy variants on the same data
and keep the best, its Sharpe ratio is the *maximum* of 100 noisy numbers.
That maximum is big even when every variant is useless. The tools here put a
number on that:

- **PSR** (probabilistic Sharpe ratio): the probability that the true Sharpe
  is above a benchmark, given how long and how fat-tailed your PnL is.
- **DSR** (deflated Sharpe ratio): the PSR, but with the benchmark raised to
  the Sharpe you'd expect from the luckiest of `n_trials` useless strategies.
- **MinTRL** (minimum track record length): how many days of PnL you need
  before the Sharpe means anything.
- **PBO** (probability of backtest overfitting, via CSCV): how often the
  variant that looks best in one half of the data is below average in the
  other half.
- **CPCV** (combinatorial purged cross-validation) splits: many train/test
  splits instead of one, so you get a distribution of out-of-sample results.

Why the basic version isn't enough: `backtest.performance_metrics` gives you
one Sharpe and `validation.walk_forward_backtest` gives you one
out-of-sample path. Neither tells you how many variants you tried to get there.

Prerequisites: lecture 06 (backtesting, Sharpe) and 07 (validation,
walk-forward, embargo). You can skip this if you only ever tested one
strategy with one set of parameters, decided before looking at the data.
(Be honest about that.)

Conventions used everywhere in this file:

- Sharpe ratios are PER PERIOD (per row), NOT annualised: $\bar{x} / s$, the
  mean over the std of the PnL. Multiply by $\sqrt{252}$ yourself for daily data. The formulas below are
  written for the per-period number.
- The std uses `ddof=1` (divide by $n - 1$), the same as `performance_metrics`.
- Kurtosis is the Pearson kurtosis (a normal distribution has 3), not the
  "excess" kurtosis (normal = 0).
- $\binom{n}{k}$, "$n$ choose $k$", is the number of ways to pick $k$ things
  out of $n$ when the order doesn't matter: $\frac{n!}{k!\,(n - k)!}$. E.g.
  $\binom{4}{2} = 6$, because
  from chunks {0, 1, 2, 3} you can pick 01, 02, 03, 12, 13, 23.
  `math.comb(n, k)` computes it.

Further reading: Bailey & Lopez de Prado, "The Sharpe Ratio Efficient
Frontier" (2012, PSR and MinTRL), "The Deflated Sharpe Ratio" (2014),
Bailey, Borwein, Lopez de Prado & Zhu, "The Probability of Backtest
Overfitting" (2017), and Lopez de Prado, "Advances in Financial Machine
Learning" chapter 12 (CPCV).
"""

from __future__ import annotations

import itertools
from math import comb

import numpy as np
import pandas as pd
from scipy import stats


def _check_pnl(pnl, min_length: int = 3) -> np.ndarray:
    """Turn a PnL series into a float array and complain clearly if it's unusable."""
    values = np.asarray(pnl, dtype=float)
    if values.ndim != 1:
        raise ValueError("pnl must be one series (1-D): pass one strategy's PnL per row")
    if len(values) < min_length:
        raise ValueError(f"pnl needs at least {min_length} rows, got {len(values)}")
    if np.isnan(values).any():
        raise ValueError("pnl has NaNs: drop the warm-up rows or fill them with 0 first")
    if np.isinf(values).any():
        raise ValueError("pnl has infinite values: check for a division by a zero price")
    if np.std(values) == 0:
        raise ValueError("pnl never changes (zero variance), so its Sharpe ratio isn't defined")
    return values


def _sharpe_variance_term(pnl_values: np.ndarray, sharpe: float) -> float:
    """The fat-tail adjustment shared by PSR, DSR and MinTRL: 1 - skew * SR + (kurtosis - 1) / 4 * SR^2."""
    skewness = float(stats.skew(pnl_values))
    kurtosis = float(stats.kurtosis(pnl_values, fisher=False))  # Pearson: normal = 3
    return 1.0 - skewness * sharpe + (kurtosis - 1.0) / 4.0 * sharpe**2


def probabilistic_sharpe_ratio(pnl, benchmark_sharpe: float = 0.0) -> float:
    r"""The probability that the TRUE per-period Sharpe ratio is above `benchmark_sharpe`.

    Why you'd use it: a Sharpe of 0.1 per day from 30 days could easily be
    luck. The same Sharpe from 1,000 days almost certainly isn't. PSR turns
    "Sharpe + how much data + how fat-tailed" into one probability.

    The formula (Bailey & Lopez de Prado 2012):

    $$
    z = \frac{(SR - SR^*) \sqrt{n - 1}}{\sqrt{1 - \gamma_3\, SR + \frac{\gamma_4 - 1}{4} SR^2}},
    \qquad \text{PSR} = \Phi(z)
    $$

    - $SR$: the per-period Sharpe ratio, mean / std of the PnL.
    - $SR^*$: the Sharpe you want to beat, `benchmark_sharpe` (0 = "is it
      positive at all?").
    - $n$: number of PnL rows.
    - $\gamma_3$: skewness of the PnL (negative = occasional big losses).
    - $\gamma_4$: Pearson kurtosis of the PnL (bigger = fatter tails, normal = 3).
    - $\Phi$: the standard normal cumulative distribution function (CDF):
      $\Phi(z)$ = the probability that a draw from a $N(0, 1)$ is below $z$.
      $\Phi(0) = 0.5$, $\Phi(1.645) = 0.95$. It turns the z-score into a probability.

    Fat tails and negative skew make the denominator bigger, so they LOWER the PSR.

    Args:
        pnl: a Series or 1-D array of PnL per row (not cumulative).
        benchmark_sharpe: the per-period Sharpe to beat. To use an annual
            Sharpe, divide it by $\sqrt{252}$ first for daily data.

    Returns:
        A probability between 0 and 1. Above 0.95 is the usual "convincing" bar.
        A PnL with mean exactly 0 gives 0.5 (coin flip).

    Note: Changing this for your data:
        For tick data with lots of zero-PnL rows, aggregate to daily PnL
        first: the formula assumes rows are independent.

    Warning: When it breaks:
        Autocorrelated PnL (today's PnL predicts tomorrow's, common with slow
        strategies) makes $n$ look bigger than it really is, so PSR is too high.
        It says nothing about how many strategies you tried: that's the DSR.

    Examples:
        >>> probabilistic_sharpe_ratio(result["pnl"])
    """
    pnl_values = _check_pnl(pnl)
    n_rows = len(pnl_values)
    sharpe = pnl_values.mean() / pnl_values.std(ddof=1)
    variance_term = _sharpe_variance_term(pnl_values, sharpe)
    z_score = (sharpe - benchmark_sharpe) * np.sqrt(n_rows - 1) / np.sqrt(variance_term)
    return float(stats.norm.cdf(z_score))


def _expected_max_sharpe(n_trials: int, trials_sharpe_std: float) -> float:
    """The Sharpe you'd expect from the best of `n_trials` useless strategies (true Sharpe 0)."""
    if n_trials == 1:
        return 0.0  # with one trial there's no "best of", so no deflation
    euler_gamma = np.euler_gamma  # 0.5772..., a constant from the maths of maxima
    # Approximate expected maximum of n_trials standard normals (Bailey & Lopez de Prado 2014):
    #   E[max] ~ (1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N e))
    expected_max_of_normals = (1 - euler_gamma) * stats.norm.ppf(1 - 1 / n_trials) + euler_gamma * stats.norm.ppf(
        1 - 1 / (n_trials * np.e)
    )
    return float(trials_sharpe_std * expected_max_of_normals)


def deflated_sharpe_ratio(pnl, n_trials: int, trials_sharpe_std: float | None = None) -> float:
    r"""The PSR against the Sharpe the luckiest of `n_trials` useless strategies would have shown.

    Why you'd use it: you tried 50 parameter sets and kept the best. Even if
    all 50 were useless, the best one has a positive Sharpe just by luck. The
    DSR raises the bar to that "luckiest useless" Sharpe, then asks how likely
    your strategy beats it.

    The formula:

    $$
    SR_{\text{luckiest}} = \sigma_{SR} \left( (1 - \gamma)\, \Phi^{-1}\left(1 - \frac{1}{N}\right)
    + \gamma\, \Phi^{-1}\left(1 - \frac{1}{N e}\right) \right)
    $$

    $$
    \text{DSR} = \text{PSR}(\text{pnl}, SR^* = SR_{\text{luckiest}})
    $$

    - $N$: number of strategy variants you tried (`n_trials`).
    - $\sigma_{SR}$: how much the Sharpe ratios of those variants spread out
      (their std, `trials_sharpe_std`).
    - $\gamma$: the Euler-Mascheroni constant, $\approx 0.5772$.
    - $e$: Euler's number, $\approx 2.718$.
    - $\Phi^{-1}$: the inverse of the standard normal CDF (`scipy.stats.norm.ppf`).

    Args:
        pnl: PnL per row of the strategy you picked (the winner).
        n_trials: how many variants you tried in total, including the winner.
            Count honestly: every parameter set, every idea you threw away.
        trials_sharpe_std: the std of the per-period Sharpe ratios across all
            the variants. Best: compute it from your grid search. None =
            use $1 / \sqrt{n - 1}$, the spread you'd get from pure noise.

    Returns:
        A probability between 0 and 1. Always $\le$ the PSR, and it goes down as
        `n_trials` goes up. With `n_trials=1` it equals the PSR.

    Note: Changing this for your data:
        If your variants are near-copies of each other (window 20 vs 21), they
        aren't really independent trials. Count clusters of similar variants
        instead of every single one.

    Warning: When it breaks:
        It only knows about the trials you tell it about. If you forget the
        30 ideas you tried last week, it can't deflate for them.

    Examples:
        >>> deflated_sharpe_ratio(best_pnl, n_trials=50)
    """
    pnl_values = _check_pnl(pnl)
    if not isinstance(n_trials, (int, np.integer)) or n_trials < 1:
        raise ValueError(f"n_trials must be a whole number >= 1, got {n_trials!r}")
    if trials_sharpe_std is None:
        # Under "no strategy works", an estimated per-period Sharpe from n rows
        # has a std of about 1 / sqrt(n - 1).
        trials_sharpe_std = 1.0 / np.sqrt(len(pnl_values) - 1)
    if trials_sharpe_std < 0:
        raise ValueError(f"trials_sharpe_std can't be negative, got {trials_sharpe_std}")
    luckiest_useless_sharpe = _expected_max_sharpe(int(n_trials), trials_sharpe_std)
    return probabilistic_sharpe_ratio(pnl_values, benchmark_sharpe=luckiest_useless_sharpe)


def minimum_track_record_length(pnl, benchmark_sharpe: float = 0.0, confidence: float = 0.95) -> float:
    r"""How many rows of PnL you need before you can say "the true Sharpe beats the benchmark" with `confidence`.

    Why you'd use it: it answers "is 6 months of backtest enough?". It's the
    PSR formula solved for $n$: the $n$ at which PSR would hit `confidence`.

    $$
    \text{MinTRL} = 1 + \left(1 - \gamma_3\, SR + \frac{\gamma_4 - 1}{4} SR^2\right)
    \left(\frac{\Phi^{-1}(c)}{SR - SR^*}\right)^2
    $$

    Same symbols as in `probabilistic_sharpe_ratio`, plus $c$ = `confidence`
    and $\Phi^{-1}(c)$: the inverse of $\Phi$, i.e. the z-score you have to
    reach (1.645 for $c = 0.95$).

    Args:
        pnl: PnL per row.
        benchmark_sharpe: per-period Sharpe to beat.
        confidence: how sure you want to be, e.g. 0.95.

    Returns:
        A number of rows (float). If you have fewer rows than this, your
        track record is too short. `inf` if the Sharpe isn't above the benchmark
        at all (no amount of data will help).

    Note: Changing this for your data:
        The answer is in rows of YOUR data: days for daily PnL. Divide by 252
        for years.

    Warning: When it breaks:
        It plugs in the measured Sharpe as if it were the truth. If your
        Sharpe is inflated by overfitting, the MinTRL is too short.

    Examples:
        >>> minimum_track_record_length(result["pnl"], confidence=0.95) / 252   # years
    """
    pnl_values = _check_pnl(pnl)
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}")
    sharpe = pnl_values.mean() / pnl_values.std(ddof=1)
    if sharpe <= benchmark_sharpe:
        return float("inf")
    variance_term = _sharpe_variance_term(pnl_values, sharpe)
    z_needed = stats.norm.ppf(confidence)
    return float(1.0 + variance_term * (z_needed / (sharpe - benchmark_sharpe)) ** 2)


def _sharpe_per_column(pnl_values: np.ndarray) -> np.ndarray:
    """Per-period Sharpe of every column of a (rows, strategies) array. 0 for a column that never moves."""
    means = pnl_values.mean(axis=0)
    stds = pnl_values.std(axis=0, ddof=1)
    # np.divide with `where` skips the zero-std columns instead of dividing by 0.
    return np.divide(means, stds, out=np.zeros_like(means), where=stds > 0)


def probability_of_backtest_overfitting(pnl_matrix: pd.DataFrame, n_blocks: int = 10) -> dict:
    r"""PBO via CSCV: how often the best-looking strategy in one half is below the median in the other half.

    Why you'd use it: this needs no formula for "how many trials". You give
    it the PnL of EVERY variant you tried, and it checks directly whether
    picking the best in-sample variant helps out of sample.

    How CSCV (combinatorially symmetric cross-validation) works:

    1. Cut the rows into `n_blocks` equal chunks in time order (never shuffle).
    2. For every way of choosing half the chunks ($\binom{S}{S/2}$ ways, $S$ = `n_blocks`):
       the chosen half is in-sample (IS), the other half is out-of-sample (OOS).
    3. Find the strategy with the best IS Sharpe.
    4. Rank all strategies by OOS Sharpe (1 = worst, $N$ = best). Turn the
       winner's rank into a relative rank $\omega = \text{rank} / (N + 1)$, and into a
       **logit** $\lambda = \ln\left(\frac{\omega}{1 - \omega}\right)$. The logit just stretches a
       number between 0 and 1 onto the whole number line: 0.5 goes to 0,
       numbers above 0.5 go positive, numbers below go negative.
       $\lambda > 0$ = the IS winner is above the OOS median; $\lambda \le 0$ = at
       or below it.
    5. PBO = the fraction of splits with $\lambda \le 0$.

    We use the rank convention of Bailey, Borwein, Lopez de Prado & Zhu
    (2017): $\omega = \text{rank} / (N + 1)$. (Some code counts "strategies beaten" over
    $N - 1$ instead; it gives slightly different numbers.)

    How to read it: 0.5 = picking the IS winner is a coin flip; it tells you
    nothing. Near 0 = the IS winner really is good OOS. Above 0.5 = picking
    the IS winner actively hurts: classic overfitting.

    Args:
        pnl_matrix: DataFrame of PnL, one row per period, one column per
            strategy variant (at least 2 columns), no NaNs.
        n_blocks: number of time chunks. Must be even. 10 gives 252 splits;
            16 gives 12,870, which is slower but smoother.

    Returns:
        A dict with `pbo` (float between 0 and 1), `n_splits` (int) and
        `logits` (numpy array, one $\lambda$ per split, for a histogram).

    Note: Changing this for your data:
        It uses the per-period Sharpe to pick and rank. If you choose
        strategies by something else (total PnL, drawdown), change both
        `_sharpe_per_column` calls to that score.

    Warning: When it breaks:
        Each half has only half the rows, so with short data every Sharpe is
        noisy and PBO drifts towards 0.5. If all your variants are nearly the
        same strategy, ranks are decided by tiny differences and PBO is noisy too.
        One PBO value is itself noisy: on pure-noise PnL it averages about 0.43
        but single runs range from 0.08 to 0.86 (lecture A3), so a value between
        about 0.3 and 0.7 is not evidence either way.

    Examples:
        >>> pnl_matrix = pd.DataFrame({window: run_backtest(...)["pnl"] for window in windows})
        >>> probability_of_backtest_overfitting(pnl_matrix, n_blocks=10)["pbo"]
    """
    pnl_values = np.asarray(pnl_matrix, dtype=float)
    if pnl_values.ndim != 2 or pnl_values.shape[1] < 2:
        raise ValueError("pnl_matrix must be a table with one column per strategy and at least 2 strategies")
    if not np.isfinite(pnl_values).all():
        raise ValueError("pnl_matrix has NaNs or infinite values: drop the warm-up rows or fill them with 0 first")
    if not isinstance(n_blocks, (int, np.integer)) or n_blocks < 2 or n_blocks % 2 != 0:
        raise ValueError(f"n_blocks must be an even whole number >= 2, got {n_blocks!r}")
    n_rows, n_strategies = pnl_values.shape
    if n_rows < 2 * n_blocks:
        raise ValueError(f"need at least 2 rows per block ({2 * n_blocks} rows), got {n_rows}")

    # Row numbers of each block, in time order. array_split copes with n_rows
    # not dividing evenly (the first few blocks get one extra row).
    blocks = np.array_split(np.arange(n_rows), n_blocks)

    logits = []
    # combinations(range(10), 5) = every way to pick 5 of the 10 blocks, e.g. (0, 1, 2, 3, 4), (0, 1, 2, 3, 5), ...
    for in_sample_blocks in itertools.combinations(range(n_blocks), n_blocks // 2):
        in_sample_rows = np.concatenate([blocks[block] for block in in_sample_blocks])
        out_of_sample_rows = np.concatenate(
            [blocks[block] for block in range(n_blocks) if block not in in_sample_blocks]
        )
        in_sample_sharpe = _sharpe_per_column(pnl_values[in_sample_rows])
        out_of_sample_sharpe = _sharpe_per_column(pnl_values[out_of_sample_rows])

        # The strategy you'd have picked if you only saw the in-sample half.
        picked = int(np.argmax(in_sample_sharpe))
        # rankdata gives 1 to the worst OOS Sharpe and N to the best (ties share an average rank).
        out_of_sample_ranks = stats.rankdata(out_of_sample_sharpe)
        relative_rank = out_of_sample_ranks[picked] / (n_strategies + 1)  # "omega", strictly between 0 and 1
        logits.append(np.log(relative_rank / (1 - relative_rank)))  # "lambda"

    logits = np.array(logits)
    return {"pbo": float(np.mean(logits <= 0)), "n_splits": len(logits), "logits": logits}


def combinatorial_purged_cv_splits(
    n_rows: int, n_groups: int, n_test_groups: int, embargo: int = 0
) -> list[tuple[np.ndarray, np.ndarray]]:
    r"""Every way of using `n_test_groups` of `n_groups` time chunks as the test set, with a gap around each test chunk.

    Why you'd use it: walk-forward gives you ONE out-of-sample path, which is
    one draw of luck. CPCV tests on every combination of chunks, so you can
    stitch the test results into several full-length out-of-sample paths
    (see `cpcv_paths`) and look at the spread of their Sharpes.

    How it works:

    1. Cut rows 0..n_rows-1 into `n_groups` contiguous chunks (time order).
    2. For each of the $\binom{N}{k}$ choices of test chunks ($N$ = `n_groups`, $k$ = `n_test_groups`):
       test = those chunks; train = every other row, EXCEPT rows within
       `embargo` rows of a test chunk (before or after). That gap is the
       **purge/embargo**: it stops a training row from overlapping a test row
       through a rolling window or a multi-day target.

    Counts you can check: there are $\binom{N}{k}$ splits, and every chunk is
    in the test set of exactly $\binom{N-1}{k-1}$ of them.

    Args:
        n_rows: number of rows in your data.
        n_groups: number of chunks ($N$). 6 to 10 is typical.
        n_test_groups: chunks per test set ($k$), between 1 and $N - 1$.
            $k = 1$ is ordinary k-fold (with purging).
        embargo: rows dropped from training on EACH side of every test chunk.
            Set it to at least your longest lookback window or target horizon.

    Returns:
        A list of (train_rows, test_rows) pairs of numpy integer arrays, in
        the same format as `validation.walk_forward_splits`. Use them with
        `.iloc[...]`. Train and test never overlap.

    Note: Changing this for your data:
        We embargo both sides because rolling-window features look backwards
        and multi-day targets look forwards. If you only have one of those,
        you could embargo one side only and keep a bit more training data.

    Warning: When it breaks:
        Unlike walk-forward, some training rows come AFTER the test rows. That's
        fine for checking whether a rule generalises, but it's not a
        simulation of live trading. Too big an embargo can empty the
        training set (then this raises ValueError).

    Examples:
        >>> splits = combinatorial_purged_cv_splits(len(prices), n_groups=6, n_test_groups=2, embargo=20)
        >>> for train_rows, test_rows in splits: ...
    """
    for name, value in (("n_rows", n_rows), ("n_groups", n_groups), ("n_test_groups", n_test_groups), ("embargo", embargo)):
        if not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be a whole number, got {value!r}")
    if not 2 <= n_groups <= n_rows:
        raise ValueError(f"n_groups must be between 2 and n_rows ({n_rows}), got {n_groups}")
    if not 1 <= n_test_groups < n_groups:
        raise ValueError(f"n_test_groups must be between 1 and n_groups - 1 = {n_groups - 1}, got {n_test_groups}")
    if embargo < 0:
        raise ValueError(f"embargo can't be negative, got {embargo}")

    groups = np.array_split(np.arange(n_rows), n_groups)
    splits = []
    for test_groups in itertools.combinations(range(n_groups), n_test_groups):
        test_rows = np.concatenate([groups[group] for group in test_groups])
        # Start with every row allowed in training, then knock out the test chunks plus the embargo around them.
        allowed_in_training = np.ones(n_rows, dtype=bool)
        for group in test_groups:
            first_row, last_row = groups[group][0], groups[group][-1]
            allowed_in_training[max(0, first_row - embargo) : last_row + embargo + 1] = False
        train_rows = np.flatnonzero(allowed_in_training)  # the row numbers that are still True
        if len(train_rows) == 0:
            raise ValueError("the embargo removed every training row: use a smaller embargo or fewer test groups")
        splits.append((train_rows, test_rows))
    return splits


def cpcv_paths(n_groups: int, n_test_groups: int) -> np.ndarray:
    r"""Which CPCV split supplies each chunk of each full-length backtest path.

    Why you'd use it: every chunk gets tested $\binom{N-1}{k-1}$ times across
    the splits ($N$ = `n_groups`, $k$ = `n_test_groups`). Line those test results up and you get that
    many complete out-of-sample histories ("paths"), each covering every
    chunk exactly once. One Sharpe per path = a distribution, not a single number.

    The rule (Lopez de Prado, AFML chapter 12): for chunk $g$, list the splits
    that test $g$ in the order `combinatorial_purged_cv_splits` returns them.
    Path $p$ uses the $p$-th one. So every (split, chunk) test result is used in
    exactly one path.

    Number of paths:

    $$
    \binom{N-1}{k-1} = \frac{k}{N} \binom{N}{k}
    $$

    Args:
        n_groups: same $N$ you gave `combinatorial_purged_cv_splits`.
        n_test_groups: same $k$.

    Returns:
        An int numpy array of shape (n_paths, n_groups). Entry [path, group]
        is the split number (position in the splits list) whose test
        result fills that chunk of that path.

    Note: Changing this for your data:
        To build path $p$'s PnL: for each chunk $g$, take the test PnL of split
        `paths[p, g]` on chunk $g$'s rows, and glue the chunks together in order.

    Warning: When it breaks:
        The paths share training data, so their Sharpes are correlated. The
        spread across paths understates the true uncertainty a bit.

    Examples:
        >>> paths = cpcv_paths(n_groups=6, n_test_groups=2)   # shape (5, 6)
    """
    for name, value in (("n_groups", n_groups), ("n_test_groups", n_test_groups)):
        if not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be a whole number, got {value!r}")
    if not 1 <= n_test_groups < n_groups:
        raise ValueError(f"n_test_groups must be between 1 and n_groups - 1, got {n_test_groups} with n_groups = {n_groups}")
    all_test_sets = list(itertools.combinations(range(n_groups), n_test_groups))
    n_paths = comb(n_groups - 1, n_test_groups - 1)
    paths = np.empty((n_paths, n_groups), dtype=int)
    for group in range(n_groups):
        # The split numbers (positions in the list) whose test set contains this chunk, in order.
        splits_testing_group = [split_number for split_number, test_set in enumerate(all_test_sets) if group in test_set]
        paths[:, group] = splits_testing_group  # path p gets the p-th one
    return paths
