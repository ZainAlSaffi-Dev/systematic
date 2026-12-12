"""How much of a backtest is luck: the block bootstrap.

A backtest is one sequence of PnL rows. The **block bootstrap** builds new
sequences of the same length by drawing blocks of consecutive rows from it at
random, with replacement, and joining them end to end. Doing that many times
shows how wide the range of outcomes is.

It matches the ordinary bootstrap in that both resample the data with
replacement to see how much a number would vary. It differs in that the
ordinary bootstrap draws single rows, which breaks any link between
neighbouring rows, and the block bootstrap draws whole blocks, so those links
survive inside each block.

Needs: numpy and pandas. `monte_carlo_backtest` also needs `engine.py` and
`metrics.py` from this folder, the rest of the file stands on its own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from systematic.backtest.engine import _as_frame, _quiet_log, logger, run_backtest
from systematic.backtest.metrics import performance_metrics

# ---------------------------------------------------------------------------
# How much of it is luck: block bootstrap
# ---------------------------------------------------------------------------


def choose_block_length(series: pd.Series | np.ndarray) -> int:
    r"""Pick a block length for the block bootstrap.

    Why you'd use it: blocks that are too short break up the patterns in your
    data (see `block_bootstrap`), blocks that are too long give you too few
    genuinely different resamples. This picks a sensible middle.

    If the `arch` package is installed we use the Politis-White method: it
    looks at how far the autocorrelation of the series reaches (how many rows
    apart values are still related) and picks the length that makes the
    bootstrap's variance estimate most accurate. If `arch` isn't installed we
    fall back to the cube root of the number of rows, the rate the theory says
    block lengths should grow with sample size.

    Args:
        series: something roughly stationary, like PnL per row or price
            changes. Not price levels.

    Returns:
        A whole number of rows, at least 1.

    Note: Changing this for your data:
        For a panel of assets, call this on each column and take the median.
        `pip install arch` to get the Politis-White estimate.

    Warning: When it breaks:
        On price LEVELS (non-stationary) Politis-White gives nonsense. Feed it
        changes. With fewer than about 30 rows any estimate is a guess.

    Examples:
        >>> choose_block_length(result["pnl"])
    """
    values = np.asarray(series, dtype=float)
    values = values[~np.isnan(values)]
    n_rows = len(values)
    # Too short, or constant (e.g. a flat strategy): there's no dependence to keep.
    if n_rows < 3 or np.std(values) == 0:
        return 1
    try:
        from arch.bootstrap import optimal_block_length
    except ImportError:
        # ponytail: n ** (1/3) ignores how autocorrelated the series actually is;
        # `pip install arch` for the Politis-White estimate.
        return max(1, round(n_rows ** (1 / 3)))
    # arch returns a DataFrame with one row per series and columns "stationary" and "circular".
    estimate = float(optimal_block_length(values)["circular"].iloc[0])
    return max(1, round(estimate)) if np.isfinite(estimate) else 1


def block_bootstrap(
    returns: pd.Series | pd.DataFrame | np.ndarray,
    block_length: int,
    n_samples: int = 1000,
    seed: int = 0,
) -> np.ndarray:
    """Make lots of fake histories by gluing together random chunks of the real one.

    Why you'd use it: your backtest is ONE path through history. To see how much
    of the result is luck, you want many other paths that "could have happened".
    Resampling rows one at a time (an i.i.d. bootstrap: each row drawn
    independently) would destroy autocorrelation, e.g. losing days that come
    in streaks, or a spread that drifts back over several days. Drawing whole
    contiguous blocks keeps those patterns inside each block.

    This is the **moving block bootstrap**: each block starts at a random row
    and runs for `block_length` rows, never wrapping past the end. Blocks are
    glued together until we have as many rows as the input, and the last block
    is cut short to fit.

    Args:
        returns: something roughly stationary to resample, e.g. PnL per row or
            price changes. A DataFrame is resampled row-wise: every asset gets
            the SAME blocks, so correlations between assets survive.
        block_length: rows per block. 1 = plain i.i.d. bootstrap. Use
            `choose_block_length` if you don't know.
        n_samples: how many fake histories to make.
        seed: random seed, for reproducibility.

    Returns:
        A numpy array. For a Series or 1-D input: shape `(n_samples, n_rows)`,
        one fake history per row. For a DataFrame: shape
        `(n_samples, n_rows, n_assets)`.

    Note: Changing this for your data:
        The **circular** version wraps blocks around the end, so the first and
        last rows get picked as often as the middle ones. To get it, draw
        `starts` from `0..n_rows-1` and take `row_numbers % n_rows`.

    Warning: When it breaks:
        Don't feed it price levels: gluing level chunks creates fake jumps at
        every join. Feed it changes and rebuild prices with a cumulative sum.

    Examples:
        >>> fake_pnl_paths = block_bootstrap(result["pnl"], block_length=10, n_samples=500)
    """
    values = np.asarray(returns, dtype=float)
    n_rows = len(values)
    if n_rows == 0:
        raise ValueError("returns is empty")
    if np.isnan(values).any():
        raise ValueError("returns has NaNs: drop them first (e.g. the first row of .diff())")
    if block_length < 1:
        raise ValueError("block_length must be at least 1")
    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1, got {n_samples}")
    block_length = min(int(block_length), n_rows)
    random_generator = np.random.default_rng(seed)

    # Enough blocks to cover n_rows (the last one may be partly cut off).
    n_blocks = int(np.ceil(n_rows / block_length))
    # Random start row for every block of every sample. The highest start is
    # n_rows - block_length so a block never runs off the end.
    starts = random_generator.integers(0, n_rows - block_length + 1, size=(n_samples, n_blocks))
    # Each block is start, start+1, ..., start+block_length-1. Broadcasting builds all of them at once:
    # shape (n_samples, n_blocks, block_length).
    row_numbers = starts[:, :, None] + np.arange(block_length)
    # Glue the blocks end to end and cut to exactly n_rows rows per sample.
    row_numbers = row_numbers.reshape(n_samples, -1)[:, :n_rows]
    # Fancy indexing: pick those rows. For a DataFrame each picked row brings all its assets with it.
    return values[row_numbers]


def _annualised_sharpe_of_samples(pnl_samples: np.ndarray, periods_per_year: float) -> np.ndarray:
    """Sharpe of every row of a (n_samples, n_rows) array, same convention as performance_metrics."""
    means = pnl_samples.mean(axis=1)
    stds = pnl_samples.std(axis=1, ddof=1)
    # A resample with zero wobble gets Sharpe 0, like performance_metrics.
    safe_stds = np.where(stds > 0, stds, np.inf)
    return means / safe_stds * np.sqrt(periods_per_year)


def bootstrap_sharpe_ci(
    pnl: pd.Series,
    n_samples: int = 1000,
    block_length: int | None = None,
    confidence: float = 0.95,
    seed: int = 0,
    periods_per_year: float = 252,
) -> dict:
    """A confidence interval for the Sharpe ratio: how sure are we it isn't zero?

    Why you'd use it: a Sharpe of 1.2 from 300 days is not the same as 1.2 from
    3000 days. This block-bootstraps the PnL, recomputes Sharpe on every fake
    history, and gives you the range the middle `confidence` share of them falls in.
    If that range includes 0, you can't rule out "no edge at all".

    Args:
        pnl: a Series of PnL per row.
        n_samples: number of bootstrap resamples. 1000 is plenty for a 95% interval.
        block_length: rows per block. `None` = pick with `choose_block_length`.
        confidence: share of resampled Sharpes inside the interval (0.95 = 95%).
        seed: random seed.
        periods_per_year: as in `performance_metrics`.

    Returns:
        A dict: `sharpe` (on the real PnL), `ci_low`, `ci_high`,
        `prob_positive` (share of resampled Sharpes above 0) and
        `block_length` (the one actually used).

    Note: Changing this for your data:
        Swap `_annualised_sharpe_of_samples` for any other statistic (mean PnL,
        drawdown...) to get a confidence interval for that instead.

    Warning: When it breaks:
        The bootstrap can only reshuffle what's in your sample. If the sample
        is one calm year, every resample is a calm year too, and the interval
        will look narrower than reality.

    Examples:
        >>> bootstrap_sharpe_ci(result["pnl"])["ci_low"]
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1, e.g. 0.95")
    with _quiet_log():
        realised = performance_metrics(pnl, periods_per_year)  # also validates pnl
    if block_length is None:
        block_length = choose_block_length(pnl)
    pnl_samples = block_bootstrap(pnl, block_length, n_samples, seed)
    sharpe_samples = _annualised_sharpe_of_samples(pnl_samples, periods_per_year)
    # Percentile interval: for 95%, cut 2.5% off each end of the sorted resampled Sharpes.
    tail = (1 - confidence) / 2
    interval = {
        "sharpe": realised["sharpe"],
        "ci_low": float(np.quantile(sharpe_samples, tail)),
        "ci_high": float(np.quantile(sharpe_samples, 1 - tail)),
        "prob_positive": float(np.mean(sharpe_samples > 0)),
        "block_length": int(block_length),
    }
    logger.info(
        "bootstrap_sharpe_ci: sharpe %.3f, %g%% interval %.3f to %.3f, %d resamples, blocks of %d rows",
        interval["sharpe"], 100 * confidence, interval["ci_low"], interval["ci_high"], n_samples, block_length,
    )
    return interval


def paired_bootstrap(
    pnl_a: pd.Series,
    pnl_b: pd.Series,
    n_samples: int = 1000,
    block_length: int | None = None,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict:
    r"""Does strategy A REALLY beat strategy B, or did it just get luckier?

    Why you'd use it: two parameter sets run on the same days share most of
    their ups and downs (same market). Comparing their two separate confidence
    intervals throws that away and makes almost every difference look
    insignificant. Here we resample the SAME blocks of days for both, so the
    shared ups and downs cancel and only the real difference is left.

    Args:
        pnl_a: PnL per row of strategy A.
        pnl_b: PnL per row of strategy B, same index as `pnl_a`.
        n_samples: number of bootstrap resamples.
        block_length: rows per block. `None` = pick from the difference $A - B$.
        confidence: width of the interval for the difference (0.95 = 95%).
        seed: random seed.

    Returns:
        A dict: `mean_difference` (average PnL per row of A minus B),
        `ci_low` and `ci_high` (interval for that difference),
        `prob_a_beats_b` (share of resamples where A's mean PnL was higher),
        and `block_length`.

    Note: Changing this for your data:
        To compare Sharpe instead of mean PnL, apply
        `_annualised_sharpe_of_samples` to each resampled array and subtract.

    Warning: When it breaks:
        `prob_a_beats_b` is not a p-value. Something like 0.97 or more is
        decent evidence. And if you compared A against 50 other parameter sets,
        one of them beating B at 0.95 is expected by pure chance (see lecture 07).

    Examples:
        >>> paired_bootstrap(result_fast["pnl"], result_slow["pnl"])["prob_a_beats_b"]
    """
    if not isinstance(pnl_a, pd.Series) or not isinstance(pnl_b, pd.Series):
        raise ValueError("pnl_a and pnl_b must be pandas Series, e.g. run_backtest(...)['pnl']")
    if not pnl_a.index.equals(pnl_b.index):
        raise ValueError("pnl_a and pnl_b must have the same index (the same days), or the pairing is meaningless")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1, e.g. 0.95")
    both_pnls = pd.DataFrame({"strategy_a": pnl_a, "strategy_b": pnl_b}, dtype=float)
    if block_length is None:
        block_length = choose_block_length(both_pnls["strategy_a"] - both_pnls["strategy_b"])
    # One call on both columns = the same rows for A and B in every resample (shape: samples, rows, 2).
    resampled_pnls = block_bootstrap(both_pnls, block_length, n_samples, seed)
    # Column 0 is strategy A, column 1 is strategy B (same order as both_pnls).
    mean_differences = resampled_pnls[:, :, 0].mean(axis=1) - resampled_pnls[:, :, 1].mean(axis=1)
    tail = (1 - confidence) / 2
    comparison = {
        "mean_difference": float(both_pnls["strategy_a"].mean() - both_pnls["strategy_b"].mean()),
        "ci_low": float(np.quantile(mean_differences, tail)),
        "ci_high": float(np.quantile(mean_differences, 1 - tail)),
        "prob_a_beats_b": float(np.mean(mean_differences > 0)),
        "block_length": int(block_length),
    }
    logger.info(
        "paired_bootstrap: A minus B = %.6g per row, %g%% interval %.6g to %.6g, A ahead in %.1f%% of resamples",
        comparison["mean_difference"], 100 * confidence, comparison["ci_low"], comparison["ci_high"],
        100 * comparison["prob_a_beats_b"],
    )
    return comparison


def monte_carlo_backtest(
    strategy_fn,
    prices: pd.Series | pd.DataFrame,
    n_paths: int = 200,
    block_length: int | None = None,
    seed: int = 0,
    warmup: int = 50,
    cost_bps: float = 0.0,
    max_position: float | None = None,
    **strategy_params,
) -> pd.DataFrame:
    r"""Rerun your strategy on lots of resampled price histories and collect the metrics.

    Why you'd use it: `bootstrap_sharpe_ci` reshuffles the PnL your strategy
    already made. This goes one step further: it reshuffles the PRICES, lets
    the strategy trade the new path from scratch, and scores it. If your real
    result sits far out in the right tail of these, you probably got a lucky path.

    How a path is made: take the price changes, block
    bootstrap them with the same blocks for every asset (so correlations
    survive), then add them back up from the real first price.

    Args:
        strategy_fn: your strategy, called as `strategy_fn(prices, **strategy_params)`
            and returning positions (NaN-free) with the same shape as `prices`.
        prices: Series or DataFrame of prices, no NaNs.
        n_paths: how many fake price histories to try.
        block_length: rows per block. `None` = median of `choose_block_length`
            over each asset's price changes, worked out ONCE on the real prices.
        seed: random seed.
        warmup: rows at the start of each path that are NOT scored, because the
            strategy's rolling windows are still filling up. Set it to your
            longest window. Scoring the warm-up mixes in rows where the
            strategy can't trade yet.
        cost_bps: passed to `run_backtest`.
        max_position: passed to `run_backtest`.
        **strategy_params: extra keyword arguments for `strategy_fn`, e.g. `window=50`.

    Returns:
        A DataFrame with one row per path and one column per
        `performance_metrics` key (`total_pnl`, `sharpe`, `max_drawdown`, ...).

    Note: Changing this for your data:
        We resample price CHANGES (additive), which works for spreads that go
        negative and matches our PnL in money. For assets whose price ranges
        over a factor of 2 or more, resample log returns instead and rebuild
        with `first_price * np.exp(np.cumsum(...))`.

    Warning: When it breaks:
        Every join between two blocks breaks the link between levels. For a
        pairs trade, the spread between two cointegrated prices therefore
        drifts a bit in the fake paths, more so with short blocks. So for
        mean-reversion strategies this is a pessimistic test: real paths
        revert better than the fake ones.

    Examples:
        >>> paths = monte_carlo_backtest(my_strategy, prices, n_paths=200, warmup=50, window=50)
        >>> paths["sharpe"].describe()
    """
    if not isinstance(prices, (pd.Series, pd.DataFrame)):
        raise ValueError("prices must be a pandas Series or DataFrame")
    if prices.isna().to_numpy().any():
        raise ValueError("prices has NaNs: fill or drop them first (see data.load_price_panel)")
    if not 0 <= warmup < len(prices) - 2:
        raise ValueError(f"warmup={warmup} leaves fewer than 2 rows to score out of {len(prices)}")

    price_table = _as_frame(prices).astype(float)
    # Price changes from one row to the next. The first row has no change, so drop it.
    price_changes = price_table.diff().iloc[1:]
    if block_length is None:
        # One block length for the whole panel, worked out once: the median over assets.
        block_length = int(np.median([choose_block_length(price_changes[asset]) for asset in price_changes]))

    # Shape (n_paths, n_rows - 1, n_assets). Same blocks for every asset.
    resampled_changes = block_bootstrap(price_changes, block_length, n_paths, seed)
    first_prices = price_table.iloc[0].to_numpy()

    path_metrics = []
    for path_number in range(n_paths):
        # Rebuild prices: start from the real first price and add up the resampled changes.
        rebuilt = first_prices + np.cumsum(resampled_changes[path_number], axis=0)
        path_values = np.vstack([first_prices, rebuilt])
        fake_prices = pd.DataFrame(path_values, index=price_table.index, columns=price_table.columns)
        if isinstance(prices, pd.Series):
            fake_prices = fake_prices.iloc[:, 0].rename(prices.name)
        # Trade the fake path from scratch, exactly like the real one.
        # _quiet_log: one log line for the whole run at the end, not two per path.
        with _quiet_log():
            fake_positions = strategy_fn(fake_prices, **strategy_params)
            fake_result = run_backtest(fake_prices, fake_positions, cost_bps, max_position)
            # Score only after the warm-up.
            path_metrics.append(performance_metrics(fake_result["pnl"].iloc[warmup:]))
    all_paths = pd.DataFrame(path_metrics)
    logger.info(
        "monte_carlo_backtest: %d paths, blocks of %d rows -> median sharpe %.3f, %.1f%% of paths made money",
        n_paths, block_length, all_paths["sharpe"].median(), 100 * (all_paths["total_pnl"] > 0).mean(),
    )
    return all_paths
