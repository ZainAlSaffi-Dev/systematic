"""Turning positions into profit and loss, and checking how much of it is luck.

A **backtest** replays your strategy on old prices: at every row you say what
you want to hold, and we work out what you would have made or lost. This file
does that in a few lines of pandas (a "vectorised" backtest: no Python loop
over time, just whole-column maths).

The deal with every function here:

- `prices` is a Series (one asset) or a DataFrame (one column per asset).
- `positions` has the same shape and says how many **units** you *want* to
  hold at each row (+10 = long 10, -10 = short 10). It's the output of your
  strategy function.
- PnL (profit and loss) is in money, not percent. We never compound.

The second half is about **luck**. A backtest is one path through history. The
block bootstrap reshuffles that history in chunks to make lots of other
plausible paths, so you can see how wide the range of outcomes really is.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Booking PnL
# ---------------------------------------------------------------------------


def _as_frame(data: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Turn a Series into a one-column DataFrame so the maths below only has one case."""
    if isinstance(data, pd.Series):
        # Same column name for prices and positions, whatever the Series were called,
        # so pandas lines them up when we multiply them.
        return data.to_frame(name="asset")
    return data


def _check_prices_and_positions(prices, positions) -> None:
    """Raise an error early if the inputs can't be backtested."""
    for name, data in (("prices", prices), ("positions", positions)):
        if not isinstance(data, (pd.Series, pd.DataFrame)):
            raise ValueError(f"{name} must be a pandas Series or DataFrame, got {type(data).__name__}")
        if len(data) == 0:
            raise ValueError(f"{name} is empty")
    if type(prices) is not type(positions):
        raise ValueError("prices and positions must both be a Series or both be a DataFrame")
    if not prices.index.equals(positions.index):
        raise ValueError(
            "prices and positions have different indexes (rows): build positions from prices "
            "so they line up, e.g. positions = my_strategy(prices)"
        )
    if isinstance(prices, pd.DataFrame) and list(prices.columns) != list(positions.columns):
        raise ValueError("prices and positions must have the same columns, in the same order")
    if prices.isna().to_numpy().any():
        raise ValueError("prices has NaNs: fill or drop them first (see data.load_price_panel)")
    if positions.isna().to_numpy().any():
        raise ValueError(
            "positions has NaNs (usually the warm-up rows of a rolling window): "
            "decide what they mean, normally flat, with positions.fillna(0)"
        )
    # An infinite price or position would quietly turn into NaN PnL, and pandas' .sum()
    # skips NaNs, so the backtest would just pretend that row never happened.
    if np.isinf(prices.to_numpy(dtype=float)).any() or np.isinf(positions.to_numpy(dtype=float)).any():
        raise ValueError("prices or positions has infinite values: check for a divide by zero upstream")


def run_backtest(
    prices: pd.Series | pd.DataFrame,
    positions: pd.Series | pd.DataFrame,
    cost_bps: float = 0.0,
    max_position: float | None = None,
) -> pd.DataFrame:
    r"""Replay target positions against prices and book the PnL, row by row.

    Why you'd use it: this is the function that tells you whether a strategy
    made money. It's short on purpose so you can check every line of the
    accounting yourself.

    The rules (read these, they're the whole point):

    1. **Decide at $t$, hold from $t$ to $t+1$.** The position your strategy outputs
       on row $t$ is bought at row $t$'s price and held until row $t+1$. So row $t$'s
       target earns the move from $t$ to $t+1$, never the move that already happened.
       In code that's a one-row `shift`.
    2. **Costs are paid on the row you trade**, at that row's price:
       the units traded, times the price, times `cost_bps` divided by 10,000.
       The size of the price is used, so a negative price (a spread) still costs money.
    3. **You start flat** (zero units before the first row), so the first row
       pays to open the first position.
    4. **Nothing is closed at the end.** The last position is marked to market
       (valued at the last price), so its gain or loss is already in `equity`.
       Closing it would cost one more round of costs, which we don't charge.

    Per asset, each row's PnL is the units held from the row before times the
    price change, minus the cost: the value traded on this row times
    `cost_bps` divided by 10,000.

    Args:
        prices: a Series (one asset) or DataFrame (one column per asset) of
            prices with no NaNs.
        positions: target units to hold, same shape, index and columns as
            `prices`. No NaNs: fill warm-up rows with 0 (flat) first.
        cost_bps: cost per trade in basis points of the traded value
            (1 bp = 0.01%). 10 = you lose 0.1% of every dollar you trade.
            Bigger = more realistic for small, illiquid or wide-spread assets.
        max_position: the most units you may hold of any one asset, long or
            short. Targets beyond it are clipped (cut down) to $\pm$ this.
            `None` = no limit.

    Returns:
        A DataFrame with the same index as `prices` and columns:
        `gross_pnl` (PnL before costs), `cost`, `pnl` (`gross_pnl` minus `cost`),
        `equity` (running total of `pnl`, starting from 0) and `turnover`
        (dollar value traded that row). For several assets each column is the
        total across assets. Use `per_asset_pnl` to see each asset on its own.

    Note: Changing this for your data:
        If your limit is in dollars instead of units (like the Algothon's
        10,000 dollars per instrument), turn it into units first:
        `unit_limit = dollar_limit / prices` and clip with
        `positions.clip(-unit_limit, unit_limit)`. If you trade at bid/ask
        instead of the mid, put half the bid-ask spread into `cost_bps`.

    Warning: When it breaks:
        It assumes you can trade any size at row $t$'s price. With big size,
        thin books or tick data, that's optimistic: you move the price. Bump
        `cost_bps` up until a realistic fill model and this one agree.

        Costs are a fraction of the price, so a spread near 0 backtested as
        one asset costs almost nothing to trade, which is wrong: the real
        cost is paid on each leg. Backtest the legs (both prices, both
        positions) whenever `cost_bps` is above 0.

    Examples:
        >>> result = run_backtest(prices, positions, cost_bps=5, max_position=100)
        >>> result["equity"].plot()
    """
    _check_prices_and_positions(prices, positions)
    # "not cost_bps >= 0" also catches NaN (any comparison with NaN is False),
    # which would otherwise make every cost NaN and then silently count as 0.
    if not cost_bps >= 0:
        raise ValueError(f"cost_bps must be 0 or more, got {cost_bps}")
    if max_position is not None and max_position < 0:
        raise ValueError("max_position must be positive (it's used as +/- max_position)")

    # Work with DataFrames only, so one asset and many assets use the same code.
    price_table = _as_frame(prices).astype(float)
    target_units = _as_frame(positions).astype(float)

    # Position limit: cut any target bigger than the limit down to the limit.
    if max_position is not None:
        target_units = target_units.clip(lower=-max_position, upper=max_position)

    # THE ONE-ROW SHIFT. The units we actually hold during the move from row t-1
    # to row t are the units we decided on at row t-1. Row 0 holds nothing (we start flat).
    held_units = target_units.shift(1).fillna(0.0)

    # How much each price moved since the previous row. Row 0 has no previous row, so 0.
    price_change = price_table.diff().fillna(0.0)

    # Gross PnL per asset: units held over the move times the size of the move.
    gross_pnl_per_asset = held_units * price_change

    # At row t we walk in holding `held_units` and trade up (or down) to the new target.
    # So units traded at row t = new target - what we were holding. Row 0 trades from flat.
    units_traded = target_units - held_units
    # Turnover = dollar value traded. You pay cost on this, whether you bought or sold.
    # .abs() on the price too: a spread traded as one "asset" can be negative, and
    # without it a negative price would make the cost negative (you'd be PAID to trade).
    turnover_per_asset = units_traded.abs() * price_table.abs()
    cost_per_asset = turnover_per_asset * cost_bps / 10_000

    # Add the assets up to get the totals for the whole strategy.
    result = pd.DataFrame(index=price_table.index)
    result["gross_pnl"] = gross_pnl_per_asset.sum(axis=1)
    result["cost"] = cost_per_asset.sum(axis=1)
    result["pnl"] = result["gross_pnl"] - result["cost"]
    # Equity = all the PnL so far added up. It starts from 0, not from some cash balance.
    result["equity"] = result["pnl"].cumsum()
    result["turnover"] = turnover_per_asset.sum(axis=1)
    return result


def per_asset_pnl(
    prices: pd.DataFrame,
    positions: pd.DataFrame,
    cost_bps: float = 0.0,
    max_position: float | None = None,
) -> pd.DataFrame:
    """Net PnL (after costs) of each asset on its own, one column per asset.

    Why you'd use it: the total can hide that one leg makes all the money and
    the other just bleeds costs. The columns add up exactly to
    `run_backtest(...)["pnl"]`.

    Args:
        prices: DataFrame of prices, one column per asset.
        positions: DataFrame of target units, same shape as `prices`.
        cost_bps: cost per trade in basis points, as in `run_backtest`.
        max_position: per-asset unit limit, as in `run_backtest`.

    Returns:
        A DataFrame with the same index and columns as `prices`, holding each
        asset's PnL per row. `.sum()` gives each asset's total.

    Note: Changing this for your data:
        Want gross instead of net? Swap `"pnl"` for `"gross_pnl"` below.

    Warning: When it breaks:
        Per-asset PnL of a hedged pair is mostly noise: each leg alone is a
        big directional bet that the other leg cancels. Look at the sum first.

    Examples:
        >>> per_asset_pnl(prices, positions, cost_bps=5).sum()
    """
    if not isinstance(prices, pd.DataFrame):
        raise ValueError("per_asset_pnl needs DataFrames (one column per asset). For one asset just use run_backtest")
    _check_prices_and_positions(prices, positions)
    # Each asset's PnL doesn't depend on the others, so just backtest each column on its own.
    return pd.DataFrame(
        {asset: run_backtest(prices[asset], positions[asset], cost_bps, max_position)["pnl"] for asset in prices}
    )


def performance_metrics(pnl: pd.Series, periods_per_year: float = 252) -> dict:
    r"""The handful of numbers everyone asks about: total, Sharpe, drawdown, hit rate.

    Why you'd use it: two strategies with the same total PnL can be very
    different to live with. These numbers say how bumpy the ride was.

    What each one means:

    - `total_pnl`: all the money made, added up.
    - `mean_pnl`: average PnL per row (per day for daily data).
    - `std_pnl`: standard deviation of PnL per row, i.e. how much a typical
      row's PnL wobbles around the average.
    - `sharpe`: annualised Sharpe ratio: `mean_pnl` divided by `std_pnl`, times the
      square root of `periods_per_year`. The per-row ratio is "average gain per
      unit of wobble". We multiply by the square root of the rows in a year
      because over a year of independent rows the mean adds up once per row
      but the std only grows like the square root of the number of rows. Above
      about 1 is decent, above 2 is suspiciously good for daily data.
    - `max_drawdown`: the biggest drop in equity from its highest point so far,
      in money (a positive number). Equity starts at 0, so losing on day one
      counts as a drawdown too.
    - `hit_rate`: of the rows where PnL wasn't exactly zero, the fraction that
      made money. Flat rows are left out so sitting in cash doesn't drag it down.
    - `n_periods`: how many rows went into all of this.

    Args:
        pnl: a Series of PnL per row (e.g. `run_backtest(...)["pnl"]`). Not
            cumulative: one row's profit, not the running total.
        periods_per_year: rows in a year. 252 for daily trading days, 52 for
            weekly, 12 for monthly. Only affects `sharpe`.

    Returns:
        A dict with keys `total_pnl`, `mean_pnl`, `std_pnl`, `sharpe`,
        `max_drawdown`, `hit_rate`, `n_periods`. `sharpe` is 0.0 when PnL
        never changes (`std_pnl` is 0), e.g. a strategy that never trades.

    Note: Changing this for your data:
        For tick data there's no natural "year". Set `periods_per_year` to the
        ticks in one day to get a daily Sharpe, and say so when you report it.

    Warning: When it breaks:
        Sharpe assumes rows are roughly independent. If PnL is strongly
        autocorrelated (today's PnL predicts tomorrow's), the square-root scaling
        overstates it. Use `bootstrap_sharpe_ci` to see the real uncertainty.

    Examples:
        >>> performance_metrics(run_backtest(prices, positions)["pnl"])["sharpe"]
    """
    pnl = pd.Series(pnl, dtype=float)
    if len(pnl) < 2:
        raise ValueError("pnl needs at least 2 rows to compute a standard deviation")
    if pnl.isna().any():
        raise ValueError("pnl has NaNs: drop the warm-up rows or fill them with 0 first")
    if np.isinf(pnl).any():
        raise ValueError("pnl has infinite values: check the prices and positions that made it")

    mean_pnl = pnl.mean()
    # ddof=1 ("sample" standard deviation, divide by n - 1): the pandas default.
    std_pnl = pnl.std(ddof=1)
    sharpe = mean_pnl / std_pnl * np.sqrt(periods_per_year) if std_pnl > 0 else 0.0

    equity = pnl.cumsum()
    # The highest equity reached so far. We clip at 0 because equity starts at 0
    # before the first row, so 0 is always a peak we could fall from.
    running_peak = equity.cummax().clip(lower=0.0)
    max_drawdown = (running_peak - equity).max()

    traded_rows = pnl[pnl != 0]
    hit_rate = (traded_rows > 0).mean() if len(traded_rows) > 0 else 0.0

    return {
        "total_pnl": float(pnl.sum()),
        "mean_pnl": float(mean_pnl),
        "std_pnl": float(std_pnl),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_drawdown),
        "hit_rate": float(hit_rate),
        "n_periods": len(pnl),
    }


def perfect_foresight_positions(
    prices: pd.Series | pd.DataFrame, max_position: float
) -> pd.Series | pd.DataFrame:
    """The cheating ceiling: full size in the direction of the NEXT move. NOT a strategy.

    Why you'd use it: it tells you the most PnL anyone could have made with
    your position limit on these prices. Your strategy's total divided by this
    one's is a "capture ratio": how much of the available move you caught.
    Treat it as a scale, not a target. Real strategies capture a percent or
    two, because nobody knows the future.

    Args:
        prices: Series or DataFrame of prices.
        max_position: units held, long or short, in every asset at every row.

    Returns:
        Positions with the same shape as `prices`: `+max_position` if the next
        price is higher, `-max_position` if lower, 0 if unchanged. The last row
        is 0 because there is no next price.

    Note: Changing this for your data:
        To include costs in the ceiling, run it through `run_backtest` with
        your `cost_bps`. It trades a lot, so costs bite it hard.

    Warning: When it breaks:
        This uses `shift(-1)`, i.e. the FUTURE. That is the whole point here and
        the reason it must never be used as a strategy or a feature.

    Examples:
        >>> ceiling = run_backtest(prices, perfect_foresight_positions(prices, 100))["pnl"].sum()
    """
    if not isinstance(prices, (pd.Series, pd.DataFrame)):
        raise ValueError(f"prices must be a pandas Series or DataFrame, got {type(prices).__name__}")
    if not max_position > 0:
        raise ValueError(f"max_position must be positive, got {max_position}")
    # LOOK-AHEAD ON PURPOSE. shift(-1) pulls the NEXT row's price up to this row.
    # Never copy this line into a strategy: it's only here to measure the ceiling.
    next_move = prices.shift(-1) - prices
    # np.sign gives +1, -1 or 0. The last row's next_move is NaN (no future), so make it flat.
    return (np.sign(next_move) * max_position).fillna(0.0)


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
    realised = performance_metrics(pnl, periods_per_year)  # also validates pnl
    if block_length is None:
        block_length = choose_block_length(pnl)
    pnl_samples = block_bootstrap(pnl, block_length, n_samples, seed)
    sharpe_samples = _annualised_sharpe_of_samples(pnl_samples, periods_per_year)
    # Percentile interval: for 95%, cut 2.5% off each end of the sorted resampled Sharpes.
    tail = (1 - confidence) / 2
    return {
        "sharpe": realised["sharpe"],
        "ci_low": float(np.quantile(sharpe_samples, tail)),
        "ci_high": float(np.quantile(sharpe_samples, 1 - tail)),
        "prob_positive": float(np.mean(sharpe_samples > 0)),
        "block_length": int(block_length),
    }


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
    return {
        "mean_difference": float(both_pnls["strategy_a"].mean() - both_pnls["strategy_b"].mean()),
        "ci_low": float(np.quantile(mean_differences, tail)),
        "ci_high": float(np.quantile(mean_differences, 1 - tail)),
        "prob_a_beats_b": float(np.mean(mean_differences > 0)),
        "block_length": int(block_length),
    }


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
        fake_positions = strategy_fn(fake_prices, **strategy_params)
        fake_result = run_backtest(fake_prices, fake_positions, cost_bps, max_position)
        # Score only after the warm-up.
        path_metrics.append(performance_metrics(fake_result["pnl"].iloc[warmup:]))
    return pd.DataFrame(path_metrics)
