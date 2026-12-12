"""Loading data, and making fake data where we already know the answer.

Two halves:

1. **Loaders** read the sample CSVs in `data/sample/` into the shapes the rest
   of the library expects (see "How this library works").
2. **Synthetic generators** make fake prices with a property we planted on
   purpose: a spread that mean-reverts with half-life 20, a pair that's
   cointegrated with hedge ratio 1.5, and so on. You use these to check a
   method actually works before trusting it on real data. If a test can't find
   the cointegration we planted, it won't find it in real data either.

Every generator takes a `seed`. Same seed = same numbers every time, so your
results are reproducible.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Where the sample data lives, worked out relative to this file so it works
# no matter which folder you run your notebook from.
SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def load_order_book(path: str | Path, product: str, sep: str = ";") -> pd.DataFrame:
    """Load one product's order book from a Prosperity-style CSV.

    Why you'd use it: exchange data usually comes as one long file with every
    product mixed together. This pulls out one product and indexes it by time,
    which is the `book` shape the rest of the library uses.

    Args:
        path: path to the CSV file.
        product: which product to keep, e.g. "CROISSANTS".
        sep: the column separator. Prosperity files use ";".

    Returns:
        A DataFrame indexed by `timestamp`, with columns `bid_price_1`,
        `bid_volume_1`, `ask_price_1`, `ask_volume_1`, ... up to however many
        levels the file has. Empty levels are NaN. Volumes are all positive.

    Note: Changing this for your data:
        If your file names the columns differently (say `bid1`, `bidsize1`),
        rename them here with `df.rename(columns={...})` so they match
        `bid_price_1`, `bid_volume_1`. Then nothing else needs to change.

    Warning: When it breaks:
        If the file has several days with timestamps that restart at 0, the
        index will have duplicates. Filter to one day first, or build a
        combined time index like `day * 1_000_000 + timestamp`.

    Examples:
        >>> book = load_order_book(SAMPLE_DIR / "prosperity_basket_day.csv", "CROISSANTS")
    """
    df = pd.read_csv(path, sep=sep)
    # Keep only the rows for the product we asked for.
    df = df[df["product"] == product]
    # Keep only the order book columns (bid_*, ask_*), drop things like profit_and_loss.
    book_cols = [c for c in df.columns if c.startswith(("bid_", "ask_"))]
    return df.set_index("timestamp")[book_cols].astype(float)


def load_price_panel(path: str | Path) -> pd.DataFrame:
    """Load a table of prices: one row per time step, one column per asset.

    Why you'd use it: most daily stat-arb data is just a big grid of prices.
    This reads it and makes sure everything is a float.

    Args:
        path: path to a CSV whose first column is the time index and whose other
            columns are assets.

    Returns:
        A DataFrame of floats, one column per asset.

    Note: Changing this for your data:
        If your file is a whitespace-separated grid with no header (like the
        raw Algothon `prices.txt`), use
        `pd.read_csv(path, sep=r"\\s+", header=None)`. If it's assets-by-days
        instead of days-by-assets, add `.T` to flip it.

    Warning: When it breaks:
        Prices with gaps (NaN) will break most tests and regressions. Decide
        what to do with them up front: forward-fill (`.ffill()`) or drop the asset.

    Examples:
        >>> prices = load_price_panel(SAMPLE_DIR / "algothon_prices.csv")
    """
    return pd.read_csv(path, index_col=0).astype(float)


# ---------------------------------------------------------------------------
# Synthetic generators
# ---------------------------------------------------------------------------


def random_walk(n: int = 1000, start: float = 100.0, vol: float = 1.0, seed: int = 0) -> pd.Series:
    """A random walk: each step is the last price plus random noise.

    Why you'd use it: this is the "no edge" case. A random walk has no average
    it comes back to, so a mean-reversion test *should fail* on it. If your test
    says a random walk is mean-reverting, the test is wrong.

    Args:
        n: number of time steps.
        start: the first price.
        vol: the standard deviation of each step. Bigger = jumpier.
        seed: random seed, for reproducibility.

    Returns:
        A pandas Series of length `n`, indexed 0..n-1.

    Note: Changing this for your data:
        Real prices can't go negative. If that matters, simulate log prices
        and take `np.exp` at the end.

    Warning: When it breaks:
        With a big `vol` and a small `start` this can go negative.

    Examples:
        >>> rw = random_walk(500, seed=1)
    """
    rng = np.random.default_rng(seed)
    # Cumulative sum of random steps = a random walk.
    steps = rng.normal(0.0, vol, size=n)
    steps[0] = 0.0  # so the first value is exactly `start`
    return pd.Series(start + np.cumsum(steps), name="random_walk")


def ou_process(
    n: int = 1000, half_life: float = 20.0, mean: float = 0.0, vol: float = 1.0, seed: int = 0
) -> pd.Series:
    """An Ornstein-Uhlenbeck (OU) process: a series that keeps getting pulled back to its mean.

    Why you'd use it: this is what a good trading spread looks like. We know
    the true half-life, so we can check that our half-life estimate gets it back.

    The half-life is how many steps it takes for a gap from the mean to shrink
    by half. Half-life 20 means if the spread is 10 above the mean today, on
    average it's 5 above in 20 steps.

    Args:
        n: number of time steps.
        half_life: steps to close half the gap to the mean. Smaller = snaps back faster.
        mean: the level the series keeps returning to.
        vol: the standard deviation of the random shock each step.
        seed: random seed.

    Returns:
        A pandas Series of length `n`, starting at `mean`.

    Note: Changing this for your data:
        This is the discrete version, which is the same as an AR(1)
        (autoregressive of order 1: today = phi * yesterday + noise). Use it
        as-is for tick or daily data.

    Warning: When it breaks:
        `half_life` must be > 0. A huge half-life (say 10,000 on 1,000 steps)
        looks just like a random walk, and no test will tell them apart.

    Examples:
        >>> spread = ou_process(2000, half_life=20, seed=1)
    """
    rng = np.random.default_rng(seed)
    # phi is how much of yesterday's gap survives to today.
    # Half-life h means phi**h = 0.5, so phi = 0.5 ** (1 / h).
    phi = 0.5 ** (1.0 / half_life)
    x = np.empty(n)
    x[0] = mean
    shocks = rng.normal(0.0, vol, size=n)
    for t in range(1, n):
        # Keep phi of yesterday's gap from the mean, then add a random shock.
        x[t] = mean + phi * (x[t - 1] - mean) + shocks[t]
    return pd.Series(x, name="ou")


def cointegrated_pair(
    n: int = 1000, hedge_ratio: float = 1.5, half_life: float = 20.0, seed: int = 0
) -> pd.DataFrame:
    """Two prices that wander around but stay tied together. The classic pairs trade.

    Why you'd use it: B is a random walk, and A = hedge_ratio * B + an OU spread.
    So A and B are each non-stationary (they wander), but `A - hedge_ratio * B`
    is stationary (it keeps coming back). That's exactly what **cointegration**
    means. Use this to check that a cointegration test finds the pair and that
    your hedge ratio estimate comes out close to `hedge_ratio`.

    Args:
        n: number of time steps.
        hedge_ratio: the true units of B per unit of A.
        half_life: half-life of the spread between them.
        seed: random seed.

    Returns:
        A DataFrame with columns `A` and `B`, indexed 0..n-1.

    Note: Changing this for your data:
        To fake an ETF against one big holding, set `hedge_ratio` to that
        holding's weight.

    Warning: When it breaks:
        With a long half-life and a short `n` the spread barely reverts in
        the sample, and tests will (correctly) struggle to find it.

    Examples:
        >>> pair = cointegrated_pair(1000, hedge_ratio=1.5, seed=2)
    """
    # Use different seeds for the two pieces so they're independent.
    b = random_walk(n, start=100.0, vol=1.0, seed=seed)
    spread = ou_process(n, half_life=half_life, vol=1.0, seed=seed + 1)
    a = hedge_ratio * b + spread
    return pd.DataFrame({"A": a.to_numpy(), "B": b.to_numpy()})


def etf_basket(
    n: int = 1000,
    weights: dict[str, float] | None = None,
    half_life: float = 10.0,
    mispricing_vol: float = 1.0,
    seed: int = 0,
) -> pd.DataFrame:
    """An ETF (a basket) plus the stocks inside it, where the ETF sometimes drifts away from fair value.

    Why you'd use it: the fair value of an ETF is the weighted sum of its
    components. The ETF's market price wobbles around that fair value, and that
    wobble is what basket arbitrage trades. Here the wobble is an OU process
    with a known half-life, so you can check your strategy finds it.

    Args:
        n: number of time steps.
        weights: units of each component in one ETF, e.g. {"X": 6, "Y": 3, "Z": 1}.
            Defaults to that example.
        half_life: how fast the ETF snaps back to fair value.
        mispricing_vol: how big the ETF's wobbles away from fair value are.
        seed: random seed.

    Returns:
        A DataFrame with one column per component plus an `ETF` column.

    Note: Changing this for your data:
        Real ETFs publish their weights (the "creation basket"). Plug those in
        as `weights` and you can compute fair value the same way.

    Warning: When it breaks:
        Real baskets have fees and creation/redemption costs, so the ETF can sit
        slightly above or below fair value for good. This fake data has a
        mispricing mean of exactly 0.

    Examples:
        >>> df = etf_basket(1000, {"X": 6, "Y": 3, "Z": 1}, seed=3)
    """
    if weights is None:
        weights = {"X": 6.0, "Y": 3.0, "Z": 1.0}
    out = {}
    for i, name in enumerate(weights):
        # Each component is its own random walk, with a different seed.
        out[name] = random_walk(n, start=100.0, vol=1.0, seed=seed + 10 + i).to_numpy()
    df = pd.DataFrame(out)
    # Fair value = sum of (units * price) over the components.
    fair_value = sum(w * df[name] for name, w in weights.items())
    mispricing = ou_process(n, half_life=half_life, vol=mispricing_vol, seed=seed)
    df["ETF"] = fair_value + mispricing.to_numpy()
    return df


def fake_order_book(
    mid: pd.Series, half_spread: float = 1.0, levels: int = 3, tick: float = 1.0, seed: int = 0
) -> pd.DataFrame:
    """Build a fake order book around a mid price.

    Why you'd use it: to test order-book code (mid price, microprice,
    imbalance) when you don't have real book data yet.

    Args:
        mid: a pandas Series of "true" mid prices.
        half_spread: distance from the mid to the best bid and best ask.
        levels: how many price levels on each side.
        tick: price gap between levels.
        seed: random seed for the volumes.

    Returns:
        A `book` DataFrame with the same index as `mid` and columns
        `bid_price_1, bid_volume_1, ..., ask_price_{levels}, ask_volume_{levels}`.

    Note: Changing this for your data:
        Real books snap prices to a tick size. Round with
        `np.round(price / tick) * tick` if you need that.

    Warning: When it breaks:
        Volumes here are random and independent of price, so you won't find any
        real signal in the imbalance of a fake book.

    Examples:
        >>> book = fake_order_book(random_walk(100), levels=3)
    """
    rng = np.random.default_rng(seed)
    cols = {}
    for lvl in range(1, levels + 1):
        # Level 1 is the best price. Each deeper level is one tick further away.
        offset = half_spread + (lvl - 1) * tick
        cols[f"bid_price_{lvl}"] = mid - offset
        cols[f"bid_volume_{lvl}"] = rng.integers(1, 30, size=len(mid)).astype(float)
        cols[f"ask_price_{lvl}"] = mid + offset
        cols[f"ask_volume_{lvl}"] = rng.integers(1, 30, size=len(mid)).astype(float)
    return pd.DataFrame(cols, index=mid.index)
