"""Turning prices into trading signals: z-scores, moving averages, bands, hedge ratios.

A **signal** is a number per timestamp that tells you what to do. For example,
"the spread is 2.3 standard deviations above its average" is a signal to sell.

Every function takes a pandas Series (or DataFrame) of prices and returns a
Series with the same index. Every function only looks backwards in time (rolling
windows look at the current and past rows only), so you never use the future by accident.
"""

from __future__ import annotations

import pandas as pd


def zscore(prices: pd.Series, window: int = 50) -> pd.Series:
    """How far the price is from its recent average, in standard deviations.

    Why you'd use it: it puts any series on the same scale, so "2" always means
    "unusually high" whether the asset trades at $5 or $5000. Most
    mean-reversion rules are just "sell when z > 2, buy when z < -2".

    Args:
        prices: a pandas Series of prices, one per timestamp (e.g. the mid price
            or a spread).
        window: how many past rows to use for the average and standard deviation.
            Bigger = smoother but slower to react.

    Returns:
        A pandas Series of z-scores with the same index as `prices`.
        The first `window - 1` values are NaN because there isn't enough history yet.

    Note: Changing this for your data:
        If you have an order book instead of one price, make a mid first with
        `orderbook.mid_price(book)`. For several assets at once, pass a
        DataFrame. Rolling works column by column.

    Warning: When it breaks:
        On a trending price the z-score stays extreme for a long time, so a
        "sell when z > 2" rule keeps selling into the trend. Check the series
        is mean-reverting first (see `stats_tests`).

    Examples:
        >>> z = zscore(spread, window=50)
    """
    # .rolling(window) looks at the current row and the (window - 1) rows before it.
    # It never looks forward, so there's no look-ahead bias here.
    rolling_mean = prices.rolling(window).mean()
    rolling_std = prices.rolling(window).std()
    # Distance from the average, measured in "typical wiggles" (standard deviations).
    return (prices - rolling_mean) / rolling_std
