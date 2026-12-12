"""Turning prices into trading signals: returns, z-scores, moving averages, bands, hedge ratios, spreads.

A **signal** is a number per timestamp that tells you what to do. For example,
"the spread is 2.3 standard deviations above its average" is a signal to sell.

Almost every function takes a pandas Series (or DataFrame) of prices and returns
a Series with the same index (`ols_hedge_ratio` gives back one number). Every
function only looks backwards in time (rolling windows look at the current and
past rows only), so you never use the future by accident. The one exception is
`ols_hedge_ratio`, which fits on whatever rows you give it: give it a training
period only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def zscore(prices: pd.Series, window: int = 50) -> pd.Series:
    r"""How far the price is from its recent average, in standard deviations.

    $$
    z_t = \frac{p_t - \bar{p}_t}{s_t}
    $$

    where $p_t$ is the price, and $\bar{p}_t$ and $s_t$ are the mean and
    standard deviation of the last `window` prices.

    Why you'd use it: it puts any series on the same scale, so "2" always means
    "unusually high" whether the asset trades at 5 dollars or 5000 dollars. Most
    mean-reversion rules are just "sell when $z > 2$, buy when $z < -2$".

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
        "sell when $z > 2$" rule keeps selling into the trend. Check the series
        is mean-reverting first (see `stats_tests`). And if the price doesn't
        move at all for a whole window (common on tick data), the std is 0
        and the z-score is NaN there: $0 / 0$ has no answer. Treat it as "no signal".

    Examples:
        >>> spread_zscore = zscore(spread, window=50)
    """
    _check_pandas(prices)
    _check_window(window)
    # .rolling(window) looks at the current row and the (window - 1) rows before it.
    # It never looks forward, so there's no look-ahead bias here.
    rolling_mean = prices.rolling(window).mean()
    rolling_std = prices.rolling(window).std()
    # Distance from the average, measured in "typical wiggles" (standard deviations).
    return (prices - rolling_mean) / rolling_std


# ---------------------------------------------------------------------------
# Input checks (private: the leading underscore means "not part of the API")
# ---------------------------------------------------------------------------


def _check_window(window: int, minimum: int = 2) -> None:
    """Complain clearly if a window length makes no sense."""
    # A window of 1 has no standard deviation (one number doesn't wobble), so 2 is the floor.
    if not isinstance(window, (int, np.integer)) or isinstance(window, bool) or window < minimum:
        raise ValueError(f"window must be a whole number >= {minimum}, got {window!r}")


def _check_pandas(prices, name: str = "prices") -> None:
    """Complain clearly if we got a numpy array or a list instead of a pandas object.

    The rolling/ewm/shift maths below are pandas methods, so a plain array
    would crash with a confusing AttributeError deep inside.
    """
    if not isinstance(prices, (pd.Series, pd.DataFrame)):
        raise ValueError(
            f"{name} must be a pandas Series or DataFrame, got {type(prices).__name__}. "
            f"Wrap an array first: pd.Series(values)"
        )


def _check_pair(price_a: pd.Series, price_b: pd.Series) -> None:
    """Make sure two price series line up row for row and have no NaNs."""
    if np.ndim(price_a) != 1 or np.ndim(price_b) != 1:
        raise ValueError("price_a and price_b must each be one column (a Series), not a table: pick a column, e.g. prices['A']")
    if len(price_a) != len(price_b):
        raise ValueError(f"price_a and price_b have different lengths ({len(price_a)} vs {len(price_b)})")
    if isinstance(price_a, pd.Series) and isinstance(price_b, pd.Series) and not price_a.index.equals(price_b.index):
        raise ValueError("price_a and price_b have different indexes: line them up first, e.g. with .align(..., join='inner')")
    if np.isnan(np.asarray(price_a, dtype=float)).any() or np.isnan(np.asarray(price_b, dtype=float)).any():
        raise ValueError("prices have NaNs: fill or drop them first (see data.load_price_panel)")


# ---------------------------------------------------------------------------
# Returns
# ---------------------------------------------------------------------------


def simple_returns(prices: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    r"""The percentage change from one row to the next, as a fraction (0.01 = +1%).

    $$
    r_t = \frac{p_t}{p_{t-1}} - 1
    $$

    Why you'd use it: simple returns add up *across assets*. A portfolio that's
    half A and half B returns exactly $0.5\, r_A + 0.5\, r_B$, so use
    simple returns whenever you combine assets into a portfolio.

    Args:
        prices: a Series (one asset) or DataFrame (one column per asset) of prices.

    Returns:
        Same shape and index as `prices`. Row 0 is NaN (no yesterday to compare to).

    Note: Changing this for your data:
        For a spread (which can be negative or cross zero) don't use returns at
        all: use the change `spread.diff()` instead.

    Warning: When it breaks:
        A price of 0 gives an infinite return. Prices that jump between days
        with gaps in between (weekends, missing rows) give one big return for
        the whole gap.

    Examples:
        >>> returns = simple_returns(prices)
    """
    _check_pandas(prices)
    # (price_today - price_yesterday) / price_yesterday
    return prices.pct_change()


def log_returns(prices: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    r"""The change in the log of the price from one row to the next.

    $$
    r_t = \ln\left(\frac{p_t}{p_{t-1}}\right) = \ln p_t - \ln p_{t-1}
    $$

    Why you'd use it: log returns add up *over time*. The log return over a week
    is just the sum of the daily log returns, which makes multi-period maths
    easy. For small moves they're almost the same as simple returns
    ($\ln(1 + r) \approx r$ when $r$ is small).

    Args:
        prices: a Series or DataFrame of prices. Every price must be positive.

    Returns:
        Same shape and index as `prices`. Row 0 is NaN.

    Note: Changing this for your data:
        To combine assets into a portfolio return, use `simple_returns`
        instead: log returns don't add up across assets.

    Warning: When it breaks:
        Raises ValueError on zero or negative prices (the log isn't defined).
        So never take log returns of a spread.

    Examples:
        >>> returns = log_returns(prices)
    """
    _check_pandas(prices)
    if (np.asarray(prices, dtype=float) <= 0).any():
        raise ValueError("log_returns needs positive prices (log of 0 or a negative number isn't defined)")
    # ln(price_today) - ln(price_yesterday), which is the same as ln(price_today / price_yesterday).
    return np.log(prices).diff()


# ---------------------------------------------------------------------------
# Moving averages and bands
# ---------------------------------------------------------------------------


def ema(prices: pd.Series | pd.DataFrame, span: int = 20) -> pd.Series | pd.DataFrame:
    r"""An exponential moving average (EMA): an average where recent prices count more.

    $$
    E_t = \alpha\, p_t + (1 - \alpha)\, E_{t-1}
    $$

    Why you'd use it: it's a smoothed "fair value" that reacts faster than a
    rolling mean. A rolling mean of 50 rows gives the newest price weight $1/50$
    and forgets it completely after 50 rows. An EMA gives the newest price
    weight $\alpha$ (bigger than $1/\text{span}$), and older prices fade out gradually.

    Args:
        prices: a Series or DataFrame of prices.
        span: roughly "how many rows the average covers". Bigger = smoother
            and slower. The weight on the newest price is
            $\alpha = 2 / (\text{span} + 1)$, so span 20 means $\alpha \approx 0.095$.

    Returns:
        Same shape and index as `prices`. No NaNs at the start: row 0 is just
        the first price.

    Note: Changing this for your data:
        If someone gives you an $\alpha$ instead of a span (e.g. $\alpha = 0.15$),
        convert it with $\text{span} = 2 / \alpha - 1$, or call
        `prices.ewm(alpha=0.15, adjust=False).mean()` directly.

    Warning: When it breaks:
        The first few values are dominated by the very first price (that's
        where the recursion starts), so ignore roughly the first `span` rows.

    Examples:
        >>> fair_value = ema(mid, span=20)
    """
    _check_pandas(prices)
    if not isinstance(span, (int, float, np.number)) or span < 1:
        raise ValueError(f"span must be a number >= 1, got {span!r}")
    # adjust=False gives the simple recursion you'd write by hand:
    #   ema_0 = price_0
    #   ema_t = alpha * price_t + (1 - alpha) * ema_(t-1),   alpha = 2 / (span + 1)
    # alpha is the weight on today's price; (1 - alpha) is how much of the old average we keep.
    # It only ever uses today and the past, so no look-ahead.
    return prices.ewm(span=span, adjust=False).mean()


def ema_deviation(prices: pd.Series | pd.DataFrame, span: int = 20) -> pd.Series | pd.DataFrame:
    r"""How far the price is above (+) or below (-) its EMA, in price units: $p_t - E_t$.

    Why you'd use it: for an asset that keeps snapping back to a moving fair
    value, this is the signal. Sell when it's far above the EMA, buy when it's
    far below. This is the classic single-asset mean-reversion signal used on
    the noisy products in IMC Prosperity.

    Args:
        prices: a Series or DataFrame of prices.
        span: the EMA span (see `ema`).

    Returns:
        Same shape and index as `prices`: price minus EMA, $p_t - E_t$.

    Note: Changing this for your data:
        The result is in price units, so a threshold like "sell above +14" only
        makes sense for that one asset. To compare assets, divide by a rolling
        std of the deviation, which turns it into a z-score.

    Warning: When it breaks:
        On a trending asset the price stays above its EMA the whole way up, so
        "sell when it's above" sells into the trend.

    Examples:
        >>> deviation = ema_deviation(mid, span=12)
    """
    return prices - ema(prices, span)


def bollinger_bands(prices: pd.Series, window: int = 50, n_std: float = 2.0) -> pd.DataFrame:
    r"""A rolling mean with bands `n_std` rolling standard deviations above and below it.

    With $\bar{p}_t$ and $s_t$ the rolling mean and std, and $k$ = `n_std`:

    $$
    \text{upper}_t = \bar{p}_t + k\, s_t, \qquad \text{lower}_t = \bar{p}_t - k\, s_t
    $$

    Why you'd use it: it shows "unusually high" and "unusually low" directly
    on the price chart. Price crossing the upper band is *exactly the same* as
    `zscore(prices, window) > n_std`; it's the same maths drawn differently.

    Args:
        prices: a pandas Series of prices or a spread.
        window: how many past rows the mean and std use. Bigger = smoother bands.
        n_std: how many standard deviations wide the bands are. 2 is the habit.

    Returns:
        A DataFrame with the same index as `prices` and columns `middle`,
        `upper`, `lower`. The first `window - 1` rows are NaN.

    Note: Changing this for your data:
        For OU-based bands (a constant mean and long-run std from a model fit,
        instead of rolling ones) see `ou.ou_bands`.

    Warning: When it breaks:
        The std is measured on the same window as the mean, so after a sudden
        jump the bands blow out wide and you stop getting signals right when
        things get interesting. In a trend the price rides the upper band.

    Examples:
        >>> bands = bollinger_bands(spread, window=50, n_std=2.0)
    """
    _check_pandas(prices)
    _check_window(window)
    if n_std <= 0:
        raise ValueError(f"n_std must be positive, got {n_std}")
    # Same rolling mean and std as zscore(): the current row plus the (window - 1) before it.
    middle = prices.rolling(window).mean()
    rolling_std = prices.rolling(window).std()
    return pd.DataFrame(
        {"middle": middle, "upper": middle + n_std * rolling_std, "lower": middle - n_std * rolling_std},
        index=prices.index,
    )


# ---------------------------------------------------------------------------
# Hedge ratios and spreads
# ---------------------------------------------------------------------------


def ols_hedge_ratio(price_a: pd.Series, price_b: pd.Series) -> float:
    r"""How many units of B to short for each unit of A you buy, from a regression of A's price on B's.

    Why you'd use it: if A and B are cointegrated (tied together in the long
    run), $P_A - \beta P_B$ (with $\beta$ = `hedge_ratio`) is a spread that
    keeps coming back to a fixed level. That spread is what you trade.

    We regress *prices*, not returns. Cointegration is about the price
    *levels* staying tied together. A regression on returns gives the ratio
    that matches day-to-day wiggles, which can leave the levels drifting apart.

    Args:
        price_a: a pandas Series of prices for asset A (the one on the left).
        price_b: a pandas Series of prices for asset B, same index as `price_a`.

    Returns:
        The slope $\beta$ of the regression $P_A = c + \beta P_B + \varepsilon$,
        as a float.

    Note: Changing this for your data:
        The answer depends on which asset is on the left. Regressing B on A
        does NOT give $1 / \beta$ unless the fit is perfect. Pick the
        order once and stick to it (people often put the pricier asset first).

    Warning: When it breaks:
        If the two aren't actually cointegrated, you still get a number. It
        just means nothing. Test the spread (Engle-Granger / ADF) before
        trading it. It also uses the whole sample, so fit it on a training
        period only.

    Examples:
        >>> hedge_ratio = ols_hedge_ratio(prices["A"], prices["B"])
        >>> spread = make_spread(prices["A"], prices["B"], hedge_ratio)
    """
    _check_pair(price_a, price_b)
    if len(price_a) < 3:
        raise ValueError(f"need at least 3 rows to fit a hedge ratio, got {len(price_a)}")
    if np.std(np.asarray(price_b, dtype=float)) == 0:
        raise ValueError("price_b is constant, so there's no slope to fit")
    # np.polyfit(x_values, y_values, 1) fits a straight line y = slope * x + intercept
    # by least squares (OLS) and returns [slope, intercept]. Here y = price_a, x = price_b.
    slope, intercept = np.polyfit(np.asarray(price_b, dtype=float), np.asarray(price_a, dtype=float), 1)
    return float(slope)


def rolling_hedge_ratio(price_a: pd.Series, price_b: pd.Series, window: int = 100) -> pd.Series:
    """The OLS hedge ratio refitted every row on the last `window` rows only.

    Why you'd use it: in real data the hedge ratio drifts. Companies change,
    ETF weights get rebalanced, one asset's business grows faster. A single
    ratio fitted on the whole sample also uses the future. A rolling one only
    ever uses data up to the current row, so you could actually have known it
    at the time.

    Args:
        price_a: a pandas Series of prices for asset A (the one on the left).
        price_b: a pandas Series of prices for asset B, same index.
        window: how many past rows each fit uses. Bigger = steadier ratio but
            slower to notice a real change.

    Returns:
        A pandas Series of hedge ratios with the same index as `price_a`. The
        first `window - 1` values are NaN.

    Note: Changing this for your data:
        On the last row this equals `ols_hedge_ratio` on the last `window`
        rows. A spread built with it (`make_spread(price_a, price_b, ratios)`)
        changes its recipe every row, so an OU fit on that spread is only a
        rough guide.

    Warning: When it breaks:
        A short window gives a jumpy ratio that partly chases noise, and a
        jumpy ratio means lots of rebalancing trades (costs). If B barely moves
        inside a window, the variance is near 0 and the ratio blows up.

    Examples:
        >>> ratios = rolling_hedge_ratio(prices["A"], prices["B"], window=100)
    """
    _check_pandas(price_a, "price_a")
    _check_pandas(price_b, "price_b")
    _check_pair(price_a, price_b)
    _check_window(window, minimum=3)
    # The OLS slope (with an intercept) of A on B is  cov(A, B) / var(B).
    # .rolling(window) only looks at the current row and the ones before it,
    # so each ratio only uses the past. No look-ahead.
    rolling_covariance = price_a.rolling(window).cov(price_b)
    rolling_variance = price_b.rolling(window).var()
    hedge_ratios = rolling_covariance / rolling_variance
    return hedge_ratios.rename("hedge_ratio")


def make_spread(price_a: pd.Series, price_b: pd.Series, hedge_ratio: float | pd.Series) -> pd.Series:
    r"""The spread: price of A minus `hedge_ratio` units of B. This is the thing you trade.

    Why you'd use it: holding $+1$ A and $-\beta$ B ($\beta$ = `hedge_ratio`)
    is a position whose value is this spread. If A and B are cointegrated it keeps coming back to a fixed
    level, so you buy it when it's low and sell it when it's high.

    Args:
        price_a: a pandas Series of prices for asset A.
        price_b: a pandas Series of prices for asset B, same index.
        hedge_ratio: a single number (from `ols_hedge_ratio`) or a Series of
            numbers with the same index (from `rolling_hedge_ratio`).

    Returns:
        A pandas Series $P_A - \beta P_B$, same index as
        `price_a`. NaN wherever `hedge_ratio` is NaN.

    Note: Changing this for your data:
        No intercept is subtracted, so the spread's average isn't 0. That's
        fine: the OU fit and z-scores find the mean themselves.

    Warning: When it breaks:
        If `hedge_ratio` was fitted on the same rows you trade, the spread
        looks more mean-reverting than it really is (look-ahead).

    Examples:
        >>> spread = make_spread(prices["A"], prices["B"], 1.5)
    """
    _check_pandas(price_a, "price_a")
    _check_pair(price_a, price_b)
    # A Series of ratios with different timestamps would make pandas glue the two
    # indexes together and fill the gaps with NaN, so catch that here.
    if isinstance(hedge_ratio, pd.Series) and not hedge_ratio.index.equals(price_a.index):
        raise ValueError("hedge_ratio has a different index from the prices: build it from the same prices")
    # Long 1 unit of A, short hedge_ratio units of B. If hedge_ratio is a Series,
    # pandas lines the rows up by index, so each row uses that row's ratio.
    spread = price_a - hedge_ratio * price_b
    return spread.rename("spread")


def basket_spread(prices: pd.DataFrame, weights: dict[str, float], etf_column: str = "ETF") -> pd.Series:
    r"""ETF price minus the fair value of what's inside it (the weighted sum of its components).

    Why you'd use it: an ETF (or a basket like PICNIC_BASKET1 in Prosperity) is
    worth exactly the stuff inside it. When its price drifts above that fair
    value you sell the ETF and buy the components, and the other way round.
    It's the pair spread generalised to $N$ assets: a pair is just a basket with
    one component.

    Args:
        prices: a DataFrame with one column per component plus the ETF column.
        weights: units of each component in one ETF, e.g. {"X": 6, "Y": 3, "Z": 1}.
        etf_column: name of the ETF's column.

    Returns:
        A pandas Series $P_{ETF} - \sum_i w_i P_i$, where $w_i$ is the weight
        of component $i$ and $P_i$ its price. Same index as `prices`.

    Note: Changing this for your data:
        If you don't know the weights, estimate them with a regression of the
        ETF on all the components (the $N$-asset version of `ols_hedge_ratio`).

    Warning: When it breaks:
        Real baskets have fees and creation costs, so the spread can sit away
        from 0 for good, or drift. Check it's stationary before trading it.

    Examples:
        >>> premium = basket_spread(prices, {"X": 6, "Y": 3, "Z": 1})
    """
    if not isinstance(prices, pd.DataFrame):
        raise ValueError("prices must be a DataFrame with one column per component plus the ETF column")
    if not weights:
        raise ValueError('weights is empty: give the units of each component, e.g. {"X": 6, "Y": 3}')
    missing = [name for name in [etf_column, *weights] if name not in prices.columns]
    if missing:
        raise ValueError(f"these columns aren't in prices: {missing}")
    if prices[[etf_column, *weights]].isna().any().any():
        raise ValueError("prices have NaNs: fill or drop them first (see data.load_price_panel)")
    # Fair value = sum over components of (units in one ETF * that component's price).
    fair_value = sum(units * prices[component_name] for component_name, units in weights.items())
    return (prices[etf_column] - fair_value).rename("basket_spread")
