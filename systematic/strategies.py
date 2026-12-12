r"""Ready-made strategies: prices in, target positions out.

Every strategy in this file has the same shape:

    positions = some_strategy(prices, ...parameters...)

`positions` has the same index (and, for a DataFrame, the same columns) as
`prices`, and says how many **units** of each asset you want to hold at each
row (+10 = long 10, -10 = short 10). That's exactly what
`backtest.run_backtest(prices, positions)` wants, so every strategy here plugs
straight into the backtester and into `validation.walk_forward_backtest`.

Row $t$ of `positions` only uses prices from rows $0, \dots, t$. The backtester then
shifts it by one row, so you always trade *after* you see the signal.

What's in here:

1. `band_state_machine`: the enter / hold / exit logic every mean-reversion
   strategy below shares.
2. Pairs: `pairs_bollinger` (rolling bands) and `pairs_ou` (constant bands
   from an OU fit).
3. One asset: `zscore_reversion` and `ema_reversion`.
4. Baskets / ETFs: `basket_arbitrage` and `creation_redemption_arbitrage`.
5. Market making: `inventory_skewed_quotes` and `simulate_market_making`.
   Market making doesn't fit the "positions" mould (you post prices and wait
   to get filled), so it has its own small simulator.

The function bodies are the point. They're short on purpose so you can copy
them into your own code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from systematic import orderbook, ou, signals

# ---------------------------------------------------------------------------
# Input checks (private: the leading underscore means "not part of the API")
# ---------------------------------------------------------------------------


def _is_number(value) -> bool:
    """True for a plain, finite number like 2 or 0.5. False for a string, None, NaN or infinity."""
    is_numeric = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
    return is_numeric and bool(np.isfinite(value))


def _check_price_columns(prices, columns: list[str]) -> None:
    """Make sure `prices` is a DataFrame that has every column we need, as numbers, with no NaNs in them."""
    if not isinstance(prices, pd.DataFrame):
        raise ValueError(f"prices must be a pandas DataFrame with one column per asset, got {type(prices).__name__}")
    missing = [name for name in columns if name not in prices.columns]
    if missing:
        raise ValueError(f"these columns aren't in prices: {missing}. The columns you have are {list(prices.columns)[:10]}...")
    not_numbers = [name for name in columns if not pd.api.types.is_numeric_dtype(prices[name])]
    if not_numbers:
        raise ValueError(f"these columns aren't numbers: {not_numbers}. Convert them with pd.to_numeric first")
    if len(prices) < 2:
        raise ValueError(f"prices needs at least 2 rows, got {len(prices)}")
    if prices[columns].isna().to_numpy().any():
        raise ValueError("prices has NaNs: fill or drop them first (see data.load_price_panel)")


def _check_entry_exit(entry: float, exit_level: float, entry_name: str, exit_name: str) -> None:
    """Entry has to be further out than exit, or you'd close a trade the moment you open it."""
    if not _is_number(entry) or not _is_number(exit_level) or exit_level < 0 or entry <= exit_level:
        raise ValueError(
            f"need {entry_name} > {exit_name} >= 0, got {entry_name}={entry!r}, {exit_name}={exit_level!r}. "
            f"You open a trade at {entry_name} and close it once you're back inside {exit_name}."
        )


def _check_window(window) -> None:
    if not isinstance(window, (int, np.integer)) or window < 2:
        raise ValueError(f"window must be a whole number >= 2, got {window!r}")


def _check_units(units: float) -> None:
    if not _is_number(units) or units <= 0:
        raise ValueError(f"units must be a positive number (the size of one trade), got {units!r}")


def _check_weights(weights, etf_column: str) -> None:
    """The basket recipe must be a non-empty dict of {component column: number of units in one ETF}."""
    if not isinstance(weights, dict) or not weights:
        raise ValueError('weights must be a non-empty dict like {"CROISSANTS": 6, "JAMS": 3} (use .to_dict() on a Series)')
    if etf_column in weights:
        raise ValueError(f"{etf_column!r} is the ETF column, it can't also be one of its own components")
    bad_weights = {name: weight for name, weight in weights.items() if not _is_number(weight)}
    if bad_weights:
        raise ValueError(f"every weight must be a plain number (units of that component in one ETF), got {bad_weights}")


# ---------------------------------------------------------------------------
# 1. The shared enter / hold / exit logic
# ---------------------------------------------------------------------------


def band_state_machine(score: pd.Series, entry: float = 2.0, exit: float = 0.5) -> pd.Series:
    r"""Turn a score (like a z-score) into +1 / 0 / -1: long, flat or short the thing you're scoring.

    Why you'd use it: every mean-reversion rule is the same three lines:
    sell when the score is too high, buy when it's too low, close when it's
    back near the middle. The catch is the bit in between: when the score is
    between `exit` and `entry` you **keep whatever you had**. That memory is
    why it's called a **state machine**: the answer at row $t$ depends on the
    score AND on the state you were in at row $t-1$.

    The rules, with `state` = what you hold (+1 long, -1 short, 0 flat), $s$ =
    `score`, $e$ = `entry` and $x$ = `exit`:

    - flat and $s > e$: go short ($-1$). It's too high, bet it comes down.
    - flat and $s < -e$: go long ($+1$). It's too low, bet it comes up.
    - short and $s \le x$: close (0). It came back down, take the profit.
    - long and $s \ge -x$: close (0).
    - short and $s < -e$: flip straight to long (it overshot all the way).
    - long and $s > e$: flip straight to short.
    - anything else: keep the state you had.

    Args:
        score: a pandas Series (a list or numpy array works too), e.g. a
            z-score of a spread. NaN (warm-up rows)
            means "no information": you keep the state you had, which is
            flat at the start.
        entry: how far out the score has to be to open a trade. Bigger = fewer,
            bigger-edge trades.
        exit: how close to 0 it has to come back to close. 0 = close only
            when it crosses the middle. Must be smaller than `entry`.

    Returns:
        A pandas Series of -1.0, 0.0 or +1.0 with the same index as `score`.
        Multiply it by your trade size to get positions.

    Note: Changing this for your data:
        The bands are in whatever units `score` is in. For a z-score they're
        standard deviations; for a raw premium (see
        `creation_redemption_arbitrage`) they're price units.

    Warning: When it breaks:
        If the score drifts away for good (the relationship broke), you stay
        in a losing trade forever: there's no stop-loss in here. Add one if
        you trade this for real (e.g. close if the score goes past 4).

    Examples:
        >>> state = band_state_machine(signals.zscore(spread, 50), entry=2.0, exit=0.5)
    """
    _check_entry_exit(entry, exit, "entry", "exit")
    if isinstance(score, pd.DataFrame):
        raise ValueError("score must be one column (a Series), not a table: pick a column, e.g. zscores['spread']")
    if not isinstance(score, pd.Series):
        # A list or numpy array is fine too: wrap it so the answer has an index (0, 1, 2, ...).
        score = pd.Series(np.asarray(score, dtype=float))
    score_values = score.to_numpy(dtype=float)
    states = np.zeros(len(score_values))
    state = 0.0  # we start flat
    # A plain loop over time, one row at a time. It's slower than pandas tricks,
    # but each row only ever sees the current score and the previous state,
    # so you can see with your own eyes that nothing from the future gets in.
    for step, current_score in enumerate(score_values):
        if np.isnan(current_score):
            pass  # no score yet (warm-up) or a gap: keep the state we had
        elif state == 0.0:
            if current_score > entry:
                state = -1.0  # too high: short it
            elif current_score < -entry:
                state = 1.0  # too low: buy it
        elif state == -1.0:
            if current_score < -entry:
                state = 1.0  # overshot from too high to too low in one go: flip
            elif current_score <= exit:
                state = 0.0  # came back down: close the short
        elif state == 1.0:
            if current_score > entry:
                state = -1.0  # overshot the other way: flip
            elif current_score >= -exit:
                state = 0.0  # came back up: close the long
        states[step] = state
    return pd.Series(states, index=score.index, name="state")


# ---------------------------------------------------------------------------
# 2. Pairs
# ---------------------------------------------------------------------------


def pairs_bollinger(
    prices: pd.DataFrame,
    asset_a: str,
    asset_b: str,
    hedge_ratio: float | pd.Series | None = None,
    window: int = 50,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    units: float = 1.0,
) -> pd.DataFrame:
    r"""The classic pairs trade: trade the spread $A - \beta B$ when it leaves its Bollinger bands.

    Here $\beta$ is `hedge_ratio`, the units of B per unit of A.

    Why you'd use it: if A and B are cointegrated, the spread keeps coming
    back to its average. So when it's unusually high (z-score above `entry_z`)
    you short the spread: sell A, buy $\beta$ units of B. When it's
    unusually low you do the opposite. You close once it's back within
    `exit_z` of its rolling average. The z-score crossing `entry_z` is exactly
    the spread crossing a Bollinger band (`signals.bollinger_bands`).

    Args:
        prices: DataFrame with one column per asset (it can have other columns
            too; they get a position of 0).
        asset_a: column name of A (the one you hold 1 unit of per spread).
        asset_b: column name of B (the one you hold $-\beta$ units of).
        hedge_ratio: units of B per unit of A. Fit it on a TRAINING period with
            `signals.ols_hedge_ratio(train["A"], train["B"])` and pass it in.
            You can also pass a Series from `signals.rolling_hedge_ratio`
            (no look-ahead, but the B leg gets rebalanced every row).
            **`None` = LOOK-AHEAD**: it fits the ratio on all of `prices`,
            including the future rows you're pretending not to know yet.
            Only use it to see how much that bias flatters a backtest.
        window: rows in the rolling mean and std of the spread. Bigger =
            steadier bands, slower to react. Roughly a few half-lives.
        entry_z: open a trade when $|z|$ goes above this. Bigger = fewer trades.
        exit_z: close when $|z|$ comes back inside this. Must be smaller than `entry_z`.
        units: how many units of A one "spread" is. B gets $\beta \times$ `units`.

    Returns:
        A DataFrame of target positions, same index and columns as `prices`.
        Column `asset_a` holds +`units` / 0 / -`units`, column `asset_b` holds the
        opposite sign times $\beta$, every other column is 0. Flat during
        the first `window - 1` rows (no z-score yet).

    Note: Changing this for your data:
        On real data, prices of different sizes make the units lopsided
        (1 unit of a 300-dollar stock vs 1 unit of a 15-dollar one). That's fine: the
        hedge ratio already sorts out how many of B you need per A. Scale
        `units` so one spread is a sensible amount of money.

    Warning: When it breaks:
        If the pair stops being cointegrated (a merger, a new product...), the
        spread wanders off and this keeps holding a losing trade. And with
        `hedge_ratio=None` the backtest looks better than reality, because the
        ratio was chosen knowing the whole future.

    Examples:
        >>> train, test = validation.train_test_split_time(prices, 0.7)
        >>> hedge_ratio = signals.ols_hedge_ratio(train["A"], train["B"])
        >>> positions = pairs_bollinger(test, "A", "B", hedge_ratio, window=50)
        >>> backtest.run_backtest(test, positions, cost_bps=1)
    """
    _check_price_columns(prices, [asset_a, asset_b])
    if asset_a == asset_b:
        raise ValueError("asset_a and asset_b are the same column: a pair needs two different assets")
    _check_window(window)
    _check_entry_exit(entry_z, exit_z, "entry_z", "exit_z")
    _check_units(units)

    if hedge_ratio is None:
        # LOOK-AHEAD: this fits the hedge ratio on every row of `prices`,
        # including rows that are "in the future" for most of the trades below.
        # The ratio that makes the spread look most stationary over the whole
        # sample makes the backtest look too good. The fix: fit on a training
        # period and pass the number in (see the example in the docstring).
        hedge_ratio = signals.ols_hedge_ratio(prices[asset_a], prices[asset_b])
    elif not isinstance(hedge_ratio, (pd.Series, np.ndarray)) and not _is_number(hedge_ratio):
        raise ValueError(f"hedge_ratio must be a number, a Series (rolling ratio) or None, got {hedge_ratio!r}")

    # Lesson from the old IMC code: it built the spread as A + |c_a / c_b| * B, where
    # c_a and c_b are the two numbers in the cointegration vector (the mix of A and B
    # that's stationary). That vector actually said A - 1.687 * B. Wrong ratio AND wrong
    # sign, so the "spread" was basically A + B, which never mean-reverts. Always
    # check the sign: for two assets that go up together, the hedge ratio is
    # positive, so you're long one leg and short the other.
    spread = signals.make_spread(prices[asset_a], prices[asset_b], hedge_ratio)

    # z = (spread - rolling mean) / rolling std. This is the Bollinger band in
    # z-score units: z > 2 is the same as "spread above the upper band".
    spread_zscore = signals.zscore(spread, window)

    # +1 = long the spread (long A, short B), -1 = short the spread, 0 = flat.
    spread_units = band_state_machine(spread_zscore, entry_z, exit_z) * units

    # Everything else stays at 0. Only A and B get positions.
    positions = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    positions[asset_a] = spread_units
    # One unit of spread = +1 A and -hedge_ratio B. fillna(0) covers a rolling
    # hedge ratio that's still NaN in its warm-up rows.
    positions[asset_b] = (-hedge_ratio * spread_units).fillna(0.0)
    return positions


def pairs_ou(
    prices: pd.DataFrame,
    asset_a: str,
    asset_b: str,
    hedge_ratio: float,
    ou_fit: dict,
    entry_std: float = 2.0,
    exit_std: float = 0.0,
    units: float = 1.0,
) -> pd.DataFrame:
    r"""The pairs trade with constant bands from an OU fit, instead of rolling Bollinger bands.

    Why you'd use it: rolling bands move around, and after a big jump they
    blow out wide right when you want a signal. If you believe the spread is
    an Ornstein-Uhlenbeck process (it keeps getting pulled back to one fixed
    mean), the model gives you that mean $\mu$ and its long-run (equilibrium)
    std $\sigma_{eq}$. Those are constant, so the bands $\mu \pm k\,\sigma_{eq}$
    are too ($k$ = `entry_std` to open, `exit_std` to close).

    Args:
        prices: DataFrame with one column per asset.
        asset_a: column name of A.
        asset_b: column name of B.
        hedge_ratio: units of B per unit of A, ONE number fitted on a training
            period (the OU fit only makes sense for the spread it was fitted on,
            so a rolling ratio isn't allowed here).
        ou_fit: the dict from `ou.fit_ou(train_spread)`, fitted on the same
            training period, where `train_spread` is the training-period spread
            $A - \beta B$ ($\beta$ = `hedge_ratio`).
        entry_std: open a trade this many long-run stds from the OU mean.
        exit_std: close this many stds from the mean. 0 = close when the spread
            crosses the mean.
        units: how many units of A one "spread" is.

    Returns:
        A DataFrame of target positions, same index and columns as `prices`,
        nonzero only in `asset_a` and `asset_b`. No warm-up: the bands exist
        from row 0.

    Note: Changing this for your data:
        Refit `ou_fit` (and the hedge ratio) every so often on the most recent
        training window. `validation.walk_forward_backtest` does that for you
        if your strategy function refits inside.

    Warning: When it breaks:
        If the spread's mean shifts after the fit, the z-score stays stuck on
        one side and you hold a losing trade with no way out. Rolling bands
        would follow the new mean; these won't.

    Examples:
        >>> train_spread = signals.make_spread(train["A"], train["B"], hedge_ratio)
        >>> fit = ou.fit_ou(train_spread)
        >>> positions = pairs_ou(test, "A", "B", hedge_ratio, fit, entry_std=2.0)
    """
    _check_price_columns(prices, [asset_a, asset_b])
    if asset_a == asset_b:
        raise ValueError("asset_a and asset_b are the same column: a pair needs two different assets")
    _check_entry_exit(entry_std, exit_std, "entry_std", "exit_std")
    _check_units(units)
    if not isinstance(ou_fit, dict) or "mean" not in ou_fit or "equilibrium_std" not in ou_fit:
        raise ValueError("ou_fit must be the dict from ou.fit_ou(train_spread)")
    if not _is_number(hedge_ratio):
        raise ValueError(
            "hedge_ratio must be one number fitted on a training period (not a Series, None or NaN), "
            f"got a {type(hedge_ratio).__name__}"
        )

    spread = signals.make_spread(prices[asset_a], prices[asset_b], hedge_ratio)
    # z = (spread - OU mean) / OU long-run std. Both are fixed numbers from the
    # training fit, so this only uses the current row of the spread.
    spread_zscore = ou.ou_zscore(spread, ou_fit)
    spread_units = band_state_machine(spread_zscore, entry_std, exit_std) * units

    positions = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    positions[asset_a] = spread_units
    positions[asset_b] = -hedge_ratio * spread_units
    return positions


# ---------------------------------------------------------------------------
# 3. One asset at a time
# ---------------------------------------------------------------------------


def zscore_reversion(
    prices: pd.Series | pd.DataFrame,
    window: int = 50,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    units: float = 1.0,
) -> pd.Series | pd.DataFrame:
    r"""Single-asset mean reversion: sell when the price is far above its rolling average, buy when far below.

    Why you'd use it: some prices (a pegged product, a spread you built
    yourself, a very noisy product with a stable fair value) bounce around a
    level. This is the simplest rule for that, and the baseline every fancier
    strategy should beat.

    Args:
        prices: a Series (one asset) or a DataFrame (each column is traded on
            its own, completely independently).
        window: rows in the rolling mean and std. Bigger = slower.
        entry_z: open when $|z|$ goes above this.
        exit_z: close when $|z|$ comes back inside this. Must be smaller than `entry_z`.
        units: position size when in a trade.

    Returns:
        Same shape, index (and columns) as `prices`: +units, 0 or -units.
        Flat for the first `window - 1` rows.

    Note: Changing this for your data:
        This is the same maths as `pairs_bollinger`, just on a price instead
        of a spread. If your "price" is a spread you built, this IS the pairs
        trade (but you'd then have to split the position into the two legs yourself).

    Warning: When it breaks:
        Most single prices are close to random walks, so on real stocks this
        usually loses, especially after costs. On a trending asset it keeps
        selling into the trend.

    Examples:
        >>> positions = zscore_reversion(mid, window=50, entry_z=2.0)
    """
    _check_window(window)
    _check_entry_exit(entry_z, exit_z, "entry_z", "exit_z")
    _check_units(units)
    if not isinstance(prices, (pd.Series, pd.DataFrame)):
        raise ValueError(f"prices must be a pandas Series or DataFrame, got {type(prices).__name__}")
    price_table = prices.to_frame() if isinstance(prices, pd.Series) else prices
    not_numbers = [name for name in price_table.columns if not pd.api.types.is_numeric_dtype(price_table[name])]
    if not_numbers:
        raise ValueError(f"these columns aren't numbers: {not_numbers}. Drop them or convert with pd.to_numeric")
    if prices.isna().to_numpy().any():
        raise ValueError("prices has NaNs: fill or drop them first (see data.load_price_panel)")

    if isinstance(prices, pd.Series):
        return band_state_machine(signals.zscore(prices, window), entry_z, exit_z).rename(prices.name) * units
    # Several assets: run the one-asset rule on each column separately.
    return pd.DataFrame(
        {asset: band_state_machine(signals.zscore(prices[asset], window), entry_z, exit_z) * units for asset in prices},
        index=prices.index,
    )


def ema_reversion(
    prices: pd.Series,
    span: int = 20,
    threshold: float = 1.0,
    units: float = 1.0,
    max_multiple: float = 3.0,
) -> pd.Series:
    r"""Mean reversion around an EMA, with a position that grows the further the price strays.

    Why you'd use it: this is the IMC Prosperity rule for noisy products like
    SQUID_INK and VOLCANIC_ROCK: sell when the price is more than `threshold`
    above its EMA (exponential moving average), buy when it's more than
    `threshold` below.

    The original went to its FULL position limit on every crossing. That has
    two problems. (1) A tiny crossing (14.01 above with threshold 14) gets the
    same bet as a huge one (40 above), even though the huge one has much more
    room to come back. (2) Once you're at the limit you can't add when it gets
    even cheaper. So here the size is proportional to the deviation:
    `units` at the threshold, twice `units` at twice the threshold, and so on,
    capped at `max_multiple` times `units` so a runaway trend can't blow you up.
    With deviation $d_t = p_t - E_t$ (price minus EMA), threshold $T$, `units`
    $u$ and `max_multiple` $M$:

    $$
    \text{position}_t = -u \cdot \mathrm{clip}\left(\frac{d_t}{T}, -M, M\right)
    \quad \text{if } |d_t| > T, \text{ else } 0
    $$

    Args:
        prices: a pandas Series of prices (e.g. the mid price).
        span: EMA span (see `signals.ema`). Bigger = smoother fair value.
            $\alpha = 2 / (\text{span} + 1)$, where $\alpha$ is the weight the EMA gives
            the newest price (the rest goes to the old EMA). The IMC code used
            $\alpha = 0.15$, so span $\approx 12$.
        threshold: how far from the EMA (in PRICE units) before you trade.
            It's specific to each asset: the IMC value was 14 for SQUID_INK.
            Bigger = fewer trades.
        units: position size when the deviation is exactly `threshold`.
        max_multiple: the cap $M$. The position never goes past
            $M u$ either way.

    Returns:
        A pandas Series of target positions, same index as `prices`.
        Flat whenever the price is within `threshold` of its EMA.

    Note: Changing this for your data:
        To use a threshold in standard deviations instead of price units
        (so the same number works for every asset), divide the deviation by
        a rolling std first, which is just `zscore_reversion` with an EMA.

    Warning: When it breaks:
        On a trend the price sits above the EMA the whole way up, and this
        shorts more and more of it (up to the cap). It also trades every time
        the price crosses the band, so check it with costs.

    Examples:
        >>> positions = ema_reversion(squid_mid, span=12, threshold=14, units=10)
    """
    if not isinstance(prices, pd.Series):
        raise ValueError("prices must be one pandas Series (one asset)")
    if prices.isna().any():
        raise ValueError("prices has NaNs: fill or drop them first (e.g. prices.ffill())")
    if not _is_number(threshold) or threshold <= 0:
        raise ValueError(f"threshold must be positive (it's in price units), got {threshold!r}")
    if not _is_number(max_multiple) or max_multiple < 1:
        raise ValueError(f"max_multiple must be >= 1, got {max_multiple!r}")
    _check_units(units)

    # deviation = price - EMA. Positive = price is above its smoothed fair value.
    deviation = signals.ema_deviation(prices, span)
    # How many "thresholds" away we are: 1.0 = right on the band, 2.0 = twice as far.
    distance_in_thresholds = deviation / threshold
    # Size grows with the distance, but never beyond the cap.
    capped_distance = distance_in_thresholds.clip(lower=-max_multiple, upper=max_multiple)
    # Minus sign: price ABOVE the EMA means we SELL (negative position).
    positions = -capped_distance * units
    # Inside the band (closer than one threshold) we don't trade at all: flat.
    positions = positions.where(distance_in_thresholds.abs() > 1.0, 0.0)
    return positions.rename(prices.name)


# ---------------------------------------------------------------------------
# 4. Baskets and ETFs
# ---------------------------------------------------------------------------


def basket_arbitrage(
    prices: pd.DataFrame,
    weights: dict[str, float],
    etf_column: str,
    window: int = 200,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    units: float = 1.0,
    hedge_components: bool = True,
) -> pd.DataFrame:
    r"""Trade an ETF (or basket) against the stuff inside it when its premium is unusually big.

    Why you'd use it: an ETF is worth the weighted sum of its components (its
    fair value, or **NAV**, net asset value). The **premium** is
    $P_{ETF} - \sum_i w_i P_i$, with $w_i$ the weight and $P_i$ the price of
    component $i$. When the premium's z-score is above
    `entry_z`, the ETF is expensive: sell 1 ETF and buy `weight` units of
    each component. When it's below `-entry_z`, do the opposite.

    `hedge_components` is the whole lesson:

    - True (the real arbitrage): you hold the ETF AND the opposite basket of
      components. The market going up or down moves both sides the same, so
      your PnL only depends on the premium closing.
    - False (what the old IMC `index_arb` actually did, even though its
      docstring said otherwise): you only trade the ETF. That's not
      arbitrage, it's a directional bet on the ETF, and the PnL is mostly
      the market moving, not the premium closing.

    Args:
        prices: DataFrame with the ETF column and one column per component.
        weights: units of each component in one ETF,
            e.g. {"CROISSANTS": 6, "JAMS": 3, "DJEMBES": 1}.
        etf_column: name of the ETF / basket column.
        window: rows in the rolling mean and std of the premium.
        entry_z: open a trade when $|z|$ of the premium goes above this.
        exit_z: close when it comes back inside this. Must be smaller than `entry_z`.
        units: how many ETFs one trade is. Each component gets $w_i \times$ `units`.
        hedge_components: True = trade both legs (arbitrage), False = ETF only.

    Returns:
        A DataFrame of target positions, same index and columns as `prices`.
        With `hedge_components=True`, every row has
        component position $= -w_i \times$ ETF position.

    Note: Changing this for your data:
        If the premium has a fixed offset (fees, a cash component), the rolling
        z-score already takes it out. If you don't know the weights, fit them
        on a training period with a regression of the ETF on the components.

    Warning: When it breaks:
        Check the premium is stationary first (`stats_tests.stationarity_check`).
        If it isn't (like the Prosperity PICNIC_BASKET1 on our 2,000-tick sample),
        the rolling z-score only chases a moving average. And hedging means
        trading every leg, so you pay costs on $1 + n$ assets ($n$ components).

    Examples:
        >>> positions = basket_arbitrage(prices, {"X": 6, "Y": 3, "Z": 1}, "ETF", window=200)
        >>> backtest.run_backtest(prices, positions, cost_bps=1)
    """
    _check_weights(weights, etf_column)
    _check_price_columns(prices, [etf_column, *weights])
    _check_window(window)
    _check_entry_exit(entry_z, exit_z, "entry_z", "exit_z")
    _check_units(units)

    # premium = ETF - sum(weight * component). Positive = ETF is expensive.
    premium = signals.basket_spread(prices, weights, etf_column)
    premium_zscore = signals.zscore(premium, window)
    # +1 = long the premium (buy ETF, sell components), -1 = short it.
    etf_units = band_state_machine(premium_zscore, entry_z, exit_z) * units

    positions = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    positions[etf_column] = etf_units
    if hedge_components:
        # One ETF holds `weight` units of each component, so the hedge for
        # +1 ETF is -weight units of each component. Then a market move that
        # lifts every component lifts the ETF by the same amount and we don't care.
        for component_name, weight in weights.items():
            positions[component_name] = -weight * etf_units
    return positions


def creation_redemption_arbitrage(
    prices: pd.DataFrame,
    weights: dict[str, float],
    etf_column: str,
    creation_cost: float,
    units: float = 1.0,
    fair_premium: float = 0.0,
) -> pd.DataFrame:
    r"""A SIMPLIFIED model of ETF creation/redemption arbitrage: trade only when the premium beats the cost.

    Why you'd use it: this is how real ETF prices are kept close to fair value.
    Big banks called **authorised participants** (APs) can:

    - **Create** new ETF units: hand the ETF issuer the component stocks,
      get ETF units back. Worth doing when the ETF trades ABOVE $\text{NAV} + c$
      ($c$ = the cost):
      buy the components, create ETF units, sell them at the high price.
    - **Redeem** ETF units: hand ETF units back, get the components. Worth
      doing when the ETF trades BELOW $\text{NAV} - c$: buy the cheap ETF, redeem
      it, sell the components.

    Either way, the AP locks in $|\text{premium}| - c$ straight away. That's why the
    premium can only drift as far as the cost before someone trades it back.

    > SIMPLIFIED: none of our data (Prosperity, Algothon) lets you actually
    > create or redeem. So here we do the next best thing with positions:
    > when the premium goes past $\pm c$ (`creation_cost`) we open the same hedged trade
    > (short ETF + long components, or the reverse) and HOLD it until the
    > premium converges back to 0. A real AP doesn't have to wait for that.

    Unlike `basket_arbitrage` there's no rolling z-score: NAV is a hard fair
    value, so the premium itself (in price units) is compared with a fixed
    cost band.

    Args:
        prices: DataFrame with the ETF column and one column per component.
        weights: units of each component in one ETF.
        etf_column: name of the ETF column.
        creation_cost: the all-in cost of one round trip for one ETF, in price
            units: fees + crossing the bid-ask spread on every leg + anything
            else. Trades only happen when $|\text{premium}| > c$.
        units: how many ETFs one trade is.
        fair_premium: the premium you'd expect with no mispricing, in price
            units. 0 for a perfect basket. If the ETF always trades at an
            offset (fees, a cash buffer, a basket that isn't quite the
            recipe), measure the average premium on a TRAINING period and
            pass it here; the band then sits around that offset.

    Returns:
        A DataFrame of target positions, same index and columns as `prices`.
        All zeros if the premium never leaves `fair_premium` $\pm c$.

    Note: Changing this for your data:
        Work out `creation_cost` honestly: half the bid-ask spread of the ETF
        plus $w_i$ times the half-spread of every component $i$ is the bare minimum.

    Warning: When it breaks:
        If the premium has a permanent offset (fees, a cash buffer) and you
        leave `fair_premium` at 0, it sits outside the band forever and this
        just holds one side the whole time: a directional bet, not an arb.
        If the offset itself drifts, no fixed `fair_premium` saves you.

    Examples:
        >>> positions = creation_redemption_arbitrage(prices, {"X": 6, "Y": 3, "Z": 1}, "ETF", creation_cost=2.0)
    """
    _check_weights(weights, etf_column)
    _check_price_columns(prices, [etf_column, *weights])
    if not _is_number(creation_cost) or creation_cost <= 0:
        raise ValueError(f"creation_cost must be positive (in price units per ETF), got {creation_cost!r}")
    if not _is_number(fair_premium):
        raise ValueError(f"fair_premium must be a number (0 for a perfect basket), got {fair_premium!r}")
    _check_units(units)

    # premium = ETF price - NAV, in price units. Then measure it from the level
    # we think is fair (0 for a perfect basket).
    premium = signals.basket_spread(prices, weights, etf_column)
    mispricing = premium - fair_premium
    # Open when |mispricing| > cost (the trade pays for itself), close when it
    # has come all the way back to 0 (exit level 0 = converged to fair value).
    etf_units = band_state_machine(mispricing, entry=creation_cost, exit=0.0) * units

    positions = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    positions[etf_column] = etf_units
    # Always hedged: this is the AP's trade, ETF on one side, components on the other.
    for component_name, weight in weights.items():
        positions[component_name] = -weight * etf_units
    return positions


# ---------------------------------------------------------------------------
# 5. Market making
# ---------------------------------------------------------------------------


def inventory_skewed_quotes(
    fair_value: pd.Series,
    position: pd.Series | float,
    max_position: float,
    half_spread: float = 1.0,
    skew_per_unit: float | None = None,
) -> pd.DataFrame:
    r"""Where to put your bid and ask: around fair value, shifted against what you already hold.

    Why you'd use it: a **market maker** posts a bid (a price you'll buy at)
    and an ask (a price you'll sell at) and earns the gap when both get
    filled. The danger is **inventory**: if you keep getting filled on one
    side, you build up a big position and the next price move hurts. The fix
    (from the IMC `MarketMakingStrategy`) is to **skew**: when you're long,
    move both quotes DOWN, so your ask is more attractive (you sell more) and
    your bid less attractive (you buy less). When short, move them up.

    $$
    \text{bid} = F - h - k q, \qquad \text{ask} = F + h - k q
    $$

    where $F$ is `fair_value`, $h$ is `half_spread`, $k$ is `skew_per_unit`
    and $q$ is `position`.

    Args:
        fair_value: a pandas Series of what you think the asset is worth
            (e.g. `orderbook.mid_price(book)` or `orderbook.microprice(book)`).
        position: your current position, a number or a Series with the same index.
        max_position: your position limit. Only used for the default skew.
        half_spread: distance from fair value to each quote when you're flat.
            Bigger = more profit per fill, fewer fills.
        skew_per_unit: how far both quotes move per unit you hold.
            Default $h / Q$ ($Q$ = `max_position`): at the full limit the quotes
            move by a whole half-spread, so your ask sits right on fair value
            (you're happy to sell at fair just to get rid of inventory).

    Returns:
        A DataFrame with the same index as `fair_value` and columns
        `bid_quote` and `ask_quote`.

    Note: Changing this for your data:
        Real exchanges have a tick size. Round the quotes with
        `np.floor(bid / tick) * tick` and `np.ceil(ask / tick) * tick` so you
        never quote inside your own half-spread by accident.

    Warning: When it breaks:
        If the fair value is wrong (it lags a fast move), you get filled on
        the wrong side every time. That's **adverse selection**, and no skew
        fixes it. The proper maths of optimal skew is Avellaneda-Stoikov and
        GLFT (Gueant-Lehalle-Fernandez-Tapia); look them up if you want more.

    Examples:
        >>> quotes = inventory_skewed_quotes(orderbook.mid_price(book), position=20, max_position=50)
    """
    if not isinstance(fair_value, pd.Series):
        raise ValueError("fair_value must be a pandas Series, one value per timestamp")
    if isinstance(position, pd.Series):
        # Different timestamps would make pandas line the two up and fill the gaps with NaN.
        if not position.index.equals(fair_value.index):
            raise ValueError("position must have exactly the same index as fair_value")
    elif not isinstance(position, np.ndarray) and not _is_number(position):
        raise ValueError(f"position must be a number or a Series with the same index as fair_value, got {position!r}")
    if not _is_number(max_position) or max_position <= 0:
        raise ValueError(f"max_position must be positive, got {max_position!r}")
    if not _is_number(half_spread) or half_spread <= 0:
        raise ValueError(f"half_spread must be positive, got {half_spread!r}")
    if skew_per_unit is None:
        skew_per_unit = half_spread / max_position
    if not _is_number(skew_per_unit) or skew_per_unit < 0:
        raise ValueError(f"skew_per_unit must be >= 0, got {skew_per_unit!r}")

    # The skew: how far to move BOTH quotes. Long (position > 0) = move them down.
    skew = skew_per_unit * position
    return pd.DataFrame(
        {"bid_quote": fair_value - half_spread - skew, "ask_quote": fair_value + half_spread - skew},
        index=fair_value.index,
    )


def simulate_market_making(
    book: pd.DataFrame,
    fair_value: pd.Series,
    max_position: float,
    half_spread: float = 1.0,
    skew_per_unit: float | None = None,
    order_size: float = 1.0,
) -> pd.DataFrame:
    r"""A small, honest market-making simulator: quote with skew, get filled when the market crosses you.

    Why you'd use it: market making doesn't fit the "target positions" mould
    of `backtest.run_backtest`. You don't choose your position, the other
    traders do, by hitting your quotes. So we have to step through time and
    keep track of fills, position and cash ourselves.

    Each row $t$:

    1. Quote with `inventory_skewed_quotes`, using `fair_value` at row $t$ and the position you have now.
    2. The quotes rest until row $t+1$. If the best ask at $t+1$ is at or below
       your bid, someone sold to you: you buy `order_size` at your bid. If
       the best bid at $t+1$ is at or above your ask, you sell at your ask.
       No buying past $+Q$, no selling past $-Q$ ($Q$ = `max_position`).
    3. $\text{equity} = \text{cash} + q \cdot \text{mid}$, with $q$ the
       position (the position valued at the mid, which is called
       **marking to market**).

    How optimistic is this fill model? Very, in some ways:

    - You always get your full `order_size` the moment the price touches
      you. Really, other people's orders at the same price are ahead of you
      in the **queue** and get filled first.
    - No latency: you re-quote instantly every row.

    And pessimistic in one way: real fills mostly come from market orders
    hitting you while the book doesn't move, which this ignores. Treat the
    result as a rough sketch, not a forecast.

    Args:
        book: order book DataFrame (`bid_price_1`, `ask_price_1`, ...), one row per timestamp.
        fair_value: Series with the same index as `book`, e.g. the mid or microprice.
        max_position: position limit (also sets the default skew).
        half_spread: distance from fair value to each quote when flat.
        skew_per_unit: quote shift per unit held (see `inventory_skewed_quotes`).
        order_size: units per fill.

    Returns:
        A DataFrame with the same index as `book` and columns `bid_quote`,
        `ask_quote` (the quotes set at that row), `bought`, `sold` (units
        filled at that row, from the PREVIOUS row's quotes), `position`,
        `cash` and `equity` (all after that row's fills).

    Note: Changing this for your data:
        If you have the exchange's list of trades (who traded at what price),
        a better fill model is: you get filled when a trade prints at or
        through your quote, for at most that trade's size.

    Warning: When it breaks:
        On a wide, slow book (like Prosperity's) the best prices rarely cross
        a quote inside the spread, so you see very few fills. On a fast
        trending market you get filled on the losing side again and again
        (adverse selection), and this model doesn't make that any better.

    Examples:
        >>> mid = orderbook.mid_price(book)
        >>> result = simulate_market_making(book, mid, max_position=50, half_spread=1.0)
        >>> result["equity"].plot()
    """
    if not isinstance(book, pd.DataFrame) or not {"bid_price_1", "ask_price_1"} <= set(book.columns):
        raise ValueError("book must be an order book DataFrame with bid_price_1 and ask_price_1 columns")
    if not isinstance(fair_value, pd.Series) or not fair_value.index.equals(book.index):
        raise ValueError("fair_value must be a Series with exactly the same index as book")
    if fair_value.isna().any() or book[["bid_price_1", "ask_price_1"]].isna().to_numpy().any():
        raise ValueError("book or fair_value has NaNs (an empty side of the book?): fill or drop those rows first")
    if not _is_number(order_size) or order_size <= 0:
        raise ValueError(f"order_size must be positive, got {order_size!r}")
    # One call just to run the checks on max_position / half_spread / skew_per_unit.
    inventory_skewed_quotes(fair_value.iloc[:1], 0.0, max_position, half_spread, skew_per_unit)
    if skew_per_unit is None:
        skew_per_unit = half_spread / max_position  # same default as inventory_skewed_quotes

    best_bids = orderbook.best_bid(book).to_numpy(dtype=float)
    best_asks = orderbook.best_ask(book).to_numpy(dtype=float)
    mids = orderbook.mid_price(book).to_numpy(dtype=float)
    fair_values = fair_value.to_numpy(dtype=float)
    n_rows = len(book)

    columns = {name: np.zeros(n_rows) for name in ["bid_quote", "ask_quote", "bought", "sold", "position", "cash", "equity"]}
    position = 0.0
    cash = 0.0
    bid_quote = np.nan  # no quotes resting before row 0
    ask_quote = np.nan
    # We need a loop: the quotes at row t depend on the position, which depends on earlier fills.
    for step in range(n_rows):
        # Step 2 first: did the quotes we set LAST row get filled by the market at THIS row?
        bought = 0.0
        sold = 0.0
        if best_asks[step] <= bid_quote and position + order_size <= max_position:
            bought = order_size  # a seller came down to our bid
            position += bought
            cash -= bought * bid_quote  # we paid our bid price
        if best_bids[step] >= ask_quote and position - order_size >= -max_position:
            sold = order_size  # a buyer came up to our ask
            position -= sold
            cash += sold * ask_quote  # we received our ask price

        # Step 1: set new quotes for the next row, with the position we have NOW.
        # Same formula as inventory_skewed_quotes, written out for one row.
        skew = skew_per_unit * position
        bid_quote = fair_values[step] - half_spread - skew
        ask_quote = fair_values[step] + half_spread - skew

        # Step 3: write everything down. Equity = cash + what the position is worth at the mid.
        columns["bid_quote"][step] = bid_quote
        columns["ask_quote"][step] = ask_quote
        columns["bought"][step] = bought
        columns["sold"][step] = sold
        columns["position"][step] = position
        columns["cash"][step] = cash
        columns["equity"][step] = cash + position * mids[step]
    return pd.DataFrame(columns, index=book.index)
