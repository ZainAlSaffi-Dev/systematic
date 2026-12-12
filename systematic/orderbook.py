"""Turn an order book into prices you can trade on.

An **order book** is the list of everyone currently waiting to buy (bids) and
sell (asks) at each price. The best bid is the highest price someone will buy
at; the best ask is the lowest price someone will sell at. The gap between them
is the **spread**.

Every function here takes a `book` DataFrame: one row per timestamp, with
columns `bid_price_1, bid_volume_1, ask_price_1, ask_volume_1, bid_price_2, ...`.
Level 1 is the best price on each side. Missing levels are NaN.

Each function gives back a plain pandas Series, one value per timestamp. Once
you have a Series, the rest of the library doesn't care that it came from an
order book. This file is the bridge between your raw data and everything else,
so if your data looks different, this is the only file you need to adapt.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def best_bid(book: pd.DataFrame) -> pd.Series:
    """The highest price anyone is currently willing to buy at.

    Why you'd use it: if you want to sell *right now*, this is the price you get.

    Args:
        book: order book DataFrame with a `bid_price_1` column.

    Returns:
        A Series of best bids, NaN where the bid side was empty.

    Note: Changing this for your data:
        If your bids come as a dict like {price: volume}, the best bid is
        `max(bids)`. Build a column of those and call it `bid_price_1`.

    Warning: When it breaks:
        Some feeds don't sort the levels. If `bid_price_1` isn't always the
        highest bid, take the max across every `bid_price_*` column instead.

    Examples:
        >>> bb = best_bid(book)
    """
    return book["bid_price_1"]


def best_ask(book: pd.DataFrame) -> pd.Series:
    """The lowest price anyone is currently willing to sell at.

    Why you'd use it: if you want to buy *right now*, this is the price you pay.

    Args:
        book: order book DataFrame with an `ask_price_1` column.

    Returns:
        A Series of best asks, NaN where the ask side was empty.

    Note: Changing this for your data:
        If your asks come as a dict, the best ask is `min(asks)`.

    Warning: When it breaks:
        Same as `best_bid`: this assumes level 1 really is the best level.

    Examples:
        >>> ba = best_ask(book)
    """
    return book["ask_price_1"]


def mid_price(book: pd.DataFrame) -> pd.Series:
    r"""Halfway between the best bid and the best ask. The standard "price" of an asset.

    $$
    \text{mid} = \frac{b + a}{2}
    $$

    where $b$ is the best bid and $a$ is the best ask.

    Why you'd use it: almost every signal (z-scores, cointegration, returns) needs
    one number per timestamp, and the mid is the usual choice.

    Args:
        book: order book DataFrame with `bid_price_1` and `ask_price_1`.

    Returns:
        A Series of mid prices. NaN if either side of the book was empty.

    Note: Changing this for your data:
        If one side is often empty, you might forward-fill the mid with
        `mid_price(book).ffill()` so you don't lose those rows.

    Warning: When it breaks:
        The mid ignores volume. If there's 1 lot on the bid and 500 on the ask,
        the "true" price is probably closer to the bid. `microprice` handles that.

    Examples:
        >>> mid = mid_price(book)
    """
    return (best_bid(book) + best_ask(book)) / 2


def spread(book: pd.DataFrame) -> pd.Series:
    r"""Best ask minus best bid: the cost of crossing the book, $a - b$.

    Why you'd use it: if you buy at the ask and immediately sell at the bid,
    you lose the spread. Any signal that predicts a move smaller than the spread
    loses money if you trade it aggressively.

    Args:
        book: order book DataFrame.

    Returns:
        A Series of spreads in price units.

    Note: Changing this for your data:
        For a spread in percent, divide by `mid_price(book)`.

    Warning: When it breaks:
        A negative spread means the book is "crossed" ($b > a$). That's
        usually bad data, so filter those rows out.

    Examples:
        >>> s = spread(book)
    """
    return best_ask(book) - best_bid(book)


def microprice(book: pd.DataFrame) -> pd.Series:
    r"""A mid price that leans towards the side with *less* volume.

    Why you'd use it: if the bid has a lot of volume and the ask has a little,
    the ask is about to get eaten and the price will likely tick up. The
    microprice moves towards the ask to reflect that. It's often a better
    estimate of "fair value" than the plain mid.

    The formula weights each side's price by the *other* side's volume:

    $$
    \text{microprice} = \frac{b\, V_a + a\, V_b}{V_b + V_a}
    $$

    where $b$, $a$ are the best bid and ask prices, and $V_b$, $V_a$ their volumes.

    Args:
        book: order book DataFrame with level-1 prices and volumes.

    Returns:
        A Series of microprices.

    Note: Changing this for your data:
        You can use more levels by summing volumes over levels 1-3 instead of
        just level 1.

    Warning: When it breaks:
        If both volumes are 0 or NaN you get NaN. With tiny volumes (1 lot) it
        jumps around a lot.

    Examples:
        >>> mp = microprice(book)
    """
    bid_price, ask_price = book["bid_price_1"], book["ask_price_1"]
    bid_volume, ask_volume = book["bid_volume_1"], book["ask_volume_1"]
    # Each price is weighted by the volume on the OTHER side.
    # So a big bid volume pulls the result towards the ask price, and vice versa.
    return (bid_price * ask_volume + ask_price * bid_volume) / (bid_volume + ask_volume)


def _level_numbers(book: pd.DataFrame, side: str) -> list[int]:
    """Which levels (1, 2, 3, ...) exist in the book for one side ("bid" or "ask")."""
    prefix = f"{side}_price_"
    # A column called "bid_price_3" means level 3 exists, so strip the prefix and keep the number.
    return sorted(int(column[len(prefix):]) for column in book.columns if column.startswith(prefix))


def _side_vwap_and_volume(book: pd.DataFrame, side: str, levels: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """One side's VWAP and total volume per timestamp, over its top `levels` levels (all of them if None)."""
    level_numbers = _level_numbers(book, side)[:levels]
    # Grab every level's prices and volumes as 2D arrays: one row per timestamp, one column per level.
    prices = book[[f"{side}_price_{level}" for level in level_numbers]].to_numpy()
    volumes = book[[f"{side}_volume_{level}" for level in level_numbers]].to_numpy()
    # Empty levels are NaN. Treat their volume as 0 so they don't count.
    volumes = np.where(np.isnan(prices), 0.0, np.nan_to_num(volumes))
    prices = np.nan_to_num(prices)
    total_volume = volumes.sum(axis=1)
    # Sum of price * volume, divided by total volume. Divide by NaN instead of 0 to avoid warnings.
    vwap = (prices * volumes).sum(axis=1) / np.where(total_volume > 0, total_volume, np.nan)
    return vwap, total_volume


def vwap_mid(book: pd.DataFrame) -> pd.Series:
    r"""Volume-weighted average price over all visible levels, averaged across bid and ask.

    Why you'd use it: the top level can be tiny and noisy. Averaging over every
    level, weighted by volume, gives a steadier price. This is what the IMC
    Prosperity basket strategy used to value each component.

    Args:
        book: order book DataFrame with any number of levels.

    Returns:
        A Series: $(\text{VWAP}_{bid} + \text{VWAP}_{ask}) / 2$, where each
        side's VWAP is $\sum_i p_i v_i / \sum_i v_i$ over its levels $i$
        (price $p_i$, volume $v_i$).

    Note: Changing this for your data:
        To use only the top $N$ levels, slice the level list below:
        `_level_numbers(book, "bid")[:N]`.

    Warning: When it breaks:
        Deep levels can be stale or fake ("spoofing"), so a VWAP over many
        levels can be further from the real price than the mid.

    Examples:
        >>> v = vwap_mid(book)
    """
    bid_vwap, _ = _side_vwap_and_volume(book, "bid")
    ask_vwap, _ = _side_vwap_and_volume(book, "ask")
    return pd.Series((bid_vwap + ask_vwap) / 2, index=book.index, name="vwap_mid")


def weighted_vwap_mid(book: pd.DataFrame, levels: int | None = None) -> pd.Series:
    r"""The microprice idea on several levels: each side's VWAP, weighted by the *other* side's total volume.

    Why you'd use it: `microprice` leans towards the thin side but only looks at
    level 1. `vwap_mid` looks at every level but always weights the two sides
    half and half. This does both: it uses every level, and it leans towards
    the side with less total volume. It is also called a multi-level
    microprice or a depth-weighted mid.

    $$
    \text{weighted VWAP mid} = \frac{\text{VWAP}_{bid}\, V_a + \text{VWAP}_{ask}\, V_b}{V_b + V_a}
    $$

    where $V_b$ and $V_a$ are the total bid and ask volumes over the levels used.

    Args:
        book: order book DataFrame with any number of levels.
        levels: how many levels to use on each side. None = all of them.
            With `levels=1` this is exactly `microprice`.

    Returns:
        A Series of prices. NaN where a side has no volume at all.

    Note: Changing this for your data:
        If deep levels in your market are unreliable, pass `levels=2` or
        `levels=3` so only the levels near the top count.

    Warning: When it breaks:
        Same weakness as `vwap_mid`: volume deep in the book may be cancelled
        before anyone trades with it, and here it moves both the side VWAP and
        the weights.

    Examples:
        >>> fair = weighted_vwap_mid(book, levels=2)
    """
    if levels is not None and levels < 1:
        raise ValueError(f"levels must be at least 1 (or None for every level), got {levels}")
    bid_vwap, bid_volume = _side_vwap_and_volume(book, "bid", levels)
    ask_vwap, ask_volume = _side_vwap_and_volume(book, "ask", levels)
    # Each side's VWAP is weighted by the volume on the OTHER side, like the microprice.
    # If either side is empty its VWAP is NaN, so the answer is NaN too.
    weighted = (bid_vwap * ask_volume + ask_vwap * bid_volume) / (bid_volume + ask_volume)
    return pd.Series(weighted, index=book.index, name="weighted_vwap_mid")


def max_volume_mid(book: pd.DataFrame) -> pd.Series:
    r"""Halfway between the bid level with the most volume and the ask level with the most volume.

    Why you'd use it: small orders often sit one tick in front of the big ones,
    so the best bid and ask (and the mid) change every time a 2-unit order
    appears or disappears. The biggest resting orders usually belong to market
    makers and move less. Their midpoint is a steadier "fair price". People
    also call it the wall mid or the popular mid.

    $$
    \text{max-volume mid} = \frac{b^{*} + a^{*}}{2}
    $$

    where $b^{*}$ is the bid price whose level has the largest bid volume and
    $a^{*}$ is the ask price whose level has the largest ask volume.

    Args:
        book: order book DataFrame with any number of levels.

    Returns:
        A Series of prices. NaN where a side is empty.

    Note: Changing this for your data:
        If two levels tie for the largest volume, the one closer to the top of
        the book is used.

    Warning: When it breaks:
        With only one visible level per side it is just the mid. And if the
        biggest order is far from the top (a stale order deep in the book),
        this price can sit far from where anything trades.

    Examples:
        >>> fair = max_volume_mid(book)
    """
    side_prices = []
    for side in ("bid", "ask"):
        level_numbers = _level_numbers(book, side)
        prices = book[[f"{side}_price_{level}" for level in level_numbers]].to_numpy()
        volumes = book[[f"{side}_volume_{level}" for level in level_numbers]].to_numpy()
        # An empty level must never win, so give it a volume of -1.
        volumes = np.where(np.isnan(prices) | np.isnan(volumes), -1.0, volumes)
        # For every row, the column number of the largest volume (the first one if there is a tie).
        biggest_level = volumes.argmax(axis=1)
        # Pick that column's price in every row.
        side_prices.append(prices[np.arange(len(book)), biggest_level])
    return pd.Series((side_prices[0] + side_prices[1]) / 2, index=book.index, name="max_volume_mid")


def trade_vwap(trade_prices: pd.Series, trade_volumes: pd.Series, window: int) -> pd.Series:
    r"""The classic VWAP: the average price actually paid over the last `window` trades.

    Why you'd use it: every other function here uses orders that are still
    *waiting*. This one uses trades that *happened*. It answers "what did
    people really pay recently?", and it is the usual benchmark for judging
    whether you bought or sold at a good price.

    $$
    \text{VWAP}_t = \frac{\sum_{k=0}^{w-1} p_{t-k}\, q_{t-k}}{\sum_{k=0}^{w-1} q_{t-k}}
    $$

    where $p$ is the trade price, $q$ the traded quantity and $w$ = `window`.

    Args:
        trade_prices: a Series of trade prices, one row per trade (or per time bar).
        trade_volumes: a Series of traded quantities, same index as `trade_prices`.
        window: how many past rows to include, counting the current one.

    Returns:
        A Series of VWAPs, same index. NaN for the first `window - 1` rows and
        wherever the window's total volume is 0.

    Note: Changing this for your data:
        No trades, only a book? Pass a mid price and the level-1 volume to get
        a volume-weighted moving average of the mid instead.

    Warning: When it breaks:
        Big trades dominate it, so one large trade at an unusual price moves it a
        lot. It also lags: it is an average of the past `window` trades.

    Examples:
        >>> recent_vwap = trade_vwap(trades["price"], trades["quantity"], window=20)
    """
    if window < 1:
        raise ValueError(f"window must be at least 1, got {window}")
    if not trade_prices.index.equals(trade_volumes.index):
        raise ValueError("trade_prices and trade_volumes must have the same index: one price and one volume per row")
    traded_value = (trade_prices * trade_volumes).rolling(window).sum()
    traded_volume = trade_volumes.rolling(window).sum()
    # A window with no volume has no average price: give NaN, not a division by zero.
    return (traded_value / traded_volume.where(traded_volume > 0)).rename("trade_vwap")


def book_imbalance(book: pd.DataFrame, levels: int = 1) -> pd.Series:
    r"""How lopsided the book is: +1 = all volume on the bid, -1 = all on the ask.

    Why you'd use it: lots of buyers waiting and few sellers often means the
    price is about to go up. Imbalance is one of the most common short-term
    features in market making and in ML models built on order books.

    Args:
        book: order book DataFrame.
        levels: how many levels to add up on each side. 1 = just the top.

    Returns:
        A Series between $-1$ and $+1$: $I = \frac{V_b - V_a}{V_b + V_a}$,
        where $V_b$ and $V_a$ are the bid and ask volumes summed over `levels`.

    Note: Changing this for your data:
        If you only have trades (no book), a similar idea is the trade-sign
        imbalance: $(V_{buy} - V_{sell}) / V_{total}$ over a window.

    Warning: When it breaks:
        It's a short-term signal. Over minutes or days it predicts very little,
        so don't use it for a daily strategy.

    Examples:
        >>> imb = book_imbalance(book, levels=3)
    """
    # Add up the volume over the top `levels` levels on each side. Empty levels count as 0.
    bid_volume = sum(book[f"bid_volume_{level}"].fillna(0) for level in range(1, levels + 1))
    ask_volume = sum(book[f"ask_volume_{level}"].fillna(0) for level in range(1, levels + 1))
    total_volume = bid_volume + ask_volume
    # Where both sides are empty we can't say anything, so .where() turns those rows into NaN.
    return ((bid_volume - ask_volume) / total_volume.where(total_volume > 0)).rename("imbalance")
