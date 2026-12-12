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
    side_vwaps = []
    for side in ("bid", "ask"):
        levels = _level_numbers(book, side)
        # Grab every level's prices and volumes as 2D arrays: one row per timestamp, one column per level.
        prices = book[[f"{side}_price_{level}" for level in levels]].to_numpy()
        volumes = book[[f"{side}_volume_{level}" for level in levels]].to_numpy()
        # Empty levels are NaN. Treat their volume as 0 so they don't count.
        volumes = np.where(np.isnan(prices), 0.0, np.nan_to_num(volumes))
        prices = np.nan_to_num(prices)
        total_volume = volumes.sum(axis=1)
        # Sum of price * volume, divided by total volume. Divide by NaN instead of 0 to avoid warnings.
        vwap = (prices * volumes).sum(axis=1) / np.where(total_volume > 0, total_volume, np.nan)
        side_vwaps.append(vwap)
    return pd.Series((side_vwaps[0] + side_vwaps[1]) / 2, index=book.index, name="vwap_mid")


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
