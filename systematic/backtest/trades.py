"""Where the strategy traded: a row per trade, and a row per round trip.

`run_backtest` gives you PnL per row. This file answers the next two questions:
"when exactly did it buy and sell, and at what price?" (`trade_log`) and "how
did each trade work out from entry to exit?" (`round_trips`).

A **trade** is one buy or one sell of one asset on one row. A **round trip**
is the whole sequence of trades in one asset that takes its position from zero
to something and back to zero. Both describe what the strategy did in one
asset. They differ in what you can measure: a trade has a price and a cost, a
round trip also has a holding time and a profit or loss.

Both use the same rules as `run_backtest`: the target on row $t$ is traded at
row $t$'s price, you start flat, and the last position is left open.

Needs: numpy, pandas and `engine.py` from this folder (for the input checks).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from systematic.backtest.engine import _as_frame, _check_prices_and_positions, logger


def _checked_tables(prices, positions, cost_bps, max_position):
    """Check the inputs like `run_backtest` does and return prices, targets and held units as DataFrames."""
    _check_prices_and_positions(prices, positions)
    if not cost_bps >= 0:
        raise ValueError(f"cost_bps must be 0 or more, got {cost_bps}")
    if max_position is not None and max_position < 0:
        raise ValueError("max_position must be positive (it's used as +/- max_position)")
    # A Series gets its own name as the asset name, so the tables say "OAK" and not "asset".
    asset_name = prices.name if isinstance(prices, pd.Series) and prices.name is not None else "asset"
    price_table = _as_frame(prices).astype(float).rename(columns={"asset": asset_name})
    target_units = _as_frame(positions).astype(float).rename(columns={"asset": asset_name})
    if max_position is not None:
        target_units = target_units.clip(lower=-max_position, upper=max_position)
    # Adding 0.0 turns "minus zero" into plain zero. A strategy that computes -1.5 * 0
    # gets -0.0, which is equal to 0 but would show up as "-0" in the tables.
    target_units = target_units + 0.0
    # Same one-row shift as run_backtest: the units held coming into row t are the
    # target decided on at row t-1. Row 0 holds nothing.
    held_units = target_units.shift(1).fillna(0.0)
    return price_table, target_units, held_units


def trade_log(
    prices: pd.Series | pd.DataFrame,
    positions: pd.Series | pd.DataFrame,
    cost_bps: float = 0.0,
    max_position: float | None = None,
) -> pd.DataFrame:
    """Every trade the backtest made, one row per trade.

    Why you'd use it: the equity curve tells you whether the strategy made
    money, this tells you what it actually did. It's the first thing to read
    when a backtest looks too good or too bad: are the buys where you expected
    them, and is it trading far more often than you thought?

    A trade is any row where the target position of an asset is different from
    what was held coming into that row. The units traded are the new target
    minus the units held, at that row's price.

    Args:
        prices: a Series (one asset) or DataFrame (one column per asset) of
            prices with no NaNs.
        positions: target units to hold, same shape as `prices`, as in
            `run_backtest`.
        cost_bps: cost per trade in basis points of the traded value, as in
            `run_backtest`. One basis point is one hundredth of one percent,
            so 5 means 0.05% of the value traded. Bigger = bigger `cost` column.
        max_position: per-asset unit limit, as in `run_backtest`. Targets
            beyond it are clipped before the trades are worked out.

    Returns:
        A DataFrame with one row per trade, oldest first, and columns:
        `time` (the index label of the row the trade happened on), `asset`,
        `side` ("buy" or "sell"), `units` (always positive), `price`,
        `value` (units times the price, with any minus sign on the price
        dropped, since a spread can be negative), `cost`,
        `position_before` and `position_after` (units held before and after
        the trade). It's empty if the strategy never traded.
        `value` adds up to `run_backtest(...)["turnover"].sum()` and `cost`
        adds up to the total cost.

    Note: Changing this for your data:
        For a pair, each leg gets its own row. To see one row per spread
        trade, filter to one leg: `trades[trades["asset"] == "A"]`.

    Warning: When it breaks:
        A strategy that rebalances a little on every row (a rolling hedge
        ratio, or positions sized by a moving volatility) makes a trade on
        every row, so the log has as many rows as the data. Count the rows
        before you print it.

    Examples:
        >>> trades = trade_log(prices, positions, cost_bps=5)
        >>> trades.groupby("asset")["cost"].sum()
    """
    price_table, target_units, held_units = _checked_tables(prices, positions, cost_bps, max_position)
    units_traded = target_units - held_units

    trade_tables = []
    for asset in price_table.columns:
        # Only the rows where this asset actually traded.
        traded_rows = units_traded[asset] != 0
        asset_units = units_traded.loc[traded_rows, asset]
        asset_prices = price_table.loc[traded_rows, asset]
        # .abs() on the price for the same reason as run_backtest: a spread can be negative.
        traded_value = asset_units.abs() * asset_prices.abs()
        trade_tables.append(pd.DataFrame({
            "row": np.flatnonzero(traded_rows),
            "time": asset_units.index,
            "asset": asset,
            "side": np.where(asset_units > 0, "buy", "sell"),
            "units": asset_units.abs().to_numpy(),
            "price": asset_prices.to_numpy(),
            "value": traded_value.to_numpy(),
            # Basis points to a fraction: 10,000 basis points = 100%.
            "cost": traded_value.to_numpy() * cost_bps / 10_000,
            "position_before": held_units.loc[traded_rows, asset].to_numpy(),
            "position_after": target_units.loc[traded_rows, asset].to_numpy(),
        }))
    trades = pd.concat(trade_tables, ignore_index=True)
    # Oldest first, by row number (so it also works when the index isn't sorted or has
    # repeated labels). A stable sort keeps the assets in column order inside one row.
    trades = trades.sort_values("row", kind="stable").drop(columns="row").reset_index(drop=True)
    logger.info(
        "trade_log: %d trades (%d buys, %d sells), value traded %.6g, cost %.6g",
        len(trades), int((trades["side"] == "buy").sum()), int((trades["side"] == "sell").sum()),
        trades["value"].sum(), trades["cost"].sum(),
    )
    return trades


def round_trips(
    prices: pd.Series | pd.DataFrame,
    positions: pd.Series | pd.DataFrame,
    cost_bps: float = 0.0,
    max_position: float | None = None,
) -> pd.DataFrame:
    """Every trade from entry to exit, with what it made: one row per round trip.

    Why you'd use it: PnL per row can't tell you whether the money came from a
    few big winners or lots of small ones, or how long a typical trade is
    held. Those are the questions you ask about a strategy before trusting it.

    A round trip, for one asset, starts on the row the position leaves zero
    and ends on the row it gets back to zero. Going straight from long to
    short ends one round trip and starts the next on the same row. Making a
    position bigger or smaller without crossing zero stays inside the same
    round trip.

    Args:
        prices: a Series (one asset) or DataFrame (one column per asset) of
            prices with no NaNs.
        positions: target units to hold, same shape as `prices`, as in
            `run_backtest`.
        cost_bps: cost per trade in basis points (hundredths of a percent of
            the traded value), as in `run_backtest`.
        max_position: per-asset unit limit, as in `run_backtest`.

    Returns:
        A DataFrame with one row per round trip, ordered by entry, and columns:
        `asset`, `direction` ("long" or "short"), `entry_time`, `exit_time`,
        `entry_price`, `exit_price`, `max_units` (the biggest size it reached),
        `rows_held` (how many rows of price moves it earned), `gross_pnl`,
        `cost`, `pnl` (gross minus cost) and `still_open`. A round trip that
        is still on at the last row has `still_open` True, and its exit time
        and price are the last row's: it is valued there but not closed, so
        it hasn't paid its closing cost. The `pnl` column adds up to the
        total PnL of `run_backtest`. It's empty, with these columns, if the
        strategy never held a position.

    Note: Changing this for your data:
        For a pair, each leg has its own round trips, and one leg's PnL alone
        is mostly noise. Backtest the spread as one Series (with `cost_bps=0`)
        to get one row per spread trade, or add the legs up by `entry_time`.

    Warning: When it breaks:
        A strategy that is always in the market and only flips direction every
        few hundred rows gives a handful of round trips. Statistics on five
        trades (win rate, average PnL) mean very little.

    Examples:
        >>> trips = round_trips(prices, positions, cost_bps=5)
        >>> (trips["pnl"] > 0).mean()   # share of round trips that made money
    """
    price_table, target_units, held_units = _checked_tables(prices, positions, cost_bps, max_position)
    row_numbers = np.arange(len(price_table))
    last_row = len(price_table) - 1

    trip_tables = []
    for asset in price_table.columns:
        asset_prices = price_table[asset].to_numpy()
        target = target_units[asset].to_numpy()
        held = held_units[asset].to_numpy()
        # +1 while long, -1 while short, 0 while flat.
        target_side = np.sign(target)
        held_side = np.sign(held)

        # Number the round trips. A new one starts on every row where the side we
        # want is different from the side on the row before (flat -> long, long -> short...).
        side_changed = np.diff(target_side, prepend=0.0) != 0
        trip_of_target = np.cumsum(side_changed)
        # The units held coming into row t were decided on row t-1, so they belong
        # to row t-1's round trip.
        trip_of_held = np.concatenate([[0], trip_of_target[:-1]])

        # PnL and cost, same formulas as run_backtest.
        # Prepending the first price makes the change on row 0 zero, so the arrays keep one entry per row.
        price_change = np.diff(asset_prices, prepend=asset_prices[0])
        gross_pnl = held * price_change
        # Basis points to a fraction: 10,000 basis points = 100%.
        cost_per_unit = np.abs(asset_prices) * cost_bps / 10_000
        # Which round trip is the cost of the trade on row t booked to? If the side
        # stays the same, the whole trade is a resize of the current round trip. If
        # the side changes, closing the units held is booked to the old round trip
        # and opening the new target is booked to the new one.
        same_side = target_side == held_side
        opening_cost = np.where(same_side, np.abs(target - held), np.abs(target)) * cost_per_unit
        closing_cost = np.where(same_side, 0.0, np.abs(held)) * cost_per_unit

        # Rows where we WANT a position: they give the entry, the size and the opening costs.
        wanted = pd.DataFrame({
            "trip": trip_of_target, "row": row_numbers, "side": target_side,
            "units": np.abs(target), "cost": opening_cost,
        })[target_side != 0]
        if wanted.empty:
            continue
        # Rows where we HOLD a position: they give the PnL and the closing cost.
        holding = pd.DataFrame({"trip": trip_of_held, "gross_pnl": gross_pnl, "cost": closing_cost})[held_side != 0]

        entries = wanted.groupby("trip").agg(
            entry_row=("row", "first"), last_wanted_row=("row", "last"), side=("side", "first"),
            max_units=("units", "max"), opening_cost=("cost", "sum"),
        )
        earned = holding.groupby("trip").agg(
            rows_held=("gross_pnl", "size"), gross_pnl=("gross_pnl", "sum"), closing_cost=("cost", "sum"),
        )
        # A round trip opened on the very last row hasn't held anything yet, so it's
        # missing from `earned`: fill its numbers with 0.
        trips = entries.join(earned).fillna({"rows_held": 0, "gross_pnl": 0.0, "closing_cost": 0.0})

        # The closing trade happens on the row AFTER the last row we wanted the
        # position. If there is no such row, the round trip is still open at the end.
        still_open = trips["last_wanted_row"] == last_row
        exit_row = np.where(still_open, last_row, trips["last_wanted_row"] + 1)
        total_cost = trips["opening_cost"] + trips["closing_cost"]
        entry_row = trips["entry_row"].to_numpy()
        trip_tables.append(pd.DataFrame({
            "entry_row": entry_row,
            "asset": asset,
            "direction": np.where(trips["side"] > 0, "long", "short"),
            "entry_time": price_table.index[entry_row],
            "exit_time": price_table.index[exit_row],
            "entry_price": asset_prices[entry_row],
            "exit_price": asset_prices[exit_row],
            "max_units": trips["max_units"].to_numpy(),
            "rows_held": trips["rows_held"].to_numpy().astype(int),
            "gross_pnl": trips["gross_pnl"].to_numpy(),
            "cost": total_cost.to_numpy(),
            "pnl": (trips["gross_pnl"] - total_cost).to_numpy(),
            "still_open": still_open.to_numpy(),
        }))

    columns = [
        "asset", "direction", "entry_time", "exit_time", "entry_price", "exit_price",
        "max_units", "rows_held", "gross_pnl", "cost", "pnl", "still_open",
    ]
    if not trip_tables:
        # The strategy never held anything: an empty table with the right columns.
        # astype gives the number columns number types, so sums and means on the
        # empty table behave the same as on a full one.
        number_types = {
            "entry_price": float, "exit_price": float, "max_units": float, "rows_held": int,
            "gross_pnl": float, "cost": float, "pnl": float, "still_open": bool,
        }
        return pd.DataFrame(columns=columns).astype(number_types)
    all_trips = pd.concat(trip_tables, ignore_index=True)
    # Ordered by the row they were opened on.
    all_trips = all_trips.sort_values("entry_row", kind="stable").drop(columns="entry_row").reset_index(drop=True)
    logger.info(
        "round_trips: %d round trips, %.1f%% made money, average pnl %.6g, average hold %.1f rows",
        len(all_trips), 100 * (all_trips["pnl"] > 0).mean(), all_trips["pnl"].mean(), all_trips["rows_held"].mean(),
    )
    return all_trips
