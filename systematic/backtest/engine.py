"""Booking PnL: target positions and prices in, profit and loss out.

Every other file in this folder except `charts.py` and `dashboard.py` imports
from this one. Everything in it is plain pandas, so you can copy this one file into your own
project and it works on its own.

Needs: numpy and pandas. Nothing else from this library.
"""

from __future__ import annotations

import contextlib
import logging

import numpy as np
import pandas as pd

# The log that every calculating function in this folder (not the charts or the
# dashboard) writes one summary line to, saying what it just did. It prints
# nothing until you switch it on with `set_logging(True)` (see logs.py).
logger = logging.getLogger("systematic.backtest")
# Only warnings and errors pass this level, and nothing in this folder logs either,
# so the log is silent from the start, also in a notebook that has logging set up.
logger.setLevel(logging.WARNING)


@contextlib.contextmanager
def _quiet_log():
    """Switch the log off inside a `with` block, then put it back how it was.

    A `with` block runs the setup code of this function before the indented
    lines and the clean-up code after them, even if one of those lines raises
    an error.

    Used by functions that call `run_backtest` once per asset or once per fake
    path, so the log gets one line from them instead of hundreds.
    """
    was_disabled = logger.disabled
    logger.disabled = True
    try:
        yield
    finally:
        logger.disabled = was_disabled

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
    # Two columns with the same name can't be told apart: prices["A"] would give back both.
    if isinstance(prices, pd.DataFrame) and not prices.columns.is_unique:
        raise ValueError("two columns of prices have the same name: give every asset its own name")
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

    # One line for the log. Nothing is printed unless you called set_logging(True).
    logger.info(
        "run_backtest: %d rows x %d asset(s), cost %g bps, limit %s -> pnl %.6g "
        "(gross %.6g, cost %.6g), traded on %d rows, turnover %.6g",
        len(result), price_table.shape[1], cost_bps, max_position, result["pnl"].sum(),
        result["gross_pnl"].sum(), result["cost"].sum(),
        int((units_traded != 0).any(axis=1).sum()), result["turnover"].sum(),
    )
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
    # _quiet_log: otherwise every one of those small backtests would write its own log line.
    with _quiet_log():
        asset_pnl = pd.DataFrame(
            {asset: run_backtest(prices[asset], positions[asset], cost_bps, max_position)["pnl"] for asset in prices}
        )
    asset_totals = asset_pnl.sum()
    logger.info(
        "per_asset_pnl: %d assets, best %s %.6g, worst %s %.6g",
        len(asset_totals), asset_totals.idxmax(), asset_totals.max(), asset_totals.idxmin(), asset_totals.min(),
    )
    return asset_pnl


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
