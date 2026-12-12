"""Seeing what the backtest is doing: a log you can switch on, and a table of every row.

Two tools, for two different questions:

- `set_logging(True)` makes every calculating function in this folder (not the
  charts or the dashboard) print one summary line saying what it just did and
  the numbers it got. With `every_trade=True`, `run_full_backtest` also prints
  one line per row with a trade, with the prices, the positions and your signal
  values on that row. `set_logging(False)` makes
  it silent again. It is off until you switch it on.
- `decision_log` gives you the same information as a table: one row per
  timestamp with the price, your signals, the target, what was held, what was
  traded and the PnL, side by side. Filter it, sort it, save it to CSV.

The printed log is built on Python's standard `logging` module. A **logger** is
a named object that code sends text messages to, and a **handler** is the
object attached to it that writes those messages somewhere (the screen, a
file). A logger matches `print` in that both produce a line of text. It
differs in that `print` always prints, and a logger with no handler prints
nothing, so the same code can run silent or verbose without being edited.
Every function here writes to the logger called `"systematic.backtest"`, and
`set_logging` attaches or removes the handler.

Each message also has a **level**, a label for how detailed it is. DEBUG is the
most detailed level, INFO is the level for normal progress messages, and
WARNING is for problems. A logger set to one level lets through messages of
that level and above. INFO and DEBUG both carry normal output from this
library. They differ in how much: there is one INFO line per function call and
one DEBUG line per row with a trade, so setting the level to INFO hides the
per-trade lines.

A decision log and a trade log (`trades.trade_log`) both list what the
strategy did. They differ in their rows: the trade log has one row per trade
and nothing in between, the decision log has one row per timestamp, including
the rows where nothing happened.

Needs: numpy, pandas and `engine.py` from this folder.
"""

from __future__ import annotations

import logging
import sys

import pandas as pd

from systematic.backtest.engine import (
    _as_frame,
    _check_prices_and_positions,
    _quiet_log,
    logger,
    run_backtest,
)

# The handlers set_logging attached, so it can take exactly those off again and
# leave alone any handler you attached yourself.
_attached_handlers: list[logging.Handler] = []


def set_logging(enabled: bool = True, every_trade: bool = False, file: str | None = None) -> None:
    """Switch the backtest log on or off.

    Why you'd use it: when a backtest gives a number you don't believe, switch
    this on and run it again. Each function tells you what it was given and
    what it worked out, so you can see which step the surprise comes from.

    Args:
        enabled: True = print the log, False = go back to silent.
        every_trade: False = one summary line per function call. True = also
            one line for every row on which `run_full_backtest` trades, with
            the values at that row. On a strategy that trades every row that is
            one line per row, so send it to a `file`.
        file: a path to also write the log to, e.g. `"backtest.log"`. The file
            is added to, not overwritten. `None` = screen only.

    Returns:
        Nothing. Call it again to change the settings: the old ones are
        replaced, not stacked.

    Note: Changing this for your data:
        If your project already has its own logging set up, skip this function,
        attach your own handler to `logging.getLogger("systematic.backtest")`
        and set that logger's level yourself. Summary lines are level INFO,
        per-trade lines are level DEBUG.

    Warning: When it breaks:
        The log slows down loops. `validation.grid_search` and
        `validation.walk_forward_backtest` call `run_backtest` and
        `performance_metrics` once per parameter set, so with logging on they
        print two lines for every parameter set. Switch it off around big searches.

    Examples:
        >>> set_logging(True)
        >>> result = run_backtest(prices, positions, cost_bps=5)
        >>> set_logging(False)
    """
    # Take off whatever an earlier call attached, so calling this twice doesn't print every line twice.
    for old_handler in _attached_handlers:
        logger.removeHandler(old_handler)
        old_handler.close()
    _attached_handlers.clear()
    if not enabled:
        # Only warnings and errors get through, and this library logs neither, so it's silent.
        logger.setLevel(logging.WARNING)
        logger.propagate = True
        return

    # sys.stdout (not the default sys.stderr) so the lines show up as normal
    # output under a notebook cell instead of in a red box.
    new_handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if file is not None:
        new_handlers.append(logging.FileHandler(file))
    for handler in new_handlers:
        # %(message)s alone: no timestamps of when the code ran, they'd only get
        # confused with the timestamps of the data.
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        _attached_handlers.append(handler)
    # DEBUG lets the per-trade lines through, INFO stops at the summaries.
    logger.setLevel(logging.DEBUG if every_trade else logging.INFO)
    # Don't also pass the lines up to the root logger, or a notebook that has
    # logging configured would show them twice.
    logger.propagate = False


def decision_log(
    prices: pd.Series | pd.DataFrame,
    positions: pd.Series | pd.DataFrame,
    signals: pd.Series | pd.DataFrame | None = None,
    cost_bps: float = 0.0,
    max_position: float | None = None,
    only_trades: bool = False,
) -> pd.DataFrame:
    """Everything the backtest knew and did on every row, in one table.

    Why you'd use it: to check a strategy row by row. Pick a row where it
    traded and read across: what was the price, what did the signal say, what
    did it want to hold, what did it trade, and what did that row make. If the
    trade doesn't follow from the signal on that same row, the strategy has a
    bug.

    Args:
        prices: a Series (one asset) or DataFrame (one column per asset) of
            prices with no NaNs.
        positions: target units to hold, same shape as `prices`, as in
            `run_backtest`.
        signals: optional. Whatever your strategy looked at to decide, with
            the same index as `prices`: a Series (e.g. a z-score) or a
            DataFrame with one column per signal. NaNs are fine (warm-up rows).
            A signal's name can't start with `price_`, `target_`, `held_` or
            `traded_`, because those mark the log's own columns.
        cost_bps: cost per trade in basis points (hundredths of a percent of
            the traded value), as in `run_backtest`.
        max_position: per-asset unit limit, as in `run_backtest`.
        only_trades: True = keep only the rows where at least one asset traded.

    Returns:
        A DataFrame with the same index as `prices`. For each asset `X` it has
        the columns `price_X`, `target_X` (units wanted, after the position
        limit), `held_X` (units held coming into the row, which earned this
        row's price move) and `traded_X` (units bought, negative for sold).
        Then one column per signal, then the totals from `run_backtest`:
        `gross_pnl`, `cost`, `pnl` and `equity`. For one asset passed as a
        Series, `X` is the Series' name, or `asset` if it has none.

    Note: Changing this for your data:
        Save it with `decision_log(...).to_csv("log.csv")` to open it in a
        spreadsheet. With many assets the table is wide: pick the columns of
        one asset with `log.filter(like="_OAK")`.

    Warning: When it breaks:
        `held_X` on a row is the target of the row BEFORE, because that is
        what earned this row's price move. `target_X` and `pnl` on the same
        row are not cause and effect: `pnl` comes from a price move that
        happened before `target_X` was decided. The PnL of a target shows up
        on the NEXT row.

    Examples:
        >>> log = decision_log(prices, positions, signals=spread_zscore, only_trades=True)
        >>> log.head(10)
    """
    _check_prices_and_positions(prices, positions)
    if signals is not None:
        if not isinstance(signals, (pd.Series, pd.DataFrame)):
            raise ValueError(f"signals must be a pandas Series or DataFrame, got {type(signals).__name__}")
        if not signals.index.equals(prices.index):
            raise ValueError("signals must have the same index (rows) as prices")
    # The totals come from the real backtest, so this table can never disagree with it.
    with _quiet_log():
        result = run_backtest(prices, positions, cost_bps, max_position)

    asset_name = prices.name if isinstance(prices, pd.Series) and prices.name is not None else "asset"
    price_table = _as_frame(prices).astype(float).rename(columns={"asset": asset_name})
    target_units = _as_frame(positions).astype(float).rename(columns={"asset": asset_name})
    # The log's columns are named after the assets as text ("price_OAK"). Two assets
    # that print the same (the number 1 and the text "1") would overwrite each other.
    if len({str(asset) for asset in price_table.columns}) < price_table.shape[1]:
        raise ValueError("two assets have names that print the same (like 1 and '1'): rename one of them")
    if max_position is not None:
        target_units = target_units.clip(lower=-max_position, upper=max_position)
    # Adding 0.0 turns "minus zero" (what -1.5 * 0 gives) into plain zero, so the table doesn't show "-0".
    target_units = target_units + 0.0
    # Same one-row shift as run_backtest.
    held_units = target_units.shift(1).fillna(0.0)
    units_traded = target_units - held_units

    columns = {}
    for asset in price_table.columns:
        columns[f"price_{asset}"] = price_table[asset]
        columns[f"target_{asset}"] = target_units[asset]
        columns[f"held_{asset}"] = held_units[asset]
        columns[f"traded_{asset}"] = units_traded[asset]
    if signals is not None:
        # A Series with no name becomes a column called "signal".
        if isinstance(signals, pd.Series):
            signals = signals.to_frame(name="signal" if signals.name is None else signals.name)
        for signal_name in signals.columns:
            # The four prefixes mark the per-asset columns. A signal called "traded_volume"
            # would be read as "units traded of the asset called volume".
            looks_like_asset_column = str(signal_name).startswith(("price_", "target_", "held_", "traded_"))
            if looks_like_asset_column or str(signal_name) in columns or str(signal_name) in result.columns:
                raise ValueError(
                    f"signal column {signal_name!r} has the name of a log column, or starts with price_, "
                    "target_, held_ or traded_: rename it"
                )
            columns[str(signal_name)] = signals[signal_name]
    for total in ("gross_pnl", "cost", "pnl", "equity"):
        columns[total] = result[total]
    log = pd.DataFrame(columns, index=price_table.index)

    if only_trades:
        log = log[(units_traded != 0).any(axis=1)]
    logger.info("decision_log: %d rows x %d columns%s", len(log), log.shape[1], " (trade rows only)" if only_trades else "")
    return log


def log_every_trade(log: pd.DataFrame) -> None:
    """Write one line to the log for every row of a `decision_log` where something traded.

    Why you'd use it: to read the trades of a decision log as text lines, one
    per row with a trade, for example in a log file. `run_full_backtest` calls
    it for you.

    Args:
        log: a table from `decision_log`.

    Returns:
        Nothing. The lines go to the log (level DEBUG), so they are only
        printed after `set_logging(True, every_trade=True)`.

    Note: Changing this for your data:
        Each line shows every column of the row that isn't a `held_` column.
        Drop the columns you don't want to read before passing the table in.

    Warning: When it breaks:
        One line per trade row. A strategy that rebalances every row prints
        the whole dataset.

    Examples:
        >>> set_logging(True, every_trade=True)
        >>> log_every_trade(decision_log(prices, positions, signals=spread_zscore))
    """
    # If per-trade lines are switched off, stop here and skip building the text of every line.
    if not logger.isEnabledFor(logging.DEBUG):
        return
    traded_columns = [column for column in log.columns if column.startswith("traded_")]
    shown_columns = [column for column in log.columns if not column.startswith("held_")]
    trade_rows = log[(log[traded_columns] != 0).any(axis=1)]
    for time, row in trade_rows[shown_columns].iterrows():
        # .6g = at most 6 significant digits. Anything that isn't a number is printed as it is.
        values = ", ".join(
            f"{column}={value:.6g}" if isinstance(value, float) else f"{column}={value}" for column, value in row.items()
        )
        logger.debug("%s | %s", time, values)
