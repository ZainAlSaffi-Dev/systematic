"""Scoring a PnL series: Sharpe, drawdown, hit rate.

Every function here takes a Series of PnL per row and nothing else, so it works
on PnL from any source: `run_backtest`, `validation.walk_forward_backtest`, or
your own simulator.

Needs: numpy and pandas. Nothing else from this library.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

# Same log as the rest of this folder. Silent until set_logging(True) (see logs.py).
logger = logging.getLogger("systematic.backtest")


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

    metrics = {
        "total_pnl": float(pnl.sum()),
        "mean_pnl": float(mean_pnl),
        "std_pnl": float(std_pnl),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_drawdown),
        "hit_rate": float(hit_rate),
        "n_periods": len(pnl),
    }
    logger.info(
        "performance_metrics: %d rows -> total %.6g, sharpe %.3f, max drawdown %.6g, hit rate %.1f%%",
        metrics["n_periods"], metrics["total_pnl"], metrics["sharpe"], metrics["max_drawdown"],
        100 * metrics["hit_rate"],
    )
    return metrics
