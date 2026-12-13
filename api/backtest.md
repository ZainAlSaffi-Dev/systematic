# `systematic.backtest`

```python
"""Turning positions into profit and loss, checking how much of it is luck, and seeing what happened.

A **backtest** replays your strategy on old prices: at every row you say what
you want to hold, and we work out what you would have made or lost. It is done
in a few lines of pandas (a "vectorised" backtest: no Python loop over time,
just whole-column maths).

Every function here follows these rules:

- `prices` is a Series (one asset) or a DataFrame (one column per asset).
- `positions` has the same shape and says how many **units** you *want* to
  hold at each row (+10 = long 10, -10 = short 10). It's the output of your
  strategy function.
- PnL (profit and loss) is in money, not percent. We never compound.

This is a folder of small files, one job each. Everything is imported here, so
`backtest.run_backtest(...)` works whichever file the function lives in:

| File | What it does | Main functions |
|---|---|---|
| `engine.py` | Books the PnL. Everything else is built on it. | `run_backtest`, `per_asset_pnl`, `perfect_foresight_positions` |
| `metrics.py` | Scores a PnL series. | `performance_metrics` |
| `bootstrap.py` | Measures how much of the result could come from luck. | `block_bootstrap`, `bootstrap_sharpe_ci`, `paired_bootstrap`, `monte_carlo_backtest` |
| `trades.py` | Lists what the strategy traded. | `trade_log`, `round_trips` |
| `logs.py` | Shows what happened row by row. | `set_logging`, `decision_log` |
| `charts.py` | Draws one interactive chart per function. | `equity_chart`, `trades_chart`, `asset_pnl_chart`, ... |
| `dashboard.py` | Puts every chart on one page with tabs. | `save_dashboard`, `show_dashboard` |
| `report.py` | Runs all of the above in one call. | `run_full_backtest`, `report_from_pnl` |

The short way to use it:

    report = backtest.run_full_backtest(prices, positions, signals=my_signal, cost_bps=5)
    backtest.save_dashboard(report, "backtest.html", open_browser=True)

Each file says at the top which other files it needs. If your data doesn't fit
`run_full_backtest`, copy the files you can use into your own project and call
their functions one at a time.
"""

from systematic.backtest import charts
from systematic.backtest.bootstrap import (
    block_bootstrap,
    bootstrap_sharpe_ci,
    choose_block_length,
    monte_carlo_backtest,
    paired_bootstrap,
)
from systematic.backtest.dashboard import (
    build_dashboard,
    save_dashboard,
    show_dashboard,
)
from systematic.backtest.engine import (
    per_asset_pnl,
    perfect_foresight_positions,
    run_backtest,
)
from systematic.backtest.logs import decision_log, log_every_trade, set_logging
from systematic.backtest.metrics import performance_metrics
from systematic.backtest.report import report_from_pnl, run_full_backtest
from systematic.backtest.trades import round_trips, trade_log

# The names `from systematic.backtest import *` gives you, and the ones meant to be used from outside.
__all__ = [
    "block_bootstrap",
    "bootstrap_sharpe_ci",
    "build_dashboard",
    "charts",
    "choose_block_length",
    "decision_log",
    "log_every_trade",
    "monte_carlo_backtest",
    "paired_bootstrap",
    "per_asset_pnl",
    "perfect_foresight_positions",
    "performance_metrics",
    "report_from_pnl",
    "round_trips",
    "run_backtest",
    "run_full_backtest",
    "save_dashboard",
    "set_logging",
    "show_dashboard",
    "trade_log",
]
```

## The short way: everything in one call

```python
from systematic import backtest, signals

# prices: one column per asset. spread: a Series you built from them.
# my_strategy: your function that turns prices into target positions.
spread_zscore = signals.zscore(spread, window=50)
positions = my_strategy(prices)

report = backtest.run_full_backtest(prices, positions, signals=spread_zscore, cost_bps=5)
backtest.save_dashboard(report, "backtest.html", signal_levels=[-2, 2], open_browser=True)
```

`report` is a dict of plain pandas tables (`result`, `trades`, `round_trips`, `asset_pnl`, `log`, and the inputs `prices`, `positions` and `signals`) and three dicts of numbers (`metrics`, `sharpe_interval`, `settings`). The dashboard is one web page with a tab per topic.

To see what each step is doing while it runs, switch the log on first:

```python
backtest.set_logging(True)                    # one line per function call
backtest.set_logging(True, every_trade=True)  # plus one line per row with a trade, with the values at that row
backtest.set_logging(False)                   # silent again
```

## When your data doesn't fit

Every file in the folder does one job and every function takes plain pandas objects, so you can use only the pieces your data can fill:

| You have | Use |
|---|---|
| Prices and target positions | `run_full_backtest`, then `save_dashboard` |
| Only a PnL series (from `validation.walk_forward_backtest`, which refits the strategy on a rolling window, or from another simulator) | `report_from_pnl`, then `save_dashboard`, or one of `charts.equity_chart`, `charts.period_pnl_chart`, `charts.pnl_histogram`, `charts.rolling_sharpe_chart` |
| Prices and your own table of fills | `charts.trades_chart(price, trades)` with columns `time`, `side`, `units`, `price` |
| PnL per asset from somewhere else | `charts.asset_pnl_chart` and `charts.asset_totals_chart` |
| A report you built yourself | `build_dashboard({"result": ..., "trades": ..., "prices": ...})`, which draws the tabs it has data for. Only `result` is required |

Each file says at the top which other files it needs, so you can copy only those into your own project.

## Booking PnL: `engine.py`

```python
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
```

## Scoring: `metrics.py`

```python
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
```

## Trades and round trips: `trades.py`

```python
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
```

## The log: `logs.py`

```python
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
```

## Everything in one call: `report.py`

```python
"""The whole backtest in one call: PnL, metrics, trades, round trips, per-asset PnL and the log.

`run_full_backtest` runs every piece in this folder and puts the results in one
dict. Hand that dict to `dashboard.save_dashboard` or `dashboard.show_dashboard`
to see all of it as interactive charts.

It is a convenience, not a requirement. Each piece is its own function in its
own file, so when your data doesn't fit this function (you only have a PnL
series, or fills from an exchange instead of target positions), call the pieces
you can use and build the dict yourself. `report_from_pnl` is the smallest
example: it makes a report from nothing but PnL.

Needs: every other file in this folder except `charts.py` and `dashboard.py`.
"""

from __future__ import annotations

import pandas as pd

from systematic.backtest.bootstrap import bootstrap_sharpe_ci
from systematic.backtest.engine import logger, per_asset_pnl, run_backtest
from systematic.backtest.logs import decision_log, log_every_trade
from systematic.backtest.metrics import performance_metrics
from systematic.backtest.trades import round_trips, trade_log


def _sharpe_interval(pnl: pd.Series, periods_per_year: float) -> dict | None:
    """`bootstrap_sharpe_ci` with a number of resamples that fits in memory, or None on very long data."""
    # The bootstrap holds n_samples copies of the PnL at once. 1000 copies is the
    # usual number, but on long data that is a lot of memory, so use fewer.
    # ponytail (a known limit): at most about 5 million numbers in memory at once. Past
    # 50,000 rows that leaves under 100 resamples, too few for a 95% interval, so there
    # is no interval at all. Call bootstrap_sharpe_ci yourself on a machine with the memory.
    if len(pnl) > 50_000:
        return None
    n_samples = min(1000, 5_000_000 // len(pnl))
    return bootstrap_sharpe_ci(pnl, n_samples=n_samples, periods_per_year=periods_per_year)


def run_full_backtest(
    prices: pd.Series | pd.DataFrame,
    positions: pd.Series | pd.DataFrame,
    signals: pd.Series | pd.DataFrame | None = None,
    cost_bps: float = 0.0,
    max_position: float | None = None,
    periods_per_year: float = 252,
) -> dict:
    """Run the backtest and everything that explains it, and return it all in one dict.

    Why you'd use it: `run_backtest` answers "did it make money". This answers
    the questions that come straight after: where did it trade, which asset
    made the money, how did each trade work out, how sure is the Sharpe ratio.
    The dict it returns is what the dashboard draws.

    The accounting is `run_backtest`, unchanged: the target on row $t$ is
    bought at row $t$'s price and earns the move to row $t+1$.

    Args:
        prices: a Series (one asset) or DataFrame (one column per asset) of
            prices with no NaNs.
        positions: target units to hold, same shape as `prices`. The output of
            your strategy function.
        signals: optional. Whatever your strategy looked at to decide (a
            z-score, a spread, a forecast), with the same index as `prices`:
            a Series, or a DataFrame with one column per signal. It doesn't
            change any number. It is shown next to the trades in the log and
            the dashboard so you can check each trade against it.
        cost_bps: cost per trade in basis points of the traded value, as in
            `run_backtest`. One basis point is one hundredth of one percent,
            so 5 means 0.05% of the value traded.
        max_position: per-asset unit limit, as in `run_backtest`.
        periods_per_year: rows in a year, for the Sharpe ratio, as in
            `performance_metrics`.

    Returns:
        A dict with:
        `result`: the `run_backtest` table (`gross_pnl`, `cost`, `pnl`,
        `equity`, `turnover` per row). `turnover` is the value traded on the
        row: units bought or sold times the price, added up over assets.
        `metrics`: the `performance_metrics` dict of `result["pnl"]`.
        `sharpe_interval`: the `bootstrap_sharpe_ci` dict. Its `ci_low` and
        `ci_high` are a 95% bootstrap interval: the Sharpe ratio was
        recomputed on up to 1000 resampled copies of the PnL (fewer on long
        data), and 95% of those Sharpes fell between the two numbers. It is
        `None` when there are more than 50,000 rows, because the resampling
        would need too much memory.
        `trades`: the `trade_log` table, one row per trade.
        `round_trips`: the `round_trips` table, one row per entry-to-exit trade.
        `asset_pnl`: net PnL per row of each asset, one column per asset.
        `log`: the `decision_log` table, one row per timestamp.
        `prices`, `positions` (after the position limit) and `signals`: the
        inputs, as DataFrames, for the charts. `signals` is `None` if you
        passed none.
        `settings`: `cost_bps`, `max_position` and `periods_per_year`.

    Note: Changing this for your data:
        Every key except `result` is optional for the dashboard. If one of
        the pieces doesn't fit your data, build the dict from the pieces that
        do: for example `{"result": my_result, "trades": my_fills}`, with your
        own table of fills in the `trade_log` columns. Add `prices` (one
        column per asset) to also get the chart of the trades on the price.
        The dashboard leaves out the tabs it has no data for.

    Warning: When it breaks:
        It keeps a table with a few columns per asset and one row per
        timestamp (`log`), so on many assets with a row for every price
        update (tick data) it uses a lot of memory. Run it on one day, or call `run_backtest` alone.

    Examples:
        >>> report = run_full_backtest(prices, positions, signals=spread_zscore, cost_bps=5)
        >>> report["metrics"]["sharpe"]
        >>> save_dashboard(report, "backtest.html")
    """
    # Step 1: the PnL. This also checks the inputs, so the steps below receive checked inputs.
    result = run_backtest(prices, positions, cost_bps, max_position)

    # Step 2: the row-by-row table, and one log line per trade if you asked for that
    # with set_logging(True, every_trade=True).
    log = decision_log(prices, positions, signals, cost_bps, max_position)
    log_every_trade(log)

    # Step 3: score it, and work out how much the Sharpe could move by luck alone.
    metrics = performance_metrics(result["pnl"], periods_per_year)
    sharpe_interval = _sharpe_interval(result["pnl"], periods_per_year)

    # Step 4: what it traded, and how each trade worked out.
    trades = trade_log(prices, positions, cost_bps, max_position)
    trips = round_trips(prices, positions, cost_bps, max_position)

    # Step 5: PnL per asset. With one asset that's just the total, under the asset's name.
    if isinstance(prices, pd.DataFrame):
        asset_pnl = per_asset_pnl(prices, positions, cost_bps, max_position)
        price_table, target_table = prices, positions
    else:
        asset_name = "asset" if prices.name is None else prices.name
        asset_pnl = result["pnl"].to_frame(name=asset_name)
        price_table, target_table = prices.to_frame(name=asset_name), positions.to_frame(name=asset_name)
    if max_position is not None:
        target_table = target_table.clip(lower=-max_position, upper=max_position)
    if isinstance(signals, pd.Series):
        signals = signals.to_frame(name="signal" if signals.name is None else signals.name)

    logger.info(
        "run_full_backtest: done. total pnl %.6g, sharpe %.3f, %d trades, %d round trips",
        metrics["total_pnl"], metrics["sharpe"], len(trades), len(trips),
    )
    return {
        "result": result,
        "metrics": metrics,
        "sharpe_interval": sharpe_interval,
        "trades": trades,
        "round_trips": trips,
        "asset_pnl": asset_pnl,
        "log": log,
        "prices": price_table.astype(float),
        "positions": target_table.astype(float),
        "signals": signals,
        "settings": {"cost_bps": cost_bps, "max_position": max_position, "periods_per_year": periods_per_year},
    }


def report_from_pnl(pnl: pd.Series, periods_per_year: float = 252) -> dict:
    """Make a dashboard report from a PnL series and nothing else.

    Why you'd use it: sometimes PnL is all you have. It came out of
    `validation.walk_forward_backtest`, out of an exchange simulator, or out
    of a spreadsheet, and there are no prices or positions to go with it. You
    still get the equity curve, the drawdown, the metrics and the risk charts.

    Args:
        pnl: a Series of PnL per row. Not cumulative: one row's profit, not
            the running total. No NaNs.
        periods_per_year: rows in a year, for the Sharpe ratio, as in
            `performance_metrics`.

    Returns:
        A dict with `result` (a table with `pnl` and `equity`), `metrics`,
        `sharpe_interval` (`None` above 50,000 rows) and `settings`. It has none of the trade or
        per-asset keys, so the dashboard shows only the tabs that need PnL.

    Note: Changing this for your data:
        If you also have a table of fills, add it under the `trades` key with
        the `trade_log` columns and the dashboard will list it. Add the prices
        under `prices` (one column per asset) and it also draws them.

    Warning: When it breaks:
        PnL that is already net of costs can't be split back into gross and
        cost, so the cost charts are left out.

    Examples:
        >>> walk = validation.walk_forward_backtest(my_strategy, {"window": [20, 50]}, prices, 500, 100)
        >>> save_dashboard(report_from_pnl(walk["pnl"]), "walk_forward.html")
    """
    metrics = performance_metrics(pnl, periods_per_year)  # also checks pnl
    pnl = pd.Series(pnl, dtype=float)
    return {
        "result": pd.DataFrame({"pnl": pnl, "equity": pnl.cumsum()}),
        "metrics": metrics,
        "sharpe_interval": _sharpe_interval(pnl, periods_per_year),
        "settings": {"periods_per_year": periods_per_year},
    }
```

## Charts: `charts.py`

```python
"""Interactive charts of a backtest, one function per chart.

Every function takes plain pandas objects (a PnL Series, a price Series, the
table from `trade_log`...) and gives back a plotly **Figure**: a chart that is
drawn by the web browser, so you can zoom, pan and hover over it (rest the
mouse pointer on a point) to read values. It matches a matplotlib chart (the kind the lectures draw) in what it
shows. It differs in that a matplotlib chart is a fixed image and a plotly
Figure responds to the mouse. In a notebook, `figure.show()` draws it.
`figure.write_html("chart.html")` saves it as a web page.

None of them needs a full backtest. If all you have is a PnL series, the PnL
charts work. If you have prices and a list of fills from somewhere else, the
trades chart works. Pick the ones your data can fill.

Colours mean the same thing on every chart: blue is a buy, a gain or the
after-cost line, red is a sell, a loss or a drawdown, grey is the before-cost
comparison, orange is costs.

Every plotly chart has a small toolbar in its top right corner. One of its
buttons, "Share chart", uploads the chart and the data in it to Plotly's
servers. The dashboard removes that button. On a chart you draw yourself,
remove it by passing the settings below: `figure.show(config=CHART_CONFIG)`
or `figure.write_html("chart.html", config=CHART_CONFIG)`.

Needs: numpy, pandas and plotly. Nothing else from this library, so this file
can be copied into another project on its own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Colours and layout shared by every chart
# ---------------------------------------------------------------------------

GAIN_COLOUR = "#257de0"     # blue: buys, gains, PnL after costs
LOSS_COLOUR = "#ec4647"     # red: sells, losses, drawdowns
MUTED_COLOUR = "#9c9c9c"    # grey: the comparison line, and assets past the eighth
COST_COLOUR = "#f47230"     # orange: costs
TEXT_COLOUR = "#191919"
LABEL_COLOUR = "#666666"
GRID_COLOUR = "#e7e7e7"
AXIS_COLOUR = "#c2c2c2"
# One colour per asset, handed out in column order. The order is chosen so that
# neighbours are still different for colour-blind readers. Only 8: past that,
# colours get too close to tell apart, so the remaining assets are drawn in grey.
ASSET_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# Settings for drawing a chart: resize with the window, no plotly logo, and no
# "Share chart" button (it would upload the chart and its data to Plotly's servers).
CHART_CONFIG = {"responsive": True, "displaylogo": False, "modeBarButtonsToRemove": ["sendChartToCloud"]}


def _asset_colour(asset_number: int) -> str:
    """The colour of the asset in column `asset_number`: its own for the first 8, grey after that."""
    return ASSET_COLOURS[asset_number] if asset_number < len(ASSET_COLOURS) else MUTED_COLOUR


def _finish(figure: go.Figure, title: str, height: int) -> go.Figure:
    """Give a figure the shared look: title top left, faint grid, hover that reads every line at once."""
    figure.update_layout(
        title={"text": title, "x": 0.01, "xanchor": "left", "font": {"size": 15, "color": TEXT_COLOUR}},
        font={"family": "system-ui, -apple-system, 'Segoe UI', sans-serif", "size": 12, "color": LABEL_COLOUR},
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=height,
        margin={"l": 70, "r": 20, "t": 60, "b": 40},
        # "x unified": hovering shows one box with the value of every line at that x.
        hovermode="x unified",
        legend={"orientation": "h", "x": 1, "xanchor": "right", "y": 1.02, "yanchor": "bottom"},
        barcornerradius=3,
    )
    figure.update_xaxes(showgrid=False, linecolor=AXIS_COLOUR, ticks="outside", tickcolor=AXIS_COLOUR)
    figure.update_yaxes(gridcolor=GRID_COLOUR, zerolinecolor=AXIS_COLOUR, zerolinewidth=1)
    return figure


def _thin(series: pd.Series, max_points: int) -> pd.Series:
    """Keep at most about `max_points` evenly spaced rows of a series, so the chart stays fast."""
    if len(series) <= max_points:
        return series
    # ponytail (a known limit): only every step-th row is drawn, so a spike between two kept rows does not show.
    # The numbers in the metrics are exact. Raise max_points to see every row.
    step = int(np.ceil(len(series) / max_points))
    # Always keep the last row, so the line ends at the final value.
    kept_rows = np.unique(np.append(np.arange(0, len(series), step), len(series) - 1))
    return series.iloc[kept_rows]


def _only_changes(series: pd.Series) -> pd.Series:
    """Keep the rows where a step line changes level, plus the first and last row.

    A position is a step function: it keeps one value until the next trade,
    then jumps to a new one. Drawing only the rows where it jumps gives exactly
    the same picture with far fewer points.
    """
    if len(series) == 0:
        return series
    values = series.to_numpy()
    changed = np.append(True, values[1:] != values[:-1])
    changed[-1] = True
    return series[changed]


def _by_period(values: pd.Series, max_bars: int = 60) -> tuple[pd.Series, str]:
    """Add a per-row series up into at most `max_bars` periods, and say what one period is."""
    if isinstance(values.index, pd.DatetimeIndex) and values.index.is_monotonic_increasing:
        # Try calendar periods from short to long and take the first one that fits.
        for frequency, period_name in (("h", "hour"), ("D", "day"), ("W", "week"), ("MS", "month"), ("YS", "year")):
            totals = values.resample(frequency).sum()
            # Drop empty periods (nights, weekends) so they don't show up as gaps of zero.
            totals = totals[values.resample(frequency).count() > 0]
            if len(totals) <= max_bars:
                return totals, period_name
    # No dates to go by: cut the rows into equal blocks and label each by its first row.
    block_length = max(1, int(np.ceil(len(values) / max_bars)))
    block_number = np.arange(len(values)) // block_length
    totals = values.groupby(block_number).sum()
    first_labels = values.index[::block_length].astype(str)
    if not first_labels.is_unique:
        # Repeated index labels (a clock that restarts every day) would give two bars the
        # same label, and the chart would draw them on top of each other. Label the
        # blocks by row number in that case.
        first_labels = pd.Index([f"row {start}" for start in range(0, len(values), block_length)])
    totals.index = first_labels
    return totals, f"block of {block_length} rows"


# ---------------------------------------------------------------------------
# PnL charts: all they need is a Series of PnL per row
# ---------------------------------------------------------------------------


def equity_chart(pnl: pd.Series, gross_pnl: pd.Series | None = None, max_points: int = 5000) -> go.Figure:
    """The equity curve on top, and how far it is below its best so far underneath.

    Why you'd use it: it's the first chart to look at. The top panel shows
    whether the money came steadily or in one jump. The bottom panel is the
    **drawdown**: equity minus its highest point so far, so it is zero at a
    new high and negative everywhere else. It shows how deep and how long the
    losing stretches were. The `max_drawdown` number in `performance_metrics`
    is the lowest point of this panel, written as a positive number.

    Args:
        pnl: PnL per row after costs, e.g. `run_backtest(...)["pnl"]`. Not
            cumulative: the chart adds it up.
        gross_pnl: optional PnL per row before costs. Drawn as a grey line so
            the gap between the two lines is the cost you paid so far.
        max_points: the most points drawn per line. Longer series are thinned
            to evenly spaced rows. Bigger = more detail, slower chart.

    Returns:
        A plotly Figure with two panels that zoom together.

    Note: Changing this for your data:
        Works on any PnL series, including the out-of-sample PnL from
        `validation.walk_forward_backtest(...)["pnl"]`: PnL only from rows the
        strategy's parameters were not chosen on, joined end to end across the
        test windows.

    Warning: When it breaks:
        On a thinned series the drawn drawdown can miss the single worst row.
        The exact number is `performance_metrics(pnl)["max_drawdown"]`.

    Examples:
        >>> result = run_backtest(prices, positions, cost_bps=5)
        >>> equity_chart(result["pnl"], result["gross_pnl"]).show()
    """
    equity = pnl.cumsum()
    # Highest equity so far, but never below 0: equity starts at 0, so 0 is a peak too.
    running_peak = equity.cummax().clip(lower=0.0)
    drawdown = _thin(equity - running_peak, max_points)
    equity = _thin(equity, max_points)

    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.06)
    if gross_pnl is not None:
        gross_equity = _thin(gross_pnl.cumsum(), max_points)
        figure.add_trace(go.Scatter(
            x=gross_equity.index, y=gross_equity, name="Before costs", line={"color": MUTED_COLOUR, "width": 1.5},
        ), row=1, col=1)
    figure.add_trace(go.Scatter(
        x=equity.index, y=equity, name="After costs", line={"color": GAIN_COLOUR, "width": 2},
    ), row=1, col=1)
    figure.add_trace(go.Scatter(
        x=drawdown.index, y=drawdown, name="Drawdown", line={"color": LOSS_COLOUR, "width": 1},
        fill="tozeroy", fillcolor="rgba(236, 70, 71, 0.25)", showlegend=False,
    ), row=2, col=1)
    figure.update_yaxes(title_text="PnL so far", row=1, col=1)
    figure.update_yaxes(title_text="Below the peak", row=2, col=1)
    return _finish(figure, "Equity curve and drawdown", height=520)


def period_pnl_chart(pnl: pd.Series, max_bars: int = 60) -> go.Figure:
    """PnL added up per day, week or month: one bar each, blue for a gain and red for a loss.

    Why you'd use it: to see whether the profit is spread over many periods or
    comes from two or three of them. A strategy whose whole profit is one bar
    has been lucky once.

    Args:
        pnl: PnL per row.
        max_bars: the most bars to draw. With a date index it picks the
            shortest of hour, day, week, month or year that fits. Without
            dates it cuts the rows into this many equal blocks.

    Returns:
        A plotly Figure with one bar per period.

    Note: Changing this for your data:
        For a fixed period, add it up yourself, e.g.
        `period_pnl_chart(pnl.resample("D").sum())` on a date index.

    Warning: When it breaks:
        Blocks of rows are not calendar periods. If your rows are unevenly
        spaced in time, one block can cover a quiet week and the next a
        single busy hour.

    Examples:
        >>> period_pnl_chart(result["pnl"]).show()
    """
    totals, period_name = _by_period(pnl, max_bars)
    figure = go.Figure(go.Bar(
        x=totals.index, y=totals, name="PnL", marker_color=np.where(totals >= 0, GAIN_COLOUR, LOSS_COLOUR),
    ))
    figure.update_yaxes(title_text=f"PnL per {period_name}")
    if not isinstance(totals.index, pd.DatetimeIndex):
        # Block labels are text: don't let plotly try to read them as numbers or dates.
        figure.update_xaxes(type="category", nticks=10)
    return _finish(figure, f"PnL per {period_name}", height=340)


def pnl_histogram(pnl: pd.Series, n_bins: int = 60) -> go.Figure:
    """How often each size of gain or loss happened, over the rows that had any PnL.

    Why you'd use it: the Sharpe ratio uses only the average and the standard
    deviation of PnL, so it reads the same for a symmetric bell-shaped spread
    (a normal distribution) and for one with a long left **tail**, meaning a
    few rare losses far bigger than the rest. This chart shows which of the
    two you have.

    Args:
        pnl: PnL per row.
        n_bins: how many bars to split the range into. Bigger = finer detail,
            noisier shape.

    Returns:
        A plotly Figure. Rows with exactly zero PnL (the strategy was flat)
        are left out. Left in, they make one bar at zero that is far taller
        than the rest, and every other bar becomes too short to read.

    Note: Changing this for your data:
        To look at round trips instead of rows, pass their PnL:
        `pnl_histogram(round_trips(prices, positions)["pnl"])`.

    Warning: When it breaks:
        With only a few dozen non-zero rows the shape is noise.

    Examples:
        >>> pnl_histogram(result["pnl"]).show()
    """
    active_rows = pnl[pnl != 0]
    figure = go.Figure(go.Histogram(x=active_rows, nbinsx=n_bins, name="Rows", marker_color=GAIN_COLOUR))
    # A line at zero, to see at a glance how much of the shape is on the losing side.
    figure.add_vline(x=0, line_color=AXIS_COLOUR, line_width=1)
    figure.update_xaxes(title_text="PnL of one row")
    figure.update_yaxes(title_text="Number of rows")
    figure.update_layout(bargap=0.05)
    title = f"Spread of PnL per row ({len(active_rows):,} rows, {len(pnl) - len(active_rows):,} flat rows left out)"
    return _finish(figure, title, height=340)


def rolling_sharpe_chart(
    pnl: pd.Series, window: int | None = None, periods_per_year: float = 252, max_points: int = 5000
) -> go.Figure:
    """The Sharpe ratio of the last `window` rows, recomputed at every row.

    Why you'd use it: one Sharpe number for the whole backtest hides whether
    the strategy worked all the way through. If this line is high in the
    first half and sits around zero in the second, the strategy stopped
    making money partway through.

    Args:
        pnl: PnL per row.
        window: rows in each Sharpe. Bigger = smoother line, slower to show a
            change. `None` = a tenth of the data, at least 20 rows.
        periods_per_year: rows in a year, as in `performance_metrics`.
        max_points: the most points drawn. Longer series are thinned.

    Returns:
        A plotly Figure. The first `window - 1` rows have no value yet.

    Note: Changing this for your data:
        For daily data, `window=63` is about three months and `window=252` a year.

    Warning: When it breaks:
        A short window on a strategy that is flat most of the time gives large
        swings: a window with two trades in it has a Sharpe that means nothing.

    Examples:
        >>> rolling_sharpe_chart(result["pnl"], window=100).show()
    """
    if window is None:
        window = min(len(pnl), max(20, len(pnl) // 10))
    if not 2 <= window <= len(pnl):
        raise ValueError(f"window must be between 2 and the number of rows ({len(pnl)}), got {window}")
    rolling = pnl.rolling(window)
    # Same convention as performance_metrics: mean / std * sqrt(rows in a year).
    # A window where PnL never moved has std 0: call its Sharpe 0 instead of dividing by 0.
    rolling_std = rolling.std(ddof=1)
    sharpe = (rolling.mean() / rolling_std.where(rolling_std > 0) * np.sqrt(periods_per_year)).fillna(0.0)
    sharpe = _thin(sharpe.iloc[window - 1:], max_points)
    figure = go.Figure(go.Scatter(x=sharpe.index, y=sharpe, name="Sharpe", line={"color": GAIN_COLOUR, "width": 2}))
    figure.update_yaxes(title_text="Annualised Sharpe")
    return _finish(figure, f"Sharpe ratio over the last {window:,} rows", height=340)


def cost_chart(result: pd.DataFrame, max_points: int = 5000, max_bars: int = 60) -> go.Figure:
    """What costs took out of the PnL, and how much was traded to get there.

    Why you'd use it: most strategies that make money before costs lose money
    after them. The top panel puts the before-cost PnL, the after-cost PnL and the
    costs paid so far on one scale. The bottom panel shows when the trading
    happened.

    Args:
        result: the table from `run_backtest`, with columns `gross_pnl`,
            `cost`, `pnl` and `turnover`. `turnover` is the value traded on
            each row: units bought or sold times the price, added up over
            assets. It is the amount the cost is charged on.
        max_points: the most points drawn per line.
        max_bars: the most bars in the turnover panel (see `period_pnl_chart`).

    Returns:
        A plotly Figure with two panels.

    Note: Changing this for your data:
        Rerun the backtest with a few values of `cost_bps` and compare the
        charts to find the cost level at which the strategy stops making money.

    Warning: When it breaks:
        With `cost_bps=0` the cost line is flat at zero and the two PnL lines
        sit on top of each other. That is a backtest with no costs, not a
        strategy that trades for free.

    Examples:
        >>> cost_chart(run_backtest(prices, positions, cost_bps=5)).show()
    """
    figure = make_subplots(rows=2, cols=1, row_heights=[0.65, 0.35], vertical_spacing=0.12)
    lines = (
        ("Before costs", result["gross_pnl"].cumsum(), MUTED_COLOUR),
        ("After costs", result["pnl"].cumsum(), GAIN_COLOUR),
        ("Costs paid so far", result["cost"].cumsum(), COST_COLOUR),
    )
    for name, values, colour in lines:
        values = _thin(values, max_points)
        figure.add_trace(go.Scatter(x=values.index, y=values, name=name, line={"color": colour, "width": 2}), row=1, col=1)
    turnover, period_name = _by_period(result["turnover"], max_bars)
    figure.add_trace(go.Bar(
        x=turnover.index, y=turnover, name="Value traded", marker_color=COST_COLOUR, showlegend=False,
    ), row=2, col=1)
    if not isinstance(turnover.index, pd.DatetimeIndex):
        figure.update_xaxes(type="category", nticks=10, row=2, col=1)
    figure.update_yaxes(title_text="Money so far", row=1, col=1)
    figure.update_yaxes(title_text=f"Value traded per {period_name}", row=2, col=1)
    return _finish(figure, "PnL before and after costs", height=560)


# ---------------------------------------------------------------------------
# Trade charts: prices plus a table of trades
# ---------------------------------------------------------------------------


def trades_chart(
    price: pd.Series,
    trades: pd.DataFrame | None = None,
    position: pd.Series | None = None,
    signals: pd.Series | pd.DataFrame | None = None,
    signal_levels: list[float] | None = None,
    title: str | None = None,
    max_points: int = 5000,
) -> go.Figure:
    """One asset's price with a marker on every buy and sell, and the signal and position underneath.

    Why you'd use it: this is the chart that shows what the strategy is
    doing. Each buy is a blue triangle pointing up and each sell a red
    triangle pointing down, at the price it traded at. The same markers are
    repeated on the signal panel, so you can check that every trade sits
    where the signal crossed your entry or exit level. If a marker is
    somewhere the signal gives no reason for, there is a bug.

    Args:
        price: the price of one asset, one value per timestamp.
        trades: optional table of this asset's trades with the `trade_log`
            columns `time`, `side`, `units` and `price`. If it also has
            `position_after`, the hover text shows it.
            For several assets, filter first:
            `trades[trades["asset"] == "OAK"]`.
        position: optional units of this asset held from each row to the
            next (the target position). Drawn as a step line in the bottom
            panel: flat until the next trade, then a vertical jump.
        signals: optional. What the strategy looked at: a Series, or a
            DataFrame with one column per signal. Each column gets its own
            panel, because signals are rarely on the same scale. Only the
            first 3 columns are drawn.
        signal_levels: optional numbers to draw as dotted horizontal lines on
            the first signal panel, e.g. `[-2, -0.5, 0.5, 2]` for the entry
            and exit levels of a z-score.
        title: chart title. `None` = the name of the `price` Series.
        max_points: the most points drawn per line. Trade markers are never
            thinned: every trade is drawn.

    Returns:
        A plotly Figure with one panel for the price and one for each of the
        signals and the position you passed. All panels zoom together.

    Note: Changing this for your data:
        The `trades` table doesn't have to come from `trade_log`. Fills from
        an exchange simulator work too, as long as the table has the columns
        `time`, `side` ("buy" or "sell"), `units` and `price`.

    Warning: When it breaks:
        With thousands of trades the markers merge into a band. Zoom in by
        dragging a box, or slice the inputs to a shorter stretch before
        calling this.

    Examples:
        >>> trades = trade_log(prices, positions)
        >>> trades_chart(prices["A"], trades[trades["asset"] == "A"], positions["A"],
        ...              signals=spread_zscore, signal_levels=[-2, 2]).show()
    """
    if isinstance(signals, pd.Series):
        signals = signals.to_frame(name="signal" if signals.name is None else signals.name)
    signal_names = [] if signals is None else list(signals.columns[:3])
    # Which panels are there? The price always is, the rest depend on what was passed.
    panels = ["price"] + signal_names + (["position"] if position is not None else [])
    # The price panel takes half the height. The other panels share the rest equally.
    heights = [0.5] + [0.5 / max(len(panels) - 1, 1)] * (len(panels) - 1)
    figure = make_subplots(rows=len(panels), cols=1, shared_xaxes=True, row_heights=heights, vertical_spacing=0.04)

    thinned_price = _thin(price, max_points)
    figure.add_trace(go.Scatter(
        x=thinned_price.index, y=thinned_price, name="Price", line={"color": TEXT_COLOUR, "width": 1.2},
    ), row=1, col=1)

    # One group of markers for the buys and one for the sells.
    sides = (("buy", "Buy", "triangle-up", GAIN_COLOUR), ("sell", "Sell", "triangle-down", LOSS_COLOUR))
    if trades is not None and len(trades) > 0:
        for side, label, symbol, colour in sides:
            side_trades = trades[trades["side"] == side]
            # A table of fills from somewhere else may have no position_after column: show NaN then.
            position_after = side_trades.get("position_after", np.nan)
            figure.add_trace(go.Scatter(
                x=side_trades["time"], y=side_trades["price"], name=label, mode="markers",
                marker={"symbol": symbol, "color": colour, "size": 10, "line": {"color": "white", "width": 1}},
                # customdata carries the extra columns the hover text shows.
                customdata=np.column_stack([side_trades["units"], np.broadcast_to(position_after, len(side_trades))]),
                hovertemplate=label + " %{customdata[0]:,.6g} at %{y:,.6g}, position after %{customdata[1]:,.6g}<extra></extra>",
            ), row=1, col=1)

    for panel_number, signal_name in enumerate(signal_names, start=2):
        signal = signals[signal_name]
        thinned_signal = _thin(signal, max_points)
        figure.add_trace(go.Scatter(
            x=thinned_signal.index, y=thinned_signal, name=str(signal_name), line={"color": ASSET_COLOURS[6], "width": 1.5},
        ), row=panel_number, col=1)
        # The same trade markers again, at the value the signal had when the trade happened.
        if trades is not None and len(trades) > 0 and signal.index.is_unique:
            for side, label, symbol, colour in sides:
                trade_times = trades.loc[trades["side"] == side, "time"]
                figure.add_trace(go.Scatter(
                    x=trade_times, y=signal.reindex(trade_times), name=label, mode="markers", showlegend=False,
                    marker={"symbol": symbol, "color": colour, "size": 8, "line": {"color": "white", "width": 1}},
                    hovertemplate=label + " when " + str(signal_name) + " was %{y:,.4g}<extra></extra>",
                ), row=panel_number, col=1)
        figure.update_yaxes(title_text=str(signal_name), row=panel_number, col=1)
    if signal_names:
        for level in signal_levels or []:
            figure.add_hline(y=level, line_color=AXIS_COLOUR, line_width=1, line_dash="dot", row=2, col=1)

    if position is not None:
        # shape "hv" draws a step line: horizontal until the next change, then a vertical jump.
        steps = _only_changes(position)
        figure.add_trace(go.Scatter(
            x=steps.index, y=steps, name="Position", line={"color": ASSET_COLOURS[2], "width": 1.5, "shape": "hv"},
            fill="tozeroy", fillcolor="rgba(0, 184, 148, 0.15)", showlegend=False,
        ), row=len(panels), col=1)
        figure.update_yaxes(title_text="Units held", row=len(panels), col=1)

    figure.update_yaxes(title_text="Price", row=1, col=1)
    if title is None:
        title = "Trades" if price.name is None else f"Trades in {price.name}"
    return _finish(figure, title, height=360 + 150 * (len(panels) - 1))


def round_trip_chart(round_trips: pd.DataFrame) -> go.Figure:
    """What every round trip made or lost, one bar each, in the order they were opened.

    Why you'd use it: to see whether the profit comes from many small wins or
    a few big ones, and whether the losers are getting bigger over time.

    Args:
        round_trips: the table from `trades.round_trips`, with columns
            `asset`, `direction`, `entry_time`, `exit_time`, `rows_held` and `pnl`.

    Returns:
        A plotly Figure with one bar per round trip: blue made money, red
        lost money. Hover over a bar for the asset, the direction, the entry
        and exit times and how long it was held.

    Note: Changing this for your data:
        To look at one asset, filter first:
        `round_trip_chart(trips[trips["asset"] == "OAK"])`.

    Warning: When it breaks:
        For a hedged pair, each leg is its own round trip, and one leg's PnL
        alone is mostly the market move the other leg cancels. Expect big
        blue and red bars next to each other.

    Examples:
        >>> round_trip_chart(round_trips(prices, positions, cost_bps=5)).show()
    """
    trip_number = np.arange(1, len(round_trips) + 1)
    details = round_trips[["asset", "direction", "entry_time", "exit_time", "rows_held"]].astype(str).to_numpy()
    figure = go.Figure(go.Bar(
        x=trip_number, y=round_trips["pnl"], name="PnL",
        marker_color=np.where(round_trips["pnl"] >= 0, GAIN_COLOUR, LOSS_COLOUR),
        customdata=details,
        hovertemplate=(
            "%{customdata[1]} %{customdata[0]}: %{y:,.6g}<br>%{customdata[2]} to %{customdata[3]}"
            "<br>held %{customdata[4]} rows<extra></extra>"
        ),
    ))
    figure.update_xaxes(title_text="Round trip number, in the order they were opened")
    figure.update_yaxes(title_text="PnL after costs")
    # One bar per round trip, so hover reads a single bar instead of a whole x position.
    return _finish(figure, f"PnL of each round trip ({len(round_trips):,} of them)", height=360).update_layout(
        hovermode="closest"
    )


# ---------------------------------------------------------------------------
# Per-asset charts: need one column per asset
# ---------------------------------------------------------------------------


def asset_pnl_chart(asset_pnl: pd.DataFrame, max_points: int = 5000) -> go.Figure:
    """PnL so far of each asset, one line per asset.

    Why you'd use it: the total can hide that one asset makes all the money
    and the rest lose a little each. This shows which asset the profit comes
    from, and when.

    Args:
        asset_pnl: PnL per row of each asset, one column per asset, e.g. from
            `per_asset_pnl`. Not cumulative: the chart adds it up.
        max_points: the most points drawn per line.

    Returns:
        A plotly Figure. The first 8 columns get a colour each and any
        further ones are drawn in grey: hover to see which is which.

    Note: Changing this for your data:
        With more than 8 assets, reorder the columns so the ones you care
        about come first and get the colours, or use `asset_totals_chart`.

    Warning: When it breaks:
        For a hedged pair the two lines move in opposite directions and
        mostly cancel: each leg alone gains or loses with the whole market's
        moves, and the other leg cancels most of that. Read the total first.

    Examples:
        >>> asset_pnl_chart(per_asset_pnl(prices, positions, cost_bps=5)).show()
    """
    figure = go.Figure()
    for asset_number, asset in enumerate(asset_pnl.columns):
        cumulative = _thin(asset_pnl[asset].cumsum(), max_points)
        has_own_colour = asset_number < len(ASSET_COLOURS)
        figure.add_trace(go.Scatter(
            x=cumulative.index, y=cumulative, name=str(asset),
            line={"color": _asset_colour(asset_number), "width": 2 if has_own_colour else 1},
            # The grey lines stay out of the legend (it would be longer than the chart). Hover names them.
            showlegend=has_own_colour,
        ))
    figure.update_yaxes(title_text="PnL so far")
    # With many assets one box listing all of them would cover the chart, so hover reads the nearest line.
    hovermode = "x unified" if asset_pnl.shape[1] <= len(ASSET_COLOURS) else "closest"
    return _finish(figure, "PnL so far, per asset", height=420).update_layout(hovermode=hovermode)


def asset_totals_chart(asset_pnl: pd.DataFrame) -> go.Figure:
    """Total PnL of each asset as a bar, biggest gain at the top.

    Why you'd use it: with more than a handful of assets, lines over time
    overlap too much to read. Sorted bars answer "which assets made the money
    and which lost it" directly.

    Args:
        asset_pnl: PnL per row of each asset, one column per asset.

    Returns:
        A plotly Figure with one horizontal bar per asset: blue made money,
        red lost money.

    Note: Changing this for your data:
        To rank by something else, build the table yourself: any DataFrame
        whose column sums are what you want to rank works.

    Warning: When it breaks:
        Totals say nothing about risk. An asset with a small total may have
        moved the equity curve the most on the way there.

    Examples:
        >>> asset_totals_chart(per_asset_pnl(prices, positions)).show()
    """
    # Ascending, because plotly draws the first bar at the bottom.
    totals = asset_pnl.sum().sort_values()
    figure = go.Figure(go.Bar(
        x=totals, y=totals.index.astype(str), orientation="h", name="Total PnL",
        marker_color=np.where(totals >= 0, GAIN_COLOUR, LOSS_COLOUR),
    ))
    figure.update_xaxes(title_text="Total PnL after costs", showgrid=True, gridcolor=GRID_COLOUR)
    figure.update_yaxes(showgrid=False, type="category")
    # Taller for more assets, so every bar keeps its label.
    return _finish(figure, "Total PnL per asset", height=max(260, 80 + 22 * len(totals))).update_layout(
        hovermode="closest"
    )


def positions_chart(positions: pd.DataFrame) -> go.Figure:
    """Units held of each asset over time, drawn as step lines.

    Why you'd use it: to see how much of the time the strategy is in the
    market, whether it sits at its position limit, and whether the legs of a
    hedge change on the same rows, in opposite directions, in the ratio you set.

    Args:
        positions: target units per asset, one column per asset (after any
            position limit).

    Returns:
        A plotly Figure with one step line per asset (flat until the next
        trade, then a vertical jump), in the same colours as `asset_pnl_chart`.

    Note: Changing this for your data:
        To compare assets with very different prices, plot money instead of
        units: `positions_chart(positions * prices)`.

    Warning: When it breaks:
        With dozens of assets the lines overlap into a block. Pass a few
        columns at a time.

    Examples:
        >>> positions_chart(positions).show()
    """
    figure = go.Figure()
    for asset_number, asset in enumerate(positions.columns):
        steps = _only_changes(positions[asset])
        figure.add_trace(go.Scatter(
            x=steps.index, y=steps, name=str(asset),
            line={"color": _asset_colour(asset_number), "width": 1.5, "shape": "hv"},
            showlegend=asset_number < len(ASSET_COLOURS),
        ))
    figure.update_yaxes(title_text="Units held")
    hovermode = "x unified" if positions.shape[1] <= len(ASSET_COLOURS) else "closest"
    return _finish(figure, "Position in each asset", height=380).update_layout(hovermode=hovermode)
```

## The dashboard: `dashboard.py`

```python
"""One web page with every chart of a backtest, in tabs.

A **dashboard** is a single page that shows many views of the same data next
to each other. It matches a chart from `charts.py` in that it is drawn by the
browser and responds to the mouse. It differs in that a chart answers one
question and the dashboard puts all of them on one page.

`build_dashboard` takes the dict from `run_full_backtest` (or one you put
together yourself) and returns a web page as a string of HTML, the text
format web pages are written in. The page has a
row of headline numbers and one tab per topic: overview, trades, per asset,
costs, risk, round trips and the log. Every chart is interactive: drag to zoom,
double-click to zoom back out, hover (rest the mouse pointer on a point) to
read values.

- `save_dashboard(report, "backtest.html")` writes the page to a file you can
  open in any browser or send to someone.
- `show_dashboard(report)` draws it under a notebook cell.

The page only shows what the report has data for. A report with nothing but
PnL gets the overview and risk tabs. Add a `trades` table and it gets the
trades tab (with a chart per asset if the report also has `prices`), and so on.

Needs: pandas, plotly and `charts.py` from this folder.
"""

from __future__ import annotations

import html
import math
import webbrowser
from pathlib import Path

import pandas as pd
import plotly.io

from systematic.backtest import charts

# One sentence under each chart saying how to read it.
CAPTIONS = {
    "equity_net_only": (
        "Top: PnL added up row by row. Bottom: how far that line is below its highest point so far (the drawdown). "
        "Deep or long red stretches are the periods in which the strategy was losing money."
    ),
    "equity": (
        "Top: PnL added up row by row, after costs (blue) and before costs (grey). The gap between the two lines is "
        "the cost paid so far. Bottom: how far the blue line is below its highest point so far. Deep or long red "
        "stretches are the periods in which the strategy was losing money."
    ),
    "period": (
        "Each bar is the PnL of one period: blue made money, red lost it. Look for whether the profit is spread "
        "over many bars or comes from two or three."
    ),
    "trades": (
        "Blue triangles pointing up are buys, red triangles pointing down are sells, drawn at the price they "
        "traded at. The same markers are repeated on the signal panel: every one should sit where the signal "
        "gives a reason to trade. The bottom panel is the position held after each trade. Drag a box to zoom in."
    ),
    "asset_totals": "Total PnL after costs of each asset, biggest gain at the top.",
    "asset_pnl": (
        "PnL so far of each asset. For a hedged pair the lines move in opposite directions and mostly cancel: "
        "the total on the overview tab is the number to judge the strategy by."
    ),
    "positions": (
        "Units held of each asset. Flat at zero means out of the market. A flat stretch at the height of the "
        "position limit means the limit is capping the position."
    ),
    "cost": (
        "Top: PnL before costs (grey), after costs (blue) and the costs paid so far (orange), all in money. "
        "Bottom: the value traded in each period. Costs are paid on that value."
    ),
    "rolling_sharpe": (
        "The Sharpe ratio of the most recent rows only, recomputed at every row. A line that starts high and "
        "ends near zero means the strategy stopped working partway through."
    ),
    "histogram": (
        "How often each size of gain or loss happened. A long thin tail on the left (a few bars far out on the "
        "losing side) means rare big losses. The Sharpe ratio does not show them."
    ),
    "round_trips": (
        "One bar per round trip (from opening a position to getting back to flat), in the order they were "
        "opened. Hover over a bar for its asset, times and how long it was held."
    ),
}

PAGE_STYLE = """
body { margin: 0; background: #f9f9f9; color: #191919; font: 14px/1.5 system-ui, -apple-system, 'Segoe UI', sans-serif; }
main { max-width: 1200px; margin: 0 auto; padding: 24px 20px 60px; }
h1 { font-size: 22px; margin: 0 0 4px; }
.subtitle, .caption, .note { color: #666666; }
.subtitle { margin: 0 0 20px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 20px; }
.tile { background: #ffffff; border: 1px solid #e7e7e7; border-radius: 8px; padding: 12px 14px; }
.tile .label { color: #666666; font-size: 12px; }
.tile .value { font-size: 22px; font-weight: 600; }
.tile .extra { color: #666666; font-size: 12px; }
.tabs { display: flex; flex-wrap: wrap; gap: 4px; border-bottom: 1px solid #c2c2c2; margin-bottom: 16px; }
.tabs button { border: 0; background: none; padding: 8px 14px; font: inherit; color: #666666; cursor: pointer;
  border-bottom: 2px solid transparent; margin-bottom: -1px; }
.tabs button:hover { color: #191919; }
.tabs button[aria-selected="true"] { color: #191919; font-weight: 600; border-bottom-color: #257de0; }
.panel[hidden] { display: none; }
.card { background: #ffffff; border: 1px solid #e7e7e7; border-radius: 8px; padding: 8px 12px 12px; margin-bottom: 16px; }
.caption { margin: 4px 8px 0; font-size: 13px; }
.note { margin: 8px 0; font-size: 13px; }
.picker { margin: 0 0 12px; }
.picker select { font: inherit; padding: 4px 8px; }
.table-scroll { overflow: auto; max-height: 560px; }
table.data { border-collapse: collapse; width: 100%; font-size: 13px; font-variant-numeric: tabular-nums; }
table.data th { position: sticky; top: 0; background: #ffffff; text-align: right; color: #666666; font-weight: 600;
  border-bottom: 1px solid #c2c2c2; padding: 6px 10px; white-space: nowrap; }
table.data td { text-align: right; border-bottom: 1px solid #e7e7e7; padding: 4px 10px; white-space: nowrap; }
table.data th:first-child, table.data td:first-child { text-align: left; }
"""

# Switching tabs and picking an asset. A chart that was drawn while its tab was
# hidden has no width yet, so after showing a tab we ask plotly to resize its charts.
PAGE_SCRIPT = """
function resizeCharts(container) {
  container.querySelectorAll('.plotly-graph-div').forEach(function (chart) { Plotly.Plots.resize(chart); });
}
document.querySelectorAll('.tabs button').forEach(function (button) {
  button.addEventListener('click', function () {
    document.querySelectorAll('.tabs button').forEach(function (other) {
      other.setAttribute('aria-selected', other === button ? 'true' : 'false');
    });
    document.querySelectorAll('.panel').forEach(function (panel) {
      panel.hidden = panel.id !== button.dataset.panel;
      if (!panel.hidden) { resizeCharts(panel); }
    });
  });
});
document.querySelectorAll('.picker select').forEach(function (select) {
  select.addEventListener('change', function () {
    document.querySelectorAll('.asset-chart').forEach(function (chart) {
      chart.hidden = chart.dataset.asset !== select.value;
      if (!chart.hidden) { resizeCharts(chart); }
    });
  });
});
"""


def _number(value: float) -> str:
    """A number as short text: thousands separators, and no more decimals than it needs."""
    # inf and nan (a z-score divided by a zero standard deviation) can't be rounded: show them as they are.
    if not math.isfinite(value):
        return str(value)
    if value == round(value):
        return f"{value:,.0f}"
    # Big numbers keep 2 decimals (a price of 2,502.35), small ones 4 significant digits (a cost of 0.1489).
    return f"{value:,.2f}" if abs(value) >= 1000 else f"{value:,.4g}"


def _tile(label: str, value: str, extra: str = "") -> str:
    """One headline number: a small label, the number, and an optional line under it."""
    return (
        f'<div class="tile"><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{html.escape(value)}</div><div class="extra">{html.escape(extra)}</div></div>'
    )


def _table(table: pd.DataFrame, max_rows: int, key: str, show_index: bool = False) -> str:
    """A DataFrame as an HTML table, cut to `max_rows` rows with a note saying where the rest is."""
    if show_index:
        # Turn the index (the timestamps) into a normal first column called "time".
        table = table.rename_axis("time" if table.index.name is None else table.index.name).reset_index()
    note = ""
    if len(table) > max_rows:
        note = (
            f'<p class="note">Showing the first {max_rows:,} of {len(table):,} rows. '
            f'The whole table is <code>report["{html.escape(key)}"]</code>.</p>'
        )
    # pandas escapes the cell text itself, so asset names can't break the page.
    table_html = table.head(max_rows).to_html(classes="data", border=0, index=False, float_format=_number, na_rep="")
    return f'{note}<div class="card"><div class="table-scroll">{table_html}</div></div>'


def build_dashboard(
    report: dict,
    title: str = "Backtest",
    signal_levels: list[float] | None = None,
    extra_tables: dict[str, pd.DataFrame] | None = None,
    max_assets: int = 8,
    max_table_rows: int = 500,
    offline: bool = False,
) -> str:
    """Turn a backtest report into one interactive web page and return its HTML.

    Why you'd use it: a backtest is easier to judge from pictures than from a
    table of numbers. This puts every chart in `charts.py` on one page, in
    tabs, with the headline numbers across the top.

    Args:
        report: the dict from `run_full_backtest` or `report_from_pnl`, or one
            you built yourself. The keys it reads, all optional except
            `result`: `result` (a table with at least a `pnl` column),
            `metrics`, `sharpe_interval`, `trades`, `round_trips`,
            `asset_pnl`, `prices`, `positions`, `signals`, `log`, `settings`.
        title: the heading at the top of the page.
        signal_levels: numbers to draw as dotted lines on the first signal
            panel of the trades tab, e.g. the entry and exit levels
            `[-2, -0.5, 0.5, 2]` of a z-score strategy.
        extra_tables: your own tables to add as extra tabs, as
            `{"tab name": DataFrame}`. For example
            `{"Folds": walk["folds"]}` from `validation.walk_forward_backtest`.
        max_assets: the most assets that get their own chart on the trades
            tab. If there are more, the ones with the most value traded are
            kept. Bigger = bigger page.
        max_table_rows: the most rows shown per table. The page says when a
            table was cut. Bigger = bigger page, slower to open.
        offline: False = the page loads the plotly chart library from the
            internet (small file, needs a connection to open). True = the
            library is written into the page (about 4 MB bigger, opens
            anywhere).

    Returns:
        The whole page as one string of HTML.

    Note: Changing this for your data:
        The tabs follow the keys. No `trades` key = no trades tab, no `prices`
        key = a trades tab with the table but no charts, one asset = no
        per-asset tab. To add a chart of your own, make it with plotly and
        save it next to this page with `figure.write_html(...)`.

    Warning: When it breaks:
        Every point of every chart is written into the page, so many assets
        times many rows makes a big file. Lower `max_assets`, or backtest a
        shorter stretch.

    Examples:
        >>> report = run_full_backtest(prices, positions, signals=spread_zscore, cost_bps=5)
        >>> page = build_dashboard(report, title="Pairs trade", signal_levels=[-2, 2])
    """
    if "result" not in report or "pnl" not in report["result"]:
        raise ValueError('report needs a "result" table with a "pnl" column: see run_full_backtest and report_from_pnl')
    result = report["result"]
    pnl = result["pnl"]
    metrics = report.get("metrics")
    settings = report.get("settings", {})
    trades = report.get("trades")
    trips = report.get("round_trips")
    asset_pnl = report.get("asset_pnl")
    prices = report.get("prices")
    positions = report.get("positions")
    signals = report.get("signals")
    log = report.get("log")

    # The chart library itself is included once, by the first chart on the page.
    plotly_included = False

    def chart(figure, caption_key: str | None = None) -> str:
        """One chart as HTML, in a white card, with its how-to-read sentence under it."""
        nonlocal plotly_included
        # "cdn" makes the page load plotly from a CDN (content delivery network: public
        # servers that host common files) when it opens. True writes the whole library
        # into the page. False skips it, because an earlier chart already included it.
        include = False if plotly_included else (True if offline else "cdn")
        plotly_included = True
        chart_html = plotly.io.to_html(
            figure, full_html=False, include_plotlyjs=include, config=charts.CHART_CONFIG,
        )
        caption = f'<p class="caption">{CAPTIONS[caption_key]}</p>' if caption_key else ""
        return f'<div class="card">{chart_html}{caption}</div>'

    # --- The headline numbers across the top -------------------------------
    tiles = []
    if metrics is not None:
        tiles.append(_tile("Total PnL", _number(metrics["total_pnl"]), "after costs"))
        interval = report.get("sharpe_interval")
        # The 95% bootstrap interval: 95% of the resampled PnL series gave a Sharpe between these two.
        interval_text = "" if interval is None else f"95% of resamples: {interval['ci_low']:.2f} to {interval['ci_high']:.2f}"
        tiles.append(_tile("Sharpe ratio", f"{metrics['sharpe']:.2f}", interval_text))
        tiles.append(_tile("Biggest drawdown", _number(metrics["max_drawdown"]), "peak to trough, in money"))
        tiles.append(_tile("Winning rows", f"{metrics['hit_rate']:.0%}", "of the rows with any PnL"))
    if "cost" in result:
        cost_text = f"at {settings.get('cost_bps', 0):g} basis points (hundredths of a percent)"
        tiles.append(_tile("Costs paid", _number(result["cost"].sum()), cost_text))
    if trades is not None:
        tiles.append(_tile("Trades", f"{len(trades):,}", f"value traded {_number(trades['value'].sum())}"))
    if trips is not None and len(trips) > 0:
        tiles.append(_tile(
            "Winning round trips", f"{(trips['pnl'] > 0).mean():.0%}",
            f"of {len(trips):,}, held {trips['rows_held'].mean():.1f} rows on average",
        ))

    # --- One tab per topic: (name, HTML) pairs ------------------------------
    tabs = []
    # A report made from PnL alone has no before-cost line, so it gets the caption without it.
    equity_caption = "equity" if "gross_pnl" in result else "equity_net_only"
    overview = chart(charts.equity_chart(pnl, result.get("gross_pnl")), equity_caption)
    overview += chart(charts.period_pnl_chart(pnl), "period")
    tabs.append(("Overview", overview))

    if trades is not None:
        # Which assets get a chart: the ones that traded, most value traded first.
        value_traded = trades.groupby("asset")["value"].sum().sort_values(ascending=False)
        if prices is None:
            # No prices in the report: the tab has the table of trades and no charts.
            shown_assets = []
        else:
            # Only assets the report has prices for. If nothing traded, still show the first asset's price.
            traded_assets = [asset for asset in value_traded.index if asset in prices.columns]
            shown_assets = (traded_assets or list(prices.columns[:1]))[:max_assets]
        options = "".join(
            f'<option value="{html.escape(str(asset))}">{html.escape(str(asset))}</option>' for asset in shown_assets
        )
        trades_tab = ""
        if len(shown_assets) > 1:
            trades_tab += f'<p class="picker"><label>Asset: <select>{options}</select></label></p>'
        if shown_assets and len(value_traded) > len(shown_assets):
            trades_tab += (
                f'<p class="note">{len(value_traded)} assets traded. Showing the {len(shown_assets)} with the most '
                "value traded. Raise max_assets to see more.</p>"
            )
        for asset_number, asset in enumerate(shown_assets):
            figure = charts.trades_chart(
                prices[asset].rename(asset), trades[trades["asset"] == asset],
                None if positions is None else positions[asset], signals, signal_levels,
            )
            hidden = "" if asset_number == 0 else " hidden"
            trades_tab += (
                f'<div class="asset-chart" data-asset="{html.escape(str(asset))}"{hidden}>{chart(figure)}</div>'
            )
        if shown_assets:
            trades_tab += f'<p class="caption">{CAPTIONS["trades"]}</p>'
        trades_tab += _table(trades, max_table_rows, "trades")
        tabs.append(("Trades", trades_tab))

    if asset_pnl is not None and asset_pnl.shape[1] > 1:
        assets_tab = chart(charts.asset_totals_chart(asset_pnl), "asset_totals")
        assets_tab += chart(charts.asset_pnl_chart(asset_pnl), "asset_pnl")
        # Past 8 assets the step lines overlap into a solid block, so the chart is left out.
        if positions is not None and positions.shape[1] <= len(charts.ASSET_COLOURS):
            assets_tab += chart(charts.positions_chart(positions), "positions")
        tabs.append(("Per asset", assets_tab))

    if {"gross_pnl", "cost", "turnover"} <= set(result.columns):
        tabs.append(("Costs", chart(charts.cost_chart(result), "cost")))

    periods_per_year = settings.get("periods_per_year", 252)
    risk_tab = chart(charts.rolling_sharpe_chart(pnl, periods_per_year=periods_per_year), "rolling_sharpe")
    risk_tab += chart(charts.pnl_histogram(pnl), "histogram")
    tabs.append(("Risk", risk_tab))

    if trips is not None and len(trips) > 0:
        trips_tab = chart(charts.round_trip_chart(trips), "round_trips") + _table(trips, max_table_rows, "round_trips")
        tabs.append(("Round trips", trips_tab))

    if log is not None:
        # Only the rows where something traded: that's where the decisions are.
        traded_columns = [column for column in log.columns if column.startswith("traded_")]
        trade_rows = log[(log[traded_columns] != 0).any(axis=1)] if traded_columns else log
        log_tab = (
            '<p class="note">One row per timestamp where something traded: prices, targets, units held and traded, '
            'your signals and the PnL of that row. Rows with no trade are left out here but are in '
            '<code>report["log"]</code>.</p>'
        )
        tabs.append(("Log", log_tab + _table(trade_rows, max_table_rows, "log", show_index=True)))

    for table_name, table in (extra_tables or {}).items():
        tabs.append((str(table_name), _table(table, max_table_rows, str(table_name))))

    # --- Put the page together ----------------------------------------------
    buttons = "".join(
        f'<button role="tab" data-panel="panel-{number}" aria-selected="{"true" if number == 0 else "false"}">'
        f"{html.escape(name)}</button>"
        for number, (name, body) in enumerate(tabs)
    )
    panels = "".join(
        f'<section class="panel" role="tabpanel" id="panel-{number}"{"" if number == 0 else " hidden"}>{body}</section>'
        for number, (name, body) in enumerate(tabs)
    )
    subtitle = f"{len(pnl):,} rows, from {pnl.index[0]} to {pnl.index[-1]}"
    if settings.get("max_position") is not None:
        subtitle += f", position limit {settings['max_position']:g} units"
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{html.escape(title)}</title><style>{PAGE_STYLE}</style></head><body><main>"
        f'<h1>{html.escape(title)}</h1><p class="subtitle">{html.escape(subtitle)}</p>'
        f'<div class="tiles">{"".join(tiles)}</div><div class="tabs" role="tablist">{buttons}</div>{panels}'
        f"</main><script>{PAGE_SCRIPT}</script></body></html>"
    )


def save_dashboard(report: dict, path: str | Path = "backtest.html", open_browser: bool = False, **options) -> Path:
    """Write the dashboard to an HTML file.

    Why you'd use it: it's the way to look at a backtest you ran from a
    script, and the file is something you can keep next to the results or
    send to someone who doesn't have Python.

    Args:
        report: the dict from `run_full_backtest` (see `build_dashboard`).
        path: where to write the file.
        open_browser: True = also open the page in your web browser straight away.
        **options: anything `build_dashboard` takes: `title`,
            `signal_levels`, `extra_tables`, `max_assets`, `max_table_rows`,
            `offline`.

    Returns:
        The path of the file that was written.

    Note: Changing this for your data:
        Pass `offline=True` if the file has to open on a machine with no
        internet connection.

    Warning: When it breaks:
        It overwrites the file at `path` without asking. Put the date or the
        parameters in the file name if you want to keep old runs.

    Examples:
        >>> save_dashboard(report, "pairs_window50.html", title="Pairs, window 50", open_browser=True)
    """
    path = Path(path)
    path.write_text(build_dashboard(report, **options), encoding="utf-8")
    if open_browser:
        webbrowser.open(path.resolve().as_uri())
    return path


def show_dashboard(report: dict, height: int = 900, **options):
    """Draw the dashboard under a notebook cell.

    Why you'd use it: to look at a backtest without leaving the notebook.

    Args:
        report: the dict from `run_full_backtest` (see `build_dashboard`).
        height: height of the dashboard in pixels. It scrolls inside that box.
            Bigger = more of the page visible without scrolling.
        **options: anything `build_dashboard` takes.

    Returns:
        An object the notebook draws when it is the last line of a cell. In a
        plain Python script it does nothing: use `save_dashboard` there.

    Note: Changing this for your data:
        The dashboard is saved inside the notebook file. With `offline=True`
        that adds about 4 MB per dashboard, so leave it False unless the
        notebook must work without a connection.

    Warning: When it breaks:
        A big dashboard makes the notebook slow to open and to save. For long
        data, use `save_dashboard` and open the file in a browser tab.

    Examples:
        >>> show_dashboard(report, title="Pairs trade", signal_levels=[-2, 2])
    """
    from IPython.display import HTML

    # An iframe is an HTML element that shows a second page inside the current one.
    # It keeps the dashboard's styles and scripts separate from the notebook's.
    # Its srcdoc attribute holds the whole dashboard page as text. html.escape turns the
    # page's quote marks into &quot; so the whole page fits inside the attribute's quotes.
    page = html.escape(build_dashboard(report, **options))
    return HTML(f'<div><iframe srcdoc="{page}" style="width: 100%; height: {int(height)}px; border: 0;"></iframe></div>')
```

## How much is luck: `bootstrap.py`

```python
"""How much of a backtest is luck: the block bootstrap.

A backtest is one sequence of PnL rows. The **block bootstrap** builds new
sequences of the same length by drawing blocks of consecutive rows from it at
random, with replacement, and joining them end to end. Doing that many times
shows how wide the range of outcomes is.

It matches the ordinary bootstrap in that both resample the data with
replacement to see how much a number would vary. It differs in that the
ordinary bootstrap draws single rows, which breaks any link between
neighbouring rows, and the block bootstrap draws whole blocks, so those links
survive inside each block.

Needs: numpy and pandas. `monte_carlo_backtest` also needs `engine.py` and
`metrics.py` from this folder, the rest of the file stands on its own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from systematic.backtest.engine import _as_frame, _quiet_log, logger, run_backtest
from systematic.backtest.metrics import performance_metrics

# ---------------------------------------------------------------------------
# How much of it is luck: block bootstrap
# ---------------------------------------------------------------------------


def choose_block_length(series: pd.Series | np.ndarray) -> int:
    r"""Pick a block length for the block bootstrap.

    Why you'd use it: blocks that are too short break up the patterns in your
    data (see `block_bootstrap`), blocks that are too long give you too few
    genuinely different resamples. This picks a sensible middle.

    If the `arch` package is installed we use the Politis-White method: it
    looks at how far the autocorrelation of the series reaches (how many rows
    apart values are still related) and picks the length that makes the
    bootstrap's variance estimate most accurate. If `arch` isn't installed we
    fall back to the cube root of the number of rows, the rate the theory says
    block lengths should grow with sample size.

    Args:
        series: something roughly stationary, like PnL per row or price
            changes. Not price levels.

    Returns:
        A whole number of rows, at least 1.

    Note: Changing this for your data:
        For a panel of assets, call this on each column and take the median.
        `pip install arch` to get the Politis-White estimate.

    Warning: When it breaks:
        On price LEVELS (non-stationary) Politis-White gives nonsense. Feed it
        changes. With fewer than about 30 rows any estimate is a guess.

    Examples:
        >>> choose_block_length(result["pnl"])
    """
    values = np.asarray(series, dtype=float)
    values = values[~np.isnan(values)]
    n_rows = len(values)
    # Too short, or constant (e.g. a flat strategy): there's no dependence to keep.
    if n_rows < 3 or np.std(values) == 0:
        return 1
    try:
        from arch.bootstrap import optimal_block_length
    except ImportError:
        # ponytail: n ** (1/3) ignores how autocorrelated the series actually is;
        # `pip install arch` for the Politis-White estimate.
        return max(1, round(n_rows ** (1 / 3)))
    # arch returns a DataFrame with one row per series and columns "stationary" and "circular".
    estimate = float(optimal_block_length(values)["circular"].iloc[0])
    return max(1, round(estimate)) if np.isfinite(estimate) else 1


def block_bootstrap(
    returns: pd.Series | pd.DataFrame | np.ndarray,
    block_length: int,
    n_samples: int = 1000,
    seed: int = 0,
) -> np.ndarray:
    """Make lots of fake histories by gluing together random chunks of the real one.

    Why you'd use it: your backtest is ONE path through history. To see how much
    of the result is luck, you want many other paths that "could have happened".
    Resampling rows one at a time (an i.i.d. bootstrap: each row drawn
    independently) would destroy autocorrelation, e.g. losing days that come
    in streaks, or a spread that drifts back over several days. Drawing whole
    contiguous blocks keeps those patterns inside each block.

    This is the **moving block bootstrap**: each block starts at a random row
    and runs for `block_length` rows, never wrapping past the end. Blocks are
    glued together until we have as many rows as the input, and the last block
    is cut short to fit.

    Args:
        returns: something roughly stationary to resample, e.g. PnL per row or
            price changes. A DataFrame is resampled row-wise: every asset gets
            the SAME blocks, so correlations between assets survive.
        block_length: rows per block. 1 = plain i.i.d. bootstrap. Use
            `choose_block_length` if you don't know.
        n_samples: how many fake histories to make.
        seed: random seed, for reproducibility.

    Returns:
        A numpy array. For a Series or 1-D input: shape `(n_samples, n_rows)`,
        one fake history per row. For a DataFrame: shape
        `(n_samples, n_rows, n_assets)`.

    Note: Changing this for your data:
        The **circular** version wraps blocks around the end, so the first and
        last rows get picked as often as the middle ones. To get it, draw
        `starts` from `0..n_rows-1` and take `row_numbers % n_rows`.

    Warning: When it breaks:
        Don't feed it price levels: gluing level chunks creates fake jumps at
        every join. Feed it changes and rebuild prices with a cumulative sum.

    Examples:
        >>> fake_pnl_paths = block_bootstrap(result["pnl"], block_length=10, n_samples=500)
    """
    values = np.asarray(returns, dtype=float)
    n_rows = len(values)
    if n_rows == 0:
        raise ValueError("returns is empty")
    if np.isnan(values).any():
        raise ValueError("returns has NaNs: drop them first (e.g. the first row of .diff())")
    if block_length < 1:
        raise ValueError("block_length must be at least 1")
    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1, got {n_samples}")
    block_length = min(int(block_length), n_rows)
    random_generator = np.random.default_rng(seed)

    # Enough blocks to cover n_rows (the last one may be partly cut off).
    n_blocks = int(np.ceil(n_rows / block_length))
    # Random start row for every block of every sample. The highest start is
    # n_rows - block_length so a block never runs off the end.
    starts = random_generator.integers(0, n_rows - block_length + 1, size=(n_samples, n_blocks))
    # Each block is start, start+1, ..., start+block_length-1. Broadcasting builds all of them at once:
    # shape (n_samples, n_blocks, block_length).
    row_numbers = starts[:, :, None] + np.arange(block_length)
    # Glue the blocks end to end and cut to exactly n_rows rows per sample.
    row_numbers = row_numbers.reshape(n_samples, -1)[:, :n_rows]
    # Fancy indexing: pick those rows. For a DataFrame each picked row brings all its assets with it.
    return values[row_numbers]


def _annualised_sharpe_of_samples(pnl_samples: np.ndarray, periods_per_year: float) -> np.ndarray:
    """Sharpe of every row of a (n_samples, n_rows) array, same convention as performance_metrics."""
    means = pnl_samples.mean(axis=1)
    stds = pnl_samples.std(axis=1, ddof=1)
    # A resample with zero wobble gets Sharpe 0, like performance_metrics.
    safe_stds = np.where(stds > 0, stds, np.inf)
    return means / safe_stds * np.sqrt(periods_per_year)


def bootstrap_sharpe_ci(
    pnl: pd.Series,
    n_samples: int = 1000,
    block_length: int | None = None,
    confidence: float = 0.95,
    seed: int = 0,
    periods_per_year: float = 252,
) -> dict:
    """A confidence interval for the Sharpe ratio: how sure are we it isn't zero?

    Why you'd use it: a Sharpe of 1.2 from 300 days is not the same as 1.2 from
    3000 days. This block-bootstraps the PnL, recomputes Sharpe on every fake
    history, and gives you the range the middle `confidence` share of them falls in.
    If that range includes 0, you can't rule out "no edge at all".

    Args:
        pnl: a Series of PnL per row.
        n_samples: number of bootstrap resamples. 1000 is plenty for a 95% interval.
        block_length: rows per block. `None` = pick with `choose_block_length`.
        confidence: share of resampled Sharpes inside the interval (0.95 = 95%).
        seed: random seed.
        periods_per_year: as in `performance_metrics`.

    Returns:
        A dict: `sharpe` (on the real PnL), `ci_low`, `ci_high`,
        `prob_positive` (share of resampled Sharpes above 0) and
        `block_length` (the one actually used).

    Note: Changing this for your data:
        Swap `_annualised_sharpe_of_samples` for any other statistic (mean PnL,
        drawdown...) to get a confidence interval for that instead.

    Warning: When it breaks:
        The bootstrap can only reshuffle what's in your sample. If the sample
        is one calm year, every resample is a calm year too, and the interval
        will look narrower than reality.

    Examples:
        >>> bootstrap_sharpe_ci(result["pnl"])["ci_low"]
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1, e.g. 0.95")
    with _quiet_log():
        realised = performance_metrics(pnl, periods_per_year)  # also validates pnl
    if block_length is None:
        block_length = choose_block_length(pnl)
    pnl_samples = block_bootstrap(pnl, block_length, n_samples, seed)
    sharpe_samples = _annualised_sharpe_of_samples(pnl_samples, periods_per_year)
    # Percentile interval: for 95%, cut 2.5% off each end of the sorted resampled Sharpes.
    tail = (1 - confidence) / 2
    interval = {
        "sharpe": realised["sharpe"],
        "ci_low": float(np.quantile(sharpe_samples, tail)),
        "ci_high": float(np.quantile(sharpe_samples, 1 - tail)),
        "prob_positive": float(np.mean(sharpe_samples > 0)),
        "block_length": int(block_length),
    }
    logger.info(
        "bootstrap_sharpe_ci: sharpe %.3f, %g%% interval %.3f to %.3f, %d resamples, blocks of %d rows",
        interval["sharpe"], 100 * confidence, interval["ci_low"], interval["ci_high"], n_samples, block_length,
    )
    return interval


def paired_bootstrap(
    pnl_a: pd.Series,
    pnl_b: pd.Series,
    n_samples: int = 1000,
    block_length: int | None = None,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict:
    r"""Does strategy A REALLY beat strategy B, or did it just get luckier?

    Why you'd use it: two parameter sets run on the same days share most of
    their ups and downs (same market). Comparing their two separate confidence
    intervals throws that away and makes almost every difference look
    insignificant. Here we resample the SAME blocks of days for both, so the
    shared ups and downs cancel and only the real difference is left.

    Args:
        pnl_a: PnL per row of strategy A.
        pnl_b: PnL per row of strategy B, same index as `pnl_a`.
        n_samples: number of bootstrap resamples.
        block_length: rows per block. `None` = pick from the difference $A - B$.
        confidence: width of the interval for the difference (0.95 = 95%).
        seed: random seed.

    Returns:
        A dict: `mean_difference` (average PnL per row of A minus B),
        `ci_low` and `ci_high` (interval for that difference),
        `prob_a_beats_b` (share of resamples where A's mean PnL was higher),
        and `block_length`.

    Note: Changing this for your data:
        To compare Sharpe instead of mean PnL, apply
        `_annualised_sharpe_of_samples` to each resampled array and subtract.

    Warning: When it breaks:
        `prob_a_beats_b` is not a p-value. Something like 0.97 or more is
        decent evidence. And if you compared A against 50 other parameter sets,
        one of them beating B at 0.95 is expected by pure chance (see lecture 07).

    Examples:
        >>> paired_bootstrap(result_fast["pnl"], result_slow["pnl"])["prob_a_beats_b"]
    """
    if not isinstance(pnl_a, pd.Series) or not isinstance(pnl_b, pd.Series):
        raise ValueError("pnl_a and pnl_b must be pandas Series, e.g. run_backtest(...)['pnl']")
    if not pnl_a.index.equals(pnl_b.index):
        raise ValueError("pnl_a and pnl_b must have the same index (the same days), or the pairing is meaningless")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1, e.g. 0.95")
    both_pnls = pd.DataFrame({"strategy_a": pnl_a, "strategy_b": pnl_b}, dtype=float)
    if block_length is None:
        block_length = choose_block_length(both_pnls["strategy_a"] - both_pnls["strategy_b"])
    # One call on both columns = the same rows for A and B in every resample (shape: samples, rows, 2).
    resampled_pnls = block_bootstrap(both_pnls, block_length, n_samples, seed)
    # Column 0 is strategy A, column 1 is strategy B (same order as both_pnls).
    mean_differences = resampled_pnls[:, :, 0].mean(axis=1) - resampled_pnls[:, :, 1].mean(axis=1)
    tail = (1 - confidence) / 2
    comparison = {
        "mean_difference": float(both_pnls["strategy_a"].mean() - both_pnls["strategy_b"].mean()),
        "ci_low": float(np.quantile(mean_differences, tail)),
        "ci_high": float(np.quantile(mean_differences, 1 - tail)),
        "prob_a_beats_b": float(np.mean(mean_differences > 0)),
        "block_length": int(block_length),
    }
    logger.info(
        "paired_bootstrap: A minus B = %.6g per row, %g%% interval %.6g to %.6g, A ahead in %.1f%% of resamples",
        comparison["mean_difference"], 100 * confidence, comparison["ci_low"], comparison["ci_high"],
        100 * comparison["prob_a_beats_b"],
    )
    return comparison


def monte_carlo_backtest(
    strategy_fn,
    prices: pd.Series | pd.DataFrame,
    n_paths: int = 200,
    block_length: int | None = None,
    seed: int = 0,
    warmup: int = 50,
    cost_bps: float = 0.0,
    max_position: float | None = None,
    **strategy_params,
) -> pd.DataFrame:
    r"""Rerun your strategy on lots of resampled price histories and collect the metrics.

    Why you'd use it: `bootstrap_sharpe_ci` reshuffles the PnL your strategy
    already made. This goes one step further: it reshuffles the PRICES, lets
    the strategy trade the new path from scratch, and scores it. If your real
    result sits far out in the right tail of these, you probably got a lucky path.

    How a path is made: take the price changes, block
    bootstrap them with the same blocks for every asset (so correlations
    survive), then add them back up from the real first price.

    Args:
        strategy_fn: your strategy, called as `strategy_fn(prices, **strategy_params)`
            and returning positions (NaN-free) with the same shape as `prices`.
        prices: Series or DataFrame of prices, no NaNs.
        n_paths: how many fake price histories to try.
        block_length: rows per block. `None` = median of `choose_block_length`
            over each asset's price changes, worked out ONCE on the real prices.
        seed: random seed.
        warmup: rows at the start of each path that are NOT scored, because the
            strategy's rolling windows are still filling up. Set it to your
            longest window. Scoring the warm-up mixes in rows where the
            strategy can't trade yet.
        cost_bps: passed to `run_backtest`.
        max_position: passed to `run_backtest`.
        **strategy_params: extra keyword arguments for `strategy_fn`, e.g. `window=50`.

    Returns:
        A DataFrame with one row per path and one column per
        `performance_metrics` key (`total_pnl`, `sharpe`, `max_drawdown`, ...).

    Note: Changing this for your data:
        We resample price CHANGES (additive), which works for spreads that go
        negative and matches our PnL in money. For assets whose price ranges
        over a factor of 2 or more, resample log returns instead and rebuild
        with `first_price * np.exp(np.cumsum(...))`.

    Warning: When it breaks:
        Every join between two blocks breaks the link between levels. For a
        pairs trade, the spread between two cointegrated prices therefore
        drifts a bit in the fake paths, more so with short blocks. So for
        mean-reversion strategies this is a pessimistic test: real paths
        revert better than the fake ones.

    Examples:
        >>> paths = monte_carlo_backtest(my_strategy, prices, n_paths=200, warmup=50, window=50)
        >>> paths["sharpe"].describe()
    """
    if not isinstance(prices, (pd.Series, pd.DataFrame)):
        raise ValueError("prices must be a pandas Series or DataFrame")
    if prices.isna().to_numpy().any():
        raise ValueError("prices has NaNs: fill or drop them first (see data.load_price_panel)")
    if not 0 <= warmup < len(prices) - 2:
        raise ValueError(f"warmup={warmup} leaves fewer than 2 rows to score out of {len(prices)}")

    price_table = _as_frame(prices).astype(float)
    # Price changes from one row to the next. The first row has no change, so drop it.
    price_changes = price_table.diff().iloc[1:]
    if block_length is None:
        # One block length for the whole panel, worked out once: the median over assets.
        block_length = int(np.median([choose_block_length(price_changes[asset]) for asset in price_changes]))

    # Shape (n_paths, n_rows - 1, n_assets). Same blocks for every asset.
    resampled_changes = block_bootstrap(price_changes, block_length, n_paths, seed)
    first_prices = price_table.iloc[0].to_numpy()

    path_metrics = []
    for path_number in range(n_paths):
        # Rebuild prices: start from the real first price and add up the resampled changes.
        rebuilt = first_prices + np.cumsum(resampled_changes[path_number], axis=0)
        path_values = np.vstack([first_prices, rebuilt])
        fake_prices = pd.DataFrame(path_values, index=price_table.index, columns=price_table.columns)
        if isinstance(prices, pd.Series):
            fake_prices = fake_prices.iloc[:, 0].rename(prices.name)
        # Trade the fake path from scratch, exactly like the real one.
        # _quiet_log: one log line for the whole run at the end, not two per path.
        with _quiet_log():
            fake_positions = strategy_fn(fake_prices, **strategy_params)
            fake_result = run_backtest(fake_prices, fake_positions, cost_bps, max_position)
            # Score only after the warm-up.
            path_metrics.append(performance_metrics(fake_result["pnl"].iloc[warmup:]))
    all_paths = pd.DataFrame(path_metrics)
    logger.info(
        "monte_carlo_backtest: %d paths, blocks of %d rows -> median sharpe %.3f, %.1f%% of paths made money",
        n_paths, block_length, all_paths["sharpe"].median(), 100 * (all_paths["total_pnl"] > 0).mean(),
    )
    return all_paths
```
