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
