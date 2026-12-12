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
