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
