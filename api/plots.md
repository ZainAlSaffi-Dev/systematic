# `systematic.plots`

```python
r"""One chart page that describes a series: what it looks like and how it behaves.

Before you test or model a series (returns, price changes, a spread), look at
it. `plot_series_summary` draws the charts a researcher would otherwise draw
one at a time, on one page, and gives back the numbers it shows:

1. **The series over time**, so you can see jumps, gaps and trends.
2. **Its distribution**: a histogram with two fitted curves and a Q-Q plot.
3. **Its four moments** (mean, standard deviation, skew, kurtosis): marked
   on the histogram for the whole sample, and drawn over time, one panel
   each, so you can see whether they hold still.
4. **Its memory**: the ACF and the PACF (lecture 02d), and the ACF of the
   squared values for the memory of the size of the moves.

The charts are matplotlib images, the kind the lectures draw. The charts of
`systematic.backtest` are plotly charts that respond to the mouse. This
module describes a series before you trade it. Those describe a backtest.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from systematic import stats_tests
from systematic.signals import log_returns


def plot_series_summary(
    series,
    from_prices: bool = False,
    lags: int = 20,
    window: int = 50,
    bins: int = 50,
    title: str | None = None,
) -> pd.DataFrame:
    r"""Draw one page of charts that describes a series, and return its summary numbers.

    Why you'd use it: it is the first look at any series. One call shows the
    series over time, the shape of its distribution, its autocorrelation and
    whether its volatility changes, so you know which tests and models are
    worth running next.

    The page has four rows of panels:

    - **The series over time** (the price too, if `from_prices=True`).
    - **Summary numbers**: the table this function returns.
    - **Histogram** with a fitted normal curve and a fitted Student t curve.
      The Student t has one extra number, its degrees of freedom, that sets
      how fat the tails are. If the t curve follows the bars and the normal
      curve does not, the series has fat tails. The mean and one standard
      deviation either side of it are drawn as vertical lines, and the skew
      and the excess kurtosis are in the title: the four moments of the
      whole sample.
    - **Q-Q plot**: the sorted values against the values a normal
      distribution would give. Dots on the line = normal. Dots that bend
      away at both ends = fat tails.
    - **The four moments over time**: the mean, the standard deviation, the
      skew and the excess kurtosis of the last `window` rows, one panel
      each. The dashed line is the whole-sample value. A moment that stays
      near its dashed line is steady. One that drifts away for long
      stretches means the distribution is changing.
    - **ACF and PACF**: is there memory from one row to the next?
    - **ACF of the squared values**: bars outside the band mean big moves
      follow big moves (volatility clustering).

    Args:
        series: a pandas Series (or a list or array) of returns, price
            changes or a spread. One value per row, in time order.
        from_prices: set to True if `series` is a price. The price is drawn
            in its own panel and everything else describes its log returns.
        lags: how many lags the ACF and PACF panels show.
        window: how many rows each of the four moments over time looks back over.
        bins: how many bars the histogram has.
        title: the heading of the page. None = the name of the Series.

    Returns:
        A DataFrame with one column, `value`, and one row per number: the
        row count, the four moments, the smallest and largest value, the
        fitted Student t degrees of freedom (above about 100 the t is the
        same curve as a normal), the lag-1 autocorrelation, and
        the p-values of the ADF, Ljung-Box and Jarque-Bera tests. The page
        of charts is the current matplotlib figure: it shows by itself in a
        notebook, and `plt.savefig("summary.png")` saves it from a script.

    Note: Changing this for your data:
        Pass returns or changes, not prices, unless you set
        `from_prices=True`. For a spread, pass the spread itself: its level
        is what you trade. For returns inside trading sessions, compute them
        per session first so no row pairs one day's close with the next
        day's open.

    Warning: When it breaks:
        The histogram, the moments and the ACF mean nothing on a raw price,
        because a price has no fixed mean. The skew and the kurtosis of 50
        rows are noisy, and one large value moves them until it leaves the
        window: raise `window` before reading much into them. A price that moves in whole
        ticks gives changes that sit on a few numbers, and neither fitted
        curve describes them: read the bars. On a short series `lags` and
        `window` are cut down to fit. On 100,000 rows the call takes about
        5 seconds. The p-values are for one series: if
        you run this on 50 assets, correct them with
        `stats_tests.benjamini_hochberg` before believing any of them.

    Examples:
        >>> summary = plot_series_summary(prices["AENO"], from_prices=True)
        >>> summary.loc["excess kurtosis", "value"]
    """
    if isinstance(series, pd.DataFrame):
        raise ValueError("series must be one column, got a DataFrame: pick a column first, e.g. prices['AENO']")
    series = series if isinstance(series, pd.Series) else pd.Series(np.asarray(series, dtype=float))
    name = title or (str(series.name) if series.name is not None else "series")

    if from_prices:
        stats_tests._clean_series(series, name="series")       # no NaNs, long enough, not constant
        values = log_returns(series).dropna()                  # row 0 has no earlier price, so it is dropped
        values_label = "log returns"
    else:
        values, values_label = series, "values"
    stats_tests._clean_series(values, name="series")

    # The ACF needs more rows than lags, the PACF needs twice as many, and a rolling window can't be longer than the data.
    lags = min(lags, len(values) // 2 - 1)
    window = min(window, len(values) // 2)

    # --- The numbers -------------------------------------------------------
    normality = stats_tests.normality_test(values)             # gives the skew, the excess kurtosis and Jarque-Bera
    # Fit a Student t by maximum likelihood. It returns the degrees of freedom, the centre and the width.
    t_freedom, t_centre, t_width = stats.t.fit(values.to_numpy())
    summary = pd.DataFrame({"value": {
        "rows": len(values),
        "mean": values.mean(),
        "standard deviation": values.std(),
        "skew": normality["skew"],
        "excess kurtosis": normality["excess_kurtosis"],
        "smallest": values.min(),
        "largest": values.max(),
        "Student t degrees of freedom": t_freedom,
        "autocorrelation at lag 1": values.autocorr(1),
        "ADF p-value": stats_tests.adf_test(values)["p_value"],
        "Ljung-Box p-value": stats_tests.ljung_box_test(values, lags=lags)["p_value"],
        "Jarque-Bera p-value": normality["p_value"],
    }})

    # Above about 100 degrees of freedom a Student t is the same curve as a normal, and the fitted number is not meaningful.
    t_freedom_text = f"{t_freedom:.1f}" if t_freedom < 100 else "over 100"

    # --- The page: 4 rows of named panels -----------------------------------
    # The grid is 12 columns wide. A name repeated 4 times is a panel 4 columns wide, so rows of 2, 3 and 4 panels all fit.
    moment_names = ["mean", "standard deviation", "skew", "excess kurtosis"]
    figure, panels = plt.subplot_mosaic(
        [
            (["price"] * 4 if from_prices else ["over time"] * 4) + ["over time"] * 4 + ["numbers"] * 4,
            ["histogram"] * 6 + ["qq"] * 6,
            [f"rolling {moment}" for moment in moment_names for _ in range(3)],
            ["acf"] * 4 + ["pacf"] * 4 + ["acf of squares"] * 4,
        ],
        figsize=(15, 15), layout="constrained",
    )
    figure.suptitle(f"{name}: {len(values):,} {values_label}", fontsize=14)

    if from_prices:
        series.plot(ax=panels["price"], title="Price", linewidth=0.8)
    values.plot(ax=panels["over time"], title=f"The {values_label} over time", linewidth=0.8)
    panels["over time"].axhline(values.mean(), color="black", linestyle="--", linewidth=0.8)   # the mean

    # The numbers as a table inside the page. 4 significant digits is enough to read.
    shown = {label: f"{value:.4g}" for label, value in summary["value"].items()}
    shown["rows"] = f"{len(values):,}"
    shown["Student t degrees of freedom"] = t_freedom_text
    panels["numbers"].axis("off")
    # bbox=[0, 0, 1, 1] makes the table fill its panel exactly, so it can't run into the title.
    table = panels["numbers"].table(cellText=list(shown.items()), cellLoc="left", edges="horizontal", bbox=[0, 0, 1, 1],
                                    colWidths=[0.62, 0.38])       # the labels are longer than the numbers
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    panels["numbers"].set_title("Summary numbers")

    # Histogram with the two fitted curves. density=True makes the bars and the curves share one scale.
    panels["histogram"].hist(values, bins=bins, density=True, alpha=0.5)
    grid = np.linspace(values.min(), values.max(), 400)
    panels["histogram"].plot(grid, stats.norm.pdf(grid, values.mean(), values.std()), label="fitted normal")
    panels["histogram"].plot(grid, stats.t.pdf(grid, t_freedom, t_centre, t_width), linestyle="--",
                             label=f"fitted Student t, degrees of freedom {t_freedom_text}")
    # The first two moments as lines on the bars: the mean, and one standard deviation either side of it.
    panels["histogram"].axvline(values.mean(), color="black", linewidth=1, label="mean")
    for side in (-1, 1):
        panels["histogram"].axvline(values.mean() + side * values.std(), color="black", linestyle=":", linewidth=1,
                                    label="1 standard deviation either side" if side == 1 else None)
    # The third and fourth moments describe the shape, so they go in the title.
    panels["histogram"].set_title(
        f"Histogram and fitted distributions (skew {normality['skew']:.2f}, excess kurtosis {normality['excess_kurtosis']:.2f})")
    panels["histogram"].legend(fontsize=8)

    # Q-Q plot: probplot sorts the values and draws them against what a normal distribution would give.
    stats.probplot(values, dist="norm", plot=panels["qq"])
    panels["qq"].set(title="Q-Q plot against a normal", xlabel="what a normal would give", ylabel=f"sorted {values_label}")

    # The four moments over time: each one computed on the last `window` rows. pandas' kurt() is already the excess kurtosis.
    last_rows = values.rolling(window)
    moments_over_time = [last_rows.mean(), last_rows.std(), last_rows.skew(), last_rows.kurt()]
    for moment, over_time in zip(moment_names, moments_over_time):
        panel = panels[f"rolling {moment}"]
        over_time.plot(ax=panel, title=f"{moment.capitalize()} of the last {window} rows", linewidth=0.8)
        panel.axhline(summary.loc[moment, "value"], color="black", linestyle="--", linewidth=0.8)   # the whole-sample value

    for panel_name in ["price", "over time"] + [f"rolling {moment}" for moment in moment_names]:
        if panel_name in panels:
            panels[panel_name].tick_params(axis="x", labelrotation=30)      # long timestamps would run into each other

    # zero=False leaves out lag 0, which is always 1. The shaded band is what a series with no memory would give.
    chart_settings = {"lags": lags, "zero": False, "auto_ylims": True}
    plot_acf(values, ax=panels["acf"], title="ACF", bartlett_confint=False, **chart_settings)
    plot_pacf(values, ax=panels["pacf"], title="PACF", method="ywm", **chart_settings)
    plot_acf(values ** 2, ax=panels["acf of squares"], title="ACF of the squared values", bartlett_confint=False, **chart_settings)
    for panel_name in ("acf", "pacf", "acf of squares"):
        panels[panel_name].set_xlabel("lag")
    return summary
```
