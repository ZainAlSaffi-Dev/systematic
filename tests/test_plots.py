"""Tests for systematic.plots: the numbers the summary page reports are checked against planted answers.

The charts themselves can't be judged by a test. What can be checked is that
the page has every panel, that the numbers it prints match an independent
calculation, and that input it can't describe raises a clear error.
"""

import matplotlib

matplotlib.use("Agg")  # draw into memory: no window opens while the tests run

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

from systematic import data, plots

MOMENTS = ["mean", "standard deviation", "skew", "excess kurtosis"]
PANELS = {"over time", "numbers", "histogram", "qq", "acf", "pacf", "acf of squares"} | {f"rolling {moment}" for moment in MOMENTS}


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def panel_names() -> set:
    return {panel.get_label() for panel in plt.gcf().axes}


def test_summary_numbers_match_an_independent_calculation():
    values = pd.Series(np.random.default_rng(0).normal(0.5, 2.0, 2000), name="noise")
    summary = plots.plot_series_summary(values)["value"]
    assert summary["rows"] == 2000
    assert summary["mean"] == pytest.approx(values.mean())
    assert summary["standard deviation"] == pytest.approx(values.std())
    assert summary["skew"] == pytest.approx(scipy_stats.skew(values))
    assert summary["excess kurtosis"] == pytest.approx(scipy_stats.kurtosis(values))
    assert (summary["smallest"], summary["largest"]) == (values.min(), values.max())
    # Planted: a bell curve with no memory. Nothing should look unusual.
    assert abs(summary["skew"]) < 0.2 and abs(summary["excess kurtosis"]) < 0.3
    assert summary["Jarque-Bera p-value"] > 0.05 and summary["Ljung-Box p-value"] > 0.05
    assert summary["ADF p-value"] < 0.01
    assert panel_names() == PANELS
    assert plt.gcf().get_suptitle().startswith("noise: 2,000 values")
    # Each of the four moments has a panel over time: a rolling line and a dashed line at the whole-sample value.
    panels = {panel.get_label(): panel for panel in plt.gcf().axes}
    rolling_values = {"mean": values.rolling(50).mean(), "standard deviation": values.rolling(50).std(),
                      "skew": values.rolling(50).skew(), "excess kurtosis": values.rolling(50).kurt()}
    for moment in MOMENTS:
        rolling_line, whole_sample_line = panels[f"rolling {moment}"].get_lines()
        np.testing.assert_allclose(rolling_line.get_ydata(), rolling_values[moment].to_numpy())
        assert whole_sample_line.get_ydata()[0] == pytest.approx(summary[moment])
    # The histogram marks the mean and one standard deviation either side of it.
    marked = sorted(line.get_xdata()[0] for line in panels["histogram"].get_lines() if line.get_linestyle() in ("-", ":") and len(line.get_xdata()) == 2)
    assert marked == pytest.approx([values.mean() - values.std(), values.mean(), values.mean() + values.std()])


def test_fat_tails_and_memory_show_up_in_the_numbers():
    generator = np.random.default_rng(1)
    fat_tailed = generator.standard_t(4, size=5000)
    summary = plots.plot_series_summary(fat_tailed)["value"]
    assert summary["excess kurtosis"] > 1
    assert 3 < summary["Student t degrees of freedom"] < 5.5     # planted: 4
    assert summary["Jarque-Bera p-value"] < 0.01

    reverting = data.ou_process(1000, half_life=5, seed=2)          # a spread: each value is close to the one before
    summary = plots.plot_series_summary(reverting)["value"]
    assert summary["autocorrelation at lag 1"] == pytest.approx(reverting.autocorr(1))
    assert summary["Ljung-Box p-value"] < 0.05


def test_from_prices_describes_the_log_returns_and_draws_the_price():
    prices = np.exp(data.random_walk(500, seed=3) / 100)          # a positive price
    summary = plots.plot_series_summary(prices, from_prices=True, title="made-up asset")["value"]
    returns = np.log(prices).diff().dropna()
    assert summary["rows"] == 499
    assert summary["mean"] == pytest.approx(returns.mean())
    assert panel_names() == PANELS | {"price"}
    assert plt.gcf().get_suptitle() == "made-up asset: 499 log returns"


def test_input_type_does_not_matter_and_short_series_still_draw():
    series = data.ou_process(300, half_life=20, seed=5)
    dated = series.set_axis(pd.date_range("2024-01-01", periods=300, freq="D"))
    results = [plots.plot_series_summary(values)["value"] for values in (series, series.to_numpy(), list(series), dated)]
    for result in results[1:]:
        pd.testing.assert_series_equal(result, results[0])
    # 25 rows is fewer than twice the default 20 lags and less than the default window: both are cut down.
    assert plots.plot_series_summary(series.iloc[:25])["value"]["rows"] == 25
    assert panel_names() == PANELS


@pytest.mark.parametrize("problem", ["nan", "infinite", "constant", "too short", "table", "negative price"])
def test_input_it_cannot_describe_raises_a_clear_error(problem):
    values = data.random_walk(200, seed=1).diff().dropna()
    arguments = {}
    if problem == "nan":
        values.iloc[17] = np.nan
    elif problem == "infinite":
        values.iloc[17] = np.inf
    elif problem == "constant":
        values = pd.Series(np.full(200, 3.0))
    elif problem == "too short":
        values = values.iloc[:5]
    elif problem == "table":
        values = values.to_frame()
    else:
        arguments = {"from_prices": True}                           # changes go below 0, and a price can't
    with pytest.raises(ValueError):
        plots.plot_series_summary(values, **arguments)
