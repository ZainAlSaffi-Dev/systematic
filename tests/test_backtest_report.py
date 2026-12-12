"""Known-answer checks for the trade log, round trips, the log switch, the report and the dashboard."""

import logging

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from systematic import backtest, data, signals
from systematic.backtest import charts


@pytest.fixture
def three_rows():
    # The same hand example as test_backtest.py: prices 100 -> 102 -> 101, targets 2, -1, 0.
    # The tests that use it pass max_position=1 (so the 2 is clipped to 1) and
    # cost_bps=10 (0.1% of traded value).
    return pd.Series([100.0, 102.0, 101.0]), pd.Series([2.0, -1.0, 0.0])


@pytest.fixture
def random_pair():
    # Positions that jump around at random, with flat rows mixed in: every kind of
    # trade (open, close, resize, flip) shows up many times.
    pair = data.cointegrated_pair(800, seed=3)
    random_generator = np.random.default_rng(0)
    positions = pd.DataFrame(
        random_generator.integers(-3, 4, size=pair.shape).astype(float), index=pair.index, columns=pair.columns
    )
    positions.iloc[::3] = 0.0
    return pair, positions


@pytest.fixture
def pair_report():
    pair = data.cointegrated_pair(600, seed=3)
    spread_zscore = signals.zscore(pair["A"] - 1.5 * pair["B"], 50).rename("zscore")
    spread_units = pd.Series(0.0, index=pair.index)
    spread_units[spread_zscore > 1] = -1.0
    spread_units[spread_zscore < -1] = 1.0
    positions = pd.DataFrame({"A": spread_units, "B": -1.5 * spread_units})
    return backtest.run_full_backtest(pair, positions, signals=spread_zscore, cost_bps=5)


# ---------------------------------------------------------------------------
# trade_log and round_trips
# ---------------------------------------------------------------------------


def test_trade_log_hand_computed(three_rows):
    prices, positions = three_rows
    trades = backtest.trade_log(prices, positions, cost_bps=10, max_position=1)
    # Row 0: flat -> +1, buy 1 at 100.  Row 1: +1 -> -1, sell 2 at 102.  Row 2: -1 -> 0, buy 1 at 101.
    assert list(trades["time"]) == [0, 1, 2]
    assert list(trades["side"]) == ["buy", "sell", "buy"]
    assert list(trades["units"]) == [1.0, 2.0, 1.0]
    assert list(trades["price"]) == [100.0, 102.0, 101.0]
    assert np.allclose(trades["value"], [100.0, 204.0, 101.0])
    assert np.allclose(trades["cost"], [0.1, 0.204, 0.101])
    assert list(trades["position_before"]) == [0.0, 1.0, -1.0]
    assert list(trades["position_after"]) == [1.0, -1.0, 0.0]


def test_round_trips_hand_computed(three_rows):
    prices, positions = three_rows
    trips = backtest.round_trips(prices, positions, cost_bps=10, max_position=1)
    # Trip 1: long 1 from row 0 to row 1. Gross +2. Opening cost 0.1, and of the 2 units
    # sold at row 1, one closes this trip: 102 * 0.001 = 0.102.
    # Trip 2: short 1 from row 1 to row 2. Gross +1. The other unit sold at row 1 opens it
    # (0.102) and the buy at row 2 closes it (0.101).
    assert list(trips["direction"]) == ["long", "short"]
    assert list(trips["entry_time"]) == [0, 1]
    assert list(trips["exit_time"]) == [1, 2]
    assert list(trips["entry_price"]) == [100.0, 102.0]
    assert list(trips["exit_price"]) == [102.0, 101.0]
    assert list(trips["rows_held"]) == [1, 1]
    assert np.allclose(trips["gross_pnl"], [2.0, 1.0])
    assert np.allclose(trips["cost"], [0.202, 0.203])
    assert np.allclose(trips["pnl"], [1.798, 0.797])
    assert not trips["still_open"].any()


def test_round_trip_resize_stays_one_trip_and_open_trip_is_marked():
    # Long 1, then long 3, then back to long 1: one round trip that never closes.
    prices = pd.Series([10.0, 11.0, 13.0, 12.0])
    positions = pd.Series([1.0, 3.0, 1.0, 1.0])
    trips = backtest.round_trips(prices, positions)
    assert len(trips) == 1
    assert trips.loc[0, "max_units"] == 3.0
    assert trips.loc[0, "still_open"]
    # Still open, so the "exit" is the last row: valued at 12, not closed.
    assert trips.loc[0, "exit_time"] == 3 and trips.loc[0, "exit_price"] == 12.0
    # Held 1 over +1, then 3 over +2, then 1 over -1.
    assert trips.loc[0, "gross_pnl"] == pytest.approx(1.0 + 6.0 - 1.0)
    assert trips.loc[0, "rows_held"] == 3


def test_trades_and_round_trips_add_up_to_the_backtest(random_pair):
    prices, positions = random_pair
    result = backtest.run_backtest(prices, positions, cost_bps=7, max_position=2)
    trades = backtest.trade_log(prices, positions, cost_bps=7, max_position=2)
    trips = backtest.round_trips(prices, positions, cost_bps=7, max_position=2)
    assert trades["value"].sum() == pytest.approx(result["turnover"].sum())
    assert trades["cost"].sum() == pytest.approx(result["cost"].sum())
    assert trips["gross_pnl"].sum() == pytest.approx(result["gross_pnl"].sum())
    assert trips["cost"].sum() == pytest.approx(result["cost"].sum())
    assert trips["pnl"].sum() == pytest.approx(result["pnl"].sum())
    # And asset by asset.
    by_asset = backtest.per_asset_pnl(prices, positions, cost_bps=7, max_position=2).sum()
    assert np.allclose(trips.groupby("asset")["pnl"].sum()[prices.columns], by_asset)
    # The position limit was applied before working out the trades.
    assert trades["position_after"].abs().max() <= 2


def test_never_trading_gives_empty_tables_with_the_right_columns(three_rows):
    prices, positions = three_rows
    trades = backtest.trade_log(prices, positions * 0)
    trips = backtest.round_trips(prices, positions * 0)
    assert len(trades) == 0 and "position_after" in trades.columns
    assert len(trips) == 0 and "still_open" in trips.columns


def test_trade_tables_use_the_series_name_and_reject_bad_inputs(three_rows):
    prices, positions = three_rows
    assert set(backtest.trade_log(prices.rename("OAK"), positions)["asset"]) == {"OAK"}
    assert set(backtest.round_trips(prices.rename("OAK"), positions)["asset"]) == {"OAK"}
    with pytest.raises(ValueError, match="cost_bps"):
        backtest.trade_log(prices, positions, cost_bps=-1)
    with pytest.raises(ValueError, match="NaN"):
        backtest.round_trips(prices, positions.replace(0.0, np.nan))


# ---------------------------------------------------------------------------
# decision_log and set_logging
# ---------------------------------------------------------------------------


def test_decision_log_hand_computed(three_rows):
    prices, positions = three_rows
    signal = pd.Series([0.5, -0.7, 0.1], name="zscore")
    log = backtest.decision_log(prices.rename("OAK"), positions, signals=signal, cost_bps=10, max_position=1)
    assert list(log["price_OAK"]) == [100.0, 102.0, 101.0]
    assert list(log["target_OAK"]) == [1.0, -1.0, 0.0]   # after the limit of 1
    assert list(log["held_OAK"]) == [0.0, 1.0, -1.0]     # the target of the row before
    assert list(log["traded_OAK"]) == [1.0, -2.0, 1.0]
    assert list(log["zscore"]) == [0.5, -0.7, 0.1]
    assert np.allclose(log["pnl"], [-0.1, 1.796, 0.899])
    assert np.allclose(log["equity"], [-0.1, 1.696, 2.595])


def test_decision_log_only_trades_and_bad_signals(random_pair):
    prices, positions = random_pair
    full_log = backtest.decision_log(prices, positions)
    trade_rows = backtest.decision_log(prices, positions, only_trades=True)
    traded = (full_log[["traded_A", "traded_B"]] != 0).any(axis=1)
    assert len(trade_rows) == traded.sum() < len(full_log)
    # The totals are the backtest's own.
    assert np.allclose(full_log["pnl"], backtest.run_backtest(prices, positions)["pnl"])
    with pytest.raises(ValueError, match="same index"):
        backtest.decision_log(prices, positions, signals=pd.Series([1.0, 2.0]))
    with pytest.raises(ValueError, match="rename it"):
        backtest.decision_log(prices, positions, signals=prices["A"].rename("pnl"))


def test_logging_is_silent_until_switched_on_and_silent_again_after(three_rows, capsys, tmp_path):
    prices, positions = three_rows
    backtest.run_backtest(prices, positions)
    assert capsys.readouterr().out == ""

    log_file = tmp_path / "backtest.log"
    backtest.set_logging(True, file=str(log_file))
    try:
        backtest.run_backtest(prices, positions, cost_bps=10)
        printed = capsys.readouterr().out
        assert printed.count("\n") == 1 and printed.startswith("run_backtest: 3 rows x 1 asset(s)")
        # per_asset_pnl backtests each asset on its own but writes ONE line, not one per asset.
        pair = pd.DataFrame({"A": prices, "B": prices})
        backtest.per_asset_pnl(pair, pd.DataFrame({"A": positions, "B": positions}))
        assert capsys.readouterr().out.count("\n") == 1
        # Calling it twice doesn't make every line print twice.
        backtest.set_logging(True)
        backtest.run_backtest(prices, positions)
        assert capsys.readouterr().out.count("\n") == 1
    finally:
        backtest.set_logging(False)
    backtest.run_backtest(prices, positions)
    assert capsys.readouterr().out == ""
    assert "run_backtest: 3 rows" in log_file.read_text()
    assert logging.getLogger("systematic.backtest").handlers == []


def test_every_trade_logging_prints_one_line_per_trade_row_with_the_values(three_rows, capsys):
    prices, positions = three_rows
    signal = pd.Series([0.5, -0.7, 0.1], name="zscore")
    backtest.set_logging(True, every_trade=True)
    try:
        backtest.run_full_backtest(prices, positions, signals=signal)
    finally:
        backtest.set_logging(False)
    trade_lines = [line for line in capsys.readouterr().out.splitlines() if " | " in line]
    assert len(trade_lines) == 3
    assert trade_lines[1].startswith("1 | ") and "traded_asset=-3" in trade_lines[1] and "zscore=-0.7" in trade_lines[1]


# ---------------------------------------------------------------------------
# run_full_backtest and report_from_pnl
# ---------------------------------------------------------------------------


def test_full_backtest_report_agrees_with_the_pieces(pair_report):
    report = pair_report
    assert report["metrics"]["total_pnl"] == pytest.approx(report["result"]["pnl"].sum())
    assert report["asset_pnl"].sum().sum() == pytest.approx(report["metrics"]["total_pnl"])
    assert report["trades"]["cost"].sum() == pytest.approx(report["result"]["cost"].sum())
    assert report["round_trips"]["pnl"].sum() == pytest.approx(report["metrics"]["total_pnl"])
    assert report["sharpe_interval"]["ci_low"] <= report["sharpe_interval"]["ci_high"]
    assert list(report["signals"].columns) == ["zscore"]
    assert report["settings"]["cost_bps"] == 5


def test_full_backtest_on_one_series_and_report_from_pnl():
    prices = (data.ou_process(400, seed=1) + 100).rename("OAK")
    positions = -np.sign(signals.zscore(prices, 30)).fillna(0.0)
    report = backtest.run_full_backtest(prices, positions, cost_bps=2, max_position=0.5)
    assert list(report["asset_pnl"].columns) == ["OAK"]
    assert report["positions"]["OAK"].abs().max() == 0.5   # the limit shows in the report
    pnl_only = backtest.report_from_pnl(report["result"]["pnl"])
    assert pnl_only["metrics"] == report["metrics"]
    assert set(pnl_only) == {"result", "metrics", "sharpe_interval", "settings"}


# ---------------------------------------------------------------------------
# charts and the dashboard
# ---------------------------------------------------------------------------


def test_every_chart_draws_from_plain_pandas(pair_report):
    report = pair_report
    result, trades = report["result"], report["trades"]
    figures = [
        charts.equity_chart(result["pnl"], result["gross_pnl"]),
        charts.period_pnl_chart(result["pnl"]),
        charts.pnl_histogram(result["pnl"]),
        charts.rolling_sharpe_chart(result["pnl"]),
        charts.cost_chart(result),
        charts.trades_chart(report["prices"]["A"], trades[trades["asset"] == "A"], report["positions"]["A"],
                            report["signals"], signal_levels=[-1, 1]),
        charts.trades_chart(report["prices"]["A"]),   # a price and nothing else is fine too
        charts.round_trip_chart(report["round_trips"]),
        charts.asset_pnl_chart(report["asset_pnl"]),
        charts.asset_totals_chart(report["asset_pnl"]),
        charts.positions_chart(report["positions"]),
    ]
    assert all(isinstance(figure, go.Figure) and len(figure.data) > 0 for figure in figures)


def test_trades_chart_draws_every_trade_even_when_the_price_line_is_thinned(pair_report):
    report = pair_report
    trades = report["trades"][report["trades"]["asset"] == "A"]
    figure = charts.trades_chart(report["prices"]["A"], trades, max_points=50)
    traces = {trace.name: trace for trace in figure.data}
    assert len(traces["Price"].x) <= 52
    assert len(traces["Buy"].x) + len(traces["Sell"].x) == len(trades)


def test_period_bars_add_up_to_the_total_with_and_without_dates():
    pnl = pd.Series(np.random.default_rng(0).normal(size=1000))
    assert sum(charts.period_pnl_chart(pnl).data[0].y) == pytest.approx(pnl.sum())
    dated = pnl.set_axis(pd.date_range("2024-01-01", periods=1000, freq="h"))
    figure = charts.period_pnl_chart(dated)
    assert sum(figure.data[0].y) == pytest.approx(pnl.sum())
    assert len(figure.data[0].y) <= 60


def test_dashboard_has_a_tab_for_what_the_report_has_and_nothing_else(pair_report):
    page = backtest.build_dashboard(pair_report, title="Pairs <test>", signal_levels=[-1, 1])
    for tab in ("Overview", "Trades", "Per asset", "Costs", "Risk", "Round trips", "Log"):
        assert f">{tab}</button>" in page
    assert "Pairs &lt;test&gt;" in page and "<test>" not in page   # the title is escaped
    assert "cdn.plot.ly" in page
    # The toolbar button that uploads a chart and its data to Plotly's servers is taken off every chart.
    assert page.count('"modeBarButtonsToRemove": ["sendChartToCloud"]') == page.count('class="plotly-graph-div"')

    pnl_page = backtest.build_dashboard(
        backtest.report_from_pnl(pair_report["result"]["pnl"]), extra_tables={"Folds": pd.DataFrame({"fold": [0, 1]})}
    )
    assert ">Overview</button>" in pnl_page and ">Risk</button>" in pnl_page and ">Folds</button>" in pnl_page
    for missing_tab in ("Trades", "Per asset", "Costs", "Round trips", "Log"):
        assert f">{missing_tab}</button>" not in pnl_page

    # A report with no before-cost PnL doesn't get the caption that describes the before-cost line.
    assert "before costs (grey)" in page and "before costs (grey)" not in pnl_page

    # Trades but no prices: the trades tab is there with its table, without a chart per asset.
    fills_page = backtest.build_dashboard({"result": pair_report["result"], "trades": pair_report["trades"]})
    assert ">Trades</button>" in fills_page and 'data-asset="' not in fills_page and 'data-asset="A"' in page

    with pytest.raises(ValueError, match="result"):
        backtest.build_dashboard({"metrics": {}})


def test_save_and_show_dashboard(pair_report, tmp_path):
    path = backtest.save_dashboard(pair_report, tmp_path / "backtest.html", title="Saved")
    assert path.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    shown = backtest.show_dashboard(pair_report, height=500)
    assert "<iframe" in shown.data and "height: 500px" in shown.data
