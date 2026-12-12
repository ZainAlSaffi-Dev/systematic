"""Stress tests for the trade tables, the log, the charts and the dashboard of backtest/.

Everything new in the backtest folder is built on `run_backtest`, so the main
check is that nothing new ever disagrees with it:

1. **A second bookkeeping method for round trips and trades.** The tests walk
   every asset row by row in a plain loop (open, resize, flip, close, still
   open at the end) and compare each round trip and each trade with the
   vectorised tables. Every total is also checked against the engine, overall
   and per asset.
2. **Awkward inputs.** Negative prices (a spread as one asset), fractional
   units, a position limit of 0, positions that touch zero for one row, and
   indexes that are dates with gaps, strings, repeated labels or not sorted.
3. **Charts add up.** The bars, lines and markers a chart draws must add up
   to the numbers they were drawn from, and no chart may raise on an edge input.
4. **The dashboard is safe.** Asset names, titles and table names full of HTML
   can't open a script tag or break the asset picker.
5. **The log switch leaves no trace.** After `set_logging(False)` the logger has
   no handler of ours and prints nothing.

Seven of these tests were written against bugs they exposed. The bugs are fixed, and the
tests stay so they can't come back.
"""

import html
import logging
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from systematic import backtest
from systematic.backtest import charts

SEEDS = range(30)
INDEX_KINDS = ["range", "dates_with_gaps", "strings", "repeated_labels", "unsorted_dates"]
LOGGER = logging.getLogger("systematic.backtest")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_index(kind: str, n_rows: int, rng: np.random.Generator) -> pd.Index:
    """An index of one awkward kind. The trade tables must not care which one they get."""
    if kind == "range":
        return pd.RangeIndex(n_rows)
    if kind == "dates_with_gaps":
        # Random gaps of 1 to 5 days, like a calendar with weekends and holidays.
        return pd.DatetimeIndex(pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(1, 6, n_rows).cumsum(), "D"))
    if kind == "strings":
        return pd.Index([f"row_{number:03d}" for number in range(n_rows)])
    if kind == "repeated_labels":
        # Several rows per label, like a timestamp that restarts every day.
        return pd.Index(np.arange(n_rows) // 3)
    return pd.date_range("2024-01-01", periods=n_rows, freq="h")[::-1]


def random_case(seed: int, index_kind: str | None = None, n_rows: int | None = None):
    """Random prices and targets with every kind of trade, plus random settings.

    Prices can sit below zero (a spread), targets are fractional, and about half
    the targets are 0 so positions open and close often and touch zero for a single row.
    """
    rng = np.random.default_rng(seed)
    n_rows = int(rng.integers(2, 40)) if n_rows is None else n_rows
    n_assets = int(rng.integers(1, 4))
    index = make_index(index_kind or INDEX_KINDS[seed % len(INDEX_KINDS)], n_rows, rng)
    columns = [f"asset_{number}" for number in range(n_assets)]
    level = float(rng.choice([-60.0, 0.0, 100.0]))
    prices = pd.DataFrame(level + rng.normal(0, 3, (n_rows, n_assets)).cumsum(axis=0), index=index, columns=columns)
    choices = np.array([-3.0, -1.5, -0.25, 0.0, 0.0, 0.0, 0.5, 1.0, 2.5])
    positions = pd.DataFrame(rng.choice(choices, (n_rows, n_assets)), index=index, columns=columns)
    cost_bps = float(rng.choice([0.0, 2.5, 40.0]))
    max_position = [None, 0.0, 1.0, 2.0][int(rng.integers(0, 4))]
    return prices, positions, cost_bps, max_position


def walk_round_trips(prices: pd.Series, targets: pd.Series, cost_bps: float, max_position) -> list[dict]:
    """The slow, obvious way: walk one asset row by row and open, grow, flip and close trips by hand."""
    price_values = prices.to_numpy(dtype=float)
    target_values = targets.to_numpy(dtype=float)
    if max_position is not None:
        target_values = np.clip(target_values, -max_position, max_position)
    trips, open_trip, held = [], None, 0.0
    for row_number, (price, target) in enumerate(zip(price_values, target_values)):
        cost_per_unit = abs(price) * cost_bps / 10_000
        # The units held coming into this row earn the move since the last row, for the open trip.
        if held != 0:
            open_trip["gross_pnl"] += held * (price - price_values[row_number - 1])
            open_trip["rows_held"] += 1
        if np.sign(target) == np.sign(held):
            # Same side (or flat to flat): a resize of the open trip, if there is one.
            if held != 0:
                open_trip["cost"] += abs(target - held) * cost_per_unit
                open_trip["max_units"] = max(open_trip["max_units"], abs(target))
        else:
            if held != 0:
                # Closing: pay to get flat, and the trip ends on this row.
                open_trip["cost"] += abs(held) * cost_per_unit
                open_trip.update(exit_row=row_number, still_open=False)
                trips.append(open_trip)
                open_trip = None
            if target != 0:
                open_trip = {
                    "entry_row": row_number, "direction": "long" if target > 0 else "short",
                    "max_units": abs(target), "rows_held": 0, "gross_pnl": 0.0,
                    "cost": abs(target) * cost_per_unit,
                }
        held = target
    if open_trip is not None:
        # Still on at the last row: valued there, not closed.
        open_trip.update(exit_row=len(price_values) - 1, still_open=True)
        trips.append(open_trip)
    return trips


def make_report(seed: int, asset_names: list, n_rows: int = 60, signal_names=("zscore",), cost_bps: float = 5.0):
    """A full report on random data with the asset and signal names given."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-01", periods=n_rows, freq="D")
    prices = pd.DataFrame(100 + rng.normal(0, 1, (n_rows, len(asset_names))).cumsum(axis=0), index=index, columns=asset_names)
    positions = pd.DataFrame(rng.choice([-2.0, 0.0, 0.0, 1.0], (n_rows, len(asset_names))), index=index, columns=asset_names)
    signal_table = pd.DataFrame({name: rng.normal(size=n_rows) for name in signal_names}, index=index)
    return backtest.run_full_backtest(prices, positions, signals=signal_table, cost_bps=cost_bps)


# ---------------------------------------------------------------------------
# round_trips and trade_log against the engine
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_round_trips_and_trades_add_up_to_the_engine_overall_and_per_asset(seed):
    prices, positions, cost_bps, max_position = random_case(seed)
    result = backtest.run_backtest(prices, positions, cost_bps, max_position)
    trips = backtest.round_trips(prices, positions, cost_bps, max_position)
    trades = backtest.trade_log(prices, positions, cost_bps, max_position)

    # Round trips split the PnL and the cost between trips without losing or double counting any.
    np.testing.assert_allclose(trips["pnl"].astype(float).sum(), result["pnl"].sum(), atol=1e-9)
    np.testing.assert_allclose(trips["gross_pnl"].astype(float).sum(), result["gross_pnl"].sum(), atol=1e-9)
    np.testing.assert_allclose(trips["cost"].astype(float).sum(), result["cost"].sum(), atol=1e-9)
    # The trade log lists every unit traded: its value is the turnover, its cost the cost.
    np.testing.assert_allclose(trades["value"].sum(), result["turnover"].sum(), atol=1e-9)
    np.testing.assert_allclose(trades["cost"].sum(), result["cost"].sum(), atol=1e-9)

    # The same, one asset at a time, against the engine run on that asset alone.
    for asset in prices.columns:
        asset_result = backtest.run_backtest(prices[asset], positions[asset], cost_bps, max_position)
        asset_trips = trips[trips["asset"] == asset]
        asset_trades = trades[trades["asset"] == asset]
        np.testing.assert_allclose(asset_trips["pnl"].astype(float).sum(), asset_result["pnl"].sum(), atol=1e-9)
        np.testing.assert_allclose(asset_trades["cost"].sum(), asset_result["cost"].sum(), atol=1e-9)
        # Both tables charge the same costs to the same asset.
        np.testing.assert_allclose(asset_trades["cost"].sum(), asset_trips["cost"].astype(float).sum(), atol=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_round_trips_match_a_row_by_row_walk(seed):
    prices, positions, cost_bps, max_position = random_case(seed)
    trips = backtest.round_trips(prices, positions, cost_bps, max_position)
    expected_rows = []
    for asset in prices.columns:
        for trip in walk_round_trips(prices[asset], positions[asset], cost_bps, max_position):
            expected_rows.append({**trip, "asset": asset})
    # The library orders by entry row, and keeps column order inside one row.
    asset_order = {asset: number for number, asset in enumerate(prices.columns)}
    expected_rows.sort(key=lambda trip: (trip["entry_row"], asset_order[trip["asset"]]))

    assert len(trips) == len(expected_rows)
    for (row_label, actual), expected in zip(trips.iterrows(), expected_rows):
        assert actual["asset"] == expected["asset"]
        assert actual["direction"] == expected["direction"]
        # Times are compared as labels of the right row, which also works for repeated or unsorted labels.
        assert actual["entry_time"] == prices.index[expected["entry_row"]]
        assert actual["exit_time"] == prices.index[expected["exit_row"]]
        assert actual["entry_price"] == prices[expected["asset"]].iloc[expected["entry_row"]]
        assert actual["exit_price"] == prices[expected["asset"]].iloc[expected["exit_row"]]
        assert actual["rows_held"] == expected["rows_held"]
        assert actual["still_open"] == expected["still_open"]
        assert actual["max_units"] == pytest.approx(expected["max_units"])
        assert actual["gross_pnl"] == pytest.approx(expected["gross_pnl"], abs=1e-9)
        assert actual["cost"] == pytest.approx(expected["cost"], abs=1e-12)
        assert actual["pnl"] == pytest.approx(expected["gross_pnl"] - expected["cost"], abs=1e-9)
        # rows_held counts price moves, and a trip can only earn moves between its entry and exit.
        assert actual["rows_held"] <= expected["exit_row"] - expected["entry_row"]


@pytest.mark.parametrize("seed", SEEDS)
def test_trade_log_matches_a_row_by_row_walk(seed):
    prices, positions, cost_bps, max_position = random_case(seed)
    trades = backtest.trade_log(prices, positions, cost_bps, max_position)
    limited = positions if max_position is None else positions.clip(-max_position, max_position)
    expected_rows = []
    held = np.zeros(prices.shape[1])
    for row_number in range(len(prices)):
        for asset_number, asset in enumerate(prices.columns):
            target = limited.iloc[row_number, asset_number]
            units = target - held[asset_number]
            if units != 0:
                price = prices.iloc[row_number, asset_number]
                expected_rows.append((
                    prices.index[row_number], asset, "buy" if units > 0 else "sell", abs(units), price,
                    abs(units) * abs(price) * cost_bps / 10_000, held[asset_number], target,
                ))
            held[asset_number] = target
    # Oldest first, assets in column order inside one row.
    assert len(trades) == len(expected_rows)
    for (row_label, actual), expected in zip(trades.iterrows(), expected_rows):
        time, asset, side, units, price, cost, before, after = expected
        assert (actual["time"], actual["asset"], actual["side"]) == (time, asset, side)
        assert actual["units"] == pytest.approx(units)
        assert actual["price"] == price
        assert actual["cost"] == pytest.approx(cost, abs=1e-12)
        assert (actual["position_before"], actual["position_after"]) == (before, after)
        # The size and side of a trade are the change in position.
        signed_units = actual["units"] if actual["side"] == "buy" else -actual["units"]
        assert actual["position_after"] - actual["position_before"] == pytest.approx(signed_units)


@pytest.mark.parametrize("index_kind", INDEX_KINDS)
def test_a_series_gets_the_same_tables_as_a_one_column_frame(index_kind):
    prices, positions, cost_bps, max_position = random_case(7, index_kind=index_kind, n_rows=50)
    price_series = prices.iloc[:, 0].rename("OAK")
    position_series = positions.iloc[:, 0].rename("anything")
    frame_trades = backtest.trade_log(price_series.to_frame(), position_series.to_frame("OAK"), cost_bps, max_position)
    series_trades = backtest.trade_log(price_series, position_series, cost_bps, max_position)
    pd.testing.assert_frame_equal(series_trades, frame_trades)
    frame_trips = backtest.round_trips(price_series.to_frame(), position_series.to_frame("OAK"), cost_bps, max_position)
    series_trips = backtest.round_trips(price_series, position_series, cost_bps, max_position)
    pd.testing.assert_frame_equal(series_trips, frame_trips)
    # The asset is named after the price Series, whatever the position Series is called.
    assert set(series_trades["asset"]) <= {"OAK"}


@pytest.mark.parametrize("asset_name", [7, "A B", "x/y", "<b>", 2.5])
def test_odd_asset_names_survive_both_tables(asset_name):
    prices = pd.Series([10.0, 11.0, 9.0, 12.0], name=asset_name)
    positions = pd.Series([1.0, -1.0, 0.0, 2.0])
    assert set(backtest.trade_log(prices, positions)["asset"]) == {asset_name}
    assert set(backtest.round_trips(prices, positions)["asset"]) == {asset_name}


def test_round_trip_edge_shapes():
    prices = pd.Series([10.0, 12.0, 11.0, 13.0, 15.0])
    # Opened on the very last row: one trip, nothing earned yet, the opening cost paid.
    last_row = backtest.round_trips(prices, pd.Series([0.0, 0.0, 0.0, 0.0, 3.0]), cost_bps=100)
    assert len(last_row) == 1 and last_row["rows_held"].iloc[0] == 0 and bool(last_row["still_open"].iloc[0])
    assert last_row["entry_time"].iloc[0] == last_row["exit_time"].iloc[0] == 4
    assert last_row["cost"].iloc[0] == pytest.approx(3 * 15 * 0.01)
    # Long, flat for exactly one row, long again: two trips, not one.
    touch_zero = backtest.round_trips(prices, pd.Series([1.0, 1.0, 0.0, 1.0, 1.0]))
    assert list(touch_zero["exit_time"]) == [2, 4] and list(touch_zero["still_open"]) == [False, True]
    # A limit of 0 means nothing is ever held.
    assert backtest.round_trips(prices, pd.Series([5.0, -5.0, 5.0, 0.0, 1.0]), max_position=0.0).empty
    assert backtest.trade_log(prices, pd.Series([5.0, -5.0, 5.0, 0.0, 1.0]), max_position=0.0).empty


def test_an_empty_round_trip_table_has_number_columns():
    trips = backtest.round_trips(pd.Series([1.0, 2.0, 3.0]), pd.Series([0.0, 0.0, 0.0]))
    assert pd.api.types.is_float_dtype(trips["pnl"]) and pd.api.types.is_integer_dtype(trips["rows_held"])


# ---------------------------------------------------------------------------
# decision_log
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_decision_log_totals_equal_run_backtest(seed):
    prices, positions, cost_bps, max_position = random_case(seed)
    signal = pd.Series(np.random.default_rng(seed).normal(size=len(prices)), index=prices.index)
    result = backtest.run_backtest(prices, positions, cost_bps, max_position)
    log = backtest.decision_log(prices, positions, signals=signal, cost_bps=cost_bps, max_position=max_position)
    assert log.index.equals(prices.index)
    for total in ("gross_pnl", "cost", "pnl", "equity"):
        np.testing.assert_allclose(log[total].to_numpy(), result[total].to_numpy(), atol=1e-12)
    # A Series signal with no name is called "signal", and is copied in unchanged.
    np.testing.assert_array_equal(log["signal"].to_numpy(), signal.to_numpy())
    for asset in prices.columns:
        target, held, traded = log[f"target_{asset}"], log[f"held_{asset}"], log[f"traded_{asset}"]
        # held is the target of the row before (flat on row 0), and traded is the step between them.
        np.testing.assert_array_equal(held.to_numpy(), np.r_[0.0, target.to_numpy()[:-1]])
        np.testing.assert_allclose(traded.to_numpy(), (target - held).to_numpy())
        if max_position is not None:
            assert target.abs().max() <= max_position
    # only_trades keeps exactly the rows the trade log has trades on.
    trades = backtest.trade_log(prices, positions, cost_bps, max_position)
    only_trades = backtest.decision_log(prices, positions, cost_bps=cost_bps, max_position=max_position, only_trades=True)
    traded_rows = (log.filter(like="traded_") != 0).any(axis=1).to_numpy()
    assert len(only_trades) == traded_rows.sum()
    assert len(trades) == int((log.filter(like="traded_") != 0).to_numpy().sum())


def test_decision_log_signal_names_that_clash_are_refused():
    prices, positions = pd.Series([1.0, 2.0, 3.0], name="OAK"), pd.Series([0.0, 1.0, 0.0])
    for clashing_name in ("price_OAK", "pnl", "equity"):
        with pytest.raises(ValueError, match="rename it"):
            backtest.decision_log(prices, positions, signals=pd.Series([1.0, 2.0, 3.0], name=clashing_name))
    # Non-string signal names are turned into text.
    log = backtest.decision_log(prices, positions, signals=pd.DataFrame({0: [1.0, 2.0, 3.0], 1: [4.0, 5.0, 6.0]}))
    assert {"0", "1"} <= set(log.columns)


def test_decision_log_refuses_two_asset_names_that_print_the_same():
    # The log's columns are named "price_<asset>". Assets 1 and "1" would both become
    # "price_1" and one would overwrite the other, so the function must say so.
    prices = pd.DataFrame({1: [1.0, 2.0, 3.0], "1": [5.0, 6.0, 7.0]})
    positions = pd.DataFrame({1: [1.0, 1.0, 0.0], "1": [0.0, 2.0, 2.0]})
    with pytest.raises(ValueError, match="print the same"):
        backtest.decision_log(prices, positions)


@pytest.mark.parametrize("signal_name", ["traded_volume", "held_out", "price_gap", "target_level"])
def test_a_signal_named_like_a_per_asset_column_is_refused(signal_name):
    # The per-trade log and the dashboard find the traded rows by the "traded_" prefix.
    # A signal called "traded_volume" would make every row look like a trade, so
    # decision_log refuses the name before that can happen.
    prices, positions = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]), pd.Series([0.0, 1.0, 1.0, 1.0, 1.0])
    signal = pd.Series([9.0, 9.0, 9.0, 9.0, 9.0], name=signal_name)
    with pytest.raises(ValueError, match="rename it"):
        backtest.decision_log(prices, positions, signals=signal)


# ---------------------------------------------------------------------------
# set_logging
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_logging_leaves_no_trace_after_switching_off(seed, tmp_path, capsys):
    rng = np.random.default_rng(seed)
    prices, positions = pd.Series([1.0, 2.0, 4.0]), pd.Series([1.0, -1.0, 0.0])
    handlers_before = list(LOGGER.handlers)
    opened_handlers = []
    try:
        # A random run of switch-ons with and without a file and per-trade lines.
        for call_number in range(int(rng.integers(1, 6))):
            log_file = str(tmp_path / f"run_{call_number}.log") if rng.random() < 0.5 else None
            backtest.set_logging(True, every_trade=bool(rng.random() < 0.5), file=log_file)
            opened_handlers.extend(handler for handler in LOGGER.handlers if handler not in handlers_before)
            # Never more than one screen handler and one file handler at once.
            assert len(LOGGER.handlers) - len(handlers_before) == 1 + (log_file is not None)
            backtest.run_backtest(prices, positions)
            assert capsys.readouterr().out.count("run_backtest:") == 1
    finally:
        backtest.set_logging(False)
    assert LOGGER.handlers == handlers_before
    assert LOGGER.propagate is True and LOGGER.getEffectiveLevel() >= logging.WARNING
    # Every file the switch opened is closed again.
    assert all(getattr(handler, "stream", None) is None for handler in opened_handlers if isinstance(handler, logging.FileHandler))
    backtest.run_full_backtest(prices, positions)
    assert capsys.readouterr().out == ""


def test_the_log_is_silent_before_it_is_switched_on_even_when_the_root_logger_is_verbose():
    # A fresh Python process, so this sees the state straight after import: a notebook
    # that ran logging.basicConfig(level=INFO) must not get library lines it never asked for.
    script = (
        "import logging, sys\n"
        "logging.basicConfig(level=logging.INFO, stream=sys.stdout)\n"
        "import pandas as pd\n"
        "from systematic import backtest\n"
        "backtest.run_backtest(pd.Series([1.0, 2.0]), pd.Series([1.0, 0.0]))\n"
    )
    finished = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert finished.stdout == "" and finished.stderr == ""


# ---------------------------------------------------------------------------
# run_full_backtest and report_from_pnl on tiny and odd inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prices,positions", [
    (pd.Series([1.0, 2.0]), pd.Series([1.0, 0.0])),                    # 2 rows
    (pd.Series([1.0, 2.0, 4.0]), pd.Series([0.0, 0.0, 0.0])),           # never trades
    (pd.Series([5.0, 5.0, 5.0]), pd.Series([1.0, 1.0, 1.0])),           # constant PnL of zero
    (pd.Series([-3.0, -1.0, -2.0], name=None), pd.Series([2.0, -2.0, 1.0])),  # negative prices, no name
])
def test_full_backtest_on_tiny_inputs_agrees_with_the_engine(prices, positions):
    report = backtest.run_full_backtest(prices, positions, signals=pd.Series([0.1, 0.2, 0.3][: len(prices)]), cost_bps=10)
    result = backtest.run_backtest(prices, positions, cost_bps=10)
    pd.testing.assert_frame_equal(report["result"], result)
    assert report["metrics"]["total_pnl"] == pytest.approx(result["pnl"].sum())
    interval = report["sharpe_interval"]
    assert np.isfinite([interval["ci_low"], interval["ci_high"]]).all() and interval["ci_low"] <= interval["ci_high"]
    assert list(report["asset_pnl"].columns) == ["asset"] and list(report["signals"].columns) == ["signal"]
    assert "<html" in backtest.build_dashboard(report)


@pytest.mark.parametrize("pnl", [
    pd.Series([1.0, 1.0, 1.0, 1.0]),                     # constant: no wobble, Sharpe 0 by convention
    pd.Series([0.0, 0.0]),                               # 2 rows of nothing
    pd.Series(np.random.default_rng(0).normal(size=30_000)),  # long enough to cut the resamples
])
def test_report_from_pnl_always_gives_a_finite_interval(pnl):
    report = backtest.report_from_pnl(pnl)
    interval = report["sharpe_interval"]
    assert np.isfinite([interval["sharpe"], interval["ci_low"], interval["ci_high"]]).all()
    assert report["result"]["equity"].iloc[-1] == pytest.approx(pnl.sum())


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_rows", [1, 2, 3, 59, 60, 61, 1000, 12_345])
@pytest.mark.parametrize("max_points", [1, 2, 7, 5000])
def test_thin_keeps_the_first_and_last_row_and_stays_small(n_rows, max_points):
    series = pd.Series(np.arange(n_rows, dtype=float))
    thinned = charts._thin(series, max_points)
    assert thinned.iloc[0] == 0 and thinned.iloc[-1] == n_rows - 1
    assert len(thinned) <= max(max_points, 1) + 1
    assert thinned.index.is_monotonic_increasing and thinned.index.is_unique


@pytest.mark.parametrize("seed", SEEDS)
def test_only_changes_redraws_the_same_step_function(seed):
    rng = np.random.default_rng(seed)
    n_rows = int(rng.integers(1, 200))
    steps = pd.Series(rng.choice([-2.0, 0.0, 0.0, 1.5], n_rows), index=pd.date_range("2024", periods=n_rows, freq="min"))
    kept = charts._only_changes(steps)
    # Filling forward from the kept points (what a "hv" step line draws) gives back every row.
    redrawn = kept.reindex(steps.index).ffill()
    pd.testing.assert_series_equal(redrawn, steps)
    assert kept.index[0] == steps.index[0] and kept.index[-1] == steps.index[-1]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("index_kind", ["range", "dates_with_gaps", "minutes", "years", "unsorted_dates"])
def test_period_bars_add_up_to_the_total(seed, index_kind):
    rng = np.random.default_rng(seed)
    n_rows = int(rng.integers(1, 3000))
    if index_kind == "minutes":
        index = pd.date_range("2024-01-01", periods=n_rows, freq="min")
    elif index_kind == "years":
        index = pd.date_range("1900-01-01", periods=n_rows, freq="W")
    else:
        index = make_index(index_kind, n_rows, rng)
    pnl = pd.Series(rng.normal(size=n_rows), index=index)
    totals, period_name = charts._by_period(pnl, max_bars=60)
    assert len(totals) <= 60 and isinstance(period_name, str)
    assert totals.sum() == pytest.approx(pnl.sum(), abs=1e-9)
    figure = charts.period_pnl_chart(pnl)
    assert np.sum(figure.data[0].y) == pytest.approx(pnl.sum(), abs=1e-9)
    # Every bar has its own x position: none drawn on top of another.
    assert len(set(map(str, figure.data[0].x))) == len(figure.data[0].x)


def test_period_bars_with_repeated_index_labels_each_get_their_own_place():
    pnl = pd.Series(np.ones(600), index=np.tile(np.arange(100), 6))
    figure = charts.period_pnl_chart(pnl)
    assert len(set(map(str, figure.data[0].x))) == len(figure.data[0].x)


def test_rolling_sharpe_with_a_window_longer_than_the_data_does_not_draw_an_empty_chart():
    pnl = pd.Series([1.0, -1.0, 2.0, 0.5])
    try:
        figure = charts.rolling_sharpe_chart(pnl, window=10)
    except ValueError:
        return
    assert len(figure.data[0].x) > 0


# ---------------------------------------------------------------------------
# Every chart on edge inputs, and its totals
# ---------------------------------------------------------------------------


def edge_report(kind: str) -> dict:
    """A full report on one awkward kind of input."""
    if kind == "two_rows":
        return backtest.run_full_backtest(pd.Series([1.0, 2.0], name="OAK"), pd.Series([1.0, 0.0]), cost_bps=5)
    if kind == "never_trades":
        prices = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [3.0, 2.0, 1.0]})
        return backtest.run_full_backtest(prices, prices * 0.0)
    if kind == "all_zero_pnl":
        prices = pd.Series(5.0, index=range(20))
        return backtest.run_full_backtest(prices, pd.Series(1.0, index=range(20)))
    if kind == "twelve_assets":
        return make_report(3, [f"asset_{number}" for number in range(12)], n_rows=40)
    prices, positions, cost_bps, max_position = random_case(11, index_kind=kind, n_rows=120)
    return backtest.run_full_backtest(prices, positions, cost_bps=cost_bps, max_position=max_position)


EDGE_KINDS = ["two_rows", "never_trades", "all_zero_pnl", "twelve_assets"] + INDEX_KINDS


@pytest.mark.parametrize("kind", EDGE_KINDS)
def test_every_chart_draws_on_edge_inputs_and_its_totals_match(kind):
    report = edge_report(kind)
    result, trades, trips, asset_pnl = report["result"], report["trades"], report["round_trips"], report["asset_pnl"]

    # The last point of the equity line is the total PnL, and the drawdown is never above 0.
    equity = charts.equity_chart(result["pnl"], result["gross_pnl"])
    after_costs = next(trace for trace in equity.data if trace.name == "After costs")
    assert after_costs.y[-1] == pytest.approx(result["pnl"].sum())
    drawdown = next(trace for trace in equity.data if trace.name == "Drawdown")
    assert np.max(drawdown.y) <= 1e-12
    assert -np.min(drawdown.y) == pytest.approx(report["metrics"]["max_drawdown"])

    # Turnover bars add up to the turnover, and the cost line ends at the cost paid.
    costs = charts.cost_chart(result)
    assert np.sum(costs.data[3].y) == pytest.approx(result["turnover"].sum())
    assert costs.data[2].y[-1] == pytest.approx(result["cost"].sum())

    # The histogram leaves out exactly the flat rows.
    histogram = charts.pnl_histogram(result["pnl"])
    assert len(histogram.data[0].x) == int((result["pnl"] != 0).sum())

    rolling = charts.rolling_sharpe_chart(result["pnl"])
    assert np.isfinite(np.asarray(rolling.data[0].y, dtype=float)).all()

    # One bar per round trip, with its PnL.
    trip_chart = charts.round_trip_chart(trips)
    np.testing.assert_allclose(np.asarray(trip_chart.data[0].y, dtype=float), trips["pnl"].to_numpy(dtype=float))

    # Per-asset bars add up to each asset's total.
    totals = charts.asset_totals_chart(asset_pnl)
    drawn_totals = dict(zip(totals.data[0].y, totals.data[0].x))
    for asset in asset_pnl.columns:
        assert drawn_totals[str(asset)] == pytest.approx(asset_pnl[asset].sum())
    lines = charts.asset_pnl_chart(asset_pnl)
    assert len(lines.data) == asset_pnl.shape[1]
    steps = charts.positions_chart(report["positions"])
    assert len(steps.data) == report["positions"].shape[1]

    # Every trade of the first asset is one marker, buys and sells apart.
    first_asset = report["prices"].columns[0]
    asset_trades = trades[trades["asset"] == first_asset]
    trade_chart = charts.trades_chart(
        report["prices"][first_asset], asset_trades, report["positions"][first_asset],
        signals=pd.Series(np.linspace(-1, 1, len(result)), index=result.index), signal_levels=[-0.5, 0.5],
    )
    markers = [trace for trace in trade_chart.data if trace.mode == "markers" and trace.showlegend is not False]
    assert sum(len(trace.x) for trace in markers) == len(asset_trades)


# ---------------------------------------------------------------------------
# The dashboard
# ---------------------------------------------------------------------------


EVIL_NAMES = ["</script><script>alert(1)</script>", 'A"B', "<b>bold</b>&amp;", "it's", "plain"]


def count_script_tags(page: str) -> tuple[int, int]:
    return len(re.findall(r"<script", page, flags=re.IGNORECASE)), len(re.findall(r"</script", page, flags=re.IGNORECASE))


@pytest.mark.parametrize("seed", range(6))
def test_dashboard_escapes_every_name_it_is_given(seed):
    rng = np.random.default_rng(seed)
    n_assets = int(rng.integers(1, 5))
    names = list(rng.permutation(EVIL_NAMES)[:n_assets])
    report = make_report(seed, names, signal_names=[EVIL_NAMES[0] + "signal", 'q"uote'])
    evil = EVIL_NAMES[0]
    extra = {evil: pd.DataFrame({evil: [evil, 'A"B']}, index=[evil, "two"])}
    max_assets = int(rng.integers(1, 5))
    page = backtest.build_dashboard(report, title=evil, extra_tables=extra, max_assets=max_assets)

    # The same numbers under harmless names must give the same number of script tags: no name opened one.
    plain_report = make_report(seed, [f"asset_{number}" for number in range(n_assets)], signal_names=["zscore", "other"])
    plain_page = backtest.build_dashboard(plain_report, title="plain", extra_tables={"extra": extra[evil]}, max_assets=max_assets)
    assert count_script_tags(page) == count_script_tags(plain_page)
    opens, closes = count_script_tags(page)
    assert opens == closes
    assert "<script>alert(1)" not in page and "<b>bold</b>" not in page

    # The asset picker: each option value, read back the way the browser reads it, names a chart.
    chart_assets = [html.unescape(value) for value in re.findall(r'data-asset="([^"]*)"', page)]
    option_values = [html.unescape(value) for value in re.findall(r'<option value="([^"]*)"', page)]
    assert set(chart_assets) <= set(names)
    if len(chart_assets) > 1:
        assert option_values == chart_assets

    # One tab button per expected topic.
    tab_names = [html.unescape(name) for name in re.findall(r'<button role="tab"[^>]*>(.*?)</button>', page)]
    expected_tabs = ["Overview", "Trades", "Costs", "Risk", "Round trips", "Log", evil]
    if n_assets > 1:
        expected_tabs.insert(2, "Per asset")
    if len(report["round_trips"]) == 0:
        expected_tabs.remove("Round trips")
    assert tab_names == expected_tabs
    # Each tab button points at a panel that exists.
    for panel_id in re.findall(r'data-panel="([^"]*)"', page):
        assert f'id="{panel_id}"' in page


@pytest.mark.parametrize("keys", [
    ["result"],
    ["result", "metrics"],
    ["result", "metrics", "sharpe_interval", "settings"],
    ["result", "trades"],
    ["result", "trades", "prices"],
    ["result", "prices", "trades", "round_trips", "log"],
    ["result", "asset_pnl", "positions"],
])
def test_dashboard_works_with_any_subset_of_the_report(keys):
    report = make_report(1, ["OAK", "ELM"])
    partial = {key: report[key] for key in keys}
    page = backtest.build_dashboard(partial)
    assert "Overview" in page and "Risk" in page
    # A trades tab whenever there are trades; its charts only when there are prices to draw them on.
    assert ("Trades</button>" in page) == ("trades" in keys)
    assert ('class="asset-chart"' in page) == ("prices" in keys and "trades" in keys)
    assert ("Per asset</button>" in page) == ("asset_pnl" in keys)


def test_dashboard_with_one_asset_no_trades_and_offline():
    report = backtest.run_full_backtest(pd.Series([1.0, 2.0, 3.0], name="OAK"), pd.Series([0.0, 0.0, 0.0]))
    page = backtest.build_dashboard(report, offline=True)
    # The chart library is written into the page once, not once per chart.
    assert page.count("plotly.js v") == 1
    assert "<select>" not in page and "Round trips</button>" not in page
    with pytest.raises(ValueError, match="result"):
        backtest.build_dashboard({"metrics": report["metrics"]})


def test_dashboard_survives_an_infinite_signal_on_a_trade_row():
    prices, positions = pd.Series([1.0, 2.0, 3.0, 4.0]), pd.Series([0.0, 1.0, 1.0, 0.0])
    signal = pd.Series([0.0, np.inf, 1.0, -np.inf], name="zscore")
    page = backtest.build_dashboard(backtest.run_full_backtest(prices, positions, signals=signal))
    assert "inf" in page


# ---------------------------------------------------------------------------
# The old names still work
# ---------------------------------------------------------------------------


def test_the_names_lectures_import_still_work():
    from systematic.backtest import performance_metrics, run_backtest

    for name in (
        "run_backtest", "per_asset_pnl", "performance_metrics", "perfect_foresight_positions",
        "choose_block_length", "block_bootstrap", "bootstrap_sharpe_ci", "paired_bootstrap", "monte_carlo_backtest",
    ):
        assert callable(getattr(backtest, name))
    result = run_backtest(pd.Series([100.0, 102.0, 101.0]), pd.Series([2.0, -1.0, 0.0]), cost_bps=10, max_position=1)
    # The hand example of test_backtest.py: gross +2 (long 1, up 2) +1 (short 1, down 1), costs 0.1 + 0.204 + 0.101.
    assert result["pnl"].sum() == pytest.approx(3.0 - 0.405)
    assert performance_metrics(result["pnl"])["total_pnl"] == pytest.approx(2.595)
