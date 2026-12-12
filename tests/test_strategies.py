"""Known-answer checks for strategies.py: the state machine, the hedge sign, hedged baskets, no look-ahead."""

import numpy as np
import pandas as pd
import pytest

from systematic import backtest, data, ou, signals, strategies, validation

BASKET_WEIGHTS = {"X": 6.0, "Y": 3.0, "Z": 1.0}


def train_test_pair(seed=0):
    """A planted pair (hedge 1.5, half-life 20), split in time, with the hedge ratio fitted on train only."""
    pair = data.cointegrated_pair(2000, hedge_ratio=1.5, seed=seed)
    train, test = validation.train_test_split_time(pair, 0.5)
    hedge_ratio = signals.ols_hedge_ratio(train["A"], train["B"])
    return train, test, hedge_ratio


# ---------------------------------------------------------------------------
# The state machine
# ---------------------------------------------------------------------------


def test_state_machine_enters_holds_and_exits():
    # Row by row: flat, too high -> short, still above exit -> hold, back inside exit -> close,
    # too low -> long, between -entry and -exit -> hold, crosses -exit -> close.
    score = pd.Series([0.0, 2.5, 1.0, 0.3, -2.5, -1.0, -0.2])
    state = strategies.band_state_machine(score, entry=2.0, exit=0.5)
    assert list(state) == [0.0, -1.0, -1.0, 0.0, 1.0, 1.0, 0.0]


def test_state_machine_flips_on_overshoot_and_ignores_nan():
    score = pd.Series([np.nan, np.nan, 2.5, -2.5, np.nan, 2.5])
    state = strategies.band_state_machine(score, entry=2.0, exit=0.5)
    # NaN at the start = flat; short at 2.5; straight to long at -2.5; NaN keeps long; flip to short.
    assert list(state) == [0.0, 0.0, -1.0, 1.0, 1.0, -1.0]


def test_state_machine_takes_a_plain_list_or_array():
    # Used to crash with AttributeError (no .index on a list). Handy for checking rows by hand.
    expected = [0.0, -1.0, -1.0, 0.0]
    assert list(strategies.band_state_machine([0.0, 2.5, 1.0, 0.3], entry=2.0, exit=0.5)) == expected
    assert list(strategies.band_state_machine(np.array([0.0, 2.5, 1.0, 0.3]), entry=2.0, exit=0.5)) == expected


# ---------------------------------------------------------------------------
# Pairs
# ---------------------------------------------------------------------------


def test_pairs_bollinger_long_a_short_b_when_spread_is_low():
    train, test, hedge_ratio = train_test_pair()
    positions = strategies.pairs_bollinger(test, "A", "B", hedge_ratio, window=50, entry_z=2.0, exit_z=0.5)
    spread_zscore = signals.zscore(signals.make_spread(test["A"], test["B"], hedge_ratio), 50)
    # Wherever z < -entry we must be long A and short B, and wherever z > entry the opposite.
    assert (positions.loc[spread_zscore < -2.0, "A"] == 1.0).all()
    assert (positions.loc[spread_zscore < -2.0, "B"] < 0).all()
    assert (positions.loc[spread_zscore > 2.0, "A"] == -1.0).all()
    # The two legs always have opposite signs (or are both flat), and B is exactly -hedge_ratio * A.
    assert (np.sign(positions["A"]) * np.sign(positions["B"]) <= 0).all()
    assert np.allclose(positions["B"], -hedge_ratio * positions["A"])
    # Flat during the warm-up (no z-score for the first 49 rows).
    assert (positions.iloc[:49] == 0.0).all().all()


def test_pairs_bollinger_holds_between_exit_and_entry():
    train, test, hedge_ratio = train_test_pair()
    positions = strategies.pairs_bollinger(test, "A", "B", hedge_ratio, window=50, entry_z=2.0, exit_z=0.5)
    spread_zscore = signals.zscore(signals.make_spread(test["A"], test["B"], hedge_ratio), 50)
    # Rows strictly between exit and entry (on either side) never change the position.
    in_between = (spread_zscore.abs() > 0.5) & (spread_zscore.abs() < 2.0)
    changed = positions["A"].diff().fillna(0.0) != 0
    assert not (in_between & changed).any()
    assert (positions["A"] != 0).any()  # and it did actually trade


def test_pairs_bollinger_makes_money_out_of_sample_with_a_train_hedge():
    train, test, hedge_ratio = train_test_pair()
    positions = strategies.pairs_bollinger(test, "A", "B", hedge_ratio, window=50)
    assert backtest.run_backtest(test, positions)["pnl"].sum() > 0


def test_wrong_sign_hedge_does_worse():
    # The old IMC bug: A + h*B instead of A - h*B. That "spread" is basically a random
    # walk, so the strategy's Sharpe collapses and its drawdown explodes.
    # Seed-dependent: the wrong-sign result is luck. Over seeds 0-9 the right sign had the
    # smaller drawdown every time, but beat the Sharpe by 0.5 on only 8 of 10. Seed 0 has a
    # wide margin (Sharpe gap ~1.5, drawdown ~11x), so this is stable as long as the seed is.
    train, test, hedge_ratio = train_test_pair()
    right = backtest.run_backtest(test, strategies.pairs_bollinger(test, "A", "B", hedge_ratio))["pnl"]
    wrong = backtest.run_backtest(test, strategies.pairs_bollinger(test, "A", "B", -hedge_ratio))["pnl"]
    right_metrics = backtest.performance_metrics(right)
    wrong_metrics = backtest.performance_metrics(wrong)
    assert right_metrics["sharpe"] > wrong_metrics["sharpe"] + 0.5
    assert wrong_metrics["max_drawdown"] > 3 * right_metrics["max_drawdown"]


def test_pairs_bollinger_has_no_look_ahead():
    train, test, hedge_ratio = train_test_pair()
    positions = strategies.pairs_bollinger(test, "A", "B", hedge_ratio)
    # Scramble every price after row 600. Positions up to row 600 must not change.
    future_changed = test.copy()
    future_changed.iloc[601:] = future_changed.iloc[601:] * 3.0 + 50.0
    positions_after = strategies.pairs_bollinger(future_changed, "A", "B", hedge_ratio)
    pd.testing.assert_frame_equal(positions.iloc[:601], positions_after.iloc[:601])


def test_pairs_ou_trades_and_exits_at_the_mean():
    train, test, hedge_ratio = train_test_pair()
    fit = ou.fit_ou(signals.make_spread(train["A"], train["B"], hedge_ratio))
    positions = strategies.pairs_ou(test, "A", "B", hedge_ratio, fit, entry_std=2.0, exit_std=0.0)
    assert np.allclose(positions["B"], -hedge_ratio * positions["A"])
    assert backtest.run_backtest(test, positions)["pnl"].sum() > 0


def test_other_columns_stay_flat():
    pair = data.cointegrated_pair(500, seed=1)
    pair["C"] = 100.0
    positions = strategies.pairs_bollinger(pair, "A", "B", hedge_ratio=1.5)
    assert list(positions.columns) == ["A", "B", "C"]
    assert (positions["C"] == 0.0).all()


# ---------------------------------------------------------------------------
# One asset
# ---------------------------------------------------------------------------


def test_zscore_reversion_series_and_frame_agree():
    spread = data.ou_process(1000, half_life=10, seed=2)
    one = strategies.zscore_reversion(spread, window=50)
    both = strategies.zscore_reversion(pd.DataFrame({"first": spread, "second": spread}), window=50)
    assert np.allclose(one, both["first"]) and np.allclose(one, both["second"])
    # On a planted mean-reverting series it makes money (no costs).
    assert backtest.run_backtest(spread, one)["pnl"].sum() > 0


def test_ema_reversion_sizes_with_the_deviation_and_caps():
    prices = pd.Series([100.0] * 30 + [110.0, 130.0, 200.0])
    positions = strategies.ema_reversion(prices, span=10, threshold=5.0, units=1.0, max_multiple=3.0)
    assert (positions.iloc[:30] == 0.0).all()  # price = EMA: flat
    assert positions.iloc[-3] < 0  # price jumped above the EMA: short
    assert positions.iloc[-2] < positions.iloc[-3]  # further above: shorter
    assert positions.iloc[-1] == -3.0  # way above: capped at max_multiple * units


# ---------------------------------------------------------------------------
# Baskets
# ---------------------------------------------------------------------------


def test_basket_arbitrage_hedge_legs_match_the_weights():
    prices = data.etf_basket(1000, BASKET_WEIGHTS, seed=3)
    positions = strategies.basket_arbitrage(prices, BASKET_WEIGHTS, "ETF", window=100)
    assert (positions["ETF"] != 0).any()
    for component_name, weight in BASKET_WEIGHTS.items():
        assert np.allclose(positions[component_name], -weight * positions["ETF"])


def test_hedged_basket_pnl_is_much_steadier_than_unhedged():
    prices = data.etf_basket(2000, BASKET_WEIGHTS, seed=0)
    hedged = strategies.basket_arbitrage(prices, BASKET_WEIGHTS, "ETF", hedge_components=True)
    unhedged = strategies.basket_arbitrage(prices, BASKET_WEIGHTS, "ETF", hedge_components=False)
    hedged_pnl = backtest.run_backtest(prices, hedged)["pnl"]
    unhedged_pnl = backtest.run_backtest(prices, unhedged)["pnl"]
    # Unhedged = a bet on the whole market (6 + 3 + 1 random walks); hedged only sees the premium.
    assert unhedged_pnl.var() > 10 * hedged_pnl.var()
    assert hedged_pnl.sum() > 0
    assert (unhedged[["X", "Y", "Z"]] == 0.0).all().all()


def test_creation_redemption_does_nothing_inside_the_cost_band():
    prices = data.etf_basket(1000, BASKET_WEIGHTS, mispricing_vol=1.0, seed=4)
    premium = signals.basket_spread(prices, BASKET_WEIGHTS, "ETF")
    # A cost bigger than the biggest premium ever seen: no trade is worth it.
    positions = strategies.creation_redemption_arbitrage(prices, BASKET_WEIGHTS, "ETF", premium.abs().max() + 0.01)
    assert (positions == 0.0).all().all()
    # A small cost: it trades, always hedged, and makes money on the planted mispricing.
    positions = strategies.creation_redemption_arbitrage(prices, BASKET_WEIGHTS, "ETF", creation_cost=1.0)
    assert (positions["ETF"] != 0).any()
    assert np.allclose(positions["X"], -6.0 * positions["ETF"])
    assert backtest.run_backtest(prices, positions)["pnl"].sum() > 0


def test_mean_reversion_finds_nothing_in_a_random_walk():
    # No edge planted: across many random walks the average PnL should be about 0.
    totals = [
        backtest.run_backtest(walk, strategies.zscore_reversion(walk, window=50))["pnl"].sum()
        for walk in (data.random_walk(1000, seed=seed) for seed in range(30))
    ]
    standard_error = np.std(totals) / np.sqrt(len(totals))
    assert abs(np.mean(totals)) < 3 * standard_error


# ---------------------------------------------------------------------------
# Market making
# ---------------------------------------------------------------------------


def test_quotes_move_down_when_long_and_up_when_short():
    fair_value = pd.Series([100.0, 100.0, 100.0])
    quotes = strategies.inventory_skewed_quotes(fair_value, pd.Series([0.0, 25.0, -50.0]), max_position=50, half_spread=2.0)
    assert list(quotes.iloc[0]) == [98.0, 102.0]  # flat: symmetric around fair value
    assert quotes["bid_quote"].iloc[1] < 98.0 and quotes["ask_quote"].iloc[1] < 102.0  # long: both down
    assert list(quotes.iloc[2]) == [100.0, 104.0]  # full short: bid sits on fair value


def test_market_making_simulator_books_fills_and_respects_the_limit():
    # Mid goes 100 -> 98 -> 98 -> 102. Spread 2, half_spread 0.5, so we quote 99.5 / 100.5 at row 0.
    mid = pd.Series([100.0, 98.0, 98.0, 102.0])
    book = data.fake_order_book(mid, half_spread=1.0, levels=1)
    result = strategies.simulate_market_making(book, mid, max_position=1, half_spread=0.5, order_size=1)
    # Row 1: best ask 99 <= our bid 99.5, so we bought 1 at 99.5.
    assert result["bought"].iloc[1] == 1 and result["cash"].iloc[1] == -99.5
    # Row 2: at the limit (+1) so no more buying even though the ask touches the bid again.
    assert result["position"].max() == 1
    # Row 2 quotes (mid 98, long 1, skew 0.5): bid 97, ask 98. Row 3: best bid 101 >= 98, so we
    # sold 1 at OUR ask, 98. Bought 99.5, sold 98: -1.5. A resting order fills at its own price,
    # even when the market jumps right through it (that's adverse selection in miniature).
    assert result["sold"].iloc[3] == 1 and result["position"].iloc[3] == 0
    assert result["equity"].iloc[3] == pytest.approx(-1.5)


# ---------------------------------------------------------------------------
# Bad inputs
# ---------------------------------------------------------------------------


def test_bad_inputs_raise_value_error():
    pair = data.cointegrated_pair(300, seed=0)
    with pytest.raises(ValueError, match="entry_z > exit_z"):
        strategies.pairs_bollinger(pair, "A", "B", 1.5, entry_z=1.0, exit_z=2.0)
    with pytest.raises(ValueError, match="aren't in prices"):
        strategies.pairs_bollinger(pair, "A", "MISSING", 1.5)
    with pytest.raises(ValueError, match="same column"):
        strategies.pairs_bollinger(pair, "A", "A", 1.0)
    with_gap = pair.copy()
    with_gap.iloc[10, 0] = np.nan
    with pytest.raises(ValueError, match="NaNs"):
        strategies.pairs_bollinger(with_gap, "A", "B", 1.5)
    with pytest.raises(ValueError, match="window"):
        strategies.pairs_bollinger(pair, "A", "B", 1.5, window=1)
    with pytest.raises(ValueError, match="ETF column"):
        strategies.basket_arbitrage(pair, {"A": 1.0}, "A")
    with pytest.raises(ValueError, match="creation_cost"):
        strategies.creation_redemption_arbitrage(pair, {"B": 1.5}, "A", creation_cost=-1)
    with pytest.raises(ValueError, match="threshold"):
        strategies.ema_reversion(pair["A"], threshold=0)
    with pytest.raises(ValueError, match="half_spread"):
        strategies.inventory_skewed_quotes(pair["A"], 0.0, max_position=10, half_spread=0)


def test_bad_inputs_that_used_to_slip_through_now_raise():
    # Each of these used to give silent garbage (all-NaN or all-flat positions) or a
    # cryptic TypeError deep inside numpy. Now each is a ValueError that says what's wrong.
    pair = data.cointegrated_pair(300, seed=0)
    prices = data.etf_basket(300, BASKET_WEIGHTS, seed=0)
    spread_fit = ou.fit_ou(signals.make_spread(pair["A"], pair["B"], 1.5))
    # A NaN hedge ratio (e.g. from a failed fit) used to give all-flat positions, silently.
    with pytest.raises(ValueError, match="hedge_ratio"):
        strategies.pairs_bollinger(pair, "A", "B", np.nan)
    # pairs_ou with a NaN hedge used to give an all-NaN B column, and None a TypeError.
    with pytest.raises(ValueError, match="hedge_ratio"):
        strategies.pairs_ou(pair, "A", "B", np.nan, spread_fit)
    with pytest.raises(ValueError, match="hedge_ratio"):
        strategies.pairs_ou(pair, "A", "B", None, spread_fit)
    # A NaN weight used to make every component position NaN.
    with pytest.raises(ValueError, match="weight"):
        strategies.basket_arbitrage(prices, {"X": np.nan, "Y": 3.0}, "ETF")
    with pytest.raises(ValueError, match="fair_premium"):
        strategies.creation_redemption_arbitrage(prices, BASKET_WEIGHTS, "ETF", 1.0, fair_premium=None)
    # A position Series on different timestamps used to make the quotes mostly NaN.
    with pytest.raises(ValueError, match="same index"):
        strategies.inventory_skewed_quotes(pair["A"], pd.Series([1.0, 2.0]), max_position=10)
    # A text column (say a date read from a CSV) used to raise pandas' DataError.
    with_text = pair.assign(day="monday")
    with pytest.raises(ValueError, match="aren't numbers"):
        strategies.zscore_reversion(with_text)
