"""Stress tests for strategies.py.

Every strategy here is "prices in, target positions out". The checks:

1. **A second definition.** The entry/exit rule is rebuilt from its meaning
   ("you are long if the score went below minus entry and has stayed below
   minus exit since") and compared with the library's step-by-step loop.
2. **No future data.** Cutting the price history short must not change any
   position before the cut.
3. **Money identities.** The PnL of a hedged pair is the spread's move times
   the units held, whatever the two prices did on their own.
4. **Shape rules.** Same index and columns as the prices, no NaNs, never more
   than the size you asked for, and accepted by `run_backtest` as is.
"""

import math

import numpy as np
import pandas as pd
import pytest

from systematic import backtest, data, orderbook, ou, signals, strategies

SEEDS = range(12)
BASKET_WEIGHTS = {"X": 6.0, "Y": 3.0, "Z": 1.0}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def state_from_definition(scores: np.ndarray, entry: float, exit_level: float) -> np.ndarray:
    """The band rule written from its meaning, looking backwards from each row.

    Long at row t: some earlier-or-equal row had score < -entry, and every
    score since then stayed below -exit_level. Short is the mirror image.
    NaN scores are skipped (nothing is known on those rows).
    """
    states = np.zeros(len(scores))
    for row in range(len(scores)):
        for direction in (1.0, -1.0):
            # direction +1 checks "long" (scores very negative), -1 checks "short".
            for back in range(row, -1, -1):
                value = -direction * scores[back]          # mirrored so both cases read as "value above entry"
                if math.isnan(value):
                    continue
                if value > entry:
                    states[row] = direction
                    break
                if value <= exit_level:
                    break
    return states


def pair_with_extras(seed: int, n_rows: int = 400) -> pd.DataFrame:
    pair = data.cointegrated_pair(n_rows, hedge_ratio=1.4, half_life=8, seed=seed)
    pair["OTHER"] = data.random_walk(n_rows, start=50.0, seed=seed + 300).to_numpy()
    return pair.set_axis(pd.date_range("2024-01-01", periods=n_rows, freq="h"))


def every_strategy(seed: int) -> dict:
    """One call of each position-making strategy, as (prices, function of prices)."""
    pair = pair_with_extras(seed)
    basket = data.etf_basket(400, BASKET_WEIGHTS, half_life=8, seed=seed)
    train_spread = signals.make_spread(pair["A"], pair["B"], 1.4).iloc[:150]
    fit = ou.fit_ou(train_spread)
    return {
        "pairs_bollinger": (pair, lambda prices: strategies.pairs_bollinger(prices, "A", "B", hedge_ratio=1.4, window=30, entry_z=1.5, units=4.0)),
        "pairs_bollinger_rolling": (pair, lambda prices: strategies.pairs_bollinger(
            prices, "A", "B", hedge_ratio=signals.rolling_hedge_ratio(prices["A"], prices["B"], 60), window=30, entry_z=1.5, units=4.0)),
        "pairs_ou": (pair, lambda prices: strategies.pairs_ou(prices, "A", "B", 1.4, fit, entry_std=1.5, exit_std=0.2, units=4.0)),
        "zscore_reversion": (pair, lambda prices: strategies.zscore_reversion(prices, window=30, entry_z=1.5, units=4.0)),
        "zscore_reversion_series": (pair["A"], lambda prices: strategies.zscore_reversion(prices, window=30, entry_z=1.5, units=4.0)),
        "ema_reversion": (pair["A"], lambda prices: strategies.ema_reversion(prices, span=15, threshold=1.0, units=4.0, max_multiple=1.0)),
        "basket_arbitrage": (basket, lambda prices: strategies.basket_arbitrage(prices, BASKET_WEIGHTS, "ETF", window=40, entry_z=1.5, units=4.0)),
        "basket_unhedged": (basket, lambda prices: strategies.basket_arbitrage(prices, BASKET_WEIGHTS, "ETF", window=40, entry_z=1.5, units=4.0, hedge_components=False)),
        "creation_redemption": (basket, lambda prices: strategies.creation_redemption_arbitrage(prices, BASKET_WEIGHTS, "ETF", creation_cost=1.5, units=4.0)),
    }


STRATEGY_NAMES = list(every_strategy(0))


# ---------------------------------------------------------------------------
# The entry/exit rule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(40))
def test_band_rule_matches_its_definition(seed):
    rng = np.random.default_rng(seed)
    entry = float(rng.uniform(0.5, 2.5))
    exit_level = float(rng.choice([0.0, rng.uniform(0.0, entry * 0.9)]))
    # Scores that wander slowly, so trades last several rows, with some rows missing.
    scores = rng.normal(0, 0.7, 150).cumsum() * 0.5 + rng.normal(0, 0.5, 150)
    scores[rng.random(150) < 0.1] = np.nan
    result = strategies.band_state_machine(pd.Series(scores), entry, exit_level)
    np.testing.assert_array_equal(result.to_numpy(), state_from_definition(scores, entry, exit_level))
    assert set(result.unique()) <= {-1.0, 0.0, 1.0}
    # Mirror the scores and every position flips.
    np.testing.assert_array_equal(strategies.band_state_machine(pd.Series(-scores), entry, exit_level), -result)
    # The first 90 rows give the same states whether or not the later rows exist.
    np.testing.assert_array_equal(strategies.band_state_machine(pd.Series(scores[:90]), entry, exit_level), result.iloc[:90])
    # You only ever OPEN a trade on a row where the score is beyond the entry level.
    previous = result.shift(1).fillna(0.0)
    opened = (result != 0) & (result != previous)
    assert (np.abs(scores[opened.to_numpy()]) > entry).all()
    # And you never sit long while the score says "too high", or short while it says "too low".
    assert not ((result == 1) & (scores > entry)).any() and not ((result == -1) & (scores < -entry)).any()


def test_band_rule_edge_cases():
    assert list(strategies.band_state_machine(pd.Series([], dtype=float))) == []
    assert list(strategies.band_state_machine(pd.Series([np.nan, np.nan, np.nan]))) == [0.0, 0.0, 0.0]
    # Exactly AT the entry level is not beyond it; exactly at the exit level counts as back inside.
    assert list(strategies.band_state_machine(pd.Series([2.0, 2.0001, 0.5, 0.4]), entry=2.0, exit=0.5)) == [0.0, -1.0, 0.0, 0.0]
    assert list(strategies.band_state_machine(pd.Series([-2.0, -2.0001, -0.5]), entry=2.0, exit=0.5)) == [0.0, 1.0, 0.0]
    # A NaN in the middle of a trade holds the trade.
    assert list(strategies.band_state_machine(pd.Series([3.0, np.nan, 1.0, 0.1]), entry=2.0, exit=0.5)) == [-1.0, -1.0, -1.0, 0.0]
    # A jump straight through to the other side flips the position in one row.
    assert list(strategies.band_state_machine(pd.Series([3.0, -3.0, 3.0]), entry=2.0, exit=0.5)) == [-1.0, 1.0, -1.0]
    # Infinite scores are just very large ones.
    assert list(strategies.band_state_machine(pd.Series([np.inf, 0.0, -np.inf]))) == [-1.0, 0.0, 1.0]
    labelled = strategies.band_state_machine(pd.Series([3.0, 0.0], index=["first", "second"]))
    assert list(labelled.index) == ["first", "second"]
    for entry, exit_level in ((1.0, 1.0), (1.0, 2.0), (1.0, -0.1), (0.0, 0.0), (np.nan, 0.5), (2.0, np.inf), ("2", 0.5)):
        with pytest.raises(ValueError):
            strategies.band_state_machine(pd.Series([1.0, 2.0]), entry=entry, exit=exit_level)
    with pytest.raises(ValueError):
        strategies.band_state_machine(pd.DataFrame({"x": [1.0], "y": [2.0]}))


# ---------------------------------------------------------------------------
# Rules every strategy must follow
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("name", STRATEGY_NAMES)
def test_every_strategy_returns_clean_positions_the_backtester_accepts(seed, name):
    prices, strategy = every_strategy(seed)[name]
    positions = strategy(prices)
    assert type(positions) is type(prices) and positions.index.equals(prices.index)
    if isinstance(prices, pd.DataFrame):
        assert list(positions.columns) == list(prices.columns)
    values = positions.to_numpy(dtype=float)
    assert np.isfinite(values).all()
    assert np.abs(values).max() > 0, "the strategy never traded, so this test checked nothing"
    # units=4 and the biggest weight or hedge ratio in these tests is 6: nothing may exceed 24 units.
    assert np.abs(values).max() <= 4.0 * 6.0 + 1e-9
    result = backtest.run_backtest(prices, positions, cost_bps=1)
    assert np.isfinite(result["equity"]).all()
    # Calling a strategy must not change the prices it was given.
    untouched = prices.copy(deep=True)
    strategy(prices)
    pd.testing.assert_series_equal(prices, untouched) if isinstance(prices, pd.Series) else pd.testing.assert_frame_equal(prices, untouched)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("name", STRATEGY_NAMES)
@pytest.mark.parametrize("cut", [61, 200, 333])
def test_no_strategy_uses_future_prices(seed, name, cut):
    prices, strategy = every_strategy(seed)[name]
    full = strategy(prices)
    shortened = strategy(prices.iloc[:cut])
    if isinstance(full, pd.Series):
        pd.testing.assert_series_equal(shortened, full.iloc[:cut])
    else:
        pd.testing.assert_frame_equal(shortened, full.iloc[:cut])


def test_the_default_hedge_ratio_is_fitted_on_the_whole_sample_and_so_does_use_the_future():
    # This is the documented exception: hedge_ratio=None fits ONE ratio on all the rows you pass in.
    prices = pair_with_extras(1)
    full = strategies.pairs_bollinger(prices, "A", "B", window=30)
    shortened = strategies.pairs_bollinger(prices.iloc[:200], "A", "B", window=30)
    assert not np.allclose(shortened["B"], full["B"].iloc[:200])
    whole_sample_ratio = signals.ols_hedge_ratio(prices["A"], prices["B"])
    pd.testing.assert_frame_equal(full, strategies.pairs_bollinger(prices, "A", "B", hedge_ratio=whole_sample_ratio, window=30))


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("name", [name for name in STRATEGY_NAMES if name != "ema_reversion"])
def test_position_size_follows_units_and_nothing_else(seed, name):
    prices, strategy = every_strategy(seed)[name]
    positions = strategy(prices)
    # Every strategy above was called with units=4: positions are whole multiples of 4 times a weight or ratio.
    if name in ("zscore_reversion", "zscore_reversion_series"):
        assert set(np.unique(positions.to_numpy())) <= {-4.0, 0.0, 4.0}
    elif name.startswith("pairs"):
        assert set(positions["A"].unique()) <= {-4.0, 0.0, 4.0} and (positions["OTHER"] == 0).all()
    else:
        assert set(positions["ETF"].unique()) <= {-4.0, 0.0, 4.0}


# ---------------------------------------------------------------------------
# Pairs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_pairs_positions_are_the_band_rule_applied_to_the_spread_z_score(seed):
    prices = pair_with_extras(seed)
    hedge_ratio, window, units = 1.4, 25, 3.0
    positions = strategies.pairs_bollinger(prices, "A", "B", hedge_ratio=hedge_ratio, window=window, entry_z=1.2, exit_z=0.3, units=units)
    spread = prices["A"] - hedge_ratio * prices["B"]
    z_score = (spread - spread.rolling(window).mean()) / spread.rolling(window).std()
    expected_state = state_from_definition(z_score.to_numpy(), 1.2, 0.3)
    np.testing.assert_array_equal(positions["A"], expected_state * units)
    np.testing.assert_allclose(positions["B"], -hedge_ratio * expected_state * units)
    assert (positions.iloc[: window - 1] == 0).all().all()
    # Spread high means A is expensive against B: short A, long B. Never the other way round.
    short_the_spread = positions["A"] < 0
    assert (positions.loc[short_the_spread, "B"] > 0).all() and (z_score[short_the_spread] > 0.3).all()

    # Money identity: with a fixed ratio, the two legs together earn exactly the spread's move.
    gross = backtest.run_backtest(prices, positions)["gross_pnl"]
    np.testing.assert_allclose(gross, (positions["A"].shift(1) * spread.diff()).fillna(0.0), atol=1e-9)

    # Quoting both prices in cents instead of dollars changes nothing: same z-scores, same positions.
    pd.testing.assert_frame_equal(
        strategies.pairs_bollinger(prices * 100, "A", "B", hedge_ratio=hedge_ratio, window=window, entry_z=1.2, exit_z=0.3, units=units), positions)
    # Naming the pair the other way round is the same trade with the opposite sign, scaled by the ratio.
    swapped = strategies.pairs_bollinger(prices, "B", "A", hedge_ratio=1 / hedge_ratio, window=window, entry_z=1.2, exit_z=0.3, units=units)
    np.testing.assert_array_equal(np.sign(swapped["B"]), -np.sign(positions["A"]))


@pytest.mark.parametrize("seed", SEEDS)
def test_pairs_with_a_rolling_ratio_rebalances_the_hedge_leg_only(seed):
    prices = pair_with_extras(seed)
    rolling_ratio = signals.rolling_hedge_ratio(prices["A"], prices["B"], 50)
    positions = strategies.pairs_bollinger(prices, "A", "B", hedge_ratio=rolling_ratio, window=20, entry_z=1.2, units=2.0)
    spread = prices["A"] - rolling_ratio * prices["B"]
    expected_state = state_from_definition(signals.zscore(spread, 20).to_numpy(), 1.2, 0.5)
    np.testing.assert_array_equal(positions["A"], expected_state * 2.0)
    np.testing.assert_allclose(positions["B"], (-rolling_ratio * expected_state * 2.0).fillna(0.0))
    # No ratio yet (first 49 rows) plus no z-score yet (next 19) means no trade.
    assert (positions.iloc[:68] == 0).all().all()
    # A plain numpy array of ratios is accepted and gives the same answer as the Series.
    from_array = strategies.pairs_bollinger(prices, "A", "B", hedge_ratio=rolling_ratio.to_numpy(), window=20, entry_z=1.2, units=2.0)
    pd.testing.assert_frame_equal(from_array, positions)


@pytest.mark.parametrize("seed", SEEDS)
def test_pairs_ou_trades_fixed_levels_fitted_on_the_training_rows(seed):
    prices = pair_with_extras(seed)
    spread = prices["A"] - 1.4 * prices["B"]
    fit = ou.fit_ou(spread.iloc[:150])
    positions = strategies.pairs_ou(prices, "A", "B", 1.4, fit, entry_std=1.5, exit_std=0.0, units=2.0)
    distance = (spread - fit["mean"]) / fit["equilibrium_std"]
    np.testing.assert_array_equal(positions["A"], state_from_definition(distance.to_numpy(), 1.5, 0.0) * 2.0)
    np.testing.assert_allclose(positions["B"], -1.4 * positions["A"])
    # exit_std=0: a short is closed on the first row the spread is at or below its mean.
    short_rows = positions["A"] < 0
    assert (spread[short_rows] > fit["mean"]).all()
    # Unlike the rolling version there is no warm-up: it can trade on row 0.
    far_above = prices.copy()
    far_above["A"] = far_above["A"] + 10 * fit["equilibrium_std"]
    assert strategies.pairs_ou(far_above, "A", "B", 1.4, fit)["A"].iloc[0] == -1.0
    for bad_fit in ({}, {"mean": 0.0}, None, [0.0, 1.0]):
        with pytest.raises(ValueError):
            strategies.pairs_ou(prices, "A", "B", 1.4, bad_fit)
    for bad_ratio in (None, np.nan, signals.rolling_hedge_ratio(prices["A"], prices["B"], 50)):
        with pytest.raises(ValueError):
            strategies.pairs_ou(prices, "A", "B", bad_ratio, fit)


# ---------------------------------------------------------------------------
# Single-asset reversion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_zscore_reversion_fades_moves_and_ignores_the_price_units(seed):
    prices = pair_with_extras(seed)
    positions = strategies.zscore_reversion(prices, window=20, entry_z=1.5, exit_z=0.5, units=2.0)
    for asset in prices:
        expected = state_from_definition(signals.zscore(prices[asset], 20).to_numpy(), 1.5, 0.5) * 2.0
        np.testing.assert_array_equal(positions[asset], expected)
        pd.testing.assert_series_equal(strategies.zscore_reversion(prices[asset], window=20, entry_z=1.5, exit_z=0.5, units=2.0), positions[asset])
    # Rescaling or shifting a price leaves its z-score, and so the trade, unchanged. Flipping it flips the trade.
    pd.testing.assert_frame_equal(strategies.zscore_reversion(prices * 250 + 4000, window=20, entry_z=1.5, exit_z=0.5, units=2.0), positions)
    pd.testing.assert_frame_equal(strategies.zscore_reversion(-prices, window=20, entry_z=1.5, exit_z=0.5, units=2.0), -positions)
    # Each column is traded on its own: dropping a column doesn't change the others.
    pd.testing.assert_frame_equal(strategies.zscore_reversion(prices[["A", "OTHER"]], window=20, entry_z=1.5, exit_z=0.5, units=2.0), positions[["A", "OTHER"]])


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("max_multiple", [1.0, 2.5])
def test_ema_reversion_matches_a_row_by_row_calculation(seed, max_multiple):
    prices = data.random_walk(200, start=100.0, vol=1.5, seed=seed)
    span, threshold, units = 10, 1.2, 3.0
    alpha = 2 / (span + 1)
    average, expected = prices.iloc[0], []
    for row, price in enumerate(prices):
        if row > 0:
            average = alpha * price + (1 - alpha) * average
        distance = (price - average) / threshold
        if abs(distance) <= 1.0:
            expected.append(0.0)                           # inside the threshold: flat
        else:
            expected.append(-units * max(-max_multiple, min(max_multiple, distance)))
    positions = strategies.ema_reversion(prices, span=span, threshold=threshold, units=units, max_multiple=max_multiple)
    np.testing.assert_allclose(positions, expected, atol=1e-9)
    assert positions.abs().max() <= units * max_multiple + 1e-12
    # Whenever it trades, it trades AGAINST the gap, and at least `units` big.
    gap = signals.ema_deviation(prices, span)
    trading = positions != 0
    assert (np.sign(positions[trading]) == -np.sign(gap[trading])).all() and (positions[trading].abs() >= units - 1e-12).all()
    assert positions.iloc[0] == 0.0 and positions.name == prices.name
    np.testing.assert_allclose(strategies.ema_reversion(prices + 500, span=span, threshold=threshold, units=units, max_multiple=max_multiple), positions, atol=1e-9)


# ---------------------------------------------------------------------------
# Basket and creation/redemption
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_basket_arbitrage_trades_the_premium_and_hedges_leg_by_leg(seed):
    prices = data.etf_basket(500, BASKET_WEIGHTS, half_life=8, seed=seed)
    prices["UNRELATED"] = data.random_walk(500, seed=seed + 40).to_numpy()
    positions = strategies.basket_arbitrage(prices, BASKET_WEIGHTS, "ETF", window=30, entry_z=1.5, exit_z=0.4, units=2.0)
    premium = prices["ETF"] - 6 * prices["X"] - 3 * prices["Y"] - prices["Z"]
    expected_state = state_from_definition(signals.zscore(premium, 30).to_numpy(), 1.5, 0.4)
    np.testing.assert_array_equal(positions["ETF"], expected_state * 2.0)
    for component, weight in BASKET_WEIGHTS.items():
        np.testing.assert_allclose(positions[component], -weight * positions["ETF"])
    assert (positions["UNRELATED"] == 0).all()
    # Hedged, the PnL is the premium's move times the ETF units held: the components' own moves cancel.
    gross = backtest.run_backtest(prices, positions)["gross_pnl"]
    np.testing.assert_allclose(gross, (positions["ETF"].shift(1) * premium.diff()).fillna(0.0), atol=1e-8)
    assert gross.sum() > 0                                 # the planted mispricing reverts, so this earns
    # Unhedged: the same ETF trades, nothing in the components.
    unhedged = strategies.basket_arbitrage(prices, BASKET_WEIGHTS, "ETF", window=30, entry_z=1.5, exit_z=0.4, units=2.0, hedge_components=False)
    pd.testing.assert_series_equal(unhedged["ETF"], positions["ETF"])
    assert (unhedged.drop(columns="ETF") == 0).all().all()
    # The order of the columns and of the weights is irrelevant.
    shuffled_columns = list(np.random.default_rng(seed).permutation(prices.columns))
    reordered = strategies.basket_arbitrage(prices[shuffled_columns], dict(reversed(BASKET_WEIGHTS.items())), "ETF", window=30, entry_z=1.5, exit_z=0.4, units=2.0)
    pd.testing.assert_frame_equal(reordered[prices.columns], positions)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("fair_premium", [0.0, 2.5])
def test_creation_redemption_only_acts_outside_the_cost_band(seed, fair_premium):
    prices = data.etf_basket(500, BASKET_WEIGHTS, half_life=8, mispricing_vol=1.0, seed=seed)
    prices["ETF"] = prices["ETF"] + fair_premium
    cost = 2.0
    positions = strategies.creation_redemption_arbitrage(prices, BASKET_WEIGHTS, "ETF", creation_cost=cost, units=3.0, fair_premium=fair_premium)
    mispricing = signals.basket_spread(prices, BASKET_WEIGHTS, "ETF") - fair_premium
    np.testing.assert_array_equal(positions["ETF"], state_from_definition(mispricing.to_numpy(), cost, 0.0) * 3.0)
    for component, weight in BASKET_WEIGHTS.items():
        np.testing.assert_allclose(positions[component], -weight * positions["ETF"])
    # A trade opens only when the mispricing is bigger than the cost of creating or redeeming.
    opened = (positions["ETF"] != 0) & (positions["ETF"] != positions["ETF"].shift(1).fillna(0.0))
    assert opened.any() and (mispricing[opened].abs() > cost).all()
    # ETF too expensive: sell the ETF, buy the components. Too cheap: the reverse.
    assert (positions.loc[opened & (mispricing > 0), "ETF"] < 0).all() and (positions.loc[opened & (mispricing < 0), "ETF"] > 0).all()
    # Every completed trade locks in at least the cost band: it opens beyond +/-cost and closes across 0.
    gross = backtest.run_backtest(prices, positions)["gross_pnl"].sum()
    n_completed = int(((positions["ETF"] == 0) & (positions["ETF"].shift(1).fillna(0.0) != 0)).sum())
    assert n_completed > 0 and gross > 0
    # A cost band wider than any mispricing means no trade at all.
    never = strategies.creation_redemption_arbitrage(prices, BASKET_WEIGHTS, "ETF", creation_cost=float(mispricing.abs().max()) + 0.01, fair_premium=fair_premium)
    assert (never == 0).all().all()


# ---------------------------------------------------------------------------
# Market making
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_quotes_are_centred_on_fair_value_minus_the_inventory_skew(seed):
    rng = np.random.default_rng(seed)
    fair_value = data.random_walk(100, start=1000.0, seed=seed)
    position = pd.Series(rng.integers(-20, 21, 100).astype(float), index=fair_value.index)
    quotes = strategies.inventory_skewed_quotes(fair_value, position, max_position=20, half_spread=2.0, skew_per_unit=0.05)
    np.testing.assert_allclose(quotes["ask_quote"] - quotes["bid_quote"], 4.0)
    np.testing.assert_allclose((quotes["ask_quote"] + quotes["bid_quote"]) / 2, fair_value - 0.05 * position)
    # Long inventory pulls both quotes down (keen to sell, reluctant to buy). Short pushes them up.
    flat = strategies.inventory_skewed_quotes(fair_value, 0.0, max_position=20, half_spread=2.0, skew_per_unit=0.05)
    assert (quotes.loc[position > 0, "bid_quote"] < flat.loc[position > 0, "bid_quote"]).all()
    assert (quotes.loc[position < 0, "ask_quote"] > flat.loc[position < 0, "ask_quote"]).all()
    np.testing.assert_allclose(flat["bid_quote"], fair_value - 2.0)
    # Default skew: at the position limit the quote that reduces inventory sits exactly at fair value.
    at_long_limit = strategies.inventory_skewed_quotes(fair_value, 20.0, max_position=20, half_spread=2.0)
    at_short_limit = strategies.inventory_skewed_quotes(fair_value, -20.0, max_position=20, half_spread=2.0)
    np.testing.assert_allclose(at_long_limit["ask_quote"], fair_value)
    np.testing.assert_allclose(at_short_limit["bid_quote"], fair_value)
    no_skew = strategies.inventory_skewed_quotes(fair_value, position, max_position=20, half_spread=2.0, skew_per_unit=0.0)
    pd.testing.assert_frame_equal(no_skew, flat)
    for bad_arguments in (
        {"max_position": 0}, {"max_position": -5}, {"half_spread": 0.0}, {"half_spread": -1.0}, {"skew_per_unit": -0.1}, {"max_position": np.nan},
    ):
        with pytest.raises(ValueError):
            strategies.inventory_skewed_quotes(fair_value, position, **{"max_position": 20, **bad_arguments})
    with pytest.raises(ValueError):
        strategies.inventory_skewed_quotes(fair_value, position.iloc[1:], max_position=20)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("order_size,max_position", [(1.0, 5.0), (2.0, 5.0), (3.0, 3.0), (1.0, 1.0)])
def test_market_making_simulator_keeps_honest_books(seed, order_size, max_position):
    mid = data.random_walk(300, start=1000.0, vol=1.5, seed=seed)
    book = data.fake_order_book(mid, half_spread=1.0, levels=2, seed=seed)
    fair_value = mid.rolling(5, min_periods=1).mean()            # a slow fair value, so the market crosses our quotes
    result = strategies.simulate_market_making(book, fair_value, max_position=max_position, half_spread=0.5, order_size=order_size)
    assert result.index.equals(book.index)
    best_bid, best_ask = orderbook.best_bid(book), orderbook.best_ask(book)
    assert result["bought"].sum() > 0 and result["sold"].sum() > 0, "no fills, so this test checked nothing"

    # Inventory is fills added up, in whole orders, and never past the limit.
    np.testing.assert_allclose(result["position"], (result["bought"] - result["sold"]).cumsum())
    assert result["position"].abs().max() <= max_position
    assert set(result["bought"].unique()) <= {0.0, order_size} and set(result["sold"].unique()) <= {0.0, order_size}
    # A fill on row t happens at the quote set on row t-1, and only if the market reached it.
    earlier_bid, earlier_ask = result["bid_quote"].shift(1), result["ask_quote"].shift(1)
    assert result["bought"].iloc[0] == 0 and result["sold"].iloc[0] == 0
    assert (best_ask[result["bought"] > 0] <= earlier_bid[result["bought"] > 0]).all()
    assert (best_bid[result["sold"] > 0] >= earlier_ask[result["sold"] > 0]).all()
    # ...and whenever the market reached a quote and there was room, we were filled.
    room_to_buy = result["position"].shift(1).fillna(0.0) + order_size <= max_position
    assert ((best_ask <= earlier_bid) & room_to_buy == (result["bought"] > 0)).all()
    # Cash is fills priced at our own quotes; equity values the inventory at the mid.
    cash_flows = (result["sold"] * earlier_ask.fillna(0.0) - result["bought"] * earlier_bid.fillna(0.0)).cumsum()
    np.testing.assert_allclose(result["cash"], cash_flows, atol=1e-8)
    np.testing.assert_allclose(result["equity"], result["cash"] + result["position"] * mid, atol=1e-8)
    # The quotes shown on each row are the skewed quotes for the inventory held after that row's fills.
    quotes = strategies.inventory_skewed_quotes(fair_value, result["position"], max_position=max_position, half_spread=0.5)
    np.testing.assert_allclose(result[["bid_quote", "ask_quote"]], quotes, atol=1e-9)
    # No future data: the first 150 rows are the same whether or not the rest of the day exists.
    shortened = strategies.simulate_market_making(book.iloc[:150], fair_value.iloc[:150], max_position=max_position, half_spread=0.5, order_size=order_size)
    pd.testing.assert_frame_equal(shortened, result.iloc[:150])


def test_market_making_simulator_edge_cases():
    mid = data.random_walk(100, start=1000.0, vol=1.5, seed=0)
    book = data.fake_order_book(mid, half_spread=1.0, seed=0)
    # An order bigger than the limit can never be placed.
    too_big = strategies.simulate_market_making(book, mid, max_position=2, order_size=3)
    assert (too_big["position"] == 0).all() and (too_big["equity"] == 0).all()
    # Quotes far outside the market are never hit.
    far_away = strategies.simulate_market_making(book, mid, max_position=5, half_spread=500.0)
    assert (far_away["bought"] == 0).all() and (far_away["sold"] == 0).all()
    for bad_call in (
        lambda: strategies.simulate_market_making(book, mid.iloc[1:], max_position=5),
        lambda: strategies.simulate_market_making(book.drop(columns="ask_price_1"), mid, max_position=5),
        lambda: strategies.simulate_market_making(book, mid, max_position=0),
        lambda: strategies.simulate_market_making(book, mid, max_position=5, order_size=0),
        lambda: strategies.simulate_market_making(book, mid, max_position=5, half_spread=-1),
        lambda: strategies.simulate_market_making(book, mid.where(mid.index != 10), max_position=5),
        lambda: strategies.simulate_market_making(book.assign(bid_price_1=book["bid_price_1"].where(book.index != 10)), mid, max_position=5),
    ):
        with pytest.raises(ValueError):
            bad_call()


# ---------------------------------------------------------------------------
# Bad arguments
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_call", [
    lambda prices: strategies.pairs_bollinger(prices, "A", "A"),
    lambda prices: strategies.pairs_bollinger(prices, "A", "MISSING"),
    lambda prices: strategies.pairs_bollinger(prices, "A", "B", window=1),
    lambda prices: strategies.pairs_bollinger(prices, "A", "B", window=20.0),
    lambda prices: strategies.pairs_bollinger(prices, "A", "B", entry_z=0.5, exit_z=0.5),
    lambda prices: strategies.pairs_bollinger(prices, "A", "B", units=0),
    lambda prices: strategies.pairs_bollinger(prices, "A", "B", units=-1),
    lambda prices: strategies.pairs_bollinger(prices, "A", "B", hedge_ratio="1.4"),
    lambda prices: strategies.pairs_bollinger(prices, "A", "B", hedge_ratio=np.inf),
    lambda prices: strategies.pairs_bollinger(prices["A"], "A", "B"),
    lambda prices: strategies.pairs_bollinger(prices.assign(A=np.nan), "A", "B"),
    lambda prices: strategies.pairs_bollinger(prices.iloc[:1], "A", "B"),
    lambda prices: strategies.pairs_bollinger(prices.assign(A="text"), "A", "B"),
    lambda prices: strategies.zscore_reversion(prices.to_numpy()),
    lambda prices: strategies.zscore_reversion(prices, window=1),
    lambda prices: strategies.zscore_reversion(prices, entry_z=-1),
    lambda prices: strategies.zscore_reversion(prices.assign(A=np.nan)),
    lambda prices: strategies.ema_reversion(prices),
    lambda prices: strategies.ema_reversion(prices["A"], threshold=0),
    lambda prices: strategies.ema_reversion(prices["A"], max_multiple=0.5),
    lambda prices: strategies.ema_reversion(prices["A"], units=np.nan),
    lambda prices: strategies.ema_reversion(prices["A"].where(prices.index != prices.index[3])),
    lambda prices: strategies.basket_arbitrage(prices, {}, "A"),
    lambda prices: strategies.basket_arbitrage(prices, {"A": 1.0, "B": 2.0}, "A"),
    lambda prices: strategies.basket_arbitrage(prices, {"B": "two"}, "A"),
    lambda prices: strategies.basket_arbitrage(prices, {"MISSING": 1.0}, "A"),
    lambda prices: strategies.basket_arbitrage(prices, pd.Series({"B": 1.0}), "A"),
    lambda prices: strategies.creation_redemption_arbitrage(prices, {"B": 1.0}, "A", creation_cost=0),
    lambda prices: strategies.creation_redemption_arbitrage(prices, {"B": 1.0}, "A", creation_cost=-1),
    lambda prices: strategies.creation_redemption_arbitrage(prices, {"B": 1.0}, "A", creation_cost=1, fair_premium=np.nan),
])
def test_bad_arguments_raise_a_value_error_instead_of_returning_nonsense(bad_call):
    with pytest.raises(ValueError):
        bad_call(pair_with_extras(0, n_rows=120))
