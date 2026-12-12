"""Known-answer checks for signals.py (everything except zscore, which test_phase0 covers)."""

import numpy as np
import pandas as pd
import pytest

from systematic import data, ou, signals


def test_simple_and_log_returns_by_hand():
    prices = pd.Series([100.0, 110.0, 99.0])
    simple = signals.simple_returns(prices)
    assert np.isnan(simple.iloc[0])
    assert np.allclose(simple.iloc[1:], [0.10, -0.10])
    logs = signals.log_returns(prices)
    assert np.allclose(logs.iloc[1:], [np.log(1.1), np.log(0.9)])
    # Log returns add up over time: the sum equals the log of the total move.
    assert np.isclose(logs.sum(), np.log(99.0 / 100.0))


def test_ema_matches_pandas_and_hand_recursion():
    prices = data.random_walk(300, seed=1)
    result = signals.ema(prices, span=20)
    pd.testing.assert_series_equal(result, prices.ewm(span=20, adjust=False).mean())
    # The hand-written recursion: ema_t = alpha * price_t + (1 - alpha) * ema_(t-1).
    alpha = 2 / (20 + 1)
    by_hand = prices.iloc[0]
    for price in prices.iloc[1:]:
        by_hand = alpha * price + (1 - alpha) * by_hand
    assert np.isclose(result.iloc[-1], by_hand)
    pd.testing.assert_series_equal(signals.ema_deviation(prices, 20), prices - result)


def test_bollinger_bands_agree_with_zscore():
    spread = data.ou_process(500, half_life=10, seed=2)
    bands = signals.bollinger_bands(spread, window=50, n_std=2.0)
    zscores = signals.zscore(spread, window=50)
    assert list(bands.columns) == ["middle", "upper", "lower"]
    # Above the upper band <=> z-score > 2, below the lower band <=> z-score < -2.
    has_history = zscores.notna()
    assert ((spread > bands["upper"])[has_history] == (zscores > 2.0)[has_history]).all()
    assert ((spread < bands["lower"])[has_history] == (zscores < -2.0)[has_history]).all()
    assert bands.iloc[:49].isna().all().all()


def test_ols_hedge_ratio_recovers_planted_ratio():
    pair = data.cointegrated_pair(5000, hedge_ratio=1.5, seed=2)
    assert abs(signals.ols_hedge_ratio(pair["A"], pair["B"]) - 1.5) < 0.05


def test_rolling_hedge_ratio_last_value_matches_ols():
    pair = data.cointegrated_pair(1000, hedge_ratio=1.5, seed=3)
    ratios = signals.rolling_hedge_ratio(pair["A"], pair["B"], window=200)
    last_window_ratio = signals.ols_hedge_ratio(pair["A"].iloc[-200:], pair["B"].iloc[-200:])
    assert np.isclose(ratios.iloc[-1], last_window_ratio)
    assert ratios.iloc[:199].isna().all() and ratios.iloc[199:].notna().all()


def test_rolling_functions_do_not_use_the_future():
    pair = data.cointegrated_pair(600, seed=4)
    changed = pair.copy()
    changed.iloc[400:] += 500.0  # mess up the future
    for make_signal in [
        lambda prices: signals.rolling_hedge_ratio(prices["A"], prices["B"], 100),
        lambda prices: signals.ema(prices["A"], 20),
        lambda prices: signals.bollinger_bands(prices["A"], 50)["upper"],
    ]:
        pd.testing.assert_series_equal(make_signal(pair).iloc[:400], make_signal(changed).iloc[:400])


def test_make_spread_with_float_and_series():
    pair = data.cointegrated_pair(300, seed=5)
    fixed = signals.make_spread(pair["A"], pair["B"], 1.5)
    assert np.allclose(fixed, pair["A"] - 1.5 * pair["B"])
    ratios = pd.Series(1.5, index=pair.index)
    assert np.allclose(signals.make_spread(pair["A"], pair["B"], ratios), fixed)


def test_basket_spread_of_planted_etf_is_centred_on_zero():
    prices = data.etf_basket(5000, {"X": 6, "Y": 3, "Z": 1}, seed=3)
    premium = signals.basket_spread(prices, {"X": 6, "Y": 3, "Z": 1})
    assert abs(premium.mean()) < 1.0


def test_no_effect_unrelated_walks_give_a_spread_that_does_not_revert():
    # Two unrelated random walks still give you a hedge ratio (OLS always returns
    # a number), but the spread built from it doesn't mean-revert in any useful way.
    # Careful: OLS picks the ratio that makes the spread look as flat as possible, so
    # even fake spreads come out with half-lives of ~50-200 on 2000 rows, not inf.
    # That's "spurious regression", and why you need a proper cointegration test.
    walk_a = data.random_walk(2000, seed=10)
    walk_b = data.random_walk(2000, seed=11)
    fake_spread = signals.make_spread(walk_a, walk_b, signals.ols_hedge_ratio(walk_a, walk_b))
    pair = data.cointegrated_pair(2000, half_life=20, seed=12)
    real_spread = signals.make_spread(pair["A"], pair["B"], signals.ols_hedge_ratio(pair["A"], pair["B"]))
    assert ou.half_life(real_spread) < 40
    assert ou.half_life(fake_spread) > 5 * ou.half_life(real_spread)


def test_bad_inputs_raise():
    prices = data.random_walk(100, seed=6)
    with pytest.raises(ValueError):
        signals.log_returns(pd.Series([1.0, 0.0, 2.0]))
    with pytest.raises(ValueError):
        signals.ema(prices, span=0)
    with pytest.raises(ValueError):
        signals.bollinger_bands(prices, window=1)
    with pytest.raises(ValueError):
        signals.ols_hedge_ratio(prices, prices.iloc[:50])
    with_nan = prices.copy()
    with_nan.iloc[5] = np.nan
    with pytest.raises(ValueError):
        signals.ols_hedge_ratio(with_nan, prices)
    with pytest.raises(ValueError):
        signals.basket_spread(pd.DataFrame({"ETF": [1.0], "X": [1.0]}), {"X": 1, "Q": 2})


def test_misaligned_hedge_ratio_series_raises_instead_of_making_nans():
    # Bug found in review: a ratio Series with other timestamps used to be glued onto
    # the prices by pandas, giving a spread twice as long and full of NaNs.
    pair = data.cointegrated_pair(100, seed=7)
    ratios_with_dates = pd.Series(1.5, index=pd.date_range("2024-01-01", periods=100))
    with pytest.raises(ValueError, match="different index"):
        signals.make_spread(pair["A"], pair["B"], ratios_with_dates)


def test_silly_windows_and_numpy_arrays_raise_clear_errors():
    # Bug found in review: window=0 or 1 used to return an all-NaN z-score with no
    # complaint, and a numpy array crashed with "has no attribute 'rolling'".
    prices = data.random_walk(100, seed=8)
    for silly_window in [0, 1, -3, 2.5]:
        with pytest.raises(ValueError, match="window"):
            signals.zscore(prices, window=silly_window)
    with pytest.raises(ValueError, match="pd.Series"):
        signals.zscore(prices.to_numpy(), window=10)
    with pytest.raises(ValueError, match="pd.Series"):
        signals.ema(prices.to_numpy(), span=10)
    with pytest.raises(ValueError, match="weights is empty"):
        signals.basket_spread(pd.DataFrame({"ETF": [1.0, 2.0]}), {})
