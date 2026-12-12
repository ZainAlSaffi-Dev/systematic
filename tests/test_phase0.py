"""Known-answer checks for data.py, orderbook.py and signals.zscore."""

import numpy as np
import pandas as pd
import pytest

from systematic import data, orderbook, signals


def test_ou_half_life_is_planted():
    # Regress today's change on yesterday's level: change = slope * yesterday + noise.
    # The fraction of a gap that survives one step is (1 + slope), so half-life = -ln(2) / ln(1 + slope).
    spread = data.ou_process(20_000, half_life=20, seed=1)
    yesterday = spread.shift(1).iloc[1:]
    change = spread.diff().iloc[1:]
    slope = np.polyfit(yesterday, change, 1)[0]
    assert abs(-np.log(2) / np.log(1 + slope) - 20) < 3


def test_cointegrated_pair_hedge_ratio():
    pair = data.cointegrated_pair(5000, hedge_ratio=1.5, seed=2)
    slope = np.polyfit(pair["B"], pair["A"], 1)[0]
    assert abs(slope - 1.5) < 0.05


def test_etf_basket_fair_value():
    prices = data.etf_basket(2000, {"X": 6, "Y": 3, "Z": 1}, seed=3)
    mispricing = prices["ETF"] - (6 * prices["X"] + 3 * prices["Y"] + prices["Z"])
    assert abs(mispricing.mean()) < 0.5


def test_orderbook_prices():
    book = pd.DataFrame(
        {"bid_price_1": [99.0, 99.0], "bid_volume_1": [10.0, 30.0],
         "ask_price_1": [101.0, 101.0], "ask_volume_1": [30.0, 10.0],
         "bid_price_2": [98.0, np.nan], "bid_volume_2": [10.0, np.nan],
         "ask_price_2": [102.0, 102.0], "ask_volume_2": [10.0, 10.0]}
    )
    assert list(orderbook.mid_price(book)) == [100.0, 100.0]
    assert list(orderbook.spread(book)) == [2.0, 2.0]
    # Small bid volume -> microprice leans to the bid; big bid volume -> leans to the ask.
    assert list(orderbook.microprice(book)) == [99.5, 100.5]
    assert list(orderbook.book_imbalance(book)) == [-0.5, 0.5]
    # Row 0 bid VWAP = (99*10 + 98*10)/20 = 98.5, ask = (101*30 + 102*10)/40 = 101.25.
    # Row 1: the NaN bid level is ignored, so bid VWAP = 99.
    vwap = orderbook.vwap_mid(book)
    assert np.isclose(vwap.iloc[0], (98.5 + 101.25) / 2)
    assert np.isclose(vwap.iloc[1], (99.0 + (101 * 10 + 102 * 10) / 20) / 2)


def test_fake_book_round_trips_mid():
    mid = data.random_walk(200, seed=4)
    book = data.fake_order_book(mid, levels=3)
    assert np.allclose(orderbook.mid_price(book), mid)


def test_zscore_uses_only_the_past():
    prices = data.random_walk(300, seed=5)
    z_original = signals.zscore(prices, 50)
    # Changing the future must not change today's z-score.
    prices_with_new_future = prices.copy()
    prices_with_new_future.iloc[200:] += 1000
    z_after_change = signals.zscore(prices_with_new_future, 50)
    pd.testing.assert_series_equal(z_original.iloc[:200], z_after_change.iloc[:200])
    assert z_original.iloc[:49].isna().all() and z_original.iloc[49:].notna().all()


def test_sample_data_loads():
    book = data.load_order_book(data.SAMPLE_DIR / "prosperity_basket_day.csv", "CROISSANTS")
    assert {"bid_price_1", "ask_volume_1"} <= set(book.columns) and len(book) > 100
    panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv")
    assert panel.shape == (500, 51) and panel.notna().all().all()


def test_orderbook_multi_level_prices():
    # The 3-row toy book of lecture 01. The last row has no second ask level.
    book = pd.DataFrame(
        {"bid_price_1": [99.0, 99.0, 100.0], "bid_volume_1": [30.0, 10.0, 25.0],
         "ask_price_1": [101.0, 101.0, 101.0], "ask_volume_1": [10.0, 30.0, 25.0],
         "bid_price_2": [98.0, 98.0, 99.0], "bid_volume_2": [20.0, 40.0, 15.0],
         "ask_price_2": [102.0, 102.0, np.nan], "ask_volume_2": [40.0, 20.0, np.nan]}
    )
    # Row 0: bid VWAP 98.6, ask VWAP 101.8, 50 units each side -> 100.2.
    # Row 2: bid VWAP 99.625 (40 units), ask VWAP 101 (25 units) -> (99.625*25 + 101*40) / 65.
    weighted = orderbook.weighted_vwap_mid(book)
    assert np.allclose(weighted, [100.2, 99.8, (99.625 * 25 + 101 * 40) / 65])
    # With one level it is the microprice.
    assert np.allclose(orderbook.weighted_vwap_mid(book, levels=1), orderbook.microprice(book))
    # Biggest levels: row 0 bid 99 (30) and ask 102 (40); row 1 bid 98 (40) and ask 101 (30); row 2 ties go to level 1.
    assert list(orderbook.max_volume_mid(book)) == [100.5, 99.5, 100.5]
    with pytest.raises(ValueError):
        orderbook.weighted_vwap_mid(book, levels=0)


def test_trade_vwap_by_hand():
    prices = pd.Series([100.0, 101.0, 99.0, 102.0])
    volumes = pd.Series([5.0, 15.0, 10.0, 0.0])
    vwap = orderbook.trade_vwap(prices, volumes, window=2)
    assert np.isnan(vwap.iloc[0])
    assert np.allclose(vwap.iloc[1:], [(500 + 1515) / 20, (1515 + 990) / 25, 99.0])
    # A window with no traded volume has no VWAP.
    assert np.isnan(orderbook.trade_vwap(prices, pd.Series([0.0, 0.0, 1.0, 1.0]), window=2).iloc[1])
    with pytest.raises(ValueError):
        orderbook.trade_vwap(prices, volumes.iloc[:3], window=2)
