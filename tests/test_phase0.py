"""Known-answer checks for data.py, orderbook.py and signals.zscore."""

import numpy as np
import pandas as pd

from systematic import data, orderbook, signals


def test_ou_half_life_is_planted():
    # Regress the change on yesterday's level: dx = b * x_lag. Half-life = -ln2 / ln(1 + b).
    x = data.ou_process(20_000, half_life=20, seed=1)
    b = np.polyfit(x.shift(1).iloc[1:], x.diff().iloc[1:], 1)[0]
    assert abs(-np.log(2) / np.log(1 + b) - 20) < 3


def test_cointegrated_pair_hedge_ratio():
    pair = data.cointegrated_pair(5000, hedge_ratio=1.5, seed=2)
    slope = np.polyfit(pair["B"], pair["A"], 1)[0]
    assert abs(slope - 1.5) < 0.05


def test_etf_basket_fair_value():
    df = data.etf_basket(2000, {"X": 6, "Y": 3, "Z": 1}, seed=3)
    mispricing = df["ETF"] - (6 * df["X"] + 3 * df["Y"] + df["Z"])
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
    v = orderbook.vwap_mid(book)
    assert np.isclose(v.iloc[0], (98.5 + 101.25) / 2)
    assert np.isclose(v.iloc[1], (99.0 + (101 * 10 + 102 * 10) / 20) / 2)


def test_fake_book_round_trips_mid():
    mid = data.random_walk(200, seed=4)
    book = data.fake_order_book(mid, levels=3)
    assert np.allclose(orderbook.mid_price(book), mid)


def test_zscore_uses_only_the_past():
    x = data.random_walk(300, seed=5)
    z_full = signals.zscore(x, 50)
    # Changing the future must not change today's z-score.
    x_changed = x.copy()
    x_changed.iloc[200:] += 1000
    z_changed = signals.zscore(x_changed, 50)
    pd.testing.assert_series_equal(z_full.iloc[:200], z_changed.iloc[:200])
    assert z_full.iloc[:49].isna().all() and z_full.iloc[49:].notna().all()


def test_sample_data_loads():
    book = data.load_order_book(data.SAMPLE_DIR / "prosperity_basket_day.csv", "CROISSANTS")
    assert {"bid_price_1", "ask_volume_1"} <= set(book.columns) and len(book) > 100
    panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv")
    assert panel.shape == (500, 51) and panel.notna().all().all()
