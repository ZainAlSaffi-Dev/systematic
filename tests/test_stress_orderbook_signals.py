"""Stress tests for orderbook.py, signals.py, ou.py and the fake-data makers in data.py.

Every check here is one of three kinds:

1. **Brute force**: redo the calculation one row at a time with plain Python
   and compare with the library's vectorised answer on many random inputs.
2. **Property**: something that must hold for any input (a price between the
   best bid and the best ask, a z-score that doesn't change when you rescale
   the price, no use of future rows).
3. **Edge case**: empty books, zero volume, constant prices, bad arguments.
"""

import math

import numpy as np
import pandas as pd
import pytest

from systematic import data, orderbook, ou, signals

SEEDS = range(12)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def random_book(seed: int, n_rows: int = 60, n_levels: int = 3, missing: float = 0.4) -> pd.DataFrame:
    """A random but valid order book. Level 1 always exists; deeper levels are missing at random."""
    rng = np.random.default_rng(seed)
    mid = 1000 + rng.normal(0, 3, n_rows).cumsum()
    columns = {}
    bid_price = np.floor(mid) - rng.integers(0, 3, n_rows)
    ask_price = np.ceil(mid) + 1 + rng.integers(0, 3, n_rows)
    for level in range(1, n_levels + 1):
        bid_volume = rng.integers(1, 60, n_rows).astype(float)
        ask_volume = rng.integers(1, 60, n_rows).astype(float)
        level_bid, level_ask = bid_price.astype(float).copy(), ask_price.astype(float).copy()
        if level > 1:
            for prices, volumes in ((level_bid, bid_volume), (level_ask, ask_volume)):
                gone = rng.random(n_rows) < missing
                prices[gone] = np.nan
                volumes[gone] = np.nan
        columns[f"bid_price_{level}"], columns[f"bid_volume_{level}"] = level_bid, bid_volume
        columns[f"ask_price_{level}"], columns[f"ask_volume_{level}"] = level_ask, ask_volume
        bid_price = bid_price - rng.integers(1, 4, n_rows)
        ask_price = ask_price + rng.integers(1, 4, n_rows)
    return pd.DataFrame(columns, index=pd.Index(np.arange(n_rows) * 100, name="timestamp"))


def side_levels(row: pd.Series, side: str, n_levels: int) -> list[tuple[float, float]]:
    """The (price, volume) pairs that exist on one side of one snapshot."""
    pairs = []
    for level in range(1, n_levels + 1):
        price, volume = row[f"{side}_price_{level}"], row[f"{side}_volume_{level}"]
        if not (math.isnan(price) or math.isnan(volume)):
            pairs.append((price, volume))
    return pairs


def side_vwap(pairs: list[tuple[float, float]]) -> float:
    total = sum(volume for _, volume in pairs)
    return sum(price * volume for price, volume in pairs) / total if total > 0 else math.nan


def assert_series_close(actual: pd.Series, expected: list[float]) -> None:
    np.testing.assert_allclose(actual.to_numpy(dtype=float), np.array(expected, dtype=float), rtol=1e-10, atol=1e-9, equal_nan=True)


def assert_no_lookahead(function, series: pd.Series, cut: int) -> None:
    """Rows before `cut` must not change when everything from `cut` onwards changes."""
    changed = series.copy()
    changed.iloc[cut:] = changed.iloc[cut:] * 3 + 50
    before, after = function(series), function(changed)
    pd.testing.assert_series_equal(before.iloc[:cut], after.iloc[:cut])


# ---------------------------------------------------------------------------
# orderbook.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("n_levels", [1, 2, 3, 5])
def test_every_book_price_matches_a_row_by_row_calculation(seed, n_levels):
    book = random_book(seed, n_levels=n_levels)
    expected = {name: [] for name in ("mid", "spread", "micro", "vwap", "weighted", "weighted_2", "max_volume", "imbalance_1", "imbalance_all")}
    for _, row in book.iterrows():
        bids, asks = side_levels(row, "bid", n_levels), side_levels(row, "ask", n_levels)
        best_bid, bid_volume = bids[0]
        best_ask, ask_volume = asks[0]
        expected["mid"].append((best_bid + best_ask) / 2)
        expected["spread"].append(best_ask - best_bid)
        expected["micro"].append((best_bid * ask_volume + best_ask * bid_volume) / (bid_volume + ask_volume))
        expected["vwap"].append((side_vwap(bids) + side_vwap(asks)) / 2)
        for key, depth in (("weighted", n_levels), ("weighted_2", min(2, n_levels))):
            top_bids, top_asks = side_levels(row, "bid", depth), side_levels(row, "ask", depth)
            total_bid, total_ask = sum(volume for _, volume in top_bids), sum(volume for _, volume in top_asks)
            expected[key].append((side_vwap(top_bids) * total_ask + side_vwap(top_asks) * total_bid) / (total_bid + total_ask))
        # max() returns the first of equal maxima, so a tie goes to the level nearest the top.
        expected["max_volume"].append((max(bids, key=lambda pair: pair[1])[0] + max(asks, key=lambda pair: pair[1])[0]) / 2)
        expected["imbalance_1"].append((bid_volume - ask_volume) / (bid_volume + ask_volume))
        total_bid, total_ask = sum(volume for _, volume in bids), sum(volume for _, volume in asks)
        expected["imbalance_all"].append((total_bid - total_ask) / (total_bid + total_ask))

    assert_series_close(orderbook.mid_price(book), expected["mid"])
    assert_series_close(orderbook.spread(book), expected["spread"])
    assert_series_close(orderbook.microprice(book), expected["micro"])
    assert_series_close(orderbook.vwap_mid(book), expected["vwap"])
    assert_series_close(orderbook.weighted_vwap_mid(book), expected["weighted"])
    assert_series_close(orderbook.weighted_vwap_mid(book, levels=2), expected["weighted_2"])
    assert_series_close(orderbook.max_volume_mid(book), expected["max_volume"])
    assert_series_close(orderbook.book_imbalance(book), expected["imbalance_1"])
    assert_series_close(orderbook.book_imbalance(book, levels=n_levels), expected["imbalance_all"])


@pytest.mark.parametrize("seed", SEEDS)
def test_book_prices_stay_inside_the_book(seed):
    book = random_book(seed, n_levels=4)
    best_bid, best_ask = orderbook.best_bid(book), orderbook.best_ask(book)
    lowest_bid = book[[column for column in book if column.startswith("bid_price")]].min(axis=1)
    highest_ask = book[[column for column in book if column.startswith("ask_price")]].max(axis=1)
    for price in (orderbook.mid_price(book), orderbook.microprice(book)):
        assert ((price >= best_bid) & (price <= best_ask)).all()
    for price in (orderbook.vwap_mid(book), orderbook.weighted_vwap_mid(book), orderbook.max_volume_mid(book)):
        assert ((price >= lowest_bid) & (price <= highest_ask)).all()
    for levels in (1, 2, 4):
        assert orderbook.book_imbalance(book, levels=levels).abs().max() <= 1
    assert (orderbook.spread(book) > 0).all()


@pytest.mark.parametrize("seed", SEEDS)
def test_book_prices_follow_the_units_of_the_book(seed):
    book = random_book(seed)
    price_columns = [column for column in book if "price" in column]
    volume_columns = [column for column in book if "volume" in column]
    shifted, scaled, bigger_lots = book.copy(), book.copy(), book.copy()
    shifted[price_columns] += 250.0
    scaled[price_columns] *= 0.01
    bigger_lots[volume_columns] *= 7.0
    for function in (orderbook.mid_price, orderbook.microprice, orderbook.vwap_mid, orderbook.weighted_vwap_mid, orderbook.max_volume_mid):
        base = function(book)
        np.testing.assert_allclose(function(shifted), base + 250.0, rtol=1e-12)
        np.testing.assert_allclose(function(scaled), base * 0.01, rtol=1e-12)
        # Multiplying every volume by the same number changes no price.
        np.testing.assert_allclose(function(bigger_lots), base, rtol=1e-12)
    np.testing.assert_allclose(orderbook.book_imbalance(bigger_lots, levels=3), orderbook.book_imbalance(book, levels=3), rtol=1e-12)


@pytest.mark.parametrize("seed", SEEDS)
def test_swapping_bids_and_asks_mirrors_every_price(seed):
    book = random_book(seed)
    centre = 5000.0
    mirrored = pd.DataFrame(index=book.index)
    for level in (1, 2, 3):
        # A bid at price p becomes an ask at (centre - p) with the same volume, and the other way round.
        mirrored[f"bid_price_{level}"] = centre - book[f"ask_price_{level}"]
        mirrored[f"bid_volume_{level}"] = book[f"ask_volume_{level}"]
        mirrored[f"ask_price_{level}"] = centre - book[f"bid_price_{level}"]
        mirrored[f"ask_volume_{level}"] = book[f"bid_volume_{level}"]
    for function in (orderbook.mid_price, orderbook.microprice, orderbook.vwap_mid, orderbook.weighted_vwap_mid, orderbook.max_volume_mid):
        np.testing.assert_allclose(function(mirrored), centre - function(book), rtol=1e-12)
    np.testing.assert_allclose(orderbook.book_imbalance(mirrored, levels=3), -orderbook.book_imbalance(book, levels=3), atol=1e-12)
    np.testing.assert_allclose(orderbook.spread(mirrored), orderbook.spread(book), rtol=1e-12)


@pytest.mark.parametrize("seed", SEEDS)
def test_book_functions_ignore_column_order_and_leave_the_book_alone(seed):
    book = random_book(seed)
    original = book.copy(deep=True)
    shuffled = book[list(np.random.default_rng(seed).permutation(book.columns))]
    for function in (orderbook.best_bid, orderbook.best_ask, orderbook.mid_price, orderbook.spread, orderbook.microprice,
                     orderbook.vwap_mid, orderbook.weighted_vwap_mid, orderbook.max_volume_mid, orderbook.book_imbalance):
        result = function(book)
        assert result.index.equals(book.index)
        np.testing.assert_allclose(function(shuffled), result, equal_nan=True)
    pd.testing.assert_frame_equal(book, original)


def test_one_level_book_with_equal_volumes_gives_the_mid_everywhere():
    book = pd.DataFrame({"bid_price_1": [99.0, 10.0], "bid_volume_1": [5.0, 8.0], "ask_price_1": [101.0, 10.5], "ask_volume_1": [5.0, 8.0]})
    for function in (orderbook.microprice, orderbook.vwap_mid, orderbook.weighted_vwap_mid, orderbook.max_volume_mid):
        assert list(function(book)) == [100.0, 10.25]
    assert list(orderbook.book_imbalance(book)) == [0.0, 0.0]


def test_empty_sides_and_zero_volume_give_nan_not_a_crash():
    book = pd.DataFrame({
        "bid_price_1": [99.0, np.nan, 99.0, 99.0], "bid_volume_1": [10.0, np.nan, 0.0, 10.0],
        "ask_price_1": [101.0, 101.0, 101.0, np.nan], "ask_volume_1": [10.0, 10.0, 0.0, np.nan],
        "bid_price_2": [98.0, np.nan, np.nan, np.nan], "bid_volume_2": [5.0, np.nan, np.nan, np.nan],
        "ask_price_2": [102.0, np.nan, np.nan, np.nan], "ask_volume_2": [5.0, np.nan, np.nan, np.nan],
    })
    with np.errstate(all="raise"):   # a silent divide-by-zero warning would fail here
        results = {function.__name__: function(book) for function in (
            orderbook.mid_price, orderbook.spread, orderbook.microprice, orderbook.vwap_mid,
            orderbook.weighted_vwap_mid, orderbook.max_volume_mid, orderbook.book_imbalance)}
    for name, result in results.items():
        assert not np.isinf(result).any(), name
        assert not np.isnan(result.iloc[0]), name
        # Row 1 has no bids, row 3 has no asks: there is no two-sided price.
        if name != "book_imbalance":
            assert np.isnan(result.iloc[1]) and np.isnan(result.iloc[3]), name
    # Row 2 has prices but zero volume: nothing to weight by.
    for name in ("microprice", "vwap_mid", "weighted_vwap_mid", "book_imbalance"):
        assert np.isnan(results[name].iloc[2]), name
    assert results["mid_price"].iloc[2] == 100.0


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("window", [1, 2, 7, 25])
def test_trade_vwap_matches_a_row_by_row_calculation(seed, window):
    rng = np.random.default_rng(seed)
    prices = pd.Series(100 + rng.normal(0, 1, 80).cumsum())
    volumes = pd.Series(rng.integers(0, 4, 80).astype(float))    # about a quarter of the rows have no volume
    expected = []
    for row in range(80):
        if row < window - 1:
            expected.append(math.nan)
            continue
        window_prices, window_volumes = prices.iloc[row - window + 1: row + 1], volumes.iloc[row - window + 1: row + 1]
        total = window_volumes.sum()
        expected.append((window_prices * window_volumes).sum() / total if total > 0 else math.nan)
    result = orderbook.trade_vwap(prices, volumes, window)
    assert_series_close(result, expected)
    # A weighted average can never leave the range of the prices it averages.
    inside = result.notna()
    assert (result[inside] <= prices.rolling(window).max()[inside] + 1e-9).all()
    assert (result[inside] >= prices.rolling(window).min()[inside] - 1e-9).all()
    # Equal volumes on every trade turn the VWAP into the plain rolling mean.
    np.testing.assert_allclose(orderbook.trade_vwap(prices, pd.Series(3.0, index=prices.index), window), prices.rolling(window).mean(), equal_nan=True)


def test_trade_vwap_and_weighted_vwap_reject_bad_arguments():
    prices, volumes = pd.Series([1.0, 2.0, 3.0]), pd.Series([1.0, 1.0, 1.0])
    for bad_window in (0, -3):
        with pytest.raises(ValueError):
            orderbook.trade_vwap(prices, volumes, bad_window)
    with pytest.raises(ValueError):
        orderbook.trade_vwap(prices, volumes.set_axis([5, 6, 7]), 2)
    for bad_levels in (0, -1):
        with pytest.raises(ValueError):
            orderbook.weighted_vwap_mid(random_book(0), levels=bad_levels)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("levels", [1, 3, 5])
def test_fake_order_book_is_a_valid_book_around_the_mid(seed, levels):
    mid = data.random_walk(300, start=500.0, seed=seed)
    book = data.fake_order_book(mid, half_spread=2.0, levels=levels, seed=seed)
    assert book.index.equals(mid.index)
    np.testing.assert_allclose(orderbook.mid_price(book), mid)
    np.testing.assert_allclose(orderbook.spread(book), 4.0)
    for level in range(1, levels + 1):
        assert (book[f"bid_volume_{level}"] > 0).all() and (book[f"ask_volume_{level}"] > 0).all()
        if level > 1:
            # Deeper levels are worse prices: lower bids, higher asks.
            assert (book[f"bid_price_{level}"] < book[f"bid_price_{level - 1}"]).all()
            assert (book[f"ask_price_{level}"] > book[f"ask_price_{level - 1}"]).all()


def test_sample_order_book_loads_as_a_valid_book_for_every_product():
    path = data.SAMPLE_DIR / "prosperity_basket_day.csv"
    raw = pd.read_csv(path, sep=";")
    assert raw["product"].nunique() >= 4
    for product, product_rows in raw.groupby("product"):
        book = data.load_order_book(path, product)
        assert len(book) == len(product_rows) and book.index.name == "timestamp"
        assert book.index.is_monotonic_increasing and book.index.is_unique
        assert all(column.startswith(("bid_", "ask_")) for column in book.columns) and (book.dtypes == float).all()
        # The file ships its own mid price: ours has to agree with it on every row.
        np.testing.assert_allclose(orderbook.mid_price(book), product_rows["mid_price"])
        assert (orderbook.spread(book) > 0).all()
        volumes = book[[column for column in book.columns if "volume" in column]]
        assert not (volumes <= 0).any().any()
        for level in (2, 3):
            # Deeper levels, where they exist, are worse prices than the level above.
            assert not (book[f"bid_price_{level}"] >= book[f"bid_price_{level - 1}"]).any()
            assert not (book[f"ask_price_{level}"] <= book[f"ask_price_{level - 1}"]).any()
            # A price with no volume, or a volume with no price, would be a broken row.
            assert (book[f"bid_price_{level}"].isna() == book[f"bid_volume_{level}"].isna()).all()
        for function in (orderbook.microprice, orderbook.vwap_mid, orderbook.weighted_vwap_mid, orderbook.max_volume_mid):
            price = function(book)
            lowest_bid = book[[column for column in book.columns if column.startswith("bid_price")]].min(axis=1)
            highest_ask = book[[column for column in book.columns if column.startswith("ask_price")]].max(axis=1)
            assert price.notna().all() and ((price >= lowest_bid) & (price <= highest_ask)).all()


def test_order_book_loader_explains_what_is_wrong_with_the_request(tmp_path):
    path = data.SAMPLE_DIR / "prosperity_basket_day.csv"
    with pytest.raises(ValueError, match="CROISSANTS"):
        data.load_order_book(path, "CROISSANT")              # a typo: the error lists the real names
    with pytest.raises(ValueError, match="sep"):
        data.load_order_book(path, "CROISSANTS", sep=",")     # wrong separator: one giant column
    comma_file = tmp_path / "book.csv"
    rows = pd.DataFrame({
        "timestamp": [0, 0, 100, 100], "product": ["KELP", "INK", "KELP", "INK"], "profit_and_loss": [0.0, 0.0, 1.0, 2.0],
        "bid_price_1": [99, 49, 100, 50], "bid_volume_1": [5, 6, 7, 8], "ask_price_1": [101, 51, 102, 52], "ask_volume_1": [1, 2, 3, 4],
    })
    rows.to_csv(comma_file, index=False)
    book = data.load_order_book(comma_file, "INK", sep=",")
    assert list(book.index) == [0, 100] and list(book.columns) == ["bid_price_1", "bid_volume_1", "ask_price_1", "ask_volume_1"]
    assert list(orderbook.mid_price(book)) == [50.0, 51.0]
    rows.drop(columns="product").to_csv(comma_file, index=False)
    with pytest.raises(ValueError, match="product"):
        data.load_order_book(comma_file, "INK", sep=",")


def test_sample_price_panel_loads_clean():
    panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv")
    assert panel.shape[0] >= 100 and panel.shape[1] >= 5
    assert (panel.dtypes == float).all() and panel.notna().all().all() and (panel > 0).all().all()
    assert panel.index.is_monotonic_increasing and panel.index.is_unique and panel.columns.is_unique
    assert (panel.nunique() > 1).all()                        # no asset that never moves


# ---------------------------------------------------------------------------
# signals.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("window", [2, 5, 30])
def test_zscore_and_bollinger_match_a_row_by_row_calculation(seed, window):
    prices = data.random_walk(120, seed=seed)
    expected_z, expected_upper, expected_lower = [], [], []
    for row in range(len(prices)):
        if row < window - 1:
            expected_z.append(math.nan), expected_upper.append(math.nan), expected_lower.append(math.nan)
            continue
        chunk = prices.iloc[row - window + 1: row + 1].to_numpy()
        mean, std = chunk.mean(), chunk.std(ddof=1)
        expected_z.append((chunk[-1] - mean) / std)
        expected_upper.append(mean + 2.5 * std), expected_lower.append(mean - 2.5 * std)
    z_scores = signals.zscore(prices, window)
    bands = signals.bollinger_bands(prices, window, n_std=2.5)
    assert_series_close(z_scores, expected_z)
    assert_series_close(bands["upper"], expected_upper)
    assert_series_close(bands["lower"], expected_lower)
    # The band and the z-score are the same rule drawn two ways.
    ready = z_scores.notna()
    assert ((prices > bands["upper"])[ready] == (z_scores > 2.5)[ready]).all()
    assert ((prices < bands["lower"])[ready] == (z_scores < -2.5)[ready]).all()
    # A z-score inside a window of w points can never exceed (w - 1) / sqrt(w).
    assert z_scores.abs().max() <= (window - 1) / math.sqrt(window) + 1e-9


@pytest.mark.parametrize("seed", SEEDS)
def test_zscore_ignores_the_units_of_the_price(seed):
    prices = data.random_walk(200, seed=seed)
    base = signals.zscore(prices, 20)
    np.testing.assert_allclose(signals.zscore(prices * 37.5 + 1000, 20), base, atol=1e-8, equal_nan=True)
    # Flipping the sign of the price flips the sign of the z-score.
    np.testing.assert_allclose(signals.zscore(-prices, 20), -base, atol=1e-8, equal_nan=True)


def test_zscore_of_a_flat_price_is_nan_not_infinite():
    flat_then_moving = pd.Series([5.0] * 30 + [5.0, 6.0, 7.0, 6.5])
    z_scores = signals.zscore(flat_then_moving, 10)
    assert not np.isinf(z_scores).any()
    assert z_scores.iloc[9:30].isna().all()      # every full window so far is flat: 0 / 0
    assert z_scores.iloc[31:].notna().all()


@pytest.mark.parametrize("seed", SEEDS)
def test_rolling_signals_never_use_future_rows(seed):
    prices = data.random_walk(150, start=300.0, seed=seed)
    other = data.random_walk(150, start=200.0, seed=seed + 100)
    cut = 90
    assert_no_lookahead(lambda series: signals.zscore(series, 20), prices, cut)
    assert_no_lookahead(lambda series: signals.ema(series, 15), prices, cut)
    assert_no_lookahead(lambda series: signals.ema_deviation(series, 15), prices, cut)
    assert_no_lookahead(lambda series: signals.simple_returns(series), prices, cut)
    assert_no_lookahead(lambda series: signals.log_returns(series), prices, cut)
    assert_no_lookahead(lambda series: signals.bollinger_bands(series, 20)["upper"], prices, cut)
    assert_no_lookahead(lambda series: signals.rolling_hedge_ratio(series, other, 30), prices, cut)
    assert_no_lookahead(lambda series: signals.rolling_hedge_ratio(other, series, 30), prices, cut)


@pytest.mark.parametrize("seed", SEEDS)
def test_returns_compound_back_to_the_price(seed):
    prices = data.random_walk(250, start=500.0, vol=2.0, seed=seed)
    simple, logs = signals.simple_returns(prices), signals.log_returns(prices)
    assert np.isnan(simple.iloc[0]) and np.isnan(logs.iloc[0])
    np.testing.assert_allclose(prices.iloc[0] * (1 + simple.iloc[1:]).cumprod(), prices.iloc[1:], rtol=1e-10)
    np.testing.assert_allclose(prices.iloc[0] * np.exp(logs.iloc[1:].cumsum()), prices.iloc[1:], rtol=1e-10)
    np.testing.assert_allclose(np.log1p(simple.iloc[1:]), logs.iloc[1:], atol=1e-12)
    # A DataFrame is handled column by column.
    frame = pd.DataFrame({"x": prices, "y": prices * 2 + 3})
    pd.testing.assert_series_equal(signals.simple_returns(frame)["x"], simple, check_names=False)
    pd.testing.assert_series_equal(signals.log_returns(frame)["y"], signals.log_returns(frame["y"]), check_names=False)


@pytest.mark.parametrize("bad_price", [0.0, -5.0])
def test_log_returns_refuse_prices_that_have_no_log(bad_price):
    with pytest.raises(ValueError):
        signals.log_returns(pd.Series([10.0, bad_price, 11.0]))


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("span", [1, 2, 12, 60])
def test_ema_matches_its_recursion(seed, span):
    prices = data.random_walk(100, seed=seed)
    alpha = 2 / (span + 1)
    expected = [prices.iloc[0]]
    for price in prices.iloc[1:]:
        expected.append(alpha * price + (1 - alpha) * expected[-1])
    result = signals.ema(prices, span)
    assert_series_close(result, expected)
    # An average of past prices can't leave the range of the prices seen so far.
    assert (result <= prices.cummax() + 1e-9).all() and (result >= prices.cummin() - 1e-9).all()
    assert_series_close(signals.ema_deviation(prices, span), list(prices.to_numpy() - np.array(expected)))


def test_ema_and_bands_reject_bad_arguments():
    prices = pd.Series([1.0, 2.0, 3.0, 4.0])
    for bad_span in (0, -2):
        with pytest.raises(ValueError):
            signals.ema(prices, bad_span)
    with pytest.raises(ValueError):
        signals.bollinger_bands(prices, 2, n_std=-1.0)
    np.testing.assert_allclose(signals.ema(pd.Series([7.0] * 20), 5), 7.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_hedge_ratios_match_numpy_least_squares(seed):
    pair = data.cointegrated_pair(300, hedge_ratio=0.5 + 0.25 * seed, seed=seed)
    slope = np.polyfit(pair["B"], pair["A"], 1)[0]
    assert signals.ols_hedge_ratio(pair["A"], pair["B"]) == pytest.approx(slope, rel=1e-9)
    # Changing the units of A rescales the ratio; shifting either price does nothing.
    assert signals.ols_hedge_ratio(pair["A"] * 10 + 3, pair["B"] - 40) == pytest.approx(10 * slope, rel=1e-8)

    window = 40
    rolling = signals.rolling_hedge_ratio(pair["A"], pair["B"], window)
    assert rolling.iloc[: window - 1].isna().all() and rolling.iloc[window - 1:].notna().all()
    for row in (window - 1, 100, 173, len(pair) - 1):
        chunk = pair.iloc[row - window + 1: row + 1]
        assert rolling.iloc[row] == pytest.approx(np.polyfit(chunk["B"], chunk["A"], 1)[0], rel=1e-6)


@pytest.mark.parametrize("seed", SEEDS)
def test_spreads_are_what_their_names_say(seed):
    rng = np.random.default_rng(seed)
    pair = data.cointegrated_pair(200, hedge_ratio=1.5, seed=seed)
    np.testing.assert_allclose(signals.make_spread(pair["A"], pair["B"], 1.5), pair["A"] - 1.5 * pair["B"])
    moving_ratio = pd.Series(rng.normal(1.5, 0.1, 200), index=pair.index)
    moving_ratio.iloc[:10] = np.nan
    moving_spread = signals.make_spread(pair["A"], pair["B"], moving_ratio)
    assert moving_spread.iloc[:10].isna().all()
    np.testing.assert_allclose(moving_spread.iloc[10:], (pair["A"] - moving_ratio * pair["B"]).iloc[10:])

    weights = {"X": 6.0, "Y": 3.0, "Z": 1.0}
    basket = data.etf_basket(200, weights, seed=seed)
    by_hand = basket["ETF"] - 6 * basket["X"] - 3 * basket["Y"] - basket["Z"]
    np.testing.assert_allclose(signals.basket_spread(basket, weights), by_hand)
    with pytest.raises(ValueError):
        signals.basket_spread(basket.drop(columns="Y"), weights)
    with pytest.raises(ValueError):
        signals.basket_spread(basket, weights, etf_column="NOT_THERE")


def test_ols_hedge_ratio_refuses_a_price_that_never_moves():
    with pytest.raises(ValueError):
        signals.ols_hedge_ratio(pd.Series([1.0, 2.0, 3.0]), pd.Series([5.0, 5.0, 5.0]))


# ---------------------------------------------------------------------------
# ou.py and the fake-data makers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("half_life", [3.0, 15.0, 60.0])
@pytest.mark.parametrize("mean", [-40.0, 0.0, 250.0])
@pytest.mark.parametrize("sigma", [0.2, 5.0])
def test_fit_ou_recovers_the_parameters_it_was_simulated_with(half_life, mean, sigma):
    persistence = 0.5 ** (1 / half_life)
    spread = ou.simulate_ou(20_000, mean=mean, persistence=persistence, sigma=sigma, seed=7)
    fit = ou.fit_ou(spread)
    equilibrium_std = sigma / math.sqrt(1 - persistence**2)
    assert fit["persistence"] == pytest.approx(persistence, abs=0.01)
    assert fit["half_life"] == pytest.approx(half_life, rel=0.2)
    assert fit["sigma"] == pytest.approx(sigma, rel=0.03)
    assert fit["equilibrium_std"] == pytest.approx(equilibrium_std, rel=0.15)
    assert fit["mean"] == pytest.approx(mean, abs=0.25 * equilibrium_std)
    assert ou.half_life(spread) == fit["half_life"]


@pytest.mark.parametrize("seed", SEEDS)
def test_fit_ou_numbers_are_consistent_with_each_other(seed):
    spread = data.ou_process(3000, half_life=5 + 4 * seed, mean=10.0, vol=1.5, seed=seed)
    fit = ou.fit_ou(spread)
    # The definitions tie the outputs together exactly.
    assert fit["persistence"] ** fit["half_life"] == pytest.approx(0.5, rel=1e-9)
    assert fit["equilibrium_std"] == pytest.approx(fit["sigma"] / math.sqrt(1 - fit["persistence"] ** 2), rel=1e-9)
    # Moving or rescaling the spread moves or rescales the fit and nothing else.
    moved = ou.fit_ou(spread * 4 - 300)
    assert moved["persistence"] == pytest.approx(fit["persistence"], rel=1e-8)
    assert moved["half_life"] == pytest.approx(fit["half_life"], rel=1e-6)
    assert moved["mean"] == pytest.approx(4 * fit["mean"] - 300, rel=1e-6)
    assert moved["sigma"] == pytest.approx(4 * fit["sigma"], rel=1e-6)
    # The fit is a regression of each value on the one before it.
    slope, intercept = np.polyfit(spread.iloc[:-1].to_numpy(), spread.iloc[1:].to_numpy(), 1)
    assert fit["persistence"] == pytest.approx(slope, rel=1e-8)
    assert fit["mean"] == pytest.approx(intercept / (1 - slope), rel=1e-6)

    z_scores = ou.ou_zscore(spread, fit)
    np.testing.assert_allclose(z_scores, (spread - fit["mean"]) / fit["equilibrium_std"])
    bands = ou.ou_bands(spread, entry_std=2.0, exit_std=0.5)
    assert bands["upper_entry"] - bands["mean"] == pytest.approx(2.0 * fit["equilibrium_std"])
    assert bands["mean"] - bands["lower_entry"] == pytest.approx(2.0 * fit["equilibrium_std"])
    assert bands["upper_exit"] - bands["mean"] == pytest.approx(0.5 * fit["equilibrium_std"])
    assert bands["lower_entry"] < bands["lower_exit"] <= bands["mean"] <= bands["upper_exit"] < bands["upper_entry"]


def test_a_series_that_does_not_mean_revert_is_reported_as_such():
    explosive = pd.Series(1.02 ** np.arange(300.0))
    fit = ou.fit_ou(explosive)
    assert fit["persistence"] >= 1 and fit["half_life"] == np.inf and fit["equilibrium_std"] == np.inf
    assert np.isnan(fit["mean"])
    with pytest.raises(ValueError):
        ou.ou_bands(explosive)
    with pytest.raises(ValueError):
        ou.ou_zscore(explosive, fit)
    # A zig-zag overshoots its mean every step: persistence below 0, half-life 0.
    zigzag = pd.Series([1.0, -1.0] * 100) + np.random.default_rng(0).normal(0, 0.01, 200)
    assert ou.fit_ou(zigzag)["half_life"] == 0.0


@pytest.mark.parametrize("seed", SEEDS)
def test_simulate_ou_is_the_same_model_as_data_ou_process(seed):
    half_life = 12.0
    from_data = data.ou_process(400, half_life=half_life, mean=3.0, vol=0.7, seed=seed)
    from_ou = ou.simulate_ou(400, mean=3.0, persistence=0.5 ** (1 / half_life), sigma=0.7, seed=seed)
    np.testing.assert_allclose(from_ou, from_data, rtol=1e-12)
    assert from_ou.iloc[0] == 3.0
    assert ou.simulate_ou(5, mean=3.0, persistence=0.9, sigma=1.0, start=40.0, seed=seed).iloc[0] == 40.0
    # Same seed, same path. Different seed, different path.
    pd.testing.assert_series_equal(from_ou, ou.simulate_ou(400, mean=3.0, persistence=0.5 ** (1 / half_life), sigma=0.7, seed=seed))
    assert not np.allclose(from_ou, ou.simulate_ou(400, mean=3.0, persistence=0.5 ** (1 / half_life), sigma=0.7, seed=seed + 1))


def test_simulate_ou_with_no_noise_decays_by_half_every_half_life():
    path = ou.simulate_ou(41, mean=10.0, persistence=0.5 ** (1 / 8), sigma=0.0, start=26.0, seed=0)
    for step, gap in ((0, 16.0), (8, 8.0), (16, 4.0), (40, 0.5)):
        assert path.iloc[step] - 10.0 == pytest.approx(gap, rel=1e-9)


@pytest.mark.parametrize("arguments", [
    {"n_steps": 0, "mean": 0.0, "persistence": 0.5, "sigma": 1.0},
    {"n_steps": 10, "mean": 0.0, "persistence": 0.5, "sigma": -1.0},
])
def test_simulate_ou_rejects_bad_arguments(arguments):
    with pytest.raises(ValueError):
        ou.simulate_ou(**arguments)


@pytest.mark.parametrize("entry,exit_level,half_lives", [(2.0, 1.0, 1.0), (2.0, 0.5, 2.0), (3.0, 0.375, 3.0)])
def test_expected_holding_time_counts_halvings(entry, exit_level, half_lives):
    assert ou.expected_holding_time(entry, exit_level, half_life=13.0) == pytest.approx(13.0 * half_lives)


@pytest.mark.parametrize("entry,exit_level,half_life", [(2.0, 0.0, 10.0), (1.0, 2.0, 10.0), (-1.0, 0.5, 10.0), (2.0, 1.0, -3.0)])
def test_expected_holding_time_rejects_levels_that_make_no_sense(entry, exit_level, half_life):
    with pytest.raises(ValueError):
        ou.expected_holding_time(entry, exit_level, half_life)


@pytest.mark.parametrize("seed", SEEDS)
def test_fake_data_has_the_structure_it_promises(seed):
    hedge_ratio, half_life = 0.7 + 0.2 * seed, 15.0
    pair = data.cointegrated_pair(6000, hedge_ratio=hedge_ratio, half_life=half_life, seed=seed)
    spread = pair["A"] - hedge_ratio * pair["B"]
    assert ou.fit_ou(spread)["half_life"] == pytest.approx(half_life, rel=0.3)
    # B on its own wanders: its fitted half-life is far longer than the spread's.
    assert ou.fit_ou(pair["B"])["half_life"] > 10 * half_life

    weights = {"X": 2.0, "Y": 5.0}
    basket = data.etf_basket(6000, weights, half_life=8.0, mispricing_vol=0.5, seed=seed)
    mispricing = basket["ETF"] - 2 * basket["X"] - 5 * basket["Y"]
    assert ou.fit_ou(mispricing)["half_life"] == pytest.approx(8.0, rel=0.3)
    assert abs(mispricing.mean()) < 0.5

    walk = data.random_walk(5000, start=50.0, vol=2.0, seed=seed)
    assert walk.iloc[0] == 50.0 and len(walk) == 5000
    assert walk.diff().std() == pytest.approx(2.0, rel=0.05)
    pd.testing.assert_series_equal(walk, data.random_walk(5000, start=50.0, vol=2.0, seed=seed))
