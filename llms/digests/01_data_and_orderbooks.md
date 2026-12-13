## 01 Data and order books
Covers: turning an order book (columns `bid_price_i, bid_volume_i, ask_price_i, ask_volume_i`, NaN = empty level) into one price per timestamp, building the `prices` table, and the PICNIC_BASKET1 premium.
Terms: level = one price on one side, level 1 = best; mid $m_t = (b_t + a_t)/2$; spread $s_t = a_t - b_t$, round trip costs $s_t$, one aggressive trade $s_t/2$; microprice $\mu_t = (b_t V^a_t + a_t V^b_t)/(V^b_t + V^a_t) = m_t + \tfrac{s_t}{2} I_t$, leans to the thin side; imbalance $I_t = (V^b_t - V^a_t)/(V^b_t + V^a_t)$ in $[-1, 1]$; VWAP mid = average of the two side VWAPs over all levels; weighted VWAP mid = microprice weighting on side VWAPs and total volumes; max-volume mid = midpoint of the largest-volume level per side; trade VWAP = money traded over units traded in the last $w$ trades; basket premium = basket mid minus $\sum_j w_j m_{j,t}$ with definition weights.
Method:
1. Load a book, drop rows with $s_t \le 0$ (crossed book = bad data).
2. Default price is the mid. Microprice or imbalance for next-tick decisions only. Multi-level prices when size sits below level 1. Grade each price per product: corr(lean, next mid change), error versus next mid.
3. `pd.DataFrame` of per-product mids gives the `prices` table.
4. Basket premium, then `adf_test` (null: unit root). p below 0.05: evidence of stationarity; otherwise no evidence it reverts.
5. Check methods on planted data, then a random walk, then real data. New layouts: `rename` columns only.
Calls:
```python
import pandas as pd
from systematic import data, orderbook, signals, stats_tests
path = data.SAMPLE_DIR / "prosperity_basket_day.csv"
products = ["PICNIC_BASKET1", "CROISSANTS", "JAMS", "DJEMBES"]
books = {product: data.load_order_book(path, product) for product in products}
book = books["CROISSANTS"]
book = book[orderbook.spread(book) > 0]
mid = orderbook.mid_price(book)
lean = orderbook.microprice(book) - mid
print(lean.corr(mid.shift(-1) - mid))  # grading only, not a signal
imbalance = orderbook.book_imbalance(book, levels=1)
depth_price = orderbook.weighted_vwap_mid(book, levels=None)
prices = pd.DataFrame({product: orderbook.mid_price(books[product]) for product in products})
premium = signals.basket_spread(prices, {"CROISSANTS": 6, "JAMS": 3, "DJEMBES": 1}, etf_column="PICNIC_BASKET1")
print(stats_tests.adf_test(premium)["p_value"])
```
Breaks when: fills assumed at the mid; microprice or imbalance used as a slow signal; full-sample mean used as fair level (look-ahead); regression weights in place of basket weights; basket trade's four spreads ignored (11 price units of half spreads to open); Prosperity days mixed without a combined index (timestamps restart at 0).
On the sample data: CROISSANTS 2,000 snapshots, second level in 20.3% (bid) and 23.55% (ask), spread 1 in 1,555 and 2 in 445. Microprice lean corr with next mid change 0.3144, imbalance 0.3142; as a forecast the mid has the smallest error (0.148). PICNIC_BASKET1: level-1 microprice worst (corr 0.074), multi-level prices beat the mid (error about 3.00 versus 3.112). Premium mean $-54.97$, range $-131$ to $61$, crosses its mean 31 times, ADF p-value 0.719: not shown to be stationary.
