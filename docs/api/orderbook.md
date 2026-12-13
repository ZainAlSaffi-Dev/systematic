# `systematic.orderbook`

## Which price do I want?

An order book has many prices in it, and a strategy needs one number per timestamp. The table below lists the ways this module gets that number. In the formulas $b$ and $a$ are the best bid and the best ask and $V_b$ and $V_a$ are their volumes, while $\text{VWAP}_{bid}$ and $\text{VWAP}_{ask}$ are each side's volume-weighted average price over its levels, which is the average of that side's prices with each level weighted by its volume.

| Function | Formula | Reads | Use it when |
|---|---|---|---|
| [`mid_price`][systematic.orderbook.mid_price] | $\dfrac{b + a}{2}$ | level-1 prices | The default. Cointegration tests, z-scores and backtests all take it. |
| [`microprice`][systematic.orderbook.microprice] | $\dfrac{b\,V_a + a\,V_b}{V_b + V_a}$ | level-1 prices and volumes | You want a fair value that leans towards the side about to run out, and level 1 holds real size. |
| [`vwap_mid`][systematic.orderbook.vwap_mid] | $\dfrac{\text{VWAP}_{bid} + \text{VWAP}_{ask}}{2}$ | every level | Level 1 is small and you want a steadier price that uses the whole visible book. |
| [`weighted_vwap_mid`][systematic.orderbook.weighted_vwap_mid] | $\dfrac{\text{VWAP}_{bid}\,V_a + \text{VWAP}_{ask}\,V_b}{V_b + V_a}$ with $V_b$, $V_a$ summed over levels | every level (or the top `levels`) | You want the microprice's lean but the size sits below level 1. With `levels=1` it is the microprice. |
| [`max_volume_mid`][systematic.orderbook.max_volume_mid] | $\dfrac{b^{*} + a^{*}}{2}$, where $b^{*}$, $a^{*}$ are the prices of the largest bid level and the largest ask level | every level | Tiny orders at the top of the book keep moving the mid and you want to ignore them. |
| [`trade_vwap`][systematic.orderbook.trade_vwap] | $\dfrac{\sum p\,q}{\sum q}$ over the last `window` trades | a list of trades (price $p$, quantity $q$), not a book | You want the average price actually paid, for example to judge your own fills. |

Two more functions describe the state of the book and are not prices: [`spread`][systematic.orderbook.spread] ($a - b$, the cost of crossing) and [`book_imbalance`][systematic.orderbook.book_imbalance] ($(V_b - V_a)/(V_b + V_a)$, between $-1$ and $1$).

**Which one is best depends on the product.** On the sample data the plain mid has the smallest error as a forecast of the next mid for CROISSANTS, while for PICNIC_BASKET1 the three multi-level prices beat the mid and the level-1 microprice is the worst. [Lecture 01](../notebooks/01_data_and_orderbooks.ipynb) works every formula by hand on a 3-row book (sections 2, 4, 5 and 6b) and shows the comparison table you can run on your own data (section 6b.5).

```python
from systematic import data, orderbook

book = data.load_order_book(data.SAMPLE_DIR / "prosperity_basket_day.csv", "PICNIC_BASKET1")
fair_prices = {
    "mid": orderbook.mid_price(book),
    "microprice": orderbook.microprice(book),
    "vwap_mid": orderbook.vwap_mid(book),
    "weighted_vwap_mid": orderbook.weighted_vwap_mid(book),
    "max_volume_mid": orderbook.max_volume_mid(book),
}
```

## Every function

::: systematic.orderbook
