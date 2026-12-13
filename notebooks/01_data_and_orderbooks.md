# 01 · Data and order books

Every strategy in this library starts from one table: one row per timestamp, one column per asset, one price in each cell. This lecture builds that table from raw exchange data. The raw data is an **order book**, and there are at least six reasonable ways to turn an order book into one price (mid, microprice, VWAP mid, weighted VWAP mid, max-volume mid, trade VWAP) plus two numbers that describe its state (spread, imbalance). Each one gets its own section with its formula, a hand calculation on a small book, and the library function. The last section builds the first stat-arb quantity in the course, the **basket premium**, and shows honestly that on our sample it does not pass a stationarity test.

## What you'll be able to do after this lecture

- Read an order-book snapshot: say what a bid, an ask, a level and a volume are, and what you pay to buy or sell right now.
- Compute the mid price, spread, microprice, VWAP mid and book imbalance of a 2-level book by hand, and check your numbers against `systematic.orderbook`.
- Derive the microprice weighting and explain why it leans towards the side with less volume.
- Compute the weighted VWAP mid, the max-volume mid and a trade VWAP by hand, and measure on real books which price forecasts the next mid best.
- Turn several order books into the `prices` table (one column per asset) that the rest of the library takes.
- Compute the PICNIC_BASKET1 premium, and say what its ADF p-value of about 0.72 does and doesn't tell you.

## What you need first

Lecture 00 (Python and numpy) and lecture 00b (pandas: Series, DataFrame, `.iloc`, `.shift`, `.describe`, index alignment). No finance background.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from systematic import data, orderbook, signals, stats_tests

%matplotlib inline
```

---
# Section 1 · What a limit order book is

**The problem.** You want to trade CROISSANTS. There is no single "price of a croissant" on an exchange. There are people offering to buy at some prices and people offering to sell at other prices, and the price you get depends on whether you buy or sell and on how much. Before any signal or backtest, you need to know what those offers are and which number you're going to call "the price". If you pick the wrong one, your backtest fills you at prices nobody was offering.

**Prerequisites:** none beyond lecture 00b.

## 1.1 Orders, one idea at a time

1. A **limit order** is an instruction to the exchange: "buy (or sell) up to $V$ units, at price $P$ or better". It waits on the exchange until someone trades against it or its owner cancels it.
2. A limit order to buy is a **bid**. A limit order to sell is an **ask** (also called an offer).
3. The **order book** is the list of all limit orders currently waiting. Orders at the same price are added up, so the book shows one total **volume** (number of units) per price.
4. Each distinct price on one side is a **level**. Level 1 is the best price on that side: the **highest** bid (the most anyone will pay) and the **lowest** ask (the least anyone will accept). Level 2 is the next best, and so on.
5. A **market order** (or any order priced to cross the book) trades immediately against the waiting orders. A market buy fills at the best ask; if it is bigger than the level-1 ask volume, the rest fills at level 2, at a worse price. A market sell fills at the best bid.

So "the price" splits in two: if you buy right now you pay the **best ask** $a$; if you sell right now you get the **best bid** $b$. In a normal book $b < a$, because if a bid were at or above an ask they would already have traded with each other.

## 1.2 The notation for the rest of the lecture

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $b_t^{(i)}$ | bid price at level $i$ | the $i$-th best price someone will buy at, at time $t$; column `bid_price_i` | 4,321 for CROISSANTS at level 1 |
| $a_t^{(i)}$ | ask price at level $i$ | the $i$-th best price someone will sell at; column `ask_price_i` | 4,322 at level 1 |
| $V_t^{b,(i)}$ | bid volume at level $i$ | units waiting to buy at $b_t^{(i)}$; column `bid_volume_i` | 50 to 150 at level 1 |
| $V_t^{a,(i)}$ | ask volume at level $i$ | units waiting to sell at $a_t^{(i)}$; column `ask_volume_i` | 50 to 150 at level 1 |
| $b_t, a_t, V_t^b, V_t^a$ | level-1 shorthand | the same quantities at level 1, superscript dropped | as above |
| $t$ | time | the row's timestamp; Prosperity snapshots are 100 apart | 0, 100, ..., 199,900 |

Bids are sorted downwards ($b^{(1)} > b^{(2)} > \dots$) and asks upwards ($a^{(1)} < a^{(2)} < \dots$), so level 1 is always the level closest to the other side.

## 1.3 A 2-level book we can compute by hand

Here is one snapshot with 2 levels on each side:

| Level | Bid price | Bid volume | Ask price | Ask volume |
|---|---|---|---|---|
| 1 | 99 | 30 | 101 | 10 |
| 2 | 98 | 20 | 102 | 40 |

Read it: 30 units are wanted at 99 and 20 more at 98; 10 units are offered at 101 and 40 more at 102. If you market-buy 25 units, you take the 10 at 101 and 15 of the 40 at 102, paying $10 \times 101 + 15 \times 102 = 2{,}540$, an average of $101.6$ per unit.

The library stores a book as a DataFrame with one row per snapshot and columns `bid_price_1, bid_volume_1, ask_price_1, ask_volume_1, bid_price_2, ...`. Below is that snapshot as the row at $t = 0$, plus two more snapshots we'll use throughout. At $t = 200$ nobody is offering at a second ask level, so those cells are NaN.

```python
toy_book = pd.DataFrame(
    {
        "bid_price_1": [99.0, 99.0, 100.0],
        "bid_volume_1": [30.0, 10.0, 25.0],
        "ask_price_1": [101.0, 101.0, 101.0],
        "ask_volume_1": [10.0, 30.0, 25.0],
        "bid_price_2": [98.0, 98.0, 99.0],
        "bid_volume_2": [20.0, 40.0, 15.0],
        "ask_price_2": [102.0, 102.0, np.nan],   # nobody offering a second ask level at t = 200
        "ask_volume_2": [40.0, 20.0, np.nan],
    },
    index=pd.Index([0, 100, 200], name="timestamp"),
)
toy_book
```

The three snapshots, written out:

| $t$ | $b^{(1)}$ | $V^{b,(1)}$ | $a^{(1)}$ | $V^{a,(1)}$ | $b^{(2)}$ | $V^{b,(2)}$ | $a^{(2)}$ | $V^{a,(2)}$ |
|---|---|---|---|---|---|---|---|---|
| 0 | 99 | 30 | 101 | 10 | 98 | 20 | 102 | 40 |
| 100 | 99 | 10 | 101 | 30 | 98 | 40 | 102 | 20 |
| 200 | 100 | 25 | 101 | 25 | 99 | 15 | (empty) | (empty) |

Snapshot 0 has a thick bid and a thin ask at level 1; snapshot 100 is the mirror image; snapshot 200 has a tighter book with equal level-1 volumes. Every quantity in this lecture gets computed on these 3 rows by hand first.

## 1.4 The real book

`data.load_order_book(path, product)` reads the Prosperity file and returns exactly this shape for one product (lecture 00b, section 1.3, takes its 4 lines apart). The sample has 2,000 snapshots per product and up to 3 levels per side.

```python
path = data.SAMPLE_DIR / "prosperity_basket_day.csv"
book = data.load_order_book(path, "CROISSANTS")
print("shape:", book.shape)
print("fraction of snapshots where each level exists:")
display(book[["bid_price_1", "bid_price_2", "bid_price_3", "ask_price_1", "ask_price_2", "ask_price_3"]].notna().mean().to_frame("value"))
book.head(3)
```

**Read the output.** The book has 2,000 rows and 12 columns (price and volume for 3 levels on 2 sides), and level 1 exists in every snapshot. A second bid level exists in 20.3% of snapshots and a second ask level in 23.55%; level 3 never appears for CROISSANTS. The NaNs are not errors: they mean nobody was waiting at a second or third price. Every function below has to cope with them.

### Check your understanding (section 1)

1. In the $t = 0$ toy snapshot, what do you receive if you market-sell 35 units?
2. Why can the best bid never be above the best ask for long?
3. What does a NaN in `ask_price_2` mean?

---
# Section 2 · Mid price

**The problem.** Signals, cointegration tests and backtests all need **one** number per timestamp. You can't use the bid (it's what sellers get) or the ask (what buyers pay) alone, because a strategy that alternates buying and selling would see the price jump by the spread on every switch even if nothing changed.

**Prerequisites:** section 1.

## 2.1 The formula

The **mid price** is the midpoint of the best bid and best ask:

$$
m_t = \frac{b_t + a_t}{2}
$$

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $m_t$ | mid price | the average of the level-1 prices, `orderbook.mid_price(book)` | 4,316.5 to 4,328.5 for CROISSANTS |
| $b_t$ | best bid | `bid_price_1` | 4,321 at $t = 0$ |
| $a_t$ | best ask | `ask_price_1` | 4,322 at $t = 0$ |

The midpoint is used rather than some other point between $b_t$ and $a_t$ because it treats buyers and sellers symmetrically, so it doesn't change when you switch from buying to selling. It uses no volumes, though, and that is its weakness (section 4). Because CROISSANTS prices are whole numbers, $m_t$ is always a whole number or a half: 4,321.5 at $t = 0$.

## 2.2 By hand on the toy book

- $t = 0$: $m_0 = (99 + 101)/2 = 100$.
- $t = 100$: $m_{100} = (99 + 101)/2 = 100$.
- $t = 200$: $m_{200} = (100 + 101)/2 = 100.5$.

Snapshots 0 and 100 have the same mid even though their volumes are mirror images. Keep that in mind for section 4.

```python
# By hand: the two level-1 price columns, added and halved.
mid_by_hand = (toy_book["bid_price_1"] + toy_book["ask_price_1"]) / 2
display(pd.DataFrame({"by hand": mid_by_hand, "orderbook.mid_price": orderbook.mid_price(toy_book)}))
```

The library body is one line, `return (best_bid(book) + best_ask(book)) / 2`, where `best_bid(book)` is `book["bid_price_1"]` and `best_ask(book)` is `book["ask_price_1"]`. Both are Series on the book's index, so the result is a Series on the same timestamps.

**When it breaks.** If one side of the book is empty at some timestamp, that side's level-1 price is NaN and so is the mid. The `mid_price` docstring suggests `mid_price(book).ffill()` for those rows (lecture 00b, section 3.2). On our sample no snapshot has an empty side, so there are no NaN mids.

### Check your understanding (section 2)

1. The best bid is 4,320 and the best ask is 4,323. What is the mid?
2. Why is the mid of an integer-priced book always a whole number or a half?

---
# Section 3 · Spread

**The problem.** A strategy that predicts a 0.5-unit move and trades by crossing the book can lose money on every trade: buying at the ask and later selling at the bid costs the gap between them. That gap is the **bid-ask spread**, and every signal has to beat it.

**Prerequisites:** section 2.

## 3.1 The formula

$$
s_t = a_t - b_t
$$

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $s_t$ | spread | best ask minus best bid, `orderbook.spread(book)` | 1 or 2 for CROISSANTS; median 9 for PICNIC_BASKET1 |

The spread is tied to the mid by $a_t = m_t + s_t/2$ and $b_t = m_t - s_t/2$ (add or subtract $s_t/2$ from the midpoint). So buying at the ask costs $s_t/2$ more than the mid, and selling at the bid gets $s_t/2$ less. A **round trip** (buy, then sell back straight away) loses exactly $s_t$ per unit; one side of it, the **half spread** $s_t/2$, is the cost of a single aggressive trade measured from the mid. This is why lecture 06 charges costs on every trade: a backtest that fills at $m_t$ ignores $s_t/2$ per unit traded.

## 3.2 By hand on the toy book

$s_0 = 101 - 99 = 2$, $s_{100} = 2$, $s_{200} = 101 - 100 = 1$. Check with the relation: at $t = 0$, $m_0 + s_0/2 = 100 + 1 = 101 = a_0$.

```python
display(pd.DataFrame({"spread": orderbook.spread(toy_book), "mid + spread/2": orderbook.mid_price(toy_book) + orderbook.spread(toy_book) / 2, "best ask": orderbook.best_ask(toy_book)}))

products = ["PICNIC_BASKET1", "PICNIC_BASKET2", "CROISSANTS", "JAMS", "DJEMBES"]
books = {product: data.load_order_book(path, product) for product in products}
print("\nCROISSANTS spread, how often each value occurs:")
display(orderbook.spread(book).value_counts().to_frame())
print("\nmedian spread per product:")
display(pd.Series({product: orderbook.spread(books[product]).median() for product in products}).to_frame("value"))
```

**Read the output.** CROISSANTS has a spread of 1 in 1,555 snapshots and 2 in 445, never 0 or negative. Measured from the mid, one aggressive CROISSANTS trade costs 0.5 or 1 unit of price, which is about 0.01% to 0.02% of a 4,322 price. The median spread is 9 for PICNIC_BASKET1, 5 for PICNIC_BASKET2, 2 for JAMS and 1 for CROISSANTS and DJEMBES. A basket trade buys or sells the basket and its components, so it pays all of those half spreads.

**When it breaks.** A spread of 0 or below is a **crossed book**: a bid at or above an ask, which the exchange would have matched. It means a bad snapshot (stale data on one side, or two feeds stitched together badly); drop those rows.

### Check your understanding (section 3)

1. The mid is 4,322 and the spread is 2. What do you pay per unit to market-buy 1 unit (assuming level-1 volume is enough)?
2. You buy 10 units at the ask and immediately sell them at the bid when the spread is 1. What is your PnL?

---
# Section 4 · Microprice

**The problem.** At $t = 0$ and $t = 100$ the toy book has the same mid, 100. But at $t = 0$ there are 30 units bid and only 10 offered, and at $t = 100$ it's the other way round. At $t = 0$ it takes only 10 units of market buying to clear the best ask, after which the best ask is 102 and the mid moves up to 100.5; clearing the bid takes 30 units of selling. So the next mid move is more likely to be up at $t = 0$, and the mid ignores that. The **microprice** is a price that uses the level-1 volumes to lean towards where the mid is likely to move next.

**Prerequisites:** sections 2 and 3; weighted averages from lecture 00b, section 5.1.

## 4.1 Build-up, one step at a time

**Step 1, a weighted average of the two prices.** Any price between $b_t$ and $a_t$ can be written as a weighted average

$$
P_t = (1 - \lambda_t)\, b_t + \lambda_t\, a_t, \qquad 0 \le \lambda_t \le 1
$$

where $\lambda_t$ is the weight on the ask. $\lambda_t = 1/2$ gives the mid; $\lambda_t = 1$ gives the ask; $\lambda_t = 0$ the bid. The mid's limitation is that $\lambda_t$ is fixed at $1/2$ whatever the volumes are.

**Step 2, what $\lambda_t$ should mean.** Suppose the next change in the book is one side's level 1 being used up. If the ask goes first, the mid moves up; if the bid goes first, it moves down. If we set $\lambda_t$ equal to the probability that the next move is **up**, then $P_t$ is the expected price after that next move (the probability of up times the up price plus the probability of down times the down price, with $a_t$ and $b_t$ standing in for those prices).

**Step 3, a model for that probability.** The ask is used up first when buyers trade through the $V_t^a$ units at the ask before sellers trade through the $V_t^b$ units at the bid. The less volume is on a side, the sooner it's gone. The simplest model that has that property, gives probability $1/2$ when the volumes are equal, and stays between 0 and 1, is

$$
\lambda_t = \Pr(\text{next move up}) = \frac{V_t^b}{V_t^b + V_t^a}
$$

The probability of up grows with the **bid** volume: a big bid and a small ask means the ask is the thin side and will be eaten first. This is a modelling assumption, not a law; section 4.4 checks it against the data.

**Step 4, substitute.** Put that $\lambda_t$ into step 1, and $1 - \lambda_t = V_t^a / (V_t^b + V_t^a)$:

$$
\mu_t = \frac{V_t^a}{V_t^b + V_t^a}\, b_t + \frac{V_t^b}{V_t^b + V_t^a}\, a_t = \frac{b_t V_t^a + a_t V_t^b}{V_t^b + V_t^a}
$$

(the second form puts both terms over the common denominator $V_t^b + V_t^a$). This is the formula in `orderbook.microprice`. Each **price is weighted by the volume on the other side**, which is what makes it lean towards the thin side: a big $V_t^b$ multiplies $a_t$, pulling $\mu_t$ up towards the ask.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $\mu_t$ | microprice | the volume-weighted price above, `orderbook.microprice(book)` | within half a spread of $m_t$; 4,321.5 at $t = 0$ for CROISSANTS |
| $\lambda_t$ | weight on the ask | modelled probability that the next mid move is up | 0.25 to 0.75 in the toy book |
| $V_t^b, V_t^a$ | level-1 volumes | units at the best bid and best ask | 30 and 10 at toy $t = 0$ |
| $b_t, a_t$ | level-1 prices | best bid and best ask | 99 and 101 at toy $t = 0$ |

## 4.2 The same formula as mid plus a correction

Write $b_t = m_t - s_t/2$ and $a_t = m_t + s_t/2$ (section 3) and substitute into $\mu_t$:

$$
\begin{aligned}
\mu_t &= \frac{(m_t - s_t/2)\, V_t^a + (m_t + s_t/2)\, V_t^b}{V_t^b + V_t^a} && \text{substitute } b_t \text{ and } a_t \\
&= \frac{m_t (V_t^b + V_t^a) + \tfrac{s_t}{2} (V_t^b - V_t^a)}{V_t^b + V_t^a} && \text{collect the } m_t \text{ terms and the } s_t/2 \text{ terms} \\
&= m_t + \frac{s_t}{2} \cdot \frac{V_t^b - V_t^a}{V_t^b + V_t^a} && \text{split the fraction; the first part cancels to } m_t
\end{aligned}
$$

The last fraction is the **book imbalance** $I_t$ of section 6, a number between $-1$ and $1$. So $\mu_t = m_t + \tfrac{s_t}{2} I_t$: the microprice is the mid, pushed towards the ask by up to half a spread when the bid is heavier, and towards the bid when the ask is heavier. It can never leave the interval $[b_t, a_t]$, because $|I_t| \le 1$.

**Compared with the mid:** both are weighted averages of $b_t$ and $a_t$ and both lie between them. The mid fixes the weight at $1/2$; the microprice sets it from the volumes, so it changes when only the volumes change and the prices don't.

## 4.3 By hand on the toy book

- $t = 0$: $\mu_0 = (99 \times 10 + 101 \times 30)/(30 + 10) = (990 + 3{,}030)/40 = 100.5$. Check with the second form: $I_0 = (30 - 10)/40 = 0.5$, so $100 + \tfrac{2}{2} \times 0.5 = 100.5$. The ask is thin, so $\mu$ leans up.
- $t = 100$: $\mu_{100} = (99 \times 30 + 101 \times 10)/40 = (2{,}970 + 1{,}010)/40 = 99.5$. The bid is thin, so $\mu$ leans down.
- $t = 200$: equal volumes, $\mu_{200} = (100 \times 25 + 101 \times 25)/50 = 100.5$, the mid.

```python
bid_price, ask_price = toy_book["bid_price_1"], toy_book["ask_price_1"]
bid_volume, ask_volume = toy_book["bid_volume_1"], toy_book["ask_volume_1"]
microprice_by_hand = (bid_price * ask_volume + ask_price * bid_volume) / (bid_volume + ask_volume)
mid = orderbook.mid_price(toy_book)
imbalance_level_1 = (bid_volume - ask_volume) / (bid_volume + ask_volume)
display(pd.DataFrame({
    "by hand": microprice_by_hand,
    "orderbook.microprice": orderbook.microprice(toy_book),
    "mid + spread/2 * imbalance": mid + orderbook.spread(toy_book) / 2 * imbalance_level_1,
}))
```

All three columns agree: 100.5, 99.5, 100.5. The library body is the formula word for word:

```python
bid_price, ask_price = book["bid_price_1"], book["ask_price_1"]
bid_volume, ask_volume = book["bid_volume_1"], book["ask_volume_1"]
return (bid_price * ask_volume + ask_price * bid_volume) / (bid_volume + ask_volume)
```

Each line is element-wise Series arithmetic (lecture 00b, section 1.1), so it computes $\mu_t$ for all 2,000 timestamps at once.

## 4.4 Does it lean the right way on real data?

The claim behind step 3 is testable: when $\mu_t > m_t$ the next mid change should tend to be positive. We measure that with the correlation (lecture 00b, section 5.4) between $\mu_t - m_t$ and the next mid change $m_{t+1} - m_t$. Using $m_{t+1}$ here is `shift(-1)`, which is look-ahead in a signal; it is allowed in this cell because $m_{t+1} - m_t$ is the **answer** we grade the microprice against, never an input to a trade.

```python
croissant_mid = orderbook.mid_price(book)
croissant_micro = orderbook.microprice(book)
lean = croissant_micro - croissant_mid                  # mu_t - m_t, in price units
next_mid_change = croissant_mid.shift(-1) - croissant_mid   # the ANSWER we grade against (future, so never a signal)
print("microprice minus mid:")
display(lean.describe().round(4).to_frame("value"))
print("fraction of snapshots where the microprice equals the mid:", round((lean == 0).mean(), 4))
print("corr(microprice - mid, next mid change):", round(lean.corr(next_mid_change), 4))
print("mean next mid change when lean > 0:", round(next_mid_change[lean > 0].mean(), 4),
      "| when lean < 0:", round(next_mid_change[lean < 0].mean(), 4))
```

**Read the output.** On CROISSANTS the microprice differs from the mid by at most about 0.45 either way (half a spread of 1 or 2, times an imbalance below 1), and it equals the mid in 54% of snapshots, the ones where the level-1 volumes are equal. The correlation between the lean and the next mid change is 0.31: positive, as the derivation predicts. After a positive lean the next mid change averages $+0.134$, and after a negative lean it averages $-0.1415$. So on this sample the microprice carries information about the next tick that the mid doesn't.

That makes the microprice a better **fair value** for short-horizon decisions (market making, deciding whether to cross the spread now). For slow signals (cointegration, z-scores over 50 ticks) the difference is at most half a tick and the mid is the standard choice.

**When it breaks.** (1) The probability model in step 3 is an assumption: hidden orders, or a large trader who refills the thin side, break it. (2) If both level-1 volumes are 0 (or NaN) the denominator is 0 and the result is NaN or $\pm\infty$. (3) It only uses level 1; a thin level 1 in front of a huge level 2 is not really thin.

### Check your understanding (section 4)

1. Best bid 50 with volume 5, best ask 52 with volume 15. Compute the microprice both ways (the volume formula and $m_t + \tfrac{s_t}{2} I_t$).
2. Why is the bid price multiplied by the **ask** volume and not by the bid volume?
3. Can the microprice be above the best ask? Use the second form to explain.

---
# Section 5 · VWAP mid

**The problem.** Level 1 can be tiny. In the toy book at $t = 0$, only 10 units are offered at 101 and 40 more sit at 102; the mid and the microprice use the 10 and ignore the 40. If you need to trade more than level 1 holds, or want a price that one small order can't move, you need a price that uses **every visible level**. In Prosperity the basket strategy valued each component this way.

**Prerequisites:** sections 1 and 2; weighted averages.

## 5.1 The formula, built from one side

**Step 1, one side.** The **volume-weighted average price** (VWAP) of the bid side averages all bid prices, each weighted by its volume:

$$
\text{VWAP}^b_t = \frac{\sum_{i=1}^{L} b_t^{(i)} \, V_t^{b,(i)}}{\sum_{i=1}^{L} V_t^{b,(i)}}
$$

Read it as "total value of all bids divided by total units bid". It is the average price per unit you'd get if you sold into every visible bid. $\text{VWAP}^a_t$ is the same with ask prices and volumes, the average price per unit if you bought every visible ask.

**Step 2, both sides.** Average the two, as the mid averages $b_t$ and $a_t$:

$$
v_t = \frac{\text{VWAP}^b_t + \text{VWAP}^a_t}{2}
$$

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $L$ | number of levels | how many levels the book has columns for | 2 in the toy book, 3 in the Prosperity file |
| $i$ | level index | 1 is the best level, $L$ the deepest | 1, 2 |
| $\text{VWAP}^b_t$ | bid VWAP | average price per unit over all bid levels | 98.6 at toy $t = 0$ |
| $\text{VWAP}^a_t$ | ask VWAP | average price per unit over all ask levels | 101.8 at toy $t = 0$ |
| $v_t$ | VWAP mid | midpoint of the two side VWAPs, `orderbook.vwap_mid(book)` | 100.2 at toy $t = 0$ |

**Empty levels.** When level $i$ is empty its price and volume are NaN. The library sets the volume of an empty level to 0, so it adds nothing to either sum; that is the same as summing over the levels that exist.

**Compared with the microprice:** both weight prices by volume and both differ from the mid when the book is lopsided. The microprice weights each side's **best** price by the **other** side's level-1 volume, to estimate where the next move goes. The VWAP mid weights each price by **its own** volume across **all** levels, to describe where the bulk of the visible liquidity sits. On the toy book they point the same way for different reasons: at $t = 0$ the microprice is above the mid because the level-1 ask is thin, and the VWAP mid is above it because the deep 40-unit ask at 102 pulls the ask VWAP outwards more than the 20-unit bid at 98 pulls the bid VWAP. They can disagree: a thin level-1 ask in front of a huge level-2 ask pushes the microprice up and the VWAP mid up even more, while a thin level-1 ask in front of a huge level-2 bid pushes the microprice up and the VWAP mid down.

## 5.2 By hand on the toy book

- $t = 0$: $\text{VWAP}^b = (99 \times 30 + 98 \times 20)/50 = (2{,}970 + 1{,}960)/50 = 98.6$. $\text{VWAP}^a = (101 \times 10 + 102 \times 40)/50 = (1{,}010 + 4{,}080)/50 = 101.8$. $v_0 = (98.6 + 101.8)/2 = 100.2$.
- $t = 100$: $\text{VWAP}^b = (99 \times 10 + 98 \times 40)/50 = 98.2$. $\text{VWAP}^a = (101 \times 30 + 102 \times 20)/50 = 101.4$. $v_{100} = 99.8$.
- $t = 200$: $\text{VWAP}^b = (100 \times 25 + 99 \times 15)/40 = 3{,}985/40 = 99.625$. The ask has only level 1, so $\text{VWAP}^a = 101$. $v_{200} = (99.625 + 101)/2 = 100.3125$.

```python
side_vwap = {}
for side in ("bid", "ask"):
    # Sum over levels 1 and 2 of price * volume, and of volume. fillna(0) makes an empty level add nothing.
    value_sum = sum(toy_book[f"{side}_price_{level}"].fillna(0) * toy_book[f"{side}_volume_{level}"].fillna(0) for level in (1, 2))
    volume_sum = sum(toy_book[f"{side}_volume_{level}"].fillna(0) for level in (1, 2))
    side_vwap[side] = value_sum / volume_sum
display(pd.DataFrame({
    "bid VWAP": side_vwap["bid"],
    "ask VWAP": side_vwap["ask"],
    "by hand": (side_vwap["bid"] + side_vwap["ask"]) / 2,
    "orderbook.vwap_mid": orderbook.vwap_mid(toy_book),
}))
```

The library does the same sums on 2D numpy arrays (one row per timestamp, one column per level), which is why it leaves pandas with `.to_numpy()` (lecture 00b, section 1.5):

```python
volumes = np.where(np.isnan(prices), 0.0, np.nan_to_num(volumes))
prices = np.nan_to_num(prices)
total_volume = volumes.sum(axis=1)
vwap = (prices * volumes).sum(axis=1) / np.where(total_volume > 0, total_volume, np.nan)
```

Line 1: wherever a level's price is NaN its volume becomes 0, and any remaining NaN volume becomes 0. Line 2: NaN prices become 0 (they're multiplied by 0 volume anyway; this avoids NaN poisoning the sum). Line 3: total volume per timestamp, summing across levels (`axis=1`). Line 4: value over volume; where a whole side is empty the denominator becomes NaN, so the result is NaN instead of a division by zero. The function then averages the two sides and wraps the result in a Series on `book.index`.

**When it breaks.** Deep levels in some markets are full of orders that get cancelled before anyone reaches them, so the VWAP mid can be pulled by volume that isn't really available. And if the book shows a different number of levels at different times, $v_t$ jumps when a level appears or disappears even though nothing traded.

### Check your understanding (section 5)

1. Compute the VWAP mid of: bids 10 at 50 and 30 at 49; asks 20 at 51 and 20 at 52.
2. Why does an empty level get volume 0 and not be filled with the previous snapshot's volume?

---
# Section 6 · Book imbalance

**The problem.** Section 4 showed that the lopsidedness of level 1 predicted the next mid move with correlation 0.31. For an ML model (lecture 08a) or a market maker you want that lopsidedness as a feature on its own, on a fixed scale that means the same thing for every product.

**Prerequisites:** section 4.

## 6.1 The formula

$$
I_t = \frac{V_t^b - V_t^a}{V_t^b + V_t^a}, \qquad -1 \le I_t \le 1
$$

with the volumes summed over the top $k$ levels (`levels=k` in `orderbook.book_imbalance`, default 1).

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $I_t$ | book imbalance | volume difference as a fraction of total volume, `orderbook.book_imbalance(book)` | between $-0.64$ and $0.91$ for CROISSANTS, 0 in most snapshots |
| $V_t^b, V_t^a$ | bid and ask volume | summed over the top $k$ levels; empty levels count as 0 | 50 to 150 at level 1 |
| $k$ | levels used | how deep into the book the volumes are summed | 1 by default |

The difference is divided by the total because the raw difference $V_t^b - V_t^a$ is in units, so 20 units of difference means a lot on a book with 30 units and nothing on a book with 3,000. Dividing by $V_t^b + V_t^a$ makes it unitless and pins it to $[-1, 1]$: $+1$ means all volume is on the bid, $-1$ all on the ask, 0 balanced.

**Compared with the microprice:** section 4.2 showed $\mu_t = m_t + \tfrac{s_t}{2} I_t$, so at level 1 the two carry the same information. The imbalance leaves out the price scale ($s_t/2$), which makes it comparable across products with different spreads; the microprice turns it into a price you can compare with a quote.

## 6.2 By hand on the toy book

Level 1 only: $I_0 = (30 - 10)/40 = 0.5$, $I_{100} = (10 - 30)/40 = -0.5$, $I_{200} = 0$.

Two levels: $t = 0$ has bid volume $30 + 20 = 50$ and ask volume $10 + 40 = 50$, so $I_0 = 0$. $t = 100$: $10 + 40 = 50$ against $30 + 20 = 50$, also 0. $t = 200$: $25 + 15 = 40$ against $25 + 0 = 25$, so $I_{200} = 15/65 = 0.2308$. The depth you include changes the answer completely: at $t = 0$ level 1 says "heavy bid", two levels say "balanced".

```python
display(pd.DataFrame({
    "levels=1": orderbook.book_imbalance(toy_book, levels=1),
    "levels=2": orderbook.book_imbalance(toy_book, levels=2).round(4),
}))
croissant_imbalance = orderbook.book_imbalance(book)
print("\nCROISSANTS level-1 imbalance:")
display(croissant_imbalance.describe().round(4).to_frame())
print("corr(imbalance, next mid change):", round(croissant_imbalance.corr(next_mid_change), 4))
```

**Read the output.** The toy numbers match: 0.5, $-0.5$, 0 at level 1 and 0, 0, 0.2308 with two levels. On CROISSANTS the level-1 imbalance runs from $-0.64$ to $0.91$ with median 0 (most snapshots have equal volumes at level 1). Its correlation with the next mid change is 0.31, almost exactly the microprice's, as the identity $\mu_t - m_t = \tfrac{s_t}{2} I_t$ predicts: the two differ only through $s_t$, which is 1 in 78% of snapshots.

The library body adds up the top $k$ levels with `.fillna(0)` (an empty level has 0 volume), then returns `(bid_volume - ask_volume) / total_volume.where(total_volume > 0)`. The `.where` turns a total of 0 into NaN, so an empty book gives NaN instead of a division by zero (lecture 00b, section 2.4).

**When it breaks.** Imbalance is a short-horizon feature: it says something about the next tick or two. Over 50 ticks the book has been refilled many times and the information is gone. And on products where level-1 volumes are almost always equal (as here, median 0), it is 0 most of the time and only informative in the remaining snapshots.

### Check your understanding (section 6)

1. Bid volume 5, ask volume 15. What is $I_t$, and which way does it predict the mid will move?
2. Why is $I_t$ easier to compare between CROISSANTS and PICNIC_BASKET1 than $\mu_t - m_t$?

---
# Section 6b · Three more prices: weighted VWAP mid, max-volume mid, trade VWAP

**The problem.** Sections 2, 4 and 5 gave three prices, and each one leaves something out.

- The microprice leans towards the thin side, but it reads only level 1.
- The VWAP mid reads every level, but it always weights the two sides one half each, so it does not lean.
- The mid, the microprice and the VWAP mid all change when a small order appears at the top of the book.
- None of them uses a trade that actually happened.

This section adds one price for each gap, then puts every price side by side on the toy book and on two real books.

**Prerequisites:** sections 2, 4 and 5; lecture 00b, section 4 (rolling windows) for the trade VWAP.

## 6b.1 Weighted VWAP mid

**Step 1, total volume per side.** Add up the volume over all $L$ levels of one side:

$$
V^{B}_t = \sum_{i=1}^{L} V_t^{b,(i)}, \qquad V^{A}_t = \sum_{i=1}^{L} V_t^{a,(i)}
$$

**Step 2, the microprice formula on whole sides.** Take the microprice of section 4. Replace the best bid and best ask by the side VWAPs of section 5, and the level-1 volumes by the totals of step 1:

$$
\tilde{v}_t = \frac{\text{VWAP}^b_t \, V^{A}_t + \text{VWAP}^a_t \, V^{B}_t}{V^{B}_t + V^{A}_t}
$$

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $V^{B}_t$, $V^{A}_t$ | total bid and ask volume | units waiting on each side, summed over the levels used | 50 and 50 at toy $t = 0$ |
| $\text{VWAP}^b_t$, $\text{VWAP}^a_t$ | side VWAPs | section 5.1 | 98.6 and 101.8 at toy $t = 0$ |
| $\tilde{v}_t$ | weighted VWAP mid | `orderbook.weighted_vwap_mid(book)` | 100.2 at toy $t = 0$ |
| $L$ | levels used | `levels=` in the function; `None` means every level | 2 in the toy book |

Each side's VWAP is multiplied by the **other** side's volume for the reason given in section 4.1. A large total bid volume means buyers are less likely to run out than sellers, so the next move is more likely up, and the weight $V^{B}_t$ goes on the ask-side price.

Two special cases tie it to what you already know. With $L = 1$ each side VWAP is the level-1 price and each total is the level-1 volume, so $\tilde{v}_t = \mu_t$ exactly. When the two totals are equal the weights are one half each, so $\tilde{v}_t = v_t$. Other names for the same quantity: multi-level microprice, depth-weighted mid.

**By hand on the toy book** (side VWAPs from section 5.2):

- $t = 0$: $V^{B} = 30 + 20 = 50$, $V^{A} = 10 + 40 = 50$. $\tilde{v}_0 = (98.6 \times 50 + 101.8 \times 50)/100 = 100.2$, equal to $v_0$ because the totals are equal.
- $t = 100$: totals are 50 and 50 again, so $\tilde{v}_{100} = v_{100} = 99.8$.
- $t = 200$: $V^{B} = 25 + 15 = 40$, $V^{A} = 25$. $\tilde{v}_{200} = (99.625 \times 25 + 101 \times 40)/65 = (2{,}490.625 + 4{,}040)/65 = 100.4712$. The VWAP mid was 100.3125: the bid side holds more volume, so the weighted version sits closer to the ask.

**Compared with the microprice and the VWAP mid:** it has the microprice's weighting (each side by the other side's volume) and the VWAP mid's inputs (every level). The microprice can lean but ignores depth; the VWAP mid sees depth but cannot lean; this one does both, and it inherits the VWAP mid's weakness that deep volume may be cancelled before anyone trades with it.

## 6b.2 Max-volume mid

Look at one snapshot of the real PICNIC_BASKET1 book, at timestamp 30,000: 1 unit is bid at 59,211 and 17 units each at 59,210 and 59,209; 1 unit is offered at 59,220 and 17 each at 59,221 and 59,222. The mid is set by two 1-unit orders. In this sample the level-1 volume of the basket is 2 units or fewer, on at least one side, in 65% of snapshots.

The **max-volume mid** ignores the small orders. On each side it finds the level with the largest volume, and it takes the midpoint of those two prices:

$$
i^{b}_t = \underset{i}{\arg\max}\; V_t^{b,(i)}, \qquad i^{a}_t = \underset{i}{\arg\max}\; V_t^{a,(i)}, \qquad m^{*}_t = \frac{b_t^{(i^{b}_t)} + a_t^{(i^{a}_t)}}{2}
$$

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $\arg\max_i$ | argument of the maximum | the value of $i$ at which the quantity is largest (the position of the maximum, where $\max$ would give its size) | level 1 or 2 |
| $i^{b}_t$, $i^{a}_t$ | largest bid and ask level | the level number holding the most volume on each side; a tie goes to the smaller $i$ | 1 and 2 at toy $t = 0$ |
| $m^{*}_t$ | max-volume mid | `orderbook.max_volume_mid(book)` | 100.5 at toy $t = 0$ |

**By hand on the toy book:**

- $t = 0$: bid volumes are 30 at 99 and 20 at 98, so $i^{b} = 1$. Ask volumes are 10 at 101 and 40 at 102, so $i^{a} = 2$. $m^{*}_0 = (99 + 102)/2 = 100.5$.
- $t = 100$: largest bid is 40 at 98, largest ask is 30 at 101. $m^{*}_{100} = (98 + 101)/2 = 99.5$.
- $t = 200$: largest bid is 25 at 100; the only ask is 25 at 101. $m^{*}_{200} = 100.5$, the same as the mid.

**Compared with the mid:** the formula is the same midpoint; only the choice of level differs. They are equal whenever the largest level on each side is level 1. **Compared with the VWAP mid:** the VWAP mid lets every level count in proportion to its volume; the max-volume mid uses one level per side and gives every other order a weight of 0, so a medium-sized order changes nothing. Other names: wall mid, popular mid.

**When it breaks.** With one visible level per side it is the mid. If the largest order sits far from the top of the book, $m^{*}_t$ can be far from any price at which a trade would happen. And when the largest level changes from one snapshot to the next, the price jumps by a whole tick or more.

## 6b.3 Trade VWAP

Everything so far uses orders that are still **waiting**. The trade VWAP uses trades that **happened**: it is the average price paid per unit over the last $w$ trades.

$$
\text{VWAP}^{\text{trade}}_t = \frac{\sum_{k=0}^{w-1} p_{t-k} \, q_{t-k}}{\sum_{k=0}^{w-1} q_{t-k}}
$$

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $p_t$ | trade price | the price of trade number $t$ | 100 to 102 in the example below |
| $q_t$ | trade quantity | units exchanged in trade $t$ | 5 to 20 |
| $w$ | window | how many trades are averaged, counting the current one; `window=` | 2 below |
| $k$ | lag | how many trades back; $k = 0$ is the current trade | 0, 1 |
| $\text{VWAP}^{\text{trade}}_t$ | trade VWAP | `orderbook.trade_vwap(trade_prices, trade_volumes, window)` | 100.2 to 101 below |

The numerator is the money that changed hands in the window; the denominator is the number of units. Their ratio is money per unit.

**By hand.** Four trades with prices 100, 101, 99, 102 and quantities 5, 15, 10, 20, and $w = 2$:

- trade 1: $(100 \times 5 + 101 \times 15)/(5 + 15) = 2{,}015/20 = 100.75$.
- trade 2: $(101 \times 15 + 99 \times 10)/25 = 2{,}505/25 = 100.2$.
- trade 3: $(99 \times 10 + 102 \times 20)/30 = 3{,}030/30 = 101$.
- trade 0 has no full window, so the result is NaN (lecture 00b, section 4).

**Compared with the rolling mean** (lecture 00b, section 4): both average the last $w$ prices. The rolling mean gives each price the weight $1/w$; the trade VWAP gives each price the weight $q_{t-k} / \sum q$, so large trades count more. If every trade has the same quantity $q$, the $q$ cancels and the two are equal. **Compared with the VWAP mid:** the same weighted average, but over past trades through time where the VWAP mid averages over waiting orders across levels at one instant.

The sample file in this repository holds order books only, so the next cell runs the function on those four trades.

```python
trades = pd.DataFrame({"price": [100.0, 101.0, 99.0, 102.0], "quantity": [5.0, 15.0, 10.0, 20.0]})
trades["rolling(2).mean()"] = trades["price"].rolling(2).mean()
trades["trade_vwap, window=2"] = orderbook.trade_vwap(trades["price"], trades["quantity"], window=2)
display(trades)
```

**Read the output.** The last column matches the hand calculation: 100.75, 100.2, 101. Next to it the rolling mean gives 100.5, 100, 100.5. At trade 1 the VWAP is above the mean because the larger trade (15 units) was at the higher price; at trade 3 it is above again because 20 units traded at 102 and only 10 at 99.

**When it breaks.** One large trade at an unusual price moves it a lot. It is an average of the past $w$ trades, so it lags the current book. And a window with no traded volume has no VWAP: the function returns NaN there.

## 6b.4 Every price on the toy book

The five book-based prices, computed by the library on the 3 toy snapshots, and then drawn on top of the book itself.

```python
price_functions = {
    "mid": orderbook.mid_price,
    "microprice": orderbook.microprice,
    "VWAP mid": orderbook.vwap_mid,
    "weighted VWAP mid": orderbook.weighted_vwap_mid,
    "max-volume mid": orderbook.max_volume_mid,
}
toy_prices = pd.DataFrame({name: function(toy_book) for name, function in price_functions.items()})
display(toy_prices.round(4))
```

```python
figure, panels = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
marker_shapes = ["o", "s", "^", "v", "D"]
for panel, timestamp in zip(panels, toy_book.index):
    snapshot = toy_book.loc[timestamp]
    for level in (1, 2):
        # One bar per level: its position is the price, its height is the volume waiting there.
        panel.bar(snapshot[f"bid_price_{level}"], snapshot[f"bid_volume_{level}"], width=0.5, color="C2", label="bid volume" if level == 1 else None)
        panel.bar(snapshot[f"ask_price_{level}"], snapshot[f"ask_volume_{level}"], width=0.5, color="C3", label="ask volume" if level == 1 else None)
    for row_number, (name, shape) in enumerate(zip(toy_prices.columns, marker_shapes)):
        # The markers are stacked above the bars so they do not cover each other. Only their left-right position matters.
        panel.scatter(toy_prices.loc[timestamp, name], 47 + 5 * row_number, marker=shape, s=60, color=f"C{row_number + 4}", label=name, zorder=3)
    panel.set_title(f"t = {timestamp}")
    panel.set_xlabel("price")
    panel.set_xlim(97.4, 102.6)
panels[0].set_ylabel("units waiting")
panels[2].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.tight_layout();
```

**Read the chart.** Each panel is one snapshot. Green bars are bids, red bars are asks; a bar's position is its price and its height is its volume. The markers show where each price lands (their height carries no information).

- $t = 0$: the level-1 ask is thin (10 units) and the largest ask is one level deeper. The mid stays at 100; every other price is above it: the VWAP mid and weighted VWAP mid at 100.2, the microprice and the max-volume mid at 100.5.
- $t = 100$: the mirror image. Every volume-based price is below the mid.
- $t = 200$: level-1 volumes are equal, so the microprice and the max-volume mid equal the mid at 100.5. The second bid level at 99 pulls the VWAP mid down to 100.3125; the weighted VWAP mid corrects part of that (100.4712) because the bid side holds more total volume.

## 6b.5 Every price on real books

A hand-sized book shows how the formulas differ. Whether the differences are useful is a question for real data. For each price $x_t$ the next cell measures four things on CROISSANTS and on PICNIC_BASKET1:

- how often $x_t$ differs from the mid $m_t$ (percent of snapshots);
- the standard deviation of its change from one snapshot to the next (smaller means steadier);
- the correlation between its lean $x_t - m_t$ and the next mid change $m_{t+1} - m_t$ (the test of section 4.4);
- the mean of $|m_{t+1} - x_t|$: the average error if you used $x_t$ as a forecast of the next mid.

The next mid is a future value. It is used here only to grade the prices, never as an input to one.

```python
def compare_prices(product_book):
    product_mid = orderbook.mid_price(product_book)
    next_mid = product_mid.shift(-1)          # the ANSWER we grade against (future, so never a signal)
    rows = {}
    for name, function in price_functions.items():
        price = function(product_book)
        lean = price - product_mid
        rows[name] = {
            "differs from mid (% of rows)": 100 * (lean.abs() > 1e-9).mean(),
            "std of tick-to-tick change": price.diff().std(),
            # The mid has no lean (it is 0 in every row), so it has no correlation to report.
            "corr(lean, next mid change)": lean.corr(next_mid - product_mid) if lean.abs().max() > 0 else np.nan,
            "mean |next mid - price|": (next_mid - price).abs().mean(),
        }
    return pd.DataFrame(rows).T.round(3)

comparison = {product: compare_prices(books[product]) for product in ("CROISSANTS", "PICNIC_BASKET1")}
for product, table in comparison.items():
    print(f"{product}:")
    display(table)
```

```python
figure, (correlation_chart, error_chart) = plt.subplots(1, 2, figsize=(12, 3.6))
volume_based = [name for name in price_functions if name != "mid"]

pd.DataFrame({product: table.loc[volume_based, "corr(lean, next mid change)"] for product, table in comparison.items()}).plot.bar(ax=correlation_chart, rot=20)
correlation_chart.set_ylabel("correlation")
correlation_chart.set_ylim(0, 0.42)          # leave room for the legend above the bars
correlation_chart.set_title("corr(price - mid, next mid change)")

# Divide each price's forecast error by the mid's error on the same product: below 1 means better than the mid.
pd.DataFrame({product: table.loc[volume_based, "mean |next mid - price|"] / table.loc["mid", "mean |next mid - price|"] for product, table in comparison.items()}).plot.bar(ax=error_chart, rot=20)
error_chart.axhline(1, color="k", lw=1, ls="--")
error_chart.set_ylim(0, 2.2)
error_chart.set_ylabel("error / error of the mid")
error_chart.set_title("forecast error for the next mid, relative to the mid")
plt.tight_layout();
```

**Read the output.** The two products give opposite answers.

**CROISSANTS** has a second level in about 20% of snapshots, so the four volume-based prices are nearly the same thing there. Each differs from the mid in 40% to 46% of snapshots, and each lean has a correlation of about 0.3 with the next mid change. As a forecast of the next mid they are all **worse** than the mid (errors 0.19 to 0.25 against 0.148; every bar in the right panel is above 1). The reason: the CROISSANTS mid is unchanged from one snapshot to the next 73.5% of the time, so a price that differs from the mid starts with an error in most of those rows. The lean has the right sign on average, which is what the correlation measures, but it does not give a smaller error.

**PICNIC_BASKET1** has a second level in 96% of snapshots and a spread of about 9. Here the level-1 microprice is the worst of the five: correlation 0.074, more variation from tick to tick than the mid (4.43 against 3.94) and a larger error (3.30 against 3.11). Level 1 of the basket often holds 1 or 2 units (section 6b.2), so its level-1 volumes say little. The three prices that read deeper levels have correlations of about 0.27, less variation (about 3.6) and a smaller error than the mid (about 3.00; bars below 1).

So no price is best on every product. Level-1 prices work when level 1 holds real size; multi-level prices work when the size sits deeper. Run this table on your own product before you choose. The last chart shows the basket's prices over 40 snapshots.

```python
basket_window = books["PICNIC_BASKET1"].iloc[300:340]
chart = plt.figure(figsize=(12, 4.2)).gca()
# The grey area is the spread: everything between the best bid and the best ask.
chart.fill_between(basket_window.index, orderbook.best_bid(basket_window), orderbook.best_ask(basket_window), color="0.9", label="between best bid and best ask")
line_styles = {"mid": "k-", "microprice": "C1--", "VWAP mid": "C0-", "weighted VWAP mid": "C4:", "max-volume mid": "C2-."}
for name, function in price_functions.items():
    chart.plot(basket_window.index, function(basket_window), line_styles[name], lw=1.5, label=name)
chart.set_xlabel("timestamp")
chart.set_ylabel("price")
chart.set_title("PICNIC_BASKET1: five prices from the same book, 40 snapshots")
chart.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
plt.tight_layout();
```

**Read the chart.** The grey area is the spread. In most snapshots the five lines lie on top of each other: the book is symmetric and every formula returns the mid. The microprice (orange, dashed) leaves the group most often and goes furthest, almost to the best bid or the best ask (timestamps 30,400, 31,200, 31,400 and 33,700), because one side of level 1 holds 1 or 2 units there. The three multi-level prices stay close to each other. At 30,700 and 31,800 the mid rises for a single snapshot and comes back; the weighted VWAP mid and the max-volume mid move less, because the order that moved the best price was small.

### Check your understanding (section 6b)

1. A book has bids of 10 units at 50 and 30 units at 49, and one ask of 10 units at 51. Compute the weighted VWAP mid and the max-volume mid, and compare them with the mid.
2. Show that the trade VWAP equals the rolling mean when every trade has the same quantity.
3. When is the max-volume mid equal to the mid?

---
# Section 7 · One price per product: the `prices` table

**The problem.** Every function after this lecture (z-scores, cointegration tests, backtests) takes one table: one column per asset, one row per timestamp. This is the step that turns 5 order books into that table, and it's the only place in the library that knows the data came from an order book.

**Prerequisites:** sections 2 and 3; lecture 00b, section 6 (index alignment).

We take the mid of each product and put the 5 Series side by side in a DataFrame. Each Series is indexed by timestamp, so `pd.DataFrame({...})` lines them up by label: if one product were missing a snapshot, its column would get NaN there instead of shifting every later row.

```python
# For each product: its book (loaded above), its mid, as one column of the table.
mids = pd.DataFrame({product: orderbook.mid_price(books[product]) for product in products})
print("shape:", mids.shape, "| NaNs:", int(mids.isna().sum().sum()))
mids.head()
```

```python
# Different products trade at very different prices, so divide by the first value to compare the shapes.
(mids / mids.iloc[0]).plot(figsize=(10, 3.5), title="Mid prices, scaled to start at 1");
```

**Read the output.** The table has 2,000 rows, 5 columns and no NaNs, because every product has a quote on both sides at every timestamp. The price levels range from about 4,300 (CROISSANTS) to about 59,000 (PICNIC_BASKET1), which is why the plot divides each column by its first value; the lines then show percentage moves, all within about 0.5% of the start.

**Which price to use where:**

- **mid** $m_t$: the default for cointegration, z-scores and backtests, and what the rest of the course uses.
- **microprice** $\mu_t$: fair value for market making and next-tick decisions.
- **VWAP mid** $v_t$: a steadier value when level 1 is small, and the one the Prosperity basket strategy used for components.
- **weighted VWAP mid** $\tilde{v}_t$: the microprice's job on a book whose size sits below level 1 (section 6b.5: on PICNIC_BASKET1 it beats both the mid and the level-1 microprice).
- **max-volume mid** $m^{*}_t$: a fair value that ignores 1-unit and 2-unit orders at the top of the book.
- **trade VWAP**: the benchmark for what was actually paid, used to judge your own fills. It needs a list of trades, not a book.

---
# Section 8 · The basket premium

**The problem.** PICNIC_BASKET1 is a basket that contains 6 CROISSANTS, 3 JAMS and 1 DJEMBES. If the basket trades above the value of its contents, you could sell the basket and buy the contents, and wait for the gap to close; if below, the opposite. That is **basket (ETF) arbitrage**, the subject of lecture 05. The quantity you trade is the gap, and this section builds it and asks the first question about it: does it come back to an average?

**Prerequisites:** section 7; lecture 00b, section 4 (rolling statistics) for the plot.

## 8.1 The formula

The **fair value** of the basket is what its contents would cost at their mids:

$$
F_t = \sum_{j} w_j \, m_{j,t} = 6\, m_{\text{CROISSANTS},t} + 3\, m_{\text{JAMS},t} + 1\, m_{\text{DJEMBES},t}
$$

and the **basket premium** is the basket's own mid minus that:

$$
\pi^{B}_t = m_{B,t} - F_t
$$

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $j$ | component | one of the products inside the basket | CROISSANTS, JAMS, DJEMBES |
| $w_j$ | weight | units of component $j$ in one basket, fixed by the product's definition | 6, 3, 1 |
| $m_{j,t}$ | component mid | section 2, per component | 4,322.5, 6,621 and 13,491.4 on average |
| $F_t$ | fair value | value of the contents of one basket | about 59,290 |
| $m_{B,t}$ | basket mid | the PICNIC_BASKET1 mid | 59,154.5 to 59,318.5 |
| $\pi^{B}_t$ | basket premium | basket minus contents, `signals.basket_spread` | mean $-55$, from $-131$ to $61$ |

The weights are units and not, say, regression coefficients, because the basket's definition fixes them, so $F_t$ is the exact cost of building one basket from parts. If you used weights estimated from data, the premium would be a statistical spread (lecture 03, pairs trading) rather than a gap with a known fair value of 0 (before costs and frictions).

**Compared with a pairs spread** $A_t - \beta B_t$ (lecture 03): both are a price minus a weighted sum of other prices, and both are traded by betting the gap returns to an average. In a pairs spread $\beta$ is estimated and nothing forces the gap back; here the weights are known and the gap could in principle be closed by creating or redeeming baskets. On Prosperity there is no such creation mechanism, so nothing forces it back here either; whether it comes back is an empirical question.

## 8.2 By hand

Row $t = 0$ of the `mids` table shown in section 7 has PICNIC_BASKET1 at 59,228.5, CROISSANTS at 4,321.5, JAMS at 6,632 and DJEMBES at 13,493.5. Then

$$
\begin{aligned}
F_0 &= 6 \times 4{,}321.5 + 3 \times 6{,}632 + 1 \times 13{,}493.5 && \text{weights times component mids} \\
&= 25{,}929 + 19{,}896 + 13{,}493.5 = 59{,}318.5 && \text{multiply out and add} \\
\pi^B_0 &= 59{,}228.5 - 59{,}318.5 = -90 && \text{basket mid minus fair value}
\end{aligned}
$$

So at the start of the day the basket trades 90 below the value of its contents. The code repeats the arithmetic and then calls the library.

```python
row_0 = mids.iloc[0]
fair_value_0 = 6 * row_0["CROISSANTS"] + 3 * row_0["JAMS"] + 1 * row_0["DJEMBES"]
display(row_0[["PICNIC_BASKET1", "CROISSANTS", "JAMS", "DJEMBES"]].to_frame())
print("fair value at t = 0:", fair_value_0, "| premium at t = 0:", row_0["PICNIC_BASKET1"] - fair_value_0)

basket_weights = {"CROISSANTS": 6, "JAMS": 3, "DJEMBES": 1}
premium = signals.basket_spread(mids, basket_weights, etf_column="PICNIC_BASKET1")
print("signals.basket_spread at t = 0:", premium.iloc[0])
display(premium.describe().round(2).to_frame())
```

`signals.basket_spread(prices, weights, etf_column)` checks the columns exist and have no NaNs, then computes

```python
fair_value = sum(units * prices[component_name] for component_name, units in weights.items())
return (prices[etf_column] - fair_value).rename("basket_spread")
```

which is $F_t = \sum_j w_j m_{j,t}$ term by term, then $m_{B,t} - F_t$. Change the weights dict and it works for any basket or ETF.

```python
chart = premium.plot(figsize=(10, 3), title="PICNIC_BASKET1 premium: basket mid minus 6 CROISSANTS + 3 JAMS + 1 DJEMBES")
chart.axhline(premium.mean(), color="k", ls="--", lw=1, label="full-sample mean")
premium.rolling(200).mean().plot(ax=chart, label="200-tick rolling mean")
chart.legend();
sign_vs_mean = np.sign(premium - premium.mean())
print("times the premium crosses its full-sample mean:", int((sign_vs_mean.diff().abs() > 0).sum()))
```

## 8.3 Does it come back to an average?

The plot shows the premium crossing its full-sample mean about 30 times, which looks tradeable. It also shows a drift: averaged over blocks of 200 ticks it sits between about $-103$ and $-65$ for the first 70% of the day, then climbs to about $+17$ in the last 30%, with a peak of 61. The 200-tick rolling mean moves with it, so the level the premium returns to is itself moving. Eyeballing can't tell those apart, and the full-sample mean line uses future data anyway (lecture 00b, section 4.3), so the crossings overstate what a trader would have seen.

The formal question is whether $\pi^B_t$ is **stationary**: whether it has a fixed mean and variance it keeps returning to. Lecture 02a builds the **ADF test** (Augmented Dickey-Fuller) for this. For now, read only its output: a p-value below 0.05 is evidence that the series is stationary; a p-value above it means the data can't rule out a random walk, which never returns to any fixed level.

```python
adf_result = stats_tests.adf_test(premium)
print("ADF statistic:", round(adf_result["stat"], 3), "| p-value:", round(adf_result["p_value"], 3))
print(adf_result["verdict"])
```

**Read the output.** The ADF p-value is 0.72, nowhere near 0.05. On this 2,000-tick sample, the test **cannot** confirm that the basket premium mean-reverts; its behaviour is consistent with a random walk. That's the honest finding, and it's the reason the course doesn't jump straight from "the plot looks like it crosses its mean" to "trade it".

What it does and doesn't mean:

- It does **not** prove the premium is a random walk. 2,000 ticks of one day is a short sample, and the test has low power against a series that mean-reverts slowly (lecture 02a explains power).
- It does mean that a z-score strategy on this premium is a bet with no statistical support from this sample. Lecture 05 trades it anyway, sizes positions so the drift can't blow up the account, and shows what happens.

**Common mistakes:** using the full-sample mean as the "fair" level (look-ahead); using weights from a regression instead of the basket definition; forgetting that a basket trade crosses four spreads (section 3), which costs $9/2 + 6 \times 1/2 + 3 \times 2/2 + 1/2 = 11$ price units in half spreads each time you open the trade aggressively at the median spreads, and the same again to close it.

### Check your understanding (section 8)

1. Write $F_t$ for a basket of 4 CROISSANTS and 2 JAMS.
2. The premium crosses its mean about 30 times. Why isn't that evidence it mean-reverts?
3. What would an ADF p-value of 0.01 on a different day have told you?

---
# Section 9 · The other data sources

## 9.1 Real daily prices (Algothon)

**The problem.** Order books are one way to get prices; the other common one is a ready-made table of daily closes. The Susquehanna Algothon sample is that: 500 days $\times$ 51 instruments, already in the `prices` shape, so no order-book step is needed. The first column, `ALGO`, is a fixed-share basket of the other 50 set on day 0 (its daily return correlation with their average return is 0.993), which makes it a second basket-arbitrage example for lecture 05.

```python
panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv")
print(panel.shape)
panel.iloc[:5, :8]
```

```python
(panel.iloc[:, :8] / panel.iloc[0, :8]).plot(figsize=(10, 3.5), legend=False,
                                             title="First 8 instruments, scaled to start at 1");
```

## 9.2 Synthetic data with a known answer

**The problem.** Real data never tells you the right answer: the basket premium above might mean-revert slowly or might not at all, and no test can tell you which for sure. Synthetic (simulated) data does, because we planted the answer. Every method in the course is checked in this order:

1. Run it on synthetic data where the effect is **planted**. Does it find it?
2. Run it on synthetic data with **no** effect (a random walk). Does it correctly find nothing?
3. Only then run it on real data.

If step 2 "finds" something, the method is broken, and it will "find" things in real data that aren't there either.

```python
# plt.subplots(1, 3) makes one figure with 3 charts side by side. `charts` is a list of the 3 chart areas.
figure, charts = plt.subplots(1, 3, figsize=(13, 3))
data.random_walk(1000, seed=1).plot(ax=charts[0], title="Random walk (no edge)")
data.ou_process(1000, half_life=20, seed=1).plot(ax=charts[1], title="OU spread, half-life 20")
data.cointegrated_pair(1000, hedge_ratio=1.5, seed=1).plot(ax=charts[2], title="Cointegrated pair")
plt.tight_layout();
```

- **Random walk** (`data.random_walk`): each step is an independent random number added to the last price, so it has no level it returns to. Mean reversion has nothing to trade here, and every test in the course must say so.
- **OU spread** (`data.ou_process`): each step pulls the series back towards 0 by a fixed fraction of the gap, with a planted half-life of 20 steps (lecture 04). This is what a tradeable spread looks like.
- **Cointegrated pair** (`data.cointegrated_pair`): A and B both wander, but $A_t - 1.5\, B_t$ is an OU spread. That's the pairs trade of lecture 03.

There are also `data.etf_basket(...)` (a synthetic basket with components and a planted premium) and `data.fake_order_book(mid)` (a synthetic book around a given mid, for testing the functions of this lecture).

## 9.3 Quotes in another layout

**The problem.** The Prosperity file has one row per timestamp and product, and its columns already have the names `systematic.orderbook` expects. Most files you are given will not. `pair_quotes_10s.csv` is an example: one row per timestamp, and for each of two assets (OAK and ELM) the columns `_BID`, `_BID_VOL`, `_ASK`, `_ASK_VOL`. It is anonymised practice data with made-up names and altered prices and dates.

Nothing in the library has to change for a new layout. Rename the columns to the book layout of section 1 and every function of this lecture works.

```python
pair_quotes = pd.read_csv(data.SAMPLE_DIR / "pair_quotes_10s.csv", parse_dates=["Time"], index_col="Time")
display(pair_quotes.head(3))

oak_book = pair_quotes.rename(columns={
    "OAK_BID": "bid_price_1", "OAK_BID_VOL": "bid_volume_1", "OAK_ASK": "ask_price_1", "OAK_ASK_VOL": "ask_volume_1",
})[["bid_price_1", "bid_volume_1", "ask_price_1", "ask_volume_1"]].astype(float)
oak_prices = pd.DataFrame({"mid": orderbook.mid_price(oak_book), "spread": orderbook.spread(oak_book),
                           "microprice": orderbook.microprice(oak_book)})
display(oak_prices.head(3).round(3))
```

**How to read the output.** The first table is the file as given: 8 quote columns, 4 per asset. The second is the OAK mid, spread and microprice from the same three library functions as sections 2 to 4, after one `rename`. In the first row the bid is 2530.7 for 5 and the ask 2530.9 for 1, so the mid is 2530.8, the spread is 0.2, and the microprice 2530.867 sits nearer the ask because more size is waiting to buy.

This file has more to find than its layout: a midday break, closed nights, a stretch where the bid equals the ask, and a session where the quotes never move. Lecture 09 goes through it from the first row to a research conclusion.

---
## Common mistakes

- **Mixing days.** Prosperity timestamps restart at 0 each day. If you load several days, build a combined time index (e.g. `day * 1_000_000 + timestamp`) or you'll get duplicate labels, and index alignment will pair the wrong rows.
- **Comparing raw price levels across assets.** A 59,000-dollar basket and a 4,300-dollar croissant can't share a y-axis. Divide by the first value or use returns.
- **Filling at the mid.** Nobody sells to you at $m_t$: you buy at $a_t = m_t + s_t/2$ and sell at $b_t = m_t - s_t/2$. A backtest that fills at the mid overstates PnL by $s_t/2$ per unit traded; always include costs (lecture 06).
- **Crossed books.** If $s_t \le 0$ anywhere, that row is bad data. Drop it.
- **Using the microprice or imbalance as a slow signal.** They predict the next tick or two; averaged over 50 ticks the information is gone.

## Summary

- An order book lists waiting limit orders: bids (to buy) and asks (to sell), one total volume per price level. Level 1 is the best bid $b_t$ and best ask $a_t$.
- The mid $m_t = (b_t + a_t)/2$ is the default price; the spread $s_t = a_t - b_t$ is the cost of a round trip, and $s_t/2$ is the cost of one aggressive trade measured from the mid.
- The microprice $\mu_t = (b_t V_t^a + a_t V_t^b)/(V_t^b + V_t^a)$ weights each price by the other side's volume, which equals $m_t + \tfrac{s_t}{2} I_t$ and leans towards the thin side. On CROISSANTS its lean has correlation 0.31 with the next mid change.
- The VWAP mid averages each side's volume-weighted price over all levels; empty levels count as 0 volume.
- The weighted VWAP mid $\tilde{v}_t$ applies the microprice weighting to the side VWAPs and total volumes; the max-volume mid $m^{*}_t$ is the midpoint of the largest bid level and the largest ask level; the trade VWAP is money traded divided by units traded over the last $w$ trades.
- No price is best everywhere: on CROISSANTS the plain mid has the smallest error for the next mid, on PICNIC_BASKET1 the multi-level prices do and the level-1 microprice is the worst.
- The book imbalance $I_t = (V_t^b - V_t^a)/(V_t^b + V_t^a)$ is in $[-1, 1]$; the levels you include can flip it.
- The `prices` table (one column per asset, one row per timestamp) is built from one price per book and is the input to everything after this lecture.
- The PICNIC_BASKET1 premium $m_{B,t} - (6 m_{C,t} + 3 m_{J,t} + m_{D,t})$ crosses its mean about 30 times but has ADF p-value 0.72: on this sample it is not shown to be stationary.

## Answers

**Section 1.** (1) 30 units at 99 and 5 at 98: $2{,}970 + 490 = 3{,}460$. (2) A bid at or above an ask means a buyer and a seller agree on a price, so the exchange matches them straight away and both orders leave the book. (3) Nobody has a sell order waiting at a second price at that moment.

**Section 2.** (1) $(4{,}320 + 4{,}323)/2 = 4{,}321.5$. (2) The sum of two whole numbers is a whole number, and half of a whole number is either whole or ends in .5.

**Section 3.** (1) The ask, $4{,}322 + 2/2 = 4{,}323$. (2) $10 \times (-1) = -10$: you lose the spread on each unit.

**Section 4.** (1) $(50 \times 15 + 52 \times 5)/20 = (750 + 260)/20 = 50.5$. Second form: $m = 51$, $s = 2$, $I = (5 - 15)/20 = -0.5$, so $51 + 1 \times (-0.5) = 50.5$. It leans towards the thin bid. (2) Because the weight on a price is the probability the mid moves towards it, and the mid moves towards the side whose volume runs out first: a big ask volume makes a move down to the bid more likely, so the ask volume goes on the bid price. (3) No. $\mu_t = m_t + \tfrac{s_t}{2} I_t$ with $|I_t| \le 1$, so $\mu_t \le m_t + s_t/2 = a_t$.

**Section 5.** (1) Bid VWAP $(500 + 1{,}470)/40 = 49.25$; ask VWAP $(1{,}020 + 1{,}040)/40 = 51.5$; VWAP mid $(49.25 + 51.5)/2 = 50.375$. (2) An empty level means no volume is available there now; carrying an old volume forward would count orders that have been cancelled or filled.

**Section 6.** (1) $(5 - 15)/20 = -0.5$: the bid is thin, so the model predicts a move down. (2) $\mu_t - m_t$ is in price units and scales with the spread (median 9 for the basket, 1 for CROISSANTS); $I_t$ is unitless and always in $[-1, 1]$.

**Section 6b.** (1) Bid VWAP $(500 + 1{,}470)/40 = 49.25$ with $V^{B} = 40$; ask VWAP 51 with $V^{A} = 10$. Weighted VWAP mid $(49.25 \times 10 + 51 \times 40)/50 = 2{,}532.5/50 = 50.65$. The largest bid level is 30 units at 49 and the only ask is at 51, so the max-volume mid is $(49 + 51)/2 = 50$. The mid is 50.5: the weighted VWAP mid is above it (more total volume on the bid), the max-volume mid is below it (the largest bid is one level down). (2) With $q_{t-k} = q$ for every $k$, the numerator is $q \sum_k p_{t-k}$ and the denominator is $w q$; the $q$ cancels and leaves $\tfrac{1}{w} \sum_k p_{t-k}$, the rolling mean. (3) When the level with the largest volume is level 1 on both sides, which includes every book with one visible level per side.

**Section 8.** (1) $F_t = 4\, m_{\text{CROISSANTS},t} + 2\, m_{\text{JAMS},t}$. (2) The mean it crosses is computed from the whole day, including the future, and a drifting series crosses any line drawn through its middle several times. Crossings don't separate mean reversion from a random walk; a test like ADF does. (3) That on that day's sample the premium is very unlikely to be a random walk, so there is statistical support for trading it back to its average on that day (still subject to costs and to the multiple-testing issue of lecture 02c if you tested many days).

Next: lecture 02a, Hypothesis tests and stationarity