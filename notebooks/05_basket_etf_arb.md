# 05 · Basket and ETF arbitrage

An ETF is one share that holds a fixed list of other assets. Some trading firms are allowed to swap that list of assets for a new ETF share, and to swap an ETF share back for the assets. When the price of the share and the price of its contents differ, the swap turns the difference into a profit. This is **creation and redemption arbitrage**. It is the basic ETF trade, and section 1 teaches it with small numbers before any formula appears.

Every later section adds one thing to that trade: a formula for what the contents are worth, a name for the gap, the real cost of the trade read from an order book, what to do when you are not allowed to swap (the Prosperity case), two trading rules, and two real datasets. Most of the real results are negative, and the lecture explains why.

## What you'll be able to do after this lecture

- Explain creation and redemption step by step, and compute the profit of each on small numbers.
- Compute the NAV (fair value) of a basket as a weighted sum of component prices, and the premium of the basket over it.
- Write the authorised participant's profit per unit including every cost, and read the no-arbitrage band from it.
- Derive why the hedged basket trade removes the variance of the components, and measure how much it removes on real data.
- Build the premium z-score and the cost band, and say when each one is the right trigger.
- Rebuild an index (the Algothon `ALGO`) from its components using only day 0.
- Derive the inventory skew of a market maker's quotes from the variance of the inventory.

## What you need first

- Lecture 01: order books, the best bid and ask, the mid price and the bid-ask spread.
- Lecture 02a: the ADF test for stationarity.
- Lecture 03: the spread of a pair, the rolling z-score and the enter/hold/exit state machine (`strategies.band_state_machine`).
- Lecture 04: the OU model and the half-life.
- We call `backtest.run_backtest` to turn positions into PnL. Lecture 06 derives every line of it, and here you only need to know that it holds yesterday's target position over today's price move and charges a cost in basis points on every unit traded.

Section 1 needs none of these. They come in from section 2 onwards.

## The sections

1. The basic trade: creation and redemption arbitrage
2. Baskets, ETFs and indexes in our data
3. NAV: the fair value as a weighted sum
4. The premium (and the discount)
5. The no-arbitrage band and the authorised participant's PnL
6. Hedged vs unhedged basket trades
7. The premium z-score and `basket_arbitrage`
8. Cost bands and `creation_redemption_arbitrage`
9. Rebuilding the Algothon `ALGO` index
10. Market making: inventory risk and the skew

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from systematic import backtest, data, orderbook, ou, signals, stats_tests, strategies, validation

%matplotlib inline
```

## 1. The basic trade: creation and redemption arbitrage

**The problem.** An ETF share and the assets inside it are two ways of owning the same things. They trade in different order books, so they can have different prices. When they do, there is a trade that collects the difference and ends with no position, so it does not depend on the market going up or down. Every later section refines this one trade, so we do it first with small numbers.

**Prerequisites:** buying and selling at a price. Nothing else.

**The words.**

- An **ETF** (exchange-traded fund) is a share that trades on an exchange like a stock. Behind every share sits a fixed list of other assets.
- The assets in the list are the **components**. The list, with how many **units** of each component one share holds, is the **recipe**.
- The **issuer** is the company that runs the ETF. It holds the components and publishes the recipe.
- An **authorised participant** (AP) is a trading firm, usually a big bank or market maker, with a contract with the issuer. The contract allows two swaps that nobody else can do:
    - **Creation:** hand the issuer the components of one share, and receive one new ETF share.
    - **Redemption:** hand the issuer one ETF share, and receive its components.

Real ETFs do these swaps in large blocks of shares called **creation units**. We write everything per 1 share, because the logic is the same.

**The toy ETF.** One share holds 6 units of X, 3 units of Y and 1 unit of Z. X trades at 10, Y at 20 and Z at 50. Buying the contents of one share costs

$$
6 \times 10 + 3 \times 20 + 1 \times 50 = 170
$$

### Case 1: the ETF trades at 175, above its contents. Create.

The share costs 5 more than what is inside it. The AP buys the cheap side (the contents), swaps it for the expensive side (the share), and sells that.

| step | what the AP does | cash in or out | what the AP holds afterwards |
|---|---|---|---|
| 1 | buys 6 X, 3 Y and 1 Z in the market | $-170$ | 6 X, 3 Y, 1 Z |
| 2 | hands them to the issuer, receives 1 new ETF share | 0 | 1 ETF share |
| 3 | sells the ETF share in the market | $+175$ | nothing |

Cash at the end: $175 - 170 = 5$. The AP holds nothing after step 3, so no later price move can change that 5. A profit that is fixed when the trades are done, with no position left over, is an **arbitrage**.

### Case 2: the ETF trades at 166, below its contents. Redeem.

Now the share is the cheap side. The AP does the same three steps in the other direction.

| step | what the AP does | cash in or out | what the AP holds afterwards |
|---|---|---|---|
| 1 | buys 1 ETF share in the market | $-166$ | 1 ETF share |
| 2 | hands it to the issuer, receives 6 X, 3 Y and 1 Z | 0 | 6 X, 3 Y, 1 Z |
| 3 | sells the components in the market | $+170$ | nothing |

Cash at the end: $170 - 166 = 4$.

### Case 3: the trade has a cost

Each step costs something. The issuer charges a fee for the swap, and every buy and sell loses a little because the price you can buy at is higher than the price you can sell at (the bid-ask spread of lecture 01). For now, put all of it into one number: 2 per share. Section 5 builds that number from a real order book.

- ETF at 175: the gap is 5, the cost is 2, the AP keeps $5 - 2 = 3$.
- ETF at 171: the gap is 1, the cost is 2, the trade would lose 1. The AP does nothing.

So the AP trades only when the gap is bigger than the cost.

### What the trade does to the prices

In case 1 the AP buys components and sells ETF shares. Buying pushes the component prices up, and selling pushes the ETF price down. Both make the gap smaller. APs repeat the trade for as long as the gap is bigger than their cost, so the gap ends up inside the range from $-2$ to $+2$ and stays there. On large real ETFs the cost is small, so the gap is usually a few hundredths of a percent of the price.

**The whole rule in one table.**

| ETF price compared with the cost of its contents | what the AP does | profit per share |
|---|---|---|
| higher, by more than the all-in cost | create: buy the components, swap, sell the ETF | gap minus cost |
| lower, by more than the all-in cost | redeem: buy the ETF, swap, sell the components | gap minus cost |
| within the all-in cost, either way | nothing | 0 |

**Nearest related concept:** the pairs trade of lecture 03. The similarity: both buy the cheap side and sell the expensive side of two prices that should agree. The difference: in a pairs trade you hold both sides and wait for the prices to come together, which can take a long time or never happen. The AP's swap ends the trade straight away, at a profit known before it starts. Without the swap, an ETF trade becomes a pairs trade with more legs, and that is the situation from section 6 onwards.

The code below applies the rule to five ETF prices.

```python
units_per_share = {"X": 6, "Y": 3, "Z": 1}             # the recipe: units of each component inside one ETF share
component_prices = {"X": 10.0, "Y": 20.0, "Z": 50.0}   # what one unit of each component trades at
cost_per_share = 2.0                                    # every fee and trading cost for one share, added up

# What the contents of one share cost: units times price for each component, then add them up.
contents_cost = sum(units * component_prices[name] for name, units in units_per_share.items())

rows = []
for etf_price in [175.0, 171.0, 170.0, 168.5, 166.0]:
    gap = etf_price - contents_cost                     # positive: the share costs more than its contents
    if gap > cost_per_share:
        action, profit = "create: buy components, swap, sell ETF", gap - cost_per_share
    elif gap < -cost_per_share:
        action, profit = "redeem: buy ETF, swap, sell components", -gap - cost_per_share
    else:
        action, profit = "nothing: the gap is smaller than the cost", 0.0
    rows.append({"ETF price": etf_price, "contents cost": contents_cost, "gap": gap,
                 "what the AP does": action, "profit per share": profit})
display(pd.DataFrame(rows))
```

**The code, line by line.**

- `units_per_share` and `component_prices` are dictionaries: each one maps a component name to a number.
- `units_per_share.items()` gives the pairs (name, units), such as `("X", 6)`. For each pair, `units * component_prices[name]` is what that component costs, and `sum(...)` adds the three results: 170.
- `gap` is the ETF price minus the contents cost. It is positive when the share is the expensive side.
- The `if` picks one of the three rows of the rule table. `gap > cost_per_share` is creation, `gap < -cost_per_share` is redemption, and anything else is no trade.
- Each pass of the loop adds one dictionary to `rows`, and `pd.DataFrame(rows)` turns the list into a table with one row per ETF price.

**How to read the output.** At 175 and 166 the table repeats cases 1 and 2 after the cost of 2: profits of 3 and 2. At 171 and 168.5 the gap is 1 and $-1.5$, smaller than the cost, so the AP does nothing. At 170 there is no gap at all.

The chart shows the same rule for every ETF price between 160 and 180.

```python
etf_prices = np.linspace(160, 180, 201)
gaps = etf_prices - contents_cost
# Profit is the size of the gap minus the cost, and 0 whenever that would be negative (the AP stays out).
profits = np.maximum(np.abs(gaps) - cost_per_share, 0.0)

figure, chart = plt.subplots(figsize=(10, 3.6))
chart.plot(etf_prices, profits, color="tab:blue", lw=2)
chart.axvspan(contents_cost - cost_per_share, contents_cost + cost_per_share, color="tab:gray", alpha=0.2)
chart.axvline(contents_cost, ymax=0.78, color="k", lw=0.8, ls="--")
chart.text(163.5, 9.3, "redeem\nbuy ETF, swap, sell components", ha="center", va="center")
chart.text(170, 9.3, "no trade\ngap < cost", ha="center", va="center")
chart.text(176.5, 9.3, "create\nbuy components, swap, sell ETF", ha="center", va="center")
chart.set_ylim(0, 10.5)
chart.set_xlabel("ETF price"); chart.set_ylabel("AP's profit per share")
chart.set_title("Contents cost 170, all-in cost 2: the AP only trades when the ETF is outside 168 to 172");
```

**How to read the chart.** The dashed line is the cost of the contents, 170. Inside the grey area (168 to 172) the profit is 0, because the gap is smaller than the cost and so nobody swaps. Outside it the profit grows by 1 for every 1 the ETF price moves further away. The grey area is called the **no-arbitrage band**: prices inside it give an AP nothing to do, and the APs' own trading pushes any price outside it back towards it.

**When it breaks / common mistakes.**

- **Thinking anyone can do this.** Only an AP can swap. Everyone else can buy one side and sell the other, but then holds both until the gap closes, and the profit is not fixed. Sections 6 to 8 are about that case.
- **Ignoring the cost.** A gap smaller than the all-in cost is not a profit. Most gaps you see in data are this kind.
- **Using an old price for one side.** The gap only exists if the ETF price and all the component prices are from the same moment.
- **Using the wrong recipe.** If the share really holds different units, the "contents cost" is wrong and so is the gap.

### Check your understanding (section 1)

1. The toy ETF trades at 164 and the all-in cost is 2. Which swap does the AP do, in what order are the three steps, and what is the profit per share?
2. The ETF trades at 171.5 with the same cost. What does the AP do, and why?
3. Why can no later price move change the AP's profit in case 1?
4. A trader who is not an AP sees the ETF at 175 and its contents at 170. Which step is this trader unable to do, and what does that change?

## 2. Baskets, ETFs and indexes in our data

**The problem.** Section 1 used a toy ETF with made-up prices. The same situation shows up in real data. In the Prosperity sample, at the first tick the product `PICNIC_BASKET1` has a mid price of 59,228.5. One basket is defined as 6 `CROISSANTS` + 3 `JAMS` + 1 `DJEMBES`, and at the same tick those trade at 4,321.5, 6,632 and 13,493.5. So the contents of one basket cost $6 \times 4321.5 + 3 \times 6632 + 1 \times 13493.5 = 59318.5$, which is 90 more than the basket itself. Two ways of owning the same croissants, jams and djembes have two different prices. Without a way to compute that gap on every tick, you can't tell whether 90 is unusual, normal, or a sign that the recipe is wrong.

**Prerequisites:** section 1, lecture 01 (mid price), lecture 03 (the spread of a pair).

**Building it up**, one piece at a time.

1. A **component** is one tradable asset, like `CROISSANTS`. Its price at tick $t$ is one number.
2. A **basket** is a fixed recipe: a list of components and how many **units** of each one it holds. `PICNIC_BASKET1` holds 6, 3 and 1 units. The recipe does not change over time, so the basket's contents are fully known at every tick.
3. An **ETF** is a basket wrapped into a single share that trades on an exchange, together with the creation and redemption swaps of section 1. The recipe the issuer publishes is also called the **creation basket**.
4. An **index** is a number computed from a basket, with nothing to trade behind it unless someone builds a product on it. The Algothon `ALGO` column (section 9) is an index of the other 50 stocks.

A Prosperity picnic basket is a tradable basket with a published recipe but with no creation or redemption: there is no issuer and no AP, so you can't hand croissants to anyone and get a basket back. That difference decides almost every result in this lecture.

**Nearest related concept:** the pair spread $A_t - \beta B_t$ from lecture 03. A pair is a basket with one component whose weight is $\beta$. The similarity: both compare one price with a fixed combination of other prices. The difference: in a pair, $\beta$ is estimated by regression and can be wrong; in a basket, the weights are the published recipe, so they are known exactly.

Here is the first tick of the real data, loaded with the order-book tools from lecture 01.

```python
path = data.SAMPLE_DIR / "prosperity_basket_day.csv"
products = ["PICNIC_BASKET1", "PICNIC_BASKET2", "CROISSANTS", "JAMS", "DJEMBES"]
books = {product: data.load_order_book(path, product) for product in products}
mids = pd.DataFrame({product: orderbook.mid_price(book) for product, book in books.items()})
recipes = {"PICNIC_BASKET1": {"CROISSANTS": 6, "JAMS": 3, "DJEMBES": 1},
           "PICNIC_BASKET2": {"CROISSANTS": 4, "JAMS": 2}}

first_tick = mids.iloc[0]
contents_value = sum(units * first_tick[component] for component, units in recipes["PICNIC_BASKET1"].items())
display(first_tick.to_frame())
print(f"\nvalue of the contents of one PICNIC_BASKET1: {contents_value}")
print(f"basket price minus contents value:         {first_tick['PICNIC_BASKET1'] - contents_value}")
print(f"ticks in the sample: {len(mids)}")
```

### Check your understanding (section 2)

1. `PICNIC_BASKET2` holds 4 `CROISSANTS` and 2 `JAMS`. Using the first-tick mids above, what are its contents worth?
2. What does an ETF have that a Prosperity picnic basket doesn't?
3. In what sense is a pair from lecture 03 a basket?

## 3. NAV: the fair value as a weighted sum

**The problem.** We need one number per tick that says what the contents of one basket are worth, so we can compare it with the basket's price. Doing the sum by hand for one tick (sections 1 and 2) doesn't scale to 2,000 ticks and five products.

**Prerequisites:** sections 1 and 2.

**Building it up.**

*One component.* If a basket held $w_1$ units of a single component whose price at tick $t$ is $P_{1,t}$, its contents would be worth $w_1 P_{1,t}$.

*Two components.* Holding $w_1$ units of one and $w_2$ of another, the values add: $w_1 P_{1,t} + w_2 P_{2,t}$. Adding is allowed because the two holdings are separate and each one is worth its units times its price.

*$N$ components.* Keep adding one term per component. Written with a sum:

$$
\text{NAV}_t = \sum_{i=1}^{N} w_i \, P_{i,t}
$$

*The same thing as a vector product.* Stack the weights into a column vector $\mathbf{w} = (w_1, \dots, w_N)^\top$ and the prices into $\mathbf{P}_t = (P_{1,t}, \dots, P_{N,t})^\top$. Then $\text{NAV}_t = \mathbf{w}^\top \mathbf{P}_t$, the dot product: multiply entry by entry and add. Code like `stocks @ algo_shares` in section 9 computes exactly this.

**Every symbol.**

- $i$ is the component number, from 1 to $N$. It's a label, not a quantity.
- $N$ is the number of components: 3 for `PICNIC_BASKET1`, 2 for `PICNIC_BASKET2`, 50 for `ALGO`.
- $w_i$ is the **weight** of component $i$: the number of units of it inside one basket. It's measured in units per basket (6, 3, 1 for `PICNIC_BASKET1`), and it's defined in units rather than money because the recipe is a fixed list of units. A weight in money ("40% of the value is croissants") would change every time a price moved, so the basket would need rebalancing every tick.
- $P_{i,t}$ is the price of one unit of component $i$ at tick $t$, in price units. We use the mid price from lecture 01.
- $\text{NAV}_t$ is the **net asset value**: what the contents of one basket are worth at tick $t$, in price units per basket. It's the basket's **fair value**.

**How they interact.** A move of $\Delta P_{i,t}$ in one component moves NAV by $w_i \, \Delta P_{i,t}$. So the component with the biggest weight times its price move drives NAV: one point on `CROISSANTS` moves NAV by 6, one point on `DJEMBES` moves it by 1.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $i$ | component index | which component | 1 to 3 (`PICNIC_BASKET1`) |
| $N$ | number of components | length of the recipe | 3, 2, or 50 for `ALGO` |
| $w_i$ | weight | units of component $i$ in one basket | 6, 3, 1 |
| $P_{i,t}$ | component price | mid price of one unit at tick $t$ | 4,321.5 (`CROISSANTS`, tick 0) |
| $\text{NAV}_t$ | net asset value | $\sum_i w_i P_{i,t}$, fair value of one basket | 59,318.5 (tick 0) |

### Worked example by hand

Take a toy basket with weights $w_X = 6$, $w_Y = 3$, $w_Z = 1$ (the toy ETF of section 1, and the same recipe shape as `PICNIC_BASKET1`), over 5 rows. Row 0 has the prices section 1 used. The NAV column is $6X + 3Y + Z$.

| row | $X$ | $Y$ | $Z$ | $\text{NAV} = 6X + 3Y + Z$ | ETF price |
|---|---|---|---|---|---|
| 0 | 10 | 20 | 50 | $60 + 60 + 50 = 170$ | 170 |
| 1 | 11 | 20 | 49 | $66 + 60 + 49 = 175$ | 177 |
| 2 | 11 | 21 | 50 | $66 + 63 + 50 = 179$ | 183 |
| 3 | 12 | 21 | 52 | $72 + 63 + 52 = 187$ | 187 |
| 4 | 12 | 22 | 51 | $72 + 66 + 51 = 189$ | 191 |

The code below rebuilds the NAV column the same way, then gets it a second way from the library.

```python
toy_weights = {"X": 6.0, "Y": 3.0, "Z": 1.0}
toy = pd.DataFrame({"X": [10.0, 11, 11, 12, 12], "Y": [20.0, 20, 21, 21, 22],
                    "Z": [50.0, 49, 50, 52, 51], "ETF": [170.0, 177, 183, 187, 191]})

# NAV = sum over components of (units in one ETF * that component's price), one value per row.
toy_nav = sum(units * toy[component] for component, units in toy_weights.items())
print("NAV by hand:  ", toy_nav.tolist())

# signals.basket_spread returns ETF - NAV, so ETF - basket_spread gives NAV back.
toy_premium = signals.basket_spread(toy, toy_weights, "ETF")
print("NAV from the library:", (toy["ETF"] - toy_premium).tolist())
```

**The library code.** `signals.basket_spread` does the sum in one line and subtracts it from the ETF:

```python
fair_value = sum(units * prices[component_name] for component_name, units in weights.items())
return (prices[etf_column] - fair_value).rename("basket_spread")
```

- `weights.items()` gives the pairs (component name, units), e.g. `("X", 6.0)`.
- `units * prices[component_name]` is $w_i P_{i,t}$ for every row at once: a whole column multiplied by one number.
- `sum(...)` adds those columns row by row, which is $\sum_i w_i P_{i,t}$.
- The checks above that line refuse NaN prices and missing columns, because a NaN in one component would make NAV NaN on that row without any error.

**Synthetic data with a planted answer.** `data.etf_basket` builds three components X, Y, Z, each a random walk starting at 100 with step standard deviation 1, and an ETF equal to $6X + 3Y + Z$ plus an OU wobble (lecture 04) with half-life 10 and mean 0. The planted fair value is exactly $6X + 3Y + Z$, so NAV computed from the recipe must match the ETF up to that wobble.

```python
weights = {"X": 6.0, "Y": 3.0, "Z": 1.0}
fake = data.etf_basket(2000, weights, half_life=10, mispricing_vol=1.0, seed=0)
fake_nav = fake["ETF"] - signals.basket_spread(fake, weights, "ETF")
display(pd.DataFrame({"X": fake["X"], "Y": fake["Y"], "Z": fake["Z"], "NAV": fake_nav, "ETF": fake["ETF"]}).head(3).round(2))
print(f"\nNAV over 2,000 rows goes from {fake_nav.min():.1f} to {fake_nav.max():.1f}")

real_nav = sum(units * mids[component] for component, units in recipes["PICNIC_BASKET1"].items())
print(f"PICNIC_BASKET1 NAV over the day goes from {real_nav.min():.1f} to {real_nav.max():.1f}")
```

**How to read the output.** On the fake data NAV wanders over hundreds of points, because it is 10 random walks stacked up ($6 + 3 + 1$ units). On the real data the NAV of `PICNIC_BASKET1` stays within a range of 120 over the whole day, about 0.2% of its level, because 2,000 ticks is a short, quiet sample.

**When it breaks / common mistakes.**

- **Weights in money instead of units.** The recipe is in units. If you have money weights, convert them once with $w_i = \text{money}_i / P_{i,0}$ (that's what section 9 does) and then keep the units fixed.
- **Estimating the weights by regression when the recipe is published.** The old IMC notebook regressed `PICNIC_BASKET1` on its components and got an $R^2$ of 0.04, which means the fitted weights were noise. Use the recipe.
- **A NaN on one side of the book.** The mid price is NaN when a side is empty, and then NAV is NaN. Clean the books first (lecture 01).

### Check your understanding (section 3)

1. Using the toy table, what is NAV if $X = 13$, $Y = 22$, $Z = 50$?
2. Why are the weights $w_i$ in units and not in percent of value?
3. `CROISSANTS` rises by 2 and `JAMS` falls by 1, everything else fixed. How much does the NAV of `PICNIC_BASKET1` move?

## 4. The premium (and the discount)

**The problem.** With NAV in hand, the gap of sections 1 and 2 becomes one subtraction per tick. We need a name for that gap, a sign convention, and a way to say whether its size is big.

**Prerequisites:** section 3, lecture 02a (ADF), lecture 04 (half-life).

**The definition.**

$$
\text{premium}_t = P_{\text{ETF},t} - \text{NAV}_t
$$

- $P_{\text{ETF},t}$ is the market price of one ETF (or basket) at tick $t$, in price units. We use its mid.
- $\text{premium}_t$ is the gap of section 1, in price units per basket. Positive means the ETF trades **at a premium**: it costs more than its contents. Negative means it trades **at a discount**: it costs less. A discount is just a negative premium, so one variable covers both.

To compare baskets of different sizes, divide by NAV and express it in basis points (1 bp = 0.01%):

$$
\text{premium in bp}_t = \frac{\text{premium}_t}{\text{NAV}_t} \times 10\,000
$$

**Worked example by hand.** In the toy table: row 0 has $170 - 170 = 0$, row 1 has $177 - 175 = 2$, row 2 has $183 - 179 = 4$, row 3 has $187 - 187 = 0$, row 4 has $191 - 189 = 2$. In basis points, row 2 is $4 / 179 \times 10\,000 \approx 223$ bp. The real `PICNIC_BASKET1` at tick 0 had a premium of $-90$ on a NAV of 59,318.5, so $-90 / 59318.5 \times 10\,000 \approx -15$ bp: a discount.

**Nearest related concept:** the spread $A_t - \beta B_t$ of lecture 03. The similarity is that it is the same formula, with the single $\beta B_t$ replaced by the sum $\sum_i w_i P_{i,t}$. The difference is what we expect it to average: a pair spread can sit at any level (it includes an intercept), while a basket premium should average 0 if the recipe is right and nothing else is in the basket.

```python
print("toy premium:", toy_premium.tolist())
print("toy premium in bp:", (toy_premium / toy_nav * 10_000).round(1).tolist())

premium = signals.basket_spread(fake, weights, "ETF")
figure, charts = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
fake.plot(ax=charts[0], lw=0.8, title="ETF and its components (prices)")
premium.plot(ax=charts[1], lw=0.7, color="k", title="Premium = ETF - (6 X + 3 Y + 1 Z)")
plt.tight_layout()
print(stats_tests.adf_test(premium)["verdict"])
print(f"half-life of the premium: {ou.half_life(premium):.1f} rows (planted: 10)   std of the premium: {premium.std():.2f}")
```

**Synthetic data.** The ETF swings by hundreds, but the premium stays within a few points of 0: ADF rejects the unit root, the estimated half-life is 10.3 rows against the planted 10, and its standard deviation is 2.82. That is what a tradeable premium looks like.

**Real data.** Now both Prosperity baskets. Next to the premium we print its ADF p-value and half-life (lectures 02a and 04).

```python
summary = {}
for basket, recipe in recipes.items():
    basket_premium = signals.basket_spread(mids, recipe, basket)
    basket_nav = mids[basket] - basket_premium
    summary[basket] = {
        "mean premium": basket_premium.mean(), "std premium": basket_premium.std(),
        "mean premium in bp": (basket_premium / basket_nav * 10_000).mean(),
        "ADF p-value": stats_tests.adf_test(basket_premium)["p_value"],
        "half-life (ticks)": ou.half_life(basket_premium),
    }
figure, chart = plt.subplots(figsize=(10, 3.2))
for basket, recipe in recipes.items():
    signals.basket_spread(mids, recipe, basket).plot(ax=chart, lw=0.8, label=basket)
chart.axhline(0, color="k", lw=0.5); chart.legend(); chart.set_title("Premium of each basket over its recipe")
pd.DataFrame(summary).round(3)
```

**How to read the output.**

- `mean premium`: both baskets trade at a discount on average, about $-55$ and $-69$ price units, which is $-9$ and $-23$ bp. A correct recipe with nothing else inside should average about 0, so something else is priced in (or out) here.
- `ADF p-value`: 0.72 and 0.54, far above 0.05. ADF can't reject a random walk for either premium on this sample.
- `half-life (ticks)`: 257 and 213. Even taken at face value, a gap takes hundreds of ticks to halve, in a sample of 2,000.

> ⚠️ **Honest warning.** Neither premium passes the ADF test here (`PICNIC_BASKET1` p $\approx 0.72$), and both sit well below 0 the whole time. On this 2,000-tick sample there's no evidence the premium is pulled back to any fixed level, let alone to 0.

**When it breaks / common mistakes.**

- **Assuming the premium averages 0.** Measure its mean on training data (section 8 shows what happens when the mean itself moves).
- **Comparing premiums of different baskets in price units.** A premium of 5 on a 170 basket is huge, while on a 59,000 basket it's nothing, so use bp.

### Check your understanding (section 4)

1. An ETF trades at 101 and its NAV is 100. Is that a premium or a discount, and how many bp?
2. Why does the toy premium go from 4 at row 2 to 0 at row 3 even though the ETF went up by 4?
3. What does an ADF p-value of 0.72 let you conclude about the `PICNIC_BASKET1` premium?

## 5. The no-arbitrage band and the authorised participant's PnL

**The problem.** Section 1 put every cost of the swap into one number, 2 per share, and found that the AP trades only when the gap is bigger than that. On a real market nobody gives you that number. It comes out of the order books: the AP buys at the best ask and sells at the best bid, and pays the distance between them on every leg. We write the AP's profit per basket with bid and ask prices, read the cost out of it, and evaluate it on a real Prosperity order book. That cost is the width of the band a real ETF's premium is kept inside.

**Prerequisites:** sections 1, 3 and 4; the best bid, best ask and bid-ask spread from lecture 01.

**Building it up.**

*Step 1: creation with real prices (premium positive).* These are the three steps of case 1 in section 1, each with the price the AP really gets:

1. Buy $w_i$ units of each component at its best ask $P^{\text{ask}}_{i,t}$. Cash paid: $\sum_i w_i P^{\text{ask}}_{i,t}$.
2. Deliver them to the issuer, pay the issuer's creation fee $f$, and receive 1 new ETF share.
3. Sell it at the ETF's best bid $P^{\text{bid}}_{\text{ETF},t}$.

The AP now holds nothing, and its cash has changed by

$$
\text{PnL}^{\text{create}}_t = P^{\text{bid}}_{\text{ETF},t} - \sum_i w_i \, P^{\text{ask}}_{i,t} - f
$$

*Step 2: redemption with real prices (premium negative).* Buy 1 ETF at its best ask, hand it to the issuer (pay $f$), receive the components, and sell each at its best bid:

$$
\text{PnL}^{\text{redeem}}_t = \sum_i w_i \, P^{\text{bid}}_{i,t} - P^{\text{ask}}_{\text{ETF},t} - f
$$

*Step 3: split every price into the mid and a cost.* Write each best price as the mid plus or minus the **half-spread** (half of the bid-ask spread): $P^{\text{ask}}_{i,t} = P_{i,t} + s_{i,t}$ and $P^{\text{bid}}_{i,t} = P_{i,t} - s_{i,t}$, and the same for the ETF with $s_{\text{ETF},t}$. Substitute into the creation PnL:

$$
\begin{aligned}
\text{PnL}^{\text{create}}_t &= (P_{\text{ETF},t} - s_{\text{ETF},t}) - \sum_i w_i (P_{i,t} + s_{i,t}) - f \\
&= \Big(P_{\text{ETF},t} - \sum_i w_i P_{i,t}\Big) - \Big(s_{\text{ETF},t} + \sum_i w_i s_{i,t} + f\Big) \\
&= \text{premium}_t - c_t
\end{aligned}
$$

The second line just regroups: the mid prices go in the first bracket, every cost goes in the second. The first bracket is the premium (section 4), and we name the second $c_t$. Doing the same substitution in the redemption PnL gives $\text{PnL}^{\text{redeem}}_t = -\text{premium}_t - c_t$.

*Step 4: the cost in one formula.*

$$
c_t = s_{\text{ETF},t} + \sum_i w_i \, s_{i,t} + f, \qquad \text{AP profits} \iff |\text{premium}_t| > c_t
$$

$c_t$ is the single cost number of section 1, now with every piece named: one half-spread on the ETF, $w_i$ half-spreads on each component, and the issuer's fee. "Gap minus cost" has become $|\text{premium}_t| - c_t$.

*Step 5: the no-arbitrage band.* APs create while $\text{premium}_t > c_t$, and that selling of the ETF and buying of components shrinks the premium (section 1). They redeem while $\text{premium}_t < -c_t$, which raises it. Both stop once the premium is within $c_t$ of 0, because a swap there pays less than it costs. So in a market with APs

$$
|\text{premium}_t| \le c_t
$$

The interval $[-c_t, +c_t]$ is the **no-arbitrage band**, the grey area of the chart in section 1. Inside it nobody has a reason to push the premium further, so a premium of 1.5 with a cost of 2 can last. With no costs at all the band shrinks to the single value 0. That limit is the **law of one price**: two ways of owning exactly the same things cost the same.

*Step 6: without the swap.* A trader who is not an AP can still sell the ETF and buy the components when the premium is positive. The position is short one ETF and long its exact contents, so a move in any component price changes both sides by the same amount. But the profit is not locked in. This trader can't turn the components into an ETF share, so both legs stay open until the premium shrinks on its own, and it might grow first. Section 6 measures that risk. For a Prosperity picnic basket, every trader is in this position.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $P^{\text{bid}}_{i,t}$, $P^{\text{ask}}_{i,t}$ | best bid, best ask | best price to sell to / buy from at tick $t$ | 4,321 / 4,322 (`CROISSANTS`, tick 0) |
| $s_{i,t}$ | half-spread | $(P^{\text{ask}}_{i,t} - P^{\text{bid}}_{i,t}) / 2$, cost of crossing once | 0.5 (`CROISSANTS`, tick 0) |
| $s_{\text{ETF},t}$ | ETF half-spread | the same for the basket | 5.5 (`PICNIC_BASKET1`, tick 0) |
| $f$ | creation/redemption fee | flat fee charged by the issuer per basket | 0 here (no issuer exists) |
| $c_t$ | all-in cost | $s_{\text{ETF},t} + \sum_i w_i s_{i,t} + f$ | 12 at tick 0, 11.35 on average |

**Worked example by hand (real tick 0).** The best prices at tick 0 are: `PICNIC_BASKET1` 59,223 / 59,234, `CROISSANTS` 4,321 / 4,322, `JAMS` 6,631 / 6,633, `DJEMBES` 13,493 / 13,494. Set $f = 0$.

- Creation: $59223 - (6 \times 4322 + 3 \times 6633 + 1 \times 13494) = 59223 - 59325 = -102$.
- Redemption: $(6 \times 4321 + 3 \times 6631 + 1 \times 13493) - 59234 = 59312 - 59234 = +78$.
- Cost: $c_0 = 5.5 + 6 \times 0.5 + 3 \times 1 + 1 \times 0.5 = 12$. Premium at mids: $-90$. Check: $-90 - 12 = -102$ and $90 - 12 = 78$.

So at tick 0 an AP could make 78 per basket by redeeming, but Prosperity has no AP and no redemption, so nobody can collect it, and the discount stays.

**Nearest related concept:** cointegration from lecture 02b (and its use in lecture 03). Both describe a combination of prices that stays near a level. The similarity: in both, the combination is stationary. The difference: a cointegrated pair is an observed statistical pattern with no mechanism behind it and an estimated level, while an ETF premium has an enforcement mechanism with a known level (0) and a known bound ($c_t$).

```python
best_prices = {product: (orderbook.best_bid(books[product]).iloc[0], orderbook.best_ask(books[product]).iloc[0])
               for product in products}
recipe = recipes["PICNIC_BASKET1"]
basket_bid, basket_ask = best_prices["PICNIC_BASKET1"]
creation_pnl = basket_bid - sum(units * best_prices[component][1] for component, units in recipe.items())
redemption_pnl = sum(units * best_prices[component][0] for component, units in recipe.items()) - basket_ask
half_spread_cost = (basket_ask - basket_bid) / 2 + sum(
    units * (best_prices[component][1] - best_prices[component][0]) / 2 for component, units in recipe.items())
print(f"creation PnL: {creation_pnl}   redemption PnL: {redemption_pnl}   all-in cost c: {half_spread_cost}")

# Average all-in cost over the day: half the spread of the basket + weight * half the spread of each component.
half_spreads = pd.Series({product: (orderbook.spread(book) / 2).mean() for product, book in books.items()})
cost_per_basket = {basket: half_spreads[basket] + sum(units * half_spreads[component] for component, units in recipe_.items())
                   for basket, recipe_ in recipes.items()}
print("average all-in cost per basket over the day:", {basket: round(cost, 3) for basket, cost in cost_per_basket.items()})
```

**How to read the output.** The code repeats the hand calculation from the order book and gets $-102$, $+78$ and $c = 12$. Averaged over the day, crossing every leg of one `PICNIC_BASKET1` costs 11.35 and one `PICNIC_BASKET2` costs 6.67. Compare those with the mean premiums of $-55$ and $-69$ from section 4: the discounts are several times the cost, which is only possible because nobody can redeem.

**When it breaks / common mistakes.**

- **Forgetting the weights in the cost.** The half-spread of `CROISSANTS` counts 6 times, because the AP crosses it for 6 units.
- **Using the mid instead of bid/ask.** At mids the tick-0 redemption looks like 90, while the real number is 78.
- **Thinking anyone can do this.** Only APs can create or redeem. Everyone else has to hold the two legs and wait (section 6).

### Check your understanding (section 5)

1. At tick 0, what would the creation fee $f$ have to be for redemption to stop paying?
2. Derive $\text{PnL}^{\text{redeem}}_t = -\text{premium}_t - c_t$ from the bid/ask formula.
3. If the `JAMS` spread doubled to 4, what would $c_0$ be?
4. Why does the APs' trading stop once the premium is inside the band $[-c_t, +c_t]$?
5. Why isn't the profit locked in for someone who sells a Prosperity picnic basket and buys its components?

## 6. Hedged vs unhedged basket trades

**The problem.** We can't create or redeem, so the best we can do is open the two legs when the premium is big and close them when it has shrunk. While we hold, prices move. How much of that movement do we carry, and how much does trading the components as well remove? The old IMC `index_arb` code only traded the basket (its docstring said it traded both legs; the code only sent basket orders), so this matters.

**Prerequisites:** sections 3 and 4; variance and covariance.

Two rules of variance are used below. For any random quantities $A$ and $B$ and a fixed number $a$: $\text{Var}(aA) = a^2 \, \text{Var}(A)$, and $\text{Var}(A + B) = \text{Var}(A) + \text{Var}(B) + 2\,\text{Cov}(A, B)$. **Covariance** $\text{Cov}(A, B)$ is the average of the product of the two deviations from their means, and it is 0 when $A$ and $B$ are independent.

**Building it up.**

*The price move of the ETF, split in two.* From $\text{premium}_t = P_{\text{ETF},t} - \text{NAV}_t$, move NAV to the other side: $P_{\text{ETF},t} = \text{NAV}_t + \text{premium}_t$. Subtract the same equation at $t-1$:

$$
\Delta P_{\text{ETF},t} = \Delta \text{NAV}_t + \Delta \text{premium}_t
$$

where $\Delta$ means "this row minus the previous row". So every ETF move is a move of the contents plus a move of the gap.

*Unhedged: hold $q$ ETFs and nothing else.* One row's PnL is units held times the price move (lecture 06 derives this): $\text{PnL}^{\text{unhedged}}_t = q \, \Delta P_{\text{ETF},t} = q\,(\Delta \text{NAV}_t + \Delta \text{premium}_t)$. Apply the two variance rules:

$$
\text{Var}(\text{PnL}^{\text{unhedged}}_t) = q^2 \Big[\text{Var}(\Delta \text{NAV}_t) + \text{Var}(\Delta \text{premium}_t) + 2\,\text{Cov}(\Delta \text{NAV}_t, \Delta \text{premium}_t)\Big]
$$

*Hedged: hold $q$ ETFs and $-q\,w_i$ units of every component.* The component legs earn $-q \sum_i w_i \, \Delta P_{i,t} = -q\,\Delta \text{NAV}_t$, by the NAV formula of section 3. Add the ETF leg:

$$
\text{PnL}^{\text{hedged}}_t = q\,(\Delta \text{NAV}_t + \Delta \text{premium}_t) - q\,\Delta \text{NAV}_t = q\,\Delta \text{premium}_t
$$

The NAV term cancels exactly, so

$$
\text{Var}(\text{PnL}^{\text{hedged}}_t) = q^2 \, \text{Var}(\Delta \text{premium}_t)
$$

The hedge removes $\text{Var}(\Delta \text{NAV}_t)$ (and the covariance term) from the PnL. What's left depends only on how the premium moves, which is the thing the signal is about.

*How big is $\text{Var}(\Delta \text{NAV}_t)$?* $\Delta \text{NAV}_t = \sum_i w_i \Delta P_{i,t}$. If the components move independently with step variances $\sigma_i^2$, the variance rules give $\text{Var}(\Delta \text{NAV}_t) = \sum_i w_i^2 \sigma_i^2$. On the fake data every $\sigma_i = 1$, so it is $36 + 9 + 1 = 46$ and its square root is 6.78. Real components are correlated, and the general formula is $\mathbf{w}^\top \Sigma \, \mathbf{w}$, with $\Sigma$ the covariance matrix of the component moves.

*And $\text{Var}(\Delta \text{premium}_t)$?* On the fake data the premium is an OU process (lecture 04) $x_t = \phi x_{t-1} + \varepsilon_t$ with $\phi = 0.5^{1/10} = 0.933$ and shock standard deviation 1. Then $\Delta x_t = (\phi - 1) x_{t-1} + \varepsilon_t$. The two terms are independent, and $\text{Var}(x) = \sigma^2 / (1 - \phi^2)$ (lecture 04), so $\text{Var}(\Delta x_t) = (1-\phi)^2 \sigma^2/(1-\phi^2) + \sigma^2 = 2\sigma^2/(1+\phi) = 1.035$, a standard deviation of 1.017.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $q$ | position | ETFs held (+ long, $-$ short) | $\pm 1$ |
| $\Delta P_{\text{ETF},t}$ | ETF move | $P_{\text{ETF},t} - P_{\text{ETF},t-1}$ | std 6.82 (fake) |
| $\Delta \text{NAV}_t$ | contents move | $\sum_i w_i \Delta P_{i,t}$ | std 6.78 (fake), 2.36 (`PICNIC_BASKET1`) |
| $\Delta \text{premium}_t$ | premium move | the part the trade is about | std 1.02 (fake), 3.86 (`PICNIC_BASKET1`) |
| $\sigma_i^2$ | component step variance | variance of $\Delta P_{i,t}$ | 1 (fake) |
| $\phi$ | OU persistence | share of the premium gap that survives a row | 0.933 (fake) |

### Worked example by hand

Toy table, long one premium from row 0 ($q = +1$: long 1 ETF, and for the hedged version short 6 X, 3 Y, 1 Z).

| row | $\Delta\text{ETF}$ | $\Delta\text{NAV}$ | $\Delta\text{premium}$ | unhedged PnL | hedged PnL |
|---|---|---|---|---|---|
| 1 | $177-170 = 7$ | $175-170 = 5$ | $2-0 = 2$ | 7 | 2 |
| 2 | 6 | 4 | 2 | 6 | 2 |
| 3 | 4 | 8 | $-4$ | 4 | $-4$ |
| 4 | 4 | 2 | 2 | 4 | 2 |

Totals: unhedged 21, hedged 2. The hedged total equals the premium at the end minus at the start ($2 - 0$), exactly as the formula says. The unhedged 21 is mostly the contents going up by 19, which is a market move, not the premium.

```python
toy_hedged_positions = pd.DataFrame({"X": -6.0, "Y": -3.0, "Z": -1.0, "ETF": 1.0}, index=toy.index)
toy_unhedged_positions = pd.DataFrame({"X": 0.0, "Y": 0.0, "Z": 0.0, "ETF": 1.0}, index=toy.index)
print("hedged PnL per row:  ", backtest.run_backtest(toy, toy_hedged_positions)["pnl"].tolist())
print("unhedged PnL per row:", backtest.run_backtest(toy, toy_unhedged_positions)["pnl"].tolist())

# The same split on the fake and real data: standard deviation of each kind of move, per row.
persistence = 0.5 ** (1 / 10)   # "phi" of the planted OU premium
move_sizes = {}
for name, prices_, recipe_, etf in [("fake", fake, weights, "ETF"), ("PICNIC_BASKET1", mids, recipes["PICNIC_BASKET1"], "PICNIC_BASKET1")]:
    premium_ = signals.basket_spread(prices_, recipe_, etf)
    etf_move, premium_move = prices_[etf].diff(), premium_.diff()
    nav_move = etf_move - premium_move
    move_sizes[name] = {"std of ETF move (unhedged PnL)": etf_move.std(), "std of NAV move": nav_move.std(),
                        "std of premium move (hedged PnL)": premium_move.std(),
                        "share of variance the hedge removes": 1 - premium_move.var() / etf_move.var()}
print(f"theory on the fake data: std of NAV move {np.sqrt(36 + 9 + 1):.2f}, std of premium move {np.sqrt(2 / (1 + persistence)):.3f}")
pd.DataFrame(move_sizes).round(3)
```

**How to read the output.**

- The toy rows match the hand table: hedged $0, 2, 2, -4, 2$ and unhedged $0, 7, 6, 4, 4$ (row 0 is 0 because nothing is held before row 0).
- **Fake data:** the ETF moves with standard deviation 6.82 per row, the premium with 1.02, matching the theory (6.78 and 1.017). The hedge removes 98% of the variance of the PnL per row, and what's left is the premium.
- **Real `PICNIC_BASKET1`:** the premium moves more per tick (3.86) than the contents (2.36). Over this short session the components barely moved, and most of the basket's tick-to-tick movement is its own noise, so hedging removes only about 4% of the variance here. Over a longer period the components drift further, $\text{Var}(\Delta\text{NAV})$ adds up, and an unhedged position becomes mostly a market bet.

**When it breaks / common mistakes.**

- **Trading only the ETF leg** and calling it arbitrage. Check that every component position is $-w_i$ times the ETF position on every row.
- **Hedging with the wrong weights.** Then $\Delta\text{NAV}$ doesn't cancel and the leftover is a market bet of size (true weight $-$ your weight).
- **Forgetting that the hedge is paid for.** A hedged `PICNIC_BASKET1` trade crosses the spread on 4 products instead of 1 (section 7 shows the cost).

### Check your understanding (section 6)

1. In the toy table, what is the hedged PnL from row 0 to row 3?
2. Why does the covariance term disappear from the hedged variance?
3. With independent components of step variance 1 and weights 4 and 2 (`PICNIC_BASKET2`'s recipe shape), what is $\text{Var}(\Delta\text{NAV})$?
4. Why does the hedge remove 98% of the variance on the fake data but only about 4% on the real sample?

## 7. The premium z-score and `basket_arbitrage`

**The problem.** We need a rule for when to open and close the hedged trade. A fixed threshold in price units doesn't carry over between baskets (a premium of 5 is huge for the toy basket and nothing for a 59,000 basket), and the real premium sits around $-55$, not 0. The rolling z-score fixes both: it measures the premium against its own recent average and its own recent size.

**Prerequisites:** lecture 03 (rolling z-score, `band_state_machine`), section 6.

**The formula.** With a window of $L$ rows:

$$
z_t = \frac{\text{premium}_t - m_t}{\sigma_t}, \qquad m_t = \frac{1}{L}\sum_{k=0}^{L-1} \text{premium}_{t-k}, \qquad \sigma_t = \sqrt{\frac{1}{L-1}\sum_{k=0}^{L-1} \big(\text{premium}_{t-k} - m_t\big)^2}
$$

- $L$ is the window length (`window` in the code, 200 here), counted in rows.
- $m_t$ is the rolling mean of the premium over rows $t-L+1$ to $t$, **including row $t$**. It removes any constant offset, like the $-55$ of `PICNIC_BASKET1`.
- $\sigma_t$ is the rolling standard deviation over the same rows (divided by $L-1$, the pandas default). Dividing by it turns price units into a count of recent standard deviations.
- $z_t$ has no units. $z_t = 2$ means the premium is 2 recent standard deviations above its recent mean.

Because row $t$ is inside its own window, $z_t$ can never be bigger than $(L-1)/\sqrt{L}$ in size: a single extreme value also pulls up the mean and the standard deviation. For $L = 3$ the cap is $2/\sqrt{3} = 1.155$, so an entry level of 2 would never trigger; for $L = 200$ the cap is 14.1, which doesn't matter.

**The trading rule** is `band_state_machine` from lecture 03, with entry level $z_{\text{in}}$ (`entry_z`, 2.0) and exit level $z_{\text{out}}$ (`exit_z`, 0.5). When flat and $z_t > z_{\text{in}}$, short the premium ($-1$: sell the ETF, buy the components); when flat and $z_t < -z_{\text{in}}$, go long the premium ($+1$); when short and $z_t \le z_{\text{out}}$, close; when long and $z_t \ge -z_{\text{out}}$, close; otherwise keep the previous state.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $L$ | window | rows in the rolling mean and std | 200 |
| $m_t$ | rolling mean | average premium over the last $L$ rows | about $-55$ (`PICNIC_BASKET1`) |
| $\sigma_t$ | rolling std | standard deviation over the same rows | a few price units |
| $z_t$ | z-score | $(\text{premium}_t - m_t)/\sigma_t$ | mostly between $-3$ and 3 |
| $z_{\text{in}}$, $z_{\text{out}}$ | entry, exit | band edges of the state machine | 2.0, 0.5 |

### Worked example by hand

The toy premium is $0, 2, 4, 0, 2$. Take $L = 3$, $z_{\text{in}} = 0.9$, $z_{\text{out}} = 0.5$ (low levels because of the cap at 1.155 for $L = 3$).

- Rows 0 and 1: fewer than 3 values, so $z$ is NaN and we stay flat.
- Row 2: window $(0, 2, 4)$, $m = 2$, $\sigma = \sqrt{(4 + 0 + 4)/2} = 2$, $z = (4 - 2)/2 = 1$. Flat and $1 > 0.9$: go short the premium.
- Row 3: window $(2, 4, 0)$, $m = 2$, $\sigma = 2$, $z = (0 - 2)/2 = -1$. Short and $-1 < -0.9$: flip to long.
- Row 4: window $(4, 0, 2)$, $m = 2$, $\sigma = 2$, $z = 0$. Long and $0 \ge -0.5$: close.

States: $0, 0, -1, +1, 0$. With the hedge, the X position is $-6$ times the state: $0, 0, 6, -6, 0$.

```python
toy_zscore = signals.zscore(toy_premium, window=3)
toy_state = strategies.band_state_machine(toy_zscore, entry=0.9, exit=0.5)
print("z-score:", toy_zscore.round(3).tolist())
print("state:  ", toy_state.tolist())
strategies.basket_arbitrage(toy, toy_weights, "ETF", window=3, entry_z=0.9, exit_z=0.5)
```

**The library code.** The body of `strategies.basket_arbitrage` after its input checks:

```python
premium = signals.basket_spread(prices, weights, etf_column)
premium_zscore = signals.zscore(premium, window)
etf_units = band_state_machine(premium_zscore, entry_z, exit_z) * units

positions = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
positions[etf_column] = etf_units
if hedge_components:
    for component_name, weight in weights.items():
        positions[component_name] = -weight * etf_units
```

- Line 1 is the premium of section 4, line 2 the z-score above, line 3 the state machine times the trade size (`units` ETFs per trade).
- `positions` starts as all zeros with the same rows and columns as `prices`, so every column the strategy doesn't touch is flat.
- With `hedge_components=True`, each component gets $-w_i$ times the ETF position: the hedge of section 6. With `False`, only the ETF column is filled, which is the unhedged trade.

**Synthetic data.** We trade the same signal ($L = 200$, $z_{\text{in}} = 2$, $z_{\text{out}} = 0.5$) both hedged and unhedged with zero costs, and score from row 200, after the warm-up.

```python
hedged = strategies.basket_arbitrage(fake, weights, "ETF", window=200, entry_z=2.0, exit_z=0.5, hedge_components=True)
unhedged = strategies.basket_arbitrage(fake, weights, "ETF", window=200, entry_z=2.0, exit_z=0.5, hedge_components=False)
print("hedged positions on a row in a trade:")
display(hedged[hedged["ETF"] != 0].iloc[0].to_frame())

hedged_result = backtest.run_backtest(fake, hedged, cost_bps=0)
unhedged_result = backtest.run_backtest(fake, unhedged, cost_bps=0)
pd.DataFrame({"hedged (arbitrage)": hedged_result["equity"], "unhedged (ETF only)": unhedged_result["equity"]}).plot(
    figsize=(10, 3.5), title="Same signal, zero costs")
pd.DataFrame({
    "hedged": backtest.performance_metrics(hedged_result["pnl"].iloc[200:]),
    "unhedged": backtest.performance_metrics(unhedged_result["pnl"].iloc[200:]),
}).loc[["total_pnl", "std_pnl", "sharpe", "max_drawdown"]].round(2)
```

**How to read the output.** The first trade is long the premium: $+1$ ETF, $-6$ X, $-3$ Y, $-1$ Z. The hedged version makes 93.07 with a standard deviation of PnL per row (`std_pnl`) of 0.46 and a Sharpe of 1.78. The unhedged version loses 27.02 with `std_pnl` 3.15, a Sharpe of $-0.08$ and a worst fall from a peak (`max_drawdown`) of 128.10. Both versions have the same entries and exits, so the difference is the $\text{Var}(\Delta\text{NAV})$ term of section 6. The unhedged result could just as easily have been positive on another seed, because it's driven by the market.

**Real data.** We run both Prosperity baskets, hedged and ETF only, at 0 and 1 bp of cost (1 bp is about what crossing the spread costs here, lecture 06). Tick data has no trading year, so the Sharpe is per Prosperity day (`periods_per_year=10_000` ticks).

```python
results_by_setup = {}
for basket, recipe in recipes.items():
    columns = [basket, *recipe]
    for hedge_components in (True, False):
        basket_positions = strategies.basket_arbitrage(mids[columns], recipe, basket, window=200,
                                                       hedge_components=hedge_components)
        for cost_bps in (0, 1):
            pnl = backtest.run_backtest(mids[columns], basket_positions, cost_bps=cost_bps)["pnl"].iloc[200:]
            setup = (basket, "hedged" if hedge_components else "ETF only", f"{cost_bps} bp")
            results_by_setup[setup] = {
                "total_pnl": pnl.sum(), "std_pnl": pnl.std(), "sharpe (daily)": backtest.performance_metrics(pnl, 10_000)["sharpe"]}
hedged_trade_value = mids["PICNIC_BASKET1"].mean() + real_nav.mean()
print(f"value crossed per hedged PICNIC_BASKET1 trade: {hedged_trade_value:,.0f}   1 bp of that: {hedged_trade_value / 10_000:.2f}")
pd.DataFrame(results_by_setup).T.round(2)
```

**How to read the output.**

- `PICNIC_BASKET1` hedged makes 173 at zero cost and loses 147 at 1 bp. One hedged trade crosses about 118,500 of value (the basket plus its contents), so 1 bp is about 11.85 every time the position opens, closes or flips, and the premium doesn't move enough between entry and exit to pay for that.
- The "ETF only" version is about break-even at 1 bp (5.59) only because it pays for 1 leg instead of 4. It's the unhedged directional bet from section 6.
- `PICNIC_BASKET2` doesn't make money even at zero cost ($-1$ hedged).
- `std_pnl` is about the same hedged (2.54) and ETF only (2.62). Section 6 predicted this: on this sample the hedge removes only about 4% of the variance.
- Also, $L = 200$ was not chosen on separate data, so lecture 07 checks it out of sample and the edge does not survive.

**When it breaks / common mistakes.**

- **Trusting the z-score on a premium that isn't stationary.** On `PICNIC_BASKET1` (ADF p 0.72) the rolling mean just follows the premium around, and $z$ measures distance from where the premium was recently, not from a fair value.
- **A window too short for the entry level.** $|z_t| \le (L-1)/\sqrt{L}$, so tiny windows can never reach $z_{\text{in}} = 2$ ($L$ must be at least 6).
- **Scoring the warm-up.** The first $L - 1$ rows have no z-score and are flat, so score from row $L$ on.

### Check your understanding (section 7)

1. Why does the rolling mean $m_t$ make the $-55$ offset of `PICNIC_BASKET1` harmless for the signal?
2. With $L = 4$, what is the largest possible $|z_t|$?
3. The z-score at the last three rows is $2.3, 1.1, 0.4$, starting flat, with $z_{\text{in}} = 2$, $z_{\text{out}} = 0.5$. What are the states?
4. Why does the hedged `PICNIC_BASKET1` trade pay more in costs than the ETF-only one?

## 8. Cost bands and `creation_redemption_arbitrage`

**The problem.** The z-score's centre $m_t$ moves with the premium. For a real ETF that's wrong, because NAV is a hard fair value, the premium should be 0, and section 5 says exactly how far it can go before an AP steps in. So the natural trigger is the premium itself against the fixed band $[-c, +c]$, in price units.

**Prerequisites:** sections 1, 5 and 7.

**The rule.** Let $\pi_0$ be the premium you consider fair (`fair_premium`, 0 for a perfect basket) and $c$ the cost (`creation_cost`). Trade the **mispricing** $\text{premium}_t - \pi_0$ with the state machine, entry level $c$ and exit level 0:

- flat and mispricing $> c$: short the premium (sell the ETF, buy the components);
- flat and mispricing $< -c$: long the premium;
- in a trade: hold until the mispricing crosses back to 0 (converged to fair value), or flips past the other edge.

This is a **simplified** model of the AP's trade. Nobody in our data can create or redeem, so instead of converting straight away we hold the hedged position until the premium converges. A real AP doesn't wait.

**Cost per unit traded.** `creation_cost` is the cost of a full round trip (in and out) for one ETF and its components. Opening 1 unit and closing it later trades 2 units in total, so each unit traded pays $c/2$:

$$
\text{PnL after cost} = \text{PnL before cost} - \frac{c}{2} \sum_t |q_t - q_{t-1}|
$$

where $q_t$ is the ETF position and $\sum_t |q_t - q_{t-1}|$ counts the ETF units bought or sold (opening 1 = 1, closing 1 = 1, flipping from $+1$ to $-1$ = 2).

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $c$ | creation cost | all-in round-trip cost per ETF, price units | 0.5 to 5 (fake). The real-data run passes 11.35 for `PICNIC_BASKET1`, which is the one-way cost $c_t$ of section 5 (see the last common mistake) |
| $\pi_0$ | fair premium | premium with no mispricing | 0, or a training mean |
| $q_t$ | ETF position | $+1$, 0 or $-1$ ETFs | |

### Worked example by hand

Premium $0, 3, 1, -0.5, -3$ with $c = 2$ and $\pi_0 = 0$. Row 1: $3 > 2$, go short. Row 2: $1 > 0$, still short. Row 3: $-0.5 \le 0$, close. Row 4: $-3 < -2$, go long. States: $0, -1, -1, 0, +1$. ETF units traded: $1 + 0 + 1 + 1 = 3$, so the cost is $3 \times 2/2 = 3$.

```python
band_toy_premium = pd.Series([0.0, 3.0, 1.0, -0.5, -3.0])
band_toy_state = strategies.band_state_machine(band_toy_premium, entry=2.0, exit=0.0)
print("state:", band_toy_state.tolist(), "  ETF units traded:", band_toy_state.diff().fillna(band_toy_state).abs().sum())
```

**The library code.** After the input checks, `strategies.creation_redemption_arbitrage` is:

```python
premium = signals.basket_spread(prices, weights, etf_column)
mispricing = premium - fair_premium
etf_units = band_state_machine(mispricing, entry=creation_cost, exit=0.0) * units
positions = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
positions[etf_column] = etf_units
for component_name, weight in weights.items():
    positions[component_name] = -weight * etf_units
```

The same shape as `basket_arbitrage`, with two changes: the score is the mispricing in price units instead of a z-score, and the components are always hedged, because the AP's trade always has both legs.

**Synthetic data.** The planted premium has mean 0 and standard deviation 2.82. We try five costs and charge each one with the formula above.

```python
cost_rows = {}
for creation_cost in [0.5, 1.0, 2.0, 3.0, 5.0]:
    creation_positions = strategies.creation_redemption_arbitrage(fake, weights, "ETF", creation_cost=creation_cost)
    pnl = backtest.run_backtest(fake, creation_positions)["pnl"]
    # ETF units bought or sold on each row (opening 1 = 1, closing 1 = 1, flipping from +1 to -1 = 2).
    etf_units_traded = creation_positions["ETF"].diff().fillna(creation_positions["ETF"]).abs().sum()
    # creation_cost is per round trip (in AND out), so each unit traded pays half of it.
    cost_paid = creation_cost * etf_units_traded / 2
    cost_rows[creation_cost] = {"rows in a trade": (creation_positions["ETF"] != 0).mean(),
                                "ETF units traded": etf_units_traded,
                                "PnL before cost": pnl.sum(), "PnL after paying the cost": pnl.sum() - cost_paid}
pd.DataFrame(cost_rows).T.rename_axis("creation cost").round(2)
```

```python
creation_cost = 2.0
creation_positions = strategies.creation_redemption_arbitrage(fake, weights, "ETF", creation_cost=creation_cost)
figure, chart = plt.subplots(figsize=(10, 3.2))
premium.iloc[:500].plot(ax=chart, color="k", lw=0.7, label="premium")
for level in (-creation_cost, creation_cost):
    chart.axhline(level, color="tab:red", ls="--", lw=0.8)
(creation_positions["ETF"].iloc[:500] * 3).plot(ax=chart, drawstyle="steps-post", alpha=0.6, label="ETF position (x3 to see it)")
chart.legend(loc="upper right"); chart.set_title("Premium vs the cost band (first 500 rows)");
```

**How to read the output.** Check the first row of the table with the formula: $266.34 - 0.5 \times 311 / 2 = 188.59$. The cheaper the cost, the tighter the band you can afford, the more trades you get, and the more you keep after paying for them. At a cost of 0.5 the strategy trades 311 ETF units and keeps 188.59; at a cost of 5 the premium (standard deviation under 3) only gets past the band now and then: 38 ETF units traded over 2,000 rows and 25.17 kept, the smallest profit of the lot. The same holds on real ETFs: whoever has the lowest cost (the APs) trades the premium back inside their band, and anyone with higher costs finds nothing left outside theirs.

**Real data: the offset trap.** The `PICNIC_BASKET1` premium averages about $-55$ and sits outside a $\pm 11.35$ band around 0 on over 90% of ticks. With the default $\pi_0 = 0$ the strategy treats the basket as cheap almost all the time, which is the one-sided trap the old IMC pair trade fell into. Measuring $\pi_0$ on a training window is the obvious fix, but it only helps if the offset stays put. We fit on the first half of the day (lecture 07's `train_test_split_time`, which never shuffles) and trade the second half at 1 bp, with $c$ = the average all-in cost from section 5.

```python
basket, recipe = "PICNIC_BASKET1", recipes["PICNIC_BASKET1"]
columns = [basket, *recipe]
band_cost = cost_per_basket[basket]
basket_premium = signals.basket_spread(mids, recipe, basket)
print(f"share of ticks outside +-{band_cost:.2f} around 0: {(basket_premium.abs() > band_cost).mean():.1%}")

train_mids, test_mids = validation.train_test_split_time(mids[columns], train_frac=0.5)
train_offset = signals.basket_spread(train_mids, recipe, basket).mean()
test_offset = signals.basket_spread(test_mids, recipe, basket).mean()
print(f"mean premium, first half: {train_offset:.1f}   second half: {test_offset:.1f}")

offset_rows = {}
for label, offset in [("fair_premium = 0", 0.0), (f"fair_premium = train mean ({train_offset:.1f})", train_offset)]:
    creation_positions = strategies.creation_redemption_arbitrage(test_mids, recipe, basket, creation_cost=band_cost,
                                                                  fair_premium=offset)
    pnl = backtest.run_backtest(test_mids, creation_positions, cost_bps=1)["pnl"]
    offset_rows[label] = {"share of ticks long the basket": (creation_positions[basket] > 0).mean(),
                          "share short": (creation_positions[basket] < 0).mean(), "test PnL at 1 bp": pnl.sum()}
pd.DataFrame(offset_rows).T.round(3)
```

**How to read the output.** Both lose. With $\pi_0 = 0$ the strategy is in a position on 94% of the test ticks (58% long, 36% short) and loses 33.94. With the training mean ($-87.4$) it's worse: in the second half the premium averages $-22.5$, well above that old level, so the strategy is short the basket 85% of the time, waiting for a return to a level that has moved on, and loses 140.93. The offset itself drifted, and no fixed $\pi_0$ fixes that. There is no real arbitrage here, because you can't create or redeem picnic baskets, so nothing forces the premium back.

**When it breaks / common mistakes.**

- **Leaving $\pi_0 = 0$ when the premium has an offset.** The strategy holds one side forever, which makes it a directional bet.
- **Fitting $\pi_0$ on all the data.** That uses the test period to set the level (lecture 07). Fit on training data only.
- **Using the one-way cost as the round-trip cost.** We used the AP's one-way cost $c$ (11.35) as the band. A position trader crosses in and out, which costs about twice that, so the real picture is worse, not better.

### Check your understanding (section 8)

1. Why is the exit level 0 here, while `basket_arbitrage` exits at $|z| \le 0.5$?
2. At a cost of 2.0 the table shows 154 ETF units traded and 248.57 before cost. Compute the PnL after cost.
3. Why did fitting $\pi_0$ on the first half make the result worse instead of better?

## 9. Rebuilding the Algothon `ALGO` index

**The problem.** The Algothon panel has 51 columns: 50 stocks and `ALGO`. If `ALGO` is a basket of the other 50, we need its weights before we can compute a premium, and nobody published a recipe, but the data itself can tell us.

**Prerequisites:** section 3 (NAV as a weighted sum).

**Building it up.** The hypothesis: on day 0, `ALGO` put the same money into each of the 50 stocks, bought a fixed number of shares of each, and never changed them.

*Money per stock.* $\text{ALGO}_0$ is the index level on day 0 (100). Split equally over 50 stocks, each gets $\text{ALGO}_0 / 50 = 2$.

*Shares per stock.* Money divided by price on day 0:

$$
n_i = \frac{\text{ALGO}_0 / 50}{P_{i,0}}
$$

*The index every later day* is then the NAV of section 3 with weights $n_i$:

$$
\text{ALGO}_t = \sum_{i=1}^{50} n_i \, P_{i,t}
$$

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $\text{ALGO}_0$ | starting level | index value on day 0 | 100 |
| $P_{i,0}$ | day-0 price | stock $i$'s price on day 0 | 10.86 to 290.79 |
| $n_i$ | shares | fixed units of stock $i$ in the index | $2 / P_{i,0}$, from 0.007 to 0.18 |
| $\text{ALGO}_t$ | index level | $\sum_i n_i P_{i,t}$ | starts at 100 |

**Worked example by hand.** A 2-stock index starting at 100, prices 10 and 40 on day 0. Money per stock: $100/2 = 50$. Shares: $50/10 = 5$ and $50/40 = 1.25$. On day 1 the prices are 11 and 38, so the index is $5 \times 11 + 1.25 \times 38 = 55 + 47.5 = 102.5$.

**Nearest related concept:** NAV from section 3, which is the same weighted sum. The difference is that for `PICNIC_BASKET1` the weights are published, while here we derive them from one day of prices, then test the derivation on the other 499 days. A second, independent check is a regression of `ALGO` on all 50 stocks (the $N$-asset version of the hedge-ratio regression of lecture 03).

```python
two_stock_shares = (100 / 2) / pd.Series([10.0, 40.0])
print("2-stock check:", (two_stock_shares * pd.Series([11.0, 38.0])).sum())

panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv")
stocks = panel.drop(columns="ALGO")

dollars_per_stock = panel["ALGO"].iloc[0] / stocks.shape[1]
algo_shares = dollars_per_stock / stocks.iloc[0]          # uses day 0 only
rebuilt = stocks @ algo_shares                            # sum of shares * price, every day
algo_premium = signals.basket_spread(panel, algo_shares.to_dict(), "ALGO")

print(f"biggest |ALGO - rebuilt| over 500 days: {algo_premium.abs().max():.4f}   (prices are quoted to 0.01)")

# Second check, without knowing the recipe: regress ALGO on all 50 stocks over the first 350 days.
fitted_shares, *_ = np.linalg.lstsq(stocks.iloc[:350].to_numpy(), panel["ALGO"].iloc[:350].to_numpy(), rcond=None)
print(f"biggest gap between regression shares and day-0 shares: {np.abs(fitted_shares - algo_shares.to_numpy()).max():.5f}")
algo_premium.plot(figsize=(10, 2.8), lw=0.7, title="ALGO premium over its rebuilt basket");
```

**The code, line by line.**

- `dollars_per_stock = panel["ALGO"].iloc[0] / stocks.shape[1]` is $\text{ALGO}_0 / 50$; `stocks.shape[1]` is the number of columns.
- `algo_shares = dollars_per_stock / stocks.iloc[0]` divides that number by every day-0 price at once: the 50 values of $n_i$.
- `stocks @ algo_shares` is the matrix product of the (500 days $\times$ 50 stocks) price table with the 50 shares: one $\sum_i n_i P_{i,t}$ per day.
- `np.linalg.lstsq` solves the least-squares regression of `ALGO` on the 50 stock columns with no intercept, on days 0 to 349 only.

**How to read the output.** The 2-stock check gives 102.5. The rebuilt index matches `ALGO` to within 0.0076 on every one of the 500 days, less than one price tick (0.01), and the regression finds the same shares to within 0.00083. The premium is rounding noise around 0.

So is there an arbitrage? Even if crossing the spread cost only one tick (0.01) per index unit:

```python
algo_trades = strategies.creation_redemption_arbitrage(panel, algo_shares.to_dict(), "ALGO", creation_cost=0.01)
print("rows with a position:", int((algo_trades["ALGO"] != 0).sum()))
```

The rule makes zero trades, because `ALGO` is computed from its components with no fees, no timing gap and no creation cost, so its price can't drift away from them. A real ETF has a real (small) premium because of exactly those frictions: management fees, the ETF and its stocks trading at slightly different times or on different exchanges, and the cost of creating and redeeming. Basket arbitrage comes from those frictions, not from the formula.

**When it breaks / common mistakes.**

- **An index that rebalances.** If the shares are reset every month, day-0 shares only work until the first reset. Refit after each one.
- **Regressing price levels with an intercept and many stocks on few days.** With 50 stocks and fewer than 50 days the regression has more unknowns than equations and any answer fits.

### Check your understanding (section 9)

1. In the 2-stock example, what is the index on a day when both prices are back at 10 and 40?
2. A stock with a day-0 price of 25: how many shares of it does `ALGO` hold?
3. Why does a maximum gap of 0.0076 count as "matches exactly"?

## 10. Market making: inventory risk and the skew

**The problem.** A product with a clear fair value can also be traded without a signal: post a buy price (a **bid**) just below fair value and a sell price (an **ask**) just above, and earn the gap when both get filled. A trader who does this is a **market maker**. The risk is that fills come in on one side for a while, and the trader ends up with a large position (**inventory**) exposed to the next price move. We derive how to shift the quotes to control that.

**Prerequisites:** lecture 01 (order book, bid, ask, spread), the variance rules of section 6.

**Building it up.**

*Step 1: symmetric quotes.* With fair value $F_t$ and **half-spread** $h$, quote bid $F_t - h$ and ask $F_t + h$. If one buy fill and one sell fill happen at these prices, the trader ends flat and has earned $2h$.

*Step 2: inventory risk.* Fills don't come in pairs. Holding $q_t$ units while the fair value moves by $\Delta F$ (mean 0, variance $\sigma^2$ per step), the PnL of the inventory over one step is $q_t \, \Delta F$, so its variance is $q_t^2 \sigma^2$ (the rule $\text{Var}(aA) = a^2\text{Var}(A)$). Risk grows with the square of the inventory. On `DJEMBES` the mid moves with a standard deviation of 0.77 per tick, so holding 30 units has a standard deviation of $30 \times 0.77 \approx 23$ per tick, against a quote earning 0.5 per fill.

*Step 3: what the inventory is worth to the trader.* Score a position by its expected value minus a penalty on its variance (the **mean-variance** score):

$$
U(q) = q\,F_t - \frac{\gamma}{2}\, q^2 \sigma^2
$$

$\gamma$ is the **risk aversion**: how much expected value the trader gives up per unit of variance. The first term is the inventory at fair value, the second the cost of its risk.

*Step 4: the reservation price.* The **reservation price** $r_t$ is the price at which buying one more unit leaves the score unchanged: the value of a marginal unit. Differentiate $U$ with respect to $q$:

$$
r_t = \frac{dU}{dq} = F_t - \gamma \sigma^2 q_t
$$

(the derivative of $qF_t$ is $F_t$; the derivative of $\frac{\gamma}{2}q^2\sigma^2$ is $\gamma q \sigma^2$). Long inventory ($q_t > 0$) lowers the price at which the trader values one more unit; short inventory raises it.

*Step 5: quote around the reservation price.* Put the bid and ask $h$ either side of $r_t$ instead of $F_t$, and write $k = \gamma\sigma^2$:

$$
\text{bid}_t = F_t - h - k\, q_t, \qquad \text{ask}_t = F_t + h - k\, q_t
$$

Both quotes move by $-k q_t$. When long, both move down: the ask gets closer to the market and is hit more often (the trader sells), and the bid moves away (the trader buys less). When short, both move up. This is the **inventory skew**. Steps 3 to 5 are the simplified core of the Avellaneda-Stoikov model; the full model also sets $h$ from the order flow and scales $\sigma^2$ by the time left.

*Step 6: the library's default $k$.* `strategies.inventory_skewed_quotes` doesn't ask for $\gamma$. It sets $k$ so that at the position limit $q_{\max}$ the ask sits exactly on fair value: $F_t + h - k\,q_{\max} = F_t$, so $k = h / q_{\max}$. At the full long limit the trader is willing to sell at fair value just to cut inventory.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $F_t$ | fair value | what the asset is worth now (the mid) | 100 (example), 13,493.5 (`DJEMBES`) |
| $h$ | half-spread | distance from fair value to each quote when flat | 2 (example), 0.5 (simulation) |
| $q_t$ | inventory | units held, + long, $-$ short | $-50$ to 50 |
| $q_{\max}$ | position limit | most units allowed either way | 50 |
| $\sigma^2$ | variance of $\Delta F$ | per-step variance of the fair value | $0.77^2$ (`DJEMBES`) |
| $\gamma$ | risk aversion | value given up per unit of variance | implied by $k$ |
| $r_t$ | reservation price | $F_t - \gamma\sigma^2 q_t$ | |
| $k$ | skew per unit | $\gamma\sigma^2$, default $h/q_{\max}$ | 0.04 (example), 0.01 (simulation) |

**Nearest related concept:** the position limit of lecture 06 (`max_position`). Both control inventory. The limit is a hard cap that clips the position; the skew is a continuous adjustment that makes trades towards flat more likely long before the cap is reached.

### Worked example by hand

$F = 100$, $h = 2$, $q_{\max} = 50$, so $k = 2/50 = 0.04$. At $q = 25$: bid $= 100 - 2 - 0.04 \times 25 = 97$, ask $= 100 + 2 - 1 = 101$. At $q = 50$: bid 96, ask 100 (on fair value). At $q = -50$: bid 100, ask 104.

```python
fair_value = pd.Series([100.0] * 5)
example_positions = pd.Series([-50.0, -25.0, 0.0, 25.0, 50.0])
quotes = strategies.inventory_skewed_quotes(fair_value, example_positions, max_position=50, half_spread=2.0)
quotes.insert(0, "position", example_positions)
quotes
```

The table matches the hand calculation. The library body is the formula of step 5:

```python
if skew_per_unit is None:
    skew_per_unit = half_spread / max_position
skew = skew_per_unit * position
return pd.DataFrame({"bid_quote": fair_value - half_spread - skew, "ask_quote": fair_value + half_spread - skew}, ...)
```

**Simulating it on real data.** Market making doesn't fit the "target positions" shape of `run_backtest`: other traders decide when you trade, by hitting your quotes. So `strategies.simulate_market_making` steps through time with a loop and a simple **fill model** (the rule that decides when a quote is executed): the quotes set at tick $t$ rest until tick $t+1$. If the best ask at $t+1$ is at or below your bid, you buy `order_size` at your bid; if the best bid at $t+1$ is at or above your ask, you sell at your ask; never past $\pm q_{\max}$. Equity is cash plus the inventory valued at the mid (**marked to market**). We run it on `CROISSANTS` and `DJEMBES` with $h = 0.5$, $q_{\max} = 50$ and fills of 5 units.

```python
market_making_rows = {}
figure, chart = plt.subplots(figsize=(10, 3))
for product in ["CROISSANTS", "DJEMBES"]:
    book = books[product]
    simulation = strategies.simulate_market_making(book, orderbook.mid_price(book), max_position=50, half_spread=0.5, order_size=5)
    simulation["equity"].plot(ax=chart, label=product)
    market_making_rows[product] = {"fills": int((simulation["bought"] + simulation["sold"] > 0).sum()),
                        "final equity": simulation["equity"].iloc[-1], "biggest |position|": simulation["position"].abs().max(),
                        "std of mid move per tick": orderbook.mid_price(book).diff().std()}
chart.legend(); chart.set_title("Market-making equity (simple fill model)")
pd.DataFrame(market_making_rows).T.round(2)
```

**How to read the output.** It loses on both: $-2.75$ on `CROISSANTS` after 43 fills, and $-1902.25$ on `DJEMBES` after 338 fills, with inventory up to 30 units. The fill model says why. Quotes at $F_t \pm 0.5$ sit on or inside the best prices, and they only get filled here when the market moves through them: your bid fills because the price just dropped, your ask fills because it just rose. Every fill is on the wrong side of the move that caused it. That is **adverse selection**, and it's the main risk a market maker faces. The skew limits inventory; it does nothing about adverse selection.

> ⚠️ **This simulator is a sketch.** It's optimistic (you're always first in the queue at your price, no latency, full size every time) and pessimistic (it ignores the market orders that would hit your quote while the book stands still, which is where most real market-making profit comes from). With the exchange's list of trades you can build a better fill model. The full theory of optimal quotes is Avellaneda-Stoikov and GLFT (Gueant-Lehalle-Fernandez-Tapia).

**When it breaks / common mistakes.**

- **Believing a market-making backtest.** The PnL comes straight from the fill model, so state the fill model.
- **A lagging fair value.** If $F_t$ lags a fast move, both quotes are on the wrong side and the skew doesn't help.
- **No tick rounding.** Real quotes must sit on the tick grid. Round the bid down and the ask up.

### Check your understanding (section 10)

1. With $h = 1$ and $q_{\max} = 20$, what are the quotes around $F = 50$ at $q = -10$?
2. Why does inventory risk grow with $q^2$ and not with $q$?
3. In the derivation, what does a larger $\gamma$ do to the skew?
4. Why does this fill model produce adverse selection on every fill?

## Common mistakes (all sections)

- **Trading only the ETF leg.** Without the components it's a directional bet. Check every component has a position of $-w_i$ times the ETF position.
- **Wrong weights.** Use the published recipe (or rebuild it like `ALGO`), not a regression with $R^2$ of 0.04.
- **Assuming the premium reverts to 0.** Measure the offset on training data and test the premium for stationarity before trading it.
- **Forgetting costs on every leg.** A hedged basket trade pays the spread on 1 + (number of components) assets.
- **Believing a market-making backtest.** Be explicit about the fill model.

## Summary

- The basic trade: when an ETF costs more than its contents by more than the all-in cost, an AP buys the components, swaps them for a new share and sells it (creation). When it costs less, the AP buys the share, swaps it for the components and sells them (redemption). Either way the AP ends with cash and no position.
- NAV is the weighted sum $\sum_i w_i P_{i,t}$ with the weights in units; the premium is $P_{\text{ETF},t} - \text{NAV}_t$.
- Creation and redemption let an AP lock in $|\text{premium}_t| - c_t$ with $c_t = s_{\text{ETF},t} + \sum_i w_i s_{i,t} + f$, which keeps a real ETF's premium inside $[-c, +c]$.
- Hedging every component cancels $\Delta\text{NAV}$ exactly, so the hedged PnL is $q\,\Delta\text{premium}_t$. On the fake data that removes 98% of the variance; on the short real sample only about 4%.
- The z-score trigger handles offsets and scale; the cost band uses the hard fair value. On fake data with a planted premium both work.
- On the Prosperity baskets nothing works after costs: the premium isn't stationary (ADF p 0.72), `PICNIC_BASKET1` hedged goes from 173 at 0 bp to $-147$ at 1 bp, and the offset drifts between halves of the day ($-87.4$ to $-22.5$). No creation or redemption means nothing pulls it back.
- `ALGO` is rebuilt exactly from day-0 shares, so it has no premium to trade.
- Market-making quotes shift by $-k q_t$, derived from the reservation price $F_t - \gamma\sigma^2 q_t$; with a simple fill model on real data it loses to adverse selection.

## Answers

**Section 1.** (1) Redeem. Buy 1 ETF share at 164, hand it to the issuer for 6 X, 3 Y and 1 Z, sell those for 170. The gap is 6 and the cost 2, so the profit is 4 per share. (2) Nothing. The gap is 1.5 and the cost is 2, so creating would lose 0.5. (3) After step 3 the AP holds no ETF shares and no components, so there is nothing left whose price could move. (4) Step 2, the swap. The trader can buy the components and sell the ETF, but then holds both positions until the gap closes by itself, so the profit is not fixed and the gap can widen first.

**Section 2.** (1) $4 \times 4321.5 + 2 \times 6632 = 17286 + 13264 = 30550$. (2) A creation/redemption mechanism with an issuer: some traders can swap ETF shares for the components and back. (3) A pair spread $A_t - \beta B_t$ is the premium of "basket" $A$ with one component $B$ of weight $\beta$.

**Section 3.** (1) $6 \times 13 + 3 \times 22 + 50 = 78 + 66 + 50 = 194$. (2) Units stay fixed as prices move; money weights change every tick and would need constant rebalancing. (3) $6 \times 2 + 3 \times (-1) = 9$.

**Section 4.** (1) A premium of 1, which is $1/100 \times 10\,000 = 100$ bp. (2) NAV went up by 8 (from 179 to 187), more than the ETF's 4, so the gap shrank by 4. (3) Nothing positive: we can't reject a random walk. It doesn't prove the premium is a random walk either; the test just finds no evidence of reversion.

**Section 5.** (1) Redemption earns 78 before the fee, so a fee of 78 or more stops it. (2) $\sum_i w_i (P_{i,t} - s_{i,t}) - (P_{\text{ETF},t} + s_{\text{ETF},t}) - f = -(P_{\text{ETF},t} - \sum_i w_i P_{i,t}) - (s_{\text{ETF},t} + \sum_i w_i s_{i,t} + f) = -\text{premium}_t - c_t$. (3) The `JAMS` half-spread becomes 2, so $c_0 = 5.5 + 3 + 3 \times 2 + 0.5 = 15$. (4) Inside the band the premium captured is smaller than the cost, so every such trade loses. (5) Nobody can convert components into baskets, so the trader holds two opposite legs and has to wait for the premium to shrink by itself.

**Section 6.** (1) $\text{premium}_3 - \text{premium}_0 = 0 - 0 = 0$ (rows: $2 + 2 - 4$). (2) The hedged PnL contains no $\Delta\text{NAV}$ term at all, so there is nothing for it to covary with. (3) $4^2 + 2^2 = 20$. (4) On the fake data the components are random walks with big moves and the premium moves little; on the real 2,000 ticks the components barely move and the basket's own noise dominates.

**Section 7.** (1) $z_t$ subtracts $m_t$, which already contains the offset, so a constant $-55$ cancels. (2) $(4-1)/\sqrt{4} = 1.5$. (3) Short ($2.3 > 2$), still short ($1.1 > 0.5$), closed ($0.4 \le 0.5$): $-1, -1, 0$. (4) Each entry and exit crosses the spread on 4 products worth about 118,500 in total, instead of one basket worth about 59,200.

**Section 8.** (1) The fair value is known (0, or $\pi_0$), so the trade is done when the premium gets back to it; the z-score's centre is only a recent average, so a band around it is used instead. (2) $248.57 - 2 \times 154/2 = 94.57$. (3) The offset moved: the first-half mean was $-87.4$ and the second-half mean $-22.5$, so the strategy kept betting on a return to a level the premium had left.

**Section 9.** (1) $5 \times 10 + 1.25 \times 40 = 100$. (2) $2 / 25 = 0.08$ shares. (3) Prices are quoted to 0.01, so any gap below one tick is rounding.

**Section 10.** (1) $k = 1/20 = 0.05$, skew $= 0.05 \times (-10) = -0.5$, so bid $= 50 - 1 + 0.5 = 49.5$, ask $= 50 + 1 + 0.5 = 51.5$. (2) The inventory PnL is $q\,\Delta F$ and $\text{Var}(q\,\Delta F) = q^2\sigma^2$. (3) $k = \gamma\sigma^2$ grows, so the quotes move further per unit held and inventory is pushed back towards 0 harder. (4) A quote only fills when the best price moves through it, so every buy happens right after a fall and every sell right after a rise.

Next: lecture 06, Backtesting.