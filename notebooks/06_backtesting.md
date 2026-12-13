# 06 · Backtesting

A **backtest** replays a strategy on old prices and works out what it would have made. Every result in lectures 03, 04, 05 and 07 is a backtest, so this lecture takes the accounting apart line by line: how positions become trades, how a held position earns money, why the position is shifted by one row, what costs and position limits do, and how each performance number is computed. One misaligned row is enough to turn a losing strategy into a "Sharpe 10" one, and the lecture shows that happening.

## What you'll be able to do after this lecture

- Tell a target position from a trade, and compute the trades from a column of positions.
- Derive the PnL booking rule $\text{PnL}_t = q_{t-1}(p_t - p_{t-1})$ from the value of a cash-plus-units account.
- Explain why positions are shifted by one row, and spot a backtest that skips the shift.
- Compute costs in basis points, turnover, and the effect of a position limit, by hand and with `backtest.run_backtest`.
- Compute total PnL, the Sharpe ratio (with the $\sqrt{252}$ annualisation derived), max drawdown, turnover and hit rate, and say which values should worry you.
- Use the perfect-foresight ceiling as a scale for a strategy's PnL.

## What you need first

- Lecture 00b: pandas `shift`, `diff`, `cumsum`.
- Lecture 03: the spread of a pair, the rolling z-score and the enter/hold/exit rule.
- Lecture 05: what a basket premium is (only for the real-data section at the end).
- Mean, variance and standard deviation of a list of numbers.

## The sections

1. Positions vs trades
2. Booking PnL: $\text{PnL}_t = q_{t-1}(p_t - p_{t-1})$
3. Why positions shift by one row (look-ahead)
4. Costs in basis points
5. Position limits
6. The equity curve, on a strategy with a planted edge
7. The metrics, one formula each
8. The perfect-foresight ceiling
9. Real data: the Prosperity basket

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from systematic import backtest, data, orderbook, signals

%matplotlib inline
```

## 1. Positions vs trades

**The problem.** A strategy function (lecture 03's pair trade, lecture 05's `basket_arbitrage`) returns a table of numbers like $+1, +2, -1$. Those numbers can mean two different things: "hold this many units" or "buy this many units now". Mix them up and every PnL number after that is wrong.

**Prerequisites:** lecture 00b (`diff`).

**Building it up.**

*The position.* The **position** $q_t$ at row $t$ is the number of units of an asset held after any trading at row $t$. It's signed: $q_t = +2$ means 2 units **long** (you own them and gain when the price rises), $q_t = -1$ means 1 unit **short** (you sold a unit you borrowed, and gain when the price falls), $q_t = 0$ means **flat**. Every strategy in this library returns **target positions**: the $q_t$ it wants to hold, one per row, in the same shape as the prices.

*The trade.* The **trade** at row $t$ is the change in position needed to get from the old position to the new one:

$$
\Delta q_t = q_t - q_{t-1}, \qquad q_{-1} = 0
$$

- $\Delta q_t > 0$ means buying $\Delta q_t$ units, $\Delta q_t < 0$ selling.
- $q_{-1} = 0$ says the account starts flat before the first row, so the first trade is the first target itself.
- $|\Delta q_t|$, the size of the trade with its sign dropped, is what costs are charged on (section 4).

*Why strategies return positions and not trades.* A position is a **state**: if a row is lost or a fill is missed, the next row's target still says where the account should be, and the trade is recomputed from it. A list of trades has to be applied in full and in order; one missed trade leaves every later position off by that amount.

**Nearest related concept:** the state of `band_state_machine` from lecture 03. The state ($+1$, 0, $-1$) is a position in units of "spreads"; the trades are the jumps of that state. They're the same object: a position column is a state column scaled by the trade size.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $t$ | row | time index, one per price | 0 to 1,999 |
| $q_t$ | position | units held after trading at row $t$ | $-1$ to $+2$ (example) |
| $\Delta q_t$ | trade | $q_t - q_{t-1}$, units bought ($+$) or sold ($-$) | $-3$ to $+1$ (example) |

### Worked example by hand

Targets $q = 1, 2, -1, -1, 0$ over five rows.

| row | $q_t$ | $q_{t-1}$ | $\Delta q_t$ | what happens |
|---|---|---|---|---|
| 0 | 1 | 0 | $+1$ | buy 1 |
| 1 | 2 | 1 | $+1$ | buy 1 more |
| 2 | $-1$ | 2 | $-3$ | sell 3: 2 to close the long, 1 more to go short |
| 3 | $-1$ | $-1$ | 0 | nothing |
| 4 | 0 | $-1$ | $+1$ | buy 1 back, flat |

Units traded in total: $1 + 1 + 3 + 0 + 1 = 6$.

```python
targets = pd.Series([1.0, 2.0, -1.0, -1.0, 0.0])
# Trade = new position - old position. diff() leaves row 0 as NaN; before row 0 we were flat,
# so the first trade is the first target itself.
trades = targets.diff().fillna(targets.iloc[0])
print("trades:", trades.tolist(), "  units traded in total:", trades.abs().sum())
```

**How to read the output.** The trades are $+1, +1, -3, 0, +1$ and 6 units change hands, as in the table. The flip at row 2 is the trade that surprises people: going from long 2 to short 1 is one trade of 3 units, and it pays costs on 3 units.

**When it breaks / common mistakes.**

- **Passing trades where positions are expected.** `run_backtest` reads its `positions` argument as targets. A column of trades fed in is read as "hold $+1$, then hold $+1$", which is a different strategy.
- **Forgetting the first trade.** `diff()` gives NaN at row 0. The first trade is $q_0 - 0$, not missing.

### Check your understanding (section 1)

1. Targets are $0, 3, 3, -2$. What are the trades?
2. Why is a flip from $+2$ to $-1$ one trade of size 3 and not two trades?
3. Why is a position column safer to store than a trade column?

## 2. Booking PnL: $\text{PnL}_t = q_{t-1}(p_t - p_{t-1})$

**The problem.** Given positions and prices, we need the profit and loss (**PnL**) of every row. "Position times price change" sounds obvious, but it hides a choice: which position, the one from before the move or the one after? We derive the answer from what the account is actually worth.

**Prerequisites:** section 1.

**Building it up.**

*Step 1: what the account holds.* At the end of row $t$ the account has **cash** $C_t$ (money, which can be negative: short sales bring cash in, purchases take it out) and $q_t$ units of the asset, whose price is $p_t$. Its value is

$$
V_t = C_t + q_t \, p_t
$$

Valuing the units at the current price is called **marking to market**.

*Step 2: trading doesn't change the value.* At row $t$ the account walks in with $q_{t-1}$ units and cash $C_{t-1}$, and trades $\Delta q_t = q_t - q_{t-1}$ units at the price $p_t$ (no costs yet). Buying $\Delta q_t$ units pays $\Delta q_t \, p_t$ in cash, so

$$
C_t = C_{t-1} - (q_t - q_{t-1})\, p_t
$$

Cash goes down by exactly the value of the units that come in, so a trade at the market price leaves $V$ unchanged. That's why trades alone don't make money: only price moves of held units do.

*Step 3: the change in value over a row.* Subtract $V_{t-1}$ from $V_t$ and substitute $C_t$ from step 2:

$$
\begin{aligned}
V_t - V_{t-1} &= \big[C_{t-1} - (q_t - q_{t-1})\,p_t + q_t\,p_t\big] - \big[C_{t-1} + q_{t-1}\,p_{t-1}\big] \\
&= - q_t\,p_t + q_{t-1}\,p_t + q_t\,p_t - q_{t-1}\,p_{t-1} \\
&= q_{t-1}\,p_t - q_{t-1}\,p_{t-1} \\
&= q_{t-1}\,(p_t - p_{t-1})
\end{aligned}
$$

Line 2 expands the bracket and cancels $C_{t-1}$, which appears with a plus and a minus sign. Line 3 cancels $-q_t p_t$ against $+q_t p_t$. Line 4 takes $q_{t-1}$ out as a common factor. So the PnL of row $t$ is

$$
\text{PnL}_t = q_{t-1}\,(p_t - p_{t-1})
$$

The position that earns the move from $p_{t-1}$ to $p_t$ is $q_{t-1}$: the units held **during** the move, which were decided at row $t-1$. The new target $q_t$ only starts earning on the next row.

*Step 4: the equity curve.* Add the PnL up from the start: $E_t = \sum_{s=0}^{t} \text{PnL}_s$. Since every $\text{PnL}_s = V_s - V_{s-1}$, the sum telescopes (each $V$ appears once with $+$ and once with $-$) and $E_t = V_t - V_{-1}$: equity is the gain in account value since the start. The library starts from $E = 0$, so equity is in money made, not in money held. Nothing is closed at the end: the last position is marked to market, so its gain or loss is already in $E_t$.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $p_t$ | price | price of one unit at row $t$ (a mid in lecture 01's sense) | 100 to 104 (example) |
| $C_t$ | cash | money in the account after trading at row $t$ | can go negative |
| $V_t$ | account value | $C_t + q_t p_t$ | |
| $\text{PnL}_t$ | profit and loss | $q_{t-1}(p_t - p_{t-1})$, money made over row $t$ | $-2$ to $+4$ (example) |
| $E_t$ | equity | $\sum_{s \le t} \text{PnL}_s$ | 78.12 at the end (section 6) |

**Nearest related concept:** the hedged PnL $q\,\Delta\text{premium}_t$ of lecture 05, section 6. That was the same rule applied to a portfolio whose "price" is the premium. The difference is only what the price is: one asset here, a weighted sum of assets there.

### Worked example by hand

Prices $p = 100, 101, 103, 102, 104$, targets $q = 1, 2, -1, -1, 0$ (section 1), no costs.

| row | $p_t$ | $q_t$ | held $q_{t-1}$ | $p_t - p_{t-1}$ | $\text{PnL}_t$ | $E_t$ |
|---|---|---|---|---|---|---|
| 0 | 100 | 1 | 0 | 0 | 0 | 0 |
| 1 | 101 | 2 | 1 | 1 | $1 \times 1 = 1$ | 1 |
| 2 | 103 | $-1$ | 2 | 2 | $2 \times 2 = 4$ | 5 |
| 3 | 102 | $-1$ | $-1$ | $-1$ | $(-1)(-1) = 1$ | 6 |
| 4 | 104 | 0 | $-1$ | 2 | $(-1)(2) = -2$ | 4 |

Row 3 makes money because the account is short and the price fell. Row 4 loses because the account was still short when the price rose; the decision to go flat at row 4 comes too late for row 4's move.

```python
prices = pd.Series([100.0, 101.0, 103.0, 102.0, 104.0])

by_hand = pd.DataFrame({"price": prices, "target": targets})
by_hand["held"] = by_hand["target"].shift(1).fillna(0.0)          # q_(t-1): what we hold during the move into row t
by_hand["price_change"] = by_hand["price"].diff().fillna(0.0)      # p_t - p_(t-1), 0 on row 0
by_hand["pnl"] = by_hand["held"] * by_hand["price_change"]
by_hand["equity"] = by_hand["pnl"].cumsum()
display(by_hand)

no_cost = backtest.run_backtest(prices, targets)
print("\nlibrary pnl:   ", no_cost["pnl"].tolist())
print("library equity:", no_cost["equity"].tolist())
```

**The library code.** The booking part of `backtest.run_backtest` (after the input checks and the position limit of section 5) is:

```python
held_units = target_units.shift(1).fillna(0.0)
price_change = price_table.diff().fillna(0.0)
gross_pnl_per_asset = held_units * price_change
```

- `target_units.shift(1)` moves every target down one row, so row $t$ holds $q_{t-1}$. Row 0 gets NaN, and `.fillna(0.0)` makes it 0: flat before the start.
- `price_table.diff()` is $p_t - p_{t-1}$, NaN on row 0, filled with 0.
- The product is $\text{PnL}_t$ before costs, per asset. For several assets (a DataFrame, one column each) pandas multiplies column by column, and the library adds the columns with `.sum(axis=1)`.

**How to read the output.** Our table and the library agree: PnL $0, 1, 4, 1, -2$ and final equity 4.

**When it breaks / common mistakes.**

- **Compounding.** The library books PnL in money and never compounds: a strategy that makes 1 per row makes 1 per row whatever the equity is. Returns in percent and compounding need a different booking.
- **Using `diff` on positions instead of prices.** $\Delta q_t \, p_t$ is a trade value (turnover, section 4), not a PnL.

### Check your understanding (section 2)

1. In step 2, why does a trade at the market price leave $V_t$ unchanged?
2. You hold $-3$ units while the price goes from 50 to 48. What is the PnL of that row?
3. Equity is 0 at the start and 12 at the end. What does that say about the account value?

## 3. Why positions shift by one row (look-ahead)

**The problem.** The derivation says row $t$'s move is earned by $q_{t-1}$. The tempting shortcut is $q_t (p_t - p_{t-1})$: multiply each row's target by the same row's price change. Then the target chosen **after** seeing $p_t$ gets paid for the move **into** $p_t$, which had already happened when it was chosen. Using information that wasn't available at decision time is called **look-ahead bias**, and it's the most common way a backtest lies.

**Prerequisites:** section 2.

**The timeline of one row.** At row $t$: (1) the price $p_t$ arrives; (2) the strategy computes its signal from rows $0, \dots, t$ and outputs $q_t$; (3) the account trades to $q_t$ at $p_t$; (4) it holds $q_t$ while the price moves to $p_{t+1}$. So $q_t$ can only earn $p_{t+1} - p_t$. Written for row $t$ instead of $t+1$, that is the $q_{t-1}(p_t - p_{t-1})$ of section 2: a one-row shift of the positions.

### Worked example by hand (4 rows)

A strategy with no information: "be long if the price just went up, short if it just went down", $q_t = \text{sign}(p_t - p_{t-1})$. Here $\text{sign}(x)$ is $+1$ for $x > 0$, $-1$ for $x < 0$, and 0 for $x = 0$. Prices $100, 102, 101, 104$.

| row | $p_t$ | $\Delta p_t$ | $q_t$ | shifted: $q_{t-1}\,\Delta p_t$ | unshifted: $q_t\,\Delta p_t$ |
|---|---|---|---|---|---|
| 0 | 100 | 0 | 0 | 0 | 0 |
| 1 | 102 | 2 | $+1$ | $0 \times 2 = 0$ | $1 \times 2 = 2$ |
| 2 | 101 | $-1$ | $-1$ | $1 \times (-1) = -1$ | $(-1)(-1) = 1$ |
| 3 | 104 | 3 | $+1$ | $(-1)(3) = -3$ | $1 \times 3 = 3$ |

Shifted total $-4$, unshifted total $+6$. Without the shift, every row earns $\text{sign}(\Delta p_t)\,\Delta p_t = |\Delta p_t|$, which is never negative: the backtest makes money on every row the price moves, whatever the market does.

```python
four_prices = pd.Series([100.0, 102.0, 101.0, 104.0])
follow_move = np.sign(four_prices.diff()).fillna(0.0)
print("positions:", follow_move.tolist())
print("shifted (honest) pnl:  ", backtest.run_backtest(four_prices, follow_move)["pnl"].tolist())
print("unshifted (look-ahead):", (follow_move * four_prices.diff().fillna(0.0)).tolist())
```

Now the same strategy on 1,000 rows of a random walk, which has no edge for anyone to find.

```python
walk = data.random_walk(1000, seed=1)
follow_last_move = np.sign(walk.diff()).fillna(0.0)    # +1 if it just went up, -1 if it just went down

honest = backtest.run_backtest(walk, follow_last_move)["equity"]
# The mistake: no shift, so today's position earns today's move (which it already knew about).
look_ahead = (follow_last_move * walk.diff().fillna(0.0)).cumsum()

pd.DataFrame({"honest backtest (shifted)": honest, "look-ahead backtest (no shift)": look_ahead}).plot(
    figsize=(10, 3.5), title="Same strategy, same random walk")
plt.axhline(0, color="k", lw=0.5)
print(f"final equity: honest {honest.iloc[-1]:.1f}, look-ahead {look_ahead.iloc[-1]:.1f}, "
      f"sum of |price moves| {walk.diff().abs().sum():.1f}")
```

**How to read the output.** The 4-row table is reproduced: shifted $0, 0, -1, -3$, unshifted $0, 2, 1, 3$. On the random walk the honest equity wanders near 0, which is the right answer for a random walk, while the look-ahead equity climbs in a straight line to exactly the sum of the absolute price moves.

> ⚠️ **If a backtest looks too good, look for a missing shift first.** A daily Sharpe above 3 or 4, or an equity curve with almost no down rows, is nearly always look-ahead.

Look-ahead doesn't always make results look better. For a mean-reversion pair, dropping the shift can make it look worse: a high z-score means the spread just jumped up, and a short "after the fact" pays for that jump. The bias can go either way, so the only fix is getting the alignment right, not judging by the result.

**Nearest related concept:** data leakage in train/test splits (lecture 07). Both use information from the future. Look-ahead leaks one row of future price into each decision; a leaking split leaks future rows into the fitted parameters.

**When it breaks / common mistakes.**

- **Shifting twice.** `run_backtest` already shifts. Shifting the positions yourself before passing them in trades one row late.
- **A signal that uses row $t+1$.** `shift(-1)`, `rolling(..., center=True)` or a full-sample mean inside the signal all look ahead, and no shift in the backtester fixes that.

### Check your understanding (section 3)

1. In the 4-row table, what would the unshifted PnL be on a row where the price moved by $-5$?
2. Why does the honest backtest of the follow-the-move rule average about 0 on a random walk?
3. A signal uses `prices.rolling(21, center=True).mean()`. Does the shift inside `run_backtest` make it safe?

## 4. Costs in basis points

**The problem.** Every trade crosses the bid-ask spread (lecture 01) and may pay fees. A backtest without costs rewards trading as often as possible. We need a cost that scales with the money traded, charged on the row of the trade.

**Prerequisites:** sections 1 and 2; the bid-ask spread from lecture 01.

**Building it up.**

*Basis points.* A **basis point** (bp) is one hundredth of a percent: $1 \text{ bp} = 0.01\% = 1/10\,000$. Costs are quoted in bp because they're roughly proportional to the money traded.

*Money traded.* Trading $|\Delta q_t|$ units at $p_t$ moves $|\Delta q_t|\,p_t$ of value. That's the row's **turnover**.

*The cost.* With a cost of $c$ bp:

$$
\text{cost}_t = |q_t - q_{t-1}| \; p_t \; \frac{c}{10\,000}, \qquad \text{PnL}_t = q_{t-1}(p_t - p_{t-1}) - \text{cost}_t
$$

The absolute value is there because buying and selling both pay. The cost uses $p_t$, the price of the row where the trade happens.

*Where $c$ comes from.* Crossing the spread once costs the **half-spread** $s$ (half of ask minus bid) per unit, which in bp of the mid $p$ is $s / p \times 10\,000$. On a Prosperity `CROISSANTS` book with a spread of 1 at a mid of 4,321.5, that's $0.5 / 4321.5 \times 10\,000 \approx 1.16$ bp. So a backtest should use a $c$ at least as large as the half-spread in bp.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $c$ | cost | cost per unit of money traded, in bp | 0, 1, 5, 20 |
| $\lvert\Delta q_t\rvert p_t$ | turnover | money traded at row $t$ | 309 (row 2 of the example) |
| $\text{cost}_t$ | cost paid | turnover $\times\, c / 10\,000$ | 0.309 (row 2, 10 bp) |
| $s$ | half-spread | half of ask minus bid | 0.5 (`CROISSANTS`) |

### Worked example by hand

The 5-row example with $c = 10$ bp, so each unit of money traded costs $10/10\,000 = 0.001$.

| row | $\lvert\Delta q_t\rvert$ | $p_t$ | turnover | cost | gross PnL | PnL | equity |
|---|---|---|---|---|---|---|---|
| 0 | 1 | 100 | 100 | 0.100 | 0 | $-0.100$ | $-0.100$ |
| 1 | 1 | 101 | 101 | 0.101 | 1 | 0.899 | 0.799 |
| 2 | 3 | 103 | 309 | 0.309 | 4 | 3.691 | 4.490 |
| 3 | 0 | 102 | 0 | 0 | 1 | 1.000 | 5.490 |
| 4 | 1 | 104 | 104 | 0.104 | $-2$ | $-2.104$ | 3.386 |

Costs total $0.614$, which is $614 \times 0.001$, and they take the final equity from 4 to 3.386.

```python
cost_bps = 10
by_hand["traded"] = by_hand["target"] - by_hand["held"]            # units bought (+) or sold (-) at row t
by_hand["turnover"] = by_hand["traded"].abs() * by_hand["price"]
by_hand["cost"] = by_hand["turnover"] * cost_bps / 10_000
by_hand["pnl"] = by_hand["held"] * by_hand["price_change"] - by_hand["cost"]
by_hand["equity"] = by_hand["pnl"].cumsum()
display(by_hand[["price", "target", "held", "traded", "turnover", "cost", "pnl", "equity"]])

result = backtest.run_backtest(prices, targets, cost_bps=10)
print()
display(result)
assert np.allclose(result["pnl"], by_hand["pnl"]) and np.allclose(result["equity"], by_hand["equity"])
```

**The library code.** The cost lines of `run_backtest`:

```python
units_traded = target_units - held_units
turnover_per_asset = units_traded.abs() * price_table
cost_per_asset = turnover_per_asset * cost_bps / 10_000
```

then `result["pnl"] = result["gross_pnl"] - result["cost"]` and `result["equity"] = result["pnl"].cumsum()`. `units_traded` is $\Delta q_t$ because `held_units` is $q_{t-1}$. The output has five columns: `gross_pnl`, `cost`, `pnl`, `equity`, `turnover`.

**How to read the output.** The library table equals ours to the last decimal (the `assert` would stop the notebook otherwise). `turnover` tells you how exposed a strategy is to costs: doubling $c$ doubles the cost column, and turnover is what it's multiplied by.

**When it breaks / common mistakes.**

- **Zero costs.** A strategy that only works at 0 bp doesn't work.
- **One cost for every asset.** `cost_bps` is the same for all columns. If one leg has a much wider spread (in bp), the single number understates its cost; run `per_asset_pnl` to see which leg pays.
- **Fixed costs per trade.** Fees per order (not per unit of money) aren't modelled. Add them to the cost column yourself.

### Check your understanding (section 4)

1. How much does a trade of 4 units at a price of 250 cost at 2 bp?
2. A book has bid 99.9 and ask 100.1. What is the half-spread in bp?
3. In the table, why is row 2's cost three times row 1's when the prices are almost the same?

## 5. Position limits

**The problem.** A signal can ask for any size. Exchanges cap the position per product (Prosperity did), and a limit of your own stops one bad signal from putting the whole account on one trade. The backtest must apply the same cap the live strategy would.

**Prerequisites:** sections 1 to 4.

**The rule.** With a limit $q_{\max}$ (`max_position`), the target is **clipped** (cut down to the limit) before anything else:

$$
q_t^{\text{clipped}} = \min\big(\max(q_t, -q_{\max}),\ q_{\max}\big)
$$

The inner $\max$ raises anything below $-q_{\max}$ to $-q_{\max}$; the outer $\min$ lowers anything above $q_{\max}$ to $q_{\max}$. Everything in sections 2 to 4 then uses the clipped targets. In the code it's `target_units.clip(lower=-max_position, upper=max_position)`.

**Worked example by hand.** $q_{\max} = 1$: targets $1, 2, -1, -1, 0$ become $1, 1, -1, -1, 0$. Row 1 no longer buys the second unit, so row 2 earns $1 \times 2 = 2$ instead of 4, and the flip at row 2 trades 2 units instead of 3 (cost $2 \times 103 \times 0.001 = 0.206$, PnL $2 - 0.206 = 1.794$).

**Nearest related concept:** the inventory skew of lecture 05's market making. Both control the size of a position. The limit is a hard cap applied to the target; the skew is a continuous price adjustment that makes trades back towards flat more likely before the cap is reached.

```python
limited = backtest.run_backtest(prices, targets, cost_bps=10, max_position=1)
pd.DataFrame({"no limit": result["pnl"], "limit 1 unit": limited["pnl"]})
```

**How to read the output.** Row 1 changes from 0.899 to 1.000 (no second unit bought, so no cost), and row 2 from 3.691 to 1.794, as computed by hand.

**When it breaks / common mistakes.**

- **Clipping per asset when the limit is on the whole portfolio.** `max_position` is per asset. A hedged basket with 6 units of one component and a limit of 5 loses its hedge silently: check the clipped positions are still in the right ratio.
- **Applying the limit only in the backtest.** The live strategy has to clip in the same way, or live and backtest PnL differ.

### Check your understanding (section 5)

1. Targets $3, -4, 0.5$ with $q_{\max} = 2$: what are the clipped targets?
2. In the example, why does row 1's PnL go up with the limit?
3. A hedged position is $+1$ basket and $-6$ `CROISSANTS`, and `max_position=5`. What goes wrong?

## 6. The equity curve, on a strategy with a planted edge

**The problem.** The 5-row example checks the accounting. To see what a working strategy's equity looks like, we need data where an edge exists for sure.

**Prerequisites:** sections 2 to 5, lecture 03 (pairs and z-score), lecture 04 (half-life).

**Synthetic data with a planted answer.** `data.cointegrated_pair` makes B a random walk and $A = 1.5\,B + \text{spread}$, where the spread is an OU process (lecture 04) with half-life 20 rows. The spread

$$
\text{spread}_t = A_t - \beta B_t
$$

with **hedge ratio** $\beta = 1.5$ (units of B traded against each unit of A) mean-reverts by construction, so a z-score rule on it has a real edge.

**The strategy** is lecture 03's rule, written out so you can see every line: z-score over 100 rows; $z > 2$: short the spread (sell 1 A, buy 1.5 B); $z < -2$: buy it; $|z| < 0.5$: close; otherwise keep the last position.

```python
def pair_strategy(prices, window=100, entry=2.0, exit=0.5, hedge_ratio=1.5):
    # Units of A and B to hold at each row, decided with data up to that row only.
    spread = prices["A"] - hedge_ratio * prices["B"]
    spread_zscore = signals.zscore(spread, window)
    spread_units = pd.Series(np.nan, index=prices.index)   # NaN = "no new instruction, keep what you had"
    spread_units[spread_zscore > entry] = -1.0        # spread too high: short it
    spread_units[spread_zscore < -entry] = 1.0        # spread too low: buy it
    spread_units[spread_zscore.abs() < exit] = 0.0    # back near the average: close
    # ffill carries the last instruction forward. The warm-up rows (z-score is NaN) become flat.
    spread_units = spread_units.ffill().fillna(0.0)
    # 1 unit of spread = 1 unit of A and -hedge_ratio units of B.
    return pd.DataFrame({"A": spread_units, "B": -hedge_ratio * spread_units})


pair = data.cointegrated_pair(2000, hedge_ratio=1.5, seed=0)
pair_positions = pair_strategy(pair)
pair_result = backtest.run_backtest(pair, pair_positions, cost_bps=1)
display(pair_result.tail(3))

figure, charts = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
signals.zscore(pair["A"] - 1.5 * pair["B"], 100).plot(ax=charts[0], title="z-score of the spread", lw=0.8)
for level in (-2, 2):
    charts[0].axhline(level, color="k", ls="--", lw=0.8)
pair_result["equity"].plot(ax=charts[1], title="Equity (cumulative PnL, 1 bp costs)")
plt.tight_layout();
```

**How to read the output.** The equity is flat for the first 100 rows (the z-score's warm-up, no signal yet) and then climbs in steps: each step is one trip of the spread from $\pm 2$ back towards 0. It ends at 78.12. The last rows have zero gross PnL and zero cost: the strategy is flat there.

**Per-asset PnL.** `backtest.per_asset_pnl` runs `run_backtest` on each column on its own, so the columns add up to the total.

```python
legs = backtest.per_asset_pnl(pair, pair_positions, cost_bps=1)
display(legs.sum().round(2).to_frame("value"))
print("total:", round(pair_result["pnl"].sum(), 2))
```

A makes 58.98 and B 19.14, together 78.12. How the total splits between the legs is mostly luck: each leg alone is a bet on the direction of the market (mostly on B's random walk), and the other leg cancels it. On another seed one leg can lose while the pair makes money. Judge the pair on the total.

**How much do costs matter here?** The same positions at four cost levels, scored after the 100-row warm-up:

```python
cost_rows = {}
for cost in [0, 1, 5, 20]:
    cost_result = backtest.run_backtest(pair, pair_positions, cost_bps=cost)
    cost_rows[f"{cost} bps"] = backtest.performance_metrics(cost_result["pnl"].iloc[100:])
    cost_rows[f"{cost} bps"]["turnover"] = cost_result["turnover"].sum()
pd.DataFrame(cost_rows).T[["total_pnl", "turnover", "sharpe", "max_drawdown"]].round(2)
```

**How to read the output.** Total PnL goes 79.39, 78.12, 73.07, 54.11 from 0 to 20 bp. The turnover column is the same on every row (the positions don't change), and each bp costs turnover$/10\,000$, so the drop is linear in $c$: $79.39 - 54.11 = 25.28$ for 20 bp, about 1.26 per bp. This strategy trades rarely, so it survives 20 bp; one that flips every row would not survive 5.

**When it breaks / common mistakes.**

- **Judging the legs separately.** Look at the sum first.
- **Scoring the warm-up.** The first `window` rows are flat by construction; including them lowers the mean and the Sharpe without telling you anything.

### Check your understanding (section 6)

1. Why is the equity flat for the first 100 rows?
2. Use the cost table to estimate the total PnL at 10 bp.
3. Why would a different seed change the A/B split much more than the total?

## 7. The metrics, one formula each

**The problem.** An equity curve is 2,000 numbers. To compare strategies, parameter settings or datasets, people ask for a handful of summary numbers. Each one answers a different question, and each has a formula you should be able to compute by hand.

**Prerequisites:** section 6; mean, variance, independence.

Write $x_t = \text{PnL}_t$ for $t = 1, \dots, n$, the $n$ scored rows.

*Total PnL.* $\sum_{t=1}^{n} x_t$: money made, in price units. It grows with the size of the position, so it says nothing about risk.

*Mean and standard deviation per row.*

$$
\bar{x} = \frac{1}{n}\sum_{t=1}^{n} x_t, \qquad s = \sqrt{\frac{1}{n-1}\sum_{t=1}^{n} (x_t - \bar{x})^2}
$$

$\bar{x}$ is the average gain per row; $s$ is how much a typical row moves around it (the **volatility** of PnL). The $n-1$ (sample standard deviation, pandas' default `ddof=1`) corrects for $\bar{x}$ being estimated from the same rows.

*The Sharpe ratio.* Per row, $\bar{x}/s$: average gain per unit of wobble. It doesn't change if the position is doubled, because $\bar{x}$ and $s$ both double. To make Sharpes from daily and hourly strategies comparable, it's quoted **per year**. The derivation:

1. Let one year have $N$ rows (252 trading days for daily data) with PnLs $X_1, \dots, X_N$, each with mean $\mu$ and variance $\sigma^2$, and assume they're **independent** (one row's PnL tells you nothing about the next).
2. The year's PnL is $Y = \sum_{k=1}^{N} X_k$.
3. Expectations always add, so $\text{E}[Y] = N\mu$.
4. For independent variables every covariance is 0, so the rule $\text{Var}(A + B) = \text{Var}(A) + \text{Var}(B) + 2\,\text{Cov}(A,B)$ (lecture 05, section 6) applied $N-1$ times gives $\text{Var}(Y) = N\sigma^2$, and the standard deviation is $\sqrt{N}\,\sigma$.
5. The yearly Sharpe is the yearly mean over the yearly standard deviation:

$$
S = \frac{N\mu}{\sqrt{N}\,\sigma} = \sqrt{N}\,\frac{\mu}{\sigma} \approx \sqrt{N}\,\frac{\bar{x}}{s}
$$

The mean grows like $N$ and the standard deviation like $\sqrt{N}$, which is where the $\sqrt{252}$ comes from. If PnL is **autocorrelated** (positive covariance between neighbouring rows, as when a trade makes money several days in a row), step 4 understates $\text{Var}(Y)$ and the annualised Sharpe is too high. Lecture 07 measures the real uncertainty with the block bootstrap.

*Max drawdown.* With equity $E_t = \sum_{s \le t} x_s$ and $E = 0$ before the start:

$$
\text{MDD} = \max_{t} \Big( \max\big(0, \max_{u \le t} E_u\big) - E_t \Big)
$$

The inner part is the **running peak**: the highest equity reached so far (at least 0, the starting value). Peak minus current equity is the **drawdown** at $t$, how far the account sits below its best level. MDD is the worst one, in money, reported as a positive number. It answers "how much could I have been down before it came back?"

*Turnover.* $\sum_t |\Delta q_t|\,p_t$ (section 4), money traded. With costs of $c$ bp the total cost is turnover $\times\, c/10\,000$.

*Hit rate.* The share of rows with nonzero PnL that made money: $\#\{t: x_t > 0\} / \#\{t: x_t \ne 0\}$. Rows where the account is flat and pays nothing are left out. Mean reversion often has a hit rate above 0.5 with small wins and occasional big losses, so the hit rate alone says little.

| Symbol | Name | What it is | Typical value here (pair, 1 bp) |
|---|---|---|---|
| $n$ | rows scored | PnL rows after the warm-up | 1,900 |
| $\bar{x}$ | mean PnL | average PnL per row | 0.041 |
| $s$ | std of PnL | sample standard deviation per row | 0.561 |
| $N$ | periods per year | rows in a year | 252 |
| $S$ | Sharpe | $\sqrt{N}\,\bar{x}/s$ | 1.16 |
| $E_t$ | equity | cumulative PnL | ends at 78.12 |
| MDD | max drawdown | worst fall below a running peak | 12.19 |

**Nearest related concept:** the t-statistic of a mean, $t = \bar{x}/(s/\sqrt{n}) = \sqrt{n}\,\bar{x}/s$. Both are $\bar{x}/s$ times a square root. The Sharpe multiplies by $\sqrt{N}$, the rows in a **year**, so it's a property of the strategy's rate of return; the t-statistic multiplies by $\sqrt{n}$, the rows in the **sample**, so it grows with more data and measures how sure we are the mean isn't 0. Lecture 07 uses this link: $S \times \sqrt{n/N}$ is the t-statistic.

### Worked example by hand

Six rows of PnL: $x = 2, -1, 3, -4, -1, 2$, with $N = 252$.

- Total: $2 - 1 + 3 - 4 - 1 + 2 = 1$. Mean $\bar{x} = 1/6 = 0.1667$.
- Deviations from the mean: $1.833, -1.167, 2.833, -4.167, -1.167, 1.833$. Squares: $3.361, 1.361, 8.028, 17.361, 1.361, 3.361$, sum $34.833$. Divide by $n - 1 = 5$: $6.967$. So $s = \sqrt{6.967} = 2.639$.
- Sharpe: $0.16667 / 2.6394 \times \sqrt{252} = 0.06315 \times 15.875 = 1.002$.
- Equity: $2, 1, 4, 0, -1, 1$. Running peak: $2, 2, 4, 4, 4, 4$. Drawdown: $0, 1, 0, 4, 5, 3$. MDD $= 5$.
- Hit rate: 6 nonzero rows, 3 positive: 0.5.

```python
example_pnl = pd.Series([2.0, -1.0, 3.0, -4.0, -1.0, 2.0])
example_equity = example_pnl.cumsum()
running_peak = example_equity.cummax().clip(lower=0.0)
print("equity:   ", example_equity.tolist())
print("drawdown: ", (running_peak - example_equity).tolist())
print("Sharpe by hand:", round(example_pnl.mean() / example_pnl.std() * np.sqrt(252), 3))
pd.Series(backtest.performance_metrics(example_pnl, periods_per_year=252)).round(4).to_frame("value")
```

**The library code.** The body of `backtest.performance_metrics` after its input checks:

```python
mean_pnl = pnl.mean()
std_pnl = pnl.std(ddof=1)
sharpe = mean_pnl / std_pnl * np.sqrt(periods_per_year) if std_pnl > 0 else 0.0
equity = pnl.cumsum()
running_peak = equity.cummax().clip(lower=0.0)
max_drawdown = (running_peak - equity).max()
traded_rows = pnl[pnl != 0]
hit_rate = (traded_rows > 0).mean() if len(traded_rows) > 0 else 0.0
```

- `std_pnl > 0` guards the division: a strategy that never trades has $s = 0$ and gets a Sharpe of 0 instead of an error.
- `cummax()` is the running maximum; `.clip(lower=0.0)` puts in the starting equity of 0 as a peak, so a strategy that loses from row 1 has a drawdown from 0.
- `pnl[pnl != 0]` keeps only the rows where something happened, for the hit rate.
- The function returns `total_pnl`, `mean_pnl`, `std_pnl`, `sharpe`, `max_drawdown`, `hit_rate` and `n_periods` ($n$). Turnover comes from the `turnover` column of `run_backtest` instead.

**How to read the output.** The function returns Sharpe 1.0024 (our 1.002 is the same number rounded), max drawdown 5, hit rate 0.5, as by hand. Now the pair strategy, scored after its warm-up:

```python
metrics = backtest.performance_metrics(pair_result["pnl"].iloc[100:], periods_per_year=252)
metrics["turnover"] = pair_result["turnover"].iloc[100:].sum()
pd.Series(metrics).round(3).to_frame("value")
```

**How to read the output.**

| Metric | Value here | What it means | When to worry |
|---|---|---|---|
| `total_pnl` | 78.12 | money made over 1,900 rows | compare with the ceiling (section 8) |
| `sharpe` | 1.16 | return per unit of risk, per year | above 3 or 4 on daily data: look for look-ahead |
| `max_drawdown` | 12.19 | worst fall from a peak | could you sit through it? |
| `hit_rate` | 0.544 | share of active rows that made money | near 1 with a few huge losses = hidden tail risk |
| `n_periods` | 1,900 | rows scored | under about 250: the Sharpe is very noisy |
| `turnover` | 12,636 | money traded | multiply by $c/10\,000$ for the cost |

Even with a planted edge the Sharpe is only about 1.16. That's realistic: the spread is noisy, the rule only trades the big swings, and a rolling z-score is a lagging estimate of the average. Lecture 07 shows how wide the uncertainty on this one number is.

**When it breaks / common mistakes.**

- **Annualising tick data with 252.** There's no trading year in tick data. Set `periods_per_year` to the ticks in a day (10,000 for Prosperity) and call it a daily Sharpe.
- **Comparing Sharpes from different $N$.** A daily Sharpe and an annual Sharpe differ by $\sqrt{252} \approx 15.9$.
- **Trusting $\sqrt{N}$ on autocorrelated PnL.** Step 4 of the derivation needs independence.

### Check your understanding (section 7)

1. A strategy has $\bar{x} = 0.02$ and $s = 0.5$ per day. What is its annualised Sharpe?
2. PnL $1, 1, -3, 2$. Compute the max drawdown.
3. Why doesn't doubling the position change the Sharpe?
4. Why does positive autocorrelation make the $\sqrt{N}$ Sharpe too high?

## 8. The perfect-foresight ceiling

**The problem.** Is 78.12 a lot? It depends on how much the prices moved. A scale for "the most anyone could have made on this path with these limits" turns PnL into a share.

**Prerequisites:** sections 2 and 5.

**The ceiling.** Hold the full limit in the direction of the **next** move:

$$
q_t^{\text{ceiling}} = q_{\max}\,\text{sign}(p_{t+1} - p_t)
$$

Then the PnL of row $t+1$ is $q_{\max}\,\text{sign}(\Delta p_{t+1})\,\Delta p_{t+1} = q_{\max}\,|\Delta p_{t+1}|$, so before costs the ceiling earns $q_{\max} \sum_t |\Delta p_t|$: every move, in the right direction, at full size. It uses $p_{t+1}$ (`shift(-1)` in `backtest.perfect_foresight_positions`), so it is **not a strategy**: it's a ruler. The **capture ratio** is strategy PnL divided by ceiling PnL.

**Nearest related concept:** the look-ahead backtest of section 3. Both use future information. The look-ahead backtest does it by accident and claims to be a strategy; the ceiling does it on purpose, to measure the size of the opportunity.

```python
# Same size as the strategy: up to 1 unit of A and 1.5 units of B, each asset on its own.
ceiling_positions = backtest.perfect_foresight_positions(pair, max_position=1.0) * pd.Series({"A": 1.0, "B": 1.5})
ceiling = backtest.run_backtest(pair, ceiling_positions, cost_bps=1)["pnl"].iloc[100:].sum()
strategy_total = pair_result["pnl"].iloc[100:].sum()
print(f"strategy: {strategy_total:.1f}   ceiling: {ceiling:.1f}   capture: {strategy_total / ceiling:.1%}")
```

**How to read the output.** The ceiling is 5,004.3 and the strategy captures 1.6% of it. A few percent is normal: the ceiling catches every wiggle and no real strategy can. Use the capture ratio to compare strategies on the same data, or the same strategy across datasets: if capture drops on new data while the ceiling stays the same, the edge didn't survive.

### Check your understanding (section 8)

1. Prices $10, 12, 11, 11, 14$ and $q_{\max} = 2$: what does the ceiling earn before costs?
2. Why can't the ceiling be run live?

## 9. Real data: the Prosperity basket

**The problem.** Lecture 05 traded the `PICNIC_BASKET1` premium with `basket_arbitrage`. Here the same idea is written out as a plain strategy function, so we can see exactly what each metric and each cost does on real ticks.

**Prerequisites:** lecture 05 (the premium $\text{basket} - (6\,\text{CROISSANTS} + 3\,\text{JAMS} + 1\,\text{DJEMBES})$), sections 4 and 7.

> ⚠️ **Honest warning:** lecture 05 found that ADF can't confirm this premium is stationary on the 2,000-tick sample ($p \approx 0.72$). A rolling z-score only assumes it reverts to a moving average, which is weaker, and there's no guarantee of that either.

First, what crossing the spread costs on each product, in bp of the mid:

```python
book_path = data.SAMPLE_DIR / "prosperity_basket_day.csv"
basket_weights = {"PICNIC_BASKET1": 1.0, "CROISSANTS": -6.0, "JAMS": -3.0, "DJEMBES": -1.0}
books = {product: data.load_order_book(book_path, product) for product in basket_weights}
mids = pd.DataFrame({product: orderbook.mid_price(book) for product, book in books.items()})

# What it costs to cross the spread: half the bid-ask spread, in basis points of the mid.
half_spread_bps = pd.DataFrame({product: orderbook.spread(book) / 2 / orderbook.mid_price(book) * 10_000
                                for product, book in books.items()}).mean()
display(half_spread_bps.round(2).to_frame("value"))


def basket_strategy(prices, window=200, entry=2.0, exit=0.5):
    # premium = basket - (6 croissants + 3 jams + 1 djembe), i.e. sum of weight * price.
    premium = sum(weight * prices[product] for product, weight in basket_weights.items())
    premium_zscore = signals.zscore(premium, window)
    basket_units = pd.Series(np.nan, index=prices.index)
    basket_units[premium_zscore > entry] = -1.0       # premium too high: sell the basket, buy the parts
    basket_units[premium_zscore < -entry] = 1.0       # premium too low: buy the basket, sell the parts
    basket_units[premium_zscore.abs() < exit] = 0.0   # back near the average: close
    basket_units = basket_units.ffill().fillna(0.0)
    # 1 unit of "premium" = 1 basket, -6 croissants, -3 jams, -1 djembe.
    return pd.DataFrame({product: weight * basket_units for product, weight in basket_weights.items()})
```

The half-spreads are 0.78, 1.41, 1.21 and 0.47 bp, so `cost_bps=1` is about what crossing costs. Tick data has no year, so `periods_per_year=10_000` (ticks in one Prosperity day) makes the Sharpe a **daily** Sharpe.

```python
basket_positions = basket_strategy(mids, window=200)
basket_rows = {}
for cost in [0, 1]:
    basket_result = backtest.run_backtest(mids, basket_positions, cost_bps=cost)
    basket_rows[f"{cost} bps"] = backtest.performance_metrics(basket_result["pnl"].iloc[200:], periods_per_year=10_000)
    basket_rows[f"{cost} bps"]["turnover"] = basket_result["turnover"].iloc[200:].sum()
    basket_result["equity"].plot(figsize=(10, 3.5), label=f"{cost} bps")
plt.legend(); plt.title("Basket strategy equity, window 200");
pd.DataFrame(basket_rows).T[["total_pnl", "turnover", "sharpe", "max_drawdown", "hit_rate"]].round(2)
```

```python
backtest.per_asset_pnl(mids, basket_positions, cost_bps=1).sum().round(1).to_frame("total_pnl")
```

**How to read the output.** At zero cost it makes 173.0 with a daily Sharpe of 3.79. At 1 bp it loses 147.0, Sharpe $-2.93$, max drawdown 178. The turnover column says why: 1 bp of the turnover is exactly the 320 of difference between the two rows. Every entry or exit trades about 118,000 of basket and components (one basket is about 59,000 and its contents the same again), so 1 bp is about 12 per trade, and the premium doesn't move enough between entry and exit to pay for that. Per asset at 1 bp, the basket leg makes 5.6 and every component leg loses ($-52.0$, $-19.1$, $-81.4$).

And it's worse than that: window 200 was picked after seeing that it works (at zero cost, window 50 makes about 15 and window 100 loses about 10). Choosing a setting by looking at the result on the same data is **in-sample selection**, and it makes every backtest look better than it is. Lecture 07 is about how to stop doing it; there, walk-forward picks the window without peeking and the strategy still loses.

## Common mistakes (all sections)

- **No shift, or a double shift.** `run_backtest` already shifts. Don't shift positions again before passing them in.
- **Using all the data to fit something, then backtesting on the same data.** Even the hedge ratio counts. Here we used the planted 1.5; on real data, estimate it on an earlier period.
- **Zero costs.** A strategy that only works at 0 bp doesn't work.
- **Trusting one number.** A Sharpe of 1.5 from 900 rows could easily be 0.5 or 2.5 (lecture 07).
- **Ignoring the warm-up.** Score from after the longest rolling window.
- **NaN positions.** `run_backtest` refuses them. Decide what they mean (usually flat) with `.fillna(0)`.

## Summary

- A strategy outputs positions $q_t$; trades are $\Delta q_t = q_t - q_{t-1}$, starting from flat.
- From $V_t = C_t + q_t p_t$, a row's PnL is $q_{t-1}(p_t - p_{t-1})$: the position held during the move, decided one row earlier. That's the one-row shift.
- Without the shift, a follow-the-last-move rule earns $|\Delta p_t|$ on every row of a random walk.
- Costs are $|\Delta q_t|\,p_t\,c/10\,000$; turnover times $c/10\,000$ is the total cost; position limits clip targets before anything else.
- Sharpe is $\sqrt{N}\,\bar{x}/s$, with the $\sqrt{N}$ from means adding like $N$ and independent variances like $N$. Max drawdown is the worst fall below the running peak.
- The planted pair makes 78.12 at 1 bp, Sharpe 1.16, 1.6% of the perfect-foresight ceiling.
- The Prosperity basket goes from 173.0 at 0 bp to $-147.0$ at 1 bp, with a window chosen in-sample.

## Answers

**Section 1.** (1) $0, +3, 0, -5$. (2) The account goes from $+2$ to $-1$ in one order at one price; it's one change of $-3$ units, and costs are charged on those 3 units. (3) A position says where the account should be, so a missed row is fixed by the next target; a missed trade leaves every later position wrong.

**Section 2.** (1) The cash paid, $\Delta q_t\,p_t$, equals the value of the units received at the same price. (2) $(-3)(48 - 50) = 6$. (3) The account is worth 12 more than at the start (equity telescopes to $V_t - V_{-1}$).

**Section 3.** (1) $q_t = -1$, so $(-1)(-5) = +5$: it's always $|\Delta p_t|$. (2) The position is decided from the last move, and the next move of a random walk is independent of it, so each row's PnL has mean 0. (3) No. A centred window uses rows after $t$ inside the signal itself; the shift only stops the position from earning the move it was decided on.

**Section 4.** (1) $4 \times 250 \times 2/10\,000 = 0.2$. (2) Half-spread 0.1, so $0.1/100 \times 10\,000 = 10$ bp. (3) It trades 3 units instead of 1.

**Section 5.** (1) $2, -2, 0.5$. (2) Row 1 no longer buys a second unit, so it pays no cost on that row. (3) The `CROISSANTS` leg is clipped to $-5$, so the hedge is no longer 6 to 1 and part of the position is a market bet.

**Section 6.** (1) The 100-row z-score is NaN until row 99, and NaN positions are filled as flat. (2) About $79.39 - 10 \times 1.264 \approx 66.8$ (turnover 12,636 times $10/10\,000$ is 12.64). (3) Each leg's PnL is mostly the random walk of B times a large position, which changes sign and size with the seed; in the total those parts cancel.

**Section 7.** (1) $0.02/0.5 \times \sqrt{252} = 0.04 \times 15.87 = 0.63$. (2) Equity $1, 2, -1, 1$; peak $1, 2, 2, 2$; drawdown $0, 0, 3, 1$; MDD 3. (3) $\bar{x}$ and $s$ both double, and the ratio stays the same. (4) Positive covariances add $2\sum\text{Cov}$ to $\text{Var}(Y)$, so the true yearly standard deviation is bigger than $\sqrt{N}\sigma$.

**Section 8.** (1) $2 \times (2 + 1 + 0 + 3) = 12$. (2) It needs $p_{t+1}$ at row $t$.

Next: lecture 06b, The backtest dashboard.