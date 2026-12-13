# 06b · The backtest dashboard

`run_backtest` from lecture 06 returns one row of PnL per timestamp. That table says whether a strategy made money. It does not list the trades, it does not say which asset the money came from, and it is not a picture. This lecture teaches the rest of `systematic.backtest`: three tables that list what the strategy did (`trade_log`, `round_trips`, `decision_log`), a log that prints what each function computed, one function that runs all of it (`run_full_backtest`), interactive charts, and a dashboard that puts every chart on one page.

None of these tools changes the accounting. Every number they show comes from the rules of `run_backtest`, and the first section checks that by hand on five rows.

## What you'll be able to do after this lecture

- List every trade of a backtest with `trade_log` and every entry-to-exit trade with `round_trips`, and check both against `run_backtest` by hand.
- Read one row of `decision_log` across: price, signal, target, units held, units traded, PnL.
- Switch the backtest log on, read its lines, and switch it off.
- Run `run_full_backtest` and say what each key of the report holds.
- Draw the equity, trades, per-asset, cost and round-trip charts, and say what to look for on each.
- Save a dashboard to a file, show it in a notebook, and say which tab holds which answer.
- Build a report when all you have is a PnL series, and draw a trades chart from your own table of fills.

## What you need first

- Lecture 06: target positions, the one-row shift, costs in basis points, `run_backtest` and `performance_metrics`.
- Lecture 03: the spread of a pair, the rolling z-score and `strategies.band_state_machine`.
- Lecture 05: the basket premium (only for the real data in section 2.3).
- Section 2 reads a bootstrap interval for the Sharpe ratio. Lecture 07 derives it. Here you only need: the Sharpe ratio is recomputed on 1,000 resampled copies of the PnL, each built by drawing blocks of rows from the real PnL with repeats allowed, and the interval is the range that 95% of those values fall in.
- Section 5 calls `validation.walk_forward_backtest`. Lecture 07 derives it. Here you only need: it chooses the strategy's parameters on one block of rows, trades the next block with them, repeats down the data, and returns the PnL of the traded blocks joined end to end.

## The sections

- Start here: five rows, three tables
1. A log of what each function did (`set_logging`)
2. Everything in one call (`run_full_backtest`)
3. One chart at a time (`charts`)
4. The dashboard (`save_dashboard` and `show_dashboard`)
5. When the data does not fit (`report_from_pnl`, and `charts.trades_chart` on your own fills)

```python
import pandas as pd
import matplotlib.pyplot as plt
import plotly.io
from IPython.display import display

from systematic import backtest, data, orderbook, signals, strategies, validation
from systematic.backtest import charts

%matplotlib inline
# Store every plotly chart in the notebook in two formats, so it is drawn in JupyterLab and
# VS Code, and is still there when the notebook is turned into a web page. Section 3 explains it.
plotly.io.renderers.default = "plotly_mimetype+notebook_connected"
```

## Start here: five rows, three tables

**The problem.** A backtest ends with a total PnL of 3.386. That total can come from one good trade and one bad one, or from four small ones, and the total does not say which. Before trusting a result you read what the strategy did, trade by trade. Three tables do that, and each one can be worked out by hand from the prices and the target positions.

**Prerequisites:** lecture 06, sections 1, 2 and 4.

**The example.** The five rows of lecture 06, for one asset called `STOCK`.

| Symbol | Name | What it is | Value here |
|---|---|---|---|
| $t$ | row | time index, one per price | 0 to 4 |
| $p_t$ | price | the price on row $t$ | $100, 101, 103, 102, 104$ |
| $q_t$ | target position | units to hold after trading on row $t$ | $1, 2, -1, -1, 0$ |
| $\Delta q_t$ | trade | units bought ($+$) or sold ($-$) on row $t$ | worked out below |
| $c$ | cost | cost of a trade in basis points, hundredths of a percent of the value traded | 10 |

**The three rules of `run_backtest`,** from lecture 06.

1. The units **held** over the price move into row $t$ are the target of row $t-1$. Before row 0 the account holds nothing.
2. The **trade** on row $t$ is the target minus the units held, $\Delta q_t = q_t - q_{t-1}$, done at the price of row $t$.
3. The **cost** of that trade is $|\Delta q_t| \times p_t \times c / 10\,000$.

Applying the three rules to each row by hand:

| row $t$ | price $p_t$ | target $q_t$ | held $q_{t-1}$ | trade $\Delta q_t$ | PnL before costs, $q_{t-1}(p_t - p_{t-1})$ | cost | PnL |
|---|---|---|---|---|---|---|---|
| 0 | 100 | 1 | 0 | $+1$ | 0 | $1 \times 100 \times 0.001 = 0.100$ | $-0.100$ |
| 1 | 101 | 2 | 1 | $+1$ | $1 \times 1 = 1$ | $1 \times 101 \times 0.001 = 0.101$ | 0.899 |
| 2 | 103 | $-1$ | 2 | $-3$ | $2 \times 2 = 4$ | $3 \times 103 \times 0.001 = 0.309$ | 3.691 |
| 3 | 102 | $-1$ | $-1$ | 0 | $(-1) \times (-1) = 1$ | 0 | 1.000 |
| 4 | 104 | 0 | $-1$ | $+1$ | $(-1) \times 2 = -2$ | $1 \times 104 \times 0.001 = 0.104$ | $-2.104$ |

Totals: 4 before costs, 0.614 of costs, 3.386 after costs. The cell below runs `run_backtest` on the same five rows.

```python
prices = pd.Series([100.0, 101.0, 103.0, 102.0, 104.0], name="STOCK")
targets = pd.Series([1.0, 2.0, -1.0, -1.0, 0.0], name="STOCK")
cost_bps = 10

result = backtest.run_backtest(prices, targets, cost_bps=cost_bps)
display(result)
```

**How to read the output.** `gross_pnl`, `cost` and `pnl` repeat the last three columns of the hand table, and `equity` ends at 3.386. `turnover` is the value traded on each row, $|\Delta q_t| \times p_t$. It adds up to $100 + 101 + 309 + 104 = 614$.

### Table 1: the trade log

A **trade** is one buy or one sell of one asset on one row. A **trade log** is a table with one row per trade. To build it by hand, keep the rows of the hand table where $\Delta q_t$ is not 0, and write each trade as a side (buy or sell) and a positive number of units.

| time | side | units | price | value $= \text{units} \times \text{price}$ | cost | position before | position after |
|---|---|---|---|---|---|---|---|
| 0 | buy | 1 | 100 | 100 | 0.100 | 0 | 1 |
| 1 | buy | 1 | 101 | 101 | 0.101 | 1 | 2 |
| 2 | sell | 3 | 103 | 309 | 0.309 | 2 | $-1$ |
| 4 | buy | 1 | 104 | 104 | 0.104 | $-1$ | 0 |

Row 3 is missing because nothing traded on it.

**Nearest related concept:** the `turnover` column of `run_backtest`. Both measure the value traded. `turnover` is one number per timestamp, added over all assets, with the direction removed. The trade log keeps one row per asset per trade, with the side, the units and the price, so you can see what was bought and what was sold.

```python
trades = backtest.trade_log(prices, targets, cost_bps=cost_bps)
display(trades)
```

**The code, line by line.**

- `backtest.trade_log` takes the same four inputs as `run_backtest`: prices, target positions, `cost_bps` and `max_position`. It applies the same one-row shift, so the two functions cannot disagree.
- `time` is the index label of the row the trade happened on. Here the index is $0$ to $4$. With a date index it is a date.
- `asset` is the name of the price Series, `STOCK`. With a DataFrame of prices it is the column name, and each asset gets its own rows.

**How to read the output.** The four rows are the four rows of the hand table. `value` adds up to 614, the total of `turnover`. `cost` adds up to 0.614, the total cost.

**What to look for.** Count the rows first. A strategy that you expect to trade a few times and that has a trade on every row is rebalancing by small amounts on each row, and it pays costs on every one of them.

### Table 2: the round trips

A **round trip** is the whole sequence of trades in one asset that takes its position from zero to something and back to zero. Four rules fix where one begins and ends.

- It begins on the row the position leaves zero.
- It ends on the row the position is back at zero.
- A trade that crosses zero, from long straight to short, ends one round trip and begins the next on the same row.
- Making the position bigger or smaller without crossing zero stays inside the same round trip.

The position here goes $0 \to 1 \to 2 \to -1 \to -1 \to 0$, so there are two round trips.

**Round trip 1, long.** It opens on row 0 at 100, grows to 2 units on row 1, and ends on row 2 at 103, where the sell of 3 units closes the 2 units held.

- It held a position over the price moves into rows 1 and 2, so it was held for 2 rows.
- PnL before costs: $1 + 4 = 5$, the `gross_pnl` of rows 1 and 2.
- Cost: $0.100 + 0.101$ for the two buys, plus $2 \times 103 \times 0.001 = 0.206$ for selling the 2 units. Total 0.407.
- PnL: $5 - 0.407 = 4.593$.

**Round trip 2, short.** It opens on row 2 at 103 with the third unit of that same sell, and ends on row 4 at 104.

- It held $-1$ over the moves into rows 3 and 4, so it was held for 2 rows.
- PnL before costs: $1 - 2 = -1$.
- Cost: $1 \times 103 \times 0.001 = 0.103$ to open, plus 0.104 to close. Total 0.207.
- PnL: $-1 - 0.207 = -1.207$.

The sell of 3 units on row 2 is one row of the trade log. Its cost of 0.309 is split between the two round trips: 0.206 closes the first and 0.103 opens the second. The two results add up to $4.593 - 1.207 = 3.386$, the total of the backtest.

**Nearest related concept:** the trade. A trade and a round trip both describe what the strategy did in one asset. A trade has a price and a cost. A round trip is made of two or more trades, so it also has a holding time and a profit or loss.

```python
trips = backtest.round_trips(prices, targets, cost_bps=cost_bps)
display(trips)
```

**How to read the output.** One row per round trip, in the order they were opened.

| Column | What it holds | Round trip 1 | Round trip 2 |
|---|---|---|---|
| `direction` | long or short | long | short |
| `entry_time`, `exit_time` | the rows it began and ended on | 0 and 2 | 2 and 4 |
| `entry_price`, `exit_price` | the prices on those rows | 100 and 103 | 103 and 104 |
| `max_units` | the biggest size it reached | 2 | 1 |
| `rows_held` | the number of price moves it earned | 2 | 2 |
| `gross_pnl`, `cost`, `pnl` | PnL before costs, costs, PnL after costs | 5, 0.407, 4.593 | $-1$, 0.207, $-1.207$ |
| `still_open` | `True` if the position was still on at the last row | `False` | `False` |

A round trip with `still_open` equal to `True` is valued at the last price and has not paid the cost of closing.

**What to look for.** The total of 3.386 is one winner of 4.593 and one loser of 1.207. That is the fact the total alone hid.

### Table 3: the decision log

A **decision log** is a table with one row per timestamp that puts everything the backtest used and did on that row side by side: the price, the target, the units held, the units traded and the PnL.

**Nearest related concept:** the trade log. Both list what the strategy did. The trade log has one row per trade and nothing between the trades. The decision log has one row per timestamp, so row 3, where nothing traded, is in it. It is the hand table at the top of this section.

```python
decisions = backtest.decision_log(prices, targets, cost_bps=cost_bps)
display(decisions)
```

**How to read the output.** For an asset named `STOCK` the columns are `price_STOCK`, `target_STOCK`, `held_STOCK` and `traded_STOCK`, followed by the totals from `run_backtest`. `traded_STOCK` is signed: $+1$ is a buy of 1 unit and $-3$ a sell of 3.

Read row 2 from left to right. The price is 103. The target is $-1$. The account came into the row holding 2 units, so it sold 3. The row made 4 before costs, paid 0.309, and kept 3.691.

**What to look for.** `target_STOCK` and `pnl` on the same row are not cause and effect. The 3.691 of row 2 was earned by the 2 units in `held_STOCK`, which is the target of row 1. The target of $-1$ set on row 2 earns its first PnL on row 3.

The cell below checks the three tables against `run_backtest` and draws all of it on one chart.

```python
checks = pd.DataFrame(
    {
        "from run_backtest": [result["turnover"].sum(), result["cost"].sum(), result["pnl"].sum(), result["pnl"].sum()],
        "from the new table": [trades["value"].sum(), trades["cost"].sum(), trips["pnl"].sum(), decisions["pnl"].sum()],
    },
    index=["value traded (trade log)", "cost (trade log)", "total PnL (round trips)", "total PnL (decision log)"],
)
display(checks)

figure, (price_panel, position_panel) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)

# Top panel: the price, with a triangle on every row of the trade log.
price_panel.plot(prices.index, prices, color="black", marker="o", lw=1, label="price")
buys = trades[trades["side"] == "buy"]
sells = trades[trades["side"] == "sell"]
price_panel.scatter(buys["time"], buys["price"] - 0.6, marker="^", s=140, color="tab:blue", label="buy", zorder=3)
price_panel.scatter(sells["time"], sells["price"] + 0.6, marker="v", s=140, color="tab:red", label="sell", zorder=3)
for trade in trades.itertuples():
    # Write the side and the units next to each triangle. :g prints 1.0 as "1".
    price_panel.annotate(f"{trade.side} {trade.units:g}", (trade.time, trade.price),
                         textcoords="offset points", xytext=(12, -14 if trade.side == "buy" else 10))
price_panel.set_ylabel("price"); price_panel.set_ylim(98.5, 105.5); price_panel.legend(loc="upper left")
price_panel.set_title("Four trades (top) make two round trips (bottom)")

# Bottom panel: the position. where="post" keeps the target of row t until row t + 1.
position_panel.step(targets.index, targets, where="post", color="tab:green", lw=2)
position_panel.axhline(0, color="black", lw=0.8)
for trip in trips.itertuples():
    colour = "tab:blue" if trip.direction == "long" else "tab:red"
    # Shade the rows from the entry to the exit of the round trip.
    position_panel.axvspan(trip.entry_time, trip.exit_time, color=colour, alpha=0.12)
    position_panel.text((trip.entry_time + trip.exit_time) / 2, 2.45,
                        f"{trip.direction} round trip, PnL {trip.pnl:+.3f}", ha="center")
position_panel.set_ylabel("units held"); position_panel.set_ylim(-1.5, 3)
position_panel.set_xlabel("row"); position_panel.set_xticks(prices.index)
plt.tight_layout();
```

**How to read the output.** In the table each row has the same number in both columns: the trade log, the round trips and the decision log are three views of the one backtest.

**Read the chart.** The top panel is the trade log: one triangle per row of it, on the row and next to the price it traded at. The bottom panel is the position, which stays at each target until the next row. The blue band is round trip 1, long from row 0 to row 2. The red band is round trip 2, short from row 2 to row 4. The sell of 3 on row 2 sits on the border between the two bands because it closes one round trip and opens the other.

## 1. A log of what each function did

**The problem.** A backtest returns a number you do not believe. The functions ran without printing anything, so you cannot see which step the number came from. `set_logging(True)` makes every calculating function in `systematic.backtest` print one line saying what it was given and what it computed.

**Prerequisites:** the Start here section.

**The words.**

- A **logger** is a named object from Python's standard `logging` module that code sends text messages to. Every function in `systematic.backtest` sends its messages to the logger named `"systematic.backtest"`.
- A **handler** is an object attached to a logger that writes the messages somewhere, such as the screen or a file. A logger with no handler prints nothing.
- Each message has a **level**, a label for how detailed it is. This library uses two levels. INFO is one summary line per function call. DEBUG is one line per row on which something traded.

**Nearest related concept:** `print`. A logger message and a `print` call both produce a line of text. `print` always prints. A logger prints only while a handler is attached, so the same function can run silent or with output and its code stays the same. `set_logging` attaches the handler and removes it.

| Argument | What it does | Default |
|---|---|---|
| `enabled` | `True` prints the log. `False` goes back to silent. | `True` |
| `every_trade` | `True` also prints one line for every row on which `run_full_backtest` trades. | `False` |
| `file` | A path such as `"backtest.log"`. The lines are also added to the end of that file. | `None` |

### 1.1 One line per function call

```python
backtest.set_logging(True)

result = backtest.run_backtest(prices, targets, cost_bps=cost_bps)
metrics = backtest.performance_metrics(result["pnl"])
```

**How to read the output.** Each function printed one line, and each line starts with the name of the function.

- The `run_backtest` line gives the inputs first: 5 rows, 1 asset, a cost of 10 bps and no position limit. After the arrow come the results: PnL 3.386, made of 4 before costs and 0.614 of costs, with trades on 4 rows and a turnover of 614. All of them are numbers from the hand table.
- The `performance_metrics` line gives the total, the Sharpe ratio, the max drawdown and the hit rate of those 5 rows.

**What to look for.** Compare `traded on ... rows` with the number of trades you expect, and compare the cost with the PnL before costs. A cost that is as large as the gross PnL means the strategy trades too often for its edge.

### 1.2 One line per trade

`every_trade=True` adds one line for every row with a trade. Those lines are printed by `run_full_backtest`, the function of section 2. Here you only need: it calls `run_backtest`, `decision_log`, `performance_metrics`, the bootstrap of the Sharpe ratio, `trade_log` and `round_trips`, in that order, and returns all of their results.

```python
backtest.set_logging(True, every_trade=True)

toy_report = backtest.run_full_backtest(prices, targets, cost_bps=cost_bps)
```

**How to read the output.** There are 11 lines: 7 summary lines, one per function, and 4 lines that start with a row label and a `|`.

- The 4 lines that start with `0 |`, `1 |`, `2 |` and `4 |` are the rows with a trade. Each one is that row of the decision log written as `column=value`, without the `held_` column. Row 3 has no line because nothing traded on it.
- `trade_log` reports 4 trades, 3 buys and 1 sell. `round_trips` reports 2 round trips, of which 50.0% made money.
- `bootstrap_sharpe_ci` reports a Sharpe ratio of 5.129 with a 95% interval from $-2.471$ to 27.420. The interval is that wide because 5 rows hold almost no information about a Sharpe ratio. Section 2 reads this interval on 2,000 rows.

### 1.3 Switching it off

`set_logging(False)` removes the handler. The same call as in section 1.1 now prints nothing.

```python
backtest.set_logging(False)

result = backtest.run_backtest(prices, targets, cost_bps=cost_bps)
```

**Common mistakes.**

- **Leaving the log on around a parameter search.** `validation.grid_search` calls `run_backtest` and `performance_metrics` once per parameter set, so a search over 200 parameter sets prints 400 lines. Switch the log off first.
- **Using `every_trade=True` on a strategy that trades on every row.** It prints one line per row of the data. Pass `file="backtest.log"` and read the file.
- **Calling `set_logging(True)` twice to get more detail.** The second call replaces the settings of the first. It does not add to them.

## 2. Everything in one call

**The problem.** After `run_backtest` the same questions come up every time. Where did it trade? How did each round trip end? Which asset made the money? How sure is the Sharpe ratio? The Start here section answered them with four separate calls. `run_full_backtest` makes those calls and returns the results in one dict, called a **report**.

**Prerequisites:** the Start here section, and lecture 03 for the z-score rule.

**Nearest related concept:** the table that `run_backtest` returns. The report holds that table, unchanged, under the key `result`. A report is a dict of several tables and dicts, one for each of the questions above, and the `run_backtest` table is one of them.

| Argument | What it is | Default |
|---|---|---|
| `prices` | a Series for one asset, or a DataFrame with one column per asset | required |
| `positions` | the target units, in the same shape as `prices` | required |
| `signals` | whatever the strategy looked at to decide, such as a z-score. A Series, or a DataFrame with one column per signal. | `None` |
| `cost_bps` | cost per trade in basis points of the value traded | 0 |
| `max_position` | the most units of any one asset, long or short | `None` |
| `periods_per_year` | rows in a year, used for the Sharpe ratio | 252 |

`signals` changes no number. It is carried into the decision log and the charts so that every trade can be checked against the value the signal had on that row.

### 2.1 Data with a planted edge

The pair is the one from lecture 06, section 6: `data.cointegrated_pair` builds a price `B` that is a random walk and a price `A` that is 1.5 times `B` plus a spread that keeps returning to 0. The rule is also the same. The spread is $A - 1.5B$, its z-score uses the last 100 rows, a position opens when the z-score is beyond $\pm 2$ and closes when it is back inside $\pm 0.5$.

The rule is written as two functions. `pair_zscore` returns the signal and `pair_strategy` returns the target positions. `run_full_backtest` takes the positions and the signal as two separate arguments and does not check one against the other. Computing the z-score in one function and calling that function from the strategy guarantees that the signal you look at is the signal that was traded.

```python
def pair_zscore(prices, window=100, hedge_ratio=1.5):
    # The signal: how far the spread is from its average of the last `window` rows, in standard deviations.
    spread = prices["A"] - hedge_ratio * prices["B"]
    return signals.zscore(spread, window).rename("zscore")


def pair_strategy(prices, window=100, entry=2.0, exit=0.5, hedge_ratio=1.5):
    # +1 = long the spread, -1 = short it, 0 = flat. The warm-up rows (z-score is NaN) are flat.
    spread_units = strategies.band_state_machine(pair_zscore(prices, window, hedge_ratio), entry, exit)
    # 1 unit of spread = 1 unit of A and -hedge_ratio units of B.
    return pd.DataFrame({"A": spread_units, "B": -hedge_ratio * spread_units})


pair = data.cointegrated_pair(2000, hedge_ratio=1.5, seed=0)
pair_positions = pair_strategy(pair)
pair_signal = pair_zscore(pair)

pair_report = backtest.run_full_backtest(pair, pair_positions, signals=pair_signal, cost_bps=1)

key_rows = []
for key, value in pair_report.items():
    # A DataFrame has a .shape of (rows, columns). The dicts have none, so their cell stays empty.
    size = f"{value.shape[0]:,} x {value.shape[1]}" if isinstance(value, pd.DataFrame) else ""
    key_rows.append({"key": key, "kind of object": type(value).__name__, "rows x columns": size})
display(pd.DataFrame(key_rows))
```

**The code, line by line.**

- `pair_zscore` builds the spread and calls `signals.zscore` from lecture 03. `.rename("zscore")` gives the Series a name, and that name becomes the column name in the decision log and the label on the charts.
- `strategies.band_state_machine` is the enter, hold and exit rule of lecture 03. It returns $+1$, 0 or $-1$ for every row.
- The last line of `pair_strategy` turns units of spread into units of each leg: long 1 spread is long 1 `A` and short 1.5 `B`.
- `run_full_backtest` gets the prices, the positions, the signal and a cost of 1 basis point.
- The loop goes over the keys of the report and writes down what kind of object each one holds.

**How to read the output.** The report has 11 keys.

| Key | What it holds | Where it was taught |
|---|---|---|
| `result` | the `run_backtest` table, one row per timestamp | lecture 06 |
| `metrics` | the `performance_metrics` dict of `result["pnl"]` | lecture 06 |
| `sharpe_interval` | the bootstrap interval of the Sharpe ratio | below, and lecture 07 |
| `trades` | the trade log, 108 rows | Start here |
| `round_trips` | the round trips, 54 rows | Start here |
| `asset_pnl` | PnL per row of each asset, one column per asset | lecture 06 (`per_asset_pnl`) |
| `log` | the decision log, with the signal as an extra column | Start here |
| `prices`, `positions`, `signals` | the inputs as DataFrames, kept for the charts | |
| `settings` | `cost_bps`, `max_position` and `periods_per_year` | |

The next cell shows the two dicts of numbers.

```python
display(pd.Series(pair_report["metrics"]).round(3).to_frame("metrics"))
display(pd.Series(pair_report["sharpe_interval"]).round(3).to_frame("sharpe_interval"))

# The same backtest scored from row 100 on, the row the 100-row z-score has its first value.
scored_rows = slice(100, None)
late_report = backtest.run_full_backtest(pair.iloc[scored_rows], pair_positions.iloc[scored_rows],
                                         signals=pair_signal.iloc[scored_rows], cost_bps=1)
print("Sharpe scored from row 100:", round(late_report["metrics"]["sharpe"], 3))
```

**How to read the output.**

- `total_pnl` is 78.122, the same total as lecture 06.
- `sharpe` is 1.135. Lecture 06 reported 1.16 for this backtest, because it scored the rows from 100 on. `run_full_backtest` scores every row it is given, including the warm-up rows in which the z-score has no value and the position is flat. Those rows add zeros to the PnL and lower the mean. To leave them out, slice the prices, the positions and the signal before the call, as the last lines of the cell do. The result is 1.164.
- `sharpe_interval` is the 95% bootstrap interval. `bootstrap_sharpe_ci` built 1,000 new PnL series by drawing blocks of 13 consecutive rows (`block_length`) from the real one, with repeats allowed, and computed the Sharpe ratio of each. 95% of those Sharpe ratios are between `ci_low`, 0.474, and `ci_high`, 1.767. `prob_positive` is the share of them above 0, here all of them.

**What to look for.** Whether the interval contains 0. Here it does not, so the data separates this strategy from one with no edge. The interval is still wide: with 2,000 rows a Sharpe ratio of 0.5 and one of 1.7 are both consistent with the data.

The next cell shows the first rows of the three tables.

```python
display(pair_report["trades"].head(4).round(3))
display(pair_report["round_trips"].head(4).round(3))

pair_log = pair_report["log"]
# Keep the rows of the decision log on which leg A traded.
display(pair_log[pair_log["traded_A"] != 0].head(4).round(3))
```

**How to read the output.**

- **Trades.** Each trade of the spread is two rows, one per leg. On row 139 the strategy buys 1 `A` and sells 1.5 `B`.
- **Round trips.** Each leg has its own round trips. From row 139 to row 165 the long round trip in `A` lost 6.615 and the short round trip in `B` made 8.206. Neither number is the result of the trade. Each leg alone moves with the whole market, and the other leg cancels most of that move. Their sum, 1.591, is the result.
- **Decision log.** Row 139: the z-score is $-2.598$, below $-2$, so the target becomes $+1$ of `A` and $-1.5$ of `B`. Row 165: the z-score is $-0.435$, back inside $\pm 0.5$, so both targets go to 0. `equity` on row 165 is 1.591. Every trade follows from the signal on its own row.

**One row per trade of the spread.** For a hedged pair, run `round_trips` on the spread as if it were one asset. The spread is a Series, and the units of spread are the units of leg `A`. `cost_bps` stays at 0 here, because costs are a fraction of the price and a spread near 0 would be charged almost nothing. The costs of the legs are already in the report.

```python
pair_spread = (pair["A"] - 1.5 * pair["B"]).rename("spread")
pair_spread_trips = backtest.round_trips(pair_spread, pair_positions["A"])
display(pair_spread_trips.head(4).round(3))

print("round trips per leg:", len(pair_report["round_trips"]),
      "  made money:", (pair_report["round_trips"]["pnl"] > 0).sum())
print("round trips of the spread:", len(pair_spread_trips),
      "  made money:", (pair_spread_trips["pnl"] > 0).sum())
print("PnL of the spread round trips:", round(pair_spread_trips["pnl"].sum(), 3),
      "  PnL before costs in the report:", round(pair_report["result"]["gross_pnl"].sum(), 3))
```

**How to read the output.** Counted per leg there are 54 round trips and 31 of them made money. Counted on the spread there are 27 and 26 of them made money. The two counts describe the same 27 trades. The per-leg count splits every trade into one leg that gained and one that lost, which hides that almost every trade worked. The PnL of the 27 spread round trips adds up to 79.386, the PnL before costs in the report.

**What to look for.** A planted edge shows up as many round trips of similar size that mostly win. The next two datasets show what the same tables look like without one.

### 2.2 Data with no edge

Two independent random walks, traded with the same functions. Nothing ties `A` to `B`, so the spread $A - 1.5B$ is itself a random walk and has no level to return to.

```python
no_edge = pd.DataFrame({"A": data.random_walk(2000, seed=1), "B": data.random_walk(2000, seed=2)})
no_edge_positions = pair_strategy(no_edge)
no_edge_report = backtest.run_full_backtest(no_edge, no_edge_positions, signals=pair_zscore(no_edge), cost_bps=1)

no_edge_spread = (no_edge["A"] - 1.5 * no_edge["B"]).rename("spread")
no_edge_spread_trips = backtest.round_trips(no_edge_spread, no_edge_positions["A"])
# The three worst round trips of the spread.
display(no_edge_spread_trips.sort_values("pnl").head(3).round(3))
```

**How to read the output.** The three worst round trips lost 28.729, 24.880 and 21.314, and each was held for more than 120 rows. On the planted pair the single losing round trip lost 2.891. The z-score rule sells a spread that is high compared with its last 100 rows. A random walk that is high has no tendency to come back, so some of those positions stay open while the spread keeps moving away. Section 2.4 puts the totals next to the other two datasets.

### 2.3 Real data: the Prosperity basket

The sample is 2,000 ticks of `PICNIC_BASKET1` and its three components. The premium is the basket price minus $6$ `CROISSANTS`, $3$ `JAMS` and $1$ `DJEMBES`. The rule is the same z-score rule on the premium, with a 200-row window, as in lecture 06, section 9. `periods_per_year=10_000` is the number of ticks in one Prosperity day, so the Sharpe ratio of this report is a Sharpe ratio per day.

```python
book_path = data.SAMPLE_DIR / "prosperity_basket_day.csv"
basket_weights = {"PICNIC_BASKET1": 1.0, "CROISSANTS": -6.0, "JAMS": -3.0, "DJEMBES": -1.0}
books = {product: data.load_order_book(book_path, product) for product in basket_weights}
mids = pd.DataFrame({product: orderbook.mid_price(book) for product, book in books.items()})

# premium = basket - (6 croissants + 3 jams + 1 djembe), written as the sum of weight * price.
premium = sum(weight * mids[product] for product, weight in basket_weights.items()).rename("premium")
premium_zscore = signals.zscore(premium, window=200).rename("premium_zscore")
premium_units = strategies.band_state_machine(premium_zscore, entry=2.0, exit=0.5)
# 1 unit of premium = 1 basket, -6 croissants, -3 jams, -1 djembe.
basket_positions = pd.DataFrame({product: weight * premium_units for product, weight in basket_weights.items()})

basket_report = backtest.run_full_backtest(mids, basket_positions, signals=premium_zscore,
                                           cost_bps=1, periods_per_year=10_000)
basket_premium_trips = backtest.round_trips(premium, premium_units)
display(basket_report["asset_pnl"].sum().round(1).to_frame("total PnL after costs"))
```

**How to read the output.** `asset_pnl` has one column per product, and its column totals are the PnL of each leg after costs. The basket leg made 5.6 and the three component legs lost 52.0, 19.1 and 81.4. As with the pair, one leg alone is mostly the market move. The four add up to the total, which the next section reads.

### 2.4 The three reports side by side

```python
def headline_numbers(report):
    # The numbers to compare first, taken out of one report.
    return {
        "total PnL": report["metrics"]["total_pnl"],
        "PnL before costs": report["result"]["gross_pnl"].sum(),
        "costs": report["result"]["cost"].sum(),
        "Sharpe": report["metrics"]["sharpe"],
        "interval low": report["sharpe_interval"]["ci_low"],
        "interval high": report["sharpe_interval"]["ci_high"],
        "max drawdown": report["metrics"]["max_drawdown"],
        "trades": len(report["trades"]),
    }


def spread_trip_numbers(spread_trips, report):
    # How the round trips of the spread ended, and what one of them cost on average.
    winners = spread_trips[spread_trips["pnl"] > 0]
    losers = spread_trips[spread_trips["pnl"] <= 0]
    return {
        "round trips": len(spread_trips),
        "made money": len(winners),
        "average winner": winners["pnl"].mean(),
        "average loser": losers["pnl"].mean(),
        "average PnL before costs": spread_trips["pnl"].mean(),
        # The costs were paid on the legs, so they come from the report.
        "average cost": report["result"]["cost"].sum() / len(spread_trips),
    }


names = ["planted edge", "no edge", "Prosperity basket"]
reports = [pair_report, no_edge_report, basket_report]
all_spread_trips = [pair_spread_trips, no_edge_spread_trips, basket_premium_trips]

display(pd.DataFrame([headline_numbers(report) for report in reports], index=names).round(3))
display(pd.DataFrame([spread_trip_numbers(spread_trips, report)
                      for spread_trips, report in zip(all_spread_trips, reports)], index=names).round(3))
```

**How to read the output.** The first table is one row per report. The second is one row per dataset for the round trips of the spread (the premium, for the basket), before costs, with the average cost of one round trip in the last column.

- **Planted edge.** Total 78.122, with a Sharpe interval from 0.474 to 1.767 that does not contain 0. 26 of 27 round trips made money. The average round trip earned 2.940 before costs and cost 0.047.
- **No edge.** Total $-72.345$, with an interval from $-1.176$ to 0.084 that contains 0. 11 of 18 round trips made money, which is 61%, and the strategy still lost. The average winner made 4.200 and the average loser lost 16.866. The share of winning round trips says nothing without their sizes.
- **Prosperity basket.** The strategy made 173.0 before costs, paid 320.004 in costs and lost 147.004. The interval runs from $-6.189$ to 0.667 and contains 0. 12 of the 14 round trips of the premium made money before costs. The average one earned 12.357 and cost 22.857, so the average round trip loses money after costs.

**What the real data shows.** On this sample the z-score rule on the basket premium loses money at a cost of 1 basis point, and the interval of its Sharpe ratio contains 0. This sample gives no evidence of a profitable strategy. That agrees with lectures 05 and 06: the premium is not shown to be stationary on this day, and the window of 200 was chosen after looking at the result.

**What to look for, in this order.**

1. The interval of the Sharpe ratio. If it contains 0, stop there.
2. PnL before costs against costs. If the costs are larger, the strategy loses money.
3. The round trips of the spread: how many there are, and the size of the average winner against the average loser.

The Sharpe ratios of the first two rows use 252 rows per year and the third uses 10,000 rows per day, so the third cannot be compared with the other two.

**Common mistakes.**

- **Passing a signal that is not the one the strategy used.** `signals` changes no number and nothing checks it against the positions. Compute the signal in one function and call that function from the strategy.
- **Forgetting that the warm-up rows are scored.** The Sharpe ratio of the planted pair is 1.135 on all rows and 1.164 from row 100 on.
- **Reading the round trips of one leg of a hedged pair as trade results.** Run `round_trips` on the spread.

## 3. One chart at a time

**The problem.** The tables of section 2 hold 2,000 rows and 108 trades. Whether the trades sit where the signal crossed its levels, and where the equity fell, is read faster from a picture. `systematic.backtest.charts` has one function per chart. Each function takes plain pandas objects and returns a plotly Figure.

**Prerequisites:** section 2.

**The words.**

- A **plotly Figure** is a chart object from the plotly library. The web browser draws it from the chart's data and a script. **Nearest related concept:** the matplotlib figure of every earlier lecture. Both show the same data. A matplotlib figure is saved in the notebook as a fixed image. A plotly Figure is saved as data and responds to the mouse.
- `figure.show(config=charts.CHART_CONFIG)` draws the Figure under the cell. `config` is a dict of settings for the small toolbar in the top right corner of the chart. `charts.CHART_CONFIG` removes the plotly logo and the "Share chart" button, which uploads the chart and its data to Plotly's servers.
- A **renderer** is the plotly setting that decides in which format `show` stores a chart in the notebook file. **Nearest related concept:** `%matplotlib inline`, which also decides how a chart gets into the notebook. `%matplotlib inline` stores an image, which every viewer of the notebook can display. When a notebook is run by `jupyter nbconvert`, plotly's default renderer is `plotly_mimetype`, which stores only the chart's data. JupyterLab and VS Code can draw that. A notebook turned into a web page cannot, and the chart is missing from the page. The line `plotly.io.renderers.default = "plotly_mimetype+notebook_connected"` in the first cell stores a second copy as HTML with a script that loads the plotly library from the internet, so the chart is also drawn on a web page.

**Using an interactive chart.**

| Action | What it does |
|---|---|
| Rest the mouse pointer on a point (hover) | shows the values at that point |
| Drag a box | zooms into the box |
| Double-click | zooms back out |
| Click a name in the legend | hides or shows that line |

### 3.1 The equity curve

`equity_chart` takes the PnL per row after costs and, as an option, the PnL per row before costs. It adds each of them up and draws the **drawdown** underneath: the equity minus its highest value so far, which is 0 at a new high and negative everywhere else.

```python
figure = charts.equity_chart(pair_report["result"]["pnl"], pair_report["result"]["gross_pnl"])
figure.show(config=charts.CHART_CONFIG)

# Where the deepest point of the bottom panel is, and the high it is measured from.
pair_equity = pair_report["result"]["equity"]
pair_drawdown = pair_equity - pair_equity.cummax()
print("deepest drawdown:", round(pair_drawdown.min(), 2), "on row", pair_drawdown.idxmin())
print("high before it:", round(pair_equity.loc[:pair_drawdown.idxmin()].max(), 2),
      "on row", pair_equity.loc[:pair_drawdown.idxmin()].idxmax())
# The round trips of the spread that lost money.
display(pair_spread_trips[pair_spread_trips["pnl"] < 0].round(3))
```

**Read the chart.** The blue line is flat until the first trade on row 139 and then climbs in steps to 78.12. The grey line is the equity before costs. The gap between the two lines is the cost paid so far, 1.26 by the end. In the bottom panel the deepest point is $-12.19$ on row 870, measured from the high of 32.10 on row 850. The table under the chart is the one round trip of the spread that lost money: a short held from row 845 to row 902, which lost 2.891. The drawdown happened while it was open.

**What to look for.** Whether the equity comes from many steps or from one jump, and how long the red stretches are.

### 3.2 Where it traded

`trades_chart` takes the price of one asset, that asset's rows of the trade log, its position and the signal. `signal_levels` draws dotted lines on the signal panel, here the entry levels $\pm 2$ and the exit levels $\pm 0.5$.

```python
pair_trades = pair_report["trades"]
figure = charts.trades_chart(
    pair["A"],
    pair_trades[pair_trades["asset"] == "A"],   # the trade log has both legs: keep the rows of A
    pair_positions["A"],
    signals=pair_signal,
    signal_levels=[-2, -0.5, 0.5, 2],
)
figure.show(config=charts.CHART_CONFIG)

# The z-score on the rows where A was bought and where it was sold.
traded_rows = pair_log[pair_log["traded_A"] != 0]
bought = traded_rows.loc[traded_rows["traded_A"] > 0, "zscore"]
sold = traded_rows.loc[traded_rows["traded_A"] < 0, "zscore"]
print("buys of A:", len(bought), "  with z-score below -2:", (bought < -2).sum(),
      "  the others, highest z-score:", round(bought[bought >= -2].max(), 2))
print("sells of A:", len(sold), "  with z-score above 2:", (sold > 2).sum(),
      "  the others, lowest z-score:", round(sold[sold <= 2].min(), 2))
```

**Read the chart.** The top panel is the price of `A` with a blue triangle on each buy and a red triangle on each sell. The middle panel is the z-score with the same triangles at the value it had on that row. The bottom panel is the position in `A`.

Check the triangles on the middle panel against the dotted lines. Of the 27 buys, 15 are below $-2$: these open a long. The other 12 are at 0.49 or lower: these close a short, which the rule does once the z-score is at or below 0.5. Of the 27 sells, 12 are above 2 and open a short, and the other 15 are at $-0.49$ or higher and close a long. No triangle sits in a place the rule gives no reason for.

**What to look for.** A triangle where the signal is nowhere near a level. That is a bug: the positions were not computed from the signal you passed, or one of the two was shifted by a row.

### 3.3 Which asset made the money

`asset_pnl_chart` takes the `asset_pnl` table of the report and draws the running total of each column.

```python
figure = charts.asset_pnl_chart(pair_report["asset_pnl"])
figure.show(config=charts.CHART_CONFIG)

display(pair_report["asset_pnl"].sum().round(2).to_frame("total PnL after costs"))
```

**Read the chart.** The two lines move in opposite directions on most rows. Each leg alone gains and loses with the moves of the whole market, and the other leg cancels most of that. They end at 58.98 for `A` and 19.14 for `B`, which add up to the total of 78.12.

**What to look for.** For a hedged pair, nothing in the split itself: with another seed the two totals change sign and size while the sum stays positive. For a strategy that trades many unrelated assets, look for one asset that carries the whole result.

### 3.4 What costs took

`cost_chart` takes the whole `result` table. The basket report is the one to draw, because its costs are large.

```python
figure = charts.cost_chart(basket_report["result"])
figure.show(config=charts.CHART_CONFIG)

basket_result = basket_report["result"]
costs_so_far = basket_result["cost"].cumsum()
gross_so_far = basket_result["gross_pnl"].cumsum()
first_trade_time = basket_report["trades"]["time"].min()
print("first trade at timestamp", first_trade_time)
print("share of the rows from there on with costs so far above gross PnL so far:",
      (costs_so_far > gross_so_far).loc[first_trade_time:].mean())
print("value traded in total:", round(basket_result["turnover"].sum()))
```

**Read the chart.** In the top panel the grey line is the PnL before costs and ends at 173.0. The orange line is the costs paid so far and ends at 320.0. The blue line is the grey line minus the orange line and ends at $-147.0$. From the first trade at timestamp 20,200 the orange line is above the grey line on every row: at no point had the strategy earned back what it had paid to trade. The bottom panel shows the value traded in each block of rows, 3,200,037 in total. 1 basis point of that is the 320.0 of costs.

**What to look for.** The orange line against the grey line. If the orange line ends above the grey one, the strategy loses money after costs.

### 3.5 How each round trip ended

`round_trip_chart` takes a table of round trips and draws one bar per round trip. The cell draws it twice for the planted pair: once for the round trips per leg from the report, and once for the round trips of the spread from section 2.1.

```python
figure = charts.round_trip_chart(pair_report["round_trips"])
figure.show(config=charts.CHART_CONFIG)

figure = charts.round_trip_chart(pair_spread_trips)
figure.show(config=charts.CHART_CONFIG)
```

**Read the chart.** The first chart has 54 bars, one per leg per trade, and blue and red bars stand next to each other in pairs. The second chart has 27 bars. 26 are blue, and the one red bar is round trip 12, a loss of 2.89. It is the round trip that was open during the drawdown of section 3.1. The second chart is the one that shows how the trades of this strategy ended.

**What to look for.** Whether the profit is spread over many bars or sits in two or three, and whether the red bars grow from left to right.

### 3.6 The other charts

| Function | What it needs | What it shows |
|---|---|---|
| `period_pnl_chart` | PnL per row | PnL added up per day, week or month, or per block of rows when the index has no dates |
| `pnl_histogram` | PnL per row | how often each size of gain or loss happened |
| `rolling_sharpe_chart` | PnL per row | the Sharpe ratio of the most recent rows, recomputed on every row |
| `asset_totals_chart` | PnL per row of each asset | one bar per asset with its total PnL |
| `positions_chart` | target positions | the units held of each asset over time |

They are called in the same way, and all of them are on the dashboard of the next section.

**Common mistakes.**

- **Calling `figure.show()` with no `config`.** The chart is drawn, with the "Share chart" button still in its toolbar.
- **Passing the whole trade log of a pair to `trades_chart`.** It draws one asset. Filter the trade log to that asset first, as the cell in section 3.2 does.
- **Passing cumulative PnL to a chart.** `equity_chart` and `asset_pnl_chart` add the PnL up themselves.

## 4. The dashboard

**The problem.** Section 3 drew six charts in five cells. For every new backtest you would run them again. A **dashboard** is one web page that holds all the charts and tables of a report, sorted into tabs.

**Prerequisites:** sections 2 and 3.

**Nearest related concept:** a chart from `charts`. A chart and the dashboard are both drawn by the browser and respond to the mouse. A chart shows one view of the backtest. The dashboard holds every chart of section 3, the tables of section 2 and the headline numbers on one page.

Two functions build the same page from a report.

| Function | Where the page goes | Use it when |
|---|---|---|
| `save_dashboard(report, path)` | an HTML file at `path` | you ran the backtest from a script, or you are sending the result to someone who does not have Python |
| `show_dashboard(report)` | under the notebook cell | you are working in a notebook |

Both take the same options.

| Option | What it does | Default |
|---|---|---|
| `title` | the heading at the top of the page | `"Backtest"` |
| `signal_levels` | dotted lines on the signal panel of the trades tab | `None` |
| `extra_tables` | your own tables as extra tabs, as a dict of tab name and DataFrame (section 5) | `None` |
| `max_assets` | the most assets that get a chart on the trades tab | 8 |
| `max_table_rows` | the most rows shown per table | 500 |
| `offline` | `True` writes the plotly library into the page, which adds about 4 MB and lets the page open with no internet connection | `False` |

### 4.1 Saving it to a file

```python
saved_path = backtest.save_dashboard(pair_report, "pair_backtest.html",
                                     title="Planted pair, z-score window 100", signal_levels=[-2, -0.5, 0.5, 2])
print(saved_path, "written:", round(saved_path.stat().st_size / 1_000_000, 2), "MB")

# Delete the file again, so that running this lecture leaves nothing behind. Leave this line out in your own work.
saved_path.unlink()
```

**The code, line by line.**

- `save_dashboard` writes the page to `pair_backtest.html` in the folder the notebook runs in and returns the path of the file. A file that already has that name is overwritten without a question.
- `saved_path.stat().st_size` is the size of the file in bytes. Dividing by 1,000,000 gives megabytes.
- `saved_path.unlink()` deletes the file. It is here only so that the lecture leaves no file behind.

**How to read the output.** The page for 2,000 rows and 2 assets is 0.56 MB. Open such a file by double-clicking it, or pass `open_browser=True` to have `save_dashboard` open it in your browser.

### 4.2 Showing it in the notebook

`show_dashboard` returns an object that the notebook draws when it is the last line of a cell. `height` is the height of the box in pixels, and the page scrolls inside that box.

```python
backtest.show_dashboard(pair_report, height=800,
                        title="Planted pair, z-score window 100", signal_levels=[-2, -0.5, 0.5, 2])
```

**How to read the output.** The row of boxes at the top holds the headline numbers of the report: total PnL 78.12, the Sharpe ratio 1.13 with its interval, the biggest drawdown, the share of winning rows, the costs paid, the 108 trades, and the share of winning round trips. Under them is one tab per topic. Click a tab to open it.

| Tab | The question it is for | What to look for |
|---|---|---|
| Overview | Did it make money, and when? | the equity curve and drawdown of section 3.1, and the PnL per period: profit spread over many bars, not two or three |
| Trades | Does every trade sit where the signal gives a reason for it? | the chart of section 3.2 for each asset, picked from a menu, and the trade log under it |
| Per asset | Which asset did the money come from? | the chart of section 3.3, the total per asset, and the position in each asset |
| Costs | What did trading cost? | the chart of section 3.4: the orange line against the grey line |
| Risk | Did it work all the way through, and how large are the rare losses? | the rolling Sharpe ratio ending near where it started, and no bars far out on the left of the histogram |
| Round trips | How did each trade end? | the chart of section 3.5 and the table of round trips, counted per leg |
| Log | What did the backtest know on the rows it traded? | the decision log, cut down to the rows with a trade |

The dashboard draws a tab only when the report has the data for it. A report without a `trades` key has no Trades tab, and a report with one asset has no Per asset tab. Section 5 uses that.

**Common mistakes.**

- **Reading the Round trips tab of a hedged pair as the result of its trades.** The tab counts round trips per leg, 54 here with 57% winners. The round trips of the spread from section 2.1 are the 27 trades.
- **Showing many dashboards in one notebook.** Each one is stored inside the notebook file. Use `save_dashboard` for long data and open the file in a browser tab.

## 5. When the data does not fit

**The problem.** `run_full_backtest` needs prices and target positions. Some results come without them: a PnL series from a walk-forward test, or a list of fills from an exchange simulator. Each function in `systematic.backtest` takes plain pandas objects, so the pieces that your data can fill still work.

**Prerequisites:** sections 3 and 4.

| You have | Use |
|---|---|
| prices and target positions | `run_full_backtest`, then `save_dashboard` or `show_dashboard` |
| only a PnL series | `report_from_pnl`, then `save_dashboard` or `show_dashboard` |
| prices and your own table of fills | `charts.trades_chart(price, fills)` |

### 5.1 Only a PnL series

`report_from_pnl` makes a report from a PnL Series and nothing else. The PnL here comes from `validation.walk_forward_backtest`, which returns a dict. Its `pnl` key is the **out-of-sample PnL**: PnL only from rows that were not used to choose the parameters, with the traded blocks joined end to end. It matches the `pnl` column of `run_backtest` in being one PnL number per row. It differs in that the parameters used on each row were chosen on earlier rows only. The `folds` key of the same dict is a table with one row per block. There are no positions to pass to `run_full_backtest`, because each block was traded with its own parameters.

The cell lets the walk-forward test choose the z-score window from 50, 100 and 200 on 500 rows, trade the next 250 rows, and repeat.

```python
walk = validation.walk_forward_backtest(pair_strategy, {"window": [50, 100, 200]}, pair,
                                        train_len=500, test_len=250, cost_bps=1, warmup=200)
display(walk["folds"].round(2))

walk_report = backtest.report_from_pnl(walk["pnl"])
print("keys of the report:", list(walk_report))
display(pd.Series(walk_report["metrics"]).round(3).to_frame("metrics"))
display(pd.Series(walk_report["sharpe_interval"]).round(3).to_frame("sharpe_interval"))
```

**The code, line by line.**

- `walk_forward_backtest` gets the strategy function, a dict with the values of `window` to try, the prices, the length of each training block (500 rows) and of each traded block (250 rows). `warmup=200` gives the strategy 200 rows of history before each traded block, enough for the longest window, and leaves the first 200 rows of each training block out of the score used to choose the window.
- `report_from_pnl` takes the PnL Series and nothing else. `periods_per_year` is its only option.

**How to read the output.**

- The folds table has 6 rows. `window` is the value chosen on the training rows of that fold: 100 in four folds, 200 once and 50 once. `test_metric` is the Sharpe ratio of the 250 traded rows. It is positive in five folds and $-0.35$ in one.
- The report has 4 keys: `result`, `metrics`, `sharpe_interval` and `settings`. It has no `trades`, `round_trips`, `asset_pnl` or `log`.
- Out of sample, on rows 500 to 1,999, the strategy made 62.133 with a Sharpe ratio of 1.225 and an interval from 0.507 to 1.921. The planted edge is still there when the window is chosen without looking at the traded rows.

The dashboard of this report gets the tabs that need only PnL. `extra_tables` adds the folds table as a tab of its own.

```python
backtest.show_dashboard(walk_report, height=700, title="Planted pair, walk-forward",
                        extra_tables={"Folds": walk["folds"].round(2)})
```

**How to read the output.** The page has three tabs: Overview, Risk and Folds. The tabs for trades, assets, costs, round trips and the log are missing because the report has no data for them. The equity curve starts at row 500, the first traded row.

**What to look for.** On the Folds tab, whether the chosen parameter is similar from fold to fold. A parameter that jumps between its extremes from one fold to the next means the search is fitting noise.

### 5.2 Your own table of fills

A **fill** is one executed trade as an exchange or a simulator reports it: a time, a side, a number of units and the price it was done at. **Nearest related concept:** a row of the trade log. Both are one buy or one sell. A row of the trade log is computed from target positions and is priced at the price of its row. A fill has its own price: a buy is done at the ask, which is above the mid, and a sell at the bid, which is below it.

`trades_chart` draws any table that has the columns `time`, `side`, `units` and `price`. The cell types four fills by hand and draws them on the first 300 ticks of the `CROISSANTS` mid price.

```python
croissants_mid = mids["CROISSANTS"].iloc[:300]

fills = pd.DataFrame({
    "time": [8_000, 22_000, 26_000, 28_000],        # must be labels of the price index, here timestamps
    "side": ["buy", "sell", "buy", "sell"],
    "units": [10, 10, 5, 5],
    "price": [4320.0, 4323.0, 4322.0, 4321.0],      # buys at the ask of that tick, sells at the bid
})
# The best bid, the mid and the best ask on the four ticks, to compare with the prices typed above.
display(books["CROISSANTS"].loc[fills["time"], ["bid_price_1", "ask_price_1"]].assign(mid=croissants_mid))

figure = charts.trades_chart(croissants_mid, fills, title="Four hand-made fills in CROISSANTS")
figure.show(config=charts.CHART_CONFIG)
```

**How to read the output.** The table shows the best bid, the best ask and the mid on the four ticks. The two buys were typed in at the ask and the two sells at the bid.

**Read the chart.** The line is the mid price. The two blue triangles sit 0.5 above the line and the first red triangle 0.5 below it, which is half of a bid-ask spread of 1. The last red triangle sits 1 below the line, because on that tick the bid is 4,321 and the ask is 4,323. With no position and no signal passed, the chart has the price panel only. The first pair of fills buys 10 at 4,320 and sells 10 at 4,323. The second buys 5 at 4,322 and sells 5 at 4,321.

**What to look for.** How far the triangles are from the line. That distance is what each fill paid compared with the mid, and it is the cost that `cost_bps` stands for in `run_backtest`.

**Common mistakes.**

- **Passing cumulative PnL to `report_from_pnl`.** It takes the PnL of each row. A running total gives a wrong equity curve and a wrong Sharpe ratio.
- **A `time` column that does not use the labels of the price index.** The triangles are drawn at the `time` values. With a date index, `time` must hold dates.
- **Fills with no `position_after` column.** The chart is drawn, and the hover text of each triangle shows `position after NaN`. Add the column if you know the position.

## Common mistakes

- **Trusting a total without reading the trades.** The five rows of the Start here section total 3.386, made of one round trip that won 4.593 and one that lost 1.207.
- **Judging a strategy by its share of winning round trips.** On the data with no edge 11 of 18 round trips won and the strategy lost 72.345.
- **Reading per-leg round trips of a hedged pair as trade results.** Run `round_trips` on the spread, with `cost_bps=0`, to get one row per trade.
- **Reading `target` and `pnl` on one row of the decision log as cause and effect.** The PnL of a row comes from the `held` column, which is the target of the row before.
- **Passing a signal that is not the one the strategy used.** Compute the signal in one function and call that function from the strategy.
- **Forgetting that warm-up rows are scored.** `run_full_backtest` scores every row it is given. Slice all of its inputs to start after the warm-up.
- **Leaving the log on around a parameter search.** It prints two lines per parameter set.
- **A chart that is missing after the notebook is turned into a web page.** Set the plotly renderer as in the first cell.
- **Comparing Sharpe ratios computed with different `periods_per_year`.** The basket report uses 10,000 rows per day and the pair reports use 252 rows per year.

## Summary

- `trade_log` has one row per trade, `round_trips` one row per entry-to-exit trade, and `decision_log` one row per timestamp. All three follow the rules of `run_backtest`, and their totals equal its totals.
- `set_logging(True)` prints one line per function call, `every_trade=True` adds one line per row with a trade, and `set_logging(False)` makes the functions silent again.
- `run_full_backtest` returns a report: a dict with the `run_backtest` table, the metrics, the bootstrap interval of the Sharpe ratio, the three tables, the PnL per asset and the inputs.
- Planted edge: total 78.122, interval 0.474 to 1.767, 26 of 27 spread round trips won. No edge: total $-72.345$, interval $-1.176$ to 0.084. Prosperity basket: 173.0 before costs, 320.0 of costs, total $-147.0$, interval $-6.189$ to 0.667.
- Each function in `charts` returns one interactive plotly Figure, drawn with `figure.show(config=charts.CHART_CONFIG)`.
- `save_dashboard` writes every chart and table of a report to one HTML file and `show_dashboard` draws the same page in the notebook. A tab appears only when the report has the data for it.
- `report_from_pnl` makes a report from a PnL series alone, and `charts.trades_chart` draws any table of fills with the columns `time`, `side`, `units` and `price`.

## Check your understanding

1. Prices $50, 52, 51, 53, 50$ and targets $0, 3, 3, -2, 0$, with no costs. Write the trade log (time, side, units, price) and the round trips (direction, entry and exit row, rows held, PnL).
2. A decision log row shows a target of $+1$, held $+1$, traded 0 and a PnL of $-2.5$. Which row's target earned the $-2.5$?
3. A round trip is opened on the last row of the data. What are its `rows_held`, its `gross_pnl` and its `still_open`?
4. With `set_logging(True)`, how many lines does a call to `run_full_backtest` print for a DataFrame of two assets with 30 rows that trade? How many more with `every_trade=True`?
5. On the data with no edge, 61% of the spread round trips made money. Use the average winner and the average loser of section 2.4 to show that the 18 round trips lose money in total.
6. Which keys does `report_from_pnl` return, and which tabs does its dashboard have?
7. A plotly chart is drawn in JupyterLab and is missing after the notebook is exported to HTML. What is the cause and what is the fix?

## Answers

1. Units held: $0, 0, 3, 3, -2$. Trade log: row 1 buy 3 at 52, row 3 sell 5 at 53, row 4 buy 2 at 50. Round trips: long from row 1 to row 3, held 2 rows, PnL $3 \times (51 - 52) + 3 \times (53 - 51) = 3$. Short from row 3 to row 4, held 1 row, PnL $(-2) \times (50 - 53) = 6$. The total is 9.
2. The row before. The PnL of a row is earned by the units in `held`, and `held` is the target of the previous row.
3. `rows_held` is 0 and `gross_pnl` is 0, because no price move came after the entry. `still_open` is `True`. Its `pnl` is minus the cost of opening it.
4. 8 lines: `run_backtest`, `decision_log`, `performance_metrics`, `bootstrap_sharpe_ci`, `trade_log`, `round_trips`, `per_asset_pnl` and `run_full_backtest`. With `every_trade=True` there are 30 more, one per row with a trade.
5. 11 winners at 4.200 make $11 \times 4.200 = 46.2$. 7 losers at $-16.866$ make $7 \times (-16.866) = -118.1$. The sum is $-71.9$, the PnL before costs of that report.
6. `result`, `metrics`, `sharpe_interval` and `settings`. The dashboard has the Overview and Risk tabs, plus one tab for each table passed in `extra_tables`.
7. The renderer stored only the chart's data (`plotly_mimetype`), which the exported page cannot draw. Set `plotly.io.renderers.default = "plotly_mimetype+notebook_connected"` before drawing and run the notebook again.

Next: lecture 07, Validation.