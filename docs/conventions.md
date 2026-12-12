# How this library works

Read this once before you go through the code. It explains how every function is set up, so you know what to change when your data looks different.

## The one rule

**Every function takes plain numpy arrays or pandas objects, and gives back plain numpy arrays or pandas objects.**

There are no special classes you have to build first. The whole point is that you should be looking at the *body* of a function (that's where the strategy actually lives) and not fighting with the inputs.

The data shapes you'll see:

| Name in the code | What it is |
|---|---|
| `prices` (Series) | One asset's price, one value per timestamp. The index is the time. |
| `prices` (DataFrame) | Several assets. One column per asset, one row per timestamp. |
| `book` | An order book as a DataFrame. One row per timestamp, columns `bid_price_1, bid_volume_1, ask_price_1, ask_volume_1, bid_price_2, ...`. Missing levels are NaN. |
| `positions` | What you *want* to hold, same shape as `prices`. +10 means long 10 units, -10 means short 10. |
| `pnl` | Profit and loss per timestamp, a Series. |

If your data comes in a different shape (say a dict of order books from an exchange API), write **one small function** that converts it into these shapes. Everything else in the library then works without changes. `systematic.orderbook` is where an order book gets turned into a price Series. After that point, everything works on Series.

## How a strategy is set up

Every strategy is a function that takes prices and returns target positions:

```python
def my_strategy(prices: pd.DataFrame, window: int = 50) -> pd.DataFrame:
    ...
    return positions   # same index and columns as prices
```

The positions at row `t` can only use data from rows `0..t`. The backtester then **shifts positions forward by one row**, so you trade on the *next* price after you see the signal. This stops look-ahead bias (accidentally using future data to make a decision), which is the most common way a backtest lies to you.

## Shared interfaces

Later modules are built against these signatures, so don't change them:

```python
# backtest/ (a folder of small files; every function is importable from systematic.backtest)
run_backtest(prices, positions, cost_bps=0.0, max_position=None) -> pd.DataFrame
#   columns: gross_pnl, cost, pnl, equity, turnover. Positions are shifted by 1 inside.
performance_metrics(pnl, periods_per_year=252) -> dict
#   total_pnl, sharpe, max_drawdown, hit_rate, ...
run_full_backtest(prices, positions, signals=None, cost_bps=0.0, max_position=None, periods_per_year=252) -> dict
#   result, metrics, sharpe_interval, trades, round_trips, asset_pnl, log, prices, positions, signals, settings
save_dashboard(report, path="backtest.html") -> Path   # the report dict as one interactive web page

# validation.py
train_test_split_time(data, train_frac=0.7) -> (train, test)   # never shuffles
walk_forward_splits(n, train_len, test_len, embargo=0, expanding=False) -> list[(train_idx, test_idx)]

# stats_tests.py
# every test returns a dict with at least {"stat", "p_value", "verdict"}
```

## Variable names

Name things after what they *are*. You should be able to read a line out loud and have it make sense.

| Don't | Do |
|---|---|
| `x`, `y`, `df2`, `tmp` | `spread`, `hedged_returns`, `train_prices`, `fair_value` |
| `b`, `a` | `price_b`, `price_a` (or the asset's name) |
| `w` | `basket_weights` |
| `n`, `k` (when it means something) | `n_days`, `window_length`, `n_factors` |
| `i`, `j` (for something other than a plain loop counter) | `level`, `day_index`, `asset_name` |

Short maths letters are fine **only** where the maths itself uses them and the name would be more confusing spelled out. In that case:

1. Write the formula in a comment.
2. Say what every symbol means in words.
3. Name the code variable after the meaning, and mention the symbol.

```python
# The OU model in discrete time:  spread_today = mean + phi * (spread_yesterday - mean) + noise
#   phi  = how much of yesterday's gap from the mean survives to today (between 0 and 1)
#   mean = the level the spread keeps getting pulled back to
# Half-life = how many steps until half of a gap is gone:  phi ** half_life = 0.5
persistence = 0.5 ** (1.0 / half_life)   # this is "phi" in the formula above
```

In notebooks, put the formula in LaTeX (`$\phi^{h} = 0.5$`) and right underneath it a sentence for every symbol. A formula with an unexplained symbol is a formula nobody reads.

## Docstrings

Every public function has the same sections, in this order:

```python
def zscore(prices: pd.Series, window: int = 50) -> pd.Series:
    r"""How far the price is from its recent average, in standard deviations.

    It is the price minus the mean of the last `window` prices, divided by
    their standard deviation.

    Why you'd use it: it puts any series on the same scale, so "2" always means
    "unusually high" whether the asset trades at 5 dollars or 5000.

    Args:
        prices: a pandas Series of prices, one per timestamp (e.g. the mid price).
        window: how many past rows to use. Bigger = smoother but slower to react.

    Returns:
        A pandas Series of z-scores with the same index as `prices`.
        The first `window - 1` values are NaN because there isn't enough history yet.

    Note: Changing this for your data:
        If you have bid/ask instead of one price, make a mid first with
        `orderbook.mid_price(book)`.

    Warning: When it breaks:
        On a trending price the z-score stays extreme for a long time, so a
        "sell when $z > 2$" rule keeps selling into the trend.

    Examples:
        >>> z = zscore(spread, window=50)
    """
```

- **Args** says what each input is, and what happens if you make it bigger or smaller.
- **Returns** says the shape you get back and where the NaNs are.
- **Changing this for your data** says what to edit if your data looks different.
- **When it breaks** says the situations where the method gives you garbage. Read this one.

**Docstrings have no formulas.** A docstring says in words what the function computes, using the argument names in backticks ("the price minus the mean of the last `window` prices, divided by their standard deviation"). The formula, with every symbol explained, lives in the lecture for that module, and the docstring can point there ("Lecture 04 has the formula"). A single symbol or a short condition is fine in `$...$` where it reads more clearly than words ("row $t$", "when $|z|$ goes above this"); use a raw docstring (`r"""..."""`) when there is a backslash.

**Maths in notebooks is LaTeX.** In notebook markdown, every formula or maths symbol goes in `$...$` (inline) or `$$...$$` (display, on its own lines with a blank line before and after). The docs site renders it. Write money as "5 dollars", never with a dollar sign, which would start a formula. **Code comments stay plain text** (`phi * yesterday + noise`), because nothing renders them.

## How the comments are written

If a real technical term matters, we use it and explain it in one sentence right there.

For example:

> So basically, this checks whether the spread keeps coming back to its average. If it does, we can trade it: sell when it's high, buy when it's low. The test we use is called ADF (Augmented Dickey-Fuller). It's a regression of today's change on yesterday's level, and the p-value tells you how likely you'd see this result if the series was actually a random walk. Small p-value (under 0.05) = good, the spread is probably **stationary**, which means it has a fixed average it keeps returning to. Obviously don't just trust one p-value though. If you test 100 pairs, about 5 will pass by pure luck. That's why we also do the multiple-testing correction further down.

And in code:

```python
# The hedge ratio is how many units of B we short for every 1 unit of A we buy.
# We get it from a regression of A on B: the slope tells us how A moves when B moves.
beta = np.polyfit(b, a, deg=1)[0]

# The spread is what's left over after hedging. If A and B really move together,
# this should bounce around a fixed level instead of wandering off.
spread = a - beta * b
```

Comment every line that isn't obvious. Don't comment `x = x + 1`.

## Tests

Every module has a `tests/test_<module>.py` that runs it on **fake data with a known answer**. For example, we generate a series that we *know* mean-reverts with a half-life of 20, and check that the half-life function gets roughly 20 back. If you change a function and the test breaks, you probably broke the maths.
