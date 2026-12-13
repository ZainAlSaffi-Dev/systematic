# 00b · pandas crash course

pandas is the library every function in `systematic/` takes as input and gives back as output. A price is a pandas **Series**, a table of prices is a pandas **DataFrame**, and every signal (returns, z-scores, spreads, positions, PnL) is built from about 50 pandas operations. This lecture walks through all of them: what each one computes, a tiny example you can check by eye, where the library uses it, and the mistake people make with it.

## What you'll be able to do after this lecture

- Build a Series or DataFrame from numbers or from a CSV file, and say what its index, columns and dtype are.
- Pick rows and columns by label (`.loc`), by position (`.iloc`) and by condition (boolean masks), and know which one you used.
- Compute returns, rolling averages, exponential averages, running totals and drawdowns, and write each one as a formula.
- Explain **index alignment**: why adding two Series matches rows by label, and why that produces NaN when the labels differ.
- Handle missing values without accidentally inventing prices or using the future.
- Read any line of the library's function bodies and say what every pandas call in it does.
- Read a file that is too big for memory in chunks, and get the same answer as reading it whole.

## What you need first

Lecture 00, the Python and numpy crash course: variables, lists, dicts, functions, numpy arrays, vectorised maths and `np.nan`. Nothing about finance.

**How to run it:** click a code cell and press `Shift + Enter`, top to bottom. Every example has 4 to 6 rows so you can check the displayed numbers on paper. Do that; it's the whole point.

```python
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from systematic import backtest, data, ml, orderbook, signals

%matplotlib inline
print("pandas version:", pd.__version__)
```

## Why pandas and not just numpy arrays

**The problem.** The Prosperity sample has 5 products, each with 2,000 order-book snapshots stamped with a `timestamp` (0, 100, 200, ...). Suppose one product is missing the snapshot at timestamp 300. In a numpy array, row 3 of that product is now timestamp 400 while row 3 of every other product is timestamp 300. Subtract the two arrays and you compare prices from different moments, with no error message. Every spread, hedge ratio and backtest built on that is wrong.

pandas fixes this by attaching a **label** to every row. The set of row labels is the **index**. When you combine two pandas objects, pandas matches rows by label, not by position. That one rule (index alignment, section 6) is the most important idea in this lecture. Everything else is a convenient name for a calculation you could write with a loop.

The lecture has 8 sections, in this order:

1. Building tables: `Series`, `DataFrame`, `.index`, `.columns`, `read_csv`, `set_index`, `reset_index`, `to_frame`, `to_numpy`, `.values`, `astype`, `to_numeric`, `copy`, and copy-on-write.
2. Selecting: `[]`, `.loc` vs `.iloc`, boolean masks, `.where`.
3. Missing data: `isna`, `dropna`, `fillna`, `ffill`.
4. Time-series tools: `shift`, `diff`, `pct_change`, `rolling`, `ewm`, `cumsum`, `cummax`.
5. Summary statistics: `mean`, `sum`, `max`, `min`, `std`, `var`, `quantile`, `rank`, `corr`, `cov`, `describe`, `value_counts`, `nunique`, `any`, `all`.
6. Combining: index alignment, `pd.concat`, `.join`, `.align`.
7. Element-wise transforms: `abs`, `sign`, `clip`, `round`, `replace`, `rename`, `drop`, `sort_values`.
8. Plotting: `.plot`.

Then section 9 puts them together on the real CROISSANTS order book.

---
# Section 1 · Building tables

**The problem.** The raw Prosperity file is one long CSV with all 5 products mixed together, prices stored as text until parsed, and the time stamp sitting in an ordinary column. Before any maths you need one table per product, indexed by time, with every number stored as a float. The operations in this section are how `data.load_order_book` does exactly that in 4 lines.

**Prerequisites:** lecture 00 (lists, dicts, numpy arrays).

## 1.1 `pd.Series`: one column of numbers with labels

A **Series** is a one-dimensional numpy array plus two extras:

- an **index**: one label per value (here, the timestamp);
- a **name**: one label for the whole column (here, `"price"`).

The values live in a numpy array, so all of numpy's vectorised maths works on them. The index is what makes it different from an array, because lookups and arithmetic go by label.

In the library, every single-asset input is a Series (`prices` in `signals.zscore`, `spread` in `ou.fit_ou`, `pnl` in `backtest.performance_metrics`). We'll use this 5-row price for most of the lecture:

```python
price = pd.Series([100.0, 102.0, 101.0, 104.0, 103.0], index=[0, 100, 200, 300, 400], name="price")
display(price.to_frame())             # draw it as a table (a Series is one column, so make it a 1-column table first)
print("values:", price.to_numpy())     # the numpy array inside
print(".values:", price.values)        # older name, same array
print("index :", list(price.index))    # the labels
print("name  :", price.name)
print("dtype :", price.dtype)          # the type of every value: float64 = 64-bit decimal number
```

**Read the output.** The bold left column (0, 100, ..., 400) is the index, not data. The column under the header `price` holds the values; the header is the Series' name. The `dtype` line says `float64`: every value is a 64-bit floating-point number, the same type numpy uses for `np.array([100.0, ...])`.

**`display` and `print`.** `print(table)` writes a table as lines of text. `display(table)` draws it as a formatted table with a header row and a bold index, which is easier to read, so this course uses `display` for every table. `display` draws a DataFrame as a table; a Series is a single column, so we first turn it into a 1-column DataFrame with `.to_frame()` (section 1.4). A table on the last line of a cell is displayed without calling anything. An empty cell in a displayed table shows as `NaN` (section 3).

**Compared with a plain Python list** `[100.0, 102.0, ...]`: both hold the values in order. The list has positions only (0 to 4) and `+` on two lists glues them end to end. A Series has positions **and** labels, and `+` adds values whose labels match.

**Compared with a numpy array:** same values, same vectorised maths (`price * 2` doubles each value). The array has no labels, so two arrays are always combined position by position.

**Common mistake:** building a Series without an index (`pd.Series([100.0, 102.0])`) gives the default labels 0, 1, 2, ... That looks harmless, but two Series built this way from different time windows will "match" on labels 0, 1, 2 even though they are different moments.

## 1.2 `pd.DataFrame`, `.index`, `.columns`

A **DataFrame** is several Series that share one index, stored side by side. Each column has a name; `.columns` lists them, `.index` lists the row labels. Shape is $N \times K$: $N$ rows (time steps) by $K$ columns (assets).

This is the `prices` shape from `docs/conventions.md`: one row per timestamp, one column per asset. `run_backtest`, `find_cointegrated_pairs` and `johansen_test` all take it. The easiest way to build one is from a dict `{column name: values}`:

```python
pair_prices = pd.DataFrame(
    {"A": [100.0, 101.0, 102.5, 101.0, 103.0], "B": [50.0, 50.4, 51.3, 50.6, 51.4]},
    index=[0, 100, 200, 300, 400],
)
display(pair_prices)
print("shape  :", pair_prices.shape)          # (rows, columns)
print("index  :", list(pair_prices.index))
print("columns:", list(pair_prices.columns))
print(type(pair_prices["A"]))                # one column of a DataFrame is a Series
```

**Read the output.** `shape` is `(5, 2)`: $N = 5$ rows, $K = 2$ columns. One column pulled out with `pair_prices["A"]` is a Series with the same index.

**Why stat arb needs it:** a pairs trade needs both prices at the same moments. Putting them in one DataFrame guarantees they share an index, so row 300 of A and row 300 of B are the same timestamp.

**Common mistake:** building a DataFrame from two Series with different indexes. pandas takes the **union** of the labels and fills the gaps with NaN (section 6). You get more rows than either input, and half of them are partly empty.

## 1.3 `pd.read_csv`, `set_index`, `astype`: how `data.load_order_book` works

`pd.read_csv(path, sep=";")` reads a text file into a DataFrame. `sep` is the character between columns: Prosperity files use `;`, most files use `,`. Each column gets a dtype from what's in it: whole numbers become `int64`, numbers with decimals or blanks become `float64` (a blank cell becomes NaN), text becomes `str`.

`.set_index("timestamp")` moves the `timestamp` column out of the data and makes it the index. `.astype(float)` converts every column to `float64`.

Here is the body of `data.load_order_book`, line by line:

```python
all_rows = pd.read_csv(path, sep=sep)
product_rows = all_rows[all_rows["product"] == product]
book_columns = [column for column in product_rows.columns if column.startswith(("bid_", "ask_"))]
return product_rows.set_index("timestamp")[book_columns].astype(float)
```

1. Read every row of the file (all 5 products).
2. Keep the rows whose `product` equals the one asked for. `all_rows["product"] == product` is a boolean mask (section 2.3).
3. Keep only the column names that start with `bid_` or `ask_`, which drops `day`, `product` and `mid_price`.
4. Make the timestamp the index, keep the book columns, and make every value a float. Volumes are whole numbers in the file; converting them to float lets NaN sit in empty levels (an `int64` column cannot hold NaN).

Let's run each step and check we get the same table as the library:

```python
all_rows = pd.read_csv(data.SAMPLE_DIR / "prosperity_basket_day.csv", sep=";")
print("raw file shape:", all_rows.shape)
display(all_rows.dtypes.head(6).to_frame("dtype"))

croissant_rows = all_rows[all_rows["product"] == "CROISSANTS"]
book_columns = [column for column in croissant_rows.columns if column.startswith(("bid_", "ask_"))]
my_book = croissant_rows.set_index("timestamp")[book_columns].astype(float)

library_book = data.load_order_book(data.SAMPLE_DIR / "prosperity_basket_day.csv", "CROISSANTS")
print("my table equals the library's:", my_book.equals(library_book))
my_book.head(4)
```

**Read the output.** The raw file has 10,000 rows (5 products $\times$ 2,000 timestamps) and 16 columns. `product` has dtype `str` (pandas 3 stores text as a dedicated string type). After filtering we have 2,000 rows of CROISSANTS with 12 float columns. `.equals` is `True`, which shows that the 4 lines above are the library function.

**Common mistakes:** forgetting `sep=";"` gives you a 1-column DataFrame where each row is one long string. Forgetting `set_index` leaves the index as row numbers 0 to 9,999 from the full file, so CROISSANTS rows would be labelled 1, 6, 11, ... and would not line up with any other product.

## 1.4 `reset_index`, `to_frame`

`.reset_index()` does the opposite of `set_index`: the index becomes an ordinary column and the new index is $0, 1, \dots, N-1$. With `drop=True` the old index is thrown away instead of kept as a column. `stats_tests.find_cointegrated_pairs` ends with `.sort_values("p_value").reset_index(drop=True)`: after sorting, the old row numbers are scrambled, and `reset_index(drop=True)` renumbers the rows $0, 1, 2, \dots$ so row 0 is the best pair.

`.to_frame()` turns a Series into a 1-column DataFrame, using the Series name as the column name. `strategies.zscore_reversion` uses it so a single-asset input can go through the same DataFrame code as a multi-asset one.

```python
print("price.to_frame(): a 1-column DataFrame called 'price'")
display(price.to_frame())
print("price.reset_index(): the old index becomes a column called 'index'")
display(price.reset_index())
print("price.reset_index(drop=True): the old index is thrown away; the labels are 0..4 now")
display(price.reset_index(drop=True).to_frame())
```

**Common mistake:** `reset_index(drop=True)` on a time series throws away the timestamps. Do it only on tables where the row number means nothing (like a ranked list of pairs), never on prices.

## 1.5 `to_numpy` and `.values`: leaving pandas

`.to_numpy()` returns the numpy array inside a Series or DataFrame, without the index. `.values` is the older name for the same thing; prefer `.to_numpy()`, because it's what the pandas docs recommend and it's the only one the library uses.

The library leaves pandas when a calculation has to go row by row with state, like `strategies.band_state_machine` (the position today depends on the position yesterday), or when handing data to scipy, statsmodels or sklearn, which expect plain arrays. `orderbook.vwap_mid` does it too, so it can use `np.where` and `np.nan_to_num` on a 2D array of all levels at once.

```python
price_array = price.to_numpy()
print(type(price_array), price_array)
print(pair_prices.to_numpy())          # a DataFrame becomes a 2D array: one row per timestamp
print(pair_prices.to_numpy().shape)
```

**Common mistake:** once you are in numpy, the labels are gone. If you then combine the array with a Series that has a different index, nothing matches by label any more (section 6.2). Convert at the last moment, and when you come back to pandas, pass the index explicitly: `pd.Series(result_array, index=prices.index)`, which is exactly what the last line of `orderbook.vwap_mid` does.

## 1.6 `astype` and `pd.to_numeric`: making columns numbers

`.astype(float)` converts every value to `float64`. It raises an error if any value can't be converted (a string like `"x"`). `pd.to_numeric(column, errors="coerce")` converts one column and turns anything that can't be parsed into NaN instead of raising.

The library uses `astype(float)` in both loaders and at the top of `run_backtest` (`price_table = _as_frame(prices).astype(float)`) so integer volumes and prices behave the same as decimal ones. `strategies._check_price_columns` refuses text columns and tells you to run `pd.to_numeric` first.

```python
text_prices = pd.Series(["101.5", "102", "bad tick", "103.25"])
print("before:", text_prices.dtype)
display(pd.to_numeric(text_prices, errors="coerce").to_frame("to_numeric"))    # "bad tick" becomes NaN

whole_volumes = pd.Series([10, 25, 40])
print(whole_volumes.dtype, "->", whole_volumes.astype(float).dtype)
```

**Common mistake:** `errors="coerce"` hides problems. If 300 rows of your file are corrupted, they all silently become NaN. After coercing, always count them: `converted.isna().sum()` (section 3).

## 1.7 `copy` and copy-on-write (pandas 3)

This environment runs pandas 3, where **copy-on-write** is always on. The rule is that **every result of indexing or of a method behaves as a separate copy**. Changing the result never changes the original. (Internally pandas shares the memory until one of them is written to, then copies; that's the "on write" part.)

What it changes in practice:

1. **Chained assignment does nothing.** `table["a"][0] = 5` is two steps: `table["a"]` makes a Series (a copy), then `[0] = 5` writes into that copy, which is thrown away. `table` is unchanged and pandas raises a `ChainedAssignmentError` warning.
2. **The fix is one step with `.loc`:** `table.loc[0, "a"] = 5` writes into `table` directly.
3. **A filtered table is its own table.** `high = table[table["a"] > 1]` and then changing `high` never touches `table`.
4. **`.copy()` is rarely needed on pandas objects any more.** In pandas 2 people wrote `.copy()` everywhere to be safe. In this library `.copy()` appears 3 times: twice on numpy arrays in `advanced.shrinkage`, where it matters because numpy has no copy-on-write (`new = old_array` followed by `new[0] = 5` changes `old_array` too), and once in `validation._scored_pnl`, which copies the strategy's positions before writing zeros into the first rows with `.iloc`, so the write can never reach a table the strategy still holds.

```python
table = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})

# Chained assignment: two steps, the write lands in a temporary copy.
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    table["a"][0] = 5
print("after table['a'][0] = 5   ->  a[0] is", table.loc[0, "a"], "| warning raised:", caught[0].category.__name__)

# One step with .loc: the write lands in the table.
table.loc[0, "a"] = 5
print("after table.loc[0, 'a'] = 5 ->  a[0] is", table.loc[0, "a"])

# numpy has no copy-on-write: two names, one array.
original_array = np.array([1.0, 2.0, 3.0])
same_array = original_array
same_array[0] = 99
print("numpy original after editing the other name:", original_array)
separate_array = original_array.copy()
separate_array[0] = -1
print("numpy original after editing a .copy():      ", original_array)
```

**Read the output.** After the chained version `a[0]` is still 1.0 and a `ChainedAssignmentError` was raised (we caught it so it doesn't clutter the page). After the `.loc` version it's 5.0. In numpy, editing `same_array` changed `original_array` to start with 99; editing the `.copy()` didn't.

**Common mistake:** copying a pandas 1 or 2 tutorial that sets values with `df[col][row] = value`. In pandas 3 it silently does nothing to `df` apart from that warning. Use `df.loc[row, col] = value`.

### Check your understanding (section 1)

1. A Series has values `[5.0, 6.0]` and index `[300, 400]`. What is its length, and what label does the value 6.0 have?
2. Why does `data.load_order_book` call `.astype(float)` even though the volumes in the file are whole numbers?
3. You run `prices["A"][100] = 0.0` in pandas 3. What happens to `prices`?
4. When is `.reset_index(drop=True)` safe, and when does it destroy information?

---
# Section 2 · Selecting rows and columns

**The problem.** A strategy needs "the croissant column", "the first 1,400 rows for training", "the rows where the z-score is above 2". Each of those is a selection, and pandas has three different ways to select (by name, by label, by position). Mixing them up gives you the wrong rows with no error.

**Prerequisites:** section 1.

## 2.1 `[]` on a DataFrame: columns

`table["A"]` returns the column called `A` as a Series. `table[["A", "B"]]` (a **list** of names inside the brackets) returns a DataFrame with those columns. `table["spread"] = ...` adds a new column, computed for every row at once.

```python
print('pair_prices["A"]: one name gives a Series')
display(pair_prices["A"].to_frame())
print('pair_prices[["B", "A"]]: a list of names gives a DataFrame, in the order you asked')
display(pair_prices[["B", "A"]])
pair_prices["spread"] = pair_prices["A"] - 2 * pair_prices["B"]   # new column from old ones
print("pair_prices after adding the spread column:")
display(pair_prices)
```

**Check by hand:** row 0 spread is $100 - 2 \times 50 = 0$; row 200 is $102.5 - 2 \times 51.3 = -0.1$. This is `signals.make_spread(price_a, price_b, hedge_ratio)` with hedge ratio 2: its body is `price_a - hedge_ratio * price_b`.

**Common mistake:** `pair_prices["A", "B"]` (no inner list) looks for one column whose name is the tuple `("A", "B")` and raises `KeyError`.

## 2.2 `.loc` vs `.iloc`

- `.loc[row_label, column_label]` selects by **label**: the index value and the column name. Slices with `.loc` **include** the end label.
- `.iloc[row_position, column_position]` selects by **position**: 0 is the first row, $-1$ the last. Slices with `.iloc` **exclude** the end position, same as Python lists and numpy arrays.

The library uses `.iloc` mostly for "the first $n$ rows" or "the last row" (`ml.pca_factors` takes `returns.iloc[:train_len]` as the training block). It uses `.loc` in `ml`, to pick rows by timestamp (`target.loc[predictions.index]` in its examples) and to write by mask (`positions.loc[predictions > threshold] = max_position` in `ml.predictions_to_positions`). For our `price` with index 0, 100, ..., 400:

```python
print("price.iloc[0]       =", price.iloc[0])          # first row by position
print("price.loc[100]      =", price.loc[100])         # the row labelled 100
print("price.iloc[-1]      =", price.iloc[-1])         # last row
print("price.iloc[1:3]     ->", price.iloc[1:3].to_dict())      # positions 1 and 2 (end excluded)
print("price.loc[100:300]  ->", price.loc[100:300].to_dict())   # labels 100, 200 AND 300 (end included)
print("pair_prices.loc[200, 'B'] =", pair_prices.loc[200, "B"])
print("pair_prices.iloc[2, 1]    =", pair_prices.iloc[2, 1])     # row 2, column 1 = the same cell
```

**Read the output.** `iloc[1:3]` gives 2 rows (positions 1 and 2), `loc[100:300]` gives 3 rows (labels 100, 200, 300). The idea is the same, and only the rule for the end differs. `loc[200, "B"]` and `iloc[2, 1]` both give 51.3 because label 200 is at position 2 and `B` is column 1.

**Why stat arb needs both:** a train/test split is positional ("first 70% of rows", `validation.train_test_split_time` uses `.iloc`), while "the prediction for timestamp 1500" is a label.

**Common mistake:** `price.loc[0]` and `price.iloc[0]` happen to agree here because label 0 is at position 0. After you drop the first row (say a NaN from `diff`), `.loc[0]` raises `KeyError` while `.iloc[0]` quietly gives you the new first row. With an index of 0, 100, 200, ..., `price.loc[1]` doesn't exist at all.

## 2.3 Boolean masks

A **boolean mask** is a Series of `True`/`False` with the same index as the data. You get one from any comparison: `price > 101` compares every value with 101. Putting the mask in brackets, `price[price > 101]`, keeps the rows where the mask is `True`.

Combine conditions with `&` (and), `|` (or) and `~` (not), with **brackets around each condition**, because `&` binds tighter than `>` in Python.

Uses in the library: `data.load_order_book` keeps one product with `all_rows["product"] == product`; `performance_metrics` computes the hit rate from `pnl[pnl != 0]` (rows where we had a position) and then `(traded_rows > 0).mean()`.

```python
is_high = price > 101
display(pd.DataFrame({"price": price, "price > 101": is_high}))
print("price[is_high]: only the rows where the mask is True")
display(price[is_high].to_frame())
print("between 101 and 103:", price[(price > 101) & (price < 104)].to_dict())
print("number of True values:", is_high.sum(), "| fraction True:", is_high.mean())
```

**Check by hand:** 102, 104, 103 are above 101, so 3 rows survive. Strictly between 101 and 104 there are only 102 and 103. `True` counts as 1 and `False` as 0, so `.sum()` counts the `True` rows (3) and `.mean()` gives the fraction ($3/5 = 0.6$). That is the whole hit-rate calculation in `performance_metrics`.

**Common mistakes:** writing `price > 101 & price < 104` without brackets raises an error; writing `and` instead of `&` raises "The truth value of a Series is ambiguous", because `and` needs one single `True`/`False` and a Series has 5 of them.

## 2.4 `.where`: keep values that pass, NaN the rest

`series.where(condition)` keeps the shape: where the condition is `True` the value stays, where it's `False` the value becomes NaN (or the `other=` value you pass). A mask in brackets **drops** rows; `.where` **keeps** every row and blanks some.

`orderbook.book_imbalance` ends with `(bid_volume - ask_volume) / total_volume.where(total_volume > 0)`. Where both sides of the book are empty, the total volume is 0, `.where` turns it into NaN, and dividing by NaN gives NaN instead of a division-by-zero `inf`. The row stays, so the result still lines up with every other Series on the same index.

```python
total_volume = pd.Series([15.0, 0.0, 40.0, 20.0], index=[0, 100, 200, 300])
volume_gap = pd.Series([5.0, 0.0, 20.0, -10.0], index=[0, 100, 200, 300])
display(pd.DataFrame({
    "total_volume": total_volume,
    "where(total > 0)": total_volume.where(total_volume > 0),
    "gap / total (raw)": volume_gap / total_volume,
    "gap / where(...)": volume_gap / total_volume.where(total_volume > 0),
}))
print("np.where gives a plain array:", np.where(total_volume > 0, total_volume, np.nan))
```

**Read the output.** At timestamp 100 the raw division is $0 / 0$, which is NaN in floating point and silently counts as "no information" anyway, but with a nonzero gap it would be $\pm\infty$. The `.where` version gives NaN by construction. The other rows give $5/15 = 0.333$, $20/40 = 0.5$, $-10/20 = -0.5$.

**Compared with `np.where(condition, a, b)`:** both pick element by element. `np.where` needs both branches and returns a bare array (no index); `Series.where` has the "else NaN" default and keeps the index.

**Common mistake:** reading `.where` as "filter". `price.where(price > 101)` still has 5 rows; to drop the blanked rows add `.dropna()`.

### Check your understanding (section 2)

1. A Series has index `[10, 20, 30, 40]`. What do `.loc[20:30]` and `.iloc[1:3]` return?
2. Why does `(pnl > 0).mean()` give a fraction between 0 and 1?
3. What's the difference between `price[price > 101]` and `price.where(price > 101)`?

---
# Section 3 · Missing data

**The problem.** In the Prosperity book most snapshots have only 1 or 2 price levels, so `bid_price_3` is empty in most rows. The first row of any return series has no previous price. The first $w - 1$ rows of a rolling average have too little history. pandas marks all of these with **NaN** ("not a number", `np.nan`), a special float value. What you do with them decides whether your backtest is honest.

**Prerequisites:** section 1; lecture 00 for `np.nan`.

Two facts about NaN carry everything below:

1. Any arithmetic with NaN gives NaN: $\text{NaN} + 1 = \text{NaN}$, so a missing input makes a missing output.
2. NaN is not equal to anything, itself included: `np.nan == np.nan` is `False`. So you can't find NaNs with `== np.nan`; you need `.isna()`.

## 3.1 `isna`

`.isna()` returns a boolean mask, `True` where the value is missing. `.isna().sum()` counts the gaps and `.isna().any()` says if there is at least one. On a DataFrame, `.isna().any()` gives one answer per column, and `.isna().any().any()` collapses that to one answer for the whole table, which is the input check at the top of `signals.basket_spread`.

```python
quotes = pd.Series([100.0, np.nan, 101.0, np.nan, 103.0], index=[0, 100, 200, 300, 400], name="quote")
display(pd.DataFrame({"quote": quotes, "isna": quotes.isna()}))
print("missing count:", quotes.isna().sum())
print("np.nan == np.nan is", np.nan == np.nan)
print("mean skips NaN:", quotes.mean(), "| numpy mean of the same array:", np.mean(quotes.to_numpy()))
print("CROISSANTS book, missing values per column:")
display(library_book.isna().sum().to_frame("missing values"))
```

**Read the output.** 2 values are missing. pandas statistics skip NaN by default: `quotes.mean()` is $(100 + 101 + 103) / 3 = 101.333$. Plain numpy doesn't skip: `np.mean` of the same array is NaN (numpy has a separate `np.nanmean` for skipping). On the real CROISSANTS book, level 1 is never empty, levels 2 and 3 are mostly empty, which is why `vwap_mid` has to treat empty levels as zero volume.

## 3.2 `dropna`, `fillna`, `ffill`

- `.dropna()` removes rows that contain NaN. On a DataFrame, a row goes if **any** column in it is NaN.
- `.fillna(value)` replaces NaN with a fixed value.
- `.ffill()` (**forward fill**) replaces each NaN with the last non-missing value above it. The first rows stay NaN if there's nothing above them.

Which one is right depends on what the NaN means:

| NaN means | Right tool | Library example |
|---|---|---|
| "no data yet" (warm-up of a rolling window, first return) | `dropna` | `ml.align_features_and_target`; the NaN errors in `stats_tests` tell you to `.dropna()` first |
| "nothing there", and nothing really is zero | `fillna(0)` | `run_backtest`: `target_units.shift(1).fillna(0.0)` (before the first row you hold 0 units); `book_imbalance`: empty level has 0 volume |
| "no new quote, the old one still stands" | `ffill` | the `orderbook.mid_price` docstring suggests `mid_price(book).ffill()` for snapshots with an empty side; `strategies.ema_reversion` refuses NaN prices and suggests `prices.ffill()` |

```python
display(pd.DataFrame({
    "quote": quotes,
    "fillna(0)": quotes.fillna(0),
    "ffill()": quotes.ffill(),
}))
print("quotes.dropna(): the rows with a missing quote are removed")
display(quotes.dropna().to_frame())
starts_missing = pd.Series([np.nan, 100.0, np.nan])
print("ffill can't fill the first row:", starts_missing.ffill().to_list())
```

**Read the output.** `fillna(0)` turns the missing quotes into prices of 0, which would show up as a 100% crash and a 100% recovery in the returns, which is badly wrong for a **price**. `ffill` carries 100 into timestamp 100 and 101 into timestamp 300, which is what a stale quote means. `dropna` keeps 3 rows and leaves gaps in the index (0, 200, 400).

**Why `ffill` is safe and `bfill` isn't:** forward fill only uses values from rows **above**, so at time $t$ it uses data from $t$ or earlier. Backward fill (`bfill`) copies the **next** value up, which is information from the future.

**Common mistake:** `fillna(0)` on prices. Only fill with 0 where 0 is the true value (positions, volumes, PnL on a day with no position).

### Check your understanding (section 3)

1. Why does `quotes == np.nan` give all `False` even where values are missing?
2. You `dropna()` a DataFrame with 3 assets, where asset C has a NaN in 50% of rows. How many rows do you lose, and what's a better option?
3. Why is `shift(1).fillna(0.0)` the right fill for positions in `run_backtest` but `fillna(0)` the wrong fill for prices?

```python
figure, chart = plt.subplots(figsize=(8, 3))
quotes.fillna(0).plot(ax=chart, marker="o", color="C3", label="fillna(0): two fake prices of 0")
quotes.ffill().plot(ax=chart, marker="o", color="C0", label="ffill(): the last known quote carried forward")
quotes.plot(ax=chart, marker="o", linestyle="none", color="k", markersize=10, label="the 3 quotes we really have")
chart.set_xlabel("timestamp")
chart.set_ylabel("price")
chart.legend()
chart.set_title("Two ways to fill the 2 missing quotes");
```

**Read the chart.** The black dots are the 3 real quotes. The blue line (`ffill`) stays at the last real quote until a new one arrives. The red line (`fillna(0)`) drops to 0 and comes back, twice: a return series computed from it would contain two moves of $-100\%$ that never happened.

---
# Section 4 · Time-series tools

**The problem.** Every signal in stat arb is a function of past prices: yesterday's price, the change since yesterday, the average of the last 50 ticks, the total PnL so far. Writing these as loops is slow and the loop index is easy to get off by one, which is exactly how the future leaks into a backtest. pandas has one method per calculation, and each one has a precise formula.

**Prerequisites:** sections 1 to 3.

**Notation for this section.** $p_t$ is the price at row $t$ (row 0 is the first row). In our 5-row example $p_0 = 100$, $p_1 = 102$, $p_2 = 101$, $p_3 = 104$, $p_4 = 103$. "Row $t$" means position $t$, whatever the index label is.

## 4.1 `shift`: look at another row

`.shift(k)` moves every value **down** $k$ rows, so row $t$ of the result holds $p_{t-k}$. The top $k$ rows have nothing to receive and become NaN. The index does not move; only the values do.

$$
\text{price.shift}(1)_t = p_{t-1}
$$

`.shift(-1)` moves values **up**: row $t$ holds $p_{t+1}$, the **next** price. At time $t$ you don't know $p_{t+1}$ yet, so any signal built from `shift(-1)` is **look-ahead**: it uses information that didn't exist when the decision was made, and the backtest is fake.

The library uses `shift(1)` in `run_backtest`: `held_units = target_units.shift(1).fillna(0.0)`. The position you decide at row $t-1$ is the one you hold during the move from $t-1$ to $t$. `shift(-horizon)` appears only in `ml.make_target`, which builds the **answer** a model is graded against (the future return) and is never used as an input.

```python
display(pd.DataFrame({
    "price": price,
    "shift(1): p[t-1]": price.shift(1),
    "shift(2): p[t-2]": price.shift(2),
    "shift(-1): p[t+1] FUTURE": price.shift(-1),
}))
```

**Read the output.** At timestamp 200 ($t = 2$, price 101) `shift(1)` shows 102 (the previous row) and `shift(-1)` shows 104 (the next row). A rule like "buy at $t$ if `price.shift(-1) > price`" would buy at 101 knowing it goes to 104, which is a perfect and impossible strategy. `backtest.perfect_foresight_positions` builds exactly that on purpose as an upper bound, so you can see how good a fake backtest looks.

**Common mistake:** `shift(-1)` anywhere in a signal or feature. Search your code for it; every hit outside the target needs a reason.

## 4.2 `diff` and `pct_change`: changes and returns

`.diff()` is today minus yesterday. `.pct_change()` is the change divided by yesterday's price, the **simple return**:

$$
\Delta p_t = p_t - p_{t-1}, \qquad r_t = \frac{p_t - p_{t-1}}{p_{t-1}} = \frac{p_t}{p_{t-1}} - 1 = \frac{\Delta p_t}{p_{t-1}}
$$

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $p_t$ | price at row $t$ | the mid price (or close) at row $t$ | 4,300 for CROISSANTS, 100 in the toy example |
| $\Delta p_t$ | price change | `price.diff()`, in price units | a few ticks: $\pm 1$ to $\pm 3$ |
| $r_t$ | simple return | `price.pct_change()`, unitless | std about $0.00007$ per tick for CROISSANTS (section 9) |

The first row of both is NaN (no $p_{-1}$). Each is a one-liner made from `shift`: `price - price.shift(1)` and `price / price.shift(1) - 1`.

**When to use which.** $\Delta p_t$ is in price units, so it's what PnL is made of: holding $q$ units over the move earns $q \, \Delta p_t$. That's why `run_backtest` uses `price_table.diff()`. $r_t$ is unitless, so it compares assets with different price levels: a 2-tick move is 2% on a 100-dollar asset and 0.0034% on the 59,000-dollar PICNIC_BASKET1. `signals.simple_returns` is `prices.pct_change()`, and `signals.log_returns` is $\ln p_t - \ln p_{t-1}$, written `np.log(prices).diff()`. For small moves $\ln(1 + r_t) \approx r_t$, so the two agree to about $r_t^2 / 2$.

```python
changes = pd.DataFrame({
    "price": price,
    "diff()": price.diff(),
    "pct_change()": price.pct_change().round(6),
    "log return": signals.log_returns(price).round(6),
})
display(changes)
print("library simple_returns matches pct_change:", signals.simple_returns(price).equals(price.pct_change()))
```

**Check by hand:** $\Delta p_1 = 102 - 100 = 2$ and $r_1 = 2 / 100 = 0.02$. $\Delta p_2 = -1$ and $r_2 = -1/102 = -0.009804$. $r_3 = 3/101 = 0.029703$. The log return at $t = 1$ is $\ln(1.02) = 0.019803$, which is $0.02 - 0.0002$: the gap is $r_1^2/2 = 0.0002$, as the formula said.

**Common mistakes:** computing `pct_change` on a spread that crosses zero (dividing by a price near 0 gives huge numbers; use `diff` for spreads). And `pct_change()` on a series with NaN gaps: in pandas 3 it does **not** fill the gaps first, so the return after a gap is NaN. Fill or drop the gaps yourself first so you know which one happened.

## 4.3 `rolling`: statistics over a moving window

`.rolling(w)` groups, at each row $t$, the **current row and the $w - 1$ rows before it**. Then a statistic (`.mean()`, `.std()`, `.var()`, `.cov(other)`) is computed inside that window. The rolling mean:

$$
\bar{p}_t = \frac{1}{w}\sum_{k=0}^{w-1} p_{t-k}
$$

Read it right to left: $k$ counts how many rows back you look, from $k = 0$ (today) to $k = w-1$; you add those $w$ prices and divide by $w$. The window only goes backwards, so there is no look-ahead.

The rolling standard deviation uses the same window and divides by $w - 1$:

$$
s_t = \sqrt{\frac{1}{w-1}\sum_{k=0}^{w-1} \left(p_{t-k} - \bar{p}_t\right)^2}
$$

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $w$ | window length | number of rows in each window, `window` in the code | 3 in the toy example; 50 is the default of `signals.zscore` |
| $k$ | lag | how many rows back from $t$, $0 \le k \le w-1$ | 0, 1, 2 |
| $\bar{p}_t$ | rolling mean | average of the last $w$ prices | about $p_t$ give or take a few ticks |
| $s_t$ | rolling std | typical distance of those $w$ prices from $\bar{p}_t$ | 1 to 2 in the toy example |

**Why $w - 1$ and not $w$.** The deviations $p_{t-k} - \bar{p}_t$ are measured from a mean computed out of the same $w$ numbers, and they always add up to exactly 0. So once you know $w-1$ of them the last one is fixed: only $w - 1$ of them are free (the **degrees of freedom**). Using the fitted mean makes the squared deviations smaller on average than they would be around the true mean, by a factor $(w-1)/w$. Dividing by $w-1$ instead of $w$ cancels that factor exactly, so $s_t^2$ is an **unbiased** estimate of the variance. pandas calls the subtracted 1 `ddof` ("delta degrees of freedom") and defaults to `ddof=1`. numpy's `np.std` defaults to `ddof=0` (divide by $w$). More on this in section 5.2.

The first $w-1$ rows are NaN, because the window isn't full yet. `min_periods=` lets it start earlier with a shorter window; the library doesn't use it, so warm-up rows are honest NaNs.

**Where the library uses it:** `signals.zscore` is

```python
rolling_mean = prices.rolling(window).mean()
rolling_std = prices.rolling(window).std()
return (prices - rolling_mean) / rolling_std
```

which is $z_t = (p_t - \bar{p}_t) / s_t$: how many rolling standard deviations the price is above its rolling mean. `signals.bollinger_bands` is $\bar{p}_t \pm 2 s_t$, and `signals.rolling_hedge_ratio` is `price_a.rolling(window).cov(price_b) / price_b.rolling(window).var()`.

```python
window_length = 3
rolling_table = pd.DataFrame({
    "price": price,
    "rolling(3).mean()": price.rolling(window_length).mean().round(4),
    "rolling(3).std()": price.rolling(window_length).std().round(4),
})
rolling_table["z by hand"] = ((price - rolling_table["rolling(3).mean()"]) / price.rolling(window_length).std()).round(4)
rolling_table["signals.zscore"] = signals.zscore(price, window=window_length).round(4)
display(rolling_table)
```

**Check by hand.** At $t = 2$ the window is $\{100, 102, 101\}$: $\bar{p}_2 = 303/3 = 101$. Deviations are $-1, 1, 0$, squares add to 2, divide by $w - 1 = 2$ to get 1, so $s_2 = 1$ and $z_2 = (101 - 101)/1 = 0$. At $t = 3$ the window is $\{102, 101, 104\}$: $\bar{p}_3 = 307/3 = 102.3333$; squared deviations $0.1111 + 1.7778 + 2.7778 = 4.6667$, divided by 2 is 2.3333, so $s_3 = 1.5275$ and $z_3 = (104 - 102.3333)/1.5275 = 1.0911$. The by-hand column and `signals.zscore` agree.

**Common mistakes:** (1) using the full-sample mean and std instead of rolling ones (`(price - price.mean()) / price.std()`). The full-sample mean includes future prices, so that z-score is look-ahead. (2) `rolling(w, center=True)` centres the window on $t$, which uses $w/2$ future rows. Never use it for signals.

**The same three lines on real data.** The 5-row example is for checking by hand. On 500 ticks of the CROISSANTS mid price, with a window of 50 rows, the rolling mean, the band of 2 rolling standard deviations around it, and the z-score look like this:

```python
croissant_mid = orderbook.mid_price(library_book)
first_500 = croissant_mid.iloc[:500]
rolling_mean = first_500.rolling(50).mean()
rolling_std = first_500.rolling(50).std()

figure, (price_chart, score_chart) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
first_500.plot(ax=price_chart, drawstyle="steps-post", alpha=0.6, label="mid price")
rolling_mean.plot(ax=price_chart, color="C1", label="rolling(50).mean()")
price_chart.fill_between(first_500.index, rolling_mean - 2 * rolling_std, rolling_mean + 2 * rolling_std,
                         color="C1", alpha=0.2, label="rolling mean +/- 2 rolling std")
price_chart.set_ylabel("price")
price_chart.legend()
price_chart.set_title("CROISSANTS mid, first 500 ticks")

signals.zscore(first_500, window=50).plot(ax=score_chart, color="C2", label="z-score, window 50")
for level in (-2, 0, 2):
    score_chart.axhline(level, color="k", lw=1, ls="--" if level else "-")
score_chart.set_xlabel("timestamp")
score_chart.set_ylabel("z-score")
score_chart.legend()
plt.tight_layout();
```

**Read the chart.** The orange line, the band and the z-score all start at row 49: before that the window is not full, so they are NaN and nothing is drawn for them. In the top panel the orange line follows the price with a delay, because it averages the last 50 rows. In the bottom panel the z-score is 0 when the price sits on its rolling mean, and it crosses the dashed lines at $\pm 2$ exactly when the price leaves the shaded band in the top panel. That crossing is the entry signal of lecture 03.

## 4.4 `ewm`: exponentially weighted averages

A rolling mean gives the last $w$ prices weight $1/w$ each and everything older weight 0. An **exponentially weighted moving average** (EMA) gives every past price a weight that shrinks by a constant factor per row, so the newest price counts most and no price loses all of its weight at once. With `adjust=False` it's this recursion:

$$
m_0 = p_0, \qquad m_t = \alpha \, p_t + (1 - \alpha) \, m_{t-1}
$$

Unroll it once ($m_{t-1} = \alpha p_{t-1} + (1-\alpha) m_{t-2}$, substitute) and keep going, and the weight on $p_{t-k}$ is

$$
m_t = \sum_{k=0}^{t-1} \alpha (1-\alpha)^k \, p_{t-k} \; + \; (1-\alpha)^t \, p_0
$$

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $m_t$ | EMA at row $t$ | the weighted average, `prices.ewm(...).mean()` | close to $p_t$ |
| $\alpha$ | smoothing factor | weight on the newest price, $0 < \alpha \le 1$ | $0.5$ for span 3; $2/21 \approx 0.095$ for span 20 |
| $1 - \alpha$ | decay per row | how much of the old average survives each row | 0.5 for span 3 |
| span | span | `span=` in the code; sets $\alpha = 2/(\text{span} + 1)$ | 20 is the default of `signals.ema` |

**Why $\alpha = 2/(\text{span}+1)$:** with that choice the average age of the weights, $\sum_k k \, \alpha (1-\alpha)^k = (1 - \alpha)/\alpha$, equals $(\text{span} - 1)/2$, which is the average age of the prices in a plain rolling window of length span. So `ewm(span=20)` and `rolling(20)` look back about equally far on average.

**`adjust=True` (the pandas default) vs `adjust=False`.** With `adjust=True` pandas divides by the sum of the weights actually used, $\sum_{k=0}^{t} (1-\alpha)^k$, which differs from the recursion only in the first few dozen rows. `signals.ema` passes `adjust=False` so the code matches the one-line recursion you'd write by hand.

**Compared with `rolling(w).mean()`:** both are averages of past prices only, both lag behind the price. The rolling mean drops a price completely after $w$ rows, which makes the average jump when a big price leaves the window; the EMA fades it out, so it moves more smoothly and needs no warm-up NaNs.

```python
ema_table = pd.DataFrame({
    "price": price,
    "ewm(span=3, adjust=False)": price.ewm(span=3, adjust=False).mean(),
    "signals.ema(span=3)": signals.ema(price, span=3),
    "ewm(span=3) adjust=True": price.ewm(span=3).mean().round(4),
})
display(ema_table)
smoothing = 2 / (3 + 1)     # alpha in the formula
weights = [smoothing * (1 - smoothing) ** lag for lag in range(4)]
print("weights on p[t], p[t-1], p[t-2], p[t-3]:", weights)
```

**Check by hand** with $\alpha = 0.5$: $m_0 = 100$; $m_1 = 0.5 \times 102 + 0.5 \times 100 = 101$; $m_2 = 0.5 \times 101 + 0.5 \times 101 = 101$; $m_3 = 0.5 \times 104 + 0.5 \times 101 = 102.5$; $m_4 = 0.5 \times 103 + 0.5 \times 102.5 = 102.75$. Weights on the last four prices: $0.5, 0.25, 0.125, 0.0625$. The `adjust=True` column differs a bit in rows 1 to 4 (e.g. 101.3333 at row 1), which is the start-up difference described above.

**Common mistake:** mixing up `span`, `alpha`, `com` and `halflife`. They are four ways to set the same $\alpha$; pass exactly one, and check which one a formula in a paper means.

## 4.5 `cumsum` and `cummax`: running totals and running peaks

`.cumsum()` gives the running total: row $t$ holds $\sum_{j=0}^{t} x_j$. `.cummax()` gives the running maximum: row $t$ holds $\max_{j \le t} x_j$. Both only look at rows up to $t$.

The library uses both in two lines of `backtest.performance_metrics`:

$$
E_t = \sum_{j=0}^{t} \pi_j, \qquad P_t = \max\left(0, \max_{j \le t} E_j\right), \qquad \text{MDD} = \max_t \,(P_t - E_t)
$$

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $\pi_j$ | PnL at row $j$ | money made or lost over row $j$, the `pnl` Series | $-2$ to $3$ in the example below |
| $E_t$ | equity | total PnL so far, `pnl.cumsum()` | starts near 0 |
| $P_t$ | running peak | highest equity so far, floored at 0, `equity.cummax().clip(lower=0.0)` | never decreases |
| $\text{MDD}$ | maximum drawdown | worst fall from a peak, `(running_peak - equity).max()` | 3 in the example |

The floor at 0 is there because equity is 0 before the first row, so a strategy that loses money from day one still has a peak of 0 to fall from. `data.random_walk` also uses `cumsum`: adding up random steps gives a random-walk price.

```python
pnl = pd.Series([2.0, -1.0, 3.0, -1.0, -2.0], index=[0, 100, 200, 300, 400], name="pnl")
equity = pnl.cumsum()
running_peak = equity.cummax().clip(lower=0.0)
drawdown = running_peak - equity
display(pd.DataFrame({"pnl": pnl, "equity (cumsum)": equity, "peak (cummax)": running_peak, "drawdown": drawdown}))
print("max drawdown by hand:", drawdown.max())
print("performance_metrics :", backtest.performance_metrics(pnl)["max_drawdown"])
print("cumsum of diff gives back the price move:", (price.diff().cumsum() + price.iloc[0]).to_list())
```

```python
# The same four columns as a picture.
figure, chart = plt.subplots(figsize=(8, 3.2))
equity.plot(ax=chart, marker="o", label="equity = pnl.cumsum()")
running_peak.plot(ax=chart, marker="o", ls="--", color="C2", label="peak = equity.cummax()")
chart.fill_between(equity.index, equity, running_peak, color="C3", alpha=0.25, label="drawdown = peak - equity")
chart.set_xlabel("timestamp")
chart.set_ylabel("money")
chart.legend()
chart.set_title("Equity, its running peak, and the drawdown between them");
```

**Check by hand:** equity is $2, 1, 4, 3, 1$ and its running peak is $2, 2, 4, 4, 4$, so the drawdown is $0, 1, 0, 1, 3$ and its maximum is 3, the same as the library. In the chart the drawdown is the height of the shaded area: it is widest at the last row, where the equity is 1 and the peak is still 4. The last line shows `cumsum` undoes `diff`: adding up the price changes and putting back $p_0$ rebuilds $100, 102, 101, 104, 103$ (the first row is NaN because `diff` starts with NaN; `cumsum` skips it and leaves it NaN).

**Common mistake:** using `cumsum` on returns to get the price path. Simple returns **compound**: the price is $p_0 \prod_j (1 + r_j)$, which is `(1 + returns).cumprod()`, not a sum. Adding returns is only exact for log returns.

### Check your understanding (section 4)

1. Write `price.diff()` using only `price` and `shift`. Then write `price.pct_change()` the same way.
2. With $w = 4$, how many NaN rows does `rolling(4).mean()` start with, and why?
3. For `ewm(span=9, adjust=False)`, what is $\alpha$, and what weight does the price 2 rows ago get?
4. A feature column is `price.shift(-1) - price`. What's wrong with using it as a model input, and where is it allowed?
5. Equity goes $0, 5, 3, 8, 2$. What is the maximum drawdown?

---
# Section 5 · Summary statistics

**The problem.** After a backtest you have 2,000 PnL numbers; after a pair scan you have 1,225 p-values (50 Algothon assets give $50 \times 49 / 2$ pairs). You need single numbers that describe them: average, spread, worst case, how two series move together. Each statistic below is one method call, and each has a choice inside it (which axis, which $n$ to divide by) that changes the answer.

**Prerequisites:** sections 1 and 4.3 (for $n-1$).

## 5.1 `mean`, `sum`, `max`, `min` and the `axis` argument

On a Series these return one number. On a DataFrame they return one number **per column** by default (`axis=0`: collapse the rows). With `axis=1` they collapse the columns and give one number **per row**. All of them skip NaN.

$$
\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i
$$

`run_backtest` adds PnL across assets with `gross_pnl_per_asset.sum(axis=1)`: one total per timestamp. `.idxmax()` gives the **label** where the max happened.

```python
print("mean:", price.mean(), "| sum:", price.sum(), "| max:", price.max(), "at label", price.idxmax(), "| min:", price.min())
per_asset_pnl = pd.DataFrame({"A": [1.0, -2.0, 3.0], "B": [0.5, 0.5, -1.0]}, index=[0, 100, 200])
print("sum per column (axis=0):", per_asset_pnl.sum().to_dict())
print("sum per row    (axis=1):", per_asset_pnl.sum(axis=1).to_dict())
```

**Check by hand:** $\bar{p} = (100 + 102 + 101 + 104 + 103)/5 = 510/5 = 102$. Per column, A totals $1 - 2 + 3 = 2$ and B totals $0$. Per row, the totals are $1.5, -1.5, 2.0$ (the strategy's PnL at each timestamp).

**Common mistake:** forgetting `axis=1` when you mean "per timestamp". You get one number per asset, and since it's still a Series nothing errors.

## 5.2 `std` and `var`: ddof=1 in pandas, ddof=0 in numpy

The sample variance and standard deviation:

$$
s^2 = \frac{1}{n - \text{ddof}}\sum_{i=1}^{n} (x_i - \bar{x})^2, \qquad s = \sqrt{s^2}
$$

pandas uses `ddof=1` (divide by $n-1$) and numpy uses `ddof=0` (divide by $n$). Section 4.3 gave the reason for $n-1$: the deviations are measured from $\bar{x}$, which was fitted to the same data, so only $n-1$ of them are free and dividing by $n$ comes out too small on average by a factor $(n-1)/n$.

`performance_metrics` computes the Sharpe ratio as $\bar{\pi} / s_\pi \times \sqrt{252}$ with `pnl.std(ddof=1)`. On 5 rows the choice moves $s$ by 12%, while on 2,000 rows it moves it by 0.025%, which is why it matters most on short samples.

```python
print("pandas price.std()       (ddof=1):", round(price.std(), 4), "| var:", price.var())
print("numpy  np.std(array)     (ddof=0):", round(np.std(price.to_numpy()), 4))
print("numpy  np.std(..., ddof=1)       :", round(np.std(price.to_numpy(), ddof=1), 4))
print("ratio of the two:", round(price.std() / np.std(price.to_numpy()), 4), "= sqrt(5/4) =", round(np.sqrt(5 / 4), 4))
```

**Check by hand:** the deviations from 102 are $-2, 0, -1, 2, 1$, and their squares add to $4 + 0 + 1 + 4 + 1 = 10$. pandas gives $s^2 = 10/4 = 2.5$ and $s = 1.5811$, while numpy gives $10/5 = 2$ and $s = 1.4142$. The ratio is $\sqrt{5/4} = 1.1180$.

**Common mistake:** computing a std with numpy in one place and pandas in another and then wondering why two z-scores that should be identical differ. Pick one and pass `ddof` explicitly when you mix them.

## 5.3 `quantile` and `rank`

`.quantile(q)` returns the value below which a fraction $q$ of the data lies. pandas sorts the values $x_{(0)} \le \dots \le x_{(n-1)}$, finds the position $h = q (n - 1)$, and interpolates linearly between the two sorted values around $h$. `.quantile(0.5)` is the median.

`.rank()` replaces each value by its position in sorted order, starting at 1. Ties get the average of their positions.

The library needs quantiles for bootstrap confidence intervals: `backtest.bootstrap_sharpe_ci` takes the 2.5% and 97.5% quantiles of 1,000+ resampled Sharpe ratios as the 95% interval. It works on a numpy array there, so it calls `np.quantile`, which uses the same linear interpolation as the pandas method by default. Ranks are what **Spearman correlation** (the default of `ml.information_coefficient`) is made of: Pearson correlation computed on `.rank()` of each series instead of the raw values, which makes it insensitive to a few huge outliers.

```python
print("sorted prices:", sorted(price.to_list()))
print("quantile(0.5) =", price.quantile(0.5), "| quantile(0.25) =", price.quantile(0.25), "| quantile(0.9) =", price.quantile(0.9))
display(pd.DataFrame({"price": price, "rank()": price.rank()}))
print("ties:", pd.Series([3.0, 1.0, 4.0, 1.0]).rank().to_list())
```

**Check by hand:** sorted, the prices are $100, 101, 102, 103, 104$ with $n = 5$. For $q = 0.5$: $h = 0.5 \times 4 = 2$, the value at sorted position 2 is 102. For $q = 0.25$: $h = 1$, value 101. For $q = 0.9$: $h = 3.6$, so 60% of the way from 103 to 104, which is 103.6. In the ranks, 100 is the smallest and gets 1, and 104 is the largest and gets 5. In the ties example the two 1.0s share positions 1 and 2, so both get 1.5.

**Common mistake:** reading `quantile(0.05)` of PnL on 20 rows as "the worst 5% loss", because that's one or two data points, with a huge error bar.

## 5.4 `cov` and `corr`

**Covariance** measures whether two series are above their means at the same time:

$$
\operatorname{cov}(a, b) = \frac{1}{n-1}\sum_{i=1}^{n} (a_i - \bar{a})(b_i - \bar{b})
$$

It is positive if they tend to move together and negative if they tend to move in opposite directions. Its units are (units of $a$) $\times$ (units of $b$), so its size is hard to read. **Correlation** divides out both standard deviations, which makes it unitless and bounded:

$$
\rho(a, b) = \frac{\operatorname{cov}(a, b)}{s_a \, s_b}, \qquad -1 \le \rho \le 1
$$

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $\bar{a}, \bar{b}$ | means | average of each series | 0.5 and 1 below |
| $\operatorname{cov}(a,b)$ | covariance | average product of deviations, divided by $n - 1$ | 2.6667 below |
| $s_a, s_b$ | standard deviations | from 5.2, `ddof=1` | 2.0817 and 1.4142 below |
| $\rho$ | correlation | covariance on a unitless scale | 0.9058 below; 0.993 for Algothon `ALGO` vs the mean of the other 50 |

**Why stat arb needs it:** the OLS hedge ratio of $a$ on $b$ is $\operatorname{cov}(a, b) / \operatorname{var}(b)$, which is the exact formula in `signals.rolling_hedge_ratio` (on a rolling window). `advanced.factors` uses `.corr()` on the whole returns table to get the $K \times K$ correlation matrix that PCA is run on.

```python
change_a = pd.Series([1.0, -2.0, 3.0, 0.0])
change_b = pd.Series([2.0, -1.0, 2.0, 1.0])
print("cov(a, b) =", round(change_a.cov(change_b), 4), "| var(b) =", change_b.var())
print("corr(a, b) =", round(change_a.corr(change_b), 4))
print("hedge ratio cov/var =", round(change_a.cov(change_b) / change_b.var(), 4),
      "| np.polyfit slope =", round(np.polyfit(change_b, change_a, deg=1)[0], 4))
display(pd.DataFrame({"a": change_a, "b": change_b}).cov())    # on a DataFrame: the full matrix
```

```python
# The hedge ratio cov/var is the slope of the least-squares line through the points (b, a).
slope, intercept = np.polyfit(change_b, change_a, deg=1)
line_ends = np.array([change_b.min(), change_b.max()])
figure, chart = plt.subplots(figsize=(5, 4))
chart.scatter(change_b, change_a, s=70, zorder=3, label="the 4 rows")
chart.plot(line_ends, intercept + slope * line_ends, color="C1", label=f"least-squares line, slope {slope:.4f}")
chart.set_xlabel("change in b")
chart.set_ylabel("change in a")
chart.legend()
chart.set_title("a against b: the slope is cov(a, b) / var(b)");
```

**Check by hand.** $\bar{a} = 2/4 = 0.5$, $\bar{b} = 4/4 = 1$. Deviations of $a$: $0.5, -2.5, 2.5, -0.5$; of $b$: $1, -2, 1, 0$. Products: $0.5 + 5 + 2.5 + 0 = 8$, divided by $n - 1 = 3$: $\operatorname{cov} = 2.6667$. $\operatorname{var}(a) = (0.25 + 6.25 + 6.25 + 0.25)/3 = 4.3333$, $\operatorname{var}(b) = (1 + 4 + 1 + 0)/3 = 2$. $\rho = 8 / \sqrt{13 \times 6} = 0.9058$. Hedge ratio $2.6667 / 2 = 1.3333$, the same as the regression slope from `np.polyfit`, and the slope of the line in the chart: the points rise by about 1.33 in $a$ for each 1 in $b$. A correlation of 0.9058 means the 4 points lie close to that line. On a DataFrame, `.cov()` returns the $2 \times 2$ matrix with the variances on the diagonal.

**Common mistake:** correlating **prices** instead of **returns**. Two unrelated random walks often show price correlation of $\pm 0.8$ just because both trend; that's the spurious-regression problem lecture 02b deals with. Correlate changes or returns.

## 5.5 `describe`, `value_counts`, `nunique`

- `.describe()` returns count, mean, std (ddof=1), min, 25%, 50%, 75% quantiles and max for every numeric column. It's the first thing to run on any new table. `backtest.monte_carlo_backtest` shows its Sharpe distribution with `paths["sharpe"].describe()`.
- `.value_counts()` counts how often each distinct value appears, largest first. `stats_tests.run_test_battery` suggests `battery["stationarity"].value_counts()` to see how many assets each verdict got.
- `.nunique()` counts distinct values. `ml.information_coefficient` returns NaN when `both["prediction"].nunique() < 2`: a constant prediction has no ranking, so a correlation is undefined.

```python
print("price.describe():")
display(price.describe().to_frame())
verdicts = pd.Series(["stationary", "random walk", "random walk", "stationary", "random walk"])
print("verdicts.value_counts():")
display(verdicts.value_counts().to_frame())
print("distinct verdicts:", verdicts.nunique())
```

**Read the output.** `count 5`, `mean 102`, `std 1.5811` (ddof=1, as in 5.2), `min 100`, `25% 101`, `50% 102`, `75% 103`, `max 104`. `value_counts` gives 3 random walks and 2 stationary; `nunique` is 2.

**Common mistake:** trusting `count` to be the number of rows. It's the number of **non-NaN** values; compare it with `len(...)` to see how much is missing.

## 5.6 `any` and `all`

`.any()` is `True` if at least one value is `True`; `.all()` is `True` only if every value is. They turn a boolean mask into a single yes/no, so they're used for input checks: `signals.log_returns` raises an error if `(prices <= 0).any()` (log of 0 or less is undefined), and most input checks in the library look like that.

```python
print("any price above 103?", (price > 103).any(), "| all prices above 99?", (price > 99).all())
print("any NaN in quotes?", quotes.isna().any())
gappy_table = pd.DataFrame({"A": [1.0, np.nan], "B": [2.0, 3.0]})
print("per column:", gappy_table.isna().any().to_dict(), "| whole table:", gappy_table.isna().any().any())
```

**Common mistake:** `if series > 0:` instead of `if (series > 0).all():` raises "truth value of a Series is ambiguous", because a Series holds many truth values and pandas does not choose between any and all for you.

### Check your understanding (section 5)

1. A DataFrame of PnL has 3 asset columns and 100 rows. What shape does `.sum()` return, and what shape does `.sum(axis=1)` return?
2. For the values $1, 2, 3$, compute the pandas std and the numpy std by hand.
3. Why is correlation easier to compare across asset pairs than covariance?
4. The hedge ratio of A on B is $\operatorname{cov}(A, B) / \operatorname{var}(B)$. If B's prices are all multiplied by 10, what happens to the hedge ratio?

---
# Section 6 · Combining: index alignment

**The problem.** You compute a spread $A_t - \beta B_t$ where A was loaded from one file and B from another, and B is missing one timestamp. Or you put features and an ML target side by side, and the target is shifted. In numpy, subtracting two arrays pairs element 0 with element 0, so one missing row shifts everything after it and every pair of numbers is from different times. pandas pairs by label instead. This section shows exactly what that does, including the NaNs it creates.

**Prerequisites:** sections 1 to 3.

## 6.1 Index alignment by hand

When you do arithmetic on two Series (`+ - * /`, comparisons), pandas:

1. takes the **union** of the two indexes, sorted;
2. for each label, looks up the value in each Series;
3. if a label exists in **both**, computes the result; if it's missing from **either**, the result is NaN.

By hand, with A at timestamps 0, 100, 200 and B at timestamps 100, 200, 300:

| label | A | B | A + B |
|---|---|---|---|
| 0 | 10 | (missing) | NaN |
| 100 | 11 | 20 | 31 |
| 200 | 12 | 21 | 33 |
| 300 | (missing) | 22 | NaN |

So the result has **4 rows**, more than either input, and 2 of them are NaN. Only labels 100 and 200 produce numbers, and each of those adds two prices from the same moment.

```python
price_a = pd.Series([10.0, 11.0, 12.0], index=[0, 100, 200], name="A")
price_b = pd.Series([20.0, 21.0, 22.0], index=[100, 200, 300], name="B")
print("pandas, matched by label:")
display((price_a + price_b).to_frame("A + B"))
print("numpy, matched by position:", price_a.to_numpy() + price_b.to_numpy())
print("with fill_value=0:", price_a.add(price_b, fill_value=0).to_dict())
```

**Read the output.** pandas gives NaN, 31, 33, NaN at labels 0, 100, 200, 300, as in the table. numpy gives $[30, 32, 34]$: it adds A at time 0 to B at time 100, A at 100 to B at 200, and so on. Every one of those three numbers mixes two different moments, and nothing warns you.

`price_a.add(price_b, fill_value=0)` treats a missing side as 0, giving 10 and 22 at the edges. For prices that's wrong (B's price at time 0 is unknown, not 0), while for PnL per asset it's right (no position means 0 PnL).

**Alignment also fixes order.** If B's rows were stored in a different order (say 300, 100, 200), pandas still pairs label 100 with label 100. numpy would pair whatever is in the same slot.

**Why stat arb needs it:** every spread, hedge, residual and PnL calculation in the library combines two Series, and alignment is what guarantees they are from the same timestamp. `signals.make_spread` goes one step further and refuses inputs with different indexes; its error message tells you to line them up first with `.align(..., join='inner')` (6.3).

**Common mistake:** removing the NaNs by converting to numpy (`price_a.to_numpy() - hedge_ratio * price_b.to_numpy()`). The NaNs go away and the wrong pairing takes their place.

## 6.2 `pd.concat`: stacking along an axis

`pd.concat([first, second], axis=1)` puts Series or DataFrames **side by side** as columns, aligned by index (union of labels, NaN for the gaps). With `join="inner"` it keeps only labels present in all inputs. `pd.concat([first, second])` (default `axis=0`) stacks them **on top of each other**, keeping each row's label.

Both directions appear in the library:

- side by side: `ml.align_features_and_target` does `pd.concat([features, target.rename("target")], axis=1, join="inner")` and then one `.dropna()`, so a row is removed from features and target together and they can never drift out of step;
- on top: `ml.walk_forward_predict` collects one prediction Series per test fold and stitches them into one out-of-sample Series with `pd.concat(all_predictions)`.

```python
print("pd.concat([price_a, price_b], axis=1): the union of the labels, NaN in the gaps")
display(pd.concat([price_a, price_b], axis=1))
print('pd.concat(..., axis=1, join="inner"): only the labels that are in both')
display(pd.concat([price_a, price_b], axis=1, join="inner"))
fold_1 = pd.Series([0.1, -0.2], index=[400, 500])
fold_2 = pd.Series([0.3, 0.0], index=[600, 700])
print("pd.concat([fold_1, fold_2]): rows stacked one after the other")
display(pd.concat([fold_1, fold_2]).to_frame("value"))
```

**Common mistake:** `pd.concat([...], axis=0)` with Series whose indexes overlap gives **duplicate labels**, and then `.loc[label]` returns several rows instead of one. Check with `.index.is_unique`.

## 6.3 `.join` and `.align`

- `left.join(right, how="inner")` puts the columns of `right` next to `left`, matched by index. It's `pd.concat(axis=1)` with the left table's index as the default (`how="left"`). In this library the word `.join` only appears as Python's string join (`", ".join(MODEL_NAMES)` in `ml.get_model`), because `pd.concat` does the same job; you'll see DataFrame `.join` in other people's code.
- `left.align(right, join="inner")` returns **two** objects reindexed to the same labels, without combining them. That's what you want before passing two series to a function that takes them separately, like `stats_tests.engle_granger_test(price_a, price_b)` or `signals.make_spread`.

```python
display(price_a.to_frame().join(price_b.to_frame(), how="inner"))
aligned_a, aligned_b = price_a.align(price_b, join="inner")
print("aligned A:", aligned_a.to_dict())
print("aligned B:", aligned_b.to_dict())
print("spread with hedge ratio 0.5:", signals.make_spread(aligned_a, aligned_b, 0.5).to_dict())
```

**Read the output.** Both keep labels 100 and 200 only. After `.align`, `make_spread` accepts the pair: $11 - 0.5 \times 20 = 1$ and $12 - 0.5 \times 21 = 1.5$.

**Common mistake:** `join="outer"` (the default of `.align`) keeps every label and fills the gaps with NaN, so you still have to decide what to do with them (section 3).

### Check your understanding (section 6)

1. Series X has labels 1, 2, 3 and Series Y has labels 2, 3, 4. How many rows does `X - Y` have, and how many are NaN?
2. Why does `align_features_and_target` concatenate first and `dropna` second, instead of calling `dropna` on features and target separately?
3. When is `add(..., fill_value=0)` correct and when is it wrong?

---
# Section 7 · Element-wise transforms and tidying

**The problem.** A raw signal is rarely the position you trade. You take its sign to get a direction, cap it at a position limit, round it, rename it so the result table makes sense, and sort a scan by p-value. These operations act on each value separately (element-wise) or reorganise a table without computing anything new.

**Prerequisites:** sections 1 and 2.

## 7.1 `abs`, `sign`, `clip`

- `.abs()` gives $|x|$.
- `np.sign(series)` (or `.apply(np.sign)`) gives $\operatorname{sign}(x) \in \{-1, 0, +1\}$.
- `.clip(lower, upper)` gives $\min(\max(x, \text{lower}), \text{upper})$: values outside the range are set to the edge.

In `run_backtest`: `target_units.clip(lower=-max_position, upper=max_position)` enforces the position limit, and `units_traded.abs() * price_table` is the turnover you pay costs on (a sale costs as much as a purchase). `ml.make_target` uses `np.sign` to turn a future return into a direction. `performance_metrics` floors the running peak with `.clip(lower=0.0)`.

```python
target_units = pd.Series([-3.0, 1.0, 0.0, 5.0, -1.0], index=[0, 100, 200, 300, 400])
display(pd.DataFrame({
    "target": target_units,
    "abs()": target_units.abs(),
    "np.sign()": np.sign(target_units),
    "clip(-2, 2)": target_units.clip(lower=-2, upper=2),
}))
```

**Check by hand:** $-3$ becomes $3$, $-1$, $-2$ in the three columns; $5$ becomes $5$, $1$, $2$; 0 has sign 0.

**Common mistake:** clipping a **signal** where you meant to clip the **position**. `clip` on a z-score before it becomes a position changes when you trade, not how much.

## 7.2 `round` and `replace`

`.round(d)` rounds to $d$ decimals; use it for display, not inside calculations. `.replace(old, new)` swaps specific values. `ml.make_target` does `np.sign(future_return).replace(0.0, np.nan)`: a return of exactly 0 has no direction, so its label becomes NaN instead of 0 and that row is later dropped instead of being counted as a third class.

```python
future_return = pd.Series([0.012, 0.0, -0.004, 0.0, 0.007])
display(pd.DataFrame({
    "future_return": future_return,
    "sign": np.sign(future_return),
    "sign.replace(0, NaN)": np.sign(future_return).replace(0.0, np.nan),
    "round(2)": future_return.round(2),
}))
```

**Common mistake:** rounding prices before computing returns. Two prices 100.004 and 100.001 both round to 100.00 and the return becomes exactly 0.

## 7.3 `rename`, `drop`

- `series.rename("spread")` sets the Series name. `table.rename(columns={"old": "new"})` renames columns. Many functions end with `.rename(...)` (e.g. `signals.make_spread` returns `.rename("spread")`) so that when results are put in one DataFrame with `pd.concat(axis=1)`, the columns get meaningful names instead of `0, 1, 2`.
- `table.drop(columns="target")` returns the table without that column. `ml.align_features_and_target` ends with `both.drop(columns="target"), both["target"]`, which splits the joined table back into inputs and answer.

Both return a new object (copy-on-write); the original keeps its old names and columns.

```python
spread = (pair_prices["A"] - 2 * pair_prices["B"]).rename("spread")
print("name after rename:", spread.name)
renamed = pair_prices.rename(columns={"A": "CROISSANTS", "B": "JAMS"})
print(list(renamed.columns), "| original still:", list(pair_prices.columns))
print(list(renamed.drop(columns="spread").columns))
```

**Common mistake:** `table.rename({"A": "X"})` without `columns=` renames **index labels**, not columns, and quietly does nothing if no row is labelled `"A"`.

## 7.4 `sort_values`

`.sort_values("column")` reorders rows by that column, smallest first; `ascending=False` reverses it. The index labels move with their rows, which is why `find_cointegrated_pairs` follows it with `.reset_index(drop=True)` (1.4). `validation.grid_search` sorts its results by the chosen metric, best first, with `kind="stable"` so ties keep their original order.

```python
pair_scan = pd.DataFrame({"asset_a": ["X", "X", "Y"], "asset_b": ["Y", "Z", "Z"], "p_value": [0.30, 0.01, 0.07]})
print('pair_scan.sort_values("p_value"): the index labels are now 1, 2, 0')
display(pair_scan.sort_values("p_value"))
print("...then .reset_index(drop=True): renumbered 0, 1, 2")
display(pair_scan.sort_values("p_value").reset_index(drop=True))
```

**Common mistake:** sorting a **time series** by value (`price.sort_values()`) and then computing `diff` or `rolling` on it. The rows are no longer in time order, so "the previous row" is no longer yesterday. If you need time order back, `.sort_index()`.

### Check your understanding (section 7)

1. With a position limit of 10, what does `clip` turn the targets $-25, 4, 12$ into?
2. Why does `run_backtest` take `.abs()` of units traded before multiplying by price for the cost?
3. Why does `find_cointegrated_pairs` call `reset_index(drop=True)` after sorting, while you should never do that to a price series?

---
# Section 8 · Plotting

**The problem.** Most errors in this lecture (a NaN gap, a shifted series, a rolling mean that starts too late, two series on different scales) are invisible in a table of 2,000 rows and obvious in a picture.

`.plot()` on a Series draws one line with the index on the x-axis. On a DataFrame it draws one line per column. It returns the matplotlib **axes** (the chart area); pass it as `ax=` to a second `.plot()` call to draw on the same chart. Useful arguments: `figsize=(width, height)` in inches, `title=`, `drawstyle="steps-post"` for prices that jump (order-book quotes stay flat until the next update), `secondary_y=True` for a second scale.

The library returns PnL tables from `run_backtest` and `walk_forward_backtest` with a suggestion to `.plot()` the `equity` column. Here's the real CROISSANTS mid with its 50-tick rolling mean and EMA:

```python
croissant_mid = orderbook.mid_price(library_book)
first_300 = croissant_mid.iloc[:300]
chart = first_300.plot(figsize=(10, 3.5), drawstyle="steps-post", label="mid", alpha=0.7)
first_300.rolling(50).mean().plot(ax=chart, label="rolling(50).mean()")
signals.ema(first_300, span=50).plot(ax=chart, label="ewm(span=50, adjust=False).mean()")
chart.set_xlabel("timestamp")
chart.legend()
chart.set_title("CROISSANTS mid, first 300 ticks: rolling mean starts at row 49, EMA at row 0");
```

**How to read it.** The mid moves in steps of 0.5 (half a tick, because it's the average of two whole-number prices). The rolling mean is missing for the first 49 rows (its warm-up NaNs); the EMA starts at the first price and then lags behind the mid by roughly as much as the rolling mean does, which is the point of matching span to window.

**Common mistake:** plotting two assets with very different price levels on one axis (a 59,000-dollar basket and a 4,300-dollar croissant). Divide each by its first value, `prices / prices.iloc[0]`, so both start at 1.

### Check your understanding (section 8)

1. What does `ax=chart` do in the second `.plot()` call?
2. Why is `drawstyle="steps-post"` a better picture of an order-book mid than straight lines?

---
# Section 9 · Putting it together on real data

**The problem.** Everything so far used 5 rows. Here's the CROISSANTS order book (2,000 snapshots), going from the raw book to returns, a z-score and a one-line backtest of "hold $-\operatorname{sign}(z)$ units when $|z| > 2$", using only operations from this lecture. The point is to read each line and name the section it comes from; the strategy itself is lecture 03's subject.

```python
croissant_returns = signals.simple_returns(croissant_mid)          # 4.2: pct_change
croissant_z = signals.zscore(croissant_mid, window=50)              # 4.3: rolling mean and std
# 2.4 + 7.1: -sign(z) where |z| > 2, else 0 (NaN warm-up rows count as "no position")
target_position = (-np.sign(croissant_z)).where(croissant_z.abs() > 2, 0.0)
result = backtest.run_backtest(croissant_mid, target_position)     # shift(1), diff, abs, sum(axis=1), cumsum inside

summary = pd.DataFrame({
    "mid": croissant_mid.describe(),
    "return": croissant_returns.describe(),
    "z": croissant_z.describe(),
}).round(5)
display(summary)
print("rows with a position:", int((target_position != 0).sum()), "of", len(target_position))
print("total PnL (price units, 1 unit, no costs):", round(result["pnl"].sum(), 2))
```

**How to read the output.**

- `count` differs by column: 2,000 mids, 1,999 returns (the first is NaN, section 4.2) and 1,951 z-scores (the first $w - 1 = 49$ are NaN, section 4.3).
- The mid moves between 4,316.5 and 4,328.5 over the day, a range of 12 price units on a 4,322 average. The per-tick return has a std of 0.00007, i.e. about 0.3 price units, and its 25%, 50% and 75% quantiles are all 0: on most ticks the mid doesn't move at all.
- The z-score's std is close to 1 by construction, and its min and max show how far the price strayed from its 50-tick average.
- 271 of the 2,000 rows hold a position, and the total PnL is 21.5 price units. Those are whatever this crude rule happens to make on one day with 1 unit and no trading costs. They are not evidence of anything; lectures 03, 06 and 07 show how to test a rule like this properly.

---
# Section 10 · Files too big to load at once: `usecols`, `dtype`, `chunksize`

**The problem.** `pd.read_csv(path)` reads the whole file into **memory** (RAM, the working storage a running program uses). The sample files in this library have a few thousand rows, so that costs nothing. A real quote file with one row every 10 seconds for a year has about 3 million rows, and a file with one row per trade can have hundreds of millions. When a table needs more memory than the computer has, the **kernel** (the Python process that runs your notebook cells) stops, and every variable in the notebook is lost.

There are three ways to use less memory. Try them in this order:

| Argument of `pd.read_csv` | What it does | Saving |
|---|---|---|
| `usecols=[...]` | Reads only the columns you name | The columns you skip |
| `dtype=...` | Stores each number in fewer bytes | Half, for `float32` in place of `float64` |
| `chunksize=n` | Reads $n$ rows at a time, so only one piece is in memory | As much as you need |

The file for this section is `pair_quotes_10s.csv`: five days of best bid and ask quotes for two assets called OAK and ELM, one row every 10 seconds, 9,010 rows. It is small enough to load whole, and that is the reason to practise on it: every answer computed in chunks can be checked against the answer computed all at once. Lecture 09 uses the same file for a full research walkthrough.

## 10.1 `usecols` and `dtype`: read less

`DataFrame.memory_usage(deep=True)` returns the number of bytes each column uses. A **byte** is the unit of computer memory. One `float64` number takes 8 bytes and one `float32` number takes 4. `deep=True` makes pandas count the real size of text columns too.

The cell below reads the same file four ways and measures each table.

```python
quote_path = data.SAMPLE_DIR / "pair_quotes_10s.csv"
price_columns = ["OAK_BID", "OAK_ASK", "ELM_BID", "ELM_ASK"]
small_types = {"OAK_BID": "float32", "OAK_ASK": "float32", "ELM_BID": "float32", "ELM_ASK": "float32"}

time_as_text = pd.read_csv(quote_path)                                  # Time stays text
whole_file = pd.read_csv(quote_path, parse_dates=["Time"])              # Time becomes a datetime
prices_only = pd.read_csv(quote_path, parse_dates=["Time"], usecols=["Time"] + price_columns)
small_floats = pd.read_csv(quote_path, parse_dates=["Time"], usecols=["Time"] + price_columns, dtype=small_types)

tables = [time_as_text, whole_file, prices_only, small_floats]
memory_table = pd.DataFrame(
    {"columns": [table.shape[1] for table in tables],
     "bytes": [int(table.memory_usage(deep=True).sum()) for table in tables]},
    index=["all columns, Time as text", "all columns, Time parsed", "prices only", "prices only, float32"],
)
memory_table["share of the first"] = (memory_table["bytes"] / memory_table["bytes"].iloc[0]).round(2)
display(memory_table)
display(small_floats.head(3))
```

**Read the output.**

- With `Time` left as text the table takes 1,261,532 bytes. Each timestamp is 19 characters of text. `parse_dates=["Time"]` turns each one into a datetime, which is one 8-byte number, and the table drops to 648,852 bytes (0.51 of the first).
- `usecols` keeps `Time` and the 4 price columns and skips the 4 size columns: 360,532 bytes (0.29).
- `dtype` with `float32` halves the 4 price columns: 216,372 bytes (0.17).
- The second table shows what that saving costs. The file says the first OAK bid is 2530.7 and the `float32` table shows 2530.699951.

**The cost of `float32`.** A `float64` number keeps about 16 significant digits and a `float32` number keeps about 7. Near a price of 2,530 the smallest step a `float32` can store is about 0.00024, so most stored prices are slightly off, and a difference of two prices is off by up to that step:

```python
gap_table = pd.DataFrame(
    {"2530.7 - 2530.6": [np.float32(2530.7) - np.float32(2530.6), 2530.7 - 2530.6]},
    index=["float32", "float64"],
)
display(gap_table.round(6))

# the repair: go back to float64 and round to the 2 decimals the quotes are given in
repaired = small_floats[price_columns].astype("float64").round(2)
print("repaired prices equal the float64 prices:", repaired.equals(prices_only[price_columns]))
```

**Read the output.** In `float32` the gap is 0.099854 where the true gap is 0.1, an error of about 0.15%. That is small for one price and it matters for returns, which are differences of nearly equal numbers. The repair is `.astype("float64").round(2)`: the storage error is far smaller than the smallest price step in the file (0.1), so rounding recovers the exact quoted price, and the check prints `True`.

**Common mistakes:** converting a `float32` column to `float64` without rounding (the error is already stored and stays), and summing squares or taking logs while still in `float32` (the errors add up over millions of rows). Store in `float32` when memory is the constraint, and convert and round before any arithmetic.

## 10.2 `chunksize`: read the file a piece at a time

With `chunksize=n`, `pd.read_csv` does not return a DataFrame. It returns a **reader** (a `TextFileReader`), an object that hands out the next $n$ rows each time a `for` loop asks for them. Each piece is an ordinary DataFrame called a **chunk**. Only one chunk is in memory at a time, as long as you do not keep them all.

Nearest related idea: a `for` loop over a list (lecture 00). Both give you one item per pass. A list holds all its items in memory already. A reader holds none of them and reads each chunk from the file when the loop asks, which is why it can only be looped over once.

The basic version first: the first 12 rows of the file (`nrows=12`), in chunks of 5.

```python
reader = pd.read_csv(quote_path, usecols=["Time", "OAK_BID", "OAK_ASK"], nrows=12, chunksize=5)
print("read_csv returned a", type(reader).__name__)

chunk_notes = []
for chunk in reader:                      # each pass reads the next 5 rows from the file
    chunk_notes.append({
        "rows": len(chunk),
        "first row label": chunk.index[0],
        "last row label": chunk.index[-1],
        "first Time": chunk["Time"].iloc[0],
    })
display(pd.DataFrame(chunk_notes).rename_axis("chunk"))
display(chunk)                            # after the loop, chunk is the last piece that was read
```

**Read the output.**

- 12 rows in chunks of 5 gives 3 chunks with 5, 5 and 2 rows. The last chunk holds whatever is left, so it is usually shorter.
- The row labels continue across chunks: 0 to 4, then 5 to 9, then 10 to 11. Each chunk knows where it sits in the file.
- The second chunk starts at 09:30:50, 50 seconds after the first, because 5 rows at 10 seconds each were read before it.
- The last table is the third chunk: an ordinary 2-row DataFrame. Everything from sections 1 to 9 works on it.

**Common mistake:** `chunks = list(reader)` or appending every full chunk to a list. That puts the whole file in memory again, in pieces. The loop body must make each chunk smaller before keeping anything.

## 10.3 Pattern 1: keep running totals

**The problem.** You want the mean and standard deviation of the OAK mid price over the whole file, and the file does not fit in memory.

A mean needs two numbers, the count and the sum. A standard deviation needs one more, the sum of squares. All three can be added up chunk by chunk. With $m_t$ the mid in row $t$ and $n$ rows in total:

$$\bar{m} = \frac{1}{n}\sum_{t} m_t, \qquad s = \sqrt{\frac{1}{n}\sum_{t} m_t^2 - \bar{m}^2}$$

This $s$ divides by $n$, which is numpy's convention (`ddof=0`, section 5.2).

**Tiny example.** Mids 10, 12, 14 in the first chunk and 16 in the second. After chunk 1: count 3, sum 36, sum of squares $100 + 144 + 196 = 440$. After chunk 2: count 4, sum 52, sum of squares 696. Mean $52 / 4 = 13$. Standard deviation $\sqrt{696 / 4 - 13^2} = \sqrt{174 - 169} = \sqrt{5} = 2.236$. Check: the deviations from 13 are $-3, -1, 1, 3$, their squares sum to 20, and $\sqrt{20 / 4} = 2.236$.

```python
row_count = 0
total = 0.0
total_of_squares = 0.0
progress = []
for chunk in pd.read_csv(quote_path, usecols=["OAK_BID", "OAK_ASK"], chunksize=2000):
    chunk_mid = (chunk["OAK_BID"] + chunk["OAK_ASK"]) / 2
    row_count += len(chunk_mid)                   # the count so far
    total += chunk_mid.sum()                      # the sum so far
    total_of_squares += (chunk_mid ** 2).sum()    # the sum of squares so far
    progress.append({"rows in chunk": len(chunk), "rows so far": row_count, "mean so far": total / row_count})
display(pd.DataFrame(progress).rename_axis("chunk").round(4))

chunked_mean = total / row_count
chunked_std = (total_of_squares / row_count - chunked_mean ** 2) ** 0.5
whole_mid = (whole_file["OAK_BID"] + whole_file["OAK_ASK"]) / 2
display(pd.DataFrame(
    {"mean": [chunked_mean, whole_mid.mean()], "std": [chunked_std, whole_mid.std(ddof=0)]},
    index=["from 5 chunks", "all at once"],
).round(6))
```

**Read the output.**

- 9,010 rows in chunks of 2,000 gives 5 chunks: four of 2,000 rows and a last one of 1,010.
- "mean so far" changes as chunks arrive (the price drifts over the five days) and ends at the mean of the whole file.
- The last table agrees to all 6 displayed decimals: mean 2,514.454667 and standard deviation 28.287007, from three running numbers and never more than 2,000 rows in memory.

**Common mistakes:** averaging the five chunk means. The last chunk has 1,010 rows and would count as much as a 2,000-row chunk. Keep sums and counts and divide once at the end. Also, the two terms under the square root are large and nearly equal, so their difference loses precision. Do this in `float64`, never in `float32`.

## 10.4 Pattern 2: shrink each chunk, keep the pieces, and mind the boundary

**The problem.** Most research needs a series, not one number: the mid at every timestamp. The pattern is to cut each chunk down to the columns you need, keep the small pieces in a list, and join them at the end with `pd.concat` (section 6.2).

That works for anything computed from one row, such as a mid. It breaks for anything that looks at earlier rows, such as `diff` (section 4.2), `ffill` (section 3.2) or `rolling` (section 4.3). The first row of a chunk has no earlier row inside that chunk. Its earlier row is the last row of the previous chunk, which has already left memory.

**Tiny example.** Mids 10, 12 in chunk 1 and 15, 16 in chunk 2. The true changes are NaN, 2, 3, 1. `diff` inside each chunk gives NaN, 2 and then NaN, 1: the change of 3 across the boundary is lost.

**The fix.** Keep the last row of each chunk and put it in front of the next chunk before calling `diff`. Then drop that carried row so it is not counted twice.

```python
wrong_pieces = []
right_pieces = []
last_row = None                                    # the final row of the previous chunk
for chunk in pd.read_csv(quote_path, usecols=["Time", "OAK_BID", "OAK_ASK"], parse_dates=["Time"],
                         index_col="Time", chunksize=2000):
    chunk_mid = (chunk["OAK_BID"] + chunk["OAK_ASK"]) / 2
    wrong_pieces.append(chunk_mid.diff())          # the first row of every chunk has nothing before it
    if last_row is None:
        right_pieces.append(chunk_mid.diff())      # the very first chunk: a NaN in row 0 is correct
    else:
        joined = pd.concat([last_row, chunk_mid])  # carried row first, then this chunk
        right_pieces.append(joined.diff().iloc[1:])    # difference, then drop the carried row
    last_row = chunk_mid.iloc[-1:]                 # a 1-row Series, kept for the next pass

wrong_change = pd.concat(wrong_pieces)
right_change = pd.concat(right_pieces)
whole_by_time = whole_file.set_index("Time")
whole_change = ((whole_by_time["OAK_BID"] + whole_by_time["OAK_ASK"]) / 2).diff()

display(pd.DataFrame(
    {"NaN rows": [int(wrong_change.isna().sum()), int(right_change.isna().sum()), int(whole_change.isna().sum())],
     "equals all at once": [wrong_change.equals(whole_change), right_change.equals(whole_change), True]},
    index=["diff inside each chunk", "diff with the last row carried", "all at once"],
))
display(wrong_change[wrong_change.isna()].to_frame("change in mid"))
```

**Read the output.**

- `diff` inside each chunk leaves 5 NaN rows, one at the start of each of the 5 chunks. Only the first is correct. The other 4 are real price changes that were thrown away.
- With the last row carried there is 1 NaN (the first row of the file) and the series equals the all-at-once answer exactly.
- The second table lists the 5 lost rows. They sit at 09:30:00 on the first day and then wherever a 2,000-row boundary happens to fall (10:03:00, 10:36:00, 11:09:00, 12:41:50). Nothing about the market happens at those times. The holes come from the chunk size, and a different `chunksize` moves them.

**The rule.** An operation that looks back $k$ rows needs the last $k$ rows of the previous chunk. `diff()` and `shift(1)` need 1. `rolling(w)` needs $w - 1$. `ffill` needs the last non-missing value. Lecture 09's loader avoids the problem another way: it keeps only two mid columns per chunk, joins the pieces, and computes changes on the joined table. That works whenever the cut-down table fits in memory.

**Common mistakes:** forgetting to drop the carried row (it then appears twice after `pd.concat`), and treating the NaN at a chunk boundary as a missing quote and filling it with 0.

### Check your understanding (section 10)

1. A file has 1,000,003 rows and you read it with `chunksize=250_000`. How many chunks does the loop see, and how many rows are in the last one?
2. Why did `parse_dates=["Time"]` halve the memory of the table in 10.1?
3. You compute the mean of each chunk and then average those means. When is the result wrong, and what should you keep per chunk?
4. You need `rolling(50).mean()` of a mid from a file read in chunks. How many rows must you carry from one chunk to the next, and what happens if you carry none?

---
## Summary

- A **Series** is a numpy array with an index (row labels); a **DataFrame** is several Series sharing one index. The library's `prices` table is $N$ timestamps $\times$ $K$ assets.
- **Index alignment:** arithmetic between pandas objects matches rows by label, takes the union of labels, and gives NaN wherever one side is missing. Converting to numpy throws the labels away and pairs by position.
- `.loc` selects by label (slices include the end), `.iloc` by position (slices exclude the end). Boolean masks drop rows; `.where` blanks them.
- pandas 3 has **copy-on-write**: indexing results behave as copies, so chained assignment `df["a"][0] = 5` does nothing; write `df.loc[0, "a"] = 5`.
- NaN propagates through arithmetic and is skipped by statistics. `dropna` for warm-up rows, `fillna(0)` only where 0 is true (positions, volumes), `ffill` for stale quotes, never `bfill` in a signal.
- `shift(1)` gives $p_{t-1}$; `shift(-1)` gives $p_{t+1}$, which is look-ahead everywhere except an ML target. `diff` is $p_t - p_{t-1}$, `pct_change` is $p_t / p_{t-1} - 1$.
- `rolling(w)` averages the current row and $w - 1$ before it; `ewm(span)` weights $p_{t-k}$ by $\alpha (1-\alpha)^k$ with $\alpha = 2/(\text{span}+1)$. pandas `std` divides by $n - 1$, numpy by $n$.
- `cumsum` builds equity from PnL, `cummax` builds the running peak, and their difference gives the drawdown.
- For big files: `usecols` reads fewer columns, `dtype` stores smaller numbers, and `chunksize` reads $n$ rows at a time. Make each chunk small before keeping it (running sums, or only the columns you need), and carry the last rows across the chunk boundary for anything that looks back.

## Answers

**Section 1.** (1) Length 2; 6.0 has label 400. (2) The file stores volumes as whole numbers, and an integer column can't hold NaN, which empty book levels need; `float64` also makes every later division behave the same. (3) Nothing: `prices["A"]` is a copy, the write lands in it, and pandas raises a `ChainedAssignmentError` warning. Use `prices.loc[100, "A"] = 0.0`. (4) Safe when the row labels carry no information (a sorted list of pairs). Destructive on a time series, because the timestamps are thrown away and alignment with other series is lost.

**Section 2.** (1) `.loc[20:30]` returns labels 20 and 30 (end included); `.iloc[1:3]` returns positions 1 and 2, which are also labels 20 and 30. (2) `pnl > 0` is a mask of `True`/`False`, which count as 1/0, so the mean is the number of `True` rows divided by the number of rows. (3) The mask in brackets returns only the 3 rows above 101; `.where` returns all 5 rows with the other 2 set to NaN.

**Section 3.** (1) NaN is not equal to anything, including NaN, so every comparison is `False`; use `.isna()`. (2) About 50% of the rows, for all three assets, because `dropna` removes a row if any column is NaN. Better: drop or fill asset C on its own, or analyse it separately. (3) Before the first decision you really do hold 0 units, so 0 is the true value. A missing price is unknown, not 0; filling it with 0 creates a fake 100% crash.

**Section 4.** (1) `price - price.shift(1)` and `price / price.shift(1) - 1`. (2) 3 NaN rows: row $t$ needs rows $t-3$ to $t$, and the first full window ends at row 3. (3) $\alpha = 2/(9+1) = 0.2$; the price 2 rows ago gets $\alpha (1-\alpha)^2 = 0.2 \times 0.64 = 0.128$. (4) It contains $p_{t+1}$, which isn't known at time $t$, so the model learns from the future and the backtest is fake. It's allowed only as the target (the answer the model is scored against), as in `ml.make_target`. (5) Running peak $0, 5, 5, 8, 8$; drawdowns $0, 0, 2, 0, 6$; maximum drawdown 6.

**Section 5.** (1) `.sum()` gives a Series of 3 numbers (one per asset); `.sum(axis=1)` gives a Series of 100 numbers (one per row). (2) Mean 2, squared deviations $1 + 0 + 1 = 2$. pandas: $\sqrt{2/2} = 1$. numpy: $\sqrt{2/3} = 0.8165$. (3) Covariance carries the units of both series, so a pair of 50,000-dollar assets has a far bigger covariance than a pair of 10-dollar assets with the same co-movement; correlation divides those units out and is always between $-1$ and $1$. (4) $\operatorname{cov}(A, 10B) = 10 \operatorname{cov}(A, B)$ and $\operatorname{var}(10B) = 100 \operatorname{var}(B)$, so the hedge ratio is divided by 10: you need a tenth as many units of the more expensive B.

**Section 6.** (1) The union is $\{1, 2, 3, 4\}$, so 4 rows; labels 1 and 4 exist in only one input, so 2 are NaN. (2) So that a row is removed from both at once. Dropping separately removes different rows from each, and then row $t$ of the features is paired with a different row of the target. (3) Correct when a missing value really means 0 (PnL or position of an asset not held at that time). Wrong for prices, where missing means unknown.

**Section 7.** (1) $-10, 4, 10$. (2) Selling 3 units costs as much in fees as buying 3; units traded are negative for sales, so without `.abs()` sales would reduce the cost. (3) After sorting, the old row numbers are meaningless and renumbering makes row 0 the best pair. A price series' index is its timestamps, which alignment and every time-series tool rely on.

**Section 8.** (1) It draws the new line on the existing chart area instead of opening a new figure. (2) A quote stays at its value until the next snapshot changes it; steps show that, while straight lines invent prices between snapshots that never existed.

**Section 10.** (1) 5 chunks: four of 250,000 rows and a last one of 3 rows. (2) As text, each timestamp is a 19-character string. As a datetime it is one 8-byte number. (3) It is wrong whenever the chunks have different numbers of rows, which the last chunk almost always does. Keep the sum and the count of each chunk and divide the total sum by the total count. (4) 49 rows, because the window at row $t$ needs rows $t - 49$ to $t$. Carrying none makes the first 49 rows of every chunk NaN, as if the series restarted at each boundary.

Next: lecture 01, Data and order books