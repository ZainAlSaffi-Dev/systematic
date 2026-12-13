# 09b · Case study gotchas: where each stage goes wrong

Lecture 09 takes two raw quote files for the assets OAK and ELM and walks through a research process, from loading the file to a conclusion. This lecture is its companion. It lists the mistakes that happen at each stage of that process and reproduces every one of them on the same sample data, so each mistake comes with a measured size.

Each gotcha has the same layout: what goes wrong, a code cell that runs the wrong version and the right version side by side, how to read the output, the fix, and the lecture that teaches the idea behind it.

## What you'll be able to do after this lecture

- Load a quote file with real timestamps and float64 prices, and say what goes wrong with text timestamps and float32 statistics.
- List the gaps in a timestamp index before deciding which rows are missing.
- Measure the share of frozen rows in each session, and drop sessions where nothing trades.
- Explain why a z-score cut-off is not a data-error check, and run the checks that are.
- Compute returns inside each trading session, and measure what a return across a session break does to the standard deviation and the kurtosis.
- Spot locked quotes and keep them out of cost estimates.
- Tell a fitted hedge ratio from an assumed one, use Engle-Granger critical values for a fitted spread, and state which asset is on the left of the regression.
- Convert a half-life in bars into trading time.
- Report the size of an effect next to its p-value, and read Granger, Breusch-Pagan and ARCH-LM results for what they test.

## What you need first

- Lecture 09: the case study this lecture follows, section by section.
- Lecture 00b: pandas, in particular `read_csv`, `diff`, `groupby` and section 10 on reading a file in chunks.
- Lecture 02a: p-values, stationarity, the AR(1) model and the ADF test.
- Lecture 02b: cointegration, the Engle-Granger test and the Johansen test.
- Lecture 02c: the Jarque-Bera test, kurtosis and multiple testing.

The **Start here** section needs none of these.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from scipy import stats
from statsmodels.stats.diagnostic import het_arch
from statsmodels.tsa.stattools import grangercausalitytests

from systematic import data, ou, signals
from systematic import stats_tests as st

%matplotlib inline
```

## Start here: one gotcha, start to finish

**The problem.** The sample market trades in two sessions a day, 09:30 to 11:30 and 12:30 to 15:30. The file has no rows while the market is closed, and a row-to-row difference takes no account of that. The difference between the last row of one day and the first row of the next day is an 18-hour move, and `diff` stores it on the same footing as every 10-second move.

**The data.** Six made-up rows of one price, 10 seconds apart, except for the overnight gap between row 2 and row 3.

| row | time | price | move from the row before |
|---|---|---|---|
| 0 | day 1, 15:29:30 | 100.0 | none |
| 1 | day 1, 15:29:40 | 100.1 | 0.1 |
| 2 | day 1, 15:29:50 | 100.0 | $-0.1$ |
| 3 | day 2, 09:30:00 | 101.5 | 1.5 |
| 4 | day 2, 09:30:10 | 101.4 | $-0.1$ |
| 5 | day 2, 09:30:20 | 101.5 | 0.1 |

**By hand, with the break.** The five moves are 0.1, $-0.1$, 1.5, $-0.1$, 0.1. Their mean is $1.5 / 5 = 0.3$. The deviations from the mean are $-0.2, -0.4, 1.2, -0.4, -0.2$, and their squares add up to $0.04 + 0.16 + 1.44 + 0.16 + 0.04 = 1.84$. The sample standard deviation divides by the number of moves minus 1:

$$s = \sqrt{\frac{1.84}{5 - 1}} = \sqrt{0.46} = 0.678$$

**By hand, inside each session only.** Drop the move on row 3, because it spans the closed market. The four moves left are 0.1, $-0.1$, $-0.1$, 0.1, with mean 0 and squares adding up to 0.04:

$$s = \sqrt{\frac{0.04}{4 - 1}} = 0.115$$

One row out of six makes the typical 10-second move look about 6 times larger than it is. The code below does the same with pandas.

```python
toy_prices = pd.DataFrame(
    {"price": [100.0, 100.1, 100.0, 101.5, 101.4, 101.5]},
    index=pd.to_datetime(["2023-11-13 15:29:30", "2023-11-13 15:29:40", "2023-11-13 15:29:50",
                          "2023-11-14 09:30:00", "2023-11-14 09:30:10", "2023-11-14 09:30:20"]),
)
toy_prices["gap"] = toy_prices.index.to_series().diff()
toy_prices["move"] = toy_prices["price"].diff()
# A row starts a new session when the gap before it is not the usual 10 seconds.
toy_prices["new_session"] = toy_prices["gap"] != pd.Timedelta("10s")
# Keep the move only when it happened inside one session.
toy_prices["move_inside_session"] = toy_prices["move"].where(~toy_prices["new_session"])
display(toy_prices.round({"move": 3, "move_inside_session": 3}))

toy_summary = pd.DataFrame({
    "moves counted": [toy_prices["move"].count(), toy_prices["move_inside_session"].count()],
    "standard deviation": [toy_prices["move"].std(), toy_prices["move_inside_session"].std()],
}, index=["diff across the break (wrong)", "diff inside each session (right)"])
display(toy_summary.round(3))
```

**How to read the output.**

- The `gap` column is the time since the previous row: 10 seconds everywhere except row 3, where it is 18 hours and 10 seconds.
- `new_session` is `True` on row 0 (there is no row before it) and on row 3. On those rows `move_inside_session` is `NaN`, the pandas marker for a missing value.
- The summary table repeats the hand calculation: 5 moves with standard deviation 0.678 against 4 moves with standard deviation 0.115.

**The fix.** Find the session breaks from the time gaps first, then compute every difference, return and rolling statistic inside one session at a time. Section 4 below measures the same mistake on the real file.

The rest of the lecture follows the stages of lecture 09 in order. Each `##` heading names the stage and the lecture 09 section it belongs to.

## The cleaning functions from lecture 09

The three functions below are copied unchanged from lecture 09, sections 3.4 and 4.1, so that both lectures clean the data the same way. `session_labels` numbers the sessions from the time gaps. `frozen_share` gives, per session, the share of rows where neither mid price changed. `load_clean_mids` reads a quote file in chunks, drops locked or crossed rows, and drops every session whose frozen share is above 0.5.

```python
def session_labels(index, bar_seconds):
    step_seconds = index.to_series().diff().dt.total_seconds()
    return (step_seconds > bar_seconds).cumsum()      # goes up by 1 at every step longer than one bar


def frozen_share(mids, bar_seconds):
    unchanged = (mids.diff() == 0).all(axis=1)        # True when neither mid moved since the previous row
    return unchanged.groupby(session_labels(mids.index, bar_seconds)).mean()


def load_clean_mids(file_path, bar_seconds, assets=("OAK", "ELM"), chunksize=5000):
    quote_columns = []
    for asset in assets:
        quote_columns += [asset + "_BID", asset + "_ASK"]

    pieces = []
    reader = pd.read_csv(file_path, usecols=["Time"] + quote_columns, parse_dates=["Time"],
                         index_col="Time", chunksize=chunksize)
    for chunk in reader:
        possible = pd.Series(True, index=chunk.index)
        chunk_mids = pd.DataFrame(index=chunk.index)
        for asset in assets:
            possible = possible & (chunk[asset + "_ASK"] > chunk[asset + "_BID"])    # addition 1: no locked or crossed rows
            chunk_mids[asset] = (chunk[asset + "_BID"] + chunk[asset + "_ASK"]) / 2
        pieces.append(chunk_mids[possible])
    mids = pd.concat(pieces)

    share = frozen_share(mids, bar_seconds)                                           # addition 2: no frozen sessions
    in_frozen = session_labels(mids.index, bar_seconds).isin(share[share > 0.5].index)
    return mids[~in_frozen]


short_path = data.SAMPLE_DIR / "pair_quotes_10s.csv"
long_path = data.SAMPLE_DIR / "pair_quotes_5min.csv"
```

## 2. Loading (lecture 09, section 2)

### Gotcha 1: reading the file without `parse_dates`

**What goes wrong.** `pd.read_csv` reads every column it cannot turn into numbers as text. The `Time` column then holds strings such as `"2023-11-13 09:30:00"`. One string cannot be subtracted from another, so the time between two rows cannot be computed and the gaps in the file cannot be found.

```python
text_quotes = pd.read_csv(short_path)
quotes = pd.read_csv(short_path, parse_dates=["Time"], index_col="Time")

time_types = pd.DataFrame({
    "without parse_dates (wrong)": [str(text_quotes["Time"].dtype), type(text_quotes["Time"].iloc[0]).__name__],
    "with parse_dates (right)": [str(quotes.index.dtype), type(quotes.index[0]).__name__],
}, index=["dtype of the Time column", "type of one value"])
display(time_types)

try:
    text_quotes["Time"].diff()
except TypeError as error:
    print("diff on the text column fails:", error)
display(quotes.index.to_series().diff().iloc[:3].rename("gap to the row before"))
```

**How to read the output.**

- Without `parse_dates` the column has dtype `str` and each value is a Python `str`. With it, the index has dtype `datetime64[us]`, which stores each time as a whole number of microseconds, and each value is a pandas `Timestamp`.
- `diff` on the text column raises a `TypeError`, because two strings cannot be subtracted.
- On the parsed index `diff` returns a `Timedelta`, a length of time: `NaT` (not a time) on the first row and 10 seconds on the next two.

**The fix.** Pass `parse_dates=["Time"]` and `index_col="Time"` to `read_csv`, and check `quotes.index.dtype` before anything else.

**Where the idea is taught.** Lecture 00b, section 1.3 (`read_csv`) and section 10 (reading in chunks). Section 10.4 also covers the chunk-boundary version of the Start here mistake: a `diff` inside each chunk loses the first row of every chunk unless the last row of the previous chunk is carried over.

### Gotcha 2: storing prices as float32 and computing statistics in float32

**What goes wrong.** `float32` is a 4-byte floating-point type with about 7 significant decimal digits. `float64`, the pandas default, uses 8 bytes and carries about 16. Near a price of 2,530 the gap between two neighbouring float32 values is $2^{-12} \approx 0.00024$, so a quoted price of 2530.7 is stored as the nearest float32 value, 2530.699951. A one-tick log return here is about $4 \times 10^{-5}$, and computing it from float32 prices adds an error that is visible in the fourth significant digit. Converting to float64 afterwards keeps the storage error, and only stops further rounding in sums and squares.

```python
price_columns = ["OAK_BID", "OAK_ASK", "ELM_BID", "ELM_ASK"]
quotes32 = pd.read_csv(short_path, parse_dates=["Time"], index_col="Time",
                       usecols=["Time"] + price_columns, dtype={column: "float32" for column in price_columns})
one_price = pd.DataFrame({"value": [float(np.float32(2530.7)), float(np.float32(2530.7) - np.float32(2530.6)),
                                    float(np.spacing(np.float32(2530.7)))]},
                         index=["2530.7 stored as float32", "2530.7 minus 2530.6 in float32", "gap between float32 values near 2530.7"])
display(one_price)

def oak_log_returns(price_table):
    oak_mid = (price_table["OAK_BID"] + price_table["OAK_ASK"]) / 2
    return np.log(oak_mid).diff()

exact_returns = oak_log_returns(quotes)
moved = exact_returns.abs() > 1e-9                        # rows where the mid actually changed
versions = {"float32 throughout (wrong)": oak_log_returns(quotes32),
            "float32 then astype float64 (still wrong)": oak_log_returns(quotes32.astype("float64")),
            "float32, astype float64, round(2) (right)": oak_log_returns(quotes32.astype("float64").round(2))}
error_table = pd.DataFrame({name: ((returns - exact_returns).abs() / exact_returns.abs())[moved].describe(percentiles=[0.5, 0.95])
                            for name, returns in versions.items()}).loc[["count", "50%", "95%", "max"]]
display(error_table.rename(index={"count": "rows compared", "50%": "median relative error",
                                  "95%": "95th percentile", "max": "largest"}))
```

**How to read the output.**

- The first table shows the storage error. 2530.7 becomes 2530.699951, and the difference of two prices one tick of 0.1 apart comes out as 0.099854.
- The second table compares OAK mid-price log returns against the float64 version on the 7,675 rows where the mid moved. The relative error of a row is $|r^{(32)}_t - r_t| / |r_t|$, where $r_t$ is the float64 log return. With float32 throughout the median relative error is 0.001292 (0.13%) and the largest is 0.026297 (2.6%).
- Converting the float32 prices to float64 before the returns gives a median of 0.000163 and a largest of 0.001465. That is the storage error alone, and the conversion does not remove it. The rest of the float32 error comes from taking the log and the difference in float32.
- Rounding to 2 decimals after the conversion gives 0 everywhere, because the storage error (at most 0.00012) is far smaller than the 0.1 tick, so rounding recovers the exact quoted price.

**The fix.** Read prices as `float64` when memory allows. If they have to be stored as `float32`, convert with `.astype("float64")` and round to the tick's decimals (`.round(2)` here) before any statistics.

**Where the idea is taught.** Lecture 00b, section 10.1 (`usecols` and `dtype`).

## 3. Checking (lecture 09, section 3)

### Gotcha 3: counting rows as missing against a 24-hour grid

**What goes wrong.** A regular grid is a list of timestamps at a fixed step, here every 10 seconds. Comparing the file with a grid that runs through all 24 hours of every day counts every closed-market timestamp as a missing row. The market is closed for 19 hours a day, so most of that grid has no rows. Filling those timestamps, for example with `ffill` (copy the last value forward), invents prices for hours when no one could trade.

```python
calendar_grid = pd.date_range(quotes.index[0].normalize(),
                              quotes.index[-1].normalize() + pd.Timedelta("1D") - pd.Timedelta("10s"), freq="10s")
no_row_count = len(calendar_grid.difference(quotes.index))
grid_check = pd.Series({"timestamps on a 24-hour grid": len(calendar_grid), "rows in the file": len(quotes),
                        "grid timestamps with no row": no_row_count,
                        "share 'missing'": round(no_row_count / len(calendar_grid), 3)}, dtype=object)
display(grid_check.to_frame("24-hour grid (wrong)"))

time_gaps = quotes.index.to_series().diff()
session_number = session_labels(quotes.index, bar_seconds=10)     # 0, 1, 2, ... one number per session
gap_list = time_gaps[time_gaps > pd.Timedelta("10s")].rename("gap before this row").to_frame()
gap_list["previous row"] = quotes.index[quotes.index.get_indexer(gap_list.index) - 1]
display(gap_list)
print("sessions:", session_number.nunique(), "| rows per session:", session_number.value_counts().unique())
```

**How to read the output.**

- The 24-hour grid over the five days has 43,200 timestamps. The file has 9,010 rows, so 34,190 grid timestamps have no row, a share of 0.791.
- The gap list shows what those timestamps are. There are 9 gaps: 5 of 1 hour (11:30 to 12:30, the midday break) and 4 of 18 hours (15:30 to 09:30 the next day). Every row before a gap is at 11:30:00 or 15:30:00, the end of a session.
- Numbering the sessions gives 10 sessions. Each session has 721 or 1,081 rows. Those are the 2-hour morning session ($2 \times 360 + 1$ rows, both end points included) and the 3-hour afternoon session ($3 \times 360 + 1$). No row is missing inside any session.

**The fix.** List the gaps and their lengths first, then decide the trading calendar from that list (here, two sessions a day, 09:30 to 11:30 and 12:30 to 15:30). Build any regular grid inside the sessions only, and never fill the closed hours.

**Where the idea is taught.** Lecture 09, sections 3 and 4.

### Gotcha 4: trusting the timestamps, rows that exist but do not move

**What goes wrong.** The spacing check of gotcha 3 says that no row is missing inside any session, and that is true, but it does not show that every row is a live quote. A frozen row is a row where neither mid price changed since the previous row. The 5-minute file has rows on all seven days, but on Saturdays, Sundays and some weekdays nothing trades and each row repeats the previous quote. The 10-second file covers one Monday to Friday and has one frozen session, the morning of 15 November. This section uses the 5-minute file, where the pattern is clearest.

```python
raw_long = pd.read_csv(long_path, parse_dates=["Time"], index_col="Time")
raw_long_mids = pd.DataFrame({"OAK": (raw_long["OAK_BID"] + raw_long["OAK_ASK"]) / 2,
                              "ELM": (raw_long["ELM_BID"] + raw_long["ELM_ASK"]) / 2})
unchanged_long = (raw_long_mids.diff() == 0).all(axis=1)
day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
display(unchanged_long.groupby(raw_long_mids.index.day_name()).mean().reindex(day_order).round(3)
        .to_frame("share of rows with no change").rename_axis("day of the week"))
long_frozen = frozen_share(raw_long_mids, bar_seconds=300)
print("sessions with more than half their rows frozen:", (long_frozen > 0.5).sum(), "of", len(long_frozen))

first_rows = raw_long_mids["OAK"].iloc[:900].reset_index(drop=True)
in_frozen_session = session_labels(raw_long_mids.index, 300).isin(long_frozen[long_frozen > 0.5].index).iloc[:900].to_numpy()
figure, axis = plt.subplots(figsize=(10, 4))
first_rows.plot(ax=axis, lw=0.8, label="OAK mid")
axis.scatter(first_rows.index[in_frozen_session], first_rows[in_frozen_session], s=4, color="tab:red", label="row in a frozen session")
axis.set_title("OAK mid against row number, first 900 rows of the 5-minute file")
axis.set_xlabel("row number"); axis.set_ylabel("mid price"); axis.legend()
plt.tight_layout()
```

**How to read the output.**

- On weekdays a share between 0.049 (Tuesday) and 0.074 (Friday) of rows show no change. On Saturday the share is 0.934 and on Sunday 0.950.
- 267 of the 819 sessions have more than half their rows frozen.
- In the chart, plotted against row number so that closed hours take no space, the frozen sessions are the two flat red stretches, the two weekends in these rows. The mid moves on every other stretch.

The next cell measures what the frozen rows do to the results of section 6. The right version uses `load_clean_mids`.

```python
long_mids = load_clean_mids(long_path, bar_seconds=300)
frozen_rows = []
for name, mids in [("file as given (wrong)", raw_long_mids), ("after load_clean_mids (right)", long_mids)]:
    labels = session_labels(mids.index, 300)
    oak_changes = np.log(mids["OAK"]).diff().where(labels.diff() == 0).dropna()
    engle = st.engle_granger_test(mids["ELM"], mids["OAK"])
    frozen_rows.append({"rows": len(mids), "days": mids.index.normalize().nunique(), "sessions": labels.nunique(),
                        "share of OAK returns exactly 0": round((oak_changes == 0).mean(), 4),
                        "Engle-Granger p-value": round(engle["p_value"], 4),
                        "half-life (bars)": round(ou.half_life(engle["spread"]), 1)})
pd.DataFrame(frozen_rows, index=["file as given (wrong)", "after load_clean_mids (right)"])
```

**How to read the output.**

- Cleaning keeps 17,070 of 25,383 rows, 280 of 410 days and 552 of 819 sessions.
- The share of OAK 5-minute returns that are exactly 0 falls from 0.3275 to 0.0151.
- The Engle-Granger p-value goes from 0.0458 on the file as given to 0.0641 after cleaning. The verdict at 5% flips from "cointegrated" to "no evidence of cointegration". The frozen rows add long stretches in which the spread does not move at all.
- The half-life of the fitted spread goes from 725.5 to 531.9 bars.
- Every 5-minute result from here on uses the cleaned rows.

**The fix.** After the spacing check, measure the frozen share of every session and plot the mid against row number. Drop sessions with no live quotes before any statistic, which `load_clean_mids` does in this lecture.

**Where the idea is taught.** Lecture 09, section 3.4 (frozen sessions) and section 4.1 (`load_clean_mids`).

### Gotcha 5: calling large moves outliers because their z-score is above 2

**What goes wrong.** The z-score of a value is its distance from the mean in standard deviations, $z_t = (r_t - \bar r) / s$, where $\bar r$ is the sample mean and $s$ the sample standard deviation. For a normal distribution 4.55% of values have $|z| > 2$, so a cut-off at 2 flags about 1 row in 22 of any data, errors or not. On fat-tailed returns, meaning returns whose large moves are more frequent than a normal distribution predicts, very large z-scores are ordinary moves as well. A data error is a value that cannot be a valid quote, and it has its own checks.

```python
oak_mid = (quotes["OAK_BID"] + quotes["OAK_ASK"]) / 2
oak_return = np.log(oak_mid).diff().where(session_number.diff() == 0)   # inside each session only
oak_zscore = (oak_return - oak_return.mean()) / oak_return.std()
short_mids = load_clean_mids(short_path, bar_seconds=10)
short_sessions = session_labels(short_mids.index, 10)
clean_oak_return = np.log(short_mids["OAK"]).diff().where(short_sessions.diff() == 0)
clean_zscore = (clean_oak_return - clean_oak_return.mean()) / clean_oak_return.std()
zscore_table = pd.DataFrame({
    "rows flagged": [(oak_zscore.abs() > cutoff).sum() for cutoff in (2, 4, 6)],
    "rows flagged, cleaned file": [(clean_zscore.abs() > cutoff).sum() for cutoff in (2, 4, 6)],
    "share flagged": [(oak_zscore.abs() > cutoff).sum() / oak_zscore.count() for cutoff in (2, 4, 6)],
    "share a normal distribution gives": [float(2 * stats.norm.sf(cutoff)) for cutoff in (2, 4, 6)],
}, index=["abs z above 2", "abs z above 4", "abs z above 6"])
display(zscore_table.style.format({"share flagged": "{:.3g}", "share a normal distribution gives": "{:.3g}"}))

error_checks = pd.Series({
    "missing values": int(quotes[price_columns].isna().sum().sum()),
    "prices at or below 0": int((quotes[price_columns] <= 0).sum().sum()),
    "crossed quotes (bid above ask)": int(((quotes["OAK_BID"] > quotes["OAK_ASK"]) | (quotes["ELM_BID"] > quotes["ELM_ASK"])).sum()),
    "locked quotes (bid equals ask)": int(((quotes["OAK_BID"] == quotes["OAK_ASK"]) | (quotes["ELM_BID"] == quotes["ELM_ASK"])).sum()),
})
display(error_checks.to_frame("rows"))
```

**How to read the output.**

- With $|z| > 2$ the cut-off flags 446 of the 9,000 returns inside sessions, a share of 0.0496. A normal distribution gives 0.0455, so the cut-off flags about the share it flags in any data set. None of these rows is wrong.
- Further out the returns are fat-tailed. $|z| > 4$ flags 39 rows where a normal distribution predicts about 0.6, and $|z| > 6$ flags 7 rows, where a normal distribution predicts a share of about $2 \times 10^{-9}$, which is 0 rows out of 9,000. These are large but valid quote changes.
- This table uses the raw file on purpose, because the point is what a z-score cut-off does to a file nobody has cleaned. The raw file still holds the locked rows and the frozen morning of 15 November. On the 8,106 returns left after `load_clean_mids` the counts are 442, 33 and 4, so the conclusion is the same.
- The checks for invalid quotes find 0 missing values, 0 prices at or below 0 and 0 crossed quotes. They find 174 locked quotes, which gotcha 7 looks at.

**The fix.** Check for values that cannot be valid: missing values, prices at or below 0, a bid above the ask, timestamps out of order. Treat large moves as data unless one of those checks fails. A related mistake is clipping each day's prices to that day's 0.1% and 99.9% quantiles: the quantiles use the whole day, so a clipped value at 10:00 depends on prices after 10:00, which is look-ahead if the series feeds a signal.

**Where the idea is taught.** Lecture 02c, section 4 (kurtosis and the Jarque-Bera test).

## 4. Cleaning (lecture 09, section 4)

### Gotcha 6: differencing and rolling across a session break

**What goes wrong.** This is the Start here mistake on the real file. A log return across a session break covers 1 hour or 18 hours of news but is stored as one 10-second return. Nine such rows in 9,000 change the standard deviation and, by far more, the excess kurtosis. Excess kurtosis is the fourth standardised moment minus 3, so it is 0 for a normal distribution and large when a few extreme values dominate. A rolling window that contains a break row carries that one move for its whole length.

```python
oak_return_all_rows = np.log(oak_mid).diff()            # wrong: includes the 9 break rows
break_table = pd.DataFrame({
    "rows": [oak_return_all_rows.count(), oak_return.count(), clean_oak_return.count()],
    "standard deviation": [oak_return_all_rows.std(), oak_return.std(), clean_oak_return.std()],
    "excess kurtosis": [oak_return_all_rows.kurt(), oak_return.kurt(), clean_oak_return.kurt()],
    "largest absolute return": [oak_return_all_rows.abs().max(), oak_return.abs().max(), clean_oak_return.abs().max()],
}, index=["diff across breaks (wrong)", "diff inside each session (right)", "inside each session, after load_clean_mids"])
display(break_table.round({"standard deviation": 6, "excess kurtosis": 2, "largest absolute return": 6}))

window_rows = 60                                         # 60 rows of 10 seconds = 10 minutes
rolling_wrong = oak_return_all_rows.rolling(window_rows).std()
rolling_right = oak_return.groupby(session_number).rolling(window_rows, min_periods=window_rows // 2).std().droplevel(0)
morning = slice("2023-11-16 09:30", "2023-11-16 10:30")
figure, axis = plt.subplots(figsize=(10, 4))
rolling_wrong.loc[morning].plot(ax=axis, label="window crosses the overnight break (wrong)")
rolling_right.loc[morning].plot(ax=axis, label="window inside the session (right)")
axis.set_title("OAK: 10-minute rolling std of 10-second log returns, 16 Nov 2023, first hour")
axis.set_xlabel("time"); axis.set_ylabel("rolling standard deviation"); axis.legend()
plt.tight_layout()
```

**How to read the output.**

- With the break rows the standard deviation is 0.000305, and inside sessions only it is 0.000197, so the 9 rows make the typical 10-second move look about 1.5 times larger.
- Excess kurtosis falls from 2288.27 to 56.71. Most of the fat tail in the first number comes from 9 rows.
- The first two rows use the raw file, because the point is the break rows. The third row shows that the remaining 56.71 also has a cause. After `load_clean_mids` removes the locked rows and the frozen session, the excess kurtosis is 4.10 and the largest absolute return is 0.001847.
- The largest absolute return with breaks is 0.020393, the overnight move into 16 November. Inside sessions the largest is 0.005115.
- In the chart the window that crosses the break starts high and stays high for exactly 60 rows, then drops when the overnight return leaves the window at 09:40. The window inside the session starts once it has 30 rows and shows the actual volatility of the first 10 minutes.

**The fix.** Number the sessions from the time gaps, then compute returns with `diff().where(session_number.diff() == 0)` and rolling statistics with `groupby(session_number).rolling(...)`. Treat the overnight move as its own quantity if you need it.

**Where the idea is taught.** Lecture 00b, section 4.1 (`shift`) and section 4.3 (`rolling`). Lecture 09, section 4.

### Gotcha 7: treating locked quotes as free trading

**What goes wrong.** A locked quote is a best bid equal to the best ask. The quoted spread, ask minus bid, is then 0, which suggests a trade costs nothing to cross. In this file OAK is locked on 15 November from 12:30:00 to 12:58:50, and ELM for almost all of that stretch, and the quote barely moves during that stretch. A cost estimate that averages the quoted spread then includes a stretch of zero costs, and the mid price adds a run of zero returns.

```python
oak_spread = quotes["OAK_ASK"] - quotes["OAK_BID"]
elm_spread = quotes["ELM_ASK"] - quotes["ELM_BID"]
locked = (oak_spread == 0) | (elm_spread == 0)
short_frozen = frozen_share(pd.DataFrame({"OAK": oak_mid, "ELM": (quotes["ELM_BID"] + quotes["ELM_ASK"]) / 2}), 10)
frozen_rows_10s = session_number.isin(short_frozen[short_frozen > 0.5].index)    # the frozen morning of 15 Nov
other = ~locked & ~frozen_rows_10s
locked_table = pd.DataFrame({
    "rows": [locked.sum(), frozen_rows_10s.sum(), other.sum()],
    "rows with OAK locked": [(oak_spread[locked] == 0).sum(), 0, 0],
    "rows with ELM locked": [(elm_spread[locked] == 0).sum(), 0, 0],
    "median OAK quoted spread": [oak_spread[group].median() for group in (locked, frozen_rows_10s, other)],
    "share of OAK mid returns equal to 0": [(oak_return[group] == 0).mean() for group in (locked, frozen_rows_10s, other)],
}, index=["locked rows", "frozen morning session, 15 Nov", "all other rows"])
display(locked_table.round(3))
print("locked from", quotes.index[locked].min(), "to", quotes.index[locked].max())

afternoon = slice("2023-11-15 12:30", "2023-11-15 13:30")
figure, axis = plt.subplots(figsize=(10, 4))
oak_spread.loc[afternoon].plot(ax=axis, label="OAK ask minus bid")
elm_spread.loc[afternoon].plot(ax=axis, label="ELM ask minus bid", alpha=0.7)
axis.axvspan(quotes.index[locked].min(), quotes.index[locked].max(), color="tab:red", alpha=0.15, label="locked stretch")
axis.set_title("Quoted spreads, 15 Nov 2023, 12:30 to 13:30")
axis.set_xlabel("time"); axis.set_ylabel("ask minus bid (price units)"); axis.legend(loc="upper right")
plt.tight_layout()
```

**How to read the output.**

- 174 rows are locked, from 12:30:00 to 12:58:50 on 15 November. OAK is locked on all 174 and ELM on 170 of them.
- The median OAK quoted spread is 0.0 on those rows, 0.8 in the frozen morning session before them, and 0.2 on all other rows.
- The share of OAK mid returns equal to 0 is 0.672 on the locked rows and 0.942 in the frozen morning session, against 0.066 on all other rows. Leaving the frozen session in the comparison group would double that last share, so it has its own row.
- In the chart both spreads sit at 0 in the shaded stretch, except for ELM's first rows of the session, where its spread is 13.5. Both return to their usual level at 12:59.

**The fix.** Flag locked rows, then leave them out of any cost estimate and out of return statistics, or drop the stretch. Take the trading cost from the quoted spread on normal rows.

**Where the idea is taught.** Lecture 01 (the order book, bid, ask and the quoted spread) and lecture 09, section 4.

## 6. The relationship (lecture 09, sections 6 and 7)

The relationship gotchas need a longer sample, so this section and the ones after it use the 5-minute file after `load_clean_mids`, as lecture 09 does. As in sections 6 to 8 of lecture 09, the price of each asset is its mid price, the average of the bid and the ask.

```python
oak = long_mids["OAK"]                              # long_mids comes from load_clean_mids in gotcha 4
elm = long_mids["ELM"]
session_5min = session_labels(long_mids.index, 300)
pd.Series({"rows": len(oak), "first row": oak.index[0], "last row": oak.index[-1],
           "sessions": session_5min.nunique(), "correlation of the two prices": round(oak.corr(elm), 3)}).to_frame("5-minute file, cleaned")
```

### Gotcha 8: using ELM minus OAK as the spread because the prices are close

**What goes wrong.** The hedge ratio is the number of units of OAK held against 1 unit of ELM. Taking the plain difference ELM minus OAK assumes a hedge ratio of 1. The two prices are close in level, which says nothing about how far ELM moves for each move in OAK. The ordinary least squares (OLS) slope of ELM on OAK estimates that number from the data.

```python
fitted_ratio = signals.ols_hedge_ratio(elm, oak)
plain_difference = signals.make_spread(elm, oak, 1.0)
hedged_spread = signals.make_spread(elm, oak, fitted_ratio)
spread_table = pd.DataFrame({
    "hedge ratio": [1.0, fitted_ratio],
    "standard deviation": [plain_difference.std(), hedged_spread.std()],
    "ADF p-value": [st.adf_test(plain_difference)["p_value"], np.nan],
    "Engle-Granger p-value": [np.nan, st.engle_granger_test(elm, oak)["p_value"]],
}, index=["ELM minus OAK (assumed ratio 1)", "ELM minus fitted ratio times OAK"])
display(spread_table.round(3))

figure, axis = plt.subplots(figsize=(10, 4))
(plain_difference - plain_difference.mean()).plot(ax=axis, lw=0.6, label="ELM minus OAK")
(hedged_spread - hedged_spread.mean()).plot(ax=axis, lw=0.6, label=f"ELM minus {fitted_ratio:.3f} times OAK")
axis.axhline(0, color="gray", lw=0.8)
axis.set_title("Two spreads, each minus its own mean, 5-minute file")
axis.set_xlabel("time"); axis.set_ylabel("spread minus its mean (price units)"); axis.legend()
plt.tight_layout()
```

**How to read the output.**

- The plain difference has an ADF p-value of 0.343. ADF does not reject a unit root, so there is no evidence that ELM minus OAK returns to a mean. The ratio 1 is not fitted, so plain ADF critical values are the right ones for it.
- The fitted hedge ratio is 0.837. The spread built with it has standard deviation 28.247 against 37.984. Its Engle-Granger p-value is 0.064, which does not reject at 5%. Estimating the ratio gives the right spread to test, but it does not by itself make the pair cointegrated.
- In the chart both spreads stay away from their means for months at a time, which is why the evidence is borderline.

**The fix.** Treat a hedge ratio of 1 as an assumption to test. Estimate the ratio, then test the spread built with it.

**Where the idea is taught.** Lecture 03, section 2 (the hedge ratio from least squares) and lecture 02b, section 2.

### Gotcha 9: calling an AR(1) coefficient below 1 mean-reverting, and quoting the half-life in clock time

**What goes wrong.** The AR(1) model writes the spread's distance from its mean as a fixed fraction $\phi$ of the previous row's distance plus noise, $x_t - \mu = \phi\,(x_{t-1} - \mu) + \varepsilon_t$. A random walk has $\phi = 1$. The OLS estimate of $\phi$ is below 1 on almost any finite sample, including a random walk, so "the estimate is below 1" is not evidence, and the ADF test is. The half-life, $\ln 2 / (-\ln \phi)$, is a number of rows, and a row here is 5 minutes of trading time, with 5 trading hours per day.

```python
random_walk = data.random_walk(len(oak), seed=1)
persistence_table = pd.DataFrame({
    name: {"persistence (phi)": ou.fit_ou(series)["persistence"],
           "half-life in rows": ou.fit_ou(series)["half_life"],
           "ADF p-value": st.adf_test(series)["p_value"]}
    for name, series in [("ELM minus OAK", plain_difference), ("simulated random walk", random_walk)]
}).T
display(persistence_table.round({"persistence (phi)": 5, "half-life in rows": 1, "ADF p-value": 3}))

session_hours_per_day = 5
half_life_rows = ou.fit_ou(hedged_spread)["half_life"]
half_life_hours = half_life_rows * 5 / 60
display(pd.Series({"half-life of the hedged spread in rows": round(half_life_rows, 1),
                   "in trading hours (rows times 5 minutes)": round(half_life_hours, 1),
                   "in trading days of 5 hours (right)": round(half_life_hours / session_hours_per_day, 1),
                   "in 24-hour days (wrong)": round(half_life_hours / 24, 1)}).to_frame("hedged spread"))
```

**How to read the output.**

- ELM minus OAK has an estimated persistence of 0.99951, below 1, and a half-life of 1406.8 rows. Its ADF p-value is 0.343, so the test finds no evidence of mean reversion.
- A simulated random walk of the same length, which has $\phi = 1$ by construction, also gives an estimate below 1, 0.99986, with a half-life of 4964.7 rows and an ADF p-value of 0.722.
- The hedged spread has a half-life of 531.9 rows. At 5 minutes per row that is 44.3 trading hours, which is 8.9 trading days of 5 hours. Dividing by 24 hours gives 1.8 days, which understates the holding time by a factor of about 5.

**The fix.** Read mean reversion from the ADF or Engle-Granger p-value, not from $\hat\phi < 1$. State a half-life as rows times the bar length, counted in trading hours of the session calendar.

**Where the idea is taught.** Lecture 02a, section 2 (AR(1) and unit roots) and lecture 04, section 5 (the half-life).

### Gotcha 10: running plain ADF on a spread whose hedge ratio was fitted on the same data

**What goes wrong.** OLS picks the hedge ratio that makes the residual spread as small as possible on this sample. That choice also makes the spread look more stationary than it is, even for two unrelated random walks. Plain ADF critical values assume the series was given, not fitted. The Engle-Granger test uses the same ADF statistic with stricter critical values that account for the fitted ratio.

```python
engle_granger = st.engle_granger_test(elm, oak)
adf_on_spread = st.adf_test(engle_granger["spread"])
fitted_test_table = pd.DataFrame({
    "test statistic": [adf_on_spread["stat"], engle_granger["stat"]],
    "5% critical value": [adf_on_spread["critical_values"]["5%"], engle_granger["critical_values"]["5%"]],
    "p-value": [adf_on_spread["p_value"], engle_granger["p_value"]],
}, index=["plain ADF on the fitted spread (wrong)", "Engle-Granger (right)"])
fitted_test_table.round(4)
```

**How to read the output.**

- Both rows use almost the same statistic, about $-3.236$. The difference is the 5% critical value, $-2.8617$ for plain ADF against $-3.3365$ for Engle-Granger.
- Plain ADF gives a p-value of 0.0180, a rejection at 5%. Engle-Granger gives 0.0641, no rejection. The wrong test reaches the opposite verdict, and its p-value is about 3.6 times too small.

**The fix.** When the hedge ratio was estimated on the same data, test the spread with `engle_granger_test` (or Johansen), not with `adf_test`.

**Where the idea is taught.** Lecture 02b, section 2, step 3 (why the critical values are stricter than plain ADF).

### Gotcha 11: not writing which asset is on the left

**What goes wrong.** A hedge ratio depends on the convention used to get it. OLS of ELM on OAK minimises the vertical distances in ELM. OLS of OAK on ELM minimises the distances in OAK, and its slope is not the reciprocal of the first one unless the fit is perfect. Johansen returns weights, normalised so that the first asset has weight 1, and a negative weight means a short position. Reading a weight with the wrong sign turns a spread into a sum.

```python
reverse_ratio = signals.ols_hedge_ratio(oak, elm)
johansen_weights = st.johansen_test(pd.DataFrame({"ELM": elm, "OAK": oak}))["hedge_weights"]
units_of_oak = {"OLS of ELM on OAK": fitted_ratio,
                "OLS of OAK on ELM, inverted": 1 / reverse_ratio,
                "Johansen, minus the OAK weight": -johansen_weights["OAK"],
                "Johansen weight read with the wrong sign": johansen_weights["OAK"]}
convention_table = pd.DataFrame({
    "units of OAK per 1 ELM": units_of_oak,
    "spread standard deviation": {name: signals.make_spread(elm, oak, ratio).std() for name, ratio in units_of_oak.items()},
    "ADF p-value of the spread": {name: st.adf_test(signals.make_spread(elm, oak, ratio))["p_value"] for name, ratio in units_of_oak.items()},
})
display(convention_table.round(4))
print(f"OLS of OAK on ELM, not inverted: {reverse_ratio:.4f} units of ELM per 1 OAK")
```

**How to read the output.**

- OLS of ELM on OAK gives 0.8365 units of OAK per ELM. OLS of OAK on ELM gives 1.1415 units of ELM per OAK, which inverts to 0.8761, not 0.8365. Johansen gives a weight of $-0.7518$ on OAK, so the spread is ELM minus 0.7518 times OAK.
- The three spreads built with the right signs have standard deviations of 28.2475, 28.9072 and 31.1645, and ADF p-values of 0.0180, 0.0424 and 0.0097. These ADF values use fitted ratios, so gotcha 10 applies and they are for comparison only.
- With the Johansen weight read as a hedge ratio of $-0.7518$, `make_spread` builds ELM plus 0.7518 times OAK. Its standard deviation is 248.3316, about 9 times larger, and its ADF p-value is 0.2650.

**The fix.** Write the convention next to every ratio: "units of OAK per 1 ELM, from OLS of ELM on OAK". Rebuild the spread from the ratio and look at its standard deviation and chart before testing it.

**Where the idea is taught.** Lecture 02b, section 3 (Johansen weights) and lecture 03, section 2.

## 8. Reading the tests (lecture 09, sections 8 and 9)

### Gotcha 12: reading a tiny p-value as a large effect, and Granger as cause

**What goes wrong.** A p-value measures how surprising the data are under the null hypothesis, and it shrinks as the sample grows even when the effect stays the same size. With 9,000 rows a very small effect gets a very small p-value. The Granger test asks whether past values of one series improve a forecast of another series beyond that series' own past. A rejection is predictability. It does not show cause, and on 10-second bars most of the co-movement happens inside the same bar.

```python
returns_10s = np.log(short_mids).diff()[short_sessions.diff() == 0]       # cleaned file, inside each session
previous_oak = returns_10s["OAK"].groupby(short_sessions[returns_10s.index]).shift(1)   # no shift across a session break
# grangercausalitytests checks whether the second column helps predict the first.
oak_to_elm = grangercausalitytests(returns_10s[["ELM", "OAK"]].to_numpy(), maxlag=[1])[1][0]["ssr_ftest"][1]
elm_to_oak = grangercausalitytests(returns_10s[["OAK", "ELM"]].to_numpy(), maxlag=[1])[1][0]["ssr_ftest"][1]
has_previous = previous_oak.notna()
lag_one_slope = np.polyfit(previous_oak[has_previous], returns_10s["ELM"][has_previous], deg=1)[0]
clean_quotes = quotes.loc[short_mids.index]
half_spread = ((clean_quotes["ELM_ASK"] - clean_quotes["ELM_BID"]) / short_mids["ELM"]).median() / 2
effect_table = pd.Series({
    "Granger p-value, OAK helps predict ELM": oak_to_elm,
    "Granger p-value, ELM helps predict OAK": elm_to_oak,
    "correlation of OAK and ELM returns, same row": returns_10s["OAK"].corr(returns_10s["ELM"]),
    "correlation of ELM with OAK one row earlier": returns_10s["ELM"].corr(previous_oak),
    "predicted ELM return after a 1-std OAK return": lag_one_slope * returns_10s["OAK"].std(),
    "half of ELM's quoted spread, as a log return": half_spread,
}).to_frame("value")
display(effect_table.style.format("{:.3g}"))
print("returns used:", len(returns_10s))
```

**How to read the output.**

- Granger from OAK to ELM has a p-value of 1.93e-05 on the 8,106 cleaned returns, a strong rejection. From ELM to OAK it is 0.629, no rejection.
- The size of the effect is small. The correlation of ELM's return with OAK's return one row earlier, inside the same session, is 0.0145. The correlation inside the same row is 0.916, about 63 times larger.
- After an OAK return of one standard deviation the fitted lag-1 slope predicts an ELM return of 2.78e-06. Half of ELM's quoted spread, the cost of crossing from the mid to the bid or the ask, is 4.91e-05 in the same units, about 18 times larger. Crossing the spread to trade on the prediction costs more than the prediction is worth.
- Lecture 09, section 9, measures the same effect with a regression on the last return of both assets, which predicts a larger move: 0.018 in price units on average, against half a quoted spread of 0.125. That is about a seventh of the cost. Both measures give the same conclusion.
- The test result says OAK's last 10 seconds carry a little information about ELM's next 10 seconds. It says nothing about what moves either price.

**The fix.** Report an effect size next to every p-value: a correlation, a slope or a predicted move in price or return units. Compare any predicted move with the cost of trading on it.

**Where the idea is taught.** Lecture 02a, section 1 (p-values and power) and lecture 09, section 9 (lead-lag).

The same correlation on the raw 10-second file is lower. The next cell finds which rows cause the difference.

```python
raw_elm_return = np.log((quotes["ELM_BID"] + quotes["ELM_ASK"]) / 2).diff().where(session_number.diff() == 0)
raw_returns = pd.DataFrame({"OAK": oak_return, "ELM": raw_elm_return}).dropna()
outside_lock = ~locked[raw_returns.index]
outside_frozen = ~frozen_rows_10s[raw_returns.index]
pd.Series({
    "raw file, all returns inside sessions": raw_returns["OAK"].corr(raw_returns["ELM"]),
    "raw file, without the 174 locked rows": raw_returns[outside_lock]["OAK"].corr(raw_returns[outside_lock]["ELM"]),
    "raw file, without the frozen session": raw_returns[outside_frozen]["OAK"].corr(raw_returns[outside_frozen]["ELM"]),
    "after load_clean_mids": returns_10s["OAK"].corr(returns_10s["ELM"]),
    "the locked rows only": raw_returns[~outside_lock]["OAK"].corr(raw_returns[~outside_lock]["ELM"]),
}).round(3).to_frame("same-row correlation of OAK and ELM returns")
```

**How to read the output.**

- On the raw file the same-row correlation is 0.818. Leaving out the 174 locked rows alone raises it to 0.915, and `load_clean_mids` gives 0.916. Leaving out the frozen session alone leaves it at 0.818.
- So the locked rows cause the difference. Inside the locked rows the correlation is $-0.125$: the two mids move in unrelated ways during that stretch. The frozen session adds zero returns to both assets at once, which does not change the correlation at 3 decimals.
- One stretch of 174 rows in 9,000 moves a correlation by about 0.1. Clean the file before measuring a relationship, and quote the cleaned number.

### Gotcha 13: reading an ARCH-LM rejection as a broken relationship

**What goes wrong.** Heteroskedasticity means that the variance of a series changes over time. The ARCH-LM test (Engle's Lagrange multiplier test) regresses squared changes on their own past squares, and the Breusch-Pagan test regresses squared residuals on the regressors. A rejection says the size of the moves changes. It says nothing about the mean relationship, the hedge ratio. That is checked by estimating the hedge ratio on separate parts of the sample.

```python
spread_change = hedged_spread.diff().where(session_5min.diff() == 0).dropna()
arch_result = het_arch(spread_change, nlags=5, result_object=True)
monthly_std = spread_change.groupby(spread_change.index.to_period("M")).std()

half_point = len(oak) // 2
print(f"ARCH-LM statistic {arch_result.lm:.1f}, p-value {arch_result.lmpval:.2e}")
print(f"monthly std: lowest {monthly_std.min():.3f} ({monthly_std.idxmin()}), highest {monthly_std.max():.3f} ({monthly_std.idxmax()})")
halves_table = pd.DataFrame({
    "hedge ratio, OLS of ELM on OAK": [fitted_ratio, signals.ols_hedge_ratio(elm.iloc[:half_point], oak.iloc[:half_point]),
                                       signals.ols_hedge_ratio(elm.iloc[half_point:], oak.iloc[half_point:])],
}, index=["whole sample", "first half", "second half"])
display(halves_table.round(3))

figure, axis = plt.subplots(figsize=(10, 3.5))
monthly_std.plot(ax=axis, marker="o")
axis.set_title("Standard deviation of 5-minute changes in the hedged spread, by month")
axis.set_xlabel("month"); axis.set_ylabel("standard deviation (price units)")
plt.tight_layout()
```

**How to read the output.**

- The ARCH-LM statistic is 2086.8 and its p-value prints as 0.00e+00, smaller than the smallest positive float64. The chart shows what it detects. The monthly standard deviation of spread changes ranges from 0.614 (February 2023) to 1.689 (June 2023).
- The hedge ratio is a separate question. It is 0.828 on the first half and 0.912 on the second half, against 0.837 on the whole sample. A change of that size moves the mean relationship, and ARCH-LM does not test it.

**The fix.** Read an ARCH-LM or Breusch-Pagan rejection as "size positions by recent volatility". Check for a break in the relationship by re-estimating the hedge ratio, and the cointegration test, on separate parts of the sample.

**Where the idea is taught.** Lecture 02c, section 2, step 5 (heteroskedasticity) and lecture 09, sections 6, 13 and 18.2.

## 10. Does it survive? (lecture 09, section 18)

### Gotcha 14: keeping the bar length or regression direction that passes

**What goes wrong.** A borderline result changes with choices that should not matter: the bar length, meaning the time between rows, and which asset goes on the left of the Engle-Granger regression. Trying several choices and reporting the one with $p < 0.05$ is multiple testing. Each extra choice is another chance for a 5% test to pass by luck.

The 10-minute and 30-minute bars below are every 2nd and every 6th row of the 5-minute file, so each is the quote at a 10-minute or 30-minute mark.

```python
bar_rows = []
for step, minutes in [(1, 5), (2, 10), (6, 30)]:
    elm_bars, oak_bars = elm.iloc[::step], oak.iloc[::step]
    bar_rows.append({"bar length (minutes)": minutes, "rows": len(elm_bars),
                     "ELM on OAK": st.engle_granger_test(elm_bars, oak_bars)["p_value"],
                     "OAK on ELM": st.engle_granger_test(oak_bars, elm_bars)["p_value"]})
bar_table = pd.DataFrame(bar_rows).set_index("bar length (minutes)")
display(bar_table.round(4))

figure, axis = plt.subplots(figsize=(8, 3.5))
bar_table[["ELM on OAK", "OAK on ELM"]].plot.bar(ax=axis, rot=0)
axis.axhline(0.05, color="tab:red", ls="--", lw=1, label="5% level")
axis.set_title("Engle-Granger p-value by bar length and regression direction")
axis.set_xlabel("bar length (minutes)"); axis.set_ylabel("p-value"); axis.legend()
plt.tight_layout()
```

**How to read the output.**

- With ELM on the left the p-values are 0.0641, 0.0452 and 0.0165 at 5, 10 and 30 minutes. The 5-minute result, the one sections 6 to 9 use, does not reject at 5%, while the two longer bars do.
- With OAK on the left they are 0.1287, 0.0803 and 0.0394. Only the 30-minute result rejects.
- Six reasonable choices give p-values from 0.0165 to 0.1287, and 3 of the 6 fall below 0.05. That is what borderline evidence looks like.

**The fix.** Fix the bar length and the direction before running the test, and report every variant you ran. If half of six variants pass, the evidence is weak. Johansen avoids the direction choice because it treats both assets the same way.

**Where the idea is taught.** Lecture 02c, section 5 (multiple testing and Benjamini-Hochberg) and lecture 02b, section 3 (Johansen).

## Summary

| Stage (lecture 09 section) | Gotcha | The one-line fix |
|---|---|---|
| Start here | A `diff` across the overnight gap | Compute differences inside each session |
| Loading (2) | 1. No `parse_dates` | Parse `Time` into a `DatetimeIndex` and check its dtype |
| Loading (2) | 2. float32 prices in statistics | Read float64, or convert with `astype("float64")` and round to the tick |
| Checking (3) | 3. A 24-hour grid reports 79% missing | List the gaps first, then fix the trading calendar |
| Checking (3.4) | 4. Rows that exist but do not move | Measure the frozen share per session and drop frozen sessions (`load_clean_mids`) |
| Checking (3) | 5. $\lvert z \rvert > 2$ as an error check | Check for missing, non-positive and crossed quotes |
| Cleaning (4) | 6. Returns and windows across breaks | `diff` and `rolling` within each session number |
| Cleaning (4) | 7. Locked quotes as free trading | Flag them and keep them out of costs and return statistics |
| Relationship (6, 7) | 8. Hedge ratio of 1 by assumption | Estimate the ratio and test the spread built with it |
| Relationship (6, 7) | 9. $\hat\phi < 1$ as evidence, half-life in clock time | Use ADF or Engle-Granger, state the half-life in trading hours |
| Relationship (6, 7) | 10. Plain ADF on a fitted spread | Use Engle-Granger or Johansen |
| Relationship (6, 7) | 11. Unstated regression direction | Write "units of OAK per 1 ELM" and rebuild the spread |
| Tests (8, 9) | 12. Tiny p-value read as a large effect, Granger as cause | Report effect size, on cleaned rows, and compare with the quoted spread |
| Tests (8) | 13. ARCH-LM read as a broken relationship | Re-estimate the hedge ratio on separate halves |
| Robustness (18) | 14. Keeping the variant that passes | Fix the choices first and report every variant |

One habit covers every stage. A notebook keeps variables in memory between cells, so a number can come from a cell that was run out of order, edited, or deleted. Restart the kernel and run all cells before believing a number.

### Check your understanding

- Q1. A spacing check on a 5-minute file finds no missing rows inside any session, yet 33% of the returns are exactly 0. What do you check next, and what do you do with the sessions it flags?
- Q2. A float32 price of 2530.699951 comes from a quote with a tick of 0.1. What does `.astype("float64").round(2)` return, and why is that the exact quote?
- Q3. A spread has $\hat\phi = 0.998$ on 5-minute bars, and the ADF p-value is 0.40. Is it mean-reverting? What is its half-life in rows, and in trading days of 5 hours?
- Q4. A plain ADF test on a spread with a fitted hedge ratio gives $p = 0.03$. Why can the Engle-Granger p-value on the same spread be above 0.05?
- Q5. A lead-lag test gives a p-value of $10^{-6}$ and a predicted move of 0.2 ticks. The quoted spread is 2 ticks. Is there a trade?

## Answers

- **Q1.** Check whether those rows are live quotes. Compute the share of rows where neither mid changed, per session and per day of the week, and plot the mid against row number. Drop the sessions whose frozen share is above one half before any statistic, as `load_clean_mids` does. On this file that removes 267 of 819 sessions and moves the Engle-Granger p-value from 0.0458 to 0.0641.
- **Q2.** It returns 2530.7. The float32 storage error is at most half the gap between float32 values, about 0.00012, and rounding to 2 decimals removes any error below 0.005. Every valid quote is a multiple of 0.1, so the rounded value is the quote.
- **Q3.** The ADF p-value of 0.40 gives no evidence of mean reversion, so the estimate below 1 does not count. If you use the number anyway, the half-life is $\ln 2 / (-\ln 0.998) \approx 346$ rows, which is $346 \times 5 / 60 \approx 28.8$ trading hours, or about 5.8 trading days of 5 hours.
- **Q4.** The fitted hedge ratio was chosen to make the spread as small as possible on this sample, so its ADF statistic is more negative than it would be for a given ratio. Engle-Granger compares the statistic with critical values that allow for the fit. Those are further from 0, so the same statistic gives a larger p-value.
- **Q5.** No. The test says the predictability is real, and its size is 0.2 ticks. Crossing the spread costs about 1 tick per side, 5 times the predicted move, before any other cost.