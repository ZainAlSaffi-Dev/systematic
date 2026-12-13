# 09 · Case study: researching a pair from a raw quote file

Lectures 01 to 08 each teach one tool. This lecture is one complete piece of research, in the order it was done. It starts with a raw file of best bid and ask quotes for two related assets, called OAK and ELM, and ends with a trading rule, a backtest and a written conclusion.

After each step there are one or two blocks about the reasoning:

- **What I was thinking** gives the reasoning at the time: what the output showed, what I concluded from it, and why the next step followed.
- **Looking back** appears where a later step or a second reading changed a conclusion. It says what changed and which output shows it.

Both are part of the method, because a study is a sequence of decisions made with the information available at each point, and some of them are revised.

The study has four parts.

| Part | Sections | The question |
|---|---|---|
| 1. The data | 1 to 5 | Can the file be used, and what is one price per asset? |
| 2. The diagnosis | 6 to 13 | Is there a spread that returns to a level, and how does it behave? |
| 3. The model and the trade | 14 to 17 | A hedge ratio that updates, a model of the spread, entry and exit levels, a backtest |
| 4. Judging the work | 18 and 19 | Does the result hold up, and what is the conclusion? |

The lecture is long, and each part can be read in one sitting.

## What you'll be able to do after this lecture

- Take a quote file you have never seen and answer five questions about it from a dozen rows.
- Load only the columns you need, in chunks, and find the trading calendar, the impossible quotes and the frozen quotes before computing any statistic.
- Build one price per asset, a hedge ratio and a spread, and read a battery of tests on it as a set.
- Measure the memory of a spread, the size of its tails and the clustering of its volatility, and say what each means for a trade.
- Check a test on made-up data with a known answer before believing it on real data.
- Estimate a hedge ratio from past rows only, fit an Ornstein-Uhlenbeck (OU) process to the spread, and compute entry and exit levels from it.
- Backtest a rule at the quoted bid and ask with quoted sizes, on rows that were not used to fit anything.
- Write down what a study does and does not show.

## What you need first

- Lecture 00b, section 10: reading a file in chunks.
- Lecture 01: bid, ask, mid price and microprice.
- Lectures 02a, 02b and 02c: ADF and KPSS, Engle-Granger and Johansen, Hurst, variance ratio, Ljung-Box and Jarque-Bera.
- Lecture 03: the hedge ratio and the spread.
- Lecture 04: the OU process and the half-life.
- Lectures 06 and 07: backtesting, and fitting on one period and testing on another.

The first section, "Start here", needs none of these. Lecture A5 (the Kalman filter) helps for section 14 and is not required. Lecture 09b lists the mistakes that are easy to make at each stage of this lecture and shows the size of each one on the same data.

**About the data.** `pair_quotes_10s.csv` and `pair_quotes_5min.csv` are anonymised practice data. The asset names are made up, the prices are rescaled, the sizes are perturbed and the dates are shifted. Nothing here is a record of a real market or date. The reasoning blocks are retold on this practice data, so every number in them is a number this lecture prints.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from IPython.display import display
from scipy import stats
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.regression.recursive_ls import RecursiveLS
from statsmodels.stats.diagnostic import breaks_cusumolsresid, breaks_hansen, het_arch, het_breuschpagan
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import grangercausalitytests

from systematic import data, orderbook, ou, signals, stats_tests
from systematic.advanced import kalman

%matplotlib inline
```

## Start here: five questions on twelve rows

**The problem.** A new file arrives with a short description: "quotes for two related assets". Before any statistic, look at a few rows and answer five questions by eye. Every later section is one of these questions asked of the whole file.

**The words.**

- A **quote** is the best price someone will buy at (the **bid**) and the best price someone will sell at (the **ask**), at one moment.
- The **mid** is the average of the bid and the ask. It gives one price per asset per row.
- The **gap** here is the ELM mid minus the OAK mid: how far apart the two prices are. Subtracting one mid from the other holds 1 unit of OAK against 1 unit of ELM. That 1 is an assumption, made here because the two prices are close in level. Section 6 tests it, and section 7 estimates the number from the data.

The cell below shows 12 consecutive rows from the first day and adds four columns that can each be checked by hand.

```python
quotes = pd.read_csv(data.SAMPLE_DIR / "pair_quotes_10s.csv", parse_dates=["Time"], index_col="Time")

twelve_rows = quotes.loc["2023-11-13 11:29:10":"2023-11-13 12:30:50", ["OAK_BID", "OAK_ASK", "ELM_BID", "ELM_ASK"]].copy()
twelve_rows["seconds since last row"] = twelve_rows.index.to_series().diff().dt.total_seconds()
twelve_rows["OAK mid"] = (twelve_rows["OAK_BID"] + twelve_rows["OAK_ASK"]) / 2
twelve_rows["ELM mid"] = (twelve_rows["ELM_BID"] + twelve_rows["ELM_ASK"]) / 2
twelve_rows["gap"] = twelve_rows["ELM mid"] - twelve_rows["OAK mid"]
display(twelve_rows)
```

**The five questions, answered from the table.**

| Question | Answer from these 12 rows | Done on the whole file in |
|---|---|---|
| 1. What is one row? | The best bid and ask of OAK and of ELM at one time. In the first row OAK is bid 2549.6 and offered at 2549.8. | Sections 1 and 2 |
| 2. Are the rows evenly spaced? | 10 seconds apart, except one step of 3,600 seconds between 11:30:00 and 12:30:00. | Sections 3 and 4 |
| 3. Is every quote possible? | Yes here. The ask is above the bid in all 12 rows. | Sections 3 and 4 |
| 4. What is one price per asset? | The mid. First row: $(2549.6 + 2549.8) / 2 = 2549.70$ for OAK and $(2608.25 + 2608.75) / 2 = 2608.50$ for ELM. | Section 5 |
| 5. How far apart are the two prices, and does that distance move? | First row: $2608.50 - 2549.70 = 58.80$. Over the 12 rows the gap goes from 58.75 to 60.55. | Sections 6 to 18 |

**How to read it.**

- Question 2 already found something. A 1-hour hole is either missing data or a closed market. The two need different treatment, so section 3 finds out which.
- Question 5 is the research question, because a pair trade needs a gap that returns to a level. Twelve rows cannot show that, since all they show is that the gap moves.

**Nearest related concept.** This is **exploratory data analysis**, the general name for looking at data before fitting a model to it. It is the same activity. The difference for market data is that the order of the rows carries information, so the checks are about time: spacing, gaps and what was known at each row.

**Common mistake.** The mistake is starting with a test, because a test run on a file with a midday hole, an overnight hole and a stretch of frozen quotes returns a number with no error message, and the number is wrong.

### Check your understanding (start here)

1. In the row at 12:30:10, OAK is bid 2550.2 and offered at 2550.4, and ELM is bid 2610.25 and offered at 2610.50. Compute both mids and the gap.
2. The step between 11:30:00 and 12:30:00 is 3,600 seconds. How many 10-second rows would fill it if the market had been open?
3. Why can 12 rows not answer whether the gap returns to a level?

## 1. The brief and the two files

**The brief.** "Here are quotes for two assets that are known to move together. Is there a pair trade?"

A brief like this cannot be tested as written. The first job is to turn it into questions that each have a number as an answer:

| Question | The number that answers it | Section |
|---|---|---|
| Is the data usable as it is? | Counts of missing values, gaps, impossible quotes and frozen quotes | 3, 4 |
| What is one price per asset? | A mid or a size-weighted price, and its logarithm | 5 |
| Is there a fixed mix of the two prices to trade? | A hedge ratio, and whether it is stable | 7, 13 |
| Does the mix return to a level? | A cointegration test statistic | 7 |
| How fast does it return? | A persistence and a half-life | 8, 10, 15 |
| What do its moves look like? | Tail size, and whether the variance changes | 11, 12 |
| Does one asset move first? | Whether one asset's past returns improve a prediction of the other's | 9 |
| Is there a rule that trades it, and what does it make after costs? | Entry and exit levels, and a backtest at the quotes | 14 to 17 |
| Do these answers hold on data not used to get them? | The same numbers on rows the fit never saw | 17, 18 |

**What I was thinking.** The brief contains a claim: "known to move together". I treated it as a hypothesis to test and not as a fact to build on. Two prices can move together for a year and still have no mix that returns to a level, and only the second property gives a pair trade. I also decided the order before opening the file: the data first, then the relationship, then a model, then a rule. A rule built on a relationship that was never tested has nothing under it.

**The files.** Before loading a file, read its first few rows with `nrows`, which costs nothing however large the file is.

```python
short_path = data.SAMPLE_DIR / "pair_quotes_10s.csv"
long_path = data.SAMPLE_DIR / "pair_quotes_5min.csv"

display(pd.read_csv(short_path, nrows=3))
display(pd.read_csv(long_path, nrows=3))
print("file sizes in bytes:", short_path.stat().st_size, "and", long_path.stat().st_size)
```

**How to read the output.**

- Both files have a `Time` column and, for each asset, a `_BID` and an `_ASK` price. This layout is called **wide**: one row per time, one group of columns per asset. The Prosperity file of lecture 01 is **long**: one row per time and product.
- Each asset also has `_BID_VOL` and `_ASK_VOL`, the sizes quoted at those prices.
- The two files serve different questions. Five days at 10 seconds (the short file) show how the quotes behave row to row: sections 3, 4, 5 and 9. Thirteen months at 5 minutes (the long file) show whether a relationship lasts: sections 6 to 8 and 10 to 18.

**Why two bar lengths.** A **bar** is one row of a regularly spaced price table, and its length is the time between rows. Whether a spread returns to a level over weeks cannot be seen in five days, and whether one asset moves a few seconds before the other cannot be seen in 5-minute bars, so choose the bar length from the question.

## 2. Load: only the columns you need, in chunks

**The problem.** The research needs one price per asset per row. The file has 8 quote columns, and a real one can be far larger than memory. Lecture 00b (section 10) gave the pattern: read a chunk, cut it down, keep the small piece, join the pieces.

`load_mids` does that for any file in this layout. It does no cleaning yet, because section 4 adds that once section 3 has shown what needs cleaning.

```python
def load_mids(file_path, assets=("OAK", "ELM"), chunksize=5000):
    quote_columns = []
    for asset in assets:
        quote_columns += [asset + "_BID", asset + "_ASK"]

    pieces = []
    reader = pd.read_csv(file_path, usecols=["Time"] + quote_columns, parse_dates=["Time"],
                         index_col="Time", chunksize=chunksize)
    for chunk in reader:
        chunk_mids = pd.DataFrame(index=chunk.index)
        for asset in assets:
            chunk_mids[asset] = (chunk[asset + "_BID"] + chunk[asset + "_ASK"]) / 2
        pieces.append(chunk_mids)            # 2 columns kept, the quotes are dropped
    return pd.concat(pieces)


raw_long_mids = load_mids(long_path)
whole_long = pd.read_csv(long_path, parse_dates=["Time"], index_col="Time")
whole_mids = pd.DataFrame({"OAK": (whole_long["OAK_BID"] + whole_long["OAK_ASK"]) / 2,
                           "ELM": (whole_long["ELM_BID"] + whole_long["ELM_ASK"]) / 2})
load_check = pd.DataFrame(
    {"rows": [len(raw_long_mids), len(whole_mids)], "columns": [raw_long_mids.shape[1], whole_long.shape[1]],
     "bytes": [int(raw_long_mids.memory_usage().sum()), int(whole_long.memory_usage().sum())]},
    index=["load_mids, in chunks of 5,000", "whole file"],
)
display(load_check)
print("mids from chunks equal mids from the whole file:", raw_long_mids.equals(whole_mids))
display(raw_long_mids.head(3))
```

**The code, line by line.**

- The first loop builds the list of columns to read: `OAK_BID`, `OAK_ASK`, `ELM_BID`, `ELM_ASK`. `usecols` then skips every other column in the file, including the sizes.
- `parse_dates=["Time"]` and `index_col="Time"` make the timestamp a datetime index, so every chunk is already labelled by time.
- `chunksize=chunksize` makes `pd.read_csv` return a reader. Each pass of the `for` loop gets the next 5,000 rows.
- Inside the loop, each chunk becomes a 2-column table of mids. Only that table is kept. The 4 quote columns of the chunk are released when the loop moves on.
- `pd.concat(pieces)` joins the pieces into one table at the end.

**How to read the output.**

- Both ways give 25,383 rows, and the check prints `True`, so the chunked result is identical to the all-at-once result.
- The chunked table has 2 columns where the file has 8, and takes 609,192 bytes against 1,827,576.
- A mid is computed from one row, so no row has to be carried from one chunk to the next. Changes and rolling statistics look at earlier rows, and this lecture computes them after the pieces are joined, when the whole 2-column table is in memory. If even the 2-column table were too large, each of those steps would need the carried row of lecture 00b, section 10.4.

**What I was thinking.** The file I first worked on was far larger than this sample. So I chose the columns and the chunk size before reading anything, and kept only what the next step needed. I put that choice in one loader function, so that every later step would start from the same table. A study that reads the file in three different ways in three different cells ends up comparing results from three different datasets.

**Common mistakes.** The first is reading the whole file just to look at it and then running out of memory, when `nrows` is the way to look. The second is checking the chunked loader on the big file only. Check it on a file small enough to load whole, as here, and then trust it on the big one.

## 3. Check the file before computing anything

**The problem.** A statistic computed on a file assumes things about it: no missing values, rows in time order, even spacing, quotes that could exist. Each assumption is one line to check. The checks use the 10-second file, loaded whole as `quotes` in "Start here", because they need every column and the file is small. On a file that does not fit in memory, each check becomes a running count per chunk (lecture 00b, section 10.3).

### 3.1 Missing values, duplicates, order

```python
basic_checks = pd.DataFrame(
    {"answer": [len(quotes), int(quotes.isna().sum().sum()), int(quotes.index.duplicated().sum()),
                bool(quotes.index.is_monotonic_increasing)]},
    index=["rows", "missing values", "duplicate timestamps", "sorted by time"],
)
display(basic_checks)
```

**How to read the output.** The file has 9,010 rows with no missing values, no timestamp appears twice, and the rows are in time order. `is_monotonic_increasing` is `True` when each timestamp is at or after the one before it.

**What to look for.** Any non-zero count here changes the plan. Missing values mean deciding between dropping and filling (lecture 00b, section 3). Duplicate timestamps mean two rows claim the same moment, and you need to know which one is right. Rows out of order mean every `diff` and `shift` is wrong until you sort.

**What I was thinking.** No missing values was the first good news, because it removed a whole set of decisions: nothing to drop and nothing to fill. Duplicates and ordering came next because every later step uses `diff` and `shift`, and both silently give wrong numbers on rows that are repeated or out of order.

### 3.2 Spacing: find the trading calendar

**A first check.** The file is described as one row every 10 seconds. Count how many rows a 10-second grid would have between the first timestamp and the last, and compare with the number of rows in the file.

```python
full_grid_rows = int((quotes.index[-1] - quotes.index[0]).total_seconds() / 10) + 1
print("rows in the file:", len(quotes), "| rows on a 10-second grid from the first timestamp to the last:", full_grid_rows,
      "| share present:", round(len(quotes) / full_grid_rows, 3))
```

**How to read the output.** The file has 9,010 rows. A full 10-second grid over the same span would have 36,721. Only 0.245 of the grid is present.

**What I was thinking.** My first reading was that three quarters of the data was missing, and I made a note to look into it. A share cannot say where the missing rows are, which matters because rows missing at random through the day are a data fault, while rows missing in the same blocks every day are something else. So the next step was to list the holes.

**The idea.** Subtract each timestamp from the next. If the file were evenly spaced, every difference would be 10 seconds. Count how many times each difference occurs.

```python
gap_seconds = quotes.index.to_series().diff().dt.total_seconds()

gap_counts = gap_seconds.value_counts().sort_index().to_frame("number of steps")
gap_counts["hours"] = gap_counts.index / 3600
display(gap_counts.rename_axis("step in seconds"))

session_id = (gap_seconds > 10).cumsum()        # goes up by 1 at every step longer than one bar
calendar = quotes.index.to_series().groupby(session_id).agg(["first", "last", "count"])
display(calendar.rename_axis("session"))
```

**The code, line by line.**

- `quotes.index.to_series().diff()` is the time between each row and the one before it. `.dt.total_seconds()` turns that into a number.
- `value_counts()` counts how often each step length occurs.
- `gap_seconds > 10` is `True` on the first row after a hole. `.cumsum()` adds those up, so every row gets the number of holes before it. Rows between two holes share a number, and that number is a session label.
- `groupby(session_id).agg(["first", "last", "count"])` gives the first timestamp, the last timestamp and the row count of each session.

**How to read the output.**

- 9,000 steps are 10 seconds. 5 steps are 3,600 seconds (1 hour) and 4 steps are 64,800 seconds (18 hours). There are no other step lengths.
- The second table shows where they are. Every day has a session from 09:30:00 to 11:30:00 (721 rows) and one from 12:30:00 to 15:30:00 (1,081 rows). The 1-hour holes are the midday break on each of 5 days. The 18-hour holes are the 4 nights between them.
- So nothing is missing, because the holes are the hours when this market is closed, and they are the same every day.

**What to look for.** A regular pattern of holes is a trading calendar. An irregular hole, or a step that is not a multiple of the bar length, is a data problem to investigate. The count of rows per session is the fastest check: every morning session has 721 rows and every afternoon session has 1,081.

**What I was thinking.** The holes were the same every day: one hour at midday and 18 hours overnight. That is the structure of this market, with a midday break and an overnight close, and not a fault in the file. The 0.245 was the share of the week this market is open. The finding still mattered for everything after it, because a row that follows a closed night is not 10 seconds after the row before it, and a test that assumes equal spacing would treat it as if it were. From here on I carried a session label on every row.

**Common mistake.** Stopping at the first check and reporting most of the file as missing. Lecture 09b shows the size of that mistake.

### 3.3 Are the quotes possible?

A quote with the ask at or below the bid cannot be traded as shown. The ask equal to the bid is called a **locked** quote. The ask below the bid is called a **crossed** quote. Both usually mean the data feed was stale or the market was not trading normally.

```python
quote_rows = []
for asset in ("OAK", "ELM"):
    width = quotes[asset + "_ASK"] - quotes[asset + "_BID"]
    quote_rows.append({
        "asset": asset,
        "crossed rows": int((width < 0).sum()),
        "locked rows": int((width == 0).sum()),
        "lowest price": quotes[asset + "_BID"].min(),
        "smallest size": int(quotes[[asset + "_BID_VOL", asset + "_ASK_VOL"]].min().min()),
        "median width": round(width.median(), 2),
        "widest quote": round(width.max(), 2),
    })
display(pd.DataFrame(quote_rows).set_index("asset"))

locked = (quotes["OAK_ASK"] <= quotes["OAK_BID"]) | (quotes["ELM_ASK"] <= quotes["ELM_BID"])
print("rows with a locked quote in either asset:", int(locked.sum()),
      "| from", quotes.index[locked].min(), "to", quotes.index[locked].max())
display(quotes[locked].head(3))
```

**How to read the output.**

- No crossed quotes, no price at or below 0, and no size below 1.
- OAK has 174 locked rows and ELM has 170. They are one stretch: 174 rows from 12:30:00 to 12:58:50 on 2023-11-15, the first 29 minutes of an afternoon session.
- The three rows shown explain it. OAK is bid and offered at the same price, 2528.3, and ELM is quoted 2577.5 at 2591.0, which is 13.5 wide against a median width of 0.25. These are not quotes anyone could trade on, because the market had not properly reopened.
- Outside that stretch the median width is 0.2 for OAK and 0.25 for ELM. Keep these two numbers. Any predicted move smaller than them cannot be traded by crossing the spread.

**What to look for.** Locked or crossed rows, a width many times the median, sizes of 0, prices that are 0 or negative. Each is a row where the mid is not a price.

**What I was thinking.** I checked the things a quote must satisfy to exist: the ask above the bid, positive prices, sizes that are whole positive numbers. All the impossible rows sat in one stretch of 29 minutes. One event is easier to handle than bad rows scattered through the file, because the whole stretch is dropped and nothing has to be decided row by row.

```python
oak_mid_raw = (quotes["OAK_BID"] + quotes["OAK_ASK"]) / 2

figure, (time_axis, row_axis) = plt.subplots(1, 2, figsize=(12, 3.4))
time_axis.plot(oak_mid_raw.index, oak_mid_raw.to_numpy(), linewidth=0.8)
time_axis.set_title("OAK mid against clock time")
time_axis.set_xlabel("time")
time_axis.set_ylabel("price")
time_axis.tick_params(axis="x", labelrotation=30)

row_axis.plot(oak_mid_raw.to_numpy(), linewidth=0.8)
for boundary in np.flatnonzero((gap_seconds > 10).to_numpy()):
    row_axis.axvline(boundary, color="grey", linewidth=0.6, linestyle="--")
row_axis.set_title("OAK mid against row number (dashed: a session starts)")
row_axis.set_xlabel("row number")
row_axis.set_ylabel("price")
plt.tight_layout()
plt.show()
```

**How to read the chart.**

- Left: plotted against clock time, the line runs straight across every night. Those straight segments are not prices. They join the last quote of one day to the first quote of the next, and they take up most of the width of the chart.
- Right: plotted against row number, every point is a real quote and the dashed lines mark where a session starts. The size of the jump at each dashed line is the move that happened while the market was closed.

- Right, between about row 3,600 and row 4,300: the line is flat for a whole session. Every check so far passed those rows. They have timestamps, no missing values, and an ask above the bid.

**The lesson for every later chart.** For a market with closed hours, plot against row number, or one session at a time, unless the chart covers so many days that the holes are too narrow to see. Also plot before trusting the checks, because a check finds the problem you thought of and a chart shows the ones you did not.

### 3.4 Are the quotes moving?

A quote that never changes is a **frozen** (or stale) quote: the row exists and the market behind it is not trading. The measure is the share of rows in a session where neither mid moved since the row before. The two small functions below are used again in section 4.

```python
def session_labels(index, bar_seconds):
    step_seconds = index.to_series().diff().dt.total_seconds()
    return (step_seconds > bar_seconds).cumsum()      # goes up by 1 at every step longer than one bar


def frozen_share(mids, bar_seconds):
    unchanged = (mids.diff() == 0).all(axis=1)        # True when neither mid moved since the previous row
    return unchanged.groupby(session_labels(mids.index, bar_seconds)).mean()


raw_short_mids = pd.DataFrame({"OAK": (quotes["OAK_BID"] + quotes["OAK_ASK"]) / 2,
                               "ELM": (quotes["ELM_BID"] + quotes["ELM_ASK"]) / 2})
display(pd.DataFrame({"session starts": calendar["first"],
                      "share of rows with no change": frozen_share(raw_short_mids, bar_seconds=10).round(3)}))

long_frozen = frozen_share(raw_long_mids, bar_seconds=300)
share_groups = pd.cut(long_frozen, [-0.01, 0.1, 0.5, 0.9, 1.0], labels=["up to 0.1", "0.1 to 0.5", "0.5 to 0.9", "above 0.9"])
display(share_groups.value_counts().sort_index().to_frame("sessions in the 5-minute file").rename_axis("share of rows with no change"))

unchanged_long = (raw_long_mids.diff() == 0).all(axis=1)
day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
display(unchanged_long.groupby(raw_long_mids.index.day_name()).mean().reindex(day_order).round(3)
        .to_frame("share of rows with no change").rename_axis("day of the week"))
```

**How to read the output.**

- **10-second file.** In nine sessions between 1% and 12% of rows show no change. In session 4, the morning of 2023-11-15, the share is 0.942. The quotes sat still for two hours. Session 5, the afternoon of the same day, is the one that opens with 29 minutes of locked quotes. The market was not trading that morning and reopened badly at 12:30.
- **5-minute file, by session.** The sessions fall into two groups with almost nothing between them: 548 sessions with at most 10% of rows unchanged, and 267 sessions with more than half unchanged. Only 4 sessions are in between. Two clearly separated groups mean a cut-off anywhere from 0.2 to 0.5 gives nearly the same answer.
- **5-minute file, by day.** On Saturdays and Sundays 93% and 95% of rows show no change. On the other five days it is 5% to 7%. The file has rows for every day of the week, with the same session times, and at weekends nothing is trading. The remaining frozen sessions are weekdays on which the market was shut.

**What this changes.** A third of the 5-minute file is rows in which no price moved. Left in, they would add thousands of zero returns to every statistic. They would also hide the weekend: the move from Friday's close to Monday's open would look like one ordinary 5-minute step after two days of calm.

**What to look for.** Count rows per day of the week and per session, and count how many of them change. A market that is said to trade five days a week and has rows for seven is telling you something about how the file was built.

**What I was thinking.** My rule here was a calendar rule: keep Monday to Friday. The weekend rows repeat the last quote before the close and say nothing about how the two prices move.

**Looking back.** A calendar rule removes the weekends and leaves in the weekdays on which the market was shut, and those rows are just as frozen. The rule in this section tests the symptom, a session in which no price moved, so it removes both without a list of holidays. It is also the reason the frozen morning of 2023-11-15 was found at all: no calendar marks that day.

**Common mistake.** The mistake is trusting the timestamps. Section 3.2 concluded "nothing is missing" from the spacing of the rows, and that was true, but it did not show that every row was a live quote.

### 3.5 Are any single moves too large to be real?

**The problem.** A wrong price in one row shows up as a very large change into that row and a very large change out of it. The standard screen is a **z-score** of the row-to-row change: the change minus the average change, divided by the standard deviation of the changes. A z-score of 6 is a change 6 standard deviations from the average.

The cell counts the changes beyond 2, 4 and 6 standard deviations, first over every pair of neighbouring rows and then inside sessions only. The locked stretch and the frozen morning are left out, because sections 3.3 and 3.4 already dealt with them.

```python
def large_move_counts(changes):
    zscore = (changes - changes.mean()) / changes.std()
    return {"rows": int(changes.notna().sum()), "beyond 2": int((zscore.abs() > 2).sum()),
            "beyond 4": int((zscore.abs() > 4).sum()), "beyond 6": int((zscore.abs() > 6).sum())}


live_rows = ~locked & ~session_id.isin([4])                    # leave out the locked stretch and the frozen morning
live_mids = raw_short_mids[live_rows]
live_session = session_labels(live_mids.index, bar_seconds=10)
move_table = pd.DataFrame({
    "OAK, every row-to-row change": large_move_counts(live_mids["OAK"].diff()),
    "OAK, changes inside a session": large_move_counts(live_mids["OAK"].groupby(live_session).diff()),
    "ELM, every row-to-row change": large_move_counts(live_mids["ELM"].diff()),
    "ELM, changes inside a session": large_move_counts(live_mids["ELM"].groupby(live_session).diff()),
}).T
move_table["share beyond 2"] = (move_table["beyond 2"] / move_table["rows"]).round(3)
display(move_table)

all_changes = live_mids["OAK"].diff()
all_zscore = (all_changes - all_changes.mean()) / all_changes.std()
biggest = all_zscore.abs().sort_values(ascending=False).head(8)
display(pd.DataFrame({"OAK change": all_changes.loc[biggest.index], "z-score": all_zscore.loc[biggest.index].round(1),
                      "seconds since last row": live_mids.index.to_series().diff().dt.total_seconds().loc[biggest.index]}))
```

**How to read the output.**

- **Inside a session.** 442 of OAK's 8,106 changes are beyond 2 standard deviations. That is 5.5% of them, and for ELM it is 6.4%. Beyond 6 there are 4 for each asset.
- **Over every pair of neighbouring rows.** The counts are different: 92 beyond 2 for OAK, and 2 beyond 6.
- **The second table** lists the 8 largest changes in OAK over all rows. The two largest, a fall of 50.90 and a rise of 19.70, have z-scores of 65.3 and 25.3. Both come 64,800 seconds after the row before them. They are the moves over two closed nights.

**What I was thinking.** My first screen flagged every change beyond 2 standard deviations and returned hundreds of rows. Hundreds of errors in a file with no missing values and no crossed quotes was not believable. A threshold of 2 flags about 5% of the rows of any well-behaved series, because that is how many lie beyond 2 standard deviations. The screen was finding ordinary busy moments. I raised the threshold to 6, which left a handful of rows, and looked at each one.

**Looking back.** The two rows this screen is most sure about are not errors. They are overnight moves, measured as if they had happened in 10 seconds. They also distort the screen for every other row: with them included the standard deviation is larger, so only 92 changes are beyond 2 where 442 are when the changes are taken inside sessions. Compute changes inside sessions first, then screen. The 4 that remain beyond 6 inside sessions are moves of about 3 to 5 price units. A move that size inside a session is large and possible, and the screen alone cannot say which it is.

**Nearest related concept.** Section 3.3 tested each row on its own: is this quote possible? A z-score screen tests a row against its neighbours: is this change typical? Both look for bad rows. The difference is that the first has a right answer for every row, and the second depends on a threshold and on which changes went into the standard deviation.

## 4. Clean: sessions, locked quotes, frozen sessions, a regular grid

**The problem.** Section 3 found three things to handle: the closed hours, the locked stretch and the frozen sessions. Cleaning means deciding what to do about each, doing it in one place, and counting what changed.

**The decisions.**

| Finding | Decision | Reason |
|---|---|---|
| Closed hours | Keep the rows as they are and label each row with its session | Nothing is missing. Later steps need to know where a session starts so they do not compare the last row of one with the first row of the next as if they were 10 seconds apart. |
| 174 locked rows | Drop them | The mid in those rows is not a price anyone could trade at. |
| Frozen sessions | Drop every session in which more than half the rows show no change | Nothing traded, so the rows carry no information about how the two prices move. The cut-off of 0.5 sits in the empty range between the two groups of section 3.4. |
| Rows missing inside a session | Check for them. Fill forward inside a session only, and only if there are any. | A quote stays valid until it changes, so the last quote is the right fill. The last quote before a close says nothing about the first quote after the open. |

**What I was thinking.**

- **Closed hours.** I removed nothing and added nothing for them. Each session is treated as its own stretch of time. A fuller model would treat the news that arrives while the market is closed as one random jump between sessions. I left that for later and wrote it down as a limitation (section 19).
- **Filling.** Where a row was missing inside a session I carried the last price forward and set the sizes to 0. A carried price is still the last known price. A carried size would claim that someone was offering to trade at a moment when the file shows nothing, and a backtest that fills against it would be trading against liquidity that was never displayed.
- **Filling only inside a session** also keeps the cleaning free of look-ahead: every filled value comes from an earlier row of the same session.

```python
without_locked = quotes[~locked]
without_locked_mids = pd.DataFrame({"OAK": (without_locked["OAK_BID"] + without_locked["OAK_ASK"]) / 2,
                                    "ELM": (without_locked["ELM_BID"] + without_locked["ELM_ASK"]) / 2})
short_frozen = frozen_share(without_locked_mids, bar_seconds=10)
in_frozen_session = session_labels(without_locked.index, bar_seconds=10).isin(short_frozen[short_frozen > 0.5].index)

clean_quotes = without_locked[~in_frozen_session]
clean_session = session_labels(clean_quotes.index, bar_seconds=10)

session_table = clean_quotes.index.to_series().groupby(clean_session).agg(["first", "last", "count"])
session_seconds = (session_table["last"] - session_table["first"]).dt.total_seconds()
session_table["expected rows"] = (session_seconds / 10 + 1).astype(int)
session_table["missing inside"] = session_table["expected rows"] - session_table["count"]
display(session_table.rename_axis("session"))
print("rows before:", len(quotes), "| locked rows dropped:", int(locked.sum()),
      "| rows in frozen sessions dropped:", int(in_frozen_session.sum()), "| rows after:", len(clean_quotes))
```

**The code, line by line.**

- `quotes[~locked]` keeps the rows where `locked` is `False`. The `~` flips a boolean mask (lecture 00b, section 2.3).
- `frozen_share` gives the share of unchanged rows per session. `short_frozen[short_frozen > 0.5].index` is the list of session labels above the cut-off, and `.isin(...)` marks every row that belongs to one of them.
- The session label is rebuilt on the cleaned table, because dropping rows changes where the long steps are.
- A session that runs from `first` to `last` with one row every 10 seconds should have $(\text{last} - \text{first}) / 10 + 1$ rows. "missing inside" is that number minus the rows actually there.

**How to read the output.**

- 9 sessions are left out of 10. The morning of 2023-11-15 is gone. The afternoon of that day now starts at 12:59:00 and has 907 rows where the other afternoons have 1,081. The 174 locked rows were all at its start.
- "missing inside" is 0 for every session. Inside its sessions this file is already a regular 10-second grid, so there is nothing to fill.
- 9,010 rows before, 174 locked rows and 721 rows of a frozen session dropped, 8,115 after. Write these numbers down in any research note. A reader needs to know how much data the cleaning removed, and why.

**If rows had been missing inside a session.** The fix is to build the full 10-second index for each session, `reindex` to it, and fill forward within the session: `clean_quotes.groupby(clean_session).ffill()`. The `groupby` is the part that matters. A plain `.ffill()` would carry Friday's last quote into Monday's first row.

**Common mistakes.** The usual ones are dropping rows without counting them, filling forward across a close, and cleaning in several cells scattered through a notebook, so that some later cells use the cleaned table and others the raw one.

### 4.1 The same cleaning as one function

The steps above are now put in one function, so that every later section gets its mids from the same place. It is `load_mids` from section 2 with two additions.

```python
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


step_by_step_mids = pd.DataFrame({"OAK": (clean_quotes["OAK_BID"] + clean_quotes["OAK_ASK"]) / 2,
                                  "ELM": (clean_quotes["ELM_BID"] + clean_quotes["ELM_ASK"]) / 2})
print("the function gives the same 10-second mids as the steps above:",
      load_clean_mids(short_path, bar_seconds=10).equals(step_by_step_mids))

long_mids = load_clean_mids(long_path, bar_seconds=300)
cleaning_table = pd.DataFrame(
    {"rows": [len(raw_long_mids), len(long_mids)],
     "days with rows": [raw_long_mids.index.normalize().nunique(), long_mids.index.normalize().nunique()],
     "sessions": [session_labels(raw_long_mids.index, 300).nunique(), session_labels(long_mids.index, 300).nunique()]},
    index=["5-minute file as given", "5-minute file cleaned"],
)
display(cleaning_table)
```

**The code, line by line.**

- **Addition 1** is a test on one row at a time: the ask must be above the bid for every asset. A row-wise test needs nothing from other rows, so it runs inside the chunk loop, and the impossible rows never reach the list of pieces.
- **Addition 2** needs whole sessions, and a session can straddle two chunks. So it runs after `pd.concat`, on the 2-column table of mids. This is the general rule for chunked cleaning: row-wise steps go inside the loop, and steps that need neighbouring rows go after the join or use a carried row (lecture 00b, section 10.4).

**How to read the output.**

- The check prints `True`: the function reproduces the step-by-step cleaning of the 10-second file exactly.
- The 5-minute file goes from 25,383 rows to 17,070. It had rows on 410 days and has trading on 280. Of its 819 sessions, 552 remain.
- `long_mids` is the table every section from 6 onwards starts from.

**Looking back.** My cleaning also had a step that dropped the first and last two minutes of every session, where quotes are least settled. The next table was then built from the frame before that step, so the trim never took effect and no result changed. Nothing warned me. The habit that catches this is the one in this section: after every cleaning step, print the rows before and the rows after. A step that removes nothing when it should remove something is then visible on the next line.

### 4.2 One more step I took: winsorising

**The problem.** After the z-score screen I still wanted protection against a single bad price. There were two options. Dropping a row leaves a hole in a regular grid. **Winsorising** keeps the row and replaces any value beyond a chosen percentile with the value at that percentile. I winsorised each day's mids at the 0.1% and 99.9% levels of that day.

**Nearest related concept.** **Trimming** deletes the values beyond a percentile. Winsorising and trimming both limit the influence of extreme values. The difference is that winsorising keeps the number of rows and their timestamps unchanged, which matters for a time series on a grid.

```python
def winsorise_by_day(mids, lower=0.001, upper=0.999):
    day = mids.index.normalize()
    low = mids.groupby(day).transform(lambda column: column.quantile(lower))      # each day's 0.1% level
    high = mids.groupby(day).transform(lambda column: column.quantile(upper))     # each day's 99.9% level
    return mids.clip(lower=low, upper=high)


winsorised = winsorise_by_day(step_by_step_mids)
changed = winsorised != step_by_step_mids
winsor_table = pd.DataFrame({
    "rows changed": changed.sum(),
    "share of rows changed": changed.mean().round(4),
    "largest change in price units": (winsorised - step_by_step_mids).abs().max().round(2),
})
display(winsor_table)
changed_rows = step_by_step_mids["OAK"][changed["OAK"]]
day_extremes = step_by_step_mids["OAK"].groupby(step_by_step_mids.index.normalize()).agg(["min", "max"])
at_extreme = changed_rows.groupby(changed_rows.index.normalize()).agg(["min", "max", "count"])
display(pd.concat({"the day's range": day_extremes, "rows the rule changed": at_extreme}, axis=1))
```

**The code, line by line.**

- `mids.index.normalize()` is the date of each row with the time set to midnight, so it works as a label for the day.
- `groupby(day).transform(...)` computes one number per day, here a percentile, and writes it on every row of that day. The result has the same shape as `mids`.
- `mids.clip(lower=low, upper=high)` replaces anything below `low` with `low` and anything above `high` with `high`.

**How to read the output.**

- The rule changed 18 rows of OAK and 15 of ELM, about 0.2% of the rows. The largest change was 0.82 price units for OAK and 1.35 for ELM.
- The second table compares each day's lowest and highest OAK mid with the lowest and highest of the rows the rule changed. They are the same on every day, so the rows the rule changed are each day's low and each day's high.

**Looking back.** A percentile rule changes the same share of rows every day, whether or not anything is wrong with them. Here it moved the day's high and low, which are real prices that could have been traded. A rule for bad prices should fire on evidence of a bad price: an impossible quote (section 3.3), a quote many times wider than usual, or a move that is fully reversed in the next row. The effect on this data is small, at most 1.35 price units on days whose range is 20 to 31, so no later result depends on it. This lecture carries on without the step.

## 5. One price per asset, and a first look

**The problem.** Every tool in this library takes a price Series, and `systematic.orderbook` builds one from an order book table with the columns `bid_price_1`, `bid_volume_1`, `ask_price_1`, `ask_volume_1`. This file uses other names. The only code a new data source needs is a function that renames its columns.

```python
def to_book(quote_table, asset):
    renamed = quote_table.rename(columns={
        asset + "_BID": "bid_price_1", asset + "_BID_VOL": "bid_volume_1",
        asset + "_ASK": "ask_price_1", asset + "_ASK_VOL": "ask_volume_1",
    })
    return renamed[["bid_price_1", "bid_volume_1", "ask_price_1", "ask_volume_1"]].astype(float)


oak_book = to_book(clean_quotes, "OAK")
elm_book = to_book(clean_quotes, "ELM")
week_mids = pd.DataFrame({"OAK": orderbook.mid_price(oak_book), "ELM": orderbook.mid_price(elm_book)})
week_micro = pd.DataFrame({"OAK": orderbook.microprice(oak_book), "ELM": orderbook.microprice(elm_book)})

first_look = oak_book.head(3).copy()
first_look["mid"] = week_mids["OAK"].head(3)
first_look["microprice"] = week_micro["OAK"].head(3).round(3)
display(first_look)
display((week_micro - week_mids).abs().describe().loc[["mean", "50%", "max"]].round(3))
```

**How to read the output.**

- First row of OAK: bid 2530.7 for 5, ask 2530.9 for 1. The mid is $(2530.7 + 2530.9) / 2 = 2530.8$.
- The **microprice** weights each price by the size on the other side (lecture 01, section 4): $(2530.7 \times 1 + 2530.9 \times 5) / 6 = 2530.867$. There are 5 wanting to buy and 1 wanting to sell, so it sits nearer the ask.
- The second table is the distance between microprice and mid. It averages 0.030 for OAK and 0.055 for ELM, and never exceeds 0.36. That is well inside one quote width, so the two prices tell the same story at the scale of this study.

**What I was thinking.** For the first pass I used the mid, the simplest price. For the model and the backtest I wanted the price nearest to where the next trade would happen, so there I used the size-weighted price. It is the microprice of lecture 01, and it is also called the **weighted average price** (WAP). Section 5.1 builds it for the long file.

Next, the returns. A **log return** is the change in the logarithm of the price from one row to the next, which for small moves is the fractional change. The first row of each session has no previous row in the same session, so the difference is taken inside each session.

```python
week_returns = np.log(week_mids).groupby(clean_session).diff()     # the first row of each session is NaN
across_breaks = np.log(week_mids).diff()                            # treats a night as one 10-second step

return_table = pd.DataFrame({
    "NaN rows": [int(week_returns["OAK"].isna().sum()), int(across_breaks["OAK"].isna().sum())],
    "OAK std": [week_returns["OAK"].std(), across_breaks["OAK"].std()],
    "ELM std": [week_returns["ELM"].std(), across_breaks["ELM"].std()],
    "correlation": [week_returns["OAK"].corr(week_returns["ELM"]), across_breaks["OAK"].corr(across_breaks["ELM"])],
}, index=["inside sessions", "across the breaks"])
display(return_table.round(6))

figure, axis = plt.subplots(figsize=(11, 3.2))
axis.plot(week_mids["OAK"].to_numpy(), label="OAK mid", linewidth=0.8)
axis.plot(week_mids["ELM"].to_numpy(), label="ELM mid", linewidth=0.8)
for boundary in np.flatnonzero((clean_session.diff() > 0).to_numpy()):
    axis.axvline(boundary, color="grey", linewidth=0.5, linestyle="--")
axis.set_title("Five days of mids, 10-second rows (dashed: a session starts)")
axis.set_xlabel("row number")
axis.set_ylabel("price")
axis.legend()
plt.show()
```

**How to read the output.**

- "inside sessions" has 9 NaN rows, one at the start of each of the 9 sessions. "across the breaks" has 1.
- The 8 extra returns in the second row are moves over a closed hour or a closed night, each counted as one 10-second move. They raise the standard deviation of a 10-second return from 0.000195 to 0.000312 for OAK. Eight rows out of 8,115 change the measured volatility by 60%.
- The correlation of 10-second returns between the two assets is 0.92 inside sessions. In the chart the two lines move together row by row and across every break.

**What to look for.** Two prices that move together on a chart are the reason to look further, and nothing more. Lecture 02b (section 1) showed that unrelated random walks can look like this. The question is whether a fixed mix of the two stays near a level, and five days is too short to answer it.

**Common mistake.** The mistake is reporting a 10-second volatility that includes overnight moves, because it will be far too high, and every band or z-score built on it will be too wide.

### 5.1 The long file: WAP, log prices and a first look

**The problem.** The questions about the relationship need the 13 months of the 5-minute file. This section builds the prices the rest of the lecture uses and looks at them before any test.

**Two definitions.**

- The **WAP** of an asset is $(\text{bid} \times \text{ask size} + \text{ask} \times \text{bid size}) / (\text{bid size} + \text{ask size})$, the microprice of lecture 01. `orderbook.microprice` computes it once `to_book` has renamed the columns.
- The **log price** is the natural logarithm of the price. A change of 0.01 in a log price is a move of about 1%, at any price level.

**Nearest related concept.** A **percentage return** also measures a move relative to the price. The log change and the percentage return are almost equal for small moves. The difference is that log changes add up exactly over time, and the difference of two log prices is the log of their ratio, so a spread of log prices has no units.

**Why log prices for a pair.** A hedge ratio fitted on log prices relates percentage moves: a ratio of 0.8 says a 1% move in OAK goes with a 0.8% move in ELM. That statement stays true if either price doubles. A hedge ratio fitted on prices is in units and changes when the price levels change.

```python
long_quotes = whole_long.loc[long_mids.index]                  # the cleaned rows, with every quote column

long_wap = pd.DataFrame({"ELM": orderbook.microprice(to_book(long_quotes, "ELM")),
                         "OAK": orderbook.microprice(to_book(long_quotes, "OAK"))})
log_wap = np.log(long_wap)
long_session = session_labels(long_quotes.index, bar_seconds=300)

price_look = pd.DataFrame({"OAK mid": long_mids["OAK"], "OAK WAP": long_wap["OAK"], "log of OAK WAP": log_wap["OAK"],
                           "ELM mid": long_mids["ELM"], "ELM WAP": long_wap["ELM"], "log of ELM WAP": log_wap["ELM"]})
display(price_look.head(3).round(4))
print("rows:", len(log_wap), "| average distance between WAP and mid:", (long_wap - long_mids[["ELM", "OAK"]]).abs().mean().round(3).to_dict())

figure, (line_axis, scatter_axis) = plt.subplots(1, 2, figsize=(12, 3.6))
line_axis.plot(log_wap["OAK"].to_numpy(), label="OAK", linewidth=0.7)
line_axis.plot(log_wap["ELM"].to_numpy(), label="ELM", linewidth=0.7)
line_axis.set_title("Log prices, 5-minute rows, 280 trading days")
line_axis.set_xlabel("row number")
line_axis.set_ylabel("log price")
line_axis.legend()

line_slope, line_intercept = np.polyfit(log_wap["OAK"], log_wap["ELM"], 1)
oak_range = np.array([log_wap["OAK"].min(), log_wap["OAK"].max()])
scatter_axis.scatter(log_wap["OAK"], log_wap["ELM"], s=1, alpha=0.2)
scatter_axis.plot(oak_range, line_intercept + line_slope * oak_range, color="black", label="fitted line")
scatter_axis.set_title("Log ELM against log OAK")
scatter_axis.set_xlabel("log OAK price")
scatter_axis.set_ylabel("log ELM price")
scatter_axis.legend()
plt.tight_layout()
plt.show()
print("slope of the fitted line:", round(line_slope, 4), "| correlation of the two log prices:", round(log_wap["OAK"].corr(log_wap["ELM"]), 3))
```

**The code, line by line.**

- `whole_long.loc[long_mids.index]` takes every quote column of the 5-minute file at exactly the rows that survived the cleaning of section 4.1. The cleaning rule stays in one place, `load_clean_mids`, and this line reuses its result.
- The two `orderbook.microprice` calls give the WAP of each asset, and `np.log` takes the logarithm of every value.
- `session_labels` gives each 5-minute row its session, for the steps that must not cross a break.
- `np.polyfit(x, y, 1)` fits a straight line and returns its slope and intercept.

**How to read the output.**

- First row of OAK: the mid is 2658.60 and the WAP is 2658.6037, because 14 are bid and 13 are offered. Its logarithm is 7.8856. On average the WAP is 0.031 from the mid for OAK and 0.060 for ELM, a fraction of one quote width.
- Left chart: the two log prices fall and rise together over 13 months, and they cross. ELM is the higher one at some times and the lower one at others.
- Right chart: each dot is one row. The dots lie along a line with slope 0.84, and the correlation of the two log prices is 0.977.

**What I was thinking.** I drew two charts before any test, each for a reason. The lines were to confirm that the two prices do move together, as the brief said. The scatter was to confirm that the relationship is close to a straight line, because a hedge ratio from a regression assumes one. Both looked right, so I went on to build a spread.

**Looking back.** The scatter is not one band of dots. It is several thin parallel streaks, most clearly at the low prices on the left, where the dots sit well below the fitted line. Each streak is a period in which the dots followed a line with its own intercept. The chart already shows that the line moved during the sample, which is the question of section 13.

---

**Part 2 of 4: the diagnosis (sections 6 to 13).** Is there a spread that returns to a level, and how does it behave?

## 6. The spread analyzer: one object, one test per method

**The problem.** The diagnosis needs about ten tests on the same spread. Each one needs the same inputs (the two prices, the hedge ratio, the spread) and should report in the same shape. Repeating that setup in ten cells is how a notebook ends up with one cell using an old hedge ratio.

**The tool: a class.** A **class** is a definition that groups data with the functions that use it. An **object** is one thing built from that definition. A function defined inside a class is called a **method**. Four pieces of syntax are new:

| Syntax | Meaning |
|---|---|
| `class SpreadAnalyzer:` | Starts the definition. |
| `def __init__(self, ...)` | The method Python runs once, when the object is built. It prepares the data. |
| `self` | The object itself. `self.spread = ...` stores a value on the object, and any other method can read it as `self.spread`. |
| `analyzer.test_hurst()` | Calls the method `test_hurst` on the object `analyzer`. Python passes the object in as `self`. |

**Nearest related concept.** The rest of this library uses plain functions that take Series and return dicts. A method is the same as a function, with one difference: it reads its inputs from the object it belongs to, so the caller does not pass them each time. That is useful here because ten tests share one set of inputs. It would be worse for the library, where each function should work on any Series you hand it.

The class below has three parts: building the data once, small helpers, and one method per test. Every test method returns a one-row table with the same three columns, so the results stack into one table.

```python
class SpreadAnalyzer:
    # Mids, hedge ratio and spread of two assets from a quote file, with one method per test.

    def __init__(self, file_path, asset_a, asset_b, bar_minutes, hedge_ratio=None, chunksize=5000):
        self.asset_a = asset_a
        self.asset_b = asset_b
        self.bar_minutes = bar_minutes
        self.mids = load_clean_mids(file_path, bar_seconds=bar_minutes * 60, assets=(asset_a, asset_b), chunksize=chunksize)
        if hedge_ratio is None:                                # no hedge ratio given: fit one by regression
            hedge_ratio = signals.ols_hedge_ratio(self.mids[asset_a], self.mids[asset_b])
        self.hedge_ratio = hedge_ratio
        self.spread = signals.make_spread(self.mids[asset_a], self.mids[asset_b], hedge_ratio)

    def one_row(self, test, value, p_value, conclusion):
        return pd.DataFrame({"value": [value], "p_value": [p_value], "conclusion": [conclusion]}, index=[test])

    def residuals(self):
        # The part of each bar's spread that the spread one bar earlier did not predict.
        fit = ou.fit_ou(self.spread)
        predicted = fit["mean"] + fit["persistence"] * (self.spread.shift(1) - fit["mean"])
        step = self.spread.index.to_series().diff()
        same_session = step <= pd.Timedelta(minutes=self.bar_minutes)
        return (self.spread - predicted)[same_session]

    def test_cointegration(self):
        result = stats_tests.engle_granger_test(self.mids[self.asset_a], self.mids[self.asset_b])
        conclusion = "cointegrated at 5%" if result["rejects_null"] else "no evidence of cointegration"
        return self.one_row("Engle-Granger", result["stat"], result["p_value"], conclusion)

    def test_unit_root(self):
        result = stats_tests.adf_test(self.spread)
        conclusion = "rejects a random walk" if result["rejects_null"] else "cannot reject a random walk"
        return self.one_row("ADF on the spread", result["stat"], result["p_value"], conclusion)

    def test_fixed_level(self):
        result = stats_tests.kpss_test(self.spread)
        conclusion = "rejects a fixed level" if result["rejects_null"] else "consistent with a fixed level"
        return self.one_row("KPSS", result["stat"], result["p_value"], conclusion)

    def test_persistence(self):
        persistence = ou.fit_ou(self.spread)["persistence"]
        return self.one_row("AR(1) persistence", persistence, np.nan, "1 is a random walk, below 1 pulls back")

    def test_half_life(self):
        bars = ou.half_life(self.spread)
        hours = bars * self.bar_minutes / 60
        return self.one_row("half-life in bars", bars, np.nan, f"{hours:.0f} trading hours")

    def test_hurst(self):
        result = stats_tests.hurst_exponent(self.spread)
        return self.one_row("Hurst exponent", result["hurst"], np.nan, "0.5 is a random walk, below is reverting")

    def test_variance_ratio(self):
        result = stats_tests.variance_ratio_test(self.spread, lag=10)
        conclusion = "moves partly cancel" if result["rejects_null"] else "no evidence against a random walk"
        return self.one_row("variance ratio, lag 10", result["variance_ratio"], result["p_value"], conclusion)

    def test_autocorrelation(self):
        result = stats_tests.ljung_box_test(self.residuals(), lags=12)
        conclusion = "residuals are autocorrelated" if result["rejects_null"] else "no autocorrelation found"
        return self.one_row("Ljung-Box, 12 lags", result["stat"], result["p_value"], conclusion)

    def test_normality(self):
        result = stats_tests.normality_test(self.residuals())
        return self.one_row("Jarque-Bera", result["stat"], result["p_value"],
                            f"excess kurtosis {result['excess_kurtosis']:.1f}")

    def test_volatility_clustering(self):
        result = het_arch(self.residuals(), nlags=12, result_object=True)
        statistic, p_value = result.lm, result.lmpval
        conclusion = "variance depends on recent moves" if p_value < 0.05 else "no clustering found"
        return self.one_row("ARCH-LM, 12 lags", statistic, p_value, conclusion)

    def test_variance_against_level(self):
        residuals = self.residuals()
        level = sm.add_constant(self.spread.shift(1).loc[residuals.index])
        statistic, p_value = het_breuschpagan(residuals, level)[:2]
        conclusion = "variance depends on the spread level" if p_value < 0.05 else "no dependence found"
        return self.one_row("Breusch-Pagan", statistic, p_value, conclusion)

    def summary(self):
        return pd.concat([
            self.test_cointegration(), self.test_unit_root(), self.test_fixed_level(), self.test_persistence(),
            self.test_half_life(), self.test_hurst(), self.test_variance_ratio(), self.test_autocorrelation(),
            self.test_normality(), self.test_volatility_clustering(), self.test_variance_against_level(),
        ])


first_pass = SpreadAnalyzer(long_path, asset_a="ELM", asset_b="OAK", bar_minutes=5, hedge_ratio=1.0)
print("rows:", len(first_pass.spread), "| hedge ratio:", first_pass.hedge_ratio)
display(first_pass.test_half_life())
```

**The code, part by part.**

**Building the data (`__init__`).** The object is built with a file path, two asset names, the bar length in minutes and, optionally, a hedge ratio. It calls `load_clean_mids` from section 4.1, so the file is read in chunks, only the two mid columns are kept, and the locked rows and frozen sessions are gone before any test sees the data. If no hedge ratio is given it fits one with `signals.ols_hedge_ratio` (lecture 03). It then builds the spread, once. Every test reads `self.mids` or `self.spread`, so no test can be run on a different spread from the others.

**`one_row`.** Every test ends by calling this. It returns a one-row table with the test name as the row label and the columns `value`, `p_value` and `conclusion`. A fixed output shape is what lets `summary` stack the results with `pd.concat`.

**`residuals`.** Several tests are about the part of the spread's movement that is not explained by where the spread was one bar earlier. `ou.fit_ou` (lecture 04) fits $s_t = \mu + \phi (s_{t-1} - \mu) + \varepsilon_t$, where $\mu$ is the level, $\phi$ is the **persistence** (the share of the distance from the level that is kept from one bar to the next), and $\varepsilon_t$ is the **residual**: the actual spread minus the predicted one. This model is called an **AR(1)**, an autoregression with 1 lag. The last two lines drop every row whose previous row is more than one bar earlier, which removes the first bar after each midday break, night and weekend.

**One method per test.** Each has the same three steps: call a library function, turn its result into a short conclusion, return `one_row(...)`. The table gives the reason each test is there and the decision its answer feeds.

| Method | The question | What the answer changes |
|---|---|---|
| `test_cointegration` (Engle-Granger) | Is there any mix of the two prices that returns to a level? | Whether a spread is justified at all. |
| `test_unit_root` (ADF) | Can a random walk be rejected for this spread? | A rule that waits for the spread to come back only makes sense if it can. |
| `test_fixed_level` (KPSS) | Starting from "the level is fixed", does the data reject that? | Whether one level can be used for the whole sample. |
| `test_persistence`, `test_half_life` | How much of a deviation is kept per bar, and how long does half of it take to go? | The holding period, and so the horizon of the whole strategy. |
| `test_hurst`, `test_variance_ratio` | Do moves over longer horizons grow more slowly than a random walk's? | The kind of signal: fading moves or following them. |
| `test_autocorrelation` (Ljung-Box) | Is there predictable structure left in the residuals? | Whether the model of the spread needs more lags. |
| `test_normality` (Jarque-Bera) | Are the residuals normally distributed? | How wide to set bands and stops. Fat tails need wider ones. |
| `test_volatility_clustering` (ARCH-LM) | Does the size of recent residuals predict the size of the next? | Whether band widths and position sizes should follow recent volatility. |
| `test_variance_against_level` (Breusch-Pagan) | Does the variance of the residuals depend on the spread's level? | Whether size should depend on where the spread is. |

**Why the last four use the residuals.** Ljung-Box, Jarque-Bera and the two variance tests assume their input has no trend and no memory of its own level. A spread that takes days to come back fails that assumption so badly that the tests reject for an uninteresting reason. The residuals are what is left after the slow return to the level is removed.

**How to read the output.** The object `first_pass` holds 17,070 rows and a hedge ratio of 1.0. With a hedge ratio of 1 the spread is the plain difference $\text{ELM}_t - \text{OAK}_t$. One test run on its own returns its one-row table: a half-life of 1,406.8 bars, which is $1406.8 \times 5 / 60 = 117$ trading hours.

**What I was thinking.** I wrote the class before running any test for two reasons. I wanted the loading and cleaning to be impossible to skip, and I wanted to be able to say why each test was in the battery and what I would do differently depending on its answer. A test whose answer changes no decision does not need to be run. For the spread I started with the plain difference. The two prices are close in level, about 2,544 and 2,550 on average, so subtracting one from the other seemed the natural first spread.

**Common mistakes.** Changing `analyzer.spread` by hand after building the object, which leaves `analyzer.hedge_ratio` describing a different spread. Build a new object when you want a different input. Section 8 does that.

```python
first_battery = first_pass.summary()
display(first_battery.round(4))
```

**How to read the output.**

- **ADF on the spread:** p-value 0.3433. A random walk cannot be rejected for the plain difference.
- **KPSS:** rejects a fixed level. The two tests start from opposite assumptions and point the same way.
- **Persistence 0.9995, half-life 1,406.8 bars.** That is 117 trading hours, or 23 trading days at 5 trading hours a day. The **Hurst exponent** is 0.52, where 0.5 is a random walk.
- **The residuals:** Ljung-Box, Jarque-Bera (excess kurtosis 4.2), ARCH-LM and Breusch-Pagan all reject.
- **Engle-Granger:** p-value 0.0641. This row is different from the others, because it does not test the plain difference: it fits its own mix of the two prices and tests that.

**What I was thinking.** The plain difference looked like a random walk: persistence near 1, Hurst near 0.5, and ADF could not reject. I did not take that as the end of the idea, because of the Engle-Granger row. A test that chooses its own mix came close to passing, and my spread with a hedge ratio of 1 was nowhere near. So the weak point might be my spread and not the pair. The next step was to estimate the mix. I also read the rejections of ARCH-LM and Breusch-Pagan as a sign that the relationship between the two prices was not stable over the sample.

**Looking back.**

- A persistence estimated from data is always a little below 1, even for a true random walk, so 0.9995 on its own is not evidence of a pull back to a level. ADF is the test of whether it is far enough below 1, and here it says no.
- ARCH-LM and Breusch-Pagan are about the variance of the residuals. A relationship that is not stable is about the intercept and the hedge ratio changing over time, which is called a **structural break**. The first does not show the second. A series can have variance that clusters and parameters that never change. Breaks have their own tests, and section 13 runs them.

## 7. Is there a mix that returns to a level? Hedge ratio and cointegration

**The problem.** Find a mix of the two prices that returns to a level. Two prices with such a mix are called **cointegrated** (lecture 02b).

**The tests.**

- **ADF on the plain difference** tests the mix with a hedge ratio of 1.
- **Johansen** estimates the mix and tests for it in one step. Its **trace statistic** tests "no mix returns to a level" and rejects when the statistic is above the critical value.
- **Engle-Granger** fits the hedge ratio $\beta$ by the regression $\text{ELM}_t = \alpha + \beta \, \text{OAK}_t + \varepsilon_t$ and then tests the residual with critical values that allow for the fitted $\beta$.
- **Plain ADF on the regression spread** is included to show what happens when that allowance is left out.

```python
plain_difference = first_pass.spread
hedge_ratio = signals.ols_hedge_ratio(long_mids["ELM"], long_mids["OAK"])
spread = signals.make_spread(long_mids["ELM"], long_mids["OAK"], hedge_ratio)

difference_adf = stats_tests.adf_test(plain_difference)
spread_adf = stats_tests.adf_test(spread)
engle_granger = stats_tests.engle_granger_test(long_mids["ELM"], long_mids["OAK"])
johansen = stats_tests.johansen_test(long_mids[["ELM", "OAK"]])
uncleaned = stats_tests.engle_granger_test(raw_long_mids["ELM"], raw_long_mids["OAK"])

relationship_table = pd.DataFrame({
    "statistic": [difference_adf["stat"], johansen["trace_stats"][0], engle_granger["stat"], spread_adf["stat"],
                  uncleaned["stat"]],
    "p_value": [difference_adf["p_value"], np.nan, engle_granger["p_value"], spread_adf["p_value"], uncleaned["p_value"]],
    "5% critical value": [difference_adf["critical_values"]["5%"], johansen["critical_values_95"][0],
                          engle_granger["critical_values"]["5%"], spread_adf["critical_values"]["5%"],
                          uncleaned["critical_values"]["5%"]],
}, index=["ADF on the plain difference", "Johansen trace, rank 0 against more", "Engle-Granger on the pair",
          "ADF on the regression spread (too lenient)", "Engle-Granger on the file before cleaning"])
display(relationship_table.round(4))
print("hedge ratio from the regression:", round(hedge_ratio, 4), "| Johansen weights:", johansen["hedge_weights"].round(4).to_dict())
```

**How to read the output.**

- **ADF on the plain difference:** p-value 0.3433, as in section 6.
- **Johansen:** the trace statistic is 17.53 against a 5% critical value of 15.49, so the test rejects "no mix returns to a level". The margin is small. Its weights are 1 for ELM and $-0.752$ for OAK, a hedge ratio of 0.752.
- **Engle-Granger:** the statistic is $-3.236$ against a critical value of $-3.336$, and the p-value is 0.0641. That is a fail at 5%, also by a small margin. Its hedge ratio is 0.837.
- **Plain ADF on the regression spread:** the same statistic, $-3.236$, read against the ordinary ADF critical value of $-2.862$, gives a p-value of 0.0180. This looks like a clear pass and it is the wrong test. The hedge ratio was chosen to make this spread as flat as possible on this data, so the spread looks more stationary than a series that was not tuned.
- **Engle-Granger before cleaning:** on the file as given, with the frozen weekends left in, the p-value is 0.0458, a pass. The cleaning of section 4 changed the verdict.

**What I was thinking.** Both prices behave like random walks, and the brief said they were strongly related, so cointegration was the natural thing to test. I chose Johansen for three reasons. It estimates the hedge ratio as part of the test. It treats the two assets the same way, where a regression has to pick one as the dependent variable. And it comes with a model, the error-correction model, in which each price responds to the gap between them, which is the mechanism a pair trade relies on. The test rejected, so I took the pair as cointegrated with a hedge ratio of about 0.75. A hedge ratio that is not a whole number means selling 0.75 units of OAK for each unit of ELM. That works if fractional units can be traded, or if the position is scaled up to whole numbers such as 3 OAK for every 4 ELM.

**Looking back.**

- One test passed narrowly and one failed narrowly. Together they say the evidence is weak. A study that runs only one of them reports a clearer answer than the data gives.
- The two hedge ratios, 0.752 and 0.837, differ by about 10%. If the relationship were tight, two methods would give nearly the same mix.
- Lecture 02b shows that Johansen finds a mix too often on finite samples. A narrow Johansen pass is weaker evidence than its critical value suggests.
- The verdict of Engle-Granger flips when the frozen rows are removed. A result that depends on rows that should not be there was never a strong one.

**Nearest related concept.** **Correlation** measures whether two series move in the same direction over the sample. Cointegration asks whether a fixed mix of them stays near a level. Both are about co-movement. The difference is that a correlation of 0.977 can come from two series that drift apart without limit, and those would give a pair trade with no level to return to.

### 7.1 Checking the mix: lag order and log prices

**The problem.** The Johansen test fits a model in which each price depends on the last few values of both prices. Such a model is a **vector autoregression** (VAR), and the number of past values it uses is its **lag order**. The test needs that number. With too few lags the model leaves autocorrelation in its errors and the statistic is distorted. With too many, parameters are spent on noise. `johansen_test` uses 1 lag of the price changes unless told otherwise.

**The tool.** An **information criterion** scores a model by how well it fits, minus a penalty for each parameter. The lag order with the lowest score is chosen. The **BIC** is one such score.

**Nearest related concept.** The **AIC** is another information criterion. Both trade fit against the number of parameters. The difference is the size of the penalty: the BIC's grows with the number of rows, so on a long sample it chooses fewer lags than the AIC.

This check uses the log WAP prices of section 5.1, which are the prices the model of Part 3 is built on.

```python
lag_selection = VAR(log_wap[["ELM", "OAK"]].to_numpy()).select_order(maxlags=10)
display(pd.Series(lag_selection.selected_orders).to_frame("lags chosen").rename_axis("criterion"))

lags_in_differences = max(int(lag_selection.bic) - 1, 1)       # a model with p lags of prices has p - 1 lags of changes
log_johansen = stats_tests.johansen_test(log_wap[["ELM", "OAK"]], k_ar_diff=lags_in_differences)
johansen_ratio = -log_johansen["hedge_weights"]["OAK"]
residual = log_wap["ELM"] - johansen_ratio * log_wap["OAK"]

print("lags of changes used:", lags_in_differences, "| trace statistic:", round(log_johansen["trace_stats"][0], 2),
      "against", round(log_johansen["critical_values_95"][0], 2), "| rank:", log_johansen["rank"])
print("hedge ratio on log prices:", round(johansen_ratio, 4), "| residual mean:", round(residual.mean(), 4),
      "| residual standard deviation:", round(residual.std(), 5))

figure, (difference_axis, residual_axis) = plt.subplots(1, 2, figsize=(12, 3.4))
difference_axis.plot(plain_difference.to_numpy(), linewidth=0.7, color="tab:red")
difference_axis.axhline(plain_difference.mean(), color="black", linewidth=0.8)
difference_axis.set_title("Plain difference of the mids: ELM - OAK")
difference_axis.set_ylabel("price units")
residual_axis.plot(residual.to_numpy(), linewidth=0.7, color="tab:green")
residual_axis.axhline(residual.mean(), color="black", linewidth=0.8)
residual_axis.set_title("Johansen residual: log ELM - 0.75 x log OAK")
residual_axis.set_ylabel("log units")
for axis in (difference_axis, residual_axis):
    axis.set_xlabel("row number")
plt.tight_layout()
plt.show()
```

**The code, line by line.**

- `VAR(...).select_order(maxlags=10)` fits the model with 1 to 10 lags and reports the lag order each criterion prefers.
- A VAR with $p$ lags of prices is the same model as one with $p - 1$ lags of price changes, which is the form the Johansen test uses. So the BIC's choice minus 1 is passed as `k_ar_diff`.
- The Johansen weights are scaled so that ELM has weight 1. The hedge ratio is minus the weight on OAK.
- `residual` is $\log \text{ELM}_t - \beta \log \text{OAK}_t$ with the Johansen $\beta$. Sections 10 to 13 study this series, and it is called the residual from here on.

**How to read the output.**

- The BIC chooses 2 lags of prices, which is 1 lag of changes. That is the function's default, so the check changes nothing. The AIC chooses 3.
- On log WAP prices the trace statistic is 18.21 against 15.49: rank 1, one mix that returns to a level. The hedge ratio is 0.7506, against 0.7518 on the mids.
- The residual has a mean of 1.9578 and a standard deviation of 0.01246. A value 0.0125 above the mean says ELM is about 1.25% high relative to the mix.
- Left chart: the plain difference ranges from about $-70$ to $+90$ price units and spends months on one side of its average.
- Right chart: the Johansen residual crosses its average more often. It still spends weeks away from it, and it has one deep fall near row 5,000.

**What I was thinking.** I wanted to be sure the hedge ratio did not depend on a default setting I had not chosen. I used the BIC, which on a sample this long chooses fewer lags than the AIC. A check that changes nothing is still a result. The hedge ratio is 0.75 with either price definition and with the lag order the data prefers, so I stopped questioning it and went on to study the spread.

## 8. Reading the battery: what each test asks and what to look for

**The problem.** The battery of section 6 was run on the plain difference. Run it again on a spread with a fitted hedge ratio and read the results as answers to three questions, in this order: does the spread return to a level, how fast, and what do its bar-to-bar moves look like.

Building a second analyzer with no hedge ratio makes it fit one by regression.

```python
analyzer = SpreadAnalyzer(long_path, asset_a="ELM", asset_b="OAK", bar_minutes=5)
print("hedge ratio fitted by the analyzer:", round(analyzer.hedge_ratio, 4))
battery = analyzer.summary()
display(battery.round(4))
```

**How to read the output, one row at a time.**

| Test | Result on the fitted spread | On the plain difference | What it means for a trade |
|---|---|---|---|
| Engle-Granger | p-value 0.0641 | the same row | Weak evidence, at best, of a level to return to. |
| ADF on the spread | p-value 0.0180 | 0.3433 | The lenient test of section 7. It cannot be read as a pass when the hedge ratio was fitted on the same data. |
| KPSS | rejects, p-value at the table limit of 0.01 | rejects | The level is not fixed over 13 months. |
| AR(1) persistence | 0.9987 | 0.9995 | Each bar keeps 99.87% of the distance from the level. |
| Half-life | 531.9 bars, 44 trading hours | 1,406.8 bars, 117 hours | About 9 trading days. A position is held for weeks. |
| Hurst exponent | 0.50 | 0.52 | Over horizons up to 50 bars the spread is indistinguishable from a random walk. |
| Variance ratio, lag 10 | 0.93, p-value 0.033 | 0.91 | A small amount of bar-to-bar reversal. |
| Ljung-Box | rejects | rejects | There is predictable structure left at short lags. |
| Jarque-Bera | rejects, excess kurtosis 7.9 | 4.2 | Large moves are far more common than a normal distribution allows. |
| ARCH-LM | rejects | rejects | Volatility comes in clusters. |
| Breusch-Pagan | rejects | rejects | The spread is noisier at some levels than at others. |

**The three answers.**

1. **Does it return to a level?** Barely, if at all. Engle-Granger fails narrowly and KPSS rejects a fixed level.
2. **How fast?** Slowly. Half of a deviation takes about 9 trading days to go.
3. **What do the moves look like?** Fat-tailed, with volatility that clusters.

**What I was thinking.** Fitting the hedge ratio cut the half-life from 117 trading hours to 44. That is the size of the effect of assuming a hedge ratio of 1 on a pair whose ratio is nearer 0.8: the plain difference carries about 16% of OAK's own price moves. The rest of the table set the agenda for the next five sections. Persistence near 1 raised the question of what kind of memory the spread has (section 10). The rejection of normality raised the question of how large the large moves are (section 11). ARCH-LM raised the question of how volatility moves (section 12). Before those I looked at a different kind of signal.

**What to look for in any battery.**

- **Tests that start from opposite ends.** Engle-Granger starts from "no return to a level" and KPSS starts from "a fixed level". Here the first fails to reject and the second rejects, so they agree.
- **The horizon of each test.** Hurst and the variance ratio look a few hours ahead. The half-life is 44 hours. A spread can look like a random walk over 4 hours and still return over 9 days.
- **Size next to significance.** With 17,000 rows almost any departure from the textbook case rejects. Four p-values in this table print as 0.0000. The useful numbers are the sizes: excess kurtosis 7.9, variance ratio 0.93.

## 9. Who moves first: lead-lag

**The problem.** If OAK tends to move a few seconds before ELM, then OAK's last move says something about ELM's next one. That is a different kind of signal from the spread: it lasts seconds, not days, so it needs the 10-second file.

**The test.** A **Granger causality test** asks: do OAK's last few returns improve a prediction of ELM's next return beyond what ELM's own last few returns already give? It is a regression of ELM's return on its own lags, with and without OAK's lags, and a test of whether adding them reduced the error. The name is misleading, because it tests whether one series helps predict another and says nothing about cause. Lecture 02d, section 13, builds the test from the start, and `stats_tests.granger_causality_test` runs it in one call.

The returns are the within-session ones from section 5.

```python
session_returns = week_returns.dropna()
session_of_row = clean_session.loc[session_returns.index]


def granger_p_values(target, driver, max_lag=6):
    results = grangercausalitytests(np.column_stack([target, driver]), maxlag=max_lag)
    return [results[lag][0]["ssr_ftest"][1] for lag in range(1, max_lag + 1)]


granger_table = pd.DataFrame({
    "OAK helps predict ELM": granger_p_values(session_returns["ELM"], session_returns["OAK"]),
    "ELM helps predict OAK": granger_p_values(session_returns["OAK"], session_returns["ELM"]),
}, index=range(1, 7)).rename_axis("lags used")
display(granger_table.round(6))
```

**How to read the output.** Each row uses that many lags. With OAK's lags added, the p-values are between 0.00002 and 0.0004, so OAK's recent returns do help predict ELM's next one. In the other direction the p-values are between 0.48 and 0.76, so ELM's past adds nothing for OAK. The lead runs one way, from OAK to ELM.

**What I was thinking.** My first reaction was that this was a breakthrough. Every earlier result had been marginal, and here was a p-value of 0.00002 in one direction with nothing in the other. A one-way lead is a second source of signal, separate from the spread. I also wrote down the caution straight away: the test is about prediction and not cause. Both assets could be responding to the same outside driver, with OAK's quote updating a few seconds sooner. To see at which lag the lead sits, I looked at the correlations lag by lag.

**The measure.** The **cross-correlation at lag $k$** is the correlation between OAK's return in one row and ELM's return $k$ rows later. At $k = 0$ it is the ordinary correlation of section 5. A positive value at $k = 1$ means OAK's move is followed by a move of ELM in the same direction. At $k = -1$ it is the other way round: ELM first, OAK after.

```python
lags = list(range(-6, 7))
cross_correlation = []
for lag in lags:
    elm_later = session_returns["ELM"].groupby(session_of_row).shift(-lag)     # ELM's return, lag rows later
    cross_correlation.append(session_returns["OAK"].corr(elm_later))
cross_table = pd.Series(cross_correlation, index=lags)
noise_band = 1.96 / np.sqrt(len(session_returns))

figure, axis = plt.subplots(figsize=(9, 3.2))
other_lags = cross_table.drop(0)
axis.bar(other_lags.index, other_lags.to_numpy(), color="tab:blue")
axis.axhline(noise_band, color="red", linestyle="--", linewidth=0.8, label="95% band if there were no relation")
axis.axhline(-noise_band, color="red", linestyle="--", linewidth=0.8)
axis.axhline(0, color="black", linewidth=0.6)
axis.set_title("Correlation of OAK's return with ELM's return k rows later (k = 0 left out)")
axis.set_xlabel("k in 10-second rows (positive: OAK first)")
axis.set_ylabel("correlation")
axis.legend()
plt.show()
print("correlation at k = 0:", round(cross_table[0], 3), "| at k = 1:", round(cross_table[1], 4),
      "| at k = -1:", round(cross_table[-1], 4), "| band:", round(noise_band, 4))
```

**How to read the output.**

- At $k = 0$ the correlation is 0.916. Almost all of the co-movement happens inside the same 10-second row.
- Every other lag is inside the red band, $\pm 0.022$, which is the range a correlation falls in 95% of the time when two series are unrelated and there are 8,106 rows. At $k = 1$ the value is 0.0145.

**What I was thinking.** The two tools disagreed. The cross-correlation shows nothing outside the band at any lag except 0, and the Granger test is emphatic, because they ask different questions. A cross-correlation looks at one lag at a time and ignores ELM's own past. The Granger test uses all the lags together and asks what OAK adds once ELM's own past is accounted for. Because the two returns are 0.92 correlated in the same row, most of OAK's last move is also in ELM's last move. The regression isolates the part of OAK's move that ELM did not share, and that part is followed by a move in ELM. I decided to give the Granger result more weight.

The next cell asks the question I had not yet asked: how large is the effect?

```python
previous = session_returns.groupby(session_of_row).shift(1).dropna()
elm_next = session_returns.loc[previous.index, "ELM"]
own_fit = sm.OLS(elm_next, sm.add_constant(previous[["ELM"]])).fit()
both_fit = sm.OLS(elm_next, sm.add_constant(previous[["ELM", "OAK"]])).fit()
predicted_move = (both_fit.fittedvalues * week_mids.loc[previous.index, "ELM"]).abs()
half_width = ((clean_quotes["ELM_ASK"] - clean_quotes["ELM_BID"]) / 2).median()
size_table = pd.DataFrame({"value": [own_fit.rsquared, both_fit.rsquared, predicted_move.mean(),
                                     predicted_move.quantile(0.95), half_width]},
                          index=["R-squared, ELM's own last return", "R-squared, adding OAK's last return",
                                 "average predicted move of ELM, price units", "95th percentile of predicted move",
                                 "half of ELM's median quote width"])
display(size_table.round(5))
```

**How to read the output.**

- **R-squared** is the share of the variance of ELM's next return that the regression explains. ELM's own last return explains 0.002% of it. Adding OAK's last return raises that to 0.227%.
- **In price units.** The average predicted move of ELM is 0.018, and 95% of predicted moves are below 0.046. Buying at the ask and later selling at the bid costs the full quote width, 0.25 at the median. Even reaching the mid costs half of it, 0.125. The average predicted move is about a seventh of that.

**Looking back.** Both tools were right, and neither gave the number that decides whether the lead can be traded. A p-value of 0.00002 says the lead exists. The size table says it does not pay for an order that crosses the spread. The result I called a breakthrough was a clear statistical effect about a seventh the size of its trading cost, and the rest of the study did not use it. It could still be used by someone who is quoting both assets anyway: shade ELM's quotes in the direction OAK just moved.

**What to look for.** Always put a size next to a p-value, and always compare a predicted move with the cost of acting on it. With thousands of rows, effects far too small to trade are found at any significance level.

## 10. The memory of the spread: ACF and PACF

**The problem.** Section 8 found a persistence of about 0.999, but that is one number from one model, so before building on that model, look at the memory of the series directly. Lecture 02d teaches the two charts of this section from the start.

**Two definitions.**

- The **autocorrelation function** (ACF) at lag $k$ is the correlation between the series and itself $k$ bars earlier.
- The **partial autocorrelation function** (PACF) at lag $k$ is the correlation between the series and itself $k$ bars earlier that is left after the effect of lags 1 to $k - 1$ has been removed.

**Nearest related concept.** The cross-correlation of section 9 is the same calculation between two different series. The ACF is the cross-correlation of a series with itself.

**How to use the pair.** For an AR(1) the ACF falls off smoothly, by a factor of $\phi$ per lag, and the PACF has one spike at lag 1 and nothing after it. A PACF with spikes at several lags says the model needs that many lags.

The series is the Johansen residual of section 7.1, and its changes are taken inside sessions.

```python
residual_change = residual.groupby(long_session).diff().dropna()      # bar-to-bar changes, none across a break

figure, axes = plt.subplots(2, 2, figsize=(12, 6))
plot_acf(residual, lags=300, ax=axes[0, 0], marker=None, title="ACF of the residual (levels)")
plot_pacf(residual, lags=10, ax=axes[0, 1], method="ywm", title="PACF of the residual (levels)")
plot_acf(residual_change, lags=20, ax=axes[1, 0], zero=False, auto_ylims=True, title="ACF of the residual's changes")
plot_pacf(residual_change, lags=20, ax=axes[1, 1], method="ywm", zero=False, auto_ylims=True,
          title="PACF of the residual's changes")
for axis in axes.ravel():
    axis.set_xlabel("lag in 5-minute bars")
plt.tight_layout()
plt.show()

level_acf = sm.tsa.acf(residual, nlags=300)
change_acf = sm.tsa.acf(residual_change, nlags=5)
print("ACF of the levels at lags 1, 12, 61 and 300:", level_acf[[1, 12, 61, 300]].round(4))
print("ACF of the changes at lags 1 to 5:", change_acf[1:].round(4), "| 95% band:", round(1.96 / np.sqrt(len(residual_change)), 4))
```

**How to read the charts.** The shaded region is the 95% band: values inside it are what an unrelated series would give.

- **ACF of the levels (top left).** It starts at 0.9985 and falls slowly: 0.984 after 12 bars (one hour), 0.915 after 61 bars (one trading day) and 0.552 after 300 bars (about a trading week).
- **PACF of the levels (top right).** There is one spike at lag 1, close to 1, and nothing at lags 2 to 10.
- **The changes (bottom row).** Every value is small: the largest are about 0.03 in size and the band is $\pm 0.0153$. Lag 1 is $-0.0207$, a slight tendency for a change to be partly reversed in the next bar.

**What I was thinking.** An ACF that sits near 1 is what a random walk shows, and my first reading was that it contradicted the stationarity I needed. The PACF changed how I saw it. One spike at lag 1 and nothing after is the signature of an AR(1). So the spread did not need a model with many lags, it needed one number, the persistence, and that number was just very close to 1. This chart was the first thing that pointed to the model of Part 3: the OU process, which is the AR(1) written in continuous time.

**Looking back.** Over the first few dozen lags the ACF looks flat, and a chart that stops there suggests it never decays. Whether it decays can only be seen at lags comparable to the half-life, which is hundreds of bars. Over 300 lags it falls to 0.55. Choose the number of lags on an ACF chart from the half-life, not from the plotting default.

## 11. How large are the moves?

**The problem.** Jarque-Bera rejected normality in section 8, but a rejection gives no size, and a trader needs to know how large the large moves are, because bands, stops and position sizes are set from them. This section measures the bar-to-bar changes of the residual three ways.

### 11.1 Four moments from running totals

**The words.** The first four **moments** summarise a distribution.

| Moment | What it measures |
|---|---|
| Mean | The average value. |
| Standard deviation | The typical distance from the mean. |
| **Skewness** | Asymmetry. It is 0 for a symmetric distribution and positive when the large moves are mostly upward. |
| **Excess kurtosis** | The weight of the tails compared with a normal distribution. It is 0 for a normal distribution and positive when extreme values are more common. |

**The method.** All four can be computed from running totals of $x$, $x^2$, $x^3$ and $x^4$, so the series never has to be in memory at once. This extends lecture 00b, section 10.3, where the mean and the variance were computed from two running totals. Write $m_k$ for the average of $x^k$ over all rows. Then

$$\text{variance} = m_2 - m_1^2$$

$$\text{skewness} = \frac{m_3 - 3 m_1 m_2 + 2 m_1^3}{\text{variance}^{3/2}}$$

$$\text{excess kurtosis} = \frac{m_4 - 4 m_1 m_3 + 6 m_1^2 m_2 - 3 m_1^4}{\text{variance}^{2}} - 3$$

The Jarque-Bera statistic is built from the last two. With $n$ rows, skewness $S$ and excess kurtosis $K$:

$$JB = \frac{n}{6} \left( S^2 + \frac{K^2}{4} \right)$$

For normal data it follows a chi-squared distribution with 2 degrees of freedom, whose 5% critical value is 5.99.

```python
def chunked_moments(series, chunksize=5000):
    count = 0
    power_sums = np.zeros(4)                                   # running totals of x, x squared, x cubed, x to the fourth
    for start in range(0, len(series), chunksize):
        chunk = series.iloc[start:start + chunksize].to_numpy(dtype="float64")
        count += len(chunk)
        for power in range(1, 5):
            power_sums[power - 1] += (chunk ** power).sum()
    raw_1, raw_2, raw_3, raw_4 = power_sums / count           # averages of the four powers
    variance = raw_2 - raw_1 ** 2
    third = raw_3 - 3 * raw_1 * raw_2 + 2 * raw_1 ** 3        # average cubed distance from the mean
    fourth = raw_4 - 4 * raw_1 * raw_3 + 6 * raw_1 ** 2 * raw_2 - 3 * raw_1 ** 4
    return {"rows": count, "mean": raw_1, "std": np.sqrt(variance),
            "skewness": third / variance ** 1.5, "excess kurtosis": fourth / variance ** 2 - 3}


moments = chunked_moments(residual_change)
whole_series = {"rows": len(residual_change), "mean": residual_change.mean(), "std": residual_change.std(ddof=0),
                "skewness": stats.skew(residual_change), "excess kurtosis": stats.kurtosis(residual_change)}
display(pd.DataFrame({"in chunks of 5,000": moments, "whole series at once": whole_series}))

jarque_bera = moments["rows"] / 6 * (moments["skewness"] ** 2 + moments["excess kurtosis"] ** 2 / 4)
print("Jarque-Bera from the chunked moments:", round(jarque_bera, 1), "| p-value:", stats.chi2.sf(jarque_bera, df=2),
      "| 5% critical value:", round(stats.chi2.ppf(0.95, df=2), 2))

ljung_rows = []
for lag_count in (10, 20, 30):
    result = stats_tests.ljung_box_test(residual_change, lags=lag_count)
    ljung_rows.append({"lags": lag_count, "statistic": result["stat"], "p_value": result["p_value"]})
display(pd.DataFrame(ljung_rows).set_index("lags").round(4))

residual_adf = stats_tests.adf_test(residual)
log_engle_granger = stats_tests.engle_granger_test(log_wap["ELM"], log_wap["OAK"])
print("plain ADF on the residual: statistic", round(residual_adf["stat"], 3), "p-value", round(residual_adf["p_value"], 4),
      "| Engle-Granger on the two log prices: p-value", round(log_engle_granger["p_value"], 4))
```

**The code, line by line.**

- The loop takes 5,000 values at a time. For each chunk it adds the number of values to `count` and the sums of the four powers to `power_sums`. Those five numbers are all that is carried from chunk to chunk.
- After the loop, dividing the sums by the count gives $m_1$ to $m_4$, and the three formulas above give the moments.
- `stats.chi2.sf(jarque_bera, df=2)` is the probability that a chi-squared variable with 2 degrees of freedom exceeds the statistic. That is the p-value.

**How to read the output.**

- The two columns of the first table are equal to every digit shown. The chunked version is correct.
- There are 16,518 changes, with a mean of about 0 and a standard deviation of 0.000437, which is about 0.04% per bar. The skewness is 0.28, close to symmetric. The excess kurtosis is 12.0.
- Jarque-Bera is 99,447.5 against a critical value of 5.99.
- Ljung-Box on the changes rejects at 10, 20 and 30 lags, with statistics of 43.1, 78.7 and 100.0.
- The last line: plain ADF on the residual has a statistic of $-3.431$ and a p-value of 0.01. Engle-Granger on the same two log prices has a p-value of 0.0718.

**What I was thinking.** On the full-size file the residual was long enough that I did not want several copies of it in memory, so I computed the moments from running totals and built Jarque-Bera from them. The excess kurtosis of 12 was the number to act on, because it said the tails needed their own analysis. Ljung-Box said some short-lag structure remained in the changes, small as section 10 had shown. And I ran ADF on the residual, got a p-value of 0.01, and took it as confirmation that the residual returns to a level.

**Looking back.** That ADF is the lenient test of section 7 again. The hedge ratio of 0.7506 was estimated on this data, so the residual was built to look as stationary as possible. The test that allows for that, on the same two series, gives 0.0718. The same caution applies to any residual built with a hedge ratio estimated on the same data, whichever route built it.

### 11.2 A distribution with heavier tails: Student t

**The words.**

- The **Student t distribution** is bell-shaped like the normal distribution and has one extra parameter, the **degrees of freedom**. Small values give heavy tails. As the degrees of freedom grow it becomes the normal distribution.
- A **Q-Q plot** sorts the data and plots each value against the value a chosen distribution predicts for that rank. If the data follows the distribution, the points lie on the straight line. Points that bend away from the line at the ends show tails that are heavier or lighter than the distribution's.

```python
degrees, centre, width = stats.t.fit(residual_change)
standard_deviation = residual_change.std()

figure, (hist_axis, normal_axis, student_axis) = plt.subplots(1, 3, figsize=(14, 3.8))
grid = np.linspace(-8, 8, 161) * standard_deviation
hist_axis.hist(residual_change.clip(grid[0], grid[-1]), bins=grid, density=True, color="tab:blue", alpha=0.6, label="changes")
hist_axis.plot(grid, stats.norm.pdf(grid, residual_change.mean(), standard_deviation), color="black", label="normal")
hist_axis.plot(grid, stats.t.pdf(grid, degrees, centre, width), color="tab:red", label="Student t")
hist_axis.set_yscale("log")
hist_axis.set_ylim(1e-1, 5e3)
hist_axis.set_title("Changes of the residual (log scale)")
hist_axis.set_xlabel("change in log units")
hist_axis.set_ylabel("density")
hist_axis.legend()

stats.probplot(residual_change, dist=stats.norm, plot=normal_axis)
normal_axis.set_title("Q-Q plot against a normal distribution")
stats.probplot(residual_change, dist=stats.t, sparams=(degrees,), plot=student_axis)
student_axis.set_title("Q-Q plot against the fitted Student t")
plt.tight_layout()
plt.show()

beyond_four = float(((residual_change - residual_change.mean()).abs() > 4 * standard_deviation).mean())
print("fitted degrees of freedom:", round(degrees, 2), "| fitted width:", round(width, 6),
      "| standard deviation of the changes:", round(standard_deviation, 6))
print("share of changes beyond 4 standard deviations:", round(beyond_four, 5), "| a normal distribution gives 0.00006",
      "| share of changes that are exactly 0:", round(float((residual_change == 0).mean()), 4))
```

**How to read the output.**

- **Left.** On a log scale the normal curve (black) falls away much faster than the bars. Beyond about 0.002 it predicts almost nothing, and the data has moves out to 0.006. The fitted Student t (red) follows the centre closely and lies above the bars in the tails.
- **Middle.** Against a normal distribution both ends bend away from the line. The largest falls are larger, and the largest rises are larger, than a normal distribution predicts.
- **Right.** Against the fitted Student t the ends bend the other way. The observed extremes are smaller than this Student t predicts.
- **The numbers.** The fitted degrees of freedom are 1.99. A share of 0.00448 of the changes are beyond 4 standard deviations, where a normal distribution gives 0.00006. That is about 75 times as many.

**What I was thinking.** The Q-Q plot against the normal distribution settled one thing: this spread has extreme moves that a normal model treats as close to impossible. I fitted a Student t to put a number on the tail weight and got 1.99 degrees of freedom, which is very heavy. I concluded that the extremes needed to be modelled on their own, with the tools of **extreme value theory**: the study of the largest values of a series, separately from its typical values.

**Looking back.** A Student t with fewer than 2 degrees of freedom has an infinite variance. Taken literally, the fit says the standard deviation of this series does not exist, and every later step uses one. The right-hand chart shows the fit should not be taken literally in the tails: the data's extremes are smaller than the fitted curve predicts. One parameter has to describe both the sharp centre and the tails, and the centre holds nearly all the rows, so the centre decides it. That is the case for fitting the tail on its own, which is the next step.

### 11.3 The tails on their own

**The words.**

- Pick a high **threshold**. The **excess** of a move is the amount by which it goes beyond the threshold.
- The **generalised Pareto distribution** (GPD) is the distribution that excesses over a high threshold follow, for almost any kind of data. It has a **scale** (the typical size of an excess) and a **shape**. A shape of 0 is a tail that dies off exponentially, as a normal distribution's does. A positive shape is a tail that dies off more slowly, and the larger the shape the heavier the tail.
- The **mean excess** at a threshold is the average excess of the moves beyond it. For an exponential tail it is the same at every threshold. For a tail with positive shape it rises as the threshold rises.

**Nearest related concept.** The Student t of section 11.2 also describes heavy tails, and a Student t with $\nu$ degrees of freedom has a tail shape of $1 / \nu$. The difference is that the Student t describes the whole distribution with one number, and the GPD is fitted only to the moves beyond the threshold.

Falls and rises are fitted separately, each on its largest 5%.

```python
losses = -residual_change[residual_change < 0]                 # the sizes of the falls, as positive numbers
gains = residual_change[residual_change > 0]


def mean_excess(sizes, thresholds):
    return [(sizes[sizes > threshold] - threshold).mean() for threshold in thresholds]


tail_rows = []
tail_fits = {}
for side_name, sizes in (("falls", losses), ("rises", gains)):
    threshold = sizes.quantile(0.95)                           # the tail is the largest 5% on that side
    excess = (sizes[sizes > threshold] - threshold).to_numpy()
    shape, _, scale = stats.genpareto.fit(excess, floc=0)
    tail_fits[side_name] = (threshold, shape, scale, len(excess), len(sizes))
    tail_rows.append({"side": side_name, "threshold": threshold, "moves beyond it": len(excess),
                      "shape": shape, "scale": scale, "average excess": excess.mean()})
display(pd.DataFrame(tail_rows).set_index("side").round(6))

figure, (excess_axis, fit_axis) = plt.subplots(1, 2, figsize=(12, 3.6))
for side_name, sizes in (("falls", losses), ("rises", gains)):
    thresholds = sizes.quantile(np.linspace(0.5, 0.99, 50)).to_numpy()
    excess_axis.plot(thresholds, mean_excess(sizes, thresholds), label=side_name)
excess_axis.set_title("Average excess over a threshold")
excess_axis.set_xlabel("threshold, in log units")
excess_axis.set_ylabel("average size beyond the threshold")
excess_axis.legend()

threshold, shape, scale, tail_count, side_count = tail_fits["falls"]
tail_sizes = np.sort(losses[losses > threshold].to_numpy() - threshold)
observed_share = 1 - np.arange(1, tail_count + 1) / (tail_count + 1)      # share of tail moves larger than each one
fit_axis.semilogy(tail_sizes, observed_share, ".", markersize=3, label="falls beyond the threshold")
fit_axis.semilogy(tail_sizes, stats.genpareto.sf(tail_sizes, shape, 0, scale), color="tab:red", label="fitted generalised Pareto")
fit_axis.semilogy(tail_sizes, stats.expon.sf(tail_sizes, 0, tail_sizes.mean()), color="grey", linestyle="--", label="exponential tail (shape 0)")
fit_axis.set_title("Tail of the falls")
fit_axis.set_xlabel("size beyond the threshold")
fit_axis.set_ylabel("share of tail moves that are larger")
fit_axis.legend()
plt.tight_layout()
plt.show()

rare_share = 0.001                                             # a fall this large or larger once in 1,000 bars
share_beyond_threshold = tail_count / len(residual_change)
pareto_level = threshold + stats.genpareto.isf(rare_share / share_beyond_threshold, shape, 0, scale)
normal_level = -stats.norm.ppf(rare_share, residual_change.mean(), standard_deviation)
observed_level = -residual_change.quantile(rare_share)
display(pd.DataFrame({"fall exceeded once in 1,000 bars": [normal_level, pareto_level, observed_level]},
                     index=["normal distribution", "generalised Pareto tail", "observed in the data"]).round(5))
```

**How to read the output.**

- **The table.** The thresholds are 0.000868 for falls and 0.000863 for rises, about 2 standard deviations. 417 falls and 410 rises go beyond them. The shape is 0.186 for falls and 0.225 for rises: both positive, so both tails are heavier than exponential, and the rises a little more so.
- **Left chart.** The mean excess rises with the threshold on both sides. That is the mark of a positive shape.
- **Right chart.** Among the falls beyond the threshold, the red line (the fitted GPD) follows the dots, and the few largest falls sit above even that line. The grey dashed line (an exponential tail) falls away far too fast.
- **Against the Student t.** A shape of 0.186 to 0.225 corresponds to $1 / 0.225 = 4.4$ to $1 / 0.186 = 5.4$ degrees of freedom. The tails are heavy, and far less heavy than the 1.99 of the whole-distribution fit. A shape below 0.5 means the variance exists.
- **The last table** turns the fit into a number a trader can use: the fall that is exceeded once in 1,000 bars, which is about 16 trading days. A normal distribution gives 0.00135, the GPD gives 0.00208 and the data gives 0.00196, so the normal model understates that move by about a third.

**What I was thinking.** I fitted the two sides separately because nothing says a spread falls the way it rises. Both shapes came out positive and similar. What I wanted from this section was a basis for worst-case numbers: a stop level or a position limit should come from the tail model and not from a multiple of the standard deviation.

**Looking back.** The tail fit never reached the trading rule. The backtest of section 17 has no stop and no limit based on it. An analysis that changes no decision is unfinished, and section 19 lists this as the first thing to add.

## 12. Volatility clustering

**The problem.** ARCH-LM rejected in section 8. **Volatility clustering** means large changes tend to follow large changes, of either sign, so the standard deviation of the series is not one number. Bands and sizes fitted on a quiet month are wrong in a busy one.

**Two ways to see it.** One is the standard deviation over a rolling trading day and the other is the ACF of the squared changes. A squared change is large when the change is large in either direction, so correlation between squared changes is correlation between sizes of moves.

```python
arch_result = het_arch(residual_change, nlags=12, result_object=True)
rolling_std = residual_change.rolling(61).std()               # 61 five-minute bars is about one trading day
squared_acf = sm.tsa.acf(residual_change ** 2, nlags=61)

figure, (vol_axis, square_axis) = plt.subplots(1, 2, figsize=(12, 3.6))
vol_axis.plot(rolling_std.to_numpy(), linewidth=0.8)
vol_axis.axhline(standard_deviation, color="black", linewidth=0.8, label="whole-sample value")
vol_axis.set_title("Standard deviation of the changes over the last trading day")
vol_axis.set_xlabel("row number")
vol_axis.set_ylabel("log units")
vol_axis.legend()
square_axis.bar(range(1, 62), squared_acf[1:], color="tab:blue")
square_axis.axhline(1.96 / np.sqrt(len(residual_change)), color="red", linestyle="--", linewidth=0.8, label="95% band")
square_axis.set_title("ACF of the squared changes")
square_axis.set_xlabel("lag in 5-minute bars")
square_axis.set_ylabel("correlation")
square_axis.legend()
plt.tight_layout()
plt.show()
print("ARCH-LM statistic:", round(arch_result.lm, 1), "| p-value:", arch_result.lmpval,
      "| rolling standard deviation from", round(rolling_std.min(), 6), "to", round(rolling_std.max(), 6))
print("ACF of the squared changes at lag 1:", round(squared_acf[1], 3), "| at lag 61:", round(squared_acf[61], 3),
      "| highest divided by lowest rolling standard deviation:", round(rolling_std.max() / rolling_std.min(), 1))
```

**How to read the output.**

- **Left.** The one-day standard deviation moves between 0.000192 and 0.001786, a range of 9 times. The spike near row 5,000 is the deep fall of the residual in section 7.1.
- **Right.** Every bar is above the red band. The correlation between squared changes is 0.27 at lag 1 and still 0.08 at lag 61, one trading day later. A large move raises the chance of large moves for at least a day.
- ARCH-LM on the changes gives 2,762.6, with a p-value that prints as 0.0.

**What I was thinking.** The standard model for this is **GARCH**: a model in which today's variance is a weighted sum of a constant, yesterday's squared surprise and yesterday's variance. I fitted an AR(1) for the level with a GARCH variance, tried a grid of orders and chose by BIC. What I took from the fit was not the variance equation. It was the AR coefficient, which again came out near 0.999. A coefficient that close to 1 on 5-minute data describes a process that changes very little between observations, and such a process is more naturally written in continuous time. The continuous-time version of an AR(1) is the OU process of lecture 04. That decided the model for Part 3.

**Looking back.** That fit is not reproduced here, because it needs a package outside this library's dependencies. Its optimiser also stopped before converging, so its variance coefficients were not usable, and I did not use them. Read the convergence message before reading any coefficient. The two charts above show the clustering without a fitted model, and a rolling standard deviation is enough to act on it.

**Nearest related concept.** A **rolling standard deviation** and a GARCH model both estimate current volatility from recent data. The difference is that the rolling window gives equal weight to every bar inside it and none outside, and GARCH gives weights that fall off smoothly with age and are fitted to the data.

## 13. Is the relationship stable?

**The problem.** A single hedge ratio assumes the line of section 5.1 stayed in one place for 13 months. A **structural break** is a date at which the intercept or the slope of that line changes. If there are breaks, a spread built with one hedge ratio has no fixed level.

**Two tests.** Both start from the regression $\log \text{ELM}_t = \alpha + \beta \log \text{OAK}_t + \varepsilon_t$ fitted on all the rows.

- The **CUSUM test** adds up the residuals in time order. If $\alpha$ and $\beta$ are constant, positive and negative residuals alternate and the running sum stays near 0. After a break the residuals lean one way and the sum drifts. The statistic is the largest drift, scaled. Its 5% critical value is 1.36.
- The **Hansen test** does the same for each parameter separately: it adds up, in time order, how much each row pulls each estimate up or down. Its 5% critical value for this regression is 1.01.

The cell also fits the hedge ratio on each half of the data and on a rolling window of 20 trading days.

```python
def stability_numbers(log_elm, log_oak):
    log_elm = pd.Series(np.asarray(log_elm))
    log_oak = pd.Series(np.asarray(log_oak))
    fit = sm.OLS(log_elm.to_numpy(), sm.add_constant(log_oak.to_numpy())).fit()
    cusum_statistic = breaks_cusumolsresid(fit.resid, ddof=2)[0]
    hansen_statistic = breaks_hansen(fit)[0]
    half_point = len(log_elm) // 2
    rolling = signals.rolling_hedge_ratio(log_elm, log_oak, window=61 * 20)        # 20 trading days of 61 bars
    return {"CUSUM statistic": cusum_statistic, "Hansen statistic": hansen_statistic,
            "ratio, first half": signals.ols_hedge_ratio(log_elm.iloc[:half_point], log_oak.iloc[:half_point]),
            "ratio, second half": signals.ols_hedge_ratio(log_elm.iloc[half_point:], log_oak.iloc[half_point:]),
            "lowest 20-day ratio": rolling.min(), "highest 20-day ratio": rolling.max()}


pair_stability = stability_numbers(log_wap["ELM"], log_wap["OAK"])
display(pd.DataFrame({"the pair": pair_stability, "5% critical value": {"CUSUM statistic": 1.36, "Hansen statistic": 1.01}}).round(3))

rolling_ratio = signals.rolling_hedge_ratio(log_wap["ELM"], log_wap["OAK"], window=61 * 20)
half_point = len(log_wap) // 2
figure, axis = plt.subplots(figsize=(11, 3.4))
axis.plot(rolling_ratio.to_numpy(), linewidth=0.8, label="fitted on the last 20 trading days")
axis.axhline(johansen_ratio, color="black", linewidth=0.8, label="Johansen, all 13 months")
axis.hlines([pair_stability["ratio, first half"], pair_stability["ratio, second half"]], [0, half_point],
            [half_point, len(log_wap)], color="tab:red", linewidth=1.5, label="regression on each half")
axis.set_title("Hedge ratio on log prices over time")
axis.set_xlabel("row number")
axis.set_ylabel("hedge ratio")
axis.legend()
plt.show()
```

**How to read the output.**

- CUSUM is 25.74 against 1.36. Hansen is 278.2 against 1.01. Both reject constant parameters by a very wide margin.
- The hedge ratio is 0.830 on the first half and 0.914 on the second.
- On rolling windows of 20 trading days it ranges from 0.406 to 1.457. The chart shows it swinging between those values several times.

**What I was thinking.** Two tests rejected stable parameters with statistics 19 and 275 times their critical values, and the rolling hedge ratio moved over a range of more than 1. I concluded that the relationship has structural breaks and that a fixed hedge ratio is the wrong model. That ruled out the simplest strategy, fixed z-score bands on a fixed spread, because the level those bands sit on would be moving. The hedge ratio had to be estimated in a way that updates. This conclusion shaped all of Part 3.

**Checking the tests on a known answer.** Before believing a test on real data, run it on made-up data where the answer is known. The cell builds pairs whose hedge ratio is 0.7506 in every row and never changes. In the first three the residual has no memory. In the last three it has the same persistence as the pair's residual.

```python
residual_fit = ou.fit_ou(residual)
oak_step = log_wap["OAK"].diff().std()
planted_rows = {("the pair", ""): pair_stability}
for label, persistence in (("made up: fixed ratio, residual with no memory", 0.0),
                           ("made up: fixed ratio, residual as persistent as the pair's", residual_fit["persistence"])):
    for seed in (1, 2, 3):
        made_oak = np.log(2500) + np.cumsum(np.random.default_rng(seed).normal(0, oak_step, len(residual)))
        shock = residual.std() * np.sqrt(1 - persistence ** 2)                 # keeps the residual's overall size the same
        made_residual = ou.simulate_ou(len(residual), mean=0.0, persistence=persistence, sigma=shock, seed=seed)
        made_elm = 2.0 + johansen_ratio * made_oak + made_residual.to_numpy()  # the hedge ratio never changes
        planted_rows[(label, seed)] = stability_numbers(made_elm, made_oak)
display(pd.DataFrame(planted_rows).T.rename_axis(["series", "seed"]).round(3))
print("persistence of the pair's residual:", round(residual_fit["persistence"], 4), "| hedge ratio planted in every made-up pair:", round(johansen_ratio, 4))
```

**How to read the output.**

- **Fixed ratio, residual with no memory.** CUSUM is 0.78 to 1.14 and Hansen is 0.32 to 0.84. Both are below their critical values, as they should be for a relationship that never changes. The half-sample ratios are 0.75 to 0.76, and the rolling ratio stays between 0.73 and 0.93.
- **Fixed ratio, residual as persistent as the pair's.** CUSUM is 22.2 to 26.5 and Hansen is 239 to 459. These are the same size as the pair's 25.7 and 278, on data where the hedge ratio never changed. The half-sample ratios differ by as much as 0.15 (0.954 against 0.801), and the rolling ratio ranges from about 0.66 to 1.30.

**Looking back.** Both tests assume residuals with no memory. This residual has a persistence of 0.9985, and that alone produces statistics of this size. The made-up pairs with a fixed hedge ratio also show half-sample ratios as far apart as the pair's 0.830 and 0.914. So none of the first three numbers separates "the hedge ratio moved" from "the hedge ratio is fixed and the spread is slow". Only the rolling range is wider for the pair (0.41 to 1.46) than for the made-up pairs, and three made-up pairs are a small comparison.

The conclusion I drew may still be right, but the evidence I gave for it does not show it. With a half-life of days and 13 months of data, the two explanations look alike in every one of these numbers. The check that can separate them is whether a rule built on one period works on the next, which is where Part 3 ends.

---

**Part 3 of 4: the model and the trade (sections 14 to 17).** A hedge ratio that updates, a model of the spread, entry and exit levels, and a backtest.

## 14. A hedge ratio that updates

**Where the study stood.** At this point I summarised what I had: a one-way lead from OAK to ELM, a spread whose memory is that of an AR(1) with persistence near 1, heavy tails, volatility that clusters, and, as I read section 13, a hedge ratio that was not stable. The plan that followed was to estimate the hedge ratio so that each row uses only earlier rows, and then to model what is left over.

**The tool.** **Recursive least squares** (RLS) is a regression that is re-estimated at every row from all the rows up to that one. It does not refit from scratch: each new row adjusts the previous estimate. At each row it produces two things.

- The current estimates of the intercept and the hedge ratio.
- The **innovation**: the row's actual $\log \text{ELM}$ minus the value predicted from the previous row's estimates. It is the part of the new row that the model did not expect.

The innovation plays the role of the spread from here on. It is a residual that was never fitted with future data.

```python
recursive_fit = RecursiveLS(log_wap["ELM"].to_numpy(), sm.add_constant(log_wap["OAK"].to_numpy())).fit()

model = long_quotes.copy()
model["intercept"] = recursive_fit.filtered_state[0]          # the estimate after seeing each row
model["hedge_ratio"] = recursive_fit.filtered_state[1]
model["innovation"] = recursive_fit.resid                     # each row's surprise, measured before the update
model["log_elm"] = log_wap["ELM"]
model["log_oak"] = log_wap["OAK"]

predicted = model["intercept"].shift(1) + model["hedge_ratio"].shift(1) * model["log_oak"]
print("innovation equals log ELM minus the prediction from the previous row's estimates:",
      bool(np.allclose((model["log_elm"] - predicted).iloc[2:], model["innovation"].iloc[2:])))
display(model[["log_elm", "log_oak", "intercept", "hedge_ratio", "innovation"]].iloc[[0, 1, 2, 10, 100, 1000, 5000, 10000, -1]].round(5))
```

**The code, line by line.**

- `RecursiveLS(y, X).fit()` runs the recursion. `sm.add_constant` adds the column of ones that gives the regression its intercept.
- `filtered_state` holds the estimates after each row: row 0 of it is the intercept and row 1 is the hedge ratio.
- `resid` is the innovation of each row.
- `model` is one table with the cleaned quotes, the log prices, the two estimates and the innovation. Part 3 works from this table.
- The printed check rebuilds the innovation from the previous row's estimates with `shift(1)` and compares.

**How to read the output.**

- The check prints `True`. The innovation at a row uses the estimates from the row before it, so it contains no look-ahead.
- Row 0 has an innovation of 7.87478, which is $\log \text{ELM}$ itself, because nothing had been estimated yet, so the prediction was 0. It is a start-up value and not a spread.
- The hedge ratio starts far from its later values (0.53 after two rows), is 0.87 after 100 rows and 1.08 after 1,000, and then settles: 0.834 at row 10,000 and 0.840 at the last row.

**What I was thinking.** The standard tool for tracking a quantity that changes over time and is seen only through noisy data is the Kalman filter. I treated the intercept and the hedge ratio as the hidden quantities and each row's $\log \text{ELM}$ as the noisy observation, and used the recursive regression as the filter. The result looked like what I needed: a hedge ratio that settled around 0.83 to 0.84, and an innovation that moves around 0. A series that moves around a level is what an OU model needs.

**Nearest related concept.** The **Kalman filter** of lecture A5 uses the same update at each row. The difference is one setting. Lecture A5 lets the intercept and the hedge ratio drift a little at every row, which makes the filter gradually forget old rows. Recursive least squares is the same filter with that drift set to zero: every past row counts equally, for ever.

The next cell compares three hedge ratios that each use past rows only: recursive least squares, the Kalman filter of lecture A5 with a small drift, and a regression on the last 20 trading days.

```python
kalman_fit = kalman.kalman_hedge_ratio(log_wap["ELM"], log_wap["OAK"], delta=1e-6, observation_noise=float(residual.var()))

figure, (ratio_axis, innovation_axis) = plt.subplots(1, 2, figsize=(13, 3.8))
skip = 200                                                     # the first rows are the filters settling
row_numbers = np.arange(len(model))
ratio_axis.plot(row_numbers[skip:], model["hedge_ratio"].to_numpy()[skip:], label="recursive least squares", linewidth=1.2)
ratio_axis.plot(row_numbers[skip:], kalman_fit["hedge_ratio"].to_numpy()[skip:], label="Kalman filter with drift", linewidth=0.8)
ratio_axis.plot(row_numbers, rolling_ratio.to_numpy(), label="regression on the last 20 trading days", linewidth=0.6, alpha=0.7)
ratio_axis.set_ylim(0.3, 1.6)
ratio_axis.set_title("Three hedge ratios that use past rows only")
ratio_axis.set_xlabel("row number")
ratio_axis.set_ylabel("hedge ratio")
ratio_axis.legend()

innovation_axis.plot(row_numbers[skip:], model["innovation"].to_numpy()[skip:], linewidth=0.7, label="recursive least squares")
innovation_axis.plot(row_numbers[skip:], kalman_fit["spread"].to_numpy()[skip:], linewidth=0.5, alpha=0.8, label="Kalman filter with drift")
innovation_axis.axhline(0, color="black", linewidth=0.6)
innovation_axis.set_title("Innovation of each filter")
innovation_axis.set_xlabel("row number")
innovation_axis.set_ylabel("log units")
innovation_axis.legend()
plt.tight_layout()
plt.show()

filter_rows = {}
for filter_name, ratio_path, innovation_path in (("recursive least squares", model["hedge_ratio"], model["innovation"]),
                                                 ("Kalman filter with drift", kalman_fit["hedge_ratio"], kalman_fit["spread"])):
    innovation_fit = ou.fit_ou(innovation_path.iloc[skip:])
    filter_rows[filter_name] = {"hedge ratio at the last row": ratio_path.iloc[-1],
                                "standard deviation of the innovation": innovation_path.iloc[skip:].std(),
                                "persistence of the innovation": innovation_fit["persistence"],
                                "half-life of the innovation in bars": innovation_fit["half_life"]}
display(pd.DataFrame(filter_rows).T.round(4))
late_ratio = model["hedge_ratio"].iloc[int(len(model) * 0.7):]
print("recursive hedge ratio over the last 30% of rows: from", round(late_ratio.min(), 4), "to", round(late_ratio.max(), 4),
      "| regression hedge ratio on all the log prices:", round(signals.ols_hedge_ratio(log_wap["ELM"], log_wap["OAK"]), 4))

recursive_fit.plot_cusum(figsize=(9, 3.2))
plt.title("CUSUM of the recursive residuals, with its 5% bounds")
plt.xlabel("row number")
plt.show()
```

**How to read the output.**

- **Left chart.** The rolling regression swings between about 0.4 and 1.45. The recursive estimate (thick line) moves in the first few thousand rows and is then almost flat. Over the last 30% of the rows it stays between 0.8242 and 0.8463, and it ends at 0.8400, which is the regression hedge ratio on all the log prices.
- **Right chart and table.** The recursive innovation has a standard deviation of 0.0106 and a persistence of 0.9988, a half-life of 581 bars. The innovation of the filter with drift has a standard deviation of 0.0006 and a half-life of about 1 bar.
- **Bottom chart.** This is the CUSUM of the recursive innovations with its 5% bounds. It is far outside the bounds for most of the sample. Section 13 showed what that is worth here: a slow residual produces this picture with a fixed hedge ratio too.

**Looking back.**

- With no drift, each new row moves the estimate by less and less. After 12,000 rows the recursive hedge ratio is, in practice, the fixed regression ratio. In the last 30% of the data, which becomes the test period, the "updating" hedge ratio moves by 0.02. Section 13 argued against a fixed hedge ratio, and this section then used one.
- The filter with drift shows the opposite case. Its prediction follows $\log \text{ELM}$ so closely that its innovation has no memory and is about a twentieth of the size. There is no slow spread left to trade.
- So the amount of drift is a modelling choice, and it decides whether a tradable spread exists at all. With none, the spread is the slow regression residual. With a little, there is none. Picking recursive least squares made that choice without it ever being stated.

## 15. A model of the spread: fitting an OU process

**The problem.** Entry and exit levels need a model of how the innovation moves: where it returns to, how fast, and how noisy it is.

**The model.** The **Ornstein-Uhlenbeck (OU) process** of lecture 04, written in continuous time:

$$dX_t = \kappa (\mu - X_t)\, dt + \sigma\, dW_t$$

| Symbol | Name | Meaning |
|---|---|---|
| $X_t$ | the spread | Here the innovation at time $t$. |
| $\mu$ | long-run mean | The level the spread returns to. |
| $\kappa$ | reversion speed | The share of the distance to $\mu$ that is closed per unit of time. A larger value is a faster return. |
| $\sigma$ | volatility | The size of the random part per square root of a unit of time. |
| $dW_t$ | the random shock | A normal draw with variance $dt$, independent from one moment to the next. |

**Nearest related concept.** The AR(1) of section 6, $s_t = \mu + \phi (s_{t-1} - \mu) + \varepsilon_t$, is the same process observed once per bar. With bars of length $\Delta t$ the two are linked by $\phi = e^{-\kappa \Delta t}$. The difference is the unit: $\phi$ is per bar and changes if the bar length changes, and $\kappa$ is per year and does not.

**Two more formulas.**

- The half-life is $\ln 2 / \kappa$.
- The **long-run standard deviation**, the typical distance of the spread from $\mu$, is $\sigma / \sqrt{2 \kappa}$.

**Train and test.** From here on everything that is fitted uses the first 70% of the rows, the **train** period. The last 30%, the **test** period, is kept for one run of the finished rule in section 17 (lecture 07).

```python
split_row = int(len(model) * 0.7)
train = model.iloc[1:split_row]                                # row 0 is the filter's first guess, not a spread
test = model.iloc[split_row:]

bars_per_year = 252 * 61                                       # 252 trading days of about 61 five-minute bars
bar_years = 1 / bars_per_year                                  # the length of one bar in years
train_fit = ou.fit_ou(train["innovation"])
long_run_mean = train_fit["mean"]
reversion_speed = -np.log(train_fit["persistence"]) / bar_years
volatility = train_fit["sigma"] * np.sqrt(2 * reversion_speed / (1 - train_fit["persistence"] ** 2))
equilibrium_std = volatility / np.sqrt(2 * reversion_speed)

display(pd.DataFrame({"from": [train.index[0], test.index[0]], "to": [train.index[-1], test.index[-1]],
                      "rows": [len(train), len(test)]}, index=["train", "test"]))
ou_table = pd.DataFrame({"value": [train_fit["persistence"], train_fit["half_life"], train_fit["half_life"] / 61,
                                   long_run_mean, reversion_speed, volatility, equilibrium_std, train_fit["equilibrium_std"],
                                   np.log(2) / reversion_speed * 252]},
                        index=["persistence per bar", "half-life in bars", "half-life in trading days", "long-run mean",
                               "reversion speed per year", "volatility per square-root year",
                               "long-run standard deviation, from speed and volatility",
                               "long-run standard deviation, from fit_ou", "half-life in trading days, from the speed"])
display(ou_table.round(5))
print("first innovation:", round(model["innovation"].iloc[0], 4), "| the next three:", model["innovation"].iloc[1:4].round(6).tolist())
```

**The code, line by line.**

- `model.iloc[1:split_row]` is the train period without row 0, the start-up value of section 14.
- Time is measured in years. A year has 252 trading days of about 61 five-minute bars (17,070 rows over 280 days), so one bar is $1 / (252 \times 61)$ years.
- `ou.fit_ou` regresses each innovation on the one before it and returns the persistence $\phi$, the mean $\mu$ and the standard deviation of the shock per bar. For an OU process observed at equal steps this regression is the maximum-likelihood fit.
- `reversion_speed` is $\kappa = -\ln \phi / \Delta t$. `volatility` converts the per-bar shock into $\sigma$ per square-root year.

**How to read the output.**

- Train is 11,948 rows from 2023-02-13 to 2023-11-27. Test is 5,121 rows from 2023-11-27 to 2024-03-28.
- The persistence is 0.99847 per bar and the half-life is 452.9 bars, which is 7.4 trading days. The same half-life comes out of $\ln 2 / \kappa$, which checks the conversion.
- The long-run mean is 0.00686, the reversion speed 23.5 per year and the volatility 0.0637.
- The long-run standard deviation is 0.00929, the same from $\sigma / \sqrt{2\kappa}$ and from `fit_ou`. A typical deviation is ELM about 0.9% away from the level the model expects.
- The first innovation is 7.8748 and the next three are below 0.001 in size. Left in, the first value would dominate the fit.

**What I was thinking.** Four things pointed to the OU process. The PACF of section 10 said one lag is enough. The persistence near 1 on 5-minute data said continuous time. Its three parameters each have a direct trading meaning: where the spread goes back to, how fast, and how noisy the path is. And for an OU process the best entry and exit levels can be computed, which is the next section. I fitted on the first 70% only, so that the last 30% could answer whether any of this holds on new data. I dropped the first innovation after my first fit ran to the edge of its allowed range: one start-up value of 7.87 in a series whose standard deviation is 0.01 was the whole fit.

**Looking back.**

- The filter needs more than one row to settle. The hedge ratio was still 1.08 at row 1,000, and those early innovations are in the fit.
- The fit treats the step from the last bar of one day to the first bar of the next as one 5-minute step. Section 5 showed what closed nights do to a volatility estimate.
- The test period is 84 trading days. With a half-life of 7.4 days that is about 11 half-lives, so the test can contain only a handful of full swings of the spread. That limits what section 17 can show before it is run.

## 16. Entry and exit levels from optimal stopping

**The problem.** A common rule enters when the spread is 2 standard deviations from its mean and exits at the mean. The 2 is a guess, while for an OU process the levels can be computed.

**The idea.** **Optimal stopping** is the problem of choosing when to take an action whose payoff depends on a random process, so as to make the expected payoff as large as possible. Here there are two actions. Holding the spread, choose the level $b$ at which to sell. Before that, choose the level $d$ at which to buy. Waiting for a higher $b$ earns more per trade, takes longer, and may not happen.

**The inputs.**

| Symbol | Meaning | Value used |
|---|---|---|
| $\kappa, \mu, \sigma$ | The OU parameters of section 15 | fitted on train |
| $c$ | The cost of one trade, in the units of the spread | measured from the quotes, below |
| $r$ | The **discount rate**: how much less a payoff is worth for each unit of time spent waiting for it | 10 per year |

**The solution.** It is from Leung and Li (2015), "Optimal mean reversion trading with transaction costs and stop-loss exit". Define

$$F(x) = \int_0^\infty u^{\,r/\kappa - 1}\, e^{\sqrt{2\kappa/\sigma^2}\,(x - \mu)\,u \,-\, u^2/2}\, du$$

and $G(x)$, the same integral with a minus sign in front of the square root. $F$ measures the value today of a payoff collected when the spread rises to a higher level, and $G$ the same for a fall to a lower level.

- The exit level $b$ solves $F(b) = (b - c)\, F'(b)$.
- The value of holding the spread at level $x$ below $b$ is $V(x) = (b - c)\, F(x) / F(b)$.
- The entry level $d$ solves $G(d)\,\big(V'(d) - 1\big) = G'(d)\,\big(V(d) - d - c\big)$.

Each equation says the same thing at its own level: acting now is worth exactly as much as waiting.

**The cost.** The innovation is computed from WAP prices. A trade happens at the quotes. To buy the spread you pay ELM's ask and receive OAK's bid, which is a worse spread than the innovation shows. The cost is the average of that difference over the train period.

```python
buy_spread = np.log(train["ELM_ASK"]) - (train["intercept"] + train["hedge_ratio"] * np.log(train["OAK_BID"]))
sell_spread = np.log(train["ELM_BID"]) - (train["intercept"] + train["hedge_ratio"] * np.log(train["OAK_ASK"]))
buy_cost = (buy_spread - train["innovation"]).mean()          # how far above the innovation a buyer pays, on average
sell_cost = (train["innovation"] - sell_spread).mean()        # how far below the innovation a seller receives
cost = (buy_cost + sell_cost) / 2
print("cost of buying the spread:", round(buy_cost, 6), "| of selling it:", round(sell_cost, 6), "| average used:", round(cost, 6),
      "| as a share of the long-run standard deviation:", round(cost / equilibrium_std, 4))
```

**How to read the output.** Buying the spread costs 0.000102 more than the innovation shows, and selling it gives 0.000105 less. The average, 0.000103, is the cost $c$. It is 1.1% of the long-run standard deviation, so one trade costs little compared with a typical swing of the spread.

```python
class OptimalStopping:
    # Entry and exit levels for a spread that follows an OU process, given a cost and a discount rate.

    def __init__(self, reversion_speed, long_run_mean, volatility, discount_rate, cost):
        self.reversion_speed = reversion_speed
        self.long_run_mean = long_run_mean
        self.volatility = volatility
        self.discount_rate = discount_rate
        self.cost = cost
        self.scale = np.sqrt(2 * reversion_speed / volatility ** 2)       # turns a distance from the mean into standard deviations
        self.equilibrium_std = volatility / np.sqrt(2 * reversion_speed)

    def weight(self, level, direction, slope=False):
        # direction +1: the value of waiting for the spread to rise to a level. direction -1: to fall to it.
        power = self.discount_rate / self.reversion_speed - 1

        def integrand(point):
            value = point ** power * np.exp(direction * self.scale * (level - self.long_run_mean) * point - point ** 2 / 2)
            return value * direction * self.scale * point if slope else value

        return quad(integrand, 0, np.inf)[0]

    def exit_level(self):
        # The level where selling now is worth the same as waiting for a higher one.
        def gap(level):
            return abs(self.weight(level, +1) - (level - self.cost) * self.weight(level, +1, slope=True))

        upper = self.long_run_mean + 5 * self.equilibrium_std
        return minimize_scalar(gap, bounds=(self.long_run_mean, upper), method="bounded").x

    def entry_level(self, exit_level):
        # The level where buying now is worth the same as waiting for a lower one.
        exit_weight = self.weight(exit_level, +1)

        def gap(level):
            holding_value = (exit_level - self.cost) * self.weight(level, +1) / exit_weight
            holding_slope = (exit_level - self.cost) * self.weight(level, +1, slope=True) / exit_weight
            return abs(self.weight(level, -1) * (holding_slope - 1)
                       - self.weight(level, -1, slope=True) * (holding_value - level - self.cost))

        lower = self.long_run_mean - 5 * self.equilibrium_std
        return minimize_scalar(gap, bounds=(lower, self.long_run_mean), method="bounded").x


def trading_levels(discount_rate):
    stopping = OptimalStopping(reversion_speed, long_run_mean, volatility, discount_rate, cost)
    long_exit = stopping.exit_level()
    long_entry = stopping.entry_level(long_exit)
    return {"long entry": long_entry, "long exit": long_exit,
            "short entry": 2 * long_run_mean - long_entry, "short exit": 2 * long_run_mean - long_exit}


levels = trading_levels(discount_rate=10)
level_table = pd.DataFrame({"level": levels})
level_table["standard deviations from the mean"] = (level_table["level"] - long_run_mean) / equilibrium_std
display(level_table.round(5))
```

**The code, part by part.**

- `weight(level, direction)` is $F$ when `direction` is $+1$ and $G$ when it is $-1$. With `slope=True` it returns the derivative. `quad` from scipy computes the integral numerically.
- `exit_level` finds $b$. It defines `gap` as the distance between the two sides of the exit equation and uses `minimize_scalar` to find the level where the gap is smallest, searching between the mean and 5 long-run standard deviations above it.
- `entry_level` does the same for $d$, searching between 5 long-run standard deviations below the mean and the mean.
- `trading_levels` returns four levels. The two short levels are the long levels mirrored about the mean: sell the spread when it is as far above the mean as the long entry is below it.

**How to read the output.**

- **Long entry** at $-0.00274$, which is 1.03 long-run standard deviations below the mean. **Long exit** at 0.01378, which is 0.74 above the mean.
- The exit is not at the mean. With these inputs it pays to hold a long position until the spread is well above the mean.
- **Short entry** at 0.01646 and **short exit** at $-0.00006$, by the mirror rule.

```python
figure, axis = plt.subplots(figsize=(12, 3.8))
axis.plot(np.arange(1, len(model)), model["innovation"].to_numpy()[1:], linewidth=0.6, color="tab:blue")
axis.axvline(split_row, color="black", linestyle="--", linewidth=0.8)
axis.axhline(long_run_mean, color="black", linewidth=0.8, label="long-run mean (train)")
for name, colour, style in (("long entry", "tab:green", "-"), ("long exit", "tab:green", ":"),
                            ("short entry", "tab:red", "-"), ("short exit", "tab:red", ":")):
    axis.axhline(levels[name], color=colour, linestyle=style, linewidth=1.2, label=name)
axis.set_title("Innovation with the four levels (dashed vertical line: train ends, test begins)")
axis.set_xlabel("row number")
axis.set_ylabel("log units")
axis.legend(ncol=5, fontsize=8, loc="upper center")
plt.show()

rate_rows = {}
for discount_rate in (1, 10, 50, 200):
    rate_levels = trading_levels(discount_rate)
    rate_rows[discount_rate] = {name: (level - long_run_mean) / equilibrium_std for name, level in rate_levels.items()}
display(pd.DataFrame(rate_rows).T.rename_axis("discount rate per year").round(2))

flipped = OptimalStopping(reversion_speed, -long_run_mean, volatility, 10, cost)      # the same problem for minus the spread
flipped_exit = flipped.exit_level()
flipped_entry = flipped.entry_level(flipped_exit)
display(pd.DataFrame({"mirrored about the mean": [levels["short entry"], levels["short exit"]],
                      "solved on minus the spread": [-flipped_entry, -flipped_exit]},
                     index=["short entry", "short exit"]).round(5))
```

**How to read the output.**

- **The chart.** It shows the innovation over all rows with the four levels, which were computed from the rows left of the dashed line. In the train period the spread crosses the entry levels a handful of times. In the test period it spends most of its time below the train mean.
- **The discount rate table.** Each row gives the four levels, in long-run standard deviations from the mean, for one discount rate. At 1 per year the rule enters 1.70 away and exits 1.79 on the other side. At 10 it enters 1.03 away and exits 0.74 on the other side. At 50 and 200 it exits at the mean.
- **The last table.** The short levels found by solving the same problem for minus the spread are 0.01238 and $-0.00773$, where the mirror rule gives 0.01646 and $-0.00006$.

**What I was thinking.** A band at 2 standard deviations is a habit and not a result. With a fitted OU process the trade-off between a better level and a longer wait can be computed, so I computed it. I measured the cost from the quotes and did not assume one, because the cost decides how far from the mean it is worth entering. The discount rate of 10 is not an interest rate. I set it high on purpose as a penalty for waiting, so that the rule would prefer trades that complete within the data over trades that are better on paper and rarely happen. For the short side I mirrored the long levels about the mean.

**Looking back.**

- The discount rate moves the exit from 1.79 standard deviations beyond the mean to the mean itself. It is the main setting of the rule, and nothing in the data says what it should be. A setting like that should be reported with its sensitivity, as in the table, and chosen on the train period by a stated method (lecture 07).
- The payoff in this problem is the level of the spread: selling at $b$ is worth $b - c$. That is right when the spread is the cash value of a portfolio. The innovation is not: it has an intercept removed, so its zero is arbitrary. The levels depend on where that zero sits, and this is why solving for the short side directly gives different levels from the mirror rule. The two short entries differ by 0.004, which is 0.44 long-run standard deviations.

## 17. A backtest that trades at the quotes

**The problem.** Do the levels make money on the test period, when every trade happens at a quoted price and for no more than the quoted size?

**The tool.** An **event-driven backtest** goes through the rows one at a time, keeps the state of the account (cash and positions), and decides at each row what to do with that row's quotes.

**Nearest related concept.** The **vectorised backtest** of lecture 06 multiplies a column of positions by a column of price changes. Both compute the same profit for the same trades. The difference is that a loop can use information a column formula cannot use easily: buy at the ask and sell at the bid, trade no more than the size on offer, and skip an exit when the quotes are too small to take the whole position.

**The rules.**

| Situation | Action |
|---|---|
| No position, innovation below the long entry | Buy ELM at its ask and sell `hedge_ratio` units of OAK per unit of ELM at its bid. The size is the largest whole number of ELM units that both quotes can fill. |
| No position, innovation above the short entry | The opposite: sell ELM at its bid, buy OAK at its ask. |
| Long, innovation above the long exit | Close both legs at the quotes, only if the quoted sizes cover the whole position. |
| Short, innovation below the short exit | The same for a short. |

One position at a time. Equity at each row is cash plus the open position valued at the mids.

```python
def run_quote_backtest(frame, levels):
    elm_position = 0.0                                         # units of ELM held, negative when short
    oak_position = 0.0
    cash = 0.0
    cash_before_entry = 0.0
    trades = []
    equity = []
    for row in frame.itertuples():
        if elm_position == 0:
            if row.innovation < levels["long entry"]:
                # buy ELM at its ask, sell hedge_ratio units of OAK at its bid, as many as both quotes allow
                size = np.floor(min(row.ELM_ASK_VOL, row.OAK_BID_VOL / row.hedge_ratio))
                if size >= 1:
                    cash_before_entry, entry_time = cash, row.Index
                    elm_position, oak_position = size, -size * row.hedge_ratio
                    cash += -size * row.ELM_ASK + size * row.hedge_ratio * row.OAK_BID
            elif row.innovation > levels["short entry"]:
                size = np.floor(min(row.ELM_BID_VOL, row.OAK_ASK_VOL / row.hedge_ratio))
                if size >= 1:
                    cash_before_entry, entry_time = cash, row.Index
                    elm_position, oak_position = -size, size * row.hedge_ratio
                    cash += size * row.ELM_BID - size * row.hedge_ratio * row.OAK_ASK
        elif elm_position > 0 and row.innovation > levels["long exit"]:
            if row.ELM_BID_VOL >= elm_position and row.OAK_ASK_VOL >= -oak_position:      # only if the quotes can take it all
                cash += elm_position * row.ELM_BID + oak_position * row.OAK_ASK
                trades.append({"entry": entry_time, "exit": row.Index, "side": "long", "ELM units": elm_position,
                               "profit": cash - cash_before_entry})
                elm_position = oak_position = 0.0
        elif elm_position < 0 and row.innovation < levels["short exit"]:
            if row.ELM_ASK_VOL >= -elm_position and row.OAK_BID_VOL >= oak_position:
                cash += elm_position * row.ELM_ASK + oak_position * row.OAK_BID
                trades.append({"entry": entry_time, "exit": row.Index, "side": "short", "ELM units": -elm_position,
                               "profit": cash - cash_before_entry})
                elm_position = oak_position = 0.0
        elm_mid = (row.ELM_BID + row.ELM_ASK) / 2
        oak_mid = (row.OAK_BID + row.OAK_ASK) / 2
        equity.append(cash + elm_position * elm_mid + oak_position * oak_mid)            # open positions valued at the mids
    trade_table = pd.DataFrame(trades, columns=["entry", "exit", "side", "ELM units", "profit"])
    open_since = entry_time if elm_position != 0 else None
    return trade_table, pd.Series(equity, index=frame.index), elm_position, open_since


result_rows = {}
results = {}
for period_name, period in (("train (levels were fitted here)", train), ("test (not used for fitting)", test)):
    trade_table, equity, open_position, open_since = run_quote_backtest(period, levels)
    results[period_name] = (trade_table, equity, open_since)
    result_rows[period_name] = {
        "closed trades": len(trade_table), "winning trades": int((trade_table["profit"] > 0).sum()),
        "profit of closed trades": trade_table["profit"].sum(), "ELM units still open at the end": open_position,
        "equity at the end, open position at mids": equity.iloc[-1], "lowest equity on the way": equity.min(),
    }
display(pd.DataFrame(result_rows).T.round(1))
test_trades, test_equity, test_open_since = results["test (not used for fitting)"]
display(test_trades.round({"profit": 1}))

print("profit of the closed test trades:", round(test_trades["profit"].sum(), 1), "| equity at the end:", round(test_equity.iloc[-1], 1),
      "| the open position is worth:", round(test_equity.iloc[-1] - test_trades["profit"].sum(), 1), "| opened:", test_open_since)
print("trading days in the test period:", test.index.normalize().nunique(), "| mean of the innovation in train:",
      round(train["innovation"].mean(), 5), "| in test:", round(test["innovation"].mean(), 5))
```

**The code, part by part.**

- `frame.itertuples()` yields one row at a time. `row.ELM_ASK` is that row's ELM ask, and `row.Index` is its timestamp.
- **Entry.** `size` is the smaller of ELM's quoted size and OAK's quoted size divided by the hedge ratio, rounded down. Cash falls by what is paid for ELM and rises by what is received for OAK.
- **Exit.** The `if` on the quoted sizes skips the exit when either quote is too small. The profit of the trade is the cash now minus the cash before the entry.
- **Equity.** It is appended at every row, whether or not anything traded.
- The function returns the table of closed trades, the equity series, the open position and the time it was opened.

**How to read the output.**

- **Train.** There are 6 closed trades, 5 of them winners, with a profit of 627.0. These levels were fitted on these rows, so this row is not evidence.
- **Test.** There are 2 closed trades, both winners, with a profit of 266.8. One unit is still open at the end and is worth $-18.9$ at the mids, so equity ends at 248.0. The lowest equity on the way was $-142.7$.
- **The two trades.** A long of 3 units from 2023-11-27 to 2024-02-01, profit 142.2. A short of 3 units from 2024-02-01 to 2024-02-21, profit 124.6. A third position was opened on 2024-02-21 and never reached its exit.
- The mean of the innovation is 0.00687 in train and $-0.00315$ in test. The level the rule expects the spread to return to is not the level it moved around in the test period.

```python
figure, (signal_axis, equity_axis) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
test_rows = np.arange(len(test))
signal_axis.plot(test_rows, test["innovation"].to_numpy(), linewidth=0.7)
for name, colour, style in (("long entry", "tab:green", "-"), ("long exit", "tab:green", ":"),
                            ("short entry", "tab:red", "-"), ("short exit", "tab:red", ":")):
    signal_axis.axhline(levels[name], color=colour, linestyle=style, linewidth=1.0, label=name)
for trade in test_trades.itertuples():
    signal_axis.axvspan(test.index.get_loc(trade.entry), test.index.get_loc(trade.exit),
                        color="tab:green" if trade.side == "long" else "tab:red", alpha=0.12)
signal_axis.axvspan(test.index.get_loc(test_open_since), len(test), color="grey", alpha=0.15)
signal_axis.set_title("Test period: innovation, levels, closed trades (green and red) and the open position (grey)")
signal_axis.set_ylabel("log units")
signal_axis.legend(ncol=4, fontsize=8)
equity_axis.plot(test_rows, test_equity.to_numpy(), linewidth=0.9)
equity_axis.axhline(0, color="black", linewidth=0.6)
equity_axis.set_title("Test period: equity, with open positions valued at the mids")
equity_axis.set_xlabel("row number in the test period")
equity_axis.set_ylabel("price units")
plt.tight_layout()
plt.show()

rate_results = {}
for discount_rate in (1, 10, 50, 200):
    rate_trades, rate_equity, rate_open, _ = run_quote_backtest(test, trading_levels(discount_rate))
    rate_results[discount_rate] = {"closed trades": len(rate_trades), "winning trades": int((rate_trades["profit"] > 0).sum()),
                                   "profit of closed trades": rate_trades["profit"].sum(),
                                   "ELM units still open": rate_open, "equity at the end": rate_equity.iloc[-1]}
display(pd.DataFrame(rate_results).T.rename_axis("discount rate per year").round(1))
```

**How to read the charts.**

- **Top.** The long (green) was entered on the first day of the test and held for more than two months. The spread first fell to about $-0.02$ before turning. The short (red) lasted three weeks. The grey stretch is the position that is still open: the spread fell below the long entry and stayed there.
- **Bottom.** Equity was negative for the first 1,800 rows, about 30 trading days, and reached $-142.7$ on a position of 3 units before the first trade made anything.
- **The table.** The same backtest on the test period with levels from four discount rates. The profit of closed trades is 668.9, 266.8, 131.4 and 248.5, from 2 or 3 trades.

**What I was thinking.** I kept the backtester trivial on purpose. One question mattered: do levels fitted on the first 70% make money on the last 30%, when every fill is at the quoted bid or ask and no larger than the quoted size? Capping the size at the displayed quantity meant the result could not come from trading amounts the market never offered. The answer was yes. It was profitable out of sample and every closed trade was a winner, and I reported it that way.

**Looking back.**

- **Two closed trades.** A win rate from two trades is not a measurement, and neither is any ratio of return to risk. Section 15 said in advance that 84 trading days hold only a handful of swings.
- **The open position and the drawdown.** The rule has no stop. A position that is 142.7 under water for 30 trading days is the tail risk of section 11.3 with nothing in the rule to limit it, and the last position is still losing when the data ends. Counting only closed trades leaves both out.
- **The level moved.** The test-period mean is 1.08 long-run standard deviations below the train mean. A rule built on a fixed long-run mean depends on that mean holding, and here it did not.
- **The same row for the signal and the fill.** The loop decides on a row's quotes and trades at those quotes. That assumes an order reaches the market before the quote changes.
- **The hedge ratio as a number of units.** The hedge ratio was fitted on log prices, so it relates percentage moves. The backtest uses it as units of OAK per unit of ELM. That is close to right here only because the two prices are nearly equal, about 2,544 and 2,550 on average. In general the number of units is the log-price hedge ratio times the ELM price divided by the OAK price.
- **The sensitivity table.** The profit is positive at all four discount rates, which is better than a result that exists at one setting. It also ranges over a factor of 5 on 2 or 3 trades.

---

**Part 4 of 4: judging the work (sections 18 and 19).**

## 18. Does it survive? Other bar lengths and another period

**The problem.** Every number in Part 2 was fitted and tested on the same 13 months. Two cheap checks were missing from my study. They are the first things a reviewer asks for, and each takes a few lines. Both ask an earlier question again in a way that was not tuned.

### 18.1 Another bar length

The 5-minute bar was a choice. Taking every 2nd, 6th or 12th row of the same file gives 10, 30 and 60-minute bars. If the relationship is a fact about the two assets, the answer should not depend on that choice.

```python
bar_rows = []
for step, label in ((1, "5 minutes"), (2, "10 minutes"), (6, "30 minutes"), (12, "60 minutes")):
    bars = long_mids.iloc[::step]
    result = stats_tests.engle_granger_test(bars["ELM"], bars["OAK"])
    bar_spread = signals.make_spread(bars["ELM"], bars["OAK"], result["hedge_ratio"])
    bar_rows.append({
        "bar length": label, "rows": len(bars), "hedge ratio": result["hedge_ratio"],
        "Engle-Granger p_value": result["p_value"], "passes at 5%": bool(result["rejects_null"]),
        "half-life in trading hours": ou.half_life(bar_spread) * step * 5 / 60,
    })
display(pd.DataFrame(bar_rows).set_index("bar length").round(4))
```

**How to read the output.**

- The hedge ratio is 0.837 at every bar length, and the half-life is between 44 and 48 trading hours. Those two numbers are stable.
- The Engle-Granger p-value is 0.0641, 0.0452, 0.0165 and 0.0420. Three bar lengths pass at 5% and one does not.
- This is what a borderline result looks like. The data is the same 13 months each time, and the verdict depends on which rows are kept.

**What to look for.** A verdict that flips with a reasonable change of setup. If you had tried only 30-minute bars you would have reported "cointegrated, p-value 0.017". Trying four and reporting the best one is the multiple-testing problem of lecture 02c. Report all four.

### 18.2 Another period

Split the 13 months in two. Fit the hedge ratio on the first half only. Then look at the second half, which the fit never saw. Data used to fit is called **in-sample**. Data kept aside is called **out-of-sample** (lecture 07).

```python
half_point = len(long_mids) // 2
first_half = long_mids.iloc[:half_point]
second_half = long_mids.iloc[half_point:]

first_ratio = signals.ols_hedge_ratio(first_half["ELM"], first_half["OAK"])
second_ratio = signals.ols_hedge_ratio(second_half["ELM"], second_half["OAK"])
held_out_spread = signals.make_spread(second_half["ELM"], second_half["OAK"], first_ratio)

half_table = pd.DataFrame({
    "from": [first_half.index[0], second_half.index[0]],
    "to": [first_half.index[-1], second_half.index[-1]],
    "hedge ratio fitted here": [first_ratio, second_ratio],
    "Engle-Granger p_value here": [stats_tests.engle_granger_test(first_half["ELM"], first_half["OAK"])["p_value"],
                                   stats_tests.engle_granger_test(second_half["ELM"], second_half["OAK"])["p_value"]],
}, index=["first half", "second half"])
display(half_table.round({"hedge ratio fitted here": 4, "Engle-Granger p_value here": 4}))
print("ADF p-value of the second-half spread built with the first-half hedge ratio:",
      round(stats_tests.adf_test(held_out_spread)["p_value"], 4))

mids_rolling_ratio = signals.rolling_hedge_ratio(long_mids["ELM"], long_mids["OAK"], window=62 * 20)
print("hedge ratio on the mids fitted on a rolling 20 trading days: from", round(mids_rolling_ratio.min(), 2), "to", round(mids_rolling_ratio.max(), 2))

first_spread = signals.make_spread(first_half["ELM"], first_half["OAK"], first_ratio)
figure, held_axis = plt.subplots(figsize=(11, 3.4))
held_axis.plot(np.arange(half_point), first_spread.to_numpy(), linewidth=0.7, label="first half (fitted)")
held_axis.plot(np.arange(half_point, len(long_mids)), held_out_spread.to_numpy(), linewidth=0.7, label="second half (not fitted)")
held_axis.axhline(first_spread.mean(), color="black", linewidth=0.8, label="first-half level")
held_axis.set_title("Spread built with the first-half hedge ratio")
held_axis.set_xlabel("row number")
held_axis.set_ylabel("price units")
held_axis.legend()
plt.show()
```

**How to read the output.**

- The hedge ratio fitted on the first half of the mids is 0.828. On the second half it is 0.912.
- Neither half passes Engle-Granger on its own: the p-values are 0.1820 and 0.6648.
- The out-of-sample check is the printed line. The second-half spread built with the first-half hedge ratio has an ADF p-value of 0.2712. Plain ADF is the right test here, because the hedge ratio was not fitted on this data. It finds no evidence of a return to a level.
- On a rolling 20 trading days the hedge ratio on the mids moves between 0.40 and 1.45, as it did on log prices in section 13.
- The chart: in the second half the spread spends long stretches far above the first-half level and does not settle around it.

**What it means.** The two assets move together bar by bar (correlation 0.92 at 10 seconds). A spread with one hedge ratio, fitted once, does not hold its level on the next period. Section 13 could not say whether that is a moving hedge ratio or a slow spread. For a rule with a fixed level the difference does not matter: either way the level it was fitted on is not the level it meets.

**Common mistakes.** Fitting the hedge ratio on all the data and then "backtesting" on the same data. Splitting the data at random rows, which puts future rows in the fitting set (lecture 07). Looking at the second half, adjusting the method, and still calling the second half out-of-sample.

## 19. What a researcher concludes

**The problem.** A study ends with a decision and the evidence for it, including the evidence against.

### 19.1 The findings

| Question | Finding | Evidence | Section |
|---|---|---|---|
| Is the data usable? | Yes, after three fixes | Two sessions a day with closed hours between them. 174 locked rows dropped. Frozen sessions dropped: 1 of 10 in the 10-second file and 267 of 819 in the 5-minute file, mostly weekends. | 3, 4 |
| Is there a mix that returns to a level? | Weak evidence in-sample, none out-of-sample | Johansen trace 17.53 against 15.49. Engle-Granger p-value 0.0641, and 0.017 to 0.064 across bar lengths. Out-of-sample ADF p-value 0.2712. | 7, 18 |
| Is the hedge ratio fixed? | Not shown either way | 0.75 from Johansen, 0.84 from regression, 0.83 and 0.91 on the two halves. The break tests reject, and they also reject on made-up pairs with a fixed ratio. | 7, 13 |
| How fast does the spread return? | Slowly | Half-life 44 trading hours for the regression spread, 7.4 trading days for the innovation. ACF 0.55 after a trading week. | 8, 10, 15 |
| What do the moves look like? | Heavy tails and clustered volatility | Excess kurtosis 12.0. Tail shape 0.19 to 0.22. Rolling volatility ranges over 9 times. | 11, 12 |
| Does one asset move first? | OAK leads ELM, by too little to trade on its own | Granger p-value 0.00002. Predicted move 0.018 against a half quote width of 0.125. | 9 |
| Does the rule make money on unseen rows? | Yes, on 2 closed trades | Profit 266.8, one position still open at $-18.9$, lowest equity $-142.7$. | 17 |

### 19.2 What I concluded at the time

- **The findings.** The two assets are cointegrated with a hedge ratio near 0.75. The spread is an AR(1) with persistence near 1. Its moves have heavy tails and clustered volatility. The relationship has structural breaks. OAK leads ELM.
- **The strategy.** Estimate the hedge ratio recursively, model the innovation as an OU process, enter and exit at the levels from optimal stopping, and trade at the quotes with sizes capped by the displayed quantity.
- **Why not fixed z-score bands on a fixed spread.** Because of the breaks: the level under the bands would move.
- **Why not a machine-learning model.** The diagnosis pointed to a specific structure, one lag with persistence near 1. A model with three parameters that matches that structure is easier to check and harder to overfit than a flexible model given the same data.

**The limitations I listed.**

- Sizes are capped by the top-of-book quantity, so the rule cannot be scaled up without a model of how prices respond to larger orders.
- No queue position, partial fills or hidden liquidity. Every order is assumed to fill in full at the quoted price.
- The cost is an average over the train period and may be too low in fast markets.
- Information that arrives while the market is closed is ignored.
- The tails are heavy and the rule has no stop.
- The discount rate of 10 is a setting I chose, and it is open to question.

### 19.3 What the second reading adds

The "Looking back" blocks, collected:

| Section | The conclusion at the time | What the second reading shows |
|---|---|---|
| 3.5, 4.2 | Screen and winsorise outliers | The screen flagged overnight moves. The winsorising clipped each day's high and low. |
| 7 | Cointegrated, by Johansen | One narrow pass and one narrow fail. The verdict flips with cleaning and with bar length. |
| 9 | The lead is a breakthrough | It is about a seventh of the cost of trading it. |
| 11.1 | ADF p-value 0.01 confirms stationarity | Plain ADF on a fitted spread is lenient. The matching Engle-Granger p-value is 0.0718. |
| 11.2, 11.3 | Tails need extreme value theory | True, and the result never reached the trading rule. |
| 13 | Structural breaks | The tests reject on a fixed ratio too when the residual is this slow. |
| 14 | A hedge ratio that updates | Recursive least squares stops updating. In the test period it is the fixed regression ratio. |
| 16 | Levels from optimal stopping | They depend strongly on a discount rate that was not fitted, and on where the zero of the spread sits. |
| 17 | Profitable out of sample, every trade a winner | Two closed trades, one open loser, a 30-day drawdown and a shifted mean. |

### 19.4 The decision

Do not trade this rule on this evidence. The pipeline runs from the raw file to fills at the quotes with no look-ahead, and that part can be reused. The evidence that it has an edge is two trades, on a pair whose spread fails the out-of-sample check of section 18.2. A result like this is a reason to do the next piece of research. It is not a reason to put on a position.

**What comes next, in order.**

1. **Walk-forward testing** (lecture 07): refit the model on a rolling train period and trade the next period, many times, so that the count of out-of-sample trades goes from 2 to dozens.
2. **A stop from the tail model** of section 11.3, and position sizes that follow the rolling volatility of section 12.
3. **A hedge ratio with a stated amount of drift**, chosen on train data, with the result reported for several values (section 14).
4. **A cost that varies**: the quote width at the time of the trade, in place of one average.
5. **A model of market impact**, so that the size is not limited to what is displayed at one moment.
6. **The order book as a filter**: enter only when the imbalance of sizes (lecture 01) agrees with the direction of the trade.

**Nearest related concept.** A **backtest** (lecture 06) answers "what would this rule have made?". Most of this lecture came before any rule was written. The two are stages of the same work. The difference is that the research stage decides whether a rule is worth writing, using tests that are hard to tune, and the backtest stage has many settings that are easy to tune. Doing them in this order means fewer rules reach the stage where overfitting is easiest.

## Common mistakes

Lecture 09b reproduces the common mistake at each stage on this data and shows its size. The short list:

- Testing before checking the file, and checking without plotting (sections 3 and 4).
- Treating a closed hour or a closed night as one bar (sections 3.5 and 5).
- Assuming a hedge ratio of 1 because the prices are close (section 6).
- Reading plain ADF on a spread whose hedge ratio was fitted on the same data (sections 7 and 11.1).
- Reading a small p-value as a large effect (sections 8 and 9).
- Believing a test whose assumptions the data breaks, without running it on made-up data first (section 13).
- Judging a rule on a handful of closed trades (section 17).
- Calling a result out-of-sample after adjusting the method on that data (section 18).

## Summary

- Start with a dozen rows and five questions. Check missing values, order, spacing, quote sanity and whether the quotes move, before any statistic. Clean in one place and count what each step removed.
- Fit the hedge ratio. Do not assume it. Test the pair with Engle-Granger or Johansen, and never with plain ADF on a spread fitted on the same data.
- Give every test a reason: the question it asks and the decision its answer changes. Read a battery as three answers: does the spread return, how fast, and what do its moves look like.
- Put a size next to every p-value, and compare a predicted move with the cost of trading it.
- Read the ACF over lags comparable to the half-life. Fit tails on their own. Show clustering with a rolling standard deviation.
- Run a test on made-up data with a known answer before believing it on real data.
- A filter's forgetting, a discount rate and a train period are choices. State them and report how the result changes with them.
- Fit on one period and run the finished rule once on another. Report closed trades, open positions and the worst equity together.
- Write the conclusion as a table of findings with their evidence, including what counts against the trade and what a second reading changed.

### Check your understanding

1. Section 3.2 found that only 0.245 of a 10-second grid is present. Why is that not missing data?
2. In section 3.5, 92 changes are beyond 2 standard deviations when every pair of neighbouring rows is used, and 442 when changes are taken inside sessions. Why is the first number smaller?
3. The plain ADF p-value on the regression spread is 0.0180 and the Engle-Granger p-value is 0.0641, from the same statistic. Why are they different, and which one applies?
4. The Granger test gives a p-value of 0.00002 for OAK helping to predict ELM. Give two reasons from section 9 why that is not a trading strategy.
5. The Student t fit of section 11.2 gives 1.99 degrees of freedom and the tail fit of section 11.3 corresponds to 4.4 to 5.4. Why do they differ, and which describes the tails?
6. In section 13 the CUSUM statistic is 25.7 against a critical value of 1.36. Why does that not show the hedge ratio changed?
7. The half-life of the innovation is 452.9 five-minute bars. Convert it to trading days using 61 bars a day. The test period is 84 trading days. About how many half-lives is that?
8. The backtest closed 2 trades in the test period, both winners. Name three things in section 17 that a win rate of 100% leaves out.

## Answers

**Start here.** (1) OAK mid $(2550.2 + 2550.4) / 2 = 2550.3$. ELM mid $(2610.25 + 2610.50) / 2 = 2610.375$. Gap $2610.375 - 2550.3 = 60.075$. (2) $3600 / 10 = 360$ steps, so 359 rows between the two that are there. (3) A return to a level is a statement about what the gap does after it has moved away. Twelve rows cover 2 minutes of trading, and section 8 finds that half of a deviation takes about 44 trading hours to disappear.

**Sections 1 to 19.** (1) The absent rows are the hours when the market is closed: one hour at midday and 18 hours overnight, the same every day. Inside the sessions no row is missing. (2) The two overnight moves are included in the first case. They are so large that they raise the standard deviation, and with a larger standard deviation fewer ordinary changes are beyond 2 of them. (3) The statistic is compared with different critical values. Plain ADF assumes the series was given. Engle-Granger allows for a hedge ratio chosen to make the spread look as stationary as possible, so its critical values are stricter. Engle-Granger applies. (4) The effect is small: adding OAK's last return explains 0.227% of the variance of ELM's next return. And the predicted move, 0.018 on average, is about a seventh of the 0.125 it costs to reach the mid. (5) The Student t has one parameter for the whole distribution, and the centre, which holds nearly all the rows, decides it. The tail fit uses only the largest 5% of moves on each side. The tail fit describes the tails. (6) The test assumes residuals with no memory. Made-up pairs with a hedge ratio that never changes give statistics of 22 to 27 when their residual is as persistent as this one. The statistic is that large because the residual is slow, whatever the hedge ratio did. (7) $452.9 / 61 = 7.4$ trading days. $84 / 7.4$ is about 11 half-lives. (8) Any three of: there are only two trades; a third position is still open at a loss of 18.9; equity was as low as $-142.7$ on the way; the mean of the spread in the test period differs from the train mean; the profit changes by a factor of 5 across discount rates.

Next: lecture 09b, Case study gotchas