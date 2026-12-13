# 00c · Fast code: vectorisation, Numba and loading data

This lecture is about the time code takes to run. A **backtest** is a run of a trading rule over past data (lecture 06). A backtest that takes 2 seconds and runs once needs no work. A parameter search runs the same backtest thousands of times, and a live rule has to turn each new quote into a position before the next quote arrives. In both cases the same three tools remove most of the waiting: **vectorisation** (doing a calculation on a whole array in one call), **Numba** (a compiler for Python loops) and reading less from disk.

Two words are used throughout.

- **Run time** is the total time a job takes from start to finish, in seconds.
- **Latency** is the time between one input arriving and its output being ready, for example between a new quote and the new position.

Both are measured with the same clock. Run time adds up over every row of a job, and it is the number that matters in research. Latency is the cost of one row, and it is the number that matters when rows arrive one at a time.

## What you'll be able to do after this lecture

- Time a function with `time.perf_counter`, and say why the shortest of several runs is the number to report.
- Find which stage of a job takes the time before changing any code.
- Explain why a Python `for` loop costs around a hundred nanoseconds a row, and the same arithmetic in compiled code less than one.
- Replace a loop with array operations (`np.diff`, `np.where`, `cumsum`, `rolling`) and check that the answer did not change.
- Recognise a loop with **state**, which array operations cannot replace, and compile it with Numba's `@njit`.
- Say what just-in-time compilation is, why the first call is slow, and what Numba can and cannot compile.
- Run independent backtests on several processor cores with `prange`, and limit the number of threads on a shared machine.
- Update a rolling z-score in constant time when one new row arrives.
- Load a file faster by reading fewer columns and by keeping a binary copy.

## What you need first

- Lecture 00: `for` loops, functions, numpy arrays and vectorised maths (section 6).
- Lecture 00b: `diff`, `shift`, `rolling` and `read_csv`. Section 10 of that lecture covers reading a file in chunks, and section 8 here builds on it.

The lecture times a rolling z-score and a band trading rule. Both are explained here in a few lines where they first appear, and taught in full in lecture 03. You can read this lecture straight after 00b, or come back to it when a loop in your own project is slow.

**Numba** is installed together with the other lecture tools by `pip install -e ".[dev]"` (see the setup guide). In a project of your own, install it with `pip install numba`.

**About the times.** Every time quoted in the text was measured on the machine that built this page. Your machine will give different times, and one machine gives slightly different times on each run. Read the ratios between methods, because they carry over from machine to machine far better than the times themselves.

```python
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import numba
from numba import njit, prange
from numba.core.errors import TypingError
from IPython.display import display

from systematic import data, signals, strategies

%matplotlib inline
print("numba version:", numba.__version__)
```

## Start here: one calculation, three ways

**The problem.** The profit of a strategy is added up row by row: the units you held coming into a row, times how far the price moved on that row. This is the most common calculation in a backtest (lecture 06 builds a whole backtester from it). Below it is written three ways that give the same answer and take very different times.

**Prerequisites:** a `for` loop and a numpy array (lecture 00).

**The words.**

- $p_t$ is the **price** at row $t$.
- $q_t$ is the **position** at the end of row $t$: the number of units held. Positive means long (you own it), negative means short (you sold units you borrowed).
- The **profit on row $t$** is the position held coming into the row times the price change on the row:

$$\text{profit}_t = q_{t-1}\,(p_t - p_{t-1})$$

The position is $q_{t-1}$ and not $q_t$ because the units you hold while the price moves from $p_{t-1}$ to $p_t$ were chosen at the end of row $t-1$.

**The data.** Five rows of made-up prices. The positions are given: they are made up too, with a long stretch, a short stretch and a flat row, so that the table has gains and losses of both signs. Lecture 03 shows where real positions come from.

| row | price | position at the end of the row | price change | position held coming in | profit |
|---|---|---|---|---|---|
| 0 | 100 | 1 | | | |
| 1 | 102 | 1 | 2 | 1 | $1 \cdot 2 = 2$ |
| 2 | 101 | $-1$ | $-1$ | 1 | $1 \cdot (-1) = -1$ |
| 3 | 104 | $-1$ | 3 | $-1$ | $(-1) \cdot 3 = -3$ |
| 4 | 103 | 0 | $-1$ | $-1$ | $(-1) \cdot (-1) = 1$ |

Total profit: $2 - 1 - 3 + 1 = -1$.

**Three ways to compute it.**

1. **A Python loop.** Visit the rows one at a time and add each profit to a running total. This is the table above, done by the computer.
2. **numpy arrays.** Compute every price change in one call, multiply all of them by the positions in one call, and sum in one call. No `for` loop appears in the code.
3. **The same loop, compiled by Numba.** The code of way 1, passed through `njit`.

```python
toy_prices = np.array([100.0, 102.0, 101.0, 104.0, 103.0])
toy_positions = np.array([1.0, 1.0, -1.0, -1.0, 0.0])     # units held at the end of each row (made up)


def profit_loop(prices, positions):
    # Total profit, one row at a time.
    total = 0.0
    for row in range(1, len(prices)):                      # row 0 has no earlier row, so start at row 1
        price_change = prices[row] - prices[row - 1]       # how far the price moved on this row
        total += positions[row - 1] * price_change         # times the units held coming into the row
    return total


def profit_arrays(prices, positions):
    # Total profit with array operations: the loop over rows runs inside numpy.
    price_changes = np.diff(prices)                        # every change at once: prices[1:] - prices[:-1]
    return (positions[:-1] * price_changes).sum()          # every product at once, then one sum


profit_compiled = njit(profit_loop)                        # the same loop, translated to machine code by Numba

toy_table = pd.DataFrame({"price": toy_prices, "position": toy_positions})
toy_table["price change"] = toy_table["price"].diff()
toy_table["position held coming in"] = toy_table["position"].shift(1)
toy_table["profit"] = toy_table["position held coming in"] * toy_table["price change"]
display(toy_table)

display(pd.DataFrame(
    {"total profit": [profit_loop(toy_prices, toy_positions),
                      profit_arrays(toy_prices, toy_positions),
                      profit_compiled(toy_prices, toy_positions)]},
    index=["1. Python loop", "2. numpy arrays", "3. Numba-compiled loop"],
))
```

**The code, line by line.**

- `profit_loop` is the hand calculation. `range(1, len(prices))` gives the row numbers 1, 2, 3, 4. Each pass reads two prices and one position and adds one number to `total`.
- `np.diff(prices)` returns an array one shorter than `prices`, holding each price minus the one before it: 2, $-1$, 3, $-1$.
- `positions[:-1]` is every position except the last. Element $k$ of it is the position held while change $k$ happened, so multiplying the two arrays lines up $q_{t-1}$ with $p_t - p_{t-1}$.
- `.sum()` adds the four products.
- `njit(profit_loop)` returns a new function that does what `profit_loop` does. Section 6 explains what Numba did to produce it.

**How to read the output.** The first table is the hand table: the `profit` column reads 2, $-1$, $-3$, 1 and row 0 is `NaN` because it has no earlier row. The second table shows all three ways returning $-1$.

On 5 rows the three take the same time as far as a person can tell. The cell below runs them on 1,000,000 rows. `best_time` is a small helper that runs a function several times and returns the shortest time. Section 1 explains each line of it.

```python
def best_time(function, *arguments, repeats=3):
    # Call function(*arguments) `repeats` times and return the shortest time, in seconds.
    times = []
    for attempt in range(repeats):
        start = time.perf_counter()                    # read the clock
        function(*arguments)                           # do the work
        times.append(time.perf_counter() - start)      # read it again: the difference is the time taken
    return min(times)


def timing_table(seconds_by_name, row_count):
    # One row per method: its time, the time per row of data, and the speed-up over the first method.
    table = pd.DataFrame({"milliseconds": pd.Series(seconds_by_name) * 1000})
    table["nanoseconds per row"] = table["milliseconds"] * 1e6 / row_count
    table["times faster than the first"] = table["milliseconds"].iloc[0] / table["milliseconds"]
    return table


def plot_timings(table, title):
    # Horizontal bars of the milliseconds column on a log axis: one grid line is a factor of 10.
    figure, chart = plt.subplots(figsize=(9, 0.5 * len(table) + 1.4))
    chart.barh(table.index[::-1], table["milliseconds"].iloc[::-1], color="tab:blue")
    chart.set_xscale("log")
    chart.set_xlabel("milliseconds (log scale: each grid line is 10 times the one before)")
    chart.set_title(title)
    chart.grid(axis="x", which="major", alpha=0.4)
    plt.tight_layout()


random_generator = np.random.default_rng(0)
row_count = 1_000_000
long_prices = 100 + random_generator.normal(0, 1, row_count).cumsum()    # a made-up random-walk price
long_positions = np.sign(random_generator.normal(size=row_count))        # made-up positions of +1 or -1

long_totals = pd.Series({
    "1. Python loop": profit_loop(long_prices, long_positions),
    "2. numpy arrays": profit_arrays(long_prices, long_positions),
    "3. Numba-compiled loop": profit_compiled(long_prices, long_positions),
})
start_table = timing_table({
    "1. Python loop": best_time(profit_loop, long_prices, long_positions),
    "2. numpy arrays": best_time(profit_arrays, long_prices, long_positions),
    "3. Numba-compiled loop": best_time(profit_compiled, long_prices, long_positions),
}, row_count)
start_table.insert(0, "total profit", long_totals)
display(start_table.round(3))
print("largest gap between the three totals:", long_totals.max() - long_totals.min())
plot_timings(start_table, "The same profit calculation on 1,000,000 rows")
```

**How to read the output.**

- **Same answer.** The three totals agree to the 3 decimals shown. The last line prints the largest gap between them: 1.2e-11. It is not exactly 0 because a `float64` number keeps about 16 significant digits, every addition rounds to that precision, and numpy's `sum` adds the numbers in a different order from the loop. Compare decimal results with `np.isclose` or `np.allclose`, never with `==`.
- **The Python loop** takes about 130 milliseconds, which is about 130 nanoseconds per row.
- **The numpy version** takes about 0.41 milliseconds: about 320 times faster.
- **The compiled loop** takes about 0.51 milliseconds: about 260 times faster than the loop it was made from, with no change to the body of the function.

**How to read the chart.** The horizontal axis is a **log scale**: each grid line is 10 times the one to its left. On an ordinary axis the two short bars would be too small to see. On a log axis, equal distances mean equal ratios, so a bar that ends two grid lines to the left is 100 times faster.

**What to look for.** The arithmetic is identical in all three: one subtraction, one multiplication and one addition per row. The difference is which program runs the loop over the rows. In way 1 it is the Python interpreter. In way 2 it is compiled code inside numpy. In way 3 it is machine code that Numba produced from the function. Section 2 explains why that matters so much.

**Common mistakes.**

- Rewriting code for speed without checking the new version against the old one. A fast wrong answer is worth nothing. Every fast version in this lecture is compared with a slow version first.
- Comparing two decimal totals with `==` and concluding that the fast version is broken, when the gap is rounding in the 12th digit.

### Check your understanding (start here)

- Q0.1. Prices are 50, 53, 52 and positions at the end of each row are 2, $-1$, 0. What is the total profit?
- Q0.2. Why does the calculation use `positions[:-1]` and not `positions[1:]`?
- Q0.3. One total is 1024.7140317436363 and another is 1024.714031743648. Is one of the methods wrong?

---
## 1. Measure before you change anything

**The problem.** Code is almost never slow everywhere. One or two lines take nearly all the time, and they are often not the lines you would guess. Making a line 100 times faster does nothing if that line took 1% of the run. So the first step is always a measurement.

**Prerequisites:** functions (lecture 00).

### 1.1 Reading the clock

`time.perf_counter()` returns the reading of a high-resolution clock, in seconds. One reading means nothing on its own, and the difference between two readings is the time that passed between them.

That difference is **wall-clock time**: the time that passed in the real world, including moments when the operating system paused your program to run something else. The nearest related measure is **CPU time** (`time.process_time()`), which counts only the time the processor spent on your program. Both are in seconds and both come from two clock readings. Wall-clock time is what you wait for, so it is the one to measure. On a shared machine it grows when other people's jobs are using the processor, and CPU time does not.

| Unit | Size | What takes about that long |
|---|---|---|
| second | 1 | reading a large CSV file |
| millisecond | $10^{-3}$ seconds | one backtest on a few thousand rows |
| microsecond | $10^{-6}$ seconds | a few passes of a Python loop |
| nanosecond | $10^{-9}$ seconds | one addition inside compiled code |

**Why `best_time` repeats the call and keeps the shortest time.** A measurement is the cost of the code plus disturbances: other programs, the operating system, a processor that has not yet reached full speed. Disturbances only ever add time, so the shortest of several runs is the closest to the cost of the code itself. The mean is the nearest alternative, which uses the same runs but includes the disturbances, so it changes from one measurement to the next.

The cell below times the same call 7 times.

```python
short_prices = long_prices[:200_000]
short_positions = long_positions[:200_000]

single_runs = []
for attempt in range(7):
    start = time.perf_counter()
    profit_loop(short_prices, short_positions)
    single_runs.append((time.perf_counter() - start) * 1000)       # seconds to milliseconds

runs_table = pd.DataFrame({"milliseconds": single_runs}).rename_axis("run")
display(runs_table.T.round(2))
runs_summary = pd.DataFrame(
    {"milliseconds": [min(single_runs), np.mean(single_runs), max(single_runs)]},
    index=["shortest", "mean", "longest"],
)
display(runs_summary.round(2))

figure, chart = plt.subplots(figsize=(9, 3))
chart.bar(range(7), single_runs, color="tab:blue")
chart.axhline(min(single_runs), color="tab:red", ls="--", label="shortest run")
chart.set_xlabel("run"); chart.set_ylabel("milliseconds")
chart.set_title("Seven timings of the same call"); chart.legend()
plt.tight_layout()
```

**How to read the output.** The same call on the same data took between 26.1 and 28.7 milliseconds. No bar is below the dashed line and some are above it, because the runs differ only by the disturbance each one happened to meet. The shortest is the number to report.

**What to look for.** In a notebook, the line `%timeit profit_loop(short_prices, short_positions)` does the repeating for you and prints a mean and a standard deviation. Lines that start with `%` are Jupyter commands, not Python, so they work only in a notebook. This lecture uses `best_time` because it returns a number that can go into a table.

**Common mistakes.**

- Timing a call once and trusting the number.
- Timing a tiny piece of data. A call that takes 2 microseconds is mostly the cost of the function call itself, so time on data of the size you will really use.
- Leaving a `print` inside the timed code. Writing text to the screen is slow and would be timed too.

### 1.2 Which part is worth speeding up

Suppose a job takes a total time $T$, and a fraction $f$ of it is spent in one part. Make that part $k$ times faster and leave the rest alone. The new total is

$$T_{\text{new}} = T\left((1 - f) + \frac{f}{k}\right)$$

- $T$ is the run time before the change, in seconds.
- $f$ is the share of $T$ spent in the part you speed up, between 0 and 1.
- $k$ is how many times faster that part becomes.
- $(1 - f)$ is the share you did not touch. It stays, however large $k$ is.

This is **Amdahl's law**. Its consequence is a ceiling: even with $k$ infinitely large, the job can never be more than $1 / (1 - f)$ times faster.

**Worked by hand.** A job takes 10 seconds, of which 9 are one loop, so $f = 0.9$.

- Make the loop 100 times faster: $T_{\text{new}} = 10\,(0.1 + 0.9 / 100) = 1.09$ seconds. The job is 9.2 times faster.
- Make the other part 100 times faster instead ($f = 0.1$): $T_{\text{new}} = 10\,(0.9 + 0.1 / 100) = 9.01$ seconds. The job is 1.1 times faster, for the same amount of work.

So the question to answer first is where the time goes.

### 1.3 Timing the stages of a job

The running example of this lecture is a small research job with four stages. Each term is taught in full in a later lecture. Here is what you need now.

1. **Make a spread.** A **spread** is a series that keeps returning to its average, such as the gap between two related prices. `data.ou_process` makes a made-up one of any length (lecture 04). Its `half_life=50` is given: it means a gap from the average halves in about 50 rows, which makes the series cross the trading bands many times.
2. **Compute a z-score.** The **z-score** of a row is how far the value is from the mean of the last 100 rows, in units of their standard deviation (lecture 00b, section 4.3). `signals.zscore` computes it. The window of 100 is given: it is about two half-lives of this made-up spread.
3. **Apply a band rule.** `strategies.band_state_machine` turns the z-score into a position of $-1$, 0 or $+1$: short when the score is above 2, long when it is below $-2$, and closed when the score is back within 0.5 of zero (lecture 03). The levels 2 and 0.5 are the library's defaults. Lecture 07 shows how to choose such levels so that the result holds on new data.
4. **Add up the profit**, as in **Start here**.

The cell times each stage once.

```python
spread_rows = 500_000
stage_seconds = {}

start = time.perf_counter()
spread = data.ou_process(spread_rows, half_life=50, seed=0)              # stage 1: a made-up spread
stage_seconds["1. make the spread (data.ou_process)"] = time.perf_counter() - start

start = time.perf_counter()
score = signals.zscore(spread, window=100)                               # stage 2: rolling z-score
stage_seconds["2. z-score (signals.zscore)"] = time.perf_counter() - start

start = time.perf_counter()
states = strategies.band_state_machine(score, entry=2.0, exit=0.5)       # stage 3: the band rule
stage_seconds["3. band rule (strategies.band_state_machine)"] = time.perf_counter() - start

start = time.perf_counter()
total_profit = (states.shift(1) * spread.diff()).sum()                   # stage 4: profit, as in Start here
stage_seconds["4. profit (shift, diff, sum)"] = time.perf_counter() - start

stage_table = pd.DataFrame({"milliseconds": pd.Series(stage_seconds) * 1000})
stage_table["share of the total"] = stage_table["milliseconds"] / stage_table["milliseconds"].sum()
display(stage_table.round(3))
print(f"total: {stage_table['milliseconds'].sum():.0f} milliseconds for {spread_rows:,} rows")

figure, chart = plt.subplots(figsize=(9, 2.8))
chart.barh(stage_table.index[::-1], stage_table["milliseconds"].iloc[::-1], color="tab:blue")
chart.set_xlabel("milliseconds"); chart.set_title("Where the time goes in the four-stage job")
plt.tight_layout()
```

**How to read the output.** The job takes about 240 milliseconds. Stage 3, the band rule, takes about 63% of it and stage 1, making the data, about 33%. Stages 2 and 4 together take about 5%.

**What to look for.** Stages 1 and 3 are the two stages written as a Python `for` loop over the rows (open `data.ou_process` and `strategies.band_state_machine` in the API reference to see the loops). Stages 2 and 4 use pandas calls that work on whole columns. The time went to the loops. By Amdahl's law, making stages 2 and 4 infinitely fast would save only 5% of the run, so those lines are not worth touching.

**Common mistakes.**

- Optimising the line that looks complicated and not the line that was measured to be slow.
- Timing a stage once and comparing differences of a few percent. For a decision between "about 5%" and "about 60%" one run is enough. For a close comparison use `best_time`.

For a job with many functions, Python's built-in profiler does this stage timing for every function at once: in a notebook, `%prun some_function(arguments)` prints one line per function with the time spent in it. Timing stages by hand, as above, is enough for a job with a handful of stages.

---
## 2. Why a Python loop is slow

**The problem.** In **Start here** the loop spent about 130 nanoseconds on each row, and the arithmetic for a row is three operations that a processor completes in about one nanosecond. Almost all the time went to something other than the arithmetic.

**Prerequisites:** variables and types (lecture 00, section 2).

Three terms explain where it went.

- An **interpreter** is a program that reads your code one instruction at a time and carries each one out. The program called `python` is an interpreter. The nearest related tool is a **compiler**, which translates a whole function into **machine code** (the numeric instructions a processor executes directly) once, before the function runs. Both run the same source code and give the same results, but the interpreter repeats the reading and deciding on every pass of a loop, while the compiler does it once.
- **Dynamic typing** means a variable may hold a value of any type, so the type is only known while the code runs. Each time the interpreter meets `total + value` it has to look up what types the two things are and which kind of addition applies. The nearest related idea is **static typing**, where the type of every variable is fixed before the code runs, as in the language C. Both describe how a language tracks types. With static typing the look-up happens once, at compile time, and not once per row.
- **Boxing** means storing a number inside a full Python object, which also holds the number's type and a counter the interpreter uses to manage memory. A Python `float` is boxed. The nearest related idea is the **unboxed** number in a numpy array: just the 8 bytes of the `float64`, next to its neighbours. Both hold the same value. Every arithmetic step in a Python loop creates a new boxed object for its result.

A numpy array stores its numbers unboxed, in one block of memory, with one `dtype` for the whole array (lecture 00, section 5). A call such as `np.sum(values)` passes that block to a loop that was compiled in advance. Inside it there is no interpreter, no type look-up and no boxing.

The cell below sums 1,000,000 numbers four ways, and prints the size of a boxed and an unboxed number.

```python
number_count = 1_000_000
value_array = random_generator.normal(size=number_count)    # one block of 1,000,000 float64 numbers
value_list = value_array.tolist()                           # the same numbers as a list of Python float objects


def sum_by_loop(values):
    total = 0.0
    for value in values:
        total += value
    return total


sum_table = timing_table({
    "Python loop over a list": best_time(sum_by_loop, value_list),
    "Python loop over a numpy array": best_time(sum_by_loop, value_array),
    "built-in sum(list)": best_time(sum, value_list),
    "np.sum(array)": best_time(np.sum, value_array),
}, number_count)
display(sum_table.round(3))
print("bytes used by one Python float object:", sys.getsizeof(1.0))
print("bytes used by one float64 inside an array:", value_array.itemsize)
```

**The code, line by line.**

- `value_array.tolist()` builds a Python list holding one boxed `float` object per number.
- `sum_by_loop` is the simplest possible loop: one addition per pass.
- `sum` is Python's built-in function. Its loop is compiled, but each item it reads is still a boxed object.
- `np.sum` runs a compiled loop over the unboxed block.

**How to read the output.**

- The loop over the list costs about 6.4 nanoseconds per number.
- The same loop over the numpy array is slower: about 28 nanoseconds per number. Each pass has to build a new boxed object from the unboxed number in the array, and the list already held finished objects.
- `sum(list)` removes the interpreter from the loop and costs about 2.1 nanoseconds per number.
- `np.sum(array)` costs about 0.10 nanoseconds per number, about 61 times faster than the first row.
- One boxed float takes 24 bytes. One number in the array takes 8.

**What to look for.** A numpy array does not make a Python loop fast, it makes it slower. An array is fast only when the loop over its elements runs inside numpy, which is the subject of the next section.

**Common mistake.** Converting a list to an array and then keeping the `for` loop over it.

---
## 3. Vectorisation: let numpy run the loop

**The problem.** The loop over rows has to run somewhere, and section 2 showed that the interpreter is the expensive place to run it.

**Prerequisites:** vectorised maths (lecture 00, section 6) and the pandas time-series tools (lecture 00b, section 4).

**Vectorisation** means writing a calculation as operations on whole arrays, so that the loop over the rows runs inside compiled numpy or pandas code. The nearest related idea is the explicit `for` loop of section 2. Both do the same arithmetic on the same rows and give the same result. The loop names one row at a time and the interpreter runs it, while the vectorised line names whole arrays and compiled code runs it.

To vectorise a loop, find the array call that does what the body of the loop does:

| What the loop does on each row | Array call that replaces it | Taught in |
|---|---|---|
| The same arithmetic on every row | `bid + ask`, `prices * 2`, `np.log(prices)` | lecture 00, section 6 |
| This row minus the previous row | `np.diff`, `.diff()`, `.shift(1)` | lecture 00b, sections 4.1 and 4.2 |
| An `if` / `else` that uses only this row | `np.where(condition, value_if_true, value_if_false)` | this section |
| A running total or running maximum | `.cumsum()`, `.cummax()` | lecture 00b, section 4.5 |
| A statistic of the last $w$ rows | `.rolling(w).mean()`, `.rolling(w).std()` | lecture 00b, section 4.3 |
| A statistic of all rows | `.sum()`, `.mean()`, `.std()` | lecture 00b, section 5 |

### 3.1 A rolling z-score

For a series $x_t$ and a window of $w$ rows, the rolling z-score is

$$z_t = \frac{x_t - \bar{x}_t}{s_t}$$

- $x_t$ is the value at row $t$.
- $\bar{x}_t$ is the mean of the $w$ values $x_{t-w+1}, \dots, x_t$.
- $s_t$ is the standard deviation of the same $w$ values.
- $z_t$ has no units: it counts standard deviations.

The loop below computes it the direct way, one window per row. `signals.zscore` computes it with `rolling`.

```python
def zscore_loop(values, window):
    # Rolling z-score with a Python loop: for every row, the mean and standard deviation of the last `window` values.
    scores = np.full(len(values), np.nan)                       # NaN until a full window of history exists
    for row in range(window - 1, len(values)):
        recent = values[row - window + 1 : row + 1]             # this row and the (window - 1) rows before it
        scores[row] = (values[row] - recent.mean()) / recent.std(ddof=1)   # ddof=1 is the divisor pandas uses
    return scores


sample_spread = spread.iloc[:50_000]
loop_scores = zscore_loop(sample_spread.to_numpy(), 100)
pandas_scores = signals.zscore(sample_spread, 100)
print("same answer:", np.allclose(loop_scores, pandas_scores.to_numpy(), equal_nan=True))

zscore_table = timing_table({
    "Python loop, one window per row": best_time(zscore_loop, sample_spread.to_numpy(), 100, repeats=1),
    "signals.zscore (pandas rolling)": best_time(signals.zscore, sample_spread, 100),
}, len(sample_spread))
display(zscore_table.round(3))
```

**The code, line by line.**

- `np.full(len(values), np.nan)` makes the output array, filled with `NaN`. The first 99 rows stay `NaN` because they have fewer than 100 rows of history.
- `values[row - window + 1 : row + 1]` is a slice holding the current row and the 99 before it. It never reaches past `row`, so it uses no future data.
- `recent.std(ddof=1)` divides by $w - 1$, which is what pandas does (lecture 00b, section 5.2). With numpy's default `ddof=0` the two versions would disagree.
- `np.allclose(..., equal_nan=True)` checks that the two results agree to about 8 decimal places, counting `NaN` in the same position as equal.

**How to read the output.** The answers match. On 50,000 rows the loop takes about 210 milliseconds and `signals.zscore` about 0.80: about 260 times faster.

**What to look for.** This gap is larger than the one in **Start here**, and there are two separate reasons. First, the loop over rows moved from the interpreter into compiled code. Second, the loop version does more work: it re-reads all 100 values of the window on every row, so its work per row grows with $w$. `rolling` keeps running sums and updates them when a row enters or leaves the window, so its work per row does not depend on $w$. Section 8 builds that update by hand. A better method and a faster way of running it are two different gains, and the first one is available in any language.

### 3.2 An if / else on every row

A rule with no memory looks only at the current row: short ($-1$) when the score is above 2, long ($+1$) when it is below $-2$, flat (0) otherwise. `np.where(condition, value_if_true, value_if_false)` evaluates a condition on every row at once and picks from the second or third argument row by row.

```python
def simple_rule_loop(score_values, entry):
    positions = np.zeros(len(score_values))
    for row in range(len(score_values)):
        if score_values[row] > entry:
            positions[row] = -1.0              # score too high: short
        elif score_values[row] < -entry:
            positions[row] = 1.0               # score too low: long
    return positions


def simple_rule_arrays(score_values, entry):
    # The inner np.where handles "too low or neither"; the outer one handles "too high".
    return np.where(score_values > entry, -1.0, np.where(score_values < -entry, 1.0, 0.0))


score_values = score.to_numpy()                # leave pandas: a plain numpy array of the 500,000 z-scores
print("same answer:", np.array_equal(simple_rule_loop(score_values, 2.0), simple_rule_arrays(score_values, 2.0)))

where_table = timing_table({
    "Python loop with if / elif": best_time(simple_rule_loop, score_values, 2.0),
    "np.where": best_time(simple_rule_arrays, score_values, 2.0),
}, len(score_values))
display(where_table.round(3))
```

**How to read the output.** The two versions give the same positions, and `np.where` is about 82 times faster. A row whose score is `NaN` (the first 99) fails both comparisons, because any comparison with `NaN` is false, so both versions leave it at 0.

**What vectorisation costs.** A vectorised line builds whole arrays for its intermediate results. `positions[:-1] * np.diff(prices)` creates one array for the differences and another for the products before the sum is taken. Each is 8 bytes per row: 16 megabytes for 1,000,000 rows, which is small, and 8 gigabytes for 500,000,000 rows, which may be more memory than the machine has. A loop keeps one running total and needs no extra memory. When the arrays do not fit, process the file in chunks (lecture 00b, section 10) and vectorise inside each chunk.

**Common mistakes.**

- Using the wrong `ddof`, or a window that is off by one row, and not noticing because the fast version was never compared with the slow one.
- Using `shift(-1)` to make a vectorised line "work". That reads the next row, which is the future (lecture 00b, section 4.1).
- Writing `if score > entry:` with a whole array. Python cannot turn an array of many `True` and `False` values into one decision and raises an error. Use `np.where` or a boolean mask.

---
## 4. The slow ways to use pandas

**The problem.** pandas offers several ways to visit a table one row at a time. They look convenient, and each one puts the loop back in the interpreter with extra work on every pass.

**Prerequisites:** DataFrames and `.loc` (lecture 00b, sections 1 and 2).

The task is the mid price of a made-up quote table with 5,000 rows: (bid + ask) / 2. Six ways:

| Way | What happens on each row |
|---|---|
| `pd.concat` inside the loop | A new one-row table is built and joined to the result, which copies every earlier row |
| `.loc[label, column]` inside a loop | Two look-ups by label |
| `iterrows()` | pandas builds a new Series holding the row |
| `apply(function, axis=1)` | pandas builds a new Series holding the row and calls your function on it |
| `itertuples()` | pandas builds a light tuple holding the row |
| column arithmetic | Nothing per row in Python: two whole columns are added in compiled code |

```python
quote_count = 5_000
quotes = pd.DataFrame({"bid": (100 + random_generator.normal(0, 1, quote_count)).round(2)})
quotes["ask"] = quotes["bid"] + 0.1


def mid_concat(table):
    result = None
    for row in table.itertuples():
        new_row = pd.DataFrame({"mid": [(row.bid + row.ask) / 2]})
        # joining copies every earlier row into a new table, on every pass
        result = new_row if result is None else pd.concat([result, new_row], ignore_index=True)
    return result


def mid_loc(table):
    mids = []
    for label in table.index:
        mids.append((table.loc[label, "bid"] + table.loc[label, "ask"]) / 2)     # two label look-ups per row
    return mids


def mid_iterrows(table):
    mids = []
    for label, row in table.iterrows():                 # a new Series object for every row
        mids.append((row["bid"] + row["ask"]) / 2)
    return mids


def row_mid(row):
    return (row["bid"] + row["ask"]) / 2


def mid_apply(table):
    return table.apply(row_mid, axis=1)                 # axis=1: call row_mid once per row


def mid_itertuples(table):
    mids = []
    for row in table.itertuples():                      # a light tuple for every row: row.bid, row.ask
        mids.append((row.bid + row.ask) / 2)
    return mids


def mid_columns(table):
    return (table["bid"] + table["ask"]) / 2            # two whole columns, no Python loop


print("same answer:", np.allclose(mid_iterrows(quotes), mid_columns(quotes))
      and np.allclose(mid_concat(quotes)["mid"], mid_columns(quotes)))
pandas_table = timing_table({
    "pd.concat inside the loop": best_time(mid_concat, quotes, repeats=1),
    ".loc inside a loop": best_time(mid_loc, quotes),
    "iterrows": best_time(mid_iterrows, quotes),
    "apply(axis=1)": best_time(mid_apply, quotes),
    "itertuples": best_time(mid_itertuples, quotes),
    "column arithmetic": best_time(mid_columns, quotes),
}, quote_count)
pandas_table["microseconds per row"] = pandas_table.pop("nanoseconds per row") / 1000
display(pandas_table[["milliseconds", "microseconds per row", "times faster than the first"]].round(3))
plot_timings(pandas_table, "Six ways to compute a mid price on 5,000 rows")
```

**How to read the output.**

- `pd.concat` inside the loop is the slowest: about 49 microseconds per row. That is the cost of building a table and joining it, and it grows as the result gets longer because each join copies everything so far.
- `.loc` in a loop and `iterrows` cost about 8.7 and 5.4 microseconds per row. `apply(axis=1)` costs about 1.8. It hides the loop but still runs your function once per row in the interpreter.
- `itertuples` costs about 0.16 microseconds per row, because a tuple is much cheaper to build than a Series.
- Column arithmetic takes about 0.034 milliseconds for the whole table, about 7,200 times faster than the first row and about 24 times faster than `itertuples`.

**How to read the chart.** The axis is a log scale again. The bars span about 4 grid lines, which is a factor of about $10^{4}$ between the slowest and the fastest way to do the same sum.

**What to look for.** When a loop over a table really is needed, the order of preference is: `itertuples`, or better, take the columns out with `.to_numpy()` and loop over the arrays. To collect results row by row, append to a Python list and build one table at the end.

**Common mistakes.**

- Believing `apply` is vectorised because no `for` appears. With `axis=1` it is a Python loop.
- Building a results table by joining one row at a time inside a backtest loop. This is the most common reason a beginner's backtest takes minutes.

---
## 5. Where vectorisation stops: a loop with state

**The problem.** Every call in the table of section 3 computes each row from the input data alone. Some rules cannot be written that way, because the answer at a row depends on the answer at the row before.

**Prerequisites:** section 3.2.

The band rule used by the pairs strategies of this library (`strategies.band_state_machine`, lecture 03) has two levels, an **entry** level and an **exit** level, with entry above exit. The **state** is what you hold: $-1$ short, 0 flat, $+1$ long.

- Flat, and the score rises above entry: go short.
- Flat, and the score falls below minus entry: go long.
- Short, and the score comes down to the exit level or below: close.
- Long, and the score comes up to minus the exit level or above: close.
- Otherwise: **keep the state you had**.

The last line is what makes it a loop with state. A score of 1.2 means "stay short" if you were short and "stay flat" if you were flat. The score alone does not decide.

The state at row $t$ is a function of the state at row $t-1$ and the score at row $t$. A rule of that shape is a **recurrence**: each value is computed from the previous value. The nearest related case is `cumsum`, which is also a recurrence (each running total is the previous total plus the new value). Both must visit the rows in order. For `cumsum` numpy provides a compiled loop, but for a rule with your own branches there is no ready-made call, so the loop has to be written out.

**Worked by hand**, with entry 2 and exit 0.5:

| row | score | rule with no memory | band rule: reasoning | band rule: state |
|---|---|---|---|---|
| 0 | 0.5 | 0 | flat, score inside the entry levels | 0 |
| 1 | 2.3 | $-1$ | flat, score above 2: go short | $-1$ |
| 2 | 1.2 | 0 | short, score above 0.5: keep | $-1$ |
| 3 | 0.4 | 0 | short, score at or below 0.5: close | 0 |
| 4 | $-2.5$ | $+1$ | flat, score below $-2$: go long | $+1$ |
| 5 | $-1.0$ | 0 | long, score below $-0.5$: keep | $+1$ |
| 6 | 0.2 | 0 | long, score at or above $-0.5$: close | 0 |

```python
toy_scores = pd.Series([0.5, 2.3, 1.2, 0.4, -2.5, -1.0, 0.2])
toy_states = pd.DataFrame({
    "score": toy_scores,
    "rule with no memory (np.where)": simple_rule_arrays(toy_scores.to_numpy(), 2.0),
    "band rule with state": strategies.band_state_machine(toy_scores, entry=2.0, exit=0.5),
})
display(toy_states)

figure, (score_chart, state_chart) = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
toy_scores.plot(ax=score_chart, marker="o", color="k", label="score")
for level in (-2.0, 2.0):
    score_chart.axhline(level, color="tab:red", ls="--", lw=0.9)
for level in (-0.5, 0.5):
    score_chart.axhline(level, color="tab:green", ls=":", lw=0.9)
score_chart.set_title("The score, the entry levels (dashed red) and the exit levels (dotted green)")
score_chart.legend()
toy_states["rule with no memory (np.where)"].plot(ax=state_chart, drawstyle="steps-post", marker="o", label="rule with no memory")
toy_states["band rule with state"].plot(ax=state_chart, drawstyle="steps-post", marker="o", ls="--", label="band rule with state")
state_chart.set_title("Position"); state_chart.set_xlabel("row"); state_chart.legend()
plt.tight_layout()
```

**How to read the output.** The two rules agree on rows 0, 1, 3, 4 and 6. They differ on rows 2 and 5, where the score is between the exit and entry levels: the rule with no memory drops to 0 and the band rule holds its position. In the lower chart the dashed line stays at $-1$ for two rows and at $+1$ for two rows, and the solid line returns to 0 after one.

The cell below times the library's band rule on the 500,000 z-scores of section 1.3, and works out what that time becomes when the rule is run many times.

```python
state_seconds = best_time(strategies.band_state_machine, score, 2.0, 0.5, repeats=2)

repeat_table = pd.DataFrame({"runs of the rule": [1, 1_000, 20_000]},
                            index=["one backtest", "a grid of 1,000 settings", "that grid on 20 walk-forward folds"])
repeat_table["seconds"] = repeat_table["runs of the rule"] * state_seconds
repeat_table["minutes"] = repeat_table["seconds"] / 60
display(repeat_table.round(2))
```

**How to read the output.** One run takes about 140 milliseconds, which is negligible. A search over 1,000 settings takes about 2.4 minutes, and the same search repeated on 20 walk-forward folds (20 successive test periods, lecture 07) takes about 48 minutes. The loop is the same in every row of the table, and only the number of times it runs has changed.

**What to look for.** There are two options. One is to find a vectorised trick for this particular rule. Such tricks exist for simple cases, they are hard to read, and they stop working when a rule is added, for example a stop-loss. The other is to keep the loop exactly as written and have it compiled. That is the next section.

**Common mistake.** Replacing a stateful rule with the memoryless `np.where` version because it is fast. It is a different strategy: on this data it changes position on rows where the band rule holds.

---
## 6. Numba: compile the loop

**The problem.** The band rule needs a loop, and the interpreter runs loops slowly. **Numba** is a library that compiles a Python function to machine code, so the loop stays as written and the interpreter no longer runs it.

**Prerequisites:** sections 2 and 5.

### 6.1 The decorator

The function below is the loop from the body of `strategies.band_state_machine`, copied. Three things differ from the library version, and none of them is in the loop itself:

1. There is a line `@njit` above the `def`.
2. The input is a numpy array of scores, not a pandas Series.
3. The result is returned as a numpy array.

```python
@njit
def band_states(score_values, entry, exit_level):
    # The loop of strategies.band_state_machine on a numpy array, compiled by Numba.
    states = np.zeros(len(score_values))
    state = 0.0                                        # start flat
    for step, current_score in enumerate(score_values):
        if np.isnan(current_score):
            pass                                       # no score yet (warm-up) or a gap: keep the state
        elif state == 0.0:
            if current_score > entry:
                state = -1.0                           # too high: short
            elif current_score < -entry:
                state = 1.0                            # too low: long
        elif state == -1.0:
            if current_score < -entry:
                state = 1.0                            # went from too high to too low in one step: flip
            elif current_score <= exit_level:
                state = 0.0                            # came back down: close the short
        elif state == 1.0:
            if current_score > entry:
                state = -1.0                           # flip the other way
            elif current_score >= -exit_level:
                state = 0.0                            # came back up: close the long
        states[step] = state
    return states


start = time.perf_counter()
compiled_states = band_states(score_values, 2.0, 0.5)              # first call: Numba compiles, then runs
first_call_seconds = time.perf_counter() - start

print("same answer as the library:", np.array_equal(compiled_states, states.to_numpy()))
numba_table = timing_table({
    "Python loop (strategies.band_state_machine)": state_seconds,
    "Numba, first call (compile and run)": first_call_seconds,
    "Numba, every later call": best_time(band_states, score_values, 2.0, 0.5),
}, len(score_values))
display(numba_table.round(3))
plot_timings(numba_table, "The band rule on 500,000 rows")
```

**The code, line by line.**

- `@njit` is a **decorator**: a line starting with `@` placed directly above a `def`. It passes the function that follows through another function and keeps the result under the same name. `@njit` above `def band_states` does the same as writing `band_states = njit(band_states)` after it, which is the form used in **Start here**.
- The body is ordinary Python and ordinary numpy: `np.zeros`, `enumerate`, `np.isnan`, `if` and `elif`. Nothing in it is special to Numba.
- `score_values` was made in section 3.2 with `score.to_numpy()`. Numba compiles code that works on numpy arrays and numbers. It has no type for a pandas Series (section 6.3).

**How to read the output.**

- The compiled function returns the same states as the library function on all 500,000 rows.
- The library's Python loop takes about 140 milliseconds.
- The first call of the compiled function takes about 90 milliseconds. Nearly all of that is Numba compiling.
- Every later call takes about 0.40 milliseconds, which is about 0.80 nanoseconds per row and about 360 times faster than the Python loop.

With the numbers of section 5, the search over 20,000 runs falls from about 48 minutes to about 8.0 seconds.

### 6.2 What happened on the first call

- A **compiler** translates source code into machine code. In the language C the compiler runs as a separate step before the program starts, and the types of all variables are written in the source. That is **ahead-of-time compilation**.
- **Just-in-time (JIT) compilation** is compiling a function while the program is already running, at the moment the function is first called. Numba is a JIT compiler. Both kinds of compilation end in machine code of similar speed. They differ in when the work is done and where the types come from: a JIT compiler reads the types from the arguments of the actual call, and the compile time is spent during the run.
- **Type inference** is how Numba gets the types. On the first call it reads from the arguments that `score_values` is an array of `float64` and that `entry` and `exit_level` are `float64` numbers. From those it works out the type of every variable in the function, and then produces machine code for exactly those types. This is what removes the type look-ups and the boxing of section 2.

The compiled code is kept in memory for the rest of the session, so later calls run at full speed. It is kept **per combination of argument types**. A call with different types is compiled again, as the next cell shows.

```python
print("compiled versions before:", len(band_states.signatures))

start = time.perf_counter()
band_states(score_values, 2, 0.5)                      # entry passed as the whole number 2, not as 2.0
new_type_seconds = time.perf_counter() - start

print("compiled versions after: ", len(band_states.signatures))
signature_table = pd.DataFrame(
    [[str(argument_type) for argument_type in signature] for signature in band_states.signatures],
    columns=["score_values", "entry", "exit_level"],
).rename_axis("compiled version")
display(signature_table)
print(f"the call with entry=2 took {new_type_seconds * 1000:.1f} milliseconds")
```

**How to read the output.** Writing `2` where the earlier call had `2.0` changed the type of `entry` from `float64` to `int64`. Numba had no machine code for that combination, compiled a second version, and the call took about 43 milliseconds where a call with known types takes about 0.40. The table lists the two versions. `array(float64, 1d, C)` means a one-dimensional array of `float64` stored as one continuous block, and `readonly` appears because `to_numpy()` in pandas 3 returns an array that cannot be written to.

**What to look for.** Pass the same types every time: `float64` arrays, and numbers written with a decimal point or wrapped in `float(...)`. A parameter search that mixes `2` and `2.5` compiles twice.

### 6.3 What Numba compiles and what it refuses

Numba supports a subset of Python and numpy. Inside an `@njit` function:

| Works | Does not work |
|---|---|
| Numbers, `True` / `False`, arithmetic, comparisons | pandas Series and DataFrames |
| `for`, `while`, `if`, `range`, `enumerate` | Calls into statsmodels, scikit-learn or scipy |
| numpy arrays: indexing, slicing, `len`, `.shape` | Reading files, plotting, `display` |
| Many numpy functions: `np.zeros`, `np.sqrt`, `np.isnan`, `np.diff`, `np.sum`, `np.mean` | A list or dict that mixes types |
| Calling another `@njit` function | A variable that holds a float on one line and an array or text on another |

When a function uses something Numba has no type for, the first call raises a `TypingError` and nothing is compiled. The cell passes the pandas Series `score` in place of the array.

```python
try:
    band_states(score, 2.0, 0.5)                       # a pandas Series where a numpy array is needed
except TypingError as error:
    reason = [line for line in str(error).splitlines() if "Cannot determine" in line][0]
    print("TypingError:", reason.replace("\x1b[1m", "").replace("\x1b[0m", "").strip("- "))


def band_state_machine_fast(score, entry=2.0, exit_level=0.5):
    # pandas in and pandas out, with the loop in compiled code.
    compiled = band_states(score.to_numpy(dtype=float), float(entry), float(exit_level))
    return pd.Series(compiled, index=score.index, name="state")


fast_states = band_state_machine_fast(score, 2, 0.5)
print("wrapper equals the library result:", fast_states.equals(states))
print("compiled versions:", len(band_states.signatures))
```

**How to read the output.** The error names the problem: Numba cannot determine a type for a pandas Series. The wrapper `band_state_machine_fast` is the standard way to use a compiled loop in a project that works with pandas:

- `score.to_numpy(dtype=float)` takes the numbers out of the Series as a `float64` array.
- `float(entry)` and `float(exit_level)` make the two levels `float64` whatever the caller typed, so `entry=2` no longer triggers a new compilation. The count of compiled versions stays at 2.
- `pd.Series(compiled, index=score.index, ...)` puts the row labels back, so the result lines up with every other Series in the project (lecture 00b, section 6).

Keep pandas at the edges of the function and plain arrays inside the compiled part.

### 6.4 Three options

Options go in brackets after the decorator name.

| Option | What it does | When to use it | Risk |
|---|---|---|---|
| `@njit(cache=True)` | Saves the machine code in a file next to your `.py` file, so the next Python session loads it and skips compiling | A function in a `.py` module that you call in every session | The saved code is not rebuilt when a function it calls in another file changes. Delete the `__pycache__` folder after such a change |
| `@njit(parallel=True)` | Runs the passes of a `prange` loop on several processor cores at once (section 7) | Many independent runs: a grid of settings, many pairs | Wrong results if the passes are not independent |
| `@njit(fastmath=True)` | Allows the compiler to reorder floating-point arithmetic and to assume that no value is `NaN` or infinite | Almost never in this kind of work | Price data contains `NaN` (warm-up rows, gaps), and results change in the last digits |

A function in a module, with the cache switched on, looks like this:

```python
# my_project/rules.py
import numpy as np
from numba import njit


@njit(cache=True)
def band_states(score_values, entry, exit_level):
    ...
```

**Common mistakes.**

- Timing the first call and concluding that Numba is slow. Call the function once before timing it.
- Putting `@njit` on a function that mostly calls pandas or statsmodels. It fails with a `TypingError`. Compile the inner loop only.
- Putting `@njit` on a function that is already one vectorised numpy line. The loop is already compiled, so there is little left to gain.
- Mixing whole numbers and decimals in the arguments, so that the function is compiled more than once.
- Changing an array inside a compiled function without meaning to. Arrays are passed without copying, so a line such as `score_values[0] = 0.0` inside the function changes the caller's array.

---
## 7. Many backtests at once: a grid across threads

**The problem.** To choose the entry and exit levels, a common first step is a **grid search**: run the rule for every combination on a list of entry levels and a list of exit levels, and record the profit of each. Each run is independent of the others, so several can run at the same time.

**Prerequisites:** section 6.

A warning before the code. The best cell of a grid is the best partly by luck, and its profit overstates what the rule will make on new data. Lecture 07 covers how to run a search whose result holds on new data. This section is only about how long the search takes.

**The words.**

- A **core** is one of the independent processing units inside a processor. A machine with 8 cores can execute 8 streams of instructions at the same moment.
- A **thread** is one stream of instructions inside a running program. The threads of one program share its memory, so all of them can read the same array without copying it. The nearest related idea is a **process**, a separately running program with its own memory. Both let work run on several cores at once. Threads share data without copying and can overwrite each other's results, while processes are isolated and data has to be copied between them.
- `prange` ("parallel range") is Numba's replacement for `range` in the loop you want split across threads. It only has an effect in a function decorated with `@njit(parallel=True)`.
- A **data race** is what goes wrong when two threads write to the same variable at the same time: the result depends on which one happened to write last. The loop below avoids it because each pass writes only to its own row of the output array.

The profit of one setting reuses `band_states` from section 6 and the profit line from **Start here**.

```python
@njit
def rule_profit(score_values, spread_values, entry, exit_level):
    # Total profit of the band rule: the state held coming into each row times the move of the spread on that row.
    rule_states = band_states(score_values, entry, exit_level)       # a compiled function calling a compiled function
    return np.sum(rule_states[:-1] * np.diff(spread_values))


@njit
def grid_profit(score_values, spread_values, entries, exits):
    profits = np.zeros((len(entries), len(exits)))                   # one row per entry level, one column per exit level
    for entry_number in range(len(entries)):
        for exit_number in range(len(exits)):
            profits[entry_number, exit_number] = rule_profit(
                score_values, spread_values, entries[entry_number], exits[exit_number])
    return profits


@njit(parallel=True)
def grid_profit_parallel(score_values, spread_values, entries, exits):
    profits = np.zeros((len(entries), len(exits)))
    for entry_number in prange(len(entries)):                        # prange: these passes are shared out across threads
        for exit_number in range(len(exits)):
            profits[entry_number, exit_number] = rule_profit(        # each pass writes only its own row of `profits`
                score_values, spread_values, entries[entry_number], exits[exit_number])
    return profits


def grid_profit_python(score, spread, entries, exits):
    # The same grid with the library's Python loop, as the reference answer.
    profits = np.zeros((len(entries), len(exits)))
    spread_changes = spread.diff()
    for entry_number, entry in enumerate(entries):
        for exit_number, exit_level in enumerate(exits):
            rule_states = strategies.band_state_machine(score, entry, exit_level)
            profits[entry_number, exit_number] = (rule_states.shift(1) * spread_changes).sum()
    return profits
```

**The code, line by line.**

- `rule_profit` calls `band_states`. One `@njit` function may call another, and the call costs nothing extra.
- `rule_states[:-1] * np.diff(spread_values)` is the profit line of **Start here**, now inside compiled code.
- `grid_profit` fills a table with one row per entry level and one column per exit level.
- `grid_profit_parallel` differs in two places only: `parallel=True` in the decorator and `prange` in the outer loop. The inner loop stays a `range`, so each thread works through whole rows of the table.
- `grid_profit_python` does the same with the library function and pandas. It exists to check the answer and to give a baseline time.

**Threads on a shared machine.** By default Numba uses one thread per core of the machine. On a machine you share with other people that takes every core, slows everyone's work, and slows yours when two people do it at once. `numba.set_num_threads(n)` limits it. The cell below uses 4, or fewer on a machine with fewer than 4 cores. Ask whoever runs the machine what limit they expect.

```python
grid_rows = 200_000
grid_score = score.iloc[:grid_rows]
grid_spread = spread.iloc[:grid_rows]
entries = np.array([1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75])
exits = np.array([0.0, 0.25, 0.5, 0.75])
grid_arguments = (grid_score.to_numpy(), grid_spread.to_numpy(), entries, exits)

thread_count = min(4, numba.config.NUMBA_NUM_THREADS)       # NUMBA_NUM_THREADS is the number of cores Numba found
numba.set_num_threads(thread_count)
print("cores Numba found:", numba.config.NUMBA_NUM_THREADS, "  threads it will use:", numba.get_num_threads())

compiled_grid = grid_profit(*grid_arguments)                # first calls: compile both versions
parallel_grid = grid_profit_parallel(*grid_arguments)

start = time.perf_counter()
python_grid = grid_profit_python(grid_score, grid_spread, entries, exits)
python_grid_seconds = time.perf_counter() - start
print("compiled grid equals the Python grid:", np.allclose(compiled_grid, python_grid))
print("parallel grid equals the Python grid:", np.allclose(parallel_grid, python_grid))

grid_table = timing_table({
    "library Python loop, 32 runs": python_grid_seconds,
    "Numba, one thread": best_time(grid_profit, *grid_arguments),
    f"Numba, {thread_count} threads (prange)": best_time(grid_profit_parallel, *grid_arguments),
}, grid_rows * len(entries) * len(exits))
display(grid_table.round(3))
plot_timings(grid_table, "A grid of 32 settings on 200,000 rows")

profit_table = pd.DataFrame(compiled_grid, index=pd.Index(entries, name="entry level"),
                            columns=pd.Index(exits, name="exit level"))
display(profit_table.round(0))
```

**How to read the output.**

- Both compiled grids equal the grid computed with the library function.
- The library's Python loop takes about 1.8 seconds for the 32 runs.
- The compiled grid on one thread takes about 11 milliseconds, about 160 times faster.
- On 4 threads it takes about 3.7 milliseconds, about 3.1 times faster than one thread.
- The last table is the result of the search: total profit for each pair of levels, on a made-up spread that was built to revert. Every cell is positive because the reversion was planted in the data. On real data most grids are not like this.

**What to look for.** 4 threads did not give 4 times the speed, because starting the threads and sharing out the work takes time, the 8 rows of the grid do not divide into equal amounts of work, and all threads read the same arrays through the same memory. The gain from threads grows with the size of each piece of work and is always below the number of threads. The step from the interpreter to compiled code was worth far more than the step from one thread to several, so compile first and add threads only if it is still too slow.

**Common mistakes.**

- Using `prange` on a loop whose passes depend on each other, such as the loop over time inside `band_states`. Row $t$ needs the state of row $t-1$, so those passes cannot run at the same time. Parallelise across runs, never across time inside one run.
- Having two passes write to the same element of an array. Give each pass its own row or cell.
- Taking every core of a shared machine.
- Picking the best cell of the grid and reporting its profit as what the rule earns (lecture 07).

---
## 8. Latency: one new row at a time

**The problem.** Sections 3 to 7 reduced run time: the time to process a whole history. A live rule faces a different question. One new value arrives, and the z-score of that row is needed before the next value arrives. The history is long and only one row is new.

**Prerequisites:** section 3.1 and the rolling statistics of lecture 00b, section 4.3.

Three ways to get the z-score of the newest row, with a window of $w$ rows and $n$ rows of history:

1. **Recompute everything.** Call `signals.zscore` on the whole history and keep the last value. The work is proportional to $n$, and $n$ grows all day.
2. **Recompute the last window.** Take the last $w$ values and compute their mean and standard deviation. The work is proportional to $w$.
3. **Update running sums.** Keep two numbers, the sum of the window and the sum of its squares. When a value arrives, add it and remove the value that left the window. The work is the same whatever $w$ and $n$ are.

How the work grows with the size of the input is the **time complexity** of a method. It is written $O(n)$ for "proportional to $n$", $O(w)$ for "proportional to $w$" and $O(1)$ for "constant". The nearest related measure is the run time in seconds from section 1. Both describe cost, but seconds are measured on one machine for one input, while time complexity says how the cost changes when the input grows, on any machine.

**The update.** Let $S_1$ be the sum of the $w$ values in the window and $S_2$ the sum of their squares. When $x_{\text{new}}$ arrives and $x_{\text{old}}$ leaves:

$$S_1 \leftarrow S_1 + x_{\text{new}} - x_{\text{old}}, \qquad S_2 \leftarrow S_2 + x_{\text{new}}^2 - x_{\text{old}}^2$$

The arrow means "replace the value on the left with the value on the right". The mean and the variance of the window then follow from the two sums:

$$\bar{x} = \frac{S_1}{w}, \qquad s^2 = \frac{S_2 - S_1^2 / w}{w - 1}, \qquad z = \frac{x_{\text{new}} - \bar{x}}{\sqrt{s^2}}$$

- $\bar{x}$ is the mean of the window.
- $s^2$ is its variance with the divisor $w - 1$, the one pandas uses. $s$ is the standard deviation.

**Worked by hand** with $w = 3$. The window holds 10, 12, 14, so $S_1 = 36$ and $S_2 = 100 + 144 + 196 = 440$. The value 16 arrives and 10 leaves.

- $S_1 = 36 + 16 - 10 = 42$ and $S_2 = 440 + 256 - 100 = 596$.
- $\bar{x} = 42 / 3 = 14$.
- $s^2 = (596 - 42^2 / 3) / 2 = (596 - 588) / 2 = 4$, so $s = 2$.
- $z = (16 - 14) / 2 = 1$.

Check: the window is now 12, 14, 16. Its mean is 14, the deviations are $-2, 0, 2$, their squares sum to 8, and $8 / 2 = 4$.

The cell feeds 200 new rows, one at a time, to each of the three methods, after a history of 100,000 rows.

```python
window = 100
history_rows = 100_000
update_count = 200
stream_values = spread.to_numpy()[: history_rows + update_count]     # the history, then the 200 rows that arrive


def latest_scores_full(values, history_rows, window):
    latest = []
    for rows_so_far in range(history_rows + 1, len(values) + 1):     # one pass per arriving row
        seen = pd.Series(values[:rows_so_far])
        latest.append(signals.zscore(seen, window).iloc[-1])         # z-score of every row, then keep the last one
    return latest


def latest_scores_window(values, history_rows, window):
    latest = []
    for rows_so_far in range(history_rows + 1, len(values) + 1):
        recent = values[rows_so_far - window : rows_so_far]          # only the last `window` rows
        latest.append((recent[-1] - recent.mean()) / recent.std(ddof=1))
    return latest


def latest_scores_running(values, history_rows, window):
    first_window = values[history_rows - window : history_rows]
    sum_values = first_window.sum()                                  # S1: the sum of the window
    sum_squares = (first_window ** 2).sum()                          # S2: the sum of its squares
    latest = []
    for rows_so_far in range(history_rows + 1, len(values) + 1):
        new_value = values[rows_so_far - 1]                          # the row that just arrived
        old_value = values[rows_so_far - 1 - window]                 # the row that just left the window
        sum_values += new_value - old_value
        sum_squares += new_value ** 2 - old_value ** 2
        mean = sum_values / window
        variance = (sum_squares - sum_values ** 2 / window) / (window - 1)
        latest.append((new_value - mean) / variance ** 0.5)
    return latest


full_scores = latest_scores_full(stream_values, history_rows, window)
latency_table = pd.DataFrame({
    "microseconds per update": [
        best_time(latest_scores_full, stream_values, history_rows, window, repeats=1) / update_count * 1e6,
        best_time(latest_scores_window, stream_values, history_rows, window) / update_count * 1e6,
        best_time(latest_scores_running, stream_values, history_rows, window) / update_count * 1e6,
    ],
    "largest difference from method 1": [
        0.0,
        np.abs(np.array(latest_scores_window(stream_values, history_rows, window)) - full_scores).max(),
        np.abs(np.array(latest_scores_running(stream_values, history_rows, window)) - full_scores).max(),
    ],
}, index=["1. recompute the whole history", "2. recompute the last window", "3. update running sums"])
latency_table["times faster than the first"] = (latency_table["microseconds per update"].iloc[0]
                                                / latency_table["microseconds per update"])
display(latency_table.round({"microseconds per update": 3, "times faster than the first": 0}))
```

**The code, line by line.**

- Each function loops over the 200 arriving rows. `rows_so_far` is how many rows exist at that moment, so `values[:rows_so_far]` is everything seen and nothing later.
- Method 1 builds a Series of the whole history and calls the library function. Method 2 slices the last 100 values. Method 3 touches two values per update: the newest and the one that left.
- `variance ** 0.5` is the square root.

**How to read the output.**

- Recomputing the whole history costs about 1,500 microseconds per update, and it would cost more with every row added to the history.
- Recomputing the last window costs about 4.1 microseconds, about 360 times less.
- Updating the running sums costs about 0.40 microseconds, about 3,700 times less than the first method. No compiler was involved, only the method changed.
- The middle column is the largest gap between each method's 200 z-scores and those of method 1. Both are rounding in the last digits of a `float64`.

**What to look for.** This is the same idea that made `rolling` fast in section 3.1, written out by hand. It also shows the order in which to look for speed: first do less work, then run the remaining work faster.

**When it breaks.** The running sums are never recomputed, so rounding errors accumulate over millions of updates. The variance line also subtracts two nearly equal numbers when the values are large and their spread is small, for example prices near 2,500 that move by 0.1, and that subtraction loses digits (lecture 00b, section 10.3). Two habits keep it accurate: subtract a fixed reference level, such as the first price, from every value before summing, and rebuild both sums from the window every few thousand updates.

**Common mistakes.**

- Calling a whole-history function inside a loop over arriving rows. A backtest written that way does work proportional to $n^2$ in total.
- Using the divisor $w$ in one place and $w - 1$ in another.
- Forgetting to remove the value that left the window, which turns the rolling statistic into a statistic of the whole history.

---
## 9. Loading data faster

**The problem.** Every session starts by reading a file. For a large CSV that can take longer than all the calculations that follow, and it is repeated every time the notebook restarts.

**Prerequisites:** `pd.read_csv` and lecture 00b, section 10 (`usecols`, `dtype`, `chunksize`).

A CSV file is a **text format**: every number is stored as the characters you would type, and reading it means converting characters to numbers, one digit at a time. The nearest related kind of file is a **binary format**, which stores the same bytes the numbers occupy in memory, so loading is mostly copying. Both hold the same table, but a text file can be opened by any program and read by a person, while a binary file loads many times faster and can only be opened by software written for that format.

Five things reduce load time or memory, in the order to try them:

| Step | What it does | Saves |
|---|---|---|
| `usecols=[...]` | Converts only the columns you name | Time and memory |
| `dtype=...` with `float32` | Stores each number in 4 bytes, not 8 | Memory, at a cost in precision (lecture 00b, section 10.1) |
| `chunksize=n` | Holds only $n$ rows in memory at a time | Memory. It is not faster |
| Save a binary copy once, load the copy afterwards | Skips the conversion from text | Time |
| Keep only the arrays you need with `np.save` | Stores one array as raw bytes | Time and memory |

The sample files of this library are too small to time, so the cell writes a made-up quote file of 300,000 rows to a temporary folder, which is deleted at the end of the cell.

```python
file_rows = 300_000
made_up_mid = 100 + random_generator.normal(0, 0.05, file_rows).cumsum()
made_up_quotes = pd.DataFrame({
    "Time": pd.date_range("2024-01-02 09:30:00", periods=file_rows, freq="s"),
    "BID": (made_up_mid - 0.05).round(2),
    "BID_VOL": random_generator.integers(1, 20, file_rows),
    "ASK": (made_up_mid + 0.05).round(2),
    "ASK_VOL": random_generator.integers(1, 20, file_rows),
})


def megabytes(table):
    return table.memory_usage(deep=True).sum() / 1e6


with tempfile.TemporaryDirectory() as folder_name:           # a folder that is deleted when this block ends
    csv_path = Path(folder_name) / "quotes.csv"
    pickle_path = Path(folder_name) / "quotes.pkl"
    array_path = Path(folder_name) / "mid.npy"
    made_up_quotes.to_csv(csv_path, index=False)

    def read_whole():
        return pd.read_csv(csv_path, parse_dates=["Time"])

    def read_two_columns():
        return pd.read_csv(csv_path, usecols=["BID", "ASK"])

    def read_two_columns_small():
        return pd.read_csv(csv_path, usecols=["BID", "ASK"], dtype={"BID": "float32", "ASK": "float32"})

    def mean_mid_in_chunks():
        total, rows_seen = 0.0, 0
        for chunk in pd.read_csv(csv_path, usecols=["BID", "ASK"], chunksize=50_000):
            total += ((chunk["BID"] + chunk["ASK"]) / 2).sum()       # running total (lecture 00b, section 10.3)
            rows_seen += len(chunk)
        return total / rows_seen

    def read_pickle_copy():
        return pd.read_pickle(pickle_path)

    def read_array_copy():
        return np.load(array_path)

    whole_table = read_whole()
    whole_table.to_pickle(pickle_path)                                # the binary copy of the whole table, written once
    np.save(array_path, ((whole_table["BID"] + whole_table["ASK"]) / 2).to_numpy())   # one array: the mid price

    one_chunk = next(iter(pd.read_csv(csv_path, usecols=["BID", "ASK"], chunksize=50_000)))
    load_table = pd.DataFrame({
        "milliseconds": [best_time(reader) * 1000 for reader in
                         (read_whole, read_two_columns, read_two_columns_small, mean_mid_in_chunks,
                          read_pickle_copy, read_array_copy)],
        "megabytes in memory": [megabytes(read_whole()), megabytes(read_two_columns()),
                                megabytes(read_two_columns_small()), megabytes(one_chunk),
                                megabytes(read_pickle_copy()), read_array_copy().nbytes / 1e6],
    }, index=["read_csv, every column", "read_csv, usecols (2 price columns)", "read_csv, usecols and float32",
              "read_csv in chunks of 50,000 (running mean)", "read_pickle (binary copy, every column)",
              "np.load (binary copy, mid price only)"])
    load_table["times faster than the first"] = load_table["milliseconds"].iloc[0] / load_table["milliseconds"]
    file_megabytes = pd.Series({"quotes.csv": csv_path.stat().st_size / 1e6, "quotes.pkl": pickle_path.stat().st_size / 1e6,
                                "mid.npy": array_path.stat().st_size / 1e6}, name="megabytes on disk")
    same_mean = np.isclose(mean_mid_in_chunks(), read_array_copy().mean())

display(load_table.round(3))
display(file_megabytes.to_frame().round(1))
print("mean mid from chunks equals mean mid from the array:", same_mean)
plot_timings(load_table, "Loading a 300,000-row quote file")
```

**The code, line by line.**

- `tempfile.TemporaryDirectory()` creates an empty folder and deletes it, with everything in it, when the `with` block ends. Nothing is left on disk.
- Each `read_...` function is one way to load the data. They take no arguments, so `best_time(reader)` can time each one.
- `whole_table.to_pickle(pickle_path)` writes the table in pandas' binary format, and `pd.read_pickle` loads it back with the same columns, types and index.
- `np.save` writes one numpy array, and `np.load` reads it back.
- `next(iter(...))` takes the first chunk from a chunked reader, to measure how much memory one chunk uses.

**How to read the output.**

- Reading every column of the CSV takes about 18 milliseconds and the table uses about 12 megabytes.
- `usecols` with the two price columns takes about 10 milliseconds and 4.8 megabytes: columns that are never converted cost almost nothing.
- Adding `float32` halves the memory again, to 2.4 megabytes, and does not make the read faster.
- Reading in chunks takes about 11 milliseconds, about the same as reading the two columns in one go. What changes is the memory: one chunk is 0.80 megabytes however long the file is.
- Loading the binary copy of the whole table takes about 0.64 milliseconds, about 29 times faster than reading the CSV, and loading the one saved array takes about 0.089.
- The second table gives the file sizes. The CSV is 11.1 megabytes and the pickle copy 12.0. The binary copy is faster to load, not smaller.

**What to look for.** Chunking is a memory tool, not a speed tool. The speed comes from converting less text: fewer columns, or no text at all. The usual pattern is to convert once and load the copy afterwards:

```python
if not pickle_path.exists():                         # first session only: read the text file and save a binary copy
    pd.read_csv(csv_path, parse_dates=["Time"]).to_pickle(pickle_path)
quotes = pd.read_pickle(pickle_path)                 # every session: load the copy
```

**When it breaks.**

- `pd.read_pickle` can run code stored inside the file. Only load pickle files you wrote yourself.
- A pickle file written by one version of pandas may not load in another. Keep the original CSV, and treat the binary copy as something you can delete and rebuild.
- The copy does not update itself. If the CSV changes, delete the copy.
- **Parquet** is the binary table format most data teams use. It is smaller on disk and can be read by other languages. `DataFrame.to_parquet` and `pd.read_parquet` need the `pyarrow` package, which this library does not install. If your machine has it, prefer Parquet to pickle.

**Common mistakes.**

- Re-reading the CSV in every notebook cell that needs the data. Load once, near the top, into one variable.
- Expecting `chunksize` to make a read faster.
- Storing prices as `float32` to save memory and then computing returns without converting back and rounding (lecture 00b, section 10.1).

---
## 10. On the sample data: is any of this worth doing?

**The problem.** Every timing so far used made-up data of 200,000 rows or more. The practice files in this library are much smaller. This section runs the same job on one of them and asks whether the tools of this lecture change anything.

The file is `pair_quotes_10s.csv`: anonymised practice data with five days of quotes for two assets called OAK and ELM, one row every 10 seconds (lecture 00b, section 10, and lecture 09). The job: load the file, compute the OAK mid price, its z-score over 100 rows, and the band rule. The rule is run only to time it. Nothing in this section says the rule makes money on this file.

```python
quote_path = data.SAMPLE_DIR / "pair_quotes_10s.csv"


def load_sample():
    return pd.read_csv(quote_path, parse_dates=["Time"], index_col="Time")


real_quotes = load_sample()
oak_mid = (real_quotes["OAK_BID"] + real_quotes["OAK_ASK"]) / 2
real_score = signals.zscore(oak_mid, 100)
real_score_values = real_score.to_numpy()
print("rows:", len(real_quotes))
print("same states from both versions:",
      np.array_equal(band_states(real_score_values, 2.0, 0.5), strategies.band_state_machine(real_score).to_numpy()))

real_seconds = pd.Series({
    "read the CSV": best_time(load_sample),
    "z-score (signals.zscore)": best_time(signals.zscore, oak_mid, 100),
    "band rule, library Python loop": best_time(strategies.band_state_machine, real_score, 2.0, 0.5),
    "band rule, Numba (after compiling)": best_time(band_states, real_score_values, 2.0, 0.5),
})
display((real_seconds * 1000).to_frame("milliseconds").round(3))

saved_per_run = real_seconds["band rule, library Python loop"] - real_seconds["band rule, Numba (after compiling)"]
print(f"time saved per run: {saved_per_run * 1000:.2f} milliseconds")
print(f"compile time measured in section 6.1: {first_call_seconds * 1000:.0f} milliseconds")
print(f"runs needed before the time saved exceeds the compile time: {first_call_seconds / saved_per_run:.0f}")
```

**How to read the output.**

- The file has 9,010 rows. Reading it takes about 0.90 milliseconds, the z-score about 0.20 and the library's band rule about 2.6. The whole job is done in about 3.7 milliseconds, with no optimisation at all.
- Numba cuts the band rule to about 0.0084 milliseconds, which saves about 2.6 milliseconds per run.
- Compiling cost about 90 milliseconds in section 6.1. The time saved exceeds that after about 35 runs.

**What to look for.** For one run on a file of this size, compiling costs far more time than it saves, and the whole job already finishes in a few milliseconds. On this data nothing in this lecture is worth doing for a single backtest. It becomes worth doing when the number of rows times the number of runs is large: a year of 10-second quotes (about 3 million rows), a grid search, a walk-forward loop or a bootstrap (lectures 06 and 07). With $c$ the compile time and $d$ the time saved per run, the time saved exceeds the compile time after $c / d$ runs, which is the last number printed.

**Common mistake.** Optimising a job that already runs in less time than it takes to read its result. Measure first, and stop when the job is fast enough for what you use it for.

---
## 11. The order to work in

| Step | Do this | Section |
|---|---|---|
| 1 | Measure. Time the stages and find the one that takes the time | 1 |
| 2 | Do less work. Load once, compute once outside the loop, update running sums in place of recomputing | 8, 9 |
| 3 | Vectorise everything that has no state: arithmetic, `diff`, `np.where`, `rolling`, `cumsum`. Remove `iterrows`, `apply(axis=1)` and `pd.concat` in a loop | 3, 4 |
| 4 | Compile the loops that have state with `@njit`, on numpy arrays, with pandas at the edges | 5, 6 |
| 5 | Run independent backtests across threads with `prange`, with a limit on the thread count | 7 |
| After every step | Check the fast version against the slow one, and measure again | all |

Stop as soon as the job is fast enough. Each step makes the code a little harder to read, and code that others copy should stay as plain as the speed allows.

## Common mistakes

- **Optimising without measuring.** The slow line is rarely the one you would guess (section 1.3).
- **Not checking the answer.** Keep the slow version and compare with `np.allclose` on real-sized data, including the `NaN` rows.
- **Comparing decimals with `==`** (Start here).
- **Looping over a numpy array in Python.** It is slower than looping over a list (section 2).
- **`iterrows`, `apply(axis=1)` and growing a table with `pd.concat`** (section 4).
- **Replacing a stateful rule with a memoryless one** because the memoryless one vectorises (section 5).
- **Timing Numba's first call**, or changing argument types between calls (section 6).
- **Putting `@njit` on pandas code** (section 6.3).
- **`prange` over time**, or over passes that write to the same place (section 7).
- **Taking every core of a shared machine** (section 7).
- **Recomputing a whole history for every new row** (section 8).
- **Expecting `chunksize` to speed up a read** (section 9).
- **Loading a pickle file from someone else** (section 9).

## Summary

- **Run time** is the total for a job, and **latency** is the time for one input. Measure both with `time.perf_counter`, repeat, and keep the shortest run.
- **Amdahl's law:** speeding up a part that takes a share $f$ of the time can never make the job more than $1 / (1 - f)$ times faster. Find the large $f$ first.
- A Python loop is slow because the **interpreter** repeats type look-ups and **boxing** on every pass. The arithmetic itself is a small part of the cost.
- **Vectorisation** moves the loop into compiled numpy or pandas code: `np.diff`, `np.where`, `cumsum`, `rolling`. It costs memory for intermediate arrays.
- A loop with **state** (a recurrence with your own branches) cannot be vectorised by a ready-made call. Compile it with Numba's `@njit`.
- Numba is a **just-in-time compiler**: the first call compiles for the argument types it sees, and later calls run machine code. It compiles numbers, loops and numpy arrays, and refuses pandas objects.
- `prange` with `parallel=True` runs independent passes on several cores. Limit the threads with `numba.set_num_threads`.
- For one new row, update running sums: constant work per update, where recomputing the history is $O(n)$.
- Loading is faster with fewer columns and with a binary copy. Chunks save memory, not time.
- On the 9,010-row sample file none of this is needed for a single run. It is worth doing when rows times runs is large.

## Check your understanding

1. You time a function once and get 41 milliseconds, then four more times and get 35, 36, 35 and 52. Which number do you report, and why?
2. A job takes 60 seconds: 45 in a Python loop and 15 reading a CSV. You make the loop 50 times faster. What is the new run time, and what is the largest speed-up any further work on the loop could add?
3. Why is a Python `for` loop over a numpy array slower than the same loop over a list?
4. Which of these can be replaced by an array call, and which need a loop: (a) the change in price from the previous row, (b) a position that is $-1$ whenever the score is above 2, (c) a position that is closed by a stop-loss and then stays closed until the score returns to 0?
5. A function decorated with `@njit` takes 300 milliseconds on its first call and 1 millisecond on its second. What happened in the first call? Give one way to make a later call slow again by accident.
6. You pass a DataFrame to an `@njit` function and get a `TypingError`. What is the fix?
7. Why can the loop over entry levels in section 7 use `prange`, while the loop over rows inside `band_states` cannot?
8. A window holds 4, 6, 8 ($w = 3$). The value 10 arrives and 4 leaves. Update $S_1$ and $S_2$ and compute the z-score of the new value.
9. Reading a CSV in chunks took as long as reading it whole. Was `chunksize` used wrongly?
10. Your whole backtest takes 80 milliseconds, and compiling its loop with Numba takes 400. You run it once a day. Should you compile it?

## Answers

**Q0.1.** Changes are 3 and $-1$. Positions held coming in are 2 and $-1$. Profit is $2 \cdot 3 + (-1) \cdot (-1) = 7$.

**Q0.2.** The move from row $t-1$ to row $t$ is earned by the position chosen at the end of row $t-1$. `positions[:-1]` pairs each change with the earlier position. `positions[1:]` would pair it with the position chosen after the move, which uses information from the future.

**Q0.3.** No. They differ in the 13th significant digit, which is rounding from adding the same numbers in a different order. `np.isclose` reports them as equal.

**Q1.** 35 milliseconds, the shortest. Disturbances only add time, so the shortest run is closest to the cost of the code. The 52 was a disturbed run.

**Q2.** $15 + 45 / 50 = 15.9$ seconds. The loop is now 0.9 of those seconds, so removing it completely would give 15 seconds: at most a further factor of $15.9 / 15 = 1.06$. The CSV read is now the part to work on.

**Q3.** The array stores unboxed numbers, so each pass has to build a new boxed object for the element before the interpreter can use it. The list already holds boxed objects.

**Q4.** (a) is an array call: `np.diff` or `.diff()`. (b) is an array call: `np.where(score > 2, -1.0, 0.0)`. (c) needs a loop: whether the position is open at a row depends on whether the stop-loss fired at an earlier row, which is state.

**Q5.** The first call compiled the function for the types of its arguments and then ran it. A later call with a different type, for example the whole number `2` where `2.0` was passed before, or a `float32` array where a `float64` array was passed before, compiles a new version.

**Q6.** Take the columns out as numpy arrays with `.to_numpy()` and pass those. Wrap the compiled function in an ordinary Python function that converts on the way in and builds the Series or DataFrame on the way out.

**Q7.** Each entry level is a separate backtest that reads the same inputs and writes its own row of the output, so the passes are independent. Inside `band_states`, the state at row $t$ is computed from the state at row $t-1$, so the passes must run in order.

**Q8.** Before: $S_1 = 18$, $S_2 = 16 + 36 + 64 = 116$. After: $S_1 = 18 + 10 - 4 = 24$ and $S_2 = 116 + 100 - 16 = 200$. Mean $24 / 3 = 8$. Variance $(200 - 24^2 / 3) / 2 = (200 - 192) / 2 = 4$, so $s = 2$ and $z = (10 - 8) / 2 = 1$.

**Q9.** No. Chunks limit how much is in memory at one time. The same text is converted either way, so the time is about the same.

**Q10.** No. One run a day saves at most 80 milliseconds and spends 400 on compiling in every new session. With `cache=True` in a `.py` module the compiling happens once, and even then the gain is at most 80 milliseconds a day.

Next: lecture 01, Data and order books.