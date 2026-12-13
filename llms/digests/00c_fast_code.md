## 00c Fast code: vectorisation, Numba and loading data
Covers: timing code, why a Python loop is slow, array calls in place of loops, Numba `@njit` for loops with state, `prange` across threads, constant-time rolling updates, faster loading.
Terms: run time = total seconds for a job; latency = seconds from one input to its output; Amdahl's law = speeding up a share $f$ of a job by $k$ leaves $T((1-f) + f/k)$, at most $1/(1-f)$ faster; vectorisation = the loop over rows runs inside compiled numpy or pandas code; state = row $t$ needs the answer of row $t-1$; JIT compilation = Numba compiles a function at its first call, for the argument types of that call.
Method:
1. Time the stages with `time.perf_counter` (shortest of several runs). Work on the largest stage.
2. No state: `np.diff`, `np.where`, `cumsum`, `rolling`. Never `iterrows`, `apply(axis=1)`, `.loc` per cell or `pd.concat` inside a loop.
3. State (the loop in `band_state_machine`): copy the loop into an `@njit` function on `float64` arrays, pandas at the edges: `.to_numpy(dtype=float)` in, `pd.Series(..., index=...)` out.
4. Call once before timing. Keep argument types fixed: `2` and `2.0` compile two versions. `cache=True` belongs in a `.py` module. Avoid `fastmath=True`: price data holds NaN.
5. Independent runs: `@njit(parallel=True)` with `prange` over runs, never over time. Limit threads with `numba.set_num_threads` on a shared machine.
6. One new row: update the window sum $S_1$ and sum of squares $S_2$; $\bar{x} = S_1/w$, $s^2 = (S_2 - S_1^2/w)/(w-1)$. Rebuild the sums regularly.
7. Loading: `usecols`, then a binary copy (`to_pickle`, `np.save`). `chunksize` limits memory and is not faster.
8. Check each fast version against the slow one with `np.allclose(..., equal_nan=True)`.
Calls:
```python
import numpy as np
from numba import njit
from systematic import data, signals


@njit
def held_profit(prices, positions):
    total = 0.0
    for row in range(1, len(prices)):
        total += positions[row - 1] * (prices[row] - prices[row - 1])
    return total


spread = data.ou_process(5000, half_life=50, seed=0)
score_values = signals.zscore(spread, window=100).to_numpy()
positions = np.where(score_values > 2.0, -1.0, np.where(score_values < -2.0, 1.0, 0.0))
compiled_total = held_profit(spread.to_numpy(), positions)
array_total = (positions[:-1] * np.diff(spread.to_numpy())).sum()
print(np.isclose(compiled_total, array_total))
```
Breaks when: the first Numba call is timed; a Series or DataFrame is passed to `@njit` (`TypingError`); `prange` runs over a loop with state; a rule with state is replaced by the memoryless `np.where` rule; running sums lose digits on large values with small variance; a pickle from someone else is loaded; decimals are compared with `==`.
On the sample data: timings change per run and machine. Made-up 500,000-row spread: the library band rule takes about 140 milliseconds as a Python loop and about 0.40 compiled (about 360 times faster), after a first call of about 90. `pair_quotes_10s.csv` (9,010 rows): the whole job takes about 3.7 milliseconds, so compiling is not worth doing for one run. Numba is in the `dev` extra; no library function needs it.
