## 00 Python crash course
Imports used everywhere: `np`, `pd`, `plt`, and `from systematic import data` (each module is one `.py` file in `systematic/`).
Every library test returns a dict; every synthetic generator in `systematic.data` takes a `seed` so quoted results reproduce.
Repo rules taught here: simple returns are `prices[1:] / prices[:-1] - 1`; `np.std` divides by $n$, pandas by $n - 1$; detect NaN with `np.isnan` or `.isna()`; a random walk (`start + np.cumsum(steps)`) is the no-edge benchmark.
Start here covers Jupyter itself: a notebook is an `.ipynb` file of Markdown cells and code cells; the kernel runs the code cells and keeps every name until it is restarted, so results depend on run order. Restart the kernel and run all cells before trusting a number. The first code cell prints the Python and library versions as an environment check.
