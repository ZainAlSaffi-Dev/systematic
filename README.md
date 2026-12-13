# systematic

A reference library for building a **Delta-1 statistical arbitrage** project. It's written for people who haven't coded much, so every function has a docstring that explains it and comments on the lines that matter.

**Docs site:** https://zainalsaffi-dev.github.io/systematic/

## What's in here

There are three layers:

1. **Lectures** (`notebooks/`). Start here. Each notebook is a lecture that starts from zero: the problem it solves, the maths built up one symbol at a time, a small example worked by hand, the code, a run on fake data with a known answer, a run on real data, and questions to check you followed it.
2. **The library** (`systematic/`). The functions the notebooks call. When you need something for your own project, find it here and copy the body into your code. The body is the important part, while the inputs are only numpy arrays or pandas Series, so changing them for your data is easy.
3. **The docs site**. It holds the same notebooks plus every function's docstring, with search, so use it to look things up.

## Install

You need Python 3.11 or newer. `requirements.txt` installs the library together with every package the lectures use, each at the exact version listed in `constraints.txt`, which is the set the lectures were tested with on Python 3.11, 3.12 and 3.14.

```bash
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

If you use `uv`:

```bash
uv venv && uv pip install -r requirements.txt
```

If you are new to virtual environments (a folder that holds the Python packages of one project, apart from the rest of the machine), or you work on a Linux machine over SSH, the [setup guide](docs/setup.md) goes through it step by step: connecting VS Code or Cursor to the machine, building the environment with `venv` or with Miniconda, and opening the lectures in the editor.

## Reading order

The lectures are in seven groups. Read the groups in this order, and the lectures inside a group from top to bottom. On the docs site each group is a heading in the menu on the left.

### Coding

| # | Lecture | What you get out of it |
|---|---|---|
| 00 | Python crash course | The Python and numpy you need to read everything else |
| 00b | pandas crash course | Every pandas operation the library uses, what it does and why |
| 00c | Fast code: vectorisation and Numba | Timing code, replacing loops with array calls, compiling the loops that remain, and loading files faster |
| 01 | Data and order books | Loading CSVs, turning an order book into a mid price |

### Statistics

| # | Lecture | What you get out of it |
|---|---|---|
| 02a | Hypothesis tests and stationarity | What a p-value is, then ADF and KPSS |
| 02b | Cointegration | Engle-Granger and Johansen, built up step by step |
| 02c | Diagnostics and multiple testing | Hurst, variance ratio, and why 5% of your tests pass by luck |
| 02d | ACF, PACF and ARIMA | The memory of a series lag by lag, the models built from it, and the Granger test for a lead between two series |

### Strategies

| # | Lecture | What you get out of it |
|---|---|---|
| 03 | Pairs + Bollinger bands | The basic stat-arb trade from start to finish |
| 04 | Ornstein-Uhlenbeck | A proper model of the spread, and where to put the bands |
| 05 | Basket / ETF arbitrage | Trading a basket against its components |

### Backtesting

| # | Lecture | What you get out of it |
|---|---|---|
| 06 | Backtesting | How PnL is actually booked, plus costs and limits |
| 06b | The backtest dashboard | Trade logs, round trips, the log, interactive charts and a one-page report |
| 07 | Validation | Train/test, walk-forward, and why in-sample results lie |

### Machine learning

| # | Lecture | What you get out of it |
|---|---|---|
| 08a | ML foundations and linear models | Features, targets, leakage, linear / ridge / lasso / logistic |
| 08b | Nonlinear models, PCA and trading | Trees, forests, boosting, SVMs, PCA, predictions to positions |

### Case study

| # | Lecture | What you get out of it |
|---|---|---|
| 09 | Case study: researching a pair | One complete study of a raw quote file, from first look to a model, a backtest and a conclusion, with the reasoning after each step |
| 09b | Case study gotchas | The mistake at each stage of lecture 09, reproduced with its size |

### Advanced

| # | Lecture | What you get out of it |
|---|---|---|
| A1-A5 | Advanced | PCA factors, VECM, overfitting stats, shrinkage, Kalman filter |

## Further reading

[docs/further_reading.md](docs/further_reading.md) lists four outside GitHub repositories, with a short summary of each and the lecture it connects to: a pairs trading notebook, a backtester and two competition write-ups.

## Using an AI assistant

If your project allows AI help, [docs/ai_context.md](docs/ai_context.md) explains the three text files the site publishes for a language model to read (`llms.txt`, `llms-small.txt`, `llms-full.txt`), which one to use, and how to check the answer.

## Library layout

```
systematic/
  data.py          load data + make fake data with a known answer
  orderbook.py     order book -> mid, microprice, VWAP mid, weighted VWAP mid, max-volume mid, trade VWAP, spread, imbalance
  signals.py       z-score, EMA, Bollinger bands, hedge ratio, spread
  stats_tests.py   ADF, KPSS, cointegration, half-life, Hurst, ...
  plots.py         one page of charts and summary numbers for any series
  ou.py            Ornstein-Uhlenbeck fit and bands
  strategies.py    each strategy: prices in, target positions out
  backtest/        positions + prices -> PnL, costs, metrics, trades, bootstrap, charts, report
  validation.py    train/test, walk-forward, grid search
  ml.py            linear models, SVM, trees, boosting, PCA
  advanced/        the heavier stuff
```

The rules every function follows are in [`docs/conventions.md`](docs/conventions.md).

## Running the checks

```bash
pytest                       # library tests
pytest --nbmake notebooks/   # every notebook runs top to bottom
mkdocs serve                 # docs site on http://127.0.0.1:8000 (needs pip install -e ".[docs]")
```
