# systematic

A reference library for building a **Delta-1 statistical arbitrage** project. It's written for people who haven't coded much, so every function has a plain-English docstring and comments on the lines that matter.

**Docs site:** https://zainalsaffi-dev.github.io/systematic/

## What's in here

So basically, there are three layers:

1. **Notebooks** (`notebooks/`). Start here. Each one walks through one idea: what it is, the code, running it on fake data, running it on real data, and how to read the output.
2. **The library** (`systematic/`). The functions the notebooks call. When you need something for your own project, find it here and copy the body into your code. The body is the important part. The inputs are just numpy arrays or pandas Series, so changing them for your data is easy.
3. **The docs site**. The same notebooks plus every function's docstring, with search. Use it to look things up.

## Install

You need Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -e ".[dev]"
jupyter lab
```

If you use `uv`:

```bash
uv venv && uv pip install -e ".[dev]"
```

## Reading order

| # | Notebook | What you get out of it |
|---|---|---|
| 00 | Python crash course | Just enough numpy and pandas to read everything else |
| 01 | Data and order books | Loading CSVs, turning an order book into a mid price |
| 02 | Statistical tests | Which tests to run, why, and how to read the p-value |
| 03 | Pairs + Bollinger bands | The basic stat-arb trade from start to finish |
| 04 | Ornstein-Uhlenbeck | A proper model of the spread, and where to put the bands |
| 05 | Basket / ETF arbitrage | Trading a basket against its components |
| 06 | Backtesting | How PnL is actually booked, plus costs and limits |
| 07 | Validation | Train/test, walk-forward, and why in-sample results lie |
| 08 | ML models | Which model for which problem, and when each one fails |
| A1-A5 | Advanced | PCA factors, VECM, overfitting stats, shrinkage, Kalman filter |

Notebooks 00 and 01 are done. The rest are being built.

## Library layout

```
systematic/
  data.py          load data + make fake data with a known answer
  orderbook.py     order book -> mid, microprice, VWAP, spread, imbalance
  signals.py       z-score, EMA, Bollinger bands, hedge ratio, spread
  stats_tests.py   ADF, KPSS, cointegration, half-life, Hurst, ...
  ou.py            Ornstein-Uhlenbeck fit and bands
  strategies.py    each strategy: prices in, target positions out
  backtest.py      positions + prices -> PnL, costs, metrics, bootstrap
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
