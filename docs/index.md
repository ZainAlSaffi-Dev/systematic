# systematic

A reference library for building a **Delta-1 statistical arbitrage** project. It's written for people who haven't coded much.

**Delta-1** means the products move one-for-one with their underlying: stocks, ETFs, futures, baskets. No options. **Statistical arbitrage** means finding prices that are tied together (a pair, a basket and its parts) and trading them when they drift apart, betting they come back together.

## How to use this site

1. **Read [How this library works](conventions.md) first.** It's short and explains how every function is set up.
2. **Go through the notebooks in order.** Each one covers one idea: what it is, the code, running it on fake data, running it on real data, and how to read the output.
3. **Use the API reference to look things up.** Every function shows its docstring *and its source code*. When you need something for your project, find it here and copy the body into your code.

Use the search bar (top right) to jump to any function or concept.

## What's covered

| Topic | Where |
|---|---|
| Python basics, order books, mid prices | Notebooks 00-01 |
| Statistical tests (ADF, KPSS, cointegration, half-life, Hurst, ...) | Notebook 02 *(coming)* |
| Pairs trading with Bollinger bands, the Ornstein-Uhlenbeck model | Notebooks 03-04 *(coming)* |
| Basket / ETF arbitrage, creation and redemption | Notebook 05 *(coming)* |
| Backtesting, train/test, walk-forward, bootstrap | Notebooks 06-07 *(coming)* |
| ML models: which one for which problem | Notebook 08 *(coming)* |
| Advanced: PCA factors, VECM, overfitting stats, shrinkage, Kalman filter | Notebooks A1-A5 *(coming)* |

## Install

```bash
git clone https://github.com/ZainAlSaffi-Dev/systematic.git
cd systematic
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
jupyter lab
```
