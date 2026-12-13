# systematic

A reference library for building a **Delta-1 statistical arbitrage** project. It's written for people who haven't coded much.

**Delta-1** means the products move one-for-one with their underlying: stocks, ETFs, futures, baskets. No options. **Statistical arbitrage** means finding prices that are tied together (a pair, a basket and its parts) and trading them when they drift apart, betting they come back together.

## How to use this site

1. **Set up Python with the [setup guide](setup.md).** It creates a virtual environment on a Linux machine, with `venv` or with Miniconda, and opens the lectures. Skip it if the lectures already run for you.
2. **Read [How this library works](conventions.md) next.** It's short and explains how every function is set up.
3. **Go through the lectures in order.** Each one starts from zero: the problem it solves, the maths built up one symbol at a time, a small example worked by hand, the code, a run on fake data with a known answer, a run on real data, and questions to check you followed it.
4. **Use the API reference to look things up.** Every function shows its docstring *and its source code*. When you need something for your project, find it here and copy the body into your code.

After the lectures, [Further reading](further_reading.md) lists four outside GitHub repositories, with a short summary of each: a pairs trading notebook, a backtester and two competition write-ups.

If your project allows AI help, [Using an AI assistant](ai_context.md) gives the text files to hand to a language model so that it answers with the real functions of this library.

Use the search bar (top right) to jump to any function or concept.

## What's covered

| Topic | Where |
|---|---|
| Python, numpy and pandas from zero | Lectures 00 and 00b |
| Order books, mid prices, the basket premium | Lecture 01 |
| Hypothesis tests, stationarity (ADF, KPSS) | Lecture 02a |
| Cointegration (Engle-Granger, Johansen) | Lecture 02b |
| Hurst, variance ratio, Ljung-Box, multiple testing | Lecture 02c |
| ACF, PACF and ARIMA models | Lecture 02d |
| Lead and lag between two series (Granger causality) | Lecture 02d, section 13 |
| A first look at any series on one page (`plot_series_summary`) | Lecture 02d, section 14 |
| Pairs trading with Bollinger bands, the Ornstein-Uhlenbeck model | Lectures 03-04 |
| Basket / ETF arbitrage, creation and redemption | Lecture 05 |
| Backtesting, train/test, walk-forward, bootstrap | Lectures 06-07 |
| ML models: which one for which problem | Lectures 08a-08b |
| A full research walkthrough on a raw quote file, and the mistakes at each stage | Lectures 09 and 09b |
| Advanced: PCA factors, VECM, overfitting stats, shrinkage, Kalman filter | Lectures A1-A5 |

## Install

```bash
git clone https://github.com/ZainAlSaffi-Dev/systematic.git
cd systematic
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
jupyter lab
```
