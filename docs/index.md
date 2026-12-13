# systematic

A reference library for building a **Delta-1 statistical arbitrage** project. It's written for people who haven't coded much.

**Delta-1** means each product moves one-for-one with its underlying, the asset its price is based on, which covers stocks, ETFs, futures and baskets but not options. **Statistical arbitrage** means finding prices that are tied together (a pair, a basket and its parts) and trading them when they drift apart, betting they come back together.

## How to use this site

1. **Set up Python with the [setup guide](setup.md).** It connects VS Code or Cursor on your own computer to a Linux machine, creates a virtual environment there with `venv` or with Miniconda, and opens the lectures in the editor. Skip it if the lectures already run for you.
2. **Read [How this library works](conventions.md) next.** It's short and explains how every function is set up.
3. **Go through the lectures in order**, group by group (the list is [below](#lectures)). Each one starts from zero: the problem it solves, the maths built up one symbol at a time, a small example worked by hand, the code, a run on fake data with a known answer, a run on real data, and questions to check you followed it.
4. **Use the API reference to look things up.** Every function shows its docstring *and its source code*. When you need something for your project, find it here and copy the body into your code.

After the lectures, [Further reading](further_reading.md) lists four outside GitHub repositories, with a short summary of each: a pairs trading notebook, a backtester and two competition write-ups.

If your project allows AI help, [Using an AI assistant](ai_context.md) gives the text files to hand to a language model so that it answers with the real functions of this library.

Use the search bar (top right) to jump to any function or concept.

## Lectures

The lectures are in seven groups, and each group has its own heading in the menu on the left of every page. Read the groups in the order shown, and the lectures inside a group from top to bottom. Each lecture says at its start which earlier lectures it needs.

<div class="grid cards" markdown>

-   **Coding**

    ---

    Python, numpy and pandas from zero, making code fast, and loading order books.

    - [00 Python crash course](notebooks/00_python_crash_course.ipynb)
    - [00b pandas crash course](notebooks/00b_pandas_crash_course.ipynb)
    - [00c Fast code: vectorisation and Numba](notebooks/00c_fast_code.ipynb)
    - [01 Data and order books](notebooks/01_data_and_orderbooks.ipynb)

-   **Statistics**

    ---

    The tests that say whether a series, a pair or a basket can be traded.

    - [02a Hypothesis tests and stationarity](notebooks/02a_hypothesis_tests_and_stationarity.ipynb)
    - [02b Cointegration](notebooks/02b_cointegration.ipynb)
    - [02c Diagnostics and multiple testing](notebooks/02c_diagnostics_and_multiple_testing.ipynb)
    - [02d ACF, PACF and ARIMA](notebooks/02d_acf_pacf_arima.ipynb)

-   **Strategies**

    ---

    The trades: a pair, a model of its spread, and a basket against its parts.

    - [03 Pairs trading with Bollinger bands](notebooks/03_pairs_bollinger.ipynb)
    - [04 Ornstein-Uhlenbeck](notebooks/04_ornstein_uhlenbeck.ipynb)
    - [05 Basket and ETF arbitrage](notebooks/05_basket_etf_arb.ipynb)

-   **Backtesting**

    ---

    Turning positions into profit and loss, and checking that a result holds on new data.

    - [06 Backtesting](notebooks/06_backtesting.ipynb)
    - [06b The backtest dashboard](notebooks/06b_backtest_dashboard.ipynb)
    - [07 Validation](notebooks/07_validation.ipynb)

-   **Machine learning**

    ---

    Which model fits which problem, from linear regression to boosting and PCA.

    - [08a ML foundations and linear models](notebooks/08a_ml_foundations_and_linear_models.ipynb)
    - [08b Nonlinear models, PCA and trading](notebooks/08b_nonlinear_models_pca_and_trading.ipynb)

-   **Case study**

    ---

    One complete study of a raw quote file, and the mistake at each stage.

    - [09 Researching a pair](notebooks/09_case_study_pair_research.ipynb)
    - [09b Case study gotchas](notebooks/09b_case_study_gotchas.ipynb)

-   **Advanced**

    ---

    Heavier methods, for after the groups above.

    - [A1 PCA factor stat arb](notebooks/advanced/A1_pca_factor_stat_arb.ipynb)
    - [A2 VECM error correction](notebooks/advanced/A2_vecm_error_correction.ipynb)
    - [A3 Overfitting statistics](notebooks/advanced/A3_overfitting_statistics.ipynb)
    - [A4 Shrinkage](notebooks/advanced/A4_shrinkage.ipynb)
    - [A5 Kalman hedge ratio](notebooks/advanced/A5_kalman_hedge_ratio.ipynb)

-   **Reference**

    ---

    Pages to look things up in while you work.

    - [Glossary](glossary.md)
    - Cheat sheets: [statistical tests](cheatsheets/statistical_tests.md), [strategies](cheatsheets/strategies.md), [ML models](cheatsheets/ml_models.md)
    - [API reference](api/data.md): every function with its source code
    - [Further reading](further_reading.md)

</div>

## Find a topic

| Topic | Where |
|---|---|
| Python, numpy and pandas from zero | Lectures 00 and 00b |
| Timing code, vectorisation, compiling loops with Numba, loading files faster | Lecture 00c |
| Reading a file that is too big for memory, in chunks | Lecture 00b, section 10 |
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
| Trade logs, round trips, interactive charts and the backtest dashboard | Lecture 06b |
| ML models: which one for which problem | Lectures 08a-08b |
| A full research walkthrough on a raw quote file, and the mistakes at each stage | Lectures 09 and 09b |
| Advanced: PCA factors, VECM, overfitting stats, shrinkage, Kalman filter | Lectures A1-A5 |

## Install

```bash
git clone https://github.com/ZainAlSaffi-Dev/systematic.git
cd systematic
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```
