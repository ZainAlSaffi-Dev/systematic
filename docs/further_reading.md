# Further reading: how other people approach it

This page lists four places on GitHub where other people publish their research and trading code, and each one is best read after the lectures it connects to. Each entry says what the repository is, what to read in it, which lecture covers the same idea, and where it differs from this course.

None of this code is part of the `systematic` library, and none of it is needed to run the lectures. GitHub shows notebooks and README files in the browser, so you can read all of it without installing anything.

| Repository | What it is | Read it after |
|---|---|---|
| [KidQuant / Pairs-Trading-With-Python](https://github.com/KidQuant/Pairs-Trading-With-Python) | One notebook that takes a pairs trade on US stocks from the first test to a trading rule | Lectures [02b](notebooks/02b_cointegration.ipynb) and [03](notebooks/03_pairs_bollinger.ipynb) |
| [jmerle / imc-prosperity-3-backtester](https://github.com/jmerle/imc-prosperity-3-backtester) | A backtester that fills orders against a recorded order book | Lecture [06](notebooks/06_backtesting.ipynb) |
| [TimoDiehm / imc-prosperity-3](https://github.com/TimoDiehm/imc-prosperity-3) | A round-by-round write-up by a team that finished second in a trading competition | Lectures [01](notebooks/01_data_and_orderbooks.ipynb) and [05](notebooks/05_basket_etf_arb.ipynb) |
| [ericcccsliu / imc-prosperity-2](https://github.com/ericcccsliu/imc-prosperity-2) | Research notebooks, a backtester and a write-up by a team that finished second the year before | Lectures [05](notebooks/05_basket_etf_arb.ipynb), [06](notebooks/06_backtesting.ipynb) and [07](notebooks/07_validation.ipynb) |

## How to read competition code

Three of the four repositories come from **IMC Prosperity**, a yearly algorithmic trading competition. Each team submits one Python program that receives the order book at every timestamp and sends orders back. The basket sample in lectures 01 and 05 is one day of data from the 2025 competition.

A competition differs from a real market in ways that change which strategies work:

- **The other traders are programs written by the organiser.** Their behaviour repeats, and a large part of a winning score comes from finding those repeats. A real market does not repeat on a schedule.
- **Position limits are fixed and small, and there are no fees.** A rule that earns one tick per trade is profitable there and may lose money after real costs. Lecture 06 covers costs.
- **Each round runs once.** A team gets one result per round, so a good score can come from a rule that was fitted too closely to a few days of data. Lecture 07 and advanced lecture A3 cover that risk.

What carries over to your own project is the research process: how a team found a fair price for a product, how it tested an idea before trading it, and how it explains a loss afterwards. Read the write-ups for that. Do not copy thresholds or parameter values from them, because each one was fitted to data you do not have.

## KidQuant: pairs trading on stocks

[github.com/KidQuant](https://github.com/KidQuant) is the profile of a fixed income quant who publishes finance notebooks. The one to read first is [Pairs-Trading-With-Python](https://github.com/KidQuant/Pairs-Trading-With-Python).

**What it is.** A single notebook, `PairsTrading.ipynb`, that goes through a whole pairs trade on daily prices of ten technology stocks and an index fund from 2013 to 2019.

**What to read in it.**

- Stationarity and the ADF test on made-up series, then the difference between correlation and cointegration, shown on made-up series. Lectures 02a and 02b cover the same two ideas.
- A search over every pair of the 11 tickers with the Engle-Granger cointegration test, shown as a heatmap of p-values. The notebook then takes one pair, Adobe and Microsoft.
- The price ratio of the pair turned into a z-score from a 5-day and a 60-day rolling average, and a rule that buys the ratio when the z-score is below $-1$ and sells it when the z-score is above 1. Lecture 03 builds the same kind of rule.
- A split into a training period and a test period, a search for the best rolling window, and a closing section that lists what the author would improve, with overfitting on the list. Lecture 07 covers the split and the search.

**Where it differs from this course.**

- It trades the **price ratio**, one price divided by the other. Lecture 03 trades the **spread**, one price minus a hedge ratio times the other. Both are one series built from two prices and expected to return to its average. The ratio needs no estimated number, and the spread is the series the cointegration test was run on.
- It tests all 55 pairs and keeps a pair that passes. At a 5 percent level, $55 \times 0.05 = 2.75$, so about 3 pairs pass by chance when no pair is cointegrated. Lecture 02c, on multiple testing, shows how to correct for that.
- The profit it reports has no trading costs in it.
- It downloads prices from Yahoo Finance and uses packages this library does not install, so read it on GitHub and do not expect it to run on a machine with no internet access.

**Two more notebooks on the same profile.**

- [Forecasting-VAR-Granger-Causality](https://github.com/KidQuant/Forecasting-VAR-Granger-Causality): summary statistics, autocorrelation, the ADF test and Granger causality on market and economic series, ending in a vector autoregression. Lecture 02d covers autocorrelation and, in section 13, the Granger test.
- [Term-Structure-Analysis-using-PCA](https://github.com/KidQuant/Term-Structure-Analysis-using-PCA): principal component analysis on interest rates of different maturities. Lecture 08b and advanced lecture A1 cover PCA.

## jmerle: a backtester that fills orders against the book

[imc-prosperity-3-backtester](https://github.com/jmerle/imc-prosperity-3-backtester) is an open-source backtester for the 2025 competition. It is a Python package with an MIT licence.

**What it is.** A program that runs a team's trading program over recorded competition data, one timestamp at a time, and reports the profit. It is an **event-driven backtest**: at each timestamp the strategy sends orders, and the backtester decides which of them fill by comparing each order with the order book and the trades recorded at that timestamp.

**Nearest related concept.** `systematic.backtest.run_backtest` in lecture 06 is a **vectorised backtest**. The similarity is that both replay history and add up the profit and loss. The difference is that the vectorised one takes a whole column of target positions and assumes each change of position fills at the next row's price, while the event-driven one takes individual orders with a price and a size and fills only the part the book could have filled. Lecture 09 writes a small event-driven backtest by hand.

**What to read in it.**

- The "Order Matching" section of the README. It states the fill rules: an order is matched against the order book first and against recorded trades second, and all of a product's orders are cancelled when together they could exceed the position limit.
- The option that controls matching against recorded trades. The same strategy gives a different profit under each setting, which shows how much of a backtest result is an assumption about fills.

**Where it differs from this course.** It only runs programs written for the competition's interface, on the competition's data layout, so you cannot point it at your own data without rewriting it. Read it for the fill rules, not as a tool to install.

## TimoDiehm: a second-place write-up, 2025

[imc-prosperity-3](https://github.com/TimoDiehm/imc-prosperity-3) is the write-up of the team Frankfurt Hedgehogs. Its README reports a second place among more than 12,000 teams in the 2025 competition.

**What it is.** One long README and one Python file with the final algorithm. The README goes round by round: the product, what the team tried, the final strategy and the reasoning.

**What to read in it.**

- **Round 2, the picnic baskets.** This round has a basket that trades next to its contents, which is the subject of lecture 05, and the sample day in lectures 01 and 05 is from this round. The team trades each basket against the value of its contents. In this competition a basket could not be exchanged for its contents, so the trade rests on the gap closing by itself. Compare that with lecture 05, where the premium on the sample day is not shown to be stationary.
- **The question "What is the Wall Mid and why did we use it?"** near the end. It is about which single price to take from an order book: the team takes the middle of the bid level and the ask level that hold the most size, not of the best bid and the best ask. Lecture 01 and the price guide on the [`orderbook` API page](api/orderbook.md) cover the same choice, and `orderbook.max_volume_mid` is this library's version of that price.
- **The question "How to properly backtest?"** It says when the team used a quick vectorised backtest in a notebook and when it used the event-driven backtester above. Read it next to lecture 06.
- In the options round, the note on a mean reversion trade that lost money in round 4. The team reassesses whether the evidence for the trade was strong enough. It is a worked example of judging a strategy after a loss.

**Where it differs from this course.** Round 3 is options trading, which this library leaves out on purpose. Several strategies rely on how the organiser's trading programs behaved and would not exist in a real market.

## ericcccsliu: a second-place write-up, 2024

[imc-prosperity-2](https://github.com/ericcccsliu/imc-prosperity-2) is the repository of the team Linear Utility. Its README reports a second place among more than 9,000 teams in the 2024 competition.

**What it is.** One folder of research notebooks and trading code per round, the team's own backtester and dashboard, and a README that explains each product.

**What to read in it.**

- **The backtester and dashboard sections.** The team built both itself and says why. Lecture 06 covers this library's backtester.
- **The "spread" section.** It trades a basket against its contents, which is the same trade as lecture 05 on the previous year's products. The team first checks whether the basket or its contents moves first, finds little, and then trades the gap around its average. Lecture 02d, section 13, covers the lead and lag check.
- **The orchids section, where the live result came in below the backtest.** The README reports the gap and calls it slippage. Lectures 06 and 07 explain why a backtest overstates a result.
- **The research notebooks in the round folders.** They show the order of the work: plot the data, form an idea, test it, then write the trading code.

**Where it differs from this course.** The coconut products are options, which this library leaves out. The 2024 products have different names from the 2025 sample used in the lectures, so match them by type: a product with a constant fair price, a product that drifts, a basket and its contents.

## A reading order

1. After lecture 03, read the KidQuant pairs notebook from start to end. It is the closest to what the lectures build.
2. After lecture 05, read the basket sections of both write-ups and compare the two teams' rules.
3. After lecture 06, read the "Order Matching" section of the backtester and the backtesting question in the 2025 write-up.
4. After lecture 07, read both write-ups again for the places where a result on new data came in below the backtest.
