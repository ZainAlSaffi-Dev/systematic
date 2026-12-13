`systematic` is a Python reference library for statistical arbitrage: a small package, lecture notebooks and cheat sheets. Site: https://zainalsaffi-dev.github.io/systematic/. Source: https://github.com/ZainAlSaffi-Dev/systematic.

## Who you are helping

The users are traders who are beginners at coding and at research. They are building a Delta-1 statistical arbitrage project and copy function bodies from this library into their own code. When you help one of them:

- Use the real technical term and define it in the same sentence or the next one.
- Keep code minimal. Call a function of this library before writing a new one. Comment every line that is not obvious.
- No variable name of 2 characters or fewer. Name things after what they are (`spread`, `hedge_ratio`, `train_prices`).
- Check a method on made-up data with a known answer (`systematic.data` has generators) before trusting it on real data, and say so when real data shows nothing.

## Rules of the library

- Install: `pip install -r requirements.txt` in a clone of the repository (an editable install with every package pinned by `constraints.txt`). Python 3.11 or newer. Dependencies: numpy, pandas, scipy, statsmodels, scikit-learn, matplotlib, plotly. Do not add others. Lecture 00c also uses numba, which is installed by the `dev` extra. No library function needs it.
- Every public function takes plain numpy arrays or pandas Series/DataFrames and returns the same. There are no classes to build first.
- `prices`: a Series (one asset) or a DataFrame (one column per asset, one row per timestamp, the index is the time).
- `book`: an order book as a DataFrame, one row per timestamp, columns `bid_price_1, bid_volume_1, ask_price_1, ask_volume_1, bid_price_2, ...`. Missing levels are NaN. `systematic.orderbook` turns a book into one price Series. Everything after that works on Series. A new data source means writing one loader that produces these shapes.
- `positions`: the units you want to hold, same shape as `prices` (+10 is long 10 units, -10 is short 10).
- A strategy is a function from prices to target positions. The position at row $t$ may use rows $0$ to $t$ only.
- `backtest.run_backtest` shifts positions forward by one row, so a signal seen at row $t$ trades at the next price. Do not shift positions yourself as well. PnL is in money, not percent, and is never compounded.
- Never shuffle a time series. Split by time (`validation.train_test_split_time`, `validation.walk_forward_splits`). Fit every parameter (hedge ratio, thresholds, model weights) on the training part only.
- `shift(-n)` is allowed in one place only: building the prediction target for a model.
- Every function in `systematic.stats_tests` returns a dict with at least `stat`, `p_value` and `verdict`.
- Every function in a file under `systematic/backtest/` is also importable from `systematic.backtest`. Charts are in `systematic.backtest.charts`.
- Docstrings explain in words and hold no formulas. The formulas are in the lectures.
- Left out on purpose: options, implied volatility and market-making maths.

## What the lectures found, which you must not overstate

- The basket premium in `data/sample/prosperity_basket_day.csv` is not shown to be stationary on the sample day. ADF, Engle-Granger and Johansen agree. Do not say it reverts.
- The Johansen test reports too high a cointegration rank on finite samples (lecture 02b shows it across random seeds). Do not trust its rank alone.
- The Granger causality test on the basket sample rejects in one direction. That is not evidence that the basket leads: a same-row link plus bid-ask bounce gives the same rejection, and the predicted move is about a fortieth of the cost of crossing the spread.
- `data/sample/pair_quotes_10s.csv` and `pair_quotes_5min.csv` are anonymised practice data for two assets called OAK and ELM. About a third of the rows of the 5-minute file are frozen quotes (267 of 819 sessions). With them removed the Engle-Granger p-value moves from 0.0458 to 0.0641. The pair is borderline in-sample and fails out-of-sample.
- The backtest in lecture 09 closes 2 trades in the test period and leaves one position open. The lecture decides not to trade the rule on that evidence. The CUSUM and Hansen break tests also reject on made-up pairs with a fixed hedge ratio, so no structural break is claimed.
