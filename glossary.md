# Glossary

This page defines every term the library uses, and the search bar at the top of the site takes you straight to one.

**ACF (autocorrelation function)**: the autocorrelation of a series at lag 1, lag 2, lag 3 and so on, usually drawn as bars with a band that marks what a series with no memory would give. Lecture 02d.

**Arbitrage**: making money from a price difference that should not exist given the prices of related assets. Pure arbitrage is risk-free, while statistical arbitrage is not, because it is a bet that a gap closes on average across many trades and any single gap can widen instead.

**ARIMA**: a family of models that writes the next value of one series from its own past. AR (autoregressive) puts weights on past values, I (integrated) means the series is differenced first, and MA (moving average) puts weights on past shocks. ARIMA(1, 0, 0) is the AR(1), which is the OU model of a spread. Lecture 02d.

**Ask (offer)**: the lowest price someone is currently willing to sell at. If you buy right now, you pay the ask.

**Autocorrelation**: the correlation of a series with a copy of itself moved back by a number of rows, called the lag. In returns, a positive value at lag 1 means moves tend to continue and a negative value means they tend to reverse. Lecture 02d.

**Backtest**: running a strategy on past data to see what it would have made. It is useful, but its result is easily wrong in a flattering direction, so read the entries on look-ahead bias and overfitting as well.

**Basket**: a fixed bundle of assets (e.g. 6 croissants + 3 jams + 1 djembe). An ETF is a basket you can trade as one thing.

**Basis point (bp)**: one hundredth of a percent (0.01%). Trading costs are usually quoted in bps: 1 bp on 10,000 dollars is 1 dollar.

**Bid**: the highest price someone is currently willing to buy at. If you sell right now, you get the bid.

**Block bootstrap**: building many resampled histories by cutting your real data into chunks (blocks) and joining randomly chosen chunks back together. Resampling whole chunks instead of single rows keeps the short-term patterns in the data, and the spread of results across the resampled histories shows how much of a result could be luck.

**Bollinger bands**: a rolling average plus and minus a few rolling standard deviations. Price above the upper band is the same thing as a rolling z-score above `n_std`.

**Cell**: one block of a Jupyter notebook. A Markdown cell holds formatted text, and a code cell holds Python that is run as one unit, with its result shown under it. Lecture 00.

**Cointegration**: two (or more) prices that each wander around randomly, but some combination of them (like $A - 1.5 B$) keeps coming back to a fixed level. That combination is the spread you trade.

**Constraints file**: a list of package names, each with one exact version, that `pip` has to keep to when it installs. This repo's `constraints.txt` holds the versions the lectures were tested with, and `requirements.txt` applies it. Setup guide, section 5.3.

**Creation / redemption**: how ETFs stay close to fair value. Big traders can swap the component stocks for new ETF units (creation) or swap ETF units back into the stocks (redemption). When the ETF price drifts too far from the stocks, doing this is profitable, which pushes the price back.

**Cross-correlation**: the correlation between one series and another series taken a number of rows earlier, called the lag. At lag 0 it is the ordinary same-row correlation. Unlike an autocorrelation, it differs between the two directions, which is how it shows which series moves first. Lecture 02d, section 13.

**Delta-1**: a product that moves one-for-one with its underlying asset, such as a stock, an ETF or a future. It excludes options, so there is no convexity, which means the value does not change faster or slower than the underlying as the price moves.

**Drawdown**: how far your total PnL has fallen from its highest point so far. The max drawdown is the worst such fall, and it tells you the largest loss from a peak that you would have had to hold through.

**Embargo**: a gap of rows left out between the training data and the test data, so information from one cannot leak into the other (e.g. through overlapping targets).

**EMA (exponential moving average)**: an average where recent prices count more and the weight on older prices shrinks gradually, so it reacts faster than a plain rolling average.

**Equilibrium standard deviation**: for an OU spread, how far from the mean it typically sits in the long run. Used to put fixed entry and exit bands on the spread.

**ETF (exchange-traded fund)**: a basket of assets that trades like a single stock.

**Fair value**: your best estimate of what something is worth right now, for example the mid, the microprice, or for a basket the weighted sum of its parts.

**Granger causality**: series X Granger-causes series Y when the past of X improves a prediction of Y beyond what the past of Y already gives. The test compares a regression of Y on its own past with one that adds the past of X. It is about prediction, not about cause, and it is run on returns or changes, never on prices. Lecture 02d, section 13, and `stats_tests.granger_causality_test`.

**Half-life**: for a mean-reverting spread, how many steps it takes for a gap from the mean to shrink by half. If it is longer than you can hold a trade, the spread is of no use to you, because the gap will not close while you hold the position.

**Hedge ratio**: how many units of B you trade against one unit of A, so the two legs cancel out each other's common moves.

**Hit rate**: the fraction of periods (or trades) that made money. A high hit rate together with a low Sharpe ratio means the wins are small and the losses are big.

**Hurst exponent**: a rough number $H$ that describes how a series behaves. $H = 0.5$ is a random walk, a value below 0.5 means the series tends to reverse, and a value above 0.5 means it tends to keep trending.

**In-sample / out-of-sample**: in-sample is the data you fitted or tuned on, and out-of-sample is data the strategy has never seen. Only out-of-sample results mean anything, because in-sample results already include the tuning.

**Information coefficient (IC)**: the correlation between your predictions and what actually happened, computed on ranks by default. For returns, an IC of 0.02-0.05 can already be valuable.

**JIT (just-in-time) compilation**: translating a function into machine code while the program is running, at the function's first call and for the types of that call's arguments. Later calls run the machine code. The first call is slow because it includes the compiling. Lecture 00c.

**Jupyter notebook**: a file ending in `.ipynb` that holds text, code and the saved results of the code, in a list of cells. It is opened and run in an editor such as VS Code or Cursor, or in the browser with JupyterLab. A script (a `.py` file) holds the same code but runs from top to bottom each time and keeps no results. Lecture 00.

**Kalman filter**: a way of updating an estimate (like a hedge ratio) every step as new data arrives, weighing the old estimate against the new evidence.

**Kernel**: the running Python interpreter that executes the code cells of one open notebook and keeps every variable in memory until it is restarted. Restarting it empties the memory. Lecture 00.

**Latency**: the time between one input arriving and its output being ready, for example between a new quote and the new position. Run time is the total for a whole job; latency is the cost of one event. Lecture 00c.

**Lead-lag relationship**: one series tends to move a few rows before another, so the last move of the first says something about the next move of the second. Measured with a cross-correlation and tested with the Granger causality test. Lecture 02d, section 13.

**Look-ahead bias**: accidentally using information from the future to make a decision in a backtest. It makes results look far better than they could be in live trading, and it is the most common reason a backtest is wrong.

**Market making**: constantly offering to both buy (bid) and sell (ask), earning the gap between them, while trying not to build up a big position.

**Max-volume mid**: halfway between the bid level holding the most volume and the ask level holding the most volume. It ignores small orders sitting at the top of the book. Also called the wall mid.

**Mean reversion**: the tendency of something to come back to its average after moving away.

**Microprice**: a mid price that leans towards the side of the order book with less volume, because that side is about to get used up.

**Mid price**: halfway between the best bid and the best ask, and the standard single price used for an asset.

**Multiple testing**: if you test 100 ideas at the 5% level, about 5 will pass by luck alone even when none of them has an effect. Corrections such as Benjamini-Hochberg raise the bar each test must clear, which stops you trading the lucky ones.

**NAV (net asset value)**: the value of everything inside an ETF, which is its fair value.

**Numba**: a Python library that compiles a function of loops, numbers and numpy arrays into machine code when you put `@njit` above it. It is for loops that cannot be vectorised, such as a rule where each row needs the position of the row before. It does not compile pandas code. Lecture 00c.

**Order book**: the list of everyone waiting to buy (bids) and sell (asks), at each price and volume.

**Ornstein-Uhlenbeck (OU) process**: the standard model of a mean-reverting spread. Each step, a fixed fraction of the gap from the mean disappears, and a random shock is added.

**Overfitting**: tuning a strategy so closely to past data that it fits the noise in that data instead of a real pattern, which is why it looks good in-sample and fails out-of-sample.

**p-value**: the probability of seeing a result at least this extreme by chance if there were really no effect. A small p-value (say under 0.05) means the result would be unusual if it were only noise. It is not the probability that your strategy works.

**PACF (partial autocorrelation function)**: the autocorrelation at each lag after the shorter lags have been taken out. It counts how many past values a model of the series needs. Lecture 02d.

**PCA (principal component analysis)**: a method that finds the few directions explaining most of how a group of assets move together, called factors, such as the whole market moving at once. What is left over after removing them is each asset's own move.

**PnL (profit and loss)**: how much money you made or lost.

**Position**: how much of an asset you hold. A positive position is long, meaning you own the asset, and a negative position is short, meaning you have sold it and owe it back.

**Premium / discount**: how far an ETF's price is above (premium) or below (discount) its fair value.

**Random walk**: a series where each step is the last value plus random noise. It has no average it returns to, which makes it the baseline with no edge that a mean-reversion strategy is compared against.

**Regression**: fitting a line (or plane) through data to see how one thing moves with another. The slope of A on B is a hedge ratio.

**Residual**: what is left over after a model has explained what it can. In pairs trading, the residual of the regression of A on B is the spread itself.

**Returns**: how much a price changed, as a fraction. Simple returns add up across the assets of a portfolio, while log returns add up over time.

**Sharpe ratio**: average PnL divided by its standard deviation, $\bar{x} / s$, usually annualised. It measures return per unit of risk. A value above 1 is decent, and a value above 3 in a backtest usually means a bug.

**Spread**: the word has two meanings, so check which one is in use. (1) In an order book, it is the best ask minus the best bid, which is the cost of crossing from one side to the other. (2) In stat arb, it is the hedged combination of prices you trade, like $A - 1.5 B$.

**Stationary**: a series whose average and standard deviation stay the same over time, so it keeps coming back to a fixed level. Mean-reversion strategies need a stationary spread.

**Turnover**: the total dollar value you traded. Costs scale with turnover, so a high-turnover strategy needs a bigger edge.

**Unit root**: the property of a series that behaves like a random walk, so a shock to it never fades. The ADF test's null hypothesis is that the series has a unit root.

**Vectorisation**: writing a calculation as operations on whole arrays or columns (`np.diff`, `np.where`, `rolling`), so the loop over the rows runs inside compiled numpy or pandas code and not in the Python interpreter. It gives the same result as a `for` loop and is typically a hundred times faster. Lecture 00c.

**VWAP (volume-weighted average price)**: an average price in which each price counts in proportion to its volume: $\sum p\,q / \sum q$. Over past trades it is the average price actually paid; over the levels of an order book it is the average price per unit of the waiting orders.

**VWAP mid**: halfway between the bid side's VWAP and the ask side's VWAP, each taken over every visible level.

**Walk-forward**: repeatedly tuning on a past window and testing on the next window, then sliding forward. It is the most honest way to test a strategy that gets re-tuned over time.

**Weighted VWAP mid**: the microprice idea applied to the whole book: each side's VWAP is weighted by the other side's total volume, so the price leans towards the side with less volume. Also called a multi-level microprice.

**z-score**: how many standard deviations something is from its average. $z = 2$ means unusually high whatever the units are, which is why z-scores of different series can be compared.
