## 09b Case study gotchas
Covers: fourteen mistakes made or nearly made in the lecture 09 pair study (anonymised practice data, OAK and ELM; prices, dates and sizes altered), each shown on the data with the wrong and the right result side by side.
Terms: frozen session = session where most rows repeat the last quote; locked row = bid equal to ask; trading hour = hour inside a session, not a clock hour; inverted hedge = OAK-on-ELM slope turned around, which is not the ELM-on-OAK slope.
Method:
1. Parse dates on load; keep prices float64 (float32 gives relative errors up to 0.026297).
2. Build the time grid from sessions, not a 24-hour clock (a 24-hour grid calls 0.791 of it missing).
3. Drop sessions with frozen share above 0.5 (`session_labels`, `frozen_share`, `load_clean_mids` are defined in lecture 09 sections 3.4 and 4.1).
4. Flag outliers with z-scores inside sessions only; compute returns within a session.
5. Drop locked rows before measuring spreads or correlation.
6. Fit the hedge ratio; never assume 1.
7. Test a fitted spread with Engle-Granger, not a plain ADF (same statistic, stricter critical value).
8. Convert a half-life in bars to trading hours and trading days.
9. Treat a significant Granger result with a tiny predicted move as useless.
10. Repeat every test at other bar sizes and in both directions before believing one p-value.
Calls:
```python
import pandas as pd
from systematic import data, ou, signals, stats_tests
quotes = pd.read_csv(data.SAMPLE_DIR / "pair_quotes_5min.csv", parse_dates=["Time"], index_col="Time")
possible = (quotes["OAK_ASK"] > quotes["OAK_BID"]) & (quotes["ELM_ASK"] > quotes["ELM_BID"])
mids = pd.DataFrame({asset: (quotes[asset + "_BID"] + quotes[asset + "_ASK"]) / 2 for asset in ("ELM", "OAK")})[possible]
session = (mids.index.to_series().diff().dt.total_seconds() > 300).cumsum()
unchanged_share = (mids.diff() == 0).all(axis=1).groupby(session).mean()
clean = mids[~session.isin(unchanged_share[unchanged_share > 0.5].index)]
engle_granger = stats_tests.engle_granger_test(clean["ELM"], clean["OAK"])
wrong_p_value = stats_tests.adf_test(engle_granger["spread"])["p_value"]
ratio_one_p_value = stats_tests.adf_test(signals.make_spread(clean["ELM"], clean["OAK"], 1.0))["p_value"]
inverted_hedge = 1 / signals.ols_hedge_ratio(clean["OAK"], clean["ELM"])
half_life_hours = ou.half_life(engle_granger["spread"]) * 5 / 60
```
Breaks when: any of the above is skipped; the commonest is trusting one test at one bar size in one direction.
On the sample data: 267 of 819 sessions are frozen; with them the zero-return share is 0.3275 (0.0151 cleaned) and the Engle-Granger p-value 0.0458 (0.0641 cleaned). Plain ADF on the fitted spread: $-3.2360$ against $-2.8617$, p 0.0180; Engle-Granger: $-3.2361$ against $-3.3365$, p 0.0641. Ratio 1 gives ADF p 0.343. Half-life 531.9 rows is 44.3 trading hours, 8.9 trading days. Inverted hedge 0.8761 against Johansen 0.7518. Granger p 1.93e-05, but the predicted move is 2.78e-06 against a half spread of 4.91e-05. Across bar sizes and directions, 3 of 6 Engle-Granger p-values are below 0.05.
