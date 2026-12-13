## 09 Case study: pair research
Covers: one complete research study of the OAK/ELM pair (anonymised practice data; prices, dates and sizes altered), in four parts: the data, the diagnosis, the model and the trade, judging the work. The lecture writes its own event-driven backtest at quoted prices and sizes and does not import `systematic.backtest`.
Terms: session = block of rows with no gap longer than one bar; frozen quote = row where neither mid changed; locked quote = bid equal to ask; Engle-Granger = ADF on a fitted spread with critical values that allow for the fit; innovation = observation minus the filter's prediction.
Method:
1. Data checks: sorted, no missing or duplicate rows, step sizes, sessions (`session_labels`, defined in lecture 09 section 3.4). Drop locked rows. Plot price against row number: a flat session passed every numeric check and only the chart exposed it.
2. Frozen quotes: `frozen_share` per session; drop sessions above 0.5 (`load_clean_mids`, section 4.1). Never compute a return across a session break.
3. Diagnosis: ADF and KPSS on each price, then `engle_granger_test`. A plain ADF on a fitted spread is the wrong test (too lenient). Confirm with `johansen_test`. Check residuals: Ljung-Box, Jarque-Bera, ARCH-LM, Granger, break tests.
4. Model and trade: fit OU on the 70% train rows, set entry and exit levels by optimal stopping, backtest on the test rows only.
5. Judge: repeat at other bar sizes and on each half; decide.
Calls:
```python
import pandas as pd
from systematic import data, ou, stats_tests
quotes = pd.read_csv(data.SAMPLE_DIR / "pair_quotes_5min.csv", parse_dates=["Time"], index_col="Time")
mids = pd.DataFrame({asset: (quotes[asset + "_BID"] + quotes[asset + "_ASK"]) / 2 for asset in ("ELM", "OAK")})
possible = (quotes["OAK_ASK"] > quotes["OAK_BID"]) & (quotes["ELM_ASK"] > quotes["ELM_BID"])
live = mids[possible]
session = (live.index.to_series().diff().dt.total_seconds() > 300).cumsum()
unchanged_share = (live.diff() == 0).all(axis=1).groupby(session).mean()
clean = live[~session.isin(unchanged_share[unchanged_share > 0.5].index)]
result = stats_tests.engle_granger_test(clean["ELM"], clean["OAK"])
johansen = stats_tests.johansen_test(clean[["ELM", "OAK"]])
print(result["p_value"], result["hedge_ratio"], ou.half_life(result["spread"]))
```
Breaks when: frozen sessions stay in (they fake mean reversion); plain ADF replaces Engle-Granger; returns cross session breaks; levels are tuned on the test rows; break tests are trusted on persistent residuals.
On the sample data: 267 of 819 sessions are frozen; removing them takes 25,383 rows to 17,070 and the Engle-Granger p-value from 0.0458 to 0.0641 (ratio 0.8365). The first checks missed this; a chart exposed it. Johansen trace 17.53 against 15.49. Spread half-life 531.9 bars, about 44 trading hours. CUSUM and Hansen reject, but they reject on made-up pairs with a fixed ratio too, so no structural break is claimed. Test period: 2 closed trades, both winners (profit 266.8), one position left open. Bars of 5, 10, 30 and 60 minutes give p-values 0.0641, 0.0452, 0.0165 and 0.0420; the two halves give 0.1820 and 0.6648. Borderline in-sample, fails out-of-sample. Decision: do not trade it on this evidence.
