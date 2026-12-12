# Sample data

Small slices of real data. They're here so the notebooks can show what messy real data looks like next to the clean synthetic data from `systematic.data`. The first two are competition-provided data. The last two are an anonymised quote file for one pair of assets. All are kept only for teaching.

## `prosperity_basket_day.csv`

From IMC Prosperity 3, round 2, day 0, first 2,000 ticks (timestamps 0 to 199,900, one tick every 100). The file is `;`-separated.

| Product | What it is |
|---|---|
| `PICNIC_BASKET1` | A basket of 6 CROISSANTS + 3 JAMS + 1 DJEMBES |
| `PICNIC_BASKET2` | A basket of 4 CROISSANTS + 2 JAMS |
| `CROISSANTS`, `JAMS`, `DJEMBES` | The components |

Columns: `day; timestamp; product; bid_price_1..3; bid_volume_1..3; ask_price_1..3; ask_volume_1..3; mid_price`. Empty levels are blank. Volumes are positive on both sides.

Load one product with `systematic.data.load_order_book(path, "CROISSANTS")`.

## `algothon_prices.csv`

From the Susquehanna Algothon: the first 500 days of daily prices for 51 instruments. One row per day, one column per ticker.

The first column, `ALGO`, is an index built from the other 50. It holds a fixed number of shares of each, chosen on day 0 so that every stock started with the same dollar weight. You can rebuild it from the other 50 to within about one price tick, which makes it a real ETF-style example for basket arbitrage.

Load it with `systematic.data.load_price_panel(path)`.

## `pair_quotes_10s.csv` and `pair_quotes_5min.csv`

Best bid and ask quotes for two related assets, called `OAK` and `ELM` here. The file is anonymised and altered: the asset names are made up, prices are rescaled, sizes are perturbed, and the dates and clock times are shifted. Treat it as practice data. It is not a record of any real market or date.

| File | Rows | What it holds |
|---|---|---|
| `pair_quotes_10s.csv` | 9,010 | Five consecutive days, one row every 10 seconds, with quote sizes |
| `pair_quotes_5min.csv` | 25,383 | About 13.5 months, the quote at every 5-minute mark, with quote sizes |

Columns: `Time`, then for each asset `OAK_BID`, `OAK_ASK` (best bid and ask price) and `OAK_BID_VOL`, `OAK_ASK_VOL` (the sizes quoted at those prices). The same four columns exist for `ELM`.

Things the file does that a clean synthetic series does not:

- The file has two sessions a day, 09:30 to 11:30 and 12:30 to 15:30, with a 1-hour gap at midday and an 18-hour gap overnight.
- The 5-minute file has rows on all seven days, and on Saturdays, Sundays and some shut weekdays the quotes are frozen: they do not change because nothing is trading. In the 5-minute file that is 267 of 819 sessions. In the 10-second file it is the morning of 2023-11-15.
- On 2023-11-15 from 12:30 to 12:59 the bid equals the ask for both assets (a locked quote), 174 rows in the 10-second file.
- The two prices have a correlation of 0.98, and whether they are cointegrated is a borderline call that changes with the bar length and with whether the frozen rows are removed.

Load either file with `pd.read_csv(path, parse_dates=["Time"], index_col="Time")`. Lecture 00b (section 10) reads the 10-second file in chunks, and lecture 09 uses both for a full study, from the first look at the rows to a backtest at the quotes.
