# Sample data

Two small slices of real competition data. They're here so the notebooks can show what messy real data looks like next to the clean synthetic data from `systematic.data`. Both are competition-provided data, kept only for teaching.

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
