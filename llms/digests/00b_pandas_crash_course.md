## 00b pandas crash course
Repo is on pandas 3 (copy-on-write): write with `.loc`, never chained assignment. Results are shown with `display(...)`; names are longer than 2 characters.
`shift(-1)` is look-ahead except in an ML target; never `bfill` a signal.
Section 10 (files too big for memory, e.g. a year of 10-second quotes, about 3 million rows) practises on `pair_quotes_10s.csv` (9,010 rows): `usecols`, `dtype` `float32` (repair with `.astype("float64").round(2)`), `chunksize` with running totals, and carrying the last $k$ rows across chunk boundaries for `diff` or `rolling`.
