# Statistical tests cheatsheet

Every test lives in `systematic.stats_tests` and returns a dict with at least `stat`, `p_value` and `verdict`. The **null hypothesis** is the boring explanation the test tries to knock down. A **p-value** below your level (usually 0.05) means "the data would be weird if the null were true", so you reject it. A big p-value is *not* proof of the null.

| Test | Question it answers | Null hypothesis | How to read the p-value | When to use it in stat arb | When it misleads |
|---|---|---|---|---|---|
| `adf_test` | Does the series come back to an average? | It's a random walk (unit root): shocks are permanent | Small = reject random walk, looks **stationary** | First check on any spread or basket premium | Low power on short samples or slow reversion; a level shift looks like a random walk; wrong p-value on an *estimated* spread |
| `kpss_test` | Is the series stable around a fixed level? | It **is** stationary (the opposite of ADF) | Small = **NOT** stationary. Only reported between 0.01 and 0.10 (`p_value_is_bound`) | Second opinion next to ADF | Over-rejects on very persistent but stationary series; don't count its rejections alongside ADF's |
| `stationarity_check` | Do ADF and KPSS agree? | (both of the above) | Read `quadrant`: stationary / unit root / conflicting / low power | The go/no-go on a spread | "conflicting" and "low power" are not "stationary": plot it, get more data |
| `engle_granger_test` | Are two wandering prices tied together? | No cointegration: every mix $A - \beta B$ is still a random walk | Small = **cointegrated**. Uses MacKinnon critical values for an estimated spread | Pairs trading: gives the hedge ratio and the spread | Asymmetric (A on B $\neq$ B on A); hedge ratio is fitted on the whole sample (look-ahead); relationships break |
| `johansen_test` | How many stationary mixes among 3+ prices, with what weights? | Rank $\le r$ (tested $r = 0, 1, \dots$ in order, stop at the first non-rejection) | No p-value: trace stat vs 95% critical value. Read `rank` and `hedge_weights` | ETF vs components, baskets of related assets ($\le 12$) | Overstates the rank on finite samples; rank = number of assets means "each is stationary", not lots of pairs |
| `hurst_exponent` | Mean-reverting, random or trending? | None: descriptive, no p-value | $H < 0.5$ reverting, $H \approx 0.5$ random walk, $H > 0.5$ trending | Quick backup to ADF on a spread | Very noisy (a random walk on 1,000 points reads 0.35 to 0.6); only sees reversion within `max_lag`; a "$\times 2$" bug makes a random walk read 1.0 |
| `variance_ratio_test` | Do $q$-step moves add up like a random walk's? | Random walk: $\text{VR}(q) = 1$ | Small and $\text{VR} < 1$ = mean-reverting at that lag; $\text{VR} > 1$ = momentum | Checks reversion at a horizon you can actually hold | Low power on short samples; lag 2 misses slow reversion; testing many lags is multiple testing |
| `ljung_box_test` | Is there autocorrelation left? | No autocorrelation up to the chosen lag | Small = some pattern over time | On returns (signal?) or on model residuals (missed something?) | Never on prices; with lots of data, tiny useless autocorrelations come out "significant" |
| `granger_causality_test` | Do the past moves of one series help predict another? | The driver's past adds nothing once the target's own past is used | Small = the driver's past helps. Read `extra_r_squared` for the size | A lead-lag idea between two assets. Run it in both directions | Never on prices. On tick data a same-row link plus bid-ask bounce gives a rejection with no lead. A tiny p-value can go with a move far smaller than the half spread |
| `normality_test` | Are returns a bell curve? | Returns are normal | Small = not normal. Read `skew` and `excess_kurtosis` ($> 0$ = fat tails) | Before trusting "$\pm 2\sigma$ covers 95%" in sizing or risk | Use log returns: dollar changes on a price that doubled look fat-tailed; huge samples reject harmless departures |
| `benjamini_hochberg` | Which of many results are real? | (correction, not a test) | Use `reject` / `adjusted_p_values` vs your FDR | Any screen: pairs, assets, parameters | Correct over *every* test you ran, including the ones you threw away |
| `find_cointegrated_pairs` | Which pairs in my universe are cointegrated? | No cointegration, per pair | Use `passes_fdr`, not raw `p_value`. Check `half_life` too | The pairs screen | $O(n^2)$ pairs: about 60 assets is the ceiling; whole-sample fit, so run it on a training window |
| `run_test_battery` | What does every asset look like? | (one row of the tests above per column) | Correct each p-value column with BH before believing a row | First look at a new dataset (pass log prices) | 51 assets $\times$ 4 p-values $\approx$ 10 passes at 0.05 by luck alone |

## Reading an ACF and a PACF

Draw both charts on a stationary series (returns, changes, or a spread that passed its tests). The band is $\pm 1.96/\sqrt{n}$, and 1 bar in 20 falls outside it on a series with no memory. Lecture 02d builds every row.

| The series is | ACF | PACF | Model |
|---|---|---|---|
| White noise | Every bar inside the band | Every bar inside the band | Nothing to fit |
| AR($p$) | Tails off gradually | Cuts off after lag $p$ | `ARIMA(series, order=(p, 0, 0))`. With $p = 1$ this is the OU model |
| MA($q$) | Cuts off after lag $q$ | Tails off gradually | `order=(0, 0, q)`. One negative bar at lag 1 in tick changes is bid-ask bounce |
| ARMA($p$, $q$) | Tails off | Tails off | Fit small orders, keep the lowest BIC, check the residuals with `ljung_box_test` |
| Not stationary (a price) | Near 1 at every lag | One bar near 1 at lag 1 | Difference first: `order=(p, 1, q)` |
| Differenced once too often | About $-0.5$ at lag 1 | Tails off | Go back to the level |

## Is my spread tradeable?

1. `stationarity_check(spread)` says **stationary** (for an estimated spread: `engle_granger_test` / `johansen_test` first).
2. `ou.half_life(spread)` fits your holding period and the sample has many half-lives in it.
3. `hurst_exponent` below 0.5 and `variance_ratio_test` below 1 back it up.
4. If you screened many candidates, it survives `benjamini_hochberg`.
5. Then backtest out of sample with costs. Passing tests is necessary, not sufficient.
