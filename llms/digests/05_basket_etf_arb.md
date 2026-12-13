## 05 Basket and ETF arbitrage
Covers: creation/redemption arbitrage, basket NAV and premium, the no-arbitrage cost band, hedged vs unhedged trades, z-score and cost-band rules, rebuilding an index.
Terms: recipe = units $w_i$ of each component per ETF share (units, not money); NAV = $\sum_i w_i P_{i,t}$, the fair value; premium = ETF price minus NAV (negative is a discount); authorised participant (AP) = firm allowed to swap components for a new ETF share (creation) or a share for components (redemption); all-in cost $c_t = s_{ETF,t} + \sum_i w_i s_{i,t} + f$ with $s$ = half-spread, $f$ = issuer fee; no-arbitrage band = $|premium_t| \le c_t$.
Method:
1. Creation/redemption: premium $> c$: buy components at ask, create, sell ETF at bid; premium $< -c$: buy ETF, redeem, sell components; else no trade. Profit $|premium| - c$.
2. Without AP rights both legs stay open until the premium shrinks. Hedge: component position $= -w_i \times$ ETF position, so PnL $= q\,\Delta premium$.
3. Use the published recipe, not a regression. Test the premium with `adf_test` and `ou.half_life` before trading.
4. `basket_arbitrage`: rolling z-score of the premium (default window 200, entry 2, exit 0.5) into `band_state_machine`; absorbs a constant offset.
5. `creation_redemption_arbitrage`: mispricing = premium minus `fair_premium` against band `creation_cost`, exit 0, always hedged; fit `fair_premium` on train only.
Calls:
```python
from systematic import backtest, data, ou, signals, stats_tests, strategies

weights = {"X": 6.0, "Y": 3.0, "Z": 1.0}
fake = data.etf_basket(2000, weights, half_life=10, mispricing_vol=1.0, seed=0)
premium = signals.basket_spread(fake, weights, "ETF")  # ETF minus NAV
print(stats_tests.adf_test(premium)["verdict"], ou.half_life(premium))
hedged = strategies.basket_arbitrage(fake, weights, "ETF", window=200, entry_z=2.0,
                                     exit_z=0.5, hedge_components=True)
result = backtest.run_backtest(fake, hedged, cost_bps=0)
print(backtest.performance_metrics(result["pnl"].iloc[200:]))
band_positions = strategies.creation_redemption_arbitrage(fake, weights, "ETF",
                                                          creation_cost=2.0, fair_premium=0.0)
```
Breaks when: only the ETF leg is traded (market bet); money weights or regression weights; `fair_premium=0` with an offset holds one side; window too short ($|z| \le (L-1)/\sqrt{L}$); costs not counted on every leg; mid used instead of bid/ask.
On the sample data: fake ETF: half-life 10.3 (planted 10), hedge removes 98% of PnL variance; hedged makes 93.07 (Sharpe 1.78), unhedged loses 27.02. Prosperity `PICNIC_BASKET1` (6 CROISSANTS, 3 JAMS, 1 DJEMBES): tick-0 premium $-90$, $c_0 = 12$, mean cost 11.35; mean premium about $-55$, ADF p 0.72, half-life 257 ticks; `PICNIC_BASKET2` p 0.54. Not shown to be stationary. Hedging removes only about 4% of variance. `basket_arbitrage` on `PICNIC_BASKET1` hedged: 173 at 0 bp, $-147$ at 1 bp. Offset moved from $-87.4$ (first half) to $-22.5$; cost band lost 33.94 with `fair_premium=0` and 140.93 with the train mean. `ALGO` rebuilt within 0.0076: no trades.
