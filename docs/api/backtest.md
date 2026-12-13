# `systematic.backtest`

::: systematic.backtest
    options:
      members: false

## The short way: everything in one call

```python
from systematic import backtest, signals

# prices: one column per asset. spread: a Series you built from them.
# my_strategy: your function that turns prices into target positions.
spread_zscore = signals.zscore(spread, window=50)
positions = my_strategy(prices)

report = backtest.run_full_backtest(prices, positions, signals=spread_zscore, cost_bps=5)
backtest.save_dashboard(report, "backtest.html", signal_levels=[-2, 2], open_browser=True)
```

`report` is a dict of plain pandas tables (`result`, `trades`, `round_trips`, `asset_pnl`, `log`, and the inputs `prices`, `positions` and `signals`) and three dicts of numbers (`metrics`, `sharpe_interval`, `settings`). The dashboard is one web page with a tab per topic.

To see what each step is doing while it runs, switch the log on first:

```python
backtest.set_logging(True)                    # one line per function call
backtest.set_logging(True, every_trade=True)  # plus one line per row with a trade, with the values at that row
backtest.set_logging(False)                   # silent again
```

## When your data doesn't fit

Every file in the folder does one job and every function takes plain pandas objects, so you can use only the pieces your data can fill:

| You have | Use |
|---|---|
| Prices and target positions | `run_full_backtest`, then `save_dashboard` |
| Only a PnL series (from `validation.walk_forward_backtest`, which refits the strategy on a rolling window, or from another simulator) | `report_from_pnl`, then `save_dashboard`, or one of `charts.equity_chart`, `charts.period_pnl_chart`, `charts.pnl_histogram`, `charts.rolling_sharpe_chart` |
| Prices and your own table of fills | `charts.trades_chart(price, trades)` with columns `time`, `side`, `units`, `price` |
| PnL per asset from somewhere else | `charts.asset_pnl_chart` and `charts.asset_totals_chart` |
| A report you built yourself | `build_dashboard({"result": ..., "trades": ..., "prices": ...})`, which draws the tabs it has data for. Only `result` is required |

Each file says at the top which other files it needs, so you can copy only those into your own project.

## Booking PnL: `engine.py`

::: systematic.backtest.engine

## Scoring: `metrics.py`

::: systematic.backtest.metrics

## Trades and round trips: `trades.py`

::: systematic.backtest.trades

## The log: `logs.py`

::: systematic.backtest.logs

## Everything in one call: `report.py`

::: systematic.backtest.report

## Charts: `charts.py`

::: systematic.backtest.charts

## The dashboard: `dashboard.py`

::: systematic.backtest.dashboard

## How much is luck: `bootstrap.py`

::: systematic.backtest.bootstrap
