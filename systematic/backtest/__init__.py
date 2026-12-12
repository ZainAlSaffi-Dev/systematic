"""Turning positions into profit and loss, checking how much of it is luck, and seeing what happened.

A **backtest** replays your strategy on old prices: at every row you say what
you want to hold, and we work out what you would have made or lost. It is done
in a few lines of pandas (a "vectorised" backtest: no Python loop over time,
just whole-column maths).

Every function here follows these rules:

- `prices` is a Series (one asset) or a DataFrame (one column per asset).
- `positions` has the same shape and says how many **units** you *want* to
  hold at each row (+10 = long 10, -10 = short 10). It's the output of your
  strategy function.
- PnL (profit and loss) is in money, not percent. We never compound.

This is a folder of small files, one job each. Everything is imported here, so
`backtest.run_backtest(...)` works whichever file the function lives in:

| File | What it does | Main functions |
|---|---|---|
| `engine.py` | Books the PnL. Everything else is built on it. | `run_backtest`, `per_asset_pnl`, `perfect_foresight_positions` |
| `metrics.py` | Scores a PnL series. | `performance_metrics` |
| `bootstrap.py` | Measures how much of the result could come from luck. | `block_bootstrap`, `bootstrap_sharpe_ci`, `paired_bootstrap`, `monte_carlo_backtest` |
| `trades.py` | Lists what the strategy traded. | `trade_log`, `round_trips` |
| `logs.py` | Shows what happened row by row. | `set_logging`, `decision_log` |
| `charts.py` | Draws one interactive chart per function. | `equity_chart`, `trades_chart`, `asset_pnl_chart`, ... |
| `dashboard.py` | Puts every chart on one page with tabs. | `save_dashboard`, `show_dashboard` |
| `report.py` | Runs all of the above in one call. | `run_full_backtest`, `report_from_pnl` |

The short way to use it:

    report = backtest.run_full_backtest(prices, positions, signals=my_signal, cost_bps=5)
    backtest.save_dashboard(report, "backtest.html", open_browser=True)

Each file says at the top which other files it needs. If your data doesn't fit
`run_full_backtest`, copy the files you can use into your own project and call
their functions one at a time.
"""

from systematic.backtest import charts
from systematic.backtest.bootstrap import (
    block_bootstrap,
    bootstrap_sharpe_ci,
    choose_block_length,
    monte_carlo_backtest,
    paired_bootstrap,
)
from systematic.backtest.dashboard import (
    build_dashboard,
    save_dashboard,
    show_dashboard,
)
from systematic.backtest.engine import (
    per_asset_pnl,
    perfect_foresight_positions,
    run_backtest,
)
from systematic.backtest.logs import decision_log, log_every_trade, set_logging
from systematic.backtest.metrics import performance_metrics
from systematic.backtest.report import report_from_pnl, run_full_backtest
from systematic.backtest.trades import round_trips, trade_log

# The names `from systematic.backtest import *` gives you, and the ones meant to be used from outside.
__all__ = [
    "block_bootstrap",
    "bootstrap_sharpe_ci",
    "build_dashboard",
    "charts",
    "choose_block_length",
    "decision_log",
    "log_every_trade",
    "monte_carlo_backtest",
    "paired_bootstrap",
    "per_asset_pnl",
    "perfect_foresight_positions",
    "performance_metrics",
    "report_from_pnl",
    "round_trips",
    "run_backtest",
    "run_full_backtest",
    "save_dashboard",
    "set_logging",
    "show_dashboard",
    "trade_log",
]
