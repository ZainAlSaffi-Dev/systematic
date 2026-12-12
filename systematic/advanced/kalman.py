r"""A hedge ratio that updates itself every step: the Kalman filter for pairs trading.

What problem this solves: in a pairs trade the spread is
$a_t - \beta\, b_t - c$, with $a_t$ = `price_a`, $b_t$ = `price_b`,
$\beta$ the hedge ratio and $c$ the intercept. In real data the hedge ratio
drifts (a company grows, an ETF rebalances). A hedge ratio fitted once (OLS)
goes stale, and the "spread" starts trending, which a mean-reversion strategy
reads as a never-ending signal. A rolling OLS adapts, but it lags by about
half its window and jumps when old rows drop out. The **Kalman filter**
updates the estimate every step, by exactly the right amount given how noisy
the prices are and how fast the ratio is allowed to drift.

Why the basic version isn't enough: `signals.ols_hedge_ratio` assumes the
ratio never changes; `signals.rolling_hedge_ratio` forces you to pick a
window, throws away everything older, and treats every row in the window as
equally important.

Prerequisites: lecture 03 (pairs, OLS hedge ratio, rolling hedge ratio).
Some comfort with matrix multiplication (`@`) helps. You can skip this if
your OLS hedge ratio on a training period stays good on the test period
(plot the spread on the test period: if it doesn't trend, you don't need this).

The model (written by us; the original competition code had no pair filter):

$$
\begin{aligned}
x_t &= [\beta_t,\ c_t]^\top && \text{hidden state} \\
x_t &= x_{t-1} + w_t, \quad w_t \sim N(0, Q) && \text{state moves} \\
a_t &= \beta_t\, b_t + c_t + v_t = H_t\, x_t + v_t, \quad H_t = [b_t,\ 1], \quad v_t \sim N(0, R) && \text{what we see}
\end{aligned}
$$

- **state** $x_t$: the two numbers (hedge ratio $\beta_t$ and intercept $c_t$)
  we can't see directly but want to track. $w_t$ is the process noise and
  $v_t$ the observation noise.
- **$Q$** (process noise covariance) $= \delta I$, with $\delta$ = `delta` and
  $I$ the identity matrix: how much each of the two numbers is allowed to
  random-walk per step. Small $\delta$ = "the ratio barely moves", so the
  filter is slow and smooth.
- **$R$** (observation noise variance, `observation_noise`): how far $a_t$
  typically sits from the line on a given day, in price units squared. Big
  $R$ = "single days are noisy", so the filter trusts each new price less.
- **$P$** (state covariance): the filter's own uncertainty about the state.

Every step does a predict and an update:

$$
\begin{aligned}
\hat{x}_t &= x_{t-1} && \text{predict: random walk, so the best guess is no change} \\
P^-_t &= P_{t-1} + Q && \text{but we're less sure than yesterday} \\
e_t &= a_t - H_t\, \hat{x}_t && \text{compare: the "innovation", the surprise (the spread)} \\
S_t &= H_t P^-_t H_t^\top + R && \text{how big a surprise is normal} \\
K_t &= P^-_t H_t^\top / S_t && \text{gain: how much to move per unit of surprise} \\
x_t &= \hat{x}_t + K_t\, e_t && \text{update} \\
P_t &= P^-_t - K_t H_t P^-_t &&
\end{aligned}
$$

$\hat{x}_t$ and $P^-_t$ are the predicted state and its covariance
(`state_pred` and `P_pred` in the code).

Only $\delta / R$ matters for how fast the filter adapts. Bigger $\delta$
relative to $R$ = faster, jumpier hedge ratio.

Further reading (refinements we left out): pick $\delta$ and $R$ by maximum
likelihood. The **likelihood** of a setting is how probable the spreads you
actually saw are under the model with that setting: each $e_t$ should look
like a draw from $N(0, S_t)$, so add up the log of the $N(0, S_t)$ density at
$e_t$ over all $t$ and pick the $\delta$ and $R$ that make the total biggest.
The Kalman **smoother** (uses future rows, so it's only for
analysis, never for a signal); a multi-asset state-space model fitted by EM.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from systematic.signals import _check_pair


def kalman_hedge_ratio(
    price_a: pd.Series, price_b: pd.Series, delta: float = 1e-4, observation_noise: float = 1.0
) -> pd.DataFrame:
    r"""Track a drifting hedge ratio and intercept with a 2-state Kalman filter, one step at a time.

    Why you'd use it: it gives you a hedge ratio for every row that only uses
    rows up to that one (no look-ahead), adapts smoothly when the true ratio
    drifts, and gives you a spread with its own "normal size" (`spread_std`)
    for free, so `spread / spread_std` is a ready-made z-score.

    See the module docstring for the full model and the predict/update
    equations, with every symbol explained.

    Args:
        price_a: prices of asset A (the one on the left), a pandas Series.
        price_b: prices of asset B, same index as `price_a`, no NaNs.
        delta: variance of each step of the hedge ratio's (and intercept's)
            random walk ($Q = \delta I$). Bigger = adapts faster but
            noisier. Try $10^{-6}$ (nearly constant) to $10^{-3}$ (very fast).
        observation_noise: variance of `price_a` around the line on a single
            day ($R$), in price units squared. Roughly the variance of the
            OLS spread on a training period is a good start.

    Returns:
        A DataFrame with the same index as `price_a` and columns
        `hedge_ratio`, `intercept` (the state after seeing row $t$),
        `spread` (`price_a` minus the prediction made BEFORE seeing row $t$'s
        `price_a`, the innovation $e_t$) and `spread_std` ($\sqrt{S_t}$, the size of a
        normal surprise). The first 10 to 20 rows are warm-up: the filter
        starts with no idea of the answer and the numbers jump around.

    Note: Changing this for your data:
        The filter starts very unsure (prior variance $10^4$, so a std of 100,
        on both numbers). If your prices are in the tens of thousands, the
        intercept may need a bigger prior: change `prior_variance` in the
        body of this function.
        For log prices, pass `np.log(price_a)` and `np.log(price_b)`.

    Warning: When it breaks:
        The filter will happily track ANY two series, cointegrated or not: a
        fast enough hedge ratio makes any spread look small. Check the pair is
        cointegrated on a training period first, and keep $\delta$ small. Also
        $Q$ uses the same $\delta$ for the ratio (no units) and the intercept
        (price units), which is a crude but common shortcut.

    Examples:
        >>> filtered = kalman_hedge_ratio(prices["A"], prices["B"], delta=1e-5, observation_noise=1.0)
        >>> z_score = filtered["spread"] / filtered["spread_std"]
    """
    if np.ndim(price_a) != 1 or np.ndim(price_b) != 1:
        raise ValueError("price_a and price_b must each be ONE column of prices (a Series), e.g. prices['A'], not prices[['A']]")
    _check_pair(price_a, price_b)
    if len(price_a) < 3:
        raise ValueError(f"need at least 3 rows, got {len(price_a)}")
    # Written as "not > 0" (instead of "<= 0") so that NaN is rejected too.
    if not delta > 0:
        raise ValueError(f"delta must be positive, got {delta}")
    if not observation_noise > 0:
        raise ValueError(f"observation_noise must be positive, got {observation_noise}")

    price_a_values = np.asarray(price_a, dtype=float)
    price_b_values = np.asarray(price_b, dtype=float)
    n_rows = len(price_a_values)

    # Q: how much [hedge_ratio, intercept] can random-walk per step.
    process_covariance = delta * np.eye(2)
    # Start at [0, 0] but say we're very unsure (big P), so the first few rows decide the values.
    prior_variance = 1e4
    state = np.zeros(2)  # [hedge_ratio, intercept]
    state_covariance = prior_variance * np.eye(2)  # "P"

    hedge_ratios = np.empty(n_rows)
    intercepts = np.empty(n_rows)
    spreads = np.empty(n_rows)
    spread_stds = np.empty(n_rows)

    for step in range(n_rows):
        # H_t: the row that turns the state into a predicted price_a, [price_b_t, 1].
        observation_row = np.array([price_b_values[step], 1.0])

        # --- Predict ---
        # Random walk: tomorrow's best guess is today's state, but with extra uncertainty Q.
        predicted_state = state
        predicted_covariance = state_covariance + process_covariance  # P_pred = P + Q

        # --- Compare with what we actually see ---
        # Innovation: how far price_a is from where yesterday's hedge ratio says it should be.
        spread = price_a_values[step] - observation_row @ predicted_state
        # S = H P_pred H' + R: uncertainty from the state plus the day-to-day noise.
        spread_variance = observation_row @ predicted_covariance @ observation_row + observation_noise

        # --- Gain ---
        # K = P_pred H' / S. A 2-vector: how much to move the hedge ratio and the intercept per unit of surprise.
        gain = predicted_covariance @ observation_row / spread_variance

        # --- Update ---
        state = predicted_state + gain * spread
        # P = P_pred - K H P_pred: we've learned something, so we're less unsure than before.
        state_covariance = predicted_covariance - np.outer(gain, observation_row) @ predicted_covariance
        # Rounding errors can make P very slightly non-symmetric; averaging with its transpose fixes that.
        state_covariance = 0.5 * (state_covariance + state_covariance.T)

        hedge_ratios[step] = state[0]
        intercepts[step] = state[1]
        spreads[step] = spread
        spread_stds[step] = np.sqrt(spread_variance)

    return pd.DataFrame(
        {"hedge_ratio": hedge_ratios, "intercept": intercepts, "spread": spreads, "spread_std": spread_stds},
        index=price_a.index if isinstance(price_a, pd.Series) else None,
    )
