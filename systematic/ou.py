r"""The Ornstein-Uhlenbeck (OU) model: a spread that keeps getting pulled back to its mean.

So basically, a good trading spread wanders away from its average and then
comes back. The OU model is the simplest maths for that. It says: every step,
a fixed fraction of the current gap from the mean disappears, and then a random
shock gets added on top.

The continuous-time version (what you see in papers) is

$$
dX = \theta (\mu - X)\, dt + \sigma\, dW
$$

- $X$ = the spread
- $dX$ = how much the spread changes over a tiny slice of time $dt$
- $\mu$ = the long-run mean the spread gets pulled back to
- $\theta$ = how hard it gets pulled back (bigger = faster reversion)
- $\sigma$ = how big the random kicks are, per unit of time
- $dW$ = the random kick itself (a tiny normally-distributed shock,
  "Brownian motion" if you want the proper name)

So basically: the change is "a pull towards $\mu$, proportional to how far away
you are" plus "a random kick".

The discrete version we actually fit on data (one row = one step) is an
AR(1) (autoregressive of order 1, "today depends on yesterday only"):

$$
s_t = c + \phi\, s_{t-1} + \varepsilon_t
$$

- $s_t$ = the spread at step $t$
- $c$ = a constant (the regression intercept)
- $\phi$ = persistence: the fraction of yesterday's level that carries over
- $\varepsilon_t$ = a random shock (noise) with standard deviation
  $\sigma_\varepsilon$. This is the shock over one whole row, and it is what
  the code calls `sigma`. It is not the same number as the $\sigma$ above.

They're the same model. With $\Delta t$ = the time between two rows:
$\phi = e^{-\theta\, \Delta t}$, $\mu = c / (1 - \phi)$, and
$\sigma_\varepsilon^2 = \sigma^2 (1 - \phi^2) / (2\theta)$.

The number everyone cares about is the **half-life**: how many steps until half
of a gap is gone. Half-life 20 means a spread that's 10 above its mean today is
expected to be 5 above in 20 steps. If the half-life is longer than the data
you have, you can't trade it (you'd see maybe one round trip).

Everything here takes a pandas Series (the spread) and gives back plain numbers
(a dict) or a Series. Nothing more advanced than OU lives here: no Kalman filter,
no optimal stopping.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def _check_spread(spread, min_length: int = 10) -> np.ndarray:
    """Turn the input into a float array and complain clearly if it's unusable."""
    values = np.asarray(spread, dtype=float)
    if values.ndim != 1:
        raise ValueError("spread must be one series (1-D), not a table: pass one column")
    if len(values) < min_length:
        raise ValueError(f"spread is too short for an OU fit: need at least {min_length} values, got {len(values)}")
    # We refuse NaNs instead of dropping them. Dropping them would glue together
    # two values that weren't next to each other in time, and the AR(1) regression
    # would think that jump was one normal step.
    if np.isnan(values).any():
        raise ValueError("spread has NaNs: fill or drop them first (e.g. spread.ffill() or spread.dropna())")
    if np.isinf(values).any():
        raise ValueError("spread has infinite values: check for a divide by zero upstream")
    if np.std(values) == 0:
        raise ValueError("spread is constant (zero variance): there is nothing to fit")
    return values


def fit_ou(spread: pd.Series) -> dict:
    r"""Fit the OU model to a spread and get its mean, persistence, half-life and noise size.

    Why you'd use it: before you trade a spread you want to know where its mean
    is, how fast it snaps back (half-life), and how far it normally strays
    (equilibrium std). Those three numbers set your entry bands and tell you how
    long a trade will last.

    Args:
        spread: a pandas Series (or 1-D array) of spread values, one per
            timestamp, with no NaNs. At least 10 values, but you want hundreds.

    Returns:
        A dict of plain floats:

            - `mean`: the level the spread gets pulled back to ($\mu$).
            - `persistence`: the fraction of a gap that survives one step ($\phi$).
              $0 < \phi < 1$ means mean-reverting. $\phi = 1$ means random walk.
            - `half_life`: steps until half a gap is gone,
              $h = -\ln 2 / \ln \phi$. `np.inf` if $\phi \ge 1$ (not
              mean-reverting). 0.0 if $\phi \le 0$ (the spread overshoots the
              mean every step).
            - `sigma`: standard deviation of the random shock each step ($\sigma_\varepsilon$).
            - `equilibrium_std`: how far the spread typically sits from its mean in
              the long run, $\sigma_\varepsilon / \sqrt{1 - \phi^2}$. NaN `mean` and
              inf `equilibrium_std` if not mean-reverting.

    Note: Changing this for your data:
        The half-life comes out in *rows*. On tick data that's ticks, on daily
        data that's days. Multiply by your bar length to get real time. If your
        data has gaps, fill or drop them before calling this.

    Warning: When it breaks:
        On a random walk the fitted persistence comes out a little *below* 1
        just by chance (the estimate is biased downward in short samples), so
        you'll get a big but finite half-life. Always check stationarity
        first (an ADF test). Also, if you fit on the whole sample and then
        trade on that same sample, you've used the future (look-ahead bias).

    Examples:
        >>> fit = fit_ou(spread)
        >>> fit["half_life"]
    """
    values = _check_spread(spread)

    # Line every value up with the one before it.
    spread_yesterday = values[:-1]
    spread_today = values[1:]

    # The AR(1) regression:  spread_today = c + phi * spread_yesterday + noise
    #   c     = the intercept (a constant)
    #   phi   = persistence, the slope: how much of yesterday's level carries over
    #   noise = a random shock with standard deviation sigma
    # sm.add_constant adds a column of 1s so the regression also fits the intercept c.
    regression = sm.OLS(spread_today, sm.add_constant(spread_yesterday)).fit()
    intercept = float(regression.params[0])  # this is "c"
    persistence = float(regression.params[1])  # this is "phi"
    # Floating-point rounding can turn an exact 1 (e.g. a perfect straight line)
    # into 0.9999999999999998, which would give an absurd mean like 4e15.
    # Anything that close to 1 is a random walk / trend, so call it exactly 1.
    if persistence > 1.0 - 1e-9:
        persistence = max(persistence, 1.0)

    # sigma = the standard deviation of the leftover noise. `scale` is the
    # residual variance with n - 2 degrees of freedom (we fitted 2 numbers).
    sigma = float(np.sqrt(regression.scale))

    # Half-life h: the gap shrinks by a factor phi each step, so after h steps
    # phi ** h of it is left. Set that to 0.5 and solve:  h = -ln(2) / ln(phi).
    # Careful: a lot of notebooks online (and the old IMC notebook this was
    # ported from) regress the *change* on yesterday's level, get a slope
    # beta = phi - 1, and write half_life = -ln(2) / beta. That's only an
    # approximation (ln(1 + beta) is roughly beta when beta is tiny), and it's
    # about 5% too long already at beta = -0.1. Use ln(phi).
    if persistence >= 1.0:
        # phi >= 1: gaps never shrink (random walk or explosive). Not mean-reverting.
        half_life = np.inf
    elif persistence <= 0.0:
        # phi <= 0: the spread overshoots the mean and flips sign every step.
        # That's mean reversion faster than one row, so there's nothing to wait for.
        half_life = 0.0
    else:
        half_life = float(-np.log(2.0) / np.log(persistence))

    if abs(persistence) < 1.0:
        # The long-run mean mu solves mu = c + phi * mu, so mu = c / (1 - phi).
        mean = intercept / (1.0 - persistence)
        # Each step keeps phi of the old variance and adds sigma**2 of new noise.
        # In the long run those balance:  var = phi**2 * var + sigma**2,
        # so var = sigma**2 / (1 - phi**2). Take the square root to get the std.
        equilibrium_std = sigma / np.sqrt(1.0 - persistence**2)
    else:
        # No long-run mean or spread exists for a random walk: it just wanders off.
        mean = np.nan
        equilibrium_std = np.inf

    return {
        "mean": float(mean),
        "persistence": persistence,
        "half_life": float(half_life),
        "sigma": sigma,
        "equilibrium_std": float(equilibrium_std),
    }


def half_life(spread: pd.Series) -> float:
    """How many steps it takes for half of a gap from the mean to disappear.

    Why you'd use it: it's the one number that tells you if a spread is worth
    trading. Short half-life = lots of round trips in your data. Half-life
    longer than your data = you'd barely see one.

    Args:
        spread: a pandas Series (or 1-D array) of spread values with no NaNs.

    Returns:
        The half-life in rows (steps), as a float. `np.inf` if the spread is
        not mean-reverting (persistence of 1 or more).

    Note: Changing this for your data:
        Rows are whatever your data is: ticks, minutes, days. Convert
        afterwards, e.g. a half-life of 30 on 5-minute bars is 150 minutes.

    Warning: When it breaks:
        A random walk usually gives a large finite number rather than inf,
        because the estimate is noisy. Treat anything longer than about a third
        of your sample as "not mean-reverting". See `fit_ou` for the rest.

    Examples:
        >>> half_life(spread)
    """
    # All the work happens in fit_ou; this just picks out one number.
    return fit_ou(spread)["half_life"]


def simulate_ou(
    n_steps: int, mean: float, persistence: float, sigma: float, start: float | None = None, seed: int = 0
) -> pd.Series:
    r"""Make a fake spread from OU parameters, e.g. the ones `fit_ou` gave you.

    Why you'd use it: fit a real spread, simulate from the fit, and look at
    the two side by side. If the fake one looks nothing like the real one, the
    OU model is a bad description of your spread. It's also how you check the
    fit works: simulate with known numbers, refit, see if you get them back.

    Args:
        n_steps: number of steps to simulate.
        mean: the level the series gets pulled back to ($\mu$).
        persistence: the fraction of the gap that survives each step ($\phi$).
            Needs $|\phi| < 1$ for the series to settle down.
        sigma: standard deviation of the random shock each step. This is the
            `sigma` from `fit_ou`, NOT `equilibrium_std` (that would make the
            paths too wide).
        start: the first value. Defaults to `mean`.
        seed: random seed, for reproducibility.

    Returns:
        A pandas Series of length `n_steps`, indexed 0..n_steps-1.

    Note: Changing this for your data:
        This is exactly the model in `data.ou_process`, just set up with
        persistence and sigma instead of half-life and vol. With
        $\phi = 0.5^{1/h}$ ($h$ the half-life) and the same seed you get the
        same numbers. To match a real index, do `simulated.index = spread.index`.

    Warning: When it breaks:
        With $\phi \ge 1$ it's a random walk (or it explodes), so
        don't expect it to hover around `mean`.

    Examples:
        >>> fit = fit_ou(spread)
        >>> fake = simulate_ou(len(spread), fit["mean"], fit["persistence"], fit["sigma"])
    """
    if not isinstance(n_steps, (int, np.integer)) or n_steps < 1:
        raise ValueError(f"n_steps must be a whole number >= 1, got {n_steps!r}")
    if sigma < 0:
        raise ValueError(f"sigma is a standard deviation so it can't be negative, got {sigma}")
    if start is None:
        start = mean

    random_generator = np.random.default_rng(seed)
    # The model:  value_today = mean + phi * (value_yesterday - mean) + shock
    #   phi   = persistence (how much of yesterday's gap survives)
    #   shock = a random normal number with standard deviation sigma
    values = np.empty(n_steps)
    values[0] = start
    shocks = random_generator.normal(0.0, sigma, size=n_steps)  # shocks[0] is unused
    for step in range(1, n_steps):
        gap_yesterday = values[step - 1] - mean
        values[step] = mean + persistence * gap_yesterday + shocks[step]
    return pd.Series(values, name="simulated_ou")


def ou_zscore(spread: pd.Series, fit: dict) -> pd.Series:
    r"""How far the spread is from its OU mean, in units of the OU long-run std.

    $$
    z_t = \frac{s_t - \mu}{\sigma_{eq}}
    $$

    where $\mu$ is the fitted `mean` and $\sigma_{eq}$ is `equilibrium_std`.

    Why you'd use it: it's the z-score you trade on once you believe the OU
    model. $z = 2$ means the spread is 2 long-run standard deviations above
    the level it keeps coming back to.

    Args:
        spread: a pandas Series of spread values.
        fit: the dict from `fit_ou`, ideally fitted on *earlier* data than
            `spread` (a training period).

    Returns:
        A pandas Series of z-scores with the same index as `spread`.

    Note: Changing this for your data:
        Unlike `signals.zscore`, the mean and std here are fixed numbers, not
        rolling ones, so there are no NaNs at the start. Refit every so often
        (e.g. every week of data) if the mean drifts.

    Warning: When it breaks:
        If you fit on the same data you then trade, the mean and std already
        know the future. And if the spread's mean shifts after the fit, the
        z-score stays stuck on one side and you keep adding to a losing trade.

    Examples:
        >>> fit = fit_ou(train_spread)
        >>> test_zscore = ou_zscore(test_spread, fit)
    """
    if not np.isfinite(fit["equilibrium_std"]) or fit["equilibrium_std"] <= 0:
        raise ValueError("the fit is not mean-reverting (persistence >= 1), so there's no OU z-score to compute")
    # (spread - mu) / equilibrium std. The same idea as a normal z-score, but the
    # mean and std come from the model instead of from a rolling window.
    return (spread - fit["mean"]) / fit["equilibrium_std"]


def ou_bands(spread: pd.Series, entry_std: float = 2.0, exit_std: float = 0.0) -> dict:
    r"""Entry and exit price levels for a spread, set from its OU fit.

    Why you'd use it: the simple rule "sell when the spread is 2 std above its
    mean, close when it's back at the mean" needs actual levels. These come
    from the OU fit: the mean $\mu$ and the long-run (equilibrium) std
    $\sigma_{eq}$. The upper entry is $\mu + k\,\sigma_{eq}$ and the lower
    entry is $\mu - k\,\sigma_{eq}$, with $k$ = `entry_std`; the exits use
    `exit_std` the same way.

    Bollinger bands do the same thing with a *rolling* mean and std, which move
    every step. OU bands are constant: they use the model's long-run std, which
    is estimated from the whole fitting period. That's steadier, but it's only
    right if the spread really is OU with a fixed mean.

    Args:
        spread: a pandas Series of spread values to fit (your training period).
        entry_std: how many long-run stds away from the mean you open a trade.
            Bigger = fewer trades, each with more room to profit.
        exit_std: how many long-run stds away from the mean you close. 0 = close
            at the mean. Must be smaller than `entry_std`.

    Returns:
        A dict of plain floats: `mean`, `upper_entry` (sell above this),
        `lower_entry` (buy below this), `upper_exit` and `lower_exit` (close a
        short below `upper_exit`, close a long above `lower_exit`), and
        `equilibrium_std`.

    Note: Changing this for your data:
        If you trade costs a lot, push `entry_std` up so each trade earns more
        than it costs. 2.0 is a habit, not an optimum.

    Warning: When it breaks:
        Raises ValueError if the spread isn't mean-reverting ($\phi \ge 1$).
        Fitting on the data you then trade is look-ahead: fit on a training
        period, then use the bands on later data.

    Examples:
        >>> bands = ou_bands(train_spread, entry_std=2.0, exit_std=0.0)
        >>> bands["upper_entry"]
    """
    if entry_std <= exit_std or exit_std < 0:
        raise ValueError(f"need entry_std > exit_std >= 0, got entry_std={entry_std}, exit_std={exit_std}")
    fit = fit_ou(spread)
    if not np.isfinite(fit["equilibrium_std"]):
        raise ValueError("the spread is not mean-reverting (persistence >= 1), so OU bands don't exist")
    mean = fit["mean"]
    equilibrium_std = fit["equilibrium_std"]
    # Same as Bollinger: mean +- k * std, but with the model's constant long-run std.
    return {
        "mean": mean,
        "upper_entry": mean + entry_std * equilibrium_std,
        "lower_entry": mean - entry_std * equilibrium_std,
        "upper_exit": mean + exit_std * equilibrium_std,
        "lower_exit": mean - exit_std * equilibrium_std,
        "equilibrium_std": equilibrium_std,
    }


def expected_holding_time(entry_std: float, exit_std: float, half_life: float) -> float:
    r"""Rough number of steps a trade lasts: how long the *average* path takes to go from entry to exit.

    Why you'd use it: to get a feel for how long your money is tied up, and to
    sanity-check a strategy (if trades last longer than your data, rethink).

    The expected gap from the mean halves every half-life. Starting at
    `entry_std` ($k_{in}$) and waiting until it's down to `exit_std`
    ($k_{out}$) takes

    $$
    h \log_2\left(\frac{k_{in}}{k_{out}}\right)
    $$

    steps, with $h$ = `half_life`. E.g. entry 2, exit 1 is one half-life;
    entry 2, exit 0.5 is two half-lives.

    Args:
        entry_std: where you open, in long-run stds from the mean (e.g. 2.0).
        exit_std: where you close, in long-run stds from the mean. Must be $> 0$
            here: the average path only ever gets *close* to the mean, never
            exactly to it.
        half_life: from `fit_ou` or `half_life`, in steps.

    Returns:
        A float, in the same units as `half_life` (rows).

    Note: Changing this for your data:
        If your rule exits at the mean (exit_std = 0), plug in a small number
        like 0.25 to get a ballpark. The random noise is what actually carries
        the spread across the mean.

    Warning: When it breaks:
        It's the time for the *average* path. Real trades are noisy: some close
        much faster, some take many times longer, and some never close before
        your data ends. Don't use it as a timeout. For the proper maths of the
        best entry and exit levels, look up "optimal stopping for OU"
        (Leung and Li); it's beyond this course.

    Examples:
        >>> expected_holding_time(2.0, 0.5, half_life=20)
        40.0
    """
    if not 0 < exit_std < entry_std:
        raise ValueError(f"need 0 < exit_std < entry_std, got entry_std={entry_std}, exit_std={exit_std}")
    if half_life <= 0:
        raise ValueError(f"half_life must be positive, got {half_life}")
    # Each half-life halves the gap, so the number of halvings is log2(entry / exit).
    return float(half_life * np.log2(entry_std / exit_std))
