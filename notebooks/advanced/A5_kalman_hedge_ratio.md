# A5 · Kalman filter: a hedge ratio that updates itself

A pairs spread is $A_t - h\,B_t - c$. On the AENO / NWIG pair from the Algothon panel, the OLS hedge ratio fitted on the first 250 days is 0.655 and the one fitted on the last 250 days is 0.885. A hedge ratio fitted once goes stale, the "spread" starts trending, and a mean-reversion strategy keeps betting against the trend: traded on the second half with the first-half ratio, this pair makes an annual Sharpe of 0.29. The **Kalman filter** re-estimates $h$ and $c$ every day, moving each estimate by an amount that depends on how noisy the prices are and how fast the ratio is allowed to drift. This lecture builds it from a single hidden number up to the two-number hedge-ratio filter in `kalman.kalman_hedge_ratio`.

The lecture opens with the one update rule the filter is built on, in small numbers (**Start here**). Sections 1 to 7 then derive how the filter chooses its settings and apply it to a pair.

**What you'll be able to do after this lecture**

- Update a running guess by hand with "move by a share of the surprise", and say what a big and a small share do.
- Write the state equation and the observation equation of a state-space model, and say what every symbol is, its shape and its units.
- Derive the Kalman gain as a variance-weighted average for one hidden number, and as a regression slope for the two-number case.
- Run three steps of the filter by hand, and reproduce them with code and with the library.
- Say what $\delta$ (in $Q = \delta I$), the observation noise $R$ and the starting uncertainty control, and choose them for a pair.
- Read a Kalman hedge ratio honestly, including the trade-off between the hedge ratio and the intercept.

**What you need first**

- Lecture 03: pairs, `ols_hedge_ratio`, `rolling_hedge_ratio`, the spread and its z-score.
- Lecture 04: the OU process and the random walk.
- Lecture 06: `run_backtest`, `performance_metrics`.
- Lecture A4, section 2: the best guess of one number from another is covariance over variance.
- Matrix multiplication (`@`), transpose, and the variance of a weighted sum.
- The **Start here** section needs only subtraction and multiplication.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from systematic import data, signals
from systematic.backtest import run_backtest, performance_metrics
from systematic.advanced import kalman

%matplotlib inline
```

## Start here: move your guess by a share of the surprise

**The problem.** A hedge ratio is not written anywhere. You see noisy numbers that hint at it, and it changes slowly over time. You want a running guess that follows the real changes and ignores the noise. Every method for this, the Kalman filter included, uses one update rule. Here is the rule in small numbers.

**Prerequisites:** subtraction and multiplication. Nothing else.

**The words.**

- The **hidden value** is the number you want to track. Later it is the hedge ratio. You never see it directly.
- A **reading** is a noisy look at it: the hidden value plus noise.
- The **surprise** is the new reading minus your current guess.
- The **gain** is the share of the surprise you move your guess by. It is a number between 0 and 1.

**The rule.**

$$
\text{new guess} = \text{old guess} + \text{gain} \times \text{surprise}
$$

**By hand.** Start with a guess of 2.0 and a gain of 0.5. The readings come in as 2.4, 2.2, 2.6 and 2.3.

| step | old guess | reading | surprise | 0.5 times the surprise | new guess |
|---|---|---|---|---|---|
| 1 | 2.0 | 2.4 | $+0.4$ | $+0.2$ | 2.2 |
| 2 | 2.2 | 2.2 | 0 | 0 | 2.2 |
| 3 | 2.2 | 2.6 | $+0.4$ | $+0.2$ | 2.4 |
| 4 | 2.4 | 2.3 | $-0.1$ | $-0.05$ | 2.35 |

**The gain is the whole decision.**

- A gain of 1 moves the guess all the way to each new reading. It follows a real change at once, and it also follows every bit of noise.
- A gain of 0 never moves the guess.
- A small gain gives a smooth guess that takes a long time to follow a real change. A large gain gives a quick guess that jumps around.

**What the Kalman filter adds.** It works out the gain for you, on every row, from two numbers you give it: how fast the hidden value can drift, and how noisy the readings are. Noisy readings and a slow drift give a small gain. Clean readings and a fast drift give a large one. It also keeps track of how unsure the current guess is, so it starts with a large gain and lowers it as it learns.

| piece of the example | where the lecture builds it |
|---|---|
| the hidden value and the readings, with symbols | section 1 |
| the gain, derived from the drift and the noise | section 2 |
| what the drift setting does to the guess | section 3 |
| two hidden values at once: the hedge ratio and the intercept | section 4 |
| choosing the settings | section 5 |
| simulated and real pairs | sections 6 and 7 |

**Nearest related concept:** the exponentially weighted average, `ewm` in pandas (lecture 00b, section 4.4). It is this exact rule with a gain that never changes, called `alpha`. The Kalman filter differs in one way: its gain is computed on every row from the drift and the noise, so it can be large when the guess is unsure and small when it is settled.

The code below tracks a hidden value that jumps from 2 to 3 halfway through, with three different fixed gains.

```python
random_generator = np.random.default_rng(0)
hidden_value = np.r_[np.full(100, 2.0), np.full(100, 3.0)]        # 2.0 for 100 rows, then 3.0 for 100 rows
readings = hidden_value + random_generator.normal(0.0, 0.5, 200)   # what we see: hidden value + noise of size 0.5

guesses, summary = {}, {}
for gain in [0.05, 0.3, 1.0]:
    guess = 2.0
    guess_per_row = []
    for reading in readings:
        guess = guess + gain * (reading - guess)                   # the rule
        guess_per_row.append(guess)
    guess_per_row = np.array(guess_per_row)
    guesses[f"gain {gain}"] = guess_per_row
    summary[f"gain {gain}"] = {
        "average error before the jump": np.abs(guess_per_row[:100] - 2.0).mean(),
        "rows after the jump until the guess passes 2.8": int(np.argmax(guess_per_row[100:] > 2.8)),
    }
display(pd.DataFrame(summary).T.round(2))

figure, chart = plt.subplots(figsize=(10, 3.8))
chart.plot(readings, ".", color="lightgray", label="readings")
chart.plot(hidden_value, color="k", lw=1.5, label="hidden value")
for label, guess_per_row in guesses.items():
    if label != "gain 1.0":                                        # with a gain of 1 the guess is the reading itself
        chart.plot(guess_per_row, lw=1.2, label=label)
chart.set_xlabel("row"); chart.legend(); chart.set_title("A small gain is smooth and slow. A large gain is quick and noisy.");
```

**The code, line by line.**

- `np.full(100, 2.0)` is 100 copies of 2.0, and `np.r_[..., ...]` joins the two blocks end to end.
- The inner loop applies the rule once per reading. `reading - guess` is the surprise.
- `np.abs(guess_per_row[:100] - 2.0).mean()` is the average distance between the guess and the true 2.0 over the first 100 rows, where nothing changes. It measures how much noise gets into the guess.
- `np.argmax(guess_per_row[100:] > 2.8)` is the position of the first row after the jump where the guess is above 2.8. It measures how fast the guess follows a real change.

**How to read the output.**

- Gain 0.05: before the jump the guess is 0.07 away from the truth on average, but after the jump it needs 33 rows to get most of the way to 3.
- Gain 0.3: the error before the jump is 0.17, more than twice as big, and the jump is followed in 4 rows.
- Gain 1: the guess is the reading itself. It follows the jump at once and carries all of the noise, an average error of 0.40.

No fixed gain is good at both. That trade-off is what the Kalman filter manages by changing the gain as it goes.

**When it breaks / common mistakes.**

- **A gain that is too large.** The hedge ratio follows noise, the spread built from it is always near 0, and there is nothing left to trade.
- **A gain that is too small.** The hedge ratio is out of date after a real change, and the spread trends.
- **Judging the guess by how smooth it looks.** A smooth line can be far from the truth. Judge it on rows it has not seen yet.

### Check your understanding (start here)

1. Your guess is 1.5, the reading is 1.9 and the gain is 0.25. What is the new guess?
2. With a gain of 1, what is the guess after each reading?
3. The readings are very noisy and the hidden value hardly changes. Do you want a large gain or a small one?
4. After the jump from 2 to 3, the guess with gain 0.05 needs about 33 rows to pass 2.8. Why so many?

## 1. A hidden state that drifts

**The problem.** The hedge ratio is never printed anywhere. We only see prices, and they are noisy. Before tracking two hidden numbers (hedge ratio and intercept), we track one: a hidden level that wanders, seen through noisy measurements.

**Prerequisites.** Lecture 04 (the random walk).

**The state equation.** The hidden number on day $t$ is $x_t$, the **state**. It takes a random step each day:

$$x_t = x_{t-1} + w_t, \qquad w_t \sim \mathcal{N}(0, q).$$

- $x_t$: the state, a single number here. Unknown.
- $w_t$: the **process noise**, the step the state takes on day $t$, normal with mean 0.
- $q$: the **process noise variance**, the variance of one step. It sets how fast the state can drift: after $n$ days the state has moved by a random amount with variance $n q$.

This is a random walk (lecture 04), which has no pull back to any level, so the best guess for tomorrow is today's value.

**The observation equation.** What we see on day $t$ is the state plus measurement noise:

$$y_t = x_t + v_t, \qquad v_t \sim \mathcal{N}(0, r).$$

- $y_t$: the **observation**, the number in the data.
- $v_t$: the **observation noise**, independent of $w_t$ and of every other day.
- $r$: the **observation noise variance**.

**What the two noises mean together.** A big $y_t - y_{t-1}$ can come from a real move of the state (a big $w_t$) or from noise (big $v_t$ or $v_{t-1}$). The ratio $q/r$ says which is more likely, and so how much of each surprise the filter should believe.

**Nearest related concept.** The OU process of lecture 04: $x_t = \mu + \phi(x_{t-1} - \mu) + \varepsilon_t$. Both are one-number processes driven by normal shocks. They differ in that the OU spread is observed and pulled back to $\mu$, while this state is hidden and has no pull back ($\phi = 1$).

The simulation below makes a hidden level that random-walks with $q = 0.01$ and shows it through noise with $r = 1$, so the observations are mostly noise.

```python
random_generator = np.random.default_rng(3)
n_steps = 300
hidden_level = np.cumsum(random_generator.normal(0, np.sqrt(0.01), size=n_steps))   # x_t = x_{t-1} + w_t, q = 0.01
observed_level = hidden_level + random_generator.normal(0, 1.0, size=n_steps)        # y_t = x_t + v_t,   r = 1
print(f"std of daily state steps {np.diff(hidden_level).std():.3f} | std of observation noise {(observed_level - hidden_level).std():.3f}")
```

## 2. The scalar Kalman filter, one step at a time

**The problem.** Each day we have yesterday's estimate of the state and a new observation. How should we combine them?

**Prerequisites.** Section 1; the variance of a weighted sum of independent numbers.

Notation: $\hat x_{t-1}$ is our estimate of $x_{t-1}$ after seeing $y_1, \dots, y_{t-1}$, and $P_{t-1}$ is the variance of its error $x_{t-1} - \hat x_{t-1}$, the filter's own uncertainty about the state.

**Step 1: prediction.** Before seeing $y_t$, the best guess of $x_t = x_{t-1} + w_t$ is $\hat x_{t-1}$, since $w_t$ has mean 0. Its error is $(x_{t-1} - \hat x_{t-1}) + w_t$, two independent parts, so the variances add:

$$\hat x_{t|t-1} = \hat x_{t-1}, \qquad P_{t|t-1} = P_{t-1} + q.$$

The subscript $t|t-1$ reads "for day $t$, using data up to day $t-1$". Time passing adds $q$ to our uncertainty.

**Step 2: the innovation.** Compare the prediction with the observation:

$$e_t = y_t - \hat x_{t|t-1}.$$

$e_t$ is the **innovation**, the part of $y_t$ that the past did not predict. In the hedge-ratio filter it is the spread we trade.

**Step 3: the innovation variance.** $e_t = (x_t - \hat x_{t|t-1}) + v_t$, the prediction error plus the observation noise, and the two are independent, so

$$S_t = P_{t|t-1} + r.$$

$S_t$ is how big a normal surprise is, so $e_t/\sqrt{S_t}$ is a z-score.

**Step 4: the gain, as a variance-weighted average.** We now have two independent estimates of $x_t$: the prediction $\hat x_{t|t-1}$ with error variance $P_{t|t-1}$, and the observation $y_t$ with error variance $r$. Combine them with weights $1 - K$ and $K$:

$$\hat x_t = (1 - K)\,\hat x_{t|t-1} + K\,y_t.$$

The error is $(1 - K)$ times the prediction error plus $K$ times the observation noise, so its variance is

$$(1 - K)^2 P_{t|t-1} + K^2 r.$$

Set the derivative with respect to $K$ to zero: $-2(1 - K)P_{t|t-1} + 2K r = 0$, so $K(P_{t|t-1} + r) = P_{t|t-1}$ and

$$K_t = \frac{P_{t|t-1}}{P_{t|t-1} + r} = \frac{P_{t|t-1}}{S_t}.$$

$K_t$ is the **Kalman gain**, between 0 and 1. Each estimate gets a weight proportional to the other one's variance: if the prediction is very uncertain ($P_{t|t-1} \gg r$), $K_t \approx 1$ and we take the observation; if the observation is very noisy ($r \gg P_{t|t-1}$), $K_t \approx 0$ and we keep the prediction.

**Step 5: the update.** Rearranging $(1 - K)\hat x_{t|t-1} + K y_t$:

$$\hat x_t = \hat x_{t|t-1} + K_t\, e_t, \qquad P_t = (1 - K_t)\,P_{t|t-1}.$$

The second equation is the minimised variance from step 4 (substitute $K_t$ and simplify). Since $1 - K_t < 1$, observing always lowers our uncertainty.

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $x_t$ | state | the hidden number | the hidden level |
| $y_t$ | observation | the number in the data | |
| $q$ | process noise variance | variance of one state step | 0.01 (simulation) |
| $r$ | observation noise variance | variance of $y_t$ around $x_t$ | 1 (simulation) |
| $\hat x_{t\mid t-1}$, $P_{t\mid t-1}$ | prediction, its variance | before seeing $y_t$ | |
| $e_t$ | innovation | $y_t - \hat x_{t\mid t-1}$ | |
| $S_t$ | innovation variance | $P_{t\mid t-1} + r$ | |
| $K_t$ | Kalman gain | $P_{t\mid t-1}/S_t$, between 0 and 1 | about 0.1 (simulation, settled) |
| $\hat x_t$, $P_t$ | updated estimate, its variance | after seeing $y_t$ | |

**Nearest related concept.** The exponential moving average (EMA) $\hat x_t = \hat x_{t-1} + \alpha(y_t - \hat x_{t-1})$. After a few steps $P_t$ settles to a fixed value, $K_t$ becomes a constant, and the filter is exactly an EMA with $\alpha = K$. The difference is that the EMA's $\alpha$ is picked by hand, while the Kalman gain is computed from $q$ and $r$, and it starts big (we know nothing) and shrinks as data comes in.

### 2.1 Worked example by hand: three steps

Start: $\hat x_0 = 0$, $P_0 = 1.5$. Noise: $q = 0.5$, $r = 1$. Observations $y = (3, 1, 2)$.

**Day 1.** Predict: $\hat x_{1|0} = 0$, $P_{1|0} = 1.5 + 0.5 = 2$. Innovation $e_1 = 3 - 0 = 3$. $S_1 = 2 + 1 = 3$. Gain $K_1 = 2/3 = 0.6667$. Update: $\hat x_1 = 0 + 0.6667 \times 3 = 2$, $P_1 = (1 - 0.6667) \times 2 = 0.6667$.

**Day 2.** Predict: $\hat x_{2|1} = 2$, $P_{2|1} = 0.6667 + 0.5 = 1.1667$. $e_2 = 1 - 2 = -1$. $S_2 = 2.1667$. $K_2 = 1.1667/2.1667 = 0.5385$. Update: $\hat x_2 = 2 - 0.5385 = 1.4615$, $P_2 = 0.4615 \times 1.1667 = 0.5385$.

**Day 3.** Predict: $\hat x_{3|2} = 1.4615$, $P_{3|2} = 0.5385 + 0.5 = 1.0385$. $e_3 = 2 - 1.4615 = 0.5385$. $S_3 = 2.0385$. $K_3 = 1.0385/2.0385 = 0.5094$. Update: $\hat x_3 = 1.4615 + 0.5094 \times 0.5385 = 1.7358$, $P_3 = 0.4906 \times 1.0385 = 0.5094$.

The gain falls from 0.667 to 0.538 to 0.509. It is settling towards a fixed value: solving $P = \frac{(P + q)\,r}{P + q + r}$ with $q = 0.5$, $r = 1$ gives $P_{t|t-1} = 1$ and $K = 0.5$. (Also notice $P_t = K_t\, r$ every day: $(1 - K_t)P_{t|t-1} = \frac{r}{S_t}P_{t|t-1} = K_t r$.)

```python
def scalar_kalman(observations, process_variance, observation_variance, start_state, start_variance):
    # One hidden number: x_t = x_{t-1} + w_t (variance q), y_t = x_t + v_t (variance r).
    state, state_variance = start_state, start_variance
    rows = []
    for observation in observations:
        predicted_variance = state_variance + process_variance            # P_{t|t-1} = P_{t-1} + q
        innovation = observation - state                                  # e_t = y_t - x_hat_{t|t-1}
        innovation_variance = predicted_variance + observation_variance  # S_t = P_{t|t-1} + r
        gain = predicted_variance / innovation_variance                  # K_t = P_{t|t-1} / S_t
        state = state + gain * innovation                                 # x_hat_t = x_hat_{t|t-1} + K_t e_t
        state_variance = (1 - gain) * predicted_variance                  # P_t = (1 - K_t) P_{t|t-1}
        rows.append({"innovation": innovation, "S": innovation_variance, "gain": gain,
                     "state": state, "P": state_variance})
    return pd.DataFrame(rows)

scalar_kalman([3.0, 1.0, 2.0], process_variance=0.5, observation_variance=1.0, start_state=0.0, start_variance=1.5).round(4)
```

The table matches the hand calculation row by row.

**The same thing with the library.** `kalman_hedge_ratio` tracks two numbers, $[h_t, c_t]$, and predicts $A_t = h_t B_t + c_t$. If we pass $B_t = 0$ every day, the hedge ratio drops out and $A_t = c_t + v_t$: the intercept is exactly the scalar state of section 1. The library starts at state 0 with variance $10^4$ (`prior_variance` in its body), so we compare with `scalar_kalman` started the same way, on the simulated level from section 1.

```python
zero_price_b = pd.Series(np.zeros(n_steps))
library_run = kalman.kalman_hedge_ratio(pd.Series(observed_level), zero_price_b, delta=0.01, observation_noise=1.0)
own_run = scalar_kalman(observed_level, process_variance=0.01, observation_variance=1.0, start_state=0.0, start_variance=1e4)
print("biggest difference, intercept vs scalar state:", f"{np.abs(library_run['intercept'] - own_run['state']).max():.1e}")
print("gain on days 1, 2, 3, 50, 300:", own_run["gain"].iloc[[0, 1, 2, 49, 299]].round(3).tolist())
```

The library's intercept and our scalar filter agree to rounding error. The gain starts at 1.000 (with $P_0 = 10^4$ the first observation is taken almost as it is), then falls quickly and settles at 0.095: once settled, each new observation moves the estimate by about a tenth of its surprise.

**When it breaks.** The filter is optimal only if the model is right: independent normal noises with the stated $q$ and $r$. With the wrong $q/r$ it still runs and still gives numbers, they are just too slow or too jumpy.

**Check your understanding (section 2)**

1. With $P_{t|t-1} = 3$ and $r = 1$, what is $K_t$, and what is $P_t$?
2. Why does prediction increase the variance and the update decrease it?
3. If $r = 0$, what is the gain and what does the filter do?

## 3. What $q$ controls: responsiveness against noise

**The problem.** In the hedge-ratio filter, $q$ becomes `delta`, so we need to see what it does before trading on it.

**Building it up.**

1. **Only the ratio matters.** Multiply $q$, $r$ and the starting variance by the same number $m$: every $P$ and $S$ gets multiplied by $m$ and $K = P_{t|t-1}/S_t$ does not change. So the filter's behaviour depends on $q/r$, not on $q$ and $r$ separately.
2. **The settled gain.** Setting $P_{t|t-1}$ equal on consecutive days gives $P_{t|t-1}^2 - qP_{t|t-1} - qr = 0$, so
$$P_{t|t-1} = \frac{q + \sqrt{q^2 + 4qr}}{2}, \qquad K = \frac{P_{t|t-1}}{P_{t|t-1} + r}.$$
For $q = 0.01$, $r = 1$: $P_{t|t-1} = (0.01 + \sqrt{0.0001 + 0.04})/2 = 0.1051$ and $K = 0.1051/1.1051 = 0.095$, the settled gain printed above.
3. **The trade-off.** A big $q/r$ gives a big gain, so the estimate follows every observation, including its noise. A small $q/r$ gives a small gain and a smooth estimate that lags behind real moves of the state.

The plot runs the scalar filter on the simulated level with three values of $q$ (true $q$ is 0.01), all with $r = 1$.

```python
figure, chart = plt.subplots(figsize=(10, 3.5))
chart.plot(observed_level, color="lightgrey", lw=1, label="observations y")
chart.plot(hidden_level, color="k", lw=2, label="hidden state x")
for process_variance in [0.0001, 0.01, 1.0]:
    run = scalar_kalman(observed_level, process_variance, 1.0, 0.0, 1e4)
    error = np.abs(run["state"].to_numpy() - hidden_level)[20:].mean()
    chart.plot(run["state"], lw=1.2, label=f"filter q={process_variance:g} (gain {run['gain'].iloc[-1]:.3f}, mean |error| {error:.3f})")
    print(f"q = {process_variance:g}: settled gain {run['gain'].iloc[-1]:.3f} | mean |error| after day 20 {error:.3f}")
chart.legend(fontsize=8); chart.set_title("Same data, three values of q");
```

**How to read the plot.** With $q = 1$ (100 times too big) the gain settles at 0.618 and the estimate follows the noise: mean absolute error 0.520. With $q = 0.0001$ (100 times too small) the gain is 0.010 and the estimate is smooth but lags the real drift: error 0.402. The true $q = 0.01$ (gain 0.095) has the smallest error, 0.266.

**Check your understanding (section 3)**

1. You double $q$ and double $r$. What happens to the estimates?
2. What is the settled gain for $q = r$? (Use the formula.)

## 4. Two hidden numbers: the hedge-ratio filter

**The problem.** A pair needs two hidden numbers: the hedge ratio $h_t$ and the intercept $c_t$. Each day we see one price pair, which gives one equation for two unknowns.

**Prerequisites.** Section 2; lecture 03 (the hedge ratio); lecture A4 section 2 (best guess = covariance over variance).

### 4.1 The model, every symbol with its shape

$$x_t = \begin{bmatrix} h_t \\ c_t \end{bmatrix}, \qquad x_t = x_{t-1} + w_t, \qquad w_t \sim \mathcal{N}(0, Q), \qquad Q = \delta I,$$

$$A_t = H_t\, x_t + v_t, \qquad H_t = \begin{bmatrix} B_t & 1 \end{bmatrix}, \qquad v_t \sim \mathcal{N}(0, R).$$

- $x_t$: the **state**, a $2 \times 1$ vector. $h_t$ has no units (dollars of A per dollar of B); $c_t$ is in price units.
- $w_t$: the process noise, $2 \times 1$. Both numbers random-walk.
- $Q$: the **process noise covariance**, $2 \times 2$. $Q = \delta I$ means each number takes steps of variance $\delta$ (`delta`), and the two steps are independent. $I$ is the $2 \times 2$ identity.
- $A_t$, $B_t$: the two prices on day $t$, numbers.
- $H_t$: the **observation row**, $1 \times 2$. It turns the state into a predicted price: $H_t x_t = h_t B_t + c_t$. It changes every day because $B_t$ does.
- $v_t$: the observation noise, a number: how far $A_t$ sits from the line $h_t B_t + c_t$ on day $t$.
- $R$: its variance (`observation_noise`), in price units squared.
- $P_t$: the **state covariance**, $2 \times 2$: the variances of the errors in $\hat h_t$ and $\hat c_t$ on the diagonal, and their covariance off the diagonal.

### 4.2 The steps, generalised

$$\begin{aligned}
\text{predict:}\quad & \hat x_{t|t-1} = \hat x_{t-1}, && P_{t|t-1} = P_{t-1} + Q \\
\text{innovation:}\quad & e_t = A_t - H_t\,\hat x_{t|t-1} && \text{(a number: the spread)} \\
\text{innovation variance:}\quad & S_t = H_t P_{t|t-1} H_t^\top + R && \text{(a number)} \\
\text{gain:}\quad & K_t = P_{t|t-1} H_t^\top / S_t && (2 \times 1) \\
\text{update:}\quad & \hat x_t = \hat x_{t|t-1} + K_t\, e_t, && P_t = P_{t|t-1} - K_t H_t P_{t|t-1}
\end{aligned}$$

Where each one comes from:

- **Innovation variance.** $e_t = H_t(x_t - \hat x_{t|t-1}) + v_t$. The variance of $H_t$ times a random vector with covariance $P_{t|t-1}$ is $H_t P_{t|t-1} H_t^\top$; add the independent noise $R$.
- **Gain as a regression slope.** The best linear guess of the state error $x_t - \hat x_{t|t-1}$ from the innovation $e_t$ is covariance over variance (lecture A4, section 2). The covariance between the state error and $e_t$ is $P_{t|t-1} H_t^\top$ (only the $H_t(x_t - \hat x_{t|t-1})$ part of $e_t$ is correlated with the state error). The variance of $e_t$ is $S_t$. So $K_t = P_{t|t-1} H_t^\top / S_t$. With one state and $H_t = 1$ this is section 2's $P_{t|t-1}/(P_{t|t-1} + r)$.
- **Update of $P$.** The variance left after the regression is the variance before, minus the part explained: $P_{t|t-1} - K_t H_t P_{t|t-1}$. With one state it is $(1 - K_t)P_{t|t-1}$.

**How one surprise is split between $h$ and $c$.** $K_t = P_{t|t-1}H_t^\top/S_t$, and $P_{t|t-1}H_t^\top = \begin{bmatrix} P_{hh} B_t + P_{hc} \\ P_{ch} B_t + P_{cc} \end{bmatrix}$. With $P$ close to diagonal, the hedge ratio gets a share proportional to $B_t P_{hh}$ and the intercept a share proportional to $P_{cc}$. When $B_t$ barely changes from day to day, both explanations ("$h$ moved" and "$c$ moved") fit the data equally well, and the filter cannot tell them apart. Section 7 shows this on real data.

| Symbol | Name | Shape | What it is | Typical value here |
|---|---|---|---|---|
| $x_t$ | state | $2 \times 1$ | $[h_t, c_t]$ | |
| $h_t$ | hedge ratio | number | units of B held against 1 unit of A | 1 to 2 (synthetic), 0.2 to 1 (real) |
| $c_t$ | intercept | number, price units | level of the spread | |
| $Q = \delta I$ | process noise covariance | $2 \times 2$ | step variance of $h$ and $c$ | $\delta$ from $10^{-7}$ to $10^{-4}$ |
| $H_t$ | observation row | $1 \times 2$ | $[B_t, 1]$ | |
| $R$ | observation noise variance | number | OLS spread variance on training rows | |
| $P_t$ | state covariance | $2 \times 2$ | the filter's uncertainty | starts at $10^4 I$ |
| $e_t$ | innovation | number | the spread, `spread` | |
| $S_t$ | innovation variance | number | `spread_std` squared | |
| $K_t$ | gain | $2 \times 1$ | move per unit of surprise | |

**Nearest related concept.** Rolling OLS (lecture 03). Both give a hedge ratio for every day from past data only. Rolling OLS weights the last `window` days equally and forgets everything older at once; the Kalman filter with $\delta \to 0$ is **recursive least squares** (OLS on all past data, updated one row at a time), and with $\delta > 0$ it down-weights old data gradually, at a rate set by $\delta/R$.

### 4.3 Worked example by hand: one two-state step

Yesterday: $\hat x_{t-1} = [1, 0]^\top$, $P_{t-1} = 0.9\,I$, $\delta = 0.1$, $R = 1$. Today: $B_t = 2$, $A_t = 3$.

1. Predict: $\hat x_{t|t-1} = [1, 0]^\top$, $P_{t|t-1} = 0.9 I + 0.1 I = I$.
2. $H_t = [2, 1]$. Prediction $H_t\hat x_{t|t-1} = 2 \times 1 + 1 \times 0 = 2$. Innovation $e_t = 3 - 2 = 1$.
3. $S_t = H_t I H_t^\top + 1 = 2^2 + 1^2 + 1 = 6$.
4. $K_t = I H_t^\top/6 = [2, 1]^\top/6 = [0.3333, 0.1667]^\top$. The hedge ratio gets twice the intercept's share, because $B_t = 2$.
5. Update: $\hat x_t = [1 + 0.3333, 0 + 0.1667]^\top = [1.3333, 0.1667]^\top$. Check: $1.3333 \times 2 + 0.1667 = 2.8333$, closer to 3 than the prediction 2.
6. $K_t H_t = \frac16\begin{bmatrix} 4 & 2 \\ 2 & 1 \end{bmatrix}$, so $P_t = I - K_t H_t = \begin{bmatrix} 0.3333 & -0.3333 \\ -0.3333 & 0.8333 \end{bmatrix}$. The off-diagonal is negative: after this update, "hedge ratio too high" and "intercept too high" are traded off against each other.

```python
def kalman_step(state, state_covariance, price_a_today, price_b_today, delta, observation_noise):
    observation_row = np.array([price_b_today, 1.0])                          # H_t = [B_t, 1]
    predicted_covariance = state_covariance + delta * np.eye(2)                # P_{t|t-1} = P_{t-1} + Q
    innovation = price_a_today - observation_row @ state                       # e_t = A_t - H_t x_hat
    innovation_variance = observation_row @ predicted_covariance @ observation_row + observation_noise   # S_t
    gain = predicted_covariance @ observation_row / innovation_variance        # K_t = P H^T / S
    new_state = state + gain * innovation
    new_covariance = predicted_covariance - np.outer(gain, observation_row) @ predicted_covariance       # P - K H P
    return new_state, new_covariance, innovation, innovation_variance, gain

new_state, new_covariance, innovation, innovation_variance, gain = kalman_step(
    np.array([1.0, 0.0]), 0.9 * np.eye(2), price_a_today=3.0, price_b_today=2.0, delta=0.1, observation_noise=1.0)
print("innovation", innovation, "| S", innovation_variance, "| gain", gain.round(4))
print("new state", new_state.round(4))
print("new P\n", new_covariance.round(4))
```

**The library, line by line.** The loop in `kalman_hedge_ratio` is `kalman_step` run over every row, starting from state $[0, 0]$ with $P_0 = 10^4 I$:

```python
observation_row = np.array([price_b_values[step], 1.0])                     # H_t
predicted_state = state                                                     # random walk: no change expected
predicted_covariance = state_covariance + process_covariance               # P + Q, Q = delta * I
spread = price_a_values[step] - observation_row @ predicted_state           # e_t, the innovation
spread_variance = observation_row @ predicted_covariance @ observation_row + observation_noise   # S_t
gain = predicted_covariance @ observation_row / spread_variance             # K_t
state = predicted_state + gain * spread
state_covariance = predicted_covariance - np.outer(gain, observation_row) @ predicted_covariance
state_covariance = 0.5 * (state_covariance + state_covariance.T)            # remove rounding asymmetry
```

`observation_row @ predicted_covariance @ observation_row` computes $H_t P H_t^\top$ (numpy treats a 1-D array as a row or a column as needed). `np.outer(gain, observation_row)` builds the $2 \times 2$ matrix $K_t H_t$. The last line averages $P$ with its transpose: in exact arithmetic $P$ is symmetric, but rounding errors make it drift. The outputs are $\hat h_t$, $\hat c_t$, $e_t$ (`spread`) and $\sqrt{S_t}$ (`spread_std`).

Running our `kalman_step` loop from the library's starting point on real prices should give the library's numbers exactly:

```python
panel = data.load_price_panel(data.SAMPLE_DIR / "algothon_prices.csv")
real_a, real_b = panel["AENO"], panel["NWIG"]

state, state_covariance = np.zeros(2), 1e4 * np.eye(2)
own_hedge_ratios = []
for price_a_today, price_b_today in zip(real_a.to_numpy(), real_b.to_numpy()):
    state, state_covariance, _, _, _ = kalman_step(state, state_covariance, price_a_today, price_b_today, 1e-5, 1.0)
    own_hedge_ratios.append(state[0])
library_hedge_ratios = kalman.kalman_hedge_ratio(real_a, real_b, delta=1e-5, observation_noise=1.0)["hedge_ratio"]
print("biggest difference over", len(real_a), "days:", f"{np.abs(np.array(own_hedge_ratios) - library_hedge_ratios.to_numpy()).max():.1e}")
```

**Check your understanding (section 4)**

1. What are the shapes of $Q$, $H_t$, $P_t$, $K_t$ and $S_t$?
2. In the worked example, what would the gain be if $B_t = 0$?
3. Why does $H_t$ change every day while $Q$ does not?

## 5. Choosing $\delta$, $R$ and the starting uncertainty

**The problem.** The filter has three settings. The library asks for two of them and fixes the third.

- **$\delta$ (`delta`)**: the variance of one daily step of $h$ and of $c$. As in section 3, only $\delta/R$ matters. Bigger $\delta/R$ means a hedge ratio that adapts faster and is noisier. The same $\delta$ is used for $h$ (no units) and $c$ (price units), a common shortcut that section 7 shows the cost of.
- **$R$ (`observation_noise`)**: the variance of $A_t$ around the line on a given day. A good start is the variance of the OLS spread on a training period: that is how far $A$ sits from a fitted line when the line is held fixed.
- **Starting uncertainty**: the library starts at $[0, 0]$ with $P_0 = 10^4 I$, a standard deviation of 100 on both numbers, which says "we know nothing". The first observations then get gains close to 1. But one observation can't pin down two numbers (one equation, two unknowns), so the first 10 to 20 rows are **warm-up**: the estimates jump around until enough different $B_t$ values have been seen. Skip them.

**Nearest related concept.** The window length of a rolling OLS. Both set how much past data the estimate uses. A window of $W$ days uses exactly $W$ days; $\delta/R$ sets an effective memory that fades gradually (for the scalar filter, an EMA with $\alpha$ equal to the settled gain, so a memory of roughly $1/K$ days).

**Check your understanding (section 5)**

1. Your prices are around 10,000 rather than 100. Which setting should change, and why?
2. Why skip the first rows of the filter output?

## 6. Synthetic data with a planted answer: a hedge ratio that drifts from 1.0 to 2.0

B is a random walk, the true hedge ratio rises in a straight line from 1.0 to 2.0 over 1,500 days, and $A_t = h_t B_t + 5 + \text{(OU spread with half-life 5)}$. Every method gets the first 300 days as a training period. $R$ is the variance of the OLS spread on those 300 days.

```python
n_days = 1500
price_b = data.random_walk(n_days, start=100.0, vol=1.0, seed=0)
true_hedge_ratio = pd.Series(np.linspace(1.0, 2.0, n_days))
spread_part = data.ou_process(n_days, half_life=5, vol=1.0, seed=1)
price_a = true_hedge_ratio * price_b + 5 + spread_part
prices = pd.DataFrame({"A": price_a, "B": price_b})
train_rows = slice(0, 300)

fixed_hedge_ratio = signals.ols_hedge_ratio(price_a.iloc[train_rows], price_b.iloc[train_rows])
# A good starting R: the variance of the OLS spread on the training period.
observation_noise = float(signals.make_spread(price_a.iloc[train_rows], price_b.iloc[train_rows], fixed_hedge_ratio).var())
rolling_hedge = signals.rolling_hedge_ratio(price_a, price_b, window=100)
filtered = kalman.kalman_hedge_ratio(price_a, price_b, delta=1e-5, observation_noise=observation_noise)
print("fixed OLS hedge ratio from the training period:", round(fixed_hedge_ratio, 3), "| R =", round(observation_noise, 2))
filtered.head()
```

The first rows are the warm-up: on row 0 the filter has seen one price pair, and `spread_std` is about 10,000 because $P_0$ is huge.

```python
plt.figure(figsize=(10, 3.5))
plt.plot(true_hedge_ratio, color="k", lw=2, label="true")
plt.plot(rolling_hedge, alpha=0.6, label="rolling OLS (100 days)")
plt.plot(filtered["hedge_ratio"], label="Kalman (delta = 1e-5)")
plt.axhline(fixed_hedge_ratio, color="grey", ls="--", label="fixed OLS (first 300 days)")
plt.ylim(0, 3); plt.legend(); plt.title("Hedge ratio estimates");

errors = pd.Series({
    "fixed OLS": (fixed_hedge_ratio - true_hedge_ratio).abs().iloc[300:].mean(),
    "rolling OLS": (rolling_hedge - true_hedge_ratio).abs().iloc[300:].mean(),
    "Kalman": (filtered["hedge_ratio"] - true_hedge_ratio).abs().iloc[300:].mean(),
}, name="mean |error| after day 300")
errors.round(3).to_frame()
```

**How to read the output.** The fixed ratio (0.771) is wrong from day one: 300 days of a wandering B aren't enough to pin down both slope and intercept, and the truth then drifts away from it. Its mean absolute error after day 300 is 0.829. The rolling OLS follows the drift but jumps around (error 0.265): inside a 100-day window B often barely moves, so the slope is poorly determined. The Kalman estimate follows the truth smoothly, with error 0.068.

**Does it matter for trading?** Same rule for every method: z-score the spread, hold $-z$ (capped at $\pm 2$) times 10 units of A and the opposite times the hedge ratio in B, scored after day 300, no costs. For the Kalman filter the z-score is $e_t/\sqrt{S_t}$, `spread / spread_std`.

```python
def pair_backtest(prices, hedge_ratio, z_score, first_scored_row):
    units_a = (-z_score).clip(-2, 2) * 10
    positions = pd.DataFrame({prices.columns[0]: units_a, prices.columns[1]: -units_a * hedge_ratio}).fillna(0)
    return performance_metrics(run_backtest(prices, positions)["pnl"].iloc[first_scored_row:])

fixed_spread = price_a - fixed_hedge_ratio * price_b
fixed_z = (fixed_spread - fixed_spread.iloc[train_rows].mean()) / fixed_spread.iloc[train_rows].std()
rolling_spread = price_a - rolling_hedge * price_b
rolling_z = signals.zscore(rolling_spread, window=50)

rows = {
    "fixed OLS": pair_backtest(prices, pd.Series(fixed_hedge_ratio, index=prices.index), fixed_z, 300),
    "rolling OLS": pair_backtest(prices, rolling_hedge, rolling_z, 300),
}
for delta in [1e-6, 1e-5, 1e-4]:
    run = kalman.kalman_hedge_ratio(price_a, price_b, delta=delta, observation_noise=observation_noise)
    rows[f"Kalman delta={delta:g}"] = pair_backtest(prices, run["hedge_ratio"], run["spread"] / run["spread_std"], 300)
pd.DataFrame(rows).T[["sharpe", "total_pnl", "max_drawdown"]].round(2)
```

```python
figure, charts = plt.subplots(1, 2, figsize=(12, 3))
fixed_spread.plot(ax=charts[0], title="Spread with the fixed OLS hedge: it trends")
(filtered["spread"] / filtered["spread_std"]).iloc[20:].plot(ax=charts[1], title="Kalman spread / spread_std: stays centred")
plt.tight_layout();
```

**How to read the output.** The fixed hedge's spread trends away, the strategy keeps fading a move that never comes back, and it loses money (Sharpe $-0.42$). The rolling OLS makes a little (0.45). The Kalman spread stays centred on 0. With $\delta = 10^{-6}$ the filter is too slow for this drift (Sharpe 1.28), while $10^{-5}$ and $10^{-4}$ both work (2.57 and 2.58).

### 6.1 The no-drift check: a constant hedge ratio

If the true ratio never moves and $\delta$ is tiny, the filter is recursive least squares and should end on the same answer as one OLS fit on all the data.

```python
constant_b = data.random_walk(1000, start=100.0, vol=1.0, seed=1)
constant_a = 1.5 * constant_b + 5 + np.random.default_rng(2).normal(0, 1.0, size=1000)
settled = kalman.kalman_hedge_ratio(constant_a, constant_b, delta=1e-8, observation_noise=1.0)
print("Kalman, last day:      ", round(settled["hedge_ratio"].iloc[-1], 4))
print("OLS on all 1,000 days: ", round(signals.ols_hedge_ratio(constant_a, constant_b), 4))
settled["hedge_ratio"].iloc[5:].plot(figsize=(8, 2.5), title="Kalman hedge ratio, true value 1.5");
```

The Kalman filter ends at 1.5004 and OLS gives 1.499, which is the same answer, as the recursive-least-squares connection says.

**Check your understanding (section 6)**

1. Why does the fixed OLS spread trend in the synthetic data?
2. Why does $\delta = 10^{-6}$ do worse than $10^{-5}$ here?

## 7. Real data: the AENO / NWIG pair, and the hedge-ratio vs intercept trade-off

This is the pair that the screen in lecture A2 picked from the first 250 days. We set $R$ from the training half's OLS spread, try four values of $\delta$, and score on the last 250 days only.

```python
real_pair = panel[["AENO", "NWIG"]]
real_train = slice(0, 250)

real_fixed_hedge = signals.ols_hedge_ratio(real_a.iloc[real_train], real_b.iloc[real_train])
print("OLS hedge ratio, first 250 days:", round(real_fixed_hedge, 3),
      "| last 250 days:", round(signals.ols_hedge_ratio(real_a.iloc[250:], real_b.iloc[250:]), 3))
real_noise = float(signals.make_spread(real_a.iloc[real_train], real_b.iloc[real_train], real_fixed_hedge).var())

real_fixed_spread = real_a - real_fixed_hedge * real_b
real_fixed_z = (real_fixed_spread - real_fixed_spread.iloc[real_train].mean()) / real_fixed_spread.iloc[real_train].std()
rows = {"fixed OLS": pair_backtest(real_pair, pd.Series(real_fixed_hedge, index=real_pair.index), real_fixed_z, 250)}
real_runs = {}
for delta in [1e-4, 1e-5, 1e-6, 1e-7]:
    real_runs[delta] = kalman.kalman_hedge_ratio(real_a, real_b, delta=delta, observation_noise=real_noise)
    rows[f"Kalman delta={delta:g}"] = pair_backtest(real_pair, real_runs[delta]["hedge_ratio"],
                                                    real_runs[delta]["spread"] / real_runs[delta]["spread_std"], 250)
pd.DataFrame(rows).T[["sharpe", "total_pnl", "max_drawdown"]].round(2)
```

```python
figure, charts = plt.subplots(1, 2, figsize=(12, 3))
for delta in [1e-4, 1e-6]:
    real_runs[delta]["hedge_ratio"].iloc[20:].plot(ax=charts[0], label=f"delta={delta:g}")
    real_runs[delta]["intercept"].iloc[20:].plot(ax=charts[1], label=f"delta={delta:g}")
charts[0].axhline(real_fixed_hedge, color="grey", ls="--", label="fixed OLS")
charts[0].set_title("AENO/NWIG hedge ratio"); charts[1].set_title("AENO/NWIG intercept")
charts[0].legend(); charts[1].legend(); plt.tight_layout();

summary = pd.DataFrame({
    f"delta={delta:g}": {"hedge min": run["hedge_ratio"].iloc[20:].min(), "hedge max": run["hedge_ratio"].iloc[20:].max(),
                         "hedge last": run["hedge_ratio"].iloc[-1],
                         "intercept min": run["intercept"].iloc[20:].min(), "intercept max": run["intercept"].iloc[20:].max()}
    for delta, run in real_runs.items()})
summary.round(2)
```

**How to read the output, honestly.**

- The OLS hedge ratio itself moved from 0.655 (first half) to 0.885 (last half). The fixed first-half hedge barely makes money on the second half (Sharpe 0.29).
- Every Kalman setting does better on the test half, with Sharpe ratios from 1.83 ($\delta = 10^{-4}$) to 2.99 ($\delta = 10^{-6}$), so the conclusion doesn't hinge on one lucky $\delta$. Still, we tried 4 values, it is one pair picked by a screen over 1,225 pairs, and there are no costs. Deflate it (lecture A3) before you believe the size of the Sharpe.
- **The trade-off.** Read the two charts and the table together. With $\delta = 10^{-4}$ the hedge ratio (after the 20 warm-up rows) wanders between 0.75 and 0.13 and ends at 0.24, while the intercept swings between 27 and 69 dollars. That is section 4's split of each surprise: with the same $\delta$ on both numbers, a move in AENO can be explained by "the hedge ratio changed" or "the intercept changed", and NWIG doesn't move enough relative to its level to tell them apart. A hedge ratio of 0.2 is not a believable description of this pair: the filter has moved most of the relationship into the intercept, which leaves AENO mostly unhedged. With $\delta = 10^{-6}$ the hedge ratio stays between 0.59 and 1.01, close to the OLS values, but even there the intercept moves between $-5$ and 44 dollars. Treat the intercept as a nuisance number, not something to interpret.

## Common mistakes

- **Trusting the warm-up.** The filter starts knowing nothing, so skip the first 10 to 20 rows.
- **$\delta$ too big.** A fast enough hedge ratio makes any two prices look like a tight pair. Check the pair is cointegrated on a training period first (lecture 03), and keep $\delta$ small.
- **Ignoring units.** $\delta$ applies to both the hedge ratio (no units) and the intercept (price units). For pairs at very different price levels, consider log prices.
- **Using the Kalman smoother for signals.** The smoother uses future rows, which is fine for analysis but is look-ahead for trading. `kalman_hedge_ratio` is the filter: row $t$ only uses rows up to $t$.
- **Forgetting the hedge leg rebalances.** The B position changes every day with the ratio, which costs money in real trading.

**Check your understanding (section 7)**

1. Why can the filter trade hedge ratio for intercept on this pair?
2. Every Kalman setting beat the fixed hedge. Why is that still not enough to trade it?
3. How would you stop the intercept from absorbing the relationship?

**Further reading.** Choose $\delta$ and $R$ by **maximum likelihood**: each $e_t$ should be a draw from $\mathcal{N}(0, S_t)$, so add up $\log$ of that normal density at $e_t$ over the training period, and keep the $\delta$ and $R$ that make the total biggest. Also: a separate $\delta$ for the intercept; multi-asset state-space models fitted by EM.

## Summary

- A state-space model has a hidden state that random-walks ($x_t = x_{t-1} + w_t$, variance $q$ or $Q$) and observations that are a known function of the state plus noise (variance $r$ or $R$).
- Each day: predict ($P$ grows by $Q$), compute the innovation $e_t$ and its variance $S_t$, then update with the gain $K_t = P_{t|t-1}H_t^\top/S_t$ ($P$ shrinks).
- For one state the gain is the variance-weighted average of prediction and observation, $K = P_{t|t-1}/(P_{t|t-1} + r)$; once settled the filter is an EMA with $\alpha = K$.
- For two states the gain is a regression slope, covariance of state error with the innovation over the innovation's variance.
- Only $\delta/R$ sets the speed: bigger means more responsive and noisier. $R$ is well started from the training OLS spread variance; the first 10 to 20 rows are warm-up.
- Synthetic drift from 1.0 to 2.0: Kalman error 0.068 against 0.829 for a fixed OLS ratio. With no drift and tiny $\delta$ it matches OLS on all the data.
- AENO / NWIG: fixed OLS Sharpe 0.29 on the test half, Kalman 1.83 to 2.99, before costs and before deflating for the search. At large $\delta$ the hedge ratio slides to about 0.2 while the intercept absorbs the relationship.

## Answers

**Start here.** (1) The surprise is 0.4, so the new guess is $1.5 + 0.25 \times 0.4 = 1.6$. (2) The reading itself: the guess moves by the whole surprise every time. (3) A small one. Most of each surprise is noise, so you want to move by only a small share of it. (4) Each row closes only 5% of the distance that is left. To close 80% of it you need $0.95^n = 0.2$, which gives $n$ of about 31, and the noise in the readings adds a little.

**Section 2.** (1) $K_t = 3/4 = 0.75$, $P_t = 0.25 \times 3 = 0.75$. (2) Between days the state takes an unknown step of variance $q$, which adds to the error; the observation adds independent information, and a weighted average of two independent estimates has a smaller variance than either. (3) $K_t = 1$: the observation is exact, so the estimate is the observation and $P_t = 0$.

**Section 3.** (1) Nothing: the gain depends only on $q/r$ (and the starting variance, which is huge in both cases). (2) With $q = r$: $P_{t|t-1} = r(1 + \sqrt5)/2 = 1.618r$, so $K = 1.618/2.618 = 0.618$.

**Section 4.** (1) $Q$: $2 \times 2$; $H_t$: $1 \times 2$; $P_t$: $2 \times 2$; $K_t$: $2 \times 1$; $S_t$: a number. (2) $H_t = [0, 1]$, $S_t = 1 + 1 = 2$, $K_t = [0, 1]^\top/2 = [0, 0.5]^\top$: with $B_t = 0$ the price says nothing about the hedge ratio, so only the intercept moves. (3) $H_t = [B_t, 1]$ contains today's price of B; $Q$ is a fixed setting.

**Section 5.** (1) $R$ is in price units squared, so it scales with the price level squared; the intercept's starting uncertainty (standard deviation 100) may also be too small, so `prior_variance` may need raising (or use log prices). (2) With $P_0 = 10^4 I$ and one equation per day for two unknowns, the first estimates are set by a handful of rows and jump around.

**Section 6.** (1) The true hedge ratio drifts from 1.0 to 2.0, so $A - 0.771B$ picks up an extra $(h_t - 0.771)B_t$ that grows over time. (2) With $\delta = 10^{-6}$ the gain is too small for a ratio that moves by 1.0 over 1,500 days, so the estimate lags and the spread trends.

**Section 7.** (1) Same $\delta$ on both numbers, and NWIG moves little relative to its level, so "$h$ changed" and "$c$ changed" explain a move in AENO almost equally well. (2) The pair was chosen by a screen over 1,225 pairs, 4 values of $\delta$ were tried, and there are no trading costs (and the hedge leg rebalances every day). (3) Use a much smaller process variance for the intercept than for the hedge ratio (a diagonal $Q$ with two different entries), or fix the intercept, or work with log prices.

Next: there is no lecture after A5; go back to the reading order in the README.